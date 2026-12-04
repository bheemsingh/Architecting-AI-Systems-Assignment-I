"""Orchestration: batch pipeline, schedule-event listener, rollback.

Batch order:  ingest -> load_bronze -> quality -> silver (+ vector index, baseline events) -> features ->
              plans -> gold -> monitor
Each stage is audited (started / completed / failed with duration). A failed stage stops the run, and the
summary records where it stopped. Transient ingestion errors are retried inside the ingest stage.
"""
import csv
import datetime as dt
import glob
import json
import os
import shutil
import time

from .common import Audit, ensure_dir, load_settings, path, read_json, sha256_obj, write_json
from .features import REGISTRY, compute_features, fairness_counterfactual, feature_hash
from .ingest import land_raw
from .monitor import check as monitor_check
from .planner import ScheduleInfeasible, build_plan, merge_events
from .quality import profile_sources, rubric_status, run_gates
from .scheduler import apply_event
from .silver import Dictionary, build_silver
from .store import Stores, VectorIndex, write_offline_snapshot, write_registry

# Settings that describe one run, not the planning rules. They are left out of the rules version, so changing
# the as-of date does not make it look as if the rules changed.
RUN_SPECIFIC_SETTINGS = ("as_of", "plan_start")


def rules_hash(settings):
    return sha256_obj({k: v for k, v in settings.items() if k not in RUN_SPECIFIC_SETTINGS})


def _same_value(a, b):
    """Equality for feature values read from different stores (JSON number, CSV text, empty = missing)."""
    a = None if a in ("", None) else float(a)
    b = None if b in ("", None) else float(b)
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) < 1e-9


def _unique_path(folder, name):
    """A path in folder that does not exist yet (a replayed event file keeps its history)."""
    target = os.path.join(folder, name)
    if not os.path.exists(target):
        return target
    stem, ext = os.path.splitext(name)
    return os.path.join(folder, f"{stem}-{dt.datetime.now().strftime('%Y%m%d%H%M%S%f')}{ext}")


def run_stage(name, audit, fn):
    audit.event(name, "started")
    t0 = time.perf_counter()
    try:
        result = fn()
    except Exception as exc:
        audit.event(name, "failed", error=str(exc))
        raise
    audit.event(name, "completed", duration_ms=round((time.perf_counter() - t0) * 1000, 1))
    return result


def load_bronze(run_id):
    """Read the landed copies (never the original landing zone), so every run uses what was ingested."""
    root = path("lake", "bronze", run_id, "raw")
    docs = {}
    for f in sorted(glob.glob(os.path.join(root, "adhoc", "*.txt"))):
        with open(f, encoding="utf-8") as fh:
            docs[os.path.relpath(f, root).replace("\\", "/")] = fh.read()
    with open(os.path.join(root, "hrms", "schedule_events.csv"), encoding="utf-8") as fh:
        schedule = list(csv.DictReader(fh))
    with open(os.path.join(root, "hrms", "plan_progress.csv"), encoding="utf-8") as fh:
        progress = list(csv.DictReader(fh))
    return {
        "profiles": read_json(os.path.join(root, "hr", "profiles.json")),
        "interviews": read_json(os.path.join(root, "hr", "interview_feedback.json")),
        "week1": read_json(os.path.join(root, "hr", "week1_notes.json")),
        "pocs": read_json(os.path.join(root, "poc", "poc_briefs.json")),
        "jd_catalog": read_json(os.path.join(root, "catalog", "jd_catalog.json")),
        "learning": read_json(os.path.join(root, "catalog", "learning_catalog.json")),
        "schedule": schedule,
        "progress": progress,
        "docs": docs,
    }


def run_batch(run_id=None, inject_ingest_failures=0):
    settings = load_settings()
    run_id = run_id or "RUN-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    audit = Audit(run_id)
    stores = Stores()
    as_of_str = settings["as_of"]
    as_of = dt.date.fromisoformat(as_of_str)
    out_dir = ensure_dir(path("runs", run_id))
    summary = {"run_id": run_id, "as_of": as_of_str, "status": "running", "stages_completed": []}
    rules_version = rules_hash(settings)
    try:
        if dt.date.fromisoformat(settings["plan_start"]) < as_of:
            raise ValueError(f"plan_start {settings['plan_start']} is before as_of {as_of_str}: "
                             f"a plan cannot start in the past")
        entries, dataset_version = run_stage(
            "ingest", audit, lambda: land_raw(run_id, audit, settings, inject_ingest_failures))
        summary["stages_completed"].append("ingest")
        summary["dataset_version"] = dataset_version
        # content only (path and hash): the landing time differs on every run and is not part of a version
        summary["catalog_version"] = sha256_obj(
            [(e["path"], e["sha256"]) for e in entries if e["path"].startswith("catalog/")])
        summary["rules_version"] = rules_version

        bronze = run_stage("load_bronze", audit, lambda: load_bronze(run_id))
        summary["stages_completed"].append("load_bronze")
        profile = profile_sources(bronze, settings)
        write_json(path("lake", "quality", run_id, "profile.json"), profile)
        audit.event("profile", "completed", sources=sorted(profile))
        summary["data_profile"] = profile

        def quality():
            return run_gates(run_id, bronze, bronze["jd_catalog"], bronze["learning"], as_of, settings, audit)
        accepted, decisions, qsummary = run_stage("quality", audit, quality)
        summary["quality"] = qsummary
        summary["quarantined"] = [{"kind": d["kind"], "record_id": d["record_id"], "reasons": d["reasons"]}
                                  for d in decisions if d["status"] == "quarantine"]
        for d in decisions:
            if d["status"] == "quarantine":
                stores.record_quarantine(run_id, d["kind"], d["record_id"], d["reasons"])
        summary["stages_completed"].append("quality")

        jd_index = {j["jd_id"]: j for j in bronze["jd_catalog"]}
        dictionary = Dictionary(settings)

        def silver_stage():
            silver = build_silver(accepted, jd_index, dictionary, run_id)
            index = VectorIndex(
                [{"id": m["module_id"], "text": m["title"] + " " + " ".join(m["skills"]) + " " +
                  m["evaluation"]["deliverable"]} for m in bronze["learning"]["modules"]] +
                [{"id": j["jd_id"], "text": j["role_name"] + " " + " ".join(j["required_skills"])}
                 for j in bronze["jd_catalog"]] +
                [{"id": b["brief_id"], "text": b["title"] + " " + " ".join(b["required_stack"])}
                 for b in accepted["pocs"]] +
                [{"id": d["doc_id"], "text": d["text"]} for d in accepted["docs"] if not d["header"].get("CONFIDENTIAL")])
            # schedule rows become events, so the schedule engine can recalculate later
            for e in silver["schedule"]:
                stores.save_event(dict(e, event_id=f"{e['employee_id']}-{e['event_type']}-{e['start_date']}"))
            stores.load_dimensions(accepted["profiles"], bronze["learning"])
            return silver, index
        silver, index = run_stage("silver", audit, silver_stage)
        # Events applied through the listener are facts too. Features and plans are built from one and the same
        # schedule: the HRMS feed plus the event store, as known at the as-of date.
        silver["schedule"] = merge_events(silver["schedule"],
                                          [e for e in stores.all_events() if e["event_time"] <= as_of_str])
        write_json(path("lake", "silver", run_id, "schedule.json"), silver["schedule"])
        summary["stages_completed"].append("silver")
        summary["unmapped_labels"] = silver["unmapped_labels"]

        def poc_for(eid):
            return next((b for b in silver["pocs"] if b["employee_id"] == eid), None)

        def features_stage():
            rows = {}
            for eid, profile in sorted(silver["profiles"].items()):
                feats, _ = compute_features(profile, silver, jd_index, as_of_str, settings, poc=poc_for(eid))
                rows[eid] = feats
                stores.upsert_online(eid, as_of_str, feature_hash(feats), feats)
            csv_path = write_offline_snapshot(as_of_str, rows, run_id)

            # Skew check. The offline snapshot (CSV in the gold layer) and the online row (OLTP) are written by
            # separate code paths and stored in different formats, so compare what each store actually holds.
            with open(csv_path, encoding="utf-8", newline="") as fh:
                offline = {r["employee_id"]: r for r in csv.DictReader(fh)}
            skew = []
            for eid, feats in rows.items():
                online = stores.get_online(eid)["features"]
                for name in sorted(set(feats) | set(online) | {k for k in offline[eid] if k not in ("as_of", "employee_id")}):
                    if not (_same_value(online.get(name), offline[eid].get(name))
                            and _same_value(online.get(name), feats.get(name))):
                        skew.append(f"{eid}.{name}: online={online.get(name)} offline={offline[eid].get(name)}")
            if skew:
                raise RuntimeError("training-serving skew: " + "; ".join(skew[:5]))
            audit.event("features", "skew_check_passed", employees=sorted(rows), compared="offline CSV vs online row")

            # Fairness parity (leave, shifts and crunches may change capacity, never the fit or gap features).
            violations = {}
            for eid, profile in silver["profiles"].items():
                diff = fairness_counterfactual(profile, silver, jd_index, as_of_str, settings, poc=poc_for(eid))
                if diff:
                    violations[eid] = diff
            if violations:
                raise RuntimeError(f"fairness parity violated: {violations}")
            audit.event("features", "fairness_parity_passed", employees=sorted(rows),
                        check="fit and gap features identical with and without schedule events")
            summary["fairness"] = {"employees_checked": len(rows), "violations": 0,
                                   "check": "fit and gap features recomputed without schedule events"}
            stores.load_feature_snapshot(as_of_str, rows)
            write_registry(sha256_obj(REGISTRY))
            return rows, csv_path
        feature_rows, snapshot_csv = run_stage("features", audit, features_stage)
        summary["stages_completed"].append("features")
        summary["offline_snapshot"] = os.path.relpath(snapshot_csv, path())

        lineage = {"run_id": run_id, "dataset_version": dataset_version,
                   "catalog_version": summary["catalog_version"], "rules_version": rules_version}

        def plans_stage():
            plans = {}
            summary["plan_failures"], summary["plans_not_superseded"] = [], []
            for eid, profile in sorted(silver["profiles"].items()):
                poc = poc_for(eid)
                # A re-run with an earlier as-of date must not undo a timeline that events have since changed.
                active = stores.active_plan(eid)
                latest = stores.latest_event_time(eid)
                if active is not None and active.get("lineage", {}).get("caused_by_event") and latest and latest > as_of_str:
                    audit.event("plans", "not_superseded", employee_id=eid, active_version=active["version"],
                                reason=f"event-driven version newer than as-of {as_of_str} (latest event {latest})")
                    summary["plans_not_superseded"].append({"employee_id": eid, "active_version": active["version"],
                                                            "latest_event_time": latest})
                    plans[eid] = active
                    continue
                try:
                    deadline = stores.get_deadline(eid, poc["brief_id"], as_of_str) if poc else None
                    plan = build_plan(profile, silver, jd_index, bronze["learning"], as_of_str, settings, poc,
                                      index=index, rules_version=rules_version,
                                      extra_events=stores.events_for(eid), deadline_override=deadline,
                                      lineage=lineage)
                except Exception as exc:      # one employee's failure must not stop everyone else's plan
                    kind = "schedule_infeasible" if isinstance(exc, ScheduleInfeasible) else "plan_generation_failed"
                    reason = f"{kind}:{exc}"
                    stores.record_quarantine(run_id, "plan", eid, [reason])
                    audit.event("plans", "failed_for_employee", employee_id=eid, error=reason)
                    summary["plan_failures"].append({"employee_id": eid, "error": reason})
                    continue
                rubric_flag = rubric_status(bronze["learning"], settings)
                if rubric_flag:
                    plan["flags"] = sorted(plan["flags"] + [rubric_flag])
                hold = any(f.startswith("feedback_conflict") for f in plan["flags"]) or bool(rubric_flag)
                status = "HOLD_PENDING_HUMAN_REVIEW" if hold else "DRAFT_PENDING_HUMAN_APPROVAL"
                plan["status"] = status
                version = stores.save_plan(plan, status=status)
                write_json(os.path.join(out_dir, "plans", f"{eid}.json"), plan)
                plans[eid] = plan
                audit.event("plans", "generated", employee_id=eid, plan_id=plan["plan_id"], version=version,
                            plan_status=status, flags=plan["flags"])
            return plans
        plans = run_stage("plans", audit, plans_stage)
        summary["stages_completed"].append("plans")

        run_stage("gold", audit, lambda: stores.load_plan_facts(run_id, [
            dict(p, version=stores.plan_versions(eid)[-1][1]) for eid, p in plans.items()]))
        summary["stages_completed"].append("gold")

        current = {name: {eid: row.get(name) for eid, row in feature_rows.items()}
                   for name in sorted({k for r in feature_rows.values() for k in r})}
        catalog_sha = sha256_obj(bronze["jd_catalog"] + [bronze["learning"]])
        registry_sha = sha256_obj(REGISTRY)
        jd_versions = {j["jd_id"]: f"{j['version']}:{j['status']}" for j in bronze["jd_catalog"]}
        report = run_stage("monitor", audit, lambda: monitor_check(
            run_id, current, catalog_sha, registry_sha, plans, bronze["progress"], settings, audit,
            jd_versions=jd_versions))
        summary["monitoring"] = {"triggers": report["triggers"], "slippage": report["slippage"]}
        summary["stages_completed"].append("monitor")
        summary["status"] = "completed_with_failures" if summary.get("plan_failures") else "completed"
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = str(exc)
        audit.event("pipeline", "failed", error=str(exc), stages_completed=summary["stages_completed"])
    finally:
        stores.close()
    write_json(os.path.join(out_dir, "summary.json"), summary)
    return summary


def known_employees(stores):
    rows = stores.oltp.execute("SELECT DISTINCT employee_id FROM plans").fetchall()
    return {r[0] for r in rows}


def process_inbox(events_dir=None):
    """File-based schedule listener: applies every JSON event in events/inbox in name order."""
    settings = load_settings()
    learning = read_json(path("lake", "bronze", latest_run(), "raw", "catalog", "learning_catalog.json"))
    inbox = events_dir or path("events", "inbox")
    processed, rejected = ensure_dir(path("events", "processed")), ensure_dir(path("events", "rejected"))
    run_id = "EVT-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    audit = Audit(run_id)
    stores = Stores()
    results = []
    try:
        known = known_employees(stores)
        for f in sorted(glob.glob(os.path.join(inbox, "*.json"))):
            name = os.path.basename(f)
            try:
                event = read_json(f)
                if not isinstance(event, dict):
                    raise ValueError("an event must be a JSON object")
            except ValueError as exc:
                result = {"event_id": name, "status": "rejected", "reasons": [f"unreadable_json:{exc}"]}
                stores.record_quarantine(run_id, "schedule_event", name, result["reasons"])
                audit.event("schedule_listener", "rejected", event_id=name, reasons=result["reasons"])
            else:
                try:
                    result = apply_event(event, stores, learning, settings, audit, known, run_id=run_id)
                except Exception as exc:     # an unexpected error in one event must not stop the queue
                    result = {"event_id": event.get("event_id", name), "status": "rejected",
                              "reasons": [f"internal_error:{type(exc).__name__}: {exc}"]}
                    audit.event("schedule_listener", "internal_error", event_id=result["event_id"], error=str(exc))
            dest = processed if result["status"] in ("applied", "duplicate", "stored_no_plan") else rejected
            target = _unique_path(dest, os.path.basename(f))
            write_json(target + ".result.json", result)
            shutil.move(f, target)
            results.append(result)
    finally:
        stores.close()
    return results


def latest_run():
    runs = sorted(glob.glob(path("lake", "bronze", "RUN-*")))
    if not runs:
        raise FileNotFoundError("no batch run found; run the batch pipeline first")
    return os.path.basename(runs[-1])


def purge_expired(days=None, apply=False, base_dir=None, now=None, log_path=None):
    """Retention: remove quarantine folders older than the retention period. Dry run unless apply=True.
    Audit logs and the bronze layer are kept (they are evidence); only quarantine records expire."""
    settings = load_settings()
    days = settings["retention_days_quarantine"] if days is None else days
    base_dir = base_dir or path("quarantine")
    now = now or dt.datetime.now()
    cutoff = now - dt.timedelta(days=days)
    expired = []
    if os.path.isdir(base_dir):
        for name in sorted(os.listdir(base_dir)):
            full = os.path.join(base_dir, name)
            if dt.datetime.fromtimestamp(os.path.getmtime(full)) < cutoff:
                expired.append(name)
                if apply:
                    shutil.rmtree(full)
    audit = Audit("PURGE-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S"), log_path)
    audit.event("retention", "applied" if apply else "dry_run", days=days, folders=expired)
    return expired


def rollback(employee_id, version):
    audit = Audit("ROLLBACK-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    stores = Stores()
    try:
        plan_id = stores.rollback(employee_id, version)
        audit.event("versioning", "rollback", employee_id=employee_id, plan_id=plan_id, active_version=version)
        return {"employee_id": employee_id, "plan_id": plan_id, "active_version": version}
    finally:
        stores.close()
