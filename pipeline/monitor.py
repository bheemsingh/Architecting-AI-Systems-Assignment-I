"""Monitoring and continual-learning triggers.

Triggers
  data / concept drift  - PSI of each feature against the previous run's snapshot (PSI > threshold)
  definition change     - JD or rubric catalog hash changed, or feature registry hash changed
  schedule slippage     - a module finished more than slip_alert_weeks after its planned checkpoint

PSI needs a minimum sample size; below it the feature is reported as "insufficient_sample" rather than
flagged, so a small cohort never triggers a false alarm.
"""
import datetime as dt
import math
import os

from .common import path, read_json, write_json

MIN_SAMPLE_FOR_PSI = 5


def psi(expected, actual, bins=5):
    """Population Stability Index with equal-width bins over the expected range."""
    lo, hi = min(expected + actual), max(expected + actual)
    if hi == lo:
        return 0.0
    width = (hi - lo) / bins

    def dist(values):
        counts = [0] * bins
        for v in values:
            idx = min(int((v - lo) / width), bins - 1)
            counts[idx] += 1
        total = len(values)
        return [max(c / total, 1e-6) for c in counts]

    e, a = dist(expected), dist(actual)
    return sum((ai - ei) * math.log(ai / ei) for ei, ai in zip(e, a))


def check(run_id, current, catalog_sha, registry_sha, plans, progress, settings, audit, jd_versions=None):
    """current: {feature: {employee_id: value}}; plans: {employee_id: plan}; progress: rows;
    jd_versions: {jd_id: 'version:status'}, so a JD change can name the JD that changed."""
    state_path = path("store", "last_run_state.json")
    baseline_path = path("store", "feature_baseline.json")
    prev = read_json(state_path) if os.path.exists(state_path) else None
    baseline = read_json(baseline_path) if os.path.exists(baseline_path) else None
    triggers, feature_report = [], {}

    if prev is not None:
        if prev["catalog_sha256"] != catalog_sha:
            before, after = prev.get("jd_versions") or {}, jd_versions or {}
            changed = sorted(j for j in set(before) | set(after) if before.get(j) != after.get(j))
            detail = "JD or rubric catalog changed" + (f"; JDs changed: {', '.join(changed)}" if changed else
                                                      "; the learning catalog or rubric changed")
            triggers.append({"type": "definition_change", "detail": detail, "changed_jds": changed,
                             "action": "re-plan employees whose target JD or module set changed"})
        if prev["registry_sha256"] != registry_sha:
            triggers.append({"type": "definition_change", "detail": "feature registry changed",
                             "action": "recompute features and compare with the last snapshot"})

    for name, by_emp in current.items():
        values = [v for v in by_emp.values() if v is not None]
        if baseline is None or name not in baseline or len(values) < MIN_SAMPLE_FOR_PSI:
            feature_report[name] = {"status": "insufficient_sample" if baseline else "no_baseline",
                                    "n": len(values)}
            continue
        score = psi(baseline[name], values)
        status = "drift" if score > settings["psi_review_threshold"] else "stable"
        feature_report[name] = {"status": status, "psi": round(score, 4), "n": len(values)}
        if status == "drift":
            triggers.append({"type": "data_drift", "feature": name, "psi": round(score, 4),
                             "action": "review feature distribution and consider retraining"})

    slippage = []
    for row in progress:
        plan = plans.get(row["employee_id"])
        if plan is None:
            continue
        planned = next((m for m in plan["modules"] if m["module_id"] == row["module_id"]), None)
        if planned is None:
            continue
        slip_days = (dt.date.fromisoformat(row["actual_end_date"]) - dt.date.fromisoformat(planned["end_date"])).days
        slip_weeks = round(slip_days / 7.0, 2)
        entry = {"employee_id": row["employee_id"], "module_id": row["module_id"],
                 "planned_end": planned["end_date"], "actual_end": row["actual_end_date"],
                 "slip_weeks": slip_weeks, "alert": slip_weeks > settings["slip_alert_weeks"]}
        slippage.append(entry)
        if entry["alert"]:
            triggers.append({"type": "schedule_slippage", "employee_id": row["employee_id"],
                             "module_id": row["module_id"], "slip_weeks": slip_weeks,
                             "action": "re-run schedule recalculation and notify the manager"})

    # recurring slippage: more than one late module for the same person points at the plan or the workload,
    # not at a single bad week
    late = {}
    for entry in slippage:
        if entry["alert"]:
            late.setdefault(entry["employee_id"], []).append(entry["module_id"])
    for eid, modules in sorted(late.items()):
        if len(modules) >= 2:
            triggers.append({"type": "recurring_slippage", "employee_id": eid, "modules": sorted(modules),
                             "action": "review the plan scope and the person's workload with the manager"})

    # the current snapshot becomes the baseline for the next run
    write_json(baseline_path, {k: [v for v in d.values() if v is not None] for k, d in current.items()})
    write_json(state_path, {"run_id": run_id, "catalog_sha256": catalog_sha, "registry_sha256": registry_sha,
                            "jd_versions": jd_versions or {}})
    report = {"run_id": run_id, "features": feature_report, "slippage": slippage, "triggers": triggers}
    write_json(path("runs", run_id, "monitoring.json"), report)
    audit.event("monitor", "completed", triggers=len(triggers))
    return report
