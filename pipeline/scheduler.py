"""Event-driven schedule recalculation.

A schedule event (release crunch, approved leave, travel, audit window, PoC demo, PoC deadline shift) is
validated, applied to the employee's active plan in memory, checked, and only then persisted. The module order
and the evaluation criteria stay the same; only the dates move.

Guarantees
  - Nothing is written unless the recalculated timeline is valid: no prerequisite violation and it fits the
    planning horizon. A bad event is rejected and the active plan is untouched.
  - The event, the new plan version, the timeline diff and the refreshed online features are written in one
    transaction, so a failure cannot leave a half-applied event.
  - Events are idempotent: replaying an event id is a no-op, not a second plan version.
  - Every schedule change creates a new version that needs re-approval (a held plan stays held).
"""
import datetime as dt
import time

from .common import CAPACITY_EVENT_TYPES, EVENT_TYPES, ensure_dir, path, sha256_obj, write_json
from .features import capacity_features, capacity_profile, feature_hash
from .planner import PLAN_STATUS, ScheduleInfeasible, materialise, merge_events, poc_block

CAPACITY_EVENTS = set(CAPACITY_EVENT_TYPES)


def _d(s):
    return dt.date.fromisoformat(s)


def _valid_date(value):
    try:
        _d(value)
        return True
    except (TypeError, ValueError):
        return False


def validate_event(e, known_employees, settings):
    reasons = []
    for field in ["event_id", "employee_id", "event_type"]:
        if not e.get(field):
            reasons.append(f"missing_mandatory:{field}")
    if not _valid_date(e.get("event_time")):
        reasons.append(f"invalid_or_missing_event_time:{e.get('event_time')}")
    if e.get("event_type") not in EVENT_TYPES:
        reasons.append(f"unknown_event_type:{e.get('event_type')}")
    if e.get("employee_id") not in known_employees:
        reasons.append(f"unknown_employee:{e.get('employee_id')}")
    if e.get("event_type") in CAPACITY_EVENTS:
        if _valid_date(e.get("start_date")) and _valid_date(e.get("end_date")):
            if _d(e["end_date"]) < _d(e["start_date"]):
                reasons.append(f"invalid_date_range:end {e['end_date']} before start {e['start_date']}")
        else:
            reasons.append("invalid_or_missing_dates")
        try:
            h = float(e["learning_hours_per_week"])
            if h < 0 or h > settings["base_learning_hours_per_week"]:
                reasons.append(f"hours_out_of_range:{h}")
        except (KeyError, TypeError, ValueError):
            reasons.append("invalid_or_missing_hours")
    if e.get("event_type") == "deadline_shift":
        if not e.get("brief_id"):
            reasons.append("missing_mandatory:brief_id")
        if not _valid_date(e.get("new_deadline")):
            reasons.append("invalid_or_missing_new_deadline")
    return reasons


def diff_modules(old_modules, new_modules):
    old = {m["module_id"]: m for m in old_modules}
    rows = []
    for m in new_modules:
        o = old[m["module_id"]]
        rows.append({
            "module_id": m["module_id"],
            "old_start_week": o["start_week"], "new_start_week": m["start_week"],
            "old_end_week": o["end_week"], "new_end_week": m["end_week"],
            "shift_weeks": m["end_week"] - o["end_week"],
            "old_checkpoint": o["end_date"], "new_checkpoint": m["end_date"],
            "changed": (o["start_week"], o["end_week"]) != (m["start_week"], m["end_week"]),
        })
    return rows


def prerequisite_violations(modules):
    end = {m["module_id"]: m["end_week"] for m in modules}
    bad = []
    for m in modules:
        for p in m["prerequisites"]:
            if p in end and m["start_week"] <= end[p]:
                bad.append(f"{m['module_id']} starts in week {m['start_week']} before {p} ends in week {end[p]}")
    return bad


def _reject(stores, audit, run_id, event_id, reasons):
    stores.record_quarantine(run_id or "events", "schedule_event", event_id, reasons)
    audit.event("schedule_listener", "rejected", event_id=event_id, reasons=reasons)
    return {"event_id": event_id, "status": "rejected", "reasons": reasons}


def recalculate(active, stores, learning, settings, extra_events=None, deadline=None):
    """Reschedule the active plan with the capacity implied by every stored event plus the new one.
    Nothing is written. Raises ScheduleInfeasible when the modules no longer fit into the horizon."""
    base = settings["base_learning_hours_per_week"]
    horizon = settings["plan_horizon_weeks"]
    plan_start = _d(settings["plan_start"])
    mods = {m["module_id"]: m for m in learning["modules"]}
    order = [m["module_id"] for m in sorted(active["modules"], key=lambda m: m["order"])]
    covers = {m["module_id"]: m["covers_gaps"] for m in active["modules"]}

    events = merge_events(stores.events_for(active["employee_id"]), extra_events or [])
    capacity = capacity_profile(events, plan_start, horizon, base)
    modules = materialise(order, covers, mods, capacity, plan_start)
    plan_end = max((m["end_date"] for m in modules), default=None)

    if deadline is None and active.get("poc"):
        deadline = stores.get_deadline(active["employee_id"], active["poc"]["brief_id"]) or active["poc"]["deadline"]
    poc = poc_block(deadline, plan_end, order, mods, events, base, horizon, plan_start) if active.get("poc") else None
    if poc is not None:
        poc["brief_id"] = active["poc"]["brief_id"]
    return {"modules": modules, "poc": poc, "capacity": capacity, "events": events}


def apply_event(event, stores, learning, settings, audit, known_employees, run_id=None):
    """Validate and apply one event. Returns a result dict; never raises for bad input and never persists a
    change that failed a check."""
    started = time.perf_counter()
    event_id = event.get("event_id", "<missing>")
    eid = event.get("employee_id")
    reasons = validate_event(event, known_employees, settings)
    if reasons:
        return _reject(stores, audit, run_id, event_id, reasons)

    if stores.event_seen(event_id):
        audit.event("schedule_listener", "duplicate", event_id=event_id, employee_id=eid)
        return {"event_id": event_id, "status": "duplicate", "note": "event already applied; nothing changed"}

    is_shift = event["event_type"] == "deadline_shift"
    active = stores.active_plan(eid)
    if active is None:
        if is_shift:
            return _reject(stores, audit, run_id, event_id, [f"no_active_plan_for_deadline_shift:{eid}"])
        stores.save_event(event)            # a capacity fact is still recorded for the next plan
        audit.event("schedule_listener", "stored_no_plan", event_id=event_id, employee_id=eid)
        return {"event_id": event_id, "status": "stored_no_plan"}
    if is_shift and (not active.get("poc") or active["poc"]["brief_id"] != event["brief_id"]):
        return _reject(stores, audit, run_id, event_id, [f"unknown_brief:{event['brief_id']} for {eid}"])

    # ---- 1. recalculate in memory and check; nothing is written yet
    try:
        result = recalculate(active, stores, learning, settings, extra_events=None if is_shift else [event],
                             deadline=event["new_deadline"] if is_shift else None)
    except ScheduleInfeasible as exc:
        return _reject(stores, audit, run_id, event_id, [f"schedule_infeasible:{exc}"])
    violations = prerequisite_violations(result["modules"])
    if violations:
        return _reject(stores, audit, run_id, event_id, ["prerequisite_violation:" + "; ".join(violations)])

    base = settings["base_learning_hours_per_week"]
    plan_start = _d(settings["plan_start"])
    cap = capacity_features(result["events"], plan_start, base)

    new_plan = dict(active)
    new_plan["modules"] = result["modules"]
    new_plan["total_hours"] = sum(m["hours"] for m in result["modules"])
    new_plan["plan_end"] = max((m["end_date"] for m in result["modules"]), default=None)
    new_plan["poc"] = result["poc"]
    new_plan["features"] = dict(active["features"], **cap)          # capacity features follow the new schedule
    # flags that depend on the schedule are recomputed; flags that come from the data gates are kept
    recomputed = ("deadline_risk", "capacity_fallback", "schedule_feed_missing", "schedule_change")
    flags = [f for f in active["flags"] if not f.startswith(recomputed)]
    if not result["events"]:
        flags += ["capacity_fallback:base_hours_per_week", "schedule_feed_missing:fallback_base_capacity"]
    if result["poc"] and not result["poc"]["deadline_met"]:
        flags.append("deadline_risk")
    flags.append(f"schedule_change:{event_id}")
    new_plan["flags"] = sorted(set(flags))
    # a schedule change needs a fresh human decision; a plan that is held for review stays held
    new_plan["status"] = active["status"] if active["status"].startswith("HOLD") else PLAN_STATUS
    new_plan["approved_by"] = None
    new_plan["status_note"] = "re-approval required after schedule change"
    from_v = active["version"]
    new_plan["lineage"] = dict(active.get("lineage", {}), caused_by_event=event_id, parent_version=from_v)
    new_plan["input_hash"] = sha256_obj({"parent_input_hash": active["input_hash"], "event": event})
    new_plan.pop("version", None)

    # ---- 2. persist everything in one transaction
    try:
        if is_shift:
            stores.save_deadline(eid, event["brief_id"], event["new_deadline"], event_id, event["event_time"],
                                 commit=False)
        else:
            stores.save_event(event, commit=False)
        to_v = stores.save_plan(new_plan, commit=False)
        diff = {
            "event_id": event_id, "employee_id": eid, "from_version": from_v, "to_version": to_v,
            "modules": diff_modules(active["modules"], result["modules"]),
            "prerequisite_violations": [],
            "deadline_before": active["poc"]["deadline"] if active.get("poc") else None,
            "deadline_after": result["poc"]["deadline"] if result["poc"] else None,
            "deadline_met_before": active["poc"]["deadline_met"] if active.get("poc") else None,
            "deadline_met_after": result["poc"]["deadline_met"] if result["poc"] else None,
            "plan_end_before": active["plan_end"], "plan_end_after": new_plan["plan_end"],
            "capacity_features_before": {k: active["features"].get(k) for k in cap},
            "capacity_features_after": cap,
        }
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        diff["latency_ms"] = latency_ms
        stores.save_timeline_diff(eid, from_v, to_v, event_id, diff, latency_ms, commit=False)
        online = stores.get_online(eid)
        if online:
            feats = dict(online["features"], **cap)                  # same helper as the batch run: no skew
            stores.upsert_online(eid, online["as_of"], feature_hash(feats), feats, commit=False)
        stores.oltp.commit()
    except Exception:
        stores.oltp.rollback()
        raise
    write_json(f"{ensure_dir(path('runs', 'timeline_diffs'))}/{event_id}.json", diff)
    audit.event("schedule_listener", "applied", event_id=event_id, employee_id=eid, from_version=from_v,
                to_version=to_v, latency_ms=latency_ms,
                max_shift_weeks=max((r["shift_weeks"] for r in diff["modules"]), default=0))
    return {"event_id": event_id, "status": "applied", "from_version": from_v, "to_version": to_v,
            "latency_ms": latency_ms, "diff": diff}
