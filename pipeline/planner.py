"""Plan and evaluation generation.

Steps: gap targets (with provenance) -> one module per gap -> prerequisite closure -> topological order ->
week-by-week scheduling against capacity -> evaluation criteria per module -> deadline check.

Every plan is DRAFT_PENDING_HUMAN_APPROVAL. The planner never sets an approved status.
"""
import datetime as dt

from .features import FEATURE_VERSION, capacity_profile, compute_features
from .common import sha256_obj

PLANNER_VERSION = "1.1.0"   # 1.1.0: rubric criteria and sign-off, lineage, merged event store, no-module plans
PLAN_STATUS = "DRAFT_PENDING_HUMAN_APPROVAL"


class ScheduleInfeasible(ValueError):
    """The modules do not fit into the planning horizon with the capacity that is available."""


def _d(s):
    return dt.date.fromisoformat(s)


def merge_events(*groups):
    """Schedule events from several sources (HRMS feed, event store) without counting the same event twice."""
    seen, out = set(), []
    for group in groups:
        for e in group:
            key = (e["employee_id"], e["event_type"], e["start_date"], e["end_date"],
                   float(e["learning_hours_per_week"]))
            if key not in seen:
                seen.add(key)
                out.append(e)
    return out


def gap_targets(profile, silver, jd_index, as_of, poc, settings):
    """Every skill gap with the evidence that produced it (explainability)."""
    eid = profile["employee_id"]
    skills = set(profile["skills"])
    required = set(jd_index[profile["target_jd_id"]]["required_skills"])
    sources = {}

    def add(skill, src):
        if skill not in skills:
            sources.setdefault(skill, []).append(src)

    for s in sorted(required):
        add(s, f"jd:{profile['target_jd_id']}")
    if poc is not None and poc["event_time"] <= as_of:
        for s in poc["required_stack"]:
            add(s, f"poc:{poc['brief_id']}")
    for r in silver["interviews"]:
        if r["employee_id"] == eid and r["event_time"] <= as_of and r["mapped"] \
                and r["rating"] < settings["competency_weak_below"]:
            add(r["competency"], f"interview:{r['reviewer_role']}:rating={r['rating']}")
    for skill, hits in profile["development_evidence"].items():
        add(skill, f"development:{hits[0]['source']}")
    for r in silver["reconciliation"]:
        if r["employee_id"] == eid and r["event_time"] <= as_of and r["jd_status"] == "not_in_jd" \
                and not r["already_has_skill"]:
            add(r["responsibility"], f"week1:{r['source']}")
    return [{"skill": s, "sources": v} for s, v in sorted(sources.items())]


def _completed(module, skills):
    return set(module["skills"]) <= skills


def select_modules(gaps, skills, track, learning, index=None):
    """One module per gap skill: fewest unmet prerequisites, then fewest hours, then id.
    Prerequisites that are not completed are added to the plan (closure)."""
    mods = {m["module_id"]: m for m in learning["modules"]}
    chosen, notes = {}, []
    for gap in gaps:
        skill = gap["skill"]
        cands = [m for m in mods.values() if skill in m["skills"] and track in m["tracks"]]
        if not cands:
            cands = [m for m in mods.values() if skill in m["skills"]]
            if cands:
                notes.append(f"{skill}: no module tagged for track {track}; used generic module")
        if not cands and index is not None:
            hits = index.search(skill, k=1)
            if hits:
                cands = [mods[hits[0]["id"]]]
                notes.append(f"{skill}: no module lists this skill; retrieved {hits[0]['id']} by similarity")
        if not cands:
            notes.append(f"{skill}: no module available; needs a human decision")
            continue
        def unmet(m):
            return sum(1 for p in m["prerequisites"] if not _completed(mods[p], skills))
        pick = min(cands, key=lambda m: (unmet(m), m["hours"], m["module_id"]))
        chosen.setdefault(pick["module_id"], []).append(skill)

    queue = list(chosen)
    while queue:
        mid = queue.pop()
        for p in mods[mid]["prerequisites"]:
            if p not in chosen and not _completed(mods[p], skills):
                chosen[p] = []
                notes.append(f"{p} added as prerequisite of {mid}")
                queue.append(p)
    return chosen, notes


def order_modules(chosen, mods):
    """Topological order (Kahn). Among ready modules, the one covering more gaps comes first."""
    remaining, done, order = set(chosen), set(), []
    while remaining:
        ready = [m for m in remaining if all(p in done for p in mods[m]["prerequisites"] if p in chosen)]
        ready.sort(key=lambda m: (-len(chosen[m]), m))
        pick = ready[0]
        order.append(pick)
        done.add(pick)
        remaining.remove(pick)
    return order


def schedule(order, mods, capacity, start_week=0):
    """Sequential allocation of hours into weekly capacity. A module starts after all its prerequisites end."""
    used = [0.0] * len(capacity)
    end_of, out, cursor = {}, [], start_week
    for mid in order:
        m = mods[mid]
        earliest = cursor
        for p in m["prerequisites"]:
            if p in end_of:
                earliest = max(earliest, end_of[p] + 1)
        left, w, first, last = float(m["hours"]), earliest, None, None
        while left > 1e-9:
            if w >= len(capacity):
                raise ScheduleInfeasible(f"{mid} does not fit within the planning horizon")
            free = capacity[w] - used[w]
            if free > 1e-9:
                take = min(free, left)
                used[w] += take
                left -= take
                first = w if first is None else first
                last = w
            w += 1
        end_of[mid] = last
        out.append({"module_id": mid, "start_week": first, "end_week": last})
        cursor = last
    return out


def week_dates(plan_start, week):
    monday = plan_start + dt.timedelta(days=7 * week)
    friday = monday + dt.timedelta(days=4)
    return monday, friday


def materialise(order, covers, mods, capacity, plan_start):
    """Modules with dates and evaluation criteria. Shared by the planner and the schedule engine."""
    sched = {s["module_id"]: s for s in schedule(order, mods, capacity)}
    modules = []
    for i, mid in enumerate(order, 1):
        m, s = mods[mid], sched[mid]
        start_date, _ = week_dates(plan_start, s["start_week"])
        _, end_date = week_dates(plan_start, s["end_week"])
        modules.append({
            "order": i, "module_id": mid, "title": m["title"], "hours": m["hours"],
            "prerequisites": m["prerequisites"], "covers_gaps": sorted(covers.get(mid, [])),
            "start_week": s["start_week"], "end_week": s["end_week"],
            "start_date": start_date.isoformat(), "end_date": end_date.isoformat(),
            "evaluation_checkpoint": {
                "date": end_date.isoformat(),
                "type": m["evaluation"].get("type"),
                "deliverable": m["evaluation"]["deliverable"],
                "criteria": [dict(c) for c in m["evaluation"].get("criteria", [])],
                "pass_threshold": m["evaluation"]["pass_threshold"],
                "reviewer_role": m["evaluation"]["reviewer_role"],
                # the reviewer records the rubric score and signs off; the pipeline never fills these in
                "rubric_score": None,
                "reviewer_signoff": {"status": "pending", "signed_by": None, "signed_at": None},
            },
        })
    return modules


def required_weekly_hours(order, mods, events, base, horizon, plan_start, deadline, step=0.5, max_hours=40.0):
    """Lowest uniform weekly learning hours at which the real schedule (prerequisites and known events
    included) finishes by the deadline. Searched directly, not estimated, because the prerequisite
    gaps between modules are not captured by a simple hours-divided-by-weeks formula."""
    if not order:
        return 0
    deadline_date = _d(deadline)
    hours = base
    while hours <= max_hours + 1e-9:
        cap = capacity_profile(events, plan_start, horizon, hours)
        try:
            sched = schedule(order, mods, cap)
        except ScheduleInfeasible:
            hours += step
            continue
        _, friday = week_dates(plan_start, max(s["end_week"] for s in sched))
        if friday <= deadline_date:
            return round(hours, 2)
        hours += step
    return None   # not achievable within max_hours per week


def poc_block(deadline, plan_end, order, mods, events, base, horizon, plan_start):
    """Deadline check and the minimum weekly learning hours that still meet the deadline.
    A plan with no modules has nothing left to learn, so its deadline is met."""
    if deadline is None:
        return None
    if not order:
        return {"deadline": deadline, "plan_end": None, "deadline_met": True, "required_hours_per_week": 0}
    return {"deadline": deadline, "plan_end": plan_end,
            "deadline_met": plan_end is not None and plan_end <= deadline,
            "required_hours_per_week": required_weekly_hours(order, mods, events, base, horizon, plan_start,
                                                             deadline)}


def build_plan(profile, silver, jd_index, learning, as_of, settings, poc, index=None, rules_version="",
               extra_events=None, deadline_override=None, lineage=None):
    """Build one employee's draft plan.

    extra_events      schedule events from the event store (listener); merged with the HRMS feed
    deadline_override a PoC deadline moved by an event (applies only if it was known at as_of)
    lineage           versions of the inputs, stored in the plan so it can be reproduced and audited
    Raises ScheduleInfeasible when the modules cannot fit into the planning horizon."""
    base = settings["base_learning_hours_per_week"]
    horizon = settings["plan_horizon_weeks"]
    plan_start = _d(settings["plan_start"])
    eid = profile["employee_id"]
    track = profile["track"]
    mods = {m["module_id"]: m for m in learning["modules"]}
    skills = set(profile["skills"])

    features, _ = compute_features(profile, silver, jd_index, as_of, settings, poc=poc)
    gaps = gap_targets(profile, silver, jd_index, as_of, poc, settings)
    chosen, notes = select_modules(gaps, skills, track, learning, index)
    order = order_modules(chosen, mods) if chosen else []

    feed = [e for e in silver["schedule"] if e["employee_id"] == eid and e["event_time"] <= as_of]
    stored = [e for e in (extra_events or []) if e["employee_id"] == eid and e["event_time"] <= as_of]
    events = merge_events(feed, stored)
    capacity = capacity_profile(events, plan_start, horizon, base)

    flags = list(profile.get("flags", []))
    if not events:
        flags.append("capacity_fallback:base_hours_per_week")
    if poc is not None and poc.get("stack_unconfirmed"):
        flags.append("poc_stack_unconfirmed:" + ",".join(poc["stack_unconfirmed"]))
    modules = materialise(order, chosen, mods, capacity, plan_start)
    plan_end = max((m["end_date"] for m in modules), default=None)
    total_hours = sum(m["hours"] for m in modules)
    deadline = poc["deadline"] if (poc is not None and poc["event_time"] <= as_of) else None
    if deadline is not None and deadline_override:
        deadline = deadline_override
    poc_info = poc_block(deadline, plan_end, order, mods, events, base, horizon, plan_start)
    if poc_info and not poc_info["deadline_met"]:
        flags.append("deadline_risk")
    if not modules:
        flags.append("no_gaps_found:no_modules_needed")

    if notes:
        flags.append("planner_notes:" + str(len(notes)))
    lineage = dict(lineage or {}, planner_version=PLANNER_VERSION, feature_version=FEATURE_VERSION,
                   rubric_version=learning.get("rubric_version"))
    # Everything the plan was computed from, so that the same inputs give the same hash.
    input_hash = sha256_obj({
        "profile": profile,
        "interviews": [r for r in silver["interviews"] if r["employee_id"] == eid],
        "week1": [r for r in silver["reconciliation"] if r["employee_id"] == eid],
        "schedule": sorted(events, key=lambda e: (e["start_date"], e["event_type"])),
        "poc": poc, "deadline_override": deadline_override, "as_of": as_of,
        # the run id says when it ran, not what it ran on, so it stays out of the fingerprint
        "lineage": {k: v for k, v in lineage.items() if k != "run_id"}, "rules_version": rules_version})
    plan = {
        "plan_id": f"PLN-{eid}-{track}",
        "employee_id": eid,
        "track": track,
        "as_of": as_of,
        "status": PLAN_STATUS,
        "approved_by": None,
        "planner_version": PLANNER_VERSION,
        "rules_version": rules_version,
        "lineage": lineage,
        "features": features,
        "gaps": gaps,
        "planner_notes": notes,
        "modules": modules,
        "total_hours": total_hours,
        "plan_end": plan_end,
        "poc": None if poc_info is None else dict(poc_info, brief_id=poc["brief_id"]),
        "flags": sorted(flags),
        "input_hash": input_hash,
    }
    return plan
