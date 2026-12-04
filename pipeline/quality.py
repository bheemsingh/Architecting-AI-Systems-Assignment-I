"""Quality gates: schema, mandatory fields, versions, dates, feedback conflicts, PII and quarantine.

Each record gets one status:
  pass            - usable as is
  pass_flagged    - usable, with flags that the planner must respect (fallbacks, conflicts, masking)
  quarantine      - not usable; reasons are recorded and the record never reaches plans or metrics
  excluded_as_of  - dated after the as-of date, so it must not feed features (leakage guard)

Quarantined records are routed to an owner with a suggested action (review_queue.json), so a bad input is
neither silently dropped nor allowed to corrupt a plan.
"""
import datetime as dt
import os
import re

from .common import CAPACITY_EVENT_TYPES, ensure_dir, path, sha256_obj, write_json

STATUS_USABLE = ("pass", "pass_flagged")

# Owner and suggested action for each kind of quarantine reason (matched by prefix).
ROUTES = [
    ("sensitive_identifier", "HR data steward",
     "Remove the identifier from the source record and resubmit. It was never copied into silver."),
    ("missing_mandatory", "HR data steward", "Complete the missing field in the source record and resubmit."),
    ("jd_retired", "L&D partner", "Re-target the employee to the current JD version and resubmit."),
    ("jd_version_mismatch", "L&D partner", "Align the JD version in the profile with the catalog and resubmit."),
    ("jd_not_yet_effective", "L&D partner", "Use the JD version that is in force on the as-of date."),
    ("unknown_jd", "L&D partner", "Add the JD to the catalog or correct the JD id."),
    ("invalid_track", "HR data steward", "Use one of the supported tracks and resubmit."),
    ("invalid_appraisal", "HR data steward", "Correct the appraisal year or rating and resubmit."),
    ("invalid_or_missing_event_time", "Source system owner", "Supply a valid ISO event date and resubmit."),
    ("invalid_date", "HRMS owner", "Correct the dates in the HRMS feed."),
    ("invalid_date_range", "HRMS owner", "Correct the start and end dates in the HRMS feed."),
    ("unknown_event_type", "HRMS owner", "Use a supported event type."),
    ("hours_out_of_range", "HRMS owner", "Correct the weekly learning hours."),
    ("invalid_hours", "HRMS owner", "Correct the weekly learning hours."),
    ("deadline_in_past", "PoC manager", "Confirm or update the PoC deadline."),
    ("invalid_deadline", "PoC manager", "Supply a valid deadline."),
    ("invalid_required_stack", "PoC manager", "List the required stack items as text."),
    ("invalid_doc_date", "Document owner", "Add a valid DATE to the document header."),
    ("orphan_employee", "HR data steward",
     "The employee profile was not accepted. Fix the profile first; this record is held with it."),
    ("contradictory_feedback", "Hiring manager", "Reconcile the conflicting ratings before the plan is issued."),
    ("unknown_employee", "HR data steward", "Check the employee id against the HR system."),
]


# ----------------------------------------------------------------- helpers
def parse_date(value):
    try:
        return dt.date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def check_event_time(value, as_of):
    """Leakage guard for one record. Returns (None, None) when usable, ('excluded_as_of', why) when the record
    is dated after the as-of date, and ('bad', why) when the date is missing or not a valid ISO date.
    A record without a usable date can never be placed in time, so it is not allowed through."""
    d = parse_date(value)
    if d is None:
        return "bad", f"invalid_or_missing_event_time:{value}"
    if d > as_of:
        return "excluded_as_of", f"event_time {value} after as-of"
    return None, None


def _pii_order(settings):
    """Masked types first (phone, e-mail, secrets), then identifiers that force quarantine (PAN, Aadhaar).
    Masking first means a phone number written with its country code (twelve digits) is never read as an
    Aadhaar number."""
    kinds = list(settings["pii_patterns"])
    return [k for k in kinds if k in settings["masked_types"]] + [k for k in kinds if k not in settings["masked_types"]]


def scan_pii(text, settings):
    """Return counts per PII type. Matched values are never returned or logged."""
    counts = {}
    working = text or ""
    for kind in _pii_order(settings):
        pattern = settings["pii_patterns"][kind]
        n = len(re.findall(pattern, working))
        if n:
            counts[kind] = n
        if kind in settings["masked_types"]:
            working = re.sub(pattern, " ", working)
    return counts


def mask_pii(text, settings):
    masked = text or ""
    for kind in _pii_order(settings):
        if kind in settings["masked_types"]:
            masked = re.sub(settings["pii_patterns"][kind], f"[{kind}]", masked)
    return masked


def inspect_text(text, settings):
    """Scan a free-text field. Returns (masked_text, flags, sensitive_reasons)."""
    counts = scan_pii(text, settings)
    sensitive = [k for k in counts if k in settings["sensitive_identifiers_quarantine"]]
    flags = [f"pii_masked:{k}({counts[k]})" for k in counts if k in settings["masked_types"]]
    reasons = [f"sensitive_identifier:{k}" for k in sensitive]
    return mask_pii(text, settings), flags, reasons


def _unique(items):
    seen, out = set(), []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out


def decision(kind, record_id, status, reasons=None, flags=None, clean=None):
    return {"kind": kind, "record_id": record_id, "status": status,
            "reasons": reasons or [], "flags": flags or [], "clean": clean}


def route_for(reasons):
    """Owner and suggested action for each reason, without repeating the same pair."""
    out, seen = [], set()
    for reason in reasons:
        for prefix, owner, action in ROUTES:
            if reason.startswith(prefix):
                if (owner, action) not in seen:
                    seen.add((owner, action))
                    out.append({"owner": owner, "action": action})
                break
    return out or [{"owner": "Data steward", "action": "Review the record manually."}]


# ------------------------------------------------------------- catalogs
def validate_catalogs(jd_catalog, learning):
    """Catalog problems stop the pipeline: a broken catalog would corrupt every plan."""
    errors = []
    modules = learning.get("modules", [])
    ids = [m.get("module_id") for m in modules]
    if len(ids) != len(set(ids)):
        errors.append("duplicate module_id in learning catalog")
    known = set(ids)
    for m in modules:
        mid = m.get("module_id", "<missing>")
        for p in m.get("prerequisites", []):
            if p not in known:
                errors.append(f"{mid} has unknown prerequisite {p}")
        if "skills" in m and not m["skills"]:
            errors.append(f"{mid} has no skills")
        if "hours" in m and (not isinstance(m["hours"], (int, float)) or m["hours"] <= 0):
            errors.append(f"{mid} has invalid hours")
        if "evaluation" in m:
            ev = m["evaluation"] or {}
            for key in ("deliverable", "reviewer_role", "criteria"):
                if not ev.get(key):
                    errors.append(f"{mid} evaluation is missing {key}")
            thr = ev.get("pass_threshold")
            if not isinstance(thr, (int, float)) or isinstance(thr, bool) or not (0 <= thr <= 100):
                errors.append(f"{mid} pass_threshold must be a number between 0 and 100")
            weights = [c.get("weight") for c in ev.get("criteria") or []]
            if weights and (not all(isinstance(w, (int, float)) and w > 0 for w in weights)
                            or abs(sum(weights) - 100) > 1e-9):
                errors.append(f"{mid} rubric weights must be positive and sum to 100")
    graph = {m.get("module_id"): m.get("prerequisites", []) for m in modules}
    state = {}

    def visit(node):
        if state.get(node) == 1:
            errors.append(f"prerequisite cycle through {node}")
            return
        if state.get(node) == 2:
            return
        state[node] = 1
        for nxt in graph.get(node, []):
            visit(nxt)
        state[node] = 2

    for node in graph:
        visit(node)
    jd_ids = [j.get("jd_id") for j in jd_catalog]
    if len(jd_ids) != len(set(jd_ids)):
        errors.append("duplicate jd_id in JD catalog")
    for j in jd_catalog:
        if not j.get("required_skills"):
            errors.append(f"{j.get('jd_id')} has no required skills")
        if j.get("status") not in ("active", "retired"):
            errors.append(f"{j.get('jd_id')} has invalid status {j.get('status')}")
    return errors


def rubric_status(learning, settings):
    """Outdated rubric version: plans built on it are held for review rather than issued."""
    seen, current = learning.get("rubric_version"), settings["current_rubric_version"]
    return None if seen == current else f"rubric_outdated:{seen}!={current}"


def profile_sources(raw, settings):
    """Data profile per source: row counts, missing mandatory fields, distinct keys, date range and PII counts.
    Only counts are returned; no record values are stored."""
    def fields_missing(rows, fields):
        return {f: sum(1 for r in rows if r.get(f) in (None, "", [])) for f in fields}

    def dates(rows, field):
        vals = sorted(r[field] for r in rows if r.get(field))
        return {"min": vals[0], "max": vals[-1]} if vals else None

    def pii(rows, fields):
        totals = {}
        for r in rows:
            for f in fields:
                for k, v in scan_pii(str(r.get(f) or ""), settings).items():
                    totals[k] = totals.get(k, 0) + v
        return totals

    def nested_text(rows):
        """Free text held inside nested lists (appraisals, 360 feedback, projects)."""
        out = []
        for r in rows:
            for key, field in (("appraisals", "comment"), ("feedback_360", "text"), ("projects", "name"),
                               ("projects", "outcome")):
                out.extend({"t": item.get(field)} for item in r.get(key) or [] if isinstance(item, dict))
        return out

    profiles, interviews = raw["profiles"], raw["interviews"]
    week1, pocs, schedule = raw["week1"], raw["pocs"], raw["schedule"]
    return {
        "profiles": {"rows": len(profiles),
                     "missing": fields_missing(profiles, ["employee_id", "track", "target_jd_id", "jd_version"]),
                     "distinct_employees": len({p.get("employee_id") for p in profiles}),
                     "pii_in_text": pii(profiles, ["resume_text"]),
                     "pii_in_nested_text": pii(nested_text(profiles), ["t"])},
        "interviews": {"rows": len(interviews),
                       "missing": fields_missing(interviews, ["employee_id", "competency", "rating"]),
                       "rating_range": [min((r["rating"] for r in interviews if isinstance(r.get("rating"), int)),
                                            default=None),
                                        max((r["rating"] for r in interviews if isinstance(r.get("rating"), int)),
                                            default=None)],
                       "event_time": dates(interviews, "event_time")},
        "week1_notes": {"rows": len(week1), "missing": fields_missing(week1, ["employee_id", "note"]),
                        "event_time": dates(week1, "event_time"), "pii_in_text": pii(week1, ["note"])},
        "poc_briefs": {"rows": len(pocs), "missing": fields_missing(pocs, ["brief_id", "deadline", "required_stack"]),
                       "deadline": dates(pocs, "deadline")},
        "schedule_events": {"rows": len(schedule),
                            "missing": fields_missing(schedule, ["employee_id", "event_type", "start_date",
                                                                 "end_date"]),
                            "event_types": sorted({e.get("event_type") for e in schedule if e.get("event_type")})},
        "adhoc_documents": {"rows": len(raw["docs"]),
                            "pii_in_text": pii([{"t": t} for t in raw["docs"].values()], ["t"]),
                            "confidential": sum(1 for t in raw["docs"].values() if "CONFIDENTIAL" in t)},
        "jd_catalog": {"rows": len(raw["jd_catalog"]),
                       "statuses": sorted({j["status"] for j in raw["jd_catalog"]})},
        "learning_catalog": {"rows": len(raw["learning"]["modules"]),
                             "rubric_version": raw["learning"].get("rubric_version")},
    }


# ------------------------------------------------------------- record gates
def _clean_nested(p, as_of, settings):
    """Validate, scan, mask and as-of filter the free text nested inside a profile.

    - appraisals of the current year or later are an outcome, not history, so they are dropped (flagged);
    - 360 feedback dated after the as-of date is dropped (flagged), and one without a valid date is rejected;
    - every free-text field is scanned for PII: phone, e-mail and secrets are masked, PAN and Aadhaar quarantine.
    Returns (updates for the clean record, reasons, flags)."""
    reasons, flags = [], []
    lo, hi = settings["rating_scale"]

    appraisals, dropped = [], 0
    for a in p.get("appraisals") or []:
        year, rating = a.get("year"), a.get("rating")
        if (not isinstance(year, int) or isinstance(year, bool) or not isinstance(rating, int)
                or isinstance(rating, bool) or not (lo <= rating <= hi)):
            reasons.append(f"invalid_appraisal:year={year},rating={rating}")
            continue
        if year >= as_of.year:
            dropped += 1
            continue
        text, f, sens = inspect_text(a.get("comment", ""), settings)
        flags += f
        reasons += sens
        appraisals.append(dict(a, comment=text))
    if dropped:
        flags.append(f"appraisals_excluded_current_year:{dropped}")

    feedback, dropped = [], 0
    for item in p.get("feedback_360") or []:
        status, why = check_event_time(item.get("event_time"), as_of)
        if status == "bad":
            reasons.append(why)
            continue
        if status == "excluded_as_of":
            dropped += 1
            continue
        text, f, sens = inspect_text(item.get("text", ""), settings)
        flags += f
        reasons += sens
        feedback.append(dict(item, text=text))
    if dropped:
        flags.append(f"feedback_360_excluded_as_of:{dropped}")

    projects = []
    for item in p.get("projects") or []:
        entry = dict(item)
        for field in ("name", "outcome"):
            if field in entry:
                entry[field], f, sens = inspect_text(entry[field], settings)
                flags += f
                reasons += sens
        projects.append(entry)

    role, f, sens = inspect_text(p.get("current_role", ""), settings)
    flags += f
    reasons += sens
    return {"appraisals": appraisals, "feedback_360": feedback, "projects": projects, "current_role": role}, \
        _unique(reasons), _unique(flags)


def gate_profile(p, jd_index, as_of, settings):
    eid = p.get("employee_id", "<missing>")
    status, why = check_event_time(p.get("event_time"), as_of)
    if status == "excluded_as_of":
        return decision("profile", eid, status, reasons=[why])

    reasons, flags = [], []
    if status == "bad":
        reasons.append(why)
    for field in ["employee_id", "track", "target_jd_id", "jd_version", "current_skills"]:
        if p.get(field) in (None, "", []):
            reasons.append(f"missing_mandatory:{field}")
    if p.get("track") and p["track"] not in settings["valid_tracks"]:
        reasons.append(f"invalid_track:{p['track']}")
    jd = jd_index.get(p.get("target_jd_id"))
    if p.get("target_jd_id") and jd is None:
        reasons.append(f"unknown_jd:{p.get('target_jd_id')}")
    elif jd is not None:
        if jd["status"] != "active":
            reasons.append(f"jd_retired:{jd['jd_id']}")
        if p.get("jd_version") and p["jd_version"] != jd["version"]:
            reasons.append(f"jd_version_mismatch:{p['jd_version']}!={jd['version']}")
        effective = parse_date(jd.get("effective_from"))
        if effective is not None and effective > as_of:
            reasons.append(f"jd_not_yet_effective:{jd['jd_id']}")

    masked, pii_flags, pii_reasons = inspect_text(p.get("resume_text", ""), settings)
    nested, nested_reasons, nested_flags = _clean_nested(p, as_of, settings)
    reasons = _unique(reasons + pii_reasons + nested_reasons)
    flags = _unique(flags + pii_flags + nested_flags)
    if reasons:
        return decision("profile", eid, "quarantine", reasons=reasons, flags=flags)

    clean = dict(p)
    clean["resume_text"] = masked
    clean.update(nested)
    return decision("profile", eid, "pass_flagged" if flags else "pass", flags=flags, clean=clean)


def feedback_conflicts(reviews, settings):
    """Competencies where reviewers disagree by the configured gap (for example 5 vs 1)."""
    by_key = {}
    for r in reviews:
        by_key.setdefault((r["employee_id"], r["competency"]), []).append(r["rating"])
    conflicts = {}
    for (eid, comp), ratings in by_key.items():
        if len(ratings) > 1 and max(ratings) - min(ratings) >= settings["rating_conflict_gap"]:
            conflicts.setdefault(eid, []).append(comp)
    return conflicts


def gate_interview(r, as_of, settings):
    rid = f"{r.get('employee_id')}:{r.get('competency')}:{r.get('reviewer_role')}"
    status, why = check_event_time(r.get("event_time"), as_of)
    if status == "excluded_as_of":
        return decision("interview", rid, status, reasons=[why])
    lo, hi = settings["rating_scale"]
    reasons = [why] if status == "bad" else []
    if not r.get("employee_id"):
        reasons.append("missing_mandatory:employee_id")
    if not isinstance(r.get("rating"), int) or isinstance(r.get("rating"), bool) or not (lo <= r["rating"] <= hi):
        reasons.append(f"rating_out_of_range:{r.get('rating')}")
    if not r.get("competency"):
        reasons.append("missing_mandatory:competency")
    masked, flags, sens = inspect_text(r.get("comment", ""), settings)
    reasons += sens
    if reasons:
        return decision("interview", rid, "quarantine", reasons=reasons, flags=flags)
    clean = dict(r)
    clean["comment"] = masked
    return decision("interview", rid, "pass_flagged" if flags else "pass", flags=flags, clean=clean)


def gate_week1(n, index, as_of, settings):
    rid = f"{n.get('employee_id')}:week1:{index}"
    status, why = check_event_time(n.get("event_time"), as_of)
    if status == "excluded_as_of":
        return decision("week1", rid, status, reasons=[why])
    reasons = [why] if status == "bad" else []
    if not n.get("employee_id"):
        reasons.append("missing_mandatory:employee_id")
    if not n.get("note"):
        reasons.append("missing_mandatory:note")
    masked, flags, sens = inspect_text(n.get("note", ""), settings)
    reasons += sens
    if reasons:
        return decision("week1", rid, "quarantine", reasons=reasons, flags=flags)
    clean = dict(n)
    clean["note"] = masked
    return decision("week1", rid, "pass_flagged" if flags else "pass", flags=flags, clean=clean)


def gate_poc(b, jd_index, as_of, settings):
    rid = b.get("brief_id", "<missing>")
    status, why = check_event_time(b.get("event_time"), as_of)
    if status == "excluded_as_of":
        return decision("poc_brief", rid, status, reasons=[why])
    reasons = [why] if status == "bad" else []
    if not b.get("employee_id"):
        reasons.append("missing_mandatory:employee_id")
    stack = b.get("required_stack")
    if not stack:
        reasons.append("missing_mandatory:required_stack")
    elif not isinstance(stack, list) or not all(isinstance(s, str) and s.strip() for s in stack):
        reasons.append("invalid_required_stack")
    deadline = parse_date(b.get("deadline"))
    if deadline is None:
        reasons.append(f"invalid_deadline:{b.get('deadline')}")
    elif deadline < as_of:
        reasons.append(f"deadline_in_past:{b.get('deadline')}")
    if b.get("target_jd_id") not in jd_index:
        reasons.append(f"unknown_jd:{b.get('target_jd_id')}")
    masked, flags, sens = inspect_text(b.get("title", ""), settings)
    reasons += sens
    if reasons:
        return decision("poc_brief", rid, "quarantine", reasons=reasons, flags=flags)
    clean = dict(b)
    clean["title"] = masked
    return decision("poc_brief", rid, "pass_flagged" if flags else "pass", flags=flags, clean=clean)


def gate_schedule(e, known_employees, as_of, settings):
    rid = f"{e.get('employee_id')}:{e.get('event_type')}:{e.get('start_date')}"
    status, why = check_event_time(e.get("event_time"), as_of)
    if status == "excluded_as_of":
        return decision("schedule", rid, status, reasons=[why])
    reasons = [why] if status == "bad" else []
    if e.get("event_type") not in CAPACITY_EVENT_TYPES:
        reasons.append(f"unknown_event_type:{e.get('event_type')}")
    start, end = parse_date(e.get("start_date")), parse_date(e.get("end_date"))
    if start is None or end is None:
        reasons.append("invalid_date")
    elif end < start:
        reasons.append(f"invalid_date_range:end {e.get('end_date')} before start {e.get('start_date')}")
    try:
        hours = float(e.get("learning_hours_per_week"))
        if hours < 0 or hours > settings["base_learning_hours_per_week"]:
            reasons.append(f"hours_out_of_range:{hours}")
    except (TypeError, ValueError):
        reasons.append("invalid_hours")
    if e.get("employee_id") not in known_employees:
        reasons.append(f"unknown_employee:{e.get('employee_id')}")
    if reasons:
        return decision("schedule", rid, "quarantine", reasons=reasons)
    return decision("schedule", rid, "pass", clean=dict(e))


def gate_doc(name, text, settings, as_of=None):
    header = {}
    for key in ["DOC-ID", "EMPLOYEE", "TYPE", "DATE", "CONFIDENTIAL"]:
        m = re.search(rf"\b{re.escape(key)}:\s*([^\s]+)", text)
        if m:
            header[key] = m.group(1).rstrip(",")
    rid = header.get("DOC-ID", name)
    masked, flags, reasons = inspect_text(text, settings)
    reasons = list(reasons)
    if not header.get("EMPLOYEE"):
        reasons.append("missing_mandatory:EMPLOYEE")
    if as_of is not None:
        if "DATE" not in header:
            flags.append("missing_doc_date")
        else:
            doc_date = parse_date(header["DATE"])
            if doc_date is None:
                reasons.append(f"invalid_doc_date:{header['DATE']}")
            elif doc_date > as_of:
                return decision("adhoc_doc", rid, "excluded_as_of", reasons=[f"DATE {header['DATE']} after as-of"])
    if "DOC-ID" not in header:
        flags.append("missing_doc_id")
    if reasons:
        return decision("adhoc_doc", rid, "quarantine", reasons=reasons, flags=flags)
    clean = {"doc_id": rid, "source_file": name, "header": header, "text": masked}
    return decision("adhoc_doc", rid, "pass_flagged" if flags else "pass", flags=flags, clean=clean)


# ---------------------------------------------------------- orchestration
def _hold_orphans(decisions, employee_of, usable_profiles):
    """Records about an employee whose profile was not accepted are held with it. Without this, interview
    feedback or notes about a quarantined person would flow on into silver."""
    for d in decisions:
        if d["status"] in STATUS_USABLE and d["clean"] is not None:
            eid = employee_of(d["clean"])
            if eid not in usable_profiles:
                d["status"] = "quarantine"
                d["reasons"].append(f"orphan_employee:{eid} (profile not accepted)")
                d["clean"] = None


def run_gates(run_id, raw, jd_catalog, learning, as_of, settings, audit):
    """Apply every gate to the raw inputs. Returns accepted (clean) records per kind and all decisions."""
    decisions = []
    jd_index = {j["jd_id"]: j for j in jd_catalog}
    catalog_errors = validate_catalogs(jd_catalog, learning)
    if catalog_errors:
        audit.event("quality", "failed", reason="catalog_invalid", errors=catalog_errors)
        raise ValueError("catalog validation failed: " + "; ".join(catalog_errors))

    profiles = [gate_profile(p, jd_index, as_of, settings) for p in raw["profiles"]]
    decisions += profiles
    usable_profiles = {d["record_id"]: d for d in profiles if d["status"] in STATUS_USABLE}
    profile_by_id = {d["record_id"]: d for d in profiles}

    interviews = [gate_interview(r, as_of, settings) for r in raw["interviews"]]
    # Conflicts are judged on every well-formed review, including those of employees whose profile failed:
    # contradictory feedback is one of the reasons a record is held, so it must be recorded.
    conflicts = feedback_conflicts([d["clean"] for d in interviews if d["clean"]], settings)
    for eid, comps in conflicts.items():
        target = profile_by_id.get(eid)
        if target is None:
            continue
        if target["status"] in STATUS_USABLE:
            target["flags"].append("feedback_conflict:" + ",".join(sorted(comps)))
            target["status"] = "pass_flagged"
            audit.event("quality", "flag", kind="feedback_conflict", employee_id=eid, competencies=sorted(comps))
        elif target["status"] == "quarantine":
            target["reasons"].append("contradictory_feedback:" + ",".join(sorted(comps)))
            audit.event("quality", "flag", kind="contradictory_feedback", employee_id=eid,
                        competencies=sorted(comps))
    _hold_orphans(interviews, lambda c: c["employee_id"], usable_profiles)
    decisions += interviews

    week1 = [gate_week1(n, i, as_of, settings) for i, n in enumerate(raw["week1"])]
    _hold_orphans(week1, lambda c: c["employee_id"], usable_profiles)
    decisions += week1
    pocs = [gate_poc(b, jd_index, as_of, settings) for b in raw["pocs"]]
    _hold_orphans(pocs, lambda c: c["employee_id"], usable_profiles)
    decisions += pocs
    schedule = [gate_schedule(e, set(usable_profiles), as_of, settings) for e in raw["schedule"]]
    decisions += schedule
    docs = [gate_doc(name, text, settings, as_of) for name, text in raw["docs"].items()]
    _hold_orphans(docs, lambda c: c["header"].get("EMPLOYEE"), usable_profiles)
    decisions += docs

    # employees with no valid schedule rows use the base capacity; that is a flagged fallback
    valid_schedule_emp = {d["clean"]["employee_id"] for d in schedule if d["status"] == "pass"}
    for eid, d in usable_profiles.items():
        if eid not in valid_schedule_emp:
            d["flags"].append("schedule_feed_missing:fallback_base_capacity")
            d["status"] = "pass_flagged"
            audit.event("quality", "flag", kind="schedule_fallback", employee_id=eid)

    accepted = {
        # flags travel with the record, so the planner and the feature step can respect them
        "profiles": [dict(d["clean"], flags=d["flags"]) for d in usable_profiles.values()],
        "interviews": [d["clean"] for d in interviews if d["status"] in STATUS_USABLE],
        "week1": [d["clean"] for d in week1 if d["status"] in STATUS_USABLE],
        "pocs": [d["clean"] for d in pocs if d["status"] in STATUS_USABLE],
        "schedule": [d["clean"] for d in schedule if d["status"] in STATUS_USABLE],
        "docs": [d["clean"] for d in docs if d["status"] in STATUS_USABLE],
    }
    quarantined = [d for d in decisions if d["status"] == "quarantine"]
    _write_quality_outputs(run_id, decisions, quarantined, audit)
    summary = {}
    for d in decisions:
        summary[d["status"]] = summary.get(d["status"], 0) + 1
    audit.event("quality", "completed", counts=summary, quarantined=len(quarantined))
    return accepted, decisions, summary


def _write_quality_outputs(run_id, decisions, quarantined, audit):
    qdir = ensure_dir(path("quarantine", run_id))
    queue = []
    for d in quarantined:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{d['kind']}__{d['record_id']}")
        routing = route_for(d["reasons"])
        # reasons, routing and a fingerprint only: the raw content stays in the restricted bronze layer
        write_json(os.path.join(qdir, safe + ".json"),
                   {"kind": d["kind"], "record_id": d["record_id"], "reasons": d["reasons"],
                    "flags": d["flags"], "routing": routing,
                    "decision_sha256": sha256_obj({"record_id": d["record_id"], "reasons": d["reasons"]})})
        queue.append({"kind": d["kind"], "record_id": d["record_id"], "reasons": d["reasons"],
                      "routing": routing, "state": "open"})
        audit.event("quality", "quarantined", kind=d["kind"], record_id=d["record_id"], reasons=d["reasons"])
    for d in decisions:
        if d["status"] in ("pass", "pass_flagged"):
            audit.event("quality", d["status"], kind=d["kind"], record_id=d["record_id"], flags=d["flags"])
            conflict = [f for f in d["flags"] if f.startswith("feedback_conflict")]
            if conflict:
                queue.append({"kind": d["kind"], "record_id": d["record_id"], "reasons": conflict,
                              "routing": route_for(["contradictory_feedback"]), "state": "open",
                              "note": "plan is held for human review until the ratings are reconciled"})
    write_json(os.path.join(qdir, "review_queue.json"), {"run_id": run_id, "items": queue})
    qdir_silver = ensure_dir(path("lake", "quality", run_id))
    write_json(os.path.join(qdir_silver, "decisions.json"),
               [{k: v for k, v in d.items() if k != "clean"} for d in decisions])
