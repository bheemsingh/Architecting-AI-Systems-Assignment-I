"""Shared feature logic used by BOTH the offline snapshot and the online lookup.

Skew prevention: there is exactly one implementation (compute_features) and one registry. The offline builder
and the online service both call it with the same as-of date and the same silver inputs.

Leakage prevention: only records with event_time <= as_of are used (checked again here, not only in the
gates). Post-training scores, PoC outcomes and promotion results are not in the whitelist, so they can never
become a feature.

Fairness: fit and gap features never read leave, shift or calendar data. Those inputs only affect the
capacity features, which change the timeline but never the fit or readiness score.
"""
import datetime as dt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FEATURE_VERSION = "1.1.0"   # 1.1.0: interview strength over mapped competencies; capacity window starts at plan start
HORIZON_WEEKS = 13   # window used for capacity and high-load features

REGISTRY = [
    {"name": "jd_skill_coverage", "sources": "profiles.skills, jd_catalog(target).required_skills",
     "formula": "|required ∩ skills| / |required|", "group": "fitment",
     "skew": "single function, shared by offline and online", "leakage": "skills as of event_time <= as_of"},
    {"name": "jd_text_similarity", "sources": "profiles.skills, jd_catalog(target)",
     "formula": "cosine(TF-IDF(skills), TF-IDF(JD role + required skills))", "group": "fitment",
     "skew": "same vectoriser settings in both paths", "leakage": "no outcome data"},
    {"name": "interview_strength", "sources": "interviews (as_of filtered)",
     "formula": "mean(rating) over mapped competencies; None if no reviews", "group": "fitment",
     "skew": "shared", "leakage": "reviews with event_time <= as_of only"},
    {"name": "improvement_severity", "sources": "interviews (as_of filtered)",
     "formula": "mean(max(0, weak - rating) / (weak - min_rating))", "group": "gap",
     "skew": "shared", "leakage": "reviews with event_time <= as_of only"},
    {"name": "week1_unsaid_delta", "sources": "week1 reconciliation",
     "formula": "count(not_in_jd) / count(all responsibilities)", "group": "gap",
     "skew": "shared", "leakage": "notes with event_time <= as_of only"},
    {"name": "promotion_readiness_gap", "sources": "profiles.skills, target JD",
     "formula": "|target required - skills| / |target required|", "group": "gap",
     "skew": "shared", "leakage": "no outcome data"},
    {"name": "appraisal_score_norm", "sources": "profiles.appraisal_ratings",
     "formula": "mean(rating) / rating_max", "group": "gap",
     "skew": "shared", "leakage": "prior-year appraisals only (year < as_of year)"},
    {"name": "stack_delta_count", "sources": "poc briefs, target JD, profiles.skills",
     "formula": "|target stack - skills|", "group": "stack",
     "skew": "shared", "leakage": "brief with event_time <= as_of"},
    {"name": "ramp_urgency", "sources": "stack_delta_count, poc deadline",
     "formula": "min(1, stack_delta_count / max(1, weeks_to_deadline))", "group": "stack",
     "skew": "shared", "leakage": "deadline as known at as_of"},
    {"name": "weekly_capacity_mean", "sources": "schedule events (as_of filtered), base hours, plan start",
     "formula": "mean(capacity_w) over 13 weeks from the plan start", "group": "capacity",
     "skew": "one helper (capacity_features) shared by batch, listener and online row",
     "leakage": "events with event_time <= as_of"},
    {"name": "high_load_weeks", "sources": "schedule events (as_of filtered), plan start",
     "formula": "count(weeks with capacity < base) in the same 13 weeks", "group": "capacity",
     "skew": "one helper (capacity_features) shared by batch, listener and online row",
     "leakage": "events with event_time <= as_of"},
]
FEATURE_WHITELIST = {r["name"] for r in REGISTRY}


def _d(s):
    return dt.date.fromisoformat(s)


def capacity_profile(events, start, weeks, base):
    """Learning hours available in each week. An event reduces the week to its learning_hours_per_week
    when it overlaps the week (the lowest value wins if events overlap)."""
    profile = []
    for w in range(weeks):
        ws = start + dt.timedelta(days=7 * w)
        we = ws + dt.timedelta(days=6)
        hours = base
        for e in events:
            if _d(e["start_date"]) <= we and _d(e["end_date"]) >= ws:
                hours = min(hours, e["learning_hours_per_week"])
        profile.append(hours)
    return profile


CAPACITY_FEATURES = ("weekly_capacity_mean", "high_load_weeks")
FIT_AND_GAP_FEATURES = ("jd_skill_coverage", "jd_text_similarity", "interview_strength", "improvement_severity",
                        "week1_unsaid_delta", "promotion_readiness_gap", "appraisal_score_norm",
                        "stack_delta_count", "ramp_urgency")


def capacity_features(events, plan_start, base):
    """The two capacity features, from the schedule events known for one employee. This is the only place they
    are computed: the batch run, the event listener and the online row all call it, so they cannot drift apart.
    The window starts on the plan start date, the same start the plan itself uses."""
    cap = capacity_profile(events, plan_start, HORIZON_WEEKS, base)
    return {"weekly_capacity_mean": round(sum(cap) / len(cap), 4),
            "high_load_weeks": sum(1 for h in cap if h < base)}


def compute_features(profile, silver, jd_index, as_of, settings, poc=None):
    """One employee's feature vector at as_of. Returns (features, fitment_inputs_used)."""
    base = settings["base_learning_hours_per_week"]
    weak = settings["competency_weak_below"]
    lo, hi = settings["rating_scale"]
    eid = profile["employee_id"]
    target = jd_index[profile["target_jd_id"]]
    required = set(target["required_skills"])
    skills = set(profile["skills"])

    # --- fitment: skills, interview and text similarity (no schedule data)
    covered = required & skills
    coverage = len(covered) / len(required) if required else 0.0
    profile_text = " ".join(sorted(skills))
    jd_text = target["role_name"] + " " + " ".join(sorted(required))
    tfidf = TfidfVectorizer(token_pattern=r"[^ ]+").fit([jd_text, profile_text])
    similarity = float(cosine_similarity(tfidf.transform([profile_text]), tfidf.transform([jd_text]))[0][0])

    # only reviews of competencies the dictionary recognises (unmapped labels cannot be compared with the JD)
    reviews = [r for r in silver["interviews"]
               if r["employee_id"] == eid and r["event_time"] <= as_of and r.get("mapped", True)]
    interview_strength = (sum(r["rating"] for r in reviews) / len(reviews)) if reviews else None
    severity = (sum(max(0, weak - r["rating"]) / (weak - lo) for r in reviews) / len(reviews)) if reviews else 0.0

    # --- gap features
    notes = [r for r in silver["reconciliation"] if r["employee_id"] == eid and r["event_time"] <= as_of]
    unsaid_delta = (sum(1 for r in notes if r["jd_status"] == "not_in_jd") / len(notes)) if notes else 0.0
    readiness_gap = len(required - skills) / len(required) if required else 0.0
    # only appraisals from years before the as-of year (the current year's appraisal is an outcome)
    prior_ratings = [a["rating"] for a in profile.get("appraisal_ratings", [])
                     if a["year"] < _d(as_of).year]
    appraisal_norm = (sum(prior_ratings) / len(prior_ratings) / hi) if prior_ratings else None

    # --- stack and ramp-up
    if poc is not None and poc["event_time"] <= as_of:
        stack = set(poc["required_stack"])
        deadline = _d(poc["deadline"])
        weeks_to_deadline = max(1.0, (deadline - _d(as_of)).days / 7.0)
    else:
        stack = required
        weeks_to_deadline = float(HORIZON_WEEKS)
    stack_delta = len(stack - skills)
    ramp = min(1.0, stack_delta / weeks_to_deadline)

    # --- schedule and capacity (capacity only; never used for fitment)
    events = [e for e in silver["schedule"] if e["employee_id"] == eid and e["event_time"] <= as_of]
    capacity = capacity_features(events, _d(settings["plan_start"]), base)

    features = {
        "jd_skill_coverage": round(coverage, 4),
        "jd_text_similarity": round(similarity, 4),
        "interview_strength": None if interview_strength is None else round(interview_strength, 4),
        "improvement_severity": round(severity, 4),
        "week1_unsaid_delta": round(unsaid_delta, 4),
        "promotion_readiness_gap": round(readiness_gap, 4),
        "appraisal_score_norm": None if appraisal_norm is None else round(appraisal_norm, 4),
        "stack_delta_count": stack_delta,
        "ramp_urgency": round(ramp, 4),
        "weekly_capacity_mean": capacity["weekly_capacity_mean"],
        "high_load_weeks": capacity["high_load_weeks"],
    }
    unknown = set(features) - FEATURE_WHITELIST
    if unknown:
        raise ValueError(f"feature(s) not in the whitelist: {sorted(unknown)}")
    return features, {"fitment": ["skills", "interviews", "jd"], "capacity": ["schedule events"]}


def without_schedule(silver, employee_id):
    """A copy of the silver data with this employee's schedule events removed (leave, shifts, crunches)."""
    return dict(silver, schedule=[e for e in silver["schedule"] if e["employee_id"] != employee_id])


def fairness_counterfactual(profile, silver, jd_index, as_of, settings, poc=None):
    """Parity check for the fairness requirement. Recompute the features with every schedule event removed.
    Fit and gap features must be identical; only the capacity features may change. Returns the features that
    differ ({} means parity holds), as {name: (with_events, without_events)}."""
    with_events, _ = compute_features(profile, silver, jd_index, as_of, settings, poc=poc)
    without, _ = compute_features(profile, without_schedule(silver, profile["employee_id"]), jd_index, as_of,
                                  settings, poc=poc)
    return {k: (with_events[k], without[k]) for k in FIT_AND_GAP_FEATURES if with_events[k] != without[k]}


def feature_hash(features):
    from .common import sha256_obj
    return sha256_obj({"version": FEATURE_VERSION, "registry": REGISTRY, "features": features})
