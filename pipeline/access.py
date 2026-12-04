"""Role-based views of a plan (data minimisation and RBAC).

The same plan is shown differently to each role:
  employee       - own plan: modules, dates, evaluation criteria; gap names only, no evidence sources
  ld_partner     - module sequence and dates; no assessment evidence and no personal evidence
  sme_assessor   - evaluation criteria only, under a pseudonymous ID (no name, no evidence)
  manager        - plan with gap evidence from appraisal and 360 feedback; interview evidence is hidden
  hr_committee   - full plan with all evidence sources and flags (promotion committee inputs)

Evidence from interviews, appraisals and 360 feedback is never shown to the employee, the L&D partner or the
SME assessor.
"""
import hashlib

INTERNAL_FLAG_PREFIXES = ("pii_masked", "feedback_conflict", "planner_notes", "feedback_360_excluded",
                          "appraisals_excluded")
ROLES = ["employee", "ld_partner", "sme_assessor", "manager", "hr_committee"]


def _pseudonym(employee_id):
    return "P-" + hashlib.sha256(employee_id.encode("utf-8")).hexdigest()[:10]


def _module_view(m, keep_gaps):
    view = {"module_id": m["module_id"], "title": m["title"], "hours": m["hours"],
            "start_date": m["start_date"], "end_date": m["end_date"],
            "evaluation": m["evaluation_checkpoint"]}
    if keep_gaps is not None:
        view["covers_gaps"] = keep_gaps(m)
    return view


def redact(plan, role):
    if role not in ROLES:
        raise PermissionError(f"unknown role {role}")
    base = {"plan_id": plan["plan_id"], "version": plan.get("version"), "status": plan["status"],
            "as_of": plan["as_of"]}

    if role == "sme_assessor":
        pseudo = _pseudonym(plan["employee_id"])
        return {"plan_id": "PLN-" + pseudo, "version": plan.get("version"), "status": plan["status"],
                "as_of": plan["as_of"], "subject": pseudo,
                "evaluations": [{"module_id": m["module_id"], "title": m["title"],
                                 "evaluation": m["evaluation_checkpoint"]} for m in plan["modules"]]}

    if role == "employee":
        gap_names = lambda m: sorted(m["covers_gaps"])  # names only, never the evidence behind them
        flags = [f for f in plan["flags"] if not f.startswith(INTERNAL_FLAG_PREFIXES)]
        return dict(base, employee_id=plan["employee_id"], track=plan["track"], total_hours=plan["total_hours"],
                    plan_end=plan["plan_end"], flags=flags,
                    modules=[_module_view(m, gap_names) for m in plan["modules"]],
                    poc=plan.get("poc"))

    if role == "ld_partner":
        return dict(base, track=plan["track"], total_hours=plan["total_hours"], plan_end=plan["plan_end"],
                    modules=[_module_view(m, None) for m in plan["modules"]])

    # manager and hr_committee see the evidence sources
    def gap_with_sources(m):
        return sorted(m["covers_gaps"])

    gaps = [{"skill": g["skill"], "sources": g["sources"]} for g in plan["gaps"]]
    if role == "manager":
        gaps = [{"skill": g["skill"], "sources": [s for s in g["sources"] if not s.startswith("interview:")]}
                for g in gaps]
    flags = plan["flags"] if role == "hr_committee" else \
        [f for f in plan["flags"] if not f.startswith(INTERNAL_FLAG_PREFIXES)]
    return dict(base, employee_id=plan["employee_id"], track=plan["track"], total_hours=plan["total_hours"],
                plan_end=plan["plan_end"], flags=flags, gaps=gaps, poc=plan.get("poc"),
                modules=[_module_view(m, gap_with_sources) for m in plan["modules"]])
