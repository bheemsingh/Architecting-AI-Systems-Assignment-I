"""Silver layer: structured, normalised records with source provenance.

Unstructured inputs (resumes, appraisals, 360 comments, Week-1 notes, adhoc documents) are parsed with the
skill dictionary and responsibility map from config/settings.json. Every extracted fact keeps its source
document, field and event time, so each skill can be traced back to its evidence.
"""
import re

from .common import ensure_dir, path, write_json


def _pattern(term):
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(term.lower()) + r"(?![A-Za-z0-9])")


class Dictionary:
    """Canonical skills and their synonyms, with compiled matchers."""

    def __init__(self, settings):
        self.skills = settings["skill_dictionary"]
        self.implications = settings["skill_implications"]
        self.responsibilities = settings["unsaid_responsibility_map"]
        self._skill_matchers = {c: [(s, _pattern(s)) for s in [c] + syns]
                                for c, syns in self.skills.items()}
        self._resp_matchers = {r: [_pattern(s) for s in syns]
                               for r, syns in self.responsibilities.items()}

    def normalise_label(self, label):
        """Map one declared label to a canonical skill, or None if unknown."""
        low = (label or "").strip().lower()
        for canon, syns in self.skills.items():
            if low == canon or low in syns:
                return canon
        return None

    def extract(self, text, source):
        """Skills found in free text, with the matched term and source for provenance."""
        low = (text or "").lower()
        found = {}
        for canon, matchers in self._skill_matchers.items():
            for term, rx in matchers:
                if rx.search(low):
                    found.setdefault(canon, []).append({"matched": term, "source": source})
                    break
        return found

    def responsibilities_in(self, text):
        low = (text or "").lower()
        return sorted(r for r, rxs in self._resp_matchers.items() if any(rx.search(low) for rx in rxs))

    def with_implications(self, skills):
        out = set(skills)
        changed = True
        while changed:
            changed = False
            for s in list(out):
                for implied in self.implications.get(s, []):
                    if implied not in out:
                        out.add(implied)
                        changed = True
        return out


def build_silver(accepted, jd_index, dictionary, run_id):
    """Normalise accepted records. Returns the silver tables (also written to lake/silver/<run_id>)."""
    unmapped = []
    profiles = {}
    for p in accepted["profiles"]:
        eid = p["employee_id"]
        declared = []
        for label in p["current_skills"]:
            canon = dictionary.normalise_label(label)
            if canon is None:
                unmapped.append({"employee_id": eid, "label": label})
            else:
                declared.append(canon)
        resume_hits = dictionary.extract(p.get("resume_text", ""), "resume_text")
        skills = dictionary.with_implications(set(declared) | set(resume_hits))

        # development evidence: skills named in appraisals and 360 feedback (used to target gaps)
        dev_hits = {}
        for a in p.get("appraisals", []):
            for k, v in dictionary.extract(a.get("comment", ""), f"appraisal:{a.get('year')}").items():
                dev_hits.setdefault(k, []).extend(v)
        for f in p.get("feedback_360", []):
            for k, v in dictionary.extract(f.get("text", ""), f"360:{f.get('from_role')}").items():
                dev_hits.setdefault(k, []).extend(v)

        profiles[eid] = {
            "employee_id": eid,
            "track": p["track"],
            "current_role": p.get("current_role"),
            "target_jd_id": p["target_jd_id"],
            "jd_version": p["jd_version"],
            "skills": sorted(skills),
            "skill_provenance": {k: resume_hits.get(k, [{"matched": "declared", "source": "hr_profile"}])
                                 for k in sorted(skills)},
            "development_evidence": {k: v for k, v in sorted(dev_hits.items())},
            "appraisal_ratings": [{"year": a["year"], "rating": a["rating"]} for a in p.get("appraisals", [])],
            "projects": p.get("projects", []),
            "flags": p.get("flags", []),
        }

    interviews = []
    for r in accepted["interviews"]:
        canon = dictionary.normalise_label(r["competency"])
        interviews.append({"employee_id": r["employee_id"], "competency": canon or r["competency"],
                           "rating": r["rating"], "reviewer_role": r["reviewer_role"],
                           "event_time": r["event_time"], "mapped": canon is not None})

    week1 = []
    for i, n in enumerate(accepted["week1"]):
        for resp in dictionary.responsibilities_in(n["note"]):
            week1.append({"employee_id": n["employee_id"], "responsibility": resp, "source_role": n["source"],
                          "event_time": n["event_time"], "source": f"week1_notes[{i}]"})

    pocs = []
    for b in accepted["pocs"]:
        stack = []
        for label in b["required_stack"]:
            canon = dictionary.normalise_label(label)
            stack.append(canon or label.lower())
        pocs.append({"brief_id": b["brief_id"], "employee_id": b["employee_id"], "target_jd_id": b["target_jd_id"],
                     "deadline": b["deadline"], "required_stack": stack, "event_time": b["event_time"],
                     "source_doc": b.get("source_doc")})

    docs = []
    for d in accepted["docs"]:
        hits = dictionary.extract(d["text"], d["doc_id"])
        docs.append({"doc_id": d["doc_id"], "employee_id": d["header"].get("EMPLOYEE"),
                     "doc_type": d["header"].get("TYPE"), "date": d["header"].get("DATE"),
                     "confidential": d["header"].get("CONFIDENTIAL") is not None,
                     "skills": sorted(hits), "source_file": d["source_file"]})

    schedule = [{"employee_id": e["employee_id"], "event_type": e["event_type"], "start_date": e["start_date"],
                 "end_date": e["end_date"], "learning_hours_per_week": float(e["learning_hours_per_week"]),
                 "event_time": e["event_time"], "source": e.get("source")} for e in accepted["schedule"]]

    # PoC reconciliation: each stack item in the brief should be mentioned in the employee's documents
    for poc in pocs:
        doc_skills = set()
        for d in docs:
            if d["employee_id"] == poc["employee_id"]:
                doc_skills |= set(d["skills"])
        poc["stack_confirmed_by_documents"] = [s for s in poc["required_stack"] if s in doc_skills]
        poc["stack_unconfirmed"] = [s for s in poc["required_stack"] if s not in doc_skills]

    reconciliation = reconcile_week1(profiles, week1, jd_index, dictionary)

    silver = {"profiles": profiles, "interviews": interviews, "week1": week1, "reconciliation": reconciliation,
              "pocs": pocs, "docs": docs, "schedule": schedule, "unmapped_labels": unmapped}
    out = ensure_dir(path("lake", "silver", run_id))
    for name, obj in silver.items():
        write_json(f"{out}/{name}.json", obj)
    return silver


def reconcile_week1(profiles, week1, jd_index, dictionary):
    """Compare Week-1 responsibilities with the formal JD.

    in_jd       - the responsibility maps to a skill the JD already requires
    not_in_jd   - the responsibility is an unsaid expectation outside the JD (a documentation gap)
    """
    out = []
    for item in week1:
        profile = profiles.get(item["employee_id"])
        if profile is None:
            continue
        jd = jd_index.get(profile["target_jd_id"])
        required = set(jd["required_skills"]) if jd else set()
        skill = item["responsibility"]
        implied = dictionary.with_implications({skill})
        status = "in_jd" if implied & required else "not_in_jd"
        out.append({"employee_id": item["employee_id"], "responsibility": skill, "jd_status": status,
                    "already_has_skill": bool(implied & set(profile["skills"])),
                    "source": item["source"], "event_time": item["event_time"]})
    return out
