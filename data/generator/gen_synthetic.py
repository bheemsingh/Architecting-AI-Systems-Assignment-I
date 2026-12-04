"""Step 1 - Synthetic L&D dataset (fictional people, no real personal data).

Writes the raw "landing zone" that the bronze layer ingests:
  raw/hr/profiles.json            employee profiles, resumes, appraisals, 360 feedback
  raw/hr/interview_feedback.json  structured interview reviews
  raw/hr/week1_notes.json         Week-1 "unsaid expectation" notes
  raw/poc/poc_briefs.json         PoC / assignment briefs (short notice)
  raw/catalog/jd_catalog.json     versioned job descriptions
  raw/catalog/learning_catalog.json  modules, prerequisites, evaluation templates
  raw/hrms/schedule_events.csv    leave, release crunch, shift and deadline events
  raw/adhoc/*.txt                 transcripts, KT documents, meeting notes

Cases:
  E1001  Case 1  new hire (onboarding)
  E2001  Case 2  internal promotion (current JD vs target JD)
  E3001  Case 3  work-stack shift / PoC on a new platform
  E4001  Case 4  intentionally malformed record (quality-gate test)

Run:  python -I gen_synthetic.py <project root>
"""
import csv
import json
import os
import sys

AS_OF = "2026-12-07"          # plan-generation date (Monday); features are computed as of this date


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)


def write_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text.strip() + "\n")


def jd_catalog():
    return [
        {"jd_id": "JD-SWE-v1", "role_name": "Software Engineer", "version": "1.0", "status": "retired",
         "effective_from": "2022-01-01",
         "required_skills": ["python", "sql", "git"]},
        {"jd_id": "JD-SWE-v3", "role_name": "Software Engineer", "version": "3.0", "status": "active",
         "effective_from": "2025-07-01",
         "required_skills": ["python", "sql", "git", "rest-apis", "unit-testing", "docker", "cloud", "agile",
                             "ci-cd"]},
        {"jd_id": "JD-SSWE-v2", "role_name": "Senior Software Engineer", "version": "2.0", "status": "active",
         "effective_from": "2026-04-01",
         "required_skills": ["python", "sql", "git", "rest-apis", "unit-testing", "docker", "kubernetes", "cloud",
                             "system-design", "mentoring", "technical-leadership", "ci-cd", "agile"]},
        {"jd_id": "JD-PLAT-DEV-v1", "role_name": "Cloud Platform Engineer", "version": "1.0", "status": "active",
         "effective_from": "2026-01-15",
         "required_skills": ["azure", "kubernetes", "terraform", "kafka", "docker", "ci-cd", "cloud"]},
    ]


def learning_catalog():
    def m(mid, title, skills, prereq, hours, deliverable, threshold, reviewer, tracks):
        return {"module_id": mid, "title": title, "skills": skills, "prerequisites": prereq,
                "hours": hours,
                "evaluation": {"deliverable": deliverable, "pass_threshold": threshold, "reviewer_role": reviewer},
                "tracks": tracks}
    modules = [
        m("L01", "Git branching and code review", ["git", "code-review"], [], 6,
          "Pull request with two reviewed commits", 70, "Tech Lead", ["NEW_HIRE", "PROMOTION", "ASSIGNMENT_POC"]),
        m("L02", "Python testing with pytest", ["unit-testing", "python"], ["L01"], 8,
          "Test suite with at least 80% coverage on a sample module", 70, "SME Assessor", ["NEW_HIRE", "PROMOTION"]),
        m("L03", "Docker fundamentals", ["docker"], ["L01"], 10,
          "Containerise a service and run it locally", 70, "SME Assessor",
          ["NEW_HIRE", "PROMOTION", "ASSIGNMENT_POC"]),
        m("L04", "Kubernetes basics", ["kubernetes"], ["L03"], 14,
          "Deploy a service to a cluster with a rolling update", 70, "SME Assessor",
          ["PROMOTION", "ASSIGNMENT_POC"]),
        m("L05", "Cloud foundations (Azure)", ["cloud", "azure"], [], 10,
          "Provision a resource group and a VM with the CLI", 70, "SME Assessor",
          ["NEW_HIRE", "ASSIGNMENT_POC"]),
        m("L06", "Azure Kubernetes Service", ["kubernetes", "azure"], ["L04", "L05"], 12,
          "Deploy an application on AKS with ingress", 75, "Manager", ["ASSIGNMENT_POC", "PROMOTION"]),
        m("L07", "Infrastructure as code (Terraform)", ["terraform"], ["L05"], 10,
          "Terraform module that creates an AKS cluster", 70, "SME Assessor", ["ASSIGNMENT_POC"]),
        m("L08", "Kafka streaming basics", ["kafka"], [], 10,
          "Producer and consumer demo with replay", 70, "SME Assessor", ["ASSIGNMENT_POC"]),
        m("L09", "System design fundamentals", ["system-design"], [], 12,
          "Design document reviewed against the rubric", 75, "Manager", ["PROMOTION"]),
        m("L10", "Mentoring and technical leadership", ["mentoring", "technical-leadership"], [], 8,
          "Mentoring plan and a log of two review sessions", 75, "Manager", ["PROMOTION"]),
        m("L11", "CI/CD with Jenkins", ["ci-cd", "jenkins"], ["L01"], 8,
          "Pipeline that runs build, test and deploy", 70, "SME Assessor",
          ["NEW_HIRE", "PROMOTION", "ASSIGNMENT_POC"]),
        m("L12", "Batch scheduling with Control-M", ["control-m", "batch"], [], 6,
          "Create and run a job chain in the sandbox", 70, "SME Assessor", ["NEW_HIRE"]),
        m("L13", "On-call and incident response", ["on-call", "incident-management"], [], 4,
          "Shadow two on-call handovers and write an RCA", 70, "Manager", ["NEW_HIRE"]),
        m("L14", "Spring Boot services", ["spring-boot", "java"], [], 10,
          "REST service with automated tests", 70, "SME Assessor", ["ASSIGNMENT_POC"]),
        m("L15", "Oracle to PostgreSQL migration", ["postgresql", "sql"], [], 8,
          "Migrate a schema and pass validation queries", 70, "SME Assessor", ["PROMOTION"]),
        m("L16", "PoC delivery and demo practice", ["poc-delivery"], ["L06"], 4,
          "Live 15-minute demo to the manager", 75, "Manager", ["ASSIGNMENT_POC"]),
        m("L17", "REST API design", ["rest-apis"], [], 6,
          "Design and review an API specification", 70, "SME Assessor", ["NEW_HIRE", "PROMOTION"]),
        m("L18", "Agile delivery", ["agile"], [], 4,
          "Plan one sprint and record the retrospective", 70, "Tech Lead", ["NEW_HIRE", "PROMOTION"]),
    ]
    # Assessment type and weighted rubric criteria per module (weights sum to 100). The pass threshold is the
    # minimum total score; the reviewer signs off the result.
    assessment_type = {
        "L01": "hands_on", "L02": "hands_on", "L03": "hands_on", "L04": "hands_on", "L05": "hands_on",
        "L06": "hands_on", "L07": "hands_on", "L08": "demo", "L09": "document_review",
        "L10": "document_review", "L11": "hands_on", "L12": "hands_on", "L13": "shadowing",
        "L14": "hands_on", "L15": "hands_on", "L16": "demo", "L17": "document_review", "L18": "hands_on",
    }
    rubrics = {
        "hands_on": [("Correctness of the result", 40), ("Completeness against the task", 30),
                     ("Good practice (tests, readability, safe defaults)", 20), ("Explanation of choices", 10)],
        "demo": [("Working demonstration", 40), ("Handling of failures and edge cases", 20),
                 ("Explanation of the design", 25), ("Clarity and time keeping", 15)],
        "document_review": [("Problem framing", 25), ("Quality of the design or plan", 35),
                            ("Trade-offs and risks discussed", 25), ("Clarity", 15)],
        "shadowing": [("Participation in the sessions", 30), ("Quality of the written record or RCA", 40),
                      ("Follow-up actions identified", 30)],
    }
    for mod in modules:
        kind = assessment_type[mod["module_id"]]
        mod["evaluation"]["type"] = kind
        mod["evaluation"]["criteria"] = [{"name": n, "weight": w} for n, w in rubrics[kind]]
    return {"rubric_version": "2026.3", "modules": modules}


def profiles():
    return [
        {  # Case 1 - new hire
            "employee_id": "E1001", "name": "Employee A (fictional)", "track": "NEW_HIRE",
            "current_role": "Software Engineer (joining)", "target_jd_id": "JD-SWE-v3",
            "jd_version": "3.0", "event_time": "2026-11-30",
            "resume_text": "Python developer with three years of experience building REST APIs in Flask. "
                           "Writes SQL reports, uses git daily, and writes unit tests with pytest. "
                           "Some exposure to Jenkins pipelines. Contact: a.candidate@example.com, 9876501234.",
            "current_skills": ["python", "sql", "git", "rest-apis", "unit-testing", "jenkins"],
            "appraisals": [], "feedback_360": [], "projects": [],
        },
        {  # Case 2 - internal promotion
            "employee_id": "E2001", "name": "Employee B (fictional)", "track": "PROMOTION",
            "current_role": "Software Engineer", "target_jd_id": "JD-SSWE-v2",
            "jd_version": "2.0", "event_time": "2026-11-30",
            "resume_text": "Backend engineer, five years in payments. Owns a reconciliation service.",
            "current_skills": ["python", "sql", "git", "rest-apis", "unit-testing", "docker", "cloud", "agile",
                               "ci-cd"],
            "appraisals": [
                {"year": 2024, "rating": 4, "comment": "Strong technical depth; delivers on time."},
                {"year": 2025, "rating": 4, "comment": "Needs to lead design reviews and mentor juniors."},
                # an outcome of the current year: must never be used to plan the preparation for it
                {"year": 2026, "rating": 2, "comment": "Promotion not granted in this cycle."}],
            "feedback_360": [
                {"from_role": "Peer", "text": "Good collaborator, mentoring is inconsistent.",
                 "event_time": "2026-10-15"},
                {"from_role": "Manager", "text": "Limited system design discussion in planning.",
                 "event_time": "2026-10-20"},
                # phone number inside nested free text: must be masked, not stored
                {"from_role": "Skip-level", "text": "Wants broader ownership. Contact +91 98123 45678.",
                 "event_time": "2026-11-02"},
                # dated after the as-of date and phrased as an outcome: must be excluded (leakage)
                {"from_role": "Manager", "text": "Outcome of the promotion review: not recommended.",
                 "event_time": "2027-01-10"}],
            "projects": [{"name": "Payments reconciliation v2", "outcome": "delivered on time"}],
        },
        {  # Case 3 - work-stack shift / PoC
            "employee_id": "E3001", "name": "Employee C (fictional)", "track": "ASSIGNMENT_POC",
            "current_role": "Backend Developer", "target_jd_id": "JD-PLAT-DEV-v1",
            "jd_version": "1.0", "event_time": "2026-11-30",
            "resume_text": "Java backend developer, Spring and Oracle, Jenkins pipelines.",
            "current_skills": ["java", "spring-boot", "oracle", "sql", "jenkins", "git"],
            "appraisals": [], "feedback_360": [], "projects": [],
        },
        {  # Case 4 - malformed record (missing JD version, exposed PII, retired JD, contradictory dates)
            "employee_id": "E4001", "name": "Employee D (fictional)", "track": "NEW_HIRE",
            "current_role": "Software Engineer (joining)", "target_jd_id": "JD-SWE-v1",
            "jd_version": None, "event_time": "2026-11-30",
            "resume_text": "Developer. PAN ABCDE1234F, Aadhaar 5678 1234 9012, phone 9123456789, "
                           "email d.person@example.com. Knows Python and git.",
            "current_skills": ["python", "git"],
            "appraisals": [], "feedback_360": [], "projects": [],
        },
    ]


def interview_feedback():
    return [
        {"employee_id": "E1001", "reviewer_role": "Hiring Manager", "competency": "python", "rating": 5,
         "comment": "Strong Python; clean code.", "event_time": "2026-11-20"},
        {"employee_id": "E1001", "reviewer_role": "Panel", "competency": "docker", "rating": 2,
         "comment": "Limited containerisation experience.", "event_time": "2026-11-20"},
        {"employee_id": "E1001", "reviewer_role": "Panel", "competency": "cloud", "rating": 2,
         "comment": "No cloud exposure yet.", "event_time": "2026-11-20"},
        {"employee_id": "E1001", "reviewer_role": "Panel", "competency": "system-design", "rating": 3,
         "comment": "Basic design answers.", "event_time": "2026-11-20"},
        {"employee_id": "E4001", "reviewer_role": "Panel A", "competency": "python", "rating": 5,
         "comment": "Excellent.", "event_time": "2026-11-21"},
        {"employee_id": "E4001", "reviewer_role": "Panel B", "competency": "python", "rating": 1,
         "comment": "Weak fundamentals.", "event_time": "2026-11-21"},
    ]


def week1_notes():
    return [
        {"employee_id": "E1001", "source": "buddy",
         "note": "Nightly batch jobs run on Control-M; the restart procedure is not in the JD and nobody has "
                 "documented it. You will need to be able to restart a failed chain.",
         "event_time": "2026-12-04"},
        {"employee_id": "E1001", "source": "manager",
         "note": "Informal expectation: join the on-call secondary rotation after week four. "
                 "Team is short-staffed.",
         "event_time": "2026-12-04"},
        {"employee_id": "E1001", "source": "team",
         "note": "Release branch Jenkins pipeline has legacy quirks; ask the release owner before editing jobs.",
         "event_time": "2026-12-05"},
        {"employee_id": "E1001", "source": "manager",
         "note": "Result of a post-training assessment dated next year.", "event_time": "2027-03-01"},
    ]


def poc_briefs():
    return [
        {"brief_id": "POC-2026-07", "employee_id": "E3001", "title": "Customer event streaming PoC",
         "target_jd_id": "JD-PLAT-DEV-v1", "deadline": "2027-02-05",
         "required_stack": ["azure", "kubernetes", "terraform", "kafka", "docker"],
         "event_time": "2026-12-01", "source_doc": "adhoc/poc_kickoff_transcript.txt"},
    ]


def schedule_events():
    # event_time = when the event became known (approval or notice). Used for as-of filtering.
    return [
        {"employee_id": "E2001", "event_type": "release_crunch", "start_date": "2026-12-14",
         "end_date": "2026-12-25", "learning_hours_per_week": 2, "event_time": "2026-12-01", "source": "release-calendar"},
        {"employee_id": "E3001", "event_type": "approved_leave", "start_date": "2027-01-04",
         "end_date": "2027-01-08", "learning_hours_per_week": 1.5, "event_time": "2026-11-25", "source": "hrms"},
        {"employee_id": "E4001", "event_type": "approved_leave", "start_date": "2027-01-10",
         "end_date": "2027-01-02", "learning_hours_per_week": 1.5, "event_time": "2026-11-25", "source": "hrms"},
    ]


def adhoc_docs():
    return {
        "adhoc/kt_handover_E1001.txt": """
DOC-ID: KT-0231   EMPLOYEE: E1001   TYPE: KT document   DATE: 2026-12-03
Handover of the reconciliation batch. Nightly Control-M chain 'recon_nightly' must be restarted by hand
after a DB timeout. Connection string kept in the team wiki (password=not-recorded-here).
Open item: the release owner has the Jenkins credentials list; ask before changing any job.
""",
        "adhoc/meeting_notes_E2001.txt": """
DOC-ID: MN-1177   EMPLOYEE: E2001   TYPE: meeting notes   DATE: 2026-11-28   CONFIDENTIAL: promotion committee
Committee discussion: strong delivery; wants evidence of system design ownership and of mentoring two
engineers before the senior promotion review.
""",
        "adhoc/poc_kickoff_transcript.txt": """
DOC-ID: TR-0455   EMPLOYEE: E3001   TYPE: transcript   DATE: 2026-12-01
Manager: We need a streaming PoC on AKS with Terraform and Kafka by 5 February. You will move off the Java
stack for this. Demo to the platform board at the end. Learning time is about six hours a week.
""",
    }


def main(root):
    raw = os.path.join(root, "data", "raw")
    write_json(os.path.join(raw, "catalog", "jd_catalog.json"), jd_catalog())
    write_json(os.path.join(raw, "catalog", "learning_catalog.json"), learning_catalog())
    write_json(os.path.join(raw, "hr", "profiles.json"), profiles())
    write_json(os.path.join(raw, "hr", "interview_feedback.json"), interview_feedback())
    write_json(os.path.join(raw, "hr", "week1_notes.json"), week1_notes())
    write_json(os.path.join(raw, "poc", "poc_briefs.json"), poc_briefs())
    os.makedirs(os.path.join(raw, "hrms"), exist_ok=True)
    with open(os.path.join(raw, "hrms", "schedule_events.csv"), "w", newline="", encoding="utf-8") as fh:
        rows = schedule_events()
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for rel, text in adhoc_docs().items():
        write_text(os.path.join(raw, rel), text)
    # module completion feed used by the drift / slippage monitor (observed after the plan was made)
    with open(os.path.join(raw, "hrms", "plan_progress.csv"), "w", newline="", encoding="utf-8") as fh:
        rows = [{"employee_id": "E3001", "module_id": "L05", "actual_end_date": "2027-01-10",
                 "event_time": "2027-01-11"},
                {"employee_id": "E2001", "module_id": "L10", "actual_end_date": "2027-01-15",
                 "event_time": "2027-01-16"},
                {"employee_id": "E2001", "module_id": "L04", "actual_end_date": "2027-02-05",
                 "event_time": "2027-02-06"}]
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("Synthetic dataset written to", raw)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
