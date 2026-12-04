"""Tests for the quality gates, leakage, skew, fairness, planning, scheduling, versioning and monitoring.

Run:  python -I -m unittest discover -s tests -p "test_*.py" -v   (from the project root)
Unit tests are read-only. The end-to-end test copies the project to a temporary folder first.
"""
import csv
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from pipeline.access import redact  # noqa: E402
from pipeline.common import load_settings, read_json  # noqa: E402
from pipeline.features import FEATURE_WHITELIST, compute_features  # noqa: E402
from pipeline.planner import select_modules  # noqa: E402
from pipeline.quality import gate_profile, gate_week1, gate_schedule, inspect_text, validate_catalogs  # noqa: E402
from pipeline.store import VectorIndex  # noqa: E402

SETTINGS = load_settings()
AS_OF = dt.date.fromisoformat(SETTINGS["as_of"])
RAW = os.path.join(ROOT, "data", "raw")
JD = {j["jd_id"]: j for j in read_json(os.path.join(RAW, "catalog", "jd_catalog.json"))}
LEARNING = read_json(os.path.join(RAW, "catalog", "learning_catalog.json"))
PROFILES = {p["employee_id"]: p for p in read_json(os.path.join(RAW, "hr", "profiles.json"))}


def _empty_silver(**kw):
    base = {"interviews": [], "reconciliation": [], "schedule": [], "pocs": []}
    base.update(kw)
    return base


class QualityGateTests(unittest.TestCase):
    def test_malformed_record_is_quarantined_with_all_reasons(self):
        d = gate_profile(PROFILES["E4001"], JD, AS_OF, SETTINGS)
        self.assertEqual(d["status"], "quarantine")
        reasons = " ".join(d["reasons"])
        for expected in ["missing_mandatory:jd_version", "jd_retired:JD-SWE-v1",
                         "sensitive_identifier:PAN", "sensitive_identifier:AADHAAR"]:
            self.assertIn(expected, reasons)

    def test_pii_is_masked_and_record_passes(self):
        d = gate_profile(PROFILES["E1001"], JD, AS_OF, SETTINGS)
        self.assertIn(d["status"], ("pass", "pass_flagged"))
        self.assertIn("[EMAIL]", d["clean"]["resume_text"])
        self.assertIn("[PHONE_IN]", d["clean"]["resume_text"])
        self.assertNotIn("a.candidate@example.com", d["clean"]["resume_text"])
        self.assertNotIn("9876501234", d["clean"]["resume_text"])

    def test_inverted_leave_dates_are_quarantined(self):
        event = {"employee_id": "E3001", "event_type": "approved_leave", "start_date": "2027-01-10",
                 "end_date": "2027-01-02", "learning_hours_per_week": 1.5, "event_time": "2026-11-25"}
        d = gate_schedule(event, {"E3001"}, AS_OF, SETTINGS)
        self.assertEqual(d["status"], "quarantine")
        self.assertTrue(any("invalid_date_range" in r for r in d["reasons"]))

    def test_secret_in_document_is_masked(self):
        text, flags, sensitive = inspect_text("Connection uses password=abc123 for the batch.", SETTINGS)
        self.assertNotIn("abc123", text)
        self.assertEqual(sensitive, [])
        self.assertTrue(any(f.startswith("pii_masked:SECRET") for f in flags))

    def test_catalog_cycle_and_dangling_prerequisite_are_errors(self):
        broken = {"modules": [
            {"module_id": "A", "prerequisites": ["B"]}, {"module_id": "B", "prerequisites": ["A"]},
            {"module_id": "C", "prerequisites": ["Z"]}]}
        errors = validate_catalogs([], broken)
        self.assertTrue(any("cycle" in e for e in errors))
        self.assertTrue(any("unknown prerequisite Z" in e for e in errors))
        self.assertEqual(validate_catalogs(list(JD.values()), LEARNING), [])


class LeakageTests(unittest.TestCase):
    def test_future_dated_note_is_excluded_by_gate(self):
        note = {"employee_id": "E1001", "note": "Result of a post-training assessment.", "event_time": "2027-03-01"}
        self.assertEqual(gate_week1(note, 0, AS_OF, SETTINGS)["status"], "excluded_as_of")

    def test_features_ignore_records_after_as_of(self):
        profile = dict(PROFILES["E1001"], skills=["python", "git"], flags=[], appraisal_ratings=[])
        recon_future = [{"employee_id": "E1001", "responsibility": "control-m", "jd_status": "not_in_jd",
                         "already_has_skill": False, "source": "x", "event_time": "2027-03-01"}]
        without = compute_features(profile, _empty_silver(), JD, AS_OF.isoformat(), SETTINGS)[0]
        withit = compute_features(profile, _empty_silver(reconciliation=recon_future), JD, AS_OF.isoformat(),
                                  SETTINGS)[0]
        self.assertEqual(without["week1_unsaid_delta"], withit["week1_unsaid_delta"])

    def test_feature_whitelist_blocks_outcome_features(self):
        for forbidden in ["post_training_score", "promotion_outcome", "poc_result"]:
            self.assertNotIn(forbidden, FEATURE_WHITELIST)

    def test_appraisal_of_current_year_is_not_used(self):
        profile = dict(PROFILES["E2001"], skills=["python"], flags=[],
                       appraisal_ratings=[{"year": 2024, "rating": 4}, {"year": 2026, "rating": 1}])
        feats = compute_features(profile, _empty_silver(), JD, AS_OF.isoformat(), SETTINGS)[0]
        self.assertEqual(feats["appraisal_score_norm"], 0.8)


class FairnessAndSkewTests(unittest.TestCase):
    def test_leave_changes_capacity_not_fit(self):
        profile = dict(PROFILES["E3001"], skills=["java", "git"], flags=[], appraisal_ratings=[])
        leave = {"employee_id": "E3001", "event_type": "approved_leave", "start_date": "2027-01-04",
                 "end_date": "2027-01-08", "learning_hours_per_week": 1.5, "event_time": "2026-11-25"}
        no_leave = compute_features(profile, _empty_silver(), JD, AS_OF.isoformat(), SETTINGS)[0]
        with_leave = compute_features(profile, _empty_silver(schedule=[leave]), JD, AS_OF.isoformat(),
                                      SETTINGS)[0]
        for fit in ["jd_skill_coverage", "jd_text_similarity", "promotion_readiness_gap", "stack_delta_count"]:
            self.assertEqual(no_leave[fit], with_leave[fit], fit)
        self.assertLess(with_leave["weekly_capacity_mean"], no_leave["weekly_capacity_mean"])

    def test_same_function_gives_same_features_for_repeated_calls(self):
        profile = dict(PROFILES["E2001"], skills=PROFILES["E2001"]["current_skills"], flags=[],
                       appraisal_ratings=[{"year": 2025, "rating": 4}])
        a = compute_features(profile, _empty_silver(), JD, AS_OF.isoformat(), SETTINGS)[0]
        b = compute_features(profile, _empty_silver(), JD, AS_OF.isoformat(), SETTINGS)[0]
        self.assertEqual(a, b)


class PlanningTests(unittest.TestCase):
    def test_unknown_skill_falls_back_to_vector_retrieval(self):
        docs = [{"id": m["module_id"], "text": m["title"] + " " + " ".join(m["skills"]) + " " +
                 m["evaluation"]["deliverable"]} for m in LEARNING["modules"]]
        index = VectorIndex(docs)
        self.assertEqual(index.search("streaming", k=1)[0]["id"], "L08")
        chosen, notes = select_modules([{"skill": "streaming", "sources": []}], set(), "ASSIGNMENT_POC",
                                       LEARNING, index)
        self.assertIn("L08", chosen)
        self.assertTrue(any("retrieved L08 by similarity" in n for n in notes))

    def test_prerequisites_are_added_when_not_completed(self):
        chosen, _ = select_modules([{"skill": "docker", "sources": []}], {"git"}, "NEW_HIRE", LEARNING)
        self.assertIn("L03", chosen)
        self.assertIn("L01", chosen)     # L03 needs L01 (git and code-review); code-review is missing

    def test_completed_prerequisite_is_not_added(self):
        chosen, _ = select_modules([{"skill": "kubernetes", "sources": []}], {"docker", "git"}, "PROMOTION",
                                   LEARNING)
        self.assertIn("L04", chosen)
        self.assertNotIn("L03", chosen)

    def test_psi_detects_shift_and_ignores_identical_samples(self):
        from pipeline.monitor import psi
        base = [0.1 * i for i in range(20)]
        self.assertLess(psi(base, base), 1e-9)
        shifted = [0.1 * i + 1.5 for i in range(20)]
        self.assertGreater(psi(base, shifted), SETTINGS["psi_review_threshold"])


class RubricAndRetentionTests(unittest.TestCase):
    def test_outdated_rubric_is_reported(self):
        from pipeline.quality import rubric_status
        current = SETTINGS["current_rubric_version"]
        self.assertIsNone(rubric_status({"rubric_version": current}, SETTINGS))
        self.assertEqual(rubric_status({"rubric_version": "2025.1"}, SETTINGS), f"rubric_outdated:2025.1!={current}")

    def test_retention_lists_then_removes_only_expired_folders(self):
        import time
        from pipeline.orchestrate import purge_expired
        tmp = tempfile.mkdtemp(prefix="aci_retention_")
        try:
            old, new = os.path.join(tmp, "RUN-OLD"), os.path.join(tmp, "RUN-NEW")
            os.makedirs(old)
            os.makedirs(new)
            long_ago = time.time() - 90 * 86400
            os.utime(old, (long_ago, long_ago))
            log = os.path.join(tmp, "audit.jsonl")
            self.assertEqual(purge_expired(days=30, apply=False, base_dir=tmp, log_path=log), ["RUN-OLD"])
            self.assertTrue(os.path.isdir(old))                       # dry run keeps it
            self.assertEqual(purge_expired(days=30, apply=True, base_dir=tmp, log_path=log), ["RUN-OLD"])
            self.assertFalse(os.path.isdir(old))
            self.assertTrue(os.path.isdir(new))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class AccessTests(unittest.TestCase):
    PLAN = {
        "plan_id": "PLN-E2001-PROMOTION", "employee_id": "E2001", "track": "PROMOTION", "as_of": "2026-12-07",
        "status": "DRAFT_PENDING_HUMAN_APPROVAL", "total_hours": 8, "plan_end": "2026-12-18", "poc": None,
        "flags": ["pii_masked:EMAIL(1)", "feedback_conflict:python", "deadline_risk"],
        "gaps": [{"skill": "mentoring", "sources": ["360:Manager", "interview:Panel:rating=2"]}],
        "modules": [{"module_id": "L10", "title": "Mentoring", "hours": 8, "prerequisites": [],
                     "start_date": "2026-12-07", "end_date": "2026-12-18", "start_week": 0, "end_week": 1,
                     "covers_gaps": ["mentoring"],
                     "evaluation_checkpoint": {"date": "2026-12-18", "deliverable": "plan", "pass_threshold": 75,
                                               "reviewer_role": "Manager"}}],
    }

    def test_employee_view_has_no_evidence_sources(self):
        view = redact(self.PLAN, "employee")
        text = json.dumps(view)
        self.assertNotIn("360", text)
        self.assertNotIn("interview", text)
        self.assertNotIn("pii_masked", text)
        self.assertEqual(view["modules"][0]["covers_gaps"], ["mentoring"])

    def test_sme_view_is_pseudonymous_and_has_no_gaps(self):
        view = redact(self.PLAN, "sme_assessor")
        self.assertNotIn("employee_id", view)
        self.assertTrue(view["subject"].startswith("P-"))
        self.assertNotIn("gaps", view)
        self.assertNotIn("E2001", json.dumps(view))

    def test_manager_sees_360_but_not_interview_evidence(self):
        text = json.dumps(redact(self.PLAN, "manager"))
        self.assertIn("360:Manager", text)
        self.assertNotIn("interview:Panel", text)

    def test_hr_committee_sees_all_sources_and_flags(self):
        text = json.dumps(redact(self.PLAN, "hr_committee"))
        self.assertIn("interview:Panel", text)
        self.assertIn("feedback_conflict", text)

    def test_unknown_role_is_refused(self):
        with self.assertRaises(PermissionError):
            redact(self.PLAN, "intern")


class EndToEndTests(unittest.TestCase):
    """Runs the full batch, the schedule events, a rollback and an injected ingestion failure on a copy."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="aci_task1_")
        ignore = shutil.ignore_patterns("lake", "store", "logs", "runs", "quarantine", "events", "__pycache__",
                                        "tests", "*.db")
        cls.project = os.path.join(cls.tmp, "project")
        shutil.copytree(ROOT, cls.project, ignore=ignore)
        # the event files are fixtures, so the inbox of the real project is not needed for the tests
        os.makedirs(os.path.join(cls.project, "events", "inbox"), exist_ok=True)
        fixtures = os.path.join(ROOT, "tests", "fixtures", "events")
        for f in os.listdir(fixtures):
            shutil.copy(os.path.join(fixtures, f), os.path.join(cls.project, "events", "inbox", f))
        cls.run_id = "RUN-TEST-E2E"
        cls.batch = cls._run("batch", "--run-id", cls.run_id, "--inject-ingest-failures", "2")
        cls.events = cls._run("events")

    @classmethod
    def _run(cls, *args):
        # the child must write its audit log inside the copied project, not to a file the API tests redirect to
        env = {k: v for k, v in os.environ.items() if k != "ACI_AUDIT_LOG"}
        proc = subprocess.run([sys.executable, "-I", os.path.join(cls.project, "run_pipeline.py")] + list(args),
                              cwd=cls.project, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                              env=env)
        return proc

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_batch_completes_after_injected_transient_failures(self):
        self.assertEqual(self.batch.returncode, 0, self.batch.stderr)
        audit = os.path.join(self.project, "logs", "audit.jsonl")
        with open(audit, encoding="utf-8") as fh:
            events = [json.loads(line) for line in fh]
        retries = [e for e in events if e["status"] == "retry"]
        self.assertEqual(len(retries), 2)
        summary = read_json(os.path.join(self.project, "runs", self.run_id, "summary.json"))
        self.assertEqual(summary["status"], "completed")
        # the malformed profile, its leave row, and the two interview records of the same (unaccepted) employee
        self.assertEqual({q["record_id"] for q in summary["quarantined"]},
                         {"E4001", "E4001:approved_leave:2027-01-10", "E4001:python:Panel A", "E4001:python:Panel B"})

    def test_plans_are_draft_and_prerequisites_hold(self):
        for eid in ["E1001", "E2001", "E3001"]:
            plan = read_json(os.path.join(self.project, "runs", self.run_id, "plans", f"{eid}.json"))
            self.assertTrue(plan["status"].endswith("PENDING_HUMAN_APPROVAL"))
            self.assertIsNone(plan["approved_by"])
            end = {m["module_id"]: m["end_week"] for m in plan["modules"]}
            for m in plan["modules"]:
                for p in m["prerequisites"]:
                    if p in end:
                        self.assertGreater(m["start_week"], end[p], f"{eid}: {m['module_id']} after {p}")

    def test_event_listener_applies_valid_and_rejects_malformed(self):
        self.assertEqual(self.events.returncode, 0, self.events.stderr)
        results = json.loads(self.events.stdout)
        status = {r["event_id"]: r["status"] for r in results}
        self.assertEqual(status, {"EVT-0001": "applied", "EVT-0002": "applied", "EVT-0003": "rejected",
                                  "EVT-0004": "applied"})

    def test_every_case_has_a_before_and_after_comparison(self):
        for eid, event in [("E1001", "EVT-0001"), ("E2001", "EVT-0004"), ("E3001", "EVT-0002")]:
            diff = read_json(os.path.join(self.project, "runs", "timeline_diffs", f"{event}.json"))
            self.assertEqual(diff["employee_id"], eid)
            self.assertTrue(any(m["changed"] for m in diff["modules"]) or diff["deadline_before"] != diff[
                "deadline_after"], eid)

    def test_poc_stack_not_mentioned_in_documents_is_flagged(self):
        plan = read_json(os.path.join(self.project, "runs", self.run_id, "plans", "E3001.json"))
        flags = [f for f in plan["flags"] if f.startswith("poc_stack_unconfirmed")]
        self.assertEqual(len(flags), 1)
        self.assertIn("azure", flags[0])     # the transcript says AKS, not Azure, and does not mention Docker

    def test_profile_reports_missing_fields_and_pii_counts(self):
        profile = read_json(os.path.join(self.project, "lake", "quality", self.run_id, "profile.json"))
        self.assertEqual(profile["profiles"]["rows"], 4)
        self.assertEqual(profile["profiles"]["missing"]["jd_version"], 1)
        self.assertGreater(profile["profiles"]["pii_in_text"].get("PAN", 0), 0)
        self.assertEqual(profile["learning_catalog"]["rubric_version"], SETTINGS["current_rubric_version"])

    def test_purge_is_dry_run_by_default(self):
        proc = self._run("purge")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(os.path.isdir(os.path.join(self.project, "quarantine", self.run_id)))

    def test_crunch_recalculation_keeps_prerequisites_and_records_diff(self):
        diff = read_json(os.path.join(self.project, "runs", "timeline_diffs", "EVT-0001.json"))
        self.assertEqual(diff["prerequisite_violations"], [])
        self.assertTrue(any(m["changed"] for m in diff["modules"]))
        self.assertLess(diff["latency_ms"], 1000)

    def test_rollback_restores_earlier_version(self):
        before = json.loads(self._run("show", "E1001").stdout)
        self.assertEqual(before["version"], 2)          # after the crunch event
        proc = self._run("rollback", "E1001", "1")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        after = json.loads(self._run("show", "E1001").stdout)
        self.assertEqual(after["version"], 1)
        self.assertEqual(after["modules"][0]["end_date"], "2026-12-18")   # the pre-crunch timeline
        self.assertNotEqual(before["modules"][0]["end_date"], after["modules"][0]["end_date"])


if __name__ == "__main__":
    unittest.main()
