"""Tests for the fixes made in the review of the ACI prototype.

Groups
  QualityFixTests      gates: nested PII, leakage in nested text, event_time, tracks, versions, routing
  FeatureFixTests      shared capacity helper, mapped-only interview strength, fairness check, skew comparison
  PlannerFixTests      rubric content, infeasible horizon, plans with no modules, event merging
  EventEngineTests     idempotency, atomicity, rejection without side effects, batch re-run, listener resilience
  BatchOutputTests     what a full batch run leaves on disk (no raw PII outside bronze, lineage, review queue)

Unit tests are read-only. The engine and batch tests work on a temporary copy of the project.
Run:  python -I -m unittest discover -s tests -p "test_*.py" -v   (from the project root)
"""
import copy
import csv
import datetime as dt
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from pipeline import common  # noqa: E402
from pipeline.common import Audit, load_settings, read_json  # noqa: E402
from pipeline.features import (capacity_features, compute_features, fairness_counterfactual,  # noqa: E402
                               without_schedule)
from pipeline.orchestrate import _same_value, known_employees, latest_run, process_inbox, rules_hash, run_batch  # noqa: E402
from pipeline.planner import ScheduleInfeasible, merge_events, poc_block, schedule  # noqa: E402
from pipeline.quality import (gate_doc, gate_interview, gate_poc, gate_profile, gate_schedule,  # noqa: E402
                              gate_week1, inspect_text, route_for, validate_catalogs)
from pipeline.scheduler import apply_event  # noqa: E402
from pipeline.store import Stores  # noqa: E402

SETTINGS = load_settings()
AS_OF = dt.date.fromisoformat(SETTINGS["as_of"])
RAW = os.path.join(ROOT, "data", "raw")
JD = {j["jd_id"]: j for j in read_json(os.path.join(RAW, "catalog", "jd_catalog.json"))}
LEARNING = read_json(os.path.join(RAW, "catalog", "learning_catalog.json"))
PROFILES = {p["employee_id"]: p for p in read_json(os.path.join(RAW, "hr", "profiles.json"))}


def _silver(**kw):
    base = {"interviews": [], "reconciliation": [], "schedule": [], "pocs": []}
    base.update(kw)
    return base


def _copy_project(dest):
    ignore = shutil.ignore_patterns("lake", "store", "logs", "runs", "quarantine", "events", "__pycache__",
                                    "tests", "*.db", "evidence", "report")
    shutil.copytree(ROOT, dest, ignore=ignore)


def _run_cli(project, *args):
    env = {k: v for k, v in os.environ.items() if k != "ACI_AUDIT_LOG"}
    return subprocess.run([sys.executable, "-I", os.path.join(project, "run_pipeline.py")] + list(args), cwd=project,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=env)


# --------------------------------------------------------------------------- quality gates
class QualityFixTests(unittest.TestCase):
    def test_phone_in_nested_free_text_is_masked_and_flagged(self):
        d = gate_profile(PROFILES["E2001"], JD, AS_OF, SETTINGS)
        self.assertEqual(d["status"], "pass_flagged")
        text = json.dumps(d["clean"])
        self.assertNotIn("98123", text)
        self.assertIn("[PHONE_IN]", text)
        self.assertIn("pii_masked:PHONE_IN(1)", d["flags"])

    def test_outcome_dated_after_as_of_and_current_year_appraisal_are_excluded(self):
        d = gate_profile(PROFILES["E2001"], JD, AS_OF, SETTINGS)
        self.assertEqual(len(d["clean"]["feedback_360"]), 3)
        self.assertNotIn("2027-01-10", [f["event_time"] for f in d["clean"]["feedback_360"]])
        self.assertTrue(all(a["year"] < AS_OF.year for a in d["clean"]["appraisals"]))
        self.assertIn("feedback_360_excluded_as_of:1", d["flags"])
        self.assertIn("appraisals_excluded_current_year:1", d["flags"])

    def test_pan_in_nested_text_quarantines_the_profile(self):
        p = copy.deepcopy(PROFILES["E2001"])
        p["feedback_360"][0]["text"] = "Tax id ABCDE1234F was shared by mistake."
        d = gate_profile(p, JD, AS_OF, SETTINGS)
        self.assertEqual(d["status"], "quarantine")
        self.assertIn("sensitive_identifier:PAN", d["reasons"])
        self.assertIsNone(d["clean"])

    def test_invalid_appraisal_quarantines_the_profile(self):
        p = copy.deepcopy(PROFILES["E2001"])
        p["appraisals"][0]["rating"] = 9
        d = gate_profile(p, JD, AS_OF, SETTINGS)
        self.assertEqual(d["status"], "quarantine")
        self.assertTrue(any(r.startswith("invalid_appraisal") for r in d["reasons"]))

    def test_missing_or_invalid_event_time_is_quarantined_everywhere(self):
        interview = {"employee_id": "E1", "competency": "python", "rating": 4, "reviewer_role": "x",
                     "event_time": None}
        self.assertEqual(gate_interview(interview, AS_OF, SETTINGS)["status"], "quarantine")
        note = {"employee_id": "E1", "note": "n", "event_time": "soon"}
        self.assertEqual(gate_week1(note, 0, AS_OF, SETTINGS)["status"], "quarantine")
        brief = {"brief_id": "B", "employee_id": "E1", "title": "t", "target_jd_id": "JD-PLAT-DEV-v1",
                 "deadline": "2027-02-01", "required_stack": ["azure"], "event_time": None}
        self.assertEqual(gate_poc(brief, JD, AS_OF, SETTINGS)["status"], "quarantine")
        event = {"employee_id": "E1", "event_type": "travel", "start_date": "2027-01-04", "end_date": "2027-01-08",
                 "learning_hours_per_week": 2, "event_time": ""}
        d = gate_schedule(event, {"E1"}, AS_OF, SETTINGS)
        self.assertEqual(d["status"], "quarantine")
        self.assertTrue(d["reasons"][0].startswith("invalid_or_missing_event_time"))

    def test_invalid_track_and_not_yet_effective_jd_are_quarantined(self):
        p = copy.deepcopy(PROFILES["E2001"])
        p["track"] = "CONTRACTOR"
        self.assertIn("invalid_track:CONTRACTOR", gate_profile(p, JD, AS_OF, SETTINGS)["reasons"])
        future_jd = copy.deepcopy(JD)
        future_jd["JD-SSWE-v2"]["effective_from"] = "2027-01-01"
        reasons = gate_profile(PROFILES["E2001"], future_jd, AS_OF, SETTINGS)["reasons"]
        self.assertIn("jd_not_yet_effective:JD-SSWE-v2", reasons)

    def test_phone_with_country_code_is_not_read_as_an_aadhaar_number(self):
        _, flags, sensitive = inspect_text("Call +91 98765 01234 or +919876501234 today.", SETTINGS)
        self.assertEqual(sensitive, [])
        self.assertIn("pii_masked:PHONE_IN(2)", flags)

    def test_aadhaar_and_pan_still_quarantine(self):
        self.assertEqual(inspect_text("id 5678 1234 9012", SETTINGS)[2], ["sensitive_identifier:AADHAAR"])
        self.assertEqual(inspect_text("pan ABCDE1234F", SETTINGS)[2], ["sensitive_identifier:PAN"])

    def test_other_secret_styles_are_masked(self):
        text, flags, _ = inspect_text("token: abc123 and api_key=xyz and pwd = hunter2", SETTINGS)
        for secret in ("abc123", "xyz", "hunter2"):
            self.assertNotIn(secret, text)

    def test_poc_deadline_in_the_past_is_quarantined(self):
        brief = {"brief_id": "B", "employee_id": "E1", "title": "t", "target_jd_id": "JD-PLAT-DEV-v1",
                 "deadline": "2026-12-01", "required_stack": ["azure"], "event_time": "2026-12-01"}
        d = gate_poc(brief, JD, AS_OF, SETTINGS)
        self.assertEqual(d["status"], "quarantine")
        self.assertIn("deadline_in_past:2026-12-01", d["reasons"])

    def test_unknown_event_type_in_the_feed_is_quarantined(self):
        event = {"employee_id": "E1", "event_type": "vacation", "start_date": "2027-01-04",
                 "end_date": "2027-01-08", "learning_hours_per_week": 2, "event_time": "2026-11-01"}
        self.assertIn("unknown_event_type:vacation", gate_schedule(event, {"E1"}, AS_OF, SETTINGS)["reasons"])

    def test_document_header_parsing_and_dates(self):
        text = "UPDATE: 2030-01-01\nDOC-ID: D1 EMPLOYEE: E1 TYPE: note DATE: 2026-11-01\nbody"
        d = gate_doc("x.txt", text, SETTINGS, AS_OF)
        self.assertEqual(d["clean"]["header"]["DATE"], "2026-11-01")     # not the 'UPDATE:' line
        future = gate_doc("y.txt", "DOC-ID: D2 EMPLOYEE: E1 DATE: 2027-05-01", SETTINGS, AS_OF)
        self.assertEqual(future["status"], "excluded_as_of")
        self.assertEqual(gate_doc("z.txt", "DOC-ID: D3 DATE: 2026-11-01", SETTINGS, AS_OF)["status"], "quarantine")

    def test_rubric_content_is_validated_in_the_catalog(self):
        self.assertEqual(validate_catalogs(list(JD.values()), LEARNING), [])
        broken = copy.deepcopy(LEARNING)
        broken["modules"][0]["evaluation"]["criteria"][0]["weight"] += 5
        broken["modules"][1]["evaluation"]["pass_threshold"] = 150
        errors = " | ".join(validate_catalogs(list(JD.values()), broken))
        self.assertIn("rubric weights must be positive and sum to 100", errors)
        self.assertIn("pass_threshold must be a number between 0 and 100", errors)

    def test_quarantine_reasons_are_routed_to_an_owner_with_an_action(self):
        routes = route_for(["sensitive_identifier:PAN", "orphan_employee:E4001 (profile not accepted)"])
        self.assertEqual([r["owner"] for r in routes], ["HR data steward"] * 2)
        self.assertNotEqual(routes[0]["action"], routes[1]["action"])
        self.assertTrue(route_for(["something_new"])[0]["owner"])


# --------------------------------------------------------------------------- features
class FeatureFixTests(unittest.TestCase):
    def _profile(self):
        return dict(PROFILES["E3001"], skills=["java", "git"], flags=[], appraisal_ratings=[])

    def test_capacity_features_come_from_one_helper(self):
        leave = {"employee_id": "E3001", "event_type": "approved_leave", "start_date": "2027-01-04",
                 "end_date": "2027-01-08", "learning_hours_per_week": 1.5, "event_time": "2026-11-25"}
        feats, _ = compute_features(self._profile(), _silver(schedule=[leave]), JD, SETTINGS["as_of"], SETTINGS)
        expected = capacity_features([leave], dt.date.fromisoformat(SETTINGS["plan_start"]),
                                     SETTINGS["base_learning_hours_per_week"])
        for name, value in expected.items():
            self.assertEqual(feats[name], value)

    def test_unmapped_interview_labels_do_not_change_interview_strength(self):
        base = [{"employee_id": "E3001", "competency": "python", "rating": 4, "reviewer_role": "p",
                 "event_time": "2026-11-20", "mapped": True}]
        extra = base + [{"employee_id": "E3001", "competency": "juggling", "rating": 1, "reviewer_role": "p",
                         "event_time": "2026-11-20", "mapped": False}]
        a, _ = compute_features(self._profile(), _silver(interviews=base), JD, SETTINGS["as_of"], SETTINGS)
        b, _ = compute_features(self._profile(), _silver(interviews=extra), JD, SETTINGS["as_of"], SETTINGS)
        self.assertEqual(a["interview_strength"], b["interview_strength"])

    def test_fairness_check_passes_for_leave_and_detects_a_violation(self):
        leave = {"employee_id": "E3001", "event_type": "approved_leave", "start_date": "2027-01-04",
                 "end_date": "2027-01-08", "learning_hours_per_week": 1.5, "event_time": "2026-11-25"}
        silver = _silver(schedule=[leave])
        self.assertEqual(fairness_counterfactual(self._profile(), silver, JD, SETTINGS["as_of"], SETTINGS), {})
        self.assertEqual(without_schedule(silver, "E3001")["schedule"], [])

        real = compute_features

        def unfair(profile, silver_data, jd_index, as_of, settings, poc=None):
            feats, extra = real(profile, silver_data, jd_index, as_of, settings, poc=poc)
            if silver_data["schedule"]:                       # a defect: leave lowers the fit score
                feats = dict(feats, jd_skill_coverage=feats["jd_skill_coverage"] - 0.1)
            return feats, extra

        with mock.patch("pipeline.features.compute_features", side_effect=unfair):
            diff = fairness_counterfactual(self._profile(), silver, JD, SETTINGS["as_of"], SETTINGS)
        self.assertIn("jd_skill_coverage", diff)

    def test_skew_comparison_treats_equal_values_from_different_stores_as_equal(self):
        self.assertTrue(_same_value("6.0", 6))
        self.assertTrue(_same_value("", None))
        self.assertTrue(_same_value(None, ""))
        self.assertFalse(_same_value("6.1", 6))
        self.assertFalse(_same_value(None, "0"))

    def test_rules_version_ignores_the_run_dates(self):
        moved = dict(SETTINGS, as_of="2027-01-15", plan_start="2027-01-18")
        self.assertEqual(rules_hash(SETTINGS), rules_hash(moved))
        self.assertNotEqual(rules_hash(SETTINGS), rules_hash(dict(SETTINGS, competency_weak_below=2)))


# --------------------------------------------------------------------------- planner
class PlannerFixTests(unittest.TestCase):
    def test_every_module_has_rubric_criteria_that_sum_to_100(self):
        for m in LEARNING["modules"]:
            ev = m["evaluation"]
            self.assertTrue(ev["type"], m["module_id"])
            self.assertEqual(sum(c["weight"] for c in ev["criteria"]), 100, m["module_id"])

    def test_modules_that_do_not_fit_raise_a_typed_error(self):
        mods = {m["module_id"]: m for m in LEARNING["modules"]}
        with self.assertRaises(ScheduleInfeasible):
            schedule(["L01"], mods, [0] * 5)

    def test_plan_with_no_modules_meets_its_deadline(self):
        info = poc_block("2027-02-01", None, [], {}, [], 6, 52, dt.date(2026, 12, 7))
        self.assertTrue(info["deadline_met"])
        self.assertEqual(info["required_hours_per_week"], 0)

    def test_merge_events_counts_the_same_event_once(self):
        e = {"employee_id": "E1", "event_type": "travel", "start_date": "2027-01-04", "end_date": "2027-01-08",
             "learning_hours_per_week": 2, "event_time": "2026-12-01"}
        again = dict(e, event_id="X-1", source="listener")
        self.assertEqual(len(merge_events([e], [again])), 1)


# --------------------------------------------------------------------------- event engine
CRUNCH = {"event_id": "T-1", "employee_id": "E1001", "event_type": "release_crunch", "start_date": "2026-12-14",
          "end_date": "2026-12-27", "learning_hours_per_week": 1.5, "event_time": "2026-12-08", "source": "test"}


class EventEngineTests(unittest.TestCase):
    """In-process tests on a copy of a project that has had one batch run. The project root is redirected, so
    nothing touches the real stores."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="aci_engine_")
        cls.base = os.path.join(cls.tmp, "base")
        _copy_project(cls.base)
        proc = _run_cli(cls.base, "batch", "--run-id", "RUN-TEST-BASE")
        assert proc.returncode == 0, proc.stdout + proc.stderr

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.work = os.path.join(self.tmp, "work_" + self.id().split(".")[-1])
        shutil.copytree(self.base, self.work)
        self._patch = mock.patch.object(common, "ROOT", self.work)
        self._patch.start()
        self.stores = Stores()
        self.settings = load_settings()
        self.learning = read_json(os.path.join(self.work, "lake", "bronze", latest_run(), "raw", "catalog",
                                               "learning_catalog.json"))

    def tearDown(self):
        self.stores.close()
        self._patch.stop()
        shutil.rmtree(self.work, ignore_errors=True)

    def apply(self, event):
        return apply_event(event, self.stores, self.learning, self.settings, Audit("TEST"),
                           known_employees(self.stores))

    def versions(self, eid):
        return len(self.stores.plan_versions(eid))

    def test_replaying_an_event_is_a_no_op(self):
        self.assertEqual(self.apply(CRUNCH)["status"], "applied")
        self.assertEqual(self.versions("E1001"), 2)
        again = self.apply(CRUNCH)
        self.assertEqual(again["status"], "duplicate")
        self.assertEqual(self.versions("E1001"), 2)

    def test_deadline_shift_for_an_unknown_brief_is_rejected(self):
        event = {"event_id": "T-2", "employee_id": "E1001", "event_type": "deadline_shift", "brief_id": "POC-X",
                 "new_deadline": "2027-03-01", "event_time": "2026-12-09"}
        result = self.apply(event)
        self.assertEqual(result["status"], "rejected")
        self.assertTrue(result["reasons"][0].startswith("unknown_brief"))
        self.assertEqual(self.versions("E1001"), 1)
        event_other = dict(event, event_id="T-2b", brief_id="POC-2026-07")       # E3001's brief, wrong employee
        self.assertEqual(self.apply(event_other)["status"], "rejected")

    def test_infeasible_horizon_is_rejected_and_nothing_is_stored(self):
        event = dict(CRUNCH, event_id="T-3", start_date="2026-12-07", end_date="2028-12-31",
                     learning_hours_per_week=0)
        result = self.apply(event)
        self.assertEqual(result["status"], "rejected")
        self.assertTrue(result["reasons"][0].startswith("schedule_infeasible"))
        self.assertEqual(self.versions("E1001"), 1)
        self.assertEqual(self.stores.events_for("E1001"), [])
        self.assertFalse(self.stores.event_seen("T-3"))

    def test_prerequisite_violation_is_caught_before_anything_is_written(self):
        with mock.patch("pipeline.scheduler.prerequisite_violations", return_value=["forced violation"]):
            result = self.apply(CRUNCH)
        self.assertEqual(result["status"], "rejected")
        self.assertTrue(result["reasons"][0].startswith("prerequisite_violation"))
        self.assertEqual(self.versions("E1001"), 1)
        self.assertEqual(self.stores.events_for("E1001"), [])

    def test_failure_while_persisting_rolls_everything_back(self):
        with mock.patch.object(Stores, "save_timeline_diff", side_effect=RuntimeError("disk full")):
            with self.assertRaises(RuntimeError):
                self.apply(CRUNCH)
        self.assertEqual(self.versions("E1001"), 1)
        self.assertEqual(self.stores.events_for("E1001"), [])
        self.assertFalse(self.stores.event_seen("T-1"))
        self.assertEqual(self.stores.active_plan("E1001")["version"], 1)

    def test_capacity_features_follow_the_event_in_the_plan_and_the_online_row(self):
        self.apply(CRUNCH)
        plan = self.stores.active_plan("E1001")
        expected = capacity_features(self.stores.events_for("E1001"), dt.date.fromisoformat(
            self.settings["plan_start"]), self.settings["base_learning_hours_per_week"])
        online = self.stores.get_online("E1001")["features"]
        for name, value in expected.items():
            self.assertEqual(plan["features"][name], value)
            self.assertEqual(online[name], value)
        self.assertGreater(expected["high_load_weeks"], 0)

    def test_an_approved_plan_goes_back_to_pending_after_a_schedule_change(self):
        plan = self.stores.active_plan("E1001")
        plan.update(approved_by="Manager A", status="APPROVED")
        plan.pop("version")
        self.stores.save_plan(plan)
        self.apply(CRUNCH)
        new = self.stores.active_plan("E1001")
        self.assertIsNone(new["approved_by"])
        self.assertEqual(new["status"], "DRAFT_PENDING_HUMAN_APPROVAL")
        self.assertEqual(new["lineage"]["caused_by_event"], "T-1")

    def test_a_held_plan_stays_held_after_a_schedule_change(self):
        plan = self.stores.active_plan("E1001")
        plan["status"] = "HOLD_PENDING_HUMAN_REVIEW"
        plan.pop("version")
        self.stores.save_plan(plan)
        self.apply(CRUNCH)
        self.assertEqual(self.stores.active_plan("E1001")["status"], "HOLD_PENDING_HUMAN_REVIEW")

    def test_a_plan_with_no_modules_does_not_crash_the_engine(self):
        plan = self.stores.active_plan("E2001")
        plan.update(modules=[], total_hours=0, plan_end=None, poc=None, gaps=[])
        plan.pop("version")
        self.stores.save_plan(plan)
        event = {"event_id": "T-4", "employee_id": "E2001", "event_type": "travel", "start_date": "2027-01-04",
                 "end_date": "2027-01-08", "learning_hours_per_week": 2, "event_time": "2026-12-10"}
        self.assertEqual(self.apply(event)["status"], "applied")
        self.assertEqual(self.stores.active_plan("E2001")["modules"], [])

    def test_listener_keeps_going_after_a_bad_event_file_and_keeps_replayed_files(self):
        inbox = os.path.join(self.work, "events", "inbox")
        os.makedirs(inbox, exist_ok=True)
        with open(os.path.join(inbox, "000-not-an-object.json"), "w", encoding="utf-8") as fh:
            fh.write("[1, 2, 3]")
        with open(os.path.join(inbox, "001-crunch.json"), "w", encoding="utf-8") as fh:
            json.dump(CRUNCH, fh)
        results = process_inbox()
        self.assertEqual([r["status"] for r in results], ["rejected", "applied"])
        self.assertTrue(results[0]["reasons"][0].startswith("unreadable_json"))
        with open(os.path.join(inbox, "001-crunch.json"), "w", encoding="utf-8") as fh:
            json.dump(CRUNCH, fh)                              # the same file arrives again
        self.assertEqual(process_inbox()[0]["status"], "duplicate")
        processed = [f for f in os.listdir(os.path.join(self.work, "events", "processed")) if "crunch" in f]
        self.assertGreaterEqual(len(processed), 4)                # two events, two results: history is kept

    def test_batch_rerun_does_not_undo_an_event_driven_timeline(self):
        self.apply(CRUNCH)
        summary = run_batch(run_id="RUN-TEST-RERUN")
        self.assertIn(summary["status"], ("completed", "completed_with_failures"))
        kept = {x["employee_id"] for x in summary["plans_not_superseded"]}
        self.assertIn("E1001", kept)
        check = Stores()
        try:
            active = check.active_plan("E1001")
        finally:
            check.close()
        self.assertEqual(active["version"], 2)
        self.assertEqual(active["lineage"]["caused_by_event"], "T-1")

    def test_batch_with_a_later_as_of_date_includes_the_stored_events(self):
        self.apply(CRUNCH)
        later = dict(SETTINGS, as_of="2026-12-20", plan_start="2026-12-21")
        with mock.patch("pipeline.orchestrate.load_settings", return_value=later):
            summary = run_batch(run_id="RUN-TEST-LATER")
        self.assertEqual(summary["status"], "completed", summary.get("error"))
        check = Stores()
        try:
            plan = check.active_plan("E1001")
        finally:
            check.close()
        self.assertIsNone(plan["lineage"].get("caused_by_event"))      # a fresh batch plan ...
        self.assertGreaterEqual(plan["features"]["high_load_weeks"], 1)  # ... that knows about the crunch

    def test_one_employees_failure_does_not_stop_the_other_plans(self):
        real = __import__("pipeline.orchestrate", fromlist=["build_plan"]).build_plan

        def flaky(profile, *args, **kwargs):
            if profile["employee_id"] == "E2001":
                raise ScheduleInfeasible("L10 does not fit within the planning horizon")
            return real(profile, *args, **kwargs)

        with mock.patch("pipeline.orchestrate.build_plan", side_effect=flaky):
            summary = run_batch(run_id="RUN-TEST-FAIL")
        self.assertEqual(summary["status"], "completed_with_failures")
        self.assertEqual([f["employee_id"] for f in summary["plan_failures"]], ["E2001"])
        self.assertTrue(summary["plan_failures"][0]["error"].startswith("schedule_infeasible"))
        self.assertTrue(os.path.exists(os.path.join(self.work, "runs", "RUN-TEST-FAIL", "plans", "E1001.json")))
        self.assertTrue(os.path.exists(os.path.join(self.work, "runs", "RUN-TEST-FAIL", "plans", "E3001.json")))

    def test_plan_input_hash_is_the_same_for_the_same_inputs(self):
        first = self.stores.active_plan("E1001")["input_hash"]
        run_batch(run_id="RUN-TEST-SAME")
        check = Stores()
        try:
            second = check.active_plan("E1001")
        finally:
            check.close()
        self.assertEqual(second["input_hash"], first)
        self.assertEqual(second["lineage"]["run_id"], "RUN-TEST-SAME")      # lineage still names the run


# --------------------------------------------------------------------------- batch outputs on disk
class BatchOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="aci_outputs_")
        cls.project = os.path.join(cls.tmp, "project")
        _copy_project(cls.project)
        inbox = os.path.join(cls.project, "events", "inbox")
        os.makedirs(inbox)
        for name in os.listdir(os.path.join(ROOT, "tests", "fixtures", "events")):
            shutil.copy(os.path.join(ROOT, "tests", "fixtures", "events", name), inbox)
        cls.run_id = "RUN-TEST-OUT"
        proc = _run_cli(cls.project, "batch", "--run-id", cls.run_id)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        proc = _run_cli(cls.project, "events")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        cls.summary = read_json(os.path.join(cls.project, "runs", cls.run_id, "summary.json"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def plan(self, eid):
        return read_json(os.path.join(self.project, "runs", self.run_id, "plans", f"{eid}.json"))

    def test_no_raw_personal_data_exists_outside_the_bronze_layer(self):
        secrets = [b"ABCDE1234F", b"5678 1234 9012", b"9876501234", b"a.candidate@example.com",
                   b"d.person@example.com", b"9123456789", b"98123 45678", b"9812345678",
                   b"password=not-recorded-here", b"Outcome of the promotion review"]
        skip = {os.path.join(self.project, "lake", "bronze"), os.path.join(self.project, "data"),
                os.path.join(self.project, "tests"), os.path.join(self.project, "config")}
        hits = []
        for folder, dirs, files in os.walk(self.project):
            dirs[:] = [d for d in dirs if os.path.join(folder, d) not in skip and d != "__pycache__"]
            for name in files:
                full = os.path.join(folder, name)
                with open(full, "rb") as fh:
                    content = fh.read()
                for secret in secrets:
                    if secret in content:
                        hits.append((os.path.relpath(full, self.project), secret.decode()))
        self.assertEqual(hits, [])

    def test_the_contradictory_profile_is_held_with_every_reason_and_routed(self):
        queue = read_json(os.path.join(self.project, "quarantine", self.run_id, "review_queue.json"))["items"]
        profile = next(i for i in queue if i["kind"] == "profile" and i["record_id"] == "E4001")
        reasons = " ".join(profile["reasons"])
        for expected in ("missing_mandatory:jd_version", "jd_retired", "sensitive_identifier:PAN",
                         "sensitive_identifier:AADHAAR", "contradictory_feedback:python"):
            self.assertIn(expected, reasons)
        self.assertTrue(all(r["owner"] and r["action"] for r in profile["routing"]))
        orphans = [i for i in queue if i["kind"] == "interview"]
        self.assertEqual(len(orphans), 2)
        self.assertTrue(all(any("orphan_employee" in r for r in o["reasons"]) for o in orphans))

    def test_no_data_about_the_quarantined_employee_reaches_silver(self):
        silver = os.path.join(self.project, "lake", "silver", self.run_id)
        for name in os.listdir(silver):
            with open(os.path.join(silver, name), encoding="utf-8") as fh:
                self.assertNotIn("E4001", fh.read(), name)

    def test_leakage_candidates_do_not_shape_the_promotion_plan(self):
        plan = self.plan("E2001")
        flags = plan["flags"]
        self.assertIn("appraisals_excluded_current_year:1", flags)
        self.assertIn("feedback_360_excluded_as_of:1", flags)
        # the current-year appraisal (rating 2) would pull the score down; 2024 and 2025 (both 4 of 5) give 0.8
        self.assertEqual(plan["features"]["appraisal_score_norm"], 0.8)

    def test_lineage_and_input_hash_are_recorded_for_every_plan(self):
        for eid in ("E1001", "E2001", "E3001"):
            lineage = self.plan(eid)["lineage"]
            for key in ("dataset_version", "catalog_version", "rules_version", "feature_version",
                        "planner_version", "rubric_version", "run_id"):
                self.assertTrue(lineage.get(key), f"{eid}: {key}")
            self.assertEqual(lineage["dataset_version"], self.summary["dataset_version"])
        self.assertEqual(len({self.plan(e)["input_hash"] for e in ("E1001", "E2001", "E3001")}), 3)

    def test_every_module_carries_the_rubric_and_a_pending_signoff(self):
        for eid in ("E1001", "E2001", "E3001"):
            for m in self.plan(eid)["modules"]:
                cp = m["evaluation_checkpoint"]
                self.assertEqual(sum(c["weight"] for c in cp["criteria"]), 100)
                self.assertEqual(cp["reviewer_signoff"]["status"], "pending")
                self.assertIsNone(cp["reviewer_signoff"]["signed_by"])
                self.assertIsNone(cp["rubric_score"])

    def test_fairness_parity_was_checked_and_holds(self):
        self.assertEqual(self.summary["fairness"]["violations"], 0)
        self.assertEqual(self.summary["fairness"]["employees_checked"], 3)

    def test_offline_snapshot_and_online_rows_agree_after_the_run(self):
        gold = os.path.join(self.project, "lake", "gold", self.run_id)
        with open(os.path.join(gold, os.listdir(gold)[0]), encoding="utf-8", newline="") as fh:
            offline = {r["employee_id"]: r for r in csv.DictReader(fh)}
        db = sqlite3.connect(os.path.join(self.project, "store", "oltp.db"))
        try:
            online = {r[0]: json.loads(r[1]) for r in db.execute("SELECT employee_id, payload_json FROM online_features")}
        finally:
            db.close()
        self.assertEqual(set(offline), set(online))
        for eid, row in offline.items():
            for name, value in online[eid].items():
                if name in ("weekly_capacity_mean", "high_load_weeks"):
                    continue                  # refreshed by schedule events after the offline snapshot was taken
                self.assertTrue(_same_value(value, row[name]), f"{eid}.{name}")

    def test_recurring_slippage_is_detected(self):
        monitoring = read_json(os.path.join(self.project, "runs", self.run_id, "monitoring.json"))
        recurring = [t for t in monitoring["triggers"] if t["type"] == "recurring_slippage"]
        self.assertEqual([t["employee_id"] for t in recurring], ["E2001"])
        self.assertEqual(recurring[0]["modules"], ["L04", "L10"])

    def test_events_left_the_audit_trail_and_event_features_are_consistent(self):
        with open(os.path.join(self.project, "logs", "audit.jsonl"), encoding="utf-8") as fh:
            audit = [json.loads(line) for line in fh]
        applied = [a for a in audit if a["stage"] == "schedule_listener" and a["status"] == "applied"]
        self.assertEqual(len(applied), 3)
        self.assertTrue(any(a["stage"] == "features" and a["status"] == "fairness_parity_passed" for a in audit))


if __name__ == "__main__":
    unittest.main()
