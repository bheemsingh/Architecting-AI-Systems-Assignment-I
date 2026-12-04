"""Tests for the local API and dashboard. Read-only except for the forbidden-write checks, which must not write.

Run from the project folder:  python -I -m unittest discover -s tests -p "test_*.py" -v
"""
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

# API calls are audit-logged; send that log to a temporary file so the tests do not add to the real evidence log
AUDIT_FILE = os.path.join(tempfile.mkdtemp(prefix="aci_api_audit_"), "audit.jsonl")
os.environ["ACI_AUDIT_LOG"] = AUDIT_FILE

from pipeline.api import dispatch, make_server  # noqa: E402


def call(method, path, role=None, body=b"", identity=None):
    headers = {}
    if role:
        headers["X-Role"] = role
    if identity:
        headers["X-Employee-Id"] = identity
    status, ctype, payload = dispatch(method, path, headers, body)
    return status, ctype, payload


def js(method, path, role=None, body=b"", identity=None):
    status, ctype, payload = call(method, path, role, body, identity)
    return status, json.loads(payload.decode("utf-8"))


class ApiTests(unittest.TestCase):
    def test_dashboard_is_served(self):
        status, ctype, payload = call("GET", "/dashboard")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn(b"L&amp;D pipeline dashboard", payload)
        self.assertIn(b"/api/quality", payload)

    def test_health_and_roles(self):
        status, body = js("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")
        status, body = js("GET", "/api/roles")
        self.assertIn("hr_committee", body["roles"])

    def test_unknown_role_is_refused(self):
        status, body = js("GET", "/api/employees", role="intern")
        self.assertEqual(status, 403)

    def test_employee_plan_has_no_evidence_sources(self):
        status, body = js("GET", "/api/plans/E2001", role="employee", identity="E2001")
        self.assertEqual(status, 200)
        text = json.dumps(body)
        self.assertNotIn("interview", text)
        self.assertNotIn("360", text)

    def test_an_employee_can_read_only_their_own_plan(self):
        self.assertEqual(js("GET", "/api/plans/E2001", role="employee", identity="E1001")[0], 403)
        self.assertEqual(js("GET", "/api/plans/E2001", role="employee")[0], 403)          # no identity sent
        self.assertEqual(js("GET", "/api/plans/E2001", role="employee", identity="E2001")[0], 200)

    def test_a_request_without_a_role_gets_no_access(self):
        for route in ("/api/plans/E2001", "/api/employees", "/api/quality", "/api/events", "/api/monitoring"):
            self.assertEqual(js("GET", route)[0], 401, route)
        self.assertEqual(js("GET", "/api/health")[0], 200)             # no data behind health and roles
        self.assertEqual(js("POST", "/api/events", body=b"{}")[0], 401)

    def test_bad_identifiers_are_rejected(self):
        self.assertEqual(js("GET", "/api/plans/..%2Fconfig", role="manager")[0], 400)
        self.assertEqual(js("GET", "/api/runs/bad..id/summary", role="hr_committee")[0], 400)

    def test_protected_calls_are_audit_logged_without_content(self):
        js("GET", "/api/plans/E2001", role="manager")
        js("GET", "/api/quality", role="employee")                       # denied: also recorded
        with open(AUDIT_FILE, encoding="utf-8") as fh:
            lines = [json.loads(line) for line in fh if line.strip()]
        calls = [x for x in lines if x["stage"] == "api_call"]
        self.assertTrue(any(c["route"] == "/api/plans/E2001" and c["role"] == "manager"
                            and c["http_status"] == 200 for c in calls))
        self.assertTrue(any(c["route"] == "/api/quality" and c["role"] == "employee"
                            and c["http_status"] == 403 for c in calls))
        text = json.dumps(calls)
        self.assertNotIn("Mentoring", text)                              # never the plan content
        self.assertNotIn("covers_gaps", text)

    def test_quality_is_hr_only(self):
        status, _ = js("GET", "/api/quality", role="manager")
        self.assertEqual(status, 403)
        status, body = js("GET", "/api/quality", role="hr_committee")
        self.assertEqual(status, 200)
        self.assertIn("E4001", [q["record_id"] for q in body["quarantined"]])

    def test_employees_list_is_not_open_to_employees(self):
        status, _ = js("GET", "/api/employees", role="employee")
        self.assertEqual(status, 403)

    def test_manager_sees_events_hr_sees_monitoring(self):
        status, body = js("GET", "/api/events", role="manager")
        self.assertEqual(status, 200)
        self.assertIn("applied", body)
        status, _ = js("GET", "/api/monitoring", role="manager")
        self.assertEqual(status, 403)

    def test_unknown_employee_and_bad_event_id(self):
        status, _ = js("GET", "/api/plans/E9999", role="manager")
        self.assertEqual(status, 404)
        status, _ = js("GET", "/api/timeline/..%2Fsecret", role="manager")
        self.assertEqual(status, 400)

    def test_writes_are_forbidden_for_non_hr_roles(self):
        event = json.dumps({"event_id": "EVT-X", "employee_id": "E1001", "event_type": "travel",
                            "start_date": "2027-01-04", "end_date": "2027-01-08",
                            "learning_hours_per_week": 1, "event_time": "2026-12-10"}).encode("utf-8")
        status, _ = js("POST", "/api/events", role="manager", body=event)
        self.assertEqual(status, 403)
        status, _ = js("POST", "/api/rollback/E1001/1", role="manager")
        self.assertEqual(status, 403)

    def test_malformed_json_is_rejected_for_hr(self):
        status, _ = js("POST", "/api/events", role="hr_committee", body=b"{not json")
        self.assertEqual(status, 400)

    def test_real_socket_round_trip(self):
        server = make_server("127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/api/health"
            with urllib.request.urlopen(url, timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read().decode("utf-8"))["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
