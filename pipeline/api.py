"""Local HTTP API and dashboard for the pipeline (standard library only).

Serves on 127.0.0.1 by default. The role is read from the X-Role header or the ?role= query parameter, and an
employee's identity from X-Employee-Id. There is no default role: a request without one is refused (401), so the
service fails closed. An employee may read only their own plan.
This is an access check for the prototype, not authentication: anyone who can reach the port can claim any
role or identity. Before any shared deployment, both must come from a real identity provider.
Every call to a protected route is written to the audit log (who, which route, outcome), never the content.

Routes
  GET  /                              dashboard (HTML)
  GET  /dashboard                     dashboard (HTML)
  GET  /api/health                    service status, as-of date, latest run
  GET  /api/roles                     roles the API accepts
  GET  /api/runs                      batch runs and their status                      [hr_committee]
  GET  /api/runs/<run>/summary        run summary                                      [hr_committee]
  GET  /api/employees                 employees with an active plan                    [manager, ld_partner, hr_committee]
  GET  /api/plans/<employee>          active plan, shaped for the role                 [any role]
  GET  /api/plans/<employee>/versions plan version history                             [manager, hr_committee]
  GET  /api/quality                   latest data profile and quality decisions        [hr_committee]
  GET  /api/events                    applied and rejected schedule events             [manager, hr_committee]
  GET  /api/timeline/<event>          timeline diff for one event                      [manager, hr_committee]
  GET  /api/monitoring                latest monitoring report                         [hr_committee]
  POST /api/events                    apply one schedule event (JSON body)             [hr_committee]
  POST /api/rollback/<employee>/<v>   make an earlier plan version active              [hr_committee]
"""
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .access import ROLES, redact
from .common import Audit, path, read_json, load_settings
from .orchestrate import known_employees, latest_run
from .scheduler import apply_event
from .store import Stores

ALLOWED = {
    "health": set(ROLES),
    "roles": set(ROLES),
    "runs": {"hr_committee"},
    "run_summary": {"hr_committee"},
    "employees": {"manager", "ld_partner", "hr_committee"},
    "plan": set(ROLES),
    "versions": {"manager", "hr_committee"},
    "quality": {"hr_committee"},
    "events": {"manager", "hr_committee"},
    "timeline": {"manager", "hr_committee"},
    "monitoring": {"hr_committee"},
    "post_event": {"hr_committee"},
    "rollback": {"hr_committee"},
}


def _json(status, obj):
    return status, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")


def _error(status, message):
    return _json(status, {"error": message})


PUBLIC_ROUTES = {"health", "roles"}     # no data behind these two
MAX_BODY_BYTES = 1_000_000
ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _role(headers, query):
    """The caller's claimed role, or None. There is no default: an unknown caller gets no access."""
    value = (headers.get("X-Role") or query.get("role") or "").strip()
    return value or None


def _identity(headers, query):
    return (headers.get("X-Employee-Id") or query.get("employee_id") or "").strip() or None


def _check(route, role):
    if role is None:
        return _error(401, "a role is required: send the X-Role header")
    if role not in ROLES:
        return _error(403, f"unknown role '{role}'")
    if role not in ALLOWED[route]:
        return _error(403, f"role '{role}' may not use this endpoint")
    return None


def _valid_id(value):
    return bool(ID_PATTERN.fullmatch(value or ""))


def _audit_call(method, url_path, role, identity, status):
    """One audit line per call to a protected route: who, what, outcome. Never the response content."""
    Audit("API").event("api_call", "ok" if status < 400 else "denied_or_failed", method=method, route=url_path,
                       role=role or "none", identity=identity, http_status=status)


def _run_dir(run):
    return path("runs", run)


def _read_optional(p):
    return read_json(p) if os.path.exists(p) else None


def dispatch(method, raw_path, headers, body=b""):
    """Returns (status, content_type, body_bytes). No sockets, so it can be tested directly."""
    url = urlparse(raw_path)
    query = {k: v[0] for k, v in parse_qs(url.query).items()}
    role = _role(headers, query)
    identity = _identity(headers, query)
    parts = [p for p in url.path.split("/") if p]

    if method == "GET" and parts in ([], ["dashboard"]):
        return 200, "text/html; charset=utf-8", DASHBOARD_HTML.encode("utf-8")

    if not parts or parts[0] != "api":
        return _error(404, "not found")

    if method == "GET":
        response = _get(parts[1:], role, query, identity)
    elif method == "POST":
        response = _post(parts[1:], role, body)
    else:
        return _error(405, "method not allowed")
    if len(parts) > 1 and parts[1] not in PUBLIC_ROUTES:
        _audit_call(method, url.path, role, identity, response[0])
    return response


def _get(parts, role, query, identity=None):
    if parts == ["health"]:
        settings = load_settings()
        try:
            run = latest_run()
        except FileNotFoundError:
            run = None
        return _json(200, {"status": "ok", "as_of": settings["as_of"], "latest_run": run,
                           "note": "local prototype; synthetic data; role header is not authentication"})
    if parts == ["roles"]:
        return _json(200, {"roles": ROLES})

    if parts == ["runs"]:
        denied = _check("runs", role)
        if denied:
            return denied
        runs = []
        for name in sorted(os.listdir(path("runs"))) if os.path.isdir(path("runs")) else []:
            s = _read_optional(os.path.join(_run_dir(name), "summary.json"))
            if s is not None:
                runs.append({"run_id": name, "status": s.get("status"), "as_of": s.get("as_of")})
        return _json(200, {"runs": runs})

    if len(parts) == 3 and parts[0] == "runs" and parts[2] == "summary":
        denied = _check("run_summary", role)
        if denied:
            return denied
        if not _valid_id(parts[1]):
            return _error(400, "bad run id")
        s = _read_optional(os.path.join(_run_dir(parts[1]), "summary.json"))
        return _json(200, s) if s is not None else _error(404, "run not found")

    if parts == ["employees"]:
        denied = _check("employees", role)
        if denied:
            return denied
        stores = Stores()
        try:
            rows = stores.oltp.execute(
                "SELECT employee_id, plan_id, version, status FROM plans WHERE is_active = 1 ORDER BY employee_id"
            ).fetchall()
        finally:
            stores.close()
        return _json(200, {"employees": [{"employee_id": r[0], "plan_id": r[1], "version": r[2], "status": r[3]}
                                         for r in rows]})

    if len(parts) == 2 and parts[0] == "plans":
        denied = _check("plan", role)
        if denied:
            return denied
        employee = parts[1]
        if not _valid_id(employee):
            return _error(400, "bad employee id")
        if role == "employee" and identity != employee:
            return _error(403, "an employee may only read their own plan (send X-Employee-Id)")
        stores = Stores()
        try:
            plan = stores.active_plan(employee)
        finally:
            stores.close()
        if plan is None:
            return _error(404, "no active plan")
        return _json(200, redact(plan, role))

    if len(parts) == 3 and parts[0] == "plans" and parts[2] == "versions":
        denied = _check("versions", role)
        if denied:
            return denied
        stores = Stores()
        try:
            rows = stores.plan_versions(parts[1])
        finally:
            stores.close()
        return _json(200, {"versions": [{"plan_id": r[0], "version": r[1], "status": r[2], "active": bool(r[3]),
                                         "created_at": r[4]} for r in rows]})

    if parts == ["quality"]:
        denied = _check("quality", role)
        if denied:
            return denied
        try:
            run = latest_run()
        except FileNotFoundError:
            return _error(404, "no batch run yet")
        decisions = read_json(path("lake", "quality", run, "decisions.json"))
        counts = {}
        for d in decisions:
            counts[d["status"]] = counts.get(d["status"], 0) + 1
        quarantined = [{"kind": d["kind"], "record_id": d["record_id"], "reasons": d["reasons"]}
                       for d in decisions if d["status"] == "quarantine"]
        return _json(200, {"run_id": run, "counts": counts, "quarantined": quarantined,
                           "profile": read_json(path("lake", "quality", run, "profile.json"))})

    if parts == ["events"]:
        denied = _check("events", role)
        if denied:
            return denied
        stores = Stores()
        try:
            applied = stores.oltp.execute(
                "SELECT employee_id, from_version, to_version, event_id, latency_ms, created_at "
                "FROM timeline_versions ORDER BY created_at, event_id").fetchall()
            rejected = stores.oltp.execute(
                "SELECT record_id, reasons_json FROM quarantine_log WHERE kind = 'schedule_event'").fetchall()
        finally:
            stores.close()
        return _json(200, {
            "applied": [{"employee_id": r[0], "from_version": r[1], "to_version": r[2], "event_id": r[3],
                         "latency_ms": r[4], "created_at": r[5]} for r in applied],
            "rejected": [{"event_id": r[0], "reasons": json.loads(r[1])} for r in rejected],
        })

    if len(parts) == 2 and parts[0] == "timeline":
        denied = _check("timeline", role)
        if denied:
            return denied
        if not re.fullmatch(r"[A-Za-z0-9_-]+", parts[1]):
            return _error(400, "bad event id")
        d = _read_optional(path("runs", "timeline_diffs", parts[1] + ".json"))
        return _json(200, d) if d is not None else _error(404, "no timeline for this event")

    if parts == ["monitoring"]:
        denied = _check("monitoring", role)
        if denied:
            return denied
        try:
            run = latest_run()
        except FileNotFoundError:
            return _error(404, "no batch run yet")
        return _json(200, read_json(os.path.join(_run_dir(run), "monitoring.json")))

    return _error(404, "not found")


def _post(parts, role, body):
    if parts == ["events"]:
        denied = _check("post_event", role)
        if denied:
            return denied
        try:
            event = json.loads(body.decode("utf-8") or "{}")
        except ValueError:
            return _error(400, "body must be JSON")
        stores = Stores()
        audit = Audit("API-" + role)
        try:
            result = apply_event(event, stores, read_json(path("lake", "bronze", latest_run(), "raw", "catalog",
                                                               "learning_catalog.json")),
                                 load_settings(), audit, known_employees(stores))
        finally:
            stores.close()
        # a replayed event is a harmless no-op (200), a rejected one is a client error (422)
        return _json(200 if result["status"] in ("applied", "duplicate", "stored_no_plan") else 422, result)

    if len(parts) == 3 and parts[0] == "rollback":
        denied = _check("rollback", role)
        if denied:
            return denied
        from .orchestrate import rollback
        try:
            return _json(200, rollback(parts[1], int(parts[2])))
        except ValueError as exc:
            return _error(404, str(exc))

    return _error(404, "not found")


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, ctype, payload):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _handle(self, method):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._send(*_error(400, "bad Content-Length"))
            return
        if length > MAX_BODY_BYTES:
            self._send(*_error(413, "request body too large"))
            return
        body = self.rfile.read(length) if length else b""
        status, ctype, payload = dispatch(method, self.path, self.headers, body)
        self._send(status, ctype, payload)

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def log_message(self, fmt, *args):
        return  # keep the console quiet; the audit log records API writes


def make_server(host="127.0.0.1", port=8000):
    return ThreadingHTTPServer((host, port), Handler)


DASHBOARD_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>L&amp;D pipeline dashboard</title>
<style>
 :root { --fg:#1d2330; --muted:#5b6475; --bg:#f6f7fb; --card:#fff; --line:#dfe3ec; --accent:#2f5d9e; }
 @media (prefers-color-scheme: dark) { :root { --fg:#e6e9f2; --muted:#9aa3b5; --bg:#141821; --card:#1c2230; --line:#2c3446; --accent:#7aa7e6; } }
 body { margin:0; font:14px/1.45 system-ui, sans-serif; color:var(--fg); background:var(--bg); }
 header { padding:14px 20px; background:var(--card); border-bottom:1px solid var(--line); display:flex; gap:16px; align-items:center; flex-wrap:wrap; }
 header h1 { font-size:17px; margin:0 12px 0 0; }
 select, button { font:inherit; padding:6px 10px; border:1px solid var(--line); border-radius:6px; background:var(--card); color:var(--fg); }
 button { cursor:pointer; } button.active { border-color:var(--accent); color:var(--accent); }
 nav { display:flex; gap:6px; padding:10px 20px; flex-wrap:wrap; }
 main { padding:0 20px 30px; }
 .note { color:var(--muted); font-size:12px; padding:0 20px 10px; }
 .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px; margin:8px 0; }
 .grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(230px,1fr)); gap:10px; }
 pre { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:12px; overflow:auto; max-height:70vh; font-size:12px; }
 .muted { color:var(--muted); } .err { color:#b3261e; }
</style></head>
<body>
<header>
  <h1>L&amp;D pipeline</h1>
  <label>Role <select id="role"></select></label>
  <label>Employee ID <input id="empid" size="8" placeholder="employee role only"></label>
  <span class="muted" id="who"></span>
</header>
<p class="note">Local prototype on 127.0.0.1 with synthetic data. The role selector is an access check for the demo, not authentication.</p>
<nav id="tabs"></nav>
<main>
  <div id="view"></div>
  <pre id="out" hidden></pre>
</main>
<script>
const TABS = [
  ["overview", "Overview", null],
  ["employees", "Employees", "employees"],
  ["quality", "Data quality", "quality"],
  ["events", "Schedule events", "events"],
  ["monitoring", "Monitoring", "monitoring"],
  ["runs", "Runs", "runs"]
];
let currentTab = "overview";
const roleSel = document.getElementById("role");
const view = document.getElementById("view");
const out = document.getElementById("out");

async function api(path) {
  const headers = { "X-Role": roleSel.value };
  const emp = document.getElementById("empid").value.trim();
  if (emp) headers["X-Employee-Id"] = emp;
  const res = await fetch(path, { headers });
  const body = await res.json();
  return { ok: res.ok, status: res.status, body };
}

function showJSON(obj) {
  view.innerHTML = "";
  out.hidden = false;
  out.textContent = JSON.stringify(obj, null, 2);
}

function card(title, text) {
  const d = document.createElement("div");
  d.className = "card";
  const h = document.createElement("strong");
  h.textContent = title;
  const p = document.createElement("div");
  p.className = "muted";
  p.textContent = text;
  d.append(h, p);
  return d;
}

function denied(res) {
  const p = document.createElement("p");
  p.className = "err";
  p.textContent = res.body.error || ("request failed: " + res.status);
  view.replaceChildren(p);
  out.hidden = true;
}

async function renderOverview() {
  const h = await api("/api/health");
  const grid = document.createElement("div");
  grid.className = "grid";
  grid.append(card("Service", h.body.status + " (as-of " + h.body.as_of + ")"));
  grid.append(card("Latest run", h.body.latest_run || "none yet"));
  grid.append(card("Role", roleSel.value + " (view and endpoint access depends on the role)"));
  view.replaceChildren(grid);
  out.hidden = true;
}

async function renderEmployees() {
  const res = await api("/api/employees");
  if (!res.ok) return denied(res);
  const grid = document.createElement("div");
  grid.className = "grid";
  for (const e of res.body.employees) {
    const c = card(e.employee_id, e.plan_id + " v" + e.version + " | " + e.status);
    c.style.cursor = "pointer";
    c.onclick = async () => {
      const p = await api("/api/plans/" + encodeURIComponent(e.employee_id));
      p.ok ? showJSON(p.body) : denied(p);
    };
    grid.append(c);
  }
  view.replaceChildren(grid);
  out.hidden = true;
}

async function renderJSON(route) {
  const res = await api(route);
  if (!res.ok) return denied(res);
  showJSON(res.body);
}

async function renderTab(tab) {
  currentTab = tab;
  for (const b of document.querySelectorAll("nav button")) {
    b.classList.toggle("active", b.dataset.tab === tab);
  }
  if (tab === "overview") return renderOverview();
  if (tab === "employees") return renderEmployees();
  if (tab === "quality") return renderJSON("/api/quality");
  if (tab === "events") return renderJSON("/api/events");
  if (tab === "monitoring") return renderJSON("/api/monitoring");
  if (tab === "runs") return renderJSON("/api/runs");
}

async function init() {
  const roles = (await api("/api/roles")).body.roles;
  for (const r of roles) {
    const o = document.createElement("option");
    o.value = r; o.textContent = r;
    roleSel.append(o);
  }
  roleSel.value = "manager";
  const nav = document.getElementById("tabs");
  for (const [key, label] of TABS) {
    const b = document.createElement("button");
    b.textContent = label;
    b.dataset.tab = key;
    b.onclick = () => renderTab(key);
    nav.append(b);
  }
  roleSel.onchange = () => renderTab(currentTab);
  renderTab("overview");
}
init();
</script>
</body></html>
"""
