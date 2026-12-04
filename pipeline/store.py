"""Storage layers.

OLTP (store/oltp.db)      active plans, plan versions, module schedule, timelines, events, online features
OLAP (store/olap.db)      star schema for analysis: dim_employee, dim_module, fact_feature_snapshot, fact_plan_module
Lake (lake/gold/)         offline feature snapshots as CSV (training / backtesting)
Vector index (in memory)  TF-IDF over non-confidential JDs, modules and PoC briefs, rebuilt from silver each run
Registry (store/)         feature_registry.json with the feature version and definitions
"""
import csv
import json
import sqlite3

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .common import ensure_dir, path, now_iso, write_json
from .features import FEATURE_VERSION, REGISTRY

OLTP_SCHEMA = """
CREATE TABLE IF NOT EXISTS plans (
    plan_id TEXT, employee_id TEXT, version INTEGER, status TEXT, is_active INTEGER,
    created_at TEXT, input_hash TEXT, rules_version TEXT, plan_json TEXT,
    PRIMARY KEY (plan_id, version));
CREATE TABLE IF NOT EXISTS plan_modules (
    plan_id TEXT, version INTEGER, module_id TEXT, order_no INTEGER, start_week INTEGER, end_week INTEGER,
    start_date TEXT, end_date TEXT, hours REAL, PRIMARY KEY (plan_id, version, module_id));
CREATE TABLE IF NOT EXISTS timeline_versions (
    employee_id TEXT, from_version INTEGER, to_version INTEGER, event_id TEXT, diff_json TEXT,
    latency_ms REAL, created_at TEXT);
CREATE TABLE IF NOT EXISTS schedule_events (
    event_id TEXT PRIMARY KEY, employee_id TEXT, event_type TEXT, start_date TEXT, end_date TEXT,
    learning_hours_per_week REAL, event_time TEXT, source TEXT, processed_at TEXT);
CREATE TABLE IF NOT EXISTS online_features (
    employee_id TEXT PRIMARY KEY, as_of TEXT, feature_version TEXT, feature_hash TEXT, payload_json TEXT,
    updated_at TEXT);
CREATE TABLE IF NOT EXISTS quarantine_log (
    run_id TEXT, kind TEXT, record_id TEXT, reasons_json TEXT);
CREATE TABLE IF NOT EXISTS poc_deadlines (
    employee_id TEXT, brief_id TEXT, deadline TEXT, updated_by_event TEXT, updated_at TEXT, event_time TEXT,
    PRIMARY KEY (employee_id, brief_id));
"""

OLAP_SCHEMA = """
CREATE TABLE IF NOT EXISTS dim_employee (
    employee_id TEXT PRIMARY KEY, track TEXT, current_role TEXT, target_jd_id TEXT, jd_version TEXT);
CREATE TABLE IF NOT EXISTS dim_module (
    module_id TEXT PRIMARY KEY, title TEXT, hours REAL, reviewer_role TEXT);
CREATE TABLE IF NOT EXISTS fact_feature_snapshot (
    as_of TEXT, employee_id TEXT, feature TEXT, value REAL, feature_version TEXT);
CREATE TABLE IF NOT EXISTS fact_plan_module (
    run_id TEXT, plan_id TEXT, version INTEGER, module_id TEXT, hours REAL, start_week INTEGER, end_week INTEGER);
"""


class Stores:
    def __init__(self):
        ensure_dir(path("store"))
        self.oltp = sqlite3.connect(path("store", "oltp.db"))
        self.olap = sqlite3.connect(path("store", "olap.db"))
        self.oltp.executescript(OLTP_SCHEMA)
        self.olap.executescript(OLAP_SCHEMA)
        # databases created before event_time was added to poc_deadlines are upgraded in place
        columns = [r[1] for r in self.oltp.execute("PRAGMA table_info(poc_deadlines)").fetchall()]
        if "event_time" not in columns:
            self.oltp.execute("ALTER TABLE poc_deadlines ADD COLUMN event_time TEXT")
            self.oltp.commit()

    def close(self):
        self.oltp.commit()
        self.olap.commit()
        self.oltp.close()
        self.olap.close()

    # ---------------------------------------------------------- plans (OLTP)
    def next_version(self, plan_id):
        row = self.oltp.execute("SELECT MAX(version) FROM plans WHERE plan_id = ?", (plan_id,)).fetchone()
        return (row[0] or 0) + 1

    def save_plan(self, plan, status=None, commit=True):
        """Store a new plan version and make it the active one, all or nothing. The status column follows the
        plan's own status, so a plan that is held for review stays held. With commit=False the caller owns the
        transaction (the schedule engine writes the event, the plan and the diff together)."""
        status = status or plan.get("status") or "DRAFT_PENDING_HUMAN_APPROVAL"
        version = self.next_version(plan["plan_id"])
        plan["version"] = version
        plan["status"] = status
        try:
            self.oltp.execute("UPDATE plans SET is_active = 0 WHERE plan_id = ?", (plan["plan_id"],))
            self.oltp.execute("INSERT INTO plans VALUES (?,?,?,?,?,?,?,?,?)",
                              (plan["plan_id"], plan["employee_id"], version, status, 1, now_iso(),
                               plan["input_hash"], plan["rules_version"], json.dumps(plan, ensure_ascii=False)))
            for m in plan["modules"]:
                self.oltp.execute("INSERT INTO plan_modules VALUES (?,?,?,?,?,?,?,?,?)",
                                  (plan["plan_id"], version, m["module_id"], m["order"], m["start_week"],
                                   m["end_week"], m["start_date"], m["end_date"], m["hours"]))
            if commit:
                self.oltp.commit()
        except Exception:
            if commit:
                self.oltp.rollback()      # never leave a half-written version behind
            raise
        return version

    def active_plan(self, employee_id):
        row = self.oltp.execute(
            "SELECT plan_json FROM plans WHERE employee_id = ? AND is_active = 1", (employee_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def plan_versions(self, employee_id):
        return self.oltp.execute(
            "SELECT plan_id, version, status, is_active, created_at FROM plans WHERE employee_id = ? "
            "ORDER BY version", (employee_id,)).fetchall()

    def rollback(self, employee_id, version):
        """Make an earlier version the active one. Versions are never deleted, so rollback is itself audited."""
        row = self.oltp.execute("SELECT plan_id FROM plans WHERE employee_id = ? AND version = ?",
                                (employee_id, version)).fetchone()
        if row is None:
            raise ValueError(f"no version {version} for {employee_id}")
        self.oltp.execute("UPDATE plans SET is_active = 0 WHERE plan_id = ?", (row[0],))
        self.oltp.execute("UPDATE plans SET is_active = 1 WHERE plan_id = ? AND version = ?", (row[0], version))
        self.oltp.commit()
        return row[0]

    def save_timeline_diff(self, employee_id, from_v, to_v, event_id, diff, latency_ms, commit=True):
        self.oltp.execute("INSERT INTO timeline_versions VALUES (?,?,?,?,?,?,?)",
                          (employee_id, from_v, to_v, event_id, json.dumps(diff, ensure_ascii=False),
                           latency_ms, now_iso()))
        if commit:
            self.oltp.commit()

    def save_event(self, e, commit=True):
        self.oltp.execute("INSERT OR REPLACE INTO schedule_events VALUES (?,?,?,?,?,?,?,?,?)",
                          (e["event_id"], e["employee_id"], e["event_type"], e["start_date"], e["end_date"],
                           e["learning_hours_per_week"], e["event_time"], e.get("source"), now_iso()))
        if commit:
            self.oltp.commit()

    def all_events(self):
        """Every stored schedule event (HRMS feed rows and listener events), for every employee."""
        rows = self.oltp.execute(
            "SELECT event_id, employee_id, event_type, start_date, end_date, learning_hours_per_week, event_time, "
            "source FROM schedule_events").fetchall()
        keys = ["event_id", "employee_id", "event_type", "start_date", "end_date",
                "learning_hours_per_week", "event_time", "source"]
        return [dict(zip(keys, r)) for r in rows]

    def events_for(self, employee_id):
        rows = self.oltp.execute(
            "SELECT event_id, employee_id, event_type, start_date, end_date, learning_hours_per_week, event_time, "
            "source FROM schedule_events WHERE employee_id = ?", (employee_id,)).fetchall()
        keys = ["event_id", "employee_id", "event_type", "start_date", "end_date",
                "learning_hours_per_week", "event_time", "source"]
        return [dict(zip(keys, r)) for r in rows]

    def save_deadline(self, employee_id, brief_id, deadline, event_id, event_time=None, commit=True):
        self.oltp.execute("INSERT OR REPLACE INTO poc_deadlines VALUES (?,?,?,?,?,?)",
                          (employee_id, brief_id, deadline, event_id, now_iso(), event_time))
        if commit:
            self.oltp.commit()

    def get_deadline(self, employee_id, brief_id, as_of=None):
        """The moved PoC deadline, or None. With as_of, a move that was only known after that date is ignored
        (point-in-time rule, the same leakage guard as for every other input)."""
        row = self.oltp.execute(
            "SELECT deadline, event_time FROM poc_deadlines WHERE employee_id = ? AND brief_id = ?",
            (employee_id, brief_id)).fetchone()
        if row is None:
            return None
        if as_of is not None and row[1] is not None and row[1] > as_of:
            return None
        return row[0]

    def event_seen(self, event_id):
        """True when an event with this id was already applied (events are idempotent)."""
        for sql in ("SELECT 1 FROM timeline_versions WHERE event_id = ?",
                    "SELECT 1 FROM schedule_events WHERE event_id = ?",
                    "SELECT 1 FROM poc_deadlines WHERE updated_by_event = ?"):
            if self.oltp.execute(sql, (event_id,)).fetchone():
                return True
        return False

    def latest_event_time(self, employee_id):
        """Latest event_time of any stored event for the employee (capacity events and PoC deadline moves)."""
        row = self.oltp.execute(
            "SELECT MAX(t) FROM (SELECT event_time AS t FROM schedule_events WHERE employee_id = ? "
            "UNION ALL SELECT event_time FROM poc_deadlines WHERE employee_id = ?)",
            (employee_id, employee_id)).fetchone()
        return row[0] if row and row[0] else None

    def record_quarantine(self, run_id, kind, record_id, reasons):
        self.oltp.execute("INSERT INTO quarantine_log VALUES (?,?,?,?)",
                          (run_id, kind, record_id, json.dumps(reasons)))
        self.oltp.commit()

    # --------------------------------------------------- online features (OLTP)
    def upsert_online(self, employee_id, as_of, feature_hash, features, commit=True):
        self.oltp.execute("INSERT OR REPLACE INTO online_features VALUES (?,?,?,?,?,?)",
                          (employee_id, as_of, FEATURE_VERSION, feature_hash, json.dumps(features), now_iso()))
        if commit:
            self.oltp.commit()

    def get_online(self, employee_id):
        row = self.oltp.execute("SELECT as_of, feature_version, feature_hash, payload_json FROM online_features "
                                "WHERE employee_id = ?", (employee_id,)).fetchone()
        if row is None:
            return None
        return {"as_of": row[0], "feature_version": row[1], "feature_hash": row[2], "features": json.loads(row[3])}

    # ---------------------------------------------------------- OLAP (star)
    def load_dimensions(self, profiles, learning):
        for p in profiles:
            self.olap.execute("INSERT OR REPLACE INTO dim_employee VALUES (?,?,?,?,?)",
                              (p["employee_id"], p["track"], p.get("current_role"), p["target_jd_id"],
                               p["jd_version"]))
        for m in learning["modules"]:
            self.olap.execute("INSERT OR REPLACE INTO dim_module VALUES (?,?,?,?)",
                              (m["module_id"], m["title"], m["hours"], m["evaluation"]["reviewer_role"]))
        self.olap.commit()

    def load_feature_snapshot(self, as_of, rows):
        self.olap.execute("DELETE FROM fact_feature_snapshot WHERE as_of = ?", (as_of,))
        for eid, feats in rows.items():
            for name, value in feats.items():
                if value is not None:
                    self.olap.execute("INSERT INTO fact_feature_snapshot VALUES (?,?,?,?,?)",
                                      (as_of, eid, name, float(value), FEATURE_VERSION))
        self.olap.commit()

    def load_plan_facts(self, run_id, plans):
        for p in plans:
            for m in p["modules"]:
                self.olap.execute("INSERT INTO fact_plan_module VALUES (?,?,?,?,?,?,?)",
                                  (run_id, p["plan_id"], p["version"], m["module_id"], m["hours"],
                                   m["start_week"], m["end_week"]))
        self.olap.commit()


def write_offline_snapshot(as_of, rows, run_id):
    """Offline feature set for training and backtesting. Stored as CSV in the gold layer."""
    out_dir = ensure_dir(path("lake", "gold", run_id))
    names = sorted({k for feats in rows.values() for k in feats})
    out = f"{out_dir}/features_{as_of}.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["as_of", "employee_id"] + names)
        for eid in sorted(rows):
            writer.writerow([as_of, eid] + [rows[eid].get(n) for n in names])
    return out


def write_registry(registry_hash):
    ensure_dir(path("store"))
    write_json(path("store", "feature_registry.json"),
               {"version": FEATURE_VERSION, "registry_sha256": registry_hash, "features": REGISTRY})


class VectorIndex:
    """TF-IDF document index. Confidential documents are excluded at build time (role-based access)."""

    def __init__(self, docs):
        self.ids = [d["id"] for d in docs]
        self.texts = [d["text"] for d in docs]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(self.texts)

    def search(self, query, k=3):
        if not self.ids:
            return []
        sims = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        order = sims.argsort()[::-1][:k]
        return [{"id": self.ids[i], "score": round(float(sims[i]), 4)} for i in order if sims[i] > 0]
