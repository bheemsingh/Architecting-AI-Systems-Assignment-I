"""Shared helpers: paths, hashing, JSON I/O, audit logging and retries."""
import datetime as dt
import hashlib
import json
import os
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SETTINGS_PATH = os.path.join(ROOT, "config", "settings.json")


def path(*parts):
    return os.path.join(ROOT, *parts)


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p


def load_settings():
    with open(SETTINGS_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_obj(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def read_json(p):
    # utf-8-sig accepts files with or without a byte-order mark (Windows shell redirects add one)
    with open(p, encoding="utf-8-sig") as fh:
        return json.load(fh)


def write_json(p, obj):
    ensure_dir(os.path.dirname(p))
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, sort_keys=True)


def now_iso():
    return dt.datetime.now().isoformat(timespec="seconds")


# Event types a schedule feed or the listener may carry. One definition, shared by the quality gates and
# the schedule engine, so the two cannot disagree about what is valid.
CAPACITY_EVENT_TYPES = ("release_crunch", "approved_leave", "travel", "audit_window", "poc_demo")
EVENT_TYPES = CAPACITY_EVENT_TYPES + ("deadline_shift",)


def audit_log_path():
    """logs/audit.jsonl, or the file named by the ACI_AUDIT_LOG environment variable (used by tests)."""
    return os.environ.get("ACI_AUDIT_LOG") or path("logs", "audit.jsonl")


class Audit:
    """Append-only JSON-lines audit log (one event per line)."""

    def __init__(self, run_id, log_path=None):
        self.run_id = run_id
        self.log_path = log_path or audit_log_path()
        ensure_dir(os.path.dirname(self.log_path))

    def event(self, stage, status, **detail):
        record = {"ts": now_iso(), "run_id": self.run_id, "stage": stage, "status": status}
        record.update(detail)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        return record


def retry(fn, attempts, backoff_seconds, audit=None, stage="", label=""):
    """Run fn with retries and linear back-off. Raises the last error after the final attempt."""
    last = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:  # the caller decides what is transient; here every error is retried
            last = exc
            if audit is not None:
                audit.event(stage, "retry", label=label, attempt=attempt, error=str(exc))
            if attempt < attempts:
                time.sleep(backoff_seconds * attempt)
    raise last
