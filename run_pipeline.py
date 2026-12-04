"""Command-line entry point.

  python -I run_pipeline.py batch [--inject-ingest-failures N] [--run-id ID]
  python -I run_pipeline.py events                 apply every JSON event in events/inbox
  python -I run_pipeline.py rollback EMPLOYEE VERSION
  python -I run_pipeline.py show EMPLOYEE          print the active plan
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline.orchestrate import process_inbox, purge_expired, rollback, run_batch  # noqa: E402
from pipeline.common import path, read_json  # noqa: E402
from pipeline.access import redact  # noqa: E402
from pipeline.store import Stores  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("batch")
    b.add_argument("--inject-ingest-failures", type=int, default=0)
    b.add_argument("--run-id", default=None)
    sub.add_parser("events")
    r = sub.add_parser("rollback")
    r.add_argument("employee")
    r.add_argument("version", type=int)
    pg = sub.add_parser("purge", help="retention: list (dry run) or delete expired quarantine folders")
    pg.add_argument("--apply", action="store_true")
    pg.add_argument("--days", type=int, default=None)
    s = sub.add_parser("show")
    s.add_argument("employee")
    s.add_argument("--role", default="manager", help="employee | ld_partner | sme_assessor | manager | hr_committee")
    args = parser.parse_args(argv)

    if args.cmd == "batch":
        summary = run_batch(run_id=args.run_id, inject_ingest_failures=args.inject_ingest_failures)
        print(json.dumps({k: summary[k] for k in summary if k != "monitoring"}, indent=2, ensure_ascii=False))
        return 0 if summary["status"] == "completed" else 1
    if args.cmd == "events":
        results = process_inbox()
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "purge":
        expired = purge_expired(days=args.days, apply=args.apply)
        print(json.dumps({"applied": args.apply, "expired_folders": expired}, indent=2))
        return 0
    if args.cmd == "rollback":
        print(json.dumps(rollback(args.employee, args.version), indent=2))
        return 0
    if args.cmd == "show":
        stores = Stores()
        try:
            plan = stores.active_plan(args.employee)
        finally:
            stores.close()
        if plan is None:
            print("no active plan")
            return 0
        print(json.dumps(redact(plan, args.role), indent=2, ensure_ascii=False))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
