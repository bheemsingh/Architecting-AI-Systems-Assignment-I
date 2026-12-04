# ACI Assignment I – End-to-End Data & Feature Pipeline for an AI-Enabled L&D System

Prototype for the L&D competency, onboarding and career-progression system described in `ACI\task 1.docx`.
Synthetic data only. Python 3.8 with pandas, scikit-learn, python-docx and matplotlib; SQLite and JSON storage.

## Contents
| Path | What it is |
|---|---|
| `report/Architecture and Pipeline Report.docx` | Architecture and pipeline report (CONOPS, storage, quality, DPDP, features, plans, versioning, tests, limitations) |
| `report/figures/` | architecture diagram and before/after timelines |
| `DEMO_WALKTHROUGH.md` | step-by-step demo (about 5 minutes) with commands |
| `run_pipeline.py` | command line: `batch`, `events`, `rollback`, `show` |
| `pipeline/` | the pipeline modules (ingestion, quality gates, silver, features, store, planner, scheduler, monitor, access, orchestration) |
| `data/generator/gen_synthetic.py` | creates the synthetic dataset (four cases and adhoc documents) |
| `data/raw/` | the raw landing files (bronze input) |
| `config/settings.json` | as-of date, thresholds, skill dictionary, responsibility map, role matrix |
| `tests/test_pipeline.py`, `tests/test_review_fixes.py`, `tests/test_api.py` | 93 automated tests (run from the project folder) |
| `tests/fixtures/events/` | the three schedule-change events used in the demo |
| `runs/RUN-2026-12-07-BASE/` | plans (v1), manager views after the events, role views, monitoring, summary |
| `runs/timeline_diffs/` | versioned timeline diffs for each applied event |
| `lake/`, `store/`, `logs/`, `quarantine/`, `events/` | data layers, databases, audit log, quarantine records, event listener folders |
| `evidence/` | console output of the batch, events and tests |

## Local API and dashboard (optional extra, not required by the assignment)
The assignment asks for a pipeline prototype, a report and a demo. This API and dashboard were added on request and are not part of the graded deliverables. They fail closed: a request with no role is refused, and an employee can read only their own plan (send `X-Employee-Id`).
Start with `python -I run_api.py` (serves on this computer only, http://127.0.0.1:8000). Then open:
- Dashboard: http://127.0.0.1:8000/dashboard
- API health: http://127.0.0.1:8000/api/health
- Roles: http://127.0.0.1:8000/api/roles
- Plans (role-shaped): http://127.0.0.1:8000/api/plans/E1001 (send the role in the X-Role header or ?role=)
- Quality (HR only): http://127.0.0.1:8000/api/quality
- Events: http://127.0.0.1:8000/api/events
- Monitoring (HR only): http://127.0.0.1:8000/api/monitoring

The role comes from the `X-Role` header or the `role` query parameter. It is an access check for the prototype, not authentication. Do not expose the service beyond a trusted machine: the data is personal, and a public link needs real authentication, hosting and HR approval first.

## Reproduce
```
python -I data\generator\gen_synthetic.py .
python -I run_pipeline.py batch --run-id RUN-2026-12-07-BASE --inject-ingest-failures 2
copy tests\fixtures\events\*.json events\inbox\
python -I run_pipeline.py events
python -I run_pipeline.py show E1001 --role manager
python -I -m unittest discover -s tests -p "test_*.py" -v
python -I report\build_report.py
```

## Status
- Implemented and tested: ingestion with retries, data profiling (counts only), quality gates (PII masking in all free text including nested records, quarantine with fallback routing to an owner, as-of exclusion including nested 360 feedback and current-year appraisals, mandatory event time, orphan records, contradictory feedback, catalog and rubric validation, outdated rubric version), PoC stack reconciliation against documents, silver normalisation with provenance, shared feature logic with registry, online and offline stores with a real skew check (offline CSV against the online row), a runtime fairness parity check, plan generation with prerequisites, weighted rubric criteria and pending reviewer sign-off, event-driven recalculation that validates before it writes and writes in one transaction (idempotent, versioned diffs for all three cases), lineage and a deterministic input hash on every plan, a batch re-run that includes stored events and does not undo newer event-driven versions, per-employee failure isolation, rollback, drift, recurring-slippage and definition-change monitoring, role-based views, retention purge (dry run by default).
- Not done in this prototype: real HRMS / LMS / calendar connectors; database-level access control; keyed pseudonyms; a single-employee on-demand entry point; a semantic (embedding) retriever; the 5-minute demo video (use the walkthrough); upload to a shared Google Drive folder (not done without your go-ahead).
- Team: Group 61 (on the report title page).
