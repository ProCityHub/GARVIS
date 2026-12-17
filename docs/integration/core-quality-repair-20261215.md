# GARVIS core quality and evidence recovery repair

Architect and mathematical author: Adrien D. Thomas / ProCityHub.
Baseline: dd7c5865e6c292ff3556e69f815fc57ca49f8c27 (PR #182).

## Observed defects

The baseline report-only CI job succeeded overall while reporting 62 isolated Ruff
findings, 51 mypy errors in 22 core files, and 76% core coverage. The standard
checks exclude or suppress portions of the core. Their green status was not evidence
that the complete core was clean.

KnowledgeLedger recovery opened SQLite in writable/create mode and its connection
context managers did not explicitly close connections. A payload digest could match
JSON containing nonfinite numbers, duplicate keys, or a non-object report.

## Repairs

- Resolve isolated lint findings without new exclusions or suppressions.
- Define explicit verification/provenance keyword schemas and a memory-reader protocol.
- Narrow optional values, distinguish local/network request types, and type containers.
- Remove three audit-store method duplicates only after verifying identical ASTs;
  retain the implementation that previously determined runtime behavior.
- Keep canonical OAB and RSI equations unchanged.
- Close knowledge-ledger connections explicitly. Recover with SQLite read-only mode;
  absent evidence raises FileNotFoundError without creating a database.
- Reject malformed/nonfinite recovered reports even when their stored digest matches.
- Preserve atomic writes and idempotent identical reports.

## Validation commands

Using the existing locked development environment and PYTHONPATH=src:

- ruff check
- ruff check --isolated src/garvis
- mypy --config-file .github/core-mypy.ini src/garvis
- mypy . --exclude site
- pytest tests/garvis/test_knowledge_persistence_integrity.py tests/test_crash_recovery.py tests/test_brain_research.py -q
- pytest -q
- git diff --check

The focused persistence/research suite passed 20 tests. Core mypy passed 124 files;
standard mypy passed 577 files. Both lint commands passed. Full pytest passed
2053 tests and 30 subtests, with 1 skip and 11 warnings. Syntax compilation and
diff whitespace checks passed. Exact-head GitHub results are recorded in the PR
once observed.

## Scope and residual limitations

No workflow, ruleset, dependency, or lint/type exclusion is changed. The isolated
core configuration is not strict proof of correctness and permits untyped bodies.
Core coverage has not been represented as 100%. External authenticity/anchoring,
general intelligence, consciousness, broad task transfer, and complete cross-repository
operation remain unestablished. SHA-256 consistency is not proof of truth/authenticity.
Missing evidence is not interpreted as an empty verified history.
