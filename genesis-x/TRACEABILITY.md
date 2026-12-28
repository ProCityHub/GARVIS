# Genesis X traceability

Status date: 2026-12-28. This record links claims to the code, tests, issues,
and merge commits that support or bound them. It does not upgrade any claim:
canonical mathematics is preserved as written, sensors are report-only, and
issue #96 remains open for falsification.

Note on "GX 44": no `GX-44`, `GX44`, or `genesis-x/44` identifier exists in this
repository (verified 2026-12-28). This file is the traceability record for that
item; if 44 names an external artefact, its identifier must be added here
before any claim is attached to it.

## Matrix

| Item | Claim / scope | Implementation | Evidence / tests | Record |
| --- | --- | --- | --- | --- |
| Canonical O/A/B math | Two-layer naming decided by founder Adrien D. Thomas 2026-12-28: roles above (O = Observer, A = Actor, B = Bridge, `GOVERNANCE.md` Art. XVIII, `README.md`), measured quantities below (O as overlap, A/B as intensities); earlier B = Background/context preserved as historical context, not erased; no claim upgraded | `src/garvis/article_xix_math.py`, `src/garvis/article_xix_learning.py`, `ARTICLE_XIX_MATHEMATICS_FIRST.md` | PSP-009 lint sensor excludes E741 for the O role | PR #260, merge `e02f5e4` |
| Evidence integrity | Frozen evidence files atomically; exact-address retrieval only | `src/garvis/evidence_memory_trace.py` | `tests/garvis/test_evidence_memory_trace.py` (failed-commit rollback, gated duplicate race, distinct concurrent filings, re-entrancy) | PR #170; reinspection PR #259, merge `e819599` |
| Sensor separation | PSP-009 lint, PSP-010 typecheck, and coverage are separate report-only jobs, never gates | `.github/workflows/core-quality-observe.yml`, `.github/core-mypy.ini`, `.github/core-coverage.ini` | Sensor jobs pass independently on PR #260 | Issue #240; PR #260, merge `e02f5e4` |
| Workspace config | Valid VS Code settings/launch/tasks and devcontainer uv bootstrap | `.vscode/`, `.devcontainer/` | Required checks green before merge | PR #248, merge `b3d66c8` (head `2ff8a86`, updated `10a6511`) |
| Prior cascade | Preserve SHAs, do not rewrite history | — | — | PR #243 merge `f64de27`; PR #244 merge `28a018d` |
| Ownership/templates | Verified present; not recreated | `.github/CODEOWNERS`, `.github/ISSUE_TEMPLATE/`, `.github/PULL_REQUEST_TEMPLATE/` | Tree inspection 2026-12-28 | No change |
| Public claim | Genesis X / ProCityHub mathematics and falsification architecture | `genesis-x/`, `ARTICLE_XIX_MATHEMATICS_FIRST.md` | Astra-10 falsification skeleton recorded on the issue | Issue #96, open |

## Rules

- One PR per coherent change; merge only when required checks are green.
- Sensors report; they do not gate, and a green sensor never claims the core
  is clean.
- Evidence bytes, provenance strings, addresses, and merge SHAs are preserved
  exactly; corrections are new commits, never history rewrites.
- A claim moves only when its row gains implementation and test evidence.
