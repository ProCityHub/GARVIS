# Benchmarks and evidence ledger

Snapshot: **2026-12-24** (evening, America/Edmonton). Verify live state
on GitHub/Kaggle before quoting; open-PR status below is as last
observed that evening and will move.

Rule of this page: failures are published next to passes. A result is
labelled verified, hypothesis, or not supported — never upgraded by
wording.

## GitHub — GARVIS native kernel

Repository: <https://github.com/ProCityHub/GARVIS>

Merged 2026-12-24 (normal merges, required checks green, branches
deleted; one earlier approved admin bypass on PR #199 only):

- #199 professional upgrade (README, ownership, community-health files;
  `CLAUDE.md` deleted) · #200 docs renamed "GARVIS by ProCityHub" ·
  #201 native kernel v0.2.0 · #202 vendor imports cut off ·
  #203 derived `src/agents` kernel deleted (438 files; 1,548 tests
  passed, 1 skipped; coverage gate set to the measured 84% baseline,
  not faked to the old 95) · #205 `requests` removed (stdlib HTTP
  client) · #206 `pydantic`/`griffe` direct deps removed ·
  #207 `typing-extensions` removed · #208 `mcp` removed ·
  #209 authority pilot switched to advisory-only `pull_request` ·
  #210 optional-numpy guard merged (merge commit `c011600`) ·
  #211 deployment guide aligned with advisory-only pilot.

Result: **direct runtime `dependencies = []`** — zero. `fastapi` and
`mkdocstrings` remain dev-only tooling decisions, not runtime deps.

Also merged 2026-12-24 evening: #213 least-privilege Tests workflow
permissions (merge `8af0b78`) and #212 Seed 001 Stage 1 research
(merge `cb7631a`; research-only — Stage-2 design and any runtime
implementation are not approved by that PR). Main at `cb7631a` was
observed with 10/10 checks passed and 0 open PRs that evening; the
sole open issue was #96, left open intentionally. Verify live before
quoting.

## Kaggle — GARVIS Abaddon

- Model: <https://www.kaggle.com/models/adrienthomas/garvis-abaddon>
  (published public 2026-12-23)
- Community benchmark:
  <https://www.kaggle.com/benchmarks/tasks/adrienthomas/garvis-abaddon-ambiguous-recovery-active-observation>
  — score **1.0 on 120 cases** (ambiguous recovery / active
  observation). This is a bounded benchmark result, not a general
  intelligence claim.
- Honest internal benchmark, failures kept:
  - Filtration: **1.488 vs 3.457 walls** (pass)
  - Candidate containment: **500/500** (pass)
  - Heartbeat: **FAIL** — 0.0384 vs 0.0220
  - Fibonacci advantage: **no advantage found** (not supported)

## Kaggle — Name That LLM

- Competition: <https://www.kaggle.com/competitions/name-that-llm>
- Notebook: <https://www.kaggle.com/code/adrienthomas/name-that-llm-filtration-baseline>
- Submitted 2026-12-24 (Version 2, internet disabled as required):
  **public score 0.263**.
- Local out-of-fold balanced accuracy was 0.3015 and the recreated
  Kaggle notebook's OOF was 0.2533 — neither is the leaderboard score;
  0.263 is. Final-submission selection and the exact final deadline
  (mid-January 2027; sources conflicted) must be verified on Kaggle.

## Kaggle — Physical-Engineering's Last Exam

- Competition: <https://www.kaggle.com/competitions/physical-engineerings-last-exam>
- Entered as Adrien Thomas; existing writeup "GARVIS ARCHIMEDES V2"
  submitted. Deadline **2027-01-05**.
- Abaddon-integrated harness exists locally with 18/18 tests passing,
  but the required development run is **blocked**: no Docker/uv and
  insufficient local CPU/RAM, no model credentials configured, manifest
  and official kit checks pending. No new submission is claimed.

## Robotics benchmark (PR #204, merged)

Preregistered Chapter 51 O-P-A-V benchmark: **H3/H4 supported;
H1/H2/H5 not supported.** Review caveats (shuffled-control /
preregistration mismatch, possible non-held-out certification) are
recorded; impact confined to the offline research benchmark.

## Standing negative results

- Four preregistered φ-exponent runs: **NOT_SUPPORTED** for a
  privileged φ advantage.
- Scalar `C = (O×A×B)×φ`: **retracted (R-003)**; canonical form is
  `C = O·A^α·B^β` only.
- Diagonal `C = k²` and `V_φ` optics: not supported as claimed.
- AGI / consciousness / new physics: **not established**. Collective
  integration remains a hypothesis under test.
- Pasted recurrence timings from other agents (2026-12-24) are
  reported, not independently verified, until rerun with inspectable
  records. A local seed demo (14/14 tests, 2026-12-24, not yet in this repo)
  is a rerun path for the bookkeeping claims.

## Rerun paths

- GARVIS kernel: repository test suite on GitHub (see repo README). Filtration rerun: `tests/garvis/test_filtration.py`.
- Cognitive links: [COGNITIVE_MAP.md](COGNITIVE_MAP.md);
  index: [PRIME_INDEX.md](PRIME_INDEX.md).
- Abaddon: Kaggle model + benchmark links above.
