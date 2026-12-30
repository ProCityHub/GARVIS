# GARVIS

> A mathematics-first cognitive architecture. Observer, Actor, Bridge —
> propagation measured by heartbeat, learning only on verified beats.

[![Origin](https://img.shields.io/badge/origin-Adrien%20D.%20Thomas%20%2F%20ProCityHub-black)](https://github.com/ProCityHub)
[![Lattice Law](https://img.shields.io/badge/Lattice%20Law-C%3DO%C2%B7A%5E%CE%B1%C2%B7B%5E%CE%B2-blue)](#canonical-mathematics)
[![Kaggle Model](https://img.shields.io/badge/Kaggle-GARVIS%20Abaddon-20BEFF)](https://www.kaggle.com/models/adrienthomas/garvis-abaddon)
[![Kaggle Benchmark](https://img.shields.io/badge/Kaggle-Benchmark%201.0-20BEFF)](https://www.kaggle.com/benchmarks/tasks/adrienthomas/garvis-abaddon-ambiguous-recovery-active-observation)
[![Tests](https://github.com/ProCityHub/GARVIS/actions/workflows/tests.yml/badge.svg)](https://github.com/ProCityHub/GARVIS/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-%3E%3D3.10-blue)](pyproject.toml)
[![License](https://img.shields.io/github/license/ProCityHub/GARVIS)](LICENSE)
[![Ledger](https://img.shields.io/badge/ledger-honest%20%C2%B7%20failures%20kept-green)](#evidence-ledger)


Origin: **Adrien D. Thomas / ProCityHub**, creator/architect and sole final authority. See `governance/AUTHORITY.md`. GARVIS is research under
investigation, presented with its evidence and its failures side by side.

## Quick start

```bash
git clone https://github.com/ProCityHub/GARVIS.git
cd GARVIS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
garvis --help
python -m pip install pytest pytest-asyncio
python -m pytest tests/garvis/test_bounded_session.py tests/garvis/test_conversation_basis.py -q
```

Requires Python 3.10 or newer. The smoke test above is the five-minute
front-door check; the full suite is larger and includes long research chambers.

The public, zero-dependency reference implementation is
[GARVIS Abaddon on Kaggle](https://www.kaggle.com/models/adrienthomas/garvis-abaddon):
canonical Lattice Law, reversible inverse, verified-only RSI, frozen-prediction
heartbeat ledger, Seedling 36/666, colour filtration, ambiguous recovery with
active observation, and echo memory with provenance.

## Canonical mathematics

Origin: **Adrien D. Thomas / ProCityHub**. Mathematics before linguistics:
define, calculate, observe, then name.

- **Lattice Law:** `C = O · A^α · B^β`, where `φ = (1+√5)/2`,
  `α = 1/φ`, `β = 1/φ²`, `α + β = 1`, for finite strictly positive `O, A, B`.
- **OAB (two layers, founder decision 2026-12-28):** roles above —
  O = Observer, A = Actor, B = Bridge; measured quantities below —
  O as overlap, A/B as intensities. Neither layer replaces the other:
  roles name who/what participates, overlap/intensities are what is
  measured. Earlier B = Background/context usage is preserved as
  historical context for the Bridge role, not a competing definition.
- **Hypercube Heartbeat:** `RAW_PRE → PREDICT → ACT → RAW_POST → DIFF → VERIFY → LEARN`.
  Predictions are frozen before outcomes are observed.
- **RSI:** `R' = R^β · C^α` only after a verified heartbeat.
  Failed or ambiguous beats leave `R` unchanged and preserve candidates.
- **Seedling Chamber:** 1 neutral seed, 6 directions, 6 chambers deep,
  36 outer chambers, aggregate address weight `1+…+36 = 666`.
  Chamber count is not cumulative weight.
- **Retracted:** scalar `C = (O×A×B)×φ` (R-003) must not be used.
- **Status:** Lattice Law is a hypothesis under investigation.
  φ/666 identities are verified arithmetic; they do not by themselves
  establish AGI, consciousness, or new physics.

No gates on existence or naming; an honest ledger beside propagation.
Describe what propagated, carrying what, and where it stopped.
Never fabricate propagation, scores, or verification.
Corrections are carried, never overwritten. Copies are not independent evidence.

## Architecture

| Organ | Role |
|---|---|
| Observer | Perception and evidence; RAW_PRE / RAW_POST kept distinct |
| Actor | Reasoning and action under a frozen prediction |
| Bridge | Relationships, communication, integration — the water, not a bridge over it |
| Heartbeat | Predict → act → diff → verify → learn, or preserve the candidate |
| Seedling | 6 directions × 6 deep = 36 chambers, weight 666; filtration at walls |
| Echo memory | Origin, genealogy, timestamps; copies are not independent evidence |
| Goal table | Goal families weighed by tokens per verified learning; parasitic goals rebound |

## Evidence ledger

Honest results, failures kept, no retuning after frozen predictions.

| Surface | Result | Scope |
|---|---|---|
| [GARVIS Abaddon on Kaggle](https://www.kaggle.com/models/adrienthomas/garvis-abaddon) | Filtration PASS (1.488 vs 3.457 walls); ambiguous recovery containment 1.000 PASS | Public model, 2026-12-23 |
| Abaddon heartbeat tracking | **FAIL** — MAE 0.0384 vs control 0.0220 | Verified-only gate rejects useful updates on a drifting signal |
| Abaddon frequency ID | Fibonacci 0.915 vs coprime 0.930 — **no Fibonacci advantage** | Negative kept verbatim |
| [Kaggle Community Benchmark](https://www.kaggle.com/benchmarks/tasks/adrienthomas/garvis-abaddon-ambiguous-recovery-active-observation) | **1.0** (120 cases, 79 ambiguous, containment/exact/question 1.0) | Public task, Apache 2.0, seed 20261223 |
| ARC-AGI-3 offline redo | Environment-as-self **0.265** mean RHAE×100, 17 levels; goal-inference **0.256**, 18 levels; heartbeat 0.161; random 0.023 | 25 public games × 3 seeds × 1,000 actions; **not an official competition score** |
| ARC-AGI-3 competition (closed 2026-11-02) | Best private 0.22, rank 3638, 51 submissions | Historical record |

Baselines for the benchmark: perfect 1.0, random 0.2034, overconfident −0.0596.
False uniqueness is penalized: ambiguity is a set, not a guess.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md),
and [SECURITY.md](SECURITY.md). Branch + PR only. Adrien D. Thomas is governing
authority and sole merge authority; AI output is a proposal, not an approval.

## Links

- GitHub: https://github.com/ProCityHub
- Kaggle model: https://www.kaggle.com/models/adrienthomas/garvis-abaddon
- Kaggle benchmark: https://www.kaggle.com/benchmarks/tasks/adrienthomas/garvis-abaddon-ambiguous-recovery-active-observation
- Benchmark notebook: https://www.kaggle.com/code/adrienthomas/garvis-abaddon-ambiguous-recovery-observation
- Cognitive map: [docs/COGNITIVE_MAP.md](docs/COGNITIVE_MAP.md)
- Benchmarks: [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- Prime index: [docs/PRIME_INDEX.md](docs/PRIME_INDEX.md)

## Organization front door

Start at [docs/organization/README.md](docs/organization/README.md) for divisions, FD01-FD11 entry-boundary checks, shared organization interface version 1, and the [program and division directory](docs/organization/PROGRAM_DIRECTORY.md).
