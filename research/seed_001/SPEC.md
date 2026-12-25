# GARVIS Seed 001 — Stage 1 (Single Seed)

Owner and final authority: Adrien D. Thomas (ProCityHub/GARVIS).
Stage-1 defaults approved 2026-12-24. This package is a research proposal
for review. It is not a merge, a runtime change, or an empirical claim.

## Epistemic boundary

- Canonical Lattice Law `C_t = O_t · A_t^α · B_t^β` stays `HYPOTHESIS_UNDER_TEST`.
- The retracted scalar-phi product (R-003) stays `RETRACTED`.
- `PASS` / `FAIL` apply to software tests only.
- This work makes no AGI or consciousness claim.
- Copies and echoes are not independent evidence.

## Scope

Stage 1 implements one seed. Files:

- `research/seed_001/__init__.py`
- `research/seed_001/SPEC.md`
- `research/seed_001/seed_001.py`
- `tests/garvis/test_seed_001.py`

Governed runtime files, including `heartbeat_kernel.py`, `heartbeat_service.py`,
`pyproject.toml`, and `src/lattice_constants.ts`, stay untouched.

## Reuse (zero duplication)

| Need | Source |
|---|---|
| `PHI`, `ALPHA`, `BETA`, `positive`, `Measurement`, `lattice_c`, `lattice_law`, `rsi_transition` | `src/garvis/article_xix_math.py` |
| `freeze_math`, `replay_math` | `src/garvis/article_xix_learning.py` |
| Evidence Ledger (`RAW_PRE` → `PREDICT` → `ACT` → `RAW_POST` → `DIFF` → `VERIFY` → `LEARN`) | `src/garvis/episodes/filer.py` (`EpisodeFiler`) |
| RSI gate | `src/garvis/episodes/rsi_verification.py` (`assess_episode`, `committed_advance_allowed`) |
| Echo provenance (`independent_evidence=False`) | `src/garvis_native/tracing.py` |

`src/garvis/lattice_cognition/native_propagation.py::propagate()` is not used.
That path advances a candidate without a verification gate.

Constants, `C`, and RSI arithmetic are imported. They are not redefined here.

## Locked Stage-1 state

Neutral chamber address `chamber_address = 0` is stored separately from OAB
`Measurement` inputs. OAB values must be finite and strictly positive. Zero is
never passed into OAB, and no epsilon floor is applied.

`SeedState` is a frozen 6-tuple `(x, f, theta, E, t, n)`.

Approved neutral initial state:

`S_0 = (x=0.0, f=1.0, theta=0.0, E=1.0, t=0.0, n=0)`

Initial `R_0` must be passed explicitly. The recommended value is `R_0 = 1.0`.
`R_0` is validated with `positive(R_0)`. A missing or non-positive `R_0` is
rejected; it is not invented.

## Actor and transition

The Stage-1 actor is the identity state transformation:

`identity_actor(state, dt, dtheta=0.0) -> SeedState`

Its numeric Actor value is supplied explicitly as `A_t = 1.0` through
`Measurement` with provenance. The value is not inferred from the function.

The phase-preserving transition is:

`predict_next(state, action, dt, dtheta=0.0) -> SeedState`

with explicit `dt > 0`:

`S_{n+1} = (x_n, f_n, (theta_n + dtheta) % (2π), E_n, t_n + dt, n + 1)`

Per the 2026-12-07 Classical-Quantum Bridge correction, `C_t` is a scalar
output. RSI is the operator whose diagonal fixed point is `R = C`. Two states
with identical `(O, A, B)` and identical `C_t` can still differ in relative
phase `theta_n`. Phase is carried beside scalar `C_t` and is never inverted
from `C_t`.

## Verification bands

Observed `S_obs` is compared with frozen predicted `S_pred` by component
absolute diffs. Phase uses the circular difference
`abs((theta_obs - theta_pred + π) % (2π) - π)`.

Defaults: `eps_ver = 1e-6`, `eps_amb = 1e-3`.

- `AMBIGUOUS` if any observed field is missing or non-finite (`None`, `NaN`,
  `Inf`), if the post-action observation or observed OAB is omitted, or if
  `eps_ver < max_diff <= eps_amb`. Predictions are not copied in as
  observations.
- `VERIFIED` iff all fields are finite, `max_diff <= eps_ver`, and
  `EpisodeFiler` / `committed_advance_allowed()` passes.
- `FAILED` iff all fields are finite and `max_diff > eps_amb`.

Failed or ambiguous heartbeats leave `R` unchanged. The candidate is preserved
on the ledger. RSI advances as `R' = R^β · C^α` only after a verified
heartbeat, using `rsi_transition`.

## Two-layer memory

**Evidence Ledger.** Every completed attempt (`VERIFIED`, `FAILED`,
`AMBIGUOUS`) is appended to `EpisodeFiler` with provenance (`episode_nonce`,
`record_id`, `prev_sha256`, `chain_sha256`, `corrects`) linked to the
`SeedState` transition record. Corrections append; they do not overwrite.
`PREDICT` is frozen before `ACT`.

**Verified Echo Memory (`EchoMemory`).** A separate read/append view containing
only `VERIFIED` accepted `LEARN` entries. `FAILED` and `AMBIGUOUS` records stay
off this view. Echoed entries carry `independent_evidence=False`.

## Replay

A recorded episode can be replayed from the frozen `PREDICT` body and the
hash chain. Replay recomputes `S_{n+1}`, `C_t`, the seed observation outcome,
and `R_{t+1}`, and checks witness integrity. Missing seed fields, a recorded
`VERIFY` status that disagrees with the recomputed outcome, or a tampered
witness holds `R`. Replay uses the verification bands recorded in `DIFF` and
decodes EpisodeFiler signed-zero tokens before classification. Default cycle
ids are chosen from persisted episode directories, independently of accepted
`n` and of any process-local counter. Injectable clock hooks keep echo
timestamps reproducible.
`EpisodeFiler` record ids remain those of the recorded episode; replay reads
them rather than inventing a second chain.

## Software completion gate

`tests/garvis/test_seed_001.py` contains ten named tests covering constants,
neutral initialization, positive OAB enforcement, identity transformation,
frozen prediction integrity, verified / failed / ambiguous RSI behaviour,
ledger versus echo separation (including same-`C` different-`theta`
distinguishability), and deterministic replay.
