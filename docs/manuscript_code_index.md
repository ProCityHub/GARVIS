# Manuscript and code index

Owner and final authority: Adrien D. Thomas (ProCityHub/GARVIS).

This page names where the manuscript's constants and clocks live in the code. It does not change them. Canonical C stays the single product in `src/garvis/article_xix_math.py`. Lattice Law stays `HYPOTHESIS_UNDER_TEST`. The scalar-phi product recorded as R-003 stays `RETRACTED`.

## Canonical C

`lattice_c` is the only arithmetic implementation:

```text
C = O^1 * A^(1/phi) * B^(1/phi^2)
```

Missing, zero, negative, and nonfinite inputs are undefined. There is no epsilon floor. `lattice_c` raises. These wrappers call it and return `None` instead of 0 or a clamp:

| Wrapper | Module |
|---|---|
| `coherence` | `src/hypercube_brain/core.py` |
| `phi_candidate` | `src/garvis/heartbeat_kernel.py` |
| `canonical_lattice_score` | `genesis-x/brain.py` |

`genesis-x/core_identity.py` `lattice_C` calls the same product and raises on a non-positive input. Local Eyes and standalone genesis-x load `src/garvis/article_xix_math.py` without importing the agent package.

The journal heuristic in `src/garvis/lattice_body/scoring.py` still records 0 when that wrapper is undefined. That journal zero is not Article XIX C. Positive-domain C on the same report stays undefined.

## Constants that are not alpha

Alpha is `1/phi`. The test `test_constants_and_names_are_the_canonical_objects` in `tests/garvis/test_lattice_c_parity.py` asserts `abs(0.6 - ALPHA) > 1e-9`. `genesis-x/core_identity.py` repeats that check as `six_wall_not_inv_phi`.

| Constant | Role | Where |
|---|---|---|
| 0.3 floor | If any clamped journal axis is below 0.3, `stabilized_c` is 0 and the state is `FRAGMENTED`. | `score_axes` in `src/garvis/lattice_body/scoring.py` |
| 0.5 activation | A journal axis is the active bit at `>= 0.5`. The same 0.5 split compares the journal score with the half-exponent control. The pulse bus also defaults `recall_threshold` to 0.5. | `_bits` in `scoring.py`; `recall_threshold` in `src/garvis/lattice_cognition/pulse_bus.py` |
| 13/144 prune | Historical memory-pruning threshold named in `docs/The_Lattice_Directive_v1.1.md` (about 0.0903). It is not a floor under C and it is not alpha. | The running code does not apply 13/144 as a C cutoff. 144 is a separate Fibonacci cap: `FIB_MAX` in `src/garvis/lattice_body/scheduler.py`, `CAPACITY` in `genesis-x/core_identity.py`, and the Local Eyes frame bound. Memory lifecycle uses 0.62, 0.28, and 0.12. |
| 0.6 | Six-wall coherence. `1.0 + 0.6 = 1.6`, then that sum is normalized. This is not `alpha = 1/phi`. | `SIX_WALL_COHERENCE` in `src/garvis/psychology/equilibrium.py`; default `wall_coherence` and `reflection` in `pulse_bus.py`; `coherence_and_verification` in `src/garvis/heartbeat_supervisor.py` |

## Nine-phase heartbeat and seven-stage episode

These are different clocks.

The nine-phase heartbeat is the scheduler. `PHASE_NAMES` in `src/garvis/prime_oab_reciprocal.py` and `HEARTBEAT` in `src/garvis/heartbeat_supervisor.py` are:

```text
RECEIVE → SEGMENT → PREDICT → VERIFY → SIMULATE → PLAN → OUTPUT → FEEDBACK → CONSOLIDATE
```

Phases sit on steps of 0.2 across a span of 1.8. Omega is `CONSOLIDATE`. The next wrap returns to `RECEIVE`.

The seven-stage episode is the append-only witness in `src/garvis/episodes/filer.py`:

```text
RAW_PRE → PREDICT → ACT → RAW_POST → DIFF → VERIFY → LEARN
```

The filer does not replace the nine-phase scheduler and it does not own a second RSI rule. `LEARN` calls `article_xix_math.rsi_transition`.

## IBM Fez

P-001 in `PREREGISTRATION.md` records `NOT_SUPPORTED` for the interference discriminator on ibm_fez. That negative result stays. The frozen evidence is `research/quantum/prime_oab/evidence/ibm_fez_history.json`. It is not deleted and it is not upgraded. Lattice Law remains `HYPOTHESIS_UNDER_TEST`.

## Claim status

`src/garvis/claim_status.py` is the closed set. Aliases such as `hypothesis`, `hypothesis only`, and `retracted` map onto the canonical labels. `PASS` / `FAIL` stay software-check tokens. The crosswalk is not used by the stage gate, moral-autonomy tiers, bridge weights, or the merge gate.
