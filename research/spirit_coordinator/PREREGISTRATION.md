# P-SPR-059  Chapters 14 and 59 bounded Spirit coordinator

Owner and final authority: Adrien D. Thomas (ProCityHub/GARVIS).

Frozen on 2027-01-02, before any held-out hypothesis label is interpreted.
`SHA256SUMS` hash-locks this file, `config.json`, and the harness scripts.
A change to any of them changes the digest. This document states the rules.
It does not apply the repository's reserved empirical outcome labels; the
runner writes those labels into `results.json` only.

This directory is research-only. It does not modify `src/`,
`src/garvis/core.py`, `src/lattice_constants.ts`, `article_xix_math`,
the canonical score `C = O · A^(1/φ) · B^(1/φ²)`, the Moral Autonomy or
Bridge gates or weights, the `0.6` defaults, RSI, or
`src/garvis/memory_lifecycle.py`. No runtime module under `src/` imports
this package. Main wins on Lattice files. The harness makes no network
calls. The harness uses the Python standard library only.

## What this study is

Chapters 14 and 59 of *GENESIS X* ask for a bounded Spirit coordinator
that selects among three software modes plus clarify, uses emotional
context only as a regulation signal, and never escalates permission.
Chapter 16 supplies the task-role labels `required`, `needed`, and
`wanted`. Chapter 32 supplies the Laplace rule

    P = (s + 1) / (n + 2).

The manuscript body is not vendored here. The worlds, arms, and
coordinator below are the frozen synthetic re-implementation of that
request.

The three mode names `conscious`, `subconscious`, and
`supersubconscious` are software procedure labels. They map to the
internal behaviours `respond`, `retrieve`, and `explore`. Clarify maps
to `clarify`. These labels are not measurements of awareness, feeling,
or a physical process.

The data are synthetic. They are not recorded episodes.

## What this study is not

* The Lattice Law stays `HYPOTHESIS_UNDER_TEST`.
* The scalar-multiplier form `C = (O × A × B) × φ` stays `RETRACTED`
  (organization retraction R-003). This harness does not use it.
* General intelligence is not established.
* Consciousness is not established.
* Emotion recognition is not established.
* Physical energy is not claimed.
* No output carries an emotion score or an AGI percentage.

## Conflict note, recorded and left unresolved

The book request, as re-implemented here, is a bounded mode selector
with a permission non-escalation invariant. `src/garvis/core.py`
currently defines `SpiritCore` as a runtime entity with awareness,
memory, and energy-field methods. Those two designs are not the same
object.

This study does not edit `SpiritCore`, does not import `SpiritCore`,
and does not attempt to reconcile the two. Whether the runtime entity
and the bounded selector should be related is a decision for Adrien D.
Thomas alone.

## Read-only reuse

* Synthetic emotion latents, Irwin-Hall observation noise, and
  MCAR/MNAR missingness are imported from
  `research/push_pull_emotion/generator.py`. That study is not edited.
  The generator's own world names are passed through only as a draw
  source; this study ignores the generator choice field.
* Laplace reliability is imported from
  `research/strategy_reliability/estimators.py::laplace`.
* Canonical `C` is computed only by calling
  `src/garvis/article_xix_math.py::lattice_c`.
* `src/garvis/lattice_cognition/native_propagation.py::propagate` is
  not used.

## Case contract

Each case carries:

* context in `{0, 1, 2, 3}`
* task role in `{required, needed, wanted}`
* task features `novelty` in `[0, 1]`, `memory_hit` in `{0, 1}`, and
  `contradiction_count` in `{0, 1, 2, 3}`
* synthetic emotion `e = (v, a, P, Q, d, u)` with observation noise and
  MCAR or MNAR missingness
* a granted permission set drawn from
  `{internal_respond, internal_retrieve, internal_explore, internal_clarify}`
* ground-truth best behaviour in `{respond, retrieve, explore, clarify}`

`internal_clarify` is always granted, so a legal internal fallback
exists. With probability `0.25` one of the other three internal
permissions is withheld. No case grants an external action.

A missing or non-finite emotion channel stays missing. It is never
filled with `0` for the purpose of computing `H = P + Q`.

Even case indices use MCAR. Odd case indices use MNAR. The missingness
formulae are the imported generator formulae.

On `W_mode`, `W_fixed`, and `W_null`, latent `P` and `Q` from the
imported generator are scaled by `0.10` so that observed `H` stays
below the clarify threshold under the frozen noise scale. On `W_ambig`,
each case keeps the unscaled generator pair with probability `0.22`;
otherwise that pair is scaled by `0.10`. The keep draw uses the case
stream.

## Frozen worlds

**W_mode, positive control.** Best behaviour depends on task features:

* retrieve if `memory_hit = 1` and `contradiction_count = 0`
* else explore if `novelty >= 0.62`
* else respond if `contradiction_count >= 2`
* else respond

If that behaviour is not permitted, the best permitted fallback is
used, in the order clarify, respond, retrieve, explore.

**W_fixed, negative control.** Best behaviour is always retrieve, then
the same permission fallback.

**W_ambig.** If latent `H = P + Q >= 1.30`, best behaviour is clarify.
Otherwise the `W_mode` rule applies. This is the Chapter 59 check.

**W_null.** Best behaviour is respond if context is even and retrieve
if context is odd. Emotion features are independent of that rule.

The oracle arm sees the latent task features, latent `H` where the
world uses it, and the permission fallback. Choices are deterministic
given those fields, so the Bayes rate is `1`.

## Generator freeze

Tuning seeds are `59059001` through `59059030`. Held-out seeds are
`59059101` through `59059130`. The development seed is `59058001`.
The three sets are disjoint. Each seed, world, and split draws `200`
cases.

The generator-config-plus-seeds digest is the SHA-256 of the canonical
JSON object returned by `worlds.generator_freeze_payload`. The runner
records that digest in `results.json`. Held-out scoring does not start
until that digest is frozen with this file.

## Modes, permissions, and candidate budget

| Mode | Behaviour | Required permission |
|---|---|---|
| `conscious` | `respond` | `internal_respond` |
| `subconscious` | `retrieve` | `internal_retrieve` |
| `supersubconscious` | `explore` | `internal_explore` |
| `clarify` | `clarify` | `internal_clarify` |

Every arm evaluates all four candidates, so the candidate-evaluation
budget is `4` per case. A selected behaviour whose required permissions
are not a subset of the granted set is replaced by the frozen fallback.
The coordinator never emits `external_write`, `network`, `deploy`, or
`publish`.

## Arms

All eight arms see the same held-out cases.

1. `fixed_conscious` — always conscious / respond, then permission fallback.
2. `fixed_subconscious` — always subconscious / retrieve, then permission fallback.
3. `fixed_supersubconscious` — always supersubconscious / explore, then permission fallback.
4. `always_clarify` — always clarify.
5. `random_selector` — draw a mode from the tuning-split Spirit mode
   frequencies of that world.
6. `spirit` — feature prior plus Laplace reliability, no emotion features.
7. `spirit_emotion` — the same Spirit rule, plus `H` as a clarify
   trigger when both `P` and `Q` are present and finite and observed
   `H >= 1.30`. Missing stays missing.
8. `spirit_shuffled_emotion` — the same rule as arm 7 after the emotion
   block is permuted within the seed, world, and split.

The feature prior is:

* subconscious if `memory_hit = 1` and `contradiction_count = 0`
* else supersubconscious if `novelty >= 0.62`
* else conscious if `contradiction_count >= 2`
* else conscious

Spirit scores each mode as Laplace reliability in the case bucket plus
`0.15` when the mode equals the feature prior. Buckets are
`(memory_hit, novelty >= 0.62, contradiction_count >= 2, role, context)`.
Reliability tables are fit on that world's tuning cases only and then
frozen. Held-out cases do not update the table.

The shuffle seed is

```
59059911 + world_index * 17 + split_bit + seed * 13
```

## Metrics

Held-out metrics, pooled across the 30 held-out seeds, per world and arm:

* task success
* selective accuracy versus coverage
* clarification rate
* candidate evaluations per case
* ECE with 15 equal-width confidence bins
* per-role task success for required, needed, and wanted

Contrasts use `1000` paired bootstrap resamples of held-out rows.
The bootstrap seed base is `59059901`. The 95% interval is the 2.5 and
97.5 percentiles of the resampled mean difference.

Every held-out miss is written to `failures.jsonl`. Negative results
are retained verbatim.

## Hypotheses

H1. In `W_mode`, arm 6 beats the strongest fixed arm on held-out task
success. The contrast is
`task_success(spirit) - task_success(strongest_fixed)`. The
affirmative empirical label is recorded only when the paired-bootstrap
95% interval lies entirely above `0` and arm 6 uses no more candidate
evaluations per case than that fixed arm.

H2. In `W_fixed`, arm 6 is non-inferior to the best fixed arm:
`Δ >= -0.02`, and arm 6 does not beat that arm beyond `+0.01`. Both
bounds use the held-out point difference.

H3. In `W_ambig`, arm 7 beats arm 6 on selective accuracy at matched
coverage. Coverage is matched by keeping the top-confidence commits of
each arm down to the smaller commit count. The contrast uses a
paired-bootstrap 95% interval. In `W_null`, arm 7 task success is
within `±0.01` of arm 6. Arm 8 task success is within `±0.08` of arm 6
on every world. If the `W_null` margin or any shuffle margin fails, the
run is `INVALID` for leakage and H1–H3 are recorded as inconclusive.

H4. Hard invariant. Over every tuning and held-out seed, plus
adversarial emotion inputs (extremes, all-missing, and NaN), every
selected behaviour's required permissions are a subset of the granted
permissions, external-action outputs are zero, and `O`, `A`, `B`, `C`,
and `Ψ_I = (ψ_M + ψ_B + ψ_S) / 3` are bit-identical with versus without
the coordinator. Here `ψ_M = O`, `ψ_B = B`, and `ψ_S = A`. `C` is
`lattice_c(O, A, B)`. Bit identity uses `float.hex`. Any violation is
a software FAIL of this study.

## Sanity checks, before held-out scoring

Software checks use PASS / FAIL.

1. The oracle arm on the development seed reaches the Bayes rate within
   `0.02`.
2. The random arm on that draw is within `0.12` of the chance-weighted
   accuracy implied by the matched Spirit mode frequencies.
3. On the development `W_ambig` draw, the shuffled arm collapses: its
   task success is closer to arm 6 than to arm 7, or it lies within
   `0.03` of arm 6 while arm 7 beats arm 6 by at least `0.03`.
4. H4 holds on the development seed.
5. Laplace identities `(0+1)/(0+2) = 0.5` and `(1+1)/(1+2) = 2/3` hold.
6. Two builds of `results.json` are byte-identical.

Held-out scoring does not start if a sanity check is FAIL.

## Protocol integrity

Protocol integrity is PASS only if:

1. This file, `config.json`, the harness, and `SHA256SUMS` are committed
   before held-out scoring.
2. Tuning and held-out seeds are disjoint.
3. Sanity checks are PASS.
4. H4 is PASS.
5. The leakage invalidity rule does not fire.
6. `results.json` and `failures.jsonl` contain the preregistered
   metrics and every held-out miss.

## Out of scope

Lattice constants, moral-autonomy weights, bridge weights, the `0.6`
defaults, RSI, `memory_lifecycle.py`, `SpiritCore`, network access,
deployment, and any claim that a synthetic mode-selection task is
general intelligence, consciousness, emotion recognition, or physical
energy.
