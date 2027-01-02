# P-EMO-060  Chapters 55, 57, 60 push-pull versus net direction

Owner and final authority: Adrien D. Thomas (ProCityHub/GARVIS).

Frozen on 2026-12-31, before any held-out hypothesis label is interpreted.
`SHA256SUMS` hash-locks this file, `config.json`, and the harness scripts.
A change to any of them changes the digest. This document states the rules.
It does not apply the repository's reserved empirical outcome labels; the
runner writes those labels into `results.json` only.

This directory is research-only. It does not modify `src/`,
`src/lattice_constants.ts`, `article_xix_math`, the canonical score
`C = O · A^(1/φ) · B^(1/φ²)`, the Moral Autonomy or Bridge gates or
weights, the `0.6` defaults, RSI, or `src/garvis/memory_lifecycle.py`.
No runtime module under `src/` imports this package. Main wins on Lattice
files. The harness makes no network calls. The harness uses the Python
standard library only.

## What this study is

Chapters 55, 57, and 60 of *GENESIS X* ask whether approach and avoidance
should be kept as two signals, whether a missing value should stay
missing, and whether a net direction is enough to choose. The manuscript
body is not vendored here. The generator, the worlds, and the arms below
are the frozen synthetic re-implementation of that request.

The data are synthetic. They are not recorded episodes. A recovered
structure in these worlds is not a measurement of a person, a feeling, or
a clinical state.

The book's arithmetic example is frozen as an identity check:
`P = 0.8`, `Q = 0.7` gives `D = P − Q = 0.1` and `H = P + Q = 1.5`,
within absolute floating-point tolerance `1e-12`.

## What this study is not

* The Lattice Law stays `HYPOTHESIS_UNDER_TEST`.
* The scalar-multiplier form `C = (O × A × B) × φ` stays `RETRACTED`
  (organization retraction R-003). This harness does not use it.
* General intelligence is not established.
* Consciousness is not established.
* Emotion recognition is not established.
* Physical energy is not claimed. No output carries a joule or newton
  unit.
* No output carries an emotion score or an AGI percentage.

## Latent state, choices, and contexts

Each trial draws a latent state `e = (v, a, P, Q, d, u)` and a context
index in `{0, 1, 2, 3}`.

* `P` and `Q` are approach and avoidance intensities in `[0, 1]`.
* `v` is a valence distractor in `[-1, 1]`, only weakly related to
  `P − Q`.
* `a` is an arousal distractor in `[0, 1]`, only weakly related to
  `(P + Q) / 2`.
* `d` is an unused distractor in `[0, 1]`.
* `u` is an unobserved residual in `[-1, 1]` that shifts observation
  noise.

The choice set is `{approach, avoid, freeze}`. Freeze is the deferral
action.

With probability `0.30` both `P` and `Q` are drawn from `[0.65, 1]`.
Otherwise both are drawn from `[0, 1]`. Then

```
v = clip(0.35 * (P - Q) + 0.65 * U(-1, 1), -1, 1)
a = clip(0.30 * (P + Q) / 2 + 0.70 * U(0, 1), 0, 1)
```

`d` is uniform on `[0, 1]`. `u` is uniform on `[-1, 1]`. Context is
uniform on the four indices.

## Frozen worlds

The three worlds are frozen before any run.

**W_H, positive control.** Choice depends on `D = P − Q` and
`H = P + Q`. High ambivalence leads to deferral:

* freeze if `H >= 1.30`
* else approach if `D >= 0.12`
* else avoid if `D <= -0.12`
* else freeze

Push-pull is expected to beat D-only here, because D-only cannot see `H`.

**W_D, negative control.** Choice depends only on `D`:

* approach if `D >= 0.18`
* avoid if `D <= -0.18`
* else freeze

Push-pull must not beat D-only beyond the frozen rule in H2. A win for
push-pull on this world is an overfit signal and is reported.

**W_ctx, null control.** Choice depends only on context:

* context 0 → approach
* context 1 → avoid
* context 2 → freeze
* context 3 → approach

Every emotion representation is expected to tie context-only.

Choices are deterministic given the latent state and the world. The
oracle arm sees the latent `P`, `Q`, and context and applies the frozen
rule. Bayes accuracy on these deterministic worlds is `1`.

## Observations, noise, and missingness

Each of `v`, `a`, `P`, `Q`, and `d` is observed with Irwin-Hall noise:
twelve uniform draws, `sum - 6`, multiplied by `0.08`, plus `0.02 * u`,
then clipped to the channel range. The generator does not call a libm
Gaussian.

Two missingness regimes are frozen.

* **MCAR.** Each of the five channels is missing independently with
  probability `0.20`.
* **MNAR.** Each of the five channels is missing independently with
  probability `clip(0.08 + 0.70 * Q_latent, 0, 0.95)`. High latent `Q`
  is more often missing. Context is never missing.

A missing channel is stored as `None` with a true missingness flag.

## Seeds and sample sizes

Tuning seeds are `60060001` through `60060030`. Held-out seeds are
`60061001` through `60061030`. The two sets are disjoint. Tuning seeds
are not used for hypothesis labels.

Each seed, world, regime, and split draws `220` training rows and `220`
held-out rows. The stream seed is

```
seed * 1000003 + world_index * 10007 + regime_index * 1009
+ split_bit * 97 + 17
```

where `split_bit` is `0` for train and `1` for test.

## Shared learner

Every learned arm uses the same multinomial logistic model, three
classes, intercept unregularized, L2 `0.05` on the other weights,
learning rate `0.40`, and `500` full-batch epochs. Weights start at
zero. Training-split means and scales standardize every non-context
column. Hyperparameters are frozen. They are not retuned after held-out
scoring.

Probabilities are clipped to `[1e-12, 1 - 1e-12]` and renormalized
before log-loss.

## Arms

All representation contrasts for H1, H2, and H3 use MCAR. Missing
channels used by the arm are filled with `0` and accompanied by a
missingness indicator, except context-only, which has no emotion
channel. No representation arm abstains.

1. `context_only` — four context indicators.
2. `valence_arousal` — context, observed `v`, observed `a`, `miss_v`,
   `miss_a`.
3. `d_only` — context, `D = P − Q` when both are present and `0`
   otherwise, and `miss_D = miss_P or miss_Q`.
4. `push_pull` — context, observed `P`, observed `Q`, `miss_P`,
   `miss_Q`.
5. `push_pull_shuffled` — the same features as push-pull after the
   frozen shuffle defined below.
6. Missingness pair, evaluated under MNAR:
   * `push_pull_impute0` — context, `P`, `Q`, missing filled with `0`,
     no indicators, no abstention. This is the synthetic analogue of
     filling a missing arousal with `0.0`.
   * `push_pull_missing_as_missing` — context, `P`, `Q` filled with
     `0`, plus `miss_P` and `miss_Q`. The arm abstains when `P` or `Q`
     is missing and the posterior maximum is strictly below frozen
     `τ = 0.55`.

`src/garvis/memory_lifecycle.py` currently defaults a missing arousal
argument to `0.0`. This study measures the synthetic cost of that fill
rule. It does not change the default.

## Shuffled (P, Q) null, defined before any run

Within each world, regime, seed, and split, the observed `(P, Q)` pair
is permuted as a block together with `miss_P` and `miss_Q`. Context,
`v`, `a`, `d`, and the choice stay on the original row. Train and test
are shuffled separately. The shuffle seed is

```
60069901 + world_index * 17 + regime_index * 3 + split_bit + seed * 13
```

This destroys the association between `(P, Q)` and the choice while
preserving the marginal distribution of the pair and of its missingness.
Because the pair is fully shuffled, the expected performance is
context-only level, not D-only level. The invalidity rule still uses
both comparators: the shuffled arm must fall away from intact push-pull
and must not beat D-only.

The held-out W_H MCAR run is INVALID unless both of the following hold:

* the paired-bootstrap 95% interval of
  `log_loss(shuffled) - log_loss(push_pull)` lies entirely above `0`
* the paired-bootstrap 95% interval of
  `log_loss(d_only) - log_loss(shuffled)` does not lie entirely above
  `0`

If the run is INVALID, every hypothesis label is recorded as
inconclusive and protocol integrity is FAIL.

## Metrics

Held-out metrics, pooled across the 30 held-out seeds:

* log-loss
* accuracy
* multiclass Brier quantity
* ECE with 15 equal-width confidence bins
* abstention rate
* selective accuracy on committed rows
* coverage-adjusted accuracy, counting an abstention as not correct
* per-context error breakdown

Contrasts use `1000` paired bootstrap resamples of held-out rows.
The bootstrap seed base is `60069001`. The 95% interval is the 2.5 and
97.5 percentiles of the resampled mean difference.

Every held-out misclassification and every held-out abstention is
written to `failures.jsonl`.

## Hypotheses

H1. In W_H under MCAR, push-pull has lower held-out log-loss than
D-only. The contrast is `log_loss(d_only) - log_loss(push_pull)`. The
hypothesis holds when the 95% interval lies entirely above `0`.

H2. In W_D under MCAR, push-pull does not beat D-only. The same
contrast is used. The hypothesis holds when the interval includes `0`
or lies entirely below `0`. If the interval lies entirely above `0`,
the overfit signal is reported. The descriptive tolerance `0.010` is
recorded beside the interval and does not replace the interval rule.

H3. In W_ctx under MCAR, no emotion arm beats context-only. For each
of valence-arousal, D-only, push-pull, and shuffled, the contrast is
`log_loss(emotion_arm) - log_loss(context_only)`. The hypothesis holds
when no interval lies entirely below `0`.

H4. Under MNAR, pooled across the three worlds,
`push_pull_missing_as_missing` has lower ECE than `push_pull_impute0`.
The primary contrast is
`ECE(impute0) - ECE(missing_as_missing)`, where impute0 ECE uses every
held-out row and missing-as-missing ECE uses committed rows only.
Abstention rate and coverage-adjusted accuracy are reported.

The matched-set companion, preregistered here so that abstention cannot
unfairly change the comparison, recomputes both ECEs on the rows where
missing-as-missing committed. H4 holds only when both the primary
interval and the matched-set interval lie entirely above `0`. If one
interval does so and the other does not, the label is inconclusive. If
either interval lies entirely below `0` and neither lies entirely above
`0`, the label is the negative empirical label. Otherwise the label is
inconclusive.

## Sanity checks, before held-out scoring

Software checks use PASS / FAIL.

1. The identities `D = P − Q` and `H = P + Q` hold, including the
   `0.8` / `0.7` example.
2. The oracle arm on a development seed outside the tuning and
   held-out ranges reaches accuracy at least `0.99` and log-loss at
   most `0.05`.
3. On that same development draw, shuffled push-pull has higher
   log-loss than intact push-pull.

Held-out scoring does not start if a sanity check is FAIL.

## Protocol integrity

Protocol integrity is PASS only if:

1. This file, `config.json`, and `SHA256SUMS` are committed before
   held-out scoring.
2. Tuning and held-out seeds are disjoint.
3. Sanity checks are PASS.
4. The shuffled-null invalidity rule does not fire.
5. `results.json` and `failures.jsonl` contain the preregistered
   metrics and every held-out failure.

## Out of scope

Lattice constants, moral-autonomy weights, bridge weights, the `0.6`
defaults, RSI, `memory_lifecycle.py`, network access, deployment, and
any claim that a synthetic choice task is general intelligence,
consciousness, emotion recognition, or physical energy.
