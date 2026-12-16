# P-PEC-001  Prediction-error learning curve

Owner and final authority: Adrien D. Thomas (ProCityHub/GARVIS).

Frozen on 2026-12-13, before the synthetic result JSON is interpreted.
`SHA256SUMS` hash-locks this file and the harness scripts. A change to
any of them changes the digest. This document states the rules. It does
not apply the repository's reserved empirical outcome labels; the run
writes those labels into the JSON report only.

This directory is research-only. It does not modify `src/garvis/episodes/filer.py`,
`src/garvis/episodes/rsi_verification.py`, `heartbeat_service.py`,
`heartbeat_kernel.py`, `article_xix_math`, `src/lattice_constants.ts`,
the canonical score, the Moral Autonomy or Bridge gates or weights, the
`0.6` defaults, `research/strategy_reliability`, or
`research/golden_weighting`. No runtime module under `src/` imports this
package. Main wins on Lattice files.

## What this study is

A measurement of filed episodes in chain order. For each scored episode
the error is the absolute gap between the frozen prediction and the
measured value, on canonical C and on the observer, actor, and bridge
axes. The question is whether that error declines along the chain, and
whether the frozen prediction beats simple baselines on the last third
of the scored episodes.

Canonical C is obtained only by calling
`garvis.raw_observation.positive_domain_c`. This package does not retype
that formula.

The synthetic streams exist to check the instrument. They are not
recorded episodes.

## What this study is not

* The Lattice Law stays `HYPOTHESIS_UNDER_TEST`.
* The scalar-multiplier form `C = (O × A × B) × φ` stays `RETRACTED`
  (organization retraction R-003). This harness does not use it.
* General intelligence is not established.
* Consciousness is not established.
* A synthetic stream drawn from a generator that was told to get sharper
  is a software check of this curve. It is not evidence that a deployed
  system is learning, and it is not a claim of autonomous improvement.
* `INSUFFICIENT_N` is the honest label when recorded empirical episodes
  are fewer than the minimum N from the power rule below.

## Read path

`extract.py` opens an existing episode directory with `EpisodeFiler`.
It lists cycles in checkpoint order. That order is chain position `t`,
starting at 1. For each cycle it calls `replay` and `validate_chain`,
then `assess_records`. It does not recompute a chain digest, does not
reimplement the freeze check, and does not append, truncate, or replace
filer files.

`MODEL_ONLY` and `EMPIRICAL` stay in separate lanes. No metric is computed
on a concatenated lane, and no primary endpoint is their average.

## Holds and exclusions

Canonical C is undefined when any of observer, actor, or bridge is
missing, non-finite, or not strictly positive, on the frozen side or the
measured side. An integer that does not convert to a finite float is the
same hold. An undefined C is counted under `undefined_c`. It is not
entered as `0.0`. A mean over an empty defined set is null, not `0.0`.
The remaining cycles are still read.

An empirical episode with undefined C is excluded from the scored series.
A `MODEL_ONLY` episode without a measured post stays in the model-only
lane and is not relabeled as `undefined_c`.

Other exclusions, in this order:

1. `replay` raises `EpisodeOrderError` and the message contains
   `replay hash mismatch`: `replayed`.
2. Any other `replay` failure: `broken_chain`.
3. `validate_chain` fails and a record's `prev_sha256` does not equal the
   previous record's `sha256`: `stale`. The chain digest is not recomputed
   here.
4. Any other `validate_chain` failure, including a nonce failure:
   `broken_chain`.
5. The episode nonce was already consumed by an earlier cycle in
   checkpoint order: `replayed`.
6. The committed `PREDICT` record has a `sha256_basis` other than `body`:
   `unbound_predict`. The body is not scored, because the stored digest
   does not bind it.
7. There is no `PREDICT` record, `assess_records` reports
   `predict_not_frozen`, or `predict_frozen_before_act` is false:
   `missing_frozen_predict`.
8. A required later stage is absent: `incomplete`.

## Hypotheses

Chain position `t` is the checkpoint order. Scored errors keep that `t`.
They are not renumbered after an exclusion.

Absolute error on an axis is `|measured - frozen|`. Absolute error on C
is `|C_measured - C_frozen|`, with both scores from `positive_domain_c`.

### H1 — negative error trend

On the scored episodes of one lane, the Theil-Sen slope of absolute error
against `t` is negative, and the one-sided permutation p-value is below
`0.05`. The slope is the median of pairwise slopes
`(e_j - e_i) / (t_j - t_i)` for `t_j ≠ t_i`. An even number of slopes uses
the average of the two central values.

The permutation distribution is 10,000 shuffles of the error order against
the fixed times. The p-value is `(b + 1) / (10000 + 1)`, where `b` is the
number of shuffles whose slope is less than or equal to the observed
slope. Shuffles stop early only inside the Monte Carlo power count, and
only once `b` is already too large for the affirmative label. The reported
p-value for a scored curve is the full 10,000 shuffles.

H1 receives the affirmative reserved label only when C and each axis
(O, A, and B) all meet that rule. Otherwise it receives the negative
reserved label. If the scored empirical count is below the minimum N from
H3, the label is `INSUFFICIENT_N` and the affirmative label is not used.

### H2 — frozen prediction against naive baselines

The last third is the final `n // 3` scored episodes of that lane. If
that width is below 2, H2 is `INSUFFICIENT_N`.

Baselines, using only information from earlier scored episodes:

* Persistence: the previous measured value. The first scored episode has
  no previous value, so its baseline residual is null, not `0.0`.
* Running mean: the mean of measured values strictly before the current
  episode. The current value is not included.
* Constant: the first scored measured value. This baseline is reported.
  It is not part of the H2 decision.

The contrast is `MAE_baseline - MAE_frozen` on the paired last-third
rows where the baseline is defined. The interval is a percentile
bootstrap (Hyndman-Fan type 7) of 10,000 resamples of those rows, at the
2.5 and 97.5 percentiles. A positive difference means the frozen
prediction has the smaller absolute error.

H2 receives the affirmative reserved label only when the interval for
persistence and the interval for the running mean both lie entirely above
0, on C and on each axis. Otherwise it receives the negative reserved
label. The same `INSUFFICIENT_N` gate as H1 applies to recorded episodes.

The skill score is `1 - MAE_frozen / MAE_baseline`. It is null when
either MAE is null or the baseline MAE is 0. It is not filled with `0.0`.

### H3 — instrument check

Two synthetic generators share one latent path:

* observer = `2 + 0.30 sin(2π t / 7)`
* actor = `3 + 0.25 cos(2π t / 5)`
* bridge = `4 + 0.20 sin(2π t / 11)`

`t` starts at 1. Gaussian noise is added to each latent axis in the order
observer, then actor, then bridge. A draw that is not finite and strictly
positive is rejected and redrawn, up to 10,000 times. It is not clipped
and it is not stored as zero.

* Learning stream: noise scale `σ_t = 0.05 / sqrt(t)`.
* Non-learning stream: noise scale `σ_t = 0.05`.

`SIGMA0 = 0.05`.

The benchmark learning stream has `N = 80` and seed `26121301`. It is
written through `EpisodeFiler` and read back through `extract.py`. The
read-back axes and canonical C must match the generator within a relative
tolerance of `1e-12`. The affirmative H1 label on that extracted stream
is required. Every scored row must have `predict_frozen_before_act` true,
and none may be marked as having seen `RAW_POST`.

Power is the fraction of 20 learning replicates, at a grid point, that
receive the affirmative H1 label under the same 10,000-shuffle rule.
The grid is `40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80`. The minimum N
is the smallest grid point whose power is at least `0.80`. If a smaller
evaluated grid point exists, its power must be below `0.80`. If the first
grid point already meets the target, that point is the minimum N; the
search does not invent an off-grid value. If no grid point meets the
target, the minimum N is null.

The false-positive rate is the fraction of 100 non-learning replicates
that receive the affirmative H1 label. It is computed at the benchmark N
and at the minimum N. Both rates must be at most `0.05`.

Monte Carlo replicates use the same generator as the filer writer. They
are not each written to disk. The benchmark stream is the one that passes
through `EpisodeFiler`, `replay`, `validate_chain`, and `assess_records`.
A mismatch between that extract and the generator makes the harness
invalid, and no recorded-episode label is reported.

Leakage control: six episodes whose frozen axes are copied from the
measured axes, with `saw_raw_post` true, written through `EpisodeFiler`.
Their C absolute error must be at most `1e-9` and the leakage flag must
be true. An in-memory copy of the same length must agree. Scored
predictions must still show `predict_frozen_before_act` true. A null MAE
is not treated as zero and is not flagged.

## Seeds

| Role | Value |
|---|---|
| Learning benchmark stream | 26121301 |
| Non-learning stream id | 26121302 |
| Permutation | 26121303 |
| Bootstrap | 26121304 |
| Power replicates | 26121305 |
| False-positive replicates | 26121306 |
| Leakage id | 26121307 |

Stream seed: `base + kind * 1000000000 + n * 1000000 + replicate`,
with `kind = 1` for learning and `kind = 2` for non-learning.

Permutation seed: `base + n * 1000000 + replicate * 100 + axis`,
with axis codes C = 1, O = 2, A = 3, B = 4.

Bootstrap seed: `base + n * 1000000 + axis * 100 + contrast`,
with contrast codes slope = 0, persistence = 1, running mean = 2,
constant = 3.

NumPy `Generator` (`default_rng`) is the only random source.

## Pass / fail

These software checks are separate from the reserved empirical labels.

* The harness is `VALID` only when H3 holds: the extracted learning
  stream receives the affirmative H1 label, power at the minimum N and
  at `N = 80` is at least `0.80`, the false-positive rate at both of
  those sizes is at most `0.05`, the leakage control flags a copied
  predictor, and the extract matches the generator.
* Seeded repeats of the report must be byte-identical. The unit test
  runs the report twice and compares the JSON.
* When the harness is `INVALID`, recorded-episode labels are withheld.
* When a recorded filer is scored and the scored empirical count is below
  the minimum N, H1 and H2 are `INSUFFICIENT_N`.
* The Lattice Law status in the report stays `HYPOTHESIS_UNDER_TEST`.
* The scalar-multiplier form stays `RETRACTED`.
* Lanes stay unpooled.

## Metrics written by the run

MAE and RMSE of C and of each axis. Theil-Sen slope, bootstrap interval,
Spearman rank correlation with `t`, and the one-sided permutation
p-value. Skill scores for the three baselines. Exclusion counts by
reason. Lane counts for `MODEL_ONLY` and `EMPIRICAL`, kept separate.
