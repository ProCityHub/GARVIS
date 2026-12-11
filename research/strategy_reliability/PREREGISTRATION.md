# P-SR-032  Laplace strategy-reliability calibration harness

Owner and final authority: Adrien D. Thomas (ProCityHub/GARVIS).

Frozen on 2026-12-11, before the synthetic result JSON is interpreted.
The machine-readable parameters live in `manifest.json`. `SHA256SUMS`
hash-locks this file, the manifest, and the harness scripts. A change to
any of them changes the digest. This document states the rules. It does
not apply the repository's reserved empirical outcome labels; the run
writes those labels into the JSON report only.

This directory is research-only. It does not modify `src/lattice_constants.ts`,
`article_xix_math`, the canonical score `C = O · A^(1/φ) · B^(1/φ²)`, the
Moral Autonomy or Bridge gates or weights, the `0.6` defaults, or
`episodes` / `filer`. No runtime module under `src/` imports this package.
Main wins on Lattice files.

## What this study is

Chapter 32 of *GENESIS X: The Mathematics of Independent Intelligence*
discusses the Laplace strategy-reliability estimator

    P = (s + 1) / (n + 2).

This harness asks whether that estimator is a better small-sample
probability forecast than the maximum-likelihood estimator, whether a
preregistered miscalibration test can detect a shift of 0.10, and whether
the scoring rules are oriented by their controls. The data are synthetic
Bernoulli trials with known success probabilities. They are not recorded
episodes.

Optional read-only episode replay waits until issue 168 lands. Until then
the harness does not read `episodes/` or `filer`.

## What this study is not

* The Lattice Law stays `HYPOTHESIS_UNDER_TEST`.
* The scalar-multiplier form `C = (O × A × B) × φ` stays `RETRACTED`
  (organization retraction R-003). This harness does not use it.
* The book's 20/20 illustration stays `HYPOTHESIS_UNDER_TEST`. A synthetic
  Bernoulli study does not mark that illustration calibrated.
* General intelligence is not established.
* Consciousness is not established.
* A model scored on data drawn from the same generator is a software check
  of a scoring rule, not evidence about the physical lattice.

## Estimators

| Name | Formula | n = 0 |
|---|---|---|
| Laplace | (s + 1) / (n + 2) | (0 + 1) / (0 + 2) = 0.5 |
| MLE | s / n | undefined (`None`), including 0/0. Counted and excluded. Never filled with 0.0 |
| Jeffreys | (s + 0.5) / (n + 1) | 0.5 |

A forecast of 0.0 is emitted only when the estimator is defined and the
value is actually 0 (MLE with s = 0 and n > 0).

## Design

Two provenance streams are generated and stored separately. They are never
pooled, and no primary endpoint is their average.

* **FROZEN.** For each n in `{0, 1, 2, 3, 5, 8, 10, 200}`, each p in the
  grid below, and 200 replicates: draw s ~ Binomial(n, p), forecast from
  (s, n), then draw a new outcome Y ~ Bernoulli(p) and score that forecast.
  The outcome is not part of the count that produced the forecast.
* **ONLINE.** For each p, 40 sequences of length 30. Before each trial,
  forecast from the successes observed so far, score the new outcome, then
  update the count. This is prequential. The report keeps
  `n_before ≤ 10` separate from the full sequence.

Loop order and seeds are frozen in `manifest.json`:

| Stream | Seed |
|---|---|
| Frozen benchmark | 32032001 |
| Online benchmark | 32032002 |
| Shuffled-label control | 32032003 |
| Bootstrap | 32032004 |

Success probabilities: `p ∈ {0.5, 0.7, 0.81, 0.9, 0.95}`.

Bootstrap: 10,000 resamples of the paired mean, percentile interval
(Hyndman-Fan type 7), 2.5% and 97.5%.

## Metrics

* Brier score, defined rows only.
* Murphy decomposition on 10 equal-mass bins: reliability, resolution,
  uncertainty, within-bin forecast variance, and within-bin covariance of
  the forecast with the outcome. For binary outcomes,

      Brier = reliability − resolution + uncertainty
              + within-bin forecast variance
              − 2 × within-bin covariance(forecast, outcome).

  The covariance term is zero when the forecast is constant inside each bin.

  The first bins absorb the remainder when the sample is not divisible by
  10. If the defined sample is smaller than 10, the bin count equals the
  sample size. If it is empty, every component is null.
* Expected calibration error on the same equal-mass bins.
* Logistic recalibration intercept and slope,
  `logit(P(Y = 1)) = a + b logit(forecast)`, with forecasts clipped to
  `[1e-6, 1 - 1e-6]` inside the regression only. The slope test is
  H0: b = 1. The fit is null when the forecast logit has no variation.
* Count of undefined predictions.
* Bootstrap 95% interval for the H1 paired mean.

## Controls

Negative controls

* Constant forecast 0.5.
* Constant forecast equal to the in-sample outcome base rate.
* Shuffled-label predictor: the oracle forecasts reassigned by a fixed
  permutation, so the marginal forecast distribution is kept and the
  pairing with outcomes is destroyed.

Positive control

* Oracle that forecasts the known trial-level p.

Injected miscalibration

* Forecast `clamp(p + 0.10)` and `clamp(p − 0.10)`, with the shift rounded
  to 10 decimal places before the clamp to `[0, 1]`. An endpoint 0 or 1 is
  a defined forecast. The normal ECE z-test has a zero null variance there,
  so the z statistic is null and the exact endpoint rule is used: reject if
  any outcome disagrees with the endpoint.

## Hypotheses

### H1 — small-sample Brier contrast (FROZEN only)

On frozen histories with `1 ≤ n ≤ 10`, the Laplace estimator and the MLE
do not have the same Brier score. The contrast is the paired mean

    Δ = Brier(Laplace) − Brier(MLE).

Rows with n = 0 are not in the pair, because the MLE is undefined there.
They are counted in `undefined_mle`. ONLINE rows are not in this contrast.

Decision rule. The run records the affirmative reserved empirical label if
and only if the bootstrap 95% interval for Δ excludes 0. Otherwise it
records the negative reserved label. The sign of Δ is reported beside the
label so a reader can see which estimator had the lower score. The label
itself follows the excludes-zero rule.

### H2 — miscalibration detection

The instrument is the two-sided ECE z-test at α = 0.05 for a constant
forecast: H0 says the outcome mean equals the forecast, and the standard
error is the null Bernoulli standard error. Rejection is strict
(p < 0.05).

The primary alternative is the unclamped injected control `p = 0.70`,
forecast `0.80`. Power is the exact binomial power of that same rejection
rule. The minimum N is the smallest positive integer whose power is at
least 0.80. If no such integer exists at or below the cap of 20,000,
including the calibrated case forecast = p where power stays at the type I
error, the minimum N is null. It is not reported as 0.

When the forecast varies, the detection test switches to the reliability
slope test of H0: slope = 1, and still reports ECE. The minimum-N figure
is for the constant-forecast ECE z-test, which is the instrument matched
to a constant injected shift.

Decision rule. The affirmative reserved label is recorded only when that
minimum N exists, power at N is at least 0.80, and power at N − 1 is below
0.80 (or N = 1). Otherwise the negative label is recorded.

### H3 — control orientation (FROZEN, `1 ≤ n ≤ 10`)

On the frozen rows used for H1:

* The oracle Brier score is no higher than Laplace, MLE, Jeffreys,
  constant 0.5, the constant base rate, the shuffled-label predictor, and
  both injected shifts.
* Constant 0.5 does not undercut the base-rate Brier score.
* The shuffled-label predictor does not undercut the base-rate Brier score.

"Undercut" means a strictly lower Brier score. Ties within 1e-12 count as
not undercutting. The affirmative reserved label is recorded only when all
three conditions hold. Otherwise the negative label is recorded.

## Software checks (PASS / FAIL)

These are not empirical labels.

* Jensen floor check. For any forecast f and any Bernoulli p,

      E[(f − Y)^2] = (f − p)^2 + p(1 − p) ≥ p(1 − p).

  The manuscript constant 0.0353 is the oracle floor attached to the book's
  20/20 figures. The check solves p(1 − p) = 0.0353 and verifies the
  inequality on a grid of forecasts, with equality at f = p. The Laplace
  plug-in 21/22 has population score (21/22)·(1/22), which is not 0.0353.
  The check records that mismatch and leaves the 20/20 illustration at
  `HYPOTHESIS_UNDER_TEST`.
* Separation check. The report contains a frozen block and an online block,
  `pooled` is false, and no pooled Brier score is written. PASS requires
  both blocks to be non-empty.

## Book figures

| Quantity | Value | Status |
|---|---|---|
| Successes / trials | 20 / 20 | illustration only |
| Laplace | 21/22 | arithmetic, not a calibration |
| MLE | 1 | arithmetic, not a calibration |
| Jeffreys | 20.5/21 | arithmetic, not a calibration |
| Manuscript oracle floor | 0.0353 | external constant under the Jensen check |
| Illustration status | `HYPOTHESIS_UNDER_TEST` | unchanged by this harness |

## Analysis set that is out of scope

Real episode replay, moral-autonomy weights, bridge weights, lattice
constants, and any claim that a 20/20 record has been calibrated.
