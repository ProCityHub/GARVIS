# P-GW-017  Golden weighting versus alternative controls

Owner and final authority: Adrien D. Thomas (ProCityHub/GARVIS).

Frozen on 2026-12-12, before the synthetic result JSON is interpreted.
`SHA256SUMS` hash-locks this file and the benchmark scripts. A change to
any of them changes the digest. This document states the rules. It does
not apply the repository's reserved empirical outcome labels; the run
writes those labels into the JSON report only.

This directory is research-only. It does not modify `src/lattice_constants.ts`,
`article_xix_math`, the canonical score, the Moral Autonomy or Bridge gates
or weights, the `0.6` defaults, `episodes` / `filer`, or
`research/strategy_reliability`. No runtime module under `src/` imports this
package. Main wins on Lattice files.

## What this study is

Chapter 17 ("Golden vs alternative controls") of *GENESIS X: The
Mathematics of Independent Intelligence* compares the golden exponent pair
with equal weighting and with other controls. The chapter's own conclusion
is that golden weighting is not universally superior. On the four named
regimes, golden has the lower held-out error for actor-dominant and
golden-target, and equal has the lower held-out error for bridge-dominant
and balanced. An expanded run in that chapter reports that an adaptive
estimator beats fixed weightings when the regime switches, and loses to
them under heavy noise.

The manuscript body is not vendored in this repository. The environments
below are the frozen re-implementation of those named regimes. True
exponents are the regime. The observation law is the power product plus
independent Gaussian noise. H3 checks the sign of `golden − equal` in each
of the four regimes. Magnitudes are reported and are not required to match
the book.

The data are synthetic. They are not recorded episodes.

## What this study is not

* The Lattice Law stays `HYPOTHESIS_UNDER_TEST`.
* The scalar-multiplier form `C = (O × A × B) × φ` stays `RETRACTED`
  (organization retraction R-003). This benchmark does not use it.
* The result record is an RR whose status stays `HYPOTHESIS_UNDER_TEST`.
  A label on H1–H4 does not move the Lattice Law and does not edit
  canonical C.
* General intelligence is not established.
* Consciousness is not established.
* A model scored on data drawn from the same generator is a software check
  of a weighting rule, not evidence about a physical lattice.

## Target and undefined C

For positive finite inputs and true exponents `(alpha*, beta*)`,

    signal = O * A**alpha* * B**beta*
    y = signal + epsilon

`epsilon` is Gaussian, mean 0, and independent of the inputs. When the
true pair is the canonical golden pair, `signal` is
`garvis.article_xix_math.lattice_c`. That call is the only golden
computation. This package does not retype the golden formula.

Held-out error is the squared difference between a prediction and `y`.
Every fixed rule is held out by construction: it does not read `y`.
The adaptive rule is prequential: it predicts, the row is scored, and
only then may the row update the fit.

If any of `O`, `A`, or `B` is missing, non-positive, or non-finite, every
prediction on that row is undefined (`None`). The target is also left
undefined. An undefined prediction is a hold. It is counted and it is
omitted from the mean squared error. It is never entered as `0.0`.
A mean over an empty defined set is null, not `0.0`.

The same rule applies inside the adaptive update. A non-positive target
has no log residual. The update is skipped. It is not filled with 0.

## Environments

`N = 800` transitions in each environment. Inputs, before a hold is
applied:

    log O, log A, log B  iid Normal(0, 0.55**2)

via `random.Random.gauss`. The noise draw is next. Index order is the
only loop order.

Every index with `index % 25 == 24` is a hold. The defect cycles through
`0`, `-1`, NaN, +infinity, and missing, and the channel cycles through
observer, actor, and bridge. The Gaussian draws still happen, so the seed
stream does not depend on the hold. The defect then overwrites one
channel and the target is dropped.

| Environment | True exponents | Noise σ | Role |
|---|---|---|---|
| actor-dominant | (0.8, 0.2) | 0.05 | Chapter 17 regime. In the H1/H2 pool |
| bridge-dominant | (0.2, 0.8) | 0.05 | Chapter 17 regime. In the H1/H2 pool |
| balanced | (1/2, 1/2) | 0.05 | Chapter 17 regime. Equal-target control. In the H1/H2 pool |
| golden-target | `(ALPHA, BETA)` from `article_xix_math` | 0.05 | Positive control. Excluded from H1/H2 |
| switching | blocks of 40, alternating actor-dominant and bridge-dominant, actor first | 0.05 | H4 only |
| heavy-noise | (1/2, 1/2) | 0.60 | H4 only |

Seeds:

| Stream | Seed |
|---|---|
| actor-dominant | 17017011 |
| bridge-dominant | 17017012 |
| balanced | 17017013 |
| golden-target | 17017014 |
| switching | 17017015 |
| heavy-noise | 17017016 |
| Bootstrap | 17017017 |
| Random-exponent null | 17017018 |

## Predictors

| Name | Exponents | Arithmetic |
|---|---|---|
| Golden | `(ALPHA, BETA)` | `lattice_c` only |
| Equal | `(1/2, 1/2)` | power product |
| Reversed golden | `(BETA, ALPHA)` | power product. The constants are the imported pair, swapped |
| A-only | `(1, 0)` | power product. A non-positive bridge is still a hold |
| B-only | `(0, 1)` | power product. A non-positive actor is still a hold |
| O-only | `(0, 0)` | power product. A non-positive actor or bridge is still a hold |
| Oracle | the row's true pair | `lattice_c` when the true pair is golden; otherwise the power product |
| Adaptive | online least squares | comparator, not a replacement |
| Random null | `K = 1000` pairs | power product |

The power product, for positive finite inputs, is

    exp(log O + alpha * log A + beta * log B).

A non-finite result is a hold.

The random-exponent null draws `(u, 1-u)` with `u` from the seeded
generator, which is Dirichlet(1, 1) on the simplex, then multiplies by
`scale = 1`. Pairs stay on the same simplex as golden and equal. The
manifest is the seed plus the SHA-256 of the rendered pairs.

The adaptive estimator fits

    log(y) - log(O) = alpha * log(A) + beta * log(B) + error

by recursive normal equations. Forgetting is `0.85`. Ridge is `1` at the
equal point `(1/2, 1/2)`, so the first prediction is the equal control.
Prediction uses the coefficients already stored. The update runs after
the score. This estimator is a comparator. It does not replace golden
weighting and it does not replace canonical C.

The oracle is a lower bound, not a candidate law.

## Metrics

* Held-out mean squared error of the prediction against `y`, defined rows
  only.
* Hold count. Undefined `C` is counted and is not scored as `0.0`.
* Paired bootstrap 95% interval for the mean of
  `(golden error − equal error)` on the H1 pool. 10,000 resamples, seed
  `17017017`, percentile interval (Hyndman-Fan type 7) at 2.5% and 97.5%.
* Golden's null percentile on that same pool: `100 * (number of the K
  pairs with strictly lower pooled MSE) / 1000`.

H1 concatenation order is actor-dominant, then bridge-dominant, then
balanced, each in index order. golden-target, switching, and heavy-noise
are not in the pool.

## Hypotheses

### H1 — no universal superiority

On the pooled held-out rows whose true exponents are not golden, golden
does not beat equal. The contrast is the paired mean

    delta = squared error(golden) − squared error(equal).

Decision rule. The affirmative reserved label is recorded when the
bootstrap 95% interval includes 0, or lies entirely above 0 (equal has
the lower pooled error). The negative reserved label is recorded when the
interval lies entirely below 0 (golden has the lower pooled error). A
missing interval is not an affirmative result.

### H2 — null rank

Golden's pooled MSE rank among the `K = 1000` random pairs is not in the
best 5% on the non-golden evidence environments. "Best 5%" means the null
percentile defined above is less than or equal to 5.

Decision rule. The affirmative reserved label is recorded when the
percentile is strictly greater than 5. When the percentile is at most 5,
the negative reserved label is recorded and the report marks a surprise.
The study status stays `HYPOTHESIS_UNDER_TEST` pending replication either
way. A surprise does not edit canonical C.

### H3 — reproduction of Chapter 17 signs

The sign of `golden MSE − equal MSE` matches the chapter on all four
regimes:

| Environment | Sign of golden − equal |
|---|---|
| actor-dominant | negative (golden lower) |
| bridge-dominant | positive (equal lower) |
| balanced | positive (equal lower) |
| golden-target | negative (golden lower) |

A zero gap is not a match. Magnitudes are reported and are not required
to match the book. The affirmative reserved label requires 4 of 4 signs.
Otherwise the negative label is recorded together with the mismatched
environments.

### H4 — adaptive comparator

On the rows where adaptive, golden, and equal are all defined:

* Under switching, adaptive MSE is strictly below golden and strictly
  below equal.
* Under heavy noise, adaptive MSE is strictly above golden and strictly
  above equal.

The affirmative reserved label requires both regime signs. Otherwise the
negative label is recorded. Adaptive remains a comparator.

## Software checks

These are not empirical labels. The harness is valid only when all three
hold:

* The oracle MSE is no higher than every other predictor in every
  environment, on the rows where both are defined. Ties within `1e-12`
  count as the oracle still best.
* Golden has a strictly lower MSE than equal on golden-target.
* Equal has a strictly lower MSE than golden on balanced, and equal is
  not above the oracle there.

Separately, two evaluations with the frozen seeds must render
byte-identical results JSON. The command checks that before it writes.
If the harness is not valid, H1–H4 are not evaluated. The result record
stays an RR with status `HYPOTHESIS_UNDER_TEST`.

## Analysis set that is out of scope

Real episode replay, moral-autonomy weights, bridge weights, lattice
constants, deployment, and any claim that a synthetic weighting
comparison has established a mind.
