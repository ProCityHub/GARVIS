# P-CDT-034  Chapter 34 cross-domain transfer

Owner and final authority: Adrien D. Thomas (ProCityHub/GARVIS).

Frozen on 2026-12-17, before any target-task result is interpreted.
`SHA256SUMS` hash-locks this file and the harness scripts. A change to any
of them changes the digest. This document states the rules. It does not
apply the repository's reserved empirical outcome labels; the runner writes
those labels into its report only.

This directory is research-only. It does not modify `src/`,
`src/lattice_constants.ts`, `article_xix_math`, the canonical score
`C = O · A^(1/φ) · B^(1/φ²)`, the Moral Autonomy or Bridge gates or
weights, or the `0.6` defaults. No runtime module under `src/` imports
this package. Main wins on Lattice files. The harness makes no network
calls.

## What this study is

Chapter 34 of *GENESIS X: The Mathematics of Independent Intelligence*
asks whether reusing verified relationship families makes a later search
more efficient on new domains, and whether that memory makes prediction
worse when the new relationship is not in the memory. The chapter's
reported synthetic pass recovered the same 48 of 48 relationships with
transfer and with exhaustive search, and transfer evaluated 192 candidates
where exhaustive search evaluated 384. On a nonlinear negative control,
every strategy missed: the reported mean relative errors were 45.15% for
the limited search, 51.63% for exhaustive search, and 59.13% for transfer.
The limited search was described as excluding the inverse-square-root
family, and the source calibration was described as already containing the
families that later appeared.

Those figures are the historical motivation. This harness does not tune
toward them and does not claim to have reproduced them. The manuscript
body is not copied here. Magnitudes are not required to match any
unpublished figure. The data are synthetic. They are not recorded episodes.

## What this study is not

* The Lattice Law stays `HYPOTHESIS_UNDER_TEST`.
* The scalar-multiplier form `C = (O × A × B) × φ` stays `RETRACTED`
  (organization retraction R-003). This harness does not use it.
* General intelligence is not established.
* Consciousness is not established.
* Placing powers of phi on a power-exponent menu does not establish that
  Fibonacci numbers, or phi, are superior to any other menu.
* A search scored on curves from the same generator is a software
  measurement of a library rule, not evidence about a physical lattice.
* Candidate evaluations and wall-clock latency are costs. They are not
  energy. The run does not convert them into an energy unit. Latency is
  reported only as seconds, on its own line, separate from recovery and
  from error.

## Families

Memory, searched by transfer:

| Family | Formula | Candidates |
|---|---|---|
| reciprocal | `y = k / x` | 1, scale `k` fit on the training rows |
| inverse_sqrt | `y = k / sqrt(x)` | 1. This is the resonance shape `1 / sqrt(LC)` with the constant absorbed into `k` |
| power | `y = k · x^p` | 6, one per frozen exponent |
| linear | `y = a + b · x` | 1 |
| log | `y = a + b · ln(x)` | 1 |

The power exponents, in search order, are `φ^-2`, `φ^-1`, `1`, `φ`,
`φ^2`, and `3`, with `φ = (1 + sqrt(5)) / 2`. The exponent is a discrete
menu. It is not a fitted continuous power, and it is not a test of the
canonical score.

Exhaustive search adds three families that are not in memory:

| Family | Formula | Candidates |
|---|---|---|
| quadratic | `y = a + b u + c u^2` | 1 |
| cubic | `y = a + b u + c u^2 + d u^3` | 1 |
| harmonic | `y = a + b sin(4π u) + c cos(4π u)` | 1 |

`u = (x - window_lo) / (window_hi - window_lo)` uses the declared window
of the task. That window is part of the visible task. It is not a label.

Negative controls are generated and are in neither library:

* damped sinusoid, `y = s · exp(-1.5 u) · (1 + 0.75 sin(4π u))`
* logistic, `y = s / (1 + exp(-6 (u - 0.5)))`

The limited arm searches `linear`, `reciprocal`, `power`, `log`, in that
order. It excludes `inverse_sqrt`. Its metrics are reported. No hypothesis
uses it, and it is never a superiority baseline.

## Domains, splits, and seeds

Each domain is a positive window, a unit name, and a noise scale. The six
windows are disjoint. Source names and target names are disjoint.

| Role | Name | Unit | Window | Noise scale |
|---|---|---|---|---|
| source | src_rad | rad | [0.05, 0.45] | 0.010 |
| source | src_metre | m | [0.50, 4.50] | 0.020 |
| source | src_second | s | [5, 45] | 0.015 |
| target | tgt_kilogram | kg | [50, 450] | 0.020 |
| target | tgt_volt | V | [500, 4500] | 0.012 |
| target | tgt_hertz | Hz | [5000, 45000] | 0.018 |

Source seeds are `34034001` through `34034010`. Tuning seeds are
`34034101` through `34034110`. Held-out seeds are `34034201` through
`34034210`. The three lists are disjoint. Source tasks use only the source
domains. Tuning and held-out tasks use only the target domains. Tuning
seeds and held-out seeds share the target generative process and do not
share seeds.

Each seed contributes 200 tasks. Ten held-out seeds give 2,000 tasks per
arm. The same count is drawn on the source seeds and on the tuning seeds.

The mixture is `index mod 200`, the same on every seed:

| Slots | Count | Family |
|---|---|---|
| 0–47 | 48 | reciprocal |
| 48–87 | 40 | inverse_sqrt |
| 88–119 | 32 | power |
| 120–143 | 24 | linear |
| 144–159 | 16 | log |
| 160–179 | 20 | damped_sinusoid |
| 180–199 | 20 | logistic |

The domain is `index mod 3` inside the split's domain list. Family and
domain are therefore crossed.

## Rows inside one task

* 32 training rows estimate parameters.
* 16 validation rows select candidates, decide early stop, and supply the
  gate residual. This is the within-task held-out residual the gate reads.
* 24 test rows are the reported held-out set.

Abscissae are log-uniform in the window. Noise is multiplicative. The
noise draw is the Irwin–Hall standardization of twelve uniform draws,
`sum - 6`, then multiplied by the domain scale. Responses are
`y_true · (1 + scale · noise)`. The test responses and the noiseless test
curve are not on the visible task.

The stream seed is `seed * 1000003 + index`. Draw order is: the structural
exponent index when the family is power, then the log-uniform scale or the
log-uniform pair `(alpha, beta)` for linear and log; then 32 training
abscissae, 16 validation abscissae, and 24 test abscissae; then training
noise, validation noise, and test noise. One-parameter families draw a
single scale in `[0.5, 4]`. Power stores `(exponent, scale)`. Linear stores
`(alpha · x_ref, beta)` with `x_ref = sqrt(window_lo · window_hi)`. Log
stores the equivalent `(intercept, slope)` of
`x_ref · (alpha + beta · ln(x / window_lo))`.

## Reference seal

A blind arm receives the visible task and nothing else. The oracle arm is
the only search that also receives the family name. It does not receive
parameters. The runner writes the SHA-256 of

    arm|seed|index|family|params

with each parameter printed to eight decimal places, or `abstain` when the
arm abstains. Only a 64-character digest opens the seal. Source calibration
and the leave-one-out subset filter may read the family name. They do not
pass parameters into a search.

## Search rules

A candidate is one family fit. Power contributes six candidates. Every
other family contributes one. Singular fits are counted and cannot be
accepted.

Parameters are fit on the training rows only. The validation relative error
is the mean of `|y_hat - y| / max(|y|, 1e-8)` on the validation responses.
The acceptance tolerance is `0.08`.

* T searches memory in the source-success order and stops at the first
  candidate whose validation error is at most `0.08`. If none qualify, it
  commits to the smallest validation error. Ties keep the earlier candidate.
* E searches the full library with no early stop and commits to the
  smallest validation error. Ties keep the frozen library order:
  reciprocal, inverse_sqrt, power, linear, log, quadratic, cubic, harmonic.
* S uses one permutation of the source-success order, seed `34034301`, and
  the same early-stop rule as T. The permutation is computed once.
* R draws a fresh permutation of that same order for each task from
  `random.Random(34034302 * 1000003 + seed * 1000003 + index)` and uses the
  same early-stop rule. The matched budget is the shared memory ceiling:
  R may evaluate only memory candidates, the same set T and S may evaluate.
  It is not capped at the number of candidates T happened to spend, and it
  is not given the exhaustive library.
* T+G scans every memory candidate, in source-success order, and reads the
  validation error of the best. When that error is strictly greater than
  the frozen threshold, it discards the memory commit and runs E. The
  candidate count is the memory scan plus E. The stored trigger remains the
  best memory residual. When the error is at most the threshold, the best
  memory commit stands.
* L is the limited order above. It is reported only.
* Oracle fits only the named family and commits to its best validation error.
* Shuffled-target permutes the training responses and the validation
  responses with
  `random.Random(34034303 * 1000003 + seed * 1000003 + index)`, keeps the
  abscissae, and runs T's search. It is scored against the unshuffled
  reference.

## Source rank and gate threshold

Verified source success of a memory family is the number of source tasks
whose true family is that family and whose oracle fit meets the recovery
rule below. Negative-control source tasks add zero to every count. The
order is decreasing count, then the frozen memory order
reciprocal, inverse_sqrt, power, linear, log. The order is fixed before
any tuning or held-out task is scored.

The gate grid is `0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50`. On the
tuning tasks only, the score is the best memory validation residual and the
label is 1 when the true family is not in memory. The chosen threshold
maximizes Youden's J, true positive rate minus false positive rate. A fire
is a score strictly above the threshold. Ties keep the larger threshold.
The chosen value is then fixed. Held-out tasks do not move it.

## Recovery and other metrics

A commit recovers the task when all of the following hold:

* it did not abstain;
* the committed family equals the sealed family;
* when the family is power, the committed exponent equals the sealed
  exponent;
* the mean relative error of the commit against the noiseless test curve
  is at most `0.05`.

That last clause is the parameter tolerance on held-out points. Abstention
is a miss. An empty arm has a null recovery rate, not zero.

Reported beside recovery, and not substituted for it:

* candidates evaluated;
* candidates-to-first-correct, defined only when the arm early-stopped and
  the committed candidate recovered the task, otherwise null and omitted
  from means;
* mean and median of the per-task mean relative error against the noisy
  test responses, nulls omitted and never replaced with zero;
* abstention rate;
* gate AUROC, midranks, and Brier score of `clip(residual / 0.5, 0, 1)`
  as a probability that the memory family is wrong;
* wall-clock seconds for one report build, kept out of the recovery block.

## Hypotheses

Contrasts are paired by seed and index. The bootstrap is 10,000 resamples
of the mean, percentile interval, Hyndman–Fan type 7, at 2.5% and 97.5%.
Each contrast constructs its own generator. H1 uses `34034401`. The two H2
recovery contrasts use `34034402` and `34034403`. The two H2 cost contrasts
use `34034404` and `34034405`. The two H3 error contrasts use `34034406`
and `34034407`. An empty paired sample leaves the mean and both limits null.

The runner records an affirmative label, a negative label, or the
missing-prerequisite label `NO_RESONANT_ESTIMATE`. The affirmative label
is `VERIFIED`. The spellings of the other two runner labels live next to
the outcome functions and are not repeated here.

### H1 — efficiency

Contrast recovery of T minus recovery of E.

The affirmative label requires the interval to lie entirely inside
±2 percentage points, and T's candidate total to be at most 60% of E's
candidate total. Otherwise, when the interval exists and E evaluated at
least one candidate, the negative label is recorded. When the mean is
null, the missing-prerequisite label is recorded.

### H2 — memory content

Recovery of T minus S, and of T minus R, must both lie entirely inside
±2 percentage points. The cost contrasts are candidates-to-first-correct
of S minus T, and of R minus T, on tasks where T, S, and R all have that
count defined.

When either recovery interval is missing or is not inside the band, the
missing-prerequisite label is recorded. When both recovery intervals are
inside the band and both cost intervals lie entirely above 0, the
affirmative label is recorded. Otherwise the negative label is recorded:
the gain is compatible with ordering luck.

### H3 — negative control

On tasks whose true family is not in memory:

* the interval for held-out relative error of T minus E lies entirely
  above 0;
* the interval for held-out relative error of T+G minus E has its upper
  end at most 2 percentage points;
* the AUROC of the best-memory validation residual, as a score for
  "the memory family is wrong", is at least `0.80`.

The affirmative label requires all three, with both error intervals
defined and with at least 30 tasks in each gate class. If those
prerequisites fail, the missing-prerequisite label is recorded. If they
hold and any clause fails, the negative label is recorded. The Brier
score is reported beside the AUROC and does not choose the label.

### H4 — no invention

For each memory family, that family is removed from the transfer order and
T+G is scored on the held-out tasks whose true family is the removed one.
The exhaustive library still contains the removed family. A recovery is
attributable to transfer only when the commit came from the transfer stage.
That count is reported explicitly. Transfer is not read as discovery.

The affirmative label requires a positive task count for every removed
family and a transfer-attributable recovery count of exactly 0. A positive
transfer-attributable count records the negative label. A zero count for
any removed family records the missing-prerequisite label. Fallback
recoveries are reported and do not choose the label.

## Sanity checks (PASS / FAIL)

These are software checks. They are not empirical labels. If any fails,
`hypotheses_reported` is false and H1–H4 are null. Arm totals are still
written.

* Oracle recovery on the 2,000 held-out tasks is at least `0.99`.
* Shuffled-target recovery on those tasks is strictly below `0.08`.
  Under a destroyed response the joint family-and-parameter hit rate is
  about zero; zero passes, and a rate at the real recovery level fails.
* Every arm has 2,000 rows.

## Out of scope

Lattice constants, moral-autonomy weights, bridge weights, the `0.6`
defaults, episode replay, network access, deployment, and any claim that
a synthetic curve task is general intelligence, consciousness, an energy
saving, or evidence for Fibonacci superiority.
