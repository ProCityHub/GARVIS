# P-EA-031  Chapter 31 adaptive-escalation ablation

Owner and final authority: Adrien D. Thomas (ProCityHub/GARVIS).

Frozen on 2026-12-16, before the synthetic result JSON is interpreted.
`SHA256SUMS` hash-locks this file and the harness scripts. A change to any
of them changes the digest. This document states the rules. It does not
apply the repository's reserved empirical outcome labels; the run writes
those labels into the JSON report only.

This directory is research-only. It does not modify `src/`,
`src/lattice_constants.ts`, `article_xix_math`, the canonical score
`C = O · A^(1/φ) · B^(1/φ²)`, the Moral Autonomy or Bridge gates or
weights, or the `0.6` defaults. No runtime module under `src/` imports
this package. Main wins on Lattice files. The harness makes no network
calls.

## What this study is

Chapter 31 of *GENESIS X: The Mathematics of Independent Intelligence*
describes a synthetic frequency-recognition task and an escalation policy:
route the analysis, and reassess when the first pass is uncertain. The
chapter asks later tests to separate routing from reassessment, to
calibrate that uncertainty, and to count the actual cost. Chapter 36 adds
that budgets should be compared under one shared evaluation cap.

The manuscript body is not vendored here. The generator and the policies
below are the frozen synthetic re-implementation of that request. Signals
are a fundamental, its harmonics, and noise. Some are deliberately
ambiguous: a missing fundamental, two near-equal tones, or low signal
level. Magnitudes are not required to match any unpublished figure.

The data are synthetic. They are not recorded episodes.

## What this study is not

* The Lattice Law stays `HYPOTHESIS_UNDER_TEST`.
* The scalar-multiplier form `C = (O × A × B) × φ` stays `RETRACTED`
  (organization retraction R-003). This harness does not use it.
* General intelligence is not established.
* Consciousness is not established.
* A recognizer scored on tones drawn from the same generator is a software
  measurement of a routing rule, not evidence about a physical lattice.
* Candidate–peak evaluations, Fourier passes, and wall-clock latency are
  costs. They are not energy. The run does not convert them into an
  energy unit. Latency is written only in `SUMMARY.txt`.

## Signal

`N = 256` samples at `256` Hz, so each Fourier bin is `1` Hz and the
Nyquist bin is `128`. The candidate grid is the integers `24` through
`60` Hz (`37` candidates). Both the fundamental and the second harmonic
of every grid point fall inside that band. A commit is correct when its
frequency is within `2` Hz of the reference. That tolerance is fixed.

The mixture is `index mod 100`, the same on every seed:

| Bucket | Kind | Role |
|---|---|---|
| 0–39 | clear | Determinate. Noise scale 0.05 |
| 40–64 | moderate | Determinate. Noise scale 0.45 |
| 65–76 | missing fundamental | Ambiguous. Second harmonic, plus a third when its bin is at or below Nyquist |
| 77–88 | two candidates | Ambiguous. Two tones separated by 5, 6, 7, or 8 Hz |
| 89–99 | low signal level | Ambiguous. Clear amplitudes with noise scale 1.80 |

Per seed of 200 signals this is 80, 50, 24, 24, and 22. Ten held-out
seeds give 2,000 signals per arm: 1,300 determinate and 700 ambiguous.
The same counts are drawn on the tuning seeds. Ambiguous rows are kept.
They are never given a correctness bit, and a close candidate pair is
never forced to a frequency.

Noise is the Irwin–Hall standardization of twelve `random.Random.random`
draws, `sum - 6`, then multiplied by the kind's scale. It is mean 0 and
variance 1. The generator does not call a libm Gaussian. Sinusoids are a
complex recurrence with a fixed Taylor sine, so the stream does not depend
on platform trigonometry. The stream seed is `seed * 1000003 + index`.
Draw order is the fundamental, the partner offset when the kind has two
tones, one phase per component, then the noise draws when the scale is
positive.

The oracle profile is the clear harmonic recipe with noise scale 0. It
does not draw noise. Its seed is `31031903` and its length is 200.

## Reference seal

The arm function receives the sample tuple and nothing else. The reference
stays in `HiddenReference`. The runner writes the SHA-256 of

    arm|seed|index|abstain

or, for a commit, the frequency printed with one decimal place. Only that
digest opens the seal. Tuning uses the same order. A second arm on the
same waveform receives a new seal.

## Shared commit rule

Let the tentative frequency be the highest score, breaking ties toward the
lower frequency. The margin is `(top - second) / top`, or 0 when the top
score is not positive. The SNR is the top score divided by the lower
median of the candidate scores, capped at `1000000`. The gap is the
absolute distance in hertz between the top two candidates, and is absent
when only one candidate was scored.

The rule abstains when there is no tentative, when the gap is at most
`2` Hz, when the margin is below the tuned margin, or when the SNR is
below the tuned SNR floor. Otherwise it commits to the tentative.
Abstention stores no frequency.

The trigger score, in `[0, 1]`, is the maximum of `clip(1 - margin)`, the
SNR term, and 1 when the gap is at most 2 Hz. The SNR term is 0 at or
above `SNR_REF = 3`, and `clip(1 - snr / 3)` otherwise. The trigger score
is taken from the first pass and is not rewritten by later modes.

## Threshold selection

Tuning seeds are `31031001`, `31031002`, `31031003`, `31031004`,
`31031005`, `31031006`, `31031007`, `31031008`, `31031009`, and
`31031010`. Held-out seeds are `31031101`, `31031102`, `31031103`,
`31031104`, `31031105`, `31031106`, `31031107`, `31031108`, `31031109`,
and `31031110`. They are disjoint. The probe pass that
records margin, SNR, gap, and the tentative frequency uses a dummy
threshold of margin 0 and SNR floor 0. That probe is not the selected
rule. The selected pair is applied only after the tuning table is
finished, and only to held-out and oracle signals.

The grid is margin in `{0.05, 0.10, 0.15, 0.20, 0.30}` and SNR floor in
`{1.25, 2.0, 3.0, 4.0}`. A pair meets the constraint when its ambiguous
abstention rate on the tuning rows is at least `0.50`. Among pairs that
meet it, choose the highest determinate accuracy, then the higher
abstention rate, then the smaller margin, then the smaller SNR floor.
If none meet it, choose the highest abstention rate, then accuracy, then
the smaller margin, then the smaller SNR floor. The whole table is stored.

Determinate accuracy on a tuning row is 1 only when the replayed rule
commits and the tentative frequency is within 2 Hz of the reference.
Abstaining on a determinate row is a miss. Ambiguous rows contribute only
to the abstention rate.

## Policies

Weights are `(1, 1/2)` for the fixed harmonic template and `(0, 1)` for
the octave-only template. One call of the length-256 transform is one
Fourier pass. Scoring one candidate fundamental is one candidate–peak
evaluation, including a rescore.

A peak is a strict local maximum in bins `1 .. 127` whose power is at
least `0.0625` times the maximum power in that interior. The route is
cheap when the policy is adaptive, it is not the always-max control, the
peak count is at most 4, and the maximum power is at least `64` times the
lower median power. The cheap set is `peak / k` for `k = 1, 2, 3, 4`
when that quotient is an integer on the grid.

The adaptive template uses octave-only weights when the strongest peak is
an even bin and its power exceeds twice the power at half that bin.
Otherwise it uses the fixed weights. A0 and A2 always use the fixed
weights.

| Arm | First pass | Reassessment |
|---|---|---|
| A0 | Full grid, one Fourier pass, fixed weights | None |
| A1 | Adaptive route and adaptive weights | None |
| A2 | Same first pass as A0 | Up to 3 modes when the first pass abstains |
| A3 | Adaptive route and adaptive weights | Up to 3 modes when the first pass abstains |
| C1 | Same route as A3 | Same modes, on a random mask |
| C2 | Full grid on a rectangular pass and a Hann pass, fixed weights | All 3 modes, no early stop |

An adaptive signal that is not cheap, and every C2 signal, scores the
full grid on the rectangular spectrum and again on the Hann spectrum
`0.5 - 0.5 cos(2π i / 255)`. The map with the higher top score is kept.
A tie keeps the rectangular map.

Reassessment modes, in order, stop early once the commit rule accepts,
except C2 which always runs all three:

1. Rescore the routed candidates on the rectangular spectrum with the
   other weight pair.
2. Add any missing in-grid half and third of the current top three, scored
   with the fixed weights on the rectangular spectrum.
3. If no Hann pass has been run yet, run one. Replace the scores of the
   current top five with fixed-weight Hann scores.

C1, on each held-out seed, escalates on exactly as many signals as A3
escalated on that seed. The indices are a sample from
`random.Random(31031904 + seed)` without replacement. A selected index
runs the modes even if the first pass would have committed, and the
post-mode decision replaces that commit. An unselected index keeps the
first pass, including an abstention.

## Matched cap (C3)

C3 is not a seventh waveform policy. It is the Chapter 36 budget. The
purse is A0's natural candidate–peak total on the held-out signals. Every
arm, including A0, may spend at most that purse. Trials are considered in
seed order and then index order. A trial is kept when its natural cost
still fits; the cost is then spent. Otherwise the trial is withheld: it
abstains, adds no evaluations and no Fourier passes, and a withheld
determinate row counts as a miss. Later trials are still considered. The
mask reads costs only. It does not read the reference, the trigger, or
whether the natural prediction was correct.

A0's own trials fit the purse exactly, because the purse is their sum and
each cost is nonnegative.

## Metrics

* Determinate accuracy: correct commits divided by all determinate
  signals. Abstention is a miss. The rate is null when the determinate
  count is 0, and it is not reported as 0 in that case.
* Accuracy among determinate commits, reported beside the primary rate
  and not used for a label.
* Abstention rate on ambiguous signals, pooled and by kind.
* Candidate–peak evaluations, Fourier passes, reassessment-mode count,
  and escalation count.
* Wall-clock seconds for one `build_report` invocation, in the summary
  only.
* AUROC, with midranks, and Brier score of the A3 first-pass trigger
  score as a probability of first-pass error.

The first-pass error is defined only on determinate signals whose first
pass named a tentative frequency. It is 1 when that frequency is more
than 2 Hz from the reference.

## Hypotheses

Contrasts are paired by seed and index. The bootstrap is 10,000 resamples
of the mean, percentile interval, Hyndman–Fan type 7, at 2.5% and 97.5%.
H1 draws from `31031901`, H2 from `31031902`, and H3 from `31031903`.
Each contrast constructs its own generator. H2's integer equals the
shuffle seed and H3's equals the oracle seed; those generators are not
shared with the bootstrap. An empty paired sample leaves the mean and
both limits null.

The accuracy contrasts for H1, H2, and H3 use the matched-cap predictions.
Natural paired means are stored beside them and do not choose the label.
H2's cost clause uses the natural evaluation totals. H4 uses the natural
A3 first pass, not the capped rows.

### H1 — reassessment value

Contrast `A3 − A1` determinate accuracy under the matched cap.

The affirmative label is recorded only when the interval lies entirely
above 0. Otherwise, when an interval exists, the negative label is
recorded. When the mean is null, the missing-prerequisite label is
recorded.

### H2 — no free lunch

Contrast `A3 − A0` determinate accuracy under the matched cap, plus the
natural evaluation counts.

The affirmative label is recorded only when the interval does not lie
entirely above 0 (it contains 0, or it lies below 0) and A3's natural
evaluation count is strictly greater than A0's. Otherwise, when an
interval exists, the negative label is recorded. When the mean is null,
the missing-prerequisite label is recorded.

### H3 — the trigger is informative

Contrast `A3 − C1` determinate accuracy under the matched cap. The
natural escalation counts must be equal.

The affirmative label is recorded only when those counts are equal and
the interval lies entirely above 0. When the counts differ, or the mean
is null, the missing-prerequisite label is recorded. When the counts
match and the interval does not lie entirely above 0, the negative label
is recorded.

### H4 — calibration of the trigger

AUROC of the A3 first-pass trigger score for first-pass errors, with the
Brier score reported beside it.

The affirmative label requires a defined AUROC of at least `0.70` and at
least 30 errors and 30 correct first passes. A defined AUROC with both
classes at least that large, but below `0.70`, records the negative
label. Otherwise the missing-prerequisite label is recorded.

## Sanity checks (PASS / FAIL)

These are software checks. They are not empirical labels. If any fails,
`hypotheses_reported` is false and H1–H4 are null. Arm totals are still
written.

* Oracle. A0 on the 200 noise-free signals scores 200 correct. Anything
  short of that, including an abstention, is FAIL.
* Shuffled reference. The held-out determinate references for A0 are
  permuted with seed `31031902`. The resulting accuracy must lie strictly
  between `0.02` and `0.20`.
* Ambiguous rows retained. Every arm has 2,000 rows, the determinate and
  ambiguous counts partition those rows, both counts are positive, and no
  ambiguous row has a correctness bit of true.

## Book figures this harness does not claim

The chapter's prose is not copied here. The 2 Hz tolerance and the cap of
three reassessment modes are the quantitative constraints taken from the
request. No other unpublished constant is invented as a book result.

## Out of scope

Lattice constants, moral-autonomy weights, bridge weights, episode replay,
network access, and any claim that a synthetic tone task is general
intelligence or consciousness.
