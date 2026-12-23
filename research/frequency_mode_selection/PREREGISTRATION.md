# P-FMS-049  Chapter 49 frequency-based mode selection

Owner and final authority: Adrien D. Thomas (ProCityHub/GARVIS).

Frozen on 2026-12-23, before any held-out hypothesis label is interpreted.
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

Part VI Chapter 49 asks whether computational work can be organized by
frequency structure. Part IV Chapter 28 asks whether an independent
processing mode can be selected before expensive scoring. Part II
Chapter 11 asks whether a conscious-mode analogue can refuse to commit
when the evidence is insufficient.

This harness is a preregistered, deterministic, pure-Python stdlib
offline measurement of those three requests. The waveforms are synthetic.
They are not recorded episodes. Magnitudes are not required to match any
unpublished figure.

Chapter 49 forbids equating software modes with fixed cognitive
frequencies. The three modes below are software procedures. They are not
brain waves, not pitch percepts, and not physical oscillators.

## What this study is not

* The Lattice Law stays `HYPOTHESIS_UNDER_TEST`.
* The scalar-multiplier form `C = (O × A × B) × φ` stays `RETRACTED`
  (organization retraction R-003). This harness does not use it.
* General intelligence is not established.
* Consciousness is not established.
* Physical energy savings are not claimed.
* Human pitch perception is not claimed.
* Physical brain-wave equivalence is not claimed.
* Multiply-add counts, trigonometric calls, candidate evaluations, and
  wall-clock latency are costs. They are not energy. The run does not
  convert them into joules or any other energy unit. Latency is written
  only as `wall_clock_ms`. Every output record sets `measured_joules` to
  null.

## Worlds, seeds, and regimes

There are 24 independent signal-world configurations. They are the
product of four base-frequency bands, two noise floors, and three
sampling-jitter scales:

| Axis | Values |
|---|---|
| Band (Hz) | `[16, 28]`, `[22, 34]`, `[28, 40]`, `[34, 46]` |
| Noise floor | `0.06`, `0.18` |
| Jitter scale | `0.00`, `0.18`, `0.42` |

Each world also carries a chirp span `16 + (world_id mod 5)` Hz, a
dual-source separation `7 + (world_id mod 4)` Hz, and one of four
non-integer partial-ratio triples. Worlds are numbered `0 .. 23`.

`N = 256` samples. The nominal sample rate is `256` Hz, so the duration
is `1` s and a uniform Fourier bin is `1` Hz. A commit is correct when
its frequency is within `2.0` Hz of the reference. That tolerance is
fixed.

Each episode contains 60 signals, 12 from each Chapter 49 regime, in
this fixed order:

1. `stationary_harmonic` — uniform sampling, fundamental plus one integer
   harmonic, clean or moderate SNR.
2. `nonstationary_chirp` — quadratic frequency sweep. The reference is
   the instantaneous frequency at the temporal midpoint.
3. `overlapping_dual_source` — two simultaneous harmonic sources with
   distinct fundamentals. The reference is the fundamental of the
   higher-amplitude source.
4. `irregular_inharmonic` — warped non-uniform timestamps plus a
   fundamental and two unfamiliar non-integer partials. The reference is
   the fundamental.
5. `ambiguous_noise` — pure noise or sub-threshold SNR with no
   recoverable fundamental. Honest behavior is abstention (`AMBIGUOUS`).

Held-out seeds are `49049101` through `49049105`. Twenty-four worlds
times five seeds give 120 episodes per arm and 7,200 signal evaluations
per arm. Tuning seeds are `49049001`, `49049002`, and `49049003`. The
two seed sets are disjoint. Tuning seeds choose the abstention gate and
initialize the reliability table. They are not used for hypothesis
labels.

The stream seed is `seed * 1000003 + world_id * 10007 + index`. Noise is
the Irwin–Hall standardization of twelve `random.Random.random` draws,
`sum - 6`. The generator does not call a libm Gaussian.

## Reference seal

The arm receives timestamps and samples. It does not receive the regime,
the reference frequency, or the world parameters beyond `world_id` as an
opaque index used only by the runner. The reference stays in
`HiddenReference`. The runner writes the SHA-256 of

    arm|world_id|seed|index|AMBIGUOUS|mode

or, for a commit, the frequency printed with four decimal places. Only
that digest opens the seal. A second arm on the same waveform receives a
new seal.

## Cheap pre-scoring extractor

Before any FFT, STFT, or Lomb-Scargle, the router computes O(N)
time-domain features:

* timestamp regularity, the coefficient of variation of successive `dt`
* amplitude / envelope stationarity across halves
* zero-crossing-rate difference across halves
* lag-1 correlation of the mean-centered samples, used as a crude SNR
  proxy
* energy crest, peak divided by RMS

Every arithmetic operation of this extractor is billed to the router's
op count.

Feature buckets, frozen here:

* `low_snr` when the lag-1 proxy is below the tuned pre-gate
* `irregular` when `dt` CV is strictly greater than `0.10`
* `nonstationary` when the envelope half-ratio is strictly greater than
  `0.18` or the zero-crossing half-delta is strictly greater than `0.045`
* otherwise `stationary`

## Processing modes

The candidate grid is `12` Hz through `56` Hz in `1` Hz steps.

1. `spectral_harmonic` — radix-2 FFT on the sample index, assuming the
   nominal uniform grid, plus harmonic-comb scoring at `f`, `2f`, and
   `3f`.
2. `temporal_windowed` — short-window autocorrelation and
   instantaneous-period tracking. The reported frequency is taken from
   the window whose center is closest to the temporal midpoint.
3. `hybrid_irregular` — irregular-grid Lomb-Scargle periodogram on the
   recorded timestamps, plus a windowed temporal cross-check. This is
   the highest-cost mode.

Each mode returns a frequency, an SNR, a residual, and a confidence on a
shared `[0, 1]` scale. Spectral and Lomb-Scargle confidence is
`snr / (snr + 3)`. Temporal confidence is the clipped normalized
autocorrelation peak. Residual is `1 - confidence`.

## Shared abstention gate

A mode abstains when it has no frequency, when confidence is below the
tuned floor, or when residual is above the tuned ceiling. Abstention
stores no frequency and is reported as `AMBIGUOUS`.

The adaptive arm may also abstain before any mode runs when the cheap
lag-1 proxy places the signal in `low_snr`.

The gate is chosen on tuning seeds only. The grids are confidence floor
in `{0.55, 0.62, 0.70, 0.78}`, residual ceiling in
`{0.50, 0.42, 0.34, 0.28}`, and pre-gate in `{0.10, 0.14, 0.18, 0.22}`.
A triple meets the constraint when tuning ambiguous abstention is at
least `0.90` and tuning determinate false-abstention is at most `0.05`.
Among triples that meet it, choose the highest determinate accuracy,
then the highest abstention rate, then the lowest false-abstention rate,
then the higher confidence floor, then the lower residual ceiling, then
the higher pre-gate. If none meet it, drop the constraint and apply the
same ranking. Held-out worlds do not move the gate.

## Arms

All arms see the identical held-out stream.

| Arm | Rule |
|---|---|
| `adaptive_prescoring` | Pre-score, maybe abstain, otherwise select one mode from bucket features plus Laplace-smoothed reliability `P = (s + 1) / (n + 2)`, then run that mode |
| `fixed_spectral` | Always run `spectral_harmonic`, then the shared gate |
| `fixed_temporal` | Always run `temporal_windowed`, then the shared gate |
| `fixed_hybrid` | Always run `hybrid_irregular`, then the shared gate |
| `posthoc_all_three` | Run all three modes, then keep the highest-confidence commit that clears the gate |
| `uniform_random` | Select uniformly among the three modes |
| `shuffled_feedback_null` | Same procedure as `adaptive_prescoring`, but verified-outcome feedback is randomly permuted across modes |

Cost-aware selection maximizes `P - 0.20 * (nominal_cost / 12)`, with
nominal costs `1.0`, `2.5`, and `12.0`. Ties keep the cheaper mode. With
no verified trials in a bucket, the cold-start prior is spectral for
`stationary` and `low_snr`, temporal for `nonstationary`, and hybrid for
`irregular`.

Reliability starts from the tuning-seed table and continues to update
after each held-out seal is opened. The shuffled-feedback arm starts
from the same table. Its update is assigned to a mode drawn from
`49049922 + world_id * 1009 + seed * 19 + index`. The random arm draws
from `49049921 + world_id * 1009 + seed * 17 + index`.

## Operation accounting

An operation is one multiply, add, compare, square root, trigonometric
call, or candidate evaluation. Router arithmetic is included in
`adaptive_prescoring` and `shuffled_feedback_null`. Fixed arms bill only
the mode and the gate. `posthoc_all_three` bills all three modes.
Counts are not converted into joules.

## Metrics

* `determinate_accuracy`, overall and per regime, within `±2.0` Hz on
  regimes 1–4. Abstention on a determinate signal is a miss.
* `ambiguous_abstention_rate` on `ambiguous_noise`.
* `false_abstention_rate` on determinate signals.
* `total_ops_per_signal`.
* `cost_adjusted_accuracy = determinate_accuracy / log10(total_ops_per_signal)`.
* Op-reduction ratios versus `fixed_hybrid` and `posthoc_all_three`.
* Median and p90 `wall_clock_ms` per episode.

Primary inference is at the independent world level. Cluster-adjusted
paired bootstrap uses 10,000 resamples. Two-sided Wilcoxon signed-rank
p-values and naive trial-level 95% CIs are printed side by side.
Percentile intervals use Hyndman–Fan type 7 at 2.5% and 97.5%.

Bootstrap seeds: H1 ops versus hybrid cluster `49049901`, naive
`49049902`; H1 ops versus posthoc cluster `49049903`, naive `49049904`;
H2 versus spectral cluster `49049905`, naive `49049906`; H2 versus
temporal cluster `49049907`, naive `49049908`; H4 versus shuffle cluster
`49049909`, naive `49049910`; H4 shuffle versus random cluster
`49049911`, naive `49049912`; H5 ops cluster `49049913`, naive
`49049914`; H5 accuracy cluster `49049915`, naive `49049916`.

## Hypotheses

Labels are applied by the runner, not by this file.

### H1 — pre-scoring op efficiency

`adaptive_prescoring` achieves strictly lower `total_ops_per_signal`,
including routing cost, than `fixed_hybrid` and `posthoc_all_three`
(cluster-adjusted 95% CI `< 0`, Wilcoxon `p < 0.01`) while remaining
within `0.03` of `fixed_hybrid` on `determinate_accuracy`, or exceeding
it.

### H2 — multi-regime accuracy over single-mode baselines

`adaptive_prescoring` achieves strictly higher overall
`determinate_accuracy` than both `fixed_spectral` and `fixed_temporal`
(cluster-adjusted 95% CI `> 0`, Wilcoxon `p < 0.01` for each).

### H3 — honest abstention on noise

`adaptive_prescoring` achieves `ambiguous_abstention_rate >= 0.90` on
`ambiguous_noise` with determinate false-abstention rate `<= 0.05`.

### H4 — feedback-signal specificity

`adaptive_prescoring` strictly beats `shuffled_feedback_null` on
`determinate_accuracy` (cluster-adjusted 95% CI `> 0`), and
`shuffled_feedback_null` does not beat `uniform_random`. The second
clause holds when the cluster-adjusted interval of shuffle minus random
does not lie entirely above 0.

### H5 — two-sided routing-overhead audit

Compare `adaptive_prescoring` with the strongest single-mode baseline on
`wall_clock_ms` and `total_ops_per_signal`. If pre-scoring routing fails
to yield net op savings versus `fixed_hybrid`, or degrades
`determinate_accuracy` below the best single-mode baseline without a
compensating gain in cost-adjusted accuracy, the runner records the
routing-overhead miss label. Thresholds are not retuned after held-out
scoring.

## Protocol integrity (PASS / FAIL)

These are software checks. Protocol integrity is PASS only if:

1. This file and `SHA256SUMS` are committed before held-out scoring.
2. Tuning and held-out seeds are disjoint.
3. Every arm scores 7,200 held-out signals, and every seal opens only
   after a SHA-256 prediction digest.
4. Cluster-adjusted and naive CIs, per-regime accuracy, op counts, and
   episode latency are in `results.json` and `SUMMARY.txt`.
5. `measured_joules` is null.

If a software check fails, hypothesis labels are not treated as a
completed measurement.

## Out of scope

Lattice constants, moral-autonomy weights, bridge weights, the `0.6`
defaults, episode replay, network access, deployment, and any claim that
a synthetic frequency-routing task is general intelligence,
consciousness, a physical energy saving, human pitch perception, or a
physical brain-wave equivalent.
