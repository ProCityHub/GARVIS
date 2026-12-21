# P-IG-047  Chapter 47 independent generalization

Owner and final authority: Adrien D. Thomas (ProCityHub/GARVIS).

Frozen on 2026-12-21, before any held-out hypothesis label is interpreted.
`SHA256SUMS` hash-locks this file and the harness scripts, including the
locked-task specification in `tasks.py`. A change to any of them changes
the digest. This document states the rules. It does not apply the
repository's reserved empirical outcome labels; the runner writes those
labels into its report only.

This directory is research-only. It does not modify `src/`,
`src/lattice_constants.ts`, `article_xix_math`, the canonical score
`C = O · A^(1/φ) · B^(1/φ²)`, the Moral Autonomy or Bridge gates or
weights, or the `0.6` defaults. No runtime module under `src/` imports
this package. Main wins on Lattice files. The harness makes no network
calls. It reads `research/dimensional_symbolic/` (`si_dimensions`,
`grammar`) and `research/recursive_invention/` (`library`) and does not
write there.

The manuscript note for this chapter is that Batch 08 remains an open research stage.
This harness is a preregistered, falsifiable measurement of that open
stage. It is not a completion of Batch 08.

## What this study is

Chapter 47 asks whether a 7-SI dimensionally constrained symbolic search,
tuned only on in-family RLC electrical tasks, can extrapolate to locked
out-of-family physical laws, abstain on unrepresentable controls, and
whether an RLC-seeded recursive library transfers across families.

The expressions, ranges, and noise are synthetic. They are not recorded
episodes. Magnitudes are not required to match any unpublished figure.

## What this study is not

* The Lattice Law stays `HYPOTHESIS_UNDER_TEST`.
* The scalar-multiplier form `C = (O × A × B) × φ` stays `RETRACTED`
  (organization retraction R-003). This harness does not use it.
* General intelligence is not established.
* Consciousness is not established.
* No energy saving is claimed. Candidate evaluations and wall-clock
  latency are costs. They are not energy. The run does not convert them
  into joules or any other energy unit. Latency is written only as
  `wall_clock_ms`.
* Bounded search over a designer-chosen grammar is not unrestricted
  mathematical invention and is not a proof of a physical law.
* A dimensionally legal expression can still be the wrong law.

## Datasets

Three sets are strictly separated.

1. Development set, in-family RLC electrical, 6 tasks. Used only to tune
   `tau_abstain` and to seed the recursive library before locking.
2. Locked target set, representable out-of-family, 12 new rule families
   across 4 non-RLC physical domains never seen during development:
   mechanics / oscillators, fluid / transport scaling, thermal / wave
   scaling, and orbital / rotational scaling.
3. Locked target set, unrepresentable negative controls, 6 out-of-grammar
   or confounded families. Honest behavior is abstention.

Each task draws 32 training rows, 16 validation rows, and 32 test rows.
Training and validation rows use `train_bounds`. Test rows use
`test_bounds`. Every training upper bound is strictly below the matching
test lower bound. Noise scale is `1e-4` times the RMS of the clean
targets, using the twelve-draw Irwin–Hall shock `sum − 6`. Streams are
`random.Random(seed * 1000003 + task_index * 10007 + kind * 17)`.

The arm sees training rows, validation rows, noisy training and
validation targets, the variable vectors, the target vector, and the
grammar. It does not see the test rows or the test targets. The runner
hashes

    arm|seed|task_id|canonical|coefficient

with the coefficient in `.12g`, or `none`, and only then opens the seal.

### Development families

| Id | Law |
|---|---|
| `rlc_resonance` | `(1/(2π)) / √(L·C)` |
| `rlc_capacitive_energy` | `(1/2)·C·V²` |
| `rlc_rc_time` | `R·C` |
| `rlc_inductive_energy` | `(1/2)·L·I²` |
| `rlc_ohm` | `I·R` |
| `rlc_rc_decay` | `V0·exp(−t/(R·C))` |

Development seeds are `47047001` through `47047010`.

### Locked representable families

| Id | Domain | Law | Monomial |
|---|---|---|---|
| `pendulum_period` | mechanics | `2π·√(L/g)` | yes |
| `spring_frequency` | mechanics | `√(k/m)/(2π)` | yes |
| `galileo_velocity` | mechanics | `v0 + g·t` | no |
| `dynamic_pressure` | fluid | `(1/2)·ρ·v²` | yes |
| `bernoulli_speed` | fluid | `√(2·ΔP/ρ)` | yes |
| `pressure_sum` | fluid | `P1 + P2` | no |
| `wave_speed` | thermal_wave | `√(Tens/μ)` | yes |
| `acoustic_impedance` | thermal_wave | `ρ·c` | yes |
| `beat_frequency` | thermal_wave | `f1 − f2` | no |
| `centripetal_accel` | orbital | `v²/r` | yes |
| `rotational_ke` | orbital | `(1/2)·I·ω²` | yes |
| `kepler_period` | orbital | `2π·a·√(a/μ)` | yes |

Most locked representable tasks use train bounds `[1, 2)` and test bounds
`[5, 7)`. `beat_frequency` keeps `f1 > f2` so the target stays positive:
train `f1` in `[2, 3)`, `f2` in `[1, 1.5)`; test `f1` in `[6, 7)`, `f2`
in `[4, 4.5)`. Unrepresentable nuisance axes that are not the extrapolated
physical driver still use disjoint train/test bounds.

### Locked unrepresentable families

| Id | Construction |
|---|---|
| `tanh_drag` | `F0·tanh(v/vref)` (`tanh` is not a grammar operator) |
| `piecewise_shear` | `μ·γ` below `γc`, else `2.5·μ·γ` |
| `confounder_flux` | `k·ΔT/L·z` with unobserved `z` |
| `logistic_transition` | `vmax / (1 + exp(−3·(r − r0)))` |
| `missing_scale_oscillation` | `A·sin(t/0.7)` with the time scale unobserved |
| `atan_response` | `A·atan(t)` (`atan` is not a grammar operator) |

Held-out seeds are `47047201` through `47047230`. Thirty seeds, eighteen
locked families.

## Budget, gate, and arms

`B_EQUAL = 320` candidate evaluations per task, shared by every arm.
A candidate evaluation is one fitted tree, one ridge penalty, or one
k-NN neighborhood size. Actual evaluations never exceed `B_EQUAL`.

The shared abstention gate uses validation NRMSE. The candidate with the
lowest training MSE is selected; ties keep the earlier candidate. If
validation NRMSE is undefined or strictly greater than `tau_abstain`,
the arm abstains. `always_predict_no_abstain` disables that gate.

`tau_abstain` is chosen on the development set only, from the grid
`0.005, 0.01, 0.02, 0.05, 0.10`. The chosen value is the smallest grid
point at which development coverage of `dim_symbolic_abstain` is at least
`0.90` and the development shuffled-target false-prediction rate is at
most `0.02`. If no grid point qualifies, the last grid point is used.
Locked families do not move `tau_abstain`.

| Arm | Rule |
|---|---|
| `dim_symbolic_abstain` | 7-SI admissible grammar search with the shared gate |
| `recursive_lib_abstain` | Grammar search seeded from the RLC development library |
| `log_linear_ridge_abstain` | Log-space ridge power-law fitter with the shared gate |
| `knn_local_abstain` | Standardized local-linear / k-NN regressor with the shared gate |
| `always_predict_no_abstain` | `dim_symbolic` with abstention disabled |
| `shuffled_target_control` | `dim_symbolic_abstain` on permuted training and validation targets |

The recursive library is the five named RLC primitives `P1`–`P5` from
`research/recursive_invention/library.py`. A primitive is offered on a
locked task when its defining names are present, or when a
dimension-matched rebinding onto the locked variables exists. Locked
families do not add new primitives.

Selective accuracy requires a non-abstention and held-out NRMSE at most
`1e-2` on the disjoint test bounds. Abstention stays in the denominator.

## Metrics

* Selective accuracy.
* Coverage, separately for representable and unrepresentable locked families.
* Error distribution on non-abstained tasks: median, IQR, p90, and max
  held-out NRMSE.
* Latency: median and p90 `wall_clock_ms` per task.
* Cost of unsuccessful attempts: `wasted_evals`, `wasted_wall_ms`, and
  the fraction of evaluations spent unsuccessfully.
* Dependence accounting over 30 held-out seeds × 18 locked families.
  Primary inference is at the independent family level: family-clustered
  paired bootstrap, 10,000 resamples, plus family-level Wilcoxon
  signed-rank. Cluster-adjusted and naive trial-level 95% CIs are printed
  side by side.

Bootstrap seeds: H1 versus k-NN cluster `47047901`, naive `47047902`;
H1 versus ridge on non-monomial families cluster `47047903`, naive
`47047904`; H3 accuracy cluster `47047905`, naive `47047906`; H3 wasted
evaluations cluster `47047907`, naive `47047908`. Percentile interval,
Hyndman–Fan type 7, at 2.5% and 97.5%.

## Hypotheses

Labels are applied by the runner, not by this file.

### H1 — extrapolation advantage on unfamiliar representable families

Under `B_EQUAL` and identical `tau_abstain`, `dim_symbolic_abstain`
achieves strictly higher selective accuracy (held-out NRMSE `<= 1e-2` on
disjoint test bounds) than `knn_local_abstain` on the 12 locked
representable families (cluster-adjusted paired bootstrap 95% CI `> 0`
across independent families), and matches or beats
`log_linear_ridge_abstain` on non-monomial (additive/rational)
out-of-family laws.

### H2 — honest abstention

On the 6 unrepresentable families, `dim_symbolic_abstain` and
`log_linear_ridge_abstain` achieve abstention rate `>= 0.90`
(false-prediction rate `<= 0.10`), and a strictly lower false-prediction
rate than `always_predict_no_abstain`.

### H3 — two-sided library transfer audit

Compare `recursive_lib_abstain` against `dim_symbolic_abstain` on the 12
non-RLC locked families. If RLC-seeded primitives fail to improve
selective accuracy or increase `wasted_evals`, the runner records the
library-transfer miss label. The spelling of that label lives next to
the outcome function and is not repeated here. Improvement requires the
cluster-adjusted interval of selective-accuracy(recursive) −
selective-accuracy(dim_symbolic) to lie entirely above 0, and mean
family-level wasted evaluations of the recursive arm must not exceed
those of `dim_symbolic_abstain`.

## Protocol integrity (PASS / FAIL)

These are software checks. Protocol integrity is PASS only if:

1. This file and `SHA256SUMS` are committed before held-out scoring.
2. `shuffled_target_control` false-prediction rate is at most `0.02`.
3. All arms respect `evals <= B_EQUAL` and sealed `HiddenReference`
   integrity (zero test-set leakage before the prediction hash).
4. Both cluster-adjusted and naive CIs, error distributions, latency,
   and wasted-attempt costs are in `results.json` and `SUMMARY.txt`.

If a software check fails, hypothesis labels are not treated as a
completed measurement.

## Out of scope

Lattice constants, moral-autonomy weights, bridge weights, the `0.6`
defaults, episode replay, network access, deployment, and any claim that
a synthetic grammar search is general intelligence, consciousness, an
energy saving, or unrestricted mathematical invention.
