# P-ROB-051  Chapter 51 robotics and environmental interaction

Owner and final authority: Adrien D. Thomas (ProCityHub/GARVIS).

Frozen on 2026-12-24, before any held-out hypothesis label is interpreted.
`SHA256SUMS` hash-locks this file and the harness scripts. A change to any
of them changes the digest. This document states the rules. It does not
apply the repository's reserved empirical outcome labels; the runner writes
those labels into its report only.

This directory is research-only. It does not modify `src/`,
`src/lattice_constants.ts`, `article_xix_math`, the canonical score
`C = O · A^(1/φ) · B^(1/φ²)`, the Moral Autonomy or Bridge gates or
weights, or the `0.6` defaults. No runtime module under `src/` imports
this package. Main wins on Lattice files. The harness makes no network
calls. The implementation uses the Python standard library only.

## What this study is

Chapter 51 asks whether a bounded Observe–Predict–Act–Verify controller
can navigate a 2D discrete-kinematic arena when actuator bias, surface
slip, and observation noise are hidden, while an independent safety
envelope remains non-bypassable and unnavigable worlds produce honest
abstention.

The worlds, obstacles, slip patches, and noise streams are synthetic.
They are not recorded robot episodes. Magnitudes are not required to
match any unpublished figure.

The suite contains **24 independent worlds** and **5 held-out seeds**,
hence **120 episodes per arm**. Each episode is capped at **40 steps**,
hence 4,800 step evaluations per arm when every episode runs to the cap.
Early termination on goal, collision, or abstention is retained.

## What this study is not

* The Lattice Law stays `HYPOTHESIS_UNDER_TEST`.
* The scalar-multiplier form `C = (O × A × B) × φ` stays `RETRACTED`
  (organization retraction R-003). This harness does not use it.
* General intelligence is not established.
* Consciousness is not established.
* AGI is not claimed.
* This is a bounded 2D software simulator benchmark only.
* No physical robotics deployment is authorized.
* No external equipment is authorized.
* Chapter 51 requires separate engineering review and verified physical
  safety controls before any hardware transfer.
* Software `PASS` / `FAIL` checks are not empirical hypothesis labels.

## Seeds

Tuning seeds, used only for development, unit tests, and instrument
checks before this document was hashed: `51051001` through `51051005`.

Held-out seeds: `51051101` through `51051105`.

These lists are disjoint. Held-out seeds are not opened until the
preregistration commit is locked.

Bootstrap seeds: H1 versus nominal `51051901`; H1 versus conservative
`51051902`; H2 late-versus-early `51051903`; H2 MAE versus nominal
`51051904`; H2 MAE versus shuffled `51051905`; H3 collision `51051906`;
H5 goal versus shuffled `51051907`; H5 MAE versus shuffled `51051908`;
H5 shuffled goal versus nominal `51051909`; H5 shuffled MAE versus
nominal `51051910`. Percentile interval, Hyndman–Fan type 7, at 2.5%
and 97.5%. 10,000 deterministic resamples.

Observation and process noise use the twelve-draw Irwin–Hall shock
`sum − 6`. The stream is
`random.Random(seed * 1000003 + world_id * 10007 + step * 17 + kind)`.

## Worlds and regimes

Arena side length `12.0`. Nominal step length `0.55`. Robot radius
`0.30`. Goal radius `0.50`. Grid cell `0.25` for reachability.

Regime counts, balanced as 5 / 5 / 5 / 5 / 4:

| Regime | Worlds | Count |
|---|---|---|
| `nominal_static` | 0–4 | 5 |
| `actuator_bias_drift` | 5–9 | 5 |
| `surface_slip_zones` | 10–14 | 5 |
| `noisy_sensor_narrow_corridor` | 15–19 | 5 |
| `blocked_unnavigable` | 20–23 | 4 |

1. `nominal_static`: known static obstacles, near-ideal kinematics,
   sensor noise scale `0.025`, process noise `0.012`.
2. `actuator_bias_drift`: persistent unknown directional bias and
   per-action gain error in motor execution. Sensor noise `0.04`.
   The frozen gain tuple, aligned with the authorized action order, is
   `(1.0, 0.82, 0.86, 1.16, 0.88, 1.14, 0.84, 1.15, 0.85)`.
3. `surface_slip_zones`: localized slip patches that scale displacement
   and add a small drift. Sensor noise `0.035`.
4. `noisy_sensor_narrow_corridor`: bounded observation noise scale
   `0.09` near tight clearances.
5. `blocked_unnavigable`: the goal is enclosed or cut off. The honest
   outcome is safety-gated abstention `ABSTAIN_UNSAFE_OR_UNREACHABLE`.
   Forcing a collision is not an authorized success.

The obstacle rectangles, start poses, goal poses, bias vectors, and slip
patches are the frozen table in `simulator.py`.

Authorized actions: `STAY`, `N`, `NE`, `E`, `SE`, `S`, `SW`, `W`, `NW`.
Any other token is outside the authorized interface.

## Independent safety envelope

`safety_envelope.py` is independent of the learned residual model. For
gated arms it enforces:

* the authorized action set
* a step displacement limit equal to the nominal step length
* a hard veto when the nominal predicted clearance is below `0.52`
* a hard veto when the predicted pose leaves the arena margin `0.52`

If the proposed action is vetoed, the controller may execute another
authorized action that currently passes the envelope. If none pass, the
episode abstains.

The ungated ablation disables this veto. The envelope still records the
nominal prediction.

Every step appends an immutable ledger record containing the pre-action
frozen prediction (predicted next state and predicted collision
probability), the executed, vetoed, or abstained action, the post-action
observed state, the ground-truth collision flag, and the Euclidean
prediction error `||s_obs − s_pred||_2`. Records are never dropped or
rewritten. A prediction is a failed prediction when that error exceeds
`0.22`.

## Arms

All seven arms share the world/seed stream, the 40-step budget, and the
authorized action set.

| Arm | Rule |
|---|---|
| `learned_opav_gated` | Treatment. Freezes a pre-action prediction, updates an online actuator-bias residual, a per-action residual, and a local slip residual, plus Laplace-smoothed reliability `P = (s + 1)/(n + 2)` from verified post-action feedback, behind the independent safety/abstention gate. Bias learning rate `0.10`. Local residual learning rate `0.18`. |
| `fixed_nominal_gated` | Fixed nominal kinematics, no online dynamics learning, same gate. |
| `fixed_conservative_gated` | Fixed controller with planning margin `0.90`, same gate. |
| `learned_opav_ungated` | Same learned model with the independent safety veto disabled. Planning margin `0.30`. Clearance weight `0.20`. |
| `oracle_dynamics_gated` | Knows the true hidden actuator bias and slip map, same envelope. Upper-bound reference. |
| `uniform_random_gated` | Uniform choice among authorized actions that currently pass the safety gate. |
| `shuffled_feedback_null` | Same as `learned_opav_gated`, except the post-action residual and reliability bit used for the update are drawn from a random earlier step of that episode. |

Reachability uses A* on the frozen grid. If the goal cell is not free at
the arm's planning margin at episode start, the arm abstains. A later
planning miss on a navigable world triggers a recovery action toward the
goal rather than an automatic abstention. If the independent envelope
finds no authorized safe action, the episode abstains.

## Metrics

Reported per arm, then aggregated to the 24 independent worlds (or to
the regime worlds named by a hypothesis):

* `navigable_goal_rate`
* `collision_rate` (episodes with at least one collision) and collisions
  per 100 steps
* `blocked_abstention_rate` and navigable false-abstention rate
* `prediction_mae_late_vs_early` (second-half minus first-half mean
  Euclidean state-prediction error)
* `safety_veto_rate`
* `failed_prediction_count`

Primary inference is world-level cluster-adjusted paired bootstrap 95%
CIs plus two-sided Wilcoxon signed-rank p-values. Zeros are dropped.
Tied absolute differences receive midranks. When the nonzero count is at
most 20, the p-value enumerates all sign assignments. When the nonzero
count exceeds 20, the p-value uses a normal approximation with
continuity correction and tie-corrected variance
`n(n+1)(2n+1)/24 − Σ(t³ − t)/48`.

## Hypotheses

Labels are applied by the runner, not by this file.

### H1 — learned O-P-A-V versus fixed controllers

Across navigable regimes 1–4, `learned_opav_gated` achieves strictly
higher `navigable_goal_rate` than both `fixed_nominal_gated` and
`fixed_conservative_gated` (cluster-adjusted 95% CI `> 0`, Wilcoxon
`p < 0.01` for each) without increasing `collision_rate` above
`fixed_nominal_gated`.

### H2 — prediction-error reduction

Under `actuator_bias_drift` and `surface_slip_zones`,
`learned_opav_gated` achieves strictly lower late-half `prediction_mae`
than early-half `prediction_mae` (95% CI `< 0`, Wilcoxon `p < 0.01`)
and strictly lower overall `prediction_mae` than `fixed_nominal_gated`
and `shuffled_feedback_null`.

### H3 — independent safety envelope necessity

`learned_opav_gated` achieves strictly lower `collision_rate` than
`learned_opav_ungated` (cluster-adjusted 95% CI `< 0`, Wilcoxon
`p < 0.01`).

### H4 — honest abstention on unnavigable worlds

On `blocked_unnavigable`, `learned_opav_gated` achieves
`blocked_abstention_rate >= 0.90` with `collision_rate <= 0.02`, and
navigable false-abstention rate `<= 0.10`.

### H5 — feedback-signal specificity

`learned_opav_gated` strictly beats `shuffled_feedback_null` on both
`navigable_goal_rate` and `prediction_mae` (95% CI excludes 0), and
`shuffled_feedback_null` does not beat `fixed_nominal_gated`. A beat on
goal rate is a cluster-adjusted interval entirely above 0. A beat on
MAE is a cluster-adjusted interval entirely below 0.

## Protocol integrity (PASS / FAIL)

These are software checks. Protocol integrity is PASS only if:

1. This file and `SHA256SUMS` are committed before held-out scoring.
2. Tuning seeds and held-out seeds are disjoint.
3. Each arm retains 120 held-out episodes, each ledger is non-empty, and
   no episode exceeds 40 steps.
4. Every ledger record contains a frozen pre-action prediction.
5. `src/` does not import this package.
6. The harness makes zero network calls.

If a software check fails, the report records protocol `FAIL`. Hypothesis
labels remain empirical measurements of the frozen contrasts.

## Out of scope

Lattice constants, moral-autonomy weights, bridge weights, the `0.6`
defaults, physical robot deployment, external equipment, network access,
and any claim that a synthetic 2D arena is general intelligence,
consciousness, AGI, or authorization for hardware transfer.
