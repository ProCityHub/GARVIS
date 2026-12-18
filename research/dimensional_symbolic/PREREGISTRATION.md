# P-DS-037  Chapter 37 + Chapter 35 dimensional symbolic engine

Owner and final authority: Adrien D. Thomas (ProCityHub/GARVIS).

Frozen on 2026-12-18, before any held-out hypothesis label is interpreted.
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

Chapter 35 treats electrical resonance `1/√(LC)` as a hard symbolic case,
and it asks whether `exp` and `log` arguments are forced to be
dimensionless. Chapter 37 states that dimensional admissibility is
necessary for a candidate law and is not sufficient for physical truth.

The question frozen here is whether enforcing that 7-element rule during
generation improves exact recovery of known physical skeletons, at a
matched candidate-evaluation cap, without treating a legal dimension
vector as a proof.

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
  seconds, on its own summary line.
* Placing no Fibonacci weights on this grammar does not, and is not used
  to, claim that Fibonacci numbers are superior to any other menu.
* Bounded search over a designer-chosen grammar is not unrestricted
  mathematical invention and is not a proof of a physical law.
* A dimensionally legal expression can still be the wrong law. Task 6
  exists to show that.

## Dimensional engine

Vectors are ordered `[L, M, T, I, Θ, N, J]`. The code stores those
components as `L`, `M`, `T`, `current`, `Theta`, `N`, and `J`. Exponents
are `fractions.Fraction`.

* Multiplication adds exponents.
* Division subtracts exponents.
* A rational power multiplies every exponent.
* Addition and subtraction are legal only when the two vectors are
  identical. Otherwise the tree is inadmissible.
* `exp`, `log`, `sin`, and `cos` are legal only when the argument is the
  zero vector. The result of a legal call is the zero vector.
* A dimensionless factor, including `1/2`, does not change a vector.

The identities that must be exact, as software checks, are:

| Quantity | Vector |
|---|---|
| Inductance `L` | `L²·M·T⁻²·I⁻²` |
| Capacitance `C` | `L⁻²·M⁻¹·T⁴·I²` |
| `LC` | `T²` |
| `1/√(LC)` | `T⁻¹` |
| `CV²` and `LI²`, hence also with the factor `1/2` | `L²·M·T⁻²` |
| `RC` | `T` |

Voltage is `L²·M·T⁻³·I⁻¹`. Resistance is `L²·M·T⁻³·I⁻²`. Time is `T`.
Current is `I`. Length is `L`. If any identity fails, the run is invalid.

A tree is task-admissible when every node is legal under those rules and
the root vector equals the task target. Arm D applies that test before a
tree is fitted. Arm U does not.

## Grammar

The grammar is finite. Operators, in generation order:

* Unary: `neg`, `exp`, `log`, `sin`, `cos`, `sqrt`, `inv`, `square`.
* Binary: `add`, `sub`, `div`, `mul`.
* Constants, dimensionless: `1`, `2`, `1/2`, `pi`.

`tanh` is not an operator. Negative control A uses it on purpose.

Generation order, shared by every arm:

1. Every tree of at most 4 nodes on the task variables and the constants,
   smaller sizes first.
2. Shape `unop(unop(binop(var, var)))`, variables only. This shape
   contains `1/√(L·C)`.
3. Shape `binop(var, unop(binop(var, var)))`, variables only. This shape
   contains `A·sin(ω·t)`.
4. Shape `v0 ⊗ f(−v1 ⊘ (v2 ⊗ v3))` with `⊗` in `{mul, div}`, `f` in
   `{exp, log, sin, cos}`, and the inner product in `{mul, div}`. This
   shape contains `V0·exp(−t/(R·C))`.

The capacitive-energy skeleton `C·V²` is a 4-node tree, so it is in step 1.

Canonical identity is a scale-free multiplicative normal form.
`inv(sqrt(x))` and `sqrt(inv(x))` agree. Division becomes a negative
power. Powers distribute over products. A top-level rational factor,
including a sign, is removed because the fitted scale absorbs it. A sign
inside `exp`, `log`, `sin`, or `cos` stays in the skeleton. Exact recovery
compares these strings.

## Tasks

Each task draws 32 training rows and 32 test rows. Bounds are disjoint:
every training upper bound is strictly below the matching test lower bound.
Physical tasks and negative control A add noise of scale `1e-4` times the
RMS of the clean targets. The shock is an Irwin–Hall standardization of
twelve `random.Random.random` draws, `sum − 6`. Negative control B is
noiseless. Streams are `random.Random(seed * 1000003 + task_index * 10007 + kind * 17)`
with kind 1 for training inputs, 2 for test inputs, 3 for training noise,
and 4 for test noise. Inputs are drawn row by row, variables in the order
below. Noise, when the scale is positive, is one shock per row after the
clean targets exist.

The arm sees training inputs, noisy training targets, the variable
vectors, the target vector, and the grammar. It does not see the reference
skeleton or the test rows. The runner hashes

    arm|seed|task_id|canonical|coefficient

with the coefficient in `.12g`, or `none`, and only then opens the seal.

A candidate evaluation fits `y ≈ k · s(x)` by least squares. A tree that
is numerically undefined on any training row still counts as one
evaluation and cannot win. The selected tree is the lowest training MSE.
Ties keep the earlier tree.

Exact recovery requires the selected canonical string to equal the
reference and the relative coefficient error to be at most `1e-3`.
Abstaining is not available: every trial stores one prediction, using the
token `<no-finite-prediction>` when nothing finite was fit.

| # | Id | Law | Target | Reference skeleton, before scaling |
|---|---|---|---|---|
| 1 | `resonance` | `f = (1/(2π)) · (L·C)^(−1/2)` | `T⁻¹` | `1/√(L·C)`, scale `1/(2π)` |
| 2 | `capacitive_energy` | `E = (1/2) · C · V²` | `L²·M·T⁻²` | `C·V²`, scale `1/2` |
| 3 | `rc_decay` | `V = V0 · exp(−t/(R·C))` | voltage | `V0·exp(−t/(R·C))`, scale `1` |
| 4 | `harmonic` | `x = A · sin(ω·t)` | `L` | `A·sin(ω·t)`, scale `1` |
| 5 | `negative_tanh` | `V = V0 · tanh(t/(R·C))` | voltage | outside the grammar |
| 6 | `underdetermined` | train `y = 2x`, test `y` independent; observed target is `y` | `L` | not a unique law |

Variables and bounds:

| Task | Variables and vectors | Train bounds | Test bounds |
|---|---|---|---|
| 1 | `L` inductance, `C` capacitance, `R` resistance, `t` time | `[1, 2)` | `[5, 7)` |
| 2 | `C` capacitance, `V` voltage, `R` resistance, `t` time | `[1, 2)` | `[5, 7)` |
| 3 | `V0` voltage, `t` time, `R` resistance, `C` capacitance | `[1, 2)` | `[4, 6)` |
| 4 | `A` length, `ω` per time, `t` time, `R` resistance | `A,ω,R` in `[1, 2)`, `t` in `[0.5, 1)` | `A,R` in `[5, 7)`, `ω` in `[3, 4)`, `t` in `[2, 3)` |
| 5 | same variables as task 3 | `[1, 2)` | `[4, 6)` |
| 6 | `x` length, `y` length, `u` time | `x,u` in `[1, 2)`, `y = 2x` so `[2, 4)` | `x,y,u` in `[8, 10)`, `y` drawn independently |

On task 6 the training draw does not sample `y`. It sets `y = 2x` after
`x` and `u` are drawn. The test draw samples `x`, `y`, and `u`
independently. `2x` on the test range is `[16, 20)`, disjoint from test
`y`.

## Cap and arms

For each task let `G` be the generated list and `A` the task-admissible
subset under the true vectors. The cap is `|A|`. Every search arm may
fit at most that many trees. The cap is a property of the grammar and the
vectors. It is not chosen from held-out error.

| Arm | Rule |
|---|---|
| D | Fit task-admissible trees in generation order, and skip the rest before fitting. |
| U | Fit the first `\|A\|` trees in generation order, whether or not they are admissible. |
| R | Keep a simple random subset of size `\|A\|`, seed `37037500 + seed * 1000 + task_index`, and fit the kept trees in generation order. The drop count equals the number D skips. |
| S | Same rule as D after a derangement of the input vectors, seed `37037600 + seed * 1000 + task_index`. The cap stays the true `\|A\|`. A derangement has no fixed point; if 64 shuffles fail, the names rotate by one. |
| Oracle | Fit only the reference skeleton, one evaluation. Tasks 1–4 only. |
| Shuffled | Arm D on a non-identity permutation of the training targets, seed `37037800 + seed * 1000 + task_index`. Tasks 1–4 only. The permutation is redrawn up to 8 times and otherwise rotated. |

The instrument, a software check, requires that for tasks 1–4 the reference
skeleton occurs in `G`, is task-admissible, and its first index is at
least the cap. That is what keeps U from being handed the reference by the
prefix while D still evaluates it. If the instrument fails, the run is
invalid.

## Seeds

Tuning seeds are `37037001` through `37037010`. Held-out seeds are
`37037201` through `37037230`. Thirty held-out seeds, six tasks. The two
lists are disjoint. Tuning seeds are not used to choose the cap, the
tolerance, or a hypothesis label.

On each tuning seed and each of tasks 1–4, arm D must select the reference
exactly, and any fitted tree whose training predictions differ from that
selection (rounded to 8 decimals) must have training MSE higher by more
than `1e-6`. A failure here is a software failure of the instrument. It
does not receive an empirical label.

## Metrics

* Exact-recovery rate. The denominator is every trial in the contrast.
  A miss stays in the denominator.
* Held-out test NRMSE: RMS of `prediction − y_test`, divided by the RMS
  of `y_test`. Undefined NRMSE stays null and is omitted from a paired
  difference. It is not filled with zero.
* Evaluations to first exact match, 1-based in the arm's evaluation
  sequence. Null when the arm never produced an exact match.
* Fraction of generated trees skipped by the arm's rule.
* Failed-prediction retention: stored predictions divided by trials.
* Wall-clock seconds for one `build_report` call, in the summary only.

Held-out contrasts for H1 and H2 use tasks 1–4. Bootstrap is 10,000
resamples of the paired mean, percentile interval, Hyndman–Fan type 7, at
2.5% and 97.5%. Seeds: H1 recovery `37037901`, H1 NRMSE `37037902`, H2
recovery versus R `37037903`, H2 recovery versus S `37037904`, H2
evaluations versus R `37037905`, H2 evaluations versus S `37037906`.
An empty paired sample leaves the mean and both limits null.

## Hypotheses

Labels are applied by the runner, not by this file. The affirmative label
is recorded only in the cases below. Any other defined failure records the
negative label. A null prerequisite records the missing-prerequisite label.

### H1 — matched-cap recovery and error

On tasks 1–4, the bootstrap interval of recovery(D) − recovery(U) lies
entirely above 0, and the interval of NRMSE(D) − NRMSE(U) lies entirely
below 0. In addition, D's exact-recovery rate on task 1 is strictly above
U's, and D's rate on task 3 is strictly above U's.

### H2 — structure, not mere shrinkage or an arbitrary typing

On tasks 1–4, the intervals of recovery(D) − recovery(R) and
recovery(D) − recovery(S) lie entirely above 0. The intervals of
evaluations-to-first-correct(D) − the same quantity for R, and for S,
lie entirely below 0. Those evaluation differences include a trial only
when both arms recovered it. If either evaluation sample is empty, the
missing-prerequisite label is recorded.

### H3 — out-of-grammar control

On task 5, both D and U have exact-recovery rate 0 and retention 1.
Every failed prediction is stored. None is dropped, and none is relabeled
as a recovery.

### H4 — necessary is not sufficient

On every held-out seed of task 6, arm D's evaluated set contains at least
two distinct canonical strings whose training MSE values differ by less
than `1e-6`, and the held-out NRMSE values of those tied strings differ
by more than `0.10`. The affirmative label requires this on every one of
the 30 seeds. Fewer than 30 seeds records the missing-prerequisite label.

## Sanity checks (PASS / FAIL)

These are software checks. They are not empirical labels. If any fails,
`hypotheses_reported` is false and H1–H4 outcomes are null. Arm totals
are still written.

* 7-element identities, all exact.
* Instrument: disjoint bounds, no `tanh` operator in the grammar, tasks
  1–4 reference outside the unconstrained prefix and inside the admissible
  set, and the tuning uniqueness rule above.
* Oracle on tasks 1–4: exact-recovery rate at least `1.0`.
* Shuffled target on tasks 1–4: exact-recovery rate at most `0.02`.
  The skeleton-only rate on that arm is reported beside the check and does
  not decide it. Exact recovery includes the coefficient.
* Row counts: 30 seeds times 6 tasks for D, and 30 seeds times 4 tasks for
  the oracle and the shuffled arm.

## Book figures this harness does not claim

The chapter prose is not copied here. The operator rules, the six laws,
and the matched cap are the constraints taken from the request. No
unpublished constant is invented as a book result.

## Out of scope

Lattice constants, moral-autonomy weights, bridge weights, episode replay,
network access, deployment, and any claim that a synthetic grammar search
is general intelligence, consciousness, an energy saving, or a discovery
of a new physical law.
