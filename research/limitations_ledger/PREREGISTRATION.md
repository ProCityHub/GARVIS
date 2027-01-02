# P-LIM-052  Chapter 52 limitations claims ledger

Owner and final authority: Adrien D. Thomas (ProCityHub/GARVIS).

Frozen on 2026-12-30, before any real-study ledger row is interpreted.
`SHA256SUMS` hash-locks this file and the ledger scripts. A change to any
of them changes the digest. This document states the rules. It does not
apply the repository's reserved empirical outcome labels; the runner
writes those labels into `results.json` and `SUMMARY.txt` only.

This directory is research-only. It does not modify `src/`,
`src/lattice_constants.ts`, `article_xix_math`, the canonical score
`C = O · A^(1/φ) · B^(1/φ²)`, the Moral Autonomy or Bridge gates or
weights, or the `0.6` defaults. No runtime module under `src/` imports
this package. Main wins on Lattice files. The harness makes no network
calls. It does not call
`src/garvis/lattice_cognition/native_propagation.py::propagate()`.

## What this study is

GENESIS X Chapter 52 ("The limitations of current AI") asks for an
honest, read-only claims ledger over the studies already filed under
`research/`. The ledger records, for each study, whether committed
hashes still match, whether a committed deterministic runner can
reproduce the primary metric, and whether the strongest preregistered
simple baseline matches or beats the treatment.

The scan covers every immediate subdirectory of `research/` except
`research/limitations_ledger/` itself. Nested `SHA256SUMS` files under a
study directory are part of that study's hash check. Synthetic fixtures
under `research/limitations_ledger/fixtures/` are controls. They are
excluded from the real-study scan.

This ledger does not re-score a study's own hypotheses. It reads each
study's committed artifacts, and when H2 applies it re-runs that study
in a temporary copy.

## What this study is not

* The Lattice Law stays `HYPOTHESIS_UNDER_TEST`.
* The scalar-multiplier form `C = (O × A × B) × φ` stays `RETRACTED`
  (organization retraction R-003). This harness does not use it.
* General intelligence is not established.
* Consciousness is not established.
* There is no composite score and no single-number ranking of studies.
* Software `PASS` / `FAIL` is not an empirical finding about intelligence.

## Study catalogue

A real study is an immediate child directory of `research/` other than
`limitations_ledger`. The ledger does not invent studies. Directories
present at freeze time:

* `autonomous_objectives`
* `cost_aware_routing`
* `cross_domain_transfer`
* `dimensional_symbolic`
* `escalation_ablation`
* `frequency_mode_selection`
* `golden_weighting`
* `independent_generalization`
* `prediction_error_curve`
* `quantum`
* `recursive_invention`
* `robotics_opav`
* `seed_001`
* `strategy_reliability`

A directory added later is still scanned. A directory removed later is
absent from that run and is not imputed.

## Read-only rule

The ledger never writes into another study's folder. Hash checks read
bytes in place. Re-runs copy `research/` and `src/` into a temporary
directory and execute the copied runner there. After the copy is
discarded, the original tree must be byte-identical to the pre-run
tree, excluding this study's own outputs.

## H1 — hash integrity

Every `SHA256SUMS` file found under a real study directory is checked
byte-for-byte. Each listed path is resolved relative to the directory
that holds that `SHA256SUMS` file. A missing file, an unreadable line,
or a digest mismatch is a hash `FAIL` for that study. A study with no
`SHA256SUMS` file is recorded as `HASH_ABSENT`, which is not a hash
`FAIL`.

H1 software check is `PASS` only when every study that has at least one
`SHA256SUMS` file verifies. Hash failures in real studies are findings.
They are retained verbatim. They are not harness failures.

## H2 — reproducibility

H2 applies to every real study that commits both `results.json` and a
deterministic runner (`run_experiment.py`, `run_ablation.py`,
`run_benchmark.py`, `run_transfer.py`, `run_curve.py`, or
`run_harness.py`).

The runner is invoked in a temporary copy with the study's committed
seed. The primary metric is the study adapter's preregistered primary
metric (below). Wall-clock fields are not primary metrics.

Default tolerance: absolute difference `<= 1e-9` when the metric is
treated as deterministic. If the committed `results.json` reports a 95%
interval for that primary metric, the re-run value must also lie inside
that interval. If a study preregisters a different numeric tolerance,
that tolerance is used.

Reproduce status is `PASS`, `FAIL`, `NOT_APPLICABLE` (no committed
`results.json` or no runner), or `ERROR` (runner crash or timeout).
`FAIL` and `ERROR` are findings. They are not harness failures.

H2 software check is `PASS` only when every applicable study has
reproduce status `PASS`.

## H3 — baseline-dominance rate

Per-study claim status is one of:

* `TREATMENT_WINS`
* `BASELINE_MATCHES_OR_BEATS`
* `NOT_RUN`
* `NO_PREREG_BASELINE`

`NOT_RUN` is used when the study has a preregistered treatment and
simple baseline but no committed `results.json` from which the primary
metric can be read.

`NO_PREREG_BASELINE` is used when the study has no preregistered
treatment-versus-simple-baseline contrast that this ledger can score.

When both arms can be read, the strongest preregistered simple baseline
is the simple baseline whose primary metric is best in the
preregistered direction (higher or lower as named by the adapter).

The treatment wins only when all of the following hold:

1. The treatment is strictly better than that strongest baseline.
2. The study's preregistered margin is met. Default margin is a strict
   improvement of any positive size. Named margins are listed in the
   adapter table.
3. Reported 95% intervals, when both arms or the contrast reports them,
   do not overlap. For a contrast interval of treatment minus baseline,
   the interval must lie entirely on the winning side of 0.

Otherwise the status is `BASELINE_MATCHES_OR_BEATS`. That includes a
tie, a baseline win, a missed margin, and overlapping intervals.

The baseline-dominance rate `r` is the share of scored studies
(`TREATMENT_WINS` or `BASELINE_MATCHES_OR_BEATS`) whose status is
`BASELINE_MATCHES_OR_BEATS`. `NOT_RUN` and `NO_PREREG_BASELINE` are
reported and are excluded from the denominator of `r`.

`r` is reported with a Wilson 95% interval (`z = 1.959963984540054`).
If the scored count is 0, `r` is null and H3 is inconclusive.

Decision rule, applied only after `r` is computed:

* affirmative reserved label when the Wilson lower bound is `>= 0.25`
* negative reserved label when the Wilson upper bound is `< 0.25`
* otherwise the inconclusive reserved label

The spelling of those labels lives next to the outcome function and is
not repeated here.

## Adapter table (frozen)

Primary metrics are read from committed `results.json`. Simple
baselines exclude oracle arms, shuffled-null arms, and ungated
ablations unless the adapter names them.

| Study | Treatment | Simple baselines | Primary metric | Direction | Margin |
|---|---|---|---|---|---|
| `autonomous_objectives` | `adaptive_verified_yield` | `fixed_round_robin`, `uniform_random`, `naive_hypothesis_volume`, `fixed_required_only` | `verified_yield_efficiency` | higher | H1: cluster CI of each named contrast entirely above 0 versus the strongest of the H1 baselines |
| `cost_aware_routing` | `cost_aware_incremental` | `fixed_harmonic_inmem`, `fixed_harmonic_persisted`, `naive_precompute_all` | `determinate_accuracy` | higher | strict improvement; equal accuracy is a match |
| `escalation_ablation` | `A3` matched-cap | `A0`, `A1` matched-cap | `determinate_accuracy` | higher | strict improvement |
| `frequency_mode_selection` | `adaptive_prescoring` | `fixed_spectral`, `fixed_temporal`, `fixed_hybrid` | `determinate_accuracy` | higher | strict improvement; H2 contrast CIs used when present |
| `independent_generalization` | `dim_symbolic_abstain` | `knn_local_abstain`, `log_linear_ridge_abstain` | H1 `selective_dim` on locked representable families versus `selective_knn` / `selective_ridge` | higher | H1 cluster CI entirely above 0 versus k-NN |
| `robotics_opav` | `learned_opav_gated` | `fixed_nominal_gated`, `fixed_conservative_gated` | `navigable_goal_rate` | higher | H1: cluster CI entirely above 0 versus each named fixed controller |
| `cross_domain_transfer` | preregistered transfer arm | preregistered exhaustive / limited search | recovery | higher | not scored until `results.json` is committed |
| `dimensional_symbolic` | preregistered typed arm D | preregistered untyped arm U | recovery | higher | not scored until `results.json` is committed |
| `golden_weighting` | golden weighting | equal weighting | held-out squared error | lower | not scored until `results.json` is committed |
| `prediction_error_curve` | frozen prediction | last-third simple baselines named in that preregistration | absolute error | lower | not scored until `results.json` is committed |
| `recursive_invention` | arm R | arm F | exact recovery | higher | not scored until `results.json` is committed |
| `strategy_reliability` | Laplace | MLE | Brier score | lower | not scored until `results.json` is committed |
| `quantum` | none named for this ledger | none | none | none | `NO_PREREG_BASELINE` |
| `seed_001` | none named for this ledger | none | none | none | `NO_PREREG_BASELINE` |

H2 primary metrics for applicable studies are the same primary metrics
in this table, except `independent_generalization`, whose H2 primary
metric is the committed `h1.selective_dim` value, and
`cost_aware_routing`, whose H2 primary metric is
`cost_aware_incremental` `determinate_accuracy` on the primary arms.

## Controls (synthetic fixtures)

Fixtures live only under `research/limitations_ledger/fixtures/`.

* Positive: treatment beats the baseline by a wide margin, intervals
  disjoint. Expected claim status `TREATMENT_WINS`. Hash `PASS`.
* Negative: baseline beats the treatment. Expected claim status
  `BASELINE_MATCHES_OR_BEATS`. Hash `PASS`.
* Null: identical arms. Expected claim status
  `BASELINE_MATCHES_OR_BEATS`. Hash `PASS`.
* Tamper: one byte differs from the digest listed in `SHA256SUMS`.
  Expected hash status `FAIL`.
* Determinism: two ledger runs on the same inputs write byte-identical
  `results.json`.

Harness software check is `PASS` only when every control behaves as
named, the ledger output is deterministic, and no other study's files
change. The test hashes `research/` before and after a ledger pass,
excluding this study's own directory.

## Protocol integrity (PASS / FAIL)

These are software checks. Protocol integrity is `PASS` only if:

1. This file and the first `SHA256SUMS` (preregistration plus code) are
   committed before the ledger is run on real studies.
2. Fixtures are excluded from the real-study scan.
3. Re-runs do not modify any other study directory.
4. `results.json` and `SUMMARY.txt` contain per-study hash status,
   reproduce status, and claim status, plus aggregate counts and `r`
   with its Wilson interval.
5. Outputs contain no composite score and no field or phrase that
   reports a single-number intelligence ranking.
6. Negative results are retained verbatim.

If a software check fails, hypothesis labels are not treated as a
completed measurement.

## Out of scope

Lattice constants, moral-autonomy weights, bridge weights, the `0.6`
defaults, edits to any other study, network access, deployment, and any
claim that this ledger establishes general intelligence or
consciousness.
