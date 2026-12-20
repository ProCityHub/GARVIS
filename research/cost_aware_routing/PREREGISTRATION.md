# P-CAR-033  Chapter 33 cost-aware routing versus persistence overhead

Owner and final authority: Adrien D. Thomas (ProCityHub/GARVIS).

Frozen on 2026-12-20, before any held-out hypothesis outcome is interpreted.
`SHA256SUMS` hash-locks this file and the harness scripts. A change to any
of them changes the digest. This document states the rules. The runner
writes PASS or FAIL into the JSON report only. Negative results are
retained as valid evidence. Thresholds and hypotheses are not edited after
held-out results are seen.

This directory is research-only. It does not modify `src/`,
`src/lattice_constants.ts`, `article_xix_math`, the canonical score
`C = O · A^(1/φ) · B^(1/φ²)`, the Moral Autonomy or Bridge gates or
weights, or the `0.6` defaults. No runtime module under `src/` imports
this package. Main wins on Lattice files. The harness makes no network
calls. It imports `research/escalation_ablation/` read-only and does not
write there.

## What this study is

Chapter 33 asks whether an adaptive routing policy that reduces
candidate-peak evaluations can still lose on end-to-end wall-clock time
when every step re-reads a growing SQLite history, and whether a
cost-aware policy that decides before expensive harmonic scoring and
checkpoints incrementally can keep the evaluation saving without that
persistence inversion.

The waveform generator, the 256-sample length, the 37-candidate 24–60 Hz
grid, and the `HiddenReference` seal are the frozen Chapter 31
instruments in `research/escalation_ablation/signals.py`. This study does
not rewrite that generator.

The data are synthetic. They are not recorded episodes. Magnitudes are
not required to match any unpublished figure.

## What this study is not

* The Lattice Law stays `HYPOTHESIS_UNDER_TEST`.
* The scalar-multiplier form `C = (O × A × B) × φ` stays `RETRACTED`
  (organization retraction R-003). This harness does not use it.
* General intelligence is not established.
* Consciousness is not established.
* Physical energy savings are not claimed.
* Fibonacci superiority is not claimed.
* Candidate–peak evaluations, Fourier passes, wall-clock milliseconds,
  and peak Python allocations are costs. They are not energy. Every
  output record sets `measured_joules` to null. The run never converts
  an operation count or a latency into joules.

## Signal

`N = 256` samples at `256` Hz. The candidate grid is the integers `24`
through `60` Hz (`37` candidates). A commit is correct when its
frequency is within `2` Hz of the reference. That tolerance is fixed.

The primary mixture is the Chapter 31 `index mod 100` schedule:

| Bucket | Kind | Role |
|---|---|---|
| 0–39 | clear | Determinate. Noise scale 0.05 |
| 40–64 | moderate | Determinate. Noise scale 0.45 |
| 65–76 | missing fundamental | Ambiguous |
| 77–88 | two candidates | Ambiguous |
| 89–99 | low signal level | Ambiguous |

Per seed of 200 signals this is 80, 50, 24, 24, and 22. Ten held-out
seeds give 2,000 signals per arm: 1,300 determinate and 700 ambiguous.
Ambiguous rows are kept. They never receive a correctness bit.

The all-hard negative control keeps a generator signal only when its
kind is not clear, walking index from 0 until 200 signals are kept.
Five held-out seeds give 1,000 signals per arm. That mix is moderate
noise plus the three ambiguous kinds, with zero clear signals.

## Seeds

Tuning seeds, used only to freeze the cheap-gate and abstention
constants before this document was hashed: `33032001` through
`33032010`.

Primary held-out seeds: `33033001` through `33033010`.

All-hard held-out seeds: `33033101` through `33033105`.

Warm-up seed, discarded: `33033901`.

Arm-order seed: `33033902`. For held-out seed `s` the arm order is a
shuffle of the five arm names by `random.Random(33033902 + s)`.

These lists are disjoint.

## Reference seal

The arm function receives the sample tuple and nothing else. The
reference stays in `HiddenReference`. The runner writes the SHA-256 of
the Chapter 31 canonical prediction string. Only that digest opens the
seal. A second arm on the same waveform receives a new seal.

## Shared commit overlay

The fixed harmonic map scores all 37 candidates with weights `(1, 1/2)`.
The tentative frequency is the highest score, breaking ties toward the
lower frequency. Margin and SNR follow the Chapter 31 definitions.

A trial abstains when any of the following holds:

* there is no tentative frequency
* the missing-fundamental flag is true
* the rectangular spectrum has at least 3 peaks
* the crest ratio is below 80
* the margin is below 0.05
* the SNR is below 1.25

The missing-fundamental flag is true when power at the tentative bin
divided by power at twice that bin is below 1, or when the tentative is
even, half of it lies on the 24–60 grid, power at the half bin is below
0.25 times power at the tentative, and power at `1.5 × tentative` is
above 0.05 times power at the tentative.

The Chapter 31 rule that abstains whenever the top two candidate
frequencies differ by at most 2 Hz is not used. Adjacent grid points
would otherwise force abstention on determinate clear tones. The 2 Hz
figure remains the accuracy tolerance.

These constants were read from the tuning seeds only.

## Cheap gate

The cost-aware arm runs one rectangular Fourier pass and counts peaks
before any 37-candidate harmonic score. The gate takes the cheap path
only when all of the following hold:

* peak count is at most 2
* crest ratio is at least 23000
* the strongest peak lies on the 24–60 Hz grid
* the missing-fundamental flag on that peak is false

On the cheap path the tentative frequency is the strongest peak and the
arm records one candidate evaluation. Otherwise the arm scores the full
37-candidate grid.

On the tuning seeds the cheap gate selected the clear signals and
rejected the all-hard mix. Held-out behaviour is measured, not assumed.

## Persistence

* `fixed_harmonic_inmem` keeps step records in a Python list.
* `fixed_harmonic_persisted`, `cost_aware_incremental`, and
  `naive_precompute_all` append each step to SQLite and commit every 32
  inserts, then once more at close.
* `adaptive_full_replay` re-reads every prior SQLite row, rebuilds a
  digest over those rows, then inserts the new step and commits, before
  the next routing step.

Each seed uses a fresh temporary database. Temporary files are deleted
when the arm finishes.

## Arms

1. `fixed_harmonic_inmem` — fixed 37-candidate harmonic recognizer,
   in-memory state only.
2. `fixed_harmonic_persisted` — the same recognizer with incremental
   append-only SQLite logging.
3. `adaptive_full_replay` — Chapter 31 A3 adaptive escalation, with full
   SQLite table replay on every step.
4. `cost_aware_incremental` — cheap feature gate, then incremental
   SQLite checkpointing.
5. `naive_precompute_all` — scores the rectangular grid, the Hann grid,
   the octave-only weights, and the subharmonic candidate set, then
   keeps the rectangular harmonic map.

All arms share the commit overlay above.

## Schedule

A warm-up pass on seed `33033901` runs every arm and is discarded. Each
held-out seed then runs the five arms in the frozen shuffled order.
Primary seeds run first, then all-hard seeds.

## Metrics

Reported separately. They are never collapsed into a single score or an
energy unit.

* `determinate_accuracy`: fraction of determinate signals committed
  within ±2 Hz of the hidden reference. Abstention is a miss.
* `ambiguous_abstention_rate`: fraction of ambiguous signals abstained.
* `candidate_evals` and `fft_passes`: integer workload counters.
* `wall_clock_ms`: median and IQR across seeds, decomposed into
  `compute_ms`, `routing_ms`, and `persistence_ms` with
  `time.perf_counter_ns()`.
* `peak_memory_kib`: peak Python allocation from
  `tracemalloc.get_traced_memory()`.
* `net_overhead_ratio`: `(routing_ms + persistence_ms) / total_ms`.
* `measured_joules`: always null.

## Protocol integrity (PASS / FAIL)

All of the following must pass:

* The prediction SHA-256 is frozen before `HiddenReference` is opened.
* `SHA256SUMS` matches this file and the harness scripts.
* `measured_joules` is null in every JSON output record.
* No runtime module under `src/` contains `cost_aware_routing`.
* The harness makes zero network calls.
* Primary retention is 2,000 rows per arm with 1,300 determinate and
  700 ambiguous rows, and no ambiguous row has correctness true.
* All-hard retention is 1,000 rows per arm, both classes as generated,
  and no ambiguous row has correctness true.

## Hypotheses

Paired Wilcoxon tests use the exact signed-rank distribution on the
nonzero seed-level differences. Zeros are dropped. Tied absolute
differences receive midranks. The one-sided p-value enumerates all
`2^n` sign assignments. PASS requires `p < 0.05`.

### H1 — overhead inversion

`adaptive_full_replay` reduces `candidate_evals` by at least 25%
relative to `fixed_harmonic_inmem`, and still has strictly higher
median `wall_clock_ms`, and median `persistence_ms / total_ms` above
0.30. The paired one-sided Wilcoxon alternative is that adaptive
wall-clock exceeds in-memory wall-clock on the 10 primary seeds.

PASS only when every clause holds. Otherwise FAIL.

### H2 — bounded-overhead cost-aware routing

`cost_aware_incremental` reduces `candidate_evals` by at least 25%
relative to `fixed_harmonic_persisted`, has median `wall_clock_ms` less
than or equal to `fixed_harmonic_persisted`, and is at least 15% faster
than `adaptive_full_replay`. Determinate accuracy stays within 1.0
percentage point of `fixed_harmonic_persisted`. Ambiguous abstention is
at least 0.90. The paired one-sided Wilcoxon alternative is that
cost-aware wall-clock is less than adaptive-replay wall-clock.

PASS only when every clause holds. Otherwise FAIL.

### H3 — all-hard negative control and the no-joules invariant

On the all-hard workload, `cost_aware_incremental` has strictly higher
median `wall_clock_ms` than `fixed_harmonic_persisted` and does not
beat that baseline on `candidate_evals`. `naive_precompute_all` is
strictly slower and has strictly more `candidate_evals` than
`fixed_harmonic_persisted`. Every output record has `measured_joules`
null.

PASS only when every clause holds. Otherwise FAIL.

## Out of scope

Lattice constants, moral-autonomy weights, bridge weights, episode
replay, network access, deployment, publication, and any claim that a
synthetic tone task is general intelligence, consciousness, a physical
energy saving, or Fibonacci superiority.
