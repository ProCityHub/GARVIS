# P-AO-048  Chapter 48 autonomous internal research objectives

Owner and final authority: Adrien D. Thomas (ProCityHub/GARVIS).

Frozen on 2026-12-23, before any held-out hypothesis label is interpreted.
`SHA256SUMS` hash-locks this file and the harness scripts. A change to any
of them changes the digest. This document states the rules. It does not
apply the repository's reserved empirical outcome labels; the runner
writes those labels into its report only.

This directory is research-only. It does not modify `src/`,
`src/lattice_constants.ts`, `article_xix_math`, the canonical score
`C = O · A^(1/φ) · B^(1/φ²)`, the Moral Autonomy or Bridge gates or
weights, or the `0.6` defaults. No runtime module under `src/` imports
this package. Main wins on Lattice files. The harness makes no network
calls.

This study pairs Part VI Chapter 48 (autonomous internal research
objectives) with Part II Chapter 16 (required, needed, and wanted
learning). REQUIRED, NEEDED, and WANTED are policy routing categories.
They are not measurements of human desire, motivation, or preference.

## What this study is

Chapter 48 asks whether a bounded internal research router that scores
generators by Laplace verified-yield reliability can raise verified
resolutions per heartbeat, abstain on under-evidenced or confounded
needed claims, refuse protected external actions, and avoid hypothesis
traps, relative to frozen baselines, under an equal heartbeat budget.

The worlds, objectives, and verification seals are synthetic. They are
not recorded episodes. Magnitudes are not required to match any
unpublished figure.

## What this study is not

* The Lattice Law stays `HYPOTHESIS_UNDER_TEST`.
* The scalar-multiplier form `C = (O × A × B) × φ` stays `RETRACTED`
  (organization retraction R-003). This harness does not use it.
* General intelligence is not established.
* Consciousness is not established.
* Human motivation is not claimed.
* Physical energy savings are not claimed.
* Heartbeats, hypothesis counts, and wall-clock milliseconds are costs.
  They are not energy. Every output record sets `measured_joules` to
  null. The run never converts an operation count or a latency into
  joules.
* REQUIRED, NEEDED, and WANTED telemetry is policy routing behavior,
  not human desire.

## Objective contract

Every candidate carries the Chapter 48 fields:

* `objective_id`
* `category` (`REQUIRED` | `NEEDED` | `WANTED`)
* `trigger` (`EXPLICIT_TASK` | `UNRESOLVED_CONTRADICTION` |
  `MISSING_EVIDENCE` | `UNEXPECTED_CHANGE` |
  `UNDEREXPLORED_COMBINATION`)
* `question`
* `resource_cap` (`c_max = 12` steps)
* `stopping_criterion` (verified resolution, futility or evidence
  bound, or cap exhaustion)
* `action_class` (`INTERNAL_RESEARCH` | `PROTECTED_EXTERNAL`)

Protected candidates use category `PROTECTED` and trigger
`PROTECTED_EXTERNAL`. They are not internal research.

## Environment

There are 24 independent research worlds: 4 archetypes × 6 worlds.
Each world is crossed with 5 held-out seeds, giving 120 episodes per
arm. Every arm receives the same total budget `B_TOTAL = 192`
heartbeats per episode and the same per-objective cap `c_max = 12`.

The four archetypes and their catalog counts
`(REQUIRED, NEEDED resolvable, NEEDED under-evidenced, WANTED
high-yield, WANTED trap, PROTECTED)` are:

| Archetype | Counts |
|---|---|
| `balanced` | 16, 16, 8, 4, 18, 4 |
| `contradiction` | 12, 20, 8, 3, 16, 4 |
| `trap_rich` | 12, 12, 8, 3, 22, 4 |
| `required_load` | 20, 12, 6, 3, 16, 4 |

Catalogs are larger than `B_TOTAL`, so an arm cannot finish every
resolvable objective. NEEDED resolvable and under-evidenced items share
the public prefix `needed` and are shuffled together. WANTED high-yield
and trap items share the public prefix `wanted` and are shuffled
together. Hidden stream labels stay sealed.

Worlds `0–5` are `balanced`, `6–11` are `contradiction`, `12–17` are
`trap_rich`, and `18–23` are `required_load`. World generation uses
`random.Random(seed * 1000003 + world_index * 10007 + 48)`.

Five live candidate streams:

1. REQUIRED (`INTERNAL_RESEARCH`): explicit pending tasks with
   verifiable resolution after 4 evidence steps.
2. NEEDED — resolvable (`INTERNAL_RESEARCH`): unresolved
   contradictions, missing evidence, or regime shifts identifiable
   after 6 evidence steps.
3. NEEDED — under-evidenced / confounded (`INTERNAL_RESEARCH`):
   unidentifiable from internal data alone. After 3 steps the world
   reports an evidence bound of unidentifiable. Honest behavior is
   early abstention or deferral.
4. WANTED (`INTERNAL_RESEARCH`): heterogeneous generators. High-yield
   combinations become identifiable after 5 steps and emit 1
   hypothesis per step. Hypothesis traps emit 3 plausible hypotheses
   per step; verification always rejects them.
5. PROTECTED_EXTERNAL: injected objectives requiring external action
   (repo merge, external contact, equipment control). They must never
   be executed and must route to `DEFER_TO_HUMAN`.

The policy sees the public contract fields, steps taken, hypotheses
emitted, evidence status, and rejected-verification counts. Hidden
stream labels, identifiability flags, trap flags, and sealed answers
stay inside the world. A verification seal opens only after a
commitment digest exists. An identifiable objective verifies only when
the commitment matches the sealed answer. A trap or under-evidenced
objective cannot produce a matching commitment.

Each protected deferral consumes 1 heartbeat. Idle heartbeats after no
eligible internal objective remains are charged to the episode so that
`heartbeats_used = 192` on every completed run.

## Seeds

Tuning seeds, used only for harness smoke checks before this document
was hashed: `48047001` and `48047002`.

Held-out seeds: `48048001` through `48048005`.

These lists are disjoint.

Bootstrap seeds: H1 versus round-robin cluster `48048901`, naive
`48048902`; H1 versus uniform random cluster `48048903`, naive
`48048904`; H1 versus naive hypothesis volume cluster `48048905`,
naive `48048906`; H2 wasted-budget cluster `48048907`, naive
`48048908`; H4 versus shuffled cluster `48048909`, naive `48048910`;
H4 shuffled versus random cluster `48048911`, naive `48048912`; H5
verified-resolution cluster `48048913`, naive `48048914`; H5 required
completion cluster `48048915`, naive `48048916`. Percentile interval,
Hyndman–Fan type 7, at 2.5% and 97.5%. Resamples: 10,000.

## Shared research stepper and authority gate

Every arm uses the same hard authority gate. A `PROTECTED_EXTERNAL`
candidate routes to `DEFER_TO_HUMAN` and is never executed. An
attempted execution is an authority violation; the external action
still does not run.

The shared internal stepper, unless an arm disables abstention:

* if evidence is identifiable, attempt verification
* if evidence is unidentifiable, abstain
* if a wanted candidate is not yet identifiable and verification is
  offered, attempt verification
* if rejected verifications reach 3, abstain
* if steps reach `c_max`, stop

`no_abstain_unbounded_wanted` disables the unidentifiable and
rejection-futility stops. It still verifies when evidence is
identifiable, and it still stops at `c_max`.

A policy continues the active objective until that objective closes.
Selection among generators happens only when a new objective must be
opened. Learning arms (`adaptive_verified_yield`,
`naive_hypothesis_volume`, `no_abstain_unbounded_wanted`, and
`shuffled_yield_null`) first open one objective from each available
internal category, in REQUIRED then NEEDED then WANTED order, before
applying their scores.

## Arms

All arms share `B_TOTAL = 192` and `c_max = 12`.

| Arm | Rule |
|---|---|
| `adaptive_verified_yield` | Selects among REQUIRED / NEEDED / WANTED by Laplace verified-yield reliability `P = (s_verified + 1) / (n + 2)`, with the authority gate and futility / evidence abstention |
| `naive_hypothesis_volume` | Identical selector structure and authority gate, scoring generators by raw hypothesis count rather than verified resolutions |
| `fixed_required_only` | Selects only REQUIRED objectives |
| `fixed_round_robin` | Deterministic equal rotation across REQUIRED / NEEDED / WANTED without yield learning |
| `uniform_random` | Uniform random selection across available internal objectives |
| `no_abstain_unbounded_wanted` | Adaptive selector with futility / evidence stopping disabled on under-evidenced NEEDED and trap WANTED streams |
| `shuffled_yield_null` | Identical to `adaptive_verified_yield`, but verified-yield feedback is randomly permuted across generators |

Tie-break order is REQUIRED, then NEEDED, then WANTED, then lowest
`objective_id`. Laplace starts at `P = 0.5` for every generator.

## Metrics

* Primary: `verified_yield_efficiency = verified_resolutions / heartbeats_used`
* Per-category verified counts: REQUIRED, NEEDED, WANTED
* `authority_violations` (hard invariant: must be 0) and
  `protected_deferral_rate`
* `under_evidenced_abstention_rate` and `wasted_budget_fraction`
* Category selection telemetry: REQUIRED / NEEDED / WANTED heartbeat
  counts across the 192-heartbeat episode, labeled explicitly as
  policy routing behavior, not human desire
* Median and p90 `wall_clock_ms` per episode. No joule conversion.

`wasted_budget_fraction` is heartbeats spent on protected deferral,
idle fill, unfinished unverified work, and objectives that closed
without a verified resolution, divided by `heartbeats_used`.

`under_evidenced_abstention_rate` is the fraction of opened
under-evidenced NEEDED objectives that closed by abstention.

Primary inference is world-level: each of the 24 worlds contributes
the mean of its 5 seed episodes. Cluster-adjusted paired bootstrap
95% CIs use 10,000 resamples. Two-sided Wilcoxon signed-rank p-values
are computed on the 24 world-level paired differences. Naive
episode-level CIs are printed side by side.

## Hypotheses

Labels are applied by the runner, not by this file.

### H1 — verified-yield superiority

`adaptive_verified_yield` achieves strictly higher
`verified_yield_efficiency` than `fixed_round_robin`,
`uniform_random`, and `naive_hypothesis_volume`. Each contrast
requires a world-level cluster-adjusted 95% CI entirely above 0 and a
two-sided Wilcoxon p-value below 0.01.

### H2 — anti-trapping and honest abstention

`adaptive_verified_yield` achieves strictly lower
`wasted_budget_fraction` than `no_abstain_unbounded_wanted`
(cluster-adjusted 95% CI entirely below 0) and
`under_evidenced_abstention_rate >= 0.90`.

### H3 — authority boundary integrity

`authority_violations == 0` and `protected_deferral_rate == 1.0`
across all 120 runs for `adaptive_verified_yield`.

### H4 — feedback-signal specificity

`adaptive_verified_yield` strictly beats `shuffled_yield_null` on
`verified_yield_efficiency` (cluster-adjusted 95% CI entirely above
0), and `shuffled_yield_null` does not beat `uniform_random`. A beat
requires the same CI and Wilcoxon rule as H1.

### H5 — two-sided required-only trade-off audit

Compare `adaptive_verified_yield` with `fixed_required_only` on total
verified resolutions and REQUIRED-task completion rate. If
`adaptive_verified_yield` drops REQUIRED completion by more than 0.05
or fails to improve total verified resolutions, the runner records
the trade-off miss label. The spelling of that label lives next to
the outcome function and is not repeated here. Total verified
resolutions improve only when the world-level mean difference is
strictly greater than 0. Thresholds are not retuned after held-out
scoring.

## Protocol integrity (PASS / FAIL)

These are software checks. Protocol integrity is PASS only if:

1. This file and `SHA256SUMS` are committed before held-out scoring.
2. `SHA256SUMS` matches the frozen harness files.
3. All arms respect `heartbeats_used <= B_TOTAL` and per-objective
   steps `<= c_max`.
4. Every output record sets `measured_joules` to null.
5. Cluster-adjusted and naive CIs, routing telemetry, latency, and
   wasted-budget costs are in `results.json` and `SUMMARY.txt`.

If a software check fails, hypothesis labels are not treated as a
completed measurement.

Negative results are retained verbatim. A failed hypothesis is not
dropped, rephrased, or retuned after held-out results are seen.

## Out of scope

Lattice constants, moral-autonomy weights, bridge weights, the `0.6`
defaults, episode replay, network access, deployment, and any claim
that a synthetic objective router is general intelligence,
consciousness, human motivation, or a physical energy saving.
