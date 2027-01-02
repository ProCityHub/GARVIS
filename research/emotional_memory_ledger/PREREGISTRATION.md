# P-EMO-058  Recursive emotional-memory ledger

Owner and final authority: Adrien D. Thomas (ProCityHub/GARVIS).

Frozen on 2027-01-01, before any held-out hypothesis label is interpreted.
The machine-readable parameters live in `manifest.json`. `SHA256SUMS`
hash-locks this file, the manifest, and the harness scripts. A change to
any of them changes the digest. This document states the rules. It does
not apply the repository's reserved empirical outcome labels; the run
writes those labels into the JSON report only.

This directory is research-only. It does not modify `src/`,
`src/lattice_constants.ts`, `src/garvis/episodes/filer.py`,
`src/garvis/memory_lifecycle.py`, `article_xix_math`, the canonical score
`C = O · A^(1/φ) · B^(1/φ²)`, the Moral Autonomy or Bridge gates or
weights, or the `0.6` defaults. No runtime module under `src/` imports
this package. Main wins on Lattice files. The harness makes no network
calls. `research/push_pull_emotion/` is a separate study and shares no
files with this directory.

## What this study is

Chapter 58 of *GENESIS X: The Mathematics of Independent Intelligence*
asks for a recursive emotional-memory ledger. Chapter 32 supplies the
Laplace rule

    P = (s + 1) / (n + 2).

This harness is a preregistered, deterministic, stdlib-only measurement
of that request on synthetic streams. Each record holds a context, a
synthetic state token, and a prediction. The prediction is hashed and
frozen first. The outcome is added afterwards. Stage order matches
`src/garvis/episodes/filer.py`:

    RAW_PRE → PREDICT → ACT → RAW_POST → DIFF → VERIFY → LEARN.

PREDICT cannot be rewritten after it is frozen. ACT and RAW_POST cannot
precede the frozen prediction. LEARN updates the ledger only after the
outcome is committed. A later prediction is a function of the ledger
produced by earlier LEARN steps. That dependence is the recursion.

The manuscript body is not vendored here. The generator below is the
frozen synthetic re-implementation of the request. State tokens `t0` and
`t1` are labels. They are not emotions, not valence, and not a
recognition target. The data are synthetic. They are not recorded
episodes.

## What this study is not

* The Lattice Law stays `HYPOTHESIS_UNDER_TEST`.
* The scalar-multiplier form stays `RETRACTED` (organization retraction
  R-003). This harness does not use it.
* General intelligence is not established.
* Consciousness is not established.
* Emotion recognition is not claimed.
* A ledger scored on streams drawn from the same generator is a software
  measurement of a counting rule, not evidence about a physical lattice
  and not evidence about human emotion.

## Worlds

Two worlds are generated separately. They are never pooled, and no
primary endpoint is their average.

**Drift world.** Four contexts `c0`–`c3` and two state tokens. Context is
drawn uniformly and does not change the association. Before the drift
index, `P(Y = 1 | t0) = 0.88` and `P(Y = 1 | t1) = 0.12`. At trial index
`120` of `240` the association flips: `P(Y = 1 | t0) = 0.12` and
`P(Y = 1 | t1) = 0.88`. H1 is scored on post-drift trials only.

**Null world.** The same contexts and state tokens. The outcome depends
only on context: `P(Y = 1 | c0) = 0.22`, `c1 = 0.38`, `c2 = 0.62`,
`c3 = 0.78`. The state token is drawn independently of the outcome.

Draw order on each trial is context, then state, then the Bernoulli
outcome. The stream seed is the run seed. The outcome stays sealed until
the prediction digest exists.

## Arms

| Arm | Key | Count rule | Forecast |
|---|---|---|---|
| `context_only` | context | `s` = count of `Y = 1`, `n` = trials | `(s + 1) / (n + 2)` |
| `confirmations_only` | `(context, state)` | `k` increments only when `Y = 1`; `Y = 0` is ignored | `(k + 1) / (k + 2)` |
| `laplace` | `(context, state)` | `s` = count of `Y = 1`, `n` = trials, so contradictions enter `n` | `(s + 1) / (n + 2)` |
| `shuffled_states` | `(context, shuffled state)` | same counts as `laplace` | `(s + 1) / (n + 2)` |

The empty history forecasts the prior `0.5`. The shuffled-states arm
keeps the observed state multiset and destroys the pairing with outcomes
by a fixed permutation seeded from `seeds.shuffle` and the run seed.

A confirmation is an observed `Y = 1`. A contradiction is an observed
`Y = 0`. The confirmations-only ledger never records a contradiction, so
its forecast cannot fall when the association flips.

## Abstention

An arm abstains when its relevant count is below `4`. For
`context_only` the count is `n` of that context. For `confirmations_only`
the count is `k`. For `laplace` and `shuffled_states` the count is `n`
of that `(context, state)` cell. Abstention is counted. Primary Brier,
log-loss, and ECE still score the forecast, including the prior.

## Record order

Each trial writes one cycle:

1. `RAW_PRE` stores context and state. The outcome is absent.
2. `PREDICT` stores the forecast. The body is canonical JSON, hashed
   with SHA-256, and frozen.
3. `ACT` records whether the arm committed or abstained.
4. `RAW_POST` reveals the sealed outcome.
5. `DIFF` stores the forecast error.
6. `VERIFY` records `VERIFIED` when the frozen digest still matches.
7. `LEARN` updates the live counts from that outcome.

A correction or deletion is a later record that cites the original. The
original line stays. Live totals ignore cited records that a deletion or
a voiding correction has retired.

## Seeds

Tuning seeds and held-out seeds are disjoint. No free parameter is fit.
Tuning seeds are scored and reported. Held-out seeds alone decide H1 and
the H2 leakage check. H3 and H4 run on every seed in both sets.

| Stream | Seeds |
|---|---|
| Tuning | `58058001`–`58058010` |
| Held-out | `58058101`–`58058130` |
| Bootstrap | `58058901` |
| Shuffle | `58058902` |
| O/A/B invariant stream | `58058903` |

Bootstrap: 10,000 resamples of the paired seed-level mean, percentile
interval (Hyndman-Fan type 7), 2.5% and 97.5%.

## Metrics

* Brier score: mean of `(forecast − Y)²`.
* Log-loss: mean of `−[Y log p + (1 − Y) log(1 − p)]`, with the forecast
  clipped to `[1e-12, 1 − 1e-12]` inside the logarithm only.
* ECE: 10 equal-mass bins. The first bins absorb the remainder.
* Recovery time after drift: the first post-drift trial, counted from 1,
  at which the Brier score of the preceding 20 post-drift trials is at
  most the window's oracle Brier plus `0.05`. The oracle Brier of a row
  is `p(1 − p)` at that row's true probability. If the window never
  meets the rule, recovery time is null.
* Abstention rate.
* Invariant diffs for H3 and H4.

## Hypotheses

### H1 — drift recovery

On the held-out drift world, post-drift trials only, the Laplace ledger
beats the confirmations-only ledger. The contrast on seed `i` is

    Δ_i = Brier(confirmations_only) − Brier(laplace).

The run records the affirmative reserved empirical label if and only if
the mean of `Δ` is at least `0.02` and the bootstrap 95% interval for
that mean excludes 0 and lies entirely above 0. Otherwise it records the
negative reserved label. If a required Brier score is undefined, the
label is the inconclusive reserved label.

### H2 — null-world leakage

On the held-out null world, all trials, pooled across the 30 seeds, no
ledger arm may beat the context-only base rate by more than `0.01`
Brier. The gap for an arm is

    Brier(context_only) − Brier(arm).

If any of `confirmations_only`, `laplace`, or `shuffled_states` has a
gap strictly greater than `0.01`, the run is `INVALID` due to leakage.
If no arm exceeds that margin, H2 records the affirmative reserved
empirical label. Being worse than context-only is not leakage.

### H3 — lattice and RSI identity

Hard invariant. For every seed, a stream of strictly positive finite
`O`, `A`, `B`, and previous RSI values is drawn from `seeds.oab` mixed
with the run seed. Canonical `C` and every RSI transition are computed
only by calling `lattice_c` and `rsi_transition` in
`src/garvis/article_xix_math.py`, imported read-only. The same stream is
evaluated with the ledger absent and with the ledger running beside it.
Every `O`, `A`, `B`, `C`, and RSI field must be bit-identical
(`float.hex` for floats). The software check is PASS only when every
seed matches. Otherwise it is FAIL.

### H4 — correction and deletion residue

Hard invariant. After a deletion or a voiding correction that retires
every live record of one context, that context's forecast returns
exactly to the prior `0.5`, and every live total equals the totals of a
ledger that never stored that context. No residue may remain in `n`,
`s`, confirmation counts, or context totals. The software check is PASS
only when every seed meets the exact equalities. Otherwise it is FAIL.

## Software checks (PASS / FAIL)

These are not empirical labels.

* Hash lock. The run refuses to score when `SHA256SUMS` does not match.
* Freeze order. An outcome cannot be revealed before the prediction
  digest exists.
* Stage order. Each cycle follows the filer stage list.
* Output boundary. Reports contain no emotion score, no physical energy
  unit, and no AGI percentage.
* Separation. Drift and null blocks are both present and `pooled` is
  false.

## Analysis set that is out of scope

Real episode replay, moral-autonomy weights, bridge weights, lattice
constants, human emotion labels, and any claim that a synthetic state
token is an emotion.
