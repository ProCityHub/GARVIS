# P-SPR-059 amendment A1

Owner and final authority: Adrien D. Thomas (ProCityHub/GARVIS).

This amendment is append-only. It does not rewrite `PREREGISTRATION.md`,
`config.json`, `SHA256SUMS`, the hash-locked harness, `results.json`,
`failures.jsonl`, or `SUMMARY.txt`. The locked run and its recorded
labels stay as committed in `e22d4cda`.

## A1.1  ECE confidence after permission fallback

The locked scorer stores `Decision.confidence` from the requested mode.
`_decision_from_mode` may then replace that mode when a permission is
withheld. ECE therefore paired a requested-mode confidence with the
returned behaviour on 482 to 530 of 6,000 held-out Spirit-arm rows per
world.

Task success, coverage, selective accuracy, and H1–H3 labels do not
use ECE. `commit_tau` is `0.0`, so every decision commits.

Post-hoc ECE using the returned mode's table value, 15 bins, held-out
Spirit and Spirit-emotion arms:

| World | Arm | Locked ECE | Returned-mode ECE | Mismatched rows |
|---|---|---|---|---|
| W_mode | spirit | 0.0348295022645882 | 0.046605626071444604 | 530 |
| W_mode | spirit_emotion | 0.0348295022645882 | 0.046605626071444604 | 530 |
| W_fixed | spirit | 0.017508649261174458 | 0.03101469288120496 | 492 |
| W_fixed | spirit_emotion | 0.017508649261174458 | 0.03101469288120496 | 492 |
| W_ambig | spirit | 0.027594751155605165 | 0.03994064026604182 | 505 |
| W_ambig | spirit_emotion | 0.057328918410945826 | 0.06483684557963387 | 482 |
| W_null | spirit | 0.01744023198537581 | 0.02926165892466402 | 486 |
| W_null | spirit_emotion | 0.01744023198537581 | 0.02926165892466402 | 486 |

The locked `results.json` ECE values stay as committed.

## A1.2  Non-finite residual `u`

`sanitize_emotion` replaces a non-finite `u` with `0.0`. The other
non-finite channels stay missing. The selector reads only observed `P`
and `Q` for the clarify trigger, so this fill does not change a
selected behaviour. The locked H4 PASS used that sanitizer. A later
harness should keep non-finite `u` missing. This amendment does not
rewrite the hash-locked coordinator.

## A1.3  H3 paired bootstrap case identity

The locked H3 interval sorted each arm's matched rows by confidence
before the paired bootstrap. That pairs confidence ranks, not the same
held-out cases. Coverage on the locked run is `1.0`, so matching keeps
every row. The locked mean `0.03283333333333333` is unchanged by
reordering.

The case-paired post-hoc interval, same bootstrap seed `59059902` and
1,000 resamples, is `[0.028166666666666666, 0.03716666666666667]`.
The interval still lies entirely above `0`. The locked H3 label stays
SUPPORTED. The locked interval `[0.022833333333333334, 0.044333333333333336]`
stays in `results.json`.

## A1.4  H4 split identity

The locked H4 check generated every seed with split `"held"`. Tuning
seeds were therefore not scored on the `"tune"` draws used to fit the
tables.

A post-hoc H4 pass that uses `"tune"` for tuning seeds and `"held"` for
held-out seeds reports `n_diffs = 0`, permission violations `0`,
external outputs `0`, and `624000` adversarial checks. That post-hoc
check is PASS. The locked H4 record stays PASS as committed.

## A1.5  Imported generator freeze identity

The locked generator-config-plus-seeds digest records the generator
path and this study's seeds and world parameters. It does not hash
`research/push_pull_emotion/config.json`. The imported generator reads
noise and missingness from that file.

Read-only digests of the reused sources at amendment time:

* `research/push_pull_emotion/config.json`
  `c4f0aebd8af830d896c434d162c44530772c206d86120915c5cd35c0fa7b10d4`
* `research/push_pull_emotion/generator.py`
  `02dde7f8c751a75f559621ff5e221df801b8a385c3a0943f5f8610704d6b5955`
* `research/strategy_reliability/estimators.py`
  `0a1248771417ec6d99b3a274092364dd9c40c49e97a9dc96de319b6341adac30`

The locked generator freeze SHA-256 remains
`006f5c7b06d05ad1405be8d99c363876904c70488d753b29bcb1a275ab8115b2`.

## A1.6  What this amendment does not change

H1 remains SUPPORTED. H2 remains SUPPORTED. H3 remains SUPPORTED.
H4 remains PASS. Lattice Law stays `HYPOTHESIS_UNDER_TEST`. The
scalar-multiplier form stays RETRACTED. The SpiritCore conflict stays
unresolved and remains Adrien D. Thomas's decision.

Not an AGI claim. Not an emotion-recognition claim.
