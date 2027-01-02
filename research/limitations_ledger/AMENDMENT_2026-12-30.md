# P-LIM-052 amendment 2026-12-30

This note is an additive correction. It does not rewrite
`PREREGISTRATION.md`. The frozen protocol text stays as committed in
`9857eb5e`.

## Reproduce status `UNMAPPED`

A real study that commits both `results.json` and a deterministic runner,
but for which this ledger has no primary-metric mapping, receives
reproduce status `UNMAPPED`.

The reason text states that the ledger lacks a primary-metric mapping.
It does not state that the committed metric failed to reproduce.

`UNMAPPED` is not `FAIL`, `ERROR`, or `NOT_APPLICABLE`.

## Aggregation

If any applicable study is `UNMAPPED` and no applicable study is `FAIL`
or `ERROR`, H2 software integrity is `FAIL` and the H2 hypothesis label
is the inconclusive reserved label. H2 is not recorded as reproduced,
and it is not recorded as refuted.

If any applicable study is `FAIL` or `ERROR`, the frozen H2 rule still
applies.

The committed ledger run for this pull request recorded `UNMAPPED` count
0. The H1, H2, and H3 labels in `results.json` are unchanged by this
amendment.
