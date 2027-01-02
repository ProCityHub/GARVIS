# P-LIM-052 amendment 2027-01-01

This note is an additive correction. It does not rewrite
`PREREGISTRATION.md` or `AMENDMENT_2026-12-30.md`. The frozen protocol
text stays as committed in `9857eb5e`.

## Runner filename `run.py`

The frozen H2 text lists six runner filenames that existed when the
protocol was written: `run_experiment.py`, `run_ablation.py`,
`run_benchmark.py`, `run_transfer.py`, `run_curve.py`, and
`run_harness.py`.

A later study, `push_pull_emotion`, commits `results.json` and a
deterministic runner named `run.py`. That filename is a deterministic
runner for this ledger. It is added to the runner list used by the
scan.

A study that commits `results.json` and `run.py` is therefore
applicable to H2. If this ledger has no primary-metric mapping for
that study, reproduce status is `UNMAPPED`, as defined in
`AMENDMENT_2026-12-30.md`. The reason text does not state that the
study lacks `results.json` or a deterministic runner.

An unreadable or invalid `results.json` in such a study is `FAIL`.

## Aggregation

The aggregation rule in `AMENDMENT_2026-12-30.md` still applies. If
any applicable study is `UNMAPPED` and no applicable study is `FAIL`
or `ERROR`, H2 software integrity is `FAIL` and the H2 hypothesis
label is the inconclusive reserved label.

This amendment does not add a primary-metric mapping for
`push_pull_emotion`. Mapping that study would be a later additive
protocol change, after a frozen extraction rule is written.
