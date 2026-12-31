# P-EMO-060 push-pull versus net direction

Research-only synthetic benchmark for GENESIS X Chapters 55, 57, and 60.
Owner and final authority: Adrien D. Thomas.

This package asks whether keeping approach `P` and avoidance `Q` as two
signals predicts a frozen synthetic choice better than net direction
`D = P − Q`, a valence-arousal baseline, or context alone. It also
measures the synthetic cost of filling a missing value with `0` rather
than leaving it missing.

The worlds, seeds, learner, shuffle, and hypothesis rules are frozen in
`PREREGISTRATION.md`. Held-out numbers live in `results.json`. Every
held-out miss lives in `failures.jsonl`.

## Guardrails

* Lattice Law stays `HYPOTHESIS_UNDER_TEST`.
* `C = (O × A × B) × φ` stays `RETRACTED`.
* `src/`, `src/lattice_constants.ts`, Moral Autonomy and Bridge gates
  and weights, the `0.6` defaults, RSI, and
  `src/garvis/memory_lifecycle.py` are unchanged.
* The memory-lifecycle default that fills missing arousal with `0.0` is
  measured only. The committed run read that default as `0.0`.
* Not an AGI claim. Not an emotion-recognition claim.
* No consciousness claim. No physical-energy claim.
* Synthetic success means only that a structure is recoverable in the
  frozen synthetic worlds.

## Held-out outcomes

Protocol integrity: PASS. Sanity: PASS. Shuffled null invalid: false.

Numbers below are copied from `results.json`. Contrasts are paired
bootstrap 95% intervals on 6,600 held-out MCAR rows, except H4, which
uses the MNAR pool.

* H1 SUPPORTED. W_H MCAR `log_loss(d_only) - log_loss(push_pull)` mean
  `0.1007`, CI `[0.0907, 0.1096]`. Push-pull log-loss `0.6314`; D-only
  `0.7322`.
* H2 SUPPORTED. W_D MCAR same contrast mean `-0.0444`, CI
  `[-0.0520, -0.0369]`. The interval favours D-only. Push-pull did not
  beat D-only.
* H3 SUPPORTED. W_ctx MCAR emotion-minus-context log-loss intervals all
  lie above `0`: valence-arousal `[0.0043, 0.0062]`, D-only
  `[0.0015, 0.0026]`, push-pull `[0.0040, 0.0058]`, shuffled
  `[0.0055, 0.0073]`. No emotion arm beat context-only.
* H4 NOT_SUPPORTED. MNAR primary `ECE(impute0) - ECE(missing-as-missing)`
  mean `-0.0496`, CI `[-0.0558, -0.0406]`. Matched-set mean `-0.0350`,
  CI `[-0.0409, -0.0260]`. Impute0 ECE `0.0832`. The primary contrast
  uses missing-as-missing committed-row ECE `0.1328`. The all-row
  missing-as-missing ECE in `results.json` is `0.1065`. Missing-as-missing
  abstention rate `0.2060`, selective accuracy `0.8100`,
  coverage-adjusted accuracy `0.6431`. Impute0 coverage-adjusted
  accuracy `0.6736`.

The shuffled arm on W_H MCAR had log-loss `0.9869`, against intact
push-pull `0.6314` and context-only `0.9747`.

## Post-hoc review notes

These notes do not rewrite `results.json` or `failures.jsonl`. The
hashed harness that produced those files is unchanged. H1–H4 labels
stay as committed.

* Primary H4 ECE uses every impute0 row and only committed
  missing-as-missing rows. The committed primary interval resampled
  those two sets independently and lies entirely below `0`. The
  preregistration asked for paired row resampling. No paired primary
  interval is reported. The matched-set interval was paired and lies
  entirely below `0`. The protocol-compliant H4 label is unknown until
  a paired primary interval is calculated. The committed label stays
  NOT_SUPPORTED.
* Shuffled-arm failure records stored the original row's `miss_p` and
  `miss_q`. The shuffled arm scored the permuted pair, so those flags
  can disagree with the inputs that produced the prediction. Scores
  and hypothesis labels do not use those flags.

## Run

From the repository root:

```
python -m research.push_pull_emotion.run --sanity-only
python -m research.push_pull_emotion.run
```

The runner uses the Python standard library only.
