# P-EMO-060 push-pull versus net direction

Research-only synthetic benchmark for GENESIS X Chapters 55, 57, and 60.
Owner and final authority: Adrien D. Thomas.

This package asks whether keeping approach `P` and avoidance `Q` as two
signals predicts a frozen synthetic choice better than net direction
`D = P − Q`, a valence-arousal baseline, or context alone. It also
measures the synthetic cost of filling a missing value with `0` rather
than leaving it missing.

The worlds, seeds, learner, shuffle, and hypothesis rules are frozen in
`PREREGISTRATION.md`. Held-out numbers, when present, live in
`results.json`. Every held-out miss lives in `failures.jsonl`.

## Guardrails

* Lattice Law stays `HYPOTHESIS_UNDER_TEST`.
* `C = (O × A × B) × φ` stays `RETRACTED`.
* `src/`, `src/lattice_constants.ts`, Moral Autonomy and Bridge gates
  and weights, the `0.6` defaults, RSI, and
  `src/garvis/memory_lifecycle.py` are unchanged.
* The memory-lifecycle default that fills missing arousal with `0.0` is
  measured only.
* Not an AGI claim. Not an emotion-recognition claim.
* No consciousness claim. No physical-energy claim.
* Synthetic success means only that a structure is recoverable in the
  frozen synthetic worlds.

## Run

From the repository root, after the preregistration commit:

```
python -m research.push_pull_emotion.run --sanity-only
python -m research.push_pull_emotion.run
```

The runner uses the Python standard library only.
