# P-EMO-058 recursive emotional-memory ledger

Research-only synthetic study. Owner and final authority: Adrien D. Thomas.

The preregistration, manifest, harness, and `SHA256SUMS` were frozen in
commit `86072e19` before any held-out scoring. This note reports the
locked run in `results.json` and `SUMMARY.txt`. It does not rewrite the
preregistration.

Run from the repository root:

    python -m research.emotional_memory_ledger.run_harness \
        --out research/emotional_memory_ledger/results.json \
        --summary research/emotional_memory_ledger/SUMMARY.txt

## Outcomes

Held-out pool: 30 seeds × 240 trials. Tuning seeds were scored and were
not used for the H1 or H2 labels.

| Hypothesis | Outcome | Numbers |
|---|---|---|
| H1 | SUPPORTED | Post-drift mean `Brier(confirmations_only) − Brier(laplace)` = `0.0508037774`, 95% CI `[0.0340430886, 0.0674800552]`. Confirmations-only post-drift Brier `0.4422064931`. Laplace post-drift Brier `0.3914027157`. Margin `0.02`. |
| H2 | SUPPORTED | Null-world run VALID. Gaps versus context-only: confirmations-only `-0.1442112492`, laplace `-0.0056397334`, shuffled-states `-0.0055604734`. No arm beat context-only by more than `0.01`. |
| H3 | PASS | Recorded bit-identity of the seeded `O`/`A`/`B`/`C`/RSI stream, diffs `0`. Amendment A1.1 states that this implemented check is a determinism and isolation check. |
| H4 | PASS | After deletion or voiding correction of a context, the forecast returned to the prior `0.5` and live totals matched a ledger that never stored that context. Failures: `0`. |

Recovery time stayed null on every held-out drift seed for every arm.
The preregistered window rule was not met. That negative recovery result
is retained.

Held-out drift Brier, all trials: context-only `0.2596870362`,
confirmations-only `0.3367933937`, laplace `0.2610044774`,
shuffled-states `0.2645215998`.

Held-out null Brier: context-only `0.2129728679`, confirmations-only
`0.3571841171`, laplace `0.2186126013`, shuffled-states `0.2185333413`.

Post-run review notes are in `AMENDMENT.md`. They do not rewrite the
preregistration, the hash lock, or `results.json`.

Lattice Law stays `HYPOTHESIS_UNDER_TEST`. The scalar-multiplier form
stays RETRACTED.

Not an AGI claim. Not an emotion-recognition claim.
