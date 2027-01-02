# P-EMO-058 amendment A1

Owner and final authority: Adrien D. Thomas (ProCityHub/GARVIS).

This amendment is append-only. It does not rewrite `PREREGISTRATION.md`,
`manifest.json`, `SHA256SUMS`, the hash-locked harness, `results.json`,
or `SUMMARY.txt`. The locked run and its recorded labels stay as
committed in `f7c579c5`.

## A1.1  H3 claim strength

The recorded H3 software check is PASS, with `n_diffs = 0`. That record
is retained.

The implemented check draws the `O`/`A`/`B` stream from its own seeded
generator, runs a separate ledger, then draws the same stream again.
`lattice_c` and `rsi_transition` are pure. The ledger does not feed the
stream. A PASS therefore shows that the seeded stream and the Article
XIX calls are deterministic while the ledger runs beside them. It does
not, by itself, prove that a ledger wired into `O`, `A`, `B`, `C`, or
RSI would leave those values unchanged. Import isolation is separately
checked by the AST tests: only `run_harness.py` imports
`garvis.article_xix_math`, and nothing under `src/` imports this
package.

The preregistration text is unchanged. Later readers should treat the
recorded H3 PASS as that determinism and isolation check.

## A1.2  Returned ledger records share nested bodies

`RecursiveLedger._append` returns `dict(record)`. That copies the outer
mapping only. The nested `body` object is the stored body. A caller that
mutates a returned body mutates stored history. The committed harness
does not mutate returned bodies. The locked H1–H4 numbers do not depend
on such a mutation. The hash-locked `ledger.py` is not rewritten here.

## A1.3  Null-world unrecovered seed counts

In `results.json`, every null-world arm reports `unrecovered_seeds = 30`
on the held-out split and `10` on the tuning split. Recovery time is
defined only after drift. Those null-world counts mean the recovery
window was not evaluated. They are not failed recoveries.

The drift-world counts remain the recovery result: every held-out drift
seed stayed unrecovered for every arm. That negative result is retained
verbatim.

## A1.4  Hash-lock PASS on the documented run path

The committed results were produced by
`python -m research.emotional_memory_ledger.run_harness`, which calls
`run()`. `run()` verifies `SHA256SUMS` before scoring. Direct calls to
`build_report()` skip that verification and still write
`software_checks.hash_lock = "PASS"`. The locked report's PASS applies
to the CLI path that wrote `results.json`.

## A1.6  Outcome seal accepts any non-empty digest

`HiddenOutcome.reveal` rejects an empty digest and otherwise returns the
sealed outcome. It does not check that the digest belongs to a frozen
prediction for that trial. Unrelated non-empty text can therefore open
the seal if a caller supplies it.

The committed scoring path freezes `PREDICT` first and passes that
record's `sha256` into `reveal`. The locked H1–H4 numbers do not depend
on an unbound reveal. `worlds.py` is hash-locked with the
preregistration and is not rewritten here.

## A1.7  What this amendment does not change

H1 remains the recorded held-out label and numbers. H2 remains VALID.
H4 remains PASS. Recovery time remains null on every held-out drift
seed. Lattice Law stays `HYPOTHESIS_UNDER_TEST`. The scalar-multiplier
form stays RETRACTED.

Not an AGI claim. Not an emotion-recognition claim.
