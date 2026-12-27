# DIR-GARVIS-0001.05 — Evidence and Verification

Status: PROPOSED (2026-12-27). Parent: `docs/directives/MASTER_DIRECTIVE.md` (DIR-GARVIS-0001). Dependencies: 03 Mathematics and Research, 04 Addressing and Retrieval (`docs/directives/04_ADDRESSING_RETRIEVAL.md`). This subdirective defines the evidence lifecycle and verification contract. It consumes the addressing contract of 04; it does not duplicate it. It introduces no new mathematics and does not change the Lattice Law.

## 1. Frozen prediction

- Record the prediction, its confidence, and its timestamp before execution or checking.
- A frozen prediction is never edited after checking. Score it exactly as written.
- A later correction is a new record appended to history, not a rewrite of the prediction.

## 2. Evidence preservation

- Retain RAW_PRE (state before the action) and RAW_POST (state after the action) separately.
- Preserve source outputs, timestamps, and failures independently. A failed or ambiguous result remains visible; it is never silently deleted or replaced by a later success.
- Contradictory receipts are both preserved. An unresolved contradiction is marked `UNKNOWN`, not resolved by preference.

## 3. Comparison

- DIFF records the observed change between RAW_PRE and RAW_POST against the frozen prediction.
- DIFF describes what changed; it does not rewrite what was predicted.

## 4. Verification states

Every checked claim ends in exactly one state:

- `PASS` — evidence supports the claim as stated.
- `FAIL` — evidence contradicts the claim as stated.
- `AMBIGUOUS` — evidence exists but does not settle the claim.
- `NOT_PERFORMED` — the check was not run.
- `NOT_SUPPORTED` — the available method cannot test the claim.

No state is promoted to `PASS` without evidence. A missing check stage forces check status `INCOMPLETE`.

## 5. Scoring

- Scores use an explicit numerator and denominator (n/N) with the scoring criteria stated before checking.
- The denominator and criteria are not changed after results are known.
- Component scores and item scores are reported separately; they are not combined into a single number that hides a failure.

## 6. Knowledge states

Distinguish, in order of strength: candidate, observed, retrieved, applied, verified. Candidate knowledge is not promoted to verified knowledge without evidence. Stored, retrieved, and applied follow 04.

## 7. AEL/D13 receipt

Each completed cycle records: address, frozen prediction, discovery, definition, filing, redirection, receipt, UNKNOWN, and check status. Checks run in order: discovery, definition, filing, redirection. Science before definition; UNKNOWN is never invented.

## 8. RSI boundary

State updates only after a verified heartbeat free of unresolved contradictions. Otherwise the prior state is preserved unchanged (R_t+1 = R_t). An unresolved contradiction blocks promotion; it does not erase history. A contradiction resolved by evidence is preserved as history and no longer blocks update.

## 9. Exclusions

No automatic promotion of hypotheses, no new memory authority, no change to other directives or to canonical mathematics. Unverified fields remain `UNKNOWN`.
