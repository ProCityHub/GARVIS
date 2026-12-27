# Build 04 — Evidence-to-Memory Propagation Trace

**Origin:** Adrien D. Thomas | ProCityHub / GARVIS  
**Status:** implementation submitted for review; hosted CI pending  
**Scope:** one historical source record, exact-address retrieval, immutable prediction, non-destructive redirection, contradiction preservation.

## Mathematical and identity contract

The trace does not alter the canonical record address:

\[
K=(ID,V)
\]

Retrieval succeeds only for the exact address. A missing or malformed address returns `UNKNOWN`. Version acceptance is strict: `type(V) is int`; booleans and floats are not versions.

For the existing Lattice Law, when separately applicable, retain:

\[
\phi=(1+\sqrt5)/2,\quad \alpha=1/\phi,\quad \beta=1/\phi^2,\quad \alpha+\beta=1
\]
\[
C_t=O_t\cdot A_t^\alpha\cdot B_t^\beta
\]

Build 04 does not manufacture O/A/B values or use the Lattice Law to score this record. SHA-256 is an integrity comparison only, not a truth test.

## One source record

The integration test uses the repository's historical Run 005 prediction and observation excerpts, preserved in:

- `prime-directory/EVIDENCE/run006_predictions.json` — source blob `a8e2251b6c4fcc5006c60f9abd35968270c20304`
- `prime-directory/EVIDENCE/run006_observations.json` — source blob `2218566afe5550c6af9ccf77342e5a464d0c0fba`

Record address: `RUN005-FIXED-STATE-ROUNDING-001@1`.

The prediction excerpt is frozen as supplied: “binary64 rel 1e-15 throughout, exact fixed states”. The observation excerpt preserves the recorded `2→1.9999999999999998` rounding. The trace records the exact-state/rounding discrepancy as an unresolved contradiction; it does not rewrite the prediction or claim the historical result was newly rerun.

## Propagation order

1. `RAW_PRE`: source pointers to the two historical evidence files.
2. `PREDICT`: immutable prediction excerpt, hashed before filing.
3. `ACT`: file metadata through existing `MMARecordIndex`; propose and explicitly complete redirection through existing `research_routing`.
4. `RAW_POST`: preserved observation bytes.
5. `DIFF`: exact-state prediction compared with recorded floating-point rounding.
6. `VERIFY`: retrieve exact `(ID,V)`, verify record integrity, compare raw bytes and SHA-256, and confirm completed route.
7. `LEARN`: no correction to prediction; contradiction remains preserved for review.

Redirection destination: `docs/research/PROPAGATION_CORRECTION_LEDGER.md`.

## Boundary with PR #226

PR #226 (`research/mma-payload-filing-persistence-20261227`, head `73df3b090fde636e3363196bbd0d1679bb5d89d7`) is unmerged and is not a dependency of this PR. Its JSONL raw-payload persistence is not duplicated here. This Build 04 adapter uses the already-present `MMARecordIndex` and `research_routing` contracts and keeps its one-trace raw-byte fixture in memory for integration verification. Durable raw-payload filing remains dependent on the separate PR #226 review/merge.

## Verification limits

The tests verify the selected historical excerpts, exact address behavior, strict version typing, duplicate rejection, raw-byte/hash equality, route completion, and contradiction preservation. They do not rerun the historical experiment, prove the underlying mathematical claim, or establish AGI/consciousness.
