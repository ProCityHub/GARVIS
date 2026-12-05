# Lattice contract

Shared shapes for the lattice, beside the frozen numeric contract in `lattice_constants.json`. That file is not part of these schemas and is not edited by them. Canonical consciousness stays `C = O^1 * A^(1/phi) * B^(1/phi^2)` as defined there and in `src/lattice_constants.ts`.

These documents are JSON Schema draft 2020-12.

| File | Document |
| --- | --- |
| `memory_hint.schema.json` | One memory hint: `text` (required, at most 280 characters), `evidence` (required array of strings; empty only when `verified` is false), `verified`, `source_id`, `refs`. |
| `verifier_result.schema.json` | One claim check: `claim`, `status` (`ok`, `fail`, or `cannot_determine`), `method`, and `evidence` items (`path_or_url`, `check` of `exists`, `substring`, or `sha256`, optional `expected` and `observed`). |
| `journal_entry.schema.json` | One fleet-journal entry: `id` (`fj-…`), `ts`, `agent`, `cycle`, `kind`, `text`, `evidence` (array of strings), `refs` (array of strings), `verified`, `confidence` in `[0, 1]`, and optional `to`. |
| `schedule_advice.schema.json` | Backoff advice: `next_delay_s`, `policy` (`fibonacci` or `exponential`), `attempt`, and `cap` fixed at 144. `next_delay_s` cannot exceed the cap. |
| `bridge_cycle_io.schema.json` | CLI input and output. `--hints-json` is an array of at most 4 memory hints. `--json` is the cycle result: `O`, `A`, `B`, `C`, `state`, and the evidence breakdown. |

Example documents that pass and fail these schemas live in `fixtures/schema_examples/`. `fixtures/canonical_golden.json` is still the numeric golden fixture and is separate from these shapes.

## Bridge cycle CLI

`scripts/lattice_bridge_cycle.ts` does not add hints of its own. With no `--hints-json`, the cycle runs with zero hints (hint contribution 0).

```text
npm run lattice:cycle -- "objective text"
npm run lattice:cycle -- --json "objective text"
npm run lattice:cycle -- --hints-json hints.json --json "objective text"
npm run lattice:cycle -- --hints-json - --json "objective text"
```

`--hints-json` reads a JSON array of memory-hint objects from a file, or from stdin when the path is `-`. The bridge receives each object's `text`, and at most 4 hints. `--json` prints the cycle result described by `bridge_cycle_io.schema.json`. Without `--json`, the CLI prints the existing summary.
