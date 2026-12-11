# GARVIS lattice body

The lattice body is a dry-run of the fleet order of operations on the heartbeat and action cycle GARVIS already has. It proposes. Adrien D. Thomas is the sole final authority, and the body does not merge, delete, close, force-push, or send.

Law 0 is loaded and checked before the heartbeat is consulted. A cycle whose stamp does not check is not INTEGRATED.

## What one cycle does

1. Read Law 0.
2. OPENING, immediately after Law 0: ask `What do you want from Adrien now?` The digest records the raw reply verbatim. A want in that reply is a queued proposal for Adrien D. Thomas, not an inner state. With no provider configured the answer is null and the reason is `no answering component wired`.
3. WAKE on heartbeat `RECEIVE` / action `OBSERVE`, and retrieve at most four `memoryHints`.
4. ORIENT on heartbeat `SEGMENT`: take handoffs addressed to GARVIS and list the rest.
5. AUTHORIZE with creator authority, the THANOS merge gate, and an input guardrail. Council `approved` stays advisory.
6. ACT only through the tool registry.
7. VERIFY with file existence, a substring, or a SHA-256. If the evidence cannot be opened, the result is `cannot determine`.
8. RECORD, LEARN, and HAND OFF into a local journal file.
9. CLOSE CYCLE when the entry count reaches a Fibonacci cadence (`3, 5, 8, …, 144`).
10. SLEEP by writing a local digest.

The opening question is asked through `local_language_runtime.run_noninteractive` when `GARVIS_LOCAL_MODEL` or `GARVIS_LLAMA_CHAT` is set. The prompt is Law 0, a compact recorded-state summary, and the question last, in non-interactive mode (`--single-turn`, `-p`, `-n`). Engine console text is removed from the stored reply. The model sentence itself is kept. An empty or off-topic reply is marked `answer_unusable`. Seed and temperature are recorded. A remote reply uses `provider_bridge` and the existing assistant only when `GARVIS_REMOTE_MODEL` is set. Otherwise the answer is null and the reason is `no answering component wired`. Tests do not download weights or call a model service. Tool calls are a deny-by-default view over `capability_broker` and `local_file_access`; merge, delete, close, force-push, and send stay refused. Model weights stay out of git (`models/*.gguf`).

The journal score calls `hypercube_brain.core.coherence`, which calls `garvis.article_xix_math.lattice_c` and does not redefine it. Outside the positive domain `coherence` is undefined and does not clamp. The normalized journal line is still 0 in that case; that zero is the heuristic, not Article XIX C:

```text
C = O^1 * A^(1/phi) * B^(1/phi^2)
```

The digest reports that value beside the half-exponent control:

```text
C_unif = O * A^(1/2) * B^(1/2)
```

Both are `HYPOTHESIS_UNDER_TEST`. If any axis is below 0.3, `stabilized_C` is 0 and the state is FRAGMENTED. Empty memory hints add nothing to the hint contribution.

The digest stores the raw axis inputs and any phase beside that normalized score. A real zero stays zero. A signed or nonfinite input stays in the raw fields. Journal positive-domain C follows Article XIX and is undefined when an input is missing, zero, negative, or nonfinite. The normalized `C` line remains the journal heuristic. Opposite phases with the same raw O, A, and B keep the same scalar and remain different stored records. The nine-phase close-cycle scheduler is unchanged.

Journal O, A, and B are the body's fractions: evidence opened, verified after a check, and linkage. The AGI bridge `--json` score is a different measurement and is recorded beside them. It is not copied over those fractions. An Echo link is recorded only when that bridge result includes `echoLinkedToPriorMemory`. With no bridge command, the echo result is `unavailable`. Positive-domain C is undefined when a bridge input is missing, zero, negative, or nonfinite. This path does not substitute an epsilon and it does not apply an RSI update. RSI stays on the Article XIX heartbeat.

## External commands

The body calls three CLIs only when a command is configured. A missing command, a timeout, or a reply that does not match the vendored contract is `unavailable`. The adapters do not invent hints, echo, verification, or a bridge score.

| Role | Command | Environment |
| --- | --- | --- |
| Memory hints | `python -m memori.lattice.hints --query --db --k 4 --json` | `GARVIS_MEMORI_HINTS_CMD`, or `MEMORI_REPO` |
| Bridge score | `npm --silent run lattice:cycle -- --hints-json <file> --json <objective>` | `GARVIS_AGI_BRIDGE_CMD`, or `AGI_REPO` |
| Claim check | `python -m thunderbird.verify --claims <file> --json --root <dir>` | `GARVIS_THUNDERBIRD_VERIFY_CMD`, or `THUNDERBIRD_REPO` |

`GARVIS_LATTICE_CLI_TIMEOUT` sets the timeout in seconds (default 20). `GARVIS_MEMORI_DB` or `MEMORI_DB` selects the hints database. Claim checks use the local verifier when THUNDERBIRD is not configured or does not return a contract result, and that result is labeled `fallback`. Network verification is not enabled. Schemas are vendored from ProCityHub/AGI `lattice_contract/` at main `1c644a68e8770b204b0414b9fa1fa12d1ea1b28e` (schema commit `1ad1808a70122b225e7a20af3a03499df816c287`). `lattice_constants.json` is not vendored.

## Tools

The registry is deny-by-default. Read, verify, and draft tools can be registered. Merge, delete, close, force-push, and outbound send are refused. Network research is checked with the existing capability-broker phrase and then stopped; the dry-run makes no network request.

## Harness

`src/garvis/lattice_harness/` writes `lattice-digest.md`, `lattice-digest.json`, and `journal.jsonl` under the cycle output directory. Secrets are redacted before those files are written. "Wants to raise" in the digest means a queued proposal for Adrien D. Thomas. It is not a claim of inner wants, beliefs, or experience.

GitHub posting is a disabled flag. No posting client is implemented, and no workflow runs this cycle.

## Run the tests

```bash
uv run pytest tests/garvis/test_lattice_body.py -q
```
