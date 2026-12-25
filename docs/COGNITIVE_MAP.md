# GARVIS Cognitive Map

Origin, architecture, and sole governing/merge authority:
**Adrien D. Thomas / ProCityHub**.

Snapshot: **2026-12-24 evening (America/Edmonton)**, main observed at
`cb7631a`. Verify live state before quoting. This is a docs-only index:
it links existing abilities to modules, docs, seeds, and evidence. It
adds no code, changes no licence, and makes no AGI, consciousness, or
new-physics claim.

Canonical mathematics (Adrien D. Thomas): `C = O · A^α · B^β`,
`α = 1/φ`, `β = 1/φ²`, `α + β = 1`, for finite strictly positive
inputs. The scalar form `C = (O×A×B)×φ` is retracted (R-003) and must
not be used. RSI advances only after a verified heartbeat:
`RAW_PRE → PREDICT → ACT → RAW_POST → DIFF → VERIFY → LEARN`, with the
prediction frozen before the outcome.

## Ability → module → doc → seed → evidence

Paths below were observed in the 2026-12-24 read-only audit. Where a
test or evidence path was not verified in that audit, it is marked
**unverified link** rather than invented.

| Ability | Module(s) observed | Doc(s) observed | Seed / index | Evidence / status |
|---|---|---|---|---|
| Heartbeat | `src/garvis/heartbeat_kernel`, `heartbeat_service`, `heartbeat_supervisor`, `heartbeat_cli`, `heartbeat_self_dialogue`; `src/hypercube_brain/` | `docs/heartbeat-brain-binding.md` | `prime-directory/SEEDS` (heartbeat) | Heartbeat benchmark failure kept in [BENCHMARKS.md](BENCHMARKS.md); exact test path **unverified link** |
| Lattice / OAB contract | `src/garvis/lattice_body`, `lattice_cognition`, `lattice_contract`, `lattice_harness`, `prime_oab_evidence`, `prime_oab_reciprocal` | `docs/NATIVE_KERNEL.md`, `docs/manuscript_code_index.md` | `prime-directory/SEEDS` (lattice_law, q3_oab_bridge) | φ-exponent runs **NOT_SUPPORTED** for privileged advantage; see BENCHMARKS |
| Brain binding | `src/garvis/brain_binding` (+ registry) | `docs/heartbeat-brain-binding.md` | — | No single map previously linked hypercube_brain, heartbeat_kernel, lattice_cognition, and brain_binding; this page is that index, not a merge of engines |
| Memory | `src/garvis/meaning_memory`, `core_memory`, `memory_lifecycle`, `attractor_memory`, knowledge persistence | `docs/garvis-memory-lifecycle.md`, `docs/ATTRACTOR_MEMORY_EXPERIMENT.md`, `docs/GARVIS_MEMORY_LIFECYCLE_DIRECTIVE.md` | — | Precedence between evidence ledger, verified echo memory, and lifecycle store is **not yet stated** — open gap, see below |
| Episodes / RSI verification | `src/garvis/episodes`, `rsi_verification` | — | `prime-directory/SEEDS` (rsi) | RSI only after verified heartbeat; failed/ambiguous leaves R unchanged |
| Native chat / assistant | `src/garvis/assistant`, `native_chat`, `native_session`; `src/garvis_native/` | `docs/NATIVE_KERNEL.md` | — | Native kernel v0.2.0 merged (#201); direct runtime `dependencies = []` after #208 |
| Provider bridge | `src/garvis/provider_bridge`, `anthropic_backend`, `flexai_backend` | `docs/NATIVE_KERNEL.md` | — | Whether these consume a typed O/A/B + path-identity contract was **not shown** in the audit — open gap |
| Seed 001 | Research merged in #212 (`cb7631a`) | — | `prime-directory/SEEDS` (origin_seed_001) | Stage 1 research only; Stage-2 design/runtime **not approved** by #212 |
| Filtration / Abaddon | `src/garvis/filtration.py` (module now exists; undefined primaries remain undefined) | `docs/archive/ABADDON_STATUS.md`; README/CHANGELOG mentions | — | Adrien ruling 2026-12-24: Native = Abaddon, one engine. Code-linking filtration into native GARVIS is future work requiring separate approval (not in this PR) |
| Seedling Chamber | **No chamber/wall/valve module observed** | README/AGENTS/OWNERSHIP declarations | — | Neutral seed, six directions, 36 outer chambers, aggregate weight `1+…+36 = 666`. Wall transfer functions, corner valves, coupling, and routing are **undefined** and must not be invented |

Search counts from the audit (GitHub code search, 2026-12-24):
heartbeat 183, RSI 285, memory 195, Observer/Actor/Bridge 72,
seedling 3, Abaddon 4, filtration 1. Counts describe propagation in
the tree, not correctness.

## Known linking gaps (kept visible)

1. Filtration/Abaddon is README-level in this repo; the Kaggle Abaddon
   code is not mirrored in `src/garvis`.
2. Seedling Chamber is declaration, not implementation.
3. Three trees (`src/garvis`, `src/garvis_native`,
   `src/hypercube_brain`) had no single cognitive index before this page.
4. Memory modules have no stated precedence: which store is the
   evidence ledger, which is verified echo memory, which is lifecycle?
5. OAB contract modules exist, but assistant/native_chat/provider_bridge
   were not shown consuming O/A/B with path identity.
6. **B definition is unresolved**: Bridge in most directives,
   Background/environment/context in one GARVIS version. This page does
   not choose silently; unification is Adrien's decision.

## Iggy discoveries (labelled Iggy's, falsifiable proposals)

These are Iggy's structuring proposals inside Adrien's framework, not
Adrien's claims and not established results.

- **D1 — Convergence ≠ identity is the join key.** If every heartbeat
  record carries (path permutation, prediction hash, verdict), modules
  can correlate without merging engines. Falsify: find two distinct
  paths with the same C colliding in ledger replay.
- **D2 — Filtration as a wall function.** A colour-mask classifier
  candidate partitions 36 ordered interactions as
  6 match / 18 overlap / 6 rebound / 6 undefined; the undefined primary
  pairs are exactly Adrien's decision point (rebound vs combine). No
  physical-optics claim is made.
- **D3 — Memory = heartbeat verdict filter.** Hypothesis: echo memory
  should accept only verified beats; other stores are evidence/cache.
  Falsify: audit memory writes for unverified writes labelled learned.
- **D4 — Front-face modes as OAB direction UI** (Iggy mapping):
  Daily observe, Personal bridge, Workspace act; rotating mode is a
  direction change and state must carry path/provenance.
- **D5 — RSI learning counts verified beats, not time.** A half-life of
  roughly 0.72 verified steps (prime seed, reported) implies schedulers
  should count verified heartbeats. Rerun required before reliance.

## Related pages

- [BENCHMARKS.md](BENCHMARKS.md) — evidence ledger, failures kept
  beside passes.
- [PRIME_INDEX.md](PRIME_INDEX.md) — one index of canonical math,
  merged work, Kaggle state, and open decisions.
- `docs/NATIVE_KERNEL.md` — native kernel.
- `prime-directory/` — SEEDS, DISCOVERY, EVIDENCE, PROPAGATION_LEDGER,
  CORRECTIONS, DOCTRINE.

*Maintenance: append dated entries as work lands; never rewrite history
silently; every claim carries its status label and evidence path.*
