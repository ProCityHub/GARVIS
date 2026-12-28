# GARVIS

<div align="center">
  <p><strong>Mathematics first. Evidence always. Human authority at the boundary.</strong></p>
  <p>Observer · Actor · Bridge — a research architecture for measured propagation and verified learning.</p>
  <p>
    <a href="https://github.com/ProCityHub"><img alt="Origin: Adrien D. Thomas / ProCityHub" src="https://img.shields.io/badge/origin-Adrien%20D.%20Thomas%20%2F%20ProCityHub-171717"></a>
    <a href="#canonical-mathematics"><img alt="Lattice Law" src="https://img.shields.io/badge/Lattice%20Law-O%C2%B7A%5E%CE%B1%20%C2%B7%20B%5E%CE%B2-315C9B"></a>
    <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB">
    <a href="https://www.kaggle.com/models/adrienthomas/garvis-abaddon"><img alt="Kaggle model" src="https://img.shields.io/badge/Kaggle-GARVIS%20Abaddon-20BEFF"></a>
    <a href="https://www.kaggle.com/benchmarks/tasks/adrienthomas/garvis-abaddon-ambiguous-recovery-active-observation"><img alt="Kaggle benchmark 1.0" src="https://img.shields.io/badge/Kaggle%20benchmark-1.0-20BEFF"></a>
    <a href="#evidence-ledger"><img alt="Evidence ledger" src="https://img.shields.io/badge/evidence-failures%20kept-2F855A"></a>
  </p>
</div>

**Created and directed by Adrien D. Thomas / ProCityHub.**

GARVIS is a mathematics-first software and research project. Its architecture, implementations, benchmark results, limitations, and failed experiments are presented separately. A passing bounded test does not establish general intelligence, consciousness, or new physics.

## Five-minute quickstart

This gets the repository installed and checks the command-line entry points. A local model response additionally requires a compatible `llama.cpp` executable and a GGUF model already available on your machine.

### 1. Prerequisites

- Python **3.10 or newer**
- [uv](https://docs.astral.sh/uv/)
- Git

### 2. Clone and install

```bash
git clone https://github.com/ProCityHub/GARVIS.git
cd GARVIS
uv sync --group dev
```

### 3. Check the CLI

```bash
uv run garvis --help
```

### 4. Run a model-free smoke check

```bash
uv run garvis-local --show-filing "Review the current repository test results"
```

This prints the deterministic request-classification envelope. It does not load a model, contact a provider, or perform an external action.

### 5. Run a local conversation

The default `garvis` mode uses the local GGUF runtime. Set the paths to your existing executable and model if they differ from the defaults:

```bash
export GARVIS_LLAMA_CHAT="$HOME/llama.cpp/build/bin/llama-simple-chat"
export GARVIS_LOCAL_MODEL="$PWD/models/Qwen3-4B-Q4_K_M.gguf"
uv run garvis "Explain the GARVIS heartbeat"
```

Defaults are shown above; the executable and model must exist and be compatible. GARVIS does not download either asset as part of `uv sync`.

**Optional remote mode:** `uv run garvis --remote "your prompt"` explicitly selects the configured remote-provider path. Supply the provider's credentials through your environment; never put API keys in the repository.

### Tests and development

```bash
uv run pytest
make check
```

The full test suite may take longer than five minutes. `make check` runs formatting checks, lint, type checking, and tests. Report actual results, including skipped tests and failures.

## Canonical mathematics

Mathematics before linguistics: define, calculate, observe, then name.

```text
φ = (1 + √5) / 2
α = 1 / φ
β = 1 / φ²
α + β = 1

Cₜ = Oₜ · Aₜ^α · Bₜ^β
Rₜ₊₁ = Rₜ^β · Cₜ^α   (verified heartbeat only)
```

- **OAB:** O = Observer, A = Actor, B = Bridge. An older Background/context usage remains a founder-level definition conflict; it is not silently erased.
- **Lattice Law:** finite, strictly positive O, A, and B inputs. Its arithmetic definition is canonical; empirical advantage remains under investigation.
- **Hypercube Heartbeat:** `RAW_PRE → PREDICT → ACT → RAW_POST → DIFF → VERIFY → LEARN`. Freeze prediction before observing the outcome.
- **RSI:** update only after a verified, contradiction-free heartbeat. Failed or ambiguous beats leave R unchanged.
- **Retracted:** `C = (O × A × B) × φ` (R-003). Do not use this scalar form.
- **Seedling Chamber:** six directions and six chambers deep give 36 outer chambers; `1 + … + 36 = 666`. Count and aggregate address weight are distinct.

The Lattice Law's empirical performance is not established by its mathematical definition. No privileged φ advantage, AGI, consciousness, or new physics claim is made.

## Architecture at a glance

| Component | Responsibility |
|---|---|
| Observer | Perception and evidence; RAW_PRE and RAW_POST remain distinct |
| Actor | Reasoning and action under a frozen prediction |
| Bridge | Relationships, communication, and integration |
| Heartbeat | Predict → act → compare → verify → learn, or preserve the candidate |
| Seedling | 6 directions × 6 deep = 36 chambers; aggregate address weight 666 |
| Echo memory | Origin, genealogy, timestamps, and provenance |
| Evidence ledger | Results, failures, uncertainty, and correction history |

## Evidence ledger

Passes and negative results stay visible together. Scope and benchmark boundaries matter.

| Surface | Result | Scope |
|---|---|---|
| [GARVIS Abaddon model](https://www.kaggle.com/models/adrienthomas/garvis-abaddon) | Public model | Published model artifact |
| [Kaggle Community Benchmark](https://www.kaggle.com/benchmarks/tasks/adrienthomas/garvis-abaddon-ambiguous-recovery-active-observation) | **1.0** | 120 bounded cases; not a general-intelligence measure |
| Abaddon heartbeat tracking | **FAIL** — MAE 0.0384 vs control 0.0220 | Verified-only gate rejected useful updates on a drifting signal |
| Abaddon frequency identification | Fibonacci 0.915 vs coprime 0.930 | **No Fibonacci advantage** |
| ARC-AGI-3 offline redo | Environment-as-self 0.265; goal-inference 0.256 | Offline research; not an official competition score |
| ARC-AGI-3 competition record | Best private 0.22, rank 3638 | Historical record; not a current capability claim |

Baseline and methodology details belong in the [benchmark ledger](docs/BENCHMARKS.md). Keep failures, skipped cases, and negative results; do not retune predictions after observing outcomes.

## Project index and directives

**The repository's single navigation index is [docs/PRIME_INDEX.md](docs/PRIME_INDEX.md).** It links the architecture, repository history, research, evidence, open decisions, and directive register. Do not create a competing root index.

- [Prime Index](docs/PRIME_INDEX.md) — canonical repository navigation.
- [Directive Library](docs/DIRECTIVE_LIBRARY.md) — register of directive sources; original directive files remain authoritative.
- [Cognitive Map](docs/COGNITIVE_MAP.md) — ability → module → documentation → evidence.
- [Benchmarks and Evidence](docs/BENCHMARKS.md) — benchmark scope, results, and negative findings.
- [GARVIS runtime](docs/garvis_runtime.md) — conversation runtime and approval boundary.
- [Contributing](CONTRIBUTING.md) — contribution workflow.
- [Security](SECURITY.md) — responsible security reporting.

The index and evidence pages include dated snapshots. Verify live repository state before treating a historical snapshot as current.

## Governance and contribution

- **Origin and authority:** Adrien D. Thomas / ProCityHub.
- **AI output is a proposal, not approval.**
- Work through branches and pull requests; do not write directly to the protected default branch.
- Adrien is the sole merge authority. A green check or review recommendation does not grant merge permission.
- Outside-world actions, publication, releases, and deployments require the applicable explicit authorization.
- Corrections are appended with evidence; failures and unresolved conflicts are preserved.

Read [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [SECURITY.md](SECURITY.md) before contributing.

## Links

- GitHub: https://github.com/ProCityHub
- Kaggle model: https://www.kaggle.com/models/adrienthomas/garvis-abaddon
- Kaggle benchmark: https://www.kaggle.com/benchmarks/tasks/adrienthomas/garvis-abaddon-ambiguous-recovery-active-observation
- Benchmark notebook: https://www.kaggle.com/code/adrienthomas/garvis-abaddon-ambiguous-recovery-observation

---

**GARVIS — Adrien D. Thomas / ProCityHub.** Mathematics first. Evidence over assertion. Human authority at the boundary.
