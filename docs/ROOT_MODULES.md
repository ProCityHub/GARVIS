# Root module homes

Inventory taken 2026-12-28 from `main` after PR #266 merged as `2ba0a99`.
Sixteen Python modules live at the repository root. None is moved by this
document: a silent move would break imports, numbered-artefact references,
and evidence that names these files exactly. Each module therefore has an
explicit stay-at-root home until its own migration pull request lands.

## Migration rule (applies to every row)

1. One module per pull request; no batch moves.
2. Before moving, search the repository for imports and textual references
   to the exact module name, and check `FROZEN_FILES.txt` and
   `GOVERNED_FILES.txt`.
3. Land the new home under `src/garvis/` (or a documented `genesis-x/`
   artefact home) together with a root re-export shim, so existing imports
   keep working.
4. Remove the shim only in a later pull request, after references are gone.


Shim compatibility: a plain re-export shim does not preserve assignments to module globals. Before moving a module, audit module-global assignments and readers (for example `DATABASE` assigned through a root module while another module reads the implementation module's global). The shim must preserve shared module-global state (for example by aliasing the implementation module in `sys.modules` or forwarding attribute access), or the migration must update all assignment/reader sites together and prove it with tests. Do not land a plain re-export shim where module-global assignment compatibility is required.
5. Preserve the numbered suffix in the artefact record; do not renumber.
6. Audit every entry point before moving: direct script execution
   (`python <module>.py`, `__main__` guards), `python -m <module>`, console
   scripts, and module execution through the root shim. A re-export shim does
   not preserve `__main__` semantics, so the migration pull request must
   test each entry point it claims to keep.
7. Audit data paths before moving: `__file__`-relative reads/writes, `cwd`
   assumptions, and packaged data. Moving the module changes `__file__`, so
   preserve each existing data location: resolve it from the repository root
   explicitly (never silently relocate it under the new package home), and
   test from a different working directory. For example,
   `genesis_mathematical_runtime_136.py` uses
   `cognitive_runtime_121/cognition.sqlite3` beside the root modules; a move
   must keep using that database, not a new one under `src/garvis/`.

## Inventory

| Root module | Home today | Candidate future home | Notes |
| --- | --- | --- | --- |
| `garvis_constitution_129.py` | Stay at root | `src/garvis/` | Numbered constitution artefact; check governed/frozen lists first. |
| `garvis_genesis_106.py` | Stay at root | `genesis-x/` artefact home | Numbered genesis artefact. |
| `garvis_unified_live_122.py` | Stay at root | `src/garvis/` | Numbered unified-live artefact. |
| `garvis_unified_math_137.py` | Stay at root | `src/garvis/` | Numbered unified-math artefact; canonical math must be preserved verbatim. |
| `genesis_cognitive_runtime_121.py` | Stay at root | `src/garvis/` | Numbered runtime artefact. |
| `genesis_context_096.py` | Stay at root | `src/garvis/` | Numbered context artefact; suffix echoes issue #96 numbering, do not renumber. |
| `genesis_conversation_095.py` | Stay at root | `src/garvis/` | Numbered conversation artefact. |
| `genesis_mathematical_runtime_136.py` | Stay at root | `src/garvis/` | Numbered mathematical-runtime artefact; canonical math preserved; database path in rule 7. |
| `genesis_reasoning_108.py` | Stay at root | `src/garvis/` | Numbered reasoning artefact. |
| `genesis_research_105.py` | Stay at root | `src/garvis/` | Numbered research artefact. |
| `genesis_shared_runtime_120.py` | Stay at root | `src/garvis/` | Numbered shared-runtime artefact; likely imported by siblings, shim required. |
| `golden_ratio_optimization.py` | Stay at root | `src/garvis/` | Unnumbered math module; golden-ratio constants are canonical, preserve exactly. |
| `hypercube_integration.py` | Stay at root | `src/garvis/` | Unnumbered integration module. |
| `hypercube_network.py` | Stay at root | `src/garvis/` | Unnumbered network module; check imports from `hypercube_integration.py`. |
| `prime_consciousness_integration.py` | Stay at root | `src/garvis/` | Unnumbered integration module. |
| `pulse.py` | Stay at root | `src/garvis/` | Short generic name; highest collision risk on move, shim required. |

Category notes above are name-derived only; they do not claim verified
behaviour. Verify each module's imports, entry points, data paths, and tests
in its migration pull request before changing its home.
