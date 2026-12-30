# GARVIS Front-Door Foundation — Registry and Passport

**Origin:** Adrien D. Thomas / ProCityHub  
**Status:** Initial implementation on an isolated branch; not merged or adopted as canonical.  
**Scope:** Foundation registry only. This is not a complete ProCityHub organization census.

## Purpose

Provide one small, reusable passport and registry for discovered organization objects:

- organization, program, division, project;
- repository, folder, file;
- engine, Python module, service.

The registry records identity, exact address, source, version, current evidence status, parent/relationship references, purpose, owner, inputs, outputs and evidence references.

## Existing architecture reused, not replaced

- `src/garvis/universal_ai_registry.py` remains the AI/provider candidate registry.
- `src/garvis/lattice_body/` remains the existing body/harness area.
- `src/garvis/mma_records.py` remains the exact-address MMA record/index contract.
- This front-door registry is a typed organization-object inventory. It does not silently replace or rewrite those systems.

## No workflow gates

Registration is an intake/recording operation, not a stage gate.

- A child may be recorded before its parent.
- Missing relationship targets are reported as unresolved, not blocked.
- Discovery may continue while relationships are incomplete.
- Exact duplicate passport addresses and non-increasing versions are rejected to prevent silent overwrite; the prior record remains intact.
- Missing exact versions return `UNKNOWN`; no nearby version is substituted.
- No filesystem scan, network call, engine execution, authorization decision or external write occurs inside the module.

## Integrity semantics

`metadata_sha256` hashes the passport metadata for integrity comparison only. Optional `content_sha256` is a digest supplied by the caller. Neither digest proves truth, authorship, authority, legal ownership or scientific validity.

## Files in this foundation slice

- `src/garvis/front_door.py` — immutable typed passport and append-only in-memory registry.
- `tests/garvis/test_front_door.py` — focused contract and acceptance tests.
- `docs/FRONT_DOOR_FOUNDATION.md` — scope, reuse boundaries and acceptance criteria.

## Acceptance

Run:

```bash
pytest -q tests/garvis/test_front_door.py
```

Accept this slice when:

1. all focused tests pass;
2. exact ID/version retrieval works and missing addresses remain `UNKNOWN`;
3. prior versions cannot be silently overwritten;
4. unresolved parent/relationship links do not block intake;
5. summary output reports inventory without claiming scans or execution;
6. the module performs no filesystem, network, provider or engine activity;
7. existing registries and passport contracts remain unchanged;
8. no merge or auto-merge occurs.

## Next construction slice

After this foundation is inspected, connect read-only repository discovery to passport creation. That scanner is deliberately not included here: its scope, permissions and source coverage must be specified separately.
