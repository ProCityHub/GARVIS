# ProCityHub Program and Division Directory

Status: Job A section 2, proposed for Adrien acceptance. Source: `docs/REPOSITORY_INVENTORY.md`, which reports 36/36 repositories enumerated and reconciled 2026-12-27. Enumeration is evidence of existence and address, not verified purpose or function for every repository. Functional classification remains `NOT INSPECTED` unless stated below.

Shared interface: `docs/organization/README.md`, Job A interface version 1 (branch `job-a-organization-front-door-20261228`). Jobs B and C reuse the identity, version, relationship, passport-reference, file-ownership, dependency, and receipt fields defined there. Integration order A, then B, then C.

## Divisions

| Division | Front door | Ownership | Evidence state |
| --- | --- | --- | --- |
| Organization | `docs/organization/README.md` | Job A | Proposed |
| Programs | This directory | Job A | Proposed; functional classification partial |
| Repositories | `docs/REPOSITORY_INVENTORY.md` | Job A | Existing enumeration |
| Passport and immune | `PENDING HANDOFF` | Passport/Immune job | Not supplied |
| Checks and CI | `PENDING HANDOFF` | Checks/CI job | Not supplied |
| Claims inventory | `PENDING HANDOFF` | Claims job | Not supplied |
| Luigi | `PENDING HANDOFF` | Luigi job | Not supplied |
| Queue | `PENDING HANDOFF` | Queue job | Not supplied |

## Repositories enumerated in source inventory

Public: `AGI`, `GARVIS`, `Memori`, `PrimeDiscovery`, `agentic-memory`, `arc-agi-3`, `garvis-android`, `garvis-prosync-android`, `hypercubeheartbeat`, `muse`, `procityhub`, `prosyncai`.

Private: `Abaddon`, `Arc3`, `BASE44`, `BeBeChow`, `Claude`, `Genesis_X`, `HyperCube_HeartBeat`, `Hypercube`, `Kimi`, `LatticeLaw`, `Muse`, `Memori-V1`, `Memori_v2`, `Nexus`, `Pip`, `Prime-OAB`, `ProCityHub-Brain`, `ProSync`, `Quantum`, `Rocky`, `Seedling-Chamber`, `Thanos`, `luigi`, `muse-vault`.

Private repository names are listed only because the existing inventory already records them. This directory does not open, describe, or export private repository contents.

## Program homes observed

- GARVIS implementation: `ProCityHub/GARVIS`, entry root `README.md`, `ARCHITECTURE.md`, organization front door.
- Memory: repository names `Memori`, `Memori-V1`, `Memori_v2`, `agentic-memory` are enumerated; canonical home and relationships are `UNKNOWN` pending inspection.
- Genesis and Prime: `Genesis_X`, `PrimeDiscovery`, `Prime-OAB` enumerated; canonical relationships `UNKNOWN`.
- Hypercube Heartbeat: `hypercubeheartbeat`, `HyperCube_HeartBeat`, `Hypercube` enumerated; canonical home `UNKNOWN`.
- Agents: `BeBeChow`, `Claude`, `Kimi`, `Muse`, `Pip`, `Rocky`, `luigi`, `muse`, `muse-vault` enumerated; identity and authority relationships belong to passport and Luigi handoffs, not Job A inference.
- Other programs: `NOT INSPECTED`; do not infer purpose from names alone.

## Front-door rule

Ordinary propagation inside an established boundary flows undisturbed. Respected checks FD01-FD11 in `docs/organization/README.md` apply at entry, exit, and read-back, not between every line. Protective stops preserve the good reason and triggering evidence.
