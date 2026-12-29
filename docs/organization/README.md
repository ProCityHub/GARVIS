# ProCityHub Organization Front Door

Status: Job A foundation, proposed for Adrien acceptance. This directory is the front door for discovering the organization. It does not implement passport logic, CI classification, claims inventory, Luigi orchestration, or queue merging.

## Directive

Light, then propagation, then reality, then definition, then understanding, then prediction. Do not map, predict, or gate first. Ordinary propagation inside an established boundary is not subjected to repeated approval gates. Observation, measurement, and evidence collection may occur internally; they do not automatically stop propagation. Front-door checks establish identity, scope, ownership, and safe entry or exit, and also apply when leaving a respected organization, repository, subsection, or engine. If something is stopped, preserve the good reason and triggering evidence. Protective stops remain for unauthorized, private, destructive, corrupt or mismatched, or recovery cases. A tripped check is system and measurement evidence, not automatically failure of what propagates.

Metaphors are preserved in totality as metaphors: organ, blood, immune, fuse, valve, corner node, capacitor, and front door. They are not literal biology and not unlimited bypass.

## Respected divisions and named ownership

| Division | Purpose | Front door | Ownership |
| --- | --- | --- | --- |
| Organization | Whole ProCityHub structure and boundaries | `docs/organization/README.md` | Job A |
| Programs | Named programs and their homes | This index, expanded from observed inventory | Job A |
| Repositories | Repository identity, purpose, and entry | This index and `docs/REPOSITORY_INVENTORY.md` | Job A |
| Folders and files | Classification by actual purpose | Repository tree | Job A |
| Engines | Python and service engines and entry points | Owning repository index | Job A for placement only |
| Passport and immune | Identity, provenance, immune controls, recovery | `PENDING HANDOFF` | Passport/Immune job |
| Checks and CI | Check placement and classification | `PENDING HANDOFF` | Checks/CI job |
| Claims inventory | Claims, dossiers, evidence chains | `PENDING HANDOFF` | Claims job |
| Luigi | Orchestration and operational receipts | `PENDING HANDOFF` | Luigi job |
| Queue | Existing PR and issue queue | `PENDING HANDOFF` | Queue job |

Unknown divisions, programs, and relationships remain `UNKNOWN`, `NOT FOUND`, or `NOT INSPECTED`.

## Organization directory and source register

| Record | Exact source | Evidence state |
| --- | --- | --- |
| Repository inventory | `docs/REPOSITORY_INVENTORY.md` | Existing; reports 36/36 repositories enumerated, reconciled 2026-12-27. Enumeration is not verified purpose or function for every repository. |
| GARVIS repository | `ProCityHub/GARVIS` | Existing; canonical implementation repository for this foundation. |
| Organization front door | `docs/organization/README.md` | Proposed in Job A PR. |
| Parallel-job front doors | `PENDING HANDOFF` | Exact paths not yet supplied; do not guess. |
| Root README link | `README.md` | Not yet linked to this front door; next Job A correction. |

## Shared identity interface for parallel jobs

Job A publishes only this interface contract for reuse; it does not implement a registry or passport.

- Identity: stable organization, division, program, repository, folder, file, or engine identifier, distinct from nearby records.
- Version: explicit version or commit SHA when a record changes; append-only history.
- Relationship: parent, dependency, and handoff relationships named, or `UNKNOWN`.
- Passport reference: opaque reference supplied by the Passport/Immune job. Job A does not require, issue, or validate passports, and a missing passport does not create a Job A gate.
- File ownership: Job A owns `docs/organization/README.md` in this section. Parallel jobs own their disjoint files. No job silently changes another job's files or authority.
- Dependencies: exact source paths above; unresolved dependencies remain `UNKNOWN`.
- Branch and base: Job A branch `job-a-organization-front-door-20261228`, base `main`. Integration order is A, then B, then C; do not merge out of order or before architect audit and reconciliation.
- Receipts: branch, base SHA, commit SHA, PR, changed files, tests, raw failures, deviations, and unresolved items.

Draft PR #271 contains `FrontDoorPassport` and `FrontDoorRegistry` in `src/garvis/front_door.py`. That is a parallel passport-job artifact, not a Job A deliverable. There must be one canonical identity and version model and no duplicate registry; reconciliation belongs to the architect audit before B or C merges.

## Front-door checks FD01-FD11

- FD01 Existence: exists at the stated address.
- FD02 Identity: stable identity distinct from nearby records.
- FD03 Purpose: purpose stated in its own terms before classification.
- FD04 Index: reachable from a front-door index.
- FD05 Ownership: one accountable owner or job named.
- FD06 Boundaries: owns and does-not-own explicit; parallel files disjoint.
- FD07 Dependencies: named, or `UNKNOWN`.
- FD08 Entry: respected entry point named.
- FD09 Passport reference: opaque reference only; policy belongs to Passport/Immune job.
- FD10 Recovery: recovery path named, or `UNKNOWN`.
- FD11 Read-back: after change, read back and compare with reality.

## Repository entry

- `ProCityHub/GARVIS`: entry at repository root, `README.md`, `ARCHITECTURE.md`, `docs/REPOSITORY_INVENTORY.md`, and this front door.
- Other repositories: enumerated in the inventory; functional classification is `NOT INSPECTED` in this section.

## Handoffs and acceptance

Jobs communicate through concise handoff records. Job A is acceptable when inspected programs and repositories have exact source locations, existing and proposed structures are distinguished, responsibilities are grounded in observed functions, ownership is unambiguous, cross-job overlap is zero, no passport, immune, CI, claims, Luigi, or queue implementation is included, missing information remains unknown, no source files are silently overwritten, and the front door makes the organization easier to navigate. Adrien is final authority.
