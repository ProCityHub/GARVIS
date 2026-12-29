# ProCityHub Program and Division Directory

Status: Job A section 2, proposed for Adrien acceptance, corrected after architect audit A2-01 to A2-11.

## Repository and program evidence

Canonical repository inventory source: `docs/REPOSITORY_INVENTORY.md`. It reports 36/36 repositories enumerated and reconciled 2026-12-27. This directory does not copy an unreconciled repository list. Repository identity, visibility, purpose, function, and relationships are established only by that source or by direct inspection; otherwise they remain `UNKNOWN` or `NOT INSPECTED`.

- GARVIS implementation: `ProCityHub/GARVIS`, entry root `README.md`, `ARCHITECTURE.md`, and `docs/organization/README.md`.
- Candidate program relationships are `NOT VERIFIED` until repository contents establish them. Repository names alone do not establish program homes.
- Private repository contents are not opened, described, or exported by this directory.

## Parallel workstream ownership

| Workstream | Exclusive responsibility | Entry point |
| --- | --- | --- |
| Job A organization/front door | Divisions, navigation, ownership, entry and exit boundaries | `docs/organization/README.md` |
| Passport/Immune | Passport policy and immune controls | `PENDING HANDOFF` |
| Checks/CI | Check placement and classification | `PENDING HANDOFF` |
| Luigi/claims | Luigi orchestration and claims inventory | `PENDING HANDOFF` |
| Queue | Existing PR and issue queue | `PENDING HANDOFF` |

Workstreams are parallel and files are disjoint. No integration order is imposed without an explicit dependency. Job A does not define passport fields or policy.

## Shared organization interface

Location: `docs/organization/README.md`, Job A interface version 1, branch `job-a-organization-front-door-20261228`. Reused fields are organization identity, version, relationship, file ownership, dependencies, and receipts. Passport references, if any, are defined by the Passport/Immune workstream.

## Entry boundary rule

Ordinary propagation inside an established boundary flows undisturbed. FD01-FD11 checks in `docs/organization/README.md` apply at actual entry, exit, and read-back boundaries, not repeatedly between ordinary internal operations. Protective stops preserve the good reason and triggering evidence.
