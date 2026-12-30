# Functional ownership — Job A

Status: proposed, observed GARVIS paths only. Other 35 repositories UNKNOWN/NOT INSPECTED; no purpose inferred from names, no private inspection.

## Principles and invariants

Boundary is entry/exit crossing; inside is established section where allowed propagation flows undisturbed; entry/exit checks FD01-FD11. System/measurement failure is distinct from propagation failure. Contract-to-test traceability: each invariant names evidence/test route, raw result preserved. No internal gate, passport implementation, or global authority in Job A.

| Function | Observed GARVIS path | Owner | Traceability |
|---|---|---|---|
| Organization front door | docs/organization/README.md | Job A | PR #272 diff, architect audit |
| Interface contract | docs/organization/INTERFACE_V1.md | Job A | Receipt, FD01-FD11 |
| Program directory | docs/organization/PROGRAM_DIRECTORY.md | Job A | Source register |
| Repository directory | docs/organization/REPOSITORY_DIRECTORY.md | Job A | Exact 36 inventory compare |
| Repository inventory source | docs/REPOSITORY_INVENTORY.md | Existing source | 36/36 reconciled 2026-12-27 |
| Root entry | README.md | Job A link only | Badge/link read-back |
| Brain engine observed | src/hypercube_brain/core.py | GARVIS implementation, placement only | Live path observed earlier |
| Passport/front-door draft | src/garvis/front_door.py PR #271 | Passport/Immune job | PENDING HANDOFF, not Job A |
| Checks/CI | .github workflows observed in PR checks | Checks/CI job | PENDING HANDOFF |
| Luigi/Claims | PENDING HANDOFF | Luigi/Claims job | UNKNOWN paths |
| Queue | PR/issue queue | Queue job | PENDING HANDOFF |

Cross-repository dependencies UNKNOWN unless evidence supplied. Rejected: internal gates, passport logic, global authority. Deferred: other-repository functions until inspected with authority.

Invariant evidence: boundary PR diff/read-back; inside no-gate contract text/audit; entry/exit FD record; measurement failure raw check conclusion; propagation failure separate evidence or UNKNOWN; contract FD/audit. Handoff must reference INTERFACE_V1 and carry identity/version/relationship/ownership/dependencies/receipt fields, PENDING HANDOFF not complete. Root formatting pending, threads unresolved.

Evidence types: documented route, executable test, UNKNOWN. No executable propagation test claimed; measurement executable check conclusion when returned, propagation UNKNOWN. Handoffs pending, acceptance not demonstrated, threads unresolved, root stale pending.
Dated correction 2026-12-28: root/thread status above superseded by exact-head PR/audit receipt; current status UNKNOWN until re-verified, no stale pending claim.
Current superseding status: base reconciled, threads 6/6 resolved, root link present; checks/handoffs/acceptance UNKNOWN pending exact receipt.

