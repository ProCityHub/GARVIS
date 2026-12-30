# Checks / CI front-door placement (PCH-ORG-009, Job C)

Mapping/classification only. Deletes, disables, weakens nothing; changes no
settings, branch protection, permissions, or secrets; adds no gate.
Machine-readable source: `docs/checks/front-door-registry.json`, validated by
`tests/test_checks_front_door_registry.py`. Merge held A→B→C; Adrien final
authority; ChatGPT architect/auditor in P00 only; BeBeChow builds.

## Directive

- Blueprint first, then build. Checks gate merges/boundaries, not construction.
- Organ, blood, immune, fuse, valve, corner node, capacitor, front door are
  metaphors in totality — not literal biology, not an unlimited bypass.
- Light → propagation → reality → definition → understanding → prediction.
- Allowed propagation inside a respected organization/subsection flows
  undisturbed. No check or measurement between the lines.
- Respected check only at the front door of a respected
  organization/organ/subsection/engine, or when leaving a respected
  organization/repository/subsection.
- Protective stops remain for unauthorized, private, destructive,
  corrupt/mismatched, or recovery cases; preserve the good reason.
- Tripped/failing check = system/measurement evidence, not automatically
  failure of what propagates; preserve raw results.
- Passport reuse only via Job B VerifiedBinding; eligibility is UNKNOWN for
  every entry today (no trusted issuers/bindings issued for CI checks).
- Existence ≠ execution ≠ verification ≠ passport reuse.

## Placement matrix — 13 entries (classifications, not gates)

Audited live on main `cc6554b`, 2026-12-28. 12 workflow files (10 active,
2 disabled) + Dependabot. Required checks (8): Repository guard → guard.yml
job guard; garvis-tests, typecheck, lint, tests, garvis-package, build-docs,
old_versions → tests.yml jobs of those names.

| # | Entry | Classification | Placement | Exists | Executes | Verified | Passport |
|---|---|---|---|---|---|---|---|
| 1 | tests (7 jobs) | required front-door checks | entering main | yes | on PR | required status | UNKNOWN, 7 separate bindings |
| 2 | guard | required front-door check | entering main | yes | on PR | required status | UNKNOWN |
| 3 | core-quality-observe | report-only sensors PSP-009/010 + coverage | front door, non-gating | yes | on PR | informational only | UNKNOWN evidence-only |
| 4 | independent-authority | advisory pilot, not approval/protective control | authority boundary, non-gating | yes | on PR | advisory only | UNKNOWN |
| 5 | ci-fix-bot | read-only repair-evidence automation | after front door | yes | workflow_run | downstream delivery disconnected | n/a, UNKNOWN |
| 6 | docs | leaving-boundary publication | leaving repository | yes | manual dispatch | build-docs required separately | UNKNOWN |
| 7 | genesis-endurance | experiment evidence | experiment boundary | yes | scheduled/manual | artifact evidence | UNKNOWN evidence-only |
| 8 | heartbeat-propagation | experiment evidence | subsection boundary | yes | path-filtered PR | artifact evidence | UNKNOWN evidence-only |
| 9 | issues | intake automation | issue front door | yes | issue events | not a code check | n/a, UNKNOWN |
| 10 | town-square | surface automation | subsection boundary | yes | surface events | not a merge check | n/a, UNKNOWN |
| 11 | publish.disabled | disabled leaving boundary | not active | file only | no | no | UNKNOWN, re-enable first |
| 12 | update-docs.disabled | disabled automation | not active | file only | no | no | UNKNOWN, re-enable first |
| 13 | dependabot | dependency-intake automation | intake front door | yes | scheduled | PRs verified by required checks | n/a, UNKNOWN |

Per-entry organization/subsection/engine, what it actually checks,
protective-stop reason, and duplicate class are in the registry JSON.
Duplicates: no proven duplicate implementation; partial purpose overlap /
legitimate independent coverage only. Categories: existing tests, front-door


### Options for Adrien (no gates/settings changed)

#222 proof options: A1 disposable PR harmless lint failure, observe
trigger/artifact/notification/writes, close unmerged. A2 same with Guard
failure. A3 evidence-only keep, no proof. A4 retire proposal. Recommendation
recorded as option only; Adrien chooses go/no-go.
#240 baseline options: B1 window = next N PRs (Adrien sets N), threshold
Adrien sets before evaluation. B2 window = calendar period (Adrien sets).
B3 keep report-only indefinitely. B4 promote one sensor only after worksheet
meets threshold, never weakening required. All values UNKNOWN until Adrien.
Raw CI head b6670cf 14 queued.
checks, leaving/read-back, protective controls (guard + required jobs;
independent-authority is advisory, not protective), branch
protection/settings (unchanged).

## Passport evidence checklist/template (Job B PR #275 interface)

passport-immune/1: identity, authority, evidence, provenance, validity,
scope; VerifiedBinding is the only reuse basis; decisions allow_flow,
recheck_required, protective_stop, unresolved_unknown; trusted_issuers
caller-supplied, never invented. One record per check-binding: the seven
tests.yml jobs require seven separate records; workflow-level identity never
stands in for all seven. Any blank field keeps unresolved_unknown.

```text
entry_id / job_id: <one record per binding; tests = 7 records>
check_identity: {workflow_file, job_id, check_run_name, branch_protection_identity}
organization_subsection_engine / boundary_crossed / responsibility: <registry>
verified_binding_ref: UNKNOWN
trusted_issuer: UNKNOWN
authority_evidence_ref: UNKNOWN
provenance_refs: [UNKNOWN]
validity: {issued_at, expires_at, tree_sha, workflow_sha} = UNKNOWN
scope: UNKNOWN
protective_stop_reason / duplicate_class: <registry>
decision: unresolved_unknown
reviewer: UNKNOWN
```

## Read-back verification (proposal only)

- Proposed: schema below at the leaving boundary. Actual: no mechanism
  exists today. Execution: none. Report: future execution must emit the
  record; absence = unresolved_unknown.
- Outcomes: match only when all identity/version/digest comparisons match;
  mismatch_protective_stop only on observed contradiction;
  unresolved_unknown when retrieval/comparison incomplete or unavailable.
  Missing evidence is never a match or mismatch; never auto-republish.

```json
{"schema": "garvis.checks.read-back-evidence.v1.proposal",
 "artifact_identity": "UNKNOWN",
 "expected": {"identity": "UNKNOWN", "version": "UNKNOWN", "digest": "UNKNOWN"},
 "retrieved": {"identity": "UNKNOWN", "version": "UNKNOWN", "digest": "UNKNOWN"},
 "retrieval_location": "UNKNOWN", "observed_at": "UNKNOWN",
 "leaving_record_ref": "UNKNOWN", "comparison_result": "unresolved_unknown",
 "protective_stop_reason": null, "raw_evidence_refs": []}
```

## Traceability #222 / #240

| Item | Source | Classification | Evidence state | Decision owner |
|---|---|---|---|---|
| #222 ci-fix-bot | issue #222 + ci-fix-bot.yml | upstream detection exists (Tests, Guard, Deploy docs, Publish to PyPI, Issue Management); read-only; downstream repair delivery disconnected; no PR notification path | notification/mutation unproven | Adrien |
| #240 PSP-009 lint | issue #240 + core-quality-observe | report-only sensor | baseline UNKNOWN | Adrien window/threshold |
| #240 PSP-010 typecheck | issue #240 + core-quality-observe | report-only sensor | baseline UNKNOWN | Adrien window/threshold |
| #240 PSP-011 build-docs | issue #240 history | historical ablation; build-docs required today | restored | none, not a candidate |

### #222 disposable-PR proof steps (Adrien go only)

1. Disposable proof-only PR, harmless reversible failure in one required
   check; record PR URL, head SHA, failing check identity.
2. Observe ci-fix-bot run: listener, conclusion, diagnostic/artifact refs.
3. Record originating-PR notification (expected none today) separately from
   workflow artifacts; record any bot-initiated write operation separately.
4. Confirm read-only permissions and zero repository mutation.
5. Close unmerged; no branch deletion without Adrien direction; evidence
   table trigger/artifact/notification/write/mutation pass-fail-unknown.
6. Adrien decides: reconnect downstream (separate job), evidence-only, retire.

### #240 baseline/threshold worksheet (Adrien decision)

FPR = (sensor fail and required pass) / (all required-pass observations),
equivalent-scope same-commit pairs only. Sensor pass + required fail =
separate false-negative count. Adrien sets window and threshold before
evaluation; no values invented; promotion never weakens a required check.

| Sensor | Counterpart | Scope pair | Window | Pairs n | FP | FN | FPR | Threshold | Decision |
|---|---|---|---|---|---|---|---|---|---|
| PSP-009 lint | lint | src/garvis vs repo | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | pending |
| PSP-010 typecheck | typecheck | src/garvis vs repo | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | pending |
| Coverage | tests/garvis-tests | src/garvis vs repo | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | pending |

## Integration and scope

A defines boundary (PR #272, FD01–FD11), B passport interface (PR #275),
C maps/tests placement. Integration A→B→C; merge held until interfaces
reconcile and P00 audits. Out of scope: organization foundation (A),
passport logic (B), claims inventory (D), PR queue (E). Files disjoint.


## A→B→C reconciliation matrix (preparation, unknowns explicit)

Sources as available 2026-12-28: A PR #272 Interface v1 (frozen for reuse,
not merged/canonical until audit + live-ready checks + Adrien authority;
docs/organization/*, FD01–FD11, respected section = named division with
identity/purpose/index/ownership/boundaries/dependencies/entry/recovery/
read-back; entry/exit; one canonical identity/version model, no duplicate
registry); B PR #275 passport-immune/1 (draft, no trusted issuers or CI
VerifiedBindings issued); C this PR #274 (13-entry registry + validator).
No gates/settings changed by this matrix.

| Interface point | A (#272 v1) | B (#275) | C (#274) | State |
|---|---|---|---|---|
| Boundary identity | respected section/division, entry/exit/read-back | scope on passport record | placement per entry | aligned, division-per-check mapping UNKNOWN |
| Ownership | A docs/organization/*; B/C/D/E disjoint | src/garvis/passport_immune.py + docs | docs/checks/* + validator test | disjoint, aligned |
| Identity/version | one canonical model, no duplicate registry | identity+provenance fields | workflow/job/check-run identity, 7 tests records | canonical version binding UNKNOWN |
| Passport reference | A does not define/validate; B defines reference | VerifiedBinding, trusted_issuers caller-supplied | template + UNKNOWN statuses | UNKNOWN, no issuers/bindings |
| Entry check | front door only, inside flows undisturbed | allow_flow/recheck/protective_stop/unresolved | required front-door jobs mapped | aligned in principle, not integrated |
| Exit/leaving | exit + read-back defined | scope must cover boundary | docs/publish leaving; read-back proposal | read-back not implemented |
| Protective stop | unauthorized/private/destructive/corrupt/recovery; reason preserved | protective_stop decision | stop reason per entry; advisory authority excluded | aligned |
| Failure semantics | tripped = measurement evidence | unresolved_unknown distinct | raw results preserved, queued ≠ pass | aligned |
| Duplicate control | no duplicate registry | single binding basis | duplicate class per entry, no new registry beyond C map | aligned, A/C registry overlap review UNKNOWN |
| Sequencing | org interface → passport → checks where dependent | B depends on A boundary | C depends on A+B | merge held A→B→C |
| Verification | contract-to-test traceability invariants | B tests in PR #275 | validator assertions exact | CI evidence pending |
| Authority | Adrien final; no global authority | no invented issuers | independent-authority advisory only | aligned |

Unknowns blocking reconciliation: A canonical merged state; FD division
assignment per C entry; canonical identity/version values; B trusted issuers;
CI VerifiedBindings (7 tests + guard minimum); read-back implementation;
CI completion on all three PRs; Adrien merge authorization.


### Sequencing resolved against A D020; per-entry division unknowns

D020 completion supersession (A docs/organization/README.md): earlier
sequencing superseded; parallel workstreams remain parallel; no integration
order imposed without explicit evidenced dependency; organization interface
publication is a dependency only where a workstream actually consumes it.
Therefore A→B→C in this document means dependency-where-evidenced only, not
a general merge/build order. C's evidenced dependencies: B passport
reference for reuse decisions, A division assignment for boundary identity.
Independent C mapping proceeds in parallel; merge remains held.

A divisions: Organization, Programs, Repositories, Folders and files,
Engines, Passport and immune, Checks and CI, Luigi/Claims, Queue.
FD01 existence, FD02 identity, FD03 purpose, FD04 index, FD05 ownership,
FD06 boundaries, FD07 dependencies, FD08 entry, FD09 passport reference
(non-gating in A), FD10 recovery, FD11 read-back.

| C entry | Candidate A division | Exact FD/division assignment |
|---|---|---|
| tests, guard | Checks and CI / Repositories | UNKNOWN |
| core-quality-observe | Checks and CI / Engines | UNKNOWN |
| independent-authority | Passport and immune / Checks and CI | UNKNOWN |
| ci-fix-bot | Checks and CI | UNKNOWN |
| docs, update-docs.disabled | Folders and files / Repositories | UNKNOWN |
| genesis-endurance, heartbeat-propagation | Engines / Programs | UNKNOWN |
| issues, town-square | Queue / Programs | UNKNOWN |
| publish.disabled | Repositories (leaving) | UNKNOWN |
| dependabot | Repositories / Checks and CI | UNKNOWN |

Candidate division is a hypothesis for A/Adrien confirmation, not an
assignment. No entry is assigned until A supplies exact division + FD refs.


### A division/FD refs as available; evidenced dependencies

A source files (PR #272 branch): docs/organization/README.md (front door,
D020), INTERFACE_V1.md (FD01–FD11 receipt), PROGRAM_DIRECTORY.md,
REPOSITORY_DIRECTORY.md, FUNCTIONAL_OWNERSHIP.md, SOURCE_REGISTER.md.
Functional ownership (proposed, observed GARVIS paths only): Checks/CI =
.github workflows observed in PR checks, owner Checks/CI job, PENDING
HANDOFF; Passport/front-door draft = src/garvis/front_door.py PR #271,
owner Passport/Immune job, PENDING HANDOFF, not Job A; Luigi/Claims and
Queue PENDING HANDOFF. Cross-repository dependencies UNKNOWN unless evidence
supplied; other 35 repositories UNKNOWN/NOT INSPECTED.

Evidenced dependencies only: (1) C passport reuse decisions depend on B
VerifiedBinding + trusted issuer evidence — absent, UNKNOWN. (2) C boundary
identity depends on A exact division/FD assignment per entry — absent,
UNKNOWN; candidate table above is hypothesis. (3) C validator depends on
registry JSON + workflow files on disk — evidenced in-repo. (4) Required
check status depends on branch-protection settings — not changed/inspected
here, UNKNOWN beyond issue #222 list. No other dependency inferred from
workstream labels; parallel per D020.


Exact-mapping/handoff check 2026-12-28: A PR #272 head bd7bdbc contract
restoration; no exact per-entry division/FD mapping or accepted handoff
evidence available in A files/PR as inspected. Status remains UNKNOWN /
PENDING HANDOFF for all 13 entries. Raw CI on PR #274: checks queued/expected
at inspection, no pass claimed.


Evidence recovery 2026-12-28: code search "Checks and CI" in GARVIS
returned 0 files (default branch); A branch files inspected above contain
no exact per-entry mapping/handoff. Raw CI PR #274 head 11557aa: 14 checks
queued (CodeQL x2, Tests 7 jobs, advisory authority, Repository guard,
PSP-009/010/coverage sensors); no pass/failure established. UNKNOWN preserved.


A update bd72216/c002c11: FD individual pass criteria now defined (FD01 named record retrieved; FD02 exact identity compare; FD03 purpose source or UNKNOWN; FD04 index destination/link verified; FD05 identifiable owner/evidence; FD06 observable boundaries; FD07 dependencies source/UNKNOWN; FD08 usable entry route; FD09 source-owned opaque passport reference non-gating or absent stated; FD10 recovery route/UNKNOWN; FD11 expected vs observed mismatch preserved). Criteria exist; per-entry C mapping against them remains UNKNOWN/PENDING, not passed. PR #274 head 6f53d5c raw CI 14 queued.


### Per-entry FD01–FD11 evidence (individually evidenced, UNKNOWN preserved)

Legend: E=evidenced in-repo (file/registry/workflow observed), P=partial,
U=UNKNOWN/not evidenced, N/A=not applicable. No cell is a pass claim;
execution evidence = CI run state queued unless stated.

| Entry | FD01 exist | FD02 identity | FD03 purpose | FD04 index | FD05 owner | FD06 bounds | FD07 deps | FD08 entry | FD09 passport | FD10 recovery | FD11 read-back | Execution |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tests x7 jobs | E | E per job | E | P registry | U pending | E entering main | P in-repo | E PR | U absent | U | U | queued |
| guard | E | E | E | P | U pending | E | P | E PR | U absent | U | U | queued |
| core-quality-observe | E | E | E sensors | P | U pending | E non-gating | P | E PR | U absent | U | U | queued sensors |
| independent-authority | E | E | E advisory | P | U pending | E non-gating | P | E PR | U absent | U | U | queued advisory |
| ci-fix-bot | E | E | E evidence automation | P | U pending | E after door | U downstream | E workflow_run | N/A U | U | U | not evidenced |
| docs | E | E | E publication | P | U pending | E leaving | P | E dispatch | U absent | U | U proposal | manual, not run |
| genesis-endurance | E | E | P experiment | P | U pending | P | U | P | U absent | U | P artifact | not evidenced |
| heartbeat-propagation | E | E | P experiment | P | U pending | P | U | E path PR | U absent | U | P artifact | not evidenced |
| issues | E | E | E automation | P | U pending | E intake | U | E events | N/A U | U | U | not evidenced |
| town-square | E | E | P automation | P | U pending | P | U | P | N/A U | U | U | not evidenced |
| publish.disabled | E file | E | P disabled | P | U pending | E inactive | U | N/A disabled | U absent | U | U | none, disabled |
| update-docs.disabled | E file | E | P disabled | P | U pending | E inactive | U | N/A disabled | U absent | U | U | none, disabled |
| dependabot | E | E | E intake | P | U pending | E intake | P | E schedule | N/A U | U | U | not evidenced |


### Exact questions for A/Adrien (FD05/09/10/11 + mapping)

FD05 owner: For each of the 13 entries (tests = 7 jobs separately), who is
the identifiable owner and what is the ownership evidence reference?
FD09 passport: For each entry, what is the source-owned opaque passport
reference, or is absence explicitly stated? Who is the trusted issuer?
FD10 recovery: For each entry, what is the recovery route when it fails,
is disabled, or is disconnected, and what evidence proves the route?
FD11 read-back: For each leaving/experiment entry, what expected identity/
version/digest is compared against what observed retrieval, and where is
the mismatch record preserved?
Mapping: Which exact A division + FD refs apply per entry? Is candidate
table confirmed, corrected, or rejected, entry by entry?
Handoff: What inspectable evidence constitutes accepted handoff for
Checks/CI, and has Adrien accepted it? Date/reference?

### Execution verification plan

1. Record head SHA; wait for all 14 checks to complete (no rerun to force).
2. Capture per-job conclusion, run URL, logs/artifacts raw.
3. Independent verification: compare conclusions vs registry expectations;
   sensors report-only never gate; advisory never approval.
4. Tripped check = measurement evidence; fix in-scope only, preserve raw.
5. Update FD table execution column per entry; UNKNOWN where not run.
6. P00 audit receipt; Adrien sole acceptance/merge authority; merge held.
Raw CI at writing: head 140a7b3, 14 queued, no pass/failure.


### CI completion capture template (steps 2–5, A answers pending)

Head SHA: ____  Captured at: ____  Capturer: ____

| Check | Workflow/job identity | Conclusion raw | Run URL | Logs/artifacts ref | Expected (registry) | Match? | FD execution update |
|---|---|---|---|---|---|---|---|
| Analyze (actions) | CodeQL | queued | UNKNOWN | UNKNOWN | informational | UNKNOWN | queued |
| Analyze (python) | CodeQL | queued | UNKNOWN | UNKNOWN | informational | UNKNOWN | queued |
| Repository guard | guard.yml job guard | queued | UNKNOWN | UNKNOWN | required pass | UNKNOWN | queued |
| PSP-009 lint sensor | core-quality-observe | queued | UNKNOWN | UNKNOWN | report-only | UNKNOWN | queued |
| PSP-010 typecheck sensor | core-quality-observe | queued | UNKNOWN | UNKNOWN | report-only | UNKNOWN | queued |
| Coverage sensor | core-quality-observe | queued | UNKNOWN | UNKNOWN | report-only | UNKNOWN | queued |
| lint/typecheck/tests/garvis-tests/garvis-package/build-docs/old_versions | tests.yml 7 jobs | queued each | UNKNOWN | UNKNOWN | required pass each | UNKNOWN | queued |
| Independent authority | advisory pilot | queued | UNKNOWN | UNKNOWN | advisory only | UNKNOWN | queued |

Step 3 compare, step 4 tripped=measurement evidence fix in-scope preserve
raw, step 5 update FD execution column, step 6 P00 receipt + Adrien decision.
A answers FD05/09/10/11/mapping/handoff: PENDING.


## audited_main stale reconciliation (2026-12-28)

Registry audited_main cc6554b is stale: main later reported 59fe549 (Job B). Workflow file set on main rechecked 2026-12-28: same 12 files (10 active, 2 disabled) plus Dependabot = 13 entries. File-set match is not content re-audit; per-file content diff since cc6554b UNKNOWN until individually evidenced. Do not promote audited_main without that evidence. Merge held.

Per-file diff cc6554b...main (PR #249 checkout v4 to v7): 10 active workflow files changed only actions/checkout version (tests.yml 7 lines, core-quality-observe 3, ci-fix-bot/docs/genesis-endurance/guard/heartbeat-propagation/independent-authority/issues/town-square 1 each); publish.yml.disabled, update-docs.yml.disabled, dependabot.yml unchanged in diff. No trigger/job/placement change evidenced. Classification stands; audited_main promotion still requires Adrien/P00 acceptance. Merge held.


## Research batch (2026-12-28, A3/B3 provisional)

#222: step1 docs merged #235 f409c79 evidence-only; step2 notification design ready not implemented, exceeds A3, Adrien decision needed. #240: PSP-009 #236 run 52200685121, PSP-010 #237 run 52207608901, PSP-011 #239 run 52213393654, all closed unmerged; sensors report-only #260; values UNKNOWN. A PR272 b77e1bb, B PR275 beb7a30, no issuers/bindings, mapping/handoff UNKNOWN. Dependabot action-bump PRs are re-audit trigger if merged. CI runs queued Tests #1194 Core #578 Advisory #739 Guard #1029 CodeQL #949. Merge held.


## DeepSeek v3 toppings C01-C07 carryover (2026-12-28)

C01 registry: 13 entries classified, no invented gates. C02 placement: front-door/leaving only, internal propagation undisturbed, no between-lines check. C03 required identity: 8 required checks mapped tests.yml 7 jobs + guard. C04 sensors/advisory: PSP-009/010/coverage report-only, independent-authority advisory, B3 provisional. C05 #222: A3 evidence-only provisional, step2 design not implemented. C06 passport/read-back: UNKNOWN, no issuers/bindings, read-back proposed only. C07 integration: FD mapping/handoff UNKNOWN, CI queued, DeepSeek fallback receipt, P00 audit pending, Adrien final, merge held.
