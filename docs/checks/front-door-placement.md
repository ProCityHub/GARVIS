# Checks / CI front-door placement (PCH-ORG-009, Job C)

Status: registry and placement only. This section deletes, disables, and
weakens nothing, and changes no repository settings, branch protection,
permissions, or secrets. Machine-readable source:
`docs/checks/front-door-registry.json`, validated by
`tests/test_checks_front_door_registry.py`.

## The directive, exactly as it applies to checks

- ChatGPT is architect/auditor in P00 only; BeBeChow builds in VS Code/GitHub;
  Adrien is final authority.
- Complete the blueprint first, then build. Do not wait for checks to build:
  checks gate merges and boundaries, not construction.
- Organ, blood, immune, fuse, valve, corner node, capacitor, and front door
  are metaphors in totality — not literal biology, not an unlimited bypass.
- Light → propagation → reality → definition → understanding → prediction.
  Do not map, predict, or gate first.
- Allowed propagation inside a respected organization or subsection flows
  undisturbed. No check or measurement sits between the lines.
- The respected check sits only at the front door of a respected
  organization/organ/subsection/engine, or when leaving a respected
  organization/repository/subsection.
- If something is stopped, preserve the good reason. Protective stops remain
  for unauthorized, private, destructive, corrupt/mismatched, or recovery
  cases.
- A tripped or failing check is system/measurement evidence, not automatically
  failure of what propagates. Preserve the raw result.
- Passport reuse prevents rechecking unchanged verified bindings (same commit
  tree and workflow). Passport logic itself is Job B; this section only marks
  eligibility.

## Inventory audited live (main `cc6554b`, 2026-12-28)

12 workflow files (10 active, 2 disabled) plus Dependabot = 13 registry
entries. Required checks observed in issue #222 (8): Repository guard,
garvis-tests, typecheck, lint, tests, garvis-package, build-docs,
old_versions.

| Check | Respected organization / subsection / engine | Actually checks | Placement | Passport reuse | Protective-stop reason | Duplicate? |
|---|---|---|---|---|---|---|
| tests.yml (7 jobs) | GARVIS repo / repository front door / GitHub Actions | core+legacy tests, mypy, ruff, package, docs build, old versions | front door: leaving branch, entering main | eligible if tree+workflow unchanged | corrupt/mismatched code entering main | partial overlap: core sensors, guard |
| guard.yml | GARVIS repo / legacy compatibility / Actions | Repository guard; legacy guardrails, not canonical authority | front door entering main | eligible if unchanged | mismatched legacy surface | partial: old_versions |
| core-quality-observe.yml | GARVIS repo / src/garvis core / Actions sensors | PSP-009 lint, PSP-010 typecheck, coverage — all report-only | sensor at front door, not a gate | as measurement evidence | none — never stops propagation | same tools as tests, different scope/force |
| independent-authority.yml | GARVIS repo / authority boundary / Actions | independent-authority verification | front door entering main | eligible if unchanged | unauthorized authority claim | none found |
| ci-fix-bot.yml | GARVIS repo / CI repair / workflow_run | not a code check; listens for Tests/Guard completion, attempts fixes | repair automation after the front door | n/a | none; must not bypass protection | none found |
| docs.yml | GARVIS repo / documentation leaving / manual dispatch | manual docs build/deploy path | leaving-boundary publication | eligible if unchanged | corrupt docs leaving repo | partial: build-docs job |
| genesis-endurance.yml | GARVIS repo / genesis-x experiment / Actions | endurance experiment evidence | experiment boundary, evidence only | as measurement evidence | none | none found |
| heartbeat-propagation.yml | GARVIS repo / prototypes/cloud_server / path-filtered PR | 12 synthetic heartbeats, artifact preserved | experiment boundary, evidence only | as measurement evidence | none | none found |
| issues.yml | GARVIS repo / issue intake / Actions | issue-event automation, not code propagation | intake front door, not a code gate | n/a | unauthorized/mismatched intake | none found |
| town-square.yml | GARVIS repo / town-square surface / Actions | town-square automation | subsection-boundary automation | n/a | unauthorized surface action | none found |
| publish.yml.disabled | GARVIS repo / package publication / disabled | nothing while disabled | disabled leaving boundary | n/a while disabled | unauthorized publication if re-enabled | none found |
| update-docs.yml.disabled | GARVIS repo / docs automation / disabled | nothing while disabled | disabled, not active | n/a while disabled | none while disabled | partial: docs.yml if re-enabled |
| dependabot.yml | GARVIS repo / dependency intake / Dependabot | proposes dependency updates; PRs still pass front-door checks | dependency-intake front door | n/a — proposals still checked | corrupt dependency via required checks | none found |

## Issue #222 — CI Fix Bot disconnected workflows

Open. The bot listens for workflow names that were renamed (CI → Tests), so
the repair loop does not reliably connect to the required checks it was meant
to serve. Classification: it is not a check and must never become a bypass
around the front door. Proposal (not implemented here): reconnect deliberately
— update the listener names, scope permissions least-privilege, prove it on a
test pull request — or retire it by Adrien's decision. Do not delete/disable
in this job.

## Issue #240 — PSP-009–PSP-011 sensor-only CI experiments

The three ablations (lint, typecheck, build-docs as sensors) were closed
unmerged and the required checks restored; `core-quality-observe.yml` now
carries report-only lint/typecheck/coverage sensors (`continue-on-error`,
informational baseline only). That is the correct placement under the
directive: sensors measure at the front door without stopping allowed
propagation. Proposal: keep sensors report-only until Adrien promotes one
with evidence; promotion must never weaken an existing required check.

## Proposals (evidence-based, none implemented as removals)

1. Deduplicate by passport reuse of unchanged verified bindings, not by
   deleting overlapping checks. Overlaps found are partial and differ in scope
   or blocking force (tests lint/typecheck vs core sensors; guard vs
   old_versions; docs.yml vs build-docs).
2. Reconnect or retire ci-fix-bot per #222, with a test-PR proof.
3. Any new check must first declare, in the registry: respected organization,
   subsection, engine, what it actually checks, front-door/leaving placement,
   passport eligibility, protective-stop reason, and duplicate status. A
   check with no protective-stop reason is a sensor, not a gate.
4. No check may be added between the lines (inside a respected subsection's
   allowed propagation). The validator test fails if a placement claims
   internal/between-lines measurement.

## Out of scope (parallel jobs)

Organization foundation (Job A), passport/immune logic (Job B), Luigi/claims
inventory (Job D), PR queue (Job E). Files here are disjoint from theirs.

## Categories distinguished (ChatGPT P00 audit adjustment, Job C)

- Existing tests: the test suites themselves (garvis-tests, tests,
  old_versions, experiment runs). They produce evidence; they are not
  placement policy.
- Front-door checks: required jobs that gate entering main (tests.yml jobs,
  Repository guard, independent-authority). Sensors at the front door
  (core-quality-observe) measure without gating.
- Leaving/read-back checks: docs.yml publication path and the disabled
  publish workflow — acts when something leaves the repository. Read-back
  verification after leaving is proposed, not implemented here.
- Protective controls: guard/independent-authority stops for mismatched or
  unauthorized entry; reasons preserved, never a bypass.
- Branch protection/settings: the 8 required checks in #222 live in
  repository settings. This job changes no settings, permissions, secrets,
  or required reviews, and adds no intermediate workflow gates.

Integration order is A (boundary) → B (passport interface) → C (this mapping
and its placement tests). Dependent implementation and merge are held until
A/B interfaces reconcile and ChatGPT audits in P00. Internal propagation
stays free; there are no between-the-lines checks.

## ChatGPT P00 audit corrections applied (conditional approval, merge held)

- Passport/reuse: eligibility in the registry is a conditional hypothesis
  only. Until Job B's passport interface supplies per-entry evidence (source
  identity, responsibility, existing passport/reuse reference), passport
  eligibility is UNKNOWN for every entry; similarity alone establishes
  nothing.
- Required-check identity mapping (workflow/job/check-run/branch-protection
  identities are not interchangeable; observed mapping, no renaming):
  Repository guard → guard.yml job; garvis-tests, typecheck, lint, tests,
  garvis-package, build-docs, old_versions → tests.yml jobs of those names.
  Any identity that cannot be mapped stays explicitly unresolved.
- Duplicate status distinguishes duplicate implementation, duplicate purpose,
  and legitimate independent coverage. Overlaps recorded here are legitimate
  independent coverage or partial purpose overlap, not proven duplicate
  implementation.
- Disabled workflows remain classified and visible; disabled does not mean
  irrelevant or disposable. Report-only sensors never gate.
- Job A interface receipt: branch job-a-organization-front-door-20261228,
  PR #272, docs/organization/README.md, FD01–FD11 divisions/ownership,
  shared identity/version/relationship/passport-reference interface. Job C
  maps checks against A boundaries and B's passport interface; no duplicate
  front-door checks or gates. Integration A → B → C; merge held.

## Next section: passport-evidenced reuse mapping vs Job B (PR #275)

Job B interface as currently available (PR #275, draft): passport-immune/1;
a passport record carries identity, authority, evidence, provenance,
validity, and scope; VerifiedBinding is the only reuse basis; decisions are
allow_flow (checked or reused), recheck_required, protective_stop, and
unresolved_unknown; trusted_issuers is caller-supplied and no issuers are
invented; historical records stay UNKNOWN. Job B owns passport logic; Job C
only maps checks against it. No new gates, settings, hidden checks, or
duplicate validators are added here.

Mapping rule: a registry entry may move from UNKNOWN to reuse-eligible only
when Job B evidence exists for that exact entry: (1) a VerifiedBinding whose
identity matches the check identity (workflow + job + check-run identity,
not name similarity), (2) authority from a caller-supplied trusted issuer,
(3) evidence/provenance references, (4) validity window covering the reuse
moment, and (5) scope covering the boundary crossed (entering main, leaving
repository, or intake). Changed tree, changed workflow, expired validity, or
scope mismatch → recheck_required. Unauthorized/private/destructive/corrupt
→ protective_stop with reason preserved. Anything else → unresolved_unknown.

Current evidence state: Job B has issued no trusted issuers and no
VerifiedBindings for CI checks, so every entry remains UNKNOWN:

| Entry | B decision today | Evidence still needed |
|---|---|---|
| tests (7 required jobs) | unresolved_unknown | per-job VerifiedBinding + trusted issuer + validity/scope |
| guard (Repository guard) | unresolved_unknown | binding for guard identity, not tests identity |
| independent-authority | unresolved_unknown | binding; authority claims never reused on similarity |
| core-quality-observe sensors | unresolved_unknown (evidence reuse only) | binding as measurement evidence; sensors never gate |
| docs (leaving) | unresolved_unknown | binding scoped to leaving/publication boundary |
| genesis-endurance, heartbeat-propagation | unresolved_unknown (evidence only) | binding as experiment evidence |
| ci-fix-bot, issues, town-square, dependabot | not applicable / unresolved_unknown | automation, not checks; no reuse of check results |
| publish.disabled, update-docs.disabled | unresolved_unknown while disabled | re-enable decision first; then binding |

## Read-back verification proposal (proposal only, not implemented)

When something leaves the repository (docs publication via docs.yml; package
publication if publish is ever re-enabled by Adrien), a read-back step at the
same leaving boundary would: fetch the published artifact, compare its
identity/hash/version against the leaving record, and preserve the raw
comparison as evidence. Mismatch → protective_stop reason recorded, no
silent re-publish. This is a proposal for A/B/C integration review; no
workflow, gate, or setting is added in this section.

## Issue #222 reconnect-or-retire proof plan (plan only)

1. Confirm current workflow names live (Tests, Guard) vs ci-fix-bot listener.
2. On a throwaway test PR, introduce a known, harmless CI failure; observe
   whether the bot triggers, what it changes, and its permissions used.
3. Success criteria: triggers on the renamed workflows, proposes only
   in-scope fixes on a branch/PR, never bypasses required checks, raw logs
   preserved. Failure of any criterion → retire proposal to Adrien.
4. No deletion, disabling, permission, or settings change until Adrien
   decides on the proof evidence.

## Issue #240 sensor promotion evidence criteria (criteria only)

A report-only sensor (core-quality-observe lint/typecheck/coverage) may be
proposed for promotion only with: (a) a stable baseline over an agreed
window with raw results preserved, (b) false-positive rate measured against
the corresponding required check, (c) scope identity mapped (src/garvis vs
whole repo) with duplicate-purpose vs independent-coverage stated, (d)
protective-stop reason named, and (e) Adrien's explicit promotion decision.
Promotion never weakens or replaces an existing required check; until then
sensors measure at the front door and never gate.

## P00 audit corrections (supersede earlier wording where they conflict)

- Registry JSON now matches this document: all 13 entries unresolved_unknown
  for passport reuse (automation retains not_applicable functional class;
  sensors report-only evidence; disabled UNKNOWN). No eligibility claims.
- #222 corrected diagnosis: upstream failure detection exists (listeners:
  Tests, Guard, Deploy docs, Publish to PyPI, Issue Management); the bot is
  read-only, diagnoses and preserves repair evidence, cannot commit/push/
  branch/create PRs, and has no automatic PR notification path. Downstream
  repair delivery is disconnected. Proof plan tests: harmless failure on a
  disposable PR, listener triggers, diagnostic/artifact produced, originating
  PR notification (currently should not occur), permissions stay read-only,
  no repository mutation. Branch/PR creation is not a success criterion.
- independent-authority is an advisory authority-boundary pilot only:
  PR-controlled workflow definition, not independent approval, not a trusted
  or required gate, not an established protective control.
- Read-back evidence record fields: published artifact identity, expected
  identity/version, retrieved identity/version, expected/observed digest,
  retrieval location, observation timestamp, comparison result. Mismatch is
  a recorded protective stop; never automatic republication.
- #240 refinement: compare sensors and required checks on the same commit
  and equivalent scope (core sensors src/garvis vs broader required scope);
  promotion threshold declared by Adrien before evaluation.
- Validator now also asserts Dependabot/13-entry completeness, all eight
  required-check identity mappings, and passport UNKNOWN consistency.

## Refinement while Job B bindings are UNKNOWN (mapping/proposal only)

### Per-entry passport evidence checklist / template

Copy once per registry entry (13). Every field must be evidenced, not
inferred; any blank keeps the entry unresolved_unknown.

```text
entry_id: <tests|guard|core-quality-observe|independent-authority|ci-fix-bot|docs|genesis-endurance|heartbeat-propagation|issues|town-square|publish-disabled|update-docs-disabled|dependabot>
check_identity: {workflow_file, job_id, check_run_name, branch_protection_identity}
organization_subsection_engine: <from registry>
boundary_crossed: <entering_main|leaving_repository|intake|none_automation>
responsibility: <what it actually checks, from registry>
verified_binding_ref: UNKNOWN   # Job B VerifiedBinding id/reference
trusted_issuer: UNKNOWN         # caller-supplied; never invented
authority_evidence_ref: UNKNOWN
provenance_refs: [UNKNOWN]      # run ids, artifact refs, commit/tree sha
validity: {issued_at: UNKNOWN, expires_at: UNKNOWN, tree_sha: UNKNOWN, workflow_sha: UNKNOWN}
scope: UNKNOWN                  # must cover boundary_crossed
protective_stop_reason: <from registry>
duplicate_class: <duplicate_implementation|duplicate_purpose|legitimate_independent_coverage>
decision: unresolved_unknown    # allow_flow|recheck_required|protective_stop|unresolved_unknown
reviewer: UNKNOWN               # Adrien or delegate; date
```

Entry-specific notes: tests = one template per required job (7); guard =
Repository guard identity only; core-quality-observe/genesis/heartbeat =
evidence reuse only, never gating; independent-authority = advisory, no
reuse as approval; ci-fix-bot/issues/town-square/dependabot = automation,
not_applicable functional class, still UNKNOWN; disabled entries require a
re-enable decision before any binding; docs requires leaving-boundary scope.

### Read-back evidence record schema proposal (not implemented)

```json
{
  "schema": "garvis.checks.read-back-evidence.v1.proposal",
  "artifact_identity": "UNKNOWN",
  "expected": {"identity": "UNKNOWN", "version": "UNKNOWN", "digest": "UNKNOWN"},
  "retrieved": {"identity": "UNKNOWN", "version": "UNKNOWN", "digest": "UNKNOWN"},
  "retrieval_location": "UNKNOWN",
  "observed_at": "UNKNOWN",
  "leaving_record_ref": "UNKNOWN",
  "comparison_result": "unresolved_unknown",
  "protective_stop_reason": null,
  "raw_evidence_refs": []
}
```

comparison_result is one of match, mismatch_protective_stop,
unresolved_unknown. Mismatch never triggers automatic republication.

### Issue #222 disposable-PR proof steps (execute only on Adrien go)

1. Create disposable branch/PR clearly labelled proof-only; harmless,
   reversible failure in one required check (e.g. deliberate lint error in a
   throwaway file); record PR URL, head SHA, failing check identity.
2. Observe ci-fix-bot workflow_run: listener triggered? run URL, conclusion,
   diagnostic/artifact produced? Preserve raw logs/artifact refs.
3. Confirm originating PR notification: expected none today; record actual.
4. Confirm permissions read-only and zero repository mutation (no commits,
   branches, PRs, comments by the bot beyond evidence artifacts).
5. Repeat once with Guard failure if Adrien wants both listeners proven.
6. Close disposable PR without merging; do not delete branches without
   Adrien direction; report evidence table: trigger/artifact/notification/
   mutation, each pass/fail/unknown.
7. Decision for Adrien: reconnect downstream delivery (separate authorized
   job), keep evidence-only, or retire. No settings/permissions change in
   the proof itself.

### Issue #240 baseline/threshold worksheet (Adrien decision)

| Sensor | Required counterpart | Scope pair | Baseline window (Adrien sets) | Same-commit pairs n | Sensor fail / required pass | Sensor pass / required fail | False-positive rate | Threshold (Adrien sets before evaluation) | Decision |
|---|---|---|---|---|---|---|---|---|---|
| PSP-009 lint sensor | lint | src/garvis vs repo | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | pending |
| PSP-010 typecheck sensor | typecheck | src/garvis vs repo | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | pending |
| Coverage sensor | tests/garvis-tests | src/garvis vs repo | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | pending |
| build-docs (PSP-011 history) | build-docs | docs vs docs | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | pending |

Rules: raw results preserved; same commit + equivalent scope only;
disagreement across different scopes is measurement evidence, not sensor
failure; promotion never weakens/replaces a required check; sensors stay
report-only until Adrien fills threshold + decision.

## Final P00 refinement corrections (retractions are explicit)

- Binding granularity: 13 registry entries is not the binding count. The
  tests workflow's seven required jobs need seven independently identifiable
  passport bindings; one tests.yml binding never implies all seven. Same for
  any multi-job workflow.
- Retracted earlier statements: tests/guard are NOT eligible if unchanged
  (UNKNOWN); independent-authority does NOT verify authority or protect
  (advisory pilot); ci-fix-bot is NOT a renamed-listener fix attempter
  (upstream detection exists, downstream delivery disconnected, read-only);
  build-docs is NOT a current sensor (PSP-011 historical ablation;
  build-docs remains required). Inventory protective-stop for
  independent-authority is none/advisory, as in the registry JSON.
- Read-back: unavailable/incomplete retrieval = unresolved_unknown; match =
  all identity/version/digest comparisons match; mismatch_protective_stop =
  observed contradiction. Missing evidence is never a match or mismatch.
- #222 proof additionally records whether the bot initiated any write
  operation; disposable PR stays unmerged; execution only on Adrien go.
- #240 measurement definition: FPR = (sensor fail and required pass) /
  (all required-pass observations), equivalent-scope paired observations
  only. Sensor pass + required fail is a separate false-negative count.
  PSP-011/build-docs row is historical ablation evidence, not a promotion
  candidate. No threshold or sample count invented.

## P00 improvement: placement matrix (classifications, not gates)

Existence ≠ execution ≠ verification: a workflow file existing does not prove
it ran; a run completing does not prove its result was verified; a verified
result does not prove passport reuse. Each row states all three separately.
This matrix classifies; it adds no gate, registry, or setting.

| # | Entry | Classification | Placement | Exists | Executes | Verified | Passport |
|---|---|---|---|---|---|---|---|
| 1 | tests (7 jobs) | required front-door checks | entering main | yes | on PR | required status | UNKNOWN x7 bindings |
| 2 | guard | required front-door check | entering main | yes | on PR | required status | UNKNOWN |
| 3 | core-quality-observe | report-only sensors | front door, non-gating | yes | on PR | informational only | UNKNOWN evidence |
| 4 | independent-authority | advisory pilot | authority boundary, non-gating | yes | on PR | advisory only | UNKNOWN |
| 5 | ci-fix-bot | repair-evidence automation | after front door | yes | on workflow_run | downstream disconnected | n/a UNKNOWN |
| 6 | docs | leaving-boundary publication | leaving repository | yes | manual dispatch | build-docs required separately | UNKNOWN |
| 7 | genesis-endurance | experiment evidence | experiment boundary | yes | scheduled/manual | artifact evidence | UNKNOWN evidence |
| 8 | heartbeat-propagation | experiment evidence | subsection boundary | yes | path-filtered PR | artifact evidence | UNKNOWN evidence |
| 9 | issues | intake automation | issue front door | yes | issue events | not a code check | n/a UNKNOWN |
| 10 | town-square | surface automation | subsection boundary | yes | surface events | not a merge check | n/a UNKNOWN |
| 11 | publish.disabled | disabled leaving boundary | not active | file only | no | no | UNKNOWN disabled |
| 12 | update-docs.disabled | disabled automation | not active | file only | no | no | UNKNOWN disabled |
| 13 | dependabot | dependency-intake automation | intake front door | yes | scheduled | PRs verified by required checks | n/a UNKNOWN |

### Read-back: proposed / actual / execution / report

- Proposed: schema + leaving-boundary design in this document (proposal only).
- Actual: no read-back mechanism exists in the repository today.
- Execution: none; no workflow, gate, or setting added or run.
- Report: any future execution must emit the evidence record; absence of a
  record is unresolved_unknown, never match or mismatch.

### Traceability #222 / #240

| Item | Source | Classification here | Evidence state | Next decision owner |
|---|---|---|---|---|
| #222 ci-fix-bot | issue #222 + ci-fix-bot.yml | downstream repair delivery disconnected; read-only evidence automation | upstream listeners exist; notification/mutation unproven | Adrien: proof go, reconnect, evidence-only, or retire |
| #240 PSP-009 lint | issue #240 + core-quality-observe | report-only sensor | baseline UNKNOWN | Adrien: window/threshold |
| #240 PSP-010 typecheck | issue #240 + core-quality-observe | report-only sensor | baseline UNKNOWN | Adrien: window/threshold |
| #240 PSP-011 build-docs | issue #240 history | historical ablation; build-docs required today | restored, zero-file diff | none; not a promotion candidate |
