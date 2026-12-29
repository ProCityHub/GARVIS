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
