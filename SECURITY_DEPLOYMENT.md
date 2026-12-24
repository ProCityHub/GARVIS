# GARVIS independent authority — staged deployment (2026-12-14)

Creator and sole merge authority: Adrien D. Thomas.
Status: ADVISORY-ONLY PILOT — **NOT INDEPENDENT APPROVAL AND NOT AN ENFORCED SECURITY GATE**.

## Verified public-repository facts

The BINARYBRAIN ruleset (ID 9645005) is active and requires Repository guard,
garvis-tests, typecheck, lint, tests, garvis-package, build-docs, old_versions.
It requires zero approving reviews, does not require code-owner review, and
lists no bypass actors (read-only GitHub inspection on December 14, 2026).

GitHub began blocking pull_request_target events by default in affected public
repositories on December 2, 2026. The effective event policy for GARVIS was not
verified. Source:
https://github.blog/changelog/2026-12-02-github-actions-will-block-pull-request-target-by-default-in-affected-public-repo/

## What this branch stages

1. trusted_authority.py: standard-library policy evaluator treating all pull
   request files, metadata, labels and body as untrusted data. It reads the
   base-branch ledgers, checks both sides of renames, handles missing files and
   API pagination fail-closed, rejects frozen changes and HOLD signals, and
   preserves existing claim/retraction boundary tests.
2. independent-authority.yml: advisory-only pull_request pilot workflow. Because pull_request uses the PR-head workflow definition, it is PR-controlled;
   a passing run is not independent approval and must not be made a required merge gate. It uses a read-only token and checks out base policy only, with no PR code executed.
3. guard.yml: retain required "Repository guard" as legacy compatibility;
   remove ungoverned ci-fix-bot code from the guard, make token read-only, and
   disable persisted credentials. This workflow is PR-controlled and therefore
   remains inadequate as an independent authorization boundary.
4. GOV ledger: include the ledger itself, CI configuration and ci-fix-bot.
5. core-quality-observe.yml and separate mypy/coverage configs: report-only
   measurement of src/garvis. No invented baseline and no new coverage floor.
6. tests/garvis/test_trusted_authority.py: 26 local policy regression fixtures.

## Deliberate unresolved authorization block

The pilot **rejects all governed changes** until there is a separately
authenticated, narrowly scoped, expiring human-issued grant. An
AUDIT-EXCEPTION commit trailer is a declaration, not an authentic approval.
Do not mark this pilot as a required check before a trusted producer and a functioning real grant
mechanism is integrated: otherwise legitimate governed PRs may deadlock.

Shared-account automation cannot prove that Adrien authorized an event. Use a
distinct bot identity without merge rights, and keep Adrien's final merge
approval separately attributable.

## Activation gates: all currently UNVERIFIED

- Provide a trusted producer (for example, an
  organization-enforced required workflow or trusted GitHub App check) whose definition and result a PR cannot control. The current pull_request pilot does not satisfy this gate.
- Prove the trusted producer's check attaches to the correct current PR merge decision,
  remains current after edits and labels, and cannot be spoofed by a PR job.
- Implement authenticated, PR/head-SHA/path/expiry-scoped human grants.
- Conduct adversarial PR tests on a scratch repository; test workflow
  spoofing, missing data, stale green status, rename evasion, and HOLD changes.
- Verify actual complete test run, core lint/types/coverage measurements and
  the final status of the mandatory Repository guard.
- Only after a trusted producer exists, update BINARYBRAIN required checks, without removing the current
  required guard prematurely; verify direct-push restrictions.

No changes to the OAB/RSI math, heartbeat records, preregistrations, frozen
evidence, or status claims were intended.

Do not enforce this advisory pilot without Adrien's explicit review.
