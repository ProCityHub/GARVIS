# Proposed main-branch review requirement

**Status:** Proposal for review only. This document does not change GitHub settings, branch protection, rulesets, collaborators, or permissions.

## Observed finding

The live GARVIS main ruleset inspected for ADRIEN-GITHUB-AUDIT-AND-VSCODE-001 required pull requests, required status checks, and review-thread resolution, but reported `required_approving_review_count = 0`.

This means the ruleset did not itself require an approving review. It does not remove Adrien's documented sole final merge authority.

## Proposed rule

For the `main` branch, require at least **one approving review** before merge, in addition to the existing PR requirement, required status checks, and review-thread resolution.

The required checks observed in the audit were:

- Repository guard
- garvis-tests
- typecheck
- lint
- tests
- garvis-package
- build-docs
- old_versions

Reviewers must confirm that these contexts remain correct and are still emitted by the intended workflows before any settings change is considered.

## Authority and separation of duties

- Adrien D. Thomas retains sole final merge authority under `governance/AUTHORITY.md`.
- This PR documents a proposal; it does not implement a ruleset change.
- A reviewer must not approve their own pull request.
- A required review is an additional control, not a transfer of final authority.
- Any actual ruleset, branch-protection, collaborator, or permission change requires separate explicit authorization from Adrien after review of this proposal.

## Risks and open decisions

1. Adrien must decide whether one approval is required and which eligible reviewer(s) may provide it.
2. Reviewers must confirm the status-check list and whether any checks are redundant, missing, or stale.
3. Reviewers must verify the effective ruleset and bypass actors before proposing a settings change.
4. This document must not be interpreted as authorization to change GitHub settings.

## Verification and rollback

Verify this document against the current live ruleset and check names. No settings are changed by this document. If the proposal is not accepted, close the PR without merging; if later merged and subsequently rejected, revert this documentation-only change. Preserve the audit finding in history.
