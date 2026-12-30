# Passport / immune front-door check

Job B of 5 — the passport/immune section only. Organization foundation, CI
classification, claims inventory, and queue merges belong to the parallel
jobs and are not built here.

Authority: Adrien is final authority. ChatGPT (P00) is architect/auditor.
BeBeChow is builder/general contractor in VS Code/GitHub.

## Metaphor, in totality

Organ, blood, immune, DNA, fuse, valve, corner node, capacitor, and front
door are metaphors in totality — not literal biology, and not an unlimited
bypass. Order of thought: light → propagation → reality → definition →
understanding → prediction. Do not map, predict, or gate first.

## The rule

- Allowed propagation inside a respected organization/subsection flows
  undisturbed. No check or measurement between the lines.
- The respected check sits only at the front door of a respected
  organization/organ/subsection/engine, at the destination, or when
  leaving a respected organization/repository/subsection.
- If something is stopped, preserve the good reason. Protective stops
  remain for unauthorized, private, destructive, corrupt/mismatched, and
  recovery cases.
- A tripped/failing check is system/measurement evidence, not automatically
  failure of what propagates. Checks gate merges/boundaries, not
  construction.

## Passport

A passport is **identity + authority + evidence + provenance + validity +
scope + authorized destination**. A hash/digest alone is never authorization: it shows an artifact
matches, never who may do what.

Schema: `PASSPORT_SCHEMA` (`passport-immune/1`) in
`src/garvis/passport_immune.py`; strict round-trip via
`Passport.to_dict()` / `Passport.from_dict()`.

No production keys or trusted issuers are invented: trust is supplied by
the caller (`trusted_issuers`), and with none named nothing is authorized
by default. The 19 historical passports are **not** claimed recovered;
identities/addresses remain `UNKNOWN` unless live evidence proves them,
and an `UNKNOWN` identity is `unresolved_unknown` at the front door (not authorized, distinct from a protective stop). Shared-status policy: only VERIFIED/DEFINED pass; CONTRADICTED stops; every other status is unresolved. Artifact digest must be UNKNOWN or sha256:<64 lowercase hex>.

## Reuse and recheck

A passed front-door check issues a `VerifiedBinding` (fingerprint over the
whole binding, for change detection only). An unchanged verified binding
is reused (`allow_reused`) without rechecking every internal step.
Recheck (`recheck_required`, naming the changed fields) only when
identity, authority, artifact, scope, expiry, revocation, contradiction,
or policy changes.

## Decisions

| Decision | Meaning |
|---|---|
| `allow_flow` | Inside respected bounds; flow undisturbed |
| `allow_checked` | Passed the front-door check; binding issued |
| `allow_reused` | Unchanged verified binding reused |
| `recheck_required` | Binding/policy changed; recheck named fields |
| `unresolved_unknown` | Identity/destination/boundary/trust/references/status unresolved; UNKNOWN preserved, not authorized |
| `protective_stop` | Unauthorized/private/destructive/corrupt/mismatched/recovery; reason preserved |

## Files (disjoint from parallel jobs)

- `src/garvis/passport_immune.py` — schema, validation, binding reuse
- `tests/test_passport_immune.py` — front door, flow, reuse, stops
- `docs/passport/PASSPORT_IMMUNE_FRONT_DOOR.md` — this spec

## Shared interface (Job A) and P00 audit adjustments

- Job A (PR #272, `docs/organization/README.md`) publishes identity /
  version / relationship / opaque passport-reference; FD09: passport
  policy belongs to this Job B. B reuses that contract and the parallel
  `FrontDoorPassport`/`FrontDoorRegistry` artifact (draft PR #271) via
  `from_front_door_passport` — no competing registry or silent schema
  replacement. Formal proposal: shared passport gains optional
  issuer/authority/scope/validity/classification/revocation/policy/
  destination fields, or B's grant remains a separate record referencing
  `passport_id` + `version` + `content_sha256`. Integration A → B → C;
  dependent integration/merge held until A reconciles and ChatGPT audits.
- P00 audit (ADJUST, applied): authorized destination required when
  leaving/at destination; exact scope only (no wildcard);
  authority/evidence/provenance references must be caller-verified or
  `unresolved_unknown`; binding fingerprint covers issued_at, revoked,
  contradictions, destinations; strict schema validation; explicit
  `Boundary` state (omission = `unresolved_unknown`, never inferred);
  every verdict carries a measurement record (observed / tripped /
  boundary_permits / propagation_preserved).

Decision addendum: `unresolved_unknown` = identity/destination/boundary/trust/references not yet resolved (UNKNOWN preserved, not authorized, distinct from a protective stop); passport definition includes authorized destinations. Absent caller trust is unresolved; positively untrusted issuer is a protective stop.

## Distinctions (subject / issuer / passport / binding / contract)

- Subject: the observed object. Verified against PR #271/#272: Job A's
  `passport_id` is that object's identity (address = passport_id +
  version), so `subject_id = passport_id` names the object subject, not a
  separate credential identity. Correction applied: `shared_version` and
  `shared_status` now carry version/status continuity into the binding;
  A's raw lowercase-hex `content_sha256` is normalized to
  `sha256:<hex>`; enum object_kind/status are unwrapped to values.
- Issuer: who issued the B grant; distinct from subject, caller-trusted
  or unresolved/stopped. Passport: the shared identity record plus B
  grant. Binding: the verified snapshot/fingerprint reused across front
  doors. Contract_version (`passport-immune/1`): B grant schema version,
  distinct from shared_version and policy_version; changing it rechecks.
- Stages, recorded in every measurement: identified → recognized →
  valid → bound → scope → authorized. Unknown is not trusted; valid is
  not unrestricted; identified is not authorized.

## Integration preparation (A → B, merge held)

Live at preparation: A PR #272 open (16 commits, head ad5c7cc), A PR #271
draft (3 commits, head d671721, 12/15 checks OK), B PR #275 draft based on
main cc6554b. Rebase plan when A merges: (1) fetch merged main, rebase
`feat/passport-immune-front-door-20261228` onto it — B files are disjoint
from A files (`src/garvis/front_door.py`, `tests/garvis/test_front_door.py`,
`docs/organization/*`), so conflicts are not expected; any conflict in B's
3 files is resolved in B, never by editing A files. (2) Run
`test_shared_front_door_contract_when_job_a_present` unskipped — it already
constructs the real `FrontDoorPassport` with `ObjectKind`/`PassportStatus`
enums, int version, and hex64 digest, and asserts the adapter rejects
non-shared objects. (3) Re-run full B test file; fix only in-scope trips.
(4) Update PR #275 receipt, P00 final audit, leave draft only when required
checks pass and Adrien approves merge.

Design unknowns (recorded in `INTEGRATION_UNKNOWNS`, not invented): trusted
issuer source/rotation; binding issuance authority and signing/key custody;
revocation feed/freshness; binding persistence/cross-process reuse; grant
storage (shared fields vs separate signed record); destination registry
source. Until decided, callers supply trusted issuers and verified
reference sets, and bindings are in-memory only.
Snapshot refresh (P00 audit): A PR #272 had advanced to head bd7bdbc, 18 commits, at audit time; #271 (garvis.front_door implementation) is the direct code dependency, #272 is organization documentation/interface. Adapter strict validation now applies on every construction path.

## Design options for Adrien decision (no production keys/registry invented)

### Trusted issuer source

| Option | Shape | Trade-off |
|---|---|---|
| T1 Caller allowlist (current) | Caller supplies `trusted_issuers` set per check | Simplest, no registry; trust quality is caller's problem, rotation is config |
| T2 Signed issuer record | Issuer record referencing shared passport_id+version, verified by caller-supplied verifier | Portable evidence; needs signing/key custody decision |
| T3 Job A organization registry | A owns issuer identity in front-door registry; B only consumes | Single source of truth; B blocked on A interface, no B registry |

Recommendation: T1 now, T3 as target if A accepts ownership; T2 only with an explicit key-custody decision. Decision needed: who may name a trusted issuer, and how rotation/revocation propagates.

### Binding issuance

| Option | Shape | Trade-off |
|---|---|---|
| B1 In-memory binding (current) | `check_passport` returns VerifiedBinding snapshot | No persistence risk; reuse only within process/caller custody |
| B2 Signed binding record | Binding serialized + signed by issuance authority | Cross-process reuse; needs signing/key custody + replay rules |
| B3 Append-only binding store | Bindings persisted by an owner (not B registry) with revocation feed | Audit/recovery; storage, freshness, privacy decisions |

Recommendation: B1 until issuance authority is decided; B2/B3 only with replay, expiry, revocation-freshness, and custody rules. Contrary cases tested: forged/untrusted issuer, issuer rotation removing trust, binding replay at another boundary, expired binding reuse, tampered binding snapshot.

## Decision receipt template (Adrien)

Provisional until decided: T1 caller allowlist + B1 in-memory binding.

```text
DIRECTIVE: Job B trusted issuer / binding issuance decision
DECISION: T[1|2|3] + B[1|2|3]  (or keep T1/B1 provisional)
DECIDED BY: Adrien  DATE: ____  PR: #275 head ____
TRUSTED ISSUER SOURCE: ____  ROTATION/REVOCATION: ____
BINDING ISSUANCE AUTHORITY: ____  SIGNING/KEY CUSTODY: ____ / none
REPLAY / EXPIRY / FRESHNESS RULES: ____
GRANT STORAGE: shared fields / separate signed record / UNKNOWN
DESTINATION REGISTRY SOURCE: ____ / UNKNOWN
EVIDENCE: ____  DEVIATION FROM T1/B1: ____
OPEN ITEMS: ____  NEXT ACTION: ____
```

No option is implemented beyond T1/B1 until this receipt is decided.

## Decision receipt — Adrien, 2026-12-28

```text
DIRECTIVE: Job B trusted issuer / binding issuance decision
DECISION: T3 Job A registry later; T1 caller allowlist + B1 in-memory now
DECIDED BY: Adrien  DATE: 2026-12-28  PR: #275 (draft, merge held A→B)
TRUSTED ISSUER SOURCE: caller allowlist now; Job A registry later
ROTATION/REVOCATION: UNKNOWN until T3 interface
BINDING ISSUANCE AUTHORITY: in-memory check_passport binding now
SIGNING/KEY CUSTODY: none — no production keys invented
REPLAY / EXPIRY / FRESHNESS RULES: boundary-bound reuse, expiry stops,
fingerprint/snapshot and verified_at sanity verified before reuse
GRANT STORAGE: UNKNOWN  DESTINATION REGISTRY SOURCE: UNKNOWN
EVIDENCE: PR #275 receipts, P00 source-level pass
DEVIATION FROM T1/B1: none now; T3 is target, not implemented
OPEN ITEMS: A registry ownership/interface, rebase, unskipped test, CI
NEXT ACTION: keep T1/B1 provisional; A merges → rebase → integrate T3 when A exposes it
```


## Binding snapshot recheck clarification (P00 audit)

Any change to any entry in the complete binding snapshot (`BINDING_FIELDS`) requires recheck before reuse — not only identity/authority/artifact/scope/expiry/revocation/contradiction/policy. The full snapshot covers passport and subject identity, issuer, shared version and shared status, authority/evidence/provenance references, scope, authorized destinations, artifact digest, issued/expiry timestamps, policy version, contract version, classification, revoked flag, and contradictions. Destination, classification, issuer, shared status/version, and timestamp changes therefore also force `RECHECK_REQUIRED`.


## Rebase preparation — main moved (2026-12-28)

Live check: B base `cc6554b`; current main `59fe549` (merge PR #249, actions/checkout 4→7). Main is 5 commits / 11 files ahead of B base: 10 `.github/workflows/*.yml` checkout bumps plus `docs/audit-exceptions/PR249.md`. None overlaps B's 3 files (`src/garvis/passport_immune.py`, `tests/test_passport_immune.py`, this spec), so rebasing onto current main is expected conflict-free. Do not use GitHub "Update branch" merge commit; rebase at integration after Job A merges (A→B order), then run the shared-contract test unskipped, full B tests, and completed CI on the exact rebased head. T1 caller allowlist + B1 in-memory remain current; T3 Job A registry remains later target, not implemented.


Job A snapshot freshness (P00 ADJUST, 2026-12-28): earlier #272 references in this spec (`ad5c7cc`, `bd7bdbc`) are historical audit snapshots, not current state. Latest live check 2026-12-28: PR #272 open, 29 commits, head `1761c4f`; PR #271 draft, 3 commits, head `d671721`. Re-verify live at integration; do not treat any snapshot here as current after that date.


Duplicate-entry semantics (P00 ADJUST): duplicate scope or authorized-destination entries are accepted as redundant values; they grant no additional authority. Exact matching still applies — no trimming, case-folding, or slash normalization.

Job A reconciliation (2026-12-28): earlier observation #272 open, 32 commits, head `76125f8`; later live observation #272 open, 34 commits, head `b89f6b3`. Both preserved; the later state supersedes as snapshot only — re-verify live at integration. CI accounting: PR page showed 2 queued / 8 expected checks at head `89f9b67`; P00 retrieved 4 queued workflow runs. Queued/expected is not completed CI.


Empty-reference contract (P00 round 3 ADJUST): empty or missing evidence/provenance references remain `UNRESOLVED_UNKNOWN` — never interpreted as verified, and not silently converted to a protective stop. Confirm the reference contract with Job A at integration.

Job A reconciliation update (2026-12-28): #272 open, 35 commits, head `7461787` (merge main into A branch), superseding `76125f8`/32 and `b89f6b3`/34 snapshots. Re-verify live at integration.


## Reference contract preparation for Job A integration

B current contract (round 4 tests): authority/evidence/provenance references are separate namespaces and do not cross-verify; every listed reference must be caller-verified (one unverified among verified is unresolved); exact matching only (whitespace, case, `UNKNOWN`, and empty strings are unverified); duplicates are redundant and grant nothing; empty authority references stop; empty/missing evidence or provenance references remain unresolved, never verified.

Confirm with Job A at integration: reference format and namespace ownership; how shared `evidence_refs` map to authority/provenance (adapter currently reuses evidence only); who verifies each namespace and freshness/revocation source; whether empty evidence/provenance is ever legitimate; duplicate and ordering semantics in the shared record. Until confirmed, B keeps caller-verified sets (T1) and invents no registry.

Job A reconciliation update (2026-12-28): #272 open, 37 commits, head `74545df`, superseding `7461787`/35. Re-verify live at integration.


## Job A reference answers — proposal, implementation unverified (0/5)

Recorded 2026-12-28 as proposal only; **0 of 5 implementation-verified**. Do not treat any item as confirmed contract until verified against merged Job A code/tests:

1. Authority reference: namespace owner/name/version — UNKNOWN.
2. Evidence reference: source/head/date/owner — UNKNOWN.
3. Verifier: exact head/base freshness and revocation — UNKNOWN.
4. Empty list `[]` is distinct from absent; unknown does not pass.
5. Duplicates: dedupe with stable order proposed; conflict behaviour UNKNOWN.

B keeps T1 caller-verified exact matching meanwhile; version/date-suffixed references are unverified until the contract lands.

## Integration preparation snapshot — 2026-12-28 (live-verified)

Division: Job B passport/immune PR #275; ChatGPT P00 audit; DeepSeek fallback architect; BeBeChow GC; Adrien final authority. Merge held A first.

- Job A PR #272: open, 52 commits, head a9e9fc0, 8 files, latest-head checks 0/15 OK. Executable namespace validator added; P00 interface audit pending. Note: validator may make reference grammar (owner/name@version) implementation-verifiable at integration — re-verify against merged code, do not assume.
- Job A PR #271: draft, 3 commits, head d671721, 12/15 checks OK, 3 failing required checks (garvis-tests, old_versions, tests). FrontDoorPassport/Registry code dependency not merge-ready.
- Job B PR #275: draft, head 96724ad, 67 commits, base cc6554b, 3 disjoint files, CI queued not verified.
- Reference proposal remains 0/5 implementation-verified until merged Job A code/tests prove each item.
- Integration sequence unchanged: A merges → fetch post-A main → rebase B (no merge commit, no Update branch) → verify 5 reference items against merged A → run shared-contract test unskipped → full B suite → exact-SHA CI → P00 final audit → Adrien merge decision.
- Contrary integration risks: A validator grammar may reject B fixture references (authority:test-1 style) at the shared boundary; adapter subject_type from object_kind must match A enum values; shared_status VERIFIED/DEFINED policy must reconcile with A PassportStatus; duplicate/order semantics still proposal.

## Per-reference verification matrix (DeepSeek filing 04 ADJUST)

Record each item verified/unverified with exact merged Job A commit at integration. All remain UNVERIFIED (0/5) until then.

| # | Reference item | Status | Evidence required |
|---|---|---|---|
| 1 | Authority namespace owner/name/version | UNVERIFIED | Merged A validator accepts/rejects grammar in unskipped test |
| 2 | Evidence source/head/date/owner | UNVERIFIED | Merged A evidence object shape in adapter test |
| 3 | Verifier exact head/base freshness + revocation | UNVERIFIED | Merged A verifier behaviour, stale-head contrary test |
| 4 | Empty [] distinct from absent, unknown not pass | UNVERIFIED | Merged A empty/absent semantics test |
| 5 | Duplicates dedupe stable order, conflict behaviour | UNVERIFIED | Merged A duplicate/order test; B duplicate-no-extra-authority and scope-order binding tests prepared |

Prepared unskipped assertions (importorskip until A merges): adapter identity/subject_type/shared_version/digest/evidence preservation; shared_status policy pinned for every PassportStatus; duplicate evidence refs grant no extra authority and one unverified ref stays unresolved; scope order changes binding fingerprint.

## Doctrine subsections (DeepSeek Revised v2 toppings)

### B.1.1 Front-door scope
Passport validation applies at the front door, destination, leaving, and read-back only. Internal propagation inside a respected organization flows undisturbed (ALLOW_FLOW). Protective classification/contract integrity gates may fire inside; they are passport-field integrity checks, not internal-hop re-checks.

### B.1.2 Authority and evidence
Hash alone is not authorization. Empty authority stops; empty evidence/provenance stays unresolved. _make_binding is private to B1 and never issuance authority.

### B.1.3 Destination states
Absent destination is allowed and recorded explicitly as absent; UNKNOWN is unresolved and never collapses to absent or trusted. destination_state preserves the distinction.

### B.1.4 Measurement provenance
Stage evidence is per-gate; decision output is an aggregate view only and is never the source of stage evidence.

### B.1.5 Binding lifetime
max_binding_age is optional; None means "no expiry declared" and is recorded as such in binding_lifetime, not as infinite trust or UNKNOWN. B1 binding reuse always revalidates fully.

### Carryover
Job A merge precondition; per-ref 5/5 recording at rebased head; skip=0/collected-count evidence; exact-SHA CI; P00 re-audit; loop toppings deferred non-blocking.
