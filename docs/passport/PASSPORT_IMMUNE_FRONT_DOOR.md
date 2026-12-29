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
scope**. A hash/digest alone is never authorization: it shows an artifact
matches, never who may do what.

Schema: `PASSPORT_SCHEMA` (`passport-immune/1`) in
`src/garvis/passport_immune.py`; strict round-trip via
`Passport.to_dict()` / `Passport.from_dict()`.

No production keys or trusted issuers are invented: trust is supplied by
the caller (`trusted_issuers`), and with none named nothing is authorized
by default. The 19 historical passports are **not** claimed recovered;
identities/addresses remain `UNKNOWN` unless live evidence proves them,
and an `UNKNOWN` identity protectively stops at the front door.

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
