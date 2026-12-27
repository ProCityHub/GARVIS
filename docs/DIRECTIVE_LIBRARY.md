# GARVIS Directive Library

Canonical register of directive sources across ProCityHub repositories. [PRIME_INDEX.md](PRIME_INDEX.md) remains the single index; this file is its Section 10 register (corrected 2026-12-27; link placed at end of PRIME_INDEX by PR #229). Original directive files remain authoritative — this register points to them, it does not replace them.

Created 2026-12-27 under Adrien's authorization, design proposed by ChatGPT in P00.

## Registration rules

- Assign a stable `DIR-GARVIS-####` ID only after verifying a distinct directive; IDs survive file moves.
- Record authority and status only when supported by source evidence; use `UNKNOWN` for unverified fields, never invent.
- Preserve original files; append corrections and redirections.
- A directory or search pattern is a discovery location, not a verified directive.
- Hashes establish integrity, not truth or authority.
- P00 mirror: ID, title, canonical GitHub path, status, authority, last verified date only. P00 is navigation, not a second authority.
- Preserve complete repository-relative paths, including the `docs/` prefix. A relative link inside `docs/` (e.g. `directives/MASTER_DIRECTIVE.md`) is not a repository-root path (`docs/directives/MASTER_DIRECTIVE.md`). On 2026-12-27 a wrong-prefix fetch returned 404 while the correct path was FOUND; record attempted and corrected paths separately.

## Status definitions

- `ACTIVE` — verified current directive.
- `PROPOSED` — explicitly proposed, not established as active.
- `SUPERSEDED` — explicitly replaced by another directive.
- `RETIRED` — explicitly withdrawn.
- `UNKNOWN` — insufficient evidence to classify.

## Directive register

| ID | Title / Source | Canonical path | Scope | Authority | Status | Redirect | Evidence |
|---|---|---|---|---|---|---|---|
| UNKNOWN | GARVIS_MASTER_DIRECTIVE_v5.md | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | PRIME_INDEX.md Section 10 |
| UNKNOWN | GARVIS AGENTS.md | `AGENTS.md` (verify) | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | GitHub discovery 2026-12-27 |
| UNKNOWN | Hypercube Heartbeat DIRECTIVES.md | `hypercubeheartbeat/docs/DIRECTIVES.md` | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | GitHub discovery 2026-12-27 |
| UNKNOWN | GARVIS directive source | `wormhole-conscience-bridge/src/lib/garvisDirective.ts` | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | GitHub discovery 2026-12-27 |
| UNKNOWN | THUNDERBIRD directive sources | `THUNDERBIRD/docs/` (exact files UNKNOWN) | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | GitHub discovery 2026-12-27 |

Rows above are discovery leads, not verified active directives. Inspect each source, then assign IDs.

## Discovery locations — not yet registered

- `docs/authority/` — directory; individual files require inspection.
- `docs/plans/*DIRECTIVE*` — search pattern; exact files require inspection.

## Redirection history

| Date | ID | Previous path | Canonical path | Evidence |
|---|---|---|---|---|
| UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | No verified redirection receipt |

## Verification notes

- `docs/PRIME_INDEX.md` — existing canonical index (verified 2026-12-27).
- `docs/COGNITIVE_MAP.md` — existing cognitive map; not a directive register.
- No `MASTER_INDEX` found in read-only discovery 2026-12-27; do not create a competing index.
- Source inspection 2026-12-27 (ChatGPT P00, exact-address checks): GARVIS `AGENTS.md` FOUND, exact title reported as "GARVIS — Agent Instructions"; authority/status classification remains UNKNOWN and no `DIR-GARVIS-####` ID was assigned. NOT FOUND at the supplied addresses: `GARVIS_MASTER_DIRECTIVE_v5.md`, `hypercubeheartbeat/docs/DIRECTIVES.md`, `wormhole-conscience-bridge/src/lib/garvisDirective.ts`, `THUNDERBIRD/docs/` — those rows remain UNKNOWN discovery leads.
- Fresh P00 retrieval after path repair 2026-12-27: 3/3 paths and titles, 8/9 attributes (`docs/PRIME_INDEX.md` has no explicit status field).
- Register status: INCOMPLETE — source inspection and canonical-path verification required.
