# DIR-GARVIS-0001.04 — Addressing and Retrieval

Status: PROPOSED (2026-12-27). Parent: `docs/directives/MASTER_DIRECTIVE.md` (DIR-GARVIS-0001). This subdirective defines how records are addressed and retrieved. It does not assign authority, and it does not prove that retrieval succeeded in any particular system.

## 1. One record, one canonical address

- Every filed record has exactly one canonical repository-relative path, preserved complete, including directory prefixes such as `docs/`.
- A relative link inside a directory is not a repository-root path. Example: `directives/MASTER_DIRECTIVE.md` resolves inside `docs/`; the repository-root path is `docs/directives/MASTER_DIRECTIVE.md`.
- Titles, search snippets, and memory are navigation aids. The canonical path is the address; the file at that path is the evidence.

## 2. Retrieval procedure

1. State the complete repository-relative path before fetching.
2. Fetch the file at that exact path on the stated branch (normally `main`).
3. Report path, exact title, and status as shown in the retrieved file. A status field that does not exist is reported as absent, not invented.
4. On a 404 or missing result: do not guess a new path silently. Inspect the parent directory listing, record the attempted path and the corrected path separately, then fetch the corrected path.
5. If the record still cannot be retrieved, report `UNKNOWN`.

## 3. Stored, retrieved, applied

- Stored: the record exists at its canonical address.
- Retrieved: a fresh reader fetched it and reported path, title, and status from the file itself.
- Applied: a later action demonstrably used the retrieved record.

These three states are distinct. Evidence for one is not evidence for the others.

## 4. Fresh retrieval test

- Run in a new conversation with no supplied answers.
- Score path, title, and status separately (n/3 items; attribute count stated).
- A wrong-prefix fetch is a retrieval failure of that attempt, even when the file exists at the correct path; log both paths.
- Receipt example (2026-12-27): two fresh P00 attempts scored 2/3 after fetching `directives/MASTER_DIRECTIVE.md` (404); after path repair, a fresh attempt scored 3/3 paths and titles, 8/9 attributes, with the absent status field of `docs/PRIME_INDEX.md` reported honestly.

## 5. UNKNOWN

Unretrieved, uninspected, or unverified fields remain `UNKNOWN`. Never reconstruct a record from memory and present it as retrieved.
