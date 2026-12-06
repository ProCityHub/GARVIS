# GARVIS native evidence candidate — MASTER DIRECTIVE 666

Framework architect: Adrien D. Thomas / ProCityHub.

Pinned baseline: `ProCityHub/GARVIS@ce826f2f5045f8095ca296fd731734ef73d08d03`, branch `directive-666-native-genesis-x`. Local reconstructed subset, not a full checkout. The 15 original Python source/test blob identities and the MIT license were checked against the exact GitHub checkpoint; the original canonical mathematics and license are unchanged.

## Changes

- Correct the CLI test working directory for src-layout repositories; the subprocess still uses `-E -S`.
- `directive666_evidence_organs.py`: bounded helpers implementing the eleven supporting-system responsibilities for the evidence path, including a release-manifest helper that cannot authorize release.
- `directive666_independent_evidence.py`: a separate SQLite evidence pathway with a frozen measurement contract, exact raw observation bytes, distinct role-authenticated HMAC attestations, chronological heartbeat, hash-linked records and anchored RSI state. VERIFY/LEARN and a verified state update are committed atomically. ACT records a read-only request, not external execution. Fixture and live scope are explicitly separated and pinned to the database trust policy.
- `test_directive666_independent_evidence.py`: 29 new software regression tests. Fixture data and public test keys are not empirical evidence or real credentials.

## Reproduce

From `reproduction/`, run `PYTHONPATH=src python -m unittest discover -s tests/garvis -p 'test_directive666_*.py' -v` using Python 3.13.5 or a compatible interpreter. Standard library only for this scoped execution. The baseline log shows 5 CLI errors out of 21 tests; the final run shows 50 tests passing in 0.673 s. Intermediate runs are preserved.

The patch was independently applied to a clean reconstruction of the pinned subset, and all resulting source bytes matched the candidate. `D666.patch` is a review artifact, not an authorization to commit or push.

## Operational limits

This is a local prototype, not a deployed service, a complete organ/body integration, an empirical Lattice Law validation, or an AGI claim. The actual native synthetic interface is unchanged; the new pathway is a separate library and not exposed through the CLI, HTTP, original JavaScript body or cloud runtime. The eleven supporting handlers are bounded evidence responsibilities, not fully operational biological organs or independently autonomous services. Real measurement contracts, explicit RSI seeds, true independent sources, reviewer enrollment and high-entropy keys must be provided by an authorized operator. HMAC proves knowledge of a configured key, not human independence, trustworthy instruments, or physical truth; a trusted local process has both keys. Local hashes and anchors detect tested inconsistencies, not arbitrary rewrites by a privileged database administrator or rollback of the whole database. External anchoring, independent key custody, backup/restore, concurrent-read and crash/power-loss testing, schema migration, and production security review remain outstanding. Time comparisons assume a common trustworthy clock; same-instance stage intervals include inter-stage waits and do not include the final commit, and cross-restart monotonic totals are intentionally null. Rejections preserve packet digests and reasons; invalid unauthenticated bytes are not retained. Signed malformed observations within size bounds are retained. No actual live measurements or live RSI were promoted.

No repository commit/push, merge, external action or deployment occurred. A protected commit/push requires explicit approval of the exact scope and checkpoint.
