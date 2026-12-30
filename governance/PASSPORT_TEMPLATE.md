# Passport template

Fields: id, version, class, coordinates/destination, status, source,
SHA-256 of canonical payload, issuer, scope, expiry/review.

Rules: valid passport routes only within permitted scope/destination.
Missing passport/SHA/destination is UNKNOWN with no destination.
Changed SHA is stale: go back, no alarm. SHA proves integrity comparison
only, never authorship, ownership, authority, or truth.
