# Canonical and restricted mathematics — publication boundaries

**Status:** Governance proposal. General rules only; no private repository inventory or restricted implementation material is included.

## 1. Public canonical layer

The public canonical definition, where publication is authorized, is:

\[
\phi=(1+\sqrt5)/2,\quad \alpha=1/\phi,\quad \beta=1/\phi^2,\quad \alpha+\beta=1
\]

\[
C_t=O_t\cdot A_t^\alpha\cdot B_t^\beta
\]

with (O) = Observer, (A) = Actor, (B) = Bridge, and finite positive inputs. (C_t) is a mathematical score, not consciousness.

The heartbeat update is permitted only after a verified, contradiction-free heartbeat:

\[
R_{t+1}=R_t^\beta\cdot C_t^\alpha
\]

A failed or ambiguous heartbeat leaves the state unchanged:

\[
R_{t+1}=R_t
\]

The process order is RAW_PRE → PREDICT → ACT → RAW_POST → DIFF → VERIFY → LEARN. Predictions are frozen before action; failures and latency are retained. The superseded scalar expression ((O\times A\times B)\times\phi) must be labelled RETRACTED wherever encountered, not silently erased.

## 2. Restricted and private layer

Private implementation details, unpublished derivations, private datasets, credentials, personal data, non-public repository contents, and material whose publication rights are unresolved must remain in their authorized private boundary. This document intentionally does not identify or enumerate private repositories or their contents.

## 3. Classification

Classify each candidate item before sharing:

- **PUBLIC-CANONICAL:** approved public definitions and explanations.
- **INTERNAL-GOVERNANCE:** non-secret operational rules intended for authorized project participants.
- **PRIVATE-IMPLEMENTATION:** non-public code, designs, derivations, datasets, and implementation detail.
- **THIRD-PARTY-RESTRICTED:** upstream or contributed material governed by another party's licence or terms.
- **SECRET / PERSONAL:** credentials, tokens, private contact information, and personal data; never publish in repository documentation or PRs.
- **UNKNOWN / UNRESOLVED:** material whose ownership, licence, sensitivity, or publication status is not established; keep private pending review.

## 4. Publication gates

Before public publication, verify all of the following:

1. The material is classified and its source is known.
2. The contributor and licence provenance are documented.
3. Third-party notices and provider terms are respected.
4. No secret, personal data, private repository content, or restricted implementation detail is included.
5. Any unresolved ownership or publication question is escalated to Adrien.
6. Adrien explicitly authorizes consequential publication.
7. The diff and checks are reviewed; a passing check is not publication authorization.

## 5. Private inventory handling

The private boundary inventory remains private. Reports to Adrien may provide aggregate counts and status only, such as total reviewed, verified, unresolved, and blocked. Do not copy private paths, formulas, code, or contents into public PRs.

## 6. Authority and correction

Adrien D. Thomas retains final authority. ProSync may audit and propose; Holly may coordinate; agents may update only their own authorized libraries. Corrections are append-only. Preserve prior records, contradictions, and UNKNOWN status; do not silently overwrite history.

**Change scope:** general governance documentation only. No private content, secret, credential, or personal data is included.
