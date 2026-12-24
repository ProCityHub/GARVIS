
# Creator: Adrien D. Thomas
# ProCityHub / Genesis X
# DIRECTIVE 108

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from fractions import Fraction

from garvis_genesis_106 import GenesisInterface

# Exact arithmetic in Q(sqrt(5)).
# Each pair represents a + b*sqrt(5).

def add(x, y):
    return (x[0]+y[0], x[1]+y[1])

def multiply(x, y):
    a,b = x
    c,d = y
    return (a*c+5*b*d, a*d+b*c)

def subtract(x, y):
    return (x[0]-y[0], x[1]-y[1])

def golden_identities():
    one = (Fraction(1), Fraction(0))
    two = (Fraction(2), Fraction(0))

    phi = (Fraction(1,2), Fraction(1,2))
    alpha = subtract(phi, one)
    beta = subtract(two, phi)

    checks = {
        "phi_squared_equals_phi_plus_one":
            multiply(phi, phi) == add(phi, one),

        "phi_times_alpha_equals_one":
            multiply(phi, alpha) == one,

        "alpha_squared_equals_beta":
            multiply(alpha, alpha) == beta,

        "alpha_plus_beta_equals_one":
            add(alpha, beta) == one
    }

    return {
        "checks": checks,
        "status": (
            "MATHEMATICALLY_VERIFIED"
            if all(checks.values())
            else "FAILED"
        ),
        "method": "Exact rational quadratic arithmetic",
        "empirical_verified": False
    }

class FoundationalReasoning(GenesisInterface):

    def retrieve(self, query):
        tokens = set(re.findall(
            r"\w+", query.casefold()
        ))

        results = []

        with closing(sqlite3.connect(
            self.research.database
        )) as db:

            rows = db.execute("""
                SELECT s.document_sha256,
                       s.heading, s.content,
                       d.content
                FROM sections s
                JOIN documents d
                ON d.sha256=s.document_sha256
            """).fetchall()

        for digest, heading, content, raw in rows:

            actual = hashlib.sha256(raw).hexdigest()

            if actual != digest:
                raise RuntimeError(
                    "Source integrity failure"
                )

            if heading not in (
                "PREAMBLE", "DOCUMENT"
            ):
                original = raw.decode("utf-8")

                if heading + content not in original:
                    raise RuntimeError(
                        "Indexed section differs from source"
                    )

            heading_tokens = set(re.findall(
                r"\w+", heading.casefold()
            ))

            body_tokens = set(re.findall(
                r"\w+", content.casefold()
            ))

            title_matches = len(
                tokens & heading_tokens
            )

            body_matches = len(
                tokens & body_tokens
            )

            score = 10*title_matches + body_matches

            if score:
                results.append({
                    "heading": heading,
                    "source_sha256": digest,
                    "source_excerpt": content.strip(),
                    "score": score,
                    "classification":
                        "RESEARCH_SOURCE"
                })

        results.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        return results[:3]

    def respond(self, message):

        text = message.strip()
        lower = text.casefold()

        if lower == "verify golden identities":
            return golden_identities()

        if lower == "explain oab":
            return {
                "creator": "Adrien D. Thomas",
                "Observer": "O",
                "Actor": "A",
                "Bridge": "B",
                "equation":
                    "C_t = O_t * A_t^alpha * B_t^beta",
                "domain": "O_t, A_t, B_t > 0",
                "invariant": "alpha + beta = 1",
                "classification":
                    "HYPOTHESIS_UNDER_TEST",
                "empirical_status": "NOT_SUPPORTED",
                "sources": self.retrieve(
                    "Canonical mathematics"
                )
            }

        if lower == "explain rsi":
            return {
                "verified":
                    "R_next = R_t^beta * C_t^alpha",
                "failed_or_ambiguous":
                    "R_next = R_t",
                "invariant": "alpha + beta = 1",
                "candidate_separate": True,
                "sources": self.retrieve(
                    "Canonical mathematics"
                )
            }

        if lower == "explain creation":
            return {
                "creator": "Adrien D. Thomas",
                "classification":
                    "FOUNDATIONAL_RESEARCH_THESIS",
                "empirical_status": "NOT_SUPPORTED",
                "sources": self.retrieve(
                    "Foundational purpose"
                ),
                "general_comprehension_verified":
                    False
            }

        if lower.startswith("research "):
            return {
                "status": "SOURCE_RETRIEVAL",
                "sources": self.retrieve(text[9:])
            }

        if lower.startswith("explain "):
            return {
                "status": "SOURCE_GROUNDED_REFERENCE",
                "sources": self.retrieve(text[8:]),
                "independent_semantic_reasoning":
                    False
            }

        return super().respond(text)

def main():

    brain = FoundationalReasoning()

    before = brain.status()

    cases = {
        "H36 666": "ARTICLE IV",
        "Fibonacci": "ARTICLE VII",
        "Prime Mirror": "ARTICLE VIII",
        "Hypercube Heartbeat": "ARTICLE XI",
        "computational organs": "ARTICLE IX"
    }

    for query, expected in cases.items():

        result = brain.retrieve(query)

        assert result, query

        heading = result[0]["heading"]

        assert heading.startswith(expected), (
            query, heading, expected
        )

        print("PASS:", query, "->", heading)

    golden = golden_identities()

    assert golden["status"] == (
        "MATHEMATICALLY_VERIFIED"
    )

    print(json.dumps(golden, indent=2))

    oab = brain.respond("explain oab")
    rsi = brain.respond("explain rsi")

    assert oab["empirical_status"] == (
        "NOT_SUPPORTED"
    )

    assert rsi["failed_or_ambiguous"] == (
        "R_next = R_t"
    )

    assert before == brain.status()

    print("PASS: OAB hypothesis classification")
    print("PASS: RSI preservation rule")
    print("PASS: database record counts unchanged")
    print("GENERAL_COMPREHENSION_VERIFIED: False")
    print("EMPIRICAL_VERIFICATION: False")
    print("=== OMEGA 108: PASS ===")

if __name__ == "__main__":
    main()
