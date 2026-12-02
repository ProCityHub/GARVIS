"""Finite Prime Mirror research; architect Adrien D. Thomas.

Not a proof of the Riemann hypothesis.
"""
from math import isqrt


def primes(count):
    result = []
    n = 2
    while len(result) < count:
        if all(n % p for p in result if p <= isqrt(n)):
            result.append(n)
        n += 1
    return result


def test_canonical_first_epoch():
    p = primes(96)
    assert (p[0], p[-1]) == (2, 503)
    defects = [505 - (p[n] + p[95 - n]) for n in range(48)]
    assert (min(defects), max(defects), sum(defects)) == (0, 73, 2201)


def test_endpoint_generalization_counterexample():
    # Assistant-proposed generalization, not the canonical first-epoch law.
    p = primes(192)[96:]
    assert (p[0], p[-1]) == (509, 1163)
    defects = [p[0] + p[-1] - (p[n] + p[95 - n]) for n in range(48)]
    assert (min(defects), max(defects), sum(defects)) == (-8, 24, 294)
    assert sum(d < 0 for d in defects) == 6
