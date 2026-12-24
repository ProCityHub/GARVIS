"""Adrien D. Thomas / Genesis X. Dimensionless fixtures, never operational RSI."""

import datetime
import decimal
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]).resolve() / "src/garvis"))
import article_xix_math as m

if not __debug__:
    raise RuntimeError("Run h36 without optimization")
D = decimal.Decimal
decimal.getcontext().prec = 60
phi = (1 + D(5).sqrt()) / 2
a, b = 1 / phi, 1 / phi**2
assert math.isclose(m.ALPHA + m.BETA, 1) and m.ALPHA != 0.6 and m.PHI != 1.6
assert 36 * 37 // 2 == sum(i * i for i in (2, 3, 5, 7, 11, 13, 17)) == 666
errors = []


def exercise(face, i, j, f):
    t = time.perf_counter_ns()

    def stage(name, source, fn):
        start = time.perf_counter_ns()
        data = fn()
        end = time.perf_counter_ns()
        event = {
            "address": [face, i, j],
            "stage": name,
            "source": source,
            "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "ns": end - start,
            "data": data,
        }
        if name == "LEARN":
            event["loop_ns"] = end - t
        print(json.dumps(event), file=f, flush=True)
        return data

    o, A, B = stage(
        "RAW_PRE",
        "positive integer fixture",
        lambda: [1 + ("+M", "-M", "+Bo", "-Bo", "+Sp", "-Sp").index(face), i, j],
    )

    def predict():
        c = D(o) * D(A) ** a * D(B) ** b
        return list(map(float, [c, 2 * c, 4 * c, o * A, A * A, D(2) ** b * c**a, 2, 2]))

    expected = stage("PREDICT", "60 digit Decimal; synthetic previous=2", predict)

    def act():
        C = m.lattice_c
        c = C(o, A, B)
        return [
            c,
            C(o, 2 * A, 2 * B),
            C(2 * o, 2 * A, 2 * B),
            C(o, A, A),
            C(A, A, A),
        ] + [m.rsi_transition(2, c, s).next_state for s in ("VERIFIED", "FAILED", "AMBIGUOUS")]

    raw = stage("ACT", "GARVIS article_xix_math", act)
    obs = stage("RAW_POST", "binary64 result snapshot", lambda: list(raw))
    diff = stage(
        "DIFF",
        "absolute differences",
        lambda: [abs(x - y) for x, y in zip(obs, expected)],
    )
    ok = stage(
        "VERIFY",
        "relative tolerance 1e-12; exact hold",
        lambda: all(d <= 1e-12 * r for d, r in zip(diff, expected)) and obs[-2:] == [2, 2],
    )
    stage(
        "LEARN",
        "fixture report only",
        lambda: {"accepted": ok, "production_update": False},
    )
    errors.append(max(diff) if ok else float("inf"))


with open("trace.jsonl", "x") as f:
    for face in ("+M", "-M", "+Bo", "-Bo", "+Sp", "-Sp"):
        for i in range(1, 7):
            for j in range(1, 7):
                exercise(face, i, j, f)
print(len(errors), "addresses, max absolute difference", max(errors))
assert len(errors) == 216 and math.isfinite(max(errors))
