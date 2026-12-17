"""ProCityHub double-slit phase resolver. Python 3.
Framework: Adrien D. Thomas. Four equal-exposure, background-corrected
intensities at the same screen position, with imposed phase steps 0,90,180,270
degrees. Requires a stable sinusoidal response and calibrated phase steps.
Path intensities are Article XIX alpha and beta. That is an experimental
choice of weights, not a second lattice law.
Run: python -m garvis.double_slit 15 10 5 10
Or run: python -m garvis.double_slit --demo NEW_DIRECTORY
"""

from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import math
import time

from garvis.article_xix_math import ALPHA as ALPHA
from garvis.article_xix_math import BETA as BETA
from garvis.article_xix_math import PHI as PHI


def resolve(values, tolerance=1e-10):
    if isinstance(tolerance, bool) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Supply a finite nonnegative tolerance.")
    if len(values) != 4 or any(
        isinstance(v, bool) or v < 0 or not math.isfinite(v) for v in values
    ):
        raise ValueError("Supply four finite nonnegative intensities.")
    scale = max(values)
    if scale == 0:
        return {"status": "NO_SIGNAL"}
    a, b, c, d = [v / scale for v in values]
    mean = (a + b + c + d) / 4
    cosine, sine = (a - c) / 2, (d - b) / 2
    visibility = math.hypot(cosine, sine) / mean
    residual = abs(a + c - b - d) / (4 * mean)
    if residual > tolerance or visibility > 1 + tolerance:
        return {
            "status": "MODEL_MISMATCH",
            "visibility_fit": visibility,
            "relative_closure_error": residual,
        }
    return {
        "status": "PHASE_UNDEFINED" if visibility <= tolerance else "RESOLVED",
        "visibility": visibility,
        "mean": mean * scale,
        "phase_degrees": None
        if visibility <= tolerance
        else math.degrees(math.atan2(sine, cosine)) % 360,
        "relative_closure_error": residual,
    }


def demo(directory):
    directory.mkdir(exist_ok=False)
    start = previous = time.perf_counter_ns()

    def record(stage, value):
        nonlocal previous
        now = time.perf_counter_ns()
        entry = dict(
            source="resolve.py synthetic control",
            utc=datetime.now(timezone.utc).isoformat(),
            elapsed_ns=now - start,
            stage_interval_ns=now - previous,
            value=value,
        )
        (directory / (stage + ".json")).write_text(json.dumps(entry, indent=2))
        previous = now

    record(
        "RAW_PRE",
        {
            "path_intensities": [ALPHA, BETA],
            "reference_phase_deg": 0,
            "phase_steps_deg": [0, 90, 180, 270],
            "tolerance": 1e-10,
        },
    )
    record(
        "PREDICT",
        {
            "coherent_visibility": 2 * math.sqrt(ALPHA * BETA),
            "coherent_phases_deg": [0, 90, 180],
            "incoherent": "PHASE_UNDEFINED",
            "blank": "NO_SIGNAL",
            "drift": "MODEL_MISMATCH",
        },
    )
    record(
        "ACT",
        "Sum complex path amplitudes; square magnitude. Repeat with phase term removed.",
    )
    patterns = [
        [
            abs(math.sqrt(ALPHA) + math.sqrt(BETA) * complex(math.cos(t), math.sin(t)))
            ** 2
            for t in [math.radians(p + s) for s in (0, 90, 180, 270)]
        ]
        for p in (0, 90, 180)
    ]
    patterns += [[1] * 4, [0] * 4, [2, 1, 1, 1]]
    record("RAW_POST", patterns)
    fits = [resolve(x) for x in patterns]
    record("DIFF", fits)
    passed = all(
        f["status"] == "RESOLVED"
        and abs((f["phase_degrees"] - p + 180) % 360 - 180) < 1e-10
        and abs(f["visibility"] - 2 * math.sqrt(ALPHA * BETA)) < 1e-10
        for f, p in zip(fits[:3], (0, 90, 180))
    )
    passed &= [f["status"] for f in fits[3:]] == [
        "PHASE_UNDEFINED",
        "NO_SIGNAL",
        "MODEL_MISMATCH",
    ]
    record("VERIFY", passed)
    record(
        "LEARN",
        "Synthetic controls passed; empirical RSI held."
        if passed
        else "Failed control; hold.",
    )
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("intensities", nargs="*", type=float)
    parser.add_argument("--demo", type=Path)
    args = parser.parse_args()
    if args.demo:
        if args.intensities:
            parser.error("Choose a demo or four intensities.")
        raise SystemExit(0 if demo(args.demo) else 1)
    try:
        print(json.dumps(resolve(args.intensities), indent=2))
    except ValueError as error:
        parser.error(str(error))
