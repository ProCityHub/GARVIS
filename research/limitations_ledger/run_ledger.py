"""Run the frozen P-LIM-052 limitations claims ledger.

Run from the repository root:

    python -m research.limitations_ledger.run_ledger --write
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from research.limitations_ledger.ledger import (
    build_ledger,
    canonical_json,
    render_summary,
    repo_root_from,
    write_outputs,
)

_DIRECTORY = Path(__file__).resolve().parent


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run study P-LIM-052")
    parser.add_argument("--write", action="store_true", help="write results.json and SUMMARY.txt")
    parser.add_argument(
        "--fixtures-only",
        action="store_true",
        help="score synthetic fixtures only; exclude the real-study scan",
    )
    parser.add_argument(
        "--no-rerun",
        action="store_true",
        help="skip H2 re-runs; hash and claim scoring still run",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="directory for results.json and SUMMARY.txt (default: this package)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = build_ledger(
        repo_root_from(),
        rerun=not args.no_rerun,
        fixtures_only=args.fixtures_only,
    )
    if args.write:
        write_outputs(report, args.out_dir or _DIRECTORY)
    else:
        print(canonical_json(report), end="")
        print(render_summary(report), end="")
    return 0 if report["protocol_integrity"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
