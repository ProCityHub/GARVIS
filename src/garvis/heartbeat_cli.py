"""Termux/local command surface for GARVIS automatic heartbeat."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from .brain_binding import HeartbeatBrainBinding
from .creator_authority import CREATOR
from .heartbeat_service import AutomaticHeartbeatService
from .meaning_memory import MeaningMemory
from .problem_table import TABLE, diagnose


def default_root() -> Path:
    home = Path(
        os.environ.get(
            "GARVIS_HOME",
            str(Path.home() / ".garvis"),
        )
    )
    return home / "heartbeat"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="garvis-heartbeat")
    parser.add_argument("--root", type=Path, default=None)
    sub = parser.add_subparsers(dest="command", required=True)
    codegen = sub.add_parser("codegen-model", help="Run the pinned local Codegen cube model")
    codegen.add_argument("--source", type=Path, required=True)
    codegen.add_argument("--steps", type=int, default=1)
    sub.add_parser("run-once")
    daemon = sub.add_parser("daemon")
    daemon.add_argument("--speak", action="store_true")
    sub.add_parser("health")
    sub.add_parser("problem-table", help="List advisory stop reasons")
    diagnostic = sub.add_parser("diagnose", help="Suggest a check without performing it")
    diagnostic.add_argument("--stop", required=True)
    diagnostic.add_argument("--term", default="")
    diagnostic.add_argument("--role", choices=("observer", "actor", "bridge"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "problem-table":
        print(json.dumps([asdict(row) for row in TABLE], sort_keys=True))
        return 0
    if args.command == "diagnose":
        glossary = MeaningMemory((args.root or default_root()) / "glossary")
        entry = diagnose(glossary, args.term, stop_code=args.stop, measured_role=args.role)
        print(json.dumps({"advisory": asdict(entry), "stop_code": args.stop}, sort_keys=True))
        return 3
    if args.command == "codegen-model":
        root = args.root or default_root()
        root.mkdir(parents=True, exist_ok=True)
        try:
            report = HeartbeatBrainBinding().run_codegen_model(
                args.source, root / "codegen-model.sqlite", steps=args.steps,
            )
        except (OSError, ValueError) as exc:
            print(json.dumps({"error": str(exc), "status": "FAILED"}))
            return 3
        print(json.dumps(report, sort_keys=True))
        return 0
    service = AutomaticHeartbeatService(
        args.root or default_root(),
        speak=bool(getattr(args, "speak", False)),
    )
    try:
        if args.command == "run-once":
            state = service.run_once()
            extra = {}
            if state.status.value != "completed":
                entry = TABLE[4] if state.status.value == "queued_protected_action" else TABLE[7]
                extra["advisory"] = asdict(entry)
            print(
                json.dumps(
                    {
                        "heartbeat": (
                            "ACTIVE"
                            if state.status.value == "completed"
                            else state.status.value.upper()
                        ),
                        "cycle_id": state.cycle_id,
                        "artifact_sha256": state.artifact_sha256,
                        "creator": CREATOR,
                        **extra,
                    },
                    sort_keys=True,
                )
            )
            return 0 if state.status.value == "completed" else 3

        if args.command == "daemon":
            print(
                "HEARTBEAT=STARTING CREATOR=" + CREATOR,
                flush=True,
            )
            service.run_forever()
            return 0

        health = service.health()
        print(json.dumps(health, sort_keys=True))
        return 0 if health.get("heartbeat_running") else 3
    finally:
        service.close()


if __name__ == "__main__":
    raise SystemExit(main())
