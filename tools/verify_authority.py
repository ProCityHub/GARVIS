"""Read-only authority presence check. Does not adjudicate rights."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {
    "governance/AUTHORITY.md": ["Adrien D. Thomas", "sole final authority"],
    "governance/DIRECTIVES/P00-028.md": ["Adrien D. Thomas"],
    "AGENTS.md": ["Adrien", "sole merge authority"],
}


def main() -> int:
    missing = []
    for rel, needles in REQUIRED.items():
        path = ROOT / rel
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        for needle in needles:
            if needle not in text:
                missing.append(f"{rel}: missing {needle!r}")
    if missing:
        print("\n".join(missing))
        return 1
    print("authority records present")
    return 0


if __name__ == "__main__":
    sys.exit(main())
