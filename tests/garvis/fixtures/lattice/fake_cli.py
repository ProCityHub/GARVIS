"""Print a JSON fixture and record argv. Test double for lattice CLIs."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> int:
    argv_out = os.environ.get("LATTICE_ARGV_OUT", "")
    if argv_out:
        Path(argv_out).write_text("\n".join(sys.argv[1:]), encoding="utf-8")
    fixture = os.environ.get("LATTICE_FIXTURE", "")
    if not fixture:
        print("missing fixture", file=sys.stderr)
        return 2
    sys.stdout.write(Path(fixture).read_text(encoding="utf-8"))
    if not sys.stdout.isatty():
        sys.stdout.write("")
    return int(os.environ.get("LATTICE_FIXTURE_CODE", "0"))


if __name__ == "__main__":
    raise SystemExit(main())
