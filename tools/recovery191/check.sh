#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$1" && pwd)"
python -m compileall -q "$root/src/garvis" "$root"/*.py
for mode in normal optimized; do
    flags=()
    if [[ "$mode" == optimized ]]; then flags=(-O); fi
    echo "Checking $mode"
    python "${flags[@]}" "$here/core191.py" "$root" -v
    python "${flags[@]}" "$here/guards.py" "$root"
    python "${flags[@]}" "$here/crash.py" "$root"
    python "${flags[@]}" "$here/history.py" "$root"
    python "${flags[@]}" "$here/replay.py" "$root/src/garvis/heartbeat_service.py"
    python "${flags[@]}" "$here/integration191.py" "$root"
done
