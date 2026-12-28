#!/data/data/com.termux/files/usr/bin/bash
# Open GitHub via Termux + GARVIS sensor. Run inside Termux.
set -u
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
pkg update -y && pkg install -y git gh python curl jq
termux-setup-storage 2>/dev/null || true
cd "$HOME" || exit 1
[ -d GARVIS/.git ] || git clone https://github.com/ProCityHub/GARVIS.git
cd GARVIS && git fetch --all --prune && git status --short --branch
gh auth status || gh auth login --hostname github.com --git-protocol https --web
gh repo view ProCityHub/GARVIS
gh pr list --repo ProCityHub/GARVIS --state open
gh issue list --repo ProCityHub/GARVIS --state open
export GH_TOKEN="$(gh auth token --hostname github.com 2>/dev/null || true)"
if [ -f "$SCRIPT_DIR/github_sensor.py" ]; then
  python3 "$SCRIPT_DIR/github_sensor.py" --repo ProCityHub/GARVIS --watch 60
else
  python3 "$HOME/GARVIS/tools/github_sensor/github_sensor.py" --repo ProCityHub/GARVIS --watch 60
fi
