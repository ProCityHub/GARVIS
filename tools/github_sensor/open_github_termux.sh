#!/data/data/com.termux/files/usr/bin/bash
# Open GitHub via Termux + GARVIS sensor. Run inside Termux.
set -u
pkg update -y && pkg install -y git gh python curl jq
termux-setup-storage 2>/dev/null || true
cd "$HOME" || exit 1
[ -d GARVIS/.git ] || git clone https://github.com/ProCityHub/GARVIS.git
cd GARVIS && git fetch --all --prune && git status --short --branch
gh auth status || gh auth login --hostname github.com --git-protocol https --web
gh repo view ProCityHub/GARVIS
gh pr list --repo ProCityHub/GARVIS --state open
gh issue list --repo ProCityHub/GARVIS --state open
# sensor beside this script, or download path you saved it to:
python3 "$(dirname "$0")/github_sensor.py" --repo ProCityHub/GARVIS --watch 60
