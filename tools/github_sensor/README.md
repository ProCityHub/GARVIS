# GARVIS GitHub Sensor — Termux / browser backend

By Adrien D. Thomas / ProCityHub. Science first, mathematics before linguistics.

A check is a sensor, not a gate. This tool observes GitHub propagation and
classifies every check on separate dimensions — execution, observation,
reporting, requirement, authorization, integrity, recovery. It never merges,
never changes branch protection, never weakens security, and never invents a
weight. UNKNOWN is not FAIL. Skipped is not success. A report is not a requirement.

## Run in Termux
```bash
pkg install -y git gh python
gh auth login
python3 github_sensor.py --repo ProCityHub/GARVIS --watch 60
```
Optional: `export GITHUB_TOKEN=...` for higher rate limits (never commit it).

## Run anywhere
Python 3.10+, standard library only. `python3 github_sensor.py`

## Browser equivalent
- Editor: https://github.dev/ProCityHub/GARVIS
- Real terminal: GitHub Codespaces on the repository.

## Heartbeat
RAW_PRE → PREDICT → ACT → RAW_POST → DIFF → VERIFY → LEARN.
Canonical math φ=(1+√5)/2, α=1/φ, β=1/φ², α+β=1. C=O·A^α·B^β is reported
UNKNOWN until O/A/B are measured — missing is not zero. RSI held on any
contradiction; R0 never invented.

## Evidence
Each observation appends one JSON line (default `~/garvis-sensor.jsonl`) with a
SHA-256 receipt of the raw post-state. Failures are preserved, not discarded.
