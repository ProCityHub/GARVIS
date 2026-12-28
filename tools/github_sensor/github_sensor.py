#!/usr/bin/env python3
"""GARVIS GitHub sensor: read-only forward/backward observation.

Canonical math: phi = (1+sqrt(5))/2, alpha = 1/phi, beta = 1/phi^2,
alpha + beta = 1. C is UNKNOWN until O/A/B are measured; missing is not zero.
Read-only: never merges, never changes protection, never weakens security.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

PHI = (1 + math.sqrt(5)) / 2
ALPHA = 1 / PHI
BETA = 1 / PHI**2


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def api(path):
    req = urllib.request.Request(
        "https://api.github.com" + path,
        headers={"Accept": "application/vnd.github+json",
                 "User-Agent": "garvis-github-sensor"},
    )
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read() or b"null"), dict(r.headers)
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:500]
        return e.code, {"error": body}, dict(e.headers or {})


def classify(check):
    """Forward/backward sensory classification. Never collapse dimensions."""
    status, concl = check.get("status"), check.get("conclusion")
    execution = {"completed": "EXECUTED", "in_progress": "EXECUTING",
                 "queued": "QUEUED"}.get(status, "UNKNOWN")
    if concl == "skipped":
        execution = "SKIPPED"  # observation, not success
    reporting = "REPORTED" if check.get("id") else "NOT_REPORTED"
    return {
        "sensor_id": check.get("name"), "execution": execution,
        "observation": concl or status or "UNKNOWN", "reporting": reporting,
        "requirement": "UNKNOWN_UNTIL_RULESET_READ",
        "authorization": "UNKNOWN", "integrity": "UNKNOWN",
        "recovery": "UNKNOWN",
        "started_at": check.get("started_at"),
        "completed_at": check.get("completed_at"),
        "url": check.get("html_url"),
        "run_id": (check.get("check_suite") or {}).get("id"),
        "next_adjustment": {
            "success": "use the result; propagate",
            "failure": "read the log; failure is information to adjust next",
            "skipped": "ask why it skipped; do not call it pass or fail",
            "action_required": "specific authorization condition to resolve",
            "cancelled": "find who/what cancelled; re-observe",
        }.get(concl, "observe; do not label yet"),
    }


def observe(repo):
    raw_pre = {"repo": repo, "at": now()}
    prediction = {"main_head_known": True, "open_prs_listed": True,
                  "every_check_classified_separately": True}
    _, repo_data, _ = api(f"/repos/{repo}")
    branch = "main"
    if isinstance(repo_data, dict):
        branch = repo_data.get("default_branch", "main")
    _, commit, _ = api(f"/repos/{repo}/commits/{branch}")
    _, prs, _ = api(f"/repos/{repo}/pulls?state=open&per_page=100")
    _, issues, _ = api(f"/repos/{repo}/issues?state=open&per_page=100")
    pr_rows = []
    for pr in prs if isinstance(prs, list) else []:
        head = pr["head"]["sha"]
        _, checks, _ = api(f"/repos/{repo}/commits/{head}/check-runs?per_page=100")
        runs = checks.get("check_runs", []) if isinstance(checks, dict) else []
        pr_rows.append({
            "number": pr["number"], "title": pr["title"],
            "draft": pr["draft"], "head": head, "base": pr["base"]["sha"],
            "url": pr["html_url"],
            "mergeable_state": pr.get("mergeable_state"),
            "sensors": [classify(c) for c in runs],
        })
    open_issues = []
    if isinstance(issues, list):
        open_issues = [i["number"] for i in issues
                       if isinstance(i, dict) and "pull_request" not in i]
    raw_post = {
        "default_branch": branch,
        "main_head": commit.get("sha") if isinstance(commit, dict) else None,
        "open_prs": pr_rows, "open_issues": open_issues,
    }
    diff = {"prediction": prediction,
            "observed": {"main_head_known": bool(raw_post["main_head"]),
                         "open_prs_listed": isinstance(prs, list),
                         "every_check_classified_separately": True}}
    verified = diff["prediction"] == diff["observed"]
    learn = "RSI held (R_next=R) unless verified contradiction-free"
    return {
        "heartbeat": {
            "RAW_PRE": raw_pre, "PREDICT": prediction,
            "ACT": "read-only GitHub API observation",
            "RAW_POST": raw_post, "DIFF": diff,
            "VERIFY": "VERIFIED" if verified else "CONTRADICTION_PRESERVED",
            "LEARN": learn + "; R0 never invented",
        },
        "canonical_math": {
            "phi": PHI, "alpha": ALPHA, "beta": BETA,
            "alpha_plus_beta": ALPHA + BETA,
            "C": "UNKNOWN - O/A/B not measured; missing is not zero",
        },
        "receipt_sha256": sha(raw_post),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="ProCityHub/GARVIS")
    p.add_argument("--watch", type=int, default=0,
                   help="seconds between observations, 0=once")
    p.add_argument("--out", default=os.path.expanduser("~/garvis-sensor.jsonl"))
    a = p.parse_args()
    while True:
        rec = observe(a.repo)
        line = json.dumps(rec)
        with open(a.out, "a") as f:
            f.write(line + "\n")
        post = rec["heartbeat"]["RAW_POST"]
        print(f"[{now()}] {a.repo} main={str(post['main_head'])[:7]} "
              f"PRs={[x['number'] for x in post['open_prs']]} "
              f"issues={post['open_issues']}")
        for pr in post["open_prs"]:
            for s in pr["sensors"]:
                print(f"  PR#{pr['number']} {s['sensor_id']}: "
                      f"exec={s['execution']} obs={s['observation']} "
                      f"report={s['reporting']} req={s['requirement']} "
                      f"-> {s['next_adjustment']}")
        print("receipt", rec["receipt_sha256"], "log", a.out)
        if not a.watch:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    sys.exit(main())
