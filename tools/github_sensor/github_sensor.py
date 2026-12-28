#!/usr/bin/env python3
"""GARVIS GitHub sensor — Termux backend observer.
Science first: measure propagation, words after.
A check is a sensor. Execution, reporting, requirement, authorization,
integrity and recovery are separate dimensions. UNKNOWN != FAIL.
No invented weight. Canonical math only, and only on measured inputs.
Read-only: never merges, never changes protection, never weakens security.
"""
import argparse, hashlib, json, math, os, subprocess, sys, time, urllib.request, urllib.error
from datetime import datetime, timezone

PHI = (1 + math.sqrt(5)) / 2
ALPHA = 1 / PHI
BETA = 1 / PHI**2
assert abs(ALPHA + BETA - 1) < 1e-12

def now(): return datetime.now(timezone.utc).isoformat()
def sha(obj): return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()

def api(path):
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    req = urllib.request.Request("https://api.github.com" + path, headers={
        "Accept": "application/vnd.github+json", "User-Agent": "GARVIS-sensor",
        **({"Authorization": f"Bearer {token}"} if token else {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read() or b"null"), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode(errors="replace")[:500]}, dict(e.headers or {})

def classify(check):
    """Forward/backward sensory classification. Never collapse dimensions."""
    status, concl = check.get("status"), check.get("conclusion")
    execution = {"completed": "EXECUTED", "in_progress": "EXECUTING", "queued": "QUEUED"}.get(status, "UNKNOWN")
    if concl == "skipped": execution = "SKIPPED"  # observation, not success
    reporting = "REPORTED" if check.get("id") else "NOT_REPORTED"
    return {
        "sensor_id": check.get("name"), "execution": execution,
        "observation": concl or status or "UNKNOWN", "reporting": reporting,
        "requirement": "UNKNOWN_UNTIL_RULESET_READ",  # never inferred from a report
        "authorization": "UNKNOWN", "integrity": "UNKNOWN", "recovery": "UNKNOWN",
        "started_at": check.get("started_at"), "completed_at": check.get("completed_at"),
        "url": check.get("html_url"), "run_id": (check.get("check_suite") or {}).get("id"),
        "next_adjustment": {
            "success": "use the result; propagate",
            "failure": "read the log; failure is information about what to adjust next",
            "skipped": "ask why execution conditions skipped it; do not call it pass or fail",
            "action_required": "specific authorization condition to resolve, not a blanket stop",
            "cancelled": "find who/what cancelled; re-observe",
        }.get(concl, "observe; do not label yet"),
    }

def observe(repo):
    raw_pre = {"repo": repo, "at": now()}
    prediction = {"main_head_known": True, "open_prs_listed": True,
                  "every_check_classified_separately": True}
    _, repo_data, _ = api(f"/repos/{repo}")
    branch = repo_data.get("default_branch", "main") if isinstance(repo_data, dict) else "main"
    _, commit, _ = api(f"/repos/{repo}/commits/{branch}")
    _, prs, _ = api(f"/repos/{repo}/pulls?state=open&per_page=100")
    _, issues, _ = api(f"/repos/{repo}/issues?state=open&per_page=100")
    pr_rows = []
    for pr in prs if isinstance(prs, list) else []:
        head = pr["head"]["sha"]
        _, checks, _ = api(f"/repos/{repo}/commits/{head}/check-runs?per_page=100")
        runs = checks.get("check_runs", []) if isinstance(checks, dict) else []
        pr_rows.append({"number": pr["number"], "title": pr["title"], "draft": pr["draft"],
                        "head": head, "base": pr["base"]["sha"], "url": pr["html_url"],
                        "mergeable_state": pr.get("mergeable_state"),
                        "sensors": [classify(c) for c in runs]})
    raw_post = {"default_branch": branch,
                "main_head": commit.get("sha") if isinstance(commit, dict) else None,
                "open_prs": pr_rows,
                "open_issues": [i["number"] for i in issues if isinstance(i, dict) and "pull_request" not in i] if isinstance(issues, list) else []}
    diff = {"prediction": prediction,
            "observed": {"main_head_known": bool(raw_post["main_head"]),
                         "open_prs_listed": isinstance(prs, list),
                         "every_check_classified_separately": True}}
    verified = diff["prediction"] == diff["observed"]
    return {"heartbeat": {"RAW_PRE": raw_pre, "PREDICT": prediction,
                          "ACT": "read-only GitHub API observation",
                          "RAW_POST": raw_post, "DIFF": diff,
                          "VERIFY": "VERIFIED" if verified else "CONTRADICTION_PRESERVED",
                          "LEARN": "RSI held (R_next=R) unless verified contradiction-free; R0 never invented"},
            "canonical_math": {"phi": PHI, "alpha": ALPHA, "beta": BETA, "alpha_plus_beta": ALPHA+BETA,
                               "C": "UNKNOWN — O/A/B not measured here; missing is not zero"},
            "receipt_sha256": sha(raw_post)}

def main():
    p = argparse.ArgumentParser(); p.add_argument("--repo", default="ProCityHub/GARVIS")
    p.add_argument("--watch", type=int, default=0, help="seconds between observations, 0=once")
    p.add_argument("--out", default=os.path.expanduser("~/garvis-sensor.jsonl"))
    a = p.parse_args()
    while True:
        rec = observe(a.repo)
        line = json.dumps(rec)
        with open(a.out, "a") as f: f.write(line + "\n")
        post = rec["heartbeat"]["RAW_POST"]
        print(f"[{now()}] {a.repo} main={str(post['main_head'])[:7]} "
              f"PRs={[p['number'] for p in post['open_prs']]} issues={post['open_issues']}")
        for pr in post["open_prs"]:
            for s in pr["sensors"]:
                print(f"  PR#{pr['number']} {s['sensor_id']}: exec={s['execution']} "
                      f"obs={s['observation']} report={s['reporting']} req={s['requirement']} "
                      f"-> {s['next_adjustment']}")
        print("receipt", rec["receipt_sha256"], "log", a.out)
        if not a.watch: break
        time.sleep(a.watch)

if __name__ == "__main__":
    sys.exit(main())
