#!/usr/bin/env python3
"""GARVIS GitHub sensor (one definition home: this module).

VERIFIED only when every read succeeded with expected envelope,
item identity, nested identity, and pagination completed.
Partial rows preserved; *_complete scope VERIFIED. Success != requirement.
phi=(1+sqrt(5))/2, alpha=1/phi, beta=1/phi^2. C UNKNOWN. Read-only.
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

PHI = (1 + math.sqrt(5)) / 2
ALPHA = 1 / PHI
BETA = 1 / PHI**2
SHA_RE = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(obj):
    data = json.dumps(obj, sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def is_sha(value):
    return isinstance(value, str) and bool(SHA_RE.fullmatch(value))


def api(path):
    req = urllib.request.Request(
        "https://api.github.com" + path,
        headers={"Accept": "application/vnd.github+json",
                 "User-Agent": "garvis-github-sensor"},
    )
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read() or b"null"), dict(r.headers)
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:500]
        return e.code, {"error": body}, dict(e.headers or {})
    except (urllib.error.URLError, TimeoutError, OSError,
            json.JSONDecodeError, UnicodeDecodeError) as e:
        return 0, {"error": str(e)}, {}


def next_link(headers):
    link = headers.get("Link") or headers.get("link") or ""
    m = re.search(r'<https://api.github.com([^>]+)>; rel="next"', link)
    return m.group(1) if m else None


def api_all(path, key=None):
    items, seen = [], set()
    while path:
        if path in seen:
            return False, items
        seen.add(path)
        status, payload, headers = api(path)
        if status != 200:
            return False, items
        if key is not None:
            if not isinstance(payload, dict) or key not in payload:
                return False, items
            page = payload[key]
        else:
            page = payload
        if not isinstance(page, list):
            return False, items
        valid_rows = [i for i in page if isinstance(i, dict)]

        if len(valid_rows) != len(page):

            items.extend(valid_rows)

            return False, items
        items.extend(page)
        path = next_link(headers)
    return True, items


def classify(check):
    status, concl = check.get("status"), check.get("conclusion")
    status = status if isinstance(status, str) else None
    concl = concl if isinstance(concl, str) else None
    execution = {"completed": "EXECUTED", "in_progress": "EXECUTING",
                 "queued": "QUEUED", "waiting": "QUEUED",
             "requested": "QUEUED", "pending": "QUEUED"}.get(status, "UNKNOWN")
    if concl == "skipped":
        execution = "SKIPPED"
    suite = check.get("check_suite")
    suite_id = suite.get("id") if isinstance(suite, dict) else None
    valid = (isinstance(check.get("id"), int)
             and isinstance(check.get("name"), str)
        and check.get("status") in ("queued", "in_progress", "completed",
        "waiting", "requested", "pending")
        and (check.get("conclusion") is None
        or isinstance(check.get("conclusion"), str))
             and (suite is None or (isinstance(suite, dict) and type(suite.get("id")) is int)))
    return {
        "sensor_id": check.get("name"), "execution": execution,
        "observation": concl or status or "UNKNOWN",
        "reporting": "REPORTED" if valid else "NOT_REPORTED",
        "raw_status": check.get("status"),
        "raw_conclusion": check.get("conclusion"),
        "requirement": "UNKNOWN_UNTIL_RULESET_READ",
        "authorization": "UNKNOWN", "integrity": "UNKNOWN",
        "recovery": "UNKNOWN",
        "started_at": check.get("started_at"),
        "completed_at": check.get("completed_at"),
        "url": check.get("html_url"), "check_suite_id": suite_id,
        "next_adjustment": {
            "success": "use the result; propagate",
            "failure": "read the log; failure is information",
            "skipped": "ask why it skipped; not pass or fail",
            "action_required": "specific authorization to resolve",
            "cancelled": "find who cancelled; re-observe",
        }.get(concl, "observe; do not label yet"),
    }


def observe(repo):
    raw_pre = {"repo": repo, "at": now()}
    prediction = {"main_head_known": True, "open_prs_listed": True,
                  "every_check_classified_separately": True}
    st, repo_data, _ = api(f"/repos/{repo}")
    branch, repo_ok = "main", False
    if st == 200 and isinstance(repo_data, dict):
        candidate = repo_data.get("default_branch")
        if isinstance(candidate, str) and candidate:
            branch, repo_ok = candidate, True
    quoted = urllib.parse.quote(branch, safe="")
    bst, bdata, _ = api(f"/repos/{repo}/branches/{quoted}")
    bname = bdata.get("name") if isinstance(bdata, dict) else None
    bcommit = bdata.get("commit") if isinstance(bdata, dict) else None
    bsha = bcommit.get("sha") if isinstance(bcommit, dict) else None
    repo_ok = repo_ok and bst == 200 and bname == branch
    repo_ok = repo_ok and is_sha(bsha)
    st, commit, _ = api(f"/repos/{repo}/commits/{quoted}")
    main_head = None
    if st == 200 and isinstance(commit, dict) and is_sha(commit.get("sha")):
        main_head = commit.get("sha")
    if main_head is not None and main_head != bsha:
        main_head = None
    prs_ok, prs = api_all(f"/repos/{repo}/pulls?state=open&per_page=100")
    iss_ok, issues = api_all(f"/repos/{repo}/issues?state=open&per_page=100")
    prs_ok = prs_ok and all(isinstance(p.get("number"), int)
                            and isinstance(p.get("head"), dict)
                            and isinstance(p.get("base"), dict) and is_sha(p["base"].get("sha"))
                            for p in prs)
    iss_ok = iss_ok and all(isinstance(i.get("number"), int)
                            for i in issues)
    pr_rows, checks_ok = [], True
    for pr in prs:
        head = pr["head"].get("sha") if isinstance(pr.get("head"), dict) else None
        base = pr["base"].get("sha") if isinstance(pr.get("base"), dict) else None
        row = {"number": pr.get("number"), "title": pr.get("title"),
               "draft": pr.get("draft"),
               "head": head if is_sha(head) else "UNKNOWN",
               "base": base if is_sha(base) else "UNKNOWN",
               "url": pr.get("html_url"), "sensors": "UNKNOWN", "sensors_complete": False}
        if not is_sha(head):
            checks_ok = False
        else:
            ok, runs = api_all(
                f"/repos/{repo}/commits/{head}/check-runs?per_page=100",
                key="check_runs")
            checks_ok = checks_ok and ok and all(
                        classify(c)["reporting"][:3] == "REP" for c in runs
                    )
            row["sensors"] = [classify(c) for c in runs] if runs else "UNKNOWN"
            row["sensors_complete"] = ok and all(
                classify(c)["reporting"][:3] == "REP" for c in runs)
        pr_rows.append(row)
    open_issues = [i["number"] for i in issues
                   if isinstance(i.get("number"), int)
                   and "pull_request" not in i]
    raw_post = {"default_branch": branch, "main_head": main_head,
            "main_head_complete": main_head is not None and repo_ok,
                "open_prs": pr_rows, "open_prs_complete": prs_ok,
                "open_issues": open_issues, "open_issues_complete": iss_ok}
    observed = {"main_head_known": main_head is not None,
                "open_prs_listed": prs_ok and iss_ok and repo_ok,
                "every_check_classified_separately": checks_ok}
    vs = [n for n, ok in (("prs", prs_ok), ("issues", iss_ok)) if ok]
    return {
        "heartbeat": {
            "RAW_PRE": raw_pre, "PREDICT": prediction,
            "ACT": "read-only GitHub API observation",
            "RAW_POST": raw_post,
            "DIFF": {"prediction": prediction, "observed": observed},
            "VERIFY": "VERIFIED" if prediction == observed and checks_ok else "PARTIAL",
            "LEARN": "RSI held (R_next=R); R0 never invented",
        },
        "canonical_math": {"phi": PHI, "alpha": ALPHA, "beta": BETA,
                           "alpha_plus_beta": ALPHA + BETA,
                           "C": "UNKNOWN - O/A/B not measured"},
        "receipt_sha256": sha(raw_post), "verified_scopes": vs,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="ProCityHub/GARVIS")
    p.add_argument("--watch", type=int, default=0)
    p.add_argument("--out", default=os.path.expanduser("~/garvis-sensor.jsonl"))
    a = p.parse_args()
    while True:
        rec = observe(a.repo)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        post = rec["heartbeat"]["RAW_POST"]
        prs = post["open_prs"]
        nums = [x["number"] for x in prs] if isinstance(prs, list) else prs
        print(f"[{now()}] {a.repo} main={str(post['main_head'])[:7]} "
              f"PRs={nums} issues={post['open_issues']} "
              f"verify={rec['heartbeat']['VERIFY']}")
        if isinstance(prs, list):
            for pr in prs:
                if isinstance(pr["sensors"], list):
                    for s in pr["sensors"]:
                        print(f"  PR#{pr['number']} {s['sensor_id']}: "
                              f"exec={s['execution']} obs={s['observation']} "
                              f"-> {s['next_adjustment']}")
        print("receipt", rec["receipt_sha256"], "log", a.out)
        if not a.watch:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    sys.exit(main())
