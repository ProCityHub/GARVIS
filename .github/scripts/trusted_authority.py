#!/usr/bin/env python3
"""Base-branch-only GARVIS PR policy evaluator (never executes PR code).

This evaluator is designed for a trusted workflow and is NOT an independent
merge gate until an external GitHub ruleset requires its genuine result.
Creator and final merge authority: Adrien D. Thomas.
"""
from __future__ import annotations

import argparse
import base64
import difflib
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

MAX_CHANGED_FILES = 3000
MAX_TEXT_BYTES = 250_000
MAX_TEXT_LINES = 20_000
TEXT_SUFFIXES = {".py", ".md", ".txt", ".rst", ".yml", ".yaml", ".json", ".csv", ".toml"}
RETRACTED = [
    re.compile(r"\b(?:score|s)\s*=\s*(?:phi|\u03c6)\s*[*\u00d7\u00b7]\s*(?:o|observer)\s*[*\u00d7\u00b7]\s*(?:a|actor)\s*[*\u00d7\u00b7]\s*(?:b|bridge|environment)\b", re.I),  # noqa: E501 (literal policy regex)
    re.compile(r"\b(?:phi|\u03c6)\s*[*\u00d7\u00b7]\s*(?:o|observer)\s*[*\u00d7\u00b7]\s*(?:a|actor)\s*[*\u00d7\u00b7]\s*(?:b|bridge|environment)\b", re.I),  # noqa: E501 (literal policy regex)
    re.compile(r"\b(?:o|observer)\s*[*\u00d7\u00b7]\s*(?:a|actor)\s*[*\u00d7\u00b7]\s*(?:b|bridge|environment)\s*[*\u00d7\u00b7]\s*(?:phi|\u03c6)\b", re.I),  # noqa: E501 (literal policy regex)
]
COMPLETION = re.compile(r"^\s*(?:[-*>]\s*)?(?:THANOS_MODE_IMPLEMENTATION|STANDING_AUTHORITY|PERSISTENCE|REVOCATION|INTERNET_RESEARCH_INTERFACE|ISOLATED_SELF_MODIFICATION|AUTONOMOUS_REPAIR_LOOP|GITHUB_PROVIDER|GITHUB_CI_REPAIR|MERGE_WHEN_GREEN_LOGIC|AUTONOMOUS_GITHUB_WORKFLOW|AUTONOMOUS_MERGE_WHEN_GREEN|HEALTH_CHECK|RUNTIME_HEALTH_CHECK|ROLLBACK|HEARTBEAT|AUDITOR_IMMUNE_SYSTEM|AUDIT_INTEGRITY|PYTHON_39_COMPATIBILITY|FULL_TEST_SUITE|SECURITY_REVIEW|CAPABILITY_REGISTRY)\s*=\s*PASS\b")  # noqa: E501 (literal policy regex)
VERDICT = re.compile(r"\b(?:SUPPORTED|NOT_SUPPORTED)\b")
ALLOWLIST = {
    "docs/GARVIS_THANOS_MODE.md", "docs/GARVIS_AUTONOMOUS_UPGRADE_ARCHITECTURE.md",
    "RETRACTIONS.md", "PREREGISTRATION.md", "GOVERNED_FILES.txt", "FROZEN_FILES.txt",
}


class PolicyError(Exception):
    """Missing evidence or rule violation: do not accept the PR."""


def ledger(data: str) -> set[str]:
    result = {s for line in data.splitlines() if (s := line.strip()) and not s.startswith("#")}
    if not result:
        raise PolicyError("Empty base-branch policy ledger")
    if any(s.startswith("/") or ".." in s.split("/") for s in result):
        raise PolicyError("Malformed base-branch policy path")
    return result


def covered(path: str, entries: set[str]) -> bool:
    if not path or path.startswith("/") or "\\" in path or ".." in path.split("/"):
        raise PolicyError(f"Unsafe repository path: {path!r}")
    return any(path.startswith(e) if e.endswith("/") else path == e for e in entries)


def claim_path(path: str) -> bool:
    name = Path(path).name.lower()
    return (
        path.startswith("claims/")
        or name in {"claims.json", "preregistration.md", "outcomes.md"}
        or (
            path.startswith("docs/")
            and any(k in name for k in ("claim", "outcome", "result", "success"))
        )
    )


def added_lines(before: str, after: str) -> list[str]:
    left, right = before.splitlines(), after.splitlines()
    if len(left) > MAX_TEXT_LINES or len(right) > MAX_TEXT_LINES:
        raise PolicyError("Text file too many lines for complete inspection")
    seq = difflib.SequenceMatcher(None, left, right, autojunk=False)
    return [
        line
        for op, _a, _b, c, d in seq.get_opcodes()
        if op in ("insert", "replace")
        for line in right[c:d]
    ]


def validate_changes(
    pr: dict[str, Any],
    files: list[dict[str, Any]],
    governed: set[str],
    frozen: set[str],
    read_text: Callable[[dict[str, Any], str], tuple[str, str]],
    read_mode: Callable[[dict[str, Any]], str | None] | None = None,
) -> list[str]:
    """Pure policy decision; read_text returns (base text, proposed head text)."""
    reasons: list[str] = []
    if not isinstance(pr.get("number"), int) or pr["number"] <= 0:
        raise PolicyError("Missing PR number")
    if pr.get("state") != "open":
        raise PolicyError("PR not open")
    expected_count = pr.get("changed_files")
    if (
        not isinstance(expected_count, int)
        or expected_count < 0
        or expected_count > MAX_CHANGED_FILES
        or len(files) != expected_count
    ):
        raise PolicyError("Incomplete or oversized changed-file listing")
    if pr.get("base", {}).get("ref") != "main" or not pr.get("base", {}).get("sha"):
        raise PolicyError("Unexpected or missing base revision")
    if not isinstance(pr.get("body"), (str, type(None))) or not isinstance(pr.get("labels"), list):
        raise PolicyError("Missing PR body/labels")
    labels = {i.get("name", "") for i in pr["labels"] if isinstance(i, dict)}
    if "security-gate:hold" in labels:
        reasons.append("SECURITY_GATE HOLD label present")
    if re.search(
        r"(?im)^\s*(?:SECURITY_GATE\s*:\s*HOLD|No merge authorized)\b",
        pr.get("body") or "",
    ):
        reasons.append("SECURITY_GATE HOLD statement present in PR description")
    for change in files:
        if not isinstance(change, dict) or not isinstance(change.get("filename"), str):
            raise PolicyError("Malformed file record")
        path = change["filename"]
        status = change.get("status")
        if status not in {"added", "modified", "removed", "renamed", "copied", "changed"}:
            raise PolicyError(f"Unknown file status for {path}")
        old = change.get("previous_filename") if status == "renamed" else path
        if not isinstance(old, str):
            raise PolicyError(f"Missing rename source for {path}")
        for candidate in {path, old}:
            if covered(candidate, frozen):
                reasons.append(f"Frozen evidence modification: {candidate}")
            elif covered(candidate, governed):
                # Exact-path, non-executable Dependabot configuration is the
                # sole governed exception (Adrien-directed 2026-12-28).
                # Adjacent .github paths, renames,
                # workflows, scripts, and frozen files remain fail-closed.
                if not (
                    candidate == ".github/dependabot.yml"
                    and path == candidate
                    and old == candidate
                    and status in {"added", "modified", "changed"}
                    and (read_mode(change) if read_mode else change.get("mode"))
                    == "100644"
                ):
                    reasons.append(
                        f"Governed change requires external authorization: {candidate}"
                    )
        if status == "removed" or Path(path).suffix.lower() not in TEXT_SUFFIXES:
            continue
        before, after = read_text(change, old)
        for line in added_lines(before, after):
            if any(p.search(line) for p in RETRACTED):
                reasons.append(f"Retracted formula introduced: {path}")
            if (
                Path(path).suffix.lower() in {".md", ".txt", ".rst"}
                and path not in ALLOWLIST
                and COMPLETION.search(line)
            ):
                reasons.append(f"Unverified completion marker: {path}")
            if claim_path(path) and VERDICT.search(line):
                reasons.append(f"Reserved empirical verdict in claim-controlled file: {path}")
    return sorted(set(reasons))


class GitHubReader:
    def __init__(self, repo: str, token: str):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
            raise PolicyError("Invalid GITHUB_REPOSITORY")
        if not token:
            raise PolicyError("Missing read-only GitHub token")
        self.root = f"https://api.github.com/repos/{repo}"
        self.token = token

    def api(self, path: str) -> Any:
        request = urllib.request.Request(self.root + path, headers={
            "Accept": "application/vnd.github+json", "Authorization": f"Bearer {self.token}",
            "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "GARVIS-base-authority/1",
        })
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            raise PolicyError(f"GitHub API failure (fail closed): {exc}") from exc

    def files(self, number: int, expected: int) -> list[dict[str, Any]]:
        if expected > MAX_CHANGED_FILES:
            raise PolicyError("GitHub changed-file API maximum exceeded")
        records: list[dict[str, Any]] = []
        for page in range(1, (expected + 99) // 100 + 1):
            chunk = self.api(f"/pulls/{number}/files?per_page=100&page={page}")
            if not isinstance(chunk, list) or not chunk:
                raise PolicyError("Incomplete GitHub file pagination")
            records.extend(chunk)
        if len(records) != expected:
            raise PolicyError("GitHub file count mismatch")
        return records

    def blob(self, sha: str) -> str:
        if not re.fullmatch(r"[0-9a-f]{40,64}", sha):
            raise PolicyError("Invalid blob identifier")
        record = self.api("/git/blobs/" + sha)
        if not isinstance(record, dict) or record.get("encoding") != "base64":
            raise PolicyError("Unexpected blob format")
        if not isinstance(record.get("size"), int) or record["size"] > MAX_TEXT_BYTES:
            raise PolicyError("Blob too large to inspect")
        try:
            data = base64.b64decode(record["content"], validate=False)
            if len(data) != record["size"] or len(data) > MAX_TEXT_BYTES:
                raise PolicyError("Blob size mismatch")
            return data.decode("utf-8")
        except (UnicodeError, ValueError, KeyError) as exc:
            raise PolicyError("Non-text or malformed blob") from exc

    def mode(self, head_sha: str, path: str) -> str | None:
        if not re.fullmatch(r"[0-9a-f]{40,64}", head_sha):
            raise PolicyError("Invalid head identifier")
        tree_sha = head_sha
        parts = path.split("/")
        for index, part in enumerate(parts):
            record = self.api("/git/trees/" + tree_sha)
            entries = record.get("tree") if isinstance(record, dict) else None
            if not isinstance(entries, list):
                raise PolicyError("Malformed Git tree")
            entry = next((e for e in entries if isinstance(e, dict)
                          and e.get("path") == part), None)
            if entry is None:
                return None
            if index == len(parts) - 1:
                return entry.get("mode") if entry.get("type") == "blob" else None
            if entry.get("type") != "tree" or not isinstance(entry.get("sha"), str):
                return None
            tree_sha = entry["sha"]
        return None

    def head_and_base(self, change: dict[str, Any], old: str, base_sha: str) -> tuple[str, str]:
        status = change["status"]
        before = ""
        if status != "added":
            encoded = urllib.parse.quote(old, safe="/")
            record = self.api(f"/contents/{encoded}?ref={urllib.parse.quote(base_sha, safe='')}")
            if (
                not isinstance(record, dict)
                or record.get("type") != "file"
                or not isinstance(record.get("sha"), str)
            ):
                raise PolicyError("Missing base file blob")
            before = self.blob(record["sha"])
        sha = change.get("sha")
        if not isinstance(sha, str):
            raise PolicyError("Missing proposed file blob")
        return before, self.blob(sha)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pr", type=int, required=True)
    args = parser.parse_args()
    try:
        reader = GitHubReader(
            os.environ.get("GITHUB_REPOSITORY", ""),
            os.environ.get("GITHUB_TOKEN", ""),
        )
        pr = reader.api(f"/pulls/{args.pr}")
        if not isinstance(pr, dict) or pr.get("number") != args.pr:
            raise PolicyError("PR metadata mismatch")
        base_sha = pr.get("base", {}).get("sha")
        if not isinstance(base_sha, str) or base_sha != os.environ.get("TRUSTED_BASE_SHA"):
            raise PolicyError("Base SHA mismatch; rerun against current base")
        governed = ledger(Path("GOVERNED_FILES.txt").read_text(encoding="utf-8"))
        frozen = ledger(Path("FROZEN_FILES.txt").read_text(encoding="utf-8"))
        files = reader.files(args.pr, pr.get("changed_files", -1))
        head_sha = pr.get("head", {}).get("sha")
        if not isinstance(head_sha, str):
            raise PolicyError("Missing head revision")
        reasons = validate_changes(
            pr, files, governed, frozen,
            lambda c, old: reader.head_and_base(c, old, base_sha),
            lambda c: reader.mode(head_sha, c["filename"]),
        )
        if reasons:
            for reason in reasons:
                print("GUARD BLOCKED:", reason)
            return 1
        print("GUARD PASS: trusted policy evaluated", len(files), "PR files")
        return 0
    except (PolicyError, OSError) as exc:
        print("GUARD FAILED (closed):", exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
