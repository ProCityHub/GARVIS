# Reply to GitHub issues with local GARVIS

This prototype reads a single GitHub issue, drafts a reply with the local
GGUF runtime, and publishes a comment after you review and approve the exact
text in a terminal. It uses the existing GARVIS stage gate for approval.

Use an installed GARVIS environment with `GARVIS_LLAMA_CHAT` pointing to
the local model executable and `GARVIS_LOCAL_MODEL` pointing to the GGUF file.

```bash
python -m garvis.github_issue_reply draft OWNER/REPO 42
python -m garvis.github_issue_reply publish DRAFT_ID
```

For a public issue, drafting can use anonymous GitHub access. For a private
issue, provide a repository-scoped credential with Issues read access in
`GARVIS_GITHUB_TOKEN`. Publishing requires Issues write access. Supply the
credential in the environment of the process that needs it. The token is
used in GitHub request headers, and the model subprocess receives only the
runtime environment variables it needs. GitHub issue text is sent to the
local inference process, so use a trusted local model executable and host.
The draft uses the issue title and the first 3,000 characters of its body.

The draft, approval record, and publication receipt are stored under
`~/.garvis/github-issue-replies.sqlite3` by default. Use
`--db /path/to/state.sqlite3` before the subcommand to set a different
location. Keep the database private if replies contain private issue details.

After approval, GARVIS attempts publication once. It reads the resulting
comment back and checks the issue and exact body. If the POST outcome is
unclear, use the same draft ID to look for the original comment without
sending another one.

```bash
python -m garvis.github_issue_reply verify DRAFT_ID
```

If verification finds no unique match, inspect the issue before authorizing
another draft. Each draft includes an HTML comment with its delivery ID so
verification can distinguish it from other replies on the same issue.
