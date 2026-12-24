# Security Policy

## Reporting

Do **not** open a public issue for a vulnerability or exposed secret.
Use GitHub private vulnerability reporting on this repository if enabled,
or contact the maintainer through the ProCityHub GitHub organization.

## Secrets

- Never commit `.env` files, API keys, tokens, or credentials.
- If a secret was exposed in a download, archive, or commit history,
  rotate it immediately; removing the file does not un-expose it.
- Version history may retain removed files; request a purge when needed.

## Supported versions

Only the current `main` branch is supported. Research code is provided
as-is; verify before relying on it in production.
