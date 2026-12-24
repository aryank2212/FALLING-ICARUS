# Security policy

## Reporting a vulnerability

Please **do not open a public issue** for security problems. Use GitHub's private
vulnerability reporting instead: **Security** tab → **Report a vulnerability**
(https://github.com/aryank2212/FALLING-ICARUS/security/advisories/new).

Include what you found, how to reproduce it, and the impact you expect. This is a
volunteer project: reports are handled on a best-effort basis, and you will be
credited in the fix unless you ask not to be.

Only the latest `main` is supported.

## What counts as a vulnerability here

The [threat model](docs/threat_model.md) describes the defences. Breaking any of them is in scope:

| area | examples |
|---|---|
| SSRF-safe fetcher (`skywatch/osint/fetch.py`) | making the server reach loopback, private, link-local or metadata addresses; DNS rebinding past the IP pin; redirect tricks |
| Privacy guardrails | defeating face blur before model input, unlocking location tools after a private-scene declaration, geocoding to an individual dwelling, leaking RDAP personal data or post author fields |
| Agent safety | prompt injection that makes the agent call tools outside its allowlist, reach hosts off the allowlist, or get uncited claims into a report |
| Sensor nodes | forging or replaying node events past HMAC, nonce, sequence or position checks |
| Dashboard | XSS through any data source (OSM names, node IDs, page metadata, filenames), path traversal in artifact endpoints |
| Secrets | any way a key from `.env` ends up in logs, reports, responses or git |

In scope too: bypassing dashboard login, CSRF or the same-origin check, and editing the audit log without
`skywatch audit --verify` noticing. Out of scope: the shared-token design itself (documented), denial of service
against free public APIs, and issues in third-party services.
