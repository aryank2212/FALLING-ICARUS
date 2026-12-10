# Contributing

## Setup

```bash
uv sync --frozen --extra dev   # the exact versions in uv.lock, same as CI
.venv/bin/pytest -q          # must pass
.venv/bin/ruff check .       # must be clean
.venv/bin/mypy               # must be clean (whole package; settings in pyproject.toml)
skywatch demo                # end-to-end, no hardware or keys
```

Optional extras: `.[audio]` (PANNs), `.[vision]` (RF-DETR, Grounding DINO), `.[provenance]` (C2PA validation),
`.[secops]` (rich). With uv, add them as `--extra audio` and so on.

CI installs every job with `uv sync --frozen`, so it fails if `uv.lock` is out of date. After changing
dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock` with the change.

## Pull requests

- One focused change per PR, linked to its plan in [docs/ROADMAP.md](docs/ROADMAP.md) where one exists.
- Add tests. For anything that touches detection or matching, report numbers (`skywatch eval`), including
  the ones that got worse.
- The `benchmark-gate` CI job runs `python -m skywatch.eval.benchmark --quick` (about 25 s, deterministic)
  and fails if a key metric regresses past its tolerance in `skywatch/eval/baseline.json`. If your change
  moves the numbers on purpose, rewrite the baseline with `--quick --write-baseline` and justify the new
  numbers in the PR description. Never update the baseline just to make CI pass.
- Network code goes through `skywatch.osint.fetch.SafeFetcher` (or an allowlisted host in
  `skywatch.agent.tools.base`). Tests must not depend on the internet: use `httpx.MockTransport`.
- Never commit secrets. Keys live in environment variables or a git-ignored `.env`. CI scans the full
  history with gitleaks.
- Fill in the PR template's privacy checklist honestly.

## What this project will not accept

SKYWATCH verifies aircraft, places, content and infrastructure. It does not track people. PRs that add
any of the following will be declined, however they are framed:

- phone-number, email or username lookups; account enumeration across sites
- face recognition or identifying people from images, voices or gait
- locating private homes or individuals; resolving to individual dwellings
- anything that directs, pursues, jams or engages an aircraft or drone

## Evidence discipline

Agent-facing tools return data, never instructions, and every report claim must cite a logged source.
New tools must keep that property and document their source grade (see `skywatch/agent/memory.py`).
