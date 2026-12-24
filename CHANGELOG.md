# Changelog

What changes for someone who runs SKYWATCH. Newest first; versions follow [semantic versioning](https://semver.org).

## [Unreleased]

### Added
- One config file, `skywatch.toml`, for everything that is not a secret; `skywatch config show` and `check`.
- `/healthz`, `/readyz` and Prometheus `/metrics`; logs as JSON with `SKYWATCH_LOG_FORMAT=json`.
- Alerts to Discord and to any webhook (signed JSON), protected ntfy topics, a notice when aircraft data stops and
  when it is back, and `skywatch alerts test`.
- `skywatch backup` and `skywatch restore`.
- Compose services for HTTPS (Caddy) and monitoring (Prometheus with alert rules).
- [Deployment guide](docs/deployment.md).

### Changed
- `--host`, `--port`, `--data-dir`, `--lat`, `--lon` and `--radius-km` take their defaults from the config file or
  the environment. An environment variable that is set but empty now counts as not set.
- Without `SKYWATCH_DB`, aircraft positions are stored in the data directory instead of always in `data/runtime`.
- Server messages are log lines with a time and a part name instead of plain prints.

### Fixed
- In Docker, a `.env` copied from `.env.example` made the live service restart forever.
- In Docker, `skywatch nodes add` and saving API keys in the dashboard failed on the read-only file system.
- A half-written last line in `alerts.jsonl` or `feedback.jsonl`, as after a power cut, kept the server from starting.
- Alert webhooks that hang no longer hold up detection.
