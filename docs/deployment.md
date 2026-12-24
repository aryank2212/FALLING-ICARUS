# Deploying SKYWATCH

For one station: a small server or a Raspberry Pi 4/5 with Docker. SKYWATCH is one process with SQLite files; do not
run two copies on the same data.

## 1. Try it

```bash
git clone https://github.com/aryank2212/FALLING-ICARUS && cd FALLING-ICARUS
docker compose up -d
docker compose exec skywatch cat /data/keys/dashboard_token
```

Open <http://localhost:8000> and log in with the token. This is synthetic data. `docker compose down` stops it.

## 2. Your own station

```bash
cp config/skywatch.example.toml config/skywatch.toml     # set [station] lat and lon
cp .env.example .env                                     # optional: API keys and alert channels
docker compose up -d skywatch-live
docker compose exec skywatch-live cat /data/keys/dashboard_token
docker compose exec skywatch-live skywatch config show   # what is in effect, and where it came from
```

The dashboard is on <http://localhost:8001>, for this machine only.

Settings come from, first match wins: command-line options, API keys saved in the dashboard, environment variables and
`.env`, `skywatch.toml`. A misspelt name in the file stops the start with a message instead of being ignored. After a change:
`docker compose up -d skywatch-live --force-recreate`.

A `.env` made before the config file existed also holds plain settings, and those win over `skywatch.toml`. Delete the
lines that are not secrets.

## 3. HTTPS and phones

Browsers allow the microphone only over HTTPS. The `https` service puts [Caddy](https://caddyserver.com) in front:

```bash
echo 'SKYWATCH_SITE=192.168.1.20' >> .env      # this machine's address, or a domain name that points to it
docker compose up -d https
docker compose exec skywatch-live skywatch nodes add phone-1 --lat 52.05 --lon 5.15    # prints the node's key once
```

Open `https://192.168.1.20/node` on the phone and enter the key. With an address or a LAN name the browser warns once
about the certificate. A public domain gets a real certificate if ports 80 and 443 are reachable from the internet; then
anyone can also reach the login page, so keep the token long.

## 4. Alerts

Set one or more channels in `.env`: `SKYWATCH_ALERT_NTFY`, `_SLACK`, `_DISCORD` or `_WEBHOOK`. Rules are in `[alerts]`
in the config file. Test the channels with:

```bash
docker compose exec skywatch-live skywatch alerts test
```

SKYWATCH alerts for high-priority incidents, and when aircraft data has been missing for 15 minutes: until it is back,
nothing can be reported as unidentified.

`SKYWATCH_ALERT_WEBHOOK` receives a JSON object:

| field | content |
|---|---|
| `kind` | `incident`, `feed_down`, `feed_up` or `test` |
| `incident_id` | for incidents, and for tests sent from the dashboard |
| `title`, `body`, `link` | text for a person; `link` is empty without `dashboard_url` |
| `priority` | `default` or `high` |

With `SKYWATCH_ALERT_WEBHOOK_SECRET` set, check `X-Skywatch-Signature: sha256=<hex>`, the HMAC-SHA256 of the raw body.
Webhooks must be `https`, and on a public address unless `allow_private = true`.

## 5. Health, metrics and logs

| address | answers |
|---|---|
| `/healthz` | 503 if the live engine or the database is stuck, so a restart may help. Docker's health check uses it. |
| `/readyz` | also 503 without aircraft data or with less than 100 MB of disk left |
| `/metrics` | Prometheus text: decisions, incidents, polls, alerts, investigations, request times, last event per node |

`/metrics` needs `Authorization: Bearer <token>` with `SKYWATCH_METRICS_TOKEN` from `.env`, or a logged-in session. The
`https` service does not pass `/metrics` and `/readyz` to the outside. For Prometheus with ready-made
[alert rules](../deploy/prometheus/alerts.yml), set the token and run `docker compose up -d prometheus`; it is on
<http://localhost:9090>. The rules show there; sending them somewhere needs an Alertmanager.

Docker marks a container unhealthy but does not restart it for that. It restarts one that exits.

In Compose the live service logs one JSON object per line. Incident and investigation lines carry `incident_id`:

```bash
docker compose logs --no-log-prefix skywatch-live | jq 'select(.incident_id == "INC-20261223-0007")'
```

## 6. Backup, restore, upgrade

```bash
docker compose exec skywatch-live skywatch backup --keep 7      # safe while running; add --no-adsb for a small one
docker compose cp skywatch-live:/data/backups ./backups         # and keep a copy on another machine
```

For a daily backup, put the first command in cron with `exec -T`. The file holds the station's private keys and its login
token.

To restore into a new, empty volume:

```bash
docker compose run --rm -v "$PWD/backups:/backups:ro" skywatch-live restore /backups/skywatch-backup-<time>.tar.gz
```

The container's user (uid 10001) must be able to read the file. `restore` refuses a data directory that is not empty.

To upgrade: back up, `git pull`, `docker compose build`, `docker compose up -d skywatch-live`. The database is upgraded at
the start. An older version refuses a newer database, so going back means restoring the backup.

## Without Docker

```bash
uv venv && uv pip install .
cp config/skywatch.example.toml skywatch.toml      # set [station]
.venv/bin/skywatch serve --live
```

Everything above works the same, with data in `data/runtime`. Set `host = "0.0.0.0"` under `[server]` to reach it from other
machines; that turns on the login. With your own reverse proxy, list its address in `trusted_proxies`.

## Making a release

1. Set the version in `pyproject.toml` and `skywatch/__init__.py`, and rename `[Unreleased]` in `CHANGELOG.md` to it.
2. After merging, push a tag: `git tag v0.2.0 && git push origin v0.2.0`.

The Release workflow checks that tag, version and changelog agree, builds the wheel and the amd64 and arm64 images, and
tests them. It publishes only if the repository variable `SKYWATCH_PUBLISH` is `true` (Settings, Secrets and variables,
Actions, Variables): images to `ghcr.io`, and a draft release for you to check. To run a published image instead of building one,
set `SKYWATCH_IMAGE` in `.env`.
