#!/usr/bin/env bash
# Starts the image the way compose.yaml does and checks what a new user would try first.
#   scripts/container_smoke.sh [image]
set -euo pipefail
image=${1:-skywatch:ci}
cd "$(dirname "$0")/.."
hard=(--read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges:true)
tmp=$(mktemp -d)
cleanup() {
  code=$?
  if [ $code != 0 ]; then docker logs sw-demo 2>&1 | tail -30; docker logs sw-live 2>&1 | tail -30; fi
  docker rm -fv sw-demo sw-live >/dev/null 2>&1 || true
  rm -rf "$tmp"
  exit $code
}
trap cleanup EXIT
code() { curl -s -o /dev/null -w '%{http_code}' "$@"; }
want() { [ "$2" = "$3" ] || { echo "FAIL: $1: got $2, want $3"; exit 1; }; echo "ok: $1"; }
healthy() {
  for _ in $(seq 1 90); do
    [ "$(docker inspect -f '{{.State.Health.Status}}' "$1")" = healthy ] && { echo "ok: $1 is healthy"; return; }
    sleep 1
  done
  echo "FAIL: $1 did not become healthy"; exit 1
}

for p in live https monitoring; do docker compose --profile "$p" config -q; done
echo "ok: compose.yaml is valid"

docker run -d --name sw-demo "${hard[@]}" --health-interval 2s -p 127.0.0.1:18000:8000 "$image" >/dev/null
# A live station with a config file and the settings a .env written outside Docker may hold (paths that do not exist here).
printf '[station]\nlat = 52.05\nlon = 5.15\n' > "$tmp/skywatch.toml"
chmod -R a+rX "$tmp"
docker run -d --name sw-live "${hard[@]}" --health-interval 2s -p 127.0.0.1:18001:8000 -v "$tmp:/app/config:ro" \
  -e SKYWATCH_LOG_FORMAT=json -e SKYWATCH_METRICS_TOKEN=smoke -e SKYWATCH_RETENTION_DAYS= "$image" serve --live >/dev/null
healthy sw-demo
healthy sw-live
want "login wall" "$(code http://127.0.0.1:18000/api/state)" 401
want "metrics need the token" "$(code http://127.0.0.1:18001/metrics)" 401
want "metrics" "$(code -H 'Authorization: Bearer smoke' http://127.0.0.1:18001/metrics)" 200
[ "$(docker exec sw-demo id -u)" != 0 ] && echo "ok: not root"
docker exec sw-live skywatch config check
docker exec sw-live skywatch nodes add phone-1 >/dev/null && echo "ok: a node can be added"
docker exec sw-live skywatch backup >/dev/null && echo "ok: backup"
docker logs sw-live | python3 -c 'import json, sys; [json.loads(x) for x in sys.stdin]' && echo "ok: every log line is JSON"
