# SKYWATCH dashboard image (#46). Core pipeline only: the optional torch-based extras
# (audio, vision) are not installed, so the heuristic classifier and offline agent are used.
#
#   docker build -t skywatch .
#   docker run --rm -p 8000:8000 -v skywatch-data:/data skywatch            # synthetic demo
#   docker compose up                                                       # see compose.yaml
#
# Off loopback the dashboard requires analyst login: the token is printed on start and kept
# in /data/keys/dashboard_token (or set SKYWATCH_DASHBOARD_TOKEN).

FROM python:3.13-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY skywatch ./skywatch
RUN pip install --no-cache-dir --upgrade pip build \
 && python -m build --wheel --outdir /wheels .

FROM python:3.13-slim
LABEL org.opencontainers.image.title="SKYWATCH" \
      org.opencontainers.image.description="Passive airspace awareness and unidentified event triage (observe-only)" \
      org.opencontainers.image.licenses="MIT"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    SKYWATCH_BRAIN=scripted SKYWATCH_DB=/data/adsb.sqlite
# OpenCV (headless) still needs glib at runtime
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 curl \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --system --uid 10001 --home-dir /app --shell /usr/sbin/nologin skywatch \
 && mkdir -p /data && chown skywatch /data
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels
WORKDIR /app
COPY --chown=skywatch eval_results.json ./
USER skywatch
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/api/time || exit 1
ENTRYPOINT ["skywatch"]
CMD ["demo", "--host", "0.0.0.0", "--port", "8000", "--data-dir", "/data"]
