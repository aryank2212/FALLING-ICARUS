# SKYWATCH dashboard image (#46). Core pipeline only: the optional torch-based extras
# (audio, vision) are not installed, so the heuristic classifier and offline agent are used.
#
#   docker build -t skywatch .
#   docker run --rm -p 8000:8000 -v skywatch-data:/data skywatch            # synthetic demo
#   docker compose up                                                       # see compose.yaml, docs/deployment.md
#
# Off loopback the dashboard requires analyst login: the token is printed on start and kept
# in /data/keys/dashboard_token (or set SKYWATCH_DASHBOARD_TOKEN).

FROM python:3.13-slim AS build
WORKDIR /src
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY skywatch ./skywatch
# The versions and hashes in uv.lock, the same ones CI tests with.
RUN pip install --no-cache-dir "uv==0.13.14" && mkdir /wheels \
 && uv export --frozen --no-dev --no-emit-project --output-file /wheels/requirements.txt --quiet \
 && uv build --wheel --out-dir /wheels .

FROM python:3.13-slim
LABEL org.opencontainers.image.title="SKYWATCH" \
      org.opencontainers.image.description="Passive airspace awareness and unidentified event triage (observe-only)" \
      org.opencontainers.image.licenses="MIT"
# /data is the only writable place: every default path has to point there. Keys saved in the dashboard go to
# SKYWATCH_ENV_FILE, so they survive a restart.
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    SKYWATCH_HOST=0.0.0.0 SKYWATCH_PORT=8000 SKYWATCH_DATA_DIR=/data \
    SKYWATCH_DB=/data/adsb.sqlite SKYWATCH_ENV_FILE=/data/keys/settings.env
# OpenCV (headless) still needs glib at runtime. The OSINT workbench uses Tesseract for scene-text OCR
# and ffmpeg for video; trim the language list (Debian package suffixes) or set WITH_OSINT_TOOLS=0
# for a smaller image.
ARG WITH_OSINT_TOOLS=1
ARG TESSERACT_LANGS="eng deu fra hin rus ukr ara chi-sim jpn kor"
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 curl \
 && if [ "$WITH_OSINT_TOOLS" = "1" ]; then \
      apt-get install -y --no-install-recommends ffmpeg tesseract-ocr \
        $(for l in $TESSERACT_LANGS; do printf 'tesseract-ocr-%s ' "$l"; done); \
    fi \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --system --uid 10001 --home-dir /app --shell /usr/sbin/nologin skywatch \
 && mkdir -p /data && chown skywatch /data
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir --require-hashes -r /wheels/requirements.txt \
 && pip install --no-cache-dir --no-deps /wheels/*.whl && rm -rf /wheels
WORKDIR /app
COPY --chown=skywatch eval_results.json ./
USER skywatch
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${SKYWATCH_PORT:-8000}/healthz" || exit 1
ENTRYPOINT ["skywatch"]
CMD ["demo"]
