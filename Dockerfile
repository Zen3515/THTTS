# TorchAudio 2.8 requires FFmpeg 4-6 shared libraries as well as the CLI.
# Bookworm supplies FFmpeg 5 for both amd64 and arm64.
FROM python:3.10-slim-bookworm AS base

RUN apt-get update && apt-get install -y --no-install-recommends \
    tini ca-certificates ffmpeg libsndfile1 espeak \
 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.8.11 /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock* ./

RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project

COPY README.md entrypoint.sh ./
COPY src/ ./src/

RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:${PATH}"
ENV TORIO_USE_FFMPEG_VERSION=5

RUN --network=none --mount=type=bind,source=scripts/check_image.py,target=/tmp/check_image.py \
    ffmpeg -version && ffprobe -version && python /tmp/check_image.py

ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/data/huggingface
ENV CACHED_PATH_CACHE_ROOT=/data/cached-path
ENV XDG_CACHE_HOME=/data/cache

EXPOSE 10200

ENV THTTS_BACKEND=vits
ENV THTTS_LOG_LEVEL=INFO
ENV THTTS_HOST=0.0.0.0
ENV THTTS_PORT=10200

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD thtts-healthcheck --host 127.0.0.1 --port "${THTTS_PORT:-10200}" --timeout 3

ENTRYPOINT ["/usr/bin/tini", "--", "./entrypoint.sh"]
