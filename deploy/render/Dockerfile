# syntax=docker/dockerfile:1.7
# "Lite" single-service build for a Render free web service (512 MB RAM, 0.1 CPU). One container runs
# NGINX on $PORT, the Next.js app and the FastAPI API with the arq worker inside it. Postgres + pgvector
# and Key Value are separate free Render services (see render.yaml). With no room for self-hosted
# models, embeddings come from Gemini, there is no reranker (RRF order), and X-rays go to the Gemini
# vision model, flagged unvalidated. Files are stored in Postgres. The LLM tiers use Flash-Lite models,
# which have far larger free-tier quotas (about 500 requests a day each) than Flash (about 20), and
# background extraction is paced so visitors' questions keep most of the per-minute quota.
#
# Local test from the repository root:
#   docker build -f deploy/render/Dockerfile -t healthassist-render .

# ---- Next.js production build -------------------------------------------------------------------------
FROM node:22-bookworm-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
ENV NEXT_TELEMETRY_DISABLED=1
RUN npm run build

# ---- Runtime ----------------------------------------------------------------------------------------------
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 UV_LINK_MODE=copy UV_NO_CACHE=1 \
    MALLOC_ARENA_MAX=2
RUN apt-get update && apt-get install -y --no-install-recommends nginx libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv
COPY --from=node:22-bookworm-slim /usr/local/bin/node /usr/local/bin/node

WORKDIR /app
COPY backend/pyproject.toml backend/pyproject.toml
RUN uv pip install --system -r backend/pyproject.toml
COPY backend backend
COPY eval eval
COPY deploy/render deploy/render
COPY --from=web /web/.next/standalone web
COPY --from=web /web/.next/static web/.next/static
RUN chmod +x deploy/render/start.sh

ENV PYTHONPATH=/app/backend \
    EVAL_DIR=/app/eval \
    ENV=demo \
    STORAGE_BACKEND=postgres \
    EMBED_PROVIDER=gemini \
    RERANK_URL= \
    IMAGING_URL= \
    INLINE_WORKER=true \
    LLM_FAST_MODEL=gemini-3.5-flash-lite \
    LLM_STRONG_MODEL=gemini-3.1-flash-lite \
    LLM_FAST_THINKING_BUDGET=-1 \
    LLM_STRONG_THINKING_BUDGET=-1 \
    LLM_BACKGROUND_MIN_INTERVAL_S=30 \
    COOKIE_SECURE=true \
    DB_POOL_SIZE=5 \
    DB_MAX_OVERFLOW=2 \
    PORT=10000
EXPOSE 10000
CMD ["/app/deploy/render/start.sh"]
