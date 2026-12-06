# syntax=docker/dockerfile:1.7
# The whole HealthAssist AI stack in one container, for a Hugging Face Docker Space (free CPU tier:
# 2 vCPU, 16 GB RAM). supervisord runs Postgres + pgvector, Redis, SeaweedFS S3, two TEI model servers,
# the DenseNet121 service, the FastAPI API, the arq worker, the Next.js app and NGINX on port 7860.
#
# The Space repository holds only this file and README.md: the source comes from GitHub `main`.
# To test locally from the repository root, building from the working tree instead:
#   docker build --build-arg SRC=local -f deploy/huggingface/Dockerfile -t healthassist-space .
#   docker run --rm -p 7860:7860 -e GEMINI_API_KEY=... healthassist-space

ARG SRC=github

# ---- Source: GitHub main (Space builds) or the local working tree (testing) ------------------------
FROM alpine:3.21 AS src-github
# The archive changes whenever main moves, so a rebuild never reuses a stale copy.
ADD https://codeload.github.com/PURNACHANDRARAOPARCHURI/HealthAssist-AI/tar.gz/refs/heads/main /tmp/src.tar.gz
RUN mkdir /src && tar -xzf /tmp/src.tar.gz -C /src --strip-components=1

FROM scratch AS src-local
COPY . /src

FROM src-${SRC} AS src

# ---- Next.js production build -------------------------------------------------------------------------
FROM node:22-bookworm-slim AS web
WORKDIR /web
COPY --from=src /src/frontend/package.json /src/frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY --from=src /src/frontend/ ./
ENV NEXT_TELEMETRY_DISABLED=1
RUN npm run build

# ---- Runtime: TEI's CPU image (Debian 12) already has text-embeddings-router and its MKL libraries --
FROM ghcr.io/huggingface/text-embeddings-inference:cpu-1.7

# TEI's MKL preload applies only to the TEI processes (see supervisord.conf), not to Python, Node or Postgres.
ENV LD_PRELOAD="" LD_LIBRARY_PATH="" \
    DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR=/opt/python UV_NO_CACHE=1

RUN mkdir -p /etc/postgresql-common \
 && echo 'create_main_cluster = false' > /etc/postgresql-common/createcluster.conf \
 && apt-get update && apt-get install -y --no-install-recommends gnupg \
 && curl -fsSL https://www.postgresql.org/media/keys/ACCC4CF8.asc | gpg --dearmor -o /usr/share/keyrings/pgdg.gpg \
 && echo "deb [signed-by=/usr/share/keyrings/pgdg.gpg] http://apt.postgresql.org/pub/repos/apt bookworm-pgdg main" \
      > /etc/apt/sources.list.d/pgdg.list \
 && apt-get update && apt-get install -y --no-install-recommends \
      postgresql-17 postgresql-17-pgvector redis-server nginx supervisor \
      libgl1 libglib2.0-0 libstdc++6 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=chrislusf/seaweedfs:3.97 /usr/bin/weed /usr/local/bin/weed
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv
COPY --from=node:22-bookworm-slim /usr/local/bin/node /usr/local/bin/node

# Hugging Face runs Spaces as UID 1000.
RUN useradd -m -u 1000 user
WORKDIR /app

# Backend dependencies (Python 3.12)
COPY --from=src /src/backend/pyproject.toml /app/backend/pyproject.toml
RUN uv python install 3.12 \
 && uv venv --python 3.12 /opt/api \
 && VIRTUAL_ENV=/opt/api uv pip install -r /app/backend/pyproject.toml

# Imaging service dependencies (CPU PyTorch) and baked-in DenseNet121 weights
COPY --from=src /src/inference/requirements.txt /app/inference/requirements.txt
RUN uv venv --python 3.12 /opt/inf \
 && VIRTUAL_ENV=/opt/inf uv pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
 && VIRTUAL_ENV=/opt/inf uv pip install -r /app/inference/requirements.txt \
 && HOME=/home/user /opt/inf/bin/python -c "import torchxrayvision as xrv; xrv.models.DenseNet(weights='densenet121-res224-all')" \
 && chown -R user:user /home/user

# Application code
COPY --from=src /src/backend /app/backend
COPY --from=src /src/inference/server.py /app/inference/server.py
COPY --from=src /src/eval /app/eval
COPY --from=src /src/deploy /app/deploy
COPY --from=web /web/.next/standalone /app/web
COPY --from=web /web/.next/static /app/web/.next/static
RUN chmod +x /app/deploy/huggingface/*.sh \
 && mkdir -p /app/eval/datasets /app/eval/results \
 && chown -R user:user /app/eval

USER user
ENV HOME=/home/user \
    PGDATA=/home/user/pgdata \
    HUGGINGFACE_HUB_CACHE=/home/user/.cache/tei \
    PYTHONPATH=/app/backend \
    ENV=demo \
    DATABASE_URL=postgresql+asyncpg://healthassist:healthassist@127.0.0.1:5432/healthassist \
    REDIS_URL=redis://127.0.0.1:6379/0 \
    S3_ENDPOINT=http://127.0.0.1:8333 \
    S3_ACCESS_KEY=healthassist \
    S3_SECRET_KEY=healthassist-dev-secret \
    S3_BUCKET=healthassist \
    EMBED_URL=http://127.0.0.1:8081 \
    RERANK_URL=http://127.0.0.1:8082 \
    IMAGING_URL=http://127.0.0.1:8001 \
    EVAL_DIR=/app/eval \
    COOKIE_SECURE=true \
    WEB_CONCURRENCY=2 \
    DEMO_SEED=true \
    DEMO_EMAIL=demo@example.com \
    DEMO_PASSWORD=HealthAssist-demo

EXPOSE 7860
ENTRYPOINT ["/app/deploy/huggingface/entrypoint.sh"]
CMD []
