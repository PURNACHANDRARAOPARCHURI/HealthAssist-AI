# syntax=docker/dockerfile:1.7
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv
WORKDIR /app

COPY pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --system -r pyproject.toml
COPY . .
RUN uv pip install --system --no-deps . && useradd -u 10001 -m app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s CMD curl -fs http://localhost:8000/healthz || exit 1
# Uvicorn workers under Gunicorn, async I/O inside each worker. Gunicorn reads the worker count
# from WEB_CONCURRENCY, so it can be tuned per environment without rebuilding.
ENV WEB_CONCURRENCY=4
CMD ["gunicorn", "app.main:app", "-k", "uvicorn.workers.UvicornWorker", "-b", "0.0.0.0:8000", \
     "--timeout", "120", "--graceful-timeout", "30", "--keep-alive", "75"]
