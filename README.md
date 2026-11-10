# HealthAssist AI

A multi-agent medical document and imaging intelligence platform: FastAPI, LangGraph, Next.js,
PostgreSQL/pgvector, Gemini and DenseNet121.

The architecture, model choices, latency budget and design principles are in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

```bash
cp .env.example .env          # set JWT_SECRET and GEMINI_API_KEY
docker compose up -d --build  # first run downloads model weights (~3 GB)
open http://localhost:8080    # web app; API docs at http://localhost:8080/api/docs
```

1. Register (as a clinician), create a patient, then upload PDFs, scans or chest X-rays.
2. Watch documents move through `queued → processing → completed` (OCR, indexing, extraction).
3. Open **AI Assistant**, pick the patient and ask a question, for example "Summarise abnormal labs and
   imaging findings". Agent progress, streamed tokens, citations and the validator verdict
   appear live.

## Layout

```
backend/     FastAPI API, LangGraph agents, arq workers, Alembic migrations, tests
inference/   DenseNet121 CXR service (micro-batching, Grad-CAM, accuracy-gated labels)
frontend/    Next.js 15 web app
eval/        Benchmark harness + release gates (thresholds.yaml)
deploy/      NGINX gateway config
```

## Development

```bash
# backend (Python 3.12)
cd backend && uv venv && uv pip install -e ".[dev]" && pytest
# frontend
cd frontend && npm install && npm run dev   # proxies /api to localhost:8000
```

## Benchmarks and release gates

```bash
docker compose run --rm api python /eval/run_eval.py --suite all
```

Put the datasets in `eval/datasets/` (see its README). Every quality gate is ≥ 0.90; the run exits
non-zero if any gate is missed, so CI blocks the release. Imaging AUROC results are written to
`eval/results/imaging.json`, which the inference service uses to label findings as validated.

## Compliance notes

This is decision-support software, not a medical device. Before using it with real PHI: run Gemini
through **Vertex AI under a Google Cloud BAA** (`GEMINI_USE_VERTEX=true`), terminate TLS at the
gateway, set `COOKIE_SECURE=true` and `S3_SSE=aws:kms`, use managed Postgres with encryption at
rest, and verify privileged roles (clinician, radiologist) out-of-band before activating them.
