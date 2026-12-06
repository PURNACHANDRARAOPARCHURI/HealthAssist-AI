# HealthAssist AI

[![ci](https://github.com/PURNACHANDRARAOPARCHURI/HealthAssist-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/PURNACHANDRARAOPARCHURI/HealthAssist-AI/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-multi--agent-1C3C3C)
![Next.js](https://img.shields.io/badge/Next.js-15-000000?logo=nextdotjs&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17%20%2B%20pgvector-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

HealthAssist AI reads clinical documents and medical images and answers questions about them.
Clinicians upload PDFs, scanned reports and X-rays. Workers in the background run OCR, index the
text for search, pull out structured clinical facts and analyse the images. A team of AI agents then
answers questions about a patient, streams the answer as it is written, cites every source it used
and checks its own answer before showing it.

**Stack:** FastAPI · LangGraph · Next.js 15 · PostgreSQL 17 + pgvector · Redis/arq · Gemini ·
BAAI bge-m3 and bge-reranker-v2-m3 · DenseNet121 · RapidOCR · NGINX · Docker Compose

> **Not a medical device.** HealthAssist AI supports clinical decisions; it does not make them. The
> sample and evaluation records in this repository are synthetic. No real patient data is
> included.

### ▶ Try it in your browser

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/PURNACHANDRARAOPARCHURI/HealthAssist-AI?quickstart=1)

Click the button to start the whole app in a GitHub Codespace and open it in your browser. You
don't need to install anything. [How it works ↓](#run-it-in-github-codespaces)

---

## Contents

- [Features](#features)
- [System architecture](#system-architecture)
- [Workflows](#workflows)
  - [1. End-to-end request flow](#1-end-to-end-request-flow)
  - [2. Document ingestion pipeline](#2-document-ingestion-pipeline)
  - [3. Medical imaging pipeline](#3-medical-imaging-pipeline)
  - [4. Multi-agent question answering](#4-multi-agent-question-answering-langgraph)
  - [5. CI/CD workflow (GitHub Actions)](#5-cicd-workflow-github-actions)
  - [6. Evaluation and release-gate workflow](#6-evaluation-and-release-gate-workflow)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [Roles and access control](#roles-and-access-control)
- [API overview](#api-overview)
- [Project structure](#project-structure)
- [Local development and tests](#local-development-and-tests)
- [Evaluation and benchmarks](#evaluation-and-benchmarks)
- [Documentation](#documentation)
- [Security and compliance](#security-and-compliance)

---

## Features

| Area | What it does |
|---|---|
| **Document intelligence** | Uploads PDFs and scans. Uses the PDF's own text layer when it has one and falls back to OCR (RapidOCR, PP-OCRv4 on ONNX) when it doesn't. Splits text into chunks by section, embeds them with bge-m3 and extracts structured facts (document type, summary, medications, conditions, labs) with Gemini. |
| **Hybrid search** | Combines pgvector HNSW (meaning) with Postgres full-text search (exact words), merges the two rankings with Reciprocal Rank Fusion (RRF) and re-ranks with a cross-encoder. This catches exact terms such as drug names, doses and lab codes that vector search alone blurs. |
| **Medical imaging** | Chest X-rays go to DenseNet121 (TorchXRayVision). Each finding comes with a Grad-CAM heatmap. A finding counts as "validated" only if its class passed its accuracy gate. Other modalities go to a Gemini vision model and are always marked *unvalidated*. |
| **Multi-agent assistant** | LangGraph agents: a rule-based coordinator runs the document, retrieval and imaging specialists in parallel, then a reasoning agent writes the answer and a validator checks it, with one retry if the check fails. The answer streams over SSE with `[S1]`/`[D1]`/`[I1]` citations. |
| **Knowledge base** | Administrators upload guidelines and reference documents that the assistant can cite in any conversation. |
| **Security** | Five roles plus per-patient care teams. Passwords hashed with Argon2id. Short-lived access tokens (JWT) with rotating refresh cookies. Names and identifiers are swapped for pseudonyms before any external LLM call. Append-only audit log. |
| **Quality gates** | A benchmark harness with pass marks of ≥ 0.90 (OCR ≥ 0.95). A **Model quality** page in the app shows the latest results. |
| **Observability** | JSON logs with request IDs, Prometheus metrics for each pipeline stage, OpenTelemetry traces. |

---

## System architecture

```mermaid
flowchart LR
  U[Browser] -->|HTTPS| GW["NGINX gateway<br/>TLS, rate limit, SSE passthrough"]
  GW --> WEB[Next.js 15 web app]
  GW --> API["FastAPI API<br/>JWT, RBAC, audit, LangGraph"]
  API -->|enqueue jobs| Q[("Redis<br/>arq queue, caches, rate limits")]
  Q --> W["arq workers<br/>OCR, chunk, embed, extract, image"]
  API & W --> PG[("Postgres 17 + pgvector<br/>HNSW + full-text search + audit")]
  API & W --> S3[("S3-compatible storage<br/>SeaweedFS in dev")]
  API & W --> EMB["TEI: BAAI/bge-m3<br/>embeddings"]
  API --> RR["TEI: bge-reranker-v2-m3<br/>cross-encoder"]
  W --> IMG["Inference service<br/>DenseNet121 + Grad-CAM"]
  API & W --> LLM["Gemini<br/>API or Vertex AI"]
  API -. OTLP / Prometheus .-> OBS[Observability]
```

| Service (docker-compose) | Role |
|---|---|
| `gateway` | NGINX on port **8080**; routes `/api` to FastAPI and everything else to Next.js |
| `web` | Next.js 15 frontend (App Router, streaming chat UI) |
| `migrate` | One-shot job: `alembic upgrade head`, then creates the admin from `ADMIN_EMAIL` / `ADMIN_PASSWORD` |
| `api` | FastAPI on Gunicorn/Uvicorn: auth, patients, uploads, search, chat (SSE) |
| `worker` | arq workers: `process_document`, `analyze_image` |
| `embeddings` / `reranker` | Hugging Face Text Embeddings Inference (TEI) serving bge-m3 and bge-reranker-v2-m3 |
| `inference` | DenseNet121 chest X-ray service: groups concurrent requests into small batches, draws Grad-CAM heatmaps and labels each class validated or not |
| `postgres` | PostgreSQL 17 with pgvector |
| `redis` | Job queue, caches, rate limits, refresh tokens |
| `s3` | SeaweedFS S3-compatible object store for development; use AWS S3 or GCS with SSE-KMS in production |

---

## Workflows

### 1. End-to-end request flow

```mermaid
sequenceDiagram
  autonumber
  actor C as Clinician
  participant W as Next.js web
  participant A as FastAPI API
  participant S as S3 storage
  participant P as Postgres
  participant Q as Redis queue
  participant K as arq worker
  participant G as LangGraph agents

  C->>W: Upload PDF, scan or X-ray
  W->>A: POST /api/v1/documents or /images
  A->>A: Check file type by magic bytes, SHA-256 hash, skip duplicates
  A->>S: Store file encrypted at rest
  A->>P: Insert row with status queued and write audit entry
  A->>Q: Enqueue process_document or analyze_image
  A-->>W: 202 Accepted
  Q->>K: Deliver job
  K->>S: Fetch file
  K->>K: Extract text or OCR, chunk, embed, extract entities
  K->>P: Save chunks, vectors, summary and entities, status completed
  C->>W: Ask a question about the patient
  W->>A: POST /api/v1/chat/stream
  A->>G: Run graph with patient scope and chat history
  G-->>W: SSE events: plan, agent, token, validation
  A->>P: Save the final answer with its citations
  A-->>W: SSE done event with answer, citations, model and timings
```

### 2. Document ingestion pipeline

Uploads return in milliseconds. The slow work runs in the background, and running the same job again
gives the same result (job IDs are deterministic, files are deduplicated by content hash, and
reprocessing replaces the document's chunks).

```mermaid
flowchart TD
  A[POST /documents] --> B{"Allowed size and type?<br/>magic-byte check"}
  B -- no --> X[413 / 415 rejected]
  B -- yes --> C{"Duplicate?<br/>SHA-256 content hash"}
  C -- yes --> Y[Return existing document]
  C -- no --> D["Store in S3, insert row: queued<br/>audit log entry"]
  D --> E[Enqueue process_document] --> F[202 Accepted]
  E --> G[Worker: status = processing]
  G --> H{PDF text layer present?}
  H -- yes --> I["PyMuPDF text<br/>~5 ms per page"]
  H -- no --> J["RapidOCR PP-OCRv4<br/>~0.3 s per page"]
  I & J --> K["Clean and segment by section<br/>~280-word chunks, 50-word overlap"]
  K --> L["Embed chunks<br/>TEI bge-m3, 1024-d"]
  K --> M["Structured extraction<br/>Gemini, PHI pseudonymised"]
  L & M --> N["Bulk insert chunks + vectors<br/>store summary and entities"]
  N --> O["status = completed<br/>invalidate retrieval cache"]
  G -. any error .-> Z[status = failed, error saved]
```

Embedding and extraction run at the same time (`asyncio.gather`). If extraction fails, the document
is still indexed and searchable.

### 3. Medical imaging pipeline

```mermaid
flowchart TD
  A[POST /images] --> B[Store image, enqueue analyze_image]
  B --> C{Modality}
  C -- CXR --> D["Inference service<br/>DenseNet121 res224-all"]
  D --> E[Per-class probabilities + Grad-CAM heatmap]
  E --> F{"Class AUROC ≥ 0.90 in<br/>eval/results/imaging.json?"}
  F -- yes --> G[Finding marked validated]
  F -- no --> H["Finding marked unvalidated<br/>assistant recommends radiologist review"]
  C -- "CT / MRI / other, PNG or JPEG" --> I["Gemini vision model<br/>always marked unvalidated"]
  G & H & I --> J[(predictions table + heatmap in S3)]
```

### 4. Multi-agent question answering (LangGraph)

```mermaid
flowchart LR
  S((start)) --> C["Coordinator<br/>rule-based router, ~0 ms"]
  C -->|parallel| D["Document analysis<br/>precomputed summaries + entities"]
  C -->|parallel| R["Retriever<br/>hybrid search + RRF + rerank"]
  C -->|parallel| I["Imaging<br/>stored predictions"]
  C -->|chit-chat| G
  D & R & I --> G["Medical reasoning<br/>Gemini fast tier, strong tier for complex questions<br/>tokens streamed"]
  G --> V["Validator<br/>citation, coverage and number checks<br/>+ LLM judge"]
  V -->|fail, 1 retry with feedback| G
  V -->|pass| E((end))
```

| Agent | Responsibility |
|---|---|
| **Coordinator** | Uses regular expressions to decide which specialists to run (documents, retrieval, imaging), when to use the strong model (differentials, trends, interactions) and when a question is an emergency, with no LLM call. |
| **Document analysis** | Reads the summaries and entities stored at upload time. No LLM call happens here. |
| **Retriever** | Runs a hybrid search (pgvector HNSW and Postgres FTS), merges the results with RRF and re-ranks them with bge-reranker-v2-m3. If the reranker is down, it keeps the RRF order. |
| **Imaging** | Reads the stored predictions and keeps the validated/unvalidated label on each finding. |
| **Reasoning** | Writes the answer with Gemini from the top sources and cites each claim as `[S#]` (search results), `[D#]` (documents) or `[I#]` (images). If the strong model fails, it falls back to the fast model. |
| **Validator** | Checks that every citation exists, that the answer covers the sources and that every number in it appears in a source, then asks a fast LLM judge. If the answer fails, it is regenerated once with the validator's feedback. |

Patient names and identifiers are replaced with pseudonyms before any text reaches an external
LLM and are restored in the answer.

### 5. CI/CD workflow (GitHub Actions)

Defined in [`.github/workflows/ci.yml`](.github/workflows/ci.yml). It runs on every push to `main`,
on every pull request, and when you start it by hand from the Actions tab.

```mermaid
flowchart LR
  T["push to main, pull request<br/>or manual run"] --> B["backend job<br/>ubuntu-latest, Python 3.12 via uv<br/>ruff check, pytest"]
  T --> F["frontend job<br/>ubuntu-latest, Node 22<br/>npm ci, tsc --noEmit, next build"]
  B --> E["eval-gate job<br/>manual runs only, when STAGING_RUNNER is true<br/>self-hosted staging runner<br/>run_eval.py --suite all"]
  E --> R{All gates passed?}
  R -- yes --> OK[Release allowed]
  R -- no --> NO[Workflow fails, release blocked]
```

| Job | Runner | Steps |
|---|---|---|
| `backend` | `ubuntu-latest` | Check out the code, set up uv, create a Python 3.12 venv, `uv pip install -e ".[dev]"`, `ruff check .`, `pytest -q` |
| `frontend` | `ubuntu-latest` | Check out the code, set up Node 22 with an npm cache, `npm ci`, `npm run lint` (TypeScript type check), `npm run build` |
| `eval-gate` | `self-hosted, staging` | Manual runs only, after `backend` succeeds: `docker compose run --rm api python /eval/run_eval.py --suite all` against the staging stack and its private datasets |

> **Turning on `eval-gate`:** register a [self-hosted runner](https://docs.github.com/actions/hosting-your-own-runners)
> with the labels `self-hosted` and `staging`, Docker installed and the datasets in `eval/datasets/`.
> Then set the repository variable `STAGING_RUNNER` to `true` (Settings → Secrets and variables →
> Actions → Variables) and start the workflow from **Actions → ci → Run workflow**. Until then the job
> is skipped. The `backend` and `frontend` jobs always run on GitHub's own runners.

To reproduce CI on your machine:

```bash
# backend
cd backend
uv venv --python 3.12 && uv pip install -e ".[dev]"
uv run ruff check . && uv run pytest -q

# frontend
cd frontend
npm ci && npm run lint && npm run build
```

### 6. Evaluation and release-gate workflow

```mermaid
flowchart LR
  A["build_datasets.py<br/>synthetic corpus, MedQA sample,<br/>NIH ChestX-ray14 test list"] --> B["seed_corpus.py<br/>index synthetic records through<br/>the real upload pipeline"]
  B --> C["run_eval.py --suite all"]
  C --> D{"Every metric meets<br/>thresholds.yaml?"}
  D -- yes --> E["exit 0, release allowed"]
  D -- no --> F["exit non-zero, CI blocks release"]
  C --> G["eval/results/report.json<br/>shown on the Model quality page"]
  C --> H["eval/results/imaging.json<br/>sets which CXR classes count as validated"]
```

---

## Getting started

### Run it in GitHub Codespaces

The fastest way to try the app is in the cloud, with nothing to install:

1. Click **[Open in GitHub Codespaces](https://codespaces.new/PURNACHANDRARAOPARCHURI/HealthAssist-AI?quickstart=1)**,
   or on the repo page click **Code → Codespaces → Create codespace on main**.
2. When asked, paste a **Gemini API key** into `GEMINI_API_KEY`. You can get a free one from
   [Google AI Studio](https://aistudio.google.com/app/apikey). You can skip this step, but the AI
   assistant and document extraction won't work without a key.
3. Wait 5–10 minutes the first time, while the Docker Compose stack builds and downloads about 3 GB
   of models. The terminal prints a welcome note with the **demo admin email and password**.
4. Port **8080** (labelled *HealthAssist AI*) opens in a new browser tab. If it doesn't, open the
   **Ports** tab and click the globe icon next to 8080.

The codespace runs on a 4-core, 16 GB machine and counts against the free Codespaces hours of the
GitHub account that opens it. Stop it from [github.com/codespaces](https://github.com/codespaces) when
you're done. The setup lives in [`.devcontainer/`](.devcontainer/).

### Deploy for free on Render (lite mode)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/PURNACHANDRARAOPARCHURI/HealthAssist-AI)

[`render.yaml`](render.yaml) creates three free Render services: one web service (512 MB RAM,
0.1 CPU), Postgres with pgvector, and Key Value (Redis). The full stack needs about 10 GB of RAM, so
this build ([`deploy/render/`](deploy/render/)) runs in **lite mode**:

| Full stack | Lite mode on Render |
|---|---|
| bge-m3 embeddings on TEI | Gemini embeddings (`gemini-embedding-001`, 1024-d) |
| bge-reranker-v2-m3 cross-encoder | No reranker; results keep their RRF order |
| DenseNet121 for chest X-rays (validated classes, Grad-CAM) | Gemini vision for every image, always marked *unvalidated* |
| Separate arq worker containers | Worker runs inside the API process |
| S3 object storage | Files stored in Postgres (`STORAGE_BACKEND=postgres`) |
| Gemini Flash (fast) and a stronger Flash model | `gemini-3.5-flash-lite` and `gemini-3.1-flash-lite`: free-tier keys get about 500 requests a day for each, against about 20 for Flash |
| Extraction runs as soon as a document arrives | Background extraction waits 30 s between calls, so visitors' questions keep most of the per-minute quota |

1. Click **Deploy to Render**, sign in, and paste your Gemini API key when asked for
   `GEMINI_API_KEY`.
2. The first deploy builds the image (about 10–15 minutes), then queues 12 demo patients with 72
   documents. Because of the pacing above, documents are indexed about one every 30 seconds, so the
   full demo set is ready about 40 minutes after the first start. It persists in Postgres after that.
   Sign in with `demo@example.com` / `HealthAssist-demo`. The admin password is the generated value of
   `ADMIN_PASSWORD`, shown in the service's **Environment** tab.

Free-tier limits: the service sleeps after 15 minutes without visitors and takes 1–2 minutes to wake.
Render deletes free Postgres databases 30 days after creation (with a 14-day grace period), after
which you need to create a new one.

### Deploy your own Hugging Face Space

[`deploy/huggingface/`](deploy/huggingface/) packages the whole stack as one container for a Hugging
Face Docker Space (CPU basic: 2 vCPU, 16 GB RAM). Docker Spaces need a Hugging Face PRO
subscription. The folder contains a Dockerfile, the supervisord and NGINX (port 7860) configs, and a
script that creates a public demo account and loads the synthetic patients.

1. Create a **Docker** Space and upload `deploy/huggingface/Dockerfile` and
   `deploy/huggingface/README.md` to the root of the Space. The README holds the Space settings.
2. In the Space settings, add the secret `GEMINI_API_KEY`. The secrets `JWT_SECRET`, `ADMIN_EMAIL` and
   `ADMIN_PASSWORD` are optional. Set the variable `DEMO_SEED=false` to start without demo data.
3. The Dockerfile downloads the code from this repository's `main` branch. After you push changes,
   **Factory rebuild** the Space so it picks them up.

### Prerequisites (local install)

- Docker Desktop or Docker Engine with Compose v2. The default settings fit a machine with 16 GB of RAM.
- A Google Gemini API key ([Google AI Studio](https://aistudio.google.com/)). For real patient data,
  use Vertex AI under a Google Cloud BAA instead (see [Security and compliance](#security-and-compliance)).
- About 5 GB of free disk space. The first start downloads roughly 3 GB of model weights.

### Run the full stack

```bash
git clone https://github.com/PURNACHANDRARAOPARCHURI/HealthAssist-AI.git
cd HealthAssist-AI

cp .env.example .env
# Edit .env and set at least:
#   JWT_SECRET      python -c "import secrets; print(secrets.token_urlsafe(48))"
#   GEMINI_API_KEY  your key
#   ADMIN_EMAIL / ADMIN_PASSWORD   (optional) creates an admin on first start

docker compose up -d --build
```

| URL | What |
|---|---|
| http://localhost:8080 | Web app |
| http://localhost:8080/api/docs | Interactive API docs (Swagger UI, hidden when `ENV=prod`) |

### First steps in the app

1. **Register** as a clinician, or sign in as the admin.
2. **Create a patient**, then upload PDFs, scanned reports or chest X-rays.
3. Watch each upload move through `queued → processing → completed`.
4. Open **AI Assistant**, pick the patient and ask, for example, *"Summarise abnormal labs and
   imaging findings."* The screen shows each agent's progress, the answer as it streams,
   the citations and the validator's verdict.
5. Optional: as an admin, add clinical guidelines under **Knowledge base**.

### Create an admin account later

Admins cannot sign up through the public form. Create one from the command line:

```bash
docker compose run --rm api python -m app.cli create-admin admin@example.com 'a-long-password'
```

### Load demo data (optional)

This adds 12 fictional patients and 72 documents with MRNs `EVAL-1001` to `EVAL-1012`:

```bash
docker compose run --rm api python /eval/build_datasets.py
docker compose run --rm api python /eval/seed_corpus.py --share-with you@example.com
```

---

## Configuration

All settings are environment variables in `.env`; [`.env.example`](.env.example) is the template.
**Never commit `.env`.** It is already listed in `.gitignore`.

| Variable | Default | Purpose |
|---|---|---|
| `JWT_SECRET` | `replace-me` | Key that signs access tokens. **Change it.** |
| `GEMINI_API_KEY` | (empty) | Gemini API key |
| `GEMINI_USE_VERTEX` / `GCP_PROJECT` | `false` / (empty) | Route Gemini calls through Vertex AI (needed for real PHI under a BAA) |
| `LLM_FAST_MODEL` / `LLM_STRONG_MODEL` | Gemini Flash models | Models for the fast and strong tiers |
| `DATABASE_URL` | `postgresql+asyncpg://…@postgres:5432/healthassist` | Postgres connection |
| `REDIS_URL` | `redis://redis:6379/0` | Queue and cache |
| `S3_ENDPOINT` / `S3_BUCKET` / `S3_ACCESS_KEY` / `S3_SECRET_KEY` | SeaweedFS settings for dev | Object storage |
| `EMBED_URL` / `RERANK_URL` / `IMAGING_URL` | addresses of the compose services | Model servers |
| `PHI_REDACTION` | `true` | Replace names and identifiers with pseudonyms before external LLM calls |
| `VALIDATOR_LLM_JUDGE` | `true` | Add the LLM judge on top of the rule-based checks |
| `COOKIE_SECURE` | `false` | Set to `true` when the site is served over HTTPS |
| `ADMIN_EMAIL` / `ADMIN_PASSWORD` | (empty) | Admin created on first start (password of 10+ characters) |
| `API_WORKERS` / `WORKER_REPLICAS` | `2` / `1` | Number of API processes and worker containers; raise both on a server |

---

## Roles and access control

| Role | Access |
|---|---|
| `patient` | Their own linked record only |
| `clinician` | Patients whose care team they belong to: documents, images, assistant |
| `radiologist` | Like a clinician, focused on imaging |
| `researcher` | Aggregate statistics only, no individual records |
| `admin` | Every record and the knowledge base; can only be created from the CLI or `.env` |

Patient records are visible only to the patient's care team. A record that does not exist and one
the user is not allowed to see both return `404`, so nobody can probe which records exist. Every
access to patient data is written to an append-only audit log, and a database trigger blocks
changes to it.

---

## API overview

All endpoints sit under `/api/v1`. The full interactive reference is at `/api/docs`.

| Group | Endpoints |
|---|---|
| **Auth** | `POST /auth/register`, `POST /auth/login`, `POST /auth/refresh`, `POST /auth/logout`, `GET /auth/me` |
| **Patients** | `GET/POST /patients`, `GET /patients/{id}`, `GET /patients/{id}/access`, `GET /patients/{id}/timeline`, care-team and patient-account management |
| **Documents** | `POST /documents` (returns 202), `GET /documents`, `GET /documents/{id}`, `GET /documents/{id}/file`, `POST /documents/{id}/reprocess`, `DELETE /documents/{id}` |
| **Images** | `POST /images` (returns 202), `GET /images`, `GET /images/{id}`, `GET /images/{id}/file`, `GET /images/{id}/heatmap` |
| **Chat** | `POST /chat/stream` (SSE), `GET /conversations`, `GET /conversations/{id}/messages`, `DELETE /conversations/{id}` |
| **Search** | `GET /search` (hybrid search across permitted records) |
| **Analytics** | `GET /analytics/overview`, `GET /analytics/benchmarks` |

---

## Project structure

```
.
├── .github/workflows/ci.yml   CI: backend lint + tests, frontend type check + build, eval gate
├── backend/                   FastAPI service (Python 3.12)
│   ├── app/
│   │   ├── agents/            LangGraph graph, nodes (coordinator → specialists → reasoning → validator), prompts
│   │   ├── api/v1/            REST + SSE routes: auth, patients, documents, images, chat, search, analytics
│   │   ├── core/              settings, security (Argon2id, JWT), Redis, resilience, logging, telemetry
│   │   ├── db/                SQLAlchemy models and async session
│   │   ├── services/          OCR, chunking, retrieval, extraction, LLM client, PHI pseudonymisation, storage, audit
│   │   ├── workers/           arq jobs: process_document, analyze_image
│   │   ├── cli.py             admin bootstrap and create-admin commands
│   │   └── main.py            app factory, middleware, metrics
│   ├── alembic/               database migrations
│   └── tests/                 pytest suite
├── frontend/                  Next.js 15 app: dashboard, patients, AI assistant, search, knowledge base, model quality
├── inference/                 DenseNet121 chest X-ray service (micro-batching, Grad-CAM, labels gated on accuracy)
├── eval/                      build_datasets.py, seed_corpus.py, run_eval.py, thresholds.yaml
├── deploy/                    NGINX gateway, SeaweedFS S3 config, huggingface/ single-container demo build
├── docs/                      ARCHITECTURE.md, TECHNICAL_REPORT.md and its PDF version
├── samples/                   synthetic discharge summary for a quick try
├── docker-compose.yml         full stack
└── .env.example               configuration template
```

---

## Local development and tests

```bash
# Backend (Python 3.12). Lint and tests need no running services.
cd backend
uv venv --python 3.12 && uv pip install -e ".[dev]"
uv run ruff check .
uv run pytest -q

# Frontend. Calls to /api are forwarded to BACKEND_URL (default http://localhost:8000).
cd frontend
npm install
npm run dev        # http://localhost:3000
npm run lint       # TypeScript type check
npm run build      # production build
```

The pytest suite covers chunking, PHI pseudonymisation, security helpers, the validator's
rule-based checks and the page order of OCR output.

---

## Evaluation and benchmarks

```bash
docker compose run --rm api python /eval/run_eval.py --suite all
# or one suite at a time: ocr | retrieval | extraction | llm_qa | groundedness | imaging
```

| Suite | Metric | Gate |
|---|---|---|
| OCR | Character accuracy (1 − character error rate) | ≥ 0.95 |
| Retrieval | Recall@10, MRR, p95 latency | ≥ 0.90, ≥ 0.90, ≤ 400 ms |
| Extraction | Micro-F1 | ≥ 0.90 |
| LLM QA (MedQA-USMLE) | Accuracy, p95 latency | ≥ 0.90, ≤ 8 s |
| Groundedness | Mean grounded score from the judge | ≥ 0.90 |
| Imaging (CXR) | AUROC per class, macro AUROC over validated classes, minimum of 5 validated classes | ≥ 0.90 |

The gates live in [`eval/thresholds.yaml`](eval/thresholds.yaml). Dataset formats and sources are
described in [`eval/datasets/README.md`](eval/datasets/README.md). The datasets themselves are not
committed, because they are large and some have licence restrictions.

Synthetic data is cleaner than real records, so treat these scores as an upper bound. Re-run the
suites on your own held-out data before any clinical use.

---

## Documentation

- [Architecture](docs/ARCHITECTURE.md): design decisions, model selection, latency budget, scaling path
- [Technical report (Markdown)](docs/TECHNICAL_REPORT.md): end-to-end report covering data engineering, models, evaluation, risk scoring and more
- [Technical report (PDF)](docs/HealthAssist_AI_Technical_Report.pdf)

---

## Security and compliance

HealthAssist AI is decision-support software, **not a medical device**. Before you use it with real
patient data:

- Run Gemini through **Vertex AI under a Google Cloud BAA** (`GEMINI_USE_VERTEX=true`).
- Terminate TLS at the gateway and set `COOKIE_SECURE=true`.
- Turn on server-side encryption with `S3_SSE=aws:kms` and use managed Postgres with encryption at rest.
- Confirm privileged roles (clinician, radiologist) through a separate channel, such as a
  licence check, before activating them.
- Keep `PHI_REDACTION=true` so identifiers are replaced with pseudonyms before any external LLM call.

Further safeguards built in: Argon2id password hashing, 15-minute access tokens kept in memory,
single-use rotating refresh tokens in httpOnly cookies, account lockout after failed logins, file
type checks by magic bytes, edge and per-user rate limits, and no public URLs for any patient file.
