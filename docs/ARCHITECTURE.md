# HealthAssist AI: Architecture v2

## 1. What changed from v1

| Concern | v1 (diagram) | v2 (this repo) | Why |
|---|---|---|---|
| Frontend | Streamlit | **Next.js 15** (App Router, streaming UI) behind NGINX | Streamlit re-runs the script per interaction and cannot scale to many concurrent users or stream tokens |
| Ingestion | Synchronous in the request | **Async pipeline** (Redis/arq workers), upload returns `202` in ms | A 40-page scanned PDF takes ~15 s to OCR, which must not block an API worker |
| Model hosting | In-process | **Dedicated model servers**: HF TEI (embeddings, reranker), inference service (DenseNet121) | Each scales independently, uses dynamic batching, and can move to GPU without touching the API |
| Retrieval | Vector search only | **Hybrid**: pgvector HNSW + Postgres FTS → RRF → cross-encoder rerank | Embeddings blur exact tokens (drug names, doses, lab codes); lexical search catches them |
| Coordinator | LLM-routed | **Rule-based router** (~0 ms) plus parallel fan-out | Saves a full LLM round-trip (~0.5–1 s) on every question |
| Document and image agents | Run per question | **Precomputed at upload**; agents read results from the DB | Moves heavy work off the critical path |
| LLM | Single Gemini model | **Tiered**: Flash (thinking off) by default, Pro for complex or multimodal questions, automatic fallback | Low latency for most questions, depth only when needed |
| Validation | LLM check | **Deterministic checks** (citation ids, coverage, numeric grounding) + **Flash judge**, with one regeneration on failure | Catches hallucinated citations and numbers cheaply and reliably |
| PHI | Not addressed | Reversible **pseudonymisation** before any external LLM call; Vertex AI under a BAA | HIPAA minimum-necessary principle |
| Quality | Not measured | **Eval harness with ≥ 0.90 release gates** in CI | "Crosses 90" has to be measured on your data, not assumed |

## 2. System diagram

```mermaid
flowchart LR
  U[Browser] -->|HTTPS| GW[NGINX gateway<br/>TLS, rate limit, SSE passthrough]
  GW --> WEB[Next.js web]
  GW --> API[FastAPI API x N<br/>JWT, RBAC, audit]
  API -->|enqueue| Q[(Redis<br/>queue, cache, rate limit)]
  Q --> W[Workers x N<br/>OCR, chunk, embed, extract]
  API & W --> PG[(Postgres 17 + pgvector<br/>HNSW + FTS + audit)]
  API & W --> S3[(S3 / SeaweedFS<br/>SSE-encrypted PHI)]
  W --> EMB[TEI: bge-m3]
  API --> EMB
  API --> RR[TEI: bge-reranker-v2-m3]
  W --> IMG[Inference: DenseNet121<br/>micro-batching + Grad-CAM]
  API & W --> LLM[Gemini 2.5 Flash / Pro<br/>via Vertex AI + BAA]
  API -. OTLP / Prometheus .-> OBS[Observability]
```

### Agent graph (LangGraph)

```mermaid
flowchart LR
  S((start)) --> C[Coordinator<br/>rule router]
  C -->|parallel| D[Document analysis]
  C -->|parallel| R[Retriever<br/>hybrid + rerank]
  C -->|parallel| I[Imaging]
  C -->|chit-chat| G
  D & R & I --> G[Medical reasoning<br/>Gemini, streamed]
  G --> V[Validator<br/>deterministic + judge]
  V -->|fail, 1 retry| G
  V -->|pass| E((end))
```

## 3. Model selection

| Task | Model | Why this one | Latency target | Gate |
|---|---|---|---|---|
| OCR | PyMuPDF text layer → **RapidOCR (PP-OCRv4, ONNX)** fallback | Text layer is exact and ~5 ms/page; PP-OCRv4 is accurate and fast on CPU | ~0.3 s/scanned page | char accuracy ≥ 0.95 |
| Embeddings | **BAAI/bge-m3** (1024-d, 8k ctx) | Strong open retriever, long context fits whole note sections, multilingual | < 30 ms/query (TEI) | Recall@10 ≥ 0.90 |
| Reranker | **BAAI/bge-reranker-v2-m3** | Cross-encoder; large precision@k gain over bi-encoder alone | < 120 ms / 40 docs | MRR ≥ 0.90 |
| Extraction | **Gemini 2.5 Flash**, structured output | Schema-constrained JSON, cheap, runs off-path | async | micro-F1 ≥ 0.90 |
| Reasoning | **Gemini 2.5 Flash** → **2.5 Pro** for complex/multimodal | Flash for time-to-first-token; Pro for depth | TTFT < 1.5 s | MedQA acc ≥ 0.90 |
| Validator | **Gemini 2.5 Flash** (thinking off) + rules | Fast judge; rules catch the most common failure (fake citations) | < 1 s | agreement ≥ 0.90 |
| CXR imaging | **DenseNet121** (TorchXRayVision `res224-all`) | Trained on 8 public CXR datasets (~800k images); calibrated outputs | < 150 ms CPU, batched | per-class AUROC ≥ 0.90 |
| CT / MRI | Gemini vision, **flagged unvalidated** | No validated open model is wired in yet | async | not gated: shown as low-confidence |

### About "every model ≥ 90"

No model reaches 90 on every benchmark, and no code can promise it. This system enforces it
instead:

1. `eval/run_eval.py` measures each model on held-out data and **fails the release** if a gate is
   missed (`eval/thresholds.yaml`).
2. For imaging, DenseNet121's published per-class AUROC ranges from roughly 0.75 to 0.93
   depending on the pathology. The gate is therefore **per class**: classes that pass are marked
   `validated` and shown with confidence; the rest are shown as low-confidence and the LLM is
   told to recommend radiologist review. The system never presents an unvalidated class as reliable.
3. If a gate fails, the levers are: fine-tune on local data (imaging, extraction), swap in a
   domain model (for example MedCPT for retrieval), raise the reranker candidate pool, or route to
   the strong LLM tier.

## 4. Latency budget (chat, typical)

| Stage | Budget | How |
|---|---|---|
| Coordinator | ~0 ms | regex router |
| Parallel specialists | 150–250 ms | retrieval (embed 20 ms + SQL 30 ms + rerank 100 ms) ∥ DB reads |
| Reasoning, first token | 400–900 ms | Flash with thinking off; prompt holds only the top 8 chunks |
| Validator | 300–800 ms | runs after streaming, so it does not delay first token |
| **Perceived (TTFT)** | **< 1.5 s p95** | |

Caches: query embeddings (24 h), retrieval results (10 min, keyed on exact query and scope; a
semantic cache was rejected on purpose: "dose for child" ≈ "dose for adult" in vector space).

## 5. System design principles applied

- **Stateless API**: horizontally scalable; all state lives in Postgres, Redis and S3.
- **Async and event-driven** ingestion with idempotent jobs (deterministic job ids, content-hash dedup).
- **Bulkheads**: model servers are separate processes; a slow reranker cannot starve the API.
- **Circuit breakers, timeouts, retries with jitter, graceful degradation**: if the reranker is
  down, results fall back to RRF order; if Gemini Pro fails, requests drop to Flash; if the judge
  fails, the response still ships with deterministic checks.
- **Backpressure**: the inference queue is bounded (`503 Retry-After`); there are edge and per-user rate limits.
- **Least privilege**: RBAC plus row-level care-team scoping; researchers get aggregates only;
  a missing record and a forbidden one both return 404.
- **Security**: Argon2id, 15-minute JWT access tokens in memory, rotating single-use refresh
  tokens in httpOnly cookies, login lockout, magic-byte upload validation, append-only audit log
  enforced by a DB trigger, SSE encryption on S3, no public URLs for PHI.
- **Observability**: JSON logs with request ids, Prometheus metrics per pipeline stage, OpenTelemetry traces.

## 6. Scaling path

| Load | Change |
|---|---|
| ~100 concurrent users | Defaults in `docker-compose.yml` |
| ~1k | Kubernetes with an HPA on the API (CPU) and workers (queue depth via KEDA); TEI and inference on one GPU node; Postgres read replica for search |
| ~10k+ | Partition `chunks` by tenant; move vectors to a dedicated store if HNSW exceeds RAM; run Gemini with provisioned throughput |
