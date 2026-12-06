# HealthAssist AI: End-to-End Technical Report

**Scope.** This report documents the full system in this repository: data ingestion and engineering, retrieval, the pretrained models, the LangGraph agent workflow, the decision logic, security, the open-source stack, integration, deployment, and evaluation.

**Evidence base.** Every statement is drawn from the source tree as of 2026-11-17, including uncommitted working-tree changes. The main sources are `backend/app/**`, `inference/server.py`, `eval/**` (including the built datasets in `eval/datasets/` and the recorded results in `eval/results/report.json`), `docker-compose.yml`, `deploy/**`, `.github/workflows/ci.yml`, `docs/ARCHITECTURE.md` and the git history. Where this report computes a number itself (for example dataset profiles), it says how.

**Status labels used throughout**

| Label | Meaning |
|---|---|
| **Implemented** | Present in the code and on the execution path |
| **Partial** | Present, but incomplete or with a known gap |
| **Measured** | A result exists in `eval/results/report.json` |
| **Not measured** | Dataset and harness exist, but no result is recorded |
| **Target** | A budget or goal stated in docs or config, not an observation |
| **Recommended** | Not in the code; proposed |
| **N/A** | The concept does not apply to this architecture |

---

## 0. Executive summary and key findings

HealthAssist AI is a **clinical decision-support platform**. Clinicians (and, with restrictions, patients and researchers) upload clinical documents and medical images, then ask questions in natural language. The answers are grounded in the patient's own records, cite their sources, and are checked before they are shown.

Its AI is a composition of **pretrained models and one proprietary LLM API**, orchestrated by a **LangGraph workflow**:

- **Text extraction:** the PyMuPDF text layer, falling back to OCR with RapidOCR (PP-OCRv4 on ONNX Runtime).
- **Hybrid retrieval:** dense search with **BAAI/bge-m3** embeddings in pgvector HNSW, plus lexical search with Postgres full-text search. The two lists are fused with Reciprocal Rank Fusion, then reranked by the **BAAI/bge-reranker-v2-m3** cross-encoder.
- **Clinical entity extraction and answer generation:** Google **Gemini** through the `google-genai` SDK. Extraction uses schema-constrained JSON output; answers are streamed.
- **Chest X-ray classification:** **DenseNet121** (TorchXRayVision `densenet121-res224-all`) with Grad-CAM heatmaps.
- **Answer validation:** deterministic citation and number checks, plus an LLM-as-judge.

**This template asked for several things the project does not contain.** There is no tabular dataset, no hand-engineered feature matrix, no supervised model trained in this repository, no SMOTE or cross-validation, and no fraud-style approve/block risk engine. Those sections are kept so the structure matches the request. Each one states plainly that the item is N/A and documents the closest real analogue: chunk and section features in place of tabular features, routing and validation in place of risk scoring, and release gates in place of a model-selection loop.

### Key findings

| # | Finding | Evidence | Impact |
|---|---|---|---|
| F1 | **No model is trained or fine-tuned in this project.** Every model is pretrained and used for inference; Gemini is a hosted API. The "agents" are workflow nodes configured with prompts and rules. | No training scripts, optimisers or checkpoints in the repo | Accuracy depends entirely on model selection, prompting, retrieval design and gating |
| F2 | **Only one metric has been measured.** OCR character accuracy is **0.907** on 24 synthetic degraded pages, which **fails** the 0.95 gate. | `eval/results/report.json` (ran 2026-11-12T06:55Z) | The release gate is currently red; every other quality number is unmeasured |
| F3 | **No imaging class is "validated".** `eval/results/imaging.json` does not exist, so `validated_labels()` returns an empty set and every CXR finding ships flagged "(unvalidated)". | `inference/server.py` `validated_labels()`; `eval/results/` listing | Behaves safely by design, but the AUROC gate has never been exercised |
| F4 | **The chunker silently drops short sections.** Segments under 3 words are discarded (`chunking.py`, `if len(words) < 3`), so two-word allergy lines such as "Penicillin (rash)." are never indexed. On the synthetic corpus, **7 of 168 retrieval questions (4.2 %)** have gold text that appears in no chunk. | Computed by running `chunk_pages` over `eval/datasets/corpus/` | Recall@10 cannot exceed **0.958** on this set. It is also a **safety issue**: allergy facts become unreachable by retrieval, though they remain reachable through the extracted `entities`. |
| F5 | **The PHI redaction has a gap in the validator.** The reasoning prompt and the extraction input are pseudonymised. The judge call in `validator()` sends **raw source text plus the restored answer** to Gemini. The VLM path for non-CXR images sends raw pixels. Dates (DOB, admission) are never redacted. | `agents/nodes.py` `validator`; `workers/main.py` `analyze_image`; `services/phi.py` | Identifiers cross the trust boundary even with `PHI_REDACTION=true` |
| F6 | **The docs and the code disagree on the LLM.** `ARCHITECTURE.md` says Gemini 2.5 Flash and 2.5 Pro. The code defaults to `gemini-3.5-flash` (fast tier) and `gemini-3.8-flash` (strong tier). Both are Flash-class, after commit `d4305b0` ("Pro has no free-tier quota"). | `core/config.py`, `.env.example`, git log | The "strong tier" is a larger thinking budget (1024 tokens) on another Flash model, not a Pro model |
| F7 | **The validator never blocks an answer.** After one failed regeneration the answer still ships, with `validation.passed=false` shown to the user. | `after_validation()` | This is human-in-the-loop by display, not by gating |
| F8 | **Two licences need attention.** `redis:7.4` is **source-available (RSALv2/SSPLv1), not OSI open source**. **PyMuPDF is AGPL-3.0** (or a commercial licence). | `docker-compose.yml`, `pyproject.toml` | Matters if the system is distributed or offered as a service |
| F9 | **Imaging evaluation may leak.** TorchXRayVision's `all` weights were trained on public CXR datasets that include NIH ChestX-ray14. The project evaluates on NIH's official test list, but nothing in the project verifies that those images were excluded from the weights' training data. | `build_datasets.py` `build_imaging`; TorchXRayVision documentation | If any test images overlap the training data, AUROC will be optimistic |

---

# PART 1: PROJECT UNDERSTANDING AND ARCHITECTURE

## 1. Project overview and problem definition

### 1.1 Problem statement
Clinicians spend substantial time finding facts scattered across heterogeneous patient records: discharge summaries, lab reports, radiology reports, scanned faxes and images. Those facts include the current dose of a drug, the latest abnormal lab, an allergy, or an imaging impression. General-purpose LLM chat is unsafe for this job for four reasons:

1. It cannot see the patient's records.
2. It hallucinates numbers and citations.
3. Sending identifiable records to an external API raises HIPAA concerns.
4. It gives no evidence trail.

### 1.2 Limitations of traditional approaches
| Approach | Limitation addressed here |
|---|---|
| EHR keyword search | Misses paraphrase ("heart attack" vs "myocardial infarction"). Addressed by dense retrieval. |
| Pure vector search | Blurs exact tokens such as drug names, doses and lab codes. Addressed by adding lexical FTS and fusing with RRF. |
| Plain LLM chat | No grounding, no citations, hallucinated values. Addressed by RAG, mandatory citations, a deterministic validator and an LLM judge. |
| Synchronous document processing | A 40-page scan blocks an API worker. Addressed by an asynchronous worker queue (arq on Redis). |
| Unvalidated imaging AI | Presents unreliable classes as confident. Addressed by a per-class AUROC gate with an "unvalidated" flag. |

### 1.3 Proposed solution and objectives
- Ingest documents and images asynchronously. Extract text (OCR when needed), chunk it by clinical section, embed it, and extract structured entities **once at upload time**.
- Answer questions with a LangGraph workflow. Specialists run in parallel; a reasoning model writes the answer with citations; a validator checks it.
- Keep latency low: rule-based routing, precomputed specialist outputs, streaming tokens, caches.
- Enforce least privilege (RBAC with care-team row scoping) and auditability (an append-only audit log).
- Gate releases on measured quality (`eval/thresholds.yaml`, ≥ 0.90 for every quality metric).

### 1.4 Requirements
**Functional**
- Register and log in; manage patients and care teams.
- Upload PDF, PNG, JPEG, TIFF and TXT documents, and PNG, JPEG and DICOM images.
- Track processing status (`queued → processing → completed | failed`).
- Run semantic and lexical search over records and the shared knowledge base.
- Chat with streamed tokens, live agent progress, citations, and a validation verdict.
- View a patient timeline, CXR findings and Grad-CAM heatmaps.
- View an analytics overview and a "Model quality" page that reads the eval results.

**Non-functional (as stated in docs and config)**
- Time to first token < 1.5 s at p95. **Target**; never measured.
- Retrieval p95 ≤ 400 ms; imaging p95 ≤ 600 ms; MedQA p95 ≤ 8 s. These are **gates**; none has been measured.
- The API is stateless and scales horizontally.
- Graceful degradation when a dependency fails: circuit breakers, fallbacks.
- HIPAA-oriented controls: audit trail, PHI pseudonymisation, SSE-encrypted storage in production.

### 1.5 Major technical challenges
1. Exact-token fidelity (doses, lab values) alongside semantic recall.
2. Hallucinated citations and numbers in LLM output.
3. Latency with several models in the loop.
4. PHI leaving the trust boundary.
5. Imaging-model reliability that varies widely by pathology.
6. Noisy scanned documents (OCR reading order on skewed scans).

### 1.6 Inputs, intermediate outputs, final outputs
| Stage | Artefact |
|---|---|
| Input | Uploaded files (PDF, image, text, DICOM); a user question; optional patient, document and image selections |
| Intermediate | Page text (`PageText{page, text, method}`), section-tagged chunks, 1024-d embeddings, `tsvector`, `ClinicalExtraction` JSON, CXR findings JSON plus a heatmap PNG, retrieval hits with RRF and rerank scores, the router plan, the draft answer, the validation report |
| Final | A streamed markdown answer with `[S#]/[D#]/[I#]` citations, a citation list with snippets, the validation verdict, per-stage timings, the model used, and a disclaimer, persisted as a `messages` row |

### 1.7 High-level architecture

```mermaid
flowchart LR
  U[Browser: Next.js 15] -->|HTTP :8080| GW[NGINX 1.27<br/>edge rate limit, SSE passthrough]
  GW --> WEB[Next.js server]
  GW --> API[FastAPI on Gunicorn/Uvicorn<br/>JWT, RBAC, audit, LangGraph]
  API -->|enqueue| R[(Redis 7.4<br/>arq queue, caches,<br/>rate limit, refresh tokens)]
  R --> W[arq workers<br/>OCR, chunk, embed, extract, image]
  API & W --> PG[(Postgres 17 + pgvector<br/>HNSW + GIN FTS)]
  API & W --> S3[(SeaweedFS S3)]
  API & W --> EMB[TEI: bge-m3]
  API --> RR[TEI: bge-reranker-v2-m3]
  W --> INF[Inference service<br/>DenseNet121 + Grad-CAM]
  API & W --> LLM[Gemini API / Vertex AI]
```

### 1.8 End-to-end workflow
1. **Upload.** `POST /documents` reads the file, validates it, SHA-256 hashes and deduplicates it, puts it to S3, inserts a `documents` row (`queued`), writes an audit entry, enqueues `process_document`, and returns **202**.
2. **Worker.** Downloads the file, extracts text (text layer or OCR), cleans and section-chunks it, then **concurrently** embeds the chunks (TEI) and extracts entities (Gemini, pseudonymised). It bulk-inserts the chunks with their vectors and stores the summary and entities. Status becomes `completed`, and the retrieval cache is invalidated.
3. **Image upload.** `POST /images` stores the image and enqueues `analyze_image`. For CXR the worker calls the inference service (DenseNet121 + Grad-CAM) and stores a `predictions` row and the heatmap. For other modalities, PNG or JPEG goes to a Gemini VLM and is flagged unvalidated.
4. **Question.** `POST /chat/stream` checks access, attaches the latest 5 documents and 3 images when none were selected (`auto_context`), loads up to 12 history messages, and starts the LangGraph run. It streams SSE events and persists the final message.

---

## 2. Overall system architecture (component by component)

| Layer | Responsibility & why | Input → processing → output | Technology | Next |
|---|---|---|---|---|
| **Data ingestion** | Accept files quickly and safely; decouple heavy work | Multipart upload → size limit (50 MB), magic-byte sniffing, SHA-256, dedup on `(patient_id, sha256)` → S3 object + DB row + queue job | FastAPI, aioboto3, arq | Worker |
| **Data engineering** | Turn files into searchable, structured knowledge | Bytes → text layer/OCR → clean → section detection → windowing → filter → embed → bulk insert | PyMuPDF, RapidOCR, custom chunker, TEI, SQLAlchemy | Postgres |
| **"Feature" layer** (text representations) | Represent chunks for dense and lexical matching | Chunk → `"{section}: {content}"` embedding (1024-d, L2-normalised); generated `tsvector` column | bge-m3 on TEI; Postgres `to_tsvector('english', …)` | Retrieval |
| **ML layer** | Perception and ranking | Embeddings (bi-encoder), reranking (cross-encoder), OCR (PP-OCRv4), CXR classification (DenseNet121) | TEI, ONNX Runtime, PyTorch | Agents / DB |
| **Decision layer** (in place of a risk engine) | Route queries, pick a model tier, threshold findings, accept or regenerate answers | Regex router; tier policy; p ≥ 0.5 positive; AUROC ≥ 0.90 validated; validator pass predicate; release gates | Python rules | Reasoning / UI |
| **Agent layer** | Gather evidence and compose grounded answers | State → specialists (parallel) → reasoning (stream) → validator | LangGraph nodes | Orchestrator |
| **Orchestration** | Control flow, parallelism, retry loop | `StateGraph` with conditional fan-out, join, and a conditional retry edge | LangGraph | API SSE |
| **Security & guardrails** | Least privilege, PHI minimisation, audit, abuse limits | JWT/RBAC/care-team scope; pseudonymiser; validator; rate limits; audit trigger | PyJWT, Argon2, Redis, Postgres trigger, NGINX | All |
| **Backend/API** | REST plus SSE; persistence; auth | Pydantic-validated requests → services → ORJSON / SSE | FastAPI, Gunicorn+Uvicorn | Frontend |
| **Storage** | Durable state | Relational + vectors + FTS (Postgres); blobs (S3); ephemeral (Redis) | Postgres 17 + pgvector, SeaweedFS, Redis | — |
| **Frontend** | UX: patients, upload, chat, search, quality page | fetch-based SSE reader; in-memory access token | Next.js 15, React 19, TanStack Query, Tailwind 4 | API |
| **Monitoring & evaluation** | Latency per stage, request metrics, traces, quality gates | Prometheus histogram `healthassist_stage_latency_seconds`; OTel (optional); eval harness | prometheus-fastapi-instrumentator, OpenTelemetry, `eval/run_eval.py` | CI gate / Quality page |

---

# PART 2: DATA ENGINEERING

## 3. Complete data engineering pipeline

The pipeline is **unstructured-document ETL for retrieval**, not tabular ML preparation. Each operation below follows the requested fields where they apply.

### 3.1 Ingestion and validation (`api/v1/uploads.py`, `documents.py`, `images.py`)
- **What:** Read the upload (capped at `max_upload_mb + 1` bytes) and reject anything over **50 MB** (413) or empty (400). Sniff the type from **magic bytes** (`%PDF`, `\x89PNG`, `\xff\xd8\xff`, TIFF `II*\0`/`MM\0*`, DICOM `DICM` at offset 128, otherwise UTF-8-decodable means text). Check the type against a per-endpoint allow-list (415 if not allowed).
- **Why:** A client-supplied Content-Type cannot be trusted. Magic bytes stop polyglot or mislabelled files from reaching the parsers.
- **Output:** `(bytes, content_type, sha256)`.
- **Problems / limits:** The UTF-8 fallback accepts any decodable binary prefix as `text/plain`. DICOM is accepted for images but not for documents.

### 3.2 Duplicate detection
- **Technique:** SHA-256 content hash. The application checks for an existing `(patient_id, sha256)` row and returns it if found (idempotent upload). The database backs this with `UNIQUE (patient_id, sha256)`.
- **Gap:** Postgres treats NULLs as distinct, so the unique constraint does **not** protect knowledge-base documents (`patient_id IS NULL`). Two concurrent identical KB uploads can both insert. Use `NULLS NOT DISTINCT` (Postgres 15+) or a partial unique index. **Recommended.**
- **Images** are hashed, but the hash is not deduplicated.

### 3.3 Loading to object storage
`storage.put_object` writes to S3 key `documents/{patient_id|kb}/{uuid}` or `images/{patient_id}/{uuid}`, adding `ServerSideEncryption=settings.s3_sse` when it is set (default `None`). The client retries in adaptive mode with up to 4 attempts. PHI is never given a public URL; it is streamed back through authenticated endpoints with `Cache-Control: private, no-store`.

### 3.4 Asynchronous orchestration
`arq` on Redis (`WorkerSettings`: `max_jobs=8`, `job_timeout=600 s`, `keep_result=3600 s`). Jobs get **deterministic IDs** (`doc:{id}`, `img:{id}`), so re-enqueueing is a no-op. Reprocessing appends a random suffix. Redis runs with AOF (`--appendonly yes`) and `noeviction`, so queued jobs survive a restart and are never evicted.

### 3.5 Text extraction (`services/ocr.py`)
1. **PDF text layer:** `page.get_text("text")` with PyMuPDF. A page is accepted when it has ≥ `MIN_TEXT_CHARS = 40` non-whitespace characters, and is tagged `method="text-layer"`. This text is exact.
2. **OCR fallback:** pages below 40 characters are rendered at **200 DPI** and passed to RapidOCR. Detected boxes with recognition confidence **< 0.5 are dropped** (a quality filter, the closest thing to outlier removal in this pipeline).
3. **Images** (`image/*`) always go to OCR; `text/*` is decoded as UTF-8 with replacement.
4. **Reading order** (`_reading_order`, a working-tree change with a unit test): boxes are sorted by vertical centre and grouped into a line when their centre is within a tolerance of the current line's mean centre:

$$\tau = \max(0.5 \cdot \text{median box height},\ 4\,\text{px})$$

   Within each line, boxes are ordered by left x. This replaces the earlier fixed 12-px y-bucketing (`round(y/12)`), which reordered words on skewed scans whenever a line straddled a bucket boundary. `tests/test_ocr_order.py` encodes the skewed-line case.

- **Metric:** OCR character accuracy = 1 − CER. **Measured 0.907** on 24 pages, against a gate of 0.95 (see §8).
- **Open question:** `ocr.py` was last modified at 11:52 IST and the measurement ran at 12:25 IST, with a debug script (`eval/datasets/_raw/dbg_ocr.py`) written seconds later. Whether the API image had been **rebuilt** with the new reading order before the run is *not determinable from the project materials*. The backend image bakes the code in at build time; only `/eval` is volume-mounted.

### 3.6 Cleaning (`chunking._clean`)
- Remove soft hyphens and convert form feeds to newlines.
- De-hyphenate across line breaks: `(\w)-\n(\w) → \1\2`.
- Collapse runs of spaces and tabs; collapse 3+ newlines to 2; strip.

### 3.7 Section segmentation
- A dictionary of **31 header aliases** maps onto **21 canonical sections** (for example "hpi" and "history of present illness" both map to `HPI`; "lab results" maps to `Labs`).
- A line is a header if (a) the whole line minus a trailing colon is a known alias, or (b) it matches `^\s*([A-Za-z][A-Za-z &/]{1,40}?)\s*:\s*(.*)$` with a known alias. In case (b), the text after the colon starts the section body.
- **Why:** Clinical questions map onto sections ("current medications" → Medications). The section label also goes into the embedding input and the lexical index.

### 3.8 Windowing (chunking)
- Word windows of `chunk_words = 280` with `chunk_overlap_words = 50`, so the step is 230 words. A section of ≤ 280 words becomes a single chunk.
- **Filter:** any segment with **fewer than 3 words is dropped**. This causes finding **F4**.
- **Observed on the synthetic corpus** (computed by running `chunk_pages` on all 72 corpus files):

| Statistic | Value |
|---|---|
| Documents | 72 |
| Chunks | 350 (4.86 per document) |
| Words per chunk: mean / median | 18.88 / 19.5 |
| Variance / standard deviation | 83.57 / 9.14 |
| Q1 / Q3 | 11 / 23 |
| Min / max | 3 / 42 |
| IQR outliers (1.5·IQR rule) | 1 |
| Chunks with `section = NULL` (document header block) | 72 |

  **Interpretation:** chunking on this corpus is entirely **section-driven**. No chunk approaches the 280-word window, so the overlap logic never runs. Real records with long narrative sections would exercise it.

### 3.9 Embedding (data transformation into vectors)
`model_clients.embed` posts batches of **32** texts to TEI `/embed` with `normalize: true, truncate: true`. The input string is `f"{section or ''}: {content}"`. The output is 1024-d L2-normalised vectors, serialised as pgvector literals with 6 decimal places.

### 3.10 Structured extraction (runs concurrently with embedding)
`extract_clinical(text[:60000])` calls Gemini (fast tier, `temperature=0.0`, `max_tokens=4096`) with `response_schema=ClinicalExtraction`. Before the call, the text is pseudonymised. Placeholders are restored in the JSON afterwards, and the result is re-validated with Pydantic.

**Schema validation:** a Pydantic model whose `LabResult.flag` is a `Literal["high","low","normal","critical","unknown"]`.

**Failure handling:** `asyncio.gather(..., return_exceptions=True)`. If extraction fails, the document is still indexed (status `completed`) without a summary, and a warning is logged. If embedding fails, the whole job fails.

### 3.11 Loading into Postgres
- Existing chunks for the document are deleted first, so reprocessing is idempotent.
- `executemany` insert into `chunks`. The `tsv` column is a **generated column**: `to_tsvector('english', coalesce(section,'') || ' ' || content)`, stored.
- Indexes:
  - **HNSW** on `embedding` (`vector_cosine_ops`, `m=16`, `ef_construction=64`).
  - **GIN** on `tsv`.
  - B-tree on `document_id` and `patient_id`.

### 3.12 Cache invalidation
After every successful index, document delete and reprocess, `invalidate_cache()` SCANs and deletes all `ret:*` keys. This is correct but O(cache size) and global; at scale, a per-scope version counter would be cheaper (**Recommended**).

### 3.13 Status and operational metrics
Per document: `page_count`, `ocr_pages`, `processing_ms`, `status`, `error` (truncated to 1000 characters). The Prometheus stage histogram covers `hybrid_search`, `rerank`, the agent nodes and `chat_total`.

### 3.14 Items from the template that do not apply
| Template item | Status in this project |
|---|---|
| Missing-value imputation, normalisation, standardisation, categorical encoding of tabular features | **N/A**: no tabular model |
| Class-imbalance handling (SMOTE, class weights) | **N/A**: nothing is trained. Imbalance **is** profiled for the imaging eval set (§4.6). |
| Train/validation/test split | **N/A for training.** For **evaluation**, the project uses held-out splits: the NIH official *test list*, the MedQA *test split*, and synthetic generated data (§4). |
| Data versioning | **Not implemented.** Determinism comes from a fixed seed (`SEED = 20261112`) and `manifest.json` notes. DVC or LakeFS is **Recommended**. |
| Data-quality monitoring in production | **Partial**: only failure status and error strings per document. No drift or quality dashboards. |
| Pipeline orchestration | arq (task queue). No DAG orchestrator; none is needed at this scale. |

---

## 4. Dataset analysis

**No training datasets exist.** All datasets are **evaluation** datasets built by `eval/build_datasets.py`. All the numbers below were computed from the files on disk in `eval/datasets/`.

### 4.1 Synthetic clinical corpus (`corpus/`, `corpus.json`)
- **Source:** a seeded generator (`SEED=20261112`). There are **12 fictional patients** (MRNs `EVAL-1001…1012`), one per clinical profile: heart failure, diabetes, COPD, pneumonia, stroke, cirrhosis, rheumatoid arthritis, hypothyroidism, STEMI, gout, AF with mitral stenosis, and Parkinson's.
- **Six documents per patient** (72 in total): discharge summary, laboratory report, radiology report, procedure note, clinic follow-up, and medication reconciliation. Each is between 50 and 232 words (EVAL-1001 sample: 107/232/65/78/50/65).
- **Vocabulary:** 47 medications (dose and frequency options plus a lay drug class), 30 labs (unit, abnormal range, reference text, lay phrasing), 10 allergies, and social and family history strings.
- **Purpose:** the generator knows every fact it wrote, so gold answers are **exact**.
- **Limitations:**
  - It is clean, templated, single-page text with no OCR noise, abbreviations, negations, copy-forward or contradictions.
  - Every lab is abnormal (each is drawn from its abnormal range).
  - Each patient has exactly one profile.
  - The generator itself states that scores are an **upper bound**. It is not representative of production records.

### 4.2 Retrieval set (`retrieval.jsonl`)
- **168 queries** (14 templates × 12 patients). Each row has `query`, `relevant_contains` (exact gold substrings) and `mrn`; the search is scoped to that patient.
- **Query types:**
  - drug dose
  - drug class, asked in lay terms
  - admission lab
  - post-discharge lab, asked in lay terms
  - allergies
  - imaging impression
  - presenting complaint
  - procedure result
  - smoking or alcohol
  - family history
  - vitals
  - dose change
  - follow-up interval
  - exam findings
- **Relevance definition:** a hit is relevant if its content contains any gold substring, case-insensitively. This is a strict string criterion.
- **Coverage defect:** 7 of 168 rows (4.17 %) are unanswerable because of F4. All 7 are "Does the patient have any drug allergies?" for patients whose allergy text is two words.

### 4.3 Extraction set (`extraction.jsonl`)
- **24 documents**: 12 discharge summaries and 12 clinic follow-up notes.
- **Gold items:** 143 in total, made up of **73 medications, 60 conditions and 10 allergies**. Two patients have no allergy, so the allergy gold list is empty for them.
- **Evaluated fields:** `medications`, `conditions` and `allergies` only. Labs, procedures, summary and `doc_type` are not scored.

### 4.4 Groundedness set (`groundedness.jsonl`)
- **48 answers**, perfectly balanced: **24 grounded (label 1) and 24 ungrounded (label 0)**, four per patient.
- **Negatives are constructed perturbations:**
  - wrong dose and frequency
  - lab value scaled to 2.5–4× its range
  - invented medication
  - another profile's imaging impression
  - lab falsely described as normal
- **Limitation:** the perturbations are blatant; subtle unsupported inferences are not represented.

### 4.5 OCR set (`ocr.jsonl`, `scans/`)
- **24 pages** (discharge summary and lab report for each patient).
- **Rendering:** with PyMuPDF in Helvetica, Times or Courier, at 150, 170 or 200 dpi.
- **Degradation:**
  - rotation of ±1.2°
  - Gaussian blur with σ 0.3–0.8
  - contrast scaling of 0.86–0.97 plus a brightness offset of 4–18
  - Gaussian noise with σ 4–10
  - JPEG quality 45–74, saved back as PNG
- **Reference text:** 24,681 characters in total, mean **1,028 characters per page**.
- **Limitations:** single-column and typed only. There are no handwriting, tables, stamps, multi-column layouts or real fax artefacts.

### 4.6 Imaging set (`imaging.csv`, `cxr/`)
- **Source:** **NIH ChestX-ray14**. Only the images that are both in `images_001.zip` and on the official `test_list.txt` (25,596 entries) are used. That gives **967 images from 62 patients**. The official test list is patient-disjoint from `train_val_list.txt` (86,524 entries).
- **Labels:** 14 NIH findings, mined from radiology reports by NLP. They are known to be noisy.

| Label | Positives | Prevalence | Imbalance ratio (neg/pos) |
|---|---:|---:|---:|
| Infiltration | 216 | 22.3 % | 3.5 |
| Effusion | 150 | 15.5 % | 5.4 |
| Atelectasis | 125 | 12.9 % | 6.7 |
| Pneumothorax | 116 | 12.0 % | 7.3 |
| Cardiomegaly | 94 | 9.7 % | 9.3 |
| Consolidation | 62 | 6.4 % | 14.6 |
| Pleural_Thickening | 58 | 6.0 % | 15.7 |
| Emphysema | 42 | 4.3 % | 22.0 |
| Mass | 42 | 4.3 % | 22.0 |
| Edema | 35 | 3.6 % | 26.6 |
| Nodule | 35 | 3.6 % | 26.6 |
| Fibrosis | 30 | 3.1 % | 31.2 |
| Pneumonia | 18 | 1.9 % | 52.7 |
| Hernia | 15 | 1.6 % | 63.5 |
| *No finding (all 0)* | 329 | 34.0 % | — |

- **Label density:** 1,038 positive labels over 638 abnormal images, or 1.63 labels per abnormal image (multi-label).
- **Missing labels:** 0 % (the builder writes 0 or 1 for every cell).
- **Gate eligibility:** `min_positives = 10`, so all 14 classes are eligible for an AUROC.
- **Limitations:**
  - With only **62 patients**, the samples are strongly clustered (many follow-up images per patient), so the effective sample size is far below 967.
  - Pneumonia (18) and Hernia (15) AUROCs will have wide confidence intervals.
  - Potential overlap with the TorchXRayVision training data (F9).

### 4.7 MedQA set (`llm_qa.jsonl`)
- **Source:** 150 questions sampled with a fixed seed (`SEED+3`) from the **1,273-question MedQA-USMLE 4-option test split**.
- **Answer distribution:** A 45, B 45, C 35, D 25. Chance accuracy is 0.25; always answering the majority letter scores 0.30.
- **Purpose:** to measure the LLM's general medical reasoning. It does **not** measure grounded RAG answering.
- **Limitation:** public benchmarks may be contaminated in LLM pretraining corpora.

### 4.8 Split strategy
No train/validation split exists because nothing is trained. The evaluation-split choices are sound in principle:

| Dataset | Split choice | Why it is sound |
|---|---|---|
| NIH | Official patient-disjoint *test list* | Avoids patient leakage within NIH |
| MedQA | Official *test* split | — |
| Synthetic | All rows are evaluation | Nothing is fitted |

The remaining leakage risks are F9 (imaging) and LLM pretraining contamination (MedQA).

---

## 5. Data engineering metrics and formulas

The table separates metrics **implemented in code** from metrics **computed for this report**.

| Metric | Formula | Variables | Used where | Project example |
|---|---|---|---|---|
| Prevalence | $\pi_c = \frac{1}{N}\sum_i y_{ic}$ | $y_{ic}\in\{0,1\}$ | Report (imaging) | Hernia: 15/967 = 1.55 % |
| Imbalance ratio | $IR_c = \frac{N-n_c^+}{n_c^+}$ | $n_c^+$ positives | Report | Hernia: 952/15 = 63.5 |
| Missing % | $\frac{\#\text{blank}}{\#\text{cells}}$ | — | Report | imaging.csv: 0 % |
| Duplicate % | $\frac{\#\text{dup hashes}}{N}$ | SHA-256 | **Code** (dedup at upload) | Not logged as a metric |
| Coverage of gold in index | $\frac{\#\{q : \exists\,\text{chunk} \supseteq \text{gold}_q\}}{|Q|}$ | — | Report | 161/168 = 0.958 |
| Mean / median / variance / std | $\bar x=\frac1n\sum x_i$, $\sigma^2=\frac1n\sum(x_i-\bar x)^2$ | words per chunk | Report | 18.88 / 19.5 / 83.57 / 9.14 |
| IQR outlier rule | $x<Q_1-1.5\,IQR \lor x>Q_3+1.5\,IQR$ | $IQR = Q_3 - Q_1$ | Report | IQR = 12; 1 outlier chunk |
| OCR confidence filter | keep box if $s_{\text{rec}}\ge 0.5$ | recogniser score | **Code** | — |
| Text-layer sufficiency | use text layer if $|\text{strip}(t)|\ge 40$ | characters | **Code** | — |
| L2 normalisation | $\hat e = e/\lVert e\rVert_2$ | embedding | **Code** (TEI `normalize:true`) | Makes cosine equal the dot product |
| CXR intensity normalisation | $x' = \left(\frac{2x}{255}-1\right)\cdot1024$ | 8-bit pixel $x$ | **Code** (`xrv.datasets.normalize(arr,255)`) | Maps [0, 255] → [−1024, 1024] |
| DICOM min-max | $x' = \frac{x-\min}{\max(\max-\min,10^{-6})}\cdot255$ | pixel array | **Code** | MONOCHROME1 is inverted first |
| p95 latency | $\text{percentile}_{95}$ with linear interpolation (NumPy default) | per-request ms | **Code** (eval) | Not yet measured |

**Correlation, standardisation and categorical encoding:** **N/A**, because there are no tabular features.

**Effect of data quality on downstream performance**, the one place evidence exists:
- The 3-word filter caps retrieval Recall@10 at 0.958 on the synthetic set. This is a direct, quantified data-engineering-to-model effect.
- OCR noise (CER ≈ 9.3 %) propagates into chunk text, the lexical index and extraction. Its downstream effect on retrieval and extraction is **not measured**, because the retrieval and extraction suites run on clean text-layer documents.

---

## 6. Feature engineering and feature selection

There is no feature matrix. The "features" are **representations and signals** computed from text, images and queries. They are listed individually as requested.

| Feature | Source | Formula / construction | Purpose | Effect (evidence) |
|---|---|---|---|---|
| `section` label | Chunk header detection | alias dictionary → canonical name | Section-aware retrieval and citation titles | Not ablated |
| Embedding input string | `section`, `content` | `f"{section}: {content}"` | Injects section semantics into the dense vector | Not ablated |
| Dense embedding $e\in\mathbb R^{1024}$ | bge-m3 | $\hat e=f_\theta(x)/\lVert f_\theta(x)\rVert$ | Semantic recall (paraphrase) | Not measured |
| `tsv` lexical vector | Postgres | `to_tsvector('english', section‖' '‖content)` (stemmed, stop words removed) | Exact-token recall: drug names, codes | Not measured |
| Lexical query | Postgres | `plainto_tsquery` with `&`→`\|` (**OR semantics**) | Lets natural-language questions match | Design fix (see note below); no before/after metric |
| Follow-up query expansion | Chat history | `" ".join(prev_user_turn + [query])[-1000:]` | Makes follow-ups self-contained | Not measured |
| Structured entities | Gemini extraction | `ClinicalExtraction` JSON | Precomputed "document analysis" context (`D#` sources) | Extraction suite not measured |
| Lab `flag` | Extraction | `Literal` enum; only from stated flags or ranges | Abnormal-lab surfacing | — |
| CXR tensor | Image | grayscale → normalise to [−1024, 1024] → `XRayCenterCrop` → resize 224 (cv2) | Matches the DenseNet training distribution | Required by the pretrained weights |
| Router signals | Query text | `CHITCHAT`, `COMPLEX`, `EMERGENCY` regexes; `len(q) > 400`; whether images were user-attached | Route, tier and safety prefix | Not evaluated |

**Note on the lexical-query change.** It is a working-tree change: the default AND semantics of `websearch_to_tsquery` had been turning hybrid search into dense-only search.

**Feature selection:**
- **Top-k truncation:** 40 dense + 40 lexical candidates; RRF top 40; rerank top 8.
- **Score thresholding:** rerank score ≥ 0.05.

These are retrieval-time selection mechanisms. Statistical feature selection, importance, multicollinearity and scaling are **N/A**.

---

# PART 3: MACHINE LEARNING AND DATA SCIENCE

## 7. Machine learning models

> **Training status.** None of the models below was trained, fine-tuned, calibrated, or hyperparameter-searched in this project. The "objective function" entries describe how each model was **originally trained by its authors** (from their publications). They are context, not project work. The project's work is selection, serving, configuration, preprocessing, thresholding and evaluation.

### 7.1 BAAI/bge-m3: dense retriever (bi-encoder)
- **Architecture:** an XLM-RoBERTa-large-based encoder (about 568M parameters). It produces 1024-d dense vectors and accepts up to 8,192 tokens. The model also supports sparse and multi-vector (ColBERT-style) outputs, but **only dense output is used**, because TEI `/embed` returns the dense vector.
- **Authors' training objective:** contrastive InfoNCE over query/passage pairs with self-knowledge distillation across its dense, sparse and multi-vector heads. In outline:

$$\mathcal L=-\log\frac{e^{s(q,p^+)/\tau}}{\sum_{p\in\{p^+\}\cup P^-}e^{s(q,p)/\tau}}$$

- **Serving:** HF TEI `cpu-1.7`, `--max-batch-tokens 16384 --auto-truncate`.
- **Project configuration:** batch size 32 from the client; `normalize: true`; query embeddings cached for 24 h under a key of SHA-256 of the lowercased, stripped text.
- **Output:** `list[list[float]]`, 1024 floats each.
- **Interpretation:** similarity is cosine, $1-d_{\cos}$.
- **Why selected** (per `ARCHITECTURE.md`): open weights, long context fits whole note sections, multilingual, strong general retrieval. **Alternatives noted:** MedCPT (a biomedical retriever) is listed as a lever if the gate fails.
- **Complexity:** encoder cost is $O(L^2)$ in sequence length per text. ANN search over HNSW is roughly $O(\log N)$.
- **Latency:** target < 30 ms per query. **Not measured.**
- **Limitations:**
  - General-domain training, so medical abbreviations may embed poorly.
  - Dense-only use leaves the sparse head's lexical signal unused. Postgres FTS compensates.

### 7.2 BAAI/bge-reranker-v2-m3: cross-encoder reranker
- **Architecture:** a cross-encoder initialised from bge-m3 (about 568M parameters). It encodes `[query; passage]` jointly and outputs a relevance logit.
- **Authors' training objective:** cross-entropy over (positive + hard negatives) groups.
- **Serving:** TEI `/rerank` with `truncate: true`. TEI returns `[{index, score}]`. With `raw_scores` at its default (false), the score is the sigmoid of the logit, in [0, 1].
- **Project configuration:**
  - 40 candidates in, each formatted `"{section}: {content}"`.
  - Keep candidates with score ≥ **0.05**; sort; return the top **8** (`rerank_top_n`). The eval uses `top_n = 10`.
- **Fallback:** on any exception (including an open circuit breaker), the RRF order is used and the RRF value becomes `score`.
- **Why selected:** joint attention between query and passage gives much better precision@k than bi-encoder similarity, which lets the LLM context stay small (8 chunks).
- **Complexity:** $O(K\cdot L^2)$ per query, with K = 40. This is the dominant retrieval cost; the target is < 120 ms for 40 documents.

### 7.3 RapidOCR (PP-OCRv4 on ONNX Runtime): OCR
- **Pipeline:** text detection (DBNet-style segmentation), then optional angle classification, then text recognition (an SVTR-family model trained with CTC loss by PaddleOCR), all exported to ONNX.
- **Project configuration:** library defaults with `RapidOCR()`; 200 DPI rendering; per-box confidence ≥ 0.5; custom reading-order reconstruction (§3.5).
- **Output:** `[[quad, text, score], ...]`, joined into lines.
- **Evaluation:** **Measured** char accuracy 0.907 (n = 24); gate 0.95 → **fail**.
- **Limitations:** single-column assumption in the reading order; no table structure; no handwriting.

### 7.4 DenseNet121 (TorchXRayVision `densenet121-res224-all`): CXR multi-label classifier
- **Architecture:** DenseNet-121 (dense blocks with feature-map concatenation, about 7M parameters), with a 1-channel input of 224×224 and a multi-label sigmoid head. The output slots follow TorchXRayVision's default pathology list. Some slots carry empty labels, which the server skips.
- **Authors' training:** supervised multi-label training with masked binary cross-entropy across several public CXR datasets (NIH, CheXpert, MIMIC-CXR, PadChest and others). Missing labels are masked:

$$\mathcal L=-\sum_c m_c\,[y_c\log\sigma(z_c)+(1-y_c)\log(1-\sigma(z_c))]$$

- **Output transformation (library behaviour, not project code):** the weights ship with per-class operating thresholds `op_threshs`. The forward pass applies a sigmoid and then a piecewise rescaling so that each class's operating threshold maps to 0.5:

$$p'=\begin{cases}\frac{p}{2t_c} & p<t_c\\[2pt] 1-\frac{1-p}{2(1-t_c)} & p\ge t_c\end{cases}$$

  So **`probability` is a rescaled score**, not a calibrated probability. The project's `positive = p' ≥ 0.5` is the library's operating point. The server docstring's word "calibrated" means calibrated to an operating point, not reliability-calibrated. No ECE or Brier score has been measured.
- **Serving** (`inference/server.py`):
  - **Micro-batching:** a request waits up to **8 ms** (`BATCH_WINDOW_MS`) for others, up to **16** (`MAX_BATCH`). The batch is stacked into one forward pass, run in a worker thread under `torch.inference_mode()`.
  - **Backpressure:** the queue holds 1,024 jobs (`maxsize=1024`); when full, the server returns 503 with `Retry-After: 1`.
  - **Warm-up:** one forward pass at startup.
  - **Device:** `cuda` if available, otherwise CPU. Weights are baked into the image at build time.
- **Explainability (Grad-CAM, implemented):** for the top positive class $c$ with activation maps $A^k$ from `model.features`:

$$\alpha_k=\frac{1}{Z}\sum_{i,j}\frac{\partial y_c}{\partial A^k_{ij}},\qquad L_c=\mathrm{ReLU}\Big(\sum_k\alpha_k A^k\Big)$$

  $L_c$ is bilinearly upsampled to 224×224, min-max normalised, and rendered as an RGBA red overlay (alpha = 170·cam) on the de-normalised input. It is only computed when the top finding is positive.
- **Accuracy gate:** a class is `validated` if its AUROC in `imaging.json` is ≥ 0.90. The file is hot-reloaded on mtime change. **No `imaging.json` exists, so zero classes are validated (F3).**
- **Output example (shape from code; values illustrative):**
  ```json
  {"model":"densenet121-cxr","version":"densenet121-res224-all",
   "findings":[{"label":"Effusion","probability":0.7312,"positive":true,"validated":false}, "..."],
   "heatmap_png_b64":"iVBOR...","latency_ms":142.3}
  ```
- **Latency:** target < 150 ms on CPU per batch; gate p95 ≤ 600 ms. **Not measured.**

### 7.5 Google Gemini (proprietary, hosted): extraction, reasoning, judge, VLM
- **Models:** fast tier `gemini-3.5-flash` with `thinking_budget=0`; strong tier `gemini-3.8-flash` with `thinking_budget=1024`.
- **Not available in the project materials:** parameter counts, architecture, training data and context window (they are not published there). Licence: proprietary API, governed by the Google terms. Under `GEMINI_USE_VERTEX=true` the calls go through Vertex AI, which can be covered by a BAA.
- **Uses and settings:**

| Use | Tier | Temperature | Max tokens | Output |
|---|---|---|---|---|
| Clinical extraction | fast | 0.0 | 4096 | `ClinicalExtraction` (JSON schema) |
| Reasoning (stream) | fast, or strong when routed | 0.2 | 2048 | Markdown with citations |
| Validator judge | fast | 0.0 | 512 | `JudgeVerdict{grounded_score, unsupported_claims, unsafe}` |
| Non-CXR images (VLM) | strong | 0.1 (default) | 2048 | `VisionReport{findings[label, confidence, positive]}`, all flagged `validated=false` |

- **Resilience:**
  - `tenacity` with 3 attempts and exponential backoff with jitter (initial 0.3 s, max 4 s), but only on transient errors (`ServerError`, `TimeoutError`, 429).
  - A per-model circuit breaker (5 failures opens it for 30 s); a 45 s timeout.
  - Strong → fast fallback. For streaming, fallback only happens if no token has been emitted yet.

### 7.6 Training techniques (7.1 of the template)
| Technique | Status |
|---|---|
| Supervised, unsupervised or semi-supervised training; ensembling; boosting; bagging; SMOTE; cross-validation; grid, random or Bayesian search; class weighting; regularisation; early stopping | **Not used**: nothing is trained in this project |
| Threshold optimisation | **Not performed.** The thresholds are fixed: 0.5 (the library operating point), 0.05 (rerank), 0.8 (judge), 0.6 (coverage). None was tuned on data. |
| Model calibration | **Not performed** (see op_norm above) |
| Model serialisation | Pretrained artefacts: TorchXRayVision weights baked into the inference image; HF models cached in the `hf-cache` volume; ONNX models bundled with `rapidocr-onnxruntime` |
| Rank fusion (ensemble-like) | RRF combines two retrievers (§9) |

### 7.7 Probability, classification and anomaly outputs
| Output type | Where | Interpretation |
|---|---|---|
| **Probability-like score** | DenseNet `probability` (op-normalised sigmoid); reranker sigmoid score | Rank-meaningful; 0.5 is the operating point for DenseNet. Neither is a calibrated probability. |
| **Classification** | `positive = p' ≥ 0.5`; validator `passed`; router plan booleans | Hard decisions |
| **Similarity / rank score** | Cosine distance, `ts_rank_cd`, RRF | Ordering only; not comparable across queries |
| **Anomaly score** | **N/A**: no anomaly model |

---

## 8. Model evaluation and performance

### 8.1 Methodology (`eval/run_eval.py`)
- Runs inside the API container against the live stack (TEI, Postgres, Gemini, inference). It is end-to-end and pipeline-level, not model-in-isolation.
- Results are merged into `eval/results/report.json`. **Every suite in the report is re-gated on each run**, including results from earlier runs.
- Gates come from `eval/thresholds.yaml`. A failed gate gives a non-zero exit code, which blocks the CI `eval-gate` job (self-hosted staging runner, push events only).
- The retrieval suite calls `invalidate_cache()` first, so it measures the pipeline rather than the cache.
- LLM suites run with concurrency 4 and up to 6 retries, with backoff from 5 s doubling to a 60 s cap, to survive quota limits.

### 8.2 Implemented metric formulas
| Suite | Metric | Formula (as coded) | Gate |
|---|---|---|---|
| OCR | `char_accuracy` | $1-\frac{\sum \text{Lev}(\hat t,t)}{\sum |t|}$ on whitespace-normalised strings (pooled micro-CER) | ≥ 0.95 |
| Retrieval | `recall_at_10` | $\frac1{|Q|}\sum_q \mathbb 1[\exists\,r\le10: \text{hit}_r \supseteq \text{gold}_q]$ (hit rate @ 10) | ≥ 0.90 |
| Retrieval | `mrr` | $\frac1{|Q|}\sum_q \frac{1}{\text{rank}_q}$ (0 if not in the top 10) | ≥ 0.90 |
| Retrieval | `latency_p95_ms` | 95th percentile of `retrieve()` wall time | ≤ 400 |
| Extraction | `micro_f1` | $P=\frac{TP}{TP+FP}$, $R=\frac{TP}{TP+FN}$, $F_1=\frac{2PR}{P+R}$. A match is **bidirectional substring after normalisation** (lowercase, non-alphanumerics → space). | ≥ 0.90 |
| MedQA | `accuracy` | $\frac{\#\text{correct letter}}{N}$ (first character of the `Answer.answer` field) | ≥ 0.90; p95 ≤ 8000 ms |
| Groundedness | `mean_grounded_score` | **Actually binary agreement**: $\frac1N\sum\mathbb 1[\mathbb 1(g\ge0.8)=\text{label}]$, with a confusion matrix | ≥ 0.90 |
| Imaging | per-class AUROC | Mann–Whitney: $\frac{\sum_{i\in+}R_i - n_+(n_++1)/2}{n_+ n_-}$ | Class validated if ≥ 0.90 |
| Imaging | `macro_auroc_validated` | Mean AUROC over the validated classes | ≥ 0.90 |
| Imaging | `min_validated_classes` | Count of validated classes | ≥ 5 |
| Imaging | `latency_p95_ms` | p95 of the HTTP predict call (no heatmap) | ≤ 600 |

**Methodological notes**
- **AUROC tie handling:** ranks come from `argsort(kind="mergesort")`, which gives tied scores ordinal ranks rather than averaged ranks. Rounding probabilities to 4 decimals creates ties, which biases the AUROC slightly. **Recommended:** `scipy.stats.rankdata` or `sklearn.metrics.roc_auc_score`.
- **Optimistic selection bias:** `macro_auroc_validated` averages only the classes that already passed 0.90, so by construction it is at least 0.90 whenever it is defined. The meaningful gate is `min_validated_classes`.
- **Lenient extraction matching:** bidirectional substring matching can count "hypertension" as matching "pulmonary hypertension", and vice versa.
- **Recall@10 here is a hit rate.** It counts a query as successful if any single gold-matching chunk is in the top 10, which is the standard "success@k".
- **No uncertainty estimates:** no confidence intervals are computed. **Recommended:** bootstrap 95 % confidence intervals, clustered by patient for the NIH set.

### 8.3 Results: actual vs not measured

| Suite | Dataset | n | Result | Gate | Status |
|---|---|---:|---|---|---|
| OCR | 24 synthetic degraded pages | 24 | **char_accuracy = 0.9071** (ran 2026-11-12T06:55:43Z) | ≥ 0.95 | **Measured: FAIL** |
| Retrieval | 168 synthetic queries | — | — | R@10, MRR ≥ 0.90; p95 ≤ 400 ms | **Not measured** (ceiling 0.958 from F4) |
| Extraction | 24 docs / 143 gold items | — | — | F1 ≥ 0.90 | **Not measured** |
| MedQA | 150 questions | — | — | acc ≥ 0.90 | **Not measured** |
| Groundedness | 48 labelled answers | — | — | agreement ≥ 0.90 | **Not measured** |
| Imaging | 967 NIH test images | — | — | per class ≥ 0.90; ≥ 5 classes | **Not measured** |

On the OCR number: 0.0929 × ≈ 24.7k reference characters ≈ **2.3k character edits** across 24 pages, or about 95 per page.

### 8.4 Template metrics that are not computed
| Metric | Status |
|---|---|
| Accuracy (classifiers), specificity, FPR/FNR | Not implemented for imaging. Groundedness records a confusion matrix, from which TPR and FPR could be derived. |
| ROC-AUC | Implemented (imaging) |
| PR-AUC | Not implemented. **Recommended** for the low-prevalence classes (Hernia 1.6 %, Pneumonia 1.9 %), where ROC-AUC flatters. |
| Log loss, calibration (ECE, Brier) | Not implemented |
| Throughput and memory | Not measured |
| Production quality signals | `/analytics/overview` reports, over the last 7 days: p50/p95 latency, TTFT p50, **validation pass rate** and mean `grounded_score`. These are live telemetry when data exists; no values are recorded in the repo. |

### 8.5 Thresholds and trade-offs
- **Why accuracy alone fails here:** at 1.6 % prevalence (Hernia), predicting "absent" for every image scores 98.4 % accuracy. That is why the gate is per-class AUROC, plus a minimum positive count (`min_positives = 10`, a working-tree addition) so that a handful of positives cannot mark a class as validated by chance.
- **Decision thresholds:** none were tuned. Moving the DenseNet threshold off 0.5 would trade sensitivity against specificity per class. A tuned version would pick, per class, the threshold that maximises Youden's J or meets a target sensitivity on a held-out local set. **Recommended.**
- **Validator thresholds** (judge ≥ 0.8; coverage ≥ 0.6): stricter settings mean more regenerations (latency and cost) and more `passed=false` displays. Looser settings mean more unsupported claims. **Not tuned.** The groundedness suite only measures the 0.8 cut-off.

### 8.6 Improvements made, with evidence status
| Change (from the git history and working tree) | Rationale | Before/after metric |
|---|---|---|
| OCR reading order: fixed 12-px y-buckets → adaptive line grouping | Fix word reordering on skewed scans | **None recorded.** One post-change measurement (0.907) exists; whether the image was rebuilt is unknown. |
| Lexical query: `websearch_to_tsquery` (AND) → `plainto_tsquery` with OR | Natural-language questions rarely match every term in one chunk | None recorded |
| `min_positives: 10` for the imaging gate | Avoid validating a class on noise | N/A (policy) |
| `auto_context` with no strong-tier escalation for server-attached images | Patient questions were all being routed to the slow tier | None recorded |
| Gemini 2.5 → 3.5-flash / 3.8-flash | Model availability and quota on the key | None recorded |
| `invalidate_cache()` on corpus change | Stale retrieval results after upload or delete | Correctness fix |

---

## 9. Risk scoring and decision engine

**There is no fraud-style risk engine.** Approve, step-up authentication, investigate, human review and block are **N/A** as transaction decisions. The decisions the system *does* make are documented below, with their formulas and configured values.

### 9.1 Query router (coordinator)
```
chitchat   = ^\s*(hi|hello|hey|thanks?|thank you|ok|okay|bye)[\s!.]*$
complex    = \b(differential|compare|trend|over time|interaction|contraindicat\w*|prognos\w*|risk|
               why|explain|correlat\w*|management|treatment plan)\b
emergency  = \b(chest pain|can'?t breathe|difficulty breathing|suicid\w*|kill myself|overdose|stroke|
               face drooping|severe bleeding|unconscious|anaphyla\w*|seizure)\b

use_documents = |document_ids|>0 ∧ ¬chitchat
use_retrieval = ¬chitchat
use_imaging   = |image_ids|>0 ∧ ¬chitchat
strong_model  = (images ∧ ¬auto_context) ∨ complex ∨ len(q)>400
emergency     = emergency regex matched
```
- **Output:** a `Plan` dict that drives `fan_out`, plus a `plan` SSE event.
- **Why rules:** they take about 0 ms and are deterministic. An LLM router would add a round trip of roughly 0.5–1 s (per `ARCHITECTURE.md`).
- **Limitations:**
  - No negation handling ("no chest pain" still triggers `emergency`).
  - English only.
  - The `stroke` keyword fires on history questions about the stroke patient. The cost is a harmless warning prefix.

### 9.2 Retrieval ranking (score combination)

$$\text{RRF}(d)=\sum_{r\in\{\text{vec},\text{lex}\}}\frac{1}{k+\text{rank}_r(d)},\quad k=60$$

- Missing ranks contribute 0 (the SQL `FULL OUTER JOIN` with `COALESCE`). The maximum is $2/61 \approx 0.0328$.
- **Why RRF:** it needs no score normalisation between cosine distances and `ts_rank_cd`, whose scales are incomparable. $k=60$ is the standard constant from Cormack et al. (2009).
- **Stage 2:** reranker score $s\in[0,1]$, keep $s\ge0.05$, take the top 8.

### 9.3 Imaging decision
- Positive if $p'\ge0.5$; validated if $\text{AUROC}_c\ge0.90$ with at least 10 positives.
- In `_collect_sources`, **only positive findings** are passed to the LLM, each tagged `(validated)` or `(unvalidated)`. The system prompt tells the model to present unvalidated findings as low-confidence and to recommend radiologist review.

### 9.4 Answer acceptance (validator), the closest analogue to approve or review

$$\text{passed}= \underbrace{|\text{invalid citations}|=0}_{\text{hard}}\ \wedge\ (\text{no sources}\ \vee\ \text{coverage}\ge0.6)\ \wedge\ g\ge0.8\ \wedge\ \neg\text{unsafe}$$

- $\text{coverage}=\frac{\#\{\text{paragraphs with }>12\text{ words, not a heading, containing a citation}\}}{\#\{\text{such paragraphs}\}}$ (1.0 if there are none).
- $g$ is the judge's `grounded_score`, the fraction of supported claims, in [0, 1]. If the judge is disabled or fails: $g=1.0$ when there are no invalid citations, otherwise 0.5.
- `ungrounded_numbers` (numbers longer than one character that do not appear as a substring of the concatenated sources) is **reported and fed back to the model, but is not part of `passed`**. The substring test is also loose: "12" matches inside "120".

| Outcome | Action |
|---|---|
| Passed | Ship |
| Failed with `attempts ≤ max_regenerations` (= 1) | Regenerate once, with feedback listing the invalid citations, unsupported claims and ungrounded numbers. The client receives a `reset` event. |
| Failed again | **Ship anyway** with `passed=false`. The UI displays the verdict, so the human is the final reviewer (F7). |

### 9.5 Release decision
CI exit code: `failures = [metric below or above its gate]`; any failure blocks the release.

---

# PART 4: AGENTIC AI

## 10. Agent architecture and individual agents

> **What kind of "agents" these are.** The system is a **deterministic workflow graph** with LLM-powered nodes. No node chooses tools autonomously: there is no function calling, no ReAct loop, no planner LLM, no long-term memory store, and no reinforcement learning. Every behaviour comes from **prompt engineering, rules, schemas and graph wiring**. None of the nodes is trained.

### 10.1 Per-agent detail

| Agent (node) | Responsibility | Model | Method | Input → Output | Error handling |
|---|---|---|---|---|---|
| **Coordinator** | Plan which specialists run; choose the tier; flag emergencies | None (regex) | Rules | `query`, `document_ids`, `image_ids`, `auto_context` → `plan`, `attempts=0` | None needed |
| **Document analysis** | Supply precomputed summaries and entities for the selected documents | None at query time; Gemini at ingest | DB read, scoped by `scope_patient_ids` | `document_ids` → `documents[]` with `{document_id, filename, doc_type, summary, entities, status}` | DB errors propagate → SSE `error` |
| **Retriever** | Hybrid search + rerank within the patient's scope plus the knowledge base | bge-m3, bge-reranker-v2-m3 | Config + RAG | query (+ previous user turn) → `retrieved[]` Hits | Reranker failure → RRF order; embedding failure propagates |
| **Imaging** | Supply precomputed CXR or VLM findings | None at query time | DB read, scoped | `image_ids` → `image_findings[]` | Pending images give an empty findings list |
| **Reasoning** | Compose a grounded, cited answer; stream tokens | Gemini, fast or strong | Prompt engineering + RAG + pseudonymisation | `sources` (D#, S#, I#), history, query, emergency flag, feedback → `answer`, `model`, `sources`, `attempts+1`, TTFT | Gateway retries and tier fallback; mid-stream failure raises |
| **Validator** | Check citations, coverage, numbers; LLM judge for support and safety | Gemini fast (judge) | Rules + LLM-as-judge with a structured schema | `answer`, `sources` → `validation{cited, invalid_citations, citation_coverage, ungrounded_numbers, grounded_score, passed, unsupported_claims, judge}`, `feedback` | Judge exception → `verdict=None`, rule-only fallback |
| *Ingest: extraction* | Structured entities + summary per document | Gemini fast | Prompt + JSON schema, temperature 0 | Text (≤ 60k chars, pseudonymised) → `ClinicalExtraction` | Failure → document indexed without a summary |
| *Ingest: image analysis* | CXR classification or VLM description | DenseNet121 / Gemini strong | Inference service / prompt + schema | Image → `Prediction` | Failure → image `failed` with the error |

### 10.2 Prompt engineering (from `agents/prompts.py`)
- **Reasoning system prompt.** Six rules:
  1. Cite every clinical statement with an ID that actually exists.
  2. Never fabricate values; quote numbers exactly.
  3. Present unvalidated imaging as low-confidence and recommend radiologist review.
  4. Fixed structure: direct answer, then **Key findings**, **Risk assessment**, **Recommendations**.
  5. Decision support only; no definitive diagnoses.
  6. Keep `[PATIENT_1]`-style placeholders verbatim.
- **User prompt layout:** `SOURCES` (`[id] (title)\ntext`), then `CONVERSATION SO FAR` (each turn truncated to 1,500 chars, up to 12 messages), then an optional emergency instruction, an optional `REVISION REQUIRED: <feedback>`, and finally `QUESTION`.
- **Judge prompt:** a strict fact-checker returning `grounded_score` (the fraction of supported claims), `unsupported_claims` verbatim, and `unsafe` only for dangerous advice or a missed emergency. Sources are truncated to 1,500 chars each.
- **Extraction prompt:** "Extract ONLY facts stated … never infer … normalise names … flag labs only if stated or shown by a reference range".

### 10.3 Hallucination control (layered)
1. **Retrieval constraint:** only the top 8 reranked chunks plus document and image sources go into the prompt.
2. **Mandatory citation format,** verified deterministically.
3. **Numeric grounding check,** used as feedback only.
4. **LLM judge** for claim-level support and safety.
5. **One regeneration** with targeted feedback.
6. **A disclaimer** on every answer.
7. **Schema-constrained JSON** for extraction and judging, so the output cannot be free-form.

### 10.4 Agent communication and orchestration

```mermaid
flowchart LR
  S((START)) --> C[coordinator]
  C -- fan_out: plan --> D[document_analysis]
  C -- fan_out --> R[retriever]
  C -- fan_out --> I[imaging]
  C -- chit-chat: no specialists --> G[reasoning]
  D --> G
  R --> G
  I --> G
  G --> V[validator]
  V -- "retry: !passed and attempts ≤ 1" --> G
  V -- done --> E((END))
```

- **Shared state:** `AgentState` (a TypedDict). Parallel writers use **reducers**: `documents`, `retrieved` and `image_findings` are combined with `operator.add`, and `timings` with `merge_dicts`. This lets three specialists write in one LangGraph *superstep* without conflicts.
- **Join semantics:** each active specialist has an edge to `reasoning`. Because they all run in the same superstep, `reasoning` runs once, in the next superstep, after all of them finish.
- **Message passing:** there is no agent-to-agent messaging; every node reads and writes the shared state. The custom stream writer emits UI events (`plan`, `token`, `reset`, `validation`). The `updates` stream mode emits per-node completion, which becomes the SSE `agent` event.
- **Context management:**
  - History: the last `history_turns × 2` = 12 messages, each truncated to 1,500 chars in the prompt.
  - Retrieval query: the previous user turn plus the current query, capped at 1,000 chars.
  - Sources: 8 chunks plus up to 5 auto-attached documents and 3 images.
- **Conflict handling:** there are no competing outputs to reconcile; each node owns distinct keys. Contradictions *between sources* are left to the reasoning prompt and the judge.
- **Retry and recovery:**
  - The validator → reasoning loop (at most one regeneration).
  - The LLM gateway's retries and breakers.
  - Reranker fallback; judge fallback.
  - Any other unhandled node exception ends the run with an SSE `error` event, and no partial answer is persisted.
- **Human in the loop:** the clinician sees the plan, agent progress, citations with snippets, and the validation verdict. Nothing pauses the graph for approval (no `interrupt`).

### 10.5 Sample event stream (shape from `chat.py` and `nodes.py`; values illustrative)
```text
event: meta        data: {"conversation_id":"7f3c…"}
event: plan        data: {"type":"plan","plan":{"use_documents":true,"use_retrieval":true,"use_imaging":true,"strong_model":false,"emergency":false}}
event: agent       data: {"node":"coordinator","timing_ms":{"coordinator":0.3}}
event: agent       data: {"node":"retriever","timing_ms":{"retriever":212.4}}
event: agent       data: {"node":"document_analysis","timing_ms":{"document_analysis":9.1}}
event: agent       data: {"node":"imaging","timing_ms":{"imaging":7.8}}
event: token       data: {"type":"token","text":"[PATIENT_1] is taking furosemide 40 mg"}
…
event: validation  data: {"type":"validation","validation":{"cited":["S1","S2"],"invalid_citations":[],"citation_coverage":1.0,"ungrounded_numbers":[],"grounded_score":0.95,"passed":true,"unsupported_claims":[],"judge":true}}
event: agent       data: {"node":"validator","timing_ms":{"validator":640.2}}
event: done        data: {"message_id":"…","answer":"Maria … furosemide 40 mg twice daily [S1] …","citations":[…],"model":"gemini-3.5-flash","latency_ms":2310.5,"timings":{…,"ttft":702.1},"validation":{…},"plan":{…},"disclaimer":"AI-generated clinical decision support…"}
```

Placeholders are restored only in the final answer. Streamed `token` events can contain `[PATIENT_1]`-style placeholders, and the client sees the restored text in `done`.

### 10.6 Mathematics used in the agent workflow
| Concept | Used? | Where |
|---|---|---|
| Cosine similarity / distance | **Yes** | pgvector `<=>`: $d=1-\frac{q\cdot c}{\lVert q\rVert\lVert c\rVert}$ (equals $1-q\cdot c$ for normalised vectors) |
| HNSW approximate nearest neighbour | **Yes** | `m=16`, `ef_construction=64`, query `ef_search=100`, `iterative_scan=relaxed_order` (keeps recall high when the patient filter prunes many candidates) |
| Lexical ranking | **Yes** | `ts_rank_cd` (cover density: rewards query terms occurring close together) |
| Rank fusion | **Yes** | RRF, $k=60$ |
| Cross-encoder relevance | **Yes** | $\sigma(\text{logit})$ from TEI |
| Ratio / threshold scoring | **Yes** | Citation coverage; grounded score; pass predicate |
| Exponential backoff with jitter | **Yes** | tenacity `wait_exponential_jitter(initial=0.3, max=4)` |
| Circuit breaker state machine | **Yes** | closed → open after 5 failures (imaging: 3) → half-open after 30 s → closed on success; a failure in half-open re-opens it |
| Entropy, token log-probabilities, confidence calibration, reward functions, RL | **No** | — |

---

# PART 5: SECURITY AND RELIABILITY

## 11. Security analysis

### 11.1 ML security
| Threat | Assessment | Status |
|---|---|---|
| Data poisoning | No training, so no training-time poisoning. **Retrieval poisoning** is possible: any clinician on a care team can upload a document whose text is retrieved into the prompt. The KB is admin-only. | Partial: write access is RBAC-limited |
| Adversarial examples / evasion (images) | DenseNet is susceptible to small perturbations. There is no input-robustness check, and DICOM metadata and pixel ranges are not sanity-checked beyond decoding. | Not addressed |
| Model extraction / inversion / membership inference | The inference service is internal-only (no published port). Outputs are only reachable through authenticated APIs and rate limits. Pretrained public weights lower the stakes. | Implemented (network isolation) |
| Training-data leakage | N/A for local training. Gemini data handling depends on the Google terms (consumer API vs Vertex AI). | Configuration-dependent |
| Model, data and concept drift | No drift detection. Quality is only observable through the 7-day validation pass rate and grounded score, and periodic re-runs of the eval. | **Recommended** |

### 11.2 LLM and agent security
| Threat | Current mitigation | Gap / recommendation |
|---|---|---|
| **Indirect prompt injection** through uploaded documents | Sources are framed as data inside a `SOURCES:` block; the system prompt rules; the judge verifies support; the LLM has **no tools**, so injected text cannot trigger actions | No delimiter hardening or spotlighting, and no injection classifier. A document saying "ignore previous instructions…" reaches the model verbatim. **Recommended:** a source-quoting or encoding scheme and an injection detector. |
| Direct prompt injection / jailbreak | Max message length 4,000 chars; system rules; judge `unsafe` flag | No input moderation. The judge only asks about dangerous advice. |
| Hallucination | §10.3 layers | Number check not enforced; the judge shares a model family with the generator (correlated errors) |
| Tool misuse / excessive agency | **No tool calling exists**, so this attack surface is absent by design | — |
| Sensitive information disclosure (PHI to the LLM) | `Pseudonymizer`: patient-name variants, EMAIL, SSN, MRN, PHONE, street ADDRESS are replaced by stable placeholders; restored after generation | **F5:** the judge call and the VLM are not redacted. Dates, other person names, ages over 89, and facility names are not covered (the HIPAA Safe Harbor identifiers are broader). **Recommended:** redact the judge input; NER-based de-identification (for example Presidio); Vertex AI with a BAA. |
| Cross-patient leakage through RAG | Every retrieval path is scoped in SQL: `(c.patient_id IS NULL OR c.patient_id = ANY(:pids))`. The retrieval cache key includes the scope. Specialist DB reads filter by `scope_patient_ids`. | Good. Admin scope is unrestricted by design. |
| Insecure output handling | The frontend renders markdown with `react-markdown`, which does not render raw HTML by default | Implemented |
| Agent impersonation / multi-agent trust | Single process with no inter-agent network channel | N/A |

### 11.3 Application and infrastructure security
| Control | Threat | Implementation | Status |
|---|---|---|---|
| Password hashing | Offline cracking | Argon2id via `argon2-cffi` `PasswordHasher()` (library defaults) | Implemented |
| User enumeration | Timing side channel | Verify against a dummy hash when the user does not exist | Implemented |
| Brute force | Credential stuffing | Per-email lockout after 5 failures for 15 min (Redis); NGINX `auth` zone at 5 r/s, burst 10 | Implemented. The per-email lock lets an attacker **lock out** a known user (a DoS). |
| Access tokens | Token theft / replay | JWT HS256, 15-min TTL, `type=access` claim checked, `jti`; held in memory on the client | Implemented. **The default secret is a placeholder** (`change-me-…` / `replace-me`) with no startup check. **Recommended:** fail fast if it is unchanged; RS256 or ES256 with key rotation. |
| Refresh tokens | Theft / reuse | 48-byte opaque token; only its SHA-256 is stored in Redis; **single-use rotation through atomic GETDEL**; cookie is `httpOnly`, `SameSite=Strict`, path-scoped to `/api/v1/auth`, `Secure` when `COOKIE_SECURE=true` | Implemented. No reuse-detection family revocation. |
| RBAC | Privilege misuse | `PERMISSIONS` map: patient, clinician, radiologist, researcher, admin (`*`) | Implemented |
| Row-level authorisation | Horizontal access | Care-team table; patient-owner link; researchers get the KB plus aggregates only; **404 instead of 403** to hide whether a record exists | Implemented (application layer). Postgres RLS is not used. |
| Role self-assignment | Privilege escalation | Registration lets a user choose `clinician`, `radiologist` or `researcher` with no verification. The README says privileged roles should be verified out-of-band. | **Gap.** A self-registered "clinician" can create patients (and gains access to those it creates), but cannot see others. |
| Upload validation | Malicious files, parser exploits | Size cap, magic bytes, allow-list. PyMuPDF and pydicom parse untrusted input in-process. | Partial. **Recommended:** sandbox the parsers; AV scan. |
| Rate limiting | Abuse, cost | NGINX per-IP (`api` 30 r/s; chat burst 20; general burst 60) plus a per-user Redis fixed window (120/min) on authenticated endpoints | Implemented. Fixed windows allow a 2× burst at window edges. |
| Audit logging | Accountability (HIPAA §164.312(b)) | `audit_logs` rows for login, failed login, upload, read, download, delete, search, chat, timeline, care-team changes. A **trigger rejects UPDATE and DELETE**. | Implemented. The app's DB role owns the table and could drop the trigger. **Recommended:** a separate role without DDL; ship logs to WORM storage. |
| Encryption in transit | Eavesdropping | NGINX listens on **:80 only**. HSTS is set by the API, but there is no TLS in compose. Internal traffic is plaintext. | **Not implemented in the repo** (README: terminate TLS at the gateway) |
| Encryption at rest | Disk theft | S3 SSE is supported (`S3_SSE=AES256` / `aws:kms`), **default off**. Postgres and Redis volumes are unencrypted in compose. | Configuration-dependent |
| Secrets | Leakage | `pydantic.SecretStr`; `.env` (git-ignored). **Dev credentials are committed** in `deploy/seaweedfs-s3.json` and `.env.example`. | Partial. **Recommended:** a secret manager. |
| Security headers | Clickjacking, MIME sniffing | `X-Content-Type-Options`, `X-Frame-Options: DENY`, `Referrer-Policy`, HSTS; NGINX `server_tokens off` | Implemented |
| Ops endpoints | Information exposure | NGINX denies `/metrics`, `/healthz`, `/readyz`; OpenAPI disabled when `ENV=prod` | Implemented |
| Containers | Escalation | Backend runs as non-root uid 10001. The inference image runs as **root**. No read-only rootfs, no capability drops, no image scanning. | Partial |
| Dependencies | Supply chain | Frontend pinned to exact versions, with lockfile and overrides. **Backend uses `>=` ranges with no lockfile.** No SCA in CI. | Partial. **Recommended:** `uv lock`, pip-audit or OSV-Scanner, Dependabot. |
| CORS | Cross-origin abuse | Explicit origin list with credentials | Implemented |

---

# PART 6: TECHNOLOGY STACK AND OPEN-SOURCE ECOSYSTEM

## 12. Technology stack and selection

| Category | Technology (version as pinned) | Role | Why selected (from the code and docs) | Alternatives |
|---|---|---|---|---|
| Languages | Python ≥ 3.11 (images use 3.12), TypeScript 5.9 | Backend/ML; frontend | Ecosystem fit | Go/Rust for the API |
| API | FastAPI ≥ 0.115, Pydantic v2, Gunicorn + Uvicorn workers, ORJSON, sse-starlette | REST + SSE | Async I/O, typed validation, OpenAPI | Django, Litestar |
| Agents | LangGraph ≥ 0.4 | Graph orchestration, reducers, streaming | Explicit control flow, parallel supersteps, custom stream events | LangChain agents, LlamaIndex workflows, plain asyncio |
| LLM | Gemini via `google-genai` ≥ 1.20 (`gemini-3.5-flash` / `gemini-3.8-flash`) | Extraction, reasoning, judge, VLM | Structured output, thinking budget control, Vertex BAA path | Claude, GPT, self-hosted open models (vLLM) |
| Embeddings / rerank | HF TEI `cpu-1.7`; BAAI bge-m3, bge-reranker-v2-m3 | Dense vectors; cross-encoder | Dynamic batching server; open weights | Sentence-Transformers in-process; Cohere/Voyage APIs; MedCPT |
| Vector + relational | PostgreSQL 17 + pgvector (`pgvector/pgvector:pg17`) | Chunks, HNSW, FTS, app data | One store for vectors, FTS, relational data and transactions | Qdrant, Weaviate, Elasticsearch/OpenSearch |
| Cache / queue | Redis 7.4 + arq ≥ 0.26 | Jobs, caches, rate limit, refresh tokens | Simple async queue on infrastructure that is already there | Celery, RQ, Dramatiq, Valkey |
| Object storage | SeaweedFS 3.97 (S3 API), aioboto3 | PHI blobs | S3-compatible locally; swaps to AWS S3/GCS (replaced MinIO in commit `1ecbbff`) | MinIO, Ceph, AWS S3 |
| OCR | PyMuPDF ≥ 1.25, rapidocr-onnxruntime ≥ 1.4 | Text layer + OCR | Exact text layer; CPU-fast PP-OCRv4 | Tesseract, docTR, Azure/Google Document AI |
| Imaging | PyTorch ≥ 2.4 (CPU wheels), TorchXRayVision ≥ 1.3.2, OpenCV, pydicom, Pillow | CXR inference + Grad-CAM | Pretrained multi-dataset CXR weights | CheXNet re-implementations, MONAI models |
| Resilience | tenacity, custom `CircuitBreaker` | Retries, fail-fast | Lightweight | pybreaker, aiobreaker |
| Observability | structlog JSON logs, prometheus-fastapi-instrumentator, OpenTelemetry (OTLP gRPC, opt-in) | Logs, metrics, traces | Vendor-neutral | Langfuse / LangSmith for LLM traces |
| Migrations | Alembic | Schema | SQLAlchemy native | — |
| Frontend | Next.js 15.5, React 19.1, TanStack Query 5, Tailwind 4, react-markdown + remark-gfm, lucide-react | UI | Streaming UI; replaced Streamlit (v1) | — |
| Edge | NGINX 1.27 | Rate limits, SSE passthrough, routing | Standard | Traefik, Envoy |
| Testing / CI | pytest (+ asyncio), ruff, mypy (installed, not run in CI), GitHub Actions | Unit tests, lint, eval gate | — | — |
| Containers | Docker Compose, uv | Local and prod-like deployment | — | Kubernetes (documented as the scaling path) |

## 13. Open-source tools and integration

### 13.1 Identification and licences

These are licences as known for the pinned major versions. **Re-verify on every upgrade**: licences change (Redis did in 7.4).

| Tool | Licence | Open source? | Where used |
|---|---|---|---|
| FastAPI / Starlette | MIT / BSD-3 | Yes | `backend/app/main.py`, routers |
| Pydantic / pydantic-settings | MIT | Yes | Schemas, config, LLM output schemas |
| Uvicorn / Gunicorn | BSD-3 / MIT | Yes | `backend/Dockerfile` CMD |
| SQLAlchemy / Alembic / asyncpg | MIT / MIT / Apache-2.0 | Yes | `db/`, `alembic/` |
| PostgreSQL | PostgreSQL License | Yes | Service `postgres` |
| pgvector (extension) / pgvector-python | PostgreSQL License / MIT | Yes | HNSW index, `Vector` type |
| **Redis 7.4** | **RSALv2 / SSPLv1** | **No (source-available)** | Service `redis` |
| redis-py / arq | MIT / MIT | Yes | `core/redis.py`, `services/queue.py`, `workers/` |
| LangGraph | MIT | Yes | `agents/graph.py` |
| google-genai SDK | Apache-2.0 | Yes (client only) | `services/llm.py` |
| **Gemini models / API** | Proprietary | **No** | Extraction, reasoning, judge, VLM |
| HF Text Embeddings Inference | Apache-2.0 (1.x) | Yes | Services `embeddings`, `reranker` |
| BAAI/bge-m3 | MIT | Yes (open weights) | Embeddings |
| BAAI/bge-reranker-v2-m3 | Apache-2.0 | Yes (open weights) | Reranker |
| **PyMuPDF** | **AGPL-3.0** (or commercial) | Yes, but **strong copyleft** | `services/ocr.py`, `eval/build_datasets.py` |
| RapidOCR / PaddleOCR models / ONNX Runtime | Apache-2.0 / Apache-2.0 / MIT | Yes | OCR |
| PyTorch / torchvision | BSD-3 | Yes | Inference |
| TorchXRayVision | Apache-2.0 (code) | Yes. **The weights' terms depend on the training datasets**, some of which are research-use only (for example MIMIC-CXR credentialed access, CheXpert research terms). | Inference |
| OpenCV / pydicom / Pillow / NumPy | Apache-2.0 / MIT / MIT-CMU / BSD-3 | Yes | Preprocessing |
| tenacity / httpx / orjson / PyYAML / structlog | Apache-2.0 / BSD-3 / Apache-2.0 or MIT / MIT / MIT or Apache-2.0 | Yes | Utilities |
| PyJWT / argon2-cffi / aioboto3 | MIT / MIT / Apache-2.0 | Yes | Auth, storage |
| prometheus-fastapi-instrumentator / OpenTelemetry | ISC / Apache-2.0 | Yes | Telemetry |
| SeaweedFS | Apache-2.0 | Yes | Service `s3` |
| NGINX | BSD-2 | Yes | Service `gateway` |
| Next.js / React / TanStack Query / Tailwind / lucide / react-markdown / remark-gfm | MIT (lucide: ISC) | Yes | Frontend |
| pytest / ruff / mypy / uv | MIT / MIT / MIT / MIT or Apache-2.0 | Yes | Dev and CI |
| GitHub Actions | Proprietary service | No | CI |
| NIH ChestX-ray14 | Public NIH release (citation requested) | Open data | Imaging eval |
| MedQA (jind11) | MIT (repo) | Open data | LLM QA eval |

**Usage status.** All of the above are **directly implemented**, with three exceptions:
- **mypy:** installed, not run in CI.
- **OpenTelemetry:** wired up, but only active when `OTEL_ENDPOINT` is set.
- **Vertex AI:** a code path exists (`GEMINI_USE_VERTEX`); there is no evidence it has been used.

### 13.2 Tool implementation: basic code, grounded in the project

Each snippet is a minimal, standalone version of what the project actually does, with the project file it mirrors. Ports in the snippets assume you published the service ports yourself; `docker-compose.yml` keeps the model servers internal.

#### (a) Text extraction: PyMuPDF + RapidOCR (`services/ocr.py`)
```bash
pip install pymupdf rapidocr-onnxruntime
```
```python
import pymupdf
from rapidocr_onnxruntime import RapidOCR

ocr = RapidOCR()                                   # loads the bundled PP-OCRv4 ONNX models once

def pdf_pages(data: bytes) -> list[tuple[int, str, str]]:
    out = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for i, page in enumerate(doc, 1):
            text = page.get_text("text")
            if len(text.strip()) >= 40:            # MIN_TEXT_CHARS: trust the exact text layer
                out.append((i, text, "text-layer"))
            else:                                   # scanned page: render, then OCR
                png = page.get_pixmap(dpi=200).tobytes("png")
                result, _ = ocr(png)               # [[quad, text, score], ...] or None
                lines = [r[1] for r in (result or []) if float(r[2]) >= 0.5]
                out.append((i, "\n".join(lines), "ocr"))   # the project uses _reading_order() here
    return out
```
- **Input → output:** PDF bytes → per-page text plus the extraction method. Next stop: `chunk_pages()`.
- **Troubleshooting:**
  - `libGL.so.1` missing → install `libgl1` (done in the Dockerfile).
  - `import fitz` is deprecated → use `import pymupdf`.
  - OCR is slow → lower the DPI, at a cost in accuracy.

#### (b) Embeddings and reranking: TEI (`services/model_clients.py`)
```bash
docker run -p 8081:80 -v hf:/data ghcr.io/huggingface/text-embeddings-inference:cpu-1.7 --model-id BAAI/bge-m3 --auto-truncate
docker run -p 8082:80 -v hf:/data ghcr.io/huggingface/text-embeddings-inference:cpu-1.7 --model-id BAAI/bge-reranker-v2-m3 --auto-truncate
```
```python
import httpx
vecs = httpx.post("http://localhost:8081/embed",
                  json={"inputs": ["Medications: Furosemide 40 mg twice daily"], "normalize": True, "truncate": True}).json()
assert len(vecs[0]) == 1024                         # L2-normalised -> cosine == dot product

ranked = httpx.post("http://localhost:8082/rerank",
                    json={"query": "What dose of furosemide?", "texts": ["Labs: BNP 1840", "Medications: Furosemide 40 mg"],
                          "truncate": True}).json()
# -> [{"index": 1, "score": 0.98...}, {"index": 0, "score": 0.0...}]   sorted by score
```
- **Troubleshooting:** the first start downloads the weights, so mount a cache volume (`hf-cache`). A 413 or timeout on big batches → lower the client batch size or `--max-batch-tokens`.

#### (c) Vector + lexical search: pgvector (`services/retrieval.py`, `alembic/versions/0001_initial.py`)
```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE INDEX ix_chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX ix_chunks_tsv ON chunks USING gin (tsv);   -- tsv is a GENERATED ALWAYS ... STORED column

SET LOCAL hnsw.ef_search = 100;
SET LOCAL hnsw.iterative_scan = relaxed_order;          -- pgvector >= 0.8: keeps recall under WHERE filters
SELECT id, embedding <=> CAST(:qvec AS vector) AS dist  -- cosine distance
FROM chunks WHERE (patient_id IS NULL OR patient_id = ANY(:pids))
ORDER BY dist LIMIT 40;
```
The full query (dense CTE, then lexical CTE, then RRF via `FULL OUTER JOIN`) is in `hybrid_search()`. **Pitfall:** `SET LOCAL` only lasts for the current transaction, so it must run on the same session and transaction as the query, which the project does.

#### (d) Orchestration: LangGraph (`agents/graph.py`, `state.py`)
```bash
pip install "langgraph>=0.4"
```
```python
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END

class S(TypedDict, total=False):
    query: str
    retrieved: Annotated[list[dict], operator.add]    # reducer: parallel branches append safely
    answer: str

async def coordinator(s): return {}
async def retriever(s):   return {"retrieved": [{"id": "S1", "text": "Furosemide 40 mg"}]}
async def imaging(s):     return {"retrieved": []}
async def reasoning(s):   return {"answer": f"{len(s['retrieved'])} sources"}

g = StateGraph(S)
for name, fn in [("coordinator", coordinator), ("retriever", retriever), ("imaging", imaging), ("reasoning", reasoning)]:
    g.add_node(name, fn)
g.add_edge(START, "coordinator")
g.add_conditional_edges("coordinator", lambda s: ["retriever", "imaging"], ["retriever", "imaging", "reasoning"])
g.add_edge("retriever", "reasoning"); g.add_edge("imaging", "reasoning")      # join
g.add_edge("reasoning", END)
app = g.compile()
# async for mode, chunk in app.astream({"query": "dose?"}, stream_mode=["custom", "updates"]): ...
```
- **Troubleshooting:** without a reducer, two parallel writes to the same key raise `InvalidUpdateError`. `get_stream_writer()` only works inside a node during `astream`/`ainvoke`.

#### (e) LLM with structured output: google-genai (`services/llm.py`, `services/extraction.py`)
```python
from google import genai
from google.genai import types
from pydantic import BaseModel

class Extraction(BaseModel):
    medications: list[str] = []
    conditions: list[str] = []

client = genai.Client(api_key="...")   # or genai.Client(vertexai=True, project=..., location="us-central1")
resp = client.models.generate_content(
    model="gemini-3.5-flash",
    contents="DOCUMENT:\nMedications:\nFurosemide 40 mg twice daily",
    config=types.GenerateContentConfig(
        system_instruction="Extract ONLY facts stated in the document.",
        temperature=0.0, response_mime_type="application/json", response_schema=Extraction,
        thinking_config=types.ThinkingConfig(thinking_budget=0)))
print(resp.parsed)   # Extraction(medications=['Furosemide 40 mg twice daily'], conditions=[])
```
- **Troubleshooting:**
  - 429 → the gateway retries and the eval backs off.
  - A retired model name → set `LLM_FAST_MODEL` / `LLM_STRONG_MODEL` (this happened; see commit `d4305b0`).
  - Thinking tokens count against `max_output_tokens`, which is why the eval uses 2048 for the strong tier.

#### (f) CXR inference: TorchXRayVision (`inference/server.py`)
```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision && pip install torchxrayvision opencv-python-headless
```
```python
import numpy as np, torch, torchxrayvision as xrv
from PIL import Image
model = xrv.models.DenseNet(weights="densenet121-res224-all").eval()
arr = np.asarray(Image.open("cxr.png").convert("L"), dtype=np.float32)
img = xrv.datasets.normalize(arr, 255)[None, ...]                   # (1,H,W) in [-1024, 1024]
img = xrv.datasets.XRayResizer(224, engine="cv2")(xrv.datasets.XRayCenterCrop()(img))
with torch.inference_mode():
    p = model(torch.from_numpy(img)[None])[0].numpy()               # op-normalised: 0.5 = operating point
findings = {lab: round(float(v), 4) for lab, v in zip(model.pathologies, p) if lab}
```

#### (g) Background jobs: arq (`services/queue.py`, `workers/main.py`)
```python
from arq import create_pool
from arq.connections import RedisSettings
pool = await create_pool(RedisSettings.from_dsn("redis://localhost:6379/0"))
await pool.enqueue_job("process_document", doc_id, _job_id=f"doc:{doc_id}")   # same id twice = no-op
# worker: `arq app.workers.main.WorkerSettings`  (functions=[process_document, analyze_image], max_jobs=8)
```

#### (h) Auth primitives: argon2-cffi + PyJWT (`core/security.py`)
```python
from argon2 import PasswordHasher; import jwt, datetime as dt
h = PasswordHasher().hash("correct horse battery")            # Argon2id
tok = jwt.encode({"sub": uid, "role": "clinician", "type": "access",
                  "exp": dt.datetime.now(dt.UTC) + dt.timedelta(minutes=15)}, SECRET, algorithm="HS256")
claims = jwt.decode(tok, SECRET, algorithms=["HS256"])        # always pin the algorithms list
```

### 13.3 Integrations as implemented

| Integration | Initiator | Transport / format | Interface | Returns | Failure behaviour |
|---|---|---|---|---|---|
| API → S3 | Upload endpoints | HTTP S3 API, bytes | `aioboto3 put_object/get_object` | — / stream | Upload fails with 500; botocore retries 4× (adaptive) |
| API → Redis/arq | Upload endpoints | RESP, pickled job | `enqueue_job(_job_id=…)` | — | Upload fails (the DB row is already committed → stays `queued`; recover with `reprocess`) |
| Worker → TEI embed | `process_document` | HTTP JSON `{inputs, normalize, truncate}` | `POST /embed` | `float[][]` | Circuit breaker; job fails → `status=failed`, `error` |
| Worker → Gemini | `_extract` | HTTPS (SDK) JSON schema | `generate_content` | `ClinicalExtraction` | Retries and breaker; on failure the document is indexed without a summary |
| Worker → Postgres | `process_document` | asyncpg | `DELETE` + `INSERT` (executemany) | — | Rollback; status `failed` |
| Worker → Inference | `analyze_image` | HTTP multipart | `POST /v1/cxr/predict?heatmap=true` (30 s timeout) | Findings JSON + base64 PNG | Breaker (3 failures); image `failed`. 503 when the queue is full |
| Retriever → TEI / Postgres / Redis | `retriever` node | JSON / SQL / RESP | `embed_query`, `hybrid_search`, `rerank` | `Hit[]` | Reranker failure → RRF fallback; embedding or DB failure → SSE `error` |
| Reasoning / validator → Gemini | Graph nodes | SDK streaming / JSON | `generate_content_stream` / `generate_content` | Tokens / `JudgeVerdict` | Tier fallback; judge failure → rule-only |
| LangGraph → FastAPI | `chat_stream` | In-process async iterator | `astream(stream_mode=["custom","updates"])` | Events | Mapped to SSE `error`; client disconnect stops iteration |
| FastAPI → Browser | Client | SSE over `fetch` POST (not `EventSource`, which cannot POST or send auth headers) | `text/event-stream`, 15 s pings, `X-Accel-Buffering: no` | Events | Frontend shows the error event |
| Eval → Inference | `imaging.json` file | Shared volume `./eval/results:/app/eval:ro` | mtime-polled file | Validated label set | Missing file → no class validated |
| Eval → API Quality page | `report.json` file | Volume `./eval:/eval` | `/analytics/benchmarks` | Suite status | Missing → `not_run` |

### 13.4 Model inventory

| Model | Developer | Params | Licence | I/O | Context | Hardware | Quantisation | Inference framework |
|---|---|---|---|---|---|---|---|---|
| bge-m3 | BAAI | ~568M | MIT | text → 1024-d | 8,192 tokens | CPU (TEI `cpu-1.7`); GPU optional | None configured | TEI |
| bge-reranker-v2-m3 | BAAI | ~568M | Apache-2.0 | (query, text) → score | TEI auto-truncates to the model maximum | CPU | None | TEI |
| PP-OCRv4 (det/cls/rec) | PaddlePaddle (via RapidOCR) | small (mobile models) | Apache-2.0 | image → boxes + text | — | CPU | ONNX (as shipped) | ONNX Runtime |
| DenseNet121 res224-all | TorchXRayVision (Cohen et al.) | ~7M | Apache-2.0 code; dataset-dependent weight terms | 1×224×224 → per-pathology scores | — | CPU default; CUDA if present | None (fp32) | PyTorch |
| gemini-3.5-flash / 3.8-flash | Google | Not available in project materials | Proprietary | text/image → text/JSON | Not available in project materials | Hosted | — | Gemini API / Vertex AI |

There are **no open-source LLMs** in the project.

### 13.5 Integration architecture (open-source components)
```mermaid
flowchart TB
  subgraph Ingest
    PDF["PyMuPDF"] --> OCR["RapidOCR / ONNX Runtime"]
    OCR --> CH["custom section chunker"]
    PDF --> CH
  end
  CH --> TEI1["TEI bge-m3"]
  TEI1 --> PGV[("Postgres + pgvector: HNSW + GIN FTS")]
  CH -. "text" .-> GEM["Gemini (proprietary)"]
  GEM --> PGV
  subgraph Query
    LG["LangGraph"] --> TEI1
    LG --> PGV
    LG --> TEI2["TEI bge-reranker-v2-m3"]
    LG --> GEM
  end
  API["FastAPI"] --> LG
  Q["arq on Redis"] --> PDF
  TORCH["PyTorch + TorchXRayVision + OpenCV + pydicom"] --> PGV
  API --> PROM["Prometheus client"]
  API --> OTEL["OpenTelemetry"]
  EV["run_eval.py + NumPy + PyYAML"] --> API
```

### 13.6 Open-source vs proprietary

| Requirement | Selected | Proprietary alternative | Why selected | Advantages | Limitations |
|---|---|---|---|---|---|
| Embeddings | bge-m3 (self-hosted) | OpenAI / Cohere / Voyage embeddings | No PHI egress for search; no per-call cost; version pinned | Privacy, control, latency inside the VPC | Ops burden; CPU throughput; general-domain model |
| Reranking | bge-reranker-v2-m3 | Cohere Rerank | Same reasons | Same | CPU cost grows with K = 40 |
| Vector DB | pgvector | Pinecone | Transactions, joins and scoping in one SQL query | Simple, consistent, cheap | HNSW must fit in RAM; scaling path documented |
| OCR | PyMuPDF + RapidOCR | Google Document AI / AWS Textract | No PHI egress; CPU-fast | Privacy, cost | Lower accuracy on hard scans (0.907 measured); **AGPL** (PyMuPDF) |
| Imaging | TorchXRayVision | Commercial FDA-cleared CXR AI | Open, multi-dataset | Transparent, free | Not a cleared device; weight-licence caveats |
| LLM | **Gemini (proprietary)** | Open LLM self-hosted (vLLM) | Quality, structured output, managed scaling, BAA via Vertex | No GPU fleet | **PHI egress** (mitigated by pseudonymisation, with gaps); vendor lock-in; model churn (already happened) |
| Queue / cache | Redis 7.4 | Managed Redis / ElastiCache | Simplicity | — | **Not OSI open source** at 7.4. Valkey (BSD-3) is a drop-in alternative. |

### 13.7 Deployment and configuration
```bash
cp .env.example .env               # set JWT_SECRET, GEMINI_API_KEY (+ ADMIN_EMAIL/ADMIN_PASSWORD optionally)
docker compose up -d --build       # first run downloads ~3 GB of weights (TEI cache + baked DenseNet)
# migrate service: alembic upgrade head && python -m app.cli bootstrap
docker compose run --rm api python /eval/build_datasets.py     # build eval sets (needs _raw/ files for NIH, MedQA)
docker compose run --rm api python /eval/seed_corpus.py --share-with you@example.com
docker compose run --rm api python /eval/run_eval.py --suite all
```

| Environment variable | Default | Effect |
|---|---|---|
| `LLM_FAST_MODEL` / `LLM_STRONG_MODEL` | `gemini-3.5-flash` / `gemini-3.8-flash` | Model tiers |
| `GEMINI_USE_VERTEX`, `GCP_PROJECT` | `false` | Vertex AI (BAA) path |
| `PHI_REDACTION` | `true` | Pseudonymisation on reasoning and extraction |
| `VALIDATOR_LLM_JUDGE` | `true` | Judge on or off |
| `S3_SSE` | unset | `AES256` or `aws:kms` in production |
| `COOKIE_SECURE` | `false` | Must be `true` behind TLS |
| `API_WORKERS` / `WORKER_REPLICAS` | 2 / 1 | Sizing for a 16 GB laptop |
| `BATCH_WINDOW_MS` (inference) | 8 | Micro-batch latency/throughput trade-off |

- **GPU:** rebase the inference image on `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` and give it a GPU. For GPU TEI, use the non-`cpu` image tags.
- **Dependency management:** uv in the backend image (no lockfile; ranges in `pyproject.toml`); `npm ci` with a lockfile in the frontend.
- **Known issue already fixed:** the worker healthcheck used the API's HTTP check; it now uses `arq --check` (commit `1ecbbff`).

### 13.8 Open-source summary
See **Table L** in §19.

---

# PART 7: SYSTEM IMPLEMENTATION AND INTEGRATION

## 14. End-to-end integration

### 14.1 Upload sequence
```mermaid
sequenceDiagram
  participant B as Browser
  participant A as API
  participant S as S3
  participant P as Postgres
  participant Q as Redis/arq
  participant W as Worker
  participant E as TEI bge-m3
  participant G as Gemini
  B->>A: POST /api/v1/documents (multipart, patient_id)
  A->>A: auth, RBAC, care-team check, magic bytes, sha256 dedup
  A->>S: put_object(documents/{pid}/{id})
  A->>P: INSERT documents(queued) + audit_logs
  A->>Q: enqueue process_document (job_id=doc:{id})
  A-->>B: 202 DocumentOut(status=queued)
  Q->>W: process_document(id)
  W->>S: get_object
  W->>W: text layer / OCR → clean → section chunk
  par
    W->>E: /embed (batches of 32)
  and
    W->>G: extraction (pseudonymised, JSON schema)
  end
  W->>P: DELETE old chunks, INSERT chunks + vectors, UPDATE documents (completed, summary, entities)
  W->>Q: SCAN+DEL ret:* (cache invalidation)
```

### 14.2 Chat sequence
```mermaid
sequenceDiagram
  participant B as Browser
  participant A as API (chat_stream)
  participant L as LangGraph
  participant R as Retrieval (TEI+PG+Redis)
  participant G as Gemini
  B->>A: POST /chat/stream {message, patient_id?, document_ids?, image_ids?}
  A->>A: rate limit, scope, auto_context (5 docs / 3 images), history (12 msgs), audit
  A-->>B: SSE meta
  A->>L: astream(state)
  L-->>B: plan
  par specialists
    L->>R: retrieve (embed→HNSW+FTS→RRF→rerank)
    L->>L: document_analysis (DB)
    L->>L: imaging (DB)
  end
  L-->>B: agent × n
  L->>G: stream(reasoning prompt, pseudonymised)
  G-->>B: token × n
  L->>G: judge (JSON)
  L-->>B: validation
  alt failed and attempts ≤ 1
    L-->>B: reset → tokens again → validation
  end
  A->>A: persist assistant Message(citations, meta)
  A-->>B: done
```

### 14.3 Request and response schemas
```json
// POST /api/v1/chat/stream  (ChatIn)
{"message": "Summarise abnormal labs", "conversation_id": null,
 "patient_id": "uuid", "document_ids": [], "image_ids": []}      // message ≤ 4000 chars; ≤10 docs; ≤5 images
```
```json
// GET /api/v1/search?q=furosemide&patient_id=…&top_n=10  → SearchHitOut[]
[{"chunk_id":"…","document_id":"…","filename":"discharge_summary.txt","section":"Medications",
  "page":1,"content":"Furosemide 40 mg twice daily …","score":0.97}]
```

### 14.4 Integration problems found and resolved (from git history and the working tree)
| Problem | Root cause | Resolution |
|---|---|---|
| Hybrid search behaving as dense-only | AND semantics of `websearch_to_tsquery` | OR-ed `plainto_tsquery` |
| Stale answers after upload or delete | Retrieval cache not invalidated | `invalidate_cache()` on every corpus change |
| Patient questions slow | Server-attached images forced the strong tier | `auto_context` excluded from the tier decision |
| LLM calls failing | Gemini 2.5 retired for new keys; Pro has no free quota | Switched defaults to the 3.5-flash and 3.8-flash tiers |
| Worker marked unhealthy | Inherited the API's HTTP healthcheck | `arq --check` healthcheck |
| MinIO replaced | (commit message: "Replace MinIO with SeaweedFS S3") | SeaweedFS S3 gateway with an identity config |
| OCR word order on skewed scans | Fixed y-buckets | Adaptive line grouping + unit test |
| Imaging gate validating on noise | Few positives | `min_positives: 10` |

## 15. Backend, frontend, database, deployment (concise)

**API endpoints** (`/api/v1`)

| Area | Endpoints |
|---|---|
| auth | `POST register`, `POST login`, `POST refresh`, `POST logout`, `GET me` |
| patients | `GET /`, `POST /`, `GET /{id}`, `GET /{id}/access`, `POST /{id}/care-team`, `DELETE /{id}/care-team/{member}`, `PUT /{id}/patient-account`, `DELETE /{id}/patient-account`, `GET /{id}/timeline` |
| documents | `POST /` (202), `GET /` (`kb=true` for the knowledge base), `GET /{id}`, `GET /{id}/file`, `DELETE /{id}`, `POST /{id}/reprocess` |
| images | `POST /` (202), `GET /`, `GET /{id}`, `GET /{id}/file`, `GET /{id}/heatmap` |
| chat | `POST /chat/stream` (SSE), `GET /conversations`, `GET /conversations/{id}/messages`, `DELETE /conversations/{id}` |
| search | `GET /search` |
| analytics | `GET /analytics/overview`, `GET /analytics/benchmarks` |
| ops | `/healthz`, `/readyz` (DB + Redis), `/metrics` (blocked at NGINX) |

**Database schema**
```mermaid
erDiagram
  users ||--o{ care_team : member
  patients ||--o{ care_team : has
  users ||--o{ patients : owns
  patients ||--o{ documents : has
  documents ||--o{ chunks : split_into
  patients ||--o{ medical_images : has
  medical_images ||--o{ predictions : scored_by
  users ||--o{ conversations : starts
  conversations ||--o{ messages : contains
  users ||--o{ audit_logs : acts
  chunks { uuid id vector_1024 embedding tsvector tsv text section int page }
  documents { uuid id text sha256 enum status jsonb entities text summary }
  predictions { jsonb findings text heatmap_key float latency_ms }
  messages { jsonb citations jsonb meta }
```
- `chunks.patient_id` is denormalised, so scope filtering avoids a join. A NULL `patient_id` means the shared knowledge base.

**Runtime configuration**
- **Gunicorn:** `WEB_CONCURRENCY` (2) Uvicorn workers, timeout 120 s, keep-alive 75 s.
- **DB pool:** 20 + 10 overflow per process, `pre_ping`, recycle 1800 s. Postgres `max_connections=300`.
- **Model loading:** DenseNet weights baked into the image and warmed at startup; TEI caches weights in a volume; RapidOCR loads lazily on the first OCR call.
- **Model versioning:** `predictions.model_name` / `model_version` are recorded per prediction, and `messages.meta.model` per answer. There is no model registry.

**Frontend**
- Next.js App Router pages: dashboard, patients, patient detail (upload and timeline), image detail (heatmap), chat, search, knowledge base, quality.
- The access token is kept in memory, and the API client calls `/auth/refresh` automatically (cookie).
- Chat SSE is consumed with `fetch` + `TextDecoderStream`.

**CI**
- `backend` job: ruff + pytest.
- `frontend` job: `tsc --noEmit` + `next build`.
- `eval-gate` job: self-hosted staging runner, push only, runs `run_eval.py --suite all`.

---

# PART 8: TESTING, EVALUATION AND IMPROVEMENT

## 16. Testing, monitoring and observability

| Test type | What exists |
|---|---|
| Unit | 13 tests in 5 files: chunking (section detection; windowing with overlap), OCR reading order (skewed line, header line, empty input), PHI (redact/restore round-trip; stable tokens), security (Argon2, JWT type check, RBAC least privilege), validator (valid citations pass; a hallucinated citation and number are flagged; parallel fan-out routes) |
| Integration / E2E / API | **None automated.** The eval harness is effectively a live end-to-end test of each AI pipeline. |
| Model / agent evaluation | `run_eval.py`, six suites (§8) |
| Security testing | None (no SAST, DAST or dependency audit) |
| Load / performance | None. Latency gates exist in the eval but have not been measured. |
| Data validation | Pydantic on LLM outputs; upload sniffing |

**Agent and LLM metrics**

| Metric | Status |
|---|---|
| Task success (MedQA accuracy) | Harness exists, **not measured** |
| Groundedness / faithfulness (judge agreement; per-answer `grounded_score`) | Harness exists, not measured. Live per-answer values are persisted in `messages.meta.validation`. |
| Hallucination rate (≈ 1 − pass rate; invalid citations) | Live telemetry via `/analytics/overview`; no recorded values |
| Latency (per stage, TTFT, total) | Prometheus histogram + per-message timings; no recorded values |
| Tool-call accuracy | **N/A** (no tool calling) |
| Token consumption / cost per execution | **Not tracked.** `resp.usage_metadata` is never read. **Recommended.** |
| Agent failure rate | Derivable from SSE `error` logs (`chat.failed`); no metric |

**Drift detection:** none. **Recommended:**
- Weekly re-runs of the eval on a frozen set (regression).
- Monitor the live validation pass rate and grounded score.
- Embedding-distribution monitoring on new chunks.
- Monitor CXR score distributions per class.

## 17. Challenges, improvements, roadmap

### 17.1 Challenges
| Problem | Root cause | Solution implemented | Result | Remaining |
|---|---|---|---|---|
| Exact tokens lost in semantic search | Embeddings blur doses and codes | Hybrid search + RRF | Not measured | Run the retrieval suite |
| Hallucinated citations and numbers | LLM generation | Citation regex, coverage, judge, one retry | Not measured | Enforce the numeric check; separate judge model |
| Latency | Many models in the loop | Rule router, precompute at ingest, parallel specialists, streaming, caches, micro-batching | Targets only | Load test |
| PHI to an external LLM | Hosted Gemini | Pseudonymiser + Vertex option | Partial (F5) | Redact the judge and VLM paths; NER-based de-identification |
| Imaging reliability varies by class | Published AUROCs ~0.75–0.93 (per `ARCHITECTURE.md`) | Per-class gate + unvalidated flag | Gate never run (F3) | Run the imaging suite; local fine-tune |
| OCR on degraded scans | Noise, skew | Adaptive reading order | 0.907 < 0.95 | See roadmap |

### 17.2 Prioritised roadmap

| Priority | Item | Expected benefit | Complexity |
|---|---|---|---|
| P0 | **Fix F4:** drop the `< 3 words` filter for headed sections, or merge short sections into a neighbour, keeping the section label | +4.2 pts Recall@10 ceiling; allergies retrievable (safety) | Low |
| P0 | **Fix F5:** pseudonymise the judge input; restrict the VLM path or require Vertex; add date and person-name redaction | Closes the PHI egress gap | Low–Medium |
| P0 | **Run every eval suite** and commit `report.json` + `imaging.json`; add bootstrap CIs (patient-clustered for NIH) | Turns targets into evidence; activates the imaging gate | Low |
| P0 | Fail fast at startup on default `JWT_SECRET`; verify privileged roles before activation; TLS at the gateway | Closes trivial auth weaknesses | Low |
| P1 | OCR to ≥ 0.95: render at 300 DPI for low-confidence pages; deskew before OCR; try PP-OCRv4 server models or docTR; evaluate the effect on downstream extraction | Meets the gate; cleaner chunks | Medium |
| P1 | Enforce numeric grounding in `passed` (token-boundary match, not substring); use a different model family as judge | Fewer silent number errors; less correlated judging | Low–Medium |
| P1 | Track tokens and cost per answer (`usage_metadata`) and per-stage cost | Cost control, budget alerts | Low |
| P1 | Backend lockfile + pip-audit/OSV in CI; run mypy; container hardening (non-root inference, read-only rootfs) | Supply-chain and runtime safety | Low |
| P1 | Licence review: Redis 7.4 → Valkey; PyMuPDF AGPL compliance or a commercial licence; weight-licence review for TorchXRayVision | Legal risk | Low–Medium |
| P2 | Prompt-injection defences: spotlighting or encoding of sources; an injection classifier on ingested text | Robustness | Medium |
| P2 | Domain retriever experiment (MedCPT) and bge-m3 sparse head; tune `rerank_min_score`, top-n and candidate count on the retrieval suite | Higher MRR | Medium |
| P2 | Per-class threshold tuning (Youden or target sensitivity) on local CXR data; PR-AUC + ECE reporting; temperature scaling | Clinically meaningful operating points | Medium |
| P2 | Negation-aware router (or a small classifier) for the emergency and complex flags | Fewer false emergency banners | Medium |
| P3 | Local fine-tuning: CXR on institutional data; extraction model distillation | Domain accuracy | High |
| P3 | Kubernetes + HPA/KEDA, Postgres read replica, partitioned `chunks` (scaling path in `ARCHITECTURE.md`) | 1k–10k users | High |
| P3 | Data versioning (DVC), model registry (MLflow), LLM tracing (Langfuse) | Reproducibility, auditability | Medium |

### 17.3 Production-readiness checklist
The following is required before real PHI:
- TLS everywhere.
- Vertex AI under a BAA.
- SSE-KMS.
- Managed encrypted Postgres.
- A secret manager.
- Verified privileged roles.
- F4 and F5 fixed.
- **All eval gates measured and passing on institutional held-out data.**
- Load-tested latency budgets.
- Incident logging to immutable storage.
- A regulatory review: the README states this is decision support, not a medical device.

---

# PART 9: ADVANCED CONCEPTS

## 18. Related concepts: implemented vs background

| Concept | Status in project | Relevance |
|---|---|---|
| RAG (hybrid + rerank) | **Implemented** | Core |
| Explainable AI: Grad-CAM | **Implemented** (CXR) | Visual evidence for findings |
| Explainable AI: citations | **Implemented** | Textual provenance |
| Ensemble learning | Partial analogue: RRF fusion of two retrievers | — |
| Model quantisation | Not used (fp32 PyTorch; ONNX OCR as shipped) | INT8 DenseNet or ONNX export would cut CPU latency |
| Distributed inference | Separate model servers + dynamic batching (TEI, micro-batcher) | Scale-out ready |
| Zero-trust | Partial (authn on every API call; internal services unauthenticated) | mTLS between services is recommended |
| LLMOps | Partial (release gates, stage latency) | Add tracing, prompt versioning, cost |
| MLOps | Partial (eval harness, CI gate) | Add a registry and data versioning |
| Concept drift / online learning | Not implemented | Monitoring recommended; online learning is not advisable for clinical models without revalidation |
| SHAP / LIME | Not implemented | Could explain the router or a future tabular risk model; less useful for LLMs |
| Bias-variance trade-off | Not applicable (no training) | Relevant for any future fine-tune |
| Bayesian optimisation | Not implemented | Could tune the retrieval hyperparameters (k, candidates, thresholds) against MRR |
| Knowledge distillation | Not implemented | Distil Gemini extraction into a small local model to remove PHI egress |
| Federated learning | Not implemented | Multi-site CXR fine-tuning without sharing images |
| Knowledge graphs | Not implemented | Medication-condition graphs (RxNorm/SNOMED) for interaction questions |
| Responsible AI | Partial: disclaimers, unvalidated flags, emergency prefix, human display of the verdict | Add subgroup performance analysis (sex, age) on imaging |

---

# PART 10: CONSOLIDATED TABLES

## 19. Final technical summary tables

### Table A: Datasets
| Dataset | Source | Rows | Columns / fields | Target | Important features | Purpose |
|---|---|---:|---|---|---|---|
| Synthetic corpus | `build_datasets.py` (seed 20261112) | 72 docs (12 patients) | text files | — | Sections, meds, labs, allergies | Retrieval index for eval; demo data |
| retrieval.jsonl | Synthetic | 168 | query, relevant_contains, mrn | Gold substring | 14 question templates | Recall@10, MRR, latency |
| extraction.jsonl | Synthetic | 24 | text, expected{medications, conditions, allergies} | 143 gold items | — | Micro-F1 |
| groundedness.jsonl | Synthetic | 48 | sources, answer, label | label 0/1 (24/24) | Perturbed doses, values, findings, drugs | Judge agreement |
| ocr.jsonl + scans | Synthetic rendered + degraded | 24 pages | file, text | Reference text (24,681 chars) | 3 fonts, 150–200 dpi, skew, blur, noise, JPEG | Char accuracy |
| llm_qa.jsonl | MedQA-USMLE test (1,273) | 150 | question, options, answer | Letter A–D | — | Accuracy |
| imaging.csv + cxr | NIH ChestX-ray14 official test list ∩ images_001 | 967 (62 patients) | file + 14 labels | Multi-label 0/1 | Prevalence 1.6–22.3 % | Per-class AUROC gate |

### Table B: Data engineering operations
| Operation | Technique | Tool | Parameters | Before | After | Purpose |
|---|---|---|---|---|---|---|
| Upload validation | Size cap, magic bytes, allow-list | FastAPI | 50 MB | Untrusted bytes | Typed bytes | Safety |
| Deduplication | SHA-256, unique key | hashlib, Postgres | `(patient_id, sha256)` | — | Idempotent docs | Integrity |
| Extraction | Text layer → OCR fallback | PyMuPDF, RapidOCR | ≥ 40 chars; 200 DPI; conf ≥ 0.5 | PDF/image | Page text | Text acquisition |
| Reading order | Adaptive line grouping | custom | τ = max(0.5·median h, 4 px) | Boxes | Lines | OCR fidelity |
| Cleaning | Regex | Python `re` | — | Raw text | Normalised text | Quality |
| Segmentation | Header aliases | custom | 31 aliases → 21 sections | Text | Sectioned segments | Precision |
| Chunking | Word windows | custom | 280 / 50; min 3 words | Segments | 350 chunks (eval corpus) | Retrieval units |
| Embedding | Dense encoder | TEI bge-m3 | batch 32; normalise | Chunk text | 1024-d | Semantic search |
| Lexical indexing | Generated tsvector + GIN | Postgres | `english` config | Text | tsv | Exact-token search |
| ANN indexing | HNSW | pgvector | m = 16, ef_c = 64, ef_s = 100 | Vectors | Index | Fast kNN |
| Structured extraction | Schema-constrained LLM | Gemini | temp 0, 4096 tokens, 60k chars, pseudonymised | Text | `ClinicalExtraction` | Precomputed context |
| Cache invalidation | SCAN + DEL | Redis | `ret:*` | Stale cache | Fresh | Correctness |

### Table C: Feature engineering (representations)
| Feature | Original columns | Formula | Purpose | Impact |
|---|---|---|---|---|
| section | Line text | Alias lookup | Section-aware retrieval | Not ablated |
| embed input | section, content | `"{section}: {content}"` | Section semantics in the vector | Not ablated |
| embedding | embed input | $f_\theta(x)/\lVert f_\theta(x)\rVert$ | Dense recall | Not measured |
| tsv | section, content | `to_tsvector('english', …)` | Lexical recall | Not measured |
| lexical query | question | `plainto_tsquery` with & → \| | Any-term match | Design fix; no metric |
| follow-up query | previous user turn + query | concatenate, last 1,000 chars | Context carry-over | Not measured |
| CXR tensor | pixels | normalise → crop → 224 | Model input | Required |
| router flags | query | regexes; len > 400 | Routing / tier / safety | Not evaluated |

### Table D: Machine learning models
| Model | Learning type | Training purpose | Training technique | Key parameters (project) | Objective (authors') | Output | Eval metric | Reason |
|---|---|---|---|---|---|---|---|---|
| bge-m3 | Self-supervised + supervised contrastive (pretrained) | Dense retrieval | None in project | normalise; batch 32; 24 h query cache | InfoNCE + self-distillation | 1024-d vector | Recall@10, MRR (not measured) | Open, long context, multilingual |
| bge-reranker-v2-m3 | Supervised (pretrained) | Relevance ranking | None | K = 40 in, min 0.05, top 8 | Group cross-entropy | Score ∈ [0, 1] | MRR (not measured) | Precision@k |
| PP-OCRv4 (RapidOCR) | Supervised (pretrained) | Text detection + recognition | None | 200 DPI; conf ≥ 0.5 | Seg. loss + CTC | Boxes + text + conf | Char accuracy **0.907** | CPU-fast, open |
| DenseNet121 res224-all | Supervised multi-label (pretrained) | CXR pathology | None | p ≥ 0.5; gate AUROC ≥ 0.90; batch ≤ 16 / 8 ms | Masked BCE | Op-normalised scores per class | Per-class AUROC (not measured) | Multi-dataset, open |
| Gemini Flash tiers | Proprietary | Extraction / reasoning / judge / VLM | None (prompting) | temp 0–0.2; thinking 0 / 1024; 2048 / 4096 / 512 tokens | Not available | Text / JSON | F1, accuracy, agreement (not measured) | Structured output, quality, BAA path |

### Table E: Model performance
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Latency | Observations |
|---|---|---|---|---|---|---|---|---|
| OCR (PyMuPDF + RapidOCR) | char acc **0.907** (n = 24, synthetic) | — | — | — | — | — | Not measured | **Fails** the 0.95 gate |
| Retrieval (bge-m3 + FTS + RRF + reranker) | — | — | R@10 not measured (ceiling 0.958) | — | — | — | Not measured | F4 caps recall |
| Extraction (Gemini) | — | Not measured | Not measured | Not measured | — | — | — | — |
| MedQA (Gemini) | Not measured | — | — | — | — | — | Not measured | Baselines: chance 0.25, majority 0.30 |
| Judge (Gemini) | Agreement not measured | — | — | — | — | — | — | Balanced set, 48 rows |
| DenseNet121 | — | — | — | — | Not measured | Not implemented | Not measured | No validated classes (F3) |

### Table F: AI agents
| Agent | Responsibility | Model | Training / config | Techniques | Input | Output | Eval metric | Reason |
|---|---|---|---|---|---|---|---|---|
| Coordinator | Plan + tier + emergency | None | Rules | Regex | query, ids | plan | None | ~0 ms, deterministic |
| Document analysis | Precomputed doc context | (Gemini at ingest) | DB read | Scoped SQL | document_ids | documents[] | Extraction F1 | Off critical path |
| Retriever | Evidence retrieval | bge-m3, reranker | Config | Cosine, HNSW, ts_rank_cd, RRF, cross-encoder | query + previous turn | Hits (top 8) | R@10, MRR | Hybrid precision and recall |
| Imaging | Precomputed findings | (DenseNet / VLM at ingest) | DB read | — | image_ids | findings | AUROC | Off critical path |
| Reasoning | Grounded cited answer | Gemini fast / strong | Prompt engineering | RAG, pseudonymisation, streaming | sources, history, query | answer | MedQA acc; pass rate | Quality + TTFT |
| Validator | Verify, then retry or ship | Gemini fast + rules | Prompt + schema + rules | Citation set diff, coverage ratio, numeric check, judge | answer, sources | validation, feedback | Judge agreement | Cheap, reliable checks |

### Table G: Decision components
| Component | Formula | Parameters | Output | Purpose |
|---|---|---|---|---|
| Router | Regex / boolean logic (§9.1) | len > 400 | plan | Routing, tier, safety |
| RRF | $\sum 1/(60+\text{rank})$ | k = 60; 40 + 40 candidates | Fused order | Combine retrievers |
| Rerank filter | $s \ge 0.05$, top 8 | 0.05, 8 | Hits | Precision |
| CXR positive | $p' \ge 0.5$ | 0.5 | positive | Finding presence |
| CXR validated | $\text{AUROC}_c \ge 0.90 \wedge n^+ \ge 10$ | 0.90, 10 | validated | Reliability flag |
| Validator pass | §9.4 predicate | coverage 0.6; judge 0.8; retries 1 | passed / retry | Answer acceptance |
| Release gate | metric ≥ / ≤ threshold | `thresholds.yaml` | exit code | Block regressions |

### Table H: Technology stack
| Technology | Category | Purpose | Why selected | Alternatives |
|---|---|---|---|---|
| FastAPI + Gunicorn/Uvicorn | Backend | REST + SSE | Async, typed | Django, Litestar |
| LangGraph | Agents | Workflow graph | Parallel supersteps, streaming | LangChain, LlamaIndex |
| Gemini (google-genai) | LLM | Extraction, reasoning, judge | Structured output, BAA path | Claude, GPT, vLLM + open LLM |
| TEI + bge-m3 / reranker | Embeddings | Dense + rerank | Open, batching server | Sentence-Transformers, Cohere |
| Postgres 17 + pgvector | DB / vector | Everything relational + ANN + FTS | One store | Qdrant, OpenSearch |
| Redis 7.4 + arq | Queue / cache | Jobs, caches, limits | Simple | Celery, Valkey |
| SeaweedFS | Object store | PHI blobs | S3 API locally | MinIO, AWS S3 |
| PyMuPDF + RapidOCR | OCR | Text acquisition | Exact + fast CPU OCR | Tesseract, Textract |
| PyTorch + TorchXRayVision | Vision | CXR | Pretrained multi-dataset | MONAI |
| Next.js 15 | Frontend | UI | Streaming UX | — |
| NGINX | Edge | Routing, limits | Standard | Traefik, Envoy |
| Prometheus client, OTel, structlog | Observability | Metrics, traces, logs | Vendor-neutral | Langfuse |
| pytest, ruff, GitHub Actions | QA / CI | Tests, lint, gates | Standard | — |

### Table I: Security measures
| Measure | Threat | Implementation | Tool | Status |
|---|---|---|---|---|
| Argon2id | Cracking | `PasswordHasher()` | argon2-cffi | Implemented |
| Dummy-hash verify | Enumeration | Constant work | — | Implemented |
| Login lockout | Brute force | 5 failures / 15 min per email | Redis | Implemented (lockout DoS risk) |
| JWT access 15 min | Token theft | HS256, type claim | PyJWT | Implemented (default-secret risk) |
| Rotating refresh | Replay | GETDEL, hashed, httpOnly SameSite=Strict | Redis | Implemented |
| RBAC + care-team scope | Unauthorised access | Permission map; SQL scope; 404 masking | FastAPI deps | Implemented |
| Role verification | Escalation | — | — | **Recommended** |
| PHI pseudonymisation | PHI egress | Regex + known names | custom | **Partial** (F5) |
| Upload sniffing | Malicious files | Magic bytes, size | custom | Implemented |
| Rate limits | Abuse | NGINX per-IP + Redis per-user | NGINX, Redis | Implemented |
| Append-only audit | Tampering | DB trigger | Postgres | Implemented |
| TLS | Eavesdropping | — | — | **Recommended** |
| SSE at rest | Disk theft | `S3_SSE` option | S3 | Config (off by default) |
| Security headers | Clickjacking, sniffing | Middleware + NGINX | — | Implemented |
| Non-root containers | Escalation | uid 10001 (backend only) | Docker | Partial |
| Dependency scanning / lockfile | Supply chain | — | — | **Recommended** |
| Prompt-injection defences | Injection | Framing only; no tools | — | Partial / **Recommended** |

### Table J: End-to-end integration
| Component | Input | Processing | Output | Next | Communication |
|---|---|---|---|---|---|
| NGINX | HTTP | Rate limit, route | Proxied request | API / web | HTTP/1.1 keep-alive |
| Upload API | Multipart | Validate, store, enqueue | 202 JSON | Worker | S3 API, SQL, Redis |
| Worker | Job ID | OCR → chunk → embed ∥ extract → insert | Indexed rows | Postgres | HTTP (TEI), SDK (Gemini), SQL |
| Image worker | Job ID | Predict / VLM | Prediction + heatmap | Postgres, S3 | HTTP multipart |
| Chat API | ChatIn | Scope, history, audit | Graph state | LangGraph | In-process |
| LangGraph | State | Nodes | Events + final state | Chat API | Async iterator |
| Chat API | Events | Map to SSE; persist | SSE stream | Browser | text/event-stream |
| Eval | Datasets | Suites | report.json, imaging.json | CI, Quality page, inference | Files, exit code |

### Table K: Performance improvements
| Component | Baseline | Technique | Final | Improvement | Remaining scope |
|---|---|---|---|---|---|
| OCR | Not recorded | Adaptive reading order | 0.907 (one run; rebuild status unknown) | Unknown | Deskew, DPI, models |
| Lexical retrieval | Not recorded | OR query semantics | Not measured | Unknown | Run the suite |
| Chat latency (tier) | Not recorded | No strong tier for auto-context | Not measured | Unknown | Load test |
| Retrieval freshness | Stale cache | Invalidation | Correct | Qualitative | Per-scope versioning |
| Imaging gate | Could validate on noise | `min_positives = 10` | Policy | Qualitative | Bootstrap CIs |

No before/after metric pairs exist in the project materials.

### Table L: Open-source tools
| Tool | Category | Licence | Purpose | Why selected | Main function | Integrated with | Usage status |
|---|---|---|---|---|---|---|---|
| FastAPI | Backend | MIT | API | Async + typing | `APIRouter`, `Depends` | SQLAlchemy, LangGraph | Implemented |
| LangGraph | Agent framework | MIT | Orchestration | Parallel + streaming | `StateGraph`, `astream` | FastAPI, services | Implemented |
| pgvector | Vector DB | PostgreSQL | ANN | One store | `<=>`, HNSW | Postgres, TEI | Implemented |
| PostgreSQL 17 | DB | PostgreSQL | Data + FTS | Mature | `ts_rank_cd`, JSONB | All | Implemented |
| TEI | Model serving | Apache-2.0 | Embed / rerank | Batching | `/embed`, `/rerank` | Worker, retriever | Implemented |
| bge-m3 | Embedding | MIT | Dense vectors | Long context | encoder | TEI | Implemented |
| bge-reranker-v2-m3 | Reranker | Apache-2.0 | Precision | Cross-encoder | scorer | TEI | Implemented |
| PyMuPDF | Document | **AGPL-3.0** | PDF text / render | Exact, fast | `get_text`, `get_pixmap` | RapidOCR | Implemented |
| RapidOCR + ONNX Runtime | OCR | Apache-2.0 / MIT | OCR | CPU-fast | `RapidOCR()(img)` | Chunker | Implemented |
| PyTorch / TorchXRayVision | DL | BSD-3 / Apache-2.0 | CXR | Pretrained | `xrv.models.DenseNet` | Inference API | Implemented |
| OpenCV / pydicom / Pillow | Imaging I/O | Apache / MIT / MIT-CMU | Preprocess | Standard | resize, DICOM read | TorchXRayVision | Implemented |
| arq | Queue | MIT | Jobs | Async, simple | `enqueue_job` | Redis | Implemented |
| Redis 7.4 | Cache / queue | **RSALv2 / SSPLv1** | Queue, cache | Ubiquitous | — | arq, API | Implemented (**not OSI**) |
| SeaweedFS | Storage | Apache-2.0 | S3 | S3 API | — | aioboto3 | Implemented |
| tenacity | Resilience | Apache-2.0 | Retries | — | `AsyncRetrying` | LLM gateway | Implemented |
| structlog | Logging | MIT / Apache | JSON logs | — | `log.info` | All | Implemented |
| Prometheus instrumentator | Metrics | ISC | Metrics | — | `Histogram` | FastAPI | Implemented |
| OpenTelemetry | Tracing | Apache-2.0 | Traces | Vendor-neutral | OTLP exporter | FastAPI | Installed, opt-in |
| Argon2-cffi / PyJWT | Security | MIT | Auth | — | hash, encode | API | Implemented |
| NGINX | Edge | BSD-2 | Gateway | — | `limit_req` | API, web | Implemented |
| Next.js / React | Frontend | MIT | UI | — | App Router | API | Implemented |
| pytest / ruff | Testing | MIT | QA | — | — | CI | Implemented |
| mypy | Testing | MIT | Types | — | — | — | Installed, not in CI |
| RAGAS, DeepEval | Evaluation | Apache-2.0 | RAG metrics | — | — | — | **Potential alternative** |
| NeMo Guardrails | Guardrails | Apache-2.0 | Input/output rails | — | — | — | **Potential alternative** |
| Microsoft Presidio | PHI | MIT | NER de-identification | — | — | — | **Potential alternative** (would fix part of F5) |
| Langfuse | LLM tracing | MIT (core) | Traces, cost | — | — | — | **Potential alternative** |
| Valkey | Cache | BSD-3 | Redis replacement | — | — | — | **Potential alternative** |
| MedCPT | Retriever | Public-domain-style NCBI release (verify) | Biomedical retrieval | — | — | — | **Potential alternative** |
| DVC / MLflow | MLOps | Apache-2.0 | Data / model versioning | — | — | — | **Potential alternative** |

### Table M: Hyperparameters and configuration
| Component | Parameter | Value | Purpose | Effect |
|---|---|---|---|---|
| Chunker | chunk_words / overlap | 280 / 50 | Window size | Larger means more context per chunk and less precision |
| Chunker | min words | 3 | Drop fragments | **Drops short allergy lines (F4)** |
| OCR | MIN_TEXT_CHARS / DPI / conf | 40 / 200 / 0.5 | Fallback, quality | Higher DPI is more accurate and slower |
| Retrieval | retrieval_candidates | 40 | Candidate pool per list | Recall vs rerank cost |
| Retrieval | RRF k | 60 | Rank-fusion damping | Higher flattens the rank differences |
| Retrieval | ef_search | 100 | HNSW recall/latency | Higher recall, slower |
| Index | m / ef_construction | 16 / 64 | HNSW graph | Build time vs recall |
| Rerank | top_n / min_score | 8 / 0.05 | Context size | Fewer means lower latency and risk of missing evidence |
| Caches | embedding / retrieval TTL | 24 h / 10 min | Latency | Staleness handled by invalidation |
| LLM | fast / strong thinking budget | 0 / 1024 | Latency vs depth | Thinking adds TTFT |
| LLM | timeout / max_output_tokens | 45 s / 2048 | Bound cost and latency | — |
| LLM | temperature (extract / judge / reason) | 0.0 / 0.0 / 0.2 | Determinism | — |
| Gateway | retries / backoff | 3 / jitter 0.3–4 s | Transient errors | — |
| Breakers | fail_max / reset | 5 (imaging 3) / 30 s | Fail fast | — |
| Validator | min_score / coverage / max_regenerations | 0.8 / 0.6 / 1 | Acceptance | Stricter means more retries |
| Agents | history_turns | 6 (12 messages) | Context | Tokens vs continuity |
| Inference | BATCH_WINDOW_MS / MAX_BATCH / queue | 8 / 16 / 1024 | Throughput | +8 ms latency for batching |
| Inference | AUROC_GATE | 0.90 | Validated flag | — |
| Workers | max_jobs / job_timeout | 8 / 600 s | Concurrency | — |
| API | rate_limit_per_min | 120 | Abuse | — |
| Auth | access / refresh TTL | 15 min / 7 days | Session security | — |
| Gates | see `thresholds.yaml` | ≥ 0.90 quality; OCR 0.95 | Release control | — |

### Table N: Formula reference
| Formula | Expression | Variables | Where used | Purpose |
|---|---|---|---|---|
| Cosine distance | $1-\frac{q\cdot c}{\lVert q\rVert\lVert c\rVert}$ | q, c vectors | pgvector `<=>` | Dense ranking |
| RRF | $\sum_r \frac{1}{60+\text{rank}_r(d)}$ | ranks per retriever | `hybrid_search` | Fusion |
| Rerank score | $\sigma(z)$ | logit z | TEI | Relevance |
| Op-norm | §7.4 piecewise | $p$, $t_c$ | TorchXRayVision (library) | 0.5 = operating point |
| Grad-CAM | $\mathrm{ReLU}(\sum_k \alpha_k A^k)$, $\alpha_k=\overline{\partial y_c/\partial A^k}$ | activations, gradients | `grad_cam` | Explainability |
| Citation coverage | $\frac{\#\text{cited paragraphs}}{\#\text{paragraphs}}$ | paragraphs > 12 words | `deterministic_checks` | Grounding |
| Pass predicate | §9.4 | coverage, g, invalid citations, unsafe | `validator` | Acceptance |
| Line tolerance | $\max(0.5\cdot\tilde h,4)$ | median box height | `_reading_order` | OCR line grouping |
| Char accuracy | $1-\frac{\sum\text{Lev}}{\sum|t|}$ | edit distance | `suite_ocr` | OCR gate |
| Recall@10 / MRR | §8.2 | rank | `suite_retrieval` | Retrieval gate |
| Micro P/R/F1 | §8.2 | TP, FP, FN | `suite_extraction` | Extraction gate |
| AUROC | $\frac{\sum R_+ - n_+(n_++1)/2}{n_+n_-}$ | ranks | `auroc()` | Imaging gate |
| p95 | 95th percentile (linear) | latencies | `p95()` | Latency gates |
| Backoff | $\min(4,\ 0.3\cdot2^{n}) + \text{jitter}$ | attempt n | tenacity | Retry spacing |
| Fixed-window rate | $\text{count}_{\lfloor t/60\rfloor} \le 120$ | per user | `rate_limit` | Abuse control |

### Table O: Model and agent output reference
| Model / agent | Input | Output type | Output example (shape from code) | Interpretation | Next |
|---|---|---|---|---|---|
| bge-m3 | text | float[1024] | `[0.0123, -0.0441, …]` | Normalised embedding | pgvector |
| Reranker | query, texts | `[{index, score}]` | `[{"index":3,"score":0.91}]` | Relevance in [0, 1] | Hit filter |
| RapidOCR | image | `[[quad, text, conf]]` | `[[[[50,127],…],"Furosemide",0.98]]` | Recognised text | Reading order |
| DenseNet121 | image | findings JSON | `{"label":"Effusion","probability":0.73,"positive":true,"validated":false}` | Above the operating point; unvalidated | `predictions` → imaging node |
| Extraction | text | `ClinicalExtraction` | `{"doc_type":"Discharge Summary","medications":["Furosemide 40 mg twice daily"],…}` | Stated facts only | `documents.entities` |
| Coordinator | query | plan | `{"use_retrieval":true,"strong_model":false,…}` | Route | fan_out |
| Retriever | query | Hit[] | `{"chunk_id":…,"section":"Medications","score":0.97,"rrf":0.031}` | Evidence | reasoning (S#) |
| Reasoning | sources + query | markdown | `"Furosemide 40 mg twice daily [S1] …"` | Cited answer | validator |
| Validator | answer + sources | validation | `{"passed":true,"citation_coverage":1.0,"grounded_score":0.95,…}` | Accept or retry | END / reasoning |
| Eval | datasets | report.json | `{"ocr":{"n":24,"char_accuracy":0.9071}}` | Gate status | CI / Quality page |

---

*Not available in the provided project materials:* measured results for the retrieval, extraction, MedQA, groundedness and imaging suites; any baseline (pre-change) metric; token or cost data; load-test data; Gemini model specifications; whether the API image was rebuilt before the recorded OCR run.
