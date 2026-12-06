from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """12-factor configuration. Every value can be overridden by an environment variable."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    env: str = "dev"
    app_name: str = "HealthAssist-AI"
    api_prefix: str = "/api/v1"
    cors_origins: list[str] = ["http://localhost:3000"]
    log_level: str = "INFO"

    # --- Data stores -------------------------------------------------------
    database_url: str = "postgresql+asyncpg://healthassist:healthassist@postgres:5432/healthassist"
    db_pool_size: int = 20
    db_max_overflow: int = 10
    redis_url: str = "redis://redis:6379/0"

    # --- Object storage (S3 / SeaweedFS in dev), encrypted at rest with SSE ------------
    s3_endpoint: str | None = "http://s3:8333"
    s3_access_key: SecretStr = SecretStr("")
    s3_secret_key: SecretStr = SecretStr("")
    s3_bucket: str = "healthassist"
    s3_region: str = "us-east-1"
    s3_sse: str | None = None  # "AES256" or "aws:kms" in production
    # "s3", or "postgres" to keep files in a `blobs` table (small single-service hosts with no object store)
    storage_backend: str = "s3"
    max_upload_mb: int = 50

    # --- Auth ----------------------------------------------------------------
    jwt_secret: SecretStr = SecretStr("change-me-in-production-please-32b+")
    jwt_alg: str = "HS256"
    access_token_ttl_min: int = 15
    refresh_token_ttl_days: int = 7
    cookie_secure: bool = False
    # Optional admin account created by `python -m app.cli bootstrap` (run by the migrate service).
    admin_email: str | None = None
    admin_password: SecretStr | None = None

    # --- LLM (Google Gemini) -------------------------------------------------
    gemini_api_key: SecretStr = SecretStr("")
    gemini_use_vertex: bool = False  # Use Vertex AI (BAA-covered) for real PHI
    gcp_project: str | None = None
    gcp_location: str = "us-central1"
    llm_fast_model: str = "gemini-3.5-flash"
    llm_strong_model: str = "gemini-3.8-flash"
    # Thinking budgets: 0 = no thinking (lowest latency); negative = send no thinking config at all,
    # for models that reject one (Flash-Lite).
    llm_fast_thinking_budget: int = 0
    llm_strong_thinking_budget: int = 1024
    llm_timeout_s: float = 45.0
    # Minimum seconds between background LLM calls (extraction, image description); 0 = no pacing.
    # Useful on free-tier keys with a small per-minute quota, so interactive questions still get through.
    llm_background_min_interval_s: float = 0.0
    llm_max_output_tokens: int = 2048

    # --- Model serving -------------------------------------------------------
    # Lite deployments (no room for self-hosted models) can set EMBED_PROVIDER=gemini, leave RERANK_URL
    # empty (results keep their RRF order) and leave IMAGING_URL empty (X-rays go to the vision model,
    # flagged unvalidated).
    embed_provider: str = "tei"  # "tei" or "gemini"
    gemini_embed_model: str = "gemini-embedding-001"
    embed_url: str = "http://embeddings:80"  # HF TEI: BAAI/bge-m3
    rerank_url: str = "http://reranker:80"  # HF TEI: BAAI/bge-reranker-v2-m3
    imaging_url: str = "http://inference:8001"  # DenseNet121 (TorchXRayVision)
    embed_dim: int = 1024
    model_http_timeout_s: float = 15.0

    # --- RAG -------------------------------------------------------------------
    retrieval_candidates: int = 40
    rerank_top_n: int = 8
    rerank_min_score: float = 0.05
    chunk_words: int = 280
    chunk_overlap_words: int = 50
    retrieval_cache_ttl_s: int = 600

    # --- Agents ----------------------------------------------------------------
    validator_llm_judge: bool = True
    validator_min_score: float = 0.8
    max_regenerations: int = 1
    history_turns: int = 6

    # --- Platform -------------------------------------------------------------
    # Run the arq worker inside the API process (hosts without background workers).
    inline_worker: bool = False
    inline_worker_max_jobs: int = 2
    rate_limit_per_min: int = 120
    phi_redaction: bool = True
    otel_endpoint: str | None = None
    eval_dir: str = "/eval"  # benchmark thresholds and results, shown on the Model quality page


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
