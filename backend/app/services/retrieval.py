"""Hybrid retrieval: dense (pgvector HNSW) + lexical (Postgres FTS), fused with Reciprocal Rank
Fusion and then reranked by a cross-encoder.

Why hybrid: dense vectors capture paraphrases ("heart attack" ~ "myocardial infarction"), while
lexical matching catches exact tokens such as drug names, lab codes and dosages, which embeddings
often blur. RRF needs no score calibration between the two. The cross-encoder then gives the
precision@k needed to keep the LLM context small, which keeps latency and hallucination low.
"""

import hashlib
import json
import time
import uuid
from dataclasses import asdict, dataclass

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.redis import get_redis
from app.core.telemetry import STAGE_LATENCY
from app.services import model_clients

RRF_K = 60


@dataclass
class Hit:
    chunk_id: str
    document_id: str
    patient_id: str | None
    filename: str | None
    section: str | None
    page: int | None
    content: str
    rrf: float
    score: float = 0.0


def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"


def _scope_sql(patient_ids: list[uuid.UUID] | None, document_ids: list[uuid.UUID] | None) -> str:
    clauses = []
    if patient_ids is not None:
        # The patient's own records plus the shared knowledge base (patient_id IS NULL).
        clauses.append("(c.patient_id IS NULL OR c.patient_id = ANY(:pids))")
    if document_ids:
        clauses.append("c.document_id = ANY(:dids)")
    return " AND ".join(clauses) or "TRUE"


async def hybrid_search(db: AsyncSession, query: str, patient_ids: list[uuid.UUID] | None,
                        document_ids: list[uuid.UUID] | None = None,
                        k: int | None = None) -> list[Hit]:
    k = k or settings.retrieval_candidates
    qvec = await model_clients.embed_query(query)
    scope = _scope_sql(patient_ids, document_ids)
    sql = text(f"""
        WITH lexq AS (
            -- Match ANY query term and let ts_rank_cd order the results. A natural-language
            -- question ANDed together ("what is the latest HbA1c") almost never matches one chunk,
            -- which would silently turn hybrid search into dense-only search.
            SELECT NULLIF(replace(plainto_tsquery('english', :q)::text, '&', '|'), '')::tsquery AS q
        ),
        vec AS (
            SELECT id, row_number() OVER (ORDER BY dist) AS rnk FROM (
                SELECT c.id, c.embedding <=> CAST(CAST(:qvec AS text) AS vector) AS dist
                FROM chunks c WHERE {scope}
                ORDER BY dist LIMIT :k) v
        ),
        lex AS (
            SELECT id, row_number() OVER (ORDER BY r DESC) AS rnk FROM (
                SELECT c.id, ts_rank_cd(c.tsv, q) AS r
                FROM chunks c, lexq
                WHERE lexq.q IS NOT NULL AND c.tsv @@ lexq.q AND {scope}
                ORDER BY r DESC LIMIT :k) l
        ),
        fused AS (
            SELECT COALESCE(vec.id, lex.id) AS id,
                   COALESCE(1.0 / ({RRF_K} + vec.rnk), 0) + COALESCE(1.0 / ({RRF_K} + lex.rnk), 0) AS rrf
            FROM vec FULL OUTER JOIN lex ON vec.id = lex.id
        )
        SELECT c.id, c.document_id, c.patient_id, d.filename, c.section, c.page, c.content, f.rrf
        FROM fused f
        JOIN chunks c ON c.id = f.id
        JOIN documents d ON d.id = c.document_id
        ORDER BY f.rrf DESC
        LIMIT :k
    """)
    params: dict = {"qvec": _vec_literal(qvec), "q": query, "k": k}
    if patient_ids is not None:
        params["pids"] = patient_ids
    if document_ids:
        params["dids"] = document_ids
    # ef_search trades recall for latency; iterative scans keep recall high under filters (pgvector >= 0.8)
    await db.execute(text("SET LOCAL hnsw.ef_search = 100"))
    await db.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
    rows = (await db.execute(sql, params)).all()
    return [
        Hit(str(r.id), str(r.document_id), str(r.patient_id) if r.patient_id else None, r.filename,
            r.section, r.page, r.content, float(r.rrf))
        for r in rows
    ]


async def retrieve(db: AsyncSession, query: str, patient_ids: list[uuid.UUID] | None,
                   document_ids: list[uuid.UUID] | None = None, top_n: int | None = None) -> list[Hit]:
    """Full pipeline with an exact-match result cache.

    The cache is keyed on the exact query and scope rather than on semantic similarity: in
    medicine, two near-identical questions can need different answers ("dose for child" vs
    "dose for adult").
    """
    top_n = top_n or settings.rerank_top_n
    scope_key = json.dumps([sorted(map(str, patient_ids or [])), sorted(map(str, document_ids or [])),
                            patient_ids is None, top_n])
    key = "ret:" + hashlib.sha256(f"{query.strip().lower()}|{scope_key}".encode()).hexdigest()
    redis = get_redis()
    if cached := await redis.get(key):
        return [Hit(**h) for h in json.loads(cached)]

    t0 = time.perf_counter()
    candidates = await hybrid_search(db, query, patient_ids, document_ids)
    STAGE_LATENCY.labels("hybrid_search").observe(time.perf_counter() - t0)
    if not candidates:
        return []

    t1 = time.perf_counter()
    hits: list[Hit] | None = None
    if settings.rerank_url:  # empty in lite deployments that run no reranker
        try:
            ranked = await model_clients.rerank(query, [f"{h.section or ''}: {h.content}" for h in candidates])
            for idx, score in ranked:
                candidates[idx].score = score
            hits = sorted((h for h in candidates if h.score >= settings.rerank_min_score),
                          key=lambda h: h.score, reverse=True)[:top_n]
        except Exception:
            hits = None
    if hits is None:
        # No reranker, or it is down: fall back to the RRF order.
        hits = candidates[:top_n]
        for h in hits:
            h.score = h.rrf
    STAGE_LATENCY.labels("rerank").observe(time.perf_counter() - t1)

    await redis.set(key, json.dumps([asdict(h) for h in hits]), ex=settings.retrieval_cache_ttl_s)
    return hits


async def invalidate_cache() -> None:
    """Drop cached retrieval results. Call whenever the indexed corpus changes."""
    redis = get_redis()
    async for key in redis.scan_iter(match="ret:*", count=500):
        await redis.delete(key)
