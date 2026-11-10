"""Clients for the self-hosted model servers.

* Embeddings: BAAI/bge-m3 (1024-d, 8k context, multilingual) on HuggingFace Text Embeddings
  Inference, which provides dynamic batching and flash attention.
* Reranker: BAAI/bge-reranker-v2-m3, a cross-encoder on TEI.
* Imaging: DenseNet121 (TorchXRayVision) with Grad-CAM, served by our inference service.
"""

import hashlib
import json

import httpx

from app.core.config import settings
from app.core.redis import get_redis
from app.core.resilience import CircuitBreaker

_http: httpx.AsyncClient | None = None
embed_breaker = CircuitBreaker("embeddings")
rerank_breaker = CircuitBreaker("reranker")
imaging_breaker = CircuitBreaker("imaging", fail_max=3)


def http() -> httpx.AsyncClient:
    global _http
    if _http is None:
        _http = httpx.AsyncClient(
            timeout=settings.model_http_timeout_s,
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
        )
    return _http


async def close_http() -> None:
    global _http
    if _http is not None:
        await _http.aclose()
        _http = None


async def embed(texts: list[str], batch: int = 32) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), batch):
        async def _call(part=texts[i : i + batch]):
            r = await http().post(f"{settings.embed_url}/embed",
                                  json={"inputs": part, "normalize": True, "truncate": True})
            r.raise_for_status()
            return r.json()

        out.extend(await embed_breaker.call(_call))
    return out


async def embed_query(text: str) -> list[float]:
    """Query embeddings are cached because repeated questions are common in clinical workflows."""
    key = "emb:" + hashlib.sha256(text.strip().lower().encode()).hexdigest()
    redis = get_redis()
    if cached := await redis.get(key):
        return json.loads(cached)
    vec = (await embed([text]))[0]
    await redis.set(key, json.dumps(vec), ex=86400)
    return vec


async def rerank(query: str, texts: list[str]) -> list[tuple[int, float]]:
    if not texts:
        return []

    async def _call():
        r = await http().post(f"{settings.rerank_url}/rerank",
                              json={"query": query, "texts": texts, "truncate": True})
        r.raise_for_status()
        return r.json()

    data = await rerank_breaker.call(_call)
    return [(d["index"], float(d["score"])) for d in data]


async def predict_cxr(image: bytes, filename: str, heatmap: bool = True) -> dict:
    async def _call():
        r = await http().post(
            f"{settings.imaging_url}/v1/cxr/predict",
            params={"heatmap": str(heatmap).lower()},
            files={"file": (filename, image)},
            timeout=30.0,
        )
        r.raise_for_status()
        return r.json()

    return await imaging_breaker.call(_call)
