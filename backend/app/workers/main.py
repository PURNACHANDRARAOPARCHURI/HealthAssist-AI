"""Background workers (arq on Redis). These keep heavy work off the request path:
OCR -> chunking -> embedding -> indexing, clinical extraction, and imaging inference.

Workers scale horizontally and independently of the API: run more replicas, or set
max_jobs higher, when the upload queue depth grows.
"""

import asyncio
import base64
import time
import uuid

from arq.connections import RedisSettings
from google.genai import types
from pydantic import BaseModel
from sqlalchemy import delete, text

from app.core.config import settings
from app.core.logging import configure_logging, log
from app.db.models import Chunk, Document, JobStatus, MedicalImage, Patient, Prediction
from app.db.session import SessionLocal
from app.services import model_clients, storage
from app.services.chunking import chunk_pages
from app.services.extraction import ClinicalExtraction, extract_clinical
from app.services.llm import llm
from app.services.ocr import extract_text
from app.services.phi import Pseudonymizer

INSERT_CHUNK = text("""
    INSERT INTO chunks (id, document_id, patient_id, ord, page, section, content, embedding)
    VALUES (:id, :document_id, :patient_id, :ord, :page, :section, :content,
            CAST(CAST(:embedding AS text) AS vector))
""")


async def _extract(full_text: str, patient_name: str | None) -> ClinicalExtraction:
    pseudo = Pseudonymizer(known_names=[patient_name or ""])
    result = await extract_clinical(pseudo.redact(full_text) if settings.phi_redaction else full_text)
    return ClinicalExtraction.model_validate_json(pseudo.restore(result.model_dump_json()))


async def process_document(ctx, doc_id: str) -> dict:
    t0 = time.perf_counter()
    async with SessionLocal() as db:
        doc = await db.get(Document, uuid.UUID(doc_id))
        if doc is None:
            return {"skipped": True}
        doc.status = JobStatus.processing
        await db.commit()
        patient = await db.get(Patient, doc.patient_id) if doc.patient_id else None
        try:
            data = await storage.get_object(doc.storage_key)
            pages = await asyncio.to_thread(extract_text, data, doc.content_type)
            drafts = chunk_pages(pages, settings.chunk_words, settings.chunk_overlap_words)
            if not drafts:
                raise ValueError("No extractable text found in document")
            full_text = "\n\n".join(p.text for p in pages)

            # Embedding (self-hosted) and extraction (LLM) are independent, so run them concurrently.
            embeddings, extraction = await asyncio.gather(
                model_clients.embed([f"{d.section or ''}: {d.content}" for d in drafts]),
                _extract(full_text, patient.full_name if patient else None),
                return_exceptions=True,
            )
            if isinstance(embeddings, BaseException):
                raise embeddings

            await db.execute(delete(Chunk).where(Chunk.document_id == doc.id))  # idempotent reprocessing
            await db.execute(INSERT_CHUNK, [{
                "id": uuid.uuid4(), "document_id": doc.id, "patient_id": doc.patient_id, "ord": d.ord,
                "page": d.page, "section": d.section, "content": d.content,
                "embedding": "[" + ",".join(f"{v:.6f}" for v in emb) + "]",
            } for d, emb in zip(drafts, embeddings, strict=True)])

            if isinstance(extraction, ClinicalExtraction):
                doc.doc_type, doc.summary = extraction.doc_type, extraction.summary
                doc.entities = extraction.model_dump(exclude={"doc_type", "summary"})
            else:
                log.warning("extraction.failed", doc_id=doc_id, error=str(extraction))
            doc.page_count = len(pages)
            doc.ocr_pages = sum(p.method == "ocr" for p in pages)
            doc.status, doc.error = JobStatus.completed, None
            doc.processing_ms = int((time.perf_counter() - t0) * 1000)
            await db.commit()
            # A new document makes cached retrieval results for this scope stale.
            await _invalidate_retrieval_cache(ctx)
            log.info("document.indexed", doc_id=doc_id, chunks=len(drafts), ms=doc.processing_ms)
            return {"chunks": len(drafts)}
        except Exception as exc:
            await db.rollback()
            doc = await db.get(Document, uuid.UUID(doc_id))
            doc.status, doc.error = JobStatus.failed, str(exc)[:1000]
            await db.commit()
            log.exception("document.failed", doc_id=doc_id)
            raise


async def _invalidate_retrieval_cache(ctx) -> None:
    redis = ctx["redis"]
    async for key in redis.scan_iter(match="ret:*", count=500):
        await redis.delete(key)


class VisionFinding(BaseModel):
    label: str
    confidence: float
    positive: bool


class VisionReport(BaseModel):
    findings: list[VisionFinding]


async def analyze_image(ctx, image_id: str) -> dict:
    async with SessionLocal() as db:
        img = await db.get(MedicalImage, uuid.UUID(image_id))
        if img is None:
            return {"skipped": True}
        img.status = JobStatus.processing
        await db.commit()
        try:
            data = await storage.get_object(img.storage_key)
            t0 = time.perf_counter()
            if img.modality == "CXR":
                res = await model_clients.predict_cxr(data, img.filename, heatmap=True)
                heatmap_key = None
                if res.get("heatmap_png_b64"):
                    heatmap_key = f"heatmaps/{img.patient_id}/{img.id}.png"
                    await storage.put_object(heatmap_key, base64.b64decode(res["heatmap_png_b64"]), "image/png")
                pred = Prediction(image_id=img.id, model_name=res["model"], model_version=res["version"],
                                  findings=res["findings"], heatmap_key=heatmap_key,
                                  latency_ms=res.get("latency_ms", (time.perf_counter() - t0) * 1000))
            elif img.content_type in ("image/png", "image/jpeg"):
                # No validated open model for this modality: use a descriptive VLM, clearly flagged.
                report, model = await llm().generate(
                    [types.Part.from_bytes(data=data, mime_type=img.content_type),
                     f"List visible radiological findings on this {img.modality} image."],
                    system="You are a radiology assistant. Report only visible findings. Be conservative.",
                    schema=VisionReport, strong=True)
                pred = Prediction(image_id=img.id, model_name=model, model_version="vlm",
                                  findings=[{"label": f.label, "probability": f.confidence,
                                             "positive": f.positive, "validated": False}
                                            for f in report.findings],
                                  latency_ms=(time.perf_counter() - t0) * 1000)
            else:
                raise ValueError(f"No model available for {img.modality} in {img.content_type} format")
            db.add(pred)
            img.status, img.error = JobStatus.completed, None
            await db.commit()
            return {"findings": len(pred.findings)}
        except Exception as exc:
            await db.rollback()
            img = await db.get(MedicalImage, uuid.UUID(image_id))
            img.status, img.error = JobStatus.failed, str(exc)[:1000]
            await db.commit()
            log.exception("image.failed", image_id=image_id)
            raise


async def startup(ctx) -> None:
    configure_logging(settings.log_level)


class WorkerSettings:
    functions = [process_document, analyze_image]
    on_startup = startup
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
    max_jobs = 8
    job_timeout = 600
    keep_result = 3600
