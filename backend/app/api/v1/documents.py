import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import (
    accessible_patient_ids,
    client_ip,
    ensure_patient_access,
    patient_scope_filter,
    rate_limit,
)
from app.api.v1.uploads import read_validated
from app.core.logging import log
from app.core.security import has_permission
from app.db.models import Document, JobStatus, Role, User
from app.db.session import get_db
from app.schemas import DocumentOut
from app.services import storage
from app.services.audit import audit
from app.services.queue import enqueue
from app.services.retrieval import invalidate_cache

router = APIRouter()
ALLOWED = {"application/pdf", "image/png", "image/jpeg", "image/tiff", "text/plain"}


@router.post("", response_model=DocumentOut, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(request: Request, file: UploadFile = File(...),
                          patient_id: uuid.UUID | None = Form(default=None),
                          user: User = Depends(rate_limit), db: AsyncSession = Depends(get_db)):
    """Accept, persist and enqueue the upload. OCR, embedding and extraction run asynchronously
    in workers, so this endpoint returns in milliseconds regardless of document size."""
    if patient_id is None:
        if user.role != Role.admin:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Only admins can add to the knowledge base")
    else:
        if not (has_permission(user.role.value, "documents:upload")
                or has_permission(user.role.value, "documents:upload_own")):
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Not allowed to upload documents")
        await ensure_patient_access(db, user, patient_id)

    data, ctype, sha = await read_validated(file, ALLOWED)
    existing = (await db.execute(select(Document).where(
        Document.sha256 == sha,
        Document.patient_id.is_(None) if patient_id is None else Document.patient_id == patient_id,
    ))).scalar_one_or_none()
    if existing:
        return existing  # idempotent: same bytes for the same patient produce the same document

    doc_id = uuid.uuid4()
    key = f"documents/{patient_id or 'kb'}/{doc_id}"
    await storage.put_object(key, data, ctype)
    doc = Document(id=doc_id, patient_id=patient_id, uploaded_by=user.id, filename=file.filename or "upload",
                   content_type=ctype, storage_key=key, sha256=sha, status=JobStatus.queued)
    db.add(doc)
    await audit(db, user.id, "upload", "document", doc_id, ip=client_ip(request), commit=False)
    await db.commit()
    await enqueue("process_document", str(doc_id), job_id=f"doc:{doc_id}")
    return doc


@router.get("", response_model=list[DocumentOut])
async def list_documents(patient_id: uuid.UUID | None = None, kb: bool = False, limit: int = 50,
                         user: User = Depends(rate_limit), db: AsyncSession = Depends(get_db)):
    """`kb=true` lists only the shared knowledge base (documents that belong to no patient)."""
    scope = await accessible_patient_ids(db, user)
    stmt = (select(Document).where(patient_scope_filter(Document.patient_id, scope, include_kb=True))
            .order_by(Document.created_at.desc()).limit(min(limit, 200)))
    if kb:
        stmt = stmt.where(Document.patient_id.is_(None))
    elif patient_id:
        await ensure_patient_access(db, user, patient_id)
        stmt = stmt.where(Document.patient_id == patient_id)
    return (await db.execute(stmt)).scalars().all()


async def _get_doc(db: AsyncSession, user: User, doc_id: uuid.UUID) -> Document:
    doc = await db.get(Document, doc_id)
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    if doc.patient_id is not None:
        await ensure_patient_access(db, user, doc.patient_id)
    return doc


@router.get("/{doc_id}", response_model=DocumentOut)
async def get_document(doc_id: uuid.UUID, request: Request, user: User = Depends(rate_limit),
                       db: AsyncSession = Depends(get_db)):
    doc = await _get_doc(db, user, doc_id)
    await audit(db, user.id, "read", "document", doc_id, ip=client_ip(request))
    return doc


@router.get("/{doc_id}/file")
async def download_document(doc_id: uuid.UUID, request: Request, user: User = Depends(rate_limit),
                            db: AsyncSession = Depends(get_db)):
    doc = await _get_doc(db, user, doc_id)
    await audit(db, user.id, "download", "document", doc_id, ip=client_ip(request))
    return StreamingResponse(storage.stream_object(doc.storage_key), media_type=doc.content_type,
                             headers={"Content-Disposition": f'inline; filename="{doc.filename}"',
                                      "Cache-Control": "private, no-store"})


def _ensure_can_modify(user: User, doc: Document) -> None:
    if doc.patient_id is None:
        if user.role != Role.admin:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Only admins can change the knowledge base")
    elif not (has_permission(user.role.value, "records:write") or doc.uploaded_by == user.id):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Not allowed to change this document")


@router.delete("/{doc_id}", status_code=204)
async def delete_document(doc_id: uuid.UUID, request: Request, user: User = Depends(rate_limit),
                          db: AsyncSession = Depends(get_db)):
    """Remove a document, its index entries (chunks cascade) and the stored file."""
    doc = await _get_doc(db, user, doc_id)
    _ensure_can_modify(user, doc)
    key = doc.storage_key
    await db.delete(doc)
    await audit(db, user.id, "delete", "document", doc_id, ip=client_ip(request),
                meta={"filename": doc.filename}, commit=False)
    await db.commit()
    await invalidate_cache()
    try:
        await storage.delete_object(key)
    except Exception as exc:  # the record is gone; an orphaned object is only a storage leak
        log.warning("document.delete_object_failed", key=key, error=str(exc))


@router.post("/{doc_id}/reprocess", status_code=202)
async def reprocess(doc_id: uuid.UUID, user: User = Depends(rate_limit), db: AsyncSession = Depends(get_db)):
    doc = await _get_doc(db, user, doc_id)
    _ensure_can_modify(user, doc)
    doc.status, doc.error = JobStatus.queued, None
    await db.commit()
    await enqueue("process_document", str(doc_id), job_id=f"doc:{doc_id}:{uuid.uuid4().hex[:6]}")
    return {"status": "queued"}
