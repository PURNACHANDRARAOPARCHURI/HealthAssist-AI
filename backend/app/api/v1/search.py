import uuid

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import accessible_patient_ids, client_ip, ensure_patient_access, rate_limit
from app.db.models import User
from app.db.session import get_db
from app.schemas import SearchHitOut
from app.services.audit import audit
from app.services.retrieval import retrieve

router = APIRouter()


@router.get("", response_model=list[SearchHitOut])
async def search(request: Request, q: str = Query(min_length=2, max_length=500),
                 patient_id: uuid.UUID | None = None, top_n: int = Query(10, le=30),
                 user: User = Depends(rate_limit), db: AsyncSession = Depends(get_db)):
    scope = await accessible_patient_ids(db, user)
    if patient_id:
        await ensure_patient_access(db, user, patient_id)
        scope = [patient_id]
    hits = await retrieve(db, q, scope, top_n=top_n)
    await audit(db, user.id, "search", "chunks", ip=client_ip(request),
                meta={"patient_id": str(patient_id) if patient_id else None, "results": len(hits)})
    return [SearchHitOut(chunk_id=h.chunk_id, document_id=h.document_id, filename=h.filename, section=h.section,
                         page=h.page, content=h.content, score=h.score) for h in hits]
