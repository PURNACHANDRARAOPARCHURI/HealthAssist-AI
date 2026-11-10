import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import accessible_patient_ids, client_ip, ensure_patient_access, rate_limit, require
from app.db.models import CareTeam, Document, MedicalImage, Patient, Prediction, Role, User
from app.db.session import get_db
from app.schemas import PatientIn, PatientOut
from app.services.audit import audit

router = APIRouter()


@router.get("", response_model=list[PatientOut])
async def list_patients(q: str | None = None, limit: int = 50, offset: int = 0,
                        user: User = Depends(rate_limit), db: AsyncSession = Depends(get_db)):
    scope = await accessible_patient_ids(db, user)
    stmt = select(Patient).order_by(Patient.created_at.desc()).limit(min(limit, 200)).offset(offset)
    if scope is not None:
        stmt = stmt.where(Patient.id.in_(scope))
    if q:
        stmt = stmt.where(Patient.full_name.ilike(f"%{q}%") | Patient.mrn.ilike(f"%{q}%"))
    return (await db.execute(stmt)).scalars().all()


@router.post("", response_model=PatientOut, status_code=201)
async def create_patient(body: PatientIn, request: Request, user: User = Depends(require("records:write")),
                         db: AsyncSession = Depends(get_db)):
    patient = Patient(**body.model_dump())
    db.add(patient)
    try:
        await db.flush()
    except IntegrityError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, "MRN already exists") from exc
    if user.role != Role.admin:
        db.add(CareTeam(patient_id=patient.id, user_id=user.id))
    await audit(db, user.id, "create", "patient", patient.id, ip=client_ip(request), commit=False)
    await db.commit()
    return patient


@router.get("/{patient_id}", response_model=PatientOut)
async def get_patient(patient_id: uuid.UUID, request: Request, user: User = Depends(rate_limit),
                      db: AsyncSession = Depends(get_db)):
    patient = await ensure_patient_access(db, user, patient_id)
    await audit(db, user.id, "read", "patient", patient_id, ip=client_ip(request))
    return patient


@router.post("/{patient_id}/care-team/{member_id}", status_code=204)
async def add_care_team(patient_id: uuid.UUID, member_id: uuid.UUID, request: Request,
                        user: User = Depends(require("records:write")), db: AsyncSession = Depends(get_db)):
    await ensure_patient_access(db, user, patient_id)
    await db.merge(CareTeam(patient_id=patient_id, user_id=member_id))
    await audit(db, user.id, "grant_access", "patient", patient_id, ip=client_ip(request),
                meta={"member": str(member_id)})


@router.get("/{patient_id}/timeline")
async def timeline(patient_id: uuid.UUID, request: Request, user: User = Depends(rate_limit),
                   db: AsyncSession = Depends(get_db)):
    """Unified clinical timeline of documents and imaging studies, newest first."""
    await ensure_patient_access(db, user, patient_id)
    docs = (await db.execute(select(Document).where(Document.patient_id == patient_id))).scalars().all()
    imgs = (await db.execute(
        select(MedicalImage, Prediction).outerjoin(Prediction, Prediction.image_id == MedicalImage.id)
        .where(MedicalImage.patient_id == patient_id))).all()
    events = [{"kind": "document", "id": str(d.id), "at": d.created_at.isoformat(), "title": d.filename,
               "subtitle": d.doc_type, "status": d.status.value, "summary": d.summary,
               "abnormal": (d.entities or {}).get("abnormal_findings", [])} for d in docs]
    events += [{"kind": "image", "id": str(i.id), "at": i.created_at.isoformat(), "title": i.filename,
                "subtitle": i.modality, "status": i.status.value,
                "positives": [f["label"] for f in (p.findings if p else []) if f.get("positive")]}
               for i, p in imgs]
    await audit(db, user.id, "read", "timeline", patient_id, ip=client_ip(request))
    return sorted(events, key=lambda e: e["at"], reverse=True)
