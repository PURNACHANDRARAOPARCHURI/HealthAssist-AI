import uuid
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import accessible_patient_ids, client_ip, ensure_patient_access, rate_limit, require
from app.api.v1.uploads import read_validated
from app.db.models import JobStatus, MedicalImage, Prediction, User
from app.db.session import get_db
from app.schemas import ImageOut, PredictionOut
from app.services import storage
from app.services.audit import audit
from app.services.queue import enqueue

router = APIRouter()
ALLOWED = {"image/png", "image/jpeg", "application/dicom"}


def _out(img: MedicalImage, pred: Prediction | None) -> ImageOut:
    out = ImageOut.model_validate(img)
    if pred:
        out.prediction = PredictionOut(model_name=pred.model_name, model_version=pred.model_version,
                                       findings=pred.findings, latency_ms=pred.latency_ms,
                                       has_heatmap=bool(pred.heatmap_key))
    return out


@router.post("", response_model=ImageOut, status_code=status.HTTP_202_ACCEPTED)
async def upload_image(request: Request, file: UploadFile = File(...), patient_id: uuid.UUID = Form(...),
                       modality: Literal["CXR", "CT", "MRI"] = Form("CXR"),
                       user: User = Depends(require("images:upload")), db: AsyncSession = Depends(get_db)):
    await ensure_patient_access(db, user, patient_id)
    data, ctype, _ = await read_validated(file, ALLOWED)
    img_id = uuid.uuid4()
    key = f"images/{patient_id}/{img_id}"
    await storage.put_object(key, data, ctype)
    img = MedicalImage(id=img_id, patient_id=patient_id, uploaded_by=user.id, filename=file.filename or "image",
                       content_type=ctype, storage_key=key, modality=modality, status=JobStatus.queued)
    db.add(img)
    await audit(db, user.id, "upload", "image", img_id, ip=client_ip(request), commit=False)
    await db.commit()
    await enqueue("analyze_image", str(img_id), job_id=f"img:{img_id}")
    return _out(img, None)


@router.get("", response_model=list[ImageOut])
async def list_images(patient_id: uuid.UUID | None = None, user: User = Depends(rate_limit),
                      db: AsyncSession = Depends(get_db)):
    scope = await accessible_patient_ids(db, user)
    stmt = (select(MedicalImage, Prediction).outerjoin(Prediction, Prediction.image_id == MedicalImage.id)
            .order_by(MedicalImage.created_at.desc()).limit(100))
    if scope is not None:
        stmt = stmt.where(MedicalImage.patient_id.in_(scope))
    if patient_id:
        stmt = stmt.where(MedicalImage.patient_id == patient_id)
    return [_out(i, p) for i, p in (await db.execute(stmt)).all()]


async def _load(db: AsyncSession, user: User, image_id: uuid.UUID) -> tuple[MedicalImage, Prediction | None]:
    row = (await db.execute(select(MedicalImage, Prediction)
                            .outerjoin(Prediction, Prediction.image_id == MedicalImage.id)
                            .where(MedicalImage.id == image_id))).first()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Image not found")
    await ensure_patient_access(db, user, row[0].patient_id)
    return row[0], row[1]


@router.get("/{image_id}", response_model=ImageOut)
async def get_image(image_id: uuid.UUID, request: Request, user: User = Depends(rate_limit),
                    db: AsyncSession = Depends(get_db)):
    img, pred = await _load(db, user, image_id)
    await audit(db, user.id, "read", "image", image_id, ip=client_ip(request))
    return _out(img, pred)


@router.get("/{image_id}/file")
async def image_file(image_id: uuid.UUID, user: User = Depends(rate_limit), db: AsyncSession = Depends(get_db)):
    img, _ = await _load(db, user, image_id)
    return StreamingResponse(storage.stream_object(img.storage_key), media_type=img.content_type,
                             headers={"Cache-Control": "private, no-store"})


@router.get("/{image_id}/heatmap")
async def heatmap(image_id: uuid.UUID, user: User = Depends(rate_limit), db: AsyncSession = Depends(get_db)):
    _, pred = await _load(db, user, image_id)
    if not pred or not pred.heatmap_key:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No heatmap")
    return StreamingResponse(storage.stream_object(pred.heatmap_key), media_type="image/png",
                             headers={"Cache-Control": "private, no-store"})
