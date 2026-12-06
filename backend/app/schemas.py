import uuid
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# --- auth ---------------------------------------------------------------------
class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)
    full_name: str = Field(min_length=1, max_length=200)
    role: Literal["patient", "clinician", "radiologist", "researcher"] = "patient"


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class UserOut(ORM):
    id: uuid.UUID
    email: str
    full_name: str
    role: str
    created_at: datetime


# --- patients -----------------------------------------------------------------
class PatientIn(BaseModel):
    mrn: str = Field(min_length=1, max_length=64)
    full_name: str = Field(min_length=1, max_length=200)
    dob: date | None = None
    sex: Literal["female", "male", "other", "unknown"] | None = None


class PatientOut(ORM):
    id: uuid.UUID
    mrn: str
    full_name: str
    dob: date | None
    sex: str | None
    created_at: datetime


# --- documents / images -------------------------------------------------------
class DocumentOut(ORM):
    id: uuid.UUID
    patient_id: uuid.UUID | None
    filename: str
    content_type: str
    status: str
    page_count: int | None
    ocr_pages: int | None
    doc_type: str | None
    summary: str | None
    entities: dict | None
    error: str | None
    processing_ms: int | None
    created_at: datetime


class PredictionOut(ORM):
    model_name: str
    model_version: str
    findings: list[dict]
    latency_ms: float
    has_heatmap: bool = False


class ImageOut(ORM):
    id: uuid.UUID
    patient_id: uuid.UUID
    filename: str
    modality: str
    status: str
    error: str | None
    created_at: datetime
    prediction: PredictionOut | None = None


# --- chat ---------------------------------------------------------------------
class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: uuid.UUID | None = None
    patient_id: uuid.UUID | None = None
    document_ids: list[uuid.UUID] = Field(default_factory=list, max_length=10)
    image_ids: list[uuid.UUID] = Field(default_factory=list, max_length=5)


class ConversationOut(ORM):
    id: uuid.UUID
    title: str
    patient_id: uuid.UUID | None
    created_at: datetime


class MessageOut(ORM):
    id: uuid.UUID
    role: str
    content: str
    citations: list[dict] | None
    meta: dict[str, Any] | None
    created_at: datetime


class SearchHitOut(BaseModel):
    chunk_id: str
    document_id: str
    filename: str | None
    section: str | None
    page: int | None
    content: str
    score: float


# --- access management --------------------------------------------------------
class EmailIn(BaseModel):
    email: EmailStr


class MemberOut(ORM):
    id: uuid.UUID
    email: str
    full_name: str
    role: str


class AccessOut(BaseModel):
    care_team: list[MemberOut]
    patient_account: MemberOut | None
