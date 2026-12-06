"""Clinical entity extraction and summarisation. Runs once at ingestion time, off the request
path, so the cost is paid per document rather than per question."""

from typing import Literal

from pydantic import BaseModel, Field

from app.services.llm import llm


class LabResult(BaseModel):
    name: str
    value: str
    unit: str = ""
    reference_range: str = ""
    flag: Literal["high", "low", "normal", "critical", "unknown"] = "unknown"


class ClinicalExtraction(BaseModel):
    doc_type: str = Field(description="e.g. Discharge Summary, Lab Report, Radiology Report, Prescription")
    summary: str = Field(description="3-5 sentence clinical summary")
    conditions: list[str] = []
    medications: list[str] = Field(default=[], description="drug name with dose/frequency if present")
    allergies: list[str] = []
    procedures: list[str] = []
    labs: list[LabResult] = []
    abnormal_findings: list[str] = []


SYSTEM = (
    "You are a clinical information extraction engine. Extract ONLY facts stated in the document; "
    "never infer or invent. Normalise drug and condition names to standard clinical terminology. "
    "Flag a lab as high/low/critical only if the document states it or a reference range shows it."
)


async def extract_clinical(text: str) -> ClinicalExtraction:
    parsed, _ = await llm().generate(
        f"DOCUMENT:\n{text[:60000]}", system=SYSTEM, schema=ClinicalExtraction, temperature=0.0,
        max_tokens=4096, background=True,
    )
    return parsed
