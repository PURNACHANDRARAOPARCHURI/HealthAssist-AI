"""Section-aware chunking for clinical documents.

Clinical notes follow conventional sections (HPI, Medications, Impression...). Splitting on
those boundaries and tagging each chunk with its section improves retrieval precision far more
than naive fixed-size windows, because queries such as "current medications" map onto sections.
"""

import re
from dataclasses import dataclass

from app.services.ocr import PageText

SECTIONS = {
    "chief complaint": "Chief Complaint",
    "history of present illness": "HPI",
    "hpi": "HPI",
    "past medical history": "Past Medical History",
    "pmh": "Past Medical History",
    "medications": "Medications",
    "medication": "Medications",
    "current medications": "Medications",
    "allergies": "Allergies",
    "family history": "Family History",
    "social history": "Social History",
    "review of systems": "Review of Systems",
    "physical exam": "Physical Exam",
    "physical examination": "Physical Exam",
    "vitals": "Vitals",
    "vital signs": "Vitals",
    "laboratory": "Labs",
    "laboratory results": "Labs",
    "lab results": "Labs",
    "labs": "Labs",
    "imaging": "Imaging",
    "findings": "Findings",
    "impression": "Impression",
    "assessment": "Assessment",
    "assessment and plan": "Assessment & Plan",
    "plan": "Plan",
    "diagnosis": "Diagnosis",
    "diagnoses": "Diagnosis",
    "discharge diagnosis": "Diagnosis",
    "recommendations": "Recommendations",
    "procedures": "Procedures",
}
_HEADER = re.compile(r"^\s*([A-Za-z][A-Za-z &/]{1,40}?)\s*:\s*(.*)$")


@dataclass
class ChunkDraft:
    ord: int
    page: int
    section: str | None
    content: str


def _clean(text: str) -> str:
    text = text.replace("­", "").replace("\x0c", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate line breaks
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _detect_header(line: str) -> tuple[str, str] | None:
    stripped = line.strip().rstrip(":").lower()
    if stripped in SECTIONS:
        return SECTIONS[stripped], ""
    m = _HEADER.match(line)
    if m and m.group(1).strip().lower() in SECTIONS:
        return SECTIONS[m.group(1).strip().lower()], m.group(2)
    return None


def _window(words: list[str], size: int, overlap: int) -> list[str]:
    if len(words) <= size:
        return [" ".join(words)]
    out, step = [], max(1, size - overlap)
    for start in range(0, len(words), step):
        out.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return out


def chunk_pages(pages: list[PageText], size: int = 280, overlap: int = 50) -> list[ChunkDraft]:
    segments: list[tuple[int, str | None, list[str]]] = []
    section: str | None = None
    for p in pages:
        buf: list[str] = []
        for line in _clean(p.text).splitlines():
            hit = _detect_header(line)
            if hit:
                if buf:
                    segments.append((p.page, section, buf))
                section, rest = hit
                buf = [rest] if rest else []
            else:
                buf.append(line)
        if buf:
            segments.append((p.page, section, buf))

    drafts: list[ChunkDraft] = []
    for page, sec, lines in segments:
        words = " ".join(lines).split()
        if len(words) < 3:
            continue
        for piece in _window(words, size, overlap):
            drafts.append(ChunkDraft(len(drafts), page, sec, piece))
    return drafts
