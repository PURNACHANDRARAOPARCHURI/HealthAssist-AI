from app.services.chunking import chunk_pages
from app.services.ocr import PageText

NOTE = """DISCHARGE SUMMARY
Chief Complaint: shortness of breath for three days
History of Present Illness:
68 year old with CHF presenting with worsening dyspnea and bilateral leg edema.
Medications:
Furosemide 40 mg PO daily
Lisinopril 10 mg PO daily
Lab Results:
BNP 1250 pg/mL (high). Creatinine 1.4 mg/dL.
Impression: Acute decompensated heart failure.
"""


def test_sections_detected():
    chunks = chunk_pages([PageText(1, NOTE, "text-layer")])
    sections = {c.section for c in chunks}
    assert {"Chief Complaint", "HPI", "Medications", "Labs", "Impression"} <= sections
    meds = next(c for c in chunks if c.section == "Medications")
    assert "Furosemide 40 mg" in meds.content


def test_long_section_windows_with_overlap():
    words = " ".join(f"w{i}" for i in range(1000))
    chunks = chunk_pages([PageText(1, f"Findings:\n{words}", "ocr")], size=200, overlap=50)
    assert len(chunks) > 4
    assert all(len(c.content.split()) <= 200 for c in chunks)
    assert chunks[0].content.split()[-50:] == chunks[1].content.split()[:50]
