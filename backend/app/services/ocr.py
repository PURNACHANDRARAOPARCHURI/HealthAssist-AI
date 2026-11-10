"""Text extraction with a fast path and an OCR fallback.

1. Born-digital PDFs: read the embedded text layer with PyMuPDF. It is exact (no recognition
   errors) and takes about 5 ms per page.
2. Scanned pages and photos: render at 200 DPI and run RapidOCR (PP-OCRv4 on ONNX Runtime),
   which takes about 150-400 ms per page on CPU.
"""

from dataclasses import dataclass

import fitz  # PyMuPDF

MIN_TEXT_CHARS = 40
_engine = None


@dataclass
class PageText:
    page: int
    text: str
    method: str  # "text-layer" | "ocr"


def _ocr_engine():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _engine = RapidOCR()
    return _engine


def ocr_image_bytes(data: bytes) -> str:
    result, _ = _ocr_engine()(data)
    if not result:
        return ""
    # result: [[box, text, score], ...] -> sort top-to-bottom, then left-to-right
    lines = sorted(result, key=lambda r: (round(r[0][0][1] / 12), r[0][0][0]))
    return "\n".join(r[1] for r in lines if float(r[2]) >= 0.5)


def extract_text(data: bytes, content_type: str) -> list[PageText]:
    if content_type == "application/pdf":
        pages: list[PageText] = []
        with fitz.open(stream=data, filetype="pdf") as doc:
            for i, page in enumerate(doc, start=1):
                text = page.get_text("text")
                if len(text.strip()) >= MIN_TEXT_CHARS:
                    pages.append(PageText(i, text, "text-layer"))
                else:
                    png = page.get_pixmap(dpi=200).tobytes("png")
                    pages.append(PageText(i, ocr_image_bytes(png), "ocr"))
        return pages
    if content_type.startswith("image/"):
        return [PageText(1, ocr_image_bytes(data), "ocr")]
    if content_type.startswith("text/"):
        return [PageText(1, data.decode("utf-8", errors="replace"), "text-layer")]
    raise ValueError(f"unsupported content type {content_type}")
