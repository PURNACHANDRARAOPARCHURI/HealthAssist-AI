"""Text extraction with a fast path and an OCR fallback.

1. Born-digital PDFs: read the embedded text layer with PyMuPDF. It is exact (no recognition
   errors) and takes about 5 ms per page.
2. Scanned pages and photos: render at 200 DPI and run RapidOCR (PP-OCRv4 on ONNX Runtime),
   which takes about 150-400 ms per page on CPU.
"""

from dataclasses import dataclass

import pymupdf as fitz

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
    return _reading_order([(r[0], r[1]) for r in result if float(r[2]) >= 0.5])


def _reading_order(boxes: list[tuple[list, str]]) -> str:
    """Join detected text boxes into lines, top to bottom and left to right.

    A scan is rarely perfectly straight, so boxes on one printed line differ by a few pixels in
    height. Boxes are therefore grouped into a line when their vertical centres are within half
    a text height of each other, instead of bucketing y coordinates into fixed bands (which
    reorders words whenever a line straddles a band boundary).
    """
    items = []
    for quad, text in boxes:
        ys, xs = [pt[1] for pt in quad], [pt[0] for pt in quad]
        items.append(((min(ys) + max(ys)) / 2, min(xs), max(ys) - min(ys), text))
    if not items:
        return ""
    items.sort(key=lambda it: it[0])
    heights = sorted(it[2] for it in items)
    tolerance = max(heights[len(heights) // 2] * 0.5, 4.0)
    lines: list[list[tuple]] = [[items[0]]]
    for it in items[1:]:
        current = lines[-1]
        centre = sum(x[0] for x in current) / len(current)
        if abs(it[0] - centre) <= tolerance:
            current.append(it)
        else:
            lines.append([it])
    return "\n".join(" ".join(it[3] for it in sorted(line, key=lambda it: it[1])) for line in lines)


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
