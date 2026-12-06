from app.services.ocr import _reading_order


def _box(x: float, y: float, w: float = 100, h: float = 24) -> list[list[float]]:
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def test_skewed_line_keeps_left_to_right_order():
    # One printed line on a slightly rotated scan: the right-hand box sits a few pixels higher.
    boxes = [(_box(400, 118), "40 mg twice daily"), (_box(50, 127), "Furosemide"),
             (_box(50, 160), "Metoprolol"), (_box(400, 152), "50 mg daily")]
    assert _reading_order(boxes) == "Furosemide 40 mg twice daily\nMetoprolol 50 mg daily"


def test_section_header_stays_on_its_own_line():
    boxes = [(_box(50, 40), "Medications:"), (_box(50, 80), "Aspirin 81 mg daily")]
    assert _reading_order(boxes).splitlines() == ["Medications:", "Aspirin 81 mg daily"]


def test_empty():
    assert _reading_order([]) == ""
