from app.agents.nodes import deterministic_checks, fan_out

SOURCES = [
    {"id": "S1", "text": "BNP 1250 pg/mL elevated. Furosemide 40 mg daily."},
    {"id": "I1", "text": "Positive findings: Cardiomegaly: p=0.91 (validated)"},
]


def test_valid_citations_pass():
    ans = ("The patient's BNP is markedly elevated at 1250 pg/mL, consistent with heart failure, "
           "and they are on furosemide 40 mg daily [S1].\n\nImaging suggests cardiomegaly with high "
           "model confidence, which supports the clinical picture described above [I1].")
    r = deterministic_checks(ans, SOURCES)
    assert r["invalid_citations"] == []
    assert r["citation_coverage"] == 1.0
    assert r["ungrounded_numbers"] == []


def test_hallucinated_citation_and_number_flagged():
    ans = "Troponin is 2.3 ng/mL which indicates myocardial injury in this patient right now [S4]."
    r = deterministic_checks(ans, SOURCES)
    assert r["invalid_citations"] == ["S4"]
    assert "2.3" in r["ungrounded_numbers"]


def test_fan_out_parallel_routes():
    plan = {"use_documents": True, "use_retrieval": True, "use_imaging": True}
    assert set(fan_out({"plan": plan})) == {"document_analysis", "retriever", "imaging"}
    assert fan_out({"plan": {k: False for k in plan}}) == ["reasoning"]
