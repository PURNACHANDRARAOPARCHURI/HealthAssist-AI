from app.services.phi import Pseudonymizer


def test_redact_and_restore_roundtrip():
    p = Pseudonymizer(known_names=["Jane Doe"])
    text = "Jane Doe (MRN: A123456) called from 555-123-4567, email jane@x.org. Doe reports chest pain."
    red = p.redact(text)
    for leaked in ["Jane", "Doe", "A123456", "555-123-4567", "jane@x.org"]:
        assert leaked not in red
    assert "chest pain" in red  # clinical content preserved
    assert p.restore(red) == text


def test_tokens_are_stable():
    p = Pseudonymizer(known_names=["John Smith"])
    a = p.redact("John Smith")
    b = p.redact("john smith")
    assert a == b
