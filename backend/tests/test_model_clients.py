import math

from app.services.model_clients import normalize


def test_normalize_returns_unit_vector():
    vec = normalize([3.0, 4.0, 0.0])
    assert vec == [0.6, 0.8, 0.0]
    assert math.isclose(sum(x * x for x in vec), 1.0)


def test_normalize_leaves_zero_vector_finite():
    assert normalize([0.0, 0.0]) == [0.0, 0.0]
