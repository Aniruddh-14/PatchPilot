import pytest

from billing import apply_discount


def test_apply_discount_twenty_percent() -> None:
    assert apply_discount(200.0, 20.0) == 160.0


def test_apply_discount_zero() -> None:
    assert apply_discount(49.99, 0.0) == 49.99


def test_apply_discount_full() -> None:
    assert apply_discount(80.0, 100.0) == 0.0


def test_apply_discount_rejects_negative_price() -> None:
    with pytest.raises(ValueError):
        apply_discount(-5.0, 10.0)
