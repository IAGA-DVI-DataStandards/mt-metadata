import pytest
from pydantic import ValidationError

from mt_metadata.processing.prewhitening import Prewhitening, PrewhiteningTypeEnum


def test_prewhitening_defaults():
    prewhitening = Prewhitening()

    assert prewhitening.type == PrewhiteningTypeEnum.first_difference
    assert prewhitening.ar_order == 0
    assert prewhitening.ma_order == 0


def test_prewhitening_accepts_none_string():
    """Test that 'none' string is accepted as an alias for empty string."""
    prewhitening = Prewhitening(type="none")
    assert prewhitening.type == PrewhiteningTypeEnum.none
    assert prewhitening.type.value == ""


def test_prewhitening_accepts_none_case_insensitive():
    """Test that 'none' is case-insensitive."""
    prewhitening = Prewhitening(type="NONE")
    assert prewhitening.type == PrewhiteningTypeEnum.none
    assert prewhitening.type.value == ""


def test_prewhitening_accepts_empty_string():
    """Test backward compatibility with empty string."""
    prewhitening = Prewhitening(type="")
    assert prewhitening.type == PrewhiteningTypeEnum.none
    assert prewhitening.type.value == ""


def test_prewhitening_accepts_arma_orders():
    prewhitening = Prewhitening(
        type=PrewhiteningTypeEnum.arma,
        ar_order=3,
        ma_order=0,
    )

    assert prewhitening.type == PrewhiteningTypeEnum.arma
    assert prewhitening.ar_order == 3
    assert prewhitening.ma_order == 0


@pytest.mark.parametrize("field_name", ["ar_order", "ma_order"])
def test_prewhitening_rejects_negative_orders(field_name):
    with pytest.raises(ValidationError):
        Prewhitening(**{field_name: -1})


def test_prewhitening_rejects_arma_without_ar_order():
    prewhitening = Prewhitening(type=PrewhiteningTypeEnum.arma)
    with pytest.raises(ValueError, match="ar_order"):
        prewhitening.validate_for_processing()


def test_prewhitening_rejects_unsupported_arma_ma_order():
    with pytest.raises(NotImplementedError, match="ma_order"):
        Prewhitening(type=PrewhiteningTypeEnum.arma, ar_order=1, ma_order=1)


def test_prewhitening_accepts_none_string_for_ar_coefficients():
    """Test that 'none' string is accepted for ar_coefficients and returns empty list."""
    prewhitening = Prewhitening(ar_coefficients="none")
    assert prewhitening.ar_coefficients == []


def test_prewhitening_accepts_none_string_for_ma_coefficients():
    """Test that 'none' string is accepted for ma_coefficients and returns empty list."""
    prewhitening = Prewhitening(ma_coefficients="none")
    assert prewhitening.ma_coefficients == []


def test_prewhitening_accepts_none_case_insensitive_for_coefficients():
    """Test that 'none' is case-insensitive for coefficient fields."""
    prewhitening = Prewhitening(ar_coefficients="NONE", ma_coefficients="None")
    assert prewhitening.ar_coefficients == []
    assert prewhitening.ma_coefficients == []


def test_prewhitening_accepts_json_string_for_coefficients():
    """Test that valid JSON strings are still parsed correctly."""
    prewhitening = Prewhitening(ar_coefficients="[0.8, -0.2]", ma_coefficients="[0.1]")
    assert prewhitening.ar_coefficients == [0.8, -0.2]
    assert prewhitening.ma_coefficients == [0.1]


def test_prewhitening_accepts_none_string_for_ar_order():
    """Test that 'none' string is accepted for ar_order and returns 0."""
    prewhitening = Prewhitening(ar_order="none")
    assert prewhitening.ar_order == 0


def test_prewhitening_accepts_none_string_for_ma_order():
    """Test that 'none' string is accepted for ma_order and returns 0."""
    prewhitening = Prewhitening(ma_order="none")
    assert prewhitening.ma_order == 0


def test_prewhitening_accepts_none_case_insensitive_for_orders():
    """Test that 'none' is case-insensitive for order fields."""
    prewhitening = Prewhitening(ar_order="NONE", ma_order="None")
    assert prewhitening.ar_order == 0
    assert prewhitening.ma_order == 0
