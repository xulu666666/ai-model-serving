from ai_model_serving.domain.vehicle_ocr import (
    normalize_vin,
    vin_check_digit_valid,
)


def test_vin_normalization_preserves_forbidden_glyphs_for_review():
    assert normalize_vin("1m8gdm9axkp042788") == "1M8GDM9AXKP042788"
    assert normalize_vin("1M8GDM9AIOQ042788") == "1M8GDM9AIOQ042788"
    assert vin_check_digit_valid("1M8GDM9AIOQ042788") is None


def test_vin_check_digit_known_example():
    assert vin_check_digit_valid("1M8GDM9AXKP042788") is True


def test_vin_check_digit_requires_seventeen_characters():
    assert vin_check_digit_valid("ABC123") is None
