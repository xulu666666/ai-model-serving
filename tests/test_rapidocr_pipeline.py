from types import SimpleNamespace

from ai_model_serving.services.rapidocr_pipeline import RapidOcrVehiclePipeline


def test_lines_maps_rapidocr_output():
    result = SimpleNamespace(
        txts=("ABC123", "VIN12345678901234"),
        scores=(0.91, 0.88),
        boxes=(((0, 0), (20, 0), (20, 10), (0, 10)), ((0, 20), (80, 20), (80, 30), (0, 30))),
    )
    lines = RapidOcrVehiclePipeline._lines(result)
    assert [line.text for line in lines] == ["ABC123", "VIN12345678901234"]
    assert lines[0].confidence == 0.91
    assert lines[1].box is not None


def test_candidate_filter_keeps_vin_near_matches_for_review():
    from ai_model_serving.services.rapidocr_pipeline import TextLine

    candidates = RapidOcrVehiclePipeline._candidates(
        [TextLine("1M8GDM9AXKP042788", 0.95), TextLine("SHORT", 0.99)],
        "vehicle_vin",
    )
    assert [item.text for item in candidates] == ["1M8GDM9AXKP042788"]
