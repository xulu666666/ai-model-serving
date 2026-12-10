from __future__ import annotations

import re
from typing import Any, Protocol

from pydantic import BaseModel, Field


class VehicleOcrRequest(BaseModel):
    image_base64: str = Field(min_length=32, description="Base64 encoded image; data URL prefix is accepted")
    request_id: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)


class OcrCandidate(BaseModel):
    text: str
    confidence: float = Field(ge=0.0, le=1.0)


class VehicleOcrResponse(BaseModel):
    scene: str
    value: str
    confidence: float = Field(ge=0.0, le=1.0)
    candidates: list[OcrCandidate] = Field(default_factory=list)
    validation: dict[str, Any] = Field(default_factory=dict)
    model_versions: dict[str, str] = Field(default_factory=dict)
    request_id: str | None = None


class Detector(Protocol):
    def detect(self, image: Any) -> list[dict[str, Any]]: ...


class Recognizer(Protocol):
    def recognize(self, image: Any) -> list[OcrCandidate]: ...


def normalize_plate(value: str) -> str:
    """Normalize common OCR noise without guessing missing characters."""
    value = re.sub(r"[^0-9A-Z\u4e00-\u9fff]", "", value.upper())
    return value


def normalize_vin(value: str) -> str:
    """VINs use 17 characters and exclude I, O and Q."""
    return re.sub(r"[^0-9A-HJ-NPR-Z]", "", value.upper())


def vin_check_digit_valid(vin: str) -> bool | None:
    """Return None for non-17-character VINs or unsupported characters."""
    vin = normalize_vin(vin)
    if len(vin) != 17:
        return None
    transliteration = {
        **{str(i): i for i in range(10)},
        **dict(zip("ABCDEFGH", range(1, 9))),
        **dict(zip("JKLMN", range(1, 6))),
        **dict(zip("PR", range(7, 9))),
        "S": 2, "T": 3, "U": 4, "V": 5, "W": 6, "X": 7, "Y": 8, "Z": 9,
    }
    weights = (8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2)
    try:
        total = sum(transliteration[ch] * weight for ch, weight in zip(vin, weights))
    except KeyError:
        return None
    remainder = total % 11
    expected = "X" if remainder == 10 else str(remainder)
    return vin[8] == expected


class VehicleOcrPipeline:
    """Orchestrates scene-specific detection, crop/rectification and recognition.

    Concrete detector/recognizer adapters are injected after model artifacts are
    registered. This keeps model-specific tensor details out of HTTP routes.
    """

    def __init__(
        self,
        scene: str,
        detector: Detector,
        recognizer: Recognizer,
        model_versions: dict[str, str] | None = None,
    ) -> None:
        self.scene = scene
        self.detector = detector
        self.recognizer = recognizer
        self.model_versions = model_versions or {}

    def predict(self, image: Any, request_id: str | None = None) -> VehicleOcrResponse:
        regions = self.detector.detect(image)
        if not regions:
            return VehicleOcrResponse(
                scene=self.scene, value="", confidence=0.0,
                validation={"status": "no_region_detected"}, request_id=request_id,
                model_versions=self.model_versions,
            )
        # The detector adapter returns rectified crops in each region's "crop" field.
        candidates: list[OcrCandidate] = []
        for region in regions:
            crop = region.get("crop")
            if crop is not None:
                candidates.extend(self.recognizer.recognize(crop))
        candidates.sort(key=lambda item: item.confidence, reverse=True)
        best = candidates[0] if candidates else OcrCandidate(text="", confidence=0.0)
        if self.scene == "vehicle_vin":
            value = normalize_vin(best.text)
            validation = {
                "length_valid": len(value) == 17,
                "check_digit_valid": vin_check_digit_valid(value),
                "excluded_characters_absent": not any(ch in value for ch in "IOQ"),
            }
        else:
            value = normalize_plate(best.text)
            validation = {"format_candidate": bool(value), "review_recommended": best.confidence < 0.90}
        return VehicleOcrResponse(
            scene=self.scene, value=value, confidence=best.confidence,
            candidates=candidates[:5], validation=validation,
            model_versions=self.model_versions, request_id=request_id,
        )
