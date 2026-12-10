from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ai_model_serving.domain.vehicle_ocr import (
    OcrCandidate,
    VehicleOcrResponse,
    normalize_plate,
    normalize_vin,
    vin_check_digit_valid,
)


@dataclass
class TextLine:
    text: str
    confidence: float
    box: Any = None


class RapidOcrVehiclePipeline:
    """Shared yqtx-text two-pass OCR. No dedicated plate/VIN recognition models."""

    def __init__(self, primary_config: str, rec_config: str) -> None:
        try:
            from rapidocr import RapidOCR
        except ImportError as exc:
            raise RuntimeError(
                "Install vehicle OCR dependencies: pip install -e '.[vehicle-ocr]'"
            ) from exc
        self._primary = RapidOCR(config_path=primary_config)
        self._rec_only = RapidOCR(config_path=rec_config)
        self.model_versions = {
            "public_model": "yqtx-text",
            "first_read": "RapidOCR ONNX / PP-OCRv6 small det+rec / PP-OCRv4 mobile cls",
            "targeted_reread": "RapidOCR ONNX / PP-OCRv4 mobile rec / config-plate.yaml",
        }

    @staticmethod
    def _decode(image_bytes: bytes):
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("opencv-python-headless and numpy are required") from exc
        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Unable to decode image bytes")
        return image

    @staticmethod
    def _lines(result: Any) -> list[TextLine]:
        if result is None:
            return []
        texts = getattr(result, "txts", None) or ()
        scores = getattr(result, "scores", None) or ()
        boxes = getattr(result, "boxes", None)
        lines = []
        for i, text in enumerate(texts):
            if text and str(text).strip():
                score = float(scores[i]) if i < len(scores) else 0.0
                box = boxes[i] if boxes is not None and i < len(boxes) else None
                lines.append(TextLine(str(text).strip(), score, box))
        return lines

    @staticmethod
    def _rectify(image: Any, box: Any):
        if box is None:
            return image
        import cv2
        import numpy as np
        points = np.asarray(box, dtype=np.float32).reshape(4, 2)
        width = max(int(np.linalg.norm(points[1] - points[0])),
                    int(np.linalg.norm(points[2] - points[3])))
        height = max(int(np.linalg.norm(points[3] - points[0])),
                     int(np.linalg.norm(points[2] - points[1])))
        if width < 2 or height < 2:
            return image
        target = np.array([[0, 0], [width - 1, 0],
                           [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(points, target)
        return cv2.warpPerspective(image, matrix, (width, height))

    def _read(self, image: Any, use_det: bool) -> list[TextLine]:
        engine = self._primary if use_det else self._rec_only
        result = engine(image, use_det=use_det, use_cls=True, use_rec=True)
        return self._lines(result)

    @staticmethod
    def _candidates(lines: list[TextLine], scene: str) -> list[OcrCandidate]:
        result = []
        for line in lines:
            value = normalize_vin(line.text) if scene == "vehicle_vin" else normalize_plate(line.text)
            if value and (scene != "vehicle_vin" or len(value) >= 10):
                result.append(OcrCandidate(text=value, confidence=max(0.0, min(1.0, line.confidence))))
        return result

    def predict(self, scene: str, image_bytes: bytes, request_id: str | None = None) -> VehicleOcrResponse:
        image = self._decode(image_bytes)
        first = self._read(image, use_det=True)
        reread = []
        # Reuse first-pass text boxes; second pass is explicitly rec-only, no second detector.
        for line in first:
            if line.box is not None:
                reread.extend(self._read(self._rectify(image, line.box), use_det=False))
        candidates = self._candidates(first, scene) + self._candidates(reread, scene)
        candidates.sort(key=lambda x: x.confidence, reverse=True)

        if scene == "vehicle_vin":
            exact = [x for x in candidates if len(x.text) == 17]
            best = (exact or candidates or [OcrCandidate(text="", confidence=0.0)])[0]
            check_digit = vin_check_digit_valid(best.text)
            validation = {
                "length_valid": len(best.text) == 17,
                "check_digit_valid": check_digit,
                "excluded_characters_absent": not any(c in best.text for c in "IOQ"),
                "review_recommended": len(best.text) != 17 or check_digit is False or best.confidence < 0.90,
            }
        else:
            plate_re = re.compile(r"^[\u4e00-\u9fff][A-Z][A-Z0-9]{5,6}$")
            exact = [x for x in candidates if plate_re.fullmatch(x.text)]
            best = (exact or candidates or [OcrCandidate(text="", confidence=0.0)])[0]
            valid = bool(plate_re.fullmatch(best.text))
            validation = {"format_candidate": valid, "review_recommended": not valid or best.confidence < 0.90}

        unique = {}
        for item in candidates:
            if item.text not in unique or item.confidence > unique[item.text].confidence:
                unique[item.text] = item
        top = sorted(unique.values(), key=lambda x: x.confidence, reverse=True)[:5]
        if top and not any(x.text == best.text for x in top):
            best = top[0]
        return VehicleOcrResponse(
            scene=scene, value=best.text, confidence=best.confidence, candidates=top,
            validation=validation, model_versions=self.model_versions, request_id=request_id
        )
