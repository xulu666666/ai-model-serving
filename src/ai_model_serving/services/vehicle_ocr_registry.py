from __future__ import annotations

import os
from pathlib import Path

from ai_model_serving.services.rapidocr_pipeline import RapidOcrVehiclePipeline


class VehicleOcrRegistry:
    """Lazily initializes one shared yqtx-text pipeline for plate and VIN."""

    def __init__(self) -> None:
        self._pipeline: RapidOcrVehiclePipeline | None = None

    def get(self, scene: str) -> RapidOcrVehiclePipeline | None:
        if scene not in {"vehicle_plate", "vehicle_vin"}:
            return None
        if self._pipeline is None:
            root = Path(__file__).resolve().parents[3]
            primary = os.getenv("RAPIDOCR_PRIMARY_CONFIG", str(root / "configs/rapidocr.yaml"))
            rec = os.getenv("RAPIDOCR_REC_CONFIG", str(root / "configs/config-plate.yaml"))
            self._pipeline = RapidOcrVehiclePipeline(primary, rec)
        return self._pipeline


vehicle_ocr_registry = VehicleOcrRegistry()
