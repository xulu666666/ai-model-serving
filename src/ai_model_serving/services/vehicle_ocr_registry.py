from __future__ import annotations

from ai_model_serving.domain.vehicle_ocr import VehicleOcrPipeline


class VehicleOcrRegistry:
    """In-process registry; model lifecycle management will replace this adapter."""

    def __init__(self) -> None:
        self._pipelines: dict[str, VehicleOcrPipeline] = {}

    def register(self, pipeline: VehicleOcrPipeline) -> None:
        self._pipelines[pipeline.scene] = pipeline

    def get(self, scene: str) -> VehicleOcrPipeline | None:
        return self._pipelines.get(scene)


vehicle_ocr_registry = VehicleOcrRegistry()
