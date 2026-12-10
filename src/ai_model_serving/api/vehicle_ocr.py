from __future__ import annotations

import base64
import binascii

from fastapi import APIRouter, HTTPException

from ai_model_serving.domain.vehicle_ocr import VehicleOcrRequest, VehicleOcrResponse
from ai_model_serving.services.vehicle_ocr_registry import vehicle_ocr_registry

router = APIRouter(prefix="/ocr", tags=["vehicle-ocr"])


def _decode_image(payload: str) -> bytes:
    encoded = payload.split(",", 1)[1] if payload.startswith("data:") and "," in payload else payload
    try:
        image = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=422, detail="image_base64 is not valid base64") from exc
    if not image:
        raise HTTPException(status_code=422, detail="image is empty")
    return image


@router.post("/plate", response_model=VehicleOcrResponse)
def recognize_plate(request: VehicleOcrRequest) -> VehicleOcrResponse:
    return _predict("vehicle_plate", request)


@router.post("/vin", response_model=VehicleOcrResponse)
def recognize_vin(request: VehicleOcrRequest) -> VehicleOcrResponse:
    return _predict("vehicle_vin", request)


def _predict(scene: str, request: VehicleOcrRequest) -> VehicleOcrResponse:
    try:
        pipeline = vehicle_ocr_registry.get(scene)
        if pipeline is None:
            raise HTTPException(status_code=404, detail="Unknown OCR scene")
        return pipeline.predict(scene, _decode_image(request.image_base64), request.request_id)
    except HTTPException:
        raise
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "OCR_RUNTIME_UNAVAILABLE", "message": str(exc), "scene": scene},
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
