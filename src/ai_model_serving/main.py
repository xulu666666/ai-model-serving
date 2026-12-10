from fastapi import FastAPI

from ai_model_serving.api.health import router as health_router
from ai_model_serving.api.inference import router as inference_router
from ai_model_serving.api.vehicle_ocr import router as vehicle_ocr_router

app = FastAPI(title="AI Model Serving", version="0.2.0")
app.include_router(health_router)
app.include_router(inference_router, prefix="/v1")
app.include_router(vehicle_ocr_router, prefix="/v1")
