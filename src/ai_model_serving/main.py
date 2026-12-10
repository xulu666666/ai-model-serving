from fastapi import FastAPI

from ai_model_serving.api.health import router as health_router
from ai_model_serving.api.inference import router as inference_router

app = FastAPI(title="AI Model Serving", version="0.1.0")
app.include_router(health_router)
app.include_router(inference_router, prefix="/v1")
