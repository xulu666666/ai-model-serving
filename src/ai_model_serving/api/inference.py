from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(tags=["inference"])


class InferenceRequest(BaseModel):
    model_name: str = Field(min_length=1)
    model_version: str | None = None
    task: str = Field(min_length=1)
    inputs: dict = Field(default_factory=dict)


class InferenceResponse(BaseModel):
    model_name: str
    model_version: str
    task: str
    outputs: dict


@router.post("/inference", response_model=InferenceResponse)
def inference(request: InferenceRequest) -> InferenceResponse:
    # Deliberately fail closed until a model is registered and a runtime is wired.
    raise HTTPException(status_code=501, detail="Inference runtime is not configured yet")
