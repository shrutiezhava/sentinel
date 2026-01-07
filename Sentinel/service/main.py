from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import time
import os
import json
from .model_registry import ModelRegistry, InferenceResult
from .metrics import MetricsStore

app = FastAPI(title="Sentinel Inference Service", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    features: List[float] = Field(..., description="Numerical feature vector")
    transaction_id: Optional[str] = Field(default=None, description="Optional transaction id")


class PredictResponse(BaseModel):
    prediction: str
    confidence: float
    model_version: str
    latency_ms: float
    explanation: Dict[str, float]
    shadow_disagreement: bool


class SwitchModelRequest(BaseModel):
    active_version: str
    shadow_version: Optional[str] = None


registry = ModelRegistry(models_dir=os.path.join(os.path.dirname(os.path.dirname(__file__)), "models"),
                         config_path=os.path.join(os.path.dirname(__file__), "config.json"))
metrics = MetricsStore(os.path.join(os.path.dirname(os.path.dirname(__file__)), "evaluation", "metrics.json"),
                       os.path.join(os.path.dirname(os.path.dirname(__file__)), "evaluation", "disagreements.log"))


@app.on_event("startup")
def startup_event():
    registry.load_config()
    registry.load_models()


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if not registry.active_model:
        raise HTTPException(status_code=500, detail="No active model loaded")
    start = time.perf_counter()
    result_active: InferenceResult = registry.active_model.predict(req.features)
    latency_ms = (time.perf_counter() - start) * 1000.0
    shadow_disagreement = False
    if registry.shadow_model:
        shadow_result: InferenceResult = registry.shadow_model.predict(req.features)
        shadow_disagreement = shadow_result.prediction != result_active.prediction
        if shadow_disagreement:
            metrics.log_disagreement(req.transaction_id, registry.active_model.version_id, registry.shadow_model.version_id, result_active, shadow_result)
    metrics.record_latency(registry.active_model.version_id, latency_ms)
    return PredictResponse(
        prediction="fraud" if result_active.prediction == 1 else "normal",
        confidence=result_active.confidence,
        model_version=registry.active_model.version_id,
        latency_ms=latency_ms,
        explanation=result_active.explanation,
        shadow_disagreement=shadow_disagreement,
    )


@app.get("/models")
def list_models():
    items = registry.list_models()
    active = registry.active_model.version_id if registry.active_model else None
    shadow = registry.shadow_model.version_id if registry.shadow_model else None
    # Include latency summary
    latency_summary = metrics.summary_latency()
    return {"models": items, "active": active, "shadow": shadow, "latency": latency_summary}


@app.post("/switch-model")
def switch_model(req: SwitchModelRequest):
    try:
        registry.switch_models(req.active_version, req.shadow_version)
        return {"status": "ok", "active": registry.active_model.version_id,
                "shadow": registry.shadow_model.version_id if registry.shadow_model else None}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
