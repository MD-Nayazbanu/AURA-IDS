
import re
import time
from collections import Counter, deque
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, create_model

from ml.inference import predict_flows, selected_features
from backend.app.unknown_api import router as unknown_router
from backend.app.drift_api import router as drift_router
from backend.app.drift_api import update_drift_state
from backend.app.adaptive_api import router as adaptive_router
from backend.app.evaluation_api import router as evaluation_router
from backend.app.sensor_manager import sensor_manager

app = FastAPI(
    title="AURA-IDS",
    description="Adaptive, Unknown-aware and Resource-efficient Intrusion Detection System",
    version="1.0.0"
)
app.include_router(unknown_router)
app.include_router(drift_router)
app.include_router(adaptive_router)
app.include_router(evaluation_router)
STATIC_DIR = Path(__file__).resolve().parent / "static"

# Dashboard event storage
recent_predictions = deque(maxlen=100)
recent_attacks = deque(maxlen=100)
prediction_totals = Counter()
total_flows_processed = 0
last_event_time = None


# Create a documented input model using the exact training feature names.
flow_fields = {}

for feature in selected_features:
    safe_name = re.sub(r"\W+", "_", feature).strip("_").lower()

    if safe_name[0].isdigit():
        safe_name = f"feature_{safe_name}"

    flow_fields[safe_name] = (
        FiniteFloat,
        Field(
            alias=feature,
            description=f"Numeric CICIDS2017 feature: {feature}"
        )
    )


FlowInput = create_model(
    "FlowInput",
    __config__=ConfigDict(extra="forbid"),
    **flow_fields
)


class PredictionRequest(BaseModel):
    flows: list[FlowInput] = Field(
        min_length=1,
        max_length=1000,
        description="Flow records containing all 30 selected model features"
    )


class PredictionItem(BaseModel):
    flow_index: int
    predicted_class: str
    confidence: float
    decision: str


class PredictionResponse(BaseModel):
    total_flows: int
    prediction_counts: dict[str, int]
    predictions: list[PredictionItem]


class EventRequest(BaseModel):
    predictions: list[PredictionItem]
    flow_keys: list[str]
    drift_status: dict = Field(default_factory=dict)
    drift_alerts: list[dict] = Field(default_factory=list)


@app.get("/")
def home():
    return {
        "project": "AURA-IDS",
        "message": "AURA-IDS backend is running!",
        "status": "active",
        "dashboard": "/dashboard"
    }


@app.get("/dashboard")
def dashboard():
    dashboard_file = STATIC_DIR / "index.html"

    if not dashboard_file.exists():
        raise HTTPException(
            status_code=404,
            detail="Dashboard file not found"
        )

    return FileResponse(dashboard_file)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "AURA-IDS Backend",
        "ml_model": "loaded",
        "selected_features": len(selected_features)
    }

@app.get("/api/sensor/status")
def sensor_status():
    return sensor_manager.status()


@app.post("/api/sensor/start")
def start_sensor():
    try:
        return sensor_manager.start()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc)
        ) from exc


@app.post("/api/sensor/stop")
def stop_sensor():
    try:
        return sensor_manager.stop()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc)
        ) from exc
@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):

    try:
        records = [
            flow.model_dump(by_alias=True)
            for flow in request.flows
        ]

        dataframe = pd.DataFrame(records)
        results = predict_flows(dataframe)

    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc)
        ) from exc

    counts = Counter(
        result["predicted_class"]
        for result in results
    )

    return {
        "total_flows": len(results),
        "prediction_counts": dict(counts),
        "predictions": [
            {
                "flow_index": index,
                **result
            }
            for index, result in enumerate(results)
        ]
    }


@app.post("/events")
def receive_events(request: EventRequest):
    global total_flows_processed, last_event_time

    if len(request.predictions) != len(request.flow_keys):
        raise HTTPException(
            status_code=422,
            detail="Predictions and flow keys must have matching lengths"
        )

    update_drift_state(
        request.drift_status,
        request.drift_alerts
    )

    for prediction, flow_key in zip(
        request.predictions,
        request.flow_keys
    ):
        item = {
            "flow_key": flow_key,
            **prediction.model_dump()
        }

        recent_predictions.appendleft(item)
        if prediction.predicted_class != "BENIGN":
            recent_attacks.appendleft(item)
        prediction_totals[prediction.predicted_class] += 1
        total_flows_processed += 1

    last_event_time = time.time()


    return {
        "status": "received",
        "received": len(request.predictions)
    }


@app.get("/events")
def get_events():
    benign_count = prediction_totals.get("BENIGN", 0)

    attack_count = sum(
        count
        for label, count in prediction_totals.items()
        if label != "BENIGN"
    )

    monitoring_active = (
        last_event_time is not None
        and time.time() - last_event_time < 15
    )

    return {
        "total_flows": total_flows_processed,
        "benign_count": benign_count,
        "attack_count": attack_count,
        "monitoring_active": monitoring_active,
        "recent_predictions": list(recent_predictions),
        "recent_attacks": list(recent_attacks),
        "prediction_counts": dict(prediction_totals)
    }
@app.on_event("shutdown")
def shutdown_sensor():
    sensor_manager.stop()