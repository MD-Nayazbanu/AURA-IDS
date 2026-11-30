
import re
from collections import Counter

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, create_model

from ml.inference import predict_flows, selected_features


app = FastAPI(
    title="AURA-IDS",
    description="Adaptive, Unknown-aware and Resource-efficient Intrusion Detection System",
    version="1.0.0"
)


# Create a documented input model using the exact training feature names.
# Python-safe field names are mapped to the original CICIDS feature names.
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


@app.get("/")
def home():
    return {
        "project": "AURA-IDS",
        "message": "AURA-IDS backend is running!",
        "status": "active"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "AURA-IDS Backend",
        "ml_model": "loaded",
        "selected_features": len(selected_features)
    }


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
