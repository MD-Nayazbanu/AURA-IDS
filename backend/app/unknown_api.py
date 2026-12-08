
"""AURA-IDS experimental open-set detection API.

Uses the separate source-held-out experimental detector.
Does not modify or replace the production model.
"""

import json
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, FiniteFloat

from ml.demo_unknown_detection import load_artifacts, detect


router = APIRouter(prefix="/api/unknown", tags=["Unknown Detection"])

PROJECT_DIR = Path(__file__).resolve().parents[2]
FEATURES_PATH = (
    PROJECT_DIR
    / "ml"
    / "training"
    / "artifacts"
    / "source_heldout"
    / "open_set_model"
    / "source_heldout_features.json"
)


@lru_cache(maxsize=1)
def get_artifacts():
    """Load experimental detector artifacts once."""
    return load_artifacts()


def get_features():
    with open(FEATURES_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


class UnknownDetectionRequest(BaseModel):
    feature_values: list[FiniteFloat] = Field(
        min_length=30,
        max_length=30,
        description="Exactly 30 numeric features in experimental model order"
    )


@router.get("/info")
def unknown_detection_info():
    try:
        features = get_features()
        artifacts = get_artifacts()

        return {
            "status": "available",
            "detector": "Source-held-out experimental detector",
            "feature_count": len(features),
            "features": features,
            "supported_classes": sorted(
                artifacts["detectors"].keys()
            ),
            "production_model_modified": False,
            "warning": (
                "Experimental detector. Its results are separate "
                "from the production 15-class model."
            )
        }

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Unknown detector unavailable: {exc}"
        ) from exc


@router.post("/detect")
def detect_unknown_attack(request: UnknownDetectionRequest):
    try:
        artifacts = get_artifacts()
        result = detect(request.feature_values, artifacts)

        return {
            "status": "success",
            "result": result,
            "detector": "Source-held-out experimental detector",
            "production_model_modified": False
        }

    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc)
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Unknown detection failed: {exc}"
        ) from exc
