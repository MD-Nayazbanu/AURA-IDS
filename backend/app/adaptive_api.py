
"""AURA-IDS verified feedback and adaptive-learning API."""

import csv

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, FiniteFloat

from ml.adaptive.feedback_buffer import (
    BUFFER_PATH,
    SELECTED_FEATURES,
    VALID_LABELS,
    add_verified_sample,
)

router = APIRouter(
    prefix="/api/adaptive",
    tags=["Adaptive Learning"]
)

MIN_SAMPLES_PER_CLASS = 30


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature_values: dict[str, FiniteFloat]
    label: str
    analyst_confirmed: bool = False


def get_feedback_counts():
    counts = {label: 0 for label in sorted(VALID_LABELS)}

    if not BUFFER_PATH.exists():
        return counts, 0

    with open(BUFFER_PATH, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            label = row.get("Label")
            if label in counts:
                counts[label] += 1

    return counts, sum(counts.values())


@router.get("/status")
def adaptive_status():
    counts, total = get_feedback_counts()

    insufficient = {
        label: count
        for label, count in counts.items()
        if count < MIN_SAMPLES_PER_CLASS
    }

    return {
        "status": "available",
        "feedback_samples": total,
        "samples_per_class": counts,
        "supported_classes": sorted(VALID_LABELS),
        "minimum_samples_per_class": MIN_SAMPLES_PER_CLASS,
        "candidate_training_eligible": len(insufficient) == 0,
        "insufficient_classes": insufficient,
        "production_model_modified": False,
        "automatic_promotion": False
    }


@router.post("/feedback")
def submit_verified_feedback(request: FeedbackRequest):
    try:
        result = add_verified_sample(
            request.feature_values,
            request.label,
            analyst_confirmed=request.analyst_confirmed
        )

        return {
            "status": "accepted",
            "label": result["label"],
            "verified_samples": result["verified_samples"],
            "message": "Verified feedback stored separately.",
            "production_model_modified": False
        }

    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Feedback submission failed: {exc}"
        ) from exc
