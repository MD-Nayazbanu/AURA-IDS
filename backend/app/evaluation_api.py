
"""AURA-IDS model evaluation summary API."""

from fastapi import APIRouter

router = APIRouter(
    prefix="/api/evaluation",
    tags=["Model Evaluation"]
)


@router.get("/summary")
def evaluation_summary():
    return {
        "production_model": {
            "name": "AURA-IDS LightGBM",
            "dataset": "CICIDS2017",
            "training_samples": 1981520,
            "test_samples": 424612,
            "features": 30,
            "classes": 15,
            "accuracy": 0.9986058,
            "macro_f1": 0.89052,
            "weighted_f1": 0.9986618,
            "role": "Production inference model"
        },
        "experimental_unknown_detector": {
            "name": "Source-held-out open-set detector",
            "supported_classes": 9,
            "total_production_classes": 11,
            "unknown_precision": 0.590874,
            "unknown_recall": 0.365412,
            "unknown_f1": 0.4516,
            "benign_false_positive_rate": 0.010721,
            "role": "Experimental research evaluation",
            "limitations": [
                "Heartbleed and Infiltration lack calibrated detectors.",
                "Unknown detection performance varies by attack family.",
                "A novelty flag does not prove a zero-day attack."
            ]
        },
        "important_note": (
            "These are separate experiments using different model "
            "setups. Their metrics must not be combined."
        ),
        "production_model_modified": False
    }
