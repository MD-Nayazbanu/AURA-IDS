
"""AURA-IDS champion-challenger evaluation.

Compares an experimental candidate against the production champion
on the same held-out dataset. Never promotes or replaces a model.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, f1_score

from ml.adaptive.feedback_buffer import (
    SELECTED_FEATURES,
    LABEL_ENCODER,
)


PROJECT_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_DIR / "models"

CANDIDATE_DIR = (
    PROJECT_DIR / "ml" / "adaptive" / "artifacts" / "candidates"
)

TEST_DATA_PATH = (
    PROJECT_DIR / "ml" / "training" / "artifacts" / "test.csv"
)

CHAMPION_PATH = MODEL_DIR / "aura_lightgbm_final.pkl"

REPORT_DIR = (
    PROJECT_DIR / "ml" / "adaptive" / "artifacts" / "evaluations"
)

# Challenger must match champion macro-F1 and may lose
# no more than 0.001 accuracy to be considered eligible.
MAX_ALLOWED_ACCURACY_DROP = 0.001


def main():
    print("AURA-IDS Champion-Challenger Evaluation")
    print("=" * 46)

    if not CHAMPION_PATH.exists():
        raise FileNotFoundError(
            f"Production champion not found: {CHAMPION_PATH}"
        )

    if not TEST_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Held-out test dataset not found: {TEST_DATA_PATH}"
        )

    if not CANDIDATE_DIR.exists():
        raise FileNotFoundError(
            "No candidate directory exists. Train a candidate first."
        )

    candidates = sorted(
        CANDIDATE_DIR.glob("candidate_*.pkl"),
        key=lambda path: path.stat().st_mtime,
    )

    if not candidates:
        raise FileNotFoundError(
            "No experimental candidate model found."
        )

    candidate_path = candidates[-1]

    print(f"Champion: {CHAMPION_PATH.name}")
    print(f"Challenger: {candidate_path.name}")
    print(f"Evaluation data: {TEST_DATA_PATH.name}")

    print("\nLoading models...")

    champion = joblib.load(CHAMPION_PATH)
    challenger = joblib.load(candidate_path)

    print("Loading held-out evaluation data...")

    data = pd.read_csv(TEST_DATA_PATH)

    required_columns = SELECTED_FEATURES + ["Label"]
    missing = set(required_columns) - set(data.columns)

    if missing:
        raise ValueError(
            f"Test dataset missing columns: {sorted(missing)}"
        )

    if data.empty:
        raise ValueError("Held-out test dataset is empty")

    X = data[SELECTED_FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(
            "Test dataset contains missing or non-finite features"
        )

    # Match labels case-insensitively to handle harmless
    # capitalization differences in source dataset labels.
    label_lookup = {
        str(label).strip().casefold(): label
        for label in LABEL_ENCODER.classes_
    }

    normalized_labels = (
        data["Label"].astype(str).str.strip().str.casefold()
    )

    y_labels = normalized_labels.map(label_lookup)

    if y_labels.isna().any():
        unknown_labels = sorted(
            normalized_labels[y_labels.isna()].unique().tolist()
        )
        raise ValueError(
            f"Test dataset contains unsupported labels: {unknown_labels}"
        )

    y_true = LABEL_ENCODER.transform(y_labels)

    evaluated_classes = sorted(np.unique(y_true).tolist())

    print(f"Evaluation samples: {len(data)}")
    print(f"Evaluation classes: {len(evaluated_classes)}")

    print("\nRunning champion predictions...")
    champion_predictions = np.asarray(
        champion.predict(X),
        dtype=int
    )

    print("Running challenger predictions...")
    challenger_predictions = np.asarray(
        challenger.predict(X),
        dtype=int
    )

    valid_class_ids = set(
        range(len(LABEL_ENCODER.classes_))
    )

    if not set(np.unique(champion_predictions)).issubset(
        valid_class_ids
    ):
        raise ValueError("Champion returned unsupported class IDs")

    if not set(np.unique(challenger_predictions)).issubset(
        valid_class_ids
    ):
        raise ValueError("Challenger returned unsupported class IDs")

    champion_accuracy = accuracy_score(
        y_true,
        champion_predictions
    )

    champion_macro_f1 = f1_score(
        y_true,
        champion_predictions,
        labels=evaluated_classes,
        average="macro",
        zero_division=0,
    )

    challenger_accuracy = accuracy_score(
        y_true,
        challenger_predictions
    )

    challenger_macro_f1 = f1_score(
        y_true,
        challenger_predictions,
        labels=evaluated_classes,
        average="macro",
        zero_division=0,
    )

    accuracy_difference = (
        challenger_accuracy - champion_accuracy
    )

    macro_f1_difference = (
        challenger_macro_f1 - champion_macro_f1
    )

    eligible = (
        challenger_macro_f1 >= champion_macro_f1
        and accuracy_difference >= -MAX_ALLOWED_ACCURACY_DROP
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "experiment": "champion_challenger_evaluation",
        "evaluated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "champion_model": str(CHAMPION_PATH),
        "challenger_model": str(candidate_path),
        "evaluation_dataset": str(TEST_DATA_PATH),
        "evaluation_samples": len(data),
        "evaluation_classes": [
            str(LABEL_ENCODER.classes_[class_id])
            for class_id in evaluated_classes
        ],
        "champion": {
            "accuracy": float(champion_accuracy),
            "macro_f1": float(champion_macro_f1),
        },
        "challenger": {
            "accuracy": float(challenger_accuracy),
            "macro_f1": float(challenger_macro_f1),
        },
        "difference": {
            "accuracy": float(accuracy_difference),
            "macro_f1": float(macro_f1_difference),
        },
        "max_allowed_accuracy_drop": MAX_ALLOWED_ACCURACY_DROP,
        "promotion_eligibility": bool(eligible),
        "automatic_promotion": False,
        "production_model_modified": False,
    }

    report_path = (
        REPORT_DIR / f"evaluation_{timestamp}.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=2)

    print("\nEVALUATION RESULTS")
    print("=" * 46)

    print(
        f"Champion accuracy:   {champion_accuracy:.6f}"
    )
    print(
        f"Challenger accuracy: {challenger_accuracy:.6f}"
    )
    print(
        f"Accuracy difference: {accuracy_difference:+.6f}"
    )

    print(
        f"\nChampion macro-F1:   {champion_macro_f1:.6f}"
    )
    print(
        f"Challenger macro-F1: {challenger_macro_f1:.6f}"
    )
    print(
        f"Macro-F1 difference: {macro_f1_difference:+.6f}"
    )

    print("\nPromotion eligibility:", "YES" if eligible else "NO")
    print("Automatic promotion: NO")
    print("Production model modified: NO")
    print(f"Evaluation report: {report_path}")


if __name__ == "__main__":
    main()
