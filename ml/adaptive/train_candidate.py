
"""Train an isolated AURA-IDS adaptive candidate.

Uses only explicitly verified analyst feedback.
Never modifies the production model or its artifacts.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from ml.adaptive.feedback_buffer import (
    BUFFER_PATH,
    SELECTED_FEATURES,
    VALID_LABELS,
    LABEL_ENCODER,
)


PROJECT_DIR = Path(__file__).resolve().parents[2]
CANDIDATE_DIR = (
    PROJECT_DIR / "ml" / "adaptive" / "artifacts" / "candidates"
)

MIN_SAMPLES_PER_CLASS = 30
VALIDATION_SIZE = 0.20
RANDOM_STATE = 42


def main():
    print("AURA-IDS Adaptive Candidate Training")
    print("=" * 42)

    if not BUFFER_PATH.exists():
        raise FileNotFoundError(
            "No verified feedback buffer exists. "
            "Collect analyst-confirmed samples first."
        )

    data = pd.read_csv(BUFFER_PATH)

    required_columns = SELECTED_FEATURES + [
        "Label",
        "verified_at_utc",
    ]

    if list(data.columns) != required_columns:
        raise ValueError("Feedback buffer schema mismatch")

    if data.empty:
        raise ValueError("Feedback buffer contains no samples")

    if data["Label"].isna().any():
        raise ValueError("Feedback contains missing labels")

    unexpected = set(data["Label"].unique()) - VALID_LABELS

    if unexpected:
        raise ValueError(
            f"Unsupported labels found: {sorted(unexpected)}"
        )

    X = data[SELECTED_FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(
            "Feedback contains missing or non-finite features"
        )

    y_labels = data["Label"].astype(str)
    counts = y_labels.value_counts()

    print(f"Verified feedback samples: {len(data)}")
    print("\nSamples per class:")

    insufficient = []

    for label in sorted(VALID_LABELS):
        count = int(counts.get(label, 0))
        print(f"  {label}: {count}")

        if count < MIN_SAMPLES_PER_CLASS:
            insufficient.append(
                f"{label} ({count}/{MIN_SAMPLES_PER_CLASS})"
            )

    if insufficient:
        raise ValueError(
            "\nInsufficient verified feedback. "
            "Minimum requirement not met for:\n"
            + "\n".join(insufficient)
        )

    y = LABEL_ENCODER.transform(y_labels)

    X_train, X_validation, y_train, y_validation = (
        train_test_split(
            X,
            y,
            test_size=VALIDATION_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )
    )

    print("\nTraining experimental candidate...")

    candidate = LGBMClassifier(
        objective="multiclass",
        num_class=len(LABEL_ENCODER.classes_),
        n_estimators=200,
        learning_rate=0.03,
        num_leaves=15,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )

    candidate.fit(X_train, y_train)

    predictions = candidate.predict(X_validation)

    accuracy = accuracy_score(y_validation, predictions)
    macro_f1 = f1_score(
        y_validation,
        predictions,
        average="macro",
        zero_division=0,
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    CANDIDATE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = CANDIDATE_DIR / f"candidate_{timestamp}.pkl"
    metadata_path = CANDIDATE_DIR / f"candidate_{timestamp}.json"

    joblib.dump(candidate, model_path)

    metadata = {
        "experiment": "verified_feedback_candidate",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "training_samples": len(X_train),
        "validation_samples": len(X_validation),
        "total_verified_samples": len(data),
        "minimum_samples_per_class": MIN_SAMPLES_PER_CLASS,
        "class_counts": {
            str(label): int(counts.get(label, 0))
            for label in sorted(VALID_LABELS)
        },
        "features": SELECTED_FEATURES,
        "classes": list(LABEL_ENCODER.classes_),
        "validation_accuracy": float(accuracy),
        "validation_macro_f1": float(macro_f1),
        "production_model_modified": False,
        "promotion_status": "NOT_PROMOTED",
    }

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=2)

    print("\nCANDIDATE TRAINING COMPLETE")
    print("=" * 42)
    print(f"Validation accuracy: {accuracy:.6f}")
    print(f"Validation macro-F1: {macro_f1:.6f}")
    print(f"Candidate model: {model_path}")
    print(f"Metadata: {metadata_path}")
    print("Production model modified: NO")
    print("Promotion status: NOT PROMOTED")


if __name__ == "__main__":
    main()
