
"""AURA-IDS verified analyst feedback buffer.

Stores manually verified samples separately from production artifacts.
No automatic learning or production model modification occurs here.
"""

import csv
import json
import math

from datetime import datetime, timezone
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_DIR / "models"
ADAPTIVE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = ADAPTIVE_DIR / "artifacts"

BUFFER_PATH = ARTIFACT_DIR / "verified_feedback.csv"

with open(MODEL_DIR / "aura_selected_features.json", "r") as file:
    SELECTED_FEATURES = json.load(file)

import joblib

LABEL_ENCODER = joblib.load(MODEL_DIR / "label_encoder.pkl")
VALID_LABELS = set(LABEL_ENCODER.classes_)

if len(SELECTED_FEATURES) != 30:
    raise ValueError("Expected exactly 30 selected features")


def add_verified_sample(
    feature_values,
    label,
    *,
    analyst_confirmed=False
):
    """Append one explicitly analyst-confirmed sample."""

    if analyst_confirmed is not True:
        raise PermissionError(
            "Sample rejected: explicit analyst confirmation required"
        )

    if not isinstance(feature_values, dict):
        raise TypeError("Feature values must be a dictionary")

    if label not in VALID_LABELS:
        raise ValueError(f"Unsupported label: {label}")

    missing = set(SELECTED_FEATURES) - set(feature_values)
    extra = set(feature_values) - set(SELECTED_FEATURES)

    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")

    if extra:
        raise ValueError(f"Unexpected features: {sorted(extra)}")

    row = {}

    for feature in SELECTED_FEATURES:
        try:
            value = float(feature_values[feature])
        except (TypeError, ValueError):
            raise ValueError(
                f"Feature '{feature}' must be numeric"
            )

        if not math.isfinite(value):
            raise ValueError(
                f"Feature '{feature}' must be finite"
            )

        row[feature] = value

    row["Label"] = label
    row["verified_at_utc"] = datetime.now(
        timezone.utc
    ).isoformat()

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    file_exists = BUFFER_PATH.exists()

    fieldnames = (
        SELECTED_FEATURES
        + ["Label", "verified_at_utc"]
    )

    if file_exists:
        with open(
            BUFFER_PATH,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:
            reader = csv.reader(file)
            existing_header = next(reader, None)

        if existing_header != fieldnames:
            raise ValueError(
                "Existing feedback buffer schema mismatch"
            )

    with open(
        BUFFER_PATH,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)

    return {
        "status": "accepted",
        "label": label,
        "buffer_path": str(BUFFER_PATH),
        "verified_samples": sum(
            1 for _ in open(
                BUFFER_PATH,
                "r",
                encoding="utf-8"
            )
        ) - 1
    }
