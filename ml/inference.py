
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"

# Load trained artifacts
model = joblib.load(MODEL_DIR / "aura_lightgbm_final.pkl")
label_encoder = joblib.load(MODEL_DIR / "label_encoder.pkl")
train_medians = joblib.load(MODEL_DIR / "aura_train_medians.pkl")

with open(MODEL_DIR / "aura_selected_features.json", "r") as f:
    selected_features = json.load(f)

# Verify artifacts
if len(selected_features) != 30:
    raise ValueError("Expected exactly 30 selected features")

if not train_medians.index.equals(pd.Index(selected_features)):
    raise ValueError("Median feature order does not match selected features")


def predict_flows(features: pd.DataFrame) -> list:

    if not isinstance(features, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    # Check required features
    missing = [
        col for col in selected_features
        if col not in features.columns
    ]

    if missing:
        raise ValueError(f"Missing required features: {missing}")

    # Select features in training order
    X = features[selected_features].copy()

    # Convert values to numeric
    X = X.apply(pd.to_numeric, errors="coerce")

    # Handle infinite values
    X = X.replace([np.inf, -np.inf], np.nan)

    # Impute using training medians
    X = X.fillna(train_medians)

    if X.isna().any().any():
        raise ValueError("Some features could not be imputed")

    # Predict
    probabilities = model.predict_proba(X)

    results = []

    for i, row in enumerate(probabilities):

        predicted_index = int(np.argmax(row))
        predicted_class_id = int(model.classes_[predicted_index])

        predicted_class = label_encoder.inverse_transform(
            [predicted_class_id]
        )[0]

        confidence = float(row[predicted_index])

        results.append({
            "predicted_class": str(predicted_class),
            "confidence": confidence,
            "decision": (
                "NORMAL"
                if predicted_class == "BENIGN"
                else "KNOWN_ATTACK"
            )
        })

    return results


print("AURA-IDS inference module loaded successfully")
print("Selected features:", len(selected_features))
