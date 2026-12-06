
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "ml" / "training" / "artifacts"
MODEL_DIR = ARTIFACTS / "open_set_model"

UNKNOWN_CLASSES = {
    "Bot",
    "Web Attack - Brute Force",
    "Web Attack - XSS",
    "Web Attack - Sql Injection",
}

print("Loading models and datasets...")

train = pd.read_csv(ARTIFACTS / "train.csv")
validation = pd.read_csv(ARTIFACTS / "validation.csv")
test = pd.read_csv(ARTIFACTS / "test.csv")

with open(ROOT / "models" / "aura_selected_features.json") as f:
    features = json.load(f)

classifier = joblib.load(MODEL_DIR / "open_set_lightgbm.pkl")
label_encoder = joblib.load(MODEL_DIR / "open_set_label_encoder.pkl")
isolation_forest = joblib.load(MODEL_DIR / "isolation_forest.pkl")
scaler = joblib.load(MODEL_DIR / "mahalanobis_scaler.pkl")
covariance = joblib.load(MODEL_DIR / "mahalanobis_covariance.pkl")

with open(MODEL_DIR / "detector_thresholds.json") as f:
    thresholds = json.load(f)

# Use medians from BENIGN training data, matching detector training.
benign_train = train[train["Label"].astype(str) == "BENIGN"]
medians = benign_train[features].astype(float).median()


def prepare(frame):
    X = frame[features].astype(float)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(medians)

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Non-finite feature values remain.")

    return X


def analyze(name, frame):
    X = prepare(frame)
    probabilities = classifier.predict_proba(X.astype(np.float32))

    predicted_indices = probabilities.argmax(axis=1)
    predicted_labels = label_encoder.inverse_transform(
        predicted_indices
    )

    max_confidence = probabilities.max(axis=1)

    if_scores = -isolation_forest.score_samples(X)

    scaled = scaler.transform(X)
    centered = scaled - covariance.location_

    distances_squared = np.einsum(
        "ij,jk,ik->i",
        centered,
        covariance.precision_,
        centered,
    )

    mahalanobis_scores = np.sqrt(
        np.maximum(distances_squared, 0)
    )

    result = frame[["Label"]].copy()
    result["Predicted"] = predicted_labels
    result["Confidence"] = max_confidence
    result["IF_Score"] = if_scores
    result["IF_Flag"] = (
        if_scores > thresholds["isolation_forest_threshold"]
    )
    result["Mahalanobis"] = mahalanobis_scores
    result["Mahalanobis_Flag"] = (
        mahalanobis_scores > thresholds["mahalanobis_threshold"]
    )

    print(f"\n{name}")
    print("=" * len(name))

    print("\nConfidence summary:")
    print(
        result.groupby("Label")["Confidence"]
        .agg(["count", "mean", "median", "min", "max"])
        .round(5)
        .to_string()
    )

    print("\nIsolation Forest detection rate:")
    print(
        (result.groupby("Label")["IF_Flag"].mean() * 100)
        .round(3)
        .astype(str)
        .add("%")
        .to_string()
    )

    print("\nMahalanobis detection rate:")
    print(
        (result.groupby("Label")["Mahalanobis_Flag"].mean() * 100)
        .round(3)
        .astype(str)
        .add("%")
        .to_string()
    )

    print("\nPredicted class distribution:")
    print(
        pd.crosstab(
            result["Label"],
            result["Predicted"],
            normalize="index",
        )
        .mul(100)
        .round(2)
        .to_string()
    )

    return result


print("\nAnalyzing BENIGN and known validation traffic...")

validation_result = analyze(
    "VALIDATION DATA",
    validation,
)

print("\nAnalyzing untouched test data...")

test_result = analyze(
    "TEST DATA",
    test,
)

# Save diagnostic output for later threshold analysis.
validation_result.to_csv(
    MODEL_DIR / "validation_diagnostics.csv",
    index=False,
)

test_result.to_csv(
    MODEL_DIR / "test_diagnostics.csv",
    index=False,
)

print("\nDiagnostic files saved:")
print(MODEL_DIR / "validation_diagnostics.csv")
print(MODEL_DIR / "test_diagnostics.csv")
print("\nDiagnostics completed.")
