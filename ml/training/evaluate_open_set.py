
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "ml" / "training" / "artifacts"
MODEL_DIR = ARTIFACTS / "open_set_model"

UNKNOWN_CLASSES_EXPECTED = {
    "Bot",
    "Web Attack - Brute Force",
    "Web Attack - XSS",
    "Web Attack - Sql Injection",
}


def evaluate_detector(name, flags, unknown_mask, benign_mask):
    unknown_flags = flags[unknown_mask]
    benign_flags = flags[benign_mask]

    y_true = np.concatenate([
        np.ones(len(unknown_flags), dtype=int),
        np.zeros(len(benign_flags), dtype=int),
    ])

    y_pred = np.concatenate([
        unknown_flags.astype(int),
        benign_flags.astype(int),
    ])

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )
    fpr = float(np.mean(benign_flags))

    print(f"\n{name}")
    print("-" * len(name))
    print(f"Unknown attack recall:    {recall:.4%}")
    print(f"Unknown attack precision: {precision:.4%}")
    print(f"Unknown attack F1:         {f1:.4f}")
    print(f"BENIGN false-positive rate: {fpr:.4%}")
    print(f"Unknown attacks flagged:  {int(unknown_flags.sum())}/{len(unknown_flags)}")
    print(f"BENIGN flows flagged:     {int(benign_flags.sum())}/{len(benign_flags)}")

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "benign_fpr": fpr,
    }


print("Loading test data and experimental models...")

test = pd.read_csv(ARTIFACTS / "test.csv")

with open(ROOT / "models" / "aura_selected_features.json", "r") as f:
    features = json.load(f)

with open(MODEL_DIR / "detector_thresholds.json", "r") as f:
    thresholds = json.load(f)

classifier = joblib.load(MODEL_DIR / "open_set_lightgbm.pkl")
label_encoder = joblib.load(MODEL_DIR / "open_set_label_encoder.pkl")
isolation_forest = joblib.load(MODEL_DIR / "isolation_forest.pkl")
scaler = joblib.load(MODEL_DIR / "mahalanobis_scaler.pkl")
covariance = joblib.load(MODEL_DIR / "mahalanobis_covariance.pkl")

test["Label"] = test["Label"].astype(str)

known_classes = set(label_encoder.classes_)
unknown_classes = set(test["Label"].unique()) - known_classes

if unknown_classes != UNKNOWN_CLASSES_EXPECTED:
    raise ValueError(
        "Unexpected held-out classes.\n"
        f"Expected: {sorted(UNKNOWN_CLASSES_EXPECTED)}\n"
        f"Found: {sorted(unknown_classes)}"
    )

X_test = test[features].astype(np.float64)
X_test = X_test.replace([np.inf, -np.inf], np.nan)

# Use the same BENIGN training medians used to fit the detectors.
train = pd.read_csv(ARTIFACTS / "train.csv")
benign_train = train[train["Label"].astype(str) == "BENIGN"]
medians = benign_train[features].astype(np.float64).median()

X_test = X_test.fillna(medians)

if not np.isfinite(X_test.to_numpy()).all():
    raise ValueError("Non-finite values remain in test features.")

y_true = test["Label"].to_numpy()

unknown_mask = test["Label"].isin(unknown_classes).to_numpy()
benign_mask = (test["Label"] == "BENIGN").to_numpy()

known_mask = ~unknown_mask

print(f"Test rows: {len(test)}")
print(f"Known test rows: {int(known_mask.sum())}")
print(f"Unknown attack rows: {int(unknown_mask.sum())}")
print(f"BENIGN test rows: {int(benign_mask.sum())}")
print(f"Held-out classes: {sorted(unknown_classes)}")

# --------------------------------------------------
# 1. Supervised multiclass classifier
# --------------------------------------------------

print("\nRunning known-attack classifier...")

X_classifier = X_test.astype(np.float32)

probabilities = classifier.predict_proba(X_classifier)
predicted_indices = np.argmax(probabilities, axis=1)
predicted_labels = label_encoder.inverse_transform(predicted_indices)

print("\nKNOWN-CLASS TEST RESULTS")
print("========================")

print(
    classification_report(
        y_true[known_mask],
        predicted_labels[known_mask],
        labels=label_encoder.classes_,
        zero_division=0,
    )
)

print("Unknown attacks predicted as known classes:")
unknown_predictions = pd.Series(
    predicted_labels[unknown_mask]
).value_counts()

print(unknown_predictions.to_string())

# --------------------------------------------------
# 2. Isolation Forest
# --------------------------------------------------

print("\nScoring Isolation Forest...")

if_scores = -isolation_forest.score_samples(X_test)

if_flags = (
    if_scores > thresholds["isolation_forest_threshold"]
)

# --------------------------------------------------
# 3. Mahalanobis Distance
# --------------------------------------------------

print("Scoring Mahalanobis detector...")

X_scaled = scaler.transform(X_test)
centered = X_scaled - covariance.location_

mahalanobis_squared = np.einsum(
    "ij,jk,ik->i",
    centered,
    covariance.precision_,
    centered,
)

mahalanobis_scores = np.sqrt(
    np.maximum(mahalanobis_squared, 0)
)

mahalanobis_flags = (
    mahalanobis_scores > thresholds["mahalanobis_threshold"]
)

# --------------------------------------------------
# 4. Compare detectors
# --------------------------------------------------

if_results = evaluate_detector(
    "ISOLATION FOREST",
    if_flags,
    unknown_mask,
    benign_mask,
)

mahalanobis_results = evaluate_detector(
    "MAHALANOBIS",
    mahalanobis_flags,
    unknown_mask,
    benign_mask,
)

combined_flags = if_flags | mahalanobis_flags

combined_results = evaluate_detector(
    "COMBINED DETECTORS (OR)",
    combined_flags,
    unknown_mask,
    benign_mask,
)

# --------------------------------------------------
# 5. Hybrid decision fusion
# --------------------------------------------------

# A predicted known attack keeps its named attack label.
# An anomalous flow predicted BENIGN becomes UNKNOWN_ATTACK.
# A non-anomalous flow predicted BENIGN becomes NORMAL.

final_predictions = []

for predicted_label, anomaly in zip(
    predicted_labels, combined_flags
):
    if predicted_label != "BENIGN":
        final_predictions.append("KNOWN_ATTACK")
    elif anomaly:
        final_predictions.append("UNKNOWN_ATTACK")
    else:
        final_predictions.append("NORMAL")

final_predictions = np.array(final_predictions)

print("\nHYBRID DECISION FUSION")
print("======================")

for outcome in ["NORMAL", "KNOWN_ATTACK", "UNKNOWN_ATTACK"]:
    print(
        f"{outcome}: "
        f"{int(np.sum(final_predictions == outcome))}"
    )

print("\nHeld-out unknown attack outcomes:")

unknown_outcomes = pd.crosstab(
    test.loc[unknown_mask, "Label"],
    final_predictions[unknown_mask],
    margins=True,
)

print(unknown_outcomes.to_string())

print("\nBENIGN outcome distribution:")

benign_outcomes = pd.Series(
    final_predictions[benign_mask]
).value_counts()

print(benign_outcomes.to_string())

# --------------------------------------------------
# 6. Save evaluation report
# --------------------------------------------------

report = {
    "test_rows": int(len(test)),
    "known_test_rows": int(known_mask.sum()),
    "unknown_test_rows": int(unknown_mask.sum()),
    "benign_test_rows": int(benign_mask.sum()),
    "held_out_classes": sorted(unknown_classes),
    "isolation_forest": if_results,
    "mahalanobis": mahalanobis_results,
    "combined_detectors_or": combined_results,
    "hybrid_unknown_recall": float(
        np.mean(
            final_predictions[unknown_mask] == "UNKNOWN_ATTACK"
        )
    ),
    "hybrid_benign_false_positive_rate": float(
        np.mean(
            final_predictions[benign_mask] != "NORMAL"
        )
    ),
    "hybrid_outcome_counts": {
        outcome: int(np.sum(final_predictions == outcome))
        for outcome in ["NORMAL", "KNOWN_ATTACK", "UNKNOWN_ATTACK"]
    },
}

report_path = MODEL_DIR / "open_set_evaluation.json"

with open(report_path, "w") as f:
    json.dump(report, f, indent=4)

print("\nEvaluation completed.")
print(f"Report saved to: {report_path}")
