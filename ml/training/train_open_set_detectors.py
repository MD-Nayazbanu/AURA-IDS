
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "ml" / "training" / "artifacts"
MODEL_DIR = ARTIFACTS / "open_set_model"

TARGET_FPR = 0.01
RANDOM_STATE = 42

print("Loading prepared datasets...")

train = pd.read_csv(ARTIFACTS / "train.csv")
validation = pd.read_csv(ARTIFACTS / "validation.csv")

with open(ROOT / "models" / "aura_selected_features.json", "r") as f:
    features = json.load(f)

benign_train = train[train["Label"].astype(str) == "BENIGN"]
benign_validation = validation[
    validation["Label"].astype(str) == "BENIGN"
]

if len(benign_train) < 100 or len(benign_validation) < 100:
    raise ValueError("Insufficient BENIGN data for detector training/calibration.")

X_train = benign_train[features].astype(np.float64)
X_validation = benign_validation[features].astype(np.float64)

# Match the classifier's training-time preprocessing.
medians = X_train.median()
X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(medians)
X_validation = (
    X_validation.replace([np.inf, -np.inf], np.nan).fillna(medians)
)

print(f"BENIGN training rows: {len(X_train)}")
print(f"BENIGN validation rows: {len(X_validation)}")
print(f"Selected features: {len(features)}")

# --------------------------------------------------
# 1. Isolation Forest
# --------------------------------------------------

print("\nTraining Isolation Forest...")

isolation_forest = IsolationForest(
    n_estimators=200,
    max_samples=min(10000, len(X_train)),
    contamination="auto",
    random_state=RANDOM_STATE,
    n_jobs=6
)

isolation_forest.fit(X_train)

# Higher scores indicate more anomalous observations.
if_scores = -isolation_forest.score_samples(X_validation)

if_threshold = float(np.quantile(if_scores, 1 - TARGET_FPR))

if_flags = if_scores > if_threshold
if_fpr = float(np.mean(if_flags))

print(f"Isolation Forest threshold: {if_threshold:.8f}")
print(f"Validation false-positive rate: {if_fpr:.4%}")

# --------------------------------------------------
# 2. Mahalanobis Distance
# --------------------------------------------------

print("\nTraining Mahalanobis detector...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_validation_scaled = scaler.transform(X_validation)

covariance = LedoitWolf()
covariance.fit(X_train_scaled)

precision = covariance.precision_

centered = X_validation_scaled - covariance.location_

mahalanobis_squared = np.einsum(
    "ij,jk,ik->i",
    centered,
    precision,
    centered
)

mahalanobis_scores = np.sqrt(
    np.maximum(mahalanobis_squared, 0)
)

mahalanobis_threshold = float(
    np.quantile(mahalanobis_scores, 1 - TARGET_FPR)
)

mahalanobis_flags = mahalanobis_scores > mahalanobis_threshold
mahalanobis_fpr = float(np.mean(mahalanobis_flags))

print(f"Mahalanobis threshold: {mahalanobis_threshold:.8f}")
print(f"Validation false-positive rate: {mahalanobis_fpr:.4%}")

# --------------------------------------------------
# 3. Save detector artifacts
# --------------------------------------------------

MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(
    isolation_forest,
    MODEL_DIR / "isolation_forest.pkl"
)

joblib.dump(
    scaler,
    MODEL_DIR / "mahalanobis_scaler.pkl"
)

joblib.dump(
    covariance,
    MODEL_DIR / "mahalanobis_covariance.pkl"
)

thresholds = {
    "target_fpr": TARGET_FPR,
    "isolation_forest_threshold": if_threshold,
    "isolation_forest_validation_fpr": if_fpr,
    "mahalanobis_threshold": mahalanobis_threshold,
    "mahalanobis_validation_fpr": mahalanobis_fpr,
    "benign_training_rows": int(len(X_train)),
    "benign_validation_rows": int(len(X_validation)),
    "features": features,
    "random_state": RANDOM_STATE
}

with open(MODEL_DIR / "detector_thresholds.json", "w") as f:
    json.dump(thresholds, f, indent=4)

print("\nDetector training completed successfully.")
print("Saved artifacts:")
print(MODEL_DIR / "isolation_forest.pkl")
print(MODEL_DIR / "mahalanobis_scaler.pkl")
print(MODEL_DIR / "mahalanobis_covariance.pkl")
print(MODEL_DIR / "detector_thresholds.json")
