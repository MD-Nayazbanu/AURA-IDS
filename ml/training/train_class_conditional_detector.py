
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "ml" / "training" / "artifacts"
MODEL_DIR = ARTIFACTS / "open_set_model"

TARGET_FPR = 0.01
MIN_TRAIN_ROWS = 100
MIN_VALIDATION_ROWS = 30

print("Loading datasets and classifier...")

train = pd.read_csv(ARTIFACTS / "train.csv")
validation = pd.read_csv(ARTIFACTS / "validation.csv")

with open(ROOT / "models" / "aura_selected_features.json") as f:
    features = json.load(f)

classifier = joblib.load(MODEL_DIR / "open_set_lightgbm.pkl")
encoder = joblib.load(MODEL_DIR / "open_set_label_encoder.pkl")

classes = list(encoder.classes_)

# Use training-only medians.
medians = train[features].astype(float).median()

def prepare(frame):
    X = frame[features].astype(float)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(medians)

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Non-finite feature values detected.")

    return X


X_train = prepare(train)
X_validation = prepare(validation)

y_train = train["Label"].astype(str).to_numpy()
y_validation = validation["Label"].astype(str).to_numpy()

validation_predictions = encoder.inverse_transform(
    classifier.predict(X_validation.astype(np.float32))
)

models = {}
thresholds = {}
summary = {}

print("\nTraining class-conditional detectors...")

for class_name in classes:
    train_mask = y_train == class_name

    # Only correctly classified validation examples
    # are used to calibrate this class's normal boundary.
    validation_mask = (
        (y_validation == class_name)
        & (validation_predictions == class_name)
    )

    X_class_train = X_train.loc[train_mask]
    X_class_validation = X_validation.loc[validation_mask]

    n_train = len(X_class_train)
    n_validation = len(X_class_validation)

    print(
        f"\n{class_name}: "
        f"training={n_train}, "
        f"correct validation={n_validation}"
    )

    if (
        n_train < MIN_TRAIN_ROWS
        or n_validation < MIN_VALIDATION_ROWS
    ):
        print("Skipped: insufficient samples for reliable calibration.")
        continue

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(X_class_train)
    validation_scaled = scaler.transform(X_class_validation)

    covariance = LedoitWolf()
    covariance.fit(train_scaled)

    centered = validation_scaled - covariance.location_

    distances_squared = np.einsum(
        "ij,jk,ik->i",
        centered,
        covariance.precision_,
        centered,
    )

    distances = np.sqrt(
        np.maximum(distances_squared, 0)
    )

    threshold = float(
        np.quantile(distances, 1 - TARGET_FPR)
    )

    models[class_name] = {
        "scaler": scaler,
        "covariance": covariance,
    }

    thresholds[class_name] = threshold

    summary[class_name] = {
        "training_rows": n_train,
        "correct_validation_rows": n_validation,
        "threshold": threshold,
        "validation_fpr": float(
            np.mean(distances > threshold)
        ),
    }

    print(f"Threshold: {threshold:.8f}")
    print(
        f"Calibration FPR: "
        f"{summary[class_name]['validation_fpr']:.4%}"
    )

if not models:
    raise RuntimeError("No class-conditional models were trained.")

joblib.dump(
    models,
    MODEL_DIR / "class_conditional_models.pkl"
)

with open(
    MODEL_DIR / "class_conditional_thresholds.json", "w"
) as f:
    json.dump(
        {
            "target_fpr": TARGET_FPR,
            "minimum_training_rows": MIN_TRAIN_ROWS,
            "minimum_validation_rows": MIN_VALIDATION_ROWS,
            "models": summary,
            "unsupported_classes": [
                name for name in classes if name not in models
            ],
        },
        f,
        indent=4,
    )

print("\nClass-conditional training completed.")
print(f"Supported classes: {len(models)}/{len(classes)}")
print("Saved class_conditional_models.pkl")
print("Saved class_conditional_thresholds.json")
