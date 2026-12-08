
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = (
    ROOT / "ml" / "training" / "artifacts"
    / "source_heldout" / "open_set_model"
)
TEST_PATH = (
    ROOT / "ml" / "training" / "artifacts"
    / "source_heldout" / "test.csv"
)


def load_artifacts():
    with open(MODEL_DIR / "source_heldout_features.json") as f:
        features = json.load(f)

    with open(MODEL_DIR / "source_heldout_training_medians.json") as f:
        medians = json.load(f)

    with open(MODEL_DIR / "source_heldout_detector_thresholds.json") as f:
        thresholds = json.load(f)

    return {
        "features": features,
        "medians": medians,
        "classifier": joblib.load(
            MODEL_DIR / "source_heldout_lightgbm.pkl"
        ),
        "encoder": joblib.load(
            MODEL_DIR / "source_heldout_label_encoder.pkl"
        ),
        "detectors": joblib.load(
            MODEL_DIR / "source_heldout_detector_models.pkl"
        ),
        "thresholds": thresholds["models"],
        "unsupported": thresholds["unsupported_classes"],
    }


def mahalanobis_distance(X, scaler, covariance):
    scaled = scaler.transform(X)
    centered = scaled - covariance.location_

    squared = np.einsum(
        "ij,jk,ik->i",
        centered,
        covariance.precision_,
        centered,
    )

    return float(np.sqrt(np.maximum(squared[0], 0)))


def detect(values, artifacts):
    features = artifacts["features"]

    if len(values) != len(features):
        raise ValueError(
            f"Expected {len(features)} values; received {len(values)}."
        )

    if not np.isfinite(values).all():
        raise ValueError("All feature values must be finite numbers.")

    X = pd.DataFrame([values], columns=features)

    prediction_id = artifacts["classifier"].predict(
        X.astype(np.float32)
    ).astype(int)

    predicted_class = str(
        artifacts["encoder"].inverse_transform(prediction_id)[0]
    )

    result = {
        "predicted_class": predicted_class,
        "novelty_supported": predicted_class in artifacts["detectors"],
        "distance": None,
        "threshold": None,
        "novelty_flag": None,
    }

    if result["novelty_supported"]:
        model = artifacts["detectors"][predicted_class]

        distance = mahalanobis_distance(
            X,
            model["scaler"],
            model["covariance"],
        )

        threshold = float(
            artifacts["thresholds"][predicted_class]["threshold"]
        )

        result["distance"] = distance
        result["threshold"] = threshold
        result["novelty_flag"] = distance > threshold

    if result["novelty_flag"] is True:
        result["decision"] = "UNKNOWN_ATTACK"
    elif predicted_class == "BENIGN":
        result["decision"] = "NORMAL"
    else:
        result["decision"] = "KNOWN_ATTACK"

    return result


def display_result(result):
    print("\n" + "=" * 55)
    print("AURA-IDS UNKNOWN-ATTACK DETECTION RESULT")
    print("=" * 55)

    print("Classifier prediction :", result["predicted_class"])

    if result["novelty_supported"]:
        print(f"Mahalanobis distance  : {result['distance']:.6f}")
        print(f"Calibrated threshold  : {result['threshold']:.6f}")
        print("Novelty flag          :", result["novelty_flag"])
    else:
        print("Novelty assessment    : NOT SUPPORTED")
        print("Reason                : No calibrated detector for this class")

    print("-" * 55)
    print("FINAL DECISION        :", result["decision"])
    print("=" * 55)

    if result["decision"] == "UNKNOWN_ATTACK":
        print("Alert: Flow is outside the learned class distribution.")
    elif result["decision"] == "KNOWN_ATTACK":
        print("Alert: Flow resembles a known attack class.")
    else:
        print("Flow classified as BENIGN.")

    print(
        "\nNote: Experimental source-held-out detector. "
        "An unknown flag indicates novelty, not proof of a zero-day attack."
    )


def custom_input(artifacts):
    print("\nEnter the 30 flow features in the exact order below.")
    print("Provide one comma-separated line of numeric values.\n")

    for index, feature in enumerate(artifacts["features"], 1):
        print(f"{index:2}. {feature}")

    raw = input("\nFeature values: ").strip()
    values = np.array(
        [float(item.strip()) for item in raw.split(",")],
        dtype=np.float64,
    )

    result = detect(values, artifacts)
    display_result(result)


def replay_input(artifacts):
    if not TEST_PATH.exists():
        raise FileNotFoundError("Held-out test dataset not found.")

    test = pd.read_csv(TEST_PATH)
    labels = sorted(test["Label"].astype(str).unique())

    print("\nAvailable labelled test samples:")
    for index, label in enumerate(labels, 1):
        count = int((test["Label"].astype(str) == label).sum())
        print(f"{index}. {label} ({count} samples)")

    choice = int(input("\nChoose sample class number: "))

    if choice < 1 or choice > len(labels):
        raise ValueError("Invalid class selection.")

    label = labels[choice - 1]
    sample = test[test["Label"].astype(str) == label].iloc[0]

    values = sample[artifacts["features"]].astype(float)
    values = values.replace([np.inf, -np.inf], np.nan)
    values = values.fillna(pd.Series(artifacts["medians"]))

    result = detect(values.to_numpy(dtype=np.float64), artifacts)
    display_result(result)

    print("\nEvaluation-only dataset information:")
    print("Ground-truth label:", label)
    print("This label was not supplied to the detector.")


def main():
    print("\nAURA-IDS EXPERIMENTAL UNKNOWN DETECTOR")
    print("=" * 45)

    artifacts = load_artifacts()

    print("Classifier loaded successfully.")
    print("Novelty detectors loaded:", len(artifacts["detectors"]))
    print("Unsupported classes:", artifacts["unsupported"])
    print("Feature count:", len(artifacts["features"]))

    print("\n1. Enter a custom flow")
    print("2. Replay a labelled held-out test sample")

    choice = input("\nSelect mode: ").strip()

    if choice == "1":
        custom_input(artifacts)
    elif choice == "2":
        replay_input(artifacts)
    else:
        print("Invalid selection.")


if __name__ == "__main__":
    main()
