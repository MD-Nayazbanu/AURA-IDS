
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "ml" / "training" / "artifacts" / "source_heldout"
MODEL_DIR = ARTIFACTS / "open_set_model"

UNKNOWN_CLASSES = {
    "Bot",
    "Web Attack - Brute Force",
    "Web Attack - XSS",
    "Web Attack - Sql Injection",
}

OUTCOMES = ["NORMAL", "KNOWN_ATTACK", "UNKNOWN_ATTACK"]


def safe_rate(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def prepare_features(frame, features, medians):
    X = frame[features].astype(np.float64)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(medians)

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Non-finite feature values remain.")

    return X


def mahalanobis_distance(X, scaler, covariance):
    scaled = scaler.transform(X)
    centered = scaled - covariance.location_

    distances_squared = np.einsum(
        "ij,jk,ik->i",
        centered,
        covariance.precision_,
        centered,
    )

    return np.sqrt(np.maximum(distances_squared, 0))


def evaluate_policy(name, final_predictions, y, unknown_mask, benign_mask):
    true_unknown = int(
        np.sum(
            unknown_mask
            & (final_predictions == "UNKNOWN_ATTACK")
        )
    )

    false_unknown_benign = int(
        np.sum(
            benign_mask
            & (final_predictions == "UNKNOWN_ATTACK")
        )
    )

    missed_unknown = int(
        np.sum(
            unknown_mask
            & (final_predictions != "UNKNOWN_ATTACK")
        )
    )

    benign_false_alarms = int(
        np.sum(
            benign_mask
            & (final_predictions != "NORMAL")
        )
    )

    unknown_output_count = int(
        np.sum(final_predictions == "UNKNOWN_ATTACK")
    )

    precision = safe_rate(true_unknown, unknown_output_count)
    recall = safe_rate(true_unknown, int(unknown_mask.sum()))

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    benign_fpr = safe_rate(
        benign_false_alarms,
        int(benign_mask.sum()),
    )

    matrix = confusion_matrix(
        np.where(unknown_mask, "UNKNOWN_ATTACK", "NORMAL"),
        final_predictions,
        labels=OUTCOMES,
    )

    per_class = {}

    for class_name in sorted(UNKNOWN_CLASSES):
        mask = y == class_name
        total = int(mask.sum())

        detected = int(
            np.sum(mask & (final_predictions == "UNKNOWN_ATTACK"))
        )

        missed = total - detected

        per_class[class_name] = {
            "total": total,
            "detected_unknown": detected,
            "missed_unknown": missed,
            "unknown_recall": safe_rate(detected, total),
        }

    result = {
        "policy": name,
        "unknown_precision": precision,
        "unknown_recall": recall,
        "unknown_f1": f1,
        "benign_false_positive_rate": benign_fpr,
        "true_unknown_detected": true_unknown,
        "missed_unknown": missed_unknown,
        "false_unknown_benign": false_unknown_benign,
        "benign_false_alarms": benign_false_alarms,
        "unknown_output_count": unknown_output_count,
        "outcome_counts": {
            outcome: int(np.sum(final_predictions == outcome))
            for outcome in OUTCOMES
        },
        "per_unknown_class": per_class,
        "confusion_matrix": {
            "labels": OUTCOMES,
            "matrix": matrix.tolist(),
        },
    }

    return result


def main():
    print("SOURCE-FILE-HELD-OUT OPEN-SET EVALUATION")
    print("========================================")

    print("\nLoading untouched source-held-out test data...")

    test = pd.read_csv(ARTIFACTS / "test.csv")
    test["Label"] = test["Label"].astype(str)

    with open(MODEL_DIR / "source_heldout_features.json") as f:
        features = json.load(f)

    with open(
        MODEL_DIR / "source_heldout_training_medians.json"
    ) as f:
        medians = json.load(f)

    X = prepare_features(test, features, medians)
    y = test["Label"].to_numpy()

    unknown_mask = np.isin(y, list(UNKNOWN_CLASSES))
    benign_mask = y == "BENIGN"
    known_attack_mask = ~(unknown_mask | benign_mask)

    print(f"Test rows: {len(test)}")
    print(f"Unknown attacks: {unknown_mask.sum()}")
    print(f"BENIGN: {benign_mask.sum()}")
    print(f"Known attacks: {known_attack_mask.sum()}")

    if known_attack_mask.any():
        raise ValueError(
            "This evaluator expects only BENIGN and held-out "
            "unknown classes in the test set."
        )

    if not unknown_mask.any() or not benign_mask.any():
        raise ValueError("Test data must contain unknown and BENIGN rows.")

    print("\nTest class distribution:")
    print(test["Label"].value_counts().to_string())

    print("\nLoading source-held-out models...")

    classifier = joblib.load(
        MODEL_DIR / "source_heldout_lightgbm.pkl"
    )

    encoder = joblib.load(
        MODEL_DIR / "source_heldout_label_encoder.pkl"
    )

    class_models = joblib.load(
        MODEL_DIR / "source_heldout_detector_models.pkl"
    )

    with open(
        MODEL_DIR / "source_heldout_detector_thresholds.json"
    ) as f:
        class_thresholds = json.load(f)

    print("\nRunning known-class classifier...")

    predicted_ids = classifier.predict(X.astype(np.float32))
    predicted_labels = encoder.inverse_transform(
        predicted_ids.astype(int)
    )

    print("\nClassifier predictions for unknown samples:")
    print(
        pd.Series(predicted_labels[unknown_mask])
        .value_counts()
        .to_string()
    )

    print("\nRunning class-conditional novelty detection...")

    novelty_flags = np.zeros(len(X), dtype=bool)
    supported_mask = np.zeros(len(X), dtype=bool)

    for class_name, model in class_models.items():
        indices = np.where(predicted_labels == class_name)[0]

        if len(indices) == 0:
            continue

        distances = mahalanobis_distance(
            X.iloc[indices],
            model["scaler"],
            model["covariance"],
        )

        threshold = float(
            class_thresholds["models"][class_name]["threshold"]
        )

        supported_mask[indices] = True
        novelty_flags[indices] = distances > threshold

    print(f"Supported predictions: {supported_mask.sum()}")
    print(f"Unsupported predictions: {(~supported_mask).sum()}")
    print(f"Novelty flags: {novelty_flags.sum()}")

    # Policy 1: conservative fusion.
    conservative = np.full(
        len(X),
        "NORMAL",
        dtype=object,
    )

    predicted_attack = predicted_labels != "BENIGN"
    conservative[predicted_attack] = "KNOWN_ATTACK"

    conservative_candidates = (
        (predicted_labels == "BENIGN")
        & novelty_flags
    )

    conservative[conservative_candidates] = "UNKNOWN_ATTACK"

    # Policy 2: novelty override.
    novelty_override = np.full(
        len(X),
        "NORMAL",
        dtype=object,
    )

    novelty_override[predicted_attack] = "KNOWN_ATTACK"
    novelty_override[novelty_flags] = "UNKNOWN_ATTACK"

    print("\nEvaluating both fusion policies...")

    conservative_results = evaluate_policy(
        "conservative",
        conservative,
        y,
        unknown_mask,
        benign_mask,
    )

    override_results = evaluate_policy(
        "novelty_override",
        novelty_override,
        y,
        unknown_mask,
        benign_mask,
    )

    results = {
        "experiment": "source_file_held_out_open_set",
        "test_rows": int(len(test)),
        "unknown_rows": int(unknown_mask.sum()),
        "benign_rows": int(benign_mask.sum()),
        "known_attack_rows": int(known_attack_mask.sum()),
        "known_attack_test_metrics": None,
        "supported_predictions": int(supported_mask.sum()),
        "unsupported_predictions": int((~supported_mask).sum()),
        "novelty_flags": int(novelty_flags.sum()),
        "classifier_prediction_distribution": {
            "unknown_samples": {
                str(k): int(v)
                for k, v in pd.Series(
                    predicted_labels[unknown_mask]
                ).value_counts().items()
            },
            "benign_samples": {
                str(k): int(v)
                for k, v in pd.Series(
                    predicted_labels[benign_mask]
                ).value_counts().items()
            },
        },
        "policies": {
            "conservative": conservative_results,
            "novelty_override": override_results,
        },
        "test_sources": [
            "Friday-WorkingHours-Morning.pcap_ISCX.csv",
            "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
        ],
        "warning": (
            "The test set contains no known attack samples. "
            "Known-attack test accuracy and known-attack-to-unknown "
            "rate cannot be measured in this experiment."
        ),
    }

    print("\nPOLICY COMPARISON")
    print("=" * 65)

    for result in [conservative_results, override_results]:
        print(f"\n{result['policy'].upper()}")
        print("-" * 40)
        print(
            f"Unknown precision: "
            f"{result['unknown_precision']:.4%}"
        )
        print(
            f"Unknown recall: "
            f"{result['unknown_recall']:.4%}"
        )
        print(f"Unknown F1: {result['unknown_f1']:.4f}")
        print(
            f"BENIGN false-positive rate: "
            f"{result['benign_false_positive_rate']:.4%}"
        )
        print(
            f"Unknown detected: "
            f"{result['true_unknown_detected']}"
        )
        print(
            f"Unknown missed: "
            f"{result['missed_unknown']}"
        )
        print(
            f"BENIGN false alarms: "
            f"{result['benign_false_alarms']}"
        )

        print("\nPer-unknown-class recall:")

        for class_name, metrics in result["per_unknown_class"].items():
            print(
                f"  {class_name}: "
                f"{metrics['detected_unknown']}/"
                f"{metrics['total']} "
                f"({metrics['unknown_recall']:.2%})"
            )

    output_path = MODEL_DIR / "source_heldout_evaluation.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\nEvaluation completed.")
    print(f"Report saved to: {output_path}")
    print("No models were retrained or modified.")
    print("Test data was not used for fitting or calibration.")


if __name__ == "__main__":
    main()
