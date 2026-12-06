
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "ml" / "training" / "artifacts"
MODEL_DIR = BASE / "open_set_model"

UNKNOWN_CLASSES = {
    "Bot",
    "Web Attack - Brute Force",
    "Web Attack - XSS",
    "Web Attack - Sql Injection",
}

OUTCOMES = ["NORMAL", "KNOWN_ATTACK", "UNKNOWN_ATTACK"]


def prepare_features(df, features, medians):
    X = df[features].astype(np.float64)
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


def safe_rate(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def main():
    print("Loading untouched test data...")

    test = pd.read_csv(BASE / "test.csv")
    test["Label"] = test["Label"].astype(str)

    with open(ROOT / "models" / "aura_selected_features.json") as f:
        features = json.load(f)

    with open(BASE / "training_medians.json") as f:
        medians = json.load(f)

    X = prepare_features(test, features, medians)
    y = test["Label"].to_numpy()

    unknown_mask = np.isin(y, list(UNKNOWN_CLASSES))
    benign_mask = y == "BENIGN"
    known_attack_mask = (~unknown_mask) & (~benign_mask)

    print(f"Test rows: {len(test)}")
    print(f"Unknown attacks: {unknown_mask.sum()}")
    print(f"BENIGN: {benign_mask.sum()}")
    print(f"Known attacks: {known_attack_mask.sum()}")

    print("\nLoading models...")

    classifier = joblib.load(
        MODEL_DIR / "open_set_lightgbm.pkl"
    )
    encoder = joblib.load(
        MODEL_DIR / "open_set_label_encoder.pkl"
    )

    class_models = joblib.load(
        MODEL_DIR / "class_conditional_models.pkl"
    )

    with open(
        MODEL_DIR / "class_conditional_thresholds.json"
    ) as f:
        class_thresholds = json.load(f)

    print("\nRunning known-class classifier...")

    predicted_ids = classifier.predict(X.astype(np.float32))
    predicted_labels = encoder.inverse_transform(predicted_ids)

    classifier_correct = predicted_labels == y

    known_classifier_accuracy = safe_rate(
        np.sum(classifier_correct & known_attack_mask),
        np.sum(known_attack_mask),
    )

    print(
        "Known-attack classifier accuracy: "
        f"{known_classifier_accuracy:.4%}"
    )

    print("\nRunning class-conditional novelty detector...")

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

    unsupported_mask = ~supported_mask

    print(f"Supported predictions: {supported_mask.sum()}")
    print(f"Unsupported predictions: {unsupported_mask.sum()}")

    # --------------------------------------------------
    # Hybrid decision fusion
    # --------------------------------------------------

    print("\nApplying hybrid decision fusion...")

    final_predictions = np.full(
        len(X),
        "NORMAL",
        dtype=object,
    )

    predicted_attack = predicted_labels != "BENIGN"

    # Preserve named known attacks.
    final_predictions[predicted_attack] = "KNOWN_ATTACK"

    # Only BENIGN predictions can be promoted to UNKNOWN_ATTACK.
    unknown_candidates = (
        (predicted_labels == "BENIGN")
        & novelty_flags
    )

    final_predictions[unknown_candidates] = "UNKNOWN_ATTACK"

    # --------------------------------------------------
    # Overall outcome counts
    # --------------------------------------------------

    print("\nHYBRID SYSTEM OUTCOME COUNTS")
    print("=" * 55)

    for outcome in OUTCOMES:
        count = int(np.sum(final_predictions == outcome))
        print(f"{outcome}: {count}")

    # --------------------------------------------------
    # Actual class group versus system outcome
    # --------------------------------------------------

    actual_groups = np.full(
        len(y),
        "KNOWN_ATTACK",
        dtype=object,
    )

    actual_groups[benign_mask] = "NORMAL"
    actual_groups[unknown_mask] = "UNKNOWN_ATTACK"

    print("\nSYSTEM-LEVEL CONFUSION MATRIX")
    print("=" * 55)

    matrix = confusion_matrix(
        actual_groups,
        final_predictions,
        labels=OUTCOMES,
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=[f"Actual {x}" for x in OUTCOMES],
        columns=[f"Predicted {x}" for x in OUTCOMES],
    )

    print(matrix_df.to_string())

    # --------------------------------------------------
    # System-level metrics
    # --------------------------------------------------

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

    false_unknown_known = int(
        np.sum(
            known_attack_mask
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

    known_as_normal = int(
        np.sum(
            known_attack_mask
            & (final_predictions == "NORMAL")
        )
    )

    unknown_output_count = int(
        np.sum(final_predictions == "UNKNOWN_ATTACK")
    )

    system_unknown_precision = safe_rate(
        true_unknown,
        unknown_output_count,
    )

    system_unknown_recall = safe_rate(
        true_unknown,
        int(unknown_mask.sum()),
    )

    system_unknown_f1 = (
        2 * system_unknown_precision * system_unknown_recall
        / (system_unknown_precision + system_unknown_recall)
        if system_unknown_precision + system_unknown_recall
        else 0.0
    )

    benign_fpr = safe_rate(
        benign_false_alarms,
        int(benign_mask.sum()),
    )

    known_attack_unknown_rate = safe_rate(
        false_unknown_known,
        int(known_attack_mask.sum()),
    )

    known_attack_miss_rate = safe_rate(
        known_as_normal,
        int(known_attack_mask.sum()),
    )

    print("\nSYSTEM-LEVEL UNKNOWN DETECTION METRICS")
    print("=" * 55)

    print(f"Unknown correctly detected: {true_unknown}")
    print(f"Unknown missed: {missed_unknown}")
    print(f"Known attacks incorrectly called unknown: {false_unknown_known}")
    print(f"Benign incorrectly called unknown: {false_unknown_benign}")

    print(f"\nUnknown precision: {system_unknown_precision:.4%}")
    print(f"Unknown recall: {system_unknown_recall:.4%}")
    print(f"Unknown F1: {system_unknown_f1:.4f}")
    print(f"Benign false-positive rate: {benign_fpr:.4%}")
    print(
        "Known attacks incorrectly called unknown: "
        f"{known_attack_unknown_rate:.4%}"
    )
    print(
        "Known attacks missed as NORMAL: "
        f"{known_attack_miss_rate:.4%}"
    )

    # --------------------------------------------------
    # Per-unknown-class results
    # --------------------------------------------------

    print("\nPER-UNKNOWN-CLASS SYSTEM RESULTS")
    print("=" * 65)

    per_class = {}

    for class_name in sorted(UNKNOWN_CLASSES):
        mask = y == class_name
        total = int(mask.sum())

        normal = int(
            np.sum(mask & (final_predictions == "NORMAL"))
        )

        known_attack = int(
            np.sum(mask & (final_predictions == "KNOWN_ATTACK"))
        )

        unknown_attack = int(
            np.sum(mask & (final_predictions == "UNKNOWN_ATTACK"))
        )

        recall = safe_rate(unknown_attack, total)

        per_class[class_name] = {
            "total": total,
            "normal": normal,
            "known_attack": known_attack,
            "unknown_attack": unknown_attack,
            "unknown_recall": recall,
        }

        print(
            f"\n{class_name} (total={total})"
        )
        print(f"  NORMAL: {normal}")
        print(f"  KNOWN_ATTACK: {known_attack}")
        print(f"  UNKNOWN_ATTACK: {unknown_attack}")
        print(f"  Unknown recall: {recall:.4%}")

    # --------------------------------------------------
    # Known-attack classification report
    # --------------------------------------------------

    print("\nKNOWN-ATTACK CLASSIFIER REPORT")
    print("=" * 65)

    print(
        classification_report(
            y[known_attack_mask],
            predicted_labels[known_attack_mask],
            labels=encoder.classes_,
            zero_division=0,
        )
    )

    # --------------------------------------------------
    # Save report
    # --------------------------------------------------

    report = {
        "test_rows": int(len(test)),
        "unknown_rows": int(unknown_mask.sum()),
        "benign_rows": int(benign_mask.sum()),
        "known_attack_rows": int(known_attack_mask.sum()),
        "known_classifier_accuracy": known_classifier_accuracy,
        "supported_predictions": int(supported_mask.sum()),
        "unsupported_predictions": int(unsupported_mask.sum()),
        "system_unknown_precision": system_unknown_precision,
        "system_unknown_recall": system_unknown_recall,
        "system_unknown_f1": system_unknown_f1,
        "benign_false_positive_rate": benign_fpr,
        "known_attack_unknown_rate": known_attack_unknown_rate,
        "known_attack_miss_rate": known_attack_miss_rate,
        "true_unknown_detected": true_unknown,
        "missed_unknown": missed_unknown,
        "false_unknown_benign": false_unknown_benign,
        "false_unknown_known": false_unknown_known,
        "hybrid_outcome_counts": {
            outcome: int(np.sum(final_predictions == outcome))
            for outcome in OUTCOMES
        },
        "per_unknown_class": per_class,
        "confusion_matrix": {
            "labels": OUTCOMES,
            "matrix": matrix.tolist(),
        },
    }

    output_path = MODEL_DIR / "hybrid_fusion_evaluation.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\nEvaluation completed.")
    print(f"Report saved to: {output_path}")
    print("No models were retrained or modified.")
    print("Test data was not used for model fitting or calibration.")


if __name__ == "__main__":
    main()
