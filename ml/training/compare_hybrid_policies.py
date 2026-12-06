
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "ml" / "training" / "artifacts"
MODEL_DIR = BASE / "open_set_model"

UNKNOWN_CLASSES = {
    "Bot",
    "Web Attack - Brute Force",
    "Web Attack - XSS",
    "Web Attack - Sql Injection",
}


def safe_rate(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def mahalanobis_distance(X, scaler, covariance):
    scaled = scaler.transform(X)
    centered = scaled - covariance.location_

    squared = np.einsum(
        "ij,jk,ik->i",
        centered,
        covariance.precision_,
        centered,
    )

    return np.sqrt(np.maximum(squared, 0))


def calculate_metrics(name, predictions, y, unknown_mask,
                      benign_mask, known_mask):
    detected_unknown = predictions == "UNKNOWN_ATTACK"

    true_unknown = int(np.sum(unknown_mask & detected_unknown))
    false_unknown_benign = int(
        np.sum(benign_mask & detected_unknown)
    )
    false_unknown_known = int(
        np.sum(known_mask & detected_unknown)
    )

    unknown_total = int(unknown_mask.sum())
    benign_total = int(benign_mask.sum())
    known_total = int(known_mask.sum())

    predicted_unknown = int(detected_unknown.sum())

    precision = safe_rate(true_unknown, predicted_unknown)
    recall = safe_rate(true_unknown, unknown_total)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    benign_fpr = safe_rate(
        false_unknown_benign, benign_total
    )

    known_unknown_rate = safe_rate(
        false_unknown_known, known_total
    )

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print(f"Unknown correctly detected: {true_unknown}")
    print(f"Unknown missed: {unknown_total - true_unknown}")
    print(f"Total UNKNOWN_ATTACK predictions: {predicted_unknown}")
    print(f"False unknown on BENIGN: {false_unknown_benign}")
    print(f"False unknown on known attacks: {false_unknown_known}")

    print(f"\nUnknown precision: {precision:.4%}")
    print(f"Unknown recall: {recall:.4%}")
    print(f"Unknown F1: {f1:.4f}")
    print(f"Benign false-positive rate: {benign_fpr:.4%}")
    print(f"Known-attack unknown rate: {known_unknown_rate:.4%}")

    per_class = {}

    print("\nPer-unknown-class detection:")

    for class_name in sorted(UNKNOWN_CLASSES):
        mask = y == class_name
        total = int(mask.sum())
        detected = int(np.sum(mask & detected_unknown))
        class_recall = safe_rate(detected, total)

        per_class[class_name] = {
            "total": total,
            "detected": detected,
            "missed": total - detected,
            "recall": class_recall,
        }

        print(
            f"{class_name}: {detected}/{total} "
            f"({class_recall:.4%})"
        )

    return {
        "unknown_detected": true_unknown,
        "unknown_missed": unknown_total - true_unknown,
        "unknown_predictions": predicted_unknown,
        "false_unknown_benign": false_unknown_benign,
        "false_unknown_known": false_unknown_known,
        "unknown_precision": precision,
        "unknown_recall": recall,
        "unknown_f1": f1,
        "benign_fpr": benign_fpr,
        "known_attack_unknown_rate": known_unknown_rate,
        "per_unknown_class": per_class,
        "outcome_counts": {
            label: int(np.sum(predictions == label))
            for label in [
                "NORMAL",
                "KNOWN_ATTACK",
                "UNKNOWN_ATTACK",
            ]
        },
    }


def main():
    print("Loading untouched test data...")

    test = pd.read_csv(BASE / "test.csv")
    test["Label"] = test["Label"].astype(str)

    with open(ROOT / "models" / "aura_selected_features.json") as f:
        features = json.load(f)

    with open(BASE / "training_medians.json") as f:
        medians = json.load(f)

    X = test[features].astype(np.float64)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(medians)

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Non-finite values remain in test features.")

    y = test["Label"].to_numpy()

    unknown_mask = np.isin(y, list(UNKNOWN_CLASSES))
    benign_mask = y == "BENIGN"
    known_mask = ~(unknown_mask | benign_mask)

    print(f"Test rows: {len(test)}")
    print(f"Unknown: {unknown_mask.sum()}")
    print(f"BENIGN: {benign_mask.sum()}")
    print(f"Known attacks: {known_mask.sum()}")

    print("\nLoading experimental models...")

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
        thresholds = json.load(f)

    print("\nPredicting known classes...")

    predicted_ids = classifier.predict(X.astype(np.float32))
    predicted_labels = encoder.inverse_transform(predicted_ids)

    novelty_flags = np.zeros(len(X), dtype=bool)
    supported = np.zeros(len(X), dtype=bool)

    print("Calculating class-conditional distances...")

    for class_name, model in class_models.items():
        indices = np.where(predicted_labels == class_name)[0]

        if len(indices) == 0:
            continue

        distances = mahalanobis_distance(
            X.iloc[indices],
            model["scaler"],
            model["covariance"],
        )

        threshold = thresholds["models"][class_name]["threshold"]

        supported[indices] = True
        novelty_flags[indices] = distances > threshold

    print(f"Supported predictions: {supported.sum()}")
    print(f"Unsupported predictions: {(~supported).sum()}")
    print(f"Novelty flags: {novelty_flags.sum()}")

    predicted_attack = predicted_labels != "BENIGN"

    # Policy 1: conservative fusion.
    conservative = np.full(
        len(X), "NORMAL", dtype=object
    )

    conservative[predicted_attack] = "KNOWN_ATTACK"

    conservative[
        (predicted_labels == "BENIGN") & novelty_flags
    ] = "UNKNOWN_ATTACK"

    # Policy 2: novelty detector can override any classifier prediction.
    override = np.full(
        len(X), "NORMAL", dtype=object
    )

    override[predicted_attack] = "KNOWN_ATTACK"
    override[novelty_flags] = "UNKNOWN_ATTACK"

    print("\nEvaluating conservative policy...")

    conservative_metrics = calculate_metrics(
        "POLICY 1 - CONSERVATIVE",
        conservative,
        y,
        unknown_mask,
        benign_mask,
        known_mask,
    )

    print("\nEvaluating novelty-override policy...")

    override_metrics = calculate_metrics(
        "POLICY 2 - NOVELTY OVERRIDE",
        override,
        y,
        unknown_mask,
        benign_mask,
        known_mask,
    )

    print("\n" + "=" * 65)
    print("SIDE-BY-SIDE COMPARISON")
    print("=" * 65)

    rows = []

    for policy, metrics in [
        ("Conservative", conservative_metrics),
        ("Novelty override", override_metrics),
    ]:
        rows.append({
            "Policy": policy,
            "Unknown recall (%)": round(
                metrics["unknown_recall"] * 100, 4
            ),
            "Unknown precision (%)": round(
                metrics["unknown_precision"] * 100, 4
            ),
            "Unknown F1": round(metrics["unknown_f1"], 4),
            "Benign FPR (%)": round(
                metrics["benign_fpr"] * 100, 4
            ),
            "Known-to-unknown (%)": round(
                metrics["known_attack_unknown_rate"] * 100, 4
            ),
        })

    comparison = pd.DataFrame(rows)
    print(comparison.to_string(index=False))

    report = {
        "test_rows": int(len(test)),
        "unknown_rows": int(unknown_mask.sum()),
        "benign_rows": int(benign_mask.sum()),
        "known_attack_rows": int(known_mask.sum()),
        "supported_predictions": int(supported.sum()),
        "unsupported_predictions": int((~supported).sum()),
        "novelty_flags": int(novelty_flags.sum()),
        "policies": {
            "conservative": conservative_metrics,
            "novelty_override": override_metrics,
        },
    }

    output_path = MODEL_DIR / "hybrid_policy_comparison.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\nComparison completed.")
    print(f"Report saved to: {output_path}")
    print("No models were retrained or modified.")
    print("No test data was used for model fitting or calibration.")


if __name__ == "__main__":
    main()
