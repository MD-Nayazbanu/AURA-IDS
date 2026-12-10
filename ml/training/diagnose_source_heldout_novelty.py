
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "ml" / "training" / "artifacts" / "source_heldout"
MODEL_DIR = ARTIFACTS / "open_set_model"

OUTPUT_CSV = MODEL_DIR / "novelty_diagnostic_by_class.csv"
OUTPUT_JSON = MODEL_DIR / "novelty_diagnostic_summary.json"

UNKNOWN_CLASSES = {
    "Bot",
    "Web Attack - Brute Force",
    "Web Attack - XSS",
    "Web Attack - Sql Injection",
}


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


def main():
    print("SOURCE-HELD-OUT NOVELTY DIAGNOSTICS")
    print("==================================")

    print("\nLoading test data and artifacts...")

    test = pd.read_csv(ARTIFACTS / "test.csv")
    test["Label"] = test["Label"].astype(str)

    with open(MODEL_DIR / "source_heldout_features.json") as f:
        features = json.load(f)

    with open(
        MODEL_DIR / "source_heldout_training_medians.json"
    ) as f:
        medians = json.load(f)

    with open(
        MODEL_DIR / "source_heldout_detector_thresholds.json"
    ) as f:
        thresholds = json.load(f)

    classifier = joblib.load(
        MODEL_DIR / "source_heldout_lightgbm.pkl"
    )

    encoder = joblib.load(
        MODEL_DIR / "source_heldout_label_encoder.pkl"
    )

    class_models = joblib.load(
        MODEL_DIR / "source_heldout_detector_models.pkl"
    )

    X = prepare_features(test, features, medians)
    y = test["Label"].to_numpy()

    print(f"Test rows: {len(test)}")

    print("\nRunning classifier...")
    predicted_ids = classifier.predict(X.astype(np.float32))
    predicted_labels = encoder.inverse_transform(
        predicted_ids.astype(int)
    )

    novelty_flags = np.zeros(len(X), dtype=bool)
    distances_all = np.full(len(X), np.nan)
    thresholds_all = np.full(len(X), np.nan)

    print("\nCalculating class-conditional distances...")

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
            thresholds["models"][class_name]["threshold"]
        )

        distances_all[indices] = distances
        thresholds_all[indices] = threshold
        novelty_flags[indices] = distances > threshold

    supported = np.isfinite(distances_all)

    if not supported.all():
        raise ValueError(
            f"Unsupported predictions found: {(~supported).sum()}"
        )

    diagnostic = pd.DataFrame({
        "actual_label": y,
        "predicted_class": predicted_labels,
        "novelty_flag": novelty_flags,
        "distance": distances_all,
        "threshold": thresholds_all,
        "distance_threshold_ratio": (
            distances_all / thresholds_all
        ),
    })

    diagnostic["actual_group"] = np.where(
        diagnostic["actual_label"] == "BENIGN",
        "BENIGN",
        np.where(
            diagnostic["actual_label"].isin(UNKNOWN_CLASSES),
            "UNKNOWN",
            "OTHER",
        ),
    )

    # Detailed counts by actual label, predicted class and flag.
    grouped = (
        diagnostic.groupby(
            [
                "actual_group",
                "actual_label",
                "predicted_class",
                "novelty_flag",
            ],
            observed=True,
        )
        .agg(
            samples=("novelty_flag", "size"),
            mean_distance=("distance", "mean"),
            median_distance=("distance", "median"),
            mean_threshold_ratio=(
                "distance_threshold_ratio",
                "mean",
            ),
        )
        .reset_index()
    )

    grouped.to_csv(OUTPUT_CSV, index=False)

    # Overall behavior of each predicted-class detector.
    class_summary = []

    for class_name, group in diagnostic.groupby("predicted_class"):
        benign = group["actual_group"] == "BENIGN"
        unknown = group["actual_group"] == "UNKNOWN"
        flags = group["novelty_flag"]

        class_summary.append({
            "predicted_class": str(class_name),
            "total_samples": int(len(group)),
            "novelty_flags": int(flags.sum()),
            "novelty_rate": float(flags.mean()),
            "benign_samples": int(benign.sum()),
            "benign_flags": int((benign & flags).sum()),
            "benign_flag_rate": (
                float((benign & flags).sum() / benign.sum())
                if benign.sum() else None
            ),
            "unknown_samples": int(unknown.sum()),
            "unknown_flags": int((unknown & flags).sum()),
            "unknown_flag_rate": (
                float((unknown & flags).sum() / unknown.sum())
                if unknown.sum() else None
            ),
            "median_distance": float(group["distance"].median()),
            "median_threshold_ratio": float(
                group["distance_threshold_ratio"].median()
            ),
        })

    class_summary.sort(
        key=lambda item: item["novelty_flags"],
        reverse=True,
    )

    # Per-unknown-family detection behavior.
    unknown_summary = []

    for actual_class in sorted(UNKNOWN_CLASSES):
        class_data = diagnostic[
            diagnostic["actual_label"] == actual_class
        ]

        unknown_summary.append({
            "actual_class": actual_class,
            "total": int(len(class_data)),
            "novelty_detected": int(
                class_data["novelty_flag"].sum()
            ),
            "novelty_recall": (
                float(class_data["novelty_flag"].mean())
                if len(class_data) else None
            ),
            "predicted_class_distribution": {
                str(k): int(v)
                for k, v in (
                    class_data["predicted_class"]
                    .value_counts()
                    .items()
                )
            },
            "detected_by_predicted_class": {
                str(k): int(v)
                for k, v in (
                    class_data[
                        class_data["novelty_flag"]
                    ]["predicted_class"]
                    .value_counts()
                    .items()
                )
            },
        })

    summary = {
        "experiment": "source_file_held_out_novelty_diagnostics",
        "test_rows": int(len(test)),
        "supported_predictions": int(supported.sum()),
        "novelty_flags": int(novelty_flags.sum()),
        "class_detector_summary": class_summary,
        "unknown_family_summary": unknown_summary,
        "notes": [
            "No models were retrained or modified.",
            "Test data was not used for fitting or calibration.",
            "Distances use the same class-conditional logic as the evaluator.",
        ],
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("\nNOVELTY FLAGS BY PREDICTED CLASS")
    print("================================")

    for item in class_summary:
        print(
            f"{item['predicted_class']}: "
            f"{item['novelty_flags']}/{item['total_samples']} "
            f"({item['novelty_rate']:.2%}) | "
            f"BENIGN flags: {item['benign_flags']} | "
            f"Unknown flags: {item['unknown_flags']}"
        )

    print("\nUNKNOWN FAMILY DIAGNOSTICS")
    print("==========================")

    for item in unknown_summary:
        recall = item["novelty_recall"]
        recall_text = f"{recall:.2%}" if recall is not None else "N/A"

        print(
            f"{item['actual_class']}: "
            f"{item['novelty_detected']}/{item['total']} "
            f"({recall_text})"
        )
        print(
            "  Predicted as:",
            item["predicted_class_distribution"],
        )
        print(
            "  Detected through:",
            item["detected_by_predicted_class"],
        )

    print("\nDiagnostic reports saved:")
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)
    print("\nNo models were retrained or modified.")


if __name__ == "__main__":
    main()
