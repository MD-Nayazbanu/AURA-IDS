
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


def describe_feature(values):
    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
        "q25": float(np.percentile(values, 25)),
        "q75": float(np.percentile(values, 75)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
    }


def main():
    print("Loading test and validation data...")

    test = pd.read_csv(BASE / "test.csv")
    validation = pd.read_csv(BASE / "validation.csv")

    test["Label"] = test["Label"].astype(str)
    validation["Label"] = validation["Label"].astype(str)

    with open(ROOT / "models" / "aura_selected_features.json") as f:
        features = json.load(f)

    with open(BASE / "training_medians.json") as f:
        medians = json.load(f)

    def prepare(df):
        X = df[features].astype(np.float64)
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(medians)

        if not np.isfinite(X.to_numpy()).all():
            raise ValueError("Non-finite feature values remain.")

        return X

    X_test = prepare(test)
    X_validation = prepare(validation)

    y_test = test["Label"].to_numpy()
    y_validation = validation["Label"].to_numpy()

    bot_mask = y_test == "Bot"
    benign_test_mask = y_test == "BENIGN"
    benign_validation_mask = y_validation == "BENIGN"

    X_bot = X_test.loc[bot_mask]
    X_benign = X_test.loc[benign_test_mask]
    X_benign_validation = X_validation.loc[benign_validation_mask]

    print(f"Bot test rows: {len(X_bot)}")
    print(f"BENIGN test rows: {len(X_benign)}")
    print(f"BENIGN validation rows: {len(X_benign_validation)}")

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

    print("\nAnalysing classifier predictions...")

    bot_probabilities = classifier.predict_proba(
        X_bot.astype(np.float32)
    )

    benign_probabilities = classifier.predict_proba(
        X_benign.astype(np.float32)
    )

    bot_predictions = encoder.inverse_transform(
        np.argmax(bot_probabilities, axis=1)
    )

    benign_predictions = encoder.inverse_transform(
        np.argmax(benign_probabilities, axis=1)
    )

    benign_index = list(encoder.classes_).index("BENIGN")

    bot_benign_confidence = bot_probabilities[:, benign_index]
    benign_benign_confidence = benign_probabilities[:, benign_index]

    print("\nBOT CLASSIFIER CONFIDENCE")
    print("=" * 60)

    print(
        "BENIGN probability:",
        describe_feature(bot_benign_confidence),
    )

    print("\nBENIGN TEST CLASSIFIER CONFIDENCE")
    print("=" * 60)

    print(
        "BENIGN probability:",
        describe_feature(benign_benign_confidence),
    )

    print("\nBOT PREDICTION DISTRIBUTION")
    print("=" * 60)

    print(
        pd.Series(bot_predictions)
        .value_counts()
        .to_string()
    )

    print("\nBENIGN TEST PREDICTION DISTRIBUTION")
    print("=" * 60)

    print(
        pd.Series(benign_predictions)
        .value_counts()
        .head(10)
        .to_string()
    )

    # --------------------------------------------------
    # Class-conditional distance for BENIGN predictions
    # --------------------------------------------------

    print("\nCalculating BENIGN class-conditional distances...")

    benign_model = class_models["BENIGN"]

    bot_distances = mahalanobis_distance(
        X_bot,
        benign_model["scaler"],
        benign_model["covariance"],
    )

    benign_test_distances = mahalanobis_distance(
        X_benign,
        benign_model["scaler"],
        benign_model["covariance"],
    )

    benign_validation_distances = mahalanobis_distance(
        X_benign_validation,
        benign_model["scaler"],
        benign_model["covariance"],
    )

    benign_threshold = float(
        thresholds["models"]["BENIGN"]["threshold"]
    )

    print("\nBENIGN CLASS-CONDITIONAL DISTANCE")
    print("=" * 60)

    print(f"Threshold: {benign_threshold:.8f}")

    print("\nBot distances:")
    print(describe_feature(bot_distances))

    print("\nBenign test distances:")
    print(describe_feature(benign_test_distances))

    print("\nBenign validation distances:")
    print(describe_feature(benign_validation_distances))

    bot_flagged = bot_distances > benign_threshold
    benign_flagged = (
        benign_test_distances > benign_threshold
    )

    print("\nNOVELTY DETECTION")
    print("=" * 60)

    print(
        f"Bot flagged: {bot_flagged.sum()}/{len(bot_flagged)} "
        f"({bot_flagged.mean():.4%})"
    )

    print(
        f"Benign test flagged: {benign_flagged.sum()}/"
        f"{len(benign_flagged)} "
        f"({benign_flagged.mean():.4%})"
    )

    # --------------------------------------------------
    # Feature-level comparison
    # --------------------------------------------------

    print("\nCOMPARING BOT AND BENIGN FEATURES")
    print("=" * 60)

    rows = []

    for feature in features:
        bot_values = X_bot[feature].to_numpy()
        benign_values = X_benign[feature].to_numpy()

        bot_median = float(np.median(bot_values))
        benign_median = float(np.median(benign_values))

        pooled_std = np.sqrt(
            (
                np.var(bot_values)
                + np.var(benign_values)
            ) / 2
        )

        standardized_difference = (
            (bot_median - benign_median) / pooled_std
            if pooled_std > 0 else 0.0
        )

        rows.append({
            "feature": feature,
            "bot_median": bot_median,
            "benign_median": benign_median,
            "median_difference": bot_median - benign_median,
            "standardized_difference": standardized_difference,
            "absolute_separation": abs(standardized_difference),
        })

    feature_comparison = pd.DataFrame(rows)

    feature_comparison = feature_comparison.sort_values(
        "absolute_separation",
        ascending=False,
    )

    print("\nTOP 15 FEATURES BY STANDARDIZED MEDIAN SEPARATION")
    print("=" * 100)

    print(
        feature_comparison.head(15).to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    # --------------------------------------------------
    # Per-feature distribution summaries
    # --------------------------------------------------

    distribution_rows = []

    for feature in features:
        distribution_rows.append({
            "feature": feature,
            "bot": describe_feature(
                X_bot[feature].to_numpy()
            ),
            "benign_test": describe_feature(
                X_benign[feature].to_numpy()
            ),
        })

    # --------------------------------------------------
    # Save diagnostic report
    # --------------------------------------------------

    report = {
        "bot_rows": int(len(X_bot)),
        "benign_test_rows": int(len(X_benign)),
        "benign_validation_rows": int(
            len(X_benign_validation)
        ),
        "bot_classifier_predictions": {
            str(k): int(v)
            for k, v in pd.Series(
                bot_predictions
            ).value_counts().items()
        },
        "bot_benign_probability": describe_feature(
            bot_benign_confidence
        ),
        "benign_test_benign_probability": describe_feature(
            benign_benign_confidence
        ),
        "benign_threshold": benign_threshold,
        "bot_mahalanobis_distance": describe_feature(
            bot_distances
        ),
        "benign_test_mahalanobis_distance": describe_feature(
            benign_test_distances
        ),
        "benign_validation_mahalanobis_distance": describe_feature(
            benign_validation_distances
        ),
        "bot_flagged": int(bot_flagged.sum()),
        "benign_test_flagged": int(
            benign_flagged.sum()
        ),
        "feature_comparison": feature_comparison.to_dict(
            orient="records"
        ),
        "feature_distributions": distribution_rows,
    }

    output_path = MODEL_DIR / "bot_detection_diagnostics.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    csv_path = MODEL_DIR / "bot_feature_comparison.csv"

    feature_comparison.to_csv(csv_path, index=False)

    print("\nDiagnostics completed.")
    print(f"JSON report: {output_path}")
    print(f"Feature comparison CSV: {csv_path}")
    print("\nNo model was retrained or modified.")


if __name__ == "__main__":
    main()
