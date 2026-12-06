
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "ml" / "training" / "artifacts"
MODEL_DIR = BASE / "open_set_model"


def calculate_overlap(a, b, bins=100):
    """Estimate histogram overlap after using shared bin boundaries."""
    combined = np.concatenate([a, b])

    low = float(np.min(combined))
    high = float(np.max(combined))

    if low == high:
        return 1.0

    edges = np.linspace(low, high, bins + 1)

    hist_a, _ = np.histogram(
        a, bins=edges, density=False
    )
    hist_b, _ = np.histogram(
        b, bins=edges, density=False
    )

    prob_a = hist_a / max(hist_a.sum(), 1)
    prob_b = hist_b / max(hist_b.sum(), 1)

    return float(np.minimum(prob_a, prob_b).sum())


def main():
    print("Loading untouched test dataset...")

    test = pd.read_csv(BASE / "test.csv")
    test["Label"] = test["Label"].astype(str)

    with open(
        ROOT / "models" / "aura_selected_features.json"
    ) as f:
        features = json.load(f)

    with open(BASE / "training_medians.json") as f:
        medians = json.load(f)

    bot_mask = test["Label"] == "Bot"
    benign_mask = test["Label"] == "BENIGN"

    bot = test.loc[bot_mask, features].copy()
    benign = test.loc[benign_mask, features].copy()

    for frame in (bot, benign):
        frame.replace(
            [np.inf, -np.inf], np.nan, inplace=True
        )
        frame.fillna(medians, inplace=True)

    print(f"Bot rows: {len(bot)}")
    print(f"BENIGN rows: {len(benign)}")
    print(f"Features: {len(features)}")

    if len(bot) == 0 or len(benign) == 0:
        raise ValueError("Bot or BENIGN test samples are missing.")

    print("\nAnalysing feature distributions...")

    rows = []

    for feature in features:
        bot_values = bot[feature].to_numpy(dtype=np.float64)
        benign_values = benign[feature].to_numpy(dtype=np.float64)

        # AUC uses Bot as the positive class.
        labels = np.concatenate([
            np.ones(len(bot_values), dtype=int),
            np.zeros(len(benign_values), dtype=int),
        ])

        values = np.concatenate([
            bot_values,
            benign_values,
        ])

        if np.unique(values).size < 2:
            auc = 0.5
            ks_statistic = 0.0
            ks_pvalue = 1.0
            overlap = 1.0
        else:
            auc = float(roc_auc_score(labels, values))

            ks_result = ks_2samp(
                bot_values,
                benign_values,
                alternative="two-sided",
                method="auto",
            )

            ks_statistic = float(ks_result.statistic)
            ks_pvalue = float(ks_result.pvalue)

            overlap = calculate_overlap(
                bot_values, benign_values
            )

        # AUC below 0.5 is also useful if direction is reversed.
        auc_separation = max(auc, 1.0 - auc)

        bot_median = float(np.median(bot_values))
        benign_median = float(np.median(benign_values))

        rows.append({
            "feature": feature,
            "bot_median": bot_median,
            "benign_median": benign_median,
            "median_difference": bot_median - benign_median,
            "roc_auc": auc,
            "auc_separation": auc_separation,
            "ks_statistic": ks_statistic,
            "ks_pvalue": ks_pvalue,
            "histogram_overlap": overlap,
        })

    results = pd.DataFrame(rows)

    results.sort_values(
        ["auc_separation", "ks_statistic"],
        ascending=False,
        inplace=True,
    )

    print("\nTOP 15 FEATURES BY ROC-AUC SEPARATION")
    print("=" * 115)

    print(
        results.head(15).to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\nTOP 15 FEATURES BY KS STATISTIC")
    print("=" * 115)

    ks_ranked = results.sort_values(
        "ks_statistic", ascending=False
    )

    print(
        ks_ranked.head(15).to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    # --------------------------------------------------
    # Feature quality summary
    # --------------------------------------------------

    excellent = int(
        (results["auc_separation"] >= 0.90).sum()
    )

    strong = int(
        (
            (results["auc_separation"] >= 0.80)
            & (results["auc_separation"] < 0.90)
        ).sum()
    )

    moderate = int(
        (
            (results["auc_separation"] >= 0.70)
            & (results["auc_separation"] < 0.80)
        ).sum()
    )

    weak = int(
        (results["auc_separation"] < 0.70).sum()
    )

    print("\nFEATURE SEPARABILITY SUMMARY")
    print("=" * 60)

    print(f"Excellent separation (AUC >= 0.90): {excellent}")
    print(f"Strong separation (0.80-0.90): {strong}")
    print(f"Moderate separation (0.70-0.80): {moderate}")
    print(f"Weak separation (< 0.70): {weak}")

    print(
        "\nNote: AUC separation uses max(AUC, 1-AUC), "
        "so either direction is considered useful."
    )

    print(
        "Histogram overlap is an approximate distribution "
        "overlap measure; lower values indicate better separation."
    )

    # --------------------------------------------------
    # Save results
    # --------------------------------------------------

    csv_path = MODEL_DIR / "bot_feature_separability.csv"
    json_path = MODEL_DIR / "bot_feature_separability.json"

    results.to_csv(csv_path, index=False)

    report = {
        "bot_rows": int(len(bot)),
        "benign_rows": int(len(benign)),
        "feature_count": len(features),
        "excellent_features": excellent,
        "strong_features": strong,
        "moderate_features": moderate,
        "weak_features": weak,
        "ranked_features": results.to_dict(
            orient="records"
        ),
        "methodology": {
            "positive_class": "Bot",
            "negative_class": "BENIGN",
            "auc": "Univariate ROC-AUC",
            "ks_test": "Two-sample Kolmogorov-Smirnov",
            "overlap": "Shared-bin histogram overlap",
            "test_data_used_for_training": False,
        },
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\nAnalysis completed.")
    print(f"CSV report: {csv_path}")
    print(f"JSON report: {json_path}")
    print("\nNo model was retrained or modified.")


if __name__ == "__main__":
    main()
