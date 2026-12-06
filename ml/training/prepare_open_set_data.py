
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "CICIDS2017"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "ml" / "training" / "artifacts"

SEED = 42
CHUNK_SIZE = 200_000

BENIGN_LIMIT = 100_000
KNOWN_LIMIT = 30_000
UNKNOWN_LIMIT = 100_000

UNKNOWN_LABELS = {
    "Bot",
    "Web Attack - Brute Force",
    "Web Attack - XSS",
    "Web Attack - Sql Injection",
}

LABEL_NORMALIZATION = {
    "Web Attack \ufffd Brute Force": "Web Attack - Brute Force",
    "Web Attack \ufffd XSS": "Web Attack - XSS",
    "Web Attack \ufffd Sql Injection": "Web Attack - Sql Injection",
}


def normalize_label(value):
    value = str(value).strip()
    return LABEL_NORMALIZATION.get(value, value)


def feature_group_ids(frame, features):
    # Factorize complete feature rows into shared group identifiers.
    return pd.MultiIndex.from_frame(frame[features]).factorize(sort=False)[0]


def split_groups(frame, features, seed):
    """Split feature groups without separating identical vectors."""

    groups = feature_group_ids(frame, features)

    if len(np.unique(groups)) < 3:
        raise ValueError("Not enough unique feature groups to split")

    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=seed,
    )

    train_idx, temporary_idx = next(
        first_split.split(frame, groups=groups)
    )

    temporary = frame.iloc[temporary_idx].copy()
    temporary_groups = groups[temporary_idx]

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=seed,
    )

    val_local, test_local = next(
        second_split.split(temporary, groups=temporary_groups)
    )

    return (
        frame.iloc[train_idx].copy(),
        temporary.iloc[val_local].copy(),
        temporary.iloc[test_local].copy(),
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(MODEL_DIR / "aura_selected_features.json") as f:
        features = json.load(f)

    if len(features) != 30:
        raise ValueError("Expected exactly 30 selected features")

    files = sorted(DATA_DIR.glob("*.csv"))

    if len(files) != 8:
        raise ValueError(
            f"Expected 8 CICIDS2017 files, found {len(files)}"
        )

    required = features + ["Label"]

    buckets = {}
    rng = np.random.default_rng(SEED)

    # Read and sample the original CICIDS2017 files.
    for file_index, path in enumerate(files, start=1):
        print(f"[{file_index}/{len(files)}] Reading {path.name}")

        for chunk in pd.read_csv(
            path,
            usecols=lambda c: c.strip() in required,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ):
            chunk.columns = chunk.columns.str.strip()
            chunk["Label"] = chunk["Label"].map(normalize_label)

            for label, group in chunk.groupby("Label"):
                if label in UNKNOWN_LABELS:
                    limit = UNKNOWN_LIMIT
                elif label == "BENIGN":
                    limit = BENIGN_LIMIT
                else:
                    limit = KNOWN_LIMIT

                group = group[features].copy()
                group = group.apply(pd.to_numeric, errors="coerce")
                group = group.replace([np.inf, -np.inf], np.nan)

                group["Label"] = label
                group["Source_File"] = path.name

                if len(group) > limit:
                    group = group.sample(
                        n=limit,
                        random_state=SEED,
                    )

                if label not in buckets:
                    buckets[label] = group
                else:
                    combined = pd.concat(
                        [buckets[label], group],
                        ignore_index=True,
                    )

                    if len(combined) > limit:
                        combined = combined.sample(
                            n=limit,
                            random_state=int(
                                rng.integers(0, 2**31 - 1)
                            ),
                        )

                    buckets[label] = combined

    if "BENIGN" not in buckets:
        raise ValueError("No BENIGN records found")

    for label in UNKNOWN_LABELS:
        if label not in buckets:
            raise ValueError(f"Missing unknown class: {label}")

    data = pd.concat(buckets.values(), ignore_index=True)
    data = data.sample(frac=1, random_state=SEED).reset_index(drop=True)

    print("\nSampled class distribution:")
    print(data["Label"].value_counts().to_string())

    # Group all records by their original 30-feature vectors.
    # Conflicting labels remain together.
    data["_Group"] = feature_group_ids(data, features)

    group_label_counts = (
        data.groupby("_Group")["Label"].nunique()
    )

    conflicting_groups = int((group_label_counts > 1).sum())
    conflicting_rows = int(
        group_label_counts[group_label_counts > 1].sum()
    )

    print("\nFeature-group audit:")
    print("Unique feature groups:", data["_Group"].nunique())
    print("Conflicting feature groups:", conflicting_groups)
    print("Distinct labels within conflicting groups:", conflicting_rows)

    # Unknown groups are assigned exclusively to testing.
    unknown_mask = data["Label"].isin(UNKNOWN_LABELS)

    unknown_groups = set(data.loc[unknown_mask, "_Group"])
    known_groups = set(data.loc[~unknown_mask, "_Group"])

    overlap = unknown_groups & known_groups

    if overlap:
        raise ValueError(
            "Feature vectors occur in both known and unknown classes. "
            "Cannot create a leakage-free known/unknown evaluation "
            "with these features. Resolve this explicitly."
        )

    known = data[~unknown_mask].copy()
    unknown_test = data[unknown_mask].copy()

    # Split known data by feature groups.
    train, val, known_test = split_groups(
        known,
        features,
        SEED,
    )

    test = pd.concat(
        [known_test, unknown_test],
        ignore_index=True,
    )

    # Remove internal group IDs before saving.
    for frame in (train, val, test):
        frame.drop(columns=["_Group"], inplace=True)

    # Imputation statistics are calculated from training only.
    medians = train[features].median()

    if medians.isna().any():
        raise ValueError(
            "Training data contains an entirely missing feature"
        )

    for frame in (train, val, test):
        frame.loc[:, features] = frame[features].fillna(medians)

    for frame in (train, val, test):
        if not np.isfinite(frame[features].to_numpy()).all():
            raise ValueError("Non-finite values remain after imputation")

    # Verify unknown-class isolation.
    assert not set(train["Label"]) & UNKNOWN_LABELS
    assert not set(val["Label"]) & UNKNOWN_LABELS
    assert UNKNOWN_LABELS.issubset(set(unknown_test["Label"]))

    # Final cross-split feature-group audit after imputation.
    group_sets = {}

    for name, frame in [
        ("train", train),
        ("validation", val),
        ("test", test),
    ]:
        group_sets[name] = set(pd.util.hash_pandas_object(frame[features], index=False).tolist())

    audit = {
        "train_validation_overlaps": len(
            group_sets["train"] & group_sets["validation"]
        ),
        "train_test_overlaps": len(
            group_sets["train"] & group_sets["test"]
        ),
        "validation_test_overlaps": len(
            group_sets["validation"] & group_sets["test"]
        ),
        "conflicting_feature_groups_before_split": conflicting_groups,
        "conflicting_rows_before_split": conflicting_rows,
    }

    if any(
        audit[key] != 0
        for key in [
            "train_validation_overlaps",
            "train_test_overlaps",
            "validation_test_overlaps",
        ]
    ):
        raise ValueError("Cross-split feature leakage detected")

    train.to_csv(OUTPUT_DIR / "train.csv", index=False)
    val.to_csv(OUTPUT_DIR / "validation.csv", index=False)
    test.to_csv(OUTPUT_DIR / "test.csv", index=False)

    medians.to_json(
        OUTPUT_DIR / "training_medians.json",
        indent=2,
    )

    with open(OUTPUT_DIR / "leakage_audit.json", "w") as f:
        json.dump(audit, f, indent=2)

    print("\nPreparation completed successfully.")
    print("Training rows:", len(train))
    print("Validation rows:", len(val))
    print("Test rows:", len(test))

    print("\nTest class distribution:")
    print(test["Label"].value_counts().to_string())

    print("\nLeakage audit:")
    print(json.dumps(audit, indent=2))

    print("\nOutput:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
