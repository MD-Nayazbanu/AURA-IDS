
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "CICIDS2017"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "ml" / "training" / "artifacts" / "source_heldout"

SEED = 42
CHUNK_SIZE = 200_000

BENIGN_LIMIT = 100_000
KNOWN_LIMIT = 30_000
UNKNOWN_LIMIT = 100_000

TEST_FILES = {
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
}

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

LABELS = [
    "BENIGN",
    "Bot",
    "DDoS",
    "DoS GoldenEye",
    "DoS Hulk",
    "DoS Slowhttptest",
    "DoS slowloris",
    "FTP-Patator",
    "Heartbleed",
    "Infiltration",
    "PortScan",
    "SSH-Patator",
    "Web Attack - Brute Force",
    "Web Attack - Sql Injection",
    "Web Attack - XSS",
]

LABEL_TO_CODE = {
    label: index for index, label in enumerate(LABELS)
}

LABEL_TO_BIT = {
    label: 1 << index for index, label in enumerate(LABELS)
}


def normalize_label(value):
    value = str(value).strip()
    return LABEL_NORMALIZATION.get(value, value)


def sample_limit(label):
    if label in UNKNOWN_LABELS:
        return UNKNOWN_LIMIT
    if label == "BENIGN":
        return BENIGN_LIMIT
    return KNOWN_LIMIT


def load_features():
    with open(MODEL_DIR / "aura_selected_features.json",
              encoding="utf-8") as file:
        features = json.load(file)

    if len(features) != 30:
        raise ValueError("Expected exactly 30 selected features")

    return features


def prepare_chunk(chunk, features, source_name, counters):
    chunk.columns = chunk.columns.str.strip()
    chunk["Label"] = chunk["Label"].map(normalize_label)

    values = chunk[features].apply(
        pd.to_numeric,
        errors="coerce",
    )

    values = values.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    valid = values.notna().all(axis=1)

    counters["invalid_feature_rows"][source_name] += int(
        (~valid).sum()
    )

    values = values.loc[valid].copy()
    labels = chunk.loc[valid, "Label"].astype(str)

    unknown_labels = set(labels) - set(LABEL_TO_CODE)

    if unknown_labels:
        raise ValueError(
            f"Unexpected labels in {source_name}: {unknown_labels}"
        )

    hashes = pd.util.hash_pandas_object(
        values,
        index=False,
    ).to_numpy(dtype=np.uint64)

    result = values.reset_index(drop=True)
    result["Label"] = labels.reset_index(drop=True)
    result["Source_File"] = source_name
    result["_Hash"] = hashes
    result["_LabelCode"] = (
        result["Label"].map(LABEL_TO_CODE).astype(np.uint8)
    )

    return result


def update_sample_buckets(buckets, frame, rng):
    for label, group in frame.groupby("Label"):
        limit = sample_limit(label)

        if len(group) > limit:
            group = group.sample(
                n=limit,
                random_state=SEED,
            )

        if label not in buckets:
            buckets[label] = group.copy()
        else:
            combined = pd.concat(
                [buckets[label], group],
                ignore_index=True,
            )

            if len(combined) > limit:
                selected = rng.choice(
                    len(combined),
                    size=limit,
                    replace=False,
                )
                combined = combined.iloc[selected].copy()

            buckets[label] = combined


def detect_conflicting_hashes(hash_parts, label_parts):
    if not hash_parts:
        return set()

    all_hashes = np.concatenate(hash_parts)
    all_labels = np.concatenate(label_parts)

    if len(all_hashes) == 0:
        return set()

    order = np.argsort(all_hashes, kind="mergesort")

    sorted_hashes = all_hashes[order]
    sorted_labels = all_labels[order]

    starts = np.r_[
        0,
        np.flatnonzero(
            sorted_hashes[1:] != sorted_hashes[:-1]
        ) + 1,
    ]

    minimum_labels = np.minimum.reduceat(
        sorted_labels,
        starts,
    )

    maximum_labels = np.maximum.reduceat(
        sorted_labels,
        starts,
    )

    conflicting = minimum_labels != maximum_labels

    return set(
        int(value)
        for value in sorted_hashes[starts[conflicting]]
    )


def split_training_data(data):
    groups = data["_Hash"].to_numpy(dtype=np.uint64)

    if len(np.unique(groups)) < 3:
        raise ValueError("Not enough unique feature groups")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=SEED,
    )

    train_idx, val_idx = next(
        splitter.split(data, groups=groups)
    )

    return (
        data.iloc[train_idx].copy(),
        data.iloc[val_idx].copy(),
    )


def main():
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {OUTPUT_DIR}\n"
            "Preserve existing results. Choose a new output directory "
            "before running another experiment."
        )

    features = load_features()

    files = sorted(DATA_DIR.glob("*.csv"))

    if len(files) != 8:
        raise ValueError(
            f"Expected 8 CICIDS2017 files, found {len(files)}"
        )

    file_names = {path.name for path in files}

    if not TEST_FILES.issubset(file_names):
        raise ValueError("One or more held-out test files are missing")

    train_files = [
        path for path in files
        if path.name not in TEST_FILES
    ]

    test_files = [
        path for path in files
        if path.name in TEST_FILES
    ]

    required = features + ["Label"]

    rng = np.random.default_rng(SEED)

    counters = {
        "invalid_feature_rows": Counter(),
        "cross_boundary_rows_excluded": Counter(),
        "cross_boundary_hashes": set(),
        "test_conflict_rows_excluded": Counter(),
    }

    test_buckets = {}

    # ---------------------------------------------------------
    # PHASE 1: Read held-out test sources first.
    # Build a hash-to-label index using ALL valid test rows.
    # Sampling is performed separately.
    # ---------------------------------------------------------

    print("\nPHASE 1: Indexing held-out test sources")

    test_hash_label_masks = {}

    for file_index, path in enumerate(test_files, start=1):
        print(
            f"[{file_index}/{len(test_files)}] "
            f"Reading {path.name}"
        )

        for chunk in pd.read_csv(
            path,
            usecols=lambda c: c.strip() in required,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ):
            frame = prepare_chunk(
                chunk,
                features,
                path.name,
                counters,
            )

            hashes = frame["_Hash"].to_numpy(dtype=np.uint64)
            labels = frame["Label"].to_numpy()

            for hash_value, label in zip(hashes, labels):
                key = int(hash_value)
                bit = LABEL_TO_BIT[label]

                test_hash_label_masks[key] = (
                    test_hash_label_masks.get(key, 0) | bit
                )

            update_sample_buckets(
                test_buckets,
                frame,
                rng,
            )

    test_hashes = set(test_hash_label_masks)

    print("\nUnique held-out feature vectors:", len(test_hashes))

    # ---------------------------------------------------------
    # PHASE 2: Read training sources.
    # Exclude every training row whose vector occurs in test.
    # Retain hashes and labels for a full training-conflict audit.
    # ---------------------------------------------------------

    print("\nPHASE 2: Preparing training sources")

    train_buckets = {}
    train_hash_parts = []
    train_label_parts = []

    for file_index, path in enumerate(train_files, start=1):
        print(
            f"[{file_index}/{len(train_files)}] "
            f"Reading {path.name}"
        )

        for chunk in pd.read_csv(
            path,
            usecols=lambda c: c.strip() in required,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ):
            frame = prepare_chunk(
                chunk,
                features,
                path.name,
                counters,
            )

            hashes = frame["_Hash"].to_numpy(dtype=np.uint64)
            labels = frame["Label"].to_numpy()

            overlap = np.fromiter(
                (int(value) in test_hashes for value in hashes),
                dtype=bool,
                count=len(hashes),
            )

            # Update test-side label masks for every crossing row.
            for hash_value, label in zip(
                hashes[overlap],
                labels[overlap],
            ):
                key = int(hash_value)

                test_hash_label_masks[key] |= LABEL_TO_BIT[label]

                counters["cross_boundary_rows_excluded"][
                    f"{path.name} | {label}"
                ] += 1

                counters["cross_boundary_hashes"].add(key)

            counters["cross_boundary_rows_excluded"][
                "__TOTAL__"
            ] += int(overlap.sum())

            # Only non-overlapping rows can enter training.
            clean = frame.loc[~overlap].copy()

            if clean.empty:
                continue

            train_hash_parts.append(
                clean["_Hash"].to_numpy(dtype=np.uint64)
            )

            train_label_parts.append(
                clean["_LabelCode"].to_numpy(dtype=np.uint8)
            )

            update_sample_buckets(
                train_buckets,
                clean,
                rng,
            )

    # ---------------------------------------------------------
    # PHASE 3: Detect conflicting feature vectors.
    # Training conflicts are detected across all eligible
    # training rows, not merely the sampled training records.
    # Test conflicts include labels from both test and training
    # sources.
    # ---------------------------------------------------------

    print("\nPHASE 3: Detecting conflicting labels")

    train_conflict_hashes = detect_conflicting_hashes(
        train_hash_parts,
        train_label_parts,
    )

    test_conflict_hashes = {
        key
        for key, mask in test_hash_label_masks.items()
        if mask & (mask - 1)
    }

    print(
        "Conflicting training vectors:",
        len(train_conflict_hashes),
    )

    print(
        "Conflicting test vectors:",
        len(test_conflict_hashes),
    )

    train_data = pd.concat(
        list(train_buckets.values()),
        ignore_index=True,
    )

    test_data = pd.concat(
        list(test_buckets.values()),
        ignore_index=True,
    )

    train_before = len(train_data)
    test_before = len(test_data)

    train_data = train_data[
        ~train_data["_Hash"].isin(train_conflict_hashes)
    ].copy()

    test_data = test_data[
        ~test_data["_Hash"].isin(test_conflict_hashes)
    ].copy()

    train_conflict_rows_removed = train_before - len(train_data)
    test_conflict_rows_removed = test_before - len(test_data)

    # Count test exclusions by label.
    excluded_test = test_buckets
    conflict_test_rows = pd.concat(
        list(excluded_test.values()),
        ignore_index=True,
    )

    conflict_test_rows = conflict_test_rows[
        conflict_test_rows["_Hash"].isin(test_conflict_hashes)
    ]

    for label, count in conflict_test_rows["Label"].value_counts().items():
        counters["test_conflict_rows_excluded"][label] = int(count)

    # ---------------------------------------------------------
    # PHASE 4: Validate source and class isolation.
    # ---------------------------------------------------------

    if train_data.empty or test_data.empty:
        raise ValueError("Training or test dataset is empty")

    if set(train_data["Label"]) & UNKNOWN_LABELS:
        raise ValueError("Unknown class entered training data")

    missing_unknown = UNKNOWN_LABELS - set(test_data["Label"])

    if missing_unknown:
        raise ValueError(
            f"Unknown classes missing from test: {missing_unknown}"
        )

    unexpected_test_labels = (
        set(test_data["Label"]) - UNKNOWN_LABELS - {"BENIGN"}
    )

    if unexpected_test_labels:
        raise ValueError(
            "Unexpected known attack labels in held-out test sources: "
            f"{unexpected_test_labels}"
        )

    # ---------------------------------------------------------
    # PHASE 5: Group-based training/validation split.
    # ---------------------------------------------------------

    train, validation = split_training_data(train_data)

    # Drop internal columns before saving.
    internal_columns = ["_Hash", "_LabelCode"]

    for frame in (train, validation, test_data):
        frame.drop(
            columns=internal_columns,
            inplace=True,
        )

    # ---------------------------------------------------------
    # PHASE 6: Calculate medians from training only.
    # ---------------------------------------------------------

    medians = train[features].median()

    if medians.isna().any():
        raise ValueError(
            "Training data contains an entirely missing feature"
        )

    for frame in (train, validation, test_data):
        frame.loc[:, features] = frame[features].fillna(medians)

        if not np.isfinite(
            frame[features].to_numpy(dtype=np.float64)
        ).all():
            raise ValueError("Non-finite feature values remain")

    # ---------------------------------------------------------
    # PHASE 7: Final cross-split duplicate audit.
    # ---------------------------------------------------------

    def hash_set(frame):
        return set(
            pd.util.hash_pandas_object(
                frame[features],
                index=False,
            ).to_numpy(dtype=np.uint64)
        )

    train_hashes = hash_set(train)
    validation_hashes = hash_set(validation)
    final_test_hashes = hash_set(test_data)

    final_audit = {
        "train_validation_overlaps": len(
            train_hashes & validation_hashes
        ),
        "train_test_overlaps": len(
            train_hashes & final_test_hashes
        ),
        "validation_test_overlaps": len(
            validation_hashes & final_test_hashes
        ),
    }

    if any(final_audit.values()):
        raise ValueError(
            "Final cross-split feature overlap detected: "
            f"{final_audit}"
        )

    # ---------------------------------------------------------
    # PHASE 8: Save into a new experiment directory.
    # ---------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train.to_csv(OUTPUT_DIR / "train.csv", index=False)
    validation.to_csv(
        OUTPUT_DIR / "validation.csv",
        index=False,
    )
    test_data.to_csv(
        OUTPUT_DIR / "test.csv",
        index=False,
    )

    medians.to_json(
        OUTPUT_DIR / "training_medians.json",
        indent=2,
    )

    audit = {
        "experiment": "source_file_held_out_open_set",
        "feature_count": len(features),
        "hash_method": "pandas hash_pandas_object, uint64",
        "train_source_files": [
            path.name for path in train_files
        ],
        "test_source_files": [
            path.name for path in test_files
        ],
        "unknown_labels": sorted(UNKNOWN_LABELS),
        "sampling_limits": {
            "BENIGN": BENIGN_LIMIT,
            "known_attack_per_class": KNOWN_LIMIT,
            "unknown_attack_per_class": UNKNOWN_LIMIT,
        },
        "unique_test_source_vectors": len(test_hashes),
        "cross_boundary_unique_vectors": len(
            counters["cross_boundary_hashes"]
        ),
        "cross_boundary_training_rows_excluded": dict(
            counters["cross_boundary_rows_excluded"]
        ),
        "training_conflicting_vectors_excluded": len(
            train_conflict_hashes
        ),
        "training_conflicting_sample_rows_removed": (
            train_conflict_rows_removed
        ),
        "test_conflicting_vectors_excluded": len(
            test_conflict_hashes
        ),
        "test_conflicting_sample_rows_removed": (
            test_conflict_rows_removed
        ),
        "test_conflicting_rows_by_label": dict(
            counters["test_conflict_rows_excluded"]
        ),
        "invalid_feature_rows_skipped": dict(
            counters["invalid_feature_rows"]
        ),
        "final_cross_split_audit": final_audit,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test_data),
        "train_class_distribution": {
            str(k): int(v)
            for k, v in train["Label"].value_counts().items()
        },
        "validation_class_distribution": {
            str(k): int(v)
            for k, v in validation["Label"].value_counts().items()
        },
        "test_class_distribution": {
            str(k): int(v)
            for k, v in test_data["Label"].value_counts().items()
        },
    }

    with open(
        OUTPUT_DIR / "source_heldout_audit.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(audit, file, indent=2)

    print("\nSOURCE-FILE-HELD-OUT PREPARATION COMPLETE")
    print("=" * 60)

    print("\nTraining rows:", len(train))
    print("Validation rows:", len(validation))
    print("Test rows:", len(test_data))

    print("\nTest class distribution:")
    print(test_data["Label"].value_counts().to_string())

    print("\nFinal cross-split audit:")
    print(json.dumps(final_audit, indent=2))

    print("\nFull audit:")
    print(OUTPUT_DIR / "source_heldout_audit.json")

    print("\nOutput directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
