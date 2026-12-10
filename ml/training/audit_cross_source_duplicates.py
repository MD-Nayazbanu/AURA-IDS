
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "CICIDS2017"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "ml" / "training" / "artifacts"

CHUNK_SIZE = 200_000

LABEL_NORMALIZATION = {
    "Web Attack \ufffd Brute Force": "Web Attack - Brute Force",
    "Web Attack \ufffd XSS": "Web Attack - XSS",
    "Web Attack \ufffd Sql Injection": "Web Attack - Sql Injection",
}


def normalize_label(value):
    value = str(value).strip()
    return LABEL_NORMALIZATION.get(value, value)


def main():
    with open(MODEL_DIR / "aura_selected_features.json") as file:
        features = json.load(file)

    if len(features) != 30:
        raise ValueError("Expected exactly 30 selected features")

    files = sorted(DATA_DIR.glob("*.csv"))

    if len(files) != 8:
        raise ValueError(f"Expected 8 CSV files, found {len(files)}")

    # Maps each feature vector to its source files and observed labels.
    groups = defaultdict(lambda: {
        "sources": set(),
        "labels": set(),
        "rows": 0,
    })

    required = features + ["Label"]

    for file_index, path in enumerate(files, start=1):
        print(f"\n[{file_index}/8] Scanning {path.name}")

        for chunk in pd.read_csv(
            path,
            usecols=lambda column: column.strip() in required,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ):
            chunk.columns = chunk.columns.str.strip()
            chunk["Label"] = chunk["Label"].map(normalize_label)

            values = chunk[features].apply(
                pd.to_numeric,
                errors="coerce",
            )

            values = values.replace(
                [float("inf"), float("-inf")],
                float("nan"),
            )

            # Skip rows with missing feature values for this audit.
            valid = values.notna().all(axis=1)
            values = values.loc[valid]
            labels = chunk.loc[valid, "Label"]

            for row, label in zip(
                values.itertuples(index=False, name=None),
                labels,
            ):
                # Numeric values are converted to a stable tuple.
                key = tuple(float(value) for value in row)

                record = groups[key]
                record["sources"].add(path.name)
                record["labels"].add(str(label))
                record["rows"] += 1

        print("Unique vectors observed so far:", len(groups))

    cross_source = []
    conflicting = []

    for vector, record in groups.items():
        if len(record["sources"]) > 1:
            item = {
                "sources": sorted(record["sources"]),
                "labels": sorted(record["labels"]),
                "occurrences": record["rows"],
            }
            cross_source.append(item)

            if len(record["labels"]) > 1:
                conflicting.append(item)

    report = {
        "feature_count": len(features),
        "source_file_count": len(files),
        "unique_feature_vectors": len(groups),
        "cross_source_duplicate_vectors": len(cross_source),
        "cross_source_conflicting_label_vectors": len(conflicting),
        "cross_source_duplicate_occurrences": sum(
            item["occurrences"] for item in cross_source
        ),
        "cross_source_duplicates": cross_source,
        "conflicting_duplicates": conflicting,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "cross_source_duplicate_audit.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("\nCROSS-SOURCE DUPLICATE AUDIT")
    print("=" * 55)
    print("Unique vectors:", report["unique_feature_vectors"])
    print("Cross-source duplicate vectors:",
          report["cross_source_duplicate_vectors"])
    print("Conflicting-label vectors:",
          report["cross_source_conflicting_label_vectors"])
    print("Duplicate occurrences:",
          report["cross_source_duplicate_occurrences"])
    print("\nReport:", output_path)


if __name__ == "__main__":
    main()
