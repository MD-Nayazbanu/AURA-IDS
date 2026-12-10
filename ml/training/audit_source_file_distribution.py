
import json
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "CICIDS2017"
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
    files = sorted(DATA_DIR.glob("*.csv"))

    if len(files) != 8:
        raise ValueError(f"Expected 8 CSV files, found {len(files)}")

    results = {}

    for index, path in enumerate(files, start=1):
        print(f"\n[{index}/8] Scanning {path.name}")

        counts = Counter()

        for chunk in pd.read_csv(
            path,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ):
            chunk.columns = chunk.columns.str.strip()

            if "Label" not in chunk.columns:
                raise ValueError(f"Label column missing in {path.name}")

            labels = chunk["Label"].map(normalize_label)
            counts.update(labels.value_counts().to_dict())

        results[path.name] = dict(sorted(counts.items()))

        print("Rows:", sum(counts.values()))
        for label, count in sorted(counts.items()):
            print(f"  {label}: {count:,}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "source_file_label_audit.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print("\nSOURCE-FILE AUDIT COMPLETED")
    print("Files scanned:", len(results))
    print("Report:", output_path)


if __name__ == "__main__":
    main()
