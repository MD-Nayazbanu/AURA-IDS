import pandas as pd
from pathlib import Path

folder = Path("data/raw/CICIDS2017")
files = sorted(folder.glob("*.csv"))

print("CICIDS2017 DATASET AUDIT")
print("=" * 65)

reference_columns = None

for path in files:
    header = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns
    columns = [str(c).strip() for c in header]

    if reference_columns is None:
        reference_columns = set(columns)

    print(f"\nFile: {path.name}")
    print("Columns:", len(columns))
    print("Matches Monday schema:", set(columns) == reference_columns)
    print("Duplicate header-length column:",
          columns.count("Fwd Header Length.1"))

    label_columns = [c for c in header if str(c).strip().lower() == "label"]

    if not label_columns:
        print("ERROR: Label column not found")
        continue

    counts = {}

    for chunk in pd.read_csv(
        path,
        usecols=[label_columns[0]],
        chunksize=100000,
        encoding="utf-8-sig"
    ):
        labels = chunk.iloc[:, 0].astype(str).str.strip()
        for label, count in labels.value_counts().items():
            counts[label] = counts.get(label, 0) + int(count)

    print("Label distribution:")
    for label, count in sorted(counts.items()):
        print(f"  {label}: {count:,}")

print("\nAUDIT COMPLETE")
