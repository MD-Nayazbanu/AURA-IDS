from pathlib import Path
import pandas as pd

folder = Path("data/raw/CICIDS2017")

for path in sorted(folder.glob("*.csv")):
    print(f"\nChecking: {path.name}")

    rows_checked = 0
    mismatch_count = 0

    for chunk in pd.read_csv(
        path,
        encoding="utf-8-sig",
        usecols=lambda c: c.strip().startswith("Fwd Header Length"),
        chunksize=100000
    ):
        chunk.columns = [str(c).strip() for c in chunk.columns]

        required = {"Fwd Header Length", "Fwd Header Length.1"}

        if not required.issubset(chunk.columns):
            print("ERROR: Expected columns not found")
            break

        a = chunk["Fwd Header Length"]
        b = chunk["Fwd Header Length.1"]

        mismatch_count += int((a != b).sum())
        rows_checked += len(chunk)

    print("Rows checked:", rows_checked)
    print("Mismatched values:", mismatch_count)
    print("Result:", "IDENTICAL" if mismatch_count == 0 else "NOT IDENTICAL")
