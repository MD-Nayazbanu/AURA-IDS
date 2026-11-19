import pandas as pd

path = "data/raw/CICIDS2017/Monday-WorkingHours.pcap_ISCX.csv"

# Inspect the headers after removing whitespace
sample = pd.read_csv(path, nrows=0, encoding="utf-8-sig")
columns = [str(c).strip() for c in sample.columns]

print("--- CLEANED CICIDS2017 HEADERS ---")
for name in ["Fwd Header Length", "Protocol", "Label"]:
    print(f"{name}: {columns.count(name)} occurrence(s)")

print("\nHeader-length related columns:")
print([c for c in columns if "Header Length" in c])

# Read the two header-length columns in chunks
same = True
rows_checked = 0

for chunk in pd.read_csv(
    path,
    encoding="utf-8-sig",
    usecols=lambda c: c.strip().startswith("Fwd Header Length"),
    chunksize=100000
):
    chunk.columns = [str(c).strip() for c in chunk.columns]

    if "Fwd Header Length" not in chunk.columns:
        raise ValueError("Fwd Header Length column not found")

    if "Fwd Header Length.1" in chunk.columns:
        a = chunk["Fwd Header Length"]
        b = chunk["Fwd Header Length.1"]

        if not a.equals(b):
            same = False

    rows_checked += len(chunk)

print("\nRows checked:", rows_checked)
print("Are both header-length columns identical?", same)
