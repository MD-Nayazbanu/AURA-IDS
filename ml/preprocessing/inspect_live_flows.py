import pandas as pd
import numpy as np

path = "sensor/flows/aura_test_flows.csv"
df = pd.read_csv(path)

numeric = df.select_dtypes(include=np.number)

print("\n--- AURA-IDS FLOW DATA AUDIT ---")
print("Shape:", df.shape)
print("Missing values:", df.isna().sum().sum())
print("Infinite values:", np.isinf(numeric).sum().sum())
print("Duplicate rows:", df.duplicated().sum())

constant = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
print("\nConstant columns:", constant)

print("\nPacket count statistics:")
print(df[["Total Fwd Packets", "Total Backward Packets"]].describe())

print("\nFlow duration statistics:")
print(df["Flow Duration"].describe())

print("\nFirst 5 flow records:")
print(df[["Protocol", "Flow Duration", "Total Fwd Packets",
          "Total Backward Packets", "Flow Bytes/s"]].head())
