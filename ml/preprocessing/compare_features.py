import pandas as pd
from pathlib import Path

cicids_path = Path("data/raw/CICIDS2017/Monday-WorkingHours.pcap_ISCX.csv")
live_path = Path("sensor/flows/aura_test_flows.csv")

cicids = pd.read_csv(cicids_path, nrows=5)
live = pd.read_csv(live_path, nrows=5)

cicids_cols = [c.strip() for c in cicids.columns]
live_cols = [c.strip() for c in live.columns]

print("\n--- CICIDS2017 vs LIVE FLOW COMPARISON ---")
print("CICIDS2017 columns:", len(cicids_cols))
print("Live flow columns:", len(live_cols))

print("\nCICIDS2017 columns:")
print(cicids_cols)

print("\nLive flow columns:")
print(live_cols)

print("\nCommon columns:", len(set(cicids_cols) & set(live_cols)))

print("\nOnly in CICIDS2017:")
print(sorted(set(cicids_cols) - set(live_cols)))

print("\nOnly in LIVE:")
print(sorted(set(live_cols) - set(cicids_cols)))
