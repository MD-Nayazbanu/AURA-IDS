
import pandas as pd
import numpy as np
from pathlib import Path

# =====================================
# AURA-IDS SENSOR VALIDATION
# =====================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

CSV_PATH = PROJECT_DIR / "sensor" / "flows" / "aura_test_flows.csv"


def load_flows():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Flow CSV not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    print("Loaded flow data:", df.shape)
    return df


def analyze_duplicate_flows(df):
    print("\n========== DUPLICATE FLOW ANALYSIS ==========")

    tcp_df = df[df["Protocol"] == 6].copy()

    duplicate_counts = tcp_df.groupby("Flow ID").size()
    repeated_ids = duplicate_counts[duplicate_counts > 1].index

    print("Total TCP records:", len(tcp_df))
    print("Unique TCP 5-tuples:", len(duplicate_counts))
    print("Repeated 5-tuples:", len(repeated_ids))
    print("\nRecord count distribution:")
    print(duplicate_counts.value_counts().sort_index())

    if len(repeated_ids) == 0:
        print("No repeated TCP 5-tuples found.")
        return

    sample_id = repeated_ids[0]
    sample = tcp_df[tcp_df["Flow ID"] == sample_id]

    print("\n========== SAMPLE REPEATED FLOW ==========")
    print("Flow ID:", sample_id)

    columns = [
        "Timestamp",
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Init_Win_bytes_forward",
        "Init_Win_bytes_backward",
        "Flow IAT Mean",
        "Flow IAT Min",
        "Flow IAT Max"
    ]

    print(sample[columns].to_string(index=False))


def analyze_protocols(df):
    print("\n========== PROTOCOL DISTRIBUTION ==========")
    print(df["Protocol"].value_counts())


def analyze_feature_quality(df):
    print("\n========== FEATURE QUALITY ==========")

    numeric_df = df.select_dtypes(include=np.number)

    print("Missing values:", int(numeric_df.isna().sum().sum()))
    print("Infinite values:", int(np.isinf(numeric_df).sum().sum()))



# def investigate_tcp_records(df):
#     print("\n========== TCP RECORD INVESTIGATION ==========")

#     tcp_df = df[df["Protocol"] == 6].copy()

#     # Parse timestamps
#     tcp_df["Parsed_Timestamp"] = pd.to_datetime(
#         tcp_df["Timestamp"],
#         errors="coerce"
#     )

#     # Identify repeated 5-tuples
#     repeated_ids = (
#         tcp_df.groupby("Flow ID")
#         .size()
#     )

#     repeated_ids = repeated_ids[repeated_ids > 1].index

#     repeated_df = tcp_df[
#         tcp_df["Flow ID"].isin(repeated_ids)
#     ].copy()

#     columns = [
#         "Flow ID",
#         "Parsed_Timestamp",
#         "Flow Duration",
#         "Total Fwd Packets",
#         "Total Backward Packets",
#         "Init_Win_bytes_forward",
#         "Init_Win_bytes_backward"
#     ]

#     repeated_df = repeated_df.sort_values(
#         ["Flow ID", "Parsed_Timestamp"]
#     )

#     print("Repeated records:", len(repeated_df))

#     print("\nRepeated TCP records:")
#     print(
#         repeated_df[columns]
#         .head(25)
#         .to_string(index=False)
#     )

#     # Investigate one-packet records
#     one_packet = tcp_df[
#         (tcp_df["Total Fwd Packets"] <= 1) &
#         (tcp_df["Total Backward Packets"] <= 1)
#     ]

#     print("\nOne-packet or very short TCP records:", len(one_packet))

#     print("\nZero-duration TCP records:",
#           (tcp_df["Flow Duration"] == 0).sum())




def investigate_tcp_records(df):
    print("\n========== TCP RECORD INVESTIGATION ==========")

    tcp_df = df[df["Protocol"] == 6].copy()

    # Find all records whose 5-tuple appears more than once
    duplicate_counts = tcp_df.groupby("Flow ID").size()
    repeated_ids = duplicate_counts[duplicate_counts > 1].index

    repeated_df = tcp_df[tcp_df["Flow ID"].isin(repeated_ids)]

    columns = [
        "Flow ID",
        "Timestamp",
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Init_Win_bytes_forward",
        "Init_Win_bytes_backward"
    ]

    print("Total repeated TCP records:", len(repeated_df))
    print("\nRepeated TCP record samples:")
    print(repeated_df[columns].head(25).to_string(index=False))

    # Identify very short records
    short_records = tcp_df[
        (tcp_df["Total Fwd Packets"] <= 1) &
        (tcp_df["Total Backward Packets"] <= 1)
    ]

    print("\nVery short TCP records:", len(short_records))

    # Identify zero-duration records
    zero_duration = tcp_df[tcp_df["Flow Duration"] == 0]

    print("Zero-duration TCP records:", len(zero_duration))

    # Check duration statistics
    print("\nTCP Flow Duration statistics:")
    print(tcp_df["Flow Duration"].describe())



def analyze_tcp_flags(df):
    print("\n========== TCP FLAG ANALYSIS ==========")

    tcp_df = df[df["Protocol"] == 6].copy()

    flag_columns = [
        "SYN Flag Count",
        "ACK Flag Count",
        "FIN Flag Count",
        "RST Flag Count",
        "PSH Flag Count",
        "URG Flag Count",
        "ECE Flag Count",
        "CWE Flag Count"
    ]

    available = [col for col in flag_columns if col in tcp_df.columns]
    missing = [col for col in flag_columns if col not in tcp_df.columns]

    print("Available flag columns:", available)
    print("Missing flag columns:", missing)

    if not available:
        print("No TCP flag columns available.")
        return

    print("\nTCP flag statistics:")
    print(tcp_df[available].describe().to_string())

    short_df = tcp_df[
        (tcp_df["Total Fwd Packets"] <= 1) &
        (tcp_df["Total Backward Packets"] <= 1)
    ]

    print("\n========== SHORT TCP RECORD FLAGS ==========")
    print(short_df[available].value_counts().head(20).to_string())

    zero_df = tcp_df[tcp_df["Flow Duration"] == 0]

    print("\n========== ZERO-DURATION TCP FLAGS ==========")
    print(zero_df[available].value_counts().head(20).to_string())


def compare_short_and_normal_tcp(df):
    print("\n========== SHORT VS NORMAL TCP COMPARISON ==========")

    tcp_df = df[df["Protocol"] == 6].copy()

    short_mask = (
        (tcp_df["Total Fwd Packets"] <= 1) &
        (tcp_df["Total Backward Packets"] <= 1)
    )

    short_df = tcp_df[short_mask]
    normal_df = tcp_df[~short_mask]

    print("Short TCP records:", len(short_df))
    print("Normal TCP records:", len(normal_df))

    features = [
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Total Length of Fwd Packets",
        "Total Length of Bwd Packets",
        "Flow Bytes/s",
        "Flow Packets/s",
        "SYN Flag Count",
        "ACK Flag Count",
        "FIN Flag Count",
        "RST Flag Count"
    ]

    available = [col for col in features if col in tcp_df.columns]

    comparison = pd.DataFrame({
        "Short_Median": short_df[available].median(),
        "Normal_Median": normal_df[available].median()
    })

    print("\nMedian feature comparison:")
    print(comparison.to_string())

    print("\nShort record duration distribution:")
    print(short_df["Flow Duration"].describe().to_string())

    print("\nNormal record duration distribution:")
    print(normal_df["Flow Duration"].describe().to_string())



import json

def analyze_selected_feature_values(df):
    print("\n========== SELECTED FEATURE VALIDATION ==========")

    PROJECT_DIR = Path(__file__).resolve().parents[2]
    FEATURES_PATH = PROJECT_DIR / "models" / "aura_selected_features.json"

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Selected features file not found: {FEATURES_PATH}"
        )

    with open(FEATURES_PATH, "r") as f:
        selected_features = json.load(f)

    missing = [col for col in selected_features if col not in df.columns]

    print("Expected selected features:", len(selected_features))
    print("Missing selected features:", missing)

    if missing:
        return

    rows = []

    for col in selected_features:
        values = pd.to_numeric(df[col], errors="coerce")

        rows.append({
            "Feature": col,
            "Negative_Count": int((values < 0).sum()),
            "Zero_Count": int((values == 0).sum()),
            "NaN_Count": int(values.isna().sum()),
            "Infinite_Count": int(np.isinf(values).sum())
        })

    result = pd.DataFrame(rows)

    print("\nFeature value quality:")
    print(
        result[
            result[
                ["Negative_Count", "Zero_Count", "NaN_Count", "Infinite_Count"]
            ].sum(axis=1) > 0
        ].to_string(index=False)
    )

    print("\nTotal negative values:",
          result["Negative_Count"].sum())


def analyze_zeros_by_protocol(df):
    print("\n========== ZERO VALUES BY PROTOCOL ==========")

    PROJECT_DIR = Path(__file__).resolve().parents[2]
    FEATURES_PATH = PROJECT_DIR / "models" / "aura_selected_features.json"

    with open(FEATURES_PATH, "r") as f:
        selected_features = json.load(f)

    for protocol, name in [(6, "TCP"), (17, "UDP")]:
        subset = df[df["Protocol"] == protocol]

        print(f"\n========== {name} ==========")
        print("Total records:", len(subset))

        rows = []

        for col in selected_features:
            values = pd.to_numeric(subset[col], errors="coerce")
            zero_count = int((values == 0).sum())

            rows.append({
                "Feature": col,
                "Zero_Count": zero_count,
                "Zero_Percentage": round(
                    zero_count / len(subset) * 100, 2
                ) if len(subset) else 0
            })

        result = pd.DataFrame(rows)
        result = result.sort_values(
            "Zero_Percentage", ascending=False
        )

        print(result.to_string(index=False))


def analyze_flow_direction(df):
    print("\n========== FLOW DIRECTION ANALYSIS ==========")

    local_ip = "192.168.0.73"

    tcp_df = df[df["Protocol"] == 6].copy()

    tcp_df["Direction"] = np.where(
        tcp_df["Source IP"] == local_ip,
        "OUTBOUND",
        np.where(
            tcp_df["Destination IP"] == local_ip,
            "INBOUND",
            "OTHER"
        )
    )

    print("\nTCP direction distribution:")
    print(tcp_df["Direction"].value_counts())

    print("\n========== DIRECTION FEATURE COMPARISON ==========")

    features = [
        "Total Fwd Packets",
        "Total Backward Packets",
        "Total Length of Fwd Packets",
        "Total Length of Bwd Packets",
        "Init_Win_bytes_forward",
        "Init_Win_bytes_backward",
        "Fwd Packet Length Mean",
        "Bwd Packet Length Mean"
    ]

    for direction in ["OUTBOUND", "INBOUND"]:
        subset = tcp_df[tcp_df["Direction"] == direction]

        print(f"\n{direction} records:", len(subset))

        if len(subset) > 0:
            print(subset[features].median().to_string())


def inspect_direction_samples(df):
    print("\n========== FLOW DIRECTION SAMPLES ==========")

    local_ip = "192.168.0.73"

    tcp_df = df[df["Protocol"] == 6].copy()

    tcp_df["Direction"] = np.where(
        tcp_df["Source IP"] == local_ip,
        "OUTBOUND",
        np.where(
            tcp_df["Destination IP"] == local_ip,
            "INBOUND",
            "OTHER"
        )
    )

    columns = [
        "Flow ID",
        "Source IP",
        "Source Port",
        "Destination IP",
        "Destination Port",
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Total Length of Fwd Packets",
        "Total Length of Bwd Packets",
        "Init_Win_bytes_forward",
        "Init_Win_bytes_backward"
    ]

    for direction in ["INBOUND", "OUTBOUND"]:
        subset = tcp_df[tcp_df["Direction"] == direction]

        print(f"\n========== {direction} SAMPLE ==========")
        print(subset[columns].head(10).to_string(index=False))


def inspect_specific_tcp_flow(df):
    flow_id = "150.171.27.10,443,192.168.0.73,61721,TCP"

    records = df[df["Flow ID"] == flow_id].copy()

    print("\n========== SPECIFIC TCP FLOW ==========")
    print("Number of records:", len(records))

    columns = [
        "Flow ID",
        "Timestamp",
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Total Length of Fwd Packets",
        "Total Length of Bwd Packets",
        "SYN Flag Count",
        "ACK Flag Count",
        "FIN Flag Count",
        "RST Flag Count",
        "PSH Flag Count",
        "Init_Win_bytes_forward",
        "Init_Win_bytes_backward"
    ]

    print(records[columns].to_string(index=False))



def main():
    df = load_flows()

    # analyze_protocols(df)
    # analyze_feature_quality(df)
    # analyze_duplicate_flows(df)
    # investigate_tcp_records(df)
    # analyze_tcp_flags(df)
    # compare_short_and_normal_tcp(df)
    # analyze_selected_feature_values(df)
    # analyze_zeros_by_protocol(df)
    # analyze_flow_direction(df)
    # inspect_direction_samples(df)
    inspect_specific_tcp_flow(df)


if __name__ == "__main__":
    main()
