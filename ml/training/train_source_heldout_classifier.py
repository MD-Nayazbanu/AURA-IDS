
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import LabelEncoder


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = ROOT / "ml" / "training" / "artifacts" / "source_heldout"
MODEL_DIR = ARTIFACT_DIR / "open_set_model"

SEED = 42

UNKNOWN_LABELS = {
    "Bot",
    "Web Attack - Brute Force",
    "Web Attack - XSS",
    "Web Attack - Sql Injection",
}


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    with open(ROOT / "models" / "aura_selected_features.json") as f:
        features = json.load(f)

    train = pd.read_csv(ARTIFACT_DIR / "train.csv")
    validation = pd.read_csv(ARTIFACT_DIR / "validation.csv")

    if set(train["Label"]) & UNKNOWN_LABELS:
        raise ValueError("Unknown classes found in training data")

    if set(validation["Label"]) & UNKNOWN_LABELS:
        raise ValueError("Unknown classes found in validation data")

    missing_train = set(features) - set(train.columns)
    missing_val = set(features) - set(validation.columns)

    if missing_train or missing_val:
        raise ValueError(
            f"Missing features. Train: {missing_train}; "
            f"Validation: {missing_val}"
        )

    X_train = train[features].astype(np.float32)
    y_train = train["Label"].astype(str)

    X_val = validation[features].astype(np.float32)
    y_val = validation["Label"].astype(str)

    if not np.isfinite(X_train.to_numpy()).all():
        raise ValueError("Non-finite values found in training features")

    if not np.isfinite(X_val.to_numpy()).all():
        raise ValueError("Non-finite values found in validation features")

    encoder = LabelEncoder()
    y_train_encoded = encoder.fit_transform(y_train)

    unexpected = set(y_val) - set(encoder.classes_)
    if unexpected:
        raise ValueError(
            f"Unexpected validation labels: {unexpected}"
        )

    y_val_encoded = encoder.transform(y_val)

    print("SOURCE-FILE-HELD-OUT CLASSIFIER")
    print("===============================")
    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_val))
    print("Selected features:", len(features))
    print("Known classes:", len(encoder.classes_))

    print("\nTraining class distribution:")
    print(y_train.value_counts().to_string())

    model = LGBMClassifier(
        objective="multiclass",
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=6,
        verbosity=-1,
    )

    print("\nTraining LightGBM...")
    model.fit(X_train, y_train_encoded)
    print("Training completed.")

    predictions = model.predict(X_val).astype(int)

    accuracy = accuracy_score(y_val_encoded, predictions)
    macro_f1 = f1_score(
        y_val_encoded,
        predictions,
        average="macro",
        zero_division=0,
    )
    weighted_f1 = f1_score(
        y_val_encoded,
        predictions,
        average="weighted",
        zero_division=0,
    )

    print("\nVALIDATION RESULTS")
    print("==================")
    print(f"Accuracy:    {accuracy:.6f}")
    print(f"Macro-F1:    {macro_f1:.6f}")
    print(f"Weighted-F1: {weighted_f1:.6f}")

    report = classification_report(
        y_val_encoded,
        predictions,
        labels=np.arange(len(encoder.classes_)),
        target_names=encoder.classes_,
        output_dict=True,
        zero_division=0,
    )

    print("\nCLASSIFICATION REPORT")
    print("=====================")
    print(
        classification_report(
            y_val_encoded,
            predictions,
            labels=np.arange(len(encoder.classes_)),
            target_names=encoder.classes_,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        y_val_encoded,
        predictions,
        labels=np.arange(len(encoder.classes_)),
    )

    print("\nCONFUSION MATRIX")
    print("================")
    print(pd.DataFrame(
        matrix,
        index=encoder.classes_,
        columns=encoder.classes_,
    ).to_string())

    model_path = MODEL_DIR / "source_heldout_lightgbm.pkl"
    encoder_path = MODEL_DIR / "source_heldout_label_encoder.pkl"
    features_path = MODEL_DIR / "source_heldout_features.json"
    metrics_path = MODEL_DIR / "classifier_metrics.json"

    joblib.dump(model, model_path)
    joblib.dump(encoder, encoder_path)

    with open(features_path, "w") as f:
        json.dump(features, f, indent=2)

    metrics = {
        "experiment": "source_file_held_out_open_set",
        "training_data": "source_heldout/train.csv",
        "validation_data": "source_heldout/validation.csv",
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "training_rows": len(X_train),
        "validation_rows": len(X_val),
        "feature_count": len(features),
        "features": features,
        "classes": encoder.classes_.tolist(),
        "classification_report": report,
        "model": str(model_path.relative_to(ROOT)),
        "encoder": str(encoder_path.relative_to(ROOT)),
    }

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nSaved source-held-out experimental model:")
    print(model_path)
    print(encoder_path)
    print(features_path)
    print(metrics_path)


if __name__ == "__main__":
    main()
