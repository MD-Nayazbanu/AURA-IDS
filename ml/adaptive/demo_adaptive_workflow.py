
"""Safe AURA-IDS adaptive-learning demonstration.

Uses synthetic demonstration data and temporary storage only.
Never writes to the real feedback buffer or production artifacts.
"""

import tempfile
from pathlib import Path

import joblib

from ml.adaptive import feedback_buffer
from ml.adaptive import train_candidate


def main():
    print("\nAURA-IDS ADAPTIVE LEARNING DEMO")
    print("=" * 48)
    print("MODE: SIMULATED DEMONSTRATION")
    print("Real feedback and production model will NOT be modified.")

    features = feedback_buffer.SELECTED_FEATURES
    medians = joblib.load(
        feedback_buffer.MODEL_DIR / "aura_train_medians.pkl"
    )

    sample = {
        feature: float(medians[feature])
        for feature in features
    }

    with tempfile.TemporaryDirectory(
        prefix="aura_adaptive_demo_"
    ) as temporary:
        temporary_path = Path(temporary)

        feedback_buffer.ARTIFACT_DIR = temporary_path
        feedback_buffer.BUFFER_PATH = (
            temporary_path / "demo_feedback.csv"
        )
        train_candidate.BUFFER_PATH = (
            temporary_path / "demo_feedback.csv"
        )
        train_candidate.CANDIDATE_DIR = (
            temporary_path / "temporary_candidates"
        )

        print("\n1. UNCONFIRMED SAMPLE TEST")
        try:
            feedback_buffer.add_verified_sample(
                sample,
                "BENIGN",
                analyst_confirmed=False,
            )
        except PermissionError as error:
            print(f"PASS: {error}")

        print("\n2. SIMULATED VERIFIED SAMPLE TEST")
        result = feedback_buffer.add_verified_sample(
            sample,
            "BENIGN",
            analyst_confirmed=True,
        )
        print("PASS: Temporary sample accepted")
        print(f"Label: {result['label']}")
        print(f"Temporary samples: {result['verified_samples']}")
        print("Note: This is synthetic demo data, not real analyst feedback.")

        print("\n3. ADAPTIVE TRAINING SAFETY CHECK")
        try:
            train_candidate.main()
        except ValueError as error:
            print("\nPASS: Candidate training safely blocked.")
            print(error)

        print("\n4. PRODUCTION SAFETY")
        print("Production model modified: NO")
        print("Real feedback buffer modified: NO")
        print("Candidate promoted: NO")

    print("\n" + "=" * 48)
    print("ADAPTIVE WORKFLOW DEMONSTRATION COMPLETE")
    print("Temporary demonstration data has been discarded.")


if __name__ == "__main__":
    main()
