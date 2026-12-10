
"""AURA-IDS live Wi-Fi capture to ML prediction bridge."""

import json
import math
import queue
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "vendor"))

from pycicflowmeter import FlowMeter
from pycicflowmeter.writer import KEY_ALIASES

from ml.inference import selected_features, train_medians
from ml.drift.adwin_detector import PredictionDriftMonitor


# Configuration
API_URL = "http://127.0.0.1:8000/predict"
DEFAULT_INTERFACE = (
    r"\Device\NPF_{AE8CE1F3-A9AB-4910-A618-2EDEA3C89441}"
)
BATCH_SIZE = 10
FLUSH_INTERVAL_SECONDS = 2
HTTP_TIMEOUT_SECONDS = 15

flow_queue = queue.Queue()
stop_event = threading.Event()
capture_stop_event = threading.Event()
# Experimental concept-drift monitoring
drift_monitor = PredictionDriftMonitor(
    delta=0.002,
    clock=32
)


def build_model_features(vector):
    """Convert an analyzer feature vector into the exact 30 model inputs."""
    record = {}

    for feature in selected_features:
        source_key = KEY_ALIASES.get(feature, feature)
        value = vector.get(source_key)

        try:
            value = float(value)
        except (TypeError, ValueError):
            value = float("nan")

        if not math.isfinite(value):
            value = float(train_medians.loc[feature])

        record[feature] = value

    return record


def on_flow_finalized(flow_key, last_seen_us, vector):
    """Keep the analyzer callback fast; queue the API work."""
    try:
        record = build_model_features(vector)
        flow_queue.put((flow_key, record))
    except Exception as exc:
        print(f"[FLOW ERROR] Could not prepare flow: {exc}")


def send_batch(batch):
    """Send a batch to the AURA-IDS prediction API."""
    payload = {
        "flows": [record for _, record in batch]
    }

    body = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        API_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    for attempt in range(1, 3):
        try:
            with urllib.request.urlopen(
                request, timeout=HTTP_TIMEOUT_SECONDS
            ) as response:
                result = json.loads(response.read().decode("utf-8"))

            print(
                f"\n[PREDICTION] Received {result['total_flows']} "
                "flow predictions"
            )

            for item, prediction in zip(batch, result["predictions"]):
                flow_key = item[0]

                print(
                    f"  {flow_key} | "
                    f"{prediction['predicted_class']} | "
                    f"{prediction['confidence']:.4f} | "
                    f"{prediction['decision']}"
                )

            drift_alerts = []
            # Update class-conditional drift monitoring
            for prediction in result["predictions"]:
                drift_result = drift_monitor.update(
                    predicted_class=prediction["predicted_class"],
                    confidence=prediction["confidence"]
                )

                if drift_result["drift_detected"]:
                    drift_alerts.append(drift_result)
                    print(
                        "\n[DRIFT ALERT] Potential prediction "
                        "distribution change detected!"
                    )
                    print(
                        "Class:", drift_result["predicted_class"],
                        "| Samples:", drift_result["samples_seen"],
                        "| Drift events:", drift_result["drift_events"]
                    )
            print("Prediction counts:", result["prediction_counts"])
            event_payload = {
                "predictions": result["predictions"],
                "flow_keys": [flow_key for flow_key, _ in batch],
                "drift_status": drift_monitor.get_status(),
                "drift_alerts": drift_alerts
            }

            event_request = urllib.request.Request(
                "http://127.0.0.1:8000/events",
                data=json.dumps(event_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )

            try:
                with urllib.request.urlopen(
                    event_request,
                    timeout=HTTP_TIMEOUT_SECONDS
                ) as event_response:
                    print("[DASHBOARD] Events updated:", event_response.status)
            except Exception as exc:
                print("[DASHBOARD ERROR]", exc)

            return

        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"[API ERROR] Attempt {attempt}/2: {exc}")

        except Exception as exc:
            print(f"[API ERROR] Unexpected response: {exc}")
            return

    print(
        f"[WARNING] Batch of {len(batch)} flows could not be delivered."
    )


def prediction_worker():
    """Send queued flows in batches without blocking packet capture."""
    batch = []
    last_send = time.monotonic()

    while not stop_event.is_set() or not flow_queue.empty():
        try:
            item = flow_queue.get(timeout=0.5)
            batch.append(item)
            flow_queue.task_done()
        except queue.Empty:
            pass

        elapsed = time.monotonic() - last_send

        should_send = (
            len(batch) >= BATCH_SIZE
            or (batch and elapsed >= FLUSH_INTERVAL_SECONDS)
            or (stop_event.is_set() and batch)
        )

        if should_send:
            send_batch(batch)
            batch.clear()
            last_send = time.monotonic()

    print("[WORKER] Prediction worker stopped.")



def control_worker():
    """Accept graceful stop commands from the backend through stdin."""
    while not stop_event.is_set():
        command = sys.stdin.readline()

        if not command:
            return

        if command.strip().upper() == "STOP":
            print("\n[CONTROL] Stop requested by dashboard.")
            capture_stop_event.set()
            return



def main():
    interface = (
        sys.argv[1] if len(sys.argv) > 1 else DEFAULT_INTERFACE
    )

    print("=" * 55)
    print("AURA-IDS LIVE MONITOR")
    print("=" * 55)
    print("Interface:", interface)
    print("API:", API_URL)
    print("Selected features:", len(selected_features))
    print("Batch size:", BATCH_SIZE)
    print("\nPress Ctrl+C to stop live monitoring.\n")

    worker = threading.Thread(
        target=prediction_worker,
        name="AURA-Prediction-Worker",
        daemon=False,
    )
    worker.start()
    control_thread = threading.Thread(
        target=control_worker,
        name="AURA-Control-Worker",
        daemon=True,
    )
    control_thread.start()

    meter = FlowMeter(on_flow_finalized=on_flow_finalized)

    try:
        print("[CAPTURE] Starting live packet capture...")
        meter.start_live(
            interface=interface,
            stop_event=capture_stop_event,
        )

    except KeyboardInterrupt:
        print("\n[CAPTURE] Stopping capture...")

    except Exception as exc:
        print(f"[CAPTURE ERROR] {exc}")

    finally:
        stop_event.set()
        worker.join()

        print("\n[AURA-IDS] Live monitoring stopped.")
        print("Finished flows:", meter.analyzer.finished_flow_count)


if __name__ == "__main__":
    main()
