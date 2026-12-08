
"""AURA-IDS class-conditional prediction drift monitoring."""

from river.drift import ADWIN


class PredictionDriftMonitor:
    """
    Monitors prediction uncertainty independently for each
    predicted class using ADWIN.

    Signal = 1 - prediction confidence.

    Alerts indicate potential prediction-distribution changes,
    not confirmed concept drift without ground-truth labels.
    """

    def __init__(self, delta=0.002, clock=32):
        self.delta = delta
        self.clock = clock
        self.detectors = {}
        self.samples = {}
        self.drift_events = {}

    def update(self, predicted_class, confidence):
        predicted_class = str(predicted_class)
        confidence = float(confidence)

        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Confidence must be between 0 and 1")

        if predicted_class not in self.detectors:
            self.detectors[predicted_class] = ADWIN(
                delta=self.delta,
                clock=self.clock
            )
            self.samples[predicted_class] = 0
            self.drift_events[predicted_class] = 0

        detector = self.detectors[predicted_class]

        uncertainty = 1.0 - confidence
        detector.update(uncertainty)

        self.samples[predicted_class] += 1

        drift = detector.drift_detected

        if drift:
            self.drift_events[predicted_class] += 1

        return {
            "predicted_class": predicted_class,
            "drift_detected": drift,
            "signal": "prediction_uncertainty",
            "samples_seen": self.samples[predicted_class],
            "drift_events": self.drift_events[predicted_class],
            "window_width": detector.width,
            "mean_uncertainty": detector.estimation
        }

    def get_status(self):
        status = {}

        for label, detector in self.detectors.items():
            status[label] = {
                "samples_seen": self.samples[label],
                "drift_events": self.drift_events[label],
                "window_width": detector.width,
                "mean_uncertainty": detector.estimation
            }

        return status
