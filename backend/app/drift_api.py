
"""AURA-IDS live ADWIN drift-monitoring API."""

from collections import deque
from threading import Lock
from fastapi import APIRouter

router = APIRouter(prefix="/api/drift", tags=["Drift Monitoring"])

_lock = Lock()
_latest_status = {}
_recent_alerts = deque(maxlen=50)


def update_drift_state(status, alerts=None):
    """Called by the existing /events endpoint."""
    with _lock:
        _latest_status.clear()
        _latest_status.update(status or {})

        for alert in alerts or []:
            _recent_alerts.appendleft(alert)


@router.get("/status")
def drift_status():
    with _lock:
        return {
            "monitor": "ADWIN",
            "signal": "Prediction uncertainty (1 - confidence)",
            "interpretation": (
                "Potential prediction-distribution change; "
                "not confirmed concept drift."
            ),
            "classes": dict(_latest_status),
            "recent_alerts": list(_recent_alerts),
            "alert_count": len(_recent_alerts)
        }
