
"""Manage the AURA-IDS live sensor subprocess."""
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[2]
SENSOR_SCRIPT = PROJECT_DIR / "sensor" / "live_monitor.py"
LOG_FILE = PROJECT_DIR / "sensor" / "logs" / "live_monitor.log"

DEFAULT_INTERFACE = (
    r"\Device\NPF_{AE8CE1F3-A9AB-4910-A618-2EDEA3C89441}"
)


class SensorManager:
    def __init__(self):
        self._lock = threading.RLock()
        self._process = None
        self._started_at = None
        self._last_exit_code = None
        self._last_error = None
        self._interface = DEFAULT_INTERFACE

    def _refresh(self):
        if self._process is not None:
            code = self._process.poll()

            if code is not None:
                self._last_exit_code = code
                self._process = None

    def status(self):
        with self._lock:
            self._refresh()
            running = (
                self._process is not None
                and self._process.poll() is None
            )

            return {
                "running": running,
                "status": "running" if running else "stopped",
                "pid": self._process.pid if running else None,
                "interface": self._interface,
                "started_at": self._started_at,
                "last_exit_code": self._last_exit_code,
                "last_error": self._last_error,
                "log_file": str(LOG_FILE),
            }

    def start(self):
        with self._lock:
            self._refresh()

            if self._process is not None:
                return self.status()

            if not SENSOR_SCRIPT.is_file():
                raise RuntimeError(
                    f"Sensor script not found: {SENSOR_SCRIPT}"
                )

            LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

            try:
                with LOG_FILE.open("a", encoding="utf-8") as log:
                    kwargs = {}

                    if sys.platform == "win32":
                        kwargs["creationflags"] = (
                            subprocess.CREATE_NO_WINDOW
                        )

                    process = subprocess.Popen(
                        [
                            sys.executable,
                            str(SENSOR_SCRIPT),
                            self._interface,
                        ],
                        cwd=str(PROJECT_DIR),
                        stdin=subprocess.PIPE,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                        **kwargs,
                    )

                self._process = process
                self._started_at = datetime.now(
                    timezone.utc
                ).isoformat()
                self._last_exit_code = None
                self._last_error = None

                return self.status()

            except Exception as exc:
                self._last_error = str(exc)
                raise RuntimeError(
                    f"Could not start live sensor: {exc}"
                ) from exc

    def stop(self):
        with self._lock:
            self._refresh()

            process = self._process

            if process is None:
                return self.status()

            try:
                if process.stdin:
                    process.stdin.write("STOP\n")
                    process.stdin.flush()
                    process.stdin.close()

                # Allow capture shutdown, flow finalization,
                # and pending prediction batches to complete.
                process.wait(timeout=45)

            except subprocess.TimeoutExpired:
                process.terminate()

                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)

            except Exception as exc:
                self._last_error = str(exc)
                raise RuntimeError(
                    f"Could not stop live sensor: {exc}"
                ) from exc

            self._last_exit_code = process.returncode
            self._process = None

            return self.status()


sensor_manager = SensorManager()
