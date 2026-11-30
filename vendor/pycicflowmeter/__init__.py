"""CICFlowMeter-compatible flow feature extractor (pcap/live to CSV)."""
from typing import Callable, Optional

from pycicflowmeter.analyzer import NetworkAnalyzer
from pycicflowmeter.reader import iter_pcap, start_sniff
from pycicflowmeter.writer import FlowCsvWriter

__version__ = "0.1.0"
__all__ = ["FlowMeter", "NetworkAnalyzer", "__version__"]


class FlowMeter:
    """Facade: packets in, CICFlowMeter CSV (or callback) out."""

    def __init__(self, output: str = "flows.csv", on_flow_finalized: Optional[Callable] = None,
                 separator: str = ","):
        self._user_callback = on_flow_finalized
        self._writer = FlowCsvWriter(output, separator) if on_flow_finalized is None else None
        self.analyzer = NetworkAnalyzer(on_flow_finalized=self._on_flow)

    def _on_flow(self, flow_key: str, last_seen_us: int, vector: dict) -> None:
        if self._user_callback is not None:
            self._user_callback(flow_key, last_seen_us, vector)
            return
        # _finalize_flow invokes this before the flow leaves analyzer.flows,
        # so start_time is still readable here (invariant of _finalize_flow's callers).
        start_us = self.analyzer.flows[flow_key].start_time
        self._writer.write_row(flow_key, start_us or 0, vector)

    def process_pcap(self, path: str) -> int:
        try:
            for pkt in iter_pcap(path):
                self.analyzer.packet_callback(pkt)
            self.analyzer.finalize_all()
        finally:
            if self._writer is not None:
                self._writer.close()  # flush CSV to disk even on error/interrupt
        return self.analyzer.finalized_flow_count

    def start_live(self, interface: str, promisc: bool = False) -> None:
        with self.analyzer._flow_lock:
            self.analyzer._live_capture_active = True
        try:
            start_sniff(
                interface,
                self.analyzer.packet_callback,
                promisc=promisc,
                maintenance_callback=self.analyzer.maintain_live_flows,
                maintenance_interval=self.analyzer.LIVE_MAINTENANCE_INTERVAL_SECONDS,
            )
        finally:
            with self.analyzer._flow_lock:
                self.analyzer._live_capture_active = False
            try:
                self.analyzer.finalize_all()
            except KeyboardInterrupt:
                pass
            if self._writer is not None:
                self._writer.close()
