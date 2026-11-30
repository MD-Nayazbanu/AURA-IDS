import sys
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor"))
from pycicflowmeter.analyzer import NetworkAnalyzer
from pycicflowmeter.flow import FlowStats

class TestFlowFinalization(unittest.TestCase):
    def test_cleanup_preserves_unexpired_flow(self):
        analyzer = NetworkAnalyzer()
        expired = FlowStats("expired")
        expired.protocol = "UDP"
        expired.start_time = 0
        expired.last_seen = 1_000_000
        expired.end_active_time = expired.last_seen
        active = FlowStats("active")
        active.protocol = "UDP"
        active.start_time = 20_000_000
        active.last_seen = 129_000_000
        active.end_active_time = active.last_seen
        analyzer.flows = {"expired": expired, "active": active}
        analyzer.current_time_us = 130_000_000
        analyzer._cleanup_expired_flows(analyzer.current_time_us)
        self.assertNotIn("expired", analyzer.flows)
        self.assertIn("active", analyzer.flows)
        self.assertEqual(active.last_seen, 129_000_000)

    def test_finalize_all_uses_each_flows_timestamp(self):
        analyzer = NetworkAnalyzer()
        first = FlowStats("first")
        first.start_time = 1_000_000
        first.last_seen = 2_000_000
        first.end_active_time = first.last_seen
        second = FlowStats("second")
        second.start_time = 3_000_000
        second.last_seen = 4_000_000
        second.end_active_time = second.last_seen
        analyzer.flows = {"first": first, "second": second}
        analyzer.current_time_us = 10_000_000
        analyzer.finalize_all()
        self.assertEqual(first.cumulative_connection_duration, 1_000_000)
        self.assertEqual(second.cumulative_connection_duration, 1_000_000)
        self.assertEqual(len(analyzer.flows), 0)

    def test_uses_flow_last_seen_not_global_clock(self):
        analyzer = NetworkAnalyzer()
        flow = FlowStats("test-flow")
        flow.start_time = 1_000_000
        flow.last_seen = 2_000_000
        flow.end_active_time = 2_000_000
        analyzer.current_time_us = 10_000_000
        analyzer._finalize_flow(flow)
        self.assertEqual(flow.cumulative_connection_duration, 1_000_000)
        self.assertEqual(flow.idle_times, [])

    def test_live_idle_cleanup_finalizes_expired_flow(self):
        analyzer = NetworkAnalyzer()
        flow = FlowStats("idle")
        flow.start_time = 1_000_000
        flow.last_seen = 2_000_000
        flow.end_active_time = flow.last_seen
        analyzer.flows = {"idle": flow}
        analyzer._live_last_seen_monotonic = {"idle": 10.0}
        with patch("pycicflowmeter.analyzer.time.monotonic", return_value=71.0):
            count = analyzer.maintain_live_flows()
        self.assertEqual(count, 1)
        self.assertNotIn("idle", analyzer.flows)
        self.assertNotIn("idle", analyzer._live_last_seen_monotonic)

    def test_live_cleanup_preserves_recent_flow(self):
        analyzer = NetworkAnalyzer()
        flow = FlowStats("recent")
        flow.start_time = 1_000_000
        flow.last_seen = 2_000_000
        flow.end_active_time = flow.last_seen
        analyzer.flows = {"recent": flow}
        analyzer._live_last_seen_monotonic = {"recent": 10.0}
        with patch("pycicflowmeter.analyzer.time.monotonic", return_value=69.9):
            count = analyzer.maintain_live_flows()
        self.assertEqual(count, 0)
        self.assertIn("recent", analyzer.flows)
if __name__ == "__main__":
    unittest.main()
