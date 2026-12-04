import sys
import unittest
from pathlib import Path

from scapy.all import IP, TCP

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor"))

from pycicflowmeter.analyzer import NetworkAnalyzer


class TestTCPFeatureCapture(unittest.TestCase):

    def make_packet(self, src, dst, sport, dport, flags, window, timestamp):
        packet = (
            IP(src=src, dst=dst)
            / TCP(
                sport=sport,
                dport=dport,
                flags=flags,
                window=window
            )
        )
        packet.time = timestamp
        return packet

    def test_backward_initial_window_is_not_overwritten(self):
        analyzer = NetworkAnalyzer()

        packets = [
            self.make_packet(
                "10.0.0.2", "10.0.0.1",
                50000, 443, "A", 64000, 1.0
            ),
            self.make_packet(
                "10.0.0.1", "10.0.0.2",
                443, 50000, "A", 32000, 1.1
            ),
            self.make_packet(
                "10.0.0.1", "10.0.0.2",
                443, 50000, "A", 16000, 1.2
            ),
        ]

        for packet in packets:
            analyzer.packet_callback(packet)

        flow = next(iter(analyzer.flows.values()))

        self.assertEqual(flow.init_win_bytes_forward, 64000)
        self.assertEqual(flow.init_win_bytes_backward, 32000)

    def test_syn_ack_first_packet_is_backward(self):
        analyzer = NetworkAnalyzer()

        packet = self.make_packet(
            "10.0.0.1", "10.0.0.2",
            443, 50000, "SA", 32000, 1.0
        )

        analyzer.packet_callback(packet)

        flow = next(iter(analyzer.flows.values()))

        self.assertEqual(flow.forward_ip, "10.0.0.2")
        self.assertEqual(flow.backward_ip, "10.0.0.1")
        self.assertEqual(len(flow.fwd_packets), 0)
        self.assertEqual(len(flow.bwd_packets), 1)
        self.assertEqual(flow.init_win_bytes_backward, 32000)


if __name__ == "__main__":
    unittest.main()