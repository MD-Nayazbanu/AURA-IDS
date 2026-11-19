
from scapy.utils import PcapReader
from scapy.layers.inet import IP, TCP, UDP
from scapy.layers.inet6 import IPv6
from scapy.packet import Padding

PCAP_PATH = "sensor/captures/aura_test.pcapng"

total_packets = 0
tcp_packets = 0
udp_packets = 0
padding_packets = 0
tcp_padding_packets = 0
udp_padding_packets = 0
padding_bytes_total = 0

examples = []

with PcapReader(PCAP_PATH) as reader:
    for frame_number, packet in enumerate(reader, start=1):

        if not (IP in packet or IPv6 in packet):
            continue

        total_packets += 1

        if TCP in packet:
            tcp_packets += 1
            transport = packet[TCP]
            protocol = "TCP"

        elif UDP in packet:
            udp_packets += 1
            transport = packet[UDP]
            protocol = "UDP"

        else:
            continue

        ip_layer = packet[IP] if IP in packet else packet[IPv6]

        actual_ip_length = (
            int(ip_layer.len)
            if IP in packet
            else len(ip_layer)
        )

        ip_header_length = len(ip_layer) - len(ip_layer.payload)

        transport_header_length = (
            transport.dataofs * 4 if protocol == "TCP"
            else 8
        )

        actual_payload_length = max(
            0,
            actual_ip_length - ip_header_length - transport_header_length
        )

        scapy_payload_length = len(transport.payload)

        extra_bytes = scapy_payload_length - actual_payload_length

        if extra_bytes > 0:
            padding_packets += 1
            padding_bytes_total += extra_bytes

            if protocol == "TCP":
                tcp_padding_packets += 1
            else:
                udp_padding_packets += 1

            if len(examples) < 10:
                examples.append({
                    "frame": frame_number,
                    "protocol": protocol,
                    "flags": str(transport.flags) if protocol == "TCP" else "-",
                    "actual_payload": actual_payload_length,
                    "scapy_payload": scapy_payload_length,
                    "extra_bytes": extra_bytes,
                    "has_padding_layer": packet.haslayer(Padding)
                })

print("\n========== ETHERNET PADDING AUDIT ==========")
print("IP packets:", total_packets)
print("TCP packets:", tcp_packets)
print("UDP packets:", udp_packets)
print("Packets with extra transport payload bytes:", padding_packets)
print("TCP packets affected:", tcp_padding_packets)
print("UDP packets affected:", udp_padding_packets)
print("Total extra bytes:", padding_bytes_total)

print("\n========== FIRST 10 EXAMPLES ==========")

for example in examples:
    print(example)
