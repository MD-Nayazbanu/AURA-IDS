
from scapy.utils import PcapReader
from scapy.layers.inet import IP, TCP, UDP
from scapy.layers.inet6 import IPv6

from pycicflowmeter.analyzer import (
    get_actual_transport_payload_size
)

PCAP_PATH = "sensor/captures/aura_test.pcapng"

total = 0
tcp = 0
udp = 0
negative = 0
zero = 0
nonzero = 0

reader = PcapReader(PCAP_PATH)

for packet in reader:
    ip = packet.getlayer(IP) or packet.getlayer(IPv6)
    transport = packet.getlayer(TCP) or packet.getlayer(UDP)

    if ip and transport:
        total += 1

        size = get_actual_transport_payload_size(
            ip, transport
        )

        if TCP in packet:
            tcp += 1

        if UDP in packet:
            udp += 1

        if size < 0:
            negative += 1
        elif size == 0:
            zero += 1
        else:
            nonzero += 1

reader.close()

print("\n========== CORRECTED PAYLOAD AUDIT ==========")
print("TOTAL TCP/UDP PACKETS:", total)
print("TCP PACKETS:", tcp)
print("UDP PACKETS:", udp)
print("ZERO PAYLOAD:", zero)
print("NONZERO PAYLOAD:", nonzero)
print("NEGATIVE PAYLOAD:", negative)
