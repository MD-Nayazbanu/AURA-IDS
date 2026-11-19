"""Packet sources: pcap files and live interfaces."""
import logging
from typing import Callable

from scapy.all import PcapReader

logger = logging.getLogger(__name__)


def iter_pcap(path: str):
    """Yield packets from a pcap/pcapng file, in file order."""
    with PcapReader(path) as reader:
        yield from reader


def start_sniff(interface: str, callback: Callable, promisc: bool = False) -> None:
    """Blocking live capture on interface (admin/root required)."""
    from scapy.all import sniff  # deferred: heavy import
    sniff(iface=interface, prn=callback, store=0, promisc=promisc)
