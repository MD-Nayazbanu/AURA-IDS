"""Packet sources: pcap files and live interfaces."""
import logging
import time
from typing import Callable

from scapy.all import PcapReader

logger = logging.getLogger(__name__)


def iter_pcap(path: str):
    """Yield packets from a pcap/pcapng file, in file order."""
    with PcapReader(path) as reader:
        yield from reader


def start_sniff(interface: str, callback: Callable, promisc: bool = False, maintenance_callback: Callable = None, maintenance_interval: float = 1.0) -> None:
    """Run continuous live capture with periodic maintenance."""
    from scapy.all import AsyncSniffer
    sniffer = AsyncSniffer(iface=interface, prn=callback, store=False, promisc=promisc)
    sniffer.start()
    try:
        while sniffer.running:
            time.sleep(maintenance_interval)
            if maintenance_callback:
                maintenance_callback()
    except KeyboardInterrupt:
        logger.info("Live capture interrupted")
    finally:
        if sniffer.running:
            sniffer.stop()
