
"""Packet sources: pcap files and live interfaces."""
import logging
import time
from threading import Event
from typing import Callable, Optional

from scapy.all import PcapReader

logger = logging.getLogger(__name__)


def iter_pcap(path: str):
    with PcapReader(path) as reader:
        yield from reader


def start_sniff(
    interface: str,
    callback: Callable,
    promisc: bool = False,
    maintenance_callback: Optional[Callable] = None,
    maintenance_interval: float = 1.0,
    stop_event: Optional[Event] = None,
) -> None:
    """Run continuous live capture with periodic maintenance and graceful stop."""
    from scapy.all import AsyncSniffer

    sniffer = AsyncSniffer(
        iface=interface,
        prn=callback,
        store=False,
        promisc=promisc,
    )

    sniffer.start()

    try:
        while sniffer.running:
            if stop_event is not None and stop_event.is_set():
                break

            time.sleep(maintenance_interval)

            if maintenance_callback:
                maintenance_callback()

    except KeyboardInterrupt:
        logger.info("Live capture interrupted")

    finally:
        if sniffer.running:
            sniffer.stop()
