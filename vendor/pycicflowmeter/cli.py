"""Command line entry point."""
import argparse
import logging
import sys
from pathlib import Path

from scapy.all import get_if_list


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pycicflowmeter",
        description="Extract CICFlowMeter flow features from pcap files or live interfaces.",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("-f", "--file", help="pcap/pcapng file to process")
    src.add_argument("-i", "--interface", help="live capture interface (admin/root)")
    p.add_argument("-o", "--output", default="flows.csv", help="output CSV path (default flows.csv)")
    p.add_argument("--promisc", action="store_true", help="promiscuous mode (live only)")
    p.add_argument("--timeout", type=float, default=120.0, help="flow timeout seconds (default 120)")
    p.add_argument("--activity-timeout", type=float, default=5.0, help="activity timeout seconds (default 5)")
    p.add_argument("--csv-separator", default=",", help="CSV field separator")
    p.add_argument("--quiet", action="store_true", help="log warnings and above only")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(levelname)s %(message)s")
    from pycicflowmeter import FlowMeter  # after logging config

    if args.file:
        if not Path(args.file).is_file():
            print(f"error: input file not found: {args.file}", file=sys.stderr)
            return 2
    if args.interface and args.interface not in [str(i) for i in get_if_list()]:
        print(f"error: interface not found: {args.interface}\navailable: {', '.join(map(str, get_if_list()))}",
              file=sys.stderr)
        return 2

    meter = FlowMeter(output=args.output, separator=args.csv_separator)
    meter.analyzer.FLOW_TIMEOUT = int(args.timeout * 1_000_000)
    meter.analyzer.FLOW_ACTIVITY_TIMEOUT = int(args.activity_timeout * 1_000_000)
    try:
        if args.file:
            meter.process_pcap(args.file)
        else:
            meter.start_live(args.interface, promisc=args.promisc)
    except KeyboardInterrupt:
        # The facade's finally blocks have already flushed the CSV. Ctrl+C
        # during pcap processing exits 130 (conventional SIGINT code); live
        # mode's Ctrl+C is a normal stop and exits 0.
        return 130 if args.file else 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # python -m pycicflowmeter.cli
    sys.exit(main())
