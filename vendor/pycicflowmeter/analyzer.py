import logging
import statistics
import threading
import time
from collections import deque
from typing import Callable, Dict, Optional, Tuple, List

from scapy.all import IP, IPv6, Packet, TCP, UDP, get_if_list, sniff

from pycicflowmeter.flow import FlowStats, TcpFlowState

logger = logging.getLogger(__name__)  # libraries don't configure the root logger


def get_actual_transport_payload_size(ip_layer, transport_layer):
    """Calculate actual transport payload, excluding Ethernet padding."""

    if isinstance(ip_layer, IP):
        if ip_layer.len is None or ip_layer.ihl is None:
            return 0

        ip_header_length = int(ip_layer.ihl) * 4
        total_ip_length = int(ip_layer.len)

    elif isinstance(ip_layer, IPv6):
        if ip_layer.plen is None:
            return 0

        ip_header_length = 40
        total_ip_length = 40 + int(ip_layer.plen)

    else:
        return 0

    extension_header_length = 0
    layer = ip_layer.payload

    while layer is not transport_layer:
        if not layer or not layer.payload:
            return 0

        extension_header_length += len(layer) - len(layer.payload)
        layer = layer.payload

    if isinstance(transport_layer, TCP):
        if transport_layer.dataofs is None:
            return 0
        transport_header_length = int(transport_layer.dataofs) * 4

    elif isinstance(transport_layer, UDP):
        transport_header_length = 8

    else:
        return 0

    payload_length = (
        total_ip_length
        - ip_header_length
        - extension_header_length
        - transport_header_length
    )

    return max(0, payload_length)

class NetworkAnalyzer:
    """Network traffic analyzer class aligned with CICFlowMeter."""
    # Constants aligned with Java
    FLOW_TIMEOUT = 120_000_000  # 120 seconds in microseconds
    LIVE_IDLE_TIMEOUT_SECONDS = 60.0
    LIVE_MAINTENANCE_INTERVAL_SECONDS = 1.0
    FLOW_ACTIVITY_TIMEOUT = 5_000_000  # 5 seconds in microseconds
    MAX_PACKETS_PER_FLOW = 1000  # Optional memory management limit
    MIN_TIMESTAMP_JUMP = 1  # Minimum timestamp jump in microseconds
    MAX_TIMESTAMP_JUMP = 1_000_000_000  # Maximum timestamp jump in microseconds (1 second)

    # Bulk transfer detection parameters (aligned with CICFlowMeter)
    BULK_TIME_THRESHOLD = 1_000_000  # 1 second in microseconds
    BULK_SIZE_THRESHOLD = 1    # Any packet with payload > 0
    BULK_PACKET_THRESHOLD = 4  # Minimum 4 packets in a bulk

    def __init__(self, interface: Optional[str] = None, on_flow_finalized=None, promisc: bool = False):
        """Initialize the network analyzer.

        Args:
            interface: Network interface to capture packets from
            on_flow_finalized: Optional callback function to handle finalized flows
            promisc: Whether to enable promiscuous mode
        """
        self.interface = interface
        self._flow_lock = threading.RLock()
        self._live_last_seen_monotonic = {}
        self._live_capture_active = False
        self.flows: Dict[str, FlowStats] = {}
        self.finalized_flows: deque = deque(maxlen=1000)  # Store finalized flows
        self.logger = logging.getLogger(__name__)
        self.current_time_us = 0  # Packet-driven clock seam: updated from packet timestamps
        self.last_cleanup = 0
        self.cleanup_interval = 60_000_000  # 60 seconds in microseconds
        self.finished_flow_count = 0
        self.last_packet_time = None  # Track last packet time for anomaly detection
        self.on_flow_finalized = on_flow_finalized  # Callback for finalized flows
        self.promisc = promisc  # Store promiscuous mode setting

    @property
    def finalized_flow_count(self) -> int:
        return self.finished_flow_count

    def _get_packet_time_us(self, packet) -> int:
        """Get packet timestamp in microseconds, log anomalies but use original time."""
        packet_time_us = int(packet.time * 1_000_000)  # Scapy time in seconds to microseconds

        # Check for timestamp anomalies vs previous packet processed by this analyzer
        if self.last_packet_time is not None:
            time_diff = packet_time_us - self.last_packet_time

            # Log anomalies but DO NOT change the timestamp
            if time_diff < self.MIN_TIMESTAMP_JUMP and time_diff != 0:  # Only warn if timestamps are not equal
                self.logger.warning(f"Timestamp anomaly: packet time {packet_time_us} is <= previous packet {self.last_packet_time}. Using original packet time.")
            elif time_diff > self.MAX_TIMESTAMP_JUMP:
                self.logger.warning(f"Large timestamp jump detected: {time_diff} microseconds between packets. Using original packet time.")

        # Update the time of the last packet processed by the analyzer
        self.last_packet_time = packet_time_us
        return packet_time_us

    def _get_scapy_interface(self, interface_name: str) -> Optional[str]:
        """Get the Scapy interface name from a friendly interface name."""
        try:
            ifaces = get_if_list()
            for iface in ifaces:
                if str(interface_name) == str(iface):
                    return iface
            return None
        except Exception as e:
            self.logger.error(f"Error getting Scapy interface: {str(e)}")
            return None

    def _create_flow_key(self, packet) -> Optional[str]:
        """Create a flow key from packet information, processing only TCP/UDP traffic."""
        try:
            if IP in packet:
                ip = packet[IP]
                src_ip = ip.src
                dst_ip = ip.dst
            elif IPv6 in packet:
                ip = packet[IPv6]
                src_ip = ip.src
                dst_ip = ip.dst
            else:
                self.logger.debug(f"Skipping packet without IP layer: {packet.summary()}")
                return None

            if TCP in packet:
                proto = "TCP"
                src_port = packet[TCP].sport
                dst_port = packet[TCP].dport
            elif UDP in packet:
                proto = "UDP"
                src_port = packet[UDP].sport
                dst_port = packet[UDP].dport
            else:
                self.logger.debug(f"Skipping non-TCP/UDP packet: {packet.summary()}")
                return None

            if src_ip < dst_ip or (src_ip == dst_ip and src_port < dst_port):
                return f"{src_ip}:{src_port}->{dst_ip}:{dst_port} ({proto})"
            else:
                return f"{dst_ip}:{dst_port}->{src_ip}:{src_port} ({proto})"

        except Exception as e:
            self.logger.error(f"Error creating flow key: {str(e)}")
            return None

    def _update_active_idle(self, flow: FlowStats, current_time: float) -> None:
        """Update active and idle time statistics (in microseconds)."""
        if flow.start_active_time is None:
            flow.start_active_time = current_time
            flow.end_active_time = current_time
            return

        # Check if we've exceeded the activity timeout
        if current_time - flow.end_active_time > self.FLOW_ACTIVITY_TIMEOUT:
            # Calculate and store active time
            if flow.end_active_time > flow.start_active_time:
                active_duration = flow.end_active_time - flow.start_active_time
                flow.active_times.append(active_duration)

            # Calculate and store idle time
            idle_duration = current_time - flow.end_active_time
            flow.idle_times.append(idle_duration)

            # Start new active period
            flow.start_active_time = current_time

        # Update end of current active period
        flow.end_active_time = current_time

    def _detect_update_subflows(self, flow: FlowStats, current_time: int) -> None:
        """Detects and updates subflow counts and triggers active/idle updates
           based on gaps, mimicking BasicFlow.java detectUpdateSubflows."""
        if flow.sfLastPacketTS == -1:
            # First packet for this flow's subflow logic
            flow.sfLastPacketTS = current_time
            flow.sfAcHelper = current_time
            # Initialize active/idle here if not already done
            if flow.start_active_time is None:
                self._update_active_idle(flow, current_time)
            return

        # Check if the gap since the last subflow packet check exceeds 1 second
        # Use floating point division for accuracy
        if (current_time - flow.sfLastPacketTS) / 1_000_000.0 > 1.0:
            flow.subflow_count += 1
            # Java's detectUpdateSubflows calls updateActiveIdleTime here
            # This seems redundant if _update_active_idle is called elsewhere for every packet,
            # but we include it for closer mimicry. Check if this causes issues.
            # self._update_active_idle(flow, current_time)  # Potentially redundant, test carefully

            # Java calculates lastSFduration = packet.getTimeStamp() - sfAcHelper; but doesn't seem to use it directly
            # We just update the helper timestamp
            flow.sfAcHelper = current_time

        # Always update the last packet timestamp for subflow logic
        flow.sfLastPacketTS = current_time

    def _update_bulk_features(self, current_time: int, payload_size: int, flow: FlowStats, is_forward: bool) -> None:
        """Update bulk transfer features mimicking BasicFlow.java logic (times in microseconds)."""
        if payload_size <= 0:
            return  # Ignore packets without payload for bulk detection

        direction = 'fwd' if is_forward else 'bwd'
        other_direction = 'bwd' if is_forward else 'fwd'
        state = flow.bulk_state[direction]
        other_state = flow.bulk_state[other_direction]

        # --- Mimic Java logic ---
        # Check if activity in the other direction resets the start helper
        if other_state['last_bulk_ts'] > state['start_helper']:
            state['start_helper'] = 0

        if state['start_helper'] == 0:
            # Start a potential new bulk
            state['start_helper'] = current_time
            state['count_helper'] = 1
            state['size_helper'] = payload_size
            state['last_bulk_ts'] = current_time
        else:
            # Check for idle time within the potential bulk
            if (current_time - state['last_bulk_ts']) / 1_000_000.0 > 1.0:
                # Too much idle time, reset and start new potential bulk
                state['start_helper'] = current_time
                state['count_helper'] = 1
                state['size_helper'] = payload_size
                state['last_bulk_ts'] = current_time
            else:
                # Continue the potential bulk
                state['count_helper'] += 1
                state['size_helper'] += payload_size
                duration_since_last = current_time - state['last_bulk_ts']  # Duration for this packet only

                if state['count_helper'] == self.BULK_PACKET_THRESHOLD:
                    # First time reaching the threshold - this confirms a new bulk state
                    state['state_count'] += 1
                    state['total_count'] += state['count_helper']
                    state['total_size'] += state['size_helper']
                    # Duration is from the start helper time
                    state['total_duration'] += (current_time - state['start_helper'])
                elif state['count_helper'] > self.BULK_PACKET_THRESHOLD:
                    # Continuation of an existing bulk state
                    state['total_count'] += 1  # Add one packet
                    state['total_size'] += payload_size  # Add its size
                    # Add duration since the last packet in the bulk
                    state['total_duration'] += duration_since_last

                # Always update the last timestamp for this direction
                state['last_bulk_ts'] = current_time

    def _should_terminate_flow(self, flow: FlowStats, current_time: int, packet: Optional[Packet] = None) -> bool:
        """Check if a flow should be terminated based on the given current time in microseconds."""
        # Timeout check
        if current_time - flow.start_time > self.FLOW_TIMEOUT:
            return True

        # UDP specific check
        if flow.protocol == "UDP" and current_time - flow.last_seen > self.FLOW_TIMEOUT:
            return True

        # TCP specific checks
        if flow.protocol == "TCP" and packet and TCP in packet:
            tcp = packet[TCP]

            # Check for RST
            if tcp.flags & 0x04:  # RST
                return True

            # Check for SYN in READY_FOR_TERMINATION state
            if flow.tcp_flow_state == TcpFlowState.READY_FOR_TERMINATION and (tcp.flags & 0x02):  # SYN
                return True

            # Check for FIN-ACK sequence completion
            if flow.tcp_flow_state == TcpFlowState.SECOND_FIN_FLAG_RECEIVED and (tcp.flags & 0x10):  # ACK
                return True

        return False

    def _finalize_flow(self, flow: FlowStats) -> None:
        """Finalize a flow's features."""
        try:
            current_time = flow.last_seen if flow.last_seen is not None else self.current_time_us

            # Add final duration to cumulative connection duration
            if flow.start_time is not None:
                flow.cumulative_connection_duration += (current_time - flow.start_time)

            # Finalize active time
            if flow.start_active_time and flow.end_active_time > flow.start_active_time:
                active_duration = flow.end_active_time - flow.start_active_time
                flow.active_times.append(active_duration)

            # Finalize idle time
            if flow.end_active_time < current_time:
                idle_duration = current_time - flow.end_active_time
                flow.idle_times.append(idle_duration)

            # Calculate active/idle statistics
            if flow.active_times:
                flow.active_mean = statistics.fmean(flow.active_times)
                flow.active_std = statistics.pstdev(flow.active_times)
                flow.active_max = max(flow.active_times)
                flow.active_min = min(flow.active_times)

            if flow.idle_times:
                flow.idle_mean = statistics.fmean(flow.idle_times)
                flow.idle_std = statistics.pstdev(flow.idle_times)
                flow.idle_max = max(flow.idle_times)
                flow.idle_min = min(flow.idle_times)

            feature_vector = flow.feature_vector()

            # Call the callback if it exists, otherwise use the queue
            if self.on_flow_finalized:
                self.on_flow_finalized(flow.flow_key, flow.last_seen, feature_vector)
            else:
                self.finalized_flows.append((flow.flow_key, flow.last_seen, feature_vector))

            self.finished_flow_count += 1
        except Exception as e:
            self.logger.error(f"Error finalizing flow: {str(e)}")

    def _cleanup_expired_flows(self, current_time: int) -> None:
        """Clean up expired flows based on the given current time in microseconds."""
        expired_flows = [key for key, flow in self.flows.items() if self._should_terminate_flow(flow, current_time)]
        for flow_key in expired_flows:
            self._finalize_flow(self.flows[flow_key])
            del self.flows[flow_key]
        if expired_flows:
            self.logger.info(f"Cleaned up {len(expired_flows)} expired flows")

    def _update_flow_features(self, flow: FlowStats, packet, is_forward: bool) -> None:
        """Update flow features based on packet."""
        current_time = self._get_packet_time_us(packet)

        # Update basic flow stats
        flow.packet_count += 1

        try:
            # --- Revised Header Length Calculation ---
            ip_layer = packet.getlayer(IP) or packet.getlayer(IPv6)
            tcp_layer = packet.getlayer(TCP)
            udp_layer = packet.getlayer(UDP)

            if ip_layer:
                # Calculate IP header length (more robust than relying solely on ihl)
                # This accounts for options by subtracting payload length from total layer length
                ip_header_length = len(ip_layer) - len(ip_layer.payload)
            else:
                ip_header_length = 0  # Should not happen if caught by _create_flow_key

            if tcp_layer:
                protocol = "TCP"
                # Calculate TCP header length (more robust than relying solely on dataofs)
                transport_header_length = len(tcp_layer) - len(tcp_layer.payload)
                payload_size = get_actual_transport_payload_size(ip_layer, tcp_layer)

                # --- TCP Retransmission Detection ---
                seq_ack = (tcp_layer.seq, tcp_layer.ack)
                if seq_ack in flow.tcp_seq_seen:
                    if is_forward:
                        flow._fwd_tcp_retrans_cnt += 1
                    else:
                        flow._bwd_tcp_retrans_cnt += 1
                else:
                    flow.tcp_seq_seen.add(seq_ack)

                # --- Initial Window Size Capture (Java-compatible) ---
                # --- Initial Window Size Capture (Java-compatible) ---
                if is_forward and flow.packet_count == 1:
                    flow.init_win_bytes_forward = tcp_layer.window
                elif not is_forward:
                    flow.init_win_bytes_backward = tcp_layer.window
            elif udp_layer:
                protocol = "UDP"
                # UDP header length is fixed at 8 bytes
                transport_header_length = 8
                payload_size = get_actual_transport_payload_size(ip_layer, udp_layer)
            else:
                protocol = "Other"
                transport_header_length = 0  # Should not happen
                payload_size = 0

            # Total header length for the packet (IP + TCP/UDP)
            header_length = ip_header_length + transport_header_length
            # --- End Revised Header Length Calculation ---

            # Update payload sizes and statistics
            if is_forward:
                flow.fwd_payload_sizes.append(payload_size)
                flow.fwd_packet_length_total += payload_size
                flow.fwd_packet_length_min = min(flow.fwd_packet_length_min, payload_size)
                flow.fwd_packet_length_max = max(flow.fwd_packet_length_max, payload_size)
                flow.fwd_header_length += header_length
                flow.fwd_header_length_1 = flow.fwd_header_length  # Duplicate for feature compatibility
                flow.min_seg_size_forward = min(flow.min_seg_size_forward, header_length)
                if payload_size > 0:
                    flow.act_data_pkt_fwd += 1
            else:
                flow.bwd_payload_sizes.append(payload_size)
                flow.bwd_packet_length_total += payload_size
                flow.bwd_packet_length_min = min(flow.bwd_packet_length_min, payload_size)
                flow.bwd_packet_length_max = max(flow.bwd_packet_length_max, payload_size)
                flow.bwd_header_length += header_length
                flow.min_seg_size_backward = min(flow.min_seg_size_backward, header_length)
                if payload_size > 0:
                    flow.act_data_pkt_bwd += 1

            # Update byte count
            flow.byte_count += payload_size
            flow.all_payload_sizes.append(payload_size)
            # Update timing
            if flow.start_time is None:
                flow.start_time = current_time
            flow.last_seen = current_time

            # Update inter-arrival times
            if flow.last_packet_time is not None:
                iat = current_time - flow.last_packet_time
                flow.flow_iat_stats.update(iat)
            flow.last_packet_time = current_time

            if is_forward:
                if flow.last_fwd_time is not None:
                    fwd_iat = current_time - flow.last_fwd_time
                    flow.fwd_iat_stats.update(fwd_iat)
                flow.last_fwd_time = current_time
                flow.fwd_packets.append((current_time, payload_size))
            else:
                if flow.last_bwd_time is not None:
                    bwd_iat = current_time - flow.last_bwd_time
                    flow.bwd_iat_stats.update(bwd_iat)
                flow.last_bwd_time = current_time
                flow.bwd_packets.append((current_time, payload_size))

            # Handle TCP flags and state transitions
            if TCP in packet:
                tcp = packet[TCP]

                if flow.protocol == "TCP" and flow.tcp_flow_state is None:
                    flow.tcp_flow_state = TcpFlowState.NONE

                # Update TCP state machine
                if tcp.flags & 0x01:  # FIN
                    if is_forward:
                        flow.fwd_fin_flags += 1
                        if flow.tcp_flow_state == TcpFlowState.NONE:
                            flow.tcp_flow_state = TcpFlowState.FIRST_FIN_FLAG_RECEIVED
                        elif flow.tcp_flow_state == TcpFlowState.FIRST_FIN_FLAG_RECEIVED and flow.bwd_fin_flags > 0:
                            flow.tcp_flow_state = TcpFlowState.SECOND_FIN_FLAG_RECEIVED
                    else:
                        flow.bwd_fin_flags += 1
                        if flow.tcp_flow_state == TcpFlowState.NONE:
                            flow.tcp_flow_state = TcpFlowState.FIRST_FIN_FLAG_RECEIVED
                        elif flow.tcp_flow_state == TcpFlowState.FIRST_FIN_FLAG_RECEIVED and flow.fwd_fin_flags > 0:
                            flow.tcp_flow_state = TcpFlowState.SECOND_FIN_FLAG_RECEIVED

                # Update flag counts
                if tcp.flags & 0x01:  # FIN
                    flow.fin_flag_count += 1
                if tcp.flags & 0x02:  # SYN
                    flow.syn_flag_count += 1
                    if is_forward:
                        flow.fwd_syn_flags += 1
                    else:
                        flow.bwd_syn_flags += 1
                if tcp.flags & 0x04:  # RST
                    flow.rst_flag_count += 1
                    flow.tcp_flow_state = TcpFlowState.READY_FOR_TERMINATION
                    if is_forward:
                        flow.fwd_rst_flags += 1
                    else:
                        flow.bwd_rst_flags += 1
                if tcp.flags & 0x08:  # PSH
                    flow.psh_flag_count += 1
                    if is_forward:
                        flow.fwd_psh_flags += 1
                    else:
                        flow.bwd_psh_flags += 1
                if tcp.flags & 0x10:  # ACK
                    flow.ack_flag_count += 1
                    if is_forward:
                        flow.fwd_ack_flags += 1
                    else:
                        flow.bwd_ack_flags += 1
                    if flow.tcp_flow_state == TcpFlowState.SECOND_FIN_FLAG_RECEIVED:
                        flow.tcp_flow_state = TcpFlowState.READY_FOR_TERMINATION
                if tcp.flags & 0x20:  # URG
                    flow.urg_flag_count += 1
                    if is_forward:
                        flow.fwd_urg_flags += 1
                    else:
                        flow.bwd_urg_flags += 1
                if tcp.flags & 0x40:  # ECE
                    flow.ece_flag_count += 1
                    if is_forward:
                        flow.fwd_ece_flags += 1
                    else:
                        flow.bwd_ece_flags += 1
                if tcp.flags & 0x80:  # CWR
                    flow.cwr_flag_count += 1
                    if is_forward:
                        flow.fwd_cwr_flags += 1
                    else:
                        flow.bwd_cwr_flags += 1

            # Update bulk transfer features
            self._update_bulk_features(current_time, payload_size, flow, is_forward)

            # Update subflow features
            self._detect_update_subflows(flow, current_time)

            # Update active/idle times
            self._update_active_idle(flow, current_time)

        except Exception as e:
            self.logger.error(f"Error during header/payload calculation for packet {packet.summary()}: {e}")
            # Handle error appropriately, maybe return or set defaults
            payload_size = 0
            header_length = 0  # Or some reasonable default/error value

    def _process_packet(self, packet) -> None:
        """Process each captured packet."""
        try:
            flow_key = self._create_flow_key(packet)
            if not flow_key:
                return

            current_time = self._get_packet_time_us(packet)
            self.current_time_us = current_time

            if TCP in packet and packet[TCP].flags & 0x04 and flow_key not in self.flows:
                return
            if flow_key in self.flows:
                flow = self.flows[flow_key]

                if self._should_terminate_flow(flow, current_time, packet):
                    # Calculate duration and gap for cumulative connection duration
                    is_rst_packet = TCP in packet and bool(packet[TCP].flags & 0x04)
                    is_fin_completion_ack = (
                        TCP in packet
                        and flow.tcp_flow_state == TcpFlowState.SECOND_FIN_FLAG_RECEIVED
                        and bool(packet[TCP].flags & 0x10)
                    )
                    duration = current_time - flow.start_time if flow.start_time is not None else 0
                    gap = current_time - flow.last_seen if flow.last_seen is not None else 0

                    # Finalize the current flow
                    self._finalize_flow(flow)
                    del self.flows[flow_key]

                    # Do not create a new flow from a terminating packet
                    if is_rst_packet or is_fin_completion_ack:
                        return

                    # Create new flow with accumulated duration
                    self.flows[flow_key] = FlowStats(flow_key=flow_key)
                    flow = self.flows[flow_key]
                    flow.start_time = current_time
                    flow.cumulative_connection_duration = duration + gap  # Accumulate prior duration and gap

                    # Handle TCP flow initialization
                    if TCP in packet:
                        flow.protocol = "TCP"
                        flow.tcp_flow_state = TcpFlowState.NONE
                        tcp = packet[TCP]

                        # Handle SYN-ACK as first packet
                        if tcp.flags & 0x12 == 0x12:  # SYN-ACK
                            forward_ip = packet[IP].dst if IP in packet else packet[IPv6].dst
                            backward_ip = packet[IP].src if IP in packet else packet[IPv6].src
                            forward_port = tcp.dport
                            backward_port = tcp.sport
                            is_forward = True
                        # Handle SYN only
                        elif tcp.flags & 0x02 and not (tcp.flags & 0x10):  # SYN only
                            forward_ip = packet[IP].src if IP in packet else packet[IPv6].src
                            backward_ip = packet[IP].dst if IP in packet else packet[IPv6].dst
                            forward_port = tcp.sport
                            backward_port = tcp.dport
                            is_forward = True
                        else:
                            self.logger.warning("TCP flow started with non-SYN packet")
                            forward_ip = packet[IP].src if IP in packet else packet[IPv6].src
                            backward_ip = packet[IP].dst if IP in packet else packet[IPv6].dst
                            forward_port = tcp.sport
                            backward_port = tcp.dport
                            is_forward = True
                    elif UDP in packet:
                        flow.protocol = "UDP"
                        forward_ip = packet[IP].src if IP in packet else packet[IPv6].src
                        backward_ip = packet[IP].dst if IP in packet else packet[IPv6].dst
                        forward_port = packet[UDP].sport
                        backward_port = packet[UDP].dport
                        is_forward = True
                    else:
                        return

                    # Set flow direction information
                    flow.forward_ip = forward_ip
                    flow.backward_ip = backward_ip
                    flow.forward_port = forward_port
                    flow.backward_port = backward_port
                else:
                    # Determine flow direction for existing flow
                    is_forward = (IP in packet and packet[IP].src == flow.forward_ip and
                                ((TCP in packet and packet[TCP].sport == flow.forward_port) or
                                 (UDP in packet and packet[UDP].sport == flow.forward_port))) or \
                               (IPv6 in packet and packet[IPv6].src == flow.forward_ip and
                                ((TCP in packet and packet[TCP].sport == flow.forward_port) or
                                 (UDP in packet and packet[UDP].sport == flow.forward_port)))
            else:
                # Handle new flow creation
                self.flows[flow_key] = FlowStats(flow_key=flow_key)
                flow = self.flows[flow_key]
                flow.start_time = current_time

                if TCP in packet:
                    flow.protocol = "TCP"
                    flow.tcp_flow_state = TcpFlowState.NONE
                    tcp = packet[TCP]

                    # Handle SYN-ACK as first packet
                    if tcp.flags & 0x12 == 0x12:  # SYN-ACK
                        forward_ip = packet[IP].dst if IP in packet else packet[IPv6].dst
                        backward_ip = packet[IP].src if IP in packet else packet[IPv6].src
                        forward_port = tcp.dport
                        backward_port = tcp.sport
                        is_forward = True
                    # Handle SYN only
                    elif tcp.flags & 0x02 and not (tcp.flags & 0x10):  # SYN only
                        forward_ip = packet[IP].src if IP in packet else packet[IPv6].src
                        backward_ip = packet[IP].dst if IP in packet else packet[IPv6].dst
                        forward_port = tcp.sport
                        backward_port = tcp.dport
                        is_forward = True
                    else:
                        self.logger.warning("TCP flow started with non-SYN packet")
                        forward_ip = packet[IP].src if IP in packet else packet[IPv6].src
                        backward_ip = packet[IP].dst if IP in packet else packet[IPv6].dst
                        forward_port = tcp.sport
                        backward_port = tcp.dport
                        is_forward = True
                elif UDP in packet:
                    flow.protocol = "UDP"
                    forward_ip = packet[IP].src if IP in packet else packet[IPv6].src
                    backward_ip = packet[IP].dst if IP in packet else packet[IPv6].dst
                    forward_port = packet[UDP].sport
                    backward_port = packet[UDP].dport
                    is_forward = True
                else:
                    return

                # Set flow direction information
                flow.forward_ip = forward_ip
                flow.backward_ip = backward_ip
                flow.forward_port = forward_port
                flow.backward_port = backward_port

            # Update flow features
            self._update_flow_features(flow, packet, is_forward)

            # Cleanup expired flows periodically
            if current_time - self.last_cleanup > self.cleanup_interval:
                self._cleanup_expired_flows(current_time)
                self.last_cleanup = current_time

        except Exception as e:
            self.logger.error(f"Error processing packet: {str(e)}")

    def packet_callback(self, packet) -> None:
        """Process a packet safely and track live arrival time."""
        with self._flow_lock:
            self._process_packet(packet)
            if self._live_capture_active:
                flow_key = self._create_flow_key(packet)
                if flow_key in self.flows:
                    self._live_last_seen_monotonic[flow_key] = time.monotonic()

    def maintain_live_flows(self) -> int:
        """Finalize flows inactive during live capture; safe during packet silence."""
        with self._flow_lock:
            now = time.monotonic()
            expired = [key for key, seen in self._live_last_seen_monotonic.items()
                       if key in self.flows and now - seen >= self.LIVE_IDLE_TIMEOUT_SECONDS]
            for key in expired:
                self._finalize_flow(self.flows[key])
                del self.flows[key]
                self._live_last_seen_monotonic.pop(key, None)
            for key in list(self._live_last_seen_monotonic):
                if key not in self.flows:
                    del self._live_last_seen_monotonic[key]
            if expired:
                self.logger.info("Finalized %d live idle flows", len(expired))
            return len(expired)

    def finalize_all(self) -> None:
        """Finalize every open flow safely and clear live tracking state."""
        with self._flow_lock:
            for flow_key in list(self.flows):
                self._finalize_flow(self.flows[flow_key])
                del self.flows[flow_key]
            self._live_last_seen_monotonic.clear()

    def start_capture(self, count: Optional[int] = None) -> None:
        """Start capturing network traffic."""
        try:
            self.logger.info(f"Starting capture on interface {self.interface} (promiscuous mode: {self.promisc})")
            scapy_interface = self._get_scapy_interface(self.interface)
            if not scapy_interface:
                self.logger.error(f"Could not find Scapy interface for {self.interface}")
                return
            sniff(iface=scapy_interface, prn=self.packet_callback, count=count, store=0, promisc=self.promisc)
        except Exception as e:
            self.logger.error(f"Error starting packet capture: {str(e)}")
            raise

    def get_flow_statistics(self) -> Dict[str, Dict]:
        """Get statistics for all active flows."""
        return {flow_key: {'features': flow.feature_vector(), 'timestamp': flow.last_seen}
                for flow_key, flow in self.flows.items()}

    def get_finalized_flows(self) -> Tuple[List[str], List[Dict[str, float]], List[float]]:
        """Get the list of finalized flows."""
        sorted_flows = sorted(self.finalized_flows, key=lambda x: x[1])  # Sort by timestamp
        flow_keys = [flow[0] for flow in sorted_flows]
        timestamps = [flow[1] for flow in sorted_flows]
        feature_vectors = [flow[2] for flow in sorted_flows]
        return flow_keys, feature_vectors, timestamps
