from collections import deque
import statistics
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional

class TcpFlowState(IntEnum):
    """TCP flow states aligned with CICFlowMeter."""
    NONE = 0
    FIRST_FIN_FLAG_RECEIVED = 1
    SECOND_FIN_FLAG_RECEIVED = 2
    READY_FOR_TERMINATION = 3
    TERMINATED = 4

class RunningStats:
    """Class to maintain running statistics for a series of values."""
    def __init__(self):
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.min = float('inf')
        self.max = 0.0
        self.total = 0.0

    def update(self, value: float) -> None:
        """Update statistics with a new value."""
        self.count += 1
        self.min = min(self.min, value)
        self.max = max(self.max, value)
        self.total += value

        # Welford's online algorithm for mean and variance
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    @property
    def std(self) -> float:
        """Calculate standard deviation."""
        return (self.m2 / (self.count - 1)) ** 0.5 if self.count > 1 else 0.0

class FlowStats:
    """Class to store and calculate flow statistics."""
    def __init__(self, flow_key: str):
        """Initialize flow statistics."""
        self.flow_key = flow_key
        self.protocol = ""
        self.start_time = None  # Will be set in microseconds
        self.last_seen = None  # Will be set in microseconds
        self.tcp_flow_state = None  # Will be set to TcpFlowState.NONE for TCP flows
        self.cumulative_connection_duration = 0  # Track duration across related flows

        # Flow direction tracking
        self.forward_ip = None
        self.forward_port = None
        self.backward_ip = None
        self.backward_port = None

        # ICMP-specific fields (not used since we skip ICMP)
        self.icmp_type = -1
        self.icmp_code = -1

        # TCP flag counters (directional)
        self.fwd_fin_flags = 0
        self.bwd_fin_flags = 0
        self.fwd_syn_flags = 0
        self.bwd_syn_flags = 0
        self.fwd_rst_flags = 0
        self.bwd_rst_flags = 0
        self.fwd_psh_flags = 0
        self.bwd_psh_flags = 0
        self.fwd_ack_flags = 0
        self.bwd_ack_flags = 0
        self.fwd_urg_flags = 0
        self.bwd_urg_flags = 0
        self.fwd_ece_flags = 0
        self.bwd_ece_flags = 0
        self.fwd_cwr_flags = 0  # Renamed from cwe
        self.bwd_cwr_flags = 0  # Renamed from cwe

        # TCP retransmission tracking (internal, not in input vector)
        self.tcp_seq_seen = set()  # Track seen (seq, ack) pairs
        self._fwd_tcp_retrans_cnt = 0  # Internal retransmission counter
        self._bwd_tcp_retrans_cnt = 0  # Internal retransmission counter

        # Packet timing tracking (in microseconds)
        self.last_packet_time = None
        self.last_fwd_time = None
        self.last_bwd_time = None

        # IAT statistics using RunningStats (in microseconds)
        self.flow_iat_stats = RunningStats()
        self.fwd_iat_stats = RunningStats()
        self.bwd_iat_stats = RunningStats()

        # Active/idle time tracking (in microseconds)
        self.start_active_time = None
        self.end_active_time = None
        self.active_times = []
        self.idle_times = []

        # Basic flow features
        self.packet_count = 0
        self.byte_count = 0
        self.flow_bytes_s = 0.0
        self.flow_packets_s = 0.0

        # Forward direction features
        self.fwd_packets = []
        self.fwd_payload_sizes = []
        self.fwd_packet_length_min = float('inf')
        self.fwd_packet_length_max = 0.0
        self.fwd_packet_length_mean = 0.0
        self.fwd_packet_length_std = 0.0
        self.fwd_packets_s = 0.0
        self.fwd_header_length = 0
        self.fwd_packet_length_total = 0
        self.fwd_packet_length_variance = 0.0
        self.act_data_pkt_fwd = 0

        # Backward direction features
        self.bwd_packets = []
        self.bwd_payload_sizes = []
        self.bwd_packet_length_min = float('inf')
        self.bwd_packet_length_max = 0.0
        self.bwd_packet_length_mean = 0.0
        self.bwd_packet_length_std = 0.0
        self.bwd_packets_s = 0.0
        self.bwd_header_length = 0
        self.bwd_packet_length_total = 0
        self.bwd_packet_length_variance = 0.0
        self.act_data_pkt_bwd = 0

        # TCP-specific features
        self.init_win_bytes_forward = 0
        self.init_win_bytes_backward = 0
        self.min_seg_size_forward = float('inf')
        self.min_seg_size_backward = float('inf')
        self.fin_flag_count = 0
        self.syn_flag_count = 0
        self.rst_flag_count = 0
        self.psh_flag_count = 0
        self.ack_flag_count = 0
        self.urg_flag_count = 0
        self.ece_flag_count = 0
        self.cwr_flag_count = 0  # Renamed from cwe

        # Subflow tracking (aligned with CICFlowMeter)
        self.subflow_count = 0  # Start at 0, increment only on gaps > 1s
        self.sfLastPacketTS = -1  # Timestamp of last packet for subflow logic
        self.sfAcHelper = -1  # Helper for subflow duration/idle time

        # Active/idle time features
        self.active_std = 0.0
        self.active_min = float('inf')
        self.active_max = 0.0
        self.active_mean = 0.0
        self.idle_min = float('inf')
        self.idle_max = 0.0
        self.idle_mean = 0.0
        self.idle_std = 0.0

        # Flow ratios
        self.down_up_ratio = 0.0
        self.fwd_bwd_ratio = 0.0

        # Bulk transfer state (aligned with CICFlowMeter)
        self.bulk_state = {
            'fwd': {
                'start_helper': 0,
                'count_helper': 0,
                'size_helper': 0,
                'last_bulk_ts': 0,
                'total_count': 0,
                'total_size': 0,
                'total_duration': 0,
                'state_count': 0
            },
            'bwd': {
                'start_helper': 0,
                'count_helper': 0,
                'size_helper': 0,
                'last_bulk_ts': 0,
                'total_count': 0,
                'total_size': 0,
                'total_duration': 0,
                'state_count': 0
            }
        }

        # All payload sizes for min_packet_length calculation
        self.all_payload_sizes = []

        # Additional features
        self.destination_port = 0
        self.fwd_avg_bytes_bulk = 0.0
        self.bwd_avg_bytes_bulk = 0.0
        self.fwd_avg_packets_bulk = 0.0
        self.bwd_avg_packets_bulk = 0.0
        self.fwd_avg_bulk_rate = 0.0
        self.bwd_avg_bulk_rate = 0.0
        self.subflow_fwd_packets = 0
        self.subflow_bwd_packets = 0
        self.packet_length_mean = 0.0
        self.packet_length_std = 0.0
        self.packet_length_variance = 0.0
        self.average_packet_size = 0.0
        self.fwd_header_length_1 = 0  # Duplicate of fwd_header_length for feature compatibility

    def feature_vector(self) -> Dict[str, float]:
        """Per-flow feature dict; keys follow the CICFlowMeter feature names."""
        # Calculate dynamic statistics
        fwd_packet_count = len(self.fwd_packets)
        bwd_packet_count = len(self.bwd_packets)
        fwd_payload_total = sum(self.fwd_payload_sizes) if self.fwd_payload_sizes else 0
        bwd_payload_total = sum(self.bwd_payload_sizes) if self.bwd_payload_sizes else 0

        # Flow duration in microseconds
        flow_duration = self.last_seen - self.start_time if self.last_seen and self.start_time else 0

        # Packet length statistics
        if self.fwd_payload_sizes:
            fwd_packet_length_mean = statistics.fmean(self.fwd_payload_sizes)
            fwd_packet_length_std = statistics.pstdev(self.fwd_payload_sizes)
        else:
            fwd_packet_length_mean = 0.0
            fwd_packet_length_std = 0.0

        if self.bwd_payload_sizes:
            bwd_packet_length_mean = statistics.fmean(self.bwd_payload_sizes)
            bwd_packet_length_std = statistics.pstdev(self.bwd_payload_sizes)
        else:
            bwd_packet_length_mean = 0.0
            bwd_packet_length_std = 0.0

        if self.all_payload_sizes:
            packet_length_min = min(self.all_payload_sizes)
            packet_length_max = max(self.all_payload_sizes)
            packet_length_mean = statistics.mean(self.all_payload_sizes)
            packet_length_std = statistics.stdev(self.all_payload_sizes) if len(self.all_payload_sizes) > 1 else 0.0
            packet_length_variance = statistics.variance(self.all_payload_sizes) if len(self.all_payload_sizes) > 1 else 0.0
        else:
            packet_length_min = 0.0
            packet_length_max = 0.0
            packet_length_mean = 0.0
            packet_length_std = 0.0
            packet_length_variance = 0.0

        # IAT statistics in microseconds
        flow_iat_mean = self.flow_iat_stats.mean if self.flow_iat_stats.count > 0 else 0.0
        flow_iat_std = self.flow_iat_stats.std if self.flow_iat_stats.count > 0 else 0.0
        flow_iat_max = self.flow_iat_stats.max if self.flow_iat_stats.count > 0 else 0.0
        flow_iat_min = self.flow_iat_stats.min if self.flow_iat_stats.count > 0 else 0.0

        fwd_iat_total = self.fwd_iat_stats.total if self.fwd_iat_stats.count > 0 else 0.0
        fwd_iat_mean = self.fwd_iat_stats.mean if self.fwd_iat_stats.count > 0 else 0.0
        fwd_iat_std = self.fwd_iat_stats.std if self.fwd_iat_stats.count > 0 else 0.0
        fwd_iat_max = self.fwd_iat_stats.max if self.fwd_iat_stats.count > 0 else 0.0
        fwd_iat_min = self.fwd_iat_stats.min if self.fwd_iat_stats.count > 0 else 0.0

        bwd_iat_total = self.bwd_iat_stats.total if self.bwd_iat_stats.count > 0 else 0.0
        bwd_iat_mean = self.bwd_iat_stats.mean if self.bwd_iat_stats.count > 0 else 0.0
        bwd_iat_std = self.bwd_iat_stats.std if self.bwd_iat_stats.count > 0 else 0.0
        bwd_iat_max = self.bwd_iat_stats.max if self.bwd_iat_stats.count > 0 else 0.0
        bwd_iat_min = self.bwd_iat_stats.min if self.bwd_iat_stats.count > 0 else 0.0

        # Flow rates (duration in microseconds to seconds)
        if flow_duration > 0:
            flow_bytes_s = self.byte_count / (flow_duration / 1_000_000.0)
            flow_packets_s = self.packet_count / (flow_duration / 1_000_000.0)
            fwd_packets_s = fwd_packet_count / (flow_duration / 1_000_000.0)
            bwd_packets_s = bwd_packet_count / (flow_duration / 1_000_000.0)
        else:
            flow_bytes_s = -1.0    # Match CICFlowMeter
            flow_packets_s = -1.0  # Match CICFlowMeter
            fwd_packets_s = 0.0    # Already matches CICFlowMeter
            bwd_packets_s = 0.0    # Already matches CICFlowMeter

        # Subflow features (aligned with CICFlowMeter)
        if self.subflow_count > 0:
            subflow_fwd_packets = fwd_packet_count / self.subflow_count
            subflow_fwd_bytes = fwd_payload_total / self.subflow_count
            subflow_bwd_packets = bwd_packet_count / self.subflow_count
            subflow_bwd_bytes = bwd_payload_total / self.subflow_count
        else:
            subflow_fwd_packets = 0
            subflow_fwd_bytes = 0
            subflow_bwd_packets = 0
            subflow_bwd_bytes = 0

        # Bulk features
        if self.bulk_state['fwd']['state_count'] > 0:
            fwd_bytes_bulk_avg = self.bulk_state['fwd']['total_size'] / self.bulk_state['fwd']['state_count']
            fwd_packet_bulk_avg = self.bulk_state['fwd']['total_count'] / self.bulk_state['fwd']['state_count']
            fwd_bulk_rate_avg = self.bulk_state['fwd']['total_size'] / (self.bulk_state['fwd']['total_duration'] / 1_000_000.0 or 1e-6)
        else:
            fwd_bytes_bulk_avg = 0.0
            fwd_packet_bulk_avg = 0.0
            fwd_bulk_rate_avg = 0.0

        if self.bulk_state['bwd']['state_count'] > 0:
            bwd_bytes_bulk_avg = self.bulk_state['bwd']['total_size'] / self.bulk_state['bwd']['state_count']
            bwd_packet_bulk_avg = self.bulk_state['bwd']['total_count'] / self.bulk_state['bwd']['state_count']
            bwd_bulk_rate_avg = self.bulk_state['bwd']['total_size'] / (self.bulk_state['bwd']['total_duration'] / 1_000_000.0 or 1e-6)
        else:
            bwd_bytes_bulk_avg = 0.0
            bwd_packet_bulk_avg = 0.0
            bwd_bulk_rate_avg = 0.0

        # Active/idle statistics
        if self.active_times:
            active_mean = statistics.fmean(self.active_times)
            active_std = statistics.pstdev(self.active_times)
            active_max = max(self.active_times)
            active_min = min(self.active_times)
        else:
            active_mean = 0.0
            active_std = 0.0
            active_max = 0.0
            active_min = 0.0

        if self.idle_times:
            idle_mean = statistics.fmean(self.idle_times)
            idle_std = statistics.pstdev(self.idle_times)
            idle_max = max(self.idle_times)
            idle_min = min(self.idle_times)
        else:
            idle_mean = 0.0
            idle_std = 0.0
            idle_max = 0.0
            idle_min = 0.0

        # Ratios
        down_up_ratio = bwd_packet_count / fwd_packet_count if fwd_packet_count > 0 else 0.0

        # Average packet size
        average_packet_size = sum(self.all_payload_sizes) / self.packet_count if self.packet_count > 0 else 0.0
        # Protocol mapping
        protocol_map = {"TCP": 6, "UDP": 17}
        protocol_value = protocol_map.get(self.protocol, 0)

        # Src and Dst ports
        src_port = self.forward_port
        dst_port = self.backward_port

        return {
            'Src Port': src_port,
            'Dst Port': dst_port,
            'Protocol': protocol_value,
            'Flow Duration': flow_duration,
            'Total Fwd Packet': fwd_packet_count,
            'Total Bwd packets': bwd_packet_count,
            'Total Length of Fwd Packet': fwd_payload_total,
            'Total Length of Bwd Packet': bwd_payload_total,
            'Fwd Packet Length Max': self.fwd_packet_length_max,
            'Fwd Packet Length Min': self.fwd_packet_length_min if self.fwd_packet_length_min != float('inf') else 0,
            'Fwd Packet Length Mean': fwd_packet_length_mean,
            'Fwd Packet Length Std': fwd_packet_length_std,
            'Bwd Packet Length Max': self.bwd_packet_length_max,
            'Bwd Packet Length Min': self.bwd_packet_length_min if self.bwd_packet_length_min != float('inf') else 0,
            'Bwd Packet Length Mean': bwd_packet_length_mean,
            'Bwd Packet Length Std': bwd_packet_length_std,
            'Flow Bytes/s': flow_bytes_s,
            'Flow Packets/s': flow_packets_s,
            'Flow IAT Mean': flow_iat_mean,
            'Flow IAT Std': flow_iat_std,
            'Flow IAT Max': flow_iat_max,
            'Flow IAT Min': flow_iat_min,
            'Fwd IAT Total': fwd_iat_total,
            'Fwd IAT Mean': fwd_iat_mean,
            'Fwd IAT Std': fwd_iat_std,
            'Fwd IAT Max': fwd_iat_max,
            'Fwd IAT Min': fwd_iat_min,
            'Bwd IAT Total': bwd_iat_total,
            'Bwd IAT Mean': bwd_iat_mean,
            'Bwd IAT Std': bwd_iat_std,
            'Bwd IAT Max': bwd_iat_max,
            'Bwd IAT Min': bwd_iat_min,
            'Fwd PSH Flags': self.fwd_psh_flags,
            'Bwd PSH Flags': self.bwd_psh_flags,
            'Fwd URG Flags': self.fwd_urg_flags,
            'Bwd URG Flags': self.bwd_urg_flags,
            'Fwd Header Length': self.fwd_header_length,
            'Bwd Header Length': self.bwd_header_length,
            'Fwd Packets/s': fwd_packets_s,
            'Bwd Packets/s': bwd_packets_s,
            'Packet Length Min': packet_length_min,
            'Packet Length Max': packet_length_max,
            'Packet Length Mean': packet_length_mean,
            'Packet Length Std': packet_length_std,
            'Packet Length Variance': packet_length_variance,
            'FIN Flag Count': self.fin_flag_count,
            'SYN Flag Count': self.syn_flag_count,
            'RST Flag Count': self.rst_flag_count,
            'PSH Flag Count': self.psh_flag_count,
            'ACK Flag Count': self.ack_flag_count,
            'URG Flag Count': self.urg_flag_count,
            'CWR Flag Count': self.cwr_flag_count,
            'ECE Flag Count': self.ece_flag_count,
            'Down/Up Ratio': down_up_ratio,
            'Average Packet Size': average_packet_size,
            'Fwd Segment Size Avg': fwd_packet_length_mean,
            'Bwd Segment Size Avg': bwd_packet_length_mean,
            'Fwd Bytes/Bulk Avg': fwd_bytes_bulk_avg,
            'Fwd Packet/Bulk Avg': fwd_packet_bulk_avg,
            'Fwd Bulk Rate Avg': fwd_bulk_rate_avg,
            'Bwd Bytes/Bulk Avg': bwd_bytes_bulk_avg,
            'Bwd Packet/Bulk Avg': bwd_packet_bulk_avg,
            'Bwd Bulk Rate Avg': bwd_bulk_rate_avg,
            'Subflow Fwd Packets': subflow_fwd_packets,
            'Subflow Fwd Bytes': subflow_fwd_bytes,
            'Subflow Bwd Packets': subflow_bwd_packets,
            'Subflow Bwd Bytes': subflow_bwd_bytes,
            'FWD Init Win Bytes': self.init_win_bytes_forward,
            'Bwd Init Win Bytes': self.init_win_bytes_backward,
            'Fwd Act Data Pkts': self.act_data_pkt_fwd,
            'Fwd Seg Size Min': self.min_seg_size_forward if self.min_seg_size_forward != float('inf') else 0,
            'Active Mean': active_mean,
            'Active Std': active_std,
            'Active Max': active_max,
            'Active Min': active_min,
            'Idle Mean': idle_mean,
            'Idle Std': idle_std,
            'Idle Max': idle_max,
            'Idle Min': idle_min
        }
