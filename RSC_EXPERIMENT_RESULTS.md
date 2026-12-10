# AURA-IDS — RSC Packet Capture Experiment and Live Monitoring Integration



## 1. Objective



To investigate oversized IPv4 packet records observed during Windows Wi-Fi packet capture and determine whether Receive Segment Coalescing (RSC) contributes to the issue.



A secondary objective is to document the current AURA-IDS live monitoring architecture and identify the remaining packet-to-flow feature compatibility work.



## 2. Experimental Environment



- Operating System: Windows

- Network Adapter: Realtek RTL8822CE 802.11ac PCIe Adapter

- Experimental Capture Tool: Wireshark Dumpcap

- Capture Interface: Wi-Fi (Interface 4)

- Packet Analysis: Python and Scapy

- Test Traffic: 10 MB HTTPS download from Cloudflare speed test endpoint

- Destination Port: TCP 443



## 3. Experiment A — RSC Enabled



A controlled HTTPS download was captured while RSC was enabled.



Results from the verified capture:



| Measurement | Result |

|---|---:|

| Matched packets | 2,948 |

| Inbound TCP payload | 10,020,104 bytes |

| Outbound TCP payload | 698 bytes |

| Oversized IPv4 records | 554 |

| Maximum IPv4 length | 64,280 bytes |

| Maximum TCP payload | 64,240 bytes |

| Capture drops | 0 |



A subsequent capture also showed 1,123 oversized records, with a maximum IPv4 length of 64,280 bytes.



## 4. Experiment B — RSC Disabled



RSC was disabled on the Wi-Fi adapter.



Configuration verification:



- IPv4Enabled: False

- IPv6Enabled: False



A new controlled 10 MB HTTPS download was captured.



Results:



| Measurement | Result |

|---|---:|

| Matched packets | 9,856 |

| Inbound TCP payload | 10,019,834 bytes |

| Outbound TCP payload | 698 bytes |

| Oversized IPv4 records | 0 |

| Maximum IPv4 length | 1,492 bytes |

| Maximum TCP payload | 1,452 bytes |

| Total captured packets | 13,550 |

| Capture drops | 0 |



## 5. Analysis



The RSC-enabled captures contained numerous oversized IPv4 records, some reaching 64,280 bytes.



After RSC was disabled, the controlled capture contained no IPv4 records larger than 1,500 bytes.



The inbound payload volumes were approximately equal in both experiments, indicating that the downloads transferred comparable amounts of data.



These results provide experimental evidence that RSC contributes to oversized receive records in the tested Windows packet capture configuration.



However, the experiments used separate TCP sessions rather than an identical repeated A/B workload. Other capture-path offloads and driver behavior have not been independently excluded.



Therefore, the findings support an association between RSC and oversized receive records, rather than proving RSC is their only possible cause.



## 6. Conclusion



For the tested Windows Wi-Fi configuration, disabling RSC eliminated the observed oversized IPv4 records during the controlled capture.



RSC-disabled capture is therefore a useful configuration for subsequent packet-to-flow compatibility experiments.



This experiment does not establish complete CICFlowMeter feature parity. Flow extraction, feature calculations, units, and preprocessing must still be validated against the CICIDS2017 training pipeline.



## 7. Current AURA-IDS Live Monitoring Architecture



The current live monitoring implementation uses Scapy and Npcap for packet capture. Dumpcap was used for the separate RSC investigation and is not the primary live capture component.



The implemented processing pipeline is:



1. Capture network packets through Scapy and Npcap.

2. Process packets using the integrated FlowMeter implementation.

3. Construct bidirectional network flows.

4. Extract the selected 30 features.

5. Apply the production model's training-time preprocessing.

6. Perform LightGBM inference.

7. Publish prediction events to the backend.

8. Display monitoring events and predictions in the browser dashboard.



The production LightGBM model and its existing artifacts remain separate from the experimental open-set model artifacts.



### 7.1 Dashboard-Controlled Sensor



Browser-based sensor controls have been implemented.



The dashboard communicates with the backend through:



- `GET /api/sensor/status`

- `POST /api/sensor/start`

- `POST /api/sensor/stop`



The backend manages the live monitoring subprocess and provides its running status.



The sensor supports graceful stopping, including finalization of active flows and flushing of pending predictions.



### 7.2 Drift and Unknown-Attack Experiments



The project also contains separate experimental components:



- ADWIN-based prediction drift monitoring.

- Source-file-held-out open-set classification and novelty detection.

- An analyst-feedback-based adaptive learning workflow.



The source-held-out experiment separates four attack categories from classifier training and evaluates them using held-out source files. Its final saved dataset audit reports zero hash-based feature-vector overlaps between training, validation, and test splits.



The novelty detector remains experimental. Its validation-calibrated thresholds do not guarantee equivalent false-positive rates on unseen live traffic.



Adaptive learning is currently a controlled demonstration workflow. Candidate models are evaluated separately, and production model replacement is not automatic.



## 8. Implementation Status



| Component | Status |

|---|---|

| Production LightGBM inference | Implemented |

| 30-feature model input validation | Implemented |

| Scapy + Npcap live packet capture | Implemented |

| Bidirectional flow processing | Implemented |

| Backend prediction event integration | Implemented |

| Dashboard live monitoring controls | Implemented |

| Graceful sensor stop and flow finalization | Implemented |

| ADWIN drift monitoring | Experimental integration |

| Source-held-out unknown-attack evaluation | Experimental |

| Analyst-feedback adaptive learning | Demonstration workflow |

| Live feature compatibility validation | Pending |



## 9. Next Milestone



**Validate live flow feature compatibility against CICIDS2017 training feature definitions and units.**



The validation should cover:



1. Confirming the exact names and order of all 30 selected features.

2. Comparing FlowMeter calculations with the original CICFlowMeter feature definitions.

3. Checking units, such as bytes, packets, durations, and rates.

4. Verifying bidirectional flow direction and TCP flag calculations.

5. Checking handling of zero-duration flows, missing values, and infinite values.

6. Comparing representative offline and live flow feature vectors.

7. Measuring prediction stability after feature compatibility is established.



The goal is to establish that the live sensor supplies the production model with correctly calculated and consistently ordered features.



## 10. Overall Experiment Status



**RSC investigation:** Completed for the initial controlled experiments.



**Live monitoring integration:** Implemented and tested, including dashboard-controlled start and stop.



**Production inference integration:** Implemented.



**Open-set and adaptive learning:** Experimental components; further validation is required.



**Next milestone:** Validate live packet-to-flow feature compatibility with the production training pipeline.
