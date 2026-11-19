# AURA-IDS: Modified pycicflowmeter



## Original package

- Package: pycicflowmeter

- Version: 0.1.0

- License: MIT

- Original copyright: Copyright (c) 2026 Shahid Wani



The original MIT license is included in this directory.



## AURA-IDS modifications



### analyzer.py

- TCP initial-window handling adjusted to follow the inspected Java reference behavior.

- TCP flow termination handling updated to avoid creating new flows from terminating RST and final ACK packets.

- Subflow initialization and update behavior reviewed against the Java reference.



### flow.py

- Packet Length Standard Deviation and Variance changed to sample statistics.

- Average Packet Size calculation adjusted to reproduce the observed CICIDS2017 calculation convention.



### writer.py

- Flow ID generation adjusted to preserve directional source and destination port identity.



## Validation



The modifications were tested using controlled packet captures and synthetic cases.



Validation included:

- TCP initial-window checks.

- TCP RST and connection-termination checks.

- Directional source and destination port checks.

- Packet-length statistics checks.

- Average Packet Size comparison against CICIDS2017 data.



These tests do not establish complete equivalence with every historical CICFlowMeter version or every possible packet sequence.



## Important limitations

- The exact CICFlowMeter version originally used to generate CICIDS2017 has not been conclusively established.

- Complete feature-by-feature Java parity has not yet been demonstrated.

- Directional IP reconstruction in the writer has an edge case when both endpoints use the same port.

- Further packet-level and cross-version validation is required.



This directory preserves the modified package source used during AURA-IDS development.
