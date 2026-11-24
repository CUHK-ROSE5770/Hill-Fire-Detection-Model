# Section 3: System Design, Architecture & Multi-UAV Swarm Simulation

This folder contains the Section 3 report manuscript, self-created system architecture diagram generator, and the 2.5D multi-UAV hill-fire swarm simulation for the **ROSE5770 Mini-Project** (*Cooperative Multi-UAV Swarm System for Early Hill Fire Detection and Perimeter Tracking in Hong Kong Country Parks*).

## Contents

- `Section3_System_Design_and_Methodology.md` — Complete Section 3 report text (~880 prose words, excluding Table 2, captions, and references), Table 2, and APA 6th references.
- `generate_architecture_fig.py` — Programmatically generates the self-created 300 DPI **Figure 2** (`outputs/figure2_system_architecture.png`).
- `swarm_sim.py` — Runs the 2.5D Hong Kong country park DEM + wind-driven elliptical fire spread + 4-UAV decentralized APF/Voronoi swarm simulation vs. Single-UAV baseline, generating:
  - `outputs/figure4_swarm_simulation.png` (300 DPI 2×2 report figure)
  - `outputs/swarm_demo.mp4` & `outputs/swarm_demo.gif` (PPT presentation animation)
  - `outputs/simulation_metrics.json` (exact reproducible quantitative metrics)
- `requirements.txt` — Python dependencies (`numpy`, `matplotlib`, `Pillow`).

## Quick Start

```bash
pip install -r section3_system_design/requirements.txt
python3 section3_system_design/generate_architecture_fig.py
python3 section3_system_design/swarm_sim.py
```

## Key Verified Simulation Metrics

| Metric | Single-UAV Baseline | Proposed 4-UAV Swarm |
| :--- | :---: | :---: |
| Time to First Detection | 148.0 s | **13.0 s (-91.2%)** |
| Average Perimeter Coverage (Tracking Window) | 11.4% (31.5% post-detect) | **96.0%** (99.7% 4-UAV / 99.9% 3-UAV relay) |
| Min Inter-UAV Distance (Threshold ≥ 25.0 m) | N/A | **34.4 m (0 collisions)** |
| Min Fire-Edge Clearance (Threshold ≥ 15.0 m) | N/A | **20.6 m (0 breaches)** |
