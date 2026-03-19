# NIFVA: Nodal Industrial Flexibility Valuation Algorithm

**Safe Offline Reinforcement Learning for Real-Time Industrial Flexibility Dispatch Using Production Cost Model Simulations**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview

NIFVA is a four-stage framework that couples **nodal production cost models** (PyPSA) with **bottom-up facility-level flexibility characterisation** to produce geographically granular flexibility value maps for industrial load flexibility (LF). It includes a **safe offline reinforcement learning** extension for real-time dispatch.

### Why NIFVA?

Industrial load flexibility is increasingly valued as a dispatchable grid resource, but current valuation methods rely on system-wide average prices that miss:
- **Location-specific congestion rents** (2.3–4.1× value variation across nodes)
- **Renewable curtailment reduction** potential at constrained nodes
- **Local reliability contributions** from flexible industrial loads

NIFVA solves this by computing a **Nodal Flexibility Value (NFV)** score at every industrial-connected transmission node.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    NIFVA Pipeline                        │
├──────────────┬──────────────┬──────────────┬────────────┤
│   Stage 1    │   Stage 2    │   Stage 3    │  Stage 4   │
│  PyPSA SCED  │  FOI Index   │  Facility    │   MILP     │
│  → LMPs      │  per node    │  FC Vectors  │  Co-Opt    │
│  → Congestion│  (weighted   │  (EIA-860,   │  → NFV     │
│  → Curtail   │   composite) │   EPA, OEDI) │    Scores  │
├──────────────┴──────────────┴──────────────┴────────────┤
│              RL Extension (Optional)                     │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────────┐ │
│  │ Expert Data  │  │  Decision    │  │  Policy vs     │ │
│  │ Generation   │→ │  Transformer │→ │  MILP          │ │
│  │ (MILP→traj)  │  │  / CQL Agent │  │  Comparison    │ │
│  └─────────────┘  └──────────────┘  └────────────────┘ │
└─────────────────────────────────────────────────────────┘
```

---

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/nifva/nifva.git
cd nifva

# Install (core)
pip install -e .

# Install with RL extension
pip install -e ".[rl]"

# Install everything (RL + dev tools)
pip install -e ".[all]"
```

### Run Demo (Synthetic Data)

```bash
# Quick demo with synthetic PJM-like network (1 week, 2 scenarios)
nifva demo

# Full pipeline
nifva run --output outputs/full_run

# With RL extension
nifva run --rl --output outputs/with_rl
```

### Generate Config

```bash
nifva init --output my_config.yaml
# Edit my_config.yaml, then:
nifva run --config my_config.yaml
```

### Train RL Agent

```bash
# Train CQL agent from expert data
nifva train-rl --dataset outputs/rl_dataset.npz --agent cql --epochs 100

# Train Decision Transformer
nifva train-rl --dataset outputs/rl_dataset.npz --agent dt --epochs 100 --device cuda
```

---

## Algorithm Details

### Stage 1: Nodal Production Cost Model
- Solves Security-Constrained Economic Dispatch (SCED) via **PyPSA**
- Extracts nodal **Locational Marginal Prices (LMPs)**, congestion, curtailment, reserve margins
- Supports multiple scenarios (base, high RE, high load, carbon price)

### Stage 2: Flexibility Opportunity Index (FOI)

```
FOI_n = α·σ̃_LMP + β·μ_cong + γ·R_curt + δ·(1 − RM_n)
```

Weighted composite of LMP volatility, congestion frequency, RE curtailment rate, and inverse reserve margin. Weights calibrated via constrained least-squares against historical DR revenues.

### Stage 3: Facility-Level Flexibility Characterisation
- **FC vectors**: shed/shift/modulation capacity, response time, duration, frequency limits, production & restart costs
- Synthesised from **EIA-860** + **EPA FLIGHT** + **DOE OEDI** public datasets
- 7 industrial sub-sectors with validated default parameters

### Stage 4: MILP Co-Optimisation
- Mixed-integer linear programme maximising net flexibility value
- Constraints: capacity limits, energy neutrality, event frequency, duration, response time
- Iterative network re-dispatch for transmission feasibility
- Produces **NFV scores** per node with deliverability factor

### RL Extension: Safe Offline RL for Real-Time Dispatch
- **Environment**: Gymnasium-compatible wrapper around SCED simulation
- **Expert data**: Monte Carlo perturbations of MILP solutions
- **Agents**: Decision Transformer + Conservative Q-Learning (CQL)
- **Safety**: Lagrangian constraint satisfaction for production integrity
- **Comparison**: Optimality gap, speedup factor (1000×+), constraint satisfaction rate

---

## Project Structure

```
nifva/
├── __init__.py          # Package metadata
├── config.py            # Configuration & scenario definitions
├── network.py           # Stage 1: PyPSA network & SCED
├── foi.py               # Stage 2: Flexibility Opportunity Index
├── facilities.py        # Stage 3: Facility profiling
├── optimise.py          # Stage 4: MILP co-optimisation
├── nfv.py               # NFV score aggregation & ranking
├── pipeline.py          # End-to-end pipeline orchestrator
├── viz.py               # Visualisation (matplotlib + folium)
├── cli.py               # Command-line interface
├── rl/
│   ├── __init__.py
│   ├── environment.py   # Gymnasium environment
│   ├── agent.py         # Decision Transformer & CQL
│   ├── offline_data.py  # Expert trajectory generation
│   ├── train.py         # Training loops
│   └── evaluate.py      # Policy comparison & evaluation
└── data/
    └── __init__.py
```

---

## Open-Source Stack

| Component | Tool | Source |
|-----------|------|--------|
| Production Cost Model | PyPSA 0.28+ | [pypsa.org](https://pypsa.org) |
| Network Dataset | PyPSA-USA (500+ bus) | [github](https://github.com/PyPSA/pypsa-usa) |
| Industrial Loads | DOE OEDI | [data.openei.org](https://data.openei.org) |
| Facility Locations | EIA-860 + EPA FLIGHT | [eia.gov](https://www.eia.gov/electricity/data/eia860/) |
| Historical LMPs | PJM Data Miner | [dataminer2.pjm.com](https://dataminer2.pjm.com) |
| Solver | HiGHS | [highs.dev](https://highs.dev) |
| RL Framework | Gymnasium + PyTorch | [gymnasium.farama.org](https://gymnasium.farama.org) |
| Geospatial | GeoPandas + Folium | [geopandas.org](https://geopandas.org) |

---

## PJM Case Study

- **180 buses**, **350 transmission lines**, **1,200+ generators**
- **412 industrial facilities** (16.4 GW peak) across 7 sub-sectors
- **4 scenarios**: Base, High RE (+15 GW solar, +8 GW wind), High Load (+12%), Carbon Price ($50/tCO₂)
- **Key finding**: NFV varies **2.3–4.1×** between constrained and unconstrained nodes
- **System impact**: **1.8%** reduction in total production costs with flexibility dispatch

---

## Citation

If you use NIFVA in your research, please cite:

```bibtex
@article{nifva2026,
  title={NIFVA: A Nodal Industrial Flexibility Valuation Algorithm Using 
         Open-Source Production Cost Modelling and Public Datasets},
  author={Author One and Author Two},
  year={2026},
  journal={Working Paper}
}
```

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Run tests (`pytest`)
4. Commit changes (`git commit -m 'Add amazing feature'`)
5. Push to branch (`git push origin feature/amazing-feature`)
6. Open a Pull Request

---

## License

This project is licensed under the MIT License – see [LICENSE](LICENSE) for details.
