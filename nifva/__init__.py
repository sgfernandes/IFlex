"""
NIFVA – Nodal Industrial Flexibility Valuation Algorithm
=========================================================

A four-stage framework that couples nodal production cost models (PyPSA)
with bottom-up facility-level flexibility characterisation to produce
geographically granular flexibility value maps.  Includes a safe offline
reinforcement-learning extension for real-time dispatch.

Stages
------
1. Nodal SCED via PyPSA → LMPs, congestion, curtailment, reserve margins
2. Flexibility Opportunity Index (FOI) per node
3. Facility-level flexibility characterisation (FC vectors)
4. MILP co-optimisation → Nodal Flexibility Value (NFV) scores

RL Extension
------------
- Offline expert trajectories generated from Stage 4 MILP
- Decision Transformer / Conservative Q-Learning agents
- Safe deployment with Lagrangian constraint satisfaction
"""

__version__ = "0.1.0"
