"""
nifva.config – Central configuration and scenario definitions.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml


# ---------------------------------------------------------------------------
# Default paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CACHE_DIR = PROJECT_ROOT / ".cache"


# ---------------------------------------------------------------------------
# Scenario dataclass
# ---------------------------------------------------------------------------
@dataclass
class Scenario:
    """One modelling scenario (e.g., base, high-RE, carbon price)."""

    name: str
    description: str = ""
    solar_addition_gw: float = 0.0
    wind_addition_gw: float = 0.0
    load_growth_pct: float = 0.0
    carbon_price_usd_per_tonne: float = 0.0

    @property
    def label(self) -> str:
        return self.name.replace(" ", "_").lower()


# ---------------------------------------------------------------------------
# Flexibility sub-sector defaults (Table 2 in the paper)
# ---------------------------------------------------------------------------
@dataclass
class SubSectorFlexProfile:
    """Default flexibility parameters for an industrial sub-sector."""

    name: str
    shed_pct: float  # P_shed / P_peak  (fraction)
    shift_pct: float  # P_shift / P_peak (fraction)
    response_min: float  # τ_resp (minutes)
    duration_hrs: float  # τ_dur  (hours)
    prod_cost_usd_kwh: float  # C_prod ($/kWh)
    restart_cost_usd: float = 500.0  # C_restart ($)
    max_events_per_season: int = 60  # κ_freq


DEFAULT_FLEX_PROFILES: Dict[str, SubSectorFlexProfile] = {
    "cold_storage": SubSectorFlexProfile("Cold Storage", 0.40, 0.30, 5, 4, 0.02),
    "water_wastewater": SubSectorFlexProfile("Water/Wastewater", 0.35, 0.40, 10, 6, 0.01),
    "primary_metals": SubSectorFlexProfile("Primary Metals", 0.20, 0.35, 30, 2, 0.15, 2000),
    "chemicals": SubSectorFlexProfile("Chemicals", 0.15, 0.20, 60, 1, 0.25, 3000),
    "food_beverage": SubSectorFlexProfile("Food/Beverage", 0.25, 0.45, 15, 3, 0.05),
    "cement_minerals": SubSectorFlexProfile("Cement/Minerals", 0.30, 0.30, 20, 4, 0.08, 1500),
    "data_centres": SubSectorFlexProfile("Data Centres", 0.10, 0.15, 1, 2, 0.50, 100),
}

# NAICS 3-digit → sub-sector key mapping
NAICS_TO_SUBSECTOR: Dict[str, str] = {
    "311": "food_beverage",
    "312": "food_beverage",
    "325": "chemicals",
    "327": "cement_minerals",
    "331": "primary_metals",
    "332": "primary_metals",
    "493": "cold_storage",
    "221": "water_wastewater",
    "518": "data_centres",
}


# ---------------------------------------------------------------------------
# FOI weight defaults
# ---------------------------------------------------------------------------
@dataclass
class FOIWeights:
    """Weights for the Flexibility Opportunity Index (Eq. 6 in paper)."""

    alpha: float = 0.30  # LMP volatility
    beta: float = 0.25  # congestion frequency
    gamma: float = 0.25  # RE curtailment rate
    delta: float = 0.20  # 1 − reserve margin

    def as_array(self):
        import numpy as np

        return np.array([self.alpha, self.beta, self.gamma, self.delta])

    def validate(self):
        total = self.alpha + self.beta + self.gamma + self.delta
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"FOI weights must sum to 1.0, got {total:.6f}")


# ---------------------------------------------------------------------------
# Solver settings
# ---------------------------------------------------------------------------
@dataclass
class SolverConfig:
    """HiGHS / Gurobi configuration."""

    solver_name: str = "highs"
    mip_gap: float = 0.005  # 0.5 %
    time_limit_s: int = 3600
    threads: int = 0  # 0 = auto


# ---------------------------------------------------------------------------
# Top-level run configuration
# ---------------------------------------------------------------------------
@dataclass
class NIFVAConfig:
    """Complete configuration for a NIFVA run."""

    # Paths
    data_dir: Path = DATA_DIR
    output_dir: Path = OUTPUT_DIR
    cache_dir: Path = CACHE_DIR

    # Network
    network_source: str = "pypsa-usa"  # or path to .nc file
    iso_footprint: str = "PJM"
    base_year: int = 2024
    time_resolution_hours: int = 1
    simulation_hours: int = 8760  # full year

    # Scenarios
    scenarios: List[Scenario] = field(default_factory=lambda: [
        Scenario("Base", "2024 conditions"),
        Scenario("High RE", "+15 GW solar, +8 GW wind", solar_addition_gw=15, wind_addition_gw=8),
        Scenario("High Load", "+12% load growth", load_growth_pct=12),
        Scenario("Carbon Price", "$50/tCO2", carbon_price_usd_per_tonne=50),
    ])

    # FOI
    foi_weights: FOIWeights = field(default_factory=FOIWeights)
    foi_top_k: int = 50  # number of top-FOI nodes for Stage 4

    # Facilities
    min_peak_demand_mw: float = 1.0

    # Solver
    solver: SolverConfig = field(default_factory=SolverConfig)

    # RL extension
    rl_enabled: bool = False
    rl_n_expert_trajectories: int = 10_000
    rl_train_epochs: int = 100
    rl_batch_size: int = 256

    # Misc
    seed: int = 42
    verbose: bool = True

    def validate(self):
        self.foi_weights.validate()
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)

    # ---- YAML I/O ----
    def to_yaml(self, path: Path | str):
        import dataclasses
        import json

        d = json.loads(json.dumps(dataclasses.asdict(self), default=str))
        with open(path, "w") as f:
            yaml.dump(d, f, sort_keys=False)

    @classmethod
    def from_yaml(cls, path: Path | str) -> "NIFVAConfig":
        with open(path) as f:
            d = yaml.safe_load(f)
        scenarios = [Scenario(**s) for s in d.pop("scenarios", [])]
        foi = FOIWeights(**d.pop("foi_weights", {}))
        solver = SolverConfig(**d.pop("solver", {}))
        return cls(
            scenarios=scenarios,
            foi_weights=foi,
            solver=solver,
            **{k: v for k, v in d.items() if k in cls.__dataclass_fields__},
        )
