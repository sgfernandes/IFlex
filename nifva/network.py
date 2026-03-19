"""
nifva.network – Stage 1: Build & solve the PyPSA nodal production cost model.

Loads the PyPSA-USA network, applies scenario modifications, runs SCED,
and extracts LMPs, congestion data, curtailment, and reserve margins.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import pypsa
except ImportError:
    pypsa = None  # graceful degradation for testing

from nifva.config import NIFVAConfig, Scenario, SolverConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data containers for Stage 1 outputs
# ---------------------------------------------------------------------------
@dataclass
class SCEDResults:
    """Stage 1 outputs for one scenario."""

    scenario_name: str
    lmps: pd.DataFrame  # (T × N) — LMP at each node per time-step
    congestion: pd.DataFrame  # (T × N) — congestion component of LMP
    flows: pd.DataFrame  # (T × L) — power flow on each line
    line_loading: pd.DataFrame  # (T × L) — |flow| / thermal_limit
    curtailment: pd.DataFrame  # (T × N) — curtailed RE at each node
    reserve_margin: pd.Series  # (N,) — local reserve margin per node
    total_cost: float  # objective value ($)

    # Derived metrics (computed lazily)
    _lmp_volatility: Optional[pd.Series] = None
    _congestion_freq: Optional[pd.Series] = None
    _curtailment_rate: Optional[pd.Series] = None

    @property
    def buses(self) -> pd.Index:
        return self.lmps.columns

    @property
    def n_buses(self) -> int:
        return len(self.buses)

    @property
    def n_timesteps(self) -> int:
        return len(self.lmps)

    # ---- Derived metrics for FOI (Stage 2) ----

    @property
    def lmp_volatility(self) -> pd.Series:
        """σ_LMP_n / mean(LMP), normalised LMP volatility per node."""
        if self._lmp_volatility is None:
            mean_lmp = self.lmps.values.mean()
            if mean_lmp == 0:
                mean_lmp = 1.0
            self._lmp_volatility = self.lmps.std() / mean_lmp
        return self._lmp_volatility

    @property
    def congestion_frequency(self) -> pd.Series:
        """Fraction of hours with at least one binding line at each node."""
        if self._congestion_freq is None:
            # A line is binding if loading ≥ 0.99
            binding = self.line_loading >= 0.99
            # Map lines to nodes (both endpoints)
            n_hours = len(self.line_loading)
            cfreq = pd.Series(0.0, index=self.buses)
            # Use congestion component as a proxy: non-zero ⟹ binding
            cfreq = (self.congestion.abs() > 0.01).mean()
            self._congestion_freq = cfreq
        return self._congestion_freq

    @property
    def curtailment_rate(self) -> pd.Series:
        """Curtailed RE / available RE capacity at each node."""
        if self._curtailment_rate is None:
            total_curt = self.curtailment.sum()
            # Avoid division by zero; nodes with no RE get rate=0
            total_curt = total_curt.clip(lower=0)
            max_curt = total_curt.max()
            if max_curt > 0:
                self._curtailment_rate = total_curt / max_curt
            else:
                self._curtailment_rate = pd.Series(0.0, index=self.buses)
        return self._curtailment_rate


# ---------------------------------------------------------------------------
# Network builder
# ---------------------------------------------------------------------------
class NetworkBuilder:
    """Construct and modify a PyPSA network for NIFVA Stage 1."""

    def __init__(self, config: NIFVAConfig):
        self.config = config
        self._network: Optional["pypsa.Network"] = None

    # ---- Load / build network ----

    def load_network(self, path: Optional[Path] = None) -> "pypsa.Network":
        """Load a PyPSA network from a .nc file or build a synthetic one."""
        if pypsa is None:
            raise ImportError("PyPSA is required. Install with: pip install pypsa")

        if path and Path(path).exists():
            logger.info("Loading network from %s", path)
            self._network = pypsa.Network(str(path))
        else:
            logger.info("Building synthetic PJM network for demonstration")
            self._network = self._build_synthetic_pjm()

        return self._network

    def apply_scenario(self, scenario: Scenario) -> "pypsa.Network":
        """Apply scenario modifications to the loaded network."""
        n = self._network
        if n is None:
            raise RuntimeError("Call load_network() first")

        logger.info("Applying scenario: %s", scenario.name)

        # Solar additions
        if scenario.solar_addition_gw > 0:
            solar_gens = n.generators[n.generators.carrier == "solar"]
            if len(solar_gens) > 0:
                # Distribute proportionally across existing solar generators
                scale = 1 + (scenario.solar_addition_gw * 1e3) / solar_gens.p_nom.sum()
                n.generators.loc[solar_gens.index, "p_nom"] *= scale
                logger.info("  Solar capacity scaled by %.2fx", scale)

        # Wind additions
        if scenario.wind_addition_gw > 0:
            wind_gens = n.generators[
                n.generators.carrier.isin(["onwind", "offwind", "wind"])
            ]
            if len(wind_gens) > 0:
                scale = 1 + (scenario.wind_addition_gw * 1e3) / wind_gens.p_nom.sum()
                n.generators.loc[wind_gens.index, "p_nom"] *= scale
                logger.info("  Wind capacity scaled by %.2fx", scale)

        # Load growth
        if scenario.load_growth_pct > 0:
            factor = 1 + scenario.load_growth_pct / 100.0
            n.loads_t.p_set *= factor
            logger.info("  Load scaled by %.2fx", factor)

        # Carbon price → increase marginal cost of fossil generators
        if scenario.carbon_price_usd_per_tonne > 0:
            fossil_carriers = ["coal", "gas", "CCGT", "OCGT", "oil", "lignite"]
            fossil = n.generators[n.generators.carrier.isin(fossil_carriers)]
            # Approximate: coal ~1 tCO2/MWh, gas ~0.4 tCO2/MWh
            co2_rates = {"coal": 1.0, "lignite": 1.1, "gas": 0.4, "CCGT": 0.4, "OCGT": 0.5, "oil": 0.7}
            for carrier, rate in co2_rates.items():
                mask = n.generators.carrier == carrier
                n.generators.loc[mask, "marginal_cost"] += (
                    scenario.carbon_price_usd_per_tonne * rate
                )
            logger.info("  Carbon price $%.0f/tCO2 applied", scenario.carbon_price_usd_per_tonne)

        return n

    # ---- Solve SCED ----

    def solve(self, solver_config: Optional[SolverConfig] = None) -> SCEDResults:
        """Run the Security-Constrained Economic Dispatch and extract results."""
        n = self._network
        if n is None:
            raise RuntimeError("Call load_network() first")

        sc = solver_config or self.config.solver

        solver_options = {}
        if sc.solver_name == "highs":
            solver_options = {
                "mip_rel_gap": sc.mip_gap,
                "time_limit": sc.time_limit_s,
                "threads": sc.threads,
            }

        logger.info("Solving SCED with %s (gap=%.3f, time_limit=%ds)",
                     sc.solver_name, sc.mip_gap, sc.time_limit_s)

        status, _ = n.optimize(
            solver_name=sc.solver_name,
            solver_options=solver_options,
        )

        if status != "ok":
            logger.warning("Solver returned status: %s", status)

        return self._extract_results(n, "scenario")

    def _extract_results(self, n: "pypsa.Network", scenario_name: str) -> SCEDResults:
        """Extract SCED results into an SCEDResults container."""
        buses = n.buses.index

        # LMPs from the dual of the nodal balance constraint
        if hasattr(n, "buses_t") and "marginal_price" in n.buses_t:
            lmps = n.buses_t.marginal_price
        else:
            # Fallback: zeros
            lmps = pd.DataFrame(0.0, index=n.snapshots, columns=buses)

        # Power flows
        if hasattr(n, "lines_t") and "p0" in n.lines_t:
            flows = n.lines_t.p0
        else:
            flows = pd.DataFrame(0.0, index=n.snapshots, columns=n.lines.index)

        # Line loading
        thermal_limits = n.lines.s_nom.replace(0, np.inf)
        line_loading = flows.abs().div(thermal_limits, axis=1).clip(upper=2.0)

        # Congestion component: LMP_n − system_energy_price
        system_energy_price = lmps.mean(axis=1)  # approximate λ^E
        congestion = lmps.sub(system_energy_price, axis=0)

        # RE curtailment
        re_carriers = ["solar", "onwind", "offwind", "wind"]
        re_gens = n.generators[n.generators.carrier.isin(re_carriers)]
        curtailment = pd.DataFrame(0.0, index=n.snapshots, columns=buses)
        if len(re_gens) > 0 and hasattr(n, "generators_t"):
            if "p" in n.generators_t and "p_max_pu" in n.generators_t:
                avail = n.generators_t.p_max_pu[re_gens.index] * re_gens.p_nom
                actual = n.generators_t.p[re_gens.index]
                gen_curt = (avail - actual).clip(lower=0)
                # Aggregate to buses
                for gen_name in re_gens.index:
                    bus = re_gens.loc[gen_name, "bus"]
                    if bus in curtailment.columns:
                        curtailment[bus] += gen_curt[gen_name]

        # Reserve margin per node (available capacity / peak demand)
        peak_demand = n.loads_t.p_set.max() if hasattr(n, "loads_t") else pd.Series(1.0, index=buses)
        avail_cap = pd.Series(0.0, index=buses)
        for bus in buses:
            gens_at_bus = n.generators[n.generators.bus == bus]
            avail_cap[bus] = gens_at_bus.p_nom.sum()
        # Map loads to buses
        load_at_bus = pd.Series(0.0, index=buses)
        for load_name in n.loads.index:
            bus = n.loads.loc[load_name, "bus"]
            if bus in load_at_bus.index:
                peak = n.loads_t.p_set[load_name].max() if load_name in n.loads_t.p_set.columns else 0
                load_at_bus[bus] += peak
        reserve_margin = (avail_cap / load_at_bus.replace(0, np.inf)).clip(upper=5.0)

        total_cost = n.objective if hasattr(n, "objective") else 0.0

        return SCEDResults(
            scenario_name=scenario_name,
            lmps=lmps,
            congestion=congestion,
            flows=flows,
            line_loading=line_loading,
            curtailment=curtailment,
            reserve_margin=reserve_margin,
            total_cost=total_cost,
        )

    # ---- Synthetic network for demo / testing ----

    def _build_synthetic_pjm(self) -> "pypsa.Network":
        """Build a small synthetic PJM-like network for testing."""
        n = pypsa.Network()
        n.set_snapshots(pd.date_range("2024-01-01", periods=self.config.simulation_hours, freq="h"))

        rng = np.random.default_rng(self.config.seed)
        n_buses = 30  # simplified

        # Buses
        for i in range(n_buses):
            n.add("Bus", f"bus_{i}", x=-80 + rng.uniform(-5, 5), y=38 + rng.uniform(-3, 3))

        # Lines (random tree + some extra links for meshing)
        for i in range(1, n_buses):
            parent = rng.integers(0, i)
            n.add("Line", f"line_{i}", bus0=f"bus_{parent}", bus1=f"bus_{i}",
                   s_nom=rng.uniform(200, 1000), x=0.01, r=0.001)
        # Add extra lines for meshing
        for _ in range(n_buses // 3):
            a, b = rng.integers(0, n_buses, size=2)
            if a != b:
                n.add("Line", f"line_extra_{a}_{b}", bus0=f"bus_{a}", bus1=f"bus_{b}",
                       s_nom=rng.uniform(300, 800), x=0.01, r=0.001)

        # Generators
        carriers = ["coal", "gas", "nuclear", "solar", "onwind"]
        for i in range(n_buses):
            bus = f"bus_{i}"
            carrier = carriers[i % len(carriers)]
            mc = {"coal": 30, "gas": 45, "nuclear": 10, "solar": 0, "onwind": 0}[carrier]
            pnom = rng.uniform(100, 500)
            n.add("Generator", f"gen_{i}", bus=bus, carrier=carrier,
                   p_nom=pnom, marginal_cost=mc)
            # Add time-varying availability for renewables
            if carrier in ("solar", "onwind"):
                cf = np.clip(rng.normal(0.3, 0.15, size=len(n.snapshots)), 0, 1)
                n.generators_t.p_max_pu[f"gen_{i}"] = cf

        # Loads
        base_load = np.sin(np.linspace(0, 2 * np.pi * 365, len(n.snapshots))) * 50 + 200
        for i in range(n_buses):
            bus = f"bus_{i}"
            load_scale = rng.uniform(0.5, 2.0)
            noise = rng.normal(0, 10, size=len(n.snapshots))
            load_profile = np.clip(base_load * load_scale + noise, 50, None)
            n.add("Load", f"load_{i}", bus=bus)
            n.loads_t.p_set[f"load_{i}"] = load_profile

        return n
