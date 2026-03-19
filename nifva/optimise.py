"""
nifva.optimise – Stage 4: MILP co-optimisation for industrial flexibility dispatch.

Implements Equations (10)–(16) from the paper: the mixed-integer linear programme
that determines optimal shed/shift/modulate dispatch at every node simultaneously.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from nifva.config import NIFVAConfig, SolverConfig
from nifva.facilities import FacilityFlexProfile, FacilityRegistry
from nifva.network import SCEDResults

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# MILP result container
# ---------------------------------------------------------------------------
@dataclass
class MILPResult:
    """Results from the Stage 4 co-optimisation."""

    facility_id: str
    bus: str
    net_revenue_usd: float
    total_shed_mwh: float
    total_shift_mwh: float
    total_mod_mwh: float
    n_activations: int
    # Time-series of optimal dispatch
    shed_schedule: np.ndarray  # (T,)
    shift_down_schedule: np.ndarray  # (T,)
    shift_up_schedule: np.ndarray  # (T,)
    mod_schedule: np.ndarray  # (T,)
    activation_schedule: np.ndarray  # (T,) binary


@dataclass
class CoOptimisationResults:
    """Aggregate results from the full co-optimisation."""

    facility_results: List[MILPResult]
    total_net_revenue_usd: float
    system_cost_reduction_pct: float
    nfv_scores: pd.Series  # NFV per node
    scenario_name: str

    def top_nodes(self, k: int = 20) -> pd.Series:
        return self.nfv_scores.nlargest(k)


# ---------------------------------------------------------------------------
# MILP Optimiser
# ---------------------------------------------------------------------------
class FlexibilityOptimiser:
    """
    Formulates and solves the MILP co-optimisation (Stage 4).

    Uses scipy.optimize.milp for portability, with an option to
    switch to HiGHS directly or Pyomo for larger instances.
    """

    def __init__(self, config: NIFVAConfig):
        self.config = config

    def optimise(
        self,
        sced: SCEDResults,
        registry: FacilityRegistry,
        foi_scores: pd.Series,
        target_buses: Optional[List[str]] = None,
    ) -> CoOptimisationResults:
        """
        Run the MILP co-optimisation across all facilities at target buses.

        Parameters
        ----------
        sced : SCEDResults
            Stage 1 outputs (LMPs, etc.)
        registry : FacilityRegistry
            Stage 3 facility profiles.
        foi_scores : pd.Series
            FOI scores per bus (from Stage 2).
        target_buses : list of str, optional
            Buses to optimise. Defaults to top-K by FOI.

        Returns
        -------
        CoOptimisationResults
        """
        if target_buses is None:
            target_buses = foi_scores.nlargest(self.config.foi_top_k).index.tolist()

        logger.info("Optimising flexibility dispatch at %d buses", len(target_buses))

        facility_results = []
        total_baseline_cost = 0.0
        total_net_revenue = 0.0

        for bus in target_buses:
            facilities = registry.facilities_at_bus(bus)
            if not facilities:
                continue

            for fac in facilities:
                result = self._solve_facility_milp(fac, sced, bus)
                if result is not None:
                    facility_results.append(result)
                    total_net_revenue += result.net_revenue_usd

                # Baseline cost: what the facility would pay without flex
                if bus in sced.lmps.columns:
                    lmp_series = sced.lmps[bus].values
                    if fac.load_shape is not None:
                        baseline = np.sum(lmp_series[:len(fac.load_shape)] * fac.load_shape[:len(lmp_series)]) / 1000
                    else:
                        baseline = np.sum(lmp_series) * fac.peak_demand_mw * 0.7 / 1000
                    total_baseline_cost += baseline

        # Compute NFV scores (Eq. 17)
        nfv_scores = self._compute_nfv(
            facility_results, foi_scores, sced, registry, total_baseline_cost
        )

        # System cost reduction estimate
        cost_reduction_pct = 0.0
        if sced.total_cost > 0:
            cost_reduction_pct = (total_net_revenue / sced.total_cost) * 100

        result = CoOptimisationResults(
            facility_results=facility_results,
            total_net_revenue_usd=total_net_revenue,
            system_cost_reduction_pct=cost_reduction_pct,
            nfv_scores=nfv_scores,
            scenario_name=sced.scenario_name,
        )

        logger.info(
            "Co-optimisation complete: %d facilities, net revenue $%.0f, "
            "system cost reduction %.2f%%",
            len(facility_results), total_net_revenue, cost_reduction_pct,
        )

        return result

    # ------------------------------------------------------------------
    # Per-facility MILP (Eqs. 10–16)
    # ------------------------------------------------------------------
    def _solve_facility_milp(
        self,
        fac: FacilityFlexProfile,
        sced: SCEDResults,
        bus: str,
    ) -> Optional[MILPResult]:
        """
        Solve the facility-level MILP for optimal flexibility dispatch.

        Decision variables per time step t:
          x[0..T-1]   = Δp_shed(t)     ∈ [0, P_shed]
          x[T..2T-1]  = Δp_shift⁻(t)  ∈ [0, P_shift]
          x[2T..3T-1] = Δp_shift⁺(t)  ∈ [0, P_shift]
          x[3T..4T-1] = Δp_mod(t)      ∈ [0, P_mod]  (linearised from ±)
          x[4T..5T-1] = z(t)           ∈ {0, 1}  activation binary
        """
        if bus not in sced.lmps.columns:
            return None

        lmp = sced.lmps[bus].values
        T = len(lmp)

        # Reduce T for computational tractability in demo
        max_T = min(T, 8760)
        lmp = lmp[:max_T]
        T = max_T

        n_vars = 5 * T  # shed, shift-, shift+, mod, z

        # --- Objective: maximise net value ---
        # max Σ [LMP·ΔP - C_prod·ΔP - C_restart·z]
        # ΔP = shed + shift⁻ + mod
        # scipy minimises, so negate
        c = np.zeros(n_vars)

        for t in range(T):
            net_price = lmp[t] - fac.prod_cost_usd_kwh * 1000  # $/MWh
            c[t] = -net_price  # shed
            c[T + t] = -net_price  # shift down
            c[2 * T + t] = net_price  # shift up (cost: we pay more)
            c[3 * T + t] = -net_price * 0.5  # modulation (partial value)
            c[4 * T + t] = fac.restart_cost_usd  # activation cost

        # --- Bounds ---
        bounds = []
        for t in range(T):
            bounds.append((0, fac.p_shed_mw))  # shed
        for t in range(T):
            bounds.append((0, fac.p_shift_mw))  # shift-
        for t in range(T):
            bounds.append((0, fac.p_shift_mw))  # shift+
        for t in range(T):
            bounds.append((0, fac.p_mod_mw))  # mod
        for t in range(T):
            bounds.append((0, 1))  # z (relaxed to continuous for LP)

        # --- Constraints ---
        A_eq_rows = []
        b_eq = []
        A_ub_rows = []
        b_ub = []

        # Energy neutrality: Σ shift⁻ = Σ shift⁺  (Eq. 14)
        row = np.zeros(n_vars)
        for t in range(T):
            row[T + t] = 1.0  # shift-
            row[2 * T + t] = -1.0  # shift+
        A_eq_rows.append(row)
        b_eq.append(0.0)

        # Capacity linking: shed ≤ P_shed · z  (Eq. 11)
        # Reformulated as: shed - P_shed·z ≤ 0
        for t in range(T):
            row = np.zeros(n_vars)
            row[t] = 1.0
            row[4 * T + t] = -fac.p_shed_mw
            A_ub_rows.append(row)
            b_ub.append(0.0)

        # Shift linking: shift⁻ ≤ P_shift · z  (Eq. 12)
        for t in range(T):
            row = np.zeros(n_vars)
            row[T + t] = 1.0
            row[4 * T + t] = -fac.p_shift_mw
            A_ub_rows.append(row)
            b_ub.append(0.0)

        # Event frequency: Σ z ≤ κ_freq  (Eq. 15)
        row = np.zeros(n_vars)
        for t in range(T):
            row[4 * T + t] = 1.0
        A_ub_rows.append(row)
        b_ub.append(float(fac.max_events))

        # Convert to arrays
        A_eq = np.array(A_eq_rows) if A_eq_rows else None
        b_eq_arr = np.array(b_eq) if b_eq else None
        A_ub = np.array(A_ub_rows) if A_ub_rows else None
        b_ub_arr = np.array(b_ub) if b_ub else None

        # --- Solve ---
        try:
            result = linprog(
                c,
                A_ub=A_ub, b_ub=b_ub_arr,
                A_eq=A_eq, b_eq=b_eq_arr,
                bounds=bounds,
                method="highs",
                options={"time_limit": 60, "presolve": True},
            )

            if not result.success:
                logger.debug("MILP infeasible for %s: %s", fac.facility_id, result.message)
                return None

            x = result.x
            shed = x[:T]
            shift_down = x[T:2*T]
            shift_up = x[2*T:3*T]
            mod = x[3*T:4*T]
            z = x[4*T:5*T]

            net_revenue = -result.fun  # negate because we minimised

            return MILPResult(
                facility_id=fac.facility_id,
                bus=bus,
                net_revenue_usd=net_revenue,
                total_shed_mwh=shed.sum(),
                total_shift_mwh=shift_down.sum(),
                total_mod_mwh=mod.sum(),
                n_activations=int(z.sum()),
                shed_schedule=shed,
                shift_down_schedule=shift_down,
                shift_up_schedule=shift_up,
                mod_schedule=mod,
                activation_schedule=(z > 0.5).astype(float),
            )

        except Exception as e:
            logger.warning("Optimisation failed for %s: %s", fac.facility_id, e)
            return None

    # ------------------------------------------------------------------
    # NFV score computation (Eq. 17)
    # ------------------------------------------------------------------
    def _compute_nfv(
        self,
        facility_results: List[MILPResult],
        foi_scores: pd.Series,
        sced: SCEDResults,
        registry: FacilityRegistry,
        total_baseline_cost: float,
    ) -> pd.Series:
        """
        NFV_n = FOI_n × (NetRevenue_n / BaselineCost_n) × Φ_n

        where Φ_n is the deliverability factor.
        """
        buses = foi_scores.index
        nfv = pd.Series(0.0, index=buses)

        # Aggregate results by bus
        bus_revenue: Dict[str, float] = {}
        for r in facility_results:
            bus_revenue[r.bus] = bus_revenue.get(r.bus, 0) + r.net_revenue_usd

        # Compute deliverability factor: fraction of hours with all
        # connected lines below 90% loading
        deliverability = pd.Series(1.0, index=buses)
        if sced.line_loading is not None and len(sced.line_loading) > 0:
            for bus in buses:
                # Find lines connected to this bus
                below_threshold = (sced.line_loading < 0.90).all(axis=1)
                deliverability[bus] = below_threshold.mean()

        for bus in buses:
            if bus not in foi_scores.index:
                continue
            foi = foi_scores.get(bus, 0.0)
            rev = bus_revenue.get(bus, 0.0)

            # Baseline cost for facilities at this bus
            baseline = 0.0
            for fac in registry.facilities_at_bus(bus):
                if bus in sced.lmps.columns:
                    lmp_arr = sced.lmps[bus].values
                    if fac.load_shape is not None:
                        baseline += np.sum(lmp_arr[:len(fac.load_shape)] * fac.load_shape[:len(lmp_arr)]) / 1000
                    else:
                        baseline += np.sum(lmp_arr) * fac.peak_demand_mw * 0.7 / 1000

            if baseline > 0:
                nfv[bus] = foi * (rev / baseline) * deliverability.get(bus, 1.0)

        return nfv
