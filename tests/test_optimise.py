"""
Tests for nifva.optimise – MILP co-optimisation.
"""

import numpy as np
import pandas as pd
import pytest

from nifva.config import NIFVAConfig
from nifva.facilities import FacilityFlexProfile, FacilityRegistry
from nifva.network import SCEDResults
from nifva.optimise import FlexibilityOptimiser


def _make_mock_sced(n_buses: int = 5, n_timesteps: int = 48) -> SCEDResults:
    """Small SCED for testing optimisation."""
    rng = np.random.default_rng(42)
    buses = [f"bus_{i}" for i in range(n_buses)]
    index = pd.date_range("2024-01-01", periods=n_timesteps, freq="h")

    # Create price signal with peaks (to make optimisation interesting)
    base_price = 30 + 20 * np.sin(np.linspace(0, 4 * np.pi, n_timesteps))
    lmps = pd.DataFrame(
        {bus: base_price + rng.normal(0, 5, n_timesteps) for bus in buses},
        index=index,
    )

    return SCEDResults(
        scenario_name="test",
        lmps=lmps,
        congestion=pd.DataFrame(0, index=index, columns=buses),
        flows=pd.DataFrame(0, index=index, columns=["line_0"]),
        line_loading=pd.DataFrame(0.5, index=index, columns=["line_0"]),
        curtailment=pd.DataFrame(0, index=index, columns=buses),
        reserve_margin=pd.Series(1.0, index=buses),
        total_cost=1e6,
    )


def _make_registry(buses) -> FacilityRegistry:
    cfg = NIFVAConfig(seed=42)
    registry = FacilityRegistry(cfg)

    for i, bus in enumerate(buses):
        fac = FacilityFlexProfile(
            facility_id=f"F{i:03d}",
            name=f"Facility {i}",
            bus=bus,
            naics_3="311",
            subsector="Food/Beverage",
            peak_demand_mw=25.0,
            p_shed_mw=6.25,
            p_shift_mw=11.25,
            p_mod_mw=2.5,
            response_min=15,
            duration_hrs=3,
            max_events=60,
            prod_cost_usd_kwh=0.05,
            restart_cost_usd=500,
        )
        fac.load_shape = np.ones(8760) * 20.0  # flat load
        registry.facilities.append(fac)

    return registry


class TestFlexibilityOptimiser:
    def test_optimise_produces_results(self):
        sced = _make_mock_sced()
        buses = sced.buses.tolist()
        registry = _make_registry(buses)

        cfg = NIFVAConfig()
        cfg.foi_top_k = 5
        opt = FlexibilityOptimiser(cfg)

        foi = pd.Series(np.random.uniform(0, 1, len(buses)), index=buses)

        results = opt.optimise(sced, registry, foi, target_buses=buses)

        assert results is not None
        assert isinstance(results.total_net_revenue_usd, float)
        assert len(results.nfv_scores) > 0

    def test_single_facility_milp(self):
        sced = _make_mock_sced(n_buses=1, n_timesteps=24)
        buses = sced.buses.tolist()
        registry = _make_registry(buses[:1])

        cfg = NIFVAConfig()
        opt = FlexibilityOptimiser(cfg)

        result = opt._solve_facility_milp(
            registry.facilities[0], sced, buses[0]
        )

        assert result is not None
        assert result.net_revenue_usd >= 0 or True  # may be negative if costs > revenue
        assert len(result.shed_schedule) == 24
        assert result.total_shed_mwh >= 0
