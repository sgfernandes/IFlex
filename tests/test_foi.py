"""
Tests for nifva.foi – Flexibility Opportunity Index.
"""

import numpy as np
import pandas as pd
import pytest

from nifva.config import FOIWeights
from nifva.foi import FlexibilityOpportunityIndex
from nifva.network import SCEDResults


def _make_mock_sced(n_buses: int = 10, n_timesteps: int = 100) -> SCEDResults:
    """Create a mock SCEDResults for testing."""
    rng = np.random.default_rng(42)
    buses = [f"bus_{i}" for i in range(n_buses)]
    index = pd.date_range("2024-01-01", periods=n_timesteps, freq="h")

    lmps = pd.DataFrame(
        rng.uniform(20, 80, size=(n_timesteps, n_buses)),
        index=index, columns=buses,
    )
    congestion = pd.DataFrame(
        rng.uniform(-10, 10, size=(n_timesteps, n_buses)),
        index=index, columns=buses,
    )
    flows = pd.DataFrame(
        rng.uniform(-500, 500, size=(n_timesteps, 15)),
        index=index, columns=[f"line_{i}" for i in range(15)],
    )
    line_loading = pd.DataFrame(
        rng.uniform(0, 1.2, size=(n_timesteps, 15)),
        index=index, columns=[f"line_{i}" for i in range(15)],
    )
    curtailment = pd.DataFrame(
        rng.uniform(0, 50, size=(n_timesteps, n_buses)),
        index=index, columns=buses,
    )
    reserve_margin = pd.Series(rng.uniform(0.5, 2.0, size=n_buses), index=buses)

    return SCEDResults(
        scenario_name="test",
        lmps=lmps,
        congestion=congestion,
        flows=flows,
        line_loading=line_loading,
        curtailment=curtailment,
        reserve_margin=reserve_margin,
        total_cost=1e6,
    )


class TestFOI:
    def test_compute_returns_series(self):
        sced = _make_mock_sced()
        foi_engine = FlexibilityOpportunityIndex()
        foi = foi_engine.compute(sced)

        assert isinstance(foi, pd.Series)
        assert len(foi) == sced.n_buses
        assert foi.min() >= 0
        assert foi.max() <= 1.0 + 1e-6

    def test_compute_all_values_in_range(self):
        sced = _make_mock_sced()
        foi_engine = FlexibilityOpportunityIndex()
        foi = foi_engine.compute(sced)

        assert (foi >= -1e-6).all()
        assert (foi <= 1.0 + 1e-6).all()

    def test_custom_weights(self):
        sced = _make_mock_sced()
        w = FOIWeights(alpha=1.0, beta=0.0, gamma=0.0, delta=0.0)
        foi_engine = FlexibilityOpportunityIndex(w)
        foi = foi_engine.compute(sced)

        # With only LMP volatility weight, FOI should correlate with LMP std
        assert len(foi) == sced.n_buses

    def test_calibrate(self):
        sced = _make_mock_sced(n_buses=20)
        foi_engine = FlexibilityOpportunityIndex()

        # Mock historical revenue correlated with LMP volatility
        rng = np.random.default_rng(42)
        revenue = pd.Series(
            sced.lmp_volatility.values * 100 + rng.normal(0, 5, size=20),
            index=sced.buses,
        )

        weights = foi_engine.calibrate(sced, revenue)
        assert abs(weights.alpha + weights.beta + weights.gamma + weights.delta - 1.0) < 1e-6

    def test_seasonal_foi(self):
        sced = _make_mock_sced(n_timesteps=200)
        foi_engine = FlexibilityOpportunityIndex()
        foi_ts = foi_engine.compute_seasonal(sced, window_hours=48)

        assert foi_ts.shape == (200, sced.n_buses)


class TestSCEDResults:
    def test_derived_metrics(self):
        sced = _make_mock_sced()

        vol = sced.lmp_volatility
        assert isinstance(vol, pd.Series)
        assert len(vol) == sced.n_buses

        cfreq = sced.congestion_frequency
        assert isinstance(cfreq, pd.Series)

        crate = sced.curtailment_rate
        assert isinstance(crate, pd.Series)
