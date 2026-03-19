"""
Tests for nifva.rl.environment – RL Gymnasium environment.
"""

import numpy as np
import pandas as pd
import pytest

from nifva.config import NIFVAConfig
from nifva.facilities import FacilityFlexProfile, FacilityRegistry
from nifva.network import SCEDResults
from nifva.rl.environment import FlexDispatchEnv


def _make_env(n_timesteps: int = 48) -> FlexDispatchEnv:
    """Create a small test environment."""
    buses = ["bus_0"]
    index = pd.date_range("2024-01-01", periods=n_timesteps, freq="h")
    rng = np.random.default_rng(42)

    sced = SCEDResults(
        scenario_name="test",
        lmps=pd.DataFrame(
            rng.uniform(20, 80, (n_timesteps, 1)), index=index, columns=buses
        ),
        congestion=pd.DataFrame(0, index=index, columns=buses),
        flows=pd.DataFrame(0, index=index, columns=["line_0"]),
        line_loading=pd.DataFrame(0.5, index=index, columns=["line_0"]),
        curtailment=pd.DataFrame(0, index=index, columns=buses),
        reserve_margin=pd.Series(1.0, index=buses),
        total_cost=1e5,
    )

    cfg = NIFVAConfig()
    registry = FacilityRegistry(cfg)
    fac = FacilityFlexProfile(
        facility_id="F000", name="Test Fac", bus="bus_0",
        naics_3="311", subsector="Food/Beverage",
        peak_demand_mw=25.0, p_shed_mw=6.25, p_shift_mw=11.25,
        p_mod_mw=2.5, response_min=15, duration_hrs=3,
        max_events=60, prod_cost_usd_kwh=0.05, restart_cost_usd=500,
    )
    fac.load_shape = np.ones(8760) * 20.0
    registry.facilities.append(fac)

    return FlexDispatchEnv(sced, registry, "bus_0", config=cfg)


class TestFlexDispatchEnv:
    def test_reset(self):
        env = _make_env()
        obs, info = env.reset()

        assert isinstance(obs, np.ndarray)
        assert obs.shape == (env.obs_dim,)
        assert info["t"] == 0

    def test_step(self):
        env = _make_env()
        obs, _ = env.reset()

        action = np.zeros(env.action_dim)
        obs2, reward, terminated, truncated, info = env.step(action)

        assert isinstance(obs2, np.ndarray)
        assert isinstance(reward, float)
        assert not terminated  # only 1 step out of 48

    def test_episode_completes(self):
        env = _make_env(n_timesteps=10)
        obs, _ = env.reset()

        done = False
        steps = 0
        while not done:
            action = np.random.uniform(0, 1, size=env.action_dim)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1

        assert steps == 10

    def test_obs_dim_matches(self):
        env = _make_env()
        obs, _ = env.reset()
        assert len(obs) == env.obs_dim

    def test_action_dim_matches(self):
        env = _make_env()
        # 1 facility × 4 actions
        assert env.action_dim == 4
