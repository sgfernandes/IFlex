"""
nifva.rl.environment – Gymnasium environment wrapping the NIFVA SCED simulator.

State:  [LMP_n, congestion_n, curtailment_n, reserve_margin_n,
         facility_load_n, time_of_day, day_of_year, ...]
Action: [Δp_shed, Δp_shift⁻, Δp_shift⁺, Δp_mod] for each facility at node n
Reward: LMP·ΔP − C_prod·ΔP − C_restart·z − λ·constraint_violations
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    gym = None
    spaces = None

from nifva.config import NIFVAConfig
from nifva.facilities import FacilityFlexProfile, FacilityRegistry
from nifva.network import SCEDResults

logger = logging.getLogger(__name__)


class FlexDispatchEnv:
    """
    Gymnasium-compatible environment for real-time industrial flexibility
    dispatch using SCED simulation data.

    The environment wraps pre-computed SCED results (Stage 1) and facility
    profiles (Stage 3), simulating the sequential dispatch decision problem.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        sced: SCEDResults,
        registry: FacilityRegistry,
        target_bus: str,
        config: Optional[NIFVAConfig] = None,
        constraint_penalty: float = 100.0,
        energy_neutral_window: int = 24,  # hours
    ):
        self.sced = sced
        self.registry = registry
        self.target_bus = target_bus
        self.config = config or NIFVAConfig()
        self.constraint_penalty = constraint_penalty
        self.energy_neutral_window = energy_neutral_window

        self.facilities = registry.facilities_at_bus(target_bus)
        self.n_facilities = len(self.facilities)

        if self.n_facilities == 0:
            raise ValueError(f"No facilities at bus {target_bus}")

        # Time tracking
        self.T = sced.n_timesteps
        self.t = 0

        # State tracking
        self.cumulative_shift_down = np.zeros(self.n_facilities)
        self.cumulative_shift_up = np.zeros(self.n_facilities)
        self.activation_counts = np.zeros(self.n_facilities, dtype=int)
        self.prev_active = np.zeros(self.n_facilities, dtype=bool)
        self.episode_revenue = 0.0

        # Dimensions
        # State: per-facility [load, shed_cap, shift_cap, mod_cap, response_t, duration,
        #         prod_cost, cum_shift_balance, prev_active, n_activations_left]
        # + global [lmp, congestion, curtailment, reserve_margin, hour_sin, hour_cos,
        #           day_sin, day_cos]
        self.n_facility_features = 10
        self.n_global_features = 8
        self.obs_dim = self.n_facilities * self.n_facility_features + self.n_global_features

        # Actions: per-facility [shed_frac, shift_down_frac, shift_up_frac, mod_frac]
        self.n_actions_per_facility = 4
        self.action_dim = self.n_facilities * self.n_actions_per_facility

        # Gym spaces
        if spaces is not None:
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(self.obs_dim,), dtype=np.float32,
            )
            self.action_space = spaces.Box(
                low=0.0, high=1.0,
                shape=(self.action_dim,), dtype=np.float32,
            )

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, dict]:
        """Reset the environment to the beginning of the simulation."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self.t = 0
        self.cumulative_shift_down = np.zeros(self.n_facilities)
        self.cumulative_shift_up = np.zeros(self.n_facilities)
        self.activation_counts = np.zeros(self.n_facilities, dtype=int)
        self.prev_active = np.zeros(self.n_facilities, dtype=bool)
        self.episode_revenue = 0.0

        obs = self._get_observation()
        info = {"t": self.t, "bus": self.target_bus}
        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Take one dispatch step.

        Parameters
        ----------
        action : np.ndarray
            Shape (n_facilities * 4,). Each facility gets 4 fractions [0, 1]:
            [shed_frac, shift_down_frac, shift_up_frac, mod_frac]

        Returns
        -------
        obs, reward, terminated, truncated, info
        """
        action = np.clip(action, 0, 1)
        reward = 0.0
        constraint_violations = 0.0
        info: Dict[str, Any] = {"t": self.t}

        lmp = self._get_lmp(self.t)

        for i, fac in enumerate(self.facilities):
            a_start = i * self.n_actions_per_facility
            shed_frac = action[a_start]
            shift_down_frac = action[a_start + 1]
            shift_up_frac = action[a_start + 2]
            mod_frac = action[a_start + 3]

            # Convert fractions to MW
            shed_mw = shed_frac * fac.p_shed_mw
            shift_down_mw = shift_down_frac * fac.p_shift_mw
            shift_up_mw = shift_up_frac * fac.p_shift_mw
            mod_mw = mod_frac * fac.p_mod_mw

            # Total load reduction
            delta_p = shed_mw + shift_down_mw + mod_mw

            # Check if this is an activation (binary)
            is_active = delta_p > 0.01  # threshold
            new_activation = is_active and not self.prev_active[i]

            # Revenue: LMP · ΔP - production cost
            rev = lmp * delta_p - fac.prod_cost_usd_kwh * 1000 * delta_p
            if new_activation:
                rev -= fac.restart_cost_usd
                self.activation_counts[i] += 1

            reward += rev

            # Track energy neutrality for shifting
            self.cumulative_shift_down[i] += shift_down_mw
            self.cumulative_shift_up[i] += shift_up_mw

            # --- Constraint checking ---
            # Frequency limit
            if self.activation_counts[i] > fac.max_events:
                constraint_violations += self.constraint_penalty

            # Energy neutrality check (at window boundaries)
            if (self.t + 1) % self.energy_neutral_window == 0:
                imbalance = abs(self.cumulative_shift_down[i] - self.cumulative_shift_up[i])
                constraint_violations += self.constraint_penalty * imbalance / max(fac.p_shift_mw, 1)
                # Reset accumulators at window boundary
                self.cumulative_shift_down[i] = 0
                self.cumulative_shift_up[i] = 0

            self.prev_active[i] = is_active

        # Apply constraint penalty
        reward -= constraint_violations

        self.episode_revenue += reward
        self.t += 1

        terminated = self.t >= self.T
        truncated = False

        obs = self._get_observation() if not terminated else np.zeros(self.obs_dim, dtype=np.float32)

        info.update({
            "episode_revenue": self.episode_revenue,
            "constraint_violations": constraint_violations,
            "n_activations": self.activation_counts.copy(),
        })

        return obs, float(reward), terminated, truncated, info

    # ------------------------------------------------------------------
    # Observation construction
    # ------------------------------------------------------------------
    def _get_observation(self) -> np.ndarray:
        """Build the state observation vector."""
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        idx = 0

        # Per-facility features
        for i, fac in enumerate(self.facilities):
            load = self._get_facility_load(fac, self.t)
            shift_balance = self.cumulative_shift_down[i] - self.cumulative_shift_up[i]
            events_left = max(0, fac.max_events - self.activation_counts[i])

            features = [
                load / max(fac.peak_demand_mw, 1),  # normalised load
                fac.p_shed_mw / max(fac.peak_demand_mw, 1),
                fac.p_shift_mw / max(fac.peak_demand_mw, 1),
                fac.p_mod_mw / max(fac.peak_demand_mw, 1),
                fac.response_min / 60.0,  # normalise to hours
                fac.duration_hrs / 8.0,
                fac.prod_cost_usd_kwh,
                shift_balance / max(fac.p_shift_mw, 1),
                float(self.prev_active[i]),
                events_left / max(fac.max_events, 1),
            ]
            obs[idx:idx + self.n_facility_features] = features
            idx += self.n_facility_features

        # Global features
        lmp = self._get_lmp(self.t)
        cong = self._get_congestion(self.t)
        curt = self._get_curtailment(self.t)
        rm = self._get_reserve_margin()

        # Time encoding (cyclical)
        hour = self.t % 24
        day = (self.t // 24) % 365
        hour_sin = np.sin(2 * np.pi * hour / 24)
        hour_cos = np.cos(2 * np.pi * hour / 24)
        day_sin = np.sin(2 * np.pi * day / 365)
        day_cos = np.cos(2 * np.pi * day / 365)

        global_features = [lmp / 100, cong / 50, curt, rm, hour_sin, hour_cos, day_sin, day_cos]
        obs[idx:idx + self.n_global_features] = global_features

        return obs

    # ------------------------------------------------------------------
    # Data accessors
    # ------------------------------------------------------------------
    def _get_lmp(self, t: int) -> float:
        if t >= self.T:
            t = self.T - 1
        if self.target_bus in self.sced.lmps.columns:
            return float(self.sced.lmps[self.target_bus].iloc[t])
        return 0.0

    def _get_congestion(self, t: int) -> float:
        if t >= self.T:
            t = self.T - 1
        if self.target_bus in self.sced.congestion.columns:
            return float(self.sced.congestion[self.target_bus].iloc[t])
        return 0.0

    def _get_curtailment(self, t: int) -> float:
        if t >= self.T:
            t = self.T - 1
        if self.target_bus in self.sced.curtailment.columns:
            return float(self.sced.curtailment[self.target_bus].iloc[t])
        return 0.0

    def _get_reserve_margin(self) -> float:
        if self.target_bus in self.sced.reserve_margin.index:
            return float(self.sced.reserve_margin[self.target_bus])
        return 1.0

    def _get_facility_load(self, fac: FacilityFlexProfile, t: int) -> float:
        if fac.load_shape is not None and t < len(fac.load_shape):
            return float(fac.load_shape[t])
        return fac.peak_demand_mw * 0.7  # assume 70% utilisation


# ---------------------------------------------------------------------------
# Gym registration helper
# ---------------------------------------------------------------------------
def make_flex_env(
    sced: SCEDResults,
    registry: FacilityRegistry,
    target_bus: str,
    **kwargs,
) -> FlexDispatchEnv:
    """Factory function to create a FlexDispatchEnv."""
    return FlexDispatchEnv(sced, registry, target_bus, **kwargs)
