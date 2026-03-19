"""
nifva.rl.offline_data – Generate expert trajectories from MILP solutions.

The Stage 4 MILP is solved across many scenario perturbations (Monte Carlo)
to produce an offline dataset of (state, action, reward, next_state) tuples
suitable for training Decision Transformer or Conservative Q-Learning agents.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from nifva.config import NIFVAConfig
from nifva.facilities import FacilityRegistry
from nifva.network import NetworkBuilder, SCEDResults
from nifva.optimise import FlexibilityOptimiser, MILPResult
from nifva.rl.environment import FlexDispatchEnv

logger = logging.getLogger(__name__)


@dataclass
class Trajectory:
    """One expert trajectory (episode) from the MILP policy."""

    observations: np.ndarray  # (T, obs_dim)
    actions: np.ndarray  # (T, action_dim)
    rewards: np.ndarray  # (T,)
    terminals: np.ndarray  # (T,) bool
    returns_to_go: np.ndarray  # (T,) cumulative future return
    timesteps: np.ndarray  # (T,) int

    @property
    def length(self) -> int:
        return len(self.rewards)

    @property
    def total_return(self) -> float:
        return float(self.rewards.sum())


class ExpertDataGenerator:
    """
    Generate offline RL training data from MILP expert policy.

    Process:
    1. Perturb the base scenario (demand noise, RE availability, outages)
    2. Solve SCED → get modified LMPs
    3. Solve MILP → get optimal dispatch schedule (expert action)
    4. Replay through the environment to record (s, a, r, s') tuples
    5. Repeat N times for dataset diversity
    """

    def __init__(
        self,
        config: NIFVAConfig,
        network_builder: NetworkBuilder,
        registry: FacilityRegistry,
        target_bus: str,
    ):
        self.config = config
        self.network_builder = network_builder
        self.registry = registry
        self.target_bus = target_bus
        self.optimiser = FlexibilityOptimiser(config)

    def generate_dataset(
        self,
        n_trajectories: int = 100,
        perturbation_std: float = 0.1,
        seed: int = 42,
    ) -> List[Trajectory]:
        """
        Generate n_trajectories expert trajectories with random perturbations.

        Parameters
        ----------
        n_trajectories : int
            Number of Monte Carlo episodes.
        perturbation_std : float
            Standard deviation for demand/RE perturbation (fraction).
        seed : int
            Random seed.

        Returns
        -------
        List[Trajectory]
        """
        rng = np.random.default_rng(seed)
        trajectories = []

        for i in range(n_trajectories):
            logger.info("Generating trajectory %d/%d", i + 1, n_trajectories)

            try:
                # Perturb the network
                sced = self._perturbed_sced(rng, perturbation_std)

                # Solve MILP for expert actions
                foi_scores = pd.Series(1.0, index=sced.buses)  # uniform FOI for data gen
                milp_results = self.optimiser.optimise(
                    sced, self.registry, foi_scores, target_buses=[self.target_bus]
                )

                # Build expert action sequence from MILP results
                expert_actions = self._milp_to_actions(milp_results.facility_results, sced.n_timesteps)

                # Replay through environment
                trajectory = self._replay_trajectory(sced, expert_actions)
                trajectories.append(trajectory)

            except Exception as e:
                logger.warning("Failed to generate trajectory %d: %s", i + 1, e)
                continue

        logger.info("Generated %d / %d trajectories", len(trajectories), n_trajectories)
        return trajectories

    def _perturbed_sced(self, rng: np.random.Generator, std: float) -> SCEDResults:
        """Create a perturbed SCED by adding noise to the base scenario."""
        # Load and solve base network
        n = self.network_builder.load_network()

        # Add demand noise
        if hasattr(n, "loads_t") and hasattr(n.loads_t, "p_set"):
            noise = rng.normal(1.0, std, size=n.loads_t.p_set.shape)
            noise = np.clip(noise, 0.7, 1.3)
            n.loads_t.p_set *= noise

        # Add RE availability noise
        if hasattr(n, "generators_t") and hasattr(n.generators_t, "p_max_pu"):
            for col in n.generators_t.p_max_pu.columns:
                gen_carrier = n.generators.loc[col, "carrier"] if col in n.generators.index else ""
                if gen_carrier in ("solar", "onwind", "offwind", "wind"):
                    re_noise = rng.normal(1.0, std * 0.5, size=len(n.generators_t.p_max_pu))
                    n.generators_t.p_max_pu[col] *= np.clip(re_noise, 0.5, 1.0)

        return self.network_builder.solve()

    def _milp_to_actions(
        self,
        facility_results: List[MILPResult],
        T: int,
    ) -> np.ndarray:
        """Convert MILP solution to normalised action sequences."""
        facilities = self.registry.facilities_at_bus(self.target_bus)
        n_fac = len(facilities)
        action_dim = n_fac * 4
        actions = np.zeros((T, action_dim), dtype=np.float32)

        # Map results by facility_id
        result_map = {r.facility_id: r for r in facility_results}

        for i, fac in enumerate(facilities):
            r = result_map.get(fac.facility_id)
            if r is None:
                continue

            a_start = i * 4
            t_len = min(T, len(r.shed_schedule))

            # Normalise to [0, 1] fractions
            if fac.p_shed_mw > 0:
                actions[:t_len, a_start] = r.shed_schedule[:t_len] / fac.p_shed_mw
            if fac.p_shift_mw > 0:
                actions[:t_len, a_start + 1] = r.shift_down_schedule[:t_len] / fac.p_shift_mw
                actions[:t_len, a_start + 2] = r.shift_up_schedule[:t_len] / fac.p_shift_mw
            if fac.p_mod_mw > 0:
                actions[:t_len, a_start + 3] = r.mod_schedule[:t_len] / fac.p_mod_mw

        return np.clip(actions, 0, 1)

    def _replay_trajectory(
        self,
        sced: SCEDResults,
        expert_actions: np.ndarray,
    ) -> Trajectory:
        """Replay expert actions through the environment to collect transitions."""
        env = FlexDispatchEnv(sced, self.registry, self.target_bus, config=self.config)
        obs, _ = env.reset()

        T = min(len(expert_actions), env.T)
        observations = np.zeros((T, env.obs_dim), dtype=np.float32)
        actions = np.zeros((T, env.action_dim), dtype=np.float32)
        rewards = np.zeros(T, dtype=np.float32)
        terminals = np.zeros(T, dtype=bool)

        for t in range(T):
            observations[t] = obs
            actions[t] = expert_actions[t]

            obs, reward, terminated, truncated, info = env.step(expert_actions[t])
            rewards[t] = reward
            terminals[t] = terminated or truncated

            if terminated or truncated:
                break

        # Compute returns-to-go
        returns_to_go = np.zeros(T, dtype=np.float32)
        running_return = 0.0
        for t in reversed(range(T)):
            running_return += rewards[t]
            returns_to_go[t] = running_return

        return Trajectory(
            observations=observations,
            actions=actions,
            rewards=rewards,
            terminals=terminals,
            returns_to_go=returns_to_go,
            timesteps=np.arange(T),
        )

    # ------------------------------------------------------------------
    # Save / load dataset
    # ------------------------------------------------------------------
    @staticmethod
    def save_dataset(trajectories: List[Trajectory], path: Path):
        """Save trajectories as a compressed .npz file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        all_obs = np.concatenate([t.observations for t in trajectories])
        all_act = np.concatenate([t.actions for t in trajectories])
        all_rew = np.concatenate([t.rewards for t in trajectories])
        all_term = np.concatenate([t.terminals for t in trajectories])
        all_rtg = np.concatenate([t.returns_to_go for t in trajectories])
        all_ts = np.concatenate([t.timesteps for t in trajectories])

        # Episode boundaries
        lengths = np.array([t.length for t in trajectories])

        np.savez_compressed(
            path,
            observations=all_obs,
            actions=all_act,
            rewards=all_rew,
            terminals=all_term,
            returns_to_go=all_rtg,
            timesteps=all_ts,
            episode_lengths=lengths,
        )
        logger.info("Saved %d trajectories (%d transitions) to %s",
                     len(trajectories), len(all_obs), path)

    @staticmethod
    def load_dataset(path: Path) -> List[Trajectory]:
        """Load trajectories from a .npz file."""
        data = np.load(path)
        lengths = data["episode_lengths"]

        trajectories = []
        offset = 0
        for length in lengths:
            end = offset + length
            trajectories.append(Trajectory(
                observations=data["observations"][offset:end],
                actions=data["actions"][offset:end],
                rewards=data["rewards"][offset:end],
                terminals=data["terminals"][offset:end],
                returns_to_go=data["returns_to_go"][offset:end],
                timesteps=data["timesteps"][offset:end],
            ))
            offset = end

        logger.info("Loaded %d trajectories from %s", len(trajectories), path)
        return trajectories
