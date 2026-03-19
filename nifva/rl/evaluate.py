"""
nifva.rl.evaluate – Evaluation and comparison utilities.

Compare RL policy vs MILP optimum:
- Optimality gap under base scenario
- Generalisation gap under distribution shift
- Inference speed comparison (ms vs minutes)
- Constraint satisfaction rate
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from nifva.config import NIFVAConfig
from nifva.facilities import FacilityRegistry
from nifva.network import SCEDResults
from nifva.optimise import CoOptimisationResults, FlexibilityOptimiser
from nifva.rl.environment import FlexDispatchEnv

logger = logging.getLogger(__name__)


class PolicyComparator:
    """
    Compare RL policy against MILP optimum across multiple dimensions.
    """

    def __init__(
        self,
        config: NIFVAConfig,
        registry: FacilityRegistry,
    ):
        self.config = config
        self.registry = registry
        self.optimiser = FlexibilityOptimiser(config)

    def compare(
        self,
        rl_agent,
        sced: SCEDResults,
        target_bus: str,
        foi_scores: pd.Series,
        n_eval_episodes: int = 5,
    ) -> Dict[str, float]:
        """
        Run head-to-head comparison between RL policy and MILP.

        Returns
        -------
        dict
            Comparison metrics.
        """
        # --- MILP baseline ---
        logger.info("Running MILP baseline...")
        t0 = time.time()
        milp_results = self.optimiser.optimise(
            sced, self.registry, foi_scores, target_buses=[target_bus]
        )
        milp_time = time.time() - t0
        milp_revenue = milp_results.total_net_revenue_usd

        # --- RL policy ---
        logger.info("Evaluating RL policy...")
        env = FlexDispatchEnv(sced, self.registry, target_bus, config=self.config)

        rl_revenues = []
        rl_violations = []
        rl_times = []

        for ep in range(n_eval_episodes):
            obs, _ = env.reset(seed=ep)
            episode_return = 0.0
            episode_violations = 0.0

            t_start = time.time()
            done = False
            while not done:
                action = rl_agent.get_action(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                episode_return += reward
                episode_violations += info.get("constraint_violations", 0)
            t_end = time.time()

            rl_revenues.append(episode_return)
            rl_violations.append(episode_violations)
            rl_times.append(t_end - t_start)

        mean_rl_revenue = float(np.mean(rl_revenues))
        mean_rl_time = float(np.mean(rl_times))

        # --- Metrics ---
        optimality_gap = 0.0
        if milp_revenue > 0:
            optimality_gap = (milp_revenue - mean_rl_revenue) / milp_revenue * 100

        speedup = milp_time / max(mean_rl_time, 1e-6)

        # Per-step inference time
        n_steps = sced.n_timesteps
        per_step_ms = mean_rl_time / max(n_steps, 1) * 1000

        results = {
            "milp_revenue_usd": milp_revenue,
            "milp_time_s": milp_time,
            "rl_mean_revenue_usd": mean_rl_revenue,
            "rl_std_revenue_usd": float(np.std(rl_revenues)),
            "rl_mean_time_s": mean_rl_time,
            "rl_per_step_ms": per_step_ms,
            "optimality_gap_pct": optimality_gap,
            "speedup_factor": speedup,
            "rl_mean_violations": float(np.mean(rl_violations)),
            "rl_constraint_satisfaction_pct": float(
                np.mean([v == 0 for v in rl_violations]) * 100
            ),
        }

        logger.info(
            "Comparison: MILP=$%.0f (%.1fs), RL=$%.0f (%.3fs), "
            "gap=%.1f%%, speedup=%.0fx, constraint_sat=%.0f%%",
            milp_revenue, milp_time,
            mean_rl_revenue, mean_rl_time,
            optimality_gap, speedup,
            results["rl_constraint_satisfaction_pct"],
        )

        return results

    def distribution_shift_analysis(
        self,
        rl_agent,
        base_sced: SCEDResults,
        shifted_sceds: Dict[str, SCEDResults],
        target_bus: str,
        foi_scores: pd.Series,
    ) -> pd.DataFrame:
        """
        Evaluate how well the RL policy generalises to unseen scenarios
        vs. the MILP which must be re-solved for each.

        Returns
        -------
        pd.DataFrame
            Comparison results per scenario.
        """
        rows = []

        # Base scenario
        base_results = self.compare(rl_agent, base_sced, target_bus, foi_scores, n_eval_episodes=3)
        base_results["scenario"] = "base"
        rows.append(base_results)

        # Shifted scenarios
        for name, sced in shifted_sceds.items():
            try:
                results = self.compare(rl_agent, sced, target_bus, foi_scores, n_eval_episodes=3)
                results["scenario"] = name
                rows.append(results)
            except Exception as e:
                logger.warning("Failed on scenario %s: %s", name, e)

        return pd.DataFrame(rows).set_index("scenario")
