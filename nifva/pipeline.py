"""
nifva.pipeline – End-to-end NIFVA pipeline orchestrator.

Runs all four stages sequentially and optionally trains the RL extension.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from nifva.config import NIFVAConfig
from nifva.facilities import FacilityRegistry
from nifva.foi import FlexibilityOpportunityIndex
from nifva.network import NetworkBuilder, SCEDResults
from nifva.nfv import NFVMap
from nifva.optimise import CoOptimisationResults, FlexibilityOptimiser

logger = logging.getLogger(__name__)


class NIFVAPipeline:
    """
    Orchestrates the full NIFVA pipeline:
    Stage 1 → Stage 2 → Stage 3 → Stage 4 → (RL Extension)
    """

    def __init__(self, config: NIFVAConfig):
        self.config = config
        config.validate()

        self.network_builder = NetworkBuilder(config)
        self.foi_engine = FlexibilityOpportunityIndex(config.foi_weights)
        self.registry = FacilityRegistry(config)
        self.optimiser = FlexibilityOptimiser(config)
        self.nfv_map = NFVMap()

        # Results storage
        self.sced_results: Dict[str, SCEDResults] = {}
        self.foi_results: Dict[str, pd.Series] = {}
        self.optim_results: Dict[str, CoOptimisationResults] = {}

    def run(
        self,
        network_path: Optional[Path] = None,
        skip_rl: bool = True,
    ) -> NFVMap:
        """
        Execute the full pipeline.

        Parameters
        ----------
        network_path : Path, optional
            Path to a PyPSA network .nc file. If None, builds a synthetic one.
        skip_rl : bool
            If True, skip the RL extension.

        Returns
        -------
        NFVMap
            The final flexibility value map.
        """
        t_start = time.time()
        logger.info("=" * 60)
        logger.info("NIFVA Pipeline Starting")
        logger.info("=" * 60)

        # ---- Stage 1 & 2: Run SCED for each scenario ----
        for scenario in self.config.scenarios:
            logger.info("\n--- Scenario: %s ---", scenario.name)

            # Stage 1: Build & solve SCED
            self.network_builder.load_network(network_path)
            self.network_builder.apply_scenario(scenario)

            try:
                sced = self.network_builder.solve()
                sced.scenario_name = scenario.label
                self.sced_results[scenario.label] = sced

                logger.info("  SCED solved: %d buses, %d timesteps, cost=$%.0f",
                             sced.n_buses, sced.n_timesteps, sced.total_cost)

                # Stage 2: Compute FOI
                foi = self.foi_engine.compute(sced)
                self.foi_results[scenario.label] = foi

            except Exception as e:
                logger.error("  Failed on scenario %s: %s", scenario.name, e)
                continue

        if not self.sced_results:
            raise RuntimeError("All scenarios failed; cannot proceed")

        # ---- Stage 3: Facility profiling ----
        logger.info("\n--- Stage 3: Facility Profiling ---")
        # Use bus coordinates from the first solved network
        first_sced = next(iter(self.sced_results.values()))
        n = self.network_builder._network
        if n is not None and hasattr(n, "buses"):
            bus_coords = n.buses[["x", "y"]]
            self.registry.load_from_datasets(bus_coords=bus_coords)
        else:
            self.registry.load_from_datasets()

        logger.info("  %d facilities profiled", self.registry.n_facilities)

        # ---- Stage 4: Co-optimisation for each scenario ----
        logger.info("\n--- Stage 4: MILP Co-Optimisation ---")
        for scenario_key, sced in self.sced_results.items():
            foi = self.foi_results.get(scenario_key)
            if foi is None:
                continue

            try:
                result = self.optimiser.optimise(sced, self.registry, foi)
                result.scenario_name = scenario_key
                self.optim_results[scenario_key] = result
                self.nfv_map.add_scenario(scenario_key, result)

                logger.info("  %s: %d facilities dispatched, net revenue=$%.0f",
                             scenario_key, len(result.facility_results),
                             result.total_net_revenue_usd)

            except Exception as e:
                logger.error("  Co-optimisation failed for %s: %s", scenario_key, e)

        # Aggregate NFV map
        self.nfv_map.aggregate()

        # ---- Optional: RL Extension ----
        if not skip_rl and self.config.rl_enabled:
            self._run_rl_extension()

        elapsed = time.time() - t_start
        logger.info("\n" + "=" * 60)
        logger.info("NIFVA Pipeline Complete (%.1f seconds)", elapsed)
        logger.info("=" * 60)

        # Print summary
        stats = self.nfv_map.summary_stats()
        logger.info("Summary: %d nodes, NFV range [%.4f, %.4f], "
                     "mean=$%.0f avg revenue",
                     stats["n_nodes_total"], stats["nfv_min"], stats["nfv_max"],
                     stats["total_net_revenue"])

        return self.nfv_map

    def _run_rl_extension(self):
        """Train and evaluate offline RL agents."""
        logger.info("\n--- RL Extension ---")

        from nifva.rl.environment import FlexDispatchEnv
        from nifva.rl.offline_data import ExpertDataGenerator
        from nifva.rl.train import train_cql, train_decision_transformer

        # Pick the bus with highest FOI for RL training
        first_foi = next(iter(self.foi_results.values()))
        target_bus = first_foi.idxmax()
        first_sced = next(iter(self.sced_results.values()))

        # Check we have facilities at this bus
        facs = self.registry.facilities_at_bus(target_bus)
        if not facs:
            # Fall back to a bus that has facilities
            for bus in first_foi.nlargest(20).index:
                if self.registry.facilities_at_bus(bus):
                    target_bus = bus
                    break

        logger.info("  RL target bus: %s (%d facilities)", target_bus,
                     len(self.registry.facilities_at_bus(target_bus)))

        # Generate expert data
        data_gen = ExpertDataGenerator(
            self.config, self.network_builder, self.registry, target_bus
        )
        trajectories = data_gen.generate_dataset(
            n_trajectories=min(self.config.rl_n_expert_trajectories, 50),
            seed=self.config.seed,
        )

        if not trajectories:
            logger.warning("  No trajectories generated; skipping RL")
            return

        # Get dimensions from environment
        env = FlexDispatchEnv(first_sced, self.registry, target_bus, config=self.config)
        obs_dim = env.obs_dim
        action_dim = env.action_dim

        # Save dataset
        data_path = self.config.output_dir / "rl_dataset.npz"
        ExpertDataGenerator.save_dataset(trajectories, data_path)

        # Train CQL
        logger.info("  Training CQL agent...")
        cql_metrics = train_cql(
            trajectories, obs_dim, action_dim,
            n_epochs=self.config.rl_train_epochs,
            batch_size=self.config.rl_batch_size,
            save_path=self.config.output_dir / "cql_agent.pt",
        )

        logger.info("  CQL training complete")

    def save_results(self, output_dir: Optional[Path] = None):
        """Save all results to disk."""
        out = Path(output_dir or self.config.output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # NFV rankings
        ranking = self.nfv_map.rank(top_k=50)
        ranking.to_csv(out / "nfv_ranking.csv", index=False)

        # Sensitivity report
        sensitivity = self.nfv_map.sensitivity_report()
        sensitivity.to_csv(out / "nfv_sensitivity.csv")

        # Facility summary
        fac_df = self.registry.to_dataframe()
        fac_df.to_csv(out / "facilities.csv", index=False)

        # FOI scores per scenario
        for name, foi in self.foi_results.items():
            foi.to_csv(out / f"foi_{name}.csv", header=True)

        # Config
        self.config.to_yaml(out / "config.yaml")

        logger.info("Results saved to %s", out)

    def generate_figures(self, output_dir: Optional[Path] = None):
        """Generate all publication figures."""
        from nifva.viz import (
            create_flexibility_map,
            plot_foi_distribution,
            plot_nfv_ranking,
            plot_scenario_sensitivity,
        )

        out = Path(output_dir or self.config.output_dir) / "figures"
        out.mkdir(parents=True, exist_ok=True)

        # FOI distribution (first scenario)
        if self.foi_results:
            first_foi = next(iter(self.foi_results.values()))
            plot_foi_distribution(first_foi, save_path=out / "foi_distribution.png")

        # NFV ranking
        if self.nfv_map.aggregated_nfv is not None:
            plot_nfv_ranking(self.nfv_map.aggregated_nfv, save_path=out / "nfv_ranking.png")

        # Scenario sensitivity
        if len(self.optim_results) > 1:
            scenario_nfv = {k: r.nfv_scores for k, r in self.optim_results.items()}
            plot_scenario_sensitivity(scenario_nfv, save_path=out / "scenario_sensitivity.png")

        # Interactive map
        n = self.network_builder._network
        if n is not None and hasattr(n, "buses") and self.nfv_map.aggregated_nfv is not None:
            create_flexibility_map(
                n.buses[["x", "y"]],
                self.nfv_map.aggregated_nfv,
                save_path=out / "flexibility_map.html",
            )

        logger.info("Figures saved to %s", out)
