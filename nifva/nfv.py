"""
nifva.nfv – Compute and rank Nodal Flexibility Value scores.

Combines FOI (Stage 2), facility profiles (Stage 3), and MILP results
(Stage 4) into the final NFV map.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from nifva.config import NIFVAConfig
from nifva.facilities import FacilityRegistry
from nifva.foi import FlexibilityOpportunityIndex
from nifva.network import SCEDResults
from nifva.optimise import CoOptimisationResults

logger = logging.getLogger(__name__)


class NFVMap:
    """Aggregated Nodal Flexibility Value map across scenarios."""

    def __init__(self):
        self.scenario_results: Dict[str, CoOptimisationResults] = {}
        self.aggregated_nfv: Optional[pd.Series] = None

    def add_scenario(self, name: str, results: CoOptimisationResults):
        self.scenario_results[name] = results

    def aggregate(self, method: str = "mean") -> pd.Series:
        """Aggregate NFV scores across scenarios."""
        if not self.scenario_results:
            raise ValueError("No scenario results added")

        all_nfv = pd.DataFrame({
            name: r.nfv_scores
            for name, r in self.scenario_results.items()
        })

        if method == "mean":
            self.aggregated_nfv = all_nfv.mean(axis=1)
        elif method == "min":
            self.aggregated_nfv = all_nfv.min(axis=1)
        elif method == "max":
            self.aggregated_nfv = all_nfv.max(axis=1)
        else:
            raise ValueError(f"Unknown aggregation method: {method}")

        return self.aggregated_nfv

    def rank(self, top_k: int = 50) -> pd.DataFrame:
        """Return a ranked DataFrame of top nodes."""
        if self.aggregated_nfv is None:
            self.aggregate()

        ranked = self.aggregated_nfv.nlargest(top_k).reset_index()
        ranked.columns = ["bus", "nfv_score"]
        ranked["rank"] = range(1, len(ranked) + 1)
        ranked = ranked[["rank", "bus", "nfv_score"]]

        # Add scenario breakdown
        for name, r in self.scenario_results.items():
            ranked[f"nfv_{name}"] = ranked["bus"].map(r.nfv_scores).fillna(0)

        return ranked

    def sensitivity_report(self) -> pd.DataFrame:
        """Compare NFV score changes across scenarios."""
        if not self.scenario_results:
            return pd.DataFrame()

        all_nfv = pd.DataFrame({
            name: r.nfv_scores
            for name, r in self.scenario_results.items()
        })

        report = pd.DataFrame(index=all_nfv.index)
        report["mean_nfv"] = all_nfv.mean(axis=1)
        report["std_nfv"] = all_nfv.std(axis=1)
        report["cv"] = report["std_nfv"] / report["mean_nfv"].replace(0, np.inf)
        report["min_scenario"] = all_nfv.idxmin(axis=1)
        report["max_scenario"] = all_nfv.idxmax(axis=1)
        report["range"] = all_nfv.max(axis=1) - all_nfv.min(axis=1)

        return report.sort_values("mean_nfv", ascending=False)

    def summary_stats(self) -> dict:
        """Return summary statistics for the flexibility map."""
        if self.aggregated_nfv is None:
            self.aggregate()

        nfv = self.aggregated_nfv
        positive = nfv[nfv > 0]

        return {
            "n_nodes_total": len(nfv),
            "n_nodes_positive_nfv": len(positive),
            "nfv_mean": float(nfv.mean()),
            "nfv_median": float(nfv.median()),
            "nfv_max": float(nfv.max()),
            "nfv_min": float(nfv.min()),
            "nfv_std": float(nfv.std()),
            "top_bottom_ratio": float(nfv.max() / max(nfv[nfv > 0].min(), 1e-10))
                if len(positive) > 1 else 0.0,
            "n_scenarios": len(self.scenario_results),
            "total_net_revenue": sum(
                r.total_net_revenue_usd for r in self.scenario_results.values()
            ) / max(len(self.scenario_results), 1),
        }
