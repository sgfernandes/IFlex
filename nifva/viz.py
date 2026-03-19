"""
nifva.viz – Visualisation utilities for NIFVA outputs.

Produces choropleth maps, LMP heatmaps, FOI distributions,
NFV rankings, and RL training curves.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import seaborn as sns

    MPL_AVAILABLE = True
except ImportError:
    MPL_AVAILABLE = False

try:
    import folium
    from folium.plugins import HeatMap

    FOLIUM_AVAILABLE = True
except ImportError:
    FOLIUM_AVAILABLE = False


def plot_foi_distribution(foi_scores: pd.Series, save_path: Optional[Path] = None):
    """Histogram of FOI scores across buses."""
    if not MPL_AVAILABLE:
        logger.warning("matplotlib not available")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(foi_scores.values, bins=40, color="steelblue", edgecolor="white", alpha=0.8)
    ax.axvline(foi_scores.mean(), color="red", linestyle="--", label=f"Mean: {foi_scores.mean():.3f}")
    ax.axvline(foi_scores.median(), color="orange", linestyle="--", label=f"Median: {foi_scores.median():.3f}")
    ax.set_xlabel("Flexibility Opportunity Index (FOI)")
    ax.set_ylabel("Number of Buses")
    ax.set_title("FOI Score Distribution Across PJM Buses")
    ax.legend()
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved FOI distribution plot to %s", save_path)
    plt.close(fig)


def plot_lmp_timeseries(
    lmps: pd.DataFrame,
    buses: List[str],
    title: str = "LMP Time Series at Selected Nodes",
    save_path: Optional[Path] = None,
):
    """Plot LMP time series for selected buses."""
    if not MPL_AVAILABLE:
        return

    fig, ax = plt.subplots(figsize=(14, 5))
    for bus in buses:
        if bus in lmps.columns:
            # Downsample for plotting
            lmp_daily = lmps[bus].resample("D").mean() if hasattr(lmps.index, "freq") else lmps[bus].rolling(24).mean()
            ax.plot(lmp_daily.values, label=bus, alpha=0.8)

    ax.set_xlabel("Time")
    ax.set_ylabel("LMP ($/MWh)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_nfv_ranking(
    nfv_scores: pd.Series,
    top_k: int = 20,
    save_path: Optional[Path] = None,
):
    """Horizontal bar chart of top-K NFV-ranked nodes."""
    if not MPL_AVAILABLE:
        return

    top = nfv_scores.nlargest(top_k).sort_values()

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.YlOrRd(np.linspace(0.3, 1.0, len(top)))
    ax.barh(top.index.astype(str), top.values, color=colors)
    ax.set_xlabel("Nodal Flexibility Value (NFV) Score")
    ax.set_title(f"Top {top_k} Nodes by NFV Score")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_scenario_sensitivity(
    scenario_nfv: Dict[str, pd.Series],
    top_k: int = 10,
    save_path: Optional[Path] = None,
):
    """Grouped bar chart showing NFV variation across scenarios."""
    if not MPL_AVAILABLE:
        return

    # Get top nodes from mean
    mean_nfv = pd.DataFrame(scenario_nfv).mean(axis=1)
    top_buses = mean_nfv.nlargest(top_k).index

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(top_buses))
    width = 0.8 / len(scenario_nfv)

    for i, (name, nfv) in enumerate(scenario_nfv.items()):
        vals = nfv.reindex(top_buses, fill_value=0)
        ax.bar(x + i * width, vals.values, width, label=name, alpha=0.8)

    ax.set_xticks(x + width * len(scenario_nfv) / 2)
    ax.set_xticklabels(top_buses, rotation=45, ha="right")
    ax.set_ylabel("NFV Score")
    ax.set_title("NFV Score Sensitivity Across Scenarios")
    ax.legend()
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_rl_training_curves(
    metrics: Dict[str, list],
    title: str = "RL Training Curves",
    save_path: Optional[Path] = None,
):
    """Plot training loss / reward curves for RL agents."""
    if not MPL_AVAILABLE:
        return

    n_plots = len(metrics)
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]

    for ax, (key, values) in zip(axes, metrics.items()):
        ax.plot(values, color="steelblue")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(key)
        ax.set_title(key)

    fig.suptitle(title)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_milp_vs_rl(
    comparison: Dict[str, float],
    save_path: Optional[Path] = None,
):
    """Bar chart comparing MILP and RL policy performance."""
    if not MPL_AVAILABLE:
        return

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # Revenue comparison
    axes[0].bar(["MILP", "RL"], [comparison["milp_revenue_usd"], comparison["rl_mean_revenue_usd"]],
                color=["steelblue", "coral"])
    axes[0].set_ylabel("Revenue ($)")
    axes[0].set_title(f"Revenue (Gap: {comparison['optimality_gap_pct']:.1f}%)")

    # Solve time comparison
    axes[1].bar(["MILP", "RL"], [comparison["milp_time_s"], comparison["rl_mean_time_s"]],
                color=["steelblue", "coral"])
    axes[1].set_ylabel("Time (s)")
    axes[1].set_title(f"Solve Time ({comparison['speedup_factor']:.0f}x speedup)")
    axes[1].set_yscale("log")

    # Constraint satisfaction
    axes[2].bar(["RL"], [comparison["rl_constraint_satisfaction_pct"]], color=["coral"])
    axes[2].set_ylabel("Satisfaction (%)")
    axes[2].set_title("Constraint Satisfaction")
    axes[2].set_ylim(0, 105)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def create_flexibility_map(
    bus_coords: pd.DataFrame,
    nfv_scores: pd.Series,
    save_path: Optional[Path] = None,
) -> Optional[object]:
    """Create an interactive Folium map of NFV scores."""
    if not FOLIUM_AVAILABLE:
        logger.warning("Folium not available; skipping map creation")
        return None

    # Centre on PJM footprint
    center_lat = bus_coords["y"].mean() if "y" in bus_coords.columns else 39.5
    center_lon = bus_coords["x"].mean() if "x" in bus_coords.columns else -77.5

    m = folium.Map(location=[center_lat, center_lon], zoom_start=6, tiles="cartodbpositron")

    # Normalise NFV for color mapping
    nfv_max = nfv_scores.max()
    nfv_min = nfv_scores.min()

    for bus in nfv_scores.index:
        if bus not in bus_coords.index:
            continue

        nfv = nfv_scores[bus]
        lat = bus_coords.loc[bus, "y"]
        lon = bus_coords.loc[bus, "x"]

        # Color: low=green, high=red
        if nfv_max > nfv_min:
            intensity = (nfv - nfv_min) / (nfv_max - nfv_min)
        else:
            intensity = 0.5

        color = f"#{int(255*intensity):02x}{int(255*(1-intensity)):02x}00"
        radius = 3 + 12 * intensity

        folium.CircleMarker(
            location=[lat, lon],
            radius=radius,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.7,
            popup=f"<b>{bus}</b><br>NFV: {nfv:.4f}",
        ).add_to(m)

    if save_path:
        m.save(str(save_path))
        logger.info("Saved interactive flexibility map to %s", save_path)

    return m
