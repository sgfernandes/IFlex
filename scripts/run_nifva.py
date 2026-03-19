#!/usr/bin/env python
"""
Run the full NIFVA pipeline with synthetic data.

Usage:
    python scripts/run_nifva.py [--rl] [--output outputs]
"""

import argparse
import logging
import sys
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nifva.config import NIFVAConfig
from nifva.pipeline import NIFVAPipeline


def main():
    parser = argparse.ArgumentParser(description="Run NIFVA pipeline")
    parser.add_argument("--config", type=str, help="YAML config file")
    parser.add_argument("--output", type=str, default="outputs", help="Output directory")
    parser.add_argument("--rl", action="store_true", help="Enable RL extension")
    parser.add_argument("--demo", action="store_true", help="Quick demo (1 week, 2 scenarios)")
    parser.add_argument("--verbose", action="store_true", default=True)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.config:
        cfg = NIFVAConfig.from_yaml(args.config)
    else:
        cfg = NIFVAConfig()

    cfg.output_dir = Path(args.output)

    if args.demo:
        cfg.simulation_hours = 168  # 1 week
        cfg.scenarios = cfg.scenarios[:2]
        cfg.foi_top_k = 10

    if args.rl:
        cfg.rl_enabled = True

    pipeline = NIFVAPipeline(cfg)
    nfv_map = pipeline.run(skip_rl=not args.rl)
    pipeline.save_results()

    # Print summary
    ranking = nfv_map.rank(top_k=10)
    print("\n" + "=" * 60)
    print("Top 10 Nodes by NFV Score")
    print("=" * 60)
    print(ranking.to_string(index=False))
    print()

    stats = nfv_map.summary_stats()
    print(f"Total nodes: {stats['n_nodes_total']}")
    print(f"Positive NFV: {stats['n_nodes_positive_nfv']}")
    print(f"NFV range: [{stats['nfv_min']:.4f}, {stats['nfv_max']:.4f}]")
    print(f"Top/bottom ratio: {stats['top_bottom_ratio']:.1f}x")
    print(f"Avg net revenue: ${stats['total_net_revenue']:,.0f}")


if __name__ == "__main__":
    main()
