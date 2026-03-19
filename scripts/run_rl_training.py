#!/usr/bin/env python
"""
Train an RL agent for real-time flexibility dispatch.

This script:
1. Runs NIFVA Stages 1–4 to generate expert trajectories from the MILP policy
2. Trains either a Decision Transformer or CQL agent on the offline data
3. Evaluates the RL policy against the MILP baseline

Usage:
    python scripts/run_rl_training.py --agent cql --epochs 100
    python scripts/run_rl_training.py --agent dt --epochs 200 --device cuda
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nifva.config import NIFVAConfig


def main():
    parser = argparse.ArgumentParser(description="Train RL agent for NIFVA dispatch")
    parser.add_argument("--agent", choices=["dt", "cql"], default="cql",
                        help="Agent type: Decision Transformer or CQL")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-trajectories", type=int, default=50,
                        help="Number of expert trajectories to generate")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output", type=str, default="outputs/rl")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Path to pre-generated dataset (.npz)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("rl_training")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    # ---------- Load or generate dataset ----------
    from nifva.rl.offline_data import ExpertDataGenerator, Trajectory

    if args.dataset and Path(args.dataset).exists():
        logger.info("Loading pre-generated dataset from %s", args.dataset)
        trajectories = ExpertDataGenerator.load_dataset(Path(args.dataset))
    else:
        logger.info("Generating expert trajectories from MILP...")
        cfg = NIFVAConfig()
        cfg.simulation_hours = 168  # 1 week for speed
        cfg.scenarios = cfg.scenarios[:1]  # base only
        cfg.foi_top_k = 5

        from nifva.facilities import FacilityRegistry
        from nifva.foi import FlexibilityOpportunityIndex
        from nifva.network import NetworkBuilder

        builder = NetworkBuilder(cfg)
        builder.load_network()
        sced = builder.solve()

        foi_engine = FlexibilityOpportunityIndex(cfg.foi_weights)
        foi = foi_engine.compute(sced)

        registry = FacilityRegistry(cfg)
        if builder._network is not None:
            bus_coords = builder._network.buses[["x", "y"]]
            registry.load_from_datasets(bus_coords=bus_coords)
        else:
            registry.load_from_datasets()

        # Pick target bus
        target_bus = foi.idxmax()
        for bus in foi.nlargest(20).index:
            if registry.facilities_at_bus(bus):
                target_bus = bus
                break

        logger.info("Target bus: %s", target_bus)

        data_gen = ExpertDataGenerator(cfg, builder, registry, target_bus)
        trajectories = data_gen.generate_dataset(
            n_trajectories=args.n_trajectories,
            seed=42,
        )

        # Save dataset
        dataset_path = out / "expert_dataset.npz"
        ExpertDataGenerator.save_dataset(trajectories, dataset_path)

    if not trajectories:
        logger.error("No trajectories available for training")
        return

    # ---------- Train agent ----------
    obs_dim = trajectories[0].observations.shape[1]
    action_dim = trajectories[0].actions.shape[1]

    logger.info("Training %s agent: obs_dim=%d, action_dim=%d, epochs=%d",
                args.agent.upper(), obs_dim, action_dim, args.epochs)

    from nifva.rl.train import train_cql, train_decision_transformer

    if args.agent == "dt":
        metrics = train_decision_transformer(
            trajectories, obs_dim, action_dim,
            n_epochs=args.epochs,
            batch_size=args.batch_size,
            device=args.device,
            save_path=out / "dt_model.pt",
        )
    else:
        metrics = train_cql(
            trajectories, obs_dim, action_dim,
            n_epochs=args.epochs,
            batch_size=args.batch_size,
            device=args.device,
            save_path=out / "cql_agent.pt",
        )

    # Plot training curves
    try:
        from nifva.viz import plot_rl_training_curves
        plot_rl_training_curves(
            metrics,
            title=f"{args.agent.upper()} Training Curves",
            save_path=out / f"{args.agent}_training_curves.png",
        )
    except Exception as e:
        logger.warning("Could not plot training curves: %s", e)

    logger.info("Training complete. Model saved to %s", out)


if __name__ == "__main__":
    main()
