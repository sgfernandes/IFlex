"""
nifva.cli – Command-line interface for NIFVA.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import click

from nifva.config import NIFVAConfig


def setup_logging(verbose: bool = True):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@click.group()
@click.version_option(version="0.1.0")
def main():
    """NIFVA: Nodal Industrial Flexibility Valuation Algorithm."""
    pass


@main.command()
@click.option("--config", "-c", type=click.Path(exists=True), help="YAML config file")
@click.option("--network", "-n", type=click.Path(), help="PyPSA network .nc file")
@click.option("--output", "-o", type=click.Path(), default="outputs", help="Output directory")
@click.option("--rl/--no-rl", default=False, help="Enable RL extension")
@click.option("--verbose/--quiet", default=True)
def run(config, network, output, rl, verbose):
    """Run the full NIFVA pipeline."""
    setup_logging(verbose)

    if config:
        cfg = NIFVAConfig.from_yaml(config)
    else:
        cfg = NIFVAConfig()

    cfg.output_dir = Path(output)
    cfg.rl_enabled = rl

    from nifva.pipeline import NIFVAPipeline

    pipeline = NIFVAPipeline(cfg)
    nfv_map = pipeline.run(
        network_path=Path(network) if network else None,
        skip_rl=not rl,
    )

    pipeline.save_results()
    pipeline.generate_figures()

    # Print top nodes
    ranking = nfv_map.rank(top_k=10)
    click.echo("\nTop 10 Nodes by NFV Score:")
    click.echo(ranking.to_string(index=False))


@main.command()
@click.option("--config", "-c", type=click.Path(exists=True), help="YAML config file")
@click.option("--output", "-o", type=click.Path(), default="outputs")
def demo(config, output):
    """Run a quick demo with synthetic data."""
    setup_logging(True)

    cfg = NIFVAConfig()
    cfg.output_dir = Path(output)
    cfg.simulation_hours = 168  # 1 week for speed
    cfg.scenarios = cfg.scenarios[:2]  # Just base + high RE
    cfg.foi_top_k = 10

    from nifva.pipeline import NIFVAPipeline

    pipeline = NIFVAPipeline(cfg)
    nfv_map = pipeline.run()
    pipeline.save_results()

    click.echo("\nDemo complete! Results in: " + str(cfg.output_dir))


@main.command()
@click.option("--output", "-o", type=click.Path(), default="nifva_config.yaml")
def init(output):
    """Generate a default configuration file."""
    cfg = NIFVAConfig()
    cfg.to_yaml(output)
    click.echo(f"Default config written to {output}")


@main.command()
@click.option("--dataset", "-d", type=click.Path(exists=True), required=True,
              help="Path to expert trajectory dataset (.npz)")
@click.option("--agent", type=click.Choice(["dt", "cql"]), default="cql")
@click.option("--epochs", type=int, default=100)
@click.option("--output", "-o", type=click.Path(), default="outputs/rl")
@click.option("--device", type=str, default="cpu")
def train_rl(dataset, agent, epochs, output, device):
    """Train an RL agent from offline expert data."""
    setup_logging(True)
    logger = logging.getLogger(__name__)

    from nifva.rl.offline_data import ExpertDataGenerator
    from nifva.rl.train import train_cql, train_decision_transformer

    trajectories = ExpertDataGenerator.load_dataset(Path(dataset))
    if not trajectories:
        click.echo("No trajectories found in dataset")
        return

    obs_dim = trajectories[0].observations.shape[1]
    action_dim = trajectories[0].actions.shape[1]

    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)

    if agent == "dt":
        metrics = train_decision_transformer(
            trajectories, obs_dim, action_dim,
            n_epochs=epochs, device=device,
            save_path=out / "dt_model.pt",
        )
    else:
        metrics = train_cql(
            trajectories, obs_dim, action_dim,
            n_epochs=epochs, device=device,
            save_path=out / "cql_agent.pt",
        )

    click.echo(f"\nTraining complete. Model saved to {out}")


if __name__ == "__main__":
    main()
