"""
nifva.rl.train – Training loops for Decision Transformer and CQL agents.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from nifva.config import NIFVAConfig
from nifva.rl.offline_data import Trajectory

logger = logging.getLogger(__name__)

try:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def train_decision_transformer(
    trajectories: List[Trajectory],
    obs_dim: int,
    action_dim: int,
    config: Optional[NIFVAConfig] = None,
    n_epochs: int = 100,
    batch_size: int = 64,
    context_length: int = 20,
    lr: float = 1e-4,
    device: str = "cpu",
    save_path: Optional[Path] = None,
) -> Dict[str, list]:
    """
    Train a Decision Transformer on offline expert trajectories.

    Returns
    -------
    dict
        Training metrics: {"loss": [...], "epoch_time": [...]}.
    """
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch required for training")

    from nifva.rl.agent import DecisionTransformer

    device = torch.device(device)
    model = DecisionTransformer(
        obs_dim=obs_dim,
        action_dim=action_dim,
        context_length=context_length,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    # Build training sequences from trajectories
    all_rtg, all_states, all_actions, all_timesteps, all_targets = [], [], [], [], []

    for traj in trajectories:
        T = traj.length
        for start in range(0, max(1, T - context_length), context_length // 2):
            end = min(start + context_length, T)
            if end - start < 2:
                continue

            all_rtg.append(traj.returns_to_go[start:end])
            all_states.append(traj.observations[start:end])
            all_actions.append(traj.actions[start:end])
            all_timesteps.append(traj.timesteps[start:end])
            all_targets.append(traj.actions[start:end])  # predict expert actions

    if not all_rtg:
        logger.warning("No training sequences generated")
        return {"loss": [], "epoch_time": []}

    # Pad sequences to context_length
    def pad_to_length(arr_list, target_len, feat_dim=None):
        padded = []
        for arr in arr_list:
            if len(arr) < target_len:
                if arr.ndim == 1:
                    arr = np.pad(arr, (0, target_len - len(arr)))
                else:
                    pad_width = [(0, target_len - len(arr))] + [(0, 0)] * (arr.ndim - 1)
                    arr = np.pad(arr, pad_width)
            padded.append(arr[:target_len])
        return np.array(padded)

    rtg_arr = pad_to_length(all_rtg, context_length)
    states_arr = pad_to_length(all_states, context_length)
    actions_arr = pad_to_length(all_actions, context_length)
    ts_arr = pad_to_length(all_timesteps, context_length)
    targets_arr = pad_to_length(all_targets, context_length)

    # To tensors
    rtg_t = torch.tensor(rtg_arr, dtype=torch.float32).unsqueeze(-1).to(device)
    states_t = torch.tensor(states_arr, dtype=torch.float32).to(device)
    actions_t = torch.tensor(actions_arr, dtype=torch.float32).to(device)
    ts_t = torch.tensor(ts_arr, dtype=torch.long).to(device)
    targets_t = torch.tensor(targets_arr, dtype=torch.float32).to(device)

    dataset = TensorDataset(rtg_t, states_t, actions_t, ts_t, targets_t)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    metrics = {"loss": [], "epoch_time": []}

    logger.info("Training DT: %d sequences, %d epochs", len(dataset), n_epochs)

    for epoch in range(n_epochs):
        t0 = time.time()
        epoch_loss = 0.0
        n_batches = 0

        model.train()
        for batch_rtg, batch_s, batch_a, batch_ts, batch_target in dataloader:
            pred_actions = model(batch_rtg, batch_s, batch_a, batch_ts)
            loss = torch.nn.functional.mse_loss(pred_actions, batch_target)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        elapsed = time.time() - t0

        metrics["loss"].append(avg_loss)
        metrics["epoch_time"].append(elapsed)

        if (epoch + 1) % 10 == 0:
            logger.info("Epoch %d/%d  loss=%.6f  time=%.1fs", epoch + 1, n_epochs, avg_loss, elapsed)

    # Save model
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_path)
        logger.info("Model saved to %s", save_path)

    return metrics


def train_cql(
    trajectories: List[Trajectory],
    obs_dim: int,
    action_dim: int,
    config: Optional[NIFVAConfig] = None,
    n_epochs: int = 100,
    batch_size: int = 256,
    lr: float = 3e-4,
    gamma: float = 0.99,
    cql_alpha: float = 5.0,
    device: str = "cpu",
    save_path: Optional[Path] = None,
) -> Dict[str, list]:
    """
    Train a CQL agent on offline expert trajectories.

    Returns
    -------
    dict
        Training metrics.
    """
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch required for training")

    from nifva.rl.agent import CQLAgent

    device_str = device
    agent = CQLAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        lr=lr,
        gamma=gamma,
        cql_alpha=cql_alpha,
        device=device_str,
    )

    # Build flat (s, a, r, s', done) dataset
    all_obs, all_act, all_rew, all_next_obs, all_done = [], [], [], [], []

    for traj in trajectories:
        T = traj.length
        for t in range(T - 1):
            all_obs.append(traj.observations[t])
            all_act.append(traj.actions[t])
            all_rew.append(traj.rewards[t])
            all_next_obs.append(traj.observations[t + 1])
            all_done.append(traj.terminals[t])

    if not all_obs:
        logger.warning("No transitions for CQL training")
        return {"td_loss": [], "cql_loss": [], "actor_loss": []}

    obs_t = torch.tensor(np.array(all_obs), dtype=torch.float32).to(agent.device)
    act_t = torch.tensor(np.array(all_act), dtype=torch.float32).to(agent.device)
    rew_t = torch.tensor(np.array(all_rew), dtype=torch.float32).unsqueeze(-1).to(agent.device)
    next_obs_t = torch.tensor(np.array(all_next_obs), dtype=torch.float32).to(agent.device)
    done_t = torch.tensor(np.array(all_done), dtype=torch.float32).unsqueeze(-1).to(agent.device)

    n_transitions = len(all_obs)
    metrics = {"td_loss": [], "cql_loss": [], "actor_loss": [], "q_mean": []}

    logger.info("Training CQL: %d transitions, %d epochs", n_transitions, n_epochs)

    for epoch in range(n_epochs):
        t0 = time.time()
        epoch_metrics = {k: 0.0 for k in metrics}
        n_batches = 0

        # Shuffle indices
        perm = torch.randperm(n_transitions)

        for i in range(0, n_transitions, batch_size):
            idx = perm[i:i + batch_size]
            batch_info = agent.update(
                obs_t[idx], act_t[idx], rew_t[idx], next_obs_t[idx], done_t[idx]
            )
            for k, v in batch_info.items():
                if k in epoch_metrics:
                    epoch_metrics[k] += v
            n_batches += 1

        for k in metrics:
            metrics[k].append(epoch_metrics[k] / max(n_batches, 1))

        if (epoch + 1) % 10 == 0:
            logger.info(
                "Epoch %d/%d  td=%.4f  cql=%.4f  actor=%.4f  Q=%.2f  time=%.1fs",
                epoch + 1, n_epochs,
                metrics["td_loss"][-1], metrics["cql_loss"][-1],
                metrics["actor_loss"][-1], metrics["q_mean"][-1],
                time.time() - t0,
            )

    # Save
    if save_path:
        agent.save(save_path)

    return metrics


def evaluate_agent(
    agent,
    env,
    n_episodes: int = 10,
    target_return: float = 1000.0,
) -> Dict[str, float]:
    """
    Evaluate a trained agent in the environment.

    Returns
    -------
    dict
        Evaluation metrics: mean_return, std_return, constraint_violations, etc.
    """
    returns = []
    violations = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep)
        episode_return = 0.0
        episode_violations = 0.0

        # For Decision Transformer: maintain context
        obs_history = [obs]
        action_history = [np.zeros(env.action_dim)]
        rtg_history = [target_return]
        ts_history = [0]

        done = False
        t = 0

        while not done:
            # Get action based on agent type
            if hasattr(agent, "get_action") and callable(agent.get_action):
                if hasattr(agent, "predict_action"):
                    # Decision Transformer
                    action = agent.get_action(
                        np.array(rtg_history),
                        np.array(obs_history),
                        np.array(action_history),
                        np.array(ts_history),
                    )
                else:
                    # CQL
                    action = agent.get_action(obs)
            else:
                action = np.zeros(env.action_dim)

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            episode_return += reward
            episode_violations += info.get("constraint_violations", 0)

            # Update histories
            obs_history.append(obs)
            action_history.append(action)
            rtg_history.append(max(0, rtg_history[-1] - reward))
            ts_history.append(t + 1)

            t += 1

        returns.append(episode_return)
        violations.append(episode_violations)

    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "min_return": float(np.min(returns)),
        "max_return": float(np.max(returns)),
        "mean_violations": float(np.mean(violations)),
        "n_episodes": n_episodes,
    }
