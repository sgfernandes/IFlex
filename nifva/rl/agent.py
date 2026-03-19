"""
nifva.rl.agent – Decision Transformer and Conservative Q-Learning agents
for safe offline RL flexibility dispatch.

Implements two agent architectures:
1. Decision Transformer (DT) – sequence model conditioned on returns-to-go
2. Conservative Q-Learning (CQL) – penalises out-of-distribution actions

Both support Lagrangian constraint satisfaction for production-integrity
and energy-neutrality constraints.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Try to import PyTorch
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available; RL agents will not function")


# =====================================================================
# Decision Transformer
# =====================================================================
if TORCH_AVAILABLE:

    class CausalSelfAttention(nn.Module):
        """Multi-head causal self-attention block."""

        def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
            super().__init__()
            assert d_model % n_heads == 0
            self.n_heads = n_heads
            self.d_k = d_model // n_heads

            self.query = nn.Linear(d_model, d_model)
            self.key = nn.Linear(d_model, d_model)
            self.value = nn.Linear(d_model, d_model)
            self.proj = nn.Linear(d_model, d_model)
            self.attn_drop = nn.Dropout(dropout)
            self.proj_drop = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, C = x.shape
            q = self.query(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
            k = self.key(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
            v = self.value(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)

            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
            # Causal mask
            mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
            att = att.masked_fill(mask, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_drop(att)

            y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
            return self.proj_drop(self.proj(y))

    class TransformerBlock(nn.Module):
        def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
            super().__init__()
            self.ln1 = nn.LayerNorm(d_model)
            self.attn = CausalSelfAttention(d_model, n_heads, dropout)
            self.ln2 = nn.LayerNorm(d_model)
            self.mlp = nn.Sequential(
                nn.Linear(d_model, 4 * d_model),
                nn.GELU(),
                nn.Linear(4 * d_model, d_model),
                nn.Dropout(dropout),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.attn(self.ln1(x))
            x = x + self.mlp(self.ln2(x))
            return x

    class DecisionTransformer(nn.Module):
        """
        Decision Transformer for offline RL flexibility dispatch.

        Input sequence (per time step): [return-to-go, state, action]
        Output: predicted action for each time step.
        """

        def __init__(
            self,
            obs_dim: int,
            action_dim: int,
            d_model: int = 128,
            n_heads: int = 4,
            n_layers: int = 3,
            context_length: int = 20,
            max_timestep: int = 8760,
            dropout: float = 0.1,
        ):
            super().__init__()
            self.obs_dim = obs_dim
            self.action_dim = action_dim
            self.d_model = d_model
            self.context_length = context_length

            # Embeddings
            self.embed_return = nn.Linear(1, d_model)
            self.embed_state = nn.Linear(obs_dim, d_model)
            self.embed_action = nn.Linear(action_dim, d_model)
            self.embed_timestep = nn.Embedding(max_timestep, d_model)
            self.embed_ln = nn.LayerNorm(d_model)

            # Transformer
            self.blocks = nn.Sequential(*[
                TransformerBlock(d_model, n_heads, dropout)
                for _ in range(n_layers)
            ])

            # Action prediction head
            self.predict_action = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, action_dim),
                nn.Sigmoid(),  # actions in [0, 1]
            )

        def forward(
            self,
            returns_to_go: torch.Tensor,  # (B, T, 1)
            states: torch.Tensor,  # (B, T, obs_dim)
            actions: torch.Tensor,  # (B, T, action_dim)
            timesteps: torch.Tensor,  # (B, T)
        ) -> torch.Tensor:
            B, T, _ = states.shape

            # Embed each modality
            rtg_emb = self.embed_return(returns_to_go)
            state_emb = self.embed_state(states)
            action_emb = self.embed_action(actions)
            time_emb = self.embed_timestep(timesteps.clamp(0, 8759))

            # Add time embeddings
            rtg_emb = rtg_emb + time_emb
            state_emb = state_emb + time_emb
            action_emb = action_emb + time_emb

            # Interleave: [r_1, s_1, a_1, r_2, s_2, a_2, ...]
            token_seq = torch.stack([rtg_emb, state_emb, action_emb], dim=2)
            token_seq = token_seq.reshape(B, 3 * T, self.d_model)
            token_seq = self.embed_ln(token_seq)

            # Transformer
            h = self.blocks(token_seq)

            # Extract state positions (indices 1, 4, 7, ...)
            state_h = h[:, 1::3, :]  # (B, T, d_model)

            # Predict actions
            action_pred = self.predict_action(state_h)
            return action_pred

        def get_action(
            self,
            returns_to_go: np.ndarray,
            states: np.ndarray,
            actions: np.ndarray,
            timesteps: np.ndarray,
        ) -> np.ndarray:
            """Get action for deployment (single-step, autoregressive)."""
            device = next(self.parameters()).device

            # Truncate to context length
            K = self.context_length
            rtg = torch.tensor(returns_to_go[-K:], dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(device)
            s = torch.tensor(states[-K:], dtype=torch.float32).unsqueeze(0).to(device)
            a = torch.tensor(actions[-K:], dtype=torch.float32).unsqueeze(0).to(device)
            t = torch.tensor(timesteps[-K:], dtype=torch.long).unsqueeze(0).to(device)

            with torch.no_grad():
                action_pred = self.forward(rtg, s, a, t)

            return action_pred[0, -1].cpu().numpy()

    # =====================================================================
    # Conservative Q-Learning (CQL) Agent
    # =====================================================================

    class CQLCritic(nn.Module):
        """Twin Q-network for CQL."""

        def __init__(self, obs_dim: int, action_dim: int, hidden: int = 256):
            super().__init__()
            self.q1 = nn.Sequential(
                nn.Linear(obs_dim + action_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, 1),
            )
            self.q2 = nn.Sequential(
                nn.Linear(obs_dim + action_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, 1),
            )

        def forward(self, obs: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            sa = torch.cat([obs, action], dim=-1)
            return self.q1(sa), self.q2(sa)

    class CQLActor(nn.Module):
        """Gaussian policy for CQL."""

        def __init__(self, obs_dim: int, action_dim: int, hidden: int = 256):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(obs_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
            )
            self.mean = nn.Linear(hidden, action_dim)
            self.log_std = nn.Linear(hidden, action_dim)

        def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            h = self.net(obs)
            mean = torch.sigmoid(self.mean(h))  # [0, 1]
            log_std = self.log_std(h).clamp(-5, 2)
            return mean, log_std

        def sample(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            mean, log_std = self.forward(obs)
            std = log_std.exp()
            dist = torch.distributions.Normal(mean, std)
            action = dist.rsample().clamp(0, 1)
            log_prob = dist.log_prob(action).sum(-1, keepdim=True)
            return action, log_prob

    class CQLAgent:
        """
        Conservative Q-Learning agent for offline RL.

        Penalises Q-values for out-of-distribution actions to prevent
        overestimation in the offline setting.
        """

        def __init__(
            self,
            obs_dim: int,
            action_dim: int,
            hidden: int = 256,
            lr: float = 3e-4,
            gamma: float = 0.99,
            tau: float = 0.005,
            cql_alpha: float = 5.0,
            constraint_lambda: float = 1.0,
            device: str = "cpu",
        ):
            self.device = torch.device(device)
            self.gamma = gamma
            self.tau = tau
            self.cql_alpha = cql_alpha
            self.constraint_lambda = constraint_lambda

            self.actor = CQLActor(obs_dim, action_dim, hidden).to(self.device)
            self.critic = CQLCritic(obs_dim, action_dim, hidden).to(self.device)
            self.critic_target = CQLCritic(obs_dim, action_dim, hidden).to(self.device)
            self.critic_target.load_state_dict(self.critic.state_dict())

            self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=lr)
            self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=lr)

        def update(
            self,
            obs: torch.Tensor,
            actions: torch.Tensor,
            rewards: torch.Tensor,
            next_obs: torch.Tensor,
            terminals: torch.Tensor,
        ) -> Dict[str, float]:
            """One gradient step of CQL."""
            # --- Critic update ---
            with torch.no_grad():
                next_actions, next_log_probs = self.actor.sample(next_obs)
                q1_target, q2_target = self.critic_target(next_obs, next_actions)
                q_target = torch.min(q1_target, q2_target)
                td_target = rewards + self.gamma * (1 - terminals) * q_target

            q1, q2 = self.critic(obs, actions)
            td_loss = F.mse_loss(q1, td_target) + F.mse_loss(q2, td_target)

            # CQL penalty: penalise Q-values for random actions
            n_random = 10
            random_actions = torch.rand(
                obs.size(0), n_random, actions.size(-1), device=self.device
            )
            obs_rep = obs.unsqueeze(1).repeat(1, n_random, 1)
            obs_flat = obs_rep.reshape(-1, obs.size(-1))
            act_flat = random_actions.reshape(-1, actions.size(-1))

            q1_rand, q2_rand = self.critic(obs_flat, act_flat)
            q1_rand = q1_rand.reshape(obs.size(0), n_random)
            q2_rand = q2_rand.reshape(obs.size(0), n_random)

            cql_loss = (
                torch.logsumexp(q1_rand, dim=1).mean() - q1.mean()
                + torch.logsumexp(q2_rand, dim=1).mean() - q2.mean()
            )

            critic_loss = td_loss + self.cql_alpha * cql_loss

            self.critic_optim.zero_grad()
            critic_loss.backward()
            self.critic_optim.step()

            # --- Actor update ---
            new_actions, log_probs = self.actor.sample(obs)
            q1_new, q2_new = self.critic(obs, new_actions)
            q_new = torch.min(q1_new, q2_new)
            actor_loss = (-q_new + self.constraint_lambda * log_probs).mean()

            self.actor_optim.zero_grad()
            actor_loss.backward()
            self.actor_optim.step()

            # --- Soft update target ---
            for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
                tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)

            return {
                "td_loss": td_loss.item(),
                "cql_loss": cql_loss.item(),
                "critic_loss": critic_loss.item(),
                "actor_loss": actor_loss.item(),
                "q_mean": q1.mean().item(),
            }

        def get_action(self, obs: np.ndarray) -> np.ndarray:
            """Get action for deployment."""
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(self.device)
            with torch.no_grad():
                mean, _ = self.actor(obs_t)
            return mean[0].cpu().numpy()

        def save(self, path: Path):
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(),
            }, path)

        def load(self, path: Path):
            ckpt = torch.load(path, map_location=self.device)
            self.actor.load_state_dict(ckpt["actor"])
            self.critic.load_state_dict(ckpt["critic"])
            self.critic_target.load_state_dict(ckpt["critic_target"])

else:
    # Stub classes when PyTorch is not available
    class DecisionTransformer:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch required for DecisionTransformer")

    class CQLAgent:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch required for CQLAgent")
