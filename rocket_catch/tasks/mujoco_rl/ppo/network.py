"""Actor-Critic MLP and running observation normalizer for PPO."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


class RunningMeanStd:
    """Welford online observation normalizer with clean checkpoint serialization."""

    def __init__(self, shape: int | tuple[int, ...], epsilon: float = 1e-4) -> None:
        shape_tuple = (shape,) if isinstance(shape, int) else tuple(shape)
        self.mean = np.zeros(shape_tuple, dtype=np.float64)
        self.var = np.ones(shape_tuple, dtype=np.float64)
        self.count = float(epsilon)

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == len(self.mean.shape):
            arr = arr[None, ...]
        batch_mean = np.mean(arr, axis=0)
        batch_var = np.var(arr, axis=0)
        batch_count = arr.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(
        self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int
    ) -> None:
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m_2 = m_a + m_b + (delta ** 2) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m_2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        std = np.sqrt(np.maximum(self.var, 1e-8))
        norm = (np.asarray(x, dtype=np.float64) - self.mean) / std
        return np.clip(norm, -clip, clip).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.astype(np.float64).tolist(),
            "var": self.var.astype(np.float64).tolist(),
            "count": float(self.count),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state["count"])


def _orthogonal_init(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


def _build_mlp(in_dim: int, hidden_dims: tuple[int, ...]) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(_orthogonal_init(nn.Linear(prev, h), gain=math.sqrt(2.0)))
        layers.append(nn.LayerNorm(h))
        layers.append(nn.Tanh())
        prev = h
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Diagonal-Gaussian Actor-Critic network initialized near the safe Level-2 midpoint.

    Setting the actor output head orthogonal gain to ``0.01`` guarantees that initial
    policy actions hover around ``a ≈ 0``, corresponding to the geometric midpoint
    ``(K_d ≈ 6708, B_d ≈ 3098, bias = 0)`` in :func:`decode_vic_action`.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: tuple[int, ...] = (256, 256),
        init_log_std: float = -0.70,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_dims = tuple(hidden_dims)

        last_dim = self.hidden_dims[-1] if self.hidden_dims else self.obs_dim
        self.actor_body = _build_mlp(self.obs_dim, self.hidden_dims)
        self.actor_mean = _orthogonal_init(nn.Linear(last_dim, self.act_dim), gain=0.01)
        self.actor_logstd = nn.Parameter(torch.full((1, self.act_dim), float(init_log_std)))

        self.critic_body = _build_mlp(self.obs_dim, self.hidden_dims)
        self.critic_head = _orthogonal_init(nn.Linear(last_dim, 1), gain=1.0)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic_head(self.critic_body(obs)).squeeze(-1)

    def get_action_and_value(
        self, obs: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(self.actor_body(obs))
        log_std = torch.clamp(self.actor_logstd, -2.5, 0.5).expand_as(mean)
        std = torch.exp(log_std)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic_head(self.critic_body(obs)).squeeze(-1)
        return action, log_prob, entropy, value

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        mean = self.actor_mean(self.actor_body(obs))
        return torch.clamp(mean, -1.0, 1.0)
