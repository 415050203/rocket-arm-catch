"""Actor-Critic MLP (Tanh-squashed Gaussian) and running normalizers for PPO."""

from __future__ import annotations

import math
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


class RunningMeanStd:
    """Welford online normalizer with clean checkpoint serialization."""

    def __init__(self, shape: int | tuple[int, ...] = (), epsilon: float = 1e-4) -> None:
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


class ReturnScaler:
    """Running discounted-return standard-deviation scaler (standard VecNormalize math)."""

    def __init__(self, num_envs: int, gamma: float = 0.99, clip: float = 10.0) -> None:
        self.gamma = float(gamma)
        self.clip = float(clip)
        self.ret = np.zeros(int(num_envs), dtype=np.float64)
        self.rms = RunningMeanStd(shape=())

    def scale(self, rewards: np.ndarray, dones: np.ndarray) -> np.ndarray:
        rew = np.asarray(rewards, dtype=np.float64)
        self.ret = self.ret * self.gamma + rew
        self.rms.update(self.ret)
        std = math.sqrt(float(self.rms.var) + 1e-8)
        scaled = np.clip(rew / max(std, 1e-3), -self.clip, self.clip)
        self.ret[np.asarray(dones, dtype=bool)] = 0.0
        return scaled.astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return self.rms.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.rms.load_state_dict(state)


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
    """Tanh-squashed Gaussian Actor-Critic warm-started near the safe Level-2 midpoint.

    Using exact ``tanh`` change-of-variables guarantees actions lie strictly in ``(-1, 1)``
    with mathematically consistent ``log_prob`` (eliminating clip/log_prob mismatch), while
    orthogonal gain ``0.01`` on ``actor_mean`` starts the policy cleanly at ``a ≈ 0``.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: tuple[int, ...] = (256, 256),
        init_log_std: float = -1.25,
        use_tanh_action: bool = True,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_dims = tuple(hidden_dims)
        self.use_tanh_action = bool(use_tanh_action)

        last_dim = self.hidden_dims[-1] if self.hidden_dims else self.obs_dim
        self.actor_body = _build_mlp(self.obs_dim, self.hidden_dims)
        self.actor_mean = _orthogonal_init(nn.Linear(last_dim, self.act_dim), gain=0.01)
        self.actor_logstd = nn.Parameter(torch.full((1, self.act_dim), float(init_log_std)))

        self.critic_body = _build_mlp(self.obs_dim, self.hidden_dims)
        self.critic_head = _orthogonal_init(nn.Linear(last_dim, 1), gain=1.0)

    def actor_parameters(self) -> Iterator[nn.Parameter]:
        yield from self.actor_body.parameters()
        yield from self.actor_mean.parameters()
        yield self.actor_logstd

    def critic_parameters(self) -> Iterator[nn.Parameter]:
        yield from self.critic_body.parameters()
        yield from self.critic_head.parameters()

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic_head(self.critic_body(obs)).squeeze(-1)

    def get_action_and_value(
        self, obs: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(self.actor_body(obs))
        log_std = torch.clamp(self.actor_logstd, -3.0, -0.35).expand_as(mean)
        std = torch.exp(log_std)
        dist = Normal(mean, std)
        value = self.critic_head(self.critic_body(obs)).squeeze(-1)

        if self.use_tanh_action:
            if action is None:
                u = torch.clamp(dist.rsample(), -4.5, 4.5)
                action = torch.tanh(u)
            else:
                a_safe = torch.clamp(action, -1.0 + 1e-5, 1.0 - 1e-5)
                u = torch.clamp(torch.atanh(a_safe), -4.5, 4.5)
            # Overflow-free exact Jacobian: log(1 - tanh(u)^2) = 2 * (log(2) - u - softplus(-2u))
            log_det = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
            log_prob = dist.log_prob(u).sum(dim=-1) - log_det.sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)
            return action, log_prob, entropy, value

        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action, log_prob, entropy, value

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        mean = self.actor_mean(self.actor_body(obs))
        if self.use_tanh_action:
            return torch.tanh(mean)
        return torch.clamp(mean, -1.0, 1.0)
