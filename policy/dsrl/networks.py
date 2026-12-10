"""Neural network building blocks for DSRL-SAC (actor and critic ensemble)."""

from __future__ import annotations

import math
from typing import Annotated

import torch
import torch.nn.functional as F
from dltype import FloatTensor, dltyped
from torch import nn
from torch.distributions import Normal

LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


def make_activation(name: str) -> nn.Module:
    """Return a PyTorch activation module for ``name``."""
    key = name.lower()
    if key == "tanh":
        return nn.Tanh()
    if key == "relu":
        return nn.ReLU()
    if key == "silu":
        return nn.SiLU()
    if key == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation {name!r}")


def build_mlp(
    in_dim: int,
    out_dim: int | None,
    hidden_dim: int,
    num_layers: int,
    activation: str = "tanh",
    use_layer_norm: bool = True,
) -> nn.Sequential:
    """Build an MLP with optional LayerNorm on hidden layers (never on the output layer).

    If ``out_dim`` is ``None``, returns the ``num_layers`` hidden trunk ending in ``hidden_dim``.
    """
    layers: list[nn.Module] = []
    cur_dim = in_dim
    for _ in range(num_layers):
        layers.append(nn.Linear(cur_dim, hidden_dim))
        if use_layer_norm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(make_activation(activation))
        cur_dim = hidden_dim
    if out_dim is not None:
        layers.append(nn.Linear(cur_dim, out_dim))
    return nn.Sequential(*layers)


class SquashedGaussianActor(nn.Module):
    """Tanh-squashed Gaussian policy outputting actions in ``[-1, 1]^D_act``."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 3,
        activation: str = "tanh",
        use_layer_norm: bool = True,
    ) -> None:
        """Initialize the actor trunk and mean / log-std projection heads."""
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.trunk = build_mlp(
            obs_dim,
            None,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            activation=activation,
            use_layer_norm=use_layer_norm,
        )
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

    @dltyped()
    def forward(
        self, obs: Annotated[torch.Tensor, FloatTensor["B D_obs"]]
    ) -> tuple[
        Annotated[torch.Tensor, FloatTensor["B D_act"]],
        Annotated[torch.Tensor, FloatTensor["B D_act"]],
    ]:
        """Compute pre-squash Gaussian mean and clamped log standard deviation."""
        h = self.trunk(obs)
        mean = self.mean_head(h)
        log_std = torch.clamp(self.log_std_head(h), LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    @dltyped()
    def sample(
        self,
        obs: Annotated[torch.Tensor, FloatTensor["B D_obs"]],
        deterministic: bool = False,
    ) -> tuple[
        Annotated[torch.Tensor, FloatTensor["B D_act"]],
        Annotated[torch.Tensor, FloatTensor["B 1"]],
    ]:
        """Sample squashed actions in ``[-1, 1]`` and compute their exact log-probabilities."""
        mean, log_std = self.forward(obs)
        if deterministic:
            action = torch.tanh(mean)
            log_prob = torch.zeros(
                (obs.shape[0], 1), device=obs.device, dtype=obs.dtype
            )
            return action, log_prob

        std = log_std.exp()
        dist = Normal(mean, std)
        raw = dist.rsample()
        action = torch.tanh(raw)
        # Numerically stable tanh Jacobian log-det: log(1 - tanh(u)^2) = 2*(log 2 - u - softplus(-2u)).
        log_det = 2.0 * (math.log(2.0) - raw - F.softplus(-2.0 * raw))
        log_prob = (dist.log_prob(raw) - log_det).sum(dim=-1, keepdim=True)
        return action, log_prob


class EnsembleCritic(nn.Module):
    """Ensemble of ``K`` independent MLP Q-networks."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 3,
        num_critics: int = 10,
        activation: str = "tanh",
        use_layer_norm: bool = True,
    ) -> None:
        """Initialize ``num_critics`` Q-networks over concatenated ``(obs, action)``."""
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_critics = num_critics
        self.critics = nn.ModuleList(
            [
                build_mlp(
                    obs_dim + action_dim,
                    1,
                    hidden_dim=hidden_dim,
                    num_layers=num_layers,
                    activation=activation,
                    use_layer_norm=use_layer_norm,
                )
                for _ in range(num_critics)
            ]
        )

    @dltyped()
    def forward(
        self,
        obs: Annotated[torch.Tensor, FloatTensor["B D_obs"]],
        action: Annotated[torch.Tensor, FloatTensor["B D_act"]],
    ) -> Annotated[torch.Tensor, FloatTensor["K B 1"]]:
        """Evaluate every critic on ``(obs, action)`` and stack along dimension 0."""
        x = torch.cat([obs, action], dim=-1)
        return torch.stack([q_net(x) for q_net in self.critics], dim=0)

    @staticmethod
    @dltyped()
    def aggregate(
        q_values: Annotated[torch.Tensor, FloatTensor["K B 1"]],
        combine: str = "mean",
    ) -> Annotated[torch.Tensor, FloatTensor["B 1"]]:
        """Aggregate ensemble Q-values across critics via ``'mean'`` or ``'min'``."""
        if combine == "mean":
            return q_values.mean(dim=0)
        if combine == "min":
            return q_values.min(dim=0).values
        raise ValueError(f"Unsupported critic combine mode {combine!r}")
