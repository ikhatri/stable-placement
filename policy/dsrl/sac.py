"""Soft Actor-Critic agent over the latent-noise space for DSRL."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from policy.dsrl.config import DSRLConfig
from policy.dsrl.networks import EnsembleCritic, SquashedGaussianActor
from policy.dsrl.replay_buffer import ReplayBuffer, TransitionBatch


class DSRLSACAgent:
    """DSRL-SAC agent operating on normalized latent-noise actions in ``[-1, 1]^D_act``."""

    def __init__(
        self, config: DSRLConfig, device: str | torch.device | None = None
    ) -> None:
        """Initialize actor, critic ensemble, target critic, entropy temperature, and optimizers."""
        self.config = config
        self.device = torch.device(device or config.train.device)
        sac_cfg = config.sac

        self.actor = SquashedGaussianActor(
            obs_dim=config.obs_dim,
            action_dim=config.action_dim,
            hidden_dim=sac_cfg.hidden_dim,
            num_layers=sac_cfg.num_layers,
            activation=sac_cfg.activation,
            use_layer_norm=sac_cfg.use_layer_norm,
        ).to(self.device)

        self.critic = EnsembleCritic(
            obs_dim=config.obs_dim,
            action_dim=config.action_dim,
            hidden_dim=sac_cfg.hidden_dim,
            num_layers=sac_cfg.num_layers,
            num_critics=sac_cfg.num_critics,
            activation=sac_cfg.activation,
            use_layer_norm=sac_cfg.use_layer_norm,
        ).to(self.device)

        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        self.critic_target.eval()
        for param in self.critic_target.parameters():
            param.requires_grad_(False)

        self.target_entropy = (
            -float(config.action_dim) / 2.0
            if sac_cfg.target_entropy is None
            else float(sac_cfg.target_entropy)
        )
        self.log_alpha = torch.tensor(
            math.log(sac_cfg.init_alpha),
            dtype=torch.float32,
            device=self.device,
            requires_grad=sac_cfg.auto_alpha,
        )

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=sac_cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(
            self.critic.parameters(), lr=sac_cfg.critic_lr
        )
        self.alpha_opt = (
            torch.optim.Adam([self.log_alpha], lr=sac_cfg.alpha_lr)
            if sac_cfg.auto_alpha
            else None
        )

    @property
    def alpha(self) -> torch.Tensor:
        """Current entropy temperature."""
        return self.log_alpha.exp()

    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Return a latent-noise action in ``[-1, 1]^D_act`` for a single observation."""
        was_training = self.actor.training
        self.actor.eval()
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            if obs_t.ndim == 1:
                obs_t = obs_t.unsqueeze(0)
            action_t, _ = self.actor.sample(obs_t, deterministic=deterministic)
            action_np = action_t[0].detach().cpu().numpy().astype(np.float32)
        self.actor.train(was_training)
        return action_np

    def update_step(self, batch: TransitionBatch) -> dict[str, float]:
        """Perform one SAC gradient update on critic, actor, temperature, and target critic."""
        sac_cfg = self.config.sac
        combine = sac_cfg.critic_backup_combine
        alpha = self.alpha.detach()

        # 1. Critic update
        with torch.no_grad():
            next_action, next_log_prob = self.actor.sample(batch.next_obs)
            next_q_all = self.critic_target(batch.next_obs, next_action)
            next_q = EnsembleCritic.aggregate(next_q_all, combine=combine)
            target_q = batch.reward + (1.0 - batch.terminated) * sac_cfg.gamma * (
                next_q - alpha * next_log_prob
            )

        q_all = self.critic(batch.obs, batch.action)
        critic_loss = ((q_all - target_q.unsqueeze(0)) ** 2).mean(dim=(1, 2)).sum()

        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        if sac_cfg.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(self.critic.parameters(), sac_cfg.max_grad_norm)
        self.critic_opt.step()

        # 2. Actor update (freeze critic grads to save backward work)
        for param in self.critic.parameters():
            param.requires_grad_(False)
        action, log_prob = self.actor.sample(batch.obs)
        q_pi = EnsembleCritic.aggregate(self.critic(batch.obs, action), combine=combine)
        actor_loss = (alpha * log_prob - q_pi).mean()

        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        if sac_cfg.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(self.actor.parameters(), sac_cfg.max_grad_norm)
        self.actor_opt.step()
        for param in self.critic.parameters():
            param.requires_grad_(True)

        # 3. Temperature update
        alpha_loss_val = 0.0
        if self.alpha_opt is not None:
            alpha_loss = -(
                self.log_alpha * (log_prob.detach() + self.target_entropy)
            ).mean()
            self.alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_opt.step()
            alpha_loss_val = float(alpha_loss.item())

        # 4. Polyak target update
        with torch.no_grad():
            for p_tgt, p in zip(
                self.critic_target.parameters(), self.critic.parameters(), strict=True
            ):
                p_tgt.lerp_(p, sac_cfg.tau)

        with torch.no_grad():
            q_mean = float(q_all.mean().item())
            q_std = float(q_all.std(dim=0).mean().item())
            action_abs = action.abs()
            action_abs_mean = float(action_abs.mean().item())
            action_sat_frac = float((action_abs > 0.95).float().mean().item())

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha": float(self.alpha.item()),
            "alpha_loss": alpha_loss_val,
            "entropy": float(-log_prob.mean().item()),
            "q_mean": q_mean,
            "q_std": q_std,
            "action_abs_mean": action_abs_mean,
            "action_sat_frac": action_sat_frac,
        }

    def update(self, buffer: ReplayBuffer, gradient_steps: int) -> dict[str, float]:
        """Run ``gradient_steps`` SAC updates sampled from ``buffer`` and average metrics."""
        if gradient_steps <= 0:
            return {}
        self.actor.train()
        self.critic.train()
        totals: dict[str, float] = {}
        for _ in range(gradient_steps):
            batch = buffer.sample(self.config.sac.batch_size, self.device)
            metrics = self.update_step(batch)
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + value
        return {key: val / gradient_steps for key, val in totals.items()}

    def save(self, path: str | Path) -> None:
        """Save agent weights, optimizers, and configuration to ``path``."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "config": self.config.to_dict(),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "alpha_opt": (
                self.alpha_opt.state_dict() if self.alpha_opt is not None else None
            ),
        }
        torch.save(payload, out)

    @classmethod
    def load(
        cls, path: str | Path, device: str | torch.device | None = None
    ) -> DSRLSACAgent:
        """Load a saved :class:`DSRLSACAgent` checkpoint from ``path``."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        config = DSRLConfig.from_dict(payload["config"])
        agent = cls(config, device=device)
        agent.actor.load_state_dict(payload["actor"])
        agent.critic.load_state_dict(payload["critic"])
        agent.critic_target.load_state_dict(payload["critic_target"])
        with torch.no_grad():
            agent.log_alpha.copy_(payload["log_alpha"].to(agent.device))
        agent.actor_opt.load_state_dict(payload["actor_opt"])
        agent.critic_opt.load_state_dict(payload["critic_opt"])
        if agent.alpha_opt is not None and payload.get("alpha_opt") is not None:
            agent.alpha_opt.load_state_dict(payload["alpha_opt"])
        return agent
