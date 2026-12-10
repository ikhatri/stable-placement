"""Configuration dataclasses and YAML serialization for DSRL-SAC."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from policy.pi05_stable import NOISE_MODES

STEER_MODES = ("all", "after_grasp")
CRITIC_COMBINE_MODES = ("mean", "min")


@dataclass
class SACConfig:
    """Hyperparameters for the DSRL Soft Actor-Critic agent.

    Defaults follow Table 11 (π0 LIBERO) and Appendix B of Wagenmaker et al. (2025).
    """

    actor_lr: float = 1e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    hidden_dim: int = 256
    num_layers: int = 3
    use_layer_norm: bool = True
    activation: str = "tanh"
    num_critics: int = 10
    critic_backup_combine: str = "mean"
    batch_size: int = 256
    gamma: float = 0.99
    tau: float = 0.005
    target_entropy: float | None = None
    init_alpha: float = 1.0
    auto_alpha: bool = True
    max_grad_norm: float | None = None


@dataclass
class EnvConfig:
    """Environment, latent-noise, and stability-guidance settings."""

    noise_mode: str = "repeat_full"
    action_magnitude: float = 1.5
    steer_mode: str = "all"
    guidance_scale: float = 10.0
    n_action_steps: int = 10
    chunk_size: int = 50
    max_action_dim: int = 32
    action_dim: int = 7
    grasp_min_force: float = 0.1
    grasp_hold_steps: int = 3
    settle_seconds: float = 2.0
    stable_seconds: float = 1.0
    max_steps: int | None = None


@dataclass
class TrainConfig:
    """Online DSRL-SAC training loop, replay buffer, and logging settings."""

    utd: int = 20
    train_freq: int = 1
    buffer_size: int = 100_000
    learning_starts: int = 256
    init_rollout_episodes: int = 20
    total_episodes: int = 200
    eval_every: int = 10
    eval_episodes: int = 5
    save_every: int = 20
    seed: int = 0
    eval_seed: int = 1000
    device: str = "cuda"
    use_wandb: bool = False
    wandb_project: str = "stable-placement-dsrl"
    save_eval_video: bool = True


@dataclass
class DSRLConfig:
    """Top-level configuration combining dimensions, SAC, env, and training settings."""

    obs_dim: int = 22
    action_dim: int = 32
    sac: SACConfig = field(default_factory=SACConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def __post_init__(self) -> None:
        """Validate configuration invariants."""
        if self.obs_dim <= 0 or self.action_dim <= 0:
            raise ValueError(
                f"obs_dim and action_dim must be positive, got {self.obs_dim}, {self.action_dim}"
            )
        if self.sac.critic_backup_combine not in CRITIC_COMBINE_MODES:
            raise ValueError(
                f"critic_backup_combine must be one of {CRITIC_COMBINE_MODES}, "
                f"got {self.sac.critic_backup_combine!r}"
            )
        if self.sac.num_critics < 1:
            raise ValueError(f"num_critics must be >= 1, got {self.sac.num_critics}")
        if self.sac.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.sac.num_layers}")
        if self.env.noise_mode not in NOISE_MODES:
            raise ValueError(
                f"noise_mode must be one of {NOISE_MODES}, got {self.env.noise_mode!r}"
            )
        if self.env.steer_mode not in STEER_MODES:
            raise ValueError(
                f"steer_mode must be one of {STEER_MODES}, got {self.env.steer_mode!r}"
            )
        if self.env.action_magnitude <= 0:
            raise ValueError(
                f"action_magnitude must be > 0, got {self.env.action_magnitude}"
            )
        if self.env.n_action_steps > self.env.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.env.n_action_steps}) cannot exceed chunk_size ({self.env.chunk_size})"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the config to a plain nested dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DSRLConfig:
        """Construct a :class:`DSRLConfig` from a nested dictionary."""
        sac = SACConfig(**data.get("sac", {}))
        env = EnvConfig(**data.get("env", {}))
        train = TrainConfig(**data.get("train", {}))
        return cls(
            obs_dim=data.get("obs_dim", 22),
            action_dim=data.get("action_dim", 32),
            sac=sac,
            env=env,
            train=train,
        )

    def save_yaml(self, path: str | Path) -> None:
        """Write the config as YAML to ``path``."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))

    @classmethod
    def load_yaml(cls, path: str | Path) -> DSRLConfig:
        """Load a :class:`DSRLConfig` from a YAML file."""
        data = yaml.safe_load(Path(path).read_text()) or {}
        return cls.from_dict(data)
