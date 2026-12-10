"""Fixed-capacity replay buffer for DSRL chunk transitions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class TransitionBatch:
    """Mini-batch of chunk-level RL transitions on the target compute device."""

    obs: torch.Tensor
    action: torch.Tensor
    reward: torch.Tensor
    next_obs: torch.Tensor
    terminated: torch.Tensor


class ReplayBuffer:
    """Ring-buffer storing chunk-level transitions ``(obs, action, reward, next_obs, terminated)``."""

    def __init__(self, capacity: int, obs_dim: int, action_dim: int) -> None:
        """Allocate pre-sized numpy storage for ``capacity`` transitions."""
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        self._obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._action = np.zeros((capacity, action_dim), dtype=np.float32)
        self._reward = np.zeros((capacity, 1), dtype=np.float32)
        self._next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._terminated = np.zeros((capacity, 1), dtype=np.float32)

        self._ptr = 0
        self._size = 0

    def __len__(self) -> int:
        """Return the number of transitions currently stored."""
        return self._size

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
    ) -> None:
        """Insert one transition into the ring buffer."""
        obs_arr = np.asarray(obs, dtype=np.float32)
        act_arr = np.asarray(action, dtype=np.float32)
        next_arr = np.asarray(next_obs, dtype=np.float32)
        if obs_arr.shape != (self.obs_dim,):
            raise ValueError(
                f"Expected obs shape ({self.obs_dim},), got {obs_arr.shape}"
            )
        if act_arr.shape != (self.action_dim,):
            raise ValueError(
                f"Expected action shape ({self.action_dim},), got {act_arr.shape}"
            )
        if next_arr.shape != (self.obs_dim,):
            raise ValueError(
                f"Expected next_obs shape ({self.obs_dim},), got {next_arr.shape}"
            )

        self._obs[self._ptr] = obs_arr
        self._action[self._ptr] = act_arr
        self._reward[self._ptr, 0] = float(reward)
        self._next_obs[self._ptr] = next_arr
        self._terminated[self._ptr, 0] = 1.0 if terminated else 0.0

        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(
        self,
        batch_size: int,
        device: str | torch.device,
        rng: np.random.Generator | None = None,
    ) -> TransitionBatch:
        """Sample ``batch_size`` transitions uniformly with replacement onto ``device``."""
        if self._size == 0:
            raise ValueError("Cannot sample from an empty ReplayBuffer")
        if rng is None:
            idx = np.random.randint(0, self._size, size=batch_size)
        else:
            idx = rng.integers(0, self._size, size=batch_size)
        dev = torch.device(device)
        return TransitionBatch(
            obs=torch.as_tensor(self._obs[idx], device=dev),
            action=torch.as_tensor(self._action[idx], device=dev),
            reward=torch.as_tensor(self._reward[idx], device=dev),
            next_obs=torch.as_tensor(self._next_obs[idx], device=dev),
            terminated=torch.as_tensor(self._terminated[idx], device=dev),
        )
