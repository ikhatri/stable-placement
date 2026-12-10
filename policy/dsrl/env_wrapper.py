"""Gymnasium environment wrapper turning guided π0.5 + LIBERO into a latent-noise MDP."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Annotated, Any, ClassVar

import gymnasium as gym
import numpy as np
import torch
from dltype import FloatTensor, dltyped
from gymnasium import spaces
from lerobot.envs.utils import prepare_canonical_observation
from lerobot.processor import (
    policy_output_to_transition,
    transition_to_policy_action,
)
from lerobot.sim.integrations.libero import canonical_observation
from lerobot.utils.constants import ACTION
from lerobot.utils.random_utils import set_seed

# Ensure simulator/ is importable regardless of whether callers run from root or scripts/.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SIMULATOR_DIR = _PROJECT_ROOT / "simulator"
for _p in (_PROJECT_ROOT, _SIMULATOR_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from libero_simulator import (
    CustomLiberoEnv,
    GraspDetector,
    PlacementEpisodeTracker,
    action_to_numpy,
)
from trajectory_recorder import goal_info

from policy.dsrl.config import EnvConfig
from policy.pi05_stable import (
    CustomPI05Policy,
    Guidance,
    expand_latent_noise,
    latent_noise_dim,
    make_stability_guidance_cost,
    make_unnorm,
    read_obj_rot,
)

# 8 proprio + 3 obj_pos + 6 obj_rot_6d + 3 obj_to_goal + 1 face_angle_norm + 1 grasped
PRIVILEGED_OBS_DIM = 22


def compute_goal_center(sim_env: Any, surface: str) -> np.ndarray:
    """Return the target surface's ``(x, y, surface_z)`` center in world coordinates."""
    record = goal_info(sim_env, surface)
    xy_bounds = record["xy_bounds"]
    center_xy = (xy_bounds[0] + xy_bounds[1]) / 2.0
    return np.array(
        [center_xy[0], center_xy[1], float(record["surface_z"])], dtype=np.float32
    )


@dltyped()
def build_privileged_state(
    env: CustomLiberoEnv,
    obj_body_id: int,
    goal_center: Annotated[np.ndarray, FloatTensor["3"]],
    proprio: Annotated[np.ndarray, FloatTensor["8"]],
    place_conditions: dict[str, bool | float],
    grasped: bool,
) -> Annotated[np.ndarray, FloatTensor["22"]]:
    """Build the 22-D privileged state vector for latent-noise RL.

    Layout: ``[proprio(8), obj_pos(3), obj_rot_6d(6), obj_to_goal(3), face_angle_norm(1), grasped(1)]``.
    """
    data = env.sim_env.sim.data._data
    obj_pos = data.xpos[obj_body_id].astype(np.float32)
    obj_rot = data.xmat[obj_body_id].reshape(3, 3).astype(np.float32)
    obj_rot_6d = obj_rot[:, :2].reshape(6)
    obj_to_goal = goal_center.astype(np.float32) - obj_pos

    face_angle_deg = float(place_conditions.get("face_angle_deg", float("nan")))
    face_angle_norm = (
        1.0
        if math.isnan(face_angle_deg)
        else float(np.clip(face_angle_deg / 180.0, 0.0, 1.0))
    )
    return np.concatenate(
        [
            proprio.astype(np.float32),
            obj_pos,
            obj_rot_6d,
            obj_to_goal,
            np.array([face_angle_norm, 1.0 if grasped else 0.0], dtype=np.float32),
        ]
    )


class DSRLLiberoEnv(gym.Env):
    """Chunk-level latent-action MDP wrapping :class:`CustomLiberoEnv` and guided π0.5."""

    metadata: ClassVar[dict[str, list[str]]] = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        env: CustomLiberoEnv,
        policy: CustomPI05Policy,
        pipelines: tuple[Any, Any, Any, Any],
        instruction: str,
        env_cfg: EnvConfig,
        max_steps: int,
        control_freq: float = 20.0,
        verbose: bool = False,
    ) -> None:
        """Initialize the latent-noise Gymnasium wrapper around LIBERO + π0.5."""
        super().__init__()
        self.env = env
        self.policy = policy
        self.pipelines = pipelines
        self.instruction = instruction
        self.env_cfg = env_cfg
        self.max_steps = max_steps
        self.control_freq = control_freq
        self.verbose = verbose

        _, _, _, postprocessor = pipelines
        self.unnorm = make_unnorm(postprocessor)
        self.latent_dim = latent_noise_dim(
            env_cfg.noise_mode,
            max_action_dim=env_cfg.max_action_dim,
            action_dim=env_cfg.action_dim,
            n_action_steps=env_cfg.n_action_steps,
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(PRIVILEGED_OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.latent_dim,), dtype=np.float32
        )

        self.settle_steps = round(env_cfg.settle_seconds * control_freq)
        self.stable_steps = round(env_cfg.stable_seconds * control_freq)
        self._rng = np.random.default_rng()

        self.tracker: PlacementEpisodeTracker | None = None
        self.goal_center: np.ndarray | None = None
        self._last_raw_obs: dict[str, Any] | None = None
        self._last_env_batch: dict[str, Any] | None = None
        self._last_policy_batch: dict[str, Any] | None = None
        self._last_info: dict[str, Any] = {}
        self._record_frames = False
        self.frames: list[np.ndarray] = []

    def _prepare_batches(
        self, raw_obs: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Convert raw LIBERO observation into ``(env_batch, policy_batch)``."""
        env_preprocessor, _, preprocessor, _ = self.pipelines
        batch = canonical_observation(raw_obs)
        batch = prepare_canonical_observation(
            {key: value[None] for key, value in batch.items()}
        )
        batch["task"] = [self.instruction]
        env_batch = env_preprocessor(batch)
        policy_batch = preprocessor(env_batch)
        return env_batch, policy_batch

    def _build_obs(self, env_batch: dict[str, Any]) -> np.ndarray:
        """Extract the 22-D privileged observation vector for the current sim state."""
        assert self.tracker is not None and self.goal_center is not None
        proprio = env_batch["observation.state"][0].detach().cpu().numpy()
        return build_privileged_state(
            self.env,
            self.policy.obj_body_id,
            self.goal_center,
            proprio,
            self.tracker.conditions[-1],
            self.tracker.grasped,
        )

    def _apply_stability_guidance(self, grasped: bool) -> None:
        """Enable stability guidance iff the object is grasped and ``guidance_scale != 0``."""
        if grasped and self.env_cfg.guidance_scale != 0.0:
            R_cur = read_obj_rot(self.env.sim_env, self.policy.obj_body_id)
            self.policy.set_guidance(
                Guidance(
                    cost_fn=make_stability_guidance_cost(
                        self.policy.stability_guidance,
                        R_cur,
                        self.unnorm,
                        self.policy.config.n_action_steps,
                    ),
                    scale=self.env_cfg.guidance_scale,
                )
            )
        else:
            self.policy.set_guidance(None)

    def _execute_chunk(
        self, noise: torch.Tensor | None
    ) -> tuple[dict[str, Any], dict[str, Any], int]:
        """Denoise one action chunk (with optional initial ``noise``) and step the env."""
        assert self.tracker is not None
        assert self._last_policy_batch is not None
        _, env_postprocessor, _, postprocessor = self.pipelines

        self._apply_stability_guidance(self.tracker.grasped)
        self.policy._action_queue.clear()

        steps_executed = 0
        raw_obs = self._last_raw_obs
        info = self._last_info
        for i in range(self.env_cfg.n_action_steps):
            if self.tracker.done:
                break
            chunk_noise = noise if i == 0 else None
            with torch.no_grad():
                action = transition_to_policy_action(
                    policy_output_to_transition(
                        self.policy.select_action(
                            self._last_policy_batch, noise=chunk_noise
                        )
                    )
                )
            action = env_postprocessor({ACTION: postprocessor(action)})[ACTION]
            action_np = action_to_numpy(action)
            raw_obs, _, _, _, info = self.env.step(action_np)
            if self._record_frames:
                self.frames.append(self.env.render())
            self.tracker.record_step(info["place_conditions"])
            steps_executed += 1
            if not self.tracker.done:
                self.tracker.observe_grasp()

        assert raw_obs is not None
        self._last_raw_obs = raw_obs
        self._last_info = info
        env_batch, policy_batch = self._prepare_batches(raw_obs)
        self._last_env_batch = env_batch
        self._last_policy_batch = policy_batch
        return env_batch, info, steps_executed

    def _compute_reward(
        self,
        *,
        done: bool,
        success: bool,
        conditions: dict[str, bool | float],
    ) -> float:
        """Compute the sparse terminal placement reward (extensible for future stability shaping)."""
        del conditions
        return 1.0 if (done and success) else 0.0

    def _build_step_result(
        self, env_batch: dict[str, Any], info: dict[str, Any], steps_executed: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Assemble ``(obs, reward, terminated, truncated, info)`` after executing a chunk."""
        assert self.tracker is not None
        done = self.tracker.done
        success = False
        extra: dict[str, Any] = {}
        if done:
            success, extra = self.tracker.evaluate()
        terminated = bool(done and self.tracker.settled_after_release)
        truncated = bool(done and not terminated)
        reward = self._compute_reward(
            done=done,
            success=success,
            conditions=info.get("place_conditions", self.tracker.conditions[-1]),
        )
        obs = self._build_obs(env_batch)
        out_info: dict[str, Any] = {
            "success": success,
            "grasped": self.tracker.grasped,
            "first_grasp_step": self.tracker.first_grasp_step,
            "env_steps": self.tracker.step,
            "chunk_env_steps": steps_executed,
            "place_conditions": info.get(
                "place_conditions", self.tracker.conditions[-1]
            ),
            "pre_grasp_failed": bool(done and self.tracker.first_grasp_step is None),
            **extra,
        }
        return obs, reward, terminated, truncated, out_info

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the underlying LIBERO episode and optionally fast-forward to grasp."""
        super().reset(seed=seed)
        if seed is not None:
            set_seed(seed)
            self._rng = np.random.default_rng(seed)

        opts = options or {}
        self._record_frames = bool(opts.get("record_frames", False))

        raw_obs, info = self.env.reset(seed=seed)
        self.policy.reset()
        self.policy.load_mesh(self.env)
        self.env.place_checker.set_stable_faces(
            self.policy.stability_guidance.face_normals.numpy(),
            self.policy.stability_guidance.down.numpy(),
        )
        self.policy.setup_contact_check(self.env)
        self.goal_center = compute_goal_center(
            self.env.sim_env, self.env.place_checker.criteria.surface
        )

        grasp = GraspDetector(
            self.env,
            self.policy.obj_body_id,
            self.policy.finger_ids,
            self.env_cfg.grasp_min_force,
            self.env_cfg.grasp_hold_steps,
        )
        self.tracker = PlacementEpisodeTracker(
            grasp,
            self.env.place_checker.conditions(self.env.sim_env),
            max_steps=self.max_steps,
            settle_steps=self.settle_steps,
            stable_steps=self.stable_steps,
            grasp_hold_steps=self.env_cfg.grasp_hold_steps,
            verbose=self.verbose,
        )
        self.tracker.observe_grasp()

        self.frames = [self.env.render()] if self._record_frames else []
        self._last_raw_obs = raw_obs
        self._last_info = info
        env_batch, policy_batch = self._prepare_batches(raw_obs)
        self._last_env_batch = env_batch
        self._last_policy_batch = policy_batch

        if self.env_cfg.steer_mode == "after_grasp":
            while not self.tracker.grasped and not self.tracker.done:
                env_batch, info, _ = self._execute_chunk(noise=None)

        obs = self._build_obs(env_batch)
        reset_info: dict[str, Any] = {
            "grasped": self.tracker.grasped,
            "first_grasp_step": self.tracker.first_grasp_step,
            "env_steps": self.tracker.step,
            "pre_grasp_failed": bool(
                self.tracker.done and self.tracker.first_grasp_step is None
            ),
        }
        return obs, reset_info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute one action chunk steered by normalized latent-noise ``action`` in ``[-1, 1]``."""
        assert self.tracker is not None
        clipped = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        w = torch.as_tensor(
            clipped * self.env_cfg.action_magnitude,
            dtype=torch.float32,
            device=self.policy.config.device,
        ).unsqueeze(0)
        noise = expand_latent_noise(
            w,
            chunk_size=self.env_cfg.chunk_size,
            max_action_dim=self.env_cfg.max_action_dim,
            action_dim=self.env_cfg.action_dim,
            n_action_steps=self.env_cfg.n_action_steps,
            mode=self.env_cfg.noise_mode,
        )
        env_batch, info, steps_executed = self._execute_chunk(noise=noise)
        return self._build_step_result(env_batch, info, steps_executed)

    def step_random_latent(
        self,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any], np.ndarray]:
        """Sample ``w ~ clip(N(0, I), -b_W, b_W)`` and step; returns ``(*step_out, w_unit)``."""
        b_w = self.env_cfg.action_magnitude
        w = np.clip(
            self._rng.standard_normal(self.latent_dim).astype(np.float32), -b_w, b_w
        )
        w_unit = (w / b_w).astype(np.float32)
        obs, reward, terminated, truncated, info = self.step(w_unit)
        return obs, reward, terminated, truncated, info, w_unit

    def step_unsteered_iid(
        self,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute one chunk with unsteered i.i.d. ``N(0, I)`` noise for baseline evaluation."""
        env_batch, info, steps_executed = self._execute_chunk(noise=None)
        return self._build_step_result(env_batch, info, steps_executed)

    def close(self) -> None:
        """Close the underlying LIBERO environment."""
        self.env.close()
