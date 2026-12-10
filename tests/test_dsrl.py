"""Unit tests for the DSRL-SAC latent-noise steering implementation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SIMULATOR_DIR = _PROJECT_ROOT / "simulator"
for _p in (_PROJECT_ROOT, _SIMULATOR_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from libero_simulator import PlacementEpisodeTracker

from policy.dsrl.config import DSRLConfig, SACConfig, TrainConfig
from policy.dsrl.networks import EnsembleCritic, SquashedGaussianActor
from policy.dsrl.replay_buffer import ReplayBuffer
from policy.dsrl.sac import DSRLSACAgent
from policy.pi05_stable import expand_latent_noise, latent_noise_dim


class _MockGraspDetector:
    """Deterministic sequence-driven stand-in for :class:`GraspDetector`."""

    def __init__(self, states: list[bool]) -> None:
        self._states = list(states)
        self._idx = 0

    def update(self) -> bool:
        val = self._states[min(self._idx, len(self._states) - 1)]
        self._idx += 1
        return val


def _cond(
    *,
    released: bool = False,
    on_surface: bool = False,
    at_rest: bool = False,
    on_stable_face: bool = False,
    tilt_deg: float = 0.0,
) -> dict[str, bool | float]:
    return {
        "on_surface": on_surface,
        "released": released,
        "at_rest": at_rest,
        "on_stable_face": on_stable_face,
        "face_angle_deg": 0.0 if on_stable_face else 45.0,
        "tilt_deg": tilt_deg,
    }


def test_latent_noise_dim_and_expand() -> None:
    """Verify latent noise dimensions and expansion across all supported modes."""
    assert latent_noise_dim("repeat_full") == 32
    assert latent_noise_dim("repeat_active") == 7
    assert latent_noise_dim("chunk_active", n_action_steps=10, action_dim=7) == 70
    with pytest.raises(ValueError):
        latent_noise_dim("invalid_mode")

    w_full = torch.arange(32, dtype=torch.float32).unsqueeze(0)
    out_full = expand_latent_noise(w_full, mode="repeat_full")
    assert out_full.shape == (1, 50, 32)
    assert torch.equal(out_full[0, 0], w_full[0])
    assert torch.equal(out_full[0, 49], w_full[0])

    w_active = torch.arange(7, dtype=torch.float32).unsqueeze(0) + 1.0
    out_active = expand_latent_noise(w_active, mode="repeat_active")
    assert out_active.shape == (1, 50, 32)
    assert torch.equal(out_active[0, 12, :7], w_active[0])
    assert torch.all(out_active[:, :, 7:] == 0.0)

    w_chunk = torch.arange(70, dtype=torch.float32).unsqueeze(0) + 1.0
    out_chunk = expand_latent_noise(w_chunk, mode="chunk_active", n_action_steps=10)
    assert out_chunk.shape == (1, 50, 32)
    assert torch.equal(out_chunk[0, :10, :7], w_chunk.view(10, 7))
    assert torch.all(out_chunk[:, 10:, :] == 0.0)
    assert torch.all(out_chunk[:, :, 7:] == 0.0)

    with pytest.raises(ValueError):
        expand_latent_noise(torch.zeros(1, 5), mode="repeat_active")


def test_actor_bounds_log_prob_and_determinism() -> None:
    """Verify squashed Gaussian actor stays in [-1, 1], has finite log-probs, and is deterministic when asked."""
    torch.manual_seed(0)
    actor = SquashedGaussianActor(obs_dim=8, action_dim=6, hidden_dim=64, num_layers=3)
    obs = torch.randn(16, 8)

    act_det_1, lp_det_1 = actor.sample(obs, deterministic=True)
    act_det_2, lp_det_2 = actor.sample(obs, deterministic=True)
    assert torch.allclose(act_det_1, act_det_2)
    assert torch.all(lp_det_1 == 0.0)
    assert torch.all(lp_det_2 == 0.0)
    assert torch.all(act_det_1.abs() <= 1.0)

    # Extreme logits should not produce NaN/Inf log-probabilities.
    extreme_obs = torch.full((16, 8), 50.0)
    act_stoch, lp_stoch = actor.sample(extreme_obs, deterministic=False)
    assert torch.all(act_stoch.abs() <= 1.0)
    assert torch.isfinite(lp_stoch).all()

    loss = act_stoch.sum() - lp_stoch.sum()
    loss.backward()
    assert any(p.grad is not None for p in actor.parameters())


def test_ensemble_critic_aggregation_and_layernorm() -> None:
    """Verify critic ensemble outputs (K, B, 1), mean vs min aggregation, and LayerNorm placement."""
    critic = EnsembleCritic(
        obs_dim=4,
        action_dim=3,
        hidden_dim=32,
        num_layers=3,
        num_critics=5,
        use_layer_norm=True,
    )
    # 3 hidden layers * (Linear, LayerNorm, Tanh) + 1 final Linear = 10 modules; final is Linear.
    first_net = critic.critics[0]
    assert len(first_net) == 10
    assert isinstance(first_net[-1], torch.nn.Linear)

    obs = torch.randn(7, 4)
    act = torch.randn(7, 3)
    q_all = critic(obs, act)
    assert q_all.shape == (5, 7, 1)

    q_mean = EnsembleCritic.aggregate(q_all, combine="mean")
    q_min = EnsembleCritic.aggregate(q_all, combine="min")
    assert torch.allclose(q_mean, q_all.mean(dim=0))
    assert torch.allclose(q_min, q_all.min(dim=0).values)
    assert torch.all(q_min <= q_mean + 1e-6)


def test_replay_buffer_ring_wraparound() -> None:
    """Verify ReplayBuffer respects capacity wrap-around and returns valid tensors."""
    buf = ReplayBuffer(capacity=4, obs_dim=3, action_dim=2)
    for i in range(6):
        obs = np.full(3, float(i), dtype=np.float32)
        act = np.full(2, float(i) * 0.1, dtype=np.float32)
        next_obs = obs + 1.0
        buf.add(obs, act, float(i), next_obs, terminated=(i % 2 == 1))

    assert len(buf) == 4
    # Oldest 0 and 1 were overwritten by 4 and 5 -> stored obs values are {2, 3, 4, 5}.
    assert set(buf._obs[:, 0].tolist()) == {2.0, 3.0, 4.0, 5.0}

    batch = buf.sample(8, device="cpu", rng=np.random.default_rng(42))
    assert batch.obs.shape == (8, 3)
    assert batch.action.shape == (8, 2)
    assert batch.reward.shape == (8, 1)
    assert batch.next_obs.shape == (8, 3)
    assert batch.terminated.shape == (8, 1)


def test_dsrl_sac_bandit_convergence_and_checkpoint(tmp_path: Path) -> None:
    """Verify DSRLSACAgent solves a synthetic 2-D quadratic bandit and saves/loads cleanly."""
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    cfg = DSRLConfig(
        obs_dim=2,
        action_dim=2,
        sac=SACConfig(
            actor_lr=3e-3,
            critic_lr=3e-3,
            alpha_lr=3e-3,
            hidden_dim=64,
            num_layers=2,
            num_critics=4,
            critic_backup_combine="mean",
            batch_size=64,
            gamma=0.0,
            tau=0.05,
        ),
        train=TrainConfig(device="cpu"),
    )
    agent = DSRLSACAgent(cfg, device="cpu")
    buf = ReplayBuffer(capacity=2000, obs_dim=2, action_dim=2)

    target = np.array([0.65, -0.55], dtype=np.float32)
    fixed_obs = np.array([0.2, -0.3], dtype=np.float32)

    for _ in range(128):
        act = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        rew = -float(np.sum((act - target) ** 2))
        buf.add(fixed_obs, act, rew, fixed_obs, terminated=True)

    for _ in range(60):
        act = agent.select_action(fixed_obs, deterministic=False)
        rew = -float(np.sum((act - target) ** 2))
        buf.add(fixed_obs, act, rew, fixed_obs, terminated=True)
        metrics = agent.update(buf, gradient_steps=4)
        assert np.isfinite(metrics["critic_loss"])
        assert np.isfinite(metrics["actor_loss"])

    pred = agent.select_action(fixed_obs, deterministic=True)
    assert np.linalg.norm(pred - target) < 0.2, f"pred={pred} far from {target}"

    ckpt = tmp_path / "agent.pt"
    agent.save(ckpt)
    loaded = DSRLSACAgent.load(ckpt, device="cpu")
    pred_loaded = loaded.select_action(fixed_obs, deterministic=True)
    assert np.allclose(pred, pred_loaded, atol=1e-6)


def test_config_yaml_roundtrip(tmp_path: Path) -> None:
    """Verify DSRLConfig serializes and deserializes identically via YAML."""
    cfg = DSRLConfig(
        obs_dim=22,
        action_dim=7,
        sac=SACConfig(hidden_dim=512, num_critics=4, critic_backup_combine="min"),
    )
    cfg.env.noise_mode = "repeat_active"
    cfg.env.steer_mode = "after_grasp"
    path = tmp_path / "cfg.yaml"
    cfg.save_yaml(path)
    loaded = DSRLConfig.load_yaml(path)
    assert loaded == cfg


def test_placement_episode_tracker_lifecycle() -> None:
    """Verify PlacementEpisodeTracker grasp indexing, release window, and success checks."""
    # Success case: grasp starts on state 1 (1-indexed step 2), release starts at step 4,
    # settle_steps=4, stable_steps=2 -> end_step = 4 + 4 = 8, window = [6, 8].
    grasp = _MockGraspDetector([False, True, True, True, False, False, False, False])
    tracker = PlacementEpisodeTracker(
        grasp,
        _cond(released=True),
        max_steps=20,
        settle_steps=4,
        stable_steps=2,
        grasp_hold_steps=2,
        verbose=False,
    )
    tracker.observe_grasp()
    assert not tracker.grasped
    assert tracker.first_grasp_step is None

    placed_ok = _cond(released=True, on_surface=True, at_rest=True, on_stable_face=True)
    for step_idx in range(1, 9):
        if step_idx <= 3:
            c = _cond(released=False)
        elif step_idx in (4, 5):
            # Trigger release streak of 2 at steps 4 and 5 -> release_step = 5 - 2 + 1 = 4.
            c = _cond(
                released=True, on_surface=True, at_rest=False, on_stable_face=True
            )
        else:
            c = placed_ok
        tracker.record_step(c)
        if not tracker.done:
            tracker.observe_grasp()

    assert tracker.done
    assert tracker.first_grasp_step == 2
    assert tracker.release_step == 4
    success, extra = tracker.evaluate()
    assert success is True
    assert extra["success_window"] == [6, 8]

    # Failure case: tipped over during the stable window.
    grasp_fail = _MockGraspDetector([True, False, False, False])
    tracker_fail = PlacementEpisodeTracker(
        grasp_fail,
        _cond(released=False),
        max_steps=10,
        settle_steps=3,
        stable_steps=2,
        grasp_hold_steps=2,
        verbose=False,
    )
    tracker_fail.observe_grasp()
    assert tracker_fail.first_grasp_step == 1
    tracker_fail.record_step(_cond(released=True))
    tracker_fail.observe_grasp()
    tracker_fail.record_step(_cond(released=True))  # release_step = 1, end_step = 4
    tracker_fail.observe_grasp()
    tracker_fail.record_step(placed_ok)
    tracker_fail.observe_grasp()
    tracker_fail.record_step(
        _cond(
            released=True,
            on_surface=True,
            at_rest=True,
            on_stable_face=False,
            tilt_deg=45.0,
        )
    )
    assert tracker_fail.done
    success_fail, extra_fail = tracker_fail.evaluate()
    assert success_fail is False
    assert extra_fail["final_tilt_deg"] == 45.0

    # Timeout without release -> fails.
    grasp_never = _MockGraspDetector([False])
    tracker_timeout = PlacementEpisodeTracker(
        grasp_never,
        _cond(released=True),
        max_steps=3,
        settle_steps=2,
        stable_steps=1,
        grasp_hold_steps=2,
        verbose=False,
    )
    tracker_timeout.observe_grasp()
    for _ in range(3):
        tracker_timeout.record_step(_cond(released=True))
        if not tracker_timeout.done:
            tracker_timeout.observe_grasp()
    assert tracker_timeout.done
    assert not tracker_timeout.settled_after_release
    success_to, _ = tracker_timeout.evaluate()
    assert success_to is False
