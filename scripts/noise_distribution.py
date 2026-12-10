"""Visualize the latent-noise distribution of a trained DSRL-SAC checkpoint.

Compares two noise laws:

* ``baseline``: the default random init-rollout noise ``w ~ clip(N(0, I), -b_W, b_W)`` (the distribution
  used for the initial rollouts and the unsteered i.i.d. baseline), normalized into ``w_unit`` space.
* ``actor``: the distribution the trained actor outputs on privileged observations.

Two collection modes:

* ``--probe`` (default, CPU only): samples a wide box of synthetic privileged states and evaluates the
  actor on it. Fast and policy-independent, but NOT representative of the real state distribution.
* ``--env-rollout N``: performs N real episodes through the DSRL environment (requires the VLM and
  GPU) and records the actor's actual outputs along the trajectory. Run this after the training
  run has finished to avoid slowing it down.

Example:
    uv run python scripts/noise_distribution.py \
        --checkpoint outputs/dsrl/<run>/dsrl_best.pt
    uv run python scripts/noise_distribution.py \
        --checkpoint outputs/dsrl/<run>/dsrl_best.pt --env-rollout 3 \
        --task table_salad_dressing_tilted
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
from dltype import FloatTensor, dltyped

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys

for _p in (_PROJECT_ROOT, _PROJECT_ROOT / "simulator"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from policy.dsrl import PRIVILEGED_OBS_DIM, DSRLSACAgent
from policy.pi05_stable import latent_noise_dim


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task", default=None, help="task name (for --env-rollout)")
    parser.add_argument("--tasks-file", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--n-probe", type=int, default=2000)
    parser.add_argument(
        "--n-stochastic", type=int, default=8, help="actor samples per obs"
    )
    parser.add_argument(
        "--env-rollout",
        type=int,
        default=0,
        help="real env episodes (0 = synthetic probe)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    return parser


@dltyped()
def synthesize_privileged_obs(
    n: int, seed: int, action_magnitude: float
) -> Annotated[np.ndarray, FloatTensor["N 22"]]:
    """Sample a broad, plausible privileged-state box (illustrative, not trajectory-realistic).

    Layout: ``[proprio(8), obj_pos(3), obj_rot_6d(6), obj_to_goal(3), face_angle_norm(1), grasped(1)]``.
    """
    rng = np.random.default_rng(seed)
    obs = np.zeros((n, PRIVILEGED_OBS_DIM), dtype=np.float32)
    obs[:, 0:8] = rng.normal(0.0, 0.5, size=(n, 8))
    obs[:, 8:11] = rng.uniform(0.0, 0.6, size=(n, 3))
    rot = rng.normal(0.0, 1.0, size=(n, 6))
    rot /= np.linalg.norm(rot, axis=1, keepdims=True)
    obs[:, 11:17] = rot
    obs[:, 17:20] = rng.uniform(-0.5, 0.5, size=(n, 3))
    obs[:, 20] = rng.uniform(0.0, 1.0, size=(n,))
    obs[:, 21] = rng.binomial(1, 0.5, size=(n,)).astype(np.float32)
    obs = np.clip(obs, -1.0, 1.0)
    return obs


def collect_actor_outputs(
    agent: DSRLSACAgent, obs: np.ndarray, n_samples: int
) -> dict[str, np.ndarray]:
    """Return actor's deterministic and stochastic latent-noise outputs for ``obs``."""
    with torch.no_grad():
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=agent.device)
        deterministic, _ = agent.actor.sample(obs_t, deterministic=True)
        det = deterministic.detach().cpu().numpy()
        rows = []
        for _ in range(n_samples):
            samples, _ = agent.actor.sample(obs_t, deterministic=False)
            rows.append(samples.detach().cpu().numpy())
        stochastic = np.concatenate(rows, axis=0)
    return {"deterministic": det, "stochastic": stochastic}


def collect_env_outputs(
    agent: DSRLSACAgent,
    env,
    n_episodes: int,
    seeds: list[int],
) -> dict[str, np.ndarray]:
    """Roll out the trained actor in the real environment and record per-chunk noise outputs."""
    det_rows, sto_rows, grasp_steps = [], [], []
    for i in range(n_episodes):
        obs, reset_info = env.reset(seed=seeds[i])
        done = bool(reset_info.get("pre_grasp_failed", False))
        steps = 0
        while not done:
            det = agent.select_action(obs, deterministic=True)
            sto = agent.select_action(obs, deterministic=False)
            det_rows.append(det)
            sto_rows.append(sto)
            grasp_steps.append(0 if reset_info.get("first_grasp_step") is None else 1)
            obs, _, terminated, truncated, _ = env.step(sto)
            done = terminated or truncated
            steps += 1
    return {
        "deterministic": np.stack(det_rows),
        "stochastic": np.stack(sto_rows),
        "grasped_frac": float(np.mean(grasp_steps)),
    }


def default_baseline_distribution(
    n: int, action_magnitude: float, seed: int, latent_dim: int
) -> np.ndarray:
    """Init-rollout noise distribution, normalized into ``w_unit`` space."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n, latent_dim))
    w = np.clip(w, -action_magnitude, action_magnitude)
    return (w / action_magnitude).astype(np.float32)


def main() -> None:
    args = build_parser().parse_args()
    agent = DSRLSACAgent.load(args.checkpoint, device=args.device)
    cfg = agent.config
    latent_dim = latent_noise_dim(
        cfg.env.noise_mode,
        max_action_dim=cfg.env.max_action_dim,
        action_dim=cfg.env.action_dim,
        n_action_steps=cfg.env.n_action_steps,
    )
    b_w = cfg.env.action_magnitude

    if args.env_rollout > 0:
        if args.task is None or args.tasks_file is None:
            raise SystemExit("--env-rollout requires --task and --tasks-file")
        from lerobot.envs import make_env_pre_post_processors
        from lerobot.sim.integrations.libero import TASK_SUITE_MAX_STEPS
        from libero_place_criteria import PlaceCriteria
        from libero_simulator import load_policy, make_libero_env
        from libero_tasks import load_tasks, prepare_task

        from policy.dsrl import DSRLLiberoEnv

        tasks = load_tasks(args.tasks_file)
        spec = tasks[args.task]
        prepared = prepare_task(spec)
        policy, preprocessor, postprocessor = load_policy(
            "lerobot/pi05_libero_finetuned", cfg.env.n_action_steps, args.device
        )
        criteria = PlaceCriteria(surface=prepared.surface)
        max_steps = cfg.env.max_steps or TASK_SUITE_MAX_STEPS.get(prepared.suite, 500)
        libero_env, env_cfg = make_libero_env(prepared, spec, None, max_steps, criteria)
        env_preprocessor, env_postprocessor = make_env_pre_post_processors(
            env_cfg=env_cfg, policy_cfg=policy.config
        )
        policy.register_object(prepared.place_object)
        env = DSRLLiberoEnv(
            libero_env,
            policy,
            (env_preprocessor, env_postprocessor, preprocessor, postprocessor),
            spec.language,
            cfg.env,
            max_steps=max_steps,
            control_freq=env_cfg.fps,
            verbose=False,
        )
        seeds = list(range(1000, 1000 + args.env_rollout))
        outputs = collect_env_outputs(agent, env, args.env_rollout, seeds)
        env.close()
        source = f"real rollout of {args.env_rollout} episodes (seeds 1000-{999 + args.env_rollout})"
    else:
        obs = synthesize_privileged_obs(args.n_probe, args.seed, b_w)
        outputs = collect_actor_outputs(agent, obs, args.n_stochastic)
        source = f"synthetic probe ({args.n_probe} obs x {args.n_stochastic} samples)"

    det = outputs["deterministic"].reshape(-1)
    sto = outputs["stochastic"].reshape(-1)
    baseline = default_baseline_distribution(
        len(sto), b_w, args.seed, latent_dim
    ).reshape(-1)

    mean_abs, sat_frac = float(np.abs(sto).mean()), float((np.abs(sto) > 0.95).mean())
    print(f"\n[noise distribution] checkpoint: {args.checkpoint}")
    print(f"  source: {source}")
    print(
        f"  actor stochastic: mean={sto.mean():+.3f} std={sto.std():.3f} "
        f"E|w|={mean_abs:.3f} sat>0.95={sat_frac:.3f}"
    )
    print(
        f"  actor deterministic: mean={det.mean():+.3f} std={det.std():.3f} "
        f"E|w|={np.abs(det).mean():.3f} sat>0.95={(np.abs(det) > 0.95).mean():.3f}"
    )
    print(
        f"  default baseline:   mean={baseline.mean():+.3f} std={baseline.std():.3f} "
        f"E|w|={np.abs(baseline).mean():.3f} sat>0.95={(np.abs(baseline) > 0.95).mean():.3f}"
    )
    print(
        f"  injected noise = w_unit x {b_w} (repeat_full: same 32-D vector over chunk steps)"
    )

    _plot(outputs, det, sto, baseline, args.checkpoint, b_w, args.output, source)


def _plot(
    outputs,
    det,
    sto,
    baseline,
    checkpoint: Path,
    b_w: float,
    output: Path | None,
    source: str,
) -> None:
    import ultraplot as plt

    fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(12, 5), share=0)
    ax1 = axs[0]
    bins = np.linspace(-1, 1, 81)
    ax1.hist(
        sto,
        bins=bins,
        density=True,
        histtype="stepfilled",
        alpha=0.35,
        label="actor (stochastic)",
        color="tab:blue",
    )
    ax1.hist(
        baseline,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2,
        label="default random noise",
        color="tab:red",
    )
    ax1.hist(
        det,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2,
        label="actor (deterministic mean)",
        color="tab:green",
        linestyle="--",
    )
    ax1.set_xlabel("w_unit (actor output, [-1, 1])")
    ax1.set_ylabel("density")
    ax1.set_title("Latent-noise distribution per dimension")
    ax1.legend()
    ax1.grid(True, alpha=0.2)

    ax2 = axs[1]
    per_dim_abs = np.abs(outputs["stochastic"]).mean(axis=0)
    per_dim_abs_std = np.abs(outputs["stochastic"]).std(axis=0)
    x = np.arange(per_dim_abs.shape[0])
    ax2.bar(x, per_dim_abs, yerr=per_dim_abs_std, capsize=2)
    ax2.axhline(
        float(np.abs(baseline).mean()),
        color="tab:red",
        linestyle="--",
        label="default baseline E|w|",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"w{i}" for i in x], rotation=90, fontsize=6)
    ax2.set_xlabel("latent dimension")
    ax2.set_ylabel(r"mean |$w_{\mathrm{unit}}$| (error = 1 std)")
    ax2.set_title("Per-dimension actor output")
    ax2.grid(True, axis="y", alpha=0.2)
    ax2.legend(loc="lower right", fontsize=8)

    output = output or checkpoint.parent / "noise_distribution.png"
    fig.savefig(output, dpi=200, bbox_inches="tight")
    print(f"  figure written to {output}")


if __name__ == "__main__":
    main()
