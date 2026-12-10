"""Train a DSRL-SAC latent-noise steering policy over guided π0.5 in LIBERO.

Example:
    MUJOCO_GL=egl uv run python scripts/train_dsrl.py \\
        --tasks-file simulator/libero_bddl/our_tasks.yaml \\
        table_salad_dressing_tilted \\
        --guidance-scale 10
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from lerobot.envs import make_env_pre_post_processors
from lerobot.sim.integrations.libero import TASK_SUITE_MAX_STEPS
from lerobot.utils.random_utils import set_seed
from torch.utils.tensorboard import SummaryWriter

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SIMULATOR_DIR = _PROJECT_ROOT / "simulator"
for _p in (_PROJECT_ROOT, _SIMULATOR_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from libero_place_criteria import PlaceCriteria
from libero_simulator import load_policy, make_libero_env
from libero_tasks import TASKS_FILE, load_tasks, prepare_task

from policy.dsrl import (
    PRIVILEGED_OBS_DIM,
    DSRLConfig,
    DSRLLiberoEnv,
    DSRLSACAgent,
    ReplayBuffer,
)
from policy.pi05_stable import NOISE_MODES, latent_noise_dim


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for DSRL training."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("task", help="task name defined in --tasks-file")
    parser.add_argument(
        "--tasks-file",
        type=Path,
        default=TASKS_FILE,
        help="YAML file defining the tasks",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="optional DSRLConfig YAML file used as base hyperparameters",
    )
    parser.add_argument(
        "--checkpoint",
        default="lerobot/pi05_libero_finetuned",
        help="base π0.5 HuggingFace repo id or local pretrained_model directory",
    )
    parser.add_argument("--guidance-scale", type=float, default=None)
    parser.add_argument("--noise-mode", choices=NOISE_MODES, default=None)
    parser.add_argument("--steer-mode", choices=("all", "after_grasp"), default=None)
    parser.add_argument("--action-magnitude", type=float, default=None)
    parser.add_argument("--n-action-steps", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)

    parser.add_argument("--utd", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--num-critics", type=int, default=None)
    parser.add_argument("--critic-combine", choices=("mean", "min"), default=None)
    parser.add_argument("--actor-lr", type=float, default=None)
    parser.add_argument("--critic-lr", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--tau", type=float, default=None)

    parser.add_argument("--init-rollout-episodes", type=int, default=None)
    parser.add_argument("--total-episodes", type=int, default=None)
    parser.add_argument("--learning-starts", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--eval-seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", type=Path, default=Path("outputs/dsrl"))
    parser.add_argument("--wandb", action="store_true", help="log metrics to W&B")
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument(
        "--no-eval-video", action="store_true", help="skip saving eval MP4 videos"
    )
    return parser


def resolve_config(args: argparse.Namespace) -> DSRLConfig:
    """Load base config (if provided) and apply any explicit CLI overrides."""
    cfg = DSRLConfig.load_yaml(args.config) if args.config is not None else DSRLConfig()

    env_overrides = {
        "guidance_scale": args.guidance_scale,
        "noise_mode": args.noise_mode,
        "steer_mode": args.steer_mode,
        "action_magnitude": args.action_magnitude,
        "n_action_steps": args.n_action_steps,
        "max_steps": args.max_steps,
    }
    for k, v in env_overrides.items():
        if v is not None:
            setattr(cfg.env, k, v)

    sac_overrides = {
        "batch_size": args.batch_size,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "num_critics": args.num_critics,
        "critic_backup_combine": args.critic_combine,
        "actor_lr": args.actor_lr,
        "critic_lr": args.critic_lr,
        "gamma": args.gamma,
        "tau": args.tau,
    }
    for k, v in sac_overrides.items():
        if v is not None:
            setattr(cfg.sac, k, v)

    train_overrides = {
        "utd": args.utd,
        "init_rollout_episodes": args.init_rollout_episodes,
        "total_episodes": args.total_episodes,
        "learning_starts": args.learning_starts,
        "eval_every": args.eval_every,
        "eval_episodes": args.eval_episodes,
        "save_every": args.save_every,
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "device": args.device,
        "wandb_project": args.wandb_project,
    }
    for k, v in train_overrides.items():
        if v is not None:
            setattr(cfg.train, k, v)
    if args.wandb:
        cfg.train.use_wandb = True
    if args.no_eval_video:
        cfg.train.save_eval_video = False

    cfg.obs_dim = PRIVILEGED_OBS_DIM
    cfg.action_dim = latent_noise_dim(
        cfg.env.noise_mode,
        max_action_dim=cfg.env.max_action_dim,
        action_dim=cfg.env.action_dim,
        n_action_steps=cfg.env.n_action_steps,
    )
    cfg.__post_init__()
    return cfg


def evaluate_policy(
    env: DSRLLiberoEnv,
    agent: DSRLSACAgent | None,
    *,
    n_episodes: int,
    base_seed: int,
    fps: float,
    video_dir: Path | None = None,
    deterministic: bool = True,
) -> dict[str, float]:
    """Evaluate either unsteered π0.5 (``agent is None``) or DSRL-steered π0.5."""
    if n_episodes <= 0:
        return {"success_rate": 0.0, "grasp_rate": 0.0, "avg_env_steps": 0.0}

    if video_dir is not None:
        video_dir.mkdir(parents=True, exist_ok=True)

    successes: list[bool] = []
    grasps: list[bool] = []
    env_steps: list[int] = []
    for ep in range(n_episodes):
        seed = base_seed + ep
        record_frames = video_dir is not None
        obs, reset_info = env.reset(seed=seed, options={"record_frames": record_frames})
        done = bool(reset_info.get("pre_grasp_failed", False))
        success = False
        grasped = bool(reset_info.get("grasped", False))
        steps = int(reset_info.get("env_steps", 0))

        while not done:
            if agent is None:
                obs, _, terminated, truncated, info = env.step_unsteered_iid()
            else:
                action = agent.select_action(obs, deterministic=deterministic)
                obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            success = bool(info.get("success", False))
            grasped = grasped or (info.get("first_grasp_step") is not None)
            steps = int(info.get("env_steps", steps))

        successes.append(success)
        grasps.append(grasped)
        env_steps.append(steps)
        if video_dir is not None and env.frames:
            imageio.mimsave(video_dir / f"ep{ep}.mp4", env.frames, fps=fps)

    return {
        "success_rate": float(np.mean(successes)),
        "grasp_rate": float(np.mean(grasps)),
        "avg_env_steps": float(np.mean(env_steps)),
    }


def log_metrics(
    writer: SummaryWriter,
    wandb_run: Any,
    metrics: dict[str, float],
    step: int,
) -> None:
    """Log scalar metrics to TensorBoard and optionally W&B."""
    for key, val in metrics.items():
        writer.add_scalar(key, val, step)
    if wandb_run is not None:
        wandb_run.log(metrics, step=step)


def main() -> None:
    """Run baseline evaluation, initial rollouts, and online DSRL-SAC training."""
    args = build_parser().parse_args()
    cfg = resolve_config(args)

    tasks = load_tasks(args.tasks_file)
    if args.task not in tasks:
        raise SystemExit(
            f"Unknown task {args.task!r}; {args.tasks_file} defines {sorted(tasks)}"
        )
    spec = tasks[args.task]
    prepared = prepare_task(spec)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.out / f"{timestamp}_{args.task}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if prepared.bddl_text is not None:
        bddl_path = run_dir / "task.bddl"
        bddl_path.write_text(prepared.bddl_text)
        bddl_file = str(bddl_path.resolve())
    else:
        bddl_file = None

    set_seed(cfg.train.seed)
    policy, preprocessor, postprocessor = load_policy(
        args.checkpoint, cfg.env.n_action_steps, cfg.train.device
    )
    cfg.env.chunk_size = int(policy.config.chunk_size)
    cfg.env.max_action_dim = int(policy.config.max_action_dim)
    cfg.env.n_action_steps = int(policy.config.n_action_steps)
    cfg.action_dim = latent_noise_dim(
        cfg.env.noise_mode,
        max_action_dim=cfg.env.max_action_dim,
        action_dim=cfg.env.action_dim,
        n_action_steps=cfg.env.n_action_steps,
    )
    cfg.save_yaml(run_dir / "config.yaml")

    max_steps = cfg.env.max_steps or TASK_SUITE_MAX_STEPS.get(prepared.suite, 500)
    criteria = PlaceCriteria(surface=prepared.surface)
    libero_env, env_cfg = make_libero_env(
        prepared, spec, bddl_file, max_steps, criteria
    )
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=env_cfg, policy_cfg=policy.config
    )
    policy.register_object(prepared.place_object)

    dsrl_env = DSRLLiberoEnv(
        libero_env,
        policy,
        (env_preprocessor, env_postprocessor, preprocessor, postprocessor),
        spec.language,
        cfg.env,
        max_steps=max_steps,
        control_freq=env_cfg.fps,
        verbose=False,
    )
    agent = DSRLSACAgent(cfg, device=cfg.train.device)
    buffer = ReplayBuffer(cfg.train.buffer_size, cfg.obs_dim, cfg.action_dim)

    writer = SummaryWriter(log_dir=str(run_dir / "tb"))
    wandb_run = None
    if cfg.train.use_wandb:
        import wandb

        wandb_run = wandb.init(
            project=cfg.train.wandb_project,
            name=f"{timestamp}_{args.task}",
            config=cfg.to_dict(),
        )

    eval_history: list[dict[str, Any]] = []
    best_eval_success = -1.0
    total_chunks = 0
    total_env_steps = 0

    try:
        print(
            f"=== DSRL-SAC on {args.task} | guidance_scale={cfg.env.guidance_scale} | "
            f"noise_mode={cfg.env.noise_mode} (D_w={cfg.action_dim}) | steer_mode={cfg.env.steer_mode} ==="
        )
        baseline = evaluate_policy(
            dsrl_env,
            None,
            n_episodes=cfg.train.eval_episodes,
            base_seed=cfg.train.eval_seed,
            fps=env_cfg.fps,
            video_dir=run_dir / "videos" / "baseline"
            if cfg.train.save_eval_video
            else None,
        )
        print(
            f"[baseline] success={baseline['success_rate']:.0%} "
            f"grasp={baseline['grasp_rate']:.0%} steps={baseline['avg_env_steps']:.1f}"
        )
        log_metrics(
            writer,
            wandb_run,
            {
                "eval/baseline_success_rate": baseline["success_rate"],
                "eval/baseline_grasp_rate": baseline["grasp_rate"],
            },
            0,
        )

        # Initial random latent rollouts to populate the replay buffer.
        for ep in range(cfg.train.init_rollout_episodes):
            obs, reset_info = dsrl_env.reset(seed=cfg.train.seed + ep)
            done = bool(reset_info.get("pre_grasp_failed", False))
            ep_success = False
            ep_steps = int(reset_info.get("env_steps", 0))
            while not done:
                next_obs, reward, terminated, truncated, info, w_unit = (
                    dsrl_env.step_random_latent()
                )
                buffer.add(obs, w_unit, reward, next_obs, terminated)
                obs = next_obs
                done = terminated or truncated
                total_chunks += 1
                ep_success = bool(info.get("success", False))
                ep_steps = int(info.get("env_steps", ep_steps))
            total_env_steps += ep_steps
            print(
                f"[init {ep + 1}/{cfg.train.init_rollout_episodes}] "
                f"success={ep_success} steps={ep_steps} buffer={len(buffer)}"
            )

        # Online DSRL-SAC training loop.
        for ep in range(1, cfg.train.total_episodes + 1):
            ep_seed = cfg.train.seed + cfg.train.init_rollout_episodes + ep - 1
            obs, reset_info = dsrl_env.reset(seed=ep_seed)
            done = bool(reset_info.get("pre_grasp_failed", False))
            ep_return = 0.0
            ep_success = False
            ep_grasped = bool(reset_info.get("grasped", False))
            ep_steps = int(reset_info.get("env_steps", 0))
            ep_sac_metrics: list[dict[str, float]] = []

            while not done:
                w_unit = agent.select_action(obs, deterministic=False)
                next_obs, reward, terminated, truncated, info = dsrl_env.step(w_unit)
                buffer.add(obs, w_unit, reward, next_obs, terminated)
                obs = next_obs
                done = terminated or truncated
                ep_return += reward
                total_chunks += 1
                ep_success = bool(info.get("success", False))
                ep_grasped = ep_grasped or (info.get("first_grasp_step") is not None)
                ep_steps = int(info.get("env_steps", ep_steps))

                if (
                    len(buffer) >= cfg.train.learning_starts
                    and total_chunks % cfg.train.train_freq == 0
                ):
                    sac_stats = agent.update(buffer, cfg.train.utd)
                    if sac_stats:
                        ep_sac_metrics.append(sac_stats)

            total_env_steps += ep_steps
            train_log: dict[str, float] = {
                "train/episode_success": 1.0 if ep_success else 0.0,
                "train/episode_grasped": 1.0 if ep_grasped else 0.0,
                "train/episode_return": ep_return,
                "train/episode_env_steps": float(ep_steps),
                "train/buffer_size": float(len(buffer)),
                "train/total_env_steps": float(total_env_steps),
            }
            if ep_sac_metrics:
                for key in ep_sac_metrics[0]:
                    train_log[f"train/{key}"] = float(
                        np.mean([m[key] for m in ep_sac_metrics])
                    )
            log_metrics(writer, wandb_run, train_log, ep)

            q_str = (
                f" q={train_log['train/q_mean']:.3f} alpha={train_log['train/alpha']:.3f}"
                if "train/q_mean" in train_log
                else ""
            )
            print(
                f"[ep {ep}/{cfg.train.total_episodes}] success={ep_success} "
                f"grasped={ep_grasped} steps={ep_steps} buf={len(buffer)}{q_str}"
            )

            if cfg.train.eval_every > 0 and ep % cfg.train.eval_every == 0:
                eval_stats = evaluate_policy(
                    dsrl_env,
                    agent,
                    n_episodes=cfg.train.eval_episodes,
                    base_seed=cfg.train.eval_seed,
                    fps=env_cfg.fps,
                    video_dir=run_dir / "videos" / f"ep_{ep:04d}"
                    if cfg.train.save_eval_video
                    else None,
                    deterministic=True,
                )
                log_metrics(
                    writer,
                    wandb_run,
                    {f"eval/{k}": v for k, v in eval_stats.items()},
                    ep,
                )
                record = {
                    "episode": ep,
                    "total_chunks": total_chunks,
                    "total_env_steps": total_env_steps,
                    **eval_stats,
                }
                eval_history.append(record)
                (run_dir / "eval_history.json").write_text(
                    json.dumps(eval_history, indent=2)
                )
                print(
                    f"  [eval ep {ep}] success={eval_stats['success_rate']:.0%} "
                    f"grasp={eval_stats['grasp_rate']:.0%} steps={eval_stats['avg_env_steps']:.1f}"
                )
                if eval_stats["success_rate"] >= best_eval_success:
                    best_eval_success = eval_stats["success_rate"]
                    agent.save(run_dir / "dsrl_best.pt")

            if cfg.train.save_every > 0 and ep % cfg.train.save_every == 0:
                agent.save(run_dir / "dsrl_latest.pt")

        agent.save(run_dir / "dsrl_final.pt")
        print(f"Training complete. Artifacts saved to {run_dir}")
    finally:
        dsrl_env.close()
        writer.close()
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
