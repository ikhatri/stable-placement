"""Time the π0.5 diffusion policy on a captured real observation.

Two modes:

* ``--capture PATH``: build the task environment, policy, and observation pipelines, reset the
  simulator once, and save the post-settle observation batch (images, states, mesh, object pose)
  to ``PATH``. The capture is self-contained: nothing in it refers to the live simulator, so the
  benchmark can later be run standalone on a clean machine.
* ``--batch-file PATH``: load the capture and time the diffusion pass (``predict_action_chunk``)
  unguided and with the stability guidance re-attached.

Typical usage::

    uv run python scripts/inference_benchmark.py --capture data/inference_batch.pt \\
        --task snowman
    uv run python scripts/inference_benchmark.py \\
        --batch-file data/inference_batch.pt --iterations 50

Note: if the GPU is shared with another run (e.g. training), the timed numbers will be
inflated. A clean measurement should be run when the GPU is idle.

By default TF32 and torch.compile of the inference path are enabled (see
``load_policy``); pass ``--no-tf32`` / ``--no-compile`` for the stock eager baseline.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (_PROJECT_ROOT, _PROJECT_ROOT / "simulator"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from policy.pi05_stable import (
    Guidance,
    make_stability_guidance_cost,
    make_unnorm,
    read_obj_rot,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="lerobot/pi05_libero_finetuned")
    parser.add_argument("--tasks-file", type=Path, default=None)
    parser.add_argument("--task", default=None, help="task name (capture mode)")
    parser.add_argument(
        "--capture",
        type=Path,
        default=None,
        help="capture mode: save the observation batch to this path",
    )
    parser.add_argument(
        "--batch-file", type=Path, default=Path("data/inference_batch.pt")
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n-action-steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument(
        "--skip-guided",
        action="store_true",
        help="only time the unguided diffusion pass",
    )
    parser.add_argument(
        "--no-tf32",
        action="store_true",
        help="disable TF32 matmul/conv and cuDNN autotune",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="disable torch.compile of the policy inference path (eager baseline)",
    )
    parser.add_argument(
        "--compile-mode",
        default="default",
        help="torch.compile mode when enabled (e.g. default, max-autotune)",
    )
    return parser


def capture(args: argparse.Namespace, device: str) -> dict[str, Any]:
    """Build env + policy, reset once, and return the capture payload."""
    from lerobot.envs import make_env_pre_post_processors
    from lerobot.envs.utils import prepare_canonical_observation
    from lerobot.sim.integrations.libero import canonical_observation
    from libero_place_criteria import PlaceCriteria
    from libero_simulator import load_policy, make_libero_env
    from libero_tasks import load_tasks, prepare_task

    tasks = load_tasks(args.tasks_file or Path("simulator/libero_bddl/our_tasks.yaml"))
    spec = tasks[args.task]
    if args.task is None or spec is None:
        raise SystemExit(f"Unknown task {args.task!r}")
    prepared = prepare_task(spec)

    policy, preprocessor, _ = load_policy(
        args.checkpoint,
        args.n_action_steps,
        device,
        tf32=not args.no_tf32,
        compile_model=not args.no_compile,
        compile_mode=args.compile_mode,
    )
    criteria = PlaceCriteria(surface=prepared.surface)
    bddl_file = None
    if prepared.bddl_text is not None:
        bddl_path = Path(f"/tmp/inference_bench_{args.task}.bddl")
        bddl_path.write_text(prepared.bddl_text)
        bddl_file = str(bddl_path.resolve())
    libero_env, env_cfg = make_libero_env(prepared, spec, bddl_file, 100, criteria)
    env_preprocessor, _ = make_env_pre_post_processors(
        env_cfg=env_cfg, policy_cfg=policy.config
    )
    policy.register_object(prepared.place_object)

    policy.reset()
    raw_obs, _ = libero_env.reset(seed=args.seed)
    policy.load_mesh(libero_env)

    batch = canonical_observation(raw_obs)
    batch = prepare_canonical_observation(
        {key: value[None] for key, value in batch.items()}
    )
    batch["task"] = [spec.language]
    env_batch = env_preprocessor(batch)
    policy_batch = preprocessor(env_batch)

    mesh_vertices = np.asarray(policy.mesh.vertices).copy()
    mesh_faces = np.asarray(policy.mesh.faces).copy()
    R_cur = read_obj_rot(libero_env.sim_env, policy.obj_body_id)

    return {
        "batch": policy_batch,
        "mesh_vertices": mesh_vertices,
        "mesh_faces": mesh_faces,
        "R_cur": R_cur.astype(np.float32),
        "device": device,
        "task": args.task,
        "n_action_steps": args.n_action_steps,
        "guidance_scale": 3.0,
        "checkpoint": args.checkpoint,
    }


def time_calls(fn, n: int, warmup: int) -> list[float]:
    """Time ``fn()`` ``n`` times after ``warmup`` warm-up calls, with explicit sync."""
    times = []
    for i in range(warmup + n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000.0)
    return times


def stats(times: list[float]) -> dict[str, float]:
    if not times:
        return {}
    ordered = sorted(times)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
    return {
        "median": ordered[len(ordered) // 2],
        "mean": sum(times) / len(times),
        "p95": p95,
        "min": ordered[0],
        "max": ordered[-1],
    }


def format_stats(label: str, s: dict[str, float]) -> str:
    if not s:
        return f"  {label}: (no data)"
    return (
        f"  {label}: median={s['median']:.1f} ms  mean={s['mean']:.1f} ms  "
        f"p95={s['p95']:.1f} ms  min={s['min']:.1f} ms  max={s['max']:.1f} ms"
    )


def main() -> None:
    args = build_parser().parse_args()
    path = Path(args.capture) if args.capture else args.batch_file

    if args.capture is not None:
        if args.task is None:
            raise SystemExit("--task is required in capture mode")
        payload = capture(args, args.device)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)
        print(f"Captured one rollout observation into {path}")
        print(
            "(the batch is the post-settle observation; re-running the benchmark replays the"
        )
        print("unguided policy path on the same batch)")
        return

    from libero_simulator import load_policy

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("device") is None:
        payload["device"] = args.device
    device = args.device

    policy, _, postprocessor = load_policy(
        payload["checkpoint"],
        int(payload["n_action_steps"]),
        device,
        tf32=not args.no_tf32,
        compile_model=not args.no_compile,
        compile_mode=args.compile_mode,
    )
    policy.reset()

    batch = payload["batch"]
    for k, v in batch.items():
        if torch.is_tensor(v):
            batch[k] = v.to(device)

    print("\n=== π0.5 inference benchmark")
    print(f"  device:          {device}")
    print(f"  checkpoint:      {payload['checkpoint']}")
    print(f"  capture:         {path}")
    print(f"  batch task:      {payload.get('task')}")
    print(f"  warmup / iters:  {args.warmup} / {args.iterations}")
    print(
        f"  tf32 / compile:  {not args.no_tf32} / {not args.no_compile}"
        f" (mode={args.compile_mode})"
    )

    unguided_times = time_calls(
        lambda: policy.predict_action_chunk(batch, noise=None),
        args.iterations,
        args.warmup,
    )
    print("\nUnguided diffusion pass (predict_action_chunk, guidance off):")
    print(format_stats("latency", stats(unguided_times)))

    if args.skip_guided:
        return

    from resting_rigid_bodies_torch import StabilityGuidance

    t0 = time.perf_counter()
    sg = StabilityGuidance(
        vertices=payload["mesh_vertices"],
        faces=payload["mesh_faces"],
        down=(0.0, 0.0, -1.0),
    )
    build_s = time.perf_counter() - t0

    unnorm = make_unnorm(postprocessor)
    R_cur = torch.as_tensor(payload["R_cur"], dtype=torch.float32).to(device)
    cost_fn = make_stability_guidance_cost(
        sg, R_cur, unnorm, int(payload["n_action_steps"])
    )
    guidance_scale = float(payload.get("guidance_scale", 3.0))
    policy.set_guidance(Guidance(cost_fn=cost_fn, scale=guidance_scale))

    policy.model.denoise_log = []
    guided_times = time_calls(
        lambda: policy.predict_action_chunk(batch, noise=None),
        args.iterations,
        args.warmup,
    )
    print("\nGuided diffusion pass (stability guidance attached):")
    print(format_stats("latency", stats(guided_times)))
    guidance_ms = (
        float(np.mean([r.guidance_ms for r in policy.model.denoise_log]))
        if policy.model.denoise_log
        else 0.0
    )
    print(f"  stability guidance built once: {build_s:.1f} s")
    print(f"  mean guidance ms per denoise step: {guidance_ms:.1f} ms")


if __name__ == "__main__":
    main()
