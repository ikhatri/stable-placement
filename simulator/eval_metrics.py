"""Compute rollout evaluation metrics from trajectory ``.npz`` files.

Usage:
    uv run python simulator/eval_metrics.py outputs/libero/<run>/<task>/ep*.npz
    uv run python simulator/eval_metrics.py outputs/libero/<run>/<task>/
    uv run python simulator/eval_metrics.py outputs/libero/<run>/<task>/ --per-episode --json metrics.json
    uv run python simulator/eval_metrics.py outputs/libero/<run>/<task>/ --surface-margin 0
        (re-judge success offline with a different goal-footprint margin)
    uv run python simulator/eval_metrics.py outputs/libero/<run>/<task>/ --xy-check support
        (re-judge offline: the object may hang over the goal's edge if it rests on it)
    uv run python simulator/eval_metrics.py outputs/libero/<run>/<task>/ --max-tilt-change 30
        (also fail rollouts whose object tipped over after the release)
    uv run python simulator/eval_metrics.py outputs/libero/<run>/<task>/ --stable-seconds 0.5
        (wait 1.5 s after the release, then judge the last 0.5 s)

Given multiple ``.npz`` files (e.g. 10 rollouts of a task, with or without guidance), computes:
1. Stability score: mean of the last frame's stability score across rollouts.
2. Orientation change: mean 3D geodesic rotation angle (deg) from the initial object pose
   (frame 0) to the final pose (last frame).
3. Latency: mean inference latency (ms per action-chunk call) averaged over rollouts.
4. Success rate: fraction of successful rollouts.
5. Post-release settling angle: mean absolute change in object tilt w.r.t. world ``+z`` (deg)
   from the release frame to the post-release settled frame (averaged over rollouts that
   released the object).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from dltype import FloatTensor, dltyped

_SIMULATOR_DIR = Path(__file__).resolve().parent
if str(_SIMULATOR_DIR) not in sys.path:
    sys.path.insert(0, str(_SIMULATOR_DIR))

from load_trajectory import load_trajectory


@dataclass(frozen=True)
class EpisodeMetrics:
    """Per-rollout metrics extracted from a single trajectory ``.npz`` file."""

    path: str
    task: str | None
    episode: int | None
    guidance_scale: float | None
    success: bool
    last_stability_score: float
    orientation_change_deg: float
    mean_latency_ms: float
    post_release_settling_angle_deg: float | None


@dataclass(frozen=True)
class AggregateMetrics:
    """Aggregated metrics across a collection of rollouts."""

    n_rollouts: int
    n_released: int
    stability_score_mean: float
    stability_score_std: float
    orientation_change_deg_mean: float
    orientation_change_deg_std: float
    latency_ms_mean: float
    latency_ms_std: float
    success_rate: float
    post_release_settling_angle_deg_mean: float | None
    post_release_settling_angle_deg_std: float | None


@dltyped()
def rotation_angle_deg(
    r_init: Annotated[np.ndarray, FloatTensor["3 3"]],
    r_final: Annotated[np.ndarray, FloatTensor["3 3"]],
) -> float:
    """Return the geodesic 3D rotation angle in degrees between ``r_init`` and ``r_final``."""
    r_rel = r_final @ r_init.T
    cos_theta = float(np.clip((np.trace(r_rel) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def compute_episode_metrics(
    path: Path,
    surface_margin: float | None = None,
    surface_z_tol: float = 0.01,
    xy_check: str = "center",
    max_tilt_change_deg: float | None = None,
    stable_seconds: float | None = None,
) -> EpisodeMetrics:
    """Load one trajectory ``.npz`` file and compute its per-rollout metrics.

    Args:
        path: Path to an ``ep<k>.npz`` file recorded by ``libero_simulator.py --save-traj``.
        surface_margin: If given, success is re-judged offline with this goal-footprint inset (m)
            (:func:`load_trajectory.rejudge_on_surface`); ``None`` uses the recorded flags.
        surface_z_tol: When re-judging: tolerance (m) between the object's lowest point and the
            goal's surface height.
        xy_check: ``"center"`` (object centre over the goal) or ``"support"`` (any supporting point
            over the goal, so it may hang over the edge; re-judges even without ``surface_margin``).
        max_tilt_change_deg: If given, success also requires the object's tilt to change by less
            than this many degrees from the release to the end of the settling (no tip-over).
        stable_seconds: If given, judge success over only the last this-many seconds of the
            settling instead of the recorded window (e.g. 0.5: wait 1.5 s, judge 0.5 s).

    Returns:
        :class:`EpisodeMetrics` for the rollout.
    """
    traj = load_trajectory(
        path,
        surface_margin,
        surface_z_tol,
        xy_check,
        max_tilt_change_deg=max_tilt_change_deg,
        stable_seconds=stable_seconds,
    )
    meta: dict[str, Any] = traj["meta"]

    # 1. Stability score of the last frame.
    last_stab_score = float(traj["stab_score"][-1])

    # 2. 3D orientation change from initial pose (frame 0) to final pose (last frame).
    r_init = np.asarray(traj["obj_T"][0, :3, :3], dtype=np.float64)
    r_final = np.asarray(traj["obj_T"][-1, :3, :3], dtype=np.float64)
    ori_change_deg = rotation_angle_deg(r_init, r_final)

    # 3. Mean inference latency (ms) across all policy chunk calls in this rollout.
    latencies = np.asarray(traj["call_latency_ms"], dtype=np.float64)
    mean_latency_ms = float(np.mean(latencies)) if latencies.size > 0 else float("nan")

    # 4. Episode success.
    success = bool(traj["success"])

    # 5. Post-release settling angle: |tilt_after_settle - tilt_at_release| w.r.t. world +z.
    tilt_at_release = meta.get("tilt_at_release_deg")
    final_tilt = meta.get("final_tilt_deg")
    release_step = meta.get("release_step")
    if tilt_at_release is None and release_step is not None:
        tilt_at_release = float(traj["obj_tilt_deg"][release_step])
    if final_tilt is None and release_step is not None:
        settle_steps = meta.get("settle_steps")
        final_idx = (
            min(release_step + settle_steps, len(traj["obj_tilt_deg"]) - 1)
            if settle_steps is not None
            else len(traj["obj_tilt_deg"]) - 1
        )
        final_tilt = float(traj["obj_tilt_deg"][final_idx])

    settling_angle_deg: float | None = None
    if tilt_at_release is not None and final_tilt is not None:
        settling_angle_deg = abs(float(final_tilt) - float(tilt_at_release))

    return EpisodeMetrics(
        path=str(path),
        task=meta.get("task"),
        episode=meta.get("episode"),
        guidance_scale=meta.get("guidance_scale"),
        success=success,
        last_stability_score=last_stab_score,
        orientation_change_deg=ori_change_deg,
        mean_latency_ms=mean_latency_ms,
        post_release_settling_angle_deg=settling_angle_deg,
    )


def aggregate_metrics(episodes: list[EpisodeMetrics]) -> AggregateMetrics:
    """Aggregate per-rollout metrics across a list of episodes.

    Args:
        episodes: Non-empty list of :class:`EpisodeMetrics`.

    Returns:
        :class:`AggregateMetrics` with means, standard deviations, and success rate.
    """
    if not episodes:
        raise ValueError("No trajectory files provided")

    stab_scores = np.array([e.last_stability_score for e in episodes], dtype=np.float64)
    ori_changes = np.array(
        [e.orientation_change_deg for e in episodes], dtype=np.float64
    )
    latencies = np.array([e.mean_latency_ms for e in episodes], dtype=np.float64)
    successes = np.array([e.success for e in episodes], dtype=np.float64)
    settling_angles = np.array(
        [
            e.post_release_settling_angle_deg
            for e in episodes
            if e.post_release_settling_angle_deg is not None
        ],
        dtype=np.float64,
    )

    return AggregateMetrics(
        n_rollouts=len(episodes),
        n_released=int(settling_angles.size),
        stability_score_mean=float(np.mean(stab_scores)),
        stability_score_std=float(np.std(stab_scores)),
        orientation_change_deg_mean=float(np.mean(ori_changes)),
        orientation_change_deg_std=float(np.std(ori_changes)),
        latency_ms_mean=float(np.nanmean(latencies)),
        latency_ms_std=float(np.nanstd(latencies)),
        success_rate=float(np.mean(successes)),
        post_release_settling_angle_deg_mean=(
            float(np.mean(settling_angles)) if settling_angles.size > 0 else None
        ),
        post_release_settling_angle_deg_std=(
            float(np.std(settling_angles)) if settling_angles.size > 0 else None
        ),
    )


def resolve_npz_paths(inputs: list[Path]) -> list[Path]:
    """Expand any directories in ``inputs`` into sorted ``*.npz`` files."""
    paths: list[Path] = []
    for item in inputs:
        if item.is_dir():
            found = sorted(item.glob("*.npz"))
            if not found:
                raise FileNotFoundError(f"No .npz files found in directory {item}")
            paths.extend(found)
        elif item.is_file():
            paths.append(item)
        else:
            raise FileNotFoundError(f"Path not found: {item}")
    return paths


def format_report(
    agg: AggregateMetrics, episodes: list[EpisodeMetrics], per_episode: bool
) -> str:
    """Format the computed metrics as a human-readable summary string."""
    lines = [
        f"Rollouts evaluated: {agg.n_rollouts} (released: {agg.n_released}/{agg.n_rollouts})",
        f"  1. Stability score (last frame):        {agg.stability_score_mean:.4f} ± {agg.stability_score_std:.4f}",
        f"  2. Orientation change (init -> final):  {agg.orientation_change_deg_mean:.2f}° ± {agg.orientation_change_deg_std:.2f}°",
        f"  3. Average latency:                     {agg.latency_ms_mean:.2f} ms ± {agg.latency_ms_std:.2f} ms",
        f"  4. Success rate:                        {agg.success_rate:.1%} ({round(agg.success_rate * agg.n_rollouts)}/{agg.n_rollouts})",
    ]
    if agg.post_release_settling_angle_deg_mean is not None:
        lines.append(
            f"  5. Post-release settling angle (+z):    "
            f"{agg.post_release_settling_angle_deg_mean:.2f}° ± {agg.post_release_settling_angle_deg_std:.2f}° "
            f"(n={agg.n_released})"
        )
    else:
        lines.append(
            "  5. Post-release settling angle (+z):    N/A (no rollouts released)"
        )

    if per_episode:
        lines.append("")
        lines.append("Per-rollout breakdown:")
        lines.append(
            f"  {'File':<28s} {'Succ':>5s} {'Stab':>8s} {'dOri(deg)':>10s} {'Lat(ms)':>9s} {'Settle(deg)':>12s}"
        )
        for ep in episodes:
            settle_str = (
                f"{ep.post_release_settling_angle_deg:12.2f}"
                if ep.post_release_settling_angle_deg is not None
                else f"{'N/A':>12s}"
            )
            lines.append(
                f"  {Path(ep.path).name:<28s} "
                f"{'YES' if ep.success else 'no':>5s} "
                f"{ep.last_stability_score:8.4f} "
                f"{ep.orientation_change_deg:10.2f} "
                f"{ep.mean_latency_ms:9.2f} "
                f"{settle_str}"
            )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Paths to .npz trajectory files or directories containing .npz files.",
    )
    parser.add_argument(
        "--per-episode",
        action="store_true",
        help="Print a per-rollout metrics table in addition to the summary.",
    )
    parser.add_argument(
        "--surface-margin",
        type=float,
        default=None,
        help="Re-judge success offline with this inset (m) of the goal's xy footprint the object's "
        "centre must lie in (0: anywhere over it; negative: grow it). Default: recorded flags.",
    )
    parser.add_argument(
        "--surface-z-tol",
        type=float,
        default=0.01,
        help="With --surface-margin: max distance (m) of the object's lowest point from the "
        "goal's surface height.",
    )
    parser.add_argument(
        "--xy-check",
        choices=("center", "support"),
        default="center",
        help="Re-judge which part of the object must be over the goal: its centre, or any of its "
        "supporting (lowest) points, so it may hang over the edge. 'support' re-judges offline "
        "even without --surface-margin (then 0).",
    )
    parser.add_argument(
        "--max-tilt-change",
        type=float,
        default=None,
        help="No tip-over: success also requires the object's tilt from upright to change by less "
        "than this many degrees between the release and the end of the settling (e.g. 30).",
    )
    parser.add_argument(
        "--stable-seconds",
        type=float,
        default=None,
        help="Judge success over only the last this-many seconds of the 2 s settling after the "
        "release (e.g. 0.5: wait 1.5 s, then judge 0.5 s). Default: the recorded window (1 s).",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        type=Path,
        default=None,
        help="Optional path to write aggregate and per-episode metrics as JSON.",
    )
    return parser


def main() -> None:
    """Parse arguments, compute metrics over all provided ``.npz`` files, and print/save them."""
    args = build_parser().parse_args()
    paths = resolve_npz_paths(args.inputs)
    episodes = [
        compute_episode_metrics(
            p,
            args.surface_margin,
            args.surface_z_tol,
            args.xy_check,
            args.max_tilt_change,
            args.stable_seconds,
        )
        for p in paths
    ]
    agg = aggregate_metrics(episodes)
    print(format_report(agg, episodes, per_episode=args.per_episode))

    if args.json_out is not None:
        payload = {
            "aggregate": asdict(agg),
            "episodes": [asdict(e) for e in episodes],
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2))
        print(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
