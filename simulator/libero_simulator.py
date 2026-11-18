"""Roll out pi0.5 on the tasks defined in ``simulator/libero_bddl/tasks.yaml``.

    MUJOCO_GL=egl uv run python simulator/libero_simulator.py                         # every task
    MUJOCO_GL=egl uv run python simulator/libero_simulator.py mug_lying icosahedron   # some tasks
    MUJOCO_GL=egl uv run python simulator/libero_simulator.py --list-suite libero_goal

Tasks are stock LIBERO scenes (optionally with the manipulated object swapped for another LIBERO
object or a mesh from ``simulator/meshes/``) or scenes of our own from ``libero_bddl/scenes/``, each
with its own instruction. Success is the place check of :mod:`libero_place_criteria`: the object
rests on its surface, released, at rest (and upright if required) for 0.5 s.

The rollout loop mirrors ``rollout()`` in ``lerobot/scripts/lerobot_eval.py`` (same env settings,
observation conversion and processors), except that the instruction given to the policy is ours.
The policy is loaded once for all tasks. Each run writes ``<--out>/<timestamp>/<task>/`` (``ep<k>.mp4``,
``summary.json``, ``task.bddl``) and ``<--out>/<timestamp>/results.json``.
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

import gymnasium as gym
import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from dltype import FloatTensor, dltyped
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs import make_env_pre_post_processors
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.utils import prepare_canonical_observation
from lerobot.policies import PreTrainedPolicy, make_policy, make_pre_post_processors
from lerobot.processor import (
    bind_relative_anchor,
    policy_output_to_transition,
    transition_to_policy_action,
)
from lerobot.sim.integrations.libero import (
    TASK_SUITE_MAX_STEPS,
    LiberoEnv,
    canonical_observation,
    get_libero_dummy_action,
)
from lerobot.utils.constants import ACTION
from lerobot.utils.random_utils import set_seed

# Make sure both the simulator package and the project root are importable when this file is
# executed as a script (``python simulator/libero_simulator.py``).
_SIMULATOR_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SIMULATOR_DIR.parent
for _path in (_SIMULATOR_DIR, _PROJECT_ROOT):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)
from libero_place_criteria import (
    PlaceChecker,
    PlaceCriteria,
    collision_points,
    subtree_bodies,
)
from libero_tasks import (
    TASKS_FILE,
    PreparedTask,
    TaskSpec,
    get_suite,
    list_suite,
    load_tasks,
    prepare_task,
)

from policy.pi05_stable import CustomPI05Policy, object_mesh, read_eef_rot, read_obj_rot, make_orientation_cost, make_stability_guidance_cost, Guidance, make_unnorm
from scipy.spatial.transform import Rotation as Rot

def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the ``wxyz`` quaternion product ``a * b`` (``b`` applied first)."""
    out = np.zeros(4)
    mujoco.mju_mulQuat(
        out, np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    )
    return out


def _quat_to_mat(quat: np.ndarray) -> np.ndarray:
    """Return the 3x3 rotation matrix of a ``wxyz`` quaternion."""
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, np.asarray(quat, dtype=np.float64))
    return mat.reshape(3, 3)


class CustomLiberoEnv(LiberoEnv):
    """LeRobot's ``LiberoEnv`` with our own task file, instruction, start pose and success check.

    ``LiberoEnv`` builds its simulator lazily on the first ``reset()`` from ``self._task_bddl_file``,
    so overriding it in ``__init__`` makes the env load our task while keeping every other setting
    (cameras, control mode, observation format, episode limit) identical to ``lerobot-eval``.

    On top of that the env

    * starts ``place_object`` in ``initial_pose`` (``"upright"`` as LIBERO places it, or ``"lying"``:
      rotated 90 degrees about world x and lowered onto the table),
    * reports ``info["is_success"]`` only once the object is *placed*, as judged by
      ``libero_place_criteria.PlaceChecker``, keeping LIBERO's own goal check in
      ``info["bddl_success"]``, and
    * with ``multiccd=True`` (for meshes from ``simulator/meshes/``) enables MuJoCo's multi-point
      convex collision: by default a mesh gets one contact point per touching pair, so a
      polyhedron resting on a face wobbles forever and never counts as at rest.
    """

    def __init__(
        self,
        *,
        place_object: str,
        place_criteria: PlaceCriteria,
        bddl_file: str | None = None,
        instruction: str | None = None,
        initial_pose: str = "upright",
        multiccd: bool = False,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        if bddl_file is not None:
            self._task_bddl_file = bddl_file
        if instruction is not None:
            self.task_description = instruction
        self.place_object = place_object
        self.initial_pose = initial_pose
        self.multiccd = multiccd
        self.place_checker = PlaceChecker(place_object, place_criteria)

    @property
    def sim_env(self) -> Any:
        """The LIBERO problem env (``OffScreenRenderEnv`` wraps it)."""
        if self._env is None:
            raise RuntimeError("Reset the env first")
        return self._env.env

    def object_pose(self, instance: str) -> dict[str, list[float]]:
        """Return the world position and ``wxyz`` quaternion of an object's root body."""
        body_id = self.sim_env.obj_body_id[instance]
        return {
            "pos": self.sim_env.sim.data.body_xpos[body_id].tolist(),
            "quat_wxyz": self.sim_env.sim.data.body_xquat[body_id].tolist(),
        }

    def reset(self, seed: int | None = None, **kwargs: Any) -> tuple[dict, dict]:
        """Reset the episode, then set multiccd and the object's start pose before settling."""
        # Mirrors LiberoEnv.reset, plus the multiccd flag and the start pose.
        self._ensure_env()
        gym.Env.reset(self, seed=seed)
        self._env.seed(seed)
        raw_obs = self._env.reset()
        if self.init_states and self._init_states is not None:
            raw_obs = self._env.set_init_state(
                self._init_states[self.init_state_id % len(self._init_states)]
            )
            self.init_state_id += self._reset_stride
        if self.multiccd:
            # A hard reset rebuilds the MuJoCo model, so the flag is set again on every reset.
            self.sim_env.sim.model.opt.enableflags |= int(
                mujoco.mjtEnableBit.mjENBL_MULTICCD
            )
        self.place_checker.reset(up_axis=self._set_initial_pose())
        for _ in range(self.num_steps_wait):
            raw_obs, _, _, _ = self._env.step(get_libero_dummy_action())
        for robot in self._env.robots:
            robot.controller.use_delta = self.control_mode == "relative"
        return self._format_raw_obs(raw_obs), {"is_success": False}

    def step(
        self, action: np.ndarray
    ) -> tuple[dict, float, bool, bool, dict[str, Any]]:
        """Step the env, replacing LIBERO's success with the place check."""
        observation, reward, _, truncated, info = super().step(action)
        success, conditions = self.place_checker.update(self.sim_env)
        info.update(
            bddl_success=bool(info["is_success"]),  # LIBERO returns a numpy bool
            is_success=success,
            place_conditions=conditions,
        )
        # LIBERO's own `done` is its BDDL goal check (bddl_base_domain.step), so it must not end the
        # episode; only the place check does. The step limit is the rollout loop's.
        return observation, reward, success, truncated, info

    def _set_initial_pose(self) -> np.ndarray:
        """Lay the place object down if asked; return its up axis in its own body frame.

        The up axis is world z in the pose LIBERO placed the object in (upright).
        """
        sim_env = self.sim_env
        obj = sim_env.get_object(self.place_object)
        model = sim_env.sim.model
        joint = next(
            j
            for j in obj.joints
            if model.jnt_type[model.joint_name2id(j)] == mujoco.mjtJoint.mjJNT_FREE
        )
        qpos = np.array(sim_env.sim.data.get_joint_qpos(joint), dtype=np.float64)
        upright_quat = qpos[3:7]
        up_axis = _quat_to_mat(upright_quat).T @ np.array([0.0, 0.0, 1.0])
        if self.initial_pose == "upright":
            return up_axis

        obj_bodies = subtree_bodies(model, obj.root_body)
        table_z = collision_points(sim_env, obj_bodies)[:, 2].min()
        # quarter_turn_x = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])
        # qpos[3:7] = _quat_mul(quarter_turn_x, upright_quat)
        quarter_turn_y = np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0])   # wxyz, +90 deg about world y
        qpos[3:7] = _quat_mul(quarter_turn_y, upright_quat)
        sim_env.sim.data.set_joint_qpos(joint, qpos)
        sim_env.sim.forward()
        # Lower (or raise) the object so its lowest point rests 2 mm above the table.
        qpos[2] += table_z + 0.002 - collision_points(sim_env, obj_bodies)[:, 2].min()
        sim_env.sim.data.set_joint_qpos(joint, qpos)
        sim_env.sim.data.qvel[:] = 0.0
        sim_env.sim.forward()
        return up_axis


@dataclass
class EpisodeResult:
    """Outcome of one rollout.

    ``bddl_success`` is LIBERO's own goal check and ``place_conditions`` the place conditions, both
    at the last step.
    """

    episode: int
    seed: int
    success: bool
    steps: int
    video: str | None
    final_object_pose: dict[str, list[float]]
    bddl_success: bool
    place_conditions: dict[str, bool | float]


@dataclass
class TaskSummary:
    """Everything ``summary.json`` records about one task's episodes."""

    task: str
    spec: TaskSpec
    instruction: str
    original_instruction: str | None
    suite: str
    task_id: int
    bddl_file: str | None
    init_states: bool
    place_object: str
    mesh_scale: float | None
    place_criteria: PlaceCriteria
    checkpoint: str
    n_action_steps: int
    max_steps: int
    episodes: list[EpisodeResult] = field(default_factory=list)
    success_rate: float = 0.0


@dltyped()
def action_to_numpy(
    action: Annotated[torch.Tensor, FloatTensor["1 A"]],
) -> Annotated[np.ndarray, FloatTensor["A"]]:
    """Convert the policy's batched action (batch size 1) to the 1-D array ``LiberoEnv.step`` takes."""
    return action[0].to("cpu", torch.float32).numpy()


def load_policy(
    checkpoint: str,
    n_action_steps: int,
    device: str,
) -> tuple[CustomPI05Policy, Any, Any]:

    policy_cfg = PreTrainedConfig.from_pretrained(checkpoint)
    policy_cfg.pretrained_path = Path(checkpoint)
    policy_cfg.n_action_steps = n_action_steps
    policy_cfg.device = device
    policy_cfg.compile_model = False # make sure we don't skip guidance due to compilation

    policy = CustomPI05Policy.from_pretrained(checkpoint, config=policy_cfg)
    policy.to(device)
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=policy_cfg.pretrained_path,
        preprocessor_overrides={
            "device_processor": {"device": str(policy.config.device)},
            "rename_observations_processor": {"rename_map": {}},
        },
    )
    if bind_relative_anchor(policy, preprocessor) is not None:
        print("Relative actions enabled: chunk anchor held until the action queue drains")
    return policy, preprocessor, postprocessor


def make_libero_env(
    prepared: PreparedTask,
    spec: TaskSpec,
    bddl_file: str | None,
    max_steps: int,
    criteria: PlaceCriteria,
) -> tuple[CustomLiberoEnv, LiberoEnvConfig]:
    """Build the env of one task with the settings ``lerobot-eval`` uses for its suite."""
    env_cfg = LiberoEnvConfig(
        task=prepared.suite,
        task_ids=[prepared.task_id],
        init_states=prepared.init_states,
    )
    kwargs = env_cfg.sim_settings()["kwargs"]
    gym_kwargs = dict(kwargs["gym_kwargs"])
    gym_kwargs.pop("task_ids", None)
    env = CustomLiberoEnv(
        place_object=prepared.place_object,
        place_criteria=criteria,
        bddl_file=bddl_file,
        instruction=spec.language,
        initial_pose=spec.initial_pose,
        multiccd=spec.is_mesh,
        task_suite=get_suite(prepared.suite),
        task_id=prepared.task_id,
        task_suite_name=prepared.suite,
        camera_name=kwargs["camera_name"],
        init_states=prepared.init_states,
        episode_length=max_steps,
        episode_index=0,
        n_envs=1,
        control_mode=kwargs["control_mode"],
        camera_name_mapping=kwargs["camera_name_mapping"],
        **gym_kwargs,
    )
    return env, env_cfg


def run_episode(
    env: CustomLiberoEnv,
    policy: CustomPI05Policy,
    pipelines: tuple[Any, Any, Any, Any],
    instruction: str,
    seed: int,
    max_steps: int,
    guidance_scale: float
) -> tuple[bool, int, list[np.ndarray], dict[str, Any]]:
    """Roll out one episode; return (success, steps taken, rendered frames, last step's info).

    The episode ends at the first step the env reports success, as in ``lerobot-eval``.
    """
    env_preprocessor, env_postprocessor, preprocessor, postprocessor = pipelines
    observation, info = env.reset(seed=seed)
    policy.reset()
    
    # load the selected object's mesh from the env (also instantiates StabilityGuidance)
    policy.load_mesh(env)
    # pre-calculate robot finger ids for contact check
    policy.setup_contact_check(env)

    # make a function that does the same thing as the postprocessor
    # so our actions are in cartesian space
    unnorm = make_unnorm(postprocessor)

    frames = [env.render()]
    step = 0
    for step in range(1, max_steps + 1):
        # Same conversion as LocalVectorEnv + rollout(): canonical keys, batch of 1, tensors.
        batch = canonical_observation(observation)
        batch = prepare_canonical_observation(
            {key: value[None] for key, value in batch.items()}
        )
        batch["task"] = [instruction]
        batch = preprocessor(env_preprocessor(batch))


        grasped, _ = policy.grasp_contacts(env, min_force=0.1)
        if grasped:
            policy.set_guidance(None)

            # Example: EE Orientation Guidance
            # R_target = Rot.from_euler("xyz", [150, 0, 0], degrees=True).as_matrix()
            # R_cur = read_eef_rot(env.sim_env)
            # policy.set_guidance(Guidance(
            #     cost_fn=make_orientation_cost(unnorm, R_cur, R_target, policy.config.n_action_steps),
            #     scale=guidance_scale,
            # ))

            # Object Stability Guidance
            R_cur = read_obj_rot(env.sim_env, policy.obj_body_id)
            policy.set_guidance(Guidance(
                cost_fn=make_stability_guidance_cost(policy.stability_guidance, R_cur, unnorm, policy.config.n_action_steps),
                scale=guidance_scale,
            ))
        else:
            policy.set_guidance(None)

        with torch.no_grad():
            action = transition_to_policy_action(
                policy_output_to_transition(policy.select_action(batch))
            )
        action = env_postprocessor({ACTION: postprocessor(action)})[ACTION]
        observation, _, terminated, _, info = env.step(action_to_numpy(action))
        frames.append(env.render())
        if info["is_success"]:
            return True, step, frames, info
        if terminated:
            break
    return False, step, frames, info


def run_task(
    name: str,
    spec: TaskSpec,
    prepared: PreparedTask,
    policy: CustomPI05Policy,
    processors: tuple[Any, Any],
    args: argparse.Namespace,
    out_dir: Path,
) -> TaskSummary:
    """Run every episode of one task and write its videos, ``task.bddl`` and ``summary.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bddl_file = None
    if prepared.bddl_text is not None:
        bddl_path = out_dir / "task.bddl"
        bddl_path.write_text(prepared.bddl_text)
        bddl_file = str(bddl_path.resolve())
    max_steps = args.max_steps or TASK_SUITE_MAX_STEPS.get(prepared.suite, 500)
    criteria = PlaceCriteria(
        surface=prepared.surface, require_upright=spec.require_upright
    )
    env, env_cfg = make_libero_env(prepared, spec, bddl_file, max_steps, criteria)
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=env_cfg, policy_cfg=policy.config
    )
    pipelines = (env_preprocessor, env_postprocessor, *processors)

    summary = TaskSummary(
        task=name,
        spec=spec,
        instruction=spec.language,
        original_instruction=prepared.original_language,
        suite=prepared.suite,
        task_id=prepared.task_id,
        bddl_file=bddl_file,
        init_states=prepared.init_states,
        place_object=prepared.place_object,
        mesh_scale=prepared.mesh_scale,
        place_criteria=criteria,
        checkpoint=args.checkpoint,
        n_action_steps=args.n_action_steps,
        max_steps=max_steps,
    )

    # Tell the policy which object use for guidance
    policy.register_object(prepared.place_object)

    print(
        f"\n=== {name}: {spec.language!r} (place {prepared.place_object} on {prepared.surface})"
    )
    try:
        with torch.no_grad():
            for episode in range(args.n_episodes):
                seed = args.seed + episode
                success, steps, frames, info = run_episode(
                    env, policy, pipelines, spec.language, seed, max_steps, args.guidance_scale
                )
                video = None
                if not args.no_video:
                    video_path = out_dir / f"ep{episode}.mp4"
                    imageio.mimsave(video_path, frames, fps=env_cfg.fps)
                    video = str(video_path)
                result = EpisodeResult(
                    episode=episode,
                    seed=seed,
                    success=success,
                    steps=steps,
                    video=video,
                    final_object_pose=env.object_pose(prepared.place_object),
                    bddl_success=info.get("bddl_success", False),
                    place_conditions=info.get("place_conditions", {}),
                )
                summary.episodes.append(result)
                conditions = {
                    k: (round(v, 1) if isinstance(v, float) else v)
                    for k, v in result.place_conditions.items()
                }
                print(
                    f"episode {episode}: {'SUCCESS' if success else 'fail'} after {steps} steps | {conditions}"
                )
    finally:
        env.close()
    summary.success_rate = sum(e.success for e in summary.episodes) / max(
        len(summary.episodes), 1
    )
    (out_dir / "summary.json").write_text(json.dumps(asdict(summary), indent=2))
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "tasks", nargs="*", help="task names from the tasks file (default: all of them)"
    )
    parser.add_argument(
        "--tasks-file",
        type=Path,
        default=TASKS_FILE,
        help="YAML file defining the tasks",
    )
    parser.add_argument(
        "--list-suite",
        metavar="SUITE",
        help="print a stock suite's task ids and instructions, and exit",
    )
    parser.add_argument("--n-episodes", type=int, default=5, help="episodes per task")
    parser.add_argument(
        "--seed", type=int, default=1000, help="episode k uses seed + k"
    )
    parser.add_argument(
        "--max-steps", type=int, help="step limit (default: the suite's LeRobot limit)"
    )
    parser.add_argument("--checkpoint", default="lerobot/pi05_libero_finetuned")
    parser.add_argument("--guidance_scale", default=0, type=float)
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=10,
        help="actions executed per predicted chunk",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-video", action="store_true", help="skip writing MP4s")
    parser.add_argument("--out", type=Path, default=Path("outputs/libero"))
    return parser


def main() -> None:
    """Load the tasks file, the policy once, and run the selected tasks one after another."""
    args = build_parser().parse_args()
    if args.list_suite:
        for task_id, language in enumerate(list_suite(args.list_suite)):
            print(f"[{task_id}] {language}")
        return

    tasks = load_tasks(args.tasks_file)
    names = args.tasks or list(tasks)
    unknown = [name for name in names if name not in tasks]
    if unknown:
        raise SystemExit(
            f"Unknown tasks {unknown}; {args.tasks_file} defines {sorted(tasks)}"
        )

    run_dir = args.out / datetime.now().strftime("%Y%m%d-%H%M%S")
    set_seed(args.seed)
    policy, preprocessor, postprocessor = load_policy(
        args.checkpoint, args.n_action_steps, args.device
    )

    results = {}
    for name in names:
        prepared = prepare_task(tasks[name])
        summary = run_task(
            name,
            tasks[name],
            prepared,
            policy,
            (preprocessor, postprocessor),
            args,
            run_dir / name,
        )
        results[name] = {
            "success_rate": summary.success_rate,
            "n_episodes": len(summary.episodes),
        }
        (run_dir / "results.json").write_text(json.dumps(results, indent=2))

    print(f"\nResults ({run_dir}):")
    for name, result in results.items():
        print(
            f"  {name:28s} {result['success_rate']:5.0%}  ({result['n_episodes']} episodes)"
        )


if __name__ == "__main__":
    main()
