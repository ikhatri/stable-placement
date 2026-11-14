"""Roll out pi0.5 in LIBERO with custom instructions, custom meshes, or place-on-stove tasks.

Stock task with its own or a custom instruction:

    MUJOCO_GL=egl uv run python simulator/libero_simulator.py --suite libero_goal --task-id 8 \
        --instruction "put the bowl on the stove" --n-episodes 3

Custom mesh from simulator/meshes/ swapped into a scene (a new task; stock tasks are untouched):

    MUJOCO_GL=egl uv run python simulator/libero_simulator.py --mesh icosahedron.obj --scene plate_table

Place-on-stove task (success needs the object released, at rest and, for some tasks, upright):

    MUJOCO_GL=egl uv run python simulator/libero_simulator.py --place-task mug_lying

The loop mirrors ``rollout()`` in ``lerobot/scripts/lerobot_eval.py`` (same env settings,
observation conversion and processors), except that the instruction given to the policy is ours.
Each run writes ``ep<k>.mp4`` videos and a ``summary.json`` to ``<--out>/<run name>/<timestamp>/``.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from libero_objects import fit_mesh_scale, register_mesh_object
from libero_tasks import (
    PLACE_TASKS,
    SCENES,
    get_suite,
    get_task,
    list_tasks,
    make_place_bddl,
    manipulated_object,
    object_category,
    swap_instruction,
    swap_object_in_bddl,
)

DEFAULT_CHECKPOINT = "lerobot/pi05_libero_finetuned"
# Place tasks use the living-room table scene of libero_10 task 4; the env is built from that task
# (for its suite settings) and then loads the place task's own BDDL file.
PLACE_HOST_TASK = ("libero_10", 4)


@dataclass(frozen=True)
class PlaceCriteria:
    """When an object counts as placed on the target surface.

    Attributes:
        surface: Body whose collision geometry is the surface to place on: the stove's burner plate,
            so resting on its knob does not count.
        table: Name of the table body the object must not touch (part of the arena, not an object).
        require_upright: Whether the object must end upright.
        hold_steps: Consecutive control steps (20 Hz) all conditions must hold.
        max_linear_speed: Object speed below which it is at rest, in m/s.
        max_angular_speed: Object angular speed below which it is at rest, in rad/s.
        max_tilt_deg: Largest angle between the object's up axis and world z that counts as upright.
        surface_margin: Inset of the surface footprint the object's centre must lie in, in metres.
    """

    surface: str = "flat_stove_1_burner"
    table: str = "living_room_table"
    require_upright: bool = True
    hold_steps: int = 10
    max_linear_speed: float = 0.02
    max_angular_speed: float = 0.3
    max_tilt_deg: float = 15.0
    surface_margin: float = 0.01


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


def _subtree_bodies(model: Any, body_name: str) -> set[int]:
    """Return the ids of a body and all of its descendants."""
    root = model.body_name2id(body_name)
    bodies = {root}
    for body in range(
        root + 1, model.nbody
    ):  # MuJoCo numbers children after their parents
        if model.body_parentid[body] in bodies:
            bodies.add(body)
    return bodies


def _touching(sim_env: Any, bodies_a: set[int], bodies_b: set[int]) -> bool:
    """Return whether any geom of ``bodies_a`` is in contact with any geom of ``bodies_b``.

    Compares bodies rather than geom names, because some geoms (e.g. the arena's table) are unnamed.
    """
    model, data = sim_env.sim.model, sim_env.sim.data
    for contact in data.contact[: data.ncon]:
        body_1, body_2 = (
            model.geom_bodyid[contact.geom1],
            model.geom_bodyid[contact.geom2],
        )
        if (body_1 in bodies_a and body_2 in bodies_b) or (
            body_1 in bodies_b and body_2 in bodies_a
        ):
            return True
    return False


def _collision_points(sim_env: Any, bodies: set[int]) -> np.ndarray:
    """Return world-frame points bounding the collision geometry of ``bodies``, shape ``(N, 3)``.

    Mesh geoms contribute their vertices; other geoms the corners of their bounding box.
    """
    model, data = sim_env.sim.model, sim_env.sim.data
    corners = np.array(
        [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64
    )
    points = []
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] not in bodies:
            continue
        if model.geom_contype[geom] == 0 and model.geom_conaffinity[geom] == 0:
            continue
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            local = model.mesh_vert[start : start + count]
        else:
            local = model.geom_aabb[geom, :3] + corners * model.geom_aabb[geom, 3:]
        points.append(
            local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        )
    if not points:
        raise ValueError(f"Bodies {sorted(bodies)} have no collision geoms")
    return np.concatenate(points)


class CustomLiberoEnv(LiberoEnv):
    """LeRobot's ``LiberoEnv`` with a replaceable BDDL file and instruction, and place tasks.

    ``LiberoEnv`` builds its simulator lazily on the first ``reset()`` from ``self._task_bddl_file``,
    so overriding it in ``__init__`` makes the env load our task while keeping every other setting
    (cameras, control mode, observation format, episode limit) identical to ``lerobot-eval``.

    With ``place_object`` set, the env also:

    * starts that object ``initial_pose`` (``"upright"`` as LIBERO places it, or ``"lying"``: rotated
      90 degrees about world x and lowered onto the table), and
    * reports ``info["is_success"]`` only once the object is *placed* (see :class:`PlaceCriteria`),
      keeping LIBERO's own goal check in ``info["bddl_success"]``.

    With ``multiccd=True`` (used for meshes from ``simulator/meshes/``), MuJoCo's multi-point
    convex collision is enabled: by default a mesh gets one contact point per touching pair, so a
    polyhedron resting on a face wobbles forever and never counts as at rest.
    """

    def __init__(
        self,
        *,
        bddl_file: str | None = None,
        instruction: str | None = None,
        place_object: str | None = None,
        initial_pose: str = "upright",
        place_criteria: PlaceCriteria | None = None,
        multiccd: bool = False,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        if bddl_file is not None:
            self._task_bddl_file = bddl_file
        if instruction is not None:
            self.task_description = instruction
        if initial_pose not in ("upright", "lying"):
            raise ValueError(
                f"initial_pose must be 'upright' or 'lying', got {initial_pose!r}"
            )
        if (place_object is not None or multiccd) and self.init_states:
            raise ValueError(
                "Place tasks and custom meshes have no recorded initial states; "
                "build the env with init_states=False"
            )
        self.place_object = place_object
        self.multiccd = multiccd
        self.initial_pose = initial_pose
        self.place_criteria = place_criteria or PlaceCriteria()
        self._up_axis = np.array([0.0, 0.0, 1.0])
        self._place_streak = 0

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
        """Reset the episode; set multiccd and the place object's initial pose before settling."""
        if self.place_object is None and not self.multiccd:
            return super().reset(seed=seed, **kwargs)
        # Mirrors LiberoEnv.reset without recorded initial states, plus the two additions below.
        self._ensure_env()
        gym.Env.reset(self, seed=seed)
        self._env.seed(seed)
        raw_obs = self._env.reset()
        if self.multiccd:
            # A hard reset rebuilds the MuJoCo model, so the flag is set again on every reset.
            self.sim_env.sim.model.opt.enableflags |= int(
                mujoco.mjtEnableBit.mjENBL_MULTICCD
            )
        if self.place_object is not None:
            self._set_initial_pose()
        for _ in range(self.num_steps_wait):
            raw_obs, _, _, _ = self._env.step(get_libero_dummy_action())
        for robot in self._env.robots:
            robot.controller.use_delta = self.control_mode == "relative"
        self._place_streak = 0
        return self._format_raw_obs(raw_obs), {"is_success": False}

    def step(
        self, action: np.ndarray
    ) -> tuple[dict, float, bool, bool, dict[str, Any]]:
        """Step the env; for place tasks, replace LIBERO's success with the place check."""
        observation, reward, terminated, truncated, info = super().step(action)
        if self.place_object is None:
            return observation, reward, terminated, truncated, info
        conditions = self.place_conditions()
        placed = (
            conditions["on_surface"]
            and conditions["released"]
            and conditions["at_rest"]
        )
        if self.place_criteria.require_upright:
            placed = placed and conditions["upright"]
        self._place_streak = self._place_streak + 1 if placed else 0
        success = self._place_streak >= self.place_criteria.hold_steps
        info.update(
            bddl_success=bool(info["is_success"]),  # LIBERO returns a numpy bool
            is_success=success,
            place_conditions=conditions,
        )
        # LIBERO's own `done` is its BDDL goal check (bddl_base_domain.step), so it must not end a
        # place episode; only the place check does. The step limit is the rollout loop's.
        return observation, reward, success, truncated, info

    def place_conditions(self) -> dict[str, bool | float]:
        """Return each place condition, and the object's tilt from upright in degrees."""
        sim_env, criteria = self.sim_env, self.place_criteria
        model, data = sim_env.sim.model, sim_env.sim.data
        body = sim_env.get_object(self.place_object).root_body
        obj_bodies = _subtree_bodies(model, body)
        surface_bodies = _subtree_bodies(model, criteria.surface)

        surface_xy = _collision_points(sim_env, surface_bodies)[:, :2]
        lo, hi = (
            surface_xy.min(axis=0) + criteria.surface_margin,
            surface_xy.max(axis=0) - criteria.surface_margin,
        )
        center_xy = data.get_body_xpos(body)[:2]
        up_world = data.get_body_xmat(body) @ self._up_axis
        tilt = float(np.degrees(np.arccos(np.clip(up_world[2], -1.0, 1.0))))
        return {
            "on_surface": bool(
                _touching(sim_env, obj_bodies, surface_bodies)
                and not _touching(
                    sim_env, obj_bodies, _subtree_bodies(model, criteria.table)
                )
                and np.all(center_xy >= lo)
                and np.all(center_xy <= hi)
            ),
            "released": not _touching(
                sim_env,
                obj_bodies,
                _subtree_bodies(model, sim_env.robots[0].gripper.root_body),
            ),
            "at_rest": bool(
                np.linalg.norm(data.get_body_xvelp(body)) < criteria.max_linear_speed
                and np.linalg.norm(data.get_body_xvelr(body))
                < criteria.max_angular_speed
            ),
            "upright": tilt <= criteria.max_tilt_deg,
            "tilt_deg": tilt,
        }

    def _set_initial_pose(self) -> None:
        """Record the object's up axis from LIBERO's upright placement, then lay it down if asked."""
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
        self._up_axis = _quat_to_mat(upright_quat).T @ np.array([0.0, 0.0, 1.0])
        if self.initial_pose == "upright":
            return

        obj_bodies = _subtree_bodies(model, obj.root_body)
        table_z = _collision_points(sim_env, obj_bodies)[:, 2].min()
        quarter_turn_x = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])
        qpos[3:7] = _quat_mul(quarter_turn_x, upright_quat)
        sim_env.sim.data.set_joint_qpos(joint, qpos)
        sim_env.sim.forward()
        # Lower (or raise) the object so its lowest point rests 2 mm above the table.
        qpos[2] += table_z + 0.002 - _collision_points(sim_env, obj_bodies)[:, 2].min()
        sim_env.sim.data.set_joint_qpos(joint, qpos)
        sim_env.sim.data.qvel[:] = 0.0
        sim_env.sim.forward()


@dataclass
class EpisodeResult:
    """Outcome of one rollout.

    ``bddl_success`` and ``place_conditions`` are only set for place tasks: the first is LIBERO's
    own goal check at the last step, the second the place conditions at the last step.
    """

    episode: int
    seed: int
    success: bool
    steps: int
    video: str | None
    final_object_pose: dict[str, list[float]]
    bddl_success: bool | None = None
    place_conditions: dict[str, bool | float] | None = None


@dataclass
class RunSummary:
    """Everything ``summary.json`` records about a run."""

    suite: str
    task_id: int
    original_instruction: str
    instruction: str
    bddl_file: str
    object_of_interest: str
    checkpoint: str
    n_action_steps: int
    max_steps: int
    init_states: bool
    scene: str | None = None
    mesh: str | None = None
    mesh_scale: float | None = None
    place_task: str | None = None
    place_criteria: PlaceCriteria | None = None
    episodes: list[EpisodeResult] = field(default_factory=list)
    success_rate: float = 0.0


@dltyped()
def action_to_numpy(
    action: Annotated[torch.Tensor, FloatTensor["1 A"]],
) -> Annotated[np.ndarray, FloatTensor["A"]]:
    """Convert the policy's batched action (batch size 1) to the 1-D array ``LiberoEnv.step`` takes."""
    return action[0].to("cpu", torch.float32).numpy()


def load_policy(
    checkpoint: str, env_cfg: LiberoEnvConfig, n_action_steps: int, device: str
) -> tuple[PreTrainedPolicy, Any, Any]:
    """Load the policy and its pre/post-processors the same way ``lerobot-eval --policy.path`` does."""
    policy_cfg = PreTrainedConfig.from_pretrained(checkpoint)
    policy_cfg.pretrained_path = Path(checkpoint)
    policy_cfg.n_action_steps = n_action_steps
    policy_cfg.device = device
    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg)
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
        print(
            "Relative actions enabled: chunk anchor held until the action queue drains"
        )
    return policy, preprocessor, postprocessor


def make_libero_env(
    env_cfg: LiberoEnvConfig,
    task_id: int,
    bddl_file: str | None,
    instruction: str,
    max_steps: int,
    **place_kwargs: Any,
) -> CustomLiberoEnv:
    """Build one LIBERO env with the settings ``lerobot-eval`` derives from ``env_cfg``.

    ``place_kwargs`` (``place_object``, ``initial_pose``, ``place_criteria``) go to :class:`CustomLiberoEnv`.
    """
    kwargs = env_cfg.sim_settings()["kwargs"]
    gym_kwargs = dict(kwargs["gym_kwargs"])
    gym_kwargs.pop("task_ids", None)
    return CustomLiberoEnv(
        task_suite=get_suite(env_cfg.task),
        task_id=task_id,
        task_suite_name=env_cfg.task,
        camera_name=kwargs["camera_name"],
        init_states=env_cfg.init_states,
        episode_length=max_steps,
        episode_index=0,
        n_envs=1,
        control_mode=kwargs["control_mode"],
        camera_name_mapping=kwargs["camera_name_mapping"],
        bddl_file=bddl_file,
        instruction=instruction,
        **place_kwargs,
        **gym_kwargs,
    )


def run_episode(
    env: CustomLiberoEnv,
    policy: PreTrainedPolicy,
    pipelines: tuple[Any, Any, Any, Any],
    instruction: str,
    seed: int,
    max_steps: int,
) -> tuple[bool, int, list[np.ndarray], dict[str, Any]]:
    """Roll out one episode; return (success, steps taken, rendered frames, last step's info).

    The episode ends at the first step the env reports success, as in ``lerobot-eval``.
    """
    env_preprocessor, env_postprocessor, preprocessor, postprocessor = pipelines
    observation, info = env.reset(seed=seed)
    policy.reset()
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
        with torch.inference_mode():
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


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    task = parser.add_argument_group("task")
    task.add_argument(
        "--suite", default="libero_goal", help="LIBERO suite, e.g. libero_spatial"
    )
    task.add_argument(
        "--task-id", type=int, default=0, help="task index within the suite"
    )
    task.add_argument(
        "--instruction",
        help="instruction given to the policy (default: the task's own)",
    )
    task.add_argument(
        "--list-tasks", action="store_true", help="print the suite's tasks and exit"
    )
    mesh = parser.add_argument_group(
        "custom mesh (creates a new task from a stock one)"
    )
    mesh.add_argument(
        "--mesh", help="mesh file in simulator/meshes/ (or an absolute path)"
    )
    mesh.add_argument(
        "--scene",
        choices=sorted(SCENES),
        help="named stock task to swap the mesh into; overrides --suite/--task-id",
    )
    mesh.add_argument(
        "--replace",
        help="object instance to replace (default: the task's manipulated object)",
    )
    mesh.add_argument(
        "--mesh-scale",
        type=float,
        help="uniform mesh scale (default: fit to --mesh-size)",
    )
    mesh.add_argument(
        "--mesh-size",
        type=float,
        default=0.06,
        help="largest extent in metres when auto-scaling",
    )
    place = parser.add_argument_group(
        "place-on-stove task (success = released, at rest, upright if required)"
    )
    place.add_argument(
        "--place-task", choices=sorted(PLACE_TASKS), help="run a place-on-stove task"
    )
    run = parser.add_argument_group("rollout")
    run.add_argument("--n-episodes", type=int, default=5)
    run.add_argument("--seed", type=int, default=1000)
    run.add_argument(
        "--max-steps", type=int, help="step limit (default: the suite's LeRobot limit)"
    )
    run.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    run.add_argument(
        "--n-action-steps",
        type=int,
        default=10,
        help="actions executed per predicted chunk",
    )
    run.add_argument("--device", default="cuda")
    run.add_argument("--no-video", action="store_true", help="skip writing MP4s")
    run.add_argument("--out", type=Path, default=Path("outputs/custom"))
    return parser


def main() -> None:
    """Parse arguments, build the task, policy and env, and run the episodes."""
    args = build_parser().parse_args()
    if args.place_task is not None and (
        args.mesh is not None or args.scene is not None
    ):
        raise SystemExit("--place-task cannot be combined with --mesh/--scene")
    if args.scene is not None:
        if args.mesh is None:
            raise SystemExit("--scene needs --mesh")
        args.suite, args.task_id = SCENES[args.scene]
    if args.place_task is not None:
        args.suite, args.task_id = PLACE_HOST_TASK

    if args.list_tasks:
        for info in list_tasks(args.suite):
            print(f"[{info.task_id}] {info.language}")
        return

    task = get_task(args.suite, args.task_id)
    instruction = args.instruction or task.language
    original_instruction = task.language
    bddl_text: str | None = None
    mesh_scale: float | None = None
    place_task = PLACE_TASKS.get(args.place_task) if args.place_task else None
    run_name = f"{task.suite}_{task.task_id}"
    object_of_interest = args.replace or manipulated_object(task.bddl_file)

    if args.mesh is not None:
        mesh_scale = args.mesh_scale or fit_mesh_scale(args.mesh, args.mesh_size)
        category = register_mesh_object(args.mesh, mesh_scale)
        old_category = object_category(task.bddl_file, object_of_interest)
        instruction = args.instruction or swap_instruction(
            task.language, old_category, category.replace("_", " ")
        )
        bddl_text, object_of_interest = swap_object_in_bddl(
            Path(task.bddl_file).read_text(), object_of_interest, category, instruction
        )
        run_name = f"{run_name}_{category}"
    elif place_task is not None:
        if place_task.mesh is not None:
            # A mesh from simulator/meshes/ must be registered as a LIBERO object before the env is built.
            mesh_scale = fit_mesh_scale(place_task.mesh, place_task.mesh_size)
            register_mesh_object(place_task.mesh, mesh_scale)
        original_instruction = place_task.language
        instruction = args.instruction or place_task.language
        bddl_text = make_place_bddl(place_task, instruction)
        run_name = f"place_{args.place_task}"

    out_dir = args.out / run_name / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    bddl_file: str | None = None
    if bddl_text is not None:
        bddl_path = out_dir / "task.bddl"
        bddl_path.write_text(bddl_text)
        bddl_file = str(bddl_path.resolve())
        if place_task is not None:
            object_of_interest = manipulated_object(bddl_file)

    max_steps = args.max_steps or TASK_SUITE_MAX_STEPS.get(task.suite, 500)
    # A custom task has no recorded initial states, so its objects are sampled from the BDDL regions.
    env_cfg = LiberoEnvConfig(
        task=task.suite, task_ids=[task.task_id], init_states=bddl_file is None
    )
    set_seed(args.seed)

    # Meshes from simulator/meshes/ need multi-point contacts to come to rest (see CustomLiberoEnv).
    place_kwargs: dict[str, Any] = {"multiccd": mesh_scale is not None}
    place_criteria: PlaceCriteria | None = None
    if place_task is not None:
        place_criteria = PlaceCriteria(require_upright=place_task.require_upright)
        place_kwargs |= {
            "place_object": object_of_interest,
            "initial_pose": place_task.initial_pose,
            "place_criteria": place_criteria,
        }

    print(f"Task:        {run_name}  ({original_instruction})")
    print(f"Instruction: {instruction}")
    if bddl_file is not None:
        print(f"Custom BDDL: {bddl_file}")
    if place_task is not None:
        print(
            f"Place task:  starts {place_task.initial_pose}, upright required: {place_task.require_upright}"
        )

    policy, preprocessor, postprocessor = load_policy(
        args.checkpoint, env_cfg, args.n_action_steps, args.device
    )
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=env_cfg, policy_cfg=policy.config
    )
    pipelines = (env_preprocessor, env_postprocessor, preprocessor, postprocessor)
    env = make_libero_env(
        env_cfg, task.task_id, bddl_file, instruction, max_steps, **place_kwargs
    )

    summary = RunSummary(
        suite=task.suite,
        task_id=task.task_id,
        original_instruction=original_instruction,
        instruction=instruction,
        bddl_file=bddl_file or task.bddl_file,
        object_of_interest=object_of_interest,
        checkpoint=args.checkpoint,
        n_action_steps=args.n_action_steps,
        max_steps=max_steps,
        init_states=env_cfg.init_states,
        scene=args.scene,
        mesh=args.mesh or (place_task.mesh if place_task else None),
        mesh_scale=mesh_scale,
        place_task=args.place_task,
        place_criteria=place_criteria,
    )
    try:
        with torch.no_grad():
            for episode in range(args.n_episodes):
                seed = args.seed + episode
                success, steps, frames, info = run_episode(
                    env, policy, pipelines, instruction, seed, max_steps
                )
                video = None
                if not args.no_video:
                    video_path = out_dir / f"ep{episode}.mp4"
                    imageio.mimsave(video_path, frames, fps=env_cfg.fps)
                    video = str(video_path)
                result = EpisodeResult(
                    episode,
                    seed,
                    success,
                    steps,
                    video,
                    env.object_pose(object_of_interest),
                    bddl_success=info.get("bddl_success"),
                    place_conditions=info.get("place_conditions"),
                )
                summary.episodes.append(result)
                extra = (
                    f" | {result.place_conditions}" if result.place_conditions else ""
                )
                print(
                    f"episode {episode}: {'SUCCESS' if success else 'fail'} after {steps} steps{extra}"
                )
    finally:
        env.close()

    summary.success_rate = sum(e.success for e in summary.episodes) / max(
        len(summary.episodes), 1
    )
    (out_dir / "summary.json").write_text(json.dumps(asdict(summary), indent=2))
    print(f"Success rate: {summary.success_rate:.0%}  ->  {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
