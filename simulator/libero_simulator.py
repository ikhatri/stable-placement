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
import time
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
from lerobot.policies import make_pre_post_processors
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
    arena_body,
    collision_points,
    region_site,
    subtree_bodies,
    surface_height_below,
    touching,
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
from tilt_mold import (
    MOLD_GAP,
    MOLD_HEIGHT_FRACTION,
    MOLD_LIFT,
    euler_to_quat,
    fit_mold,
)
from trajectory_recorder import TrajectoryRecorder

from policy.pi05_stable import (
    CustomPI05Policy,
    Guidance,
    expand_latent_noise,
    make_stability_guidance_cost,
    make_unnorm,
    read_obj_rot,
)

# Fixture categories whose collision geoms LIBERO gives soft contacts with a margin; reset swaps in
# MuJoCo's default contact parameters (CustomLiberoEnv._stiffen_soft_fixture_contacts).
SOFT_CONTACT_FIXTURES = ("microwave",)
DEFAULT_SOLIMP = (0.9, 0.95, 0.001, 0.5, 2.0)
DEFAULT_SOLREF = (0.02, 1.0)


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

    * lifts a target region drawn on the table (a BDDL region with ``:rgba``, used as the place
      ``surface``) onto the table's visible top, where LIBERO leaves it buried in some tables,
    * starts ``place_object`` in ``initial_pose``: ``"upright"`` as LIBERO places it, ``"lying"``
      (rotated 90 degrees about world y and lowered onto the table), or ``"tilted"`` (rotated by
      the ``tilt_euler`` angles, then held by the ``mold`` fixture shaped under it if there is one,
      see :mod:`tilt_mold`, or else lowered onto the table and let go),
    * reports the place conditions of ``libero_place_criteria.PlaceChecker`` at every step in
      ``info["place_conditions"]`` (success is judged from them by :func:`run_episode`), and moves
      LIBERO's own goal check to ``info["bddl_success"]``, and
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
        tilt_euler: tuple[float, float, float] | None = None,
        mold: str | None = None,
        mold_height_fraction: float | None = None,
        multiccd: bool = False,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        if bddl_file is not None:
            self._task_bddl_file = bddl_file
        if instruction is not None:
            self.task_description = instruction
        if initial_pose == "tilted" and tilt_euler is None:
            raise ValueError("initial_pose 'tilted' needs tilt_euler")
        if mold is not None and initial_pose != "tilted":
            raise ValueError("a mold is only for initial_pose 'tilted'")
        self.place_object = place_object
        self.initial_pose = initial_pose
        self.tilt_euler = tilt_euler
        self.mold = mold
        self.mold_height_fraction = mold_height_fraction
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
        self._stiffen_soft_fixture_contacts()
        self._lay_region_on_table()
        self.place_checker.reset(up_axis=self._set_initial_pose())
        for _ in range(self.num_steps_wait):
            raw_obs, _, _, _ = self._env.step(get_libero_dummy_action())
        for robot in self._env.robots:
            robot.controller.use_delta = self.control_mode == "relative"
        return self._format_raw_obs(raw_obs), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[dict, float, bool, bool, dict[str, Any]]:
        """Step the env; report the place conditions instead of LIBERO's success."""
        observation, reward, _, truncated, info = super().step(action)
        info["bddl_success"] = bool(
            info.pop("is_success")
        )  # LIBERO returns a numpy bool
        info["place_conditions"] = self.place_checker.conditions(self.sim_env)
        # LIBERO's own `done` is its BDDL goal check (bddl_base_domain.step), so it must not end the
        # episode. run_episode decides when it ends and whether it succeeded.
        return observation, reward, False, truncated, info

    def _stiffen_soft_fixture_contacts(self) -> None:
        """Give the collision geoms of soft-contact fixtures (see :data:`SOFT_CONTACT_FIXTURES`)
        MuJoCo's default contact parameters.

        LIBERO's microwave collides with ``margin=0.001``, ``solimp=".8 .9 .01"`` and
        ``solref=".02 1"``: an object resting on its top jitters (angular speed spikes of ~0.5 rad/s
        every few steps), so it never stays at rest long enough for the place check. A hard reset
        rebuilds the MuJoCo model, so this runs on every reset.
        """
        model = self.sim_env.sim.model
        for fixture in self.sim_env.fixtures_dict.values():
            if fixture.category_name not in SOFT_CONTACT_FIXTURES:
                continue
            bodies = subtree_bodies(model, fixture.root_body)
            for geom in range(model.ngeom):
                if model.geom_bodyid[geom] in bodies and (
                    model.geom_contype[geom] or model.geom_conaffinity[geom]
                ):
                    model.geom_solimp[geom] = DEFAULT_SOLIMP
                    model.geom_solref[geom] = DEFAULT_SOLREF
                    model.geom_margin[geom] = 0.0

    def _lay_region_on_table(self) -> None:
        """Make the target region, if the place surface is one, a thin patch on the visible table top.

        LIBERO draws a region with ``:rgba`` as a 14 mm thick box site at a fixed height, which in the
        living-room table is below the visible top. Sites never collide, so this only changes looks.
        """
        model, data = self.sim_env.sim.model, self.sim_env.sim.data
        site = region_site(self.sim_env, self.place_checker.criteria.surface)
        if site < 0:
            return
        table_bodies = subtree_bodies(model, arena_body(self.sim_env))
        top = surface_height_below(
            self.sim_env, data.site_xpos[site][:2], table_bodies, visual=True
        )
        half_thickness = 0.001
        model.site_size[site][2] = half_thickness
        # site_pos is in the parent body's frame; move the centre to `top` along world z.
        lift = top + half_thickness / 2 - data.site_xpos[site][2]
        parent = model.site_bodyid[site]
        model.site_pos[site] += data.body_xmat[parent].reshape(3, 3).T @ np.array(
            [0.0, 0.0, lift]
        )
        self.sim_env.sim.forward()

    def _set_initial_pose(self) -> np.ndarray:
        """Lay the place object down or tilt it if asked; return its up axis in its own body frame.

        The up axis is world z in the pose LIBERO placed the object in (upright). A rotated object
        is either fitted into the mold (if the env has one) or set with its lowest point 2 mm above
        the table, from where it falls or settles during LIBERO's settling steps.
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
        upright_quat = qpos[3:7].copy()
        up_axis = _quat_to_mat(upright_quat).T @ np.array([0.0, 0.0, 1.0])
        if self.initial_pose == "upright":
            return up_axis

        obj_bodies = subtree_bodies(model, obj.root_body)
        # The table top straight below the object. Not the object's lowest point: LIBERO spawns
        # objects above the table (or, for some meshes, partly inside it) and lets them settle.
        points = collision_points(sim_env, obj_bodies)
        center = (points[:, :2].min(axis=0) + points[:, :2].max(axis=0)) / 2.0
        table_bodies = subtree_bodies(model, arena_body(sim_env))
        table_z = surface_height_below(sim_env, center, table_bodies)
        if self.initial_pose == "tilted":
            rotation = euler_to_quat(self.tilt_euler)
        else:  # lying: +90 deg about world y (wxyz)
            rotation = np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0])
        qpos[3:7] = _quat_mul(rotation, upright_quat)
        sim_env.sim.data.set_joint_qpos(joint, qpos)
        sim_env.sim.forward()

        # Raise (or lower) the object so its lowest point sits `clearance` above the table.
        clearance = MOLD_LIFT + MOLD_GAP if self.mold is not None else 0.002
        qpos[2] += (
            table_z + clearance - collision_points(sim_env, obj_bodies)[:, 2].min()
        )
        sim_env.sim.data.set_joint_qpos(joint, qpos)
        sim_env.sim.data.qvel[:] = 0.0
        sim_env.sim.forward()

        if self.mold is not None:
            # The mold's top is the lower envelope of the object's convex hull, MOLD_GAP below it.
            # Its flat part goes under whichever of the table's collision and visible tops is lower,
            # so it neither shows nor props anything up.
            floor_z = min(
                table_z,
                surface_height_below(sim_env, center, table_bodies, visual=True),
            )
            mold = sim_env.get_object(self.mold)
            fit_mold(
                sim_env,
                mold.root_body,
                subtree_bodies(model, mold.root_body),
                collision_points(sim_env, obj_bodies),
                floor_z,
                height_fraction=MOLD_HEIGHT_FRACTION
                if self.mold_height_fraction is None
                else self.mold_height_fraction,
            )
        return up_axis


@dataclass
class EpisodeResult:
    """Outcome of one rollout.

    ``bddl_success`` is LIBERO's own goal check and ``place_conditions`` the place conditions, both
    at the last step. ``grasped`` is whether :class:`GraspDetector` ever saw the object held (when
    stability guidance turns on), and ``grasp_step`` the first step it did, or ``None``.

    ``success`` is judged by :func:`run_episode`: placed over the whole window after the release
    using the legacy centre-in-margin check (``--surface-margin``, ``--stable-seconds``).
    ``success_support`` uses the overhang-aware support-vertex check over the last
    ``--support-stable-seconds`` (Variant 2). ``release_step`` is the first step of the gripper's
    lasting release after the grasp, ``success_window`` and ``success_support_window`` the
    ``[first, last]`` states judged, ``tilt_at_release_deg`` the object's tilt from upright then,
    ``final_tilt_deg`` its tilt ``--settle-seconds`` later (``None`` without a release),
    ``tilt_change_deg`` the absolute post-release tilt change, ``face_angle_at_release_deg`` the
    angle to the nearest stable face at release, and ``end_tilt_deg`` its tilt at the episode's
    last step, release or not. ``trajectory`` is the episode's ``.npz`` with ``--save-traj``
    (see :mod:`trajectory_recorder`).
    """

    episode: int
    seed: int
    success: bool
    steps: int
    grasped: bool
    grasp_step: int | None
    video: str | None
    final_object_pose: dict[str, list[float]]
    bddl_success: bool
    place_conditions: dict[str, bool | float]
    trajectory: str | None = None
    release_step: int | None = None
    success_window: list[int] | None = None
    success_support: bool = False
    success_support_window: list[int] | None = None
    tilt_at_release_deg: float | None = None
    final_tilt_deg: float | None = None
    tilt_change_deg: float | None = None
    face_angle_at_release_deg: float | None = None
    end_tilt_deg: float | None = None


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
    success_rate_support: float = 0.0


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
    *,
    tf32: bool = True,
    compile_model: bool = True,
    compile_mode: str = "default",
) -> tuple[CustomPI05Policy, Any, Any]:
    """Load the fine-tuned π0.5 policy with optional inference optimizations.

    TF32 is enabled for any fp32 matmul/conv paths (the heavy matmuls of this
    bf16 checkpoint already run on tensor cores) and ``model.sample_actions`` is
    wrapped in ``torch.compile``. Guidance stays intact: the unguided and guided
    variants compile as separate graphs and the guidance math itself runs eagerly
    around the compiled regions. Only the inference path is compiled; the training
    ``forward`` stays eager. The first ``predict_action_chunk`` call pays a one-off
    compile cost (about a minute with ``compile_mode="default"``), so keep at least
    one warm-up call before timing.

    Args:
        checkpoint: model repo/path accepted by ``CustomPI05Policy.from_pretrained``.
        n_action_steps: number of predicted action steps to execute per chunk.
        device: torch device string, e.g. ``"cuda"``.
        tf32: enable TF32 matmul/conv and cuDNN autotune.
        compile_model: wrap the inference path in ``torch.compile``.
        compile_mode: torch.compile mode, e.g. ``"default"`` or ``"max-autotune"``.
    """

    if tf32 and str(device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    policy_cfg = PreTrainedConfig.from_pretrained(checkpoint)
    policy_cfg.pretrained_path = Path(checkpoint)
    policy_cfg.n_action_steps = n_action_steps
    policy_cfg.device = device
    # Leave the upstream flag off so the training `forward` (train_dsrl) stays eager;
    # only the inference path is compiled below.
    policy_cfg.compile_model = False

    policy = CustomPI05Policy.from_pretrained(checkpoint, config=policy_cfg)
    policy.to(device)
    policy.eval()
    if compile_model:
        print(f"torch.compile enabled on sample_actions (mode={compile_mode})")
        policy.model.sample_actions = torch.compile(
            policy.model.sample_actions, mode=compile_mode
        )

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
        tilt_euler=spec.tilt_euler,
        mold=prepared.mold,
        mold_height_fraction=spec.mold_height_fraction,
        # Several contact points per pair: a mesh on a face, or any object in its mold, holds still.
        multiccd=spec.is_mesh or prepared.mold is not None,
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


class GraspDetector:
    """Decide, step by step, whether the robot is holding the place object up off its support.

    The object counts as held once, for ``hold_steps`` control steps in a row, both

    * at least two fingers press on it with at least ``min_force`` N each
      (:meth:`grasp_contacts`), and
    * it touches nothing but the robot: not the table, the mold, the stove or anything else.

    Finger contact alone fires as soon as the fingers close on an object that is still in its mold
    or on the table, so guidance would start rotating it before it is picked up.
    """

    def __init__(
        self,
        env: "CustomLiberoEnv",
        obj_body_id: int,
        finger_ids: list[int],
        min_force: float = 0.1,
        hold_steps: int = 3,
    ) -> None:
        """Collect the object's bodies, the finger bodies and everything that could support it.

        ``finger_ids`` are the gripper's finger bodies (``policy.finger_ids``, set by
        ``policy.setup_contact_check``). Build one per episode, after ``env.reset``: a hard reset
        rebuilds the MuJoCo model.
        """
        sim_env = env.sim_env
        model = sim_env.sim.model
        self.sim_env = sim_env
        self.min_force, self.hold_steps = min_force, hold_steps
        self.obj_bodies = subtree_bodies(model, model.body_id2name(obj_body_id))
        self.finger_bodies = set(finger_ids)
        robot_bodies: set[int] = set()
        for robot in sim_env.robots:
            robot_bodies |= subtree_bodies(model, robot.robot_model.root_body)
        # World body 0 stays in: the floor and other static geoms hang off it.
        self.support_bodies = set(range(model.nbody)) - self.obj_bodies - robot_bodies
        self.streak = 0

    def grasp_contacts(self) -> tuple[bool, dict[int, float]]:
        """Return whether two or more fingers press the object, and each finger's normal force.

        A finger's force (N) is the sum of the normal forces of its contacts with the object; it
        presses the object when that sum is at least ``min_force``.
        """
        model, data = self.sim_env.sim.model._model, self.sim_env.sim.data._data
        forces: dict[int, float] = {}
        f6 = np.zeros(6)
        for i in range(data.ncon):
            contact = data.contact[i]
            body_1 = model.geom_bodyid[contact.geom1]
            body_2 = model.geom_bodyid[contact.geom2]
            if body_1 in self.obj_bodies and body_2 in self.finger_bodies:
                finger = body_2
            elif body_2 in self.obj_bodies and body_1 in self.finger_bodies:
                finger = body_1
            else:
                continue
            mujoco.mj_contactForce(
                model, data, i, f6
            )  # f6[0]: normal force in the contact frame
            forces[finger] = forces.get(finger, 0.0) + abs(f6[0])
        pressing = [
            finger for finger, force in forces.items() if force >= self.min_force
        ]
        return len(pressing) >= 2, forces

    def update(self) -> bool:
        """Check the current sim state; return whether the object has been held long enough."""
        pinched, _ = self.grasp_contacts()
        lifted = not touching(self.sim_env, self.obj_bodies, self.support_bodies)
        self.streak = self.streak + 1 if (pinched and lifted) else 0
        return self.streak >= self.hold_steps


class PlacementEpisodeTracker:
    """Track grasp, release, settle window, and placement success across one episode."""

    def __init__(
        self,
        grasp: GraspDetector,
        initial_conditions: dict[str, bool | float],
        *,
        max_steps: int,
        settle_steps: int = 40,
        stable_steps: int = 20,
        support_stable_steps: int | None = None,
        grasp_hold_steps: int = 3,
        verbose: bool = True,
    ) -> None:
        """Initialize episode tracking from state 0 (after reset/settling)."""
        if not 0 < stable_steps <= settle_steps:
            raise ValueError("need 0 < stable_steps <= settle_steps")
        if support_stable_steps is None:
            support_stable_steps = max(1, stable_steps // 2)
        if not 0 < support_stable_steps <= settle_steps:
            raise ValueError("need 0 < support_stable_steps <= settle_steps")
        self.grasp = grasp
        self.max_steps = max_steps
        self.settle_steps = settle_steps
        self.stable_steps = stable_steps
        self.support_stable_steps = support_stable_steps
        self.grasp_hold_steps = grasp_hold_steps
        self.verbose = verbose

        self.step = 0
        self.end_step = max_steps
        self.grasped = False
        self.first_grasp_step: int | None = None
        self.release_step: int | None = None
        self.release_streak = 0
        self.conditions: list[dict[str, bool | float]] = [initial_conditions]

    def observe_grasp(self) -> bool:
        """Update grasp status on the current simulator state before taking the next action."""
        self.grasped = self.grasp.update()
        if self.grasped and self.first_grasp_step is None:
            self.first_grasp_step = self.step + 1
            if self.verbose:
                print(
                    f"  held from step {self.first_grasp_step}: stability guidance on"
                )
        return self.grasped

    def record_step(self, place_conditions: dict[str, bool | float]) -> bool:
        """Advance step counter with the post-step ``place_conditions``; return whether done."""
        self.step += 1
        self.conditions.append(place_conditions)
        if self.first_grasp_step is not None and self.release_step is None:
            self.release_streak = (
                self.release_streak + 1 if place_conditions["released"] else 0
            )
            if self.release_streak >= self.grasp_hold_steps:
                self.release_step = self.step - self.grasp_hold_steps + 1
                self.end_step = self.release_step + self.settle_steps
                if self.verbose:
                    print(
                        f"  released at step {self.release_step}: running {self.settle_steps} more steps"
                    )
        return self.done

    @property
    def done(self) -> bool:
        """Whether the episode has reached ``end_step``."""
        return self.step >= self.end_step

    @property
    def settled_after_release(self) -> bool:
        """Whether the episode completed the full settle window after release."""
        return (
            self.release_step is not None
            and self.step >= self.release_step + self.settle_steps
        )

    def evaluate(self) -> tuple[bool, dict[str, Any]]:
        """Compute legacy and overhang/support placement success plus summary metrics."""

        def tilt_at(state: int | None) -> float | None:
            return None if state is None else float(self.conditions[state]["tilt_deg"])

        window = None
        support_window = None
        success = False
        success_support = False
        if self.settled_after_release and self.release_step is not None:
            last = self.release_step + self.settle_steps
            window = [last - self.stable_steps, last]
            success = all(
                PlaceChecker.placed(self.conditions[i])
                for i in range(window[0], last + 1)
            )
            support_window = [last - self.support_stable_steps, last]
            success_support = all(
                PlaceChecker.placed_support(self.conditions[i])
                for i in range(support_window[0], last + 1)
            )
        tilt_rel = tilt_at(self.release_step)
        tilt_final = tilt_at(
            None if self.release_step is None else self.release_step + self.settle_steps
        )
        tilt_change = (
            abs(tilt_final - tilt_rel)
            if tilt_rel is not None and tilt_final is not None
            else None
        )
        face_angle_rel = None
        if self.release_step is not None:
            raw_angle = float(self.conditions[self.release_step]["face_angle_deg"])
            if np.isfinite(raw_angle):
                face_angle_rel = raw_angle
        extra: dict[str, Any] = {
            "release_step": self.release_step,
            "success_window": window,
            "success_support": success_support,
            "success_support_window": support_window,
            "tilt_at_release_deg": tilt_rel,
            "final_tilt_deg": tilt_final,
            "tilt_change_deg": tilt_change,
            "face_angle_at_release_deg": face_angle_rel,
            "end_tilt_deg": tilt_at(self.step),
        }
        return success, extra


def run_episode(
    env: CustomLiberoEnv,
    policy: CustomPI05Policy,
    pipelines: tuple[Any, Any, Any, Any],
    instruction: str,
    seed: int,
    max_steps: int,
    guidance_scale: float,
    grasp_min_force: float = 0.1,
    grasp_hold_steps: int = 3,
    traj_path: Path | None = None,
    settle_steps: int = 40,
    stable_steps: int = 20,
    support_stable_steps: int = 10,
    control_freq: float = 20.0,
    traj_meta: dict[str, Any] | None = None,
    dsrl_agent: Any = None,
    dsrl_deterministic: bool = True,
) -> tuple[bool, int, int | None, list[np.ndarray], dict[str, Any], dict[str, Any]]:
    """Roll out one episode.

    Returns:
        Success, steps taken, the first step the object was held (``None`` if never), the rendered
        frames, the last step's info, and the episode summary: ``release_step``,
        ``success_window`` ``[first, last]`` state judged (``None`` without a release),
        ``tilt_at_release_deg``, ``final_tilt_deg``, ``end_tilt_deg``.

    Stability guidance is on only while :class:`GraspDetector` says the object is held, with
    ``grasp_min_force`` and ``grasp_hold_steps``.

    The release is the first of ``grasp_hold_steps`` steps in a row, after the grasp, in which the
    gripper does not touch the object. The episode then runs ``settle_steps`` more steps, with the
    policy acting as usual (a release late in the episode extends it past ``max_steps``); without
    a release it ends at ``max_steps`` and fails. It **succeeds** if the object counts as placed
    (:meth:`PlaceChecker.placed`: on the surface, released, at rest, on a stable face) at every
    state of the last ``stable_steps`` before the end, i.e. states ``release + settle_steps -
    stable_steps`` to ``release + settle_steps``: the first ``settle_steps - stable_steps`` steps
    after the release are left for the object to land.

    With ``traj_path``, every step is recorded by :class:`TrajectoryRecorder` and saved there;
    ``traj_meta`` (e.g. the task's name) is added to its ``meta_json``.
    """
    if not 0 < stable_steps <= settle_steps:
        raise ValueError("need 0 < stable_steps <= settle_steps")
    if not 0 < support_stable_steps <= settle_steps:
        raise ValueError("need 0 < support_stable_steps <= settle_steps")
    env_preprocessor, env_postprocessor, preprocessor, postprocessor = pipelines
    set_seed(seed)
    observation, info = env.reset(seed=seed)
    policy.reset()

    # load the selected object's mesh from the env (also instantiates StabilityGuidance)
    policy.load_mesh(env)
    # the success check needs the stable faces the stability model predicts
    env.place_checker.set_stable_faces(
        policy.stability_guidance.face_normals.numpy(),
        policy.stability_guidance.down.numpy(),
    )
    # pre-calculate robot finger ids for contact check
    policy.setup_contact_check(env)
    grasp = GraspDetector(
        env, policy.obj_body_id, policy.finger_ids, grasp_min_force, grasp_hold_steps
    )
    tracker = PlacementEpisodeTracker(
        grasp,
        env.place_checker.conditions(env.sim_env),
        max_steps=max_steps,
        settle_steps=settle_steps,
        stable_steps=stable_steps,
        support_stable_steps=support_stable_steps,
        grasp_hold_steps=grasp_hold_steps,
        verbose=True,
    )
    tracker.observe_grasp()

    goal_center = None
    if dsrl_agent is not None:
        from policy.dsrl.env_wrapper import build_privileged_state, compute_goal_center

        goal_center = compute_goal_center(
            env.sim_env, env.place_checker.criteria.surface
        )

    # make a function that does the same thing as the postprocessor
    # so our actions are in cartesian space
    unnorm = make_unnorm(postprocessor)

    recorder = None
    if traj_path is not None:
        recorder = TrajectoryRecorder(env, policy, unnorm, control_freq)
        recorder.record_state(0)

    frames = [env.render()]
    while not tracker.done:
        grasped = tracker.grasped
        # Same conversion as LocalVectorEnv + rollout(): canonical keys, batch of 1, tensors.
        batch = canonical_observation(observation)
        batch = prepare_canonical_observation(
            {key: value[None] for key, value in batch.items()}
        )
        batch["task"] = [instruction]
        env_batch = env_preprocessor(batch)
        batch = preprocessor(env_batch)

        if grasped:
            # Object Stability Guidance
            R_cur = read_obj_rot(env.sim_env, policy.obj_body_id)
            policy.set_guidance(
                Guidance(
                    cost_fn=make_stability_guidance_cost(
                        policy.stability_guidance,
                        R_cur,
                        unnorm,
                        policy.config.n_action_steps,
                    ),
                    scale=guidance_scale,
                )
            )
        else:
            policy.set_guidance(None)

        starting_chunk = len(policy._action_queue) == 0
        noise = None
        if dsrl_agent is not None and starting_chunk:
            dsrl_cfg = dsrl_agent.config
            if dsrl_cfg.env.steer_mode == "all" or grasped:
                proprio = env_batch["observation.state"][0].detach().cpu().numpy()
                obs_vec = build_privileged_state(
                    env,
                    policy.obj_body_id,
                    goal_center,
                    proprio,
                    tracker.conditions[-1],
                    grasped,
                )
                w_unit = dsrl_agent.select_action(
                    obs_vec, deterministic=dsrl_deterministic
                )
                w_tensor = torch.as_tensor(
                    w_unit * dsrl_cfg.env.action_magnitude,
                    dtype=torch.float32,
                    device=policy.config.device,
                ).unsqueeze(0)
                noise = expand_latent_noise(
                    w_tensor,
                    chunk_size=dsrl_cfg.env.chunk_size,
                    max_action_dim=dsrl_cfg.env.max_action_dim,
                    action_dim=dsrl_cfg.env.action_dim,
                    n_action_steps=dsrl_cfg.env.n_action_steps,
                    mode=dsrl_cfg.env.noise_mode,
                )

        new_chunk = recorder is not None and starting_chunk
        if new_chunk:
            policy.model.denoise_log = []
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
        with torch.no_grad():
            action = transition_to_policy_action(
                policy_output_to_transition(policy.select_action(batch, noise=noise))
            )
        if new_chunk:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - start) * 1e3
            recorder.record_call(
                tracker.step + 1,
                latency_ms,
                grasped and guidance_scale != 0.0,
                policy.model.denoise_log,
            )
            policy.model.denoise_log = None
        action = env_postprocessor({ACTION: postprocessor(action)})[ACTION]
        action_np = action_to_numpy(action)

        observation, _, _, _, info = env.step(action_np)
        frames.append(env.render())
        tracker.record_step(info["place_conditions"])
        if recorder is not None:
            recorder.record_action(action_np, grasped)
            recorder.record_state(tracker.step, info["place_conditions"])
        if not tracker.done:
            tracker.observe_grasp()

    success, extra = tracker.evaluate()
    if recorder is not None:
        stab_score_rel = (
            float(recorder.states["stab_score"][tracker.release_step])
            if tracker.release_step is not None
            else None
        )
        recorder.save(
            traj_path,
            {
                **(traj_meta or {}),
                "task_instruction": instruction,
                "object": env.place_object,
                "goal": env.place_checker.criteria.surface,
                "seed": seed,
                "guidance_scale": guidance_scale,
                "n_action_steps": policy.config.n_action_steps,
                "chunk_size": policy.config.chunk_size,
                "num_inference_steps": policy.config.num_inference_steps,
                "control_freq": control_freq,
                "max_steps": max_steps,
                "settle_steps": settle_steps,
                "stable_steps": stable_steps,
                "support_stable_steps": support_stable_steps,
                "max_face_angle_deg": env.place_checker.criteria.max_face_angle_deg,
                "surface_margin": env.place_checker.criteria.surface_margin,
                "support_tol": env.place_checker.criteria.support_tol,
                "steps": tracker.step,
                "grasp_step": tracker.first_grasp_step,
                "success": success,
                "stab_score_at_release": stab_score_rel,
                **extra,
            },
        )
        print(f"  trajectory saved to {traj_path}")
    return success, tracker.step, tracker.first_grasp_step, frames, info, extra


def run_task(
    name: str,
    spec: TaskSpec,
    prepared: PreparedTask,
    policy: CustomPI05Policy,
    processors: tuple[Any, Any],
    args: argparse.Namespace,
    out_dir: Path,
    dsrl_agent: Any = None,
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
        surface=prepared.surface, surface_margin=args.surface_margin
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
                traj_path = out_dir / f"ep{episode}.npz" if args.save_traj else None
                success, steps, grasp_step, frames, info, extra = run_episode(
                    env,
                    policy,
                    pipelines,
                    spec.language,
                    seed,
                    max_steps,
                    args.guidance_scale,
                    args.grasp_min_force,
                    args.grasp_hold_steps,
                    traj_path=traj_path,
                    settle_steps=round(args.settle_seconds * env_cfg.fps),
                    stable_steps=round(args.stable_seconds * env_cfg.fps),
                    support_stable_steps=round(
                        args.support_stable_seconds * env_cfg.fps
                    ),
                    control_freq=env_cfg.fps,
                    traj_meta={
                        "task": name,
                        "episode": episode,
                        "suite": prepared.suite,
                        "tasks_file": str(args.tasks_file),
                        "checkpoint": args.checkpoint,
                    },
                    dsrl_agent=dsrl_agent,
                    dsrl_deterministic=not getattr(args, "dsrl_stochastic", False),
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
                    grasped=grasp_step is not None,
                    grasp_step=grasp_step,
                    video=video,
                    final_object_pose=env.object_pose(prepared.place_object),
                    bddl_success=info.get("bddl_success", False),
                    place_conditions=info.get("place_conditions", {}),
                    trajectory=None if traj_path is None else str(traj_path),
                    **extra,
                )
                summary.episodes.append(result)
                conditions = {
                    k: (round(v, 1) if isinstance(v, float) else v)
                    for k, v in result.place_conditions.items()
                }
                print(
                    f"episode {episode}: {'SUCCESS' if success else 'fail'} "
                    f"(support: {'SUCCESS' if result.success_support else 'fail'}) "
                    f"after {steps} steps | {conditions}"
                )
    finally:
        env.close()
    n_eps = max(len(summary.episodes), 1)
    summary.success_rate = sum(e.success for e in summary.episodes) / n_eps
    summary.success_rate_support = (
        sum(e.success_support for e in summary.episodes) / n_eps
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
        "--grasp-min-force",
        type=float,
        default=0.1,
        help="normal force (N) each of two fingers must press the object with to count as a grasp",
    )
    parser.add_argument(
        "--grasp-hold-steps",
        type=int,
        default=3,
        help="control steps in a row the object must be pinched and off its support before guidance",
    )
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=10,
        help="actions executed per predicted chunk",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-video", action="store_true", help="skip writing MP4s")
    parser.add_argument(
        "--save-traj",
        action="store_true",
        help="record every step to ep<k>.npz (see simulator/trajectory_recorder.py)",
    )
    parser.add_argument(
        "--settle-seconds",
        type=float,
        default=2.0,
        help="how long the episode runs after the release (past --max-steps if needed)",
    )
    parser.add_argument(
        "--stable-seconds",
        type=float,
        default=1.0,
        help="legacy success: the object must stay placed (centre in margin, released, at rest, "
        "on a stable face) over the last this-many seconds of --settle-seconds",
    )
    parser.add_argument(
        "--support-stable-seconds",
        type=float,
        default=0.5,
        help="support/overhang success (Variant 2): supporting vertices over the goal footprint "
        "over the last this-many seconds of --settle-seconds",
    )
    parser.add_argument(
        "--dsrl-checkpoint",
        type=Path,
        default=None,
        help="optional DSRL-SAC checkpoint (.pt) to steer pi0.5's initial noise",
    )
    parser.add_argument(
        "--dsrl-stochastic",
        action="store_true",
        help="sample stochastic DSRL actions instead of deterministic mean",
    )
    parser.add_argument(
        "--surface-margin",
        type=float,
        default=PlaceCriteria.surface_margin,
        help="success: inset (m) of the goal's xy footprint the object's centre must lie in; "
        "0 accepts anywhere over the footprint, negative values grow it",
    )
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
    dsrl_agent = None
    if args.dsrl_checkpoint is not None:
        from policy.dsrl.sac import DSRLSACAgent

        dsrl_agent = DSRLSACAgent.load(args.dsrl_checkpoint, device=args.device)
        print(f"Loaded DSRL checkpoint from {args.dsrl_checkpoint}")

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
            dsrl_agent=dsrl_agent,
        )
        results[name] = {
            "success_rate": summary.success_rate,
            "success_rate_support": summary.success_rate_support,
            "n_episodes": len(summary.episodes),
        }
        (run_dir / "results.json").write_text(json.dumps(results, indent=2))

    print(f"\nResults ({run_dir}):")
    for name, result in results.items():
        print(
            f"  {name:28s} {result['success_rate']:5.0%}  "
            f"(support: {result['success_rate_support']:5.0%}, {result['n_episodes']} episodes)"
        )


if __name__ == "__main__":
    main()
