"""Per-step trajectory logging for LIBERO rollouts (``libero_simulator.py --save-traj``).

:class:`TrajectoryRecorder` collects, for one episode, everything needed to analyse and replay how
stability guidance shaped a placement, and writes it to one ``.npz`` (no pickles; load it with
``np.load(path)``). All poses are ``4x4`` homogeneous SE(3) matrices in the world frame
(rotation in ``[:3, :3]``, position in ``[:3, 3]``). Angles are in degrees.

Arrays indexed per *state* have length ``T + 1``: index 0 is the state after reset (and LIBERO's
settling steps), index ``k`` the state after the ``k``-th control step. Arrays indexed per *action*
have length ``T``: action ``k`` is executed from state ``k`` to state ``k + 1``.

Static (once per episode)
    ``meta_json``: JSON string with the task's name and instruction, the episode, object, goal, seed, guidance scale, step indices
    (grasp, release, success) and summary tilts; ``goal_info``: one record with fields ``name``,
    ``kind`` (``"site"`` for a BDDL region, ``"body"`` for an object or fixture), ``T`` (4, 4) its
    world pose, ``xy_bounds`` (2, 2) its world xy extent ``[[x_lo, y_lo], [x_hi, y_hi]]`` and
    ``surface_z`` the height of the surface to place on (the top a ray straight down from the
    centre of ``xy_bounds`` meets; not ``T``'s height, since e.g. LIBERO's ``microwave_1_top_side``
    site sits at the fixture's base), at the start of the episode (read e.g. ``d["goal_info"]["T"]``); ``up_axis`` (3,) the object's
    upright axis in its body frame; ``R_eef_down`` (3, 3) the reference downward gripper orientation;
    ``arm_joint_names``; ``robot_base_T`` (4, 4) the world pose of the robot's root body;
    ``link_names`` (L,) the bodies of the robot (its root body's subtree: base, links, mount if
    any, gripper and fingers), in the order of ``link_T``; ``mesh_vertices`` / ``mesh_faces`` (object mesh in its body frame);
    ``stable_probabilities`` (K,), ``stable_face_normals`` (K, 3) (body frame), ``stable_transforms``
    (K, 4, 4) and ``stab_beta`` / ``stab_down`` of the :class:`StabilityGuidance` model.

Per state (T + 1)
    ``time_s``; ``obj_T``, ``eef_T`` (4, 4); ``link_T`` (L, 4, 4) the world pose of every robot
    body in ``link_names``; ``arm_qpos`` (7,) joint angles in rad;
    ``gripper_qpos`` (2,) finger joints in m; ``obj_tilt_deg`` (object up axis vs world +z);
    place-check flags ``released`` (the gripper does not touch the object), ``on_surface`` (legacy
    centre-in-margin check), ``on_surface_support`` (overhang-aware support-vertex check),
    ``at_rest``, ``on_stable_face`` (within ``meta.max_face_angle_deg`` of a stable face; a state
    is *placed* when all four hold, and the episode succeeds if every state of
    ``meta.success_window`` is, or ``meta.success_support_window`` for ``success_support``);
    stability at the actual object pose: ``stab_score``, ``stab_n`` (3,) body-frame
    gravity direction, ``stab_grad_n`` (3,) dS/dn, ``stab_grad_tangent`` (3,) its projection onto
    the sphere (the direction the score increases fastest), ``stab_resp`` (K,) softmax
    responsibilities of the stable faces.

Per action (T)
    ``action`` (7,) the env action executed; ``grasped`` (the grasp detector saw the object held
    when it was chosen; guidance is on then if the scale is not 0).

Quantities that follow from these are not stored; :func:`load_trajectory.load_trajectory` adds them
(gripper tilt and rotation from ``R_eef_down``, the nearest stable face and the angle to it).

Per inference call (N; one per action chunk)
    ``call_step`` the control step whose action it produced first; ``call_latency_ms`` wall time of
    ``select_action`` (VLM prefix + all denoising steps + guidance), ``call_guidance_ms`` the part
    spent in the guidance gradient; ``call_guided``; ``call_obj_T`` (4, 4) object pose the guidance
    used; per denoising step (``S`` = ``num_inference_steps``): ``den_t`` (N, S) flow time,
    ``den_a_hat`` (N, S, H, 7) clean-action estimate in env units, ``den_v_norm``, ``den_cost``,
    ``den_grad_norm`` (before clipping), ``den_clip_factor``, ``den_guidance_norm`` (N, S) (nan when
    unguided), ``den_pred_obj_R`` (N, S, n_action_steps, 3, 3) the object rotations ``a_hat`` implies
    over the executed steps, the way the guidance cost composes them, and ``den_pred_score``
    (N, S, n_action_steps) their stability scores.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import torch
from dltype import FloatTensor, dltyped
from libero_place_criteria import (
    collision_points,
    region_site,
    resolve_bodies,
    site_footprint,
    subtree_bodies,
    surface_height_below,
)
from resting_rigid_bodies_torch import StabilityGuidance

from policy.pi05_stable import DenoiseRecord, object_mesh, rodrigues

# Column of the robosuite grip-site rotation that points from the hand towards the fingertips.
APPROACH_AXIS = 2


@dltyped()
def se3(
    rotation: Annotated[np.ndarray, FloatTensor["3 3"]],
    position: Annotated[np.ndarray, FloatTensor["3"]],
) -> Annotated[np.ndarray, FloatTensor["4 4"]]:
    """Return the homogeneous 4x4 transform with ``rotation`` and ``position``."""
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = position
    return T


def downward_reference(R_start: np.ndarray) -> np.ndarray:
    """Return the gripper orientation pointing straight down, with the yaw of ``R_start``.

    Its approach axis is world -z exactly; its x axis is ``R_start``'s x axis projected onto the
    horizontal plane, so the rotation from it to a later orientation measures how far the gripper
    turned away from a top-down grasp (tilt and any yaw since the start).
    """
    z = np.array([0.0, 0.0, -1.0])
    x = R_start[:, 0] - R_start[:, 0] @ z * z
    if np.linalg.norm(x) < 1e-6:  # start x axis vertical: fall back to the y axis
        x = R_start[:, 1] - R_start[:, 1] @ z * z
    x /= np.linalg.norm(x)
    R = np.zeros((3, 3))
    R[:, 0], R[:, 1], R[:, APPROACH_AXIS] = x, np.cross(z, x), z
    return R


GOAL_INFO_DTYPE = np.dtype(
    [
        ("name", "U64"),
        ("kind", "U4"),
        ("T", "f8", (4, 4)),
        ("xy_bounds", "f8", (2, 2)),
        ("surface_z", "f8"),
    ]
)


def goal_info(sim_env: Any, goal: str) -> np.ndarray:
    """Return the goal's name, kind, 4x4 world pose, world xy extent and surface height as one record.

    A BDDL region (a site) uses the site's frame and box; an object, fixture or body uses its root
    body's frame and the xy bounds of its collision geometry, as the place check does. The surface
    height is where a ray straight down through the centre of the xy bounds first meets the bodies
    the object must rest on (the site's parent body tree for a region), as the place check finds
    a fixture's top.
    """
    model, data = sim_env.sim.model, sim_env.sim.data
    site = region_site(sim_env, goal)
    if site >= 0:
        kind = "site"
        T = se3(data.site_xmat[site].reshape(3, 3).copy(), data.site_xpos[site].copy())
        lo, hi = site_footprint(sim_env, goal)
        parent = model.body_id2name(int(model.site_bodyid[site]))
        bodies = subtree_bodies(model, parent)
    else:
        kind = "body"
        root = getattr(sim_env.get_object(goal), "root_body", None) or goal
        body = model.body_name2id(root)
        T = se3(data.body_xmat[body].reshape(3, 3).copy(), data.body_xpos[body].copy())
        bodies = resolve_bodies(sim_env, goal)
        xy = collision_points(sim_env, bodies)[:, :2]
        lo, hi = xy.min(axis=0), xy.max(axis=0)
    try:
        surface_z = surface_height_below(sim_env, (lo + hi) / 2, bodies)
    except (
        ValueError
    ):  # nothing of the goal under its centre (e.g. a ring): its highest point
        surface_z = float(collision_points(sim_env, bodies)[:, 2].max())
    return np.array(
        (goal, kind, T, np.stack([lo, hi]), surface_z), dtype=GOAL_INFO_DTYPE
    )


def stability_features(
    model: StabilityGuidance, rotation: np.ndarray
) -> dict[str, np.ndarray | float | int]:
    """Evaluate the stability score and its gradients for one object rotation.

    The score ``S = log sum_k p_k exp(beta n . n_k)`` depends on the rotation only through the
    body-frame gravity direction ``n = R^T down``, a point on the unit sphere.

    Returns:
        ``score``; ``n`` (3,); ``grad_n`` (3,) dS/dn; ``grad_tangent`` (3,) dS/dn projected onto the
        sphere's tangent plane at ``n``; ``resp`` (K,) responsibilities ``softmax_k(log p_k + beta
        n . n_k)``.
    """
    core = model._core_model
    beta = model.beta
    pose = se3(np.asarray(rotation, dtype=np.float64), np.zeros(3))
    result = core.evaluate_vmf_mixture(pose.reshape(1, 16), beta)
    down = model.down.numpy()
    n = rotation.T @ down
    n /= np.linalg.norm(n)
    normals = model.face_normals.numpy()
    cos = normals @ n
    z = np.log(model.probabilities.numpy()) + beta * cos
    resp = np.exp(z - z.max())
    resp /= resp.sum()
    grad_n = np.asarray(result.grad_normals)[0]
    return {
        "score": float(np.asarray(result.scores)[0]),
        "n": n,
        "grad_n": grad_n,
        "grad_tangent": grad_n - (grad_n @ n) * n,
        "resp": resp,
    }


class TrajectoryRecorder:
    """Records one episode of a rollout; see the module docstring for what is saved.

    Build it after ``env.reset`` and ``policy.load_mesh`` (a hard reset rebuilds the MuJoCo model).
    """

    def __init__(
        self,
        env: Any,
        policy: Any,
        unnorm: Any,
        control_freq: float,
        rot_scale: float = 0.5,
    ) -> None:
        """Collect the static per-episode data and the handles used at every step.

        Args:
            env: The task's ``CustomLiberoEnv``, already reset.
            policy: The ``CustomPI05Policy``, with ``load_mesh`` already called for this episode.
            unnorm: Differentiable map from normalized to env-unit actions (``make_unnorm``).
            control_freq: Control steps per second, for ``time_s``.
            rot_scale: Radians per unit rotation action, as in the guidance cost.
        """
        self.env, self.policy, self.unnorm = env, policy, unnorm
        self.control_freq, self.rot_scale = control_freq, rot_scale
        sim_env = env.sim_env
        model, data = sim_env.sim.model, sim_env.sim.data
        robot = sim_env.robots[0]
        site = robot.eef_site_id
        self.eef_site = site["right"] if isinstance(site, dict) else site
        self.arm_qpos_idx = list(robot._ref_joint_pos_indexes)
        self.gripper_qpos_idx = list(robot._ref_gripper_joint_pos_indexes)
        self.obj_body = policy.obj_body_id
        robot_root = robot.robot_model.root_body
        self.link_bodies = sorted(subtree_bodies(model, robot_root))

        R_eef0 = data.site_xmat[self.eef_site].reshape(3, 3).copy()
        if R_eef0[:, APPROACH_AXIS] @ np.array([0.0, 0.0, -1.0]) < 0.9:
            print(
                f"  warning: the gripper's approach axis {R_eef0[:, APPROACH_AXIS].round(3)} is not "
                "close to -z at the start; check APPROACH_AXIS"
            )
        sg: StabilityGuidance = policy.stability_guidance
        mesh = object_mesh(model._model, data._data, self.obj_body)
        self.static: dict[str, np.ndarray] = {
            "up_axis": np.asarray(env.place_checker.up_axis, dtype=np.float64),
            "R_eef_down": downward_reference(R_eef0),
            "arm_joint_names": np.array(robot.robot_joints),
            "robot_base_T": self._body_T(model.body_name2id(robot_root)),
            "link_names": np.array([model.body_id2name(b) for b in self.link_bodies]),
            "mesh_vertices": np.asarray(mesh.vertices),
            "mesh_faces": np.asarray(mesh.faces),
            "stable_probabilities": sg.probabilities.numpy(),
            "stable_face_normals": sg.face_normals.numpy(),
            "stable_transforms": sg.transformation_matrices.numpy(),
            "stab_beta": np.array(sg.beta),
            "stab_down": sg.down.numpy(),
            "goal_info": goal_info(sim_env, env.place_checker.criteria.surface),
        }
        self.states: dict[str, list] = {}
        self.actions: dict[str, list] = {}
        self.calls: dict[str, list] = {}

    def _body_T(self, body: int) -> np.ndarray:
        """Return the current 4x4 world pose of ``body``."""
        data = self.env.sim_env.sim.data
        return se3(
            data.body_xmat[body].reshape(3, 3).copy(), data.body_xpos[body].copy()
        )

    @staticmethod
    def _append(store: dict[str, list], **values: Any) -> None:
        for key, value in values.items():
            store.setdefault(key, []).append(value)

    def record_state(
        self, step: int, conditions: dict[str, bool | float] | None = None
    ) -> None:
        """Record the current simulator state as state ``step``.

        ``conditions`` are its place conditions if already computed (``info["place_conditions"]``).
        """
        sim_env = self.env.sim_env
        data = sim_env.sim.data
        R_obj = data.body_xmat[self.obj_body].reshape(3, 3).copy()
        R_eef = data.site_xmat[self.eef_site].reshape(3, 3).copy()
        if conditions is None:
            conditions = self.env.place_checker.conditions(sim_env)
        stab = stability_features(self.policy.stability_guidance, R_obj)
        self._append(
            self.states,
            time_s=step / self.control_freq,
            obj_T=se3(R_obj, data.body_xpos[self.obj_body].copy()),
            eef_T=se3(R_eef, data.site_xpos[self.eef_site].copy()),
            link_T=np.stack([self._body_T(body) for body in self.link_bodies]),
            arm_qpos=data.qpos[self.arm_qpos_idx].copy(),
            gripper_qpos=data.qpos[self.gripper_qpos_idx].copy(),
            obj_tilt_deg=conditions["tilt_deg"],
            released=conditions["released"],
            on_surface=conditions["on_surface"],
            on_surface_support=conditions.get(
                "on_surface_support", conditions["on_surface"]
            ),
            at_rest=conditions["at_rest"],
            on_stable_face=conditions["on_stable_face"],
            stab_score=stab["score"],
            stab_n=stab["n"],
            stab_grad_n=stab["grad_n"],
            stab_grad_tangent=stab["grad_tangent"],
            stab_resp=stab["resp"],
        )

    def record_action(self, action: np.ndarray, grasped: bool) -> None:
        """Record the action executed from the latest state, and whether the grasp detector saw
        the object held when it was chosen."""
        self._append(
            self.actions,
            action=np.asarray(action, dtype=np.float64),
            grasped=grasped,
        )

    def record_call(
        self,
        step: int,
        latency_ms: float,
        guided: bool,
        denoise: list[DenoiseRecord],
    ) -> None:
        """Record one inference call and its denoising steps.

        Call it right after ``select_action`` produced a new chunk, before stepping the env, so the
        object pose is the one the guidance cost used.
        """
        data = self.env.sim_env.sim.data
        R_obj = data.body_xmat[self.obj_body].reshape(3, 3).copy()
        n_steps = self.policy.config.n_action_steps
        a_hat = torch.as_tensor(
            np.stack([d.a_hat for d in denoise]), dtype=torch.float32
        )
        a_env = self.unnorm(a_hat).float()  # (S, H, 7)
        w = a_env[:, :n_steps, 3:6] * self.rot_scale
        R = torch.as_tensor(R_obj, dtype=torch.float32).expand(len(denoise), 3, 3)
        pred = []
        for i in range(n_steps):  # same world-frame composition as the guidance cost
            R = rodrigues(w[:, i]) @ R
            pred.append(R)
        pred_R = torch.stack(pred, dim=1).double().numpy()  # (S, n_steps, 3, 3)
        poses = np.zeros((*pred_R.shape[:2], 4, 4))
        poses[..., :3, :3], poses[..., 3, 3] = pred_R, 1.0
        sg = self.policy.stability_guidance
        scores = np.asarray(
            sg._core_model.forward_vmf_mixture(poses.reshape(-1, 16), sg.beta)
        ).reshape(pred_R.shape[:2])
        self._append(
            self.calls,
            call_step=step,
            call_latency_ms=latency_ms,
            call_guidance_ms=sum(d.guidance_ms for d in denoise),
            call_guided=guided,
            call_obj_T=se3(R_obj, data.body_xpos[self.obj_body].copy()),
            den_t=np.array([d.t for d in denoise]),
            den_a_hat=a_env.double().numpy(),
            den_v_norm=np.array([d.v_norm for d in denoise]),
            den_cost=np.array([d.cost for d in denoise]),
            den_grad_norm=np.array([d.grad_norm for d in denoise]),
            den_clip_factor=np.array([d.clip_factor for d in denoise]),
            den_guidance_norm=np.array([d.guidance_norm for d in denoise]),
            den_pred_obj_R=pred_R,
            den_pred_score=scores,
        )

    def save(self, path: Path, meta: dict[str, Any]) -> None:
        """Write the episode to ``path`` (``.npz``), with ``meta`` stored as ``meta_json``."""
        arrays: dict[str, np.ndarray] = dict(self.static)
        for store in (self.states, self.actions, self.calls):
            arrays.update({key: np.asarray(values) for key, values in store.items()})
        arrays["meta_json"] = np.array(json.dumps(meta))
        np.savez_compressed(path, **arrays)
