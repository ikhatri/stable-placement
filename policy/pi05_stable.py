import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any

import mujoco
import numpy as np
import torch
import trimesh
from dltype import FloatTensor, dltyped

# from simulator.libero_simulator import CustomLiberoEnv
from lerobot.policies.pi05 import PI05Policy
from lerobot.policies.pi05.modeling_pi05 import PI05Pytorch
from resting_rigid_bodies_torch import StabilityGuidance
from transformers import DynamicCache


@dataclass
class Guidance:
    cost_fn: Callable[
        [torch.Tensor], torch.Tensor
    ]  # [B, H, D] model-space actions -> [B]
    scale: float = 1.0
    t_min: float = 0.1  # caps the 1/t blow-up near t=0
    normalize_grad: bool = True


@dataclass
class DenoiseRecord:
    """What one flow-matching denoising step saw and did, for trajectory logging.

    ``a_hat`` is the one-step clean-action estimate ``x_t - t * v_t`` in the policy's normalized
    action space, shape ``(H, D)``. The guidance fields are ``nan`` when guidance was off.
    """

    t: float
    a_hat: np.ndarray
    v_norm: float
    cost: float = float("nan")
    grad_norm: float = float("nan")  # ||d cost / d a_hat|| before clipping
    clip_factor: float = float("nan")  # the raw gradient was divided by this
    guidance_norm: float = float(
        "nan"
    )  # ||scale * grad / max(t, t_min)||, added to v_t
    guidance_ms: float = 0.0  # wall time of the guidance computation


class GuidedPI05Pytorch(PI05Pytorch):
    """PI0.5 backbone with inference-time guidance and optional per-step logging.

    ``denoise_step`` stays trivially traceable: it branches only on the stable
    booleans ``_guidance_active`` / ``_log_active`` and delegates to
    :meth:`_guided_step` / :meth:`_log_unguided_step`, both wrapped in
    ``torch.compiler.disable``. The guidance object and the growing log list are
    therefore never dynamo guards, so re-attaching a fresh guidance object per chunk
    (as the eval loop does) or appending records cannot recompile the compiled
    denoise loop.
    """

    _guidance: Guidance | None = None
    _denoise_log: list[DenoiseRecord] | None = None
    _guidance_active: bool = False
    _log_active: bool = False

    @property
    def guidance(self) -> Guidance | None:
        """Active guidance, or ``None``. Assigning refreshes the compiled-path guard flag."""
        return self._guidance

    @guidance.setter
    def guidance(self, value: Guidance | None) -> None:
        self._guidance = value
        self._guidance_active = value is not None and value.scale != 0.0

    @property
    def denoise_log(self) -> list[DenoiseRecord] | None:
        """Set to a list to have every denoise_step append a DenoiseRecord; None disables logging."""
        return self._denoise_log

    @denoise_log.setter
    def denoise_log(self, value: list[DenoiseRecord] | None) -> None:
        self._denoise_log = value
        self._log_active = value is not None

    @dltyped()
    def denoise_step(
        self,
        prefix_pad_masks: Any,
        past_key_values: DynamicCache,
        x_t: Annotated[torch.Tensor, FloatTensor["1 H D"]],
        timestep: Annotated[torch.Tensor, FloatTensor["1"]],
    ) -> Annotated[torch.Tensor, FloatTensor["1 H D"]]:
        """Predict the flow velocity and, if guidance is set, add the guidance gradient.

        When ``denoise_log`` is a list, appends a :class:`DenoiseRecord` per call.
        """
        v_t = super().denoise_step(prefix_pad_masks, past_key_values, x_t, timestep)
        if self._guidance_active:
            return self._guided_step(v_t, x_t, timestep)
        if self._log_active:
            self._log_unguided_step(v_t, x_t, timestep)
        return v_t

    @torch.compiler.disable
    def _log_unguided_step(
        self,
        v_t: torch.Tensor,
        x_t: torch.Tensor,
        timestep: torch.Tensor,
    ) -> None:
        """Append the plain (guidance-off) :class:`DenoiseRecord` when logging is on.

        Eager-only on purpose: appending to the log list inside compiled code would
        install a length guard that recompiles the denoise loop every step.
        """
        log = self._denoise_log
        if log is None:
            return
        t = timestep.reshape(-1, 1, 1).float()
        a_hat = x_t.float() - t * v_t.float()
        log.append(
            DenoiseRecord(
                t=float(timestep.item()),
                a_hat=a_hat[0].detach().cpu().numpy(),
                v_norm=float(v_t.float().norm().item()),
            )
        )

    @torch.compiler.disable
    def _guided_step(
        self,
        v_t: torch.Tensor,
        x_t: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        """Add the guidance gradient to one denoise step and finalize its record.

        Autograd-based guidance cannot be traced, so this runs eagerly (disabled for
        torch.compile); the gradient clip stays on-device to avoid a GPU sync per
        denoise step. ``.item()`` reads only happen when a record is being logged.
        """
        g = self._guidance
        if g is None or g.scale == 0.0:
            return v_t
        t = timestep.reshape(-1, 1, 1).float()
        record = None
        log = self._denoise_log
        if log is not None:
            a_hat_log = x_t.float() - t * v_t.float()
            record = DenoiseRecord(
                t=float(timestep.item()),
                a_hat=a_hat_log[0].detach().cpu().numpy(),
                v_norm=float(v_t.float().norm().item()),
            )
            log.append(record)

        start = time.perf_counter()
        with torch.enable_grad():  # sample_actions runs under no_grad
            a_hat = (x_t.float() - t * v_t.float()).detach().requires_grad_(True)
            cost = g.cost_fn(a_hat).sum()
            (grad,) = torch.autograd.grad(cost, a_hat)
        # Keep the clip on-device: a .item() here would sync the GPU every denoise step.
        grad_norm = grad.flatten(1).norm(dim=1).max()
        clip_factor = 1.0
        if g.normalize_grad:
            # grad = grad / (grad.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-8)
            clip_factor = grad_norm.clamp_min(1.0)
            grad = grad / clip_factor  # clip, don't normalize
        guidance_term = g.scale * grad / t.clamp_min(g.t_min)
        v_guided = v_t.float() + guidance_term
        if record is not None:
            record.cost = float(cost.item())
            record.grad_norm = float(grad_norm)
            record.clip_factor = float(clip_factor)
            record.guidance_norm = float(guidance_term.norm().item())
            record.guidance_ms = (time.perf_counter() - start) * 1e3
        return v_guided.to(v_t.dtype)


class CustomPI05Policy(PI05Policy):
    """Custom implementation of pi0.5 for adding inference time guidance"""

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        # Class swap keeps weights/state intact; from_pretrained builds via __init__, so this persists.
        self.model.__class__ = GuidedPI05Pytorch

    def register_object(self, obj: str):
        self.obj_id = obj

    def load_mesh(self, env: Any):
        sim_env = env.sim_env
        model, data = (
            sim_env.sim.model._model,
            sim_env.sim.data._data,
        )  # raw mujoco handles
        self.obj_body_id = resolve_body_id(sim_env, self.obj_id)
        self.mesh = object_mesh(model, data, self.obj_body_id)
        self.stability_guidance = StabilityGuidance(
            vertices=self.mesh.vertices, faces=self.mesh.faces, down=(0.0, 0.0, -1.0)
        )

    def setup_contact_check(self, env: Any):
        sim_env = env.sim_env
        robot = sim_env.robots[0]
        model = sim_env.sim.model._model
        gripper_root = model.body(
            robot.gripper.root_body
        ).id  # may be {'right': ...} for bimanual; Panda is single
        self.finger_ids = finger_body_ids(model, gripper_root)

    def set_guidance(self, g: Guidance | None):
        self.model.guidance = g

    def reset(self):
        super().reset()
        self.model.guidance = None


def make_unnorm(postprocessor: Any, action_key="action", action_dim=7, eps=1e-8):
    step = next(
        s
        for s in postprocessor.steps
        if type(s).__name__ == "UnnormalizerProcessorStep"
    )
    print("norm_map:", step.norm_map)  # confirm the mode for ACTION
    stats = step.stats[action_key]  # {'q01': ..., 'q99': ...} or {'mean','std'} etc.
    t = lambda k: torch.as_tensor(stats[k], dtype=torch.float32)[:action_dim]

    mode = str(next(v for k, v in step.norm_map.items() if "ACTION" in str(k))).upper()

    if "QUANTILE" in mode:
        lo, hi = t("q01"), t("q99")

        def unnorm(x):
            lo_, hi_ = lo.to(x), hi.to(x)
            denom = torch.where((hi_ - lo_) == 0, torch.full_like(hi_, eps), hi_ - lo_)
            return (x[..., :action_dim] + 1.0) * denom / 2.0 + lo_
    elif "MIN_MAX" in mode:
        lo, hi = t("min"), t("max")

        def unnorm(x):
            lo_, hi_ = lo.to(x), hi.to(x)
            denom = torch.where((hi_ - lo_) == 0, torch.full_like(hi_, eps), hi_ - lo_)
            return (x[..., :action_dim] + 1.0) * denom / 2.0 + lo_
    elif "MEAN_STD" in mode:
        mean, std = t("mean"), t("std")

        def unnorm(x):
            return x[..., :action_dim] * std.to(x) + mean.to(x)
    else:
        raise ValueError(f"Unhandled action normalization mode: {mode}")
    return unnorm


def make_orientation_cost(unnorm, R_cur, R_target, n_steps, rot_scale=0.5, weight=1.0):
    """
    unnorm:    differentiable fn, normalized actions [B,H,D] -> env-unit actions [B,H,D]
    R_cur:     current EEF rotation matrix in world frame (3x3)
    R_target:  desired EEF rotation matrix in world frame (3x3)
    n_steps:   executed steps (policy.config.n_action_steps)
    rot_scale: rad per unit action (LIBERO OSC_POSE: 0.5; check your controller's output_max)
    """
    R_cur = torch.as_tensor(R_cur, dtype=torch.float32)
    R_tgt = torch.as_tensor(R_target, dtype=torch.float32)

    def cost(a_norm: torch.Tensor) -> torch.Tensor:
        a = unnorm(a_norm).float()
        w = a[:, :n_steps, 3:6] * rot_scale  # per-step world-frame rotvec
        R = R_cur.to(a).expand(a.shape[0], 3, 3)
        for i in range(n_steps):
            R = rodrigues(w[:, i]) @ R  # world-frame delta: left-multiply
        # ||R - R_tgt||_F^2 = 4(1 - cos(angle_error)): smooth, no arccos singularity at 0
        return weight * (6.0 - 2.0 * torch.einsum("bij,ij->b", R, R_tgt.to(a)))

    return cost


def make_stability_guidance_cost(
    stability_guidance: StabilityGuidance,
    R_cur,
    unnorm,
    n_steps,
    rot_scale=0.5,
    weight=1.0,
):
    """
    stability_guidance: StabilityGuidance instance already initialized with obj geometry
    unnorm:    differentiable fn, normalized actions [B,H,D] -> env-unit actions [B,H,D]
    R_cur:     current obj rotation matrix in world frame (3x3)
    n_steps:   executed steps (policy.config.n_action_steps)
    rot_scale: rad per unit action (LIBERO OSC_POSE: 0.5; check your controller's output_max)
    weight:    scalar multiplier of the (negated) stability score

    All ``n_steps * B`` per-step poses are scored in a single batched
    ``stability_guidance.forward`` call, and the rotation chain runs on the host: the
    math is tiny (3-vectors, batch 1), so on GPU it is kernel-launch bound, while the
    C++ guidance kernel needs host values anyway. Autograd bridges the devices, so
    gradients still flow back to the caller's device.
    """
    R_cur = torch.as_tensor(R_cur, dtype=torch.float32)

    def cost(a_norm: torch.Tensor) -> torch.Tensor:
        a = unnorm(a_norm.cpu())
        w = a[:, :n_steps, 3:6] * rot_scale  # per-step world-frame rotvec
        R0 = R_cur.to(a).expand(a.shape[0], 3, 3)
        # Compiled chain: the long sequence of tiny per-step ops would otherwise
        # dominate the guidance cost through per-op dispatch overhead.
        rotations = _compose_rotations_compiled(w, R0)  # [n_steps, B, 3, 3]
        poses = make_batched_transformation_matrices(rotations.reshape(-1, 3, 3))
        poses = poses.reshape(n_steps, -1, 4, 4)
        return -weight * stability_guidance.forward(poses).sum()

    return cost


@dltyped()
def rodrigues(
    w: Annotated[torch.Tensor, FloatTensor["B 3"]],
) -> Annotated[torch.Tensor, FloatTensor["B 3 3"]]:
    """Convert axis-angle [..., 3] to rotation matrix [..., 3, 3].
    Based on: https://en.wikipedia.org/wiki/Rodrigues%27_rotation_formula. Differentiable and safe at w=0
    """
    theta2 = (w * w).sum(-1, keepdim=True) + 1e-12
    theta = theta2.sqrt()
    a = (torch.sin(theta) / theta)[..., None]  # [..., 1, 1]
    b = ((1 - torch.cos(theta)) / theta2)[..., None]
    z = torch.zeros_like(w[..., 0])
    K = torch.stack(
        [z, -w[..., 2], w[..., 1], w[..., 2], z, -w[..., 0], -w[..., 1], w[..., 0], z],
        dim=-1,
    ).reshape(*w.shape[:-1], 3, 3)
    I = torch.eye(3, device=w.device, dtype=w.dtype)
    return I + a * K + b * (K @ K)


@dltyped()
def _compose_rotations(
    w: Annotated[torch.Tensor, FloatTensor["B S 3"]],
    R0: Annotated[torch.Tensor, FloatTensor["B 3 3"]],
) -> Annotated[torch.Tensor, FloatTensor["S B 3 3"]]:
    """Sequentially left-multiply per-step world-frame rotvec rotations onto ``R0``.

    Wrapped in :func:`torch.compile` (see ``_compose_rotations_compiled``) so the long
    chain of tiny per-step ops fuses into a few kernels for both the forward and the
    backward pass; run eagerly it dominates the guidance cost through launch overhead.
    """
    rotations = []
    R = R0
    for i in range(w.shape[1]):
        R = rodrigues(w[:, i]) @ R  # world-frame delta: left-multiply
        rotations.append(R)
    return torch.stack(rotations)


_compose_rotations_compiled = torch.compile(_compose_rotations)


@dltyped()
def make_transformation_matrix(
    R: Annotated[torch.Tensor, FloatTensor["B 3 3"]],
) -> Annotated[torch.Tensor, FloatTensor["B 4 4"]]:
    """Make a transformation matrix out of a 3x3 rotation matrix"""
    T = torch.eye(4).unsqueeze(0).expand(R.shape[0], -1, -1)  # (N, 4, 4)
    T[:, :3, :3] = R  # fill upper-left
    return T


@dltyped()
def make_batched_transformation_matrices(
    R: Annotated[torch.Tensor, FloatTensor["N 3 3"]],
) -> Annotated[torch.Tensor, FloatTensor["N 4 4"]]:
    """Make a batch of 4x4 homogeneous transforms from N 3x3 rotation matrices.

    Unlike :func:`make_transformation_matrix` each rotation gets its own row, so a
    batch of distinct rotations cannot alias through an expanded identity matrix.
    """
    T = R.new_zeros(R.shape[0], 4, 4)
    T[:, 3, 3] = 1.0
    T[:, :3, :3] = R
    return T


def read_eef_rot(sim_env: Any) -> torch.Tensor:
    """Get the orientation of the end effector"""
    robot = sim_env.robots[0]
    sim = robot.sim
    site = robot.eef_site_id
    site = (
        site["right"] if isinstance(site, dict) else site
    )  # robosuite version differences
    return sim.data.site_xmat[site].reshape(3, 3).copy()


def read_obj_rot(sim_env: Any, body_id: int):
    """Get the orientation of a body"""
    return (
        sim_env.sim.data._data.xmat[body_id].reshape(3, 3).copy()
    )  # same raw-mujoco handle as before


def resolve_body_id(sim_env: Any, place_object: str) -> int:
    """Find the mujoco body id of an object based on its name in the task"""
    model = sim_env.sim.model._model  # raw mujoco model; see the note on wrappers below

    # Case 1: already a robosuite/LIBERO object instance
    if hasattr(place_object, "root_body"):
        return model.body(place_object.root_body).id

    name = str(place_object)

    # Case 2: LIBERO object name, e.g. "akita_black_bowl_1"
    objs = getattr(sim_env, "objects_dict", {})
    if name in objs:
        return model.body(objs[name].root_body).id

    # Case 3: raw MuJoCo body name. LIBERO often suffixes root bodies (e.g. "<name>_main"),
    # so fall back to a prefix match.
    try:
        return model.body(name).id
    except KeyError:
        matches = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
            for i in range(model.nbody)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "").startswith(
                name
            )
        ]
        raise KeyError(
            f"No object/body '{name}'. Prefix matches: {matches}. "
            f"objects_dict keys: {list(objs)}"
        )


def body_subtree_ids(model: Any, root: int) -> set[int]:
    """Get all the child ids associated with a body in mujoco"""
    ids = {root}
    for b in range(model.nbody):
        p = b
        while p != 0:
            if p == root:
                ids.add(b)
                break
            p = model.body_parentid[p]
    return ids


def finger_body_ids(model, gripper_root_id):
    """Bodies in the gripper subtree whose name contains 'finger'. Print these to confirm for your gripper."""
    out = []
    for b in body_subtree_ids(model, gripper_root_id):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if "finger" in name:
            out.append(b)
    return out


def object_mesh(
    model: Any, data: Any, root_body_id: int, frame="body", collision=False
) -> trimesh.Geometry:
    """Merged mesh of an object. frame='body' -> object-local (static, compute once);
    frame='world' -> at the current sim pose."""
    bodies = body_subtree_ids(model, root_body_id)
    parts = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] not in bodies:
            continue
        # LIBERO/robosuite: visual geoms are group 1, collision geoms group 0. Pick one set.
        if (model.geom_group[g] == 0) != collision:
            continue
        gtype = model.geom_type[g]
        if gtype == mujoco.mjtGeom.mjGEOM_MESH:
            m = model.geom_dataid[g]
            v0, vn = model.mesh_vertadr[m], model.mesh_vertnum[m]
            f0, fn = model.mesh_faceadr[m], model.mesh_facenum[m]
            verts = model.mesh_vert[v0 : v0 + vn].copy()
            faces = model.mesh_face[f0 : f0 + fn].copy()
            tm = trimesh.Trimesh(verts, faces, process=False)
        elif gtype == mujoco.mjtGeom.mjGEOM_BOX:
            tm = trimesh.creation.box(extents=2 * model.geom_size[g])
        elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
            r, h = model.geom_size[g][:2]
            tm = trimesh.creation.cylinder(radius=r, height=2 * h)
        elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
            tm = trimesh.creation.icosphere(radius=model.geom_size[g][0])
        else:
            continue  # capsule/ellipsoid/etc: add if your objects use them

        # geom pose in world, from current sim state
        T = np.eye(4)
        T[:3, :3] = data.geom_xmat[g].reshape(3, 3)
        T[:3, 3] = data.geom_xpos[g]
        if frame == "body":
            Tb = np.eye(4)
            Tb[:3, :3] = data.xmat[root_body_id].reshape(3, 3)
            Tb[:3, 3] = data.xpos[root_body_id]
            T = np.linalg.inv(Tb) @ T
        tm.apply_transform(T)
        parts.append(tm)

    return trimesh.util.concatenate(parts) if parts else None


NOISE_MODES = ("repeat_full", "repeat_active", "chunk_active")


def latent_noise_dim(
    mode: str,
    *,
    max_action_dim: int = 32,
    action_dim: int = 7,
    n_action_steps: int = 10,
) -> int:
    """Return the flat latent-noise vector dimension for ``mode``."""
    if mode == "repeat_full":
        return max_action_dim
    if mode == "repeat_active":
        return action_dim
    if mode == "chunk_active":
        return n_action_steps * action_dim
    raise ValueError(f"Unknown noise mode {mode!r}; expected one of {NOISE_MODES}")


@dltyped()
def expand_latent_noise(
    w: Annotated[torch.Tensor, FloatTensor["B Dw"]],
    *,
    chunk_size: int = 50,
    max_action_dim: int = 32,
    action_dim: int = 7,
    n_action_steps: int = 10,
    mode: str = "repeat_full",
) -> Annotated[torch.Tensor, FloatTensor["B H Dm"]]:
    """Expand a flat latent-noise vector ``w`` into PI05's ``(B, chunk_size, max_action_dim)`` noise tensor."""
    expected_dim = latent_noise_dim(
        mode,
        max_action_dim=max_action_dim,
        action_dim=action_dim,
        n_action_steps=n_action_steps,
    )
    if w.shape[1] != expected_dim:
        raise ValueError(
            f"Expected latent noise dim {expected_dim} for mode={mode!r}, got {w.shape[1]}"
        )
    if n_action_steps > chunk_size:
        raise ValueError(
            f"n_action_steps ({n_action_steps}) cannot exceed chunk_size ({chunk_size})"
        )
    batch_size = w.shape[0]
    if mode == "repeat_full":
        return w[:, None, :].expand(batch_size, chunk_size, max_action_dim).contiguous()
    noise = torch.zeros(
        (batch_size, chunk_size, max_action_dim), device=w.device, dtype=w.dtype
    )
    if mode == "repeat_active":
        noise[:, :, :action_dim] = w[:, None, :]
        return noise
    # mode == "chunk_active"
    noise[:, :n_action_steps, :action_dim] = w.view(
        batch_size, n_action_steps, action_dim
    )
    return noise
