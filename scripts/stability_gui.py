"""Interactive Viser explorer for the differentiable resting-stability score.

Loads a mesh, builds a :class:`resting_rigid_bodies_torch.StabilityGuidance` model, and
renders the object at the centre of the scene together with a live readout of the score

    S(R) = log sum_k p_k exp(beta * n . n_k),   n = R^T down,

and of the analytical gradient that drives classifier guidance.

The score landscape is painted on a sphere that is rigidly attached to the object, so the
world's gravity direction always pierces it at the same screen-bottom point. A marker
sits at that piercing point and an arrow shows which way it rolls when you ascend: that
is the gradient, and the arrows on the sphere are the same field everywhere else. Drag
the gizmo to feel the landscape, or hit auto-ascent to watch the object rotate into a
stable face.

Run with::

    uv run scripts/stability_gui.py
    uv run scripts/stability_gui.py --mesh resting-rigid-bodies/examples/D3_kitten/kitten.obj --beta 25
"""

from __future__ import annotations

import argparse
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
import trimesh
import viser
import viser.transforms as vtf
from dltype import FloatTensor, dltyped
from matplotlib import colormaps
from resting_rigid_bodies_torch import StabilityGuidance

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MESH = (
    REPO_ROOT / "resting-rigid-bodies" / "examples" / "D3_kitten" / "kitten.obj"
)

OBJECT_COLOR: tuple[int, int, int] = (232, 190, 145)
GHOST_COLOR: tuple[int, int] = (90, 200, 255)
GRADIENT_COLOR: tuple[int, int] = (255, 80, 50)
GRAVITY_COLOR: tuple[int, int] = (250, 220, 40)
TRAIL_COLOR: tuple[int, int] = (255, 255, 255)
SCORE_COLOR_MAP = colormaps["turbo"]

RESOLUTIONS: dict[str, int] = {"Low": 600, "Medium": 2500, "High": 8000}
TRAIL_LIMIT = 400


# --------------------------------------------------------------------------------------
# Geometry and score-field helpers
# --------------------------------------------------------------------------------------


def load_solver_frame(mesh_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load ``mesh_path`` in the centred, normalised frame the C++ solver works in.

    Mirrors ``preprocess_mesh(..., normalize=True)`` followed by the centre-of-mass shift
    in ``GuidanceModel::finalize``, so poses produced by the model (including
    ``transformation_matrices``) apply directly to the returned vertices.

    Args:
        mesh_path: Path to the mesh file.

    Returns:
        ``(vertices, faces)`` as float64 ``(N, 3)`` and int32 ``(F, 3)`` arrays.
    """
    mesh = trimesh.load(mesh_path, process=True)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"{mesh_path} did not load as a single triangle mesh")

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    centre = vertices.mean(axis=0)
    vertices = vertices - centre
    radius = float(np.linalg.norm(vertices, axis=1).max())
    vertices /= radius
    centre_of_mass = (np.asarray(mesh.center_mass, dtype=np.float64) - centre) / radius
    vertices -= centre_of_mass
    return vertices, np.asarray(mesh.faces, dtype=np.int32)


def fibonacci_sphere(count: int) -> np.ndarray:
    """Return ``(count, 3)`` unit directions spread as evenly as possible over S^2."""
    index = np.arange(count, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * index / count)
    theta = np.pi * (3.0 - np.sqrt(5.0)) * index
    return np.stack(
        [
            np.cos(theta) * np.sin(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(phi),
        ],
        axis=1,
    )


@dltyped()
def score_field(
    directions: Annotated[torch.Tensor, FloatTensor["N 3"]],
    log_probability: Annotated[torch.Tensor, FloatTensor["K"]],
    face_normals: Annotated[torch.Tensor, FloatTensor["K 3"]],
    beta: float,
) -> tuple[
    Annotated[torch.Tensor, FloatTensor["N"]],
    Annotated[torch.Tensor, FloatTensor["N 3"]],
]:
    """Evaluate the vMF-mixture score and its tangent gradient at many probe directions.

    Same maths as the C++ ``GuidanceModel::evaluate``, but vectorised over probe
    directions instead of poses, which is what lets the whole landscape be drawn at once.

    Args:
        directions: ``(N, 3)`` unit probe directions in the body frame.
        log_probability: ``(K,)`` log resting probabilities.
        face_normals: ``(K, 3)`` stable face normals in the body frame.
        beta: vMF concentration parameter.

    Returns:
        ``(scores, gradients)`` of shape ``(N,)`` and ``(N, 3)``; the gradients are
        tangent to the sphere at each probe direction.
    """
    logits = log_probability + beta * (directions @ face_normals.T)
    scores = torch.logsumexp(logits, dim=-1)
    responsibilities = torch.softmax(logits, dim=-1)
    mean_normal = responsibilities @ face_normals
    radial = (mean_normal * directions).sum(dim=-1, keepdim=True)
    return scores, beta * (mean_normal - directions * radial)


def responsibilities_at(
    normal: np.ndarray,
    log_probability: np.ndarray,
    face_normals: np.ndarray,
    beta: float,
) -> np.ndarray:
    """Return the ``(K,)`` softmax mixture weights at one body-frame direction."""
    logits = log_probability + beta * (face_normals @ normal)
    logits = logits - logits.max()
    weights = np.exp(logits)
    return weights / weights.sum()


def _pose_of(rotation: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Assemble a ``(4, 4)`` pose from a ``(3, 3)`` rotation and a ``(3,)`` translation."""
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rotation
    pose[:3, 3] = position
    return pose


def project_to_so3(rotation: torch.Tensor) -> torch.Tensor:
    """Return the nearest proper rotation; the retraction used for gradient ascent."""
    left, _, right_transposed = torch.linalg.svd(rotation)
    reflection = float(torch.sign(torch.linalg.det(left @ right_transposed)))
    correction = torch.diag(torch.tensor([1.0, 1.0, reflection], dtype=rotation.dtype))
    return left @ correction @ right_transposed


# --------------------------------------------------------------------------------------
# Application
# --------------------------------------------------------------------------------------


@dataclass
class DisplayOptions:
    """Which optional overlays are currently switched on."""

    score_sphere: bool = True
    flow_arrows: bool = True
    stable_normals: bool = True
    gravity_axis: bool = True
    trail: bool = True
    ghost: bool = True


class StabilityExplorer:
    """Viser-backed interactive view of one stability model and one posed object.

    Args:
        server: Viser server to publish to.
        model: Constructed guidance model supplying stable faces and probabilities.
        vertices: ``(N, 3)`` mesh vertices in the solver frame.
        faces: ``(F, 3)`` triangle indices.
        down: ``(3,)`` unit world-frame gravity direction.
        sphere_radius: Radius of the score-landscape sphere, in metres.
        resolution: Number of sphere probe points.
        learning_rate: Step size for gradient ascent.
    """

    def __init__(
        self,
        server: viser.ViserServer,
        model: StabilityGuidance,
        vertices: np.ndarray,
        faces: np.ndarray,
        down: np.ndarray,
        sphere_radius: float,
        resolution: int,
        learning_rate: float,
    ) -> None:
        self.server = server
        self.model = model
        self.vertices = vertices
        self.faces = faces
        self.down = down / np.linalg.norm(down)
        self.sphere_radius = sphere_radius
        self.learning_rate = learning_rate

        self._lock = threading.Lock()
        self._rotation = vtf.SO3.identity()
        self._position = np.array([0.0, 0.0, sphere_radius + 0.25])
        self._trail: list[np.ndarray] = []
        self._ghost_face: int | None = None
        self._programmatic_gizmo = False
        self._running = False
        self._options = DisplayOptions()
        self._field_range = (0.0, 1.0)
        self._field_max_gradient = 1.0

        self._probabilities = model.probabilities.numpy().astype(np.float64)
        self._log_probability = np.log(self._probabilities)
        self._face_normals = model.face_normals.numpy().astype(np.float64)
        self._transforms = model.transformation_matrices.numpy().astype(np.float64)

        self._build_scene()
        self._build_gui()
        self.rebuild_score_field(resolution)
        self.refresh()

    # -- scene --------------------------------------------------------------------------

    def _build_scene(self) -> None:
        """Create the static scene: floor, gizmo-driven object, score sphere, ghost."""
        self.server.scene.set_up_direction("+z" if self.down[2] < 0.0 else "+y")
        self.server.scene.add_grid(
            "/floor",
            width=12.0,
            height=12.0,
            plane="xy",
            cell_size=0.25,
            section_size=1.0,
            infinite_grid=True,
        )
        self.server.scene.world_axes.visible = True

        self.gizmo = self.server.scene.add_transform_controls("/object", scale=0.6)
        self.server.scene.add_mesh_simple(
            "/object/mesh",
            vertices=self.vertices,
            faces=self.faces,
            color=OBJECT_COLOR,
        )
        self.server.scene.add_frame(
            "/object/axes", show_axes=True, axes_length=0.45, axes_radius=0.012
        )
        self.score_label = self.server.scene.add_label(
            "/object/label",
            text="",
            position=(0.0, 0.0, self.sphere_radius + 0.2),
        )
        self.server.scene.add_line_segments(
            "/object/trail",
            points=np.zeros((0, 2, 3), dtype=np.float64),
            colors=TRAIL_COLOR,
            thickness=0.006,
        )

        self.gravity_arrow = self.server.scene.add_arrows(
            "/scene/gravity",
            points=np.array(
                [[[0.0, 0.0, 0.0], (self.down * self.sphere_radius).tolist()]]
            ),
            colors=GRAVITY_COLOR,
            shaft_radius=0.012,
            head_radius=0.04,
            head_length=0.09,
            position=tuple(self._position.tolist()),
        )
        self.server.scene.add_mesh_simple(
            "/ghost/mesh", vertices=self.vertices, faces=self.faces, color=GHOST_COLOR
        )
        self.server.scene.add_frame("/ghost/frame", show_axes=False)

    def rebuild_score_field(self, resolution: int) -> None:
        """Repaint the score sphere and its ascent-flow arrows for the current ``beta``.

        The landscape depends only on ``beta`` and the stable faces, never on the pose,
        so it lives in the body frame and only needs rebuilding when ``beta`` changes.

        Args:
            resolution: Number of probe directions on the sphere.
        """
        directions = fibonacci_sphere(resolution)
        scores, gradients = score_field(
            torch.from_numpy(directions),
            torch.from_numpy(self._log_probability),
            torch.from_numpy(self._face_normals),
            self.model.beta,
        )
        scores = scores.numpy()
        gradients = gradients.numpy()

        low, high = float(scores.min()), float(scores.max())
        normalised = (scores - low) / max(high - low, 1e-12)
        colors = (SCORE_COLOR_MAP(normalised)[:, :3] * 255.0).astype(np.uint8)

        self.server.scene.remove_by_name("/object/field")
        self.server.scene.add_point_cloud(
            "/object/field",
            points=self.sphere_radius * directions,
            colors=colors,
            point_size=0.03,
            point_shape="circle",
            visible=self._options.score_sphere,
        )

        stride = max(int(np.ceil(resolution / 350.0)), 1)
        flow = directions[::stride]
        flow_gradient = gradients[::stride]
        norms = np.linalg.norm(flow_gradient, axis=1, keepdims=True)
        unit = flow_gradient / np.maximum(norms, 1e-12)
        lengths = 0.5 * np.tanh(2.0 * norms / max(float(norms.max()), 1e-12))
        starts = self.sphere_radius * flow
        self.server.scene.remove_by_name("/object/flow")
        self.server.scene.add_arrows(
            "/object/flow",
            points=np.stack([starts, starts + unit * lengths], axis=1),
            colors=colors[::stride],
            shaft_radius=0.006,
            head_radius=0.018,
            head_length=0.05,
            visible=self._options.flow_arrows,
        )

        self._field_range = (low, high)
        self._field_max_gradient = float(norms.max())

    def _apply_pose(self) -> None:
        """Push the stored pose to the gizmo; scene children follow through the tree."""
        self._programmatic_gizmo = True
        self.gizmo.wxyz = tuple(self._rotation.wxyz.tolist())
        self.gizmo.position = tuple(self._position.tolist())
        self._programmatic_gizmo = False

    def set_pose(self, rotation: vtf.SO3, position: np.ndarray | None = None) -> None:
        """Set the object pose and refresh every dependent overlay.

        Args:
            rotation: Body-to-world rotation.
            position: Optional new ``(3,)`` body-origin position.
        """
        with self._lock:
            self._rotation = rotation
            if position is not None:
                self._position = np.asarray(position, dtype=np.float64)
            self._apply_pose()
        self.refresh()

    def reset_trail(self) -> None:
        """Forget the recorded ascent path."""
        with self._lock:
            self._trail.clear()
        self.refresh()

    # -- per-frame state ----------------------------------------------------------------

    def pose_matrix(self) -> np.ndarray:
        """Return the current ``(4, 4)`` body-to-world homogeneous pose."""
        return _pose_of(self._rotation.as_matrix(), self._position)

    def _sync_from_gizmo(self) -> None:
        """Adopt the pose the user dragged the gizmo into."""
        with self._lock:
            self._rotation = vtf.SO3(np.asarray(self.gizmo.wxyz, dtype=np.float64))
            self._position = np.asarray(self.gizmo.position, dtype=np.float64)
        self.refresh()

    def refresh(self) -> None:
        """Recompute score and gradient through the torch operator, then redraw."""
        with self._lock:
            rotation = self._rotation.as_matrix().copy()
            position = self._position.copy()

        score, gradient = self.model.score_and_grad(
            torch.from_numpy(_pose_of(rotation, position))[None]
        )
        score = float(score.item())
        gradient_rotation = gradient[0, :3, :3].numpy()
        gradient_norm = float(np.linalg.norm(gradient_rotation))

        normal = rotation.T @ self.down
        weights = responsibilities_at(
            normal, self._log_probability, self._face_normals, self.model.beta
        )
        alignment = self._face_normals @ normal
        best = int(np.argmax(weights))

        self._draw_ascent_marker(rotation, position, gradient_rotation)
        self._draw_stable_normals(weights)
        self._draw_trail(normal)
        self._draw_ghost(best)
        self._paint_marker(score, position)

        self.gravity_arrow.visible = self._options.gravity_axis
        self.gravity_arrow.position = tuple(position.tolist())
        self.score_label.text = (
            f"S = {score:.3f}   cos to face {best} = {float(alignment[best]):.3f}"
            f"   ||dS/dR|| = {gradient_norm:.3f}"
        )
        self._write_readout(score, weights, alignment, gradient_norm, best)

    def _draw_ascent_marker(
        self,
        rotation: np.ndarray,
        position: np.ndarray,
        gradient_rotation: np.ndarray,
    ) -> None:
        """Draw the roll direction of the marker sitting at the bottom of the sphere.

        Because ``dS/dR = down * (dS/du)^T``, multiplying the pose gradient by ``down``
        recovers the tangent ascent direction ``dS/du`` in the body frame.
        """
        ascent_body = gradient_rotation @ self.down
        normal = rotation.T @ self.down
        ascent_body -= normal * float(ascent_body @ normal)
        ascent_world = rotation @ ascent_body
        ascent_world -= self.down * float(ascent_world @ self.down)
        ascent_norm = float(np.linalg.norm(ascent_world))

        anchor = position + self.sphere_radius * self.down
        self.server.scene.remove_by_name("/scene/ascent")

        if ascent_norm > 1e-9:
            length = 0.65 * np.tanh(ascent_norm / max(self._field_max_gradient, 1e-12))
            tip = anchor + ascent_world * (length / ascent_norm)
        else:
            tip = anchor
        self.server.scene.add_arrows(
            "/scene/ascent",
            points=np.array([[anchor.tolist(), tip.tolist()]], dtype=np.float64),
            colors=GRADIENT_COLOR,
            shaft_radius=0.016,
            head_radius=0.055,
            head_length=0.11,
        )

    def _paint_marker(self, score: float, position: np.ndarray) -> None:
        """Colour the bottom-of-sphere marker by how stable the current pose is."""
        low, high = self._field_range
        normalised = float(np.clip((score - low) / max(high - low, 1e-12), 0.0, 1.0))
        color = tuple(
            int(c) for c in SCORE_COLOR_MAP(np.array([normalised]))[0][:3] * 255.0
        )
        self.server.scene.remove_by_name("/scene/ball")
        self.server.scene.add_icosphere(
            "/scene/ball",
            radius=0.055,
            color=color,
            subdivisions=3,
            position=tuple((position + self.sphere_radius * self.down).tolist()),
        )

    def _draw_stable_normals(self, weights: np.ndarray) -> None:
        """Draw one body-frame arrow per stable face, brightened by its responsibility."""
        self.server.scene.remove_by_name("/scene/stable_normals")
        self.server.scene.remove_by_name("/object/stable_normals")
        if not self._options.stable_normals:
            return
        peak = float(weights.max())
        for index in range(self._face_normals.shape[0]):
            strength = float(weights[index]) / max(peak, 1e-9)
            color = tuple(
                int(30.0 + 225.0 * strength * component)
                for component in (0.35, 0.85, 1.0)
            )
            self.server.scene.add_arrows(
                f"/object/stable_normals/{index}",
                points=np.array(
                    [
                        [
                            [0.0, 0.0, 0.0],
                            (self.sphere_radius * self._face_normals[index]).tolist(),
                        ]
                    ]
                ),
                colors=color,
                shaft_radius=0.008,
                head_radius=0.03,
                head_length=0.08,
            )

    def _draw_trail(self, normal: np.ndarray) -> None:
        """Append the current body-frame gravity direction to the ascent path."""
        if self._options.trail:
            with self._lock:
                self._trail.append(normal.copy())
                del self._trail[:-TRAIL_LIMIT]
                path = np.asarray(self._trail, dtype=np.float64) * self.sphere_radius
        else:
            path = np.zeros((0, 3), dtype=np.float64)
        self.server.scene.remove_by_name("/object/trail")
        if path.shape[0] > 1:
            self.server.scene.add_line_segments(
                "/object/trail",
                points=np.stack([path[:-1], path[1:]], axis=1),
                colors=TRAIL_COLOR,
                thickness=0.006,
            )

    def _draw_ghost(self, best: int) -> None:
        """Show the resting transform of the face the mixture currently favours."""
        if not self._options.ghost:
            self.server.scene.remove_by_name("/ghost/mesh")
            self.server.scene.remove_by_name("/ghost/frame")
            self._ghost_face = None
            return
        if self._ghost_face == best:
            return
        self._ghost_face = best
        transform = self._transforms[best]
        wxyz = tuple(vtf.SO3.from_matrix(transform[:3, :3]).wxyz.tolist())
        translation = tuple(transform[:3, 3].tolist())
        self.server.scene.remove_by_name("/ghost/mesh")
        self.server.scene.remove_by_name("/ghost/frame")
        self.server.scene.add_mesh_simple(
            "/ghost/mesh",
            vertices=self.vertices,
            faces=self.faces,
            color=GHOST_COLOR,
            opacity=0.18,
            wxyz=wxyz,
            position=translation,
        )
        self.server.scene.add_frame(
            "/ghost/frame",
            show_axes=True,
            axes_length=0.5,
            axes_radius=0.015,
            wxyz=wxyz,
            position=translation,
        )

    def _write_readout(
        self,
        score: float,
        weights: np.ndarray,
        alignment: np.ndarray,
        gradient_norm: float,
        best: int,
    ) -> None:
        """Refresh the score panel in the side bar."""
        low, high = self._field_range
        rows = [
            f"**score** `S = {score:.4f}` over range `{low:.2f} .. {high:.2f}`",
            f"**gradient** `||dS/dR|| = {gradient_norm:.4f}`, pulling toward face **{best}**",
            "",
            "| k | p_k | w_k | n . n_k |",
            "| --- | --- | --- | --- |",
        ] + [
            f"| {index}{' **(target)**' if index == best else ''} "
            f"| {self._probabilities[index]:.3f} | {weights[index]:.3f} "
            f"| {alignment[index]:+.3f} |"
            for index in range(self._probabilities.shape[0])
        ]
        self.readout.content = "\n".join(rows)
        self.progress.value = float(
            np.clip((score - low) / max(high - low, 1e-12), 0.0, 1.0)
        )

    # -- interaction --------------------------------------------------------------------

    def ascend_step(self) -> float:
        """Take one gradient-ascent step with an SO(3) retraction; return the score."""
        pose = torch.from_numpy(self.pose_matrix())
        score, gradient = self.model.score_and_grad(pose[None])
        gradient_rotation = gradient[0, :3, :3]
        if self._normalize_step.value:
            gradient_rotation = gradient_rotation / max(
                float(torch.linalg.norm(gradient_rotation)), 1e-12
            )
        stepped = project_to_so3(
            torch.from_numpy(self._rotation.as_matrix())
            + self.learning_rate * gradient_rotation
        )
        self.set_pose(vtf.SO3.from_matrix(stepped.numpy()))
        return float(score.item())

    def randomize(self, seed: int | None = None) -> None:
        """Drop the object in a uniformly random orientation."""
        rotation = vtf.SO3.sample_uniform(np.random.default_rng(seed))
        self.reset_trail()
        self.set_pose(rotation)

    def snap_to_most_stable(self) -> None:
        """Teleport onto the resting transform of the most probable stable face."""
        transform = self._transforms[int(np.argmax(self._probabilities))]
        self.reset_trail()
        self.set_pose(
            vtf.SO3.from_matrix(transform[:3, :3]),
            transform[:3, 3] + np.array([0.0, 0.0, 0.25]),
        )

    def rest_on_floor(self) -> None:
        """Lower the object until its lowest vertex touches the grid."""
        height = float((self.vertices @ self._rotation.as_matrix().T)[:, 2].min())
        position = self._position.copy()
        position[2] -= height
        self.set_pose(self._rotation, position)

    def _build_gui(self) -> None:
        """Create the side-bar controls and wire every callback up."""
        with self.server.gui.add_folder("Stability"):
            self.readout = self.server.gui.add_markdown("")
            self.progress = self.server.gui.add_progress_bar(0.0)

        with self.server.gui.add_folder("Guidance"):
            self.beta_slider = self.server.gui.add_slider(
                "beta (concentration)",
                0.5,
                60.0,
                0.5,
                self.model.beta,
                hint="Sharpness of the vMF mixture; low beta washes the landscape flat.",
            )
            self.lr_slider = self.server.gui.add_slider(
                "ascent step size", 0.001, 0.2, 0.001, self.learning_rate
            )
            self._normalize_step = self.server.gui.add_checkbox(
                "unit-normalise step", True, hint="Fixed rotation angle per step."
            )
            self.run_checkbox = self.server.gui.add_checkbox("auto-ascent", False)
            self.step_button = self.server.gui.add_button("Ascent step")
            self.random_button = self.server.gui.add_button("Random tilt")
            self.stable_button = self.server.gui.add_button("Snap to most stable")
            self.floor_button = self.server.gui.add_button("Rest on floor")
            self.clear_button = self.server.gui.add_button("Clear trail")

        with self.server.gui.add_folder("Overlays"):
            self.sphere_checkbox = self.server.gui.add_checkbox("score sphere", True)
            self.flow_checkbox = self.server.gui.add_checkbox("ascent flow", True)
            self.normals_checkbox = self.server.gui.add_checkbox("stable normals", True)
            self.gravity_checkbox = self.server.gui.add_checkbox("gravity axis", True)
            self.trail_checkbox = self.server.gui.add_checkbox("trail", True)
            self.ghost_checkbox = self.server.gui.add_checkbox("target ghost", True)
            self.resolution_dropdown = self.server.gui.add_dropdown(
                "sphere resolution", tuple(RESOLUTIONS), initial_value="Medium"
            )

        @self.gizmo.on_update
        def _on_gizmo(_: object) -> None:
            if not self._programmatic_gizmo:
                self._sync_from_gizmo()

        @self.beta_slider.on_update
        def _on_beta(event: object) -> None:
            self.model.beta = float(getattr(event, "value", self.model.beta))
            self.rebuild_score_field(RESOLUTIONS[self.resolution_dropdown.value])
            self.refresh()

        @self.lr_slider.on_update
        def _on_lr(event: object) -> None:
            self.learning_rate = float(getattr(event, "value", self.learning_rate))

        @self.resolution_dropdown.on_update
        def _on_resolution(event: object) -> None:
            value = str(getattr(event, "value", "Medium"))
            self.rebuild_score_field(RESOLUTIONS[value])
            self.refresh()

        self._bind_visibility(self.sphere_checkbox, "score_sphere", "/object/field")
        self._bind_visibility(self.flow_checkbox, "flow_arrows", "/object/flow")
        self._bind_visibility(self.normals_checkbox, "stable_normals", None)
        self._bind_visibility(self.gravity_checkbox, "gravity_axis", None)
        self._bind_visibility(self.trail_checkbox, "trail", None)
        self._bind_visibility(self.ghost_checkbox, "ghost", None)

        @self.step_button.on_click
        def _on_step(_: object) -> None:
            self.ascend_step()

        @self.random_button.on_click
        def _on_random(_: object) -> None:
            self.randomize()

        @self.stable_button.on_click
        def _on_stable(_: object) -> None:
            self.snap_to_most_stable()

        @self.floor_button.on_click
        def _on_floor(_: object) -> None:
            self.rest_on_floor()

        @self.clear_button.on_click
        def _on_clear(_: object) -> None:
            self.reset_trail()

        @self.run_checkbox.on_update
        def _on_run(_: object) -> None:
            self._running = bool(self.run_checkbox.value)

        threading.Thread(target=self._ascent_loop, daemon=True).start()

    def _bind_visibility(
        self, checkbox: viser.GuiCheckboxHandle, attribute: str, node_name: str | None
    ) -> None:
        """Mirror one overlay checkbox onto its node or onto a redraw."""

        @checkbox.on_update
        def _(_: object) -> None:
            setattr(self._options, attribute, bool(checkbox.value))
            if node_name is not None:
                handle = self.server.scene.get_handle_by_name(node_name)
                if handle is not None:
                    handle.visible = bool(checkbox.value)
            self.refresh()

    def _ascent_loop(self) -> None:
        """Step the pose at ~60 Hz while the auto-ascent checkbox is on."""
        while True:
            if self._running:
                self.ascend_step()
                time.sleep(1.0 / 60.0)
            else:
                time.sleep(0.05)


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse command line options."""
    parser = argparse.ArgumentParser(
        description="Interactive Viser explorer for the resting-stability score."
    )
    parser.add_argument("--mesh", type=Path, default=DEFAULT_MESH, help="Mesh to load.")
    parser.add_argument("--port", type=int, default=8080, help="Viser port.")
    parser.add_argument("--beta", type=float, default=10.0, help="vMF concentration.")
    parser.add_argument("--lr", type=float, default=0.05, help="Ascent step size.")
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random tilt seed for the drop-in pose; negative keeps the identity pose.",
    )
    parser.add_argument(
        "--up",
        choices=("z", "y"),
        default="z",
        help="World up axis; gravity is its negation (mujoco/robosuite use +z).",
    )
    parser.add_argument(
        "--resolution",
        choices=tuple(RESOLUTIONS),
        default="Medium",
        help="Score sphere probe density.",
    )
    parser.add_argument(
        "--no-preprocess",
        action="store_true",
        help="Skip mesh centring/normalisation in both the solver and the display.",
    )
    parser.add_argument(
        "--com", type=float, nargs=3, default=None, help="Explicit centre of mass."
    )
    return parser.parse_args()


def main() -> None:
    """Build the model, publish the scene, and block until interrupted."""
    args = parse_args()
    up = np.array([0.0, 0.0, 1.0]) if args.up == "z" else np.array([0.0, 1.0, 0.0])
    down = -up

    print(f"loading {args.mesh}")
    model = StabilityGuidance(
        mesh_path=args.mesh,
        beta=args.beta,
        down=down,
        preprocess=not args.no_preprocess,
        com=args.com,
    )
    if args.no_preprocess:
        mesh = trimesh.load(args.mesh, process=True)
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int32)
    else:
        vertices, faces = load_solver_frame(args.mesh)
    probabilities = np.sort(model.probabilities.numpy())[::-1]
    print(
        f"{model.stable_face_count} stable faces out of {model.hull_face_count} hull "
        f"faces, p = {np.array2string(probabilities, precision=3)}"
    )

    server = viser.ViserServer(port=args.port)
    server.initial_camera.position = (3.6, -3.6, 2.4)
    server.initial_camera.look_at = (0.0, 0.0, 1.0)
    explorer = StabilityExplorer(
        server=server,
        model=model,
        vertices=vertices,
        faces=faces,
        down=down,
        sphere_radius=1.55,
        resolution=RESOLUTIONS[args.resolution],
        learning_rate=args.lr,
    )
    if args.seed >= 0:
        explorer.randomize(seed=args.seed)
    print(f"stable-placement guidance explorer on http://localhost:{server.get_port()}")
    server.sleep_forever()


if __name__ == "__main__":
    main()
