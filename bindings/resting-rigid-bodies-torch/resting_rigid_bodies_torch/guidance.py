"""Differentiable PyTorch stability guidance for resting-rigid-bodies.

Given a 3D triangle mesh and a batch of ``(*batch, 4, 4)`` homogeneous pose matrices,
this module scores how close each pose's orientation is to a high-probability stable
resting orientation, with exact analytical gradients for classifier-based guidance of a
diffusion policy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import numpy as np
import torch
from dltype import FloatTensor, dltyped

from . import _core

__all__ = [
    "DEFAULT_DOWN",
    "StabilityGuidance",
    "stability_guidance_score",
]

DEFAULT_DOWN: tuple[float, float, float] = (0.0, -1.0, 0.0)
"""Gravity direction used by the C++ command line tool.

mujoco/robosuite worlds, where up is +Z, want ``(0.0, 0.0, -1.0)`` instead.
"""


class _StabilityScoreFunction(torch.autograd.Function):
    """Autograd bridge to the C++ vMF-mixture stability kernels.

    The C++ extension computes the forward score and the analytical pose gradient in a
    single pass; ``backward`` just scales the saved gradient by the upstream signal.
    """

    @staticmethod
    def forward(
        ctx: Any,
        pose: torch.Tensor,
        core_model: _core.GuidanceModel,
        beta: float,
    ) -> torch.Tensor:
        batch_shape = pose.shape[:-2]
        poses_flat = (
            pose.detach()
            .to(device="cpu", dtype=torch.float64)
            .reshape(-1, 16)
            .contiguous()
            .numpy()
        )
        result = core_model.evaluate_vmf_mixture(poses_flat, beta)

        scores = torch.from_numpy(np.ascontiguousarray(result.scores))
        scores = scores.reshape(batch_shape).to(dtype=pose.dtype, device=pose.device)

        grad_poses = torch.from_numpy(np.ascontiguousarray(result.grad_poses))
        grad_poses = grad_poses.reshape(*batch_shape, 4, 4).to(
            dtype=pose.dtype, device=pose.device
        )
        ctx.grad_poses = grad_poses
        return scores

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None, None]:
        grad_pose = grad_output.unsqueeze(-1).unsqueeze(-1) * ctx.grad_poses
        return grad_pose, None, None


class StabilityGuidance(torch.nn.Module):
    """Differentiable stability guidance module for a single object mesh.

    Construction runs the convex hull, the Gauss-map boundary walk and the stable-face
    probability solve, which dominates the cost. Keep one module per object and call it
    repeatedly rather than rebuilding per policy step.

    The forward pass returns a log-probability stability score
    ``S = log sum_k p_k exp(beta * n . n_k)`` where ``n = R^T down`` is the unit
    body-frame gravity direction, ``n_k`` are the stable face normals and ``p_k`` their
    resting probabilities. The gradient ``dS/dT`` is exact and tangent-projected, so
    ascending it rotates the object toward high-probability stable orientations.

    Args:
        mesh_path: Path to a triangle mesh readable by geometry-central (OBJ, OFF,
            PLY, ...). Mutually exclusive with ``vertices``/``faces``.
        vertices: ``(N, 3)`` vertex positions, for building a shape without a file.
        faces: ``(F, 3)`` zero-based vertex indices forming a closed manifold.
        com: Explicit centre of mass in the mesh frame. When omitted it is estimated
            from the mesh assuming uniform density.
        beta: vMF concentration (inverse temperature); larger sharpens the attraction
            to the most probable stable faces.
        preprocess: Centre, normalise and triangulate the mesh first.
        triangulate: Split non-triangular faces during preprocessing.
        normalize: Rescale the mesh onto the unit box during preprocessing.
        orient_faces: Re-orient faces to be consistently outward facing.
        down: World-frame gravity direction; the score measures alignment of
            ``R^T down`` with the stable face normals.
        area_eps: Drop faces whose Gauss-map basin area is not above this threshold.
        merge_coplanar: Merge coplanar stable hull triangles (Qhull splits planar
            polygon faces) into single faces by summing probabilities. The mixture
            score is invariant under this merge.
        coplanar_tol: Cosine threshold (``1 - cos``) for merging coplanar faces.

    Raises:
        TypeError: if the mesh source is not exactly one of the two supported forms.
        ValueError: if ``beta`` is not positive, or an array or vector argument is
            malformed, or the faces do not describe a closed manifold surface.
        FileNotFoundError: if ``mesh_path`` does not name an existing file.
        RuntimeError: if the mesh file cannot be read or its convex hull is degenerate.

    Note:
        With ``preprocess`` enabled the mesh is centred and rescaled before solving, so
        ``transformation_matrices`` seat the *normalised* mesh. Use ``preprocess=False``
        with an explicit ``com`` to stay in the original frame.
    """

    def __init__(
        self,
        mesh_path: str | Path | None = None,
        *,
        vertices: Any = None,
        faces: Any = None,
        com: Any = None,
        beta: float = 10.0,
        preprocess: bool = True,
        triangulate: bool = True,
        normalize: bool = True,
        orient_faces: bool = True,
        down: Any = DEFAULT_DOWN,
        area_eps: float = 0.0,
        merge_coplanar: bool = True,
        coplanar_tol: float = 1e-5,
    ) -> None:
        super().__init__()
        if (mesh_path is None) == (vertices is None):
            raise TypeError("pass exactly one of mesh_path or vertices/faces")
        if (vertices is None) != (faces is None):
            raise TypeError("vertices and faces must be given together")
        if not float(beta) > 0.0 or not np.isfinite(float(beta)):
            raise ValueError("beta must be a positive, finite concentration parameter")

        down_vector = _as_vector3(down, "down")
        if np.linalg.norm(down_vector) == 0.0:
            raise ValueError("down must be non-zero")

        options = _core.GuidanceOptions()
        options.preprocess = preprocess
        options.triangulate = triangulate
        options.normalize = normalize
        options.orient_faces = orient_faces
        options.area_eps = float(area_eps)
        options.down = down_vector
        options.merge_coplanar = merge_coplanar
        options.coplanar_tol = float(coplanar_tol)
        if com is not None:
            options.has_com = True
            options.com = _as_vector3(com, "com")

        if mesh_path is not None:
            path = Path(mesh_path)
            if not path.is_file():
                raise FileNotFoundError(f"no mesh file at {path}")
            self._core_model = _core.GuidanceModel.from_mesh_file(str(path), options)
            self._source = str(path)
        else:
            vertex_array = np.asarray(vertices, dtype=np.float64)
            if vertex_array.ndim != 2 or vertex_array.shape[1] != 3:
                raise ValueError(
                    f"vertices must have shape (N, 3), got {vertex_array.shape}"
                )
            if not np.all(np.isfinite(vertex_array)):
                raise ValueError("vertices must be finite")
            face_array = np.asarray(faces)
            if face_array.ndim != 2 or face_array.shape[1] != 3:
                raise ValueError(
                    f"faces must have shape (F, 3), got {face_array.shape}"
                )
            if not np.issubdtype(face_array.dtype, np.integer) and not np.all(
                face_array == np.floor(face_array)
            ):
                raise ValueError("faces must contain integer vertex indices")
            self._core_model = _core.GuidanceModel.from_triangle_mesh(
                np.ascontiguousarray(vertex_array),
                np.ascontiguousarray(face_array, dtype=np.int32),
                options,
            )
            self._source = (
                f"<{vertex_array.shape[0]} vertices, {face_array.shape[0]} faces>"
            )

        self._beta = float(beta)
        self._hull_face_count = int(self._core_model.hull_face_count)

        self.register_buffer(
            "probabilities",
            torch.from_numpy(
                np.array(self._core_model.probability, dtype=np.float64, copy=True)
            ),
        )
        self.register_buffer(
            "face_normals",
            torch.from_numpy(
                np.array(self._core_model.face_normal, dtype=np.float64, copy=True)
            ).reshape(-1, 3),
        )
        self.register_buffer(
            "transformation_matrices",
            torch.from_numpy(
                np.array(
                    self._core_model.transformation_matrix, dtype=np.float64, copy=True
                )
            ).reshape(-1, 4, 4),
        )
        self.register_buffer(
            "center_of_mass",
            torch.from_numpy(
                np.array(self._core_model.center_of_mass, dtype=np.float64, copy=True)
            ),
        )
        self.register_buffer(
            "down",
            torch.from_numpy(
                np.array(self._core_model.down, dtype=np.float64, copy=True)
            ),
        )

    @property
    def source(self) -> str:
        """Description of the mesh this model was built from."""
        return self._source

    @property
    def beta(self) -> float:
        """vMF concentration parameter (inverse temperature)."""
        return self._beta

    @beta.setter
    def beta(self, value: float) -> None:
        if not float(value) > 0.0 or not np.isfinite(float(value)):
            raise ValueError("beta must be a positive, finite concentration parameter")
        self._beta = float(value)

    @property
    def hull_face_count(self) -> int:
        """Total convex-hull face count before filtering and merging."""
        return self._hull_face_count

    @property
    def stable_face_count(self) -> int:
        """Number of stable faces (or merged planar clusters)."""
        return int(self.probabilities.shape[0])

    def most_stable_pose(self) -> torch.Tensor:
        """``(4, 4)`` resting transformation of the most probable stable face."""
        if self.stable_face_count == 0:
            raise ValueError("this shape has no stable faces")
        return self.transformation_matrices[int(torch.argmax(self.probabilities))]

    @dltyped()
    def forward(
        self, pose: Annotated[torch.Tensor, FloatTensor["*batch 4 4"]]
    ) -> Annotated[torch.Tensor, FloatTensor["*batch"]]:
        """Compute the differentiable stability score for one or more 4x4 poses.

        Args:
            pose: Homogeneous pose matrices with arbitrary leading batch dimensions.

        Returns:
            Stability score per pose with shape ``(*batch,)``; differentiable w.r.t.
            ``pose`` with the exact tangent-projected analytical gradient.
        """
        return _StabilityScoreFunction.apply(pose, self._core_model, self._beta)

    @dltyped()
    def score_and_grad(
        self, pose: Annotated[torch.Tensor, FloatTensor["*batch 4 4"]]
    ) -> tuple[
        Annotated[torch.Tensor, FloatTensor["*batch"]],
        Annotated[torch.Tensor, FloatTensor["*batch 4 4"]],
    ]:
        """Score and its analytical gradient, for direct classifier-guidance loops.

        Unlike :meth:`forward` this never threads through the autograd graph, so the
        returned gradient is safe to use inside ``torch.no_grad`` sampling loops.

        Args:
            pose: Homogeneous pose matrices with arbitrary leading batch dimensions.

        Returns:
            Tuple ``(score, grad_pose)`` of shape ``(*batch,)`` and ``(*batch, 4, 4)``.
        """
        leaf = pose.detach().clone().requires_grad_(True)
        score = _StabilityScoreFunction.apply(leaf, self._core_model, self._beta)
        grad = torch.autograd.grad(score.sum(), leaf)[0]
        return score.detach(), grad

    def extra_repr(self) -> str:
        return f"source={self._source!r}, beta={self._beta!r}, stable_faces={self.stable_face_count}"


def stability_guidance_score(
    model: StabilityGuidance, pose: torch.Tensor
) -> torch.Tensor:
    """Functional form of :meth:`StabilityGuidance.forward`.

    Args:
        model: Constructed guidance module supplying the stable faces.
        pose: Homogeneous pose matrices with shape ``(*batch, 4, 4)``.

    Returns:
        Differentiable stability score with shape ``(*batch,)``.
    """
    return model(pose)


def _as_vector3(value: Any, name: str) -> np.ndarray:
    """Coerce ``value`` to a finite float64 3-vector."""
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (3,):
        raise ValueError(f"{name} must be a 3-element vector, got shape {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be finite")
    return vector
