"""Pythonic access to the resting-rigid-bodies stable-face probability solver.

The C++ library computes, for a rigid body dropped onto a frictionless ground plane
under negligible momentum, the probability that it comes to rest on each face of its
convex hull. Probabilities are the Morse-Smale complex cell areas on the Gauss map
divided by ``4*pi``, so they sum to one up to numerical error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from dltype import Float64Tensor, Int64Tensor, dltyped

from . import _core

__all__ = [
    "DEFAULT_DOWN",
    "StabilityModel",
    "StablePlacement",
    "stable_placements_for_mesh",
]

DEFAULT_DOWN: tuple[float, float, float] = (0.0, -1.0, 0.0)
"""Gravity direction used by the C++ command line tool.

mujoco/robosuite worlds, where up is +Z, want ``(0.0, 0.0, -1.0)`` instead.
"""


@dataclass(frozen=True)
class StablePlacement:
    """Stable convex-hull faces of a shape with their resting probabilities.

    Attributes:
        probability: ``(K,)`` probability mass resting on each stable face.
        face_normal: ``(K, 3)`` outward-facing convex-hull face normals.
        hull_face_index: ``(K,)`` index of each face inside the convex hull mesh.
        transformation_matrix: ``(K, 4, 4)`` homogeneous transforms aligning each face
            normal with the requested ``down`` direction and seating the shape on the
            ground plane at height 0.
        center_of_mass: ``(3,)`` centre of mass the solver actually used.
        hull_face_count: number of convex-hull faces, unstable ones included.

    Note:
        With ``preprocess`` enabled the mesh is centred and rescaled before the solver
        runs, so ``transformation_matrix`` seats the *normalised* mesh, not the original
        one. Reapply the same scale and offset to a policy's object pose before
        composing transforms, or build the model with ``preprocess=False`` and an
        explicit ``com``.

    Note:
        Entries are per convex-hull *triangle*, not per planar face: the hull is built by
        Qhull, which does not merge coplanar facets. A square side supplied as two
        triangles therefore contributes two rows, each with roughly half that side's
        probability. Aggregate by ``face_normal`` when a policy wants one score per flat
        surface.
    """

    probability: Annotated[np.ndarray, Float64Tensor["K"]]
    face_normal: Annotated[np.ndarray, Float64Tensor["K 3"]]
    hull_face_index: Annotated[np.ndarray, Int64Tensor["K"]]
    transformation_matrix: Annotated[np.ndarray, Float64Tensor["K 4 4"]]
    center_of_mass: Annotated[np.ndarray, Float64Tensor["3"]]
    hull_face_count: int

    @property
    def count(self) -> int:
        """Number of stable faces."""
        return int(self.probability.shape[0])

    @property
    def total_probability(self) -> float:
        """Sum of the stable-face probabilities; should be one up to numerical error."""
        return float(self.probability.sum())

    def best(self) -> int:
        """Row of the most probable stable face.

        Raises:
            ValueError: if the shape has no stable faces.
        """
        if self.count == 0:
            raise ValueError("this shape has no stable faces")
        return int(np.argmax(self.probability))

    def top_k(self, k: int) -> StablePlacement:
        """The ``k`` most probable stable faces, ordered by decreasing probability.

        Args:
            k: How many faces to keep. Values above the stable-face count are clamped.
        """
        if k < 0:
            raise ValueError("k must be non-negative")
        order = np.argsort(self.probability)[::-1][:k]
        return _make_placement(
            probability=self.probability[order],
            face_normal=self.face_normal[order],
            hull_face_index=self.hull_face_index[order],
            transformation_matrix=self.transformation_matrix[order],
            center_of_mass=self.center_of_mass,
            hull_face_count=self.hull_face_count,
        )

    def to_json_dict(self) -> dict[str, Any]:
        """Serialise in the exact schema C++ ``save_probabilities_to_file`` writes.

        Keys are emitted in the alphabetical order that ``nlohmann::json`` uses, so the
        result compares equal to the command line tool's output.
        """
        faces = [
            {
                "face_normal": self.face_normal[i].tolist(),
                "hull_face_index": int(self.hull_face_index[i]),
                "probability": float(self.probability[i]),
                "transformation_matrix": self.transformation_matrix[i].tolist(),
            }
            for i in range(self.count)
        ]
        return {"stable_face_count": self.count, "stable_faces": faces}

    def save_json(self, path: str | Path) -> Path:
        """Write the probabilities as JSON, matching the C++ tool's 2-space layout."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(self.to_json_dict(), indent=2) + "\n", encoding="utf-8"
        )
        return out


@dltyped()
def _make_placement(
    probability: Annotated[np.ndarray, Float64Tensor["K"]],
    face_normal: Annotated[np.ndarray, Float64Tensor["K 3"]],
    hull_face_index: Annotated[np.ndarray, Int64Tensor["K"]],
    transformation_matrix: Annotated[np.ndarray, Float64Tensor["K 4 4"]],
    center_of_mass: Annotated[np.ndarray, Float64Tensor["3"]],
    hull_face_count: int,
) -> StablePlacement:
    """Build a :class:`StablePlacement`, validating shapes through dltype."""
    return StablePlacement(
        probability=probability,
        face_normal=face_normal,
        hull_face_index=hull_face_index,
        transformation_matrix=transformation_matrix,
        center_of_mass=center_of_mass,
        hull_face_count=hull_face_count,
    )


def _as_vector3(value: Any, name: str) -> np.ndarray:
    """Coerce ``value`` to a finite float64 3-vector."""
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (3,):
        raise ValueError(f"{name} must be a 3-element vector, got shape {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be finite")
    return vector


class StabilityModel:
    """Resting-stability model for one shape.

    Construction runs the convex hull, the solver precomputes and the Gauss-map
    boundary walk, which dominates the cost. Keep one model per shape and call
    :meth:`stable_placements` repeatedly rather than rebuilding per policy step.

    Args:
        mesh_path: Path to a triangle mesh readable by geometry-central (OBJ, OFF,
            PLY, ...). Mutually exclusive with ``vertices``/``faces``.
        vertices: ``(N, 3)`` vertex positions, for building a shape without a file.
        faces: ``(F, 3)`` zero-based vertex indices forming a closed manifold.
        com: Explicit centre of mass in the mesh frame. When omitted it is estimated
            from the mesh assuming uniform density.
        preprocess: Centre, normalise and triangulate the mesh first.
        triangulate: Split non-triangular faces during preprocessing.
        normalize: Rescale the mesh onto the unit box during preprocessing.
        orient_faces: Re-orient faces to be consistently outward facing.
        down: Gravity direction, used only for the returned transformation matrices.
        area_eps: Drop faces whose Gauss-map basin area is not above this threshold.
            The C++ tool compares against zero, which is also the default.

    Raises:
        TypeError: if the mesh source is not exactly one of the two supported forms.
        FileNotFoundError: if ``mesh_path`` does not name an existing file.
        ValueError: if an array, vector or face-index argument is malformed, or the
            supplied faces do not describe a closed manifold surface.
        RuntimeError: if the mesh file cannot be read or its convex hull is degenerate.

    Note:
        Hull construction is memory hungry. The pinned ``resting-rigid-bodies`` fork frees
        the point buffer and the throwaway ``SurfaceMesh`` that upstream ``get_convex_hull``
        leaks, worth about 1.5 MB per model on the 9,447-vertex ``kitten.obj``, and the
        bindings free everything they allocate themselves. A submodule checked out without
        that fix leaks again; see ``patches/resting-rigid-bodies-convex-hull-leak.md``.
    """

    def __init__(
        self,
        mesh_path: str | Path | None = None,
        *,
        vertices: Any = None,
        faces: Any = None,
        com: Any = None,
        preprocess: bool = True,
        triangulate: bool = True,
        normalize: bool = True,
        orient_faces: bool = True,
        down: Any = DEFAULT_DOWN,
        area_eps: float = 0.0,
    ) -> None:
        if (mesh_path is None) == (vertices is None):
            raise TypeError("pass exactly one of mesh_path or vertices/faces")
        if (vertices is None) != (faces is None):
            raise TypeError("vertices and faces must be given together")

        down_vector = _as_vector3(down, "down")
        if np.linalg.norm(down_vector) == 0.0:
            raise ValueError("down must be non-zero")

        options = _core.Options()
        options.preprocess = preprocess
        options.triangulate = triangulate
        options.normalize = normalize
        options.orient_faces = orient_faces
        options.area_eps = float(area_eps)
        options.down = down_vector
        if com is not None:
            options.has_com = True
            options.com = _as_vector3(com, "com")

        if mesh_path is not None:
            path = Path(mesh_path)
            if not path.is_file():
                raise FileNotFoundError(f"no mesh file at {path}")
            self._core_model = _core.StabilityModel.from_mesh_file(str(path), options)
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
            self._core_model = _core.StabilityModel.from_triangle_mesh(
                np.ascontiguousarray(vertex_array),
                np.ascontiguousarray(face_array, dtype=np.int32),
                options,
            )
            self._source = (
                f"<{vertex_array.shape[0]} vertices, {face_array.shape[0]} faces>"
            )

        self._result: StablePlacement | None = None

    @property
    def source(self) -> str:
        """Description of the mesh this model was built from."""
        return self._source

    def stable_placements(self) -> StablePlacement:
        """Stable faces with their resting probabilities, cached after first call."""
        if self._result is None:
            raw = self._core_model.stable_faces()
            count = int(np.asarray(raw.probability).shape[0])
            self._result = _make_placement(
                probability=np.array(raw.probability, dtype=np.float64, copy=True),
                face_normal=np.array(
                    raw.face_normal, dtype=np.float64, copy=True
                ).reshape(count, 3),
                hull_face_index=np.array(
                    raw.hull_face_index, dtype=np.int64, copy=True
                ),
                transformation_matrix=np.array(
                    raw.transformation_matrix, dtype=np.float64, copy=True
                ).reshape(count, 4, 4),
                center_of_mass=np.array(
                    raw.center_of_mass, dtype=np.float64, copy=True
                ),
                hull_face_count=int(raw.hull_face_count),
            )
        return self._result

    def probabilities(self) -> np.ndarray:
        """The ``(K,)`` stable-face probability vector."""
        return self.stable_placements().probability

    def __repr__(self) -> str:
        state = (
            "unsolved" if self._result is None else f"{self._result.count} stable faces"
        )
        return f"{type(self).__name__}(source={self._source!r}, {state})"


def stable_placements_for_mesh(mesh_path: str | Path, **kwargs: Any) -> StablePlacement:
    """One-shot convenience wrapper around :class:`StabilityModel` for a mesh file.

    Prefer constructing a :class:`StabilityModel` directly when the same shape is
    queried more than once, since construction holds the expensive precomputes.
    """
    return StabilityModel(mesh_path, **kwargs).stable_placements()
