"""Tests for the resting-rigid-bodies Python bindings.

Analytic shapes (regular tetrahedron, axis-aligned box) carry exact expected
probabilities by symmetry, so the solver itself is checked rather than just its
self-consistency.
"""

from __future__ import annotations

import gc
import json
import os
import resource
import subprocess
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from resting_rigid_bodies import (
    StabilityModel,
    StablePlacement,
    stable_placements_for_mesh,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
RRB_DIR = REPO_ROOT / "resting-rigid-bodies"

# Path to a drop_probs binary built with the same options as the bindings; see
# test_matches_command_line_tool.
DROP_PROBS = os.environ.get("RRB_DROP_PROBS", "")


def _tetrahedron() -> tuple[np.ndarray, np.ndarray]:
    """Regular tetrahedron centred on the origin, so its centre of mass is the origin."""
    vertices = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ]
    )
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], dtype=np.int32)
    return vertices, faces


def _box() -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned cube on [-1, 1]^3, centred on the origin."""
    vertices = np.array(
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ]
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],  # -z
            [4, 5, 6],
            [4, 6, 7],  # +z
            [0, 1, 5],
            [0, 5, 4],  # -y
            [3, 7, 6],
            [3, 6, 2],  # +y
            [0, 4, 7],
            [0, 7, 3],  # -x
            [1, 2, 6],
            [1, 6, 5],  # +x
        ],
        dtype=np.int32,
    )
    return vertices, faces


def _subdivided_box(divisions: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Cube on [-1, 1]^3 with every side split into a ``divisions`` x ``divisions`` grid.

    Same shape as :func:`_box`, so the probabilities are unchanged, but with far more
    vertices and faces, which is what the mesh-side allocations scale with.
    """
    grid = np.linspace(-1.0, 1.0, divisions + 1)
    positions: dict[tuple[float, float, float], int] = {}
    vertices: list[list[float]] = []
    faces: list[list[int]] = []

    def vertex_index(point: Sequence[float]) -> int:
        key = (
            round(float(point[0]), 9),
            round(float(point[1]), 9),
            round(float(point[2]), 9),
        )
        if key not in positions:
            positions[key] = len(vertices)
            vertices.append([float(component) for component in point])
        return positions[key]

    # In-plane axis pairs ordered so that u cross v points along +axis, which makes the
    # quad winding below outward facing for the +1 side of every axis.
    in_plane = ((1, 2), (2, 0), (0, 1))
    for axis, (u_axis, v_axis) in enumerate(in_plane):
        for sign in (-1.0, 1.0):
            for i in range(divisions):
                for j in range(divisions):
                    corners = []
                    for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        point = [0.0, 0.0, 0.0]
                        point[axis] = sign
                        point[u_axis] = grid[i + du]
                        point[v_axis] = grid[j + dv]
                        corners.append(vertex_index(point))
                    a, b, c, d = corners
                    if sign > 0.0:
                        faces.extend([[a, b, c], [a, c, d]])
                    else:
                        faces.extend([[a, c, b], [a, d, c]])

    return np.asarray(vertices), np.asarray(faces, dtype=np.int32)


def _unpreprocessed(
    vertices: np.ndarray, faces: np.ndarray, **kwargs
) -> StabilityModel:
    """Model in the caller's own frame: no rescaling and centre of mass forced to the origin."""
    kwargs.setdefault("com", (0.0, 0.0, 0.0))
    return StabilityModel(vertices=vertices, faces=faces, preprocess=False, **kwargs)


def _heights(points: np.ndarray, matrix: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Signed heights above the ground plane after applying a homogeneous transform."""
    rotation = matrix[:3, :3]
    translation = matrix[:3, 3]
    return (points @ rotation.T + translation) @ up


# --------------------------------------------------------------------------------------
# Analytic probabilities
# --------------------------------------------------------------------------------------


def test_regular_tetrahedron_is_uniform_over_four_faces() -> None:
    vertices, faces = _tetrahedron()
    placement = _unpreprocessed(vertices, faces).stable_placements()

    assert placement.count == 4
    assert placement.hull_face_count == 4
    np.testing.assert_allclose(placement.probability, np.full(4, 0.25), atol=1e-9)
    assert placement.total_probability == pytest.approx(1.0, abs=1e-9)


def test_box_rests_uniformly_across_its_hull_facets() -> None:
    vertices, faces = _box()
    placement = _unpreprocessed(vertices, faces).stable_placements()

    # Qhull does not merge coplanar facets, so each of the six square sides arrives as
    # two triangular hull faces carrying half the side's probability.
    assert placement.count == 12
    assert placement.hull_face_count == 12
    np.testing.assert_allclose(
        placement.probability, np.full(12, 1.0 / 12.0), atol=1e-9
    )
    assert placement.total_probability == pytest.approx(1.0, abs=1e-9)

    unit_axes = [tuple(v) for v in np.eye(3, dtype=int)] + [
        tuple(-v) for v in np.eye(3, dtype=int)
    ]
    normals = [tuple(v) for v in np.round(placement.face_normal).astype(int)]
    assert sorted(normals) == sorted(unit_axes * 2)

    # The two triangles of a side together carry that side's 1/6 solid angle.
    per_side: dict[tuple[int, int, int], float] = {}
    for normal, probability in zip(normals, placement.probability):
        per_side[normal] = per_side.get(normal, 0.0) + float(probability)
    assert sorted(per_side.values()) == pytest.approx([1.0 / 6.0] * 6)


def test_subdivided_box_has_the_same_distribution_as_the_plain_box() -> None:
    """Densifying the surface adds no probability mass; only the hull shapes the basins."""
    vertices, faces = _subdivided_box(6)
    placement = _unpreprocessed(vertices, faces).stable_placements()

    assert placement.count == 12
    assert placement.hull_face_count == 12
    np.testing.assert_allclose(
        placement.probability, np.full(12, 1.0 / 12.0), atol=1e-9
    )


def test_probabilities_are_independent_of_the_down_direction() -> None:
    vertices, faces = _box()
    along_y = _unpreprocessed(vertices, faces).stable_placements()
    along_z = _unpreprocessed(
        vertices, faces, down=(0.0, 0.0, -1.0)
    ).stable_placements()

    np.testing.assert_allclose(along_y.probability, along_z.probability, atol=1e-12)
    # The transforms do depend on it.
    assert not np.allclose(along_y.transformation_matrix, along_z.transformation_matrix)


# --------------------------------------------------------------------------------------
# Transformation matrix contract
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("down", [(0.0, -1.0, 0.0), (0.0, 0.0, -1.0)])
def test_transforms_seat_the_shape_on_the_ground_plane(
    down: tuple[float, float, float],
) -> None:
    vertices, faces = _box()
    placement = _unpreprocessed(vertices, faces, down=down).stable_placements()

    down_vector = np.asarray(down, dtype=np.float64)
    down_vector /= np.linalg.norm(down_vector)
    up = -down_vector
    hull = vertices  # a cube is its own convex hull, and nothing was rescaled

    for normal, matrix in zip(placement.face_normal, placement.transformation_matrix):
        rotation = matrix[:3, :3]

        assert matrix[3].tolist() == [0.0, 0.0, 0.0, 1.0]
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-9)
        assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-9)

        # The resting face's outward normal is rotated onto the gravity direction.
        np.testing.assert_allclose(rotation @ normal, down_vector, atol=1e-9)

        # The body rests exactly on the plane at height 0 and never sinks through it.
        heights = _heights(hull, matrix, up)
        assert heights.min() == pytest.approx(0.0, abs=1e-9)
        assert heights.min() > -1e-9


def test_top_k_orders_by_decreasing_probability() -> None:
    vertices, faces = _box()
    placement = _unpreprocessed(vertices, faces).stable_placements()

    top = placement.top_k(3)
    assert isinstance(top, StablePlacement)
    assert top.count == 3
    assert np.all(np.diff(top.probability) <= 0)
    np.testing.assert_allclose(
        top.probability, np.sort(placement.probability)[::-1][:3]
    )

    assert placement.top_k(0).count == 0
    assert placement.top_k(100).count == 12
    assert placement.probability[placement.best()] == pytest.approx(top.probability[0])
    with pytest.raises(ValueError, match="non-negative"):
        placement.top_k(-1)


# --------------------------------------------------------------------------------------
# Serialisation
# --------------------------------------------------------------------------------------


def test_json_matches_the_command_line_tool_schema(tmp_path: Path) -> None:
    vertices, faces = _tetrahedron()
    placement = _unpreprocessed(vertices, faces).stable_placements()

    payload = placement.to_json_dict()
    assert list(payload) == ["stable_face_count", "stable_faces"]
    assert payload["stable_face_count"] == 4
    assert list(payload["stable_faces"][0]) == [
        "face_normal",
        "hull_face_index",
        "probability",
        "transformation_matrix",
    ]

    out = placement.save_json(tmp_path / "nested" / "probs.json")
    assert out == tmp_path / "nested" / "probs.json"
    reloaded = json.loads(out.read_text(encoding="utf-8"))
    assert reloaded == payload
    assert out.read_text(encoding="utf-8").endswith("}\n")
    assert out.read_text(encoding="utf-8").startswith("{\n  ")


# --------------------------------------------------------------------------------------
# Shipped example meshes
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mesh",
    [
        pytest.param("data/tet.obj", id="tet"),
        pytest.param("examples/D3_kitten/kitten.obj", id="kitten"),
        pytest.param("examples/2D6_circus/circus.obj", id="circus"),
    ],
)
def test_shipped_meshes_are_normalised(mesh: str) -> None:
    path = RRB_DIR / mesh
    if not path.is_file():
        pytest.skip(f"{path} missing; run git submodule update --init --recursive")

    placement = stable_placements_for_mesh(path)
    assert placement.count >= 1
    assert placement.hull_face_count >= placement.count
    assert placement.total_probability == pytest.approx(1.0, abs=1e-6)
    assert np.all(placement.probability > 0.0)
    assert np.all(np.isfinite(placement.face_normal))
    assert np.all(
        np.linalg.norm(placement.face_normal, axis=1) == pytest.approx(1.0, abs=1e-9)
    )


def test_solver_result_is_cached() -> None:
    path = RRB_DIR / "data" / "tet.obj"
    if not path.is_file():
        pytest.skip(f"{path} missing; run git submodule update --init --recursive")

    model = StabilityModel(path)
    assert model.stable_placements() is model.stable_placements()
    assert "stable faces" in repr(model)


def test_repeated_construction_does_not_leak() -> None:
    """Everything the bindings new must be released by ``~StabilityModel()``.

    ``Forward3DSolver`` and ``BoundaryBuilder`` allocate with ``new`` and declare no
    destructor, so a missing ``delete`` is a permanent leak. Peak RSS is monotonic, so the
    leak is measured as the *marginal* growth between two run lengths, which cancels one-off
    allocator warmup. The shape is a subdivided box built from arrays, which keeps the hull
    small so that the bound below is dominated by memory the bindings own.

    With a correct destructor the growth is 0.0 KiB per model. Measured growth when a single
    delete is removed: ``solver_`` 2.2 KiB, ``hull_mesh`` 2.6 KiB, ``boundary_`` 3.7 KiB,
    the ``BoundaryNormal``s 4.4 KiB, ``hull_geometry`` 9.2 KiB, ``input_geometry_`` 17.8 KiB
    and ``input_mesh_`` 106.5 KiB, so the bound below catches every one of them. A submodule
    checked out without the pinned convex hull fix costs a further 15.2 KiB per model here;
    see ``patches/resting-rigid-bodies-convex-hull-leak.md``.
    """
    vertices, faces = _subdivided_box(8)

    def peak_kib() -> int:
        gc.collect()
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    def build(count: int) -> None:
        for _ in range(count):
            StabilityModel(vertices=vertices, faces=faces).stable_placements()

    build(50)
    first, second = 250, 1250
    build(first)
    after_first = peak_kib()
    build(second - first)
    after_second = peak_kib()

    per_model = (after_second - after_first) / (second - first)
    assert per_model < 1.5, (
        f"peak RSS grew by {per_model:.1f} KiB per model built: either a delete is missing "
        "from ~StabilityModel(), or the submodule is missing "
        "patches/resting-rigid-bodies-convex-hull-leak.patch"
    )


# --------------------------------------------------------------------------------------
# Parity with the command line tool
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mesh",
    [
        pytest.param("data/tet.obj", id="tet"),
        pytest.param("examples/D3_kitten/kitten.obj", id="kitten"),
        pytest.param("examples/2D6_circus/circus.obj", id="circus"),
    ],
)
def test_matches_command_line_tool(mesh: str, tmp_path: Path) -> None:
    """Compare against `drop_probs --probs` byte for byte after normalising key order.

    Set ``RRB_DROP_PROBS`` to a ``drop_probs`` binary to enable, built the same way the
    bindings build the library::

        cmake -S resting-rigid-bodies -B /tmp/rrb-cli \\
            -DCMAKE_BUILD_TYPE=Release -DRESTING_RIGID_BODIES_USE_POLYSCOPE=OFF
        cmake --build /tmp/rrb-cli -j --target drop_probs
        RRB_DROP_PROBS=/tmp/rrb-cli/drop_probs uv run pytest
    """
    cli = Path(DROP_PROBS)
    if not cli.is_file():
        pytest.skip("set RRB_DROP_PROBS to a drop_probs binary to enable CLI parity")
    mesh_path = RRB_DIR / mesh
    if not mesh_path.is_file():
        pytest.skip(f"{mesh_path} missing; run git submodule update --init --recursive")

    # The tool derives its output name by inserting _probs before the extension.
    request = tmp_path / "cli.json"
    produced = tmp_path / "cli_probs.json"
    subprocess.run(
        [str(cli), "--mesh", str(mesh_path), "--probs", "--out", str(request)],
        check=True,
        capture_output=True,
    )
    from_cli = json.loads(produced.read_text(encoding="utf-8"))

    from_bindings = StabilityModel(mesh_path).stable_placements().to_json_dict()

    assert from_cli["stable_face_count"] == from_bindings["stable_face_count"]
    assert json.dumps(from_cli, sort_keys=True) == json.dumps(
        from_bindings, sort_keys=True
    )


# --------------------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------------------


def test_requires_exactly_one_mesh_source() -> None:
    vertices, faces = _tetrahedron()
    with pytest.raises(TypeError, match="exactly one"):
        StabilityModel()
    with pytest.raises(TypeError, match="exactly one"):
        StabilityModel("x.obj", vertices=vertices, faces=faces)
    with pytest.raises(TypeError, match="given together"):
        StabilityModel(vertices=vertices)


def test_rejects_malformed_arrays() -> None:
    vertices, faces = _tetrahedron()
    with pytest.raises(ValueError, match=r"vertices must have shape"):
        StabilityModel(vertices=vertices[:, :2], faces=faces)
    with pytest.raises(ValueError, match=r"faces must have shape"):
        StabilityModel(vertices=vertices, faces=faces[:, :2])
    with pytest.raises(ValueError, match="integer vertex indices"):
        StabilityModel(vertices=vertices, faces=faces.astype(np.float64) + 0.5)
    with pytest.raises(ValueError, match="finite"):
        StabilityModel(vertices=vertices * np.nan, faces=faces)


def test_rejects_bad_vectors_and_missing_files(tmp_path: Path) -> None:
    vertices, faces = _tetrahedron()
    with pytest.raises(ValueError, match="down must be a 3-element vector"):
        _unpreprocessed(vertices, faces, down=(0.0, -1.0))
    with pytest.raises(ValueError, match="down must be non-zero"):
        _unpreprocessed(vertices, faces, down=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="com must be finite"):
        _unpreprocessed(vertices, faces, com=(np.inf, 0.0, 0.0))
    with pytest.raises(FileNotFoundError):
        StabilityModel(tmp_path / "does-not-exist.obj")


def test_non_manifold_faces_are_rejected() -> None:
    """A repeated triangle leaves one edge owned by three faces."""
    vertices, faces = _tetrahedron()
    non_manifold = np.vstack([faces[0], faces])
    with pytest.raises(ValueError, match="closed manifold"):
        _unpreprocessed(vertices, non_manifold)


def test_degenerate_shape_raises_rather_than_crashing() -> None:
    """A flat sheet has no volume; the failure must be a catchable Python error."""
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, 0.0],
        ]
    )
    faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.int32)
    with pytest.raises((RuntimeError, ValueError)):
        _unpreprocessed(vertices, faces).stable_placements()


def test_face_indices_outside_the_vertex_array_are_rejected() -> None:
    vertices, faces = _tetrahedron()
    with pytest.raises(ValueError, match="outside the vertex array"):
        _unpreprocessed(vertices, faces + 4)
