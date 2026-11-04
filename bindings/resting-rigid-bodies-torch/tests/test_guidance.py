"""Tests for the resting-rigid-bodies-torch differentiable guidance plugin.

Analytic shapes (regular tetrahedron, axis-aligned box) carry exact expected
probabilities by symmetry. The vMF-mixture score has a closed form in numpy, so the
C++ forward/backward kernels are checked against both a numpy reference and
``torch.autograd.gradcheck`` rather than just their self-consistency.
"""

from __future__ import annotations

import gc
import resource
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
import torch
from dltype import DLTypeError
from resting_rigid_bodies_torch import (
    DEFAULT_DOWN,
    StabilityGuidance,
    stability_guidance_score,
)

DOWN = np.asarray(DEFAULT_DOWN, dtype=np.float64)


# --------------------------------------------------------------------------------------
# Shapes
# --------------------------------------------------------------------------------------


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


def _model(
    vertices: np.ndarray,
    faces: np.ndarray,
    **kwargs: Any,
) -> StabilityGuidance:
    """Guidance model in the caller's own frame: no rescaling, centre of mass at origin."""
    kwargs.setdefault("com", (0.0, 0.0, 0.0))
    return StabilityGuidance(vertices=vertices, faces=faces, preprocess=False, **kwargs)


def _biased_box_model(beta: float = 10.0) -> StabilityGuidance:
    """Cube with the centre of mass pulled toward ``-z``, so ``-z`` is the most probable face."""
    vertices, faces = _box()
    return _model(vertices, faces, com=(0.0, 0.0, -0.4), beta=beta)


def _dominant_face_model(beta: float = 10.0) -> StabilityGuidance:
    """Tetrahedron reduced to a single stable face via an off-centre com and ``area_eps``.

    The com is pushed 80% of the way toward one face, shrinking the other basins below
    the ``area_eps`` cut, so K = 1 and the score becomes ``log p + beta * n . n_1`` with
    its global maximum exactly at ``n_1`` and minimum exactly at ``-n_1``.
    """
    vertices, faces = _tetrahedron()
    com = np.asarray([1.0, 1.0, -1.0]) / np.sqrt(3.0) * 0.8
    return _model(vertices, faces, com=com, area_eps=3.0, beta=beta)


# --------------------------------------------------------------------------------------
# Pose helpers
# --------------------------------------------------------------------------------------


def _random_so3(count: int, generator: torch.Generator) -> torch.Tensor:
    """Haar-random rotations via QR with a determinant-sign correction."""
    q, _ = torch.linalg.qr(
        torch.randn(count, 3, 3, generator=generator, dtype=torch.float64)
    )
    return q * torch.sign(torch.linalg.det(q)).view(count, 1, 1)


def _random_poses(count: int, seed: int = 0) -> torch.Tensor:
    """``(count, 4, 4)`` float64 poses with random rotations and translations."""
    generator = torch.Generator().manual_seed(seed)
    pose = torch.eye(4, dtype=torch.float64).repeat(count, 1, 1)
    pose[:, :3, :3] = _random_so3(count, generator)
    pose[:, :3, 3] = torch.randn(count, 3, generator=generator, dtype=torch.float64)
    return pose


def _tilt_about_random_axis(
    count: int, max_angle: float, generator: torch.Generator
) -> torch.Tensor:
    """``(count, 3, 3)`` rotations by at most ``max_angle`` radians about random axes."""
    axes = torch.nn.functional.normalize(
        torch.randn(count, 3, generator=generator, dtype=torch.float64), dim=-1
    )
    angles = torch.rand(count, generator=generator, dtype=torch.float64) * max_angle
    skew = torch.zeros(count, 3, 3, dtype=torch.float64)
    skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = -axes[:, 2], axes[:, 1], -axes[:, 0]
    skew = skew - skew.transpose(-1, -2)
    return torch.linalg.matrix_exp(skew * angles.view(-1, 1, 1))


def _project_to_so3(pose: torch.Tensor) -> torch.Tensor:
    """Project each rotation block back onto SO(3) via SVD with a determinant correction."""
    result = pose.clone()
    u, _, vh = torch.linalg.svd(result[..., :3, :3])
    u = u.clone()
    u[..., :, 2] *= torch.sign(torch.linalg.det(u @ vh)).unsqueeze(-1)
    result[..., :3, :3] = u @ vh
    return result


def _body_frame_down(pose: torch.Tensor) -> torch.Tensor:
    """Unit body-frame gravity ``n = R^T down`` for a ``(..., 4, 4)`` pose batch."""
    down = torch.from_numpy(DOWN).to(dtype=pose.dtype, device=pose.device)
    return torch.nn.functional.normalize(
        torch.einsum("...ji,j->...i", pose[..., :3, :3], down), dim=-1
    )


def _reference_score(model: StabilityGuidance, pose: torch.Tensor) -> np.ndarray:
    """Numpy log-sum-exp reference for the vMF mixture score."""
    probabilities = model.probabilities.numpy()
    normals = model.face_normals.numpy()
    n = _body_frame_down(pose).numpy()
    logits = np.log(probabilities)[None, :] + model.beta * n @ normals.T
    peak = logits.max(axis=1, keepdims=True)
    return (peak + np.log(np.exp(logits - peak).sum(axis=1, keepdims=True))).squeeze(1)


# --------------------------------------------------------------------------------------
# Analytical gradient verification
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shape", "batch_shape"),
    [
        pytest.param("tetrahedron", (), id="tet-4x4"),
        pytest.param("tetrahedron", (5,), id="tet-batched"),
        pytest.param("tetrahedron", (2, 3), id="tet-nested"),
        pytest.param("box", (), id="box-4x4"),
        pytest.param("box", (7,), id="box-batched"),
        pytest.param("box", (2, 1, 4), id="box-nested"),
    ],
)
def test_gradcheck_random_rotations(shape: str, batch_shape: tuple[int, ...]) -> None:
    vertices, faces = _tetrahedron() if shape == "tetrahedron" else _box()
    model = _model(vertices, faces)
    pose = _random_poses(int(np.prod(batch_shape)) if batch_shape else 1).reshape(
        *batch_shape, 4, 4
    )
    pose.requires_grad_(True)
    assert torch.autograd.gradcheck(model, (pose,), check_undefined_grad=False)


def test_gradcheck_perturbed_general_matrices() -> None:
    """The chain rule must also hold off SO(3): intermediate denoising steps are not orthogonal."""
    vertices, faces = _tetrahedron()
    model = _model(vertices, faces)
    generator = torch.Generator().manual_seed(3)
    pose = _random_poses(4) + 0.05 * torch.randn(
        4, 4, 4, generator=generator, dtype=torch.float64
    )
    pose.requires_grad_(True)
    assert torch.autograd.gradcheck(model, (pose,))


def test_gradient_matches_reference_chain_rule() -> None:
    """The backward pass matches a numpy implementation of the documented derivation."""
    vertices, faces = _box()
    model = _model(vertices, faces, beta=7.0)
    pose = _random_poses(11, seed=5).requires_grad_(True)
    model(pose).sum().backward()
    assert pose.grad is not None

    probabilities = model.probabilities.numpy()
    normals = model.face_normals.numpy()
    n = _body_frame_down(pose.detach()).numpy()
    logits = np.log(probabilities)[None, :] + model.beta * n @ normals.T
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)

    u = np.einsum("nji,j->ni", pose.detach()[:, :3, :3].numpy(), DOWN)
    grad_n = model.beta * np.einsum("nk,ki->ni", weights, normals)
    grad_u = (grad_n - np.einsum("ni,ni->n", grad_n, n)[:, None] * n) / np.linalg.norm(
        u, axis=1, keepdims=True
    )
    expected = np.zeros((11, 4, 4))
    for r in range(3):
        for c in range(3):
            expected[:, r, c] = DOWN[r] * grad_u[:, c]

    np.testing.assert_allclose(pose.grad.numpy(), expected, atol=1e-10)


# --------------------------------------------------------------------------------------
# Score ordering and physical consistency
# --------------------------------------------------------------------------------------


def test_probabilities_and_normals_are_well_formed() -> None:
    vertices, faces = _tetrahedron()
    tetra = _model(vertices, faces)
    assert tetra.hull_face_count == 4
    assert tetra.stable_face_count == 4
    assert float(tetra.probabilities.sum()) == pytest.approx(1.0, abs=1e-9)
    assert bool((tetra.probabilities > 0).all())
    np.testing.assert_allclose(
        tetra.face_normals.norm(dim=-1).numpy(), np.ones(4), atol=1e-12
    )

    vertices, faces = _box()
    box = _model(vertices, faces)
    assert box.hull_face_count == 12
    assert box.stable_face_count == 6
    assert float(box.probabilities.sum()) == pytest.approx(1.0, abs=1e-9)
    assert bool((box.probabilities > 0).all())
    np.testing.assert_allclose(
        box.face_normals.norm(dim=-1).numpy(), np.ones(6), atol=1e-12
    )


def test_most_probable_pose_achieves_global_maximum() -> None:
    model = _dominant_face_model()
    best = model.most_stable_pose()

    assert float(model.probabilities.shape[0]) == 1
    expected = float(np.log(model.probabilities[0].item()) + model.beta)
    assert model(best[None]).item() == pytest.approx(expected, abs=1e-9)

    random = _random_poses(200, seed=11)
    assert model(best[None]).item() > float(model(random).max())


def test_upside_down_pose_achieves_minimum_score() -> None:
    """With a single stable face, S(n) = log p + beta n.n_1 is minimised exactly at -n_1."""
    model = _dominant_face_model()
    best = model.most_stable_pose()

    flipped = best.clone()
    flipped[:3, :3] = (
        torch.diag(torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64))
        @ flipped[:3, :3]
    )
    expected = float(np.log(model.probabilities[0].item()) - model.beta)
    assert model(flipped[None]).item() == pytest.approx(expected, abs=1e-9)

    generator = torch.Generator().manual_seed(13)
    tilted = best[None].repeat(64, 1, 1).clone()
    tilted[:, :3, :3] = (
        _tilt_about_random_axis(64, np.pi, generator) @ tilted[:, :3, :3]
    )
    assert model(flipped[None]).item() < float(model(tilted).min())


def test_biased_box_orders_faces_by_probability() -> None:
    model = _biased_box_model()
    best_index = int(torch.argmax(model.probabilities))
    assert np.allclose(
        model.face_normals[best_index].numpy(), (0.0, 0.0, -1.0), atol=1e-9
    )

    resting_scores = model(model.transformation_matrices.clone())
    assert int(torch.argmax(resting_scores)) == best_index

    random = _random_poses(500, seed=17)
    assert float(resting_scores[best_index]) > float(model(random).max())


def test_gradient_vanishes_at_exact_stable_equilibrium() -> None:
    """At n = n_1 with K = 1 the tangent-projected gradient is exactly zero."""
    for beta in (2.0, 10.0, 60.0):
        model = _dominant_face_model(beta=beta)
        pose = model.most_stable_pose().clone().requires_grad_(True)
        model(pose[None]).sum().backward()
        assert pose.grad is not None
        assert float(pose.grad.norm()) == pytest.approx(0.0, abs=1e-10)


def test_gradient_vanishes_at_symmetric_equilibrium() -> None:
    """On the symmetric tetrahedron the residual is the exponentially small softmax tail."""
    vertices, faces = _tetrahedron()
    model = _model(vertices, faces, beta=60.0)
    for pose in model.transformation_matrices:
        leaf = pose.clone().requires_grad_(True)
        model(leaf[None]).sum().backward()
        assert leaf.grad is not None
        assert float(leaf.grad.norm()) < 1e-6


# --------------------------------------------------------------------------------------
# Gradient ascent / diffusion guidance simulation
# --------------------------------------------------------------------------------------


def _ascend(
    model: StabilityGuidance,
    poses: torch.Tensor,
    steps: int,
    lr: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run gradient ascent with SO(3) retraction; returns per-step scores and final poses."""
    pose = poses.clone()
    scores = []
    for _ in range(steps):
        leaf = pose.requires_grad_(True)
        score = model(leaf)
        grad = torch.autograd.grad(score.sum(), leaf)[0]
        scores.append(score.detach().clone())
        pose = _project_to_so3((leaf + lr * grad).detach())
    with torch.no_grad():
        scores.append(model(pose).clone())
    return torch.stack(scores), pose.detach()


def test_gradient_ascent_is_monotone_and_reaches_the_dominant_face() -> None:
    model = _biased_box_model(beta=25.0)
    best = model.most_stable_pose()
    n_star = model.face_normals[int(torch.argmax(model.probabilities))]

    generator = torch.Generator().manual_seed(19)
    tilted = best[None].repeat(8, 1, 1).clone()
    tilted[:, :3, :3] = _tilt_about_random_axis(8, 0.6, generator) @ tilted[:, :3, :3]

    scores, final = _ascend(model, tilted, steps=400, lr=0.005)
    assert bool(((scores[1:] - scores[:-1]) >= -1e-9).all())

    alignment = _body_frame_down(final) @ n_star
    assert float(alignment.min()) > 0.999
    expected_max = model.beta + float(model.probabilities.max().log())
    assert scores[-1].min() == pytest.approx(expected_max, abs=1e-6)


def test_gradient_ascent_from_random_poses_reaches_a_stable_face() -> None:
    vertices, faces = _tetrahedron()
    model = _model(vertices, faces, beta=25.0)

    scores, final = _ascend(model, _random_poses(16, seed=23), steps=400, lr=0.005)
    assert bool(((scores[1:] - scores[:-1]) >= -1e-9).all())

    alignment = (_body_frame_down(final) @ model.face_normals.T).max(dim=-1).values
    assert float(alignment.min()) > 0.999
    assert scores[-1].min() == pytest.approx(
        model.beta + float(model.probabilities.max().log()), abs=1e-6
    )


def test_score_and_grad_drives_the_same_ascent() -> None:
    """The no-autograd convenience path must reproduce the Function gradient exactly."""
    vertices, faces = _box()
    model = _model(vertices, faces, com=(0.0, 0.0, -0.4), beta=25.0)
    pose = _random_poses(6, seed=29)

    score, grad = model.score_and_grad(pose)
    leaf = pose.clone().requires_grad_(True)
    reference = model(leaf)
    reference.sum().backward()

    np.testing.assert_allclose(score.numpy(), reference.detach().numpy(), atol=1e-12)
    assert leaf.grad is not None
    np.testing.assert_allclose(grad.numpy(), leaf.grad.numpy(), atol=1e-12)


# --------------------------------------------------------------------------------------
# Batching, dtype and device handling
# --------------------------------------------------------------------------------------


def test_scores_match_numpy_reference() -> None:
    vertices, faces = _box()
    model = _model(vertices, faces, com=(0.0, 0.0, -0.4))
    pose = _random_poses(32, seed=31)
    np.testing.assert_allclose(
        model(pose).numpy(), _reference_score(model, pose), atol=1e-10
    )


def test_batched_evaluation_matches_per_item() -> None:
    vertices, faces = _tetrahedron()
    model = _model(vertices, faces)
    pose = _random_poses(6, seed=37)

    per_item = torch.stack([model(pose[i]) for i in range(6)])
    np.testing.assert_allclose(model(pose).numpy(), per_item.numpy(), atol=0.0)

    nested = model(pose.reshape(2, 3, 4, 4))
    np.testing.assert_allclose(
        nested.reshape(-1).numpy(), per_item.reshape(-1).numpy(), atol=0.0
    )


def test_float32_forward_and_backward() -> None:
    vertices, faces = _tetrahedron()
    model = _model(vertices, faces)
    pose64 = _random_poses(9, seed=41)
    pose32 = pose64.clone().to(torch.float32).requires_grad_(True)

    score32 = model(pose32)
    assert score32.dtype == torch.float32
    score32.sum().backward()
    assert pose32.grad is not None
    assert pose32.grad.dtype == torch.float32
    assert bool(torch.isfinite(pose32.grad).all())

    reference = _model(vertices, faces)(pose64)
    np.testing.assert_allclose(
        score32.detach().numpy(), reference.numpy(), rtol=1e-5, atol=1e-5
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cuda_forward_and_backward() -> None:
    vertices, faces = _tetrahedron()
    model = _model(vertices, faces).to(device="cuda")
    pose = _random_poses(4, seed=43).to(device="cuda").requires_grad_(True)

    score = model(pose)
    assert score.device.type == "cuda"
    score.sum().backward()
    assert pose.grad is not None
    assert pose.grad.device.type == "cuda"

    cpu_pose = pose.detach().cpu().requires_grad_(True)
    np.testing.assert_allclose(
        score.detach().cpu().numpy(),
        _model(vertices, faces)(cpu_pose).detach().numpy(),
        atol=1e-12,
    )


def test_functional_helper_matches_module_forward() -> None:
    vertices, faces = _tetrahedron()
    model = _model(vertices, faces)
    pose = _random_poses(3, seed=47)
    np.testing.assert_allclose(
        stability_guidance_score(model, pose).detach().numpy(),
        model(pose).detach().numpy(),
        atol=0.0,
    )


# --------------------------------------------------------------------------------------
# Translation invariance
# --------------------------------------------------------------------------------------


def test_score_is_translation_invariant() -> None:
    vertices, faces = _tetrahedron()
    model = _model(vertices, faces)
    base = _random_poses(12, seed=53)

    moved = base.clone()
    moved[:, :3, 3] += torch.randn(12, 3, dtype=torch.float64) * 5.0
    np.testing.assert_allclose(
        model(moved).detach().numpy(), model(base).detach().numpy(), atol=1e-12
    )


def test_translation_gradient_is_identically_zero() -> None:
    vertices, faces = _box()
    model = _model(vertices, faces)
    pose = _random_poses(8, seed=59).requires_grad_(True)
    model(pose).sum().backward()

    assert pose.grad is not None
    assert bool((pose.grad[..., :3, 3] == 0.0).all())
    assert bool((pose.grad[..., 3, :] == 0.0).all())


# --------------------------------------------------------------------------------------
# Coplanar face merging
# --------------------------------------------------------------------------------------


def test_coplanar_merging_collapses_cube_sides() -> None:
    vertices, faces = _box()

    merged = _model(vertices, faces, merge_coplanar=True)
    assert merged.hull_face_count == 12
    assert merged.stable_face_count == 6
    np.testing.assert_allclose(
        merged.probabilities.numpy(), np.full(6, 1.0 / 6.0), atol=1e-9
    )

    unmerged = _model(vertices, faces, merge_coplanar=False)
    assert unmerged.hull_face_count == 12
    assert unmerged.stable_face_count == 12
    np.testing.assert_allclose(
        unmerged.probabilities.numpy(), np.full(12, 1.0 / 12.0), atol=1e-9
    )

    normals = {tuple(np.round(row)) for row in merged.face_normals.numpy().astype(int)}
    expected = {tuple(v) for v in np.eye(3, dtype=int)} | {
        tuple(-v) for v in np.eye(3, dtype=int)
    }
    assert normals == expected


def test_merging_does_not_change_scores_or_gradients() -> None:
    vertices, faces = _box()
    merged = _model(vertices, faces, merge_coplanar=True)
    unmerged = _model(vertices, faces, merge_coplanar=False)
    pose = _random_poses(24, seed=61)

    np.testing.assert_allclose(
        merged(pose).detach().numpy(), unmerged(pose).detach().numpy(), atol=1e-9
    )

    _, grad = merged.score_and_grad(pose)
    _, reference_grad = unmerged.score_and_grad(pose)
    np.testing.assert_allclose(grad.numpy(), reference_grad.numpy(), atol=1e-9)


# --------------------------------------------------------------------------------------
# Memory leak regression
# --------------------------------------------------------------------------------------


def test_repeated_construction_does_not_leak() -> None:
    """Everything the bindings ``new`` must be released by ``~GuidanceModel()``.

    Mirrors the leak test of the numpy bindings: peak RSS is monotonic, so the leak is
    the *marginal* growth between two run lengths, which cancels one-off allocator and
    autograd warmup. The subdivided box keeps the hull small so the bound below is
    dominated by memory the bindings own.
    """
    vertices, faces = _subdivided_box(8)
    pose = _random_poses(4, seed=67)

    def peak_kib() -> int:
        gc.collect()
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    def build(count: int) -> None:
        for _ in range(count):
            model = _model(vertices, faces)
            model(pose)
            del model

    build(50)
    first, second = 250, 1250
    build(first)
    after_first = peak_kib()
    build(second - first)
    after_second = peak_kib()

    per_model = (after_second - after_first) / (second - first)
    assert per_model < 1.5, (
        f"peak RSS grew by {per_model:.1f} KiB per model built: either a delete is missing "
        "from ~GuidanceModel(), or the submodule is missing "
        "patches/resting-rigid-bodies-convex-hull-leak.patch"
    )


# --------------------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------------------


def test_requires_exactly_one_mesh_source() -> None:
    vertices, faces = _tetrahedron()
    with pytest.raises(TypeError, match="exactly one"):
        StabilityGuidance()
    with pytest.raises(TypeError, match="exactly one"):
        StabilityGuidance("x.obj", vertices=vertices, faces=faces)
    with pytest.raises(TypeError, match="given together"):
        StabilityGuidance(vertices=vertices)


def test_rejects_invalid_beta() -> None:
    vertices, faces = _tetrahedron()
    for beta in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="beta"):
            _model(vertices, faces, beta=beta)

    model = _model(vertices, faces)
    with pytest.raises(ValueError, match="beta"):
        model.beta = 0.0


def test_rejects_bad_tensor_shapes() -> None:
    vertices, faces = _tetrahedron()
    model = _model(vertices, faces)

    with pytest.raises(DLTypeError):
        model(torch.eye(3, dtype=torch.float64))
    with pytest.raises(DLTypeError):
        model(torch.zeros(4, dtype=torch.float64))
    with pytest.raises(DLTypeError):
        model(torch.zeros(2, 4, 5, dtype=torch.float64))
    with pytest.raises(DLTypeError):
        model(torch.zeros(2, 4, 4, dtype=torch.int64))
    with pytest.raises(DLTypeError):
        model.score_and_grad(torch.zeros(3, 3, dtype=torch.float64))


def test_rejects_malformed_mesh_arguments(tmp_path: Any) -> None:
    vertices, faces = _tetrahedron()
    with pytest.raises(ValueError, match=r"vertices must have shape"):
        _model(vertices[:, :2], faces)
    with pytest.raises(ValueError, match=r"faces must have shape"):
        _model(vertices, faces[:, :2])
    with pytest.raises(ValueError, match="integer vertex indices"):
        _model(vertices, faces.astype(np.float64) + 0.5)
    with pytest.raises(ValueError, match="finite"):
        _model(vertices * np.nan, faces)
    with pytest.raises(ValueError, match="down must be non-zero"):
        _model(vertices, faces, down=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="com must be finite"):
        _model(vertices, faces, com=(np.inf, 0.0, 0.0))
    with pytest.raises(FileNotFoundError):
        StabilityGuidance(tmp_path / "does-not-exist.obj")


def test_non_manifold_faces_are_rejected() -> None:
    vertices, faces = _tetrahedron()
    non_manifold = np.vstack([faces[0], faces])
    with pytest.raises(ValueError, match="closed manifold"):
        _model(vertices, non_manifold)


def test_most_stable_pose_requires_stable_faces() -> None:
    """A com outside the hull leaves no stable faces at all."""
    vertices, faces = _tetrahedron()
    com = np.asarray([1.0, 1.0, -1.0]) / np.sqrt(3.0) * 0.9
    model = _model(vertices, faces, com=com)
    assert model.stable_face_count == 0
    with pytest.raises(ValueError, match="no stable faces"):
        model.most_stable_pose()
    with pytest.raises(RuntimeError, match="no stable faces"):
        model(torch.eye(4, dtype=torch.float64)[None])


def test_invalid_pose_matrices_raise() -> None:
    vertices, faces = _tetrahedron()
    model = _model(vertices, faces)
    pose = torch.eye(4, dtype=torch.float64)[None].clone()
    pose[0, :3, :3] = 0.0
    with pytest.raises(ValueError, match="maps the down direction to zero"):
        model(pose)


# --------------------------------------------------------------------------------------
# Module plumbing
# --------------------------------------------------------------------------------------


def test_module_repr_and_buffers_move_with_to() -> None:
    vertices, faces = _tetrahedron()
    model = _model(vertices, faces)
    assert "beta=10.0" in repr(model)
    assert model.source.startswith("<")

    moved = model.to(dtype=torch.float32)
    assert moved.probabilities.dtype == torch.float32
    assert moved.face_normals.dtype == torch.float32
    assert moved.transformation_matrices.shape == (4, 4, 4)
    assert moved.center_of_mass.shape == (3,)
    assert moved.down.shape == (3,)
