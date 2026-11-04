"""Type stubs for the compiled ``resting_rigid_bodies_torch._core`` extension."""

import numpy as np
from numpy.typing import NDArray

__all__ = ["GuidanceModel", "GuidanceOptions", "ScoreAndGrad"]

class GuidanceOptions:
    """Mesh preparation and coplanar-merging options for GuidanceModel."""

    preprocess: bool
    triangulate: bool
    normalize: bool
    orient_faces: bool
    has_com: bool
    com: NDArray[np.float64]
    down: NDArray[np.float64]
    area_eps: float
    merge_coplanar: bool
    coplanar_tol: float

    def __init__(self) -> None: ...

class ScoreAndGrad:
    """Forward/backward evaluation result for a pose batch."""

    @property
    def scores(self) -> NDArray[np.float64]: ...
    @property
    def grad_poses(self) -> NDArray[np.float64]: ...
    @property
    def grad_normals(self) -> NDArray[np.float64]: ...

class GuidanceModel:
    """Differentiable resting-stability guidance model for a single mesh."""

    @staticmethod
    def from_mesh_file(path: str, options: GuidanceOptions) -> GuidanceModel: ...
    @staticmethod
    def from_triangle_mesh(
        vertices: NDArray[np.float64],
        faces: NDArray[np.int32],
        options: GuidanceOptions,
    ) -> GuidanceModel: ...
    def evaluate_vmf_mixture(
        self, poses: NDArray[np.float64], beta: float
    ) -> ScoreAndGrad: ...
    def forward_vmf_mixture(
        self, poses: NDArray[np.float64], beta: float
    ) -> NDArray[np.float64]: ...
    def backward_vmf_mixture(
        self, poses: NDArray[np.float64], grad_output: NDArray[np.float64], beta: float
    ) -> NDArray[np.float64]: ...
    @property
    def probability(self) -> NDArray[np.float64]: ...
    @property
    def face_normal(self) -> NDArray[np.float64]: ...
    @property
    def transformation_matrix(self) -> NDArray[np.float64]: ...
    @property
    def down(self) -> NDArray[np.float64]: ...
    @property
    def center_of_mass(self) -> NDArray[np.float64]: ...
    @property
    def hull_face_count(self) -> int: ...
