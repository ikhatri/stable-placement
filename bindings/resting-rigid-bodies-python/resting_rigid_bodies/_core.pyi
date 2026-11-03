"""Type stubs for the compiled ``resting_rigid_bodies._core`` extension."""

import numpy as np
from numpy.typing import NDArray

__all__ = ["Options", "StabilityModel", "StableFaceSet"]

class Options:
    """Mesh preparation options; the defaults reproduce ``drop_probs --probs``."""

    preprocess: bool
    triangulate: bool
    normalize: bool
    orient_faces: bool
    has_com: bool
    com: NDArray[np.float64]
    down: NDArray[np.float64]
    area_eps: float

    def __init__(self) -> None: ...

class StableFaceSet:
    """Raw stable-face data as produced by the C++ solver."""

    @property
    def probability(self) -> NDArray[np.float64]: ...
    @property
    def face_normal(self) -> NDArray[np.float64]: ...
    @property
    def hull_face_index(self) -> NDArray[np.int32]: ...
    @property
    def transformation_matrix(self) -> NDArray[np.float64]: ...
    @property
    def center_of_mass(self) -> NDArray[np.float64]: ...
    @property
    def hull_face_count(self) -> int: ...

class StabilityModel:
    """Resting-stability model for a single shape."""

    @staticmethod
    def from_mesh_file(path: str, options: Options) -> StabilityModel: ...
    @staticmethod
    def from_triangle_mesh(
        vertices: NDArray[np.float64],
        faces: NDArray[np.int32],
        options: Options,
    ) -> StabilityModel: ...
    def stable_faces(self) -> StableFaceSet: ...
