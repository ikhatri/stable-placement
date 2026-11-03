"""Python bindings for the resting-rigid-bodies stable-face probability solver."""

from resting_rigid_bodies.model import (
    DEFAULT_DOWN,
    StabilityModel,
    StablePlacement,
    stable_placements_for_mesh,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_DOWN",
    "StabilityModel",
    "StablePlacement",
    "__version__",
    "stable_placements_for_mesh",
]
