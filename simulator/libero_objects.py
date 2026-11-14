"""Register meshes from ``simulator/meshes/`` as LIBERO objects, so BDDL task files can use them.

A BDDL line such as ``icosahedron_1 - icosahedron`` is resolved by LIBERO through
``libero.libero.envs.objects.get_object_fn("icosahedron")``, a lookup in ``OBJECTS_DICT``. LIBERO
then builds the object with ``cls(name=<instance name>)`` and reads ``category_name``, ``rotation``,
``rotation_axis`` and ``object_properties`` from it. ``register_mesh_object`` creates such a class
on the fly for one mesh file, reusing :class:`custom_objects.MeshObject` for the MuJoCo XML.
"""

import os
import re
from pathlib import Path

from custom_objects import MESH_DIR, MeshObject, _mesh_bounds
from libero.libero.envs.base_object import OBJECTS_DICT


def resolve_mesh_path(mesh_file: str) -> str:
    """Return the absolute path of ``mesh_file``, looked up in ``simulator/meshes/`` unless absolute."""
    path = mesh_file if os.path.isabs(mesh_file) else os.path.join(MESH_DIR, mesh_file)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Mesh not found: {path}")
    return path


def mesh_category(mesh_file: str) -> str:
    """Return the BDDL category name for a mesh file, e.g. ``"My Mug.obj"`` -> ``"my_mug"``."""
    category = re.sub(r"[^0-9a-zA-Z]+", "_", Path(mesh_file).stem).strip("_").lower()
    if not category or category[0].isdigit():
        category = f"mesh_{category}"
    return category


def fit_mesh_scale(mesh_file: str, size: float = 0.06) -> float:
    """Return the uniform scale that makes the mesh's largest extent equal to ``size`` metres.

    The extent is the larger of the mesh's height and its diameter around the vertical axis.
    """
    z_min, z_max, radius = _mesh_bounds(resolve_mesh_path(mesh_file), 1.0)
    extent = max(z_max - z_min, 2.0 * radius)
    if extent <= 0:
        raise ValueError(f"Mesh {mesh_file} has zero extent")
    return size / extent


def register_mesh_object(
    mesh_file: str,
    scale: float,
    density: float = 500.0,
    rgba: tuple[float, float, float, float] = (0.2, 0.6, 0.9, 1.0),
) -> str:
    """Register a mesh as a LIBERO object category and return the category name.

    Must be called before the LIBERO env that uses the category is built (in the same process).
    Registering the same mesh again replaces the earlier registration (e.g. with a new scale).

    Args:
        mesh_file: Mesh filename inside ``simulator/meshes/`` (or an absolute path).
        scale: Uniform scale applied to the mesh vertices.
        density: Density in kg/m^3, used for mass and inertia.
        rgba: Colour of the object.

    Returns:
        The BDDL category name, e.g. ``"icosahedron"`` for ``icosahedron.obj``.

    Raises:
        ValueError: If the category name collides with a built-in LIBERO object.
    """
    mesh_path = resolve_mesh_path(mesh_file)
    category = mesh_category(mesh_file)
    existing = OBJECTS_DICT.get(category)
    # Built-in LIBERO objects never subclass MeshObject, so this only lets us replace our own.
    if existing is not None and not issubclass(existing, MeshObject):
        raise ValueError(
            f"'{category}' is already a built-in LIBERO object; rename {mesh_file} to avoid shadowing it"
        )

    def __init__(self, name: str = category) -> None:
        MeshObject.__init__(
            self, name, mesh_path, scale=scale, density=density, rgba=rgba
        )
        self.category_name = category
        # LIBERO's placement sampler draws a yaw in [rotation[0], rotation[1]] about rotation_axis;
        # (0, 0) keeps the mesh exactly as authored (z up).
        self.rotation = (0.0, 0.0)
        self.rotation_axis = "z"
        self.object_properties = {"vis_site_names": {}}

    class_name = "".join(part.capitalize() for part in category.split("_"))
    OBJECTS_DICT[category] = type(
        class_name,
        (MeshObject,),
        {
            "__init__": __init__,
            "__doc__": f"LIBERO object for mesh {mesh_path} (scale {scale}).",
        },
    )
    return category
