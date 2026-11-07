"""Turn a mesh file (.obj / .stl) into a robosuite object without hand-writing XML."""

import os
import tempfile

import mujoco
import numpy as np
from robosuite.models.objects import MujocoXMLObject

MESH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "meshes")


def _mesh_bounds(mesh_path: str, scale: float) -> tuple[float, float, float]:
    """Return (lowest z, highest z, max distance from the z axis) of the mesh, in metres, after scaling."""
    xml = f"""
    <mujoco>
      <asset><mesh name="m" file="{mesh_path}" scale="{scale} {scale} {scale}"/></asset>
      <worldbody><body><geom type="mesh" mesh="m"/></body></worldbody>
    </mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # MuJoCo re-centres mesh vertices, so map them back through the geom's pose
    start, n = model.mesh_vertadr[0], model.mesh_vertnum[0]
    verts = (
        model.mesh_vert[start : start + n] @ data.geom_xmat[0].reshape(3, 3).T
        + data.geom_xpos[0]
    )
    return (
        verts[:, 2].min(),
        verts[:, 2].max(),
        np.linalg.norm(verts[:, :2], axis=1).max(),
    )


class MeshObject(MujocoXMLObject):
    """A free-floating rigid object loaded from a single mesh file.

    Args:
        name: Unique name for this object in the scene.
        mesh_file: Mesh filename inside ``simulator/meshes/`` (or an absolute path).
        scale: Uniform scale applied to the mesh (e.g. 0.001 if the mesh is in millimetres).
        density: Density in kg/m^3, used to compute mass and centre of mass.
        rgba: Colour of the object.
    """

    def __init__(
        self,
        name: str,
        mesh_file: str,
        scale: float = 1.0,
        density: float = 500.0,
        rgba: tuple[float, float, float, float] = (0.2, 0.6, 0.9, 1.0),
    ):
        mesh_path = (
            mesh_file if os.path.isabs(mesh_file) else os.path.join(MESH_DIR, mesh_file)
        )
        z_min, z_max, radius = _mesh_bounds(mesh_path, scale)
        xml = f"""
        <mujoco model="{name}">
          <asset><mesh name="{name}_mesh" file="{mesh_path}" scale="{scale} {scale} {scale}"/></asset>
          <worldbody>
            <body>
              <body name="object">
                <geom type="mesh" mesh="{name}_mesh" density="{density}" friction="0.95 0.3 0.1"
                      rgba="{" ".join(map(str, rgba))}" group="0"/>
              </body>
              <site name="bottom_site" pos="0 0 {z_min}" size="0.005" rgba="0 0 0 0"/>
              <site name="top_site" pos="0 0 {z_max}" size="0.005" rgba="0 0 0 0"/>
              <site name="horizontal_radius_site" pos="{radius} 0 0" size="0.005" rgba="0 0 0 0"/>
            </body>
          </worldbody>
        </mujoco>"""
        # robosuite only loads objects from a file path, so write the generated XML to a temp file
        with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as f:
            f.write(xml)
        super().__init__(
            f.name,
            name=name,
            joints=[{"type": "free", "damping": "0.0005"}],
            obj_type="all",
            duplicate_collision_geoms=True,
        )
