"""A height-field "mold" that holds the place object in a tilted start pose.

A tilted object left on the table falls over. Instead, at reset it sits in a cradle whose top is the
underside of the object's tilted convex hull:

1. :func:`register_tilt_mold` registers the fixture category ``tilt_mold``. A task that starts tilted
   lists ``tilt_mold_1 - tilt_mold`` under the BDDL ``(:fixtures ...)``, so LIBERO builds it with no
   joint: it never moves.
2. Its only geom is a MuJoCo height field (``hfield``). Unlike a mesh, which MuJoCo collides as its
   convex hull (and would fill the cradle in), a height field keeps its concave top.
3. At reset, after the object has been rotated into its tilted pose, :func:`fit_mold` moves the mold
   under it and writes its heights: the lower envelope of the object's convex hull (the lowest point
   of the hull above each grid point), :data:`MOLD_GAP` below the object so it settles in. Only the
   part of the envelope in the bottom :data:`MOLD_HEIGHT_FRACTION` of the tilted object's height is
   kept; everywhere else the mold is flat, so it cradles the object's bottom without wrapping it.

The grid's extent and height are fixed when the model is compiled (MuJoCo derives the geom's
collision bounds from them), so only the heights and the mold's position change at reset. The mold's
flat part sits :data:`MOLD_SINK` below the table top (the lower of its collision and visible tops),
hidden.
"""

import tempfile
from typing import Annotated, Any

import mujoco
import numpy as np
from dltype import BoolTensor, FloatTensor, dltyped
from libero.libero.envs.base_object import OBJECTS_DICT
from robosuite.models.objects import MujocoXMLObject
from scipy.spatial import ConvexHull

MOLD_CATEGORY = "tilt_mold"
MOLD_INSTANCE = f"{MOLD_CATEGORY}_1"
# Grid points per side and half the side length in metres: 161 points over 16 cm is 1 mm per cell.
MOLD_GRID = 161
MOLD_HALF_EXTENT = 0.08
# Highest the mold top can be above its base plane, and the thickness of the solid below that plane.
MOLD_MAX_HEIGHT = 0.15
MOLD_BASE = 0.01
# How far the mold's zero-height plane sits below the table top, so its flat part is hidden.
MOLD_SINK = 0.001
# Gap between the object and the mold at reset; the object drops this far and settles in. It also
# covers the height field's interpolation error (at most ~0.5 mm with 1 mm cells).
MOLD_GAP = 0.002
# Height of the tilted object's lowest point above the table, so the mold is never paper-thin there.
MOLD_LIFT = 0.005
# The mold only holds the object's bottom part: it is cut off this fraction of the tilted object's
# height above the object's lowest point, so it does not wrap the sides the gripper needs to reach.
MOLD_HEIGHT_FRACTION = 1.0 / 3.0
MOLD_RGBA = (0.55, 0.45, 0.35, 1.0)


class TiltMold(MujocoXMLObject):
    """LIBERO fixture: a height field, flat until :func:`fit_mold` shapes it under the object.

    LIBERO builds fixtures as ``cls(name=<instance>, joints=None)``; with no joint the body is fixed
    where it is placed.

    Args:
        name: Instance name, e.g. ``"tilt_mold_1"``.
        joints: Ignored; a mold never moves.
    """

    def __init__(self, name: str = MOLD_INSTANCE, joints: Any = None) -> None:
        half, top = MOLD_HALF_EXTENT, MOLD_MAX_HEIGHT
        # No file and no elevation: MuJoCo starts every height at 0; fit_mold writes them at reset.
        xml = f"""
        <mujoco model="{name}">
          <asset>
            <hfield name="{name}_hfield" nrow="{MOLD_GRID}" ncol="{MOLD_GRID}"
                    size="{half} {half} {top} {MOLD_BASE}"/>
          </asset>
          <worldbody>
            <body>
              <body name="object">
                <geom type="hfield" hfield="{name}_hfield" friction="0.3 0.3 0.1"
                      rgba="{" ".join(map(str, MOLD_RGBA))}" group="0"/>
              </body>
              <site name="bottom_site" pos="0 0 {-MOLD_BASE}" size="0.005" rgba="0 0 0 0"/>
              <site name="top_site" pos="0 0 {top}" size="0.005" rgba="0 0 0 0"/>
              <site name="horizontal_radius_site" pos="{half} 0 0" size="0.005" rgba="0 0 0 0"/>
            </body>
          </worldbody>
        </mujoco>"""
        # robosuite only loads objects from a file path, so write the generated XML to a temp file
        with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as f:
            f.write(xml)
        super().__init__(
            f.name,
            name=name,
            joints=None,
            obj_type="all",
            duplicate_collision_geoms=True,
        )
        self.category_name = MOLD_CATEGORY
        self.rotation = (0.0, 0.0)
        self.rotation_axis = "z"
        self.object_properties = {"vis_site_names": {}}


def register_tilt_mold() -> str:
    """Register :class:`TiltMold` as LIBERO fixture category ``tilt_mold`` and return the category.

    Must be called before the LIBERO env that uses it is built (in the same process).
    """
    OBJECTS_DICT[MOLD_CATEGORY] = TiltMold
    return MOLD_CATEGORY


def euler_to_quat(euler_deg: tuple[float, float, float]) -> np.ndarray:
    """Return the ``wxyz`` quaternion of extrinsic x-y-z Euler angles in degrees.

    Extrinsic means each rotation is about a fixed world axis: first ``x``, then ``y``, then ``z``
    (``R = Rz @ Ry @ Rx``).
    """
    half = np.radians(np.asarray(euler_deg, dtype=np.float64)) / 2.0
    out = np.array([1.0, 0.0, 0.0, 0.0])
    for axis in range(3):
        q = np.zeros(4)
        q[0], q[1 + axis] = np.cos(half[axis]), np.sin(half[axis])
        # Each later rotation is applied on the left (about a world axis).
        mujoco.mju_mulQuat(out, q, out.copy())
    return out


@dltyped()
def lower_envelope(
    points: Annotated[np.ndarray, FloatTensor["N 3"]],
    xy: Annotated[np.ndarray, FloatTensor["P 2"]],
) -> tuple[
    Annotated[np.ndarray, FloatTensor["P"]], Annotated[np.ndarray, BoolTensor["P"]]
]:
    """Return the lowest point of the convex hull of ``points`` above each query point ``xy``.

    Computed exactly from the hull's facet planes ``a . p + b <= 0``: along a vertical line through
    ``(x, y)``, downward-facing facets (``a_z < 0``) bound ``z`` from below and upward-facing ones
    from above. The line meets the hull where the largest lower bound is below the smallest upper one.

    Args:
        points: Points whose convex hull is used, e.g. an object's collision vertices.
        xy: Query points in the same frame.

    Returns:
        The envelope height at each query point (``nan`` outside the hull's footprint), and whether
        the query point lies inside the footprint.
    """
    equations = ConvexHull(points).equations  # (F, 4): unit outward normal a, offset b
    normal_z = equations[:, 2]
    # a_z * z <= rhs on every facet, for the vertical line through each query point.
    rhs = -(xy @ equations[:, :2].T + equations[:, 3])  # (P, F)
    eps = 1e-9
    down, up = normal_z < -eps, normal_z > eps
    lower = np.max(rhs[:, down] / normal_z[down], axis=1)
    upper = np.min(rhs[:, up] / normal_z[up], axis=1)
    # Vertical facets do not bound z, but the line must lie on their inner side.
    side_ok = np.all(rhs[:, ~(down | up)] >= -eps, axis=1)
    inside = side_ok & (lower <= upper + eps)
    return np.where(inside, lower, np.nan), inside


def mold_geom(model: Any, mold_bodies: set[int]) -> int:
    """Return the id of the height-field geom among ``mold_bodies``.

    Raises:
        ValueError: If those bodies have no height-field geom.
    """
    for geom in range(model.ngeom):
        if (
            model.geom_bodyid[geom] in mold_bodies
            and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_HFIELD
        ):
            return geom
    raise ValueError("The mold has no height-field geom")


def fit_mold(
    sim_env: Any,
    mold_root_body: str,
    mold_bodies: set[int],
    object_points: Annotated[np.ndarray, FloatTensor["N 3"]],
    floor_z: float,
    height_fraction: float = MOLD_HEIGHT_FRACTION,
) -> None:
    """Move the mold under the object and shape its top to the underside of the object's hull.

    Call it with the object already in its tilted start pose, its lowest point at least
    ``MOLD_LIFT`` above the table. The mold ends ``MOLD_GAP`` below the object, and only where the
    underside is within the bottom ``height_fraction`` of the object's height; elsewhere it is
    flat (hidden below the table top).

    Args:
        sim_env: LIBERO's problem env.
        mold_root_body: Name of the mold fixture's root body.
        mold_bodies: Ids of the mold's bodies.
        object_points: World-frame collision points of the object
            (:func:`libero_place_criteria.collision_points`).
        floor_z: Height of the table top the flat part hides under: the lower of the table's
            collision and visible tops.
        height_fraction: Fraction of the tilted object's height, from its lowest point, that the
            mold wraps. The default 1/3 holds most poses; a plate tilted past vertical (e.g. 120
            deg about x) rolls out of it and needs about 1/2.

    Raises:
        ValueError: If the object's footprint does not fit on the mold's grid.
    """
    sim = sim_env.sim
    model = sim.model._model
    geom = mold_geom(sim.model, mold_bodies)
    hfield = model.geom_dataid[geom]
    nrow, ncol = model.hfield_nrow[hfield], model.hfield_ncol[hfield]
    half_x, half_y, max_height, _ = model.hfield_size[hfield]

    lo, hi = object_points[:, :2].min(axis=0), object_points[:, :2].max(axis=0)
    center = (lo + hi) / 2.0
    cell = 2.0 * max(half_x / (ncol - 1), half_y / (nrow - 1))
    if np.any((hi - lo) / 2.0 > np.array([half_x, half_y]) - cell):
        raise ValueError(
            f"The tilted object's footprint ({hi - lo} m) is larger than the mold "
            f"({2 * half_x:.3f} x {2 * half_y:.3f} m); raise MOLD_HALF_EXTENT"
        )

    # The geom's frame: the mold's zero-height plane MOLD_SINK below the table, centred under the
    # object. The geom sits at its body's origin, so moving the body moves the height field.
    base_z = floor_z - MOLD_SINK
    body = sim.model.body_name2id(mold_root_body)
    model.body_pos[body] = [center[0], center[1], base_z]
    model.body_quat[body] = [1.0, 0.0, 0.0, 0.0]
    origin = np.array([center[0], center[1]]) + model.geom_pos[geom][:2]

    # Height-field row r runs along y, column c along x, both from -half to +half.
    xs = origin[0] + np.linspace(-half_x, half_x, ncol)
    ys = origin[1] + np.linspace(-half_y, half_y, nrow)
    grid_x, grid_y = np.meshgrid(xs, ys)  # (nrow, ncol)
    envelope, inside = lower_envelope(
        np.asarray(object_points, dtype=np.float64),
        np.stack([grid_x.ravel(), grid_y.ravel()], axis=1),
    )
    # Keep the cradle only under the bottom part of the object, so it does not wrap its sides.
    z_low, z_high = object_points[:, 2].min(), object_points[:, 2].max()
    cutoff = z_low + height_fraction * (z_high - z_low)
    held = inside & (np.nan_to_num(envelope, nan=np.inf) <= cutoff)
    heights = np.where(held, envelope - MOLD_GAP - base_z, 0.0)
    if heights.max() > max_height:
        raise ValueError(
            f"The mold would be {heights.max():.3f} m tall; raise MOLD_MAX_HEIGHT"
        )
    # MuJoCo stores heights as fractions of the height field's elevation (size[2]).
    start = model.hfield_adr[hfield]
    model.hfield_data[start : start + nrow * ncol] = (
        np.clip(heights, 0.0, None) / max_height
    )
    mujoco.mj_forward(model, sim.data._data)

    # Rendering keeps its own copy of the heights on the GPU; refresh it if a renderer exists.
    context = getattr(sim, "_render_context_offscreen", None)
    if context is not None:
        context.gl_ctx.make_current()
        mujoco.mjr_uploadHField(model, context.con, hfield)


def add_fixture_to_bddl(bddl_text: str, instance: str, category: str) -> str:
    """Return a copy of a BDDL problem with ``instance - category`` added to its ``(:fixtures ...)``.

    Raises:
        ValueError: If the BDDL text has no ``(:fixtures ...)`` block.
    """
    if "(:fixtures" not in bddl_text:
        raise ValueError("BDDL file has no (:fixtures ...) block")
    return bddl_text.replace(
        "(:fixtures", f"(:fixtures\n    {instance} - {category}", 1
    )
