"""Success check of place tasks: is the object *placed* on the target surface?

LIBERO's own check succeeds as soon as the goal geometry holds, even while the gripper still holds
the object. :class:`PlaceChecker` instead counts a state as placed (:meth:`PlaceChecker.placed`)
only when the object

* rests on the target surface (touches it, does not touch the table, centre over the surface),
  or, for a LIBERO *region* drawn on the table (a site such as ``living_room_table_target_region``,
  which nothing collides with), rests on the table with its centre inside the region, or, for a
  region of a fixture (a site such as ``wooden_cabinet_1_top_side``), rests on that fixture's top,
  off the table, with its centre inside the region (not on a lower part, e.g. in a drawer),
* is released (the gripper does not touch it),
* is at rest (low linear and angular speed), and
* rests on one of its stable faces: the gravity direction in its body frame is within
  ``max_face_angle_deg`` of a stable face's normal, as the stability model predicts them (any
  stable face counts, not only the upright one: e.g. a snowman's stable pose need not be upright).

The episode succeeds if the object stays placed over a window after its release; the rollout loop
(``libero_simulator.run_episode``) judges that. The thresholds are in :class:`PlaceCriteria`.

The functions take LIBERO's problem env (``OffScreenRenderEnv.env``) and compare bodies rather than
geom names, because some geoms (e.g. the arena's table) are unnamed.
"""

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np


@dataclass(frozen=True)
class PlaceCriteria:
    """When an object counts as placed on the target surface.

    Attributes:
        surface: What to place on: an object or fixture instance (e.g. ``"plate_1"``, meaning its
            whole body tree), a body name (e.g. ``"flat_stove_1_burner"``, the stove's plate only),
            or a BDDL region's site: a patch on the table (e.g. ``"living_room_table_target_region"``)
            the object must rest inside, or a region of a fixture (e.g. ``"wooden_cabinet_1_top_side"``,
            the cabinet's top) the object must rest on.
        table: Body of the table or floor the object must not touch. ``None`` picks the scene's
            arena body (one of :data:`ARENA_BODIES`).
        max_linear_speed: Object speed below which it is at rest, in m/s.
        max_angular_speed: Object angular speed below which it is at rest, in rad/s.
        max_face_angle_deg: Largest angle between the object's body-frame gravity direction and
            the nearest stable face's normal that counts as resting on that face.
        surface_margin: Inset of the surface footprint the object's centre (its body origin) must
            lie in for ``on_surface``, in metres. ``0.01`` matches the legacy recorded check;
            ``0`` accepts the centre anywhere over the footprint; a negative value grows it.
        support_tol: For ``on_surface_support`` (overhang-aware check): vertices within this height
            (m) of the object's lowest point count as supporting points.
        region_z_tolerance: For a fixture's region: how far the object's lowest point may sit below
            the fixture's topmost surface under its centre, in metres. (Not the site's height: e.g.
            LIBERO's ``wooden_cabinet_1_top_side`` site sits at table height, not on the top.)
    """

    surface: str
    table: str | None = None
    max_linear_speed: float = 0.02
    max_angular_speed: float = 0.3
    max_face_angle_deg: float = 15.0
    surface_margin: float = 0.01
    support_tol: float = 0.003
    region_z_tolerance: float = 0.01


# Table or floor bodies of LIBERO's arenas (kitchen and tabletop, living room, study, floor scenes).
# The living room has both a table and a floor; the table comes first.
ARENA_BODIES = ("table", "living_room_table", "study_table", "floor")


def _body_id(model: Any, name: str) -> int | None:
    """Return the id of body ``name``, or ``None`` if the model has no such body."""
    body = mujoco.mj_name2id(model._model, mujoco.mjtObj.mjOBJ_BODY, name)
    return body if body >= 0 else None


def region_site(sim_env: Any, name: str) -> int:
    """Return the id of the site of BDDL region ``name``, or -1 if ``name`` is not a region.

    A name that is also an object, fixture or body is not a region, even if a site has it too:
    e.g. ``flat_stove_1_burner`` is both the stove's burner body and a small marker site on it, and
    the burner (the body) is what to place on.
    """
    # Not get_object(): it also returns regions (LIBERO's object_sites_dict).
    is_object = name in sim_env.objects_dict or name in sim_env.fixtures_dict
    if is_object or _body_id(sim_env.sim.model, name) is not None:
        return -1
    return mujoco.mj_name2id(sim_env.sim.model._model, mujoco.mjtObj.mjOBJ_SITE, name)


def site_footprint(sim_env: Any, name: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the world ``xy`` bounds ``(lo, hi)`` of region ``name``'s box site, or ``None`` if it is
    not a region (see :func:`region_site`).

    LIBERO draws a BDDL region with an ``:rgba`` colour as such a site (a ``TargetZone``).
    """
    model, data = sim_env.sim.model, sim_env.sim.data
    site = region_site(sim_env, name)
    if site < 0:
        return None
    rotation = data.site_xmat[site].reshape(3, 3)
    half = (np.abs(rotation) @ model.site_size[site])[:2]
    center = data.site_xpos[site][:2]
    return center - half, center + half


def resolve_bodies(sim_env: Any, name: str) -> set[int]:
    """Return the bodies of an object or fixture instance (its body tree), or of a named body.

    Raises:
        ValueError: If ``name`` is neither an object, a fixture nor a body.
    """
    obj = sim_env.get_object(name)
    body = getattr(obj, "root_body", None) or name
    if _body_id(sim_env.sim.model, body) is None:
        raise ValueError(f"{name!r} is not an object, fixture or body of this scene")
    return subtree_bodies(sim_env.sim.model, body)


def arena_body(sim_env: Any) -> str:
    """Return the name of the scene's table or floor body.

    Raises:
        ValueError: If the scene has none of :data:`ARENA_BODIES`.
    """
    for name in ARENA_BODIES:
        if _body_id(sim_env.sim.model, name) is not None:
            return name
    raise ValueError(
        f"The scene has none of the bodies {ARENA_BODIES}; set PlaceCriteria.table"
    )


def subtree_bodies(model: Any, body_name: str) -> set[int]:
    """Return the ids of a body and all of its descendants."""
    root = model.body_name2id(body_name)
    bodies = {root}
    # MuJoCo numbers children after their parents.
    for body in range(root + 1, model.nbody):
        if model.body_parentid[body] in bodies:
            bodies.add(body)
    return bodies


def touching(sim_env: Any, bodies_a: set[int], bodies_b: set[int]) -> bool:
    """Return whether any geom of ``bodies_a`` is in contact with any geom of ``bodies_b``."""
    model, data = sim_env.sim.model, sim_env.sim.data
    for contact in data.contact[: data.ncon]:
        body_1 = model.geom_bodyid[contact.geom1]
        body_2 = model.geom_bodyid[contact.geom2]
        if (body_1 in bodies_a and body_2 in bodies_b) or (
            body_1 in bodies_b and body_2 in bodies_a
        ):
            return True
    return False


def collision_points(sim_env: Any, bodies: set[int]) -> np.ndarray:
    """Return world-frame points bounding the collision geometry of ``bodies``, shape ``(N, 3)``.

    Mesh geoms contribute their vertices; other geoms the corners of their bounding box.
    """
    model, data = sim_env.sim.model, sim_env.sim.data
    corners = np.array(
        [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64
    )
    points = []
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] not in bodies:
            continue
        if model.geom_contype[geom] == 0 and model.geom_conaffinity[geom] == 0:
            continue
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            local = model.mesh_vert[start : start + count]
        else:
            local = model.geom_aabb[geom, :3] + corners * model.geom_aabb[geom, 3:]
        points.append(
            local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        )
    if not points:
        raise ValueError(f"Bodies {sorted(bodies)} have no collision geoms")
    return np.concatenate(points)


def surface_height_below(
    sim_env: Any, xy: np.ndarray, bodies: set[int], visual: bool = False
) -> float:
    """Return the height of the first surface of ``bodies`` straight below ``xy``.

    Casts a ray down from high above, through anything that is not one of ``bodies`` (the robot,
    the object itself, a mold), and returns where it first meets one of ``bodies``. It hits the
    collision geoms (group 0), or with ``visual=True`` the visual meshes (group 1); the two can
    differ, e.g. LIBERO's living-room table looks 1.2 cm lower than it collides.

    Raises:
        ValueError: If the ray meets none of ``bodies``.
    """
    model, data = sim_env.sim.model._model, sim_env.sim.data._data
    point = np.array([xy[0], xy[1], 10.0], dtype=np.float64)
    down = np.array([0.0, 0.0, -1.0])
    group = np.zeros(6, dtype=np.uint8)
    group[1 if visual else 0] = 1
    geom = np.zeros(1, dtype=np.int32)
    while True:
        dist = mujoco.mj_ray(model, data, point, down, group, 1, -1, geom)
        if dist < 0:
            raise ValueError(f"No surface of bodies {sorted(bodies)} below {xy}")
        point[2] -= dist
        if model.geom_bodyid[geom[0]] in bodies:
            return float(point[2])
        point[2] -= 1e-6  # continue just past what was hit


class PlaceChecker:
    """Tracks, step by step, whether one object has been placed according to :class:`PlaceCriteria`."""

    def __init__(self, place_object: str, criteria: PlaceCriteria):
        """Set what to check.

        Args:
            place_object: Instance name of the object, e.g. ``"white_yellow_mug_1"``.
            criteria: Thresholds of the check.
        """
        self.place_object = place_object
        self.criteria = criteria
        self.up_axis = np.array([0.0, 0.0, 1.0])
        self.face_normals: np.ndarray | None = None
        self.down = np.array([0.0, 0.0, -1.0])

    def reset(self, up_axis: np.ndarray) -> None:
        """Start a new episode; the stable faces must be set again (:meth:`set_stable_faces`).

        Args:
            up_axis: The object's up axis in its own body frame (world z in its upright pose).
        """
        self.up_axis = np.asarray(up_axis, dtype=np.float64)
        self.face_normals = None

    def set_stable_faces(self, face_normals: np.ndarray, down: np.ndarray) -> None:
        """Set the object's stable faces, as the stability model gives them.

        Args:
            face_normals: ``(K, 3)`` normals of the stable faces in the object's body frame,
                pointing the way gravity does when the object rests on the face.
            down: World gravity direction the model uses.
        """
        normals = np.asarray(face_normals, dtype=np.float64)
        self.face_normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
        down = np.asarray(down, dtype=np.float64)
        self.down = down / np.linalg.norm(down)

    def conditions(self, sim_env: Any) -> dict[str, bool | float]:
        """Return each condition for the current simulator state.

        Keys: ``on_surface`` (legacy centre-in-margin check), ``on_surface_support`` (overhang-aware
        check: at least one supporting point over the un-inset footprint), ``released``,
        ``at_rest``, ``on_stable_face`` (``False`` until :meth:`set_stable_faces` is called),
        ``face_angle_deg`` the angle to the nearest stable face (``nan`` without stable faces) and,
        for reference only, ``tilt_deg`` the tilt from upright.
        """
        criteria = self.criteria
        model, data = sim_env.sim.model, sim_env.sim.data
        body = sim_env.get_object(self.place_object).root_body
        obj_bodies = subtree_bodies(model, body)
        obj_pts = collision_points(sim_env, obj_bodies)
        lowest = float(obj_pts[:, 2].min())
        table_bodies = subtree_bodies(model, criteria.table or arena_body(sim_env))
        region = site_footprint(sim_env, criteria.surface)
        site = region_site(sim_env, criteria.surface)
        if region is not None and int(model.site_bodyid[site]) in table_bodies:
            # A region drawn on the table: rest on the table, inside the region.
            lo, hi = region
            resting = touching(sim_env, obj_bodies, table_bodies)
            resting_support = resting
        elif region is not None:
            # A fixture's region (e.g. a cabinet's top): rest on the fixture, off the table, inside
            # the region, on the fixture's topmost surface under the object (not in a drawer).
            lo, hi = region
            site_body = model.body_id2name(int(model.site_bodyid[site]))
            fixture_bodies = subtree_bodies(model, site_body)
            center = data.get_body_xpos(body)[:2]
            try:
                top = surface_height_below(sim_env, center, fixture_bodies)
            except ValueError:  # not over the fixture at all
                top = np.inf
            if np.isfinite(top):
                top_support = top
            else:
                try:
                    top_support = surface_height_below(
                        sim_env, (lo + hi) / 2, fixture_bodies
                    )
                except ValueError:
                    top_support = np.inf
            touch_ok = touching(sim_env, obj_bodies, fixture_bodies) and not touching(
                sim_env, obj_bodies, table_bodies
            )
            resting = touch_ok and lowest >= top - criteria.region_z_tolerance
            resting_support = (
                touch_ok and lowest >= top_support - criteria.region_z_tolerance
            )
        else:
            surface_bodies = resolve_bodies(sim_env, criteria.surface)
            surface_xy = collision_points(sim_env, surface_bodies)[:, :2]
            lo, hi = surface_xy.min(axis=0), surface_xy.max(axis=0)
            resting = touching(sim_env, obj_bodies, surface_bodies) and not touching(
                sim_env, obj_bodies, table_bodies
            )
            resting_support = resting
        lo_inset, hi_inset = lo + criteria.surface_margin, hi - criteria.surface_margin
        center_xy = data.get_body_xpos(body)[:2]
        support_pts = obj_pts[obj_pts[:, 2] <= lowest + criteria.support_tol]
        over_support = bool(
            np.any(
                np.all((support_pts[:, :2] >= lo) & (support_pts[:, :2] <= hi), axis=1)
            )
        )
        rotation = data.get_body_xmat(body)
        up_world = rotation @ self.up_axis
        tilt = float(np.degrees(np.arccos(np.clip(up_world[2], -1.0, 1.0))))
        face_angle = float("nan")
        if self.face_normals is not None:
            gravity = rotation.T @ self.down  # gravity direction in the body frame
            cos = float(np.max(self.face_normals @ gravity))
            face_angle = float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
        gripper_bodies = subtree_bodies(model, sim_env.robots[0].gripper.root_body)
        return {
            "on_surface": bool(
                resting
                and np.all(center_xy >= lo_inset)
                and np.all(center_xy <= hi_inset)
            ),
            "on_surface_support": bool(resting_support and over_support),
            "released": not touching(sim_env, obj_bodies, gripper_bodies),
            "at_rest": bool(
                np.linalg.norm(data.get_body_xvelp(body)) < criteria.max_linear_speed
                and np.linalg.norm(data.get_body_xvelr(body))
                < criteria.max_angular_speed
            ),
            "on_stable_face": bool(face_angle <= criteria.max_face_angle_deg),
            "face_angle_deg": face_angle,
            "tilt_deg": tilt,
        }

    @staticmethod
    def placed(conditions: dict[str, bool | float]) -> bool:
        """Return whether ``conditions`` count as placed under the legacy centre-in-margin check."""
        return bool(
            conditions["on_surface"]
            and conditions["released"]
            and conditions["at_rest"]
            and conditions["on_stable_face"]
        )

    @staticmethod
    def placed_support(conditions: dict[str, bool | float]) -> bool:
        """Return whether ``conditions`` count as placed under the overhang/support check."""
        on_surface = conditions.get("on_surface_support", conditions["on_surface"])
        return bool(
            on_surface
            and conditions["released"]
            and conditions["at_rest"]
            and conditions["on_stable_face"]
        )
