"""Interactive Viser GUI for editing LIBERO BDDL scenes and ``tasks.yaml`` entries.

Loads an existing scene template from ``simulator/libero_bddl/scenes/<scene>.bddl`` and/or a
task from ``simulator/libero_bddl/tasks.yaml``, renders the tabletop, fixtures, target object,
and BDDL placement regions in 3D, and lets you:

* Pick the target object (any LIBERO category or custom mesh in ``simulator/meshes/``) and
  add/remove fixtures from the sidebar dropdowns.
* Edit the language prompt, placement surface, initial pose (``upright`` / ``lying`` /
  ``tilted`` with Euler angles), mold, and uprightness requirement.
* Drag fixtures, the target object, and target regions directly in the 3D viewer (and adjust
  their yaw and randomization extents).
* Write the updated coordinates and scene structure to ``simulator/libero_bddl/scenes/<name>.bddl``
  and the task configuration to ``simulator/libero_bddl/tasks.yaml``.

Run with::

    uv run scripts/scene_editor_gui.py
    uv run scripts/scene_editor_gui.py --port 8080 --task table_mug_tilted
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import trimesh
import viser
import viser.transforms as vtf
import yaml
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
SIMULATOR_DIR = REPO_ROOT / "simulator"
if str(SIMULATOR_DIR) not in sys.path:
    sys.path.insert(0, str(SIMULATOR_DIR))

from custom_objects import MESH_DIR
from libero.libero.envs.bddl_utils import robosuite_parse_problem
from libero.libero.envs.objects import get_object_dict
from libero_objects import fit_mesh_scale, resolve_mesh_path
from libero_tasks import (
    ARENA_FIXTURES,
    INITIAL_POSES,
    MESH_SUFFIXES,
    SCENES_DIR,
    TASKS_FILE,
    load_tasks,
)

# Approximate LIBERO living_room_table tabletop dimensions (metres), centred at (0, 0, 0).
TABLE_SIZE = (1.0, 1.2, 0.04)
# Approximate Panda robot base position relative to table centre in LIBERO tabletop scenes.
ROBOT_BASE_XY = (-0.56, 0.0)

DEFAULT_FIXTURE_COLOR = (180, 185, 195)
DEFAULT_OBJECT_COLOR = (232, 170, 110)
DEFAULT_REGION_RGBA = (0.1, 0.7, 0.2, 0.45)
INIT_REGION_RGBA = (0.2, 0.55, 0.95, 0.35)
FIXTURE_REGION_RGBA = (0.95, 0.65, 0.2, 0.30)


# --------------------------------------------------------------------------------------
# Data model for an editable BDDL scene
# --------------------------------------------------------------------------------------


@dataclass
class RegionSpec:
    """One BDDL ``(:regions ...)`` entry."""

    short_name: str
    target: str
    ranges: list[list[float]] = field(default_factory=list)
    yaw_rotation: list[float] | None = None
    rgba: list[float] | None = None

    @property
    def full_name(self) -> str:
        """Full region name used in BDDL ``(:init ...)`` and ``(:goal ...)``."""
        return f"{self.target}_{self.short_name}"

    @property
    def has_ranges(self) -> bool:
        """Whether this region defines an ``(x_min, y_min, x_max, y_max)`` box."""
        return len(self.ranges) > 0 and len(self.ranges[0]) == 4

    @property
    def center_xy(self) -> tuple[float, float]:
        """Centre ``(x, y)`` of the first range box, or ``(0.0, 0.0)`` if none."""
        if not self.has_ranges:
            return (0.0, 0.0)
        x0, y0, x1, y1 = self.ranges[0]
        return (0.5 * (x0 + x1), 0.5 * (y0 + y1))

    @property
    def size_xy(self) -> tuple[float, float]:
        """Width and height ``(dx, dy)`` of the first range box."""
        if not self.has_ranges:
            return (0.05, 0.05)
        x0, y0, x1, y1 = self.ranges[0]
        return (max(abs(x1 - x0), 1e-4), max(abs(y1 - y0), 1e-4))

    def set_center_xy(self, cx: float, cy: float) -> None:
        """Translate the first range box so its centre is ``(cx, cy)``."""
        dx, dy = self.size_xy
        self.ranges = [[cx - 0.5 * dx, cy - 0.5 * dy, cx + 0.5 * dx, cy + 0.5 * dy]]

    def set_size_xy(self, dx: float, dy: float) -> None:
        """Resize the first range box around its current centre."""
        cx, cy = self.center_xy
        dx = max(dx, 0.005)
        dy = max(dy, 0.005)
        self.ranges = [[cx - 0.5 * dx, cy - 0.5 * dy, cx + 0.5 * dx, cy + 0.5 * dy]]

    @property
    def yaw_rad(self) -> float:
        """Mean yaw rotation in radians."""
        if not self.yaw_rotation or len(self.yaw_rotation) < 2:
            return 0.0
        return 0.5 * (float(self.yaw_rotation[0]) + float(self.yaw_rotation[1]))

    def set_yaw_rad(self, yaw: float) -> None:
        """Set a fixed yaw rotation in radians."""
        self.yaw_rotation = [yaw, yaw]


@dataclass
class FixtureItem:
    """A non-arena fixture placed on the table (e.g. ``flat_stove_1``)."""

    instance: str
    category: str
    region_short_name: str


@dataclass
class SceneState:
    """In-memory representation of an editable LIBERO scene template."""

    problem_name: str = "LIBERO_Living_Room_Tabletop_Manipulation"
    arena_fixture: str = "living_room_table"
    arena_category: str = "living_room_table"
    fixtures: list[FixtureItem] = field(default_factory=list)
    regions: dict[str, RegionSpec] = field(default_factory=dict)
    object_region_short_name: str = "object_init_region"
    goal_target_region: str = "living_room_table_target_region"


# --------------------------------------------------------------------------------------
# Geometry loading (MuJoCo XML -> trimesh)
# --------------------------------------------------------------------------------------


def _trimesh_from_mujoco_object(category: str) -> trimesh.Trimesh:
    """Build a visual :class:`trimesh.Trimesh` for a LIBERO object/fixture via MuJoCo.

    Compiles the robosuite ``MujocoXMLObject`` with MuJoCo so ``.msh`` files, mesh scales,
    primitive geoms (boxes, cylinders, spheres), and multi-body transforms are all exact.
    The returned mesh is shifted so its lowest vertex sits at ``z = 0``.
    """
    objects_dict = get_object_dict()
    if category not in objects_dict:
        return trimesh.creation.box(extents=(0.08, 0.08, 0.08))

    obj = objects_dict[category](name=f"{category}_preview")
    # Assemble a minimal standalone MJCF containing the object's assets and worldbody.
    xml_root = obj.root
    xml_str = _to_xml_string(xml_root)
    try:
        model = mujoco.MjModel.from_xml_string(xml_str)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
    except (ValueError, RuntimeError, mujoco.FatalError):
        return trimesh.creation.box(extents=(0.08, 0.08, 0.08))

    parts: list[trimesh.Trimesh] = []
    # Prefer visual geoms (group 1); fall back to all geoms if none are group 1.
    visual_ids = [gid for gid in range(model.ngeom) if model.geom_group[gid] == 1]
    geom_ids = visual_ids if visual_ids else list(range(model.ngeom))

    for gid in geom_ids:
        gtype = model.geom_type[gid]
        pos = data.geom_xpos[gid]
        rot = data.geom_xmat[gid].reshape(3, 3)
        rgba = model.geom_rgba[gid]
        color = np.clip(rgba * 255.0, 0, 255).astype(np.uint8)

        mesh: trimesh.Trimesh | None = None
        if gtype == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[gid]
            if mid >= 0:
                v_adr = model.mesh_vertadr[mid]
                v_num = model.mesh_vertnum[mid]
                f_adr = model.mesh_faceadr[mid]
                f_num = model.mesh_facenum[mid]
                verts = model.mesh_vert[v_adr : v_adr + v_num].copy()
                faces = model.mesh_face[f_adr : f_adr + f_num].copy()
                if len(verts) > 0 and len(faces) > 0:
                    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        elif gtype == mujoco.mjtGeom.mjGEOM_BOX:
            size = model.geom_size[gid]
            mesh = trimesh.creation.box(extents=2.0 * size)
        elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
            radius, half_h = model.geom_size[gid][0], model.geom_size[gid][1]
            mesh = trimesh.creation.cylinder(
                radius=radius, height=2.0 * half_h, sections=24
            )
        elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
            radius = model.geom_size[gid][0]
            mesh = trimesh.creation.icosphere(subdivisions=2, radius=radius)

        if mesh is not None and len(mesh.faces) > 0:
            transform = np.eye(4)
            transform[:3, :3] = rot
            transform[:3, 3] = pos
            mesh.apply_transform(transform)
            if rgba[3] > 0.05:
                mesh.visual.vertex_colors = np.tile(color, (len(mesh.vertices), 1))
            parts.append(mesh)

    if not parts:
        return trimesh.creation.box(extents=(0.08, 0.08, 0.08))

    combined = trimesh.util.concatenate(parts)
    # Shift bottom to z = 0 so placing at z = 0 rests cleanly on the tabletop.
    bounds = combined.bounds
    combined.apply_translation([0.0, 0.0, -float(bounds[0, 2])])
    return combined


def _to_xml_string(elem: Any) -> str:
    """Serialize an ElementTree element to a UTF-8 XML string."""
    import xml.etree.ElementTree as ET

    return ET.tostring(elem, encoding="unicode")


def load_custom_mesh(mesh_file: str, mesh_size: float) -> trimesh.Trimesh:
    """Load a custom mesh from ``simulator/meshes/`` scaled to ``mesh_size`` with bottom at z=0."""
    path = resolve_mesh_path(mesh_file)
    scale = fit_mesh_scale(mesh_file, mesh_size)
    loaded = trimesh.load(path, process=True)
    if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate(list(loaded.geometry.values()))
    mesh = loaded.copy()
    mesh.apply_scale(scale)
    center_xy = 0.5 * (mesh.bounds[0, :2] + mesh.bounds[1, :2])
    mesh.apply_translation(
        [-float(center_xy[0]), -float(center_xy[1]), -float(mesh.bounds[0, 2])]
    )
    return mesh


def list_custom_meshes() -> list[str]:
    """Return sorted mesh filenames in ``simulator/meshes/``."""
    mesh_dir = Path(MESH_DIR)
    if not mesh_dir.is_dir():
        return []
    return sorted(
        p.name
        for p in mesh_dir.iterdir()
        if p.is_file() and p.suffix.lower() in MESH_SUFFIXES
    )


def list_scene_names() -> list[str]:
    """Return sorted scene names from ``simulator/libero_bddl/scenes/*.bddl``."""
    if not SCENES_DIR.is_dir():
        return []
    return sorted(p.stem for p in SCENES_DIR.glob("*.bddl"))


# --------------------------------------------------------------------------------------
# BDDL parsing & serialization
# --------------------------------------------------------------------------------------


def parse_scene_bddl(bddl_path: Path) -> SceneState:
    """Parse a LIBERO scene template ``.bddl`` file into a :class:`SceneState`."""
    parsed = robosuite_parse_problem(str(bddl_path))
    state = SceneState(problem_name=parsed.get("problem_name", SceneState.problem_name))

    # Identify arena fixture vs placed fixtures.
    for category, instances in parsed.get("fixtures", {}).items():
        if category in ARENA_FIXTURES and instances:
            state.arena_category = category
            state.arena_fixture = instances[0]

    # Parse regions.
    raw_regions: dict[str, dict[str, Any]] = parsed.get("regions", {})
    for full_name, info in raw_regions.items():
        target = info["target"]
        prefix = f"{target}_"
        short_name = full_name.removeprefix(prefix)
        ranges = [list(map(float, r)) for r in info.get("ranges", [])]
        yaw = info.get("yaw_rotation")
        yaw_list = [float(yaw[0]), float(yaw[1])] if yaw and len(yaw) >= 2 else None
        rgba = info.get("rgba")
        # robosuite_parse_problem defaults rgba to [0, 0, 1, 0] when omitted.
        rgba_list = (
            [float(c) for c in rgba]
            if rgba and len(rgba) == 4 and float(rgba[3]) > 0.0
            else None
        )
        state.regions[short_name] = RegionSpec(
            short_name=short_name,
            target=target,
            ranges=ranges,
            yaw_rotation=yaw_list,
            rgba=rgba_list,
        )

    # Map init predicates: (On <instance> <region_full_name>)
    init_region_for: dict[str, str] = {}
    for pred in parsed.get("initial_state", []):
        if len(pred) == 3 and pred[0].lower() == "on":
            init_region_for[pred[1]] = pred[2]

    # Collect non-arena fixtures.
    for category, instances in parsed.get("fixtures", {}).items():
        if category in ARENA_FIXTURES:
            continue
        for inst in instances:
            reg_full = init_region_for.get(inst, "")
            prefix = f"{state.arena_fixture}_"
            short = (
                reg_full[len(prefix) :]
                if reg_full.startswith(prefix)
                else f"{inst}_region"
            )
            if short not in state.regions:
                state.regions[short] = RegionSpec(
                    short_name=short,
                    target=state.arena_fixture,
                    ranges=[[-0.25, 0.15, -0.20, 0.20]],
                    yaw_rotation=[0.0, 0.0],
                )
            state.fixtures.append(
                FixtureItem(instance=inst, category=category, region_short_name=short)
            )

    # Object init region.
    obj_reg_full = init_region_for.get("$instance", "")
    prefix = f"{state.arena_fixture}_"
    if obj_reg_full.startswith(prefix):
        state.object_region_short_name = obj_reg_full[len(prefix) :]
    elif "object_init_region" in state.regions:
        state.object_region_short_name = "object_init_region"
    else:
        state.object_region_short_name = "object_init_region"
        state.regions["object_init_region"] = RegionSpec(
            short_name="object_init_region",
            target=state.arena_fixture,
            ranges=[[-0.075, -0.125, -0.025, -0.075]],
            yaw_rotation=[0.0, 0.0],
        )

    # Goal target region.
    for pred in parsed.get("goal_state", []):
        if len(pred) == 3 and pred[0].lower() in ("on", "in"):
            state.goal_target_region = pred[2]
            break

    return state


def format_scene_bddl(state: SceneState) -> str:
    """Serialize a :class:`SceneState` to a LIBERO BDDL template string."""
    lines: list[str] = [
        f"(define (problem {state.problem_name})",
        "  (:domain robosuite)",
        "  (:language $language)",
        "    (:regions",
    ]

    for region in state.regions.values():
        lines.append(f"      ({region.short_name}")
        lines.append(f"          (:target {region.target})")
        if region.has_ranges:
            lines.append("          (:ranges (")
            for r in region.ranges:
                coords = " ".join(f"{v:.4g}" for v in r)
                lines.append(f"              ({coords})")
            lines.append("            )")
            lines.append("          )")
        if region.yaw_rotation is not None:
            y0, y1 = region.yaw_rotation[0], region.yaw_rotation[1]
            lines.append("          (:yaw_rotation (")
            lines.append(f"              ({y0:.6g} {y1:.6g})")
            lines.append("            )")
            lines.append("          )")
        if region.rgba is not None:
            rgba_str = " ".join(f"{c:.4g}" for c in region.rgba)
            lines.append(f"          (:rgba ({rgba_str}))")
        lines.append("      )")

    lines.append("    )")
    lines.append("")
    lines.append("  (:fixtures")
    lines.append(f"    {state.arena_fixture} - {state.arena_category}")
    for fix in state.fixtures:
        lines.append(f"    {fix.instance} - {fix.category}")
    lines.append("  )")
    lines.append("")
    lines.append("  (:objects")
    lines.append("    $instance - $category")
    lines.append("  )")
    lines.append("")
    lines.append("  (:obj_of_interest")
    lines.append("    $instance")
    lines.append("  )")
    lines.append("")
    lines.append("  (:init")
    for fix in state.fixtures:
        lines.append(
            f"    (On {fix.instance} {state.arena_fixture}_{fix.region_short_name})"
        )
    lines.append(
        f"    (On $instance {state.arena_fixture}_{state.object_region_short_name})"
    )
    lines.append("  )")
    lines.append("")
    lines.append("  (:goal")
    lines.append(f"    (And (On $instance {state.goal_target_region}))")
    lines.append("  )")
    lines.append("")
    lines.append(")")
    return "\n".join(lines) + "\n"


def upsert_task_in_yaml(
    yaml_path: Path,
    task_name: str,
    task_entry: dict[str, Any],
) -> None:
    """Insert or update ``task_name`` inside ``tasks.yaml`` while keeping other tasks intact."""
    data = (
        yaml.safe_load(yaml_path.read_text()) if yaml_path.is_file() else {"tasks": {}}
    )
    if (
        not isinstance(data, dict)
        or "tasks" not in data
        or not isinstance(data["tasks"], dict)
    ):
        data = {"tasks": {}}
    data["tasks"][task_name] = task_entry
    yaml_path.write_text(
        yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=100)
    )


# --------------------------------------------------------------------------------------
# Viser Scene Editor App
# --------------------------------------------------------------------------------------


class LiberoSceneEditor:
    """Viser GUI for editing LIBERO BDDL scenes and ``tasks.yaml`` configurations."""

    def __init__(
        self, server: viser.ViserServer, initial_task: str | None = None
    ) -> None:
        self.server = server
        self._mesh_cache: dict[tuple[str, float], trimesh.Trimesh] = {}
        self._updating_ui = False

        # Available assets.
        self.libero_categories = sorted(get_object_dict().keys())
        self.custom_meshes = list_custom_meshes()
        self.all_objects = self.libero_categories + self.custom_meshes
        self.tasks = load_tasks(TASKS_FILE) if TASKS_FILE.is_file() else {}
        self.scene_names = list_scene_names()

        # Current state.
        self.scene_state = SceneState()
        self.current_task_name = initial_task or (
            next(iter(self.tasks)) if self.tasks else "custom_task"
        )
        self.current_scene_name = (
            self.scene_names[0] if self.scene_names else "custom_scene"
        )

        # Active 3D handles (rebuilt when scene structure changes).
        self._gizmo_handles: dict[str, viser.TransformControlsHandle] = {}
        self._region_handles: dict[str, viser.MeshHandle] = {}
        self._object_mesh_handle: viser.MeshHandle | None = None
        self._fixture_mesh_handles: dict[str, viser.MeshHandle] = {}

        self._build_static_environment()
        self._build_gui()

        # Load initial task or scene.
        if initial_task and initial_task in self.tasks:
            self._load_task(initial_task)
        elif self.scene_names:
            self._load_scene(self.scene_names[0])
        else:
            self._rebuild_3d_scene()

    # ------------------------------------------------------------------
    # Static 3D environment (table, grid, robot base reference)
    # ------------------------------------------------------------------

    def _build_static_environment(self) -> None:
        """Render the tabletop, coordinate grid, and robot base reference."""
        self.server.scene.set_up_direction("+z")
        self.server.scene.add_grid(
            "/env/grid",
            width=2.0,
            height=2.0,
            position=(0.0, 0.0, -TABLE_SIZE[2]),
            cell_size=0.1,
            section_size=0.5,
        )
        table_mesh = trimesh.creation.box(extents=TABLE_SIZE)
        table_mesh.apply_translation([0.0, 0.0, -0.5 * TABLE_SIZE[2]])
        self.server.scene.add_mesh_simple(
            "/env/table",
            vertices=np.asarray(table_mesh.vertices, dtype=np.float32),
            faces=np.asarray(table_mesh.faces, dtype=np.uint32),
            color=(195, 165, 130),
            opacity=0.92,
        )
        # World axes at table centre.
        self.server.scene.add_frame(
            "/env/table_origin",
            axes_length=0.12,
            axes_radius=0.004,
            position=(0.0, 0.0, 0.002),
        )
        # Reference marker for Panda robot base (so user knows which side is front/back).
        base_cyl = trimesh.creation.cylinder(radius=0.08, height=0.12, sections=24)
        base_cyl.apply_translation([ROBOT_BASE_XY[0], ROBOT_BASE_XY[1], 0.06])
        self.server.scene.add_mesh_simple(
            "/env/robot_base",
            vertices=np.asarray(base_cyl.vertices, dtype=np.float32),
            faces=np.asarray(base_cyl.faces, dtype=np.uint32),
            color=(120, 125, 135),
            opacity=0.7,
        )
        self.server.scene.add_label(
            "/env/robot_label",
            text="Robot Base (-x)",
            position=(ROBOT_BASE_XY[0], ROBOT_BASE_XY[1], 0.16),
        )

    # ------------------------------------------------------------------
    # Sidebar GUI
    # ------------------------------------------------------------------

    def _build_gui(self) -> None:
        """Create all Viser sidebar controls."""
        gui = self.server.gui

        with gui.add_folder("1. Load Scene / Task"):
            task_options = ["(New Task)"] + sorted(self.tasks.keys())
            default_task = (
                self.current_task_name
                if self.current_task_name in self.tasks
                else "(New Task)"
            )
            self.dd_task = gui.add_dropdown(
                "Load Task", options=task_options, initial_value=default_task
            )
            self.dd_scene = gui.add_dropdown(
                "Load Scene BDDL",
                options=self.scene_names if self.scene_names else ["custom_scene"],
                initial_value=self.current_scene_name,
            )
            self.txt_task_name = gui.add_text(
                "Save Task Name", initial_value=self.current_task_name
            )
            self.txt_scene_name = gui.add_text(
                "Save Scene Name", initial_value=self.current_scene_name
            )

        with gui.add_folder("2. Task Config (tasks.yaml)"):
            self.txt_language = gui.add_text(
                "Language Prompt",
                initial_value="put the object on the target",
            )
            default_obj = (
                "white_yellow_mug"
                if "white_yellow_mug" in self.all_objects
                else (self.all_objects[0] if self.all_objects else "plate")
            )
            self.dd_object = gui.add_dropdown(
                "Target Object",
                options=self.all_objects,
                initial_value=default_obj,
            )
            self.num_mesh_size = gui.add_number(
                "Mesh Size (m)",
                initial_value=0.06,
                min=0.01,
                max=0.5,
                step=0.005,
            )
            self.txt_surface = gui.add_text(
                "Placement Surface",
                initial_value="flat_stove_1_burner",
            )
            self.dd_initial_pose = gui.add_dropdown(
                "Initial Pose",
                options=list(INITIAL_POSES),
                initial_value="upright",
            )
            self.vec_tilt_euler = gui.add_vector3(
                "Tilt Euler (deg)",
                initial_value=(0.0, 0.0, 0.0),
                step=5.0,
            )
            self.chk_mold = gui.add_checkbox("Use Tilt Mold", initial_value=False)
            self.chk_require_upright = gui.add_checkbox(
                "Require Upright", initial_value=False
            )

        with gui.add_folder("3. Scene Fixtures & Regions"):
            default_fix = (
                "flat_stove"
                if "flat_stove" in self.libero_categories
                else self.libero_categories[0]
            )
            self.dd_add_fixture = gui.add_dropdown(
                "Fixture Category",
                options=self.libero_categories,
                initial_value=default_fix,
            )
            self.btn_add_fixture = gui.add_button("Add Fixture to Scene")
            self.btn_add_target_region = gui.add_button("Add Green Target Region")

            self.dd_selected_item = gui.add_dropdown(
                "Selected Item",
                options=["object_init_region"],
                initial_value="object_init_region",
            )
            self.vec_item_xy = gui.add_vector2(
                "Position X, Y (m)",
                initial_value=(0.0, 0.0),
                step=0.005,
            )
            self.num_item_yaw = gui.add_number(
                "Yaw (deg)",
                initial_value=0.0,
                min=-180.0,
                max=180.0,
                step=5.0,
            )
            self.vec_item_size = gui.add_vector2(
                "Region Size dX, dY (m)",
                initial_value=(0.05, 0.05),
                step=0.005,
            )
            self.btn_remove_selected = gui.add_button("Remove Selected Fixture/Region")

        with gui.add_folder("4. Save"):
            self.btn_save_both = gui.add_button("Save BDDL + tasks.yaml", color="green")
            self.btn_save_bddl = gui.add_button("Save Scene BDDL Only")
            self.btn_save_yaml = gui.add_button("Save Task to tasks.yaml Only")
            self.md_status = gui.add_markdown(
                "_Ready. Drag gizmos in 3D to position items._"
            )

        # Wire callbacks.
        self.dd_task.on_update(lambda _: self._on_task_selected())
        self.dd_scene.on_update(lambda _: self._on_scene_selected())
        self.dd_object.on_update(lambda _: self._refresh_object_mesh())
        self.num_mesh_size.on_update(lambda _: self._refresh_object_mesh())
        self.dd_initial_pose.on_update(lambda _: self._refresh_object_mesh())
        self.vec_tilt_euler.on_update(lambda _: self._refresh_object_mesh())

        self.btn_add_fixture.on_click(lambda _: self._on_add_fixture())
        self.btn_add_target_region.on_click(lambda _: self._on_add_target_region())
        self.dd_selected_item.on_update(lambda _: self._sync_inspector_from_selection())
        self.vec_item_xy.on_update(lambda _: self._on_inspector_edited())
        self.num_item_yaw.on_update(lambda _: self._on_inspector_edited())
        self.vec_item_size.on_update(lambda _: self._on_inspector_edited())
        self.btn_remove_selected.on_click(lambda _: self._on_remove_selected())

        self.btn_save_both.on_click(lambda _: self._save_both())
        self.btn_save_bddl.on_click(lambda _: self._save_bddl())
        self.btn_save_yaml.on_click(lambda _: self._save_yaml())

    # ------------------------------------------------------------------
    # Loading tasks & scenes
    # ------------------------------------------------------------------

    def _on_task_selected(self) -> None:
        if self._updating_ui:
            return
        name = self.dd_task.value
        if name == "(New Task)":
            self.txt_task_name.value = "new_task"
            return
        self._load_task(name)

    def _load_task(self, task_name: str) -> None:
        """Populate sidebar and 3D scene from a ``tasks.yaml`` entry."""
        if task_name not in self.tasks:
            return
        spec = self.tasks[task_name]
        self._updating_ui = True
        try:
            self.txt_task_name.value = task_name
            self.txt_language.value = spec.language
            if spec.object and spec.object in self.all_objects:
                self.dd_object.value = spec.object
            self.num_mesh_size.value = float(spec.mesh_size)
            self.txt_surface.value = spec.surface or ""
            self.dd_initial_pose.value = spec.initial_pose
            if spec.tilt_euler is not None:
                self.vec_tilt_euler.value = tuple(float(a) for a in spec.tilt_euler)
            else:
                self.vec_tilt_euler.value = (0.0, 0.0, 0.0)
            self.chk_mold.value = bool(spec.mold)
            self.chk_require_upright.value = bool(spec.require_upright)

            if spec.scene and (SCENES_DIR / f"{spec.scene}.bddl").is_file():
                self.current_scene_name = spec.scene
                if spec.scene in self.scene_names:
                    self.dd_scene.value = spec.scene
                self.txt_scene_name.value = spec.scene
                self.scene_state = parse_scene_bddl(SCENES_DIR / f"{spec.scene}.bddl")
                self.md_status.content = (
                    f"Loaded task `{task_name}` with scene `{spec.scene}`."
                )
            else:
                self.md_status.content = (
                    f"Loaded task `{task_name}` (stock LIBERO task; using current scene template "
                    f"`{self.current_scene_name}` for BDDL editing)."
                )
        finally:
            self._updating_ui = False

        self._rebuild_3d_scene()

    def _on_scene_selected(self) -> None:
        if self._updating_ui:
            return
        self._load_scene(self.dd_scene.value)

    def _load_scene(self, scene_name: str) -> None:
        """Load a ``.bddl`` template from ``simulator/libero_bddl/scenes/``."""
        path = SCENES_DIR / f"{scene_name}.bddl"
        if not path.is_file():
            return
        self.current_scene_name = scene_name
        self._updating_ui = True
        try:
            self.txt_scene_name.value = scene_name
            self.scene_state = parse_scene_bddl(path)
            self.md_status.content = f"Loaded scene `{scene_name}.bddl`."
        finally:
            self._updating_ui = False
        self._rebuild_3d_scene()

    # ------------------------------------------------------------------
    # Mesh helpers
    # ------------------------------------------------------------------

    def _get_mesh(self, obj_name: str, mesh_size: float = 0.06) -> trimesh.Trimesh:
        """Return a cached trimesh for a LIBERO category or custom mesh file."""
        is_custom = obj_name.lower().endswith(MESH_SUFFIXES)
        key = (obj_name, round(mesh_size, 4) if is_custom else 0.0)
        if key not in self._mesh_cache:
            if is_custom:
                self._mesh_cache[key] = load_custom_mesh(obj_name, mesh_size)
            else:
                self._mesh_cache[key] = _trimesh_from_mujoco_object(obj_name)
        return self._mesh_cache[key]

    def _object_pose_rotation(self) -> Rotation:
        """Return the orientation corresponding to ``initial_pose`` and ``tilt_euler``."""
        pose = self.dd_initial_pose.value
        if pose == "lying":
            return Rotation.from_euler("y", 90.0, degrees=True)
        if pose == "tilted":
            rx, ry, rz = self.vec_tilt_euler.value
            return Rotation.from_euler("xyz", [rx, ry, rz], degrees=True)
        return Rotation.identity()

    def _oriented_object_mesh(self) -> trimesh.Trimesh:
        """Return the target object mesh rotated by ``initial_pose`` with bottom resting at z=0."""
        base = self._get_mesh(
            self.dd_object.value, float(self.num_mesh_size.value)
        ).copy()
        rot = self._object_pose_rotation()
        tf = np.eye(4)
        tf[:3, :3] = rot.as_matrix()
        base.apply_transform(tf)
        base.apply_translation([0.0, 0.0, -float(base.bounds[0, 2])])
        return base

    # ------------------------------------------------------------------
    # 3D scene construction & synchronization
    # ------------------------------------------------------------------

    def _clear_dynamic_scene(self) -> None:
        """Remove all dynamic gizmos, meshes, and region pads."""
        for handle in list(self._gizmo_handles.values()):
            handle.remove()
        for handle in list(self._region_handles.values()):
            handle.remove()
        for handle in list(self._fixture_mesh_handles.values()):
            handle.remove()
        if self._object_mesh_handle is not None:
            self._object_mesh_handle.remove()
            self._object_mesh_handle = None
        self._gizmo_handles.clear()
        self._region_handles.clear()
        self._fixture_mesh_handles.clear()

    def _rebuild_3d_scene(self) -> None:
        """Rebuild all interactive 3D gizmos, fixtures, target object, and region pads."""
        self._clear_dynamic_scene()

        fixture_regions = {f.region_short_name: f for f in self.scene_state.fixtures}
        obj_region_name = self.scene_state.object_region_short_name

        # 1. Target object gizmo + mesh + init region pad.
        obj_reg = self.scene_state.regions.get(obj_region_name)
        if obj_reg is not None:
            self._add_gizmo_for_region(obj_region_name, obj_reg, is_object=True)
            self._add_region_pad(obj_region_name, obj_reg, INIT_REGION_RGBA)
            self._refresh_object_mesh()

        # 2. Fixtures.
        for fix in self.scene_state.fixtures:
            reg = self.scene_state.regions.get(fix.region_short_name)
            if reg is None:
                continue
            self._add_gizmo_for_region(fix.region_short_name, reg, is_object=False)
            self._add_region_pad(fix.region_short_name, reg, FIXTURE_REGION_RGBA)
            mesh = self._get_mesh(fix.category)
            self._fixture_mesh_handles[fix.instance] = self._add_trimesh(
                f"/scene/{fix.region_short_name}/mesh",
                mesh,
                fallback_color=DEFAULT_FIXTURE_COLOR,
            )

        # 3. Standalone arena regions (e.g. target_region).
        for short_name, reg in self.scene_state.regions.items():
            if short_name == obj_region_name or short_name in fixture_regions:
                continue
            if reg.target != self.scene_state.arena_fixture or not reg.has_ranges:
                continue
            rgba = tuple(reg.rgba) if reg.rgba else DEFAULT_REGION_RGBA
            self._add_gizmo_for_region(short_name, reg, is_object=False)
            self._add_region_pad(short_name, reg, rgba)

        # Update inspector dropdown options.
        items = list(self._gizmo_handles.keys())
        self._updating_ui = True
        try:
            self.dd_selected_item.options = items if items else ["object_init_region"]
            if self.dd_selected_item.value not in items and items:
                self.dd_selected_item.value = items[0]
        finally:
            self._updating_ui = False
        self._sync_inspector_from_selection()

    def _add_trimesh(
        self,
        path: str,
        mesh: trimesh.Trimesh,
        fallback_color: tuple[int, int, int],
    ) -> viser.MeshHandle:
        """Add a :class:`trimesh.Trimesh` to the Viser scene."""
        has_colors = (
            hasattr(mesh.visual, "vertex_colors")
            and mesh.visual.vertex_colors is not None
            and len(mesh.visual.vertex_colors) == len(mesh.vertices)
        )
        if has_colors:
            return self.server.scene.add_mesh_trimesh(path, mesh=mesh)
        return self.server.scene.add_mesh_simple(
            path,
            vertices=np.asarray(mesh.vertices, dtype=np.float32),
            faces=np.asarray(mesh.faces, dtype=np.uint32),
            color=fallback_color,
        )

    def _refresh_object_mesh(self) -> None:
        """Re-render the target object mesh under its gizmo."""
        obj_reg_name = self.scene_state.object_region_short_name
        if obj_reg_name not in self._gizmo_handles:
            return
        if self._object_mesh_handle is not None:
            self._object_mesh_handle.remove()
        mesh = self._oriented_object_mesh()
        self._object_mesh_handle = self._add_trimesh(
            f"/scene/{obj_reg_name}/mesh",
            mesh,
            fallback_color=DEFAULT_OBJECT_COLOR,
        )

    def _add_region_pad(
        self,
        short_name: str,
        reg: RegionSpec,
        rgba: tuple[float, float, float, float],
    ) -> None:
        """Draw a translucent rectangle on the table showing a BDDL region's extent."""
        if short_name in self._region_handles:
            self._region_handles[short_name].remove()
        dx, dy = reg.size_xy
        pad = trimesh.creation.box(extents=(dx, dy, 0.003))
        pad.apply_translation([0.0, 0.0, 0.0015])
        color = (int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255))
        opacity = float(rgba[3]) if len(rgba) >= 4 else 0.4
        self._region_handles[short_name] = self.server.scene.add_mesh_simple(
            f"/scene/{short_name}/region_pad",
            vertices=np.asarray(pad.vertices, dtype=np.float32),
            faces=np.asarray(pad.faces, dtype=np.uint32),
            color=color,
            opacity=max(0.15, min(opacity, 0.75)),
        )

    def _add_gizmo_for_region(
        self, short_name: str, reg: RegionSpec, is_object: bool
    ) -> None:
        """Attach a planar (X, Y, Yaw) Viser transform gizmo to a region."""
        cx, cy = reg.center_xy
        yaw = reg.yaw_rad
        wxyz = vtf.SO3.from_z_radians(yaw).wxyz
        gizmo = self.server.scene.add_transform_controls(
            f"/scene/{short_name}",
            position=(cx, cy, 0.0),
            wxyz=wxyz,
            scale=0.14 if is_object else 0.18,
            disable_axes=False,
            disable_sliders=False,
            disable_rotations=False,
            active_axes=(True, True, False),
        )
        self._gizmo_handles[short_name] = gizmo

        @gizmo.on_update
        def _on_drag(
            _: Any,
            name: str = short_name,
            handle: viser.TransformControlsHandle = gizmo,
        ) -> None:
            pos = handle.position
            # Keep on tabletop (z = 0).
            if abs(pos[2]) > 1e-4:
                handle.position = (float(pos[0]), float(pos[1]), 0.0)
            rot = vtf.SO3(handle.wxyz)
            yaw_rad = float(rot.as_rpy_radians().yaw)
            region = self.scene_state.regions[name]
            region.set_center_xy(float(pos[0]), float(pos[1]))
            if region.yaw_rotation is not None or abs(yaw_rad) > 1e-3:
                region.set_yaw_rad(yaw_rad)
            if self.dd_selected_item.value == name:
                self._sync_inspector_from_selection()

    # ------------------------------------------------------------------
    # Inspector & scene editing callbacks
    # ------------------------------------------------------------------

    def _sync_inspector_from_selection(self) -> None:
        """Update the sidebar X/Y/Yaw/Size fields from the currently selected region."""
        name = self.dd_selected_item.value
        reg = self.scene_state.regions.get(name)
        if reg is None:
            return
        cx, cy = reg.center_xy
        dx, dy = reg.size_xy
        self._updating_ui = True
        try:
            self.vec_item_xy.value = (round(cx, 4), round(cy, 4))
            self.num_item_yaw.value = round(math.degrees(reg.yaw_rad), 2)
            self.vec_item_size.value = (round(dx, 4), round(dy, 4))
        finally:
            self._updating_ui = False

    def _on_inspector_edited(self) -> None:
        """Apply numeric sidebar edits back to the selected region and its 3D gizmo."""
        if self._updating_ui:
            return
        name = self.dd_selected_item.value
        reg = self.scene_state.regions.get(name)
        if reg is None:
            return
        cx, cy = self.vec_item_xy.value
        yaw_rad = math.radians(float(self.num_item_yaw.value))
        dx, dy = self.vec_item_size.value

        reg.set_center_xy(float(cx), float(cy))
        reg.set_size_xy(float(dx), float(dy))
        reg.set_yaw_rad(yaw_rad)

        gizmo = self._gizmo_handles.get(name)
        if gizmo is not None:
            gizmo.position = (float(cx), float(cy), 0.0)
            gizmo.wxyz = vtf.SO3.from_z_radians(yaw_rad).wxyz

        rgba = (
            INIT_REGION_RGBA
            if name == self.scene_state.object_region_short_name
            else (tuple(reg.rgba) if reg.rgba else FIXTURE_REGION_RGBA)
        )
        self._add_region_pad(name, reg, rgba)

    def _on_add_fixture(self) -> None:
        """Add a new LIBERO fixture to the scene at a free tabletop position."""
        category = self.dd_add_fixture.value
        existing_ids = {f.instance for f in self.scene_state.fixtures}
        idx = 1
        while f"{category}_{idx}" in existing_ids:
            idx += 1
        instance = f"{category}_{idx}"
        reg_name = f"{category}_{idx}_region"
        self.scene_state.regions[reg_name] = RegionSpec(
            short_name=reg_name,
            target=self.scene_state.arena_fixture,
            ranges=[[-0.20, 0.15, -0.15, 0.20]],
            yaw_rotation=[0.0, 0.0],
        )
        self.scene_state.fixtures.append(
            FixtureItem(
                instance=instance, category=category, region_short_name=reg_name
            )
        )
        self._rebuild_3d_scene()
        self.dd_selected_item.value = reg_name
        self.md_status.content = f"Added fixture `{instance}`."

    def _on_add_target_region(self) -> None:
        """Add a green ``target_region`` to the tabletop if not already present."""
        name = "target_region"
        if name in self.scene_state.regions:
            self.md_status.content = "`target_region` already exists in this scene."
            return
        self.scene_state.regions[name] = RegionSpec(
            short_name=name,
            target=self.scene_state.arena_fixture,
            ranges=[[-0.215, 0.105, -0.025, 0.295]],
            rgba=[0.1, 0.7, 0.2, 1.0],
        )
        self.scene_state.goal_target_region = f"{self.scene_state.arena_fixture}_{name}"
        self._rebuild_3d_scene()
        self.dd_selected_item.value = name
        self.md_status.content = "Added `target_region` and set as goal."

    def _on_remove_selected(self) -> None:
        """Remove the currently selected fixture or standalone region (cannot remove object)."""
        name = self.dd_selected_item.value
        if name == self.scene_state.object_region_short_name:
            self.md_status.content = "Cannot remove the target object's init region."
            return
        self.scene_state.fixtures = [
            f for f in self.scene_state.fixtures if f.region_short_name != name
        ]
        self.scene_state.regions.pop(name, None)
        self._rebuild_3d_scene()
        self.md_status.content = f"Removed `{name}`."

    # ------------------------------------------------------------------
    # Saving BDDL & tasks.yaml
    # ------------------------------------------------------------------

    def _sanitized_name(self, raw: str, fallback: str) -> str:
        cleaned = re.sub(r"[^0-9a-zA-Z_]+", "_", raw.strip()).strip("_")
        return cleaned or fallback

    def _save_bddl(self) -> Path:
        """Write the current scene state to ``simulator/libero_bddl/scenes/<name>.bddl``."""
        scene_name = self._sanitized_name(self.txt_scene_name.value, "custom_scene")
        SCENES_DIR.mkdir(parents=True, exist_ok=True)
        out_path = SCENES_DIR / f"{scene_name}.bddl"
        out_path.write_text(format_scene_bddl(self.scene_state))
        self.current_scene_name = scene_name
        self.scene_names = list_scene_names()
        self._updating_ui = True
        try:
            self.dd_scene.options = self.scene_names
            self.dd_scene.value = scene_name
            self.txt_scene_name.value = scene_name
        finally:
            self._updating_ui = False
        self.md_status.content = f"Saved BDDL to `{out_path.relative_to(REPO_ROOT)}`."
        return out_path

    def _save_yaml(self) -> Path:
        """Write the current task configuration to ``simulator/libero_bddl/tasks.yaml``."""
        task_name = self._sanitized_name(self.txt_task_name.value, "custom_task")
        scene_name = self._sanitized_name(self.txt_scene_name.value, "custom_scene")
        obj_name = self.dd_object.value
        surface = self.txt_surface.value.strip() or self.scene_state.goal_target_region
        entry: dict[str, Any] = {
            "scene": scene_name,
            "object": obj_name,
            "surface": surface,
        }
        if obj_name.lower().endswith(MESH_SUFFIXES):
            entry["mesh_size"] = round(float(self.num_mesh_size.value), 4)
        pose = self.dd_initial_pose.value
        if pose != "upright":
            entry["initial_pose"] = pose
        if pose == "tilted":
            entry["tilt_euler"] = [
                round(float(a), 2) for a in self.vec_tilt_euler.value
            ]
            if self.chk_mold.value:
                entry["mold"] = True
        if self.chk_require_upright.value:
            entry["require_upright"] = True
        entry["language"] = self.txt_language.value.strip()

        upsert_task_in_yaml(TASKS_FILE, task_name, entry)
        self.tasks = load_tasks(TASKS_FILE)
        self._updating_ui = True
        try:
            self.dd_task.options = ["(New Task)"] + sorted(self.tasks.keys())
            self.dd_task.value = task_name
            self.txt_task_name.value = task_name
        finally:
            self._updating_ui = False
        self.md_status.content = (
            f"Saved task `{task_name}` to `{TASKS_FILE.relative_to(REPO_ROOT)}`."
        )
        return TASKS_FILE

    def _save_both(self) -> None:
        """Save both the scene BDDL and the ``tasks.yaml`` entry."""
        bddl_path = self._save_bddl()
        yaml_path = self._save_yaml()
        self.md_status.content = (
            f"Saved `{bddl_path.relative_to(REPO_ROOT)}` and updated "
            f"`{yaml_path.relative_to(REPO_ROOT)}`."
        )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Viser GUI for LIBERO BDDL + tasks.yaml editing."
    )
    parser.add_argument("--host", default="0.0.0.0", help="Viser server bind address.")
    parser.add_argument("--port", type=int, default=8080, help="Viser server port.")
    parser.add_argument(
        "--task",
        default=None,
        help="Optional task name from simulator/libero_bddl/tasks.yaml to load on startup.",
    )
    return parser.parse_args()


def main() -> None:
    """Start the Viser server and block until interrupted."""
    args = parse_args()
    server = viser.ViserServer(host=args.host, port=args.port)
    LiberoSceneEditor(server, initial_task=args.task)
    print(f"LIBERO Scene Editor running at http://localhost:{args.port}")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
