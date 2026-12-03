"""Replay rollouts saved with ``libero_simulator.py --save-traj`` in Viser, one or several overlaid.

    python scripts/trajectory_gui.py outputs/traj/<run>/<task>/ep0.npz
    python scripts/trajectory_gui.py outputs/traj/<run>/<task>          # first ep*.npz in it
    python scripts/trajectory_gui.py A/ep0.npz B/ep0.npz --labels "g=0" "g=10"   # overlaid

With several trajectories (e.g. the same seed with and without guidance), every one is drawn at
the same control step in its own colour (object, gripper, paths, its ``n`` path on the sphere and
its curves in the plots). The one chosen under *Runs → details* is drawn opaque and also gets the
stability field, its gradient, the denoising predictions and the readouts; a run that has ended
stays at its last state.

The scene shows, at the selected control step,

* the object mesh at its pose, its up axis (orange) against world +z (grey), and its path;
* the gripper (hand and fingers at their recorded opening) at the grip site, its approach axis
  (cyan) against world -z (grey), and its path;
* the goal's region (green) from ``goal_info``, at the height of the surface to place on;
* the Panda arm at the recorded joint angles (robosuite's visual meshes, placed by forward
  kinematics; ``--no-robot`` skips it, *View → robot arm* hides it).

With one trajectory, paths are coloured by phase: grey before the grasp (the object's path is a
point then, so it is the gripper's), red while held (guidance on if the scale is not 0), blue after
the release. With several, each has its own colour, dimmed before the grasp and paler after the
release. The object's path is the thicker one.

Beside it, the **stability sphere**: the score ``S(n)`` of every body-frame gravity direction ``n``
(colour) and its ascent direction (arrows), the stable-face normals (brightness = responsibility),
the path ``n`` took so far, and the current ``n`` with its gradient. In the *world* frame (default)
the sphere turns with the object, so gravity always pierces it at the bottom and the field rotates
under it: that is how the field the object sees changes along the trajectory. In the *body* frame
the field stands still and ``n`` moves over it.

For the inference call whose chunk is being executed, the sphere also shows the path of ``n`` that
the chunk's clean-action estimate implies over its executed steps, at the denoising step chosen
with the *denoising step* slider (or all of them, from dark at t = 1 to bright at the last step):
this is how guidance bends the plan towards a stable face while the chunk is being generated.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import viser
import viser.transforms as vtf
from matplotlib import colormaps
from viser import uplot

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _path in (_PROJECT_ROOT / "simulator", _PROJECT_ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from load_trajectory import load_trajectory
from stability_gui import fibonacci_sphere, score_field

SCORE_COLOR_MAP = colormaps["turbo"]
DENOISE_COLOR_MAP = colormaps["plasma"]
PHASE_COLORS = {
    "approach": (160, 160, 160),
    "held": (235, 80, 60),
    "released": (70, 140, 255),
}
RUN_COLORS = (
    (235, 85, 60),
    (60, 140, 255),
    (240, 180, 40),
    (190, 90, 230),
    (40, 200, 200),
)
OBJECT_COLOR = (232, 190, 145)
GRIPPER_COLOR = (200, 200, 210)
GOAL_COLOR = (60, 200, 90)
UP_COLOR = (255, 150, 30)
APPROACH_COLOR = (40, 220, 230)
REFERENCE_COLOR = (150, 150, 150)
GRADIENT_COLOR = (255, 60, 60)
APPROACH_AXIS = 2  # grip-site column pointing from the hand to the fingertips

# Panda gripper in the grip-site frame (robosuite panda_gripper.xml): the fingers slide along
# local x and reach from about 4.5 cm behind the grip site to 1 cm past it.
FINGER_DIMENSIONS = (0.012, 0.02, 0.056)
FINGER_Z = -0.017
HAND_DIMENSIONS = (0.2, 0.06, 0.05)
HAND_Z = -0.07


def se3(rotation: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Return the homogeneous 4x4 transform with ``rotation`` and ``position``."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotation, position
    return T


def wxyz(rotation: np.ndarray) -> np.ndarray:
    """Return the ``wxyz`` quaternion of a 3x3 rotation matrix."""
    return vtf.SO3.from_matrix(rotation).wxyz


def segments(points: np.ndarray) -> np.ndarray:
    """Return the ``(N - 1, 2, 3)`` segments of the polyline through ``(N, 3)`` points."""
    return np.stack([points[:-1], points[1:]], axis=1)


def colormap_rgb(cmap: Any, values: np.ndarray) -> np.ndarray:
    """Return ``(N, 3)`` uint8 colours of ``values`` in ``[0, 1]``."""
    return (cmap(np.clip(values, 0.0, 1.0))[:, :3] * 255.0).astype(np.uint8)


def hex_color(rgb: tuple[int, int, int]) -> str:
    """Return ``#rrggbb`` for an RGB triple."""
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def blend(rgb: Any, other: Any, amount: float) -> np.ndarray:
    """Return ``rgb`` moved ``amount`` of the way towards ``other``, as uint8."""
    rgb, other = np.asarray(rgb, dtype=np.float64), np.asarray(other, dtype=np.float64)
    return ((1.0 - amount) * rgb + amount * other).round().astype(np.uint8)


def hold_last(values: np.ndarray, length: int) -> np.ndarray:
    """Return ``values`` as float, extended to ``length`` by repeating its last value."""
    values = np.asarray(values, dtype=np.float64)
    return np.concatenate([values, np.full(length - len(values), values[-1])])


class ArmModel:
    """Forward kinematics and visual meshes of robosuite's Panda arm with its gripper.

    A trajectory that recorded ``link_T`` places each body where the simulator had it. For an
    older one, the arm is posed by forward kinematics from the joint angles: it is built on its
    own (no mount, no scene), so its base sits at the origin, and ``robot_base_T`` (or, if that
    is missing too, the first recorded gripper pose) gives where the base was.
    """

    def __init__(self) -> None:
        import mujoco
        from robosuite.models.grippers import PandaGripper
        from robosuite.models.robots import Panda

        robot = Panda()
        robot.add_gripper(PandaGripper())
        self.mujoco = mujoco
        self.model = robot.get_model(mode="mujoco")
        self.data = mujoco.MjData(self.model)
        model = self.model

        def joint_addresses(names: list[str]) -> np.ndarray:
            ids = [
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names
            ]
            if min(ids) < 0:
                raise ValueError(f"the Panda model lacks one of the joints {names}")
            return model.jnt_qposadr[ids]

        self.arm_qpos = joint_addresses([f"robot0_joint{i}" for i in range(1, 8)])
        self.finger_qpos = joint_addresses(
            ["gripper0_finger_joint1", "gripper0_finger_joint2"]
        )
        self.grip_site = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site"
        )
        self.body_names = {
            body: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body)
            for body in range(model.nbody)
        }

        # Visual meshes (geom group 1), grouped by body, each with its pose in the body frame.
        self.bodies: dict[int, list[dict[str, Any]]] = {}
        for geom in range(model.ngeom):
            if (
                model.geom_group[geom] != 1
                or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH
            ):
                continue
            mesh = model.geom_dataid[geom]
            vert, face = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
            material = model.geom_matid[geom]
            rgba = model.mat_rgba[material] if material >= 0 else model.geom_rgba[geom]
            self.bodies.setdefault(int(model.geom_bodyid[geom]), []).append(
                {
                    "vertices": model.mesh_vert[vert : vert + model.mesh_vertnum[mesh]],
                    "faces": model.mesh_face[face : face + model.mesh_facenum[mesh]],
                    "color": tuple(int(c) for c in (255 * rgba[:3]).round()),
                    "position": model.geom_pos[geom].copy(),
                    "wxyz": model.geom_quat[geom].copy(),
                }
            )

    def forward(self, arm_q: np.ndarray, finger_q: np.ndarray) -> None:
        """Set the joint angles and compute every body's pose."""
        self.data.qpos[self.arm_qpos] = arm_q
        self.data.qpos[self.finger_qpos] = finger_q
        self.mujoco.mj_kinematics(self.model, self.data)

    def body_pose(self, body: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the ``wxyz`` and position of ``body`` in the arm's base frame, after :meth:`forward`."""
        return self.data.xquat[body].copy(), self.data.xpos[body].copy()

    def link_columns(self, traj: dict[str, Any]) -> dict[int, int] | None:
        """Return, for each body with meshes, its index in ``traj["link_T"]``; ``None`` if not all
        of them were recorded (or nothing was)."""
        if "link_T" not in traj:
            return None
        names = [str(name) for name in traj["link_names"]]
        wanted = {body: self.body_names[body] for body in self.bodies}
        if not set(wanted.values()) <= set(names):
            return None
        return {body: names.index(name) for body, name in wanted.items()}

    def base_pose(self, traj: dict[str, Any]) -> np.ndarray:
        """Return the 4x4 world pose of the arm's base in ``traj``: ``robot_base_T`` if it was
        recorded, else from the first gripper pose.

        Raises:
            ValueError: If the recorded joints are not the Panda's seven arm joints.
        """
        names = [str(n) for n in traj["arm_joint_names"]]
        if names != [f"robot0_joint{i}" for i in range(1, 8)]:
            raise ValueError(f"not a Panda arm: joints {names}")
        if "robot_base_T" in traj:
            return traj["robot_base_T"]
        self.forward(traj["arm_qpos"][0], traj["gripper_qpos"][0])
        site = se3(
            self.data.site_xmat[self.grip_site].reshape(3, 3),
            self.data.site_xpos[self.grip_site],
        )
        return traj["eef_T"][0] @ np.linalg.inv(site)


class Run:
    """One loaded trajectory and what the viewer precomputes for it.

    Args:
        traj: The trajectory, as :func:`load_trajectory.load_trajectory` returns it.
        label: Name shown in the GUI and the plot legends.
        color: The run's colour when several are overlaid, or ``None`` for phase colours.
    """

    def __init__(
        self, traj: dict[str, Any], label: str, color: tuple[int, int, int] | None
    ) -> None:
        self.traj, self.label, self.color = traj, label, color
        self.meta = traj["meta"]
        self.n_states = len(traj["obj_T"])
        self.n_denoise = traj["den_t"].shape[1]
        self.down = traj["stab_down"] / np.linalg.norm(traj["stab_down"])

        grasp, release = self.meta.get("grasp_step"), self.meta.get("release_step")
        steps = np.arange(self.n_states)
        self.phase = np.where(
            (release is not None) & (steps >= (release or 0)),
            "released",
            np.where((grasp is not None) & (steps >= (grasp or 0)), "held", "approach"),
        )
        if color is None:
            self.path_rgb = np.array(
                [PHASE_COLORS[p] for p in self.phase], dtype=np.uint8
            )
        else:
            shade = {
                "approach": blend(color, (110, 110, 110), 0.6),
                "held": np.asarray(color, dtype=np.uint8),
                "released": blend(color, (255, 255, 255), 0.45),
            }
            self.path_rgb = np.array([shade[p] for p in self.phase], dtype=np.uint8)
        self.object_color = (
            OBJECT_COLOR if color is None else tuple(blend(OBJECT_COLOR, color, 0.5))
        )

        # The chunk executed from state k is the latest call made at or before step k + 1.
        self.call_of_state = (
            np.searchsorted(traj["call_step"], steps + 1, side="right") - 1
        )
        # Body-frame gravity directions implied by each call's predictions, starting from the
        # direction at the call: (N, S, 1 + n_action_steps, 3).
        start = np.einsum("nji,j->ni", traj["call_obj_T"][:, :3, :3], self.down)
        pred = np.einsum("nskji,j->nski", traj["den_pred_obj_R"], self.down)
        start = np.broadcast_to(start[:, None, None], (*pred.shape[:2], 1, 3))
        self.pred_n = np.concatenate([start, pred], axis=2)

    def clamp(self, step: int) -> int:
        """Return ``step``, or this run's last state if it ended before."""
        return min(step, self.n_states - 1)


class TrajectoryViewer:
    """Viser scene and GUI replaying one or several saved trajectories at the same control step.

    Args:
        server: Viser server to publish to.
        runs: The trajectories; the first one starts as the detailed one.
        resolution: Number of probe directions on the stability sphere.
        arm: The arm to draw, or ``None`` not to draw it.
    """

    def __init__(
        self,
        server: viser.ViserServer,
        runs: list[Run],
        resolution: int,
        arm: ArmModel | None = None,
    ) -> None:
        self.server, self.runs, self.arm = server, runs, arm
        self.resolution = resolution
        self.n_states = max(run.n_states for run in runs)
        self.n_denoise = runs[0].n_denoise
        self.control_freq = float(runs[0].meta["control_freq"])
        self.lock = threading.Lock()
        self.active = 0
        self._fields: dict[int, tuple[np.ndarray, ...]] = {}

        positions = np.concatenate(
            [run.traj[key][:, :3, 3] for run in runs for key in ("obj_T", "eef_T")],
            axis=0,
        )
        self.center = positions.mean(axis=0)
        self.sphere_radius = 0.12

        self._build_gui()
        self._build_static_scene()
        self._build_field()
        self.update()

    @property
    def run(self) -> Run:
        """The run shown in detail."""
        return self.runs[self.active]

    @property
    def traj(self) -> dict[str, Any]:
        """The detailed run's trajectory."""
        return self.run.traj

    # ----------------------------------------------------------------------------------
    # GUI
    # ----------------------------------------------------------------------------------

    def _build_gui(self) -> None:
        """Create the run, playback, denoising, readout, plot and view controls."""
        gui = self.server.gui
        if len(self.runs) == 1:
            meta = self.run.meta
            gui.add_markdown(
                f"`{meta.get('task', '?')}`: **{meta.get('task_instruction', '')}**  \n"
                f"object `{meta.get('object')}` → goal `{meta.get('goal')}`  \n"
                f"guidance scale {meta.get('guidance_scale')}, seed {meta.get('seed')}, "
                f"{'success' if meta.get('success') else 'fail'}  \n"
                f"grasp {meta.get('grasp_step')}, release {meta.get('release_step')}, "
                f"tilt at release {_fmt(meta.get('tilt_at_release_deg'))}°, "
                f"final {_fmt(meta.get('final_tilt_deg'))}°"
            )
        else:
            meta = self.runs[0].meta
            rows = [
                "| run | scale | seed | result | grasp | release | tilt rel. | final |",
                "|---|---|---|---|---|---|---|---|",
            ]
            for run in self.runs:
                m = run.meta
                swatch = f'<span style="color:{hex_color(run.color)}">■</span>'
                rows.append(
                    f"| {swatch} {run.label} | {m.get('guidance_scale')} | {m.get('seed')} | "
                    f"{'success' if m.get('success') else 'fail'} | {m.get('grasp_step')} | "
                    f"{m.get('release_step')} | {_fmt(m.get('tilt_at_release_deg'))}° | "
                    f"{_fmt(m.get('final_tilt_deg'))}° |"
                )
            gui.add_markdown(
                f"`{meta.get('task', '?')}`: **{meta.get('task_instruction', '')}**  \n"
                f"object `{meta.get('object')}` → goal `{meta.get('goal')}`\n\n"
                + "\n".join(rows)
            )
        with gui.add_folder("Runs", visible=len(self.runs) > 1):
            self.detail_dropdown = gui.add_dropdown(
                "details",
                tuple(run.label for run in self.runs),
                initial_value=self.runs[0].label,
            )
            self.run_toggles = [
                gui.add_checkbox(f"show {run.label}", True) for run in self.runs
            ]
            self.ghost_opacity = gui.add_slider(
                "others' opacity", min=0.1, max=1.0, step=0.05, initial_value=0.4
            )
        with gui.add_folder("Playback"):
            self.playing = False
            self.play_button = gui.add_button("▶ Play")
            self.step_slider = gui.add_slider(
                "step", min=0, max=self.n_states - 1, step=1, initial_value=0
            )
            self.fps = gui.add_slider(
                "steps / s", min=1, max=40, step=1, initial_value=10
            )
            buttons = gui.add_button_group(
                "jump", ("◀", "▶", "grasp", "release", "end")
            )
        with gui.add_folder("Denoising"):
            self.denoise_slider = gui.add_slider(
                "denoising step",
                min=0,
                max=self.n_denoise - 1,
                step=1,
                initial_value=self.n_denoise - 1,
            )
            self.all_denoise = gui.add_checkbox("all denoising paths", True)
            self.call_readout = gui.add_markdown("")
        with gui.add_folder("State"):
            self.state_readout = gui.add_markdown("")
        with gui.add_folder("Plots"):
            self._build_plots()
        with gui.add_folder("View", expand_by_default=False):
            self.frame_dropdown = gui.add_dropdown(
                "sphere frame", ("world", "body"), initial_value="world"
            )
            self.sphere_position = gui.add_vector3(
                "sphere position",
                initial_value=tuple(
                    (self.center + np.array([0.0, -0.45, 0.2])).round(3)
                ),
                step=0.01,
            )
            self.show_field = gui.add_checkbox("score field", True)
            self.show_flow = gui.add_checkbox("ascent arrows", True)
            self.show_robot = gui.add_checkbox(
                "robot arm", self.arm is not None, disabled=self.arm is None
            )
            self.show_trails = gui.add_checkbox("paths", True)
            self.show_pred = gui.add_checkbox("predicted paths", True)
            self.mesh_opacity = gui.add_slider(
                "object opacity", min=0.1, max=1.0, step=0.05, initial_value=1.0
            )

        @self.play_button.on_click
        def _(_: Any) -> None:
            if not self.playing and int(self.step_slider.value) >= self.n_states - 1:
                self.step_slider.value = 0  # replay from the start
            self._set_playing(not self.playing)

        @buttons.on_click
        def _(event: Any) -> None:
            value = event.target.value
            current = int(self.step_slider.value)
            target = {
                "◀": current - 1,
                "▶": current + 1,
                "grasp": self.run.meta.get("grasp_step"),
                "release": self.run.meta.get("release_step"),
                "end": self.run.n_states - 1,
            }[value]
            if target is not None:
                self.step_slider.value = int(np.clip(target, 0, self.n_states - 1))

        @self.detail_dropdown.on_update
        def _(_: Any) -> None:
            labels = [run.label for run in self.runs]
            with self.lock:
                self.active = labels.index(self.detail_dropdown.value)
                self._build_field()
            self.update()

        for handle in (
            self.step_slider,
            self.denoise_slider,
            self.all_denoise,
            self.frame_dropdown,
            self.sphere_position,
            self.show_robot,
            self.show_trails,
            self.show_pred,
            self.mesh_opacity,
            self.ghost_opacity,
            *self.run_toggles,
        ):
            handle.on_update(lambda _: self.update())
        for handle in (self.show_field, self.show_flow):
            handle.on_update(lambda _: self._apply_field_visibility())

    def _build_plots(self) -> None:
        """Create the time-series plots.

        Each curve is drawn up to the current step (its end is where the replay is), against
        fixed axes. uPlot only skips ``null`` gaps, and numpy arrays reach it as typed arrays that
        cannot hold one: a ``nan`` anywhere would turn the y range into ``nan`` and blank the plot,
        so no series holds a ``nan``; a run that has ended holds its last value.
        """
        gui = self.server.gui
        multi = len(self.runs) > 1
        times = np.arange(self.n_states) / self.control_freq
        x_range = [0.0, float(times[-1]) if len(times) > 1 else 1.0]

        if multi:
            tilt_keys = ("obj_tilt_deg", "eef_tilt_deg")
            tilt_series = tuple(
                uplot.Series(
                    label=f"{name} {run.label}",
                    stroke=hex_color(run.color),
                    width=2 if name == "object" else 1,
                    dash=[] if name == "object" else [6, 4],
                )
                for run in self.runs
                for name in ("object", "EE")
            )
            score_series = tuple(
                uplot.Series(label=run.label, stroke=hex_color(run.color), width=2)
                for run in self.runs
            )
        else:
            tilt_keys = (
                "obj_tilt_deg",
                "stab_nearest_angle_deg",
                "eef_tilt_deg",
                "eef_rot_from_down_deg",
            )
            tilt_series = (
                uplot.Series(label="object tilt", stroke="#ff9620", width=2),
                uplot.Series(label="to nearest stable face", stroke="#ffd060", width=1),
                uplot.Series(label="EE tilt", stroke="#28dce6", width=2),
                uplot.Series(label="EE rot. from down", stroke="#2080ff", width=1),
            )
            score_series = (
                uplot.Series(label="stability score", stroke="#e050e0", width=2),
            )
        self._tilt_values = np.stack(
            [
                hold_last(run.traj[key], self.n_states)
                for run in self.runs
                for key in tilt_keys
            ]
        )
        self._score_values = np.stack(
            [hold_last(run.traj["stab_score"], self.n_states) for run in self.runs]
        )
        self._plot_t = times

        def scales(values: np.ndarray, x: list[float]) -> dict[str, uplot.Scale]:
            low, high = float(np.min(values)), float(np.max(values))
            margin = 0.05 * max(high - low, 1e-6)
            return {
                "x": {"time": False, "auto": False, "range": x},
                "y": {"auto": False, "range": [low - margin, high + margin]},
            }

        self.tilt_plot = gui.add_uplot(
            data=self._tilt_data(0),
            series=(uplot.Series(label="time (s)"), *tilt_series),
            title="angles (deg)" + (": object solid, EE dashed" if multi else ""),
            scales=scales(self._tilt_values, x_range),
            aspect=1.6,
        )
        self.score_plot = gui.add_uplot(
            data=self._score_data(0),
            series=(uplot.Series(label="time (s)"), *score_series),
            title="stability score S",
            scales=scales(self._score_values, x_range),
            aspect=2.2,
        )

        # Latency per call: runs call at the same cadence, so they share the call times of the
        # longest run; a run that made fewer calls holds its last value.
        longest = max(self.runs, key=lambda run: len(run.traj["call_step"]))
        call_t = (longest.traj["call_step"] - 1) / self.control_freq
        latency_data: list[np.ndarray] = [call_t]
        latency_series: list[uplot.Series] = [uplot.Series(label="time (s)")]
        for run in self.runs:
            for key, name, stroke in (
                ("call_latency_ms", "call latency", "#90c0ff"),
                ("call_guidance_ms", "guidance part", "#ff6040"),
            ):
                values = np.nan_to_num(run.traj[key], nan=0.0)
                latency_data.append(hold_last(values, len(call_t)))
                latency_series.append(
                    uplot.Series(
                        label=f"{name} {run.label}" if multi else name,
                        stroke=hex_color(run.color) if multi else stroke,
                        width=2 if key == "call_latency_ms" else 1,
                        dash=[6, 4] if multi and key == "call_guidance_ms" else [],
                        points={"show": True, "size": 5},
                    )
                )
        gui.add_uplot(
            data=tuple(latency_data),
            series=tuple(latency_series),
            title="inference latency (ms per call)"
            + (": total solid, guidance dashed" if multi else ""),
            scales=scales(np.stack(latency_data[1:]), [0.0, float(call_t.max())]),
            aspect=2.2,
        )
        self.denoise_plot = gui.add_uplot(
            data=self._denoise_data(0),
            series=(
                uplot.Series(label="denoising step"),
                uplot.Series(label="mean predicted S", stroke="#e050e0", width=2),
                uplot.Series(label="last predicted S", stroke="#ffd060", width=2),
            ),
            title="predicted score of the detailed run's chunk, per denoising step",
            scales={"x": {"time": False, "auto": True}, "y": {"auto": True}},
            aspect=2.2,
        )

    def _tilt_data(self, step: int) -> tuple[np.ndarray, ...]:
        """Return the angle curves up to ``step``."""
        return (self._plot_t[: step + 1], *self._tilt_values[:, : step + 1])

    def _score_data(self, step: int) -> tuple[np.ndarray, ...]:
        """Return the score curves up to ``step``."""
        return (self._plot_t[: step + 1], *self._score_values[:, : step + 1])

    def _denoise_data(self, call: int) -> tuple[np.ndarray, ...]:
        scores = self.traj["den_pred_score"][max(call, 0)]  # (S, n_action_steps)
        return (
            np.arange(len(scores), dtype=np.float64),
            scores.mean(axis=1),
            scores[:, -1],
        )

    # ----------------------------------------------------------------------------------
    # Scene
    # ----------------------------------------------------------------------------------

    def _build_static_scene(self) -> None:
        """Create the nodes that do not change with the step: grid, goal, meshes, gripper."""
        scene = self.server.scene
        scene.set_up_direction("+z")
        scene.add_grid(
            "/grid",
            width=3.0,
            height=3.0,
            cell_size=0.1,
            position=(self.center[0], self.center[1], 0.0),
        )

        goal = self.runs[0].traj["goal_info"]
        lo, hi = goal["xy_bounds"]
        if "surface_z" in goal.dtype.names:
            goal_z, note = float(goal["surface_z"]), ""
        else:  # saved before surface_z existed: a fixture region's site may sit below its top
            goal_z, note = (
                float(goal["T"][2, 3]),
                " (site height; surface not recorded)",
            )
        scene.add_box(
            "/goal/region",
            color=GOAL_COLOR,
            dimensions=(hi[0] - lo[0], hi[1] - lo[1], 0.004),
            opacity=0.45,
            position=((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, goal_z + 0.002),
        )
        scene.add_label(
            "/goal/label",
            text=f"goal: {goal['name']}{note}",
            position=((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, goal_z + 0.03),
        )

        up_arrow = {"shaft_radius": 0.004, "head_radius": 0.01, "head_length": 0.02}
        for index, run in enumerate(self.runs):
            root = f"/runs/{index}"
            run.object_frame = scene.add_frame(f"{root}/object", show_axes=False)
            run.object_mesh = scene.add_mesh_simple(
                f"{root}/object/mesh",
                vertices=run.traj["mesh_vertices"],
                faces=run.traj["mesh_faces"],
                color=run.object_color,
            )
            up = run.traj["up_axis"] / np.linalg.norm(run.traj["up_axis"])
            scene.add_arrows(
                f"{root}/object/up",
                points=np.array([[[0.0, 0.0, 0.0], (0.15 * up).tolist()]]),
                colors=UP_COLOR,
                **up_arrow,
            )
            run.eef_frame = scene.add_frame(
                f"{root}/eef", show_axes=True, axes_length=0.05, axes_radius=0.003
            )
            # Hand and fingers as boxes, shown when the arm is not.
            run.schematic = scene.add_frame(f"{root}/eef/schematic", show_axes=False)
            run.hand = scene.add_box(
                f"{root}/eef/schematic/hand",
                color=GRIPPER_COLOR if run.color is None else run.color,
                dimensions=HAND_DIMENSIONS,
                position=(0.0, 0.0, HAND_Z),
                opacity=0.6,
            )
            approach = np.zeros(3)
            approach[APPROACH_AXIS] = 0.12
            scene.add_arrows(
                f"{root}/eef/approach",
                points=np.array([[[0.0, 0.0, 0.0], approach.tolist()]]),
                colors=APPROACH_COLOR,
                **up_arrow,
            )
            run.robot_root, run.robot_frames, run.robot_meshes = None, {}, []
            if self.arm is not None:
                try:
                    self._add_robot(index, run)
                except ValueError as error:  # e.g. not a Panda
                    print(f"not drawing the arm of {run.label}: {error}")

        self.sphere = scene.add_frame("/sphere", show_axes=False)

    def _add_robot(self, index: int, run: Run) -> None:
        """Add run ``index``'s arm: a frame at its base, a frame per body, the body's meshes."""
        scene, arm = self.server.scene, self.arm
        run.link_columns = arm.link_columns(run.traj)
        # Recorded link poses are in the world frame; forward kinematics is in the base's.
        base = np.eye(4) if run.link_columns else arm.base_pose(run.traj)
        root = f"/runs/{index}/robot"
        run.robot_root = scene.add_frame(
            root, show_axes=False, wxyz=wxyz(base[:3, :3]), position=base[:3, 3]
        )
        for body, geoms in arm.bodies.items():
            frame = scene.add_frame(f"{root}/body{body}", show_axes=False)
            run.robot_frames[body] = frame
            for number, geom in enumerate(geoms):
                run.robot_meshes.append(
                    scene.add_mesh_simple(
                        f"{root}/body{body}/mesh{number}",
                        vertices=geom["vertices"],
                        faces=geom["faces"],
                        color=geom["color"],
                        wxyz=geom["wxyz"],
                        position=geom["position"],
                    )
                )

    def _field(self, index: int) -> tuple[np.ndarray, ...]:
        """Return (and cache) the probe directions, scores and gradients of run ``index``'s field."""
        if index not in self._fields:
            traj = self.runs[index].traj
            directions = fibonacci_sphere(self.resolution)
            scores, gradients = score_field(
                torch.from_numpy(directions),
                torch.from_numpy(np.log(traj["stable_probabilities"])),
                torch.from_numpy(traj["stable_face_normals"]),
                float(traj["stab_beta"]),
            )
            self._fields[index] = (directions, scores.numpy(), gradients.numpy())
        return self._fields[index]

    def _build_field(self) -> None:
        """Draw the detailed run's score field and ascent arrows on the sphere."""
        scene = self.server.scene
        directions, scores, gradients = self._field(self.active)
        self.score_range = (float(scores.min()), float(scores.max()))
        colors = colormap_rgb(
            SCORE_COLOR_MAP,
            (scores - self.score_range[0])
            / max(self.score_range[1] - self.score_range[0], 1e-12),
        )
        self.field_cloud = scene.add_point_cloud(
            "/sphere/field",
            points=self.sphere_radius * directions,
            colors=colors,
            point_size=0.004,
            point_shape="circle",
        )
        stride = max(int(np.ceil(len(directions) / 350.0)), 1)
        flow = directions[::stride]
        grads = gradients[::stride]
        norms = np.linalg.norm(grads, axis=1, keepdims=True)
        lengths = (
            0.3 * self.sphere_radius * np.tanh(2.0 * norms / max(norms.max(), 1e-12))
        )
        starts = self.sphere_radius * flow
        self.flow_arrows = scene.add_arrows(
            "/sphere/flow",
            points=np.stack(
                [starts, starts + grads / np.maximum(norms, 1e-12) * lengths], axis=1
            ),
            colors=colors[::stride],
            shaft_radius=0.0008,
            head_radius=0.0025,
            head_length=0.006,
        )
        scene.remove_by_name("/sphere/stable_normals")
        self._apply_field_visibility()

    def _apply_field_visibility(self) -> None:
        self.field_cloud.visible = self.show_field.value
        self.flow_arrows.visible = self.show_flow.value

    def update(self) -> None:
        """Redraw everything that depends on the step, the denoising step or the view."""
        with self.lock:
            self._update()

    def _update(self) -> None:
        scene = self.server.scene
        step = int(self.step_slider.value)
        s = int(self.denoise_slider.value)
        k = self.run.clamp(step)
        call = int(self.run.call_of_state[k])

        for index, run in enumerate(self.runs):
            self._update_run(index, run, step)

        # Reference arrows and labels for the detailed run only.
        traj = self.traj
        p_obj, p_eef = traj["obj_T"][k, :3, 3], traj["eef_T"][k, :3, 3]
        scene.add_arrows(
            "/refs",
            points=np.array(
                [
                    [p_obj, p_obj + np.array([0.0, 0.0, 0.15])],
                    [p_eef, p_eef + np.array([0.0, 0.0, -0.12])],
                ]
            ),
            colors=REFERENCE_COLOR,
            shaft_radius=0.002,
            head_radius=0.006,
            head_length=0.015,
        )
        scene.add_label(
            "/object_label",
            text=f"object tilt {traj['obj_tilt_deg'][k]:.1f}°",
            position=p_obj + np.array([0.0, 0.0, 0.18]),
        )
        scene.add_label(
            "/eef_label",
            text=f"EE tilt {traj['eef_tilt_deg'][k]:.1f}°  "
            f"rot. from down {traj['eef_rot_from_down_deg'][k]:.1f}°",
            position=p_eef + np.array([0.0, 0.0, 0.06]),
        )

        self._update_sphere(k, s, call, traj["obj_T"][k, :3, :3], step)
        self._update_readouts(k, s, call)
        self.tilt_plot.data = self._tilt_data(step)
        self.score_plot.data = self._score_data(step)
        self.denoise_plot.data = self._denoise_data(call)

    def _update_run(self, index: int, run: Run, step: int) -> None:
        """Place run ``index``'s object and gripper at ``step`` and redraw its paths."""
        scene, traj = self.server.scene, run.traj
        shown = bool(self.run_toggles[index].value)
        root = f"/runs/{index}"
        scene.remove_by_name(f"{root}/paths")
        robot = shown and run.robot_root is not None and bool(self.show_robot.value)
        for handle in (run.object_frame, run.eef_frame):
            handle.visible = shown
        if run.robot_root is not None:
            run.robot_root.visible = robot
        run.schematic.visible = not robot
        if not shown:
            return
        k = run.clamp(step)
        detailed = index == self.active
        opacity = float(self.mesh_opacity.value)
        if not detailed:
            opacity = min(opacity, float(self.ghost_opacity.value))
        run.object_frame.wxyz = wxyz(traj["obj_T"][k, :3, :3])
        run.object_frame.position = traj["obj_T"][k, :3, 3]
        run.object_mesh.opacity = opacity
        run.eef_frame.wxyz = wxyz(traj["eef_T"][k, :3, :3])
        run.eef_frame.position = traj["eef_T"][k, :3, 3]
        run.hand.opacity = 0.6 if detailed else min(0.6, opacity)
        q = traj["gripper_qpos"][k]
        if robot:
            if run.link_columns:
                for body, frame in run.robot_frames.items():
                    T = traj["link_T"][k, run.link_columns[body]]
                    frame.wxyz, frame.position = wxyz(T[:3, :3]), T[:3, 3]
            else:
                self.arm.forward(traj["arm_qpos"][k], q)
                for body, frame in run.robot_frames.items():
                    frame.wxyz, frame.position = self.arm.body_pose(body)
            for mesh in run.robot_meshes:
                mesh.opacity = 1.0 if detailed else opacity
        for name, offset in (("left", -abs(q[0])), ("right", abs(q[1]))):
            scene.add_box(
                f"{root}/eef/schematic/finger_{name}",
                color=GRIPPER_COLOR if run.color is None else run.color,
                dimensions=FINGER_DIMENSIONS,
                position=(offset - np.sign(offset) * 0.006, 0.0, FINGER_Z),
                opacity=1.0 if detailed else opacity,
            )
        if self.show_trails.value and k > 0:
            for name, key in (("object", "obj_T"), ("eef", "eef_T")):
                scene.add_line_segments(
                    f"{root}/paths/{name}",
                    points=segments(traj[key][: k + 1, :3, 3]),
                    colors=np.repeat(run.path_rgb[1 : k + 1, None], 2, axis=1),
                    thickness=3.0 if name == "object" else 1.5,
                    thickness_units="screen",
                )

    def _update_sphere(
        self, k: int, s: int, call: int, R_obj: np.ndarray, step: int
    ) -> None:
        """Redraw the stability sphere's moving parts for state ``k`` of the detailed run.

        ``step`` is the slider's step, for the other runs' ``n`` paths.
        """
        traj, scene, r = self.traj, self.server.scene, self.sphere_radius
        down = self.run.down
        center = np.asarray(self.sphere_position.value, dtype=np.float64)
        world = self.frame_dropdown.value == "world"
        self.sphere.position = center
        self.sphere.wxyz = wxyz(R_obj) if world else np.array([1.0, 0.0, 0.0, 0.0])

        scene.add_arrows(
            "/sphere_gravity",
            points=np.array(
                [[center, center + 1.35 * r * (down if world else np.zeros(3))]]
            ),
            colors=(250, 220, 40),
            shaft_radius=0.0015,
            head_radius=0.005,
            head_length=0.012,
            visible=world,
        )
        scene.add_label(
            "/sphere_label",
            text=f"S = {traj['stab_score'][k]:.2f}  ({self.frame_dropdown.value} frame"
            + (f", {self.run.label}" if len(self.runs) > 1 else "")
            + ")",
            position=center + np.array([0.0, 0.0, 1.3 * r]),
        )

        weights = traj["stab_resp"][k]
        for index, normal in enumerate(traj["stable_face_normals"]):
            strength = float(weights[index]) / max(float(weights.max()), 1e-9)
            scene.add_arrows(
                f"/sphere/stable_normals/{index}",
                points=np.array([[[0.0, 0.0, 0.0], (1.2 * r * normal).tolist()]]),
                colors=tuple(int(30 + 225 * strength * c) for c in (0.35, 0.85, 1.0)),
                shaft_radius=0.0015,
                head_radius=0.005,
                head_length=0.012,
            )

        # Every shown run's path of n (body frame, so they share the sphere).
        scene.remove_by_name("/sphere/path")
        if self.show_trails.value:
            for index, run in enumerate(self.runs):
                kr = run.clamp(step)
                if not self.run_toggles[index].value or kr == 0:
                    continue
                scene.add_line_segments(
                    f"/sphere/path/{index}",
                    points=segments(1.01 * r * run.traj["stab_n"][: kr + 1]),
                    colors=np.repeat(run.path_rgb[1 : kr + 1, None], 2, axis=1),
                    thickness=3.0 if index == self.active else 2.0,
                    thickness_units="screen",
                )
        scene.remove_by_name("/sphere/others")
        for index, run in enumerate(self.runs):
            if index == self.active or not self.run_toggles[index].value:
                continue
            scene.add_icosphere(
                f"/sphere/others/{index}",
                radius=0.006,
                color=run.color,
                position=1.01 * r * run.traj["stab_n"][run.clamp(step)],
            )

        n = traj["stab_n"]
        low, high = self.score_range
        level = (traj["stab_score"][k] - low) / max(high - low, 1e-12)
        scene.add_icosphere(
            "/sphere/now",
            radius=0.008,
            color=tuple(
                int(c) for c in colormap_rgb(SCORE_COLOR_MAP, np.array([level]))[0]
            ),
            position=1.01 * r * n[k],
        )
        grad = traj["stab_grad_tangent"][k]
        grad_norm = float(np.linalg.norm(grad))
        tip = n[k] * r * 1.01
        if grad_norm > 1e-9:
            tip = tip + grad / grad_norm * 0.6 * r * np.tanh(
                grad_norm / float(traj["stab_beta"])
            )
        scene.add_arrows(
            "/sphere/gradient",
            points=np.array([[1.01 * r * n[k], tip]]),
            colors=GRADIENT_COLOR,
            shaft_radius=0.002,
            head_radius=0.006,
            head_length=0.014,
        )

        # Predicted paths of the chunk being executed, per denoising step.
        scene.remove_by_name("/sphere/pred")
        if self.show_pred.value and call >= 0:
            paths = self.run.pred_n[call] * 1.02 * r  # (S, 1 + n_action_steps, 3)
            shown = range(len(paths)) if self.all_denoise.value else [s]
            for index in shown:
                color = colormap_rgb(
                    DENOISE_COLOR_MAP,
                    np.array([0.15 + 0.85 * index / max(len(paths) - 1, 1)]),
                )[0]
                scene.add_line_segments(
                    f"/sphere/pred/{index}",
                    points=segments(paths[index]),
                    colors=tuple(int(c) for c in color),
                    thickness=4.0 if index == s else 1.5,
                    thickness_units="screen",
                )

    def _update_readouts(self, k: int, s: int, call: int) -> None:
        """Write the state and inference-call panels of the detailed run."""
        traj, run = self.traj, self.run
        resp = ", ".join(f"{w:.2f}" for w in traj["stab_resp"][k])
        rotvec = traj["eef_rotvec_from_down"][k]
        angle = np.linalg.norm(rotvec)
        axis = rotvec / angle if angle > 1e-9 else np.zeros(3)
        q = traj["gripper_qpos"][k]
        ended = (
            f" (ended at {run.n_states - 1})"
            if int(self.step_slider.value) > run.n_states - 1
            else ""
        )
        self.state_readout.content = (
            (f"**{run.label}**  \n" if len(self.runs) > 1 else "")
            + f"step **{k}** / {run.n_states - 1}{ended}, t = {traj['time_s'][k]:.2f} s, "
            f"phase **{run.phase[k]}**  \n"
            f"released {bool(traj['released'][k])}, on surface "
            f"{bool(traj['on_surface'][k])}, at rest {bool(traj['at_rest'][k])}, on stable face "
            f"{bool(traj['stab_nearest_angle_deg'][k] <= traj['meta'].get('max_face_angle_deg', 15.0))}"
            f" → placed **{bool(traj['placed'][k])}**  \n"
            f"object tilt **{traj['obj_tilt_deg'][k]:.1f}°**, nearest stable face "
            f"{traj['stab_nearest_face'][k]} at {traj['stab_nearest_angle_deg'][k]:.1f}°  \n"
            f"S = **{traj['stab_score'][k]:.3f}**, responsibilities [{resp}]  \n"
            f"EE tilt **{traj['eef_tilt_deg'][k]:.1f}°**, rotation from down "
            f"{np.degrees(angle):.1f}° about ({axis[0]:.2f}, {axis[1]:.2f}, {axis[2]:.2f})  \n"
            f"gripper opening {1000 * (abs(q[0]) + abs(q[1])):.1f} mm  \n"
            f"arm q (deg): {np.array2string(np.degrees(traj['arm_qpos'][k]), precision=0)}"
        )
        if call < 0:
            self.call_readout.content = "no inference call yet"
            return
        rows = [
            "| s | t | cost | ‖∇‖ | clip | ‖g‖/‖v‖ | S̄ pred |",
            "|---|---|---|---|---|---|---|",
        ]
        for i in range(traj["den_t"].shape[1]):
            ratio = traj["den_guidance_norm"][call, i] / max(
                traj["den_v_norm"][call, i], 1e-12
            )
            mark = "**" if i == s else ""
            rows.append(
                f"| {mark}{i}{mark} | {traj['den_t'][call, i]:.2f} | "
                f"{_fmt(traj['den_cost'][call, i], 2)} | "
                f"{_fmt(traj['den_grad_norm'][call, i], 2)} | "
                f"{_fmt(traj['den_clip_factor'][call, i], 2)} | {_fmt(ratio, 2)} | "
                f"{traj['den_pred_score'][call, i].mean():.2f} |"
            )
        self.call_readout.content = (
            f"call **{call}** (made at step {traj['call_step'][call]}), "
            f"guided **{bool(traj['call_guided'][call])}**  \n"
            f"latency {traj['call_latency_ms'][call]:.0f} ms, guidance "
            f"{traj['call_guidance_ms'][call]:.0f} ms\n\n" + "\n".join(rows)
        )

    def _set_playing(self, playing: bool) -> None:
        """Start or pause playback and relabel the play button."""
        self.playing = playing
        self.play_button.label = "⏸ Pause" if playing else "▶ Play"

    def run_forever(self) -> None:
        """Advance one step per tick while playing, pausing at the last step; loop forever."""
        while True:
            if self.playing:
                k = int(self.step_slider.value)
                if k >= self.n_states - 1:
                    self._set_playing(False)
                else:
                    self.step_slider.value = k + 1
            time.sleep(1.0 / float(self.fps.value))


def _fmt(value: Any, digits: int = 1) -> str:
    """Format a float, or ``-`` for ``None``/``nan``."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "-"
    return f"{float(value):.{digits}f}"


def resolve_path(path: Path) -> Path:
    """Return ``path`` if it is a file, else the first ``ep*.npz`` under it."""
    if path.is_file():
        return path
    found = sorted(path.rglob("ep*.npz"))
    if not found:
        raise SystemExit(f"no ep*.npz under {path}")
    return found[0]


def default_labels(trajs: list[dict[str, Any]], paths: list[Path]) -> list[str]:
    """Name each run by its guidance scale and seed, adding its file's run folder if not unique."""
    labels = [
        f"g={t['meta'].get('guidance_scale')} s={t['meta'].get('seed')}" for t in trajs
    ]
    if len(set(labels)) < len(labels):
        labels = [
            f"{label} ({path.parent.parent.name}/{path.stem})"
            for label, path in zip(labels, paths)
        ]
    if len(set(labels)) < len(labels):
        labels = [f"{label} #{i}" for i, label in enumerate(labels)]
    return labels


def main() -> None:
    """Load the trajectories and serve the viewer."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "paths",
        type=Path,
        nargs="+",
        help="ep*.npz files, or folders containing one; several are overlaid",
    )
    parser.add_argument(
        "--labels", nargs="+", help="a name per trajectory (default: scale and seed)"
    )
    parser.add_argument(
        "--no-robot",
        action="store_true",
        help="do not draw the arm (and do not load robosuite for it)",
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--resolution",
        type=int,
        default=2500,
        help="probe points on the stability sphere",
    )
    args = parser.parse_args()

    paths = [resolve_path(path) for path in args.paths]
    if len(paths) > len(RUN_COLORS):
        raise SystemExit(f"at most {len(RUN_COLORS)} trajectories at once")
    trajs = []
    for path in paths:
        print(f"loading {path}")
        trajs.append(load_trajectory(path))
    labels = args.labels or default_labels(trajs, paths)
    if len(labels) != len(paths):
        raise SystemExit("give one --labels entry per trajectory")
    if len(set(labels)) < len(labels):
        raise SystemExit("--labels must be distinct")
    runs = [
        Run(traj, label, RUN_COLORS[i] if len(paths) > 1 else None)
        for i, (traj, label) in enumerate(zip(trajs, labels))
    ]
    server = viser.ViserServer(port=args.port)
    arm = None
    if not args.no_robot:
        try:
            arm = ArmModel()
        except (ImportError, ValueError) as error:  # no robosuite, or no such joints
            print(f"not drawing the arm: {error}")
    viewer = TrajectoryViewer(server, runs, args.resolution, arm)
    eye = viewer.center + np.array([0.9, -1.1, 0.6])
    server.initial_camera.position = tuple(eye)
    server.initial_camera.look_at = tuple(viewer.center + np.array([0.0, -0.2, 0.0]))
    print(f"trajectory viewer on http://localhost:{server.get_port()}")
    viewer.run_forever()


if __name__ == "__main__":
    main()
