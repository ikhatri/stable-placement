"""Load a trajectory saved by ``libero_simulator.py --save-traj`` and add the derived quantities.

    from simulator.load_trajectory import load_trajectory
    traj = load_trajectory("outputs/traj/<run>/<task>/ep0.npz")
    traj["eef_tilt_deg"], traj["meta"]["final_tilt_deg"], traj["goal_info"]["T"]

Only numpy and scipy are needed, so this runs without the simulator or the policy. The stored keys
are described in :mod:`trajectory_recorder`; this adds the ones that follow from them.

To re-judge success over many files, :func:`judge_trajectory` reads only the arrays the judgement
needs, which is much faster than :func:`load_trajectory`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

# Column of the robosuite grip-site rotation that points from the hand towards the fingertips
# (trajectory_recorder.APPROACH_AXIS).
APPROACH_AXIS = 2


def load_trajectory(
    path: str | Path,
    surface_margin: float | None = None,
    surface_z_tol: float = 0.01,
    xy_check: str = "center",
    support_tol: float = 0.003,
    max_tilt_change_deg: float | None = None,
    stable_seconds: float | None = None,
) -> dict[str, Any]:
    """Return every array of the ``.npz`` at ``path``, plus derived quantities.

    Args:
        path: The ``ep<k>.npz`` file.
        surface_margin: If given, re-judge ``on_surface`` offline with this inset (m) of the goal's
            xy footprint instead of the recorded flag (see :func:`rejudge_on_surface`); ``placed``
            and ``success`` then follow from it. ``None`` keeps the recorded ``on_surface``.
        surface_z_tol: When re-judging: how far (m) the object's lowest point may be from the
            goal's surface height for it to count as resting on the goal.
        xy_check: When re-judging: ``"center"`` (the object's centre over the goal, as the online
            check) or ``"support"`` (any of its supporting points over the goal, so it may hang over
            the edge). ``"support"`` re-judges even without ``surface_margin`` (then 0).
        support_tol: With ``xy_check="support"``: vertices within this height (m) of the object's
            lowest point count as supporting points.
        max_tilt_change_deg: If given, success also requires that the object did not tip over after
            the release: ``tilt_change_deg`` below this many degrees. ``None`` skips the check.
        stable_seconds: If given, judge the object placed over only the last this-many seconds of
            the settling (``release_step + settle_steps``), instead of the recorded
            ``stable_steps`` (1 s); e.g. 0.5 waits 1.5 s after the release and judges 0.5 s.

    Added keys:
        ``meta`` (dict): the parsed ``meta_json``.
        ``eef_tilt_deg`` (T + 1,): angle between the gripper's approach axis and world -z.
        ``eef_rotvec_from_down`` (T + 1, 3): world-frame axis-angle rotation (rad) from
            ``R_eef_down`` to the gripper's orientation; ``eef_rot_from_down_deg`` (T + 1,) its angle.
        ``stab_nearest_face`` (T + 1,): the stable face whose normal is closest to ``stab_n``, and
            ``stab_nearest_angle_deg`` (T + 1,) the angle between them: how far the object is from
            resting on its nearest stable face (unlike ``obj_tilt_deg``, which measures from upright).
        ``placed`` (T + 1,): released, on the surface, at rest and on a stable face (``on_stable_face``,
            or for files recorded before it, ``stab_nearest_angle_deg`` within
            ``meta["max_face_angle_deg"]``, default 15).
        ``success`` (bool): ``placed`` at every state from ``release_step + settle_steps -
            stable_steps`` to ``release_step + settle_steps`` (``stable_steps`` defaults to 20, 1 s,
            or follows ``stable_seconds``); ``success_window`` the ``[first, last]`` state judged.
            It equals ``meta["success"]`` for files recorded with this rule, and re-judges older ones.
            With ``max_tilt_change_deg``, it also needs ``tilt_change_deg`` below that.
        ``tilt_change_deg`` (float): ``|obj_tilt_deg|`` change (deg) from ``release_step`` to
            ``release_step + settle_steps``, i.e. how far the object's up axis turned from world
            ``+z`` after it was let go (``nan`` without a release or a recording that short). A
            large value means it tipped over, even if it came to rest on another stable face.
        When re-judging: ``on_surface`` is replaced by the re-judged flag, the recorded one
        is kept as ``on_surface_recorded``, and ``obj_min_z`` (T + 1,) is the object's lowest point.
    """
    with np.load(path) as data:
        traj: dict[str, Any] = {key: data[key] for key in data.files}
    traj["meta"] = json.loads(str(traj["meta_json"]))

    R_eef = traj["eef_T"][:, :3, :3]
    approach = R_eef[:, :, APPROACH_AXIS]
    traj["eef_tilt_deg"] = np.degrees(np.arccos(np.clip(-approach[:, 2], -1.0, 1.0)))
    rotvec = Rotation.from_matrix(R_eef @ traj["R_eef_down"].T).as_rotvec()
    traj["eef_rotvec_from_down"] = rotvec
    traj["eef_rot_from_down_deg"] = np.degrees(np.linalg.norm(rotvec, axis=1))

    cos = traj["stab_n"] @ traj["stable_face_normals"].T  # (T + 1, K)
    nearest = np.argmax(cos, axis=1)
    traj["stab_nearest_face"] = nearest
    traj["stab_nearest_angle_deg"] = np.degrees(
        np.arccos(np.clip(cos[np.arange(len(cos)), nearest], -1.0, 1.0))
    )

    _judge(
        traj,
        surface_margin,
        surface_z_tol,
        xy_check,
        support_tol,
        max_tilt_change_deg,
        stable_seconds,
    )
    return traj


# Arrays judge_trajectory reads (the ones the success judgement uses).
JUDGE_KEYS = (
    "meta_json",
    "released",
    "on_surface",
    "at_rest",
    "on_stable_face",
    "stab_n",
    "stable_face_normals",
    "obj_T",
    "obj_tilt_deg",
    "mesh_vertices",
    "goal_info",
)


def judge_trajectory(
    path: str | Path,
    surface_margin: float | None = None,
    surface_z_tol: float = 0.01,
    xy_check: str = "center",
    support_tol: float = 0.003,
    max_tilt_change_deg: float | None = None,
    stable_seconds: float | None = None,
) -> dict[str, Any]:
    """Re-judge one recording's success, reading only the arrays that needs.

    Same options and same ``success`` as :func:`load_trajectory`, without its other derived
    quantities and without reading the large per-inference arrays, so it is much faster. When
    re-judging the surface, only the states of ``success_window`` are re-judged; the other states
    of ``on_surface`` keep the recorded flag and ``obj_min_z`` is ``nan`` there.

    Returns:
        The arrays of :data:`JUDGE_KEYS` the file has, plus ``meta``, ``placed``,
        ``tilt_change_deg``, ``success`` and ``success_window`` (and, when re-judging the surface,
        ``on_surface_recorded`` and ``obj_min_z``).
    """
    with np.load(path) as data:
        traj: dict[str, Any] = {
            key: data[key] for key in JUDGE_KEYS if key in data.files
        }
    traj["meta"] = json.loads(str(traj["meta_json"]))
    _judge(
        traj,
        surface_margin,
        surface_z_tol,
        xy_check,
        support_tol,
        max_tilt_change_deg,
        stable_seconds,
        window_only=True,
    )
    return traj


def _judge(
    traj: dict[str, Any],
    surface_margin: float | None,
    surface_z_tol: float,
    xy_check: str,
    support_tol: float,
    max_tilt_change_deg: float | None,
    stable_seconds: float | None,
    window_only: bool = False,
) -> None:
    """Add ``placed``, ``tilt_change_deg``, ``success`` and ``success_window`` to ``traj`` in place.

    See :func:`load_trajectory` for the options. Re-judging the surface replaces ``on_surface``
    (keeping the recorded flag as ``on_surface_recorded``) and adds ``obj_min_z``; with
    ``window_only``, only the states of ``success_window`` are re-judged (the rest keep the
    recorded flag), which is all ``success`` needs.
    """
    meta = traj["meta"]
    n_states = len(traj["released"])
    release, settle = meta.get("release_step"), meta.get("settle_steps")
    stable = meta.get("stable_steps", 20)
    if stable_seconds is not None:
        stable = round(stable_seconds * meta.get("control_freq", 20.0))
    judged = release is not None and settle is not None and release + settle < n_states
    if judged and not 0 < stable <= settle:
        raise ValueError(f"need 0 < stable steps ({stable}) <= settle steps ({settle})")
    window = (
        np.arange(release + settle - stable, release + settle + 1) if judged else None
    )
    if surface_margin is not None or xy_check != "center":
        steps = None
        if window_only:
            steps = window if window is not None else np.zeros(0, dtype=int)
        on_surface, min_z = rejudge_on_surface(
            traj,
            0.0 if surface_margin is None else surface_margin,
            surface_z_tol,
            xy_check,
            support_tol,
            steps,
        )
        traj["on_surface_recorded"] = traj["on_surface"]
        if steps is None:
            traj["on_surface"], traj["obj_min_z"] = on_surface, min_z
        else:
            traj["on_surface"] = traj["on_surface"].copy()
            traj["on_surface"][steps] = on_surface
            traj["obj_min_z"] = np.full(n_states, np.nan)
            traj["obj_min_z"][steps] = min_z
    if "on_stable_face" in traj:
        on_face = traj["on_stable_face"]
    else:  # recorded before the flag: nearest stable face within the recorded tolerance
        cos = traj["stab_n"] @ traj["stable_face_normals"].T
        angle = np.degrees(np.arccos(np.clip(cos.max(axis=1), -1.0, 1.0)))
        on_face = angle <= meta.get("max_face_angle_deg", 15.0)
    traj["placed"] = traj["released"] & traj["on_surface"] & traj["at_rest"] & on_face
    traj["success_window"] = (
        [release + settle - stable, release + settle] if judged else None
    )
    traj["tilt_change_deg"] = (
        abs(
            float(traj["obj_tilt_deg"][release + settle])
            - float(traj["obj_tilt_deg"][release])
        )
        if judged
        else float("nan")
    )
    traj["success"] = bool(
        judged
        and traj["placed"][release + settle - stable : release + settle + 1].all()
        and (
            max_tilt_change_deg is None or traj["tilt_change_deg"] < max_tilt_change_deg
        )
    )


def rejudge_on_surface(
    traj: dict[str, Any],
    surface_margin: float,
    surface_z_tol: float = 0.01,
    xy_check: str = "center",
    support_tol: float = 0.003,
    steps: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-judge ``on_surface`` from a recording, without the simulator.

    A state counts as on the surface when

    * with ``xy_check="center"``, the object's centre (its body origin, ``obj_T``) lies in the
      goal's xy footprint (``goal_info["xy_bounds"]``) inset by ``surface_margin``, as the online
      check does; with ``xy_check="support"``, at least one of its supporting points (mesh vertices
      within ``support_tol`` of its lowest point) does, so the object may hang over the goal's edge
      as long as it rests on the goal and does not fall (the at-rest and window checks), and
    * the lowest point of the object's mesh (``mesh_vertices`` placed with ``obj_T``) is within
      ``surface_z_tol`` of the goal's surface height (``goal_info["surface_z"]``). This stands in
      for the online contact test (touching the goal, not the table), which is not recorded: on a
      raised goal it also rules out the object lying on the table.

    The goal's footprint and height are those at the start of the episode, so a goal pushed during
    the episode is judged where it started. With the margin the rollout was recorded with, this
    agrees with the recorded ``on_surface`` on all but 1 of ~70k released, at-rest states of the
    rollouts in ``outputs/`` (tolerance 1 cm).

    Args:
        traj: The arrays of a recording (as :func:`load_trajectory` reads them).
        surface_margin: Inset (m) of the goal's xy footprint the centre must lie in; negative grows it.
        surface_z_tol: Largest distance (m) between the object's lowest point and the goal's surface.
        xy_check: ``"center"`` or ``"support"`` (see above).
        support_tol: Height (m) above the lowest point within which a vertex supports the object.
        steps: State indices to judge; ``None`` judges every state. Meshes can have tens of
            thousands of vertices, so states are processed a few at a time.

    Returns:
        ``on_surface`` bool and ``obj_min_z`` the object's lowest point (m), one per judged state
        (``(T + 1,)`` when ``steps`` is ``None``).

    Raises:
        KeyError: If the recording lacks ``mesh_vertices`` or the ``goal_info`` fields ``xy_bounds``
            and ``surface_z`` (recordings made before they were added).
        ValueError: If ``xy_check`` is neither ``"center"`` nor ``"support"``.
    """
    goal = traj["goal_info"]
    names = goal.dtype.names or ()
    if (
        "xy_bounds" not in names
        or "surface_z" not in names
        or "mesh_vertices" not in traj
    ):
        raise KeyError("recording lacks goal_info xy_bounds/surface_z or mesh_vertices")
    if xy_check not in ("center", "support"):
        raise ValueError(f"xy_check must be 'center' or 'support', not {xy_check!r}")
    obj_T = traj["obj_T"] if steps is None else traj["obj_T"][steps]
    vertices = traj["mesh_vertices"]
    lo, hi = goal["xy_bounds"]
    lo, hi = lo + surface_margin, hi - surface_margin
    min_z = np.empty(len(obj_T))
    inside = np.empty(len(obj_T), dtype=bool)
    chunk = max(1, 2_000_000 // max(len(vertices), 1))  # ~2M vertex positions per chunk
    for start in range(0, len(obj_T), chunk):
        T = obj_T[start : start + chunk]
        # world position of every vertex at these states, (n, M, 3)
        world = np.einsum("tij,mj->tmi", T[:, :3, :3], vertices) + T[:, None, :3, 3]
        z_min = world[..., 2].min(axis=1)
        min_z[start : start + len(T)] = z_min
        if xy_check == "center":
            center = T[:, :2, 3]
            inside[start : start + len(T)] = np.all(
                (center >= lo) & (center <= hi), axis=1
            )
        else:
            support = world[..., 2] <= z_min[:, None] + support_tol  # (n, M)
            over = np.all((world[..., :2] >= lo) & (world[..., :2] <= hi), axis=2)
            inside[start : start + len(T)] = np.any(support & over, axis=1)
    on_goal = np.abs(min_z - float(goal["surface_z"])) <= surface_z_tol
    return inside & on_goal, min_z
