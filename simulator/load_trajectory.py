"""Load a trajectory saved by ``libero_simulator.py --save-traj`` and add the derived quantities.

    from simulator.load_trajectory import load_trajectory
    traj = load_trajectory("outputs/traj/<run>/<task>/ep0.npz")
    traj["eef_tilt_deg"], traj["meta"]["final_tilt_deg"], traj["goal_info"]["T"]

Only numpy and scipy are needed, so this runs without the simulator or the policy. The stored keys
are described in :mod:`trajectory_recorder`; this adds the ones that follow from them.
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


def load_trajectory(path: str | Path) -> dict[str, Any]:
    """Return every array of the ``.npz`` at ``path``, plus derived quantities.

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
            stable_steps`` to ``release_step + settle_steps`` (``stable_steps`` defaults to 20, 1 s).
            It equals ``meta["success"]`` for files recorded with this rule, and re-judges older ones.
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

    meta = traj["meta"]
    if "on_stable_face" in traj:
        on_face = traj["on_stable_face"]
    else:
        on_face = traj["stab_nearest_angle_deg"] <= meta.get("max_face_angle_deg", 15.0)
    traj["placed"] = traj["released"] & traj["on_surface"] & traj["at_rest"] & on_face
    release, settle = meta.get("release_step"), meta.get("settle_steps")
    stable = meta.get("stable_steps", 20)
    traj["success"] = bool(
        release is not None
        and settle is not None
        and release + settle < len(traj["placed"])
        and traj["placed"][release + settle - stable : release + settle + 1].all()
    )
    return traj
