# Trajectory logging and the trajectory viewer

`simulator/libero_simulator.py --save-traj` records every control step of a rollout to one `.npz`
per episode. `scripts/trajectory_gui.py` replays one or several of these files in Viser.

- [Recording a rollout](#recording-a-rollout)
- [What the `.npz` contains](#what-the-npz-contains)
  - [The main quantities](#the-main-quantities)
  - [Everything else](#everything-else)
- [Loading a file in Python](#loading-a-file-in-python)
- [Viewing one trajectory](#viewing-one-trajectory)
- [Overlaying two trajectories](#overlaying-two-trajectories)

## Recording a rollout

```bash
python simulator/libero_simulator.py plate_microwave_x90 \
  --tasks-file simulator/libero_bddl/plate_bowl_fixture_experiments.yaml \
  --n-episodes 1 --seed 1000 --guidance_scale 10 --max-steps 300 \
  --save-traj --out outputs/traj
```

This writes `outputs/traj/<timestamp>/<task>/ep<k>.npz`; episode `k` uses seed `seed + k`.

An episode runs until `--settle-seconds` (default 2 s, which is 40 steps at 20 Hz) after the
object is released, and the policy keeps acting during that time. If the object is never
released, the episode stops at `--max-steps` and fails. A release close to the limit can extend
the episode past `--max-steps` by up to the settle time. See [Success](#success) for how the
episode is judged.


## What the `.npz` contains

### Conventions

- Every pose is a **4×4 homogeneous SE(3) matrix in the world frame**: rotation in `[:3, :3]`,
  translation in `[:3, 3]`. Positions are in metres, angles in degrees unless the name says
  otherwise.
- World `+z` is up. The simulation runs at **20 Hz** (`meta.control_freq`).
- Array lengths:
  - **Per state**, length `T + 1`: index 0 is the state after reset, index `k` the state after the
    `k`-th control step.
  - **Per action**, length `T`: action `k` moves state `k` to state `k + 1`.
  - **Per inference call**, length `N`: the policy is queried once per action chunk, every
    `n_action_steps` (10) control steps.
- The file contains only numpy arrays. `np.load(path)` reads it without `allow_pickle`.
  `meta_json` is a JSON string.

### The main quantities

#### 1. Target object pose: `obj_T` (T+1, 4, 4)

The world pose of the object's root body at every state. `[:3, :3]` is its rotation `R` and
`[:3, 3]` its position `t`.

Related keys:

- `mesh_vertices` (V, 3) and `mesh_faces` (F, 3): the object mesh in its own body frame. Apply
  `obj_T[k]` to place it.
- `up_axis` (3,): the axis in the object's body frame that points along world `+z` when the
  object stands upright.
- `meta.object`: the object's instance name, e.g. `plate_1`.

#### 2. Goal position and surface: `goal_info` (record, stored once)

A single structured record. Read its fields as `d["goal_info"]["T"]`.

| field | meaning |
|---|---|
| `name` | the place target, e.g. `microwave_1_top_side` (same as `meta.goal`) |
| `kind` | `"site"` for a BDDL region, `"body"` for an object or fixture |
| `T` (4, 4) | world pose of the region's site, or of the body's root |
| `xy_bounds` (2, 2) | world xy extent `[[x_lo, y_lo], [x_hi, y_hi]]` of the region, or of the body's collision geometry |
| `surface_z` | height of the surface the object should rest on |


#### 3. End-effector pose: `eef_T` (T+1, 4, 4)

The world pose of robosuite's `grip_site`: the tool centre point between the fingertips. In this
frame:

- **local z** (column 2) is the approach axis, pointing from the hand towards the fingertips. It
  points along world `-z` when the gripper points straight down.
- **local x** is the axis the fingers slide along.

`gripper_qpos` (T+1, 2) holds the two finger joints in metres. Their absolute values add up to the
opening, e.g. ±0.039 means 78 mm open.

#### 4. Arm joints and links, and the robot base

| key | shape | meaning |
|---|---|---|
| `arm_qpos` | (T+1, 7) | arm joint angles, rad, in the order of `arm_joint_names` |
| `arm_joint_names` | (7,) | `robot0_joint1` … `robot0_joint7` |
| `link_T` | (T+1, L, 4, 4) | world pose of every robot body, in the order of `link_names` |
| `link_names` | (L,) | the robot's bodies: `robot0_base`, `robot0_link0`…`link7`, `robot0_right_hand`, the gripper and fingers, the mount |
| `robot_base_T` | (4, 4) | world pose of the robot's root body (`robot0_base`), stored once |

To get the pose of one link:

```python
names = list(d["link_names"])
link7_T = d["link_T"][:, names.index("robot0_link7")]
```

The base does not move. In the LIBERO scenes it is at (−0.51, 0, 0.42) with no rotation.

#### 5. Stability score

The stability model scores an object orientation by how likely the object is to stay put if it is
let go in that orientation:

`S = log Σ_k p_k exp(β n·n_k)`.

The terms are:

- `n = Rᵀ · down` is the gravity direction seen in the object's body frame. The score depends on
  the rotation only through `n`, which is a point on the unit sphere.
- `n_k` are the normals of the mesh's stable resting faces, and `p_k` their probabilities.

The score is evaluated at the object's actual pose at every state:

| key | shape | meaning |
|---|---|---|
| `stab_score` | (T+1,) | `S`; higher is more stable |
| `stab_n` | (T+1, 3) | body-frame gravity direction `n` |
| `stab_grad_n` | (T+1, 3) | `dS/dn` |
| `stab_grad_tangent` | (T+1, 3) | `dS/dn` projected onto the sphere at `n`: the direction in which the score increases fastest |
| `stab_resp` | (T+1, K) | responsibility of each stable face, `softmax_k(log p_k + β n·n_k)`: which face the object is heading for |

The model itself, stored once:

- `stable_probabilities` (K,)
- `stable_face_normals` (K, 3), in the body frame
- `stable_transforms` (K, 4, 4)
- `stab_beta`
- `stab_down`

#### 6. Settling angle after release

The tilt is the angle between the object's up axis (`up_axis`, rotated into the world frame) and
world `+z`. It is 0° when the object is upright.

| key | meaning |
|---|---|
| `obj_tilt_deg` (T+1,) | tilt at every state |
| `meta.release_step` | the step at which the object was released: the first of 3 steps in a row, after the grasp, in which the gripper does not touch it |
| `meta.tilt_at_release_deg` | tilt at `release_step` |
| `meta.final_tilt_deg` | tilt `settle_steps` (40 steps, 2 s) after the release: the angle the object settled to |
| `meta.end_tilt_deg` | tilt at the last state. It is the only one of the three that is set if the object was never released |
| `meta.settle_steps` | the settle time in steps |

#### Success

A state counts as **placed** when all four per-state flags hold:

| key (T+1,) | meaning |
|---|---|
| `released` | the gripper does not touch the object |
| `on_surface` | the object rests on the goal surface (touches it, not the table, centre inside `xy_bounds` with a 1 cm margin; for a fixture's region, on its top, not in a drawer) |
| `on_surface_support` | the same, but at least one point the object rests on is inside `xy_bounds` (no margin), so it may hang over the edge. Recorded since 2026-12-10; used for `meta.success_support` |
| `at_rest` | speed below 2 cm/s and 0.3 rad/s |
| `on_stable_face` | the body-frame gravity direction `stab_n` is within `meta.max_face_angle_deg` (15°) of a stable face's normal. Any stable face counts, not only the upright one |

The episode **succeeds** (`meta.success`) if every state in `meta.success_window` is placed. The
window runs from `release_step + settle_steps - stable_steps` to `release_step + settle_steps`,
i.e. from 1 s to 2 s after the release (`--stable-seconds`, default 1 s). The first second after
the release is left for the object to land. Without a release, the episode fails.

Since 2026-12-10 the rollout also judges a second rule, `meta.success_support`: `on_surface_support`
instead of `on_surface`, over `meta.success_support_window`, the last 0.5 s
(`--support-stable-seconds`, `meta.support_stable_steps`). The success rates we report use this
rule, but computed offline from the `.npz` with `simulator/eval_metrics.py --xy-check support
--stable-seconds 0.5`, which judges old and new recordings alike. See "Success rates from saved
rollouts" in the [README](../README.md#success-rates-from-saved-rollouts).

`load_trajectory()` adds `placed` (T+1,) and `success`, computed the same way. It also re-judges
files recorded before this rule: those lack `on_stable_face`, so `stab_nearest_angle_deg` ≤ 15° is
used instead.

#### 7. How far the end effector turns from vertical

The `.npz` stores the reference orientation `R_eef_down` (3, 3). It points the approach axis
straight down (world `-z`) and keeps the gripper's yaw from the start of the episode.

The angles follow from `eef_T`, so they are not stored. `load_trajectory()` adds them:

| key (added on load) | shape | meaning |
|---|---|---|
| `eef_tilt_deg` | (T+1,) | angle between the approach axis and world `-z`: how far the gripper leans away from pointing straight down. Yaw about the vertical does not count |
| `eef_rot_from_down_deg` | (T+1,) | the full rotation angle from `R_eef_down` to the gripper's orientation, including any yaw |
| `eef_rotvec_from_down` | (T+1, 3) | that rotation as a world-frame axis-angle vector, in rad |

#### 8. Inference latency

| key | shape | meaning |
|---|---|---|
| `call_step` | (N,) | the control step whose action the call produced first |
| `call_latency_ms` | (N,) | wall time of the whole policy call: the vision-language prefix, all denoising steps and the guidance. The GPU is synchronized before and after, so the time is accurate |
| `call_guidance_ms` | (N,) | the part of the call spent computing the guidance gradient (0 when unguided) |
| `call_guided` | (N,) | whether guidance was on: the object was held and the scale was not 0 |

The first call includes the warm-up (about 3 s). On an L40S, an unguided call takes about
290 ms and a guided one about 650 ms.

### Everything else

#### Run information: `meta_json`

A JSON string. `load_trajectory()` parses it into `traj["meta"]`.

| key | meaning |
|---|---|
| `task` | task name from the tasks file, e.g. `plate_microwave_x90` |
| `task_instruction` | the language instruction given to the policy |
| `episode`, `seed` | episode index and its seed |
| `suite`, `tasks_file`, `checkpoint` | where the task and the policy came from |
| `object`, `goal` | the object to place and the place target |
| `guidance_scale` | stability guidance scale (0 means no guidance) |
| `n_action_steps`, `chunk_size`, `num_inference_steps` | policy settings: actions executed per chunk, chunk length, denoising steps |
| `control_freq`, `max_steps`, `settle_steps`, `steps` | 20 Hz, the step limit, the settle time, and the steps actually taken |
| `stable_steps`, `max_face_angle_deg`, `success_window` | the success rule: see [Success](#success) |
| `support_stable_steps`, `surface_margin`, `support_tol`, `success_support_window` | the second success rule (since 2026-12-10): see [Success](#success) |
| `grasp_step`, `release_step`, `success`, `success_support` | key moments of the episode and the verdict; `null` if they did not happen |
| `tilt_change_deg`, `face_angle_at_release_deg`, `stab_score_at_release` | since 2026-12-10: tilt change after the release, angle to the nearest stable face and stability score at the release |
| `tilt_at_release_deg`, `final_tilt_deg`, `end_tilt_deg` | see [6](#6-settling-angle-after-release) |

`task`, `episode`, `suite`, `tasks_file` and `checkpoint` were added on 2026-12-03, and so were
`robot_base_T`, `link_names`, `link_T`, `goal_info.surface_z` and the success rule
(`on_stable_face`, `stable_steps`, `max_face_angle_deg`, `success_window`). Files recorded before
that lack them; there the task name is only in the folder path, and `meta.success` follows the
old rule (placed and upright for 10 steps in a row, at any time).

#### Per state, also

- `time_s` (T+1,): time since the start, in seconds.

#### Per action

- `action` (T, 7): the action sent to the environment, in env units. It is a relative
  end-effector command: `[dx, dy, dz, rx, ry, rz, gripper]`, where `gripper` is −1 for open and
  +1 for closed.
- `grasped` (T,): whether the grasp detector saw the object held when the action was chosen.
  Guidance is on exactly then, if the scale is not 0.

#### Per inference call: what guidance did during denoising

Each call runs `S = num_inference_steps` (10) denoising steps. At each of them the guidance
evaluates the clean-action estimate `a_hat = x_t − t·v_t`. In the shapes below, `H` is
`chunk_size` (50).

| key | shape | meaning |
|---|---|---|
| `call_obj_T` | (N, 4, 4) | the object pose the guidance started from |
| `den_t` | (N, S) | flow time of each denoising step (1 → 0) |
| `den_a_hat` | (N, S, H, 7) | the clean-action estimate, in env units |
| `den_v_norm` | (N, S) | norm of the predicted velocity `v_t` |
| `den_cost` | (N, S) | guidance cost (nan when unguided) |
| `den_grad_norm` | (N, S) | norm of the cost gradient, before clipping |
| `den_clip_factor` | (N, S) | `max(1, ‖grad‖)`, the factor the gradient was divided by |
| `den_guidance_norm` | (N, S) | norm of the term added to the velocity |
| `den_pred_obj_R` | (N, S, n_action_steps, 3, 3) | object rotations that `a_hat` implies over the executed steps, composed as the guidance cost composes them |
| `den_pred_score` | (N, S, n_action_steps) | their stability scores |

`den_pred_score[i, s]` shows how the plan's predicted stability changes from one denoising step
to the next. This is where you can see guidance bending the plan.

#### What is not stored

Anything that follows from the stored arrays is computed by `load_trajectory()` instead:

- the end-effector angles in [7](#7-how-far-the-end-effector-turns-from-vertical)
- `stab_nearest_face` (T+1,): the stable face whose normal is closest to `stab_n`
- `stab_nearest_angle_deg` (T+1,): the angle to that face. It measures how far the object is from
  resting on its nearest stable face, whereas `obj_tilt_deg` measures from upright

## Loading a file in Python

```python
from simulator.load_trajectory import load_trajectory

traj = load_trajectory("outputs/traj/<timestamp>/<task>/ep0.npz")
traj["meta"]["task"], traj["meta"]["final_tilt_deg"]
traj["obj_T"][traj["meta"]["release_step"]]   # object pose at release
traj["goal_info"]["surface_z"]
traj["eef_tilt_deg"]                          # added on load
```

`load_trajectory` needs only numpy and scipy, so it works without the simulator or the policy.

## Viewing one trajectory

```bash
python scripts/trajectory_gui.py outputs/traj/<timestamp>/<task>/ep0.npz --port 8080
```

Then open `http://localhost:8080`. On the cluster, forward the port first, e.g. with
`ssh -L 8080:<node>:8080 ...`, or through VS Code's port forwarding. If you pass a folder instead of a file, the first
`ep*.npz` under it is used.

Options:

| option | meaning |
|---|---|
| `--port` | Viser port (default 8080) |
| `--no-robot` | do not draw the arm. robosuite is not loaded |
| `--resolution` | number of points on the stability sphere (default 2500) |

### The scene

- **Object**: the mesh at its pose, with its up axis (orange arrow) next to world `+z` (grey arrow).
- **Gripper**: the grip-site frame and its approach axis (cyan arrow) next to world `−z` (grey
  arrow).
- **Robot arm**: placed from `link_T`. For older files without it, the arm is posed from the joint
  angles by forward kinematics.
  - *View → robot arm* hides the arm; a simple box hand with fingers is shown instead.
- **Goal**: a green box over `xy_bounds` at `surface_z`.
- **Paths so far**, coloured by phase:

  | colour | phase |
  |---|---|
  | grey | before the grasp. The object is still, so this is the gripper's path |
  | red | held. Guidance is on during this phase |
  | blue | after the release |

  The object's path is the thicker line.
- **Stability sphere**, floating beside the scene:
  - The colour shows the score `S(n)` for every gravity direction. The small arrows show where the
    score increases.
  - The stable-face normals are drawn brighter for the face the object is heading for.
  - The path of `n` so far, the current `n` (dot) and its gradient (red arrow).
  - In the default *world* frame, the sphere turns with the object, so gravity always points down
    and the field turns underneath it. In the *body* frame, the field stays fixed and `n` moves
    across it.
  - For the chunk being executed, the sphere also shows the path of `n` that each denoising step's
    `a_hat` predicts. Early steps are dark and the final step is bright, which shows how guidance
    bends the plan.

### The controls

- **Playback**:
  - **▶ Play / ⏸ Pause** plays at *steps / s*. Pressing it at the end restarts from step 0.
  - The **step** slider moves to any step.
  - **◀ ▶** move one step; **grasp**, **release** and **end** jump to those steps.
- **Denoising**:
  - The *denoising step* slider picks which prediction is drawn thick.
  - *all denoising paths* shows every step at once.
  - The table lists each step's cost, gradient, clipping and predicted score for the current call.
- **State**: the numbers at the current step.
- **Plots**: angles, stability score, latency per call, and the predicted score per denoising step.
  The curves are drawn up to the current step, so the end of each line is where the replay is.
- **View**: sphere frame and position; toggles for the field, the arrows, the paths, the
  predictions and the robot arm; object opacity.

## Overlaying two trajectories

Pass several files. A typical comparison is the same seed with and without guidance:

```bash
python scripts/trajectory_gui.py \
  outputs/traj/cmp_seed1000/g0/20261203-161327/plate_microwave_x90/ep0.npz \
  outputs/traj/cmp_seed1000/g10/20261203-161732/plate_microwave_x90/ep0.npz \
  --labels "g=0" "g=10" --port 8080
```

- **Colours and timing**:
  - Each run gets its own colour, shown in the table at the top of the panel.
  - All runs are drawn at the same control step: object, gripper, arm, paths, and each run's `n`
    path on the stability sphere.
  - Paths are dimmed before the grasp and paler after the release.
  - A run that has ended stays at its last state.
- **Runs → details** picks the one run shown in full detail:
  - the score field and gradient on the sphere, the denoising predictions, and the State and
    Denoising panels
  - its object and arm are opaque; the other runs use *others' opacity*
- **Runs → show …** hides or shows each run.
- **Plots**:
  - The angles plot draws each run's object tilt solid and its end-effector tilt dashed.
  - The score and latency plots have one curve per run.
- **Labels**: without `--labels`, runs are named by guidance scale and seed, e.g. `g=10.0 s=1000`.
  Up to 5 runs can be overlaid.

To produce such a pair, run the same task twice with the same `--seed`, changing only
`--guidance_scale`. Give each run its own `--out` folder so the two are easy to tell apart.
