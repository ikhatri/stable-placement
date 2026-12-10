# Stable Placement using Inference Time Diffusion Guidance

## Setup

### Cloning the repo

This project uses git [submodules](https://git-scm.com/book/en/v2/Git-Tools-Submodules) to include the resting-rigid-bodies source code. You must either:
* Clone using `git clone --recurse-submodules`
* OR run `git submodule update --init --recursive` after cloning the repo

### `uv` environment

Make sure you have [`uv`](https://docs.astral.sh/uv/getting-started/installation/) installed on the system, then simply run `uv sync && uv run pre-commit install`.

`uv sync` also compiles the C++ bindings in `bindings/resting-rigid-bodies-python`, which wrap the `resting-rigid-bodies` submodule so stable-face probabilities can be computed in-process instead of by shelling out to `drop_probs`. The first sync is slower than later ones because it fetches and builds geometry-central and Qhull from source.

Requirements beyond `uv`:

* A C++20 compiler (GCC 10+ / Clang 12+). CMake and Ninja are installed for you into the isolated build environment.
* Network access on the first build. Vendored dependencies are fetched by [CPM](https://github.com/cpm-cmake/CPM.cmake) at configure time.

Set `CPM_SOURCE_CACHE` (e.g. `export CPM_SOURCE_CACHE=~/.cache/CPM`) to keep those checkouts between rebuilds; a default location is used if you leave it unset.

## π0.5 on LIBERO

We run Physical Intelligence's π0.5, finetuned on LIBERO, through [LeRobot](https://github.com/huggingface/lerobot)'s PyTorch port. The checkpoint is [`lerobot/pi05_libero_finetuned`](https://huggingface.co/lerobot/pi05_libero_finetuned). `uv sync` already installs the policy and the LIBERO simulator ([`hf-libero`](https://pypi.org/project/hf-libero/), which runs on robosuite 1.4.0).

### 1. Configure LIBERO

On its first import, LIBERO asks where to store datasets and writes the answer to `~/.libero/config.yaml`. Answering `N` keeps the defaults, which point inside the installed package:

```bash
echo N | uv run python -c "import libero.libero"
cat ~/.libero/config.yaml
```

Set `LIBERO_CONFIG_PATH=/some/dir` if you want the config somewhere other than `~/.libero`.

### 2. Download the LIBERO assets

Scene and object meshes are downloaded from [`lerobot/libero-assets`](https://huggingface.co/datasets/lerobot/libero-assets) to `~/.cache/libero/assets/`:

```bash
MUJOCO_GL=egl uv run python -c "
from libero.libero import benchmark, get_assets_path
print(get_assets_path())
s = benchmark.get_benchmark_dict()['libero_spatial']()
print(s.n_tasks, '|', s.get_task(0).language)
"
```

### 3. Download the π0.5 checkpoint

π0.5 uses the PaliGemma tokenizer, which is gated. Before downloading:

1. Accept the license at [google/paligemma-3b-pt-224](https://huggingface.co/google/paligemma-3b-pt-224).
2. Log in so the tokenizer and checkpoint can be fetched:

```bash
uv run hf auth login
uv run hf download lerobot/pi05_libero_finetuned
```

### 4. Sanity-check with the original LIBERO evaluator

```bash
MUJOCO_GL=egl uv run lerobot-eval \
  --policy.path=lerobot/pi05_libero_finetuned --policy.n_action_steps=10 \
  --env.type=libero --env.task=libero_spatial --env.task_ids='[0,1]' \
  --eval.batch_size=1 --eval.n_episodes=5 --output_dir=outputs/eval_baseline
```

Expect close to 100% success, with rollout videos in `outputs/eval_baseline/videos`. 

### 5. Rolling out π0.5 on your own tasks

[`simulator/libero_simulator.py`](simulator/libero_simulator.py) runs π0.5 on tasks you define in [`simulator/libero_bddl/tasks.yaml`](simulator/libero_bddl/tasks.yaml). It uses the same env settings and observation processing as `lerobot-eval`, but each task sets its own instruction, object and success check.

```bash
MUJOCO_GL=egl uv run python simulator/libero_simulator.py                          # every task in tasks.yaml
MUJOCO_GL=egl uv run python simulator/libero_simulator.py mug_lying icosahedron    # only these tasks
```

Options: `--checkpoint` (an HF repo id or a local `pretrained_model` dir, default `lerobot/pi05_libero_finetuned`), `--n-episodes` (default 5), `--seed` (episode *k* uses seed + *k*, default 1000), `--max-steps`, `--tasks-file`, `--out` (default `outputs/libero`), `--no-video`, `--save-traj` (also save every step of each episode to an `.npz`, needed to compute success rates afterwards; see [Success rates from saved rollouts](#success-rates-from-saved-rollouts)).

**Success.** An episode runs until 2 s (`--settle-seconds`) after the robot releases the object, with the policy acting as usual. The release is the first of 3 steps in a row, after the grasp, in which the gripper does not touch the object; it may extend the episode past `--max-steps`. Without a release the episode fails at `--max-steps`.

The episode succeeds if the object is *placed* at every step of a window at the end of those 2 s; the time before it is left for the object to land. A step counts as placed when all of these hold:
- the gripper doesn't touch the object
- the object rests on the `surface` (touches it, not the table or floor) and is over it (see the two rules below)
- it is at rest (speed below 2 cm/s and 0.3 rad/s)
- it rests on one of its stable faces: the gravity direction in its body frame is within 15° of a stable face's normal, as the stability model predicts them. Any stable face counts, not only the upright one.

Every episode is judged by two rules, which differ only in what "over the surface" means and how long the window is:

| | `success` (old rule) | `success_support` (new rule, the one we report) |
|---|---|---|
| over the surface | the object's centre is inside the surface, at least 1 cm from its edge (`--surface-margin`) | at least one point the object rests on is over the surface, so it may hang over the edge |
| window | the last 1 s of the 2 s (`--stable-seconds`) | the last 0.5 s of the 2 s (`--support-stable-seconds`) |

The thresholds are in `PlaceCriteria` in [`simulator/libero_place_criteria.py`](simulator/libero_place_criteria.py). To evaluate stock LIBERO tasks unchanged with LIBERO's own success check, use `lerobot-eval` (step 4).

**Outputs.** Each run writes `outputs/libero/<timestamp>/`:
- `results.json`: per task, the success rate under the old rule (`success_rate`) and the new rule (`success_rate_support`).
- `<task>/ep<k>.mp4`: the agent-view video of episode *k*.
- `<task>/ep<k>.npz`: with `--save-traj`, every step of episode *k*; the contents are described in [`docs/trajectory_logging.md`](docs/trajectory_logging.md).
- `<task>/summary.json`: the task definition and settings, and per episode:
  - `success`, `success_support` and the step count
  - the object's final pose
  - each place condition at the last step
  - LIBERO's own goal check (`bddl_success`)
- `<task>/task.bddl`: the generated task file, when the task swaps an object or uses a scene of our own.

#### Success rates from saved rollouts

Compute the success rates we report from the `.npz` files with [`simulator/eval_metrics.py`](simulator/eval_metrics.py). It needs no simulator or GPU, and it judges files recorded before and after the new rule with the same code, so old and new rollouts are comparable.

```bash
# The new rule: the object may hang over the edge, judged over the last 0.5 s
uv run python simulator/eval_metrics.py outputs/libero/<timestamp>/<task>/ --xy-check support --stable-seconds 0.5

# The old rule, from the flags saved during the rollout
uv run python simulator/eval_metrics.py outputs/libero/<timestamp>/<task>/
```

Give it one task's folder or a list of `ep*.npz` files; it does not search subfolders. Add `--per-episode` for a table of every rollout and `--json metrics.json` to save the results. Besides the success rate it prints the final stability score, the object's orientation change, the policy's latency and the tilt change after the release.

With `--xy-check support`, a step counts as placed when, at that step:
- the gripper doesn't touch the object, it is at rest and it is on a stable face (the flags saved during the rollout)
- at least one point the object rests on (a point of its mesh within 3 mm of its lowest point) lies over the goal's xy footprint
- its lowest point is within 1 cm of the goal's surface height (`--surface-z-tol`). Contacts are not saved, so this stands in for "touches the goal, not the table".

The episode succeeds if every step from 1.5 s to 2 s after the release is placed.

> **Report the number from `eval_metrics.py`, not `success_rate_support` from `results.json`.** The rollout computes `success_support` with contacts and collision shapes instead of the mesh and the surface height, so the two can differ in edge cases.

`--xy-check support` needs `goal_info` and `mesh_vertices` in the `.npz`; a few very early recordings lack them and can only be judged with the old rule.

#### Defining a task

A task uses a stock LIBERO task's scene and gives the policy your own instruction. Optionally, it swaps the manipulated object for another LIBERO object or for one of your meshes:

```yaml
tasks:
  goal_bowl_on_stove:                # same scene and objects, new instruction and goal
    suite: libero_goal
    task_id: 8
    surface: flat_stove_1_burner     # the stove's plate, not its knob
    language: put the bowl on the stove

  goal_white_bowl_on_plate:          # swap in another LIBERO object
    suite: libero_goal
    task_id: 8
    object: white_bowl
    language: put the white bowl on the plate

  goal_icosahedron_on_plate:         # swap in a mesh from simulator/meshes/
    suite: libero_goal
    task_id: 8
    object: icosahedron.obj
    language: put the icosahedron on the plate

  mug_lying:                         # start lying, place it on the stove's plate
    suite: libero_goal
    task_id: 1
    object: white_yellow_mug
    surface: flat_stove_1_burner
    initial_pose: lying              # upright (as LIBERO places it) | lying (rotated 90° about world y) | tilted (see below)
    language: put the yellow and white mug on the stove
```

- **Find a task:** `libero_simulator.py --list-suite libero_goal` prints a suite's task ids and original instructions.
- **Which object is swapped:** the task's manipulated object (the first `:obj_of_interest` in its BDDL file). Pick another with `replace: cream_cheese_1`. Objects that own a goal region (such as `basket_1`) can't be swapped.
- **`surface`:** defaults to what the original goal places the object on or in (`plate_1`, `basket_1`, …). Set it when your instruction asks for something else, as in `goal_bowl_on_stove`. It takes an object or fixture instance from the task's BDDL file, or a body name.
- **Starting layout:** without `object`, the scene starts from LIBERO's recorded initial states. With `object`, objects are placed at random inside the scene's regions, controlled by `--seed`.
- **Stock files:** the stock task files in `.venv` are only read. Each run writes its own `task.bddl`.

#### Scenes without distractors

A task can also use a scene of our own instead of `suite`/`task_id`: `scene: <name>` loads the BDDL template `simulator/libero_bddl/scenes/<name>.bddl`. [`stove_table`](simulator/libero_bddl/scenes/stove_table.bddl) is a living-room table with a flat stove and the target object only, nothing else:

```yaml
  table_mug_lying:
    scene: stove_table
    object: white_yellow_mug           # required
    surface: flat_stove_1_burner       # required
    initial_pose: lying
    language: put the yellow and white mug on the stove
```

- **Starting layout:** the object starts at a random spot in a 5 × 5 cm region in front of the robot, controlled by `--seed`.
- **New scene:** copy a stock BDDL file (in `.venv/lib/python3.12/site-packages/libero/libero/bddl_files/`) or `stove_table.bddl` into `scenes/`. Write the target object as `$instance - $category` (and `$instance` wherever else it appears), and the instruction as `(:language $language)`. The `(define (problem ...))` line must name a LIBERO problem class, e.g. `LIBERO_Living_Room_Tabletop_Manipulation`, `LIBERO_Tabletop_Manipulation` or `LIBERO_Floor_Manipulation`.
- **Env settings:** the env is built from libero_10 task 4 before the scene's file replaces it, so scene tasks get its 520-step limit.
- **Not seen in training:** π0.5 was trained on the stock scenes, and a living-room table with a stove is not one of them.

#### Tilted starts and the mold (optional)

By default an object starts as LIBERO places it (`initial_pose: upright`). To start it at an angle, set `initial_pose: tilted` and give the angles in `tilt_euler`. Add `mold: true` to hold it there:

```yaml
  table_mug_tilted:
    scene: target_table
    object: white_yellow_mug
    surface: living_room_table_target_region
    initial_pose: tilted
    tilt_euler: [300, 0, 0]          # degrees about world x, then y, then z
    mold: true                       # optional: hold it in a mold; omit to let it fall
    language: take the yellow and white mug from its mold and put it on the green target
```

- **`tilt_euler`:** three angles in degrees, each about a fixed world axis: first x, then y, then z. They are applied to the object's upright pose and turn it about its own origin (not its centre). The object is then moved straight up or down to sit just above the table. Required with `tilted` and not allowed otherwise.
- **`mold` (default `false`):** only for `tilted`.
  - Without it, the object is set down tilted and let go. It falls or settles during LIBERO's settling steps, so the episode starts from wherever it lands, not at the angle you asked for.
  - With it, a fixed height-field cradle is built under the object at each reset, shaped to the underside of the object's tilted convex hull. The cradle only covers the bottom third of the tilted object's height (`MOLD_HEIGHT_FRACTION`), so the gripper can still reach its sides.

#### Objects

`object` is either a LIBERO object category or a mesh file:
- **LIBERO objects:** list the categories with `uv run python -c "from libero.libero.envs.objects import get_object_dict; print(sorted(get_object_dict()))"`. `cherries`, `corn` and `mayo` have no meshes in the downloaded assets.
- **Your meshes:** put an `.obj` or `.stl` file in [`simulator/meshes/`](simulator/meshes/).
  - The mesh is used as authored, with **+z up**; that is its upright pose.
  - `mesh_size` sets its largest dimension (default 0.06 m), and mass comes from a density of 500 kg/m³.
- **Rolling:** round objects (bowls, cans) started `lying` roll; check the first frames of the video.

#### Where things are

| File | Contents |
|---|---|
| [`simulator/libero_bddl/tasks.yaml`](simulator/libero_bddl/tasks.yaml) | the tasks |
| [`simulator/libero_bddl/scenes/`](simulator/libero_bddl/scenes/) | scene templates (`scene:`) |
| [`simulator/libero_simulator.py`](simulator/libero_simulator.py) | CLI, rollout loop, `CustomLiberoEnv` (task files, start poses, multiccd) |
| [`simulator/libero_place_criteria.py`](simulator/libero_place_criteria.py) | the place success check during a rollout, and its thresholds |
| [`simulator/eval_metrics.py`](simulator/eval_metrics.py) | success rates and other metrics from saved `.npz` files |
| [`simulator/load_trajectory.py`](simulator/load_trajectory.py) | loads an `.npz` and judges its success offline |
| [`docs/trajectory_logging.md`](docs/trajectory_logging.md) | what an `.npz` contains, and the trajectory viewer |
| [`simulator/libero_tasks.py`](simulator/libero_tasks.py) | loading `tasks.yaml`, building task files, object swapping |
| [`simulator/libero_objects.py`](simulator/libero_objects.py) | registers meshes from `simulator/meshes/` as LIBERO objects |
| [`simulator/tilt_mold.py`](simulator/tilt_mold.py) | the mold for tilted starts (`mold: true`) |

> **Note:** the project is pinned to robosuite 1.4.0 to match LIBERO. `simulator/simulator.py` was written against robosuite 1.5 and may not run unchanged.

## Exploring the stability score

`scripts/stability_gui.py` opens an interactive [viser](https://viser.studio) session (default `http://localhost:8080`) that drops a mesh into the middle of the scene and shows the differentiable score `S(R) = log sum_k p_k exp(beta * n . n_k)` live, along with the analytical gradient the diffusion policy would be guided by:

```bash
uv run scripts/stability_gui.py                       # the kitten example mesh
uv run scripts/stability_gui.py --beta 25 --lr 0.05   # sharper mixture, bigger steps
uv run scripts/stability_gui.py --mesh path/to.obj --up z --seed 7
```

The score landscape is painted on a sphere rigidly attached to the object, so world gravity always pierces it at the same point: the marker sitting there is the current pose, and the red arrow is the ascent direction `dS/dn` (recovered from the pose gradient, which is a `4x4` with only the rotation block non-zero). Drag the gizmo to feel the landscape, slide `beta` to watch the basins sharpen or wash out, and hit *auto-ascent* to watch the object rotate into the stable face its responsibilities favour.

## Running the simulator

`simulator/simulator.py` opens a robosuite scene with a Panda arm and a custom mesh object on a table; drop a `.obj`/`.stl` into `simulator/meshes/` and set `MESH_FILE` and `MESH_SCALE` at the top of the file to swap in your own object. Run it with `uv run mjpython simulator/simulator.py` (`mjpython` is required for the MuJoCo viewer on macOS; use `uv run python` on Linux).
