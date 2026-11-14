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

Scene and object meshes are downloaded from [`lerobot/libero-assets`](https://huggingface.co/datasets/lerobot/libero-assets) to `~/.cache/libero/assets/` the first time they're needed. To fetch them now and check the install:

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

### 4. Sanity-check with the stock evaluator

```bash
MUJOCO_GL=egl uv run lerobot-eval \
  --policy.path=lerobot/pi05_libero_finetuned --policy.n_action_steps=10 \
  --env.type=libero --env.task=libero_spatial --env.task_ids='[0,1]' \
  --eval.batch_size=1 --eval.n_episodes=5 --output_dir=outputs/eval_baseline
```

Expect close to 100% success, with rollout videos in `outputs/eval_baseline/videos`. 

### 5. Rolling out π0.5 with your own instructions, objects and tasks

[`simulator/libero_simulator.py`](simulator/libero_simulator.py) runs π0.5 on one LIBERO task at a time. It uses the same env settings and observation processing as `lerobot-eval` (on `libero_spatial` task 0 it matched `lerobot-eval`'s 100%), but **you choose the instruction the policy gets**, and you can build new tasks. It can run three kinds of task:

| Kind | How to run it | Scene | Success means |
|---|---|---|---|
| Stock LIBERO task | `--suite S --task-id N` | the stock scene, with LIBERO's recorded initial states | the task's original BDDL goal, at the first step it holds |
| Custom object | `--mesh FILE` plus `--scene NAME` (or `--suite/--task-id`) | a stock scene with one object swapped for your mesh | the same BDDL goal, applied to your mesh |
| Place task | `--place-task NAME` | an object on a table next to a flat stove | the object rests on the stove's plate, released and at rest for 0.5 s, and upright if required |

Every run writes to `outputs/custom/<run name>/<timestamp>/`:
- `ep<k>.mp4`: the agent-view video of episode *k*.
- `summary.json`: the instructions, settings, and per episode the success flag, step count and the object's final pose. Place tasks also record each condition at the last step and LIBERO's own goal check (`bddl_success`).
- `task.bddl`: the generated task file, for custom-object and place tasks.

Episode *k* uses seed `--seed + k` (default 1000), so reruns with the same arguments reproduce. Each run loads the ~7 GB model first, which takes about a minute.

#### Custom instructions

```bash
MUJOCO_GL=egl uv run python simulator/libero_simulator.py --suite libero_goal --task-id 8 \
  --instruction "put the bowl on the stove" --n-episodes 3
```

Success is still checked against the **task's original goal** (task 8: bowl on the plate), whatever the instruction says. So the success rate is meaningful for paraphrases of the original instruction.

#### Custom objects

1. **Add the mesh.** Put an `.obj` or `.stl` file in [`simulator/meshes/`](simulator/meshes/).
   - The mesh is used as authored, with **+z up**.
   - Its file name becomes the object's name in the task: `My Mug.obj` → `my_mug`.
   - The name must not clash with a built-in LIBERO object (e.g. `plate.obj` is rejected).
2. **Run it in a scene.** The mesh replaces the scene's manipulated object:

   ```bash
   MUJOCO_GL=egl uv run python simulator/libero_simulator.py --mesh icosahedron.obj --scene plate_table
   MUJOCO_GL=egl uv run python simulator/libero_simulator.py --mesh icosahedron.obj --scene basket_floor \
     --instruction "pick up the blue shape and place it in the basket"
   ```

   | `--scene` | Built from | Default instruction |
   |---|---|---|
   | `plate_table` | `libero_goal` task 8 (kitchen table) | "put the icosahedron on the plate" |
   | `basket_floor` | `libero_object` task 0 (floor with groceries) | "pick up the icosahedron and place it in the basket" |

Options:
- **Any stock task:** use `--suite/--task-id` instead of `--scene`. `--replace <instance>` picks which object to swap, e.g. `--replace cream_cheese_1`; instance names are in the task's BDDL file. Objects that own a goal region (such as `basket_1`) can't be swapped.
- **Size:** by default the mesh is scaled so its largest dimension is 6 cm. Change the target with `--mesh-size 0.08` (metres), or give an exact scale with `--mesh-scale 0.03`. Mass comes from a density of 500 kg/m³.
- **Instruction:** by default it's the original one with the old object's name replaced (e.g. "bowl" → "icosahedron"). If the old name doesn't appear in it, pass `--instruction`.
- **Starting layout:** custom tasks have no recorded initial states, so objects are placed at random inside the scene's regions; `--seed` controls this.

The stock task files in `.venv` are only read. Each run writes its own `task.bddl`.

#### New place tasks

Place tasks are defined in [`simulator/libero_bddl/place_tasks.yaml`](simulator/libero_bddl/place_tasks.yaml). Add an entry there to create one:

```yaml
popcorn_lying:
  category: popcorn              # a LIBERO object category (list them with the command below)
  initial_pose: lying            # upright (as LIBERO places it) | lying (rotated 90° about world x)
  require_upright: true          # must the object end upright on the stove?
  language: put the popcorn on the stove
```

```bash
MUJOCO_GL=egl uv run python simulator/libero_simulator.py --place-task popcorn_lying --n-episodes 5
# list the LIBERO object categories
uv run python -c "from libero.libero.envs.objects import get_object_dict; print(sorted(get_object_dict()))"
```

To use your own mesh, replace `category` with `mesh`, a file in `simulator/meshes/`:

```yaml
icosahedron:
  mesh: icosahedron.obj          # instead of category
  mesh_size: 0.06                # optional: largest dimension in metres (default 0.06)
  initial_pose: upright          # upright = +z up, as the mesh is authored
  require_upright: false
  language: put the icosahedron on the stove
```

```bash
MUJOCO_GL=egl uv run python simulator/libero_simulator.py --place-task icosahedron --n-episodes 5
```

A task needs exactly one of `category` and `mesh`.

- **Scene:** every place task uses one scene, [`simulator/libero_bddl/place_on_stove.bddl`](simulator/libero_bddl/place_on_stove.bddl). That's the `living_room_table` from libero_10 with a `flat_stove`, whose plate is 19 × 19 cm. Edit the regions in that file to move the stove or the object's start area.
- **Upright reference:** "upright" is the pose LIBERO places the object in at reset (for a mesh: as authored, +z up). A lying object starts rotated 90° from it.
- **Success:** all of these must hold for 10 consecutive steps (0.5 s):
  - the object touches the stove's plate (not just its knob), doesn't touch the table, and its centre is over the plate
  - the gripper doesn't touch it
  - it is at rest
  - if `require_upright`, it is tilted less than 15°

  The thresholds are in `PlaceCriteria` in `libero_simulator.py`.
- **Step limit:** episodes run up to 520 steps (libero_10's limit); change it with `--max-steps`.
- **Limits:**
  - Not every LIBERO category works: `cherries`, `corn` and `mayo` have no meshes in the downloaded assets.
  - Round objects (bowls, cans) started `lying` roll; check the first frames of the video.

#### Where things are

| File | Contents |
|---|---|
| [`simulator/libero_simulator.py`](simulator/libero_simulator.py) | CLI, rollout loop, `CustomLiberoEnv` (custom task files, lying starts, place success) |
| [`simulator/libero_tasks.py`](simulator/libero_tasks.py) | stock-task lookup, object swapping, place-task loading |
| [`simulator/libero_objects.py`](simulator/libero_objects.py) | registers meshes from `simulator/meshes/` as LIBERO objects |
| [`simulator/libero_bddl/`](simulator/libero_bddl/) | place-task scene template and task list |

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
