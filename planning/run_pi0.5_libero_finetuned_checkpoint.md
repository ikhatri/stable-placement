# Plan: Run the π0.5 LIBERO-finetuned checkpoint with custom instructions

## Context
We want a strong pretrained VLA (π0.5) running in this repo. It should act in LIBERO scenes and follow language instructions we write ourselves. Later we will drop our own `.obj` meshes into those scenes, and eventually add stability guidance (resting-rigid-bodies) to π0.5's flow-matching denoising loop.

Decisions made:
- **Implementation: LeRobot's PyTorch port.** Checkpoint `lerobot/pi05_libero_finetuned`, which scores 97.5% average on LIBERO against OpenPI's 96.85%. It runs in-process as plain torch, and `PI05Pytorch.sample_actions` / `denoise_step` in `lerobot/policies/pi05/modeling_pi05.py` are where guidance would hook in later.
- **Single env:** everything goes into the existing root `.venv` / `pyproject.toml` / `uv.lock`. No separate project.
- **robosuite is downgraded to 1.4.0** so we can use upstream `hf-libero`, the same stack π0.5 was trained and evaluated on.
- **Scope:** stock LIBERO scenes with custom instructions (Steps 1–5), **and** custom `.obj`/`.stl` meshes from `simulator/meshes/` placed into LIBERO scenes (Step 7).

Dependency changes this requires (checked against package metadata):
| | now | after | why |
|---|---|---|---|
| Python | 3.11 | **3.12** | lerobot `main` needs `>=3.12`. Nothing else pins 3.11; the bindings say `>=3.11`. |
| robosuite | `>=1.5.2` | **`==1.4.0`** | `hf-libero 0.1.4` pins it |
| robomimic | `>=0.3.0` | **remove** (comes in as `==0.2.0` via hf-libero) | not imported anywhere in the repo |
| mujoco | `==3.3.0` | keep | hf-libero allows `>=3.0,<3.9` |
| torch | `>=2.11` cu130 | keep | lerobot allows `<2.16`. The cu130 build is needed for the RTX 5090 (sm_120). |
| new | | `lerobot[pi,libero] @ git+…@<pinned SHA>`, `imageio[ffmpeg]` | Pin the SHA: the pi05/LIBERO code moves fast. lerobot pins `transformers==5.22.*`. |

## Step 1: Update dependencies in the root project
Edit `pyproject.toml`:
- `requires-python = ">=3.12"`, and `.python-version` → `3.12`
- `robosuite==1.4.0`; drop the `robomimic` line
- add `lerobot[pi,libero] @ git+https://github.com/huggingface/lerobot.git@<SHA>` and `imageio[ffmpeg]`
- keep the `[tool.uv.sources]` torch/torchvision → `pytorch-cu130` mapping, so lerobot's torch requirement is met by the cu130 wheels

Then run `uv sync`. The C++ binding is rebuilt for 3.12 automatically, since the interpreter changes.

Contingency: `robomimic==0.2.0` (sdist only) requires `egl_probe>=1.0.1`, whose CMakeLists is rejected by CMake ≥ 4. If the build fails, add `egl_probe = { git = "https://github.com/shuheng-liu/egl_probe", tag = "v1.0.1-cmake4" }` to `[tool.uv.sources]`. If uv picks the wrong one, use `override-dependencies` to point it at `hf-egl-probe`.

Add `outputs/` to `.gitignore`. hf-libero downloads its assets to `~/.cache/libero/assets/` on first run.

## Step 2: Leave the existing simulator alone
`simulator/simulator.py` no longer has to work: the user's call. It stays in the repo unchanged, but we don't port it or test it against robosuite 1.4.0. All new simulation work goes in a new `simulator/libero_simulator.py` (Step 5). `uv run pytest` (the binding tests) must still pass.

## Step 3: Access and checkpoint
1. The π0.5 tokenizer comes from the gated `google/paligemma-3b-pt-224` repo. **You** need to accept its license on the HF Hub, then run `uv run hf auth login`.
2. Run `uv run hf download lerobot/pi05_libero_finetuned`; it goes to the HF cache. Load it with `--policy.path`, which keeps its `config.json`: camera keys `observation.images.image` / `image2`, the 8-D state, and the normalization stats. Pass `n_action_steps=10` to match OpenPI.

## Step 4: Check the baseline with stock `lerobot-eval`
```bash
MUJOCO_GL=egl uv run lerobot-eval \
  --policy.path=lerobot/pi05_libero_finetuned --policy.n_action_steps=10 \
  --env.type=libero --env.task=libero_spatial --env.task_ids='[0,1]' \
  --eval.batch_size=1 --eval.n_episodes=5 --output_dir=outputs/eval_baseline
```
Expect close to 100% success, with MP4s in `outputs/eval_baseline/videos`. This is the gate before writing any code. If EGL errors appear, use `MUJOCO_GL=glx`.

## Step 5: LIBERO simulator with custom instructions: `simulator/libero_simulator.py`
A thin script that reuses LeRobot's own pieces, so preprocessing matches what the policy was trained on:
- `lerobot.envs.factory.make_env` with the LIBERO env config (suite, `task_ids=[id]`, `n_envs=1`, sync vector env)
- `make_env_pre_post_processors(env_cfg, policy_cfg)`, which includes `LiberoProcessorStep`. It rotates images 180° and builds the 8-D state (eef pos + axis-angle + gripper). **Don't reimplement it.**
- `make_policy` and `make_pre_post_processors` (normalization and the PaliGemma tokenizer)
- `preprocess_observation` from `lerobot.envs.utils`

Its loop mirrors `rollout()` in `lerobot/scripts/lerobot_eval.py` (about lines 290–335): obs → env_preprocessor → preprocessor → `policy.select_action` → postprocessor → env_postprocessor → `env.step`. The one change is that it sets `observation["task"] = [instruction]`, where the stock loop uses `env.call("task_description")`. Owning the loop gives us the place where guidance plugs in later.

CLI (argparse):
- `--suite`, `--task-id`
- `--instruction` (default: the task's original `task_description`)
- `--list-tasks`: prints every task_id and instruction in the suite
- `--n-episodes`, `--seed`, `--max-steps` (default: the suite value from `TASK_SUITE_MAX_STEPS`)
- `--checkpoint` (default `lerobot/pi05_libero_finetuned`), `--n-action-steps 10`
- `--out outputs/custom`

Outputs:
- one MP4 per episode from `env.render()`, named `<suite>_<task>_<slug>_ep<k>.mp4`
- `summary.json` with the original and custom instructions, the BDDL `is_success` flag, and step count

Follow AGENTS.md: docstrings, type hints, and `dltype` annotations on tensor helpers.

Note for interpreting results: `check_success()` always tests the **original** task's BDDL goal. So:
- **Paraphrases** of the original instruction get a valid automatic success rate.
- **Novel instructions** (another object or target in the same scene) get judged from the video. `libero_goal` suits this best, since its 10 tasks share one multi-object scene. A useful test: task *i*'s scene with task *j*'s instruction.

## Step 6: Docs
Add a short "π0.5 on LIBERO" section to `README.md` covering the HF license and login, the baseline command, `libero_simulator.py` usage, and how to add a mesh (drop it into `simulator/meshes/`, pick `--mesh-scale`, choose `--scene`). Do this after Step 7. Note that `simulator/simulator.py` targeted robosuite 1.5 and may not run under 1.4.0.

## Verification
1. `uv sync` succeeds, and `uv run python -c "import torch, lerobot, libero, robosuite; print(robosuite.__version__, torch.cuda.get_device_name(0))"` prints `1.4.0` and the RTX 5090.
2. `uv run pytest` passes.
3. The Step 4 baseline gives about 90–100% success on `libero_spatial` tasks 0–1.
4. `MUJOCO_GL=egl uv run python simulator/libero_simulator.py --suite libero_spatial --task-id 0 --n-episodes 3`, using the default instruction, matches the Step 4 success rate. This checks our loop against lerobot's.
5. A paraphrase via `--instruction` on the same task: report the success rate.
6. `--suite libero_goal` with several novel instructions: review the MP4s.
7. Custom mesh: `MUJOCO_GL=egl uv run python simulator/libero_simulator.py --mesh icosahedron.obj --mesh-scale 0.03 --scene basket_floor --n-episodes 5`. Check that the env builds, the icosahedron rests on the floor in the agentview frame (no interpenetration or falling through), and `summary.json` has a success flag and final pose. Repeat with `--scene plate_table` and a custom `--instruction`.
8. Unit check: register two meshes (`icosahedron.obj` plus a second test mesh) and assert both keys are in LIBERO's `get_object_dict()`, with the right `category_name`. Put this under a new `tests/` dir and add it to `testpaths`.

## Step 7: Custom `.obj` meshes from `simulator/meshes/` in LIBERO scenes
Any `.obj`/`.stl` in `simulator/meshes/` can be dropped into a LIBERO scene and given to π0.5 with an instruction, and LIBERO's BDDL predicates still score success.

How LIBERO loads objects (checked in upstream source):
- A BDDL line `my_obj_1 - icosahedron` resolves through `get_object_fn("icosahedron")`, which looks up `OBJECTS_DICT`. That dict is filled by the `@register_object` decorator in `libero/libero/envs/base_object.py`; the key is the class name in snake_case.
- The env instantiates the class with `name=` and `joints=` kwargs, then reads `.category_name`, `.rotation`, `.rotation_axis` and `.object_properties["vis_site_names"]` (`bddl_base_domain.py`, `libero_floor_manipulation.py`). Placement uses robosuite's bottom/top/horizontal_radius sites.

New `simulator/libero_objects.py`:
- `register_mesh_object(mesh_file: str, scale: float) -> str` builds a `MeshObject` subclass on the fly, via `type()`, for one mesh. It **reuses `simulator/custom_objects.py:MeshObject`**, which already generates mesh XML with the three sites, density and friction. The subclass:
  - accepts `name`/`joints` kwargs
  - sets `category_name`, `rotation=(0, 0)`, `rotation_axis="z"` and `object_properties={"vis_site_names": {}}`
  - is registered with `register_object`

  It returns the BDDL category key (e.g. `icosahedron.obj` → `icosahedron`). Registration must happen before the env is built, so `libero_simulator.py` calls it at startup and uses a sync vector env, so no subprocess needs re-registration.
- `MeshObject` passes `joints` explicitly today; add a `joints` parameter with the current value as its default. That's a small, backward-compatible change to `custom_objects.py`.

New `simulator/libero_bddl/` with two templates (`string.Template`), copied from upstream tasks so π0.5 sees a familiar scene:
- `basket_floor.bddl`: the libero_object floor scene (basket plus grocery distractors). Goal `(In $obj_1 basket_1_contain_region)`; default instruction "pick up the $name and place it in the basket". This matches the training task family exactly; only the object is new.
- `plate_table.bddl`: the libero_spatial/goal kitchen table with a plate. Goal `(On $obj_1 plate_1)`; this is the case that matters most for stable placement later.

Each template substitutes the object category, the instruction (`:language`) and the init region. The filled file is written to `outputs/<run>/task.bddl`.

`libero_simulator.py` gets `--mesh <file in simulator/meshes> --mesh-scale <float> --scene {basket_floor,plate_table}`. When set:
1. Register the mesh, then fill and write the BDDL.
2. Build the env by constructing lerobot's `LiberoEnv` for a stock task in the matching suite (`libero_object` / `libero_spatial`). This gives max-steps and processor parity. Construct it with `init_states=False`, since custom tasks have no recorded init states, so objects are placed by sampling from the BDDL regions with `--seed`. Then, before the first `reset()`, override `env._task_bddl_file` and `env.task_description`. The env is built lazily in `_ensure_env`, so the override takes effect; we rely on a private attribute, which is acceptable because the lerobot SHA is pinned. Wrap it in `gym.vector.SyncVectorEnv`.
3. Run the same rollout loop; `is_success` now comes from **our** BDDL goal.

`summary.json` also records the mesh, scale, scene and final object pose (position + quaternion), as a hook for scoring placement stability with resting-rigid-bodies later.

## Implementation notes (what changed from this plan)

Status (2026-11-13): Steps 1–7 are done. `lerobot-eval` on all four suites gave 98.0% (392/400: spatial 100, object 100, goal 95, libero_10 97). README section "π0.5 on LIBERO" documents usage.

Corrections to the plan, found against the installed code:
- **Step 5, preprocessing.** At the pinned lerobot commit, `LiberoProcessorStep` no longer exists. The 180° image flip and the 8-D state are built by `canonical_observation()` in `lerobot/sim/integrations/libero.py`, and `make_env_pre_post_processors` returns no-op pipelines for LIBERO. `libero_simulator.py` calls `canonical_observation` + `prepare_canonical_observation`, as `LocalVectorEnv` does. It builds `LiberoEnv` directly (subclass `CustomLiberoEnv`) instead of going through `make_env`.
- **Step 7, `joints`.** LIBERO builds objects with `name=` only, so `custom_objects.MeshObject` was left unchanged.
- **Step 7, scenes.** There are no hand-copied templates. `--scene basket_floor|plate_table` (and any `--suite/--task-id`, with `--replace`) swaps the mesh into a copy of the stock task's BDDL (`libero_tasks.swap_object_in_bddl`). The stock files are only read.
- **Output layout.** It's `outputs/custom/<run>/<timestamp>/ep<k>.mp4`, not instruction-named files.

Added beyond the plan:
- **Place tasks** (`--place-task`), defined in `simulator/libero_bddl/place_tasks.yaml`, scene `simulator/libero_bddl/place_on_stove.bddl`. One object on the libero_10 living-room table next to a `flat_stove` fixture. The object starts `upright` or `lying` (rotated 90° about world x after LIBERO's placement).
  - Success replaces LIBERO's "goal geometry holds" with a place check held for 10 steps:
    - the object touches the stove's burner plate, not the table, with its centre over the plate
    - the gripper doesn't touch it
    - it is at rest
    - optionally, it is upright (≤ 15°)
  - LIBERO's own `done` is its BDDL check (`bddl_base_domain.step`), so it is ignored for place tasks.
  - Contacts are computed per body, because the arena table's geoms are unnamed.
  - The receptacle went from `wooden_tray` (29.7 × 16.6 cm, walls) to `flat_stove` (19 × 19 cm plate, no walls, a phrase π0.5 knows).
- **First π0.5 results** on the stove, 2 episodes each:

  | task | success |
  |---|---|
  | mug_upright | 2/2 |
  | salad_dressing_upright | 1/2 |
  | mug_lying | 0/2 |
  | salad_dressing_lying | 0/2 |
  | faucet_lying | 0/2 |

  π0.5 does not reorient lying objects, and on the faucet task it goes to the stove knob instead of the faucet.
- **Dependencies.** `pyyaml` is a direct dependency.
- **Tests.** The unit tests from Verification 8 were written and passed (51 total), then removed at the user's request. `uv run pytest` runs only the binding tests again.
- **YAML-only workflow (replaces the CLI options above).** All experiments are defined in `simulator/libero_bddl/tasks.yaml`, and `libero_simulator.py [TASK ...]` runs the named tasks, or all of them. The policy is loaded once, and results go to `outputs/libero/<timestamp>/`.
  - A task uses a stock scene (`suite` + `task_id`), optionally swapping the manipulated object for a LIBERO object or a mesh. The stove tasks use libero_goal task 1 (bowl swapped) and, for the faucet, libero_10 task 2 (moka pot swapped), since π0.5 has seen those scenes. For runs without distractors, `scene: stove_table` loads the template `libero_bddl/scenes/stove_table.bddl` (living-room table, flat stove, the object only); its tasks are prefixed `table_`.
  - Every task is judged by the place check. Its `surface` defaults to the stock goal's target.
  - Stock tasks run unchanged with LIBERO's own success check through `lerobot-eval`.
  - The place check lives in `simulator/libero_place_criteria.py`. `--mesh`/`--scene`/`--instruction`/`--place-task` and instruction auto-generation were removed.
