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
