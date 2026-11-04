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
