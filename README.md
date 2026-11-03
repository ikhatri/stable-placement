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

### Stable placement probabilities

```python
from resting_rigid_bodies import StabilityModel

model = StabilityModel("path/to/object.obj", down=(0.0, 0.0, -1.0))  # mujoco worlds put up on +Z
placements = model.stable_placements()

placements.probability            # (K,) resting probability per stable hull face
placements.face_normal            # (K, 3) outward hull-face normals
placements.hull_face_index        # (K,) index of each face in the convex hull
placements.transformation_matrix  # (K, 4, 4) seats that face on the ground plane at height 0
placements.best()                 # row of the most probable stable face
```

Build one `StabilityModel` per object and reuse it: construction runs the convex hull, the solver precomputes and the Gauss-map boundary walk, which is the expensive part. Shapes can also be built straight from arrays with `StabilityModel(vertices=V, faces=F)`, avoiding temporary files inside a training loop.

Note that by default the mesh is centred and rescaled before the solver runs, so `transformation_matrix` seats the *normalised* mesh. Pass `preprocess=False` together with an explicit `com` to work in the original frame.

Run the tests with `uv run pytest`.

