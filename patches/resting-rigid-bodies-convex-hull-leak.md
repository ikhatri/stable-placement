# Convex hull memory leak fix

`patches/resting-rigid-bodies-convex-hull-leak.patch` is the commit that the
`resting-rigid-bodies` submodule is pinned to (`8059d454`, "fix memory leak in convex
hull"). Nothing needs to be applied by hand in a normal checkout. The patch is kept here so
a pristine upstream clone (before the fork) can be brought up to date:

```bash
git -C resting-rigid-bodies apply ../patches/resting-rigid-bodies-convex-hull-leak.patch
```

`bindings/resting-rigid-bodies-python/CMakeLists.txt` refuses to configure if the leaky
`new coordT[num_points * dim]` is still present in the submodule, so a stale checkout fails
loudly instead of leaking.

## What leaked

`get_convex_hull()` in `resting-rigid-bodies/src/convex_hull.cpp` allocated two objects with
`new` and returned neither to the caller, so no one could delete them:

| Allocation | Bytes per model (`kitten.obj`, 9,447 vertices) | Share |
| --- | --- | --- |
| `coordT* data = new coordT[num_points * dim]`, the point buffer handed to Qhull | 226,728 (24 B per input vertex) | 15% |
| `SurfaceMesh* surf_mesh = new SurfaceMesh(hull_faces)`, built only so `getFaceVertexList()` could be called on it, together with its halfedge and edge storage | 1,317,992 | 85% |
| **Total, LeakSanitizer** | **1,544,720** | |

Both pointers were local to that function and never escaped it, which is why the Python
bindings could not work around the leak from the outside: `Forward3DSolver`'s constructor
calls `get_convex_hull()`, and by the time the constructor returned the pointers were
already unreachable. At roughly 1.5 MB per model on a 9k-vertex mesh, building a model per
candidate object during training exhausted memory after a few thousand shapes.

## What the fix does

Both allocations become RAII owned, which also covers the path where Qhull throws:

* `coordT* data = new coordT[...]` plus the `std::copy` into it becomes a single
  `std::vector<coordT> data`, filled in place and passed as `data.data()`. Qhull is allowed
  to reorder the buffer it is given, which is why it needs a private copy; the non-const
  `Qhull` constructor borrows rather than copies, so the vector is declared before the
  `Qhull` object and therefore outlives it.
* `SurfaceMesh* surf_mesh = new SurfaceMesh(...)` becomes
  `std::unique_ptr<SurfaceMesh>` via `std::make_unique`. The returned face list is a fresh
  `std::vector`, so the mesh is free to go when the function returns.

## Verification

* `drop_probs --probs --mesh kitten.obj` writes a byte-for-byte identical JSON before and
  after the patch, so it changes memory ownership only, not the probabilities.
* LeakSanitizer reports no leaks in the CLI or in the bindings' destructor path, where
  before it reported 1,544,720 bytes in 17 allocations per model.
* `test_repeated_construction_does_not_leak` in
  `bindings/resting-rigid-bodies-python/tests` measures 0.0 KiB of marginal peak RSS per
  model built (15.2 KiB with a pre-fix submodule), and fails if any single `delete` is
  removed from `~StabilityModel()`.
