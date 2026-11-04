# Execution Plan: PyTorch Stability Guidance Plugin (`resting-rigid-bodies-torch`) - Authored by Gemini 4 Argon (high)

## 1. Objective & Architectural Overview

This plan specifies how to build a PyTorch plugin package (`resting-rigid-bodies-torch`) under `bindings/resting-rigid-bodies-torch/` for classifier-based guidance of a diffusion policy toward stable object placements.

Given a 3D triangle mesh (representing an object) and a batch of $4\times 4$ homogeneous pose matrices $\mathbf{T} \in \mathbb{R}^{\dots \times 4 \times 4}$ (representing the current object pose in the world frame), the plugin computes:
1. **Forward pass (`score`)**: A differentiable stability score $S(\mathbf{T}) \in \mathbb{R}^{\dots}$ evaluating how close the current orientation is to a high-probability stable resting pose.
2. **Backward pass (`grad_pose`)**: The exact analytical gradient $\frac{\partial S}{\partial \mathbf{T}} \in \mathbb{R}^{\dots \times 4 \times 4}$ that pushes the object's orientation toward stable resting orientations, weighted by their physical resting probabilities.

### Key Architectural Decisions

- **Preserve existing binding**: `bindings/resting-rigid-bodies-python/` remains completely untouched.
- **No submodule edits required**: In `./resting-rigid-bodies`, both `Forward3DSolver` (`resting-rigid-bodies/include/forward3D.h`) and `BoundaryBuilder` (`resting-rigid-bodies/include/boundary_tools.h`) expose all required fields and methods (`face_region_area`, `hullMesh`, `hullGeometry`, `height_function`, `find_contact`, `initial_roll_dir`, `final_touching_face`) as `public`. Per `AGENTS.md`, we consume `./resting-rigid-bodies` read-only via `add_subdirectory()` and implement the C++ forward/backward pass in `bindings/resting-rigid-bodies-torch/cxx/`.
- **Build system (`uv` + `scikit-build-core` + `pybind11`)**: Mirrors `bindings/resting-rigid-bodies-python/` so `uv sync` compiles the C++ extension cleanly in an isolated build environment without downloading a multi-gigabyte CUDA `torch` wheel into the PEP 517 build sandbox or hitting `_GLIBCXX_USE_CXX11_ABI` mismatches with `geometry-central`.
- **Custom `torch.autograd.Function` + `torch.nn.Module`**:
  - The C++ extension (`resting_rigid_bodies_torch._core`) precomputes the convex hull, Morse-Smale Gauss-map basins, and stable face probabilities/normals once per mesh, and exposes batched C++ `forward` and `backward` kernels over `(N, 4, 4)` pose tensors.
  - A custom `torch.autograd.Function` (`_StabilityScoreFunction`) bridges PyTorch's autograd engine (supporting arbitrary batch dimensions `*batch 4 4`, `float32`/`float64`, and CPU/CUDA tensors) to the C++ forward and backward pass.
  - A high-level `torch.nn.Module` (`StabilityGuidance`, plus functional helper `stability_guidance_score`) validates tensor shapes at runtime with `@dltyped()` and `FloatTensor["*batch 4 4"]`.

---

## 2. Mathematical Formulation

### 2.1 Relating $4\times 4$ World Pose $\mathbf{T}$ to Body-Frame Gravity $\mathbf{n}$

Let $\mathbf{T} \in \mathbb{R}^{4 \times 4}$ be the object's homogeneous transformation matrix mapping body-frame coordinates to world-frame coordinates:
$$\mathbf{x}_{\text{world}} = \mathbf{R} \mathbf{x}_{\text{body}} + \mathbf{t}, \qquad \mathbf{R} = \mathbf{T}_{0:3, 0:3} \in \mathbb{R}^{3 \times 3}, \quad \mathbf{t} = \mathbf{T}_{0:3, 3} \in \mathbb{R}^3$$

Let $\hat{\mathbf{d}} = \frac{\mathbf{d}_{\text{down}}}{\|\mathbf{d}_{\text{down}}\|_2} \in S^2$ be the unit world-frame gravity ("down") vector (e.g., `(0, -1, 0)` in `drop_probs` or `(0, 0, -1)` in MuJoCo/robosuite).

In the object's body frame, each stable convex-hull face $k \in \{1, \dots, K\}$ has a unit outward normal $\mathbf{n}_k \in S^2$ and resting probability $p_k = \frac{\text{area}(B_k)}{4\pi} > 0$ with $\sum_{k=1}^K p_k = 1$.
When the object is rotated by $\mathbf{R}$, face $k$'s outward normal in the world frame is $\mathbf{R}\mathbf{n}_k$. The object sits flat on face $k$ when $\mathbf{R}\mathbf{n}_k = \hat{\mathbf{d}}$, or equivalently when the **body-frame downward direction** aligns with $\mathbf{n}_k$:
$$\mathbf{u}(\mathbf{R}) = \mathbf{R}^T \hat{\mathbf{d}}, \qquad \mathbf{n}(\mathbf{R}) = \frac{\mathbf{u}}{\|\mathbf{u}\|_2} \in S^2$$
*(Normalizing $\mathbf{u} = \mathbf{R}^T \hat{\mathbf{d}}$ ensures well-defined scores and tangent-projected gradients even when the diffusion model produces slightly non-orthogonal $3\times 3$ matrices during intermediate denoising steps, and passes `torch.autograd.gradcheck` over general $4\times 4$ matrices.)*

---

### 2.2 Primary Formulation (Option A): Smooth Probability Mixture over Stable Faces

We model the stability distribution on the Gauss sphere $S^2$ as a mixture of von Mises-Fisher (vMF) kernels centered at the stable face normals $\{\mathbf{n}_k\}_{k=1}^K$ and weighted by their Gauss-map basin probabilities $\{p_k\}_{k=1}^K$, with concentration (inverse temperature) $\beta > 0$:

#### Forward Pass (Score)
For a concentration parameter $\beta > 0$ (default $\beta = 10.0$), let:
$$z_k(\mathbf{n}) = \log p_k + \beta (\mathbf{n} \cdot \mathbf{n}_k), \qquad m(\mathbf{n}) = \max_{k \in \{1,\dots,K\}} z_k(\mathbf{n})$$
The log-probability stability score is computed via the numerically stable log-sum-exp identity:
$$S(\mathbf{T}) = \log \sum_{k=1}^{K} p_k \exp\!\left(\beta \, \mathbf{n} \cdot \mathbf{n}_k\right) = m(\mathbf{n}) + \log \sum_{k=1}^{K} \exp\!\left(z_k(\mathbf{n}) - m(\mathbf{n})\right)$$

#### Backward Pass (Analytical Gradient)
1. **Softmax Responsibilities**:
   $$w_k(\mathbf{n}) = \frac{p_k \exp(\beta \, \mathbf{n} \cdot \mathbf{n}_k)}{\sum_{j=1}^K p_j \exp(\beta \, \mathbf{n} \cdot \mathbf{n}_j)} = \frac{\exp(z_k(\mathbf{n}) - m(\mathbf{n}))}{\sum_{j=1}^K \exp(z_j(\mathbf{n}) - m(\mathbf{n}))}$$
2. **Gradient w.r.t. Unit Body-Frame Gravity $\mathbf{n}$**:
   $$\frac{\partial S}{\partial \mathbf{n}} = \beta \sum_{k=1}^{K} w_k(\mathbf{n}) \, \mathbf{n}_k \in \mathbb{R}^3$$
3. **Tangent-Space Projection onto $T_{\mathbf{n}}S^2$ (Gradient w.r.t. $\mathbf{u} = \mathbf{R}^T \hat{\mathbf{d}}$)**:
   $$\frac{\partial S}{\partial \mathbf{u}} = \frac{1}{\|\mathbf{u}\|_2} \left(\mathbf{I}_3 - \mathbf{n}\mathbf{n}^T\right) \frac{\partial S}{\partial \mathbf{n}} = \frac{\beta}{\|\mathbf{u}\|_2} \sum_{k=1}^{K} w_k(\mathbf{n}) \left(\mathbf{n}_k - (\mathbf{n} \cdot \mathbf{n}_k)\mathbf{n}\right)$$
   *Geometric interpretation*: Each stable face $k$ pulls $\mathbf{n}$ along the geodesic tangent direction $\mathbf{n}_k - (\mathbf{n}\cdot\mathbf{n}_k)\mathbf{n}$ on the sphere toward $\mathbf{n}_k$, weighted by $w_k(\mathbf{n})$. At a stable equilibrium $\mathbf{n} = \mathbf{n}_k$, the tangent residual $\mathbf{n}_k - (\mathbf{n}\cdot\mathbf{n}_k)\mathbf{n}$ vanishes.
4. **Gradient w.r.t. Rotation $\mathbf{R}$ and $4\times 4$ Pose $\mathbf{T}$**:
   Since $\mathbf{u} = \mathbf{R}^T \hat{\mathbf{d}}$ ($u_j = \sum_{i=0}^2 R_{ij} \hat{d}_i$):
   $$\frac{\partial S}{\partial \mathbf{R}} = \hat{\mathbf{d}} \left(\frac{\partial S}{\partial \mathbf{u}}\right)^T \in \mathbb{R}^{3 \times 3}, \qquad \frac{\partial S}{\partial \mathbf{T}} = \begin{bmatrix} \hat{\mathbf{d}} \left(\frac{\partial S}{\partial \mathbf{u}}\right)^T & \mathbf{0}_{3 \times 1} \\ \mathbf{0}_{1 \times 3} & 0 \end{bmatrix} \in \mathbb{R}^{4 \times 4}$$
   Given the upstream scalar gradient $g = \frac{\partial \mathcal{L}}{\partial S}$, the backward pass returns $g \cdot \frac{\partial S}{\partial \mathbf{T}}$.

#### Coplanar Hull Face Merging
Because Qhull triangulates planar polygon faces (e.g., each square face of a cube becomes 2 triangles with $p_k = 1/12$ each), the C++ solver should optionally merge coplanar stable faces whose unit normals satisfy $\mathbf{n}_i \cdot \mathbf{n}_j \ge 1 - \varepsilon_{\text{cos}}$ (default `merge_coplanar = true`, `coplanar_tol = 1e-5`) by summing their probabilities $p_{\text{cluster}} = \sum_{i \in \text{cluster}} p_i$ and re-normalizing the probability-weighted mean normal. Note that Option A's sum $\sum_k p_k \exp(\beta \, \mathbf{n} \cdot \mathbf{n}_k)$ is naturally invariant to splitting a face with identical normals, and merging reduces $K$ while making per-surface probabilities exact for Option B as well.

---

### 2.3 Alternative Formulations (Options B & C — Documented for Future Use)

If you later want to switch from Option A to Option B or Option C, both use the exact same pose-to-normal chain rule ($\frac{\partial S}{\partial \mathbf{R}} = \hat{\mathbf{d}} (\frac{\partial S}{\partial \mathbf{u}})^T$ and $\frac{\partial S}{\partial \mathbf{u}} = \frac{1}{\|\mathbf{u}\|_2}(\mathbf{I}_3 - \mathbf{n}\mathbf{n}^T)\frac{\partial S}{\partial \mathbf{n}}$) and differ only in how $S(\mathbf{n})$ and $\frac{\partial S}{\partial \mathbf{n}}$ are computed in C++:

#### Alternative Option B: Target Stable Face Alignment (Global Best or Basin-Local)
- **Variant B1 (Global Most Probable Stable Face)**:
  Let $k^* = \arg\max_{k} p_k$ (after merging coplanar faces).
  - **Forward Score**: $S_{\text{B1}}(\mathbf{n}) = \mathbf{n} \cdot \mathbf{n}_{k^*}$ (cosine similarity in $[-1, 1]$).
  - **Backward Gradient**: $\frac{\partial S_{\text{B1}}}{\partial \mathbf{n}} = \mathbf{n}_{k^*}$, giving $\frac{\partial S_{\text{B1}}}{\partial \mathbf{u}} = \frac{1}{\|\mathbf{u}\|_2}(\mathbf{n}_{k^*} - (\mathbf{n} \cdot \mathbf{n}_{k^*})\mathbf{n})$.
  - **Behavior**: Unimodal attractor that rotates the object along the shortest great-circle arc on $S^2$ toward the single highest-probability stable face $\mathbf{n}_{k^*}$ (except at the antipode $\mathbf{n} = -\mathbf{n}_{k^*}$).
- **Variant B2 (Basin-Local Resting Face via `Forward3DSolver::final_touching_face`)**:
  For the current direction $\mathbf{n}$, call `solver_->final_touching_face(to_geometrycentral(n))` in C++ to trace the quasi-static roll and identify the resting hull face $f^*(\mathbf{n})$ whose basin $\mathbf{n}$ currently lies in, with normal $\mathbf{n}_{f^*}$ and probability $p_{f^*}$.
  - **Forward Score**: $S_{\text{B2}}(\mathbf{n}) = p_{f^*} (\mathbf{n} \cdot \mathbf{n}_{f^*})$.
  - **Backward Gradient**: Treating the basin assignment $f^*$ as piece-wise constant within the basin interior, $\frac{\partial S_{\text{B2}}}{\partial \mathbf{n}} = p_{f^*} \mathbf{n}_{f^*}$.
  - **Behavior**: Guides the orientation to settle flat onto whichever stable face it would physically roll into from its current pose, scaled by that face's probability.

#### Alternative Option C: Physical Center-of-Mass Height / Quasi-Static Roll (`Forward3DSolver::height_function`)
In `resting-rigid-bodies`, the physical potential energy driving quasi-static rolling is the height of the center of mass $\mathbf{G}$ above the supporting ground plane (`Forward3DSolver::height_function` in `resting-rigid-bodies/src/forward3D.cpp`):
$$h(\mathbf{n}) = \max_{v \in \text{hull}} (\mathbf{p}_v - \mathbf{G}) \cdot \mathbf{n}$$
Stable faces are the local minima of $h(\mathbf{n})$ on $S^2$.
- **Forward Score**: $S_{\text{C}}(\mathbf{n}) = -h(\mathbf{n}) = -\max_{v \in \text{hull}} (\mathbf{p}_v - \mathbf{G}) \cdot \mathbf{n}$.
- **Backward Gradient**: Let $v^*(\mathbf{n}) = \arg\max_{v \in \text{hull}} (\mathbf{p}_v - \mathbf{G}) \cdot \mathbf{n}$ be the supporting contact vertex found in `Forward3DSolver::find_contact(n)`. Because $h(\mathbf{n})$ is the pointwise maximum of linear functions, its analytical subgradient w.r.t. $\mathbf{n}$ is:
  $$\frac{\partial S_{\text{C}}}{\partial \mathbf{n}} = -\nabla_{\mathbf{n}} h(\mathbf{n}) = -(\mathbf{p}_{v^*} - \mathbf{G})$$
  When projected onto the tangent plane of $S^2$ via $(\mathbf{I}_3 - \mathbf{n}\mathbf{n}^T)$:
  $$\frac{\partial S_{\text{C}}}{\partial \mathbf{u}} = -\frac{1}{\|\mathbf{u}\|_2}(\mathbf{I}_3 - \mathbf{n}\mathbf{n}^T)(\mathbf{p}_{v^*} - \mathbf{G}) = \frac{1}{\|\mathbf{u}\|_2} \text{initial\_roll\_dir}$$
  where `initial_roll_dir = G_proj - p` is the exact physical roll direction computed in `Forward3DSolver::find_contact` (`resting-rigid-bodies/src/forward3D.cpp`, lines 145–147).
- **Behavior**: Continuous everywhere on $S^2$ and follows exact gravitational tipping physics toward the local basin minimum without smoothing across basin boundaries.

---

## 3. Directory & File Layout to Create

Create the new package under `bindings/resting-rigid-bodies-torch/` without modifying or deleting anything in `bindings/resting-rigid-bodies-python/`:

```text
bindings/
├── resting-rigid-bodies-python/          # EXISTING - DO NOT REMOVE OR BREAK
└── resting-rigid-bodies-torch/           # NEW PYTORCH PLUGIN PACKAGE
    ├── CMakeLists.txt
    ├── pyproject.toml
    ├── cxx/
    │   ├── guidance_model.hpp
    │   ├── guidance_model.cpp
    │   └── module.cpp
    ├── resting_rigid_bodies_torch/
    │   ├── __init__.py
    │   ├── _core.pyi
    │   ├── guidance.py
    │   └── py.typed
    └── tests/
        └── test_guidance.py
```

Also update the root `pyproject.toml` to register `resting-rigid-bodies-torch` as a local dependency and include its test suite in `pytest`.

---

## 4. Step-by-Step Implementation Instructions

### Step 1: Create `bindings/resting-rigid-bodies-torch/pyproject.toml`

Create `bindings/resting-rigid-bodies-torch/pyproject.toml` modeled after `bindings/resting-rigid-bodies-python/pyproject.toml`:

```toml
[build-system]
requires = [
  "scikit-build-core>=0.10.7",
  "pybind11>=2.13.6",
  "cmake>=3.28,<4",
  "ninja>=1.11",
  "numpy>=1.26",
]
build-backend = "scikit_build_core.build"

[project]
name = "resting-rigid-bodies-torch"
version = "0.1.0"
description = "Differentiable PyTorch stability guidance plugin for resting-rigid-bodies"
requires-python = ">=3.11"
dependencies = [
  "dltype>=0.17.0",
  "numpy>=1.26",
  "torch>=2.11.0",
]

[tool.uv]
cache-keys = [
  { file = "pyproject.toml" },
  { file = "CMakeLists.txt" },
  { file = "cxx/*" },
  { git = { commit = true } },
]

[tool.scikit-build]
minimum-version = "build-system.requires"
cmake.version = ">=3.28,<4"
ninja.version = ">=1.11"
cmake.build-type = "Release"
wheel.packages = ["resting_rigid_bodies_torch"]
```

---

### Step 2: Create `bindings/resting-rigid-bodies-torch/CMakeLists.txt`

Create `bindings/resting-rigid-bodies-torch/CMakeLists.txt` following the exact headless build configuration in `bindings/resting-rigid-bodies-python/CMakeLists.txt` (reusing `~/.cache/CPM`, verifying the convex-hull memory leak patch, pre-creating `Eigen3::Eigen` so headers are not installed into the wheel, and forcing Polyscope/Bullet/InverseDesign/ConcaveDice `OFF`):

```cmake
# PyTorch plugin bindings for the resting-rigid-bodies C++ library.
#
# The C++ sources live in the `resting-rigid-bodies` git submodule and are consumed
# read-only through add_subdirectory(); nothing here edits the submodule.

if(CMAKE_VERSION VERSION_GREATER_EQUAL 4.0)
    set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
endif()

cmake_minimum_required(VERSION 3.26)
project(resting_rigid_bodies_torch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(NOT CPM_SOURCE_CACHE AND "$ENV{CPM_SOURCE_CACHE}" STREQUAL "")
    set(ENV{CPM_SOURCE_CACHE} "$ENV{HOME}/.cache/CPM")
endif()

get_filename_component(RRB_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../resting-rigid-bodies" ABSOLUTE)
if(NOT EXISTS "${RRB_ROOT}/CMakeLists.txt")
    message(FATAL_ERROR
        "resting-rigid-bodies not found at ${RRB_ROOT}.\n"
        "Initialise the submodule first:  git submodule update --init --recursive")
endif()

file(READ "${RRB_ROOT}/src/convex_hull.cpp" _rrb_hull_source)
if(_rrb_hull_source MATCHES "new coordT\\[num_points \\* dim\\]")
    message(FATAL_ERROR
        "resting-rigid-bodies predates the convex hull memory fix.\n"
        "Update the submodule:  git submodule update --init --recursive\n"
        "See patches/resting-rigid-bodies-convex-hull-leak.md for a plain upstream checkout.")
endif()

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)

if(NOT pybind11_DIR)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE pybind11_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _pybind11_rc)
    if(NOT _pybind11_rc EQUAL 0)
        message(FATAL_ERROR "Could not locate pybind11 in the build environment.")
    endif()
endif()
find_package(pybind11 CONFIG REQUIRED)

option(RRB_SUPPLY_EIGEN "Create Eigen3::Eigen before adding the submodule" ON)
if(RRB_SUPPLY_EIGEN AND NOT TARGET Eigen3::Eigen)
    include(FetchContent)
    if(POLICY CMP0169)
        cmake_policy(SET CMP0169 OLD)
    endif()
    FetchContent_Declare(eigen_headers
        GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
        GIT_TAG 3.4.0
        GIT_SHALLOW TRUE
        GIT_PROGRESS TRUE)
    FetchContent_GetProperties(eigen_headers)
    if(NOT eigen_headers_POPULATED)
        FetchContent_Populate(eigen_headers)
    endif()
    add_library(Eigen3_Eigen INTERFACE)
    add_library(Eigen3::Eigen ALIAS Eigen3_Eigen)
    target_include_directories(Eigen3_Eigen SYSTEM INTERFACE "${eigen_headers_SOURCE_DIR}")
    target_compile_definitions(Eigen3_Eigen INTERFACE EIGEN_MPL2_ONLY)
endif()

set(RESTING_RIGID_BODIES_USE_POLYSCOPE OFF CACHE BOOL "" FORCE)
set(RESTING_RIGID_BODIES_USE_BULLET OFF CACHE BOOL "" FORCE)
set(RESTING_RIGID_BODIES_ENABLE_INVERSE_DESIGN OFF CACHE BOOL "" FORCE)
set(RESTING_RIGID_BODIES_ENABLE_CONCAVE_DICE OFF CACHE BOOL "" FORCE)

add_subdirectory("${RRB_ROOT}" "${CMAKE_BINARY_DIR}/resting-rigid-bodies" EXCLUDE_FROM_ALL SYSTEM)

pybind11_add_module(_core MODULE
    cxx/guidance_model.cpp
    cxx/module.cpp)

target_compile_features(_core PRIVATE cxx_std_20)
target_link_libraries(_core PRIVATE
    resting_rigid_bodies::resting_rigid_bodies
    Eigen3::Eigen
    pybind11::module
    pybind11::lto)

install(TARGETS _core
    LIBRARY DESTINATION resting_rigid_bodies_torch
    RUNTIME DESTINATION resting_rigid_bodies_torch)
```

---

### Step 3: Implement C++ Forward & Backward Solver (`bindings/resting-rigid-bodies-torch/cxx/`)

#### 3.1 `bindings/resting-rigid-bodies-torch/cxx/guidance_model.hpp`

```cpp
#pragma once

#include <Eigen/Core>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace geometrycentral {
namespace surface {
class ManifoldSurfaceMesh;
class VertexPositionGeometry;
}  // namespace surface
}  // namespace geometrycentral

class Forward3DSolver;
class BoundaryBuilder;

namespace rrb_torch {

/// Mesh preparation and scoring options for `GuidanceModel`.
struct GuidanceOptions {
    /// Run geometry-central's `preprocess_mesh` (centre/normalise plus triangulate).
    bool preprocess = true;
    /// Triangulate non-triangular faces as part of preprocessing.
    bool triangulate = true;
    /// Scale and centre the mesh on the unit box as part of preprocessing.
    bool normalize = true;
    /// Re-orient faces so their normals are consistently outward facing.
    bool orient_faces = true;
    /// Use `com` instead of estimating the centre of mass from the mesh.
    bool has_com = false;
    /// Centre of mass in the mesh's own coordinate frame, used when `has_com` is set.
    Eigen::Vector3d com = Eigen::Vector3d::Zero();
    /// World-frame gravity direction.
    Eigen::Vector3d down = Eigen::Vector3d(0.0, -1.0, 0.0);
    /// Drop hull faces whose Gauss-map basin area is not above this threshold.
    double area_eps = 0.0;
    /// Merge coplanar stable hull triangles whose normals are within `coplanar_tol`.
    bool merge_coplanar = true;
    /// Cosine similarity threshold (1 - cos_theta) for merging coplanar stable faces.
    double coplanar_tol = 1e-5;
};

/// Forward and backward evaluation result for a batch of poses.
struct ScoreAndGrad {
    /// (B,) stability score for each pose in the batch.
    Eigen::VectorXd scores;
    /// (B, 16) row-major 4x4 gradient d(score)/d(pose) for each pose in the batch.
    Eigen::MatrixXd grad_poses;
    /// (B, 3) gradient d(score)/d(n) w.r.t. the unit body-frame gravity vector.
    Eigen::MatrixXd grad_normals;
};

/// Differentiable resting-stability guidance model for a single mesh.
class GuidanceModel {
  public:
    static std::unique_ptr<GuidanceModel> from_mesh_file(const std::string& path,
                                                         const GuidanceOptions& options);

    static std::unique_ptr<GuidanceModel> from_triangle_mesh(const Eigen::MatrixXd& vertices,
                                                             const Eigen::MatrixXi& faces,
                                                             const GuidanceOptions& options);

    GuidanceModel(const GuidanceModel&) = delete;
    GuidanceModel& operator=(const GuidanceModel&) = delete;
    GuidanceModel(GuidanceModel&&) = delete;
    GuidanceModel& operator=(GuidanceModel&&) = delete;
    ~GuidanceModel();

    /// Evaluate Option A (smooth vMF log-probability mixture) forward score and
    /// analytical gradient w.r.t. a batch of row-major (B, 16) 4x4 pose matrices.
    ScoreAndGrad evaluate_vmf_mixture(const Eigen::MatrixXd& poses_flat, double beta) const;

    /// Evaluate only the forward pass of Option A for a batch of (B, 16) poses.
    Eigen::VectorXd forward_vmf_mixture(const Eigen::MatrixXd& poses_flat, double beta) const;

    /// Evaluate the backward pass of Option A given upstream (B,) grad_output.
    Eigen::MatrixXd backward_vmf_mixture(const Eigen::MatrixXd& poses_flat,
                                         const Eigen::VectorXd& grad_output,
                                         double beta) const;

    /// (K,) stable face (or merged planar cluster) probabilities.
    const Eigen::VectorXd& probability() const { return probability_; }
    /// (K, 3) outward unit normals of the stable faces (or merged clusters).
    const Eigen::MatrixXd& face_normal() const { return face_normal_; }
    /// (K, 16) row-major 4x4 resting transformation matrices for each stable face.
    const Eigen::MatrixXd& transformation_matrix() const { return transformation_matrix_; }
    /// (3,) unit world-frame gravity direction.
    const Eigen::Vector3d& down() const { return unit_down_; }
    /// (3,) centre of mass used by the solver.
    const Eigen::Vector3d& center_of_mass() const { return com_; }
    /// Total number of convex-hull faces before filtering/merging.
    std::int64_t hull_face_count() const { return hull_face_count_; }

  private:
    GuidanceModel() = default;

    void load_from_file(const std::string& path);
    void load_from_arrays(const Eigen::MatrixXd& vertices, const Eigen::MatrixXi& faces);
    void finalize();

    geometrycentral::surface::ManifoldSurfaceMesh* input_mesh_ = nullptr;
    geometrycentral::surface::VertexPositionGeometry* input_geometry_ = nullptr;
    Forward3DSolver* solver_ = nullptr;
    BoundaryBuilder* boundary_ = nullptr;

    GuidanceOptions options_;
    Eigen::Vector3d unit_down_ = Eigen::Vector3d(0.0, -1.0, 0.0);
    Eigen::Vector3d com_ = Eigen::Vector3d::Zero();
    Eigen::VectorXd probability_;
    Eigen::MatrixXd face_normal_;
    Eigen::MatrixXd transformation_matrix_;
    std::int64_t hull_face_count_ = 0;
};

}  // namespace rrb_torch
```

#### 3.2 `bindings/resting-rigid-bodies-torch/cxx/guidance_model.cpp`

Implement `GuidanceModel` with:
1. Mesh loading, preprocessing, COM centering, `Forward3DSolver`, and `BoundaryBuilder` matching `bindings/resting-rigid-bodies-python/cxx/stability_model.cpp`.
2. Optional coplanar face clustering when `options_.merge_coplanar` is `true` (grouping stable hull triangles whose outward normals satisfy $\mathbf{n}_i \cdot \mathbf{n}_j \ge 1 - \text{coplanar\_tol}$, summing their probabilities, normalizing the weighted average normal, and computing `trans_mat_for_orientation` for each merged face).
3. `evaluate_vmf_mixture`, `forward_vmf_mixture`, and `backward_vmf_mixture` implementing the exact log-sum-exp score and tangent-projected pose gradient from Section 2.2:
   - Validate that `poses_flat.cols() == 16`, `beta > 0` and finite, and all pose entries in the $3\times 3$ rotation block are finite with $\|\mathbf{R}^T \hat{\mathbf{d}}\|_2 > 0$.
   - For each batch item $b \in [0, B)$:
     - Extract the $3\times 3$ rotation block $\mathbf{R}$ from row-major `poses_flat.row(b)`:
       $R(r, c) = \text{poses\_flat}(b, 4r + c)$ for $r, c \in \{0, 1, 2\}$.
     - Compute $\mathbf{u} = \mathbf{R}^T \hat{\mathbf{d}}$, `u_norm = u.norm()`, and $\mathbf{n} = \mathbf{u} / \text{u\_norm}$.
     - Compute $z_k = \log p_k + \beta (\mathbf{n} \cdot \mathbf{n}_k)$, $m = \max_k z_k$, $S = m + \log \sum_k \exp(z_k - m)$, and $w_k = \frac{\exp(z_k - m)}{\sum_j \exp(z_j - m)}$.
     - Compute $\frac{\partial S}{\partial \mathbf{n}} = \beta \sum_k w_k \mathbf{n}_k$.
     - Project through normalization: $\frac{\partial S}{\partial \mathbf{u}} = \frac{1}{\text{u\_norm}} \left(\frac{\partial S}{\partial \mathbf{n}} - \left(\mathbf{n} \cdot \frac{\partial S}{\partial \mathbf{n}}\right)\mathbf{n}\right)$.
     - Outer product with $\hat{\mathbf{d}}$: $\frac{\partial S}{\partial \mathbf{R}} = \hat{\mathbf{d}} \left(\frac{\partial S}{\partial \mathbf{u}}\right)^T$, written into the upper-left $3\times 3$ block of the $4\times 4$ row-major gradient (with last row and last column set to `0.0`).
4. Leak-free destructor `~GuidanceModel()` freeing all `BoundaryNormal*`, `boundary_`, `solver_`, `hull_geometry`, `hull_mesh`, `input_geometry_`, and `input_mesh_`.

#### 3.3 `bindings/resting-rigid-bodies-torch/cxx/module.cpp`

Bind `GuidanceOptions`, `ScoreAndGrad`, and `GuidanceModel` with `pybind11` (`py::call_guard<py::gil_scoped_release>()` on all heavy methods so PyTorch multi-threaded DataLoaders or parallel rollouts release the GIL).

---

### Step 4: Implement the PyTorch Package (`bindings/resting-rigid-bodies-torch/resting_rigid_bodies_torch/`)

#### 4.1 `resting_rigid_bodies_torch/guidance.py`

Implement:
- `DEFAULT_DOWN: tuple[float, float, float] = (0.0, -1.0, 0.0)`
- `_StabilityScoreFunction(torch.autograd.Function)`:
  - `forward(ctx, pose: torch.Tensor, core_model: _core.GuidanceModel, beta: float) -> torch.Tensor`:
    - Accepts `pose` of shape `(*batch, 4, 4)` on any device (`cpu` or `cuda`) and floating-point dtype (`float32` or `float64`).
    - Reshapes to `(B, 16)` contiguous `float64` on CPU, calls `core_model.evaluate_vmf_mixture(poses_flat, beta)` (which computes both `scores` and `grad_poses` in one C++ pass), saves `grad_poses` (cast back to `pose.dtype` and `pose.device`) on `ctx`, and returns `scores` reshaped to `(*batch,)` on `pose.device` and `pose.dtype`.
  - `backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]`:
    - Multiplies `grad_output.unsqueeze(-1).unsqueeze(-1)` with the saved `(*batch, 4, 4)` analytical pose gradient and returns `(grad_pose, None, None)`.
- `StabilityGuidance(torch.nn.Module)`:
  - Constructor `__init__(self, mesh_path: str | Path | None = None, *, vertices: Any = None, faces: Any = None, com: Any = None, beta: float = 10.0, preprocess: bool = True, triangulate: bool = True, normalize: bool = True, orient_faces: bool = True, down: Any = DEFAULT_DOWN, area_eps: float = 0.0, merge_coplanar: bool = True, coplanar_tol: float = 1e-5)`
  - Validates inputs (matching `StabilityModel` in `resting_rigid_bodies/model.py` plus checking `beta > 0`).
  - Exposes precomputed properties/buffers: `probabilities`, `face_normals`, `transformation_matrices`, `center_of_mass`, `down`, `hull_face_count`, `stable_face_count`, and `most_stable_pose() -> torch.Tensor`.
  - Decorates `forward` with `@dltyped()`:
    ```python
    @dltyped()
    def forward(
        self, pose: Annotated[torch.Tensor, FloatTensor["*batch 4 4"]]
    ) -> Annotated[torch.Tensor, FloatTensor["*batch"]]:
        """Compute the differentiable stability score for one or more 4x4 poses."""
        return _StabilityScoreFunction.apply(pose, self._core_model, self._beta)
    ```
  - Provides convenience method `score_and_grad(self, pose: Annotated[torch.Tensor, FloatTensor["*batch 4 4"]]) -> tuple[Annotated[torch.Tensor, FloatTensor["*batch"]], Annotated[torch.Tensor, FloatTensor["*batch 4 4"]]]` for direct classifier-guidance loops.

#### 4.2 `resting_rigid_bodies_torch/__init__.py`, `_core.pyi`, and `py.typed`

- Export `DEFAULT_DOWN`, `StabilityGuidance`, `_StabilityScoreFunction`, and `__version__` in `__init__.py`.
- Provide complete PEP 561 type stubs in `_core.pyi` and an empty `py.typed` marker.

---

### Step 5: Register Package in Root `pyproject.toml`

Update `/home/ikhatri/Research/stable-placement/pyproject.toml`:
1. Add `"resting-rigid-bodies-torch"` to `dependencies`.
2. Add `resting-rigid-bodies-torch = { path = "bindings/resting-rigid-bodies-torch" }` under `[tool.uv.sources]`.
3. Update `[tool.pytest.ini_options]` to run both test suites:
   ```toml
   [tool.pytest.ini_options]
   testpaths = [
       "bindings/resting-rigid-bodies-python/tests",
       "bindings/resting-rigid-bodies-torch/tests",
   ]
   ```

---

### Step 6: Comprehensive Test Suite (`bindings/resting-rigid-bodies-torch/tests/test_guidance.py`)

Write thorough unit and integration tests covering:
1. **Analytical Gradient Verification (`torch.autograd.gradcheck`)**:
   - Use `torch.autograd.gradcheck` with `float64` $4\times 4$ pose tensors (both random $SO(3)$ poses and perturbed general $4\times 4$ tensors, unbatched `(4, 4)` and batched `(B, 4, 4)` / `(2, 3, 4, 4)`) on tetrahedron and box meshes to verify that the backward pass matches finite-difference derivatives to $< 10^{-6}$.
2. **Score Ordering & Physical Consistency**:
   - Build a weighted/shifted box or asymmetric tetrahedron (by setting an off-center `com`, e.g., `com=(0.0, 0.0, -0.4)` on a cube) so one face has strictly higher resting probability than the others.
   - Verify that the pose corresponding to the most probable face achieves the global maximum score, and an upside-down pose achieves the minimum score.
   - Verify that at an exact stable equilibrium of a symmetric shape (or single dominant face), the rotational tangent gradient vanishes ($\|\nabla_{\mathbf{T}} S\| \approx 0$).
3. **Gradient Ascent / Diffusion Guidance Simulation**:
   - Initialize a batch of random/tilted $4\times 4$ poses on $SO(3)$.
   - Run iterative gradient ascent steps (`pose.backward()`, update rotation and project back to $SO(3)$ via SVD / Gram-Schmidt) and assert that:
     - The stability score $S(\mathbf{T})$ increases monotonically at every step.
     - The body-frame down vector $\mathbf{R}^T \hat{\mathbf{d}}$ converges to a stable face normal $\mathbf{n}_k$ (and for high/moderate $\beta$ or nearby initialization, converges to the most probable stable orientation).
4. **Translation Invariance & Zero Translation Gradient**:
   - Verify that changing the translation column $\mathbf{T}_{0:3, 3}$ does not change $S(\mathbf{T})$ and that `pose.grad[..., :3, 3]` and `pose.grad[..., 3, :]` are identically zero.
5. **Coplanar Face Merging**:
   - Verify that on a cube (`_box()`), `merge_coplanar=True` merges the 12 hull triangles into 6 planar faces each with probability $1/6$, whereas `merge_coplanar=False` keeps all 12 triangles with probability $1/12$, and both produce identical Option A scores!
6. **Memory Leak Regression Test**:
   - Mirror `test_repeated_construction_does_not_leak` from `bindings/resting-rigid-bodies-python/tests/test_probabilities.py` to assert $< 1.5$ KiB marginal peak RSS growth per `StabilityGuidance` construction and evaluation.
7. **Input Validation & `dltype` Runtime Shape Checking**:
   - Verify that invalid tensor shapes (e.g. `(3, 3)` instead of `(4, 4)`), invalid `beta <= 0`, missing files, and malformed meshes raise the expected `TypeError` / `ValueError` / `FileNotFoundError` / `dltype` errors.

---

## 5. Verification Commands for the Executing Agent

After creating the files above, run the following commands in order and ensure all pass with zero errors:

```bash
# 1. Build and install both bindings into the uv environment
uv sync --reinstall-package resting-rigid-bodies-torch

# 2. Run the full test suite (both existing python bindings and new torch plugin)
uv run pytest -v

# 3. Run ruff linter and formatter checks
uv run ruff check bindings/resting-rigid-bodies-torch
uv run ruff format --check bindings/resting-rigid-bodies-torch
```
