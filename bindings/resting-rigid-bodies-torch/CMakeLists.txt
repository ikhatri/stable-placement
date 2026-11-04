# PyTorch plugin bindings for the resting-rigid-bodies C++ library.
#
# The C++ sources live in the `resting-rigid-bodies` git submodule and are consumed
# read-only through add_subdirectory(); nothing here edits the submodule.

if(CMAKE_VERSION VERSION_GREATER_EQUAL 4.0)
    # Vendored dependencies (notably Qhull) still declare a cmake_minimum_required
    # below CMake 4's supported floor. Same guard the submodule applies to itself.
    set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
endif()

cmake_minimum_required(VERSION 3.26)
project(resting_rigid_bodies_torch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# geometry-central and Qhull arrive as static archives that get linked into a Python
# MODULE, so every object in the tree has to be position independent.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# CPM fetches every vendored dependency into the build tree. scikit-build-core builds
# in a throwaway directory, so point CPM at a durable cache rather than re-cloning
# geometry-central, Qhull and Eigen on every rebuild.
if(NOT CPM_SOURCE_CACHE AND "$ENV{CPM_SOURCE_CACHE}" STREQUAL "")
    set(ENV{CPM_SOURCE_CACHE} "$ENV{HOME}/.cache/CPM")
endif()

get_filename_component(RRB_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../resting-rigid-bodies" ABSOLUTE)
if(NOT EXISTS "${RRB_ROOT}/CMakeLists.txt")
    message(FATAL_ERROR
        "resting-rigid-bodies not found at ${RRB_ROOT}.\n"
        "Initialise the submodule first:  git submodule update --init --recursive")
endif()

# The pinned submodule fork frees the Qhull point buffer and the throwaway SurfaceMesh that
# upstream get_convex_hull() leaks, worth megabytes per model built. Refuse to configure a
# checkout that predates the fix rather than leak silently.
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

# Eigen normally arrives through the submodule's cmake/Eigen3.cmake, which adds
# install() rules for the entire header tree. Those rules are not bound to a target,
# so EXCLUDE_FROM_ALL does not suppress them and they would ship inside the wheel.
# Pre-creating the target makes that file hit its `if(TARGET Eigen3::Eigen) return()`
# guard instead. Set this OFF if a vendored dependency starts resolving Eigen through
# find_package() instead of the shared target.
option(RRB_SUPPLY_EIGEN "Create Eigen3::Eigen before adding the submodule" ON)
if(RRB_SUPPLY_EIGEN AND NOT TARGET Eigen3::Eigen)
    include(FetchContent)
    if(POLICY CMP0169)
        cmake_policy(SET CMP0169 OLD) # we want the single-argument Populate form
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

# Headless configuration. Polyscope off removes the OpenGL/GLFW/imgui dependency, and
# inverse design off is what keeps Stan and TBB out of the build entirely.
set(RESTING_RIGID_BODIES_USE_POLYSCOPE OFF CACHE BOOL "" FORCE)
set(RESTING_RIGID_BODIES_USE_BULLET OFF CACHE BOOL "" FORCE)
set(RESTING_RIGID_BODIES_ENABLE_INVERSE_DESIGN OFF CACHE BOOL "" FORCE)
set(RESTING_RIGID_BODIES_ENABLE_CONCAVE_DICE OFF CACHE BOOL "" FORCE)

# EXCLUDE_FROM_ALL keeps the submodule's drop_probs/convex_dice executables from being
# built; only targets this module actually links against get compiled.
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
