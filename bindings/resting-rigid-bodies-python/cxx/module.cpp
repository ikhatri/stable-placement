#include "stability_model.hpp"

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(_core, m) {
    m.doc() = "Compiled resting-rigid-bodies bindings; use the resting_rigid_bodies package.";

    py::class_<rrb::Options>(m, "Options", "Mesh preparation options; defaults match `drop_probs --probs`.")
        .def(py::init<>())
        .def_readwrite("preprocess", &rrb::Options::preprocess, "Run geometry-central preprocessing on the mesh.")
        .def_readwrite("triangulate", &rrb::Options::triangulate, "Triangulate non-triangular faces.")
        .def_readwrite("normalize", &rrb::Options::normalize, "Centre and scale the mesh to the unit box.")
        .def_readwrite("orient_faces", &rrb::Options::orient_faces, "Re-orient faces to be consistently outward.")
        .def_readwrite("has_com", &rrb::Options::has_com, "Use the supplied centre of mass instead of estimating.")
        .def_readwrite("com", &rrb::Options::com, "Centre of mass used when has_com is set.")
        .def_readwrite("down", &rrb::Options::down, "Gravity direction; affects only the returned transforms.")
        .def_readwrite("area_eps", &rrb::Options::area_eps, "Minimum Gauss-map basin area for a face to be stable.");

    py::class_<rrb::StableFaceSet>(m, "StableFaceSet", "Raw stable-face data as computed by the solver.")
        .def_property_readonly("probability", [](const rrb::StableFaceSet& s) { return s.probability; },
                               "(K,) probability mass per stable face.")
        .def_property_readonly("face_normal", [](const rrb::StableFaceSet& s) { return s.face_normal; },
                               "(K,3) outward convex-hull face normals.")
        .def_property_readonly("hull_face_index", [](const rrb::StableFaceSet& s) { return s.hull_face_index; },
                               "(K,) index of each face in the convex hull mesh.")
        .def_property_readonly("transformation_matrix",
                               [](const rrb::StableFaceSet& s) { return s.transformation_matrix; },
                               "(K,16) row-major 4x4 placements seating each face on the ground plane.")
        .def_property_readonly("center_of_mass", [](const rrb::StableFaceSet& s) { return s.center_of_mass; },
                               "(3,) centre of mass in the mesh frame used by the solver.")
        .def_property_readonly("hull_face_count", [](const rrb::StableFaceSet& s) { return s.hull_face_count; },
                               "Total convex-hull face count, including unstable faces.");

    py::class_<rrb::StabilityModel>(m, "StabilityModel",
                                    "Resting-stability model for a single shape. Build one per shape and reuse it.")
        .def_static("from_mesh_file", &rrb::StabilityModel::from_mesh_file, py::arg("path"), py::arg("options"),
                    py::call_guard<py::gil_scoped_release>(),
                    "Load a triangle mesh from disk; raises RuntimeError if it cannot be read or is not manifold.")
        .def_static("from_triangle_mesh", &rrb::StabilityModel::from_triangle_mesh, py::arg("vertices"),
                    py::arg("faces"), py::arg("options"), py::call_guard<py::gil_scoped_release>(),
                    "Build a closed polyhedron from an (N,3) vertex array and an (F,3) face array.")
        .def("stable_faces", &rrb::StabilityModel::stable_faces, py::call_guard<py::gil_scoped_release>(),
             "Stable faces and their resting probabilities; computed once and cached.");
}
