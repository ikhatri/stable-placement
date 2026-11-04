#include "guidance_model.hpp"

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(_core, m) {
    m.doc() = "Compiled guidance kernels; use the resting_rigid_bodies_torch package.";

    py::class_<rrb_torch::GuidanceOptions>(m, "GuidanceOptions",
                                           "Mesh preparation and coplanar-merging options for GuidanceModel.")
        .def(py::init<>())
        .def_readwrite("preprocess", &rrb_torch::GuidanceOptions::preprocess,
                       "Run geometry-central preprocessing on the mesh.")
        .def_readwrite("triangulate", &rrb_torch::GuidanceOptions::triangulate,
                       "Triangulate non-triangular faces.")
        .def_readwrite("normalize", &rrb_torch::GuidanceOptions::normalize,
                       "Centre and scale the mesh to the unit box.")
        .def_readwrite("orient_faces", &rrb_torch::GuidanceOptions::orient_faces,
                       "Re-orient faces to be consistently outward.")
        .def_readwrite("has_com", &rrb_torch::GuidanceOptions::has_com,
                       "Use the supplied centre of mass instead of estimating.")
        .def_readwrite("com", &rrb_torch::GuidanceOptions::com, "Centre of mass used when has_com is set.")
        .def_readwrite("down", &rrb_torch::GuidanceOptions::down, "World-frame gravity direction.")
        .def_readwrite("area_eps", &rrb_torch::GuidanceOptions::area_eps,
                       "Minimum Gauss-map basin area for a face to be stable.")
        .def_readwrite("merge_coplanar", &rrb_torch::GuidanceOptions::merge_coplanar,
                       "Merge coplanar stable triangles into single faces.")
        .def_readwrite("coplanar_tol", &rrb_torch::GuidanceOptions::coplanar_tol,
                       "Cosine threshold (1 - cos) for merging coplanar stable faces.");

    py::class_<rrb_torch::ScoreAndGrad>(m, "ScoreAndGrad", "Forward/backward evaluation result for a pose batch.")
        .def_property_readonly("scores", [](const rrb_torch::ScoreAndGrad& s) { return s.scores; },
                               "(B,) stability score per pose.")
        .def_property_readonly("grad_poses", [](const rrb_torch::ScoreAndGrad& s) { return s.grad_poses; },
                               "(B,16) row-major d(score)/d(pose) per pose.")
        .def_property_readonly("grad_normals", [](const rrb_torch::ScoreAndGrad& s) { return s.grad_normals; },
                               "(B,3) d(score)/d(unit body-frame gravity) per pose.");

    py::class_<rrb_torch::GuidanceModel>(m, "GuidanceModel",
                                         "Differentiable resting-stability guidance model. Build one per shape and "
                                         "reuse it; construction runs all expensive precomputes.")
        .def_static("from_mesh_file", &rrb_torch::GuidanceModel::from_mesh_file, py::arg("path"), py::arg("options"),
                    py::call_guard<py::gil_scoped_release>(),
                    "Load a triangle mesh from disk; raises RuntimeError if it cannot be read or is not manifold.")
        .def_static("from_triangle_mesh", &rrb_torch::GuidanceModel::from_triangle_mesh, py::arg("vertices"),
                    py::arg("faces"), py::arg("options"), py::call_guard<py::gil_scoped_release>(),
                    "Build a closed polyhedron from an (N,3) vertex array and an (F,3) face array.")
        .def("evaluate_vmf_mixture", &rrb_torch::GuidanceModel::evaluate_vmf_mixture, py::arg("poses"),
             py::arg("beta"), py::call_guard<py::gil_scoped_release>(),
             "Score and analytical pose gradient for a (B,16) row-major pose batch.")
        .def("forward_vmf_mixture", &rrb_torch::GuidanceModel::forward_vmf_mixture, py::arg("poses"), py::arg("beta"),
             py::call_guard<py::gil_scoped_release>(), "Forward-only score for a (B,16) row-major pose batch.")
        .def("backward_vmf_mixture", &rrb_torch::GuidanceModel::backward_vmf_mixture, py::arg("poses"),
             py::arg("grad_output"), py::arg("beta"), py::call_guard<py::gil_scoped_release>(),
             "Upstream-weighted (B,16) pose gradient for a (B,16) row-major pose batch.")
        .def_property_readonly("probability", [](const rrb_torch::GuidanceModel& g) { return g.probability(); },
                               "(K,) stable-face (or merged-cluster) probabilities.")
        .def_property_readonly("face_normal", [](const rrb_torch::GuidanceModel& g) { return g.face_normal(); },
                               "(K,3) outward unit normals of the stable faces.")
        .def_property_readonly("transformation_matrix",
                               [](const rrb_torch::GuidanceModel& g) { return g.transformation_matrix(); },
                               "(K,16) row-major 4x4 resting transforms per stable face.")
        .def_property_readonly("down", [](const rrb_torch::GuidanceModel& g) { return g.down(); },
                               "(3,) unit world-frame gravity direction.")
        .def_property_readonly("center_of_mass", [](const rrb_torch::GuidanceModel& g) { return g.center_of_mass(); },
                               "(3,) centre of mass in the mesh frame used by the solver.")
        .def_property_readonly("hull_face_count", &rrb_torch::GuidanceModel::hull_face_count,
                               "Total convex-hull face count before filtering and merging.");
}
