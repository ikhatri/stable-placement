#include "stability_model.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include "boundary_tools.h"
#include "geometry_utils.h"
#include "mesh_factory.h"
#include "utils.h"

// ambient_conversions.h carries no include guard, so this must stay its only inclusion.
#include "ambient_conversions.h"

namespace rrb {
namespace {

namespace gcs = geometrycentral::surface;

/// Surface area of the unit Gauss sphere.
constexpr double kSphereArea = 4.0 * M_PI;

Eigen::Vector3d normalized_or_throw(const Eigen::Vector3d& v, const char* what) {
    const double norm = v.norm();
    if (!std::isfinite(norm) || norm <= 0.0) {
        throw std::invalid_argument(std::string(what) + " must be a finite, non-zero vector");
    }
    return v / norm;
}

}  // namespace

std::unique_ptr<StabilityModel> StabilityModel::from_mesh_file(const std::string& path, const Options& options) {
    std::unique_ptr<StabilityModel> model(new StabilityModel());
    model->options_ = options;
    normalized_or_throw(options.down, "down");
    model->load_from_file(path);
    model->finalize();
    return model;
}

std::unique_ptr<StabilityModel> StabilityModel::from_triangle_mesh(const Eigen::MatrixXd& vertices,
                                                                   const Eigen::MatrixXi& faces,
                                                                   const Options& options) {
    std::unique_ptr<StabilityModel> model(new StabilityModel());
    model->options_ = options;
    normalized_or_throw(options.down, "down");
    model->load_from_arrays(vertices, faces);
    model->finalize();
    return model;
}

void StabilityModel::load_from_file(const std::string& path) {
    std::unique_ptr<gcs::SurfaceMesh> raw_mesh;
    std::unique_ptr<gcs::VertexPositionGeometry> raw_geometry;
    std::tie(raw_mesh, raw_geometry) = gcs::readSurfaceMesh(path);

    if (options_.orient_faces) {
        raw_mesh->greedilyOrientFaces();
    }
    raw_mesh->compress();

    std::unique_ptr<gcs::ManifoldSurfaceMesh> manifold = raw_mesh->toManifoldMesh();
    input_mesh_ = manifold.release();
    input_geometry_ = new gcs::VertexPositionGeometry(*input_mesh_);

    // The manifold mesh keeps the vertex numbering of the raw mesh, so positions
    // transfer by index.
    for (gcs::Vertex v : input_mesh_->vertices()) {
        input_geometry_->inputVertexPositions[v.getIndex()] = raw_geometry->inputVertexPositions[v.getIndex()];
    }
}

void StabilityModel::load_from_arrays(const Eigen::MatrixXd& vertices, const Eigen::MatrixXi& faces) {
    if (vertices.cols() != 3) {
        throw std::invalid_argument("vertices must have shape (N, 3)");
    }
    if (faces.cols() != 3) {
        throw std::invalid_argument("faces must have shape (F, 3)");
    }
    if (vertices.rows() < 4 || faces.rows() < 4) {
        throw std::invalid_argument("a shape needs at least 4 vertices and 4 faces to have a convex hull");
    }

    std::vector<std::vector<std::size_t>> gc_faces;
    gc_faces.reserve(static_cast<std::size_t>(faces.rows()));
    for (Eigen::Index f = 0; f < faces.rows(); ++f) {
        std::vector<std::size_t> corner(3);
        for (int c = 0; c < 3; ++c) {
            const Eigen::Index i = faces(f, c);
            if (i < 0 || i >= vertices.rows()) {
                throw std::invalid_argument("faces references a vertex index outside the vertex array");
            }
            corner[static_cast<std::size_t>(c)] = static_cast<std::size_t>(i);
        }
        gc_faces.push_back(std::move(corner));
    }

    try {
        input_mesh_ = new gcs::ManifoldSurfaceMesh(gc_faces);
    } catch (const std::exception& e) {
        throw std::invalid_argument(std::string("faces do not describe a closed manifold surface: ") + e.what());
    }
    input_geometry_ = new gcs::VertexPositionGeometry(*input_mesh_);

    if (options_.orient_faces) {
        input_mesh_->greedilyOrientFaces();
    }

    for (gcs::Vertex v : input_mesh_->vertices()) {
        const Eigen::Index i = static_cast<Eigen::Index>(v.getIndex());
        if (i >= vertices.rows()) {
            throw std::invalid_argument("faces references a vertex index outside the vertex array");
        }
        input_geometry_->inputVertexPositions[v] = to_geometrycentral(
            Eigen::Vector3d(vertices(i, 0), vertices(i, 1), vertices(i, 2)));
    }
}

void StabilityModel::finalize() {
    if (finalized_) {
        return;
    }
    if (input_mesh_ == nullptr || input_geometry_ == nullptr) {
        throw std::logic_error("no mesh has been loaded into this model");
    }

    // Mirrors apps/main_drop_prob.cpp load_mesh(): preprocess, then estimate the centre
    // of mass and shift the mesh onto it so the solver works in a centred frame.
    if (options_.preprocess) {
        preprocess_mesh(input_mesh_, input_geometry_, options_.triangulate, /*do_remesh=*/false, 3.0,
                        options_.normalize);
    }

    if (options_.has_com) {
        com_ = options_.com;
    } else {
        com_ = to_eigen(find_center_of_mass(*input_mesh_, *input_geometry_).first);
        const geometrycentral::Vector3 shift = to_geometrycentral(com_);
        for (gcs::Vertex v : input_mesh_->vertices()) {
            input_geometry_->inputVertexPositions[v] -= shift;
        }
        com_ = to_eigen(find_center_of_mass(*input_mesh_, *input_geometry_).first);
    }

    solver_ = new Forward3DSolver(input_mesh_, input_geometry_, to_geometrycentral(com_), /*concave_input=*/true);
    solver_->initialize_pre_computes();
    boundary_ = new BoundaryBuilder(solver_);
    // Initialises face_region_area to zero and then accumulates the Gauss-map basin
    // areas, so this call is what makes the probabilities meaningful.
    boundary_->build_boundary_normals();

    finalized_ = true;
}

void StabilityModel::compute() {
    if (!finalized_) {
        finalize();
    }

    const auto face_areas = boundary_->face_region_area.toVector();

    solver_->hullGeometry->requireFaceNormals();
    const auto face_normals = solver_->hullGeometry->faceNormals.toVector();
    solver_->hullGeometry->unrequireFaceNormals();

    const std::size_t hull_face_count = solver_->hullMesh->nFaces();
    if (static_cast<std::size_t>(face_areas.size()) != hull_face_count ||
        static_cast<std::size_t>(face_normals.size()) != hull_face_count) {
        throw std::logic_error("basin areas and face normals do not cover every convex hull face");
    }

    std::vector<std::size_t> stable;
    stable.reserve(hull_face_count);
    for (gcs::Face f : solver_->hullMesh->faces()) {
        if (face_areas[f.getIndex()] > options_.area_eps) {
            stable.push_back(f.getIndex());
        }
    }

    const Eigen::Index k = static_cast<Eigen::Index>(stable.size());
    cache_ = StableFaceSet{};
    cache_.probability = Eigen::VectorXd::Zero(k);
    cache_.face_normal = Eigen::MatrixXd::Zero(k, 3);
    cache_.hull_face_index = Eigen::VectorXi::Zero(k);
    cache_.transformation_matrix = Eigen::MatrixXd::Zero(k, 16);
    cache_.center_of_mass = com_;
    cache_.hull_face_count = static_cast<std::int64_t>(hull_face_count);

    const geometrycentral::Vector3 down = to_geometrycentral(normalized_or_throw(options_.down, "down"));
    for (Eigen::Index i = 0; i < k; ++i) {
        const std::size_t f = stable[static_cast<std::size_t>(i)];
        const geometrycentral::Vector3& n = face_normals[f];

        cache_.probability[i] = static_cast<double>(face_areas[f]) / kSphereArea;
        cache_.face_normal.row(i) = Eigen::RowVector3d(n.x, n.y, n.z);
        cache_.hull_face_index[i] = static_cast<int>(f);

        const Eigen::Matrix4d transform =
            trans_mat_for_orientation(n, down, solver_->hullMesh, solver_->hullGeometry);
        // Copy row by row so the stored layout is row-major regardless of Eigen's
        // column-major internals, matching trans_mat_to_json's M(r, c) ordering.
        for (int r = 0; r < 4; ++r) {
            cache_.transformation_matrix.block(i, r * 4, 1, 4) = transform.row(r);
        }
    }

    computed_ = true;
}

const StableFaceSet& StabilityModel::stable_faces() {
    if (!computed_) {
        compute();
    }
    return cache_;
}

StabilityModel::~StabilityModel() {
    // Forward3DSolver allocates its convex hull with new and declares no destructor, so
    // the bindings own those allocations. With concave_input the hull is distinct from
    // the input mesh; the identity guards keep the shared case from double freeing.
    gcs::ManifoldSurfaceMesh* hull_mesh = solver_ != nullptr ? solver_->hullMesh : nullptr;
    gcs::VertexPositionGeometry* hull_geometry = solver_ != nullptr ? solver_->hullGeometry : nullptr;

    // BoundaryBuilder likewise news up a BoundaryNormal per stable vertex and per
    // boundary crossing without ever freeing them, which leaks megabytes per model on
    // dense meshes. Neighbour lists only alias these pointers, so only the owning
    // containers are collected from, and duplicates are collapsed first to make a
    // double free impossible.
    if (boundary_ != nullptr) {
        std::vector<BoundaryNormal*> allocated;

        // geometry-central's MeshData base exposes size()/operator[] rather than
        // iterators, so walk it by index.
        gcs::VertexData<BoundaryNormal*>& vertex_normals = boundary_->vertex_boundary_normal;
        for (std::size_t i = 0; i < vertex_normals.size(); ++i) {
            BoundaryNormal* boundary_normal = vertex_normals[i];
            if (boundary_normal != nullptr) {
                allocated.push_back(boundary_normal);
            }
        }

        gcs::EdgeData<std::vector<BoundaryNormal*>>& edge_normals = boundary_->edge_boundary_normals;
        for (std::size_t i = 0; i < edge_normals.size(); ++i) {
            for (BoundaryNormal* boundary_normal : edge_normals[i]) {
                if (boundary_normal != nullptr) {
                    allocated.push_back(boundary_normal);
                }
            }
        }

        std::sort(allocated.begin(), allocated.end());
        allocated.erase(std::unique(allocated.begin(), allocated.end()), allocated.end());
        for (BoundaryNormal* boundary_normal : allocated) {
            delete boundary_normal;
        }
    }

    delete boundary_;
    delete solver_;
    if (hull_geometry != nullptr && hull_geometry != input_geometry_) {
        delete hull_geometry;
    }
    if (hull_mesh != nullptr && hull_mesh != input_mesh_) {
        delete hull_mesh;
    }
    delete input_geometry_;
    delete input_mesh_;
}

}  // namespace rrb
