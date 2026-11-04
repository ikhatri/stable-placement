#include "guidance_model.hpp"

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

namespace rrb_torch {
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

/// One coplanar cluster of stable hull triangles under construction.
struct CoplanarCluster {
    Eigen::Vector3d weighted_normal_sum = Eigen::Vector3d::Zero();
    double probability = 0.0;
};

}  // namespace

std::unique_ptr<GuidanceModel> GuidanceModel::from_mesh_file(const std::string& path,
                                                             const GuidanceOptions& options) {
    std::unique_ptr<GuidanceModel> model(new GuidanceModel());
    model->options_ = options;
    model->unit_down_ = normalized_or_throw(options.down, "down");
    model->load_from_file(path);
    model->finalize();
    return model;
}

std::unique_ptr<GuidanceModel> GuidanceModel::from_triangle_mesh(const Eigen::MatrixXd& vertices,
                                                                 const Eigen::MatrixXi& faces,
                                                                 const GuidanceOptions& options) {
    std::unique_ptr<GuidanceModel> model(new GuidanceModel());
    model->options_ = options;
    model->unit_down_ = normalized_or_throw(options.down, "down");
    model->load_from_arrays(vertices, faces);
    model->finalize();
    return model;
}

void GuidanceModel::load_from_file(const std::string& path) {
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

void GuidanceModel::load_from_arrays(const Eigen::MatrixXd& vertices, const Eigen::MatrixXi& faces) {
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

void GuidanceModel::finalize() {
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

    compute_stable_faces();
}

void GuidanceModel::compute_stable_faces() {
    const auto face_areas = boundary_->face_region_area.toVector();

    solver_->hullGeometry->requireFaceNormals();
    const auto face_normals = solver_->hullGeometry->faceNormals.toVector();
    solver_->hullGeometry->unrequireFaceNormals();

    const std::size_t hull_face_count = solver_->hullMesh->nFaces();
    if (static_cast<std::size_t>(face_areas.size()) != hull_face_count ||
        static_cast<std::size_t>(face_normals.size()) != hull_face_count) {
        throw std::logic_error("basin areas and face normals do not cover every convex hull face");
    }

    hull_face_count_ = static_cast<std::int64_t>(hull_face_count);

    // Per stable hull triangle: probability and outward unit normal.
    std::vector<double> triangle_probability;
    std::vector<Eigen::Vector3d> triangle_normal;
    for (gcs::Face f : solver_->hullMesh->faces()) {
        if (face_areas[f.getIndex()] > options_.area_eps) {
            const geometrycentral::Vector3& n = face_normals[f.getIndex()];
            triangle_probability.push_back(static_cast<double>(face_areas[f.getIndex()]) / kSphereArea);
            triangle_normal.emplace_back(n.x, n.y, n.z);
        }
    }

    // Optionally merge coplanar triangles (Qhull splits planar polygon faces) into
    // single clusters by summing their probabilities and averaging their normals. The
    // vMF mixture score is invariant under this merge; it just shrinks K and makes the
    // reported per-surface probabilities exact.
    std::vector<CoplanarCluster> clusters;
    clusters.reserve(triangle_probability.size());
    for (std::size_t i = 0; i < triangle_probability.size(); ++i) {
        const Eigen::Vector3d& normal = triangle_normal[i];
        bool merged = false;
        if (options_.merge_coplanar) {
            for (CoplanarCluster& cluster : clusters) {
                const Eigen::Vector3d mean =
                    cluster.weighted_normal_sum / cluster.weighted_normal_sum.norm();
                if (normal.dot(mean) >= 1.0 - options_.coplanar_tol) {
                    cluster.weighted_normal_sum += cluster.probability * normal;
                    cluster.probability += triangle_probability[i];
                    merged = true;
                    break;
                }
            }
        }
        if (!merged) {
            CoplanarCluster fresh;
            fresh.weighted_normal_sum = triangle_probability[i] * normal;
            fresh.probability = triangle_probability[i];
            clusters.push_back(std::move(fresh));
        }
    }

    const Eigen::Index k = static_cast<Eigen::Index>(clusters.size());
    probability_ = Eigen::VectorXd::Zero(k);
    face_normal_ = Eigen::MatrixXd::Zero(k, 3);
    transformation_matrix_ = Eigen::MatrixXd::Zero(k, 16);

    const geometrycentral::Vector3 down = to_geometrycentral(unit_down_);
    for (Eigen::Index i = 0; i < k; ++i) {
        const Eigen::Vector3d normal = clusters[static_cast<std::size_t>(i)].weighted_normal_sum.normalized();
        probability_[i] = clusters[static_cast<std::size_t>(i)].probability;
        face_normal_.row(i) = normal.transpose();

        const Eigen::Matrix4d transform =
            trans_mat_for_orientation(to_geometrycentral(normal), down, solver_->hullMesh, solver_->hullGeometry);
        // Copy row by row so the stored layout is row-major regardless of Eigen's
        // column-major internals, matching trans_mat_to_json's M(r, c) ordering.
        for (int r = 0; r < 4; ++r) {
            transformation_matrix_.block(i, r * 4, 1, 4) = transform.row(r);
        }
    }
}

void GuidanceModel::evaluate(const Eigen::MatrixXd& poses_flat,
                             double beta,
                             Eigen::VectorXd* scores,
                             Eigen::MatrixXd* grad_poses,
                             Eigen::MatrixXd* grad_normals) const {
    if (poses_flat.cols() != 16) {
        throw std::invalid_argument("poses must have shape (B, 16) row-major 4x4 matrices");
    }
    if (!std::isfinite(beta) || beta <= 0.0) {
        throw std::invalid_argument("beta must be a positive, finite concentration parameter");
    }
    if (!poses_flat.allFinite()) {
        throw std::invalid_argument("poses must be finite");
    }

    const Eigen::Index batch = poses_flat.rows();
    const Eigen::Index num_faces = probability_.rows();
    if (num_faces == 0) {
        throw std::logic_error("this shape has no stable faces to guide toward");
    }

    if (scores != nullptr) {
        scores->resize(batch);
    }
    if (grad_poses != nullptr) {
        grad_poses->setZero(batch, 16);
    }
    if (grad_normals != nullptr) {
        grad_normals->setZero(batch, 3);
    }

    // log p_k is constant across the batch, so hoist it.
    Eigen::VectorXd log_prob(num_faces);
    for (Eigen::Index k = 0; k < num_faces; ++k) {
        log_prob[k] = std::log(probability_[k]);
    }

    for (Eigen::Index b = 0; b < batch; ++b) {
        // Row-major rotation block: R(r, c) = poses_flat(b, 4r + c).
        Eigen::Matrix3d rotation;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                rotation(r, c) = poses_flat(b, 4 * r + c);
            }
        }

        const Eigen::Vector3d u = rotation.transpose() * unit_down_;
        const double u_norm = u.norm();
        if (!std::isfinite(u_norm) || u_norm <= 0.0) {
            throw std::invalid_argument("the rotation block of a pose maps the down direction to zero");
        }
        const Eigen::Vector3d n = u / u_norm;

        Eigen::VectorXd z(num_faces);
        for (Eigen::Index k = 0; k < num_faces; ++k) {
            z[k] = log_prob[k] + beta * n.dot(face_normal_.row(k).transpose());
        }
        const double m = z.maxCoeff();

        // Log-sum-exp and the softmax responsibilities share exp(z - m).
        Eigen::VectorXd respons = (z.array() - m).exp();
        const double respons_sum = respons.sum();
        if (scores != nullptr) {
            (*scores)[b] = m + std::log(respons_sum);
        }
        if (grad_normals != nullptr || grad_poses != nullptr) {
            respons /= respons_sum;

            // dS/dn = beta * sum_k w_k n_k.
            Eigen::Vector3d grad_n = Eigen::Vector3d::Zero();
            for (Eigen::Index k = 0; k < num_faces; ++k) {
                grad_n += respons[k] * face_normal_.row(k).transpose();
            }
            grad_n *= beta;
            if (grad_normals != nullptr) {
                grad_normals->row(b) = grad_n.transpose();
            }

            // Backpropagate the normalization n = u / ||u||: project dS/dn onto the
            // tangent space of S^2 at n and rescale by 1 / ||u||.
            const Eigen::Vector3d grad_u = (grad_n - grad_n.dot(n) * n) / u_norm;

            // u = R^T down, so dS/dR(r, c) = down(r) * grad_u(c); written into the
            // upper-left 3x3 block of the 4x4 pose gradient (last row/column stay 0).
            if (grad_poses != nullptr) {
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        (*grad_poses)(b, 4 * r + c) = unit_down_(r) * grad_u(c);
                    }
                }
            }
        }
    }
}

ScoreAndGrad GuidanceModel::evaluate_vmf_mixture(const Eigen::MatrixXd& poses_flat, double beta) const {
    ScoreAndGrad result;
    evaluate(poses_flat, beta, &result.scores, &result.grad_poses, &result.grad_normals);
    return result;
}

Eigen::VectorXd GuidanceModel::forward_vmf_mixture(const Eigen::MatrixXd& poses_flat, double beta) const {
    Eigen::VectorXd scores;
    evaluate(poses_flat, beta, &scores, nullptr, nullptr);
    return scores;
}

Eigen::MatrixXd GuidanceModel::backward_vmf_mixture(const Eigen::MatrixXd& poses_flat,
                                                    const Eigen::VectorXd& grad_output,
                                                    double beta) const {
    if (grad_output.size() != poses_flat.rows()) {
        throw std::invalid_argument("grad_output must have one entry per pose");
    }
    Eigen::MatrixXd grad_poses;
    evaluate(poses_flat, beta, nullptr, &grad_poses, nullptr);
    for (Eigen::Index b = 0; b < grad_poses.rows(); ++b) {
        grad_poses.row(b) *= grad_output[b];
    }
    return grad_poses;
}

GuidanceModel::~GuidanceModel() {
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

}  // namespace rrb_torch
