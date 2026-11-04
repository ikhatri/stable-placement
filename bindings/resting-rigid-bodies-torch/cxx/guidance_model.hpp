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
    void compute_stable_faces();

    void evaluate(const Eigen::MatrixXd& poses_flat,
                  double beta,
                  Eigen::VectorXd* scores,
                  Eigen::MatrixXd* grad_poses,
                  Eigen::MatrixXd* grad_normals) const;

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
