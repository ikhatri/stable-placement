#pragma once

#include <Eigen/Core>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace geometrycentral {
namespace surface {
class ManifoldSurfaceMesh;
class VertexPositionGeometry;
}  // namespace surface
}  // namespace geometrycentral

class Forward3DSolver;
class BoundaryBuilder;

namespace rrb {

/// Mesh preparation options for building a `StabilityModel`.
///
/// The defaults reproduce `drop_probs --probs` exactly: the mesh is oriented,
/// triangulated, centred and normalised, and the centre of mass is estimated from the
/// mesh assuming uniform density.
struct Options {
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
    /// Gravity direction. Affects only the returned transformation matrices, never the
    /// probabilities, which depend purely on the hull geometry and centre of mass.
    Eigen::Vector3d down = Eigen::Vector3d(0.0, -1.0, 0.0);
    /// Drop hull faces whose Gauss-map basin area is not above this threshold. The C++
    /// command line tool compares against zero, which is also the default here.
    double area_eps = 0.0;
};

/// The stable convex-hull faces of a shape together with their resting probabilities.
///
/// Probabilities are the Morse-Smale complex cell areas on the Gauss map divided by
/// 4*pi, so they sum to one up to numerical error.
struct StableFaceSet {
    /// (K,) probability mass resting on each stable face.
    Eigen::VectorXd probability;
    /// (K,3) outward-facing convex-hull face normals.
    Eigen::MatrixXd face_normal;
    /// (K,) index of each face within the convex hull mesh.
    Eigen::VectorXi hull_face_index;
    /// (K,16) row-major 4x4 matrices aligning each face normal with `Options::down`
    /// and seating the shape on the ground plane at height 0.
    Eigen::MatrixXd transformation_matrix;
    /// (3,) centre of mass actually used, in the (possibly normalised) mesh frame.
    Eigen::Vector3d center_of_mass = Eigen::Vector3d::Zero();
    /// Total number of faces in the convex hull, including unstable ones.
    std::int64_t hull_face_count = 0;
};

/// Resting-stability model for one shape.
///
/// Constructing a model runs the convex hull construction, the precomputes and the
/// boundary walk, which is the expensive part; `stable_faces()` then reads off the
/// per-face basin areas. Build one model per shape and reuse it rather than rebuilding
/// per policy step.
///
/// Instances are neither copyable nor movable; the factories hand out owning pointers.
class StabilityModel {
  public:
    /// Load a triangle mesh from disk (OBJ, OFF, PLY, ...) via geometry-central.
    static std::unique_ptr<StabilityModel> from_mesh_file(const std::string& path, const Options& options);

    /// Build a closed polyhedron from a vertex array (N,3) and a face array (F,3).
    ///
    /// Faces must reference vertices by row index in `vertices` and must form a closed
    /// manifold, otherwise geometry-central raises.
    static std::unique_ptr<StabilityModel> from_triangle_mesh(const Eigen::MatrixXd& vertices,
                                                              const Eigen::MatrixXi& faces,
                                                              const Options& options);

    StabilityModel(const StabilityModel&) = delete;
    StabilityModel& operator=(const StabilityModel&) = delete;
    StabilityModel(StabilityModel&&) = delete;
    StabilityModel& operator=(StabilityModel&&) = delete;
    ~StabilityModel();

    /// The stable faces and their probabilities, computed on first call and cached.
    const StableFaceSet& stable_faces();

  private:
    StabilityModel() = default;

    void load_from_file(const std::string& path);
    void load_from_arrays(const Eigen::MatrixXd& vertices, const Eigen::MatrixXi& faces);
    void finalize();
    void compute();

    geometrycentral::surface::ManifoldSurfaceMesh* input_mesh_ = nullptr;
    geometrycentral::surface::VertexPositionGeometry* input_geometry_ = nullptr;
    Forward3DSolver* solver_ = nullptr;
    BoundaryBuilder* boundary_ = nullptr;
    Options options_;
    Eigen::Vector3d com_ = Eigen::Vector3d::Zero();
    bool finalized_ = false;
    bool computed_ = false;
    StableFaceSet cache_;
};

}  // namespace rrb
