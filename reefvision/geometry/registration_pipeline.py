from time import perf_counter
import numpy as np

from reefvision.geometry.preprocessing import preprocess_mesh
from reefvision.geometry.features import extract_fpfh
from reefvision.geometry.matching import match_features
from reefvision.geometry.ransac import ransac_registration
from reefvision.geometry.icp import icp_registration
from reefvision.geometry.registration import transform_points


# preprocessing parameters
N_POINTS = 500_000
SEED = 42
COARSE_VOXEL = 0.05
COARSE_NORMAL_K = 30
FINE_VOXEL = 0.005
FINE_NORMAL_K = 10

# feature parameters
FEATURE_K = 200
DISTANCE_POWER = 2.0

# ransac parameters
RANSAC_THRESHOLD = 0.05
RANSAC_CONFIDENCE = 0.999
RANSAC_ITERATIONS = 100_000
RANSAC_EDGE_RATIO = 0.9

# icp parameters
ICP_DISTANCE = 0.03
ICP_NORMAL_ANGLE = 45
ICP_ITERATIONS = 50
ROTATION_TOLERANCE = 1e-6
TRANSLATION_TOLERANCE = 1e-6


def prepare_mesh(mesh, seed=SEED):
    """Prepare coarse and fine point clouds and registration descriptors."""
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    normals = np.asarray(mesh.vertex_normals)

    start = perf_counter()

    coarse = preprocess_mesh(vertices, triangles, normals, N_POINTS, COARSE_VOXEL, COARSE_NORMAL_K, seed)
    fine = preprocess_mesh(vertices, triangles, normals, N_POINTS, FINE_VOXEL, FINE_NORMAL_K, seed)

    preprocessing_time = perf_counter() - start

    start = perf_counter()
    features = extract_fpfh(coarse["points"], coarse["normals"], k=FEATURE_K, distance_power=DISTANCE_POWER)
    extraction_time = perf_counter() - start

    return {
        "coarse": coarse,
        "fine": fine,
        "features": features,
        "preprocessing_time": preprocessing_time,
        "extraction_time": extraction_time
    }


def make_transform(R, t):
    """Construct a homogeneous rigid transformation matrix."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def register_clouds(source, target):
    """Register prepared point clouds using FPFH, RANSAC and ICP."""
    start = perf_counter()

    # establish coarse feature correspondences
    _, indices = match_features(source["features"], target["features"])
    matched_target = target["coarse"]["points"][indices[:, 0]]

    matching_time = perf_counter() - start

    # estimate the initial rigid transformation
    start = perf_counter()
    ransac = ransac_registration(source["coarse"]["points"], matched_target, threshold=RANSAC_THRESHOLD, max_iterations=RANSAC_ITERATIONS, confidence=RANSAC_CONFIDENCE, edge_ratio=RANSAC_EDGE_RATIO, seed=SEED)
    ransac_time = perf_counter() - start

    # refine the transformation using fine point clouds
    source_fine = source["fine"]
    target_fine = target["fine"]

    start = perf_counter()
    icp = icp_registration(source_fine["points"], target_fine["points"], R_init=ransac["R"], t_init=ransac["t"], source_normals=source_fine["normals"], target_normals=target_fine["normals"], method="point_to_plane", max_distance=ICP_DISTANCE, max_normal_angle=ICP_NORMAL_ANGLE, max_iterations=ICP_ITERATIONS, rotation_tolerance=ROTATION_TOLERANCE, translation_tolerance=TRANSLATION_TOLERANCE)
    icp_time = perf_counter() - start

    R = icp["R"]
    t = icp["t"]

    # verify the final rigid transformation
    if not np.isfinite(R).all() or not np.isfinite(t).all():
        raise RuntimeError("Registration produced a nonfinite transformation")

    if not np.allclose(R.T @ R, np.eye(3), atol=1e-6):
        raise RuntimeError("Invalid rotation matrix")

    if not np.isclose(np.linalg.det(R), 1, atol=1e-6):
        raise RuntimeError("Invalid rotation determinant")

    return {
        "R": R,
        "t": t,
        "T": make_transform(R, t),
        "T_ransac": make_transform(ransac["R"], ransac["t"]),
        "ransac": ransac,
        "icp": icp,
        "matching_time": matching_time,
        "ransac_time": ransac_time,
        "icp_time": icp_time
    }


def transform_cloud(cloud, R, t):
    """Apply a rigid transformation to a processed point cloud."""
    transformed = cloud.copy()

    transformed["points"] = transform_points(cloud["points"], R, t)
    transformed["normals"] = cloud["normals"] @ R.T

    return transformed

def segment_registered_mesh(mesh, removal_threshold=0.08, normal_angle=45, max_angle=15, n_iterations=5000):
    """Segment the seabed and isolate the main reef in the registered frame."""
    from reefvision.geometry.seabed_segmentation import segment_seabed, isolate_reef

    segmentation = segment_seabed(mesh, removal_threshold=removal_threshold, normal_angle=normal_angle, max_angle=max_angle, n_iterations=n_iterations)
    isolation = isolate_reef(segmentation["reef"])
    return segmentation, isolation
