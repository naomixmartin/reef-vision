import numpy as np


def estimate_rigid_transform(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the optimal rigid transformation between corresponding 3D points."""

    if source.shape != target.shape:
        raise ValueError("Source and target shapes must match")

    if source.ndim != 2 or source.shape[1] != 3 or len(source) < 3:
        raise ValueError("At least three corresponding 3D points are required")

    # calculate centroids
    source_centroid = source.mean(axis=0)
    target_centroid = target.mean(axis=0)

    # center point clouds
    source_centered = source - source_centroid
    target_centered = target - target_centroid

    # reject degenerate configurations
    if np.linalg.matrix_rank(source_centered) < 2 or np.linalg.matrix_rank(target_centered) < 2:
        raise ValueError("Degenerate point configuration")

    # calculate cross-covariance matrix and perform svd
    H = source_centered.T @ target_centered
    U, _, Vt = np.linalg.svd(H)

    # estimate rotation
    R = Vt.T @ U.T

    # prevent reflections
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # estimate translation
    t = target_centroid - R @ source_centroid

    return R, t


def transform_points(points: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Apply a rigid transformation to a point cloud."""
    return points @ R.T + t