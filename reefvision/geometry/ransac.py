import numpy as np
from reefvision.geometry.registration import estimate_rigid_transform, transform_points


def check_sample(source: np.ndarray, target: np.ndarray, edge_ratio: float = 0.9, min_quality: float = 0.01) -> bool:
    """Check geometric consistency and reject degenerate samples."""

    # calculate triangle edge lengths
    i, j = np.triu_indices(3, k=1)
    source_edges = np.linalg.norm(source[i] - source[j], axis=1)
    target_edges = np.linalg.norm(target[i] - target[j], axis=1)

    # reject repeated points
    if np.any(source_edges < 1e-12) or np.any(target_edges < 1e-12):
        return False

    # check edge length preservation
    ratios = np.minimum(source_edges, target_edges) / np.maximum(source_edges, target_edges)

    if np.any(ratios < edge_ratio):
        return False

    # reject nearly collinear triangles
    source_area = np.linalg.norm(np.cross(source[1] - source[0], source[2] - source[0]))
    target_area = np.linalg.norm(np.cross(target[1] - target[0], target[2] - target[0]))

    source_quality = source_area / np.max(source_edges) ** 2
    target_quality = target_area / np.max(target_edges) ** 2

    return min(source_quality, target_quality) >= min_quality


def required_iterations(inlier_ratio: float, confidence: float, sample_size: int = 3) -> float:
    """Estimate the number of iterations required for a desired confidence."""

    probability = inlier_ratio ** sample_size

    if probability >= 1:
        return 1

    if probability <= 0:
        return np.inf

    return np.ceil(np.log1p(-confidence) / np.log1p(-probability))


def evaluate_transform(source: np.ndarray, target: np.ndarray, R: np.ndarray, t: np.ndarray, threshold: float) -> tuple[np.ndarray, float]:
    """Identify inliers and calculate their registration RMSE."""

    transformed = transform_points(source, R, t)
    errors = np.linalg.norm(transformed - target, axis=1)
    inliers = errors <= threshold
    rmse = np.sqrt(np.mean(errors[inliers] ** 2)) if np.any(inliers) else np.inf

    return inliers, rmse


def ransac_registration(source: np.ndarray, target: np.ndarray, threshold: float = 0.05, max_iterations: int = 100_000, confidence: float = 0.999, edge_ratio: float = 0.9, seed: int = 42) -> dict:
    """Estimate a rigid transformation from noisy correspondences using RANSAC."""

    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source) < 3:
        raise ValueError("At least three corresponding 3D points are required")

    if threshold <= 0 or max_iterations < 1 or not 0 < confidence < 1 or not 0 < edge_ratio <= 1:
        raise ValueError("Invalid RANSAC parameters")

    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("Correspondences must be finite")

    rng = np.random.default_rng(seed)
    n_points = len(source)

    best_R, best_t = None, None
    best_inliers = np.zeros(n_points, dtype=bool)
    best_count = 0
    best_rmse = np.inf

    iteration = 0
    valid_samples = 0
    iteration_limit = max_iterations

    while iteration < iteration_limit:
        iteration += 1

        # randomly sample three correspondences
        indices = rng.choice(n_points, size=3, replace=False)
        source_sample = source[indices]
        target_sample = target[indices]

        # reject inconsistent or degenerate samples
        if not check_sample(source_sample, target_sample, edge_ratio):
            continue

        # estimate candidate transformation
        try:
            R, t = estimate_rigid_transform(source_sample, target_sample)
        except ValueError:
            continue

        valid_samples += 1

        # evaluate candidate transformation
        inliers, rmse = evaluate_transform(source, target, R, t, threshold)
        count = np.count_nonzero(inliers)

        # retain strongest consensus, using rmse to break ties
        if count >= 3 and (count > best_count or (count == best_count and rmse < best_rmse)):
            best_R, best_t = R, t
            best_inliers = inliers
            best_count = count
            best_rmse = rmse

            # update adaptive stopping criterion
            required = required_iterations(count / n_points, confidence)
            iteration_limit = min(iteration_limit, required)

    if best_R is None:
        return {"R": np.eye(3), "t": np.zeros(3), "inliers": best_inliers, "inlier_count": 0, "inlier_ratio": 0.0, "rmse": np.inf, "iterations": iteration, "valid_samples": valid_samples, "success": False}

    # refine transformation using all best inliers
    try:
        R, t = estimate_rigid_transform(source[best_inliers], target[best_inliers])
        inliers, rmse = evaluate_transform(source, target, R, t, threshold)
        count = np.count_nonzero(inliers)

        # retain refinement only if consensus improves
        if count > best_count or (count == best_count and rmse <= best_rmse):
            best_R, best_t = R, t
            best_inliers = inliers
            best_count = count
            best_rmse = rmse

    except ValueError:
        pass

    return {
        "success": True,
        "R": best_R,
        "t": best_t,
        "inliers": best_inliers,
        "inlier_count": best_count,
        "inlier_ratio": best_count / n_points,
        "rmse": best_rmse,
        "iterations": iteration,
        "valid_samples": valid_samples
    }