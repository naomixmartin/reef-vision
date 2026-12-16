import numpy as np
from scipy.spatial import cKDTree


def compute_pair_features(source_points: np.ndarray, target_points: np.ndarray, source_normals: np.ndarray, target_normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise geometric features using Darboux frames."""

    # calculate relative displacement
    displacement = target_points - source_points
    distances = np.linalg.norm(displacement, axis=1)

    # identify non-coincident points
    valid = distances > 1e-12
    direction = np.zeros_like(displacement, dtype=float)
    direction[valid] = displacement[valid] / distances[valid, None]

    # calculate normal projections
    source_projection = np.sum(source_normals * direction, axis=1)
    target_projection = np.sum(target_normals * direction, axis=1)

    # establish consistent source-target ordering
    swap = np.abs(source_projection) < np.abs(target_projection)
    u = np.where(swap[:, None], target_normals, source_normals)
    nt = np.where(swap[:, None], source_normals, target_normals)
    direction[swap] *= -1

    # construct Darboux frames
    v = np.cross(direction, u)
    lengths = np.linalg.norm(v, axis=1)

    # identify non-degenerate frames
    valid &= lengths > 1e-12
    v[valid] /= lengths[valid, None]
    w = np.cross(u, v)

    # calculate angular features
    alpha = np.sum(v * nt, axis=1)
    phi = np.sum(u * direction, axis=1)
    theta = np.arctan2(np.sum(w * nt, axis=1), np.sum(u * nt, axis=1))

    # enforce numerical bounds
    alpha = np.clip(alpha, -1, 1)
    phi = np.clip(phi, -1, 1)

    # combine pairwise features
    features = np.column_stack((alpha, phi, theta))
    features[~valid] = 0

    return features, valid

def find_neighbors(points: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Find nearest neighbors excluding each query point itself."""
    if not 1 <= k < len(points):
        raise ValueError("Invalid neighborhood size")

    tree = cKDTree(points)
    distances, indices = tree.query(points, k=k + 1, workers=-1)

    # exclude query points
    return distances[:, 1:], indices[:, 1:]

def compute_spfh(points: np.ndarray, normals: np.ndarray, neighbors: np.ndarray, batch_size: int = 5000) -> np.ndarray:
    """Compute simplified point feature histograms."""
    n_points, k = neighbors.shape
    descriptors = np.zeros((n_points, 33))

    for start in range(0, n_points, batch_size):
        end = min(start + batch_size, n_points)
        size = end - start

        # construct query-neighbor pairs
        indices = neighbors[start:end]
        source_points = np.repeat(points[start:end], k, axis=0)
        source_normals = np.repeat(normals[start:end], k, axis=0)
        target_points = points[indices].reshape(-1, 3)
        target_normals = normals[indices].reshape(-1, 3)

        # calculate pairwise geometric features
        features, valid = compute_pair_features(source_points, target_points, source_normals, target_normals)

        # map feature values to histogram bins
        alpha_bins = np.floor(11 * (features[:, 0] + 1) / 2).astype(int)
        phi_bins = np.floor(11 * (features[:, 1] + 1) / 2).astype(int)
        theta_bins = np.floor(11 * (features[:, 2] + np.pi) / (2 * np.pi)).astype(int)

        alpha_bins = np.clip(alpha_bins, 0, 10)
        phi_bins = np.clip(phi_bins, 0, 10)
        theta_bins = np.clip(theta_bins, 0, 10)

        # identify query point associated with each pair
        rows = np.repeat(np.arange(size), k)

        # accumulate histogram counts
        histograms = np.zeros((size, 33))
        np.add.at(histograms, (rows[valid], alpha_bins[valid]), 1)
        np.add.at(histograms, (rows[valid], phi_bins[valid] + 11), 1)
        np.add.at(histograms, (rows[valid], theta_bins[valid] + 22), 1)

        # normalize histograms
        counts = valid.reshape(size, k).sum(axis=1)
        nonempty = counts > 0
        histograms[nonempty] *= 100 / counts[nonempty, None]

        descriptors[start:end] = histograms

    return descriptors

def compute_fpfh(spfh: np.ndarray, distances: np.ndarray, neighbors: np.ndarray, batch_size: int = 5000, distance_power: float = 2.0) -> np.ndarray:
    """Compute fast point feature histograms using weighted SPFH descriptors."""
    if distance_power <= 0:
        raise ValueError("Distance power must be positive")

    n_points, k = neighbors.shape
    descriptors = np.zeros_like(spfh)

    # identify nonempty SPFH descriptors
    nonempty = spfh.sum(axis=1) > 0

    for start in range(0, n_points, batch_size):
        end = min(start + batch_size, n_points)

        # retrieve neighboring descriptors and distances
        indices = neighbors[start:end]
        neighbor_spfh = spfh[indices]
        neighbor_distances = distances[start:end]

        # identify valid neighbors
        valid = (neighbor_distances > 1e-12) & nonempty[indices]

        # calculate distance-based weights
        weights = np.divide(1.0, neighbor_distances ** distance_power, out=np.zeros_like(neighbor_distances), where=valid)

        # normalize weights
        totals = weights.sum(axis=1, keepdims=True)
        weights = np.divide(weights, totals, out=np.zeros_like(weights), where=totals > 0)

        # aggregate neighboring descriptors
        weighted_spfh = np.sum(weights[:, :, None] * neighbor_spfh, axis=1)

        # combine query and neighboring descriptors
        descriptors[start:end] = spfh[start:end] + weighted_spfh

    return descriptors

def extract_fpfh(points: np.ndarray, normals: np.ndarray, k: int = 200, batch_size: int = 5000, distance_power: float = 2.0) -> np.ndarray:
    """Extract FPFH descriptors from a point cloud."""
    distances, neighbors = find_neighbors(points, k)
    spfh = compute_spfh(points, normals, neighbors, batch_size)
    fpfh = compute_fpfh(spfh, distances, neighbors, batch_size, distance_power)

    return fpfh
