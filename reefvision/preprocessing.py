import numpy as np
from scipy.spatial import cKDTree


def sample_surface(vertices: np.ndarray, triangles: np.ndarray,
                   n_points: int, seed: int = 42) -> np.ndarray:
    """Sample points uniformly across a triangular mesh surface."""
    rng = np.random.default_rng(seed)

    # calculate triangle areas
    a = vertices[triangles[:, 0]]
    b = vertices[triangles[:, 1]]
    c = vertices[triangles[:, 2]]

    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    probabilities = areas / areas.sum()

    # sample triangles proportional to their areas
    indices = rng.choice(len(triangles), size=n_points, p=probabilities)

    a = a[indices]
    b = b[indices]
    c = c[indices]

    # generate uniform barycentric coordinates
    u = rng.random((n_points, 1))
    v = rng.random((n_points, 1))

    alpha = 1 - np.sqrt(u)
    beta = np.sqrt(u) * (1 - v)
    gamma = np.sqrt(u) * v

    return alpha * a + beta * b + gamma * c


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """Downsample a point cloud using voxel centroids."""
    if voxel_size <= 0:
        raise ValueError("Voxel size must be positive")

    if len(points) == 0:
        return points.copy()

    # assign points to voxels
    voxel_indices = np.floor(points / voxel_size).astype(np.int64)

    # identify occupied voxels
    _, inverse, counts = np.unique(voxel_indices, axis=0, return_inverse=True, return_counts=True)

    # accumulate point coordinates
    centroids = np.zeros((len(counts), 3))
    np.add.at(centroids, inverse, points)

    # calculate voxel centroids
    centroids /= counts[:, None]

    return centroids


def estimate_normals(points: np.ndarray, k: int = 30,
                     batch_size: int = 10_000) -> tuple[np.ndarray, np.ndarray]:
    """Estimate surface normals and surface variation using local PCA."""
    if not 3 <= k <= len(points):
        raise ValueError("Invalid neighborhood size")

    tree = cKDTree(points)
    normals = np.empty_like(points, dtype=float)
    variation = np.empty(len(points))

    for start in range(0, len(points), batch_size):
        end = min(start + batch_size, len(points))

        # find neighboring points
        _, indices = tree.query(points[start:end], k=k, workers=-1)
        neighbors = points[indices]

        # center neighborhoods
        centered = neighbors - neighbors.mean(axis=1, keepdims=True)

        # calculate covariance matrices
        covariance = centered.transpose(0, 2, 1) @ centered / k

        # perform eigendecomposition
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        eigenvalues = np.maximum(eigenvalues, 0)

        # extract smallest eigenvectors
        normals[start:end] = eigenvectors[:, :, 0]

        # calculate local surface variation
        total = eigenvalues.sum(axis=1)
        variation[start:end] = np.divide(eigenvalues[:, 0], total, out=np.zeros_like(total), where=total > 0)

    return normals, variation

def orient_normals(points: np.ndarray, normals: np.ndarray, vertices: np.ndarray, vertex_normals: np.ndarray) -> np.ndarray:
    """Orient PCA normals using nearest valid mesh vertex normals."""
    tree = cKDTree(vertices)
    _, indices = tree.query(points, workers=-1)
    reference = vertex_normals[indices].copy()

    # identify invalid reference normals
    invalid = ~np.isfinite(reference).all(axis=1) | (np.linalg.norm(reference, axis=1) <= 1e-12)

    # find nearest valid references for affected points
    if np.any(invalid):
        valid = np.isfinite(vertex_normals).all(axis=1) & (np.linalg.norm(vertex_normals, axis=1) > 1e-12)
        if not np.any(valid):
            raise ValueError("No valid reference normals")

        valid_tree = cKDTree(vertices[valid])
        _, indices = valid_tree.query(points[invalid], workers=-1)
        reference[invalid] = vertex_normals[valid][indices]

    # flip opposing normals
    oriented = normals.copy()
    oriented[np.sum(normals * reference, axis=1) < 0] *= -1

    return oriented

def preprocess_mesh(vertices: np.ndarray, triangles: np.ndarray,
                    vertex_normals: np.ndarray, n_points: int = 500_000,
                    voxel_size: float = 0.005, k: int = 10, seed: int = 42) -> dict:
    """Convert a triangle mesh into a processed point cloud."""

    # sample mesh surface
    points = sample_surface(vertices, triangles, n_points, seed)

    # downsample point cloud
    points = voxel_downsample(points, voxel_size)

    # estimate normals and surface variation
    normals, variation = estimate_normals(points, k)

    # correct normal orientations
    normals = orient_normals(points, normals, vertices, vertex_normals)

    # validate processed point cloud
    assert points.shape == normals.shape
    assert variation.shape == (len(points),)
    assert np.isfinite(points).all()
    assert np.isfinite(normals).all()
    assert np.isfinite(variation).all()
    assert np.allclose(np.linalg.norm(normals, axis=1), 1)

    return {
        "points": points,
        "normals": normals,
        "variation": variation,
    }