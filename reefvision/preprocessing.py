import numpy as np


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
