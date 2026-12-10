import numpy as np


def triangle_areas(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Calculate the surface area of each mesh triangle."""
    a = vertices[triangles[:, 0]]
    b = vertices[triangles[:, 1]]
    c = vertices[triangles[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def select_removal_center(vertices: np.ndarray, triangles: np.ndarray, seed: int = 42) -> np.ndarray:
    """Select a random surface location weighted by triangle area."""
    rng = np.random.default_rng(seed)
    areas = triangle_areas(vertices, triangles)

    if areas.sum() <= 0:
        raise ValueError("Mesh must have positive surface area")

    index = rng.choice(len(triangles), p=areas / areas.sum())
    a, b, c = vertices[triangles[index]]

    # sample a point uniformly within the selected triangle
    u, v = rng.random(2)
    alpha = 1 - np.sqrt(u)
    beta = np.sqrt(u) * (1 - v)
    gamma = np.sqrt(u) * v

    return alpha * a + beta * b + gamma * c


def remove_geometry(vertices: np.ndarray, triangles: np.ndarray, vertex_normals: np.ndarray, fraction: float, center: np.ndarray = None, seed: int = 42) -> dict:
    """Remove localized geometry according to a target surface area fraction."""
    if not 0 <= fraction < 1:
        raise ValueError("Removal fraction must be in [0, 1)")

    if center is None:
        center = select_removal_center(vertices, triangles, seed)

    center = np.asarray(center, dtype=float)

    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Invalid removal center")

    areas = triangle_areas(vertices, triangles)
    total_area = areas.sum()

    if total_area <= 0:
        raise ValueError("Mesh must have positive surface area")

    # calculate triangle centroid distances from the removal center
    centroids = (vertices[triangles[:, 0]] + vertices[triangles[:, 1]] + vertices[triangles[:, 2]]) / 3
    distances = np.linalg.norm(centroids - center, axis=1)

    # sort triangles by spatial proximity
    order = np.argsort(distances, kind="stable")
    cumulative_area = np.cumsum(areas[order])
    target_area = fraction * total_area

    # find the number of triangles closest to the target removal area
    n_remove = 0

    if fraction > 0:
        index = np.searchsorted(cumulative_area, target_area)
        index = min(index, len(triangles) - 1)
        lower_area = cumulative_area[index - 1] if index > 0 else 0
        upper_area = cumulative_area[index]
        n_remove = index + 1 if abs(upper_area - target_area) < abs(lower_area - target_area) else index

    # identify removed and retained triangles
    removed_mask = np.zeros(len(triangles), dtype=bool)
    removed_mask[order[:n_remove]] = True

    removed_triangles = triangles[removed_mask]
    retained_triangles = triangles[~removed_mask]

    if len(retained_triangles) == 0:
        raise ValueError("Removal eliminated all mesh triangles")

    # compact the mesh and remap retained triangle indices
    retained_indices, inverse = np.unique(retained_triangles, return_inverse=True)
    retained_vertices = vertices[retained_indices]
    retained_normals = vertex_normals[retained_indices]
    retained_triangles = inverse.reshape(-1, 3)

    removed_area = areas[removed_mask].sum()
    retained_area = areas[~removed_mask].sum()
    removal_radius = distances[order[n_remove - 1]] if n_remove > 0 else 0.0

    return {
        "vertices": retained_vertices,
        "triangles": retained_triangles,
        "vertex_normals": retained_normals,
        "removed_triangles": removed_triangles,
        "removed_mask": removed_mask,
        "retained_indices": retained_indices,
        "center": center,
        "radius": removal_radius,
        "original_area": total_area,
        "removed_area": removed_area,
        "retained_area": retained_area,
        "target_fraction": fraction,
        "actual_fraction": removed_area / total_area
    }