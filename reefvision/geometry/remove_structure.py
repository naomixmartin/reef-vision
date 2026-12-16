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


def select_removal_centers(vertices: np.ndarray, triangles: np.ndarray, n_regions: int = 3, seed: int = 42, min_separation_ratio: float = 0.25) -> np.ndarray:
    """Select spatially separated removal centers on the mesh surface."""
    if n_regions < 1:
        raise ValueError("Number of regions must be positive")

    if not 0 <= min_separation_ratio <= 1:
        raise ValueError("Invalid minimum separation ratio")

    first_center = select_removal_center(vertices, triangles, seed)

    if n_regions == 1:
        return first_center[None, :]

    rng = np.random.default_rng(seed)
    areas = triangle_areas(vertices, triangles)
    probabilities = areas / areas.sum()

    # define minimum separation relative to mesh dimensions
    diagonal = np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0))
    min_separation = min_separation_ratio * diagonal

    centers = [first_center]

    # generate candidate surface locations
    indices = rng.choice(len(triangles), size=10_000, p=probabilities)
    a = vertices[triangles[indices, 0]]
    b = vertices[triangles[indices, 1]]
    c = vertices[triangles[indices, 2]]

    u = rng.random((len(indices), 1))
    v = rng.random((len(indices), 1))

    candidates = (1 - np.sqrt(u)) * a + np.sqrt(u) * (1 - v) * b + np.sqrt(u) * v * c

    # select additional centers that are sufficiently separated
    for _ in range(n_regions - 1):
        distances = np.linalg.norm(candidates[:, None, :] - np.asarray(centers)[None, :, :], axis=2)
        min_distances = distances.min(axis=1)
        valid = np.flatnonzero(min_distances >= min_separation)

        if len(valid) == 0:
            raise ValueError("Unable to find sufficiently separated removal centers")

        index = rng.choice(valid)
        centers.append(candidates[index])

    return np.asarray(centers)


def remove_geometry(vertices: np.ndarray, triangles: np.ndarray, vertex_normals: np.ndarray, fraction: float, center: np.ndarray = None, seed: int = 42) -> dict:
    """Remove geometry around one or more spatial centers."""
    if not 0 <= fraction < 1:
        raise ValueError("Removal fraction must be in [0, 1)")

    if center is None:
        center = select_removal_center(vertices, triangles, seed)

    centers = np.atleast_2d(np.asarray(center, dtype=float))

    if centers.ndim != 2 or centers.shape[1] != 3 or len(centers) == 0 or not np.isfinite(centers).all():
        raise ValueError("Invalid removal centers")

    areas = triangle_areas(vertices, triangles)
    total_area = areas.sum()

    if total_area <= 0:
        raise ValueError("Mesh must have positive surface area")

    # calculate triangle centroids
    centroids = (vertices[triangles[:, 0]] + vertices[triangles[:, 1]] + vertices[triangles[:, 2]]) / 3

    # calculate distance to the nearest removal center
    distances = np.full(len(triangles), np.inf)
    region_indices = np.zeros(len(triangles), dtype=np.int64)

    for i, location in enumerate(centers):
        current_distances = np.linalg.norm(centroids - location, axis=1)
        closer = current_distances < distances
        distances[closer] = current_distances[closer]
        region_indices[closer] = i

    # sort triangles by proximity to any removal center
    order = np.argsort(distances, kind="stable")
    cumulative_area = np.cumsum(areas[order])
    target_area = fraction * total_area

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

    # compact the retained mesh
    retained_indices, inverse = np.unique(retained_triangles, return_inverse=True)
    retained_vertices = vertices[retained_indices]
    retained_normals = vertex_normals[retained_indices]
    retained_triangles = inverse.reshape(-1, 3)

    removed_area = areas[removed_mask].sum()
    retained_area = areas[~removed_mask].sum()
    removal_radius = distances[order[n_remove - 1]] if n_remove > 0 else 0.0

    # calculate removed surface area associated with each center
    region_areas = np.bincount(region_indices[removed_mask], weights=areas[removed_mask], minlength=len(centers))

    return {
        "vertices": retained_vertices,
        "triangles": retained_triangles,
        "vertex_normals": retained_normals,
        "removed_triangles": removed_triangles,
        "removed_mask": removed_mask,
        "retained_indices": retained_indices,
        "center": centers[0],
        "centers": centers,
        "n_regions": len(centers),
        "region_areas": region_areas,
        "region_fractions": region_areas / total_area,
        "radius": removal_radius,
        "original_area": total_area,
        "removed_area": removed_area,
        "retained_area": retained_area,
        "target_fraction": fraction,
        "actual_fraction": removed_area / total_area
    }