import numpy as np
import open3d as o3d

from reefvision.ransac import required_iterations


def estimate_seabed_plane(mesh, n_points=100_000, distance_threshold=0.02, n_iterations=5000, seed=42, reference_plane=None, search_distance=0.15, max_angle=15):
    """Estimate a seabed plane using surface positions and normals."""
    points, normals = sample_surface_with_normals(mesh, n_points, seed)

    plane, inlier_points, diagnostics = constrained_plane_ransac(points, normals, distance_threshold=distance_threshold, max_angle=max_angle, n_iterations=n_iterations, seed=seed)

    return plane, inlier_points, len(inlier_points) / len(points), diagnostics


def compute_triangle_geometry(mesh):
    """Calculate triangle centroids, unit normals, and surface areas."""
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    a = vertices[triangles[:, 0]]
    b = vertices[triangles[:, 1]]
    c = vertices[triangles[:, 2]]

    centroids = (a + b + c) / 3
    cross_products = np.cross(b - a, c - a)
    lengths = np.linalg.norm(cross_products, axis=1)

    normals = np.zeros_like(cross_products)
    valid = lengths > 1e-12
    normals[valid] = cross_products[valid] / lengths[valid, None]

    areas = 0.5 * lengths

    return centroids, normals, areas


def classify_seabed(mesh, plane, distance_threshold=0.05, normal_angle=30):
    """Identify triangles close to and approximately parallel to the seabed plane."""
    centroids, normals, areas = compute_triangle_geometry(mesh)

    plane_normal = plane[:3]
    plane_offset = plane[3]

    # calculate perpendicular distance to the seabed
    distances = np.abs(centroids @ plane_normal + plane_offset)

    # compare normals independently of their orientation
    alignment = np.clip(np.abs(normals @ plane_normal), 0, 1)
    angles = np.degrees(np.arccos(alignment))

    # classify triangles using both geometric conditions
    seabed_mask = (distances <= distance_threshold) & (angles <= normal_angle) & (areas > 0)

    return {
        "seabed_mask": seabed_mask,
        "distances": distances,
        "angles": angles,
        "areas": areas
    }


def extract_mesh(mesh, triangle_mask):
    """Extract selected triangles while preserving their original geometry."""
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    selected_triangles = triangles[triangle_mask]

    vertex_indices, inverse = np.unique(selected_triangles, return_inverse=True)
    remapped_triangles = inverse.reshape(-1, 3)

    result = o3d.geometry.TriangleMesh()
    result.vertices = o3d.utility.Vector3dVector(vertices[vertex_indices])
    result.triangles = o3d.utility.Vector3iVector(remapped_triangles)

    if mesh.has_vertex_normals():
        normals = np.asarray(mesh.vertex_normals)
        result.vertex_normals = o3d.utility.Vector3dVector(normals[vertex_indices])

    if mesh.has_vertex_colors():
        colors = np.asarray(mesh.vertex_colors)
        result.vertex_colors = o3d.utility.Vector3dVector(colors[vertex_indices])

    result.compute_triangle_normals()

    return result


def segment_seabed(mesh, n_points=100_000, plane_threshold=0.02, removal_threshold=0.05, normal_angle=30, n_iterations=1000, seed=42, reference_plane=None, search_distance=0.15, max_angle=15):
    """Separate seabed geometry using optional reference plane constraints."""
    plane, inlier_points, inlier_ratio, diagnostics = estimate_seabed_plane(mesh, n_points, plane_threshold, n_iterations, seed, reference_plane, search_distance, max_angle)

    classification = classify_seabed(mesh, plane, removal_threshold, normal_angle)

    seabed_mask = classification["seabed_mask"]
    areas = classification["areas"]

    reef = extract_mesh(mesh, ~seabed_mask)
    seabed = extract_mesh(mesh, seabed_mask)

    total_area = areas.sum()
    seabed_area = areas[seabed_mask].sum()
    reef_area = areas[~seabed_mask].sum()

    return {
        "reef": reef,
        "seabed": seabed,
        "plane": plane,
        "inlier_points": inlier_points,
        "inlier_ratio": inlier_ratio,
        "seabed_mask": seabed_mask,
        "total_area": total_area,
        "seabed_area": seabed_area,
        "reef_area": reef_area,
        "seabed_area_pct": 100 * seabed_area / total_area,
        "reef_area_pct": 100 * reef_area / total_area,
        "diagnostics": diagnostics
    }

def constrained_plane_ransac(points, normals, distance_threshold=0.02, max_angle=15, normal_angle=30, lower_percentile=30, n_iterations=5000, seed=42, confidence=0.999):
    """Estimate a seabed plane using normal-aware adaptive RANSAC."""
    rng = np.random.default_rng(seed)

    vertical = np.array([0.0, 0.0, 1.0])

    min_alignment = np.cos(np.radians(max_angle))
    min_normal_alignment = np.cos(np.radians(normal_angle))

    # restrict candidates to the lower portion of the reef
    elevation_threshold = np.percentile(points[:, 2], lower_percentile)
    lower_mask = points[:, 2] <= elevation_threshold

    # retain surfaces potentially consistent with a seabed plane
    vertical_alignment = np.abs(normals @ vertical)
    orientation_threshold = np.cos(np.radians(min(max_angle + normal_angle, 90)))
    orientation_mask = vertical_alignment >= orientation_threshold

    candidate_mask = lower_mask & orientation_mask

    candidates = points[candidate_mask]
    candidate_normals = normals[candidate_mask]

    if len(candidates) < 3:
        raise ValueError("Insufficient seabed candidate points")

    best_plane = None
    best_mask = None
    best_count = 0
    best_rmse = np.inf

    iterations = 0
    valid_samples = 0
    iteration_limit = n_iterations

    while iterations < iteration_limit:
        iterations += 1

        # sample three candidate surface points
        a, b, c = candidates[rng.choice(len(candidates), size=3, replace=False)]

        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)

        if length < 1e-12:
            continue

        normal /= length

        # orient the plane normal upwards
        if np.dot(normal, vertical) < 0:
            normal = -normal

        # reject excessively tilted planes
        if np.dot(normal, vertical) < min_alignment:
            continue

        offset = -np.dot(normal, a)

        valid_samples += 1

        # evaluate both distance and surface normal agreement
        distances = np.abs(candidates @ normal + offset)
        alignment = np.abs(candidate_normals @ normal)

        mask = (distances <= distance_threshold) & (alignment >= min_normal_alignment)

        count = np.count_nonzero(mask)

        if count < 3 or count < best_count:
            continue

        rmse = np.sqrt(np.mean(distances[mask] ** 2))

        # prioritize inlier count, then minimize rmse
        if count > best_count or (count == best_count and rmse < best_rmse):
            best_plane = np.append(normal, offset)
            best_mask = mask
            best_count = count
            best_rmse = rmse

            # adapt the iteration budget to the current inlier ratio
            inlier_ratio = best_count / len(candidates)
            required = required_iterations(inlier_ratio, confidence, sample_size=3)
            iteration_limit = min(iteration_limit, required)

    if best_plane is None:
        raise RuntimeError("Normal-aware RANSAC failed to find a valid seabed plane")

    # refine the best plane using pca
    inliers = candidates[best_mask]
    centroid = inliers.mean(axis=0)
    centered = inliers - centroid

    covariance = centered.T @ centered / len(inliers)
    _, eigenvectors = np.linalg.eigh(covariance)

    normal = eigenvectors[:, 0]

    if np.dot(normal, vertical) < 0:
        normal = -normal

    offset = -np.dot(normal, centroid)

    # verify that the refined plane satisfies the orientation constraint
    if np.dot(normal, vertical) >= min_alignment:
        distances = np.abs(candidates @ normal + offset)
        alignment = np.abs(candidate_normals @ normal)

        mask = (distances <= distance_threshold) & (alignment >= min_normal_alignment)

        count = np.count_nonzero(mask)

        if count >= 3:
            rmse = np.sqrt(np.mean(distances[mask] ** 2))

            if count > best_count or (count == best_count and rmse < best_rmse):
                best_plane = np.append(normal, offset)
                best_mask = mask
                best_count = count
                best_rmse = rmse

    # calculate final plane and surface normal diagnostics
    angle = np.degrees(np.arccos(np.clip(np.dot(best_plane[:3], vertical), -1, 1)))

    inlier_alignment = np.clip(np.abs(candidate_normals[best_mask] @ best_plane[:3]), 0, 1)
    inlier_angles = np.degrees(np.arccos(inlier_alignment))

    diagnostics = {
        "candidate_count": len(candidates),
        "candidate_ratio": float(len(candidates) / len(points)),
        "inlier_count": int(best_count),
        "candidate_inlier_ratio": float(best_count / len(candidates)),
        "iterations": int(iterations),
        "iteration_limit": int(iteration_limit),
        "valid_samples": int(valid_samples),
        "confidence": float(confidence),
        "normal_angle": float(angle),
        "plane_rmse": float(best_rmse),
        "mean_inlier_normal_angle": float(np.mean(inlier_angles)),
        "median_inlier_normal_angle": float(np.median(inlier_angles)),
        "elevation_threshold": float(elevation_threshold),
        "lower_percentile": float(lower_percentile)
    }

    return best_plane, candidates[best_mask], diagnostics

def sample_surface_with_normals(mesh, n_points=100_000, seed=42):
    """Sample surface points and their corresponding triangle normals."""
    rng = np.random.default_rng(seed)

    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    _, normals, areas = compute_triangle_geometry(mesh)

    # sample triangles proportionally to their surface areas
    probabilities = areas / areas.sum()
    indices = rng.choice(len(triangles), size=n_points, p=probabilities)

    selected = triangles[indices]

    a = vertices[selected[:, 0]]
    b = vertices[selected[:, 1]]
    c = vertices[selected[:, 2]]

    # generate uniform barycentric coordinates
    u = np.sqrt(rng.random(n_points))
    v = rng.random(n_points)

    alpha = 1 - u
    beta = u * (1 - v)
    gamma = u * v

    points = alpha[:, None] * a + beta[:, None] * b + gamma[:, None] * c

    return points, normals[indices]

def isolate_reef(mesh):
    """Retain the connected component with the largest surface area."""
    labels, counts, areas = mesh.cluster_connected_triangles()

    labels = np.asarray(labels)
    counts = np.asarray(counts)
    areas = np.asarray(areas)

    largest = np.argmax(areas)

    # separate the main reef from surrounding disconnected geometry
    reef_mask = labels == largest

    reef = extract_mesh(mesh, reef_mask)
    debris = extract_mesh(mesh, ~reef_mask)

    return {
        "reef": reef,
        "debris": debris,
        "component_count": len(areas),
        "reef_area": float(areas[largest]),
        "debris_area": float(areas[~(np.arange(len(areas)) == largest)].sum()),
        "retained_pct": float(100 * areas[largest] / areas.sum())
    }