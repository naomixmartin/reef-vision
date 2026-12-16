import numpy as np
import open3d as o3d

from reefvision.geometry.preprocessing import sample_surface
from reefvision.geometry.remove_structure import triangle_areas


def surface_area(mesh):
    """Calculate the total surface area of a triangular mesh."""
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    return triangle_areas(vertices, triangles).sum()


def create_scene(mesh):
    """Construct an accelerated triangular mesh query scene."""
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    return scene


def query_surface(points, scene, batch_size=100_000):
    """Find the closest surface points and corresponding triangle normals."""
    closest = np.empty_like(points)
    normals = np.empty_like(points)

    for start in range(0, len(points), batch_size):
        end = min(start + batch_size, len(points))
        queries = o3d.core.Tensor(points[start:end], dtype=o3d.core.Dtype.Float32)
        result = scene.compute_closest_points(queries)

        closest[start:end] = result["points"].numpy()
        normals[start:end] = result["primitive_normals"].numpy()

    distances = np.linalg.norm(closest - points, axis=1)

    return closest, normals, distances


def compare_surfaces(source, target, n_points=500_000, seed=42):
    """Calculate distances and directional displacement between two surfaces."""
    vertices = np.asarray(source.vertices)
    triangles = np.asarray(source.triangles)

    # sample uniformly with respect to surface area
    points = sample_surface(vertices, triangles, n_points, seed)

    source_scene = create_scene(source)
    target_scene = create_scene(target)

    # retrieve normals from the original triangular surface
    _, source_normals, _ = query_surface(points, source_scene)

    # find closest locations on the target surface
    closest, target_normals, distances = query_surface(points, target_scene)

    displacement = closest - points
    signed_displacement = np.sum(displacement * source_normals, axis=1)
    normal_agreement = np.sum(source_normals * target_normals, axis=1)

    return {
        "points": points,
        "closest": closest,
        "distances": distances,
        "signed_displacement": signed_displacement,
        "normal_agreement": normal_agreement,
        "surface_area": surface_area(source)
    }


def distance_statistics(distances):
    """Summarize surface distance measurements."""
    return {
        "mean": float(np.mean(distances)),
        "median": float(np.median(distances)),
        "std": float(np.std(distances)),
        "rmse": float(np.sqrt(np.mean(distances ** 2))),
        "p95": float(np.percentile(distances, 95)),
        "max": float(np.max(distances))
    }


def quantify_change(forward, backward, threshold=0.02):
    """Estimate the amount of unmatched surface geometry in both directions."""
    if threshold <= 0:
        raise ValueError("Threshold must be positive")

    area_before = forward["surface_area"]
    area_after = backward["surface_area"]

    # identify surfaces without a nearby counterpart
    unmatched_before = forward["distances"] > threshold
    unmatched_after = backward["distances"] > threshold

    unmatched_before_area = area_before * unmatched_before.mean()
    unmatched_after_area = area_after * unmatched_after.mean()

    return {
        "area_before": float(area_before),
        "area_after": float(area_after),
        "net_area_change": float(area_after - area_before),
        "net_area_change_pct": float(100 * (area_after - area_before) / area_before),
        "unmatched_before_area": float(unmatched_before_area),
        "unmatched_after_area": float(unmatched_after_area),
        "unmatched_before_pct": float(100 * unmatched_before.mean()),
        "unmatched_after_pct": float(100 * unmatched_after.mean()),
        "threshold": threshold,
        "forward_distances": distance_statistics(forward["distances"]),
        "backward_distances": distance_statistics(backward["distances"])
    }