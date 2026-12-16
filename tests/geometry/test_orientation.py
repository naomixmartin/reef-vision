import argparse
import time
from pathlib import Path
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from reefvision.geometry.io import load_mesh
from reefvision.geometry.preprocessing import sample_surface, voxel_downsample, estimate_normals, orient_normals


FILES = {
    "2019": "C52019.ply",
    "2020": "C52020.ply",
    "2022": "C5_2022.ply",
}


def main():
    """Evaluate and visualize normal orientation correction."""
    parser = argparse.ArgumentParser()
    parser.add_argument("year", choices=list(FILES))
    parser.add_argument("--voxel-size", type=float, default=0.005)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    mesh = load_mesh(Path("data/raw/C5") / FILES[args.year])
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    vertex_normals = np.asarray(mesh.vertex_normals)

    if not mesh.has_vertex_normals():
        raise ValueError("Mesh does not contain vertex normals")

    # preprocess point cloud
    points = sample_surface(vertices, triangles, 500_000)
    points = voxel_downsample(points, args.voxel_size)
    normals, _ = estimate_normals(points, args.k)

    # orient normals
    start = time.perf_counter()
    oriented = orient_normals(points, normals, vertices, vertex_normals)
    elapsed = time.perf_counter() - start

    # retrieve nearest reference normals
    distances, indices = cKDTree(vertices).query(points, workers=-1)
    reference = vertex_normals[indices].copy()

    # identify initially invalid references
    lengths = np.linalg.norm(reference, axis=1)
    invalid = ~np.isfinite(reference).all(axis=1) | ~np.isfinite(lengths) | (lengths <= 1e-12)
    n_invalid = np.sum(invalid)

    # retrieve nearest valid fallback references
    if np.any(invalid):
        lengths = np.linalg.norm(vertex_normals, axis=1)
        valid_vertices = np.isfinite(vertex_normals).all(axis=1) & np.isfinite(lengths) & (lengths > 1e-12)

        if not np.any(valid_vertices):
            raise ValueError("No valid reference normals")

        tree = cKDTree(vertices[valid_vertices])
        distances[invalid], indices = tree.query(points[invalid], workers=-1)
        reference[invalid] = vertex_normals[valid_vertices][indices]

    # validate and normalize reference normals
    lengths = np.linalg.norm(reference, axis=1)
    valid = np.isfinite(reference).all(axis=1) & np.isfinite(lengths) & (lengths > 1e-12)
    reference[valid] /= lengths[valid, None]

    # evaluate angular agreement
    before = np.sum(normals * reference, axis=1)
    after = np.sum(oriented * reference, axis=1)
    errors = np.degrees(np.arccos(np.clip(after[valid], -1, 1)))

    # validate output normals
    non_finite = ~np.isfinite(oriented).all(axis=1)
    non_unit = ~np.isclose(np.linalg.norm(oriented, axis=1), 1)
    flipped = np.sum(normals * oriented, axis=1) < 0
    opposing = after < -1e-12

    # report results
    print(f"Points: {len(points):,}")
    print(f"Voxel size: {args.voxel_size}")
    print(f"Neighbors: {args.k}")
    print(f"Orientation time: {elapsed:.4f} seconds")

    print("\nReference validation")
    print(f"Initially invalid references: {n_invalid:,}")
    print(f"Successfully recovered references: {np.sum(invalid & valid):,}")
    print(f"Remaining invalid references: {np.sum(~valid):,}")
    print(f"Mean correspondence distance: {distances.mean():.6f}")
    print(f"P95 correspondence distance: {np.percentile(distances, 95):.6f}")

    print("\nOrientation validation")
    print(f"Normals flipped: {100 * np.mean(flipped):.2f}%")
    print(f"Opposing normals before: {100 * np.mean(before[valid] < 0):.2f}%")
    print(f"Opposing normals after: {100 * np.mean(opposing):.2f}%")
    print(f"Opposing fallback normals: {np.sum(opposing & invalid):,}")
    print(f"Non-finite output normals: {np.sum(non_finite):,}")
    print(f"Non-unit output normals: {np.sum(non_unit):,}")

    print("\nAngular disagreement")
    print(f"Mean angular error: {errors.mean():.4f} degrees")
    print(f"Median angular error: {np.median(errors):.4f} degrees")
    print(f"P95 angular error: {np.percentile(errors, 95):.4f} degrees")
    print(f"Max angular error: {errors.max():.4f} degrees")

    # verify all normals are valid and correctly oriented
    assert oriented.shape == points.shape, "Point and normal shapes do not match"
    assert np.all(valid), "Invalid reference normals remain"
    assert not np.any(non_finite), "Non-finite output normals detected"
    assert not np.any(non_unit), "Non-unit output normals detected"
    assert not np.any(opposing), "Opposing normals remain"
    assert np.allclose(np.abs(np.sum(normals * oriented, axis=1)), 1), "Normal axes were modified"

    print("\nAll normal validation checks passed.")

    # color points by angular disagreement
    colors = np.tile([0.5, 0.5, 0.5], (len(points), 1))
    severity = np.clip(errors / 90, 0, 1)
    colors[valid] = np.column_stack((severity, 1 - severity, np.zeros(len(errors))))

    # visualize point cloud without normal-based shading
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.colors = o3d.utility.Vector3dVector(colors)

    o3d.visualization.draw_geometries([cloud], window_name=f"C5 {args.year}: Normal orientation", width=1200, height=800)


if __name__ == "__main__":
    main()