import argparse
import time
from pathlib import Path
import numpy as np
import open3d as o3d

from reefvision.geometry.io import load_mesh
from reefvision.geometry.preprocessing import sample_surface, voxel_downsample, estimate_normals


FILES = {
    "2019": "C52019.ply",
    "2020": "C52020.ply",
    "2022": "C5_2022.ply",
}


def angular_error(normals: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Calculate sign-invariant angular errors in degrees."""
    dots = np.abs(np.sum(normals * reference, axis=1))
    return np.degrees(np.arccos(np.clip(dots, 0, 1)))


def validate_plane():
    """Validate normal estimation on a synthetic inclined plane."""
    rng = np.random.default_rng(42)
    xy = rng.uniform(-1, 1, (10_000, 2))

    # construct plane z = 0.5x + 0.3y
    z = 0.5 * xy[:, 0] + 0.3 * xy[:, 1]
    points = np.column_stack((xy, z))

    # calculate analytical normal
    reference = np.array([-0.5, -0.3, 1.0])
    reference /= np.linalg.norm(reference)

    normals, variation = estimate_normals(points)
    errors = angular_error(normals, reference)

    print("\n=== Synthetic plane validation ===")
    print(f"Mean angular error: {errors.mean():.6f} degrees")
    print(f"Max angular error: {errors.max():.6f} degrees")
    print(f"Mean surface variation: {variation.mean():.8f}")


def main():
    """Evaluate and visualize reef surface normals."""
    parser = argparse.ArgumentParser()
    parser.add_argument("year", choices=list(FILES))
    parser.add_argument("--voxel-size", type=float, default=0.02)
    parser.add_argument("--k", type=int, default=30)
    args = parser.parse_args()

    validate_plane()

    mesh = load_mesh(Path("data/raw/C5") / FILES[args.year])

    points = sample_surface(np.asarray(mesh.vertices), np.asarray(mesh.triangles), 500_000,)

    points = voxel_downsample(points, args.voxel_size)

    # estimate custom normals
    start = time.perf_counter()
    normals, variation = estimate_normals(points, args.k)
    custom_time = time.perf_counter() - start

    # estimate Open3D reference normals
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)

    start = time.perf_counter()
    cloud.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=args.k), fast_normal_computation=False,)
    open3d_time = time.perf_counter() - start

    reference = np.asarray(cloud.normals)
    errors = angular_error(normals, reference)

    print("\n=== Reef normal estimation ===")
    print(f"Points: {len(points):,}")
    print(f"Voxel size: {args.voxel_size}")
    print(f"Neighbors: {args.k}")
    print(f"Custom time: {custom_time:.4f} seconds")
    print(f"Open3D time: {open3d_time:.4f} seconds")
    print(f"Mean angular error: {errors.mean():.6f} degrees")
    print(f"P95 angular error: {np.percentile(errors, 95):.6f} degrees")
    print(f"Max angular error: {errors.max():.6f} degrees")
    print(f"Mean normal length: {np.linalg.norm(normals, axis=1).mean():.6f}")
    print(f"Mean surface variation: {variation.mean():.6f}")

    # visualize a subset of points and normals
    stride = max(1, len(points) // 10_000)
    cloud.points = o3d.utility.Vector3dVector(points[::stride])
    cloud.normals = o3d.utility.Vector3dVector(normals[::stride])
    cloud.paint_uniform_color([0.2, 0.5, 0.9])

    o3d.visualization.draw_geometries(
        [cloud],
        window_name=f"C5 {args.year}: PCA normals",
        width=1200,
        height=800,
        point_show_normal=True,
    )


if __name__ == "__main__":
    main()
