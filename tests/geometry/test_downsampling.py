import argparse
import time
from pathlib import Path
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from reefvision.geometry.io import load_mesh
from reefvision.geometry.preprocessing import sample_surface, voxel_downsample


FILES = {
    "2019": "C52019.ply",
    "2020": "C52020.ply",
    "2022": "C5_2022.ply",
}


def main():
    """Evaluate and visualize voxel grid downsampling."""
    parser = argparse.ArgumentParser()
    parser.add_argument("year", choices=list(FILES))
    parser.add_argument("--voxel-size", type=float, default=0.02)
    parser.add_argument("--n-points", type=int, default=500_000)
    args = parser.parse_args()

    mesh = load_mesh(Path("data/raw/C5") / FILES[args.year])
    points = sample_surface(np.asarray(mesh.vertices), np.asarray(mesh.triangles), args.n_points,)

    start = time.perf_counter()
    downsampled = voxel_downsample(points, args.voxel_size)
    elapsed = time.perf_counter() - start

    # evaluate geometric coverage
    distances, _ = cKDTree(downsampled).query(points, workers=-1)
    reduction = 100 * (1 - len(downsampled) / len(points))

    print(f"Original points: {len(points):,}")
    print(f"Downsampled points: {len(downsampled):,}")
    print(f"Voxel size: {args.voxel_size}")
    print(f"Point reduction: {reduction:.2f}%")
    print(f"Execution time: {elapsed:.4f} seconds")
    print(f"Mean distance: {distances.mean():.6f}")
    print(f"RMSE: {np.sqrt(np.mean(distances ** 2)):.6f}")
    print(f"P95 distance: {np.percentile(distances, 95):.6f}")
    print(f"Max distance: {distances.max():.6f}")

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(downsampled)
    cloud.paint_uniform_color([0.2, 0.5, 0.9])

    o3d.visualization.draw_geometries([cloud], window_name=f"C5 {args.year}: Voxel size {args.voxel_size}", width=1200, height=800,)


if __name__ == "__main__":
    main()
