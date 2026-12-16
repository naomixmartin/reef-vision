import argparse
import time
from pathlib import Path
import numpy as np
import open3d as o3d

from reefvision.geometry.io import load_mesh
from reefvision.geometry.preprocessing import sample_surface


FILES = {
    "2019": "C52019.ply",
    "2020": "C52020.ply",
    "2022": "C5_2022.ply",
}


def main():
    """Sample and visualize a reef mesh surface."""
    parser = argparse.ArgumentParser()
    parser.add_argument("year", choices=list(FILES))
    parser.add_argument("--n-points", type=int, default=100_000)
    args = parser.parse_args()

    mesh = load_mesh(Path("data/raw/C5") / FILES[args.year])
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    start = time.perf_counter()
    points = sample_surface(vertices, triangles, args.n_points)
    elapsed = time.perf_counter() - start

    print(f"Original vertices: {len(vertices):,}")
    print(f"Original triangles: {len(triangles):,}")
    print(f"Sampled points: {len(points):,}")
    print(f"Sampling time: {elapsed:.4f} seconds")

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.paint_uniform_color([0.2, 0.5, 0.9])

    o3d.visualization.draw_geometries(
        [cloud],
        window_name=f"C5 {args.year}: Surface samples",
        width=1200,
        height=800,
    )


if __name__ == "__main__":
    main()
