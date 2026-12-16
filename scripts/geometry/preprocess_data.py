import argparse
import time
from pathlib import Path
import numpy as np

from reefvision.geometry.io import load_mesh, save_point_cloud
from reefvision.geometry.preprocessing import preprocess_mesh


FILES = {
    "2019": "C52019.ply",
    "2020": "C52020.ply",
    "2022": "C5_2022.ply",
}


def main():
    """Preprocess and save reef point clouds."""
    parser = argparse.ArgumentParser()
    parser.add_argument("years", nargs="+", choices=list(FILES))
    parser.add_argument("--n-points", type=int, default=500_000)
    parser.add_argument("--voxel-size", type=float, default=0.005)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for year in args.years:
        print(f"\nPreprocessing C5 {year}")

        start = time.perf_counter()

        # load original mesh
        mesh = load_mesh(Path("data/raw/C5") / FILES[year])

        if not mesh.has_vertex_normals():
            raise ValueError("Mesh does not contain vertex normals")

        vertices = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)
        vertex_normals = np.asarray(mesh.vertex_normals)

        # preprocess mesh
        data = preprocess_mesh(vertices, triangles, vertex_normals, args.n_points, args.voxel_size, args.k, args.seed)

        # store preprocessing parameters
        data.update({"n_points": args.n_points, "voxel_size": args.voxel_size, "k": args.k, "seed": args.seed,})

        # save processed point cloud
        filename = f"C5_{year}_n{args.n_points}_v{args.voxel_size}_k{args.k}_s{args.seed}.npz"
        path = Path("data/processed/C5") / filename
        save_point_cloud(path, data)

        elapsed = time.perf_counter() - start

        print(f"Original vertices: {len(vertices):,}")
        print(f"Original triangles: {len(triangles):,}")
        print(f"Surface samples: {args.n_points:,}")
        print(f"Processed points: {len(data['points']):,}")
        print(f"Mean surface variation: {data['variation'].mean():.6f}")
        print(f"Total runtime: {elapsed:.4f} seconds")
        print(f"File size: {path.stat().st_size / 1e6:.2f} MB")
        print(f"Saved to: {path}")


if __name__ == "__main__":
    main()