import argparse
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from reefvision.geometry.io import load_mesh
from reefvision.geometry.preprocessing import sample_surface


FILES = {
    "2019": "C52019.ply",
    "2020": "C52020.ply",
    "2022": "C5_2022.ply",
}


def validate_distribution(n_points: int = 100_000):
    """Validate area-proportional sampling and triangle centroids."""
    vertices = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0],
        [3, 0, 0], [5, 0, 0], [3, 2, 0],
    ], dtype=float)

    triangles = np.array([[0, 1, 2], [3, 4, 5]])
    points = sample_surface(vertices, triangles, n_points)

    # separate samples by triangle
    first = points[points[:, 0] < 2]
    second = points[points[:, 0] >= 2]

    print("\n=== Sampling distribution ===")

    for i, samples in enumerate([first, second]):
        expected = [0.2, 0.8][i]
        observed = len(samples) / n_points
        centroid = vertices[triangles[i]].mean(axis=0)
        error = np.linalg.norm(samples.mean(axis=0) - centroid)

        print(f"Triangle {i + 1}")
        print(f"  Expected proportion: {expected:.4f}")
        print(f"  Observed proportion: {observed:.4f}")
        print(f"  Centroid error: {error:.6f}")


def evaluate_coverage(points: np.ndarray, reference: np.ndarray):
    """Measure reference surface coverage by sampled points."""
    tree = cKDTree(points)
    distances, _ = tree.query(reference, workers=-1)

    return {
        "mean": distances.mean(),
        "rmse": np.sqrt(np.mean(distances ** 2)),
        "p95": np.percentile(distances, 95),
        "max": distances.max(),
    }


def benchmark_sampling(year: str):
    """Compare sampling resolution and Open3D performance."""
    mesh = load_mesh(Path("data/raw/C5") / FILES[year])
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    # generate an independent reference cloud
    reference = np.asarray(
        mesh.sample_points_uniformly(number_of_points=500_000).points
    ).copy()

    print(f"\n=== C5 {year}: Sampling benchmark ===")
    print(f"{'Method':<10} {'Points':>10} {'Time (s)':>10} "
          f"{'Mean':>10} {'RMSE':>10} {'P95':>10} {'Max':>10}")

    for n in [10_000, 50_000, 100_000, 500_000]:
        for method in ["Custom", "Open3D"]:
            start = time.perf_counter()

            if method == "Custom":
                points = sample_surface(vertices, triangles, n)
            else:
                cloud = mesh.sample_points_uniformly(number_of_points=n)
                points = np.asarray(cloud.points)

            elapsed = time.perf_counter() - start
            metrics = evaluate_coverage(points, reference)

            print(f"{method:<10} {n:>10,} {elapsed:>10.4f} "
                  f"{metrics['mean']:>10.6f} "
                  f"{metrics['rmse']:>10.6f} "
                  f"{metrics['p95']:>10.6f} "
                  f"{metrics['max']:>10.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("year", choices=list(FILES))
    args = parser.parse_args()

    validate_distribution()
    benchmark_sampling(args.year)
