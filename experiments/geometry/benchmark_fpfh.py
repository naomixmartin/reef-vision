import argparse
import time
from pathlib import Path
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

from reefvision.geometry.io import load_point_cloud
from reefvision.geometry.features import find_neighbors, compute_spfh, compute_fpfh


def compute_open3d_fpfh(points, normals, k):
    """Compute Open3D FPFH descriptors in custom histogram order."""
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.normals = o3d.utility.Vector3dVector(normals)

    # include the query point in neighborhood search
    search = o3d.geometry.KDTreeSearchParamKNN(knn=k + 1)
    features = o3d.pipelines.registration.compute_fpfh_feature(cloud, search)
    descriptors = np.asarray(features.data).T

    # reorder theta, alpha, phi to alpha, phi, theta
    return np.concatenate((descriptors[:, 11:22], descriptors[:, 22:33], descriptors[:, :11]), axis=1)


def compare_descriptors(name, custom, reference):
    """Compare corresponding feature descriptors."""
    difference = custom - reference
    distances = np.linalg.norm(difference, axis=1)

    # calculate cosine similarity
    dot = np.sum(custom * reference, axis=1)
    denominator = np.linalg.norm(custom, axis=1) * np.linalg.norm(reference, axis=1)
    valid = denominator > 0
    cosine = np.clip(dot[valid] / denominator[valid], -1, 1)

    print(f"\n{name}")
    print(f"MAE: {np.mean(np.abs(difference)):.8f}")
    print(f"RMSE: {np.sqrt(np.mean(difference ** 2)):.8f}")
    print(f"Mean L2 distance: {distances.mean():.8f}")
    print(f"P95 L2 distance: {np.percentile(distances, 95):.8f}")
    print(f"Max L2 distance: {distances.max():.8f}")
    print(f"Mean cosine similarity: {cosine.mean():.8f}")
    print(f"P5 cosine similarity: {np.percentile(cosine, 5):.8f}")
    print(f"Matching descriptors: {np.sum(np.all(np.isclose(custom, reference, atol=1e-6, rtol=0), axis=1)):,}")
    print(f"Valid cosine comparisons: {valid.sum():,}")

    # compare individual histogram blocks
    for i, feature in enumerate(["Alpha", "Phi", "Theta"]):
        block = difference[:, i * 11:(i + 1) * 11]
        print(f"{feature} RMSE: {np.sqrt(np.mean(block ** 2)):.8f}")


def inspect_histograms(name, descriptors):
    """Inspect histogram normalization and numerical validity."""
    sums = descriptors.reshape(-1, 3, 11).sum(axis=2)
    full = np.all(np.isclose(sums, 200), axis=1)

    assert np.isfinite(descriptors).all()
    assert np.all(descriptors >= 0)

    print(f"\n{name}")
    print(f"Descriptor shape: {descriptors.shape}")
    print(f"Full descriptors: {full.sum():,}")
    print(f"Mean histogram sum: {sums.mean():.8f}")


def benchmark(points, normals, k):
    """Benchmark custom and Open3D FPFH implementations."""
    print(f"\nPoints: {len(points):,}")
    print(f"Feature neighbors: {k}")

    # calculate shared neighborhoods
    start = time.perf_counter()
    distances, neighbors = find_neighbors(points, k)
    search_time = time.perf_counter() - start

    # calculate shared SPFH descriptors
    start = time.perf_counter()
    spfh = compute_spfh(points, normals, neighbors)
    spfh_time = time.perf_counter() - start

    # calculate inverse-distance FPFH
    start = time.perf_counter()
    custom_inverse = compute_fpfh(spfh, distances, neighbors, distance_power=1)
    inverse_time = time.perf_counter() - start

    # calculate inverse-squared FPFH
    start = time.perf_counter()
    custom_squared = compute_fpfh(spfh, distances, neighbors, distance_power=2)
    squared_time = time.perf_counter() - start

    # calculate Open3D FPFH
    start = time.perf_counter()
    reference = compute_open3d_fpfh(points, normals, k)
    reference_time = time.perf_counter() - start

    print("\nRuntime")
    print(f"Neighborhood search: {search_time:.4f} seconds")
    print(f"SPFH computation: {spfh_time:.4f} seconds")
    print(f"Inverse-distance aggregation: {inverse_time:.4f} seconds")
    print(f"Inverse-squared aggregation: {squared_time:.4f} seconds")
    print(f"Custom inverse-distance total: {search_time + spfh_time + inverse_time:.4f} seconds")
    print(f"Custom inverse-squared total: {search_time + spfh_time + squared_time:.4f} seconds")
    print(f"Open3D total: {reference_time:.4f} seconds")

    # inspect histogram normalization
    inspect_histograms("Custom inverse-distance", custom_inverse)
    inspect_histograms("Custom inverse-squared", custom_squared)
    inspect_histograms("Open3D", reference)

    # compare descriptors
    compare_descriptors("Inverse-distance vs Open3D", custom_inverse, reference)
    compare_descriptors("Inverse-squared vs Open3D", custom_squared, reference)
    compare_descriptors("Inverse-distance vs inverse-squared", custom_inverse, custom_squared)


def test_rigid_invariance(k):
    """Compare rigid transformation invariance on synthetic data."""
    rng = np.random.default_rng(42)
    points = rng.normal(size=(1000, 3))
    normals = rng.normal(size=(1000, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    rotation = Rotation.from_euler("xyz", [30, 45, 60], degrees=True).as_matrix()
    transformed_points = points @ rotation.T + np.array([2., -3., 5.])
    transformed_normals = normals @ rotation.T

    # compute custom descriptors
    distances, neighbors = find_neighbors(points, k)
    spfh = compute_spfh(points, normals, neighbors)
    custom = compute_fpfh(spfh, distances, neighbors, distance_power=2)

    distances, neighbors = find_neighbors(transformed_points, k)
    spfh = compute_spfh(transformed_points, transformed_normals, neighbors)
    custom_transformed = compute_fpfh(spfh, distances, neighbors, distance_power=2)

    # compute Open3D descriptors
    reference = compute_open3d_fpfh(points, normals, k)
    reference_transformed = compute_open3d_fpfh(transformed_points, transformed_normals, k)

    print("\nSynthetic rigid invariance")
    print(f"Custom max error: {np.max(np.abs(custom - custom_transformed)):.8e}")
    print(f"Open3D max error: {np.max(np.abs(reference - reference_transformed)):.8e}")

    compare_descriptors("Synthetic inverse-squared vs Open3D", custom, reference)


def main():
    """Benchmark FPFH feature extraction."""
    parser = argparse.ArgumentParser()
    parser.add_argument("year", nargs="?", choices=["2019", "2020", "2022"])
    parser.add_argument("--k", type=int, default=30)
    args = parser.parse_args()

    test_rigid_invariance(args.k)

    if args.year:
        path = Path(f"data/processed/C5/C5_{args.year}_n500000_v0.005_k10_s42.npz")
        data = load_point_cloud(path)

        print(f"\nC5 {args.year}")
        benchmark(data["points"], data["normals"], args.k)


if __name__ == "__main__":
    main()