import argparse
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import open3d as o3d

from reefvision.geometry.io import load_point_cloud
from reefvision.geometry.features import find_neighbors, compute_spfh, compute_fpfh
from reefvision.geometry.matching import match_features


def summarize_errors(errors: np.ndarray):
    """Summarize spatial correspondence errors."""
    print(f"Mean error: {errors.mean():.8f}")
    print(f"Median error: {np.median(errors):.8f}")
    print(f"RMSE: {np.sqrt(np.mean(errors ** 2)):.8f}")
    print(f"P95 error: {np.percentile(errors, 95):.8f}")
    print(f"Maximum error: {errors.max():.8f}")

    for tolerance in [0.005, 0.01, 0.02, 0.05]:
        accuracy = np.mean(errors <= tolerance)
        print(f"Within {tolerance}: {100 * accuracy:.4f}%")


def spatial_baseline(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find optimal nearest-neighbor correspondences in spatial coordinates."""
    tree = cKDTree(target)
    distances, indices = tree.query(source, workers=-1)
    return distances, indices


def extract_descriptors(points: np.ndarray, normals: np.ndarray, k: int) -> dict:
    """Extract SPFH and both FPFH weighting variants."""
    start = time.perf_counter()

    # find spatial neighborhoods
    distances, neighbors = find_neighbors(points, k)

    # compute descriptors
    spfh = compute_spfh(points, normals, neighbors)
    fpfh_inverse = compute_fpfh(spfh, distances, neighbors, distance_power=1)
    fpfh_squared = compute_fpfh(spfh, distances, neighbors, distance_power=2)

    print(f"Descriptor extraction time: {time.perf_counter() - start:.4f} seconds")

    return {
        "SPFH": spfh,
        "FPFH inverse-distance": fpfh_inverse,
        "FPFH inverse-squared": fpfh_squared,
    }


def evaluate_descriptors(name, source_features, target_features, source_points, target_points, baseline_errors):
    """Evaluate spatial correspondence accuracy using feature matching."""
    start = time.perf_counter()

    # match descriptors in 33-dimensional space
    distances, indices = match_features(source_features, target_features, k=2)
    runtime = time.perf_counter() - start

    # retrieve corresponding spatial points
    matched_points = target_points[indices[:, 0]]

    # calculate spatial correspondence errors
    errors = np.linalg.norm(source_points - matched_points, axis=1)
    excess_errors = errors - baseline_errors

    print(f"\n{name}")
    print(f"Matching time: {runtime:.4f} seconds")
    print(f"Mean feature distance: {distances[:, 0].mean():.8f}")

    print("\nSpatial correspondence errors")
    summarize_errors(errors)

    print("\nExcess correspondence errors")
    print(f"Mean excess error: {excess_errors.mean():.8f}")
    print(f"Median excess error: {np.median(excess_errors):.8f}")
    print(f"P95 excess error: {np.percentile(excess_errors, 95):.8f}")

    baseline_rmse = np.sqrt(np.mean(baseline_errors ** 2))
    feature_rmse = np.sqrt(np.mean(errors ** 2))

    if baseline_rmse > 1e-12:

        print(f"RMSE relative to spatial baseline: {feature_rmse / baseline_rmse:.4f}x")

    assert np.all(excess_errors >= -1e-10)


def main():
    """Evaluate correspondences between independently sampled reef surfaces."""
    parser = argparse.ArgumentParser()
    parser.add_argument("year", choices=["2019", "2020", "2022"])
    parser.add_argument("--source-seed", type=int, default=42)
    parser.add_argument("--target-seed", type=int, default=123)
    parser.add_argument("--n-points", type=int, default=500_000)
    parser.add_argument("--voxel-size", type=float, default=0.005)
    parser.add_argument("--normal-k", type=int, default=10)
    parser.add_argument("--feature-k", type=int, default=30)
    parser.add_argument("--n-queries", type=int, default=1000)
    parser.add_argument("--query-seed", type=int, default=42)
    args = parser.parse_args()

    # load independently sampled point clouds
    prefix = f"C5_{args.year}_n{args.n_points}_v{args.voxel_size}_k{args.normal_k}"
    source_path = Path(f"data/processed/C5/{prefix}_s{args.source_seed}.npz")
    target_path = Path(f"data/processed/C5/{prefix}_s{args.target_seed}.npz")

    source = load_point_cloud(source_path)
    target = load_point_cloud(target_path)

    source_points = source["points"]
    target_points = target["points"]

    print(f"C5 {args.year} independent resampling")
    print(f"Source points: {len(source_points):,}")
    print(f"Target points: {len(target_points):,}")
    print(f"Source seed: {args.source_seed}")
    print(f"Target seed: {args.target_seed}")

    # evaluate forward spatial correspondences
    start = time.perf_counter()
    forward_errors, forward_indices = spatial_baseline(source_points, target_points)
    forward_time = time.perf_counter() - start

    print("\nSpatial baseline: source to target")
    summarize_errors(forward_errors)
    print(f"Runtime: {forward_time:.4f} seconds")

    # evaluate reverse spatial correspondences
    start = time.perf_counter()
    reverse_errors, reverse_indices = spatial_baseline(target_points, source_points)
    reverse_time = time.perf_counter() - start

    print("\nSpatial baseline: target to source")
    summarize_errors(reverse_errors)
    print(f"Runtime: {reverse_time:.4f} seconds")

    # calculate symmetric spatial RMSE
    symmetric_rmse = np.sqrt((np.mean(forward_errors ** 2) + np.mean(reverse_errors ** 2)) / 2)

    print(f"\nSymmetric spatial RMSE: {symmetric_rmse:.8f}")

    # select reproducible query points
    rng = np.random.default_rng(args.query_seed)
    n_queries = min(args.n_queries, len(source_points))
    query_indices = rng.choice(len(source_points), n_queries, replace=False)

    print(f"\nFeature neighbors: {args.feature_k}")
    print(f"Query points: {n_queries:,}")
    print(f"Candidate points: {len(target_points):,}")

    print("\nSpatial baseline for query subset")
    summarize_errors(forward_errors[query_indices])

    # independently extract descriptors
    print("\nExtracting source descriptors")
    source_descriptors = extract_descriptors(source_points, source["normals"], args.feature_k)

    print("\nExtracting target descriptors")
    target_descriptors = extract_descriptors(target_points, target["normals"], args.feature_k)

    # evaluate each descriptor
    for name in source_descriptors:
        evaluate_descriptors(name, source_descriptors[name][query_indices], target_descriptors[name], source_points[query_indices], target_points, forward_errors[query_indices])

    # extract Open3D descriptors independently
    print("\nExtracting Open3D source descriptors")
    source_open3d = extract_open3d_fpfh(source_points, source["normals"], args.feature_k)

    print("\nExtracting Open3D target descriptors")
    target_open3d = extract_open3d_fpfh(target_points, target["normals"], args.feature_k)

    # evaluate Open3D correspondences
    evaluate_descriptors("Open3D FPFH", source_open3d[query_indices], target_open3d, source_points[query_indices], target_points, forward_errors[query_indices])

def extract_open3d_fpfh(points: np.ndarray, normals: np.ndarray, k: int) -> np.ndarray:
    """Extract FPFH descriptors using Open3D."""
    start = time.perf_counter()

    # construct Open3D point cloud
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.normals = o3d.utility.Vector3dVector(normals)

    # extract FPFH descriptors
    search = o3d.geometry.KDTreeSearchParamKNN(knn=k + 1)
    features = o3d.pipelines.registration.compute_fpfh_feature(cloud, search)
    descriptors = np.asarray(features.data).T.copy()

    print(f"Open3D extraction time: {time.perf_counter() - start:.4f} seconds")

    return descriptors


if __name__ == "__main__":
    main()