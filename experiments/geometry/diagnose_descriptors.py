import argparse
import numpy as np
from scipy.spatial import cKDTree

from reefvision.geometry.io import load_point_cloud
from reefvision.geometry.matching import match_features
from experiments.geometry.evaluate_resampling import extract_descriptors


def summarize_distances(name: str, distances: np.ndarray):
    """Summarize descriptor distances."""
    print(f"\n{name}")
    print(f"Mean: {distances.mean():.6f}")
    print(f"Median: {np.median(distances):.6f}")
    print(f"RMSE: {np.sqrt(np.mean(distances ** 2)):.6f}")
    print(f"P95: {np.percentile(distances, 95):.6f}")
    print(f"Maximum: {distances.max():.6f}")


def evaluate_repeatability(name: str, source_features: np.ndarray, target_features: np.ndarray, spatial_indices: np.ndarray, normal_angles: np.ndarray, variation: np.ndarray, query_indices: np.ndarray):
    """Evaluate descriptor repeatability across independent surface samples."""
    print(f"\n{'=' * 60}")
    print(name)
    print("=" * 60)

    # retrieve descriptors at spatially corresponding locations
    matched_features = target_features[spatial_indices]

    # calculate spatial correspondence descriptor distances
    spatial_distances = np.linalg.norm(source_features - matched_features, axis=1)

    # find best descriptor matches for query points
    feature_distances, _ = match_features(source_features[query_indices], target_features)
    feature_distances = feature_distances[:, 0]
    query_spatial_distances = spatial_distances[query_indices]

    # compare descriptor distances
    summarize_distances("Spatial match descriptor distances (all points)", spatial_distances)
    summarize_distances("Spatial match descriptor distances (query subset)", query_spatial_distances)
    summarize_distances("Best feature match distances (query subset)", feature_distances)

    # calculate descriptor distance ratios
    valid = feature_distances > 1e-12
    ratios = query_spatial_distances[valid] / feature_distances[valid]

    if len(ratios) > 0:
        summarize_distances("Spatial-to-feature distance ratios", ratios)

    print(f"\nZero-distance feature matches: {(~valid).sum():,}")

    # validate nearest descriptor distances
    assert np.all(feature_distances <= query_spatial_distances + 1e-8)

    # calculate correlations
    normal_correlation = np.corrcoef(normal_angles, spatial_distances)[0, 1]
    variation_correlation = np.corrcoef(variation, spatial_distances)[0, 1]

    print(f"\nNormal angle correlation: {normal_correlation:.6f}")
    print(f"Surface variation correlation: {variation_correlation:.6f}")

    # analyze individual histogram blocks
    print("\nDescriptor error by histogram")

    for feature, start in [("Alpha", 0), ("Phi", 11), ("Theta", 22)]:
        differences = source_features[:, start:start + 11] - matched_features[:, start:start + 11]
        errors = np.linalg.norm(differences, axis=1)

        print(f"\n{feature}")
        print(f"Mean distance: {errors.mean():.6f}")
        print(f"RMSE: {np.sqrt(np.mean(errors ** 2)):.6f}")
        print(f"P95 distance: {np.percentile(errors, 95):.6f}")

    # analyze descriptor repeatability by normal disagreement
    print("\nDescriptor error by normal disagreement")

    for lower, upper in [(0, 5), (5, 10), (10, 15), (15, 30), (30, 45), (45, 90), (90, np.inf)]:
        mask = (normal_angles >= lower) & (normal_angles < upper)

        if not mask.any():
            continue

        print(f"\nNormal angle interval: [{lower}, {upper})")
        print(f"Correspondences: {mask.sum():,}")
        print(f"Mean descriptor distance: {spatial_distances[mask].mean():.6f}")
        print(f"Median descriptor distance: {np.median(spatial_distances[mask]):.6f}")


def main():
    """Diagnose descriptor repeatability between independently sampled reef clouds."""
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
    source = load_point_cloud(f"data/processed/C5/{prefix}_s{args.source_seed}.npz")
    target = load_point_cloud(f"data/processed/C5/{prefix}_s{args.target_seed}.npz")

    print(f"C5 {args.year} descriptor repeatability diagnostic")
    print(f"Source points: {len(source['points']):,}")
    print(f"Target points: {len(target['points']):,}")

    # find spatial correspondences
    tree = cKDTree(target["points"])
    _, spatial_indices = tree.query(source["points"], workers=-1)

    # calculate normal disagreement
    similarities = np.sum(source["normals"] * target["normals"][spatial_indices], axis=1)
    normal_angles = np.degrees(np.arccos(np.clip(similarities, -1, 1)))

    # select reproducible query points
    rng = np.random.default_rng(args.query_seed)
    n_queries = min(args.n_queries, len(source["points"]))
    query_indices = rng.choice(len(source["points"]), n_queries, replace=False)

    # independently extract descriptors
    print("\nExtracting source descriptors")
    source_descriptors = extract_descriptors(source["points"], source["normals"], args.feature_k)

    print("\nExtracting target descriptors")
    target_descriptors = extract_descriptors(target["points"], target["normals"], args.feature_k)

    # evaluate descriptor repeatability
    for name in source_descriptors:
        evaluate_repeatability(name, source_descriptors[name], target_descriptors[name], spatial_indices, normal_angles, source["variation"], query_indices)


if __name__ == "__main__":
    main()