import argparse
import numpy as np
from scipy.spatial import cKDTree
import open3d as o3d

from reefvision.geometry.io import load_point_cloud


def summarize_angles(name: str, angles: np.ndarray):
    """Summarize angular differences between surface normals."""
    print(f"\n{name}")
    print(f"Mean angle: {angles.mean():.4f} degrees")
    print(f"Median angle: {np.median(angles):.4f} degrees")
    print(f"RMSE: {np.sqrt(np.mean(angles ** 2)):.4f} degrees")
    print(f"P95 angle: {np.percentile(angles, 95):.4f} degrees")
    print(f"Maximum angle: {angles.max():.4f} degrees")

    for tolerance in [5, 10, 15, 30, 45, 90]:
        print(f"Within {tolerance} degrees: {100 * np.mean(angles <= tolerance):.4f}%")


def evaluate_normals(source: dict, target: dict):
    """Evaluate normal consistency across independently sampled surfaces."""
    source_points = source["points"]
    target_points = target["points"]
    source_normals = source["normals"]
    target_normals = target["normals"]

    # find spatial correspondences
    tree = cKDTree(target_points)
    distances, indices = tree.query(source_points, workers=-1)
    matched_normals = target_normals[indices]

    # validate normal lengths
    assert np.allclose(np.linalg.norm(source_normals, axis=1), 1)
    assert np.allclose(np.linalg.norm(matched_normals, axis=1), 1)

    # calculate normal similarities
    similarities = np.sum(source_normals * matched_normals, axis=1)
    similarities = np.clip(similarities, -1, 1)

    # calculate signed and sign-invariant angles
    angles = np.degrees(np.arccos(similarities))
    axis_angles = np.degrees(np.arccos(np.abs(similarities)))

    print(f"Correspondences: {len(distances):,}")
    print(f"Mean spatial distance: {distances.mean():.8f}")
    print(f"Opposing normals: {np.sum(similarities < 0):,}")
    print(f"Opposing normal percentage: {100 * np.mean(similarities < 0):.4f}%")

    summarize_angles("Signed angular differences", angles)
    summarize_angles("Sign-invariant angular differences", axis_angles)

    # evaluate normal consistency by spatial correspondence distance
    print("\nNormal consistency by spatial distance")

    for lower, upper in [(0, 0.002), (0.002, 0.005), (0.005, 0.01), (0.01, np.inf)]:
        mask = (distances >= lower) & (distances < upper)

        if not mask.any():
            continue

        print(f"\nDistance interval: [{lower}, {upper})")
        print(f"Correspondences: {mask.sum():,}")
        print(f"Mean signed angle: {angles[mask].mean():.4f}")
        print(f"Mean axis angle: {axis_angles[mask].mean():.4f}")
        print(f"Opposing normals: {100 * np.mean(similarities[mask] < 0):.4f}%")

    # evaluate normal consistency by local surface variation
    variation = source["variation"]
    boundaries = np.quantile(variation, [0, 0.25, 0.5, 0.75, 1])

    print("\nNormal consistency by surface variation")

    for i in range(4):
        lower, upper = boundaries[i:i + 2]
        mask = (variation >= lower) & (variation < upper if i < 3 else variation <= upper)

        if not mask.any():
            continue

        print(f"\nSurface variation quartile {i + 1}")
        print(f"Variation range: {lower:.6f} - {upper:.6f}")
        print(f"Correspondences: {mask.sum():,}")
        print(f"Mean signed angle: {angles[mask].mean():.4f}")
        print(f"Mean axis angle: {axis_angles[mask].mean():.4f}")
        print(f"Opposing normals: {100 * np.mean(similarities[mask] < 0):.4f}%")

def visualize_normal_consistency(source: dict, target: dict, title: str, max_angle: float = 90):
    """Visualize angular differences between spatially corresponding normals."""
    source_points = source["points"]
    target_points = target["points"]

    # find spatial correspondences
    tree = cKDTree(target_points)
    _, indices = tree.query(source_points, workers=-1)

    # calculate angular differences
    similarities = np.sum(source["normals"] * target["normals"][indices], axis=1)
    angles = np.degrees(np.arccos(np.clip(similarities, -1, 1)))

    # normalize angular differences
    severity = np.clip(angles / max_angle, 0, 1)

    # create green-yellow-red color gradient
    red = np.minimum(2 * severity, 1)
    green = np.minimum(2 * (1 - severity), 1)
    blue = np.zeros_like(severity)
    colors = np.column_stack((red, green, blue))

    # construct colored point cloud
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(source_points)
    cloud.colors = o3d.utility.Vector3dVector(colors)

    # visualize angular differences
    o3d.visualization.draw_geometries([cloud], window_name=title, width=1200, height=800)

def main():
    """Diagnose normal consistency between independently sampled reef clouds."""
    parser = argparse.ArgumentParser()
    parser.add_argument("year", choices=["2019", "2020", "2022"])
    parser.add_argument("--source-seed", type=int, default=42)
    parser.add_argument("--target-seed", type=int, default=123)
    parser.add_argument("--n-points", type=int, default=500_000)
    parser.add_argument("--voxel-size", type=float, default=0.005)
    parser.add_argument("--normal-k", type=int, default=10)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--max-angle", type=float, default=90)
    args = parser.parse_args()

    prefix = f"C5_{args.year}_n{args.n_points}_v{args.voxel_size}_k{args.normal_k}"
    source = load_point_cloud(f"data/processed/C5/{prefix}_s{args.source_seed}.npz")
    target = load_point_cloud(f"data/processed/C5/{prefix}_s{args.target_seed}.npz")

    print(f"C5 {args.year} normal consistency diagnostic")
    print(f"Source seed: {args.source_seed}")
    print(f"Target seed: {args.target_seed}")

    evaluate_normals(source, target)

    if args.visualize:
        visualize_normal_consistency(source, target, f"Seed {args.source_seed} vs {args.target_seed}", args.max_angle)
        visualize_normal_consistency(target, source, f"Seed {args.target_seed} vs {args.source_seed}", args.max_angle)


if __name__ == "__main__":
    main()