import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o3d

from reefvision.io import load_mesh
from reefvision.seabed_segmentation import segment_seabed


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed/C5/registered/reference_2019"
OUTPUT = ROOT / "data/processed/C5/segmented/reference_2019"

YEARS = [2019, 2020, 2022]


def print_results(year, result, runtime):
    """Print seabed segmentation measurements."""
    diagnostics = result["diagnostics"]

    print(f"\n{'=' * 50}")
    print(f"Year: {year}")
    print(f"{'=' * 50}")

    print("\nPlane estimation")
    print(f"Plane coefficients: {np.round(result['plane'], 6)}")
    print(f"Candidate points: {diagnostics['candidate_count']:,}")
    print(f"Candidate ratio: {100 * diagnostics['candidate_ratio']:.2f}%")
    print(f"Plane inliers: {diagnostics['inlier_count']:,}")
    print(f"Overall inlier ratio: {100 * result['inlier_ratio']:.2f}%")
    print(f"Candidate inlier ratio: {100 * diagnostics['candidate_inlier_ratio']:.2f}%")
    print(f"Plane fitting RMSE: {diagnostics['plane_rmse']:.6f}")

    if diagnostics["valid_samples"] is not None:
        print(f"RANSAC iterations: {diagnostics['iterations']:,}")
        print(f"Adaptive iteration limit: {diagnostics['iteration_limit']:,}")
        print(f"Valid RANSAC samples: {diagnostics['valid_samples']:,}")
        print(f"Plane tilt: {diagnostics['normal_angle']:.4f} degrees")

    print(f"Mean inlier normal deviation: {diagnostics['mean_inlier_normal_angle']:.4f} degrees")
    print(f"Median inlier normal deviation: {diagnostics['median_inlier_normal_angle']:.4f} degrees")
    print(f"Candidate elevation threshold: {diagnostics['elevation_threshold']:.6f}")

    print("\nTriangle counts")
    print(f"Original: {len(result['seabed_mask']):,}")
    print(f"Seabed: {len(result['seabed'].triangles):,}")
    print(f"Reef: {len(result['reef'].triangles):,}")

    print("\nSurface areas")
    print(f"Original: {result['total_area']:.6f}")
    print(f"Seabed: {result['seabed_area']:.6f}")
    print(f"Reef: {result['reef_area']:.6f}")
    print(f"Seabed percentage: {result['seabed_area_pct']:.2f}%")
    print(f"Retained percentage: {result['reef_area_pct']:.2f}%")

    print(f"\nRuntime: {runtime:.2f}s")


def save_results(year, result, runtime, args):
    """Save segmented meshes and segmentation metadata."""
    prefix = args.output / f"C5_{year}_to_2019"

    for name in ["reef", "seabed"]:
        path = Path(f"{prefix}_{name}.ply")

        if not o3d.io.write_triangle_mesh(str(path), result[name]):
            raise RuntimeError(f"Failed to save {path}")

    np.savez_compressed(f"{prefix}_segmentation.npz", seabed_mask=result["seabed_mask"], plane=result["plane"], inlier_points=result["inlier_points"])

    metadata = {
        "year": year,
        "plane": result["plane"].tolist(),
        "inlier_ratio": float(result["inlier_ratio"]),
        "total_area": float(result["total_area"]),
        "seabed_area": float(result["seabed_area"]),
        "reef_area": float(result["reef_area"]),
        "seabed_area_pct": float(result["seabed_area_pct"]),
        "reef_area_pct": float(result["reef_area_pct"]),
        "original_triangles": len(result["seabed_mask"]),
        "seabed_triangles": len(result["seabed"].triangles),
        "reef_triangles": len(result["reef"].triangles),
        "plane_threshold": args.plane_threshold,
        "removal_threshold": args.removal_threshold,
        "normal_angle": args.normal_angle,
        "search_distance": args.search_distance,
        "max_plane_angle": args.max_plane_angle,
        "n_points": args.n_points,
        "n_iterations": args.n_iterations,
        "constrained": True,
        "diagnostics": result["diagnostics"],
        "runtime": runtime
    }

    with open(f"{prefix}_segmentation.json", "w") as file:
        json.dump(metadata, file, indent=4)


def compare_planes(planes, anchor):
    """Compare independently estimated seabed planes."""
    reference = planes[2019]

    print("\nPlane consistency relative to 2019")

    for year, plane in sorted(planes.items()):
        if year == 2019:
            continue

        if np.dot(reference[:3], plane[:3]) < 0:
            plane = -plane

        alignment = np.clip(np.dot(reference[:3], plane[:3]), -1, 1)
        angle = np.degrees(np.arccos(alignment))

        reference_distance = np.dot(reference[:3], anchor) + reference[3]
        plane_distance = np.dot(plane[:3], anchor) + plane[3]
        offset_difference = abs(plane_distance - reference_distance)

        print(f"\n2019 vs {year}")
        print(f"Normal angle difference: {angle:.4f} degrees")
        print(f"Plane distance difference at reference anchor: {offset_difference:.6f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+", type=int, choices=YEARS, default=YEARS)
    parser.add_argument("--n-points", type=int, default=100_000)
    parser.add_argument("--plane-threshold", type=float, default=0.02)
    parser.add_argument("--removal-threshold", type=float, default=0.05)
    parser.add_argument("--normal-angle", type=float, default=30)
    parser.add_argument("--n-iterations", type=int, default=5000)
    parser.add_argument("--search-distance", type=float, default=0.15)
    parser.add_argument("--max-plane-angle", type=float, default=15)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    years = sorted(set(args.years))
    planes = {}
    anchor = None

    for year in years:
        print(f"\nSegmenting {year}...", flush=True)

        mesh = load_mesh(INPUT / f"C5_{year}_to_2019.ply")

        start = perf_counter()

        result = segment_seabed(mesh, n_points=args.n_points, plane_threshold=args.plane_threshold, removal_threshold=args.removal_threshold, normal_angle=args.normal_angle, n_iterations=args.n_iterations, search_distance=args.search_distance, max_angle=args.max_plane_angle)

        runtime = perf_counter() - start

        assert np.isclose(result["total_area"], result["reef_area"] + result["seabed_area"])

        # verify that the estimated plane satisfies the tilt constraint
        tilt = np.degrees(np.arccos(np.clip(abs(result["plane"][2]), 0, 1)))
        assert tilt <= args.max_plane_angle + 1e-6

        if year == 2019:
            anchor = result["inlier_points"].mean(axis=0)

        print_results(year, result, runtime)
        save_results(year, result, runtime, args)

        planes[year] = result["plane"]

        del mesh, result

    if 2019 in planes and len(planes) > 1:
        compare_planes(planes, anchor)

    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
