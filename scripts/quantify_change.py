import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from reefvision.io import load_mesh
from reefvision.structural_change import compare_surfaces, quantify_change


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed/C5/registered/reference_2019"
OUTPUT = ROOT / "outputs/quantification/C5"

YEARS = [2019, 2020, 2022]


def inspect_mesh(mesh, year):
    """Inspect mesh topology and suitability for volume estimation."""
    watertight = mesh.is_watertight()
    orientable = mesh.is_orientable()

    print(f"\nMesh topology: {year}")
    print(f"Vertices: {len(mesh.vertices):,}")
    print(f"Triangles: {len(mesh.triangles):,}")
    print(f"Watertight: {watertight}")
    print(f"Orientable: {orientable}")
    print(f"Edge manifold with boundaries: {mesh.is_edge_manifold(allow_boundary_edges=True)}")
    print(f"Edge manifold without boundaries: {mesh.is_edge_manifold(allow_boundary_edges=False)}")

    if watertight and orientable:
        print(f"Mesh volume: {mesh.get_volume():.6f}")
    else:
        print("Direct solid volume unavailable")


def print_metrics(metrics):
    """Print global structural change measurements."""
    print("\nSurface area")
    print(f"Before: {metrics['area_before']:.6f}")
    print(f"After: {metrics['area_after']:.6f}")
    print(f"Net change: {metrics['net_area_change']:.6f}")
    print(f"Percentage change: {metrics['net_area_change_pct']:.2f}%")

    print("\nUnmatched surface geometry")
    print(f"Threshold: {metrics['threshold']:.4f}")
    print(f"Earlier unmatched area: {metrics['unmatched_before_area']:.6f}")
    print(f"Earlier unmatched percentage: {metrics['unmatched_before_pct']:.2f}%")
    print(f"Later unmatched area: {metrics['unmatched_after_area']:.6f}")
    print(f"Later unmatched percentage: {metrics['unmatched_after_pct']:.2f}%")

    for direction in ["forward", "backward"]:
        print(f"\n{direction.capitalize()} surface distances")

        for name, value in metrics[f"{direction}_distances"].items():
            print(f"{name}: {value:.6f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("before", type=int, choices=YEARS)
    parser.add_argument("after", type=int, choices=YEARS)
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--n-points", type=int, default=500_000)
    parser.add_argument("--inspect-topology", action="store_true")
    args = parser.parse_args()

    if args.before >= args.after:
        parser.error("The earlier year must precede the later year")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    before = load_mesh(INPUT / f"C5_{args.before}_to_2019.ply")
    after = load_mesh(INPUT / f"C5_{args.after}_to_2019.ply")

    if args.inspect_topology:
        inspect_mesh(before, args.before)
        inspect_mesh(after, args.after)

    start = perf_counter()

    print(f"\nComparing {args.before} to {args.after}", flush=True)

    forward = compare_surfaces(before, after, args.n_points)
    backward = compare_surfaces(after, before, args.n_points)

    metrics = quantify_change(forward, backward, args.threshold)

    metrics["before_year"] = args.before
    metrics["after_year"] = args.after
    metrics["n_points"] = args.n_points
    metrics["runtime"] = perf_counter() - start

    print_metrics(metrics)

    prefix = f"C5_{args.before}_{args.after}"

    # save global measurements
    with open(OUTPUT / f"{prefix}_metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    # preserve local measurements for classification and visualization
    np.savez_compressed(OUTPUT / f"{prefix}_forward.npz", **forward)
    np.savez_compressed(OUTPUT / f"{prefix}_backward.npz", **backward)

    print(f"\nRuntime: {metrics['runtime']:.2f}s")
    print(f"Results saved to {OUTPUT}")


if __name__ == "__main__":
    main()