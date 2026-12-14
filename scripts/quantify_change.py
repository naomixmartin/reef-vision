import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from reefvision.io import load_mesh
from reefvision.dataset import REEFS
from reefvision.structural_change import compare_surfaces, quantify_change


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed/C5/isolated/reference_2019"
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


def evaluate_pair(args):
    """Quantify structural changes between two isolated reef meshes."""
    INPUT = ROOT / "data/processed" / args.reef / "isolated/reference_2019"
    OUTPUT = ROOT / "outputs/quantification" / args.reef
    OUTPUT.mkdir(parents=True, exist_ok=True)

    before = load_mesh(INPUT / f"{args.reef}_{args.before}_to_2019_reef.ply")
    after = load_mesh(INPUT / f"{args.reef}_{args.after}_to_2019_reef.ply")

    if args.inspect_topology:
        inspect_mesh(before, args.before)
        inspect_mesh(after, args.after)

    start = perf_counter()

    print(f"\nComparing {args.before} to {args.after}", flush=True)

    forward = compare_surfaces(before, after, args.n_points)
    backward = compare_surfaces(after, before, args.n_points)

    metrics = quantify_change(forward, backward, args.threshold)

    metrics["reef"] = args.reef
    metadata = [json.loads((INPUT / f"{args.reef}_{year}_to_2019_isolation.json").read_text()) for year in (args.before, args.after)]
    metrics["geometry"] = "isolated_reef" if all(m.get("segmentation_success", True) for m in metadata) else "full_mesh_fallback"
    metrics["before_year"] = args.before
    metrics["after_year"] = args.after
    metrics["n_points"] = args.n_points
    metrics["runtime"] = perf_counter() - start

    print_metrics(metrics)

    prefix = f"{args.reef}_{args.before}_{args.after}"

    # save global measurements
    with open(OUTPUT / f"{prefix}_metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    # preserve local measurements for classification and visualization
    np.savez_compressed(OUTPUT / f"{prefix}_forward.npz", **forward)
    np.savez_compressed(OUTPUT / f"{prefix}_backward.npz", **backward)

    print(f"\nRuntime: {metrics['runtime']:.2f}s")
    print(f"Results saved to {OUTPUT}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reef", choices=REEFS, default="C5")
    parser.add_argument("before", type=int, choices=YEARS, nargs="?")
    parser.add_argument("after", type=int, choices=YEARS, nargs="?")
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--n-points", type=int, default=500_000)
    parser.add_argument("--inspect-topology", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--no-show", action="store_true", help="Accepted for compatibility; plots are always saved without GUI windows.")
    args = parser.parse_args()

    if (args.before is None) != (args.after is None):
        parser.error("Provide both years or neither")

    if args.before is not None and args.before >= args.after:
        parser.error("The earlier year must precede the later year")

    if args.threshold <= 0 or args.n_points <= 0:
        parser.error("Threshold and sample count must be positive")

    pairs = [(2019, 2020), (2020, 2022), (2019, 2022)] if args.before is None else [(args.before, args.after)]

    for args.before, args.after in pairs:
        evaluate_pair(args)

    if len(pairs) > 1 and not args.no_plots:
        from experiments.plot_structural_change import generate_plots

        output = ROOT / "outputs/quantification" / args.reef
        generate_plots(output, output / "plots")


if __name__ == "__main__":
    main()
