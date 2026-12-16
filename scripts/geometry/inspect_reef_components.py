import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o3d

from reefvision.geometry.io import load_mesh
from reefvision.geometry.seabed_segmentation import extract_mesh


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/processed/C5/segmented/reference_2019"

YEARS = [2019, 2020, 2022]


def inspect_components(mesh, top_k=20):
    """Identify connected triangle components and report their surface areas."""
    start = perf_counter()

    labels, counts, areas = mesh.cluster_connected_triangles()

    labels = np.asarray(labels)
    counts = np.asarray(counts)
    areas = np.asarray(areas)

    # rank components by surface area rather than triangle count
    order = np.argsort(areas)[::-1]
    total_area = areas.sum()

    print(f"\nTotal components: {len(areas):,}")
    print(f"Total surface area: {total_area:.6f}")
    print(f"Largest component percentage: {100 * areas[order[0]] / total_area:.2f}%")

    print(f"\n{'Rank':>6} {'ID':>8} {'Triangles':>12} {'Area':>12} {'Area %':>10}")
    print("-" * 54)

    for rank, index in enumerate(order[:top_k], start=1):
        print(f"{rank:>6} {index:>8} {counts[index]:>12,} {areas[index]:>12.6f} {100 * areas[index] / total_area:>9.2f}%")

    print(f"\nClustering runtime: {perf_counter() - start:.2f}s")

    return labels, counts, areas, order


def visualize_components(mesh, labels, order, top_k=20):
    """Visualize the largest connected components using distinct colors."""
    rng = np.random.default_rng(42)

    geometries = []

    for rank, index in enumerate(order[:top_k]):
        component = extract_mesh(mesh, labels == index)

        # color the main reef gray and other components randomly
        color = [0.65, 0.65, 0.65] if rank == 0 else rng.uniform(0.15, 0.95, size=3)

        component.paint_uniform_color(color)
        geometries.append(component)

        print(f"Rank {rank + 1}: component {index}, RGB {np.round(color, 2)}")

    # display remaining small components in dark gray
    remaining_mask = ~np.isin(labels, order[:top_k])

    if remaining_mask.any():
        remaining = extract_mesh(mesh, remaining_mask)
        remaining.paint_uniform_color([0.25, 0.25, 0.25])
        geometries.append(remaining)

    o3d.visualization.draw_geometries(geometries, window_name="Reef Connected Components", width=1400, height=900, mesh_show_back_face=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("year", type=int, choices=YEARS)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    mesh = load_mesh(INPUT / f"C5_{args.year}_to_2019_reef.ply")

    print(f"\nInspecting reef components: {args.year}")

    labels, counts, areas, order = inspect_components(mesh, args.top_k)

    if not args.no_show:
        visualize_components(mesh, labels, order, args.top_k)


if __name__ == "__main__":
    main()