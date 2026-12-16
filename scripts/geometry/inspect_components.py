import argparse
from pathlib import Path
import numpy as np
import open3d as o3d
from reefvision.geometry.io import load_mesh


FILES = {
    "2019": "C52019.ply",
    "2020": "C52020.ply",
    "2022": "C5_2022.ply",
}


def main():
    """Inspect disconnected mesh components."""
    parser = argparse.ArgumentParser()
    parser.add_argument("year", choices=list(FILES))
    args = parser.parse_args()

    mesh = load_mesh(Path("data/raw/C5") / FILES[args.year])

    # identify connected components
    labels, counts, areas = mesh.cluster_connected_triangles()
    labels = np.asarray(labels)
    counts = np.asarray(counts)
    areas = np.asarray(areas)

    # sort components by surface area
    order = np.argsort(areas)[::-1]

    print(f"Connected components: {len(counts):,}")
    print(f"Total surface area: {areas.sum():.6f}")
    print(f"Largest component: {100 * areas.max() / areas.sum():.6f}%")

    print(f"\n{'Component':>10} {'Triangles':>12} {'Area':>12} {'Area (%)':>12}")

    for i in order[:10]:
        print(f"{i:>10} {counts[i]:>12,} {areas[i]:>12.6f} "
              f"{100 * areas[i] / areas.sum():>12.6f}")

    # visualize main component in blue and remaining components in red
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    colors = np.tile([0.2, 0.5, 0.9], (len(vertices), 1))
    disconnected = triangles[labels != order[0]]
    colors[np.unique(disconnected)] = [1.0, 0.1, 0.1]

    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)

    o3d.visualization.draw_geometries(
        [mesh],
        window_name=f"C5 {args.year}: Connected components",
        width=1200,
        height=800,
        mesh_show_back_face=True,
    )


if __name__ == "__main__":
    main()
