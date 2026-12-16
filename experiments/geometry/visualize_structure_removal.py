import argparse
from pathlib import Path

import numpy as np
import open3d as o3d

from reefvision.geometry.io import load_mesh
from reefvision.geometry.remove_structure import remove_geometry, select_removal_centers


ROOT = Path(__file__).resolve().parents[2]

MESH_PATHS = {
    2019: ROOT / "data/raw/C5/C52019.ply",
    2020: ROOT / "data/raw/C5/C52020.ply",
    2022: ROOT / "data/raw/C5/C5_2022.ply"
}


def make_mesh(vertices, triangles, color):
    """Construct a colored mesh for visualization."""
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(triangles)
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color(color)
    return mesh


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("year", type=int, choices=[2019, 2020, 2022])
    parser.add_argument("--fraction", type=float, default=0.30)
    parser.add_argument("--n-regions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show-removed", action="store_true")
    args = parser.parse_args()

    mesh = load_mesh(MESH_PATHS[args.year])

    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()

    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    normals = np.asarray(mesh.vertex_normals)

    # reproduce the experimental removal configuration
    centers = select_removal_centers(vertices, triangles, args.n_regions, args.seed, 0.25)
    result = remove_geometry(vertices, triangles, normals, args.fraction, center=centers)

    # construct original and damaged meshes
    original = make_mesh(vertices, triangles, [0.65, 0.65, 0.65])
    damaged = make_mesh(result["vertices"], result["triangles"], [0.65, 0.65, 0.65])

    # separate the meshes for side-by-side visualization
    width = np.ptp(vertices[:, 0])
    offset = np.array([width * 1.2, 0, 0])
    damaged.translate(offset)

    geometries = [original, damaged]

    # optionally highlight removed geometry
    if args.show_removed and len(result["removed_triangles"]) > 0:
        indices, inverse = np.unique(result["removed_triangles"], return_inverse=True)
        removed = make_mesh(vertices[indices], inverse.reshape(-1, 3), [0.9, 0.15, 0.15])
        removed.translate(offset)
        geometries.append(removed)

    print(f"Survey year: {args.year}")
    print(f"Removal seed: {args.seed}")
    print(f"Removal centers: {args.n_regions}")
    print(f"Target removal: {args.fraction * 100:.2f}%")
    print(f"Actual removal: {result['actual_fraction'] * 100:.4f}%")
    print(f"Removal by region (%): {result['region_fractions'] * 100}")
    print(f"Original triangles: {len(triangles):,}")
    print(f"Retained triangles: {len(result['triangles']):,}")
    print(f"Removed triangles: {len(result['removed_triangles']):,}")

    title = f"C5 {args.year} | {args.n_regions} regions | {args.fraction * 100:.0f}% removal"
    o3d.visualization.draw_geometries(geometries, window_name=title, width=1600, height=900, mesh_show_back_face=True, front=[0, 0, 1], up=[0, 1, 0])


if __name__ == "__main__":
    main()