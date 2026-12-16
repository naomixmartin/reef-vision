import argparse
from pathlib import Path

import numpy as np
import open3d as o3d

from reefvision.geometry.dataset import REEFS
from reefvision.geometry.io import load_mesh, load_point_cloud


ROOT = Path(__file__).resolve().parents[2]


YEARS = [2019, 2020, 2022]

COLORS = {
    2019: [0.2, 0.5, 0.9],
    2020: [0.9, 0.3, 0.2],
    2022: [0.2, 0.8, 0.4]
}


def get_geometry(year, reference, mode, directory, reef):
    """Load registered geometry for visualization."""
    prefix = f"{reef}_{year}_to_{reference}"

    if mode == "mesh":
        geometry = load_mesh(directory / f"{prefix}.ply")
    else:
        data = load_point_cloud(directory / f"{prefix}.npz")

        geometry = o3d.geometry.PointCloud()
        geometry.points = o3d.utility.Vector3dVector(data["points"])

    geometry.paint_uniform_color(COLORS[year])

    return geometry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("years", nargs="+", type=int, choices=YEARS)
    parser.add_argument("--reference", type=int, choices=YEARS, default=2019)
    parser.add_argument("--mode", choices=["mesh", "cloud"], default="mesh")
    parser.add_argument("--reef", choices=REEFS, default="C5")
    parser.add_argument("--input", type=Path, default=None)
    args = parser.parse_args()

    directory = args.input if args.input is not None else ROOT / "data/processed" / args.reef / "registered"
    reference_dir = f"reference_{args.reference}"
    if directory.name != reference_dir:
        directory = directory / reference_dir
    geometries = []

    for year in args.years:
        geometry = get_geometry(year, args.reference, args.mode, directory, args.reef)
        geometries.append(geometry)

        print(f"{year}: color {COLORS[year]}")

    # add a coordinate frame at the shared origin
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.25, origin=np.zeros(3))
    geometries.append(frame)

    title = f"Registered reef {args.reef}: " + ", ".join(map(str, args.years))

    o3d.visualization.draw_geometries(geometries, window_name=title, width=1200, height=800, mesh_show_back_face=True)


if __name__ == "__main__":
    main()
