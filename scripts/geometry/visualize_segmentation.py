import argparse
from pathlib import Path

import open3d as o3d

from reefvision.geometry.dataset import REEFS
from reefvision.geometry.io import load_mesh


ROOT = Path(__file__).resolve().parents[2]


YEARS = [2019, 2020, 2022]


def load_segmented_meshes(year, directory, mode, reef):
    """Load and color the selected segmentation components."""
    prefix = directory / f"{reef}_{year}_to_2019"
    geometries = []

    if mode in ["segmentation", "reef"]:
        reef = load_mesh(f"{prefix}_reef.ply")
        reef.paint_uniform_color([0.65, 0.65, 0.65])
        geometries.append(reef)

    if mode in ["segmentation", "seabed"]:
        seabed = load_mesh(f"{prefix}_seabed.ply")
        seabed.paint_uniform_color([0.9, 0.15, 0.15])
        geometries.append(seabed)

    return geometries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("years", nargs="+", type=int, choices=YEARS)
    parser.add_argument("--mode", choices=["segmentation", "reef", "seabed"], default="segmentation")
    parser.add_argument("--reef", choices=REEFS, default="C5")
    parser.add_argument("--input", type=Path, default=None)
    args = parser.parse_args()

    directory = args.input if args.input is not None else ROOT / "data/processed" / args.reef / "segmented"
    if directory.name != "reference_2019":
        directory = directory / "reference_2019"

    geometries = []
    next_x = None

    for year in args.years:
        meshes = load_segmented_meshes(year, directory, args.mode, args.reef)

        min_x = min(mesh.get_min_bound()[0] for mesh in meshes)
        max_x = max(mesh.get_max_bound()[0] for mesh in meshes)

        # arrange consecutive years from left to right
        if next_x is not None:
            offset = next_x - min_x

            for mesh in meshes:
                mesh.translate([offset, 0, 0])

            max_x += offset

        next_x = max_x + 0.3
        geometries.extend(meshes)

    print(f"Years from left to right: {args.years}")
    print("Gray: retained reef")
    print("Red: classified seabed")

    o3d.visualization.draw_geometries(geometries, window_name=f"{args.reef} Seabed Segmentation", width=1600, height=900, mesh_show_back_face=True)


if __name__ == "__main__":
    main()
