import argparse
from reefvision.geometry.dataset import REEFS, mesh_paths
from reefvision.geometry.io import load_mesh
from reefvision.geometry.visualization import visualize_meshes


YEARS = [2019, 2020, 2022]

COLORS = {
    2019: [0.2, 0.5, 0.9],
    2020: [0.9, 0.3, 0.2],
    2022: [0.2, 0.8, 0.4],
}


def main():
    """Visualize selected reef survey dates."""
    parser = argparse.ArgumentParser()
    parser.add_argument("years", nargs="+", type=int, choices=YEARS)
    parser.add_argument("--reef", choices=REEFS, default="C5")
    args = parser.parse_args()

    paths = mesh_paths(args.reef)

    meshes = []

    for year in args.years:
        mesh = load_mesh(paths[year])
        mesh.paint_uniform_color(COLORS[year])
        meshes.append(mesh)

    visualize_meshes(meshes, title=f"Reef {args.reef}: {', '.join(map(str, args.years))}")


if __name__ == "__main__":
    main()
