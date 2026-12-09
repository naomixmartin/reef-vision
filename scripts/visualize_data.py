import argparse
from pathlib import Path
from reefvision.io import load_mesh
from reefvision.visualization import visualize_meshes


DATA_DIR = Path("data/raw/C5")

FILES = {
    "2019": "C52019.ply",
    "2020": "C52020.ply",
    "2022": "C5_2022.ply",
}

COLORS = {
    "2019": [0.2, 0.5, 0.9],
    "2020": [0.9, 0.3, 0.2],
    "2022": [0.2, 0.8, 0.4],
}


def main():
    """Visualize selected reef survey dates."""
    parser = argparse.ArgumentParser()
    parser.add_argument("years", nargs="+", choices=list(FILES))
    args = parser.parse_args()

    meshes = []

    for year in args.years:
        mesh = load_mesh(DATA_DIR / FILES[year])
        mesh.paint_uniform_color(COLORS[year])
        meshes.append(mesh)

    visualize_meshes(meshes, title=f"Reef C5: {', '.join(args.years)}")


if __name__ == "__main__":
    main()
