import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from reefvision.dataset import REEFS


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs/quantification/C5"


def create_change_cloud(data, threshold, change_color):
    """Create a point cloud highlighting unmatched surface geometry."""
    points = data["points"]
    distances = data["distances"]

    # assign gray to matched geometry
    colors = np.tile([0.65, 0.65, 0.65], (len(points), 1))

    # highlight unmatched geometry
    changed = distances > threshold
    colors[changed] = change_color

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.colors = o3d.utility.Vector3dVector(colors)

    return cloud


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reef", choices=REEFS, default="C5")
    parser.add_argument("before", type=int)
    parser.add_argument("after", type=int)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--mode", choices=["side-by-side", "overlay"], default="side-by-side")
    args = parser.parse_args()

    INPUT = ROOT / "outputs/quantification" / args.reef
    prefix = f"{args.reef}_{args.before}_{args.after}"

    with open(INPUT / f"{prefix}_metrics.json") as file:
        metrics = json.load(file)

    if metrics.get("geometry") != "isolated_reef":
        raise ValueError("Run quantification on the isolated reef meshes first")

    if args.threshold is None:
        args.threshold = metrics["threshold"]

    with np.load(INPUT / f"{prefix}_forward.npz") as forward:
        before = create_change_cloud(forward, args.threshold, [0.9, 0.15, 0.15])

    with np.load(INPUT / f"{prefix}_backward.npz") as backward:
        after = create_change_cloud(backward, args.threshold, [0.15, 0.75, 0.25])

    if args.mode == "side-by-side":
        # separate clouds along the x-axis
        offset = before.get_max_bound()[0] - after.get_min_bound()[0] + 0.2
        after.translate([offset, 0, 0])

    print(f"Left/earlier: {args.before}")
    print(f"Right/later: {args.after}")
    print("Gray: matched geometry")
    print("Red: unmatched earlier geometry")
    print("Green: unmatched later geometry")
    print(f"Distance threshold: {args.threshold}")

    o3d.visualization.draw_geometries(
        [before, after],
        window_name=f"Structural Change: {args.before}-{args.after}",
        width=1400,
        height=900
    )


if __name__ == "__main__":
    main()
