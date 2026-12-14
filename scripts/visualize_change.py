import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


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
    parser.add_argument("before", type=int)
    parser.add_argument("after", type=int)
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--mode", choices=["side-by-side", "overlay"], default="side-by-side")
    args = parser.parse_args()

    prefix = f"C5_{args.before}_{args.after}"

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