import argparse
import json
from pathlib import Path

import numpy as np
from reefvision.geometry.dataset import REEFS


ROOT = Path(__file__).resolve().parents[2]
MATCHED = [0.65, 0.65, 0.65]
EARLIER = [0.9, 0.15, 0.15]
LATER = [0.15, 0.75, 0.25]


def load_change_data(path, threshold, change_color):
    """Load saved surface samples and color unmatched geometry."""
    with np.load(path) as data:
        points = data["points"]
        distances = data["distances"]

    colors = np.tile(MATCHED, (len(points), 1))
    colors[distances > threshold] = change_color

    return points, colors


def create_change_cloud(points, colors):
    """Create an Open3D point cloud for interactive visualization."""
    import open3d as o3d

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.colors = o3d.utility.Vector3dVector(colors)

    return cloud


def project_points(points, view):
    """Project points orthographically using a fixed camera orientation."""
    elevation = np.deg2rad(90 if view == "top" else 45)
    right = np.array([1.0, 0.0, 0.0])
    up = np.array([0.0, np.sin(elevation), np.cos(elevation)])
    depth = np.cross(right, up)

    return points @ right, points @ up, points @ depth


def draw_points(ax, projected, colors):
    """Draw farther points first so nearer geometry remains visible."""
    x, y, depth = projected
    order = np.argsort(depth)
    ax.scatter(x[order], y[order], c=colors[order], s=0.35, linewidths=0, edgecolors="none")


def save_figure(before, after, args, path):
    """Export a labeled structural change figure without an Open3D window."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # use a common camera and spatial extent for both survey years
    before_projected = project_points(before[0], args.view)
    after_projected = project_points(after[0], args.view)
    x_min = min(before_projected[0].min(), after_projected[0].min())
    x_max = max(before_projected[0].max(), after_projected[0].max())
    y_min = min(before_projected[1].min(), after_projected[1].min())
    y_max = max(before_projected[1].max(), after_projected[1].max())
    margin = max(x_max - x_min, y_max - y_min, 1e-6) * 0.05

    if args.mode == "side-by-side":
        fig, axes = plt.subplots(1, 2, figsize=(12, 7), facecolor="white")
        draw_points(axes[0], before_projected, before[1])
        draw_points(axes[1], after_projected, after[1])
        axes[0].set_title(str(args.before), fontsize=15)
        axes[1].set_title(str(args.after), fontsize=15)
    else:
        fig, ax = plt.subplots(figsize=(8, 7), facecolor="white")
        axes = [ax]
        combined = tuple(np.concatenate((a, b)) for a, b in zip(before_projected, after_projected))
        draw_points(ax, combined, np.concatenate((before[1], after[1])))

    for ax in axes:
        ax.set_xlim(x_min - margin, x_max + margin)
        ax.set_ylim(y_min - margin, y_max + margin)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()

    handles = [Line2D([], [], marker="o", linestyle="none", color=color, label=label, markersize=7) for color, label in [(MATCHED, "Matched geometry"), (EARLIER, "Unmatched earlier geometry"), (LATER, "Unmatched later geometry")]]
    fig.suptitle(f"{args.reef}: Structural change, {args.before}–{args.after}", fontsize=17, y=0.96)
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.065))
    fig.text(0.5, 0.035, f"{args.geometry.replace('_', ' ').capitalize()} | Threshold: {args.threshold:g} coordinate units | {args.view.capitalize()} view", ha="center", fontsize=10)
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.15, top=0.89, wspace=0.025)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=250, facecolor="white")
    plt.close(fig)
    print(f"Saved: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reef", choices=REEFS, default="C5")
    parser.add_argument("before", type=int)
    parser.add_argument("after", type=int)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--mode", choices=["side-by-side", "overlay"], default="side-by-side")
    parser.add_argument("--save", action="store_true", help="Export a PNG instead of opening the interactive viewer.")
    parser.add_argument("--view", choices=["top", "oblique"], default="top", help="Camera orientation for PNG export.")
    parser.add_argument("--output", type=Path, help="Optional PNG destination.")
    args = parser.parse_args()

    directory = ROOT / "outputs/quantification" / args.reef
    prefix = f"{args.reef}_{args.before}_{args.after}"

    with open(directory / f"{prefix}_metrics.json") as file:
        metrics = json.load(file)

    if metrics.get("geometry") not in ("registered_full", "largest_only", "segmented_reef", "isolated_reef", "full_mesh_fallback"):
        raise ValueError("Unknown quantification geometry")

    args.geometry = metrics["geometry"]

    if args.threshold is None:
        args.threshold = metrics["threshold"]

    before = load_change_data(directory / f"{prefix}_forward.npz", args.threshold, EARLIER)
    after = load_change_data(directory / f"{prefix}_backward.npz", args.threshold, LATER)

    print(f"Earlier: {args.before}")
    print(f"Later: {args.after}")
    print("Gray: matched geometry")
    print("Red: unmatched earlier geometry")
    print("Green: unmatched later geometry")
    print(f"Distance threshold: {args.threshold}")

    if args.save:
        suffix = "" if args.view == "top" else f"_{args.view}"
        if args.mode == "overlay":
            suffix += "_overlay"
        if args.threshold != metrics["threshold"]:
            suffix += f"_threshold_{args.threshold:g}"
        path = ROOT / "results/geometry/quantification" / args.reef / "figures" / f"{args.before}_{args.after}_change{suffix}.png"
        save_figure(before, after, args, args.output or path)
        return

    import open3d as o3d

    before = create_change_cloud(*before)
    after = create_change_cloud(*after)

    if args.mode == "side-by-side":
        # separate clouds along the x-axis
        offset = before.get_max_bound()[0] - after.get_min_bound()[0] + 0.2
        after.translate([offset, 0, 0])

    o3d.visualization.draw_geometries([before, after], window_name=f"Structural Change: {args.reef} {args.before}-{args.after}", width=1400, height=900)


if __name__ == "__main__":
    main()
