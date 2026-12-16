import argparse
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import pandas as pd

from reefvision.geometry.io import load_mesh
from reefvision.geometry.remove_structure import remove_geometry
from reefvision.geometry.structural_change import compare_surfaces, quantify_change


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/processed/C5/isolated/reference_2019"
OUTPUT = ROOT / "outputs/experiments/quantification_validation"
YEARS = [2019, 2020, 2022]
FRACTIONS = [0.3, 0.5]
THRESHOLDS = [0.01, 0.02, 0.03, 0.05]


def evaluate_case(mesh, year, fraction, n_points):
    """Measure unmatched surface estimation against known triangle removal."""
    start = perf_counter()
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()

    damaged = remove_geometry(np.asarray(mesh.vertices), np.asarray(mesh.triangles), np.asarray(mesh.vertex_normals), fraction, seed=42)
    retained = o3d.geometry.TriangleMesh()
    retained.vertices = o3d.utility.Vector3dVector(damaged["vertices"])
    retained.triangles = o3d.utility.Vector3iVector(damaged["triangles"])
    retained.vertex_normals = o3d.utility.Vector3dVector(damaged["vertex_normals"])

    forward = compare_surfaces(mesh, retained, n_points)
    backward = compare_surfaces(retained, mesh, n_points)
    truth = float(damaged["removed_area"])
    original = float(damaged["original_area"])
    runtime = perf_counter() - start
    rows = []

    # reuse the same sampled distances at every threshold
    for threshold in THRESHOLDS:
        metrics = quantify_change(forward, backward, threshold)
        estimate = metrics["unmatched_before_area"]
        error = estimate - truth
        rows.append({
            "year": year,
            "target_fraction": fraction,
            "seed": 42,
            "n_points": n_points,
            "threshold": threshold,
            "original_area": original,
            "actual_removed_area": truth,
            "actual_removed_pct": 100 * truth / original,
            "estimated_removed_area": estimate,
            "estimated_removed_pct": 100 * estimate / original,
            "signed_error_area": error,
            "absolute_error_area": abs(error),
            "absolute_error_percentage_points": 100 * abs(error) / original,
            "relative_absolute_error_pct": 100 * abs(error) / truth,
            "false_added_area": metrics["unmatched_after_area"],
            "false_added_pct": metrics["unmatched_after_pct"],
            "net_area_loss": -metrics["net_area_change"],
            "case_runtime_seconds": runtime,
        })

    return rows


def plot_results(data, output):
    """Plot removal estimates and threshold sensitivity."""
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    selected = data[np.isclose(data["threshold"], 0.02)]
    for year, group in selected.groupby("year"):
        axes[0].scatter(group["actual_removed_pct"], group["estimated_removed_pct"], label=str(year), s=55)
    axes[0].plot([0, 55], [0, 55], "--", color="gray", label="Exact estimate")
    axes[0].set(xlabel="Actual removed area (%)", ylabel="Estimated unmatched area (%)", title="Removal estimation at threshold 0.02", xlim=(0, 55), ylim=(0, 55))
    axes[0].legend()

    for fraction, group in data.groupby("target_fraction"):
        stats = group.groupby("threshold")["absolute_error_percentage_points"].agg(["mean", "min", "max"])
        axes[1].plot(stats.index, stats["mean"], marker="o", label=f"{fraction:.0%} removal")
        axes[1].fill_between(stats.index.to_numpy(), stats["min"].to_numpy(), stats["max"].to_numpy(), alpha=0.15)
    axes[1].set(xlabel="Distance threshold (coordinate units)", ylabel="Absolute error (percentage points)", title="Threshold sensitivity", xticks=THRESHOLDS)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / "quantification_validation.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-points", type=int, default=500_000)
    args = parser.parse_args()
    if args.n_points <= 0:
        parser.error("Sample count must be positive")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for year in YEARS:
        mesh = load_mesh(INPUT / f"C5_{year}_to_2019_reef.ply")
        for fraction in FRACTIONS:
            print(f"Evaluating {year}, {fraction:.0%} removal", flush=True)
            case = evaluate_case(mesh, year, fraction, args.n_points)
            rows.extend(case)
            selected = next(row for row in case if row["threshold"] == 0.02)
            print(f"Actual: {selected['actual_removed_pct']:.2f}%, estimated: {selected['estimated_removed_pct']:.2f}%, runtime: {selected['case_runtime_seconds']:.2f}s", flush=True)

    data = pd.DataFrame(rows)
    data.to_csv(OUTPUT / "quantification_validation.csv", index=False)
    summary = data.groupby("threshold", as_index=False).agg(mean_absolute_error_pp=("absolute_error_percentage_points", "mean"), max_absolute_error_pp=("absolute_error_percentage_points", "max"), mean_relative_error_pct=("relative_absolute_error_pct", "mean"), mean_false_added_pct=("false_added_pct", "mean"))
    summary.to_csv(OUTPUT / "threshold_summary.csv", index=False)
    plot_results(data, OUTPUT)
    print(summary.to_string(index=False))
    print(f"Results saved to {OUTPUT}")


if __name__ == "__main__":
    main()
