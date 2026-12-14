import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcdefaults()
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.titlesize": 14,
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False
})


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs/experiments/icp/icp_evaluation.csv"
OUTPUT = ROOT / "outputs/experiments/icp/icp_plots"


def load_results(path):
    """Load and organize ICP evaluation results."""
    data = pd.read_csv(path)

    synthetic = data[data["experiment"] != "temporal"].copy()
    temporal = data[data["experiment"] == "temporal"].copy()

    synthetic["label"] = synthetic["reference_year"].astype(str) + " | " + (synthetic["removal_fraction"] * 100).astype(int).astype(str) + "% removal"
    temporal["label"] = temporal["reference_year"].astype(str) + "–" + temporal["moving_year"].astype(str)

    synthetic = synthetic.sort_values(["reference_year", "removal_fraction"])
    combined = pd.concat([synthetic, temporal], ignore_index=True)

    return synthetic, temporal, combined


def save_figure(fig, output, filename, show):
    """Save a figure and optionally display it."""
    fig.tight_layout()
    fig.savefig(output / filename, dpi=300, bbox_inches="tight")

    if not show:
        plt.close(fig)


def plot_recovery(synthetic, output, show):
    """Compare absolute point recovery error before and after ICP."""
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(synthetic))

    ax.bar(x - 0.19, synthetic["ransac_point_rmse"], 0.38, label="RANSAC")
    ax.bar(x + 0.19, synthetic["icp_point_rmse"], 0.38, label="RANSAC + ICP")

    ax.set_yscale("log")
    ax.set_xticks(x, synthetic["label"], rotation=35, ha="right")
    ax.set_ylabel("Point recovery RMSE (log scale)")
    ax.set_title("Rigid Transformation Recovery Before and After ICP")
    ax.grid(axis="y", alpha=0.25, which="both")
    ax.legend()

    save_figure(fig, output, "registration_accuracy.png", show)


def plot_improvement(synthetic, output, show):
    """Visualize the magnitude of absolute registration improvement."""
    fig, ax = plt.subplots(figsize=(10, 5))

    improvement = synthetic["ransac_point_rmse"] / synthetic["icp_point_rmse"]

    ax.barh(synthetic["label"], improvement)

    for i, value in enumerate(improvement):
        ax.text(value + improvement.max() * 0.015, i, f"{value:,.0f}×", va="center")

    ax.set_xlim(0, improvement.max() * 1.18)
    ax.set_xlabel("RANSAC RMSE / ICP RMSE")
    ax.set_title("Magnitude of Registration Accuracy Improvement")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)

    save_figure(fig, output, "recovery_improvement.png", show)


def plot_temporal(temporal, output, show):
    """Compare alignment error on actual temporal reef data."""
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(temporal))

    ax.bar(x - 0.18, temporal["ransac_alignment_rmse"], 0.36, label="RANSAC")
    ax.bar(x + 0.18, temporal["icp_alignment_rmse"], 0.36, label="RANSAC + ICP")

    for i, (_, row) in enumerate(temporal.iterrows()):
        height = max(row["ransac_alignment_rmse"], row["icp_alignment_rmse"])
        ax.text(i, height * 1.025, f"{row['alignment_improvement']:.2f}% reduction", ha="center", fontsize=10)

    ax.set_ylim(0, temporal["ransac_alignment_rmse"].max() * 1.18)
    ax.set_xticks(x, temporal["label"])
    ax.set_ylabel("Symmetric nearest-neighbor RMSE")
    ax.set_title("Temporal Reef Alignment Before and After ICP")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    save_figure(fig, output, "temporal_alignment.png", show)


def plot_runtime(data, output, show):
    """Visualize ICP runtime and convergence iterations."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    x = np.arange(len(data))

    axes[0].bar(x, data["icp_time"])
    axes[0].set_ylabel("Runtime (seconds)")
    axes[0].set_title("ICP Refinement Runtime")

    axes[1].bar(x, data["icp_iterations"])
    axes[1].set_ylabel("Iterations")
    axes[1].set_title("ICP Convergence Iterations")

    for ax in axes:
        ax.set_xticks(x, data["label"], rotation=45, ha="right")
        ax.grid(axis="y", alpha=0.25)

    save_figure(fig, output, "computational_performance.png", show)


def plot_fitness(data, output, show):
    """Visualize the proportion of accepted ICP correspondences."""
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(data))

    ax.bar(x, data["icp_fitness"] * 100)
    ax.set_xticks(x, data["label"], rotation=40, ha="right")
    ax.set_ylabel("Accepted source correspondences (%)")
    ax.set_ylim(0, 105)
    ax.set_title("ICP Correspondence Fitness")
    ax.grid(axis="y", alpha=0.25)

    save_figure(fig, output, "correspondence_fitness.png", show)


def print_summary(synthetic, temporal, data):
    """Print aggregate registration refinement statistics."""
    improvement = synthetic["ransac_point_rmse"] / synthetic["icp_point_rmse"]

    print("\nGROUND-TRUTH RECOVERY")
    print(f"Trials: {len(synthetic)}")
    print(f"Mean RANSAC RMSE: {synthetic['ransac_point_rmse'].mean():.9f}")
    print(f"Mean ICP RMSE: {synthetic['icp_point_rmse'].mean():.9f}")
    print(f"Mean improvement: {synthetic['recovery_improvement'].mean():.4f}%")
    print(f"Minimum improvement: {synthetic['recovery_improvement'].min():.4f}%")
    print(f"Maximum improvement: {synthetic['recovery_improvement'].max():.4f}%")
    print(f"Minimum error reduction factor: {improvement.min():.2f}x")
    print(f"Maximum error reduction factor: {improvement.max():.2f}x")

    print("\nTEMPORAL REGISTRATION")
    print(f"Trials: {len(temporal)}")
    print(f"Mean RANSAC alignment RMSE: {temporal['ransac_alignment_rmse'].mean():.6f}")
    print(f"Mean ICP alignment RMSE: {temporal['icp_alignment_rmse'].mean():.6f}")
    print(f"Mean alignment improvement: {temporal['alignment_improvement'].mean():.4f}%")

    print("\nCOMPUTATIONAL PERFORMANCE")
    print(f"Converged: {data['icp_converged'].sum()}/{len(data)}")
    print(f"Mean iterations: {data['icp_iterations'].mean():.2f}")
    print(f"Minimum iterations: {data['icp_iterations'].min()}")
    print(f"Maximum iterations: {data['icp_iterations'].max()}")
    print(f"Mean ICP runtime: {data['icp_time'].mean():.4f}s")
    print(f"Minimum ICP runtime: {data['icp_time'].min():.4f}s")
    print(f"Maximum ICP runtime: {data['icp_time'].max():.4f}s")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=True)

    synthetic, temporal, data = load_results(args.input)
    show = not args.no_show

    plot_recovery(synthetic, args.output, show)
    plot_improvement(synthetic, args.output, show)
    plot_temporal(temporal, args.output, show)
    plot_runtime(data, args.output, show)
    plot_fitness(data, args.output, show)

    print_summary(synthetic, temporal, data)

    print(f"\nFigures saved to {args.output}")

    if show:
        plt.show()


if __name__ == "__main__":
    main()