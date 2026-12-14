import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs/experiments"

CONFIGS = ["original", "segmented", "isolated"]
PAIRS = ["2019–2020", "2020–2022", "2019–2022"]
DIFFICULTIES = ["small", "moderate", "large"]

COLORS = {
    "original": "#64748b",
    "segmented": "#2878b5",
    "isolated": "#29936b",
    "Initial": "#64748b",
    "RANSAC": "#2878b5",
    "ICP": "#29936b",
    "Custom RANSAC": "#2878b5",
    "Open3D RANSAC": "#e68a35",
    "small": "#29936b",
    "moderate": "#2878b5",
    "large": "#d65f5f"
}


def load_results(directory, name):
    """Load an experiment results file if available."""
    path = directory / name

    if not path.exists():
        print(f"Skipping missing file: {path}")
        return None

    return pd.read_csv(path)


def add_pairs(df, before="before", after="after"):
    """Add chronological temporal pair labels."""
    df = df.copy()
    df["pair"] = df[before].astype(str) + "–" + df[after].astype(str)
    return df


def format_axis(ax, title, ylabel):
    """Apply consistent axis formatting."""
    ax.set_title(title, fontweight="medium")
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_figure(fig, output, name, no_show):
    """Save a figure and optionally close it."""
    fig.tight_layout()
    path = output / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved: {path.name}")

    if no_show:
        plt.close(fig)


def grouped_bars(ax, data, title, ylabel, annotate=False):
    """Plot grouped bars using consistent category colors."""
    colors = [COLORS.get(column, "#64748b") for column in data.columns]

    data.plot.bar(ax=ax, color=colors, rot=0, width=0.75, edgecolor="none")

    format_axis(ax, title, ylabel)

    handles, labels = ax.get_legend_handles_labels()

    if handles:
        ax.legend(handles, [label.capitalize() if label in CONFIGS else label for label in labels], frameon=False, title=None)

    if annotate:
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3g", padding=3, fontsize=8)

        ax.set_ylim(top=ax.get_ylim()[1] * 1.12)


def configuration_bars(ax, data, title, ylabel):
    """Compare one metric across segmentation configurations."""
    data = data.reindex(CONFIGS)

    bars = ax.bar([name.capitalize() for name in data.index], data.values, color=[COLORS[name] for name in data.index], width=0.6)

    format_axis(ax, title, ylabel)
    ax.bar_label(bars, fmt="%.4g", padding=4, fontsize=9)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.15)


def pivot_configurations(df, metric):
    """Organize a metric by temporal pair and configuration."""
    data = df.pivot(index="pair", columns="configuration", values=metric)
    return data.reindex(index=PAIRS, columns=CONFIGS)


def plot_registration_stages(df, output, no_show):
    """Compare alignment before registration, after RANSAC, and after ICP."""
    # use the production registration configuration
    subset = df[df["configuration"] == "original"].set_index("pair").reindex(PAIRS)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    rmse = subset[["initial_rmse", "ransac_rmse", "icp_rmse"]].copy()
    overlap = subset[["initial_overlap", "ransac_overlap", "icp_overlap"]].copy()

    rmse.columns = ["Initial", "RANSAC", "ICP"]
    overlap.columns = ["Initial", "RANSAC", "ICP"]

    grouped_bars(axes[0], rmse, "Alignment error", "Symmetric RMSE")
    grouped_bars(axes[1], overlap, "Alignment overlap", "Overlap (%)")

    axes[1].set_ylim(0, 105)

    fig.suptitle("Temporal Registration Performance — Original Geometry", fontsize=14, fontweight="bold")

    save_figure(fig, output, "registration_stages", no_show)


def plot_segmentation_ablation(df, output, no_show):
    """Compare final alignment quality across geometry configurations."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    rmse = pivot_configurations(df, "icp_rmse")
    overlap = pivot_configurations(df, "icp_overlap")

    grouped_bars(axes[0], rmse, "Final alignment error", "Symmetric RMSE")
    grouped_bars(axes[1], overlap, "Final alignment overlap", "Overlap (%)")

    axes[1].set_ylim(0, 105)

    fig.suptitle("Effect of Seabed Removal and Reef Isolation", fontsize=14, fontweight="bold")

    save_figure(fig, output, "segmentation_ablation", no_show)


def plot_registration_efficiency(df, output, no_show):
    """Compare correspondence quality and computational cost."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    inliers = pivot_configurations(df, "ransac_inlier_ratio") * 100
    preparation = pivot_configurations(df, "preparation_time")
    registration = pivot_configurations(df, "registration_time")

    grouped_bars(axes[0], inliers, "Feature correspondence quality", "RANSAC inlier ratio (%)")
    grouped_bars(axes[1], preparation, "Point cloud preparation", "Runtime (s)")
    grouped_bars(axes[2], registration, "RANSAC and ICP registration", "Runtime (s)")

    fig.suptitle("Registration Efficiency by Geometry Configuration", fontsize=14, fontweight="bold")

    save_figure(fig, output, "registration_efficiency", no_show)


def plot_cycle_consistency(df, output, no_show):
    """Compare temporal cycle consistency across configurations."""
    df = df.set_index("configuration")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))

    configuration_bars(axes[0], df["cycle_rotation_error"], "Rotation consistency", "Rotation error (degrees)")
    configuration_bars(axes[1], df["cycle_translation_error"], "Translation consistency", "Translation error")
    configuration_bars(axes[2], df["cycle_point_rmse"], "Spatial consistency", "Point recovery RMSE")

    fig.suptitle("Temporal Registration Cycle Consistency", fontsize=14, fontweight="bold")

    save_figure(fig, output, "cycle_consistency", no_show)


def plot_transformation_differences(df, output, no_show):
    """Measure spatial displacement caused by geometry removal."""
    df = add_pairs(df)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    rotation = df.pivot(index="pair", columns="configuration", values="rotation_difference").reindex(index=PAIRS, columns=["segmented", "isolated"])

    displacement = df.pivot(index="pair", columns="configuration", values="point_displacement_rmse").reindex(index=PAIRS, columns=["segmented", "isolated"])

    grouped_bars(axes[0], rotation, "Rotation difference", "Angular difference (degrees)")
    grouped_bars(axes[1], displacement, "Spatial displacement", "Point displacement RMSE")

    # compare displacement against the fine voxel size
    axes[1].axhline(0.005, color="#d65f5f", linestyle="--", linewidth=1.5, label="Fine voxel size")
    axes[1].set_ylim(top=max(0.006, axes[1].get_ylim()[1]))
    axes[1].legend(frameon=False)

    fig.suptitle("Transformation Differences Relative to Original Geometry", fontsize=14, fontweight="bold")

    save_figure(fig, output, "transformation_differences", no_show)


def plot_open3d_benchmark(df, output, no_show):
    """Compare custom RANSAC against the Open3D implementation."""
    df = add_pairs(df, "reference_year", "moving_year")
    df = df.drop_duplicates(["pair", "method"], keep="last")

    methods = ["Custom RANSAC", "Open3D RANSAC"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    rmse = df.pivot(index="pair", columns="method", values="after_rmse").reindex(index=PAIRS, columns=methods)
    overlap = df.pivot(index="pair", columns="method", values="after_overlap").reindex(index=PAIRS, columns=methods) * 100
    runtime = df.pivot(index="pair", columns="method", values="ransac_seconds").reindex(index=PAIRS, columns=methods)

    grouped_bars(axes[0], rmse, "Alignment error", "Symmetric RMSE")
    grouped_bars(axes[1], overlap, "Alignment overlap", "Overlap (%)")
    grouped_bars(axes[2], runtime, "RANSAC runtime", "Runtime (s)")

    axes[1].set_ylim(0, 105)

    fig.suptitle("RANSAC Benchmark — Original Geometry", fontsize=14, fontweight="bold")

    save_figure(fig, output, "open3d_benchmark", no_show)


def plot_seed_stability(df, output, no_show):
    """Visualize registration error distributions across random seeds."""
    df = add_pairs(df, "reference_year", "moving_year")
    df = df.drop_duplicates(["pair", "seed"], keep="last")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    metrics = [
        ("after_rmse", "Alignment error distribution", "Symmetric RMSE", 1),
        ("after_overlap", "Alignment overlap distribution", "Overlap (%)", 100)
    ]

    for ax, (metric, title, ylabel, scale) in zip(axes, metrics):
        values = [df.loc[df["pair"] == pair, metric].dropna().values * scale for pair in PAIRS]

        boxes = ax.boxplot(values, patch_artist=True, widths=0.5, showmeans=True)

        for box in boxes["boxes"]:
            box.set_facecolor("#2878b5")
            box.set_alpha(0.6)

        ax.set_xticks(np.arange(1, len(PAIRS) + 1))
        ax.set_xticklabels(PAIRS)

        format_axis(ax, title, ylabel)

        # focus on variation rather than distance from zero
        combined = np.concatenate(values)

        if len(combined) > 0:
            minimum = combined.min()
            maximum = combined.max()
            margin = max((maximum - minimum) * 0.2, abs(maximum) * 0.002, 1e-8)
            ax.set_ylim(max(0, minimum - margin), maximum + margin)

    fig.suptitle("RANSAC Stability Across Random Seeds — Original Geometry", fontsize=14, fontweight="bold")

    save_figure(fig, output, "seed_stability", no_show)


def plot_transformation_recovery(df, output, no_show):
    """Compare known transformation recovery across difficulty levels."""
    df = df.drop_duplicates(["year", "difficulty"], keep="last")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    metrics = [
        ("rotation_error_degrees", "Rotation recovery", "Rotation error (degrees)"),
        ("translation_error", "Translation recovery", "Translation error"),
        ("point_rmse", "Spatial recovery", "Point recovery RMSE")
    ]

    for ax, (metric, title, ylabel) in zip(axes, metrics):
        data = df.pivot(index="year", columns="difficulty", values=metric).reindex(columns=DIFFICULTIES)

        grouped_bars(ax, data, title, ylabel)

    fig.suptitle("Known Transformation Recovery — Original Geometry", fontsize=14, fontweight="bold")

    save_figure(fig, output, "transformation_recovery", no_show)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    output = args.input / "registration_plots"
    output.mkdir(parents=True, exist_ok=True)

    # plot the complete registration pipeline and segmentation ablation
    ablation = load_results(args.input, "segmentation_registration/registration_results.csv")

    if ablation is not None:
        ablation = add_pairs(ablation)
        ablation = ablation.drop_duplicates(["pair", "configuration"], keep="last")

        plot_registration_stages(ablation, output, args.no_show)
        plot_segmentation_ablation(ablation, output, args.no_show)
        plot_registration_efficiency(ablation, output, args.no_show)

    # compare cycle consistency across geometry configurations
    cycles = load_results(args.input, "segmentation_registration/cycle_consistency.csv")

    if cycles is not None:
        cycles = cycles.drop_duplicates("configuration", keep="last")
        plot_cycle_consistency(cycles, output, args.no_show)

    # quantify transformation changes caused by segmentation
    differences = load_results(args.input, "segmentation_registration/transformation_differences.csv")

    if differences is not None:
        differences = differences.drop_duplicates(["before", "after", "configuration"], keep="last")
        plot_transformation_differences(differences, output, args.no_show)

    # retain useful algorithm validation experiments
    benchmark = load_results(args.input, "registration_benchmark.csv")

    if benchmark is not None:
        plot_open3d_benchmark(benchmark, output, args.no_show)

    stability = load_results(args.input, "registration_stability.csv")

    if stability is not None:
        plot_seed_stability(stability, output, args.no_show)

    recovery = load_results(args.input, "registration_recovery.csv")

    if recovery is not None:
        plot_transformation_recovery(recovery, output, args.no_show)

    print(f"\nPlots saved to {output}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()