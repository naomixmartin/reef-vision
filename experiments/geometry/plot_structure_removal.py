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


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "outputs/experiments/structure_removal/structure_removal_3_regions.csv"
OUTPUT = ROOT / "outputs/experiments/structure_removal/structure_removal_plots"

COLORS = {2019: "tab:blue", 2020: "tab:orange", 2022: "tab:green"}
MARKERS = {2019: "o", 2020: "s", 2022: "^"}

ACCURACY_METRICS = [
    ("point_rmse", "Point recovery RMSE", "Distance"),
    ("rotation_error", "Rotation error", "Degrees"),
    ("translation_error", "Translation error", "Distance"),
    ("point_p95", "95th percentile point error", "Distance")
]

REGISTRATION_METRICS = [
    ("inlier_ratio", "Correspondence inlier ratio", "Percentage (%)"),
    ("inlier_rmse", "Inlier RMSE", "Distance"),
    ("iterations", "RANSAC iterations", "Iterations"),
    ("ransac_time", "RANSAC runtime", "Seconds")
]

RUNTIME_METRICS = [
    ("preprocessing_time", "Preprocessing runtime", "Seconds"),
    ("extraction_time", "FPFH extraction runtime", "Seconds"),
    ("matching_time", "Feature matching runtime", "Seconds"),
    ("total_time", "Total source registration runtime", "Seconds")
]


def load_results(path):
    """Load and prepare structure removal experiment results."""
    data = pd.read_csv(path)

    # normalize boolean values
    data["success"] = data["success"].astype(str).str.lower().map({"true": True, "false": False})

    if data["success"].isna().any():
        raise ValueError("Invalid registration success values")

    # use target fractions to group experimental conditions
    data["removal_pct"] = data["target_fraction"] * 100
    data["actual_removal_pct"] = data["actual_fraction"] * 100
    data["inlier_ratio"] *= 100
    data["return_rate"] = data["success"].astype(float) * 100

    # calculate total source registration runtime
    time_columns = ["preprocessing_time", "extraction_time", "matching_time", "ransac_time"]
    data["total_time"] = data[time_columns].sum(axis=1, min_count=len(time_columns))

    # exclude failed registrations from accuracy statistics
    accuracy_columns = ["point_rmse", "rotation_error", "translation_error", "point_p95", "point_max", "inlier_rmse", "inlier_ratio"]
    data.loc[~data["success"], accuracy_columns] = np.nan

    return data


def plot_metric(ax, data, metric, title, ylabel):
    """Plot individual trials and mean performance by survey year."""
    for year in sorted(data["year"].unique()):
        subset = data[data["year"] == year]
        color = COLORS.get(year, "gray")
        marker = MARKERS.get(year, "o")

        # calculate statistics across removal locations
        grouped = subset.groupby("removal_pct")[metric]
        mean = grouped.mean()
        std = grouped.std(ddof=0)

        x = mean.index.to_numpy()
        y = mean.to_numpy()
        error = std.to_numpy()

        # plot individual experimental trials
        ax.scatter(subset["removal_pct"], subset[metric], color=color, alpha=0.25, s=24)

        # plot mean and standard deviation
        ax.plot(x, y, color=color, marker=marker, linewidth=2, markersize=6, label=str(year))
        ax.fill_between(x, np.maximum(y - error, 0), y + error, color=color, alpha=0.12)

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Surface area removed (%)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(sorted(data["removal_pct"].unique()))
    ax.grid(alpha=0.2)
    ax.legend(title="Survey year")

    if metric in ["inlier_ratio", "return_rate"]:
        ax.set_ylim(0, 105)
    else:
        ax.set_ylim(bottom=0)


def plot_metrics(data, metrics, title, filename, output):
    """Generate a figure containing four related evaluation metrics."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for ax, (metric, subtitle, ylabel) in zip(axes.flat, metrics):
        plot_metric(ax, data, metric, subtitle, ylabel)

    fig.suptitle(title, fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output / filename, dpi=300, bbox_inches="tight")


def plot_aggregate(data, output):
    """Plot aggregate registration performance across all survey years."""
    metrics = [
        ("point_rmse", "Point recovery RMSE", "Distance"),
        ("rotation_error", "Rotation error", "Degrees"),
        ("inlier_ratio", "Correspondence inlier ratio", "Percentage (%)"),
        ("return_rate", "Registration return rate", "Percentage (%)")
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for ax, (metric, title, ylabel) in zip(axes.flat, metrics):
        grouped = data.groupby("removal_pct")[metric]

        mean = grouped.mean()
        std = grouped.std(ddof=0)

        x = mean.index.to_numpy()
        y = mean.to_numpy()
        error = std.to_numpy()

        ax.scatter(data["removal_pct"], data[metric], color="tab:blue", alpha=0.2, s=25)
        ax.plot(x, y, color="tab:blue", marker="o", linewidth=2.5, label="Mean")
        ax.fill_between(x, np.maximum(y - error, 0), y + error, color="tab:blue", alpha=0.15, label="±1 SD")

        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Surface area removed (%)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.grid(alpha=0.2)
        ax.legend()

        if metric in ["inlier_ratio", "return_rate"]:
            ax.set_ylim(0, 105)
        else:
            ax.set_ylim(bottom=0)

    fig.suptitle("Registration robustness to structural removal — All survey years", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output / "aggregate_performance.png", dpi=300, bbox_inches="tight")


def plot_removal_locations(data, output):
    """Compare registration accuracy across individual removal locations."""
    years = sorted(data["year"].unique())
    fig, axes = plt.subplots(1, len(years), figsize=(5 * len(years), 5), squeeze=False, sharey=True)

    for ax, year in zip(axes.flat, years):
        subset = data[data["year"] == year]
        control = subset[subset["removal_pct"] == 0]

        for seed in sorted(subset["removal_seed"].unique()):
            trials = subset[(subset["removal_seed"] == seed) & (subset["removal_pct"] > 0)]

            # include the shared zero-removal control for each location
            trials = pd.concat([control, trials]).sort_values("removal_pct")

            ax.plot(trials["removal_pct"], trials["point_rmse"], marker="o", linewidth=2, label=f"Seed {seed}")

        ax.set_title(str(year), fontweight="bold")
        ax.set_xlabel("Surface area removed (%)")
        ax.set_xticks(sorted(subset["removal_pct"].unique()))
        ax.grid(alpha=0.2)
        ax.legend()

    axes[0, 0].set_ylim(0, max(data["point_rmse"].max() * 1.1, 1e-9))
    axes[0, 0].set_ylabel("Point recovery RMSE")

    fig.suptitle("Registration sensitivity to removal location", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(output / "removal_location_sensitivity.png", dpi=300, bbox_inches="tight")


def summarize_results(data, group_columns):
    """Calculate descriptive statistics for each experimental condition."""
    summary = data.groupby(group_columns).agg(
        trials=("success", "size"),
        returned_transforms=("success", "sum"),
        return_rate=("return_rate", "mean"),
        actual_removal_pct=("actual_removal_pct", "mean"),
        point_rmse_mean=("point_rmse", "mean"),
        point_rmse_median=("point_rmse", "median"),
        point_rmse_std=("point_rmse", lambda x: x.std(ddof=0)),
        point_rmse_max=("point_rmse", "max"),
        rotation_error_mean=("rotation_error", "mean"),
        rotation_error_std=("rotation_error", lambda x: x.std(ddof=0)),
        translation_error_mean=("translation_error", "mean"),
        translation_error_std=("translation_error", lambda x: x.std(ddof=0)),
        point_p95_mean=("point_p95", "mean"),
        point_max=("point_max", "max"),
        inlier_ratio_mean=("inlier_ratio", "mean"),
        inlier_ratio_std=("inlier_ratio", lambda x: x.std(ddof=0)),
        inlier_rmse_mean=("inlier_rmse", "mean"),
        iterations_mean=("iterations", "mean"),
        ransac_time_mean=("ransac_time", "mean"),
        total_time_mean=("total_time", "mean")
    ).reset_index()

    return summary


def print_summary(data, summary):
    """Print aggregate registration performance."""
    print("\n" + "=" * 80)
    print("STRUCTURE REMOVAL EXPERIMENT SUMMARY")
    print("=" * 80)

    print(f"Total trials: {len(data)}")
    print(f"Returned transformations: {data['success'].sum()}")
    print(f"Registration return rate: {data['return_rate'].mean():.2f}%")
    print(f"Survey years: {sorted(data['year'].unique())}")
    print(f"Removal locations: {sorted(data['removal_seed'].unique())}")

    columns = [
        "removal_pct",
        "trials",
        "return_rate",
        "point_rmse_mean",
        "point_rmse_std",
        "rotation_error_mean",
        "translation_error_mean",
        "inlier_ratio_mean",
        "ransac_time_mean"
    ]

    print("\nPerformance by removal fraction:\n")
    print(summary[columns].to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    # compare each removal condition against the undamaged baseline
    baseline = summary.loc[summary["removal_pct"] == 0, "point_rmse_mean"]

    if len(baseline) > 0 and baseline.iloc[0] > 0:
        baseline = baseline.iloc[0]

        print("\nPoint recovery RMSE relative to undamaged baseline:")

        for _, row in summary.iterrows():
            ratio = row["point_rmse_mean"] / baseline
            change = (ratio - 1) * 100

            print(f"{row['removal_pct']:5.1f}% removal: RMSE = {row['point_rmse_mean']:.6f}, {ratio:.2f}x baseline ({change:+.2f}%)")

    # identify the least accurate returned transformation
    valid = data.dropna(subset=["point_rmse"])

    if len(valid) > 0:
        worst = valid.loc[valid["point_rmse"].idxmax()]

        print("\nWorst registration trial:")
        print(f"Year: {int(worst['year'])}")
        print(f"Removal: {worst['removal_pct']:.1f}%")
        print(f"Removal seed: {int(worst['removal_seed'])}")
        print(f"Point RMSE: {worst['point_rmse']:.6f}")
        print(f"Rotation error: {worst['rotation_error']:.6f} degrees")
        print(f"Translation error: {worst['translation_error']:.6f}")
        print(f"Inlier ratio: {worst['inlier_ratio']:.2f}%")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=True)

    data = load_results(args.input)

    # check for accidentally repeated experimental conditions
    duplicates = data.duplicated(subset=["reef", "year", "removal_seed", "target_fraction"])

    if duplicates.any():
        print(f"Warning: {duplicates.sum()} repeated experimental conditions detected")

    # generate plots
    plot_metrics(data, ACCURACY_METRICS, "Registration accuracy under structural removal", "registration_accuracy.png", args.output)
    plot_metrics(data, REGISTRATION_METRICS, "RANSAC robustness under structural removal", "ransac_robustness.png", args.output)
    plot_metrics(data, RUNTIME_METRICS, "Computational performance under structural removal", "computational_performance.png", args.output)
    plot_aggregate(data, args.output)
    plot_removal_locations(data, args.output)

    # summarize performance across years and removal locations
    summary = summarize_results(data, ["removal_pct"])
    yearly_summary = summarize_results(data, ["year", "removal_pct"])

    summary.to_csv(args.output / "summary.csv", index=False)
    yearly_summary.to_csv(args.output / "summary_by_year.csv", index=False)

    print_summary(data, summary)

    print(f"\nPlots and summaries saved to {args.output}")

    if not args.no_show:
        plt.show()

    plt.close("all")


if __name__ == "__main__":
    main()