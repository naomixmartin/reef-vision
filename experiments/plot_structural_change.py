import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs/quantification/C5"
OUTPUT = INPUT / "plots"

YEARS = [2019, 2020, 2022]
INTERVALS = [(2019, 2020), (2020, 2022)]

BLUE = "#4c72b0"
RED = "#d65f5f"
GREEN = "#55a868"
PURPLE = "#8172b3"


def load_results(directory):
    """Load temporal measurements and select consecutive survey intervals."""
    results = {}

    for path in sorted(directory.glob("*_metrics.json")):
        with open(path) as file:
            result = json.load(file)

        if result.get("geometry") not in ("registered_full", "largest_only", "segmented_reef", "isolated_reef", "full_mesh_fallback"):
            raise ValueError(f"Unknown geometry: {path}")

        pair = (result["before_year"], result["after_year"])
        results[pair] = result

    missing = [pair for pair in INTERVALS if pair not in results]

    if missing:
        raise ValueError(f"Missing temporal comparisons: {missing}")

    chronological = [results[pair] for pair in INTERVALS]

    if len({result.get("geometry") for result in results.values()}) != 1:
        raise ValueError("Temporal comparisons use different geometry configurations")
    thresholds = {result["threshold"] for result in results.values()}

    if len(thresholds) != 1:
        raise ValueError("Temporal comparisons use different thresholds")

    return results, chronological


def get_yearly_areas(results):
    """Extract consistent surface area measurements for each year."""
    areas = {}

    for result in results:
        for year_key, area_key in [("before_year", "area_before"), ("after_year", "area_after")]:
            year = result[year_key]
            area = result[area_key]

            if year in areas and not np.isclose(areas[year], area):
                raise ValueError(f"Inconsistent surface area for {year}")

            areas[year] = area

    return dict(sorted(areas.items()))


def save_figure(fig, output, filename):
    """Save a figure with consistent formatting."""
    fig.tight_layout()
    fig.savefig(output / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def get_interval_labels(results):
    """Generate chronological interval labels."""
    return [f"{r['before_year']}–{r['after_year']}" for r in results]


def plot_surface_area(areas, output):
    """Plot chronological surface area development."""
    years = list(areas)
    values = np.array(list(areas.values()))

    fig, ax = plt.subplots(figsize=(9, 5))

    for i in range(len(years) - 1):
        change = values[i + 1] - values[i]
        color = GREEN if change >= 0 else RED

        ax.plot(years[i:i + 2], values[i:i + 2], color=color, linewidth=2.5)

        pct = 100 * change / values[i]
        midpoint_x = (years[i] + years[i + 1]) / 2
        midpoint_y = (values[i] + values[i + 1]) / 2

        ax.annotate(f"{pct:+.2f}%", (midpoint_x, midpoint_y), xytext=(0, 14), textcoords="offset points", ha="center", color=color)

    ax.scatter(years, values, color=[BLUE, RED, GREEN], s=80, zorder=3)

    for year, value in zip(years, values):
        ax.annotate(f"{value:.3f}", (year, value), xytext=(0, 12), textcoords="offset points", ha="center")

    ax.set_xticks(years)
    ax.set_xlabel("Survey Year")
    ax.set_ylabel("Surface Area (coordinate units²)")
    ax.set_title("Temporal Development of Reef Surface Area")
    ax.set_ylim(0, max(values) * 1.2)

    save_figure(fig, output, "surface_area.png")


def plot_baseline_change(areas, output):
    """Plot structural quantity relative to the pre-storm baseline."""
    years = list(areas)
    values = np.array(list(areas.values()))
    relative = 100 * values / values[0]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(years, relative, color=BLUE, marker="o", linewidth=2.5)
    ax.axhline(100, color="gray", linestyle="--", label="2019 baseline")

    for year, value in zip(years, relative):
        ax.annotate(f"{value:.2f}%", (year, value), xytext=(0, 12), textcoords="offset points", ha="center")

    ax.set_xticks(years)
    ax.set_ylabel("Surface Area Relative to 2019 (%)")
    ax.set_xlabel("Survey Year")
    ax.set_title("Structural Retention and Recovery")
    ax.set_ylim(0, max(110, relative.max() * 1.15))
    ax.legend()

    save_figure(fig, output, "baseline_change.png")


def plot_net_change(results, output):
    """Plot net structural changes in consecutive survey intervals."""
    labels = get_interval_labels(results)

    metrics = [
        ("net_area_change", "Absolute Surface Area Change", "Area Change (coordinate units²)"),
        ("net_area_change_pct", "Relative Surface Area Change", "Area Change (%)")
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    for ax, (key, title, ylabel) in zip(axes, metrics):
        values = [r[key] for r in results]
        colors = [GREEN if value >= 0 else RED for value in values]

        bars = ax.bar(labels, values, color=colors, width=0.5)

        ax.bar_label(bars, fmt="%+.2f", padding=4)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.margins(y=0.2)

    save_figure(fig, output, "net_surface_change.png")


def plot_bidirectional(results, output, before_key, after_key, title, ylabel, filename):
    """Compare earlier and later unmatched geometry chronologically."""
    labels = get_interval_labels(results)
    x = np.arange(len(labels))
    width = 0.32

    before = [r[before_key] for r in results]
    after = [r[after_key] for r in results]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars_before = ax.bar(x - width / 2, before, width, color=RED, label="Earlier unmatched")
    bars_after = ax.bar(x + width / 2, after, width, color=GREEN, label="Later unmatched")

    ax.bar_label(bars_before, fmt="%.2f", padding=4)
    ax.bar_label(bars_after, fmt="%.2f", padding=4)

    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, max(max(before + after) * 1.25, 1e-9))
    ax.legend()

    save_figure(fig, output, filename)


def plot_surface_distances(results, output):
    """Plot changes in bidirectional surface distance statistics."""
    labels = get_interval_labels(results)
    x = np.arange(len(labels))
    width = 0.32

    metrics = [
        ("mean", "Mean"),
        ("median", "Median"),
        ("std", "Standard Deviation"),
        ("rmse", "RMSE"),
        ("p95", "95th Percentile"),
        ("max", "Maximum")
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    for ax, (key, title) in zip(axes.flat, metrics):
        forward = [r["forward_distances"][key] for r in results]
        backward = [r["backward_distances"][key] for r in results]

        bars_forward = ax.bar(x - width / 2, forward, width, color=RED, label="Earlier → Later")
        bars_backward = ax.bar(x + width / 2, backward, width, color=GREEN, label="Later → Earlier")

        ax.bar_label(bars_forward, fmt="%.4f", padding=3, fontsize=8)
        ax.bar_label(bars_backward, fmt="%.4f", padding=3, fontsize=8)

        ax.set_xticks(x, labels)
        ax.set_title(title)
        ax.set_ylabel("Distance (coordinate units)")
        ax.set_ylim(0, max(max(forward + backward) * 1.25, 1e-9))

    axes[0, 0].legend(fontsize=9)
    fig.suptitle("Temporal Surface Distance Analysis", fontsize=15)

    save_figure(fig, output, "surface_distances.png")


def plot_recovery(areas, output):
    """Visualize surface area loss and recovery as a waterfall chart."""
    initial = areas[2019]
    post_storm = areas[2020]
    recovery = areas[2022]

    storm_change = post_storm - initial
    recovery_change = recovery - post_storm

    fig, ax = plt.subplots(figsize=(10, 6))

    positions = np.arange(4)
    labels = ["2019\nPre-storm", "2019–2020\nStorm impact", "2020–2022\nRecovery", "2022\nFinal"]

    bottoms = [0, min(initial, post_storm), min(post_storm, recovery), 0]
    heights = [initial, abs(storm_change), abs(recovery_change), recovery]
    colors = [BLUE, RED if storm_change < 0 else GREEN, GREEN if recovery_change >= 0 else RED, BLUE]

    ax.bar(positions, heights, bottom=bottoms, color=colors, width=0.6)

    annotations = [f"{initial:.3f}", f"{storm_change:+.3f}", f"{recovery_change:+.3f}", f"{recovery:.3f}"]

    for x, bottom, height, annotation in zip(positions, bottoms, heights, annotations):
        ax.text(x, bottom + height + 0.03 * max(initial, post_storm, recovery), annotation, ha="center")

    # connect consecutive structural quantities
    for i, level in enumerate([initial, post_storm, recovery]):
        ax.plot([i + 0.3, i + 0.7], [level, level], color="gray", linestyle="--")

    lost = initial - post_storm

    if lost > 0:
        recovered_pct = 100 * recovery_change / lost
        ax.set_title(f"Structural Loss and Recovery\n{recovered_pct:.2f}% of initial net area loss recovered")
    else:
        ax.set_title("Temporal Surface Area Change")

    ax.set_xticks(positions, labels)
    ax.set_ylabel("Surface Area (coordinate units²)")
    ax.set_ylim(0, max(initial, post_storm, recovery) * 1.2)

    save_figure(fig, output, "surface_area_recovery.png")


def plot_runtime(results, output):
    """Plot computation times for consecutive survey intervals."""
    labels = get_interval_labels(results)
    runtimes = [r["runtime"] for r in results]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(labels, runtimes, color=BLUE, width=0.5)
    ax.bar_label(bars, fmt="%.2f s", padding=4)

    ax.set_title("Structural Change Computation Time")
    ax.set_ylabel("Runtime (seconds)")
    ax.set_ylim(0, max(runtimes) * 1.2)

    save_figure(fig, output, "runtime.png")


def save_summary(all_results, chronological, areas, output):
    """Export chronological and supplementary measurements."""
    pd.json_normalize(chronological, sep="_").to_csv(output / "temporal_summary.csv", index=False)

    pd.json_normalize(list(all_results.values()), sep="_").to_csv(output / "all_comparisons.csv", index=False)

    yearly = pd.DataFrame({"year": list(areas), "surface_area": list(areas.values())})

    yearly["absolute_change"] = yearly["surface_area"].diff()
    yearly["relative_change_pct"] = yearly["surface_area"].pct_change() * 100
    yearly["baseline_retention_pct"] = 100 * yearly["surface_area"] / yearly["surface_area"].iloc[0]

    yearly.to_csv(output / "yearly_summary.csv", index=False)


def generate_plots(directory=INPUT, output=OUTPUT):
    """Save temporal plots and CSV summaries without opening windows."""
    output.mkdir(parents=True, exist_ok=True)

    all_results, chronological = load_results(directory)
    areas = get_yearly_areas(chronological)

    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.2
    })

    if any(r.get("geometry") == "full_mesh_fallback" for r in chronological):
        save_summary(all_results, chronological, areas, output)
        print("Warning: fallback geometry; temporal figures withheld pending review")
        return

    plot_surface_area(areas, output)
    plot_baseline_change(areas, output)
    plot_net_change(chronological, output)

    plot_bidirectional(chronological, output, "unmatched_before_area", "unmatched_after_area", "Temporal Unmatched Surface Area", "Area (coordinate units²)", "unmatched_surface_area.png")

    plot_bidirectional(chronological, output, "unmatched_before_pct", "unmatched_after_pct", "Temporal Unmatched Surface Percentage", "Unmatched Surface (%)", "unmatched_surface_percentage.png")

    plot_surface_distances(chronological, output)
    plot_recovery(areas, output)
    plot_runtime(chronological, output)
    save_summary(all_results, chronological, areas, output)

    print(f"Plots and summaries saved to {output}")



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    generate_plots(args.input, args.output)


if __name__ == "__main__":
    main()

