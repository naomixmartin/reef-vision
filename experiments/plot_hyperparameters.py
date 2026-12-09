import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/experiments"
ACCURACY = "accuracy_0.05"

VOXEL_COLORS = {
    0.02: "tab:blue",
    0.05: "tab:orange",
    0.075: "tab:green",
    0.1: "tab:red"
}


def load_results(path, year):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    results = []

    for row in rows:
        if int(row["year"]) != year:
            continue

        if row["method"] != "FPFH inverse-squared":
            continue

        results.append({
            "voxel_size": float(row["voxel_size"]),
            "normal_k": int(row["normal_k"]),
            "feature_k": int(row["feature_k"]),
            "accuracy": float(row[ACCURACY]),
            "rmse": float(row["rmse"])
        })

    if not results:
        raise ValueError(f"No results found for {year}")

    return results


def plot_accuracy(results, year, output):
    voxels = sorted({r["voxel_size"] for r in results})
    normal_ks = sorted({r["normal_k"] for r in results})
    feature_ks = sorted({r["feature_k"] for r in results})

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True, layout="constrained")

    for ax, normal_k in zip(axes.flat, normal_ks):
        for voxel in voxels:

            # select configurations for this curve
            subset = [r for r in results if r["normal_k"] == normal_k and r["voxel_size"] == voxel]
            subset.sort(key=lambda r: r["feature_k"])

            x = [r["feature_k"] for r in subset]
            y = [r["accuracy"] for r in subset]

            ax.plot(x, y, marker="o", linewidth=2, color=VOXEL_COLORS.get(voxel), label=f"Voxel {voxel}")

        ax.set_title(f"Normal k = {normal_k}")
        ax.set_xticks(feature_ks)
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.25)

    # hide unused panels
    for ax in list(axes.flat)[len(normal_ks):]:
        ax.set_visible(False)

    axes[0, 0].legend(loc="lower right")

    fig.supxlabel("FPFH k")
    fig.supylabel("Correspondence accuracy (%)")
    fig.suptitle(f"C5 {year}: FPFH matching accuracy (tolerance = 0.05)", fontsize=15)

    # save figure
    path = output / f"{year}_accuracy_vs_fpfh_k.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved: {path}")


def print_summary(results):
    ranked = sorted(results, key=lambda r: (-r["accuracy"], r["rmse"]))

    print("\nTop 5 configurations:")
    print(f"{'Voxel':>8} {'Normal k':>10} {'FPFH k':>8} {'Accuracy':>10} {'RMSE':>10}")

    for row in ranked[:5]:
        print(f"{row['voxel_size']:>8.3f} {row['normal_k']:>10} {row['feature_k']:>8} {row['accuracy']:>9.2f}% {row['rmse']:>10.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, choices=(2019, 2020, 2022), default=2019)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    # load experiment results
    path = OUTPUT / f"fpfh_hyperparameter_sweep_{args.year}.csv"
    results = load_results(path, args.year)

    # create output directory
    output = ROOT / "outputs/plots"
    output.mkdir(parents=True, exist_ok=True)

    print(f"Loaded {len(results)} configurations for {args.year}")

    print_summary(results)
    plot_accuracy(results, args.year, output)

    if not args.no_show:
        plt.show()

    plt.close("all")


if __name__ == "__main__":
    main()