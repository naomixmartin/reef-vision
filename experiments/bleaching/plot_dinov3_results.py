"""Plot ReefVision bleaching results: macro F1 and per-class test accuracy."""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs/bleaching"
FIGURES = ROOT / "results/bleaching/figures"

EXPERIMENTS = [
    ("dinov3_small", "DINOv3\nCLS"),
    ("dinov3_center", "DINOv3\nCenter"),
    ("dinov3_center_color_aug", "DINOv3\nCenter +\nColor aug"),
]

def load_reefvision_results():
    rows = []
    coralnet = None

    for folder, label in EXPERIMENTS:
        history_path = OUTPUTS / "training" / folder / "training_history.csv"
        metrics_path = OUTPUTS / "evaluation" / folder / "test_metrics.json"

        if not history_path.is_file():
            raise FileNotFoundError(f"Missing training history: {history_path}")
        if not metrics_path.is_file():
            raise FileNotFoundError(f"Missing evaluation metrics: {metrics_path}")

        history = pd.read_csv(history_path)
        with open(metrics_path) as f:
            metrics = json.load(f)

        best_idx = history["val_macro_f1"].idxmax()
        best_row = history.loc[best_idx]

        reefvision = metrics["reefvision"]
        reference = metrics["coralnet"]

        rows.append({
            "experiment": folder,
            "label": label,
            "train_macro_f1": float(best_row["train_macro_f1"]) * 100,
            "val_macro_f1": float(best_row["val_macro_f1"]) * 100,
            "test_macro_f1": float(reefvision["macro_f1"]) * 100,
            "healthy_accuracy": float(reefvision["per_class"]["healthy"]["recall"]) * 100,
            "bleached_accuracy": float(reefvision["per_class"]["bleached"]["recall"]) * 100,
            "other_accuracy": float(reefvision["per_class"]["other"]["recall"]) * 100,
        })

        if coralnet is None:
            coralnet = reference

    return pd.DataFrame(rows), coralnet

def annotate_bars(ax, bars, fontsize=8, offset=0.35):
    for bar in bars:
        height = bar.get_height()
        if np.isnan(height):
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + offset,
            f"{height:.1f}",
            ha="center",
            va="bottom",
            fontsize=fontsize
        )

def plot_results(results, coralnet):
    FIGURES.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.titlesize": 14,
        "savefig.dpi": 200
    })

    model_labels = list(results["label"]) + ["CoralNet"]
    x = np.arange(len(model_labels))

    coralnet_test_macro_f1 = float(coralnet["macro_f1"]) * 100
    coralnet_healthy = float(coralnet["per_class"]["healthy"]["recall"]) * 100
    coralnet_bleached = float(coralnet["per_class"]["bleached"]["recall"]) * 100
    coralnet_other = float(coralnet["per_class"]["other"]["recall"]) * 100

    train_vals = list(results["train_macro_f1"]) + [np.nan]
    val_vals = list(results["val_macro_f1"]) + [np.nan]
    test_vals = list(results["test_macro_f1"]) + [coralnet_test_macro_f1]

    healthy_vals = list(results["healthy_accuracy"]) + [coralnet_healthy]
    bleached_vals = list(results["bleached_accuracy"]) + [coralnet_bleached]
    other_vals = list(results["other_accuracy"]) + [coralnet_other]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left panel: macro F1
    ax = axes[0]
    width = 0.22

    bars_train = ax.bar(x - width, train_vals, width, label="Train")
    bars_val = ax.bar(x, val_vals, width, label="Validation")
    bars_test = ax.bar(x + width, test_vals, width, label="Test")

    annotate_bars(ax, bars_train)
    annotate_bars(ax, bars_val)
    annotate_bars(ax, bars_test)

    ax.set_title("Macro F1")
    ax.set_ylabel("Macro F1 (%)")
    ax.set_xticks(x, model_labels)
    ax.set_ylim(75, 100)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")

    # Right panel: per-class test accuracy
    ax = axes[1]
    width = 0.22

    bars_healthy = ax.bar(x - width, healthy_vals, width, label="Healthy")
    bars_bleached = ax.bar(x, bleached_vals, width, label="Bleached")
    bars_other = ax.bar(x + width, other_vals, width, label="Other")

    annotate_bars(ax, bars_healthy)
    annotate_bars(ax, bars_bleached)
    annotate_bars(ax, bars_other)

    ax.set_title("Test set class accuracy")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x, model_labels)
    ax.set_ylim(55, 100)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()

    out_path = FIGURES / "dinov3_ablation.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {out_path}")

def main():
    results, coralnet = load_reefvision_results()

    print("\nReefVision results:")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\nCoralNet test reference:")
    print(f"Macro F1: {coralnet['macro_f1'] * 100:.2f}%")
    print(f"Healthy accuracy: {coralnet['per_class']['healthy']['recall'] * 100:.2f}%")
    print(f"Bleached accuracy: {coralnet['per_class']['bleached']['recall'] * 100:.2f}%")
    print(f"Other accuracy: {coralnet['per_class']['other']['recall'] * 100:.2f}%")

    plot_results(results, coralnet)

if __name__ == "__main__":
    main()