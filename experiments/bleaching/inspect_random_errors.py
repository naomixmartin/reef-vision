
"""Generate random validation-error inspection sheets with same-site controls."""

from pathlib import Path
import argparse
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from reefvision.bleaching.data_loader import CoralPatchDataset, IMAGENET_MEAN, IMAGENET_STD


def load_predictions(path, model):
    """Load validation predictions and identify misclassified annotations."""
    df = pd.read_csv(path)
    column = f"{model}_prediction"
    required = {"dataset_index", "site", "image", "true_class", column}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")

    if df["dataset_index"].duplicated().any():
        raise ValueError("Duplicate dataset indices found.")

    df["site"] = df["site"].fillna("UNKNOWN").astype(str)
    df["predicted_class"] = df[column]
    df["correct"] = df["true_class"] == df["predicted_class"]
    return df


def sample_errors(df, count, seed, max_per_site=None):
    """Uniformly sample errors without favoring particular image characteristics."""
    errors = df[~df["correct"]].sample(frac=1, random_state=seed)
    selected = []
    site_counts = {}

    for _, row in errors.iterrows():
        site = row["site"]

        if max_per_site is not None and site_counts.get(site, 0) >= max_per_site:
            continue

        selected.append(row)
        site_counts[site] = site_counts.get(site, 0) + 1

        if len(selected) >= count:
            break

    return pd.DataFrame(selected).reset_index(drop=True)


def match_controls(df, errors, seed):
    """Find correct examples with the same true class and survey site."""
    correct = df[df["correct"]].copy()
    rng = np.random.default_rng(seed)
    used = set()
    controls = []

    for row in errors.itertuples():
        candidates = correct[
            (correct["site"] == row.site)
            & (correct["true_class"] == row.true_class)
            & (~correct["dataset_index"].isin(used))
            & (correct["image"] != row.image)
        ]

        if candidates.empty:
            # allow another annotation from the same photograph as a fallback
            candidates = correct[
                (correct["site"] == row.site)
                & (correct["true_class"] == row.true_class)
                & (~correct["dataset_index"].isin(used))
            ]

        if candidates.empty:
            controls.append(None)
            continue

        choice = candidates.iloc[int(rng.integers(len(candidates)))]
        used.add(int(choice["dataset_index"]))
        controls.append(choice.to_dict())

    return controls


def recover_rgb(tensor):
    """Convert ImageNet-normalized tensors back to displayable RGB images."""
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)
    rgb = tensor.detach().cpu().numpy() * std + mean
    return np.clip(rgb.transpose(1, 2, 0), 0, 1)


def get_image(dataset, index, cache):
    """Retrieve a validation patch without training augmentation."""
    index = int(index)

    if index not in cache:
        tensor, _, returned_index = dataset[index]

        if int(returned_index) != index:
            raise ValueError("Validation dataset index mismatch.")

        cache[index] = recover_rgb(tensor)

    return cache[index]


def plot_patch(ax, image, title, center_size, zoom=False):
    """Plot the full 224-pixel patch or enlarged central region."""
    height, width = image.shape[:2]
    x = (width - center_size) // 2
    y = (height - center_size) // 2

    if zoom:
        image = image[y:y + center_size, x:x + center_size]

    ax.imshow(image, interpolation="nearest" if zoom else "none")
    ax.set_title(title, fontsize=9)
    ax.axis("off")

    if not zoom:
        ax.add_patch(Rectangle(
            (x - 0.5, y - 0.5), center_size, center_size,
            fill=False, edgecolor="yellow", linewidth=1.5
        ))


def generate_sheets(dataset, errors, controls, output, rows_per_page, center_size):
    """Save four-column review pages showing errors and matched controls."""
    cache = {}
    pages = math.ceil(len(errors) / rows_per_page)

    for page in range(pages):
        start = page * rows_per_page
        stop = min(start + rows_per_page, len(errors))
        rows = stop - start

        fig, axes = plt.subplots(rows, 4, figsize=(15, rows * 3.6), squeeze=False)

        for j in range(rows):
            i = start + j
            error = errors.iloc[i]
            control = controls[i]
            image = get_image(dataset, error["dataset_index"], cache)

            error_title = (
                f"#{i + 1} ERROR | {error['site']}\n"
                f"True: {error['true_class']} | Pred: {error['predicted_class']}"
            )

            plot_patch(axes[j, 0], image, error_title, center_size)
            plot_patch(axes[j, 1], image, "Error: enlarged center", center_size, zoom=True)

            if control is None:
                for ax in axes[j, 2:]:
                    ax.axis("off")
                    ax.text(0.5, 0.5, "No matching control", ha="center", va="center")
                continue

            control_image = get_image(dataset, control["dataset_index"], cache)

            control_title = (
                f"CONTROL | {control['site']}\n"
                f"True: {control['true_class']} | Pred: {control['predicted_class']}"
            )

            plot_patch(axes[j, 2], control_image, control_title, center_size)
            plot_patch(axes[j, 3], control_image, "Control: enlarged center", center_size, zoom=True)

        fig.suptitle(
            f"Random validation errors — page {page + 1}/{pages}\n"
            "Yellow box = central region | Controls match site and true class",
            fontsize=13
        )
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(output / f"random_errors_page_{page + 1:02d}.png", dpi=160)
        plt.close(fig)

        print(f"Saved review page {page + 1}/{pages}", flush=True)


def save_review_csv(errors, controls, output):
    """Save the sampled errors for reproducible manual inspection."""
    review = errors[[
        "dataset_index", "site", "image", "true_class", "predicted_class"
    ]].copy()

    review.insert(0, "review_number", np.arange(1, len(review) + 1))
    review["control_index"] = [
        int(control["dataset_index"]) if control is not None else pd.NA
        for control in controls
    ]
    review["visual_diagnosis"] = ""
    review["notes"] = ""

    review.to_csv(output / "random_error_review.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default="/content/coralnet/packaged")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=["efficientnet", "resnet"], default="efficientnet")
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rows-per-page", type=int, default=4)
    parser.add_argument("--center-size", type=int, default=64)
    parser.add_argument("--max-per-site", type=int, default=None)
    args = parser.parse_args()

    if args.count < 1 or args.rows_per_page < 1:
        parser.error("Count and rows per page must be positive.")

    if args.max_per_site is not None and args.max_per_site < 1:
        parser.error("Maximum per-site count must be positive.")

    if not 3 <= args.center_size <= 224:
        parser.error("Center size must be between 3 and 224.")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_predictions(args.predictions, args.model)
    errors = sample_errors(df, args.count, args.seed, args.max_per_site)
    controls = match_controls(df, errors, args.seed + 1)

    if errors.empty:
        print("No errors available for review.")
        return

    print(f"Total validation annotations: {len(df):,}")
    print(f"Total classification errors: {int((~df['correct']).sum()):,}")
    print(f"Random errors selected: {len(errors):,}")
    print(f"Sites represented: {errors['site'].nunique()}")

    print("\nSelected error types:")
    print(errors.groupby(["true_class", "predicted_class"]).size().to_string())

    print(f"\nMatched controls: {sum(control is not None for control in controls)}/{len(controls)}")

    dataset = CoralPatchDataset("val", root=args.data_root, return_index=True)

    try:
        generate_sheets(dataset, errors, controls, args.output_dir, args.rows_per_page, args.center_size)
    finally:
        dataset.close()

    save_review_csv(errors, controls, args.output_dir)
    print(f"\nSaved to: {args.output_dir}")


if __name__ == "__main__":
    main()
