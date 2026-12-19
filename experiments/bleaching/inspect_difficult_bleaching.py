
"""Inspect dark, saturated bleached annotations missed by ReefVision."""

from pathlib import Path
import argparse
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reefvision.bleaching.data_loader import CoralPatchDataset, IMAGENET_MEAN, IMAGENET_STD

DEFAULT_ROOT = Path("/content/drive/MyDrive/ReefVision")
DIAGNOSES = "subtle_bleaching | color_distortion | ambiguous_annotation | other | uncertain"


def load_candidates(path):
    """Identify bleached annotation errors using class-specific image characteristics."""
    df = pd.read_csv(path)
    required = {
        "dataset_index", "site", "image", "true_class",
        "original_prediction", "original_correct",
        "center_brightness", "center_saturation"
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    bleached = df[df["true_class"] == "bleached"].copy()
    bleached["original_correct"] = bleached["original_prediction"].eq("bleached")

    # use percentile ranks among all true bleached annotations
    bleached["brightness_percentile"] = bleached["center_brightness"].rank(pct=True)
    bleached["saturation_percentile"] = bleached["center_saturation"].rank(pct=True)

    bleached["difficulty_score"] = (
        (1 - bleached["brightness_percentile"])
        + bleached["saturation_percentile"]
    )

    errors = bleached[~bleached["original_correct"]].copy()
    controls = bleached[bleached["original_correct"]].copy()

    # strict candidates are both in the darkest and most saturated quartiles
    errors["dark_and_saturated"] = (
        (errors["brightness_percentile"] <= 0.25)
        & (errors["saturation_percentile"] >= 0.75)
    )

    return errors, controls


def select_errors(errors, count, max_per_site):
    """Select difficult errors while limiting dominance by large sites."""
    ranked = errors.sort_values(
        ["dark_and_saturated", "difficulty_score"],
        ascending=[False, False]
    )

    selected = []
    counts = {}

    for row in ranked.itertuples():
        site = str(row.site)

        if counts.get(site, 0) >= max_per_site:
            continue

        selected.append(row.Index)
        counts[site] = counts.get(site, 0) + 1

        if len(selected) >= count:
            break

    return ranked.loc[selected].copy().reset_index(drop=True)


def find_site_controls(selected, controls):
    """Match each error with a correctly classified bleached patch from the same site."""
    pairs = []
    used = set()

    for error in selected.itertuples():
        eligible = controls[
            (controls["site"] == error.site)
            & (~controls["dataset_index"].isin(used))
        ].copy()

        if eligible.empty:
            pairs.append(None)
            continue

        # match approximate brightness and saturation, using within-class percentile ranks
        eligible["distance"] = np.sqrt(
            (eligible["brightness_percentile"] - error.brightness_percentile) ** 2
            + (eligible["saturation_percentile"] - error.saturation_percentile) ** 2
        )

        match = eligible.sort_values("distance").iloc[0]
        used.add(int(match["dataset_index"]))
        pairs.append(match.to_dict())

    return pairs


def recover_rgb(image):
    """Undo ImageNet normalization without introducing image transformations."""
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)

    pixels = image.detach().cpu().numpy() * std + mean
    return np.clip(np.transpose(pixels, (1, 2, 0)), 0, 1)


def get_patch(dataset, index, cache):
    """Retrieve one original validation patch."""
    index = int(index)

    if index not in cache:
        image, _, returned_index = dataset[index]

        if int(returned_index) != index:
            raise ValueError("Dataset index mismatch.")

        cache[index] = recover_rgb(image)

    return cache[index]


def center_crop(image, size=64):
    """Extract the region around the annotated center."""
    height, width = image.shape[:2]
    y = (height - size) // 2
    x = (width - size) // 2
    return image[y:y + size, x:x + size]


def draw_patch(ax, image, title, zoom=False, center_size=64):
    """Display an original patch or a magnified annotated center region."""
    shown = center_crop(image, center_size) if zoom else image
    ax.imshow(shown, interpolation="nearest" if zoom else "none")
    ax.axis("off")
    ax.set_title(title, fontsize=9, pad=5)

    if not zoom:
        height, width = image.shape[:2]
        x = (width - center_size) / 2
        y = (height - center_size) / 2

        rectangle = plt.Rectangle(
            (x, y), center_size, center_size,
            fill=False, edgecolor="yellow", linewidth=1.5
        )
        ax.add_patch(rectangle)


def make_review_sheets(dataset, selected, controls, output, rows_per_page, center_size):
    """Generate paired error/control visual inspection sheets."""
    cache = {}
    total_pages = math.ceil(len(selected) / rows_per_page)

    for page in range(total_pages):
        start = page * rows_per_page
        stop = min(start + rows_per_page, len(selected))
        rows = stop - start

        fig, axes = plt.subplots(rows, 4, figsize=(15, rows * 3.6), squeeze=False)

        for j in range(rows):
            index = start + j
            error = selected.iloc[index]
            control = controls[index]
            error_image = get_patch(dataset, error["dataset_index"], cache)

            label = (
                f"#{index + 1} ERROR | {error['site']}\n"
                f"True: bleached | Pred: {error['original_prediction']}\n"
                f"Bright: {error['center_brightness']:.3f} | "
                f"Sat: {error['center_saturation']:.3f}"
            )

            draw_patch(axes[j, 0], error_image, label, center_size=center_size)
            draw_patch(axes[j, 1], error_image, "Error: enlarged center", zoom=True, center_size=center_size)

            if control is None:
                for ax in axes[j, 2:]:
                    ax.axis("off")
                    ax.text(0.5, 0.5, "No same-site\ncorrect control", ha="center", va="center")
                continue

            control_image = get_patch(dataset, control["dataset_index"], cache)
            control_label = (
                f"CONTROL | {control['site']}\n"
                f"True: bleached | Pred: bleached\n"
                f"Bright: {control['center_brightness']:.3f} | "
                f"Sat: {control['center_saturation']:.3f}"
            )

            draw_patch(axes[j, 2], control_image, control_label, center_size=center_size)
            draw_patch(axes[j, 3], control_image, "Control: enlarged center", zoom=True, center_size=center_size)

        fig.suptitle(
            f"Difficult bleaching examples — page {page + 1}/{total_pages}\n"
            "Yellow box = central region; controls are from the same survey site",
            fontsize=13
        )
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(output / f"review_page_{page + 1:02d}.png", dpi=160)
        plt.close(fig)


def save_review_table(selected, controls, output):
    """Save selected examples and empty fields for manual interpretation."""
    review = selected[[
        "dataset_index", "site", "image", "original_prediction",
        "center_brightness", "center_saturation",
        "brightness_percentile", "saturation_percentile",
        "difficulty_score", "dark_and_saturated"
    ]].copy()

    review.insert(0, "review_number", np.arange(1, len(review) + 1))
    review["control_index"] = [
        int(control["dataset_index"]) if control is not None else pd.NA
        for control in controls
    ]

    review["visual_diagnosis"] = ""
    review["annotation_confidence"] = ""
    review["notes"] = ""

    review.to_csv(output / "manual_review.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-csv", type=Path, default=DEFAULT_ROOT / "image_characteristics/image_characteristic_predictions.csv")
    parser.add_argument("--data-root", type=Path, default=Path("/content/coralnet/packaged"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ROOT / "difficult_bleaching_review")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--max-per-site", type=int, default=5)
    parser.add_argument("--rows-per-page", type=int, default=4)
    parser.add_argument("--center-size", type=int, default=64)
    args = parser.parse_args()

    if min(args.count, args.max_per_site, args.rows_per_page) < 1:
        parser.error("Count, site limit, and rows per page must be positive.")

    if not 3 <= args.center_size <= 224:
        parser.error("Center size must be between 3 and 224.")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    errors, controls = load_candidates(args.features_csv)
    selected = select_errors(errors, args.count, args.max_per_site)
    paired_controls = find_site_controls(selected, controls)

    print(f"Bleached errors available: {len(errors):,}")
    print(f"Dark + highly saturated errors: {int(errors['dark_and_saturated'].sum()):,}")
    print(f"Selected for review: {len(selected):,}")
    print(f"Sites represented: {selected['site'].nunique()}")
    print(f"Same-site controls available: {sum(x is not None for x in paired_controls)}")
    print("Diagnosis categories:", DIAGNOSES)

    if selected.empty:
        print("No eligible errors found.")
        return

    dataset = CoralPatchDataset("val", root=args.data_root, return_index=True)

    try:
        make_review_sheets(dataset, selected, paired_controls, args.output_dir, args.rows_per_page, args.center_size)
    finally:
        dataset.close()

    save_review_table(selected, paired_controls, args.output_dir)
    print(f"\nReview files saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
