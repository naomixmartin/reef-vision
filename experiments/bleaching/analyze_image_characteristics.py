
"""Analyze associations between image characteristics and coral classification errors."""

from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from reefvision.bleaching.data_loader import CoralPatchDataset, IMAGENET_MEAN, IMAGENET_STD

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data/processed/coralnet/packaged"
OUTPUT = ROOT / "outputs/bleaching/image_characteristics"

CLASSES = ("healthy", "bleached", "other")
MODELS = ("original", "augmented")
FEATURES = ("brightness", "contrast", "saturation", "sharpness", "red_green_ratio", "blue_green_ratio")
SCOPES = ("full", "center")


def load_predictions(original_path, augmented_path):
    """Load and align predictions from the original and augmented classifiers."""
    frames = []

    for name, path in (("original", original_path), ("augmented", augmented_path)):
        frame = pd.read_csv(path)

        required = {"dataset_index", "site", "image", "true_class", "efficientnet_prediction"}
        missing = required - set(frame.columns)

        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")

        if frame["dataset_index"].duplicated().any():
            raise ValueError(f"Duplicate dataset indices in {path}")

        frame = frame[["dataset_index", "site", "image", "true_class", "efficientnet_prediction"]].copy()
        frame = frame.rename(columns={"efficientnet_prediction": f"{name}_prediction"})
        frames.append(frame)

    merged = frames[0].merge(frames[1], on="dataset_index", suffixes=("", "_aug"), validate="one_to_one")

    if len(merged) != len(frames[0]) or len(merged) != len(frames[1]):
        raise ValueError("Original and augmented predictions do not contain identical annotation indices.")

    for column in ("site", "image", "true_class"):
        a = merged[column].fillna("").astype(str)
        b = merged[f"{column}_aug"].fillna("").astype(str)

        if not a.equals(b):
            raise ValueError(f"Original and augmented annotation metadata differ: {column}")

        merged = merged.drop(columns=f"{column}_aug")

    merged["site"] = merged["site"].fillna("UNKNOWN").astype(str)

    for model in MODELS:
        merged[f"{model}_correct"] = merged[f"{model}_prediction"] == merged["true_class"]

    return merged.sort_values("dataset_index").reset_index(drop=True)


def tensor_to_rgb(tensor):
    """Recover the RGB image from ImageNet-normalized input."""
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)

    array = tensor.detach().cpu().numpy()
    array = np.clip(array * std + mean, 0, 1)
    return np.transpose(array, (1, 2, 0))


def measure_region(rgb, prefix):
    """Measure brightness, contrast, saturation, sharpness, and color balance."""
    rgb = rgb.astype(np.float32, copy=False)

    # approximate display-space luminance; use the same definition for every patch
    luminance = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]

    maximum = rgb.max(axis=2)
    minimum = rgb.min(axis=2)
    saturation = np.divide(maximum - minimum, maximum, out=np.zeros_like(maximum), where=maximum > 1e-6)

    # discrete four-neighbor Laplacian as a texture/sharpness proxy
    laplacian = (
        luminance[:-2, 1:-1] + luminance[2:, 1:-1]
        + luminance[1:-1, :-2] + luminance[1:-1, 2:]
        - 4 * luminance[1:-1, 1:-1]
    )

    red = float(rgb[:, :, 0].mean())
    green = float(rgb[:, :, 1].mean())
    blue = float(rgb[:, :, 2].mean())

    return {
        f"{prefix}_brightness": float(luminance.mean()),
        f"{prefix}_contrast": float(luminance.std()),
        f"{prefix}_saturation": float(saturation.mean()),
        f"{prefix}_sharpness": float(laplacian.var()),
        f"{prefix}_red_green_ratio": red / (green + 1e-6),
        f"{prefix}_blue_green_ratio": blue / (green + 1e-6)
    }


def measure_patch(tensor, center_size=64):
    """Extract whole-patch and central-region image statistics."""
    rgb = tensor_to_rgb(tensor)
    height, width = rgb.shape[:2]

    if center_size > min(height, width):
        raise ValueError("Center region exceeds image dimensions.")

    y = (height - center_size) // 2
    x = (width - center_size) // 2
    center = rgb[y:y + center_size, x:x + center_size]

    return {
        **measure_region(rgb, "full"),
        **measure_region(center, "center")
    }


def extract_features(dataset, indices, center_size):
    """Measure image features from validation patches without model inference."""
    records = []

    for index in tqdm(indices, desc="Measuring image characteristics", dynamic_ncols=True):
        image, _, returned_index = dataset[int(index)]

        if int(returned_index) != int(index):
            raise ValueError("Dataset index mismatch while measuring patch characteristics.")

        record = {"dataset_index": int(index)}
        record.update(measure_patch(image, center_size))
        records.append(record)

    return pd.DataFrame(records)


def load_or_extract_features(dataset, predictions, output, center_size, recompute=False):
    """Reuse previously measured image features when possible."""
    path = output / f"patch_features_center{center_size}.csv"
    expected = predictions["dataset_index"].to_numpy()

    if path.exists() and not recompute:
        features = pd.read_csv(path)
        actual = features["dataset_index"].to_numpy()

        if len(features) == len(expected) and np.array_equal(np.sort(actual), np.sort(expected)):
            print(f"Reusing image features: {path}", flush=True)
            return features

        print("Existing feature cache does not match validation indices; recomputing.", flush=True)

    features = extract_features(dataset, expected, center_size)
    features.to_csv(path, index=False)
    return features


def compute_quartile_metrics(frame):
    """Calculate class-specific recall across image-feature quartiles."""
    records = []

    for true_class in CLASSES:
        group = frame[frame["true_class"] == true_class].copy()

        for scope in SCOPES:
            for feature in FEATURES:
                column = f"{scope}_{feature}"

                # quartiles are defined within each true class, not across all classes
                try:
                    bins, edges = pd.qcut(group[column], q=4, labels=False, retbins=True, duplicates="drop")
                except ValueError:
                    continue

                if bins.isna().all():
                    continue

                group["quartile"] = bins

                for quartile, subset in group.groupby("quartile"):
                    quartile = int(quartile)

                    for model in MODELS:
                        correct = subset[f"{model}_correct"]

                        records.append({
                            "true_class": true_class,
                            "scope": scope,
                            "feature": feature,
                            "quartile": quartile + 1,
                            "feature_min": float(edges[quartile]),
                            "feature_max": float(edges[quartile + 1]),
                            "annotations": len(subset),
                            "sites": subset["site"].nunique(),
                            "model": model,
                            "recall": float(correct.mean()),
                            "errors": int((~correct).sum())
                        })

    return pd.DataFrame(records)


def compute_error_feature_summary(frame):
    """Compare image characteristics of correct and incorrect predictions."""
    records = []

    for true_class in CLASSES:
        class_group = frame[frame["true_class"] == true_class]

        for scope in SCOPES:
            for feature in FEATURES:
                column = f"{scope}_{feature}"

                for model in MODELS:
                    correct = class_group[class_group[f"{model}_correct"]][column]
                    wrong = class_group[~class_group[f"{model}_correct"]][column]

                    records.append({
                        "true_class": true_class,
                        "scope": scope,
                        "feature": feature,
                        "model": model,
                        "correct_count": len(correct),
                        "error_count": len(wrong),
                        "correct_mean": float(correct.mean()) if len(correct) else np.nan,
                        "error_mean": float(wrong.mean()) if len(wrong) else np.nan,
                        "correct_median": float(correct.median()) if len(correct) else np.nan,
                        "error_median": float(wrong.median()) if len(wrong) else np.nan,
                        "error_minus_correct": float(wrong.mean() - correct.mean()) if len(correct) and len(wrong) else np.nan
                    })

    return pd.DataFrame(records)


def compute_within_site_differences(frame, min_site_samples=5, min_group_samples=2):
    """Compare errors and correct examples within the same site and true class."""
    records = []

    for (site, true_class), group in frame.groupby(["site", "true_class"]):
        if len(group) < min_site_samples:
            continue

        for scope in SCOPES:
            for feature in FEATURES:
                column = f"{scope}_{feature}"
                values = group[column].to_numpy(dtype=float)
                standard_deviation = values.std()

                if not np.isfinite(standard_deviation) or standard_deviation < 1e-8:
                    continue

                # standardize within a single site and ground-truth class
                standardized = (values - values.mean()) / standard_deviation

                for model in MODELS:
                    correct = group[f"{model}_correct"].to_numpy(dtype=bool)
                    n_correct = int(correct.sum())
                    n_errors = int((~correct).sum())

                    if n_correct < min_group_samples or n_errors < min_group_samples:
                        continue

                    records.append({
                        "site": site,
                        "true_class": true_class,
                        "scope": scope,
                        "feature": feature,
                        "model": model,
                        "annotations": len(group),
                        "correct_count": n_correct,
                        "error_count": n_errors,
                        "error_minus_correct_z": float(standardized[~correct].mean() - standardized[correct].mean())
                    })

    return pd.DataFrame(records)


def summarize_within_site_differences(details):
    """Average site-specific standardized differences with equal site weight."""
    if details.empty:
        return pd.DataFrame()

    return details.groupby(["true_class", "scope", "feature", "model"], as_index=False).agg(
        eligible_sites=("site", "nunique"),
        mean_error_minus_correct_z=("error_minus_correct_z", "mean"),
        median_error_minus_correct_z=("error_minus_correct_z", "median"),
        sites_positive=("error_minus_correct_z", lambda values: int((values > 0).sum())),
        sites_negative=("error_minus_correct_z", lambda values: int((values < 0).sum()))
    )


def compute_site_comparison(frame):
    """Compare bleaching recall for original and augmented models by site."""
    subset = frame[frame["true_class"] == "bleached"]
    records = []

    for site, group in subset.groupby("site"):
        original = float(group["original_correct"].mean())
        augmented = float(group["augmented_correct"].mean())

        records.append({
            "site": site,
            "bleached_annotations": len(group),
            "original_recall": original,
            "augmented_recall": augmented,
            "recall_change": augmented - original,
            "original_misses": int((~group["original_correct"]).sum()),
            "augmented_misses": int((~group["augmented_correct"]).sum())
        })

    return pd.DataFrame(records).sort_values(["bleached_annotations", "site"], ascending=[False, True])


def plot_bleached_quartiles(metrics, output, scope):
    """Plot bleaching recall across feature quartiles for both models."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharey=True)

    for ax, feature in zip(axes.flat, FEATURES):
        subset = metrics[
            (metrics["true_class"] == "bleached")
            & (metrics["scope"] == scope)
            & (metrics["feature"] == feature)
        ]

        for model in MODELS:
            values = subset[subset["model"] == model].sort_values("quartile")

            if values.empty:
                continue

            ax.plot(values["quartile"], 100 * values["recall"], marker="o", label=model.title())

        ax.set_title(feature.replace("_", " ").title())
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel("Feature quartile (low → high)")
        ax.set_ylabel("Bleached recall (%)")
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.2)

    axes.flat[0].legend()
    fig.suptitle(f"Bleaching recall by image characteristic — {scope} patch", fontsize=15)
    fig.tight_layout()
    fig.savefig(output / f"bleached_recall_quartiles_{scope}.png", dpi=180)
    plt.close(fig)


def plot_site_comparison(comparison, output, min_support=5):
    """Plot original and augmented bleaching recall at eligible validation sites."""
    eligible = comparison[comparison["bleached_annotations"] >= min_support].copy()

    if eligible.empty:
        return

    eligible = eligible.sort_values("original_recall")
    positions = np.arange(len(eligible))
    height = 0.38

    fig, ax = plt.subplots(figsize=(11, max(5, 0.45 * len(eligible))))
    ax.barh(positions - height / 2, 100 * eligible["original_recall"], height, label="Original")
    ax.barh(positions + height / 2, 100 * eligible["augmented_recall"], height, label="Augmented")

    labels = [f"{row.site} (n={row.bleached_annotations})" for row in eligible.itertuples()]
    ax.set_yticks(positions, labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Bleached recall (%)")
    ax.set_title(f"Bleaching recall by site (at least {min_support} bleached annotations)")
    ax.legend()
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "site_bleached_recall_comparison.png", dpi=180)
    plt.close(fig)


def print_summary(frame, quartiles, site_comparison, within_site_summary):
    """Print the most useful aggregate findings."""
    print(f"\nValidation annotations: {len(frame):,}")
    print(f"Sites: {frame['site'].nunique():,}")

    for model in MODELS:
        print(f"\n{model.upper()}")

        for true_class in CLASSES:
            subset = frame[frame["true_class"] == true_class]
            recall = subset[f"{model}_correct"].mean()
            print(f"{true_class}: recall={recall:.2%} | annotations={len(subset):,}")

    print("\nBLEACHED RECALL BY SITE-SUPPORT THRESHOLD")

    for minimum in (1, 5, 10, 20):
        eligible = site_comparison[site_comparison["bleached_annotations"] >= minimum]

        print(
            f"Minimum {minimum:2d} | sites={len(eligible):2d} | "
            f"original={eligible['original_recall'].mean():.2%} | "
            f"augmented={eligible['augmented_recall'].mean():.2%}"
        )

    print("\nCENTRAL-REGION BLEACHING RECALL BY FEATURE QUARTILE")

    subset = quartiles[
        (quartiles["true_class"] == "bleached")
        & (quartiles["scope"] == "center")
    ]

    for feature in FEATURES:
        feature_rows = subset[subset["feature"] == feature]
        pivot = feature_rows.pivot(index="quartile", columns="model", values="recall")
        print(f"\n{feature}")
        print((100 * pivot).round(1).to_string())

    if not within_site_summary.empty:
        print("\nWITHIN-SITE DIFFERENCES FOR BLEACHED ANNOTATIONS")
        subset = within_site_summary[
            (within_site_summary["true_class"] == "bleached")
            & (within_site_summary["scope"] == "center")
        ]

        print(subset[[
            "feature", "model", "eligible_sites",
            "mean_error_minus_correct_z", "sites_positive", "sites_negative"
        ]].round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-predictions", type=Path, required=True)
    parser.add_argument("--augmented-predictions", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--center-size", type=int, default=64)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    if args.center_size < 3 or args.center_size > 224:
        parser.error("Center size must be between 3 and 224.")

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    predictions = load_predictions(args.original_predictions, args.augmented_predictions)
    dataset = CoralPatchDataset("val", root=args.data_root, return_index=True)

    try:
        if len(dataset) != len(predictions):
            raise ValueError("Validation dataset size does not match prediction records.")

        if not predictions["dataset_index"].between(0, len(dataset) - 1).all():
            raise ValueError("Prediction indices fall outside the validation dataset.")

        index_labels = dataset.index.iloc[predictions["dataset_index"].to_numpy()]["label"].to_numpy() if "label" in dataset.index.columns else None

        if index_labels is not None and set(index_labels).issubset(set(CLASSES)):
            if not np.array_equal(index_labels, predictions["true_class"].to_numpy()):
                raise ValueError("Annotation labels do not match the validation dataset.")

        features = load_or_extract_features(dataset, predictions, output, args.center_size, args.recompute)

    finally:
        dataset.close()

    frame = predictions.merge(features, on="dataset_index", validate="one_to_one")

    if len(frame) != len(predictions):
        raise ValueError("Not every annotation has a corresponding image feature record.")

    quartiles = compute_quartile_metrics(frame)
    error_features = compute_error_feature_summary(frame)
    within_site = compute_within_site_differences(frame)
    within_site_summary = summarize_within_site_differences(within_site)
    site_comparison = compute_site_comparison(frame)

    frame.to_csv(output / "image_characteristic_predictions.csv", index=False)
    quartiles.to_csv(output / "feature_quartile_metrics.csv", index=False)
    error_features.to_csv(output / "correct_vs_error_features.csv", index=False)
    within_site.to_csv(output / "within_site_feature_differences.csv", index=False)
    within_site_summary.to_csv(output / "within_site_feature_summary.csv", index=False)
    site_comparison.to_csv(output / "site_bleached_comparison.csv", index=False)

    for scope in SCOPES:
        plot_bleached_quartiles(quartiles, output, scope)

    plot_site_comparison(site_comparison, output)
    print_summary(frame, quartiles, site_comparison, within_site_summary)

    print(f"\nResults saved to: {output}", flush=True)


if __name__ == "__main__":
    main()
