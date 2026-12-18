
"""Analyze coral bleaching classification errors across validation sites and models."""

from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from tqdm.auto import tqdm

from reefvision.bleaching.data_loader import CLASSES, CLASS_TO_IDX, IMAGENET_MEAN, IMAGENET_STD, CoralPatchDataset, make_dataloader
from scripts.bleaching.train import build_model, get_device

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data/processed/coralnet/packaged"
OUTPUT = ROOT / "outputs/bleaching/error_analysis"


def load_model(path, expected_architecture, device):
    """Load a previously selected model without initializing pretrained weights."""
    # load checkpoints only from trusted project training runs
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    if checkpoint.get("architecture") != expected_architecture:
        raise ValueError(f"Checkpoint architecture mismatch: {path}")

    if tuple(checkpoint.get("classes", ())) != tuple(CLASSES):
        raise ValueError(f"Checkpoint class mapping mismatch: {path}")

    model = build_model(expected_architecture, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device).eval()

    print(f"{expected_architecture}: checkpoint epoch {checkpoint['epoch']}", flush=True)
    return model


def run_inference(models, dataset, batch_size, num_workers, device):
    """Collect aligned predictions and probabilities for both architectures."""
    loader = make_dataloader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False)

    indices = []
    targets = []
    probabilities = {name: [] for name in models}

    with torch.inference_mode():
        for images, labels, batch_indices in tqdm(loader, desc="Validation inference", dynamic_ncols=True):
            images = images.to(device, non_blocking=True)

            for name, model in models.items():
                with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
                    logits = model(images)

                probabilities[name].append(torch.softmax(logits.float(), dim=1).cpu().numpy())

            targets.extend(labels.tolist())
            indices.extend(batch_indices.tolist())

    indices = np.asarray(indices, dtype=int)
    targets = np.asarray(targets, dtype=int)

    if len(indices) != len(dataset) or len(np.unique(indices)) != len(dataset):
        raise ValueError("Validation inference did not return each annotation exactly once.")

    if not np.array_equal(targets, dataset.labels[indices].numpy()):
        raise ValueError("Predicted annotations are not aligned with dataset labels.")

    return indices, targets, {name: np.concatenate(values, axis=0) for name, values in probabilities.items()}


def build_predictions(dataset, indices, targets, probabilities):
    """Combine validation metadata, ground truth, and model predictions."""
    frame = dataset.index.iloc[indices].copy().reset_index(drop=True)
    frame.insert(0, "dataset_index", indices)
    frame["true_class"] = [CLASSES[i] for i in targets]

    for name, probs in probabilities.items():
        predicted = probs.argmax(axis=1)
        frame[f"{name}_prediction"] = [CLASSES[i] for i in predicted]
        frame[f"{name}_confidence"] = probs.max(axis=1)
        frame[f"{name}_correct"] = predicted == targets

        for i, label in enumerate(CLASSES):
            frame[f"{name}_prob_{label}"] = probs[:, i]

    frame["both_correct"] = frame["efficientnet_correct"] & frame["resnet_correct"]
    frame["both_wrong"] = ~frame["efficientnet_correct"] & ~frame["resnet_correct"]
    frame["efficientnet_only_wrong"] = ~frame["efficientnet_correct"] & frame["resnet_correct"]
    frame["resnet_only_wrong"] = frame["efficientnet_correct"] & ~frame["resnet_correct"]
    frame["same_wrong_prediction"] = frame["both_wrong"] & (frame["efficientnet_prediction"] == frame["resnet_prediction"])

    return frame


def get_metrics(targets, predictions):
    """Calculate aggregate classification metrics for all three classes."""
    y_true = np.asarray([CLASS_TO_IDX[label] for label in targets])
    y_pred = np.asarray([CLASS_TO_IDX[label] for label in predictions])
    labels = list(range(len(CLASSES)))

    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(np.mean(f1)),
        "balanced_accuracy": float(np.mean(recall)),
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i])
            }
            for i, label in enumerate(CLASSES)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels)
    }


def compute_site_metrics(frame):
    """Report per-site classification metrics with explicit class support counts."""
    records = []

    for site, group in frame.groupby("site", dropna=False):
        true_labels = group["true_class"].to_numpy()
        support = group["true_class"].value_counts()
        present = [label for label in CLASSES if support.get(label, 0) > 0]

        for model in ("efficientnet", "resnet"):
            predictions = group[f"{model}_prediction"].to_numpy()
            metrics = get_metrics(true_labels, predictions)

            # calculate site macro F1 over classes actually present in ground truth
            present_f1 = [metrics["per_class"][label]["f1"] for label in present]
            present_recall = [metrics["per_class"][label]["recall"] for label in present]

            record = {
                "site": site,
                "model": model,
                "annotations": len(group),
                "photographs": group["image"].nunique(),
                "classes_present": len(present),
                "accuracy": metrics["accuracy"],
                "macro_f1_present_classes": float(np.mean(present_f1)),
                "balanced_accuracy_present_classes": float(np.mean(present_recall)),
                "healthy_count": int(support.get("healthy", 0)),
                "bleached_count": int(support.get("bleached", 0)),
                "other_count": int(support.get("other", 0))
            }

            for label in CLASSES:
                values = metrics["per_class"][label]
                available = support.get(label, 0) > 0
                record[f"{label}_precision"] = values["precision"] if available else np.nan
                record[f"{label}_recall"] = values["recall"] if available else np.nan
                record[f"{label}_f1"] = values["f1"] if available else np.nan

            records.append(record)

    return pd.DataFrame(records).sort_values(["model", "site"]).reset_index(drop=True)


def compute_site_comparison(frame, site_metrics):
    """Compare site-level errors and differences between the two architectures."""
    efficientnet = site_metrics[site_metrics["model"] == "efficientnet"].drop(columns="model").set_index("site")
    resnet = site_metrics[site_metrics["model"] == "resnet"].drop(columns="model").set_index("site")

    comparison = efficientnet.add_prefix("efficientnet_").join(resnet.add_prefix("resnet_"))

    comparison["macro_f1_difference"] = comparison["efficientnet_macro_f1_present_classes"] - comparison["resnet_macro_f1_present_classes"]
    comparison["bleached_recall_difference"] = comparison["efficientnet_bleached_recall"] - comparison["resnet_bleached_recall"]

    agreement = frame.groupby("site", dropna=False).agg(
        both_correct=("both_correct", "sum"),
        both_wrong=("both_wrong", "sum"),
        same_wrong_prediction=("same_wrong_prediction", "sum"),
        efficientnet_only_wrong=("efficientnet_only_wrong", "sum"),
        resnet_only_wrong=("resnet_only_wrong", "sum")
    )

    comparison = comparison.join(agreement)
    return comparison.reset_index()


def compute_error_summary(frame):
    """Count directional classification errors and shared errors."""
    records = []

    for true_class in CLASSES:
        for predicted_class in CLASSES:
            if true_class == predicted_class:
                continue

            subset = frame[frame["true_class"] == true_class]

            efficientnet_wrong = subset["efficientnet_prediction"] == predicted_class
            resnet_wrong = subset["resnet_prediction"] == predicted_class

            records.append({
                "true_class": true_class,
                "predicted_class": predicted_class,
                "efficientnet_errors": int(efficientnet_wrong.sum()),
                "resnet_errors": int(resnet_wrong.sum()),
                "both_make_same_error": int((efficientnet_wrong & resnet_wrong).sum())
            })

    return pd.DataFrame(records)


def plot_site_performance(site_metrics, output, min_bleached=20):
    """Visualize site-level bleaching recall for both architectures."""
    eligible = site_metrics[site_metrics["bleached_count"] >= min_bleached]

    if eligible.empty:
        print(f"No sites contain at least {min_bleached} bleached annotations; skipping recall plot.")
        return

    pivot = eligible.pivot(index="site", columns="model", values="bleached_recall")
    counts = eligible.drop_duplicates("site").set_index("site")["bleached_count"]

    pivot = pivot.sort_values("efficientnet")
    positions = np.arange(len(pivot))
    width = 0.38

    fig, ax = plt.subplots(figsize=(max(11, len(pivot) * 0.65), 6))
    ax.bar(positions - width / 2, pivot["efficientnet"], width, label="EfficientNet-B0")
    ax.bar(positions + width / 2, pivot["resnet"], width, label="ResNet-50")
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{site}\n(n={counts.loc[site]})" for site in pivot.index], rotation=60, ha="right")
    ax.set_ylabel("Bleached recall")
    ax.set_ylim(0, 1)
    ax.set_title(f"Validation bleaching recall by site (minimum {min_bleached} bleached annotations)")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "site_bleached_recall.png", dpi=180)
    plt.close(fig)


def plot_confusion_matrices(frame, output):
    """Save row-normalized and count-based confusion matrices."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, model, title in zip(axes, ("efficientnet", "resnet"), ("EfficientNet-B0", "ResNet-50")):
        metrics = get_metrics(frame["true_class"], frame[f"{model}_prediction"])
        counts = metrics["confusion_matrix"]
        totals = counts.sum(axis=1, keepdims=True)
        normalized = counts / np.maximum(totals, 1)

        ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(CLASSES)), CLASSES)
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(title)

        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                color = "white" if normalized[i, j] > 0.5 else "black"
                ax.text(j, i, f"{counts[i, j]:,}\n{normalized[i, j]:.1%}", ha="center", va="center", color=color)

    fig.tight_layout()
    fig.savefig(output / "confusion_matrices.png", dpi=180)
    plt.close(fig)


def select_examples(frame, mask, count, seed):
    """Select a reproducible, site-diverse subset of annotations."""
    candidates = frame.loc[mask].copy()

    if candidates.empty:
        return candidates

    # avoid filling every image grid with near-duplicate annotations from one photograph
    candidates = candidates.sample(frac=1, random_state=seed)
    candidates = candidates.drop_duplicates(["site", "image"])
    candidates["_order"] = candidates.groupby("site", dropna=False).cumcount()
    candidates = candidates.sort_values("_order", kind="stable")

    return candidates.head(count).drop(columns="_order")


def patch_to_rgb(dataset, index):
    """Undo ImageNet normalization for visual inspection."""
    image, _, _ = dataset[int(index)]
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    rgb = (image.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    return rgb


def plot_example_grid(dataset, frame, mask, path, title, count=24, seed=42):
    """Save actual validation patches with ground truth and both model predictions."""
    examples = select_examples(frame, mask, count, seed)

    if examples.empty:
        print(f"No examples for: {title}")
        return

    columns = min(4, len(examples))
    rows = int(np.ceil(len(examples) / columns))

    fig, axes = plt.subplots(rows, columns, figsize=(columns * 4, rows * 4.5), squeeze=False)
    fig.suptitle(f"{title} (showing {len(examples)} annotations)", fontsize=14)

    for ax in axes.flat:
        ax.axis("off")

    for ax, (_, item) in zip(axes.flat, examples.iterrows()):
        rgb = patch_to_rgb(dataset, item["dataset_index"])
        ax.imshow(rgb)

        ax.set_title(
            f"True: {item['true_class']} | Site: {item['site']}\n"
            f"Eff: {item['efficientnet_prediction']} ({item['efficientnet_confidence']:.0%})\n"
            f"Res: {item['resnet_prediction']} ({item['resnet_confidence']:.0%})",
            fontsize=9
        )

    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_example_grids(dataset, frame, output, count, seed):
    """Generate representative error categories and correctly classified controls."""
    directory = output / "misclassifications"
    directory.mkdir(parents=True, exist_ok=True)

    true = frame["true_class"]
    eff = frame["efficientnet_prediction"]
    res = frame["resnet_prediction"]

    categories = {
        "bleached_as_healthy": ((true == "bleached") & ((eff == "healthy") | (res == "healthy"))),
        "healthy_as_bleached": ((true == "healthy") & ((eff == "bleached") | (res == "bleached"))),
        "bleached_as_other": ((true == "bleached") & ((eff == "other") | (res == "other"))),
        "other_as_coral": ((true == "other") & ((eff != "other") | (res != "other"))),
        "shared_errors": frame["both_wrong"],
        "same_wrong_prediction": frame["same_wrong_prediction"],
        "efficientnet_only_errors": frame["efficientnet_only_wrong"],
        "resnet_only_errors": frame["resnet_only_wrong"],
        "correct_bleached_controls": frame["both_correct"] & (true == "bleached"),
        "correct_healthy_controls": frame["both_correct"] & (true == "healthy")
    }

    for i, (name, mask) in enumerate(categories.items()):
        plot_example_grid(dataset, frame, mask, directory / f"{name}.png", name.replace("_", " ").title(), count, seed + i)
        print(f"{name}: {int(mask.sum()):,} eligible annotations", flush=True)


def print_summary(frame, site_metrics):
    """Print aggregate metrics, model agreement, and difficult sites."""
    print(f"\nValidation annotations: {len(frame):,}")
    print(f"Validation photographs: {frame['image'].nunique():,}")
    print(f"Validation sites: {frame['site'].nunique():,}")

    for model in ("efficientnet", "resnet"):
        metrics = get_metrics(frame["true_class"], frame[f"{model}_prediction"])
        print(f"\n{model.upper()}")
        print(f"Accuracy: {metrics['accuracy']:.2%}")
        print(f"Macro F1: {metrics['macro_f1']:.2%}")
        print(f"Balanced accuracy: {metrics['balanced_accuracy']:.2%}")

        for label in CLASSES:
            values = metrics["per_class"][label]
            print(f"{label}: precision={values['precision']:.2%}, recall={values['recall']:.2%}, F1={values['f1']:.2%}")

    print("\nMODEL AGREEMENT")
    for name in ("both_correct", "both_wrong", "same_wrong_prediction", "efficientnet_only_wrong", "resnet_only_wrong"):
        print(f"{name}: {int(frame[name].sum()):,}")

    for model in ("efficientnet", "resnet"):
        sites = site_metrics[(site_metrics["model"] == model) & (site_metrics["bleached_count"] >= 20)]
        sites = sites.sort_values("bleached_recall").head(10)

        print(f"\n{model.upper()} — lowest bleaching recall (sites with >=20 bleached annotations)")
        if sites.empty:
            print("No eligible sites.")
        else:
            print(sites[["site", "bleached_count", "healthy_count", "other_count", "bleached_recall", "bleached_f1", "accuracy"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efficientnet-checkpoint", type=Path, required=True)
    parser.add_argument("--resnet-checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--examples-per-grid", type=int, default=24)
    parser.add_argument("--min-bleached", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.batch_size < 1 or args.num_workers < 0 or args.examples_per_grid < 1 or args.min_bleached < 1:
        parser.error("Batch size, examples per grid, and minimum bleached support must be positive; workers must be nonnegative.")

    for checkpoint in (args.efficientnet_checkpoint, args.resnet_checkpoint):
        if not checkpoint.is_file():
            parser.error(f"Missing checkpoint: {checkpoint}")

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"Device: {device}", flush=True)

    dataset = CoralPatchDataset("val", root=args.data_root, return_index=True)

    try:
        models = {
            "efficientnet": load_model(args.efficientnet_checkpoint, "efficientnet_b0", device),
            "resnet": load_model(args.resnet_checkpoint, "resnet50", device)
        }

        indices, targets, probabilities = run_inference(models, dataset, args.batch_size, args.num_workers, device)

        del models
        if device.type == "cuda":
            torch.cuda.empty_cache()

        frame = build_predictions(dataset, indices, targets, probabilities)
        site_metrics = compute_site_metrics(frame)
        site_comparison = compute_site_comparison(frame, site_metrics)
        error_summary = compute_error_summary(frame)

        frame.to_csv(output / "validation_predictions.csv", index=False)
        site_metrics.to_csv(output / "site_metrics.csv", index=False)
        site_comparison.to_csv(output / "site_comparison.csv", index=False)
        error_summary.to_csv(output / "error_summary.csv", index=False)

        print_summary(frame, site_metrics)
        plot_site_performance(site_metrics, output, min_bleached=args.min_bleached)
        plot_confusion_matrices(frame, output)
        save_example_grids(dataset, frame, output, args.examples_per_grid, args.seed)

    finally:
        dataset.close()

    print(f"\nAnalysis saved to: {output}", flush=True)


if __name__ == "__main__":
    main()
