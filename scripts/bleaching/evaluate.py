
"""Evaluate ReefVision against CoralNet on NOAA's held-out test annotations."""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from reefvision.bleaching.data_loader import CLASSES, CLASS_TO_IDX, CoralPatchDataset, make_dataloader
from reefvision.bleaching.patches import LABELS
from scripts.bleaching.train import build_model, compute_metrics, get_device

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data/processed/coralnet/packaged"
OUTPUT = ROOT / "results/bleaching/evaluation"


def load_model(checkpoint_path, device):
    """Load the selected classifier without downloading pretrained weights."""
    # checkpoints must come from a trusted source
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    architecture = checkpoint["architecture"]

    if tuple(checkpoint["classes"]) != tuple(CLASSES):
        raise ValueError("Checkpoint class order does not match the dataset.")

    pooling = checkpoint.get("pooling", checkpoint.get("config", {}).get("pooling", "cls"))
    model = build_model(architecture=architecture, pretrained=False, pooling=pooling)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print(f"Architecture: {architecture}")
    print(f"Selected epoch: {checkpoint['epoch']}")
    print(f"Checkpoint validation macro F1: {checkpoint['validation_metrics']['macro_f1']:.4f}")

    return model, architecture


def predict(model, loader, device):
    """Run deterministic inference and collect probabilities and annotation indices."""
    indices = []
    probabilities = []

    model.eval()

    with torch.inference_mode():
        for images, _, batch_indices in tqdm(loader, desc="Test inference", dynamic_ncols=True):
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)

            indices.extend(batch_indices.tolist())
            probabilities.append(probs.cpu().numpy())

    return np.asarray(indices), np.concatenate(probabilities, axis=0)


def save_confusion_matrix(metrics, output_path):
    """Save a confusion matrix with explicit true and predicted class labels."""
    matrix = pd.DataFrame(metrics["confusion_matrix"], index=CLASSES, columns=CLASSES)
    matrix.index.name = "true_class"
    matrix.columns.name = "predicted_class"
    matrix.to_csv(output_path)


def print_metrics(name, metrics):
    """Display overall and class-specific classification performance."""
    print(f"\n{name.upper()}")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"Macro F1: {metrics['macro_f1']:.2%}")
    print(f"Balanced accuracy: {metrics['balanced_accuracy']:.2%}")

    print("\nClass       Precision    Accuracy/Recall    F1    Support")

    for label in CLASSES:
        values = metrics["per_class"][label]
        print(f"{label:<11} {values['precision']:>8.2%} {values['recall']:>16.2%} {values['f1']:>9.2%} {values['support']:>8,}")

    print("\nConfusion matrix (rows=true, columns=predicted):")
    print(pd.DataFrame(metrics["confusion_matrix"], index=CLASSES, columns=CLASSES).to_string())


def evaluate(args):
    """Evaluate ReefVision and CoralNet on identical held-out test patches."""
    device = get_device()
    print(f"Device: {device}")

    dataset = CoralPatchDataset("test", root=args.data_root, return_index=True)
    loader = make_dataloader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)

    model, architecture = load_model(args.checkpoint, device)

    try:
        indices, probabilities = predict(model, loader, device)
    finally:
        dataset.close()

    if len(indices) != len(dataset) or len(set(indices.tolist())) != len(dataset):
        raise ValueError("Inference did not return exactly one prediction per test annotation.")

    predictions = dataset.index.iloc[indices].copy().reset_index(drop=True)

    if "machine_label" not in predictions.columns:
        raise ValueError("CoralNet machine predictions are missing from the patch index.")

    if predictions["machine_label"].isna().any():
        raise ValueError("Some CoralNet machine predictions are missing.")

    predictions["coralnet_class"] = predictions["machine_label"].map(LABELS)

    if predictions["coralnet_class"].isna().any():
        unexpected = predictions.loc[predictions["coralnet_class"].isna(), "machine_label"].unique()
        raise ValueError(f"Unrecognized CoralNet labels: {unexpected}")

    predicted_indices = probabilities.argmax(axis=1)
    predictions["reefvision_class"] = [CLASSES[i] for i in predicted_indices]
    predictions["reefvision_confidence"] = probabilities.max(axis=1)

    for i, label in enumerate(CLASSES):
        predictions[f"prob_{label}"] = probabilities[:, i]

    true_labels = predictions["class"].map(CLASS_TO_IDX).to_numpy()
    coralnet_labels = predictions["coralnet_class"].map(CLASS_TO_IDX).to_numpy()

    reefvision_metrics = compute_metrics(true_labels, predicted_indices)
    coralnet_metrics = compute_metrics(true_labels, coralnet_labels)

    print(f"\nTest annotations: {len(predictions):,}")
    print(f"Test photographs: {predictions['image'].nunique():,}")
    print(f"Test sites: {predictions['site'].nunique():,}")

    print_metrics("ReefVision", reefvision_metrics)
    print_metrics("CoralNet", coralnet_metrics)

    print("\nPAIRED COMPARISON")
    print(f"Overall accuracy difference: {(reefvision_metrics['accuracy'] - coralnet_metrics['accuracy']) * 100:+.2f} percentage points")
    print(f"Macro F1 difference: {(reefvision_metrics['macro_f1'] - coralnet_metrics['macro_f1']) * 100:+.2f} percentage points")
    print(f"Bleached recall difference: {(reefvision_metrics['per_class']['bleached']['recall'] - coralnet_metrics['per_class']['bleached']['recall']) * 100:+.2f} percentage points")

    output = Path(args.output_dir) / architecture
    output.mkdir(parents=True, exist_ok=True)

    predictions["reefvision_correct"] = predictions["reefvision_class"] == predictions["class"]
    predictions["coralnet_correct"] = predictions["coralnet_class"] == predictions["class"]

    predictions.to_csv(output / "test_predictions.csv", index=False)
    save_confusion_matrix(reefvision_metrics, output / "reefvision_confusion_matrix.csv")
    save_confusion_matrix(coralnet_metrics, output / "coralnet_confusion_matrix.csv")

    results = {
        "architecture": architecture,
        "checkpoint": str(args.checkpoint),
        "test_annotations": len(predictions),
        "test_photographs": int(predictions["image"].nunique()),
        "test_sites": int(predictions["site"].nunique()),
        "reefvision": reefvision_metrics,
        "coralnet": coralnet_metrics
    }

    with open(output / "test_metrics.json", "w") as file:
        json.dump(results, file, indent=2)

    print(f"\nResults saved to: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")

    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("Batch size must be positive and workers cannot be negative.")

    evaluate(args)


if __name__ == "__main__":
    main()
