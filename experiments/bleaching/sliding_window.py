
"""Generate a spatial bleaching map from one full-resolution NOAA photograph."""

from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm

from reefvision.bleaching.data_loader import CLASSES, get_transforms
from scripts.bleaching.train import build_model, get_device

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/bleaching/sliding_window"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

def get_coord_columns(df):
    candidates = [
        ("x", "y"),
        ("point_x", "point_y"),
        ("pixel_x", "pixel_y"),
        ("col", "row"),
        ("column", "row"),
    ]
    for x_col, y_col in candidates:
        if x_col in df.columns and y_col in df.columns:
            return x_col, y_col
    return None, None

def find_checkpoint():
    candidates = list((ROOT / "outputs/bleaching").rglob("best_model.pt"))
    candidates += list((ROOT / "experiments/bleaching").rglob("best_model.pt"))
    candidates = [p for p in candidates if "dinov3" in str(p).lower()]

    center = [p for p in candidates if "center" in str(p).lower()]
    candidates = center or candidates

    if not candidates:
        raise FileNotFoundError("No DINOv3 best_model.pt found. Specify --checkpoint.")

    return max(candidates, key=lambda p: p.stat().st_mtime)


def find_test_image():
    index_path = Path("/content/coralnet/packaged/patch_index.csv")
    if not index_path.exists():
        raise FileNotFoundError("Missing patch_index.csv. Specify --image.")

    index = pd.read_csv(index_path)
    test = index[index["split"] == "test"]
    if test.empty:
        raise ValueError("No test annotations found.")

    # Prefer photographs with known bleached annotations for visualization.
    bleached = test[test["class"] == "bleached"]["image"].value_counts()
    names = list(bleached.index) + list(test["image"].dropna().unique())
    names = list(dict.fromkeys(str(n) for n in names))

    image_paths = {}
    for path in (ROOT / "data").rglob("*"):
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            image_paths.setdefault(path.name.lower(), path)

    for name in names:
        path = image_paths.get(Path(name).name.lower())
        if path is None:
            continue

        with Image.open(path) as image:
            if min(image.size) >= 224:
                return path

    raise FileNotFoundError(
        "Could not find original NOAA test photographs under data/. "
        "Specify --image with the path to a full photograph."
    )


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if checkpoint["architecture"] != "dinov3_small":
        raise ValueError("Expected a DINOv3 Small checkpoint.")

    if tuple(checkpoint["classes"]) != tuple(CLASSES):
        raise ValueError("Checkpoint class order does not match.")

    pooling = checkpoint.get("pooling", "cls")
    model = build_model("dinov3_small", pretrained=False, pooling=pooling)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device).eval()

    print(f"Model: DINOv3 Small ({pooling} pooling)")
    print(f"Checkpoint: {checkpoint_path}")
    return model


def sliding_window(model, image, device, stride=64, batch_size=8):
    width, height = image.size
    patch_size = 224
    half = patch_size // 2

    array = np.asarray(image)
    padded = np.pad(array, ((half, half), (half, half), (0, 0)), mode="reflect")

    xs = np.arange(stride // 2, width, stride)
    ys = np.arange(stride // 2, height, stride)
    points = [(int(x), int(y)) for y in ys for x in xs]

    transform = get_transforms("test")
    predictions = []

    with torch.inference_mode():
        for start in tqdm(range(0, len(points), batch_size), desc="Sliding-window inference"):
            batch_points = points[start:start + batch_size]
            patches = []

            for x, y in batch_points:
                patch = padded[y:y + patch_size, x:x + patch_size]
                patches.append(transform(Image.fromarray(patch)))

            batch = torch.stack(patches).to(device)
            probabilities = torch.softmax(model(batch), dim=1)
            predictions.append(probabilities.cpu().numpy())

    probabilities = np.concatenate(predictions)
    probability_grid = probabilities.reshape(len(ys), len(xs), len(CLASSES))

    # Interpolate coarse predictions for visualization, not pixel-level ground truth.
    dense = np.stack([
        np.asarray(
            Image.fromarray(probability_grid[:, :, i].astype(np.float32), mode="F")
            .resize((width, height), Image.Resampling.BILINEAR)
        )
        for i in range(len(CLASSES))
    ], axis=-1)

    return xs, ys, probability_grid, dense


def save_results(image, xs, ys, grid, dense, output, image_name, annotations=None):
    output.mkdir(parents=True, exist_ok=True)

    stem = Path(image_name).stem
    array = np.asarray(image)
    class_map = dense.argmax(axis=-1)
    bleached = dense[:, :, CLASSES.index("bleached")]

    colors = np.array([
        [0.1, 0.75, 0.35],  # healthy
        [1.0, 0.25, 0.20],  # bleached
        [0.2, 0.45, 0.95],  # other
    ])

    class_overlay = (0.55 * array / 255 + 0.45 * colors[class_map]).clip(0, 1)

    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    axes[0].imshow(image)
    if annotations is not None and not annotations.empty:
        bleached_ann = annotations[annotations["class"] == "bleached"]

        axes[0].scatter(bleached_ann["x"], bleached_ann["y"], marker="x", s=130, c="red", linewidths=2.5, label="Ground-truth bleached")

        if not bleached_ann.empty:
            axes[0].legend(loc="lower right")
    axes[0].set_title("Original NOAA photograph")

    axes[1].imshow(class_overlay)
    axes[1].set_title("Predicted classes\nGreen: healthy | Red: bleached | Blue: other")

    axes[2].imshow(image)
    heatmap = axes[2].imshow(bleached, cmap="inferno", vmin=0, vmax=1, alpha=0.65)
    axes[2].set_title("Bleaching probability")
    fig.colorbar(heatmap, ax=axes[2], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output / f"{stem}_bleaching_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    rows = []
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            probs = grid[iy, ix]
            rows.append({
                "image": image_name,
                "x": int(x),
                "y": int(y),
                "predicted_class": CLASSES[int(probs.argmax())],
                **{f"prob_{name}": float(probs[i]) for i, name in enumerate(CLASSES)}
            })

    pd.DataFrame(rows).to_csv(output / f"{stem}_grid_predictions.csv", index=False)

    # Separate ground-truth bleached annotation plot
    if annotations is not None and len(annotations) > 0:
        x_col, y_col = get_coord_columns(annotations)
        if x_col is not None and y_col is not None:
            bleached_ann = annotations[annotations["class"] == "bleached"].copy()

            fig, ax = plt.subplots(figsize=(8, 8))
            ax.imshow(image)
            if len(bleached_ann) > 0:
                ax.scatter(
                    bleached_ann[x_col],
                    bleached_ann[y_col],
                    marker="x",
                    s=120,
                    c="red",
                    linewidths=2.5,
                    label="Ground-truth bleached"
                )
                ax.legend(loc="upper right")
            ax.set_title(f"Ground-truth bleached annotations ({len(bleached_ann)})")
            ax.axis("off")
            fig.tight_layout()
            fig.savefig(output / f"{stem}_ground_truth_bleached.png", dpi=180, bbox_inches="tight")
            plt.close(fig)

    predicted = grid.argmax(axis=-1)
    counts = np.bincount(predicted.ravel(), minlength=len(CLASSES))

    print(f"\nGrid points: {len(xs) * len(ys):,}")
    for name, count in zip(CLASSES, counts):
        print(f"{name}: {count / counts.sum():.1%} of grid predictions")

    print(f"Saved figure: {output / f'{stem}_bleaching_heatmap.png'}")
    print(f"Saved predictions: {output / f'{stem}_grid_predictions.csv'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    if args.stride < 1 or args.batch_size < 1 or args.max_side < 0:
        parser.error("Invalid stride, batch size, or maximum image size.")

    image_path = args.image or find_test_image()
    checkpoint_path = args.checkpoint or find_checkpoint()

    print(f"Image: {image_path}")
    image = Image.open(image_path).convert("RGB")

    index_path = Path("/content/coralnet/packaged/patch_index.csv")
    annotations = None
    if index_path.exists():
        index = pd.read_csv(index_path)
        annotations = index[(index["split"] == "test") & (index["image"] == image_path.name)].copy()
        print(f"Plotting {len(annotations)} NOAA annotations, including {(annotations['class'] == 'bleached').sum()} bleached points")
        if not annotations.empty:
            print("\nNOAA ground-truth labels:")
            print(annotations[["annotation_id", "class"]].to_string(index=False))
            print("\nClass counts:")
            print(annotations["class"].value_counts().to_string())

    original_width, original_height = image.size

    if args.max_side and max(image.size) > args.max_side:
        scale = args.max_side / max(image.size)
        size = tuple(max(224, round(dim * scale)) for dim in image.size)
        image = image.resize(size, Image.Resampling.BILINEAR)

    if annotations is not None:
        annotations["x"] = annotations["column"] * image.width / original_width
        annotations["y"] = annotations["row"] * image.height / original_height

    print(f"Inference dimensions: {image.size}")

    device = get_device()
    print(f"Device: {device}")

    model = load_model(checkpoint_path, device)
    xs, ys, grid, dense = sliding_window(model, image, device, args.stride, args.batch_size)
    save_results(image, xs, ys, grid, dense, args.output, image_path.name, annotations)


if __name__ == "__main__":
    main()
