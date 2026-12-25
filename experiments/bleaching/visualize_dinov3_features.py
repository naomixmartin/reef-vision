"""Visualize DINOv3 interpretability outputs: token Grad-CAM, attention maps, and patch PCA."""

from collections import OrderedDict
from io import BytesIO
from pathlib import Path
import argparse
import math

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tarfile
import torch
from PIL import Image
from sklearn.decomposition import PCA

from reefvision.bleaching.data_loader import CLASSES, CLASS_TO_IDX, CoralPatchDataset, get_transforms
from reefvision.bleaching.dinov3_model import Dinov3Classifier

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = ROOT / "data/processed/coralnet/packaged"


class PatchReader:
    """Read original RGB patches directly from TAR shards."""

    def __init__(self, root, max_open_shards=4):
        self.root = Path(root)
        self.max_open_shards = max_open_shards
        self._archives = OrderedDict()

    def _get_archive(self, shard):
        shard = str(shard)
        if shard in self._archives:
            self._archives.move_to_end(shard)
            return self._archives[shard]

        archive = tarfile.open(self.root / shard, mode="r:")
        self._archives[shard] = archive

        if len(self._archives) > self.max_open_shards:
            _, oldest = self._archives.popitem(last=False)
            oldest.close()

        return archive

    def read(self, shard, member):
        archive = self._get_archive(shard)
        file = archive.extractfile(str(member))
        if file is None:
            raise FileNotFoundError(f"Missing patch {member} in {shard}")

        with file:
            data = file.read()

        with Image.open(BytesIO(data)) as image:
            return image.convert("RGB")

    def close(self):
        for archive in self._archives.values():
            archive.close()
        self._archives.clear()


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    architecture = checkpoint.get("architecture")
    pooling = checkpoint.get("pooling", checkpoint.get("config", {}).get("pooling", "cls"))

    if architecture != "dinov3_small":
        raise ValueError(f"{checkpoint_path} is not a DINOv3 checkpoint.")

    model = Dinov3Classifier(num_classes=len(CLASSES), pretrained=False, pooling=pooling)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.backbone.set_attn_implementation("eager")
    model = model.to(device)
    model.eval()
    return model, pooling, checkpoint


def read_patch_index(data_root, split):
    index_path = Path(data_root) / "patch_index.csv"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing patch index: {index_path}")

    index = pd.read_csv(index_path)
    required = {"split", "shard", "member", "class", "source_split", "annotation_id", "image", "site"}
    missing = required - set(index.columns)
    if missing:
        raise ValueError(f"Missing patch index columns: {sorted(missing)}")

    subset = index[index["split"] == split].reset_index(drop=True).copy()
    if subset.empty:
        raise ValueError(f"No rows found for split={split}")
    return subset


def select_examples(index, args):
    if args.examples_csv is not None:
        examples = pd.read_csv(args.examples_csv)
        required = {"source_split", "annotation_id"}
        missing = required - set(examples.columns)
        if missing:
            raise ValueError(f"Examples CSV missing columns: {sorted(missing)}")

        merged = examples.merge(
            index,
            on=["source_split", "annotation_id"],
            how="left",
            validate="many_to_one",
            suffixes=("", "_index")
        )

        if merged[["shard", "member"]].isna().any().any():
            missing_rows = merged[merged["shard"].isna()][["source_split", "annotation_id"]].drop_duplicates()
            raise ValueError(f"Some requested examples were not found in split={args.split}:\n{missing_rows}")

        if args.class_filter is not None:
            merged = merged[merged["class"] == args.class_filter].copy()

        return merged.head(args.max_examples).reset_index(drop=True)

    subset = index.copy()

    if args.class_filter is not None:
        subset = subset[subset["class"] == args.class_filter].copy()

    if args.site is not None:
        subset = subset[subset["site"] == args.site].copy()

    if subset.empty:
        raise ValueError("No examples remain after filtering.")

    sampled = subset.sample(n=min(args.max_examples, len(subset)), random_state=args.seed).reset_index(drop=True)
    return sampled


def normalize_map(array):
    array = np.asarray(array, dtype=np.float32)
    minimum, maximum = array.min(), array.max()
    if maximum - minimum < 1e-8:
        return np.zeros_like(array, dtype=np.float32)
    return (array - minimum) / (maximum - minimum)


def make_overlay(image, heatmap, alpha=0.45):
    image = np.asarray(image).astype(np.float32) / 255.0
    heatmap = normalize_map(heatmap)
    colored = cm.jet(heatmap)[..., :3]
    overlay = (1 - alpha) * image + alpha * colored
    return np.clip(overlay, 0, 1)


def resize_map(map_2d, size):
    pil = Image.fromarray((normalize_map(map_2d) * 255).astype(np.uint8))
    pil = pil.resize(size, resample=Image.BILINEAR)
    return np.asarray(pil).astype(np.float32) / 255.0


def draw_center_marker(ax, width, height, box_size=64):
    ax.plot(width / 2, height / 2, marker="+", color="yellow", markersize=12, markeredgewidth=2)
    left, top = (width - box_size) / 2, (height - box_size) / 2
    ax.add_patch(plt.Rectangle((left, top), box_size, box_size, fill=False, edgecolor="yellow", linewidth=1.5))


def get_spatial_token_info(model, hidden):
    start = 1 + model.backbone.config.num_register_tokens
    patch_tokens = hidden[:, start:]
    n_patches = patch_tokens.shape[1]
    grid_size = math.isqrt(n_patches)

    if grid_size * grid_size != n_patches:
        raise ValueError("Patch tokens do not form a square grid.")

    mid = grid_size // 2
    center_patch_indices = [
        (mid - 1) * grid_size + (mid - 1),
        (mid - 1) * grid_size + mid,
        mid * grid_size + (mid - 1),
        mid * grid_size + mid
    ]
    center_full_indices = [start + idx for idx in center_patch_indices]
    return start, grid_size, center_full_indices


def pool_features(model, hidden):
    if model.pooling == "cls":
        return hidden[:, 0]

    start, grid_size, _ = get_spatial_token_info(model, hidden)
    patches = hidden[:, start:]
    batch_size, _, channels = patches.shape
    patches = patches.reshape(batch_size, grid_size, grid_size, channels)
    mid = grid_size // 2
    return patches[:, mid - 1:mid + 1, mid - 1:mid + 1].mean(dim=(1, 2))


def forward_dinov3(model, input_tensor):
    outputs = model.backbone(
        pixel_values=input_tensor,
        output_attentions=True,
        output_hidden_states=True
    )

    hidden = outputs.last_hidden_state
    intermediate = outputs.hidden_states[-2]
    logits = model.classifier(pool_features(model, hidden))
    probabilities = torch.softmax(logits, dim=1)

    return outputs, intermediate, logits, probabilities


def token_gradcam(model, intermediate, logits, target_class_idx):
    start, grid_size, _ = get_spatial_token_info(model, intermediate)

    gradients = torch.autograd.grad(
        logits[0, target_class_idx],
        intermediate,
        retain_graph=True
    )[0]

    patches = intermediate.detach()[0, start:]
    grads = gradients.detach()[0, start:]

    weights = grads.mean(dim=0)
    cam = torch.relu((patches * weights).sum(dim=-1))
    cam = cam.cpu().numpy().reshape(grid_size, grid_size)

    return normalize_map(cam)


def attention_map(model, attentions, pooling):
    attn = attentions[-1][0]  # [heads, tokens, tokens]
    start, grid_size, center_full_indices = get_spatial_token_info(model, torch.zeros(1, 1 + model.backbone.config.num_register_tokens + 196, model.backbone.config.hidden_size, device=attn.device))

    if pooling == "cls":
        source_indices = [0]
    else:
        source_indices = center_full_indices

    weights = attn[:, source_indices, start:]  # [heads, n_sources, n_patches]
    weights = weights.mean(dim=0).mean(dim=0)  # [n_patches]
    weights = weights.detach().cpu().numpy().reshape(grid_size, grid_size)
    return normalize_map(weights)


def pca_feature_map(model, hidden):
    start, grid_size, _ = get_spatial_token_info(model, hidden)
    tokens = hidden.detach()[0, start:].cpu().numpy()

    pca = PCA(n_components=3)
    transformed = pca.fit_transform(tokens)

    rgb = np.zeros_like(transformed, dtype=np.float32)
    for channel in range(3):
        component = transformed[:, channel]
        rgb[:, channel] = normalize_map(component)

    return rgb.reshape(grid_size, grid_size, 3)



def make_figure(example, original_image, model_results, output_path):
    n_models = len(model_results)
    fig, axes = plt.subplots(n_models, 5, figsize=(20, 4 * n_models), squeeze=False)

    true_label = str(example["class"])
    predictions = " | ".join(
        f"{r['model_name'].title()}: {CLASSES[r['pred_idx']].title()} ({r['pred_conf']:.1%})"
        for r in model_results
    )

    fig.suptitle(f"Ground truth: {true_label.title()} | {predictions}", fontsize=15, fontweight="bold", y=0.995)

    for row, result in enumerate(model_results):
        model_name = result["model_name"].replace("_", " ").title()
        pooling = result["pooling"]
        pred_idx = result["pred_idx"]
        pred_name = CLASSES[pred_idx]
        pred_conf = result["pred_conf"]
        bleached_conf = result["bleached_conf"]

        grad_pred = make_overlay(original_image, result["gradcam_pred_resized"])
        grad_bleached = make_overlay(original_image, result["gradcam_bleached_resized"])
        attn_overlay = make_overlay(original_image, result["attention_resized"])
        pca_map = result["pca_resized"]

        images = [
            np.asarray(original_image).astype(np.float32) / 255.0,
            grad_pred,
            grad_bleached,
            attn_overlay,
            pca_map
        ]

        source = "CLS token" if pooling == "cls" else "center tokens"
        titles = [
            f"Original patch\nGround truth: {true_label}",
            f"Grad-CAM: predicted class\n{pred_name} ({pred_conf:.1%})",
            f"Grad-CAM: bleached class\nBleached probability: {bleached_conf:.1%}",
            f"Attention from {source}",
            "Patch-token PCA"
        ]

        for col, (ax, image, title) in enumerate(zip(axes[row], images, titles)):
            ax.imshow(image)
            ax.set_title(title, fontsize=10)
            ax.axis("off")
            h, w = image.shape[:2]
            draw_center_marker(ax, w, h)

        axes[row, 0].set_ylabel(
            f"{model_name}\n({pooling} pooling)",
            fontsize=12, fontweight="bold", rotation=90, labelpad=15
        )

    fig.tight_layout(rect=(0.02, 0, 1, 0.92))
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)



def parse_model_args(model_args):
    models = []
    for item in model_args:
        if "=" not in item:
            raise ValueError(f"Invalid --model argument: {item}. Use name=/path/to/checkpoint.pt")
        name, path = item.split("=", 1)
        models.append((name, Path(path)))
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, help="Format: name=/path/to/checkpoint.pt")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--examples-csv", type=Path, default=None, help="Optional CSV containing source_split and annotation_id.")
    parser.add_argument("--max-examples", type=int, default=6)
    parser.add_argument("--class-filter", choices=CLASSES, default=None)
    parser.add_argument("--site", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.max_examples < 1:
        parser.error("--max-examples must be positive.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"Device: {device}", flush=True)

    index = read_patch_index(args.data_root, args.split)
    examples = select_examples(index, args)
    print(f"Selected {len(examples)} examples.", flush=True)

    reader = PatchReader(args.data_root)
    transform = get_transforms("test")
    model_specs = parse_model_args(args.model)

    loaded_models = []
    for model_name, checkpoint_path in model_specs:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        model, pooling, checkpoint = load_checkpoint_model(checkpoint_path, device)
        loaded_models.append({
            "name": model_name,
            "path": checkpoint_path,
            "model": model,
            "pooling": pooling,
            "checkpoint": checkpoint
        })
        print(f"Loaded {model_name}: pooling={pooling} | checkpoint={checkpoint_path}", flush=True)

    summary_rows = []

    try:
        for i, (_, example) in enumerate(examples.iterrows(), start=1):
            original = reader.read(example["shard"], example["member"])
            input_tensor = transform(original).unsqueeze(0).to(device)

            model_results = []

            for loaded in loaded_models:
                model = loaded["model"]
                model_name = loaded["name"]
                pooling = loaded["pooling"]

                outputs, intermediate, logits, probabilities = forward_dinov3(model, input_tensor)
                pred_idx = int(probabilities.argmax(dim=1).item())
                pred_conf = float(probabilities[0, pred_idx].item())
                bleached_conf = float(probabilities[0, CLASS_TO_IDX["bleached"]].item())

                grad_pred = token_gradcam(model, intermediate, logits, pred_idx)
                grad_bleached = token_gradcam(model, intermediate, logits, CLASS_TO_IDX["bleached"])
                attn = attention_map(model, outputs.attentions, pooling)
                pca_map = pca_feature_map(model, outputs.last_hidden_state)

                width, height = original.size
                grad_pred_resized = resize_map(grad_pred, (width, height))
                grad_bleached_resized = resize_map(grad_bleached, (width, height))
                attn_resized = resize_map(attn, (width, height))
                pca_resized = np.asarray(
                    Image.fromarray((np.clip(pca_map, 0, 1) * 255).astype(np.uint8)).resize((width, height), resample=Image.BILINEAR)
                ).astype(np.float32) / 255.0

                model_results.append({
                    "model_name": model_name,
                    "pooling": pooling,
                    "pred_idx": pred_idx,
                    "pred_conf": pred_conf,
                    "bleached_conf": bleached_conf,
                    "gradcam_pred_resized": grad_pred_resized,
                    "gradcam_bleached_resized": grad_bleached_resized,
                    "attention_resized": attn_resized,
                    "pca_resized": pca_resized
                })

                summary_rows.append({
                    "source_split": example["source_split"],
                    "annotation_id": example["annotation_id"],
                    "site": example["site"],
                    "image": example["image"],
                    "true_class": example["class"],
                    "model": model_name,
                    "pooling": pooling,
                    "predicted_class": CLASSES[pred_idx],
                    "predicted_confidence": pred_conf,
                    "bleached_probability": bleached_conf
                })

            output_path = args.output_dir / f"example_{i:02d}_{example['source_split']}_{int(example['annotation_id'])}.png"
            make_figure(example, original, model_results, output_path)
            print(f"Saved {output_path}", flush=True)

    finally:
        reader.close()

    pd.DataFrame(summary_rows).to_csv(args.output_dir / "prediction_summary.csv", index=False)
    examples.to_csv(args.output_dir / "selected_examples.csv", index=False)
    print(f"\nDone. Results saved to: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()