"""Visualize candidate color augmentations for coral bleaching patches."""

from collections import OrderedDict
from io import BytesIO
from pathlib import Path
import argparse
import math
import random
import tarfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = ROOT / "data/processed/coralnet/packaged"
CLASSES = ("healthy", "bleached", "other")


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


def apply_rgb_channel_jitter(image, low=0.85, high=1.15, rng=None):
    """Independently scale R, G, B channels."""
    rng = rng or random
    factors = [rng.uniform(low, high) for _ in range(3)]
    array = np.asarray(image).astype(np.float32)
    array[..., 0] *= factors[0]
    array[..., 1] *= factors[1]
    array[..., 2] *= factors[2]
    array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(array), tuple(factors)


def apply_saturation_jitter(image, low=0.7, high=1.3, rng=None):
    """Adjust saturation multiplicatively."""
    rng = rng or random
    factor = rng.uniform(low, high)
    return TF.adjust_saturation(image, factor), factor


def sample_examples(index, n_per_class=6, seed=42):
    rng = np.random.default_rng(seed)
    sampled = []

    for class_name in CLASSES:
        subset = index[index["class"] == class_name].copy()
        if subset.empty:
            continue

        count = min(n_per_class, len(subset))
        chosen = subset.iloc[rng.choice(len(subset), size=count, replace=False)].copy()
        sampled.append(chosen)

    if not sampled:
        raise ValueError("No examples sampled from patch index.")

    return pd.concat(sampled, ignore_index=True)


def make_page(rows, reader, output_path, rgb_low, rgb_high, sat_low, sat_high, seed):
    rng = random.Random(seed)
    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, 4, figsize=(14, 3.6 * n_rows), squeeze=False)

    for i, (_, row) in enumerate(rows.iterrows()):
        original = reader.read(row["shard"], row["member"])

        rgb_only, rgb_factors = apply_rgb_channel_jitter(original, low=rgb_low, high=rgb_high, rng=rng)
        sat_only, sat_factor = apply_saturation_jitter(original, low=sat_low, high=sat_high, rng=rng)

        combined_rgb, combined_rgb_factors = apply_rgb_channel_jitter(original, low=rgb_low, high=rgb_high, rng=rng)
        combined, combined_sat_factor = apply_saturation_jitter(combined_rgb, low=sat_low, high=sat_high, rng=rng)

        images = [original, rgb_only, sat_only, combined]
        titles = [
            f"Original\n{row['class']} | {row['site']}",
            f"RGB jitter\nR={rgb_factors[0]:.2f} G={rgb_factors[1]:.2f} B={rgb_factors[2]:.2f}",
            f"Saturation\nfactor={sat_factor:.2f}",
            f"Combined\nR={combined_rgb_factors[0]:.2f} G={combined_rgb_factors[1]:.2f} B={combined_rgb_factors[2]:.2f}\nSat={combined_sat_factor:.2f}"
        ]

        for j in range(4):
            axes[i, j].imshow(images[j])
            axes[i, j].set_title(titles[j], fontsize=9)
            axes[i, j].axis("off")

    fig.suptitle("ReefVision augmentation preview", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/bleaching/augmentation_preview")
    parser.add_argument("--n-per-class", type=int, default=6)
    parser.add_argument("--rows-per-page", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rgb-low", type=float, default=0.85)
    parser.add_argument("--rgb-high", type=float, default=1.15)
    parser.add_argument("--sat-low", type=float, default=0.70)
    parser.add_argument("--sat-high", type=float, default=1.30)
    args = parser.parse_args()

    if args.n_per_class < 1 or args.rows_per_page < 1:
        parser.error("--n-per-class and --rows-per-page must be positive.")

    index_path = args.data_root / "patch_index.csv"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing patch index: {index_path}")

    index = pd.read_csv(index_path)
    required = {"split", "shard", "member", "class", "site", "image", "annotation_id"}
    missing = required - set(index.columns)
    if missing:
        raise ValueError(f"Missing patch index columns: {sorted(missing)}")

    train_index = index[index["split"] == "train"].reset_index(drop=True).copy()
    if train_index.empty:
        raise ValueError("No training patches found.")

    sampled = sample_examples(train_index, n_per_class=args.n_per_class, seed=args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sampled.to_csv(args.output_dir / "sampled_examples.csv", index=False)

    reader = PatchReader(args.data_root)
    try:
        total = len(sampled)
        pages = math.ceil(total / args.rows_per_page)

        for page_idx in range(pages):
            start = page_idx * args.rows_per_page
            end = min((page_idx + 1) * args.rows_per_page, total)
            page_rows = sampled.iloc[start:end].reset_index(drop=True)

            output_path = args.output_dir / f"augmentation_preview_page_{page_idx + 1:02d}.png"
            make_page(
                page_rows,
                reader,
                output_path,
                rgb_low=args.rgb_low,
                rgb_high=args.rgb_high,
                sat_low=args.sat_low,
                sat_high=args.sat_high,
                seed=args.seed + page_idx
            )
            print(f"Saved {output_path}")

    finally:
        reader.close()

    print(f"\nSaved sampled metadata to {args.output_dir / 'sampled_examples.csv'}")
    print(f"Done. Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()