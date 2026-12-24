
"""Review bleached patches misclassified by all three ReefVision models."""

from pathlib import Path
from collections import OrderedDict
from io import BytesIO
import argparse
import tarfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
KEYS = ["source_split", "annotation_id"]
MODELS = ("baseline", "reefnet", "dinov3")


class PatchReader:
    """Read original RGB patches from TAR shards with a bounded archive cache."""

    def __init__(self, root, max_open=4):
        self.root = Path(root)
        self.archives = OrderedDict()
        self.max_open = max_open

    def read(self, row):
        shard, member = str(row["shard"]), str(row["member"])

        if shard in self.archives:
            self.archives.move_to_end(shard)
        else:
            self.archives[shard] = tarfile.open(self.root / shard, "r:")
            if len(self.archives) > self.max_open:
                _, archive = self.archives.popitem(last=False)
                archive.close()

        file = self.archives[shard].extractfile(member)
        if file is None:
            raise FileNotFoundError(f"Missing member: {shard}/{member}")

        with file:
            data = file.read()

        with Image.open(BytesIO(data)) as image:
            return np.asarray(image.convert("RGB")).copy()

    def close(self):
        for archive in self.archives.values():
            archive.close()
        self.archives.clear()


def load_predictions(path, name):
    """Read predictions and rename model-specific columns."""
    df = pd.read_csv(path)

    required = set(KEYS + ["class", "site", "shard", "member", "reefvision_class", "reefvision_confidence"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name}: missing columns {sorted(missing)}")

    if df.duplicated(KEYS).any():
        raise ValueError(f"{name}: duplicate annotation identifiers")

    if df[KEYS + ["class", "reefvision_class"]].isna().any().any():
        raise ValueError(f"{name}: missing identifiers or labels")

    return df.rename(columns={
        "reefvision_class": f"pred_{name}",
        "reefvision_confidence": f"confidence_{name}"
    })


def combine_predictions(paths):
    """Join all models on the exact same held-out annotations."""
    combined = load_predictions(paths["dinov3"], "dinov3")

    for name in ("baseline", "reefnet"):
        other = load_predictions(paths[name], name)

        columns = KEYS + ["class", "site", "shard", "member", f"pred_{name}", f"confidence_{name}"]
        other = other[columns].rename(columns={
            column: f"{column}_{name}" for column in ("class", "site", "shard", "member")
        })

        combined = combined.merge(other, on=KEYS, how="inner", validate="one_to_one")

        if len(combined) != 9860:
            raise ValueError(f"Matched {len(combined)} annotations instead of 9,860.")

        for column in ("class", "site", "shard", "member"):
            if not combined[column].equals(combined[f"{column}_{name}"]):
                raise ValueError(f"{name}: mismatched {column} values")

        combined = combined.drop(columns=[f"{column}_{name}" for column in ("class", "site", "shard", "member")])

    return combined


def crop_center(image, size=64):
    """Extract a square region around the annotated center."""
    h, w = image.shape[:2]
    size = min(size, h, w)
    top, left = (h - size) // 2, (w - size) // 2
    return image[top:top + size, left:left + size]


def image_stats(image):
    """Measure central-patch brightness, contrast and color."""
    rgb = image.astype(np.float32) / 255.0
    maximum, minimum = rgb.max(axis=2), rgb.min(axis=2)
    luminance = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    saturation = (maximum - minimum) / np.maximum(maximum, 1e-8)

    return {
        "brightness": float(luminance.mean()),
        "contrast": float(luminance.std()),
        "saturation": float(saturation.mean()),
        "red": float(rgb[..., 0].mean()),
        "green": float(rgb[..., 1].mean()),
        "blue": float(rgb[..., 2].mean())
    }


def draw_image(ax, image, title, mark_center=False):
    ax.imshow(image)
    ax.set_title(title, fontsize=9)
    ax.axis("off")

    if mark_center:
        h, w = image.shape[:2]
        ax.plot(w / 2, h / 2, "+", color="yellow", markersize=11, markeredgewidth=2)
        ax.add_patch(plt.Rectangle(
            ((w - 64) / 2, (h - 64) / 2), 64, 64,
            fill=False, edgecolor="yellow", linewidth=1.5
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--reefnet", type=Path, required=True)
    parser.add_argument("--dinov3", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/processed/coralnet/packaged")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/bleaching/shared_errors")
    parser.add_argument("--rows-per-page", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.rows_per_page < 1:
        parser.error("--rows-per-page must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: getattr(args, name) for name in MODELS}
    df = combine_predictions(paths)

    # True bleached patches missed by every ReefVision model.
    bleached = df[df["class"] == "bleached"].copy()
    errors = bleached[
        (bleached["pred_baseline"] != "bleached") &
        (bleached["pred_reefnet"] != "bleached") &
        (bleached["pred_dinov3"] != "bleached")
    ].copy()

    # Correctly detected bleached patches from the same test set.
    controls = bleached[bleached["pred_dinov3"] == "bleached"].copy()

    print(f"Test annotations matched: {len(df):,}")
    print(f"Bleached annotations: {len(bleached):,}")
    print(f"Shared bleaching errors: {len(errors):,}")

    if len(errors) != 66:
        print("Warning: expected 66 shared errors from the earlier analysis.")

    errors.to_csv(args.output_dir / "shared_66_errors.csv", index=False)

    rng = np.random.default_rng(args.seed)
    controls_by_site = {
        site: group.iloc[rng.permutation(len(group))].reset_index(drop=True)
        for site, group in controls.groupby("site")
    }
    positions = {site: 0 for site in controls_by_site}

    records = []
    reader = PatchReader(args.data_root)
    pages = (len(errors) + args.rows_per_page - 1) // args.rows_per_page

    try:
        for start in range(0, len(errors), args.rows_per_page):
            subset = errors.iloc[start:start + args.rows_per_page]
            page = start // args.rows_per_page + 1
            fig, axes = plt.subplots(len(subset), 3, figsize=(12, 3.5 * len(subset)), squeeze=False)

            for i, (_, row) in enumerate(subset.iterrows()):
                image = reader.read(row)
                center = crop_center(image)
                site = row["site"]
                annotation_id = row["annotation_id"]

                draw_image(
                    axes[i, 0], image,
                    f"{site} | ID {annotation_id}\n"
                    f"Baseline: {row['pred_baseline']} | ReefNet: {row['pred_reefnet']}\n"
                    f"DINOv3: {row['pred_dinov3']} ({row['confidence_dinov3']:.1%})",
                    mark_center=True
                )
                draw_image(axes[i, 1], center, "Annotated center — enlarged")

                records.append({
                    "group": "shared_error", "site": site,
                    "annotation_id": annotation_id, **image_stats(center)
                })

                if site in controls_by_site:
                    group = controls_by_site[site]
                    control = group.iloc[positions[site] % len(group)]
                    positions[site] += 1

                    control_image = reader.read(control)
                    control_center = crop_center(control_image)

                    draw_image(
                        axes[i, 2], control_image,
                        f"Same-site correctly detected bleached\nID {control['annotation_id']}",
                        mark_center=True
                    )
                    records.append({
                        "group": "correct_control", "site": site,
                        "annotation_id": control["annotation_id"],
                        **image_stats(control_center)
                    })
                else:
                    axes[i, 2].axis("off")
                    axes[i, 2].text(
                        0.5, 0.5, "No correctly detected\nbleached control at this site",
                        ha="center", va="center", transform=axes[i, 2].transAxes
                    )

            fig.suptitle(f"Shared bleaching errors — page {page}/{pages}", fontsize=14)
            fig.tight_layout(rect=(0, 0, 1, 0.98))
            destination = args.output_dir / f"shared_errors_page_{page:02d}.png"
            fig.savefig(destination, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved {destination}", flush=True)

    finally:
        reader.close()

    stats = pd.DataFrame(records)
    stats.to_csv(args.output_dir / "image_statistics.csv", index=False)

    summary = stats.groupby("group")[["brightness", "contrast", "saturation", "red", "green", "blue"]].agg(["mean", "median", "std"])
    summary.to_csv(args.output_dir / "statistics_summary.csv")

    site_summary = errors.groupby("site").size().rename("shared_errors").to_frame()
    site_summary["total_bleached"] = bleached.groupby("site").size()
    site_summary["shared_error_rate"] = site_summary["shared_errors"] / site_summary["total_bleached"]
    site_summary.sort_values("shared_errors", ascending=False).to_csv(args.output_dir / "site_summary.csv")

    print("\nCentral-region color statistics:")
    print(stats.groupby("group")[["brightness", "contrast", "saturation"]].mean().round(3))
    print(f"\nSaved {pages} contact sheets and analysis CSVs to {args.output_dir}")


if __name__ == "__main__":
    main()
