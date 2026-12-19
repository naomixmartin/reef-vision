import argparse
import csv
import tempfile
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image
from tqdm.auto import tqdm
from huggingface_hub.utils import disable_progress_bars

disable_progress_bars()


REPO_ID = "TsinghuaCorals/reefnet_species_images"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "data/processed/reefnet/pretraining"
PATCH_SIZE = 224
VALIDATION_SIZE = 4000
RANDOM_SEED = 42

MANIFEST_FIELDS = ["annotation_id", "split", "patch_path", "file_name", "source", "label_taxonomy", "Broad_category", "row", "column"]
SKIP_FIELDS = ["annotation_id", "split", "file_name", "source", "reason"]
PHOTO_FIELDS = ["split", "file_name", "saved", "skipped"]
FAILURE_FIELDS = ["split", "file_name", "error"]


def append_rows(path, rows, fields):
    """Append records to a CSV file, creating its header if necessary."""
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)

        if file.tell() == 0:
            writer.writeheader()

        writer.writerows(rows)


def load_completed(path):
    """Load the photographs successfully processed in previous runs."""
    if not path.exists():
        return set()

    df = pd.read_csv(path)
    return set(zip(df["split"].astype(str), df["file_name"].astype(str)))


def normalize_image_name(value):
    """Normalize photograph names for preliminary overlap detection."""
    return Path(str(value)).name.casefold().strip()


def load_annotations():
    """Load ReefNet training and sampled validation annotations."""
    metadata_path = hf_hub_download(repo_id=REPO_ID, filename="metadata.parquet", repo_type="dataset")
    df = pd.read_parquet(metadata_path)

    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "image_val"].copy()
    # exclude sources whose image files are unavailable
    excluded_sources = {"Kahekili"}
    train = train[~train["source"].isin(excluded_sources)].copy()
    val = val[~val["source"].isin(excluded_sources)].copy()

    # exclude exact filename matches with the NOAA bleaching dataset
    noaa_path = PROJECT_ROOT / "data/processed/coralnet/packaged/patch_index.csv"

    if not noaa_path.exists():
        raise FileNotFoundError(f"NOAA patch index not found: {noaa_path}")

    noaa = pd.read_csv(noaa_path)
    noaa_names = set(noaa["image"].dropna().map(normalize_image_name))

    train = train[~train["Image_name"].map(normalize_image_name).isin(noaa_names)].copy()
    val = val[~val["Image_name"].map(normalize_image_name).isin(noaa_names)].copy()

    # pretraining validation should contain species represented in training
    train_labels = set(train["label_taxonomy"].dropna().astype(str))
    train = train[train["label_taxonomy"].notna()].copy()
    val = val[val["label_taxonomy"].astype(str).isin(train_labels)].copy()

    # select a reproducible validation subset
    val = val.sample(n=min(VALIDATION_SIZE, len(val)), random_state=RANDOM_SEED).copy()

    # ensure training and validation do not share photographs
    train_photos = set(train["file_name"])
    val_photos = set(val["file_name"])
    overlap = train_photos & val_photos

    if overlap:
        raise ValueError(f"Train/validation photograph overlap: {len(overlap)} images")

    train["pretrain_split"] = "train"
    val["pretrain_split"] = "val"

    return pd.concat([train, val], axis=0)


def process_photo(file_name, annotations, split, patches_root, temp_root):
    """Download one photograph and extract valid point-centered patches."""
    image_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=f"data/{file_name}",
        repo_type="dataset",
        local_dir=temp_root
    )

    records = []
    skipped = []

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        width, height = image.size

        for annotation_id, item in annotations.iterrows():
            x, y = int(item["Column"]), int(item["Row"])

            left = x - PATCH_SIZE // 2
            top = y - PATCH_SIZE // 2
            right = left + PATCH_SIZE
            bottom = top + PATCH_SIZE

            if left < 0 or top < 0 or right > width or bottom > height:
                skipped.append({
                    "annotation_id": annotation_id,
                    "split": split,
                    "file_name": file_name,
                    "source": item["source"],
                    "reason": "out_of_bounds"
                })
                continue

            patch = image.crop((left, top, right, bottom))
            patch_path = patches_root / f"{annotation_id:07d}.jpg"
            patch.save(patch_path, format="JPEG", quality=95)

            records.append({
                "annotation_id": annotation_id,
                "split": split,
                "patch_path": str(patch_path.relative_to(OUTPUT_ROOT)),
                "file_name": file_name,
                "source": item["source"],
                "label_taxonomy": item["label_taxonomy"],
                "Broad_category": item["Broad_category"],
                "row": y,
                "column": x
            })

    return records, skipped


def prepare_split(split, annotations, args):
    """Process one ReefNet split, skipping previously completed photographs."""
    split_root = OUTPUT_ROOT / split
    patches_root = split_root / "patches"
    patches_root.mkdir(parents=True, exist_ok=True)

    manifest_path = split_root / "patch_index.csv"
    skipped_path = split_root / "skipped_annotations.csv"
    completed_path = split_root / "completed_photos.csv"
    failed_path = split_root / "failed_photos.csv"

    completed = load_completed(completed_path)

    # deterministic random photograph order
    photo_names = annotations["file_name"].drop_duplicates().sample(frac=1, random_state=RANDOM_SEED)
    remaining = [name for name in photo_names if (split, name) not in completed]

    if args.max_images is not None:
        remaining = remaining[:args.max_images]

    groups = annotations.groupby("file_name")

    print(f"\n--- {split.upper()} ---")
    print(f"Annotations selected: {len(annotations):,}")
    print(f"Unique photographs: {annotations['file_name'].nunique():,}")
    print(f"Previously completed: {sum(key[0] == split for key in completed):,}")
    print(f"Photographs remaining this run: {len(remaining):,}")

    saved_count = 0
    skipped_count = 0
    failed_count = 0

    for file_name in tqdm(remaining, desc=f"Processing {split}"):
        try:
            with tempfile.TemporaryDirectory() as temp_root:
                records, skipped = process_photo(file_name, groups.get_group(file_name), split, patches_root, temp_root)

            append_rows(manifest_path, records, MANIFEST_FIELDS)
            append_rows(skipped_path, skipped, SKIP_FIELDS)
            append_rows(completed_path, [{
                "split": split,
                "file_name": file_name,
                "saved": len(records),
                "skipped": len(skipped)
            }], PHOTO_FIELDS)

            saved_count += len(records)
            skipped_count += len(skipped)

        except Exception as exc:
            failed_count += 1
            append_rows(failed_path, [{
                "split": split,
                "file_name": file_name,
                "error": str(exc)
            }], FAILURE_FIELDS)

    print(f"New patches saved: {saved_count:,}")
    print(f"New boundary exclusions: {skipped_count:,}")
    print(f"Download/processing failures: {failed_count:,}")

    if manifest_path.exists():
        manifest = pd.read_csv(manifest_path)
        manifest = manifest.drop_duplicates(subset="annotation_id", keep="last")
        manifest.to_csv(manifest_path, index=False)

        print(f"Total {split} patches saved: {len(manifest):,}")
        print(f"Species represented: {manifest['label_taxonomy'].nunique():,}")
        print(f"Sources represented: {manifest['source'].nunique():,}")


def main():
    parser = argparse.ArgumentParser(description="Prepare ReefNet patches for supervised coral-domain pretraining.")
    parser.add_argument("--max-images", type=int, default=None, help="Maximum new photographs per split; default processes all.")
    parser.add_argument("--split", choices=["train", "val", "both"], default="both")
    args = parser.parse_args()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    annotations = load_annotations()

    train = annotations[annotations["pretrain_split"] == "train"]
    val = annotations[annotations["pretrain_split"] == "val"]

    print("ReefNet pretraining preparation")
    print(f"Training annotations: {len(train):,}")
    print(f"Validation annotations: {len(val):,}")
    print(f"Total selected annotations: {len(annotations):,}")
    print(f"Output directory: {OUTPUT_ROOT}")

    if args.split in ("train", "both"):
        prepare_split("train", train, args)

    if args.split in ("val", "both"):
        prepare_split("val", val, args)


if __name__ == "__main__":
    main()
