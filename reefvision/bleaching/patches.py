
"""Extract and package point-centered coral classification patches from NOAA imagery."""

from pathlib import Path
from io import BytesIO
from PIL import Image
import argparse
import tarfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/coralnet"
PROCESSED = ROOT / "data/processed/coralnet"
OUTPUTS = ROOT / "outputs/bleaching"
PACKAGED = PROCESSED / "packaged"

LABELS = {"*CORAL": "healthy", "*CORAL_BL": "bleached", "*UNK": "other"}
PATCH_SIZE = 224
SPLITS = ("train", "val", "test")


def index_images(directory):
    """Index available original photographs by filename."""
    images = {}

    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in (".jpg", ".jpeg"):
            continue

        if path.name in images:
            raise ValueError(f"Duplicate image filename: {path.name}")

        images[path.name] = path

    return images


def extract_patch(image, row, column, size=PATCH_SIZE):
    """Extract an RGB patch centered on an annotated pixel, padding at boundaries."""
    width, height = image.size
    x, y = int(column), int(row)

    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"Annotation ({x}, {y}) outside image ({width}, {height})")

    half = size // 2
    left, top = x - half, y - half
    right, bottom = left + size, top + size

    patch = np.asarray(image.crop((max(0, left), max(0, top), min(width, right), min(height, bottom))))

    pad_left, pad_top = max(0, -left), max(0, -top)
    pad_right, pad_bottom = max(0, right - width), max(0, bottom - height)

    if any((pad_left, pad_top, pad_right, pad_bottom)):
        mode = "reflect" if min(patch.shape[:2]) > 1 else "edge"
        patch = np.pad(patch, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode=mode)

    if patch.shape != (size, size, 3):
        raise ValueError(f"Unexpected patch dimensions: {patch.shape}")

    return Image.fromarray(patch)


def load_annotations():
    """Load the original NOAA human-labeled training and test annotations."""
    frames = []

    for split, filename in (
        ("train", "NOAA_ESD_CoralBleachingClassifier_TrainingAnnotations.csv"),
        ("test", "NOAA_ESD_CoralBleachingClassifier_TestAnnotations.csv")
    ):
        frame = pd.read_csv(RAW / "annotations" / filename)
        frame = frame.reset_index().rename(columns={"index": "annotation_id"})
        frame["split"] = split
        frames.append(frame)

    annotations = pd.concat(frames, ignore_index=True)
    unknown = set(annotations["LABEL_HUMAN"]) - set(LABELS)

    if unknown:
        raise ValueError(f"Unexpected labels: {unknown}")

    return annotations


def process(max_images=None):
    """Extract labeled patches while retaining the original NOAA train/test splits."""
    images = index_images(RAW / "images")
    annotations = load_annotations()

    if max_images is not None:
        available = sorted(set(annotations["NAME"]) & set(images))
        rng = np.random.default_rng(42)
        selected = set(rng.choice(available, size=min(max_images, len(available)), replace=False))
        annotations = annotations[annotations["NAME"].isin(selected)].copy()

    records = []
    counts = {"saved": 0, "existing": 0, "missing_image": 0, "invalid_image": 0, "invalid_point": 0}

    for i, (name, group) in enumerate(annotations.groupby("NAME"), 1):
        source = images.get(name)
        image = None

        if source is not None:
            try:
                with Image.open(source) as original:
                    image = original.convert("RGB")
            except (OSError, ValueError) as exc:
                print(f"Invalid image {name}: {exc}", flush=True)

        for point in group.itertuples(index=False):
            label = LABELS[point.LABEL_HUMAN]
            destination = PROCESSED / "patches" / point.split / label / f"{point.annotation_id:07d}.png"
            status = "saved"

            if source is None:
                status = "missing_image"
            elif image is None:
                status = "invalid_image"
            elif destination.exists() and destination.stat().st_size > 0:
                status = "existing"
            else:
                try:
                    patch = extract_patch(image, point.ROW, point.COLUMN)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    temporary = destination.with_suffix(".png.part")
                    patch.save(temporary, format="PNG", compress_level=3)
                    temporary.replace(destination)
                except ValueError as exc:
                    print(f"Invalid point in {name}: {exc}", flush=True)
                    status = "invalid_point"

            counts[status] += 1

            records.append({
                "split": point.split,
                "annotation_id": point.annotation_id,
                "image": name,
                "row": point.ROW,
                "column": point.COLUMN,
                "label": point.LABEL_HUMAN,
                "class": label,
                "patch": str(destination.relative_to(ROOT)) if status in ("saved", "existing") else "",
                "status": status
            })

        if i % 100 == 0:
            print(f"Processed {i} photographs | {counts}", flush=True)

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    filename = "patch_manifest_sample.csv" if max_images is not None else "patch_manifest.csv"
    pd.DataFrame(records).to_csv(OUTPUTS / filename, index=False)

    print(f"\nPhotographs processed: {annotations['NAME'].nunique()}")
    print(f"Annotations processed: {len(annotations)}")
    print(f"Results: {counts}")
    print(f"Manifest: {OUTPUTS / filename}")


def validate_manifest(manifest):
    """Validate annotation integrity and site-separated dataset assignments."""
    required = {"source_split", "split", "annotation_id", "image", "site", "row", "column", "label", "class"}
    missing = required - set(manifest.columns)

    if missing:
        raise ValueError(f"Missing manifest columns: {sorted(missing)}")

    if len(manifest) != 58482:
        raise ValueError(f"Expected 58,482 annotations, found {len(manifest)}.")

    if manifest[list(required)].isna().any().any():
        raise ValueError("Manifest contains missing required values.")

    if set(manifest["split"]) != set(SPLITS):
        raise ValueError("Expected train, val, and test splits.")

    if (manifest["class"] != manifest["label"].map(LABELS)).any():
        raise ValueError("Class labels do not match NOAA human annotations.")

    if manifest.duplicated(["source_split", "annotation_id"]).any():
        raise ValueError("Duplicate annotation identifiers.")

    if manifest.groupby("site")["split"].nunique().max() != 1:
        raise ValueError("Site leakage detected between splits.")

    if manifest.groupby("image")["split"].nunique().max() != 1:
        raise ValueError("Photograph leakage detected between splits.")

    test = manifest[manifest["split"] == "test"]
    training = manifest[manifest["split"] != "test"]

    if len(test) != 9860 or len(training) != 48622:
        raise ValueError("Original NOAA training/test annotation counts have changed.")

    if (test["source_split"] != "test").any() or (training["source_split"] != "train").any():
        raise ValueError("Original NOAA test annotations were reassigned.")

    if "machine_label" not in manifest.columns or test["machine_label"].isna().any():
        raise ValueError("Original NOAA test machine predictions are missing.")

    print("Manifest validation passed.", flush=True)


def check_images(manifest, images):
    """Report unavailable photographs and exclude their annotations."""
    required = set(manifest["image"])
    missing = sorted(required - set(images))

    print(f"Required photographs: {len(required):,}")
    print(f"Available photographs: {len(required) - len(missing):,}")
    print(f"Missing photographs: {len(missing):,}")

    if missing:
        print(f"Missing filenames: {missing}")

    filtered = manifest[manifest["image"].isin(images)].copy()

    print(f"Excluded annotations: {len(manifest) - len(filtered):,}")
    return filtered


def prepare_package_output(overwrite=False):
    """Prepare the output directory, protecting previously generated archives."""
    existing = list(PACKAGED.rglob("*.tar")) + list(PACKAGED.rglob("*.part"))
    index = PACKAGED / "patch_index.csv"

    if (existing or index.exists()) and not overwrite:
        raise FileExistsError(f"Packaging output already exists: {PACKAGED}. Use --overwrite to replace it.")

    if overwrite:
        for path in existing:
            path.unlink()
        index.unlink(missing_ok=True)

    PACKAGED.mkdir(parents=True, exist_ok=True)


def encode_patch(image, row, column):
    """Extract a point-centered patch and encode it as a lossless PNG."""
    patch = extract_patch(image, row, column)
    buffer = BytesIO()
    patch.save(buffer, format="PNG", compress_level=3)
    return buffer.getvalue()


def package_split(split, annotations, images, shard_size=1000):
    """Package one dataset split into TAR shards without intermediate patch files."""
    records = []
    archive = None
    temporary = None
    destination = None
    shard_index = 0
    shard_count = 0
    processed_images = 0

    def close_shard():
        nonlocal archive, temporary, destination, shard_count

        if archive is not None:
            archive.close()
            archive = None
            temporary.replace(destination)
            print(f"Completed {destination.name}: {shard_count:,} patches", flush=True)

    try:
        for image_name, group in annotations.groupby("image", sort=True):
            with Image.open(images[image_name]) as original:
                image = original.convert("RGB")

            for point in group.to_dict("records"):
                if archive is None:
                    directory = PACKAGED / split
                    directory.mkdir(parents=True, exist_ok=True)

                    destination = directory / f"{split}-{shard_index:04d}.tar"
                    temporary = directory / f"{destination.name}.part"
                    archive = tarfile.open(temporary, mode="w")
                    shard_count = 0

                member = f"{point['source_split']}-{int(point['annotation_id']):07d}.png"
                data = encode_patch(image, point["row"], point["column"])

                info = tarfile.TarInfo(name=member)
                info.size = len(data)
                info.mtime = 0
                archive.addfile(info, BytesIO(data))

                records.append({
                    "split": split,
                    "shard": str(destination.relative_to(PACKAGED)),
                    "member": member,
                    "source_split": point["source_split"],
                    "annotation_id": int(point["annotation_id"]),
                    "image": image_name,
                    "site": point["site"],
                    "row": int(point["row"]),
                    "column": int(point["column"]),
                    "label": point["label"],
                    "class": point["class"],
                    "machine_label": point.get("machine_label"),
                    "date": point.get("date"),
                    "latitude": point.get("latitude"),
                    "longitude": point.get("longitude")
                })

                shard_count += 1

                if shard_count == shard_size:
                    close_shard()
                    shard_index += 1

            processed_images += 1

            if processed_images % 100 == 0:
                print(f"{split}: processed {processed_images:,} photographs", flush=True)

        close_shard()

    finally:
        if archive is not None:
            archive.close()
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    return records


def package(shard_size=1000, overwrite=False):
    """Package the complete site-separated dataset for Google Colab training."""
    if shard_size < 1:
        raise ValueError("Shard size must be positive.")

    manifest_path = PROCESSED / "annotation_splits.csv"
    manifest = pd.read_csv(manifest_path)
    validate_manifest(manifest)

    print("\nIndexing original photographs...", flush=True)
    images = index_images(RAW / "images")
    manifest = check_images(manifest, images)
    prepare_package_output(overwrite=overwrite)

    records = []

    for split in SPLITS:
        annotations = manifest[manifest["split"] == split]
        print(f"\nPackaging {split}: {len(annotations):,} annotations", flush=True)
        records.extend(package_split(split, annotations, images, shard_size=shard_size))

    index = pd.DataFrame(records)

    if len(index) != len(manifest):
        raise ValueError("Packaged annotation count does not match the split manifest.")

    if index.duplicated(["source_split", "annotation_id"]).any():
        raise ValueError("Duplicate packaged annotation identifiers.")

    expected = pd.MultiIndex.from_frame(manifest[["source_split", "annotation_id"]])
    actual = pd.MultiIndex.from_frame(index[["source_split", "annotation_id"]])

    if not expected.difference(actual).empty or not actual.difference(expected).empty:
        raise ValueError("Packaged annotation identifiers do not match the original manifest.")

    index_path = PACKAGED / "patch_index.csv"
    temporary_index = PACKAGED / "patch_index.csv.part"
    index.to_csv(temporary_index, index=False)
    temporary_index.replace(index_path)

    print("\nPACKAGING SUMMARY")
    print(pd.crosstab(index["split"], index["class"]).to_string())

    total_archives = 0
    total_bytes = 0

    for split in SPLITS:
        archives = sorted((PACKAGED / split).glob("*.tar"))
        split_bytes = sum(path.stat().st_size for path in archives)
        total_archives += len(archives)
        total_bytes += split_bytes
        print(f"{split}: {len(archives)} shards | {split_bytes / 1024**3:.2f} GiB")

    print(f"\nTotal patches: {len(index):,}")
    print(f"Total archives: {total_archives}")
    print(f"Total storage: {total_bytes / 1024**3:.2f} GiB")
    print(f"Saved index: {index_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-images", type=int, default=None, help="Extract a random subset of photographs")
    parser.add_argument("--package", action="store_true", help="Package the complete dataset into TAR shards")
    parser.add_argument("--shard-size", type=int, default=1000, help="Maximum patches per TAR shard")
    parser.add_argument("--overwrite", action="store_true", help="Replace previously packaged data")
    args = parser.parse_args()

    if args.max_images is not None and args.max_images < 1:
        parser.error("--max-images must be positive.")

    if args.package:
        if args.max_images is not None:
            parser.error("--max-images cannot be combined with --package.")
        package(shard_size=args.shard_size, overwrite=args.overwrite)
    else:
        process(max_images=args.max_images)


if __name__ == "__main__":
    main()
