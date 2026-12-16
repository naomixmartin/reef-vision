
"""Create site-separated train, validation, and test annotation splits."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/coralnet/annotations"
OUTPUT = ROOT / "data/processed/coralnet/annotation_splits.csv"

LABELS = {"*CORAL": "healthy", "*CORAL_BL": "bleached", "*UNK": "other"}
CLASSES = list(LABELS)
SEED = 42


def load_annotations():
    """Load NOAA annotations and associate them with survey sites."""
    train = pd.read_csv(RAW / "NOAA_ESD_CoralBleachingClassifier_TrainingAnnotations.csv")
    test = pd.read_csv(RAW / "NOAA_ESD_CoralBleachingClassifier_TestAnnotations.csv")
    metadata = pd.read_csv(RAW / "NOAA_ESD_CoralBleachingClassifier_ImageMetadata.csv")

    if metadata["Name"].duplicated().any():
        raise ValueError("Duplicate image names in NOAA metadata.")

    metadata = metadata.set_index("Name")
    train = train.rename(columns={"NAME": "image", "ROW": "row", "COLUMN": "column", "LABEL_HUMAN": "label"})
    test = test.rename(columns={"NAME": "image", "ROW": "row", "COLUMN": "column", "LABEL_HUMAN": "label", "LABEL_MACHINE": "machine_label", "SITE": "site"})

    train["annotation_id"] = np.arange(len(train))
    test["annotation_id"] = np.arange(len(test))

    train["site"] = train["image"].map(metadata["Site"])

    # recover the site identifier from the three training filenames missing metadata
    missing = train["site"].isna()
    train.loc[missing, "site"] = train.loc[missing, "image"].str.extract(r"^(.+?)_\d{4}_", expand=False)

    if train["site"].isna().any() or test["site"].isna().any():
        raise ValueError("Some annotations have unresolved site identifiers.")

    train_sites = set(train["site"])
    test_sites = set(test["site"])

    if train_sites & test_sites:
        raise ValueError(f"Original NOAA train/test site overlap: {train_sites & test_sites}")

    if set(train["label"]) - set(LABELS) or set(test["label"]) - set(LABELS):
        raise ValueError("Unexpected annotation labels.")

    train["source_split"] = "train"
    test["source_split"] = "test"
    train["split"] = "train"
    test["split"] = "test"

    return train, test, metadata


def select_validation_sites(train, fraction=0.2, trials=5000, seed=SEED):
    """Find a reproducible site split with balanced annotation and class coverage."""
    if not 0 < fraction < 1:
        raise ValueError("Validation fraction must be between zero and one.")

    counts = train.groupby(["site", "label"]).size().unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0)
    image_counts = train.groupby("site")["image"].nunique().reindex(counts.index)

    sites = counts.index.to_numpy()
    n_validation_sites = max(1, min(len(sites) - 1, round(len(sites) * fraction)))

    class_counts = counts.to_numpy()
    site_images = image_counts.to_numpy()
    total_classes = class_counts.sum(axis=0)
    total_points = total_classes.sum()
    total_images = site_images.sum()
    target_distribution = total_classes / total_points

    rng = np.random.default_rng(seed)
    best_sites = None
    best_score = float("inf")

    for _ in range(trials):
        indices = rng.choice(len(sites), size=n_validation_sites, replace=False)
        validation_classes = class_counts[indices].sum(axis=0)
        training_classes = total_classes - validation_classes

        if np.any(validation_classes == 0) or np.any(training_classes == 0):
            continue

        point_fraction = validation_classes.sum() / total_points
        image_fraction = site_images[indices].sum() / total_images
        distribution = validation_classes / validation_classes.sum()

        score = 4 * (point_fraction - fraction) ** 2
        score += 2 * (image_fraction - fraction) ** 2
        score += np.sum((distribution - target_distribution) ** 2)

        if score < best_score:
            best_score = score
            best_sites = set(sites[indices])

    if best_sites is None:
        raise RuntimeError("Could not find a validation split containing all three classes.")

    return best_sites


def create_splits(validation_fraction=0.2, seed=SEED):
    """Create the split manifest without altering NOAA's original test set."""
    train, test, metadata = load_annotations()
    validation_sites = select_validation_sites(train, fraction=validation_fraction, seed=seed)

    train.loc[train["site"].isin(validation_sites), "split"] = "val"

    for frame in (train, test):
        frame["class"] = frame["label"].map(LABELS)
        frame["date"] = frame["image"].map(metadata["Date"])
        frame["latitude"] = frame["image"].map(metadata["Latitude"])
        frame["longitude"] = frame["image"].map(metadata["Longitude"])

    manifest = pd.concat([train, test], ignore_index=True)

    columns = [
        "source_split", "split", "annotation_id", "image", "site",
        "row", "column", "label", "class", "machine_label",
        "date", "latitude", "longitude"
    ]
    manifest = manifest.reindex(columns=columns)

    # confirm that no site or photograph appears in more than one split
    assert manifest.groupby("site")["split"].nunique().max() == 1
    assert manifest.groupby("image")["split"].nunique().max() == 1
    assert len(manifest) == 58482
    assert (manifest["split"] == "test").sum() == 9860

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(OUTPUT, index=False)

    print("\nANNOTATION DISTRIBUTION")
    print(pd.crosstab(manifest["split"], manifest["class"]).to_string())

    print("\nSPLIT SUMMARY")
    for split in ("train", "val", "test"):
        subset = manifest[manifest["split"] == split]
        print(f"{split}: {len(subset):,} points | {subset['image'].nunique():,} images | {subset['site'].nunique()} sites")

    print(f"\nValidation sites: {sorted(validation_sites)}")
    print("Site overlap: 0")
    print(f"Saved: {OUTPUT}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    create_splits(validation_fraction=args.validation_fraction, seed=args.seed)


if __name__ == "__main__":
    main()
