
import argparse
import tarfile
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data/processed/reefnet/pretraining"
SHARD_SIZE = 1000


def package_split(split, output_root):
    """Package ReefNet patches into TAR shards and return their manifest."""
    index = pd.read_csv(DATA_ROOT / split / "patch_index.csv")
    split_root = output_root / split
    split_root.mkdir(parents=True, exist_ok=True)

    records = []

    for start in tqdm(range(0, len(index), SHARD_SIZE), desc=f"Packaging {split}"):
        shard_id = start // SHARD_SIZE
        shard_name = f"{split}-{shard_id:04d}.tar"
        shard_path = split_root / shard_name
        batch = index.iloc[start:start + SHARD_SIZE]

        with tarfile.open(shard_path, "w") as archive:
            for row in batch.itertuples(index=False):
                source_path = DATA_ROOT / row.patch_path
                member = f"{row.annotation_id:07d}.jpg"

                if not source_path.is_file():
                    raise FileNotFoundError(source_path)

                archive.add(source_path, arcname=member)

                records.append({
                    **row._asdict(),
                    "shard": f"{split}/{shard_name}",
                    "member": member
                })

    print(f"{split}: {len(records):,} patches in {(len(index) + SHARD_SIZE - 1) // SHARD_SIZE} shards")
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description="Package ReefNet patches into TAR shards.")
    parser.add_argument("--output-dir", type=Path, default=DATA_ROOT / "packaged")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifests = [package_split(split, args.output_dir) for split in ("train", "val")]
    combined = pd.concat(manifests, ignore_index=True)
    combined.to_csv(args.output_dir / "patch_index.csv", index=False)

    print(f"\nTotal packaged patches: {len(combined):,}")
    print(f"Manifest: {args.output_dir / 'patch_index.csv'}")


if __name__ == "__main__":
    main()
