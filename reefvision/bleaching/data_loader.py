
"""Load packaged NOAA coral classification patches for PyTorch training."""

from collections import OrderedDict
from io import BytesIO
from pathlib import Path
import tarfile

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
PACKAGED = ROOT / "data/processed/coralnet/packaged"

CLASSES = ("healthy", "bleached", "other")
CLASS_TO_IDX = {name: index for index, name in enumerate(CLASSES)}
IDX_TO_CLASS = {index: name for name, index in CLASS_TO_IDX.items()}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(split):
    """Build geometric training augmentations or deterministic evaluation transforms."""
    if split == "train":
        return transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        ])

    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])


class CoralPatchDataset(Dataset):
    """Read point-centered classification patches directly from TAR shards."""

    def __init__(self, split, root=PACKAGED, transform=None, return_index=False, max_open_shards=4):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid dataset split: {split}")

        if max_open_shards < 1:
            raise ValueError("max_open_shards must be positive.")

        self.root = Path(root)
        self.split = split
        self.return_index = return_index
        self.max_open_shards = max_open_shards

        index_path = self.root / "patch_index.csv"

        if not index_path.is_file():
            raise FileNotFoundError(f"Missing patch index: {index_path}")

        index = pd.read_csv(index_path)
        required = {"split", "shard", "member", "class", "source_split", "annotation_id", "image", "site"}
        missing = required - set(index.columns)

        if missing:
            raise ValueError(f"Missing patch index columns: {sorted(missing)}")

        self.index = index[index["split"] == split].reset_index(drop=True).copy()

        if self.index.empty:
            raise ValueError(f"No patches found for split: {split}")

        if not self.index["class"].isin(CLASSES).all():
            raise ValueError("Dataset contains unknown class labels.")

        if self.index.duplicated(["source_split", "annotation_id"]).any():
            raise ValueError("Duplicate annotation identifiers in dataset split.")

        self.labels = torch.tensor(self.index["class"].map(CLASS_TO_IDX).to_numpy(), dtype=torch.long)
        self.transform = transform if transform is not None else get_transforms(split)

        self.shards = self.index["shard"].tolist()
        self.members = self.index["member"].tolist()
        self._archives = OrderedDict()

        missing_shards = sorted({
            shard for shard in self.shards if not (self.root / shard).is_file()
        })

        if missing_shards:
            raise FileNotFoundError(f"Missing TAR shards: {missing_shards[:10]}")

    def __len__(self):
        return len(self.index)

    def _get_archive(self, shard):
        """Open TAR files lazily and reuse a bounded number of handles."""
        if shard in self._archives:
            self._archives.move_to_end(shard)
            return self._archives[shard]

        archive = tarfile.open(self.root / shard, mode="r:")
        self._archives[shard] = archive

        if len(self._archives) > self.max_open_shards:
            _, oldest = self._archives.popitem(last=False)
            oldest.close()

        return archive

    def __getitem__(self, index):
        shard = self.shards[index]
        member = self.members[index]

        archive = self._get_archive(shard)
        file = archive.extractfile(member)

        if file is None:
            raise FileNotFoundError(f"Missing patch {member} in {shard}")

        with file:
            data = file.read()

        with Image.open(BytesIO(data)) as original:
            image = original.convert("RGB")

        image = self.transform(image)

        # coral orientation is not biologically meaningful for classification
        if self.split == "train":
            image = torch.rot90(image, k=int(torch.randint(0, 4, (1,)).item()), dims=(1, 2))

        label = self.labels[index]

        if self.return_index:
            return image, label, index

        return image, label

    def close(self):
        """Close all open TAR archives."""
        for archive in self._archives.values():
            archive.close()

        self._archives.clear()

    def __getstate__(self):
        """Avoid sharing open archive handles between worker processes."""
        state = self.__dict__.copy()
        state["_archives"] = OrderedDict()
        return state

    def __del__(self):
        if hasattr(self, "_archives"):
            self.close()

    def class_counts(self):
        """Return annotation counts for each class in this split."""
        counts = torch.bincount(self.labels, minlength=len(CLASSES))
        return {name: int(counts[i]) for i, name in enumerate(CLASSES)}


def make_balanced_sampler(dataset):
    """Sample classes approximately equally without modifying dataset splits."""
    counts = torch.bincount(dataset.labels, minlength=len(CLASSES)).float()

    if (counts == 0).any():
        raise ValueError("Balanced sampling requires all three classes.")

    class_weights = 1.0 / counts
    sample_weights = class_weights[dataset.labels]

    return WeightedRandomSampler(
        weights=sample_weights.double(),
        num_samples=len(dataset),
        replacement=True
    )


def make_dataloader(dataset, batch_size=32, num_workers=2, balanced=False, shuffle=None):
    """Construct a DataLoader with optional class-balanced training sampling."""
    if balanced and dataset.split != "train":
        raise ValueError("Balanced sampling is only supported for training.")

    sampler = make_balanced_sampler(dataset) if balanced else None

    if shuffle is None:
        shuffle = dataset.split == "train" and sampler is None

    if sampler is not None and shuffle:
        raise ValueError("Shuffle and balanced sampling cannot be enabled together.")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0
    )
