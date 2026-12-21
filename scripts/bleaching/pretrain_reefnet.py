import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm.auto import tqdm


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ReefNetDataset(Dataset):
    """Load point-centered ReefNet patches for taxonomy classification."""

    def __init__(self, df, root, label_to_idx, train=False):
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        self.label_to_idx = label_to_idx

        augmentations = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
        ] if train else []

        self.transform = transforms.Compose(augmentations + [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        image_path = self.root / row["split"] / row["member"]

        with Image.open(image_path) as image:
            image = self.transform(image.convert("RGB"))

        label = self.label_to_idx[row["label_taxonomy"]]
        return image, label


def evaluate(model, loader, criterion, device):
    """Evaluate taxonomy accuracy, macro F1, and cross-entropy loss."""
    model.eval()
    total_loss = 0.0
    predictions, targets = [], []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item() * len(labels)
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.cpu().tolist())

    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(targets, predictions),
        "macro_f1": f1_score(targets, predictions, average="macro", zero_division=0),
    }


def main():
    parser = argparse.ArgumentParser(description="Pretrain EfficientNet-B0 on ReefNet taxonomy.")
    parser.add_argument("--data-root", type=Path, default=Path("/content/reefnet/packaged"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data_root / "patch_index.csv")
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()

    labels = sorted(train_df["label_taxonomy"].dropna().unique().tolist())
    label_to_idx = {label: i for i, label in enumerate(labels)}

    # evaluation cannot use classes absent from the extracted training set
    unknown = ~val_df["label_taxonomy"].isin(label_to_idx)
    if unknown.any():
        print(f"Excluding {unknown.sum()} validation patches with unseen species.")
        val_df = val_df[~unknown].copy()

    if val_df.empty:
        raise ValueError("No validation patches have taxonomy labels found in training.")

    with (args.output_dir / "label_mapping.json").open("w") as file:
        json.dump(label_to_idx, file, indent=2)

    train_loader = DataLoader(
        ReefNetDataset(train_df, args.data_root, label_to_idx, train=True),
        batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=device.type == "cuda"
    )
    val_loader = DataLoader(
        ReefNetDataset(val_df, args.data_root, label_to_idx),
        batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda"
    )

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(labels))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    best_loss = float("inf")
    start_epoch = 0
    history = []

    checkpoint_path = args.output_dir / "last_model.pt"

    if args.resume and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if checkpoint["label_to_idx"] != label_to_idx:
            raise ValueError("Checkpoint label mapping differs from the current dataset.")

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"]
        best_loss = checkpoint["best_val_loss"]

        history_path = args.output_dir / "training_history.csv"
        if history_path.exists():
            history = pd.read_csv(history_path).to_dict("records")

        print(f"Resuming from epoch {start_epoch + 1}")

    print(f"Device: {device}")
    print(f"Training patches: {len(train_df):,}")
    print(f"Validation patches: {len(val_df):,}")
    print(f"Taxonomy classes: {len(labels)}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_loss = 0.0
        predictions, targets = [], []

        for images, labels_batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}"):
            images, labels_batch = images.to(device), labels_batch.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels_batch)
            predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
            targets.extend(labels_batch.cpu().tolist())

        train_loss = total_loss / len(train_loader.dataset)
        train_f1 = f1_score(targets, predictions, average="macro", zero_division=0)
        val_metrics = evaluate(model, val_loader, criterion, device)

        scheduler.step(val_metrics["loss"])

        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_macro_f1": train_f1,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "lr": optimizer.param_groups[0]["lr"]
        }
        history.append(row)
        pd.DataFrame(history).to_csv(args.output_dir / "training_history.csv", index=False)

        improved = val_metrics["loss"] < best_loss
        best_loss = min(best_loss, val_metrics["loss"])

        checkpoint = {
            "epoch": epoch + 1,
            "architecture": "efficientnet_b0",
            "num_classes": len(labels),
            "label_to_idx": label_to_idx,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": best_loss,
        }

        if improved:
            torch.save(checkpoint, args.output_dir / "best_model.pt")

        torch.save(checkpoint, checkpoint_path)

        print(
            f"Epoch {epoch + 1:02d}/{args.epochs} | "
            f"Train: loss={train_loss:.4f} F1={train_f1:.4f} | "
            f"Val: loss={val_metrics['loss']:.4f} "
            f"acc={val_metrics['accuracy']:.4f} "
            f"F1={val_metrics['macro_f1']:.4f} | "
            f"LR={optimizer.param_groups[0]['lr']:.2e}"
            f"{' | Best' if improved else ''}",
            flush=True
        )

    print(f"\nPretraining complete. Best validation loss: {best_loss:.4f}")
    print(f"Checkpoints saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
