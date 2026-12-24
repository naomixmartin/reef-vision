
"""Train and resume a three-class coral bleaching classifier."""

from pathlib import Path
import argparse
import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Sampler
from tqdm.auto import tqdm
from torchvision.models import EfficientNet_B0_Weights, ResNet50_Weights, efficientnet_b0, resnet50

from reefvision.bleaching.data_loader import CLASSES, CoralPatchDataset, make_dataloader

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data/processed/coralnet/packaged"
OUTPUT = ROOT / "outputs/bleaching/training"


class EqualClassRotatingSampler(Sampler):
    """Sample equally from each class, rotating through available annotations."""

    def __init__(self, dataset, seed=42):
        self.seed = seed
        self.epoch = 0
        labels = torch.as_tensor(np.asarray(dataset.labels))
        self.class_indices = [torch.where(labels == i)[0] for i in range(len(CLASSES))]

        if any(len(indices) == 0 for indices in self.class_indices):
            raise ValueError("Every class must have samples.")

        self.samples_per_class = min(len(indices) for indices in self.class_indices)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.samples_per_class * len(CLASSES)

    def class_counts(self):
        return {name: self.samples_per_class for name in CLASSES}

    def __iter__(self):
        selected = []

        for i, indices in enumerate(self.class_indices):
            generator = torch.Generator().manual_seed(self.seed + i * 1000003)
            shuffled = indices[torch.randperm(len(indices), generator=generator)]
            start = (self.epoch * self.samples_per_class) % len(indices)
            positions = (torch.arange(self.samples_per_class) + start) % len(indices)
            selected.append(shuffled[positions])

        combined = torch.cat(selected)
        generator = torch.Generator().manual_seed(self.seed + self.epoch + 1234567)
        combined = combined[torch.randperm(len(combined), generator=generator)]
        return iter(combined.tolist())


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def build_model(architecture="efficientnet_b0", pretrained=True, pooling="cls"):
    """Build a three-class classifier with selectable DINOv3 pooling."""
    if pooling not in ("cls", "center"):
        raise ValueError(f"Unsupported pooling: {pooling}")

    if architecture != "dinov3_small" and pooling != "cls":
        raise ValueError("Center pooling is supported only for DINOv3 Small.")

    if architecture == "efficientnet_b0":
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))

    elif architecture == "resnet50":
        model = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))

    elif architecture == "dinov3_small":
        from reefvision.bleaching.dinov3_model import Dinov3Classifier
        model = Dinov3Classifier(num_classes=len(CLASSES), pretrained=pretrained, pooling=pooling)

    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    return model


def load_pretrained_backbone(model, checkpoint_path):
    """Initialize the EfficientNet-B0 backbone from ReefNet training."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if checkpoint.get("architecture") != "efficientnet_b0":
        raise ValueError("Expected an EfficientNet-B0 ReefNet checkpoint.")

    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("Missing model_state_dict.")

    backbone_weights = {k: v for k, v in state_dict.items() if k.startswith("features.")}
    expected = {k for k in model.state_dict() if k.startswith("features.")}

    if set(backbone_weights) != expected:
        raise ValueError("ReefNet backbone weights do not match EfficientNet-B0.")

    result = model.load_state_dict(backbone_weights, strict=False)

    if result.unexpected_keys or any(not k.startswith("classifier.") for k in result.missing_keys):
        raise ValueError(f"Unexpected checkpoint mismatch: {result}")

    print(f"Loaded ReefNet backbone: {checkpoint_path}", flush=True)


def compute_metrics(targets, predictions):
    targets = np.asarray(targets)
    predictions = np.asarray(predictions)

    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=list(range(len(CLASSES))), zero_division=0
    )

    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(np.mean(f1)),
        "balanced_accuracy": float(np.mean(recall)),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i])
            } for i, name in enumerate(CLASSES)
        },
        "confusion_matrix": confusion_matrix(
            targets, predictions, labels=list(range(len(CLASSES)))
        ).tolist()
    }


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, epoch=None, total_epochs=None):
    training = optimizer is not None
    model.train(training)

    total_loss, targets, predictions = 0.0, [], []
    phase = "Train" if training else "Val"
    description = f"Epoch {epoch}/{total_epochs} {phase}" if epoch is not None else phase
    progress = tqdm(loader, desc=description, dynamic_ncols=True, leave=False)

    for images, labels in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)

            if training:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        total_loss += loss.item() * labels.size(0)
        targets.extend(labels.detach().cpu().tolist())
        predictions.extend(logits.detach().argmax(dim=1).cpu().tolist())
        progress.set_postfix(loss=f"{total_loss / len(targets):.4f}")

    metrics = compute_metrics(targets, predictions)
    metrics["loss"] = total_loss / len(targets)
    return metrics


def get_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    }


def restore_rng_state(state):
    if state is None:
        return

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])

    if torch.cuda.is_available() and state["cuda"] is not None:
        if len(state["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, best_f1, best_epoch, stale_epochs, history, metrics, args):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_f1": best_f1,
        "best_epoch": best_epoch,
        "stale_epochs": stale_epochs,
        "history": history,
        "validation_metrics": metrics,
        "rng_state": get_rng_state(),
        "classes": tuple(CLASSES),
        "architecture": args.architecture,
        "pooling": args.pooling,
        "patch_size": 224,
        "normalization": "imagenet",
        "config": vars(args)
    }

    path = Path(path)
    temporary = path.with_name(path.name + ".part")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def load_checkpoint(path, model, optimizer, scheduler, scaler, device, architecture, pooling="cls"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    if checkpoint.get("architecture") != architecture:
        raise ValueError(f"Checkpoint architecture does not match {architecture}.")

    if tuple(checkpoint.get("classes", ())) != tuple(CLASSES):
        raise ValueError("Checkpoint class order does not match the dataset.")

    previous_pooling = checkpoint.get("pooling", checkpoint.get("config", {}).get("pooling", "cls"))

    if previous_pooling != pooling:
        raise ValueError(
            f"Cannot resume with changed pooling: checkpoint={previous_pooling}, requested={pooling}."
        )

    required = {
        "model_state_dict", "optimizer_state_dict", "scheduler_state_dict",
        "scaler_state_dict", "epoch", "best_f1", "best_epoch", "stale_epochs", "history"
    }

    missing = required - set(checkpoint)
    if missing:
        raise ValueError(f"Checkpoint missing training state: {sorted(missing)}")

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    scaler.load_state_dict(checkpoint["scaler_state_dict"])
    return checkpoint


def train(args):
    set_seed(args.seed)
    device = get_device()
    output = Path(args.output_dir) if args.output_dir is not None else OUTPUT / args.architecture
    output.mkdir(parents=True, exist_ok=True)

    print(
        f"Device: {device} | Architecture: {args.architecture} | Pooling: {args.pooling} "
        f"| Sampling: {args.sampling} | Scheduler: {args.scheduler}",
        flush=True
    )

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    train_dataset = CoralPatchDataset("train", root=args.data_root)
    val_dataset = CoralPatchDataset("val", root=args.data_root)

    try:
        if args.sampling == "balanced":
            sampler = EqualClassRotatingSampler(train_dataset, seed=args.seed)
            train_loader = DataLoader(
                train_dataset, batch_size=args.batch_size, sampler=sampler,
                num_workers=args.num_workers, pin_memory=device.type == "cuda",
                persistent_workers=args.num_workers > 0
            )
        else:
            train_loader = make_dataloader(
                train_dataset, batch_size=args.batch_size, num_workers=args.num_workers,
                balanced=True, seed=args.seed
            )

        val_loader = make_dataloader(
            val_dataset, batch_size=args.batch_size, num_workers=args.num_workers
        )

        print(f"Training annotations: {len(train_dataset):,}")
        print(f"Validation annotations: {len(val_dataset):,}")
        print(f"Training classes: {train_dataset.class_counts()}")
        print(f"Validation classes: {val_dataset.class_counts()}")
        print(f"Samples per epoch: {len(train_loader.sampler):,}")
        print(f"Sampling class counts: {train_loader.sampler.class_counts()}")

        use_pretrained = args.resume is None and args.pretrained_backbone is None and not args.no_pretrained
        model = build_model(args.architecture, pretrained=use_pretrained, pooling=args.pooling)

        if args.pretrained_backbone is not None:
            load_pretrained_backbone(model, args.pretrained_backbone)

        model = model.to(device)

        print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
        print(f"Trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

        if args.scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs, eta_min=1e-6
            )
        else:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=2
            )

        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        start_epoch, best_f1, best_epoch, stale_epochs = 1, -1.0, 0, 0
        history = []

        if args.resume is not None:
            checkpoint = load_checkpoint(
                args.resume, model, optimizer, scheduler, scaler,
                device, args.architecture, pooling=args.pooling
            )
            previous = checkpoint.get("config", {})

            for name in ("sampling", "scheduler", "epochs", "learning_rate", "weight_decay", "batch_size", "seed"):
                current = getattr(args, name)
                expected = previous.get(
                    name,
                    "original" if name == "sampling" else "plateau" if name == "scheduler" else current
                )
                if expected != current:
                    raise ValueError(
                        f"Cannot resume with changed {name}: checkpoint={expected}, requested={current}."
                    )

            start_epoch = checkpoint["epoch"] + 1
            best_f1 = checkpoint["best_f1"]
            best_epoch = checkpoint["best_epoch"]
            stale_epochs = checkpoint["stale_epochs"]
            history = checkpoint["history"]
            restore_rng_state(checkpoint.get("rng_state"))

            print(f"Resumed from epoch {checkpoint['epoch']}; best F1={best_f1:.4f}", flush=True)

            if start_epoch > args.epochs or stale_epochs >= args.patience:
                print("No remaining epochs to train.", flush=True)
                return

        for epoch in range(start_epoch, args.epochs + 1):
            train_loader.sampler.set_epoch(epoch - 1)
            learning_rate = optimizer.param_groups[0]["lr"]

            print(f"\nEpoch {epoch}/{args.epochs} | LR={learning_rate:.2e}", flush=True)
            train_metrics = run_epoch(model, train_loader, criterion, device, optimizer, scaler, epoch, args.epochs)
            val_metrics = run_epoch(model, val_loader, criterion, device, epoch=epoch, total_epochs=args.epochs)

            if args.scheduler == "cosine":
                scheduler.step()
            else:
                scheduler.step(val_metrics["macro_f1"])

            next_learning_rate = optimizer.param_groups[0]["lr"]

            record = {
                "epoch": epoch,
                "learning_rate": learning_rate,
                "next_learning_rate": next_learning_rate,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "train_macro_f1": train_metrics["macro_f1"],
                "train_balanced_accuracy": train_metrics["balanced_accuracy"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_balanced_accuracy": val_metrics["balanced_accuracy"]
            }

            for name in CLASSES:
                for metric in ("precision", "recall", "f1"):
                    record[f"val_{name}_{metric}"] = val_metrics["per_class"][name][metric]
                    record[f"train_{name}_{metric}"] = train_metrics["per_class"][name][metric]

            history.append(record)
            improved = val_metrics["macro_f1"] > best_f1

            if improved:
                best_f1 = val_metrics["macro_f1"]
                best_epoch = epoch
                stale_epochs = 0
            else:
                stale_epochs += 1

            pd.DataFrame(history).to_csv(output / "training_history.csv", index=False)

            if improved:
                save_checkpoint(
                    output / "best_model.pt", model, optimizer, scheduler, scaler,
                    epoch, best_f1, best_epoch, stale_epochs, history, val_metrics, args
                )

            save_checkpoint(
                output / "last_model.pt", model, optimizer, scheduler, scaler,
                epoch, best_f1, best_epoch, stale_epochs, history, val_metrics, args
            )

            print(
                f"Epoch {epoch:02d} | Train F1={train_metrics['macro_f1']:.4f} "
                f"| Val F1={val_metrics['macro_f1']:.4f} "
                f"| Val accuracy={val_metrics['accuracy']:.4f} "
                f"| Best F1={best_f1:.4f} (epoch {best_epoch})",
                flush=True
            )
            print("Class recall: " + " | ".join(
                f"{name}={val_metrics['per_class'][name]['recall']:.2%}" for name in CLASSES
            ), flush=True)

            if stale_epochs >= args.patience:
                print(f"Early stopping after {args.patience} epochs without improvement.", flush=True)
                break

        print(f"\nTraining complete | Best epoch: {best_epoch} | Validation macro F1: {best_f1:.4f}")
        print(f"Checkpoints: {output}")

    finally:
        train_dataset.close()
        val_dataset.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--architecture", choices=("efficientnet_b0", "resnet50", "dinov3_small"), default="efficientnet_b0")
    parser.add_argument("--pooling", choices=("cls", "center"), default="cls")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--pretrained-backbone", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--sampling", choices=("original", "balanced"), default="original")
    parser.add_argument("--scheduler", choices=("plateau", "cosine"), default="plateau")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1 or args.num_workers < 0:
        parser.error("Invalid training configuration.")

    if args.architecture != "dinov3_small" and args.pooling != "cls":
        parser.error("--pooling center requires --architecture dinov3_small.")

    if args.resume is not None and args.pretrained_backbone is not None:
        parser.error("Cannot combine --resume and --pretrained-backbone.")

    if args.pretrained_backbone is not None and args.architecture != "efficientnet_b0":
        parser.error("ReefNet backbone initialization currently supports EfficientNet-B0 only.")

    if args.pretrained_backbone is not None and args.no_pretrained:
        parser.error("Cannot combine --no-pretrained and --pretrained-backbone.")

    if args.resume is not None and not args.resume.is_file():
        parser.error(f"Checkpoint not found: {args.resume}")

    if args.pretrained_backbone is not None and not args.pretrained_backbone.is_file():
        parser.error(f"Checkpoint not found: {args.pretrained_backbone}")

    train(args)


if __name__ == "__main__":
    main()
