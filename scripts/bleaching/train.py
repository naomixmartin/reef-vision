
"""Train and resume a three-class coral bleaching classifier."""

from pathlib import Path
import argparse
import random
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, ResNet50_Weights, efficientnet_b0, resnet50
from tqdm.auto import tqdm

from reefvision.bleaching.data_loader import CLASSES, CoralPatchDataset, make_dataloader

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data/processed/coralnet/packaged"
OUTPUT = ROOT / "outputs/bleaching/training"


def set_seed(seed):
    """Initialize random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    """Select the best available computation device."""
    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def build_model(architecture="efficientnet_b0", pretrained=True):
    """Build an ImageNet-initialized three-class classifier."""
    if architecture == "efficientnet_b0":
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))

    elif architecture == "resnet50":
        model = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))

    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    return model


def compute_metrics(targets, predictions):
    """Calculate overall and class-specific classification metrics."""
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
            }
            for i, name in enumerate(CLASSES)
        },
        "confusion_matrix": confusion_matrix(targets, predictions, labels=list(range(len(CLASSES)))).tolist()
    }


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, epoch=None, total_epochs=None):
    """Execute an epoch with live batch progress and running loss."""
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_samples = 0
    targets = []
    predictions = []

    phase = "Train" if training else "Val"
    description = f"Epoch {epoch}/{total_epochs} {phase}" if epoch is not None else phase
    progress = tqdm(loader, desc=description, total=len(loader), dynamic_ncols=True, leave=False)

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

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        targets.extend(labels.detach().cpu().tolist())
        predictions.extend(logits.detach().argmax(dim=1).cpu().tolist())

        progress.set_postfix(loss=f"{total_loss / total_samples:.4f}")

    metrics = compute_metrics(targets, predictions)
    metrics["loss"] = total_loss / total_samples

    return metrics


def get_rng_state():
    """Capture random-generator states for checkpoint resumption."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    }


def restore_rng_state(state):
    """Restore random-generator states from a checkpoint."""
    if state is None:
        return

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])

    if torch.cuda.is_available() and state["cuda"] is not None:
        if len(state["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, best_f1, best_epoch, stale_epochs, history, metrics, args):
    """Save complete training state for recovery and evaluation."""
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
        "patch_size": 224,
        "normalization": "imagenet",
        "config": vars(args)
    }

    path = Path(path)
    temporary = path.with_name(path.name + ".part")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def load_checkpoint(path, model, optimizer, scheduler, scaler, device, architecture):
    """Restore a model and its complete training state."""
    # load only checkpoints generated by this project and trusted by the user
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    if checkpoint.get("architecture") != architecture:
        raise ValueError(f"Checkpoint architecture does not match {architecture}.")

    if tuple(checkpoint.get("classes", ())) != tuple(CLASSES):
        raise ValueError("Checkpoint classes do not match the current dataset.")

    required = {
        "model_state_dict", "optimizer_state_dict", "scheduler_state_dict",
        "scaler_state_dict", "epoch", "best_f1", "best_epoch",
        "stale_epochs", "history"
    }

    missing = required - set(checkpoint)

    if missing:
        raise ValueError(f"Checkpoint is missing training state: {sorted(missing)}")

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    scaler.load_state_dict(checkpoint["scaler_state_dict"])

    return checkpoint


def train(args):
    """Train a coral classifier with validation-based selection and checkpoint resumption."""
    set_seed(args.seed)

    device = get_device()
    output = Path(args.output_dir) if args.output_dir is not None else OUTPUT / args.architecture
    output.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device} | Architecture: {args.architecture}", flush=True)

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    train_dataset = CoralPatchDataset("train", root=args.data_root)
    val_dataset = CoralPatchDataset("val", root=args.data_root)

    train_loader = make_dataloader(train_dataset, batch_size=args.batch_size, num_workers=args.num_workers, balanced=True, seed=args.seed)
    val_loader = make_dataloader(val_dataset, batch_size=args.batch_size, num_workers=args.num_workers)

    print(f"Training annotations: {len(train_dataset):,}")
    print(f"Validation annotations: {len(val_dataset):,}")
    print(f"Training classes: {train_dataset.class_counts()}")
    print(f"Validation classes: {val_dataset.class_counts()}")
    print(f"Training samples per epoch: {len(train_loader.sampler):,}")
    print(f"Training classes per epoch: {train_loader.sampler.class_counts()}")

    model = build_model(args.architecture, pretrained=args.resume is None and not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    start_epoch = 1
    best_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    history = []

    if args.resume is not None:
        checkpoint = load_checkpoint(args.resume, model, optimizer, scheduler, scaler, device, args.architecture)

        start_epoch = checkpoint["epoch"] + 1
        best_f1 = checkpoint["best_f1"]
        best_epoch = checkpoint["best_epoch"]
        stale_epochs = checkpoint["stale_epochs"]
        history = checkpoint["history"]

        restore_rng_state(checkpoint.get("rng_state"))

        print(f"\nResumed from: {args.resume}", flush=True)
        print(f"Last completed epoch: {checkpoint['epoch']}", flush=True)
        print(f"Best validation macro F1: {best_f1:.4f} (epoch {best_epoch})", flush=True)
        print(f"Current learning rate: {optimizer.param_groups[0]['lr']:.6g}", flush=True)

        if args.epochs < start_epoch:
            print("Requested total epochs have already been completed.", flush=True)
            train_dataset.close()
            val_dataset.close()
            return

        if stale_epochs >= args.patience:
            print("Warning: Early-stopping patience was already reached in the checkpoint.", flush=True)

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            train_loader.sampler.set_epoch(epoch - 1)

            learning_rate = optimizer.param_groups[0]["lr"]
            print(f"\nEpoch {epoch}/{args.epochs} | LR={learning_rate:.2e}", flush=True)

            train_metrics = run_epoch(model, train_loader, criterion, device, optimizer=optimizer, scaler=scaler, epoch=epoch, total_epochs=args.epochs)
            val_metrics = run_epoch(model, val_loader, criterion, device, epoch=epoch, total_epochs=args.epochs)

            scheduler.step(val_metrics["macro_f1"])
            updated_learning_rate = optimizer.param_groups[0]["lr"]

            if updated_learning_rate < learning_rate:
                print(f"Learning rate reduced: {learning_rate:.2e} -> {updated_learning_rate:.2e}", flush=True)

            record = {
                "epoch": epoch,
                "learning_rate": learning_rate,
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
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"Train: loss={train_metrics['loss']:.4f} "
                f"acc={train_metrics['accuracy']:.4f} "
                f"F1={train_metrics['macro_f1']:.4f} "
                f"bal_acc={train_metrics['balanced_accuracy']:.4f} | "
                f"Val: loss={val_metrics['loss']:.4f} "
                f"acc={val_metrics['accuracy']:.4f} "
                f"F1={val_metrics['macro_f1']:.4f} "
                f"bal_acc={val_metrics['balanced_accuracy']:.4f} | "
                f"LR={updated_learning_rate:.2e}"
                f"{' | Best' if improved else ''}",
                flush=True
            )

            print(
                "Validation class accuracies: " +
                " | ".join(f"{name}={val_metrics['per_class'][name]['recall']:.2%}" for name in CLASSES),
                flush=True
            )

            if stale_epochs >= args.patience:
                print(f"Early stopping: {args.patience} epochs without improvement.", flush=True)
                break

    finally:
        train_dataset.close()
        val_dataset.close()

    print("\nTRAINING COMPLETE")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation macro F1: {best_f1:.4f}")
    print(f"Checkpoints: {output}")
    print(f"Training history: {output / 'training_history.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--architecture", choices=("efficientnet_b0", "resnet50"), default="efficientnet_b0")
    parser.add_argument("--resume", type=Path, default=None, help="Resume from a saved training checkpoint")
    parser.add_argument("--epochs", type=int, default=25, help="Total epochs, including previously completed epochs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1 or args.num_workers < 0:
        parser.error("Epochs, batch size, and patience must be positive; workers cannot be negative.")

    if args.resume is not None and not args.resume.is_file():
        parser.error(f"Checkpoint does not exist: {args.resume}")

    train(args)


if __name__ == "__main__":
    main()
