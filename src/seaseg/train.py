import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import csv
import logging
import random
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.amp import GradScaler
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from seaseg.data.dataset import LarsDataset
from seaseg.data.verify import load_data_config, read_image_list
from seaseg.metrics.segmentation import (
    confusion_matrix,
    iou_per_class,
    mean_iou,
)
from seaseg.models.build import build_model, count_parameters
from seaseg.paths import resolve_path
from seaseg.utils.device import get_device
from seaseg.utils.provenance import get_git_provenance

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Sets global seeds for random, numpy, and torch
    In: seed, for reproducibility
    """
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)


def load_experiment_config(path: Path) -> tuple[dict, dict]:
    """Reads YAMLS for config and data
    In: path, path to experiment YAML
    Out: exp_cfg, experiment config;
        data_config, data config
    """

    # Load experiment config
    exp_cfg_path = resolve_path(path)
    exp_cfg = load_data_config(exp_cfg_path)

    # Load data config
    data_cfg_path = resolve_path(exp_cfg["data_config"])
    data_cfg = load_data_config(data_cfg_path)

    return exp_cfg, data_cfg


def build_loaders(exp_cfg: dict, data_cfg: dict) -> tuple[DataLoader, DataLoader]:
    """reads both stem lists, builds LarsDataset(train=True) / LarsDataset(train=False)
    on <cache.root>/train; the train loader shuffles with a seeded generator and
    uses drop_last; the tune loader doesn't shuffle or drop anything.
    In: exp_cfg, experiment config;
        data_cfg, data config
    Out: train_loader, train dataloader;
        tune_loader, tune dataloader;
        Each batches {"image": Bx3x384x768 float32, "mask": Bx384x768 int64, "stem": list[str]}
    """

    # Load train/tune stems
    train_stems_path = resolve_path(exp_cfg["data"]["train_stems"])
    tune_stems_path = resolve_path(exp_cfg["data"]["tune_stems"])

    train_stems = read_image_list(train_stems_path)
    tune_stems = read_image_list(tune_stems_path)

    # Train and tune stems live under train split
    split_dir = resolve_path(Path(data_cfg["cache"]["root"]) / "train")

    # Create datasets
    train_dataset = LarsDataset(stems=train_stems, split_dir=split_dir, train=True)
    tune_dataset = LarsDataset(stems=tune_stems, split_dir=split_dir, train=False)

    # Create dataloaders with respective parameters
    batch_size = exp_cfg["data"]["batch_size"]
    num_workers = exp_cfg["data"]["num_workers"]
    persistent_workers = num_workers > 0
    train_drop_last = exp_cfg["data"]["drop_last"]
    tune_drop_last = False
    train_shuffle = True
    tune_shuffle = False

    seed = exp_cfg["seed"]
    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=train_shuffle,
        num_workers=num_workers,
        drop_last=train_drop_last,
        generator=generator,
        persistent_workers=persistent_workers,
    )
    tune_loader = DataLoader(
        tune_dataset,
        batch_size=batch_size,
        shuffle=tune_shuffle,
        num_workers=num_workers,
        drop_last=tune_drop_last,
        persistent_workers=persistent_workers,
    )

    return train_loader, tune_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    scaler: GradScaler,
    device: torch.device,
    amp: bool,
    log_every: int = 50,
) -> float:
    """Runs forward/backward/step loop under autocast, with the scheduler stepped per batch
    In:  model, segmentation model;
        loader, training DataLoader;
        loss_fn, loss function (e.g. CrossEntropyLoss);
        optimizer, optimizer used to update model parameters;
        scheduler, learning rate scheduler stepped after each batch;
        scaler, gradient scaler for mixed-precision training;
        device, CPU or GPU device used for computation;
        amp, whether automatic mixed precision is enabled
    Out: mean_loss, mean training loss over the epoch
    """

    if log_every <= 0:
        raise ValueError(f"log_every must be positive, got {log_every}")

    # Switch to train mode
    model.train()
    total_loss = 0
    num_batches = 0

    for batch_idx, batch in enumerate(loader):
        # Move inputs and targets to device
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        # Reset gradients from the previous batch
        optimizer.zero_grad(set_to_none=True)

        # Forward pass under automatic mixed precision
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp,
        ):
            logits = model(images)

        # Compute loss in float32 for numerical stability
        loss = loss_fn(logits.float(), masks)

        # Stop if loss is NaN or infinite
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at batch {batch_idx}: {loss.item()}")

        # Backpropagation and optimizer update
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # Update learning rate after optimizer step
        # Warning under AMP is expected (the first steps get skipped while GradScaler calibrates)
        scheduler.step()

        # Accumulate batch loss
        total_loss += loss.item()
        num_batches += 1

        # Log running mean loss
        if (batch_idx + 1) % log_every == 0:
            logger.info(
                "Batch [%d/%d] Running loss: %.4f",
                batch_idx + 1,
                len(loader),
                total_loss / num_batches,
            )

    # Check for an empty DataLoader
    if num_batches == 0:
        raise ValueError(
            "Training DataLoader produced zero batches. Check dataset size, batch_size, and drop_last."
        )

    return total_loss / num_batches


def evaluate(
    model: nn.Module,
    loader: Iterable[dict[str, torch.Tensor]],
    device: torch.device,
    num_classes: int = 3,
    ignore_index: int = 255,
) -> np.ndarray:
    """Runs eval mode with no_grad, argmaxed logits;
    Computed confusion_matrix per image, then summed
    In: model, segmentation model to evaluate;
        loader, tune DataLoader;
        device, CPU or GPU device;
        num_classes, number of segmentation classes;
        ignore_index, 255
    Out: cnf_mtr, (num_classes, num_classes) int64 pooled confusion matrix over the loader
    """

    # Switch to evaluation mode
    model.eval()

    # Initialize pooled confusion matrix
    cnf_mtr = np.zeros((num_classes, num_classes), dtype=np.int64)

    # Disable gradient calculations
    with torch.no_grad():
        for batch in loader:
            # Move images to device
            images = batch["image"].to(device)

            # Forward pass and predicted class labels
            logits = model(images)
            preds = logits.argmax(dim=1)

            # Move predictions and targets to CPU NumPy arrays
            preds = preds.cpu().numpy()
            masks = batch["mask"].cpu().numpy()

            # Compute and accumulate confusion matrix per image
            for pred, mask in zip(preds, masks, strict=True):
                cnf_mtr += confusion_matrix(
                    pred=pred,
                    target=mask,
                    num_classes=num_classes,
                    ignore_index=ignore_index,
                )

    return cnf_mtr


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    scaler: GradScaler,
    epoch: int,
    metrics: dict[str, float],
    cfg: dict[str, Any],
    provenance: dict[str, Any],
) -> None:
    """Atomically saves a complete training checkpoint.
    In: path, destination .pt file;
        model, segmentation model;
        optimizer, optimizer;
        scheduler, learning-rate scheduler;
        scaler, mixed-precision gradient scaler;
        epoch, current epoch number;
        metrics, evaluation metrics;
        cfg, effective experiment configuration;
        provenance, git provenance captured at run start.
    """

    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": epoch,
        "metrics": metrics,
        "config": cfg,
        "provenance": provenance,
        "torch_version": str(torch.__version__),
    }

    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        torch.save(checkpoint, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def main(argv: list[str] | None = None) -> int:
    """Runs the complete training experiment.
    In: argv, optional CLI arguments. None reads sys.argv.
    Out: 0 on successful completion, 1 if the run cannot start.
    """

    # Parse CLI arguments
    parser = argparse.ArgumentParser(description="Train LaRS segmentation model")

    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to experiment YAML",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional override for number of epochs",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional override for experiment run name",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the random seed",
    )

    args = parser.parse_args(argv)

    # Load configuration and apply CLI overrides
    cfg, data_cfg = load_experiment_config(args.config)

    if args.epochs is not None:
        if args.epochs <= 0:
            parser.error("--epochs must be positive")

        cfg["train"]["epochs"] = args.epochs

    if args.run_name is not None:
        if not args.run_name.strip():
            parser.error("--run-name cannot be empty")

        cfg["run_name"] = args.run_name

    if args.seed is not None and args.run_name is None:
        parser.error("--seed requires --run-name")

    if args.seed is not None:
        cfg["seed"] = args.seed

    if not 0 <= cfg["seed"] <= 2**32 - 1:
        parser.error("seed must be in [0, 2**32 - 1]")

    run_name = cfg["run_name"]
    epochs = cfg["train"]["epochs"]

    if epochs <= 0:
        raise ValueError(f"train.epochs must be positive, got {epochs}")

    # Set up output directories and prevent overwrites
    run_dir = resolve_path(Path(cfg["output"]["log_dir"]) / run_name)
    ckpt_dir = resolve_path(Path(cfg["output"]["checkpoint_dir"]) / run_name)

    # Refuse to overwrite existing checkpoints
    existing_checkpoints = list(ckpt_dir.glob("*.pt")) if ckpt_dir.exists() else []

    if existing_checkpoints:
        print(f"Refusing to start: checkpoints already exist in {ckpt_dir}")
        return 1

    # Refuse to mix logs or TensorBoard events from previous runs
    if run_dir.exists() and any(run_dir.iterdir()):
        print(f"Refusing to start: run directory is not empty: {run_dir}")
        return 1

    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(run_dir / "train.log"),
        ],
        force=True,
    )

    logging.captureWarnings(True)

    logger.info("Starting experiment: %s", run_name)
    logger.info("Configuration: %s", args.config)
    logger.info("Epochs: %d", epochs)

    # Capture Git provenance
    provenance = get_git_provenance()

    if provenance["dirty"]:
        logger.warning("Git working tree is dirty. This experiment is running with uncommitted changes.")

    # Save the effective configuration, including CLI overrides.
    config_used = {
        **cfg,
        "provenance": provenance,
    }

    with (run_dir / "config_used.yaml").open("w") as f:
        yaml.safe_dump(config_used, f, sort_keys=False)

    # Set seed and select device
    set_seed(cfg["seed"])

    if cfg["device"] == "auto":
        device = get_device()
    else:
        device = torch.device(cfg["device"])

    # AMP is currently enabled only for MPS
    amp = cfg["train"]["amp"] and device.type == "mps"

    logger.info("Device: %s", device)
    logger.info("AMP enabled: %s", amp)

    # Build data loaders
    train_loader, tune_loader = build_loaders(cfg, data_cfg)

    logger.info("Training batches: %d", len(train_loader))
    logger.info("Tune batches: %d", len(tune_loader))

    if len(train_loader) == 0:
        raise ValueError(
            "Training DataLoader has zero batches. Check dataset size, batch_size, and drop_last."
        )

    if len(tune_loader) == 0:
        raise ValueError("Tune DataLoader has zero batches.")

    # Validate class configuration
    num_classes = cfg["model"]["num_classes"]
    mask_values = data_cfg["lars"]["mask_values"]

    if num_classes <= 0:
        raise ValueError(f"model.num_classes must be positive, got {num_classes}")

    # Verify that the configured class indices are exactly
    # 0, 1, ..., num_classes - 1.
    class_indices = sorted(value for name, value in mask_values.items() if name != "ignore")

    expected_indices = list(range(num_classes))

    if class_indices != expected_indices:
        raise ValueError(f"Expected class indices {expected_indices}, got {class_indices}")

    # Derive class names in numeric class-index order.
    class_names = [
        name
        for name, value in sorted(
            mask_values.items(),
            key=lambda item: item[1],
        )
        if name != "ignore"
    ]

    # Verify the loss ignore index matches the data configuration.
    ignore_index = cfg["loss"]["ignore_index"]
    data_ignore = mask_values["ignore"]

    if ignore_index != data_ignore:
        raise ValueError(f"Ignore index mismatch: loss={ignore_index}, data config={data_ignore}")

    # Build model
    model = build_model(
        arch=cfg["model"]["arch"],
        encoder=cfg["model"]["encoder"],
        num_classes=num_classes,
        encoder_weights=cfg["model"]["encoder_weights"],
    ).to(device)

    num_params = count_parameters(model)

    logger.info("Model: %s", cfg["model"]["arch"])
    logger.info("Encoder: %s", cfg["model"]["encoder"])
    logger.info("Trainable parameters: %s", f"{num_params:,}")

    # Build loss function and optimizer
    loss_fn = nn.CrossEntropyLoss(ignore_index=ignore_index)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["optim"]["lr"],
        weight_decay=cfg["optim"]["weight_decay"],
    )

    # Build learning-rate scheduler
    total_steps = epochs * len(train_loader)

    scheduler = torch.optim.lr_scheduler.PolynomialLR(
        optimizer,
        total_iters=total_steps,
        power=cfg["schedule"]["power"],
    )

    # Build gradient scaler
    scaler = torch.amp.GradScaler(
        device.type,
        enabled=amp,
    )

    # Validate training settings
    eval_every = cfg["selection"]["eval_every"]
    log_every = cfg["train"]["log_every"]

    if eval_every <= 0:
        raise ValueError(f"selection.eval_every must be positive, got {eval_every}")

    if log_every <= 0:
        raise ValueError(f"train.log_every must be positive, got {log_every}")

    # Initialize TensorBoard and training history
    writer = SummaryWriter(run_dir)

    history: list[dict[str, Any]] = []

    best_miou = -float("inf")
    best_epoch = None

    # Training loop
    try:
        for epoch in range(1, epochs + 1):
            epoch_start = time.perf_counter()

            logger.info(
                "========== Epoch %d/%d ==========",
                epoch,
                epochs,
            )

            # Train one epoch
            train_loss = train_one_epoch(
                model=model,
                loader=train_loader,
                loss_fn=loss_fn,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                device=device,
                amp=amp,
                log_every=log_every,
            )

            # Current learning rate after this epoch
            lr = optimizer.param_groups[0]["lr"]

            # Initialize evaluation metrics
            tune_miou = float("nan")
            class_ious = np.full(num_classes, np.nan)

            metrics = {
                "train_loss": float(train_loss),
            }

            # Evaluate on tune split only
            if epoch % eval_every == 0:
                tune_cnf = evaluate(
                    model=model,
                    loader=tune_loader,
                    device=device,
                    num_classes=num_classes,
                    ignore_index=ignore_index,
                )

                tune_miou = float(mean_iou(tune_cnf))
                class_ious = iou_per_class(tune_cnf)

                metrics["tune_miou"] = tune_miou

                # Record per-class metrics
                for class_name, class_iou in zip(
                    class_names,
                    class_ious,
                    strict=True,
                ):
                    metrics[f"tune_iou_{class_name}"] = float(class_iou)

                # TensorBoard evaluation metrics
                writer.add_scalar(
                    "tune/mIoU",
                    tune_miou,
                    epoch,
                )

                for class_name, class_iou in zip(
                    class_names,
                    class_ious,
                    strict=True,
                ):
                    writer.add_scalar(
                        f"tune/IoU_{class_name}",
                        float(class_iou),
                        epoch,
                    )

                # Log evaluation metrics
                logger.info("Tune mIoU: %.4f", tune_miou)

                for class_name, class_iou in zip(
                    class_names,
                    class_ious,
                    strict=True,
                ):
                    logger.info(
                        "Tune IoU (%s): %.4f",
                        class_name,
                        class_iou,
                    )

            # Record epoch duration
            epoch_seconds = time.perf_counter() - epoch_start

            # TensorBoard training metrics
            writer.add_scalar(
                "train/loss",
                train_loss,
                epoch,
            )
            writer.add_scalar(
                "train/lr",
                lr,
                epoch,
            )
            writer.add_scalar(
                "train/epoch_seconds",
                epoch_seconds,
                epoch,
            )

            # Log epoch summary
            logger.info("Train loss: %.4f", train_loss)
            logger.info("Learning rate: %.8f", lr)
            logger.info("Epoch duration: %.2f seconds", epoch_seconds)

            # Append and save training history
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "tune_miou": tune_miou,
            }

            # Add one column per configured class
            for class_name, class_iou in zip(
                class_names,
                class_ious,
                strict=True,
            ):
                row[f"{class_name}_iou"] = float(class_iou)

            row["lr"] = lr
            row["epoch_seconds"] = epoch_seconds

            history.append(row)

            history_path = run_dir / "history.csv"

            with history_path.open("w", newline="") as f:
                fieldnames = list(row.keys())

                writer_csv = csv.DictWriter(
                    f,
                    fieldnames=fieldnames,
                )

                writer_csv.writeheader()
                writer_csv.writerows(history)

            # Save latest checkpoint
            save_checkpoint(
                path=ckpt_dir / "last.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                metrics=metrics,
                cfg=cfg,
                provenance=provenance,
            )

            # Save best checkpoint
            if np.isfinite(tune_miou) and tune_miou > best_miou:
                best_miou = tune_miou
                best_epoch = epoch

                save_checkpoint(
                    path=ckpt_dir / "best.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=epoch,
                    metrics=metrics,
                    cfg=cfg,
                    provenance=provenance,
                )

                logger.info(
                    "New best checkpoint: epoch %d, tune mIoU %.4f",
                    best_epoch,
                    best_miou,
                )

    finally:
        writer.close()

    # Finish training
    if best_epoch is not None:
        logger.info(
            "Training complete. Best epoch: %d, tune mIoU: %.4f",
            best_epoch,
            best_miou,
        )
    else:
        logger.warning("Training complete, but no finite tune mIoU was recorded.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
