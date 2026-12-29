import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import csv
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn

from seaseg.data.dataset import LarsDataset
from seaseg.data.lars import sequence_id
from seaseg.data.splits import video_id
from seaseg.data.verify import load_data_config, read_image_list
from seaseg.metrics.segmentation import confusion_matrix, iou_per_class, mean_iou
from seaseg.models.build import build_model
from seaseg.paths import resolve_path
from seaseg.stats.bootstrap import cluster_bootstrap
from seaseg.utils.device import get_device
from seaseg.utils.provenance import get_git_provenance

# Set in advance, not CLI flags
N_BOOT = 2000
BOOT_SEED = 42
ALPHA = 0.05

logger = logging.getLogger(__name__)


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuilds the model from a checkpoint's saved config and loads its trained weights
    In: checkpoint_path, path to a best.pt / last.pt written by train.save_checkpoint;
        device, torch.device to place the model on
    Out: model, nn.Module in eval mode on device;
        meta, checkpoint entries other than the state dicts
        (epoch, metrics, config, provenance, torch_version)
    """

    # Load checkpoint
    checkpoint_path = resolve_path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    # Extract model configuration
    model_p = checkpoint["config"]["model"]

    # Rebuild architecture
    model = build_model(
        arch=model_p["arch"],
        encoder=model_p["encoder"],
        num_classes=model_p["num_classes"],
        encoder_weights=None,
    )

    # Load trained weights
    model.load_state_dict(checkpoint["model_state_dict"])

    # Move model to device and switch to evaluation mode
    model = model.to(device)
    model.eval()

    # Extract metadata, excluding large state dictionaries
    state_dict_keys = {
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "scaler_state_dict",
    }

    meta = {key: value for key, value in checkpoint.items() if key not in state_dict_keys}

    return model, meta


def predict_original(
    model: nn.Module, image: torch.Tensor, orig_size: tuple[int, int], device: torch.device
) -> np.ndarray:
    """Predicts labels at the model resolution, then upsamples them to the image's original size
    In: model, from load_model (eval mode);
        image (3, 384, 768) float32, ImageNet-normalized (one LarsDataset item, train=False);
        orig_size, (H0, W0) of the original image/mask;
        device, torch.device the model is on
    Out: pred (H0, W0) uint8, labels in {0, ..., num_classes-1}; resized with Pillow NEAREST (never bilinear)
    """

    # Add batch dimension and move to device
    image = image.unsqueeze(0).to(device)

    # Forward pass without gradient tracking (fp32)
    with torch.inference_mode():
        logits = model(image)

    # Convert class scores into predicted labels
    labels = torch.argmax(logits, dim=1).squeeze(0)

    # Move to CPU and convert to np uint8
    pred = labels.cpu().numpy().astype(np.uint8)

    # Upsample label map to original image dimensions using NEAREST
    H0, W0 = orig_size
    pred_image = Image.fromarray(pred)
    pred_image = pred_image.resize(
        (W0, H0),
        resample=Image.Resampling.NEAREST,
    )

    # Convert resized image back to np
    pred = np.asarray(pred_image)

    return pred


def resolve_split(split: str, data_cfg: dict, exp_cfg: dict) -> tuple[list[str], Path, Path]:
    """Finds the stems, cache directory and original-mask directory for one evaluation split
    In: split, "tune" or "val";
        data_cfg, loaded data.yaml;
        exp_cfg, experiment config saved in the checkpoint (holds the tune stem list path)
    Out: stems, list of N file stems in a fixed order;
         cache_split_dir, cache/<train|val> (tune images live in cache/train);
         orig_mask_dir, original-resolution semantic_masks/ directory for that split
    """

    # Validate split
    if split not in ("tune", "val"):
        raise ValueError(f"Invalid split '{split}'. Allowed splits are 'tune' and 'val'.")

    # Get cache and data directories
    cache_root = resolve_path(data_cfg["cache"]["root"])
    data_root = resolve_path(data_cfg["data_root"])

    if split == "tune":
        # Tune stems were saved in the experiment config
        tune_stems_path = resolve_path(exp_cfg["data"]["tune_stems"])
        stems = read_image_list(tune_stems_path)

        cache_split_dir = cache_root / "train"
        mask_split = "train"

    else:
        # Validation stems come from LaRS's official validation image list
        images_dir = data_root / data_cfg["lars"]["images_dir"]

        stems = read_image_list(images_dir / "val" / "image_list.txt")

        cache_split_dir = cache_root / "val"
        mask_split = "val"

    # Get original-resolution semantic mask directory
    annotations_dir = data_root / data_cfg["lars"]["annotations_dir"]

    orig_mask_dir = annotations_dir / mask_split / "semantic_masks"

    return stems, cache_split_dir, orig_mask_dir


def score_split(
    model: nn.Module,
    stems: list[str],
    cache_split_dir: Path,
    orig_mask_dir: Path,
    device: torch.device,
    num_classes: int = 3,
    ignore_index: int = 255,
) -> np.ndarray:
    """Predicts each image and scores it against its ORIGINAL full-resolution mask
    In: model, from load_model;
        stems, N stems;
        cache_split_dir, directory with images/<stem>.png at 384x768 (model input);
        orig_mask_dir, directory with <stem>.png masks at original resolution (scoring target);
        device, torch.device;
        num_classes, 3;
        ignore_index, 255
    Out: conf (N, num_classes, num_classes) int64, per-image confusion matrices in stem order
    """

    # Build dataset once, without augmentation
    dataset = LarsDataset(stems, cache_split_dir, train=False)

    # Create per-image confusion matrices
    conf = np.zeros((len(stems), num_classes, num_classes), dtype=np.int64)

    # Predict and score each image
    for i, stem in enumerate(stems):
        # Get cached model input
        item = dataset[i]

        # Check that dataset order matches the requested stem order
        if item["stem"] != stem:
            raise ValueError(f"Stem mismatch at index {i}: expected '{stem}', got '{item['stem']}'")

        # Load original-resolution mask
        mask_path = orig_mask_dir / f"{stem}.png"

        with Image.open(mask_path) as mask_image:
            mask = np.asarray(mask_image)

        # Ensure mask is a single-channel 2-D label map
        if mask.ndim != 2:
            raise ValueError(f"Expected a 2-D mask for '{stem}', got shape {mask.shape}")

        # Original dimensions (height, width)
        H0, W0 = mask.shape

        # Predict at original resolution
        pred = predict_original(
            model,
            item["image"],
            (H0, W0),
            device,
        )

        # Score this image and store its confusion matrix
        conf[i] = confusion_matrix(
            pred,
            mask,
            num_classes=num_classes,
            ignore_index=ignore_index,
        )

    # Return per-image confusion matrices
    return conf


def bootstrap_summary(
    conf: np.ndarray,
    clusters: np.ndarray,
    class_names: list[str],
    n_boot: int,
    seed: int,
    alpha: float,
) -> dict[str, Any]:
    """Pooled mIoU and per-class IoU with cluster-bootstrap percentile CIs
    In: conf (N, C, C) int64, per-image confusion matrices;
        clusters (N,), cluster label per image (sequence_id or video_id);
        class_names, C names in label-index order;
        n_boot, number of bootstrap draws;
        seed, RNG seed (same seed for every metric so they share resamples);
        alpha, significance level for percentile confidence intervals
    Out: summary, {"miou": {estimate, ci_low, ci_high, n_nan},
        "iou": {class_name: {estimate, ci_low, ci_high, n_nan}},
        "n_images": N,
        "n_clusters": K,
        "n_boot": n_boot,
        "seed": seed,
        "alpha": alpha}
    """

    # Validate class names
    if len(class_names) != conf.shape[1]:
        raise ValueError(f"Expected {conf.shape[1]} class names, got {len(class_names)}")

    # Helper function to only extract the statistics needed for summary
    def extract_stats(result: dict) -> dict[str, Any]:
        return {
            "estimate": float(result["estimate"]),
            "ci_low": float(result["ci_low"]),
            "ci_high": float(result["ci_high"]),
            "n_nan": int(result["n_nan"]),
        }

    # Get pooled mIoU bootstrap
    miou_result = cluster_bootstrap(
        conf,
        clusters,
        metric_fn=mean_iou,
        n_boot=n_boot,
        seed=seed,
        alpha=alpha,
    )

    miou_summary = extract_stats(miou_result)

    # Get per-class IoU bootstraps
    iou_summary = {}

    for k, name in enumerate(class_names):
        # Create metric function to capture IoU per class
        def class_metric(cm: np.ndarray, k: int = k) -> float:
            return float(iou_per_class(cm)[k])

        result = cluster_bootstrap(
            conf,
            clusters,
            metric_fn=class_metric,
            n_boot=n_boot,
            seed=seed,
            alpha=alpha,
        )

        iou_summary[name] = extract_stats(result)

    # Create summary
    summary = {
        "miou": miou_summary,
        "iou": iou_summary,
        "n_images": int(conf.shape[0]),
        "n_clusters": int(miou_result["n_clusters"]),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha": float(alpha),
    }

    return summary


def append_val_log(log_path: Path, row: dict[str, Any]) -> None:
    """Appends one evaluation look to the val log, writing the header if the file is new
    In: log_path, results/val_log.csv;
        row, {timestamp_utc, run_name, checkpoint, epoch, train_commit, eval_commit, eval_dirty,
              miou, ci_low, ci_high}
    Out: None; raises if an existing file's header doesn't match row's keys
    """

    fieldnames = list(row)

    # See whether new or empty file
    is_new = not log_path.exists() or log_path.stat().st_size == 0

    if is_new:
        # Create parent directories if necessary
        log_path.parent.mkdir(parents=True, exist_ok=True)

    else:
        # Validate the existing header before appending
        with log_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            existing_header = next(reader, None)

        if existing_header != fieldnames:
            raise ValueError(
                f"Val log header mismatch at {log_path}: expected {fieldnames}, got {existing_header}"
            )

    # Append the row
    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            lineterminator="\n",
        )

        if is_new:
            writer.writeheader()

        writer.writerow(row)


def main(argv: list[str] | None = None) -> int:
    """CLI: evaluate a checkpoint on tune or validation data
    In: argv, optional CLI arguments; None reads sys.argv
    Out: exit code, 0 on success, 1 if refused (e.g. output exists), 2 on bad arguments
    """

    # Parse arguments and refuse invalid evaluations
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        force=True,
    )

    parser = argparse.ArgumentParser(description="Evaluate a LaRS segmentation checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint path")
    parser.add_argument(
        "--split",
        choices=["tune", "val"],
        required=True,
        help="Evaluation split",
    )
    parser.add_argument("--out", type=Path, required=True, help="Summary JSON output path")
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps"],
        default="auto",
        help="Evaluation device",
    )
    parser.add_argument(
        "--confirm-val",
        action="store_true",
        help="Confirm that this validation evaluation counts as a recorded look",
    )
    parser.add_argument(
        "--val-log",
        type=Path,
        default=Path("results/val_log.csv"),
        help="Append-only validation look log",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=Path("results/local"),
        help="Directory for per-image confusion matrices",
    )

    args = parser.parse_args(argv)

    # Vlidate paths and refuse unsafe runs before model loading
    if args.split == "val" and not args.confirm_val:
        parser.error("--confirm-val is required when --split is val")

    out_path = resolve_path(args.out)
    if out_path.exists():
        logger.error("Refusing to overwrite existing summary: %s", out_path)
        return 1

    checkpoint_path = resolve_path(args.checkpoint)
    repo_root = resolve_path(Path("."))
    if checkpoint_path.is_relative_to(repo_root):
        checkpoint_record = str(checkpoint_path.relative_to(repo_root))
    else:
        # Preserve the caller's path if the checkpoint is outside the repo
        checkpoint_record = str(args.checkpoint)

    local_dir = resolve_path(args.local_dir)
    conf_path = local_dir / f"{out_path.stem}.npz"
    if conf_path.exists():
        logger.error("Refusing to overwrite existing confusion matrices: %s", conf_path)
        return 1

    eval_provenance = get_git_provenance()
    if eval_provenance["dirty"]:
        if args.split == "val":
            logger.error("Refusing validation evaluation: Git working tree is dirty.")
            return 1
        logger.warning("Git working tree is dirty. Continuing with tune evaluation.")

    # Preflight the validation log before scoring.
    # This catches a mismatched existing header and basic path/permission problems before a val look
    val_log_path = resolve_path(args.val_log)
    val_fields = [
        "timestamp_utc",
        "run_name",
        "checkpoint",
        "epoch",
        "train_commit",
        "train_dirty",
        "eval_commit",
        "eval_dirty",
        "n_images",
        "miou",
        "ci_low",
        "ci_high",
    ]
    if args.split == "val":
        val_log_path.parent.mkdir(parents=True, exist_ok=True)
        if val_log_path.exists() and val_log_path.stat().st_size > 0:
            with val_log_path.open("r", newline="", encoding="utf-8") as f:
                existing_header = next(csv.reader(f), None)
            if existing_header != val_fields:
                logger.error(
                    "Validation log header mismatch at %s: expected %s, got %s",
                    val_log_path,
                    val_fields,
                    existing_header,
                )
                return 1

        # Opening in append mode preflights basic writability. If the file
        # does not exist, this creates an empty file; append_val_log handles it.
        try:
            with val_log_path.open("a", encoding="utf-8"):
                pass
        except OSError:
            logger.exception("Cannot write to validation log: %s", val_log_path)
            return 1

    logger.info("Starting evaluation")
    logger.info("Checkpoint: %s", checkpoint_record)
    logger.info("Split: %s", args.split)

    # Load model and score the requested split
    if args.device == "auto":
        device = get_device()
    else:
        device = torch.device(args.device)
    logger.info("Device: %s", device)

    model, meta = load_model(checkpoint_path=checkpoint_path, device=device)
    exp_cfg = meta["config"]
    run_name = exp_cfg["run_name"]
    logger.info("Run name: %s", run_name)
    logger.info("Checkpoint epoch: %d", meta["epoch"])

    data_cfg = load_data_config(resolve_path(exp_cfg["data_config"]))

    mask_values = data_cfg["lars"]["mask_values"]
    num_classes = exp_cfg["model"]["num_classes"]

    class_indices = sorted(value for name, value in mask_values.items() if name != "ignore")
    expected_indices = list(range(num_classes))
    if class_indices != expected_indices:
        raise ValueError(f"Expected class indices {expected_indices}, got {class_indices}")

    class_names = [
        name for name, value in sorted(mask_values.items(), key=lambda item: item[1]) if name != "ignore"
    ]
    ignore_index = mask_values["ignore"]

    if len(class_names) != num_classes:
        raise ValueError(f"Expected {num_classes} class names, got {len(class_names)}")

    if exp_cfg["loss"]["ignore_index"] != ignore_index:
        raise ValueError(
            "Checkpoint loss ignore_index does not match the data config: "
            f"{exp_cfg['loss']['ignore_index']} != {ignore_index}"
        )

    stems, cache_dir, mask_dir = resolve_split(
        split=args.split,
        data_cfg=data_cfg,
        exp_cfg=exp_cfg,
    )
    conf = score_split(
        model=model,
        stems=stems,
        cache_split_dir=cache_dir,
        orig_mask_dir=mask_dir,
        device=device,
        num_classes=num_classes,
        ignore_index=ignore_index,
    )

    sequence_clusters = np.array([sequence_id(stem) for stem in stems])
    video_clusters = np.array([video_id(stem) for stem in stems])

    by_sequence = bootstrap_summary(
        conf=conf,
        clusters=sequence_clusters,
        class_names=class_names,
        n_boot=N_BOOT,
        seed=BOOT_SEED,
        alpha=ALPHA,
    )
    by_video = bootstrap_summary(
        conf=conf,
        clusters=video_clusters,
        class_names=class_names,
        n_boot=N_BOOT,
        seed=BOOT_SEED,
        alpha=ALPHA,
    )

    # Record the validation look before displaying its metrics
    timestamp_utc = datetime.now(UTC).isoformat(timespec="seconds")
    train_provenance = meta["provenance"]

    if args.split == "val":
        val_row = {
            "timestamp_utc": timestamp_utc,
            "run_name": run_name,
            "checkpoint": checkpoint_record,
            "epoch": meta["epoch"],
            "train_commit": train_provenance["commit"],
            "train_dirty": train_provenance["dirty"],
            "eval_commit": eval_provenance["commit"],
            "eval_dirty": eval_provenance["dirty"],
            "n_images": by_sequence["n_images"],
            "miou": by_sequence["miou"]["estimate"],
            "ci_low": by_sequence["miou"]["ci_low"],
            "ci_high": by_sequence["miou"]["ci_high"],
        }

        if list(val_row) != val_fields:
            raise ValueError(
                f"Validation log fields do not match: expected {val_fields}, got {list(val_row)}"
            )

        append_val_log(log_path=val_log_path, row=val_row)
        logger.info("Appended validation look to %s", val_log_path)

    ci_level = (1 - ALPHA) * 100

    logger.info(
        "Sequence mIoU: %.4f (%.0f%% CI: %.4f–%.4f)",
        by_sequence["miou"]["estimate"],
        ci_level,
        by_sequence["miou"]["ci_low"],
        by_sequence["miou"]["ci_high"],
    )
    logger.info(
        "Video mIoU: %.4f (%.0f%% CI: %.4f–%.4f)",
        by_video["miou"]["estimate"],
        ci_level,
        by_video["miou"]["ci_low"],
        by_video["miou"]["ci_high"],
    )

    # Save per-image confusion matrices for later paired comparisons
    local_dir.mkdir(parents=True, exist_ok=True)
    np.savez(conf_path, stems=np.asarray(stems), conf=conf)
    logger.info("Saved per-image confusion matrices: %s", conf_path)

    summary = {
        "split": args.split,
        "checkpoint": checkpoint_record,
        "run_name": run_name,
        "epoch": meta["epoch"],
        "timestamp_utc": timestamp_utc,
        "device": str(device),
        "train_provenance": train_provenance,
        "eval_provenance": eval_provenance,
        "train_torch_version": meta["torch_version"],
        "eval_torch_version": str(torch.__version__),
        "scoring": (
            "Original resolution, pooled counts, argmax at 384x768 "
            "followed by Pillow NEAREST upsampling, fp32."
        ),
        "tune_metrics_at_selection": meta["metrics"],
        "by_sequence": by_sequence,
        "by_video": by_video,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    logger.info("Saved evaluation summary: %s", out_path)
    logger.info("Evaluation complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
