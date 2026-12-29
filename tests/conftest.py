from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

H, W = 8, 16


def _make_cache(
    root: Path,
    stems: list[str],
    size: tuple[int, int] = (H, W),
) -> tuple[Path, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Create a temporary cache and return the exact image/mask arrays"""
    height, width = size

    split_dir = root
    image_dir = split_dir / "images"
    mask_dir = split_dir / "masks"

    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    expected = {}

    for i, stem in enumerate(stems):
        image = np.zeros((height, width, 3), dtype=np.uint8)

        image[:, : width // 2] = [20 + i, 40, 60]
        image[:, width // 2 :] = [180, 200 + i, 220]
        image[1:3, 2:5] = [255, 0, 0]

        mask = np.zeros((height, width), dtype=np.uint8)
        mask[:, width // 2 :] = 1

        mask[1, 2] = 255
        mask[3, 5] = 255
        mask[6, width - 3] = 255

        Image.fromarray(image, mode="RGB").save(image_dir / f"{stem}.png")
        Image.fromarray(mask, mode="L").save(mask_dir / f"{stem}.png")

        expected[stem] = (image, mask)

    return split_dir, expected


def _write_original_masks(
    root: Path,
    stems: list[str],
    size: tuple[int, int] = (5, 7),
) -> None:
    """Write synthetic original-resolution semantic masks"""
    height, width = size
    mask_dir = root / "semantic_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)

    for i, stem in enumerate(stems):
        mask = np.zeros((height, width), dtype=np.uint8)

        # Give each stem a distinct pattern for ordering/count tests
        mask[:, : width // 2] = 1
        mask[i % height, i % width] = 2
        mask[0, 0] = 255

        Image.fromarray(mask, mode="L").save(mask_dir / f"{stem}.png")


def _write_configs(
    tmp_path: Path,
    make_cache,
    **overrides,
) -> Path:
    """Create a complete temporary experiment and return its config path."""
    train_stems = ["train_a", "train_b", "train_c", "train_d"]
    tune_stems = ["tune_a", "tune_b"]
    val_stems = ["val_a", "val_b"]

    # Training and tune caches share cache/train
    make_cache(
        tmp_path / "cache" / "train",
        train_stems + tune_stems,
        size=(64, 128),
    )

    # Validation has its own cache
    make_cache(
        tmp_path / "cache" / "val",
        val_stems,
        size=(64, 128),
    )

    # Stem lists used by train.main and eval.resolve_split
    train_stems_path = tmp_path / "train_stems.txt"
    tune_stems_path = tmp_path / "tune_stems.txt"

    train_stems_path.write_text("\n".join(train_stems) + "\n")
    tune_stems_path.write_text("\n".join(tune_stems) + "\n")

    data_root = tmp_path / "data"
    images_dir = data_root / "images"
    annotations_dir = data_root / "annotations"

    val_images_dir = images_dir / "val"
    val_images_dir.mkdir(parents=True, exist_ok=True)
    (val_images_dir / "image_list.txt").write_text("\n".join(val_stems) + "\n")

    # Original-resolution masks are separate from the cached training masks
    _write_original_masks(
        annotations_dir / "train",
        tune_stems,
    )
    _write_original_masks(
        annotations_dir / "val",
        val_stems,
    )

    data_config = {
        "data_root": str(data_root),
        "cache": {
            "root": str(tmp_path / "cache"),
        },
        "lars": {
            "images_dir": "images",
            "annotations_dir": "annotations",
            "mask_values": {
                "obstacle": 0,
                "water": 1,
                "sky": 2,
                "ignore": 255,
            },
        },
    }

    data_config_path = tmp_path / "data.yaml"
    data_config_path.write_text(yaml.safe_dump(data_config))

    config = {
        "run_name": "test_run",
        "seed": 0,
        "device": "cpu",
        "data_config": str(data_config_path),
        "data": {
            "train_stems": str(train_stems_path),
            "tune_stems": str(tune_stems_path),
            "num_workers": 0,
            "batch_size": 2,
            "drop_last": True,
        },
        "model": {
            "arch": "deeplabv3plus",
            "encoder": "resnet50",
            "encoder_weights": None,
            "num_classes": 3,
        },
        "loss": {
            "name": "cross_entropy",
            "ignore_index": 255,
        },
        "optim": {
            "name": "adamw",
            "lr": 1.0e-4,
            "weight_decay": 1.0e-4,
        },
        "schedule": {
            "name": "poly",
            "power": 0.9,
        },
        "train": {
            "epochs": 2,
            "amp": False,
            "log_every": 1,
        },
        "selection": {
            "metric": "miou",
            "eval_every": 1,
        },
        "output": {
            "checkpoint_dir": str(tmp_path / "checkpoints"),
            "log_dir": str(tmp_path / "runs"),
        },
    }

    # Flat override names map to their corresponding config locations
    override_paths = {
        "eval_every": ("selection", "eval_every"),
    }

    for key, value in overrides.items():
        if key in override_paths:
            section, config_key = override_paths[key]
            config[section][config_key] = value
        else:
            raise ValueError(f"Unsupported config override: {key}")

    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(yaml.safe_dump(config))

    return config_path


@pytest.fixture(scope="module")
def make_cache():
    """Provide the synthetic cache factory."""
    return _make_cache


@pytest.fixture(scope="module")
def write_configs(make_cache):
    """Provide the complete synthetic experiment factory."""
    return lambda tmp_path, **overrides: _write_configs(
        tmp_path,
        make_cache,
        **overrides,
    )
