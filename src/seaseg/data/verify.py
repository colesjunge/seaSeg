from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from seaseg.paths import resolve_path


def load_data_config(config_path: Path) -> dict:
    """Read data config and produce nested dict
    In: config_path, path to configs/data.yaml
    Out: config_dict, nested dict from YAML
    """

    config_path = resolve_path(config_path)

    with config_path.open("r") as file:
        config_dict = yaml.safe_load(file)

    if config_dict is None:
        raise ValueError(f"Configuration file is empty: {config_path}")

    if not isinstance(config_dict, dict):
        raise ValueError(f"Expected a YAML dictionary: {config_path}")

    return config_dict


def read_image_list(list_path: Path) -> list[str]:
    """Reads list of images for a split
    In: list_path, path to <split>/image_list.txt
    Out: stems, N file stems (e.g. "yt028_01_00030")
    """

    list_path = resolve_path(list_path)

    with list_path.open("r") as file:
        stems = [line.strip() for line in file if line.strip()]

    # Catch duplicate stems
    counts = Counter(stems)
    duplicates = [stem for stem, count in counts.items() if count > 1]

    if duplicates:
        raise ValueError(f"Duplicate image stems found: {duplicates}")

    return stems


def check_pairs(
    stems: list[str], images_dir: Path, masks_dir: Path | None, image_ext: str, mask_ext: str
) -> dict[str, list[str]]:
    """Lists every stem that is missing its image or its mask
    In: stems, N file stems;
        images_dir, path to image directory;
        masks_dir, path to mask directory;
        image_ext, extension for image path;
        mask_ext, extension for mask path
    Out: missing_pairs, {"missing_images": [...], "missing_masks": [...]}
    """

    images_dir = resolve_path(images_dir)

    if masks_dir is not None:
        masks_dir = resolve_path(masks_dir)

    missing_images = []
    missing_masks = []

    for stem in stems:
        image_path = images_dir / f"{stem}{image_ext}"

        if not image_path.is_file():
            missing_images.append(stem)

        # Check if masks_dir not None (only occurs for test split)
        if masks_dir is not None:
            mask_path = masks_dir / f"{stem}{mask_ext}"

            if not mask_path.is_file():
                missing_masks.append(stem)

    return {"missing_images": missing_images, "missing_masks": missing_masks}


def check_mask_values(mask_paths: list[Path], allowed: set[int]) -> dict[str, set[int]]:
    """Finds any mask containing a pixel value outside the allowed set
    In: mask_paths, list of M mask paths;
        allowed, {0, 1, 2, 255} (refer to obstacle, water, sky, ignore respectively)
    Out: invalid_masks, {filename: unexpected values, ...}
    """
    invalid_masks = {}

    for mask_path in mask_paths:
        mask_path = resolve_path(mask_path)

        with Image.open(mask_path) as img:
            mask = np.array(img)

        # Find unique pixel values
        pixel_values = set(np.unique(mask).tolist())

        # Find values outside the allowed set
        unexpected = pixel_values - allowed

        if unexpected:
            invalid_masks[mask_path.name] = unexpected

    return invalid_masks


def check_mask_format(mask_paths: list[Path]) -> dict[str, str]:
    """Checks whether masks have the expected format.
    In: mask_paths, list of M mask paths
    Out: invalid_masks, {filename: format error, ...}
    """

    invalid_masks = {}

    for mask_path in mask_paths:
        mask_path = resolve_path(mask_path)

        with Image.open(mask_path) as img:
            mask = np.array(img)

        # Check if mask 2-D
        if mask.ndim != 2:
            invalid_masks[mask_path.name] = f"Expected 2-D mask, got {mask.ndim}-D"

        # Check if mask dtype is uint8
        elif mask.dtype != np.uint8:
            invalid_masks[mask_path.name] = f"Expected uint8, got {mask.dtype}"

    return invalid_masks
