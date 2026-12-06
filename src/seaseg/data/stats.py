from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from seaseg.paths import resolve_path


def class_pixel_counts(mask_paths: list[Path]) -> dict[int, int]:
    """Counts pixels per label value across a split
    In: mask_paths, M mask PNGs
    Out: pixel_counts, {label: total pixel count} across all masks
        always contains 0, 1, 2, 255 (count may be 0), plus any other value found

    """

    # Initialize each label count
    pixel_counts = {0: 0, 1: 0, 2: 0, 255: 0}

    for mask_path in mask_paths:
        # Open the mask and convert it into a NumPy array
        mask_path = resolve_path(mask_path)
        with Image.open(mask_path) as img:
            mask = np.array(img)

        # Count occurrences of each label
        labels, counts = np.unique(mask, return_counts=True)

        # Add counts to the running totals
        for label, count in zip(labels, counts, strict=True):
            label = int(label)
            count = int(count)

            pixel_counts[label] = pixel_counts.get(label, 0) + count

    return pixel_counts


def image_sizes(image_paths: list[Path]) -> pd.DataFrame:
    """Reads each image's size from its file header without decoding the pixels
    Assumes the input contains at least one image.
    In: image_paths, N image paths
    Out: records, N rows; columns: stem, width, height
    """

    records = []

    for image_path in image_paths:
        # Open the image and extract size from header
        image_path = resolve_path(image_path)

        with Image.open(image_path) as img:
            records.append({"stem": image_path.stem, "width": img.width, "height": img.height})

    return pd.DataFrame(records)
