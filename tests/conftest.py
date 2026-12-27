from pathlib import Path

import numpy as np
import pytest
from PIL import Image

H, W = 8, 16


def _make_cache(
    root: Path,
    stems: list[str],
    size: tuple[int, int] = (H, W),
) -> tuple[Path, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Create a temporary cache and return the original image/mask pairs"""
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

        # Keep references to the exact arrays written to disk
        expected[stem] = (image, mask)

    return split_dir, expected


@pytest.fixture(scope="module")
def make_cache():
    """Provide the cache factory to tests"""
    return _make_cache
