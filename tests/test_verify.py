from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from seaseg.data.verify import (
    check_mask_format,
    check_mask_values,
    check_pairs,
    read_image_list,
)


def save_mask(path: Path, array: np.ndarray) -> None:
    """Saves a NumPy mask array as a PNG."""
    Image.fromarray(array).save(path)


def test_read_image_list(tmp_path):
    """Test that stems are cleaned and returned in order"""

    list_path = tmp_path / "image_list.txt"

    list_path.write_text("image_a\n\n  image_b  \nimage_c\n")

    result = read_image_list(list_path)

    assert result == ["image_a", "image_b", "image_c"]


def test_read_image_list_raises_on_duplicate(tmp_path):
    """Test that duplicate stems raises Value Error"""

    list_path = tmp_path / "image_list.txt"

    list_path.write_text("image_a\nimage_b\nimage_a\n")

    with pytest.raises(ValueError):
        read_image_list(list_path)


def test_check_pairs_finds_missing_mask(tmp_path):
    """Test that check_pairs finds missing masks"""

    images_dir = tmp_path / "images"
    masks_dir = tmp_path / "masks"

    images_dir.mkdir()
    masks_dir.mkdir()

    # Create images
    (images_dir / "a.jpg").touch()
    (images_dir / "b.jpg").touch()

    # Only create mask for a
    (masks_dir / "a.png").touch()

    result = check_pairs(["a", "b"], images_dir, masks_dir, ".jpg", ".png")

    assert result == {"missing_images": [], "missing_masks": ["b"]}


def test_check_pairs_skips_masks_when_none(tmp_path):
    """Test that check_pairs skips masks when masks_dir None"""

    images_dir = tmp_path / "images"
    images_dir.mkdir()

    (images_dir / "a.jpg").touch()
    (images_dir / "b.jpg").touch()

    result = check_pairs(["a", "b"], images_dir, None, ".jpg", ".png")

    assert result == {"missing_images": [], "missing_masks": []}


def test_check_mask_values_flags_bad_value(tmp_path):
    """Test that check_mask_values flags bad values"""

    mask_path = tmp_path / "bad.png"

    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[0, 0] = 3

    save_mask(mask_path, mask)

    allowed = {0, 1, 2, 255}

    result = check_mask_values([mask_path], allowed)

    assert result == {"bad.png": {3}}


def test_check_mask_values_clean_mask_returns_empty(tmp_path):
    """Test that check_mask_values returns empty for clean mask"""

    mask_path = tmp_path / "clean.png"

    mask = np.array([[0, 1, 2, 255], [1, 2, 255, 0], [2, 255, 0, 1], [255, 0, 1, 2]], dtype=np.uint8)

    save_mask(mask_path, mask)

    allowed = {0, 1, 2, 255}

    result = check_mask_values([mask_path], allowed)

    assert result == {}


def test_check_mask_format_flags_rgb(tmp_path):
    """Test that check_mask_format flags H x W x 3 RGB array"""

    mask_path = tmp_path / "rgb.png"

    # Create an H x W x 3 RGB array
    mask = np.zeros((4, 4, 3), dtype=np.uint8)

    save_mask(mask_path, mask)

    result = check_mask_format([mask_path])

    assert "rgb.png" in result
    assert "2-D" in result["rgb.png"]
