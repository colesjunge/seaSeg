import numpy as np
import pytest

from seaseg.viz import colorize_mask, overlay


def test_colorize_mask():
    """Assert resulting colored mask has correct shapes and palette color"""
    mask = np.array([[0, 1], [2, 255]], dtype=np.uint8)

    result = colorize_mask(mask)

    assert result.shape == (2, 2, 3)
    assert result.dtype == np.uint8

    # Check actual expected RGB values independently of PALETTE
    assert np.array_equal(result[0, 0], [220, 50, 180])  # Obstacle
    assert np.array_equal(result[0, 1], [30, 100, 220])  # Water
    assert np.array_equal(result[1, 0], [255, 230, 100])  # Sky
    assert np.array_equal(result[1, 1], [0, 0, 0])  # Ignore


def test_overlay_alpha_zero_returns_original_image():
    """Assert alpha of 0 produces original image"""

    image = np.full((2, 2, 3), 100, dtype=np.uint8)
    mask = np.array([[0, 1], [2, 255]], dtype=np.uint8)

    result = overlay(image, mask, alpha=0)

    assert np.array_equal(result, image)


def test_overlay_alpha_half_returns_colored_mask_including_ignore():
    """Assert alpha of .5 produces colored mask including ignore"""

    image = np.full((2, 2, 3), 100, dtype=np.uint8)
    mask = np.array([[0, 1], [2, 255]], dtype=np.uint8)

    result = overlay(image, mask, alpha=0.5)

    expected = np.array(
        [
            [[160, 75, 140], [65, 100, 160]],
            [[177, 165, 100], [50, 50, 50]],
        ],
        dtype=np.uint8,
    )

    assert np.array_equal(result, expected)


def test_overlay_alpha_one_returns_colored_mask_including_ignore():
    """Assert alpha of 1 produces colored mask including ignore"""

    image = np.full((2, 2, 3), 100, dtype=np.uint8)
    mask = np.array([[0, 1], [2, 255]], dtype=np.uint8)

    result = overlay(image, mask, alpha=1)

    expected = np.array(
        [
            [[220, 50, 180], [30, 100, 220]],
            [[255, 230, 100], [0, 0, 0]],
        ],
        dtype=np.uint8,
    )

    assert np.array_equal(result, expected)


def test_overlay_mismatched_shapes_raises_value_error():
    """Assert overlay with mismatched shapes raise value error"""

    image = np.zeros((2, 3, 3), dtype=np.uint8)
    mask = np.zeros((3, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        overlay(image, mask, alpha=0.5)


def test_overlay_does_not_overflow():
    """Assert overlay does not overflow"""

    image = np.full((2, 2, 3), 200, dtype=np.uint8)
    mask = np.ones((2, 2), dtype=np.uint8)  # Water = [30, 100, 220]

    result = overlay(image, mask, alpha=0.5)

    # Hand-calculated expected blend:
    # R = (200 + 30) / 2 = 115
    # G = (200 + 100) / 2 = 150
    # B = (200 + 220) / 2 = 210
    expected_pixel = np.array([115, 150, 210], dtype=np.uint8)

    assert result.dtype == np.uint8
    assert np.array_equal(result[0, 0], expected_pixel)
    assert np.all(result == expected_pixel)
