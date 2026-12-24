import numpy as np
import pytest
import torch

from seaseg.data.transforms import (
    hflip_pair,
    normalize,
    resize_pair,
)


def _make_pair(h, w):
    """Create a seeded random image and mask pair"""
    rng = np.random.default_rng(0)

    image = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    mask = rng.choice([0, 1, 2, 255], size=(h, w)).astype(np.uint8)

    return image, mask


def test_resize_pair_output_shapes_non_square():
    """Assert resized pair correctly resizes"""
    image, mask = _make_pair(100, 200)

    resized_image, resized_mask = resize_pair(image, mask, (384, 768))

    assert resized_image.shape == (384, 768, 3)
    assert resized_mask.shape == (384, 768)


def test_resize_pair_keeps_uint8():
    """Assert both outputs are np.uint8"""
    image, mask = _make_pair(100, 200)

    resized_image, resized_mask = resize_pair(image, mask, (384, 768))

    assert resized_image.dtype == np.uint8
    assert resized_mask.dtype == np.uint8


def test_resize_pair_mask_values_stay_valid():
    """Assert mask values still 0, 1, 2, or 255"""
    image, mask = _make_pair(100, 200)

    _, resized_mask = resize_pair(image, mask, (384, 768))

    valid_labels = {0, 1, 2, 255}
    output_labels = set(np.unique(resized_mask))

    assert output_labels.issubset(valid_labels)


def test_resize_pair_mask_boundary_creates_no_new_label():
    """Assert mask resize creates no new labels"""
    image = np.zeros((4, 6, 3), dtype=np.uint8)

    mask = np.zeros((4, 6), dtype=np.uint8)
    mask[:, 3:] = 2

    _, resized_mask = resize_pair(image, mask, (7, 11))

    assert 1 not in np.unique(resized_mask)
    assert set(np.unique(resized_mask)).issubset({0, 2})


def test_resize_pair_constant_mask_unchanged():
    """Assert constant mask remains unchanged"""
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    mask = np.ones((10, 20), dtype=np.uint8)

    _, resized_mask = resize_pair(image, mask, (7, 11))

    assert np.all(resized_mask == 1)


@pytest.mark.parametrize(
    ("image", "mask", "error"),
    [
        (
            np.zeros((10, 20), dtype=np.uint8),
            np.zeros((10, 20), dtype=np.uint8),
            ValueError,
        ),
        (
            np.zeros((10, 20, 3), dtype=np.float32),
            np.zeros((10, 20), dtype=np.uint8),
            TypeError,
        ),
        (
            np.zeros((10, 20, 3), dtype=np.uint8),
            np.zeros((10, 20, 1), dtype=np.uint8),
            ValueError,
        ),
        (
            np.zeros((10, 20, 3), dtype=np.uint8),
            np.zeros((10, 21), dtype=np.uint8),
            ValueError,
        ),
    ],
)
def test_resize_pair_rejects_bad_inputs(image, mask, error):
    """Assert wrong image dimensions, wrong image dtype,
    wrong mask dimensions, and image/mask mismatch raise errors"""
    with pytest.raises(error):
        resize_pair(image, mask, (384, 768))


def test_hflip_pair_reverses_width():
    """Assert only width is reversed"""
    image = np.zeros((2, 3, 3), dtype=np.uint8)

    mask = np.array(
        [
            [0, 1, 2],
            [255, 0, 1],
        ],
        dtype=np.uint8,
    )

    _, flipped_mask = hflip_pair(image, mask)

    expected_mask = np.array(
        [
            [2, 1, 0],
            [1, 0, 255],
        ],
        dtype=np.uint8,
    )

    assert np.array_equal(flipped_mask, expected_mask)


def test_hflip_pair_flips_image_and_mask_together():
    """Assert flip occurs for both image and mask"""
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    mask = np.zeros((2, 3), dtype=np.uint8)

    # Mark column 0 in both image and mask
    image[:, 0, 0] = 255
    mask[:, 0] = 2

    flipped_image, flipped_mask = hflip_pair(image, mask)

    # Both markers should now be in the last column
    assert np.all(flipped_image[:, -1, 0] == 255)
    assert np.all(flipped_mask[:, -1] == 2)

    # They should not remain in the original column
    assert np.all(flipped_image[:, 0, 0] == 0)
    assert np.all(flipped_mask[:, 0] == 0)


def test_hflip_pair_output_is_contiguous():
    """Assert both outputs are C-contiguous"""
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    mask = np.zeros((10, 20), dtype=np.uint8)

    flipped_image, flipped_mask = hflip_pair(image, mask)

    assert flipped_image.flags["C_CONTIGUOUS"]
    assert flipped_mask.flags["C_CONTIGUOUS"]

    # PyTorch should accept both outputs
    image_tensor = torch.from_numpy(flipped_image)
    mask_tensor = torch.from_numpy(flipped_mask)

    assert image_tensor.shape == (10, 20, 3)
    assert mask_tensor.shape == (10, 20)


def test_hflip_pair_does_not_modify_input():
    """Assert arrays still equal after hflip"""
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    mask = np.zeros((10, 20), dtype=np.uint8)

    image[:, 0, 0] = 255
    mask[:, 0] = 2

    original_image = image.copy()
    original_mask = mask.copy()

    hflip_pair(image, mask)

    assert np.array_equal(image, original_image)
    assert np.array_equal(mask, original_mask)


def test_normalize_shape_and_dtype():
    """Assert correct output shapes"""
    image = np.zeros((2, 3, 3), dtype=np.uint8)

    tensor = normalize(image)

    assert tensor.shape == (3, 2, 3)
    assert tensor.dtype == torch.float32


def test_normalize_hand_worked_values():
    """Assert normalize works with these example values"""
    image = np.zeros((1, 2, 3), dtype=np.uint8)

    # First pixel: pure red
    image[0, 0] = [255, 0, 0]

    # Second pixel: all-zero pixel
    image[0, 1] = [0, 0, 0]

    tensor = normalize(image)

    expected_red = torch.tensor(
        [2.2489, -2.0357, -1.8044],
        dtype=torch.float32,
    )

    expected_zero = torch.tensor(
        [-2.1179, -2.0357, -1.8044],
        dtype=torch.float32,
    )

    assert torch.allclose(
        tensor[:, 0, 0],
        expected_red,
        atol=1e-4,
    )

    assert torch.allclose(
        tensor[:, 0, 1],
        expected_zero,
        atol=1e-4,
    )


def test_normalize_applies_mean_per_channel():
    """Assert each channel uses its correct ImageNet mean and std"""
    image = np.zeros((2, 3, 3), dtype=np.uint8)

    # Different pixel values for each channel and spatial position
    image[0, 0] = [100, 150, 200]
    image[0, 1] = [50, 100, 150]
    image[0, 2] = [200, 50, 100]
    image[1, 0] = [150, 200, 50]
    image[1, 1] = [75, 125, 175]
    image[1, 2] = [225, 175, 25]

    tensor = normalize(image)

    # Hand-calculated expected values for pixel [100, 150, 200]
    expected = [-0.4054, 0.5903, 1.6814]

    for c in range(3):
        assert tensor[c, 0, 0].item() == pytest.approx(
            expected[c],
            abs=1e-4,
        )


@pytest.mark.parametrize(
    ("image", "error"),
    [
        (
            np.zeros((10, 20, 3), dtype=np.float32),
            TypeError,
        ),
        (
            np.zeros((10, 20), dtype=np.uint8),
            ValueError,
        ),
    ],
)
def test_normalize_rejects_bad_inputs(image, error):
    """Assert float image, no channel axis raise errors"""
    with pytest.raises(error):
        normalize(image)


def test_resize_flip_normalize_pipeline_shapes():
    """Assert resize, flip, normalize all work as pipeline"""
    image, mask = _make_pair(100, 200)

    resized_image, resized_mask = resize_pair(image, mask, (384, 768))

    flipped_image, flipped_mask = hflip_pair(
        resized_image,
        resized_mask,
    )

    tensor = normalize(flipped_image)

    assert tensor.shape == (3, 384, 768)
    assert tensor.dtype == torch.float32
    assert flipped_mask.shape == (384, 768)
    assert flipped_mask.dtype == np.uint8
    assert set(np.unique(flipped_mask)).issubset({0, 1, 2, 255})
