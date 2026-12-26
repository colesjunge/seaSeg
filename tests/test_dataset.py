from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from seaseg.data.dataset import LarsDataset
from seaseg.data.transforms import normalize

H, W = 8, 16


def _make_cache(
    tmp_path: Path,
    stems: list[str],
    size: tuple[int, int] = (H, W),
) -> tuple[Path, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Create a temporary cache and return the original image/mask pairs"""
    height, width = size

    split_dir = tmp_path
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


def _mirrored(tensor: torch.Tensor) -> torch.Tensor:
    """Return a horizontal mirror of a tensor."""
    return torch.flip(tensor, dims=[-1])


def test_len(tmp_path):
    """Assert dataset has correct len"""
    stems = ["image_a", "image_b", "image_c"]
    split_dir, _ = _make_cache(tmp_path, stems)

    ds = LarsDataset(stems, split_dir, train=False)

    assert len(ds) == len(stems)


def test_stem_and_order(tmp_path):
    """Assert stems retain order"""
    stems = ["image_c", "image_a", "image_b"]
    split_dir, _ = _make_cache(tmp_path, stems)

    ds = LarsDataset(stems, split_dir, train=False)

    for i, stem in enumerate(stems):
        assert ds[i]["stem"] == stem


def test_image_shape_dtype(tmp_path):
    """Assert images are CHW float32"""
    stems = ["image_a"]
    split_dir, _ = _make_cache(tmp_path, stems)

    ds = LarsDataset(stems, split_dir, train=False)
    image = ds[0]["image"]

    assert image.shape == (3, H, W)
    assert image.dtype == torch.float32


def test_mask_shape_dtype(tmp_path):
    """Assert masks are HW int64"""
    stems = ["image_a"]
    split_dir, _ = _make_cache(tmp_path, stems)

    ds = LarsDataset(stems, split_dir, train=False)
    mask = ds[0]["mask"]

    assert mask.shape == (H, W)
    assert mask.dtype == torch.int64


def test_mask_values_exact(tmp_path):
    """Assert mask values are unchanged when train is false."""
    stems = ["image_a"]
    split_dir, expected = _make_cache(tmp_path, stems)

    ds = LarsDataset(stems, split_dir, train=False)
    actual = ds[0]["mask"]

    _, original_mask = expected["image_a"]
    expected_mask = torch.from_numpy(original_mask.astype(np.int64))

    assert torch.equal(actual, expected_mask)
    assert 255 in actual


def test_image_matches_normalize(tmp_path):
    """Assert image is normalized correctly when train is false."""
    stems = ["image_a"]
    split_dir, expected = _make_cache(tmp_path, stems)

    ds = LarsDataset(stems, split_dir, train=False)
    actual = ds[0]["image"]

    original_image, _ = expected["image_a"]
    expected_image = normalize(original_image)

    assert torch.allclose(actual, expected_image)


def test_eval_deterministic(tmp_path):
    """Assert tune/val scores are deterministic"""
    stems = ["image_a"]
    split_dir, _ = _make_cache(tmp_path, stems)

    ds = LarsDataset(stems, split_dir, train=False)

    first = ds[0]
    second = ds[0]

    assert torch.equal(first["image"], second["image"])
    assert torch.equal(first["mask"], second["mask"])
    assert first["stem"] == second["stem"]


def test_train_flips_both_ways(tmp_path):
    """Assert mask and original both occur
    2 in a million chance a random seed produces one outcome"""
    stems = ["image_a"]
    split_dir, _ = _make_cache(tmp_path, stems)

    train_ds = LarsDataset(stems, split_dir, train=True)
    eval_ds = LarsDataset(stems, split_dir, train=False)

    original_mask = eval_ds[0]["mask"]
    mirrored_mask = _mirrored(original_mask)

    torch.manual_seed(0)

    observed = set()

    for _ in range(20):
        mask = train_ds[0]["mask"]

        if torch.equal(mask, original_mask):
            observed.add("original")
        elif torch.equal(mask, mirrored_mask):
            observed.add("mirrored")
        else:
            pytest.fail("Training mask is neither original nor mirrored.")

    assert observed == {"original", "mirrored"}


def test_flip_keeps_pair_aligned(tmp_path):
    """Assert flips occur for both in image/mask pair"""
    stems = ["image_a"]
    split_dir, _ = _make_cache(tmp_path, stems)

    train_ds = LarsDataset(stems, split_dir, train=True)
    eval_ds = LarsDataset(stems, split_dir, train=False)

    original = eval_ds[0]
    original_image = original["image"]
    original_mask = original["mask"]

    mirrored_image = _mirrored(original_image)
    mirrored_mask = _mirrored(original_mask)

    torch.manual_seed(0)

    for _ in range(20):
        item = train_ds[0]

        image = item["image"]
        mask = item["mask"]

        is_original = torch.equal(image, original_image) and torch.equal(mask, original_mask)

        is_mirrored = torch.equal(image, mirrored_image) and torch.equal(mask, mirrored_mask)

        assert is_original or is_mirrored, "Image and mask received different flip transformations."


def test_train_seeded_reproducible(tmp_path):
    """Assert outcomes reproducible on same seed"""
    stems = ["image_a"]
    split_dir, _ = _make_cache(tmp_path, stems)

    ds = LarsDataset(stems, split_dir, train=True)
    eval_ds = LarsDataset(stems, split_dir, train=False)

    original_mask = eval_ds[0]["mask"]
    mirrored_mask = _mirrored(original_mask)

    def get_outcomes(seed: int) -> list[bool]:
        torch.manual_seed(seed)

        outcomes = []

        for _ in range(20):
            mask = ds[0]["mask"]

            if torch.equal(mask, original_mask):
                outcomes.append(False)
            elif torch.equal(mask, mirrored_mask):
                outcomes.append(True)
            else:
                pytest.fail("Unexpected mask transformation.")

        return outcomes

    first = get_outcomes(42)
    second = get_outcomes(42)

    assert first == second


@pytest.mark.parametrize("missing", ["image", "mask"])
def test_missing_file_raises(tmp_path, missing):
    """Assert FileNotFoundError raises at construction"""
    stems = ["image_a"]
    split_dir, _ = _make_cache(tmp_path, stems)

    missing_dir = split_dir / ("images" if missing == "image" else "masks")

    (missing_dir / "image_a.png").unlink()

    with pytest.raises(FileNotFoundError, match="image_a"):
        LarsDataset(stems, split_dir, train=False)


def test_dataloader_batches(tmp_path):
    """Assert image, mask, stem correct shape/type"""
    stems = ["image_a", "image_b"]
    split_dir, _ = _make_cache(tmp_path, stems)

    ds = LarsDataset(stems, split_dir, train=False)
    loader = DataLoader(ds, batch_size=2)

    batch = next(iter(loader))

    assert batch["image"].shape == (2, 3, H, W)
    assert batch["mask"].shape == (2, H, W)

    assert isinstance(batch["stem"], list)
    assert len(batch["stem"]) == 2
    assert batch["stem"] == stems
