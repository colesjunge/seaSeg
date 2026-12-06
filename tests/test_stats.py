import numpy as np
from PIL import Image

from seaseg.data.stats import class_pixel_counts, image_sizes


def test_class_pixel_counts_sums_across_masks(tmp_path):
    """Assert pixel counts accumulate across multiple masks"""

    # Create two synthetic masks
    mask1 = np.array([[0, 1], [1, 255]], dtype=np.uint8)

    mask2 = np.array([[2, 2], [1, 0]], dtype=np.uint8)

    # Save masks as PNG files
    path1 = tmp_path / "mask1.png"
    path2 = tmp_path / "mask2.png"

    Image.fromarray(mask1).save(path1)
    Image.fromarray(mask2).save(path2)

    # Run function
    result = class_pixel_counts([path1, path2])

    # Check exact pixel counts
    assert result == {0: 2, 1: 3, 2: 2, 255: 1}

    # Check total number of pixels
    assert sum(result.values()) == 8


def test_class_pixel_counts_reports_unexpected_value(tmp_path):
    """Assert unexpected labels counted, while expected labels remain"""

    mask = np.array([[0, 1], [7, 255]], dtype=np.uint8)

    # Save synthetic mask
    path = tmp_path / "mask.png"
    Image.fromarray(mask).save(path)

    # Run function
    result = class_pixel_counts([path])

    # Check all expected and unexpected labels
    assert result == {0: 1, 1: 1, 2: 0, 255: 1, 7: 1}


def test_image_sizes_reads_width_height(tmp_path):
    """Assert image sizes report correct width and height"""

    # Create two synthetic RGB images
    image1 = np.zeros((100, 200, 3), dtype=np.uint8)
    image2 = np.zeros((50, 80, 3), dtype=np.uint8)

    # Save as JPEG files
    path1 = tmp_path / "drone_001.jpg"
    path2 = tmp_path / "drone_002.jpg"

    Image.fromarray(image1).save(path1)
    Image.fromarray(image2).save(path2)

    # Run function
    result = image_sizes([path1, path2])

    # Check number of rows
    assert len(result) == 2

    # Check exact columns and order
    assert result.columns.tolist() == ["stem", "width", "height"]

    # Check image stems
    assert result["stem"].tolist() == ["drone_001", "drone_002"]

    # Check dimensions (width, height)
    assert result.loc[0, "width"] == 200
    assert result.loc[0, "height"] == 100

    assert result.loc[1, "width"] == 80
    assert result.loc[1, "height"] == 50
