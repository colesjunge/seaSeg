import numpy as np
import torch
from PIL import Image

# ImageNet train-set statistics
# These give the normalization torchvision's pretrained ResNet expects
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def resize_pair(
    image: np.ndarray, mask: np.ndarray, size: tuple[int, int] = (384, 768)
) -> tuple[np.ndarray, np.ndarray]:
    """Stretches image (using bilinear/area) and mask (nearest neighbor) to desired size
    In: image HxWx3 uint8;
        mask HxW uint8,
        size = (384, 768) as (H, W)
    Out: resized_image (size[0]xsize[1]x3) uint8;
        resized_mask (size[0]xsize[1]) uint8
    """

    # Validate image
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have shape HxWx3")

    if image.dtype != np.uint8:
        raise TypeError("Image must have dtype uint8")

    # Validate mask
    if mask.ndim != 2:
        raise ValueError("Mask must have shape HxW")

    if mask.dtype != np.uint8:
        raise TypeError("Mask must have dtype uint8")

    # Check matching dimensions
    if image.shape[:2] != mask.shape:
        raise ValueError("Image and mask must have matching HxW dimensions")

    img = Image.fromarray(image)
    msk = Image.fromarray(mask)

    # Flip size to be compatible
    size_wh = size[::-1]

    # Resize image
    resize_image = np.array(img.resize(size=size_wh, resample=Image.Resampling.BILINEAR))

    # Resize mask
    resize_mask = np.array(msk.resize(size=size_wh, resample=Image.Resampling.NEAREST))

    return (resize_image, resize_mask)


def hflip_pair(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flips image and mask left-right (horizontal)
    In: image HxWx3 uint8;
        mask HxW uint8
    Out: hflip_image, HxW uint8 uint8;
        hflip_mask, HxW uint8 uint8
    """

    # Ensure strides are positive
    hflip_image = np.ascontiguousarray(np.fliplr(image))
    hflip_mask = np.ascontiguousarray(np.fliplr(mask))

    return (hflip_image, hflip_mask)


def normalize(image: np.ndarray) -> torch.Tensor:
    """Scales image to [0, 1], subtracts ImageNet mean, divides by std, reorders HWC to CHW
    In: image HxWx3 uint8;
    Out: transformed_image, 3xHxW float32
    """

    # Validate image
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have shape HxWx3")

    if image.dtype != np.uint8:
        raise TypeError("Image must have dtype uint8")

    # Convert to float and scale to [0, 1]
    scaled_image = image.astype(np.float32) / 255.0

    # Normalize
    normalized_image = (scaled_image - IMAGENET_MEAN) / IMAGENET_STD

    # Reorder HWC to CHW
    reordered_image = np.transpose(normalized_image, (2, 0, 1))

    # Convert to contiguous tensor
    transformed_image = torch.from_numpy(np.ascontiguousarray(reordered_image))

    return transformed_image
