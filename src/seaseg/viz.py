import numpy as np

# RGB colors
PALETTE = np.zeros((256, 3), dtype=np.uint8)

PALETTE[0] = [220, 50, 180]  # Obstacle: magenta
PALETTE[1] = [30, 100, 220]  # Water: blue
PALETTE[2] = [255, 230, 100]  # Sky: pale yellow
PALETTE[255] = [0, 0, 0]  # Ignore: black


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Turns label mask into visible image
    In: mask, HxW uint8 with values {0, 1, 2, 255}
    Out: colored_mask, HxWx3 uint8 RGB (one fixed color per class; ignore = black)
    """

    # Mask checks
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")

    if mask.dtype != np.uint8:
        raise ValueError("mask must have dtype uint8")

    # Create colorized_mask from PALETTE
    colored_mask = PALETTE[mask]

    return colored_mask


def overlay(image: np.ndarray, mask: np.ndarray, alpha: float) -> np.ndarray:
    """Blends the colored mask over the image
    In: image, HxWx3 uint8;
        mask, HxW uint8;
        alpha, within [0,1]
    Out: blended, HxWx3 uint8
    """

    # Image and mask checks
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must have shape HxWx3")

    if image.dtype != np.uint8:
        raise ValueError("image must have dtype uint8")

    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")

    if mask.dtype != np.uint8:
        raise ValueError("mask must have dtype uint8")

    if image.shape[:2] != mask.shape:
        raise ValueError("image and mask must have the same height and width")

    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")

    colored_mask = colorize_mask(mask)

    # Convert to float before arithmetic to avoid uint8 overflow
    image_float = image.astype(float)
    colored_mask_float = colored_mask.astype(float)

    # Alpha blending
    blended = (1 - alpha) * image_float + alpha * colored_mask_float

    # Convert back to uint8
    blended = blended.astype(np.uint8)

    return blended
