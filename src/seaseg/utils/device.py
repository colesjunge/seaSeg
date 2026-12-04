import logging

import torch

logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    """If MPS available return, otherwise CPU; log respective device
    Out: device, torch.device("mps") or torch.device("cpu")
    """
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    logger.info("Using device: %s", device)

    return device
