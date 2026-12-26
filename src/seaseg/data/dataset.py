from pathlib import Path

import numpy as np
import torch
from PIL import Image

from seaseg.data.transforms import hflip_pair, normalize


class LarsDataset(torch.utils.data.Dataset):
    def __init__(self, stems: list[str], split_dir: Path, train: bool):
        """PyTorch Dataset for cached SeaSeg image/mask pairs
        In: stems from configs/splits/*.txt (or the val image list);
            split_dir, 'cache/train' or 'cache/val';
            train, True if split is train
        """

        self.stems = stems
        self.split_dir = Path(split_dir)
        self.train = train

        self.image_dir = self.split_dir / "images"
        self.mask_dir = self.split_dir / "masks"

        # Check that every stem has both cached files.
        missing = []

        for stem in self.stems:
            image_path = self.image_dir / f"{stem}.png"
            mask_path = self.mask_dir / f"{stem}.png"

            if not image_path.is_file():
                missing.append(str(image_path))

            if not mask_path.is_file():
                missing.append(str(mask_path))

        if missing:
            raise FileNotFoundError("Missing cached files:\n" + "\n".join(missing))

    def __len__(self) -> int:
        """Returns the number of samples"""
        return len(self.stems)

    def __getitem__(self, i: int) -> dict:
        """Loads, augments, and transforms one image/mask pair
        In: i, index for pair of image/mask
        out: item, {"image": 3x384x768 float32, "mask": 384x768 int64, "stem": str}
        """

        stem = self.stems[i]

        image_path = self.image_dir / f"{stem}.png"
        mask_path = self.mask_dir / f"{stem}.png"

        # Load cached PNGs as NumPy arrays
        with Image.open(image_path) as img:
            image = np.array(img)
        with Image.open(mask_path) as msk:
            mask = np.array(msk)

        # Random horizontal flip (training only)
        if self.train and torch.rand(1).item() < 0.5:
            image, mask = hflip_pair(image, mask)

        # Normalize image (HWC uint8 to CHW float32 tensor)
        image = normalize(image)

        # Convert mask (HW uint8 -> HW int64 tensor)
        mask = torch.from_numpy(mask.astype(np.int64))

        return {
            "image": image,
            "mask": mask,
            "stem": stem,
        }
