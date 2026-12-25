import json
import sys

import numpy as np
from PIL import Image
from tqdm import tqdm

from seaseg.data.lars import build_image_table
from seaseg.data.transforms import resize_pair
from seaseg.data.verify import check_mask_values, load_data_config
from seaseg.paths import resolve_path
from seaseg.utils.provenance import get_git_provenance


def main() -> int:
    """Build train/val resized caches, verify cached masks and dimensions.
    In: configs/data.yaml
    Out: cache/<split>/images/<stem>.png,
         cache/<split>/masks/<stem>.png,
         cache/<split>/cache_info.json
    """
    config = load_data_config(resolve_path("configs/data.yaml"))

    cache_root = resolve_path(config["cache"]["root"])
    splits = config["cache"]["splits"]
    size = tuple(config["cache"]["size"])

    # Get train and val image tables
    image_tables = {split: build_image_table(config, split) for split in splits}

    # Allowed categorical mask values
    allowed_values = set(config["lars"]["mask_values"].values())

    # Record the preprocessing configuration
    provenance = get_git_provenance()

    # Fields that determine cache validity
    cache_spec = {
        "size": list(size),
        "image_interpolation": "BILINEAR",
        "mask_interpolation": "NEAREST",
        "image_format": "PNG",
        "mask_format": "PNG",
    }

    # Full metadata, including provenance
    cache_info = {
        **cache_spec,
        "git": provenance,
    }

    total_bytes = 0
    failed = False

    for split, images in image_tables.items():
        # Set up output directories
        split_dir = cache_root / split
        image_dir = split_dir / "images"
        mask_dir = split_dir / "masks"

        image_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        info_path = split_dir / "cache_info.json"

        # Check existing cache metadata
        if info_path.exists():
            try:
                existing_info = json.loads(info_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                print(
                    f"Cannot read cache metadata for {split}: {exc}",
                    file=sys.stderr,
                )
                return 1

            if any(existing_info.get(key) != value for key, value in cache_spec.items()):
                print(
                    f"Cache specification mismatch for {split}. "
                    "Delete the existing cache before regenerating.",
                    file=sys.stderr,
                )
                return 1

        else:
            # Do not adopt an existing cache without knowing its provenance
            existing_files = list(split_dir.rglob("*.png"))

            if existing_files:
                print(
                    f"Cache files exist for {split}, but cache_info.json "
                    "is missing. Delete the existing cache first.",
                    file=sys.stderr,
                )
                return 1

            # Write metadata before processing so interrupted runs can resume
            temp_info = split_dir / ".cache_info.tmp"
            temp_info.write_text(
                json.dumps(cache_info, indent=2) + "\n",
                encoding="utf-8",
            )
            temp_info.replace(info_path)

        # Resize every labeled pair
        for _, row in tqdm(
            images.iterrows(),
            total=len(images),
            desc=f"Resizing {split}",
        ):
            stem = row["stem"]

            image_path = resolve_path(row["image_path"])
            mask_path = resolve_path(row["mask_path"])

            out_image = image_dir / f"{stem}.png"
            out_mask = mask_dir / f"{stem}.png"

            # Skip pairs that are already completely cached
            if out_image.exists() and out_mask.exists():
                continue

            # Open original image and mask
            with Image.open(image_path) as img:
                image = np.asarray(img.convert("RGB"))

            with Image.open(mask_path) as msk:
                mask = np.asarray(msk)

            # Resize image and mask together
            resized_image, resized_mask = resize_pair(
                image,
                mask,
                size=size,
            )

            # Save image atomically
            temp_image = image_dir / f".{stem}.tmp"
            Image.fromarray(resized_image).save(
                temp_image,
                format="PNG",
            )
            temp_image.replace(out_image)

            # Save mask atomically
            temp_mask = mask_dir / f".{stem}.tmp"
            Image.fromarray(resized_mask).save(
                temp_mask,
                format="PNG",
            )
            temp_mask.replace(out_mask)

        # Verify the completed cache
        cached_images = sorted(image_dir.glob("*.png"))
        cached_masks = sorted(mask_dir.glob("*.png"))

        print(f"\nVerifying {split} cache...")

        # Check dimensions and fully decode every cached file
        for path in cached_images + cached_masks:
            try:
                with Image.open(path) as img:
                    img.load()

                    if img.size != (size[1], size[0]):
                        print(
                            f"Incorrect dimensions: {path} has {img.size}, expected {(size[1], size[0])}",
                            file=sys.stderr,
                        )
                        failed = True

            except (OSError, ValueError) as exc:
                print(
                    f"Cannot decode cached file {path}: {exc}",
                    file=sys.stderr,
                )
                failed = True

        # Check categorical mask values
        unexpected = check_mask_values(
            cached_masks,
            allowed_values,
        )

        if unexpected:
            for filename, values in unexpected.items():
                print(
                    f"Unexpected mask values in {filename}: {values}",
                    file=sys.stderr,
                )
            failed = True

        # Check cached stems against the original image table
        expected_stems = set(images["stem"])
        image_stems = {p.stem for p in cached_images}
        mask_stems = {p.stem for p in cached_masks}

        if image_stems != expected_stems:
            print(
                f"Image stem mismatch in {split}: "
                f"{len(expected_stems - image_stems)} missing, "
                f"{len(image_stems - expected_stems)} unexpected.",
                file=sys.stderr,
            )
            failed = True

        if mask_stems != expected_stems:
            print(
                f"Mask stem mismatch in {split}: "
                f"{len(expected_stems - mask_stems)} missing, "
                f"{len(mask_stems - expected_stems)} unexpected.",
                file=sys.stderr,
            )
            failed = True

        # Count files and disk usage
        split_bytes = sum(path.stat().st_size for path in split_dir.rglob("*") if path.is_file())

        total_bytes += split_bytes

        print(
            f"{split}: {len(cached_images)} images, "
            f"{len(cached_masks)} masks, "
            f"{split_bytes / (1024**3):.2f} GB"
        )

    print("\nCache summary")
    print("-" * 40)
    print(f"Total disk usage: {total_bytes / (1024**3):.2f} GB")

    if failed:
        print("Cache verification FAILED.", file=sys.stderr)
        return 1

    print("Cache verification PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
