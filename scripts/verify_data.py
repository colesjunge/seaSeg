import sys
from pathlib import Path

from seaseg.data.verify import (
    check_mask_format,
    check_mask_values,
    check_pairs,
    load_data_config,
    read_image_list,
)
from seaseg.paths import PROJECT_ROOT


def main() -> int:
    """Loads the config;
    For each split, checks counts against expected_counts,
    image/mask pairing, and (labeled splits only) mask values and format;
    Prints a summary;
    Run it as `sys.exit(main())`
    Out: 0 if all checks pass, 1 otherwise
    """

    # Load config and variables
    config = load_data_config(Path("configs/data.yaml"))

    data_root = config["data_root"]
    images_dir = config["lars"]["images_dir"]
    annotations_dir = config["lars"]["annotations_dir"]
    image_ext = config["lars"]["image_ext"]
    mask_ext = config["lars"]["mask_ext"]
    splits = config["lars"]["splits"]
    labeled_splits = config["lars"]["labeled_splits"]
    expected_counts = config["lars"]["expected_counts"]

    allowed = {value for value in config["lars"]["mask_values"].values()}

    data_dir = PROJECT_ROOT / data_root

    # Set up summary dict
    summary = {split: {} for split in splits}

    for split in splits:
        # Get paths
        list_path = data_dir / images_dir / split / "image_list.txt"
        split_images_dir = data_dir / images_dir / split / "images"

        # None if split == "test"
        if split not in labeled_splits:
            split_masks_dir = None
        else:
            split_masks_dir = data_dir / annotations_dir / split / "semantic_masks"

        # Get stems
        stems = read_image_list(list_path)

        # Check counts vs expected counts
        expected_count = expected_counts[split]

        summary[split]["expected_count"] = {"expected": expected_count, "found": len(stems)}

        # Check pairs
        invalid_masks_pairs = check_pairs(stems, split_images_dir, split_masks_dir, image_ext, mask_ext)

        # Find invalid mask values and formats if labeled
        if split_masks_dir is not None:
            # Get list of mask paths
            missing_masks = set(invalid_masks_pairs["missing_masks"])

            mask_paths = [
                split_masks_dir / f"{stem}{mask_ext}" for stem in stems if stem not in missing_masks
            ]

            # Check mask values
            invalid_masks_values = check_mask_values(mask_paths, allowed)

            # Check mask formats
            invalid_masks_format = check_mask_format(mask_paths)

        else:
            invalid_masks_values = {}
            invalid_masks_format = {}

        # Add to summary
        summary[split]["invalid_masks_pairs"] = invalid_masks_pairs
        summary[split]["invalid_masks_values"] = invalid_masks_values
        summary[split]["invalid_masks_format"] = invalid_masks_format

    # Print summary
    print("\nDATA VALIDATION SUMMARY")
    print("-" * 85)

    for split in splits:
        results = summary[split]
        counts = results["expected_count"]

        missing_images = len(results["invalid_masks_pairs"]["missing_images"])
        missing_masks = len(results["invalid_masks_pairs"]["missing_masks"])

        if split in labeled_splits:
            bad_values = len(results["invalid_masks_values"])
            bad_format = len(results["invalid_masks_format"])

            print(
                f"{split:<6} {counts['found']}/{counts['expected']:<8} "
                f"missing images {missing_images}, "
                f"missing masks {missing_masks}, "
                f"bad values {bad_values}, "
                f"bad format {bad_format}"
            )

        else:
            print(
                f"{split:<6} {counts['found']}/{counts['expected']:<8} "
                f"missing images {missing_images} (masks skipped)"
            )

    print("-" * 85)

    # Check if checks pass
    for split in splits:
        results = summary[split]

        pairs_failed = any(results["invalid_masks_pairs"].values())
        values_failed = bool(results["invalid_masks_values"])
        format_failed = bool(results["invalid_masks_format"])

        counts = results["expected_count"]
        count_failed = counts["expected"] != counts["found"]

        if any([pairs_failed, values_failed, format_failed, count_failed]):
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
