import json
import math
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from seaseg.data.lars import load_image_attributes, load_panoptic_segments, sequence_id, source_name
from seaseg.data.stats import class_pixel_counts, image_sizes
from seaseg.data.verify import load_data_config, read_image_list
from seaseg.paths import PROJECT_ROOT, resolve_path
from seaseg.viz import PALETTE, overlay


def get_git_provenance() -> dict:
    """Return the current commit and whether the code working tree is dirty"""

    commit_hash = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    git_status = subprocess.run(
        ["git", "status", "--porcelain", "--", ".", ":!results"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    return {"commit": commit_hash, "dirty": bool(git_status.strip())}


def build_image_table(config: dict, split: str) -> pd.DataFrame:
    """Joins image_sizes and load_image_attributes on stem and adds source/sequence columns
    In: config, data config;
        split, "train", "val", or "test"
    Out: images, one row per image: stem, split, source, sequence, width, height, image_path, mask_path
          + all attribute columns
    """

    # Load config variables
    data_root = config["data_root"]
    images_dir = config["lars"]["images_dir"]
    annotations_dir = config["lars"]["annotations_dir"]
    image_ext = config["lars"]["image_ext"]
    mask_ext = config["lars"]["mask_ext"]
    labeled_splits = config["lars"]["labeled_splits"]

    data_dir = resolve_path(data_root)

    # Get official stem list
    list_path = data_dir / images_dir / split / "image_list.txt"
    stems = read_image_list(list_path)

    # Get images/, image_annotations.json, semantic_masks/ paths
    split_images_dir = data_dir / images_dir / split / "images"
    split_image_annotations = data_dir / annotations_dir / split / "image_annotations.json"
    split_masks_dir = data_dir / annotations_dir / split / "semantic_masks"

    # Get image and mask paths
    image_paths = [split_images_dir / f"{stem}{image_ext}" for stem in stems]

    if split in labeled_splits:
        mask_paths = [split_masks_dir / f"{stem}{mask_ext}" for stem in stems]
    else:
        mask_paths = [None] * len(stems)

    # Get sizes and attributes tables
    sizes = image_sizes(image_paths)
    attributes = load_image_attributes(split_image_annotations)

    # Attach paths to their corresponding stems before merging
    sizes["image_path"] = image_paths
    sizes["mask_path"] = mask_paths

    # Merge sizes and attributes on stem to create images
    images = pd.merge(sizes, attributes, on="stem", how="left", validate="one_to_one", indicator=True)

    if len(images) != len(stems):
        raise ValueError("Merge changed the number of images")

    if (images["_merge"] != "both").any():
        raise ValueError("Some images have no matching attributes")

    images = images.drop(columns="_merge")

    # Add split, source, sequence columns
    images["split"] = split
    images["source"] = images["stem"].map(source_name)
    images["sequence"] = images["stem"].map(sequence_id)

    return images


def audit_class_frequencies(images: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Class pixel shares per group, saves CSV and grouped bar chart
    In: images, from build_image_table;
          out_dir, directory for CSV and bar chart
    Out: class_frequencies, rows = group (train, train without MaSTr, val) x label
                      columns: group, label, label_name, count, share_labeled
    """

    # Create three groups
    train = images[images["split"] == "train"]
    train_no_mastr = images[(images["split"] == "train") & (images["source"] != "mastr")]
    val = images[images["split"] == "val"]

    groups = {"train": train, "train_no_mastr": train_no_mastr, "val": val}

    # Label names
    label_names = {0: "obstacle", 1: "water", 2: "sky", 255: "ignore"}

    # Store output rows
    rows = []

    for group_name, group in groups.items():
        # Get pixel counts across all masks in this group
        mask_paths = group["mask_path"].tolist()
        pixel_counts = class_pixel_counts(mask_paths)

        # Calculate total labeled pixels (exclude ignore = 255)
        total_labeled = sum(count for label, count in pixel_counts.items() if label != 255)

        # Calculate share for each label
        for label, count in pixel_counts.items():
            if label == 255:
                share_labeled = float("nan")
            else:
                share_labeled = count / total_labeled

            rows.append(
                {
                    "group": group_name,
                    "label": label,
                    "label_name": label_names.get(label, "unknown"),
                    "count": count,
                    "share_labeled": share_labeled,
                }
            )

    # Convert rows into DataFrame
    class_frequencies = pd.DataFrame(rows)

    # Save CSV
    out_dir.mkdir(parents=True, exist_ok=True)
    class_frequencies.to_csv(out_dir / "class_frequencies.csv", index=False)

    # Reshape so rows = groups and columns = labels
    plot_data = class_frequencies[class_frequencies["label"] != 255].pivot(
        index="label_name", columns="group", values="share_labeled"
    )
    plot_data = plot_data.T

    # Convert RGB palette values from 0-255 to 0-1
    class_colors = {"obstacle": PALETTE[0] / 255, "water": PALETTE[1] / 255, "sky": PALETTE[2] / 255}

    # Create grouped bar chart
    ax = plot_data.plot.bar(color=[class_colors[label] for label in plot_data.columns])

    ax.set_xlabel("Dataset group")
    ax.set_ylabel("Share of labeled pixels")
    ax.set_title("Class pixel shares by dataset group")
    ax.legend(title="Class")

    plt.tight_layout()
    plt.savefig(out_dir / "audit_class_frequencies.png", dpi=300)
    plt.close()

    return class_frequencies


def audit_obstacle_sizes(segments: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Saves log-scale histogram of area before vs after approximate resize
    and small-object table (shares below a few pixel-area thresholds, per category)
    area resized = area x (768 / image_w) x (384 / image_h)
    In: segments, panoptic segments (train + val), is_thing rows only;
          out_dir, directory for histogram and table
    Out: obstacle_sizes, one row per thing segment + area_resized
    """

    # Make directory
    out_dir.mkdir(parents=True, exist_ok=True)

    segments = segments.copy()

    # Calculate resized area
    segments["area_resized"] = segments["area"] * (768 / segments["image_w"]) * (384 / segments["image_h"])

    # Thresholds for object size
    thresholds = [16, 64, 256]

    for threshold in thresholds:
        segments[f"below_{threshold}"] = segments["area_resized"] < threshold

    # Create log scale histogram of area before vs after approximate resize
    fig, ax = plt.subplots()

    bins = np.logspace(-1, 6, 50)

    ax.hist(segments["area"], bins=bins, alpha=0.5, label="Original area")

    ax.hist(segments["area_resized"], bins=bins, alpha=0.5, label="Approximate resized area")

    ax.set_xscale("log")
    ax.set_xlabel("Segment area (pixels, log scale)")
    ax.set_ylabel("Number of segments")
    ax.set_title("Obstacle segment areas before and after approximate resize")
    ax.legend()

    plt.tight_layout()
    plt.savefig(out_dir / "audit_obstacle_sizes_histogram.png", dpi=300)
    plt.close(fig)

    # Create aggregation dictionary
    agg_dict = {"area_resized": ["count", "median"]}

    for threshold in thresholds:
        agg_dict[f"below_{threshold}"] = "mean"

    # Aggregate by split and category
    small_objects = segments.groupby(["split", "category_name"]).agg(agg_dict)

    # Flatten MultiIndex columns
    small_objects.columns = ["n", "median_area_resized"] + [
        f"fraction_below_{threshold}" for threshold in thresholds
    ]

    # Calculate overall statistics per split
    all_rows = []

    for split, group in segments.groupby("split"):
        row = {
            "n": len(group),
            "median_area_resized": group["area_resized"].median(),
        }

        for threshold in thresholds:
            row[f"fraction_below_{threshold}"] = group[f"below_{threshold}"].mean()

        all_rows.append(
            pd.DataFrame(
                [row], index=pd.MultiIndex.from_tuples([(split, "all")], names=["split", "category_name"])
            )
        )

    small_objects = pd.concat([small_objects] + all_rows)

    small_objects.to_csv(out_dir / "audit_small_obstacle_sizes.csv")

    return segments


def audit_attributes(images: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Saves CSV and bar chart; shows n and share for each condition in val
    share = n / images in that split
    In: images, from build_image_table;
          out_dir, directory for CSV and bar chart
    Out: attributes, long table; columns: attribute, value, split, n, n_clips, share, reportable
    """

    # Define attribute columns
    categorical_attributes = [
        "scene_type",
        "lighting",
        "reflections",
        "waves",
    ]

    flag_attributes = [
        "extra_dark",
        "extra_bright",
        "glitter",
        "dirty_lens",
        "wakes",
        "rain",
        "fog",
        "plants_debris",
    ]

    rows = []

    # Count categorical attributes
    for attribute in categorical_attributes:
        for split, group in images.groupby("split"):
            counts = group[attribute].value_counts(dropna=False)

            for value, n in counts.items():
                if pd.isna(value):
                    matching_images = group[group[attribute].isna()]
                    value = "unlabeled"
                else:
                    matching_images = group[group[attribute] == value]

                n_clips = matching_images["sequence"].nunique()

                rows.append(
                    {
                        "attribute": attribute,
                        "value": str(value),
                        "split": split,
                        "n": int(n),
                        "n_clips": int(n_clips),
                    }
                )

    # Count boolean flags
    for attribute in flag_attributes:
        for split, group in images.groupby("split"):
            matching_images = group[group[attribute]]

            n = len(matching_images)
            n_clips = matching_images["sequence"].nunique()

            rows.append(
                {
                    "attribute": attribute,
                    "value": "True",
                    "split": split,
                    "n": int(n),
                    "n_clips": int(n_clips),
                }
            )

    # Calculate shares
    attributes = pd.DataFrame(rows)
    split_counts = images.groupby("split").size()
    attributes["share"] = attributes["n"] / attributes["split"].map(split_counts)

    # Add bootstrap eligibility (reportable)
    attributes["reportable"] = (attributes["n"] >= 10) & (attributes["n_clips"] >= 5)

    out_dir.mkdir(parents=True, exist_ok=True)
    attributes.to_csv(out_dir / "audit_attributes.csv", index=False)

    # Create bar chart (val only)
    val_attributes = attributes[attributes["split"] == "val"].copy()

    val_attributes["condition"] = val_attributes["attribute"] + ": " + val_attributes["value"]

    fig, ax = plt.subplots(figsize=(10, 8))

    bars = ax.barh(
        val_attributes["condition"],
        val_attributes["n"],
    )

    ax.bar_label(bars, padding=3)

    ax.set_xlabel("Number of validation images")
    ax.set_ylabel("Attribute condition")
    ax.set_title("Validation image attribute counts")

    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(out_dir / "audit_attributes_val.png", dpi=300)
    plt.close(fig)

    return attributes


def audit_sources_and_sequences(images: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Saves the source table, the aspect-ratio/size table and an images-per-clip histogram
    In: images, from build_image_table;
          out_dir, directory for tables and histogram
    Out: source_table, rows = source, columns per split: n_images, n_clips
    """

    out_dir.mkdir(parents=True, exist_ok=True)

    # Create source table
    source_table = images.groupby(["source", "split"]).agg(
        n_images=("stem", "size"), n_clips=("sequence", "nunique")
    )
    source_table = source_table.unstack("split", fill_value=0)
    source_table.loc["total"] = source_table.sum()

    source_table.to_csv(out_dir / "audit_sources.csv")

    # Create aspect/size table
    size_table = images.groupby(["width", "height", "split"]).size().reset_index(name="n_images")
    size_table["aspect"] = (size_table["width"] / size_table["height"]).round(3)
    size_table["area_keep"] = (768 * 384) / (size_table["width"] * size_table["height"])

    size_table.to_csv(out_dir / "audit_aspect_size.csv", index=False)

    # Create images per clip histogram

    val_images = images[images["split"] == "val"]
    images_per_clip = val_images["sequence"].value_counts()

    fig, ax = plt.subplots()

    bins = np.arange(images_per_clip.min() - 0.5, images_per_clip.max() + 1.5, 1)

    ax.hist(images_per_clip, bins=bins)

    ax.set_xlabel("Number of images per clip")
    ax.set_ylabel("Number of clips")
    ax.set_title("Validation images per sequence")

    plt.tight_layout()
    plt.savefig(out_dir / "audit_images_per_clip.png", dpi=300)
    plt.close(fig)

    return source_table


def save_sample_overlays(images: pd.DataFrame, n: int, seed: int, out_dir: Path) -> pd.DataFrame:
    """Picks a seeded random sample spread across sources and splits, and saves overlay() for each
    In: images, from build_image_table;
          n, sample size;
          seed, fixed seed;
          out_dir, directory for overlay PNGs
    Out: sampled_stems, sampled image rows
    """

    out_dir.mkdir(parents=True, exist_ok=True)

    # Keep only images that have masks (exclude unlabeled test images)
    labeled = images[images["mask_path"].notna()].copy()

    sources = labeled["source"].unique()
    n_sources = len(sources)

    if n_sources == 0:
        raise ValueError("No labeled images available for overlays.")

    if n > len(labeled):
        raise ValueError(f"Requested {n} overlays, but only {len(labeled)} labeled images exist.")

    # Balance overlay source distribution
    k = math.ceil(n / n_sources)

    sampled_groups = []
    for _source, group in labeled.groupby("source"):
        take = min(k, len(group))
        if take > 0:
            sampled_groups.append(group.sample(n=take, random_state=seed))

    sampled = pd.concat(sampled_groups)

    # Top up to exactly n using images not already selected
    remaining = labeled.drop(index=sampled.index)

    if len(sampled) < n:
        top_up = remaining.sample(n=n - len(sampled), random_state=seed)
        sampled = pd.concat([sampled, top_up])

    # Shuffle the final sample so sources are not grouped together
    sampled = sampled.sample(frac=1, random_state=seed).head(n).reset_index(drop=True)

    # Generate and save each overlay
    for row in sampled.itertuples(index=False):
        with Image.open(row.image_path) as img:
            image = np.array(img.convert("RGB"))

        with Image.open(row.mask_path) as mask_file:
            mask = np.array(mask_file, dtype=np.uint8)

        if image.shape[:2] != mask.shape:
            raise ValueError(
                f"Image/mask dimensions differ for {row.stem}: image={image.shape[:2]}, mask={mask.shape}"
            )

        overlay_image = overlay(image, mask, alpha=0.5)

        filename = f"{row.split}_{row.source}_{row.stem}.png"
        Image.fromarray(overlay_image).save(out_dir / filename)

    sampled_stems = sampled[["stem", "split", "source"]]

    return sampled_stems


def main() -> int:
    """Builds the tables, runs each audit, writes results/stage1/summary.json
    Out: 0 if all checks pass, 1 otherwise
    """

    # Get provenance
    provenance = get_git_provenance()
    overlay_seed = 42

    # Load config variables
    config = load_data_config("configs/data.yaml")

    data_root = config["data_root"]
    annotations_dir = config["lars"]["annotations_dir"]
    labeled_splits = config["lars"]["labeled_splits"]
    all_splits = config["lars"]["splits"]

    data_dir = resolve_path(data_root)

    # Load panoptic segments from labeled splits only
    segment_tables = []

    for split in labeled_splits:
        panoptic_annotations_path = data_dir / annotations_dir / split / "panoptic_annotations.json"

        split_segments = load_panoptic_segments(panoptic_annotations_path)
        split_segments["split"] = split
        segment_tables.append(split_segments)

    segments = pd.concat(segment_tables, ignore_index=True)

    # Keep obstacle instances only
    segments = segments[segments["is_thing"]].copy()

    # Build image tables for all splits, including test
    image_tables = []

    for split in all_splits:
        split_images = build_image_table(config, split)
        image_tables.append(split_images)

    images = pd.concat(image_tables, ignore_index=True)

    # Check expected image counts
    image_counts = images.groupby("split").size().to_dict()
    expected_counts = config["lars"]["expected_counts"]

    counts_match = all(image_counts.get(split, 0) == expected for split, expected in expected_counts.items())

    if not counts_match:
        print("Image counts do not match expected counts.")
        print(f"Observed: {image_counts}")
        print(f"Expected: {expected_counts}")
        return 1

    # Create output directories
    out_dir = resolve_path("results/stage1")
    overlay_dir = resolve_path("results/local/stage1_overlays")

    out_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    # Run audits
    class_frequencies = audit_class_frequencies(images, out_dir)
    obstacle_sizes = audit_obstacle_sizes(segments, out_dir)
    attribute_summary = audit_attributes(images, out_dir)
    source_summary = audit_sources_and_sequences(images, out_dir)

    # Remove stale overlays
    for path in overlay_dir.glob("*.png"):
        path.unlink()

    # Generate current overlays
    sampled_images = save_sample_overlays(images, n=20, seed=overlay_seed, out_dir=overlay_dir)

    sampled_images.to_csv(out_dir / "sample_overlays.csv", index=False)

    # Extract validation obstacle segments
    val_segments = obstacle_sizes[obstacle_sizes["split"] == "val"]

    # Extract reportable validation attribute conditions
    val_reportable = attribute_summary[
        (attribute_summary["split"] == "val") & attribute_summary["reportable"]
    ]

    val_reportable_conditions = [
        f"{row['attribute']}: {row['value']}" for _, row in val_reportable.iterrows()
    ]

    # Extract validation clip count from the source table's total row
    val_clips = int(source_summary.loc["total", ("n_clips", "val")])

    # Count obstacle segments by split
    n_thing_segments = {split: int(count) for split, count in obstacle_sizes.groupby("split").size().items()}

    # Build summary
    summary = {
        **provenance,
        "overlay_seed": overlay_seed,
        "image_counts": {split: int(count) for split, count in image_counts.items()},
        "n_thing_segments": n_thing_segments,
        "val_clips": val_clips,
        "val_class_shares": {
            row["label_name"]: float(row["share_labeled"])
            for _, row in class_frequencies[class_frequencies["group"] == "val"].iterrows()
            if pd.notna(row["share_labeled"])
        },
        "val_obstacles_fraction_below_64": float((val_segments["area_resized"] < 64).mean()),
        "val_reportable_conditions": val_reportable_conditions,
    }

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
