import json
import re
from pathlib import Path

import pandas as pd

from seaseg.paths import resolve_path


def load_image_attributes(json_path: Path) -> pd.DataFrame:
    """Flattens nested labels dict into one row per image
    In: path to <split>/image_annotations.json
    Out: image_attributes, N rows (one per image),
                            columns: stem, scene_type, lighting, reflections, waves,
                            + 8 boolean columns for the special flags
    """

    json_path = resolve_path(json_path)

    with json_path.open("r") as file:
        data = json.load(file)

    annotations = data["annotations"]

    image_attributes = pd.json_normalize(annotations)

    # Extract image stem from filename
    image_attributes["stem"] = image_attributes["file_name"].apply(lambda name: Path(name).stem)

    # Remove columns we don't need
    image_attributes = image_attributes.drop(columns=["id", "file_name"])

    # Remove the "labels." and "labels.special." prefixes
    image_attributes.columns = image_attributes.columns.str.replace(
        "labels.special.", "", regex=False
    ).str.replace("labels.", "", regex=False)

    return image_attributes


def load_panoptic_segments(json_path: Path) -> pd.DataFrame:
    """Joins segments to their image's size and their category's name
    In: path to <split>/panoptic_annotations.json
    Out: segment_attributes, S rows (one per segment),
                            columns: stem, category_id, category_name, is_thing,
                            area, bbox_w, bbox_h, image_w, image_h
    """

    json_path = resolve_path(json_path)

    with json_path.open("r") as file:
        data = json.load(file)

    # Extract tables from JSON
    annotations = data["annotations"]
    images = data["images"]
    categories = data["categories"]

    # Extract annotations data: one row per segment
    segment_attributes = pd.json_normalize(
        annotations, record_path="segments_info", meta=["image_id", "file_name"]
    )

    # Extract images data
    image_attributes = pd.json_normalize(images)

    image_attributes["stem"] = image_attributes["file_name"].apply(lambda name: Path(name).stem)

    image_attributes = image_attributes.rename(
        columns={"id": "image_id", "width": "image_w", "height": "image_h"}
    )

    image_attributes = image_attributes[["image_id", "stem", "image_w", "image_h"]]

    # Extract category data
    category_attributes = pd.json_normalize(categories)

    category_attributes = category_attributes.rename(
        columns={"id": "category_id", "name": "category_name", "isthing": "is_thing"}
    )

    category_attributes["is_thing"] = category_attributes["is_thing"].astype(bool)

    # Save original segment count
    n_segments = len(segment_attributes)

    # Merge segments with image information
    segment_attributes = pd.merge(
        segment_attributes, image_attributes, on="image_id", how="left", validate="many_to_one"
    )

    if len(segment_attributes) != n_segments:
        raise ValueError("Image merge changed the number of segments")

    if segment_attributes["image_w"].isna().any():
        raise ValueError("Some segments have no matching image")

    # Merge segments with category information
    segment_attributes = pd.merge(
        segment_attributes, category_attributes, on="category_id", how="left", validate="many_to_one"
    )

    if len(segment_attributes) != n_segments:
        raise ValueError("Category merge changed the number of segments")

    if segment_attributes["category_name"].isna().any():
        raise ValueError("Some segments have no matching category")

    # Extract bbox width and height
    segment_attributes["bbox_w"] = segment_attributes["bbox"].str[2]
    segment_attributes["bbox_h"] = segment_attributes["bbox"].str[3]

    # Keep only requested columns
    segment_attributes = segment_attributes[
        ["stem", "category_id", "category_name", "is_thing", "area", "bbox_w", "bbox_h", "image_w", "image_h"]
    ]

    return segment_attributes


def sequence_id(stem: str) -> str:
    """Grouping key for cluster bootstrap and for any train/tune split
    In: stem (str)
    Out: which clip the frame belongs to
    """

    # If stem has no frame number, return stem unchanged
    return re.sub(r"_\d+$", "", stem)


def source_name(stem: str) -> str:
    """Extracts the original dataset name from an image stem
    In: stem, e.g. "yt028_01_00030"
    Out: "yt" (the leading run of letters)
    """

    match = re.match(r"[A-Za-z]+", stem)

    if match is None:
        raise ValueError("stem must begin with at least one letter")

    return match.group()
