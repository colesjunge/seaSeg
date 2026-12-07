import json
from pathlib import Path

import pytest

from seaseg.data.lars import (
    load_image_attributes,
    load_panoptic_segments,
    sequence_id,
    source_name,
)


# Helper function for synthetic JSON files
def write_json(path: Path, obj: dict) -> None:
    """Convert Python dictionary to JSON file"""
    with path.open("w") as file:
        json.dump(obj, file)


# Helper function for synthetic panoptic data
def make_panoptic_data():
    """Create synthetic panoptic annotations for testing"""

    return {
        "annotations": [
            {
                "image_id": 1,
                "file_name": "a_00001.jpg",
                "segments_info": [
                    {
                        "id": 101,
                        "category_id": 3,
                        "area": 500,
                        "bbox": [10, 20, 30, 40],
                        "iscrowd": 0,
                    },
                    {
                        "id": 102,
                        "category_id": 14,
                        "area": 100,
                        "bbox": [5, 10, 15, 20],
                        "iscrowd": 0,
                    },
                ],
            },
            {
                "image_id": 2,
                "file_name": "b_00002.jpg",
                "segments_info": [
                    {
                        "id": 201,
                        "category_id": 3,
                        "area": 300,
                        "bbox": [20, 30, 40, 50],
                        "iscrowd": 0,
                    },
                ],
            },
        ],
        "images": [
            {
                "id": 1,
                "file_name": "a_00001.jpg",
                "width": 100,
                "height": 50,
            },
            {
                "id": 2,
                "file_name": "b_00002.jpg",
                "width": 200,
                "height": 80,
            },
        ],
        "categories": [
            {
                "id": 3,
                "name": "Water",
                "isthing": 0,
            },
            {
                "id": 14,
                "name": "Buoy",
                "isthing": 1,
            },
        ],
    }


def test_load_image_attributes_flattens_labels(tmp_path):
    """Assert nested labels flattened into one row per image"""

    data = {
        "annotations": [
            {
                "id": 1,
                "file_name": "a_00001.jpg",
                "labels": {
                    "scene_type": "ocean",
                    "lighting": "day",
                    "reflections": "low",
                    "waves": "calm",
                    "special": {
                        "fog": True,
                        "glitter": False,
                    },
                },
            },
            {
                "id": 2,
                "file_name": "b_00002.jpg",
                "labels": {
                    "scene_type": "coast",
                    "lighting": "night",
                    "reflections": "high",
                    "waves": "rough",
                    "special": {
                        "fog": False,
                        "glitter": True,
                    },
                },
            },
        ]
    }

    # Write fake JSON file
    json_path = tmp_path / "image_annotations.json"
    write_json(json_path, data)

    # Run function
    result = load_image_attributes(json_path)

    # Check number of rows
    assert len(result) == 2

    # Check image stems (without .jpg)
    assert result["stem"].tolist() == ["a_00001", "b_00002"]

    # Check nested labels were flattened and columns match

    assert result.columns.tolist() == [
        "scene_type",
        "lighting",
        "reflections",
        "waves",
        "fog",
        "glitter",
        "stem",
    ]

    # Check special flag values
    assert result.loc[0, "fog"]
    assert not result.loc[0, "glitter"]


def test_load_panoptic_segments_joins_tables(tmp_path):
    """Assert segments correctly join to their image and category"""

    # Create fake JSON file
    data = make_panoptic_data()

    json_path = tmp_path / "panoptic_annotations.json"
    write_json(json_path, data)

    # Run function
    result = load_panoptic_segments(json_path)

    # Expected output columns
    expected_columns = [
        "stem",
        "category_id",
        "category_name",
        "is_thing",
        "area",
        "bbox_w",
        "bbox_h",
        "image_w",
        "image_h",
    ]

    # Check row count: no segments lost or duplicated
    assert len(result) == 3

    # Check exact column names and order
    assert result.columns.tolist() == expected_columns

    # Find the Buoy segment
    buoy = result[result["category_name"] == "Buoy"]

    assert len(buoy) == 1

    # Check category information
    assert buoy.iloc[0]["category_id"] == 14
    assert buoy.iloc[0]["is_thing"]

    # Check bounding box dimensions
    assert buoy.iloc[0]["bbox_w"] == 15
    assert buoy.iloc[0]["bbox_h"] == 20

    # Check image dimensions (Buoy belongs to image 1)
    assert buoy.iloc[0]["image_w"] == 100
    assert buoy.iloc[0]["image_h"] == 50

    # Check category information
    assert buoy.iloc[0]["category_id"] == 14
    assert buoy.iloc[0]["is_thing"]
    assert result["is_thing"].dtype == bool


def test_load_panoptic_segments_raises_on_unknown_category(tmp_path):
    """Assert unknown category IDs raise ValueError"""

    data = make_panoptic_data()

    # Change one segment to an unknown category
    data["annotations"][0]["segments_info"][0]["category_id"] = 99

    json_path = tmp_path / "panoptic_annotations.json"
    write_json(json_path, data)

    # Expect ValueError from the category merge guard
    with pytest.raises(ValueError):
        load_panoptic_segments(json_path)


def test_load_panoptic_segments_raises_on_unknown_image(tmp_path):
    """Assert unknown image IDs raise ValueError"""

    data = make_panoptic_data()

    # Change the first annotation's image ID
    data["annotations"][0]["image_id"] = 99

    json_path = tmp_path / "panoptic_annotations.json"
    write_json(json_path, data)

    with pytest.raises(ValueError):
        load_panoptic_segments(json_path)


# Create list of (stem, expected) pairs
@pytest.mark.parametrize(
    "stem, expected",
    [
        ("yt028_01_00030", "yt028_01"),
        ("mastr_0001_00009", "mastr_0001"),
        ("smd_seq01_00050", "smd_seq01"),
        ("orca_usv_inland_N03_3_00012", "orca_usv_inland_N03_3"),
        ("noframe", "noframe"),
    ],
)
def test_sequence_id(stem, expected):
    """Assert sequence ID removes the trailing frame number"""

    assert sequence_id(stem) == expected


# Create list of (stem, expected) pairs
@pytest.mark.parametrize(
    "stem, expected",
    [
        ("yt028_01_00030", "yt"),
        ("mastr_0001_00009", "mastr"),
        ("inhouse_seq_01_00049", "inhouse"),
        ("davimar_00001", "davimar"),
        ("mit_00001", "mit"),
        ("orca_usv_inland_N03_3_00012", "orca"),
        ("smd_seq01_00050", "smd"),
    ],
)
def test_source_name(stem, expected):
    """Assert only source name remains"""
    assert source_name(stem) == expected


def test_source_name_rejects_stem_without_leading_letters():
    """Assert stems that begin with numbers raise ValueError"""
    with pytest.raises(ValueError):
        source_name("123_abc")
