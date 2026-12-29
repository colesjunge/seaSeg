import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from torch import nn

import seaseg.eval as eval_module
from seaseg.data.verify import load_data_config
from seaseg.metrics.segmentation import iou_per_class
from seaseg.train import main as train_main


class FixedLogitsModel(nn.Module):
    """Return fixed logits, independent of the input image"""

    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self.register_buffer("logits", logits)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.logits.expand(image.shape[0], -1, -1, -1)


class ClassZeroModel(nn.Module):
    """Predict class zero at every pixel"""

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        batch_size, _, height, width = image.shape
        logits = torch.zeros(
            batch_size,
            3,
            height,
            width,
            device=image.device,
        )
        logits[:, 0] = 1.0
        return logits


@pytest.fixture(scope="module")
def trained_checkpoint(tmp_path_factory, write_configs):
    """Create one real CPU checkpoint for end-to-end evaluation tests"""
    tmp_path = tmp_path_factory.mktemp("eval_training")
    config_path = write_configs(tmp_path)

    rc = train_main(["--config", str(config_path)])
    assert rc == 0

    checkpoint_path = tmp_path / "checkpoints" / "test_run" / "best.pt"
    assert checkpoint_path.is_file()

    return {
        "tmp_path": tmp_path,
        "checkpoint_path": checkpoint_path,
        "config_path": config_path,
    }


def _write_mask(
    mask_dir: Path,
    stem: str,
    values: list[int],
    size: tuple[int, int] = (5, 7),
) -> None:
    """Write a flat list of label values as a semantic mask"""
    mask_dir.mkdir(parents=True, exist_ok=True)
    mask = np.asarray(values, dtype=np.uint8).reshape(size)
    Image.fromarray(mask, mode="L").save(mask_dir / f"{stem}.png")


def _val_row() -> dict:
    """Return a validation-log row with the expected column order"""
    return {
        "timestamp_utc": "2026-01-01T00:00:00+00:00",
        "run_name": "test_run",
        "checkpoint": "checkpoints/test_run/best.pt",
        "epoch": 2,
        "train_commit": "a" * 40,
        "train_dirty": False,
        "eval_commit": "b" * 40,
        "eval_dirty": False,
        "n_images": 2,
        "miou": 0.5,
        "ci_low": 0.4,
        "ci_high": 0.6,
    }


def test_predict_original_known_logits():
    """Assert argmax at model resolution, then nearest-neighbor upsampling"""
    logits = torch.zeros(1, 3, 2, 4)

    # Class 2 wins on the left half; class 0 wins on the right half
    logits[:, 2, :, :2] = 5.0
    logits[:, 0, :, 2:] = 5.0

    model = FixedLogitsModel(logits)
    image = torch.zeros(3, 8, 16)

    pred = eval_module.predict_original(
        model,
        image,
        orig_size=(5, 6),
        device=torch.device("cpu"),
    )

    expected = np.array(
        [
            [2, 2, 2, 0, 0, 0],
            [2, 2, 2, 0, 0, 0],
            [2, 2, 2, 0, 0, 0],
            [2, 2, 2, 0, 0, 0],
            [2, 2, 2, 0, 0, 0],
        ],
        dtype=np.uint8,
    )

    assert pred.shape == (5, 6)
    assert pred.dtype == np.uint8
    np.testing.assert_array_equal(pred, expected)


def test_score_split_matches_hand_counts(tmp_path, make_cache):
    """Assert per-image confusion matrices match known original-mask counts"""
    stems = ["a", "b"]
    cache_dir, _ = make_cache(tmp_path / "cache", stems)

    orig_mask_dir = tmp_path / "original_masks"
    # a: 10 class-0, 10 class-1, 10 class-2, 5 ignored pixels
    _write_mask(
        orig_mask_dir,
        "a",
        [0] * 10 + [1] * 10 + [2] * 10 + [255] * 5,
    )
    # b: 5 class-0, 10 class-1, 15 class-2, 5 ignored pixels
    _write_mask(
        orig_mask_dir,
        "b",
        [0] * 5 + [1] * 10 + [2] * 15 + [255] * 5,
    )

    conf = eval_module.score_split(
        model=ClassZeroModel(),
        stems=stems,
        cache_split_dir=cache_dir,
        orig_mask_dir=orig_mask_dir,
        device=torch.device("cpu"),
        num_classes=3,
        ignore_index=255,
    )

    expected = np.zeros((2, 3, 3), dtype=np.int64)
    expected[0, :, 0] = [10, 10, 10]
    expected[1, :, 0] = [5, 10, 15]

    np.testing.assert_array_equal(conf, expected)
    assert conf.sum() == 60


def test_score_split_stem_order(tmp_path, make_cache):
    """Assert confusion-matrix row i corresponds to stems[i]"""
    stems = ["b", "a"]
    cache_dir, _ = make_cache(tmp_path / "cache", stems)

    orig_mask_dir = tmp_path / "original_masks"

    # b is entirely class 1; a is entirely class 0
    _write_mask(orig_mask_dir, "a", [0] * 35)
    _write_mask(orig_mask_dir, "b", [1] * 35)

    conf = eval_module.score_split(
        model=ClassZeroModel(),
        stems=stems,
        cache_split_dir=cache_dir,
        orig_mask_dir=orig_mask_dir,
        device=torch.device("cpu"),
        num_classes=3,
        ignore_index=255,
    )

    assert conf.shape == (2, 3, 3)
    assert conf[0, 1, 0] == 35
    assert conf[1, 0, 0] == 35


def test_resolve_split_paths(tmp_path, write_configs):
    """Assert tune and validation resolve to their correct stems and directories"""
    config_path = write_configs(tmp_path)
    exp_cfg = yaml.safe_load(config_path.read_text())
    data_cfg = load_data_config(Path(exp_cfg["data_config"]))

    tune_stems, tune_cache, tune_masks = eval_module.resolve_split(
        "tune",
        data_cfg,
        exp_cfg,
    )

    assert tune_stems == ["tune_a", "tune_b"]
    assert tune_cache == tmp_path / "cache" / "train"
    assert tune_masks == (tmp_path / "data" / "annotations" / "train" / "semantic_masks")

    val_stems, val_cache, val_masks = eval_module.resolve_split(
        "val",
        data_cfg,
        exp_cfg,
    )

    assert val_stems == ["val_a", "val_b"]
    assert val_cache == tmp_path / "cache" / "val"
    assert val_masks == (tmp_path / "data" / "annotations" / "val" / "semantic_masks")


def test_resolve_split_rejects_test(tmp_path, write_configs):
    """Assert only tune and validation are supported evaluation splits"""
    config_path = write_configs(tmp_path)
    exp_cfg = yaml.safe_load(config_path.read_text())
    data_cfg = load_data_config(Path(exp_cfg["data_config"]))

    with pytest.raises(ValueError, match="Invalid split"):
        eval_module.resolve_split("test", data_cfg, exp_cfg)


def _example_confusion_matrices() -> np.ndarray:
    """Return two non-degenerate 3-class confusion matrices"""
    return np.array(
        [
            [
                [5, 1, 0],
                [0, 4, 1],
                [1, 0, 3],
            ],
            [
                [2, 0, 0],
                [1, 3, 0],
                [0, 1, 4],
            ],
        ],
        dtype=np.int64,
    )


def test_bootstrap_summary_zero_width_for_one_cluster():
    """Assert resampling one cluster always produces the same pooled counts"""
    conf = _example_confusion_matrices()
    clusters = np.array(["same", "same"])
    class_names = ["obstacle", "water", "sky"]

    summary = eval_module.bootstrap_summary(
        conf=conf,
        clusters=clusters,
        class_names=class_names,
        n_boot=100,
        seed=42,
        alpha=0.05,
    )

    assert summary["n_images"] == 2
    assert summary["n_clusters"] == 1
    assert summary["miou"]["ci_low"] == pytest.approx(summary["miou"]["estimate"])
    assert summary["miou"]["ci_high"] == pytest.approx(summary["miou"]["estimate"])
    assert summary["miou"]["ci_low"] == pytest.approx(summary["miou"]["ci_high"])


def test_bootstrap_summary_per_class_estimates():
    """Assert per-class point estimates equal IoU of the pooled confusion matrix"""
    conf = _example_confusion_matrices()
    clusters = np.array(["a", "b"])
    class_names = ["obstacle", "water", "sky"]

    summary = eval_module.bootstrap_summary(
        conf=conf,
        clusters=clusters,
        class_names=class_names,
        n_boot=100,
        seed=42,
        alpha=0.05,
    )

    expected = iou_per_class(conf.sum(axis=0))

    for index, name in enumerate(class_names):
        assert summary["iou"][name]["estimate"] == pytest.approx(expected[index])


def test_bootstrap_summary_json_round_trip(tmp_path):
    """Assert the summary can be serialized and read back as JSON"""
    conf = _example_confusion_matrices()
    clusters = np.array(["a", "b"])
    class_names = ["obstacle", "water", "sky"]

    summary = eval_module.bootstrap_summary(
        conf=conf,
        clusters=clusters,
        class_names=class_names,
        n_boot=100,
        seed=42,
        alpha=0.05,
    )

    path = tmp_path / "summary.json"
    path.write_text(json.dumps(summary, indent=2))

    loaded = json.loads(path.read_text())

    assert loaded == summary


def test_bootstrap_summary_class_name_length_mismatch():
    """Assert one class name is required for each confusion-matrix class"""
    conf = _example_confusion_matrices()

    with pytest.raises(ValueError, match="class names"):
        eval_module.bootstrap_summary(
            conf=conf,
            clusters=np.array(["a", "b"]),
            class_names=["obstacle", "water"],
            n_boot=10,
            seed=42,
            alpha=0.05,
        )


def test_append_val_log_header_and_two_rows(tmp_path):
    """Assert a new log gets a header, and subsequent rows append in order"""
    path = tmp_path / "results" / "val_log.csv"
    row_a = _val_row()
    row_b = _val_row()
    row_b["run_name"] = "second_run"

    eval_module.append_val_log(path, row_a)
    eval_module.append_val_log(path, row_b)

    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        assert reader.fieldnames == list(row_a)

    assert len(rows) == 2
    assert rows[0]["run_name"] == "test_run"
    assert rows[1]["run_name"] == "second_run"


def test_append_val_log_mismatched_header_is_unchanged(tmp_path):
    """Assert a mismatched existing header raises without modifying the file"""
    path = tmp_path / "val_log.csv"
    path.write_text("timestamp_utc,wrong_column\nold,contents\n")
    original = path.read_bytes()

    with pytest.raises(ValueError, match="header mismatch"):
        eval_module.append_val_log(path, _val_row())

    assert path.read_bytes() == original


def test_append_val_log_empty_file_is_new(tmp_path):
    """Assert an existing zero-byte file receives a header and first row"""
    path = tmp_path / "val_log.csv"
    path.write_text("")

    row = _val_row()
    eval_module.append_val_log(path, row)

    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        assert reader.fieldnames == list(row)

    assert len(rows) == 1
    assert rows[0]["run_name"] == "test_run"


def test_main_end_to_end_tune(tmp_path, trained_checkpoint):
    """Assert tune evaluation writes JSON and NPZ, but no validation log row"""
    checkpoint = trained_checkpoint["checkpoint_path"]

    out_path = tmp_path / "tune_summary.json"
    local_dir = tmp_path / "local"
    val_log = tmp_path / "val_log.csv"

    rc = eval_module.main(
        [
            "--checkpoint",
            str(checkpoint),
            "--split",
            "tune",
            "--out",
            str(out_path),
            "--local-dir",
            str(local_dir),
            "--val-log",
            str(val_log),
            "--device",
            "cpu",
        ]
    )

    assert rc == 0
    assert out_path.is_file()
    assert (local_dir / "tune_summary.npz").is_file()
    assert not val_log.exists()

    summary = json.loads(out_path.read_text())
    assert summary["checkpoint"] == str(checkpoint)
    assert summary["split"] == "tune"
    assert summary["run_name"] == "test_run"
    assert summary["epoch"] >= 1
    assert summary["train_torch_version"]
    assert summary["eval_torch_version"]
    assert "by_sequence" in summary
    assert "by_video" in summary

    with np.load(local_dir / "tune_summary.npz") as saved:
        assert saved["stems"].tolist() == ["tune_a", "tune_b"]
        assert saved["conf"].shape == (2, 3, 3)


def test_main_end_to_end_val(
    tmp_path,
    trained_checkpoint,
    monkeypatch,
):
    """Assert validation appends its log row and writes its outputs"""
    monkeypatch.setattr(
        eval_module,
        "get_git_provenance",
        lambda: {"commit": "b" * 40, "dirty": False},
    )

    checkpoint = trained_checkpoint["checkpoint_path"]
    out_path = tmp_path / "val_summary.json"
    local_dir = tmp_path / "local"
    val_log = tmp_path / "val_log.csv"

    rc = eval_module.main(
        [
            "--checkpoint",
            str(checkpoint),
            "--split",
            "val",
            "--confirm-val",
            "--out",
            str(out_path),
            "--local-dir",
            str(local_dir),
            "--val-log",
            str(val_log),
            "--device",
            "cpu",
        ]
    )

    assert rc == 0
    assert out_path.is_file()
    assert (local_dir / "val_summary.npz").is_file()
    assert val_log.is_file()

    with val_log.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1
    assert rows[0]["run_name"] == "test_run"
    assert rows[0]["eval_commit"] == "b" * 40
    assert rows[0]["eval_dirty"] == "False"
    assert int(rows[0]["n_images"]) == 2

    summary = json.loads(out_path.read_text())
    assert summary["split"] == "val"
    assert summary["by_sequence"]["n_images"] == 2


def test_main_val_requires_confirm(tmp_path, trained_checkpoint):
    """Assert validation without explicit confirmation exits before creating files"""
    out_path = tmp_path / "summary.json"
    local_dir = tmp_path / "local"
    val_log = tmp_path / "val_log.csv"

    with pytest.raises(SystemExit) as exc_info:
        eval_module.main(
            [
                "--checkpoint",
                str(trained_checkpoint["checkpoint_path"]),
                "--split",
                "val",
                "--out",
                str(out_path),
                "--local-dir",
                str(local_dir),
                "--val-log",
                str(val_log),
                "--device",
                "cpu",
            ]
        )

    assert exc_info.value.code == 2
    assert not out_path.exists()
    assert not local_dir.exists()
    assert not val_log.exists()


def test_main_val_refuses_dirty_tree(
    tmp_path,
    trained_checkpoint,
    monkeypatch,
):
    """Assert a dirty evaluation tree prevents a validation look"""
    monkeypatch.setattr(
        eval_module,
        "get_git_provenance",
        lambda: {"commit": "b" * 40, "dirty": True},
    )

    out_path = tmp_path / "summary.json"
    local_dir = tmp_path / "local"
    val_log = tmp_path / "val_log.csv"

    rc = eval_module.main(
        [
            "--checkpoint",
            str(trained_checkpoint["checkpoint_path"]),
            "--split",
            "val",
            "--confirm-val",
            "--out",
            str(out_path),
            "--local-dir",
            str(local_dir),
            "--val-log",
            str(val_log),
            "--device",
            "cpu",
        ]
    )

    assert rc == 1
    assert not out_path.exists()
    assert not local_dir.exists()
    assert not val_log.exists()


def test_main_refuses_existing_out(tmp_path):
    """Assert an existing summary is refused before checkpoint loading"""
    out_path = tmp_path / "summary.json"
    out_path.write_text("original summary")
    original = out_path.read_bytes()

    rc = eval_module.main(
        [
            "--checkpoint",
            str(tmp_path / "does_not_exist.pt"),
            "--split",
            "tune",
            "--out",
            str(out_path),
            "--local-dir",
            str(tmp_path / "local"),
            "--device",
            "cpu",
        ]
    )

    assert rc == 1
    assert out_path.read_bytes() == original


def test_main_refuses_existing_npz(tmp_path):
    """Assert an existing NPZ is refused before checkpoint loading"""
    out_path = tmp_path / "summary.json"
    local_dir = tmp_path / "local"
    local_dir.mkdir()

    npz_path = local_dir / "summary.npz"
    npz_path.write_bytes(b"original confusion matrices")
    original = npz_path.read_bytes()

    rc = eval_module.main(
        [
            "--checkpoint",
            str(tmp_path / "does_not_exist.pt"),
            "--split",
            "tune",
            "--out",
            str(out_path),
            "--local-dir",
            str(local_dir),
            "--device",
            "cpu",
        ]
    )

    assert rc == 1
    assert not out_path.exists()
    assert npz_path.read_bytes() == original


def test_main_val_refuses_mismatched_log_header(tmp_path, trained_checkpoint, monkeypatch):
    """Assert incompatible log header is rejected, the existing log is untouched,
    and neither evaluation output is created"""
    monkeypatch.setattr(
        eval_module,
        "get_git_provenance",
        lambda: {"commit": "eval-clean", "dirty": False},
    )

    checkpoint = trained_checkpoint["checkpoint_path"]
    out_path = tmp_path / "summary.json"
    val_log = tmp_path / "val_log.csv"
    original = b"wrong,header\nold,data\n"
    val_log.write_bytes(original)

    rc = eval_module.main(
        [
            "--checkpoint",
            str(checkpoint),
            "--split",
            "val",
            "--confirm-val",
            "--out",
            str(out_path),
            "--local-dir",
            str(tmp_path / "local"),
            "--val-log",
            str(val_log),
            "--device",
            "cpu",
        ]
    )

    assert rc == 1
    assert val_log.read_bytes() == original
    assert not out_path.exists()
    assert not (tmp_path / "local" / "summary.npz").exists()


def test_append_val_log_uses_lf_line_endings(tmp_path):
    """Assert val_log uses lf line endings"""
    path = tmp_path / "val_log.csv"

    eval_module.append_val_log(path, _val_row())
    eval_module.append_val_log(path, _val_row())

    contents = path.read_bytes()

    assert b"\r\n" not in contents
    assert contents.endswith(b"\n")
