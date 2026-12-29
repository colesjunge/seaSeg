import csv
import math
from pathlib import Path

import pytest
import torch
import yaml

from seaseg.models.build import build_model
from seaseg.train import main


def _read_history(path: Path) -> list[dict[str, str]]:
    """Read a training history CSV into dictionaries"""
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def _load_checkpoint(path: Path) -> dict:
    """Load a checkpoint using torch.load's default weights-only behavior"""
    return torch.load(path, map_location="cpu")


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory, write_configs):
    """Run one two-epoch experiment for the shared output tests."""
    tmp_path = tmp_path_factory.mktemp("training")
    config_path = write_configs(tmp_path)

    rc = main(["--config", str(config_path)])

    assert rc == 0

    run_dir = tmp_path / "runs" / "test_run"
    checkpoint_dir = tmp_path / "checkpoints" / "test_run"

    return {
        "tmp_path": tmp_path,
        "config_path": config_path,
        "run_dir": run_dir,
        "checkpoint_dir": checkpoint_dir,
        "history_path": run_dir / "history.csv",
    }


def test_end_to_end_creates_outputs(trained_run):
    """Assert a complete training run creates all expected outputs"""
    run_dir = trained_run["run_dir"]
    checkpoint_dir = trained_run["checkpoint_dir"]

    assert (checkpoint_dir / "best.pt").is_file()
    assert (checkpoint_dir / "last.pt").is_file()

    assert (run_dir / "history.csv").is_file()
    assert (run_dir / "config_used.yaml").is_file()
    assert (run_dir / "train.log").is_file()

    tensorboard_files = list(run_dir.glob("events.out.tfevents.*"))
    assert tensorboard_files


def test_history_contents(trained_run):
    """Assert history contains valid metrics for both epochs"""
    history = _read_history(trained_run["history_path"])

    assert len(history) == 2
    assert [int(row["epoch"]) for row in history] == [1, 2]

    expected_columns = [
        "epoch",
        "train_loss",
        "tune_miou",
        "obstacle_iou",
        "water_iou",
        "sky_iou",
        "lr",
        "epoch_seconds",
    ]

    assert list(history[0]) == expected_columns

    for row in history:
        train_loss = float(row["train_loss"])
        tune_miou = float(row["tune_miou"])

        assert math.isfinite(train_loss)
        assert train_loss > 0

        assert math.isfinite(tune_miou)
        assert 0 <= tune_miou <= 1

    final_lr = float(history[-1]["lr"])
    assert final_lr == pytest.approx(0.0, abs=1e-12)


def test_checkpoint_contents(trained_run):
    """Assert the last checkpoint contains the expected plain data"""
    checkpoint_path = trained_run["checkpoint_dir"] / "last.pt"
    checkpoint = _load_checkpoint(checkpoint_path)

    expected_keys = {
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "scaler_state_dict",
        "epoch",
        "metrics",
        "config",
        "provenance",
        "torch_version",
    }

    assert set(checkpoint) == expected_keys
    assert checkpoint["epoch"] == 2

    provenance = checkpoint["provenance"]

    assert isinstance(provenance["commit"], str)
    assert len(provenance["commit"]) == 40
    assert isinstance(provenance["dirty"], bool)

    assert checkpoint["config"]["run_name"] == "test_run"

    history = _read_history(trained_run["history_path"])
    epoch_2_miou = float(history[-1]["tune_miou"])

    assert checkpoint["metrics"]["tune_miou"] == pytest.approx(epoch_2_miou)


def test_weights_reload(trained_run):
    """Assert saved model weights load into a fresh matching model"""
    checkpoint = _load_checkpoint(trained_run["checkpoint_dir"] / "last.pt")

    model_args = {
        "arch": "deeplabv3plus",
        "encoder": "resnet50",
        "num_classes": 3,
        "encoder_weights": None,
    }

    first_model = build_model(**model_args)
    first_model.load_state_dict(checkpoint["model_state_dict"])
    first_model.eval()

    second_model = build_model(**model_args)
    second_model.load_state_dict(checkpoint["model_state_dict"])
    second_model.eval()

    sample = torch.randn(1, 3, 64, 128)

    with torch.no_grad():
        first_output = first_model(sample)
        second_output = second_model(sample)

    assert torch.equal(first_output, second_output)


def test_best_is_argmax_of_tune_miou(trained_run):
    """Assert best.pt corresponds to the highest tune mIoU"""
    history = _read_history(trained_run["history_path"])

    # max() returns the first row when multiple rows tie.
    best_row = max(history, key=lambda row: float(row["tune_miou"]))
    expected_epoch = int(best_row["epoch"])

    best_checkpoint = _load_checkpoint(trained_run["checkpoint_dir"] / "best.pt")

    assert best_checkpoint["epoch"] == expected_epoch


def test_refuses_to_overwrite(tmp_path, write_configs):
    """Assert existing checkpoints and logs prevent run reuse"""
    config_path = write_configs(tmp_path)

    rc = main(["--config", str(config_path)])
    assert rc == 0

    run_dir = tmp_path / "runs" / "test_run"
    checkpoint_dir = tmp_path / "checkpoints" / "test_run"

    best_path = checkpoint_dir / "best.pt"
    history_path = run_dir / "history.csv"

    original_best = best_path.read_bytes()
    original_history = history_path.read_bytes()

    # Existing checkpoints should prevent another run
    rc = main(["--config", str(config_path)])

    assert rc == 1
    assert best_path.read_bytes() == original_best
    assert history_path.read_bytes() == original_history

    # Remove checkpoints but retain the nonempty run directory
    for checkpoint_path in checkpoint_dir.glob("*.pt"):
        checkpoint_path.unlink()

    rc = main(["--config", str(config_path)])

    assert rc == 1
    assert history_path.read_bytes() == original_history


def test_epochs_override(tmp_path, write_configs):
    """Assert command-line overrides are saved and used"""
    config_path = write_configs(tmp_path)

    rc = main(
        [
            "--config",
            str(config_path),
            "--epochs",
            "1",
            "--run-name",
            "override_run",
        ]
    )

    assert rc == 0

    run_dir = tmp_path / "runs" / "override_run"
    checkpoint_dir = tmp_path / "checkpoints" / "override_run"

    history = _read_history(run_dir / "history.csv")
    assert len(history) == 1
    assert int(history[0]["epoch"]) == 1

    saved_config = yaml.safe_load((run_dir / "config_used.yaml").read_text())

    assert saved_config["train"]["epochs"] == 1
    assert saved_config["run_name"] == "override_run"

    assert (checkpoint_dir / "best.pt").is_file()
    assert (checkpoint_dir / "last.pt").is_file()

    assert not (tmp_path / "runs" / "test_run").exists()


def test_bad_epochs_rejected(tmp_path, write_configs):
    """Assert zero epochs are rejected before output directories are made"""
    config_path = write_configs(tmp_path)

    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "--config",
                str(config_path),
                "--epochs",
                "0",
            ]
        )

    assert exc_info.value.code == 2
    assert not (tmp_path / "runs").exists()


def test_deterministic_runs(tmp_path, write_configs):
    """Assert identical seeds produce identical CPU training results"""
    config_path = write_configs(tmp_path)

    rc_a = main(
        [
            "--config",
            str(config_path),
            "--run-name",
            "deterministic_a",
        ]
    )
    rc_b = main(
        [
            "--config",
            str(config_path),
            "--run-name",
            "deterministic_b",
        ]
    )

    assert rc_a == 0
    assert rc_b == 0

    run_a = tmp_path / "runs" / "deterministic_a"
    run_b = tmp_path / "runs" / "deterministic_b"

    history_a = _read_history(run_a / "history.csv")
    history_b = _read_history(run_b / "history.csv")

    losses_a = [float(row["train_loss"]) for row in history_a]
    losses_b = [float(row["train_loss"]) for row in history_b]

    assert losses_a == losses_b

    best_a = _load_checkpoint(tmp_path / "checkpoints" / "deterministic_a" / "best.pt")
    best_b = _load_checkpoint(tmp_path / "checkpoints" / "deterministic_b" / "best.pt")

    weights_a = best_a["model_state_dict"]
    weights_b = best_b["model_state_dict"]

    assert weights_a.keys() == weights_b.keys()

    for key in weights_a:
        assert torch.equal(weights_a[key], weights_b[key]), key


def test_eval_every_skips_epochs(tmp_path, write_configs):
    """Assert skipped evaluation produces NaN and does not save a false best"""
    config_path = write_configs(
        tmp_path,
        eval_every=2,
    )

    rc = main(["--config", str(config_path)])
    assert rc == 0

    run_dir = tmp_path / "runs" / "test_run"
    checkpoint_dir = tmp_path / "checkpoints" / "test_run"

    history = _read_history(run_dir / "history.csv")

    assert len(history) == 2
    assert math.isnan(float(history[0]["tune_miou"]))
    assert math.isfinite(float(history[1]["tune_miou"]))

    best_checkpoint = _load_checkpoint(checkpoint_dir / "best.pt")
    assert best_checkpoint["epoch"] == 2


def test_seed_override(tmp_path, write_configs):
    """Assert --seed overrides the config and changes training history"""
    config_path = write_configs(tmp_path)

    # Baseline run with seed 42
    rc_42 = main(
        [
            "--config",
            str(config_path),
            "--seed",
            "42",
            "--run-name",
            "seed_42",
        ]
    )

    # Second run with seed 7
    rc_7 = main(
        [
            "--config",
            str(config_path),
            "--seed",
            "7",
            "--run-name",
            "seed_7",
        ]
    )

    assert rc_42 == 0
    assert rc_7 == 0

    # Verify the effective seed was saved.
    config_7 = yaml.safe_load((tmp_path / "runs" / "seed_7" / "config_used.yaml").read_text())

    assert config_7["seed"] == 7

    # Compare training histories.
    history_42 = _read_history(tmp_path / "runs" / "seed_42" / "history.csv")
    history_7 = _read_history(tmp_path / "runs" / "seed_7" / "history.csv")

    losses_42 = [float(row["train_loss"]) for row in history_42]
    losses_7 = [float(row["train_loss"]) for row in history_7]

    assert losses_42 != losses_7


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_bad_seed_rejected(tmp_path, write_configs, seed):
    """Assert seeds outside NumPy's valid range are rejected"""
    config_path = write_configs(tmp_path)

    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "--config",
                str(config_path),
                "--seed",
                str(seed),
                "--run-name",
                "invalid_seed",
            ]
        )

    assert exc_info.value.code == 2
    assert not (tmp_path / "runs").exists()
    assert not (tmp_path / "checkpoints").exists()


def test_seed_requires_run_name(tmp_path, write_configs):
    """Assert --seed without --run-name is rejected"""
    config_path = write_configs(tmp_path)

    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "--config",
                str(config_path),
                "--seed",
                "43",
            ]
        )

    assert exc_info.value.code == 2
    assert not (tmp_path / "runs").exists()
    assert not (tmp_path / "checkpoints").exists()
