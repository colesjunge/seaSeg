import pandas as pd
import pytest

from seaseg.data.lars import source_name
from seaseg.data.splits import make_tune_split, video_id


def _make_images_df(stem_counts: dict[str, int]) -> pd.DataFrame:
    """Build a minimal images DataFrame (stem, source) from {video_prefix: n_frames}."""
    rows = []
    for prefix, count in stem_counts.items():
        source = source_name(prefix)
        for idx in range(1, count + 1):
            rows.append({"stem": f"{prefix}_{idx:05d}", "source": source})
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("stem", "expected"),
    [
        ("yt028_01_00030", "yt028"),
        ("orca_usv_inland_N03_3_00055", "orca_usv_inland_N03"),
        ("orca_flow_13_00030", "orca_flow_13"),
        ("smd_seq03_00050", "smd_seq03"),
        ("mastr_0142_00009", "mastr_0142"),
        ("inhouse_seq_60_00029", "inhouse_seq_60"),
    ],
)
def test_video_id_extracts_video_grouping_key(stem, expected):
    """Assert yt and orca_usv group by session, while other sources group by sequence."""
    assert video_id(stem) == expected


def test_make_tune_split_keeps_mastr_in_train_and_groups_whole_videos():
    """Assert MaSTr stays in train, multi-clip yt001 stays together, and outputs are sorted."""
    df = _make_images_df(
        {
            "mastr_0142": 20,
            "mastr_0215": 15,
            "yt001_01": 5,
            "yt001_02": 5,
            "yt002_01": 10,
            "yt003_01": 10,
            "yt004_01": 10,
            "smd_seq01": 10,
            "smd_seq02": 10,
            "smd_seq03": 10,
        }
    )

    train_stems, tune_stems = make_tune_split(df, frac=0.25, seed=42)

    # Sorted lists
    assert train_stems == sorted(train_stems)
    assert tune_stems == sorted(tune_stems)

    # Exact partition
    assert set(train_stems).isdisjoint(tune_stems)
    assert set(train_stems) | set(tune_stems) == set(df["stem"])

    # MaSTr never enters tune
    assert all(source_name(stem) != "mastr" for stem in tune_stems)
    assert sum(source_name(stem) == "mastr" for stem in train_stems) == 35

    # Multi-clip video yt001 (yt001_01_* and yt001_02_*) is never split across train and tune
    yt001_stems = {stem for stem in df["stem"] if stem.startswith("yt001_")}
    assert len(yt001_stems) == 10
    assert yt001_stems.issubset(train_stems) or yt001_stems.issubset(tune_stems)


def test_make_tune_split_stratifies_across_sources():
    """Assert every non-MaSTr source with multiple videos gets represented in tune."""
    df = _make_images_df(
        {
            "mastr_0142": 50,
            "yt001_01": 10,
            "yt002_01": 10,
            "yt003_01": 10,
            "smd_seq01": 10,
            "smd_seq02": 10,
            "smd_seq03": 10,
            "orca_flow_01": 5,
            "orca_flow_02": 5,
            "orca_flow_03": 5,
        }
    )

    _, tune_stems = make_tune_split(df, frac=0.3, seed=7)
    tune_sources = {source_name(stem) for stem in tune_stems}

    assert tune_sources == {"yt", "smd", "orca"}


def test_make_tune_split_skips_oversized_first_video_across_seeds():
    """Assert a source with one huge video and small clips never gets 0 tune videos."""
    df = _make_images_df(
        {
            "orca_usv_inland_N03_1": 37,
            "orca_flow_01": 5,
            "orca_flow_02": 5,
            "orca_flow_03": 5,
            "orca_flow_04": 5,
            "orca_flow_05": 5,
        }
    )

    for seed in range(20):
        train_stems, tune_stems = make_tune_split(df, frac=0.15, seed=seed)
        tune_videos = {video_id(stem) for stem in tune_stems}

        assert len(tune_videos) >= 1, f"Seed {seed} produced 0 tune videos"
        assert "orca_usv_inland_N03" not in tune_videos
        assert len(train_stems) + len(tune_stems) == len(df)


def test_make_tune_split_accepts_large_video_when_closer_to_target():
    """Assert large videos are not permanently excluded when budget accommodates them."""
    df = _make_images_df(
        {
            "orca_usv_inland_N03_1": 37,
            "orca_flow_01": 10,
            "orca_flow_02": 10,
            "orca_flow_03": 10,
        }
    )

    selected_large = False
    for seed in range(20):
        _, tune_stems = make_tune_split(df, frac=0.5, seed=seed)
        if "orca_usv_inland_N03" in {video_id(stem) for stem in tune_stems}:
            selected_large = True
            break

    assert selected_large


def test_make_tune_split_matches_target_fraction_on_uniform_videos():
    """Assert tune image count stays within ±1 video of target when videos are uniform."""
    df = _make_images_df({f"smd_seq{i:02d}": 5 for i in range(1, 21)})
    frac = 0.25
    target = frac * len(df)  # 25 images (5 videos)

    _, tune_stems = make_tune_split(df, frac=frac, seed=42)

    assert abs(len(tune_stems) - target) <= 5


def test_make_tune_split_is_deterministic_and_does_not_mutate_input():
    """Assert same seed produces identical splits and input DataFrame columns stay unchanged."""
    df = _make_images_df(
        {
            "mastr_0142": 10,
            "yt001_01": 8,
            "yt002_01": 8,
            "yt003_01": 8,
            "smd_seq01": 8,
            "smd_seq02": 8,
        }
    )
    original_cols = df.columns.tolist()

    split_a = make_tune_split(df, frac=0.3, seed=123)
    split_b = make_tune_split(df, frac=0.3, seed=123)

    assert split_a == split_b
    assert df.columns.tolist() == original_cols


def test_make_tune_split_single_video_source_stays_in_train():
    """Assert a non-MaSTr source with only 1 video is not drained into tune."""
    df = _make_images_df(
        {
            "mastr_0142": 10,
            "smd_seq01": 10,
            "yt001_01": 10,
            "yt002_01": 10,
        }
    )

    train_stems, tune_stems = make_tune_split(df, frac=0.5, seed=0)

    assert all(source_name(stem) != "smd" for stem in tune_stems)
    assert sum(source_name(stem) == "smd" for stem in train_stems) == 10
