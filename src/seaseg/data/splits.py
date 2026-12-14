import re

import pandas as pd

from seaseg.data.lars import sequence_id, source_name


def video_id(stem: str) -> str:
    """Gets video ID (coarser grouping key so no video is split across train/tune)
    In:  stem, "yt028_01_00030"
    Out: vid, "yt028" (non-yt/orca_usv_ sources: same as sequence_id)
    """
    # yt and orca_usv_
    if source_name(stem) == "yt" or stem.startswith("orca_usv_"):
        return re.sub(r"_\d+_\d+$", "", stem)
    # For others use sequence_id
    return sequence_id(stem)


def make_tune_split(images: pd.DataFrame, frac: float, seed: int) -> tuple[list[str], list[str]]:
    """Samples whole videos from non-MaSTr sources until frac of non-MaSTr images are in tune
    Videos that would overshoot the per-source target are skipped unless
    including them brings the count closer to it;
    As a result, very long videos tend to stay in train
    In: images, train split rows from build_image_table (stem, source);
        frac, fraction of non-MaSTr images for tune
        seed, to shuffle videos
    Out: (train_stems, tune_stems); MaSTr always in train_stems
    """

    # Create video column
    df = images.copy()
    df["video"] = df["stem"].apply(video_id)

    # Separate MaSTr
    mastr_images = df[df["source"] == "mastr"]
    non_mastr_images = df[df["source"] != "mastr"]

    tune_videos = set()

    # Stratify by source (groupby sorts keys deterministically)
    for idx, (_source, src_df) in enumerate(non_mastr_images.groupby("source")):
        target = frac * len(src_df)
        if target <= 0:
            continue

        # One row per video with its image count (shuffled deterministically per source)
        vid_counts = (
            src_df.groupby("video", as_index=False)
            .size()
            .rename(columns={"size": "n_images"})
            .sort_values("video")
            .sample(frac=1, random_state=seed + idx)
            .reset_index(drop=True)
        )

        # Never drain 100% of a source into tune if it has multiple videos
        n_videos = len(vid_counts)
        if n_videos <= 1:
            continue
        max_videos = n_videos - 1

        selected = []
        current_count = 0

        for row in vid_counts.itertuples(index=False):
            if len(selected) >= max_videos or current_count >= target:
                break

            new_count = current_count + row.n_images

            if new_count <= target:
                selected.append(row.video)
                current_count = new_count
            else:
                err_without = abs(target - current_count)
                err_with = abs(new_count - target)
                if err_with < err_without:
                    selected.append(row.video)
                    current_count = new_count
                    break

        tune_videos.update(selected)

    is_tune = (df["source"] != "mastr") & (df["video"].isin(tune_videos))
    tune_stems = sorted(df.loc[is_tune, "stem"].tolist())
    train_stems = sorted(df.loc[~is_tune, "stem"].tolist())

    # Checks
    train_set = set(train_stems)
    tune_set = set(tune_stems)
    all_stems = set(df["stem"])

    if train_set & tune_set:
        raise ValueError(f"Overlap between train and tune stems: {train_set & tune_set}")

    if (train_set | tune_set) != all_stems or (len(train_stems) + len(tune_stems) != len(df)):
        raise ValueError("Train and tune stems do not partition input stems exactly")

    mastr_set = set(mastr_images["stem"])
    if tune_set & mastr_set:
        raise ValueError(f"MaSTr stems leaked into tune: {tune_set & mastr_set}")

    train_videos = set(df.loc[~is_tune, "video"])
    actual_tune_videos = set(df.loc[is_tune, "video"])
    if train_videos & actual_tune_videos:
        raise ValueError(f"Videos split across train and tune: {train_videos & actual_tune_videos}")

    return train_stems, tune_stems
