import json
import sys

from seaseg.data.lars import build_image_table
from seaseg.data.splits import make_tune_split, video_id
from seaseg.data.verify import load_data_config
from seaseg.paths import resolve_path
from seaseg.utils.provenance import get_git_provenance


def _print_summary(per_source: dict[str, dict[str, int]], total_train: int, total_tune: int) -> None:
    print(f"{'source':<10} {'train images':>12} {'tune images':>11} {'tune videos':>11}")
    print("-" * 47)

    for source, counts in per_source.items():
        print(
            f"{source:<10} "
            f"{counts['train_images']:>12} "
            f"{counts['tune_images']:>11} "
            f"{counts['tune_videos']:>11}"
        )

    print("-" * 47)
    total_tune_videos = sum(c["tune_videos"] for c in per_source.values())
    print(f"{'TOTAL':<10} {total_train:>12} {total_tune:>11} {total_tune_videos:>11}")


def main() -> int:
    """Build the train image table, split it, guard frozen splits against overwrite or drift,
    write stem lists and provenance metadata only on fresh creation, print counts, return 0/1
    In: configs/data.yaml
    Out: configs/splits/train_stems.txt,
        configs/splits/tune_stems.txt,
        configs/splits/split_info.json
    """
    config = load_data_config(resolve_path("configs/data.yaml"))

    frac = config["split"]["frac"]
    seed = config["split"]["seed"]
    out_dir = resolve_path(config["split"]["out_dir"])

    images = build_image_table(config, "train")
    train_stems, tune_stems = make_tune_split(images, frac, seed)

    train_text = "\n".join(train_stems) + "\n"
    tune_text = "\n".join(tune_stems) + "\n"

    train_path = out_dir / "train_stems.txt"
    tune_path = out_dir / "tune_stems.txt"
    info_path = out_dir / "split_info.json"

    # Build per-source summary
    tune_set = set(tune_stems)
    summary = images[["stem", "source"]].copy()
    summary["is_tune"] = summary["stem"].isin(tune_set)
    summary["video"] = summary["stem"].map(video_id)

    per_source: dict[str, dict[str, int]] = {}
    for source, grp in summary.groupby("source", sort=True):
        n_tune = int(grp["is_tune"].sum())
        n_train = len(grp) - n_tune
        n_tune_vids = int(grp.loc[grp["is_tune"], "video"].nunique())
        per_source[source] = {
            "train_images": n_train,
            "tune_images": n_tune,
            "tune_videos": n_tune_vids,
        }

    train_exists = train_path.exists()
    tune_exists = tune_path.exists()

    # Case 1: One or both files exist
    if train_exists or tune_exists:
        if not (train_exists and tune_exists):
            print(
                f"Refusing to overwrite partial split in {out_dir}: only one stem file exists.\n"
                "Delete existing split files first if you intend to regenerate them.",
                file=sys.stderr,
            )
            return 1

        if (
            train_path.read_text(encoding="utf-8") != train_text
            or tune_path.read_text(encoding="utf-8") != tune_text
        ):
            print(
                f"Refusing to overwrite {out_dir}: existing split differs from newly computed split.\n"
                "Delete the existing split files first if you intend to regenerate them.",
                file=sys.stderr,
            )
            return 1

        # Case 1b: Identical — leave all files (including split_info.json) untouched
        print(f"Split unchanged in {out_dir}; leaving existing files untouched.")
        _print_summary(per_source, len(train_stems), len(tune_stems))
        return 0

    # Case 2: Fresh creation (warn if working tree is dirty)
    provenance = get_git_provenance()
    if provenance["dirty"]:
        print(
            "Warning: creating split from a dirty git working tree; "
            "commit your changes and regenerate if freezing for training.",
            file=sys.stderr,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path.write_text(train_text, encoding="utf-8")
    tune_path.write_text(tune_text, encoding="utf-8")

    split_info = {
        "frac": frac,
        "seed": seed,
        "git": provenance,
        "total_train_images": len(train_stems),
        "total_tune_images": len(tune_stems),
        "sources": per_source,
    }
    info_path.write_text(json.dumps(split_info, indent=2) + "\n", encoding="utf-8")

    _print_summary(per_source, len(train_stems), len(tune_stems))
    return 0


if __name__ == "__main__":
    sys.exit(main())
