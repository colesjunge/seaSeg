from pathlib import Path

# Absolute path to repo root computed from files location
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path) -> Path:
    """Resolves paths if not absolute
    In: path, relative or absolute path
    Out: absolute path
    """
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path
