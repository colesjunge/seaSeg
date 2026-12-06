from pathlib import Path

from seaseg.paths import PROJECT_ROOT, resolve_path


def test_resolve_path_relative_joins_project_root():
    """Assert relative paths are joined to PROJECT_ROOT"""

    path = Path("data/images/image_001.png")

    result = resolve_path(path)

    assert result == PROJECT_ROOT / path
    assert result.is_absolute()


def test_resolve_path_absolute_unchanged(tmp_path):
    """Assert absolute paths should be returned unchanged"""

    path = tmp_path / "image_001.png"

    result = resolve_path(path)

    assert result == path


def test_resolve_path_accepts_str():
    """Assert that function accepts strings"""

    path = "data/images/image_001.png"

    result = resolve_path(path)

    assert result == PROJECT_ROOT / path
    assert isinstance(result, Path)
