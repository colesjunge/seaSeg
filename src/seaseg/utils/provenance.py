import subprocess

from seaseg.paths import PROJECT_ROOT


def get_git_provenance() -> dict:
    """Return the current commit and whether the code working tree is dirty
    The dirty check ignores results/, so generated outputs don't count as code changes
    """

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
