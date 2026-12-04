"""Pytest configuration: ensure tests import `gizmo` from the local
`python_src/` source tree, regardless of whether the package is pip-installed, and
guarantee each test leaves the working directory where it found it.

NOT enforced, but worth knowing: do not run two sessions against one working tree. Every
test builds ./GIZMO and writes Config.sh in the repo root, and writes test/<name>/output/
before moving it to a per-variant name, so concurrent sessions silently interleave
snapshots and swap each other's binaries. The symptoms are a variant directory whose
snapshot mtimes are not monotonic, a run reporting no snapshots at all because another
session moved output/ out from under it, or a variant whose startup config listing does
not match the flags it was supposed to build with. Note the sbatch wrapper does NOT create
a worktree despite its name; it cds to $SLURM_SUBMIT_DIR."""

import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_SRC = REPO_ROOT / "python_src"

if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))


@pytest.fixture(autouse=True)
def restore_cwd():
    """Restore the working directory after every test, however the test exits.

    Many tests chdir into test/<name>/ and chdir back with a trailing `chdir("../../")`
    that is NOT in a finally block, so anything raising in between leaks the cwd to every
    subsequent test -- and the expected path does raise, since run_test() implements the
    GIZMO timeout as pytest.skip(). Observed: one c_shock timeout left the cwd there, so
    every later `make clean` ran from the wrong directory, giving 54 spurious build
    failures. A safety net, not a licence to skip try/finally: it warns so the offending
    test still gets fixed.
    """
    original = os.getcwd()
    try:
        yield
    finally:
        current = os.getcwd()
        if current != original:
            os.chdir(original)
            warnings.warn(
                f"test left cwd at {current!r} instead of {original!r}; restored. "
                "Wrap the chdir in try/finally (or use build_and_run_test, which does).",
                stacklevel=1,
            )


def _tracked_changes():
    """{path: diff text} for tracked files that differ from HEAD, or None outside a git checkout. Tracked .pyc files are
    left out: Python rewrites them on import."""
    try:
        r = subprocess.run(["git", "-C", str(REPO_ROOT), "--no-optional-locks", "diff", "--no-ext-diff", "--binary", "HEAD",
                            "--", ".", ":(exclude)*.pyc"], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    changes, path = {}, None
    for line in r.stdout.splitlines(keepends=True):
        if line.startswith("diff --git "):
            path = line.split(" b/", 1)[-1].strip()
            changes[path] = ""
        if path is not None:
            changes[path] += line
    return changes


@pytest.fixture(autouse=True)
def tracked_files_unchanged(request):
    """Fail a test that leaves a tracked file of the checkout different from how it found it.

    Generated inputs (Config variants, rewritten params) belong in the run directory or an ignored path, or in a
    *_override.params file (run_test's param_overrides); a tracked file left modified changes the next run in this tree
    and stamps every later build "-tracked-dirty". Edits made before the test are allowed; only the test's own change
    is reported.
    """
    before = _tracked_changes()
    yield
    if before is None:
        return
    after = _tracked_changes()
    if after is None:
        return
    changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
    if changed:
        pytest.fail(f"{request.node.nodeid} changed tracked files: {', '.join(changed)}", pytrace=False)
