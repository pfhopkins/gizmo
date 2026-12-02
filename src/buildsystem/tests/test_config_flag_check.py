"""A Config.sh option that no source file reads must stop `make`, and `make build` must skip the check.
Run from the repository root: pytest src/buildsystem/tests (serially: the Makefile writes its generated files into src)"""
import subprocess
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2]
GOOD = "HYDRO_MESHLESS_FINITE_MASS\nBOX_PERIODIC\nPMGRID=32\nOUTPUT_IN_DOUBLEPRECISION\n"
BAD = GOOD.replace("PRECISION", "PRECISSION")


def make(config, *args, where=SRC):
    return subprocess.run(["make", "-C", str(where), *args, f"CONFIG={config}"], capture_output=True, text=True)


@pytest.fixture(autouse=True)
def keep_generated_files():
    """The Makefile's parse step writes these into src: put back what was there before the test."""
    saved = {n: (SRC / n).read_bytes() for n in ("GIZMO_config.h", "compile_time_info.cc") if (SRC / n).exists()}
    yield
    for n in ("GIZMO_config.h", "compile_time_info.cc"):
        if n in saved:
            (SRC / n).write_bytes(saved[n])
        else:
            (SRC / n).unlink(missing_ok=True)


@pytest.fixture
def config(tmp_path):
    def write(text):
        p = tmp_path / "Config.sh"
        p.write_text(text)
        return p
    return write


def test_correct_config_passes(config):
    r = make(config(GOOD), "check")
    assert r.returncode == 0, r.stdout + r.stderr


def test_misspelled_option_stops_make(config):
    r = make(config(BAD), "check")
    assert r.returncode != 0
    assert "OUTPUT_IN_DOUBLEPRECISSION" in r.stdout
    assert "make build" in r.stdout


@pytest.mark.parametrize("where", [SRC, SRC.parent], ids=["src", "top-level Makefile"])
def test_plain_make_stops_before_compiling(config, where):
    r = make(config(BAD), "CXX=false", "GPU_CXX=false", where=where)  # a compile that starts fails at once
    assert r.returncode != 0
    assert "OUTPUT_IN_DOUBLEPRECISSION" in r.stdout
    assert " -c " not in r.stdout


def test_make_build_skips_check(config):
    r = make(config(BAD), "-n", "build")
    assert r.returncode == 0, r.stderr
    assert "check_config_flags" not in r.stdout
