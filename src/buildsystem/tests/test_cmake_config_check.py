"""cmake configure runs the Config.sh option check; -DGIZMO_SKIP_CONFIG_CHECK=ON skips it."""
import shutil
import subprocess
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(not shutil.which("cmake"), reason="cmake not available")


def configure(tmp_path, options, *extra):
    assert not (SRC / "GIZMO_config.h").exists(), "src/GIZMO_config.h from a Makefile build: run make clean in src first"
    config = tmp_path / "Config.sh"
    config.write_text("\n".join(options) + "\n")
    return subprocess.run(["cmake", "-S", str(SRC), "-B", str(tmp_path / "build"), f"-DGIZMO_CONFIG={config}", *extra],
                          capture_output=True, text=True)


def test_misspelled_option_stops_configure(tmp_path):
    r = configure(tmp_path, ["HYDRO_MESHLESS_FINITE_MASS", "OUTPUT_IN_DOUBLEPRECISSION"])
    assert r.returncode != 0
    assert "OUTPUT_IN_DOUBLEPRECISSION" in r.stderr
    assert "GIZMO_SKIP_CONFIG_CHECK" in r.stderr


def test_skip_option_passes_the_check(tmp_path):
    r = configure(tmp_path, ["HYDRO_MESHLESS_FINITE_MASS", "OUTPUT_IN_DOUBLEPRECISSION"], "-DGIZMO_SKIP_CONFIG_CHECK=ON")
    assert r.returncode == 0, r.stderr[-2000:]  # configures completely (needs MPI, HDF5 and Kokkos in the environment)
    assert "not used in any" not in r.stdout + r.stderr
