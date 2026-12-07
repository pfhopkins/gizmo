"""Unit tests (T-O1..T-O5) for the spherical-overdensity kernel in structure/hbt/hbt_so_core.h."""

import os
import subprocess
import sys
from os.path import abspath, dirname, join

import pytest

TEST_DIR = dirname(abspath(__file__))
REPO = abspath(join(TEST_DIR, "..", "..", "src"))


def _omp_flags():
    if sys.platform != "darwin":
        return ["-fopenmp"]
    prefix = os.environ.get("CONDA_PREFIX") or ("/opt/homebrew/opt/libomp" if os.path.isdir("/opt/homebrew/opt/libomp") else "")
    extra = ["-I" + join(prefix, "include"), "-L" + join(prefix, "lib"), "-Wl,-rpath," + join(prefix, "lib")] if prefix else []
    return ["-Xpreprocessor", "-fopenmp", *extra, "-lomp"]


@pytest.mark.parametrize("openmp", [False, True])
def test_hbt_so_unit(openmp, tmp_path):
    exe = str(tmp_path / ("test_hbt_so_unit" + ("_omp" if openmp else "")))
    omp = _omp_flags() if openmp else ["-Wno-unknown-pragmas"]
    cmd = ["mpicxx", "-std=c++17", "-O2", "-Wall", "-DGIZMO_GPU_FUNCTION=", *omp, "-I", REPO, join(TEST_DIR, "test_hbt_so_unit.cc"), "-o", exe]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert result.returncode == 0, "Compilation failed:\n%s" % result.stderr
    result = subprocess.run([exe], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, cwd=TEST_DIR, env=dict(os.environ, OMP_NUM_THREADS="4"))
    print(result.stdout)
    assert result.returncode == 0, "hbt so unit test failed:\n%s\n%s" % (result.stdout, result.stderr)
