"""Unit tests (T-T1 to T-T4 of the SUBFIND-HBT plan, step 2) for the tree potential provider in
structure/hbt/hbt_tree_potential.h. Compiles the driver from this checkout and runs it serially.
"""

import os
import subprocess
from os.path import abspath, dirname, join

import pytest

TEST_DIR = dirname(abspath(__file__))
REPO = abspath(join(TEST_DIR, "..", ".."))


@pytest.mark.parametrize("openmp", [False, True])
def test_hbt_tree_unit(openmp):
    """Serial build, and an OpenMP build (4 threads) that also checks thread-count independence."""
    exe = join(TEST_DIR, "test_hbt_tree_unit" + ("_omp" if openmp else ""))
    cmd = ["mpicxx", "-std=c++17", "-O2", "-Wall", "-fopenmp" if openmp else "-Wno-unknown-pragmas", "-I", REPO, join(TEST_DIR, "test_hbt_tree_unit.cc"), "-o", exe]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert result.returncode == 0, "Compilation failed:\n%s" % result.stderr
    result = subprocess.run([exe], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, cwd=TEST_DIR, env=dict(os.environ, OMP_NUM_THREADS="4"))
    print(result.stdout)
    assert result.returncode == 0, "hbt tree unit test failed:\n%s\n%s" % (result.stdout, result.stderr)
