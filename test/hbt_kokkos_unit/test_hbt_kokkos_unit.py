"""hbt_kokkos_unit: the Kokkos kernels of SUBFIND_HBT (tree walk, direct sum, binding energies; src/structure/hbt/hbt_kokkos_kernels.h)
against the plain host path, in a standalone driver that needs Kokkos only (hbt_kokkos_driver.cc; its header states the cases and bars).
Host execution spaces (Serial, OpenMP): potential, energies and bound members bitwise identical, for 1, 4 and 16 OpenMP threads.
On a device the driver applies the device bars (README.md: how to build and run it there).
Kokkos install: KOKKOS_ROOT, CONDA_PREFIX, /opt/homebrew/opt/kokkos, else the systype file."""
import os
import re
import subprocess
import sys
from os.path import abspath, dirname, join

import pytest

TEST_DIR = dirname(abspath(__file__))
SRC = abspath(join(TEST_DIR, "..", "..", "src"))


def _kokkos_root():
    for candidate in (os.environ.get("KOKKOS_ROOT"), os.environ.get("CONDA_PREFIX"), "/opt/homebrew/opt/kokkos"):
        if candidate and os.path.isfile(join(candidate, "include", "Kokkos_Core.hpp")):
            return candidate
    mf = os.environ.get("MAKEFLAGS", "")
    m = re.search(r"^KOKKOS_HOME_ORION = (\S+)", open(mf.split("HOME_GIZMO=")[-1].split()[0]).read(), re.M) if "HOME_GIZMO=" in mf else None
    if not m:
        pytest.skip("set KOKKOS_ROOT to a Kokkos install (Serial and / or OpenMP)")
    return m.group(1)


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    k = _kokkos_root()
    lib = join(k, "lib64") if os.path.isdir(join(k, "lib64")) else join(k, "lib")
    exe = str(tmp_path_factory.mktemp("hbt_kokkos") / "hbt_kokkos_driver")
    cxx = os.environ.get("HBT_KOKKOS_CXX", "mpicxx" if sys.platform == "darwin" else "g++")
    if sys.platform == "darwin":
        omp_prefix = os.environ.get("CONDA_PREFIX") if (os.environ.get("CONDA_PREFIX") and os.path.isfile(join(os.environ["CONDA_PREFIX"], "include", "omp.h"))) else "/opt/homebrew/opt/libomp"
        omp = ["-Xpreprocessor", "-fopenmp", "-I" + join(omp_prefix, "include"), "-L" + join(omp_prefix, "lib"), "-Wl,-rpath," + join(omp_prefix, "lib"), "-lomp"]
    else:
        omp = ["-fopenmp"]
    cmd = [cxx, "-std=c++20", "-O2", "-ffp-contract=off", "-Wall", "-I", SRC, "-I", join(k, "include"),
           join(TEST_DIR, "hbt_kokkos_driver.cc"), "-L", lib, "-Wl,-rpath," + lib, *omp, "-lkokkoscore", "-ldl", "-o", exe]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert r.returncode == 0, "Compilation failed:\n%s\n%s" % (" ".join(cmd), r.stderr[-6000:])
    return exe


@pytest.mark.parametrize("threads", [1, 4, 16])
def test_hbt_kokkos_host_backends(driver, threads):
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "OMP_PROC_BIND": "false"}
    r = subprocess.run([driver, "200000"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, env=env, cwd=TEST_DIR, timeout=3000)
    print(r.stdout)
    lines = [l for l in r.stdout.splitlines() if l.startswith("CASE") and " exec=" in l]
    assert r.returncode == 0 and "ALL PASS" in r.stdout, r.stdout[-6000:]
    assert len(lines) >= 3 and all(l.rstrip().endswith("PASS") for l in lines), "\n".join(lines)
    assert any("exec=OpenMP" in l for l in lines), "this test needs a Kokkos install with OpenMP:\n" + "\n".join(lines)
    for l in lines:   # every execution space of this install reads host memory: the bar is bitwise
        assert "bar bitwise" in l and l.count("values_not_bitwise=0;") == 2 and "only_in_one=0 " in l, l
