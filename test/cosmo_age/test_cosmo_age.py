"""Cosmic time between two scale factors (evaluate_time_since_t_initial_in_Gyr, gravity/cosmology.cc).

Links cosmo_age_driver.cc against the build and compares the function, for flat, open and closed cosmologies and
formation scale factors from just below the present one down to 0.01, with an accurate integral of da / (a H(a)) over
the code's own hubble_function(). Every case must agree to 1e-6. Stellar ages in comoving runs come from this function.
"""

import os
import subprocess
from os.path import abspath, dirname, join

import pytest

from gizmo.test import build_gizmo_for_test, link_test_driver

TEST_NAME = "cosmo_age"
TEST_DIR = dirname(abspath(__file__))
REPO = abspath(join(TEST_DIR, "..", ".."))
EXE = join(TEST_DIR, "output", "cosmo_age_driver")


def test_cosmo_age():
    if os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        pytest.skip("builds GIZMO; nothing to validate from external snapshots")
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        build_gizmo_for_test(TEST_NAME, post_build=lambda: link_test_driver(join(TEST_DIR, "cosmo_age_driver.cc"), EXE))
    finally:
        os.chdir(cwd)
    r = subprocess.run([EXE], capture_output=True, text=True, cwd=TEST_DIR, timeout=600)
    print(r.stdout)
    lines = r.stdout.splitlines()
    assert any(l.startswith("DONE") for l in lines), f"driver did not finish (exit {r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    failed = [l for l in lines if l.startswith("FAIL")]
    assert not failed, "\n".join(failed)
