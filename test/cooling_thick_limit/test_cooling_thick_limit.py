"""Optically-thick cooling limit of CoolingRate (builds without radiative transfer).

CoolingRate returns Q per nH^2, i.e. Q nH per hydrogen nucleus, with nH = HYDROGEN_MASSFRAC rho/m_p. Where the cell is an
opaque slab of column Sigma, the rate is capped at the slab's black-body loss sigma T^4 / ((1 + tau) Sigma) per gram, so per
hydrogen nucleus it is that times the mass per nucleus, m_p / HYDROGEN_MASSFRAC. The test builds GIZMO, links
cooling_thick_limit_driver.cc against its objects, evaluates the rate in dense, opaque, fully molecular cells where the cap
binds, and checks the mass per nucleus the returned rate implies. No simulation is run; the build is the only slow part.
"""

import os
import subprocess
from os.path import abspath, dirname, join

import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, get_cooling_tables, link_test_driver

TEST_NAME = "cooling_thick_limit"
TEST_DIR = dirname(abspath(__file__))
REPO = abspath(join(TEST_DIR, "..", ".."))
PARAMS = join("..", "dust_temp_solvers", "dust_temp_solvers.params")  # any STARFORGE parameter file; relative, GIZMO truncates long paths
HYDROGEN_MASSFRAC = 0.76

# (nH [cm^-3], T [K], Sigma [g/cm^2]): opaque cells whose optically thin net cooling exceeds the slab cap by a large factor
CASES = [(1e10, 100.0, 10.0), (1e10, 300.0, 10.0), (1e11, 100.0, 1.0), (1e11, 300.0, 10.0), (1e12, 100.0, 1.0), (1e12, 300.0, 10.0)]

pytestmark = pytest.mark.skipif(bool(os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN")), reason="builds GIZMO; nothing to validate from external snapshots")


def test_thick_limit_is_per_hydrogen_nucleus():
    exe = join(TEST_DIR, "output", "cooling_thick_limit_driver")
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        build_gizmo_for_test(TEST_NAME, post_build=lambda: link_test_driver(join(TEST_DIR, "cooling_thick_limit_driver.cc"), exe))
    finally:
        os.chdir(cwd)
    get_cooling_tables(TEST_DIR)
    r = subprocess.run([exe, PARAMS], input="".join("%g %g %g\n" % c for c in CASES), capture_output=True, text=True, cwd=TEST_DIR)
    assert r.returncode == 0, "driver failed:\n%s" % r.stderr[-4000:]
    rows = np.array([l.split()[1:] for l in r.stdout.splitlines() if l.startswith("RESULT")], dtype=float)
    assert len(rows) == len(CASES), "driver returned %d of %d cases" % (len(rows), len(CASES))
    m_eff = rows[:, 4]
    print("\nnH, T, Sigma, tau, mass per H nucleus implied by the capped rate [m_p]: "
          + "  ".join("(%g, %g, %g, %.3g): %.6f" % tuple(x) for x in rows))
    expected = 1.0 / HYDROGEN_MASSFRAC
    assert np.all(np.abs(m_eff / expected - 1) < 1e-6), (
        "the optically-thick cap implies %.4f m_p per hydrogen nucleus (expected m_p/%.2f = %.4f)"
        % (m_eff[np.argmax(np.abs(m_eff / expected - 1))], HYDROGEN_MASSFRAC, expected))
