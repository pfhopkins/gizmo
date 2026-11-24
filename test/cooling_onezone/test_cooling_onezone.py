"""One-zone checks of the cooling rate and of the implicit cooling step (DoCooling).

Builds GIZMO with the STARFORGE cooling configuration, without and with radiative transfer, links
cooling_onezone_driver.cc against its objects, and calls the production routines on single cells:

  hot gas       the net cooling rate above 1e6 K must not depend on whether the build has radiative transfer:
                dust is destroyed in hot gas, and what is left is the same H/He/metal cooling in both builds.
  floor         a cell that is still cooling at the temperature floor ends the step at the floor, whatever the
                timestep (non-RT build with MinGasTemp = 10 K, where dense gas is still cooling at the floor).
No simulation is run; the two builds are the only slow part.
"""

import os
import subprocess
from os.path import abspath, dirname, join

import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, get_cooling_tables, link_test_driver, variant_suffix

TEST_NAME = "cooling_onezone"
TEST_DIR = dirname(abspath(__file__))
REPO = abspath(join(TEST_DIR, "..", ".."))
PARAMS = join("..", "dust_temp_solvers", "dust_temp_solvers.params")  # any STARFORGE parameter file; relative, GIZMO truncates long paths
RT_FLAGS = ("SINGLE_STAR_FB_RAD",)

_drivers = {}


def _driver(flags=()):
    """Build GIZMO with the test's Config.sh plus flags and link the driver against it (once per pytest session)."""
    if flags not in _drivers:
        exe = join(TEST_DIR, "output", "cooling_onezone_driver" + variant_suffix(flags))
        cwd = os.getcwd()
        os.chdir(REPO)
        try:
            build_gizmo_for_test(TEST_NAME, extra_config_flags=flags, post_build=lambda: link_test_driver(join(TEST_DIR, "cooling_onezone_driver.cc"), exe))
        finally:
            os.chdir(cwd)
        get_cooling_tables(TEST_DIR)
        _drivers[flags] = exe
    return _drivers[flags]


def _run(flags, mode, cases, min_gas_temp=None):
    args = [_driver(flags), PARAMS, mode] + ([str(min_gas_temp)] if min_gas_temp is not None else [])
    stdin = "".join("%g %g %g\n" % c for c in cases)
    r = subprocess.run(args, input=stdin, capture_output=True, text=True, cwd=TEST_DIR)
    assert r.returncode == 0, "driver failed:\n%s" % r.stderr[-4000:]
    rows = np.array([l.split()[1:] for l in r.stdout.splitlines() if l.startswith("RESULT")], dtype=float)
    assert len(rows) == len(cases), "driver returned %d of %d cases" % (len(rows), len(cases))
    return rows


pytestmark = pytest.mark.skipif(bool(os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN")), reason="builds GIZMO; nothing to validate from external snapshots")


def test_hot_gas_cooling_independent_of_rt():
    cases = [(nH, T, 1e-5) for nH in (1.0, 100.0) for T in 10 ** np.arange(6.0, 9.01, 0.5)]
    nort, rt = _run((), "lambda", cases), _run(RT_FLAGS, "lambda", cases)
    ratio = rt[:, 2] / nort[:, 2]
    print("\nT [K], net cooling rate with RT / without: " + "  ".join("%.3g: %.4g" % (T, x) for T, x in zip(rt[:, 1], ratio)))
    assert np.all(np.abs(ratio - 1) < 0.02), "hot-gas cooling differs between the RT and non-RT builds by up to a factor %.3g (at T = %.3g K)" % (ratio.max(), rt[np.argmax(ratio), 1])


def test_cooling_stops_at_floor():
    cases = [(1e8, T, dt) for T in (10.5, 12.0, 30.0) for dt in (1e-5, 1e-3)]
    r = _run((), "docool", cases, min_gas_temp=10)
    print("\nnH, T, dt, u_new/u_floor: " + "  ".join("(%g, %g, %g): %.4g" % tuple(x[:4]) for x in r))
    assert np.all(r[:, 3] >= 1 - 1e-10), "DoCooling returned an energy below the floor: u/u_floor = %.3g" % r[:, 3].min()

