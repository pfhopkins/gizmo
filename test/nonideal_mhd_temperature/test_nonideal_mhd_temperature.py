"""The non-ideal MHD coefficients must be computed at the gas temperature.

calculate_and_assign_nonideal_mhd_coefficients() takes the temperature that enters its collision rates and grain
charging. Atomic and molecular gas at one temperature hold different internal energies (mean molecular weight 1.27
against 2.33), so a temperature estimated from the internal energy with one assumed molecular weight is wrong in one of
them (by 1.8x in cold atomic gas at n_H >~ 1e4 cm^-3, where the estimate assumes molecular gas).

Builds GIZMO with a STARFORGE non-ideal MHD configuration (coefficients from the ionization model), links
nonideal_driver.cc against its objects, and evaluates the coefficients for the pairs in cases.txt: atomic and molecular
cells at the same temperature, density, ionization, field and metallicity, in cold dense gas, where the model's neutral
mass is that of molecular gas in both. Each pair's Ohmic, Hall and ambipolar coefficients must agree to TOL.
No simulation is run; the build is the only slow part.
"""

import os
import subprocess
from os.path import abspath, dirname, join

import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, get_cooling_tables, link_test_driver

TEST_NAME = "nonideal_mhd_temperature"
TEST_DIR = dirname(abspath(__file__))
REPO = abspath(join(TEST_DIR, "..", ".."))
BUILD_DIR = join(TEST_DIR, "output")
DRIVER = join(BUILD_DIR, "nonideal_driver")

TOL = 1e-3  # relative difference of each coefficient between the atomic and the molecular cell of a pair


def _link_driver():
    link_test_driver(join(TEST_DIR, "nonideal_driver.cc"), DRIVER)


def _run_driver():
    get_cooling_tables(TEST_DIR)
    with open(join(TEST_DIR, "cases.txt")) as fin:
        r = subprocess.run([DRIVER, "nonideal_mhd_temperature.params"], stdin=fin, capture_output=True, text=True, cwd=TEST_DIR)
    assert r.returncode == 0, "driver failed:\n%s" % r.stderr[-4000:]
    cols = "id nH T fH2 Teos eta_ohm eta_hall eta_ad".split()
    a = np.array([l.split() for l in r.stdout.splitlines() if l[:1].isdigit()], dtype=float)
    return {c: a[:, j] for j, c in enumerate(cols)}


def test_nonideal_mhd_temperature():
    if os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        pytest.skip("builds GIZMO; nothing to validate from external snapshots")
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        build_gizmo_for_test(TEST_NAME, post_build=_link_driver)
    finally:
        os.chdir(cwd)
    r = _run_driver()
    ids = r["id"].astype(int)
    failures, npairs = [], 0
    for k in np.where(ids % 2 == 0)[0]:
        j = np.where(ids == ids[k] + 1)[0]
        assert len(j) == 1, "case %d has no molecular partner" % ids[k]
        j = j[0]
        assert r["fH2"][k] == 0 and r["fH2"][j] == 1, "pair %d: expected an atomic and a molecular cell" % ids[k]
        assert abs(r["Teos"][k] / r["Teos"][j] - 1) < 1e-6, "pair %d: the EOS temperatures differ" % ids[k]
        npairs += 1
        line = "  n_H %-6g T %-4g K:" % (r["nH"][k], r["T"][k])
        for c in ("eta_ohm", "eta_hall", "eta_ad"):
            ratio = r[c][k] / r[c][j]
            line += "  %s atomic/molecular %.6f" % (c, ratio)
            if not abs(ratio - 1) < TOL:
                failures.append("  pair %d (n_H %g, T %g K): %s atomic/molecular %.6f" % (ids[k], r["nH"][k], r["T"][k], c, ratio))
        print(line)
    assert npairs > 0
    assert not failures, "non-ideal coefficients depend on the internal energy at a fixed temperature:\n" + "\n".join(failures)
