"""The cooling function's self-absorption factor must not scale heating that is not the gas's own radiation.

RT_INFRARED builds multiply the gas's radiative cooling by fcorr = 1/(1 + tau_self^2), tau_self = (gas IR opacity) x
rho dx/2, the part of the gas's emission that escapes a cell of size dx. Heating by cosmic rays and by photoelectric
absorption is not radiation the gas's opacity can trap, so at a fixed physical state it must not depend on the cell size.

Builds GIZMO with the STARFORGE RT configuration, links self_absorption_driver.cc against its objects, and evaluates
CoolingRate for the states in cases.txt: gas, dust and the IR band at one temperature, so the gas-dust coupling, the
IR exchange through the gas opacity and the line cooling against the band vanish and the net rate is the heating
(cosmic rays; photoelectric absorption with a photoelectric band). Each state is evaluated at several cell sizes; the
first is thin to its own opacity, the others reach fcorr 0.15-0.92. The heating must not drop with the cell size
(TOL_DOWN) nor rise by more than TOL_UP. A heating rate scaled by fcorr drops by up to a factor 7.
No simulation is run; the build is the only slow part.
"""

import os
import subprocess
from os.path import abspath, dirname, join

import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, get_cooling_tables, link_test_driver

TEST_NAME = "cooling_self_absorption"
TEST_DIR = dirname(abspath(__file__))
REPO = abspath(join(TEST_DIR, "..", ".."))
BUILD_DIR = join(TEST_DIR, "output")
DRIVER = join(BUILD_DIR, "self_absorption_driver")

TOL_DOWN = 1e-3     # the net heating may not fall below the thin cell's by more than this (relative)
TOL_UP = 2e-2       # nor exceed it by more than this
MIN_FCORR = 0.5     # each group must reach a cell this optically thick to its own opacity, or the test is not sensitive


def _link_driver():
    link_test_driver(join(TEST_DIR, "self_absorption_driver.cc"), DRIVER)


def _run_driver():
    get_cooling_tables(TEST_DIR)
    with open(join(TEST_DIR, "cases.txt")) as fin:
        r = subprocess.run([DRIVER, "cooling_self_absorption.params"], stdin=fin, capture_output=True, text=True, cwd=TEST_DIR)
    assert r.returncode == 0, "driver failed:\n%s" % r.stderr[-4000:]
    cols = "id nH T G0 dx tau Q".split()
    a = np.array([l.split() for l in r.stdout.splitlines() if l[:1].isdigit()], dtype=float)
    return {c: a[:, j] for j, c in enumerate(cols)}


def test_cooling_self_absorption():
    if os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        pytest.skip("builds GIZMO; nothing to validate from external snapshots")
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        build_gizmo_for_test(TEST_NAME, post_build=_link_driver)
    finally:
        os.chdir(cwd)
    r = _run_driver()
    with open(join(TEST_DIR, "cases.txt")) as f:
        ncases = sum(1 for l in f if l[:1].isdigit())
    assert len(r["id"]) == ncases, "driver returned %d of %d cases" % (len(r["id"]), ncases)

    failures = []
    groups = (r["id"] // 100).astype(int)
    for g in np.unique(groups):
        k = np.where(groups == g)[0]
        ref, rest = k[0], k[1:]
        fcorr = 1.0 / (1.0 + r["tau"] ** 2)
        assert fcorr[ref] > 1 - 1e-6, "group %d: the reference cell is not thin to its own opacity (fcorr %.6g)" % (g, fcorr[ref])
        assert r["Q"][ref] > 0, "group %d: the reference state is not net heating (Q %.4g)" % (g, r["Q"][ref])
        assert fcorr[rest].min() < MIN_FCORR, "group %d: no cell thick to its own opacity (min fcorr %.3g)" % (g, fcorr[rest].min())
        print("\ngroup %d (n_H %g, T %g K, G0 %g): reference Q %.6e erg s^-1 cm^3" % (g, r["nH"][ref], r["T"][ref], r["G0"][ref], r["Q"][ref]))
        for j in rest:
            ratio = r["Q"][j] / r["Q"][ref]
            print("  dx %-8g pc  fcorr %.4f  Q / Q_ref %.6f" % (r["dx"][j], fcorr[j], ratio))
            if not (1 - TOL_DOWN <= ratio <= 1 + TOL_UP):
                failures.append("  %d: dx %g pc, fcorr %.4f: net heating %.6f of the thin cell's" % (r["id"][j], r["dx"][j], fcorr[j], ratio))
    assert not failures, "heating depends on the cell size at a fixed physical state:\n" + "\n".join(failures)
