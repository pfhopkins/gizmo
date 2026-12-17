"""The metals the chemistry takes out of the gas phase are the metals in the dust (SGCHEM_DGR_REMY_RUYER14, no dust model).

The flag lowers the dust-to-gas ratio below the linear law under 0.26 Zsun (Remy-Ruyer+14). The grain-locked fractions of C, O and Si
(0.50, 0.217, 0.82 in the Milky Way) must fall with it: the locked C + O + Si is then the same share of the dust mass at every Z.
Production configuration (Config_stella_default.sh). The driver sets the metals of one cell at nine metallicities and asks the
chemistry's own input routine for the gas-phase abundances and the code's own dust-to-gas ratio for the dust. No chemistry is solved.

Bars, set before the first run:
  D1 at every Z > 0 the ratio (locked C + O + Si) / dust equals the one at solar Z to 1e-9;
  D2 the locked fraction of C, O and Si is the Milky Way value at 0.3, 1 and 3 Zsun (1e-9): nothing changes above the break;
  D3 at 0.1 Zsun the locked fraction of C is 0.50 x 0.1413 (Remy-Ruyer+14, table 1: 2.21 + (8.69 - x) against 0.96 + 3.10 (8.69 - x)
     at x = 7.69) to 1e-3, computed here, not taken from the code;
  D4 at Z = 0 nothing is locked, there is no dust, and all values are finite.
With locked fractions that do not depend on Z, D1 and D3 fail."""

import os
import shutil
import subprocess
import sys
import tempfile
from os.path import abspath, dirname, join

import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, link_test_driver, mpi_launch_command

TEST_NAME = "sgchem_depletion_follows_dust"
TEST_DIR = dirname(abspath(__file__))
REPO = abspath(join(TEST_DIR, "..", ".."))
DRIVER = join(TEST_DIR, "output", f"{TEST_NAME}_driver")
MW = np.array([0.50, 0.217, 0.82])  # locked fractions of C, O, Si


@pytest.fixture(scope="module")
def rows():
    if os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        pytest.skip("builds GIZMO; nothing to validate from external snapshots")
    cwd = os.getcwd(); os.chdir(REPO)
    try:
        build_gizmo_for_test(TEST_NAME, post_build=lambda: link_test_driver(join(TEST_DIR, f"{TEST_NAME}_driver.cc"), DRIVER))
    finally:
        os.chdir(cwd)
    run = tempfile.mkdtemp(prefix=f"{TEST_NAME}_"); os.makedirs(join(run, "output")); os.symlink(REPO, join(run, "gizmo"))
    subprocess.run([sys.executable, join(REPO, "test", "sgchem_cooling_path", "make_sgchem_cooling_path_ics.py"), join(run, f"{TEST_NAME}_ics.hdf5")], check=True)
    r = subprocess.run(mpi_launch_command(1) + [DRIVER, join(TEST_DIR, f"{TEST_NAME}.params")], capture_output=True, text=True, cwd=run)
    with open(join(TEST_DIR, "output", "driver.txt"), "w") as f:
        f.write(r.stdout + r.stderr)
    shutil.rmtree(run, ignore_errors=True)
    out = {}
    for l in r.stdout.splitlines():
        if l.startswith("DEP "):
            v = [float(x) for x in l.split()[1:]]
            out[v[0]] = dict(metal=np.array(v[1:4]), locked=np.array(v[4:7]), dust=v[7])
    assert r.returncode == 0 and len(out) == 9, "driver did not finish:\n" + (r.stdout + r.stderr)[-3000:]
    for z, q in sorted(out.items()):
        if z > 0:
            f = q["locked"] / q["metal"]
            print(f"RESULT Z = {z:g} Zsun: locked fraction C {f[0]:.5f} O {f[1]:.5f} Si {f[2]:.5f}; locked mass {q['locked'].sum():.4e}, dust {q['dust']:.4e}, "
                  f"ratio {q['locked'].sum() / q['dust']:.6f}")
    return out


def test_d1_locked_metals_follow_the_dust(rows):
    ratio = {z: q["locked"].sum() / q["dust"] for z, q in rows.items() if z > 0}
    bad = {z: round(r / ratio[1.0], 4) for z, r in ratio.items() if not abs(r / ratio[1.0] - 1) < 1e-9}
    assert not bad, f"locked C + O + Si per dust mass, relative to solar Z, at Z/Zsun: {bad}"


def test_d2_milky_way_fractions_above_the_break(rows):
    for z in (0.3, 1.0, 3.0):
        f = rows[z]["locked"] / rows[z]["metal"]
        assert np.all(np.abs(f / MW - 1) < 1e-9), f"Z = {z} Zsun: locked fractions {f}, Milky Way {MW}"


def test_d3_value_at_a_tenth_solar(rows):
    factor = 10 ** (2.21 - (0.96 + 3.10 * 1.0)) / 0.1  # dust-to-gas over the linear law at 12 + log(O/H) = 7.69
    f = rows[0.1]["locked"][0] / rows[0.1]["metal"][0]
    assert abs(f / (0.50 * factor) - 1) < 1e-3, f"locked fraction of C at 0.1 Zsun {f:.5f}, expected {0.50 * factor:.5f}"


def test_d4_metal_free(rows):
    q = rows[0.0]
    assert np.all(q["locked"] == 0) and q["dust"] == 0, f"Z = 0: locked {q['locked']}, dust {q['dust']}"
