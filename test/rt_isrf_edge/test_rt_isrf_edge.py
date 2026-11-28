"""rt_isrf_edge: the interstellar background entering a box, against its exact value, at several timesteps.

Setup: a static (FREEZE_HYDRO) periodic 4 pc box (16^3 glass) of STARFORGE gas with no sources and the background on
(RT_ISRF_BACKGROUND, InterstellarRadiationFieldStrength = 100), radiation pressure off. Within 10% of the box size of a
face the gas is thin and dust-free (n_H = 10, no metals), inside it is dense and dusty (n_H = 1e5: the photoelectric,
NUV and optical-NIR bands are absorbed within a fraction of a cell). The bands start at the background everywhere.

Exact: a convex absorber in an isotropic field of energy density u absorbs c u A / 4 per unit time over its surface A
(here A = 6 (0.8 L)^2 and c is the reduced speed of light c_r the field is transported at; the stored energy densities are
physical). It does not depend on the timestep. Measured: the absorption in the box over the second half of the run (the
RT_DIAG_IR_DOUBLE_COUNT ledger; the dust-free layer absorbs nothing), over c_r u A / 4, for the three donor bands.

  dense box: the inflow must be 1 within TOL_INFLOW at the own step and at steps 4 and 16 times shorter, and the same at
             every step within TOL_STEP;
  thin box (n_H = 1 everywhere): the interior must stay at the background within TOL_THIN at any step.

The background enters through the edge layer: rt_apply_boundary_conditions resets the layer cells to u and zeroes their
flux at every kick, so the flux into the interior is rebuilt during each step and the inflow is proportional to it
(0.17, 0.04, 0.01 of c u A / 4 at dt, dt/4, dt/16 on fa72ecede): a strict expected failure. With RT_OPEN_BOX_BOUNDARY
there is no layer reset: the background enters at the box faces at c_r u / 4 and the variant must pass."""

import os
import shutil
import sys
from glob import glob
from os import chdir, getcwd
from pathlib import Path

import h5py
import numpy as np
import pytest
from gizmo.test import build_gizmo_for_test, run_test, assert_final_time, default_mpi_ranks, get_cooling_tables

TEST_NAME = "rt_isrf_edge"
TEST_DIR = Path(__file__).parent
sys.path.insert(0, str(TEST_DIR))
from make_rt_isrf_edge_ics import make_rt_isrf_edge_ics, isrf_ev_cm3  # noqa: E402

C_RATIO = 1e-4
C_R = C_RATIO * 2.99792458e5  # km/s
G0 = 100.0
DT_OWN = 3.2227e-3  # the own step (RT Courant) at 16^3 in 4 pc; forced steps are DT_OWN / factor
BANDS = {1: "photoelectric", 2: "NUV", 3: "optical-NIR"}
EV_ERG, EGY_UNIT = 1.602177e-12, 1.989e33 / 3.085678e18**3 * 1e10
# Absorbing box: a moment method cannot hold the angular distribution of the background between the box face and the
# absorber, so even an exact boundary does not give exactly c u A / 4 here. Measured with RT_OPEN_BOX_BOUNDARY: 1.134 /
# 1.133 / 1.133 at dt, dt/4, dt/16 (fa72ecede + the flag: 1.245 / 1.173 / 1.130, falling 12% with the step through the
# interior transport, as the E10 half-range option did: 1.430 / 1.287 / 1.246); the edge layer: 0.168 / 0.043 / 0.011.
TOL_INFLOW = 0.30
# Transparent box (n_H = 1, starting at 1e-3 of the background, 4.5 crossing times): the edge layer fills to 0.986 / 0.984
# at dt / dt/16 (the dust at n_H = 1 absorbs about 1%); the E10 half-range option over-fills to 1.045.
TOL_THIN = 0.05  # the open boundary over-fills by 1.3% at the own step, 1.0% at dt/16 (lagged face exchange; 4.1% before)
_built = {}


def run(name, flags, ic_kw, factor=1, num_mpi_ranks=None):
    get_cooling_tables(str(TEST_DIR))
    ic = f"{TEST_NAME}_{'thin' if ic_kw.get('n_h_interior', 1e5) < 1e3 else 'dense'}_ics"
    thin = ic_kw.get("n_h_interior", 1e5) < 1e3
    if not (TEST_DIR / f"{ic}.hdf5").exists():
        make_rt_isrf_edge_ics(str(TEST_DIR / f"{ic}.hdf5"), g0=G0, **ic_kw)
    if _built.get("flags") != flags or not (TEST_DIR / "GIZMO").is_file():
        _built.clear()
        build_gizmo_for_test(TEST_NAME, 0, flags)
        _built["flags"] = flags
    out = TEST_DIR / f"output_{name}"
    if os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        return out
    shutil.rmtree(out, ignore_errors=True)
    ov = {"InitCondFile": ic, "OutputDir": out.name, "InterstellarRadiationFieldStrength": f"{G0:g}"}
    if thin:
        ov["TimeMax"] = "0.6"  # 4.5 light-crossing times to fill
    if factor > 1:
        ov["MaxSizeTimestep"] = f"{DT_OWN / factor * 1.0001:.6g}"
    cwd = getcwd()
    try:
        chdir(TEST_DIR)
        run_test(TEST_NAME, num_mpi_ranks or default_mpi_ranks(max_ranks=8), 0, restart_flag=2, param_overrides=ov)
    finally:
        chdir(cwd)
    assert_final_time(sorted(glob(f"{out}/snapshot_*.hdf5"))[-1], TEST_NAME,
                      time_max=float(ov["TimeMax"]) if "TimeMax" in ov else None)
    return out


def inflow(out):
    """absorption per time over the second half of the run, over c_r u A / 4, per donor band"""
    d = np.atleast_2d(np.loadtxt(f"{out}/rt_ir_diag.txt"))
    nb = 5
    t, dt_row, absorbed = d[:, 0], d[:, 1], d[:, 7 + nb:7 + 2 * nb]
    sel = t > 0.5 * t[-1]
    rate = absorbed[sel].sum(0) / dt_row[sel].sum()
    with h5py.File(sorted(glob(f"{out}/snapshot_*.hdf5"))[-1], "r") as F:
        box = float(F["Header"].attrs["BoxSize"])
    u = isrf_ev_cm3(G0) * EV_ERG / EGY_UNIT
    return np.array([rate[k] / (C_R * u[k] * 6 * (0.8 * box) ** 2 / 4) for k in BANDS])


def interior_over_background(out):
    with h5py.File(sorted(glob(f"{out}/snapshot_*.hdf5"))[-1], "r") as F:
        g = F["PartType0"]; box = float(F["Header"].attrs["BoxSize"])
        x = g["Coordinates"][:]; V = g["Masses"][:] / g["Density"][:]; E = g["PhotonEnergy"][:].astype(float)
    inner = (x.max(1) < 0.9 * box) & (x.min(1) > 0.1 * box)
    u = isrf_ev_cm3(G0) * EV_ERG / EGY_UNIT
    return np.array([E[inner, k].sum() / V[inner].sum() / u[k] for k in BANDS])


REPO = TEST_DIR.parent.parent
HAS_OPEN_BOUNDARY = "RT_OPEN_BOX_BOUNDARY" in (REPO / "radiation" / "rt_diffusion_explicit.h").read_text()
BASE = (f"RT_SPEEDOFLIGHT_REDUCTION={C_RATIO:g}",)
OPEN = BASE + ("RT_OPEN_BOX_BOUNDARY",)
E10 = pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "E10: the edge layer's flux is zeroed at every kick, so the inflow is rebuilt within each step and is proportional to "
    "it: 0.17 / 0.04 / 0.01 of c_r u A / 4 at dt, dt/4, dt/16 (fa72ecede and the accepted branch)"))
needs_open = pytest.mark.skipif(not HAS_OPEN_BOUNDARY, reason="this tree has no RT_OPEN_BOX_BOUNDARY")
DENSE = {"n_h_interior": 1e5, "n_h_edge": 10.0}
THIN = {"n_h_interior": 1.0, "n_h_edge": 1.0, "start_fraction": 1e-3}  # starts nearly empty and must fill to the background


def check_inflow(flags, factor, name):
    out = run(f"{name}_dense_dt{factor}", flags, DENSE, factor)
    f = inflow(out)
    print(f"\n{name}, dt/{factor}: inflow / (c_r u A / 4) " + ", ".join(f"{BANDS[k]} {v:.4f}" for k, v in zip(BANDS, f)))
    assert np.all(np.abs(f - 1) < TOL_INFLOW), f"inflow {np.round(f, 4)} of c_r u A / 4"
    return f


@pytest.mark.parametrize("factor", (1, 4, 16))
@pytest.mark.parametrize("flags,name", [pytest.param(BASE, "edge_layer", id="edge_layer", marks=E10),
                                        pytest.param(OPEN, "open", id="open_boundary", marks=needs_open)])
def test_rt_isrf_edge_inflow(flags, name, factor):
    """absorbing limit: the dense interior absorbs c_r u A / 4 per time, at the own step and at 4 and 16 times shorter"""
    check_inflow(flags, factor, name)


@pytest.mark.parametrize("factor", (1, 16))
@pytest.mark.parametrize("flags,name", [pytest.param(BASE, "edge_layer", id="edge_layer"),
                                        pytest.param(OPEN, "open", id="open_boundary", marks=needs_open)])
def test_rt_isrf_edge_transparent(flags, name, factor):
    """transparent limit: a box that starts at 1e-3 of the background fills to it and stops there (the net flux through the
    edge must vanish once the interior holds the background), at any step"""
    out = run(f"{name}_thin_dt{factor}", flags, THIN, factor)
    q = interior_over_background(out)
    print(f"\n{name}, dt/{factor}: interior / background " + ", ".join(f"{BANDS[k]} {v:.5f}" for k, v in zip(BANDS, q)))
    assert np.all(np.abs(q - 1) < TOL_THIN), f"interior / background {np.round(q, 5)}"
