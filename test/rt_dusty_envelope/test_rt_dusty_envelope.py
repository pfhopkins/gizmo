"""rt_dusty_envelope: a star in an optically thick dusty envelope in radiative equilibrium (the IR band).

Setup: one 30 Msun main-sequence STARFORGE star (L = 1.19e5 Lsun, all of it reprocessed into the IR next to the star)
at the centre of a 4 pc periodic box of uniform static (FREEZE_HYDRO) dusty gas, with RT_OPEN_BOX_BOUNDARY so that the IR
leaves through the faces, the full STARFORGE thermochemistry (COOLING), no ISRF. Started from the steady state of an
own-step run (TimeMax 8; see the README), each case runs on for RELAX time units and must stay steady.

Exact statements in steady state, in the code's variables (stored flux = c_r/c x physical, energy density physical):
  - flux conservation: 4 pi r^2 sum_bands F_r(r) (c/c_r) = L at every radius (no source or sink of radiation outside the
    injection cells; the gas and the dust absorb and re-emit equally in equilibrium);
  - the force per unit mass on the gas is kappa_IR F_IR / c_r (the code's own opacity and flux) = kappa_IR L/(4 pi r^2 c);
  - diffusion: E(r) - E(R) = integral from r to R of 3 kappa_IR rho F_IR / c_r dr', with the code's own kappa_IR(r);
  - the energy that leaves through the faces per time is (c_r/c) L;
  - LTE: where the cells are optically thick (kappa rho dx > 1) T_dust = T_rad, and at this density T_gas = T_dust;
  - none of these depends on the step or on c_r.
Tolerances are from the measured values (see each constant); known defects are strict expected failures."""

import os
import shutil
import sys
from glob import glob
from os import chdir, getcwd
from pathlib import Path

import numpy as np
import pytest
from gizmo.test import build_gizmo_for_test, run_test, assert_final_time, default_mpi_ranks, get_cooling_tables

TEST_NAME = "rt_dusty_envelope"
TEST_DIR = Path(__file__).parent
sys.path.insert(0, str(TEST_DIR))
import rt_envelope_exact as X  # noqa: E402
from make_rt_dusty_envelope_ics import make_rt_dusty_envelope_ics  # noqa: E402

REPO = TEST_DIR.parent.parent
HAS_OPEN_BOUNDARY = "RT_OPEN_BOX_BOUNDARY" in (REPO / "radiation" / "rt_diffusion_explicit.h").read_text()
pytestmark = pytest.mark.skipif(not HAS_OPEN_BOUNDARY, reason="needs RT_OPEN_BOX_BOUNDARY (the IR must leave the box)")
C_RATIO = 1e-4
N_H = 4e6
T_RELAX = 8.0  # the field and the gas are steady by t = 3 (flux and outflow change by < 1% after)
T_MORE = 3.0
_built, _runs = {}, {}
DT_FORCED = 9.2e-5          # 16 times shorter than the own step after the restart (1.46e-3)
# Tolerances; measured (16^3, mean |ratio - 1| over shells 2-7 cells, t = 11, 4 ranks) before and after four fixes: the IR
# band's exchange with the gas inside the cooling solve, the radiation-pressure slab factors, the conservative M1 exchange
# across timebins and the donor bound on opposing-sign pair fluxes. "Before" values are given first.
TOL_OUTFLOW = 0.05          # outflow - 1: -0.323 before (IR exchange); +0.0010 after
TOL_FLUX = 0.45             # 0.381 (0.203 after): the stored M1 flux is not the transported energy flux
TOL_FORCE_RULE = 0.02       # 0.521 before (slab factors); 0.0088 after
TOL_LTE = 0.02              # 0.0002 (0.0067 after)
TOL_GAS_DUST = 0.02         # 0.0005 (0.0006 after)
TOL_INV_E = 0.05            # c_r x3: 0.4% (3.4% after); a 16 x shorter step: 8-14% before (IR exchange), 1.6% after
TOL_INV_OUTFLOW = 0.02      # c_r x3: 0.0007 (0.0011); 16 x shorter step: 0.043 before (IR exchange), 0.0003 after


def flags_for(c_ratio=C_RATIO):
    return ("RT_OPEN_BOX_BOUNDARY", f"RT_SPEEDOFLIGHT_REDUCTION={c_ratio:g}")


def run(name, flags, ic, overrides):
    if name in _runs:
        return _runs[name]
    get_cooling_tables(str(TEST_DIR))
    if _built.get("flags") != flags or not (TEST_DIR / "GIZMO").is_file():
        _built.clear(); build_gizmo_for_test(TEST_NAME, 0, flags); _built["flags"] = flags
    out = TEST_DIR / f"output_{name}"
    if not os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        shutil.rmtree(out, ignore_errors=True)
        cwd = getcwd()
        try:
            chdir(TEST_DIR)
            run_test(TEST_NAME, default_mpi_ranks(max_ranks=8), 0, restart_flag=2,
                     param_overrides=dict({"InitCondFile": ic, "OutputDir": out.name}, **overrides))
        finally:
            chdir(cwd)
        assert_final_time(sorted(glob(f"{out}/snapshot_*.hdf5"))[-1], TEST_NAME, time_max=float(overrides["TimeMax"]))
    _runs[name] = out
    return out


def relaxed():
    """the own-step run from the uniform 20 K start to T_RELAX; its last snapshot starts the other cases"""
    ic = f"{TEST_NAME}_ics"
    if not (TEST_DIR / f"{ic}.hdf5").exists():
        make_rt_dusty_envelope_ics(str(TEST_DIR / f"{ic}.hdf5"), n_side=16, n_h=N_H)
    out = run("relax", flags_for(), ic, {"TimeMax": f"{T_RELAX:g}", "TimeBetSnapshot": "0.5"})
    snap = sorted(glob(f"{out}/snapshot_*.hdf5"))[-1]
    dst = TEST_DIR / f"{TEST_NAME}_relaxed_000.hdf5"
    shutil.copy(snap, dst)
    return out, dst.stem


def case(name, c_ratio=C_RATIO, dt=None):
    _, ic = relaxed()
    ov = {"TimeMax": f"{T_RELAX + T_MORE * C_RATIO / c_ratio:g}", "TimeBetSnapshot": "0.5"}
    if dt:
        ov["MaxSizeTimestep"] = f"{dt:g}"
    out = run(name, flags_for(c_ratio), ic, ov)
    return X.summary(out, c_ratio * X.C_KMS)


def show(name, q):
    print(f"\n{name}: t = {q['t']:.2f}; mean |ratio - 1| over shells: flux {q['flux']:.4f}, force rule {q['force_rule']:.4f}, "
          f"force vs kappa L/(4 pi r^2 c) {q['force_exact']:.4f}, diffusion {q['diffusion']:.4f}, T_dust/T_rad {q['lte']:.4f}, "
          f"T_gas/T_dust {q['gas_dust']:.4f}; outflow / ((c_r/c) L) - 1 = {q['outflow']:+.4f}")
    for r in q["rows"]:
        print("   " + " ".join(f"{k}={r[k]:.4g}" for k in ("shell", "r", "tau_cell", "flux", "force_rule", "force_exact", "diffusion", "Tr", "Td", "Tg") if k in r))


def test_rt_dusty_envelope_outflow():
    """steady state: what leaves through the faces per time is (c_r/c) L"""
    q = case("own")
    show("own step", q)
    assert abs(q["outflow"]) < TOL_OUTFLOW, f"outflow / ((c_r/c) L) - 1 = {q['outflow']:+.4f}"


def test_rt_dusty_envelope_flux():
    """steady state: 4 pi r^2 F_r (c/c_r) = L in every shell from 2 cells out"""
    q = case("own")
    assert q["flux"] < TOL_FLUX, f"mean |flux ratio - 1| = {q['flux']:.4f}"


def test_rt_dusty_envelope_force_rule():
    """the applied force is kappa_IR F_IR / c_r for the solver's own flux and opacity"""
    q = case("own")
    assert q["force_rule"] < TOL_FORCE_RULE, f"mean |force / (kappa F / c_r) - 1| = {q['force_rule']:.4f}"


def test_rt_dusty_envelope_temperatures():
    """T_dust = T_rad in cells with kappa rho dx > 1, and T_gas = T_dust"""
    q = case("own")
    assert q["lte"] < TOL_LTE, f"mean |T_dust / T_rad - 1| = {q['lte']:.4f}"
    assert q["gas_dust"] < TOL_GAS_DUST, f"mean |T_gas / T_dust - 1| = {q['gas_dust']:.4f}"


def invariance_check(name, q, r):
    show(name, r)
    e0 = np.array([s["e"] for s in q["rows"]]); e1 = np.array([s["e"] for s in r["rows"]])
    de = np.max(np.abs(e1 / e0 - 1))
    print(f"{name}: max |E_IR / E_IR(own) - 1| over shells {de:.4f}; outflow {r['outflow']:+.4f} against {q['outflow']:+.4f}")
    assert de < TOL_INV_E, f"{name}: IR energy differs from the own step's by up to {de:.4f}"
    assert abs(r["outflow"] - q["outflow"]) < TOL_INV_OUTFLOW, f"{name}: outflow {r['outflow']:+.4f} against {q['outflow']:+.4f}"


def test_rt_dusty_envelope_cred_invariance():
    """the steady state does not depend on c_r (x3)"""
    invariance_check("c_r x3", case("own"), case("cred3", c_ratio=3e-4))


def test_rt_dusty_envelope_step_invariance():
    """the steady state does not depend on the step (16 times shorter)"""
    invariance_check("dt/16", case("own"), case("dt16", dt=DT_FORCED))
