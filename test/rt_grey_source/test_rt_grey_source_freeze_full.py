"""The grey point source (test_rt_grey_source.py setup, 16^3, own step) with FREEZE_HYDRO_FULL: the gas is a fixed
background. Its velocity, density, kernel size, mass, position and internal energy must not change between the first
and the last snapshot (exactly: no source term acts on them in this problem), the radiation must still be injected and
absorbed (energy ledger), and the momentum the radiation would have given the gas must be recorded in
FrozenGasRadMomentumForce + FrozenGasRadMomentumInjection: per time inside R, over the exact (L/c)(1 - exp(-kappa rho R)),
it must equal the same ratio for the momentum the gas receives under FREEZE_HYDRO alone, measured from its velocity, and
1, both within TOL_MOMENTUM of test_rt_grey_source_momentum (the same quantity). The second is the known defect that test
marks (N13, E11)."""

import shutil
import sys
from glob import glob
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import test_rt_grey_source as G  # noqa: E402
import rt_grey_exact as X  # noqa: E402

FULL = G.flags_for(static=False) + ("FREEZE_HYDRO_FULL",)
FROZEN = ("Velocities", "Density", "KernelMaxRadius", "Masses", "Coordinates", "InternalEnergy")
LEDGER = ("FrozenGasRadMomentumForce", "FrozenGasRadMomentumInjection")


V_FLOW = 1.0  # km/s: amplitude of the prescribed flow, div v up to 3 (2 pi / box) V_FLOW


def full_run():
    return G.cached("full_own", FULL, n_side=16)


def flow_run():
    """the same problem on a prescribed, divergent gas flow v_k = V_FLOW sin(2 pi x_k / box): with the velocity frozen
    the density and kernel size must still not drift with div v"""
    ic = G.TEST_DIR / "rt_grey_source_16_ics.hdf5"
    if not ic.exists():
        G.make_rt_grey_source_ics(str(ic), n_side=16)
    flow = G.TEST_DIR / "rt_grey_source_16_flow_ics.hdf5"
    shutil.copy(ic, flow)
    with h5py.File(flow, "r+") as f:
        box = f["Header"].attrs["BoxSize"]
        g = f["PartType0"]
        g["Velocities"][...] = V_FLOW * np.sin(2 * np.pi * g["Coordinates"][:] / box)
    return G.cached("full_flow", FULL, n_side=16, overrides={"InitCondFile": flow.stem})


def gas(fn, keys):
    with h5py.File(fn, "r") as f:
        g = f["PartType0"]
        order = np.argsort(g["ParticleIDs"][:])
        return {k: g[k][:][order] for k in keys}


def ledger_rate(out):
    """radial momentum per time inside box/8, box/4, box/2 from the frozen-gas ledger over the second half of the run,
    over the exact rate; as G.steady does from the gas velocity"""
    snaps = sorted(glob(f"{out}/snapshot_*.hdf5"))
    s1, s0 = X.read_snapshot(snaps[-1]), X.read_snapshot(snaps[len(snaps) // 2])
    r = G.steady(out)
    rate = []
    for s, fn in ((s1, snaps[-1]), (s0, snaps[len(snaps) // 2])):
        with h5py.File(fn, "r") as f:
            p = sum(f["PartType0"][k][:].astype(np.float64) for k in LEDGER)
        pr = (p * s["d"]).sum(1) / np.maximum(s["r"], 1e-30)
        rate.append(np.array([pr[s["r"] < R].sum() for R in r["radii"]]))
    ex = X.exact_momentum_rate(r["L"], r["k"], r["radii"], s=s1, c_r=r["c_r"])
    return (rate[0] - rate[1]) / (s1["t"] - s0["t"]) / ex


def drift(out):
    """largest change between the first and the last snapshot of |v|, rho and kernel size"""
    snaps = sorted(glob(f"{out}/snapshot_*.hdf5"))
    a, b = gas(snaps[0], FROZEN), gas(snaps[-1], FROZEN)
    return (np.abs(b["Velocities"]).max(), np.abs(b["Density"] / a["Density"] - 1).max(),
            np.abs(b["KernelMaxRadius"] / a["KernelMaxRadius"] - 1).max())


@pytest.mark.parametrize("flow", [pytest.param(False, id="at_rest"), pytest.param(True, id="prescribed_flow")])
def test_freeze_hydro_full_static_background(flow):
    """velocity as in the ICs; density, kernel size, mass, position identical in the first and last snapshots; and the
    internal energy at rest (on the flow the radiation work term v.F changes it, as it should)"""
    out = flow_run() if flow else full_run()
    snaps = sorted(glob(f"{out}/snapshot_*.hdf5"))
    a, b = gas(snaps[0], FROZEN), gas(snaps[-1], FROZEN)
    if not flow:
        dv, drho, dh = drift(G.cached("inv_own", G.flags_for(), n_side=16))
        print(f"\nFREEZE_HYDRO alone, first to last snapshot: max |v| {dv:.3g} km/s, max |drho/rho| {drho:.3g}, max |dh/h| {dh:.3g}")
    ic = G.TEST_DIR / f"rt_grey_source_16{'_flow' if flow else ''}_ics.hdf5"
    with h5py.File(ic, "r") as f:
        v_ic = f["PartType0/Velocities"][:][np.argsort(f["PartType0/ParticleIDs"][:])]
    assert np.array_equal(b["Velocities"], v_ic.astype(b["Velocities"].dtype)), "gas velocities differ from the ICs"
    for k in [k for k in FROZEN if not (flow and k == "InternalEnergy")]:
        assert np.array_equal(a[k], b[k]), f"{k} changed between the first and the last snapshot: max |d| {np.abs(b[k] - a[k]).max():.3g}"


def test_freeze_hydro_full_radiation_evolves():
    """the frozen gas still absorbs: the injected energy is accounted for (absorbed + field) as without the flag"""
    out = full_run()
    f, led = G.ledger_injected(out), G.ledger_closure(out)
    print(f"\ninjected / ((c_r/c) L t) = {f:.6f}, ledger residual {led:+.3g}")
    assert abs(f - 1) < G.TOL_LUMINOSITY, f"injected {f:.6f} of (c_r/c) L t"
    assert abs(led) < G.TOL_LEDGER, f"1 - (absorbed + field) / injected = {led:+.4g}"


def test_freeze_hydro_full_momentum_ledger():
    """the recorded momentum is the momentum the gas receives without the flag (from its velocity, FREEZE_HYDRO)"""
    full = ledger_rate(full_run())
    ref = G.steady(G.cached("inv_own", G.flags_for(), n_side=16))["mom"]
    print(f"\nledger momentum / exact {np.round(full, 4)}; FREEZE_HYDRO gas momentum / exact {np.round(ref, 4)}")
    assert np.all(full > 0), f"ledger momentum / exact {np.round(full, 4)}"
    assert np.all(np.abs(full - ref) < G.TOL_MOMENTUM), f"ledger {np.round(full, 4)} against gas momentum {np.round(ref, 4)}"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "N13, E11 (as test_rt_grey_source_momentum): the gas gets the local-extinction kick at injection and the M1 force on "
    "the retained flux as well: 2.12 / 1.71 / 1.59 of (L/c)(1 - exp(-kappa rho R)) at 16^3, R = 1, 2, 4 pc (injection "
    "1.52 / 0.99 / 0.78, force 0.59 / 0.71 / 0.81)"))
def test_freeze_hydro_full_momentum_exact():
    """the recorded momentum per time inside R against (L/c)(1 - exp(-kappa rho R))"""
    full = ledger_rate(full_run())
    print(f"\nledger momentum / exact {np.round(full, 4)}")
    assert np.all(np.abs(full - 1) < G.TOL_MOMENTUM), f"ledger momentum / exact {np.round(full, 4)}"
