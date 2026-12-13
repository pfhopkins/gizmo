"""resolvedism_softening: with GALSF_RESOLVEDISM and self-gravity the gas softening is the gas kernel radius with the floor
MinGasKernelRadiusFractional x SofteningGas (default 1, left unset here), and single stars keep their fixed softening.

Problem: the Evrard (1988) collapse (M = R = G = 1, rho = 1/(2 pi r), u = 0.05) with 8 single stars at rest inside the sphere,
read from the ICs (INPUT_READ_STELLA_STARS). The Config does not name ADAPTIVE_GRAVSOFT_FORGAS: GALSF_RESOLVEDISM must switch it on.
Checks, at every snapshot to t = 0.8 (all are evaluated, failures reported together):
  - gas_kernel: at t = 0 gas softening = gas kernel radius (later the snapshot holds each element's softening of its last active
    step, so the two differ by the drift since); at t = 0.8 softening and kernel radius reach >= 3x the floor and >= 2% sit at it;
  - gas_floor: gas kernel radius and softening never below the floor; at t = 0.8 at least 2% of the gas sits at it;
  - stars: softening = 2.8 x Softening_Type4 (cubic-spline kernel radius), records kept, no star formed;
  - energy: total energy (kinetic + thermal + potential) conserved to 2% of |E(0)| through collapse and bounce.
"""
import glob
from os import path

import h5py
import numpy as np
import pytest

from gizmo.test import (assert_final_time, build_and_run_test, clean_test_outputs, default_mpi_ranks,
                        default_omp_threads, parse_params, variant_output_dir)

TEST_NAME = "resolvedism_softening"
TEST_DIR = f"test/{TEST_NAME}"
IC_FILE = f"{TEST_DIR}/{TEST_NAME}_ics.hdf5"
KERNEL_FAC = 2.8           # cubic spline: kernel radius / Plummer-equivalent softening
RTOL_FIELD = 1e-6          # double-precision output
FLOOR_BAND = 1e-3          # "at the floor": within 0.1% of it
MIN_FRAC_AT_FLOOR = 0.02   # gas at the floor at t = 0.8
MIN_HMAX_OVER_FLOOR = 3.0  # largest gas kernel radius at t = 0.8, in units of the floor
ENERGY_TOL = 0.02          # max |E(t) - E(0)| / |E(0)|


def _ensure_ic():
    if not path.isfile(IC_FILE):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "make_ics", path.join(path.dirname(path.abspath(__file__)), f"make_{TEST_NAME}_ics.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.make_resolvedism_softening_ics(IC_FILE)


def _read(snap):
    with h5py.File(snap, "r") as F:
        d = {"time": float(F["Header"].attrs["Time"])}
        for t in ("PartType0", "PartType4"):
            d[t] = {k: F[t][k][:] for k in F[t].keys()} if t in F else {}
    return d


def _energy(d):
    e = 0.0
    for t in ("PartType0", "PartType4"):
        p = d[t]
        if not p:
            continue
        m = p["Masses"].astype(float)
        e += 0.5 * np.sum(m * np.sum(p["Velocities"].astype(float) ** 2, axis=1)) + 0.5 * np.sum(m * p["Potential"])
        if t == "PartType0":
            e += np.sum(m * p["InternalEnergy"])
    return e


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(),))
@pytest.mark.parametrize("num_omp_threads", (default_omp_threads(),))
def test_resolvedism_softening(num_mpi_ranks, num_omp_threads):
    _ensure_ic()
    clean_test_outputs(TEST_NAME)
    build_and_run_test(TEST_NAME, num_mpi_ranks, num_omp_threads)
    snaps = sorted(glob.glob(variant_output_dir(TEST_NAME) + "/snapshot_*.hdf5"))
    assert len(snaps) >= 2, "no snapshots written"
    assert_final_time(snaps[-1], TEST_NAME)

    params = parse_params(f"{TEST_DIR}/{TEST_NAME}.params")
    floor = KERNEL_FAC * float(params["SofteningGas"])
    star_soft = KERNEL_FAC * float(params["Softening_Type4"])
    with h5py.File(IC_FILE, "r") as F:
        ic_drawn = dict(zip(F["PartType4/ParticleIDs"][:], F["PartType4/SingleStarDrawnMass"][:]))

    failures, energies, times = [], [], []
    for snap in snaps:
        d = _read(snap)
        g, s, t = d["PartType0"], d["PartType4"], d["time"]
        h, soft = g["KernelMaxRadius"], g["Softening_KernelRadius"]
        if t == 0:  # softenings of all elements are set from the current kernel radii only at start-up
            dev = np.max(np.abs(soft / h - 1))
            if dev > RTOL_FIELD:
                failures.append(f"gas_kernel t={t:g}: gas softening is not the kernel radius (max |soft/h - 1| = {dev:.3g})")
            if h.max() < MIN_HMAX_OVER_FLOOR * h.min():
                failures.append(f"gas_kernel t={t:g}: kernel radii span only {h.max() / h.min():.3g} (bar {MIN_HMAX_OVER_FLOOR:g})")
        if soft.min() < floor * (1 - RTOL_FIELD):
            failures.append(f"gas_floor t={t:g}: gas softening {soft.min():.6g} below the floor {floor:.6g}")
        if h.min() < floor * (1 - RTOL_FIELD):
            failures.append(f"gas_floor t={t:g}: gas kernel radius {h.min():.6g} below the floor {floor:.6g}")
        ids = s.get("ParticleIDs", np.array([]))
        if len(ids) != len(ic_drawn) or set(ids) != set(ic_drawn):
            failures.append(f"stars t={t:g}: {len(ids)} stars, IDs differ from the ICs' {len(ic_drawn)}")
        else:
            sdev = np.max(np.abs(s["Softening_KernelRadius"] / star_soft - 1))
            if sdev > RTOL_FIELD:
                failures.append(f"stars t={t:g}: softening not fixed at {star_soft:g} (max rel. dev. {sdev:.3g})")
            if not np.array_equal(s["SingleStarDrawnMass"], [ic_drawn[i] for i in ids]):
                failures.append(f"stars t={t:g}: single-star records changed")
        energies.append(_energy(d))
        times.append(t)

    frac_floor = np.mean(h <= floor * (1 + FLOOR_BAND))
    if frac_floor < MIN_FRAC_AT_FLOOR:
        failures.append(f"gas_floor t={t:g}: {frac_floor:.3%} of the gas at the floor (bar {MIN_FRAC_AT_FLOOR:.0%})")
    if h.max() < MIN_HMAX_OVER_FLOOR * floor:
        failures.append(f"gas_kernel t={t:g}: largest kernel radius {h.max():.4g} < {MIN_HMAX_OVER_FLOOR:g} x floor {floor:.4g}")
    soft_frac_floor = np.mean(soft <= floor * (1 + FLOOR_BAND))
    if soft.max() < MIN_HMAX_OVER_FLOOR * floor or soft_frac_floor < MIN_FRAC_AT_FLOOR:
        failures.append(f"gas_kernel t={t:g}: softening does not follow the kernel (max {soft.max():.4g}, floor {floor:.4g}; "
                        f"{soft_frac_floor:.3%} at the floor, bars {MIN_HMAX_OVER_FLOOR:g} x floor and {MIN_FRAC_AT_FLOOR:.0%})")
    energies = np.array(energies)
    rel = np.abs(energies - energies[0]) / abs(energies[0])
    if rel.max() > ENERGY_TOL:
        failures.append(f"energy: max |dE|/|E0| = {rel.max():.4g} at t={times[int(rel.argmax())]:g} (bar {ENERGY_TOL})")
    print(f"{TEST_NAME}: E(0)={energies[0]:.6g}, max |dE|/|E0|={rel.max():.4g}; at t={t:g}: {frac_floor:.3%} of the gas "
          f"at the floor, kernel radii {h.min():.4g}..{h.max():.4g} (floor {floor:.4g})")
    assert not failures, "\n  ".join([f"{len(failures)} check(s) failed:"] + failures)
