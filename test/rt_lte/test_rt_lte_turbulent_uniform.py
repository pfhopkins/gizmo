"""A uniform, optically thin radiation field on the frozen mesh of a driven Mach-10 turbulent box.

Mesh: test/turbulent_box's set-up (10 pc periodic box, isothermal c_s = 0.2 km/s, solenoidal driving on 1 <= kL/2pi <= 3
held at Mach 10 by the control loop, MFM, no gravity), N_SIDE^3 cells driven from rest for T_DRIVE t_eddy (t_eddy =
L/v_rms), built and run once per session with the turbulent_box config. Its final snapshot's cells (positions, masses,
IDs) are then used as cgs numbers (box 10 cm) with the gas frozen (FREEZE_HYDRO_FULL), c_r = 1e-3 c, T_gas uniform, and
one grey band (RT_LTE_GREY) set to the same energy density in every cell, E_i = e0 m_i / rho_i, with rho_i the code's
frozen density, zero flux, no absorption (no gas-radiation exchange) and a scattering opacity only (tau per cell <= 2e-4,
across the box <= 2e-3). The exact answer: nothing changes.

Two properties of the frozen mesh shape the set-up:
  - FREEZE_HYDRO_FULL does not hold every cell's density from the first step: a few percent of the cells change theirs
    by up to ~5e-3 during the first ~0.3 t_cross, and a handful keep switching by ~1e-3 afterwards. rho_i is therefore
    taken from the final snapshot of a 1 t_cross run of the same mesh, and the switching cells set the floor (TOL_MAX).
  - An output-list snapshot holds the cells that are mid-step with only their first half-kick; only a run's final
    snapshot has every cell synchronized. Each end time in ENDS is therefore its own run, and only final snapshots are
    checked.

Checked at each end time (t_cross = L / c_r), tolerances from the measured values listed below:
  - rms over cells of ln(e/e0) (equal-mass cells: mass-weighted)       < TOL_RMS
  - max over cells of |ln(e/e0)|                                       < TOL_MAX
  - |median e/e0 - 1| over the 5% densest cells                         < TOL_DENSE
  - |total band energy / initial - 1| (the transport is conservative)   < TOL_ENERGY
Every run, pass or fail, writes to the output directory of the scheme's last run: slices of e/e0 and of the density
through the mid-plane z = L/2 at t = 0 and each end time (each pixel the value of the nearest cell), on one diverging
logarithmic scale for e/e0 (MAP_LOG_LIMIT) and again zoomed to at most +-5% with a scale per panel, and e/e0 against
density at the last end time.

Not covered: the legacy scheme's slow growing mode on such a mesh, which appears from about 5 t_cross at 32^3 and
earlier at higher resolution (the last end time stays before it), and the live flow."""

import os
import shutil
import sys
from os import chdir, getcwd

import h5py
import numpy as np
import pytest
from scipy.spatial import cKDTree

from gizmo.test import build_gizmo_for_test, run_test
from rt_lte_common import OUT_ROOT, REPO, SCHEMES, TEST_DIR, ranks, run, snapshots

sys.path.insert(0, str(REPO / "test" / "turbulent_box"))
from make_turbulent_box_ics import make_ics as make_turbulent_ics  # noqa: E402
from make_rt_lte_ics import write_ics  # noqa: E402

N_SIDE, MACH, CS, BOX = 32, 10.0, 0.2, 10.0
T_EDDY = BOX / (MACH * CS)
T_DRIVE = 2.0                       # t_eddy: the turbulent_box test's settled time
C_R = 1e-3 * 2.99792458e10
T_CROSS = BOX / C_R
ENDS = (0.3, 1.0, 2.0)              # t_cross; one run each
T_GAS, MU, A_RAD, K_B, M_P = 1.0e3, 0.6, 7.5657e-15, 1.380649e-16, 1.672621924e-24
KAPPA_SCAT = 1e-5                   # cm^2/g
FROZEN = ("RT_SPEEDOFLIGHT_REDUCTION=1e-3", "FREEZE_HYDRO_FULL")
OVERRIDES = {"BoxSize": BOX, "LTE_Kappa_Abs_cgs": 0, "LTE_Kappa_Scat_cgs": KAPPA_SCAT, "LTE_MeanMolecularWeight": MU,
             "MaxSizeTimestep": 0.05 * T_CROSS}

# Measured with this test (12 and 4 MPI ranks agree to 2-3 digits), at 0.3 / 1 / 2 t_cross:
#   legacy: rms 1.9e-5 / 3.5e-6 / 2.3e-6, max 2.2e-3 / 2.6e-4 / 2.6e-4 (density-switching cells), dense median 1.0000,
#   energy 0
#   legacy + RT_M1_SECONDORDER (not run here): rms 2.0e-5 / 1.4e-4 / 1.4e-4, max 2.2e-3 / 1.6e-2 / 1.2e-2 in one or two
#   cells, so it misses TOL_MAX from 1 t_cross on
# A flux scheme whose pressure term does not cancel for a uniform field on MFM faces that do not close fails every check
# by orders of magnitude (an HLL flux in conservation form: rms 0.6-0.8, densest gas at 0.4-0.5 of e0).
TOL_RMS = 1e-3       # 50x the legacy scheme's largest value
TOL_MAX = 1e-2       # 4.5x the legacy scheme's density-switching floor
TOL_DENSE = 1e-3
TOL_ENERGY = 1e-8    # at synchronized snapshots the conservative transport keeps the sum to round-off
MAP_LOG_LIMIT = 4.0  # e/e0 colour scale e^+-4 of the unzoomed maps, wide enough for a scheme that fails outright

_cache = {}


def turbulent_mesh():
    """final snapshot of the driven box (built and run once per session)"""
    if "mesh" in _cache:
        return _cache["mesh"]
    d = OUT_ROOT / f"turbulent_mesh_{N_SIDE}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    cwd = getcwd()
    try:
        chdir(REPO)
        build_gizmo_for_test("turbulent_box", 0, ("OUTPUT_IN_DOUBLEPRECISION",))
    finally:
        chdir(cwd)
    exe = TEST_DIR / "bin" / "GIZMO_turbulent_box"
    exe.parent.mkdir(exist_ok=True)
    shutil.move(str(REPO / "test" / "turbulent_box" / "GIZMO"), exe)
    make_turbulent_ics(str(d / "ics.hdf5"), n=N_SIDE)
    shutil.copy(REPO / "test" / "turbulent_box" / "turbulent_box.params", d / "turbulent_box.params")
    os.symlink(exe, d / "GIZMO")
    try:
        chdir(d)
        run_test("turbulent_box", ranks(), param_overrides={"InitCondFile": "ics", "OutputDir": "output",
                                                            "TimeMax": T_DRIVE * T_EDDY, "TimeBetSnapshot": 2 * T_DRIVE * T_EDDY})
    finally:
        chdir(cwd)
    _cache["mesh"] = snapshots(d / "output")[-1]
    return _cache["mesh"]


def read(fn):
    with h5py.File(fn, "r") as f:
        g = f["PartType0"]
        ids = g["ParticleIDs"][:]
        o = np.argsort(ids)
        d = {k: g[k][:][o].astype(np.float64) for k in ("Coordinates", "Masses", "Density", "PhotonEnergy") if k in g}
        d["ids"], d["time"] = ids[o], f["Header"].attrs["Time"]
    if "PhotonEnergy" in d:
        d["PhotonEnergy"] = d["PhotonEnergy"].reshape(len(d["ids"]), -1)[:, 0]
    return d


def make_ics(e_rad=None):
    """the driven box's cells as cgs numbers, at rest, T_GAS; PhotonEnergy e_rad(m, ids) if given"""
    def f(path):
        c = read(turbulent_mesh())
        u = K_B * T_GAS / ((5.0 / 3.0 - 1) * MU * M_P)
        write_ics(path, np.mod(c["Coordinates"], BOX), c["Masses"], u,
                  e_rad=None if e_rad is None else e_rad(c["Masses"], c["ids"]), box=BOX)
        with h5py.File(path, "a") as h:
            del h["PartType0/ParticleIDs"]
            h["PartType0"].create_dataset("ParticleIDs", data=c["ids"].astype(np.uint32))
    return f


def frozen_density():
    """the code's frozen density: final snapshot of a 1 t_cross run of the same mesh (see the module docstring)"""
    if "rho" not in _cache:
        out = run("turbulent_uniform_stage0", FROZEN, make_ics(), {**OVERRIDES, "TimeMax": T_CROSS}, output_times=[0])
        _cache["rho"] = read(snapshots(out)[-1])
    return _cache["rho"]


def slice_nearest(pos, values, ng=256):
    """values of the nearest cell at the pixels of the plane z = L/2 (index [iy, ix])"""
    x = (np.arange(ng) + 0.5) * BOX / ng
    X, Y = np.meshgrid(x, x, indexing="xy")
    _, idx = cKDTree(np.mod(pos, BOX), boxsize=BOX).query(np.stack([X.ravel(), Y.ravel(), np.full(X.size, BOX / 2)], -1))
    return [v[idx].reshape(ng, ng) for v in values]


def write_figures(out, scheme, states, rho):
    """states: [(t / t_cross, cells, ln(e/e0))]; slice maps (shared log scale; zoomed per panel) and e/e0 against density"""
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["text.usetex"] = False  # a site style may turn it on; latex is not available everywhere
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    rbar = states[0][1]["Masses"].sum() / BOX ** 3
    maps = [slice_nearest(c["Coordinates"], (x, np.log10(rho / rbar))) for _, c, x in states]
    n = len(states)
    lim = MAP_LOG_LIMIT
    for zoom in (False, True):
        fig, axs = plt.subplots(2, n, figsize=(2.4 * n + (2.4 if zoom else 1.4), 4.8), squeeze=False, constrained_layout=True)
        for j, ((t, _, _), (me, mr)) in enumerate(zip(states, maps)):
            im_r = axs[0, j].imshow(mr, origin="lower", extent=(0, 1, 0, 1), cmap="viridis", interpolation="nearest")
            axs[0, j].text(0.5, 1.04, f"t = {t:.2g} " + r"$t_\mathrm{cross}$", transform=axs[0, j].transAxes, ha="center", fontsize=9)
            if zoom:
                dev = np.expm1(me)
                lz = min(0.05, float(np.abs(dev).max())) or 1e-12
                im = axs[1, j].imshow(dev, origin="lower", extent=(0, 1, 0, 1), cmap="RdBu_r", vmin=-lz, vmax=lz,
                                      interpolation="nearest")
                cb = fig.colorbar(im, ax=axs[1, j], shrink=0.8, format="%.2g")
                cb.ax.tick_params(labelsize=6)
                if j == n - 1:
                    cb.set_label(r"$e/e_0 - 1$")
            else:
                im = axs[1, j].imshow(me, origin="lower", extent=(0, 1, 0, 1), cmap="RdBu_r", norm=Normalize(-lim, lim),
                                      interpolation="nearest")
        fig.colorbar(im_r, ax=axs[0, :], shrink=0.9, label=r"$\log_{10}(\rho/\bar\rho)$")
        if not zoom:
            cb = fig.colorbar(im, ax=axs[1, :], shrink=0.9)
            ticks = np.linspace(-lim, lim, 5)
            cb.set_ticks(ticks)
            cb.set_ticklabels([f"{np.exp(v):.4g}" for v in ticks])
            cb.set_label(r"$e/e_0$ (log scale, limits $e^{\pm%g}$)" % lim)
        for ax in axs.ravel():
            ax.set_xticks([0, 0.5, 1])
            ax.set_yticks([0, 0.5, 1])
            ax.tick_params(labelsize=7)
        for ax in axs[-1]:
            ax.set_xlabel("x / L")
        for ax in axs[:, 0]:
            ax.set_ylabel("y / L")
        fig.savefig(f"{out}/slices_{scheme}{'_zoom' if zoom else ''}.png", dpi=120)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.2, 3.4), constrained_layout=True)
    lr = np.log10(rho / rbar)
    edges = np.linspace(lr.min(), lr.max() + 1e-9, 21)
    kb = np.digitize(lr, edges) - 1
    c = 10 ** (0.5 * (edges[1:] + edges[:-1]))
    x = states[-1][2]
    q = np.array([np.percentile(x[kb == b], (16, 50, 84)) if np.sum(kb == b) > 4 else (np.nan,) * 3 for b in range(20)])
    ax.fill_between(c, np.exp(q[:, 0]), np.exp(q[:, 2]), alpha=0.3, lw=0)
    ax.plot(c, np.exp(q[:, 1]))
    ax.set_xscale("log")
    ax.set_xlabel(r"$\rho/\bar\rho$")
    ax.set_ylabel(f"e/e0 at t = {states[-1][0]:.2g} t_cross (median, 16-84%)")
    fig.savefig(f"{out}/e_vs_rho_{scheme}.png", dpi=120)
    plt.close(fig)


@pytest.mark.parametrize("scheme", list(SCHEMES))
def test_rt_lte_turbulent_uniform(scheme):
    rho = frozen_density()
    e0 = A_RAD * T_GAS ** 4
    ics = make_ics(lambda m, ids: e0 * m / rho["Density"][np.searchsorted(rho["ids"], ids)])
    dense = rho["Density"] >= np.percentile(rho["Density"], 95)
    states, rows, out = [], [], None
    for t_end in ENDS:
        out = run(f"turbulent_uniform_{scheme}_{t_end:g}", FROZEN + SCHEMES[scheme], ics,
                  {**OVERRIDES, "TimeMax": t_end * T_CROSS}, output_times=[0])  # no output at TimeMax: the final is synchronized
        snaps = snapshots(out)
        d0, d = read(snaps[0]), read(snaps[-1])
        if not states:
            states.append((0.0, d0, np.log(d0["PhotonEnergy"] * rho["Density"] / d0["Masses"] / e0)))
        x = np.log(d["PhotonEnergy"] * rho["Density"] / d["Masses"] / e0)
        states.append((d["time"] / T_CROSS, d, x))
        rms, mx, med = np.sqrt(np.mean(x ** 2)), np.abs(x).max(), np.median(np.exp(x[dense]))
        de = d["PhotonEnergy"].sum() / d0["PhotonEnergy"].sum() - 1
        print(f"{scheme} t = {t_end:g} t_cross: rms ln(e/e0) {rms:.3e}, max |ln(e/e0)| {mx:.3e}, dense-5% median e/e0 "
              f"{med:.6f}, E_band/E_0 - 1 {de:+.2e}")
        rows.append((t_end, rms, mx, abs(med - 1), abs(de)))
    write_figures(out, scheme, states, rho["Density"])
    for t_end, rms, mx, med, de in rows:
        assert rms < TOL_RMS, f"t = {t_end:g} t_cross: rms ln(e/e0) {rms:.3e} (tolerance {TOL_RMS})"
        assert mx < TOL_MAX, f"t = {t_end:g} t_cross: max |ln(e/e0)| {mx:.3e} (tolerance {TOL_MAX})"
        assert med < TOL_DENSE, f"t = {t_end:g} t_cross: median e/e0 of the densest 5% off by {med:.3e} (tolerance {TOL_DENSE})"
        assert de < TOL_ENERGY, f"t = {t_end:g} t_cross: total band energy changed by {de:.2e} (tolerance {TOL_ENERGY})"
