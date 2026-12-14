"""stella_radpressure: radiation pressure on dust of single stars (GALSF_RESOLVEDISM_RADPRESSURE).

A periodic box of 16^3 gas cells 10 pc apart, at rest, hydro frozen (no fluxes, no motion: every star's kernel is the same at every step),
no gravity; the half x < 80 pc at n = rho / m_p = 7.5 cm^-3 (optically thick for the star's own kernel column), the other half at 0.3 cm^-3.
Eight stars 80 pc apart: four on their main sequence of at least 2 Msun (20 Msun at Z = 0.3 in each half, dust-to-gas ratio at its cap of
10; 8 Msun and 40 Msun at Z = 0.014 and 0.006, dust-to-gas ratio Z / 0.02) and four that do not push: 1.5 Msun (below 2 Msun), 3 Msun
before its main sequence, 20 Msun after its death, and a Type-4 particle without a single-star record. Checked:
- the total momentum (gas and stars) stays zero, around each star the kicks and the star's recoil sum to zero, and a radiating star
  stays at rest (each kick is r_hat minus the kernel-weighted mean r_hat, so the kicks cancel among themselves);
- between the snapshots at T/2 and T (a whole-step lag of the first injection cancels) each radiating star gives the gas in its kernel
  Sum m |dv| = Integral L_abs (1 + tau_IR) dt / c, with L_abs = Sum_b (1 - exp(-sigma_b DGR N_H)) L_b over the FUV (6-13.6 eV),
  NUV (3.4-6 eV) and optical (0.4-3.4 eV) table bands (sigma = 2.0, 1.3, 0.5e-21 cm^2), at most L_bol, tau_IR = 5 cm^2/g DGR Sigma,
  N_H = rho_around h / m_p, Sigma = rho_around h; rho_around is the snapshot's density around the star, and the kernel radius h lies
  between the farthest kicked cell and the nearest cell left at rest, so the bar is p(h_lo) <= p <= p(h_hi) within 1e-4;
- the four other stars move no cell and stay at rest.
Tables: STELLA_TABLES_FILE, or the install of scripts/get_stella_tables.sh (pinned commit), which the test runs when none is found."""
import math
import os
import re
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest

from gizmo.test import build_and_run_test, default_mpi_ranks, default_omp_threads

TEST_NAME = "stella_radpressure"
TEST_DIR = Path(__file__).parent
OUT = TEST_DIR / "output"
TOL = 1.0e-4
UL, UM, UV = 3.085678e21, 1.989e43, 1.0e5               # units of the parameter file (HubbleParam 1)
UT = UL / UV; YR = 3.155e7; C = 2.9979e10; MP = 1.6726e-24   # GIZMO's constants.h
Z_SUN = 0.02                                            # All.SolarAbundances[0] of this build (core/init.cc, no FIRE abundances)
SIGMA = (2.0e-21, 1.3e-21, 0.5e-21); KAPPA_IR = 5.0; DGR_MAX = 10.0
A = 0.01                                                # cell spacing [kpc]; a star's kernel reaches at most 2.84 cells (96 neighbours)
REGION = 3.5 * A
COLS = ["log_L_FUV_total", "log_L_FUV_M1", "log_L_NUV", "log_L_OPT_NIR", "log_L_bol"]
# (id, drawn mass [Msun], birth Z, class, table age at t = 0 [yr] or the rule for it, slot [cells], offset [cells])
STARS = [(2001, 20.0, 0.3, "on", 3.0e6, (4, 4, 4), (-0.18, 0.21, 0.43)), (2003, 8.0, 0.014, "on", 1.0e7, (4, 12, 4), (-0.34, 0.18, -0.2)),
         (2005, 1.5, 0.014, "light", 1.0e8, (4, 4, 12), (0.19, 0.41, -0.22)), (2006, 3.0, 0.014, "pre", "half of t_PMS before", (4, 12, 12), (-0.38, -0.29, 0.14)),
         (2002, 20.0, 0.3, "on", 3.0e6, (12, 4, 4), (0.2, -0.18, -0.34)), (2004, 40.0, 0.006, "on", 1.0e6, (12, 12, 4), (-0.28, 0.1, 0.03)),
         (2007, 20.0, 0.014, "dead", "1e5 yr after its lifetime", (12, 4, 12), (0.43, 0.18, 0.09)), (999, 0.0, 0.0, "none", None, (12, 12, 12), (-0.21, 0.27, -0.33))]


def bracket(grid, v):
    if v <= grid[0]:
        return 0, 0.0
    if v >= grid[-1]:
        return len(grid) - 2, 1.0
    i = int(np.searchsorted(grid, v, side="right")) - 1
    return i, float((v - grid[i]) / (grid[i + 1] - grid[i]))


class Table:
    def __init__(self, path):
        with h5py.File(path, "r") as F:
            self.logZ, self.logM, self.logA = (F[k][:].astype(float) for k in ("log_Z", "log_M_init", "log_age_yr"))
            self.life, self.tpms = F["lifetime_yr"][:].astype(float), F["t_PMS"][:].astype(float)
            self.col = {k: F[k][:].astype(np.float32) for k in COLS}   # GIZMO holds these columns in single precision

    def two_d(self, arr, M, Z):
        iz, fz = bracket(self.logZ, math.log10(Z)); im, fm = bracket(self.logM, math.log10(M))
        return float((1 - fz) * (1 - fm) * arr[iz, im] + (1 - fz) * fm * arr[iz, im + 1] + fz * (1 - fm) * arr[iz + 1, im] + fz * fm * arr[iz + 1, im + 1])

    def value(self, name, M, Z, age):
        """10^(column) at table age `age` [yr]; corners marked dead (-99) are left out; 0 if all are"""
        iz, fz = bracket(self.logZ, math.log10(Z)); im, fm = bracket(self.logM, math.log10(M)); ia, fa = bracket(self.logA, math.log10(max(age, 100.0)))
        vs = ws = 0.0
        for dz, wz in ((0, 1 - fz), (1, fz)):
            for dm, wm in ((0, 1 - fm), (1, fm)):
                for da, wa in ((0, 1 - fa), (1, fa)):
                    v = float(self.col[name][iz + dz, im + dm, ia + da])
                    if v > -90.0:
                        vs += wz * wm * wa * v; ws += wz * wm * wa
        return 10.0 ** (vs / ws) if ws > 0 and vs / ws > -90.0 else 0.0


def push_rate(tab, M, Z, age, rho_cgs, h_cm):
    """the momentum per second [g cm s^-2] a star hands to the gas: L_abs (1 + tau_IR) / c"""
    v = {c: tab.value(c, M, Z, age) for c in COLS}
    L = (v["log_L_FUV_total"], max(0.0, v["log_L_NUV"] - (v["log_L_FUV_total"] - v["log_L_FUV_M1"])), v["log_L_OPT_NIR"])
    dgr = min(max(Z / Z_SUN, 0.0), DGR_MAX)
    NH, Sigma = rho_cgs / MP * h_cm, rho_cgs * h_cm
    L_abs = min(sum((1 - math.exp(-s * dgr * NH)) * l for s, l in zip(SIGMA, L)), v["log_L_bol"])
    return L_abs * (1 + KAPPA_IR * dgr * Sigma) / C


def tables_file():
    f = os.environ.get("STELLA_TABLES_FILE")
    if f:
        return Path(f)
    script = Path("scripts/get_stella_tables.sh")
    pin = re.search(r"^PIN=([0-9a-f]{40})", script.read_text(), re.M).group(1)
    prefix = Path(os.environ.get("STELLA_TABLES_PREFIX", Path.home() / ".stella-tables" / pin[:7]))
    if not (prefix / "stellar_tables_unified.hdf5").exists():
        subprocess.run(["bash", str(script), str(prefix)], check=True)
    return prefix / "stellar_tables_unified.hdf5"


@pytest.fixture(scope="module")
def run():
    """builds, writes the ICs, runs; returns the run's status instead of raising, so a stopped run fails every test"""
    tab_file = tables_file()
    tab = Table(tab_file)
    stars = []
    for sid, M, Z, cls, a0, slot, off in STARS:
        s = dict(id=sid, M=M, Z=Z, cls=cls, pos=[(k + d) * A for k, d in zip(slot, off)])
        if M > 0:
            s["tp"], s["life"] = tab.two_d(tab.tpms, M, Z), tab.two_d(tab.life, M, Z)
            s["a0"] = {"pre": -0.5 * s["tp"], "dead": s["life"] + 1.0e5}.get(cls, a0)
            assert cls not in ("on", "light") or 0 < s["a0"] < 0.9 * s["life"], f"SET-UP: star {sid} not well inside its main sequence"
            assert cls != "pre" or s["tp"] > 1.0e4, f"SET-UP: star {sid} leaves its pre-main sequence during the run"
            s["tform"] = -(s["tp"] + s["a0"]) / (UT / YR)
        else:
            s["tform"] = -1.0e-3
        stars.append(s)
    from make_stella_radpressure_ics import make_stella_radpressure_ics
    make_stella_radpressure_ics(str(TEST_DIR / f"{TEST_NAME}_ics.hdf5"), stars)
    try:
        build_and_run_test(TEST_NAME, default_mpi_ranks(), default_omp_threads(), param_overrides={"StellarTablesFile": str(tab_file.resolve())})
        err = None
    except Exception as e:   # a failed build or a stopped run
        err = f"{type(e).__name__}: {e}"
    snaps = sorted(OUT.glob("snapshot_*.hdf5"))
    return dict(err=err, tab=tab, stars=stars, snaps=snaps)


def finished(run):
    assert run["err"] is None, f"RUN STOPPED: {run['err'][-3000:]}"
    assert len(run["snaps"]) == 3, f"RUN STOPPED: {len(run['snaps'])} snapshots"


def load(snap):
    """gas in ID order: the order in a snapshot follows the domain decomposition and may change between snapshots"""
    with h5py.File(snap, "r") as F:
        g, s = F["PartType0"], F["PartType4"]
        o = np.argsort(g["ParticleIDs"][:])
        return dict(t=float(F["Header"].attrs["Time"]), gx=g["Coordinates"][:][o], gm=g["Masses"][:][o], gv=g["Velocities"][:][o],
                    sid=s["ParticleIDs"][:], sx=s["Coordinates"][:], sm=s["Masses"][:], sv=s["Velocities"][:], rho=s["DensityAtParticleLocation"][:])


def near(d, pos):
    dx = d["gx"] - np.asarray(pos); dx -= 16 * A * np.round(dx / (16 * A))
    r = np.sqrt(np.sum(dx * dx, axis=1))
    return r < REGION, r


def test_run_finished(run):
    finished(run)


def test_momentum_conserved(run):
    finished(run)
    d = load(run["snaps"][-1])
    tot = np.sum(d["gm"][:, None] * d["gv"], axis=0) + np.sum(d["sm"][:, None] * d["sv"], axis=0)
    scale = np.sum(d["gm"] * np.linalg.norm(d["gv"], axis=1))
    print(f"RESULT total momentum {np.linalg.norm(tot):.3e} against Sum m|v| {scale:.3e}")
    assert scale > 0, "NO PUSH: no gas cell moves"
    assert np.linalg.norm(tot) <= 1e-10 * scale, f"MOMENTUM NOT CONSERVED: |Sum m v| = {np.linalg.norm(tot):.3e}, Sum m|v| = {scale:.3e}"
    for s in run["stars"]:
        k = int(np.where(d["sid"] == s["id"])[0][0]); sel, _ = near(d, s["pos"])
        p = np.sum(d["gm"][sel, None] * d["gv"][sel], axis=0) + d["sm"][k] * d["sv"][k]
        pa = np.sum(d["gm"][sel] * np.linalg.norm(d["gv"][sel], axis=1))
        assert np.linalg.norm(p) <= 1e-10 * max(pa, 1e-300), f"MOMENTUM NOT CONSERVED around star {s['id']}: {np.linalg.norm(p):.3e} against {pa:.3e}"
        if s["cls"] == "on":   # the kicks are r_hat minus their weighted mean, so they cancel and the star keeps still (its gas is not on one ray)
            ps = d["sm"][k] * np.linalg.norm(d["sv"][k])
            print(f"RESULT star {s['id']}: momentum of the star {ps:.3e} against Sum m|v| {pa:.3e}")
            assert ps <= 1e-10 * pa, f"STAR RECOILS: star {s['id']} {ps:.3e} against {pa:.3e}"


def test_push_from_tables(run):
    finished(run)
    tab = run["tab"]
    d0, d1, d2 = (load(x) for x in run["snaps"])
    bad = []
    for s in run["stars"]:
        if s["cls"] != "on":
            continue
        k = int(np.where(d2["sid"] == s["id"])[0][0])
        assert d1["rho"][k] > 0 and abs(d2["rho"][k] / d1["rho"][k] - 1) < 1e-12, f"SET-UP: the density around star {s['id']} changed: {d1['rho'][k]} {d2['rho'][k]}"
        sel, r = near(d2, s["pos"])
        v1, v2 = np.linalg.norm(d1["gv"], axis=1), np.linalg.norm(d2["gv"], axis=1)
        kicked = sel & (v2 > 0)
        h_lo, h_hi = r[kicked].max(), r[sel & (v2 == 0)].min()
        assert kicked.sum() >= 32 and h_lo < h_hi and h_hi / h_lo - 1 < 0.02, f"SET-UP: star {s['id']}: {kicked.sum()} cells kicked, kernel between {h_lo} and {h_hi}"
        p = math.fsum(d2["gm"][kicked] * (v2[kicked] - v1[kicked])) * UM * UV
        rho = d2["rho"][k] * UM / UL ** 3
        ts = np.linspace(d1["t"], d2["t"], 9); w = np.array([1, 4, 2, 4, 2, 4, 2, 4, 1]) * (d2["t"] - d1["t"]) * UT / 24.0
        ref = [sum(wi * push_rate(tab, s["M"], s["Z"], (t - s["tform"]) * UT / YR - s["tp"], rho, h * UL) for wi, t in zip(w, ts)) for h in (h_lo, h_hi)]
        nh = rho / MP * h_lo * UL; dgr = min(s["Z"] / Z_SUN, DGR_MAX)
        print(f"RESULT star {s['id']} ({s['M']} Msun, DGR {dgr:.3g}, N_H {nh:.3e}, tau_FUV {SIGMA[0] * dgr * nh:.3g}, tau_IR {KAPPA_IR * dgr * rho * h_lo * UL:.3g}): "
              f"p {p:.6e} g cm/s, tables {ref[0]:.6e} .. {ref[1]:.6e} (h {h_lo / A:.4f} .. {h_hi / A:.4f} cells, {kicked.sum()} cells)")
        if not ref[0] * (1 - TOL) <= p <= ref[1] * (1 + TOL):
            bad.append(f"{s['id']} ({p / ref[0] - 1:+.3g} / {p / ref[1] - 1:+.3g})")
    assert not bad, "PUSH MISMATCH for stars " + " ".join(bad)


def test_dark_stars_push_nothing(run):
    finished(run)
    tab, d = run["tab"], load(run["snaps"][-1])
    for s in run["stars"]:
        if s["cls"] == "on":
            continue
        if s["M"] > 0:   # premise: the star would push if it shone at the nearest main-sequence age
            age = {"light": s["a0"], "pre": 10.0 ** tab.logA[0], "dead": 0.99 * s["life"]}[s["cls"]]
            assert push_rate(tab, s["M"], s["Z"], age, 1e-23, 1e20) > 0, f"SET-UP: star {s['id']} would not push even if it shone"
        k = int(np.where(d["sid"] == s["id"])[0][0]); sel, _ = near(d, s["pos"])
        moved = int(np.sum(np.any(d["gv"][sel] != 0, axis=1)))
        print(f"RESULT star {s['id']} ({s['cls']}): {moved} of {sel.sum()} cells moved, star velocity {np.linalg.norm(d['sv'][k]):.3e}")
        assert moved == 0 and np.all(d["sv"][k] == 0), f"DARK STAR PUSHES: star {s['id']} ({s['cls']}) moved {moved} cells"
