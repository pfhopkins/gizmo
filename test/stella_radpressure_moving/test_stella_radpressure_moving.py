"""stella_radpressure_moving: a single star that pushes the gas (GALSF_RESOLVEDISM_RADPRESSURE) uses the kernel of the step it pushes in.

A periodic box of 0.32 kpc, cold gas at rest in equal-mass cells, no gravity: the half x < 0.16 kpc on a lattice 10 pc apart (dense),
the other half on a lattice 20 pc apart (thin, an eighth of the density). A 6 Msun star on its main sequence, older than 40 Myr (past the
35 Myr for which a star's kernel is refreshed anyway), flies at 1000 km/s from the middle of the thin half to the middle of the dense
half in 128 steps. The kernel it starts with is twice as wide as the one that belongs to the dense gas.
Checked between the last two snapshots, where the star moves two cells deep inside the dense half:
- the cells it pushed (more than 2% of the largest kick) are at least 32 and lie within 3 cells of its path (a kernel of 96 neighbours
  on this lattice reaches 2.84 cells; the kernel it started with reaches more than 5);
- the density around the star in the last snapshot is that of the dense gas within 5% (in the thin gas it was an eighth of it).
Tables: as test/stella_radpressure."""
import importlib.util
from pathlib import Path

import h5py
import numpy as np
import pytest

from gizmo.test import build_and_run_test, default_mpi_ranks, default_omp_threads

TEST_NAME = "stella_radpressure_moving"
TEST_DIR = Path(__file__).parent
OUT = TEST_DIR / "output"
_sp = importlib.util.spec_from_file_location("stella_radpressure_base", TEST_DIR.parent / "stella_radpressure" / "test_stella_radpressure.py")
base = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(base)   # tables_file, Table, units

A = 0.01                             # dense lattice spacing [kpc]; the thin lattice has 2 A
BOX = 32 * A
N_DENSE = 7.5                        # rho / m_p [cm^-3]
M_CELL = N_DENSE * base.MP * (A * base.UL) ** 3 / base.UM
RHO_DENSE = M_CELL / A ** 3
U_DENSE = 1.0e-8                     # (km/s)^2: cold, so that only the star's kicks move the gas; the thin gas has 8 U_DENSE (equal pressure)
T_RUN = 1.6e-4                       # parameter file's TimeMax
STAR = dict(id=2001, M=6.0, Z=0.014, x0=24.0, x1=8.0, y=16.13, z=16.31)   # positions in units of A
V_STAR = (STAR["x1"] - STAR["x0"]) * A / T_RUN   # -1000 km/s
PUSHED = 0.02                        # a cell counts as pushed above this share of the largest kick
H_FRESH = 3.0 * A                    # bar: 96 neighbours reach 2.84 A, plus one step of the star's path


def lattice(x_lo, x_hi, a):
    g = [np.arange(lo + 0.5 * a, hi, a) for lo, hi in ((x_lo, x_hi), (0, BOX), (0, BOX))]
    return np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)


def write_ics(path, tform):
    dense, thin = lattice(0, 0.5 * BOX, A), lattice(0.5 * BOX, BOX, 2 * A)
    gpos = np.concatenate([dense, thin]); ngas = len(gpos)
    with h5py.File(path, "w") as F:
        npart = np.array([ngas, 0, 0, 0, 1, 0])
        h = F.create_group("Header")
        h.attrs.update(NumPart_ThisFile=npart, NumPart_Total=npart, NumPart_Total_HighWord=np.zeros(6, dtype=np.uint32), MassTable=np.zeros(6),
                       Time=0.0, Redshift=0.0, BoxSize=BOX, NumFilesPerSnapshot=1, Omega0=0.0, OmegaLambda=0.0, HubbleParam=1.0,
                       Flag_Sfr=1, Flag_Cooling=0, Flag_StellarAge=1, Flag_Metals=0, Flag_Feedback=0, Flag_DoublePrecision=1)
        p = F.create_group("PartType0")
        p["Coordinates"] = gpos; p["Velocities"] = np.zeros((ngas, 3)); p["ParticleIDs"] = np.arange(1, ngas + 1, dtype=np.uint32)
        p["Masses"] = np.full(ngas, M_CELL)
        p["InternalEnergy"] = np.concatenate([np.full(len(dense), U_DENSE), np.full(len(thin), 8 * U_DENSE)])
        q = F.create_group("PartType4")
        q["Coordinates"] = np.array([[STAR["x0"] * A, STAR["y"] * A, STAR["z"] * A]]); q["Velocities"] = np.array([[V_STAR, 0.0, 0.0]])
        q["ParticleIDs"] = np.array([STAR["id"]], dtype=np.uint32)
        q["Masses"] = np.array([STAR["M"] / 1.0e10])
        q["StellarFormationTime"] = np.array([tform])
        q["SingleStarDrawnMass"] = np.array([STAR["M"]])
        q["SingleStarBirthMetallicity"] = np.array([STAR["Z"]])


@pytest.fixture(scope="module")
def run():
    """builds, writes the ICs, runs; returns the run's status instead of raising, so a stopped run fails every test"""
    tab_file = base.tables_file(); tab = base.Table(tab_file)
    tp, life = tab.two_d(tab.tpms, STAR["M"], STAR["Z"]), tab.two_d(tab.life, STAR["M"], STAR["Z"])
    age = tp + 0.7 * life   # [yr] at the start: 70% through its main sequence
    assert age > 4.0e7 and 0.7 * life + 1.0e6 < life, f"SET-UP: the star is {age:.3g} yr old, lifetime {life:.3g} yr"
    write_ics(str(TEST_DIR / f"{TEST_NAME}_ics.hdf5"), -age / (base.UT / base.YR))
    try:
        build_and_run_test(TEST_NAME, default_mpi_ranks(), default_omp_threads(), param_overrides={"StellarTablesFile": str(tab_file.resolve())})
        err = None
    except Exception as e:   # a failed build or a stopped run
        err = f"{type(e).__name__}: {e}"
    return dict(err=err, snaps=sorted(OUT.glob("snapshot_*.hdf5")), age=age)


def load(snap):
    """gas in ID order"""
    with h5py.File(snap, "r") as F:
        g, s = F["PartType0"], F["PartType4"]
        o = np.argsort(g["ParticleIDs"][:])
        return dict(t=float(F["Header"].attrs["Time"]), gx=g["Coordinates"][:][o], gm=g["Masses"][:][o], gv=g["Velocities"][:][o], u_max=float(g["InternalEnergy"][:].max()),
                    sx=s["Coordinates"][:][0], sv=s["Velocities"][:][0], rho=float(s["DensityAtParticleLocation"][:][0]))


def finished(run):
    assert run["err"] is None, f"RUN STOPPED: {run['err'][-3000:]}"
    assert len(run["snaps"]) >= 4, f"RUN STOPPED: {len(run['snaps'])} snapshots"
    d = sorted((load(x) for x in run["snaps"]), key=lambda q: q["t"])
    early = [q for q in d if q["t"] >= 0.1 * T_RUN]; before = [q for q in d if q["t"] <= d[-1]["t"] - 0.1 * T_RUN]
    assert early and before, f"RUN STOPPED: snapshots at t = {[q['t'] for q in d]}"
    assert d[-1]["u_max"] < 100 * U_DENSE, f"SET-UP: the gas is not cold (largest internal energy {d[-1]['u_max']:.3e}): pressure moves it, not only the star"
    return early[0], before[-1], d[-1]   # in the thin gas (T/8), and the last two (7T/8, T)


def premises(run, d_thin, d1, d2):
    """the set-up did what the test needs; checked after the comparison, which must be the assertion that fails on a stale kernel"""
    x = [d["sx"][0] / A for d in (d_thin, d1, d2)]
    assert abs(d2["t"] / T_RUN - 1) < 1e-9 and abs(x[2] - STAR["x1"]) < 0.01, f"SET-UP: the run ends at t = {d2['t']} with the star at x = {x[2]:.3f} cells"
    assert 1.0 < x[1] - x[2] < 3.0 and x[1] < 11.0, f"SET-UP: between the last two snapshots the star moves from x = {x[1]:.3f} to {x[2]:.3f} cells"
    assert x[0] > 21.0 and 0 < d_thin["rho"] < 0.5 * RHO_DENSE, f"SET-UP: the star does not start in the thin gas: x = {x[0]:.3f} cells, density around it {d_thin['rho']:.4e}"
    assert abs(d2["sv"][0] / V_STAR - 1) < 1e-6 and np.all(np.abs(d2["sv"][1:]) < 1e-6 * abs(V_STAR)), f"SET-UP: the star's velocity changed: {d2['sv']}"


def test_receivers_in_fresh_kernel(run):
    d_thin, d1, d2 = finished(run)
    dp = d2["gm"][:, None] * (d2["gv"] - d1["gv"]); k = np.linalg.norm(dp, axis=1)
    off = d2["gx"] - d2["sx"]; off -= BOX * np.round(off / BOX)            # cell minus the star's last position, nearest image
    seg = d1["sx"] - d2["sx"]; seg -= BOX * np.round(seg / BOX)            # the star's path back to the snapshot before
    s = np.clip(off @ seg / (seg @ seg), 0.0, 1.0) if seg @ seg > 0 else np.zeros(len(off))
    dist = np.linalg.norm(off - s[:, None] * seg, axis=1)
    pushed = k > PUSHED * k.max() if k.max() > 0 else np.zeros(len(k), dtype=bool)
    n, far = int(pushed.sum()), (dist[pushed].max() / A if pushed.any() else 0.0)
    print(f"RESULT receivers: {n} cells pushed above {PUSHED:g} of the largest kick, farthest {far:.3f} cells from the star's path; "
          f"{int((k > 0).sum())} cells changed their velocity at all, largest kick {k.max() * base.UM * base.UV:.3e} g cm/s")
    assert n >= 32 and far * A <= H_FRESH, (f"KERNEL STALE: {n} cells pushed, out to {far:.2f} cells from the star's path; "
                                           f"the kernel of the step holds 32 to 96 cells within 2.84 cells")
    premises(run, d_thin, d1, d2)


def test_density_around_star(run):
    d_thin, d1, d2 = finished(run)
    print(f"RESULT density around the star: {d_thin['rho'] / RHO_DENSE:.4f} of the dense gas in the thin half (x = {d_thin['sx'][0] / A:.2f} cells), "
          f"{d2['rho'] / RHO_DENSE:.4f} at the end (x = {d2['sx'][0] / A:.2f} cells)")
    assert abs(d2["rho"] / RHO_DENSE - 1) < 0.05, (f"KERNEL STALE: the density around the star is {d2['rho'] / RHO_DENSE:.4f} of the dense gas "
                                                  f"it sits in ({d_thin['rho'] / RHO_DENSE:.4f} in the thin gas it came from)")
    premises(run, d_thin, d1, d2)
