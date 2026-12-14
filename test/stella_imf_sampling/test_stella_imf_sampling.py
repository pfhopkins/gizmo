"""stella_imf_sampling: single stars sampled from the IMF at star formation (GALSF_RESOLVEDISM_SAMPLE_IMF) collect their drawn mass from the gas.

A periodic lattice of 200 Msun cells at n_H ~ 1e3 with a metallicity gradient forms stars for two steps; one cell forms more than 31 stars
in a step. Checked: total mass and metal mass conserved to round-off, every star holds its drawn mass to 1%, the drawn masses follow
the Kroupa (2001) IMF, the birth metallicity is that of the collected gas, no two stars share a position (each sits 1% of the parent's
kernel radius off it), and sfr.txt books the collected mass. A unit check: with IMF cuts at 20 and 100 Msun the draws stay inside
both and the sub-event split keeps an event's expected mass. A run with IMFSampleMinMass above IMFSampleMaxMass stops at start-up."""
import math
import re
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.spatial import cKDTree

from gizmo.test import build_and_run_test, default_mpi_ranks, default_omp_threads, mpi_launch_command, write_params_with_overrides

TEST_NAME = "stella_imf_sampling"
TEST_DIR = Path(__file__).parent
OUT = TEST_DIR / "output"
M_MIN, M_MAX = 0.08, 350.0  # IMFSampleMinMass and the upper end of the sampled IMF [Msun]


@pytest.fixture(scope="module")
def run():
    ic = TEST_DIR / f"{TEST_NAME}_ics.hdf5"
    if not ic.exists():
        from make_stella_imf_sampling_ics import make_stella_imf_sampling_ics
        make_stella_imf_sampling_ics(str(ic))
    try:
        build_and_run_test(TEST_NAME, default_mpi_ranks(), default_omp_threads())
    except RuntimeError as e:  # the run stopped: every test fails on it (finished), not a fixture error
        return dict(stopped=str(e))
    snaps = sorted(OUT.glob("snapshot_*.hdf5"))
    log = OUT / "single_star_births.txt"
    return dict(snaps=snaps, births=np.loadtxt(log, comments="#", ndmin=2) if log.exists() else None)


def finished(run):
    """the run's snapshots and birth log; the calling test fails if the run stopped or is incomplete"""
    if "stopped" in run:
        m = re.search(r"status (-?\d+)", run["stopped"])
        assert False, f"RUN STOPPED: GIZMO exited {m.group(1) if m else '?'}\n" + run["stopped"][-3000:]
    assert len(run["snaps"]) == 3 and run["births"] is not None, f"RUN INCOMPLETE: {len(run['snaps'])} snapshots, birth log {'present' if run['births'] is not None else 'missing'}"
    return run["snaps"], run["births"]


def read(snap):
    d = {}
    with h5py.File(snap, "r") as F:
        d["t"], d["L"] = float(F["Header"].attrs["Time"]), float(F["Header"].attrs["BoxSize"])
        for t in ("PartType0", "PartType4"):
            if t in F and len(F[t]["Masses"]) > 0:
                q = {k: F[t][k][:] for k in F[t].keys() if F[t][k].ndim <= 2}
                if q["Metallicity"].ndim == 2:
                    q["Metallicity"] = q["Metallicity"][:, 0]
                d[t] = q
    return d


def test_mass_and_metals_conserved(run):
    snaps, _ = finished(run)
    d0 = read(snaps[0]); g0 = d0["PartType0"]
    M0, Z0 = math.fsum(g0["Masses"]), math.fsum(g0["Masses"] * g0["Metallicity"])
    for s in snaps:
        d = read(s); parts = [d[t] for t in ("PartType0", "PartType4") if t in d]
        M = math.fsum(math.fsum(p["Masses"]) for p in parts)
        Z = math.fsum(math.fsum(p["Masses"] * p["Metallicity"]) for p in parts)
        print(f"RESULT {s.name}: mass {M / M0 - 1:.2e}, metal mass {Z / Z0 - 1:.2e}")
        assert abs(M / M0 - 1) <= 1e-13, f"TOTAL MASS {s.name}: changed by {M / M0 - 1:.3e}"
        assert abs(Z / Z0 - 1) <= 1e-12, f"METAL MASS {s.name}: changed by {Z / Z0 - 1:.3e}"
        assert np.all(d["PartType0"]["Masses"] > 0), f"TOTAL MASS {s.name}: a gas cell without mass"


def test_stars_hold_drawn_mass(run):
    snaps, births = finished(run)
    st = read(snaps[-1]).get("PartType4")
    assert st is not None and len(st["Masses"]) >= 1000, "fewer than 1000 stars formed"
    off = np.abs(st["Masses"] / st["SingleStarDrawnMass"] - 1)
    ok = births[:, 8] == 1
    off_log = np.abs(births[ok, 5] / births[ok, 4] - 1)
    print(f"RESULT stars {len(off)}, largest offset from the drawn mass {off.max():.2e}; logged births {ok.sum()}, failed {(~ok).sum()}")
    assert np.all(off <= 0.01), f"DRAWN MASS: {np.sum(off > 0.01)} stars more than 1% off their drawn mass"
    assert np.all(off_log <= 0.01), f"DRAWN MASS: {np.sum(off_log > 0.01)} logged births more than 1% off their drawn mass"


def kroupa_cdf(m):
    """number-weighted Kroupa (2001) IMF on [M_MIN, M_MAX]: dN/dm ~ m^-1.3 below 0.5 Msun, m^-2.3 above, continuous"""
    b = 0.5
    def F(x):
        x = np.asarray(x, dtype=float)
        lo = 2.0 * (M_MIN ** -0.3 - np.minimum(x, b) ** -0.3) / 0.3  # 2 m^-1.3 below b matches m^-2.3 at b
        hi = np.where(x > b, (b ** -1.3 - np.maximum(x, b) ** -1.3) / 1.3, 0.0)
        return lo + hi
    return F(m) / F(M_MAX)


def test_imf(run):
    snaps, births = finished(run)
    m = np.sort(births[:, 4]); n = len(m)
    st = read(snaps[-1])["PartType4"]
    assert m.min() >= M_MIN and m.max() <= M_MAX, f"IMF: drawn masses {m.min()}..{m.max()} outside [{M_MIN}, {M_MAX}]"
    assert st["SingleStarDrawnMass"].min() >= M_MIN and st["SingleStarDrawnMass"].max() <= M_MAX, "IMF: a star's drawn mass outside the IMF range"
    c = kroupa_cdf(m); k = np.arange(1, n + 1)
    D = max(np.max(k / n - c), np.max(c - (k - 1) / n))
    print(f"RESULT draws {n}, KS distance from Kroupa {D:.4f}, bar {1.95 / math.sqrt(n):.4f}")
    assert D < 1.95 / math.sqrt(n), f"IMF: KS distance {D:.4f} from Kroupa above {1.95 / math.sqrt(n):.4f}"


def test_birth_metallicity(run):
    snaps, _ = finished(run)
    g0 = read(snaps[0])["PartType0"]; zlo, zhi = g0["Metallicity"].min(), g0["Metallicity"].max()
    for s in snaps[1:]:
        st = read(s).get("PartType4")
        if st is None:
            continue
        zb, z = st["SingleStarBirthMetallicity"], st["Metallicity"]
        rel = np.abs(zb / z - 1)
        print(f"RESULT {s.name}: stars {len(z)}, birth vs collected metallicity largest {rel.max():.2e}")
        assert np.all(zb > 0), f"BIRTH METALLICITY {s.name}: {np.sum(zb <= 0)} stars without one"
        assert np.all(rel <= 1e-12), f"BIRTH METALLICITY {s.name}: {np.sum(rel > 1e-12)} stars differ from their collected gas, largest {rel.max():.3e}"
        assert np.all((zb >= zlo) & (zb <= zhi)), f"BIRTH METALLICITY {s.name}: outside the gas range [{zlo}, {zhi}]"


def test_positions(run):
    snaps, births = finished(run)
    ok = births[:, 8] == 1
    most = np.unique(births[ok][:, [0, 1]], axis=0, return_counts=True)[1].max()
    assert most > 31, f"precondition: at most {most} stars of one cell in one step"
    h0 = np.median(read(snaps[0])["PartType0"]["KernelMaxRadius"])
    for s in snaps[1:]:
        d = read(s); st = d.get("PartType4")
        if st is None:
            continue
        x = np.mod(st["Coordinates"], d["L"])
        twins = len(x) - len(np.unique(x, axis=0))
        near = cKDTree(x, boxsize=d["L"]).query(x, k=2)[0][:, 1].min() / h0
        print(f"RESULT {s.name}: stars {len(x)}, most of one cell in one step {most}, shared positions {twins}, closest two {near:.2e} h0")
        assert twins == 0, f"SHARED POSITION {s.name}: {twins} stars on the position of another"
        assert near > 1e-8, f"SHARED POSITION {s.name}: closest two stars {near:.3e} h0 apart"
    # the first step's stars in the first snapshot holding stars: their parents were at rest with the initial kernel radius
    d = read(next(s for s in snaps if "PartType4" in read(s)))
    g, st, L = d["PartType0"], d["PartType4"], d["L"]
    cell = {int(i): k for k, i in enumerate(g["ParticleIDs"]) if g["ParticleChildIDsNumber"][k] == 0}
    tf = st["StellarFormationTime"]
    use = [k for k in np.flatnonzero(tf == tf.min()) if int(st["ParticleIDs"][k]) in cell]
    off = np.array([np.linalg.norm((st["Coordinates"][k] - g["Coordinates"][cell[int(st["ParticleIDs"][k])]] + 0.5 * L) % L - 0.5 * L) / h0 for k in use])
    print(f"RESULT first-step stars {len(off)}, offset from the parent {off.min():.5f}..{off.max():.5f} h0")
    assert len(off) >= 100, f"OFFSET: only {len(off)} first-step stars with their parent cell"
    assert np.all(np.abs(off - 0.01) <= 0.002), f"OFFSET: {np.sum(np.abs(off - 0.01) > 0.002)} stars not 0.01 h0 off their parent, range {off.min():.3e}..{off.max():.3e}"


def test_sfr_log(run):
    _, births = finished(run)
    sfr = np.loadtxt(OUT / "sfr.txt", comments="#", ndmin=2)
    kept = {}
    for t, m, ok in zip(births[:, 0], births[:, 5], births[:, 8]):
        kept[t] = kept.get(t, 0.0) + (m if ok == 1 else 0.0)
    rows = [(t, m) for t, m in zip(sfr[:, 0], sfr[:, 4]) if t in kept]
    other = [m for t, m in zip(sfr[:, 0], sfr[:, 4]) if t not in kept]
    print(f"RESULT sfr.txt rows {len(sfr)}, at birth steps {len(rows)}: " + ", ".join(f"{m:.6g} of {kept[t]:.6g}" for t, m in rows))
    assert len(rows) >= 1, "SFR LOG: no row at the time of a birth step"
    for t, m in rows:
        assert abs(m - kept[t]) <= 1e-5 * kept[t], f"SFR LOG: time {t}: stellar mass formed {m}, the step's kept stars collected {kept[t]}"
    assert not any(other), f"SFR LOG: {sum(1 for m in other if m != 0)} rows without a birth book stellar mass"


def test_imf_lower_bound(tmp_path):
    exe = tmp_path / "imf_lower_bound"
    c = subprocess.run(["mpicxx", "-std=c++17", "-O2", "-I", str(TEST_DIR.parent.parent / "src"), str(TEST_DIR / "imf_lower_bound.cc"), "-o", str(exe), "-lm"],
                       capture_output=True, text=True)
    assert c.returncode == 0, f"compilation failed:\n{c.stderr}"
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    print(r.stdout)
    failed = [l for l in r.stdout.splitlines() if l.startswith("NOT MET")]
    assert r.returncode == 0 and not failed, "IMF LOWER BOUND: " + "; ".join(failed or [f"exit {r.returncode}"])


def test_imf_limits_refused(run, monkeypatch):
    monkeypatch.chdir(TEST_DIR)  # the binary the run built, with IMFSampleMinMass 1000 above the default IMFSampleMaxMass 350
    params = write_params_with_overrides(f"{TEST_NAME}.params", {"IMFSampleMinMass": 1000, "OutputDir": "output_refused"})
    r = subprocess.run(mpi_launch_command(1) + ["./GIZMO", params, "0"], capture_output=True, text=True, timeout=600)
    print(f"RESULT refused run: exit {r.returncode}, " + "; ".join(l for l in r.stdout.splitlines() if "ERROR: the sampled IMF" in l))
    assert r.returncode != 0, "IMF LIMITS: the run with IMFSampleMinMass 1000 > IMFSampleMaxMass 350 did not stop"
    assert "IMFSampleMinMass = 1000, IMFSampleMaxMass = 350" in r.stdout, "IMF LIMITS: no start-up message naming both values"
    assert not list((TEST_DIR / "output_refused").glob("snapshot_*.hdf5")), "IMF LIMITS: the refused run wrote a snapshot"
