"""KETJU_PN_REMNANTS: two stars that died as black holes (remnant type of the stellar tables) are MSTAR's post-Newtonian bodies.
With the radiation reaction alone (KetjuPNTerms 8, the 2.5PN term) their orbit decays as Peters (1964, Phys. Rev. 136, B1224)
derived for it, and they merge at 12 Schwarzschild radii of their mass; with all terms the merger comes earlier by the size of
the terms Peters left out; two stars that died as white dwarfs keep their orbit.
The tests are skipped where MSTAR is not installed (scripts/get_ketju.sh) or the stellar tables are not (scripts/get_stella_tables.sh)."""
import os
import re
import shutil
import subprocess
from glob import glob
from os import environ, path

import h5py
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from gizmo.test import build_gizmo_for_test, run_test
from make_ketju_pn_remnants_ics import C, G, Z_BIRTH, gravitational_radius, write_ics

TEST_NAME = "ketju_pn_remnants"
TEST_DIR = path.dirname(path.abspath(__file__))
REPO = path.dirname(path.dirname(TEST_DIR))
REM_WD, REM_FSN = 0, 3                              # remnant types of the stellar tables: white dwarf, black hole of a failed supernova
MERGER_DISTANCE = 24.0                              # in G M / c^2: 12 Schwarzschild radii of the total mass


@pytest.fixture(scope="module")
def mstar_commit():
    """the commit of the MSTAR install the build uses, from its ketju.stamp ("unknown" for an install without one)"""
    asked = subprocess.run(["make", "-s", "--no-print-directory", "-C", "src", "CONFIGVARS=KETJU_REGULARIZATION", "ketju-path"], capture_output=True, text=True)
    ketju = dict(re.findall(r"^(KETJU_\w+)='(.*)'$", asked.stdout, re.M))
    assert "KETJU_OK" in ketju, asked.stdout + asked.stderr
    if ketju["KETJU_OK"] != "1":
        pytest.skip(f"no MSTAR install at {ketju['KETJU_PATH']}: run scripts/get_ketju.sh")
    stamp = path.join(ketju["KETJU_PATH"], "ketju.stamp")
    if not path.exists(stamp):
        return "unknown"
    with open(stamp) as f:
        return re.search(r"^commit: (\w+)$", f.read(), re.M)[1]


@pytest.fixture(scope="module")
def tables():
    """the stellar tables file, and star(drawn mass, remnant type): the remnant mass of the grid star of that drawn mass at the
    birth metallicity of the test, which must have that remnant type"""
    with open(path.join(REPO, "scripts", "get_stella_tables.sh")) as f:
        pin = re.search(r"^PIN=([0-9a-f]{40})", f.read(), re.M)[1]
    name = path.join(environ.get("STELLA_TABLES_PREFIX", path.join(path.expanduser("~"), ".stella-tables", pin[:7])), "stellar_tables_unified.hdf5")
    if not path.isfile(name):
        pytest.skip(f"no stellar tables at {name}: run scripts/get_stella_tables.sh or set STELLA_TABLES_PREFIX")
    with h5py.File(name, "r") as f:
        iz = int(np.argmin(np.abs(f["log_Z"][:] - np.log10(Z_BIRTH))))
        log_m, kind, remnant, life = f["log_M_init"][:], f["remnant_type"][iz], f["remnant_mass"][iz], f["lifetime_yr"][iz]

    def star(drawn, remnant_type):
        im = int(np.argmin(np.abs(log_m - np.log10(drawn))))
        assert abs(10**log_m[im] / drawn - 1) < 1e-6 and kind[im] == remnant_type and life[im] < 1.5e9, f"the tables have changed for a star of {drawn} Msun"
        return float(remnant[im])
    return name, star


@pytest.fixture(scope="module")
def runs(mstar_commit, tables):
    """one build for all tests; run(tag, masses, drawn masses, a, e, changed parameters) makes a run and returns its snapshots
    (time and the stars in the order of their IDs), the rows of its merger file and its log"""
    build_gizmo_for_test(TEST_NAME, 1)

    def run(tag, masses, drawn, a, e, changed):
        write_ics(path.join(TEST_DIR, "ketju_pn_remnants_ics.hdf5"), masses, drawn, a, e)
        out, kept = path.join(TEST_DIR, "output"), path.join(TEST_DIR, f"output_{tag}")
        shutil.rmtree(out, ignore_errors=True); shutil.rmtree(kept, ignore_errors=True)
        cwd = os.getcwd(); os.chdir(TEST_DIR)
        try:
            run_test(TEST_NAME, 1, 1, param_overrides={"StellarTablesFile": tables[0], **changed}, log_suffix=f"_{tag}")
        finally:
            os.chdir(cwd)
        shutil.move(out, kept)
        snaps = []
        for name in sorted(glob(path.join(kept, "snapshot_*.hdf5"))):
            with h5py.File(name, "r") as f:
                g = f["PartType4"]; order = np.argsort(g["ParticleIDs"][:])
                snaps.append((float(f["Header"].attrs["Time"]), {k: g[k][:][order] for k in ("ParticleIDs", "Masses", "Coordinates", "Velocities")}))
        with h5py.File(path.join(kept, "ketju_mergers.hdf5"), "r") as f:
            mergers = f["Mergers"][:]
        with open(path.join(TEST_DIR, f"test_{TEST_NAME}_{tag}.out")) as f:
            return snaps, mergers, f.read()
    return run


def decay_rate(masses):
    """beta = 64/5 G^3 m1 m2 (m1 + m2) / c^5 of Peters (1964), eq. 5.9 [km^4 / s]"""
    return 64 / 5 * G**3 * masses[0] * masses[1] * sum(masses) / C**5


def peters(masses, a0, e0, at):
    """semi-major axis and eccentricity at the given times: the orbit averages of Peters (1964), eqs. 5.6 and 5.7"""
    beta = decay_rate(masses)

    def rate(t, y):
        a, e = y; q = 1 - e * e
        return [-beta / (a**3 * q**3.5) * (1 + 73 / 24 * e**2 + 37 / 96 * e**4), -19 / 12 * beta * e / (a**4 * q**2.5) * (1 + 121 / 304 * e**2)]
    return solve_ivp(rate, (0, max(at)), [a0, e0], t_eval=at, rtol=1e-12, atol=1e-14).y


def elements(s, masses):
    """semi-major axis and eccentricity of the orbit of stars 1 and 2 (the Newtonian elements of their state)"""
    r, w, mu = s["Coordinates"][0] - s["Coordinates"][1], s["Velocities"][0] - s["Velocities"][1], G * sum(masses)
    d = np.linalg.norm(r); spin = np.cross(r, w)
    return 1 / (2 / d - w @ w / mu), np.linalg.norm(np.cross(w, spin) / mu - r / d)


def times(end, snapshots, steps):
    """the parameters of a run to time end with that many snapshots and at least that many steps"""
    return {"TimeMax": float(end), "TimeBetSnapshot": float(end / snapshots), "TimeBetStatistics": float(end), "MaxSizeTimestep": float(end / steps)}


def pair(snaps):
    """the snapshots in which both stars are there"""
    return [(t, s) for t, s in snaps if 2 in s["ParticleIDs"] and s["Masses"][1] > 0]


def test_circular_decay_and_merger(runs, tables):
    """Two black holes of 35.6 and 28.6 Msun on a circle of 100 G M / c^2 with the 2.5PN term alone: the semi-major axis follows
    a^4 = a0^4 - 4 beta t (Peters 1964, eq. 5.9), they merge when it is 24 G M / c^2, and the product has the mass and the recoil
    of the fit of Zlochower & Lousto (2015) for black holes without spin."""
    m = (tables[1](40.0, REM_FSN), tables[1](30.0, REM_FSN)); M = sum(m)
    rg = gravitational_radius(M); a0, beta = 100 * rg, decay_rate(m)
    t_merge = (a0**4 - (MERGER_DISTANCE * rg)**4) / (4 * beta)
    snaps, mergers, log = runs("circular", m, (40.0, 30.0), a0, 0.0, {"KetjuPNTerms": 8, "KetjuMergerKicks": 1, **times(1.1 * t_merge, 22, 64)})
    both = pair(snaps)
    assert len(both) >= 18 and len(mergers) == 1 and log.count("KETJU: merger of compact remnants") == 1

    # Peters' rate is that of the 2.5PN term to first order in the decay per orbit, x = P |da/dt| / a = P beta / a^4 (2e-4 at the start,
    # 1.5e-3 at 46 G M / c^2, the last snapshot before the merger); on a circle the error of the semi-major axis is of second order
    # (measured: up to 0.9 x^2). The bar is 3 x^2.
    worst = 0.0
    for t, s in both[1:]:
        a = elements(s, m)[0]; expected = (a0**4 - 4 * beta * t)**0.25
        x = 2 * np.pi * np.sqrt(expected**3 / (G * M)) * beta / expected**4
        worst = max(worst, abs(a / expected - 1) / x**2)
    row = mergers[0]
    time_error = row["Time"] / t_merge - 1

    # the fit for zero spin: a fraction (4 eta)^2 (E0 + 0.035 dm^4) + dm^6 eta (1 - sqrt(8/9)) of the mass is radiated, and the recoil
    # is 1.2e4 eta^2 dm (1 - 0.93 eta) km/s, with dm = (m1 - m2) / M and eta = m1 m2 / M^2
    dm = (m[0] - m[1]) / M; eta = (1 - dm * dm) / 4
    radiated = (4 * eta)**2 * (0.0025829 + 0.0773079 / 1.693959 + 0.035 * dm**4) + dm**6 * eta * (1 - np.sqrt(8 / 9))
    recoil = 1.2e4 * eta**2 * dm * (1 - 0.93 * eta) * C / 2.99792458e5
    t_before, before = both[-1]; t_after, after = snaps[-1]
    centre = (before["Masses"][:2, None] * before["Velocities"][:2]).sum(0) / before["Masses"][:2].sum()
    speed = np.linalg.norm(after["Velocities"][0] - centre)
    print(f"RESULT ketju_pn_remnants circular: {len(both)} snapshots before the merger, semi-major axis error {worst:.2f} x^2, merger at {row['Time']:.4f} "
          f"(Peters {t_merge:.4f}, {time_error:.2e}), mass after {row['MRemnant'] / M:.6f} M (fit {1 - radiated:.6f}), recoil {speed:.4f} km/s (fit {recoil:.4f})")
    assert worst < 3
    # the time of the merger: second order in x as well, summed over the decay (measured 3.5e-5)
    assert abs(time_error) < 2e-4
    assert (row["ID1"], row["ID2"], row["IsCollision"]) == (1, 2, 0) and row["M1"] == m[0] and row["M2"] == m[1]
    assert abs(row["MRemnant"] / (M * (1 - radiated)) - 1) < 1e-12
    assert list(after["ParticleIDs"][:2]) == [1, 3] and after["Masses"][0] == row["MRemnant"]
    # under the 2.5PN term the centre of two unequal masses moves by some 0.03 km/s, and the far star adds less than 0.01 km/s over
    # the run: 5e-4 of the recoil (measured 4.8e-4)
    assert abs(speed / recoil - 1) < 3e-3


def test_eccentric_decay(runs, tables):
    """the same two black holes with a = 200 G M / c^2 and e = 0.5 over half of their time to the merger: a and e follow Peters'
    orbit averages (1964, eqs. 5.6 and 5.7)"""
    m = (tables[1](40.0, REM_FSN), tables[1](30.0, REM_FSN)); M = sum(m)
    a0, e0, beta = 200 * gravitational_radius(M), 0.5, decay_rate(m)
    end = 7000.0                                    # about half of the 14300 s that Peters' rates give to the merger
    snaps, mergers, _ = runs("eccentric", m, (40.0, 30.0), a0, e0, {"KetjuPNTerms": 8, **times(end, 16, 32)})
    assert len(snaps) == 17 and len(pair(snaps)) == 17 and len(mergers) == 0
    t = np.array([t for t, _ in snaps[1:]]); a, e = np.array([elements(s, m) for _, s in snaps[1:]]).T
    a_peters, e_peters = peters(m, a0, e0, t)
    # Peters' rates are averages over an orbit: inside an orbit the elements are off them by up to their change over one orbit,
    # x = P |da/dt| / a (up to 1.9e-4 here; measured: a within 0.37 x, e within 0.17 x)
    q = 1 - e_peters**2
    x = 2 * np.pi * np.sqrt(a_peters**3 / (G * M)) * beta / (a_peters**4 * q**3.5) * (1 + 73 / 24 * e_peters**2 + 37 / 96 * e_peters**4)
    error_a, error_e = np.max(np.abs(a / a_peters - 1) / x), np.max(np.abs(e - e_peters) / x)
    print(f"RESULT ketju_pn_remnants eccentric: a from {a[0] / a0:.4f} to {a[-1] / a0:.4f} a0, e to {e[-1]:.4f}, x up to {x.max():.2e}, errors {error_a:.3f} x (a), {error_e:.3f} x (e)")
    assert a[-1] < 0.85 * a0 and e[-1] < 0.45
    assert error_a < 1 and error_e < 1


def test_pericentre_advance(runs, tables):
    """two black holes of 28.6 Msun with a = 1e4 G M / c^2 and e = 0.5 and the 1PN term alone: the pericentre turns by
    6 pi G M / (c^2 a (1 - e^2)) per orbit, and the orbit keeps its size and shape"""
    m = (tables[1](30.0, REM_FSN),) * 2; M = sum(m)
    a0, e0 = 1e4 * gravitational_radius(M), 0.5
    period = 2 * np.pi * np.sqrt(a0**3 / (G * M))
    snaps, mergers, _ = runs("pericentre", m, (30.0, 30.0), a0, e0, {"KetjuPNTerms": 1, **times(10 * period, 10, 40)})
    assert len(snaps) == 11 and len(pair(snaps)) == 11 and len(mergers) == 0

    def vector(s):
        r, w, mu = s["Coordinates"][0] - s["Coordinates"][1], s["Velocities"][0] - s["Velocities"][1], G * M
        return np.cross(w, np.cross(r, w)) / mu - r / np.linalg.norm(r)
    start, end = vector(snaps[0][1]), vector(snaps[-1][1])
    angle = np.arctan2(np.cross(start, end)[2], start @ end)
    expected = 10 * 6 * np.pi * G * M / (C**2 * a0 * (1 - e0**2))
    a, e = elements(snaps[-1][1], m)
    print(f"RESULT ketju_pn_remnants pericentre: turned by {angle:.6e} in 10 orbits, expected {expected:.6e} ({angle / expected - 1:.2e}), a {a / a0 - 1:.2e}, e {e - e0:.2e}")
    # the formula is the first order in G M / (c^2 a (1 - e^2)) = 1.3e-4; measured 1.2e-5 off it
    assert abs(angle / expected - 1) < 5e-4
    # the snapshots are at the same place on the orbit as the start, to that order (measured 2e-8 and 3e-10)
    assert abs(a / a0 - 1) < 1e-5 and abs(e - e0) < 1e-5


def test_all_terms_merge_later(runs, tables):
    """all terms (the default): from the same start as the first test the merger comes later than Peters' time. The velocity of a
    Newtonian circle is 1.4 per cent above that of the 1PN circle at this distance, which widens the orbit by 2.8 per cent and
    so lengthens the decay by some 12 per cent, and the 1PN and 2PN terms lower the radiated power by 4 to 18 per cent on the way.
    Measured: later by 21 per cent. This is a check of the size of the terms, not of a formula."""
    m = (tables[1](30.0, REM_FSN),) * 2; M = sum(m)
    rg = gravitational_radius(M); a0 = 100 * rg
    t_merge = (a0**4 - (MERGER_DISTANCE * rg)**4) / (4 * decay_rate(m))
    snaps, mergers, _ = runs("all_terms", m, (30.0, 30.0), a0, 0.0, {"KetjuPNTerms": 1855, **times(1.4 * t_merge, 7, 64)})
    assert len(mergers) == 1
    late = mergers[0]["Time"] / t_merge - 1
    print(f"RESULT ketju_pn_remnants all terms: merger {late:.4f} later than Peters' time, mass after {mergers[0]['MRemnant'] / M:.6f} M")
    assert 0.1 < late < 0.3
    # equal masses without spin: 4.822 per cent of the mass is radiated, and there is no recoil (KetjuMergerKicks is 0 as well)
    assert abs(mergers[0]["MRemnant"] / M - (1 - 0.0025829 - 0.0773079 / 1.693959)) < 1e-12


def test_white_dwarfs_keep_their_orbit(runs, tables):
    """two stars that died as white dwarfs are not post-Newtonian bodies: with all terms on and at the same 100 G M / c^2 they
    keep their Kepler orbit"""
    m = (tables[1](2.0, REM_WD),) * 2; M = sum(m)
    a0, e0 = 100 * gravitational_radius(M), 0.3
    period = 2 * np.pi * np.sqrt(a0**3 / (G * M))
    snaps, mergers, _ = runs("white_dwarfs", m, (2.0, 2.0), a0, e0, {"KetjuPNTerms": 1855, "KetjuMinStarMass": 0.1, **times(100.3 * period, 4, 16)})
    assert len(snaps) == 5 and len(pair(snaps)) == 5 and len(mergers) == 0
    a, e = np.array([elements(s, m) for _, s in snaps[1:]]).T
    print(f"RESULT ketju_pn_remnants white dwarfs: a {np.max(np.abs(a / a0 - 1)):.2e}, e {np.max(np.abs(e - e0)):.2e} off the start after 100 orbits")
    # black holes of this mass would have lost 1.2 per cent of a (Peters); the bar is that of test/ketju_binary
    assert np.max(np.abs(a / a0 - 1)) < 1e-9 and np.max(np.abs(e - e0)) < 1e-9
