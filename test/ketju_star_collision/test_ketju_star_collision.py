"""KETJU_MERGE_STARS: two stars of a region on a hyperbolic orbit merge when they touch, at the time the two-body orbit gives,
with mass and momentum conserved; a pair that passes just outside contact does not merge and keeps its orbit.
The tests are skipped where MSTAR is not installed (scripts/get_ketju.sh)."""
import os
import re
import shutil
import subprocess
from glob import glob
from os import path

import h5py
import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, run_test
from make_ketju_star_collision_ics import (G, KMS, KPC, M1, M2, MSUN, MU, R_CONTACT, R_START, UNIT_MASS, UNIT_TIME, V_INF, pair, write_ics)

TEST_NAME = "ketju_star_collision"
TEST_DIR = path.dirname(path.abspath(__file__))
SEMI_MAJOR_AXIS = MU / V_INF**2
# Mass: the product has the sum of the two masses and the survivor of the run takes it, exact to the last bit or two. Momentum and
# centre of mass of all stars, in units of the heavier star's mass times the pair's initial speed and separation: MSTAR puts the product
# at the pair's centre of mass with its momentum, so only round-off and the tree's force between the pair and the far star (not exactly
# opposite) remain; measured 2e-13 and 3e-13.
# Orbit of the pair that does not merge (KetjuIntegrationTolerance 1e-12): measured 7e-12 in energy, 2e-11 in angular momentum, 3e-13 in
# the eccentricity vector; its place on the orbit within 1e-6 of the time elapsed (MSTAR's tolerance for the end time of an integration),
# measured 1e-7.
# Time of the merger: a contact that MSTAR lands on is found to 5e-4 of one of its steps; 1e-6 of the time of approach is 290 s, in which
# the stars move by 0.16 contact distances.
BARS = dict(time=1e-6, masses=1e-15, total_mass=1e-15, momentum=1e-11, centre=1e-11, energy=1e-10, spin=1e-10, eccentricity=1e-11, orbit_time=1e-6)
# With the third star at 600 AU the two-body orbit is only an approximation: the star changes the time of contact by the order of its
# tide over the approach, (m3 / M) (r / d)^3 = 6e-5 at the start; measured 3e-6. The orbit of the third star around the pair keeps its
# energy but for the work of the pair's quadrupole during the approach; measured 7e-8.
BARS_THIRD = dict(time=1e-4, masses=1e-15, total_mass=1e-15, momentum=1e-11, outer_orbit=1e-6)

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
def runs(mstar_commit):
    """one build for all tests; run(tag, pericentre in contact distances, third_body, tasks) makes a run and returns its
    snapshots (time and the stars in the order of their IDs), the rows of its merger file and its log"""
    build_gizmo_for_test(TEST_NAME, 1)
    done = {}

    def run(tag, pericentre, third_body=False, tasks=1):
        if tag in done:
            return done[tag]
        write_ics(path.join(TEST_DIR, "ketju_star_collision_ics.hdf5"), pericentre * R_CONTACT, third_body)
        out, kept = path.join(TEST_DIR, "output"), path.join(TEST_DIR, f"output_{tag}")
        shutil.rmtree(out, ignore_errors=True); shutil.rmtree(kept, ignore_errors=True)
        cwd = os.getcwd(); os.chdir(TEST_DIR)
        try:
            run_test(TEST_NAME, tasks, 1, log_suffix=f"_{tag}")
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
            done[tag] = (snaps, mergers, f.read())
        return done[tag]
    return run


def anomaly(r, e):
    """hyperbolic anomaly (positive) and mean anomaly of the orbit of eccentricity e at separation r"""
    H = np.arccosh((1 + r / SEMI_MAJOR_AXIS) / e)
    return H, e * np.sinh(H) - H


def contact_time(pericentre):
    """time [s] from the start, R_START apart and approaching, to the first contact, on the two-body orbit with the given
    pericentre distance [cm]: t = sqrt(a^3 / mu) (e sinh H - H) from the pericentre, with r = a (e cosh H - 1), a = mu / v_inf^2"""
    e = 1 + pericentre / SEMI_MAJOR_AXIS
    return np.sqrt(SEMI_MAJOR_AXIS**3 / MU) * (anomaly(R_START, e)[1] - anomaly(R_CONTACT, e)[1])


def momentum(stars):
    return (stars["Masses"][:, None] * stars["Velocities"]).sum(0)


def centre(stars):
    return (stars["Masses"][:, None] * stars["Coordinates"]).sum(0)


# pericentre in units of the contact distance: head-on, and 1 per cent inside it
@pytest.mark.parametrize("pericentre", [0.0, 0.99], ids=["head_on", "graze"])
def test_contact_merges(runs, pericentre):
    """the pair merges at the first contact of its two-body orbit; the heavier star (ID 1) is left, at rest at the centre of
    mass, with the mass of both"""
    snaps, mergers, log = runs(f"merge_{pericentre}", pericentre)
    assert len(mergers) == 1
    first, last = snaps[0][1], snaps[-1][1]
    m = np.array([M1, M2]) * MSUN / UNIT_MASS
    assert len(re.findall(r"^KETJU: star collision: ID 2 .* into ID 1 ", log, re.M)) == 1
    row = mergers[0]
    assert (row["ID1"], row["ID2"], row["Child1"], row["Child2"], row["IsCollision"]) == (1, 2, 0, 0, 1)
    assert np.array_equal(first["Masses"][:2], m) and np.array_equal(first["ParticleIDs"], [1, 2, 3]) and np.array_equal(last["ParticleIDs"], [1, 3])
    scale = first["Masses"][0] * np.linalg.norm(first["Velocities"][0] - first["Velocities"][1])
    drift = centre(last) - centre(first) - momentum(first) * (snaps[-1][0] - snaps[0][0]) * KMS * UNIT_TIME / KPC
    err = dict(masses=max(abs(row["M1"] / m[0] - 1), abs(row["M2"] / m[1] - 1), abs(row["MRemnant"] / m.sum() - 1), abs(last["Masses"][0] / m.sum() - 1)),
               total_mass=abs(last["Masses"].sum() / first["Masses"].sum() - 1), momentum=np.linalg.norm(momentum(last) - momentum(first)) / scale,
               centre=np.linalg.norm(drift) * KPC / (first["Masses"][0] * R_START))
    late = row["Time"] * UNIT_TIME - contact_time(pericentre * R_CONTACT)
    print(f"RESULT ketju_star_collision pericentre {pericentre}: merger after {row['Time'] * UNIT_TIME / 3.155e7:.4f} yr, {late:.3e} s after the contact, " + ", ".join(f"{k} {x:.2e}" for k, x in err.items()))
    assert {k: x for k, x in err.items() if not x < BARS[k]} == {}
    # in every snapshot after the contact there is one star for the two
    for time, s in snaps:
        assert (len(s["ParticleIDs"]) == 2) == (time > row["Time"]), f"snapshot at {time}, contact at {row['Time']}"


@pytest.mark.xfail(reason="MSTAR books the collision of two stars alone in a region at the end of the step that holds the contact, days to months late")
@pytest.mark.parametrize("pericentre", [0.0, 0.99], ids=["head_on", "graze"])
def test_merger_at_the_time_of_contact(runs, pericentre):
    """the merger file gives the time of the first contact of the two-body orbit"""
    _, mergers, _ = runs(f"merge_{pericentre}", pericentre)
    assert len(mergers) == 1
    assert abs(mergers[0]["Time"] * UNIT_TIME / contact_time(pericentre * R_CONTACT) - 1) < BARS["time"]


def test_near_miss_keeps_the_orbit(runs):
    """a pericentre 1 per cent outside contact: no merger, and after the passage the pair is on its hyperbola"""
    pericentre = 1.01 * R_CONTACT
    snaps, mergers, log = runs("miss", 1.01)
    assert len(mergers) == 0 and "star collision" not in log
    a, e = SEMI_MAJOR_AXIS, 1 + pericentre / SEMI_MAJOR_AXIS
    mean_motion = np.sqrt(MU / a**3)
    x0, v0 = pair(pericentre)
    passage = anomaly(R_START, e)[1] / mean_motion  # time of the pericentre

    def elements(r, w):
        """energy, angular momentum, eccentricity vector, and the time since the pericentre from the position on the orbit"""
        d = np.linalg.norm(r); spin = np.cross(r, w); ecc = np.cross(w, spin) / MU - r / d
        return 0.5 * w @ w - MU / d, spin, ecc, np.sign(r @ w) * anomaly(d, np.linalg.norm(ecc))[1] / mean_motion
    e0, l0, ecc0, t0 = elements(x0[0] - x0[1], v0[0] - v0[1])
    assert abs(t0 / -passage - 1) < 1e-12 and abs(np.linalg.norm(ecc0) / e - 1) < 1e-12
    worst = dict(energy=0.0, spin=0.0, eccentricity=0.0, orbit_time=0.0); after = 0
    for time, s in snaps[1:]:
        assert np.array_equal(s["ParticleIDs"], [1, 2, 3]) and np.array_equal(s["Masses"], snaps[0][1]["Masses"])
        e1, l1, ecc1, t1 = elements((s["Coordinates"][0] - s["Coordinates"][1]) * KPC, (s["Velocities"][0] - s["Velocities"][1]) * KMS)
        err = dict(energy=abs(e1 / e0 - 1), spin=np.linalg.norm(l1 - l0) / np.linalg.norm(l0), eccentricity=np.linalg.norm(ecc1 - ecc0),
                   orbit_time=abs((t1 - t0) / (time * UNIT_TIME) - 1))
        worst = {k: max(worst[k], err[k]) for k in worst}
        after += time * UNIT_TIME > passage
    print(f"RESULT ketju_star_collision near miss: pericentre after {passage / 3.155e7:.4f} yr, {after} snapshots after it, " + ", ".join(f"{k} {x:.2e}" for k, x in worst.items()))
    assert after >= 3
    assert {k: x for k, x in worst.items() if not x < BARS[k]} == {}


def test_merger_beside_a_third_star(runs):
    """the pair merges (pericentre 0.8 contact distances) with a third star bound to it in the same region, on 2 tasks: MSTAR
    goes on with two bodies, mass and momentum of the three are conserved"""
    snaps, mergers, log = runs("third", 0.8, third_body=True, tasks=2)
    first, last = snaps[0][1], snaps[-1][1]
    assert len(mergers) == 1 and (mergers[0]["ID1"], mergers[0]["ID2"], mergers[0]["IsCollision"]) == (1, 2, 1)
    assert np.array_equal(first["ParticleIDs"], [1, 2, 3, 4]) and np.array_equal(last["ParticleIDs"], [1, 3, 4])
    scale = first["Masses"][0] * np.linalg.norm(first["Velocities"][0] - first["Velocities"][1])
    err = dict(time=abs(mergers[0]["Time"] * UNIT_TIME / contact_time(0.8 * R_CONTACT) - 1), masses=abs(last["Masses"][0] / first["Masses"][:2].sum() - 1),
               total_mass=abs(last["Masses"].sum() / first["Masses"].sum() - 1), momentum=np.linalg.norm(momentum(last) - momentum(first)) / scale)
    # the product and the third star stay on the orbit of the pair's centre of mass and the third star
    def outer(s, i, j):
        r, w, mu = (s["Coordinates"][j] - s["Coordinates"][i]) * KPC, (s["Velocities"][j] - s["Velocities"][i]) * KMS, G * (s["Masses"][i] + s["Masses"][j]) * UNIT_MASS
        return 0.5 * w @ w - mu / np.linalg.norm(r)
    f = first["Masses"][:2] / first["Masses"][:2].sum()
    com = {"Coordinates": np.vstack([f @ first["Coordinates"][:2], first["Coordinates"][3]]), "Velocities": np.vstack([f @ first["Velocities"][:2], first["Velocities"][3]]),
           "Masses": np.array([first["Masses"][:2].sum(), first["Masses"][3]])}
    err["outer_orbit"] = abs(outer(last, 0, 2) / outer(com, 0, 1) - 1)
    print("RESULT ketju_star_collision third star: " + ", ".join(f"{k} {x:.2e}" for k, x in err.items()))
    assert {k: x for k, x in err.items() if not x < BARS_THIRD[k]} == {}
