"""KETJU with a tide: a pair that is a region, and a 20 Msun star outside it whose tide changes the pair's orbit. The region gets
that field from the kicks of the tree, minus the tree's own softened force between the two members. The reference is the direct
integration of the three bodies. The test is skipped where MSTAR is not installed (scripts/get_ketju.sh)."""
import os
import re
import shutil
import subprocess
from glob import glob
from os import path

import h5py
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from gizmo.test import build_gizmo_for_test, run_test
from make_ketju_tide_ics import DISTANCE, G, KMS, KPC, MASS, PERIOD, SEMI_MAJOR_AXIS, UNIT_TIME, state, write_ics

TEST_NAME = "ketju_tide"
TEST_DIR = path.dirname(path.abspath(__file__))
STEPS = (6.4e-8, 3.2e-8)                            # MaxSizeTimestep of the two runs; the steps are 51 and 102 per period of the pair
# The pair's elements in a snapshot are those of its state as MSTAR has it, which carries the tide of the half-kick that opened
# the step but not yet that of the half-kick that will close it: they are off the true ones by the tide over half a step,
# s = (m3 / M) (a / d)^3 pi h / P for a step h (3.9e-5 for the first run), times a number of order one that depends on where the
# pair is on its orbit. Measured: 3.1 s in the semi-major axis, 1.1 s in the eccentricity vector, 1.3 s in the angular momentum,
# and half as much in the second run for its own s (2.6, 1.1 and 0.7), so the error is of first order in the step as it should be.
BARS = dict(semi_major_axis=6.0, eccentricity=3.0, momentum=3.0)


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


def elements(x, v):
    """semi-major axis, eccentricity vector and specific angular momentum of the pair (stars 1 and 2)"""
    r, w, mu = x[1] - x[0], v[1] - v[0], G * MASS[:2].sum()
    d = np.linalg.norm(r); spin = np.cross(r, w)
    return 1 / (2 / d - w @ w / mu), np.cross(w, spin) / mu - r / d, spin


def reference(at):
    """the states [cgs] of the three point masses at the given times [s]: direct integration (DOP853, relative tolerance 1e-13;
    with 1e-11 the elements below change by less than 1e-9)"""
    def rate(t, y):
        x = y[:9].reshape(3, 3); a = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                if i != j:
                    d = x[j] - x[i]; a[i] += G * MASS[j] * d / np.linalg.norm(d)**3
        return np.concatenate([y[9:], a.ravel()])
    x, v = state()
    y = solve_ivp(rate, (0, at[-1]), np.concatenate([x.ravel(), v.ravel()]), method="DOP853", rtol=1e-13, atol=1e-10, t_eval=at).y.T
    return [(q[:9].reshape(3, 3), q[9:].reshape(3, 3)) for q in y]


@pytest.fixture(scope="module")
def errors(mstar_commit):
    """the two runs: for each the largest errors of the pair's elements against the reference in units of s, and what the tide
    did to the elements in the reference"""
    build_gizmo_for_test(TEST_NAME, 1)
    write_ics(path.join(TEST_DIR, "ketju_tide_ics.hdf5"))
    result = []
    for number, limit in enumerate(STEPS):
        out, kept = path.join(TEST_DIR, "output"), path.join(TEST_DIR, f"output_run{number}")
        shutil.rmtree(out, ignore_errors=True); shutil.rmtree(kept, ignore_errors=True)
        cwd = os.getcwd(); os.chdir(TEST_DIR)
        try:
            run_test(TEST_NAME, 1, 1, param_overrides={"MaxSizeTimestep": limit}, log_suffix=f"_run{number}")
        finally:
            os.chdir(cwd)
        shutil.move(out, kept)
        snaps = []
        for name in sorted(glob(path.join(kept, "snapshot_*.hdf5")))[1:11]:      # ten, inside steps; the one after them is that of the end of the run
            with h5py.File(name, "r") as f:
                g = f["PartType4"]; order = np.argsort(g["ParticleIDs"][:])
                snaps.append((float(f["Header"].attrs["Time"]) * UNIT_TIME, g["Coordinates"][:][order] * KPC, g["Velocities"][:][order] * KMS, g["TimeStep"][:][order]))
        assert len(snaps) == 10
        step = snaps[-1][3]
        assert step[0] == step[1] == step[2] and 0.5 * limit < step[0] <= limit
        s = MASS[2] / MASS[:2].sum() * (SEMI_MAJOR_AXIS / DISTANCE)**3 * np.pi * step[0] * UNIT_TIME / PERIOD
        worst, tide = dict.fromkeys(BARS, 0.0), dict.fromkeys(BARS, 0.0)
        a0, e0, l0 = elements(*state())
        for (t, x, v, _), (x_ref, v_ref) in zip(snaps, reference([q[0] for q in snaps])):
            a, e, l = elements(x, v); a_ref, e_ref, l_ref = elements(x_ref, v_ref)
            for key, value, change in (("semi_major_axis", abs(a / a_ref - 1), abs(a_ref / a0 - 1)), ("eccentricity", np.linalg.norm(e - e_ref), np.linalg.norm(e_ref - e0)),
                                       ("momentum", np.linalg.norm(l - l_ref) / np.linalg.norm(l_ref), np.linalg.norm(l_ref - l0) / np.linalg.norm(l0))):
                worst[key], tide[key] = max(worst[key], value / s), max(tide[key], change)
        print(f"RESULT ketju_tide step {step[0]:.3e} ({PERIOD / UNIT_TIME / step[0]:.0f} per period), s {s:.2e}: errors in units of s " + ", ".join(f"{k} {v:.2f}" for k, v in worst.items())
              + "; the tide changed " + ", ".join(f"{k} by {v:.2e}" for k, v in tide.items()))
        result.append((s, worst, tide))
    return result


def test_tide_changes_the_orbit(errors):
    """the reference itself: over ten periods the tide turns the eccentricity vector and the angular momentum by some 4 per cent,
    a thousand times the errors allowed below"""
    tide = errors[0][2]
    assert tide["eccentricity"] > 0.03 and tide["momentum"] > 0.03


@pytest.mark.parametrize("number", [0, 1])
def test_orbit_in_the_tide(errors, number):
    s, worst, _ = errors[number]
    assert {k: v for k, v in worst.items() if not v < BARS[k]} == {}


def test_first_order_in_the_step(errors):
    """half the step, half the error (in absolute terms; measured ratios 0.41, 0.49 and 0.28)"""
    (s0, coarse, _), (s1, fine, _) = errors
    assert abs(s1 / s0 - 0.5) < 1e-12
    assert all(fine[k] * s1 < 0.7 * coarse[k] * s0 for k in BARS)
