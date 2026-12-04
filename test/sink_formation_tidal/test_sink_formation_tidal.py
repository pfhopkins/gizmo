"""sink_formation_tidal: which cells form sinks in a tidal field must not depend on the unit system
or on how often snapshots are written.

A cold gas sphere above the formation threshold sits next to a point mass (see
make_sink_formation_tidal_ics.py), so the tidal (Hill) criterion decides where sinks may form. The
same problem is run in pc/Msun/km/s, in pc/Msun/m/s, and in km/s again with 46 snapshots instead of 3.
The sink formation ledgers (sink_events/formation.npy) of the three runs must list the same sinks at
the same times. Two ranks, one thread: the comparison is exact, and the runs are deterministic.
"""
import sys
from os import chdir, getcwd
from pathlib import Path

import numpy as np
import pytest

from gizmo.test import build_and_run_test, parse_params, run_test

TEST_NAME = "sink_formation_tidal"
TEST_DIR = Path(__file__).parent
RANKS, THREADS = 2, 1
KMS_PER_MS = 1e-3       # a time in pc/(m/s) is this many times its value in pc/(km/s)
TIME_KEYS = ("TimeMax", "MaxSizeTimestep", "MinSizeTimestep", "TimeBetSnapshot", "TimeBetStatistics")
MIN_SINKS = 100         # the comparison means nothing unless the run forms sinks; it forms several hundred


def _ledger(output_dir, time_scale=1.0):
    led = np.load(TEST_DIR / output_dir / "sink_events" / "formation.npy")
    return {int(i): float(t) * time_scale for i, t in zip(led["sink_id"], led["time"])}


def _variant(overrides):
    cwd = getcwd()
    try:
        chdir(TEST_DIR)
        run_test(TEST_NAME, RANKS, THREADS, param_overrides=overrides)
    finally:
        chdir(cwd)


@pytest.fixture(scope="module")
def reference():
    """The km/s run, with the parameter file as it stands."""
    ic = TEST_DIR / f"{TEST_NAME}_ics.hdf5"
    if not ic.exists():
        sys.path.insert(0, str(TEST_DIR))
        from make_sink_formation_tidal_ics import make_sink_formation_tidal_ics
        make_sink_formation_tidal_ics(str(ic))
    build_and_run_test(TEST_NAME, RANKS, THREADS)
    ref = _ledger("output")
    assert len(ref) >= MIN_SINKS, f"only {len(ref)} sinks formed; the test needs a populated formation ledger"
    return ref


def _assert_same_ledger(ref, other, what):
    only_ref, only_other = set(ref) - set(other), set(other) - set(ref)
    assert not only_ref and not only_other, (
        f"{what}: {len(ref)} vs {len(other)} sinks; {len(only_ref)} form only in the reference run, "
        f"{len(only_other)} only in the other")
    moved = [i for i in ref if abs(other[i] - ref[i]) > 1e-9 * ref[i]]
    assert not moved, f"{what}: {len(moved)} of {len(ref)} sinks form at a different time"


def test_unit_invariance(reference):
    """The same run with velocities in m/s: every dimensional parameter is rescaled, the physics is not."""
    params = parse_params(str(TEST_DIR / f"{TEST_NAME}.params"))
    overrides = {k: float(params[k]) * KMS_PER_MS for k in TIME_KEYS}
    overrides.update({"UnitVelocity_in_cm_per_s": 1.0e2, "OutputDir": "output_ms"})
    _variant(overrides)
    _assert_same_ledger(reference, _ledger("output_ms", 1 / KMS_PER_MS), "km/s vs m/s units")


def test_snapshot_cadence(reference):
    """Writing a snapshot must leave the run as it found it: 20x as many snapshots, same sinks."""
    params = parse_params(str(TEST_DIR / f"{TEST_NAME}.params"))
    _variant({"TimeBetSnapshot": float(params["TimeBetSnapshot"]) / 20, "OutputDir": "output_dense"})
    _assert_same_ledger(reference, _ledger("output_dense"), "3 vs 47 snapshots")
