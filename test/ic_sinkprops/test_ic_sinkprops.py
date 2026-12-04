"""Sink properties written in an initial-conditions file must survive the read.

Two gas-free sinks 0.2 pc apart carry distinctive values in the sink datasets. Read at restart flag 0
(a fresh IC), init() must keep the fields INPUT_READ_SINKPROPS reads: Sink_Radius, and ZAMS_Mass for a
main-sequence star that has lost mass since. Read at flag 2 (the same file treated as a snapshot), every
dataset is read, and ProtoStellarRadius_inSolar must come back as written.
"""

import os

import h5py
import numpy as np
import pytest

from gizmo.test import build_and_run_test, clean_test_outputs, get_final_snapshot, run_test

TEST_NAME = "ic_sinkprops"
TEST_DIR = f"test/{TEST_NAME}"
IC_FILE = f"{TEST_DIR}/{TEST_NAME}_ics.hdf5"

# sink 1: main-sequence star that has lost mass (ZAMS mass above its current mass); sink 2: young protostar
MASS = np.array([10.0, 0.5])
ZAMS = np.array([12.5, 0.0])
STAGE = np.array([5, 1], dtype=np.int32)
SINK_RADIUS = np.array([3.21e-4, 6.54e-4])          # pc; init() would set 1e-4 from the softening
R_PROTOSTAR = np.array([4.0, 7.89])                  # Rsun
SINK_MDOT = np.array([0.0, 2.5e-6])                  # Msun per code time unit


def _write_ic():
    pos = np.array([[0.4, 0.5, 0.5], [0.6, 0.5, 0.5]])
    with h5py.File(IC_FILE, "w") as F:
        h = F.create_group("Header").attrs
        h["NumPart_ThisFile"] = [0, 0, 0, 0, 0, 2]
        h["NumPart_Total"] = [0, 0, 0, 0, 0, 2]
        h["NumPart_Total_HighWord"] = [0, 0, 0, 0, 0, 0]
        h["MassTable"] = [0, 0, 0, 0, 0, 0]
        h["BoxSize"] = 1.0
        h["Time"] = 0.0
        h["Redshift"] = 0.0
        h["NumFilesPerSnapshot"] = 1
        g = F.create_group("PartType5")
        g.create_dataset("Coordinates", data=pos)
        g.create_dataset("Velocities", data=np.zeros((2, 3)))
        g.create_dataset("Masses", data=MASS)
        g.create_dataset("ParticleIDs", data=np.array([1, 2], dtype=np.uint32))
        g.create_dataset("StellarFormationTime", data=-np.ones(2))
        g.create_dataset("Sink_Mass", data=MASS)
        g.create_dataset("Sink_Mass_Reservoir", data=np.zeros(2))
        g.create_dataset("Sink_Radius", data=SINK_RADIUS)
        g.create_dataset("Sink_Mdot", data=SINK_MDOT)
        g.create_dataset("ProtoStellarRadius_inSolar", data=R_PROTOSTAR)
        g.create_dataset("ZAMS_Mass", data=ZAMS)
        g.create_dataset("ProtoStellarStage", data=STAGE)
        # read just before Sink_Mdot at flag 2; nonzero, so a read that runs past Sink_Mdot shows up
        g.create_dataset("Sink_Specific_AngMom", data=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]) * 1e-3)


def _sinks(snap):
    with h5py.File(snap, "r") as f:
        g = f["PartType5"]
        o = np.argsort(np.array(g["ParticleIDs"]))
        return {k: np.array(g[k])[o] for k in ("Sink_Radius", "ZAMS_Mass", "ProtoStellarRadius_inSolar",
                                               "ProtoStellarStage", "StarLuminosity_Solar")}


def test_ic_sinkprops():
    _write_ic()

    # flag 0: a fresh IC
    build_and_run_test(TEST_NAME, 1, 1)
    s0 = _sinks(f"{TEST_DIR}/output/snapshot_000.hdf5")
    print(f"\n  flag 0, t = 0: {s0}")

    # flag 2: the same file read as a snapshot, every dataset included
    clean_test_outputs(TEST_NAME)
    cwd = os.getcwd()
    try:
        os.chdir(TEST_DIR)
        run_test(TEST_NAME, 1, 1, restart_flag=2)
    finally:
        os.chdir(cwd)
    s2 = _sinks(get_final_snapshot(TEST_NAME))
    print(f"  flag 2, t = 1e-6: {s2}")

    assert list(s0["ProtoStellarStage"]) == list(STAGE)
    assert s0["Sink_Radius"] == pytest.approx(SINK_RADIUS, rel=1e-6, abs=0), "flag 0: Sink_Radius from the IC was replaced"
    assert s0["ZAMS_Mass"][0] == pytest.approx(ZAMS[0], rel=1e-6, abs=0), "flag 0: ZAMS_Mass from the IC was replaced"
    # the protostar contracts by a negligible amount over 1e-6 code time units (about a year)
    assert s2["ProtoStellarRadius_inSolar"][1] == pytest.approx(R_PROTOSTAR[1], rel=1e-3, abs=0), \
        "flag 2: ProtoStellarRadius_inSolar does not match the file"
    assert s2["Sink_Radius"] == pytest.approx(SINK_RADIUS, rel=1e-6, abs=0)
    assert s2["ZAMS_Mass"][0] == pytest.approx(ZAMS[0], rel=1e-6, abs=0)
