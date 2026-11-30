"""STL-471: is a KETJU_SINKS build without a merge flag a gap? Run check that it is not (STARFORGE sinks).

Build: test/fewbody/Config.sh (STARFORGE sinks, so KETJU_SINKS) + KETJU_REGULARIZATION + KETJU_PN_COMPACT_OBJECTS (no protostellar
evolution in this config, so every sink is class 1; this flag makes them PN) + INPUT_IN_DOUBLEPRECISION, no KETJU_MERGE_STARS /
KETJU_MERGE_BH. IC: two 10 Msun Type-5 sinks (PN bodies, region centres by KetjuMinStarMass) at rest 1e-6 pc apart in a 1 pc
box; MSTAR merges them at 12 Schwarzschild radii within ~4e-9 code time (KetjuEnableBHMergerKicks 0: on, no kick). GIZMO's own
sink merger is refused (SinkMergerMaxMass 0).
Job 245807 (origin 1b01b553d): MSTAR merged them, the survivor holds 20 Msun and the sink rearrange removed the zeroed sink
('merged away 1 sink particles'): no mass is lost, so the STARFORGE KETJU_SINKS case needs no stop.
Bar (branch and STELLA_SMALL_BEFORE=1 origin alike): the run reaches TimeMax with one sink of 20 Msun (relative 1e-6) and one
'KETJU BH MERGER' line. Needs KETJU_PATH and KOKKOS_ROOT for the build (or STELLA_AUDIT_BIN_KETJU_NOMERGE)."""

import os
from glob import glob
from os.path import join

import h5py
import numpy as np
import pytest

from small_fixes_common import REPO, TEST_DIR, binary, run

BEFORE = bool(os.environ.get("STELLA_SMALL_BEFORE"))


def write_ic(fname, sep=1.0e-6, m=10.0):
    pos = np.array([[0.5 - 0.5 * sep, 0.5, 0.5], [0.5 + 0.5 * sep, 0.5, 0.5]])
    with h5py.File(fname, "w") as f:
        h = f.create_group("Header").attrs
        h["NumPart_ThisFile"] = [0, 0, 0, 0, 0, 2]; h["NumPart_Total"] = [0, 0, 0, 0, 0, 2]; h["NumPart_Total_HighWord"] = [0] * 6
        h["MassTable"] = [0.0] * 6; h["BoxSize"] = 1.0; h["Time"] = 0.0; h["Redshift"] = 0.0; h["NumFilesPerSnapshot"] = 1
        h["Flag_DoublePrecision"] = 1
        g = f.create_group("PartType5")
        g["Coordinates"] = pos; g["Velocities"] = np.zeros((2, 3)); g["Masses"] = np.full(2, m)
        g["ParticleIDs"] = np.array([1, 2], dtype=np.uint32); g["StellarFormationTime"] = -np.ones(2)


def test_sinks_merger_without_merge_flag():
    if not os.environ.get("STELLA_AUDIT_BIN_KETJU_NOMERGE") and not (os.environ.get("KETJU_PATH") and os.environ.get("KOKKOS_ROOT")):
        pytest.skip("KETJU_PATH / KOKKOS_ROOT not set")
    exe = binary("ketju_nomerge", base="test/fewbody/Config.sh", add=("KETJU_REGULARIZATION", "KETJU_PN_COMPACT_OBJECTS", "INPUT_IN_DOUBLEPRECISION"))
    name = "ketju_sinks" + ("_before" if BEFORE else "")
    d = join(TEST_DIR, "run_" + name); os.makedirs(d, exist_ok=True)
    write_ic(join(d, "pair_ics.hdf5"))
    params = {"InitCondFile": "pair_ics", "TimeMax": 2.0e-8, "TimeBetSnapshot": 1.0e-8, "TimeBetStatistics": 1.0e-8, "MaxSizeTimestep": 1.0e-9,
              "SinkMergerMaxMass": 0, "KetjuRegionRadius": 1.0e-3, "KetjuMinStarMass": 0.1, "KetjuMinBHMass": 0, "KetjuUseStarStarSoftening": 0,
              "KetjuPNTerms": "all", "KetjuEnableBHMergerKicks": 0, "KetjuIntegrationTolerance": 1.0e-8}
    rc, text, out = run(name, exe, params, nranks=1, base=join(REPO, "test", "fewbody_merger", "fewbody_merger.params"), expect_ok=False)
    with h5py.File(sorted(glob(join(out, "snapshot_*.hdf5")))[-1], "r") as f:
        m = f["PartType5/Masses"][:]
    print(f"{name}: exit {rc}, reached TimeMax {'Simulation ends.' in text}, MSTAR mergers {text.count('KETJU BH MERGER')}, last sink masses {m}")
    assert rc == 0 and "Simulation ends." in text, text[-2000:]
    assert text.count("KETJU BH MERGER") == 1 and len(m) == 1 and abs(m[0] / 20.0 - 1) <= 1e-6
