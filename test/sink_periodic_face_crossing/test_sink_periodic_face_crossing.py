"""sink_periodic_face_crossing: an accreting sink that drifts through a face of a periodic box, with periodic gravity.

A periodic box is translation invariant, so the collapse must not care where the faces are. The same drifting
shu1977 collapse is run twice, once placed so that the sink crosses the x = BoxSize face at t = 0.008 and once
moved by half a box length so that nothing reaches a face, and the two sink masses are compared.
"""
import os
import shutil
import sys
from glob import glob
from pathlib import Path

import h5py
import numpy as np

from gizmo.test import build_gizmo_for_test, default_mpi_ranks, default_omp_threads, parse_params, run_test

TEST_NAME = "sink_periodic_face_crossing"
TEST_DIR = Path(__file__).parent
T_CROSS = 0.008  # when the sink of the "cross" run reaches the face (make_sink_periodic_face_crossing_ics.py)
# Final sink mass, cross / shift. Before the crossing the two runs differ by up to 1.1% at a snapshot (cells are
# accreted whole, at different steps); a run whose tree misplaces the sink after the crossing ends 5 to 7% low.
MAX_MASS_DIFFERENCE = 0.025


def sink_history(output_dir):
    """Time, number of sinks and total sink mass at each snapshot."""
    rows = []
    for snap in sorted(glob(f"{output_dir}/snapshot_*.hdf5")):
        with h5py.File(snap, "r") as F:
            m = F["PartType5/Masses"][:] if "PartType5" in F else np.zeros(0)
            rows.append((float(F["Header"].attrs["Time"]), len(m), float(m.sum())))
    return np.array(rows)


def test_sink_periodic_face_crossing():
    sys.path.insert(0, str(TEST_DIR))
    from make_sink_periodic_face_crossing_ics import make_ics

    make_ics(str(TEST_DIR))
    ranks, threads = default_mpi_ranks(max_ranks=8), default_omp_threads()
    build_gizmo_for_test(TEST_NAME, threads)
    time_max = float(parse_params(str(TEST_DIR / f"{TEST_NAME}.params"))["TimeMax"])
    cwd = os.getcwd()
    os.chdir(TEST_DIR)
    try:
        for tag in ("cross", "shift"):
            shutil.rmtree(f"output_{tag}", ignore_errors=True)
            run_test(TEST_NAME, ranks, threads,
                     param_overrides={"InitCondFile": f"{TEST_NAME}_ics_{tag}", "OutputDir": f"output_{tag}"})
    finally:
        os.chdir(cwd)

    cross, shift = sink_history(TEST_DIR / "output_cross"), sink_history(TEST_DIR / "output_shift")
    assert len(cross) == len(shift) and len(cross) > 5
    for name, h in (("cross", cross), ("shift", shift)):
        assert abs(h[-1, 0] - time_max) < 1e-6 * time_max, f"{name} run stopped at t = {h[-1, 0]}"
        assert h[-1, 1] == 1, f"{name} run ended with {int(h[-1, 1])} sinks, expected 1"

    both = (cross[:, 2] > 0) & (shift[:, 2] > 0)
    ratio = cross[both, 2] / shift[both, 2]
    for t, r in zip(cross[both, 0], ratio):
        print(f"t = {t:.3f}{' (after the crossing)' if t > T_CROSS else ''}: sink mass cross / shift = {r:.4f}")
    assert abs(ratio[-1] - 1) < MAX_MASS_DIFFERENCE, (
        f"the sink that crossed the face ended with {ratio[-1]:.4f} of the mass of the one that did not "
        f"({cross[-1, 2]:.5f} vs {shift[-1, 2]:.5f} Msun); a periodic box must not depend on where its faces are"
    )
