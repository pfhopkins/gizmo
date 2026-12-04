"""A spawned cell next to a periodic face may merge into ambient gas across the face.

The cell sits 0.002 pc inside the x = 0 face and drifts slowly towards it, in a static lattice. Every neighbour on its own
side is ahead of it in x, so it is receding from all of them; the neighbours it approaches are across the face. The
merge rule for spawned cells refuses a target the cell is receding from, so the merge can only happen if the radial
velocity is taken with the periodic (nearest-image) separation, as the neighbour search itself does.
"""

import glob
import os
import sys

import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gizmo.test import build_and_run_test
from make_spawn_merge_periodic_face_ics import make_ics

TEST_NAME = "spawn_merge_periodic_face"
TEST_DIR = f"test/{TEST_NAME}"


def test_spawn_merge_periodic_face():
    spawned_id = make_ics(f"{TEST_DIR}/{TEST_NAME}_ics.hdf5")
    build_and_run_test(TEST_NAME)
    snaps = sorted(glob.glob(f"{TEST_DIR}/output/snapshot_*.hdf5"))
    assert len(snaps) >= 2, "the run wrote no snapshot after the start"
    with h5py.File(snaps[0], "r") as f:
        assert (f["PartType0/ParticleIDs"][:] == spawned_id).sum() == 1, "the spawned cell is missing from the ICs"
    with h5py.File(snaps[-1], "r") as f:
        left = (f["PartType0/ParticleIDs"][:] == spawned_id).sum()
        t = f["Header"].attrs["Time"]
    assert left == 0, (f"the spawned cell was not merged by t = {t}: its only approaching neighbours are across the "
                       "periodic face, so the approach test must use the nearest-image separation")
