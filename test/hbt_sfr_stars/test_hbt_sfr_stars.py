"""Finders on the fly and in a snapshot run agree exactly on a Stella run with stars (D36, D37; STL-504, STL-509).

The dense star-forming box of test/stella_dense_sf (default Stella physics, single-star IMF, adaptive gas softening), with
FOF + SUBFIND_HBT + SUBCLUSTER + SUBCLOUD at every snapshot, double-precision ICs and snapshots, 4 ranks, 5 snapshots.
Then a snapshot run (RestartFlag 3) of snapshot 004 with the run's catalogues of 003 in place. Bars:
- the run forms stars and the last catalogue holds some (GroupSFRStars > 0 for at least one window), else the test is empty;
- fof_subhalo_tab_004, subcluster_tab_004 and subcloud_tab_004 of the snapshot run are identical (every dataset and attribute,
  bitwise) to the on-the-fly files, except Group/GroupSFR (the upstream instantaneous gas SFR: a snapshot run has no gas SFR,
  read_ic.cc does not read StarFormationRate; left as it is, D37);
- GroupSFRStars / SubhaloSFRStars / ClusterSFRStars: w x SFR_w does not decrease with the window w (1, 5, 10, 20, 40 Myr)."""

import os
import shutil
import subprocess
import sys
from os.path import join

import h5py
import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, mpi_launch_command

TEST_NAME = "hbt_sfr_stars"
REPO = os.path.abspath(".")
TEST_DIR = join(REPO, "test", TEST_NAME)
sys.path.insert(0, join(REPO, "test", "stella_dense_sf"))
from make_stella_dense_sf_ics import make_stella_dense_sf_ics  # noqa: E402

WIN = np.array([1., 5., 10., 20., 40.])


def _items(fname):
    out = {}
    with h5py.File(fname, "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                out["D:" + name] = obj[...]
            for k, v in obj.attrs.items():
                out["A:" + name + "@" + k] = np.asarray(v)
        f.visititems(visit)
    return out


def _diff(fa, fb, skip=()):
    a, b = _items(fa), _items(fb)
    return sorted(k for k in set(a) | set(b) if k not in skip and (k not in a or k not in b or a[k].shape != b[k].shape or a[k].tobytes() != b[k].tobytes()))


def _gizmo(rundir, args, log):
    with open(join(rundir, log), "w") as out:
        r = subprocess.run(mpi_launch_command(4) + [join(TEST_DIR, "GIZMO"), f"{TEST_NAME}.params"] + args, stdout=out, stderr=subprocess.STDOUT, cwd=rundir)
    assert r.returncode == 0, f"GIZMO {args} exited {r.returncode}, see {join(rundir, log)}"


@pytest.fixture(scope="module")
def runs():
    if os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        pytest.skip("builds and runs GIZMO")
    build_gizmo_for_test(TEST_NAME)
    a, c = join(TEST_DIR, "run_a"), join(TEST_DIR, "run_c")
    for d in (a, c):
        shutil.rmtree(d, ignore_errors=True); os.makedirs(join(d, "output"))
        os.symlink(REPO, join(d, "gizmo")); shutil.copy(join(TEST_DIR, f"{TEST_NAME}.params"), d)
    ic = join(a, f"{TEST_NAME}_ics.hdf5"); make_stella_dense_sf_ics(ic)
    with h5py.File(ic, "r+") as f:   # double-precision ICs: the build reads double (its snapshots are double)
        for g in [k for k in f if k.startswith("PartType")]:
            for k in list(f[g]):
                if f[g][k].dtype == np.float32:
                    v = f[g][k][...].astype(np.float64); del f[g][k]; f[g][k] = v
        f["Header"].attrs["Flag_DoublePrecision"] = 1
    _gizmo(a, [], "run_a.log")
    os.makedirs(join(c, "output", "groups_003"))
    shutil.copy(join(a, "output", "snapshot_004.hdf5"), join(c, "output"))
    for f in ("fof_subhalo_tab_003.hdf5", "subcluster_tab_003.hdf5", "subcloud_tab_003.hdf5"):
        if os.path.exists(join(a, "output", "groups_003", f)):
            shutil.copy(join(a, "output", "groups_003", f), join(c, "output", "groups_003"))
    _gizmo(c, ["3", "4"], "run_c.log")
    return a, c


def test_stars_present(runs):
    a, _ = runs
    with h5py.File(join(a, "output", "groups_004", "fof_subhalo_tab_004.hdf5"), "r") as f:
        s = f["Group/GroupSFRStars"][...]; print("GroupSFRStars at 004:", s.tolist()[:4], "groups", s.shape[0])
        assert s.shape[0] >= 1 and s.shape[1] == 5 and np.any(s > 0), "no star in any group: the test is empty"


@pytest.mark.parametrize("name", ["fof_subhalo_tab_004.hdf5", "subcluster_tab_004.hdf5", "subcloud_tab_004.hdf5"])
def test_snapshot_run_equals_on_the_fly(runs, name):
    a, c = runs
    fa, fc = join(a, "output", "groups_004", name), join(c, "output", "groups_004", name)
    assert os.path.exists(fa) and os.path.exists(fc), f"{name} missing"
    d = _diff(fa, fc, skip=("D:Group/GroupSFR",))
    assert not d, f"{name}: snapshot run differs from the on-the-fly file in {d[:8]}"


def test_window_sums_nondecreasing(runs):
    a, _ = runs
    for name, ds in (("fof_subhalo_tab_004.hdf5", "Group/GroupSFRStars"), ("fof_subhalo_tab_004.hdf5", "Subhalo/SubhaloSFRStars"), ("subcluster_tab_004.hdf5", "Cluster/ClusterSFRStars")):
        with h5py.File(join(a, "output", "groups_004", name), "r") as f:
            if ds not in f:
                assert ds.startswith("Cluster") and "Cluster" not in f, f"{ds} missing"
                continue
            m = f[ds][...] * WIN[None, :]
            assert np.all(np.diff(m, axis=1) >= -1e-12 * np.abs(m[:, 1:])), f"{ds}: birth mass in a longer window is smaller"
