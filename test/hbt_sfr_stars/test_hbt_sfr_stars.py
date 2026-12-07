"""Finders on the fly and in a snapshot run agree exactly on a Stella run with stars (D36, D37; STL-504, STL-509).

A dense star-forming Stella box (default Stella physics, single-star IMF, adaptive gas softening), with
FOF + SUBFIND_HBT + SUBCLUSTER + SUBCLOUD at every snapshot, double-precision ICs and snapshots, 4 ranks, 5 snapshots.
Then a snapshot run (RestartFlag 3) of snapshot 004 with the run's catalogues of 003 (and hbt_catalogues.txt up to 003) in place. Bars:
- the run forms stars and the last catalogue holds some (GroupSFRStars > 0 for at least one window), else the test is empty;
- fof_subhalo_tab_004, subcluster_tab_004 and subcloud_tab_004 of the snapshot run are identical (every dataset and attribute,
  bitwise) to the on-the-fly files, except Group/GroupSFR (the upstream instantaneous gas SFR: a snapshot run has no gas SFR,
  read_ic.cc does not read StarFormationRate; left as it is, D37);
- GroupSFRStars / SubhaloSFRStars / ClusterSFRStars: w x SFR_w does not decrease with the window w (1, 5, 10, 20, 40 Myr)."""

import os
import shutil
import subprocess
import sys
from os.path import abspath, dirname, join

import h5py
import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, get_stellar_evolution_tables, mpi_launch_command

TEST_NAME = "hbt_sfr_stars"
TEST_DIR = dirname(abspath(__file__))
REPO = abspath(join(TEST_DIR, "..", ".."))
sys.path.insert(0, TEST_DIR)
from make_hbt_sfr_stars_ics import make_hbt_sfr_stars_ics  # noqa: E402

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
        r = subprocess.run(mpi_launch_command(4, 1) + [join(TEST_DIR, "GIZMO"), f"{TEST_NAME}.params"] + args, stdout=out, stderr=subprocess.STDOUT, cwd=rundir, env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert r.returncode == 0, f"GIZMO {args} exited {r.returncode}, see {join(rundir, log)}"


@pytest.fixture(scope="module")
def runs():
    if os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        pytest.skip("builds and runs GIZMO")
    st_file = get_stellar_evolution_tables()["StellarTablesFile"]
    st_dir = dirname(st_file)
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        build_gizmo_for_test(TEST_NAME)
    finally:
        os.chdir(cwd)
    a, c = join(TEST_DIR, "run_a"), join(TEST_DIR, "run_c")
    params_txt = (open(join(TEST_DIR, f"{TEST_NAME}.params")).read()
                  .replace("StellarTablesFile               SET_BY_TEST", f"StellarTablesFile               {st_file}")
                  .replace("SGChemTablesPath                SET_BY_TEST", f"SGChemTablesPath                {st_dir}"))
    for d in (a, c):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(join(d, "output"))
        with open(join(d, f"{TEST_NAME}.params"), "w") as pf:
            pf.write(params_txt)
    make_hbt_sfr_stars_ics(join(a, f"{TEST_NAME}_ics.hdf5"))
    _gizmo(a, [], "run_a.log")
    os.makedirs(join(c, "output", "groups_003"))
    shutil.copy(join(a, "output", "snapshot_004.hdf5"), join(c, "output"))
    for fn in ("fof_subhalo_tab_003.hdf5", "subcluster_tab_003.hdf5", "subcloud_tab_003.hdf5"):
        if os.path.exists(join(a, "output", "groups_003", fn)):
            shutil.copy(join(a, "output", "groups_003", fn), join(c, "output", "groups_003"))
    idx_a = join(a, "output", "hbt_catalogues.txt")
    if os.path.exists(idx_a):
        with open(idx_a) as f_in, open(join(c, "output", "hbt_catalogues.txt"), "w") as f_out:
            for line in f_in:
                if line.split() and int(line.split()[0]) <= 3:
                    f_out.write(line)
    _gizmo(c, ["3", "4"], "run_c.log")
    return a, c


def test_stars_present(runs):
    a, _ = runs
    with h5py.File(join(a, "output", "groups_004", "fof_subhalo_tab_004.hdf5"), "r") as f:
        s = f["Group/GroupSFRStars"][...]
        print("GroupSFRStars at 004:", s.tolist()[:4], "groups", s.shape[0])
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
    for name, ds in (("fof_subhalo_tab_004.hdf5", "Group/GroupSFRStars"),
                     ("fof_subhalo_tab_004.hdf5", "Subhalo/SubhaloSFRStars"),
                     ("subcluster_tab_004.hdf5", "Cluster/ClusterSFRStars")):
        with h5py.File(join(a, "output", "groups_004", name), "r") as f:
            if ds not in f:
                assert ds.startswith("Cluster") and "Cluster" not in f, f"{ds} missing"
                continue
            m = f[ds][...] * WIN[None, :]
            assert np.all(np.diff(m, axis=1) >= -1e-12 * np.abs(m[:, 1:])), f"{ds}: birth mass in a longer window is smaller"


def test_subcloud_cadence_chaining(runs):
    """With TimeBetOnTheFlySubfind 5e-6 (< TimeBetSnapshot 1e-5), SUBFIND_HBT, SUBCLUSTER and SUBCLOUD all chain
    snapshot catalogues through intermediate 1000+ cadence catalogues via hbt_catalogues.txt."""
    a, _ = runs
    cad = join(TEST_DIR, "run_cad")
    shutil.rmtree(cad, ignore_errors=True)
    os.makedirs(join(cad, "output"))
    shutil.copy(join(a, f"{TEST_NAME}_ics.hdf5"), join(cad, f"{TEST_NAME}_ics.hdf5"))
    params_cad = open(join(a, f"{TEST_NAME}.params")).read().replace("TimeBetOnTheFlySubfind          0", "TimeBetOnTheFlySubfind          5.0e-6")
    with open(join(cad, f"{TEST_NAME}.params"), "w") as pf:
        pf.write(params_cad)
    _gizmo(cad, [], "run_cad.log")
    entries = []
    with open(join(cad, "output", "hbt_catalogues.txt")) as f_idx:
        for line in f_idx:
            if line.split():
                entries.append((int(line.split()[0]), float(line.split()[1])))
    assert any(num >= 1000 for num, _ in entries), f"expected >= 1000 cadence catalogues in hbt_catalogues.txt: {entries}"
    for i in range(1, len(entries)):
        num, _ = entries[i]
        prev_num, _ = entries[i - 1]
        for stem in ("fof_subhalo_tab", "subcluster_tab", "subcloud_tab"):
            fn = f"{stem}_{num:03d}.hdf5"
            path = join(cad, "output", f"groups_{num:03d}", fn)
            assert os.path.exists(path), f"missing {path}"
            with h5py.File(path, "r") as hf:
                attrs = hf["Header"].attrs
                if stem == "fof_subhalo_tab":
                    assert int(attrs["PreviousCatalogueNumber"]) == prev_num, f"{fn}: {attrs['PreviousCatalogueNumber']} != {prev_num}"
                else:
                    raw = attrs["PreviousCatalogue"]
                    got_prev = raw.decode() if isinstance(raw, (bytes, np.bytes_)) else str(raw)
                    assert got_prev == f"{stem}_{prev_num:03d}.hdf5", f"{fn}: PreviousCatalogue {got_prev!r} != {stem}_{prev_num:03d}.hdf5"
