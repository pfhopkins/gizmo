"""SUBFIND_HBT inside a run: on the fly at snapshots, between snapshots, across restarts, and as a snapshot run.

A halo of 2000 particles and a satellite of 300 falling into it (make_hbt_onthefly_ics.py), 7 snapshots to t = 0.6, 4 ranks.
One continuous run (A) is the reference; the other runs must reproduce its catalogues:

- on the fly: every snapshot has a catalogue; the first one seeds (two groups, one subhalo each); after the satellite has
  entered the halo's group, that group has two subhaloes and the satellite's subhalo holds mostly satellite particles
  (history from the previous catalogue: without history a group is one subhalo); link files are written.
- restart from restart files (the run is stopped after its first step through the stop file and restarted): catalogues
  001-006 track as in A (same groups, subhaloes, previous catalogue and previous subhalo numbers, link files written), and a
  snapshot run of the restarted run's own snapshot n with its own catalogue n-1 reproduces its catalogue and cluster catalogue
  n bitwise (n = 2..6). On gku a resumed run builds a fresh tree, so it is another trajectory (Phil, pfhopkins/gizmo#197:
  bit-exact restarts are not a goal): subhalo lengths and masses and the clusters against A are reported, not compared.
- snapshot run (RestartFlag 3) on A's snapshot 006 with A's catalogue 005: identical to the catalogue written on the fly,
  on 1, 2 and 4 ranks (history, ranks and ties do not depend on the path or on the rank count).
- snapshot restart (RestartFlag 2 from A's snapshot 003 with A's catalogue 003): the next catalogue finds 003 as its
  previous catalogue and gives the same subhaloes with the same previous numbers as A's 004, and a snapshot run of the
  restarted run's own output reproduces its catalogue and cluster catalogue bitwise; lengths and clusters against A are
  reported (a restart is another trajectory).
- own cadence (TimeBetOnTheFlySubfind 0.05): catalogue-only outputs groups_1000.. between the snapshots (none where a
  snapshot falls on the scheduled time); every catalogue's previous catalogue is the latest earlier one of either series."""

import glob
import os
import shutil
import subprocess
import sys

import h5py
import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, mpi_launch_command

TEST_NAME = "hbt_onthefly"
TEST_DIR = os.path.abspath(f"test/{TEST_NAME}")
SKIP_ATTRS = ()


def _params(tag, **over):
    """parameter file <tag>.params with overrides; returns its name"""
    lines = []; left = dict(over)
    for line in open(f"{TEST_DIR}/{TEST_NAME}.params"):
        key = line.split("%")[0].split()
        lines.append(f"{key[0]}    {left.pop(key[0])}\n" if key and key[0] in left else line)
    lines += [f"{k}    {v}\n" for k, v in left.items()]
    open(f"{TEST_DIR}/{tag}.params", "w").writelines(lines)
    return f"{tag}.params"


def _gizmo(tag, nranks, *args, **over):
    par = _params(tag, **over)
    with open(f"{TEST_DIR}/{tag}_{'_'.join(args) or '0'}.out", "w") as out:
        p = subprocess.run(mpi_launch_command(nranks, 1) + ["./GIZMO", par] + list(args), cwd=TEST_DIR, stdout=out, stderr=subprocess.STDOUT, env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert p.returncode == 0, f"GIZMO {tag} {args} exited {p.returncode}: see {out.name}"


def _items(fname, skip=()):
    out = {}
    with h5py.File(fname, "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                out["D:" + name] = obj[...]
            for k, v in obj.attrs.items():
                if k not in skip:
                    out["A:" + name + "@" + k] = np.asarray(v)
        f.visititems(visit)
    return out


def _same(fa, fb, skip=()):
    """names of the datasets and attributes that differ (bitwise) between two files"""
    a, b = _items(fa, skip), _items(fb, skip)
    return sorted(k for k in set(a) | set(b) if k not in a or k not in b or a[k].shape != b[k].shape or a[k].tobytes() != b[k].tobytes())


def _cat(outdir, n):
    return f"{TEST_DIR}/{outdir}/groups_{n:03d}/fof_subhalo_tab_{n:03d}.hdf5"


def _sc(outdir, n, kind="tab"):
    """cluster catalogue (kind tab) or cluster link file (desc: next to the previous catalogue, prog: next to the current one)"""
    return f"{TEST_DIR}/{outdir}/groups_{n:03d}/subcluster_{kind}_{n:03d}.hdf5"


def _same_all(ra, rb, n, prev):
    """halo and cluster catalogues n and their link files to prev (None: no links) identical between two output directories"""
    files = [(_cat(ra, n), _cat(rb, n)), (_sc(ra, n), _sc(rb, n))]
    if prev is not None:
        for kind, m in (("prog", n), ("desc", prev)):
            files += [(f"{TEST_DIR}/{ra}/groups_{m:03d}/subhalo_{kind}_{m:03d}.hdf5", f"{TEST_DIR}/{rb}/groups_{m:03d}/subhalo_{kind}_{m:03d}.hdf5"), (_sc(ra, m, kind), _sc(rb, m, kind))]
    return {os.path.basename(b): d for a, b in files for d in [_same(a, b)] if d}


def _self_reproduced(d, n, prev, tag):
    """snapshot run (RestartFlag 3) of d's own snapshot n with d's catalogue prev: names of what differs from d's on-the-fly
    halo and cluster catalogues n (empty: bitwise)"""
    pp = f"{d}_pp{n}"; os.makedirs(f"{TEST_DIR}/{pp}/groups_{prev:03d}")
    shutil.copy(f"{TEST_DIR}/{d}/snapshot_{n:03d}.hdf5", f"{TEST_DIR}/{pp}/")
    for f_ in (_cat(d, prev), _sc(d, prev)):
        shutil.copy(f_, f"{TEST_DIR}/{pp}/groups_{prev:03d}/")
    _gizmo(tag, 4, "3", str(n), OutputDir=pp)
    return {os.path.basename(b): x for a, b in ((_cat(d, n), _cat(pp, n)), (_sc(d, n), _sc(pp, n))) for x in [_same(a, b)] if x}


@pytest.fixture(scope="module")
def reference():
    if os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        pytest.skip("builds and runs GIZMO")
    subprocess.run([sys.executable, "make_hbt_onthefly_ics.py"], cwd=TEST_DIR, check=True)
    for d in glob.glob(f"{TEST_DIR}/out_*"):
        shutil.rmtree(d)
    build_gizmo_for_test(TEST_NAME)
    _gizmo("a", 4, OutputDir="out_a")
    return "out_a"


def test_on_the_fly(reference):
    cats = [_cat(reference, n) for n in range(7)]
    assert all(os.path.exists(c) for c in cats), "a snapshot has no catalogue"
    with h5py.File(cats[0], "r") as f:
        assert f["Header"].attrs["Ngroups_Total"] == 2 and f["Header"].attrs["Nsubhalos_Total"] == 2 and f["Header"].attrs["PreviousCatalogueNumber"] == -1
    merged = None
    for n in range(1, 7):
        with h5py.File(cats[n], "r") as f:
            assert f["Header"].attrs["PreviousCatalogueNumber"] == n - 1 and f["Header"].attrs["FailedUnbindings"] == 0
            ns = f["Group/GroupNsubs"][...]; g = int(np.argmax(f["Group/GroupLen"][...]))
            if merged is None and f["Header"].attrs["Ngroups_Total"] == 1 and ns[g] >= 2:
                merged = n; first = int(f["Group/GroupFirstSub"][g]); off = f["Subhalo/SubhaloOffsetType"][first + 1, 1]; ln = f["Subhalo/SubhaloLenType"][first + 1, 1]
                ids = f["IDs/PartType1/ParticleIDs"][off:off + ln]; sat = int((ids > 2000).sum())
                print(f"catalogue {n}: one group, {ns[g]} subhaloes; the second holds {ln} particles, {sat} of the satellite")
                assert ln >= 100 and sat >= 0.9 * ln, "the second subhalo is not the satellite"
        for which, m in (("desc", n - 1), ("prog", n)):
            assert os.path.exists(f"{TEST_DIR}/{reference}/groups_{m:03d}/subhalo_{which}_{m:03d}.hdf5"), f"no {which} file for {m}"
    assert merged is not None, "the satellite never became a second subhalo of the halo's group"
    # SUBCLUSTER on the fly: both planted clusters at the first output (>= 80% of their stars), a cluster catalogue at every output,
    # cluster link files for every pair, every planted cluster still found (with a progenitor) at the last output
    with h5py.File(_sc(reference, 0), "r") as f:
        ln = sorted(f["Cluster/ClusterLen"][...].tolist(), reverse=True); print("clusters at 000:", ln)
        assert len(ln) == 2 and ln[0] >= 48 and ln[1] >= 32, f"planted clusters not found at the first output: {ln}"
    for n in range(1, 7):
        assert os.path.exists(_sc(reference, n)) and os.path.exists(_sc(reference, n, "prog")) and os.path.exists(_sc(reference, n - 1, "desc")), f"cluster files missing at {n}"
    with h5py.File(_sc(reference, 6), "r") as f:
        print("clusters at 006:", f["Cluster/ClusterLen"][...].tolist(), "previous", f["Cluster/ClusterPrevNr"][...].tolist())
        assert f["Cluster/ClusterLen"].shape[0] >= 1 and (f["Cluster/ClusterPrevNr"][...] >= 0).all(), "a cluster at the last output has no progenitor"
    index = open(f"{TEST_DIR}/{reference}/hbt_catalogues.txt").read().split()
    assert [int(x) for x in index[0::2]] == list(range(7))


def test_restart_files(reference):
    os.makedirs(f"{TEST_DIR}/out_b"); open(f"{TEST_DIR}/out_b/stop", "w").close()   # stops after the first step and writes restart files (TimeMax unchanged: the same time grid)
    _gizmo("b", 4, OutputDir="out_b")
    assert not os.path.exists(f"{TEST_DIR}/out_b/snapshot_001.hdf5") and glob.glob(f"{TEST_DIR}/out_b/restartfiles/*"), "the run did not stop at the stop file"
    _gizmo("b", 4, "1", OutputDir="out_b")
    # a resumed run builds a fresh tree (Phil #197: bit-exact restarts are not a goal), so b is another trajectory: tracking is
    # compared with A, the finder is checked on b's own state, lengths and clusters against A are reported (STL-525, GKS-252)
    for n in range(1, 7):
        with h5py.File(_cat("out_b", n), "r") as f, h5py.File(_cat(reference, n), "r") as r:
            for k in ("Ngroups_Total", "Nsubhalos_Total", "PreviousCatalogueNumber"):
                assert f["Header"].attrs[k] == r["Header"].attrs[k], f"catalogue {n} after the restart: {k} {f['Header'].attrs[k]} vs {r['Header'].attrs[k]}"
            assert np.array_equal(f["Subhalo/SubhaloNrPrev"][...], r["Subhalo/SubhaloNrPrev"][...]), f"catalogue {n}: previous subhalo numbers differ"
            dl = np.abs(f["Subhalo/SubhaloLen"][...] / r["Subhalo/SubhaloLen"][...] - 1); dm = np.abs(f["Subhalo/SubhaloMass"][...] / r["Subhalo/SubhaloMass"][...] - 1)
            print(f"catalogue {n} after the restart (reported): max relative deviation of subhalo length {dl.max():.2e}, mass {dm.max():.2e} from A")
        for kind, m in (("prog", n), ("desc", n - 1)):
            assert os.path.exists(f"{TEST_DIR}/out_b/groups_{m:03d}/subhalo_{kind}_{m:03d}.hdf5"), f"no {kind} file for {m} after the restart"
        with h5py.File(_sc("out_b", n), "r") as f, h5py.File(_sc(reference, n), "r") as r:
            print(f"clusters {n} after the restart (reported):", f["Cluster/ClusterLen"][...].tolist(), "A:", r["Cluster/ClusterLen"][...].tolist())
        if n >= 2:
            diff = _self_reproduced("out_b", n, n - 1, f"bpp{n}")
            assert not diff, f"snapshot run of the restarted run's snapshot {n} differs from its on-the-fly files: {diff}"


@pytest.mark.parametrize("nranks", [1, 2, 4])
def test_snapshot_run(reference, nranks):
    out = f"out_c{nranks}"; os.makedirs(f"{TEST_DIR}/{out}/groups_005")
    shutil.copy(f"{TEST_DIR}/{reference}/snapshot_006.hdf5", f"{TEST_DIR}/{out}/"); shutil.copy(_cat(reference, 5), f"{TEST_DIR}/{out}/groups_005/")
    shutil.copy(_sc(reference, 5), f"{TEST_DIR}/{out}/groups_005/")
    _gizmo(f"c{nranks}", nranks, "3", "6", OutputDir=out)
    with h5py.File(_cat(out, 6), "r") as f:
        assert f["Header"].attrs["PreviousCatalogueNumber"] == 5
    with h5py.File(_sc(out, 6), "r") as f:
        assert f["Header"].attrs["PreviousCatalogue"] in (b"subcluster_tab_005.hdf5", "subcluster_tab_005.hdf5"), "the snapshot run's clusters did not use catalogue 005"
    # post-processing = on the fly at the same state: halo and cluster catalogues and all four link files identical (Uli 2026-11-26)
    diff = _same_all(reference, out, 6, 5)
    assert not diff, f"snapshot run on {nranks} ranks differs from the on-the-fly files: {diff}"


def test_snapshot_restart(reference):
    out = "out_d"; os.makedirs(f"{TEST_DIR}/{out}/groups_003")
    shutil.copy(f"{TEST_DIR}/{reference}/snapshot_003.hdf5", f"{TEST_DIR}/{out}/"); shutil.copy(_cat(reference, 3), f"{TEST_DIR}/{out}/groups_003/")
    shutil.copy(_sc(reference, 3), f"{TEST_DIR}/{out}/groups_003/")
    open(f"{TEST_DIR}/{out}/hbt_catalogues.txt", "w").write(open(f"{TEST_DIR}/{reference}/hbt_catalogues.txt").read())
    _gizmo("d", 4, "2", OutputDir=out, InitCondFile=f"{out}/snapshot_003")
    new = [c for c in sorted(glob.glob(f"{TEST_DIR}/{out}/groups_*/fof_subhalo_tab_*.hdf5")) if abs(h5py.File(c, "r")["Header"].attrs["Time"] - 0.4) < 1e-6]
    assert len(new) == 1, f"no catalogue at t = 0.4 after the snapshot restart: {sorted(glob.glob(f'{TEST_DIR}/{out}/groups_*'))}"
    with h5py.File(new[0], "r") as f, h5py.File(_cat(reference, 4), "r") as r:
        print("catalogue after the snapshot restart:", new[0], "previous", f["Header"].attrs["PreviousCatalogueNumber"], "subhaloes", f["Header"].attrs["Nsubhalos_Total"], "lengths", f["Subhalo/SubhaloLen"][...].tolist(), "reference", r["Subhalo/SubhaloLen"][...].tolist())
        assert f["Header"].attrs["PreviousCatalogueNumber"] == 3 and f["Header"].attrs["MembersWithPreviousSubhalo"] > 0
        assert f["Header"].attrs["Nsubhalos_Total"] == r["Header"].attrs["Nsubhalos_Total"] and np.array_equal(f["Subhalo/SubhaloNrPrev"][...], r["Subhalo/SubhaloNrPrev"][...])
    # a snapshot restart is another trajectory (STL-525: positions 0.2, velocities 15% apart at t = 0.4), so lengths and clusters
    # against A are reported; the finder must reproduce its own catalogues from the restarted run's output (GKS-252)
    sc = new[0].replace("fof_subhalo_tab_", "subcluster_tab_")
    with h5py.File(sc, "r") as f, h5py.File(_sc(reference, 4), "r") as r:
        print("clusters after the snapshot restart (reported):", f["Cluster/ClusterLen"][...].tolist(), f["Cluster/ClusterPrevNr"][...].tolist(), "on the fly:", r["Cluster/ClusterLen"][...].tolist(), r["Cluster/ClusterPrevNr"][...].tolist())
    n4 = int(os.path.basename(new[0]).split("_")[-1].split(".")[0])
    diff = _self_reproduced(out, n4, 3, "dpp")
    assert not diff, f"snapshot run of the restarted run's output {n4} differs from its on-the-fly files: {diff}"


def test_own_cadence(reference):
    _gizmo("e", 4, OutputDir="out_e", TimeBetOnTheFlySubfind=0.05)
    rows = []
    for c in glob.glob(f"{TEST_DIR}/out_e/groups_*/fof_subhalo_tab_*.hdf5"):
        with h5py.File(c, "r") as f:
            rows.append((float(f["Header"].attrs["Time"]), int(os.path.basename(c).split("_")[-1].split(".")[0]), int(f["Header"].attrs["PreviousCatalogueNumber"])))
    rows.sort(); print("time, number, previous:", rows)
    snaps = [r for r in rows if r[1] < 1000]; extra = [r for r in rows if r[1] >= 1000]
    assert [r[1] for r in snaps] == list(range(7)) and len(extra) >= 5, "catalogues at the snapshots or between them are missing"
    assert [r[1] for r in extra] == list(range(1000, 1000 + len(extra))), "catalogue-only outputs are not numbered from 1000 in time order"
    assert all(rows[i][2] == rows[i - 1][1] and rows[i][0] > rows[i - 1][0] for i in range(1, len(rows))), "a catalogue's previous catalogue is not the latest earlier one"
    assert any(a[1] >= 1000 and b[1] < 1000 for a, b in zip(rows, rows[1:])) and any(a[1] < 1000 and b[1] >= 1000 for a, b in zip(rows, rows[1:]))
    assert not glob.glob(f"{TEST_DIR}/out_e/snapshot_1*.hdf5"), "a catalogue-only output wrote a snapshot"
    for prev, cur in zip(rows, rows[1:]):
        assert os.path.exists(f"{TEST_DIR}/out_e/groups_{cur[1]:03d}/subhalo_prog_{cur[1]:03d}.hdf5") and os.path.exists(f"{TEST_DIR}/out_e/groups_{prev[1]:03d}/subhalo_desc_{prev[1]:03d}.hdf5")
        assert os.path.exists(_sc("out_e", cur[1])) and os.path.exists(_sc("out_e", cur[1], "prog")) and os.path.exists(_sc("out_e", prev[1], "desc")), f"cluster files missing at {cur[1]}"
        with h5py.File(_sc("out_e", cur[1]), "r") as f:
            pc = f["Header"].attrs["PreviousCatalogue"]; pc = pc.decode() if isinstance(pc, bytes) else str(pc)
            assert pc == f"subcluster_tab_{prev[1]:03d}.hdf5", f"cluster catalogue {cur[1]}: previous {pc}, expected {prev[1]}"
    # no catalogue-only output at a time where a snapshot's catalogue was written (README promise)
    st = [r[0] for r in snaps]
    assert not any(abs(r[0] - t) < 1e-9 for r in extra for t in st), "a catalogue-only output at a snapshot time"
    idx = open(f"{TEST_DIR}/out_e/hbt_catalogues.txt").read().split()
    assert sorted(set(int(x) for x in idx[0::2])) == sorted(r[1] for r in rows), "hbt_catalogues.txt does not list exactly the catalogues on disk"
