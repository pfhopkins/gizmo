"""subfind_hbt: the history-based subhalo finder (SUBFIND_HBT) in a small cosmological dark-matter box.

A 40^3-particle LCDM box (make_subfind_hbt_ics.py) runs from z = 49 to z = 0 with FOF and SUBFIND_HBT on the fly at
8 snapshots (a = 0.25 ... 1). Checks:

- on the fly: every snapshot has a catalogue whose previous catalogue is the one before (the first one is a seed), no
  unbinding failed, descendant and progenitor files link every pair of consecutive catalogues, and at z = 0 the most
  massive group holds several subhaloes, its main subhalo carries most of the group mass and its M_200c lies between 0.3
  and 1.2 of the FOF mass; at least 90% of the subhaloes of 100 or more members at the second-to-last catalogue have a
  descendant in the last one.
- post-processing: the finder run on the same snapshots (RestartFlag 3, one after the other, same rank count) gives the
  same groups and, within the snapshot-restart tolerance, the same subhaloes as the run did on the fly: same counts and
  previous-subhalo numbers, subhalo lengths and masses within 1%, the same descendant for every subhalo of 100 or more
  members. A comoving snapshot stores velocity / sqrt(a), so the velocities read back can differ from the run's at
  round-off; the finder must give the same structures, not necessarily the same bits (how many datasets agree bit for bit
  is printed).
- split particles: a restart (RestartFlag 2) from a snapshot with every 64th particle split (same ID, child number 1; half of
  those split again, child number 3, whose parent is absent from the previous catalogue) gives
  the next catalogue on the fly, and post-processing of that output reads the child numbers and agrees with it.
- restart from an earlier snapshot in a directory with catalogues of an abandoned later continuation: they leave the index
  and none of them becomes a previous catalogue.
- softening: in the run (Softening_Type1 26, PMGRID 64) the kernel radius 2.8 x 26 = 72.8 lies below the TreePM cap
  0.5 Asmth = 0.5 x 1.25 x 25000 / 64 = 244.14: every catalogue's SofteningMaxType of type 1 must be 72.8, on the fly and in
  post-processing; post-processing of the last snapshot with Softening_Type1 100 (2.8 x 100 = 280) must give the cap, 244.14
  (a snapshot run sets the split scale itself, which it skipped before).
- a backup left alone by an interrupted commit (the file itself missing) is taken as the current copy; the run succeeds.
- a failed index line (hbt_catalogues.txt made a directory): the post-processing run stops with an error, a catalogue file that
  was there before is unchanged, and no temporary or backup file is left.
- large groups (slow): post-processing on enough ranks that the largest group is shared by several tasks; its main subhalo's
  binding energies are recomputed by direct summation (all bound, the same most-bound member).
"""

import glob
import os
import shutil
import subprocess

import h5py
import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, default_mpi_ranks, default_omp_threads, mpi_launch_command, write_params_with_overrides

TEST_NAME = "subfind_hbt"
TEST_DIR = os.path.abspath(f"test/{TEST_NAME}")
NSNAP = 8
NGRID = 40   # particles per dimension: the largest z = 0 group then holds a subhalo of more than 2000 members (tree check)


def _cat(outdir, n, kind="fof_subhalo_tab"):
    return f"{TEST_DIR}/{outdir}/groups_{n:03d}/{kind}_{n:03d}.hdf5"


def _run(tag, nranks, nthreads, args, **over):
    par = os.path.basename(write_params_with_overrides(f"{TEST_DIR}/{TEST_NAME}.params", over))
    env = os.environ.copy()
    if nthreads > 0:
        env["OMP_NUM_THREADS"] = str(nthreads)
    log = f"{TEST_DIR}/test_{TEST_NAME}_{tag}.out"
    with open(log, "w") as out:
        p = subprocess.run(mpi_launch_command(nranks, nthreads) + ["./GIZMO", par] + list(args), cwd=TEST_DIR, env=env, stdout=out, stderr=subprocess.STDOUT, timeout=3600)
    assert p.returncode == 0, f"GIZMO {tag} {args} exited {p.returncode}: see {log}"
    return log


@pytest.fixture(scope="module", params=[(default_mpi_ranks(), 0), (default_mpi_ranks(), default_omp_threads())], ids=["mpi", "openmp"])
def runs(request):
    nranks, nthreads = request.param
    if os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        pytest.skip("builds and runs GIZMO")
    from make_subfind_hbt_ics import make_subfind_hbt_ics
    make_subfind_hbt_ics(f"{TEST_DIR}/{TEST_NAME}_ics.hdf5", n=NGRID)
    for d in ("output", "output_rf3"):
        shutil.rmtree(f"{TEST_DIR}/{d}", ignore_errors=True)
    build_gizmo_for_test(TEST_NAME, nthreads)
    _run("onthefly", nranks, nthreads, [], OutputDir="output")
    os.makedirs(f"{TEST_DIR}/output_rf3")
    for n in range(NSNAP):
        os.symlink(f"{TEST_DIR}/output/snapshot_{n:03d}.hdf5", f"{TEST_DIR}/output_rf3/snapshot_{n:03d}.hdf5")
        _run(f"rf3_{n:03d}", nranks, nthreads, ["3", str(n)], OutputDir="output_rf3")
    return "output", "output_rf3", nthreads


def test_on_the_fly(runs):
    ref = runs[0]
    assert len(glob.glob(f"{TEST_DIR}/{ref}/snapshot_*.hdf5")) == NSNAP
    for n in range(NSNAP):
        with h5py.File(_cat(ref, n), "r") as f:
            h = f["Header"].attrs
            assert h["PreviousCatalogueNumber"] == n - 1, f"catalogue {n}: previous catalogue {h['PreviousCatalogueNumber']}"
            assert h["FailedUnbindings"] == 0, f"catalogue {n}: {h['FailedUnbindings']} unbindings failed"
            print(f"catalogue {n}: a = {h['Time']:.3f}, {h['Ngroups_Total']} groups, {h['Nsubhalos_Total']} subhaloes")
        if n > 0:
            assert os.path.exists(_cat(ref, n - 1, "subhalo_desc")) and os.path.exists(_cat(ref, n, "subhalo_prog")), f"link files {n - 1} -> {n} missing"
    with h5py.File(_cat(ref, NSNAP - 1), "r") as f:
        g = int(np.argmax(f["Group/GroupMass"][...]))
        ns, first, mfof = int(f["Group/GroupNsubs"][g]), int(f["Group/GroupFirstSub"][g]), f["Group/GroupMass"][g]
        mmain, m200 = f["Subhalo/SubhaloMass"][first], f["Group/Group_M_Crit200"][g]
        print(f"z = 0: largest group {f['Group/GroupLen'][g]} members, {ns} subhaloes, main subhalo {mmain / mfof:.3f} of the FOF mass, M_200c / M_FOF = {m200 / mfof:.3f}")
        assert ns >= 2 and mmain >= 0.5 * mfof and 0.3 <= m200 / mfof <= 1.2
    with h5py.File(_cat(ref, NSNAP - 2), "r") as f:
        big = f["Subhalo/SubhaloLen"][...] >= 100
    with h5py.File(_cat(ref, NSNAP - 2, "subhalo_desc"), "r") as f:
        desc = f["Subhalo/DescSubhaloNr"][...]
    frac = (desc[big] >= 0).mean()
    print(f"{big.sum()} subhaloes of >= 100 members at catalogue {NSNAP - 2}: {frac:.3f} have a descendant")
    assert frac >= 0.9


def _items(fname):
    out = {}
    with h5py.File(fname, "r") as f:
        f.visititems(lambda name, obj: out.__setitem__(name, obj[...]) if isinstance(obj, h5py.Dataset) else None)
    return out


def test_post_processing(runs):
    ref, rf3, _ = runs
    assert all(os.path.exists(_cat(rf3, n)) for n in range(NSNAP)), "post-processing wrote no catalogue for every snapshot"
    hrun = 2.8 * 26.
    for n in range(NSNAP):
        with h5py.File(_cat(ref, n), "r") as f, h5py.File(_cat(rf3, n), "r") as g:
            ha, hb = float(f["Header"].attrs["SofteningMaxType"][1]), float(g["Header"].attrs["SofteningMaxType"][1])
        print(f"catalogue {n}: softening kernel radius of type 1, on the fly {ha:.6g}, post-processing {hb:.6g}, expected {hrun:.6g}")
        assert ha == hb and abs(ha / hrun - 1) < 1e-12, "the softening of the unbinding is not the run's one"
    for n in range(NSNAP):
        a, b = _items(_cat(ref, n)), _items(_cat(rf3, n))
        same = sum(1 for k in a if k in b and a[k].shape == b[k].shape and a[k].tobytes() == b[k].tobytes())
        print(f"catalogue {n}: {same} of {len(a)} datasets bit-identical between on the fly and RestartFlag 3")
        for k in ("Group/GroupLen", "Group/GroupLenType", "Group/GroupOffsetType"):
            assert np.array_equal(a[k], b[k]), f"catalogue {n}: {k} differs"
        ida, idb = a["IDs/PartType1/ParticleIDs"], b["IDs/PartType1/ParticleIDs"]
        for off, ln in zip(a["Group/GroupOffsetType"][:, 1], a["Group/GroupLenType"][:, 1]):
            assert np.array_equal(np.sort(ida[off:off + ln]), np.sort(idb[off:off + ln])), f"catalogue {n}: the members of a group differ"
        assert a["Subhalo/SubhaloLen"].shape == b["Subhalo/SubhaloLen"].shape, f"catalogue {n}: number of subhaloes differs"
        assert np.array_equal(a["Group/GroupNsubs"], b["Group/GroupNsubs"]) and np.array_equal(a["Subhalo/SubhaloNrPrev"], b["Subhalo/SubhaloNrPrev"]), f"catalogue {n}: subhaloes or their previous numbers differ"
        if a["Subhalo/SubhaloLen"].size:
            dl = np.abs(b["Subhalo/SubhaloLen"] / a["Subhalo/SubhaloLen"] - 1).max(); dm = np.abs(b["Subhalo/SubhaloMass"] / a["Subhalo/SubhaloMass"] - 1).max()
            print(f"catalogue {n}: largest relative deviation of subhalo length {dl:.2e}, mass {dm:.2e}")
            assert dl <= 0.01 and dm <= 0.01, f"catalogue {n}: subhalo lengths or masses differ by more than 1%"
        if n > 0:
            with h5py.File(_cat(ref, n - 1), "r") as f:
                big = f["Subhalo/SubhaloLen"][...] >= 100
            with h5py.File(_cat(ref, n - 1, "subhalo_desc"), "r") as f, h5py.File(_cat(rf3, n - 1, "subhalo_desc"), "r") as g:
                assert np.array_equal(f["Subhalo/DescSubhaloNr"][...][big], g["Subhalo/DescSubhaloNr"][...][big]), f"descendants {n - 1} -> {n} of subhaloes >= 100 members differ"


def _header_time(fname):
    with h5py.File(fname, "r") as f:
        return float(f["Header"].attrs["Time"])


def _compare(fa, fb, label):
    """the post-processing comparison of test_post_processing for one pair of catalogues"""
    a, b = _items(fa), _items(fb)
    for k in ("Group/GroupLen", "Group/GroupLenType", "Group/GroupOffsetType", "Group/GroupNsubs", "Subhalo/SubhaloNrPrev"):
        assert np.array_equal(a[k], b[k]), f"{label}: {k} differs"
    if a["Subhalo/SubhaloLen"].size:
        dl = np.abs(b["Subhalo/SubhaloLen"] / a["Subhalo/SubhaloLen"] - 1).max(); dm = np.abs(b["Subhalo/SubhaloMass"] / a["Subhalo/SubhaloMass"] - 1).max()
        print(f"{label}: largest relative deviation of subhalo length {dl:.2e}, mass {dm:.2e}")
        assert dl <= 0.01 and dm <= 0.01, f"{label}: subhalo lengths or masses differ by more than 1%"


def _seed_dir(src, dst, upto):
    """a fresh output directory holding src's catalogues 0..upto and their index lines"""
    os.makedirs(f"{TEST_DIR}/{dst}")
    for n in range(upto + 1):
        shutil.copytree(f"{TEST_DIR}/{src}/groups_{n:03d}", f"{TEST_DIR}/{dst}/groups_{n:03d}")
    with open(f"{TEST_DIR}/{dst}/hbt_catalogues.txt", "w") as f:
        for n in range(upto + 1):
            f.write(f"{n} {_header_time(_cat(src, n)):.17g}\n")


def test_split_particles(runs):
    """split particles (same ID, child numbers 0 and 1): the run restarted from a snapshot with every 64th particle split
    (RestartFlag 2) to the next output, then the same output in post-processing (RestartFlag 3): both catalogues carry the
    split keys and agree within the snapshot-restart tolerance; post-processing reads the child numbers from the snapshot."""
    ref = runs[0]; nranks = default_mpi_ranks(); nthreads = runs[2]
    for d in ("output_split", "output_split_rf3"):
        shutil.rmtree(f"{TEST_DIR}/{d}", ignore_errors=True)
    _seed_dir(ref, "output_split", 3)
    with h5py.File(f"{TEST_DIR}/{ref}/snapshot_003.hdf5", "r") as s, h5py.File(f"{TEST_DIR}/output_split/snapshot_003.hdf5", "w") as o:
        s.copy("Header", o)
        g = s["PartType1"]; n = g["ParticleIDs"].shape[0]; sel = np.arange(0, n, 64)
        mass = g["Masses"][...] if "Masses" in g else np.full(n, s["Header"].attrs["MassTable"][1])
        cols = {k: g[k][...] for k in g.keys()}
        cols["Masses"] = mass.copy(); cols["Masses"][sel] *= 0.5
        cols.setdefault("ParticleChildIDsNumber", np.zeros(n, dtype=np.uint32)); cols.setdefault("ParticleIDGenerationNumber", np.zeros(n, dtype=np.uint32))
        cols["ParticleIDGenerationNumber"][sel] = 1
        box = float(s["Header"].attrs["BoxSize"])
        new = {k: v[sel].copy() for k, v in cols.items()}
        new["ParticleChildIDsNumber"][:] = 1; new["Coordinates"][:, 0] = (new["Coordinates"][:, 0] + 0.5) % box
        # every second split child is split again: child 1 + 2^1 = 3, whose parent (child 1) is not in catalogue 003
        sub = np.arange(0, sel.size, 2)
        grand = {k: v[sub].copy() for k, v in new.items()}
        new["Masses"][sub] *= 0.5; new["ParticleIDGenerationNumber"][sub] = 2
        grand["Masses"] = new["Masses"][sub].copy(); grand["ParticleChildIDsNumber"][:] = 3; grand["ParticleIDGenerationNumber"][:] = 2
        grand["Coordinates"][:, 1] = (grand["Coordinates"][:, 1] + 0.5) % box
        og = o.create_group("PartType1")
        for k in cols:
            og.create_dataset(k, data=np.concatenate([cols[k], new[k], grand[k]]))
        npart = o["Header"].attrs["NumPart_ThisFile"].copy(); npart[1] = n + sel.size + sub.size
        o["Header"].attrs["NumPart_ThisFile"] = npart; o["Header"].attrs["NumPart_Total"] = npart.astype(o["Header"].attrs["NumPart_Total"].dtype)
        mt = o["Header"].attrs["MassTable"].copy(); mt[1] = 0; o["Header"].attrs["MassTable"] = mt
    t4 = _header_time(f"{TEST_DIR}/{ref}/snapshot_004.hdf5")
    _run("split", nranks, nthreads, ["2", "3"], OutputDir="output_split", TimeMax=f"{t4:.17g}")
    _seed_dir("output_split", "output_split_rf3", 3)
    os.symlink(f"{TEST_DIR}/output_split/snapshot_004.hdf5", f"{TEST_DIR}/output_split_rf3/snapshot_004.hdf5")
    log = _run("split_rf3", nranks, nthreads, ["3", "4"], OutputDir="output_split_rf3")
    assert " 0 duplicates" in open(log).read(), "post-processing did not find unique keys"
    for d in ("output_split", "output_split_rf3"):
        with h5py.File(_cat(d, 4), "r") as f:
            nchild = int((f["IDs/PartType1/ParticleChildIDsNumber"][...] > 0).sum())
            print(f"{d}: catalogue 004 holds {nchild} split members, previous catalogue {f['Header'].attrs['PreviousCatalogueNumber']}, matched by lineage {f['Header'].attrs['MembersWithPreviousSubhaloByLineage']}")
            assert nchild > 0 and f["Header"].attrs["PreviousCatalogueNumber"] == 3 and f["Header"].attrs["MembersWithPreviousSubhaloByLineage"] > 0
    _compare(_cat("output_split", 4), _cat("output_split_rf3", 4), "split, catalogue 004")
    # lineage: a member absent from catalogue 003 is matched through its parent only, never further up (a grandchild whose parent is
    # absent stays unmatched): the finder's lineage count equals this one-step count
    with h5py.File(_cat(ref, 3), "r") as f:
        table = set(zip(f["IDs/PartType1/ParticleIDs"][...].tolist(), f["IDs/PartType1/ParticleChildIDsNumber"][...].tolist()))
    for d in ("output_split", "output_split_rf3"):
        with h5py.File(_cat(d, 4), "r") as f:
            ids, ch = f["IDs/PartType1/ParticleIDs"][...].tolist(), f["IDs/PartType1/ParticleChildIDsNumber"][...].tolist()
            h = f["Header"].attrs; found = int(h["MembersWithPreviousSubhaloByLineage"]) + int(h["MembersLineageStoppedAtUnboundAncestor"])
        hits = sum(1 for i, c in zip(ids, ch) if (i, c) not in table and c > 0 and (i, c ^ (1 << (c.bit_length() - 1))) in table)
        ngrand = sum(1 for c in ch if c == 3)
        print(f"{d}: {ngrand} grandchildren among the members; lineage matches {found}, expected (one step) {hits}")
        assert ngrand > 0 and found == hits, "the lineage walk went past an absent parent" 


def test_restart_from_earlier(runs):
    """a restart from an earlier snapshot in a directory that holds catalogues of a later, abandoned continuation (here a
    catalogue-only output between snapshots 3 and 4): those leave the index at start-up and none of them becomes a previous
    catalogue"""
    ref = runs[0]; nranks = default_mpi_ranks(); nthreads = runs[2]
    shutil.rmtree(f"{TEST_DIR}/output_r2", ignore_errors=True)
    shutil.copytree(f"{TEST_DIR}/{ref}", f"{TEST_DIR}/output_r2", symlinks=True)
    t3, t4 = _header_time(_cat(ref, 3)), _header_time(_cat(ref, 4))
    os.makedirs(f"{TEST_DIR}/output_r2/groups_1000")
    stale = f"{TEST_DIR}/output_r2/groups_1000/fof_subhalo_tab_1000.hdf5"
    shutil.copy(_cat(ref, 4), stale)
    with h5py.File(stale, "a") as f:
        f["Header"].attrs["Time"] = 0.5 * (t3 + t4)
    with open(f"{TEST_DIR}/output_r2/hbt_catalogues.txt", "a") as f:
        f.write(f"1000 {0.5 * (t3 + t4):.17g}\n")
    log = _run("r2", nranks, nthreads, ["2", "3"], OutputDir="output_r2", TimeMax=f"{t4:.17g}")
    print([l for l in open(log) if "dropped from" in l])
    with h5py.File(_cat("output_r2", 4), "r") as f:
        assert f["Header"].attrs["PreviousCatalogueNumber"] == 3, f"previous catalogue {f['Header'].attrs['PreviousCatalogueNumber']} (the abandoned one is 1000)"
    index = [l.split() for l in open(f"{TEST_DIR}/output_r2/hbt_catalogues.txt")]
    assert all(int(n) != 1000 for n, _ in index), "the abandoned catalogue is still listed"


def _spline_potential(r, h):
    """the run's softened potential of a unit mass (cubic spline, mesh/kernel.h kernel_gravity mode -1, G = 1)"""
    u = r / h; out = -1.0 / np.maximum(r, 1e-300)
    a = u < 0.5; b = (u >= 0.5) & (u < 1)
    out[a] = (-2.8 + u[a] ** 2 * (16. / 3. + u[a] ** 2 * (6.4 * u[a] - 9.6))) / h
    out[b] = (-3.2 + (1. / 15.) / u[b] + u[b] ** 2 * (32. / 3. + u[b] * (-16.0 + u[b] * (9.6 - (32. / 15.) * u[b])))) / h
    return out


@pytest.mark.slow
def test_large_groups(runs):
    """the processing of large groups by several tasks: post-processing of the last snapshot on enough ranks that the largest group
    is above 0.9 x particles / ranks (twice over), so it is shared; the log must show it on more than one task. Then the binding
    energies of two subhaloes are recomputed by direct summation (softened potential of their own members, frame about the potential
    minimum, Hubble flow): the largest one of <= 2000 members, which the finder also sums directly (exact bars), and the largest one
    above 2000, which the finder evaluates with the tree (tolerance of the tree); both must be checked."""
    ref = runs[0]; nthreads = runs[2]
    with h5py.File(_cat(ref, NSNAP - 1), "r") as f:
        lmax = int(f["Group/GroupLen"][...].max())
    ntot = NGRID ** 3; nranks = max(4, int(np.ceil(1.8 * ntot / lmax)))
    assert nranks <= 112, f"the largest group ({lmax} members) needs {nranks} ranks to count as large"
    if nranks * max(nthreads, 1) > 112:
        nthreads = 1   # one node: ranks x threads <= 112
    shutil.rmtree(f"{TEST_DIR}/output_large", ignore_errors=True)
    _seed_dir(ref, "output_large", NSNAP - 2)
    os.symlink(f"{TEST_DIR}/{ref}/snapshot_{NSNAP - 1:03d}.hdf5", f"{TEST_DIR}/output_large/snapshot_{NSNAP - 1:03d}.hdf5")
    log = _run("large", nranks, nthreads, ["3", str(NSNAP - 1)], OutputDir="output_large")
    shared = [l.strip() for l in open(log) if "SUBFIND_HBT: large group" in l]
    print(f"{nranks} ranks (largest group {lmax} members):"); print("\n".join(shared))
    import re
    taking = [int(m.group(1)) for m in (re.search(r"on (\d+) of \d+ tasks", l) for l in shared) if m]
    assert taking and max(taking) > 1, "no large group was processed by more than one task"
    # binding energies by direct summation (softened potential of the subhalo's own members, frame about its potential minimum,
    # Hubble flow). Tolerances set before the run: a subhalo of <= 2000 members is summed directly by the finder too, so all
    # energies <= 1e-9 |median E|, the same most-bound member, and the catalogue's member order (most bound first) is the order of
    # the recomputed energies to within 1e-9 |median E|; a larger one used the tree (opening angle 0.5): at most 0.5% of
    # members above 0, all below 5e-3 |median E|, and the catalogue's most-bound member within 5e-3 |E_min| of the minimum.
    from make_subfind_hbt_ics import OMEGA_M, OMEGA_L, H0
    import re
    gcgs = float(re.search(r"#define\s+GRAVITY_G_CGS\s+\(?([0-9.eE+-]+)\)?", open("src/declarations/constants.h").read()).group(1))
    G = gcgs * 1.989e43 / (3.085678e21 * 1e5 ** 2)   # as begrun.cc: GRAVITY_G_CGS x UnitMass / (UnitLength x UnitVelocity^2)
    with h5py.File(_cat("output_large", NSNAP - 1), "r") as f, h5py.File(f"{TEST_DIR}/{ref}/snapshot_{NSNAP - 1:03d}.hdf5", "r") as snap:
        assert f["Header"].attrs["FailedUnbindings"] == 0
        h = float(f["Header"].attrs["SofteningMaxType"][1])
        slen = f["Subhalo/SubhaloLenType"][...][:, 1]
        small = [int(i) for i in np.argsort(-slen) if 100 <= slen[i] <= 2000][:1]
        big = [int(i) for i in np.argsort(-slen) if slen[i] > 2000][:1]
        a = float(snap["Header"].attrs["Time"]); box = float(snap["Header"].attrs["BoxSize"])
        sid = snap["PartType1/ParticleIDs"][...]; order = np.argsort(sid)
        P = snap["PartType1/Coordinates"][...]; V = snap["PartType1/Velocities"][...]
        Mall = snap["PartType1/Masses"][...] if "PartType1/Masses" in snap else np.full(sid.size, snap["Header"].attrs["MassTable"][1])
        checked = 0
        for sn, exact in [(i, True) for i in small] + [(i, False) for i in big]:
            off, ln = int(f["Subhalo/SubhaloOffsetType"][sn, 1]), int(slen[sn])
            ids = f["IDs/PartType1/ParticleIDs"][off:off + ln]; mb = int(f["Subhalo/SubhaloIDMostbound"][sn])
            k = order[np.searchsorted(sid, ids, sorter=order)]
            pos, vel, mass = P[k], V[k] * np.sqrt(a), Mall[k]
            pot = np.zeros(ln)
            for i0 in range(0, ln, 2048):
                d = pos[i0:i0 + 2048, None, :] - pos[None, :, :]; d -= box * np.round(d / box)
                r = np.sqrt((d ** 2).sum(-1)); phi = _spline_potential(r, h) * mass[None, :]
                phi[np.arange(r.shape[0]), np.arange(i0, i0 + r.shape[0])] = 0
                pot[i0:i0 + 2048] = G * phi.sum(1) / a
            pmin = int(np.argmin(pot)); dx = pos - pos[pmin]; dx -= box * np.round(dx / box)
            cm = (mass[:, None] * dx).sum(0) / mass.sum(); vcm = (mass[:, None] * vel).sum(0) / mass.sum()
            hub = H0 * np.sqrt(OMEGA_M / a ** 3 + OMEGA_L)
            e = pot + 0.5 * ((vel - vcm + hub * a * (dx - cm)) ** 2).sum(1)
            med = abs(np.median(e)); emb = e[list(ids).index(mb)]
            print(f"subhalo {sn} ({ln} members, {'direct' if exact else 'tree'}): E max {e.max():.4g}, median {np.median(e):.4g}, "
                  f"{int((e > 0).sum())} above 0; most bound {int(ids[np.argmin(e)])}, catalogue {mb} (E {emb:.6g} vs min {e.min():.6g})")
            if exact:
                worst = float(np.max(np.maximum.accumulate(e) - e)) / med   # how far a later member falls below an earlier one
                print(f"subhalo {sn}: catalogue order vs recomputed energies, largest inversion {worst:.2e} |median E|")
                assert (e <= 1e-9 * med).all() and int(ids[np.argmin(e)]) == mb and worst <= 1e-9, "direct-summed subhalo not bound or not ordered as the finder says"
            else:
                assert int((e > 0).sum()) <= ln // 200 and (e < 5e-3 * med).all() and emb <= e.min() + 5e-3 * abs(e.min()), "tree-summed subhalo outside the tree tolerance"
            checked += 1
        assert len(small) == 1 and len(big) == 1 and checked == 2, f"both a directly summed and a tree-summed subhalo must be checked (found {len(small)}, {len(big)})"


def test_failed_index_restores(runs):
    """a failure at the commit (the index line cannot be written: hbt_catalogues.txt is a directory): the run stops with an error,
    the catalogue file that was there before is unchanged, no new link file and no temporary or backup file is left"""
    ref = runs[0]; nranks = default_mpi_ranks(); nthreads = runs[2]
    d = "output_fail"; shutil.rmtree(f"{TEST_DIR}/{d}", ignore_errors=True)
    os.makedirs(f"{TEST_DIR}/{d}/groups_000"); os.makedirs(f"{TEST_DIR}/{d}/groups_001"); os.makedirs(f"{TEST_DIR}/{d}/hbt_catalogues.txt")
    shutil.copy(_cat(ref, 0), f"{TEST_DIR}/{d}/groups_000/")
    old = _cat(d, 1); open(old, "wb").write(b"an earlier catalogue 001")
    olddesc = _cat(d, 0, "subhalo_desc"); open(olddesc, "wb").write(b"an earlier descendant file 000")
    os.symlink(f"{TEST_DIR}/{ref}/snapshot_001.hdf5", f"{TEST_DIR}/{d}/snapshot_001.hdf5")
    par = os.path.basename(write_params_with_overrides(f"{TEST_DIR}/{TEST_NAME}.params", {"OutputDir": d}))
    env = os.environ.copy()
    if nthreads > 0:
        env["OMP_NUM_THREADS"] = str(nthreads)
    log = f"{TEST_DIR}/test_{TEST_NAME}_fail.out"
    with open(log, "w") as out:
        p = subprocess.run(mpi_launch_command(nranks, nthreads) + ["./GIZMO", par, "3", "1"], cwd=TEST_DIR, env=env, stdout=out, stderr=subprocess.STDOUT, timeout=1800)
    text = open(log).read()
    left = [f"{w}/{x}" for w in ("", "groups_000", "groups_001") for x in os.listdir(f"{TEST_DIR}/{d}/{w}") if x.endswith((".tmp", ".bak"))]
    print(f"exit {p.returncode}; files in groups_001: {sorted(os.listdir(f'{TEST_DIR}/{d}/groups_001'))}")
    assert p.returncode != 0 and "cannot complete" in text, "the failed index line did not stop the run"
    assert open(old, "rb").read() == b"an earlier catalogue 001", "the earlier catalogue was not restored"
    assert open(olddesc, "rb").read() == b"an earlier descendant file 000", "the previous catalogue's descendant file was not restored"
    assert not left and not os.path.exists(_cat(d, 1, "subhalo_prog")), f"left over: {left}"


def test_softening_cap(runs):
    """post-processing of the last snapshot with Softening_Type1 100 (kernel radius 280) must unbind with the TreePM cap
    0.5 Asmth = 0.5 x 1.25 x 25000 / 64 = 244.14, as the run would: a snapshot run sets the split scale itself"""
    ref = runs[0]; nranks = default_mpi_ranks(); nthreads = runs[2]
    d = "output_cap"; shutil.rmtree(f"{TEST_DIR}/{d}", ignore_errors=True)
    _seed_dir(ref, d, NSNAP - 2)
    os.symlink(f"{TEST_DIR}/{ref}/snapshot_{NSNAP - 1:03d}.hdf5", f"{TEST_DIR}/{d}/snapshot_{NSNAP - 1:03d}.hdf5")
    _run("cap", nranks, nthreads, ["3", str(NSNAP - 1)], OutputDir=d, Softening_Type1="100", Softening_Type1_MaxPhysLimit="100")
    with h5py.File(_cat(d, NSNAP - 1), "r") as f:
        h = float(f["Header"].attrs["SofteningMaxType"][1])
    cap = 0.5 * 1.25 * 25000. / 64
    print(f"post-processing with Softening_Type1 100: softening kernel radius of type 1 {h:.6g}, TreePM cap {cap:.6g}")
    assert abs(h / cap - 1) < 1e-12, "the snapshot run did not cap the softening at 0.5 Asmth"


def test_orphan_backup(runs):
    """a commit that finds only a backup of a file it replaces (fof_subhalo_tab_001.hdf5.bak without the file: an earlier commit was
    interrupted between its backup and its rename) takes the backup as the current copy: the run succeeds, the new catalogue is
    in place and no backup is left"""
    ref = runs[0]; nranks = default_mpi_ranks(); nthreads = runs[2]
    d = "output_orphan"; shutil.rmtree(f"{TEST_DIR}/{d}", ignore_errors=True)
    _seed_dir(ref, d, 0); os.makedirs(f"{TEST_DIR}/{d}/groups_001")
    open(_cat(d, 1) + ".bak", "wb").write(b"a backup left by an interrupted commit")
    os.symlink(f"{TEST_DIR}/{ref}/snapshot_001.hdf5", f"{TEST_DIR}/{d}/snapshot_001.hdf5")
    _run("orphan", nranks, nthreads, ["3", "1"], OutputDir=d)
    with h5py.File(_cat(d, 1), "r") as f:
        assert f["Header"].attrs["PreviousCatalogueNumber"] == 0
    left = [x for w in ("groups_000", "groups_001") for x in os.listdir(f"{TEST_DIR}/{d}/{w}") if x.endswith((".tmp", ".bak"))]
    assert not left, f"left over: {left}"
