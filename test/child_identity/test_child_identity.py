"""child_identity: the pair (ParticleIDs, ParticleChildIDsNumber) of split cells and spawned stars never repeats, however many
children one cell makes, and the group finder (SUBFIND-HBT) finds a new particle's parent from it.

A periodic lattice of 6^3 gas cells (no gravity), every 8th cell 8x heavier, so that it splits; every cell spawns one star per step
(GALSF_GENERATIONS=16, SfEffPerFreeFall 1e6) and light cells merge. In 64 steps one ID makes a few hundred children from mixed splits
and spawns, far past the 31 children after which the old rule (generation back to 0) gave out keys again.

  lineage       64 steps, a snapshot every step: no snapshot repeats a key, no key comes back after it was gone, no star key is a
                gas key, no top-bit number is needed; the set-up reaches the extended codes (an ID with more than 64 stars, a
                generation above 31, stars >= 2^31 born from split cells and from original cells).
  parent        the group finder's own lookup (hbt_key_find_lineage, src/structure/hbt/hbt_key.h) of every new key of snapshot n+1
                in the keys of snapshot n: whenever it returns a parent, that is the one gas cell of snapshot n whose number range
                holds the key; numbers below 2^31 keep their old parent (highest bit cleared).
  continuation  the lineage run continued from its snapshot 32 (start flag 2): the start-up check finds no repeat and no cell
                outside its range, and the keys of both parts together do not repeat.
  topbit        KEEP_CHILD_IDS_IN_ICS, a heavy cell whose number range is used up (generation 63): its children take numbers with
                the top bit set; they do not repeat, the log counts each of them, and they have no recoverable parent. Every
                other cell starts at bit 31, so its splits and spawns get coded numbers, which the group finder follows (as parent).
  exhausted     KEEP_CHILD_IDS_IN_ICS, a cell with one further child left (2^24 - 1 children past bit 31): its next child stops the
                run with a message naming it, before any snapshot holds a repeated key.
"""
import os
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, default_mpi_ranks, mpi_launch_command

TEST_NAME = "child_identity"
TEST_DIR = Path(__file__).parent.resolve()
ROOT = TEST_DIR.parent.parent
TOP = np.uint64(1) << np.uint64(63)
B31 = np.uint64(1) << np.uint64(31)
RANKS = max(2, default_mpi_ranks(max_ranks=4))
KEEP = ("KEEP_CHILD_IDS_IN_ICS",)
EXHAUSTED_GENERATION = 63 + 64 * ((1 << 24) - 2)  # first free bit 63, 2^24 - 2 children made past bit 31: one left


def binary(flags=()):
    """GIZMO built from Config.sh plus flags, kept as GIZMO_<tag> (built once per session)"""
    b = TEST_DIR / ("GIZMO_" + ("_".join(f.lower() for f in flags) or "base"))
    if not b.exists():
        cwd = os.getcwd(); os.chdir(ROOT)
        try:
            build_gizmo_for_test(TEST_NAME, extra_config_flags=tuple(flags))
        finally:
            os.chdir(cwd)
        shutil.move(str(TEST_DIR / "GIZMO"), str(b))
    return b


def run(problem, exe, flag=0, snapnum=None, timemax=None, children=None, prepare=None):
    """runs GIZMO in test/child_identity/<problem>/ (cleared first unless prepare fills it); returns dict(rc, log, out)"""
    d = TEST_DIR / problem
    if prepare is None:
        if d.exists():
            shutil.rmtree(d)
        d.mkdir()
        import sys
        sys.path.insert(0, str(TEST_DIR))
        from make_child_identity_ics import make_child_identity_ics
        make_child_identity_ics(str(d / "child_identity_ics.hdf5"), children=children)
    else:
        prepare(d)
    text = (TEST_DIR / "child_identity.params").read_text()
    if timemax is not None:
        text = text.replace("TimeMax                            0.064", f"TimeMax                            {timemax}")
    (d / "child_identity.params").write_text(text)
    if (d / "GIZMO").exists() or (d / "GIZMO").is_symlink():
        (d / "GIZMO").unlink()
    os.symlink(exe, d / "GIZMO")
    cmd = mpi_launch_command(RANKS, 0) + ["./GIZMO", "child_identity.params", str(flag)] + ([str(snapnum)] if snapnum is not None else [])
    log = d / f"run_flag{flag}.out"
    with open(log, "w") as f:
        rc = subprocess.call(cmd, cwd=d, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS="1"))
    return dict(rc=rc, log=log.read_text(errors="replace"), out=d / "output")


def assert_finished(r):
    """a stopped run is a failure of the test, not an error"""
    assert r["rc"] == 0, f"RUN STOPPED: GIZMO exited {r['rc']}"
    assert "Final time=" in r["log"] and "Simulation ends" in r["log"], "RUN INCOMPLETE: no final time line"


def snaps(outdir, lo=None, hi=None):
    out = []
    for p in sorted(outdir.glob("snapshot_*.hdf5")):
        n = int(p.stem.split("_")[1])
        if (lo is None or n >= lo) and (hi is None or n <= hi):
            out.append((n, p))
    return out


def read(p):
    """per type 0 and 4: ID, child, generation (uint64), formation time (stars), mass"""
    r = {}
    with h5py.File(p, "r") as f:
        for ty in (0, 4):
            g = f"PartType{ty}"
            if g in f and "ParticleIDs" in f[g]:
                r[ty] = (f[g]["ParticleIDs"][:].astype(np.uint64), f[g]["ParticleChildIDsNumber"][:].astype(np.uint64),
                         f[g]["ParticleIDGenerationNumber"][:].astype(np.uint64),
                         f[g]["StellarFormationTime"][:] if ty == 4 else None, f[g]["Masses"][:])
            else:
                z = np.zeros(0, dtype=np.uint64)
                r[ty] = (z, z, z, np.zeros(0), np.zeros(0))
    return r


def n_repeats(idv, child):
    k = np.stack([idv, child], axis=1)
    return len(k) - len(np.unique(k, axis=0)) if len(k) else 0


def identity_record(snaplist):
    """over consecutive snapshots: repeats per snapshot, keys back after missing from one, star formation times that change without
    a mass gain (only a star merge changes one; the heavier star keeps its key), star keys that are gas keys; and the set-up numbers"""
    res = dict(repeats=0, back=0, age_no_merge=0, star_is_gas=0, max_stars_per_id=0, max_generation=0, top=0,
               gas_high=0, star_high=0, n=len(snaplist))
    last, star_last, prev, star_keys, gas_keys = {}, {}, None, set(), set()
    for n, p in snaplist:
        r = read(p)
        res["repeats"] += n_repeats(np.concatenate([r[0][0], r[4][0]]), np.concatenate([r[0][1], r[4][1]]))
        for ty in (0, 4):
            for k in zip(r[ty][0].tolist(), r[ty][1].tolist()):
                if k in last and last[k] != prev:
                    res["back"] += 1
                last[k] = n
                (gas_keys if ty == 0 else star_keys).add(k)
        for a, c, t, m in zip(r[4][0].tolist(), r[4][1].tolist(), r[4][3].tolist(), r[4][4].tolist()):
            o = star_last.get((a, c))
            if o is not None and o[0] != t and not m > o[1]:
                res["age_no_merge"] += 1
            star_last[(a, c)] = (t, m)
        prev = n
        allc, allg = np.concatenate([r[0][1], r[4][1]]), np.concatenate([r[0][2], r[4][2]])
        res["top"] += int(np.sum((allc & TOP) != 0))
        res["gas_high"] += int(np.sum(r[0][1] >= B31)); res["star_high"] += int(np.sum(r[4][1] >= B31))
        if len(allg):
            res["max_generation"] = max(res["max_generation"], int(allg.max()))
        if len(r[4][0]):
            res["max_stars_per_id"] = max(res["max_stars_per_id"], int(np.unique(r[4][0], return_counts=True)[1].max()))
    res["star_is_gas"] = len(star_keys & gas_keys)
    return res


def assert_unique(res):
    print(f"RESULT identities: {res}")
    assert res["repeats"] == 0 and res["back"] == 0 and res["age_no_merge"] == 0 and res["star_is_gas"] == 0, \
        (f"IDENTITIES REPEAT: {res['repeats']} repeated keys in snapshots, {res['back']} keys back after missing, "
         f"{res['age_no_merge']} star formation-time changes without a merge, {res['star_is_gas']} star keys that are gas keys")


def hbt(mode, *lists):
    """runs the group finder's key functions (hbt_parents.cc, compiled against this tree's src/) on lists of (id, child) keys"""
    exe = TEST_DIR / "hbt_parents"
    if not exe.exists():
        rc = subprocess.call(["g++", "-std=c++17", "-O2", "-I", str(ROOT / "src"), "-o", str(exe), str(TEST_DIR / "hbt_parents.cc")])
        if rc != 0:
            raise FileNotFoundError("Did not successfully build GIZMO: hbt_parents.cc (the group finder's key functions) does not compile")
    names = []
    for i, keys in enumerate(lists):
        names.append(TEST_DIR / f"hbt_in{i}.txt")
        np.savetxt(names[-1], np.asarray(keys, dtype=np.uint64).reshape(-1, 2), fmt="%d")
    subprocess.check_call([str(exe), mode] + [str(x) for x in names] + [str(TEST_DIR / "hbt_out.txt")])
    return [l.split() for l in (TEST_DIR / "hbt_out.txt").read_text().splitlines()]


@pytest.fixture(scope="module")
def lineage():
    return run("lineage", binary())


def test_lineage(lineage):
    assert_finished(lineage)
    s = snaps(lineage["out"])
    res = identity_record(s)
    assert_unique(res)
    assert res["n"] == 65, f"{res['n']} snapshots"
    assert res["max_stars_per_id"] > 64 and res["max_generation"] > 31, "set-up: no ID past the old rollover"
    stars = read(s[-1][1])[4][1]
    from_split = int(np.sum((stars >= B31) & ((stars & (B31 - np.uint64(1))) != 0)))
    from_original = int(np.sum((stars >= B31) & ((stars & (B31 - np.uint64(1))) == 0)))
    print(f"RESULT lineage: stars >= 2^31 born from split cells {from_split}, from original cells {from_original}")
    assert from_split > 0 and from_original > 0, "set-up: no lineage mixing splits and spawns past bit 31"
    assert res["top"] == 0, f"{res['top']} top-bit numbers"


def parent_record(s):
    """the group finder's lookup of every new key of snapshot n+1 in the keys of snapshot n, against the deepest number range holding it"""
    new = found = found_high = bad = owners_bad = 0
    old_children = set()
    prev = None
    for n, p in s:
        r = read(p)
        keys = list(zip(np.concatenate([r[0][0], r[4][0]]).tolist(), np.concatenate([r[0][1], r[4][1]]).tolist()))
        old_children.update(c for a, c in keys if 0 < c < (1 << 31))
        if prev is not None:
            pkeys, gas = prev
            have = set(pkeys)
            q = [k for k in keys if k not in have]
            got = hbt("lineage", pkeys, q) if q else []
            for (a, c), g in zip(q, got):
                # ranges nest (a cell at bit 31 keeps its range, which holds those of its coded children): the owner is the deepest one
                own = sorted(((gg & 63), ga, gc) for ga, gc, gg in gas.get(a, ()) if c != gc and (c - gc) % (1 << (gg & 63)) == 0)
                deepest = [(ga, gc) for pp, ga, gc in own if pp == own[-1][0]] if own else []
                owners_bad += len(deepest) > 1
                new += 1
                if g[0] != "-1":
                    found += 1; found_high += c >= (1 << 31)
                    bad += (len(deepest) != 1 or (int(g[0]), int(g[1])) != deepest[0])
        gas = {}
        for a, c, gg in zip(r[0][0].tolist(), r[0][1].tolist(), r[0][2].tolist()):
            gas.setdefault(a, []).append((a, c, gg))
        prev = (keys, gas)
    old = sorted(old_children)
    got = hbt("parent", [(1, c) for c in old]) if old else []
    old_bad = sum(1 for c, g in zip(old, got) if g[0] != "1" or int(g[2]) != c ^ (1 << (c.bit_length() - 1)))
    res = dict(new=new, found=found, found_high=found_high, bad=bad, owners_bad=owners_bad, old=len(old), old_bad=old_bad)
    print(f"RESULT parent: {res}")
    assert bad == 0 and owners_bad == 0, f"HBT PARENT WRONG: {bad} keys matched to another cell than their range's owner, {owners_bad} keys in two deepest ranges"
    assert old_bad == 0, f"HBT PARENT WRONG: {old_bad} numbers below 2^31 whose parent is not the number with its highest bit cleared"
    return res


def test_parent(lineage):
    assert_finished(lineage)
    res = parent_record(snaps(lineage["out"]))
    assert res["found"] >= 1000 and res["found_high"] >= 100 and res["found"] >= 0.5 * res["new"], "set-up: too few new keys found through their parent"


def test_continuation(lineage):
    assert_finished(lineage)

    def prepare(d):
        if d.exists():
            shutil.rmtree(d)
        (d / "output").mkdir(parents=True)
        for n, p in snaps(lineage["out"], hi=32):
            shutil.copy(p, d / "output" / p.name)
    r = run("continuation", binary(), flag=2, snapnum=32, prepare=prepare)
    assert_finished(r)
    line = [l for l in r["log"].splitlines() if l.startswith("Child IDs:")]
    print(f"RESULT continuation start-up line: {line}")
    assert len(line) == 1 and line[0].startswith("Child IDs: 0 repeated (ID, child number) keys among") and \
        line[0].endswith(", 0 of them among gas cells; 0 gas cells outside their range"), f"CONTINUATION: start-up check {line}"
    s = snaps(r["out"])
    assert [n for n, p in s] == list(range(65)), "continuation: snapshots 0-64 expected"
    assert_unique(identity_record(s))


def test_topbit():
    r = run("topbit", binary(KEEP), timemax=0.008, children=[(0, 63)])
    assert_finished(r)
    lines = r["log"].splitlines()
    rewrite = [l for l in lines if l.startswith("Child IDs: initial conditions rewritten uniquely:")]
    # the step at TimeMax forms stars after the last snapshot, which is written at its start: count what was logged before it
    last = max(i for i, l in enumerate(lines) if l.startswith("writing snapshot file"))
    logged = sum(int(l.split(":")[1].split()[0]) for l in lines[:last] if l.startswith("Task ") and "child numbers taken from the top-bit range" in l)
    s = snaps(r["out"])
    res = identity_record(s)
    kids, other_top, gas1, star1 = set(), 0, 0, 0
    for n, p in s:
        x = read(p)
        for ty in (0, 4):
            for a, c in zip(x[ty][0].tolist(), x[ty][1].tolist()):
                if a == 1 and c != 0:
                    kids.add(c); gas1 += ty == 0; star1 += ty == 4
                elif c >> 63:
                    other_top += 1
    nontop = sum(1 for c in kids if not c >> 63)
    got = hbt("parent", [(1, c) for c in sorted(kids)])
    with_parent = sum(1 for g in got if g[0] != "0")
    print(f"RESULT topbit: rewrite lines {len(rewrite)}, logged {logged}, ID-1 children {len(kids)} (gas {gas1}, stars {star1} snapshot rows), "
          f"without top bit {nontop}, top bit in other IDs {other_top}, with a parent {with_parent}")
    assert_unique(res)
    assert len(rewrite) == 1, "no rewrite line"
    assert nontop == 0 and other_top == 0, "TOP BIT WRONG: numbers of the used-up cell without the top bit, or top-bit numbers elsewhere"
    assert logged == len(kids), f"TOP BIT COUNT WRONG: log {logged}, made {len(kids)}"
    assert len(kids) >= 8 and gas1 > 0 and star1 > 0, "set-up: too few children, or not both splits and spawns"
    assert with_parent == 0, f"TOP BIT WRONG: {with_parent} top-bit numbers with a parent"
    # every other cell starts at bit 31 (KEEP_CHILD_IDS_IN_ICS): splits and spawns past bit 31, and the group finder follows them
    last_snap = read(s[-1][1])
    coded = [int(np.sum((last_snap[ty][1] >= B31) & ((last_snap[ty][1] & TOP) == 0))) for ty in (0, 4)]
    print(f"RESULT topbit coded: gas cells {coded[0]}, stars {coded[1]} with numbers in [2^31, 2^63)")
    assert coded[0] > 0 and coded[1] > 0, "set-up: no coded split cell or star"
    par = parent_record(s)
    assert par["found_high"] >= 100, "set-up: too few coded keys found through their parent"


def test_exhausted():
    r = run("exhausted", binary(KEEP), timemax=0.008, children=[(0, 0), (0, EXHAUSTED_GENERATION)])
    stop = [l for l in r["log"].splitlines() if "has made 2^24 children past bit 31: no child number left" in l]
    s = snaps(r["out"])
    reps = sum(n_repeats(np.concatenate([x[0][0], x[4][0]]), np.concatenate([x[0][1], x[4][1]])) for x in (read(p) for n, p in s))
    print(f"RESULT exhausted: exit {r['rc']}, stop lines {stop}, snapshots {len(s)}, repeated keys in them {reps}")
    assert r["rc"] == 1 and "Simulation ends" not in r["log"], f"NO STOP: exit {r['rc']}"
    assert len(stop) == 1 and ": ID 2 child 0 has made" in stop[0], f"NO STOP: stop lines {stop}"
    assert len(s) >= 1 and reps == 0, f"IDENTITIES REPEAT: {reps} repeated keys in {len(s)} snapshots"
