"""Single-star records (GALSF_RESOLVEDISM) through domain exchange, SUBFIND redistribution, restart files and snapshots.

Stars read from the initial conditions (INPUT_READ_STELLA_STARS) keep their drawn mass, birth metallicity and formation time
exactly: at 1 and 4 ranks, while 20 of them cross the periodic box about three times (they change domains) and 20 ride two
dark-matter clumps that on-the-fly FOF/SUBFIND takes into groups (the redistribution moves them between ranks), and across a
restart (RestartFlag 1). ICs missing a dataset, or with a birth metallicity of zero, stop the run. The IC values are float32-exact,
so every comparison is exact. The Type-4 particle that is not a single star takes init.cc's random formation time, as without the flag."""
import glob
import os
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, default_mpi_ranks, mpi_launch_command

from make_stella_star_record_ics import BOX, N_FIELD, N_RIDE, make_ics

TEST_NAME = "stella_star_record"
TEST_DIR = Path("test") / TEST_NAME
PARAMS = f"{TEST_NAME}.params"
T_END, T_MID = 0.01, 0.005
UNIT_TIME_IN_GYR = (3.085678e21 / 1.0) / 1.0e5 / (1.e9 * 3.155e7)  # constants.h, HubbleParam 1
INIT_STELLAR_AGE_GYR = 10.0  # InitStellarAge default (not in the parameter file)
POS_OTHER = (0.5, 0.5, 0.5)  # make_stella_star_record_ics.py


def stochastic_age(star_id, pos):
    """init.cc's formation time of a Type 4 particle that is not a single star (GALSF + METALS define
    INIT_STELLAR_METALS_AGES_DEFINED): -2 InitStellarAge / UNIT_TIME_IN_GYR x particle_random_number(i,
    gizmo_loop_rng_salt("initial_stellar_age"), 0, 0); key = identity (ID, child 0, generation 0), type 4, float32 position"""
    M = (1 << 64) - 1

    def splitmix(x):
        z = (x + 0x9e3779b97f4a7c15) % (M + 1)
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) % (M + 1)
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) % (M + 1)
        return z ^ (z >> 31)

    def combine(a, v):
        return splitmix((a ^ v) % (M + 1))

    def bits(x):
        return int(np.array([x], dtype=np.float64).view(np.uint64)[0])

    salt = 0xcbf29ce484222325
    for ch in b"initial_stellar_age":
        salt = ((salt ^ ch) * 0x100000001b3) % (M + 1)
    cx, cy, cz = (bits(float(np.float32(x))) for x in pos)
    h = (cx * 0x9E3779B97F4A7C15) % (M + 1)
    h ^= (cy + 0xBF58476D1CE4E5B9 + ((h << 6) % (M + 1)) + (h >> 2)) % (M + 1)
    h ^= (cz + 0x94D049BB133111EB + ((h << 6) % (M + 1)) + (h >> 2)) % (M + 1)
    h ^= h >> 31
    key = combine(combine(combine(combine(combine(0, 0), 0), star_id), 4), h)
    counter = combine(combine(salt, 0), 0)
    k = ((key << 32) | (key >> 32)) % (M + 1)
    r = (splitmix(splitmix(k ^ counter)) >> 11) * (1.0 / 9007199254740992.0)
    return -2.0 * INIT_STELLAR_AGE_GYR / UNIT_TIME_IN_GYR * r


def _params(test_dir, name, **over):
    lines = (test_dir / PARAMS).read_text().splitlines()
    out = []
    for ln in lines:
        k = ln.split()[0] if ln.split() else ""
        out.append(f"{k:<35}{over.pop(k)}" if k in over else ln)
    assert not over, over
    (test_dir / name).write_text("\n".join(out) + "\n")
    return name


def _run(test_dir, nranks, params, flag, tag, expect_ok=True):
    cmd = mpi_launch_command(nranks, 0) + ["./GIZMO", params] + ([str(flag)] if flag else [])  # a fresh start takes no flag
    env = os.environ.copy(); env["OMP_NUM_THREADS"] = "1"
    with open(test_dir / f"test_{tag}.out", "w") as o, open(test_dir / f"test_{tag}.err", "w") as e:
        r = subprocess.run(cmd, cwd=test_dir, env=env, stdout=o, stderr=e, check=False, timeout=1800)
    log = (test_dir / f"test_{tag}.out").read_text(errors="replace") + (test_dir / f"test_{tag}.err").read_text(errors="replace")
    if expect_ok:
        assert r.returncode == 0, f"{tag}: GIZMO exited {r.returncode}\n" + log[-4000:]
    return r.returncode, log


@pytest.fixture(scope="module")
def built():
    for d in glob.glob(str(TEST_DIR / "output*")):
        shutil.rmtree(d)
    build_gizmo_for_test(TEST_NAME, 0)
    ids, s, id_other = make_ics(TEST_DIR / f"{TEST_NAME}_ics.hdf5")
    return dict(ids=ids, s=s, id_other=id_other)


def _stars(snap):
    with h5py.File(snap, "r") as F:
        q = F["PartType4"]; z = q["Metallicity"][:]
        return dict(t=float(F["Header"].attrs["Time"]), id=q["ParticleIDs"][:].astype(np.int64), M=q["SingleStarDrawnMass"][:],
                    Z=q["SingleStarBirthMetallicity"][:], tf=q["StellarFormationTime"][:], Z0=(z[:, 0] if z.ndim == 2 else z),
                    x=q["Coordinates"][:])


def _check_snapshot(snap, ic):
    d = _stars(snap)
    order = np.argsort(d["id"]); idx = {int(i): k for k, i in enumerate(d["id"])}
    assert len(d["id"]) == len(ic["ids"]) + 1, f"{snap}: {len(d['id'])} Type-4 particles, expected {len(ic['ids']) + 1}"
    k = np.array([idx[i] for i in ic["ids"]])
    for name, got, want in (("SingleStarDrawnMass", d["M"][k], ic["s"]["M"]), ("SingleStarBirthMetallicity", d["Z"][k], ic["s"]["Z"]),
                            ("StellarFormationTime", d["tf"][k], ic["s"]["tform"]), ("Metallicity[0]", d["Z0"][k], ic["s"]["Z"])):
        bad = np.nonzero(got != want)[0]
        assert not len(bad), f"{snap}: {name} differs for {len(bad)} stars, first ID {ic['ids'][bad[0]]}: {got[bad[0]]!r} vs {want[bad[0]]!r}"
    o = idx[ic["id_other"]]
    tf_draw = stochastic_age(ic["id_other"], POS_OTHER)  # not a single star: init.cc's age draw, as without the flag
    assert d["M"][o] == 0 and d["Z"][o] == 0 and d["tf"][o] == tf_draw, f"{snap}: the Type-4 particle without a drawn mass has {d['M'][o]}, {d['Z'][o]}, {d['tf'][o]!r} (draw {tf_draw!r})"
    return d


@pytest.mark.parametrize("nranks", (1, default_mpi_ranks(4)))
def test_records_fresh_start(built, nranks):
    p = _params(TEST_DIR, f"r{nranks}.params", OutputDir=f"output_r{nranks}")
    _, log = _run(TEST_DIR, nranks, p, 0, f"r{nranks}")
    assert f"INPUT_READ_STELLA_STARS: {len(built['ids'])} single stars" in log
    snaps = sorted(glob.glob(str(TEST_DIR / f"output_r{nranks}" / "snapshot_*.hdf5")))
    assert len(snaps) >= 5, snaps
    for sn in snaps:
        d = _check_snapshot(sn, built)
    assert abs(d["t"] - T_END) < 1e-12
    # the field stars crossed the box about three times: their positions match the ballistic path (gravity here is weak)
    with h5py.File(TEST_DIR / f"{TEST_NAME}_ics.hdf5", "r") as F:
        x0, v0, i0 = F["PartType4/Coordinates"][:], F["PartType4/Velocities"][:], F["PartType4/ParticleIDs"][:].astype(np.int64)
    idx = {int(i): k for k, i in enumerate(d["id"])}
    fld = range(2 * N_RIDE, 2 * N_RIDE + N_FIELD)
    for j in fld:
        assert np.linalg.norm(v0[j]) * T_END >= 2 * BOX
        dx = (d["x"][idx[int(i0[j])]] - (x0[j] + v0[j] * T_END) + 0.5 * BOX) % BOX - 0.5 * BOX
        assert np.max(np.abs(dx)) < 0.1, f"field star {i0[j]} is {dx} off its path"
    # on-the-fly FOF/SUBFIND took the stars riding the clumps into groups, in every catalogue (member IDs; the SUBFIND
    # catalogue writes no GroupLenType)
    ride = set(int(i) for i in i0[:2 * N_RIDE])
    dirs = sorted(glob.glob(str(TEST_DIR / f"output_r{nranks}" / "groups_*")))
    assert dirs, "no FOF/SUBFIND catalogue written"
    for g in dirs:
        members = set()
        for c in sorted(glob.glob(g + "/sub_*.hdf5")):
            with h5py.File(c, "r") as F:
                for k in F["IDs"].keys():
                    members.update(F["IDs"][k][:].astype(np.int64).tolist())
        assert ride <= members, f"{g}: {len(ride - members)} of {len(ride)} stars riding the clumps are in no group"


def test_records_restart(built):
    n = default_mpi_ranks(4)
    p1 = _params(TEST_DIR, "rs1.params", OutputDir="output_rs", TimeMax=T_MID)
    _run(TEST_DIR, n, p1, 0, "rs1")
    p2 = _params(TEST_DIR, "rs2.params", OutputDir="output_rs")
    _run(TEST_DIR, n, p2, 1, "rs2")
    last = sorted(glob.glob(str(TEST_DIR / "output_rs" / "snapshot_*.hdf5")))[-1]
    d = _check_snapshot(last, built)
    assert abs(d["t"] - T_END) < 1e-12, d["t"]
    ref = sorted(glob.glob(str(TEST_DIR / f"output_r{n}" / "snapshot_*.hdf5")))
    if ref:
        r = _stars(ref[-1]); a, b = np.argsort(d["id"]), np.argsort(r["id"])
        for k in ("M", "Z", "tf", "Z0"):
            assert np.array_equal(d[k][a], r[k][b]), k


@pytest.mark.parametrize("variant, code, text", [
    (dict(drop=("SingleStarBirthMetallicity",)), 91605, "have no SingleStarBirthMetallicity dataset"),
    (dict(drop=("StellarFormationTime",)), 91603, "have no StellarFormationTime dataset"),
    ("zeroZ", 91606, "have a SingleStarBirthMetallicity of zero or below"),
    ("zeroM", 91609, "have a mass of zero or below"),
], ids=["no_birth_Z", "no_formation_time", "birth_Z_zero", "mass_zero"])
def test_ic_star_stops(built, variant, code, text):
    ic = f"bad_{code}_ics"
    if variant == "zeroZ":
        z = np.append(built["s"]["Z"], 0.0); z[0] = 0.0
        make_ics(TEST_DIR / f"{ic}.hdf5", alter={"SingleStarBirthMetallicity": z})
    elif variant == "zeroM":
        m = np.append(np.float32(built["s"]["M"] / 1e10).astype(np.float64), np.float64(np.float32(1e-9))); m[0] = 0.0
        make_ics(TEST_DIR / f"{ic}.hdf5", alter={"Masses": m})
    else:
        make_ics(TEST_DIR / f"{ic}.hdf5", **variant)
    p = _params(TEST_DIR, f"bad_{code}.params", OutputDir=f"output_bad_{code}", InitCondFile=ic)
    rc, log = _run(TEST_DIR, 2, p, 0, f"bad_{code}", expect_ok=False)
    assert rc != 0 and text in log and str(code) in log, f"expected endrun {code} ({text}); rc {rc}\n" + log[-3000:]
