"""The groups of stars that KETJU_REGULARIZATION finds in every step (TEST_KETJU_REGION_LOG), against a search over all pairs done here with
other formulas. The tests are skipped where MSTAR is not installed (scripts/get_ketju.sh)."""
import re
import shutil
import subprocess
from os import path

import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components

from gizmo.test import build_and_run_test, parse_params, variant_suffix
from make_ketju_regions_ics import BOX, G, H0, R, omega_matter, write_ics

TEST_NAME = "ketju_regions"
TEST_DIR = path.dirname(path.abspath(__file__))
PARAMS = parse_params(path.join(TEST_DIR, f"{TEST_NAME}.params"))
MIN_MASS = float(PARAMS["KetjuMinStarMass"])
A_BEGIN = 5e-4  # comoving run: the box has the matter density, and the stars at 9 R recede as fast as they attract each other


@pytest.fixture(scope="module", autouse=True)
def mstar():
    asked = subprocess.run(["make", "-s", "--no-print-directory", "-C", "src", "CONFIGVARS=KETJU_REGULARIZATION", "ketju-path"], capture_output=True, text=True)
    assert "KETJU_OK=" in asked.stdout, asked.stdout + asked.stderr
    if "KETJU_OK='1'" not in asked.stdout:
        pytest.skip("no MSTAR install: run scripts/get_ketju.sh")


def hubble(a):
    om = omega_matter(A_BEGIN)
    return H0 * np.sqrt(om / a**3 + 1 - om)


def run(name, periodic, comoving, ranks=4, shuffle=None, params=None):
    """runs GIZMO; returns the stars of the IC file and the log, which is kept as test_ketju_regions_run_<name>.out"""
    flags = ("BOX_PERIODIC",) if periodic else ()
    stars = write_ics(path.join(TEST_DIR, f"{TEST_NAME}_ics.hdf5"), A_BEGIN if comoving else None, periodic, shuffle)
    params = dict(params or {})
    if comoving:
        # the largest step a hair above an eighth of the run: rounded, it would fall below 2^57 time ticks and be halved for every star
        om, dlna = omega_matter(A_BEGIN), hubble(A_BEGIN) * float(PARAMS["MaxSizeTimestep"])
        end = A_BEGIN * np.exp(dlna * float(PARAMS["TimeMax"]) / float(PARAMS["MaxSizeTimestep"]))
        params.update(ComovingIntegrationOn=1, TimeBegin=A_BEGIN, TimeMax=repr(float(end)), TimeOfFirstSnapshot=A_BEGIN, TimeBetSnapshot=1.5, TimeBetStatistics=1,
                      MaxSizeTimestep=repr(float(dlna * (1 + 1e-9))), Omega0=repr(float(om)), OmegaLambda=repr(float(1 - om)), OmegaBaryon=0, BoxSize=repr(BOX / A_BEGIN))
        params.update({k: repr(float(v) / A_BEGIN) for k, v in PARAMS.items() if re.fullmatch(r"Softening_Type\d", k)})
    build_and_run_test(TEST_NAME, ranks, 1, extra_config_flags=flags, param_overrides=params)
    kept = shutil.copy(path.join(TEST_DIR, f"test_{TEST_NAME}{variant_suffix(flags)}.out"), path.join(TEST_DIR, f"test_{TEST_NAME}_run_{name}.out"))
    with open(kept) as f:
        return stars, f.read()


def searches(log):
    """per search: time, stars (ID, task, mass, position, velocity) and regions (lists of IDs) in the order of the log"""
    found = []
    for line in log.splitlines():
        w = line.split()
        if line.startswith("KETJU_SEARCH "):
            found.append(dict(ti=int(w[1]), time=float(w[2]), n=(int(w[3]), int(w[4])), stars=[], regions=[]))
        elif line.startswith("KETJU_CENTER "):
            found[-1]["stars"].append([float(q) for q in w[1:]])
        elif line.startswith("KETJU_MEMBER "):
            if int(w[1]) == len(found[-1]["regions"]):
                found[-1]["regions"].append([])
            found[-1]["regions"][int(w[1])].append(int(w[2]))
    for s in found:
        s["stars"] = np.array(s["stars"])
        assert (len(s["stars"]), len(s["regions"])) == s["n"], "the log is not complete"
    return found


def pairs(m, x, v, box, a=None, flow=True):
    """for all pairs: separation and the reasons to join them, from the semi-major axis and the eccentricity vector. x, v and box (None: open)
    as the code holds them: in a comoving run the comoving box, the same at all times"""
    s = a or 1.0
    d = x[:, None] - x[None]; shift = np.abs(d).max(-1)
    if box:
        d -= box * np.round(d / box)
    d = d * s; w = (v[:, None] - v[None]) / s + (hubble(a) * d if a and flow else 0)
    r = np.sqrt((d**2).sum(-1)); mu = G * (m[:, None] + m[None]); np.fill_diagonal(r, np.inf)
    speed2 = (w**2).sum(-1)
    semi_major = 1 / (2 / r - speed2 / mu)  # negative if not bound
    ecc = np.linalg.norm(np.cross(w, np.cross(d, w)) / mu[..., None] - d / r[..., None], axis=-1)
    pericentre = (np.cross(d, w)**2).sum(-1) / mu / (1 + ecc)
    with np.errstate(divide="ignore"):
        soon = r / np.sqrt(speed2) < 16 * R / np.sqrt(2 * mu / (16 * R))
    near, tight = r < R, (semi_major > 0) & (semi_major < R)
    passing = (r < 16 * R) & (pericentre < R) & soon & ~near & ~tight
    return dict(r=r, shift=shift, near=near, tight=tight & ~near, passing=passing, join=near | tight | passing,
                only_pericentre=(r < 16 * R) & (pericentre >= R) & soon & ~near & ~tight, only_soon=(r < 16 * R) & (pericentre < R) & ~soon & ~near & ~tight)


def groups(ids, join):
    n, label = connected_components(join)
    order = np.argsort(label, kind="stable"); cut = np.flatnonzero(np.diff(label[order])) + 1
    return [q for q in np.split(order, cut) if len(q) > 1]


@pytest.mark.parametrize("periodic, comoving", [(True, False), (True, True), (False, False)], ids=["periodic", "comoving", "open"])
def test_regions(periodic, comoving):
    (ids, m, x, v), log = run("comoving" if comoving else "periodic" if periodic else "open", periodic, comoving)
    found = searches(log)
    assert len(found) >= 8

    # the first search is given the heavy stars of the IC file, as they are there
    heavy = np.flatnonzero(m >= MIN_MASS); heavy = heavy[np.argsort(ids[heavy])]
    s = found[0]["stars"]
    assert sorted(s[:, 0]) == sorted(ids[heavy]), "not the stars above KetjuMinStarMass"
    s = s[np.argsort(s[:, 0])]; size = BOX / (A_BEGIN if comoving else 1); box = size if periodic else None
    dx = s[:, 3:6] - x[heavy]
    if periodic:
        dx -= box * np.round(dx / box)
    given = dict(mass=np.abs(s[:, 2] / m[heavy] - 1).max(), position=np.abs(dx).max() / size, velocity=np.abs(s[:, 6:9] - v[heavy]).max() / np.abs(v).max())
    assert {k: e for k, e in given.items() if not e < 1e-13} == {}

    # later searches: where a step of the largest size starts, every star starts one (time bins), so the centres are all heavy stars of the file
    largest = (1 << 60) // round(float(PARAMS["TimeMax"]) / float(PARAMS["MaxSizeTimestep"]))  # TIMEBASE 2^60 (declarations/typedefs.h)
    synced = [q for q in found if q["ti"] % largest == 0]
    assert all(set(q["stars"][:, 0]) <= set(ids[heavy]) for q in found), "a centre that is not a heavy star of the file"
    assert len(synced) >= 8 and all(sorted(q["stars"][:, 0]) == sorted(ids[heavy]) for q in synced), "not all heavy stars where every step starts"

    sets, links = [], []
    for q in found:
        s = q["stars"]; a = q["time"] if comoving else None
        p = pairs(s[:, 2], s[:, 3:6], s[:, 6:9], box, a); expected = [set(s[g, 0].astype(int)) for g in groups(s[:, 0], p["join"])]
        assert sorted(map(sorted, q["regions"])) == sorted(map(sorted, expected)), f"other regions than the search over all pairs at time {q['time']}"
        assert list(s[:, 0]) == sorted(s[:, 0]) and q["regions"] == sorted(map(sorted, q["regions"])), "not in the order of the IDs"
        sets.append(sorted(map(sorted, expected))); links.append(p)

    # the problem contains what it is meant to test
    p, s = links[0], found[0]["stars"]; member = groups(s[:, 0], p["join"])
    count = {k: int(p[k].sum()) // 2 for k in ("near", "tight", "passing", "only_pericentre", "only_soon")}
    count.update(longest=max(p["r"][np.ix_(g, g)][~np.eye(len(g), dtype=bool)].max() for g in member if len(g) >= 20) / R, across_tasks=sum(len(set(s[g, 1])) > 1 for g in member),
                 across_edge=int((p["join"] & (p["shift"] > size / 2)).sum()) // 2, fewest=min(len(q["stars"]) for q in found), searches=len(found), stars=len(s), regions=len(member))
    still = pairs(s[:, 2], s[:, 3:6], s[:, 6:9], box, A_BEGIN if comoving else None, flow=False)
    count.update(hubble_flow=int((p["join"] & ~still["join"]).sum()) // 2, at_rest=int((p["join"] & (p["r"] > R) & (np.abs(s[:, None, 6:9] - s[None, :, 6:9]).max(-1) == 0)).sum()) // 2)
    print(f"RESULT ketju_regions periodic {int(periodic)} comoving {int(comoving)}:", ", ".join(f"{k} {c:.4g}" for k, c in {**count, **given}.items()))
    least = dict(near=5, tight=5, passing=5, only_pericentre=1, only_soon=1, longest=16, across_tasks=1, across_edge=int(periodic), hubble_flow=int(comoving), at_rest=1)
    assert {k: count[k] for k in least if count[k] < least[k]} == {}
    assert count["fewest"] < count["stars"] and any(q != sets[0] for q in sets)


def test_no_star_is_heavy_enough():
    """KetjuMinStarMass 0: no star can be in a region, and nothing is searched"""
    _, log = run("no_star", True, False, params={"KetjuMinStarMass": 0})
    assert "Final time=" in log and "KETJU_SEARCH" not in log
