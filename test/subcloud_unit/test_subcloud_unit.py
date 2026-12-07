"""SUBCLOUD tests T-C1, T-C2, T-C5 (reports/subfind_hbt_study.md section 15; README.md here has the hand tables).

Compiles the kernel test and the standalone driver from this checkout (needs mpicxx and HDF5_HOME) and runs them
serially; the driver runs the same pipeline as GIZMO (structure/subcloud/subcloud_run.h). Results are read with h5py and
with the independent tool subcloud_check.py. Run in a batch job: python3 test/subcloud_unit/test_subcloud_unit.py
(or through pytest). Units: pc, km/s, Msun.
"""
import atexit
import os
import shutil
import subprocess
import sys
import tempfile
from os.path import abspath, dirname, join

import h5py
import numpy as np
import pytest

TEST_DIR = dirname(abspath(__file__))
REPO = abspath(join(TEST_DIR, "..", "..", "src"))
HDF5 = next((p for p in (os.environ.get("HDF5_HOME"), os.environ.get("CONDA_PREFIX"), "/opt/homebrew/opt/hdf5")
             if p and os.path.isfile(join(p, "include", "hdf5.h"))), None)
pytestmark = pytest.mark.skipif(HDF5 is None, reason="HDF5_HOME not set")
G = 4.30091e-3
XH = 0.7
PAR = dict(MinDensityNH=100., MinH2Fraction=0.5, MaxTemperature=0., LinkMode=1, LinkFactor=1.0, LinkMaxPc=10., LinkLengthPc=1.0, MinCells=32, MinMassMsun=100., SearchWholeGroup=0,
           MinSharedFraction=0.1, Lineage=1, ClusterMinFraction=0.5)
PAR_ORDER = ["MinDensityNH", "MinH2Fraction", "MaxTemperature", "LinkMode", "LinkFactor", "LinkMaxPc", "LinkLengthPc", "MinCells", "MinMassMsun", "SearchWholeGroup", "MinSharedFraction", "Lineage",
             "ClusterMinFraction"]
_EXE = {}
_BIN_DIR = None


def build(name):
    global _BIN_DIR
    if name not in _EXE:
        if _BIN_DIR is None:
            _BIN_DIR = tempfile.mkdtemp(prefix="subcloud_unit_bin_")
            atexit.register(shutil.rmtree, _BIN_DIR, True)
        exe = join(_BIN_DIR, name)
        cmd = ["mpicxx", "-std=c++17", "-O2", "-Wall", "-DGIZMO_GPU_FUNCTION=", "-Wno-unknown-pragmas", "-I", REPO, "-I", join(HDF5, "include"), join(TEST_DIR, name + ".cc"), "-o", exe,
               "-L", join(HDF5, "lib"), "-lhdf5", "-Wl,-rpath," + join(HDF5, "lib")]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        assert r.returncode == 0, "Compilation failed:\n%s" % r.stderr
        if "warning" in r.stderr:
            print(r.stderr[:3000])
        _EXE[name] = exe
    return _EXE[name]


def lattice(n, d):
    """the n cubic-lattice points nearest the origin (ties by coordinates), spacing d"""
    k = int(np.ceil((3 * n / (4 * np.pi)) ** (1 / 3))) + 2
    g = np.array([(x, y, z) for x in range(-k, k + 1) for y in range(-k, k + 1) for z in range(-k, k + 1)])
    order = np.lexsort((g[:, 2], g[:, 1], g[:, 0], (g ** 2).sum(1)))
    return g[order[:n]] * float(d)


def rec(pos, mass, id_, child=0, gen=0, typ=0, nh=0., fh2=0., hsml=0., group=0, sub=0, vel=(0., 0., 0.), u=0., temp=50., metal=0.01, birth=0., h=1e-3):
    return dict(pos=tuple(pos), vel=tuple(vel), mass=mass, h=h, u=u, hsml=hsml, nh=nh, fh2=fh2, temp=temp, metal=metal, birth=birth, type=typ, group=group, sub=sub, gen=gen, id=id_, child=child)


def write_input(path, recs, par=None, a=1.0, box=0.0, time=1.0, nsub=3, gfs=(0, 2), shift=0.0):
    """recs in physical pc and km/s; written comoving: x / a + shift wrapped into the box, v_code = a v, radii / a"""
    p = dict(PAR); p.update(par or {})
    n = len(recs)
    pos = np.array([r["pos"] for r in recs], float).reshape(n, 3) / a + shift
    if box > 0:
        pos = np.mod(pos, box)
    f8 = lambda k, s=1.0: (np.array([r[k] for r in recs], float) * s)
    with open(path, "wb") as f:
        np.array([n, nsub, len(gfs)], "<i8").tofile(f)
        np.array([G, 1.0 / a, 0.0, a, box, 1.0, 1.0, time, 1.0 / a - 1.0, XH], "<f8").tofile(f)
        np.array([p[k] for k in PAR_ORDER], "<f8").tofile(f)
        pos.astype("<f8").tofile(f); (np.array([r["vel"] for r in recs], float).reshape(n, 3) * a).astype("<f8").tofile(f)
        for k, s in (("mass", 1.), ("h", 1. / a), ("u", 1.), ("hsml", 1. / a), ("nh", 1.), ("fh2", 1.), ("temp", 1.), ("metal", 1.), ("birth", 1.)):
            f8(k, s).astype("<f8").tofile(f)
        for k in ("type", "group", "sub", "gen"):
            np.array([r[k] for r in recs], "<i8").tofile(f)
        for k in ("id", "child"):
            np.array([r[k] for r in recs], "<u8").tofile(f)
        (1000 + np.arange(nsub)).astype("<u8").tofile(f); np.zeros(nsub, "<u8").tofile(f); np.array(gfs, "<i8").tofile(f)


def run(tmp, name, recs, num, **kw):
    out = join(str(tmp), name); os.makedirs(join(out, "groups_%03d" % num), exist_ok=True)
    inp = join(out, "in_%03d.bin" % num); write_input(inp, recs, **kw)
    r = subprocess.run([build("subcloud_driver"), inp, out, str(num)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    print(r.stdout.strip())
    assert r.returncode == 0, "driver failed:\n%s\n%s" % (r.stdout, r.stderr)
    return out


def tool(*args):
    r = subprocess.run([sys.executable, join(TEST_DIR, "subcloud_check.py")] + [str(a) for a in args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    print(r.stdout.strip())
    assert r.returncode == 0, "check tool failed:\n%s\n%s" % (r.stdout, r.stderr)


def cat(out, num, name="subcloud_tab"):
    return h5py.File(join(out, "groups_%03d" % num, "%s_%03d.hdf5" % (name, num)), "r")


def cloud_of(f, id_, child=0):
    """number of the cloud that has the member (id, child); -1 if none"""
    ids = f["IDs/ParticleIDs"][:]; ch = f["IDs/ParticleChildIDsNumber"][:]; off = f["Cloud/CloudOffset"][:]
    w = np.nonzero((ids == id_) & (ch == child))[0]
    return -1 if w.size == 0 else int(np.searchsorted(off, w[0], side="right") - 1)


def members(f, c):
    o, l = int(f["Cloud/CloudOffset"][c]), int(f["Cloud/CloudLen"][c])
    return set(zip(f["IDs/ParticleIDs"][o:o + l].tolist(), f["IDs/ParticleChildIDsNumber"][o:o + l].tolist()))


def permuted(recs, seed):
    return [recs[i] for i in np.random.RandomState(seed).permutation(len(recs))]


def test_kernels():
    r = subprocess.run([build("test_subcloud_unit")], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    print(r.stdout)
    assert r.returncode == 0, "kernel unit test failed:\n%s\n%s" % (r.stdout, r.stderr)


# T-C2 ------------------------------------------------------------------------------------------------------------
SPHERES = [  # name, cells, cell mass, f_H2, centre, group, subhalo, cloud expected
    ("S1", 2000, 1., 0.9, (0, 0, 0), 0, 0, True), ("S2", 800, 1., 0.9, (60, 0, 0), 0, 0, True), ("S3", 300, 1., 0.9, (0, 60, 0), 0, 1, True),
    ("S4", 100, 1., 0.9, (0, 0, 60), 1, 2, True), ("S5", 40, 3., 0.9, (60, 60, 0), 0, 1, True),
    ("X1", 20, 1., 0.9, (60, 0, 60), 0, 0, False),   # below the cell minimum
    ("X2", 60, 1., 0.1, (0, 60, 60), 0, 0, False),   # below the H2 cut
    ("X3", 50, 1., 0.9, (60, 60, 60), 0, 0, False)]  # 50 Msun: below the mass minimum
D = 0.3


def planted(mixed_s5=False):
    rng = np.random.RandomState(7); recs = []; info = {}
    for k, (name, n, m, fh2, cen, grp, sub, _) in enumerate(SPHERES):
        lat = lattice(n, D); vel = rng.normal(0., 1., (n, 3)); id0 = 100000 * (k + 1)
        for i in range(n):
            s = sub if not (mixed_s5 and name == "S5" and i >= 28) else -1
            recs.append(rec(np.array(cen) + lat[i], m, id0 + i, nh=1000. * (1 + 1. / (1 + i)), fh2=fh2, hsml=2 * D, group=grp, sub=s, vel=vel[i], u=0.5, metal=0.01 * (1 + i % 3)))
        info[name] = dict(id0=id0, n=n, m=m, pos=np.array(cen) + lat, vel=vel, group=grp, sub=sub, metal=0.01 * (1 + np.arange(n) % 3), nh=1000. * (1 + 1. / (1 + np.arange(n))))
    bg = rng.uniform(-30, 90, (5000, 3))
    for i in range(5000):
        recs.append(rec(bg[i], 1., 900000 + i, nh=1., fh2=0., hsml=8., group=0, sub=-1, u=50.))
    lat = lattice(2000, D); stars = dict(inside=[], far=[], s4=[])
    for i in range(30):   # stars inside S1: 0.05 pc from a cell
        recs.append(rec(lat[i] + (0.05, 0, 0), 2., 800000 + i, typ=4, birth=0.5)); stars["inside"].append(800000 + i)
    for i in range(10):   # far from every cloud
        recs.append(rec((30 + 0.1 * i, 30, 30), 2., 810000 + i, typ=4, birth=0.5)); stars["far"].append(810000 + i)
    recs.append(rec((0.05, 0, 60), 2., 820000, typ=4, birth=0.5, group=1, sub=2)); stars["s4"].append(820000)
    return recs, info, stars


def write_clusters(out, num, clusters):
    """a minimal subcluster_tab with the given member-ID lists (what subcluster_read needs)"""
    f = h5py.File(join(out, "groups_%03d" % num, "subcluster_tab_%03d.hdf5" % num), "w"); n = len(clusters); ids = np.array([i for c in clusters for i in c], np.uint64)
    hd = f.create_group("Header")
    for k in ("Time", "Redshift", "BoxSize"):
        hd.attrs[k] = 0.0
    for k, v in (("Nclusters_Total", n), ("Nmembers_Total", ids.size), ("Nmultiples_Total", 0), ("Nhosts_Searched", 0), ("Nhosts_Skipped", 0), ("Ncandidates", 0), ("Ndissolved", 0), ("Ninvalid", 0),
                 ("Nprevious_Clusters", 0), ("Nrecovered", 0)):
        hd.attrs[k] = np.int64(v)
    hd.attrs["PreviousCatalogue"] = np.bytes_("none")
    f.create_group("Parameters"); c = f.create_group("Cluster"); ln = np.array([len(x) for x in clusters], np.int64)
    c["ClusterLen"] = ln; c["ClusterOffset"] = np.concatenate(([0], np.cumsum(ln)[:-1])).astype(np.int64)
    for k in ("ClusterNmultiples", "ClusterHostSubhaloNr", "ClusterHostGroupNr", "ClusterPrevNr", "ClusterTracked"):
        c[k] = np.zeros(n, np.int64)
    for k in ("ClusterMass", "ClusterHalfmassRad", "ClusterVelDisp", "ClusterJacobiRad", "ClusterHostDistance", "ClusterGasMass", "ClusterAgeMean", "ClusterAgeStd", "ClusterAgeMin", "ClusterAgeMax",
              "ClusterMetallicityMean", "ClusterMetallicityStd", "ClusterMetallicityMin", "ClusterMetallicityMax"):
        c[k] = np.zeros(n)
    c["ClusterPos"] = np.zeros((n, 3)); c["ClusterVel"] = np.zeros((n, 3)); c["ClusterMostBoundKey"] = np.zeros((n, 2), np.uint64); c["ClusterHostMostBoundKey"] = np.zeros((n, 2), np.uint64)
    g = f.create_group("IDs"); g["ParticleIDs"] = ids; g["ParticleChildIDsNumber"] = np.zeros(ids.size, np.uint64)
    m = f.create_group("Multiples")
    for k in ("MultipleCluster", "MultipleMemberA", "MultipleMemberB"):
        m[k] = np.zeros(0, np.int64)
    for k in ("MultipleSemiMajorAxis", "MultipleEccentricity", "MultipleEnergy"):
        m[k] = np.zeros(0)
    f.close()


def direct(info):
    """mass, centre of mass, rms radius, 3D dispersion, potential energy (Newtonian pair sum) of a planted sphere"""
    n, m, x, v = info["n"], info["m"], info["pos"], info["vel"]
    mm = np.full(n, m); M = mm.sum(); cm = (mm[:, None] * x).sum(0) / M; vm = (mm[:, None] * v).sum(0) / M
    r2 = ((x - cm) ** 2).sum(1); v2 = ((v - vm) ** 2).sum(1); w = 0.0
    for i in range(n - 1):
        w -= (m * m / np.sqrt(((x[i + 1:] - x[i]) ** 2).sum(1))).sum()
    return M, cm, np.sqrt((mm * r2).sum() / M), np.sqrt((mm * v2).sum() / M), G * w


def check_planted(f, info, stars, expect_host=None, a=1.0, box=0.0, shift=0.0):
    cl = f["Cloud"]; names = [s[0] for s in SPHERES if s[7]]
    assert int(f["Header"].attrs["Nclouds_Total"]) == 5, "expected exactly 5 clouds, found %d" % f["Header"].attrs["Nclouds_Total"]
    nr = {}
    for name in names:
        i = info[name]; c = cloud_of(f, i["id0"]); nr[name] = c
        assert c >= 0, "%s not found" % name
        assert members(f, c) == set((i["id0"] + k, 0) for k in range(i["n"])), "%s: member set differs from the planted cells" % name
        M, cm, rr, sig, w = direct(i)
        assert abs(cl["CloudMass"][c] / M - 1) < 1e-12 and abs(cl["CloudMassH2"][c] / (XH * 0.9 * M) - 1) < 1e-12, "%s mass or H2 mass" % name
        cmc = np.mod(cm / a + shift, box) if box > 0 else cm / a + shift
        d = cl["CloudCM"][c] - cmc
        if box > 0:
            d -= box * np.round(d / box)
        assert np.max(np.abs(d)) < 1e-10 * max(1.0, 1.0 / a), "%s centre of mass off by %g" % (name, np.max(np.abs(d)))
        assert abs(cl["CloudRadius"][c] * a / rr - 1) < 1e-10 and abs(cl["CloudVelDisp"][c] / sig - 1) < 1e-10, "%s radius or dispersion" % name
        assert abs(cl["CloudEnergyPotential"][c] / w - 1) < 1e-9, "%s potential energy %g, direct sum %g" % (name, cl["CloudEnergyPotential"][c], w)
        assert abs(cl["CloudEnergyKinetic"][c] / (0.5 * M * sig ** 2) - 1) < 1e-10 and abs(cl["CloudEnergyThermal"][c] / (0.5 * M) - 1) < 1e-12, "%s kinetic or thermal energy" % name
        assert abs(cl["CloudVirialParameter"][c] / (2 * (0.5 * M * sig ** 2 + 0.5 * M) / -w) - 1) < 1e-9, "%s virial parameter" % name
        assert abs(cl["CloudDensityMax"][c] / 2000. - 1) < 1e-12 and tuple(cl["CloudDensestKey"][c]) == (i["id0"], 0), "%s densest cell" % name
        assert abs(cl["CloudMetallicityMean"][c] / i["metal"].mean() - 1) < 1e-12 and abs(cl["CloudDensityMean"][c] / i["nh"].mean() - 1) < 1e-12 and abs(cl["CloudTemperatureMean"][c] / 50. - 1) < 1e-12, "%s means" % name
        hs = i["sub"] if expect_host is None or name not in expect_host else expect_host[name][0]
        hf = 1.0 if expect_host is None or name not in expect_host else expect_host[name][1]
        assert cl["CloudHostSubhaloNr"][c] == hs and cl["CloudHostGroupNr"][c] == i["group"] and abs(cl["CloudHostMassFraction"][c] - hf) < 1e-12, "%s host %d fraction %g" % (name, cl["CloudHostSubhaloNr"][c], cl["CloudHostMassFraction"][c])
        assert tuple(cl["CloudHostMostBoundKey"][c]) == (1000 + hs, 0), "%s host most-bound key" % name
    i = info["S1"]; M, cm, rr, sig, w = direct(i); R = (3 * i["n"] / (4 * np.pi)) ** (1 / 3) * D
    alpha_uniform = 2 * (0.5 * M * sig ** 2 + 0.5 * M) / (0.6 * G * M * M / R)
    assert abs(cl["CloudVirialParameter"][nr["S1"]] / alpha_uniform - 1) < 0.15, "S1 virial parameter %g, uniform sphere %g" % (cl["CloudVirialParameter"][nr["S1"]], alpha_uniform)
    print("     S1 virial parameter %.4f, uniform-sphere value %.4f" % (cl["CloudVirialParameter"][nr["S1"]], alpha_uniform))
    so, ns = cl["CloudStarOffset"][:], cl["CloudNstars"][:]; sid = f["Stars/ParticleIDs"][:]
    assert set(sid[so[nr["S1"]]:so[nr["S1"]] + ns[nr["S1"]]].tolist()) == set(stars["inside"]) and ns[nr["S1"]] == 30, "stars inside S1"
    assert sid[so[nr["S4"]]:so[nr["S4"]] + ns[nr["S4"]]].tolist() == stars["s4"] and ns.sum() == 31, "star inside S4, none elsewhere"
    assert abs(cl["CloudStellarMass"][nr["S1"]] - 60.) < 1e-12
    return nr


def test_planted_clouds(tmp_path):
    recs, info, stars = planted()
    clusters = [stars["inside"][:20] + stars["far"][:5], stars["inside"][20:24] + stars["far"][5:10], stars["inside"][24:29]]
    out = join(str(tmp_path), "planted"); os.makedirs(join(out, "groups_000")); write_clusters(out, 0, clusters)
    out = run(tmp_path, "planted", recs, 0)
    f = cat(out, 0); nr = check_planted(f, info, stars)
    hd = dict(f["Header"].attrs)
    assert hd["Nselected_InGroups"] == 2000 + 800 + 300 + 100 + 40 + 20 + 50 and hd["Nsets_Searched"] == 3 and hd["Nsets_Skipped"] == 0 and hd["Nlinked_Groups"] == 7 and hd["KeysAtGenerationLimit"] == 0
    assert f["Clusters/ClusterCloudNr"][:].tolist() == [nr["S1"], -1, nr["S1"]] and f["Cloud/CloudNclusters"][nr["S1"]] == 2, "clusters inside: %s" % f["Clusters/ClusterCloudNr"][:]
    tool("structure", out, 0)
    # the same input in another order: identical file
    outp = join(str(tmp_path), "planted_perm"); os.makedirs(join(outp, "groups_000")); write_clusters(outp, 0, clusters)
    run(tmp_path, "planted_perm", permuted(recs, 3), 0)
    tool("same", join(out, "groups_000", "subcloud_tab_000.hdf5"), join(outp, "groups_000", "subcloud_tab_000.hdf5"))
    # comoving coordinates, S1 across the edge of a periodic box
    a, box = 0.5, 1000.0
    outc = run(tmp_path, "planted_comoving", recs, 0, a=a, box=box)
    check_planted(cat(outc, 0), info, stars, a=a, box=box)
    tool("structure", outc, 0)
    # fixed linking length (the cluster finder's FOF kernel): the same clouds
    outf = run(tmp_path, "planted_fixed", recs, 0, par=dict(LinkMode=0, LinkLengthPc=0.5))
    check_planted(cat(outf, 0), info, stars)
    # S5 with 28 cells in subhalo 1 and 12 in no subhalo: one cloud when the whole group is searched, host = subhalo 1 with 0.7 of the mass
    recs_b, info_b, stars_b = planted(mixed_s5=True)
    outb = run(tmp_path, "planted_mixed_group", recs_b, 0, par=dict(SearchWholeGroup=1))
    check_planted(cat(outb, 0), info_b, stars_b, expect_host={"S5": (1, 0.7)})
    assert cat(outb, 0)["Header"].attrs["Nsets_Searched"] == 2
    outd = run(tmp_path, "planted_mixed_host", recs_b, 0)
    print("     reported: the mixed S5 searched per host gives %d clouds (S5 is cut into 28 + 12 cells, both below the minimum)" % cat(outd, 0)["Header"].attrs["Nclouds_Total"])


# T-C5 ------------------------------------------------------------------------------------------------------------
CEN = dict(A=(0, 0, 0), B=(80, 0, 0), C=(160, 0, 0), D=(240, 0, 0), E=(0, 80, 0), F=(80, 80, 0), F2=(160, 80, 0), G=(240, 80, 0), H=(0, 160, 0), I=(80, 160, 0), J=(160, 160, 0))
ID0 = dict(A=1000, B=2000, C=3000, D=4000, E=10000, F=5000, G=6000, H=7000, I=8000, J=9000)
NC = dict(A=40, B=50, C=40, D=40, E=40, F=100, G=40, H=60, I=40, J=40)


def cell(lab, i, mass=4.0, child=0, gen=0):
    return dict(id=ID0[lab] + i, child=child, gen=gen, mass=mass)


def place(centre, cells, on=True):
    lat = lattice(len(cells), 0.5)
    return [rec(np.array(centre) + lat[k], c["mass"], c["id"], child=c["child"], gen=c["gen"], nh=1000. * (1 + 1. / (1 + k)) if on else 1., fh2=0.9, hsml=1.0, u=1.0) for k, c in enumerate(cells)]


def loose(k, c, typ=0, birth=0., nh=1.):
    return rec((400 + 30 * k, 400, 0), c["mass"], c["id"], child=c["child"], gen=c["gen"], typ=typ, nh=nh, fh2=0.9, hsml=1.0, birth=birth)


def sequence():
    """three outputs; keys follow the code's rule: a split or spawn gives the newborn child + 2^generation and raises both generations"""
    c = {lab: [cell(lab, i) for i in range(NC[lab])] for lab in NC}
    c["A"][0]["gen"] = 2; c["A"][1]["gen"] = 1      # X split twice and Y spawned a star before output 0
    xs = dict(id=ID0["A"], child=2, gen=2, mass=12.0)   # X's sibling from its second split (bit 1), outside the cloud at output 0
    old_star = dict(id=ID0["A"] + 1, child=1, gen=1, mass=5.0)
    for i in range(5):
        c["G"][i]["mass"] = 4.5
    out0 = []
    for lab in "ABCDFGHIJ":
        out0 += place(CEN[lab], c[lab])
    out0 += [loose(0, xs), loose(1, old_star, typ=4, birth=0.5)]
    # output 1
    g1 = [dict(x) for x in c["G"][:5]] + [dict(x) for x in c["G"][10:]]
    for x in g1[:5]:
        x["mass"] = 8.5                              # each absorbed one of G[5..9] (4.0), which are gone
    kids = []
    for x in g1[5:10]:                               # G[10..14] split in two halves
        kids.append(dict(id=x["id"], child=x["child"] + (1 << x["gen"]), gen=x["gen"] + 1, mass=2.0)); x["mass"] = 2.0; x["gen"] += 1
    g1 += kids
    hstars = [dict(x) for x in c["H"][:15]]          # whole cells turned into stars: same key
    h1 = [dict(x) for x in c["H"][15:]]
    for k, x in enumerate(h1[:10]):                  # spawned stars: children of their cells; the first is heavier than its cell
        hstars.append(dict(id=x["id"], child=x["child"] + (1 << x["gen"]), gen=x["gen"] + 1, mass=20.0 if k == 0 else 1.0)); x["mass"] = 3.0; x["gen"] += 1
    e1 = c["E"] + [xs]
    out1 = place(CEN["A"], c["A"]) + place(CEN["B"], c["B"] + c["C"]) + place(CEN["D"], c["D"], on=False) + place(CEN["E"], e1) + place(CEN["F"], c["F"][:60]) + place(CEN["F2"], c["F"][60:])
    out1 += place(CEN["G"], g1) + place(CEN["H"], h1) + place(CEN["I"], c["I"][:39]) + place(CEN["J"], c["J"] + c["I"][39:])
    sib_star = dict(id=ID0["A"], child=2 + (1 << 2), gen=3, mass=7.0)   # spawned after output 0 by X's old sibling: no entry (generation rule), A forms 0
    bt = [1.0 if k == 15 else 1.5 for k in range(len(hstars))]        # the 20 Msun star born at the time of output 0 (1.0): counts (star formation runs after the output)
    out1 += [loose(1, old_star, typ=4, birth=0.5), loose(40, sib_star, typ=4, birth=1.5)] + [loose(2 + k, s, typ=4, birth=bt[k]) for k, s in enumerate(hstars)]
    # output 2
    out2 = place(CEN["A"], c["A"] + c["E"]) + place(CEN["B"], c["B"] + c["C"]) + place(CEN["D"], c["D"], on=False) + place(CEN["F"], c["F"][:60], on=False) + place(CEN["F2"], c["F"][60:])
    out2 += place(CEN["G"], g1) + place(CEN["H"], h1) + place(CEN["I"], c["I"][:39]) + place(CEN["J"], c["J"] + c["I"][39:])
    out2 += [loose(0, xs), loose(1, old_star, typ=4, birth=0.5), loose(40, sib_star, typ=4, birth=1.5)] + [loose(2 + k, s, typ=4, birth=bt[k]) for k, s in enumerate(hstars)]
    out2 += [loose(60, dict(id=77777, child=1 << 30, gen=0, mass=1.0))]   # a key at the generation limit: counted in the header
    return [out0, out1, out2]


def links(out, prev, num):
    d = cat(out, prev, "subcloud_desc"); p = cat(out, num, "subcloud_prog")
    return {k: d["Cloud/" + k][:] for k in d["Cloud"]}, {k: p["Cloud/" + k][:] for k in p["Cloud"]}


def near(x, y):
    return abs(x - y) <= 1e-12 * max(abs(y), 1.0)


def test_cloud_trees(tmp_path):
    outs = sequence(); kw = dict(nsub=1, gfs=(0,))
    for num, recs in enumerate(outs):
        out = run(tmp_path, "trees", recs, num, time=1.0 + num, **kw)
        run(tmp_path, "trees_perm", permuted(recs, 11 + num), num, time=1.0 + num, **kw)
    f0, f1, f2 = cat(out, 0), cat(out, 1), cat(out, 2)
    n0 = {lab: cloud_of(f0, ID0[lab]) for lab in "ABCDFGHIJ"}
    n1 = dict(A=cloud_of(f1, ID0["A"]), BC=cloud_of(f1, ID0["B"]), E=cloud_of(f1, ID0["E"]), F1=cloud_of(f1, ID0["F"]), F2=cloud_of(f1, ID0["F"] + 60), G=cloud_of(f1, ID0["G"]), H=cloud_of(f1, ID0["H"] + 15),
              I=cloud_of(f1, ID0["I"]), J=cloud_of(f1, ID0["J"]))
    n2 = dict(AE=cloud_of(f2, ID0["A"]), BC=cloud_of(f2, ID0["B"]), F2=cloud_of(f2, ID0["F"] + 60), G=cloud_of(f2, ID0["G"]), H=cloud_of(f2, ID0["H"] + 15), I=cloud_of(f2, ID0["I"]), J=cloud_of(f2, ID0["J"]))
    counts = [int(f["Header"].attrs["Nclouds_Total"]) for f in (f0, f1, f2)]
    assert counts == [9, 9, 7], "cloud counts %s" % counts
    assert sorted(n0.values()) == list(range(9)) and sorted(n1.values()) == list(range(9)) and sorted(n2.values()) == list(range(7)), "every expected cloud found once: %s %s %s" % (n0, n1, n2)
    assert cloud_of(f1, ID0["C"]) == n1["BC"] and cloud_of(f1, ID0["D"]) == -1 and cloud_of(f1, ID0["A"], 2) == n1["E"] and cloud_of(f1, ID0["I"] + 39) == n1["J"] and cloud_of(f2, ID0["E"]) == n2["AE"]
    m1 = f1["Cloud/CloudMass"][:]
    assert near(m1[n1["E"]], 172.) and near(m1[n1["G"]], 162.5) and near(m1[n1["H"]], 170.) and near(m1[n1["BC"]], 360.) and near(m1[n1["J"]], 164.) and f1["Cloud/CloudLen"][n1["G"]] == 40
    # links 0 -> 1 against the hand table (README.md)
    d, p = links(out, 0, 1)
    exp_desc = dict(A=("A", 160.), B=("BC", 200.), C=("BC", 160.), D=(None, 0.), F=("F1", 240.), G=("G", 142.5), H=("H", 170.), I=("I", 156.), J=("J", 160.))
    for lab, (to, s) in exp_desc.items():
        assert d["DescCloudNr"][n0[lab]] == (n1[to] if to else -1) and near(d["DescSharedMass"][n0[lab]], s), "descendant of %s: %d, shared %g" % (lab, d["DescCloudNr"][n0[lab]], d["DescSharedMass"][n0[lab]])
    exp_prog = dict(A=("A", 160.), BC=("B", 200.), E=(None, 0.), F1=("F", 240.), F2=("F", 160.), G=("G", 142.5), H=("H", 170.), I=("I", 156.), J=("J", 160.))
    for lab, (frm, s) in exp_prog.items():
        assert p["ProgCloudNr"][n1[lab]] == (n0[frm] if frm else -1) and near(p["ProgSharedMass"][n1[lab]], s) and f1["Cloud/CloudPrevNr"][n1[lab]] == p["ProgCloudNr"][n1[lab]], "progenitor of %s: %d, shared %g" % (
            lab, p["ProgCloudNr"][n1[lab]], p["ProgSharedMass"][n1[lab]])
    lo, hi = sorted((n0["B"], n0["C"]))
    assert p["FirstProgCloudNr"][n1["BC"]] == lo and d["NextProgCloudNr"][lo] == hi and d["NextProgCloudNr"][hi] == -1, "progenitor chain of the merger"
    lo, hi = sorted((n1["F1"], n1["F2"]))
    assert d["FirstDescCloudNr"][n0["F"]] == lo and p["NextDescCloudNr"][lo] == hi and p["NextDescCloudNr"][hi] == -1, "descendant chain of the fragmentation"
    assert p["FirstProgCloudNr"][n1["E"]] == -1 and d["FirstDescCloudNr"][n0["D"]] == -1
    exp_sf = dict(A=0., B=0., C=0., D=0., F=0., G=0., H=89., I=0., J=0.); exp_gas = dict(A=160., B=200., C=160., D=160., F=400., G=142.5, H=170., I=160., J=160.)
    for lab in exp_sf:
        assert near(d["StellarMassFormed"][n0[lab]], exp_sf[lab]) and near(d["GasMassSurviving"][n0[lab]], exp_gas[lab]), "%s: stellar mass formed %g, gas surviving %g" % (lab, d["StellarMassFormed"][n0[lab]], d["GasMassSurviving"][n0[lab]])
    h1 = dict(f1["Header"].attrs)
    assert h1["MembersLinkedByAncestor"] == 5 and h1["MembersLinkedByOwnKey"] == 390 and h1["Nprevious_Clouds"] == 9 and h1["KeysAtGenerationLimit"] == 0, "members by ancestor %d, by own key %d" % (h1["MembersLinkedByAncestor"], h1["MembersLinkedByOwnKey"])
    # links 1 -> 2
    d, p = links(out, 1, 2)
    exp_desc = dict(A=("AE", 160.), E=("AE", 160.), BC=("BC", 360.), F1=(None, 0.), F2=("F2", 160.), G=("G", 162.5), H=("H", 170.), I=("I", 156.), J=("J", 164.))
    for lab, (to, s) in exp_desc.items():
        assert d["DescCloudNr"][n1[lab]] == (n2[to] if to else -1) and near(d["DescSharedMass"][n1[lab]], s), "descendant of %s (1 -> 2): %d, shared %g" % (lab, d["DescCloudNr"][n1[lab]], d["DescSharedMass"][n1[lab]])
    exp_prog = dict(AE=("E", 160.), BC=("BC", 360.), F2=("F2", 160.), G=("G", 162.5), H=("H", 170.), I=("I", 156.), J=("J", 164.))   # AE: equal shared mass, E is the more massive previous cloud
    for lab, (frm, s) in exp_prog.items():
        assert p["ProgCloudNr"][n2[lab]] == n1[frm] and near(p["ProgSharedMass"][n2[lab]], s), "progenitor of %s (1 -> 2): %d, shared %g" % (lab, p["ProgCloudNr"][n2[lab]], p["ProgSharedMass"][n2[lab]])
    assert np.all(d["StellarMassFormed"] == 0) and f2["Header"].attrs["MembersLinkedByAncestor"] == 0 and f2["Header"].attrs["KeysAtGenerationLimit"] == 1
    for num in range(3):
        tool("structure", out, num)
        for name in ["subcloud_tab"] + (["subcloud_prog"] if num else []) + (["subcloud_desc"] if num < 2 else []):
            tool("same", join(out, "groups_%03d" % num, "%s_%03d.hdf5" % (name, num)), join(str(tmp_path), "trees_perm", "groups_%03d" % num, "%s_%03d.hdf5" % (name, num)))
    # control: with the lineage rule off the split children and the spawned stars are lost
    for num, recs in enumerate(outs[:2]):
        outn = run(tmp_path, "trees_nolineage", recs, num, time=1.0 + num, par=dict(Lineage=0), **kw)
    dn = cat(outn, 0, "subcloud_desc"); g0 = cloud_of(cat(outn, 0), ID0["G"]); h0 = cloud_of(cat(outn, 0), ID0["H"])
    assert near(dn["Cloud/DescSharedMass"][g0], 132.5) and near(dn["Cloud/StellarMassFormed"][h0], 60.), "control without lineage: G shared %g, H stars %g" % (dn["Cloud/DescSharedMass"][g0], dn["Cloud/StellarMassFormed"][h0])
    # T-C5b: catalogue-only output (number >= 1000 in hbt_catalogues.txt, TimeBetOnTheFlySubfind) between snapshots 0 and 1:
    # 0 -> 1000 -> 1 must chain through 1000 without overwriting subcloud_desc_000 or double-counting stars formed before 1000
    outc = join(str(tmp_path), "trees_cadence"); os.makedirs(outc, exist_ok=True)
    for num, t, recs in ((0, 1.0, outs[0]), (1000, 2.0, outs[1]), (1, 3.0, outs[2]), (1001, 4.0, outs[2])):
        with open(join(outc, "hbt_catalogues.txt"), "a") as idx_f:
            idx_f.write("%d %.17g\n" % (num, t))
        run(tmp_path, "trees_cadence", recs, num, time=t, **kw)
    # also append a stale later-time entry (e.g. from an earlier run before a restart) and re-run 1 at t = 3.0: must ignore >= t
    with open(join(outc, "hbt_catalogues.txt"), "a") as idx_f:
        idx_f.write("2 5.0\n1000 2.0\n")   # duplicate number 1000 (last entry wins) + future number 2 (ignored at t = 3.0)
    run(tmp_path, "trees_cadence", outs[2], 1, time=3.0, **kw)
    fc0, fc1000, fc1 = cat(outc, 0), cat(outc, 1000), cat(outc, 1)
    pc1000 = fc1000["Header"].attrs["PreviousCatalogue"]; pc1 = fc1["Header"].attrs["PreviousCatalogue"]
    pc1000 = pc1000.decode() if isinstance(pc1000, bytes) else str(pc1000)
    pc1 = pc1.decode() if isinstance(pc1, bytes) else str(pc1)
    assert pc1000 == "subcloud_tab_000.hdf5" and pc1 == "subcloud_tab_1000.hdf5", "cadence previous: %s, %s" % (pc1000, pc1)
    d0 = cat(outc, 0, "subcloud_desc"); d1000 = cat(outc, 1000, "subcloud_desc"); p1 = cat(outc, 1, "subcloud_prog")
    assert int(d0["Header"].attrs["DescendantCatalogueNumber"]) == 1000, "subcloud_desc_000 overwritten: %d" % d0["Header"].attrs["DescendantCatalogueNumber"]
    assert int(d1000["Header"].attrs["DescendantCatalogueNumber"]) == 1 and int(p1["Header"].attrs["ProgenitorCatalogueNumber"]) == 1000
    assert near(d0["Cloud/StellarMassFormed"][cloud_of(fc0, ID0["H"])], 89.) and np.all(d1000["Cloud/StellarMassFormed"][:] == 0.)


if __name__ == "__main__":
    import tempfile
    assert HDF5, "HDF5_HOME not set"
    fails = 0
    for t in (test_kernels, test_planted_clouds, test_cloud_trees):
        try:
            if t is test_kernels:
                t()
            else:
                t(tempfile.mkdtemp(prefix="subcloud_", dir=os.environ.get("SUBCLOUD_TEST_TMP")))
            print("TEST PASS %s" % t.__name__)
        except AssertionError as e:
            fails += 1
            print("TEST FAIL %s: %s" % (t.__name__, e))
    print("%d tests failed" % fails)
    sys.exit(1 if fails else 0)
