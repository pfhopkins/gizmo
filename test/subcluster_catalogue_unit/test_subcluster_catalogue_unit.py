"""Unit tests (T-F1 to T-F6 of the SUBCLUSTER plan) for the catalogue file subcluster_tab_NNN.hdf5, the member
statistics, the tracking of the previous output's clusters and the standalone driver.

Needs HDF5 (environment variable HDF5_HOME, as set by the hdf5-mpi module). Compiles the drivers from this checkout
and runs them serially. No GIZMO build or simulation is needed.
"""

import os
import random
import struct
import subprocess
from os.path import abspath, dirname, join

import pytest

TEST_DIR = dirname(abspath(__file__))
REPO = abspath(join(TEST_DIR, "..", "..", "src"))
HDF5 = next((p for p in (os.environ.get("HDF5_HOME"), os.environ.get("CONDA_PREFIX"), "/opt/homebrew/opt/hdf5")
             if p and os.path.isfile(join(p, "include", "hdf5.h"))), None)
pytestmark = pytest.mark.skipif(HDF5 is None, reason="HDF5_HOME not set")
G = 4.30091e-3


def build(name, tmp_path):
    exe = str(tmp_path / name)
    cmd = ["mpicxx", "-std=c++17", "-O2", "-Wall", "-DGIZMO_GPU_FUNCTION=", "-Wno-unknown-pragmas", "-I", REPO, "-I", join(HDF5, "include"), join(TEST_DIR, name + ".cc"), "-o", exe,
           "-L", join(HDF5, "lib"), "-lhdf5", "-Wl,-rpath," + join(HDF5, "lib")]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert result.returncode == 0, "Compilation failed:\n%s" % result.stderr
    return exe


def test_subcluster_catalogue_unit(tmp_path):
    exe = build("test_subcluster_catalogue_unit", tmp_path)
    result = subprocess.run([exe, str(tmp_path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, cwd=TEST_DIR)
    print(result.stdout)
    assert result.returncode == 0, "subcluster catalogue unit test failed:\n%s\n%s" % (result.stdout, result.stderr)


def clump(rng, n, centre, first_id, sigma=0.3):
    """n cold stars of 1 Msun (ages 10..10+n-1, metallicity 0.01) as rows (pos, vel, mass, h, type, key, age, met)"""
    return [([centre[0] + rng.gauss(0, sigma), centre[1] + rng.gauss(0, sigma), centre[2] + rng.gauss(0, sigma)], [0.0, 0.0, 0.0], 1.0, 0.28, 4, (first_id + i) << 32, 10.0 + i, 0.01)
            for i in range(n)]


def write_hosts(path, hosts, a=1.0, box=0.0, shift=0.0):
    """hosts: list of (subhalo_nr, group_nr, mostbound_key, centre, rows), rows in physical pc and km/s.
    Written comoving: x_c = x / a + shift wrapped into box, v_code = a v (fac_vel_to_phys = 1 / a), h_c = h / a; pc = 1 physical."""
    def xc(x):
        y = x / a + shift
        return y - box if (box > 0 and y >= box) else y
    with open(path, "wb") as f:
        f.write(struct.pack("<q8d", len(hosts), G, 1.0 / a, 0.0, a, box, 1.0, a, 1.0 / a - 1.0))
        for sub, grp, mb, cen, rows in hosts:
            n = len(rows)
            f.write(struct.pack("<3qQ3d", sub, grp, n, mb, *[xc(c) for c in cen]))
            f.write(struct.pack("<%dd" % (3 * n), *[xc(x) for r in rows for x in r[0]])); f.write(struct.pack("<%dd" % (3 * n), *[a * x for r in rows for x in r[1]]))
            f.write(struct.pack("<%dd" % n, *[r[2] for r in rows])); f.write(struct.pack("<%dd" % n, *[r[3] / a for r in rows])); f.write(struct.pack("<%dd" % n, *([0.0] * n)))
            f.write(struct.pack("<%dq" % n, *[r[4] for r in rows])); f.write(struct.pack("<%dQ" % n, *[r[5] for r in rows]))
            f.write(struct.pack("<%dd" % n, *[r[6] for r in rows])); f.write(struct.pack("<%dd" % n, *[r[7] for r in rows]))


def run_driver(exe, hosts, out, prev):
    result = subprocess.run([exe, hosts, out, prev], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert result.returncode == 0, result.stdout + result.stderr
    lines = result.stdout.splitlines()
    head = lines[0].split(); summary = {head[i]: int(head[i + 1]) for i in range(0, len(head), 2)}
    clusters = []
    for ln in lines:
        if ln.startswith("C "):
            w = ln.split(); clusters.append({w[i]: w[i + 1] for i in range(2, len(w) - 1) if not w[i].lstrip("-").replace(".", "").replace("e", "").replace("+", "").isdigit()})
            clusters[-1]["age"] = [float(x) for x in w[w.index("age") + 1:w.index("age") + 5]]
    assert lines[-1].startswith("ROUNDTRIP ok"), lines[-1]
    return summary, clusters, [ln.split() for ln in lines if ln.startswith("P ")]


def test_subcluster_catalogue_driver(tmp_path):
    """T-F6: a subhalo host with a clump of 40 stars, a group-diffuse host with a clump of 25, a host of 6 stars
    (below the threshold); then a second output in which the two clumps have moved, with the first file as previous."""
    exe = build("subcluster_catalogue_driver", tmp_path)
    rng = random.Random(5)
    dm = [([rng.uniform(-20, 20), rng.uniform(-20, 20), rng.uniform(-20, 20)], [0.0, 0.0, 0.0], 1.0e4, 1.0, 1, (900 + i) << 32, 0.0, 0.0) for i in range(30)]
    a, b, c = clump(rng, 40, [50.0, 0.0, 0.0], 100), clump(rng, 25, [0.0, 80.0, 0.0], 200), clump(rng, 6, [0.0, 0.0, 300.0], 300)
    mb7, mb9 = (4242 << 32) + 1, 4343 << 32
    h1 = str(tmp_path / "hosts1.bin"); o1 = str(tmp_path / "subcluster_tab_001.hdf5")
    write_hosts(h1, [(7, 3, mb7, [0.0, 0.0, 0.0], a + dm), (-1, 3, mb7, [0.0, 0.0, 0.0], b), (9, 4, mb9, [0.0, 0.0, 300.0], c)])
    summary, cl, _ = run_driver(exe, h1, o1, "none")
    assert summary["hosts"] == 3 and summary["searched"] == 2 and summary["skipped"] == 1 and summary["clusters"] == 2 and summary["members"] == 65 and summary["previous"] == 0, summary
    assert [(c_["len"], c_["hostsub"], c_["hostgroup"], c_["prev"], c_["tracked"]) for c_ in cl] == [("40", "7", "3", "-1", "0"), ("25", "-1", "3", "-1", "0")], cl
    # ages 10..49 with equal masses: mean 29.5, min 10, max 49; std sqrt((40^2 - 1) / 12)
    assert abs(cl[0]["age"][0] - 29.5) < 1e-8 and abs(cl[0]["age"][1] - ((40 ** 2 - 1) / 12.0) ** 0.5) < 1e-8 and cl[0]["age"][2:] == [10.0, 49.0], cl[0]["age"]
    assert abs(float(cl[0]["hostdist_phys"]) - 50.0) < 1.5 and float(cl[0]["rjacobi_phys"]) > 0
    # the same hosts with moving clumps (bulk 3 km/s), written comoving at a = 0.25 across a periodic edge: same physical results
    def boosted(rows, v):
        return [(r[0], [r[1][0] + v[0], r[1][1] + v[1], r[1][2] + v[2]]) + r[2:] for r in rows]
    hosts_v = [(7, 3, mb7, [0.0, 0.0, 0.0], boosted(a, [3.0, 0.0, 0.0]) + dm), (-1, 3, mb7, [0.0, 0.0, 0.0], b), (9, 4, mb9, [0.0, 0.0, 300.0], c)]
    hp, hc = str(tmp_path / "hosts_p.bin"), str(tmp_path / "hosts_c.bin")
    write_hosts(hp, hosts_v); write_hosts(hc, hosts_v, a=0.25, box=4000.0, shift=3900.0)
    sump, clp, _ = run_driver(exe, hp, str(tmp_path / "p.hdf5"), "none"); sumc, clc, _ = run_driver(exe, hc, str(tmp_path / "c.hdf5"), "none")
    assert sump["multiples"] == sumc["multiples"]   # the cold clumps may hold an isolated bound pair; the count must not depend on the coordinates
    assert len(clp) == 2 and len(clc) == 2
    for x, y in zip(clp, clc):
        assert x["len"] == y["len"] and x["hostsub"] == y["hostsub"]
        for k in ("mass", "rhalf_phys", "sigma", "hostdist_phys", "rjacobi_phys"):
            assert abs(float(x[k]) - float(y[k])) <= 1e-8 * max(abs(float(x[k])), 1e-30), (k, x[k], y[k])
    assert float(clp[0]["rhalf_phys"]) > 0.1 and float(clp[0]["sigma"]) < 1.0   # cold clump: the bulk velocity is not in the dispersion
    # independent read of the comoving file: dataset names, shapes, units
    h5py = pytest.importorskip("h5py")
    with h5py.File(str(tmp_path / "c.hdf5"), "r") as f:
        assert f["Header"].attrs["Nclusters_Total"] == 2 and f["Header"].attrs["Nmembers_Total"] == 65 and abs(f["Header"].attrs["Time"] - 0.25) < 1e-15
        assert list(f["Cluster/ClusterLen"][...]) == [40, 25] and list(f["Cluster/ClusterOffset"][...]) == [0, 40]
        assert list(f["Cluster/ClusterHostSubhaloNr"][...]) == [7, -1] and list(f["Cluster/ClusterHostGroupNr"][...]) == [3, 3]
        assert f["Cluster/ClusterHostMostBoundKey"][...].tolist() == [[4242, 1], [4242, 1]]
        assert abs(f["Cluster/ClusterMass"][0] - 40.0) < 1e-12 and abs(f["Cluster/ClusterAgeMean"][0] - 29.5) < 1e-12 and abs(f["Cluster/ClusterMetallicityMean"][0] - 0.01) < 1e-15
        assert sorted(f["IDs/ParticleIDs"][:40].tolist()) == list(range(100, 140)) and sorted(f["IDs/ParticleIDs"][40:].tolist()) == list(range(200, 225)) and not f["IDs/ParticleChildIDsNumber"][...].any()
        assert f["Cluster/ClusterMostBoundKey"][0, 0] == f["IDs/ParticleIDs"][0] and f["Cluster/ClusterMostBoundKey"][1, 0] == f["IDs/ParticleIDs"][40]
        # lengths comoving: physical half-mass radius = file value * a; velocity physical: bulk 3 km/s in x
        assert abs(f["Cluster/ClusterHalfmassRad"][0] * 0.25 - float(clp[0]["rhalf_phys"])) < 1e-8 and abs(f["Cluster/ClusterVel"][0, 0] - 3.0) < 1e-9
        assert abs(f["Cluster/ClusterPos"][0, 0] - (50.0 / 0.25 + 3900.0 - 4000.0)) < 3.0 / 0.25 and f["Multiples/MultipleCluster"].shape == (sump["multiples"],)
        assert abs(f["Parameters"].attrs["LinkLengthPhysical"] - 1.0) < 1e-15 and f["Parameters"].attrs["MinStars"] == 10
    # second output: same stars (same keys), clumps shifted; clump a has lost 20 stars, so the numbering changes; file 1 is the previous catalogue
    def moved(rows, d):
        return [([r[0][0] + d[0], r[0][1] + d[1], r[0][2] + d[2]],) + r[1:] for r in rows]
    h2 = str(tmp_path / "hosts2.bin"); o2 = str(tmp_path / "subcluster_tab_002.hdf5")
    write_hosts(h2, [(7, 3, mb7, [0.0, 0.0, 0.0], moved(b, [5.0, 0.0, 0.0]) + moved(a[:20], [0.0, 3.0, 0.0]) + dm)])
    summary, cl, prev = run_driver(exe, h2, o2, o1)
    assert summary["clusters"] == 2 and summary["previous"] == 2 and summary["matched_stars"] == 45 and summary["recovered"] == 0 and summary["lost"] == 0, summary
    assert [(c_["len"], c_["prev"]) for c_ in cl] == [("25", "1"), ("20", "0")], cl
    assert [(p[1], p[5]) for p in prev] == [("0", "1"), ("1", "0")], prev
    # T-F8: a previous catalogue written by a version without one of today's parameters is still read (the parameter reads as not-a-number)
    import shutil
    o1old = str(tmp_path / "old_001.hdf5"); shutil.copy(o1, o1old)
    with h5py.File(o1old, "r+") as f:
        names = sorted(f["Parameters"].attrs.keys()); assert len(names) > 3
        del f["Parameters"].attrs[names[-1]]
    summary_old, cl_old, prev_old = run_driver(exe, h2, str(tmp_path / "subcluster_tab_002_old.hdf5"), o1old)
    assert summary_old["previous"] == 2 and summary_old["matched_stars"] == 45, summary_old
    assert [(c_["len"], c_["prev"]) for c_ in cl_old] == [("25", "1"), ("20", "0")] and [(p[1], p[5]) for p in prev_old] == [("0", "1"), ("1", "0")]
