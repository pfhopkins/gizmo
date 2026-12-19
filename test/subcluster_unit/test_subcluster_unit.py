"""Unit tests (T-S1 to T-S7 of the SUBFIND-HBT / SUBCLUSTER plan) for structure/subcluster: stars-only FOF, multiples,
cluster search with unbinding, gas in the binding energy, properties. Compiles the drivers from this checkout and runs
them serially. No GIZMO build or simulation is needed.
"""

import os
import random
import re
import struct
import subprocess
from os.path import abspath, dirname, join

TEST_DIR = dirname(abspath(__file__))
REPO = abspath(join(TEST_DIR, "..", ".."))


def build(name):
    exe = join(TEST_DIR, name)
    cmd = ["mpicxx", "-std=c++17", "-O2", "-Wall", "-Wno-unknown-pragmas", "-I", REPO, join(TEST_DIR, name + ".cc"), "-o", exe]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert result.returncode == 0, "Compilation failed:\n%s" % result.stderr
    return exe


def test_subcluster_unit():
    exe = build("test_subcluster_unit")
    result = subprocess.run([exe], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, cwd=TEST_DIR)
    print(result.stdout)
    assert result.returncode == 0, "subcluster unit test failed:\n%s\n%s" % (result.stdout, result.stderr)


def test_makefile_lists_finder_headers():
    """Objects are rebuilt when a header of INCL changes: every header of the finders (structure/hbt, subcluster, subcloud) must be listed there."""
    makefile = open(join(REPO, "Makefile")).read()
    incl = makefile[re.search(r"\nINCL\s*\+=", makefile).start():]; incl = incl[:incl.index("\n\n")].split()   # the list of include files, up to the first empty line
    headers = sorted("structure/%s/%s" % (d, f) for d in ("hbt", "subcluster", "subcloud") for f in os.listdir(join(REPO, "structure", d)) if f.endswith(".h"))
    missing = [h for h in headers if h not in incl]
    print("%d finder headers, missing from INCL: %s" % (len(headers), missing))
    assert len(headers) >= 25 and not missing, "headers not in the Makefile's INCL (a change to them rebuilds nothing): %s" % missing


def test_subcluster_file_driver(tmp_path):
    """File driver: a cold clump of 40 stars (0.3 pc) 100 pc from the host centre, 20 scattered stars and 50 dark-matter
    particles of 1e4 Msun inside 50 pc: one cluster of the 40, Jacobi radius from the enclosed 5e5 Msun."""
    exe = build("subcluster_file")
    rng = random.Random(11)
    G = 4.30091e-3
    pos, vel, mass, h, typ = [], [], [], [], []
    for _ in range(40):
        pos += [100.0 + rng.gauss(0, 0.3), rng.gauss(0, 0.3), rng.gauss(0, 0.3)]; vel += [0.0, 0.0, 0.0]; mass.append(1.0); h.append(0.28); typ.append(4)
    for i in range(20):
        pos += [100.0 + 20.0 * (i + 1), 300.0, 0.0]; vel += [0.0, 0.0, 0.0]; mass.append(1.0); h.append(0.28); typ.append(4)
    for _ in range(50):
        pos += [rng.uniform(-25, 25), rng.uniform(-25, 25), rng.uniform(-25, 25)]; vel += [0.0, 0.0, 0.0]; mass.append(1.0e4); h.append(1.0); typ.append(1)
    n = len(mass)
    fin, fout = str(tmp_path / "host.bin"), str(tmp_path / "clusters.txt")
    with open(fin, "wb") as f:
        f.write(struct.pack("<q9d", n, G, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0))
        f.write(struct.pack("<%dd" % (3 * n), *pos)); f.write(struct.pack("<%dd" % (3 * n), *vel)); f.write(struct.pack("<%dd" % n, *mass))
        f.write(struct.pack("<%dd" % n, *h)); f.write(struct.pack("<%dd" % n, *([0.0] * n))); f.write(struct.pack("<%dq" % n, *typ))
    result = subprocess.run([exe, fin, fout, "1.0", "10", "1", "3.0", "1", "1.0", "1"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert result.returncode == 0, result.stderr
    lines = open(fout).read().splitlines()
    clusters = [ln.split() for ln in lines if ln and ln[0].isdigit()]
    members = sorted(int(ln.split()[2]) for ln in lines if ln.startswith("S "))
    assert len(clusters) == 1, lines[:5]
    c = clusters[0]
    assert int(c[1]) == 40 and members == list(range(40)), "members: %s" % members
    assert abs(float(c[2]) - 40.0) < 1e-9
    R, menc, rj = float(c[12]), float(c[13]), float(c[14])
    assert abs(R - 100.0) < 1.0 and abs(menc - 5.0e5) < 1e-3, (R, menc)   # the 50 dark-matter particles; the cluster's own stars are not counted
    assert abs(rj - R * (40.0 / (3.0 * menc)) ** (1.0 / 3.0)) < 1e-6 * rj
