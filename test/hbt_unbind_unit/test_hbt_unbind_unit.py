"""Unit tests (T-U1, T-U2 of the SUBFIND-HBT plan, step 2) for the unbinding kernel in structure/hbt/hbt_unbind_core.h.

Compiles the drivers from this checkout and runs them serially. No GIZMO build or simulation is needed.
"""

import random
import struct
import subprocess
from os.path import abspath, dirname, join

TEST_DIR = dirname(abspath(__file__))
REPO = abspath(join(TEST_DIR, "..", "..", "src"))


def build(name, tmp_path):
    exe = str(tmp_path / name)
    cmd = ["mpicxx", "-std=c++17", "-O2", "-Wall", "-DGIZMO_GPU_FUNCTION=", "-I", REPO, join(TEST_DIR, name + ".cc"), "-o", exe]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert result.returncode == 0, "Compilation failed:\n%s" % result.stderr
    return exe


def test_hbt_unbind_unit(tmp_path):
    exe = build("test_hbt_unbind_unit", tmp_path)
    result = subprocess.run([exe], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, cwd=TEST_DIR)
    print(result.stdout)
    assert result.returncode == 0, "hbt unbind unit test failed:\n%s\n%s" % (result.stdout, result.stderr)


def test_hbt_unbind_file_driver(tmp_path):
    """File driver: a cold clump of 30 particles stays whole; the same clump with 5 fast particles loses exactly those."""
    exe = build("hbt_unbind_file", tmp_path)
    rng = random.Random(7)
    n = 30
    pos = [rng.gauss(0.0, 1.0) for _ in range(3 * n)]
    sets = []
    sets.append((n, pos, [0.0] * (3 * n)))
    vel = [0.0] * (3 * n) + [50.0, 0.0, 0.0] * 5
    sets.append((n + 5, pos + [rng.gauss(0.0, 1.0) for _ in range(15)], vel))
    fin, fout = str(tmp_path / "in.bin"), str(tmp_path / "out.bin")
    with open(fin, "wb") as f:
        f.write(struct.pack("<q5dq", len(sets), 1.0, 1.0, 0.0, 1.0, 0.0, 20))
        for m, p, v in sets:
            f.write(struct.pack("<q", m))
            f.write(struct.pack("<%dd" % (3 * m), *p))
            f.write(struct.pack("<%dd" % (3 * m), *v))
            f.write(struct.pack("<%dd" % m, *([1.0] * m)))
            f.write(struct.pack("<%dd" % m, *([0.1] * m)))
            f.write(struct.pack("<%dd" % m, *([0.0] * m)))
    result = subprocess.run([exe, fin, fout], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert result.returncode == 0, result.stderr
    with open(fout, "rb") as f:
        for m, _, _ in sets:
            nn, nb, status = struct.unpack("<3q", f.read(24))
            f.read(8 * nn)
            bound = struct.unpack("<%db" % nn, f.read(nn))
            assert nn == m and status == 0
            assert nb == n and sum(bound[:n]) == n and sum(bound[n:]) == 0, "set of %d: %d bound" % (m, nb)
        assert f.read() == b""
