"""Unit tests (T-G1 of the SUBFIND-HBT plan) for the group-processing core in structure/hbt/hbt_group_core.h.
Compiles the drivers from this checkout and runs them serially. No GIZMO build or simulation is needed.
"""

import random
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


def test_hbt_group_unit():
    exe = build("test_hbt_group_unit")
    result = subprocess.run([exe], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, cwd=TEST_DIR)
    print(result.stdout)
    assert result.returncode == 0, "hbt group unit test failed:\n%s\n%s" % (result.stdout, result.stderr)


def test_hbt_group_file_driver(tmp_path):
    """File driver: two cold clumps of 60 and 40 particles 50 apart; the 40 were subhalo 3 (size 40), the 60 subhalo 8
    (size 60): the 60 are the background (rank 0, from the pool), the 40 keep previous number 3 (rank 1)."""
    exe = build("hbt_group_file")
    rng = random.Random(3)
    n = 100
    pos = [rng.gauss(0, 1) for _ in range(180)] + [(50.0 if k % 3 == 0 else 0.0) + rng.gauss(0, 1) for k in range(120)]
    fin, fout = str(tmp_path / "in.bin"), str(tmp_path / "out.bin")
    with open(fin, "wb") as f:
        f.write(struct.pack("<q5dq", 1, 1.0, 1.0, 0.0, 1.0, 0.0, 20))
        f.write(struct.pack("<q", n))
        f.write(struct.pack("<%dd" % (3 * n), *pos)); f.write(struct.pack("<%dd" % (3 * n), *([0.0] * (3 * n))))
        f.write(struct.pack("<%dd" % n, *([1.0] * n))); f.write(struct.pack("<%dd" % n, *([0.1] * n))); f.write(struct.pack("<%dd" % n, *([0.0] * n)))
        f.write(struct.pack("<%dq" % n, *([1] * n))); f.write(struct.pack("<%dq" % n, *([8] * 60 + [3] * 40))); f.write(struct.pack("<%dq" % n, *([60] * 60 + [40] * 40)))
    result = subprocess.run([exe, fin, fout], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert result.returncode == 0, result.stderr
    with open(fout, "rb") as f:
        nn, ns = struct.unpack("<2q", f.read(16))
        sub = struct.unpack("<%dq" % nn, f.read(8 * nn)); energy = struct.unpack("<%dd" % nn, f.read(8 * nn))
        subs = [struct.unpack("<4q5d", f.read(72)) for _ in range(ns)]
        assert f.read() == b""
    assert nn == n and ns == 2
    assert sub == tuple([0] * 60 + [1] * 40) and max(energy) < 0
    assert subs[0][:3] == (60, 8, 1) and subs[1][:3] == (40, 3, 0)
    assert abs(subs[0][4] - 60.0) < 1e-12 and abs(subs[1][4] - 40.0) < 1e-12 and abs(subs[1][5] - 50.0) < 2.0
    assert energy[subs[0][3]] == min(energy[:60]) and energy[subs[1][3]] == min(energy[60:])


def test_hbt_collective_unit():
    """STL-548: collective unbinding (hbt_unbind_dist.h, hbt_group_runner) on 1-8 ranks (threads) bitwise equal to one rank."""
    exe = join(TEST_DIR, "test_hbt_collective_unit")
    cmd = ["mpicxx", "-std=c++17", "-O2", "-pthread", "-Wall", "-Wno-unknown-pragmas", "-I", REPO, exe + ".cc", "-o", exe]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert result.returncode == 0, "Compilation failed:\n%s" % result.stderr
    result = subprocess.run([exe], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, cwd=TEST_DIR)
    print(result.stdout)
    assert result.returncode == 0, "hbt collective unit test failed:\n%s\n%s" % (result.stdout, result.stderr)
