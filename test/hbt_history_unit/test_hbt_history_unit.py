"""Unit tests (T-D1, T-D2 of the SUBFIND-HBT plan, step 2) for structure/hbt/hbt_history_core.h: previous-catalogue
member table with the lineage rule, and GADGET-4's descendant / progenitor links.

Compiles the drivers from this checkout and runs them serially. No GIZMO build or simulation is needed.
"""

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


def test_hbt_history_unit(tmp_path):
    exe = build("test_hbt_history_unit", tmp_path)
    result = subprocess.run([exe], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, cwd=TEST_DIR)
    print(result.stdout)
    assert result.returncode == 0, "hbt history unit test failed:\n%s\n%s" % (result.stdout, result.stderr)


def write_case(path):
    """Previous: object 0 = IDs 10..29 (ranks 0..19), object 1 = IDs 40..49. Current: object 0 = IDs 40..49, object 1 =
    IDs 26..29 plus the split children (child 1) of IDs 10..25, object 2 = two new IDs."""
    prev = [((i << 32), 0, i - 10) for i in range(10, 30)] + [((i << 32), 1, i - 40) for i in range(40, 50)]
    curr = [((i << 32), 0, i - 40) for i in range(40, 50)]
    curr += [((i << 32) + 1, 1, i - 10) for i in range(10, 26)] + [((i << 32), 1, i - 10) for i in range(26, 30)]
    curr += [((i << 32), 2, i - 90) for i in range(90, 92)]
    with open(path, "wb") as f:
        f.write(struct.pack("<4q", 2, 3, len(prev), len(curr)))
        for rows in (prev, curr):
            f.write(struct.pack("<%dQ" % len(rows), *[r[0] for r in rows]))
            f.write(struct.pack("<%dq" % len(rows), *[r[1] for r in rows]))
            f.write(struct.pack("<%dq" % len(rows), *[r[2] for r in rows]))
            f.write(struct.pack("<%dq" % len(rows), *([1] * len(rows))))


def read_links(path):
    with open(path, "rb") as f:
        hdr = struct.unpack("<8q", f.read(64))
        arr = [struct.unpack("<%dq" % n, f.read(8 * n)) for n in (hdr[0],) * 3 + (hdr[1],) * 3]
        assert f.read() == b""
    return hdr, arr


def test_hbt_history_file_driver(tmp_path):
    exe = build("hbt_history_file", tmp_path)
    fin = str(tmp_path / "in.bin")
    write_case(fin)
    expected = {
        # lineage on: the children carry ranks 0..15 of previous object 0 into current object 1
        1: ((1, 0), (1, 0), (-1, -1), (1, 0, -1), (1, 0, -1), (-1, -1, -1), 14, 16),
        # lineage off: only ranks 16..19 are shared, so previous object 0 and current object 1 are not linked
        0: ((-1, 0), (-1, 0), (-1, -1), (1, -1, -1), (1, -1, -1), (-1, -1, -1), 14, 0),
    }
    for lineage in (1, 0):
        fout = str(tmp_path / ("out%d.bin" % lineage))
        result = subprocess.run([exe, fin, fout, str(lineage)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        assert result.returncode == 0, result.stderr
        hdr, (desc, first_desc, next_prog, prog, first_prog, next_desc) = read_links(fout)
        e = expected[lineage]
        assert (desc, first_desc, next_prog, prog, first_prog, next_desc) == e[:6], "lineage %d: %s" % (lineage, (desc, first_desc, next_prog, prog, first_prog, next_desc))
        assert hdr[3] == e[6] and hdr[4] == e[7] and hdr[5] == 0 and hdr[6] == lineage
