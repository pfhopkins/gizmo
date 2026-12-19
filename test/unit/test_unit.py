"""C++ unit tests: discovers, compiles, and runs all test_*.cc files in this directory."""

import subprocess
import pytest
import tempfile
from pathlib import Path

UNIT_DIR = Path(__file__).parent
GIZMO_ROOT = UNIT_DIR.parent.parent
CXX = "c++"
CXXFLAGS = ["-std=c++17", "-O2", "-Wall", "-Werror", f"-I{UNIT_DIR}", f"-I{GIZMO_ROOT}"]


VARIANTS_TAG = "UNIT_TEST_VARIANTS:"


def discover_tests():
    """Find all test_*.cc files in the unit test directory. A file with a comment line
    '// UNIT_TEST_VARIANTS: <flags> | <flags> | ...' is compiled and run once per set of flags."""
    tests = []
    for src in sorted(UNIT_DIR.glob("test_*.cc")):
        variants = [line.split(VARIANTS_TAG, 1)[1] for line in src.read_text().splitlines() if VARIANTS_TAG in line]
        if not variants:
            tests.append((src, ()))
        for flags in (v for line in variants for v in line.split("|")):
            tests.append((src, tuple(flags.split())))
    return tests


def variant_id(param):
    src, flags = param
    return src.stem + "".join("," + f.removeprefix("-D") for f in flags)


@pytest.fixture(params=discover_tests(), ids=variant_id)
def compiled_test(request, tmp_path):
    """Compile a C++ test file and return the path to the binary."""
    src, flags = request.param
    binary = tmp_path / src.stem
    result = subprocess.run(
        [CXX] + CXXFLAGS + list(flags) + [str(src), "-o", str(binary)],
        capture_output=True, text=True,
    )
    name = variant_id(request.param)
    if result.returncode != 0:
        pytest.fail(f"Compilation failed for {name}:\n{result.stderr}")
    return binary, name


def test_unit(compiled_test):
    """Run a compiled C++ unit test binary."""
    binary, name = compiled_test
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=30)
    output = result.stdout + result.stderr
    if result.returncode != 0:
        pytest.fail(f"{name} failed:\n{output}")
