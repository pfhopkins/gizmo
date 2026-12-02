"""The source list CMake builds equals the one the Makefile compiles, for every test Config.sh, every compile-suite row
and every single option of Template_Config.sh (the documented options)."""
import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC / "buildsystem"))
from makefile_sources import sources  # noqa: E402


def compile_suite_rows():
    tree = ast.parse((ROOT / "test/compile_suite/test_compile_suite.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "COMPILE_CONFIGS":
            return ast.literal_eval(node.value)


def template_options():
    names = []
    for line in (SRC / "Template_Config.sh").read_text(errors="replace").splitlines():
        m = re.match(r"\s*#{0,3}\s*([A-Z][A-Z0-9_]{2,}(=\S+)?)\s*(#.*)?$", line)
        if m and not line.lstrip().startswith("###"):
            names.append(m.group(1))
    return sorted(set(names))


def cases():
    for c in sorted((ROOT / "test").glob("*/Config*.sh")):
        yield f"test/{c.parent.name}/{c.name}", c.read_text().split()
    for i, row in enumerate(compile_suite_rows()):
        yield f"suite/{i:03d}", row.split()
    for o in template_options():
        yield f"option/{o}", [o]


@pytest.fixture(autouse=True, scope="module")
def keep_generated_files():
    """The Makefile's parse step writes these into src: put back what was there before (run the tests serially)."""
    saved = {n: (SRC / n).read_bytes() for n in ("GIZMO_config.h", "compile_time_info.cc") if (SRC / n).exists()}
    yield
    for n in ("GIZMO_config.h", "compile_time_info.cc"):
        if n in saved:
            (SRC / n).write_bytes(saved[n])
        else:
            (SRC / n).unlink(missing_ok=True)


def makefile_list(config):
    out = subprocess.run(["make", "-C", str(SRC), "-n", "build", f"CONFIG={config}"], capture_output=True, text=True).stdout
    return [m for m in re.findall(r"-c (\S+\.cc) -o", out) if m != "compile_time_info.cc"]  # in link order


@pytest.mark.parametrize("name,flags", list(cases()), ids=lambda x: x if isinstance(x, str) else "")
def test_same_sources_as_makefile(tmp_path, name, flags):
    config = tmp_path / "Config.sh"
    config.write_text("\n".join(flags) + "\n")
    expect = makefile_list(config)
    header = tmp_path / "gen"
    header.mkdir()
    subprocess.run([sys.executable, str(SRC / "buildsystem/prepare_config.py"), str(config), str(header), str(SRC)], check=True)
    got = sources(str(SRC / "Makefile"), (header / "GIZMO_config.h").read_text())
    assert got == expect, sorted(set(got) ^ set(expect))[:5] or "same files, different order"
