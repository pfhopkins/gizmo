"""prepare_config.py writes the same GIZMO_config.h and compile_time_info.cc as file_io/prepare-config.perl."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
CONFIGS = sorted((ROOT / "test").glob("*/Config*.sh"))
GENERATED = ("GIZMO_config.h", "compile_time_info.cc")


def generate(tmp_path, tool, config):
    """Run `tool` in a copy of the inputs it reads, return the two generated files."""
    work = tmp_path / tool[0].replace("/", "_")
    (work / "declarations").mkdir(parents=True)
    shutil.copy(SRC / "declarations" / "precompiler_logic.h", work / "declarations")
    shutil.copy(SRC / "Template_Config.sh", work)
    cmd = tool + [str(config)] if tool[0] == "perl" else tool + [str(config), str(work)]
    subprocess.run(cmd, cwd=work, check=True)
    return [(work / f).read_bytes() for f in GENERATED]


@pytest.mark.parametrize("config", CONFIGS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_same_output_as_perl(tmp_path, config):
    perl = generate(tmp_path, ["perl", str(SRC / "file_io/prepare-config.perl")], config)
    py = generate(tmp_path, [sys.executable, str(SRC / "buildsystem/prepare_config.py")], config)
    assert perl == py


EDGE_CASES = {  # Config lines no test Config has: the two scripts must still agree byte for byte
    "no_final_newline": b"HYDRO_MESHLESS_FINITE_MASS\nOUTPUT_IN_DOUBLEPRECISION",
    "crlf_and_tabs": b"\tBOX_PERIODIC\r\nPMGRID=32 \t# comment\r\n",
    "values_with_equals": b"A=B=C\nD=\n=E\nF==G\nH\"Q\\R\n",
    "latin1_comment_and_lone_cr": b"# Gr\xfcdic\nMETALS\rCOOLING\n\x0bOPENMP\n",
}


@pytest.mark.parametrize("case", EDGE_CASES)
def test_edge_cases_same_as_perl(tmp_path, case):
    config = tmp_path / "Config.sh"
    config.write_bytes(EDGE_CASES[case])
    perl = generate(tmp_path, ["perl", str(SRC / "file_io/prepare-config.perl")], config)
    py = generate(tmp_path, [sys.executable, str(SRC / "buildsystem/prepare_config.py")], config)
    assert perl == py
