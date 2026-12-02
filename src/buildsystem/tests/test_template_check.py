"""check_template.py warns about Template_Config.sh / source mismatches and never fails the build."""
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "check_template.py"


def run(tmp_path, *args):
    (tmp_path / "Template_Config.sh").write_text("#DEAD_OPTION\n#LIVE_OPTION\n")
    (tmp_path / "a.cc").write_text("#ifdef LIVE_OPTION\n#endif\n#if defined(ONLY_IN_SOURCE)\n#endif\n// DEAD_OPTION\n")
    return subprocess.run([sys.executable, str(SCRIPT), str(tmp_path), *args], capture_output=True, text=True)


def test_counts_warning_and_exit_zero(tmp_path):
    r = run(tmp_path)
    assert r.returncode == 0
    assert "1 Template_Config.sh options are read nowhere, 1 names" in r.stdout


def test_list_names_both_directions(tmp_path):
    out = run(tmp_path, "--list").stdout
    assert "DEAD_OPTION" in out and "ONLY_IN_SOURCE" in out and "LIVE_OPTION" not in out
