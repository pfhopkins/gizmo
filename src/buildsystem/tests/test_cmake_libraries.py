"""CMake finds HYPRE, SUNDIALS, Grackle and SkyNet under their install prefix and links them (configure only, with stand-in
installs). Needs cmake, the MPI compiler wrappers (CXX/CC) and Kokkos (Kokkos_ROOT) in the environment."""
import shutil
import subprocess
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(not shutil.which("cmake"), reason="cmake not available")

CASES = {  # option, prefix variable, headers, libraries, what the link line must name
    "hypre": ("MHD_MODIFIED_GRADIENT", "HYPRE_ROOT", ["HYPRE.h"], ["libHYPRE.a"], ["lib/libHYPRE.a"]),
    "sundials": ("CHIMES", "SUNDIALS_DIR", ["cvode/cvode.h"],
                 ["libsundials_cvode.a", "libsundials_nvecserial.a", "libsundials_core.a"], ["lib/libsundials_cvode.a"]),
    "grackle": ("COOL_GRACKLE", "GRACKLE_PATH", ["grackle.h"], ["libgrackle.a"], ["-lgrackle", "-L{prefix}/lib"]),
    "skynet": ("NUCLEAR_NETWORK\nNUCLEAR_NETWORK_SOLVER=1", "SKYNET_PATH", ["SkyNet/Network/ReactionNetwork.hpp"], ["libskynet.a"],
               ["-lskynet", "-Wl,-rpath,{prefix}/lib"]),
}


@pytest.mark.parametrize("case", CASES)
def test_found_under_prefix(tmp_path, case):
    option, var, headers, libs, expect = CASES[case]
    assert not (SRC / "GIZMO_config.h").exists(), "src/GIZMO_config.h from a Makefile build: run make clean in src first"
    prefix = tmp_path / "install"
    for h in headers:
        (prefix / "include" / h).parent.mkdir(parents=True, exist_ok=True)
        (prefix / "include" / h).write_text("")
    (prefix / "lib").mkdir(parents=True)
    for lib in libs:
        (prefix / "lib" / lib).write_text("")
    config = tmp_path / "Config.sh"
    config.write_text(f"HYDRO_MESHLESS_FINITE_MASS\n{option}\n")
    r = subprocess.run(["cmake", "-S", str(SRC), "-B", str(tmp_path / "build"), f"-DGIZMO_CONFIG={config}", f"-D{var}={prefix}"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    link = (tmp_path / "build/CMakeFiles/GIZMO.dir/link.txt").read_text()
    for e in expect:
        e = e.format(prefix=prefix)
        assert (str(prefix / e) if e.startswith("lib/") else e) in link, link
