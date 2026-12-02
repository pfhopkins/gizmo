"""Every Config option the Makefile tests must be handled in CMakeLists.txt (libraries, flags), or be listed below."""
import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
SOURCES_ONLY = {"EOS_HELMHOLTZ", "EOS_ANEOS", "NUCLEAR_NETWORK", "NUCLEAR_NETWORK_SOLVER 2"}  # blocks that only add source files (read by makefile_sources.py); solver 2 links nothing
MACHINE_DEFAULTS = {"GPU_COOLING_IN_PLACE_BATCH_CELLS", "GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY",
                    "GPU_TREE_HOST_ARRAYS_HOST_PREFERRED"}  # defaults one machine block (Horizon_GPU) adds to OPT; no CMake preset for it


def test_makefile_options_are_known_to_cmake():
    makefile = "\n".join(l.split("#")[0] for l in (SRC / "Makefile").read_text().splitlines())
    cmake = "\n".join(l.split("#")[0] for l in (SRC / "CMakeLists.txt").read_text().splitlines())
    options = {o.strip() for o in re.findall(r"\$\(findstring\s+([A-Z_0-9= ]+?)\s*,\s*\$\(CONFIGVARS\)", makefile)}
    assert "CHIMES" in options and "MHD_MODIFIED_GRADIENT_CG_ONLY" in options  # the scan finds both forms of test
    missing = sorted(o for o in options - SOURCES_ONLY - MACHINE_DEFAULTS
                     if not re.search(r"(?<![A-Z_0-9])%s(?![A-Z_0-9])" % re.escape(o), cmake))
    assert not missing, f"Makefile tests {missing}: handle them in CMakeLists.txt (or list them here)"
