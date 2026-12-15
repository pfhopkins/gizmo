"""SGCHEM species layout and refused combinations.

Compiles test_sgchem_layout.cc for networks 5 and 17 and both helium abundances: species slots and sizes, the element clamps, the
electron count and the temperature index. Then preprocesses declarations/precompiler_logic.h with every
combination SGCHEM does not support and requires its message. No GIZMO build or run.
"""

import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).parent
SRC = HERE.parent.parent / "src"
CXX = "c++"
BASE = ["COOLING", "METALS", "SGCHEM"]


@pytest.mark.parametrize("helium", [[], ["-DSGCHEM_PRIMORDIAL_HELIUM"]], ids=["evolved", "primordial"])
@pytest.mark.parametrize("network", [5, 17])
def test_layout(network, helium, tmp_path):
    exe = tmp_path / "layout"
    cmd = [CXX, "-std=c++17", "-O2", "-Wall", "-Werror", f"-DCHEMISTRYNETWORK={network}", *helium,
           str(HERE / "test_sgchem_layout.cc"), "-o", str(exe)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    assert out.returncode == 0, f"compilation failed:\n{out.stderr}"
    out = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
    print("RESULT", out.stdout.strip().splitlines()[-1])
    assert out.returncode == 0, "layout: " + "\n".join(out.stdout.splitlines()[:20])


def preprocess(flags):
    """Run the Config flags (NAME or NAME=value) through precompiler_logic.h; returns the macro dump and the messages."""
    text = "".join("#define %s\n" % f.replace("=", " ", 1) for f in flags) + '#include "declarations/precompiler_logic.h"\n'
    out = subprocess.run([CXX, "-std=c++17", "-E", "-dM", "-I.", "-x", "c++", "-"], input=text, capture_output=True, text=True, cwd=SRC)
    return out.stdout, out.stderr


@pytest.mark.parametrize("network,species", [(5, 3), (17, 7)])
def test_supported(network, species):
    macros, errors = preprocess(BASE + [f"CHEMISTRYNETWORK={network}"])
    assert "#error" not in errors, errors
    assert f"#define SGCHEM_NUM_TRACKED_SPECIES {species}\n" in macros
    assert "#define NUM_LIVE_SPECIES_FOR_COOLTABLES 10\n" in macros, "element slots missing"
    assert "#define COOL_METAL_LINES_BY_SPECIES" not in macros, "SGCHEM must not switch on the cooling tables"


NET5 = BASE + ["CHEMISTRYNETWORK=5"]
REFUSED = {
    "no_cooling": (["METALS", "SGCHEM", "CHEMISTRYNETWORK=5"], "SGCHEM requires COOLING and METALS"),
    "no_metals": (["COOLING", "SGCHEM", "CHEMISTRYNETWORK=5"], "SGCHEM requires COOLING and METALS"),
    "no_network": (BASE, "SGCHEM requires CHEMISTRYNETWORK=5"),
    "empty_network": (BASE + ["CHEMISTRYNETWORK"], "SGCHEM requires CHEMISTRYNETWORK=5"),
    "other_network": (BASE + ["CHEMISTRYNETWORK=15"], "SGCHEM requires CHEMISTRYNETWORK=5"),
    "chimes": (NET5 + ["CHIMES"], "alternative chemistry networks"),
    "grackle": (NET5 + ["COOL_GRACKLE"], "alternative chemistry networks"),
    "molecfrac_noneq": (NET5 + ["COOL_LOW_TEMPERATURES", "COOL_MOLECFRAC=6"], "COOL_MOLECFRAC=6 integrates its own H2"),
    "radiation_transport": (NET5 + ["RT_M1", "RT_SOURCES=1", "RT_PHOTOELECTRIC"], "photochemistry from a transported radiation field"),
    "tree_columns": (NET5 + ["RT_USE_TREECOL_FOR_NH=6"], "photochemistry from a transported radiation field"),
    "hii_regions": (NET5 + ["GALSF", "GALSF_FB_FIRE_RT_HIIHEATING"], "photochemistry from a transported radiation field"),
    "stellar_fuv": (NET5 + ["GALSF", "GALSF_FB_FIRE_RT_LONGRANGE"], "stellar or background far-UV light"),
    "fuv_background": (NET5 + ["RT_ISRF_BACKGROUND=1"], "stellar or background far-UV light"),
    "cosmic_rays": (NET5 + ["COSMIC_RAY_FLUID"], "evolved cosmic-ray fluid"),
    "subgrid_cosmic_rays": (NET5 + ["GALSF", "COSMIC_RAY_SUBGRID_LEBRON"], "COSMIC_RAY_SUBGRID_LEBRON is not implemented"),
    "live_dust": (NET5 + ["GALSF_ISMDUSTCHEM_MODEL=1"], "depletion from GALSF_ISMDUSTCHEM_MODEL"),
    "two_temperatures": (NET5 + ["TWO_TEMPERATURE_PLASMA=1"], "one gas temperature"),
    "substellar_eos": (NET5 + ["EOS_SUBSTELLAR_ISM"], "one gas temperature"),
    "network_without_sgchem": (["COOLING", "METALS", "CHEMISTRYNETWORK=5"], "options of SGCHEM, which is not set"),
    "helium_without_sgchem": (["COOLING", "METALS", "SGCHEM_PRIMORDIAL_HELIUM"], "options of SGCHEM, which is not set"),
}


@pytest.mark.parametrize("case", REFUSED)
def test_refused(case):
    flags, message = REFUSED[case]
    _, errors = preprocess(flags)
    hits = [line for line in errors.splitlines() if "#error" in line and message in line]
    assert hits, f"{case}: not refused ({' '.join(flags)}); messages: {errors[:500]}"
