"""stella_configs: the production configurations in scripts/stella read what they set. Static; no build, no run.
  test_every_setting_is_read: each flag of Config_stella_*.sh and the template appears in src/ outside Template_Config.sh, each
    parameter of stella_*.params is registered in begrun.cc (scripts/stella/check_config_reads.py, exit 0).
  test_checker_reports_unread: a flag and a parameter the code does not know are named and the exit code is 1.
  test_setups: default, cloud, zoom, tall box and wlm start from STELLA_DEFAULTS (the _nowinds_norp variants differ only by winds and
    radiation pressure); the zoom is comoving with TimeBetSnapshot > 1 (run.cc stops otherwise); cloud, tall box and wlm are not; every config deposits the stellar
    feedback after the closing kick (Uli 2026-12-03): it sets RESOLVED_ISM_FB_AFTER_CLOSING_KICK and neither
    GALSF_FB_MECHANICAL_BEFORE_HYDRO_FORCES nor RESOLVED_ISM_RECOMPUTE_HYDRO_POST_FB.
  test_gas_kernel_radius_floor_is_set: every tracked params file of a Stella build with adaptive gas softening (scripts/stella and
    the test problems) sets MinGasKernelRadiusFractional explicitly to 1, the gas force softening floor (User Guide, Uli 2026-12-02),
    and that floor, 2.8 x SofteningGas (physical), is at most 1e-3 pc: with adaptive softening SofteningGas is only a floor.
  test_radiation_pressure_per_config: Config through the preprocessor with precompiler_logic.h: default, cloud, tall box and wlm set
    GALSF_FB_RADPRESSURE_SINGLE_STAR_BANDS themselves, the zoom and the _nowinds_norp builds have no radiation pressure (Uli 2026-11-18).
  test_stella_defaults_without_radiation_pressure: STELLA_DEFAULTS alone sets no radiation pressure.
  test_stella_with_fire_or_starforge_stops: single stars (GALSF_RESOLVEDISM) with FIRE stellar evolution or with
    STARFORGE sinks stop the build with the message (Uli 2026-11-19: no hybrid yet; a star without a single-star record is no
    feedback source in a single-star build); FIRE-3 and STARFORGE defaults alone preprocess.
  test_no_environment_options_or_abort: the SGChem host code and the KETJU coupling read no option from the environment and stop
    through endrun, not MPI_Abort (#154; the standalone Fortran reference tool is not GIZMO code).
  test_no_sn_broadcast_by_default: STELLA_DEFAULTS alone and every production config build without SNE_BROADCAST_TIMESTEP
    (Uli 2026-11-19: opt-in only, never a default; the form trunk declined).
  test_no_sink_machinery: no Stella config (nor STELLA_DEFAULTS alone) defines a SINK_*, STARFORGE_*,
    STARS_APPROACH*, SPECIAL_POINT* or STARFORGE SINGLE_STAR_* (trunk's families) macro, with no exemption (Uli 2026-12-08: the single-star criterion is its own
    switch GALSF_RESOLVEDISM_SF_CRITERION, GALSF_SFR_CRITERION is not set, so its alias SINGLE_STAR_SINK_FORMATION never is).
    A config that does not preprocess fails. test_sink_guard_fails_when_it_should: GALSF_SFR_CRITERION=(64) added and an
    injected SINK_CALC_DISTANCES fail the check.
  test_sf_criterion_switch: GALSF_SFR_CRITERION=(64) next to the switch, GALSF_SFR_CRITERION=(64) in its place (the old
    form, with the gas collection) and STELLA_DEFAULTS without the switch stop the build.
"""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CFG = REPO / "scripts" / "stella"
CHECK = CFG / "check_config_reads.py"


def run_check(*files):
    return subprocess.run([sys.executable, str(CHECK), str(REPO / "src"), *map(str, files)], capture_output=True, text=True)


def test_every_setting_is_read():
    r = run_check(*sorted(CFG.glob("Config_stella_*.sh")), CFG / "Template_Config_stella.sh",
                  *sorted(CFG.glob("*.params")))
    assert r.returncode == 0, r.stdout


def test_checker_reports_unread(tmp_path):
    (tmp_path / "Config_x.sh").write_text("SGCHEM\nNO_SUCH_FLAG_IN_THE_CODE=3\n")
    (tmp_path / "x.params").write_text("NoSuchParameterInTheCode 1\nTimeMax 1\n")
    r = run_check(tmp_path / "Config_x.sh", tmp_path / "x.params")
    assert r.returncode == 1
    assert "UNREAD flag: NO_SUCH_FLAG_IN_THE_CODE" in r.stdout and "UNREAD parameter: NoSuchParameterInTheCode" in r.stdout
    assert "SGCHEM" not in r.stdout and "TimeMax" not in r.stdout


def par(name):
    return {l.split()[0]: l.split()[1] for l in (CFG / name).read_text().splitlines() if l.strip()}


def test_setups():
    for c in ("default", "cloud", "zoom", "tallbox", "wlm"):
        assert "STELLA_DEFAULTS" in active_flags(CFG / f"Config_stella_{c}.sh"), c
        nowr = CFG / f"Config_stella_{c}_nowinds_norp.sh"
        if nowr.exists():  # the model without winds and radiation pressure: those lines only
            assert active_flags(CFG / f"Config_stella_{c}.sh") - active_flags(nowr) <= NOWINDS_NORP, c
    z = par("stella_zoom.params")
    assert z["ComovingIntegrationOn"] == "1" and float(z["TimeBetSnapshot"]) > 1.0 and float(z["OmegaBaryon"]) > 0
    for p in ("stella_cloud.params", "stella_tallbox.params", "stella_wlm.params"):
        assert par(p)["ComovingIntegrationOn"] == "0", p
    configs = sorted(CFG.glob("Config_stella_*.sh"))
    assert len(configs) >= 9, [f.name for f in configs]  # the default, the four models and their _nowinds_norp variants
    for f in configs:  # all stellar feedback after the closing kick, the hydro pass repeated after SN/Ia deposits only (Uli 2026-12-03)
        cf = active_flags(f)
        assert "RESOLVED_ISM_FB_AFTER_CLOSING_KICK" in cf, f.name
        assert "GALSF_FB_MECHANICAL_BEFORE_HYDRO_FORCES" not in cf and "RESOLVED_ISM_RECOMPUTE_HYDRO_POST_FB" not in cf, f.name




def active_flags(config):
    return {l.split("#")[0].strip().split("=")[0] for l in config.read_text().splitlines()} - {""}


KERNEL_FAC = 2.8  # gas force softening = 2.8 x SofteningGas (cubic spline); with MinGasKernelRadiusFractional 1 the kernel floor
FLOOR_MAX_PC = 1e-3  # with adaptive gas softening SofteningGas is only a floor, far below a fixed softening


def stella_params_files():
    """tracked params files of Stella builds (STELLA_DEFAULTS or GALSF_RESOLVEDISM) with adaptive gas softening: scripts/stella
    (Config_<stem>.sh) and the test problems (their Config.sh)"""
    files = subprocess.run(["git", "ls-files", "*.params"], cwd=REPO, capture_output=True, text=True).stdout.split()
    out = []
    for f in map(Path, files):
        config = REPO / f.parent / ("Config_" + f.stem + ".sh" if f.parent == Path("scripts/stella") else "Config.sh")
        if not config.exists():
            continue
        flags = active_flags(config)
        if flags & {"STELLA_DEFAULTS", "GALSF_RESOLVEDISM"} and flags & {"ADAPTIVE_GRAVSOFT_FORALL", "ADAPTIVE_GRAVSOFT_FORGAS"}:
            out.append(f)
    return out


@pytest.mark.parametrize("params", stella_params_files(), ids=str)
def test_gas_kernel_radius_floor_is_set(params):
    """with adaptive gas softening, MinGasKernelRadiusFractional is set explicitly to 1 (gas kernel radius >= the gas force
    softening floor, as the User Guide recommends), and SofteningGas is only that floor: 2.8 x SofteningGas (physical, in pc)
    is at most FLOOR_MAX_PC"""
    p = {l.split()[0]: l.split()[1] for l in (REPO / params).read_text().splitlines() if l.split() and not l.startswith(("%", "#"))}
    assert "MinGasKernelRadiusFractional" in p, f"{params}: MinGasKernelRadiusFractional not set"
    assert float(p["MinGasKernelRadiusFractional"]) == 1.0, f"{params}: MinGasKernelRadiusFractional {p['MinGasKernelRadiusFractional']}, not 1"
    comoving = p.get("ComovingIntegrationOn", "0") == "1"
    soft = float(p["SofteningGasMaxPhys"]) / float(p.get("HubbleParam", 1)) if comoving else float(p["SofteningGas"])
    floor_pc = KERNEL_FAC * soft * float(p.get("UnitLength_in_cm", 3.085678e21)) / 3.085678e18
    assert math.isfinite(floor_pc) and floor_pc <= FLOOR_MAX_PC, f"{params}: gas kernel floor 2.8 x SofteningGas = {floor_pc:.3g} pc"


RADP = ("GALSF_FB_RADPRESSURE_SINGLE_STAR_BANDS", "GALSF_FB_FIRE_RT_LOCALRP", "GALSF_FB_RADPRESSURE_ABSORPTION_FROM_TREECOL",
        "GALSF_FB_RADPRESSURE_COUNT_6_8EV_TWICE", "GALSF_RESOLVEDISM_RT_TABLE_BANDS")
WITH_RADP = ("default", "cloud", "tallbox", "wlm")  # stella_dev: cloud, default, tallbox; the zoom reference has none (Uli 2026-11-18)
NOWINDS_NORP = {"GALSF_RESOLVEDISM_WINDS", "GALSF_RESOLVEDISM_WINDS_CONTINUOUS", "GALSF_RESOLVEDISM_WINDS_THERMAL", "GALSF_FB_RADPRESSURE_SINGLE_STAR_BANDS",
                "GALSF_FB_FIRE_RT_LOCALRP", "GALSF_FB_RADPRESSURE_ABSORPTION_FROM_TREECOL"}


def macros(tmp_path, lines, extra_include=""):
    """the macros a build of these Config.sh lines sees: GIZMO_config.h as file_io/prepare-config.perl writes it, then
    declarations/precompiler_logic.h (and extra_include) through the C preprocessor"""
    hdr = ["#ifndef GIZMO_config_H", "#define GIZMO_config_H"]
    for l in lines:
        f = l.split()
        if f and f[0][0] != "#":
            k, _, v = f[0].partition("=")
            hdr.append(f"#define {k} {v}")
    (tmp_path / "GIZMO_config.h").write_text("\n".join(hdr + ["#endif"]) + "\n")
    (tmp_path / "probe.cc").write_text('#include "GIZMO_config.h"\n#include "declarations/precompiler_logic.h"\n' +
                                       (f'#include "{extra_include}"\n' if extra_include else ""))
    r = subprocess.run(["c++", "-std=c++20", "-E", "-dM", f"-I{tmp_path}", f"-I{REPO / 'src'}", str(tmp_path / "probe.cc")],
                       capture_output=True, text=True)
    assert r.returncode == 0 and not r.stderr, r.stderr[-2000:]
    return {l.split()[1].split("(")[0] for l in r.stdout.splitlines() if l.startswith("#define ")}


@pytest.mark.parametrize("c", ["default", "cloud", "tallbox", "zoom", "wlm", "cloud_nowinds_norp", "tallbox_nowinds_norp",
                               "wlm_nowinds_norp", "zoom_nowinds_norp"])
def test_radiation_pressure_per_config(tmp_path, c):
    """radiation pressure is set by GALSF_FB_RADPRESSURE_SINGLE_STAR_BANDS in the configs that have it, not by STELLA_DEFAULTS:
    cloud, tall box and wlm push the gas; the zoom and the _nowinds_norp builds define no radiation-pressure macro"""
    m = macros(tmp_path, (CFG / f"Config_stella_{c}.sh").read_text().splitlines())
    if c in WITH_RADP:
        assert "GALSF_FB_RADPRESSURE_SINGLE_STAR_BANDS" in m and "GALSF_FB_FIRE_RT_LOCALRP" in m
        assert re.search(r"^GALSF_FB_RADPRESSURE_SINGLE_STAR_BANDS\b", (CFG / f"Config_stella_{c}.sh").read_text(), re.M)
    else:
        assert not [k for k in RADP if k in m], [k for k in RADP if k in m]


def test_stella_defaults_without_radiation_pressure(tmp_path):
    """STELLA_DEFAULTS alone (the compile-suite set) defines no radiation-pressure macro"""
    m = macros(tmp_path, "SGCHEM CHEMISTRYNETWORK=5 METALS GALSF_RESOLVEDISM_SF_CRITERION GALSF_RESOLVEDISM_TREECOL_PIXELS=12 GALSF_RESOLVEDISM_TREECOL_PIXELS_STELLAR_BAND_FLUXES STELLA_DEFAULTS".split())
    assert "GALSF_RESOLVEDISM" in m and not [k for k in RADP if k in m], [k for k in RADP if k in m]


def test_zoom_cr_rate_scales_with_g0(tmp_path):
    """the zoom build scales the SGChem cosmic-ray rate with the stars' field, as stella_dev's Config_stella_zoom.sh
    (CR_SCALE_WITH_G0; GKS-26, Uli 2026-11-23: gku defaults as stella_dev's)"""
    m = macros(tmp_path, (CFG / "Config_stella_zoom.sh").read_text().splitlines())
    assert "CR_SCALE_WITH_G0" in m


@pytest.mark.parametrize("c", ["defaults_only", "default", "cloud", "tallbox", "zoom", "wlm"])
def test_no_sn_broadcast_by_default(tmp_path, c):
    """SNE_BROADCAST_TIMESTEP is an opt-in option: neither STELLA_DEFAULTS nor a production config switches it on"""
    lines = ("SGCHEM CHEMISTRYNETWORK=5 METALS GALSF_RESOLVEDISM_SF_CRITERION GALSF_RESOLVEDISM_TREECOL_PIXELS=12 GALSF_RESOLVEDISM_TREECOL_PIXELS_STELLAR_BAND_FLUXES STELLA_DEFAULTS".split()
             if c == "defaults_only" else (CFG / f"Config_stella_{c}.sh").read_text().splitlines())
    m = macros(tmp_path, lines)
    assert "GALSF_RESOLVEDISM" in m and "SNE_BROADCAST_TIMESTEP" not in m


STELLA_SET = "SGCHEM CHEMISTRYNETWORK=5 METALS GALSF_RESOLVEDISM_SF_CRITERION GALSF_RESOLVEDISM_TREECOL_PIXELS=12 GALSF_RESOLVEDISM_TREECOL_PIXELS_STELLAR_BAND_FLUXES STELLA_DEFAULTS".split()
NO_HYBRID = "single stars (GALSF_RESOLVEDISM) are not combined with FIRE stellar evolution or STARFORGE sinks"


@pytest.mark.parametrize("lines", [STELLA_SET + ["FIRE_PHYSICS_DEFAULTS=3"], ["GALSF", "GALSF_RESOLVEDISM", "GALSF_FB_FIRE_STELLAREVOLUTION=3"],
                                   STELLA_SET + ["SINGLE_STAR_SINK_DYNAMICS"], ["SINGLE_STAR_STARFORGE_DEFAULTS", "GALSF_RESOLVEDISM"],
                                   ["FIRE_PHYSICS_DEFAULTS=3"], ["SINGLE_STAR_STARFORGE_DEFAULTS"]],
                         ids=["stella_fire3", "imf_fire_stellarevolution", "stella_sink_dynamics", "starforge_imf", "fire3_alone", "starforge_alone"])
def test_stella_with_fire_or_starforge_stops(tmp_path, lines):
    hdr = ["#ifndef GIZMO_config_H", "#define GIZMO_config_H"] + [f"#define {l.partition('=')[0]} {l.partition('=')[2]}" for l in lines] + ["#endif"]
    (tmp_path / "GIZMO_config.h").write_text("\n".join(hdr) + "\n")
    (tmp_path / "probe.cc").write_text('#include "GIZMO_config.h"\n#include "declarations/precompiler_logic.h"\n')
    r = subprocess.run(["c++", "-std=c++20", "-E", "-dM", f"-I{tmp_path}", f"-I{REPO / 'src'}", str(tmp_path / "probe.cc")], capture_output=True, text=True)
    if "GALSF_RESOLVEDISM" in lines or "STELLA_DEFAULTS" in lines:
        assert r.returncode != 0 and NO_HYBRID in r.stderr
    else:
        assert r.returncode == 0 and NO_HYBRID not in r.stderr


@pytest.mark.parametrize("tree", ["cooling/sgchem", "gravity/ketju"])
def test_no_environment_options_or_abort(tree):
    files = [f for f in (REPO / "src" / tree).rglob("*") if f.suffix in (".cc", ".h", ".c", ".cpp", ".hpp") and "fortran_reference" not in f.parts]
    assert files
    bad = [f"{f.relative_to(REPO)}:{i + 1}" for f in files for i, l in enumerate(f.read_text(errors="replace").splitlines())
           if re.search(r"\bgetenv\s*\(|\bMPI_Abort\s*\(", l.split("//")[0])]
    assert not bad, bad


COMPLETE_CONFIGS = sorted(CFG.glob("Config_stella_*.sh"))
SGCHEM_CONFIG = "cooling/sgchem/sgchem_config.h"


def sgchem_switches():
    """the switches sgchem_config.h sets: its empty #defines (the values NPIX, NSIDE, SGCHEM_SOLAR_Z, SGCHEM_DEPL_* are not switches)"""
    return {m.group(1) for l in (REPO / "src" / SGCHEM_CONFIG).read_text().splitlines()
            for m in [re.match(r"^\s*#\s*define\s+([A-Z][A-Z0-9_]+)\s*(/\*.*)?$", l)] if m} - {"SGCHEM_CONFIG_H"}


def template_names():
    """option names as file_io/prepare-config.perl reads them from Template_Config.sh"""
    return {m.group(1) for l in (REPO / "src" / "Template_Config.sh").read_text().splitlines()
            for m in [re.match(r"^\s*#*\s*([A-Z][A-Z0-9_]{2,})(\s|=|$)", l)] if m}


@pytest.mark.parametrize("config", COMPLETE_CONFIGS, ids=lambda p: p.name)
def test_config_is_complete(tmp_path, config):
    """every switch of the model is an active line: STELLA_DEFAULTS adds nothing to the lines, the SGChem switches listed are exactly those sgchem_config.h sets for these flags, and the comment
    block at the end names exactly the options precompiler_logic.h derives from them"""
    lines = config.read_text().splitlines()
    act = active_flags(config)
    without_sd = [l for l in lines if l.split("#")[0].strip() != "STELLA_DEFAULTS"]
    with_sd = without_sd + ["STELLA_DEFAULTS"]
    m = macros(tmp_path, without_sd)
    added = macros(tmp_path, with_sd) - m - {"STELLA_DEFAULTS"}
    assert "STELLA_DEFAULTS" in act and not added, f"STELLA_DEFAULTS still switches on {sorted(added)}: write them out in {config.name}"
    sg = sgchem_switches()
    module = macros(tmp_path, [l for l in lines if l.split("#")[0].strip() not in sg], SGCHEM_CONFIG) & sg
    assert act & sg == module, f"SGChem switches: listed {sorted(act & sg)}, set by {SGCHEM_CONFIG} {sorted(module)}"
    i = next(k for k, l in enumerate(lines) if l.startswith("## derived by precompiler_logic.h"))
    named = [w for l in lines[i + 1:] if l.startswith("#   ") for w in l[1:].split()]
    assert named == sorted((macros(tmp_path, lines) & template_names()) - act), "derived block out of date"


def macro_values(tmp_path, lines):
    """name -> value of every object-like macro a build of these Config.sh lines sees (GIZMO_config.h, precompiler_logic.h)"""
    hdr = ["#ifndef GIZMO_config_H", "#define GIZMO_config_H"]
    for l in lines:
        f = l.split()
        if f and f[0][0] != "#":
            k, _, v = f[0].partition("=")
            hdr.append(f"#define {k} {v}")
    (tmp_path / "GIZMO_config.h").write_text("\n".join(hdr + ["#endif"]) + "\n")
    (tmp_path / "probe.cc").write_text('#include "GIZMO_config.h"\n#include "declarations/precompiler_logic.h"\n')
    r = subprocess.run(["c++", "-std=c++20", "-E", "-dM", f"-I{tmp_path}", f"-I{REPO / 'src'}", str(tmp_path / "probe.cc")],
                       capture_output=True, text=True)
    assert r.returncode == 0 and not r.stderr, r.stderr[-2000:]
    return {m.group(1): m.group(2).strip() for l in r.stdout.splitlines() for m in [re.match(r"^#define (\w+)(?:\s+(.*))?$", l)] if m}


def macro_int(values, name):
    """the integer a macro expands to (only digits, + and brackets after expanding the names it refers to)"""
    v = values[name]
    while re.search(r"[A-Za-z_]\w*", v):
        v = re.sub(r"[A-Za-z_]\w*", lambda m: "(" + values[m.group(0)] + ")", v)
    return eval(v, {"__builtins__": {}})


# STARFORGE's SINGLE_STAR_ families as trunk names them, not the bare prefix: GIZMO's own single-star code defines
# SINGLE_STAR_CHECK, record field lists and include guards (same list as tools/config_macro_diff.py)
SINK_FAMILY = re.compile(r"^(SINK_|STARFORGE_|STARS_APPROACH|SPECIAL_POINT|"
                         r"SINGLE_STAR_(SINK_|STARFORGE_|ACCRETION|TIMESTEPPING|AND_|DIRECT_|FB_|FIND_|RT_|MERGE_|RELICS|RESTART_))")
CRIT_LINE = re.compile(r"^GALSF_RESOLVEDISM_SF_CRITERION\b.*$", re.M)


def with_criterion(text, replacement):
    """the Config text with its single-star criterion line replaced (exactly one such line)"""
    assert len(CRIT_LINE.findall(text)) == 1
    return CRIT_LINE.sub(replacement, text)


def sink_guard(tmp_path, lines):
    """None if a build of these Config.sh lines defines no sink/STARFORGE-family macro; else the reason. A Config that does not preprocess fails (its macro list would be empty)."""
    hdr = ["#ifndef GIZMO_config_H", "#define GIZMO_config_H"]
    for l in lines:
        f = l.split()
        if f and f[0][0] != "#":
            k, _, v = f[0].partition("=")
            hdr.append(f"#define {k} {v}")
    (tmp_path / "GIZMO_config.h").write_text("\n".join(hdr + ["#endif"]) + "\n")
    (tmp_path / "probe.cc").write_text('#include "GIZMO_config.h"\n#include "declarations/precompiler_logic.h"\n')
    r = subprocess.run(["c++", "-std=c++20", "-E", "-dM", f"-I{tmp_path}", f"-I{REPO / 'src'}", str(tmp_path / "probe.cc")],
                       capture_output=True, text=True)
    if r.returncode != 0 or r.stderr:
        return "does not preprocess: " + r.stderr[-1500:]
    names = {l.split()[1].split("(")[0] for l in r.stdout.splitlines() if l.startswith("#define ")}
    bad = sorted(k for k in names if SINK_FAMILY.match(k))
    return f"sink/STARFORGE-family macros: {bad}" if bad else None


@pytest.mark.parametrize("config", COMPLETE_CONFIGS + ["defaults_only"], ids=lambda p: p if isinstance(p, str) else p.name)
def test_no_sink_machinery(tmp_path, config):
    """Stella runs no sink or STARFORGE machinery: no SINK_*, STARFORGE_*, STARS_APPROACH*, SPECIAL_POINT* or STARFORGE SINGLE_STAR_*
    macro at all; the single-star criterion is on and GALSF_SFR_CRITERION is not set"""
    lines = STELLA_SET if config == "defaults_only" else config.read_text().splitlines()
    assert sink_guard(tmp_path, lines) is None, sink_guard(tmp_path, lines)
    v = macro_values(tmp_path, lines)
    assert "GALSF_RESOLVEDISM_SF_CRITERION" in v and "GALSF_SFR_CRITERION" not in v


@pytest.mark.parametrize("change,reason", [("GALSF_RESOLVEDISM_SF_CRITERION\nGALSF_SFR_CRITERION=(64)", "do not also set GALSF_SFR_CRITERION"),
                                           ("GALSF_RESOLVEDISM_SF_CRITERION\nSINK_CALC_DISTANCES", "SINK_CALC_DISTANCES")],
                         ids=["galsf_sfr_criterion_too", "sink_calc_distances"])
def test_sink_guard_fails_when_it_should(tmp_path, change, reason):
    """the guard is not blind: GALSF_SFR_CRITERION next to the switch and an injected sink macro fail it, naming the cause"""
    msg = sink_guard(tmp_path, with_criterion((CFG / "Config_stella_wlm.sh").read_text(), change).splitlines())
    assert msg is not None and reason in msg, msg


def test_sink_guard_ignores_own_single_star_names(tmp_path):
    """GIZMO's own single-star macros (a check macro, an include guard) are no STARFORGE family"""
    text = with_criterion((CFG / "Config_stella_wlm.sh").read_text(), "GALSF_RESOLVEDISM_SF_CRITERION\nSINGLE_STAR_CHECK\nSINGLE_STAR_IMF_H")
    assert sink_guard(tmp_path, text.splitlines()) is None
    assert SINK_FAMILY.match("SINGLE_STAR_SINK_FORMATION") and SINK_FAMILY.match("SINGLE_STAR_DIRECT_GRAVITY")


@pytest.mark.parametrize("change,message", [
    ("GALSF_RESOLVEDISM_SF_CRITERION\nGALSF_SFR_CRITERION=(64)", "do not also set GALSF_SFR_CRITERION"),
    ("GALSF_SFR_CRITERION=(64)", NO_HYBRID),
    ("", "STELLA_DEFAULTS: set SGCHEM")], ids=["both", "old_form_with_collection", "missing"])
def test_sf_criterion_switch(tmp_path, change, message):
    """the single-star criterion is only its own switch: GALSF_SFR_CRITERION next to it or in its place (with the gas
    collection), and a STELLA_DEFAULTS build without it, stop the build"""
    lines = with_criterion((CFG / "Config_stella_wlm.sh").read_text(), change).splitlines()
    hdr = ["#ifndef GIZMO_config_H", "#define GIZMO_config_H"]
    for l in lines:
        f = l.split()
        if f and f[0][0] != "#":
            k, _, val = f[0].partition("=")
            hdr.append(f"#define {k} {val}")
    (tmp_path / "GIZMO_config.h").write_text("\n".join(hdr + ["#endif"]) + "\n")
    (tmp_path / "probe.cc").write_text('#include "GIZMO_config.h"\n#include "declarations/precompiler_logic.h"\n')
    r = subprocess.run(["c++", "-std=c++20", "-E", f"-I{tmp_path}", f"-I{REPO / 'src'}", str(tmp_path / "probe.cc")], capture_output=True, text=True)
    assert r.returncode != 0 and message in r.stderr, r.stderr[-2000:]


@pytest.mark.parametrize("change,message", [
    (("GALSF_RESOLVEDISM_WINDS_CONTINUOUS", ""), "needs GALSF_RESOLVEDISM_WINDS_CONTINUOUS"),
    (("GALSF_RESOLVEDISM_WINDS_CONTINUOUS", "TEST_RESOLVEDISM_WINDS_IN_CHUNKS\nGALSF_RESOLVEDISM_WINDS_CONTINUOUS"), "TEST_RESOLVEDISM_WINDS_IN_CHUNKS tests the chunked winds"),
    (("GALSF_RESOLVEDISM_WINDS_THERMAL ", "GALSF_RESOLVEDISM_WINDS_THERMAL_ONLY\nGALSF_RESOLVEDISM_WINDS_THERMAL "), "GALSF_RESOLVEDISM_WINDS_THERMAL and _THERMAL_ONLY are mutually exclusive"),
    (("GALSF_RESOLVEDISM_WINDS ", "#GALSF_RESOLVEDISM_WINDS "), "GALSF_RESOLVEDISM_WINDS_THERMAL is an option of the single-star winds")],
    ids=["winds_without_continuous", "chunk_escape_with_continuous", "thermal_with_thermal_only", "thermal_without_winds"])
def test_wind_guard(tmp_path, change, message):
    """winds without continuous winds stop the build (Uli 2026-12-03); the chunk-test escape cannot ride along continuous winds;
    GALSF_RESOLVEDISM_WINDS_THERMAL with _THERMAL_ONLY, or without GALSF_RESOLVEDISM_WINDS, stops the build (as stella_dev; Uli 2026-12-04)"""
    lines = (CFG / "Config_stella_cloud.sh").read_text().replace(*change).splitlines()
    hdr = ["#ifndef GIZMO_config_H", "#define GIZMO_config_H"]
    for l in lines:
        f = l.split()
        if f and f[0][0] != "#":
            k, _, val = f[0].partition("=")
            hdr.append(f"#define {k} {val}")
    (tmp_path / "GIZMO_config.h").write_text("\n".join(hdr + ["#endif"]) + "\n")
    (tmp_path / "probe.cc").write_text('#include "GIZMO_config.h"\n#include "declarations/precompiler_logic.h"\n')
    r = subprocess.run(["c++", "-std=c++20", "-E", f"-I{tmp_path}", f"-I{REPO / 'src'}", str(tmp_path / "probe.cc")], capture_output=True, text=True)
    assert r.returncode != 0 and message in r.stderr, r.stderr[-2000:]


def test_no_stella_config_sets_the_chunk_escape():
    for c in sorted(CFG.glob("Config_stella_*.sh")):
        assert not any(l.split() and l.split()[0] == "TEST_RESOLVEDISM_WINDS_IN_CHUNKS" for l in c.read_text().splitlines()), c.name


@pytest.mark.parametrize("cfg_file,extra,message", [
    ("Config_stella_cloud.sh", "GALSF_RESOLVEDISM_EJECTA_CARRY_BIRTH_COMPOSITION\n#undef GALSF_RESOLVEDISM_METALS_INDIVIDUAL",
     "GALSF_RESOLVEDISM_EJECTA_CARRY_BIRTH_COMPOSITION needs"),
    ("Config_stella_cloud.sh", "GALSF_RESOLVEDISM_CR_INJECT_FULL_SHARE",
     "GALSF_RESOLVEDISM_CR_INJECT_FULL_SHARE needs COSMIC_RAY_FLUID"),
    ("Config_stella_cloud.sh", "GALSF_RESOLVEDISM_PHOTOION_BILL_HE_ELECTRONS",
     "GALSF_RESOLVEDISM_PHOTOION_BILL_HE_ELECTRONS is for GALSF_FB_PHOTOIONIZATION_PER_DIRECTION with SGCHEM and CHEMISTRYNETWORK=17"),
], ids=["birth_comp_without_metals_individual", "cr_full_share_without_cr_fluid", "he_bill_on_net5"])
def test_feedback_extension_guards(tmp_path, cfg_file, extra, message):
    """STL-403, STL-356 and STL-409 extension switches stop the build with a clear #error when prerequisites are missing."""
    lines = (CFG / cfg_file).read_text().splitlines()
    hdr = ["#ifndef GIZMO_config_H", "#define GIZMO_config_H"]
    for l in lines:
        f = l.split()
        if f and f[0][0] != "#":
            k, _, val = f[0].partition("=")
            hdr.append(f"#define {k} {val}")
    for l in extra.splitlines():
        hdr.append(l if l.startswith("#") else f"#define {l}")
    (tmp_path / "GIZMO_config.h").write_text("\n".join(hdr + ["#endif"]) + "\n")
    (tmp_path / "probe.cc").write_text('#include "GIZMO_config.h"\n#include "declarations/precompiler_logic.h"\n')
    r = subprocess.run(["c++", "-std=c++20", "-E", f"-I{tmp_path}", f"-I{REPO / 'src'}", str(tmp_path / "probe.cc")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and message in r.stderr, r.stderr[-2000:]

