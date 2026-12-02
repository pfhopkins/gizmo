"""Static check: no shipped Stella production config (Config_stella_*.sh) has an effective SINK_*, STARFORGE_*,
STARS_APPROACH_* or SINGLE_STAR_* macro (Uli 2026-12-02: nothing sink-related in Stella; D71) except the upstream alias
SINGLE_STAR_SINK_FORMATION = GALSF_SFR_CRITERION = 64 (kept, STL-599 decision b), the SF criterion is
GALSF_RESOLVEDISM_SF_CRITERION = 64, any other criterion bit stops the build, and the files that read them still compile. Needs the build modules (mpicxx, gsl, hdf5, fftw) like any build."""
import os
import re
import shutil
import subprocess
import tempfile

import pytest

REPO = os.getcwd()
CONFIGS = sorted(f for f in os.listdir(REPO) if f.startswith("Config_stella_") and f.endswith(".sh"))  # the matrix and Config_stella_default.sh
SOURCES = ["core/timestep.cc", "gravity/forcetree.cc", "gravity/gravtree.cc"]


def prepare(cfg, extra):
    d = tempfile.mkdtemp(prefix="stella_cfg_")
    files = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=REPO, capture_output=True, check=True).stdout.split(b"\0")
    for f in files:
        f = f.decode()
        if not f or f.startswith("test/") or not os.path.isfile(os.path.join(REPO, f)):
            continue
        os.makedirs(os.path.dirname(os.path.join(d, f)) or d, exist_ok=True)
        shutil.copy2(os.path.join(REPO, f), os.path.join(d, f))
    shutil.copy(os.path.join(REPO, cfg), os.path.join(d, "Config.sh"))
    with open(os.path.join(d, "Config.sh"), "a") as fh:
        fh.write(extra)
    return d


def dry_compile(d, src):
    obj = src.replace(".cc", ".o")
    out = subprocess.run(["make", "-n", "-W", src, obj], cwd=d, capture_output=True, text=True, check=True).stdout
    cmd = [l for l in out.splitlines() if l.startswith("mpicxx") and " -c " in l][-1]
    return cmd


SINK_FAMILY = re.compile(r"^#define ((?:SINK_|STARFORGE_|STARS_APPROACH_|SINGLE_STAR_)\w*)\b", re.M)  # feature prefixes (TAG_SINK_*, CPU_SINKS are not features; BH_ may appear in KETJU builds)
ALIAS = {"SINGLE_STAR_SINK_FORMATION"}  # upstream alias of GALSF_SFR_CRITERION, kept in Stella (STL-599 decision b); asserted = 64 below
PROBE = ('#include "declarations/allvars.h"\n#if !defined(GALSF_RESOLVEDISM_SF_CRITERION) || ((GALSF_RESOLVEDISM_SF_CRITERION) != 64)\n'
         '#error "GALSF_RESOLVEDISM_SF_CRITERION != 64"\n#endif\n#if !defined(SINGLE_STAR_SINK_FORMATION) || ((SINGLE_STAR_SINK_FORMATION) != 64)\n'
         '#error "SINGLE_STAR_SINK_FORMATION != 64"\n#endif\n')


def header_unit(d, mode):
    """the timestep.cc compile line on a header-only unit (allvars.h; no .cc-local defines); mode -E -dM or -fsyntax-only"""
    with open(os.path.join(d, "probe_allvars.cc"), "w") as fh:
        fh.write(PROBE)
    cmd = dry_compile(d, "core/timestep.cc").replace(" -c ", " " + mode + " ").split(" -o ")[0]
    assert "core/timestep.cc" in cmd, cmd
    return subprocess.run(cmd.replace("core/timestep.cc", "probe_allvars.cc"), shell=True, cwd=d, capture_output=True, text=True)


@pytest.mark.parametrize("cfg", CONFIGS)
def test_stella_config_has_no_sink_family_macro(cfg):
    d = prepare(cfg, "")
    try:
        r = subprocess.run(["make", "GIZMO_config.h"], cwd=d, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]
        r = header_unit(d, "-E -dM")
        assert r.returncode == 0, r.stderr[-1500:]
        effective = sorted(set(SINK_FAMILY.findall(r.stdout)) - ALIAS)
        assert not effective, cfg + ": effective sink/STARFORGE-family macros " + ", ".join(effective)
        for src in SOURCES + ["galaxy_sf/sfr_eff.cc"]:
            cmd = dry_compile(d, src).replace(" -c ", " -fsyntax-only ").split(" -o ")[0]
            r = subprocess.run(cmd, shell=True, cwd=d, capture_output=True, text=True)
            assert r.returncode == 0, f"{cfg} {src}:\n" + r.stderr[-1500:]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_stella_sf_criterion_other_bits_stop_the_build():
    d = prepare("Config_stella_cloud.sh", "")
    try:
        c = open(os.path.join(d, "Config.sh")).read()
        assert "GALSF_SFR_CRITERION=(64)" in c
        open(os.path.join(d, "Config.sh"), "w").write(c.replace("GALSF_SFR_CRITERION=(64)", "GALSF_SFR_CRITERION=(64+2)"))
        r = subprocess.run(["make", "GIZMO_config.h"], cwd=d, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]
        r = header_unit(d, "-fsyntax-only")
        assert r.returncode != 0 and "only bit 64" in r.stderr, r.stderr[-1500:]
    finally:
        shutil.rmtree(d, ignore_errors=True)


@pytest.mark.parametrize("extra,message", [("SINGLE_STAR_SINK_FORMATION=(64)\n", "SINGLE_STAR_SINK_FORMATION is not supported"),
                                           ("GALSF_RESOLVEDISM_SF_CRITERION=(64)\n", "not a Config switch")])
def test_stella_sf_criterion_set_directly_stops_the_build(extra, message):
    d = prepare("Config_stella_cloud.sh", extra)
    try:
        r = subprocess.run(["make", "GIZMO_config.h"], cwd=d, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]
        r = header_unit(d, "-fsyntax-only")
        assert r.returncode != 0 and message in r.stderr, r.stderr[-1500:]
    finally:
        shutil.rmtree(d, ignore_errors=True)


@pytest.mark.parametrize("merge", ["", "KETJU_MERGE_STARS\n", "KETJU_MERGE_BH\n"])
def test_ketju_coupling_compiles_without_or_with_merge_flags(merge):
    """galaxy_sf/ketju_coupling.cc must compile with and without KETJU_MERGE_STARS / KETJU_MERGE_BH. Needs the KETJU headers:
    set KETJU_PATH to a KETJU install (scripts/get_stella_deps.sh) and KOKKOS_ROOT."""
    lib = os.environ.get("KETJU_PATH")
    if not lib or not os.path.isdir(os.path.join(lib, "include", "mstar")):
        pytest.skip("KETJU_PATH not set")
    d = prepare("Config_stella_cloud.sh", "KETJU_REGULARIZATION\nADAPTIVE_GRAVSOFT_FORALL=1\n" + merge)
    try:
        r = subprocess.run(["make", "GIZMO_config.h"], cwd=d, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]
        cmd = dry_compile(d, "galaxy_sf/ketju_coupling.cc").replace(" -c ", " -fsyntax-only ").split(" -o ")[0]
        r = subprocess.run(cmd, shell=True, cwd=d, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_stella_zoom_config_has_no_radiation_pressure():
    """The zoom reference configuration has no radiation pressure (Uli 2026-11-18): after precompiler_logic.h no star-side,
    tree or M1 radiation-pressure macro is defined, and the files that use the band fields still compile."""
    d = prepare("Config_stella_zoom.sh", "")
    try:
        r = subprocess.run(["make", "GIZMO_config.h"], cwd=d, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]
        defs = subprocess.run(dry_compile(d, "core/timestep.cc").replace(" -c ", " -E -dM ").split(" -o ")[0], shell=True, cwd=d, capture_output=True, text=True, check=True).stdout
        for m in ("GALSF_RESOLVEDISM_RADPRESSURE", "GALSF_RESOLVEDISM_RADPRESSURE_TREERAD", "RT_RAD_PRESSURE_FORCES"):
            assert not re.search(r"^#define " + m + r"\b", defs, re.M), "zoom config defines " + m
        for src in ["galaxy_sf/resolvedism_fb.cc", "galaxy_sf/resolvedism_fb_momentum.cc", "cooling/sgchem/chem_interface.cc", "gravity/forcetree.cc"]:
            cmd = dry_compile(d, src).replace(" -c ", " -fsyntax-only ").split(" -o ")[0]
            r = subprocess.run(cmd, shell=True, cwd=d, capture_output=True, text=True)
            assert r.returncode == 0, f"{src}:\n" + r.stderr[-1500:]
    finally:
        shutil.rmtree(d, ignore_errors=True)
