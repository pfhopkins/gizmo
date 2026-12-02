"""Shared helpers of test/stella_small_fixes: the round-1 harness (binaries, boxes, runs) and a compile-only guard unit.

Binaries: STELLA_AUDIT_BIN_<KIND> names a prebuilt GIZMO (the Slurm job builds each in its own copy of the tree); otherwise the
round-1 harness builds Config_stella_default.sh plus the flags. Units: kpc, 1e10 Msun, km/s."""

import os
import shlex
import shutil
import subprocess
import sys
from os.path import abspath, basename, dirname, join, normpath

TEST_DIR = dirname(abspath(__file__))
sys.path.insert(0, join(TEST_DIR, "..", "stella_audit_round1"))
import audit_round1_common  # noqa: E402
from audit_round1_common import HOOKS, REPO, binary, driver, kv, make_box, write_params  # noqa: E402,F401

audit_round1_common.TEST_DIR = TEST_DIR  # run directories and builds of these tests live here
ROUND1_BASE = join(TEST_DIR, "..", "stella_audit_round1", "base.params")


def run(name, exe, params, nranks=2, restart_flag=0, base=None, expect_ok=True):
    """audit_round1_common.run with the round-1 base.params as the default parameter file."""
    return audit_round1_common.run(name, exe, params, nranks=nranks, restart_flag=restart_flag, base=base or ROUND1_BASE, expect_ok=expect_ok)

CONFIG_FLAGS = ("GALSF_RESOLVEDISM_MERGE_KEEPS_SF_COOLDOWN", "GALSF_RESOLVEDISM_IC_ELEMENTS_FROM_METALLICITY",
                "SINK_PARTICLES_MAINTAIN_TREE_IN_REARRANGE")  # on in the Stella configs (Uli 2026-11-29; the last one removed 2026-12-02, STL-599); the "off" arms drop them
SMALL_FLAGS = ("OUTPUT_MERGE_SF_COOLDOWN_COUNTS",)  # added to the "on" arms


def compile_unit(tree, name, config, unit):
    """config (text of Config.sh) in a scratch copy of tree; unit (C++ including allvars.h) compiled -fsyntax-only with the
    flags of core/main.cc. Returns (exit code, compiler output)."""
    d = join(TEST_DIR, "guard_tree_" + name + "_" + basename(normpath(tree)))
    if not os.path.isdir(d):
        shutil.copytree(tree, d, ignore=shutil.ignore_patterns(".git", "*.o", "test", "GIZMO*", "output*"), symlinks=True)
    open(join(d, "Config.sh"), "w").write(config)
    subprocess.run(["make", "-f", "config-makefile"], cwd=d, env=dict(os.environ, CONFIG="Config.sh", PERL="/usr/bin/perl"), capture_output=True)
    dry = subprocess.run(["make", "-n", "-B", "core/main.o"], capture_output=True, text=True, cwd=d).stdout.splitlines()
    line = [l for l in dry if " -c core/main.cc" in l]
    if not line:
        return 1, "no compile line for core/main.cc (make -n):\n" + "\n".join(dry[-20:])
    open(join(d, "guard_unit.cc"), "w").write(unit)
    cc = shlex.split(line[-1])
    cc[cc.index("core/main.cc")] = "guard_unit.cc"
    i = cc.index("-o"); del cc[i:i + 2]
    r = subprocess.run(cc + ["-fsyntax-only"], capture_output=True, text=True, cwd=d)
    return r.returncode, r.stdout + r.stderr
