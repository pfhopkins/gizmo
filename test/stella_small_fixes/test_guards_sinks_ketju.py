"""Compile-time guards: STL-467 (sink tree maintenance) and STL-471 (KETJU mergers without a handler).

A unit including allvars.h (or galaxy_sf/ketju_coupling.cc), compiled -fsyntax-only with the build's own flags on a scratch
copy of the tree (STELLA_SMALL_GUARD_TREE: the tree to check, default this one); base Config_stella_default.sh.
- STL-467: GALSF_RESOLVEDISM_BH_PROMOTION (sinks that swallow) defines MAINTAIN_TREE_IN_REARRANGE in the Stella config, which
  sets SINK_PARTICLES_MAINTAIN_TREE_IN_REARRANGE (added by the test; not in the Stella configs since STL-599); without that flag it stays undefined, and an upstream sink build
  (test/merge_split_conservation_nometals_sinkfb/Config.sh) leaves it undefined (upstream behaviour unchanged). Before
  (origin/stella_dev): undefined with BH promotion, the rule sat inside SINGLE_STAR_SINK_DYNAMICS.
- STL-471: KETJU_REGULARIZATION + KETJU_PN_REMNANT_TAG without a merge flag, and with BH promotion and KETJU_MERGE_STARS only,
  compile (MSTAR mergers can be off at run time, KetjuEnableBHMergerKicks < 0); ketju_coupling.cc compiles with no merge flag.
  Before: both stop at the STL-427 #error. Run cases: that build (+ the round-1 test hooks) on the round-1 box stops at start-up
  with the STL-471 message when MSTAR mergers are on (KetjuEnableBHMergerKicks 0) and reaches TimeMax with them off (-1).
  KETJU_SINKS without a merge flag is no gap (test_ketju_sinks_merger_without_merge_flag.py).
KETJU cases need KETJU_PATH and KOKKOS_ROOT (skipped otherwise).
Bar: each unit compiles (exit 0) with the expected macro state."""

import os

import pytest

from os.path import join

from small_fixes_common import HOOKS, REPO, TEST_DIR, binary, compile_unit, make_box, run

TREE = os.environ.get("STELLA_SMALL_GUARD_TREE", REPO)
UNIT = """#include "declarations/allvars.h"
#ifndef MAINTAIN_TREE_IN_REARRANGE
#error "GUARD-UNIT: MAINTAIN_TREE_IN_REARRANGE undefined"
#endif
int main() {return 0;}
"""
UNIT_UNDEF = """#include "declarations/allvars.h"
#ifdef MAINTAIN_TREE_IN_REARRANGE
#error "GUARD-UNIT: MAINTAIN_TREE_IN_REARRANGE defined"
#endif
int main() {return 0;}
"""
CASES = {  # name: (added flags, unit, needs KETJU[, base config, dropped flags])
    "stl467_bh_promotion_maintains_tree": (("GALSF_RESOLVEDISM_BH_PROMOTION", "SINK_PARTICLES_MAINTAIN_TREE_IN_REARRANGE"), UNIT, False),
    "stl467_without_flag_unchanged": (("GALSF_RESOLVEDISM_BH_PROMOTION",), UNIT_UNDEF, False, "Config_stella_default.sh", ("SINK_PARTICLES_MAINTAIN_TREE_IN_REARRANGE",)),
    "stl467_upstream_sinks_unchanged": ((), UNIT_UNDEF, False, "test/merge_split_conservation_nometals_sinkfb/Config.sh", ()),
    "stl471_pn_tag_without_merge_flag": (("KETJU_REGULARIZATION", "KETJU_PN_REMNANT_TAG"), '#include "declarations/allvars.h"\nint main() {return 0;}\n', True),
    "stl471_bh_promotion_merge_stars_only": (("KETJU_REGULARIZATION", "KETJU_MERGE_STARS", "GALSF_RESOLVEDISM_BH_PROMOTION"),
                                             '#include "declarations/allvars.h"\nint main() {return 0;}\n', True),
    "stl471_coupling_without_merge_flag": (("KETJU_REGULARIZATION", "KETJU_PN_REMNANT_TAG"), '#include "galaxy_sf/ketju_coupling.cc"\n', True),
}


@pytest.mark.parametrize("name", list(CASES))
def test_guard(name):
    flags, unit, ketju, base, drop = (CASES[name] + ("Config_stella_default.sh", ()))[:5]
    if ketju and not (os.environ.get("KETJU_PATH") and os.environ.get("KOKKOS_ROOT")):
        pytest.skip("KETJU_PATH / KOKKOS_ROOT not set")
    lines = [l for l in open(os.path.join(TREE, base)).read().splitlines() if not (l.split() and l.split()[0] in drop)]
    cfg = "\n".join(lines) + "\n# guard unit\n" + "\n".join(flags) + "\n"
    rc, out = compile_unit(TREE, name, cfg, unit)
    print(f"{name}: tree {TREE}: exit {rc}; STL-427 message {'STL-427' in out}\n" + out[-1500:])
    assert rc == 0, out[-3000:]


@pytest.mark.parametrize("kicks", (0, -1))
def test_stl471_startup_stop_pn_tag(kicks):
    if not os.environ.get("STELLA_AUDIT_BIN_KETJU_PNTAG") and not (os.environ.get("KETJU_PATH") and os.environ.get("KOKKOS_ROOT")):
        pytest.skip("KETJU_PATH / KOKKOS_ROOT not set")
    exe = binary("ketju_pntag", add=HOOKS + ("KETJU_REGULARIZATION", "KETJU_PN_REMNANT_TAG"))
    name = f"g471_kicks{kicks}"
    d = join(TEST_DIR, "run_" + name); os.makedirs(d, exist_ok=True)
    make_box(join(d, "box_ics.hdf5"))
    rc, text, _ = run(name, exe, {"InitCondFile": "box_ics", "TestStarMass": 0, "TimeMax": 1.0e-9, "TimeBetSnapshot": 1.0e-9,
                                  "KetjuRegionRadius": 1.0e-3, "KetjuEnableBHMergerKicks": kicks}, nranks=1, expect_ok=False)
    stopped = rc != 0 and "(STL-471)" in text
    print(f"{name}: exit {rc}, STL-471 stop {stopped}, reached TimeMax {'Simulation ends.' in text}")
    if kicks >= 0:
        assert stopped, text[-2000:]
    else:
        assert rc == 0 and "Simulation ends." in text and "(STL-471)" not in text, text[-2000:]
