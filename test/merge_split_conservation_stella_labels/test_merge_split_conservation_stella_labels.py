"""test/merge_split_conservation under the Stella configuration with STELLA_ORIGIN_LABELS_THROUGH_STARS: every origin-label slot
(8 + STELLA_RECYCLING_GENERATIONS) conserved per slot to 1e-14 through split and merge, and the SN ejecta cell's slots 4.. equal
the hand formula from the star's birth labels, with the ledger booking the cell's labelled mass."""

import os
import sys
from os.path import abspath, dirname, join

sys.path.insert(0, join(dirname(abspath(__file__)), "..", "merge_split_conservation"))
from test_merge_split_conservation import run_merge_split_checks

TEST_NAME = "merge_split_conservation_stella_labels"


def test_merge_split_conservation_stella_labels():
    run_merge_split_checks(TEST_NAME)
    lines = open(join(dirname(abspath(__file__)), "output", "checks.txt")).read().splitlines()
    nslot = sum(l.startswith("PASS split:metal_origin_mass[") for l in lines)
    nspawn = sum(l.startswith("PASS sn_spawn_labels:") for l in lines)
    assert nslot >= 9, f"only {nslot} label slots checked: the build has no STELLA_ORIGIN_LABELS_THROUGH_STARS"
    assert nspawn == 1 + 2 * (nslot - 4), f"{nspawn} SN ejecta-cell label checks for {nslot} slots"
