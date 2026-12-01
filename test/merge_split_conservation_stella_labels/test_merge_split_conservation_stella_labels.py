"""test/merge_split_conservation under the Stella configuration with GALSF_SINGLE_STARS_ORIGIN_LABELS_THROUGH_STARS: every origin-label
slot (8 + GALSF_SINGLE_STARS_RECYCLING_GENERATIONS Metallicity slots: metal labels, fresh yields, recycled fractions) conserved per
slot through split and merge, like the other metal slots."""

import os
import re
import sys
from os.path import abspath, dirname, join

sys.path.insert(0, join(dirname(abspath(__file__)), "..", "merge_split_conservation"))
from test_merge_split_conservation import run_merge_split_checks

TEST_NAME = "merge_split_conservation_stella_labels"


def test_merge_split_conservation_stella_labels():
    run_merge_split_checks(TEST_NAME)
    text = open(join(dirname(abspath(__file__)), "output", "checks.txt")).read()
    m = re.search(r"ORIGIN_LABEL_SLOTS first=(\d+) n=(\d+)", text)
    assert m, "the build has no origin labels"
    first, n = int(m.group(1)), int(m.group(2))
    assert n >= 9, f"{n} label slots: the build has no GALSF_SINGLE_STARS_ORIGIN_LABELS_THROUGH_STARS"
    for what in ("split", "merge"):
        checked = [k for k in range(first, first + n) if f"PASS {what}:metal_mass[{k}]" in text]
        assert len(checked) == n, f"{what}: {len(checked)} of {n} label slots checked"
