"""STL-429: a gas merge keeps the SF cooldown of the gas that formed the star (GALSF_RESOLVEDISM_MERGE_KEEPS_SF_COOLDOWN).

The merge/split driver of test/merge_split_conservation (case test_merge_sf_cooldown, SFCOOL lines) linked against
Config_stella_default.sh (no test hooks: they need the Test* parameters), flag off (dropped from the config) and on (as the config
sets it). Cells: removed 0.4, surviving 1.0 (code units); the cell
under the cooldown has tau = 3e-4 and the spawn block set, the other neither; both ways round; then a split of a cell with both.
Bar (flag on): merged cooldown = mass-weighted (0.4/1.4 tau, 1.0/1.4 tau), relative 1e-12 (4 ulp if MyFloat is single precision); spawn block 1 (the rule: either
cell's block survives, OR); split: parent and child keep tau and the block; no failed sf_cooldown check (the other driver
checks are not read: merge_rates fails with the pair-flux hook on origin and branch alike, round-1 note).
Expected with the flag off (the defect, strict): removed-cell case 0 / block 0 (lost), surviving-cell case tau / block 1; the
split as above."""

import os
import re
import subprocess
from os.path import join

import pytest

from small_fixes_common import CONFIG_FLAGS, REPO, SMALL_FLAGS, TEST_DIR, binary, driver, write_params

TAU = 3.0e-4  # stored as MyFloat: compared at the driver's rtol


def sfcool(kind, add, drop=()):
    binary(kind, drop=drop, add=add, drivers=("merge_split_driver",))
    d = join(TEST_DIR, "run_sfcool_" + kind)
    os.makedirs(join(d, "output"), exist_ok=True)
    if not os.path.islink(join(d, "gizmo")):
        os.symlink(REPO, join(d, "gizmo"))
    write_params(d, {}, base=join(REPO, "test", "merge_split_conservation_stella_default", "merge_split_conservation_stella_default.params"))
    r = subprocess.run([driver(kind, "merge_split_driver"), "run.params"], capture_output=True, text=True, cwd=d, timeout=600)
    lines = r.stdout.splitlines()
    print("\n".join(l for l in lines if l.startswith("SFCOOL") or "sf_cooldown" in l or l.startswith("DONE")))
    assert [l for l in lines if l.startswith("DONE")], r.stdout[-3000:] + r.stderr[-3000:]
    rows = {}
    for l in lines:
        if l.startswith("SFCOOL"):
            kvs = dict(re.findall(r"(\w+)=(\S+)", l))
            rows[l.split()[1] + ("_" + kvs["cooling"] if "cooling" in kvs else "")] = kvs
    own = [l for l in lines if l.startswith("FAIL") and "sf_cooldown" in l]
    return rows, own


@pytest.mark.parametrize("arm", ("off", "on"))
def test_merge_sf_cooldown(arm):
    rows, failed = sfcool("cfg_" + arm, SMALL_FLAGS if arm == "on" else (), drop=() if arm == "on" else CONFIG_FLAGS)
    assert set(rows) == {"merge_removed", "merge_surviving", "split"}, rows
    rem, sur, spl = rows["merge_removed"], rows["merge_surviving"], rows["split"]
    assert rem["ok"] == "1" and sur["ok"] == "1" and spl["ok"] == "1"
    assert float(spl["parent"]) == float(spl["child"]) == float(spl["want"]) and abs(float(spl["want"]) / TAU - 1) < 1e-6 and spl["block"] == "1,1"
    if arm == "on":
        for r in (rem, sur):
            assert abs(float(r["cooldown"]) - float(r["want"])) <= float(r["rtol"]) * float(r["want"]) and r["block"] == "1", r
        assert not failed, failed
    else:  # the defect: the survivor's own values
        assert float(rem["cooldown"]) == 0.0 and rem["block"] == "0", rem
        assert abs(float(sur["cooldown"]) / TAU - 1) < 1e-6 and sur["block"] == "1", sur
