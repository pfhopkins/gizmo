"""STL-393: the hydrogen closure after a deposit (X_H = 1 - Z - Y) is booked in the element ledger: discriminating version.

The round-1 test (stella_audit_round1/test_bookkeeping.py) could not set the slot-0 offset through a snapshot. Here the build
hook TEST_RAISE_METAL_SLOT0_AFTER_READ=1e-6 raises every gas cell's Metallicity[0] by 1e-6 after the start-up read, so each
deposit's closure moves 1e-6 of the receiver's mass out of H. Run: Config_stella_default.sh + the round-1 test hooks + the hook,
16 pc box (n_H 10, 1 Msun cells, Z 0.014), a 20 Msun star exploding at 1e-6 code time (~1 kyr), TimeMax 2e-6, 2 ranks.
Bar (branch): no element_ledger, metal_ledger or mass finding at the trace bar 1e-12.
Expected before (STELLA_SMALL_BEFORE=1: the tree before the round-1 booking fix, 19bdf149a^, with the same hook): an
element_ledger finding (the H row, ~1e-8 relative)."""

import os
from os.path import join

from small_fixes_common import HOOKS, TEST_DIR, binary, make_box, run
from gizmo.conservation_trace import keep_and_check_traces

BEFORE = bool(os.environ.get("STELLA_SMALL_BEFORE"))


def test_h_closure_booked_with_slot0_offset():
    exe = binary("h393", add=HOOKS + ("TEST_RAISE_METAL_SLOT0_AFTER_READ=1e-6",))
    name = "h393" + ("_before" if BEFORE else "")
    d = join(TEST_DIR, "run_" + name); os.makedirs(d, exist_ok=True)
    make_box(join(d, "box_ics.hdf5"))
    out = run(name, exe, {"InitCondFile": "box_ics", "TestStarMass": 20.0, "TestNumStars": 1, "TestSNTime0": 1.0e-6, "TimeMax": 2.0e-6,
                          "TimeBetSnapshot": 2.0e-6}, nranks=2)[2]
    rep = keep_and_check_traces(out, out)
    bad = [f for f in rep.findings if f["kind"] in ("mass", "element_ledger", "metal_ledger")]
    print(f"{name}: " + ("no ledger finding" if not bad else "; ".join(f"{f['kind']} {f['stage']} n={f['count']} max|rel|={f['max_rel']:.3e}" for f in bad)))
    if BEFORE:
        assert any(f["kind"] == "element_ledger" for f in bad), rep.summary()
    else:
        assert not bad, rep.summary()
