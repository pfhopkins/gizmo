"""STL-468: element abundances on a start with GALSF_RESOLVEDISM_METALS_INDIVIDUAL.

Box: the round-1 16 pc box (n_H 10, 1 Msun cells), Config_stella_default.sh + the round-1 test hooks (double-precision I/O),
InitMetallicity 1 (solar), 1 rank; "flag off" = the config with the flag dropped. Metallicity slots: 0 total Z, 1 H, 2 He, 3..28 C..Zn.
(a) Snapshot start (RestartFlag 2) from a snapshot of the same build with ElementAbundance deleted: the run stops with the
    STL-468 message (endrun 8477), flags off. Expected before (STELLA_SMALL_BEFORE=1, origin build): it starts and the gas is
    pure H (Metallicity[0] = 0, He = 0) in its last snapshot.
(b) The same snapshot with ElementAbundance kept starts and reaches TimeMax (control).
(c) Fresh start (RestartFlag 0) from an IC with a 1-D Metallicity of 0.0014 (Flag_Metals 1): with
    GALSF_RESOLVEDISM_IC_ELEMENTS_FROM_METALLICITY, snapshot_000 has Metallicity[0] = 0.0014 (relative 1e-12) and each element
    slot C..Zn in the same ratio to slot 0 as the flag-off build (relative 1e-12), whose slot 0 is the InitMetallicity 0.0140
    (the defect: the IC value is replaced); He of both on one line through the primordial value (implied Y_p = 1 - HYDROGEN_MASSFRAC of the build,
    0.2935 for SGCHEM network 5: within 1e-9)."""

import os
import shutil
from glob import glob
from os.path import join

import h5py
import numpy as np

from small_fixes_common import CONFIG_FLAGS, HOOKS, SMALL_FLAGS, TEST_DIR, binary, make_box, run

BEFORE = bool(os.environ.get("STELLA_SMALL_BEFORE"))
MET0 = 0.0014
SHORT = {"TestStarMass": 0, "TimeMax": 1.0e-9, "TimeBetSnapshot": 1.0e-9}
ELEMS = slice(3, 29)


def snapshot_start(name, keep_abundance):
    exe = binary("sf_off", drop=CONFIG_FLAGS, add=HOOKS)
    d = join(TEST_DIR, "run_" + name); os.makedirs(d, exist_ok=True)
    make_box(join(d, "box_ics.hdf5"))
    run(name, exe, {"InitCondFile": "box_ics", **SHORT}, nranks=1)
    start = join(d, name + "_start.hdf5")
    shutil.copy(join(d, "output", "snapshot_000.hdf5"), start)
    if not keep_abundance:
        with h5py.File(start, "r+") as f:
            del f["PartType0/ElementAbundance"]
    return run(name, exe, {"InitCondFile": name + "_start", **SHORT, "TimeMax": 2.0e-9}, nranks=1, restart_flag=2, expect_ok=False)


def test_snapshot_without_element_abundance_stops():
    rc, text, out = snapshot_start("ea_missing" + ("_before" if BEFORE else ""), keep_abundance=False)
    stopped = rc != 0 and "(STL-468)" in text
    print(f"ea_missing: exit {rc}, STL-468 stop {stopped}, reached TimeMax {'Simulation ends.' in text}")
    if not BEFORE:
        assert stopped, text[-2000:]
        return
    assert not stopped and "Simulation ends." in text
    with h5py.File(sorted(glob(join(out, "snapshot_*.hdf5")))[-1], "r") as f:
        Z = f["PartType0/Metallicity"][:]
    print(f"before: gas Metallicity[0] max {Z[:, 0].max():.3e}, He max {Z[:, 2].max():.3e}")
    assert Z[:, 0].max() == 0 and Z[:, 2].max() == 0, "before: expected pure H"


def test_snapshot_with_element_abundance_starts():
    rc, text, _ = snapshot_start("ea_kept", keep_abundance=True)
    assert rc == 0 and "Simulation ends." in text and "(STL-468)" not in text, text[-2000:]


def ic_start(kind, add, drop=()):
    exe = binary(kind, drop=drop, add=add)
    name = "ea_ic_" + kind
    d = join(TEST_DIR, "run_" + name); os.makedirs(d, exist_ok=True)
    ic = join(d, "zic_ics.hdf5")
    n = make_box(ic)
    with h5py.File(ic, "r+") as f:
        f["PartType0/Metallicity"] = np.full(n, MET0)
        f["Header"].attrs["Flag_Metals"] = 1
    _, text, out = run(name, exe, {"InitCondFile": "zic_ics", **SHORT}, nranks=1)
    with h5py.File(join(out, "snapshot_000.hdf5"), "r") as f:
        return f["PartType0/Metallicity"][:], text


def test_ic_metallicity_sets_the_element_pattern():
    Zoff, _ = ic_start("sf_off", HOOKS, drop=CONFIG_FLAGS)
    Zon, text = ic_start("sf_on", HOOKS + SMALL_FLAGS)
    print(f"IC Z {MET0}: slot 0 flag off {Zoff[0, 0]:.8e}, on {Zon[0, 0]:.8e}; He off {Zoff[0, 2]:.8f}, on {Zon[0, 2]:.8f}")
    assert "ignoring it" not in text, "the IC Metallicity was not read"
    assert abs(Zon[:, 0] / MET0 - 1).max() <= 1e-12, Zon[:3, 0]
    assert abs(Zoff[:, 0] / 0.014 - 1).max() <= 1e-3, "flag off: expected the InitMetallicity pattern"
    ron, roff = Zon[:, ELEMS] / Zon[:, :1], Zoff[:, ELEMS] / Zoff[:, :1]
    assert (roff > 0).all()
    assert abs(ron / roff - 1).max() <= 1e-12
    yp = (Zon[0, 2] * Zoff[0, 0] - Zoff[0, 2] * Zon[0, 0]) / (Zoff[0, 0] - Zon[0, 0])  # He linear in Z through Y_p
    print(f"implied primordial Y {yp:.8f}")
    assert abs(yp - (1 - 0.7065)) <= 1e-9
