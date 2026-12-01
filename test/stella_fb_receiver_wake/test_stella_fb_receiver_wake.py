"""Feedback receivers, the wake and the kick's u limiter (STL-183).

A feedback deposit wakes its receivers. Without RESOLVED_ISM_FB_RAISES_RECEIVER_SIGNAL_SPEED and WAKEUP_MERGE_SPLIT_FROM_OWN_TIMESTEP
an inactive receiver is put on the highest active bin with its pre-injection signal speed; at its next closing kick the forces of
the heated state act over that long step, the u limiter catches the cell and the energy it adds is created (booked as kick_floor).
With the flags the deposit raises the receiver's signal speed and the wake puts it on its own timestep.

Config_stella_default.sh without the two flags (on there since 2026-12-01; each arm sets its own) plus the isolated-feedback test hooks, adiabatic, the
total-energy-exact kick (it books what the limiter adds), TEST_KICK_FLOOR_DUMP and TEST_WAKEUP_DUMP. Uniform 100 K gas of 1 Msun
cells in a periodic box, one 60 Msun star blowing its wind from birth, stellar radiation off, 250 kyr, steps up to 50 kyr (as
the cloud runs), so the gas sits on longer bins than the star and receivers are inactive at a deposit. Two boxes:
- dense: n_H = 1e3, 3.45 pc, gas softening 0.3 pc. The limiter fires without the flags (found in job 242652 after four boxes
  that did not show it: 16 pc wind with a 10 or 50 kyr cap, forced SN, n_H = 1e4 and 1e5).
- thin: n_H = 10, 16 pc, gas softening 0.1 pc: no limiter firing, gravity negligible; used for the wake checks.

Metric and bars, fixed before the first run (2026-11-25), dense box, 2 ranks:
  r = max over the full syncs with feedback of (kick_floor booked so far) / (wind energy booked so far), from energy_step_trace.txt.
  - with the flags: r <= 1e-2 (Uli's bar for the r26 cloud, STL-183); job 242652: 1.96e-4;
  - without them: r > 1e-2 (the problem must be present, otherwise the test shows nothing) and kick lines in the dump; job 242652:
    2.38e-2.
Thin box: both flag states print receiver lines; the first deposit wakes the same receivers, with the flags on no longer bin than
without; with the flags no receiver is woken by a hydro request in place of its own (4 without, job 242652).
"""

import os
import re
import shutil
import subprocess
from os.path import abspath, dirname, join

import pytest

from gizmo.test import build_gizmo_for_test, mpi_launch_command

TEST_NAME = "stella_fb_receiver_wake"
TEST_DIR = dirname(abspath(__file__))
REPO = abspath(join(TEST_DIR, "..", ".."))
EXTRA_FLAGS = ("BOX_PERIODIC", "GRAVITY_NOT_PERIODIC", "GALSF_RESOLVEDISM_ISOLATED_FB_TEST", "OUTPUT_ENERGY_STEP_TRACE",
               "RESOLVEDISM_ADIABATIC_NOCOOL", "HYDRO_KICK_TOTAL_ENERGY_EXACT", "TEST_KICK_FLOOR_DUMP=1e-14", "TEST_WAKEUP_DUMP")
FLAGS = ("RESOLVED_ISM_FB_RAISES_RECEIVER_SIGNAL_SPEED", "WAKEUP_MERGE_SPLIT_FROM_OWN_TIMESTEP")
BUILDS = (("on", FLAGS), ("off", ()), ("own", ("WAKEUP_MERGE_SPLIT_FROM_OWN_TIMESTEP",)))
BOXES = {"dense": (1.0e3, 3.45, 3.0e-4), "thin": (10.0, 16.0, 1.0e-4)}  # n_H [cm^-3], box [pc], gas softening [kpc]
RUNS = (("on", 2, "dense"), ("off", 2, "dense"), ("on", 2, "thin"), ("off", 2, "thin"), ("own", 2, "thin"))
BAR = 1e-2
RUN_TIMEOUT = 5400  # s


def _ratio(out):
    r = 0.0; n = 0
    for l in open(join(out, "energy_step_trace.txt")):
        if l.startswith("SYNC"):
            v = dict(t.split("=", 1) for t in l.split()[1:] if "=" in t)
            fb = float(v["b_fb_wind"]) + float(v["b_fb_sn"])
            if fb > 0:
                r = max(r, abs(float(v["b_kick_floor"])) / fb); n += 1
    return r, n


def _wake_record(text):
    """first deposit step, its receivers, woken cells per step, energy per step, receivers woken by a hydro request"""
    recv = {}; woken = {}; energy = {}; flag = {}
    for m in re.finditer(r"^TEST_KICK_FLOOR_DUMP recv step (\d+) t \S+ ID (\d+) site (\d) ", text, re.M):
        recv.setdefault(int(m.group(1)), set()).add(int(m.group(2)))
    for m in re.finditer(r"^TEST_WAKEUP_DUMP woken step (\d+) ID (\d+) from (\d+) to (\d+) wakeup (-?\d+)", text, re.M):
        woken.setdefault(int(m.group(1)), set()).add((int(m.group(2)), int(m.group(3)), int(m.group(4))))
        flag.setdefault(int(m.group(1)), {})[int(m.group(2))] = int(m.group(5))
    for m in re.finditer(r"^TEST_WAKEUP_DUMP energy step (\d+) t \S+ E (\S+)$", text, re.M):
        energy[int(m.group(1))] = float(m.group(2))
    s0 = min(recv) if recv else None
    replaced = sum(1 for k in recv for i in recv[k] if flag.get(k, {}).get(i, -1) > 0)
    return s0, (recv[s0] if recv else set()), woken, energy, replaced


def _run(binary, fbc, name, nranks, box):
    d = join(TEST_DIR, "run_" + name); out = join(d, "output")
    shutil.rmtree(d, ignore_errors=True); os.makedirs(out)
    os.symlink(REPO, join(d, "gizmo"))
    n_H, box_pc, soft = BOXES[box]
    fbc.make_box(join(d, "box_ics.hdf5"), fbc.ZSUN, n_H=n_H, box_pc=box_pc, T=100.0)
    base = open(join(REPO, "test", "stella_fb_conservation", "stella_fb_conservation.params")).read().splitlines()
    over = {"TestNumStars": 1, "TestStarMass": 60.0, "TimeMax": 2.5e-4, "MaxSizeTimestep": 5.0e-5, "TimeBetStatistics": 5.0e-5,
            "TimeBetSnapshot": 2.5e-4, "TestFUVZero": 1, "BoxSize": box_pc * 1e-3, "SofteningGas": soft}
    lines = [l for l in base if not (l.split() and l.split()[0] in over)] + [f"{k} {v}" for k, v in over.items()]
    open(join(d, "run.params"), "w").write("\n".join(lines) + "\n")
    with open(join(d, "run.log"), "w") as log:
        r = fbc.run_killable(mpi_launch_command(nranks) + [binary, "run.params"], RUN_TIMEOUT, stdout=log, stderr=subprocess.STDOUT, cwd=d)
    text = open(join(d, "run.log")).read()
    assert r.returncode == 0 and "Simulation ends." in text, f"{name}: " + text[-1500:]
    assert "RESOLVEDISM WIND:" in text and "RESOLVEDISM SN:" not in text, f"{name}: wind expected, no SN"
    return text, out


@pytest.fixture(scope="module")
def runs():
    if os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        pytest.skip("builds GIZMO")
    import importlib.util
    spec = importlib.util.spec_from_file_location("fbc", join(REPO, "test", "stella_fb_conservation", "test_stella_fb_conservation.py"))
    fbc = importlib.util.module_from_spec(spec); spec.loader.exec_module(fbc)
    cfg = "".join(l for l in open(join(REPO, "Config_stella_default.sh"))  # the pair is on in the Stella configs: the arms set it
                  if l.split("%")[0].split("#")[0].strip() not in FLAGS)
    open(join(TEST_DIR, "Config.sh"), "w").write(cfg + "\n# test hooks\n" + "\n".join(EXTRA_FLAGS) + "\n")
    binaries = {}
    cwd = os.getcwd(); os.chdir(REPO)
    try:
        for arm, extra in BUILDS:
            build_gizmo_for_test(TEST_NAME, extra_config_flags=extra)
            binaries[arm] = join(TEST_DIR, f"GIZMO_{arm}")
            shutil.move(join(TEST_DIR, "GIZMO"), binaries[arm])
    finally:
        os.chdir(cwd)
    res = {}
    for arm, nranks, box in RUNS:
        text, out = _run(binaries[arm], fbc, f"{arm}_r{nranks}_{box}", nranks, box)
        r, n = _ratio(out)
        res[(arm, nranks, box)] = dict(r=r, n=n, nrecv=text.count("TEST_KICK_FLOOR_DUMP recv"), nkick=text.count("TEST_KICK_FLOOR_DUMP kick"), wake=_wake_record(text),
                                       merged=sum(int(x) for x in re.findall(r"(\d+) particles merged", text)))
        e = res[(arm, nranks, box)]
        print(f"{arm}, {nranks} ranks, {box} box: max kick_floor / wind {r:.3e} over {n} syncs with feedback; dump lines: {e['nrecv']} receivers, "
              f"{e['nkick']} kicks; first deposit at step {e['wake'][0]}; cells merged {e['merged']}")
    return res


def test_problem_present_without_the_flags(runs):
    e = runs[("off", 2, "dense")]
    assert e["nkick"] > 0, "without the flags no kick fired the u limiter above the dump threshold"
    assert e["r"] > BAR, f"without the flags the limiter adds only {e['r']:.3e} of the wind energy in the dense box"


def test_receivers_on_their_own_timestep(runs):
    e = runs[("on", 2, "dense")]
    assert e["n"] > 0 and e["r"] <= BAR, f"with the flags the limiter adds {e['r']:.3e} of the wind energy"


def test_builds_run_and_dump(runs):
    for key in (("on", 2, "thin"), ("off", 2, "thin")):
        assert runs[key]["n"] > 0, f"{key}: no full sync with feedback"
        assert runs[key]["nrecv"] > 0, f"{key}: no receiver line"
        s0, recv, woken, _, _ = runs[key]["wake"]
        assert len(recv) > 0 and len(woken.get(s0, ())) > 0, f"{key}: no receiver woken at the first deposit"
    s0, _, w_on, _, _ = runs[("on", 2, "thin")]["wake"]; _, _, w_off, _, _ = runs[("off", 2, "thin")]["wake"]
    to_on = {i: b for i, _, b in w_on[s0]}; to_off = {i: b for i, _, b in w_off[s0]}
    assert set(to_on) == set(to_off), "the first deposit wakes different cells with and without the flags"
    assert all(to_on[i] <= to_off[i] for i in to_on), "with the flags a receiver was put on a longer bin than without"
    print(f"first deposit: {len(to_on)} receivers woken; bins with the flags {sorted(set(to_on.values()))}, without {sorted(set(to_off.values()))}")


def test_hydro_wake_does_not_replace_the_receiver_wake(runs):
    """with WAKEUP_MERGE_SPLIT_FROM_OWN_TIMESTEP alone (no raised signal speed, which would itself keep hydro requests away) a
    receiver woken in the step of its deposit keeps its own request (-1): no hydro request (> 0) in its place, and it is still woken"""
    n_own, n_on, n_off = (runs[(a, 2, "thin")]["wake"][4] for a in ("own", "on", "off"))
    print(f"receivers woken with a hydro request in place of their own: {n_off} without the flags, {n_own} with the own-timestep wake alone, {n_on} with both flags")
    assert n_off > 0, "the case does not occur in this box without the flags: nothing tested"
    assert n_own == 0 and n_on == 0
    s0, recv_off, w_off, _, _ = runs[("off", 2, "thin")]["wake"]; _, recv_own, w_own, _, _ = runs[("own", 2, "thin")]["wake"]
    assert recv_own == recv_off and {i for i, _, _ in w_own.get(s0, ())} == {i for i, _, _ in w_off.get(s0, ())}, "other cells woken at the first deposit"
