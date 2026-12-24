"""KETJU regions in the run itself: four binaries, each a region that MSTAR integrates over the steps of the run, against their
Kepler orbits, across a stop and restart in the middle of their steps, and on 1, 2 and 4 MPI tasks.
The tests are skipped where MSTAR is not installed (scripts/get_ketju.sh)."""
import os
import re
import shutil
import subprocess
from glob import glob
from os import path

import h5py
import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, mpi_launch_command, parse_params, run_test
from make_ketju_regions_ics import AU, BINARIES, G, KMS, KPC, MSUN, UNIT_MASS, UNIT_TIME, relative_orbit, write_ics

TEST_NAME = "ketju_regions"
TEST_DIR = path.dirname(path.abspath(__file__))
FIELDS = ("Coordinates", "Velocities", "Masses", "ParticleIDs", "TimeStep")
# Largest errors against the Kepler orbits. Energy, angular momentum and eccentricity vector: KetjuIntegrationTolerance is 1e-12, and
# the tide of the other binaries, (M_others / M) (a / d)^3 per radian with d = 5.7e5 AU, adds up to 1e-10 over the run (measured: with
# the binaries four times closer these three errors are 64 times larger, 1.1e-8). Measured on 1, 2 and 4 tasks: energy up to 4.5e-10,
# angular momentum up to 7.2e-10, eccentricity vector up to 1.4e-9 (the largest on 4 tasks).
# Time: MSTAR ends each integration within 1e-6 of its length of the time asked for (its output_time_relative_tolerance, which the code
# does not change), and the code takes the state as that of the time asked for, so a pair may be ahead or behind on its orbit by up to
# 1e-6 of the time elapsed; measured up to 2.3e-7 of it. A change of the last bit of one initial position moves the stars by as much
# as two task counts differ (some 1e-5 to 1e-4 of a semi-major axis): MSTAR lands on another end time within that tolerance. Runs
# on different task counts therefore agree in the orbits to these bars, not bit for bit.
BARS = dict(energy=5e-9, momentum=5e-9, eccentricity=5e-9, time=1e-6)


@pytest.fixture(scope="module")
def mstar_commit():
    """the commit of the MSTAR install the build uses, from its ketju.stamp ("unknown" for an install without one)"""
    asked = subprocess.run(["make", "-s", "--no-print-directory", "-C", "src", "CONFIGVARS=KETJU_REGULARIZATION", "ketju-path"], capture_output=True, text=True)
    ketju = dict(re.findall(r"^(KETJU_\w+)='(.*)'$", asked.stdout, re.M))
    assert "KETJU_OK" in ketju, asked.stdout + asked.stderr
    if ketju["KETJU_OK"] != "1":
        pytest.skip(f"no MSTAR install at {ketju['KETJU_PATH']}: run scripts/get_ketju.sh")
    stamp = path.join(ketju["KETJU_PATH"], "ketju.stamp")
    if not path.exists(stamp):
        return "unknown"
    with open(stamp) as f:
        return re.search(r"^commit: (\w+)$", f.read(), re.M)[1]


@pytest.fixture(scope="module")
def runs(mstar_commit):
    """one build for all tests; run(tag, tasks, stops, changed) makes a run once and returns its output directory and stop times"""
    write_ics(path.join(TEST_DIR, "ketju_regions_ics.hdf5"))
    build_gizmo_for_test(TEST_NAME, 1)
    done = {}

    def run(tag, tasks, stops=0, changed=None):
        """a run on the given number of tasks, with one snapshot file per task. stops > 0: the run is stopped at its first
        step that many times (a file "stop" in the output directory, which the code looks for at its first step), each time
        continued from the restart files, and then run to the end"""
        if tag in done:
            return done[tag]
        out, kept = path.join(TEST_DIR, "output"), path.join(TEST_DIR, f"output_{tag}")
        shutil.rmtree(out, ignore_errors=True); shutil.rmtree(kept, ignore_errors=True)
        os.makedirs(out)
        params = {"NumFilesPerSnapshot": tasks, **(changed or {})}
        stopped_at = []
        cwd = os.getcwd(); os.chdir(TEST_DIR)
        try:
            for leg in range(stops + 1):
                if leg < stops:
                    open(path.join(out, "stop"), "w").close()
                if leg == 0 and stops == 0:
                    run_test(TEST_NAME, tasks, 1, param_overrides=params, log_suffix=f"_{tag}")
                    continue
                if leg == 0:  # the harness would refuse a run that stops before TimeMax
                    run_test(TEST_NAME, tasks, 1, param_overrides=params, log_suffix=f"_{tag}_leg0", allow_nonzero_exit=True)
                else:
                    with open(f"test_{TEST_NAME}_{tag}_leg{leg}.out", "w") as log:
                        subprocess.run(mpi_launch_command(tasks, 1) + ["./GIZMO", f"{TEST_NAME}_override.params", "1"], stdout=log, stderr=subprocess.STDOUT, check=True)
                with open(f"test_{TEST_NAME}_{tag}_leg{leg}.out") as f:
                    log = f.read()
                if leg < stops:
                    steps = re.findall(r"^Sync-Point \d+, Time: (\S+?),", log, re.M)
                    assert steps and "Final time=" not in log and not path.exists(path.join(out, "stop")), f"leg {leg} did not stop at its first step:\n{log[-2000:]}"
                    stopped_at.append(float(steps[-1]))
                else:
                    assert "Final time=" in log, f"the last leg did not reach TimeMax:\n{log[-2000:]}"
        finally:
            os.chdir(cwd)
        shutil.move(out, kept)
        done[tag] = (kept, stopped_at)
        return done[tag]
    return run


def snapshots(directory):
    """the snapshots of a run in the order of time: for each the time and the stars in the order of their IDs, with the task
    that wrote each (one file per task)"""
    result = []
    for number in sorted({re.search(r"snapshot_(\d+)", f)[1] for f in glob(path.join(directory, "snap*", "*.hdf5")) + glob(path.join(directory, "snapshot_*.hdf5"))}):
        files = sorted(glob(path.join(directory, f"snapdir_{number}", "*.hdf5")) + glob(path.join(directory, f"snapshot_{number}*.hdf5")))
        stars = {k: [] for k in FIELDS + ("Task",)}
        for name in files:
            with h5py.File(name, "r") as f:
                time = float(f["Header"].attrs["Time"])
                if "PartType4" not in f:
                    continue
                for k in FIELDS:
                    stars[k].append(f["PartType4"][k][:])
                task = re.search(r"\.(\d+)\.hdf5$", name)
                stars["Task"].append(np.full(len(stars["ParticleIDs"][-1]), int(task[1]) if task else 0))
        stars = {k: np.concatenate(v) for k, v in stars.items()}
        order = np.argsort(stars["ParticleIDs"])
        result.append((time, {k: v[order] for k, v in stars.items()}))
    return result


def orbit_errors(b, t, x, v):
    """errors of a pair's state (code units) at code time t against the Kepler orbit of binary b: energy and angular momentum
    (relative), eccentricity vector, and the time by which the pair is ahead or behind, as a fraction of t"""
    def elements(r, w):
        mu = G * sum(b["m"]) * MSUN; d = np.linalg.norm(r); energy = 0.5 * w @ w - mu / d; a = -mu / (2 * energy)
        spin = np.cross(r, w); ecc = np.cross(w, spin) / mu - r / d
        esin, ecos = r @ w / np.sqrt(mu * a), 1 - d / a
        return energy, spin, ecc, np.arctan2(esin, ecos) - esin
    e0, l0, ecc0, m0 = elements(*relative_orbit(b, t * UNIT_TIME))
    e1, l1, ecc1, m1 = elements((x[0] - x[1]) * KPC, (v[0] - v[1]) * KMS)
    mean_motion = np.sqrt(G * sum(b["m"]) * MSUN / (b["a"] * AU)**3)
    return dict(energy=abs(e1 / e0 - 1), momentum=np.linalg.norm(l1 - l0) / np.linalg.norm(l0), eccentricity=np.linalg.norm(ecc1 - ecc0),
                time=abs((m1 - m0 + np.pi) % (2 * np.pi) - np.pi) / (mean_motion * t * UNIT_TIME))


def in_mid_step(time, step):
    """whether a particle with this step is inside it at this time: steps start at multiples of their length"""
    phase = time / step
    return abs(phase - round(phase)) > 1e-6


def test_kepler_orbits(runs):
    """every binary on its Kepler orbit at every snapshot, most of which fall inside the steps of the regions"""
    directory, _ = runs("tasks1", 1)
    snaps = snapshots(directory)
    time_max = float(parse_params(path.join(TEST_DIR, f"{TEST_NAME}.params"))["TimeMax"])
    assert len(snaps) >= 10 and abs(snaps[-1][0] / time_max - 1) < 1e-12
    worst = dict(energy=0.0, momentum=0.0, eccentricity=0.0, time=0.0); mid_step = np.zeros(len(BINARIES), dtype=int); steps = []
    for time, s in snaps[1:]:
        assert np.array_equal(s["ParticleIDs"], np.arange(1, 2 * len(BINARIES) + 1))
        for k, b in enumerate(BINARIES):
            i = slice(2 * k, 2 * k + 2)
            assert s["TimeStep"][2 * k] == s["TimeStep"][2 * k + 1], "the two stars of a region are on different steps"
            mid_step[k] += in_mid_step(time, s["TimeStep"][2 * k])
            assert np.array_equal(s["Masses"][i] * UNIT_MASS / MSUN, b["m"]) or np.allclose(s["Masses"][i] * UNIT_MASS / MSUN, b["m"], rtol=1e-15, atol=0)
            err = orbit_errors(b, time, s["Coordinates"][i], s["Velocities"][i])
            worst = {q: max(worst[q], err[q]) for q in worst}
        steps.append(s["TimeStep"][::2])
    print(f"RESULT ketju_regions kepler: {len(snaps) - 1} snapshots, inside a step of binary k: {mid_step.tolist()}, steps {np.unique(np.array(steps)).tolist()}, "
          + ", ".join(f"{q} {x:.2e}" for q, x in worst.items()))
    assert mid_step.min() >= 3, "too few snapshots inside the steps of a region"
    assert len(np.unique(np.array(steps))) >= 2, "all regions are on one step"
    assert {q: x for q, x in worst.items() if not x < BARS[q]} == {}


def identical(a, b):
    """whether two runs wrote the same snapshots, bit for bit: every dataset of every particle, in the order of the IDs (a restart
    leaves the particles on other tasks, and so in other files, than the uninterrupted run)"""
    def content(directory):
        result = {}
        for name in sorted(glob(path.join(directory, "snap*", "*.hdf5")) + glob(path.join(directory, "snapshot_*.hdf5"))):
            with h5py.File(name, "r") as f:
                number = re.search(r"snapshot_(\d+)", name)[1]
                result[number, "Time"] = np.float64(f["Header"].attrs["Time"])
                for g in f:
                    for k in (f[g] if g.startswith("PartType") else ()):
                        result.setdefault((number, g), {}).setdefault(k, []).append(f[g][k][:])
        for key, data in result.items():
            if key[1] != "Time":
                data = {k: np.concatenate(x) for k, x in data.items()}; order = np.argsort(data["ParticleIDs"])
                result[key] = {k: x[order].tobytes() for k, x in data.items()}
        return result
    a, b = content(a), content(b)
    assert sum(g == "PartType4" and "Coordinates" in data for (_, g), data in a.items()) >= 10
    return a.keys() == b.keys() and all(np.array_equal(a[key], b[key]) if key[1] == "Time" else a[key] == b[key] for key in a)


def test_restart_inside_a_step(runs):
    """a run stopped three times at the first step after its start or restart, and continued from the restart files, writes
    the snapshots of the uninterrupted run, bit for bit. Each stop is inside a step of a region, and the next snapshot inside
    that same step: it needs the start of the step, which only the restart files hold"""
    # bit for bit only if both runs build the tree at the same steps: a restart builds it anew, so here every step does (TreeDomainUpdateFrequency)
    often = {"TimeBetSnapshot": 2.2e-8, "TimeMax": 1e-6, "TreeDomainUpdateFrequency": 0.1}
    straight, _ = runs("straight", 2, changed=often)
    stopped, times = runs("restarted", 2, stops=3, changed=often)
    snaps = snapshots(straight)
    inside = []  # per stop, the binaries that are inside a step, with the next snapshot inside that same step
    for t in times:
        _, before = [s for s in snaps if s[0] <= t][-1]; time, after = [s for s in snaps if s[0] > t][0]
        step = before["TimeStep"][::2]
        inside.append([k for k in range(len(BINARIES)) if in_mid_step(t, step[k]) and np.floor(t / step[k]) == np.floor(time / step[k]) and step[k] == after["TimeStep"][2 * k]])
    print(f"RESULT ketju_regions restart: stops at {times}, inside a step of binaries {inside}")
    assert len(times) == 3 and sum(len(k) > 0 for k in inside) >= 2, "the stops are not inside steps of a region that hold the next snapshot"
    assert identical(straight, stopped)


@pytest.mark.parametrize("tasks", [2, 4])
def test_task_counts(runs, tasks):
    """the run on several tasks against the run on one: regions with their stars on different tasks, and the same orbits"""
    one, many = snapshots(runs("tasks1", 1)[0]), snapshots(runs(f"tasks{tasks}", tasks)[0])
    assert [t for t, _ in one] == [t for t, _ in many]
    split = sum(s["Task"][2 * k] != s["Task"][2 * k + 1] for _, s in many for k in range(len(BINARIES)))
    worst = dict(energy=0.0, momentum=0.0, eccentricity=0.0, time=0.0); difference = 0.0
    for (time, a), (_, s) in zip(one[1:], many[1:]):
        assert np.array_equal(s["TimeStep"], a["TimeStep"]), "the steps depend on the number of tasks"
        for k, b in enumerate(BINARIES):
            i = slice(2 * k, 2 * k + 2)
            err = orbit_errors(b, time, s["Coordinates"][i], s["Velocities"][i])
            worst = {q: max(worst[q], err[q]) for q in worst}
            dx, dv = np.diff(s["Coordinates"][i] - a["Coordinates"][i], axis=0), np.diff(s["Velocities"][i] - a["Velocities"][i], axis=0)
            difference = max(difference, np.linalg.norm(dx) * KPC / (b["a"] * AU), np.linalg.norm(dv) / np.linalg.norm(np.diff(a["Velocities"][i], axis=0)))
    print(f"RESULT ketju_regions {tasks} tasks: {split} pairs on two tasks in {len(many)} snapshots, difference to one task {difference:.2e}, "
          + ", ".join(f"{q} {x:.2e}" for q, x in worst.items()))
    assert split > 0, "no region has its stars on different tasks"
    assert {q: x for q, x in worst.items() if not x < BARS[q]} == {}
