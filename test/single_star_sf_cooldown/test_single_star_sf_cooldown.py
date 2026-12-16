"""single_star_sf_cooldown: the star-formation cool-down of IMF-sampled single stars (GALSF_RESOLVEDISM_SF_CRITERION) and
the hard density cut that overrides it (GALSF_RESOLVEDISM_SF_INSTANT_CUTOFF).

After a draw the parent cell and every cell the new star took gas from form no star by the Jeans-mass path for
SFCooldownFreeFallFraction x their free-fall time (at the density of the draw), counted from their own next star-formation
step; the step in which it runs out still forms none. A cell above nHcutoffSF forms its star in that step, cool-down or not.
The cool-down is kept in restart files, not in snapshots: a start from a snapshot has none.

A periodic lattice of 16^3 (jeans 24^3, quiet cases 32^3) cold 20 Msun cells at n_H ~ 1.1e4 cm^-3 (no gravity) in the converging flow
v_x = -A sin(2 pi x / L): every cell starts below the density threshold and the layers cross it one after another, so
cells nearer x = 0 form stars that take gas from cells still below it. Snapshots half-way between the shortest steps give
each cell's mass loss (a cool-down event), density and step; the births log gives the births. The cool-down is replayed per
cell on its own steps; a merged cell carries the longer of the two cool-downs.

  flow     nHcutoffSF out of reach. No star forms in a step the cool-down holds; cells form again after a cool-down; and
           some form in a step that a clock stopping below the density threshold would still hold (it runs at every density).
  cut      nHcutoffSF ~1.5 rho0, reached by the inner layers during their cool-downs. Cells above the cut form in steps
           where a cool-down is running (past its first step), and no star forms in a cool-down while clearly below the cut.
  merge    cut (threshold 1.05 rho0), cells merging after their first loss: a merged cell with one part in a cool-down holds
           for the longer cool-down.
  bins     cut, with Courant-limited steps (shortest in the compressing layers): donors on longer steps than their parents
           hold for their cool-down on their own steps.
  restart  flow stopped half-way and continued from its restart files (cool-downs kept) and from its last snapshot (reset).
  jeans    one step of cells with Jeans masses on either side of FacSfThreshMJ x DesNumNgb x m: only those below it form stars, and
           with GALSF_RESOLVEDISM_SF_CONVERGING_FLOW_ONLY only those in the converging half of the flow.
"""
from os import environ
from pathlib import Path
from shutil import copytree, rmtree
import subprocess

import h5py
import numpy as np
import pytest

from gizmo.test import (
    build_and_run_test,
    default_mpi_ranks,
    default_omp_threads,
    assert_final_time,
    mpi_launch_command,
    parse_params,
    problem_output_dir,
    write_params_with_overrides,
)

TEST_NAME = "single_star_sf_cooldown"
TEST_DIR = Path(__file__).parent
SPACING, CELL_MASS, FLOW_RATE = 0.384, 20.0, 10.0  # flow: k A dt = 0.01
G_CODE = 6.672e-8 * 1.989e33 / (3.085678e18 * 1e10)  # pc, Msun, km/s
UNIT_DENSITY_CGS = 1.989e33 / 3.085678e18 ** 3
PROTONMASS_CGS, HYDROGEN_MASSFRAC = 1.6726e-24, 0.76
WIDTH = 1e-3  # relative half-width of an event's density in the replay; the density at every birth must agree with the births log within it
MERGE_FLAGS = ("MERGE_SPLIT_HARDCODE_MIN_MASS=19.995",)  # a cell merges after its first loss of 0.005 Msun: its partner is often untouched
RESTART_STEP, RESTART_TIMEMAX = 32, 0.064  # the restart problem stops after step 32 and is continued to 0.064


def n_side(params):
    return int(round(float(params["BoxSize"]) / SPACING))


def jeans_mass(rho, u):
    """mass in a sphere with a diameter of one Jeans length, c_s^2 = gamma (gamma - 1) u, gamma = 5/3"""
    length = np.sqrt(np.pi * 10 / 9 * u / (G_CODE * rho))
    return 4 / 3 * np.pi * rho * (length / 2) ** 3


def jeans_energies(params):
    """internal energies that give Jeans masses between 1/4 and 4 times the limit at the mean density"""
    limit = float(params["FacSfThreshMJ"]) * float(params["DesNumNgb"]) * CELL_MASS
    ratio = 4 ** np.random.default_rng(3).uniform(-1, 1, n_side(params) ** 3)
    return (ratio * limit / jeans_mass(CELL_MASS / SPACING ** 3, 1.0)) ** (2 / 3)


def run(problem, flags=()):
    name = f"{TEST_NAME}_{problem}"
    ic_file = TEST_DIR / f"{name}_ics.hdf5"
    if not ic_file.exists():
        import sys
        sys.path.insert(0, str(TEST_DIR))
        from make_single_star_sf_cooldown_ics import make_single_star_sf_cooldown_ics
        p = parse_params(str(TEST_DIR / f"{name}.params"))
        u = jeans_energies(p) if problem == "jeans" else 0.1  # (km/s)^2: ~10 K
        make_single_star_sf_cooldown_ics(str(ic_file), n_side(p), u, FLOW_RATE)
    build_and_run_test(TEST_NAME, default_mpi_ranks(), default_omp_threads(), extra_config_flags=flags, params_name=name)
    params = parse_params(str(TEST_DIR / f"{name}.params"))
    return params, Path(problem_output_dir(TEST_NAME, name, flags))


def results(outdir, time_max):
    snaps = sorted(outdir.glob("snapshot_*.hdf5"))
    assert snaps, "no snapshots: GIZMO did not run"
    assert_final_time(str(snaps[-1]), TEST_NAME, time_max=time_max)
    births = outdir / "single_star_births.txt"
    rows = np.atleast_2d(np.loadtxt(births)) if births.exists() and births.stat().st_size else np.zeros((0, 12))
    return snaps, rows.reshape(-1, 12)


def continue_run(name, outdir, flag, overrides):
    """Continue a stopped run in a copy of its output, from its restart files (1) or last snapshot (2), with parameter overrides."""
    copy = outdir.parent / f"{outdir.name}_restartflag{flag}"
    if environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        return copy
    if copy.exists():
        rmtree(copy)
    copytree(outdir, copy)
    pfile = write_params_with_overrides(str(TEST_DIR / f"{name}.params"), {**overrides, "OutputDir": str(copy)})
    cmd = mpi_launch_command(default_mpi_ranks(), default_omp_threads()) + ["./GIZMO", pfile, str(flag)]
    cmd += [str(RESTART_STEP)] if flag == 2 else []  # snapshot_032 is the one at the stop time
    environ["OMP_NUM_THREADS"] = str(default_omp_threads())
    with open(TEST_DIR / f"test_{name}_restartflag{flag}.out", "w") as out, open(TEST_DIR / f"test_{name}_restartflag{flag}.err", "w") as err:
        proc = subprocess.run(cmd, cwd=TEST_DIR, stdout=out, stderr=err, check=False)
    assert proc.returncode == 0, f"continuation with RestartFlag {flag} exited with {proc.returncode}"
    return copy


def total_mass(snap):
    with h5py.File(snap, "r") as f:
        return sum(f[f"PartType{t}/Masses"][()].sum() for t in (0, 4) if f"PartType{t}" in f)


def carried(cd_i, cd_j):
    """remaining cool-down of the merged cell: the longer of the two"""
    return np.maximum(cd_i, cd_j)


def replay(params, snaps, rows, time_max, reset_after=None, switch=None):
    """Replay the cool-down of every cell from its events (a birth in it, or a loss of mass between the snapshots around a
    step) on its own steps. Fine steps n tau, tau = TimeBetSnapshot; snapshot n sits at (n + 1/2) tau and gives the step
    each cell is on; a cell forms stars at n tau if that ends its step. A cell gone at snapshot n merged, before the star
    formation of step n, into the cell that gained mass at the pair's centre of mass. reset_after: every cool-down is cleared after
    that step (a start from a snapshot). switch = (step, overrides): parameters changed after that step (a restart).
    The density of an event is the one the code uses: computed at step n and not yet lowered by the mass that leaves. Snapshot n has it
    lowered with the mass and drifted by exp(-div v tau/2), so both are undone. Every cool-down is kept as a lower and an upper bound
    (density + and - WIDTH); a birth between the two is undecided. Cells whose merges or steps the outputs cannot fix are left out from then on."""
    tau = float(params["TimeBetSnapshot"])
    n_cells, n_steps = n_side(params) ** 3 + 1, int(round(time_max / tau))
    steps = rows[:, 0] / tau
    assert np.all(np.abs(steps - np.rint(steps)) < 1e-6), "births off the step grid"
    born = {}  # step -> {parent ID: density of the parent at the draw}
    for r, n in zip(rows, np.rint(steps).astype(int)):
        born.setdefault(n, {})[int(r[1])] = r[11]
    mass, rho, dt, pos, vel, divv = {}, {}, {}, {}, {}, {}
    for s in snaps:
        with h5py.File(s, "r") as f:
            x = float(f["Header"].attrs["Time"]) / tau - 0.5
            if abs(x - round(x)) > 0.01:
                continue
            g, n, box = f["PartType0"], int(round(x)), float(f["Header"].attrs["BoxSize"])
            i = g["ParticleIDs"][()].astype(int)
            mass[n], rho[n], divv[n], dt[n] = (np.full(n_cells, np.nan) for _ in range(4))
            pos[n], vel[n] = np.full((n_cells, 3), np.nan), np.full((n_cells, 3), np.nan)
            mass[n][i], rho[n][i], pos[n][i], vel[n][i] = g["Masses"][()], g["Density"][()], g["Coordinates"][()], g["Velocities"][()]
            divv[n][i] = g["VelocityDivergence"][()]
            dt[n][:] = tau
            if "TimeStep" in g:
                dt[n][i] = g["TimeStep"][()]
    assert sorted(mass) == list(range(n_steps)), f"snapshots after steps {sorted(mass)}, expected 0..{n_steps - 1}"
    k_all = np.concatenate([dt[n] / tau for n in mass])
    k_int = np.rint(k_all).astype(int)
    assert np.all(np.abs(k_all - k_int) < 1e-6) and np.all(k_int >= 1) and np.all(k_int & (k_int - 1) == 0), \
        "a step is not a power-of-two multiple of the snapshot spacing"

    rho_thresh = float(params["CritPhysDensity"]) * PROTONMASS_CGS / UNIT_DENSITY_CGS
    def set_params(p):
        nonlocal rho_cut, frac
        rho_cut = float(p["nHcutoffSF"]) * PROTONMASS_CGS / (HYDROGEN_MASSFRAC * UNIT_DENSITY_CGS)
        frac = float(p["SFCooldownFreeFallFraction"])
    rho_cut = frac = None
    set_params(params)
    t_cool = lambda r: frac * np.sqrt(3 * np.pi / (32 * G_CODE * r))
    c = dict.fromkeys(["held_below_cut", "after_event", "frozen_only", "cut_in_cooldown", "merged_one_armed", "merged_held",
                       "merged_after", "mean_would_free", "long_donor_events", "long_held", "long_after", "followed", "undecided"], 0)
    c["density_error"] = 0.0
    surely_held, maybe_held = set(), set()  # (step, ID) of the followed cells at their evaluations
    # [lower, upper] bound of the remaining cool-down; frozen: a clock that stops below the density threshold; mean: merges give the mass-weighted mean
    clock = {k: np.zeros((2, n_cells)) for k in ("code", "frozen", "mean")}
    block, unsure, had_event = (np.zeros(n_cells, bool) for _ in range(3))
    merged, long_donor = np.zeros(n_cells, bool), np.zeros(n_cells, bool)  # since its last event: a one-armed merge; a donor event off its steps
    for n in range(1, n_steps):
        if switch is not None and n == switch[0] + 1:
            set_params({**params, **switch[1]})
        if reset_after is not None and n == reset_after + 1:
            for a in (*clock.values(), block, unsure, had_event, merged, long_donor):
                a[:] = 0
        m0, m1, T = mass[n - 1], mass[n], dt[n - 1]
        live = ~np.isnan(m0) & ~np.isnan(m1)
        active = live & (n % np.rint(T / tau).astype(int) == 0)
        unsure |= live & (dt[n] != T) & ~active  # step changed off its own sync points: woken
        # merges, before this step's star formation: the cell that gained sits at the centre of mass of the pair
        gain = live & (m1 > m0)
        matched, expected = np.zeros(n_cells, bool), m0.copy()  # expected: the mass before this step's gas collection
        wrap = lambda d: d - box * np.rint(d / box)
        def at_centre(cand, i):  # the cells of cand at the centre of mass of cell i and themselves, drifted one fine step
            d = wrap(pos[n - 1][cand] - pos[n - 1][i]) + (vel[n - 1][cand] - vel[n - 1][i]) * tau
            com = pos[n - 1][i] + vel[n - 1][i] * tau + (m0[cand] / (m0[cand] + m0[i]))[:, None] * d
            return cand[np.linalg.norm(wrap(pos[n][cand] - com), axis=1) < 0.02]
        for i in np.flatnonzero(~np.isnan(m0) & np.isnan(m1)):
            cand = at_centre(np.flatnonzero(gain & (m1 - m0 <= m0[i] * (1 + 1e-9))), i)
            if len(cand) != 1 or matched[cand[0]]:
                unsure[cand if len(cand) else at_centre(np.flatnonzero(live), i)] = True  # none: the merged cell gave away more than it gained
                continue
            j = cand[0]
            matched[j], expected[j] = True, m0[j] + m0[i]
            armed = [(clock["code"][0][k] > 0 or block[k], clock["code"][1][k] > 0 or block[k]) for k in (i, j)]
            one_armed = (armed[0][0] and not armed[1][1]) or (armed[1][0] and not armed[0][1])
            unsure[j] |= unsure[i]
            for k in ("code", "frozen"):
                clock[k][:, j] = carried(clock[k][:, i], clock[k][:, j])
            clock["mean"][:, j] = (m0[i] * clock["mean"][:, i] + m0[j] * clock["mean"][:, j]) / (m0[i] + m0[j])
            block[j] |= block[i]
            had_event[j] |= had_event[i]
            merged[j], long_donor[j] = merged[j] or one_armed, False
            c["merged_one_armed"] += int(one_armed and not unsure[j])
        unsure |= gain & ~matched
        # star formation of the cells whose step ends here
        rho_step = rho[n] * expected / m1 * np.exp(divv[n] * tau / 2)
        below_cut, below_thresh = rho_step * (1 + WIDTH) < rho_cut, rho_step * (1 + WIDTH) < rho_thresh
        (low, high), low_frozen, high_mean = clock["code"].copy(), clock["frozen"][0].copy(), clock["mean"][1].copy()
        run_ = active & ~block  # past the block step: the clock counts its own step off
        for k in clock:
            count = run_ & ~below_thresh if k == "frozen" else run_
            clock[k][:, count] = np.maximum(clock[k][:, count] - T[count], 0.0)
        block[active] = False
        par = np.zeros(n_cells, bool)
        rho_birth = np.full(n_cells, np.nan)
        for i, r in born.get(n, {}).items():
            par[i], rho_birth[i] = True, r
        unsure |= par & ~active  # a birth off the cell's own steps
        par &= active
        sure = par & ~unsure
        if sure.any():
            c["density_error"] = max(c["density_error"], float(np.max(np.abs(rho_step[sure] / rho_birth[sure] - 1))))
        hb, free = sure & (low > 0) & below_cut, sure & (high == 0)
        c["followed"] += int(sure.sum())
        c["undecided"] += int((sure & (low == 0) & (high > 0)).sum())
        c["held_below_cut"] += int(hb.sum())
        c["cut_in_cooldown"] += int((par & run_ & (low > 1.5 * T)).sum())
        c["frozen_only"] += int((free & (low_frozen > 0)).sum())
        c["mean_would_free"] += int((active & ~unsure & (low > 0) & (high_mean == 0) & below_cut & (rho_step * (1 - WIDTH) > rho_thresh)).sum())
        c["after_event"] += int((sure & had_event).sum())
        c["merged_held"] += int((hb & merged).sum())
        c["merged_after"] += int((free & merged).sum())
        c["long_held"] += int((hb & long_donor).sum())
        c["long_after"] += int((free & long_donor).sum())
        surely_held.update((n, int(i)) for i in np.flatnonzero(active & (low > 0) & ~unsure))
        maybe_held.update((n, int(i)) for i in np.flatnonzero(active & ((high > 0) | unsure)))
        # events: births and gas taken; the cool-down starts at the cell's own next step
        ev = par | (live & (m1 < expected * (1 - 1e-12)))
        rho_ev = np.where(par, rho_birth, rho_step)
        off = ev & ~par & ~active  # a donor not on this step: its step is longer than the parent's
        c["long_donor_events"] += int((off & ~unsure).sum())
        long_donor[off], long_donor[par], merged[par] = True, False, False  # followed to the cell's next birth
        for k in clock:
            clock[k][:, ev] = np.maximum(clock[k][:, ev], [t_cool(rho_ev[ev] * (1 + WIDTH)), t_cool(rho_ev[ev] * (1 - WIDTH))])
        block[ev], had_event[ev] = True, True
    return c, surely_held, maybe_held


def check_replay(problem, c):
    assert c["density_error"] < WIDTH, f"{problem}: density at a step off by {c['density_error']:.2g} from the births log: the replay does not have the code's density"
    assert c["undecided"] <= 0.02 * c["followed"], f"{problem}: {c['undecided']} of {c['followed']} births undecided"
    assert c["held_below_cut"] == 0, f"{problem}: {c['held_below_cut']} stars formed by the Jeans-mass path in a step the cool-down holds"


def check_cut(problem, c):
    check_replay(problem, c)
    assert c["cut_in_cooldown"] >= 10, (f"{problem}: only {c['cut_in_cooldown']} births in a running cool-down: above nHcutoffSF a "
                                        f"cell must form its star whatever its cool-down")


@pytest.mark.parametrize("problem", ["flow", "cut", "merge", "bins"])
def test_single_star_sf_cooldown(problem):
    params, outdir = run(problem, MERGE_FLAGS if problem == "merge" else ())
    time_max = float(params["TimeMax"])
    snaps, rows = results(outdir, time_max)
    dm = total_mass(snaps[-1]) / (CELL_MASS * n_side(params) ** 3) - 1
    assert abs(dm) < 1e-10, f"gas + star mass changed by {dm:.3g}"
    c, _, _ = replay(params, snaps, rows, time_max)
    print(f"RESULT {problem}: births {len(rows)}, " + ", ".join(f"{k} {v}" for k, v in c.items()))
    if problem == "flow":
        check_replay(problem, c)
        assert c["after_event"] >= 20, f"only {c['after_event']} births after a cool-down: the cool-down is not exercised"
        assert c["frozen_only"] >= 10, (f"only {c['frozen_only']} births in steps that a clock stopping below the density threshold "
                                        f"would still hold: the cool-down must count down at every density")
        return
    check_cut(problem, c)
    if problem == "merge":
        assert c["merged_held"] == 0, f"{c['merged_held']} births in merged cells in a step the carried cool-down holds"
        assert c["merged_one_armed"] >= 30, f"only {c['merged_one_armed']} merges with one cool-down armed"
    elif problem == "bins":
        assert c["long_donor_events"] >= 20, f"only {c['long_donor_events']} donor events on a longer step than the parent's"
        assert c["long_held"] == 0, f"{c['long_held']} births in donors on a longer step in a step their cool-down holds"


def test_single_star_sf_cooldown_restart():
    params, outdir = run("restart")
    snaps, rows = results(outdir, float(params["TimeMax"]))
    for flag in (1, 2):
        snaps, rows = results(continue_run(f"{TEST_NAME}_restart", outdir, flag, {"TimeMax": RESTART_TIMEMAX}), RESTART_TIMEMAX)
        dm = total_mass(snaps[-1]) / (CELL_MASS * n_side(params) ** 3) - 1
        assert abs(dm) < 1e-10, f"RestartFlag {flag}: gas + star mass changed by {dm:.3g}"
        kept, held_kept, _ = replay(params, snaps, rows, RESTART_TIMEMAX)
        reset, _, held_reset = replay(params, snaps, rows, RESTART_TIMEMAX, reset_after=RESTART_STEP)
        only_old = sum(1 for (n, _) in held_kept - held_reset if n > RESTART_STEP)
        print(f"RESULT restart {flag}: births {len(rows)}, held kept {kept['held_below_cut']}, held reset {reset['held_below_cut']}, "
              f"steps held only by a cool-down from before the restart {only_old}")
        if flag == 1:
            check_replay("RestartFlag 1", kept)
            assert only_old >= 20, f"RestartFlag 1: only {only_old} steps held by a cool-down from before the restart"
        else:
            check_replay("RestartFlag 2", reset)
            assert kept["held_below_cut"] >= 10, (f"RestartFlag 2: only {kept['held_below_cut']} births in steps a cool-down from "
                                                  f"before the restart would hold: the cool-down must reset")


@pytest.mark.parametrize("flags", [(), ("GALSF_RESOLVEDISM_SF_CONVERGING_FLOW_ONLY",)], ids=["all_flows", "converging_only"])
def test_single_star_sf_jeans_mass(flags):
    """Bars: the star-formation rate of every cell in the last snapshot is positive exactly where the Jeans mass is below the limit (and, with the
    flag, the flow converges), every star forms in such a cell, and the limit is tested close by: 200 cells (100 with the flag) on each side
    within 25% of it."""
    params, outdir = run("jeans", flags)
    snaps, rows = results(outdir, float(params["TimeMax"]))
    dm = total_mass(snaps[-1]) / (CELL_MASS * n_side(params) ** 3) - 1
    assert abs(dm) < 1e-10, f"gas + star mass changed by {dm:.3g}"

    def state(snap):
        """Jeans mass / limit, cos(k x) (> 0: converging), star-formation rate by ID"""
        with h5py.File(snap, "r") as f:
            g = f["PartType0"]
            m, x = g["Masses"][()], g["Coordinates"][()][:, 0]
            limit = float(params["FacSfThreshMJ"]) * float(params["DesNumNgb"]) * m
            values = (jeans_mass(g["Density"][()], g["InternalEnergy"][()]) / limit, np.cos(2 * np.pi * x / float(params["BoxSize"])),
                      g["StarFormationRate"][()])
            order = np.argsort(g["ParticleIDs"][()])
            return [v[order] for v in values]

    ratio, converging, rate = state(snaps[-1])
    below, flow = ratio < 1, (converging > 0) | (not flags)
    clear = (np.abs(ratio - 1) > 0.01) & ((np.abs(converging) > 0.25) | (not flags))
    wrong = clear & ((rate > 0) != (below & flow))
    near = [int(np.sum(clear & flow & side & (np.abs(np.log(ratio)) < np.log(1.25)))) for side in (below, ~below)]
    ratio, converging, _ = state(snaps[0])
    i = rows[:, 1].astype(int) - 1  # the IDs are 1 .. N
    stray = (ratio[i] > 1.02) | ((converging[i] < -0.25) & bool(flags))
    print(f"RESULT jeans {'converging' if flags else 'all'}: forming {int(np.sum(rate > 0))} of {len(rate)}, wrong {int(wrong.sum())}, "
          f"within 25% of the limit {near[0]} below {near[1]} above, births {len(rows)}, outside the criterion {int(stray.sum())}")
    assert not wrong.any(), f"JEANS: {int(wrong.sum())} cells with the wrong star-formation decision"
    assert not stray.any(), f"JEANS: {int(stray.sum())} stars formed in cells outside the criterion"
    assert min(near) >= (100 if flags else 200), f"JEANS: only {near} cells within 25% of the limit"
    assert len(rows) >= 50, f"JEANS: only {len(rows)} births"


QUIET = {"nHcutoffSF": "1e9", "SfEffPerFreeFall": "0.2", "SFCooldownFreeFallFraction": "0.0015"}  # star formation sparse, no cut


@pytest.mark.parametrize("problem", ["merge", "bins"])
def test_single_star_sf_cooldown_quiet(problem):
    """merge or bins to half-way, continued from its restart files with sparse star formation: the cells followed from the active
    half (merged with one part armed; donors on a longer step) are no longer armed again by their neighbours, reach the end of
    their cool-down and form."""
    params, outdir = run(f"{problem}_quiet", MERGE_FLAGS if problem == "merge" else ())
    stop = float(params["TimeMax"])
    results(outdir, stop)
    snaps, rows = results(continue_run(f"{TEST_NAME}_{problem}_quiet", outdir, 1, {**QUIET, "TimeMax": RESTART_TIMEMAX}), RESTART_TIMEMAX)
    dm = total_mass(snaps[-1]) / (CELL_MASS * n_side(params) ** 3) - 1
    assert abs(dm) < 1e-10, f"{problem} quiet: gas + star mass changed by {dm:.3g}"
    c, _, _ = replay(params, snaps, rows, RESTART_TIMEMAX, switch=(int(round(stop / float(params["TimeBetSnapshot"]))), QUIET))
    print(f"RESULT {problem} quiet: births {len(rows)}, " + ", ".join(f"{k} {v}" for k, v in c.items()))
    check_replay(f"{problem} quiet", c)
    if problem == "merge":
        assert c["mean_would_free"] >= 10, (f"only {c['mean_would_free']} steps above the density threshold held by the longer of the two cool-downs "
                                            f"but not by their mass-weighted mean: the merge rule is not tested")
        assert c["merged_after"] >= 10, f"only {c['merged_after']} births in merged cells after the carried cool-down"
    else:
        assert c["long_after"] >= 5, f"only {c['long_after']} births in donors on a longer step after their cool-down"
