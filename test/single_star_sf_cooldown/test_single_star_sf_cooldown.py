"""single_star_sf_cooldown: the star-formation cool-down of IMF-sampled single stars (GALSF_RESOLVEDISM_SF_CRITERION) and
the hard density cut that overrides it (GALSF_RESOLVEDISM_SF_INSTANT_CUTOFF).

After a draw the parent cell and every cell the new star took gas from form no star by the Jeans-mass path for
SFCooldownFreeFallFraction x their free-fall time (at the density of the draw), counted from their next star-formation
step; the step in which it runs out still forms none. A cell above nHcutoffSF forms its star in that step, cool-down or not.

A periodic lattice of 16^3 cold 20 Msun cells at n_H ~ 1.1e4 cm^-3 (no gravity, fixed step dt) in the converging flow
v_x = -A sin(2 pi x / L): every cell starts below the density threshold and the layers cross it one after another, so
cells nearer x = 0 form stars that take gas from cells still below it. Snapshots half-way between steps give each cell's
mass loss (a cool-down event) and density; the births log gives the births. The cool-down is replayed per cell.

  flow  nHcutoffSF out of reach. No star forms in a step the cool-down holds; cells form again after a cool-down; and
        some form in a step that a clock stopping below the density threshold would still hold (it runs at every density).
  cut   nHcutoffSF ~1.5 rho0, reached by the inner layers during their cool-downs. Cells above the cut form in steps
        where a cool-down is running (past its first step), and no star forms in a cool-down while clearly below the cut.
"""
from pathlib import Path

import h5py
import numpy as np
import pytest

from gizmo.test import (
    build_and_run_test,
    default_mpi_ranks,
    default_omp_threads,
    assert_final_time,
    parse_params,
    problem_output_dir,
)

TEST_NAME = "single_star_sf_cooldown"
TEST_DIR = Path(__file__).parent
DT = 1e-3  # MaxSizeTimestep; TimeMax is a power of two times it
N_SIDE, CELL_MASS, FLOW_RATE = 16, 20.0, 10.0  # flow: k A dt = 0.01
G_CODE = 6.672e-8 * 1.989e33 / (3.085678e18 * 1e10)  # pc, Msun, km/s
UNIT_DENSITY_CGS = 1.989e33 / 3.085678e18 ** 3
PROTONMASS_CGS, HYDROGEN_MASSFRAC = 1.6726e-24, 0.76


def run(problem):
    name = f"{TEST_NAME}_{problem}"
    ic_file = TEST_DIR / f"{name}_ics.hdf5"
    if not ic_file.exists():
        import sys
        sys.path.insert(0, str(TEST_DIR))
        from make_single_star_sf_cooldown_ics import make_single_star_sf_cooldown_ics
        make_single_star_sf_cooldown_ics(str(ic_file), N_SIDE, 0.1, FLOW_RATE)  # u = 0.1 (km/s)^2: ~10 K
    build_and_run_test(TEST_NAME, default_mpi_ranks(), default_omp_threads(), params_name=name)
    params = parse_params(str(TEST_DIR / f"{name}.params"))
    outdir = Path(problem_output_dir(TEST_NAME, name))
    snaps = sorted(outdir.glob("snapshot_*.hdf5"))
    assert snaps, "no snapshots: GIZMO did not run"
    assert_final_time(str(snaps[-1]), TEST_NAME, time_max=float(params["TimeMax"]))
    births = outdir / "single_star_births.txt"
    rows = np.atleast_2d(np.loadtxt(births)) if births.exists() and births.stat().st_size else np.zeros((0, 12))
    return params, snaps, rows.reshape(-1, 12)


def total_mass(snap):
    with h5py.File(snap, "r") as f:
        return sum(f[f"PartType{t}/Masses"][()].sum() for t in (0, 4) if f"PartType{t}" in f)


def replay(params, snaps, rows):
    """Replay the cool-down of every cell from its events (a birth in it, or a loss of mass between the snapshots around a
    step). Star-formation steps are t = n dt, n >= 1; snapshot n sits at (n + 1/2) dt. Returns births held by the cool-down
    while clearly below the cut, births after a cool-down event, births that a clock stopping below the density threshold
    would hold, and births in a running cool-down past its first step."""
    n_cells, n_steps = N_SIDE ** 3, int(round(float(params["TimeMax"]) / DT))
    steps = rows[:, 0] / DT
    assert np.all(np.abs(steps - np.rint(steps)) < 1e-6), "births off the step grid: the steps are not all dt"
    born = {(int(round(n)), int(r[1])): r[11] for r, n in zip(rows, steps)}  # density of the parent at the draw
    mass, rho = {}, {}
    for s in snaps:
        with h5py.File(s, "r") as f:
            x = float(f["Header"].attrs["Time"]) / DT - 0.5
            if abs(x - round(x)) > 0.01:
                continue
            g, n = f["PartType0"], int(round(x))
            i = g["ParticleIDs"][()].astype(int)
            mass[n], rho[n] = np.full(n_cells + 1, np.nan), np.full(n_cells + 1, np.nan)
            mass[n][i], rho[n][i] = g["Masses"][()], g["Density"][()]
    assert sorted(mass) == list(range(n_steps)), f"snapshots after steps {sorted(mass)}, expected 0..{n_steps - 1}"

    rho_thresh = float(params["CritPhysDensity"]) * PROTONMASS_CGS / UNIT_DENSITY_CGS
    rho_cut = float(params["nHcutoffSF"]) * PROTONMASS_CGS / (HYDROGEN_MASSFRAC * UNIT_DENSITY_CGS)
    t_cool = lambda r: float(params["SFCooldownFreeFallFraction"]) * np.sqrt(3 * np.pi / (32 * G_CODE * r))
    held_below_cut = after_event = frozen_only = cut_in_cooldown = 0
    for i in range(1, n_cells + 1):
        block, cd, cd_frozen, unsure, had_event = False, 0.0, 0.0, False, False
        for n in range(1, n_steps):
            # upper bound of the density at step n (compressing flow): the drifted snapshot after it, own loss undone, or the one before
            rho_up = max(rho[n - 1][i], rho[n][i] * mass[n - 1][i] / mass[n][i])
            if block:  # the step after an event: nothing counted off
                block, running = False, False
                held, held_frozen = cd > 0, cd_frozen > 0
            else:
                held, held_frozen, running = cd > 0, cd_frozen > 0, cd > 1.5 * DT
                cd = max(cd - DT, 0.0)
                if not rho_up <= 0.99 * rho_thresh:  # the alternative clock: stops only where the cell is surely below the threshold
                    cd_frozen = max(cd_frozen - DT, 0.0)
            parent = (n, i) in born
            if parent:
                cut_in_cooldown += running
                if not unsure:
                    held_below_cut += held and rho_up <= 0.99 * rho_cut
                    frozen_only += (not held) and held_frozen
                    after_event += had_event
            if parent or mass[n][i] < mass[n - 1][i]:
                tc = t_cool(born[(n, i)] if parent else rho[n - 1][i])
                q = tc / DT
                if abs(q - round(q)) < (0.05 if parent else 0.2) or (cd > 0 and abs(cd - tc) < 0.2 * DT):
                    unsure = True  # this cell's cool-down steps are not certain from the outputs: left out from here on
                cd, cd_frozen, block, had_event = max(cd, tc), max(cd_frozen, tc), True, True
    return held_below_cut, after_event, frozen_only, cut_in_cooldown


@pytest.mark.parametrize("problem", ["flow", "cut"])
def test_single_star_sf_cooldown(problem):
    params, snaps, rows = run(problem)
    dm = total_mass(snaps[-1]) / (CELL_MASS * N_SIDE ** 3) - 1
    assert abs(dm) < 1e-10, f"gas + star mass changed by {dm:.3g}"
    held_below_cut, after_event, frozen_only, cut_in_cooldown = replay(params, snaps, rows)
    print(f"RESULT {problem}: births {len(rows)}, in a cool-down below the cut {held_below_cut}, after a cool-down {after_event}, "
          f"in a step a clock stopped below the threshold would hold {frozen_only}, in a running cool-down {cut_in_cooldown}")
    assert held_below_cut == 0, f"{held_below_cut} stars formed by the Jeans-mass path in a step the cool-down holds"
    if problem == "flow":
        assert after_event >= 20, f"only {after_event} births after a cool-down: the cool-down is not exercised"
        assert frozen_only >= 10, (f"only {frozen_only} births in steps that a clock stopping below the density threshold "
                                   f"would still hold: the cool-down must count down at every density")
    else:
        assert cut_in_cooldown >= 10, (f"only {cut_in_cooldown} births in a running cool-down: above nHcutoffSF a cell must form "
                                       f"its star whatever its cool-down")
