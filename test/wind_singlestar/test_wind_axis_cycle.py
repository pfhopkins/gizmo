"""Discrete stellar winds launch cell pairs along three perpendicular axes in turn, drawing a new random frame every
third pair (get_wind_spawn_direction in sinks/sink_swallow_and_kick.cc, mode 2), so that the outflow is isotropic on
average. Which axis a pair takes is read off the star's spawn counter (ID_generation), which advances by two per
pair. Its starting value is inherited from the cell the star formed from and can be odd (a cell that was split, or a
spawned cell). This test restarts (flag 2) a small wind problem from a snapshot in which the counter is even and in
which it is odd, and checks that in both cases the spawned cells leave along more than one axis.

Setup: a 16^3 periodic box of uniform gas (n_H = 100 cm^-3, 0.05 Msun cells) with a 100 Msun main-sequence star at
the centre, the wind fixed by WIND_MDOT/WIND_LUMINOSITY (1e-4 Msun/yr at 3000 km/s) and spawned as 5e-4 Msun cells.
Units pc, Msun, km/s. A run to t = 2e-4 spawns about 20 pairs."""

import os
import shutil

import h5py
import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, run_test, default_mpi_ranks

TEST_NAME = "wind_singlestar"
TEST_DIR = f"test/{TEST_NAME}"
FLAGS = ("WIND_MDOT=0.0001", "WIND_LUMINOSITY=2.83624e+38", "SINGLE_STAR_WIND_MODE=1")
NGRID, M_GAS, M_STAR, M_WIND_CELL = 16, 0.05, 100.0, 5e-4
LARGEST_EIGENVALUE_MAX = 0.6  # second moment of the launch directions: 1/3 isotropic, 1 for a single axis
MIN_SPAWNED = 24


def make_ics(filename, generation):
    """Flag-2 IC: gas on a jittered lattice, the star at the centre with spawn counter `generation`. Single precision
    except positions, as GIZMO reads it without INPUT_IN_DOUBLEPRECISION."""
    rho = 100 * 1.6726e-24 / 0.70 * (3.0857e18 ** 3) / 1.989e33  # Msun/pc^3
    n = NGRID ** 3
    box = (n * M_GAS / rho) ** (1 / 3)
    rng = np.random.default_rng(1)
    g = (np.arange(NGRID) + 0.5) / NGRID * box
    x = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T
    x = (x + rng.uniform(-0.1, 0.1, x.shape) * box / NGRID) % box
    h = (3 * 32 / (4 * np.pi)) ** (1 / 3) * box / NGRID
    with h5py.File(filename, "w") as f:
        npart = np.array([n, 0, 0, 0, 0, 1], dtype=np.uint32)
        hd = f.create_group("Header")
        for k, v in dict(NumPart_ThisFile=npart, NumPart_Total=npart, NumPart_Total_HighWord=np.zeros(6, np.uint32),
                         MassTable=np.zeros(6), Time=0.0, Redshift=0.0, BoxSize=box, NumFilesPerSnapshot=1,
                         Flag_DoublePrecision=0).items():
            hd.attrs[k] = v
        p = f.create_group("PartType0")
        p["Coordinates"] = x
        p["Velocities"] = np.zeros(x.shape, np.float32)
        p["Masses"] = np.full(n, M_GAS, np.float32)
        p["ParticleIDs"] = np.arange(1, n + 1, dtype=np.uint64)
        p["InternalEnergy"] = np.full(n, 1.01531, np.float32)  # 100 K
        p["Density"] = np.full(n, rho, np.float32)
        p["KernelMaxRadius"] = np.full(n, h, np.float32)
        s = f.create_group("PartType5")
        s["Coordinates"] = np.full((1, 3), box / 2)
        s["Velocities"] = np.zeros((1, 3), np.float32)
        s["Masses"] = np.array([M_STAR], np.float32)
        s["ParticleIDs"] = np.array([n + 1], dtype=np.uint64)
        s["ParticleChildIDsNumber"] = np.array([0], dtype=np.uint64)
        s["ParticleIDGenerationNumber"] = np.array([generation], dtype=np.uint64)
        s["Sink_Mass"] = np.array([M_STAR], np.float32)
        s["Sink_InitialMass"] = np.array([M_GAS], np.float32)
        s["ProtoStellarStage"] = np.array([5], dtype=np.int32)
        s["StellarFormationTime"] = np.array([0.0], np.float32)
        s["ProtoStellarAge"] = np.array([0.0], np.float32)
        s["ZAMS_Mass"] = np.array([M_STAR], np.float32)
        s["ProtoStellarRadius_inSolar"] = np.array([10.0 * M_STAR], np.float32)
        s["StarLuminosity_Solar"] = np.array([1e6], np.float32)
    return box


def launch_directions(snapshot):
    """Unit vectors from the star to every spawned wind cell still present."""
    with h5py.File(snapshot, "r") as f:
        box = f["Header"].attrs["BoxSize"]
        spawned_id = f["Header"].attrs["Spawned_Cell_ID"]
        ids = f["PartType0/ParticleIDs"][:]
        sel = (ids == spawned_id) | (ids == spawned_id + 1)
        d = f["PartType0/Coordinates"][:][sel] - f["PartType5/Coordinates"][0]
    d -= box * np.round(d / box)
    return d / np.linalg.norm(d, axis=1)[:, None]


@pytest.mark.parametrize("generation", [0, 1], ids=["even_counter", "odd_counter"])
def test_wind_axis_cycle(generation):
    build_gizmo_for_test(TEST_NAME, 0, FLAGS)
    cwd = os.getcwd()
    os.chdir(TEST_DIR)
    try:
        outdir = f"output_axis_cycle_gen{generation}"
        shutil.rmtree(outdir, ignore_errors=True)
        ic = f"axis_cycle_gen{generation}_000"
        box = make_ics(f"{ic}.hdf5", generation)
        run_test(TEST_NAME, min(default_mpi_ranks(), 4), 0, restart_flag=2,
                 param_overrides={"InitCondFile": ic, "OutputDir": outdir, "BoxSize": box, "TimeBegin": 0.0,
                                  "TimeMax": 2e-4, "TimeOfFirstSnapshot": 2e-4, "TimeBetSnapshot": 1e-4,
                                  "MaxSizeTimestep": 1e-5, "Sink_outflow_particlemass": M_WIND_CELL})
        n = launch_directions(sorted(os.path.join(outdir, s) for s in os.listdir(outdir) if s.startswith("snapshot_"))[-1])
    finally:
        os.chdir(cwd)
    assert len(n) >= MIN_SPAWNED, f"only {len(n)} wind cells spawned, too few to judge the directions"
    eig = np.sort(np.linalg.eigvalsh(n.T @ n / len(n)))[::-1]
    assert eig[0] < LARGEST_EIGENVALUE_MAX, (
        f"spawn counter {generation}: {len(n)} wind cells, second-moment eigenvalues {np.round(eig, 3)}: "
        f"the pairs are not cycling through three axes")
