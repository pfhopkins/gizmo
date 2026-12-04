"""Braginskii viscosity gives the same physical result in different unit systems.

A periodic box of 64 pc (16^3 lattice) of fully ionized gas at n_H = 0.01 cm^-3 and T = 1e7 K carries a shear wave
v_x = 50 km/s sin(2 pi y / 64 pc). The ion mean free path (~19 pc) exceeds the velocity-gradient length (~10 pc), so the
viscosity is saturated, and the wave decays by viscosity in ~1 Myr. The same problem is run with lengths in pc and in kpc
(mass in Msun, velocity in km/s in both). Every coefficient is converted to code units at start-up, so the amplitude of the
wave at the same physical time must agree; it is also required to have decayed well beyond the numerical (inviscid) decay
of ~8%, so a run with no viscosity at all does not pass.
"""

import subprocess
from os import environ
from pathlib import Path

import h5py
import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, default_mpi_ranks, mpi_launch_command

TEST_NAME = "braginskii_units"
TEST_DIR = Path(__file__).resolve().parent
PC = 3.085678e18
N1, L_PC, AMP = 16, 64.0, 50.0  # cells per side, box [pc], shear amplitude [km/s]
T_END_PC = 0.5  # pc/(km/s), ~0.49 Myr


def write_run(run_dir, length_per_pc):
    """ICs and parameter file for the shear wave, with code length = 1/length_per_pc pc."""
    run_dir.mkdir(parents=True, exist_ok=True)
    mp, kB, X = 1.6726e-24, 1.380649e-16, 0.76
    mu = 4.0 / (8 - 5 * (1 - X))  # fully ionized
    rho = 0.01 * mp / X / (1.989e33 / PC**3)  # Msun/pc^3
    u = 1.5 * kB * 1e7 / (mu * mp) / 1e10  # (km/s)^2
    x0 = (np.arange(N1) + 0.5) / N1 * L_PC
    pos = np.stack([g.ravel() for g in np.meshgrid(x0, x0, x0, indexing="ij")], 1)
    vel = np.zeros_like(pos)
    vel[:, 0] = AMP * np.sin(2 * np.pi * pos[:, 1] / L_PC)
    n = len(pos)
    with h5py.File(run_dir / "ics.hdf5", "w") as F:
        h = F.create_group("Header")
        npart = np.array([n, 0, 0, 0, 0, 0])
        for key, val in (("NumPart_ThisFile", npart), ("NumPart_Total", npart), ("NumPart_Total_HighWord", 0 * npart),
                         ("MassTable", np.zeros(6)), ("Time", 0.0), ("NumFilesPerSnapshot", 1), ("Flag_DoublePrecision", 1)):
            h.attrs[key] = val
        p = F.create_group("PartType0")
        p.create_dataset("Coordinates", data=pos * length_per_pc)
        p.create_dataset("Velocities", data=vel)
        p.create_dataset("ParticleIDs", data=np.arange(1, n + 1))
        p.create_dataset("Masses", data=np.full(n, rho * L_PC**3 / n))
        p.create_dataset("InternalEnergy", data=np.full(n, u))
    t_end = T_END_PC * length_per_pc
    params = {"InitCondFile": "ics", "OutputDir": "output", "ICFormat": 3, "SnapFormat": 3, "TimeBegin": 0, "TimeMax": t_end,
              "BoxSize": L_PC * length_per_pc, "TimeBetSnapshot": t_end / 10, "TimeOfFirstSnapshot": 0, "MaxSizeTimestep": t_end / 50,
              "MinSizeTimestep": 0, "UnitLength_in_cm": PC / length_per_pc, "UnitMass_in_g": 1.989e33, "UnitVelocity_in_cm_per_s": 1e5,
              "UnitMagneticField_in_gauss": 1, "GravityConstantInternal": 0, "DesNumNgb": 32, "MaxNumNgbDeviation": 0.1,
              "MaxHsml": 1e10, "MinGasKernelRadiusFractional": 0, "CourantFac": 0.2, "MaxMemSize": 2000, "ShearViscosityCoeff": 1,
              "BulkViscosityCoeff": 0, "InitGasTemp": 0, "MinGasTemp": 10, "ResubmitOn": 0, "ResubmitCommand": "none",
              "TimeBetStatistics": t_end / 10, "ErrTolIntAccuracy": 0.01, "ErrTolTheta": 0.7, "ErrTolForceAcc": 0.001,
              "MaxRMSDisplacementFac": 0.1}
    (run_dir / "run.params").write_text("".join("%s %s\n" % kv for kv in params.items()))


def amplitude(snapshot):
    with h5py.File(snapshot, "r") as F:
        x, v, L = F["PartType0/Coordinates"][:], F["PartType0/Velocities"][:], F["Header"].attrs["BoxSize"]
    return 2 * np.mean(v[:, 0] * np.sin(2 * np.pi * x[:, 1] / L))


@pytest.mark.parametrize("num_mpi_ranks", (min(4, default_mpi_ranks()),))
def test_braginskii_viscosity_unit_invariant(num_mpi_ranks):
    build_gizmo_for_test(TEST_NAME)
    decay = {}
    for unit, length_per_pc in (("pc", 1.0), ("kpc", 1e-3)):
        run_dir = TEST_DIR / ("output_" + unit)
        write_run(run_dir, length_per_pc)
        proc = subprocess.run(mpi_launch_command(num_mpi_ranks) + [str(TEST_DIR / "GIZMO"), "run.params", "0"], cwd=run_dir,
                              env=dict(environ, OMP_NUM_THREADS="1"), capture_output=True, text=True, timeout=1800)
        (run_dir / "run.log").write_text(proc.stdout + proc.stderr)
        assert proc.returncode == 0, "GIZMO failed (%s):\n%s" % (unit, (proc.stdout + proc.stderr)[-3000:])
        snaps = sorted((run_dir / "output").glob("snapshot_*.hdf5"))
        decay[unit] = amplitude(snaps[-1]) / amplitude(snaps[0])
    print("\nshear amplitude A(t_end)/A(0): pc units %.4f, kpc units %.4f" % (decay["pc"], decay["kpc"]))
    assert decay["pc"] == pytest.approx(decay["kpc"], rel=0.01), \
        "the viscous decay depends on the unit of length: A/A0 = %.4f with lengths in pc, %.4f in kpc" % (decay["pc"], decay["kpc"])
    assert decay["kpc"] < 0.8 and decay["pc"] < 0.8, "the wave did not decay by viscosity (A/A0 = %.3f in pc, %.3f in kpc)" % (decay["pc"], decay["kpc"])
