"""Shared procedure for the driven-turbulence tests (turbulent_box, turbsphere): IC writing, run,
Mach-number measurement from snapshots, plot, and the pass/fail checks on the
TURB_DRIVING_TARGET_VRMS_REGION control loop.

Units are pc - km/s - Msun throughout. Gas is isothermal via EOS_ENFORCE_ADIABAT = CS^2, i.e.
P = CS^2 rho^GAMMA. Magnetic fields are written in gauss (UnitMagneticField_in_gauss = 1); GIZMO's
internal field unit is sqrt(4 pi P_unit), in which the magnetic pressure is B^2/2.
"""

import glob
import os
import re
import shutil
from os import path

import h5py
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import ticker

from gizmo.test import build_and_run_test, build_gizmo_for_test, default_mpi_ranks, run_test, variant_output_dir
from gizmo.units import UNIT_LENGTH_IN_CM, UNIT_MASS_IN_G, UNIT_VELOCITY_IN_CM_PER_S

GAMMA = 1.001
CS = 0.2  # isothermal sound speed, km/s
MACH_TARGET = 10.0
T_EDDY = 5.0  # crossing time: box side (turbulent_box) or cloud diameter (turbsphere) over the target v_rms
T_SETTLED = 2 * T_EDDY  # start of the window the steady-state checks use

MAX_MEAN_ERROR = 0.03  # |<Mach>/target - 1| over the settled window
MAX_SETTLED_DEVIATION = 0.1  # max |Mach/target - 1| at any settled snapshot
MAX_OVERSHOOT = 0.1  # max Mach/target - 1 over the whole run, including spin-up from rest

# MHD with constrained gradients at the level STARFORGE runs use (SINGLE_STAR_STARFORGE_DEFAULTS turns it on)
VARIANTS = {"hydro": (), "mhd": ("MAGNETIC", "MHD_CONSTRAINED_GRADIENT=1")}
# Lazy force: TurbAccel is recomputed only on driving updates, the way STARFORGE stirring runs use it. Updates every
# t_cross/20 (t_cross = TurbDrive_MaxWavelength / v_rms = T_EDDY): at t_cross/10, the stirring-run cadence, the loop
# gain lags one update during spin-up and the peak overshoots the target by 13-21%.
LAZY_FLAG = "TURB_DRIVING_UPDATE_FORCE_ON_TURBUPDATE"
LAZY_PARAMS = {"TurbDrive_TimeBetweenTurbUpdates": 0.05 * T_EDDY}

UNIT_PRESSURE_IN_CGS = UNIT_MASS_IN_G * UNIT_VELOCITY_IN_CM_PER_S**2 / UNIT_LENGTH_IN_CM**3
UNIT_B_IN_GAUSS = np.sqrt(4 * np.pi * UNIT_PRESSURE_IN_CGS)  # GIZMO's internal field unit


def pressure(rho):
    return CS**2 * rho**GAMMA


def b_field_gauss(rho, beta):
    """Field strength in gauss giving plasma beta = P / (B^2/2) [code units] at density rho."""
    return np.sqrt(2 * pressure(rho) / beta) * UNIT_B_IN_GAUSS


def write_ics(out, pos, mass, box_size, bz_gauss):
    """Gas at rest, isothermal, with a uniform B_z. Builds without MAGNETIC ignore the field."""
    ngas = len(pos)
    with h5py.File(out, "w") as f:
        npart = np.array([ngas, 0, 0, 0, 0, 0], dtype=np.int32)
        h = f.create_group("Header")
        h.attrs["NumPart_ThisFile"] = npart
        h.attrs["NumPart_Total"] = npart.astype(np.uint32)
        h.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.uint32)
        h.attrs["MassTable"] = np.zeros(6)
        h.attrs["Time"] = 0.0
        h.attrs["Redshift"] = 0.0
        h.attrs["BoxSize"] = box_size
        h.attrs["NumFilesPerSnapshot"] = 1
        h.attrs["Omega0"] = 0.0
        h.attrs["OmegaLambda"] = 0.0
        h.attrs["HubbleParam"] = 1.0
        for flag in ("Flag_Sfr", "Flag_Cooling", "Flag_StellarAge", "Flag_Metals", "Flag_Feedback", "Flag_DoublePrecision"):
            h.attrs[flag] = 0
        g = f.create_group("PartType0")
        g.create_dataset("Coordinates", data=pos)
        g.create_dataset("Velocities", data=np.zeros((ngas, 3), dtype=np.float32))
        g.create_dataset("Masses", data=np.full(ngas, mass, dtype=np.float32))
        g.create_dataset("ParticleIDs", data=np.arange(1, ngas + 1, dtype=np.uint32))
        # P/rho = CS^2 up to rho^(GAMMA-1); EOS_ENFORCE_ADIABAT resets it anyway
        g.create_dataset("InternalEnergy", data=np.full(ngas, CS**2 / (GAMMA - 1), dtype=np.float32))
        g.create_dataset("MagneticField", data=np.tile([0, 0, bz_gauss], (ngas, 1)).astype(np.float32))


def snapshot_stats(snapshot, r_region=None):
    """Mach number (mass-weighted rms velocity about the mean, over the mass-weighted isothermal sound
    speed) and plasma beta (volume-weighted P over B^2/2), of gas within `r_region` of the box centre
    if given, else of all gas. Also the half-mass radius of all gas about its median position."""
    with h5py.File(snapshot, "r") as f:
        hdr = f["Header"].attrs
        t, box = hdr["Time"], hdr["BoxSize"]
        g = f["PartType0"]
        x, m, v, u, rho = (g[k][:] for k in ("Coordinates", "Masses", "Velocities", "InternalEnergy", "Density"))
        b = g["MagneticField"][:] * hdr["UnitMagneticField_In_Gauss"] / UNIT_B_IN_GAUSS if "MagneticField" in g else None
    xc = np.median(x, axis=0)
    r_half = np.median(np.linalg.norm(x - xc, axis=1))  # equal-mass particles
    s = np.linalg.norm(x - box / 2, axis=1) < r_region if r_region else np.ones(len(m), bool)
    m, v, u, rho = m[s], v[s], u[s], rho[s]
    vmean = (m[:, None] * v).sum(0) / m.sum()
    v_rms = np.sqrt((m * ((v - vmean) ** 2).sum(1)).sum() / m.sum())
    mach = v_rms / np.sqrt((GAMMA - 1) * (m * u).sum() / m.sum())
    beta = np.nan
    if b is not None:
        vol = m / rho
        beta = ((GAMMA - 1) * rho * u * vol).sum() / (0.5 * (b[s] ** 2).sum(1) * vol).sum()
    return t, mach, beta, r_half


def history(output_dir, r_region=None):
    snaps = sorted(glob.glob(f"{output_dir}/snapshot_*.hdf5"))
    return np.array([snapshot_stats(s, r_region) for s in snaps]).T


def controller_log(stdout_file):
    """(t, v_rms, gain) at every driving update, from the loop's stdout line."""
    pat = re.compile(r"TURB_DRIVING_TARGET_VRMS_REGION: t=(\S+) v_rms=(\S+) v_target=\S+ gain=(\S+)")
    rows = [m.groups() for m in map(pat.match, open(stdout_file)) if m] if path.isfile(stdout_file) else []
    return np.array(rows, dtype=float).T if rows else np.zeros((3, 0))


def driving_table(stdout_file):
    """Wavevectors of the driving-mode table, from the line init_turb prints for each entry."""
    pat = re.compile(r"\s*Mode: \d+,.* kx=(\S+), ky=(\S+), kz=(\S+),")
    rows = [m.groups() for m in map(pat.match, open(stdout_file)) if m] if path.isfile(stdout_file) else []
    return np.array(rows, dtype=float).reshape(-1, 3)


def check_driving_table(stdout_file):
    """Every entry carries its own cos and sin coefficients, so k and -k are the same real Fourier mode: a table
    holding both drives that mode with twice the power of the others."""
    k = driving_table(stdout_file)
    entries = set(map(tuple, k))
    pairs = sum(tuple(-k_i) in entries for k_i in k) // 2
    print(f"driving table: {len(k)} entries, {pairs} pairs of them at k and -k")
    assert len(k) > 0, f"no driving modes in {stdout_file}"
    assert pairs == 0, f"the driving table holds {pairs} real modes twice, at k and -k ({len(k)} entries)"


# fixed per run, so rerunning some variants does not repaint the others
RUN_COLORS = {("hydro", False): "#2a78d6", ("mhd", False): "#eb6834", ("hydro", True): "#1baf7a", ("mhd", True): "#eda100"}


def plot_runs(test_name, r_region=None):
    """Mach number, driving gain, plasma beta (MHD runs) and, for an isolated cloud, the gas r_half, for every run of
    the test with snapshots on disk, into test/<test_name>/mach_vs_time.png."""
    runs = []
    for (variant, lazy), color in RUN_COLORS.items():
        outdir = variant_output_dir(test_name, VARIANTS[variant] + ((LAZY_FLAG,) if lazy else ()))
        if glob.glob(f"{outdir}/snapshot_*.hdf5"):
            runs.append((variant + (" lazy" if lazy else ""), color, history(outdir, r_region),
                         controller_log(f"{outdir}/test_{test_name}.out")))
    mhd = any(np.isfinite(h[2]).any() for _, _, h, _ in runs)
    n = 2 + mhd + bool(r_region)  # r_half means something for an isolated cloud, not for gas filling a periodic box
    fig, axes = plt.subplots(n, 1, sharex=True, figsize=(6, 2 * n + 1))
    axes[0].axhline(MACH_TARGET, color="0.5", lw=0.8, ls="--")
    handles = []
    for label, color, (t, mach, beta, r_half), log in runs:
        dots = dict(marker="o", ms=4, color=color, mec="white", mew=0.5)
        if log.size:
            axes[0].plot(log[0] / T_EDDY, log[1] / CS, color=color, lw=1)
            axes[1].plot(log[0] / T_EDDY, log[2], color=color, lw=1)
        axes[0].plot(t / T_EDDY, mach, ls="none", **dots)
        handles.append(plt.Line2D([], [], lw=1, label=label, **dots))
        if np.isfinite(beta).any():
            axes[2].semilogy(t / T_EDDY, beta, lw=1, **dots)
        if r_region:
            axes[-1].plot(t / T_EDDY, r_half, lw=1, **dots)
    axes[0].set_ylabel("Mach")
    axes[0].legend(handles=handles, frameon=False, loc="lower right", title="dots: snapshots, lines: loop", title_fontsize="small")
    axes[1].set_yscale("log")
    gains = np.concatenate([log[2] for *_, log in runs if log.size] or [[]])
    if gains.size and gains.max() < 10 * gains.min():  # under a decade, log ticks leave most of the axis unlabeled
        axes[1].yaxis.set_major_locator(ticker.MaxNLocator(5))
        axes[1].yaxis.set_major_formatter(ticker.ScalarFormatter())
        axes[1].yaxis.set_minor_locator(ticker.NullLocator())
    axes[1].set_ylabel("driving gain")
    if mhd:
        axes[2].set_ylabel(r"plasma $\beta$")
    if r_region:
        axes[-1].set_ylim(0, None)
        axes[-1].set_ylabel(r"gas $r_{\rm half}$ [pc]")
    axes[-1].set_xlabel(r"$t / t_{\rm eddy}$")
    fig.savefig(f"test/{test_name}/mach_vs_time.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def run_and_check(test_name, variant, r_region=None, lazy=False, max_ranks=8):
    """lazy adds the lazy-force flag and update cadence; a test whose Config.sh already has them leaves it False."""
    flags = VARIANTS[variant] + ((LAZY_FLAG,) if lazy else ())
    build_and_run_test(test_name, num_mpi_ranks=default_mpi_ranks(max_ranks=max_ranks), extra_config_flags=flags,
                       param_overrides=LAZY_PARAMS if lazy else None)

    outdir = variant_output_dir(test_name, flags)
    log = f"test/{test_name}/test_{test_name}.out"
    if not flags and path.isfile(log):  # the harness keeps a variant's stdout with its output, but not the baseline's
        shutil.copy(log, outdir)
    check_driving_table(f"{outdir}/test_{test_name}.out")
    t, mach, beta, r_half = history(outdir, r_region)
    plot_runs(test_name, r_region)

    settled = t >= T_SETTLED
    assert settled.sum() >= 5, f"only {settled.sum()} snapshots after t = {T_SETTLED}"
    err = mach[settled] / MACH_TARGET - 1
    print(f"{test_name} {variant}{' lazy' if lazy else ''}: settled Mach mean {mach[settled].mean():.3f}, max |error| {np.abs(err).max():.3f}; "
          f"peak Mach {mach.max():.3f}; beta {beta[0]:.3g} -> {beta[-1]:.3g}; r_half {r_half[0]:.3g} -> {r_half[-1]:.3g}")
    assert abs(mach[settled].mean() / MACH_TARGET - 1) < MAX_MEAN_ERROR
    assert np.abs(err).max() < MAX_SETTLED_DEVIATION
    assert mach.max() / MACH_TARGET - 1 < MAX_OVERSHOOT


# Snapshot restart (RestartFlag 2) mid-stirring, against the same run uninterrupted. Snapshots are 1 apart, so
# snapshot N is at t = N.
T_RESTART = 4
T_END = 8
MAX_RESTART_MACH_ERROR = 0.02  # first snapshot after the restart; restoring nothing gives 19% in turbsphere hydro
MAX_RESTART_INJECTED_ERROR = 0.05  # cumulative injected energy at the first snapshot after the restart
MAX_RESTART_GAIN_ERROR = 1e-4  # first driving update, which sees the same state in both runs; 6-digit log


def run_restart_and_check(test_name, variant, r_region=None, lazy=False, max_ranks=8):
    """The driving state is carried through a snapshot restart: the restarted run continues the same driving
    realization, update schedule and controller state as the uninterrupted run."""
    flags = VARIANTS[variant] + ((LAZY_FLAG,) if lazy else ())
    build_gizmo_for_test(test_name, extra_config_flags=flags)
    params = {**(LAZY_PARAMS if lazy else {}), "TimeMax": T_END}
    ranks = default_mpi_ranks(max_ranks=max_ranks)
    tag = variant + ("_lazy" if lazy else "")  # not variant_suffix: InitCondFile must fit GIZMO's parameter string
    ref, rst = f"output_restart_ref_{tag}", f"output_restart_{tag}"
    cwd = os.getcwd()
    os.chdir(f"test/{test_name}")
    try:
        for d in (ref, rst):
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d)
        run_test(test_name, ranks, param_overrides={**params, "OutputDir": ref})
        shutil.copy(f"test_{test_name}.out", f"{ref}/gizmo.out")
        run_test(test_name, ranks, param_overrides={**params, "OutputDir": rst, "InitCondFile": f"{ref}/snapshot_{T_RESTART:03d}"},
                 restart_flag=2)
        shutil.copy(f"test_{test_name}.out", f"{rst}/gizmo.out")
    finally:
        os.chdir(cwd)
    ref, rst = f"test/{test_name}/{ref}", f"test/{test_name}/{rst}"

    # controller: the first update after the restart, made before anything has moved, agrees. Later updates fire on
    # step boundaries, which differ once the restart has rebuilt the timestep hierarchy.
    log_ref, log_rst = controller_log(f"{ref}/gizmo.out"), controller_log(f"{rst}/gizmo.out")
    log_ref = log_ref[:, log_ref[0] >= T_RESTART - 1e-6]
    dt_first = log_rst[0, 0] - log_ref[0, 0] if log_rst.size else np.inf
    gain_err = log_rst[2, 0] / log_ref[2, 0] - 1 if log_rst.size else np.inf

    snap = f"snapshot_{T_RESTART + 1:03d}.hdf5"
    mach_ref, mach_rst = snapshot_stats(f"{ref}/{snap}", r_region)[1], snapshot_stats(f"{rst}/{snap}", r_region)[1]
    mach_err = mach_rst / mach_ref - 1
    with h5py.File(f"{ref}/{snap}") as a, h5py.File(f"{rst}/{snap}") as b:
        inj_err = b["TurbulentDriving"].attrs["CumulativeInjectedEnergy"] / a["TurbulentDriving"].attrs["CumulativeInjectedEnergy"] - 1
    print(f"{test_name} {variant}{' lazy' if lazy else ''} restart at t = {T_RESTART}: first update {dt_first:+.3g} late, gain error {gain_err:+.2e}; "
          f"at t = {T_RESTART + 1}, Mach {mach_rst:.4f} vs {mach_ref:.4f} uninterrupted ({mach_err:+.2e}), "
          f"cumulative injected energy {inj_err:+.2e}")
    assert abs(dt_first) < 1e-4, "first driving update after the restart moved"
    assert abs(gain_err) < MAX_RESTART_GAIN_ERROR, "controller state not carried through the restart"
    assert abs(mach_err) < MAX_RESTART_MACH_ERROR
    assert abs(inj_err) < MAX_RESTART_INJECTED_ERROR, "cumulative injected energy not carried through the restart"

    # the Ornstein-Uhlenbeck sequence depends only on the random-number stream and the update count: bit-identical
    final = f"snapshot_{T_END:03d}.hdf5"
    with h5py.File(f"{ref}/{final}") as a, h5py.File(f"{rst}/{final}") as b:
        for k in ("ModeCoefficients", "RandomNumberGeneratorState"):
            assert np.array_equal(a["TurbulentDriving"][k][:], b["TurbulentDriving"][k][:]), f"TurbulentDriving/{k} diverged"
