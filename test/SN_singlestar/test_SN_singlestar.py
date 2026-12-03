"""SN_singlestar test: Sedov-Taylor blast driven by an actual single-star supernova.

A 10 Msun, 50 Myr-old star at the center of a 50000 Msun, n_H = 100 cm^-3 box goes
supernova on the first timestep, depositing 1e51 erg into the surrounding gas.

Three variants are tested:
  1. Adiabatic (no cooling): verifies the shock radius and density jump match the
     analytic Sedov solution at early time (t ~ 0.015 code units).
  2. With COOLING: verifies the blast still produces a recognizable shell at the
     Sedov radius (before the radiative phase sets in).
  3. With COOLING + SINGLE_STAR_FB_RAD: same shell check, with the star's own radiative
     feedback also active. RAD needs COOLING to mean anything, so it is not tested alone.
"""

import pytest
import numpy as np
from scipy.stats import binned_statistic
from matplotlib import pyplot as plt
from glob import glob
import h5py
import shutil
from os import chdir, getcwd

from meshoid import Meshoid
from gizmo.test import (
    build_and_run_test,
    build_gizmo_for_test,
    run_test,
    default_mpi_ranks,
    default_omp_threads,
    flush_colorbar,
    assert_final_time,
    get_final_snapshot,
    variant_output_dir,
)
from pathlib import Path

TEST_NAME = "SN_singlestar"
TEST_DIR = Path(__file__).parent

# Code units: pc, Msun, km/s. Energy unit = Msun*(km/s)^2 = 1.989e43 erg.
E_SN_CGS = 1.0e51
ENERGY_UNIT_CGS = 1.989e43
E_SN_CODE = E_SN_CGS / ENERGY_UNIT_CGS

X_H = 0.70
M_PROTON_G = 1.6726e-24
PC_IN_CM = 3.0857e18
MSUN_IN_G = 1.989e33
RHO_AMBIENT_CODE = (100.0 * M_PROTON_G / X_H) * (PC_IN_CM**3) / MSUN_IN_G

T_SEDOV_CHECK = 0.015  # code time at which to compare against Sedov


def generate_ics():
    ic_file = TEST_DIR / f"{TEST_NAME}_ics.hdf5"
    if not ic_file.exists():
        from make_SN_singlestar_ics import make_SN_singlestar_ics
        make_SN_singlestar_ics(str(ic_file))


def sedov_shock_radius(E, rho, t):
    """Self-similar Sedov-Taylor shock radius for a 3D point explosion (gamma=5/3)."""
    return 1.1517 * (E * t * t / rho) ** 0.2


def load_snapshot_radial(snap_file):
    """Load a snapshot and return (time, box_size, coords, r, rho, vr)."""
    with h5py.File(snap_file, "r") as F:
        time = float(F["Header"].attrs["Time"])
        box_size = float(F["Header"].attrs["BoxSize"])
        coords = F["PartType0/Coordinates"][:]
        rho = F["PartType0/Density"][:]
        vel = F["PartType0/Velocities"][:]
        if "PartType5" in F and "Coordinates" in F["PartType5"]:
            center = F["PartType5/Coordinates"][0]
        else:
            center = np.array([box_size / 2.0] * 3)
    dr = coords - center
    r = np.sqrt(np.sum(dr * dr, axis=1))
    vr = np.sum(vel * dr, axis=1) / (r + 1e-30)
    return time, box_size, coords, r, rho, vr


def get_snapshot_nearest_time(test_name, target_time, extra_config_flags=()):
    """Return the snapshot file whose header time is closest to target_time."""
    outdir = variant_output_dir(test_name, extra_config_flags)
    snaps = sorted(glob(f"{outdir}/snapshot_*.hdf5"))
    best, best_dt = None, np.inf
    for s in snaps:
        with h5py.File(s, "r") as F:
            t = float(F["Header"].attrs["Time"])
        if abs(t - target_time) < best_dt:
            best_dt = abs(t - target_time)
            best = s
    return best


def plot_density_slice(coords, rho, box_center, output_dir=".", suffix=""):
    M = Meshoid(coords)
    center = np.array([box_center, box_center, box_center])
    rho_slice = M.Slice(np.log10(rho), res=512, plane="z", center=center,
                        size=2 * box_center, order=0)
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(rho_slice.T, origin="lower", cmap="inferno",
                   extent=[-box_center, box_center, -box_center, box_center])
    flush_colorbar(im, ax=ax, label=r"$\log_{10}\rho$ (Msun/pc$^3$)")
    ax.set_xlabel("x (pc)")
    ax.set_ylabel("y (pc)")
    ax.set_title("SN_singlestar - Density Slice")
    fig.savefig(str(Path(output_dir) / f"Density_2D{suffix}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def _first_star_step_time(extra_config_flags):
    """End of the star's first step: the first sync point after t = 0 at which a non-cell particle (the star is the only
    one in this IC) is active, read from the run's log. None if the log is not found."""
    for log in (Path(variant_output_dir(TEST_NAME, extra_config_flags)) / f"test_{TEST_NAME}.out", TEST_DIR / f"test_{TEST_NAME}.out"):
        if log.is_file():
            break
    else:
        return None
    t = None
    for line in open(log, errors="replace"):
        if line.startswith("Sync-Point"):
            t = float(line.split("Time:")[1].split(",")[0])
        elif line.startswith("Total active:") and t is not None and t > 0 and int(line.split()[2]) > 0:
            return t
    return None


@pytest.mark.parametrize(
    "num_mpi_ranks,num_omp_threads",
    [(default_mpi_ranks(), default_omp_threads())],
)
@pytest.mark.parametrize(
    "extra_config_flags",
    [
        (),
        ("COOLING",),
        ("COOLING", "SINGLE_STAR_FB_RAD"),
    ],
    ids=["adiabatic", "cooling", "rad"],
)
def test_SN_singlestar(num_mpi_ranks, num_omp_threads, extra_config_flags):
    generate_ics()
    build_and_run_test(TEST_NAME, num_mpi_ranks, num_omp_threads, extra_config_flags)

    final_snap = get_final_snapshot(TEST_NAME, extra_config_flags)
    assert_final_time(final_snap, TEST_NAME)

    # The star is past its lifetime in the ICs, so it explodes at once: during initialisation (t = 0) where start-up
    # updates the stellar stage, or at the star's first step where the stage read from the ICs is kept until then
    # (INPUT_READ_SINKPROPS). Either way exactly one SN_details line records it; a line written during initialisation
    # was lost when the file was created after it.
    with h5py.File(TEST_DIR / f"{TEST_NAME}_ics.hdf5", "r") as F:
        star_id, star_mass = int(F["PartType5/ParticleIDs"][0]), float(F["PartType5/Masses"][0])
    sn_details = Path(variant_output_dir(TEST_NAME, extra_config_flags)) / "SN_details.txt"
    sn_lines = [l.split() for l in open(sn_details) if l.strip() and not l.startswith("#")]
    assert len(sn_lines) == 1, f"{sn_details} should hold one line, for the one supernova; it has {len(sn_lines)}"
    t_sn, id_sn, m_sn = float(sn_lines[0][0]), int(sn_lines[0][1]), float(sn_lines[0][2])
    t_first = _first_star_step_time(extra_config_flags)
    at_start = (t_sn == 0.0) or (t_first is not None and abs(t_sn - t_first) <= 1e-12 * t_first)
    assert at_start and (id_sn == star_id) and (abs(m_sn / star_mass - 1) < 1e-6), (
        f"SN_details line (t={t_sn}, ID={id_sn}, mass={m_sn}) is not the star's explosion at t = 0 or at its first step "
        f"(t = {t_first}) (ID={star_id}, mass={star_mass})")

    suffix = ""
    if extra_config_flags:
        suffix = "_" + "_".join(extra_config_flags)

    # Plot final snapshot density slice
    time_final, box_size, coords_final, _, rho_final, _ = load_snapshot_radial(final_snap)
    plot_density_slice(coords_final, rho_final, box_size / 2.0, output_dir=str(TEST_DIR), suffix=suffix)

    # Sedov check at early time (before radiative phase)
    sedov_snap = get_snapshot_nearest_time(TEST_NAME, T_SEDOV_CHECK, extra_config_flags)
    assert sedov_snap is not None, "No snapshots found"
    time, box_size, coords, r_sim, rho_sim, vr_sim = load_snapshot_radial(sedov_snap)

    R_shock = sedov_shock_radius(E_SN_CODE, RHO_AMBIENT_CODE, time)

    # Bin radial profiles
    r_max = min(2.0 * R_shock, box_size / 2.0)
    r_bins = np.linspace(0.0, r_max, 30)
    r_centers = 0.5 * (r_bins[:-1] + r_bins[1:])
    rho_binned = binned_statistic(r_sim, rho_sim, "median", r_bins)[0]
    vr_binned = binned_statistic(r_sim, vr_sim, "median", r_bins)[0]

    for label, binned in [("Density", rho_binned), ("RadialVelocity", vr_binned)]:
        plt.figure()
        plt.plot(r_centers, binned, "o", markersize=3, label="GIZMO")
        plt.axvline(R_shock, color="red", linestyle="--", label="Sedov R_shock")
        if label == "Density":
            plt.axhline(RHO_AMBIENT_CODE, color="grey", linestyle=":", label=r"$\rho_{\rm amb}$")
            plt.axhline(4.0 * RHO_AMBIENT_CODE, color="green", linestyle=":",
                        label=r"$4\rho_{\rm amb}$ (strong-shock jump)")
        plt.xlabel("r (pc)")
        plt.ylabel(label)
        plt.legend()
        plt.title(f"t = {time:.4f} (Sedov check)")
        plt.savefig(str(TEST_DIR / f"{label}{suffix}.png"))
        plt.close()

    # --- Assertions ---

    # Shock radius should be near the analytic Sedov radius
    valid = np.isfinite(rho_binned)
    assert valid.any(), "No valid density bins"
    i_peak = np.nanargmax(rho_binned)
    r_peak = r_centers[i_peak]
    rel_err = abs(r_peak - R_shock) / R_shock
    assert rel_err < 0.3, (
        f"Shock-radius mismatch: peak at {r_peak:.3f} pc vs Sedov {R_shock:.3f} pc "
        f"(relative error {rel_err:.3f})"
    )

    # Only the 'adiabatic' variant has no COOLING, so these hold only for it -- and checking it rather
    # than just the bare run is what catches a regression on whichever wakeup path is not the default.
    if "COOLING" not in extra_config_flags:
        # Adiabatic: strong-shock density jump should be ~ 4x ambient
        assert rho_binned[i_peak] > 2.0 * RHO_AMBIENT_CODE, (
            f"Post-shock density {rho_binned[i_peak]:.3f} too low; "
            f"expected > {2.0 * RHO_AMBIENT_CODE:.3f}"
        )

        # Adiabatic: verify energy conservation (total gas KE+TE should equal E_SN)
        with h5py.File(sedov_snap, "r") as F:
            masses = F["PartType0/Masses"][:]
            vel = F["PartType0/Velocities"][:]
            u = F["PartType0/InternalEnergy"][:]
        with h5py.File(get_snapshot_nearest_time(TEST_NAME, 0.0, extra_config_flags), "r") as F0:
            masses0 = F0["PartType0/Masses"][:]
            vel0 = F0["PartType0/Velocities"][:]
            u0 = F0["PartType0/InternalEnergy"][:]
        E_kin = 0.5 * np.sum(masses * np.sum(vel**2, axis=1))
        E_therm = np.sum(masses * u)
        E_kin_0 = 0.5 * np.sum(masses0 * np.sum(vel0**2, axis=1))
        E_therm_0 = np.sum(masses0 * u0)
        dE = (E_kin + E_therm) - (E_kin_0 + E_therm_0)
        energy_ratio = dE / E_SN_CODE
        assert abs(energy_ratio - 1.0) < 0.1, (
            f"Energy not conserved: dE/E_SN = {energy_ratio:.3f}"
        )

    # Outflow at the shock
    assert vr_binned[i_peak] > 0, f"No outflow at shock: vr = {vr_binned[i_peak]}"


def _final_radial_momentum(extra_config_flags):
    """(time, radial gas momentum about the star) of a variant's last snapshot, or None if it has not run"""
    snaps = sorted(glob(f"{variant_output_dir(TEST_NAME, extra_config_flags)}/snapshot_*.hdf5"))
    if not snaps:
        return None
    time, _, _, _, _, vr = load_snapshot_radial(snaps[-1])
    with h5py.File(snaps[-1], "r") as F:
        masses = F["PartType0/Masses"][:]
    return time, float(np.sum(masses * vr))


def test_SN_singlestar_radiative_momentum():
    """The radiative remnant's momentum must not depend on whether the build carries radiation.

    With cooling the remnant is past shell formation long before TimeMax (t_sf ~ 0.004 at n_H = 100), so its
    radial momentum, not a Sedov radius, is what the run determines. The star explodes on the first step and
    emits nothing afterwards, so the 'rad' build differs from the 'cooling' build only in how the gas cools,
    and both must give the same terminal momentum: measured 2.6% apart. Needs both variants to have run.
    """
    a = _final_radial_momentum(("COOLING",))
    b = _final_radial_momentum(("COOLING", "SINGLE_STAR_FB_RAD"))
    if a is None or b is None:
        pytest.skip("needs both the cooling and the rad variant to have run")
    if abs(a[0] - b[0]) > 1e-6 * abs(a[0]):
        pytest.skip(f"the two variants end at different times ({a[0]:.6g}, {b[0]:.6g}); rerun both")
    ratio = b[1] / a[1]
    print(f"radial momentum at t = {a[0]:.4g}: cooling {a[1]:.5g}, rad {b[1]:.5g} Msun km/s, ratio {ratio:.4f}")
    assert abs(ratio - 1.0) < 0.10, (
        f"radial momentum of the remnant: {b[1]:.5g} with radiation compiled in against {a[1]:.5g} without "
        f"(ratio {ratio:.3f}); the two builds cool the hot interior differently"
    )


def write_merged_sn_star_ic(filename, unspawned_mass):
    """Snapshot-restart IC: 4096 gas cells of 0.05 Msun at n_H = 100 on a jittered lattice, and two stars at rest
    0.003 pc apart at the centre, inside each other's 0.01 pc sink radius. Star 4098 (1 Msun, mid-supernova with
    `unspawned_mass` of ejecta not yet spawned) is lighter than star 4097 (2 Msun, main sequence), so 4097 absorbs it."""
    n_side, m_cell = 16, 0.05
    box = (n_side**3 * m_cell / RHO_AMBIENT_CODE) ** (1.0 / 3.0)
    rng = np.random.default_rng(1)
    g = (np.arange(n_side) + 0.5) / n_side * box
    x = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T
    x = (x + rng.uniform(-0.05, 0.05, x.shape) * box / n_side) % box
    n = len(x)
    c = np.full(3, 0.5 * box)
    with h5py.File(filename, "w") as f:
        hd = f.create_group("Header").attrs
        hd["NumPart_ThisFile"] = np.array([n, 0, 0, 0, 0, 2], dtype=np.uint32)
        hd["NumPart_Total"] = np.array([n, 0, 0, 0, 0, 2], dtype=np.uint32)
        hd["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.uint32)
        hd["MassTable"] = np.zeros(6)
        hd["Time"], hd["Redshift"], hd["BoxSize"], hd["NumFilesPerSnapshot"] = 0.0, 0.0, box, 1
        hd["Flag_DoublePrecision"], hd["Flag_Metals"] = 0, 1
        hd["Minimum_Mass_For_Cell_Merge"], hd["Maximum_Mass_For_Cell_Split"] = 0.49 * m_cell, 3.01 * m_cell
        p = f.create_group("PartType0")
        p["Coordinates"], p["Velocities"] = x, np.zeros_like(x)
        p["ParticleIDs"] = np.arange(1, n + 1, dtype=np.uint32)
        p["Masses"] = np.full(n, m_cell)
        p["InternalEnergy"] = np.full(n, 100.0 * 206.58684 / 1e4)  # 100 K
        p["Metallicity"] = np.full(n, 0.02)
        p["KernelMaxRadius"] = np.full(n, (3 * 32 / (4 * np.pi)) ** (1 / 3) * box / n_side)
        s = f.create_group("PartType5")
        s["Coordinates"] = np.array([c - [0.0015, 0, 0], c + [0.0015, 0, 0]])
        s["Velocities"] = np.zeros((2, 3))
        s["ParticleIDs"] = np.array([n + 1, n + 2], dtype=np.uint32)
        s["Masses"] = np.array([2.0, 1.0 + unspawned_mass])
        s["Sink_Mass"] = np.array([2.0, 1.0])
        s["Unspawned_Wind_Mass"] = np.array([0.0, unspawned_mass])
        s["ProtoStellarStage"] = np.array([5, 6], dtype=np.uint32)
        s["ZAMS_Mass"] = np.array([2.0, 1.0])
        s["StellarFormationTime"] = np.full(2, -10.0)
        s["ProtoStellarRadius_inSolar"] = np.array([1.6, 1.0])
        s["Sink_InitialMass"] = np.full(2, m_cell)
        s["Sink_Radius"] = np.full(2, 0.01)
        s["Metallicity"] = np.full(2, 0.02)
    return x.shape[0] * m_cell + 3.0 + unspawned_mass


@pytest.mark.parametrize("unspawned_mass", (0.5, 0.0))
def test_merged_away_sn_star_spawns_nothing(unspawned_mass):
    """A star absorbed by a sink merger while it is going supernova hands its unspawned ejecta to the survivor and is
    removed. It must not also spawn that ejecta itself before its removal (which would create mass), nor spawn a shell
    of empty cells when it has none. SinkMergerMaxMass admits the absorbed star: the default ceiling (10 gas cells) is
    below the mass of any star still going supernova."""
    build_gizmo_for_test(TEST_NAME, 0)
    out = f"output_merged_sn_star_{unspawned_mass:g}"
    cwd = getcwd()
    try:
        chdir(TEST_DIR)
        shutil.rmtree(out, ignore_errors=True)
        Path(out).mkdir()
        m_ic = write_merged_sn_star_ic("merged_sn_star_ics.hdf5", unspawned_mass)
        overrides = {"InitCondFile": "merged_sn_star_ics", "OutputDir": out, "TimeMax": 1e-5, "TimeBetSnapshot": 5e-6,
                     "TimeBetStatistics": 5e-6, "MaxSizeTimestep": 1e-6, "SinkMergerMaxMass": 100, "SeedReservoirMass": 0}
        run_test(TEST_NAME, 2, 0, restart_flag=2, param_overrides=overrides)
        log = Path(f"test_{TEST_NAME}.out").read_text()
        snap = sorted(glob(f"{out}/snapshot_*.hdf5"))[-1]
        with h5py.File(snap, "r") as f:
            m_gas = f["PartType0/Masses"][:].astype(np.float64)
            ids = f["PartType0/ParticleIDs"][:]
            sid = f["Header"].attrs["Spawned_Cell_ID"]
            m_sink = f["PartType5/Masses"][:].astype(np.float64)
    finally:
        chdir(cwd)
    assert "Sink-Sink Merger" in log, "the stars did not merge"
    assert len(m_sink) == 1, f"expected one star after the merger, found {len(m_sink)}"
    n_spawned = int(np.sum((ids == sid) | (ids == sid + 1)))
    dm = m_gas.sum() + m_sink.sum() - m_ic
    print(f"\n  unspawned ejecta {unspawned_mass}: total mass change {dm:+.6f} Msun, {n_spawned} spawned cells, "
          f"spawn events logged: {log.count('Sink-Spawn Event')}")
    assert abs(dm) < 1e-4, f"total mass changed by {dm:+.6f} Msun"
    assert "Sink-Spawn Event" not in log, "the absorbed star spawned cells after it was merged away"


def test_SN_singlestar_spawned_eos_cache():
    """Ejecta cells are clones of a gas cell given their own energy and density. When timesteps are set, every active
    cell's cached pressure must match a fresh equation-of-state call (EOS_CACHE_AUDIT counts those that do not): a clone
    that kept its template's pressure would take its first timestep from the template's sound speed."""
    import os
    if os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        pytest.skip("reads the audit summary of a run it makes itself")
    generate_ics()
    build_and_run_test(TEST_NAME, default_mpi_ranks(), default_omp_threads(), ("EOS_CACHE_AUDIT",),
                       param_overrides={"TimeMax": 0.003, "TimeBetSnapshot": 0.0015})
    with open(f"test/{TEST_NAME}/test_{TEST_NAME}.out") as f:
        lines = [l for l in f if l.startswith("EOS_CACHE_AUDIT")]
    assert lines, "no EOS_CACHE_AUDIT summary: the binary was not built with the audit"
    counts = dict(kv.split("=") for kv in lines[-1].split()[1:])
    assert int(counts["checked"]) > 0, "the audit checked no cells"
    assert int(counts["stale"]) == 0, f"active cells with a stale equation-of-state cache when their timestep was set: {lines[-1].strip()}"


def test_SN_singlestar_repeat_invariance():
    """Two runs of one binary at the same thread count must agree bit for bit. The metal exchange with a neighbour is
    booked into the neighbour's pending buffer by whichever thread evaluates the pair; summed in the order the threads
    deliver them, those bookings changed the last bits from run to run. Snapshots are written in double precision so
    that a last-bit difference is not rounded away."""
    import os
    if os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        pytest.skip("compares two runs it makes itself")
    nthreads = min(4, len(os.sched_getaffinity(0)))
    if nthreads < 2:
        pytest.skip("needs at least 2 cores")
    generate_ics()
    build_gizmo_for_test(TEST_NAME, num_openmp_threads=nthreads, extra_config_flags=("OUTPUT_IN_DOUBLEPRECISION",))
    outdirs = ("output_repeat_a", "output_repeat_b")
    cwd = getcwd()
    try:
        chdir(TEST_DIR)
        for d in outdirs:
            shutil.rmtree(d, ignore_errors=True)
            run_test(TEST_NAME, 1, nthreads, param_overrides={"OutputDir": d, "TimeMax": 0.003, "TimeBetSnapshot": 0.003,
                                                               "MaxMemSize": 16000})  # one rank holds the whole box
    finally:
        chdir(cwd)
    snaps = [sorted(glob(str(TEST_DIR / d / "snapshot_*.hdf5")))[-1] for d in outdirs]
    differ = []
    with h5py.File(snaps[0], "r") as A, h5py.File(snaps[1], "r") as B:
        ia, ib = np.argsort(A["PartType0/ParticleIDs"][:]), np.argsort(B["PartType0/ParticleIDs"][:])
        for key in A["PartType0"]:
            if not np.array_equal(A[f"PartType0/{key}"][:][ia], B[f"PartType0/{key}"][:][ib]):
                differ.append(key)
    assert not differ, f"two runs at 1 rank x {nthreads} threads differ in {differ}"
