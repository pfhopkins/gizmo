"""Radiation energy conservation in a closed box: a static (FREEZE_HYDRO), uniform box of dusty gas (solar metallicity,
32^3 glass, 8 pc) holding a uniform radiation field in every band of the build, with no ISRF exchange and, except in the
"star" variants, no sources. Nothing enters or leaves the bands except through the channels the code models.

The runs start from a snapshot (restart flag 2) because a flag-0 start resets the photon energies. The initial field is
the same at every density (20 eV/cm^3 per band, 30 in the IR), so the radiation-equilibrium T_dust is the same (11.75 K)
and only the optical depths change with n_H. Steps are 3e-3 (RT Courant-limited at c_tilde = 1e-4 c) at every density.
Medians per cell and per step, from the runs' own rt_kappa output:

  n_H     IR tau per cell (no COOLING / COOLING)   donor tau per step: photoelectric, NUV, optical-NIR
  1e3     8e-4 / 4e-4                              0.22, 0.15, 0.055
  1e4     0.016                                    2.2, 1.5, 0.55
  1e5     0.78                                     22, 15, 5.5
  1e7     6.8e3 / 2.5                              2200, 1500, 550

Without COOLING the IR gas opacity takes x_e = 1, so free-free (proportional to rho) dominates it above n_H ~ 1e4; with
COOLING x_e ~ 1e-9 and the IR opacity is dust (0.14-0.25 cm^2/g).

Bare-RT variants (photoelectric, NUV, optical-NIR, IR; periodic box), from snapshot band totals and from the
RT_DIAG_IR_DOUBLE_COUNT ledger:
  (a) total band energy constant to 1e-6. The kick conserves it to round-off, so the floor is the float32 snapshot
      output: each cell's value is rounded to 6e-8, which bounds the error of a band total at 6e-8 of it;
  (b) IR gain = donor loss, to 1e-6 of the total band energy (same bound);
  (c) a donor band with tau per step < 3 decays at c_tilde (1 - albedo) kappa rho, kappa from rt_kappa at this Z and
      T_dust (10%); with tau per step >= 3 it is absorbed within the first output interval, so it must be gone
      (< 1e-7 of its initial energy);
  (d) the IR band's gain equals the E_abs_tot_toIR routed to it (1e-4).
Energy absorbed in a donor band reaches the IR band once, as the E_abs_tot_toIR source term of the IR update; donating
it directly as well (as the kick did before) makes (a), (b) and (d) fail with an IR gain of 2.000x the donor loss.

With COOLING the IR band exchanges energy with the gas through the gas-phase part of its opacity, and cooling returns
radiation to the bands at c_tilde/c of the gas energy loss. At n_H = 1e3 this moves < 3e-5 of the band energy, so (a),
(b) and (d) are held to 1e-3. At n_H = 1e5 and 1e7 (a), (b) and (d) are reported, not asserted; the IR ledger including
the gas exchange and the cooling return (as for STARFORGE, below) is asserted instead.

Gas-share checks (every COOLING and STARFORGE variant). The kicks re-emit all of the IR band's absorption; its exchange
with the gas through the gas opacity (absorption against the gas's emission through that opacity, for the part of the
gas's IR emission that the cooling function treats as self-absorbed) is taken in the cooling step, integrated over the
step. From the diagnostic:
  - the gas receives c/c_tilde times what the band gives through the gas opacity (or gives c/c_tilde times what the band
    receives), to 1e-4 of it, as the reduced-speed-of-light ledger below requires;
  - nothing reaches the gas from the IR band outside the cooling step: the gas thermal change less the cooling-step
    change and the kicks' thermal update is < 1e-8 of the gas energy; not asserted with the star, whose HII-region model
    also changes the gas energy outside these;
  - nothing is discarded: the DtInternalEnergy the hydro pre-loop drops is zero (FREEZE_HYDRO makes the hydro part zero).
Reported, not asserted: the band drain.

Point-source variant: the bare-RT bands plus an ionizing band (RT_CHEM_PHOTOION, no COOLING), with a type-4 source
at the centre (RT_SOURCES=16, no gas sources) of luminosity IonizingLuminosityPerSolarMass_cgs x its mass, injected
continuously (without RT_INJECT_PHOTONS_DISCRETELY a source's injection is a rate in its neighbours' Rad_Je, applied by
the kicks). The ionizing band starts empty; what it absorbs is donated to the optical-NIR band and on to the IR. Every
row of the diagnostic must show the bands gaining c_tilde/c L dt through their kick source terms (transport sums to zero
over the box), and the total band energy must grow by c_tilde/c L t (1e-6 for both). Rad_Je has to be zeroed before
each injection: if it is not, every injection adds to the last and the injected rate grows step by step.
With RT_ILIEV_TEST1 the source emits 5e48 ionizing photons/s whatever its mass, and photons are counted at the band's
number-weighted mean energy rt_nu_eff_eV (a blackbody at star_Teff over 13.6-500 eV, recomputed here as rt_get_sigma
does), so the same checks hold with L = 5e48 rt_nu_eff_eV; emitting 5e48 x 13.6 eV instead gives 13.6/rt_nu_eff_eV of
the photons.

STARFORGE variants: the production RT configuration (SINGLE_STAR_STARFORGE_DEFAULTS + SINGLE_STAR_FB_RAD + COOLING,
which add the ionizing band with RT_CHEM_PHOTOION, the STARFORGE cooling, dust and H2 chemistry, radiation pressure,
discrete source injection with sub-grid reprocessing, and RT_ISRF_BACKGROUND), at n_H = 1e3 and 1e7, without sources
and with a 30 Msun main-sequence star at the centre (G ~ 0 and FREEZE_HYDRO keep it from accreting or moving).
RT_ISRF_BACKGROUND=0 switches off the interstellar background the umbrella turns on, whose edge reset would otherwise
set the field in cells within 10% of the box edge every kick. Every energy flow into or out of a band is tallied by
the diagnostic, so:
  - the IR ledger, (IR change - kick source - cooling return - injection + gas share) / routed, must be 1 (1e-6), and
    no absorbed energy may be donated to the IR band directly (it was, a second time, before: 2.000);
  - the band ledger must close: total band change = kick sources + cooling returns + injection - IR gas share, to 1e-4
    of the initial band energy;
  - with the star, the energy injected into the bands over the run must equal c_tilde/c L dt (1e-6);
  - the budget bands + gas thermal - injected is reported, not asserted: it is not conserved under a reduced speed of
    light, and the printed channels name the terms that move it.

Molecular variant (EOS check): the STARFORGE build plus EOS_GAMMA_PROBE at n_H = 1e4, starting fully molecular at 300 K,
so the gas cools through the H2 rotational regime and its adiabatic index changes between EOS updates. After every
update the sound speed must be the ideal-gas one for the adiabatic index of the temperature that update computed:
|SoundSpeed^2 rho / (gamma P) - 1| < 1e-12, with gamma spanning > 0.05. Taking gamma before the temperature refresh
leaves the sound speed one update behind.

Reduced-speed-of-light ledger (COOLING and STARFORGE variants at the IR-thick n_H = 1e7, 1e8, 1e9, no star): GIZMO's
RSOL equations conserve E_gas + sum_b E_b c/c_tilde, since radiation energy on the c_tilde clock stands for c/c_tilde as
much gas energy. The ledger may move only by what the diagnostic tallies (check_rsol_ledger): the cooling step's net
heating that no band pays or receives (cosmic-ray, photoionization and photoelectric heating, booked, not failures),
hydro work, what the return limiters withheld, the kicks' band sources, and the cooling solve's backward-Euler residual
(its gas energy change minus its converged rate times dt: the root find stops at 1e-2 of du, so this is booked, measured
up to 4e-3 of the ledger). The rest must stay below 1e-6 of the ledger. With the IR gas share given to the gas 1:1 in
band units it was -27/-60/-42% (COOLING) at 1e7/1e8/1e9: each kick of an IR-thick cell hands the gas ~f_gas of the band
whatever the step, so the loss is per step; the halved-step run (n_H = 1e8, MaxSizeTimestep TimeMax/2^7) must not
raise the untallied loss per unit time and band energy by more than STEP_RATIO_MAX (it was 1.87x).

IR gas exchange (test_rt_closed_box_ir_gas_exchange): uniform boxes that start with gas, dust and the IR band at one
temperature, run at the own step and 16x shorter; the band energy and the gas temperature must not depend on the step,
and gas, dust and radiation must stay at that temperature.

Cooling return (test_rt_closed_box_cooling_return): STARFORGE build at n_H = 1e8 (16^3), no star, at c_tilde = 1e-4 c and
3e-4 c. Cosmic-ray heating, which no band pays for, offsets much of the gas's loss to the dust, so the gas's net energy
change is a small remainder of its emission. The IR band must receive c_tilde/c of what the cooling solve charged the gas
for its IR channels (dust coupling, molecular lines, Compton, free-free), whatever that remainder is.

NUV cooling return without RT_INFRARED (test_rt_closed_box_nuv_return, _evaluations): a build whose only band is the NUV,
at n_H = 1 (16^3), 1e6 K and solar metallicity, cooling to ~3.5e5 K at c_tilde = 1e-4 c and 3e-4 c. Snapshot ledger
E_gas + (E_NUV + dust-absorbed) c/c_tilde: the band must gain what the gas loses, short only by the collisional-ionization
and recombination cooling routed to no band (1.1%), and the gain per unit loss must not change when the cooling solve
skips its redundant final rate evaluation (it summed every evaluation's emission, 6.9x the loss, before).

IR cooling return without RT_NUV (test_rt_closed_box_ir_return_without_nuv): the plain COOLING variant less RT_NUV at
n_H = 1e7 (16^3), gas at 300 K: the IR band must be offered, and receive, c_tilde/c of the gas's IR-channel loss, from the
diagnostic ledger as in the cooling-return test (the IR accumulator summed every rate evaluation without RT_NUV)."""

import os
import re
import numpy as np
import h5py
import pytest
import shutil
import sys
from glob import glob
from os import chdir, getcwd
from pathlib import Path
from gizmo.test import build_gizmo_for_test, run_test, assert_final_time, default_mpi_ranks, get_cooling_tables

TEST_NAME = "rt_closed_box"
TEST_DIR = Path(__file__).parent
sys.path.insert(0, str(TEST_DIR))
from make_rt_closed_box_ics import make_rt_closed_box_ics, Z_SOLAR_SPECIES, U_BANDS_EV_IONIZING  # noqa: E402

PLAIN_RT = ("RT_M1", "RT_COMOVING", "RT_SOURCES=32", "RT_PHOTOELECTRIC", "RT_NUV", "RT_OPTICAL_NIR", "RT_INFRARED",
            "RT_DISABLE_RAD_PRESSURE", "IO_SUPPRESS_OUTPUT_EDDINGTON_TENSOR")
# what COOLING brings in a STARFORGE build (SINGLE_STAR_SINK_DYNAMICS adds the two sub-modules); a bare COOLING has
# neither the low-temperature/dust cooling nor the 11 metal species
PLAIN_COOLING = PLAIN_RT + ("COOLING", "COOL_LOW_TEMPERATURES", "COOL_METAL_LINES_BY_SPECIES")
POINT_SOURCE = tuple(f for f in PLAIN_RT if not f.startswith("RT_SOURCES")) + ("RT_SOURCES=16", "RT_CHEM_PHOTOION=1")
ILIEV = POINT_SOURCE + ("RT_ILIEV_TEST1",)
Q_ILIEV = 5e48  # ionizing photons/s
SOURCE_MASS = 1.0  # Msun
SOURCE_PARAMS = {"IonizingLuminosityPerSolarMass_cgs": "1e38", "star_Teff": "1e5"}
U_BANDS_EV_SOURCE = (0.0, 20.0, 20.0, 20.0, 30.0)  # ionizing band empty at the start
# RT_SOURCES left at its default, which makes every type (gas included) a radiation source type
ALL_SOURCES = tuple(f for f in PLAIN_RT if not f.startswith("RT_SOURCES"))
DES_NUM_NGB, MAX_NUM_NGB_DEVIATION = 32, 32 / 640  # rt_closed_box.params and its 3D default
STARFORGE = ("SINGLE_STAR_STARFORGE_DEFAULTS", "SINGLE_STAR_FB_RAD", "COOLING", "RT_ISRF_BACKGROUND=0")
MOLECULAR = STARFORGE + ("EOS_GAMMA_PROBE",)
T_MOLECULAR = 300.0  # K
TOL_GAMMA_PROBE = 1e-12
# G ~ 0: the star binds no gas, so it cannot accrete; the critical density keeps sink formation off
STARFORGE_PARAMS = {"GravityConstantInternal": "1e-100", "CritPhysDensity": "1e30"}
STAR_MASS = 30.0
VARIANTS = {PLAIN_RT: "bare", ALL_SOURCES: "allsources", PLAIN_COOLING: "cooling", POINT_SOURCE: "source", ILIEV: "iliev", STARFORGE: "starforge",
            MOLECULAR: "molecular"}
CHANNELS = ("absorbed", "donated_in", "ir_gas_share", "cooling_to_band", "injected", "kick_source")
BANDS = ("photoelectric", "NUV", "optical-NIR", "IR")
BANDS_STARFORGE = ("ionizing",) + BANDS
IR, DONORS = 3, (0, 1, 2)
KAPPA_SOLAR = np.array([720.0, 480.0, 180.0])  # cm^2/g, rt_kappa's solar dust opacities of the donor bands
ALBEDO = 0.5  # rt_absorb_frac_albedo default for these bands
C_RATIO = 1e-4  # RT_SPEEDOFLIGHT_REDUCTION
C_TILDE_CGS = C_RATIO * 2.9979e10
DT = 3e-3  # code units: MaxSizeTimestep in the params rounds down to TimeMax / 2^6
UNIT_TIME_S, UNIT_LENGTH_CM, UNIT_MASS_G = 3.085678e18 / 1e5, 3.085678e18, 1.989e33
UNIT_RHO_CGS, UNIT_SURFDEN_CGS = UNIT_MASS_G / UNIT_LENGTH_CM**3, UNIT_MASS_G / UNIT_LENGTH_CM**2
UNIT_LUM_CGS = UNIT_MASS_G * 1e10 / UNIT_TIME_S
EV_ERG, K_BOLTZMANN = 1.60217733e-12, 1.38066e-16  # GIZMO's ELECTRONVOLT_IN_ERGS, BOLTZMANN_CGS
TOL_ENERGY = 1e-6
TOL_LEDGER = 1e-4
TOL_COOLING = 1e-3
TOL_IR_LEDGER = 1e-6
TOL_BAND_LEDGER = 1e-4
TOL_INJECTION = 1e-6
TOL_GAS_SHARE = 1e-4  # of the share. The smallest miss with the share deposited as a rate is 5.6e-4 (STARFORGE, 1e7);
# the deposit itself closes to 1e-8, and at n_H = 1e3, where the cooling step moves 1e4 x the share, an untraced 6e-10 of
# the gas thermal energy (6e-6 of the share) is left
TAU_STEP_SATURATED = 3.0
TOL_OUTSIDE = 1e-8  # of the gas thermal energy: the untraced remainder is 6e-10 at n_H = 1e3
THICK = (1e7, 1e8, 1e9)  # IR-thick densities of the c/c_tilde ledger checks
DT_HALF = 1.5e-3  # MaxSizeTimestep of the halved-step runs: TimeMax / 2^7
TIME_FIRST_OUTPUT = 0.024  # TimeBetSnapshot; the restart ramp's steps all fall before it
TOL_RSOL_LEDGER = 1e-6  # of the ledger, after the flows the code tallies (see check_rsol_ledger)
STEP_RATIO_MAX = 1.5  # untallied ledger change rate with dt/2 over that with dt: a loss per step gives 2 (1.87 measured)
OUT_ROOT = Path(os.environ.get("RT_CLOSED_BOX_OUTPUT_ROOT", TEST_DIR))  # absolute, < 100 characters (OutputDir)


def fdust(t_dust):
    """return_dust_to_metals_ratio_vs_solar under RT_INFRARED: sublimation cutoff at 1500 K"""
    x = t_dust / 1500.0
    s = 9 * (1 - x)
    return 0.5 * (1 + s / np.sqrt(1 + s * s)) * np.exp(-np.minimum(40.0, x * x / 9))


def tag(n_h):
    return f"{n_h:.0e}".replace("+0", "").replace("+", "")


def is_starforge(flags):
    return "SINGLE_STAR_STARFORGE_DEFAULTS" in flags


def is_molecular(flags):
    return "EOS_GAMMA_PROBE" in flags


def is_source(flags):
    return "RT_SOURCES=16" in flags


def ic_name(flags, n_h, star):
    kind = ("_molecular" if is_molecular(flags) else "_starforge" if is_starforge(flags) else "_cooling" if "COOLING" in flags
            else "_source" if is_source(flags) else "")
    return f"{TEST_NAME}_n{tag(n_h)}{kind}{'_star' if star else ''}_ics"


def output_dir(flags, n_h, star, half_dt=False):
    """short on purpose: GIZMO truncates long OutputDir values"""
    return OUT_ROOT / f"output_{VARIANTS[flags]}{'_star' if star else ''}{'_halfdt' if half_dt else ''}_n{tag(n_h)}"


def band_history(flags, n_h, star):
    """times and per-band totals [n_snap, n_bands], IC first; the first snapshot's cells"""
    files = ([TEST_DIR / f"{ic_name(flags, n_h, star)}.hdf5"]
             + sorted(glob(f"{output_dir(flags, n_h, star)}/snapshot_*.hdf5")))
    t, e = [], []
    for fn in files:
        with h5py.File(fn, "r") as F:
            t.append(float(F["Header"].attrs["Time"]))
            e.append(F["PartType0/PhotonEnergy"][:].astype(np.float64).sum(axis=0))
    with h5py.File(files[1], "r") as F:
        g = F["PartType0"]
        first = {k: g[k][:].astype(np.float64) for k in ("Density", "Masses", "PhotonOpacity", "Dust_Temperature",
                                                          "IRBand_Radiation_Temperature")}
    return np.array(t), np.array(e), first


def diag(flags, n_h, star, half_dt=False, out=None):
    """the RT_DIAG_IR_DOUBLE_COUNT rows, with every flow summed from the start of the run"""
    fn = f"{out or output_dir(flags, n_h, star, half_dt)}/rt_ir_diag.txt"
    nb = int(re.search(r"E_rad\[0\.\.(\d+)\]", open(fn).readline()).group(1)) + 1
    d = np.atleast_2d(np.loadtxt(fn))
    o = {"t": d[:, 0], "routed": np.cumsum(d[:, 2]), "lum_injected": np.cumsum(d[:, 3]), "L_sun": d[:, 4],
         "E_thermal": d[:, 5], "E": d[:, 7:7 + nb]}
    for i, c in enumerate(CHANNELS):
        o[c] = np.cumsum(d[:, 7 + nb * (1 + i): 7 + nb * (2 + i)], axis=0)
    o["cooling_gas"] = np.cumsum(d[:, 7 + nb * (1 + len(CHANNELS))])
    o["cooling_offered"] = np.cumsum(d[:, 8 + nb * (1 + len(CHANNELS))])
    return o


def cool_diag(flags, n_h, star, half_dt=False, cumulative=False, out=None):
    """rt_cool_diag.txt (named columns, per-row sums) summed over the run, or summed from the start at each row"""
    fn = f"{out or output_dir(flags, n_h, star, half_dt)}/rt_cool_diag.txt"
    names = open(fn).readline().split()[2:]
    d = np.atleast_2d(np.loadtxt(fn))
    if cumulative:
        return {k: np.cumsum(d[:, 1 + j]) for j, k in enumerate(names)}
    return {k: d[:, 1 + j].sum() for j, k in enumerate(names)}


_built = {}


def run(flags, n_h, star, num_mpi_ranks, half_dt=False, extra_overrides=None, out=None):
    """Build once per flag set (its variants differ only in the IC), then run from the snapshot-format IC"""
    cooling, starforge = "COOLING" in flags, is_starforge(flags)
    if cooling:
        get_cooling_tables(str(TEST_DIR))
    kw = {}
    if cooling:
        kw["metallicity"] = Z_SOLAR_SPECIES
    if starforge:
        kw.update(u_bands_ev=U_BANDS_EV_IONIZING, neutral_hydrogen=True, star_mass=STAR_MASS if star else None)
    if is_molecular(flags):
        kw.update(t_gas=T_MOLECULAR, h2_per_neutral_h=1.0)
    if is_source(flags):
        kw.update(u_bands_ev=U_BANDS_EV_SOURCE, neutral_hydrogen=True, source_mass=SOURCE_MASS)
    make_rt_closed_box_ics(str(TEST_DIR / f"{ic_name(flags, n_h, star)}.hdf5"), n_h=n_h, **kw)
    if _built.get("flags") != flags or not (TEST_DIR / "GIZMO").is_file():
        _built.clear()
        build_gizmo_for_test(TEST_NAME, 0, flags)
        _built["flags"] = flags
    out = out or output_dir(flags, n_h, star, half_dt)
    shutil.rmtree(out, ignore_errors=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    overrides = {"InitCondFile": ic_name(flags, n_h, star), "OutputDir": out.name if OUT_ROOT == TEST_DIR else str(out)}
    if half_dt:
        overrides["MaxSizeTimestep"] = str(DT_HALF)
    if starforge:
        overrides.update(STARFORGE_PARAMS)
    if is_source(flags):
        overrides.update(SOURCE_PARAMS)
    overrides.update(extra_overrides or {})
    cwd = getcwd()
    try:
        chdir(TEST_DIR)
        run_test(TEST_NAME, num_mpi_ranks, 0, timeout=600, restart_flag=2, param_overrides=overrides)
    finally:
        chdir(cwd)
    shutil.copy(TEST_DIR / f"test_{TEST_NAME}.out", out)
    assert_final_time(sorted(glob(f"{out}/snapshot_*.hdf5"))[-1], TEST_NAME, time_max=float(overrides["TimeMax"]) if "TimeMax" in overrides else None)


def check_gas_share(flags, n_h, star):
    """the IR band's exchange with the gas through the gas opacity is taken in the cooling step: the gas receives c/c_tilde
    times what the band gives (or gives c/c_tilde times what the band receives), nothing reaches the gas from the IR band
    outside the cooling step, and nothing is dropped from DtInternalEnergy. With the star the gas also gains and loses
    energy outside the kick and the cooling solve (HII-region model), so the second is reported, not asserted"""
    o, c = diag(flags, n_h, star), cool_diag(flags, n_h, star)
    E = o["E"]
    share, gas = o["ir_gas_share"][-1].sum(), c["gas_IR_exchange"]
    d_th = o["E_thermal"][-1] - o["E_thermal"][0]
    outside = d_th - c["gas_dE_cooling"] - c["gas_kick_dE"]
    band_drain = -(E[-1].sum() - E[0].sum() - o["kick_source"][-1].sum() - o["injected"][-1].sum())
    print(f"  IR band to gas through the gas opacity {share:.6g} (band units), gas side {gas:.6g}: x c_tilde/c / band side - 1 = "
          f"{(gas * C_RATIO - share) / (abs(share) + 1e-300):+.3e}; gas thermal change {d_th:.6g}, of which outside the cooling "
          f"step and the kicks' thermal update {outside:.6g} ({outside / o['E_thermal'][0]:+.2e} of the gas energy); "
          f"DtInternalEnergy dropped by the hydro pre-loop {c['gas_DtIE_discarded']:.6g}")
    print(f"  band drain {band_drain:.6g} = {band_drain / E[0].sum():.4%} of the band energy (exchange {share:.6g}, cooling "
          f"return {o['cooling_to_band'][-1].sum():.6g})")
    assert abs(gas * C_RATIO - share) <= TOL_GAS_SHARE * abs(share) + 1e-12 * abs(E[0].sum()), \
        f"the gas receives {gas * C_RATIO / share:.6f} x c/c_tilde x what the band gives through the gas opacity"
    if not star:
        assert abs(outside) < TOL_OUTSIDE * o["E_thermal"][0], \
            f"{outside / o['E_thermal'][0]:+.3e} of the gas energy reaches the gas outside the cooling step"
    assert c["gas_DtIE_discarded"] == 0, f"{c['gas_DtIE_discarded']:.6g} dropped from DtInternalEnergy by the hydro pre-loop"


def check_bare(flags, n_h, star):
    cooling = "COOLING" in flags
    thick = cooling and n_h >= 1e5
    tol = TOL_COOLING if cooling else TOL_ENERGY
    t, e, first = band_history(flags, n_h, star)
    e_tot = e.sum(axis=1)
    drift = e_tot / e_tot[0] - 1
    gain, loss = e[:, IR] - e[0, IR], e[0, DONORS].sum() - e[:, DONORS].sum(axis=1)
    o = diag(flags, n_h, star)
    routed, d_ir = o["routed"], o["E"][:, IR] - o["E"][0, IR]
    d_donor = o["E"][0, DONORS].sum() - o["E"][:, DONORS].sum(axis=1)

    rho_cgs = first["Density"] * UNIT_RHO_CGS
    dx_cm = (first["Masses"] / first["Density"]) ** (1 / 3) * UNIT_LENGTH_CM
    kappa = first["PhotonOpacity"] / UNIT_SURFDEN_CGS  # rt_kappa, cm^2/g
    tau_cell = np.median(kappa * (rho_cgs * dx_cm)[:, None], axis=0)
    t_dust = np.median(first["Dust_Temperature"])
    print(f"\n{VARIANTS[flags]}, n_H = {n_h:g}: at t = {t[1]:g} T_dust {t_dust:.4g} K, T_rad "
          f"{np.median(first['IRBand_Radiation_Temperature']):.4g} K, median kappa [cm^2/g] "
          f"{np.median(kappa, axis=0)}, tau per cell {tau_cell}")
    print("   time    " + "  ".join(f"{b:>13s}" for b in BANDS) + "   total/total0-1   IR gain/donor loss")
    for i in range(len(t)):
        ratio = gain[i] / loss[i] if loss[i] > 0 else np.nan
        print(f"  {t[i]:.4f}  " + "  ".join(f"{x:13.6e}" for x in e[i]) + f"   {drift[i]:+.3e}        {ratio:.6f}")
    sel = routed > 0
    print(f"diagnostic ledger, last row: IR gain / routed = {d_ir[-1] / routed[-1]:.6f}, "
          f"donor loss / routed = {d_donor[-1] / routed[-1]:.6f}; cumulative IR gain / routed over the rows in "
          f"[{np.min(d_ir[sel] / routed[sel]):.6f}, {np.max(d_ir[sel] / routed[sel]):.6f}]")

    # (c) a snapshot is written after the opening half-kick of the step that reaches the output time, so at the first
    # snapshot the bands have been absorbed for t - DT/2
    for k in DONORS:
        expected = C_TILDE_CGS * (1 - ALBEDO) * KAPPA_SOLAR[k] * fdust(t_dust) * np.mean(rho_cgs)
        tau_step = expected * DT * UNIT_TIME_S
        frac = e[1, k] / e[0, k]
        if tau_step < TAU_STEP_SATURATED:
            rate = -np.log(frac) / ((t[1] - DT / 2) * UNIT_TIME_S)
            print(f"{BANDS[k]}: tau per step {tau_step:.3g}, decay rate {rate:.4e} /s, c_tilde (1-albedo) kappa rho = "
                  f"{expected:.4e} /s, ratio {rate / expected:.4f}")
            assert abs(rate / expected - 1) < 0.1, f"{BANDS[k]} decays at {rate / expected:.3f}x the dust absorption rate"
        else:
            print(f"{BANDS[k]}: tau per step {tau_step:.3g}, E/E0 at t = {t[1]:g}: {frac:.3e}")
            assert frac < 1e-7, f"{BANDS[k]} (tau per step {tau_step:.3g}) keeps {frac:.3e} of its energy"

    assert loss[-1] > 0.5 * e[0, DONORS].sum(), "the donor bands did not decay: the test is not exercising absorption"
    if cooling:
        ch = {k: o[k][-1] for k in CHANNELS}
        ir_ledger = (d_ir[-1] - ch["kick_source"][IR] - ch["cooling_to_band"][IR] + ch["ir_gas_share"][IR]) / routed[-1]
        print(f"  IR ledger: (IR change - kick source - cooling return + gas share) / routed = {ir_ledger:.8f}")
        check_gas_share(flags, n_h, star)
        assert abs(ir_ledger - 1) < TOL_IR_LEDGER, f"IR gain = {ir_ledger:.6f}x the energy routed to it"
        assert ch["donated_in"][IR] == 0, "absorbed donor energy donated to the IR band directly"
    if thick:
        return
    assert np.max(np.abs(drift)) < tol, f"total band energy not conserved: max |E/E0 - 1| = {np.max(np.abs(drift)):.3e}"
    assert np.max(np.abs(gain[1:] - loss[1:]) / e_tot[0]) < tol, \
        f"IR gain / donor loss = {gain[-1] / loss[-1]:.6f} at the end"
    tol_ledger = max(tol, TOL_LEDGER)
    assert abs(d_ir[-1] / routed[-1] - 1) < tol_ledger and abs(d_donor[-1] / routed[-1] - 1) < tol_ledger, \
        f"IR gain = {d_ir[-1] / routed[-1]:.6f}x the absorbed donor energy routed to it"


def rsol_ledger(flags, n_h, star, half_dt=False):
    """Times, the ledger E_gas + (sum_b E_b - injected) c/c_tilde at each diagnostic row, and the flows the code tallies
    that move it, summed from the start: the cooling step's net heating that no band pays or receives (cosmic-ray,
    photoionization and photoelectric heating), its hydro work, what the return limiters withheld or kept (at
    c/c_tilde), the kicks' band sources (transport, zero over the box, and radiation work; at c/c_tilde), and the
    cooling solve's backward-Euler residual (its gas energy change minus its converged rate times dt)"""
    o, c = diag(flags, n_h, star, half_dt), cool_diag(flags, n_h, star, half_dt, cumulative=True)
    E, inj = o["E"], o["injected"].sum(axis=1)
    ledger = o["E_thermal"] + (E.sum(axis=1) - inj) / C_RATIO
    clips = (sum(c[k] for k in c if k.startswith("band_clip_min")) - sum(c[k] for k in c if k.startswith("band_clip_max")))
    # hydro work: DtInternalEnergy before the cooling call adds the IR absorbed since the last one (gas_DtIE_term holds both)
    booked = {"unrouted heat": c["gas_unrouted"], "hydro work": c["gas_DtIE_code_dt"], "return limiters": clips / C_RATIO,
              "kick sources": o["kick_source"].sum(axis=1) / C_RATIO, "BE residual": c["gas_dE_cooling"] - c["gas_Q_dt"]}
    return o["t"], ledger, booked


def untallied_rate(flags, n_h, star, half_dt=False):
    """The ledger's change beyond the tallied flows, after the first output (the restart ramp's short steps fall before
    it), per unit time and per unit of the IR band's ledger value (it drains the band), and the ledger's start over
    the band integral (to scale a tolerance)"""
    t, ledger, booked = rsol_ledger(flags, n_h, star, half_dt)
    rest = ledger - ledger[0] - sum(booked.values())
    e_ir = diag(flags, n_h, star, half_dt)["E"][:, -1] / C_RATIO
    i = int(np.argmin(np.abs(t - TIME_FIRST_OUTPUT)))
    band = np.sum(0.5 * (e_ir[i + 1:] + e_ir[i:-1]) * np.diff(t[i:]))
    return (rest[-1] - rest[i]) / band, abs(ledger[0]) / band


def check_rsol_ledger(flags, n_h, star, half_dt=False):
    """The box conserves E_gas + sum_b E_b c/c_tilde, the ledger of GIZMO's reduced-speed-of-light equations (radiation
    energy at c_tilde stands for c/c_tilde as much gas energy): every exchange between the bands and the gas must move
    them in that ratio, and the ledger may change only by the flows rsol_ledger tallies. The IR band's gas share, given
    to the gas 1:1 in band units, broke it: the band lost (c/c_tilde - 1) of the share per kick, about 2 f_gas of the
    band's ledger value per step in IR-thick gas, whatever the step"""
    t, ledger, booked = rsol_ledger(flags, n_h, star, half_dt)
    l0 = ledger[0]
    rest = ledger - l0 - sum(booked.values())
    print(f"\n{VARIANTS[flags]}{' + star' if star else ''}{', dt/2' if half_dt else ''}, n_H = {n_h:g}: ledger "
          f"E_gas + (bands - injected) c/c_tilde, start {l0:.6g}; change and tallied flows (cumulative, / start):")
    print("     time      change     " + "  ".join(f"{k:>15s}" for k in booked) + "        rest")
    for t_out in np.arange(0, t[-1] + 1e-9, TIME_FIRST_OUTPUT):
        i = int(np.argmin(np.abs(t - t_out)))
        print(f"    {t[i]:.4f}  {(ledger[i] - l0) / l0:+.4e}  " + "  ".join(f"{booked[k][i] / l0:+15.4e}" for k in booked)
              + f"  {rest[i] / l0:+.3e}")
    if half_dt:
        k, scale = untallied_rate(flags, n_h, star, True)
        k1, _ = untallied_rate(flags, n_h, star)
        print(f"  untallied ledger change per unit time and IR band energy after t = {TIME_FIRST_OUTPUT:g}: {k:+.4e} with "
              f"dt/2, {k1:+.4e} with dt")
        assert abs(k) <= STEP_RATIO_MAX * abs(k1) + TOL_RSOL_LEDGER * scale, \
            f"halving the step changes the ledger's untallied rate of change {k / k1:.3f}x: a loss per step"
    assert np.max(np.abs(rest)) < TOL_RSOL_LEDGER * abs(l0), \
        f"the ledger E_gas + E_b c/c_tilde moves by {rest[np.argmax(np.abs(rest))] / l0:+.3e} of it beyond the tallied flows"


def nu_eff_ev(t_eff):
    """rt_get_sigma's single-band rt_nu_eff_eV: number-weighted mean energy of a blackbody over 13.6-500 eV"""
    n = 10000
    e = 13.6 + np.arange(n) * ((500.0 - 13.6) / (n - 1))
    i_nu = e**3 / np.expm1(e * EV_ERG / (K_BOLTZMANN * t_eff))  # constant factors cancel in the ratio
    return i_nu.sum() / (i_nu / e).sum()


def source_luminosity(flags):
    """the source's luminosity in code units"""
    if "RT_ILIEV_TEST1" in flags:
        return Q_ILIEV * nu_eff_ev(float(SOURCE_PARAMS["star_Teff"])) * EV_ERG / UNIT_LUM_CGS
    return float(SOURCE_PARAMS["IonizingLuminosityPerSolarMass_cgs"]) * SOURCE_MASS / UNIT_LUM_CGS


def check_source(flags, n_h, star):
    o = diag(flags, n_h, star)
    l_code = source_luminosity(flags)
    t, E = o["t"], o["E"].sum(axis=1)
    injected = np.diff(o["kick_source"].sum(axis=1))  # per row: transport sums to zero over the box
    rate = injected / np.diff(t) / (C_RATIO * l_code)
    gain = (E[1:] - E[0]) / (C_RATIO * l_code * t[1:])
    if "RT_ILIEV_TEST1" in flags:
        nu = nu_eff_ev(float(SOURCE_PARAMS["star_Teff"]))
        q = injected / np.diff(t) / C_RATIO * UNIT_LUM_CGS / (nu * EV_ERG)
        print(f"\nrt_nu_eff_eV = {nu:.6f} eV; ionizing photons injected per second: first {q[0]:.6e}, last {q[-1]:.6e}")
    print(f"\n{VARIANTS[flags]}, n_H = {n_h:g}: L = {l_code:.6g} code units; per-row injection / (c_tilde/c L dt): first "
          f"{np.round(rate[:4], 8)}, last {np.round(rate[-3:], 8)}; band energy gain / (c_tilde/c L t) at the end "
          f"{gain[-1]:.8f}")
    assert np.max(np.abs(rate - 1)) < TOL_INJECTION, \
        f"injected per step / (c_tilde/c L dt) ranges over [{rate.min():.6g}, {rate.max():.6g}]"
    assert abs(gain[-1] - 1) < TOL_INJECTION, f"band energy gain = {gain[-1]:.6f} x c_tilde/c L t"


def check_starforge(flags, n_h, star):
    o = diag(flags, n_h, star)
    E, routed = o["E"], o["routed"]
    nb = E.shape[1]
    ir, h0, opt = nb - 1, 0, nb - 2
    ch = {c: o[c][-1] for c in CHANNELS}
    d_ir = E[-1, ir] - E[0, ir]
    ir_ledger = (d_ir - ch["kick_source"][ir] - ch["cooling_to_band"][ir] - ch["injected"][ir] + ch["ir_gas_share"][ir]) / routed[-1]
    band_change = E[-1].sum() - E[0].sum()
    band_flows = (ch["kick_source"].sum() + ch["cooling_to_band"].sum() + ch["injected"].sum() - ch["ir_gas_share"][ir]
                  + ch["donated_in"][ir])
    residual = (band_change - band_flows) / E[0].sum()
    injected = o["injected"].sum(axis=1)
    budget = E.sum(axis=1) + o["E_thermal"] - injected

    print(f"\n{VARIANTS[flags]}{' + star' if star else ''}, n_H = {n_h:g}: star luminosity {o['L_sun'][-1]:.4g} L_sun")
    print("  band            E(0)         E(end)      absorbed   donated in   kick source  cooling ret.   injected")
    for k, b in enumerate(BANDS_STARFORGE):
        print(f"  {b:13s} {E[0, k]:11.5g} {E[-1, k]:12.5g} {ch['absorbed'][k]:12.5g} {ch['donated_in'][k]:12.5g} "
              f"{ch['kick_source'][k]:12.5g} {ch['cooling_to_band'][k]:12.5g} {ch['injected'][k]:12.5g}")
    print(f"  IR ledger: (IR change - kick source - cooling return - injection + gas share) / routed = {ir_ledger:.8f}; "
          f"direct donation to IR / routed = {ch['donated_in'][ir] / routed[-1]:.6f}; routed {routed[-1]:.6g}")
    print(f"  band ledger residual {residual:+.3e} of the initial band energy")
    print(f"  ionizing band: absorbed {ch['absorbed'][h0]:.6g}, all donated to optical-NIR ({ch['donated_in'][opt]:.6g}); "
          f"gas thermal energy peaks at {o['E_thermal'].max():.4g} (t = {o['t'][np.argmax(o['E_thermal'])]:.3g}) from "
          f"{o['E_thermal'][0]:.4g}")
    if star:
        print(f"  injected {injected[-1]:.6g} = (1 {injected[-1] / o['lum_injected'][-1] - 1:+.2e}) x c_tilde/c L dt")
    print("  budget bands + gas thermal - injected, and the flows that move it (cumulative; band units unless noted):")
    print("     time      budget/b0-1   IR gas share  cooling return  gas emission routed (c/c_tilde x offered)  "
          "cooling-step gas dE   kick sources")
    for t_out in np.arange(0, o["t"][-1] + 1e-9, 0.024):
        i = int(np.argmin(np.abs(o["t"] - t_out)))
        print(f"    {o['t'][i]:.4f}   {budget[i] / budget[0] - 1:+.4e}   {o['ir_gas_share'][i, ir]:12.5g}   "
              f"{o['cooling_to_band'][i].sum():12.5g}   {o['cooling_offered'][i] / C_RATIO:16.5g}"
              f"                        {o['cooling_gas'][i]:12.5g}   {o['kick_source'][i].sum():12.5g}")

    check_gas_share(flags, n_h, star)
    assert routed[-1] > 0.5 * E[0, 1:ir].sum(), "the donor bands were not absorbed: the test is not exercising them"
    assert abs(residual) < TOL_BAND_LEDGER, f"band ledger does not close: residual {residual:+.3e} of the band energy"
    if star:
        assert abs(injected[-1] / o["lum_injected"][-1] - 1) < TOL_INJECTION, "injected energy is not c_tilde/c L dt"
    assert abs(ir_ledger - 1) < TOL_IR_LEDGER, f"IR gain = {ir_ledger:.6f}x the energy routed to it"
    assert ch["donated_in"][ir] == 0, f"{ch['donated_in'][ir] / routed[-1]:.6f} x routed donated to the IR band directly"


def check_molecular(flags, n_h, star):
    rows = re.findall(r"EOS_GAMMA_PROBE t=(\S+) updates=(\d+) above_1e-12=(\d+) max_rel=(\S+) gamma_range=\[(\S+), (\S+)\]",
                      open(f"{output_dir(flags, n_h, star)}/test_{TEST_NAME}.out").read())
    a = np.array(rows, dtype=float)
    t, max_rel, g_lo, g_hi = a[:, 0], a[:, 3], a[:, 4].min(), a[:, 5].max()
    print(f"\n{VARIANTS[flags]}, n_H = {n_h:g}: {a[:, 1].sum():.0f} EOS updates, gamma in [{g_lo:.6f}, {g_hi:.6f}]; "
          f"max |SoundSpeed^2 rho / (gamma P) - 1| = {max_rel.max():.3e} (at t = {t[np.argmax(max_rel)]:.4g}), "
          f"{a[:, 2].sum():.0f} updates above 1e-12")
    assert len(rows) > 0, "no EOS_GAMMA_PROBE output: the check is not exercised"
    assert g_hi - g_lo > 0.05, f"the adiabatic index only spans [{g_lo:.4f}, {g_hi:.4f}]: the check is not exercised"
    assert max_rel.max() < TOL_GAMMA_PROBE, f"sound speed inconsistent with the refreshed adiabatic index: {max_rel.max():.3e}"


def case(flags, n_h, *marks, star=False, half_dt=False):
    return pytest.param(flags, n_h, star, half_dt, marks=marks,
                        id=f"{VARIANTS[flags]}{'_star' if star else ''}{'_halfdt' if half_dt else ''}-n{tag(n_h)}")


# grouped by flag set, so each set is built once
CASES = ([case(PLAIN_RT, n) for n in (1e3, 1e4, 1e5, 1e7)]
         + [case(PLAIN_COOLING, n) for n in (1e3, 1e5) + THICK] + [case(PLAIN_COOLING, 1e8, half_dt=True)]
         + [case(POINT_SOURCE, 1e3), case(ILIEV, 1e3)]
         + [case(STARFORGE, n, star=s) for n in (1e3, 1e7) for s in (False, True)]
         + [case(STARFORGE, n) for n in THICK[1:]] + [case(STARFORGE, 1e8, half_dt=True)]
         + [case(MOLECULAR, 1e4)])


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(max_ranks=8),))
@pytest.mark.parametrize("flags,n_h,star,half_dt", CASES)
def test_rt_closed_box(flags, n_h, star, half_dt, num_mpi_ranks):
    run(flags, n_h, star, num_mpi_ranks, half_dt)
    if not half_dt:
        (check_molecular if is_molecular(flags) else check_starforge if is_starforge(flags) else check_source if is_source(flags)
         else check_bare)(flags, n_h, star)
    if "COOLING" in flags and not is_molecular(flags) and n_h in THICK and not star:
        check_rsol_ledger(flags, n_h, star, half_dt)


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(max_ranks=8),))
def test_rt_closed_box_gas_kernel(num_mpi_ranks):
    """A gas cell sizes its kernel to DesNumNgb +- MaxNumNgbDeviation whatever RT_SOURCES says: the looser tolerance and the
    neighbour floor of 64 the density loop gives radiation sources are for the non-gas source types only"""
    n_h = 1e3
    run(ALL_SOURCES, n_h, False, num_mpi_ranks)
    with h5py.File(sorted(glob(f"{output_dir(ALL_SOURCES, n_h, False)}/snapshot_*.hdf5"))[-1], "r") as F:
        g = F["PartType0"]
        h, rho, m = (g[k][:].astype(np.float64) for k in ("KernelMaxRadius", "Density", "Masses"))
    n_ngb = 4 * np.pi / 3 * h**3 * rho / m
    dev = np.abs(n_ngb - DES_NUM_NGB)
    print(f"\ngas neighbour number: median {np.median(n_ngb):.3f}, range [{n_ngb.min():.3f}, {n_ngb.max():.3f}]; "
          f"{(dev > 1.01 * MAX_NUM_NGB_DEVIATION).mean():.2%} of cells outside {DES_NUM_NGB} +- {MAX_NUM_NGB_DEVIATION}")
    assert dev.max() < 1.01 * MAX_NUM_NGB_DEVIATION, \
        f"gas kernels hold {n_ngb.min():.2f}-{n_ngb.max():.2f} neighbours, target {DES_NUM_NGB} +- {MAX_NUM_NGB_DEVIATION}"


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(max_ranks=8),))
def test_rt_closed_box_run_shorter_than_step(num_mpi_ranks):
    """A run much shorter than the step its cells want (3.3e-3, the RT Courant step), with MaxSizeTimestep longer than
    both: the step is limited by the run. The integer timeline spans the run, so a step of more than 8 times its length
    overflowed the step's tick count, which then read as a step below MinSizeTimestep: a STARFORGE build stops there
    (STOP_WHEN_BELOW_MINTIMESTEP, exit 888), and a build without that flag takes MinSizeTimestep steps."""
    n_h, t_max = 1e3, 3e-4
    out = TEST_DIR / "output_short_n1e3"
    run(STARFORGE, n_h, False, num_mpi_ranks, out=out,
        extra_overrides={"TimeMax": t_max, "TimeBetSnapshot": t_max / 2, "MaxSizeTimestep": 0.1})
    steps = [float(line.split("Systemstep:")[1]) for line in open(out / f"test_{TEST_NAME}.out") if line.startswith("Sync-Point")]
    print(f"\nrun of {t_max} in {len(steps)} steps, the last {steps[-1]:.6g}")
    # a snapshot start ramps the step up from MinSizeTimestep by factors of 2; it must end at the largest the run allows
    assert abs(steps[-1] / (0.5 * t_max) - 1) < 1e-4, f"last step {steps[-1]:.6g}, not half the run ({0.5 * t_max:.6g})"


# The IR band's exchange with the gas through the gas opacity, at two timesteps (see test_rt_closed_box_ir_gas_exchange)
EXCHANGE_CASES = ((1.2e7, 80.0), (1.2e7, 35.0), (1e9, 200.0), (1e9, 500.0))  # n_H, starting temperature T [K]
EXCHANGE_TIME_MAX = 0.048  # own step DT = TimeMax / 2^4 as in the other runs; the short run takes TimeMax / 2^8
EXCHANGE_DT_SHORT = 1.9e-4  # MaxSizeTimestep of the short run, rounding down to TimeMax / 2^8: 16x shorter
TOL_STEP = 1e-2  # own step against 16x shorter: band energy and gas thermal energy at the end
TOL_EQUILIBRIUM = 1e-2  # T_gas, T_dust and T_rad at the end against each other and against T


def xtag(n_h):
    return f"{n_h:.2g}".replace("e+0", "e")


def exchange_output_dir(n_h, t, short):
    return OUT_ROOT / f"output_irx{'_dt16' if short else ''}_n{xtag(n_h)}_T{t:g}"


def run_exchange(n_h, t, short, num_mpi_ranks):
    """STARFORGE build (no star), 16^3 glass in the 8 pc box: gas, dust and the IR band at T (the band at a T^4), the other
    bands empty, to EXCHANGE_TIME_MAX at the own step or 16x shorter"""
    get_cooling_tables(str(TEST_DIR))
    ic = f"{TEST_NAME}_n{xtag(n_h)}_T{t:g}_irx_ics"
    u_ir = 7.5657e-15 * t**4 / EV_ERG  # eV cm^-3
    make_rt_closed_box_ics(str(TEST_DIR / f"{ic}.hdf5"), glass="glass_16.hdf5", n_h=n_h, t_gas=t, t_rad=t,
                           u_bands_ev=(0.0, 0.0, 0.0, 0.0, u_ir), metallicity=Z_SOLAR_SPECIES, neutral_hydrogen=True)
    if _built.get("flags") != STARFORGE or not (TEST_DIR / "GIZMO").is_file():
        _built.clear()
        build_gizmo_for_test(TEST_NAME, 0, STARFORGE)
        _built["flags"] = STARFORGE
    out = exchange_output_dir(n_h, t, short)
    shutil.rmtree(out, ignore_errors=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    overrides = {"InitCondFile": ic, "OutputDir": out.name if OUT_ROOT == TEST_DIR else str(out),
                 "TimeMax": str(EXCHANGE_TIME_MAX), "TimeBetSnapshot": str(EXCHANGE_TIME_MAX / 2), **STARFORGE_PARAMS}
    if short:
        overrides["MaxSizeTimestep"] = str(EXCHANGE_DT_SHORT)
    cwd = getcwd()
    try:
        chdir(TEST_DIR)
        run_test(TEST_NAME, num_mpi_ranks, 0, timeout=600, restart_flag=2, param_overrides=overrides)
    finally:
        chdir(cwd)
    shutil.copy(TEST_DIR / f"test_{TEST_NAME}.out", out)
    assert_final_time(sorted(glob(f"{out}/snapshot_*.hdf5"))[-1], TEST_NAME, time_max=EXCHANGE_TIME_MAX)


def exchange_end_state(n_h, t, short):
    """end of the run: band energy and gas thermal energy (diagnostic rows, loop top), median T_gas, T_dust, T_rad of the
    last snapshot, the step, and the reduced-speed-of-light ledger's change beyond the tallied flows over its start"""
    out = exchange_output_dir(n_h, t, short)
    o = diag(STARFORGE, n_h, False, out=out)
    c = cool_diag(STARFORGE, n_h, False, cumulative=True, out=out)
    ledger = o["E_thermal"] + o["E"].sum(axis=1) / C_RATIO
    clips = sum(c[k] for k in c if k.startswith("band_clip_min")) - sum(c[k] for k in c if k.startswith("band_clip_max"))
    booked = c["gas_unrouted"] + c["gas_DtIE_code_dt"] + clips / C_RATIO + (c["gas_dE_cooling"] - c["gas_Q_dt"])
    rest = ledger - ledger[0] - booked
    with h5py.File(sorted(glob(f"{out}/snapshot_*.hdf5"))[-1], "r") as F:
        g = F["PartType0"]
        temps = [float(np.median(g[k][:])) for k in ("Temperature", "Dust_Temperature", "IRBand_Radiation_Temperature")]
    return {"t": o["t"][-1], "E_IR": o["E"][-1, -1], "E_IR0": o["E"][0, -1], "E_th": o["E_thermal"][-1], "T": temps,
            "dt": np.median(np.diff(o["t"][len(o["t"]) // 2:])), "ledger_rest": np.max(np.abs(rest)) / abs(ledger[0])}


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(max_ranks=8),))
@pytest.mark.parametrize("n_h,t", [pytest.param(n, t, id=f"n{xtag(n)}-T{t:g}") for n, t in EXCHANGE_CASES])
def test_rt_closed_box_ir_gas_exchange(n_h, t, num_mpi_ranks):
    """The IR band exchanges energy with the gas through the gas-phase part of its opacity. In a closed, IR-thick uniform
    box (STARFORGE build, no star) that starts with gas, dust and the band at one temperature T, that exchange must be the
    same physics at the own step (DT, IR kappa rho c_tilde DT of 10-40 at n_H = 1.2e7) and at a step 16x shorter:
      - the band energy and the gas thermal energy at the end agree between the two runs to TOL_STEP;
      - gas, dust and radiation stay at one temperature, T, at either step (TOL_EQUILIBRIUM): absorbing a band at T cannot
        heat the gas above T, and the band has no sink;
      - the ledger E_gas + E_band c/c_tilde is conserved beyond the tallied flows (TOL_RSOL_LEDGER).
    The gas starts above T as the code reads its specific energy (the IC sets it for atomic gas), so the runs include
    its relaxation. With the share taken from the band once per kick and given to the gas 1:1, the band energies at the end
    differed by 5.7% and 7.3% (1.2e7 at 80 and 35 K) and 7.8% and 18% (1e9 at 200 and 500 K) between the two steps; given
    at c/c_tilde with no emission through the gas opacity, the gas thermal energies differed by 11% (80 K) and 1.4% (35 K),
    the gas sat up to 12% above T_dust, and at 1e9, 500 K the short-step run lost 15% of its band and ended at 480-486 K."""
    for short in (False, True):
        run_exchange(n_h, t, short, num_mpi_ranks)
    own, sh = exchange_end_state(n_h, t, False), exchange_end_state(n_h, t, True)
    print(f"\nIR gas exchange, n_H = {n_h:g}, T = {t:g} K, to t = {own['t']:.4g}: steps {own['dt']:.4g} and {sh['dt']:.4g}")
    for name, s in (("own step", own), ("16x shorter", sh)):
        print(f"  {name:11s}: E_IR/E_IR(0) {s['E_IR'] / s['E_IR0']:.6f}, E_gas {s['E_th']:.6g}, T_gas {s['T'][0]:.3f} K, "
              f"T_dust {s['T'][1]:.3f} K, T_rad {s['T'][2]:.3f} K, ledger rest {s['ledger_rest']:.2e}")
    d_ir, d_th = sh["E_IR"] / own["E_IR"] - 1, sh["E_th"] / own["E_th"] - 1
    print(f"  16x shorter / own - 1: band energy {d_ir:+.3e}, gas thermal energy {d_th:+.3e}")
    assert own["dt"] > 10 * sh["dt"], f"the steps are {own['dt']:.4g} and {sh['dt']:.4g}: the check is not exercised"
    assert abs(d_ir) < TOL_STEP, f"the band energy at the end depends on the step: 16x shorter / own - 1 = {d_ir:+.3e}"
    assert abs(d_th) < TOL_STEP, f"the gas thermal energy at the end depends on the step: 16x shorter / own - 1 = {d_th:+.3e}"
    for name, s in (("own step", own), ("16x shorter", sh)):
        assert max(abs(x / t - 1) for x in s["T"]) < TOL_EQUILIBRIUM, \
            f"{name}: T_gas, T_dust, T_rad = {s['T'][0]:.4g}, {s['T'][1]:.4g}, {s['T'][2]:.4g} K, not {t:g} K"
        assert s["ledger_rest"] < TOL_RSOL_LEDGER, f"{name}: the ledger moves by {s['ledger_rest']:.3e} beyond the tallied flows"


# The cooling step's return of the gas's own emission to the bands (see test_rt_closed_box_cooling_return)
COOLRET_N_H = 1e8
COOLRET_C_RATIOS = (1e-4, 3e-4)  # RT_SPEEDOFLIGHT_REDUCTION
COOLRET_TIME_MAX = 0.048
TOL_RETURN = 1e-6  # band_returned_IR against the IR emission offered to it: 0 measured
TOL_ROUND = 1e-9  # round-off of the ledger sums, of the offered emission


def coolret_flags(c_ratio):
    """STARFORGE at c_tilde = c_ratio c: Config.sh sets 1e-4, an appended value redefines it (the later #define wins)"""
    return STARFORGE if c_ratio == C_RATIO else STARFORGE + (f"RT_SPEEDOFLIGHT_REDUCTION={c_ratio:g}",)


def run_cooling_return(c_ratio, num_mpi_ranks):
    """STARFORGE build at c_tilde = c_ratio c, no star, 16^3 glass in the 8 pc box at COOLRET_N_H, the bands as in the
    STARFORGE variants, to COOLRET_TIME_MAX"""
    get_cooling_tables(str(TEST_DIR))
    ic = f"{TEST_NAME}_n{tag(COOLRET_N_H)}_coolret_ics"
    make_rt_closed_box_ics(str(TEST_DIR / f"{ic}.hdf5"), glass="glass_16.hdf5", n_h=COOLRET_N_H,
                           u_bands_ev=U_BANDS_EV_IONIZING, metallicity=Z_SOLAR_SPECIES, neutral_hydrogen=True)
    flags = coolret_flags(c_ratio)
    if _built.get("flags") != flags or not (TEST_DIR / "GIZMO").is_file():
        _built.clear()
        build_gizmo_for_test(TEST_NAME, 0, flags)
        _built["flags"] = flags
    out = OUT_ROOT / f"output_coolret_c{c_ratio:g}_n{tag(COOLRET_N_H)}"
    shutil.rmtree(out, ignore_errors=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    overrides = {"InitCondFile": ic, "OutputDir": out.name if OUT_ROOT == TEST_DIR else str(out),
                 "TimeMax": str(COOLRET_TIME_MAX), "TimeBetSnapshot": str(COOLRET_TIME_MAX / 2), **STARFORGE_PARAMS}
    cwd = getcwd()
    try:
        chdir(TEST_DIR)
        run_test(TEST_NAME, num_mpi_ranks, 0, timeout=600, restart_flag=2, param_overrides=overrides)
    finally:
        chdir(cwd)
    shutil.copy(TEST_DIR / f"test_{TEST_NAME}.out", out)
    assert_final_time(sorted(glob(f"{out}/snapshot_*.hdf5"))[-1], TEST_NAME, time_max=COOLRET_TIME_MAX)
    return out


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(max_ranks=8),))
@pytest.mark.parametrize("c_ratio", COOLRET_C_RATIOS, ids=lambda c: f"c{c:g}")
def test_rt_closed_box_cooling_return(c_ratio, num_mpi_ranks):
    """The cooling solve charges the gas for its emission into each band and the cooling step gives the band c_tilde/c of
    it. In dense, dusty gas with cosmic-ray heating the gas loses energy mostly to the dust, and the heating, which no
    band pays for, offsets much of that loss, so the gas's net energy change over a step is a small remainder of its
    emission, of either sign. From the RT_DIAG_IR_DOUBLE_COUNT ledger (rt_cool_diag.txt) over the run:
      - the IR band receives all of what the cooling step offers it from the gas's own emission (band_offered_IR less the
        band side of the gas-opacity exchange, which is applied separately): band_returned_IR equals it (TOL_RETURN);
      - that offer is c_tilde/c times the gas's loss through the IR channels: dust coupling, molecular lines, Compton,
        and free-free, which the ledger reports only inside gas_HHe (H/He cooling, all losses), so it is bracketed by
        0 and c_tilde/c x that (measured 9.6e-7 of the offer at 1e-4 c); the dust coupling is > 99% of it.
    Limiting the return by the gas's net change (in gas units, against a return in band units) withheld all of it in
    every cell-step where the net change was heating, and part of it where the net loss was smaller than the return."""
    out = run_cooling_return(c_ratio, num_mpi_ranks)
    c = cool_diag(None, None, None, out=out)
    exchange_band = -c["gas_IR_exchange"] * c_ratio
    offered = c["band_offered_IR"] - exchange_band
    returned = c["band_returned_IR"]
    dust_loss = -c["gas_dust_coupling"]
    ir_loss = dust_loss - c["gas_mol"] - c["gas_compton"]
    clips = {k: c[k] for k in c if k.startswith("band_clip_")}
    print(f"\ncooling return, c_tilde = {c_ratio:g} c, n_H = {COOLRET_N_H:g}, {c['n_cool']:.0f} cell-steps: gas dust coupling "
          f"{-dust_loss:.6g}, cosmic-ray heating {c['gas_CR']:.6g} ({c['gas_CR'] / dust_loss:.4f} of the dust loss), "
          f"molecular {c['gas_mol']:.6g}, Compton {c['gas_compton']:.6g}, net cooling-step change {c['gas_dE_cooling']:.6g}")
    print(f"  IR band: offered {offered:.8g} (own emission; band side of the gas-opacity exchange {exchange_band:.6g}), "
          f"returned {returned:.8g}, returned / offered = {returned / offered:.8f}")
    print(f"  offered / (c_tilde/c x IR-channel loss) = {offered / (c_ratio * ir_loss):.8f} (H/He cooling "
          f"{-c['gas_HHe'] / ir_loss:.3e} of that loss), / (c_tilde/c x dust loss) = {offered / (c_ratio * dust_loss):.8f}")
    print("  clips (band units): " + ", ".join(f"{k[10:]} {v:.4g}" for k, v in clips.items()))
    assert dust_loss > 0 and c["gas_CR"] > 0.1 * dust_loss, \
        f"dust loss {dust_loss:.4g}, cosmic-ray heating {c['gas_CR']:.4g}: the check is not exercised"
    assert abs(returned / offered - 1) < TOL_RETURN, f"the IR band receives {returned / offered:.6f} x what the gas emitted to it"
    free_free = offered - c_ratio * ir_loss  # band units
    assert -TOL_ROUND * offered <= free_free <= -c_ratio * c["gas_HHe"] + TOL_ROUND * offered, \
        f"the IR band is offered {offered / (c_ratio * ir_loss):.8f} x c_tilde/c x the gas's IR-channel loss " \
        f"(H/He cooling {-c['gas_HHe'] / ir_loss:.3e} of it)"
    assert dust_loss > 0.99 * ir_loss, f"the dust coupling is {dust_loss / ir_loss:.4f} of the IR-channel loss"


# The cooling step's return of the gas's NUV emission in a build without RT_INFRARED (see test_rt_closed_box_nuv_return)
NUV_ONLY = ("RT_M1", "RT_COMOVING", "RT_SOURCES=32", "RT_NUV", "RT_DISABLE_RAD_PRESSURE", "IO_SUPPRESS_OUTPUT_EDDINGTON_TENSOR",
            "COOLING", "COOL_LOW_TEMPERATURES", "COOL_METAL_LINES_BY_SPECIES", "COOLING_ITERATION_COUNTERS")
NUVRET_C_RATIOS = (1e-4, 3e-4)  # RT_SPEEDOFLIGHT_REDUCTION
NUVRET_T_IC = 2.1e6  # K, as make_rt_closed_box_ics sets u (neutral atomic gas): 1.05e6 K at the code's ionized mu
NUVRET_TIME_MAX = 0.036  # the gas cools to ~3.5e5 K, losing ~60% of its thermal energy
NUVRET_DT_SNAP = 0.006
TOL_NUV_SHORT = 2e-2  # gain short of the loss: collisional-ionization + recombination cooling, routed to no band (1.1e-2)
TOL_NUV_OVER = 2e-3  # band gain beyond the gas loss: the cooling solve's backward-Euler residual (< 4e-4 of the loss here)
TOL_NUV_EVALS = 1e-4  # band gain per unit gas loss with the final rate evaluation skipped where redundant (0 measured)
C_KMS = 2.9979e5  # speed of light in code units


def nuv_flags(c_ratio, skip_final_eval=False):
    """NUV_ONLY at c_tilde = c_ratio c (an appended value redefines Config.sh's), optionally without the cooling solve's
    redundant final rate evaluation"""
    return (NUV_ONLY + (() if c_ratio == C_RATIO else (f"RT_SPEEDOFLIGHT_REDUCTION={c_ratio:g}",))
            + (("COOLING_SKIP_REDUNDANT_FINAL_EVAL",) if skip_final_eval else ()))


def run_nuv_return(c_ratio, num_mpi_ranks, skip_final_eval=False):
    """NUV_ONLY build: 16^3 glass in the 8 pc box at n_H = 1, solar metallicity, ~1e6 K, the band empty, to NUVRET_TIME_MAX"""
    get_cooling_tables(str(TEST_DIR))
    ic = f"{TEST_NAME}_nuvret_ics"
    make_rt_closed_box_ics(str(TEST_DIR / f"{ic}.hdf5"), glass="glass_16.hdf5", n_h=1.0, t_gas=NUVRET_T_IC, u_bands_ev=(0.0,),
                           metallicity=Z_SOLAR_SPECIES)
    flags = nuv_flags(c_ratio, skip_final_eval)
    if _built.get("flags") != flags or not (TEST_DIR / "GIZMO").is_file():
        _built.clear()
        build_gizmo_for_test(TEST_NAME, 0, flags)
        _built["flags"] = flags
    out = OUT_ROOT / f"output_nuvret_c{c_ratio:g}{'_skip' if skip_final_eval else ''}"
    shutil.rmtree(out, ignore_errors=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    overrides = {"InitCondFile": ic, "OutputDir": out.name if OUT_ROOT == TEST_DIR else str(out),
                 "TimeMax": str(NUVRET_TIME_MAX), "TimeBetSnapshot": str(NUVRET_DT_SNAP)}
    cwd = getcwd()
    try:
        chdir(TEST_DIR)
        run_test(TEST_NAME, num_mpi_ranks, 0, timeout=600, restart_flag=2, param_overrides=overrides)
    finally:
        chdir(cwd)
    shutil.copy(TEST_DIR / f"test_{TEST_NAME}.out", out)
    assert_final_time(sorted(glob(f"{out}/snapshot_*.hdf5"))[-1], TEST_NAME, time_max=NUVRET_TIME_MAX)
    return out


def nuv_return_ledger(out, c_ratio):
    """From the IC and every snapshot: times, gas thermal energy, NUV band energy, and the band energy absorbed by dust since
    the start (c_tilde (1 - albedo) kappa rho E from each output's PhotonOpacity, trapezoid in time; a build without
    RT_INFRARED donates it nowhere). Rate evaluations per cell-step, from the cooling counters in cpu.txt"""
    t, e_gas, e_band, rate = [], [], [], []
    for fn in [TEST_DIR / f"{TEST_NAME}_nuvret_ics.hdf5"] + sorted(glob(f"{out}/snapshot_*.hdf5")):
        with h5py.File(fn, "r") as F:
            g = F["PartType0"]
            t.append(float(F["Header"].attrs["Time"]))
            m, u = g["Masses"][:].astype(np.float64), g["InternalEnergy"][:].astype(np.float64)
            e = g["PhotonEnergy"][:].astype(np.float64).reshape(len(m), -1)[:, 0]
            e_gas.append(np.sum(m * u))
            e_band.append(e.sum())
            kappa = g["PhotonOpacity"][:].astype(np.float64).reshape(len(m), -1)[:, 0] if "PhotonOpacity" in g else 0.0
            rate.append(np.sum(c_ratio * C_KMS * (1 - ALBEDO) * kappa * g["Density"][:].astype(np.float64) * e))
    t, rate = np.array(t), np.array(rate)
    absorbed = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t))])
    cells = evals = 0
    for line in open(f"{out}/cpu.txt"):
        m = re.search(r"CoolIter\(sum/max over ranks\): cells=(\d+)/\d+ rate_evals=(\d+)/", line)
        if m:
            cells, evals = cells + int(m.group(1)), evals + int(m.group(2))
    return t, np.array(e_gas), np.array(e_band), absorbed, evals / max(cells, 1)


def nuv_band_gain_per_loss(out, c_ratio):
    """the band's gain (plus what dust absorbed from it) at c/c_tilde over the gas's thermal loss, from the start to each
    snapshot; the gas's fractional loss at the end; evaluations per cell-step"""
    t, e_gas, e_band, absorbed, evals = nuv_return_ledger(out, c_ratio)
    gain = (e_band[1:] - e_band[0] + absorbed[1:]) / c_ratio
    loss = e_gas[0] - e_gas[1:]
    return t[1:], gain / loss, loss[-1] / e_gas[0], absorbed[-1] / c_ratio / loss[-1], evals


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(max_ranks=8),))
@pytest.mark.parametrize("c_ratio", NUVRET_C_RATIOS, ids=lambda c: f"c{c:g}")
def test_rt_closed_box_nuv_return(c_ratio, num_mpi_ranks):
    """Without RT_INFRARED the cooling step returns the gas's NUV-routed emission (metal lines, collisional excitation, and
    free-free above 1e5 K) to the NUV band at c_tilde/c, the only band the cooling fills. A static, periodic box of hot
    (1e6 K), solar-metallicity gas at n_H = 1 with the band empty cools to ~3.5e5 K, so nearly all of its loss is
    NUV-routed emission, and the closed box conserves E_gas + E_NUV c/c_tilde up to the flows that leave it by design:
      - dust absorption of the band (no donation target without RT_INFRARED): booked from the snapshots, 8e-4 of the gas
        loss at 1e-4 c and 2.5e-3 at 3e-4 c;
      - the gas's collisional-ionization and recombination cooling, which the cooling charges but routes to no band (1.1e-2
        of the loss; molecular and dust cooling are cut off at these temperatures, and the UV-background and cosmic-ray
        heating, 1.5e-6 of the loss, are the only heating: no hydro work, no radiation pressure). These, and the solve's
        backward-Euler residual (< 4e-4), bound the band's gain per unit gas loss from both sides (TOL_NUV_SHORT, TOL_NUV_OVER),
        at every output. Measured: 0.98879 at 1e-4 c, 0.98885 at 3e-4 c.
    The optically-thick cap on the cooling rate is not active at this density. The cooling solve evaluates the rate ~7 times
    per cell-step (more than 2 is asserted, so a per-evaluation sum would show): each evaluation added its NUV emission to
    the band's accumulator, and the band received the sum, 6.90x the gas loss at both c_tilde, before the accumulator was
    reset at each evaluation."""
    out = run_nuv_return(c_ratio, num_mpi_ranks)
    t, ratio, lost, absorbed, evals = nuv_band_gain_per_loss(out, c_ratio)
    print(f"\nNUV cooling return, no RT_INFRARED, c_tilde = {c_ratio:g} c: the gas loses {lost:.4f} of its thermal energy by "
          f"t = {t[-1]:.4g}; band absorbed by dust {absorbed:.3e} of the loss; {evals:.3f} rate evaluations per cell-step")
    print("  band gain (+ absorbed) c/c_tilde / gas loss: " + ", ".join(f"t={a:.4g} {r:.6f}" for a, r in zip(t, ratio)))
    assert lost > 0.3 and evals > 2, f"the gas loses {lost:.3f} of its energy, {evals:.2f} evaluations per cell-step: not exercised"
    worst = ratio[np.argmax(np.abs(ratio - 1))]
    assert np.all(ratio > 1 - TOL_NUV_SHORT) and np.all(ratio < 1 + TOL_NUV_OVER), \
        f"the NUV band gains {worst:.6f} x c_tilde/c x the gas's thermal loss"


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(max_ranks=8),))
def test_rt_closed_box_nuv_return_evaluations(num_mpi_ranks):
    """The NUV band's gain per unit gas loss in the box of test_rt_closed_box_nuv_return (1e-4 c) must not depend on how many
    times the cooling solve evaluates the rate: with COOLING_SKIP_REDUNDANT_FINAL_EVAL the solve skips its final evaluation
    whenever the root it returns is the point it evaluated last (6.999 -> 6.820 evaluations per cell-step), and the gain per
    unit loss must not change (TOL_NUV_EVALS; identical to 8 digits measured). The evaluation count must change by more than
    100 x TOL_NUV_EVALS, so that a gain proportional to it would show. With the emission summed over evaluations the gain per
    unit loss fell by 2.4% (6.893 -> 6.725)."""
    r = {}
    for skip in (False, True):
        out = run_nuv_return(C_RATIO, num_mpi_ranks, skip_final_eval=skip)
        t, ratio, _, _, evals = nuv_band_gain_per_loss(out, C_RATIO)
        r[skip] = (ratio[-1], evals)
    print(f"\nNUV cooling return, no RT_INFRARED: band gain / gas loss {r[False][0]:.8f} with {r[False][1]:.3f} rate evaluations "
          f"per cell-step, {r[True][0]:.8f} with {r[True][1]:.3f} (final evaluation skipped)")
    assert 1 - r[True][1] / r[False][1] > 100 * TOL_NUV_EVALS, \
        f"{r[False][1]:.3f} and {r[True][1]:.3f} evaluations per cell-step: the check is not exercised"
    assert abs(r[True][0] / r[False][0] - 1) < TOL_NUV_EVALS, \
        f"the band gain per unit gas loss changes by {r[True][0] / r[False][0] - 1:+.3e} with the redundant final evaluation skipped"


# The cooling step's return of the gas's IR emission in a build without RT_NUV (see test_rt_closed_box_ir_return_without_nuv)
IR_NO_NUV = tuple(f for f in PLAIN_COOLING if f != "RT_NUV") + ("COOLING_ITERATION_COUNTERS",)
IRRET_N_H = 1e7
IRRET_T_GAS = 300.0  # K: the gas cools into the IR band through the dust and its molecular lines


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(max_ranks=8),))
def test_rt_closed_box_ir_return_without_nuv(num_mpi_ranks):
    """CoolingRate fills the IR band's accumulator once per rate evaluation, and the cooling solve evaluates the rate ~9 times
    per cell-step; only the last (converged) evaluation may reach the band. The accumulator was reset per evaluation only
    inside the RT_NUV block, so an RT_INFRARED build without RT_NUV summed the evaluations, and the dust-temperature solve read
    the running sum as the gas's IR emission. Build: the plain COOLING variant without RT_NUV, 16^3 glass in the 8 pc box at
    n_H = 1e7, gas at 300 K, dust and IR band at 11.75 K equilibrium, to t = 0.048. From the RT_DIAG_IR_DOUBLE_COUNT ledger
    (rt_cool_diag.txt) over the run, as in test_rt_closed_box_cooling_return: the IR band receives what it is offered
    (TOL_RETURN), and the offer is c_tilde/c times the gas's loss through the IR channels (dust coupling, molecular lines,
    Compton; free-free bracketed by the H/He cooling). With the sum it was offered 8.2e5x that and received 5.9e4x (the
    runaway cap, 10 u m per cell-step, withheld the rest); measured 1.00000000 with the reset."""
    get_cooling_tables(str(TEST_DIR))
    ic = f"{TEST_NAME}_n{tag(IRRET_N_H)}_irnonuv_ics"
    make_rt_closed_box_ics(str(TEST_DIR / f"{ic}.hdf5"), glass="glass_16.hdf5", n_h=IRRET_N_H, t_gas=IRRET_T_GAS,
                           u_bands_ev=(20.0, 20.0, 30.0), metallicity=Z_SOLAR_SPECIES)  # photoelectric, optical-NIR, IR
    if _built.get("flags") != IR_NO_NUV or not (TEST_DIR / "GIZMO").is_file():
        _built.clear()
        build_gizmo_for_test(TEST_NAME, 0, IR_NO_NUV)
        _built["flags"] = IR_NO_NUV
    out = OUT_ROOT / f"output_irnonuv_n{tag(IRRET_N_H)}"
    shutil.rmtree(out, ignore_errors=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    overrides = {"InitCondFile": ic, "OutputDir": out.name if OUT_ROOT == TEST_DIR else str(out),
                 "TimeMax": str(COOLRET_TIME_MAX), "TimeBetSnapshot": str(COOLRET_TIME_MAX / 2)}
    cwd = getcwd()
    try:
        chdir(TEST_DIR)
        run_test(TEST_NAME, num_mpi_ranks, 0, timeout=600, restart_flag=2, param_overrides=overrides)
    finally:
        chdir(cwd)
    shutil.copy(TEST_DIR / f"test_{TEST_NAME}.out", out)
    assert_final_time(sorted(glob(f"{out}/snapshot_*.hdf5"))[-1], TEST_NAME, time_max=COOLRET_TIME_MAX)
    c = cool_diag(None, None, None, out=out)
    offered = c["band_offered_IR"] + c["gas_IR_exchange"] * C_RATIO  # less the band side of the gas-opacity exchange
    returned = c["band_returned_IR"]
    ir_loss = -c["gas_dust_coupling"] - c["gas_mol"] - c["gas_compton"]
    cells = evals = 0
    for line in open(f"{out}/cpu.txt"):
        m = re.search(r"CoolIter\(sum/max over ranks\): cells=(\d+)/\d+ rate_evals=(\d+)/", line)
        if m:
            cells, evals = cells + int(m.group(1)), evals + int(m.group(2))
    print(f"\nIR cooling return, no RT_NUV, n_H = {IRRET_N_H:g}: {evals / max(cells, 1):.3f} rate evaluations per cell-step; IR band "
          f"offered {offered:.8g}, returned {returned:.8g}; offered / (c_tilde/c x IR-channel loss) = {offered / (C_RATIO * ir_loss):.8f}")
    assert ir_loss > 0 and evals > 2 * cells, \
        f"IR-channel loss {ir_loss:.4g}, {evals / max(cells, 1):.2f} evaluations per cell-step: the check is not exercised"
    assert abs(returned / offered - 1) < TOL_RETURN, f"the IR band receives {returned / offered:.6f} x what the gas emitted to it"
    free_free = offered - C_RATIO * ir_loss  # band units
    assert -TOL_ROUND * offered <= free_free <= -C_RATIO * c["gas_HHe"] + TOL_ROUND * offered, \
        f"the IR band is offered {offered / (C_RATIO * ir_loss):.8f} x c_tilde/c x the gas's IR-channel loss"
