"""One-zone checks of the cooling rate and of the implicit cooling step (DoCooling).

Builds GIZMO with the STARFORGE cooling configuration, without and with radiative transfer, links
cooling_onezone_driver.cc against its objects, and calls the production routines on single cells:

  hot gas       the net cooling rate above 1e6 K must not depend on whether the build has radiative transfer:
                dust is destroyed in hot gas, and what is left is the same H/He/metal cooling in both builds.
  floor         a cell that is still cooling at the temperature floor ends the step at the floor, whatever the
                timestep (non-RT build with MinGasTemp = 10 K, where dense gas is still cooling at the floor).
  stiff step    a cell that cools by a large factor in one step lands on the root of the implicit equation, not
                merely within a small fraction of its starting energy.
  H2 formation  in cold atomic gas with no dissociating radiation the molecular mass fraction f = 2 n_H2 / n_H0 grows by
                grain-surface formation alone, df/dt = 2 R n_H (1 - f), with R the grain coefficient of the network
                (Glover & Jappsen 2007) and n_H the density of hydrogen nuclei, X rho / m_p.
  H2 shielding  in a dissociating field the equilibrium fraction balances that formation against photodissociation at
                3.3e-11 G0 /s times the self-shielding function of Draine & Bertoldi (1996) as modified by Gnedin &
                Draine (2014), evaluated at the column of H2 molecules, N_H2 = f N_H / 2. Without radiative transfer
                the field is the interstellar background as photoelectric heating takes it, dust-attenuated.
  H2 estimator  the equilibrium estimator of the molecular fraction (COOL_MOLECFRAC=5, in a cooling build without the
                non-equilibrium network) solves the same balance in closed form, with its own dust abundance, cosmic-ray
                rate and shielding weight, for the cell's own column.
  ionized EOS   pressure and internal energy count the same particles: P/(rho u) = 2/3 for monatomic gas, ionized
                or not.
  line bath     the low-temperature line cooling is multiplied by (T - Tb)/(T + Tb) for a radiation bath Tb. With an
                evolved IR band, Tb is the temperature of a blackbody of the band's energy density, (u/a)^(1/4): a
                diluted greybody (u = W a Trad^4, W << 1) is a bath of W^(1/4) Trad, not of its colour temperature
                Trad. For a blackbody field (W = 1) the two agree. Tb is floored at the CMB temperature. The band holds
                the CMB only with the interstellar background field; without it the CMB's energy density is added.
No simulation is run; the four builds are the only slow part.
"""

import os
import subprocess
from os.path import abspath, dirname, join

import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, get_cooling_tables, link_test_driver, variant_suffix

TEST_NAME = "cooling_onezone"
TEST_DIR = dirname(abspath(__file__))
REPO = abspath(join(TEST_DIR, "..", ".."))
PARAMS = join("..", "dust_temp_solvers", "dust_temp_solvers.params")  # any STARFORGE parameter file; relative, GIZMO truncates long paths
RT_FLAGS = ("SINGLE_STAR_FB_RAD",)
NO_ISRF_FLAGS = RT_FLAGS + ("RT_ISRF_BACKGROUND=0",)  # radiative transfer without the interstellar background field
EQM_TEST = "isodisk_dmdispersion"  # a cooling configuration without the non-equilibrium H2 network or the molecular star formation criterion
EQM_PARAMS = join("..", EQM_TEST, EQM_TEST + ".params")

_drivers = {}


def _driver(flags=(), config=TEST_NAME):
    """Build GIZMO with a test's Config.sh plus flags and link the driver against it (once per pytest session)."""
    if (config, flags) not in _drivers:
        exe = join(TEST_DIR, "output", "cooling_onezone_driver" + ("" if config == TEST_NAME else "_" + config) + variant_suffix(flags))
        cwd = os.getcwd()
        os.chdir(REPO)
        try:
            build_gizmo_for_test(config, extra_config_flags=flags, post_build=lambda: link_test_driver(join(TEST_DIR, "cooling_onezone_driver.cc"), exe))
        finally:
            os.chdir(cwd)
        get_cooling_tables(TEST_DIR)
        _drivers[(config, flags)] = exe
    return _drivers[(config, flags)]


def _run(flags, mode, cases, min_gas_temp=None, config=TEST_NAME, params=PARAMS):
    args = [_driver(flags, config), params, mode] + ([str(min_gas_temp)] if min_gas_temp is not None else [])
    stdin = "".join("%g %g %g\n" % c for c in cases)
    r = subprocess.run(args, input=stdin, capture_output=True, text=True, cwd=TEST_DIR)
    assert r.returncode == 0, "driver failed:\n%s" % r.stderr[-4000:]
    rows = np.array([l.split()[1:] for l in r.stdout.splitlines() if l.startswith("RESULT")], dtype=float)
    assert len(rows) == len(cases), "driver returned %d of %d cases" % (len(rows), len(cases))
    return rows


pytestmark = pytest.mark.skipif(bool(os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN")), reason="builds GIZMO; nothing to validate from external snapshots")


def test_hot_gas_cooling_independent_of_rt():
    cases = [(nH, T, 1e-5) for nH in (1.0, 100.0) for T in 10 ** np.arange(6.0, 9.01, 0.5)]
    nort, rt = _run((), "lambda", cases), _run(RT_FLAGS, "lambda", cases)
    ratio = rt[:, 2] / nort[:, 2]
    print("\nT [K], net cooling rate with RT / without: " + "  ".join("%.3g: %.4g" % (T, x) for T, x in zip(rt[:, 1], ratio)))
    assert np.all(np.abs(ratio - 1) < 0.02), "hot-gas cooling differs between the RT and non-RT builds by up to a factor %.3g (at T = %.3g K)" % (ratio.max(), rt[np.argmax(ratio), 1])


def test_cooling_stops_at_floor():
    cases = [(1e8, T, dt) for T in (10.5, 12.0, 30.0) for dt in (1e-5, 1e-3)]
    r = _run((), "docool", cases, min_gas_temp=10)
    print("\nnH, T, dt, u_new/u_floor: " + "  ".join("(%g, %g, %g): %.4g" % tuple(x[:4]) for x in r))
    assert np.all(r[:, 3] >= 1 - 1e-10), "DoCooling returned an energy below the floor: u/u_floor = %.3g" % r[:, 3].min()


def test_stiff_cooling_step_lands_on_root():
    cases = [(nH, 1e6, dt) for nH, dt in ((1e4, 1e-4), (1e4, 1e-3), (1e6, 1e-6), (1e6, 1e-5), (1e6, 1e-4), (1e6, 1e-3))]
    r = _run((), "docool", cases)
    assert np.all(r[:, 4] > 0), "reference root not found"
    ratio = r[:, 3] / r[:, 4]
    print("\nnH, dt, u_root/u_floor, u_new/u_root: " + "  ".join("(%g, %g) %.3g: %.4g" % (x[0], x[2], x[4], q) for x, q in zip(r, ratio)))
    assert np.all(np.abs(ratio - 1) < 0.05), "DoCooling missed the root of its implicit equation by up to a factor %.3g" % ratio[np.argmax(np.abs(ratio - 1))]


def test_pressure_counts_the_particles_of_the_energy():
    # the 3e-4 left in ionized gas is the electron mass, which u's denominator includes
    cases = [(1.0, 1e6, 1e-5), (100.0, 1e5, 1e-5), (100.0, 3e4, 1e-5), (100.0, 5000.0, 1e-5)]
    r = _run((), "eos", cases)
    print("\nT, n_e/n_H, P/(rho u): " + "  ".join("(%g, %.3g): %.5f" % (x[1], x[2], x[3]) for x in r))
    assert np.all(np.abs(r[:, 3] - 2.0 / 3.0) < 2e-3), "P/(rho u) = %.4f for monatomic gas (should be 2/3)" % r[np.argmax(np.abs(r[:, 3] - 2.0 / 3.0)), 3]



def grain_h2_coefficient(T, Tdust, fdg):
    """Grain-surface H2 formation coefficient R [cm^3/s] of the non-equilibrium network: dn_H2/dt = R n_H n_HI"""
    return 3e-18 * np.sqrt(T) / ((1 + 4e-2 * np.sqrt(T + Tdust) + 2e-3 * T + 8e-6 * T * T) * (1 + 1e4 / np.exp(np.minimum(90.0, 600.0 / Tdust)))) * fdg


def test_h2_formation_rate_per_hydrogen_nucleus():
    cases = [(nH, T, 0.03 / (2 * grain_h2_coefficient(T, 15.0, 1.0) * nH)) for nH, T in ((1e2, 50.0), (1e3, 50.0), (1e3, 20.0), (1e4, 20.0))]
    r = _run(RT_FLAGS, "h2form", cases)
    nH, T, t, f, Tdust, fdg = r.T
    rate, expected = -np.log1p(-f) / t, 2 * grain_h2_coefficient(T, Tdust, fdg) * nH
    print("\nnH, T, f, formation rate / (2 R n_H): " + "  ".join("(%g, %g) %.4f: %.4f" % x for x in zip(nH, T, f, rate / expected)))
    assert np.all((f > 0.01) & (f < 0.1)), "the molecular fraction left the range the estimate is made for: %s" % f
    assert np.all(np.abs(rate / expected - 1) < 0.03), "H2 formation rate / (2 R n_H) = %s" % np.round(rate / expected, 4)


def h2_self_shielding(N_H2, T, w=0.035):
    """Draine & Bertoldi (1996) self-shielding function with the Gnedin & Draine (2014) weights, for thermal broadening only"""
    x, b5 = N_H2 / 5e14, np.sqrt(2) * 0.111 * np.sqrt(T)
    return (1 - w) / (1 + x / b5) ** 2 + w / np.sqrt(1 + x) * np.exp(-8.5e-4 * np.sqrt(1 + x))


def test_h2_photodissociation_equilibrium_shielded_by_h2_column():
    from scipy.optimize import brentq

    r = _run(RT_FLAGS, "h2eq", [(1e2, 50.0, 1e20), (1e2, 50.0, 1e21), (1e3, 20.0, 1e20)])
    nH, T, NH, f, Tdust, fdg, G0, zeta = r.T
    expected = np.array([brentq(lambda x: 2 * grain_h2_coefficient(T[k], Tdust[k], fdg[k]) * nH[k] * (1 - x)
                                - (3.3e-11 * G0[k] * h2_self_shielding(x * NH[k] / 2, T[k]) + zeta[k]) * x, 1e-12, 1.0) for k in range(len(f))])
    print("\nnH, N_H, f, f / expected: " + "  ".join("(%g, %.3g) %.4f: %.3f" % x for x in zip(nH, NH, f, f / expected)))
    assert np.all((expected > 3e-3) & (expected < 0.6)), "the cases left the partly molecular range: %s" % expected
    assert np.all(np.abs(f / expected - 1) < 0.05), "equilibrium H2 fraction / expected = %s" % np.round(f / expected, 3)


def test_h2_photodissociation_by_interstellar_background():
    from scipy.optimize import brentq

    # without radiative transfer the field is the interstellar background, attenuated by dust along the cell's column:
    # 1.5-1.6 Habing at the two thinner columns, 0.57 at the thickest
    r = _run((), "h2eq", [(30.0, 50.0, 1e20), (10.0, 50.0, 1e21), (1e2, 50.0, 3e19)])
    nH, T, NH, f, Tdust, fdg, G0, zeta = r.T
    expected = np.array([brentq(lambda x: 2 * grain_h2_coefficient(T[k], Tdust[k], fdg[k]) * nH[k] * (1 - x)
                                - (3.3e-11 * G0[k] * h2_self_shielding(x * NH[k] / 2, T[k]) + zeta[k]) * x, 1e-12, 1.0) for k in range(len(f))])
    print("\nnH, N_H, G0, f, f / expected: " + "  ".join("(%g, %.3g) %.3g, %.4f: %.3f" % x for x in zip(nH, NH, G0, f, f / expected)))
    assert np.all((expected > 3e-3) & (expected < 0.6)), "the cases left the partly molecular range: %s" % expected
    assert np.all(np.abs(f / expected - 1) < 0.05), "equilibrium H2 fraction / expected = %s" % np.round(f / expected, 3)


def test_h2_equilibrium_estimator():
    from scipy.optimize import brentq

    zeta, w = 7.525e-16, 0.2  # the estimator's cosmic-ray destruction rate [1/s] and shielding weight
    # Two unshielded cells and three where shielding lowers the dissociation rate by 20-25%. At stronger shielding the
    # estimator's iteration stops after one secant step, up to a factor 2 below the root of its own equation, so
    # those columns say nothing about the density and column it is given.
    cases = [(1e3, 50.0, 1e12), (1e4, 50.0, 1e12), (1e2, 50.0, 3e19), (1e3, 50.0, 3e18), (1e3, 20.0, 3e18)]
    r = _run(("COOL_MOLECFRAC=5",), "h2est", cases, config=EQM_TEST, params=EQM_PARAMS)
    nH, T, NH, f, Tdust, fdg, G0 = r.T
    expected = np.array([brentq(lambda x: 2 * grain_h2_coefficient(T[k], Tdust[k], fdg[k]) * nH[k] * (1 - x)
                                - (3.3e-11 * G0[k] * h2_self_shielding(x * NH[k] / 2, T[k], w) + zeta) * x, 1e-12, 1.0) for k in range(len(f))])
    shielding = h2_self_shielding(expected * NH / 2, T, w)
    print("\nnH, N_H, shielding, f, f / expected: " + "  ".join("(%g, %.3g) %.3g, %.3e: %.3f" % x for x in zip(nH, NH, shielding, f, f / expected)))
    thin = shielding > 0.99
    assert thin.sum() == 2 and np.all((shielding[~thin] > 0.7) & (shielding[~thin] < 0.85)), "the cases are not two unshielded and three partly shielded ones: %s" % shielding
    assert np.all(np.abs(f[thin] / expected[thin] - 1) < 0.02), "unshielded equilibrium H2 fraction / expected = %s" % np.round(f[thin] / expected[thin], 3)
    assert np.all(np.abs(f[~thin] / expected[~thin] - 1) < 0.05), "partly shielded equilibrium H2 fraction / expected = %s" % np.round(f[~thin] / expected[~thin], 3)


def _line_bath(cases, flags=RT_FLAGS):
    """bath temperature, and the expected one: the energy-density temperature within [T_cmb, Trad], of the band alone
    where it holds the CMB (RT_FLAGS) and of the band plus the CMB where it does not"""
    nH, Trad, W, u, Tb, Tcmb = _run(flags, "bath", cases).T
    expected = np.maximum(Tcmb, np.minimum(Trad, (W * Trad**4 + (0 if flags == RT_FLAGS else Tcmb**4)) ** 0.25))
    print("\nTrad, W, u [eV/cm^3]: bath, expected: " + "  ".join("(%g, %g, %.3g): %.4f, %.4f" % x for x in zip(Trad, W, u, Tb, expected)))
    return Tb, expected


def test_line_bath_of_diluted_greybody_is_energy_density_temperature():
    # IR fields like those inside a cold cloud (W ~ 1e-2), and one below the CMB energy density
    cases = [(1e3, Trad, W) for Trad, W in ((12.0, 1e-2), (20.0, 1e-2), (30.0, 3e-3), (12.0, 1e-3))]
    Tb, expected = _line_bath(cases)
    assert np.all(np.abs(Tb / expected - 1) < 1e-3), "line-cooling bath / energy-density temperature = %s" % np.round(Tb / expected, 4)


def test_line_bath_of_blackbody_is_its_temperature():
    cases = [(1e3, Trad, 1.0) for Trad in (10.0, 20.0, 100.0)]
    Tb, expected = _line_bath(cases)
    # to roundoff: a bath 2e-5 below the band's temperature, from a mismatched radiation constant, lets the lines cool gas in equilibrium with the band
    assert np.all(np.abs(Tb / expected - 1) < 1e-6), "line-cooling bath / blackbody temperature - 1 = %s" % (Tb / expected - 1)


def test_line_bath_adds_cmb_where_band_lacks_it():
    # band energy density 0.37, 1 and 29 times the CMB's, and a blackbody
    cases = [(1e3, Trad, W) for Trad, W in ((12.0, 1e-3), (12.0, 2.68e-3), (20.0, 1e-2), (20.0, 1.0))]
    Tb, expected = _line_bath(cases, NO_ISRF_FLAGS)
    assert np.all(np.abs(Tb / expected - 1) < 1e-3), "line-cooling bath / energy-density temperature of band + CMB = %s" % np.round(Tb / expected, 4)
