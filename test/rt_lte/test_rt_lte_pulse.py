"""T3: a radiation pulse in pressure balance with the gas, at rest and advected (He, Wibking & Krumholz 2024,
arXiv:2404.08247, sections 5.3-5.4), on a periodic 1D chain of equal-mass cells (BOX_SPATIAL_DIMENSION=1).

Setup: x in [0, 1024] cm, T = T0 + (T1 - T0) exp(-(x - 512)^2 / (2 w^2)), T0 = 1e7 K, T1 = 2e7 K, w = 24 cm,
rho = rho0 T0/T + (a mu / 3 k)(T0^4/T - T^3) with rho0 = 1.2 g/cm^3 (gas plus radiation pressure uniform), mu = 2.33,
gamma = 5/3, pure absorption, band in LTE with the gas. Two cases of the paper:
  static:  kappa = 100 cm^2/g, v0 = 1e6 cm/s, 512 cells (tau per cell 240, beta tau_pulse 0.1)
  dynamic: kappa = 500 cm^2/g, v0 = 3e7 cm/s, 1024 cells (tau per cell 600, beta tau_pulse 14)
to t = 4.8e-5 s, at c_r/c = 0.01 and 0.1 (v tau / c_r from 0.96 to 1440). The core is light (rho 0.066 at the peak), so
its equal-mass cells are 5-10 times larger than outside.

Checked (tolerances from the measured values):
  - the advected run, shifted back by v0 t, against the run at rest (same c_r and scheme): Galilean invariance;
  - the run at rest against the independent 1D Lagrangian reference (lagrange1d.py: Eddington diffusion in the mode's
    c_r conventions) with the same number of equal-mass zones; the converged reference and the one at c are printed;
  - the ledger E_th + E_kin + (c/c_r) E_band, which with live gas is conserved only to truncation error (the radiation
    force and the band's P:grad v work are computed separately);
  - with the gas held fixed (FREEZE_HYDRO_FULL) against the reference with fixed gas: transport and exchange alone;
  - own step against a 4x shorter one (CourantFac 0.4 against 0.1, with DEVELOPER_MODE so that it is read);
  - the quasi-1D glass tube against the 1D chain (printed)."""

import numpy as np
import pytest

from rt_lte_common import SCHEMES, ledger, prune, read_gas, run, snapshots, OUT_ROOT
from make_rt_lte_ics import write_ics
import lte_reference as ref

L_BOX, X0, W = 1024.0, 512.0, 24.0
T0, T1, RHO0, MU, GAMMA = 1e7, 2e7, 1.2, 2.33, 5.0 / 3.0
T_END = 4.8e-5
CASES = {"static": dict(kappa=100.0, v0=1e6, n=512), "dynamic": dict(kappa=500.0, v0=3e7, n=1024)}

# Tolerances from the measured values:
TOL_GALILEAN = 1e-9            # advected vs rest, L1; measured <= 2.5e-11
TOL_L1_LIVE = 0.25             # live gas vs the reference at the same resolution, L1; measured <= 0.174
TOL_LEDGER_LIVE = 3e-3         # measured <= 1.9e-3 (reference <= 2.4e-6)
TOL_L1_FROZEN = 0.1            # frozen gas vs the frozen reference, L1; measured 0.061, 0.023
TOL_LEDGER_FROZEN = 1e-12      # measured <= 1.5e-14
TOL_STEP = 5e-3                # own step against 4x shorter, L1; measured 5.8e-4


def profiles(x):
    T = T0 + (T1 - T0) * np.exp(-((x - X0) ** 2) / (2 * W ** 2))
    rho = RHO0 * T0 / T + ref.A_RAD * MU * ref.M_P / (3 * ref.K_B) * (T0 ** 4 / T - T ** 3)
    return T, rho


def chain(n):
    """equal-mass cell centres on the periodic chain, and the cell mass"""
    xf = np.linspace(0, L_BOX, 200001)
    _, rho = profiles(xf)
    mcum = np.concatenate([[0], np.cumsum(0.5 * (rho[1:] + rho[:-1]) * np.diff(xf))])
    m = mcum[-1] / n
    return np.interp((np.arange(n) + 0.5) * m, mcum, xf), m


def make_ics(n, v0):
    def f(path):
        x, m = chain(n)
        T, _ = profiles(x)
        u = ref.K_B * T / ((GAMMA - 1) * MU * ref.M_P)
        pos = np.zeros((n, 3))
        pos[:, 0] = x
        vel = np.zeros((n, 3))
        vel[:, 0] = v0
        write_ics(path, pos, m, u, vel=vel, box=L_BOX)
    return f


def flags(scheme, eps):
    return SCHEMES[scheme] + ("BOX_SPATIAL_DIMENSION=1", f"RT_SPEEDOFLIGHT_REDUCTION={eps:g}", f"EOS_GAMMA=({GAMMA})")


def run_pulse(scheme, eps, case, moving, courant=None, n_ranks=1, frozen=False):
    """courant: run with DEVELOPER_MODE so that CourantFac is read (the code fixes it at 0.4 otherwise)"""
    c = CASES[case]
    ov = {"TimeMax": T_END, "MaxSizeTimestep": T_END, "BoxSize": L_BOX, "TimeBetSnapshot": T_END, "CourantFac": courant or 0.4,
          "DesNumNgb": 4, "MaxNumNgbDeviation": 0.05, "LTE_Kappa_Abs_cgs": c["kappa"], "LTE_MeanMolecularWeight": MU}
    name = f"t3_{scheme}_eps{eps:g}_{case}_{'adv' if moving else 'rest'}" + (f"_courant{courant:g}" if courant else "") + ("_frozen" if frozen else "")
    fl = flags(scheme, eps) + (("DEVELOPER_MODE",) if courant else ()) + (("FREEZE_HYDRO_FULL",) if frozen else ())
    return run(name, fl, make_ics(c["n"], c["v0"] if moving else 0.0), ov, n_ranks=n_ranks)


def final_state(out):
    s = read_gas(snapshots(out)[-1])
    x = s["Coordinates"][:, 0]
    T = ref.gas_temperature(s["Density"] * s["InternalEnergy"], s["Density"], MU, GAMMA)
    Tr = (s["PhotonEnergy"] * s["Density"] / s["Masses"] / ref.A_RAD) ** 0.25
    return x, T, Tr, s


def shifted_difference(x_a, T_a, x_b, T_b, shift):
    """L1 of T_a (moved back by shift) - T_b over the pulse, normalised by the pulse integral of T_b - T0"""
    xa = np.mod(x_a - shift, L_BOX)
    o = np.argsort(xa)
    xa, Ta = xa[o], T_a[o]
    Ta_on_b = np.interp(x_b, np.concatenate([xa - L_BOX, xa, xa + L_BOX]), np.tile(Ta, 3))
    ob = np.argsort(x_b)
    dx = np.gradient(x_b[ob])
    return np.sum(np.abs(Ta_on_b - T_b)[ob] * dx) / np.sum(np.abs(T_b - T0)[ob] * dx), np.max(np.abs(Ta_on_b / T_b - 1))


_ref_cache = {}


def reference_rest(case, eps, n, frozen=False):
    """the Lagrangian FLD (Eddington) reference at rest with n equal-mass zones: final x, T_gas, ledger drift"""
    from lagrange1d import Lagrange1D
    if (case, eps, n, frozen) in _ref_cache:
        return _ref_cache[(case, eps, n, frozen)]
    c = CASES[case]
    xc, m = chain(n)
    xn = np.concatenate([[xc[0] - 0.5 * (xc[1] - xc[0])], 0.5 * (xc[1:] + xc[:-1]), [xc[-1] + 0.5 * (xc[1] - xc[0])]])
    xn[-1] = xn[0] + L_BOX
    T, _ = profiles(xc)
    k = c["kappa"]
    s = Lagrange1D(xn, m / np.diff(xn), ref.K_B * T / ((GAMMA - 1) * MU * ref.M_P), np.zeros(n + 1), ref.A_RAD * T ** 4, GAMMA,
                   MU, lambda r, t: np.full_like(r, k), eps=eps)
    s.frozen = frozen
    L0 = s.ledger()
    s.run(T_END, cfl=0.3 if not frozen else 1e30, dt_max=T_END / 4000)
    _ref_cache[(case, eps, n, frozen)] = (0.5 * (s.x[1:] + s.x[:-1]), s.T(), s.ledger() / L0 - 1)
    return _ref_cache[(case, eps, n, frozen)]


N_CONVERGED = 4096  # reference peak T (static, c_r/c = 0.01): 1.8641e7 (512 zones), 1.8980e7 (1024), 1.9085e7 (2048), 1.9112e7 (4096)


@pytest.mark.parametrize("eps", (0.01, 0.1))
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("scheme", list(SCHEMES))
def test_rt_lte_pulse(scheme, case, eps):
    c = CASES[case]
    tau = c["kappa"] * RHO0 * W
    moving = eps == 0.01 or case == "static"  # the advected dynamic case at 0.1 costs 30 min for what 0.01 already shows
    print(f"\nT3 {scheme} {case} c_r/c={eps:g}: v tau/c_r = {c['v0'] * tau / (eps * ref.C_LIGHT):.3g}")
    out_r = run_pulse(scheme, eps, case, False)
    xr, Tr, Trr, _ = final_state(out_r)
    if moving:
        out_a = run_pulse(scheme, eps, case, True)
        xa, Ta, Tra, _ = final_state(out_a)
        l1, mx = shifted_difference(xa, Ta, xr, Tr, c["v0"] * T_END)
        l1r, mxr = shifted_difference(xa, Tra, xr, Trr, c["v0"] * T_END)
        print(f"  advected vs rest: T_gas L1 {l1:.3e} max {mx:.3e}; T_rad L1 {l1r:.3e} max {mxr:.3e}")
        prune(out_a)
        assert l1 <= TOL_GALILEAN and l1r <= TOL_GALILEAN, f"advected run differs from the run at rest: L1 {l1:.3e}"
    xs, Ts, d_s = reference_rest(case, eps, c["n"])
    xc, Tc, d_c = reference_rest(case, eps, N_CONVERGED)
    x1, T1, _ = reference_rest(case, 1.0, N_CONVERGED)
    l1_s, mx_s = shifted_difference(xr, Tr, xs, Ts, 0.0)
    l1_c, mx_c = shifted_difference(xr, Tr, xc, Tc, 0.0)
    l1_rsla, mx_rsla = shifted_difference(xc, Tc, x1, T1, 0.0)
    led = ledger(out_r)
    print(f"  rest vs reference at the same resolution ({c['n']} zones): T_gas L1 {l1_s:.3e} max {mx_s:.3e}; vs converged "
          f"({N_CONVERGED}): L1 {l1_c:.3e} max {mx_c:.3e}")
    print(f"  peak T_gas {Tr.max():.5e}; reference {Ts.max():.5e} ({c['n']} zones), {Tc.max():.5e} (converged), "
          f"{T1.max():.5e} (converged, c_r = c): reduced-c error of the reference L1 {l1_rsla:.3e} max {mx_rsla:.3e}")
    print(f"  ledger drift (rest) {led[-1, 4] / led[0, 4] - 1:+.3e} (reference {d_s:+.3e}); rows {len(led)}")
    np.savetxt(OUT_ROOT / f"t3_{scheme}_eps{eps:g}_{case}_profiles.txt",
               np.column_stack([np.sort(xr), Tr[np.argsort(xr)], np.interp(np.sort(xr), xs, Ts), np.interp(np.sort(xr), xc, Tc),
                                np.interp(np.sort(xr), x1, T1)]),
               header="x T_gas(rest) T_ref(same zones) T_ref(converged) T_ref(converged, c)")
    prune(out_r)
    drift = abs(led[-1, 4] / led[0, 4] - 1)
    assert l1_s <= TOL_L1_LIVE, f"rest run vs reference at the same resolution: L1 {l1_s:.3e}"
    assert drift <= TOL_LEDGER_LIVE, f"ledger drift {drift:.3e}"


@pytest.mark.parametrize("scheme", list(SCHEMES))
def test_rt_lte_pulse_timestep(scheme):
    """static case at rest, c_r/c = 0.01: own step against a 4x shorter one"""
    out1 = run_pulse(scheme, 0.01, "static", False, courant=0.4)
    x1, T1, _, _ = final_state(out1)
    out4 = run_pulse(scheme, 0.01, "static", False, courant=0.1)  # every step is RT-Courant limited: 4x shorter everywhere
    x4, T4, _, _ = final_state(out4)
    l1, mx = shifted_difference(x1, T1, x4, T4, 0.0)
    print(f"\nT3 {scheme} static c_r/c=0.01 at rest: own step (CourantFac 0.4) against 4x shorter (0.1): T_gas L1 {l1:.3e} max {mx:.3e}")
    prune(out1), prune(out4)
    assert l1 <= TOL_STEP, f"own step against 4x shorter: L1 {l1:.3e}"


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("scheme", list(SCHEMES))
def test_rt_lte_pulse_frozen(scheme, case):
    """the pulse with the gas held fixed (FREEZE_HYDRO_FULL), c_r/c = 0.01, against the reference with fixed gas: the
    transport and exchange alone, without the gas's response"""
    c = CASES[case]
    out = run_pulse(scheme, 0.01, case, False, frozen=True)
    x, T, Trad, _ = final_state(out)
    xs, Ts, d_s = reference_rest(case, 0.01, c["n"], frozen=True)
    l1, mx = shifted_difference(x, T, xs, Ts, 0.0)
    l1r, mxr = shifted_difference(x, Trad, xs, Ts, 0.0)
    led = ledger(out)
    print(f"\nT3 {scheme} {case} frozen gas, c_r/c=0.01: T_gas vs reference (same zones, frozen) L1 {l1:.3e} max {mx:.3e}; "
          f"T_rad L1 {l1r:.3e}; peak {T.max():.5e} (reference {Ts.max():.5e}); ledger drift {led[-1, 4] / led[0, 4] - 1:+.3e} "
          f"(reference {d_s:+.3e})")
    np.savetxt(OUT_ROOT / f"t3_{scheme}_{case}_frozen_profiles.txt", np.column_stack([np.sort(x), T[np.argsort(x)], np.interp(np.sort(x), xs, Ts)]),
               header="x T_gas T_ref(frozen, same zones)")
    prune(out)
    assert abs(led[-1, 4] / led[0, 4] - 1) <= TOL_LEDGER_FROZEN
    assert l1 <= TOL_L1_FROZEN, f"frozen pulse vs frozen reference: L1 {l1:.3e}"


TUBE_N_LONG, TUBE_EPS = 8, 0.01  # 8 stacked 16^3 glasses: 128 cells along x (8 cm), 16 x 16 across


def tube_ics(path):
    """the static pulse on a periodic glass tube: 16^3 glasses stacked along x, x mapped through the inverse mass
    coordinate so that the equal-mass cells follow rho(x); 16 cells across, of the same mean size (8 cm) as along x"""
    from make_rt_lte_ics import glass_tube
    from rt_lte_common import TEST_DIR
    g = glass_tube(16, TUBE_N_LONG, str(TEST_DIR))  # [0, n_long) x [0, 1)^2
    xf = np.linspace(0, L_BOX, 200001)
    _, rho = profiles(xf)
    mcum = np.concatenate([[0], np.cumsum(0.5 * (rho[1:] + rho[:-1]) * np.diff(xf))])
    dx = L_BOX / (16 * TUBE_N_LONG)
    pos = np.zeros_like(g)
    pos[:, 0] = np.interp(g[:, 0] / TUBE_N_LONG * mcum[-1], mcum, xf)
    pos[:, 1:] = g[:, 1:] * 16 * dx
    area = (16 * dx) ** 2
    m = mcum[-1] * area / len(g)
    T, _ = profiles(pos[:, 0])
    write_ics(path, pos, m, ref.K_B * T / ((GAMMA - 1) * MU * ref.M_P), box=L_BOX)


@pytest.mark.parametrize("scheme", list(SCHEMES))
def test_rt_lte_pulse_glass_tube(scheme):
    """the quasi-1D glass tube against the 1D chain at the same resolution along x (128 cells), static case at rest,
    c_r/c = 0.01: the tube's profile averaged over the cross-section in bins of the chain's cells"""
    c = CASES["static"]
    ov = {"TimeMax": T_END, "MaxSizeTimestep": T_END, "BoxSize": L_BOX, "TimeBetSnapshot": T_END,
          "LTE_Kappa_Abs_cgs": c["kappa"], "LTE_MeanMolecularWeight": MU}
    dx = L_BOX / (16 * TUBE_N_LONG)
    tube_flags = SCHEMES[scheme] + ("BOX_LONG_Y=" + repr(16 * dx / L_BOX), "BOX_LONG_Z=" + repr(16 * dx / L_BOX),
                                    f"RT_SPEEDOFLIGHT_REDUCTION={TUBE_EPS:g}", f"EOS_GAMMA=({GAMMA})")
    out_t = run(f"t3_tube_glass_{scheme}", tube_flags, tube_ics, ov)
    ov1 = dict(ov, DesNumNgb=4, MaxNumNgbDeviation=0.05)
    out_c = run(f"t3_tube_chain_{scheme}", flags(scheme, TUBE_EPS), make_ics(16 * TUBE_N_LONG, 0.0), ov1, n_ranks=1)
    xt, Tt, Trt, _ = final_state(out_t)
    xc, Tc, Trc, _ = final_state(out_c)
    o = np.argsort(xc)
    edges = np.concatenate([[0], 0.5 * (xc[o][1:] + xc[o][:-1]), [L_BOX]])
    k = np.clip(np.digitize(xt, edges) - 1, 0, len(xc) - 1)
    Tbin = np.bincount(k, Tt, len(xc)) / np.maximum(np.bincount(k, None, len(xc)), 1)
    spread = np.sqrt(np.bincount(k, (Tt - Tbin[k]) ** 2, len(xc)) / np.maximum(np.bincount(k, None, len(xc)), 1))
    l1, mx = shifted_difference(xc[o], Tbin, xc[o], Tc[o], 0.0)
    print(f"\nT3 {scheme} glass tube vs chain (128 cells along x, c_r/c={TUBE_EPS:g}): binned T_gas L1 {l1:.3e}, max {mx:.3e}; "
          f"cross-section scatter of T_gas, median {np.median(spread / Tbin):.2e} max {np.max(spread / Tbin):.2e}")
    np.savetxt(OUT_ROOT / f"t3_tube_vs_chain_{scheme}.txt", np.column_stack([xc[o], Tc[o], Tbin, spread]), header="x T_chain T_tube_binned T_tube_spread")
    prune(out_t), prune(out_c)
