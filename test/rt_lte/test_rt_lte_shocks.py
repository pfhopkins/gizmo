"""T2: radiative shocks on a 1D chain of equal-mass cells (BOX_SPATIAL_DIMENSION=1).

Geometry: a periodic chain of length 2L with the gas of the left half moving at +v_in and of the right half at -v_in. The
two streams meet at x = L, which by symmetry is a reflecting wall, and drive two shocks outward; the right one is analysed.
At the periodic seam the flow diverges; its rarefaction does not reach the precursors by t_end (the gas just ahead of each
precursor stays at the upstream temperature).

(a) Lowrie & Edwards (2008) non-equilibrium-diffusion shocks: rho0 = 5.69 g/cm^3, T0 = 2.18e6 K, kappa_a = kappa_t =
577 cm^2/g, gamma = 5/3, mu = 1 (P0 = 1e-4, c/a0 = 1731); Mach 2 (L = 0.06 cm, 500 cells per half) and Mach 5 (L = 0.12 cm,
1000 cells), t_end = 1e-9 s, and Mach 2 at 4x the resolution (M2hr: L = 0.03 cm, 1000 cells, t_end = 4e-10 s); c_r/c from
0.01 to 0.1 (LE08_RUNS). Reference: le08_reference.LE08 at the run's c_r (the code's equations' travelling shock in the
diffusion limit, Eddington factor 1/3); the reference at c is printed (the reduced-speed-of-light error). Asserted against
the reference at the run's c_r: the far-downstream T and rho, the shock position against the travelling-wave speed x t,
and the L1 of the precursor's T_rad excess (per scheme and case, TOL_PRECURSOR).
(b) Ensman (1994) sub- and supercritical shocks as run by Ni, Deng & Bai (2025, appendix A.4) and Commercon et al.
(2011): rho = 7.78e-10 g/cm^3, T = 10 K in LTE, mu = 1, gamma = 7/5, kappa rho = 3.1e-10 /cm at every density (kappa ~
1/rho), L = 7e10 cm with 256 cells per half, v_in = 6 km/s to t = 3.8e4 s (c_r/c = 1e-3, and 1e-2) and 20 km/s to
t = 7.5e3 s (c_r/c = 0.1). Compared with the 1D Lagrangian reference (lagrange1d.py, Levermore-Pomraning flux-limited
diffusion) at the same zones, converged, and at c, and printed against the subcritical analytic estimates (T2 = 865,
T- = 315, T+ = 1075 K)."""

import numpy as np
import pytest

from rt_lte_common import SCHEMES, ledger, prune, read_gas, run, snapshots, OUT_ROOT
from make_rt_lte_ics import write_ics
import lte_reference as ref

# dx0 = 1.2e-4 cm (0.4 upstream mean free paths); "M2hr": dx0 = 3e-5 cm, over a shorter domain and time
LE08_CASES = {"M2": dict(mach=2.0, L=0.06, n_half=500, t_end=1e-9), "M5": dict(mach=5.0, L=0.12, n_half=1000, t_end=1e-9),
              "M2hr": dict(mach=2.0, L=0.03, n_half=1000, t_end=4e-10)}
LE08_RUNS = [("M2", 0.01), ("M2", 0.03), ("M2", 0.1), ("M5", 0.01), ("M5", 0.03), ("M2hr", 0.01)]
# Tolerances from the measured values, against the reference at the run's c_r:
TOL_T1, TOL_RHO1, TOL_SHOCK = 2e-3, 5e-3, 1.5e-2   # measured <= 9.2e-4, 2.1e-3, 9.1e-3
TOL_PRECURSOR = {("legacy", "M2"): 0.7, ("legacy", "M5"): 0.4}  # L1 of the precursor's T_rad excess; measured legacy 0.51-0.58
TOL_PRECURSOR_DEFAULT = 0.2                                      # (M2), 0.23-0.28 (M5), 0.12 (M2hr)
ENSMAN = {"sub": dict(v=6e5, t_end=3.8e4), "super": dict(v=2e6, t_end=7.5e3)}
ENSMAN_RUNS = [("sub", 1e-3), ("sub", 1e-2), ("super", 0.1)]  # Ni et al.'s c_r, and x10 where affordable
ENS_RHO, ENS_T, ENS_KRHO, ENS_L, ENS_N_HALF = 7.78e-10, 10.0, 3.1e-10, 7e10, 256


def two_streams(path, L, n_half, rho, T, v_in, gamma, mu):
    n = 2 * n_half
    dx = 2 * L / n
    x = (np.arange(n) + 0.5) * dx
    pos = np.zeros((n, 3))
    pos[:, 0] = x
    vel = np.zeros((n, 3))
    vel[:, 0] = np.where(x < L, v_in, -v_in)
    write_ics(path, pos, rho * dx, ref.K_B * T / ((gamma - 1) * mu * ref.M_P), vel=vel, box=2 * L)


def flags(scheme, eps, gamma):
    return SCHEMES[scheme] + ("BOX_SPATIAL_DIMENSION=1", f"RT_SPEEDOFLIGHT_REDUCTION={eps:g}", f"EOS_GAMMA=({gamma})")


def profile_right_half(out, L, mu, gamma):
    """the right-going shock: cells with x > L, as functions of x - L (distance from the wall), sorted"""
    s = read_gas(snapshots(out)[-1])
    x = s["Coordinates"][:, 0] - L
    k = x > 0
    o = np.argsort(x[k])
    rho = s["Density"][k][o]
    T = ref.gas_temperature(rho * s["InternalEnergy"][k][o], rho, mu, gamma)
    Tr = (s["PhotonEnergy"][k][o] * rho / s["Masses"][k][o] / ref.A_RAD) ** 0.25
    return x[k][o], rho, T, Tr, s["Velocities"][k, 0][o]


def shock_position(x, rho, rho_mid):
    """first crossing of rho_mid going outward from the wall"""
    j = np.flatnonzero((rho[:-1] >= rho_mid) & (rho[1:] < rho_mid))
    j = j[-1] if len(j) else np.argmax(np.abs(np.diff(rho)))
    return x[j] + (rho[j] - rho_mid) * (x[j + 1] - x[j]) / (rho[j] - rho[j + 1])


@pytest.mark.parametrize("case,eps", LE08_RUNS)
@pytest.mark.parametrize("scheme", list(SCHEMES))
def test_rt_lte_shock_le08(scheme, case, eps):
    from le08_reference import LE08
    c = LE08_CASES[case]
    R = LE08(c["mach"], eps=eps)
    T1, u1, rho1, _ = R.downstream()
    v_in = R.u0 - u1
    out = run(f"t2a_{scheme}_{case}_eps{eps:g}", flags(scheme, eps, R.g),
              lambda p: two_streams(p, c["L"], c["n_half"], R.rho0, R.T0, v_in, R.g, R.mu),
              {"TimeMax": c["t_end"], "MaxSizeTimestep": c["t_end"], "BoxSize": 2 * c["L"], "TimeBetSnapshot": c["t_end"],
               "DesNumNgb": 4, "MaxNumNgbDeviation": 0.05, "LTE_Kappa_Abs_cgs": R.kap, "LTE_MeanMolecularWeight": R.mu},
              n_ranks=1)
    x, rho, T, Tr, v = profile_right_half(out, c["L"], R.mu, R.g)
    xs = shock_position(x, rho, 0.5 * (R.rho0 + rho1))
    xp, rhop, up, Tp, Trp = R.profile(x_span=0.05)
    xo = xs - x  # relative to the shock, flow toward +x as in the reference: downstream at xo > 0
    down = (xo > 3e-4) & (xo < 0.5 * xs)
    pre = (xo < -1e-4) & (xo > xp.min())
    T1_code, rho1_code = np.median(T[down]), np.median(rho[down])
    o = np.argsort(xo)
    Tr_shock_code = np.interp(0.0, xo[o], Tr[o])
    Tr_shock_ref = np.interp(0.0, xp, Trp)
    pre_Tr = np.max(np.abs(Tr[pre] / np.interp(xo[pre], xp, Trp) - 1)) if pre.any() else np.nan
    pre_T = np.max(np.abs(T[pre] / np.interp(xo[pre], xp, Tp) - 1)) if pre.any() else np.nan
    # precursor extent: distance ahead of the shock where T_rad first exceeds T0 (1 + 1e-2)
    ahead = xo < 0
    xf_code = -np.min(xo[ahead & (Tr > 1.01 * R.T0)]) if np.any(ahead & (Tr > 1.01 * R.T0)) else 0.0
    xf_ref = -np.min(xp[(xp < 0) & (Trp > 1.01 * R.T0)])
    Rc = LE08(c["mach"], eps=1.0)
    Rc.downstream()
    xc, _, _, Tc, Trc = Rc.profile(x_span=0.05)
    xf_c = -np.min(xc[(xc < 0) & (Trc > 1.01 * Rc.T0)])
    print(f"\nT2a {scheme} {case} c_r/c={eps:g}: shock at {xs:.4e} cm (travelling-wave speed x t = {u1 * c['t_end']:.4e})")
    print(f"  far downstream T1/T0 {T1_code / R.T0:.5f} (reference at this c_r {T1 / R.T0:.5f}, at c {Rc.T1 / Rc.T0:.5f}), "
          f"rho1/rho0 {rho1_code / R.rho0:.5f} ({rho1 / R.rho0:.5f}, {Rc.rho1 / Rc.rho0:.5f})")
    print(f"  T_rad at the shock /T0 {Tr_shock_code / R.T0:.5f} ({Tr_shock_ref / R.T0:.5f}, {np.interp(0.0, xc, Trc) / Rc.T0:.5f}); "
          f"precursor length (T_rad > 1.01 T0) {xf_code:.3e} cm ({xf_ref:.3e}, {xf_c:.3e}); precursor max |T_rad/ref - 1| "
          f"{pre_Tr:.3e}, |T_gas/ref - 1| {pre_T:.3e}; T_max/T0 {T.max() / R.T0:.4f} (reference {Tp.max() / R.T0:.4f}); "
          f"T just ahead of the precursor /T0 {np.median(T[(xo < -xf_ref) & (xo > -xf_ref - 2e-3)]) / R.T0:.4f}")
    np.savetxt(OUT_ROOT / f"t2a_{scheme}_{case}_eps{eps:g}_profile.txt", np.column_stack([xo, rho, T, Tr]),
               header="x_rel_shock(flow toward +x) rho T_gas T_rad")
    np.savetxt(OUT_ROOT / f"t2a_ref_{case}_eps{eps:g}.txt", np.column_stack([xp, rhop, Tp, Trp]), header="x rho T_gas T_rad")
    prune(out)
    l1 = precursor_l1(xo, Tr, xp, Trp, R.T0)
    print(f"  precursor L1 of the T_rad excess {l1:.3f}")
    assert abs(T1_code / T1 - 1) <= TOL_T1 and abs(rho1_code / rho1 - 1) <= TOL_RHO1, "far-downstream state"
    assert abs(xs / (u1 * c["t_end"]) - 1) <= TOL_SHOCK, f"shock position {xs:.4e}"
    assert l1 <= TOL_PRECURSOR.get((scheme, case), TOL_PRECURSOR_DEFAULT), f"precursor L1 {l1:.3f}"


def precursor_l1(xo, Tr, xp, Trp, T0):
    """L1 of the T_rad excess over T0 between the reference's precursor front (T_rad > 1.01 T0) and two cells ahead of the
    shock, normalised by the reference's excess"""
    o = np.argsort(xo)
    xo, Tr = xo[o], Tr[o]
    front = -np.min(xp[(xp < 0) & (Trp > 1.01 * T0)])
    dx = np.median(np.abs(np.diff(xo[xo < 0][-20:])))
    k = (xo > -front) & (xo < -2 * dx)
    w = np.gradient(xo)[k]
    ref = np.interp(xo[k], xp, Trp)
    return np.sum(np.abs(Tr[k] - ref) * w) / np.sum((ref - T0) * w)


def lagrange_ensman(case, eps, n=4096):
    from lagrange1d import Lagrange1D
    c = ENSMAN[case]
    g, mu = 1.4, 1.0
    L = ENS_L
    xn = np.linspace(0, L, n + 1)
    k = lambda r, T: ENS_KRHO / r
    s = Lagrange1D(xn, np.full(n, ENS_RHO), np.full(n, ref.K_B * ENS_T / ((g - 1) * mu * ref.M_P)), np.full(n + 1, -c["v"]),
                   np.full(n, ref.A_RAD * ENS_T ** 4), g, mu, k, eps=eps, limiter="lp", bc="wall",
                   inflow={"v": -c["v"], "E": ref.A_RAD * ENS_T ** 4})
    s.v[0] = 0.0
    s.run(c["t_end"], cfl=0.3)
    xc = 0.5 * (s.x[1:] + s.x[:-1])
    return xc, s.rho, s.T(), (s.E / ref.A_RAD) ** 0.25


def ensman_numbers(x, rho, T, Tr):
    """shock: outermost crossing of rho = 2 rho0; T-: largest gas T ahead of it (rho < 1.1 rho0); T+: largest gas T of the
    shocked gas within 0.3 x_s of the shock; T2: median gas T of the shocked gas at 0.3-0.6 x_s (definitions that do not
    depend on how many cells the shock is smeared over)"""
    o = np.argsort(x)
    x, rho, T, Tr = x[o], rho[o], T[o], Tr[o]
    k = np.flatnonzero((rho[:-1] >= 2 * ENS_RHO) & (rho[1:] < 2 * ENS_RHO))[-1]
    xs = x[k] + (rho[k] - 2 * ENS_RHO) * (x[k + 1] - x[k]) / (rho[k] - rho[k + 1])
    ahead = (x > xs) & (rho < 1.1 * ENS_RHO)
    behind = (x < xs) & (rho > 1.1 * ENS_RHO) & (x > 0.7 * xs)
    mid = (x > 0.3 * xs) & (x < 0.6 * xs)
    return xs, np.median(T[mid]), T[ahead].max(), T[behind].max()


_ens_cache = {}


def ensman_ref(case, eps, n):
    if (case, eps, n) not in _ens_cache:
        _ens_cache[(case, eps, n)] = ensman_numbers(*lagrange_ensman(case, eps, n))
    return _ens_cache[(case, eps, n)]


@pytest.mark.parametrize("case,eps", ENSMAN_RUNS)
@pytest.mark.parametrize("scheme", list(SCHEMES))
def test_rt_lte_shock_ensman(scheme, case, eps):
    c = ENSMAN[case]
    out = run(f"t2b_{scheme}_{case}_eps{eps:g}", flags(scheme, eps, 1.4),
              lambda p: two_streams(p, ENS_L, ENS_N_HALF, ENS_RHO, ENS_T, c["v"], 1.4, 1.0),
              {"TimeMax": c["t_end"], "MaxSizeTimestep": c["t_end"], "BoxSize": 2 * ENS_L, "TimeBetSnapshot": c["t_end"],
               "DesNumNgb": 4, "MaxNumNgbDeviation": 0.05, "LTE_Kappa_Abs_cgs": ENS_KRHO / ENS_RHO,
               "LTE_Kappa_Abs_RhoExponent": -1, "LTE_Kappa_Rho0_cgs": ENS_RHO, "LTE_MeanMolecularWeight": 1.0}, n_ranks=1)
    x, rho, T, Tr, v = profile_right_half(out, ENS_L, 1.0, 1.4)
    num = ensman_numbers(x, rho, T, Tr)
    r_same, r_conv, r_c = ensman_ref(case, eps, ENS_N_HALF), ensman_ref(case, eps, 4096), ensman_ref(case, 1.0, 4096)
    f = lambda r: f"shock {r[0]:.4e} cm, T2 {r[1]:.1f} K, T- {r[2]:.1f} K, T+ {r[3]:.1f} K"
    print(f"\nT2b {scheme} {case} c_r/c={eps:g} ({ENS_N_HALF} cells from wall to inflow): {f(num)}")
    print(f"  reference same zones: {f(r_same)}; converged (4096): {f(r_conv)}; converged at c: {f(r_c)}")
    print(f"  upstream far T {np.median(T[x > 0.8 * ENS_L - c['v'] * c['t_end']]):.2f} K; analytic (subcritical): T2 865, T- 315, T+ 1075 K")
    np.savetxt(OUT_ROOT / f"t2b_{scheme}_{case}_eps{eps:g}_profile.txt", np.column_stack([x, rho, T, Tr, v]), header="x rho T_gas T_rad v")
    prune(out)
