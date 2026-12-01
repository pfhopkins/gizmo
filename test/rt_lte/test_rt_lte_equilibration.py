"""T1: gas-radiation equilibration in a closed box (0-D), against the exact solution of the mode's equations.

Setup (Turner & Stone 2001; Ni, Deng & Bai 2025, appendix A.1): rho = 1e-7 g/cm^3, kappa_a = 0.4 cm^2/g, mu = 0.6,
gamma = 5/3, radiation energy density 1e12 erg/cm^3, gas energy density 1e10 ("hot": T_gas = 4.8e8 K against
T_rad = 3.4e6 K) or 1e2 ("cold": T_gas = 4.8 K). Static gas (FREEZE_HYDRO), periodic 16^3 glass in a 1e6 cm box, so the
RT Courant step (2e-6 s at c) is far above the step set by MaxSizeTimestep: the transport does nothing and every cell is a
closed box. Two phases: to 1e-10 s and to 1e-7 s, each in 2^10 steps (own) and in 2^12 (4x shorter), outputs at t = 0
and t_max 2^-k, k = 10..0.

Exact solution (lte_reference.equilibration_0d): de/dt = c kappa rho (E - a T^4), dE/dt = -(c_r/c) c kappa rho (E - a T^4),
per cell at its own density (the glass densities spread by ~1e-4; the solution is computed at five densities spanning them
and interpolated, an error far below the tolerances). Its integrator is checked against a quadrature of t(e) (rtol 1e-9)
and its end state against the equilibrium root.

Asserted, for each scheme and c_r/c in (1, 1e-3):
  - every cell's gas energy density against the exact solution at every output (TOL_E);
  - the ledger rt_lte_ledger.txt, E_thermal + E_kinetic + (c/c_r) E_band, constant (TOL_LEDGER);
  - the band total against the exact solution's at every ledger row at an output time (TOL_E_BAND);
  - the 4x shorter step changes no cell's gas energy by more than TOL_DT.
The snapshot's PhotonEnergy is not used: it is written between the drift and the closing half-kick, so it holds the
conserved band energy after the opening half-kick only, while InternalEnergy is the drifted value at the snapshot time (at
t = 0 the band already carries the first half-kick's exchange; the initial band energy is taken from the ICs).
Reported: the equilibrium and its dependence on c_r. In a closed box the equilibrium solves e(T) + a T^4 c/c_r = const, so
it moves with c_r unless one of the two energies dominates the ledger; here the radiation dominates and the final gas
energy differs between c_r = c and 1e-3 c by the amount the exact solutions give."""

import h5py
import numpy as np
import pytest

from rt_lte_common import SCHEMES, ledger, prune, read_gas, run, snapshots, TEST_DIR
from make_rt_lte_ics import glass_unit, write_ics
import lte_reference as ref

RHO, KAPPA, MU, GAMMA, E_RAD = 1e-7, 0.4, 0.6, 5.0 / 3.0, 1e12
CASES = {"hot": 1e10, "cold": 1e2}
PHASES = {"early": 1e-10, "late": 1e-7}
BOX, N_SIDE, N_STEPS = 1e6, 16, 2 ** 10

# Measured: per-cell gas energy <= 2.4e-8 from the exact closed-cell solution. That is
# not the exchange (exact to 1e-12 where nothing else acts) but radiation moving between cells: cells of higher density
# give more energy to the band, and the band's resulting 1e-8 non-uniformity is transported (correlation of the error with
# the density -0.85). Ledger <= 9e-14, band total <= 6e-14, own step against 4x shorter <= 4.2e-8.
TOL_E = {"legacy": 5e-8}  # per-cell gas energy against the exact solution
TOL_LEDGER = 1e-12    # relative ledger drift
TOL_E_BAND = 1e-12    # band total against the exact solution
TOL_DT = 1e-7         # own step against the 4x shorter one



def flags(scheme, eps):
    return SCHEMES[scheme] + (f"RT_SPEEDOFLIGHT_REDUCTION={eps:g}", "FREEZE_HYDRO")


def make_ics(e_gas):
    def f(path):
        pos = glass_unit(N_SIDE, str(TEST_DIR)) * BOX
        m = RHO * BOX ** 3 / len(pos)
        write_ics(path, pos, m, e_gas / RHO, e_rad=E_RAD * m / RHO, box=BOX)
    return f


def run_case(scheme, eps, case, phase, refine):
    t_max = PHASES[phase]
    times = np.concatenate([[0.0], t_max * 2.0 ** -np.arange(10, -1, -1)])
    n = N_STEPS * refine
    out = run(f"t1_{scheme}_eps{eps:g}_{case}_{phase}_x{refine}", flags(scheme, eps), make_ics(CASES[case]),
              {"TimeMax": t_max, "MaxSizeTimestep": t_max / n * 1.0001, "BoxSize": BOX, "LTE_Kappa_Abs_cgs": KAPPA,
               "LTE_MeanMolecularWeight": MU}, output_times=times)
    return out, times


def initial_band_energy(out):
    """the band energy each cell starts with: the ICs' PhotonEnergy as the code reads it (single precision). The t = 0
    snapshot's PhotonEnergy already has the opening half-kick's exchange"""
    with h5py.File(f"{out}/../ics.hdf5", "r") as f:
        g = f["PartType0"]
        o = np.argsort(g["ParticleIDs"][:])
        return g["PhotonEnergy"][:].reshape(-1)[o].astype(np.float32).astype(np.float64)


def reference(snap0, E_cell0, eps, times):
    """per-cell exact gas and radiation energy densities, (n_cells, n_times)"""
    rho = snap0["Density"]
    u0, r0 = snap0["InternalEnergy"], E_cell0 / snap0["Masses"]
    assert np.ptp(u0) == 0 and np.ptp(r0) <= 1e-15 * r0.max()  # uniform per mass: the density is the only per-cell parameter
    nodes = np.linspace(rho.min(), rho.max(), 5) if np.ptp(rho) > 0 else np.array([rho[0]])
    e_n, E_n = ref.equilibration_0d(nodes * u0[0], nodes * r0[0], nodes, KAPPA, MU, GAMMA, eps, times)
    if len(nodes) == 1:
        return np.repeat(e_n, len(rho), 0), np.repeat(E_n, len(rho), 0)
    x = (rho - nodes.mean()) / np.ptp(nodes)
    xn = (nodes - nodes.mean()) / np.ptp(nodes)
    e = np.array([np.polyval(np.polyfit(xn, e_n[:, j], 4), x) for j in range(len(times))]).T
    E = np.array([np.polyval(np.polyfit(xn, E_n[:, j], 4), x) for j in range(len(times))]).T
    return e, E


def check_run(out, times, eps, label, scheme):
    snaps = snapshots(out)
    assert len(snaps) == len(times), f"{len(snaps)} snapshots for {len(times)} output times"
    s0 = read_gas(snaps[0])
    e_ref, E_ref = reference(s0, initial_band_energy(out), eps, times)
    err_e = np.zeros(len(times))
    e_run = []
    for j, fn in enumerate(snaps):
        s = read_gas(fn)
        assert abs(s["time"] - times[j]) <= 1e-12 * times[-1]
        e = s["Density"] * s["InternalEnergy"]
        e_run.append(e)
        err_e[j] = np.max(np.abs(e / e_ref[:, j] - 1))
    L = ledger(out)
    drift = np.max(np.abs(L[:, 4] / L[0, 4] - 1))
    vol = s0["Masses"] / s0["Density"]
    band_err = 0.0
    for j, t in enumerate(times):
        row = np.flatnonzero(np.abs(L[:, 0] - t) <= 1e-9 * times[-1])
        if len(row):
            band_err = max(band_err, abs(L[row[0], 3] / np.sum(E_ref[:, j] * vol) - 1))
    e_eq, _ = ref.equilibrium(np.median(e_ref[:, 0]), np.median(E_ref[:, 0]), np.median(s0["Density"]), MU, GAMMA, eps)
    print(f"  {label}: max |e/e_exact - 1| per output {np.array2string(err_e, precision=2)}; ledger drift {drift:.2e} "
          f"over {len(L)} rows; band total vs exact {band_err:.2e}; final median e {np.median(e_run[-1]):.8e} "
          f"(equilibrium {e_eq:.8e})")
    assert drift <= TOL_LEDGER, f"{label}: ledger drift {drift:.3e}"
    assert band_err <= TOL_E_BAND, f"{label}: band total {band_err:.3e} from the exact solution"
    assert np.max(err_e) <= TOL_E[scheme], f"{label}: gas energy {np.max(err_e):.3e} from the exact solution"
    return np.array(e_run)


@pytest.mark.parametrize("phase", list(PHASES))
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("eps", (1.0, 1e-3))
@pytest.mark.parametrize("scheme", list(SCHEMES))
def test_rt_lte_equilibration(scheme, eps, case, phase):
    print(f"\nT1 {scheme} c_r/c={eps:g} {case} gas, to {PHASES[phase]:g} s")
    out1, times = run_case(scheme, eps, case, phase, 1)
    e1 = check_run(out1, times, eps, "own step", scheme)
    out4, _ = run_case(scheme, eps, case, phase, 4)
    e4 = check_run(out4, times, eps, "4x shorter step", scheme)
    d = np.max(np.abs(e1 / e4 - 1))
    print(f"  own step against 4x shorter: max |e1/e4 - 1| = {d:.2e}")
    prune(out1), prune(out4)
    assert d <= TOL_DT, f"own step against 4x shorter: {d:.3e}"


def test_rt_lte_equilibration_reference():
    """the reference integrator against a quadrature of t(e), and its end state against the equilibrium root"""
    times = 1e-7 * 2.0 ** -np.arange(10, -1, -1)
    for e_gas in CASES.values():
        for eps in (1.0, 1e-3):
            w, f = ref.validate_equilibration(e_gas, E_RAD, RHO, KAPPA, MU, GAMMA, eps, times)
            print(f"  e_gas={e_gas:g} c_r/c={eps:g}: time error {w:.2e}, end state vs equilibrium {f:.2e}")
            assert w < 1e-9 and f < 1e-9
