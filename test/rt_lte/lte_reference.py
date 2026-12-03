"""Reference solutions for the RT_LTE_GREY tests, with the code's constants (declarations/constants.h; sigma_SB as in
radiation/rt_utilities.cc). cgs throughout.

equilibration_0d: the closed-box (0-D) gas-radiation exchange of the mode, per volume,
    de/dt = c kappa_a rho (E - a T^4),   dE/dt = -(c_r/c) c kappa_a rho (E - a T^4),
integrated with scipy's Radau at rtol 1e-12 (validated in validate_equilibration against an independent quadrature of
t(T) and the equilibrium root)."""

import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
from scipy.sparse import identity

C_LIGHT = 2.9979e10
K_B = 1.38066e-16
M_P = 1.6726e-24
SIGMA_SB = 5.670374e-5
A_RAD = 4.0 * SIGMA_SB / C_LIGHT


def gas_temperature(e, rho, mu, gamma, alpha=0.0):
    """gas temperature from the energy density e: ideal gas, or e = alpha T^4"""
    if alpha > 0:
        return (np.maximum(e, 0.0) / alpha) ** 0.25
    return mu * M_P * (gamma - 1.0) * e / (rho * K_B)


def equilibrium(e0, E0, rho, mu, gamma, eps, alpha=0.0):
    """equilibrium (e, E) of a closed cell: e(T) + a T^4/eps = e0 + E0/eps, E = a T^4"""
    W = e0 + E0 / eps
    f = lambda e: e + A_RAD * gas_temperature(e, rho, mu, gamma, alpha) ** 4 / eps - W
    e_eq = brentq(f, 0.0, W, xtol=1e-300, rtol=1e-15, maxiter=500)
    return e_eq, eps * (W - e_eq)


def equilibration_0d(e0, E0, rho, kappa, mu, gamma, eps, t_out, alpha=0.0, rtol=1e-12):
    """gas and radiation energy densities at the times t_out, for arrays of cells (e0, E0, rho broadcast together)"""
    e0, E0, rho = np.broadcast_arrays(np.atleast_1d(np.asarray(e0, float)), np.atleast_1d(np.asarray(E0, float)),
                                      np.atleast_1d(np.asarray(rho, float)))
    W = e0 + E0 / eps
    k = C_LIGHT * kappa * rho

    def rhs(t, y):  # y = ln e
        e = np.exp(y)
        E = eps * (W - e)
        return k * (E - A_RAD * gas_temperature(e, rho, mu, gamma, alpha) ** 4) / e

    n = len(e0)
    t_out = np.asarray(t_out, float)
    sol = solve_ivp(rhs, (0.0, t_out.max()), np.log(e0), method="Radau", t_eval=t_out, rtol=rtol, atol=1e-13,
                    jac_sparsity=identity(n, format="csr"), first_step=min(1e-6 / k.max(), 1e-6 * t_out.max()))
    if not sol.success:
        raise RuntimeError(sol.message)
    e = np.exp(sol.y)  # (n, len(t_out))
    return e, eps * (W[:, None] - e)


def time_to_reach(e1, e0, E0, rho, kappa, mu, gamma, eps, alpha=0.0):
    """independent check: the time for one cell to go from e0 to e1, by quadrature of dt = de / (de/dt)"""
    W = e0 + E0 / eps
    g = lambda e: C_LIGHT * kappa * rho * (eps * (W - e) - A_RAD * gas_temperature(e, rho, mu, gamma, alpha) ** 4)
    lo, hi = sorted((np.log(e0), np.log(e1)))
    val, _ = quad(lambda y: np.exp(y) / abs(g(np.exp(y))), lo, hi, epsabs=0, epsrel=1e-12, limit=500)
    return val


def validate_equilibration(e0, E0, rho, kappa, mu, gamma, eps, t_out):
    """max relative difference between the Radau solution's times and the quadrature's, and the final state against the
    equilibrium root"""
    t_out = np.append(t_out, 1e3 * np.max(t_out))  # long after: the equilibrium
    e, E = equilibration_0d(e0, E0, rho, kappa, mu, gamma, eps, t_out)
    e_eq, _ = equilibrium(e0, E0, rho, mu, gamma, eps)
    worst = 0.0
    for j, t in enumerate(t_out):
        if abs(e[0, j] - e_eq) > 1e-6 * e_eq:  # quadrature is ill-conditioned at equilibrium
            worst = max(worst, abs(time_to_reach(e[0, j], e0, E0, rho, kappa, mu, gamma, eps) / t - 1))
    return worst, abs(e[0, -1] / e_eq - 1)
