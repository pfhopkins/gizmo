"""Steady radiative shocks in grey nonequilibrium diffusion with Eddington factor 1/3 (Lowrie & Edwards 2008, Shock Waves
18:129), integrated here from the comoving-frame equations to O(v/c), in the shock frame, cgs:
    rho u = m,   m u + p + E/3 = Pi,   m (u^2/2 + gamma p / ((gamma-1) rho)) + G = Phi,
    G = F0 + (4/3) u E                (lab-frame radiative energy flux; F0 the comoving flux)
    dE/dx = -(3 kappa_t rho / c) F0,  dG/dx = (u/3) dE/dx + c kappa_a rho (a T^4 - E).
(E, G) are continuous across the embedded hydrodynamic shock, where u jumps between the two roots of the energy equation
at fixed (E, G). The solution is the trajectory from the upstream equilibrium (supersonic root) that meets the trajectory
from the downstream equilibrium (subsonic root): both leave their equilibria along the unstable eigenvector, and the
crossing point in the (E, G) plane is the shock.

With a reduced speed of light eps = c_r/c in the mode's comoving formulation the band's advection is at the full gas speed
while its diffusion, work and exchange carry eps; divided by eps the band equation is the one above with (4/3) u E replaced
by (1/eps + 1/3) u E in G (the momentum and gas equations are unchanged). A wave travelling at constant speed in the wall
frame obeys the same equations with u the velocity relative to the wave, so for every eps this is the code's equations'
travelling shock (diffusion limit, Eddington factor 1/3); eps = 1 is Lowrie & Edwards' problem.

Defaults: rho0 = 5.69 g/cm^3, T0 = 2.18e6 K, kappa_a = kappa_t = 577 cm^2/g, gamma = 5/3, mu = 1: P0 = a T0^4/(rho0 a0^2)
= 1.0e-4 and c/a0 = 1731, the dimensionless parameters of Lowrie & Edwards' cases (the dimensional set of the QUOKKA
Mach 3 test, He, Wibking & Krumholz 2024)."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from lte_reference import A_RAD, C_LIGHT, K_B, M_P


class LE08:
    def __init__(self, mach, rho0=5.69, T0=2.18e6, kappa=577.0, gamma=5.0 / 3.0, mu=1.0, eps=1.0):
        self.g, self.mu, self.kap, self.eps = gamma, mu, kappa, eps
        self.R = K_B / (mu * M_P)
        self.a0 = np.sqrt(gamma * self.R * T0)
        self.rho0, self.T0, self.u0 = rho0, T0, mach * self.a0
        self.m = rho0 * self.u0
        E0 = A_RAD * T0 ** 4
        self.Pi = self.m * self.u0 + rho0 * self.R * T0 + E0 / 3
        # the enthalpy-like band flux carried with the gas: (1/eps)(u E) from advection + (1/3) u E from the work term
        self.adv = 1.0 / eps + 1.0 / 3.0
        self.Phi = self.m * (0.5 * self.u0 ** 2 + gamma / (gamma - 1) * self.R * T0) + self.adv * self.u0 * E0
        self.E0 = E0
        self.P0 = E0 / (rho0 * self.a0 ** 2)

    # algebra: (E, G) -> u on a branch, T
    def u_of(self, E, G, branch):
        g, m = self.g, self.m
        a = m / 2 - g * m / (g - 1)
        b = g / (g - 1) * (self.Pi - E / 3)
        c = G - self.Phi
        disc = b * b - 4 * a * c
        if disc < 0:
            return np.nan
        r = np.sqrt(disc)
        u1, u2 = (-b + r) / (2 * a), (-b - r) / (2 * a)
        return max(u1, u2) if branch == "super" else min(u1, u2)

    def T_of(self, u, E):
        return u * (self.Pi - E / 3 - self.m * u) / (self.m * self.R)

    def downstream(self):
        """far downstream equilibrium: a T^4 = E, F0 = 0 (G = adv u E). For each u the momentum equation gives T (its
        left side grows with T); the energy equation's other root below u0 is the downstream state"""
        def T_of_u(u):
            return brentq(lambda T: self.m * u + self.m * self.R * T / u + A_RAD * T ** 4 / 3 - self.Pi, 0.0, 1e4 * self.T0,
                          xtol=1e-300, rtol=1e-15)

        def res(u):
            T = T_of_u(u)
            return self.m * (0.5 * u * u + self.g / (self.g - 1) * self.R * T) + self.adv * u * A_RAD * T ** 4 - self.Phi
        us = self.u0 * np.linspace(0.02, 0.98, 481)
        r = np.array([res(u) for u in us])
        j = np.flatnonzero(np.sign(r[1:]) != np.sign(r[:-1]))
        if not len(j):
            raise RuntimeError("no downstream state")
        u1 = brentq(res, us[j[0]], us[j[0] + 1], xtol=1e-300, rtol=1e-15)
        T1 = T_of_u(u1)
        return T1, u1, self.m / u1, A_RAD * T1 ** 4

    def rhs(self, x, y, branch):
        E, G = y
        u = self.u_of(E, G, branch)
        T = self.T_of(u, E)
        rho = self.m / u
        F0 = G - self.adv * u * E
        dE = -3 * self.kap * rho / C_LIGHT * F0
        dG = (u / 3) * dE + C_LIGHT * self.kap * rho * (A_RAD * T ** 4 - E)
        return [dE, dG]

    def _eig(self, E, G, branch):
        h = 1e-7
        J = np.zeros((2, 2))
        for k in range(2):
            d = np.zeros(2)
            d[k] = h * (abs([E, G][k]) + 1e-300)
            fp = np.array(self.rhs(0, [E + d[0], G + d[1]], branch))
            fm = np.array(self.rhs(0, [E - d[0], G - d[1]], branch))
            J[:, k] = (fp - fm) / (2 * d[k])
        return np.linalg.eig(J)

    def solve(self, delta=1e-9, x_span=1.0):
        """returns the profile (x, rho, u, T, theta) with the hydro shock at x = 0"""
        T1, u1, rho1, E1 = self.downstream()
        self.T1, self.u1, self.rho1, self.E1 = T1, u1, rho1, E1
        G0, G1 = self.adv * self.u0 * self.E0, self.adv * u1 * E1
        # upstream: leave along the eigenvector with positive eigenvalue (grows toward +x)
        w, V = self._eig(self.E0, G0, "super")
        k = np.argmax(w.real)
        v = V[:, k].real * np.sign(V[0, k].real)
        sc = np.array([self.E0, abs(G0) + self.E0 * self.u0])
        up = solve_ivp(lambda x, y: self.rhs(x, y, "super"), (0, x_span), [self.E0 + delta * sc[0] * v[0] / abs(v[0]) ,
                       G0 + delta * sc[0] * v[1] / abs(v[0])], rtol=1e-10, atol=[1e-14 * E1, 1e-14 * abs(G1) + 1e-300],
                       dense_output=True, events=self._event_end(E1, "super"), max_step=x_span / 2000)
        # downstream: leave along the eigenvector with negative eigenvalue, integrating toward -x
        w, V = self._eig(E1, G1, "sub")
        k = np.argmin(w.real)
        v = V[:, k].real * np.sign(V[0, k].real)
        dn = solve_ivp(lambda x, y: self.rhs(x, y, "sub"), (0, -x_span), [E1 - delta * E1 * v[0] / abs(v[0]),
                       G1 - delta * E1 * v[1] / abs(v[0])], rtol=1e-10, atol=[1e-14 * E1, 1e-14 * abs(G1) + 1e-300],
                       dense_output=True, events=self._event_end(self.E0, "sub"), max_step=x_span / 2000)
        return up, dn

    def _event_end(self, E_stop, branch):
        def ev(x, y):
            u = self.u_of(y[0], y[1], branch)
            return 1.0 if np.isfinite(u) else -1.0
        ev.terminal = True
        return ev

    def profile(self, n=4000, delta=1e-9, x_span=1.0):
        """match the two trajectories: the upstream E range and downstream E range overlap; the shock is where G_up(E) =
        G_down(E). Returns x (shock at 0), rho, u, T, T_rad"""
        up, dn = self.solve(delta, x_span)
        Eu, Gu = up.y
        Ed, Gd = dn.y
        lo, hi = max(Eu.min(), Ed.min()), min(Eu.max(), Ed.max())
        if not lo < hi:
            raise RuntimeError("trajectories do not overlap in E: no embedded shock found")
        Es = np.linspace(lo, hi, 20001)
        ou, od = np.argsort(Eu), np.argsort(Ed)
        dG = np.interp(Es, Eu[ou], Gu[ou]) - np.interp(Es, Ed[od], Gd[od])
        j = np.flatnonzero(np.sign(dG[1:]) != np.sign(dG[:-1]))
        if not len(j):
            raise RuntimeError("no crossing of the two trajectories")
        j = j[0]
        Es_shock = Es[j] - dG[j] * (Es[j + 1] - Es[j]) / (dG[j + 1] - dG[j])
        xu_s = np.interp(Es_shock, Eu[ou], up.t[ou])
        xd_s = np.interp(Es_shock, Ed[od], dn.t[od])
        xs_u = np.linspace(up.t[0], xu_s, n)  # upstream equilibrium -> shock (x increasing)
        xs_d = np.linspace(xd_s, dn.t[0], n)  # shock -> downstream equilibrium
        out = []
        for xs, sol, br, x_shift in ((xs_u, up, "super", xu_s), (xs_d, dn, "sub", xd_s)):
            Y = sol.sol(xs)
            u = np.array([self.u_of(e, g, br) for e, g in Y.T])
            T = self.T_of(u, Y[0])
            out.append((xs - x_shift, self.m / u, u, T, (Y[0] / A_RAD) ** 0.25))
        (xa, ra, ua, Ta, Tra), (xb, rb, ub, Tb, Trb) = out
        x = np.concatenate([xa, xb])  # upstream part x <= 0, downstream part x >= 0
        o = np.argsort(x)
        return x[o], np.concatenate([ra, rb])[o], np.concatenate([ua, ub])[o], np.concatenate([Ta, Tb])[o], np.concatenate([Tra, Trb])[o]
