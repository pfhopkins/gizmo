"""Independent 1D reference for the RT_LTE_GREY tests: Lagrangian (planar) hydrodynamics with grey radiation in flux-limited
diffusion, written in the mode's variables. cgs throughout.

Equations (comoving frame, reduced speed of light c_r = eps c, exactly as the mode: the band moves and exchanges at c_r, the
gas exchanges at c, the band's P:grad v work carries eps, its advection is the Lagrangian motion):
    dx/dt = v,   rho dv/dt = -d(p + q)/dx - lambda dE/dx
    d(E/rho)/dt = -dF/dm - eps P_r d(1/rho)/dt + c_r kappa_a (a T^4 - E)      (m: mass coordinate)
    du/dt = -(p + q) d(1/rho)/dt + c kappa_a (E - a T^4)
    F = -(c_r lambda / (kappa_t rho)) dE/dx,  P_r = E/3 (the Eddington factor the diffusion flux assumes)
lambda = 1/3 (Eddington, as Lowrie & Edwards) or Levermore-Pomraning. The radiation force lambda dE/dx is kappa_t rho F/c_r.

Numerics: staggered leapfrog (velocities on nodes) with von Neumann-Richtmyer artificial viscosity; then, at fixed zones,
backward Euler for diffusion and exchange with the exchange linearised in T and Newton-iterated to convergence (the gas
energy is updated as (c/c_r) times the band's exchange, so E_gas + (c/c_r) E_rad is conserved by the implicit step); the
limiter and the opacities are taken from the start of the step."""

import numpy as np
from scipy.sparse import diags, csr_matrix
from scipy.sparse.linalg import spsolve

from lte_reference import A_RAD, C_LIGHT, K_B, M_P


class Lagrange1D:
    def __init__(self, x_nodes, rho, u, v_nodes, E, gamma, mu, kappa_a, kappa_t=None, eps=1.0, limiter="eddington",
                 bc="periodic", inflow=None, alpha_heat=0.0, q_quad=2.0, q_lin=0.25):
        """x_nodes: N+1 node positions (for periodic, node N is node 0 + L); rho, u, E: N zone values; v_nodes: N+1.
        kappa_a, kappa_t: callables (rho, T) -> cm^2/g. bc: 'periodic' or 'wall-inflow' (left wall, right boundary node
        moving at inflow['v'] with the radiation held at inflow['E'])."""
        self.x = np.array(x_nodes, float)
        self.v = np.array(v_nodes, float)
        self.dm = np.array(rho, float) * np.diff(self.x)
        self.u = np.array(u, float)
        self.er = np.array(E, float) / np.array(rho, float)  # band energy per unit mass
        self.gamma, self.mu, self.eps, self.alpha_heat = gamma, mu, eps, alpha_heat
        self.kappa_a = kappa_a
        self.kappa_t = kappa_t if kappa_t is not None else kappa_a
        self.limiter, self.bc, self.inflow = limiter, bc, inflow
        self.q_quad, self.q_lin = q_quad, q_lin
        self.t = 0.0
        self.c_r = eps * C_LIGHT
        self.theta = mu * M_P * (gamma - 1.0) / K_B  # T = theta u

    # --- state ---
    @property
    def dx(self):
        return np.diff(self.x)

    @property
    def rho(self):
        return self.dm / self.dx

    @property
    def E(self):
        return self.rho * self.er

    def T(self, u=None, rho=None):
        u = self.u if u is None else u
        if self.alpha_heat > 0:
            rho = self.rho if rho is None else rho
            return (np.maximum(rho * u, 0) / self.alpha_heat) ** 0.25
        return self.theta * u

    @property
    def p(self):
        return (self.gamma - 1.0) * self.rho * self.u

    def ledger(self):
        """E_thermal + E_kinetic + (c/c_r) E_rad per unit area"""
        vz = 0.5 * (self.v[1:] + self.v[:-1])
        return np.sum(self.dm * (self.u + 0.5 * vz ** 2 + self.er / self.eps))

    # --- faces ---
    def _neighbours(self, a):
        """values in the zone to the left and right of each interior face (and the periodic one)"""
        if self.bc == "periodic":
            return np.roll(a, 1), a  # face i is between zone i-1 and zone i (face 0 wraps)
        return a[:-1], a[1:]

    def _centres(self):
        xc = 0.5 * (self.x[1:] + self.x[:-1])
        if self.bc == "periodic":
            L = self.x[-1] - self.x[0]
            return xc - np.roll(xc, 1) + np.where(np.arange(len(xc)) == 0, L, 0.0)
        return np.diff(xc)

    def _lambda(self, E, kt_rho):
        if self.limiter == "eddington":
            return np.full(len(self._centres()), 1.0 / 3.0)
        El, Er = self._neighbours(E)
        kl, kr = self._neighbours(kt_rho)
        dxc = self._centres()
        R = np.abs(Er - El) / dxc / (0.5 * (kl + kr) * 0.5 * (El + Er) + 1e-300)
        return (2.0 + R) / (6.0 + 3.0 * R + R * R)

    def _face_D(self, E):
        """c_r lambda / (kappa_t rho) / dx_centre on each face, harmonic mean of the opacity"""
        rho, T = self.rho, self.T()
        kt_rho = self.kappa_t(rho, T) * rho
        lam = self._lambda(E, kt_rho)
        kl, kr = self._neighbours(kt_rho)
        dxl, dxr = self._neighbours(self.dx)
        k_face = (dxl + dxr) / (dxl / kl + dxr / kr)  # optical depth weighted
        return self.c_r * lam / k_face / self._centres(), lam

    # --- hydro ---
    def _q(self):
        dv = np.diff(self.v)
        cs = np.sqrt(self.gamma * (self.gamma - 1.0) * np.maximum(self.u, 0))
        return np.where(dv < 0, self.rho * (self.q_quad * dv * dv - self.q_lin * cs * dv), 0.0)

    def timestep(self, cfl):
        cs = np.sqrt(self.gamma * (self.gamma - 1.0) * np.maximum(self.u, 0) + 4.0 / 9.0 * self.E / self.rho)
        return cfl * np.min(self.dx / (cs + np.abs(np.diff(self.v)) + 1e-300))

    def hydro(self, dt, E):
        ptot = self.p + self._q()
        _, lam = self._face_D(E)
        dmn = np.empty(len(self.x))
        if self.bc == "periodic":
            dmn[:-1] = 0.5 * (self.dm + np.roll(self.dm, 1))
            fl = np.roll(ptot, 1) - ptot - lam * (E - np.roll(E, 1))  # force on node i (between zones i-1, i)
            a = fl / dmn[:-1]
            self.v[:-1] += dt * a
            self.v[-1] = self.v[0]
        else:
            dmn[1:-1] = 0.5 * (self.dm[1:] + self.dm[:-1])
            a = (ptot[:-1] - ptot[1:] - lam * (E[1:] - E[:-1])) / dmn[1:-1]
            self.v[1:-1] += dt * a
            self.v[0] = 0.0
            self.v[-1] = self.inflow["v"]
        dV = dt * np.diff(self.v) / self.dm  # change of specific volume
        q = self._q()
        self.u -= (self.p + q) * dV
        self.er -= self.eps * (E / 3.0) * dV  # band P:grad v work, scaled as in the mode
        self.x += dt * self.v

    # --- radiation ---
    def radiation(self, dt, n_newton=8):
        rho, dx, n = self.rho, self.dx, len(self.dx)
        E0 = self.rho * self.er
        u0 = self.u.copy()
        D, _ = self._face_D(E0)
        T0 = self.T()
        ka = self.kappa_a(rho, T0)
        Tk = T0.copy()
        for _ in range(n_newton):
            # gas: u = u0 + dt c ka (E - B(T)); B linearised about Tk; T = theta u (ideal) or (rho u/alpha)^1/4
            B, dB = A_RAD * Tk ** 4, 4.0 * A_RAD * Tk ** 3
            dTdu = self.theta if self.alpha_heat <= 0 else Tk / (4.0 * np.maximum(self._u_of_T(Tk, rho), 1e-300))
            uk = self._u_of_T(Tk, rho)
            # u - u0 = dt c ka (E - B - dB dTdu (u - uk)) -> u = (u0 + g (E - B + dB dTdu uk)) / (1 + g dB dTdu)
            g = dt * C_LIGHT * ka
            den = 1.0 + g * dB * dTdu
            # B(u(E)) = B + dB dTdu (u(E) - uk) = s0 + s1 E
            s1 = dB * dTdu * g / den
            s0 = B + dB * dTdu * ((u0 + g * (-B + dB * dTdu * uk)) / den - uk)
            # band: (E - E0) dx = dt (F_in - F_out) + dt c_r ka rho dx (s0 + s1 E - E)
            h = dt * self.c_r * ka * rho
            diag = dx * (1.0 + h * (1.0 - s1))
            rhs = dx * (E0 + h * s0)
            A = self._diffusion_matrix(D * dt, diag)
            if self.bc != "periodic" and self.inflow is not None:
                rhs[-1] += dt * D[-1] * self.inflow["E"]  # the held exterior radiation, through the last face's coefficient
            E = spsolve(A, rhs)
            u = (u0 + g * (E - B + dB * dTdu * uk)) / den
            Tn = self.T(u, rho)
            if np.max(np.abs(Tn / Tk - 1)) < 1e-12:
                Tk = Tn
                break
            Tk = Tn
        X = h * (A_RAD * Tk ** 4 - E) * dx  # band exchange gain per area (the linearisation has converged)
        self.er = E / rho
        self.u = u0 - X / (self.eps * self.dm)

    def _u_of_T(self, T, rho):
        if self.alpha_heat > 0:
            return self.alpha_heat * T ** 4 / rho
        return T / self.theta

    def _diffusion_matrix(self, Ddt, diag):
        n = len(diag)
        d = diag.copy()
        if self.bc == "periodic":
            # face i between zones i-1 and i (wrapping)
            Dl, Dr = Ddt, np.roll(Ddt, -1)  # zone i: left face i, right face i+1
            d += Dl + Dr
            rows = np.concatenate([np.arange(n), np.arange(n), np.arange(n)])
            cols = np.concatenate([np.arange(n), (np.arange(n) - 1) % n, (np.arange(n) + 1) % n])
            vals = np.concatenate([d, -Dl, -Dr])
            return csr_matrix((vals, (rows, cols)), shape=(n, n))
        # walls: interior faces only (len n-1); zero flux at the left wall; at the right boundary the radiation is held
        Dint = Ddt
        d[:-1] += Dint
        d[1:] += Dint
        if self.inflow is not None:
            d[-1] += Dint[-1]  # face to the held exterior value, same coefficient as the last interior face
        return diags([d, -Dint, -Dint], [0, -1, 1], format="csr")

    def step(self, dt):
        if not getattr(self, "frozen", False):  # frozen: static gas, radiation and exchange only
            self.hydro(dt, self.E)
        self.radiation(dt)
        self.t += dt

    def run(self, t_end, cfl=0.3, dt_max=np.inf, callback=None):
        while self.t < t_end * (1 - 1e-12):
            dt = min(self.timestep(cfl), dt_max, t_end - self.t)
            self.step(dt)
            if callback is not None:
                callback(self)
        return self
