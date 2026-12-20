/* ============================================================================
 * GIZMO-ML Epoch 3: Idealized N-Body Deep-Hierarchy Super-Stepping Adapter
 * (`ML_SUPERSTEP`) built natively on Engine 1 (`ml_engine`) + Engine 2
 * (`ml_deploy_engine`), with zero `particle_data` bytes.
 *
 * Modes (`MLSuperstepMode`):
 *   0 = Native GIZMO (off)
 *   1 = Engine 1 + Engine 2 3D Neural Super-Stepper (Phase 3.2)
 *   2 = Classical 3D KDK Control (`ss_classical_field` via Engine 2)
 *   3 = Classical Fast Map Control (Exact 3D Kepler on Rung 1a / 1D Monopole Quadrature on Rung 1b)
 * ============================================================================ */

#include <Kokkos_Core.hpp>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <algorithm>
#include <chrono>
#include <memory>
#include <vector>

#ifndef GIZMO_ML_STANDALONE_TEST
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../core/timestep_functions.h"
#include "../mesh/kernel.h"
#include "../mesh/gpu_neighbor_list.h"
#include "../system/gpu_particles_arena.h"
#endif

#include "ml_superstep.h"

int g_ml_superstep_mode_param     = 0;
int g_ml_superstep_max_jump_param = ML_SS_MAX_JUMP_DEF;

/* ============================================================================
 * Device-Callable Natural Cubic Spline Evaluation, Exact 3D Kepler Propagator,
 * Shared Fixed-Potential Evaluators, & 1D Monopole Gauss-Chebyshev Quadrature
 * ============================================================================ */

KOKKOS_INLINE_FUNCTION
static void ml_ss_spline_eval_dev(const MlSsMonopoleSpline &sp, double r,
                                  double &phi_out, double &dphi_dr_out, double &d2phi_dr2_out)
{
    if(!sp.valid || !(r >= 0.0)) {
        phi_out = dphi_dr_out = d2phi_dr2_out = 0.0;
        return;
    }
    if(r < sp.r_min) {
        phi_out       = sp.core_phi0 + 0.5 * sp.core_c0 * r * r;
        dphi_dr_out   = sp.core_c0 * r;
        d2phi_dr2_out = sp.core_c0;
        return;
    }
    constexpr int K = ML_SS_SPLINE_KNOTS;
    const double r_clamped = (r > sp.r_max) ? sp.r_max : r;
    const double u = log(r_clamped);
    double pos = (u - sp.u_min) / sp.du;
    int k = (int)floor(pos);
    if(k < 0) {k = 0;}
    if(k >= K - 1) {k = K - 2;}

    const double h  = sp.du;
    const double uk = sp.u_min + (double)k * h;
    const double a  = (uk + h - u) / h;
    const double b  = (u - uk) / h;
    const double h2_6 = (h * h) / 6.0;

    const double s0 = a * sp.y[k] + b * sp.y[k + 1]
                    + ((a * a * a - a) * sp.m[k] + (b * b * b - b) * sp.m[k + 1]) * h2_6;
    const double s1 = (sp.y[k + 1] - sp.y[k]) / h
                    + (-(3.0 * a * a - 1.0) * sp.m[k] + (3.0 * b * b - 1.0) * sp.m[k + 1]) * (h / 6.0);
    const double s2 = a * sp.m[k] + b * sp.m[k + 1];

    const double inv_r = 1.0 / r;
    if(r <= sp.r_max) {
        phi_out       = s0;
        dphi_dr_out   = s1 * inv_r;
        d2phi_dr2_out = (s2 - s1) * inv_r * inv_r;
    } else {
        const double du_ext = log(r) - sp.u_max;
        phi_out       = s0 + s1 * du_ext;
        dphi_dr_out   = s1 * inv_r;
        d2phi_dr2_out = -s1 * inv_r * inv_r;
    }
}

KOKKOS_INLINE_FUNCTION
static bool ml_ss_kepler_propagate_3d_dev(double gm, const double r0[3], const double v0[3], double dt,
                                          double r1[3], double v1[3])
{
    if(!(gm > 0.0) || !isfinite(dt)) {return false;}
    const double r0_norm = sqrt(r0[0]*r0[0] + r0[1]*r0[1] + r0[2]*r0[2]);
    const double v0_sq   = v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2];
    if(!(r0_norm > 1.0e-30) || !isfinite(v0_sq)) {return false;}
    if(fabs(dt) == 0.0) {
        for(int d = 0; d < 3; d++) {r1[d] = r0[d]; v1[d] = v0[d];}
        return true;
    }

    const double eps = 0.5 * v0_sq - gm / r0_norm;
    if(!(eps < -1.0e-12 * gm / r0_norm)) {return false;}

    const double a      = -0.5 * gm / eps;
    const double n_mean = sqrt(gm / (a * a * a));
    const double rv0    = r0[0]*v0[0] + r0[1]*v0[1] + r0[2]*v0[2];
    const double sigma0 = rv0 / sqrt(gm * a);
    const double c0     = 1.0 - r0_norm / a;

    constexpr double TWO_PI = 6.283185307179586476925286766559;
    constexpr double PI_VAL = 3.1415926535897932384626433832795;
    double dM = fmod(n_mean * dt, TWO_PI);
    if(dM >  PI_VAL) {dM -= TWO_PI;}
    if(dM < -PI_VAL) {dM += TWO_PI;}

    double lo = -TWO_PI, hi = TWO_PI;
    double dE = dM;
    for(int it = 0; it < 32; it++) {
        const double s = sin(dE);
        const double c = cos(dE);
        const double s_half = sin(0.5 * dE);
        const double one_m_c = 2.0 * s_half * s_half;
        const double f  = dE + sigma0 * one_m_c - c0 * s - dM;
        const double fp = 1.0 + sigma0 * s - c0 * c;
        if(f < 0.0) {lo = dE;} else {hi = dE;}
        if(fabs(f) < 1.0e-14) {break;}
        double dE_new = (fp > 1.0e-14) ? (dE - f / fp) : (0.5 * (lo + hi));
        if(!(dE_new > lo && dE_new < hi)) {dE_new = 0.5 * (lo + hi);}
        dE = dE_new;
    }

    const double s_dE    = sin(dE);
    const double s_half  = sin(0.5 * dE);
    const double one_m_c = 2.0 * s_half * s_half;
    const double r1_norm = a * (1.0 + sigma0 * s_dE - c0 * (1.0 - one_m_c));
    if(!(r1_norm > 1.0e-30) || !isfinite(r1_norm)) {return false;}

    const double f_c  = 1.0 - (a / r0_norm) * one_m_c;
    const double g_c  = (sigma0 * one_m_c + (1.0 - c0) * s_dE) / n_mean;
    const double fd_c = -sqrt(gm * a) * s_dE / (r0_norm * r1_norm);
    const double gd_c = 1.0 - (a / r1_norm) * one_m_c;

    for(int d = 0; d < 3; d++) {
        r1[d] = f_c  * r0[d] + g_c  * v0[d];
        v1[d] = fd_c * r0[d] + gd_c * v0[d];
        if(!isfinite(r1[d]) || !isfinite(v1[d])) {return false;}
    }
    return true;
}

/* Shared SSOT fixed-potential evaluator matching analytic_gravity.h bit-for-bit. */
KOKKOS_INLINE_FUNCTION
static void ml_ss_fixed_field_eval_dev(int pot_kind, double x, double y, double z,
                                       double &phi_out, double a_out[3])
{
    const double r2 = x * x + y * y + z * z;
    const double r  = sqrt(r2 > 1.0e-60 ? r2 : 1.0e-60);
    if(pot_kind == 1) {
        /* GRAVITY_ANALYTIC_3D_KEPLER: GM=1, eps=0 */
        constexpr double GM = 1.0;
        const double fac = -GM / (r2 * r);
        phi_out  = -GM / r;
        a_out[0] = fac * x;
        a_out[1] = fac * y;
        a_out[2] = fac * z;
    } else if(pot_kind == 2) {
        /* GRAVITY_ANALYTIC_3D_CUSPQ: softened SMBH + Hernquist cusp + 5% oblate quadrupole */
        constexpr double GM_BH   = 1.0;
        constexpr double EPS_BH2 = 1.0e-6;
        constexpr double GM_H    = 0.5;
        constexpr double A_H     = 0.25;
        constexpr double C_Q     = 0.5 * 0.05 * GM_BH;
        constexpr double R_Q2    = 2.5e-5;

        const double s_bh   = r2 + EPS_BH2;
        const double inv_bh = 1.0 / sqrt(s_bh);
        const double fac_bh = -GM_BH * inv_bh / s_bh;

        const double rh     = r + A_H;
        const double fac_h  = -GM_H / (rh * rh * r);

        const double s_q     = r2 + R_Q2;
        const double inv_sq  = 1.0 / sqrt(s_q);
        const double inv_sq3 = inv_sq / s_q;
        const double inv_sq5 = inv_sq3 / s_q;
        const double q_val   = 2.0 * z * z - x * x - y * y;
        const double fac_rad = fac_bh + fac_h;

        phi_out  = -GM_BH * inv_bh - GM_H / rh + C_Q * inv_sq3 * q_val;
        a_out[0] = fac_rad * x + C_Q * inv_sq5 * (3.0 * q_val * x + 2.0 * s_q * x);
        a_out[1] = fac_rad * y + C_Q * inv_sq5 * (3.0 * q_val * y + 2.0 * s_q * y);
        a_out[2] = fac_rad * z + C_Q * inv_sq5 * (3.0 * q_val * z - 4.0 * s_q * z);
    } else {
        phi_out = a_out[0] = a_out[1] = a_out[2] = 0.0;
    }
}

/* 1D Spherical Monopole O(1) Quadrature Propagator (Mode 3 ablation on non-Keplerian 3D potentials:
 * integrates the exact spherical 1D monopole spline via Gauss-Legendre radial action quadrature,
 * deliberately omitting 3D quadrupole torques!). */
KOKKOS_INLINE_FUNCTION
static bool ml_ss_monopole_1d_quad_propagate_dev(const MlSsMonopoleSpline &sp,
                                                 const double r0[3], const double v0[3], double dt,
                                                 double r1[3], double v1[3])
{
    const double r0n = sqrt(r0[0]*r0[0] + r0[1]*r0[1] + r0[2]*r0[2]);
    if(!(r0n > 1.0e-30) || !sp.valid) {return false;}
    const double Lvec[3] = {
        r0[1]*v0[2] - r0[2]*v0[1],
        r0[2]*v0[0] - r0[0]*v0[2],
        r0[0]*v0[1] - r0[1]*v0[0]
    };
    const double L2 = Lvec[0]*Lvec[0] + Lvec[1]*Lvec[1] + Lvec[2]*Lvec[2];
    const double L  = sqrt(L2);
    if(!(L > 1.0e-20)) {return false;}

    double phi0 = 0.0, dphi0 = 0.0, d2phi0 = 0.0;
    ml_ss_spline_eval_dev(sp, r0n, phi0, dphi0, d2phi0);
    const double vr0 = (r0[0]*v0[0] + r0[1]*v0[1] + r0[2]*v0[2]) / r0n;
    const double E   = 0.5 * (v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2]) + phi0;

    /* Orthonormal orbital-plane basis (e_r0, e_t0, e_L) */
    const double er0[3] = {r0[0]/r0n, r0[1]/r0n, r0[2]/r0n};
    const double eL[3]  = {Lvec[0]/L, Lvec[1]/L, Lvec[2]/L};
    const double et0[3] = {
        eL[1]*er0[2] - eL[2]*er0[1],
        eL[2]*er0[0] - eL[0]*er0[2],
        eL[0]*er0[1] - eL[1]*er0[0]
    };

    /* Find minimum of U_eff(r) = Phi(r) + L^2/(2r^2) via bracketed Newton/golden search on [r_min, r_max] */
    auto ueff = [&](double r) -> double {
        double p = 0, dp = 0, d2p = 0;
        ml_ss_spline_eval_dev(sp, r, p, dp, d2p);
        return p + 0.5 * L2 / (r * r);
    };
    auto dueff = [&](double r) -> double {
        double p = 0, dp = 0, d2p = 0;
        ml_ss_spline_eval_dev(sp, r, p, dp, d2p);
        return dp - L2 / (r * r * r);
    };

    double lo_c = sp.r_min * 0.5, hi_c = sp.r_max;
    for(int it = 0; it < 40; it++) {
        const double mid = sqrt(lo_c * hi_c);
        if(dueff(mid) < 0.0) {lo_c = mid;} else {hi_c = mid;}
    }
    const double rc = sqrt(lo_c * hi_c);
    const double Uc = ueff(rc);
    const double dE_rad = E - Uc;
    if(!(dE_rad > -1.0e-12 * fabs(Uc))) {return false;}

    /* Circular / epicyclic limit: dE_rad very small -> exact circular frequency Omega = L / rc^2 */
    if(dE_rad <= 1.0e-10 * fabs(Uc)) {
        const double dpsi = (L / (rc * rc)) * dt;
        const double cp = cos(dpsi), sp_s = sin(dpsi);
        const double vt = L / r0n;
        for(int d = 0; d < 3; d++) {
            const double er1 = cp * er0[d] + sp_s * et0[d];
            const double et1 = -sp_s * er0[d] + cp * et0[d];
            r1[d] = r0n * er1;
            v1[d] = vt * et1;
        }
        return true;
    }

    /* Bracket and bisect turning points r_p < rc < r_a */
    double rp_lo = sp.r_min * 0.25, rp_hi = rc;
    if(ueff(rp_lo) < E) {return false;}
    for(int it = 0; it < 48; it++) {
        const double mid = 0.5 * (rp_lo + rp_hi);
        if(ueff(mid) > E) {rp_lo = mid;} else {rp_hi = mid;}
    }
    const double rp = 0.5 * (rp_lo + rp_hi);

    double ra_lo = rc, ra_hi = sp.r_max * 1.5;
    if(ueff(ra_hi) < E) {return false;}
    for(int it = 0; it < 48; it++) {
        const double mid = 0.5 * (ra_lo + ra_hi);
        if(ueff(mid) < E) {ra_lo = mid;} else {ra_hi = mid;}
    }
    const double ra = 0.5 * (ra_lo + ra_hi);
    if(!(ra > rp * (1.0 + 1.0e-12))) {return false;}

    /* 16-point Gauss-Chebyshev-like midpoint quadrature in chi in [0, pi]:
     * r(chi) = r_mid - r_amp * cos(chi), dr = r_amp * sin(chi) dchi.
     * Integrand dt/dchi = r_amp * sin(chi) / sqrt(2*(E - U_eff(r(chi)))) is smooth & finite at chi=0, pi! */
    const double r_mid = 0.5 * (ra + rp);
    const double r_amp = 0.5 * (ra - rp);
    constexpr int NQ = 32;
    constexpr double PI_VAL = 3.1415926535897932384626433832795;
    constexpr double TWO_PI = 6.283185307179586476925286766559;
    const double dchi = PI_VAL / (double)NQ;
    double cum_t[NQ + 1];
    double cum_p[NQ + 1];
    cum_t[0] = 0.0;
    cum_p[0] = 0.0;
    for(int q = 0; q < NQ; q++) {
        const double chi = ((double)q + 0.5) * dchi;
        const double rq  = r_mid - r_amp * cos(chi);
        const double s_c = sin(chi);
        const double diff = E - ueff(rq);
        const double vrq = sqrt(diff > 1.0e-30 ? 2.0 * diff : 1.0e-30);
        const double dt_q = (r_amp * s_c / vrq) * dchi;
        cum_t[q + 1] = cum_t[q] + dt_q;
        cum_p[q + 1] = cum_p[q] + dt_q * (L / (rq * rq));
    }
    const double half_T   = cum_t[NQ];
    const double half_psi = cum_p[NQ];
    if(!(half_T > 0.0) || !isfinite(half_T)) {return false;}

    auto eval_tp_from_chi = [&](double chi_abs, double &t_out, double &p_out) {
        const double u = chi_abs / dchi;
        int q = (int)floor(u);
        if(q < 0) {q = 0;}
        if(q >= NQ) {q = NQ - 1;}
        const double f = u - (double)q;
        t_out = cum_t[q] + f * (cum_t[q + 1] - cum_t[q]);
        p_out = cum_p[q] + f * (cum_p[q + 1] - cum_p[q]);
    };

    double cos_chi0 = (r_mid - r0n) / r_amp;
    if(cos_chi0 >  1.0) {cos_chi0 =  1.0;}
    if(cos_chi0 < -1.0) {cos_chi0 = -1.0;}
    const double chi0_abs = acos(cos_chi0);
    double t0_half = 0.0, p0_half = 0.0;
    eval_tp_from_chi(chi0_abs, t0_half, p0_half);
    const double t_phase0 = (vr0 >= 0.0) ? t0_half : (2.0 * half_T - t0_half);
    const double p_phase0 = (vr0 >= 0.0) ? p0_half : (2.0 * half_psi - p0_half);

    const double T_rad = 2.0 * half_T;
    const double t_tot = t_phase0 + dt;
    const double n_cyc = floor(t_tot / T_rad);
    const double t_rem = t_tot - n_cyc * T_rad;
    const bool outbound = (t_rem <= half_T);
    const double t_lookup = outbound ? t_rem : (T_rad - t_rem);

    /* Invert monotonic cum_t[0..NQ] via binary search */
    int ql = 0, qh = NQ;
    while(qh - ql > 1) {
        const int qm = (ql + qh) >> 1;
        if(cum_t[qm] <= t_lookup) {ql = qm;} else {qh = qm;}
    }
    const double seg_dt = cum_t[ql + 1] - cum_t[ql];
    const double frac = (seg_dt > 1.0e-30) ? ((t_lookup - cum_t[ql]) / seg_dt) : 0.0;
    const double chi1_abs = ((double)ql + frac) * dchi;
    const double p1_half  = cum_p[ql] + frac * (cum_p[ql + 1] - cum_p[ql]);
    const double p_phase1 = outbound ? p1_half : (2.0 * half_psi - p1_half);
    const double dpsi = fmod(n_cyc * (2.0 * half_psi) + p_phase1 - p_phase0, TWO_PI);

    const double r1n = r_mid - r_amp * cos(chi1_abs);
    const double diff1 = E - ueff(r1n);
    const double vr1 = (outbound ? 1.0 : -1.0) * sqrt(diff1 > 0.0 ? 2.0 * diff1 : 0.0);
    const double vt1 = L / r1n;

    const double cp = cos(dpsi), sp_s = sin(dpsi);
    for(int d = 0; d < 3; d++) {
        const double er1 = cp * er0[d] + sp_s * et0[d];
        const double et1 = -sp_s * er0[d] + cp * et0[d];
        r1[d] = r1n * er1;
        v1[d] = vr1 * er1 + vt1 * et1;
        if(!isfinite(r1[d]) || !isfinite(v1[d])) {return false;}
    }
    return true;
}

/* ============================================================================
 * Host Wrappers for Spline Build, Eval, Global Min, & Kepler Propagator
 * ============================================================================ */

bool ml_ss_spline_build(double r_min, double r_max, const double phi_knots[ML_SS_SPLINE_KNOTS],
                        MlSsMonopoleSpline &out)
{
    out = MlSsMonopoleSpline{};
    if(!phi_knots || !isfinite(r_min) || !isfinite(r_max) || !(r_min > 0.0) || !(r_max > r_min)) {
        return false;
    }
    constexpr int K = ML_SS_SPLINE_KNOTS;
    for(int k = 0; k < K; k++) {
        if(!isfinite(phi_knots[k])) {return false;}
        out.y[k] = phi_knots[k];
        out.m[k] = 0.0;
    }
    out.r_min = r_min;
    out.r_max = r_max;
    out.u_min = log(r_min);
    out.u_max = log(r_max);
    out.du    = (out.u_max - out.u_min) / (double)(K - 1);
    if(!isfinite(out.du) || !(out.du > 0.0)) {return false;}

    const double inv_du2_6 = 6.0 / (out.du * out.du);
    double c_prime[K] = {0.0};
    double d_prime[K] = {0.0};
    for(int k = 1; k < K - 1; k++) {
        const double rhs = inv_du2_6 * (out.y[k + 1] - 2.0 * out.y[k] + out.y[k - 1]);
        const double a = (k == 1) ? 0.0 : 1.0;
        const double b = 4.0;
        const double c = (k == K - 2) ? 0.0 : 1.0;
        const double denom = b - a * c_prime[k - 1];
        c_prime[k] = c / denom;
        d_prime[k] = (rhs - a * d_prime[k - 1]) / denom;
    }
    for(int k = K - 2; k >= 1; k--) {
        out.m[k] = d_prime[k] - c_prime[k] * out.m[k + 1];
        if(!isfinite(out.m[k])) {return false;}
    }

    const double s_prime_0 = (out.y[1] - out.y[0]) / out.du - (out.du / 6.0) * (2.0 * out.m[0] + out.m[1]);
    out.phi_rmin_dr = s_prime_0 / r_min;
    out.core_c0     = out.phi_rmin_dr / r_min;
    out.core_phi0   = out.y[0] - 0.5 * r_min * out.phi_rmin_dr;
    out.valid       = isfinite(out.core_phi0) && isfinite(out.core_c0) ? 1 : 0;
    return out.valid != 0;
}

void ml_ss_spline_eval_d012(const MlSsMonopoleSpline &sp, double r,
                            double &phi_out, double &dphi_dr_out, double &d2phi_dr2_out)
{
    ml_ss_spline_eval_dev(sp, r, phi_out, dphi_dr_out, d2phi_dr2_out);
}

double ml_ss_spline_global_min(const MlSsMonopoleSpline &sp, double r_cut)
{
    if(!sp.valid || !(r_cut > 0.0)) {return 0.0;}
    double phi_min = 1.0e300;
    auto check_r = [&](double r) {
        double p = 0.0, dp = 0.0, d2p = 0.0;
        ml_ss_spline_eval_dev(sp, r, p, dp, d2p);
        if(isfinite(p) && p < phi_min) {phi_min = p;}
    };
    check_r(0.0);
    check_r(r_cut < sp.r_min ? r_cut : sp.r_min);
    check_r(r_cut);
    if(r_cut <= sp.r_min) {return phi_min;}

    constexpr int K = ML_SS_SPLINE_KNOTS;
    const double u_hi_all = log(r_cut < sp.r_max ? r_cut : sp.r_max);
    const double h = sp.du;
    for(int k = 0; k < K - 1; k++) {
        const double uk0 = sp.u_min + (double)k * h;
        const double uk1 = uk0 + h;
        if(uk0 > u_hi_all) {break;}
        const double seg_hi = (uk1 < u_hi_all) ? uk1 : u_hi_all;
        check_r(exp(uk0));
        check_r(exp(seg_hi));

        const double A = 0.5 * h * (sp.m[k + 1] - sp.m[k]);
        const double B = h * sp.m[k];
        const double C = (sp.y[k + 1] - sp.y[k]) / h - (h / 6.0) * (2.0 * sp.m[k] + sp.m[k + 1]);
        const double t_max = (seg_hi - uk0) / h;

        if(fabs(A) < 1.0e-14) {
            if(fabs(B) > 1.0e-14) {
                const double t = -C / B;
                if(t > 0.0 && t < t_max) {check_r(exp(uk0 + t * h));}
            }
        } else {
            const double disc = B * B - 4.0 * A * C;
            if(disc >= 0.0) {
                const double sq = sqrt(disc);
                const double t1 = (-B - sq) / (2.0 * A);
                const double t2 = (-B + sq) / (2.0 * A);
                if(t1 > 0.0 && t1 < t_max) {check_r(exp(uk0 + t1 * h));}
                if(t2 > 0.0 && t2 < t_max) {check_r(exp(uk0 + t2 * h));}
            }
        }
    }
    return phi_min;
}

bool ml_ss_kepler_propagate_3d(double gm, const double r0[3], const double v0[3], double dt,
                               double r1[3], double v1[3])
{
    return ml_ss_kepler_propagate_3d_dev(gm, r0, v0, dt, r1, v1);
}

#ifdef ML_SUPERSTEP
/* ============================================================================
 * Engine 1 Operator Registration & Engine 2 Super-Step Runtime
 * ============================================================================ */

#ifndef GIZMO_ML_STANDALONE_TEST
/* File-scope (external-linkage) Kokkos launcher for CUDA/HIP extended-lambda portability. */
void ml_ss_launch_propose_kernel(
    const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *[6], Kokkos::DefaultExecutionSpace> &d_in,
    const Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> &d_out,
    const Kokkos::View<int *, Kokkos::DefaultExecutionSpace> &d_ok,
    int n_local, int mode_run, int pot_kind, double dt_w, double kdk_fac,
    const MlSsMonopoleSpline &sp)
{
    Kokkos::parallel_for("ml_ss_propose_kernel",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_local),
        KOKKOS_LAMBDA(const int k) {
            double r0[3] = {d_in(k, 0), d_in(k, 1), d_in(k, 2)};
            double v0[3] = {d_in(k, 3), d_in(k, 4), d_in(k, 5)};
            double phi0 = 0.0, a0[3] = {0.0, 0.0, 0.0};
            ml_ss_fixed_field_eval_dev(pot_kind, r0[0], r0[1], r0[2], phi0, a0);
            const double E0 = 0.5 * (v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2]) + phi0;
            const double L0[3] = {
                r0[1]*v0[2] - r0[2]*v0[1],
                r0[2]*v0[0] - r0[0]*v0[2],
                r0[0]*v0[1] - r0[1]*v0[0]
            };

            double r1[3] = {r0[0], r0[1], r0[2]};
            double v1[3] = {v0[0], v0[1], v0[2]};
            bool ok = false;

            if(mode_run == 3) {
                if(pot_kind == 1) {
                    ok = ml_ss_kepler_propagate_3d_dev(1.0, r0, v0, dt_w, r1, v1);
                } else {
                    ok = ml_ss_monopole_1d_quad_propagate_dev(sp, r0, v0, dt_w, r1, v1);
                }
            } else if(mode_run == 2) {
                double t_cur = 0.0;
                double a[3] = {a0[0], a0[1], a0[2]};
                double phi_tmp = phi0;
                int n_sub = 0;
                constexpr int MAX_KDK_SUBSTEPS = 100000000;
                ok = true;
                while(t_cur < dt_w && n_sub < MAX_KDK_SUBSTEPS) {
                    const double amag = sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]);
                    double h = (amag > 1.0e-30) ? (kdk_fac / sqrt(amag)) : (dt_w - t_cur);
                    if(h > dt_w - t_cur) {h = dt_w - t_cur;}
                    if(!(h > 0.0) || !isfinite(h)) {ok = false; break;}
                    const double half_h = 0.5 * h;
                    v1[0] += half_h * a[0]; v1[1] += half_h * a[1]; v1[2] += half_h * a[2];
                    r1[0] += h * v1[0];     r1[1] += h * v1[1];     r1[2] += h * v1[2];
                    ml_ss_fixed_field_eval_dev(pot_kind, r1[0], r1[1], r1[2], phi_tmp, a);
                    v1[0] += half_h * a[0]; v1[1] += half_h * a[1]; v1[2] += half_h * a[2];
                    t_cur += h;
                    n_sub++;
                }
                if(t_cur < dt_w * (1.0 - 1.0e-12)) {ok = false;}
            }

            double phi1 = 0.0, a1[3] = {0.0, 0.0, 0.0};
            ml_ss_fixed_field_eval_dev(pot_kind, r1[0], r1[1], r1[2], phi1, a1);
            const double E1 = 0.5 * (v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2]) + phi1;
            const double L1[3] = {
                r1[1]*v1[2] - r1[2]*v1[1],
                r1[2]*v1[0] - r1[0]*v1[2],
                r1[0]*v1[1] - r1[1]*v1[0]
            };

            d_out(k, 0) = r1[0]; d_out(k, 1) = r1[1]; d_out(k, 2) = r1[2];
            d_out(k, 3) = v1[0]; d_out(k, 4) = v1[1]; d_out(k, 5) = v1[2];
            d_out(k, 6) = E0;    d_out(k, 7) = E1;
            d_out(k, 8) = L0[0]; d_out(k, 9) = L0[1]; d_out(k, 10) = L0[2];
            d_out(k, 11) = L1[0]; d_out(k, 12) = L1[1]; d_out(k, 13) = L1[2];
            d_ok(k) = (ok && isfinite(E1)) ? 1 : 0;
        });
}
#endif

namespace {

constexpr uint32_t ML_SS_MAX_MEMBERS_PER_RANK = 32768u;

struct MlSsMemberSnap
{
    double  pos[3];
    double  vel[3];
    int64_t ti_cur;
    int64_t ti_beg;
    int64_t dt_step;
    int     timebin;
    int     p_idx;
};

struct MlSsMemberProp
{
    double x1[3];
    double v1[3];
    double E0;
    double E1;
    double L0[3];
    double L1[3];
    double mass;
    int    p_idx;
    int    ok;
};

int g_ss_op_pot3d     = -1;
int g_ss_op_torus     = -1;
int g_ss_op_secular   = -1;
int g_ss_op_classical = -1;
int g_ss_region_ids[ML_SS_MAX_REGIONS] = {-1, -1, -1, -1};
int g_ss_modeb_active = 0;

/* Live window state (zero bytes added to particle_data!). */
struct MlSsLiveCtx
{
    int                      mode          = 0;
    int                      pot_kind      = 0; /* 1=Kepler3D, 2=CuspQ3D, 0=LiveSelfGrav */
    int                      region_id     = -1;
    uint64_t                 next_txn_id   = 1ULL;
    uint64_t                 open_txn_id   = 0ULL;
    int                      window_open   = 0;
    int                      pending_b_cut = 0;
    int64_t                  open_ti_beg   = 0;
    int64_t                  open_ti_end   = 0;
    double                   open_dt_phys  = 0.0;
    int                      cls_published = 0;
    double                   eta_acc       = 0.01;
    double                   eps_soft_kdk  = 1.0e-4;
    std::vector<int>         member_indices;
    std::vector<MlParticleKey> member_keys;
    std::vector<MlParticleKey> closing_keys_local;
    std::vector<double>      pending_chord_vel; /* 3 * n_local, applied only AFTER global_vote ACCEPTED */
    std::vector<uint8_t>     is_opening_suppressed;
    std::vector<uint8_t>     is_closing_suppressed;
    std::vector<uint8_t>     is_inflight;
    int                      has_opening_supp        = 0;
    int                      has_closing_supp        = 0;
    int                      has_closing_supp_global = 0;
    int                      finalized_once          = 0;
    uint64_t                 stat_windows     = 0;
    uint64_t                 stat_rejected    = 0;
    uint64_t                 stat_committed   = 0;
    uint64_t                 stat_promoted    = 0;
    int                      stat_max_jump    = 0;
    double                   stat_prop_ms     = 0.0;
    std::unique_ptr<Kokkos::DefaultExecutionSpace> fg_exec_ptr;
};

static MlSsLiveCtx g_ss_ctx;

static int detect_fixed_pot_kind(void)
{
#if defined(GRAVITY_ANALYTIC_3D_KEPLER) && defined(SELFGRAVITY_OFF)
    return 1;
#elif defined(GRAVITY_ANALYTIC_3D_CUSPQ) && defined(SELFGRAVITY_OFF)
    return 2;
#else
    return 0;
#endif
}

#ifndef GIZMO_ML_STANDALONE_TEST
static MlParticleKey make_particle_key(int i)
{
    MlParticleKey k{};
    k.id       = (uint64_t)P[i].ID;
    k.id_child = (uint64_t)P[i].ID_child_number;
    k.id_gen   = (uint64_t)P[i].ID_generation;
    return k;
}

static bool ss_capture_snapshot(void *vctx, const MlParticleKey *keys, int n_local,
                                void *snap_buf, size_t snap_cap, size_t *out_bytes,
                                const void * /*fg_exec*/)
{
    MlSsLiveCtx *c = static_cast<MlSsLiveCtx *>(vctx);
    const size_t need = (size_t)n_local * sizeof(MlSsMemberSnap);
    if(need > snap_cap || (int)c->member_indices.size() != n_local) {return false;}
    MlSsMemberSnap *dst = static_cast<MlSsMemberSnap *>(snap_buf);
    for(int k = 0; k < n_local; k++) {
        const int i = c->member_indices[(size_t)k];
        if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {return false;}
        for(int d = 0; d < 3; d++) {
            dst[k].pos[d] = P[i].Pos[d];
            dst[k].vel[d] = P[i].Vel[d];
        }
        dst[k].ti_cur  = (int64_t)P[i].Ti_current;
        dst[k].ti_beg  = (int64_t)P[i].Ti_begstep;
        dst[k].dt_step = (int64_t)P[i].dt_step;
        dst[k].timebin = P[i].TimeBin;
        dst[k].p_idx   = i;
    }
    *out_bytes = need;
    return true;
}

static bool ss_propose_into_scratch(void *vctx, const MlModelLease &lease,
                                    const MlParticleKey *keys, int n_local,
                                    double window_dt, int /*multi_step*/,
                                    void *scratch_buf, size_t scratch_cap,
                                    MlDeployProposalReport &rep, const void *fg_exec)
{
    MlSsLiveCtx *c = static_cast<MlSsLiveCtx *>(vctx);
    rep = MlDeployProposalReport{};
    const auto t0 = std::chrono::steady_clock::now();
    const size_t need = (size_t)n_local * sizeof(MlSsMemberProp);
    if(!lease.active || !lease.host_aux || lease.arch.n_aux < ML_SS_USER_AUX_COUNT || need > scratch_cap) {
        rep.valid = 0;
        rep.veto_mask = ML_DEPLOY_VETO_LEASE;
        return false;
    }
    if((int)c->member_indices.size() != n_local) {
        rep.valid = 0;
        rep.veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;
        return false;
    }
    if(n_local == 0) {
        rep.valid = 1;
        rep.scratch_bytes_used = 0u;
        rep.eval_ms = 0.001;
        return true;
    }

    /* Rebuild deterministic monopole spline from leased ss_classical_field aux[8..27] */
    const double r_min_sp = lease.host_aux[2];
    const double r_max_sp = lease.host_aux[3];
    MlSsMonopoleSpline sp{};
    if(!ml_ss_spline_build(r_min_sp, r_max_sp, &lease.host_aux[8], sp)) {
        rep.valid = 1;
        rep.veto_mask = ML_DEPLOY_VETO_OOD;
        return true;
    }

    const Kokkos::DefaultExecutionSpace default_exec{};
    const Kokkos::DefaultExecutionSpace &exec = fg_exec
        ? *static_cast<const Kokkos::DefaultExecutionSpace *>(fg_exec)
        : default_exec;

    Kokkos::View<double *[6], Kokkos::DefaultExecutionSpace> d_in("ml_ss_in", n_local);
    Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> d_out("ml_ss_out", n_local);
    Kokkos::View<int *, Kokkos::DefaultExecutionSpace> d_ok("ml_ss_ok", n_local);
    auto h_in  = Kokkos::create_mirror_view(d_in);
    auto h_out = Kokkos::create_mirror_view(d_out);
    auto h_ok  = Kokkos::create_mirror_view(d_ok);

    for(int k = 0; k < n_local; k++) {
        const int i = c->member_indices[(size_t)k];
        if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {
            rep.valid = 0;
            rep.veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;
            return false;
        }
        h_in(k, 0) = P[i].Pos[0]; h_in(k, 1) = P[i].Pos[1]; h_in(k, 2) = P[i].Pos[2];
        h_in(k, 3) = P[i].Vel[0]; h_in(k, 4) = P[i].Vel[1]; h_in(k, 5) = P[i].Vel[2];
    }
    Kokkos::deep_copy(exec, d_in, h_in);

    const int mode_run = c->mode;
    const int pot_kind = c->pot_kind;
    const double dt_w  = window_dt;
    const double kdk_fac = sqrt(2.0 * c->eta_acc * c->eps_soft_kdk);

    ml_ss_launch_propose_kernel(exec, d_in, d_out, d_ok, n_local, mode_run, pot_kind, dt_w, kdk_fac, sp);

    Kokkos::deep_copy(exec, h_out, d_out);
    Kokkos::deep_copy(exec, h_ok, d_ok);
    exec.fence();

    MlSsMemberProp *dst = static_cast<MlSsMemberProp *>(scratch_buf);
    c->pending_chord_vel.resize((size_t)n_local * 3u);
    const double inv_dt = (dt_w > 1.0e-30) ? (1.0 / dt_w) : 0.0;
    int all_part_ok = 1;
    for(int k = 0; k < n_local; k++) {
        const int i = c->member_indices[(size_t)k];
        dst[k].x1[0] = h_out(k, 0); dst[k].x1[1] = h_out(k, 1); dst[k].x1[2] = h_out(k, 2);
        dst[k].v1[0] = h_out(k, 3); dst[k].v1[1] = h_out(k, 4); dst[k].v1[2] = h_out(k, 5);
        for(int d = 0; d < 3; d++) {
            c->pending_chord_vel[(size_t)k * 3u + (size_t)d] = (dst[k].x1[d] - P[i].Pos[d]) * inv_dt;
        }
        dst[k].E0    = h_out(k, 6); dst[k].E1    = h_out(k, 7);
        dst[k].L0[0] = h_out(k, 8); dst[k].L0[1] = h_out(k, 9); dst[k].L0[2] = h_out(k, 10);
        dst[k].L1[0] = h_out(k, 11); dst[k].L1[1] = h_out(k, 12); dst[k].L1[2] = h_out(k, 13);
        dst[k].mass  = P[i].Mass;
        dst[k].p_idx = i;
        dst[k].ok    = h_ok(k);
        if(!h_ok(k)) {all_part_ok = 0;}
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    rep.valid              = 1;
    rep.veto_mask          = all_part_ok ? 0ULL : ML_DEPLOY_VETO_OOD;
    rep.rel_residual       = 0.0;
    rep.energy_rel_err     = 0.0; /* exact global reduction computed in Stage 1 + Stage 3 */
    rep.momentum_rel_err   = 0.0;
    rep.mass_rel_err       = 0.0;
    rep.eval_ms            = ms;
    rep.saved_est_ms       = ms;
    rep.scratch_bytes_used = need;
    return true;
}

/* Stage 1 (MPI-free): reduce extensive conservation sums (E0, E1, L0[3], L1[3], max-style L1 norms). */
static bool ss_reduce_scratch_moments(void * /*vctx*/, const MlParticleKey * /*keys*/, int n_local,
                                      const void *scratch_buf, size_t scratch_bytes,
                                      double *out_sums, int *out_n_dbls, const void * /*fg_exec*/)
{
    if(scratch_bytes != (size_t)n_local * sizeof(MlSsMemberProp)) {return false;}
    const MlSsMemberProp *src = static_cast<const MlSsMemberProp *>(scratch_buf);
    double E0_sum = 0.0, E1_sum = 0.0, E_abs_sum = 0.0, dE_abs_sum = 0.0;
    double L0_sum[3] = {0.0, 0.0, 0.0}, L1_sum[3] = {0.0, 0.0, 0.0};
    double L_abs_sum = 0.0, dL_abs_sum = 0.0, dLz_abs_sum = 0.0;
    for(int k = 0; k < n_local; k++) {
        const double m = src[k].mass;
        E0_sum     += m * src[k].E0;
        E1_sum     += m * src[k].E1;
        E_abs_sum  += m * fabs(src[k].E0);
        dE_abs_sum += m * fabs(src[k].E1 - src[k].E0);
        double l0n = 0.0, dl2 = 0.0;
        for(int d = 0; d < 3; d++) {
            L0_sum[d] += m * src[k].L0[d];
            L1_sum[d] += m * src[k].L1[d];
            l0n += src[k].L0[d] * src[k].L0[d];
            const double dl = src[k].L1[d] - src[k].L0[d];
            dl2 += dl * dl;
        }
        L_abs_sum   += m * sqrt(l0n);
        dL_abs_sum  += m * sqrt(dl2);
        dLz_abs_sum += m * fabs(src[k].L1[2] - src[k].L0[2]);
    }
    out_sums[0] = E0_sum;
    out_sums[1] = E1_sum;
    out_sums[2] = E_abs_sum;
    out_sums[3] = dE_abs_sum;
    out_sums[4] = L_abs_sum;
    out_sums[5] = dL_abs_sum;
    out_sums[6] = dLz_abs_sum;
    *out_n_dbls = 7;
    return true;
}

/* Stage 3 (MPI-free): evaluate exact global conservation errors against MlDeployGatePolicy. */
static bool ss_finalize_post_metrics(void *vctx, const MlParticleKey * /*keys*/, int /*n_local*/,
                                     const double *g_sums, int g_n,
                                     const void * /*scratch_buf*/, size_t /*scratch_bytes*/,
                                     MlDeployProposalReport &rep, const void * /*fg_exec*/)
{
    MlSsLiveCtx *c = static_cast<MlSsLiveCtx *>(vctx);
    if(g_n != 7) {return false;}
    const double E_abs_sum   = g_sums[2];
    const double dE_abs_sum  = g_sums[3];
    const double L_abs_sum   = g_sums[4];
    const double dL_abs_sum  = g_sums[5];
    const double dLz_abs_sum = g_sums[6];

    rep.energy_rel_err   = (E_abs_sum > 1.0e-30) ? (dE_abs_sum / E_abs_sum) : 0.0;
    /* On spherical Kepler (pot_kind==1), full 3D L is conserved; on axisymmetric oblate CuspQ (pot_kind==2), L_z is conserved! */
    if(c->pot_kind == 1) {
        rep.momentum_rel_err = (L_abs_sum > 1.0e-30) ? (dL_abs_sum / L_abs_sum) : 0.0;
    } else {
        rep.momentum_rel_err = (L_abs_sum > 1.0e-30) ? (dLz_abs_sum / L_abs_sum) : 0.0;
    }
    rep.mass_rel_err = 0.0;
    return true;
}

static bool ss_apply_scratch(void *vctx, const MlParticleKey *keys, int n_local,
                             const void *scratch_buf, size_t scratch_bytes,
                             const void * /*fg_exec*/)
{
    MlSsLiveCtx *c = static_cast<MlSsLiveCtx *>(vctx);
    if(scratch_bytes != (size_t)n_local * sizeof(MlSsMemberProp)) {return false;}
    const MlSsMemberProp *src = static_cast<const MlSsMemberProp *>(scratch_buf);
    if((int)c->is_closing_suppressed.size() < NumPart) {c->is_closing_suppressed.assign((size_t)NumPart, 0u);}
    else {std::fill(c->is_closing_suppressed.begin(), c->is_closing_suppressed.end(), 0u);}
    if((int)c->is_inflight.size() < NumPart) {c->is_inflight.assign((size_t)NumPart, 0u);}
    c->closing_keys_local.assign(keys, keys + n_local);

    for(int k = 0; k < n_local; k++) {
        const int i = src[k].p_idx;
        if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {return false;}
        for(int d = 0; d < 3; d++) {
            P[i].Pos[d] = src[k].x1[d];
            P[i].Vel[d] = src[k].v1[d];
        }
        P[i].Ti_current = All.Ti_Current;
        c->is_closing_suppressed[(size_t)i] = 1u;
        c->is_inflight[(size_t)i] = 0u;
    }
    gpu_particles_arena_invalidate();
    c->has_closing_supp        = (n_local > 0) ? 1 : 0;
    c->has_closing_supp_global = 1;
    c->has_opening_supp        = 0;
    if(!c->is_opening_suppressed.empty()) {
        std::fill(c->is_opening_suppressed.begin(), c->is_opening_suppressed.end(), 0u);
    }
    c->window_open = 0;
    c->open_txn_id = 0ULL;
    c->stat_committed++;
    return true;
}

static bool ss_restore_snapshot(void *vctx, const MlParticleKey *keys, int n_local,
                                const void *snap_buf, size_t snap_bytes,
                                const void * /*fg_exec*/)
{
    MlSsLiveCtx *c = static_cast<MlSsLiveCtx *>(vctx);
    if(snap_bytes != (size_t)n_local * sizeof(MlSsMemberSnap)) {return false;}
    const MlSsMemberSnap *src = static_cast<const MlSsMemberSnap *>(snap_buf);
    for(int k = 0; k < n_local; k++) {
        const int i = src[k].p_idx;
        if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {return false;}
        for(int d = 0; d < 3; d++) {
            P[i].Pos[d] = src[k].pos[d];
            P[i].Vel[d] = src[k].vel[d];
        }
        P[i].Ti_current = (integertime)src[k].ti_cur;
        P[i].Ti_begstep = (integertime)src[k].ti_beg;
        P[i].dt_step    = (integertime)src[k].dt_step;
        P[i].TimeBin    = src[k].timebin;
        if(i < (int)c->is_inflight.size()) {c->is_inflight[(size_t)i] = 0u;}
    }
    c->has_opening_supp = 0;
    c->has_closing_supp = 0;
    c->window_open      = 0;
    c->open_txn_id      = 0ULL;
    return true;
}

static bool ensure_classical_field_published(MPI_Comm comm, uint64_t topo_epoch)
{
    if(g_ss_ctx.cls_published) {return true;}
    MlModelIdentity id{};
    if(ml_engine_get_published_identity(g_ss_op_classical, 0, id) && id.is_valid()) {
        g_ss_ctx.cls_published = 1;
        return true;
    }

    const int pk = g_ss_ctx.pot_kind;
    const double r_min = 1.0e-3;
    const double r_max = 2.0;
    const double r_cut = 1.0;
    double aux[ML_SS_USER_AUX_COUNT] = {0.0};
    aux[0] = 1.0;   /* M_c */
    aux[1] = (pk == 1) ? 0.0 : 1.0e-3; /* eps_c */
    aux[2] = r_min;
    aux[3] = r_max;
    aux[4] = r_cut;
    aux[5] = 1.0;   /* v_scale */
    aux[6] = 1.0;   /* phi_scale */
    aux[7] = 1.0;   /* schema_ver */

    const double u0 = log(r_min), u1 = log(r_max);
    for(int k = 0; k < ML_SS_SPLINE_KNOTS; k++) {
        const double r = exp(u0 + (u1 - u0) * (double)k / (double)(ML_SS_SPLINE_KNOTS - 1));
        if(pk == 1) {
            aux[8 + k] = -1.0 / r;
        } else {
            /* Exact spherical monopole of Rung 1b CuspQ (P_2 integrates to 0 over sphere!) */
            aux[8 + k] = -1.0 / sqrt(r * r + 1.0e-6) - 0.5 / (r + 0.25);
        }
    }

    MlOperatorSpec sp{};
    if(!ml_engine_get_operator_spec(g_ss_op_classical, sp)) {return false;}
    MlModelMeta mm{};
    mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 100.0; mm.topology_epoch = topo_epoch;
    mm.in_min[0] = -100.0; mm.in_max[0] = 100.0;
    for(int d = 0; d < 3; d++) {mm.A_coord[d][d] = 1.0;}
    std::vector<double> params(sp.arch.n_params, 1.0);

    int st_ok = ml_engine_set_slot_owner(g_ss_op_classical, 0, 0) ? 1 : 0;
    if(st_ok && ThisTask == 0) {
        if(!ml_engine_stage_publish_candidate(g_ss_op_classical, 0, 1ULL, 0ULL, topo_epoch,
                                              mm, aux, params.data(), nullptr, nullptr, 0u, 1u)) {
            st_ok = 0;
        }
    }
    int st_all = 0;
    MPI_Allreduce(&st_ok, &st_all, 1, MPI_INT, MPI_LAND, comm);
    if(!st_all) {return false;}
    const int n_pub = ml_engine_collective_publish(comm, topo_epoch);
    if(n_pub >= 1) {
        g_ss_ctx.cls_published = 1;
        return true;
    }
    return false;
}
#endif /* !GIZMO_ML_STANDALONE_TEST */

} /* anonymous namespace */

void ml_superstep_set_params(int mode, int max_jump_bins)
{
    g_ml_superstep_mode_param     = (mode >= 0 && mode <= 3) ? mode : 0;
    g_ml_superstep_max_jump_param = (max_jump_bins >= 1 && max_jump_bins <= 30) ? max_jump_bins : ML_SS_MAX_JUMP_DEF;
    g_ss_ctx.mode                 = g_ml_superstep_mode_param;
    g_ss_ctx.pot_kind             = detect_fixed_pot_kind();
}

int ml_superstep_get_mode(void)
{
    return g_ml_superstep_mode_param;
}

bool ml_superstep_register_operators(MPI_Comm comm)
{
    (void)comm;
    MlOperatorSpec op_pot{};
    snprintf(op_pot.name, sizeof(op_pot.name), "ss_pot_3d");
    op_pot.n_slots = ML_SS_MAX_REGIONS;
    op_pot.topology_invariant = 1;
    op_pot.arch.in_dim = 3; op_pot.arch.raw_out_dim = 1;
    op_pot.arch.val_target_dim = 0; op_pot.arch.grad_target_dim = 3;
    op_pot.arch.head_kind = ML_HEAD_CONSERVATIVE_POTENTIAL;
    op_pot.arch.n_layers = 3;
    op_pot.arch.layers[0] = {ML_LAYER_DENSE, 3,  16, ML_ACT_TANH,   0, 0, 0, 0};
    op_pot.arch.layers[1] = {ML_LAYER_DENSE, 16, 16, ML_ACT_TANH,   0, 0, 0, 0};
    op_pot.arch.layers[2] = {ML_LAYER_DENSE, 16,  1, ML_ACT_LINEAR, 0, 0, 0, 0};
    op_pot.loss = {ML_LOSS_HUBER_REL, 0.25, 0.05, 0.0, 1.0};
    op_pot.opt  = {ML_OPT_ADAM, 0.01, 1.0e-5, 10.0};
    op_pot.gate = {0.02, 0.05, 0.15, 2.0, 0.05};

    MlOperatorSpec op_tor{};
    snprintf(op_tor.name, sizeof(op_tor.name), "ss_torus_map");
    op_tor.n_slots = ML_SS_MAX_REGIONS;
    op_tor.topology_invariant = 1;
    op_tor.arch.in_dim = 2; op_tor.arch.raw_out_dim = 10;
    op_tor.arch.val_target_dim = 10; op_tor.arch.grad_target_dim = 0;
    op_tor.arch.head_kind = ML_HEAD_VECTOR;
    op_tor.arch.n_layers = 3;
    op_tor.arch.n_aux    = ML_SS_USER_AUX_COUNT;
    op_tor.arch.layers[0] = {ML_LAYER_DENSE, 2,  16, ML_ACT_TANH,   0, 0, 0, 0};
    op_tor.arch.layers[1] = {ML_LAYER_DENSE, 16, 16, ML_ACT_TANH,   0, 0, 0, 0};
    op_tor.arch.layers[2] = {ML_LAYER_DENSE, 16, 10, ML_ACT_LINEAR, 0, 0, 0, 0};
    op_tor.loss = {ML_LOSS_HUBER_ABS, 0.05, 0.01, 1.0, 0.0};
    op_tor.opt  = {ML_OPT_ADAM, 0.01, 1.0e-5, 10.0};
    op_tor.gate = {0.005, 0.02, 0.05, 2.0, 0.05};

    MlOperatorSpec op_sec{};
    snprintf(op_sec.name, sizeof(op_sec.name), "ss_secular_3d");
    op_sec.n_slots = ML_SS_MAX_REGIONS;
    op_sec.topology_invariant = 1;
    op_sec.arch.in_dim = 8; op_sec.arch.raw_out_dim = 6;
    op_sec.arch.val_target_dim = 6; op_sec.arch.grad_target_dim = 0;
    op_sec.arch.head_kind = ML_HEAD_VECTOR;
    op_sec.arch.n_layers = 3;
    op_sec.arch.layers[0] = {ML_LAYER_DENSE, 8,  16, ML_ACT_TANH,   0, 0, 0, 0};
    op_sec.arch.layers[1] = {ML_LAYER_DENSE, 16, 16, ML_ACT_TANH,   0, 0, 0, 0};
    op_sec.arch.layers[2] = {ML_LAYER_DENSE, 16,  6, ML_ACT_LINEAR, 0, 0, 0, 0};
    op_sec.loss = {ML_LOSS_HUBER_ABS, 0.05, 0.01, 1.0, 0.0};
    op_sec.opt  = {ML_OPT_ADAM, 0.01, 1.0e-5, 10.0};
    op_sec.gate = {0.02, 0.05, 0.15, 2.0, 0.05};

    MlOperatorSpec op_cls{};
    snprintf(op_cls.name, sizeof(op_cls.name), "ss_classical_field");
    op_cls.n_slots = ML_SS_MAX_REGIONS;
    op_cls.topology_invariant = 1;
    op_cls.arch.in_dim = 1; op_cls.arch.raw_out_dim = 1;
    op_cls.arch.val_target_dim = 1; op_cls.arch.grad_target_dim = 0;
    op_cls.arch.head_kind = ML_HEAD_VECTOR;
    op_cls.arch.n_layers = 1;
    op_cls.arch.n_aux    = ML_SS_USER_AUX_COUNT;
    op_cls.arch.layers[0] = {ML_LAYER_DENSE, 1, 1, ML_ACT_LINEAR, 0, 0, 0, 0};
    op_cls.loss = {ML_LOSS_HUBER_ABS, 1.0, 0.1, 1.0, 0.0};
    op_cls.opt  = {ML_OPT_ADAM, 0.01, 0.0, 10.0};
    op_cls.gate = {1.0, 2.0, 4.0, 0.0, 0.05};

    g_ss_op_pot3d     = ml_engine_register_operator(op_pot, false);
    g_ss_op_torus     = ml_engine_register_operator(op_tor, false);
    g_ss_op_secular   = ml_engine_register_operator(op_sec, false);
    g_ss_op_classical = ml_engine_register_operator(op_cls, false);
    return (g_ss_op_pot3d >= 0 && g_ss_op_torus >= 0 &&
            g_ss_op_secular >= 0 && g_ss_op_classical >= 0);
}

bool ml_superstep_register_deploy_regions(MPI_Comm comm)
{
    (void)comm;
    for(int r = 0; r < ML_SS_MAX_REGIONS; r++) {g_ss_region_ids[r] = -1;}
#ifdef GIZMO_ML_STANDALONE_TEST
    return true;
#else
    if(g_ml_superstep_mode_param == 0) {return true;}
    const int pk = detect_fixed_pot_kind();
    g_ss_ctx.pot_kind = pk;
    g_ss_ctx.mode     = g_ml_superstep_mode_param;

    MlDeployGatePolicy pol{};
    pol.max_rel_residual      = 1.0e-2;
    if(g_ml_superstep_mode_param == 3 && pk == 1) {
        pol.max_energy_rel_err   = 1.0e-10;
        pol.max_momentum_rel_err = 1.0e-10;
    } else if(g_ml_superstep_mode_param == 3 && pk == 2) {
        /* Mode 3 on Rung 1b is the 1D spherical monopole ablation arm (deliberately misses 5% quadrupole!). */
        pol.max_energy_rel_err   = 1.0e-1;
        pol.max_momentum_rel_err = 1.0e-1;
    } else if(g_ml_superstep_mode_param == 2) {
        pol.max_energy_rel_err   = 5.0e-3;
        pol.max_momentum_rel_err = 5.0e-3;
    } else {
        pol.max_energy_rel_err   = (pk == 1) ? 1.0e-10 : 1.0e-4;
        pol.max_momentum_rel_err = (pk == 1) ? 1.0e-10 : 1.0e-4;
    }
    pol.max_mass_rel_err      = 1.0e-12;
    pol.max_window_dt         = 1.0e6;
    pol.k_shadow_passes       = (g_ml_superstep_mode_param == 1) ? 2 : 1;
    pol.max_consec_rejections = 3;
    pol.cooldown_min_steps    = 2;
    pol.cooldown_max_steps    = 64;
    pol.exterior_mode         = ML_EXTERIOR_NONE;
    pol.max_members_cap       = ML_SS_MAX_MEMBERS_PER_RANK;
    pol.max_snapshot_bytes    = ML_SS_MAX_MEMBERS_PER_RANK * (uint32_t)sizeof(MlSsMemberSnap);
    pol.max_scratch_bytes     = ML_SS_MAX_MEMBERS_PER_RANK * (uint32_t)sizeof(MlSsMemberProp);
    pol.default_multi_step    = 1;

    MlDeployAdapter ad{};
    ad.user_ctx               = &g_ss_ctx;
    ad.capture_snapshot       = ss_capture_snapshot;
    ad.propose_into_scratch   = ss_propose_into_scratch;
    ad.apply_scratch          = ss_apply_scratch;
    ad.restore_snapshot       = ss_restore_snapshot;
    ad.reduce_scratch_moments = ss_reduce_scratch_moments;
    ad.finalize_post_metrics  = ss_finalize_post_metrics;

    const int op_use = (g_ml_superstep_mode_param == 1) ? g_ss_op_torus : g_ss_op_classical;
    g_ss_region_ids[0] = ml_deploy_register_region("ss_core_0", op_use, 0, pol, ad);
    g_ss_ctx.region_id = g_ss_region_ids[0];
    return g_ss_region_ids[0] >= 0;
#endif
}

void ml_superstep_preflight_bytes(long long *dev_bytes, long long *pin_bytes)
{
    if(dev_bytes) {*dev_bytes = 0;}
    if(pin_bytes) {*pin_bytes = 0;}
}

bool ml_superstep_is_modeb_active(void) {return g_ss_modeb_active != 0;}
bool ml_superstep_tree_source_excluded(int i) {(void)i; return false;}
bool ml_superstep_is_window_open(void) {return g_ss_ctx.window_open != 0;}

bool ml_superstep_is_inflight_member(int i)
{
    if(!g_ss_ctx.window_open || i < 0 || i >= (int)g_ss_ctx.is_inflight.size()) {return false;}
    return g_ss_ctx.is_inflight[(size_t)i] != 0u;
}

bool ml_superstep_has_kick_suppression(int mode)
{
    return (mode == 0) ? (g_ss_ctx.has_opening_supp != 0) : (g_ss_ctx.has_closing_supp != 0);
}

bool ml_superstep_is_kick_suppressed(int i, int mode)
{
    if(i < 0) {return false;}
    if(mode == 0) {
        return g_ss_ctx.has_opening_supp && i < (int)g_ss_ctx.is_opening_suppressed.size() &&
               g_ss_ctx.is_opening_suppressed[(size_t)i] != 0u;
    }
    return g_ss_ctx.has_closing_supp && i < (int)g_ss_ctx.is_closing_suppressed.size() &&
           g_ss_ctx.is_closing_suppressed[(size_t)i] != 0u;
}

void ml_superstep_clear_closing_suppression(void)
{
    if(!g_ss_ctx.has_closing_supp && !g_ss_ctx.has_closing_supp_global) {return;}
    if(!g_ss_ctx.is_closing_suppressed.empty()) {
        std::fill(g_ss_ctx.is_closing_suppressed.begin(), g_ss_ctx.is_closing_suppressed.end(), 0u);
    }
    g_ss_ctx.closing_keys_local.clear();
    g_ss_ctx.has_closing_supp        = 0;
    g_ss_ctx.has_closing_supp_global = 0;
}

void ml_superstep_prepare_and_vote(const int *native_bins, int n_act)
{
#ifdef GIZMO_ML_STANDALONE_TEST
    (void)native_bins; (void)n_act;
#else
    g_ss_ctx.pending_b_cut = 0;
    if(g_ss_ctx.mode == 0 || g_ss_ctx.region_id < 0 || g_ss_ctx.window_open) {return;}

    /* Check global OOM / valid input agreement first. */
    int bad_loc = (n_act < 0) ? 1 : 0, bad_any = 0;
    MPI_Allreduce(&bad_loc, &bad_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(bad_any) {return;}

    /* Fixed-potential Mode A path (Modes 2 & 3 in Phase 3.1b; Mode 1 added in Phase 3.2). */
    if(g_ss_ctx.pot_kind == 0 || (g_ss_ctx.mode != 2 && g_ss_ctx.mode != 3)) {return;}

    /* Strict output clamp: All.Ti_Current + ti_step_cut < ti_cap */
    const integertime ti_cap = (All.Ti_nextoutput >= 0 && All.Ti_nextoutput < TIMEBASE)
                             ? All.Ti_nextoutput : TIMEBASE;
    if(ti_cap <= All.Ti_Current) {return;}

    /* Discover inner candidate members (r <= R_cut = 1.0) and exterior min bin (Mode A: zero exterior syncs). */
    constexpr double R_CUT = 1.0;
    int loc_min_in_bin  = TIMEBINS;
    int loc_min_ext_bin = TIMEBINS;
    int loc_n_in        = 0;

    /* Map active indices to native_bins quickly */
    std::vector<int> act_bin_by_p((size_t)NumPart, -1);
    for(int k = 0; k < n_act; k++) {
        const int i = ActiveParticleList[(size_t)k];
        act_bin_by_p[(size_t)i] = native_bins[k];
    }

    for(int i = 0; i < NumPart; i++) {
        const double r2 = P[i].Pos[0]*P[i].Pos[0] + P[i].Pos[1]*P[i].Pos[1] + P[i].Pos[2]*P[i].Pos[2];
        const int b = (act_bin_by_p[(size_t)i] >= 0) ? act_bin_by_p[(size_t)i] : P[i].TimeBin;
        if(r2 <= R_CUT * R_CUT) {
            if(act_bin_by_p[(size_t)i] >= 0) {
                if(b < loc_min_in_bin) {loc_min_in_bin = b;}
                loc_n_in++;
            } else {
                /* An inactive inner particle is already mid-step: treat as exterior sync constraint */
                if(b < loc_min_ext_bin) {loc_min_ext_bin = b;}
            }
        } else {
            if(b < loc_min_ext_bin) {loc_min_ext_bin = b;}
        }
    }

    int glob_min_in_bin = TIMEBINS, glob_min_ext_bin = TIMEBINS, glob_n_in = 0;
    MPI_Allreduce(&loc_min_in_bin,  &glob_min_in_bin,  1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_min_ext_bin, &glob_min_ext_bin, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_n_in,        &glob_n_in,        1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if(glob_n_in <= 0 || glob_min_in_bin >= TIMEBINS - 1) {return;}

    /* Choose largest synchronized active b_cut satisfying:
     *  - TimeBinActive[b_cut] == 1
     *  - b_cut <= glob_min_ext_bin (Mode A: zero exterior syncs on (t_0, t_1))
     *  - b_cut - glob_min_in_bin <= MLSuperstepMaxJumpBins
     *  - All.Ti_Current + ti_step_cut < ti_cap (strict output clamp!) */
    int b_hi = std::min(glob_min_ext_bin, std::min(TIMEBINS - 1, glob_min_in_bin + g_ml_superstep_max_jump_param));
    int b_cut = -1;
    for(int b = b_hi; b > glob_min_in_bin; b--) {
        if(!TimeBinActive[b]) {continue;}
        const integertime ts = GET_INTEGERTIME_FROM_TIMEBIN(b);
        if(ts > 0 && All.Ti_Current + ts < ti_cap) {
            b_cut = b;
            break;
        }
    }
    if(b_cut <= glob_min_in_bin) {return;}

    /* Collect local member list (active inner particles with native_bin < b_cut) */
    g_ss_ctx.member_indices.clear();
    g_ss_ctx.member_keys.clear();
    for(int k = 0; k < n_act; k++) {
        const int i = ActiveParticleList[(size_t)k];
        if(native_bins[k] >= b_cut) {continue;}
        const double r2 = P[i].Pos[0]*P[i].Pos[0] + P[i].Pos[1]*P[i].Pos[1] + P[i].Pos[2]*P[i].Pos[2];
        if(r2 <= R_CUT * R_CUT) {
            g_ss_ctx.member_indices.push_back(i);
            g_ss_ctx.member_keys.push_back(make_particle_key(i));
        }
    }

    const integertime ti_step_cut = GET_INTEGERTIME_FROM_TIMEBIN(b_cut);
    const double dt_phys = (double)ti_step_cut * All.Timebase_interval;
    if(!(dt_phys > 0.0) || !isfinite(dt_phys)) {return;}

    g_ss_ctx.eta_acc      = All.ErrTolIntAccuracy;
    g_ss_ctx.eps_soft_kdk = KERNEL_CORE_SIZE * All.ForceSoftening[1];
    if(!(g_ss_ctx.eps_soft_kdk > 0.0)) {g_ss_ctx.eps_soft_kdk = 1.0e-4;}

    long long ml_dc = 0, ml_rr = 0;
    ghost_exchange_topology_stamp(&ml_dc, &ml_rr);
    const uint64_t topo_ep = ml_engine_pack_topology_epoch(ml_dc, ml_rr);

    /* Ensure deterministic classical provider ss_classical_field is published through Engine 1 */
    if(!ensure_classical_field_published(MPI_COMM_WORLD, topo_ep)) {return;}

    if(!g_ss_ctx.fg_exec_ptr) {
        g_ss_ctx.fg_exec_ptr = std::make_unique<Kokkos::DefaultExecutionSpace>();
    }
    Kokkos::DefaultExecutionSpace *fg_exec_p = g_ss_ctx.fg_exec_ptr.get();
    const int rid = g_ss_ctx.region_id;
    MlDeployRegionStatus st{};
    if(!ml_deploy_get_region_status(rid, st)) {return;}
    if(st.state != ML_DEPLOY_READY) {
        if(!ml_deploy_sync_readiness(MPI_COMM_WORLD, rid, topo_ep)) {return;}
        (void)ml_deploy_get_region_status(rid, st);
        while(st.state == ML_DEPLOY_SHADOW_VERIFY) {
            if(!ml_deploy_shadow_step(MPI_COMM_WORLD, rid,
                                      g_ss_ctx.member_keys.empty() ? nullptr : g_ss_ctx.member_keys.data(),
                                      (int)g_ss_ctx.member_keys.size(), dt_phys, topo_ep,
                                      fg_exec_p, false)) {
                g_ss_ctx.stat_rejected++;
                return;
            }
            (void)ml_deploy_get_region_status(rid, st);
        }
        if(st.state != ML_DEPLOY_READY) {return;}
    }

    const uint64_t txn_id = g_ss_ctx.next_txn_id++;
    const auto t_v0 = std::chrono::steady_clock::now();
    (void)ml_deploy_begin_window(rid, txn_id,
                                 g_ss_ctx.member_keys.empty() ? nullptr : g_ss_ctx.member_keys.data(),
                                 (int)g_ss_ctx.member_keys.size(), dt_phys, /*multi_step=*/1,
                                 topo_ep, fg_exec_p, false);
    (void)ml_deploy_propose(rid);
    uint64_t gveto = 0ULL;
    const MlDeployVoteOutcome vo = ml_deploy_global_vote(MPI_COMM_WORLD, rid, &gveto);
    g_ss_ctx.stat_prop_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_v0).count();

    if(vo == ML_DEPLOY_VOTE_FATAL_RECOVERY) {
        gizmo_request_controlled_stop(7891, "ml_superstep: fatal recovery in global_vote",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:global_vote");
        return;
    }
    if(vo != ML_DEPLOY_VOTE_ACCEPTED) {
        g_ss_ctx.stat_rejected++;
        return;
    }

    /* Window ACCEPTED! Mark promoted members & arm opening-kick suppression for Pass 2. */
    g_ss_ctx.window_open   = 1;
    g_ss_ctx.open_txn_id   = txn_id;
    g_ss_ctx.pending_b_cut = b_cut;
    g_ss_ctx.open_ti_beg   = (int64_t)All.Ti_Current;
    g_ss_ctx.open_ti_end   = (int64_t)(All.Ti_Current + ti_step_cut);
    g_ss_ctx.open_dt_phys  = dt_phys;
    g_ss_ctx.stat_windows++;
    if(b_cut - glob_min_in_bin > g_ss_ctx.stat_max_jump) {
        g_ss_ctx.stat_max_jump = b_cut - glob_min_in_bin;
    }
    if((int)g_ss_ctx.is_opening_suppressed.size() < NumPart) {g_ss_ctx.is_opening_suppressed.assign((size_t)NumPart, 0u);}
    if((int)g_ss_ctx.is_inflight.size() < NumPart) {g_ss_ctx.is_inflight.assign((size_t)NumPart, 0u);}
    std::fill(g_ss_ctx.is_opening_suppressed.begin(), g_ss_ctx.is_opening_suppressed.end(), 0u);
    for(int i : g_ss_ctx.member_indices) {
        g_ss_ctx.is_opening_suppressed[(size_t)i] = 1u;
        g_ss_ctx.is_inflight[(size_t)i]           = 1u;
        g_ss_ctx.stat_promoted++;
    }
    g_ss_ctx.has_opening_supp = g_ss_ctx.member_indices.empty() ? 0 : 1;
#endif
}

int ml_superstep_maybe_promote_bin(int i, int native_bin)
{
    if(!g_ss_ctx.window_open || g_ss_ctx.pending_b_cut <= native_bin) {return 0;}
    if(i < 0 || i >= (int)g_ss_ctx.is_opening_suppressed.size()) {return 0;}
    return g_ss_ctx.is_opening_suppressed[(size_t)i] ? g_ss_ctx.pending_b_cut : 0;
}

void ml_superstep_arm_drift_after_opening_kick(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(!g_ss_ctx.window_open || !g_ss_ctx.has_opening_supp) {return;}
    /* Set exact chord drift velocity (x1 - x0) / dt_phys so GIZMO's drift moves members cleanly
     * inside [0, R_cut] without outgrowing domain bounds even at L=25, then apply exact (x1, v1) at t1. */
    const size_t n_mem = g_ss_ctx.member_indices.size();
    if(g_ss_ctx.pending_chord_vel.size() == n_mem * 3u) {
        for(size_t k = 0; k < n_mem; k++) {
            const int i = g_ss_ctx.member_indices[k];
            for(int d = 0; d < 3; d++) {
                P[i].Vel[d] = g_ss_ctx.pending_chord_vel[k * 3u + (size_t)d];
            }
        }
        gpu_particles_arena_invalidate();
    }
    std::fill(g_ss_ctx.is_opening_suppressed.begin(), g_ss_ctx.is_opening_suppressed.end(), 0u);
    g_ss_ctx.has_opening_supp = 0;
    g_ss_ctx.pending_b_cut    = 0;
#endif
}

void ml_superstep_close_due_windows(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(!g_ss_ctx.window_open) {return;}
    if((int64_t)All.Ti_Current < g_ss_ctx.open_ti_end) {return;}

    uint64_t gint = 0ULL;
    const MlDeployPollOutcome po = ml_deploy_poll_interrupt_or_commit(
        MPI_COMM_WORLD, g_ss_ctx.region_id, g_ss_ctx.open_txn_id, 0ULL, /*finish_window=*/true, &gint);
    if(po == ML_DEPLOY_POLL_FATAL_RECOVERY || po == ML_DEPLOY_POLL_PROTOCOL_ERROR) {
        gizmo_request_controlled_stop(7892, "ml_superstep: fatal recovery in close_due_windows",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:close_due_windows");
        return;
    }
    if(po == ML_DEPLOY_POLL_COMMITTED) {
#ifndef SELFGRAVITY_OFF
        TreeReconstructFlag = 1;
        gpu_step_sidx_invalidate();
#endif
    }
#endif
}

void ml_superstep_before_domain_decomp(uint64_t next_topo_epoch)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(!ml_deploy_on_topology_change(MPI_COMM_WORLD, next_topo_epoch)) {
        gizmo_request_controlled_stop(7893, "ml_superstep: fatal recovery in ml_deploy_on_topology_change",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:before_domain_decomp");
    }
#else
    (void)next_topo_epoch;
#endif
}

void ml_superstep_after_domain_decomp(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(!g_ss_ctx.has_closing_supp_global) {return;}
    /* Particles may have been reordered or migrated across MPI ranks by domain_Decomposition*().
     * Rebind closing-kick suppression strictly by invariant MlParticleKey across all ranks! */
    const int n_loc_u64 = (int)g_ss_ctx.closing_keys_local.size() * 3;
    std::vector<uint64_t> send_buf((size_t)n_loc_u64);
    for(size_t k = 0; k < g_ss_ctx.closing_keys_local.size(); k++) {
        send_buf[3u * k + 0u] = g_ss_ctx.closing_keys_local[k].id;
        send_buf[3u * k + 1u] = g_ss_ctx.closing_keys_local[k].id_child;
        send_buf[3u * k + 2u] = g_ss_ctx.closing_keys_local[k].id_gen;
    }
    std::vector<int> rcounts((size_t)NTask, 0), rdispls((size_t)NTask, 0);
    MPI_Allgather(&n_loc_u64, 1, MPI_INT, rcounts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int tot_u64 = 0;
    for(int r = 0; r < NTask; r++) {
        rdispls[(size_t)r] = tot_u64;
        tot_u64 += rcounts[(size_t)r];
    }
    std::vector<uint64_t> recv_buf((size_t)tot_u64);
    if(tot_u64 > 0) {
        MPI_Allgatherv(send_buf.empty() ? nullptr : send_buf.data(), n_loc_u64, MPI_UINT64_T,
                       recv_buf.data(), rcounts.data(), rdispls.data(), MPI_UINT64_T, MPI_COMM_WORLD);
    }
    const size_t n_glob = (size_t)(tot_u64 / 3);
    std::vector<MlParticleKey> all_keys(n_glob);
    for(size_t k = 0; k < n_glob; k++) {
        all_keys[k] = {recv_buf[3u * k + 0u], recv_buf[3u * k + 1u], recv_buf[3u * k + 2u]};
    }
    auto key_less = [](const MlParticleKey &a, const MlParticleKey &b) {
        if(a.id != b.id) {return a.id < b.id;}
        if(a.id_child != b.id_child) {return a.id_child < b.id_child;}
        return a.id_gen < b.id_gen;
    };
    std::sort(all_keys.begin(), all_keys.end(), key_less);

    g_ss_ctx.is_closing_suppressed.assign((size_t)NumPart, 0u);
    int n_matched = 0;
    for(int i = 0; i < NumPart; i++) {
        const MlParticleKey k = make_particle_key(i);
        if(std::binary_search(all_keys.begin(), all_keys.end(), k, key_less)) {
            g_ss_ctx.is_closing_suppressed[(size_t)i] = 1u;
            n_matched++;
        }
    }
    g_ss_ctx.has_closing_supp = (n_matched > 0) ? 1 : 0;
#endif
}

void ml_superstep_finalize(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(g_ss_ctx.finalized_once) {return;}
    g_ss_ctx.finalized_once = 1;
    if(g_ss_ctx.mode != 0) {
        unsigned long long loc_prom = (unsigned long long)g_ss_ctx.stat_promoted, tot_prom = 0;
        double max_prop_ms = 0.0;
        MPI_Allreduce(&loc_prom, &tot_prom, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&g_ss_ctx.stat_prop_ms, &max_prop_ms, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if(ThisTask == 0) {
            printf("ML_SUPERSTEP summary: mode=%d pot=%d windows=%llu committed=%llu rejected=%llu "
                   "promoted_parts=%llu max_jump_bins=%d propose_maxrank_ms=%.2f\n",
                   g_ss_ctx.mode, g_ss_ctx.pot_kind,
                   (unsigned long long)g_ss_ctx.stat_windows,
                   (unsigned long long)g_ss_ctx.stat_committed,
                   (unsigned long long)g_ss_ctx.stat_rejected,
                   tot_prom, g_ss_ctx.stat_max_jump, max_prop_ms);
            fflush(stdout);
        }
    }
    /* Release Kokkos execution space handle BEFORE Kokkos::finalize()! */
    g_ss_ctx.fg_exec_ptr.reset();
#endif
}

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool ml_superstep_self_test_all(MPI_Comm comm)
{
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    int ok = 1;

    /* 1. Lossless 64-bit identity finite round-trip (including NaN/Inf bit patterns!) */
    {
        MlModelIdentity orig{};
        orig.generation     = 0x7FF80000DEADBEEFULL;
        orig.topology_epoch = 0xFFF0000012345678ULL;
        orig.content_hash   = 0xFFFFFFFFFFFFFFFFULL;
        double enc[6] = {0};
        ml_ss_encode_identity(orig, enc);
        for(int i = 0; i < 6; i++) {if(!isfinite(enc[i])) {ok = 0;}}
        MlModelIdentity dec{};
        if(!ml_ss_decode_identity(enc, dec) ||
           dec.generation != orig.generation ||
           dec.topology_epoch != orig.topology_epoch ||
           dec.content_hash != orig.content_hash) {ok = 0;}
    }

    /* 2. Natural cubic spline + C^1 core splice + exact analytic global minimum over [0, R_cut] */
    {
        const double r_min = 0.01, r_max = 10.0, a_pl = 0.5;
        double knots[ML_SS_SPLINE_KNOTS];
        const double u0 = log(r_min), u1 = log(r_max);
        for(int k = 0; k < ML_SS_SPLINE_KNOTS; k++) {
            const double r = exp(u0 + (u1 - u0) * (double)k / (double)(ML_SS_SPLINE_KNOTS - 1));
            knots[k] = -1.0 / sqrt(r * r + a_pl * a_pl);
        }
        MlSsMonopoleSpline sp{};
        if(!ml_ss_spline_build(r_min, r_max, knots, sp)) {ok = 0;}
        const double pmin = ml_ss_spline_global_min(sp, 5.0);
        for(int j = 0; j <= 200; j++) {
            const double r = 5.0 * (double)j / 200.0;
            double p = 0, dp = 0, d2p = 0;
            ml_ss_spline_eval_d012(sp, r, p, dp, d2p);
            if(p < pmin - 1.0e-12) {ok = 0;}
        }
        double pl, dpl, d2pl, pr, dpr, d2pr;
        ml_ss_spline_eval_d012(sp, r_min * (1.0 - 1.0e-12), pl, dpl, d2pl);
        ml_ss_spline_eval_d012(sp, r_min, pr, dpr, d2pr);
        if(fabs(pl - pr) > 1.0e-10 || fabs(dpl - dpr) > 1.0e-8) {ok = 0;}
    }

    /* 3. Exact 3D Kepler propagator across e = 0, 5e-5, 1e-4, 2e-4, 0.85 over 10,000 orbits */
    {
        const double eccs[5] = {0.0, 5.0e-5, 1.0e-4, 2.0e-4, 0.85};
        const double gm = 1.0;
        for(int ie = 0; ie < 5; ie++) {
            const double e = eccs[ie];
            const double a = 0.25;
            const double rp = a * (1.0 - e);
            const double vp = sqrt(gm * (1.0 + e) / (a * (1.0 - e)));
            const double r0[3] = {rp, 0.0, 0.0};
            const double v0[3] = {0.0, vp * 0.8, vp * 0.6};
            const double T_orb = 6.283185307179586476925286766559 * sqrt(a * a * a / gm);
            const double dt = 10000.0 * T_orb;
            double r1[3], v1[3];
            if(!ml_ss_kepler_propagate_3d(gm, r0, v0, dt, r1, v1)) {ok = 0;}
            const double E0 = 0.5 * (v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2]) - gm / rp;
            const double r1n = sqrt(r1[0]*r1[0] + r1[1]*r1[1] + r1[2]*r1[2]);
            const double E1 = 0.5 * (v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2]) - gm / r1n;
            const double dE = fabs(E1 - E0) / fabs(E0);
            const double dr = sqrt((r1[0]-r0[0])*(r1[0]-r0[0]) + (r1[1]-r0[1])*(r1[1]-r0[1]) + (r1[2]-r0[2])*(r1[2]-r0[2])) / rp;
            if(!(dE < 1.0e-12) || !(dr < 1.0e-10)) {ok = 0;}
        }
    }

    /* 4. Operator registration (16 slots + dense-aux 64) & companion-identity rotation veto in Engine 2 */
    {
        ml_deploy_reset();
        ml_engine_release_generic_pools();
        ml_engine_reset_registry();
        ml_engine_dag_reset();
        if(!ml_superstep_register_operators(comm) || !ml_engine_alloc_generic_pools()) {ok = 0;}
        const uint64_t topo1 = ml_engine_pack_topology_epoch(1, 0);

        auto pub_op = [&](int op_id, int slot_id, uint64_t tok, uint64_t pgen, const double *aux_p) -> bool {
            MlOperatorSpec sp{};
            if(!ml_engine_get_operator_spec(op_id, sp)) {return false;}
            MlModelMeta mm{};
            mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 10.0; mm.topology_epoch = topo1;
            const int max_in = (int)(sizeof(mm.in_min) / sizeof(mm.in_min[0]));
            for(int d = 0; d < sp.arch.in_dim && d < max_in; d++) {mm.in_min[d] = -10.0; mm.in_max[d] = 10.0;}
            for(int d = 0; d < 3; d++) {mm.A_coord[d][d] = 1.0;}
            std::vector<double> par(sp.arch.n_params, 0.01 * (double)tok);
            int st_ok = 1;
            if(!ml_engine_set_slot_owner(op_id, slot_id, 0)) {st_ok = 0;}
            if(st_ok && rank == 0) {
                if(!ml_engine_stage_publish_candidate(op_id, slot_id, tok, pgen, topo1, mm,
                                                      aux_p, par.data(), nullptr, nullptr, 0u, 1u)) {st_ok = 0;}
            }
            int st_all = 0;
            MPI_Allreduce(&st_ok, &st_all, 1, MPI_INT, MPI_LAND, comm);
            return st_all != 0 && ml_engine_collective_publish(comm, topo1) == 1;
        };

        if(!pub_op(g_ss_op_pot3d, 0, 1ULL, 0ULL, nullptr)) {ok = 0;}
        if(!pub_op(g_ss_op_secular, 0, 2ULL, 0ULL, nullptr)) {ok = 0;}
        MlModelIdentity id_pot1{}, id_sec1{};
        if(!ml_engine_get_published_identity(g_ss_op_pot3d, 0, id_pot1) ||
           !ml_engine_get_published_identity(g_ss_op_secular, 0, id_sec1)) {ok = 0;}
        double tor_aux[ML_SS_USER_AUX_COUNT] = {0.0};
        ml_ss_encode_identity(id_pot1, &tor_aux[0]);
        ml_ss_encode_identity(id_sec1, &tor_aux[6]);
        if(!pub_op(g_ss_op_torus, 0, 3ULL, 0ULL, tor_aux)) {ok = 0;}

        struct CompCtx {
            int op_pot, op_sec;
            double x[2] = {1.0, 2.0};
        } cctx{g_ss_op_pot3d, g_ss_op_secular};
        MlDeployGatePolicy pol{};
        pol.k_shadow_passes = 1;
        pol.default_multi_step = 1;
        MlDeployAdapter ad{};
        ad.user_ctx = &cctx;
        ad.capture_snapshot = [](void *v, const MlParticleKey *, int n, void *b, size_t cap, size_t *ob, const void *) -> bool {
            CompCtx *c = static_cast<CompCtx *>(v);
            const size_t need = (size_t)n * sizeof(double);
            if(need > cap) {return false;}
            memcpy(b, c->x, need); *ob = need; return true;
        };
        ad.propose_into_scratch = [](void *v, const MlModelLease &lease, const MlParticleKey *, int n,
                                     double, int, void *b, size_t cap, MlDeployProposalReport &rep, const void *) -> bool {
            CompCtx *c = static_cast<CompCtx *>(v);
            rep = MlDeployProposalReport{};
            const size_t need = (size_t)n * sizeof(double);
            if(!lease.active || !lease.host_aux || lease.arch.n_aux < 12u || need > cap) {
                rep.valid = 1; rep.veto_mask = ML_DEPLOY_VETO_LEASE; return true;
            }
            MlModelIdentity exp_pot{}, exp_sec{};
            if(!ml_ss_decode_identity(&lease.host_aux[0], exp_pot) ||
               !ml_ss_decode_identity(&lease.host_aux[6], exp_sec)) {
                rep.valid = 1; rep.veto_mask = ML_DEPLOY_VETO_LEASE; return true;
            }
            MlModelLease lpot{}, lsec{};
            const bool p_ok = ml_engine_acquire_lease_pinned_raw(c->op_pot, 0, nullptr, exp_pot, lpot, true);
            const bool s_ok = p_ok && ml_engine_acquire_lease_pinned_raw(c->op_sec, 0, nullptr, exp_sec, lsec, true);
            if(s_ok) { (void)ml_engine_release_lease_raw(lsec, nullptr); }
            if(p_ok) { (void)ml_engine_release_lease_raw(lpot, nullptr); }
            if(!p_ok || !s_ok) {
                rep.valid = 1; rep.veto_mask = ML_DEPLOY_VETO_LEASE; return true;
            }
            memcpy(b, c->x, need);
            rep.valid = 1; rep.scratch_bytes_used = need; rep.eval_ms = 0.01;
            return true;
        };
        ad.apply_scratch = [](void *, const MlParticleKey *, int, const void *, size_t, const void *) -> bool {return true;};
        ad.restore_snapshot = [](void *, const MlParticleKey *, int, const void *, size_t, const void *) -> bool {return true;};

        const int rid = ml_deploy_register_region("ss_comp_test", g_ss_op_torus, 0, pol, ad);
        MlParticleKey k0{(uint64_t)(900 + rank), 0ULL, 0ULL};
        if(rid != 0 || !ml_deploy_finalize_registry(comm) || !ml_deploy_sync_readiness(comm, rid, topo1)) {ok = 0;}
        if(!ml_deploy_shadow_step_raw(comm, rid, &k0, 1, 0.01, topo1, nullptr, true)) {ok = 0;}
        if(!pub_op(g_ss_op_pot3d, 0, 4ULL, 1ULL, nullptr)) {ok = 0;}
        uint64_t gveto = 0;
        (void)ml_deploy_begin_window_raw(rid, 77ULL, &k0, 1, 0.01, 1, topo1, nullptr, true);
        (void)ml_deploy_propose(rid);
        const MlDeployVoteOutcome vo = ml_deploy_global_vote(comm, rid, &gveto);
        if(vo != ML_DEPLOY_VOTE_REJECTED || (gveto & ML_DEPLOY_VETO_LEASE) == 0ULL) {ok = 0;}

        if(!pub_op(g_ss_op_torus, 0, 5ULL, 1ULL, tor_aux)) {ok = 0;}
        if(!ml_deploy_sync_readiness(comm, rid, topo1)) {ok = 0;}
        if(ml_deploy_shadow_step_raw(comm, rid, &k0, 1, 0.01, topo1, nullptr, true)) {ok = 0;}
        MlDeployRegionStatus st{};
        if(!ml_deploy_get_region_status(rid, st) || (st.last_veto_mask & ML_DEPLOY_VETO_LEASE) == 0ULL) {ok = 0;}

        ml_deploy_reset();
        ml_engine_release_generic_pools();
        ml_engine_reset_registry();
        ml_engine_dag_reset();
    }

    int all_ok = 0;
    MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
    if(rank == 0) {printf("ML_SUPERSTEP_CORE_UNIT ok=%d\n", all_ok); fflush(stdout);}
    return all_ok == 1;
}
#endif
#endif /* ML_SUPERSTEP */
