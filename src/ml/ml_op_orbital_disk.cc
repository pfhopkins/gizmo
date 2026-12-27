/* ============================================================================
 * GIZMO-ML Orbital / Central-Potential / Vertical-Disk-Slab Problem-Class Module
 * (`src/ml/ml_op_orbital_disk.cc`)
 *
 * Compiled as a dedicated GPU_OBJ (`nvcc_wrapper` / HIP / OpenMP). Isolates all
 * orbital-potential, torus/secular action-angle, vertical disk-slab, and anchor
 * trajectory GPU kernels from the general super-stepping coordinator.
 * ============================================================================ */

#include <Kokkos_Core.hpp>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#ifndef GIZMO_ML_STANDALONE_TEST
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../core/timestep_functions.h"
#include "../mesh/kernel.h"
#include "../gravity/forcetree.h"
#endif

#include "ml_superstep.h"
#include "ml_op_orbital_disk.h"

/* Exact O(1)-in-L symplectic KDK + Strang COOL_DISK_BETA integrator for the 24-shell Vertical
 * Hydrostatic Virial Slab (R16 P0-2 + R17 fail-closed stability & attractor certification):
 *   H'' = -om^2 * H + (gamma - 1) * u / H + sw0_sq * H0^2 / H^3
 *   u'  = -(gamma - 1) * u * (H'/H) - (u - u_irr) * (om / beta)
 * Conserves E_slab = 0.5*vH^2 + 0.5*sw0_sq*(H0/H)^2 + 0.5*om^2*H^2 + u - Q_cool == const to O(ds^2).
 * NEVER clamps step count into leapfrog instability and NEVER snaps to (H_eq, 0) unless vertical
 * oscillations AND energy difference are certified < 1e-3; fails closed (vs.valid=0, returns false)
 * whenever step stability, finiteness, or E_slab+Q_cool closure (> 1%) cannot be guaranteed! */
bool ml_ss_evolve_disk_vert_slab_host(
    MlSsDiskVertSlab &vs, double dt_w, int beta_on, double beta_v, double u_irr, double u_min)
{
    if(!vs.valid || vs.n_shells <= 0 || vs.n_shells > ML_SS_VSHELLS) {return false;}
    if(!std::isfinite(dt_w) || dt_w < 0.0) {vs.valid = 0; return false;}
    vs.dt_solved = dt_w;
    const double gam1 = ML_SS_GAS_GAMMA - 1.0;
    constexpr int MAX_SLAB_STEPS = 400000;
    int shell_ok[ML_SS_VSHELLS];
    for(int b = 0; b < ML_SS_VSHELLS; b++) {shell_ok[b] = 1;}

    const int n_sh = vs.n_shells;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if(n_sh >= 4 && dt_w > 1.0e-30)
#endif
    for(int b = 0; b < n_sh; b++) {
        const double H0   = vs.H0[b];
        const double vH0  = vs.vH0[b];
        const double sw0  = (vs.sw0_sq[b] > 0.0) ? vs.sw0_sq[b] : 0.0;
        const double u0s  = (vs.u0_s[b] > u_min) ? vs.u0_s[b] : u_min;
        const double om   = vs.om_s[b];
        if(!(H0 > 1.0e-30) || !(om > 1.0e-30) || !std::isfinite(H0) || !std::isfinite(vH0) ||
           !std::isfinite(sw0) || !std::isfinite(u0s) || !std::isfinite(om)) {
            shell_ok[b] = 0;
            continue;
        }
        if(!(dt_w > 1.0e-30)) {
            vs.H1[b] = H0; vs.vH1[b] = vH0;
            vs.A_u[b] = vs.A_min[b] = 1.0; vs.B_u[b] = vs.B_min[b] = vs.C_q[b] = vs.D_q[b] = 0.0;
            continue;
        }
        const double sw_H02 = sw0 * H0 * H0;
        const double H_fl   = 1.0e-8 * H0;
        const double E0_b   = 0.5*vH0*vH0 + 0.5*sw0 + 0.5*om*om*H0*H0 + u0s;
        const bool   tab_cool   = (!beta_on || !(beta_v > 0.0)) && (vs.cool_rate[b] > 0.0);
        const bool   shell_cool = (beta_on && beta_v > 0.0) || tab_cool;
        const double eff_rate   = (beta_on && beta_v > 0.0) ? (om / beta_v) : vs.cool_rate[b];
        const double eff_ueq    = (beta_on && beta_v > 0.0) ? u_irr : std::max(u_min, vs.cool_ueq[b]);
        int steps_used = 0;
        bool b_ok = true;

        auto step_interval = [&](double dt_seg, double &H, double &vH, double &u,
                                 double &A, double &B, double &C, double &D,
                                 double &Amin, double &Bmin) -> bool {
            if(!(dt_seg > 1.0e-30)) {return true;}
            double t_s = 0.0;
            const double h_max = dt_seg / 200.0;
            while(t_s < dt_seg - 1.0e-15 * dt_seg) {
                if(steps_used >= MAX_SLAB_STEPS) {return false;}
                const double om_loc2 = om*om + ML_SS_GAS_GAMMA*gam1*std::max(u, eff_ueq)/(H*H) +
                                       3.0*sw_H02/(H*H*H*H);
                if(!std::isfinite(om_loc2) || !(om_loc2 > 0.0)) {return false;}
                double ds = 0.025 / sqrt(om_loc2);
                if(ds > h_max) {ds = h_max;}
                if(ds > dt_seg - t_s) {ds = dt_seg - t_s;}
                if(!(ds > 0.0) || !std::isfinite(ds)) {return false;}
                const double inv_c = shell_cool ? (ds * eff_rate) : 0.0;
                const double ec    = (inv_c > 0.0) ? exp(-inv_c) : 1.0;
                const double em1   = ec - 1.0;
                const double acc0 = -om*om*H + gam1*u / H + sw_H02 / (H*H*H);
                vH += 0.5 * ds * acc0;
                const double H_old = H;
                H = H + ds * vH;
                if(!(H > H_fl) || !std::isfinite(H) || !std::isfinite(vH)) {return false;}
                const double fac_ad = pow(H_old / H, gam1);
                const double fh = sqrt(fac_ad);
                const double a_s = fac_ad * ec;
                const double b_s = fh * (1.0 - ec) * eff_ueq;
                const double c_s = em1 * fh;
                const double d_s = -em1 * eff_ueq;
                C += c_s * A; D += c_s * B + d_s;
                B  = a_s * B + b_s; A *= a_s;
                u  = A * u0s + B;
                if(u < u_min) {u = u_min;}
                if(A * u0s + B < Amin * u0s + Bmin) {Amin = A; Bmin = B;}
                const double acc1 = -om*om*H + gam1*u / H + sw_H02 / (H*H*H);
                vH += 0.5 * ds * acc1;
                const double om_post2 = om*om + ML_SS_GAS_GAMMA*gam1*u/(H*H) + 3.0*sw_H02/(H*H*H*H);
                if(!std::isfinite(om_post2) || (ds * ds * om_post2 > 0.0625) || !std::isfinite(u) || !std::isfinite(vH)) {
                    return false;
                }
                t_s += ds;
                steps_used++;
            }
            return true;
        };

        double H = H0, vH = vH0, u = u0s;
        double A = 1.0, B = 0.0, C = 0.0, D = 0.0, Amin = 1.0, Bmin = 0.0;
        if(shell_cool) {
            const double q_b   = gam1 * eff_ueq;
            const double H_eq2 = 0.5 * (q_b + sqrt(q_b * q_b + 4.0 * om * om * sw_H02)) / (om * om);
            const double H_eq  = sqrt(H_eq2 > 1.0e-30 ? H_eq2 : 1.0e-30);
            const double E_eq  = 0.5 * sw_H02 / (H_eq * H_eq) + 0.5 * om * om * H_eq * H_eq + eff_ueq;
            double t_rem = dt_w;
            const double dt_chunk = 50.0 / om;
            while(t_rem > 1.0e-30 && b_ok) {
                const double dt_s = (t_rem > dt_chunk) ? dt_chunk : t_rem;
                if(!step_interval(dt_s, H, vH, u, A, B, C, D, Amin, Bmin)) {
                    b_ok = false;
                    break;
                }
                t_rem -= dt_s;
                if(t_rem > 1.0e-30) {
                    const double rel_H   = fabs(H - H_eq) / (H_eq + 1.0e-30);
                    const double rel_v   = fabs(vH) / (om * H_eq + 1.0e-30);
                    const double rel_u   = fabs(u - eff_ueq) / (eff_ueq + u_min + 1.0e-30);
                    const double E_cur   = 0.5*vH*vH + 0.5*sw_H02/(H*H) + 0.5*om*om*H*H + u;
                    const double dE_snap = fabs(E_cur - E_eq) / (fabs(E_eq) + eff_ueq + 1.0e-30);
                    if(rel_H < 1.0e-3 && rel_v < 1.0e-3 && rel_u < 1.0e-3 && dE_snap < 1.0e-3) {
                        const double ec_t  = exp(-t_rem * eff_rate);
                        const double em1_t = ec_t - 1.0;
                        C += em1_t * A; D += em1_t * (B - eff_ueq);
                        B  = ec_t * B + (1.0 - ec_t) * eff_ueq;
                        A *= ec_t;
                        H  = H_eq;
                        vH = 0.0;
                        u  = A * u0s + B;
                        if(u < u_min) {u = u_min;}
                        if(A * u0s + B < Amin * u0s + Bmin) {Amin = A; Bmin = B;}
                        t_rem = 0.0;
                    }
                }
            }
        } else if(om * dt_w > 60.0) {
            const double acc_init = -om*om*H0 + gam1*u0s/H0 + sw_H02/(H0*H0*H0);
            if(fabs(vH0) <= 1.0e-12 * om * H0 && fabs(acc_init) <= 1.0e-12 * om * om * H0) {
                /* Exact hydrostatic equilibrium fixed point */
            } else {
                auto find_period = [&](double c_step, double &T_out) -> bool {
                    const double ds_p_max = (ML_SS_TWO_PI / om) / (160.0 * (0.025 / c_step));
                    double Hp = H0, vHp = vH0, up = u0s, t_p = 0.0;
                    int n_turn = 0;
                    double t_turn0 = 0.0;
                    T_out = 0.0;
                    for(int s = 0; s < 200000; s++) {
                        const double om_pre2 = om*om + ML_SS_GAS_GAMMA*gam1*up/(Hp*Hp) + 3.0*sw_H02/(Hp*Hp*Hp*Hp);
                        if(!std::isfinite(om_pre2) || !(om_pre2 > 0.0)) {return false;}
                        double ds_p = c_step / sqrt(om_pre2);
                        if(ds_p > ds_p_max) {ds_p = ds_p_max;}
                        const double vp_prev = vHp;
                        const double a0p = -om*om*Hp + gam1*up / Hp + sw_H02 / (Hp*Hp*Hp);
                        vHp += 0.5 * ds_p * a0p;
                        const double Ho = Hp;
                        Hp = Hp + ds_p * vHp;
                        if(!(Hp > H_fl) || !std::isfinite(Hp)) {return false;}
                        up *= pow(Ho / Hp, gam1);
                        const double a1p = -om*om*Hp + gam1*up / Hp + sw_H02 / (Hp*Hp*Hp);
                        vHp += 0.5 * ds_p * a1p;
                        const double om_lp2 = om*om + ML_SS_GAS_GAMMA*gam1*up/(Hp*Hp) + 3.0*sw_H02/(Hp*Hp*Hp*Hp);
                        if(!std::isfinite(om_lp2) || ds_p * ds_p * om_lp2 > 0.0625) {return false;}
                        t_p += ds_p;
                        if((vp_prev > 0.0 && vHp <= 0.0) || (vp_prev < 0.0 && vHp >= 0.0)) {
                            const double frac = fabs(vp_prev) / (fabs(vp_prev) + fabs(vHp) + 1.0e-30);
                            const double t_ex = (t_p - ds_p) + frac * ds_p;
                            if(n_turn == 0) {t_turn0 = t_ex;}
                            else if(n_turn == 2) {T_out = t_ex - t_turn0; return true;}
                            n_turn++;
                        }
                    }
                    return false;
                };
                double T_coarse = 0.0, T_H = 0.0;
                const double T_lo = 0.25 * ML_SS_PI / om, T_hi = 4.0 * ML_SS_PI / om;
                if(!find_period(0.025, T_coarse) || !find_period(0.0125, T_H) ||
                   !(T_H > T_lo && T_H < T_hi) || !(T_coarse > T_lo && T_coarse < T_hi)) {
                    b_ok = false;
                } else {
                    const double rel_T_err = fabs(T_H - T_coarse) / (3.0 * T_H);
                    const double n_periods = dt_w / T_H;
                    if(!std::isfinite(rel_T_err) || rel_T_err * n_periods > 0.05) {
                        b_ok = false;
                    } else {
                        const double dt_fold = fmod(dt_w, T_H);
                        if(!step_interval(dt_fold, H, vH, u, A, B, C, D, Amin, Bmin)) {
                            b_ok = false;
                        }
                    }
                }
            }
        } else {
            if(!step_interval(dt_w, H, vH, u, A, B, C, D, Amin, Bmin)) {
                b_ok = false;
            }
        }
        if(b_ok) {
            const double E1_b  = 0.5*vH*vH + 0.5*sw_H02/(H*H) + 0.5*om*om*H*H + u;
            const double Q1_b  = C * u0s + D;
            const double dE_cl = fabs((E1_b - E0_b) - Q1_b) / (fabs(E0_b) + fabs(E1_b) + fabs(Q1_b) + u_irr + 1.0e-12);
            if(!std::isfinite(dE_cl) || dE_cl > 1.0e-2) {b_ok = false;}
        }
        if(!b_ok) {
            shell_ok[b] = 0;
        } else {
            vs.H1[b]    = H;
            vs.vH1[b]   = vH;
            vs.A_u[b]   = A;
            vs.B_u[b]   = B;
            vs.C_q[b]   = C;
            vs.D_q[b]   = D;
            vs.A_min[b] = Amin;
            vs.B_min[b] = Bmin;
        }
    }
    for(int b = 0; b < n_sh; b++) {
        if(!shell_ok[b]) {vs.valid = 0; return false;}
    }
    return true;
}

/* ============================================================================
 * Host Wrappers for Spline Build, Eval, Global Min, & Kepler Propagator
 * ============================================================================ */

bool ml_ss_spline_build_ex(double M_c, double eps_c, double r_min, double r_max,
                           const double phi_res_knots[ML_SS_SPLINE_KNOTS], MlSsMonopoleSpline &out)
{
    out = MlSsMonopoleSpline{};
    if(!phi_res_knots || !isfinite(M_c) || !isfinite(eps_c) || M_c < 0.0 || eps_c < 0.0 ||
       !isfinite(r_min) || !isfinite(r_max) || !(r_min > 0.0) || !(r_max > r_min)) {
        return false;
    }
    constexpr int K = ML_SS_SPLINE_KNOTS;
    for(int k = 0; k < K; k++) {
        if(!isfinite(phi_res_knots[k])) {return false;}
        out.y[k] = phi_res_knots[k];
        out.m[k] = 0.0;
    }
    out.M_c   = M_c;
    out.eps_c = eps_c;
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

    /* Deterministically derive C^2 shifted-pole exterior tail -A/(r+B) from spline slope near r_max */
    const double f1_end = (out.y[K - 1] - out.y[K - 2]) / out.du + (out.du / 6.0) * (out.m[K - 2] + 2.0 * out.m[K - 1]);
    const double f1_pre = (out.y[K - 2] - out.y[K - 3]) / out.du + (out.du / 6.0) * (out.m[K - 3] + 2.0 * out.m[K - 2]);
    out.ext_A = 0.0;
    out.ext_B = 0.0;
    if(f1_end > 1.0e-15 && f1_pre > 1.0e-15) {
        double s_log = (log(f1_end) - log(f1_pre)) / out.du;
        if(s_log < -0.999) {s_log = -0.999;}
        if(s_log >  0.90)  {s_log =  0.90;}
        const double r_ref = exp(out.u_max - 0.5 * out.du);
        const double B = (s_log <= -0.998) ? 0.0 : (r_ref * (1.0 + s_log) / (1.0 - s_log));
        out.ext_B = (B > 0.0 && isfinite(B)) ? B : 0.0;
        out.ext_A = f1_end * (r_max + out.ext_B) * (r_max + out.ext_B) / r_max;
    }

    out.valid       = isfinite(out.core_phi0) && isfinite(out.core_c0) ? 1 : 0;
    return out.valid != 0;
}

bool ml_ss_spline_build(double r_min, double r_max, const double phi_knots[ML_SS_SPLINE_KNOTS],
                        MlSsMonopoleSpline &out)
{
    return ml_ss_spline_build_ex(0.0, 0.0, r_min, r_max, phi_knots, out);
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

namespace {

struct MlSsAncSolveWs
{
    using V6  = Kokkos::View<double *[6], Kokkos::DefaultExecutionSpace>;
    using V16 = Kokkos::View<double[16],  Kokkos::DefaultExecutionSpace>;
    using V3  = Kokkos::View<double *[3], Kokkos::DefaultExecutionSpace>;
    using V1I = Kokkos::View<int[1],      Kokkos::DefaultExecutionSpace>;

    V6  d_st, d_st_nxt;
    V16 d_seg_sum;
    V3  d_seg_sub;
    V1I d_seg_unr, d_bad;
    using VI = Kokkos::View<int *, Kokkos::DefaultExecutionSpace>;
    VI  d_need_kdk, d_kidx;
    V16::HostMirror h_seg_sum;
    V3::HostMirror  h_seg_sub;
    V1I::HostMirror h_seg_unr, h_bad;
    bool fixed_init = false;

    void ensure_gas_kdk(int n_loc)
    {
        const int n_req = (n_loc > 0) ? n_loc : 1;
        if((int)d_need_kdk.extent(0) < n_req || (int)d_kidx.extent(0) < n_req) {
            VI t_need("ml_ss_need_kdk", n_req);
            VI t_kidx("ml_ss_kdk_idx",  n_req);
            d_need_kdk = std::move(t_need);
            d_kidx     = std::move(t_kidx);
        }
    }

    void ensure(int n_alloc, int n_sub_seg)
    {
        if(!fixed_init) {
            V16 t_sum("ml_ss_anc_seg_sum");
            V1I t_unr("ml_ss_anc_seg_unr");
            V1I t_bad("ml_ss_anc_kdk_bad");
            auto th_sum = Kokkos::create_mirror_view(t_sum);
            auto th_unr = Kokkos::create_mirror_view(t_unr);
            auto th_bad = Kokkos::create_mirror_view(t_bad);
            d_seg_sum  = std::move(t_sum); h_seg_sum = std::move(th_sum);
            d_seg_unr  = std::move(t_unr); h_seg_unr = std::move(th_unr);
            d_bad      = std::move(t_bad); h_bad     = std::move(th_bad);
            fixed_init = true;
        }
        if((int)d_st.extent(0) < n_alloc || (int)d_st_nxt.extent(0) < n_alloc) {
            V6 t_st("ml_ss_anc_st", n_alloc);
            V6 t_nx("ml_ss_anc_st_nxt", n_alloc);
            d_st     = std::move(t_st);
            d_st_nxt = std::move(t_nx);
        }
        if((int)d_seg_sub.extent(0) < n_sub_seg || (int)h_seg_sub.extent(0) < n_sub_seg) {
            V3 t_sub("ml_ss_anc_seg_sub", n_sub_seg);
            auto th_sub = Kokkos::create_mirror_view(t_sub);
            d_seg_sub = std::move(t_sub);
            h_seg_sub = std::move(th_sub);
        }
    }
};

static std::unique_ptr<MlSsAncSolveWs> g_anc_ws;
static int g_anc_fence_faulted = 0;

} /* anonymous namespace */

bool ml_op_orbital_disk_has_fatal_fence_fault(void)
{
    return (g_anc_fence_faulted != 0);
}

void ml_op_orbital_disk_finalize(void)
{
    if(g_anc_fence_faulted) {
        bool drain_ok = true;
        try { Kokkos::fence(); } catch(...) { drain_ok = false; }
        if(drain_ok) {g_anc_fence_faulted = 0;}
    }
    if(!g_anc_fence_faulted) {g_anc_ws.reset();}
}

/* Choose Nyquist-resolved partial-segment sub-grid M_grid (multiple of NSEG=32, in [128, 4096])
 * from the global shortest orbital period T_min (4 samples per shortest period!), paired with an
 * unconditional per-particle triangle bound for any super-fast unresolved tail T_k < 4*dt_w/M_grid
 * (R14 P0-1: zero multi-frequency cancellation kernel at ANY L = 10..30+!). */
int ml_ss_choose_anchor_subgrid_collective(
    MPI_Comm comm, const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *[9], Kokkos::DefaultExecutionSpace> &d_mem,
    int n_other_local, const double r0_bh[3], double m_bh, double G_const, double h_bh, double dt_w)
{
    constexpr int NSEG = ML_SS_ANC_KNOTS - 1;
    constexpr int M_MIN = 4 * NSEG;     /* 128 */
    constexpr int M_MAX = 192 * NSEG;   /* 6144 */
    if(!(dt_w > 1.0e-30) || !(m_bh > 0.0) || !(G_const > 0.0)) {return M_MIN;}
    double loc_om_max = 0.0;
    const double r0b0 = r0_bh[0], r0b1 = r0_bh[1], r0b2 = r0_bh[2];
    int sub_loc = 1;
    if(n_other_local > 0) {
        try {
            Kokkos::parallel_reduce("ml_ss_anc_ommax",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_other_local),
                KOKKOS_LAMBDA(const int k, double &om_mx) {
                    const double mk = d_mem(k, 6), hk = d_mem(k, 7);
                    if(!(mk > 0.0)) {return;}
                    const double dx = d_mem(k, 0) - r0b0, dy = d_mem(k, 1) - r0b1, dz = d_mem(k, 2) - r0b2;
                    const double hij = (h_bh > hk) ? h_bh : hk;
                    const double r2  = dx*dx + dy*dy + dz*dz;
                    const double r_u = sqrt(r2 + (0.25 * hij) * (0.25 * hij));
                    const double om_soft2 = G_const * m_bh * ml_ss_soft_dphi_dr_over_r_dev(r2, hij);
                    const double om_un2   = (r_u > 1.0e-12) ? (G_const * m_bh / (r_u * r_u * r_u)) : 0.0;
                    const double om2 = (om_un2 > om_soft2) ? om_un2 : om_soft2;
                    const double om  = (om2 > 0.0 && isfinite(om2)) ? sqrt(om2) : 0.0;
                    if(om > om_mx) {om_mx = om;}
                }, Kokkos::Max<double>(loc_om_max));
        } catch(...) {
            sub_loc = 0;
        }
    }
    int sub_f_loc = 1;
    try { exec.fence(); } catch(...) { sub_f_loc = 0; }
    int sub_f_all = 0;
    MPI_Allreduce(&sub_f_loc, &sub_f_all, 1, MPI_INT, MPI_LAND, comm);
    if(!sub_f_all) {g_anc_fence_faulted = 1; return -1;}
    int sub_all = 0;
    MPI_Allreduce(&sub_loc, &sub_all, 1, MPI_INT, MPI_LAND, comm);
    if(!sub_all) {return -1;}
    double glob_om_max = 0.0;
    MPI_Allreduce(&loc_om_max, &glob_om_max, 1, MPI_DOUBLE, MPI_MAX, comm);
    if(!(glob_om_max > 1.0e-18) || !std::isfinite(glob_om_max)) {return M_MIN;}
    const double T_min = ML_SS_TWO_PI / glob_om_max;
    /* 6.0x Nyquist margin (1.5x above the 4*h_sub kernel cutoff) prevents apoapse eccentric
     * particles (a < r0 => om_r > om(r0)) from spilling into the unresolved triangle tail! */
    const double raw_m = ceil(6.0 * dt_w / T_min);
    int m_use = (raw_m >= (double)M_MAX) ? M_MAX : (int)raw_m;
    if(m_use < M_MIN) {m_use = M_MIN;}
    m_use = ((m_use + NSEG - 1) / NSEG) * NSEG;
    if(m_use > M_MAX) {m_use = M_MAX;}
    return m_use;
}

/* Multi-member segment-by-segment coupled moving-anchor KDK solver (shared CPU/GPU production code):
 * Time-marches ALL non-BH members and the live anchor BH forward together across 32 uniform segments
 * [t_m, t_{m+1}] using an O(h_seg^3) Taylor predictor + local segment Picard iteration (contraction
 * factor ~ 0.5*(M_other/m_bh)*(Omega*h_seg)^2 << 1, unconditionally convergent even over multiple
 * orbits!), producing exact 33 cubic-Hermite knots + 32-segment composite-trapezoid anchor work! */
bool ml_ss_solve_coupled_anchor_traj_kdk_collective(
    MPI_Comm comm, const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *[9], Kokkos::DefaultExecutionSpace> &d_mem, /* r0[3], v0[3], mass, h_soft, is_gas */
    int n_other_local,
    const double r0_bh[3], const double v0_bh[3], double m_bh, double h_bh,
    double G_const, double dt_w, double kdk_fac, double r_min_ref,
    const MlSsMonopoleSpline &sp_grav, const MlSsPot3dShells &sh_grav,
    const MlSsMonopoleSpline &sp_gas,  const MlSsPot3dShells &sh_gas,
    int has_gas_pot, int max_picard,
    MlSsAnchorTraj &traj_out,
    double r_cut_cert,
    bool force_kdk_mode)
{
    traj_out = MlSsAnchorTraj{};
    {
        int ff_loc = g_anc_fence_faulted ? 1 : 0, ff_any = 0;
        MPI_Allreduce(&ff_loc, &ff_any, 1, MPI_INT, MPI_LOR, comm);
        if(ff_any) {g_anc_fence_faulted = 1; return false;}
    }
    if(!(m_bh > 0.0) || !(dt_w >= 0.0) || !std::isfinite(dt_w) || !std::isfinite(m_bh)) {return false;}
    const double r_ref = (r_min_ref > 1.0e-5) ? r_min_ref : 1.0e-3;
    const double v_ref = sqrt(std::max(1.0e-12, G_const * m_bh / r_ref));
    const double v_cut = sqrt(std::max(1.0e-12, G_const * m_bh / std::max(r_cut_cert, r_ref)));
    traj_out.active    = 1;
    traj_out.dt_span   = dt_w;
    traj_out.r_min_ref = r_ref;
    constexpr int NSEG = ML_SS_ANC_KNOTS - 1;
    for(int d = 0; d < 3; d++) {
        traj_out.r[0][d] = r0_bh[d];
        traj_out.v[0][d] = v0_bh[d];
    }
    if(!(dt_w > 1.0e-30)) {
        for(int m = 1; m < ML_SS_ANC_KNOTS; m++) {
            for(int d = 0; d < 3; d++) {traj_out.r[m][d] = r0_bh[d]; traj_out.v[m][d] = v0_bh[d];}
        }
        traj_out.use_kdk_mode = force_kdk_mode ? 1 : 0;
        traj_out.work_coupled = 0.0;
        traj_out.work_valid   = 1;
        return true;
    }

    const int M_grid = ml_ss_choose_anchor_subgrid_collective(
        comm, exec, d_mem, n_other_local, r0_bh, m_bh, G_const, h_bh, dt_w);
    if(M_grid <= 0) {
        traj_out = MlSsAnchorTraj{};
        return false;
    }
    const int n_sub_seg = M_grid / NSEG;
    const int n_alloc = std::max(1, n_other_local);
    std::vector<double> all_sub_j, seg_sub_loc, seg_sub_glob, rg_pts;
    int alloc_loc = 1;
    try {
        if(!g_anc_ws) {g_anc_ws = std::make_unique<MlSsAncSolveWs>();}
        g_anc_ws->ensure(n_alloc, n_sub_seg);
        all_sub_j.assign((size_t)M_grid * 3u, 0.0);
        seg_sub_loc.assign((size_t)n_sub_seg * 3u, 0.0);
        seg_sub_glob.assign((size_t)n_sub_seg * 3u, 0.0);
        rg_pts.assign((size_t)(M_grid + 1) * 3u, 0.0);
    } catch(...) {
        alloc_loc = 0;
    }
    int alloc_all = 0;
    MPI_Allreduce(&alloc_loc, &alloc_all, 1, MPI_INT, MPI_LAND, comm);
    if(!alloc_all) {
        traj_out = MlSsAnchorTraj{};
        return false;
    }
    MlSsAncSolveWs &aws = *g_anc_ws;
    auto &d_st       = aws.d_st;
    auto &d_st_nxt   = aws.d_st_nxt;
    auto d_seg_sum   = aws.d_seg_sum;
    auto d_seg_sub   = Kokkos::subview(aws.d_seg_sub, std::make_pair(0, n_sub_seg), Kokkos::ALL);
    auto d_seg_unr   = aws.d_seg_unr;
    auto d_bad       = aws.d_bad;
    auto h_seg_sum   = aws.h_seg_sum;
    auto h_seg_sub   = Kokkos::subview(aws.h_seg_sub, std::make_pair(0, n_sub_seg), Kokkos::ALL);
    auto h_seg_unr   = aws.h_seg_unr;
    auto h_bad       = aws.h_bad;

    auto anc_fence_and_vote = [&](int launch_ok) -> bool {
        int f_loc = 1;
        try { exec.fence(); } catch(...) { f_loc = 0; }
        int f_all = 0;
        MPI_Allreduce(&f_loc, &f_all, 1, MPI_INT, MPI_LAND, comm);
        if(!f_all) {
            g_anc_fence_faulted = 1;
            return false;
        }
        int l_all = 0;
        MPI_Allreduce(&launch_ok, &l_all, 1, MPI_INT, MPI_LAND, comm);
        return (l_all != 0);
    };

    /* Initialize d_st from d_mem and compute exact initial self-excluded anchor acceleration g_bh(0) */
    int init_loc = 1;
    try {
        Kokkos::deep_copy(exec, d_seg_sum, 0.0);
        const double r0b0 = r0_bh[0], r0b1 = r0_bh[1], r0b2 = r0_bh[2];
        if(n_other_local > 0) {
            Kokkos::parallel_for("ml_ss_anc_init",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_other_local),
                KOKKOS_LAMBDA(const int k) {
                    for(int c6 = 0; c6 < 6; c6++) {d_st(k, c6) = d_mem(k, c6);}
                    const double mk = d_mem(k, 6), hk = d_mem(k, 7);
                    if(!(mk > 0.0)) {return;}
                    const double hij = (h_bh > hk) ? h_bh : hk;
                    const double dx = d_mem(k, 0) - r0b0, dy = d_mem(k, 1) - r0b1, dz = d_mem(k, 2) - r0b2;
                    const double df = G_const * mk * ml_ss_soft_dphi_dr_over_r_dev(dx*dx + dy*dy + dz*dz, hij);
                    Kokkos::atomic_add(&d_seg_sum(6), dx * df);
                    Kokkos::atomic_add(&d_seg_sum(7), dy * df);
                    Kokkos::atomic_add(&d_seg_sum(8), dz * df);
                });
        }
        Kokkos::deep_copy(exec, h_seg_sum, d_seg_sum);
    } catch(...) {
        init_loc = 0;
    }
    if(!anc_fence_and_vote(init_loc)) {
        traj_out = MlSsAnchorTraj{};
        return false;
    }
    double loc_g0[3] = {h_seg_sum(6), h_seg_sum(7), h_seg_sum(8)}, g_bh_a[3] = {0.0, 0.0, 0.0};
    MPI_Allreduce(loc_g0, g_bh_a, 3, MPI_DOUBLE, MPI_SUM, comm);

    double rb_a[3] = {r0_bh[0], r0_bh[1], r0_bh[2]};
    double vb_a[3] = {v0_bh[0], v0_bh[1], v0_bh[2]};
    double work_tot = 0.0, max_disp = 0.0, max_dv = 0.0;
    double g_imp[3] = {0.0, 0.0, 0.0}, r_gimp[3] = {0.0, 0.0, 0.0};
    double r_gimp_k[ML_SS_ANC_KNOTS][3] = {{0.0}};
    double dv_grav_max = 0.0;
    int any_unres_kdk = 0;
    const double dt_seg = dt_w / (double)NSEG;
    const int n_iters = (max_picard > 0) ? std::max(max_picard, 12) : 12;

    for(int seg = 0; seg < NSEG; seg++) {
        const double h_seg = (seg + 1 == NSEG) ? (dt_w - (double)seg * dt_seg) : dt_seg;
        const double h_sub = h_seg / (double)n_sub_seg;
        double rb_b[3], vb_b[3];
        for(int d = 0; d < 3; d++) {
            rb_b[d] = rb_a[d] + vb_a[d] * h_seg + 0.5 * g_bh_a[d] * h_seg * h_seg;
            vb_b[d] = vb_a[d] + g_bh_a[d] * h_seg;
        }
        bool seg_conv = false;
        double g_bh_b[3] = {0.0, 0.0, 0.0};
        double work_seg_fine = 0.0;
        double gimp_seg_fine[3] = {0.0, 0.0, 0.0};
        double rgimp_seg_fine[3] = {0.0, 0.0, 0.0};
        int seg_unr_glob = 0;

        for(int it = 0; it < n_iters; it++) {
            int it_loc = 1;
            try {
                Kokkos::deep_copy(exec, d_seg_sum, 0.0);
                Kokkos::deep_copy(exec, d_seg_sub, 0.0);
                Kokkos::deep_copy(exec, d_seg_unr, 0);
                Kokkos::deep_copy(exec, d_bad, 0);
                const double ra0 = rb_a[0], ra1 = rb_a[1], ra2 = rb_a[2];
                const double va0 = vb_a[0], va1 = vb_a[1], va2 = vb_a[2];
                const double rb0 = rb_b[0], rb1 = rb_b[1], rb2 = rb_b[2];
                const double vb0 = vb_b[0], vb1 = vb_b[1], vb2 = vb_b[2];
                if(n_other_local > 0) {
                    Kokkos::parallel_for("ml_ss_anc_seg_kdk",
                    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_other_local),
                    KOKKOS_LAMBDA(const int k) {
                        const double mk   = d_mem(k, 6);
                        const double hk   = d_mem(k, 7);
                        const int is_g    = (has_gas_pot != 0 && d_mem(k, 8) > 0.5) ? 1 : 0;
                        const double hij  = (h_bh > hk) ? h_bh : hk;
                        const double r_a[3] = {d_st(k, 0), d_st(k, 1), d_st(k, 2)};
                        const double v_a[3] = {d_st(k, 3), d_st(k, 4), d_st(k, 5)};
                        if(!(mk > 0.0)) {
                            for(int c6 = 0; c6 < 6; c6++) {d_st_nxt(k, c6) = d_st(k, c6);}
                            return;
                        }
                        auto eval_rb_seg = [&](double tau, double out[3]) {
                            double u = (h_seg > 1.0e-30) ? (tau / h_seg) : 1.0;
                            if(u < 0.0) {u = 0.0;}
                            if(u > 1.0) {u = 1.0;}
                            const double u2 = u * u, u3 = u2 * u;
                            const double h00 =  2.0*u3 - 3.0*u2 + 1.0;
                            const double h10 =  u3 - 2.0*u2 + u;
                            const double h01 = -2.0*u3 + 3.0*u2;
                            const double h11 =  u3 - u2;
                            out[0] = h00*ra0 + h10*h_seg*va0 + h01*rb0 + h11*h_seg*vb0;
                            out[1] = h00*ra1 + h10*h_seg*va1 + h01*rb1 + h11*h_seg*vb1;
                            out[2] = h00*ra2 + h10*h_seg*va2 + h01*rb2 + h11*h_seg*vb2;
                        };
                        double r1[3] = {r_a[0], r_a[1], r_a[2]};
                        double v1[3] = {v_a[0], v_a[1], v_a[2]};
                        double rbc[3] = {ra0, ra1, ra2};
                        double phi_t = 0.0, a[3] = {0.0, 0.0, 0.0};
                        if(is_g) {
                            ml_ss_eval_learned_3d_dev(sp_gas, sh_gas, r1[0]-rbc[0], r1[1]-rbc[1], r1[2]-rbc[2], phi_t, a);
                        } else {
                            ml_ss_eval_learned_3d_dev(sp_grav, sh_grav, r1[0]-rbc[0], r1[1]-rbc[1], r1[2]-rbc[2], phi_t, a);
                        }
                        const double dx0 = r1[0]-rbc[0], dy0 = r1[1]-rbc[1], dz0 = r1[2]-rbc[2];
                        const double df0 = G_const * mk * ml_ss_soft_dphi_dr_over_r_dev(dx0*dx0+dy0*dy0+dz0*dz0, hij);
                        double gk_c[3] = {dx0*df0, dy0*df0, dz0*df0};
                        double wk_seg = 0.0;
                        double gimp_seg[3] = {0.0, 0.0, 0.0};
                        double rgimp_seg[3] = {0.0, 0.0, 0.0};
                        const double om0_k2 = G_const * m_bh * ml_ss_soft_dphi_dr_over_r_dev(dx0*dx0+dy0*dy0+dz0*dz0, hij);
                        const double om0_k  = (om0_k2 > 0.0) ? sqrt(om0_k2) : 0.0;
                        bool any_unres_k = (om0_k > 1.0e-18 && (ML_SS_TWO_PI / om0_k) < 4.0 * h_sub);
                        const double eps_k = is_g ? sp_gas.eps_c : sp_grav.eps_c;
                        double t_cur = 0.0;
                        int n_sub = 0;
                        constexpr int MAX_SEG_SUB = 500000;
                        bool ok_k = true;
                        while(t_cur < h_seg && n_sub < MAX_SEG_SUB) {
                            const double amag = sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]);
                            double h = (amag > 1.0e-30) ? (kdk_fac / sqrt(amag)) : (h_seg - t_cur);
                            if(amag > 1.0e-30) {
                                const double qx = r1[0]-rbc[0], qy = r1[1]-rbc[1], qz = r1[2]-rbc[2];
                                const double q_soft = sqrt(qx*qx + qy*qy + qz*qz + eps_k*eps_k);
                                const double h_orb  = 0.04 * sqrt(q_soft / amag);
                                if(h > h_orb) {h = h_orb;}
                            }
                            if(h > h_seg - t_cur) {h = h_seg - t_cur;}
                            if(!(h > 0.0) || !isfinite(h)) {ok_k = false; break;}
                            const double hh = 0.5 * h;
                            const double rbc_prev[3] = {rbc[0], rbc[1], rbc[2]};
                            v1[0] += hh * a[0]; v1[1] += hh * a[1]; v1[2] += hh * a[2];
                            r1[0] += h  * v1[0]; r1[1] += h  * v1[1]; r1[2] += h  * v1[2];
                            t_cur += h;
                            eval_rb_seg(t_cur, rbc);
                            if(is_g) {
                                ml_ss_eval_learned_3d_dev(sp_gas, sh_gas, r1[0]-rbc[0], r1[1]-rbc[1], r1[2]-rbc[2], phi_t, a);
                            } else {
                                ml_ss_eval_learned_3d_dev(sp_grav, sh_grav, r1[0]-rbc[0], r1[1]-rbc[1], r1[2]-rbc[2], phi_t, a);
                            }
                            v1[0] += hh * a[0]; v1[1] += hh * a[1]; v1[2] += hh * a[2];
                            const double dxn = r1[0]-rbc[0], dyn = r1[1]-rbc[1], dzn = r1[2]-rbc[2];
                            const double dfn = G_const * mk * ml_ss_soft_dphi_dr_over_r_dev(dxn*dxn+dyn*dyn+dzn*dzn, hij);
                            const double gk_n[3] = {dxn*dfn, dyn*dfn, dzn*dfn};
                            wk_seg += 0.5 * ((gk_c[0]+gk_n[0])*(rbc[0]-rbc_prev[0]) +
                                             (gk_c[1]+gk_n[1])*(rbc[1]-rbc_prev[1]) +
                                             (gk_c[2]+gk_n[2])*(rbc[2]-rbc_prev[2]));
                            const double t_prev_s = t_cur - h;
                            const double t_mid_s  = t_cur - 0.5 * h;
                            const double w_rem    = h_seg - t_mid_s;
                            double dg_sub[3];
                            for(int d = 0; d < 3; d++) {
                                dg_sub[d]     = 0.5 * (gk_c[d] + gk_n[d]) * h;
                                gimp_seg[d]  += dg_sub[d];
                                rgimp_seg[d] += w_rem * dg_sub[d];
                            }
                            const double om_n2 = G_const * m_bh * ml_ss_soft_dphi_dr_over_r_dev(dxn*dxn+dyn*dyn+dzn*dzn, hij);
                            const double om_n  = (om_n2 > 0.0) ? sqrt(om_n2) : 0.0;
                            if(om_n > 1.0e-18 && (ML_SS_TWO_PI / om_n) < 4.0 * h_sub) {any_unres_k = true;}
                            if(!any_unres_k) {
                                int b0 = (h_sub > 1.0e-30) ? (int)floor(t_prev_s / h_sub) : 0;
                                int b1 = (h_sub > 1.0e-30) ? (int)floor((t_cur - 1.0e-15 * h) / h_sub) : 0;
                                if(b0 < 0) {b0 = 0;} if(b0 >= n_sub_seg) {b0 = n_sub_seg - 1;}
                                if(b1 < b0) {b1 = b0;} if(b1 >= n_sub_seg) {b1 = n_sub_seg - 1;}
                                if(b0 == b1) {
                                    Kokkos::atomic_add(&d_seg_sub(b0, 0), dg_sub[0]);
                                    Kokkos::atomic_add(&d_seg_sub(b0, 1), dg_sub[1]);
                                    Kokkos::atomic_add(&d_seg_sub(b0, 2), dg_sub[2]);
                                } else {
                                    for(int b = b0; b <= b1; b++) {
                                        const double lo = ((double)b * h_sub > t_prev_s) ? ((double)b * h_sub) : t_prev_s;
                                        const double hi = ((double)(b + 1) * h_sub < t_cur) ? ((double)(b + 1) * h_sub) : t_cur;
                                        const double fr = (hi > lo && h > 1.0e-30) ? ((hi - lo) / h) : 0.0;
                                        if(fr > 0.0) {
                                            Kokkos::atomic_add(&d_seg_sub(b, 0), fr * dg_sub[0]);
                                            Kokkos::atomic_add(&d_seg_sub(b, 1), fr * dg_sub[1]);
                                            Kokkos::atomic_add(&d_seg_sub(b, 2), fr * dg_sub[2]);
                                        }
                                    }
                                }
                            }
                            gk_c[0] = gk_n[0]; gk_c[1] = gk_n[1]; gk_c[2] = gk_n[2];
                            n_sub++;
                        }
                        if(!ok_k || t_cur < h_seg * (1.0 - 1.0e-12) || !isfinite(r1[0]) || !isfinite(v1[0])) {
                            Kokkos::atomic_add(&d_bad(0), 1);
                            return;
                        }
                        d_st_nxt(k, 0) = r1[0]; d_st_nxt(k, 1) = r1[1]; d_st_nxt(k, 2) = r1[2];
                        d_st_nxt(k, 3) = v1[0]; d_st_nxt(k, 4) = v1[1]; d_st_nxt(k, 5) = v1[2];
                        for(int d = 0; d < 3; d++) {
                            Kokkos::atomic_add(&d_seg_sum(d),     mk * (r1[d] - r_a[d] - v_a[d] * h_seg));
                            Kokkos::atomic_add(&d_seg_sum(3 + d), mk * (v1[d] - v_a[d]));
                        }
                        Kokkos::atomic_add(&d_seg_sum(6),  gk_c[0]);
                        Kokkos::atomic_add(&d_seg_sum(7),  gk_c[1]);
                        Kokkos::atomic_add(&d_seg_sum(8),  gk_c[2]);
                        Kokkos::atomic_add(&d_seg_sum(9),  wk_seg);
                        Kokkos::atomic_add(&d_seg_sum(10), gimp_seg[0]);
                        Kokkos::atomic_add(&d_seg_sum(11), gimp_seg[1]);
                        Kokkos::atomic_add(&d_seg_sum(12), gimp_seg[2]);
                        Kokkos::atomic_add(&d_seg_sum(13), rgimp_seg[0]);
                        Kokkos::atomic_add(&d_seg_sum(14), rgimp_seg[1]);
                        Kokkos::atomic_add(&d_seg_sum(15), rgimp_seg[2]);
                        if(any_unres_k) {
                            Kokkos::atomic_add(&d_seg_unr(0), 1);
                        }
                    });
                }
                Kokkos::deep_copy(exec, h_seg_sum, d_seg_sum);
                Kokkos::deep_copy(exec, h_bad, d_bad);
            } catch(...) {
                it_loc = 0;
            }
            if(!anc_fence_and_vote(it_loc)) {traj_out.active = 0; traj_out.work_valid = 0; return false;}

            int loc_bad = h_bad(0), glob_bad = 0;
            MPI_Allreduce(&loc_bad, &glob_bad, 1, MPI_INT, MPI_SUM, comm);
            if(glob_bad > 0) {traj_out.active = 0; traj_out.work_valid = 0; return false;}

            double loc16[16], glob16[16];
            for(int c16 = 0; c16 < 16; c16++) {loc16[c16] = h_seg_sum(c16);}
            MPI_Allreduce(loc16, glob16, 16, MPI_DOUBLE, MPI_SUM, comm);

            double rb_new[3], vb_new[3], dr2 = 0.0, dv2 = 0.0;
            for(int d = 0; d < 3; d++) {
                rb_new[d] = rb_a[d] + vb_a[d] * h_seg - glob16[d] / m_bh;
                vb_new[d] = vb_a[d]                   - glob16[3 + d] / m_bh;
                g_bh_b[d] = glob16[6 + d];
                gimp_seg_fine[d]  = glob16[10 + d];
                rgimp_seg_fine[d] = glob16[13 + d];
                if(!std::isfinite(rb_new[d]) || !std::isfinite(vb_new[d]) || !std::isfinite(g_bh_b[d]) ||
                   !std::isfinite(gimp_seg_fine[d]) || !std::isfinite(rgimp_seg_fine[d])) {
                    traj_out.active = 0; traj_out.work_valid = 0;
                    return false;
                }
                const double drd = rb_new[d] - rb_b[d];
                const double dvd = vb_new[d] - vb_b[d];
                dr2 += drd * drd; dv2 += dvd * dvd;
                rb_b[d] = rb_new[d];
                vb_b[d] = vb_new[d];
            }
            work_seg_fine = glob16[9];
            if(sqrt(dr2) / r_ref < 1.0e-6 && sqrt(dv2) / v_ref < 1.0e-6) {
                int cp_loc = 1;
                try {
                    Kokkos::deep_copy(exec, h_seg_sub, d_seg_sub);
                    Kokkos::deep_copy(exec, h_seg_unr, d_seg_unr);
                } catch(...) {
                    cp_loc = 0;
                }
                if(!anc_fence_and_vote(cp_loc)) {traj_out.active = 0; traj_out.work_valid = 0; return false;}
                for(int b = 0; b < n_sub_seg; b++) {
                    for(int d = 0; d < 3; d++) {seg_sub_loc[(size_t)b * 3u + (size_t)d] = h_seg_sub(b, d);}
                }
                MPI_Allreduce(seg_sub_loc.data(), seg_sub_glob.data(), n_sub_seg * 3, MPI_DOUBLE, MPI_SUM, comm);
                int loc_u = h_seg_unr(0);
                MPI_Allreduce(&loc_u, &seg_unr_glob, 1, MPI_INT, MPI_SUM, comm);
                seg_conv = true;
                break;
            }
        }
        if(!seg_conv) {
            traj_out.active = 0;
            traj_out.work_valid = 0;
            return false;
        }
        std::swap(d_st, d_st_nxt);
        work_tot += work_seg_fine;
        if(seg_unr_glob > 0) {any_unres_kdk = 1;}
        for(int b = 0; b < n_sub_seg; b++) {
            const size_t gj = (size_t)(seg * n_sub_seg + b);
            for(int d = 0; d < 3; d++) {all_sub_j[gj * 3u + (size_t)d] = seg_sub_glob[(size_t)b * 3u + (size_t)d];}
        }
        double dp2 = 0.0, dv_tot2 = 0.0;
        for(int d = 0; d < 3; d++) {
            traj_out.r[seg + 1][d] = rb_b[d];
            traj_out.v[seg + 1][d] = vb_b[d];
            const double dpd = rb_b[d] - r0_bh[d];
            const double dvd = vb_b[d] - v0_bh[d];
            dp2 += dpd * dpd;
            dv_tot2 += dvd * dvd;
            r_gimp[d] += g_imp[d] * h_seg + rgimp_seg_fine[d];
            r_gimp_k[seg + 1][d] = r_gimp[d];
            g_imp[d]  += gimp_seg_fine[d];
            rb_a[d]   = rb_b[d];
            vb_a[d]   = vb_b[d];
            g_bh_a[d] = g_bh_b[d];
        }
        const double dm = sqrt(dp2), dvm = sqrt(dv_tot2);
        const double dvg_c = sqrt(g_imp[0]*g_imp[0] + g_imp[1]*g_imp[1] + g_imp[2]*g_imp[2]);
        if(dm > max_disp)       {max_disp    = dm;}
        if(dvm > max_dv)        {max_dv      = dvm;}
        if(dvg_c > dv_grav_max) {dv_grav_max = dvg_c;}
    }

    if(!std::isfinite(work_tot)) {traj_out.active = 0; traj_out.work_valid = 0; return false;}
    /* Compute chord deviation from inertial motion (removes pure linear -v0_bh*t tangent artifact
     * of a zero-mean high-frequency reflex wobble while preserving 100% of accelerating curvature!) */
    double max_chord_diff = 0.0, dr_grav_chord = 0.0;
    const double v_ch[3] = {
        (traj_out.r[NSEG][0] - r0_bh[0]) / dt_w,
        (traj_out.r[NSEG][1] - r0_bh[1]) / dt_w,
        (traj_out.r[NSEG][2] - r0_bh[2]) / dt_w
    };
    const double vg_ch[3] = {
        r_gimp_k[NSEG][0] / dt_w, r_gimp_k[NSEG][1] / dt_w, r_gimp_k[NSEG][2] / dt_w
    };
    for(int m = 1; m < NSEG; m++) {
        const double tm = (double)m * dt_seg;
        double cd2 = 0.0, gd2 = 0.0;
        for(int d = 0; d < 3; d++) {
            const double dc = traj_out.r[m][d] - (r0_bh[d] + v_ch[d] * tm);
            const double dg = r_gimp_k[m][d] - vg_ch[d] * tm;
            cd2 += dc * dc;
            gd2 += dg * dg;
        }
        const double cd = sqrt(cd2), gd = sqrt(gd2);
        if(cd > max_chord_diff) {max_chord_diff = cd;}
        if(gd > dr_grav_chord)  {dr_grav_chord  = gd;}
    }
    /* Exact Nyquist-resolved fine-grid partial-segment impulse & chord-deviation bound PLUS
     * unconditional unresolved-tail triangle bound (R14 P0-1: zero multi-frequency cancellation kernel!) */
    const double h_grid = dt_w / (double)M_grid;
    double dv_grid_max = 0.0, dr_grid_chord = 0.0;
    double vg_run[3] = {0.0, 0.0, 0.0}, rg_run[3] = {0.0, 0.0, 0.0};
    for(int j = 0; j < M_grid; j++) {
        for(int d = 0; d < 3; d++) {
            const double Jj = all_sub_j[(size_t)j * 3u + (size_t)d];
            rg_run[d] += vg_run[d] * h_grid + 0.5 * Jj * h_grid;
            vg_run[d] += Jj;
            rg_pts[(size_t)(j + 1) * 3u + (size_t)d] = rg_run[d];
        }
        const double vm = sqrt(vg_run[0]*vg_run[0] + vg_run[1]*vg_run[1] + vg_run[2]*vg_run[2]);
        if(vm > dv_grid_max) {dv_grid_max = vm;}
    }
    const double vg_sub_ch[3] = {rg_run[0] / dt_w, rg_run[1] / dt_w, rg_run[2] / dt_w};
    for(int j = 1; j < M_grid; j++) {
        const double tj = (double)j * h_grid;
        double gd2 = 0.0;
        for(int d = 0; d < 3; d++) {
            const double dg = rg_pts[(size_t)j * 3u + (size_t)d] - vg_sub_ch[d] * tj;
            gd2 += dg * dg;
        }
        const double gd = sqrt(gd2);
        if(gd > dr_grid_chord) {dr_grid_chord = gd;}
    }
    /* Enforce ALL stationary-fast-path criteria: fail closed to moving-anchor KDK whenever ANY
     * particle orbit is unresolved on M_grid (any_unres_kdk > 0) or exceeds excursion bounds (R15 P0-1)! */
    const double r_cut_eff = std::max(r_cut_cert, r_ref);
    const double vg_ch_mag = sqrt(vg_ch[0]*vg_ch[0] + vg_ch[1]*vg_ch[1] + vg_ch[2]*vg_ch[2]);
    const bool stat_ok = !force_kdk_mode &&
                         (any_unres_kdk == 0) &&
                         (max_disp        <= 5.0e-3 * r_cut_eff) &&
                         (max_chord_diff  <= 5.0e-3 * r_ref) &&
                         (max_dv          <= 5.0e-3 * v_cut) &&
                         (dv_grav_max     <= 5.0e-3 * v_cut) &&
                         (vg_ch_mag       <= 5.0e-3 * v_cut) &&
                         (dv_grid_max     <= 5.0e-3 * v_cut) &&
                         (dr_grid_chord   <= 5.0e-3 * r_ref) &&
                         (dr_grav_chord   <= 5.0e-3 * r_ref) &&
                         (fabs(work_tot)  <= 1.0e-4 * m_bh * v_ref * v_ref);
    traj_out.disp_max     = max_disp;
    traj_out.use_kdk_mode = stat_ok ? 0 : 1;
    traj_out.work_coupled = work_tot;
    traj_out.work_valid   = 1;
    return true;
}


#ifndef GIZMO_ML_STANDALONE_TEST

void ml_ss_launch_propose_kernel(
    const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *[7], Kokkos::DefaultExecutionSpace> &d_in,
    const Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> &d_out,
    const Kokkos::View<int *, Kokkos::DefaultExecutionSpace> &d_ok,
    int n_local, int mode_run, int pot_kind, double dt_w, double kdk_fac,
    const MlSsMonopoleSpline &sp, const MlSsPot3dShells &sh_cls,
    const MlSsAnchorTraj &anc_traj)
{
    Kokkos::parallel_for("ml_ss_propose_kernel",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_local),
        KOKKOS_LAMBDA(const int k) {
            double r0[3] = {d_in(k, 0), d_in(k, 1), d_in(k, 2)};
            double v0[3] = {d_in(k, 3), d_in(k, 4), d_in(k, 5)};
            const int is_bh = (d_in(k, 6) > 0.5) ? 1 : 0;
            double rb0[3] = {0.0, 0.0, 0.0}, vb0[3] = {0.0, 0.0, 0.0};
            if(pot_kind == 0 && anc_traj.active) {
                ml_ss_eval_anchor_traj_dev(anc_traj, 0.0, rb0, vb0);
            }
            double phi0 = 0.0, a0[3] = {0.0, 0.0, 0.0};
            if(pot_kind != 0) {
                ml_ss_fixed_field_eval_dev(pot_kind, r0[0], r0[1], r0[2], phi0, a0);
            } else {
                ml_ss_eval_learned_3d_dev(sp, sh_cls, r0[0]-rb0[0], r0[1]-rb0[1], r0[2]-rb0[2], phi0, a0);
            }
            const double E0 = 0.5 * (v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2]) + phi0;
            const double L0[3] = {
                r0[1]*v0[2] - r0[2]*v0[1],
                r0[2]*v0[0] - r0[0]*v0[2],
                r0[0]*v0[1] - r0[1]*v0[0]
            };

            /* Anchor BH reads converged coupled trajectory endpoint (Stage 2 closes exact Newton's 3rd law!). */
            if(pot_kind == 0 && is_bh != 0) {
                double rb1[3] = {r0[0], r0[1], r0[2]}, vb1[3] = {v0[0], v0[1], v0[2]};
                if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, dt_w, rb1, vb1);}
                d_out(k, 0) = rb1[0]; d_out(k, 1) = rb1[1]; d_out(k, 2) = rb1[2];
                d_out(k, 3) = vb1[0]; d_out(k, 4) = vb1[1]; d_out(k, 5) = vb1[2];
                d_out(k, 6) = E0;     d_out(k, 7) = E0;
                d_out(k, 8) = L0[0];  d_out(k, 9) = L0[1];  d_out(k, 10) = L0[2];
                d_out(k, 11) = L0[0]; d_out(k, 12) = L0[1]; d_out(k, 13) = L0[2];
                d_ok(k) = 1;
                return;
            }

            double r1[3] = {r0[0], r0[1], r0[2]};
            double v1[3] = {v0[0], v0[1], v0[2]};
            double w_anc = 0.0;
            bool ok = false;

            if(mode_run == 3) {
                if(pot_kind == 1) {
                    ok = ml_ss_kepler_propagate_3d_dev(1.0, r0, v0, dt_w, r1, v1);
                } else {
                    ok = ml_ss_monopole_1d_quad_propagate_dev(sp, r0, v0, dt_w, r1, v1);
                    if(!ok && pot_kind == 0) {
                        MlSsPot3dShells sh_mono{};
                        ok = ml_ss_rk4_learned_3d_dev(sp, sh_mono, r0, v0, dt_w, 400, r1, v1);
                    }
                }
            } else if(mode_run == 2) {
                double t_cur = 0.0;
                double a[3] = {a0[0], a0[1], a0[2]};
                double rb_c[3] = {rb0[0], rb0[1], rb0[2]}, vb_c[3] = {vb0[0], vb0[1], vb0[2]};
                double phi_tmp = phi0;
                int n_sub = 0;
                constexpr int MAX_KDK_SUBSTEPS = 5000000;
                ok = true;
                while(t_cur < dt_w && n_sub < MAX_KDK_SUBSTEPS) {
                    const double amag = sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]);
                    double h = (amag > 1.0e-30) ? (kdk_fac / sqrt(amag)) : (dt_w - t_cur);
                    if(pot_kind == 0 && amag > 1.0e-30) {
                        const double qx = r1[0]-rb_c[0], qy = r1[1]-rb_c[1], qz = r1[2]-rb_c[2];
                        const double r_soft = sqrt(qx*qx + qy*qy + qz*qz + sp.eps_c*sp.eps_c);
                        const double h_orb  = (anc_traj.active && anc_traj.use_kdk_mode)
                                            ? (0.04 * sqrt(r_soft / amag))
                                            : (0.10 * sqrt(r_soft / amag));
                        if(h > h_orb) {h = h_orb;}
                    }
                    if(h > dt_w - t_cur) {h = dt_w - t_cur;}
                    if(!(h > 0.0) || !isfinite(h)) {ok = false; break;}
                    const double half_h = 0.5 * h;
                    const double a_prev[3]  = {a[0], a[1], a[2]};
                    const double rb_prev[3] = {rb_c[0], rb_c[1], rb_c[2]};
                    v1[0] += half_h * a[0]; v1[1] += half_h * a[1]; v1[2] += half_h * a[2];
                    r1[0] += h * v1[0];     r1[1] += h * v1[1];     r1[2] += h * v1[2];
                    t_cur += h;
                    if(pot_kind != 0) {
                        ml_ss_fixed_field_eval_dev(pot_kind, r1[0], r1[1], r1[2], phi_tmp, a);
                    } else {
                        if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, t_cur, rb_c, vb_c);}
                        ml_ss_eval_learned_3d_dev(sp, sh_cls, r1[0]-rb_c[0], r1[1]-rb_c[1], r1[2]-rb_c[2], phi_tmp, a);
                        if(anc_traj.active) {
                            w_anc += 0.5 * ((a_prev[0]+a[0])*(rb_c[0]-rb_prev[0]) +
                                            (a_prev[1]+a[1])*(rb_c[1]-rb_prev[1]) +
                                            (a_prev[2]+a[2])*(rb_c[2]-rb_prev[2]));
                        }
                    }
                    v1[0] += half_h * a[0]; v1[1] += half_h * a[1]; v1[2] += half_h * a[2];
                    n_sub++;
                }
                if(t_cur < dt_w * (1.0 - 1.0e-12)) {ok = false;}
            }

            double rb1[3] = {0.0, 0.0, 0.0}, vb1[3] = {0.0, 0.0, 0.0};
            if(pot_kind == 0 && anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, dt_w, rb1, vb1);}
            double phi1 = 0.0, a1[3] = {0.0, 0.0, 0.0};
            if(pot_kind != 0) {
                ml_ss_fixed_field_eval_dev(pot_kind, r1[0], r1[1], r1[2], phi1, a1);
            } else {
                ml_ss_eval_learned_3d_dev(sp, sh_cls, r1[0]-rb1[0], r1[1]-rb1[1], r1[2]-rb1[2], phi1, a1);
            }
            const double E1 = 0.5 * (v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2]) + phi1 - w_anc;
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

#endif /* !GIZMO_ML_STANDALONE_TEST */

/* 1b. Mode 2 Classical & Mid-Window Recovery Fine-Substep KDK + Native Gravity-Only COOL_DISK_BETA Kernel
 * (Evaluates exact moving-anchor field q(t)=r(t)-r_bh(t) AND native beta-cooling directly on EVERY fine
 * KDK substep at live propagated world-frame position & gravity-only acceleration — P1-1 + R9 P0-2!) */
void ml_ss_launch_propose_gas_kdk_kernel(
    const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *[7], Kokkos::DefaultExecutionSpace> &d_in,
    const Kokkos::View<double *[3], Kokkos::DefaultExecutionSpace> &d_gas_in,
    const Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> &d_out,
    const Kokkos::View<double *[2], Kokkos::DefaultExecutionSpace> &d_gas_out,
    const Kokkos::View<int *, Kokkos::DefaultExecutionSpace> &d_ok,
    int n_local, double dt_w, double kdk_fac,
    const MlSsMonopoleSpline &sp_eff, const MlSsPot3dShells &sh_eff,
    const MlSsMonopoleSpline &sp_grav, const MlSsPot3dShells &sh_grav,
    double xc0_0, double xc0_1, double xc0_2,
    double vc0_0, double vc0_1, double vc0_2,
    double ac0_0, double ac0_1, double ac0_2,
    int beta_on, double beta_v, double u_irr, double u_min,
    const MlSsAnchorTraj &anc_traj)
{
    Kokkos::parallel_for("ml_ss_propose_gas_kdk",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_local),
        KOKKOS_LAMBDA(const int k) {
            double r0[3] = {d_in(k, 0), d_in(k, 1), d_in(k, 2)};
            double v0[3] = {d_in(k, 3), d_in(k, 4), d_in(k, 5)};
            const double u0_raw       = d_gas_in(k, 0);
            const double lam_h        = d_gas_in(k, 1);
            const double pdv_scale_in = d_gas_in(k, 2);
            double rb0[3] = {0.0, 0.0, 0.0}, vb0[3] = {0.0, 0.0, 0.0};
            if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, 0.0, rb0, vb0);}

            /* R16 P0-2: Live 2D-planar + 1D Vertical Hydrostatic Virial Slab KDK path (exact parity
             * with Mode 1 neural slab, conserving E_2d, L_z, and full 3D slab E_slab - Q_cool == const!) */
            if(sh_eff.gas_disk_vert && sh_eff.vert_slab.valid) {
                const double nx = sh_eff.disk_axis[0], ny = sh_eff.disk_axis[1], nz = sh_eff.disk_axis[2];
                const double q0[3] = {r0[0]-rb0[0], r0[1]-rb0[1], r0[2]-rb0[2]};
                const double v0r[3] = {v0[0]-vb0[0], v0[1]-vb0[1], v0[2]-vb0[2]};
                const double z0  = q0[0]*nx + q0[1]*ny + q0[2]*nz;
                const double vz0 = v0r[0]*nx + v0r[1]*ny + v0r[2]*nz;
                double R_vec[3] = {q0[0]-z0*nx, q0[1]-z0*ny, q0[2]-z0*nz};
                double vp[3]    = {v0r[0]-vz0*nx, v0r[1]-vz0*ny, v0r[2]-vz0*nz};
                const double eps_c = (sp_eff.r_min > 0.0) ? (1.0e-6 * sp_eff.r_min) : 1.0e-10;
                const double R0n = sqrt(R_vec[0]*R_vec[0] + R_vec[1]*R_vec[1] + R_vec[2]*R_vec[2] + eps_c*eps_c);
                double pR0 = 0.0, dpR0 = 0.0;
                ml_ss_eval_mono_only_dev(sp_eff, sh_eff, R0n, pR0, dpR0);
                double a2[3] = {-(dpR0/R0n)*R_vec[0], -(dpR0/R0n)*R_vec[1], -(dpR0/R0n)*R_vec[2]};
                const double E0_2d = 0.5*(vp[0]*vp[0]+vp[1]*vp[1]+vp[2]*vp[2]) + pR0;
                const double L0_v[3] = {
                    r0[1]*v0[2] - r0[2]*v0[1],
                    r0[2]*v0[0] - r0[0]*v0[2],
                    r0[0]*v0[1] - r0[1]*v0[0]
                };
                double H0_p=1.0, vH0_p=0.0, sw0_p=0.0, u0_p=u_min, om_p=1.0;
                double H1_p=1.0, vH1_p=0.0, Au_p=1.0, Bu_p=0.0, Cq_p=0.0, Dq_p=0.0, Am_p=1.0, Bm_p=0.0;
                ml_ss_eval_vert_slab_dev(sh_eff.vert_slab, R0n, H0_p, vH0_p, sw0_p, u0_p, om_p,
                                         H1_p, vH1_p, Au_p, Bu_p, Cq_p, Dq_p, Am_p, Bm_p);
                double tab_cr_k = 0.0, tab_ueq_k = 0.0;
                ml_ss_eval_vert_slab_cool_dev(sh_eff.vert_slab, R0n, tab_cr_k, tab_ueq_k);
                const bool use_tab_c_k = (!beta_on || !(beta_v > 0.0)) && (tab_cr_k > 0.0);
                const double slab_ueq_k = use_tab_c_k ? (tab_ueq_k > u_min ? tab_ueq_k : u_min) : u_irr;
                double H_k = H0_p, vH_k = vH0_p, us_k = (u0_p > u_min) ? u0_p : u_min;
                const double gam1 = ML_SS_GAS_GAMMA - 1.0;
                const double sw_H02 = (sw0_p > 0.0 ? sw0_p : 0.0) * H0_p * H0_p;
                const double H_fl = 1.0e-8 * H0_p;
                double u_cur = (u0_raw > u_min) ? u0_raw : u_min, duc = 0.0;
                const double inv_tc0 = ml_ss_eval_inv_tc0_dev(
                    sp_grav, sh_grav, R_vec[0], R_vec[1], R_vec[2],
                    r0[0]+xc0_0, r0[1]+xc0_1, r0[2]+xc0_2, beta_on, beta_v);
                const double pdv_scale = (pdv_scale_in > 0.0 && isfinite(pdv_scale_in))
                    ? pdv_scale_in
                    : ml_ss_eval_pdv_scale_dev(
                          sh_eff, R_vec[0], R_vec[1], R_vec[2], beta_on, beta_v, u_irr, u_cur, inv_tc0, dt_w);
                double h_prev_th = ml_ss_eval_hydro_enthalpy_dev(
                    sp_eff, sh_eff, sp_grav, sh_grav, R_vec[0], R_vec[1], R_vec[2]);
                double rb_c[3] = {rb0[0], rb0[1], rb0[2]}, vb_c[3] = {vb0[0], vb0[1], vb0[2]};
                double w_anc = 0.0, t_cur = 0.0;
                bool ok = isfinite(u0_raw) && isfinite(lam_h) && isfinite(dt_w) && (dt_w >= 0.0);
                int n_sub = 0;
                constexpr int MAX_KDK_S = 5000000;
                while(ok && t_cur < dt_w && n_sub < MAX_KDK_S) {
                    const double amag = sqrt(a2[0]*a2[0]+a2[1]*a2[1]+a2[2]*a2[2]);
                    const double Rn = sqrt(R_vec[0]*R_vec[0]+R_vec[1]*R_vec[1]+R_vec[2]*R_vec[2]+sp_eff.eps_c*sp_eff.eps_c);
                    double h = (amag > 1.0e-30) ? (kdk_fac / sqrt(amag)) : (dt_w - t_cur);
                    if(amag > 1.0e-30) {
                        const double h_orb = (anc_traj.active && anc_traj.use_kdk_mode)
                                           ? (0.04 * sqrt(Rn / amag)) : (0.10 * sqrt(Rn / amag));
                        if(h > h_orb) {h = h_orb;}
                    }
                    if(om_p > 1.0e-30 && h > 0.05 / om_p) {h = 0.05 / om_p;}
                    if(h > dt_w - t_cur) {h = dt_w - t_cur;}
                    if(!(h > 0.0) || !isfinite(h)) {ok = false; break;}
                    const double hh = 0.5 * h;
                    const double R_prev[3] = {R_vec[0], R_vec[1], R_vec[2]};
                    const double a_prev[3] = {a2[0], a2[1], a2[2]};
                    const double rb_prev[3] = {rb_c[0], rb_c[1], rb_c[2]};
                    for(int d = 0; d < 3; d++) {vp[d] += hh * a2[d]; R_vec[d] += h * vp[d];}
                    const double t_nxt = t_cur + h;
                    if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, t_nxt, rb_c, vb_c);}
                    const double Rn1 = sqrt(R_vec[0]*R_vec[0]+R_vec[1]*R_vec[1]+R_vec[2]*R_vec[2]+eps_c*eps_c);
                    double pRn = 0.0, dpRn = 0.0;
                    ml_ss_eval_mono_only_dev(sp_eff, sh_eff, Rn1, pRn, dpRn);
                    for(int d = 0; d < 3; d++) {a2[d] = -(dpRn/Rn1)*R_vec[d];}
                    if(anc_traj.active) {
                        w_anc += 0.5 * ((a_prev[0]+a2[0])*(rb_c[0]-rb_prev[0]) +
                                        (a_prev[1]+a2[1])*(rb_c[1]-rb_prev[1]) +
                                        (a_prev[2]+a2[2])*(rb_c[2]-rb_prev[2]));
                    }
                    for(int d = 0; d < 3; d++) {vp[d] += hh * a2[d];}
                    /* Advance coupled vertical Virial slab (H_k, vH_k, us_k) over exact same substep h! */
                    const double H_old = H_k;
                    const double accH0 = -om_p*om_p*H_k + gam1*us_k/H_k + sw_H02/(H_k*H_k*H_k);
                    vH_k += hh * accH0;
                    H_k += h * vH_k;
                    if(H_k < H_fl) {H_k = H_fl; if(vH_k < 0.0) {vH_k = -vH_k;}}
                    const double fac_v = pow(H_old / H_k, gam1);
                    const double inv_s_c = (beta_on && beta_v > 0.0) ? (h * om_p / beta_v)
                                         : (use_tab_c_k ? (h * tab_cr_k) : 0.0);
                    const double ec_s = (inv_s_c > 0.0) ? exp(-inv_s_c) : 1.0;
                    us_k = sqrt(fac_v) * (slab_ueq_k + (us_k * sqrt(fac_v) - slab_ueq_k) * ec_s);
                    if(us_k < u_min) {us_k = u_min;}
                    const double accH1 = -om_p*om_p*H_k + gam1*us_k/H_k + sw_H02/(H_k*H_k*H_k);
                    vH_k += hh * accH1;
                    /* Strang-split radial PdV + exact vertical compression (H_old/H_k)^(gam-1) + BetaCool */
                    const double h_nxt_th = ml_ss_eval_hydro_enthalpy_dev(
                        sp_eff, sh_eff, sp_grav, sh_grav, R_vec[0], R_vec[1], R_vec[2]);
                    const double dp_sub = (h_nxt_th - h_prev_th) / ML_SS_GAS_GAMMA;
                    h_prev_th = h_nxt_th;
                    const double lam_tot = lam_h + ((h > 1.0e-30 && fac_v > 0.0) ? (log(fac_v) / h) : 0.0);
                    double inv_sub = 0.0;
                    if(beta_on && beta_v > 0.0) {
                        const double tm = t_cur + hh;
                        const double Rm[3] = {0.5*(R_prev[0]+R_vec[0]), 0.5*(R_prev[1]+R_vec[1]), 0.5*(R_prev[2]+R_vec[2])};
                        double rb_m[3] = {0.0, 0.0, 0.0}, vb_m[3] = {0.0, 0.0, 0.0};
                        if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, tm, rb_m, vb_m);}
                        double pg = 0.0, ag[3] = {0.0, 0.0, 0.0};
                        ml_ss_eval_learned_3d_dev(sp_grav, sh_grav, Rm[0], Rm[1], Rm[2], pg, ag);
                        const double xw0 = Rm[0] + rb_m[0] + xc0_0 + vc0_0*tm + 0.5*ac0_0*tm*tm;
                        const double xw1 = Rm[1] + rb_m[1] + xc0_1 + vc0_1*tm + 0.5*ac0_1*tm*tm;
                        const double xw2 = Rm[2] + rb_m[2] + xc0_2 + vc0_2*tm + 0.5*ac0_2*tm*tm;
                        const double rw  = sqrt(xw0*xw0 + xw1*xw1 + xw2*xw2);
                        const double agn = sqrt(ag[0]*ag[0] + ag[1]*ag[1] + ag[2]*ag[2]);
                        if(rw > 0.0 && agn > 0.0) {
                            const double om_g = sqrt(agn / rw);
                            if(om_g > 0.0 && isfinite(om_g)) {inv_sub = h * (om_g / beta_v);}
                        }
                    }
                    if(!ml_ss_strang_substep_thermo_dev(h, inv_sub, dp_sub, pdv_scale, lam_tot, u_irr, u_min,
                                                        beta_on, beta_v, u_cur, duc)) {
                        ok = false; break;
                    }
                    t_cur = t_nxt;
                    n_sub++;
                }
                if(t_cur < dt_w * (1.0 - 1.0e-12)) {ok = false;}
                double rb1[3] = {0.0, 0.0, 0.0}, vb1[3] = {0.0, 0.0, 0.0};
                if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, dt_w, rb1, vb1);}
                const double z1  = (H0_p > 1.0e-30) ? (z0 * (H_k / H0_p)) : z0;
                const double vz1 = (H0_p > 1.0e-30 && H_k > 1.0e-30)
                                 ? ((vz0 - vH0_p * (z0 / H0_p)) * (H0_p / H_k) + vH_k * (z1 / H_k)) : vz0;
                const double r1[3] = {R_vec[0]+z1*nx+rb1[0], R_vec[1]+z1*ny+rb1[1], R_vec[2]+z1*nz+rb1[2]};
                const double v1[3] = {vp[0]+vz1*nx+vb1[0],   vp[1]+vz1*ny+vb1[1],   vp[2]+vz1*nz+vb1[2]};
                const double Rf = sqrt(R_vec[0]*R_vec[0]+R_vec[1]*R_vec[1]+R_vec[2]*R_vec[2]+eps_c*eps_c);
                double pRf = 0.0, dpRf = 0.0;
                ml_ss_eval_mono_only_dev(sp_eff, sh_eff, Rf, pRf, dpRf);
                const double E1_2d = 0.5*(vp[0]*vp[0]+vp[1]*vp[1]+vp[2]*vp[2]) + pRf - w_anc;
                const double L1_v[3] = {
                    r1[1]*v1[2] - r1[2]*v1[1],
                    r1[2]*v1[0] - r1[0]*v1[2],
                    r1[0]*v1[1] - r1[1]*v1[0]
                };
                d_out(k, 0) = r1[0]; d_out(k, 1) = r1[1]; d_out(k, 2) = r1[2];
                d_out(k, 3) = v1[0]; d_out(k, 4) = v1[1]; d_out(k, 5) = v1[2];
                d_out(k, 6) = E0_2d; d_out(k, 7) = E1_2d;
                d_out(k, 8) = L0_v[0]; d_out(k, 9) = L0_v[1]; d_out(k, 10) = L0_v[2];
                d_out(k, 11) = L1_v[0]; d_out(k, 12) = L1_v[1]; d_out(k, 13) = L1_v[2];
                d_gas_out(k, 0) = u_cur;
                d_gas_out(k, 1) = duc;
                d_ok(k) = (ok && isfinite(E1_2d) && isfinite(u_cur) && isfinite(duc)) ? 1 : 0;
                return;
            }
            double phi0 = 0.0, a0[3] = {0.0, 0.0, 0.0};
            ml_ss_eval_learned_3d_dev(sp_eff, sh_eff, r0[0]-rb0[0], r0[1]-rb0[1], r0[2]-rb0[2], phi0, a0);
            const double E0 = 0.5 * (v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2]) + phi0;
            const double L0[3] = {
                r0[1]*v0[2] - r0[2]*v0[1],
                r0[2]*v0[0] - r0[0]*v0[2],
                r0[0]*v0[1] - r0[1]*v0[0]
            };

            bool ok = isfinite(u0_raw) && isfinite(lam_h) && isfinite(dt_w) && (dt_w >= 0.0);
            double r1[3] = {r0[0], r0[1], r0[2]};
            double v1[3] = {v0[0], v0[1], v0[2]};
            double a[3]  = {a0[0], a0[1], a0[2]};
            double rb_c[3] = {rb0[0], rb0[1], rb0[2]}, vb_c[3] = {vb0[0], vb0[1], vb0[2]};
            double w_anc = 0.0;
            double h_prev_th = ml_ss_eval_hydro_enthalpy_dev(
                sp_eff, sh_eff, sp_grav, sh_grav, r0[0]-rb0[0], r0[1]-rb0[1], r0[2]-rb0[2]);
            double u_cur = (u0_raw > u_min) ? u0_raw : u_min;
            const double inv_tc0 = ml_ss_eval_inv_tc0_dev(
                sp_grav, sh_grav, r0[0]-rb0[0], r0[1]-rb0[1], r0[2]-rb0[2],
                r0[0]+xc0_0, r0[1]+xc0_1, r0[2]+xc0_2, beta_on, beta_v);
            const double pdv_scale = (pdv_scale_in > 0.0 && isfinite(pdv_scale_in))
                ? pdv_scale_in
                : ml_ss_eval_pdv_scale_dev(
                      sh_eff, r0[0]-rb0[0], r0[1]-rb0[1], r0[2]-rb0[2], beta_on, beta_v, u_irr,
                      u_cur, inv_tc0, dt_w);
            double du_cool_tot = 0.0;
            double phi_tmp = phi0;
            double t_cur = 0.0;
            int n_sub = 0;
            constexpr int MAX_KDK_SUBSTEPS = 5000000;
            while(ok && t_cur < dt_w && n_sub < MAX_KDK_SUBSTEPS) {
                const double amag = sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]);
                double h = (amag > 1.0e-30) ? (kdk_fac / sqrt(amag)) : (dt_w - t_cur);
                if(amag > 1.0e-30) {
                    const double qx = r1[0]-rb_c[0], qy = r1[1]-rb_c[1], qz = r1[2]-rb_c[2];
                    const double r_soft = sqrt(qx*qx + qy*qy + qz*qz + sp_eff.eps_c*sp_eff.eps_c);
                    const double h_orb  = (anc_traj.active && anc_traj.use_kdk_mode)
                                        ? (0.04 * sqrt(r_soft / amag))
                                        : (0.10 * sqrt(r_soft / amag));
                    if(h > h_orb) {h = h_orb;}
                }
                if(h > dt_w - t_cur) {h = dt_w - t_cur;}
                if(!(h > 0.0) || !isfinite(h)) {ok = false; break;}
                const double half_h = 0.5 * h;
                const double r_prev[3]  = {r1[0], r1[1], r1[2]};
                const double a_prev[3]  = {a[0], a[1], a[2]};
                const double rb_prev[3] = {rb_c[0], rb_c[1], rb_c[2]};
                v1[0] += half_h * a[0]; v1[1] += half_h * a[1]; v1[2] += half_h * a[2];
                r1[0] += h * v1[0];     r1[1] += h * v1[1];     r1[2] += h * v1[2];
                const double t_nxt = t_cur + h;
                if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, t_nxt, rb_c, vb_c);}
                ml_ss_eval_learned_3d_dev(sp_eff, sh_eff, r1[0]-rb_c[0], r1[1]-rb_c[1], r1[2]-rb_c[2], phi_tmp, a);
                if(anc_traj.active) {
                    w_anc += 0.5 * ((a_prev[0]+a[0])*(rb_c[0]-rb_prev[0]) +
                                    (a_prev[1]+a[1])*(rb_c[1]-rb_prev[1]) +
                                    (a_prev[2]+a[2])*(rb_c[2]-rb_prev[2]));
                }
                v1[0] += half_h * a[0]; v1[1] += half_h * a[1]; v1[2] += half_h * a[2];

                /* Direct per-substep 2nd-order Strang-split pressure-dilatation + COOL_DISK_BETA (zero bin aliasing!) */
                const double tm = t_cur + half_h;
                double h_nxt_th = h_prev_th;
                if(sh_eff.gas_disk_vert) {
                    h_nxt_th = ml_ss_eval_hydro_enthalpy_dev(
                        sp_eff, sh_eff, sp_grav, sh_grav, r1[0]-rb_c[0], r1[1]-rb_c[1], r1[2]-rb_c[2]);
                } else {
                    double pg_n = 0.0, ag_n[3] = {0.0, 0.0, 0.0};
                    ml_ss_eval_learned_3d_dev(sp_grav, sh_grav, r1[0]-rb_c[0], r1[1]-rb_c[1], r1[2]-rb_c[2], pg_n, ag_n);
                    h_nxt_th = isfinite(phi_tmp - pg_n) ? (phi_tmp - pg_n) : h_prev_th;
                }
                const double dp_sub = (h_nxt_th - h_prev_th) / ML_SS_GAS_GAMMA;
                h_prev_th = h_nxt_th;
                double inv_sub = 0.0;
                if(beta_on && beta_v > 0.0) {
                    const double r_mid[3] = {0.5*(r_prev[0]+r1[0]), 0.5*(r_prev[1]+r1[1]), 0.5*(r_prev[2]+r1[2])};
                    double rb_m[3] = {0.0, 0.0, 0.0}, vb_m[3] = {0.0, 0.0, 0.0};
                    if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, tm, rb_m, vb_m);}
                    double pg = 0.0, ag[3] = {0.0, 0.0, 0.0};
                    ml_ss_eval_learned_3d_dev(sp_grav, sh_grav, r_mid[0]-rb_m[0], r_mid[1]-rb_m[1], r_mid[2]-rb_m[2], pg, ag);
                    const double xw0 = r_mid[0] + xc0_0 + vc0_0*tm + 0.5*ac0_0*tm*tm;
                    const double xw1 = r_mid[1] + xc0_1 + vc0_1*tm + 0.5*ac0_1*tm*tm;
                    const double xw2 = r_mid[2] + xc0_2 + vc0_2*tm + 0.5*ac0_2*tm*tm;
                    const double rw  = sqrt(xw0*xw0 + xw1*xw1 + xw2*xw2);
                    const double agn = sqrt(ag[0]*ag[0] + ag[1]*ag[1] + ag[2]*ag[2]);
                    if(rw > 0.0 && agn > 0.0) {
                        const double om = sqrt(agn / rw);
                        if(om > 0.0 && isfinite(om)) {inv_sub = h * (om / beta_v);}
                    }
                }
                if(!ml_ss_strang_substep_thermo_dev(h, inv_sub, dp_sub, pdv_scale, lam_h, u_irr, u_min,
                                                    beta_on, beta_v, u_cur, du_cool_tot)) {
                    ok = false; break;
                }
                t_cur = t_nxt;
                n_sub++;
            }
            if(t_cur < dt_w * (1.0 - 1.0e-12)) {ok = false;}

            double rb1[3] = {0.0, 0.0, 0.0}, vb1[3] = {0.0, 0.0, 0.0};
            if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, dt_w, rb1, vb1);}
            double phi1 = 0.0, a1[3] = {0.0, 0.0, 0.0};
            ml_ss_eval_learned_3d_dev(sp_eff, sh_eff, r1[0]-rb1[0], r1[1]-rb1[1], r1[2]-rb1[2], phi1, a1);
            if(!isfinite(u_cur) || !isfinite(du_cool_tot)) {ok = false;}
            const double E1 = 0.5 * (v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2]) + phi1 - w_anc;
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
            d_gas_out(k, 0) = u_cur;
            d_gas_out(k, 1) = du_cool_tot;
            d_ok(k) = (ok && isfinite(E1) && isfinite(u_cur) && isfinite(du_cool_tot)) ? 1 : 0;
        });
}

#ifndef GIZMO_ML_STANDALONE_TEST

/* 2. GPU Stratified Monopole Torus Probe Generator for Engine 1 `ss_torus_map` Training */
void ml_ss_launch_torus_probe_kernel(
    const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *, Kokkos::DefaultExecutionSpace> &d_recs,
    const Kokkos::View<int *, Kokkos::DefaultExecutionSpace> &d_valid,
    int n_probes, const MlSsMonopoleSpline &sp)
{
    constexpr int STRIDE = 13; /* 2 inputs + 10 targets + 1 weight */
    const double ln_a_min  = log(sp.r_min * 0.8);
    const double ln_a_max  = log(sp.r_max * 1.2);
    const double ln_a_mid  = 0.5 * (ln_a_min + ln_a_max);
    const double ln_a_half = 0.5 * (ln_a_max - ln_a_min);
    Kokkos::parallel_for("ml_ss_torus_probes",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_probes),
        KOKKOS_LAMBDA(const int idx) {
            /* Stratified n_a x n_e grid (16 x 32 at 512 probes) over (ln a_eff, e_eff),
             * with smooth quadratically refined near-circular spacing starting at e_min = 0.005
             * (avoiding the 1/e finite-difference curvature spike at e -> 0; inference multiplies
             * all torus residuals by e_eff so the circular limit vanishes identically). */
            const int n_a = 16;
            const int n_e = (n_probes + n_a - 1) / n_a;
            const int ia  = idx % n_a;
            const int ie  = idx / n_a;
            const double fa = ((double)ia + 0.5) / (double)n_a;
            const double ln_a = ln_a_min + fa * (ln_a_max - ln_a_min);
            const double a_eff = exp(ln_a);
            const double fe = (double)ie / (double)(n_e - 1 > 1 ? n_e - 1 : 1);
            const double e_eff = 0.005 + 0.845 * (0.25 * fe + 0.75 * fe * fe);
            const double rp = a_eff * (1.0 - e_eff);
            const double ra = a_eff * (1.0 + e_eff);
            if(rp < sp.r_min * 0.5 || ra > sp.r_max * 0.98) {d_valid(idx) = 0; return;}

            /* Exact pure Kepler short-circuit: when eps_c == 0 and all residual knots == 0,
             * torus residual y[0..9] is identically 0 to machine precision! */
            double max_res_kn = 0.0;
            for(int j = 0; j < ML_SS_SPLINE_KNOTS; j++) {
                if(fabs(sp.y[j]) > max_res_kn) {max_res_kn = fabs(sp.y[j]);}
            }
            double y[10] = {0.0};
            if(sp.eps_c == 0.0 && max_res_kn == 0.0) {
                /* Exact Kepler -> y[0..9] = 0 identically! */
            } else {
                double ph_p = 0, dp_p = 0, d2p_p = 0;
                double ph_a = 0, dp_a = 0, d2p_a = 0;
                ml_ss_spline_eval_dev(sp, rp, ph_p, dp_p, d2p_p);
                ml_ss_spline_eval_dev(sp, ra, ph_a, dp_a, d2p_a);

                double om_r_ref = 0.0, om_phi_ref = 0.0;
                ml_ss_epicyclic_ref_dev(sp, a_eff, om_r_ref, om_phi_ref);

                if(e_eff < 1.0e-7) {
                    /* Exact epicyclic limit at r = a_eff: baseline matches exactly so all e-factored
                     * residuals vanish identically as e -> 0! */
                    y[0] = 0.0;
                    y[1] = 0.0;
                } else {
                    const double denom = 0.5 * (1.0 / (rp * rp) - 1.0 / (ra * ra));
                    const double L2    = (ph_a - ph_p) / denom;
                    if(!(L2 > 0.0) || !isfinite(L2)) {d_valid(idx) = 0; return;}
                    const double L = sqrt(L2);
                    const double E = ph_p + 0.5 * L2 / (rp * rp);

                    /* 128-panel 2-point Gauss-Legendre quadrature -> < 1e-11 accuracy on smooth periodic eta! */
                    constexpr int NQ = 128;
                    constexpr double GL = 0.28867513459481288225; /* 0.5 / sqrt(3) */
                    const double deta = ML_SS_PI / (double)NQ;
                    double cum_t[NQ + 1];
                    double cum_p[NQ + 1];
                    cum_t[0] = 0.0; cum_p[0] = 0.0;
                    for(int q = 0; q < NQ; q++) {
                        const double em = ((double)q + 0.5) * deta;
                        double dt_seg = 0.0, dp_seg = 0.0;
                        for(int g = 0; g < 2; g++) {
                            const double eta = em + (g == 0 ? -GL : GL) * deta;
                            const double rq  = a_eff * (1.0 - e_eff * cos(eta));
                            double ph_q = 0, dp_q = 0, d2p_q = 0;
                            ml_ss_spline_eval_dev(sp, rq, ph_q, dp_q, d2p_q);
                            const double diff = E - (ph_q + 0.5 * L2 / (rq * rq));
                            const double vrq  = sqrt(diff > 1.0e-30 ? 2.0 * diff : 1.0e-30);
                            const double dt_g = 0.5 * (a_eff * e_eff * sin(eta) / vrq) * deta;
                            dt_seg += dt_g;
                            dp_seg += dt_g * (L / (rq * rq));
                        }
                        cum_t[q + 1] = cum_t[q] + dt_seg;
                        cum_p[q + 1] = cum_p[q] + dp_seg;
                    }
                    const double half_T   = cum_t[NQ];
                    const double half_psi = cum_p[NQ];
                    if(!(half_T > 0.0) || !isfinite(half_T)) {d_valid(idx) = 0; return;}
                    const double om_r   = ML_SS_PI / half_T;
                    const double om_phi = half_psi / half_T;
                    if(!(om_r > 1.0e-12) || !(om_phi > 1.0e-12) ||
                       !(om_r_ref > 1.0e-12) || !(om_phi_ref > 1.0e-12) ||
                       !isfinite(om_r) || !isfinite(om_phi) ||
                       !isfinite(om_r_ref) || !isfinite(om_phi_ref)) {
                        d_valid(idx) = 0;
                        return;
                    }
                    const double inv_e  = 1.0 / e_eff;
                    const double y0_e   = log(om_r   / om_r_ref)   * inv_e;
                    const double y1_e   = log(om_phi / om_phi_ref) * inv_e;
                    /* Reject probes where a local spline-curvature inflection breaks the epicyclic
                     * reference (clamping would inject +/-4 cliff outliers into training & holdout). */
                    if(!isfinite(y0_e) || !isfinite(y1_e) || fabs(y0_e) > 3.5 || fabs(y1_e) > 3.5) {
                        d_valid(idx) = 0;
                        return;
                    }
                    y[0] = y0_e;
                    y[1] = y1_e;

                    /* Extract e-factored 4-harmonic Fourier sine residuals da_k/e, db_k/e on exact knot points eta_q = q*deta! */
                    const double ratio = om_phi / om_r;
                    for(int q = 1; q < NQ; q++) {
                        const double eta    = (double)q * deta;
                        const double M_val  = om_r * cum_t[q];
                        const double M_kep  = eta - e_eff * sin(eta);
                        const double dM_res = (M_val - M_kep) * inv_e;
                        const double nu_k   = ml_ss_kepler_nu_dev(eta, e_eff);
                        const double dP_res = ((cum_p[q] - ratio * M_val) - (nu_k - M_kep)) * inv_e;
                        for(int k = 1; k <= 4; k++) {
                            const double sk = sin((double)k * eta);
                            y[1 + k] += (2.0 * (double)k / ML_SS_PI) * dM_res * sk * deta;
                            y[5 + k] += (2.0 / ML_SS_PI) * dP_res * sk * deta;
                        }
                    }
                }
            }

            const double u_a = (ln_a - ln_a_mid) / (ln_a_half > 1.0e-12 ? ln_a_half : 1.0);
            const double u_e = 2.0 * e_eff - 1.0;
            double *rec = d_recs.data() + (size_t)idx * (size_t)STRIDE;
            rec[0] = u_a;
            rec[1] = u_e;
            int all_fin = 1;
            for(int j = 0; j < 10; j++) {
                rec[2 + j] = y[j];
                if(!isfinite(y[j])) {all_fin = 0;}
            }
            rec[12] = 1.0;
            d_valid(idx) = all_fin;
        });
}

#endif /* !GIZMO_ML_STANDALONE_TEST */
/* Single-Source-of-Truth orbit-averaged 3D element extractor (used identically in secular probe
 * training AND neural proposal inference so (a_eff, e_eff, E_mono) is 100% phase-invariant!). */
KOKKOS_INLINE_FUNCTION
static bool ml_ss_orbit_elements_3d_dev(const MlSsMonopoleSpline &sp, const MlSsPot3dShells &sh,
                                        const double r[3], const double v[3],
                                        double E0_l, double L_mag,
                                        const double er[3], const double et[3],
                                        double &E_mono_out, double &rp_out, double &ra_out,
                                        double &a_eff_out, double &e_eff_out)
{
    const double rn = sqrt(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]);
    const double vr = (r[0]*v[0] + r[1]*v[1] + r[2]*v[2]) / (rn > 1.0e-30 ? rn : 1.0e-30);
    double phi3d_avg = 0.0;
    if(sh.any_nonzero) {
        double p0 = 0.0, a0[3];
        ml_ss_eval_pot3d_dev(sh, r[0], r[1], r[2], p0, a0);
        phi3d_avg = p0;
    }

    double E_m = E0_l - phi3d_avg;
    double rp = 0.0, ra = 0.0, rc = 0.0;
    if(!ml_ss_find_turning_points_dev(sp, E_m, L_mag, rn, rp, ra, rc)) {return false;}
    double a_eff = 0.5 * (ra + rp);
    double e_eff = (ra > rp) ? ((ra - rp) / (ra + rp)) : 0.0;

    if(sh.any_nonzero) {
        /* 2 fixed-point orbit-average iterations over 8 time-weighted eccentric-anomaly points
         * in the instantaneous orbital plane -> removes 1st-order O(Phi_3d) phase dependence! */
        for(int it = 0; it < 2; it++) {
            double e_hat[3] = {er[0], er[1], er[2]};
            double q_hat[3] = {et[0], et[1], et[2]};
            if(e_eff >= 1.0e-5) {
                double ce = (a_eff - rn) / (a_eff * e_eff);
                if(ce >  1.0) {ce =  1.0;}
                if(ce < -1.0) {ce = -1.0;}
                double eta0 = acos(ce);
                if(vr < 0.0) {eta0 = -eta0;}
                const double nu0 = ml_ss_kepler_nu_dev(eta0, e_eff);
                const double cn = cos(nu0), sn = sin(nu0);
                for(int d = 0; d < 3; d++) {
                    e_hat[d] =  cn * er[d] - sn * et[d];
                    q_hat[d] =  sn * er[d] + cn * et[d];
                }
            }
            const double b_semi = a_eff * sqrt(1.0 - e_eff * e_eff > 0.0 ? 1.0 - e_eff * e_eff : 0.0);
            double w_sum = 0.0, p_sum = 0.0;
            for(int q = 0; q < 8; q++) {
                const double eta_q = ((double)q + 0.5) * (ML_SS_TWO_PI / 8.0);
                const double cq = cos(eta_q), sq = sin(eta_q);
                const double x_o = a_eff * (cq - e_eff);
                const double y_o = b_semi * sq;
                const double w_q = 1.0 - e_eff * cq;
                const double rx = x_o * e_hat[0] + y_o * q_hat[0];
                const double ry = x_o * e_hat[1] + y_o * q_hat[1];
                const double rz = x_o * e_hat[2] + y_o * q_hat[2];
                double pq = 0.0, aq[3];
                ml_ss_eval_pot3d_dev(sh, rx, ry, rz, pq, aq);
                p_sum += w_q * pq;
                w_sum += w_q;
            }
            phi3d_avg = (w_sum > 0.0) ? (p_sum / w_sum) : 0.0;
            E_m = E0_l - phi3d_avg;
            if(!ml_ss_find_turning_points_dev(sp, E_m, L_mag, rn, rp, ra, rc)) {return false;}
            a_eff = 0.5 * (ra + rp);
            e_eff = (ra > rp) ? ((ra - rp) / (ra + rp)) : 0.0;
        }
    }

    E_mono_out = E_m;
    rp_out = rp;
    ra_out = ra;
    a_eff_out = a_eff;
    e_eff_out = e_eff;
    return true;
}
#ifndef GIZMO_ML_STANDALONE_TEST

/* 3. GPU Stratified 4-Orbit Yoshida-4 Probe Generator in LEARNED 3D Potential (`Phi_mono + ss_pot_3d`)
 *    for Engine 1 `ss_secular_3d` Training (ZERO hardcoded analytic formulas!) */
void ml_ss_launch_secular_probe_kernel(
    const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *, Kokkos::DefaultExecutionSpace> &d_recs,
    const Kokkos::View<int *, Kokkos::DefaultExecutionSpace> &d_valid,
    int n_probes, const MlSsMonopoleSpline &sp, const MlSsPot3dShells &sh,
    const MlArchSpec &tor_arch, const double *d_tor_params)
{
    constexpr int STRIDE = 15; /* 8 inputs + 6 targets + 1 weight */
    const double ln_a_min  = log(sp.r_min * 0.8);
    const double ln_a_max  = log(sp.r_max * 1.2);
    const double ln_a_mid  = 0.5 * (ln_a_min + ln_a_max);
    const double ln_a_half = 0.5 * (ln_a_max - ln_a_min);
    Kokkos::parallel_for("ml_ss_secular_probes",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_probes),
        KOKKOS_LAMBDA(const int idx) {
            /* Deterministic Halton/LCG stratified 3D orbit sampling across (ln a, e, cos i, Omega, omega) */
            auto h_u = [](uint64_t seed) -> double {
                seed += 0x9e3779b97f4a7c15ULL;
                seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9ULL;
                seed = (seed ^ (seed >> 27)) * 0x94d049bb133111ebULL;
                seed = seed ^ (seed >> 31);
                return (double)(seed >> 11) * (1.0 / 9007199254740992.0);
            };
            const uint64_t b = (uint64_t)(idx + 1) * 7ULL;
            const double fa = h_u(b + 0ULL);
            const double ln_a = ln_a_min + fa * (ln_a_max - ln_a_min);
            const double a_eff = exp(ln_a);

            double e_eff = 0.0;
            if(idx % 16 == 0)      {e_eff = 0.0;}
            else if(idx % 16 == 1) {e_eff = 1.0e-4;}
            else                   {e_eff = 0.80 * h_u(b + 1ULL);}

            const double rp = a_eff * (1.0 - e_eff);
            const double ra = a_eff * (1.0 + e_eff);
            if(rp < sp.r_min * 1.1 || ra > sp.r_max * 0.90) {d_valid(idx) = 0; return;}

            const double cos_i = 2.0 * h_u(b + 2ULL) - 1.0;
            const double sin_i = sqrt(1.0 - cos_i * cos_i > 0.0 ? 1.0 - cos_i * cos_i : 0.0);
            const double big_O = ML_SS_TWO_PI * h_u(b + 3ULL);
            const double arg_w = ML_SS_TWO_PI * h_u(b + 4ULL);

            /* Monopole baseline (E_m, L, om_r_mono, om_phi_mono) */
            double ph_p = 0, dp_p = 0, d2p_p = 0, ph_a = 0, dp_a = 0, d2p_a = 0;
            ml_ss_spline_eval_dev(sp, rp, ph_p, dp_p, d2p_p);
            ml_ss_spline_eval_dev(sp, ra, ph_a, dp_a, d2p_a);
            double L0 = 0.0;
            if(e_eff < 1.0e-7) {
                L0 = rp * sqrt(rp * (dp_p > 0.0 ? dp_p : 1.0e-30));
            } else {
                const double denom = 0.5 * (1.0 / (rp * rp) - 1.0 / (ra * ra));
                const double L2 = (ph_a - ph_p) / denom;
                if(!(L2 > 0.0)) {d_valid(idx) = 0; return;}
                L0 = sqrt(L2);
            }

            /* Build initial 3D pericenter state (r, v) with orbital plane (e_hat, q_hat, L_hat) */
            const double cO = cos(big_O), sO = sin(big_O), cw = cos(arg_w), sw = sin(arg_w);
            const double e_hat[3] = {cO*cw - sO*sw*cos_i, sO*cw + cO*sw*cos_i, sw*sin_i};
            const double q_hat[3] = {-cO*sw - sO*cw*cos_i, -sO*sw + cO*cw*cos_i, cw*sin_i};
            const double L_hat[3] = {sO*sin_i, -cO*sin_i, cos_i};

            double r[3] = {rp * e_hat[0], rp * e_hat[1], rp * e_hat[2]};
            const double vp = L0 / rp;
            double v[3] = {vp * q_hat[0], vp * q_hat[1], vp * q_hat[2]};

            /* Extract canonical orbit-averaged (a_orb, e_orb) via EXACT SAME SSOT helper as inference! */
            double phi_i = 0.0, a_i[3];
            ml_ss_eval_learned_3d_dev(sp, sh, r[0], r[1], r[2], phi_i, a_i);
            const double E_i = 0.5 * (v[0]*v[0] + v[1]*v[1] + v[2]*v[2]) + phi_i;
            double E_m_orb = 0.0, rp_orb = 0.0, ra_orb = 0.0, a_orb = a_eff, e_orb = e_eff;
            if(!ml_ss_orbit_elements_3d_dev(sp, sh, r, v, E_i, L0, e_hat, q_hat,
                                            E_m_orb, rp_orb, ra_orb, a_orb, e_orb)) {
                d_valid(idx) = 0; return;
            }
            const double u_a = (log(a_orb) - ln_a_mid) / (ln_a_half > 1.0e-12 ? ln_a_half : 1.0);
            const double u_e = 2.0 * e_orb - 1.0;
            double tor_in[2] = {u_a, u_e}, tor_out[10] = {0.0};
            double buf_a[ML_MAX_ONLINE_WIDTH], buf_b[ML_MAX_ONLINE_WIDTH];
            ml_eval_forward(tor_arch, d_tor_params, nullptr, tor_in, tor_out, buf_a, buf_b);
            double om_r_ref = 0.0, om_phi_ref = 0.0;
            ml_ss_epicyclic_ref_dev(sp, a_orb, om_r_ref, om_phi_ref);
            const double om_r_mono   = om_r_ref   * exp(e_orb * tor_out[0]);
            const double om_phi_mono = om_phi_ref * exp(e_orb * tor_out[1]);
            const double T_mono      = ML_SS_TWO_PI / om_r_mono;

            /* 4-orbit Yoshida-4 probe in the LEARNED 3D potential (Phi_mono + ss_pot_3d)! */
            constexpr double CBRT2 = 1.2599210498948731647672106072782;
            constexpr double W1    = 1.0 / (2.0 - CBRT2);
            constexpr double W0    = -CBRT2 * W1;
            const double yc[4] = {0.5*W1, 0.5*(W0+W1), 0.5*(W0+W1), 0.5*W1};
            const double yd[3] = {W1, W0, W1};

            constexpr int N_ORB_PROBE = 4;
            constexpr int STEPS_PER_ORB = 96;
            const int n_steps = N_ORB_PROBE * STEPS_PER_ORB;
            const double h = (double)N_ORB_PROBE * T_mono / (double)n_steps;

            double om_sum[3] = {0.0, 0.0, 0.0};
            double psi_tot   = 0.0;
            double t_now     = 0.0;
            double vr_prev   = 0.0;
            int    n_peri    = 0;
            double t_peri_last = 0.0;
            double psi_peri_last = 0.0;

            for(int st = 0; st < n_steps; st++) {
                /* Accumulate exact instantaneous omega_inst = (L x (r x a)) / L^2 & dpsi = (L/r^2)*h */
                double phi_t = 0.0, acc[3] = {0, 0, 0};
                ml_ss_eval_learned_3d_dev(sp, sh, r[0], r[1], r[2], phi_t, acc);
                const double r2 = r[0]*r[0] + r[1]*r[1] + r[2]*r[2];
                const double Lv[3] = {r[1]*v[2] - r[2]*v[1], r[2]*v[0] - r[0]*v[2], r[0]*v[1] - r[1]*v[0]};
                const double L2 = Lv[0]*Lv[0] + Lv[1]*Lv[1] + Lv[2]*Lv[2];
                const double Ln = sqrt(L2 > 1.0e-60 ? L2 : 1.0e-60);
                const double tau[3] = {r[1]*acc[2] - r[2]*acc[1], r[2]*acc[0] - r[0]*acc[2], r[0]*acc[1] - r[1]*acc[0]};
                const double LxT[3] = {Lv[1]*tau[2] - Lv[2]*tau[1], Lv[2]*tau[0] - Lv[0]*tau[2], Lv[0]*tau[1] - Lv[1]*tau[0]};
                const double inv_L2 = 1.0 / (L2 > 1.0e-60 ? L2 : 1.0e-60);
                om_sum[0] += LxT[0] * inv_L2 * h;
                om_sum[1] += LxT[1] * inv_L2 * h;
                om_sum[2] += LxT[2] * inv_L2 * h;
                const double dpsi_step = (Ln / (r2 > 1.0e-60 ? r2 : 1.0e-60)) * h;
                psi_tot += dpsi_step;

                /* One Yoshida-4 step */
                for(int s = 0; s < 3; s++) {
                    r[0] += yc[s]*h*v[0]; r[1] += yc[s]*h*v[1]; r[2] += yc[s]*h*v[2];
                    ml_ss_eval_learned_3d_dev(sp, sh, r[0], r[1], r[2], phi_t, acc);
                    v[0] += yd[s]*h*acc[0]; v[1] += yd[s]*h*acc[1]; v[2] += yd[s]*h*acc[2];
                }
                r[0] += yc[3]*h*v[0]; r[1] += yc[3]*h*v[1]; r[2] += yc[3]*h*v[2];
                t_now += h;

                const double rn_new = sqrt(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]);
                const double vr_new = (r[0]*v[0] + r[1]*v[1] + r[2]*v[2]) / (rn_new > 1.0e-30 ? rn_new : 1.0e-30);
                if(st > 8 && vr_prev < 0.0 && vr_new >= 0.0) {
                    const double frac = (-vr_prev) / (vr_new - vr_prev + 1.0e-30);
                    t_peri_last   = (t_now - h) + frac * h;
                    psi_peri_last = (psi_tot - dpsi_step) + frac * dpsi_step;
                    n_peri++;
                }
                vr_prev = vr_new;
            }

            const double L_end_v[3] = {r[1]*v[2] - r[2]*v[1], r[2]*v[0] - r[0]*v[2], r[0]*v[1] - r[1]*v[0]};
            const double L_end = sqrt(L_end_v[0]*L_end_v[0] + L_end_v[1]*L_end_v[1] + L_end_v[2]*L_end_v[2]);

            const double t_tot = t_now;
            const double om_avg[3] = {om_sum[0] / t_tot, om_sum[1] / t_tot, om_sum[2] / t_tot};
            const double dlnL_dt   = (L_end > 1.0e-30 && L0 > 1.0e-30) ? (log(L_end / L0) / t_tot) : 0.0;

            double om_r_3d = om_r_mono;
            double om_phi_3d = psi_tot / t_tot;
            if(e_eff >= 1.0e-3 && n_peri >= 2 && t_peri_last > 0.0) {
                om_r_3d   = ML_SS_TWO_PI * (double)n_peri / t_peri_last;
                om_phi_3d = psi_peri_last / t_peri_last;
            } else {
                /* Near-circular: radial shift tracks azimuthal shift cleanly */
                om_r_3d   = om_r_mono * (om_phi_3d / (om_phi_mono > 1.0e-30 ? om_phi_mono : 1.0));
            }

            const double inv_om = 1.0 / (om_r_mono > 1.0e-30 ? om_r_mono : 1.0);
            double *rec = d_recs.data() + (size_t)idx * (size_t)STRIDE;
            /* Inputs [0..7]: [e_vec[3], L_hat[3], u_a, u_e] using exact SSOT (a_orb, e_orb)! */
            rec[0] = e_orb * e_hat[0];
            rec[1] = e_orb * e_hat[1];
            rec[2] = e_orb * e_hat[2];
            rec[3] = L_hat[0];
            rec[4] = L_hat[1];
            rec[5] = L_hat[2];
            rec[6] = u_a;
            rec[7] = u_e;
            /* Targets [8..13]: [omega_xyz/Omega_r, dlnL_dt/Omega_r, dOmega_r_rel, dOmega_phi_rel] */
            rec[8]  = om_avg[0] * inv_om;
            rec[9]  = om_avg[1] * inv_om;
            rec[10] = om_avg[2] * inv_om;
            rec[11] = dlnL_dt   * inv_om;
            rec[12] = (om_r_3d   - om_r_mono)   / (om_r_mono   > 1.0e-30 ? om_r_mono   : 1.0);
            rec[13] = (om_phi_3d - om_phi_mono) / (om_phi_mono > 1.0e-30 ? om_phi_mono : 1.0);
            rec[14] = 1.0;

            int ok = 1;
            for(int j = 0; j < 14; j++) {if(!isfinite(rec[j])) {ok = 0;}}
            if(fabs(rec[12]) > 0.5 || fabs(rec[13]) > 0.5) {ok = 0;}
            d_valid(idx) = ok;
        });
}

/* 4b-iii. Exact Interior-Only Self-Gravity Potential Kernel (v14 §2.4, P0-2 & P0-3):
 * Computes w_i = 0.5 * G * sum_{j != i, j in I} m_j * phi_pair(|x_i - x_j|, h_i, h_j, t_i, t_j)
 * using GIZMO's exact gravitational softening & pair-symmetrization rule STRICTLY over interior I! */
void ml_ss_launch_interior_self_grav_pot_kernel(
    const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *[6], Kokkos::DefaultExecutionSpace> &d_all,
    const Kokkos::View<double *, Kokkos::DefaultExecutionSpace> &d_w_loc,
    int n_all, int loc_offset, int n_local, double G_const)
{
#if defined(ADAPTIVE_GRAVSOFT_SYMMETRIZE_FORCE_BY_AVERAGING)
    const bool avg_on = true;
#else
    const bool avg_on = false;
#endif
    uint32_t ags_mask = 0u;
#if defined(ADAPTIVE_GRAVSOFT_FORGAS)
    ags_mask |= 1u;
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORALL)
    ags_mask |= 0x3Fu;
#endif
#if defined(SINGLE_STAR_SINK_DYNAMICS)
    const bool ss_gas_only = true;
#else
    const bool ss_gas_only = false;
#endif
    Kokkos::parallel_for("ml_ss_int_self_grav_w",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_local),
        KOKKOS_LAMBDA(const int k) {
            const int gi = loc_offset + k;
            const double xi = d_all(gi, 0), yi = d_all(gi, 1), zi = d_all(gi, 2);
            const double hi = d_all(gi, 4);
            const int ti    = (int)(d_all(gi, 5) + 0.5);
            double w_sum = 0.0;
            for(int j = 0; j < n_all; j++) {
                if(j == gi) {continue;}
                const double mj = d_all(j, 3);
                if(!(mj > 0.0)) {continue;}
                const double dx = xi - d_all(j, 0);
                const double dy = yi - d_all(j, 1);
                const double dz = zi - d_all(j, 2);
                const double r2 = dx*dx + dy*dy + dz*dz;
                const double hj = d_all(j, 4);
                const int tj    = (int)(d_all(j, 5) + 0.5);
                const double wp = ml_ss_native_pair_pot_dev(r2, hi, hj, ti, tj, avg_on, ags_mask, ss_gas_only);
                w_sum += mj * wp;
            }
            d_w_loc(k) = 0.5 * G_const * w_sum;
        });
}
#endif /* !GIZMO_ML_STANDALONE_TEST */

/* 4c. Mode 1 O(1) Neural Gas Propagator + Exact Propagated-Trajectory COOL_DISK_BETA Quadrature (P1-1):
 * Evaluates the actual propagated orbit position r(t_m) (eccentric radial + azimuthal + vertical
 * adiabatic oscillation) at N_COOL = 16 midpoint nodes along [0, dt_w] in registers on GPU,
 * querying gravity-only (sp_grav, sh_grav) for exact Omega(r_m) and 2nd-order Strang-split thermo! */
template <bool AllowInlineKdk = true>
KOKKOS_INLINE_FUNCTION
static bool ml_ss_eval_neural_gas_one_dev(
    const double r0_com[3], const double v0[3], double u0_raw, double lam_h, double pdv_scale_in,
    double dt_w, double r_cut, double F_max_phys,
    const MlSsMonopoleSpline &sp_eff, const MlSsPot3dShells &sh_eff,
    const MlSsMonopoleSpline &sp_grav, const MlSsPot3dShells &sh_grav,
    const MlArchSpec &tor_arch, const double *d_tor_params,
    const MlArchSpec &sec_arch, const double *d_sec_params,
    double xc0_0, double xc0_1, double xc0_2,
    double vc0_0, double vc0_1, double vc0_2,
    double ac0_0, double ac0_1, double ac0_2,
    int beta_on, double beta_v, double u_irr, double u_min,
    const MlSsAnchorTraj &anc_traj,
    double r1_out[3], double v1_out[3], double &E0_out, double &E1_out,
    double L0_out[3], double L1_out[3], double &u1_out, double &du_cool_out,
    int *path_out = nullptr, int *need_kdk_out = nullptr)
{
    if(path_out) {*path_out = 0;}
    if(need_kdk_out) {*need_kdk_out = 0;}
    if(!isfinite(u0_raw) || !isfinite(lam_h) || !isfinite(dt_w) || !(dt_w >= 0.0)) {return false;}
    double rb0[3] = {0.0, 0.0, 0.0}, vb0[3] = {0.0, 0.0, 0.0};
    double rb1[3] = {0.0, 0.0, 0.0}, vb1[3] = {0.0, 0.0, 0.0};
    if(anc_traj.active) {
        ml_ss_eval_anchor_traj_dev(anc_traj, 0.0, rb0, vb0);
        ml_ss_eval_anchor_traj_dev(anc_traj, dt_w, rb1, vb1);
    }
    const double r0[3] = {r0_com[0] - rb0[0], r0_com[1] - rb0[1], r0_com[2] - rb0[2]};
    const double v0_rel[3] = {v0[0] - vb0[0], v0[1] - vb0[1], v0[2] - vb0[2]};
    const double r0n   = sqrt(r0[0]*r0[0] + r0[1]*r0[1] + r0[2]*r0[2]);
    const double v0sq  = v0_rel[0]*v0_rel[0] + v0_rel[1]*v0_rel[1] + v0_rel[2]*v0_rel[2];
    double phi0_l = 0.0, a0_l[3] = {0, 0, 0};
    ml_ss_eval_learned_3d_dev(sp_eff, sh_eff, r0[0], r0[1], r0[2], phi0_l, a0_l);
    E0_out = 0.5 * v0sq + phi0_l;
    L0_out[0] = r0_com[1]*v0[2] - r0_com[2]*v0[1];
    L0_out[1] = r0_com[2]*v0[0] - r0_com[0]*v0[2];
    L0_out[2] = r0_com[0]*v0[1] - r0_com[1]*v0[0];
    const double L0_rel[3] = {
        r0[1]*v0_rel[2] - r0[2]*v0_rel[1],
        r0[2]*v0_rel[0] - r0[0]*v0_rel[2],
        r0[0]*v0_rel[1] - r0[1]*v0_rel[0]
    };

    const double ln_a_min  = log(sp_eff.r_min * 0.8);
    const double ln_a_max  = log(sp_eff.r_max * 1.2);
    const double ln_a_mid  = 0.5 * (ln_a_min + ln_a_max);
    const double ln_a_half = 0.5 * (ln_a_max - ln_a_min);

    auto kdk_fallback = [&]() -> bool {
        if constexpr (!AllowInlineKdk) {
            if(need_kdk_out) {*need_kdk_out = 1;}
            return false;
        } else {
        if(path_out) {*path_out = 3;}
        if(sh_eff.gas_disk_vert && sh_eff.vert_slab.valid) {
            const double nx = sh_eff.disk_axis[0], ny = sh_eff.disk_axis[1], nz = sh_eff.disk_axis[2];
            const double z0  = r0[0]*nx + r0[1]*ny + r0[2]*nz;
            const double vz0 = v0_rel[0]*nx + v0_rel[1]*ny + v0_rel[2]*nz;
            double R_vec[3] = {r0[0]-z0*nx, r0[1]-z0*ny, r0[2]-z0*nz};
            double vp[3]    = {v0_rel[0]-vz0*nx, v0_rel[1]-vz0*ny, v0_rel[2]-vz0*nz};
            const double eps_c = (sp_eff.r_min > 0.0) ? (1.0e-6 * sp_eff.r_min) : 1.0e-10;
            const double R0n = sqrt(R_vec[0]*R_vec[0] + R_vec[1]*R_vec[1] + R_vec[2]*R_vec[2] + eps_c*eps_c);
            double pR0 = 0.0, dpR0 = 0.0;
            ml_ss_eval_mono_only_dev(sp_eff, sh_eff, R0n, pR0, dpR0);
            double a2[3] = {-(dpR0/R0n)*R_vec[0], -(dpR0/R0n)*R_vec[1], -(dpR0/R0n)*R_vec[2]};
            double H0_p=1.0, vH0_p=0.0, sw0_p=0.0, u0_p=u_min, om_p=1.0;
            double H1_p=1.0, vH1_p=0.0, Au_p=1.0, Bu_p=0.0, Cq_p=0.0, Dq_p=0.0, Am_p=1.0, Bm_p=0.0;
            ml_ss_eval_vert_slab_dev(sh_eff.vert_slab, R0n, H0_p, vH0_p, sw0_p, u0_p, om_p,
                                     H1_p, vH1_p, Au_p, Bu_p, Cq_p, Dq_p, Am_p, Bm_p);
            double H_k = H0_p, vH_k = vH0_p, us_k = (u0_p > u_min) ? u0_p : u_min;
            const double gam1 = ML_SS_GAS_GAMMA - 1.0;
            const double sw_H02 = (sw0_p > 0.0 ? sw0_p : 0.0) * H0_p * H0_p;
            const double H_fl = 1.0e-8 * H0_p;
            double u_cur = (u0_raw > u_min) ? u0_raw : u_min, duc = 0.0, t_cur = 0.0, w_anc = 0.0;
            double rb_c[3] = {rb0[0], rb0[1], rb0[2]}, vb_c[3] = {vb0[0], vb0[1], vb0[2]};
            const double inv_tc0_fb = ml_ss_eval_inv_tc0_dev(
                sp_grav, sh_grav, R_vec[0], R_vec[1], R_vec[2],
                r0_com[0]+xc0_0, r0_com[1]+xc0_1, r0_com[2]+xc0_2, beta_on, beta_v);
            const double pdv_scale = (pdv_scale_in > 0.0 && isfinite(pdv_scale_in))
                ? pdv_scale_in
                : ml_ss_eval_pdv_scale_dev(
                      sh_eff, R_vec[0], R_vec[1], R_vec[2], beta_on, beta_v, u_irr, u_cur, inv_tc0_fb, dt_w);
            double h_prev_th = ml_ss_eval_hydro_enthalpy_dev(
                sp_eff, sh_eff, sp_grav, sh_grav, R_vec[0], R_vec[1], R_vec[2]);
            int st = 0;
            while(t_cur < dt_w && st < 500000) {
                const double amag = sqrt(a2[0]*a2[0]+a2[1]*a2[1]+a2[2]*a2[2]);
                const double Rn = sqrt(R_vec[0]*R_vec[0]+R_vec[1]*R_vec[1]+R_vec[2]*R_vec[2]+sp_eff.eps_c*sp_eff.eps_c);
                double h = (amag > 1.0e-30) ? (0.01 * sqrt(Rn / amag)) : (dt_w - t_cur);
                if(om_p > 1.0e-30 && h > 0.05 / om_p) {h = 0.05 / om_p;}
                if(h > dt_w - t_cur) {h = dt_w - t_cur;}
                if(!(h > 0.0) || !isfinite(h)) {return false;}
                const double hh = 0.5 * h;
                const double R_prev[3] = {R_vec[0], R_vec[1], R_vec[2]};
                const double a_prev[3] = {a2[0], a2[1], a2[2]};
                const double rb_prev[3] = {rb_c[0], rb_c[1], rb_c[2]};
                for(int d = 0; d < 3; d++) {vp[d] += hh * a2[d]; R_vec[d] += h * vp[d];}
                const double t_nxt = t_cur + h;
                if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, t_nxt, rb_c, vb_c);}
                const double Rn1 = sqrt(R_vec[0]*R_vec[0]+R_vec[1]*R_vec[1]+R_vec[2]*R_vec[2]+eps_c*eps_c);
                double pRn = 0.0, dpRn = 0.0;
                ml_ss_eval_mono_only_dev(sp_eff, sh_eff, Rn1, pRn, dpRn);
                for(int d = 0; d < 3; d++) {a2[d] = -(dpRn/Rn1)*R_vec[d];}
                if(anc_traj.active) {
                    w_anc += 0.5 * ((a_prev[0]+a2[0])*(rb_c[0]-rb_prev[0]) +
                                    (a_prev[1]+a2[1])*(rb_c[1]-rb_prev[1]) +
                                    (a_prev[2]+a2[2])*(rb_c[2]-rb_prev[2]));
                }
                for(int d = 0; d < 3; d++) {vp[d] += hh * a2[d];}
                const double H_old = H_k;
                const double accH0 = -om_p*om_p*H_k + gam1*us_k/H_k + sw_H02/(H_k*H_k*H_k);
                vH_k += hh * accH0; H_k += h * vH_k;
                if(H_k < H_fl) {H_k = H_fl; if(vH_k < 0.0) {vH_k = -vH_k;}}
                const double fac_v = pow(H_old / H_k, gam1);
                const double ec_s = (beta_on && beta_v > 0.0) ? exp(-h * om_p / beta_v) : 1.0;
                us_k = sqrt(fac_v) * (u_irr + (us_k * sqrt(fac_v) - u_irr) * ec_s);
                if(us_k < u_min) {us_k = u_min;}
                const double accH1 = -om_p*om_p*H_k + gam1*us_k/H_k + sw_H02/(H_k*H_k*H_k);
                vH_k += hh * accH1;
                const double h_nxt_th = ml_ss_eval_hydro_enthalpy_dev(
                    sp_eff, sh_eff, sp_grav, sh_grav, R_vec[0], R_vec[1], R_vec[2]);
                const double dp_sub = (h_nxt_th - h_prev_th) / ML_SS_GAS_GAMMA;
                h_prev_th = h_nxt_th;
                const double lam_tot = lam_h + ((h > 1.0e-30 && fac_v > 0.0) ? (log(fac_v) / h) : 0.0);
                double inv_sub = 0.0;
                if(beta_on && beta_v > 0.0) {
                    const double tm = t_cur + hh;
                    const double Rm[3] = {0.5*(R_prev[0]+R_vec[0]), 0.5*(R_prev[1]+R_vec[1]), 0.5*(R_prev[2]+R_vec[2])};
                    double rb_m[3] = {0.0, 0.0, 0.0}, vb_m[3] = {0.0, 0.0, 0.0};
                    if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, tm, rb_m, vb_m);}
                    double pg = 0.0, ag[3] = {0.0, 0.0, 0.0};
                    ml_ss_eval_learned_3d_dev(sp_grav, sh_grav, Rm[0], Rm[1], Rm[2], pg, ag);
                    const double xw0 = Rm[0] + rb_m[0] + xc0_0 + vc0_0*tm + 0.5*ac0_0*tm*tm;
                    const double xw1 = Rm[1] + rb_m[1] + xc0_1 + vc0_1*tm + 0.5*ac0_1*tm*tm;
                    const double xw2 = Rm[2] + rb_m[2] + xc0_2 + vc0_2*tm + 0.5*ac0_2*tm*tm;
                    const double rw  = sqrt(xw0*xw0 + xw1*xw1 + xw2*xw2);
                    const double agn = sqrt(ag[0]*ag[0] + ag[1]*ag[1] + ag[2]*ag[2]);
                    if(rw > 0.0 && agn > 0.0) {
                        const double om_g = sqrt(agn / rw);
                        if(om_g > 0.0 && isfinite(om_g)) {inv_sub = h * (om_g / beta_v);}
                    }
                }
                if(!ml_ss_strang_substep_thermo_dev(h, inv_sub, dp_sub, pdv_scale, lam_tot, u_irr, u_min,
                                                    beta_on, beta_v, u_cur, duc)) {return false;}
                t_cur = t_nxt; st++;
            }
            if(t_cur < dt_w * (1.0 - 1.0e-12)) {return false;}
            const double z1  = (H0_p > 1.0e-30) ? (z0 * (H_k / H0_p)) : z0;
            const double vz1 = (H0_p > 1.0e-30 && H_k > 1.0e-30)
                             ? ((vz0 - vH0_p * (z0 / H0_p)) * (H0_p / H_k) + vH_k * (z1 / H_k)) : vz0;
            r1_out[0]=R_vec[0]+z1*nx+rb1[0]; r1_out[1]=R_vec[1]+z1*ny+rb1[1]; r1_out[2]=R_vec[2]+z1*nz+rb1[2];
            v1_out[0]=vp[0]+vz1*nx+vb1[0];   v1_out[1]=vp[1]+vz1*ny+vb1[1];   v1_out[2]=vp[2]+vz1*nz+vb1[2];
            const double Rf = sqrt(R_vec[0]*R_vec[0]+R_vec[1]*R_vec[1]+R_vec[2]*R_vec[2]+eps_c*eps_c);
            double pRf = 0.0, dpRf = 0.0;
            ml_ss_eval_mono_only_dev(sp_eff, sh_eff, Rf, pRf, dpRf);
            E0_out = 0.5*((v0_rel[0]-vz0*nx)*(v0_rel[0]-vz0*nx)+(v0_rel[1]-vz0*ny)*(v0_rel[1]-vz0*ny)+(v0_rel[2]-vz0*nz)*(v0_rel[2]-vz0*nz)) + pR0;
            E1_out = 0.5*(vp[0]*vp[0]+vp[1]*vp[1]+vp[2]*vp[2]) + pRf - w_anc;
            L1_out[0]=r1_out[1]*v1_out[2]-r1_out[2]*v1_out[1];
            L1_out[1]=r1_out[2]*v1_out[0]-r1_out[0]*v1_out[2];
            L1_out[2]=r1_out[0]*v1_out[1]-r1_out[1]*v1_out[0];
            u1_out = u_cur; du_cool_out = duc;
            return isfinite(E1_out) && isfinite(u1_out) && isfinite(du_cool_out);
        }
        double r1[3] = {r0_com[0], r0_com[1], r0_com[2]}, v1[3] = {v0[0], v0[1], v0[2]};
        double a[3] = {a0_l[0], a0_l[1], a0_l[2]};
        double rb_c[3] = {rb0[0], rb0[1], rb0[2]}, vb_c[3] = {vb0[0], vb0[1], vb0[2]};
        double w_anc = 0.0;
        double h_prev_th = ml_ss_eval_hydro_enthalpy_dev(
            sp_eff, sh_eff, sp_grav, sh_grav, r0[0], r0[1], r0[2]);
        double u_cur = (u0_raw > u_min) ? u0_raw : u_min, duc = 0.0, t_cur = 0.0, ptmp = phi0_l;
        const double inv_tc0_fb = ml_ss_eval_inv_tc0_dev(
            sp_grav, sh_grav, r0[0], r0[1], r0[2],
            r0_com[0]+xc0_0, r0_com[1]+xc0_1, r0_com[2]+xc0_2, beta_on, beta_v);
        const double pdv_scale = (pdv_scale_in > 0.0 && isfinite(pdv_scale_in))
            ? pdv_scale_in
            : ml_ss_eval_pdv_scale_dev(
                  sh_eff, r0[0], r0[1], r0[2], beta_on, beta_v, u_irr, u_cur, inv_tc0_fb, dt_w);
        int st = 0;
        while(t_cur < dt_w && st < 500000) {
            const double amag = sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]);
            const double qx = r1[0]-rb_c[0], qy = r1[1]-rb_c[1], qz = r1[2]-rb_c[2];
            const double r_soft = sqrt(qx*qx + qy*qy + qz*qz + sp_eff.eps_c*sp_eff.eps_c);
            const double fac_orb = (anc_traj.active && anc_traj.use_kdk_mode) ? 0.01 : 0.06;
            double h = (amag > 1.0e-30) ? (fac_orb * sqrt(r_soft / amag)) : (dt_w - t_cur);
            if(h > dt_w - t_cur) {h = dt_w - t_cur;}
            if(!(h > 0.0) || !isfinite(h)) {return false;}
            const double hh = 0.5 * h;
            const double rp[3]      = {r1[0], r1[1], r1[2]};
            const double a_prev[3]  = {a[0], a[1], a[2]};
            const double rb_prev[3] = {rb_c[0], rb_c[1], rb_c[2]};
            for(int d = 0; d < 3; d++) {v1[d] += hh * a[d]; r1[d] += h * v1[d];}
            const double t_nxt = t_cur + h;
            if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, t_nxt, rb_c, vb_c);}
            ml_ss_eval_learned_3d_dev(sp_eff, sh_eff, r1[0]-rb_c[0], r1[1]-rb_c[1], r1[2]-rb_c[2], ptmp, a);
            if(anc_traj.active) {
                w_anc += 0.5 * ((a_prev[0]+a[0])*(rb_c[0]-rb_prev[0]) +
                                (a_prev[1]+a[1])*(rb_c[1]-rb_prev[1]) +
                                (a_prev[2]+a[2])*(rb_c[2]-rb_prev[2]));
            }
            for(int d = 0; d < 3; d++) {v1[d] += hh * a[d];}
            const double tm = t_cur + hh;
            double h_nxt_th = h_prev_th;
            if(sh_eff.gas_disk_vert) {
                h_nxt_th = ml_ss_eval_hydro_enthalpy_dev(
                    sp_eff, sh_eff, sp_grav, sh_grav, r1[0]-rb_c[0], r1[1]-rb_c[1], r1[2]-rb_c[2]);
            } else {
                double pg_n = 0.0, ag_n[3] = {0.0, 0.0, 0.0};
                ml_ss_eval_learned_3d_dev(sp_grav, sh_grav, r1[0]-rb_c[0], r1[1]-rb_c[1], r1[2]-rb_c[2], pg_n, ag_n);
                h_nxt_th = isfinite(ptmp - pg_n) ? (ptmp - pg_n) : h_prev_th;
            }
            const double dp_sub = (h_nxt_th - h_prev_th) / ML_SS_GAS_GAMMA;
            h_prev_th = h_nxt_th;
            double inv_sub = 0.0;
            if(beta_on && beta_v > 0.0) {
                const double rm[3] = {0.5*(rp[0]+r1[0]), 0.5*(rp[1]+r1[1]), 0.5*(rp[2]+r1[2])};
                double rb_m[3] = {0.0, 0.0, 0.0}, vb_m[3] = {0.0, 0.0, 0.0};
                if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, tm, rb_m, vb_m);}
                double pg_m = 0.0, ag_m[3] = {0.0, 0.0, 0.0};
                ml_ss_eval_learned_3d_dev(sp_grav, sh_grav, rm[0]-rb_m[0], rm[1]-rb_m[1], rm[2]-rb_m[2], pg_m, ag_m);
                const double xw0 = rm[0] + xc0_0 + vc0_0*tm + 0.5*ac0_0*tm*tm;
                const double xw1 = rm[1] + xc0_1 + vc0_1*tm + 0.5*ac0_1*tm*tm;
                const double xw2 = rm[2] + xc0_2 + vc0_2*tm + 0.5*ac0_2*tm*tm;
                const double rw  = sqrt(xw0*xw0 + xw1*xw1 + xw2*xw2);
                const double agn = sqrt(ag_m[0]*ag_m[0] + ag_m[1]*ag_m[1] + ag_m[2]*ag_m[2]);
                if(rw > 0.0 && agn > 0.0) {
                    const double om = sqrt(agn / rw);
                    if(om > 0.0 && isfinite(om)) {inv_sub = h * (om / beta_v);}
                }
            }
            if(!ml_ss_strang_substep_thermo_dev(h, inv_sub, dp_sub, pdv_scale, lam_h, u_irr, u_min,
                                                beta_on, beta_v, u_cur, duc)) {
                return false;
            }
            t_cur = t_nxt; st++;
        }
        if(t_cur < dt_w * (1.0 - 1.0e-12)) {return false;}
        double rb1_k[3] = {0.0, 0.0, 0.0}, vb1_k[3] = {0.0, 0.0, 0.0};
        if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, dt_w, rb1_k, vb1_k);}
        double p1 = 0.0, a1[3];
        ml_ss_eval_learned_3d_dev(sp_eff, sh_eff, r1[0]-rb1_k[0], r1[1]-rb1_k[1], r1[2]-rb1_k[2], p1, a1);
        if(!isfinite(u_cur) || !isfinite(duc)) {return false;}
        for(int d = 0; d < 3; d++) {r1_out[d] = r1[d]; v1_out[d] = v1[d];}
        E0_out = 0.5 * (v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2]) + phi0_l;
        E1_out = 0.5 * (v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2]) + p1 - w_anc;
        L0_out[0] = r0_com[1]*v0[2] - r0_com[2]*v0[1];
        L0_out[1] = r0_com[2]*v0[0] - r0_com[0]*v0[2];
        L0_out[2] = r0_com[0]*v0[1] - r0_com[1]*v0[0];
        L1_out[0] = r1[1]*v1[2] - r1[2]*v1[1];
        L1_out[1] = r1[2]*v1[0] - r1[0]*v1[2];
        L1_out[2] = r1[0]*v1[1] - r1[1]*v1[0];
        u1_out = u_cur; du_cool_out = duc;
        return isfinite(E1_out) && isfinite(u1_out) && isfinite(du_cool_out);
        } /* AllowInlineKdk */
    };

    if constexpr (AllowInlineKdk) {
        return kdk_fallback();
    } else {
    if(anc_traj.active && anc_traj.use_kdk_mode) {return kdk_fallback();}

    constexpr int N_COOL = 16;
    if(sh_eff.gas_disk_vert) {
        const double nx = sh_eff.disk_axis[0], ny = sh_eff.disk_axis[1], nz = sh_eff.disk_axis[2];
        const double z0  = r0[0]*nx + r0[1]*ny + r0[2]*nz;
        const double vz0 = v0_rel[0]*nx + v0_rel[1]*ny + v0_rel[2]*nz;
        const double R0[3]  = {r0[0] - z0*nx,      r0[1] - z0*ny,      r0[2] - z0*nz};
        const double vR0[3] = {v0_rel[0] - vz0*nx, v0_rel[1] - vz0*ny, v0_rel[2] - vz0*nz};
        const double R0n    = sqrt(R0[0]*R0[0] + R0[1]*R0[1] + R0[2]*R0[2]);
        const double Lz_2d  = (R0[1]*vR0[2] - R0[2]*vR0[1])*nx
                            + (R0[2]*vR0[0] - R0[0]*vR0[2])*ny
                            + (R0[0]*vR0[1] - R0[1]*vR0[0])*nz;
        const double L_2d_mag = fabs(Lz_2d);
        if(!(R0n > 1.0e-12) || !(L_2d_mag > 1.0e-20)) {return kdk_fallback();}
        const double sgn_L = (Lz_2d >= 0.0) ? 1.0 : -1.0;
        const double eR0[3] = {R0[0]/R0n, R0[1]/R0n, R0[2]/R0n};
        const double eT0[3] = {
            sgn_L * (ny*eR0[2] - nz*eR0[1]),
            sgn_L * (nz*eR0[0] - nx*eR0[2]),
            sgn_L * (nx*eR0[1] - ny*eR0[0])
        };
        const double vR0_rad = vR0[0]*eR0[0] + vR0[1]*eR0[1] + vR0[2]*eR0[2];
        double p0_s = 0.0, dp0_s = 0.0, d2p0_s = 0.0;
        ml_ss_spline_eval_dev(sp_eff, R0n, p0_s, dp0_s, d2p0_s);
        const double E_2d = 0.5 * (vR0[0]*vR0[0] + vR0[1]*vR0[1] + vR0[2]*vR0[2]) + p0_s;
        double rp_d = 0.0, ra_d = 0.0, rc_d = 0.0;
        if(!ml_ss_find_turning_points_dev(sp_eff, E_2d, L_2d_mag, R0n, rp_d, ra_d, rc_d)) {return kdk_fallback();}
        const double a_d = 0.5 * (ra_d + rp_d);
        const double e_d = (ra_d > rp_d) ? ((ra_d - rp_d) / (ra_d + rp_d)) : 0.0;
        if(e_d > 0.992 || a_d < sp_eff.r_min * 0.25 || a_d > sp_eff.r_max * 1.5) {return kdk_fallback();}

        const double u_ad = (log(a_d) - ln_a_mid) / (ln_a_half > 1.0e-12 ? ln_a_half : 1.0);
        const double u_ed = 2.0 * e_d - 1.0;
        double tor_in[2] = {u_ad, u_ed}, tor_out[10] = {0.0};
        double buf_a[ML_MAX_ONLINE_WIDTH], buf_b[ML_MAX_ONLINE_WIDTH];
        ml_eval_forward(tor_arch, d_tor_params, nullptr, tor_in, tor_out, buf_a, buf_b);
        double om_r_ref_d = 0.0, om_phi_ref_d = 0.0;
        ml_ss_epicyclic_ref_dev(sp_eff, a_d, om_r_ref_d, om_phi_ref_d);
        const double om_r_d   = om_r_ref_d   * exp(e_d * tor_out[0]);
        const double om_phi_d = om_phi_ref_d * exp(e_d * tor_out[1]);
        double a_mon_d[4] = {
            e_d * (-1.0 + tor_out[2]), e_d * tor_out[3], e_d * tor_out[4], e_d * tor_out[5]
        };
        ml_ss_project_monotone_coeffs_dev(a_mon_d);
        const double b_az_d[4] = {
            e_d * tor_out[6], e_d * tor_out[7], e_d * tor_out[8], e_d * tor_out[9]
        };
        double eta0_d = 0.0;
        if(e_d >= 1.0e-6) {
            double ce = (a_d - R0n) / (a_d * e_d);
            if(ce >  1.0) {ce =  1.0;}
            if(ce < -1.0) {ce = -1.0;}
            eta0_d = acos(ce);
            if(vR0_rad < 0.0) {eta0_d = -eta0_d;}
        }
        auto eval_Md = [&](double eta, double &Mv, double &dpv) {
            const double s1 = sin(eta), c1 = cos(eta);
            const double s2 = 2.0*s1*c1, c2 = 2.0*c1*c1 - 1.0;
            const double s3 = s2*c1 + c2*s1;
            const double s4 = 2.0*s2*c2;
            Mv = eta + a_mon_d[0]*s1 + 0.5*a_mon_d[1]*s2 + (1.0/3.0)*a_mon_d[2]*s3 + 0.25*a_mon_d[3]*s4;
            const double nu_k  = ml_ss_kepler_nu_dev(eta, e_d);
            const double M_kep = eta - e_d * s1;
            dpv = (nu_k - M_kep) + b_az_d[0]*s1 + b_az_d[1]*s2 + b_az_d[2]*s3 + b_az_d[3]*s4;
        };
        double M0_d = 0.0, dpsi0_d = 0.0;
        eval_Md(eta0_d, M0_d, dpsi0_d);

        /* R16 P0-2: O(1) Live Vertical Hydrostatic Virial Slab fast path (exact parity with M2 KDK slab!) */
        if(sh_eff.vert_slab.valid) {
            double eta1_d = 0.0, M1_d = 0.0, dpsi1_d = 0.0;
            if(!ml_ss_invert_monotone_M_dev(a_mon_d, M0_d + om_r_d * dt_w, eta1_d)) {return kdk_fallback();}
            eval_Md(eta1_d, M1_d, dpsi1_d);
            const double R1n    = (e_d >= 1.0e-6) ? (a_d * (1.0 - e_d * cos(eta1_d))) : R0n;
            const double dpsi_d = fmod(om_phi_d * dt_w + (dpsi1_d - dpsi0_d), ML_SS_TWO_PI);
            const double cpd = cos(dpsi_d), spd = sin(dpsi_d);
            double p1_s = 0.0, dp1_s = 0.0, d2p1_s = 0.0;
            ml_ss_spline_eval_dev(sp_eff, R1n, p1_s, dp1_s, d2p1_s);
            const double vt1_d = L_2d_mag / R1n;
            const double v2_2d = 2.0 * (E_2d - p1_s);
            const double vr1_d = (v2_2d > vt1_d * vt1_d)
                ? (((e_d >= 1.0e-6) ? (sin(eta1_d) >= 0.0 ? 1.0 : -1.0) : (vR0_rad >= 0.0 ? 1.0 : -1.0))
                   * sqrt(v2_2d - vt1_d * vt1_d))
                : 0.0;
            double H0_p=1.0, vH0_p=0.0, sw0_p=0.0, u0_p=u_min, om_p=1.0;
            double H1_p=1.0, vH1_p=0.0, Au_p=1.0, Bu_p=0.0, Cq_p=0.0, Dq_p=0.0, Am_p=1.0, Bm_p=0.0;
            ml_ss_eval_vert_slab_dev(sh_eff.vert_slab, R0n, H0_p, vH0_p, sw0_p, u0_p, om_p,
                                     H1_p, vH1_p, Au_p, Bu_p, Cq_p, Dq_p, Am_p, Bm_p);
            const double z1  = (H0_p > 1.0e-30) ? (z0 * (H1_p / H0_p)) : z0;
            const double vz1 = (H0_p > 1.0e-30 && H1_p > 1.0e-30)
                             ? ((vz0 - vH0_p * (z0 / H0_p)) * (H0_p / H1_p) + vH1_p * (z1 / H1_p)) : vz0;
            for(int d = 0; d < 3; d++) {
                const double eR1 =  cpd * eR0[d] + spd * eT0[d];
                const double eT1 = -spd * eR0[d] + cpd * eT0[d];
                r1_out[d] = R1n * eR1 + z1 * sh_eff.disk_axis[d] + rb1[d];
                v1_out[d] = vr1_d * eR1 + vt1_d * eT1 + vz1 * sh_eff.disk_axis[d] + vb1[d];
            }
            const double E1_2d = 0.5 * (vr1_d*vr1_d + vt1_d*vt1_d) + p1_s;
            if(!isfinite(E1_2d) || fabs(E1_2d - E_2d) > 1.0e-4 * (fabs(E_2d) + 1.0e-12)) {
                return kdk_fallback();
            }
            double tab_cr_p = 0.0, tab_ueq_p = 0.0;
            ml_ss_eval_vert_slab_cool_dev(sh_eff.vert_slab, R0n, tab_cr_p, tab_ueq_p);
            const bool is_tab_cool_p = (!beta_on || !(beta_v > 0.0)) && (tab_cr_p > 0.0);
            const double u_init = (u0_raw > u_min) ? u0_raw : u_min;
            /* Under tabulated COOLING, vertical slab cooled us_k to drive H(t) accurately, while
             * ss_eval_tabulated_cooling_step() applies exact cooling right after -> pass pure adiabatic
             * vertical PdV factor (H0/H1)^(gamma-1) here to avoid double-cooling! */
            const double fac_v_ad = (is_tab_cool_p && H0_p > 1.0e-30 && H1_p > 1.0e-30)
                                  ? pow(H0_p / H1_p, ML_SS_GAS_GAMMA - 1.0) : 1.0;
            double u_base = is_tab_cool_p ? (u_init * fac_v_ad) : (Au_p * u_init + Bu_p);
            double duc_base = is_tab_cool_p ? 0.0 : (Cq_p * u_init + Dq_p);
            /* Conservative lower bound over [0, dt_w] evaluated per bracketing shell at member's own u_init. */
            double u_base_min = is_tab_cool_p ? (u_base < u_init ? u_base : u_init)
                                              : ml_ss_eval_vert_slab_floor_lb_dev(sh_eff.vert_slab, R0n, u_init);
            const double eff_cool_r = (beta_on && beta_v > 0.0 && om_p > 1.0e-30) ? (om_p / beta_v)
                                    : (is_tab_cool_p ? tab_cr_p : 0.0);
            const double tau_eff = (eff_cool_r > 1.0e-30)
                                 ? ((1.0 - exp(-dt_w * eff_cool_r)) / eff_cool_r) : dt_w;
            if(fabs(lam_h * tau_eff) > 0.05) {return kdk_fallback();}
            if(fabs(lam_h * tau_eff) > 1.0e-12) {
                const double fl = exp(lam_h * tau_eff);
                u_base *= fl;
                u_base_min *= (fl < 1.0 ? fl : 1.0);
            }
            const double u_ref_s = ((u_init > u_irr) ? u_init : u_irr) + u_min + 1.0e-30;
            double du_rad = 0.0, duc_rad = 0.0, du_rad_min = 0.0;
            if(e_d >= 1.0e-6) {
                const double inv_tc0_s = ml_ss_eval_inv_tc0_dev(
                    sp_grav, sh_grav, R0[0], R0[1], R0[2],
                    r0_com[0]+xc0_0, r0_com[1]+xc0_1, r0_com[2]+xc0_2, beta_on, beta_v);
                const double pdv_sc_s = (pdv_scale_in > 0.0 && isfinite(pdv_scale_in))
                    ? pdv_scale_in
                    : ml_ss_eval_pdv_scale_dev(
                          sh_eff, R0[0], R0[1], R0[2], beta_on, beta_v, u_irr, u_init, inv_tc0_s, dt_w);
                auto eval_slab_rad = [&](double dM_arg, double tm_eval, double &inv_tc_out, double &h_out) -> bool {
                    double eta_q = 0.0, Mq = 0.0, dpsiq = 0.0;
                    if(!ml_ss_invert_monotone_M_dev(a_mon_d, M0_d + dM_arg, eta_q)) {return false;}
                    eval_Md(eta_q, Mq, dpsiq);
                    const double Rqn = a_d * (1.0 - e_d * cos(eta_q));
                    const double dpsi_q = fmod(om_phi_d * tm_eval + (dpsiq - dpsi0_d), ML_SS_TWO_PI);
                    const double cpq = cos(dpsi_q), spq = sin(dpsi_q);
                    const double rq_vec[3] = {
                        Rqn * (cpq * eR0[0] + spq * eT0[0]),
                        Rqn * (cpq * eR0[1] + spq * eT0[1]),
                        Rqn * (cpq * eR0[2] + spq * eT0[2])
                    };
                    double pg = 0.0, ag[3] = {0.0, 0.0, 0.0};
                    ml_ss_eval_learned_3d_dev(sp_grav, sh_grav, rq_vec[0], rq_vec[1], rq_vec[2], pg, ag);
                    double rb_q[3] = {rb0[0], rb0[1], rb0[2]}, vb_q[3] = {vb0[0], vb0[1], vb0[2]};
                    if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, tm_eval, rb_q, vb_q);}
                    const double xw0 = rq_vec[0] + rb_q[0] + xc0_0 + vc0_0*tm_eval + 0.5*ac0_0*tm_eval*tm_eval;
                    const double xw1 = rq_vec[1] + rb_q[1] + xc0_1 + vc0_1*tm_eval + 0.5*ac0_1*tm_eval*tm_eval;
                    const double xw2 = rq_vec[2] + rb_q[2] + xc0_2 + vc0_2*tm_eval + 0.5*ac0_2*tm_eval*tm_eval;
                    const double rw  = sqrt(xw0*xw0 + xw1*xw1 + xw2*xw2);
                    const double agn = sqrt(ag[0]*ag[0] + ag[1]*ag[1] + ag[2]*ag[2]);
                    inv_tc_out = (rw > 0.0 && agn > 0.0 && beta_v > 0.0) ? (sqrt(agn / rw) / beta_v) : 0.0;
                    h_out = ml_ss_eval_hydro_enthalpy_dev(sp_eff, sh_eff, sp_grav, sh_grav, rq_vec[0], rq_vec[1], rq_vec[2]);
                    return isfinite(inv_tc_out) && isfinite(h_out);
                };
                /* With vert_slab.valid==1, ml_ss_eval_hydro_enthalpy_dev depends SOLELY on R(dM)
                 * (mono(R) - grav_midplane_axisym(R)) — mathematically 2*pi-periodic in dM! */
                const bool cert_per = true;
                if(!ml_ss_cycle_decomposed_betacool_pdv_dev(
                        dt_w, om_r_d, 0.0, 0.0, pdv_sc_s, 0.0, u_min, beta_on, beta_v,
                        eval_slab_rad, du_rad, duc_rad, &du_rad_min, true, u_ref_s, cert_per)) {
                    return kdk_fallback();
                }
                const double fac_h_end = (H0_p > 1.0e-30 && H1_p > 1.0e-30) ? pow(H0_p / H1_p, ML_SS_GAS_GAMMA - 1.0) : 1.0;
                const double max_dur   = (fabs(du_rad) > fabs(du_rad_min)) ? fabs(du_rad) : fabs(du_rad_min);
                const double damp_c    = (eff_cool_r > 1.0e-30) ? exp(-dt_w * eff_cool_r) : 1.0;
                const double late_h    = (H1_p > 1.0e-30) ? ((ML_SS_GAS_GAMMA - 1.0) * fabs(vH1_p) * tau_eff / H1_p) : 0.0;
                if((fabs(fac_h_end - 1.0) * damp_c + late_h) * max_dur > 0.02 * u_ref_s) {
                    return kdk_fallback();
                }
            }
            if(!(u_base_min + du_rad_min > 1.01 * u_min) || !(u_base + du_rad > 1.01 * u_min)) {
                return kdk_fallback();
            }
            const double u_comb = u_base + du_rad;
            E0_out = E_2d;
            E1_out = E1_2d;
            L1_out[0] = r1_out[1]*v1_out[2] - r1_out[2]*v1_out[1];
            L1_out[1] = r1_out[2]*v1_out[0] - r1_out[0]*v1_out[2];
            L1_out[2] = r1_out[0]*v1_out[1] - r1_out[1]*v1_out[0];
            u1_out      = (u_comb > u_min) ? u_comb : u_min;
            du_cool_out = duc_base + duc_rad + (u1_out - u_comb);
            if(path_out) {*path_out = 4;}
            return isfinite(E1_out) && isfinite(r1_out[0]) && isfinite(v1_out[0]) && isfinite(u1_out) && isfinite(du_cool_out);
        }

        const double kz_orb = ml_ss_disk_kz_orb_dev(sp_eff, sh_eff, R0n, z0, vz0);
        const double nu0 = (dp0_s > 0.0 && kz_orb > 0.0) ? sqrt(kz_orb * dp0_s / R0n) : 0.0;

        /* Phase-averaged radial-periodic vertical frequency + remainder (P1-1: ZERO 16-cycle aliasing!) */
        const double n_cyc_z = (om_r_d > 1.0e-18 && dt_w > 0.0) ? floor(om_r_d * dt_w / ML_SS_TWO_PI) : 0.0;
        const double dt_cyc_z = (om_r_d > 1.0e-18) ? (ML_SS_TWO_PI / om_r_d) : 0.0;
        const double dt_full_z = n_cyc_z * dt_cyc_z;
        const double dt_rem_z  = dt_w - dt_full_z;
        double th_z_cum = 0.0, nu_cyc_bar = nu0;
        if(n_cyc_z >= 1.0 && dt_full_z > 0.0) {
            double sum_nu = 0.0;
            for(int q = 0; q < N_COOL; q++) {
                const double dM_q = ((double)q + 0.5) * (ML_SS_TWO_PI / (double)N_COOL);
                double eta_q = 0.0;
                if(!ml_ss_invert_monotone_M_dev(a_mon_d, M0_d + dM_q, eta_q)) {return kdk_fallback();}
                const double Rqn = (e_d >= 1.0e-6) ? (a_d * (1.0 - e_d * cos(eta_q))) : R0n;
                double pq_s = 0.0, dpq_s = 0.0, d2pq_s = 0.0;
                ml_ss_spline_eval_dev(sp_eff, Rqn, pq_s, dpq_s, d2pq_s);
                sum_nu += (dpq_s > 0.0 && kz_orb > 0.0) ? sqrt(kz_orb * dpq_s / Rqn) : 0.0;
            }
            nu_cyc_bar = sum_nu / (double)N_COOL;
            th_z_cum += nu_cyc_bar * dt_full_z;
        }
        if(dt_rem_z > 1.0e-15 * dt_w) {
            const double dt_rz = dt_rem_z / (double)N_COOL;
            for(int m = 0; m < N_COOL; m++) {
                const double tm = dt_full_z + ((double)m + 0.5) * dt_rz;
                double eta_m = 0.0;
                if(!ml_ss_invert_monotone_M_dev(a_mon_d, M0_d + om_r_d * tm, eta_m)) {return kdk_fallback();}
                const double Rmn = (e_d >= 1.0e-6) ? (a_d * (1.0 - e_d * cos(eta_m))) : R0n;
                double pm_s = 0.0, dpm_s = 0.0, d2pm_s = 0.0;
                ml_ss_spline_eval_dev(sp_eff, Rmn, pm_s, dpm_s, d2pm_s);
                const double nu_m = (dpm_s > 0.0 && kz_orb > 0.0) ? sqrt(kz_orb * dpm_s / Rmn) : 0.0;
                th_z_cum += nu_m * dt_rz;
            }
        }
        const double nu_bar = (dt_w > 1.0e-30) ? (th_z_cum / dt_w) : nu0;
        auto eval_state_disk_at = [&](double dM_arg, double tm_eval, double &inv_tc_out, double &h_baro_out) -> bool {
            double eta_q = 0.0, Mq = 0.0, dpsiq = 0.0;
            if(!ml_ss_invert_monotone_M_dev(a_mon_d, M0_d + dM_arg, eta_q)) {return false;}
            eval_Md(eta_q, Mq, dpsiq);
            const double Rqn = (e_d >= 1.0e-6) ? (a_d * (1.0 - e_d * cos(eta_q))) : R0n;
            const double dpsi_q = fmod(om_phi_d * tm_eval + (dpsiq - dpsi0_d), ML_SS_TWO_PI);
            const double cpq = cos(dpsi_q), spq = sin(dpsi_q);
            double pq_s = 0.0, dpq_s = 0.0, d2pq_s = 0.0;
            ml_ss_spline_eval_dev(sp_eff, Rqn, pq_s, dpq_s, d2pq_s);
            const double nu_q = (dpq_s > 0.0 && kz_orb > 0.0) ? sqrt(kz_orb * dpq_s / Rqn) : 0.0;
            double zq = z0 + vz0 * tm_eval;
            if(nu0 > 1.0e-12 && nu_q > 1.0e-12) {
                double s_q = sqrt(nu0 / nu_q);
                if(s_q > 2.0) {s_q = 2.0;}
                if(s_q < 0.5) {s_q = 0.5;}
                const double th_q = nu_bar * tm_eval;
                zq = s_q * (z0 * cos(th_q) + (vz0 / nu0) * sin(th_q));
            }
            const double rq_vec[3] = {
                Rqn * (cpq * eR0[0] + spq * eT0[0]) + zq * nx,
                Rqn * (cpq * eR0[1] + spq * eT0[1]) + zq * ny,
                Rqn * (cpq * eR0[2] + spq * eT0[2]) + zq * nz
            };
            double pg = 0.0, ag[3] = {0.0, 0.0, 0.0};
            ml_ss_eval_learned_3d_dev(sp_grav, sh_grav, rq_vec[0], rq_vec[1], rq_vec[2], pg, ag);
            double rb_q[3] = {rb0[0], rb0[1], rb0[2]}, vb_q[3] = {vb0[0], vb0[1], vb0[2]};
            if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, tm_eval, rb_q, vb_q);}
            const double xw0 = rq_vec[0] + rb_q[0] + xc0_0 + vc0_0*tm_eval + 0.5*ac0_0*tm_eval*tm_eval;
            const double xw1 = rq_vec[1] + rb_q[1] + xc0_1 + vc0_1*tm_eval + 0.5*ac0_1*tm_eval*tm_eval;
            const double xw2 = rq_vec[2] + rb_q[2] + xc0_2 + vc0_2*tm_eval + 0.5*ac0_2*tm_eval*tm_eval;
            const double rw  = sqrt(xw0*xw0 + xw1*xw1 + xw2*xw2);
            const double agn = sqrt(ag[0]*ag[0] + ag[1]*ag[1] + ag[2]*ag[2]);
            inv_tc_out = (rw > 0.0 && agn > 0.0 && beta_v > 0.0) ? (sqrt(agn / rw) / beta_v) : 0.0;
            h_baro_out = ml_ss_eval_hydro_enthalpy_dev(sp_eff, sh_eff, sp_grav, sh_grav, rq_vec[0], rq_vec[1], rq_vec[2]);
            return isfinite(inv_tc_out) && isfinite(h_baro_out);
        };

        double eta1_d = 0.0, M1_d = 0.0, dpsi1_d = 0.0;
        if(!ml_ss_invert_monotone_M_dev(a_mon_d, M0_d + om_r_d * dt_w, eta1_d)) {return kdk_fallback();}
        eval_Md(eta1_d, M1_d, dpsi1_d);
        double R1n = (e_d >= 1.0e-6) ? (a_d * (1.0 - e_d * cos(eta1_d))) : R0n;
        const double dpsi_d = fmod(om_phi_d * dt_w + (dpsi1_d - dpsi0_d), ML_SS_TWO_PI);
        const double cpd = cos(dpsi_d), spd = sin(dpsi_d);
        double p1_s = 0.0, dp1_s = 0.0, d2p1_s = 0.0;
        ml_ss_spline_eval_dev(sp_eff, R1n, p1_s, dp1_s, d2p1_s);
        double vt1_d = L_2d_mag / R1n;
        const double v2_2d = 2.0 * (E_2d - p1_s);
        double vr1_d = (v2_2d > vt1_d * vt1_d)
            ? (((e_d >= 1.0e-6) ? (sin(eta1_d) >= 0.0 ? 1.0 : -1.0) : (vR0_rad >= 0.0 ? 1.0 : -1.0))
               * sqrt(v2_2d - vt1_d * vt1_d))
            : 0.0;
        const double nu1 = (dp1_s > 0.0 && kz_orb > 0.0) ? sqrt(kz_orb * dp1_s / R1n) : 0.0;
        double z1 = z0 + vz0 * dt_w, vz1 = vz0;
        if(nu0 > 1.0e-12 && nu1 > 1.0e-12) {
            double s_ad = sqrt(nu0 / nu1);
            if(s_ad > 2.0) {s_ad = 2.0;}
            if(s_ad < 0.5) {s_ad = 0.5;}
            const double cz = cos(th_z_cum), sz = sin(th_z_cum);
            z1  = s_ad * (z0 * cz + (vz0 / nu0) * sz);
            vz1 = (1.0 / s_ad) * (-nu0 * z0 * sz + vz0 * cz);
        }
        for(int d = 0; d < 3; d++) {
            const double eR1 =  cpd * eR0[d] + spd * eT0[d];
            const double eT1 = -spd * eR0[d] + cpd * eT0[d];
            r1_out[d] = R1n * eR1 + z1 * sh_eff.disk_axis[d];
            v1_out[d] = vr1_d * eR1 + vt1_d * eT1 + vz1 * sh_eff.disk_axis[d];
        }
        double phi1_phys = 0.0, a1_phys[3] = {0, 0, 0};
        ml_ss_eval_learned_3d_dev(sp_eff, sh_eff, r1_out[0], r1_out[1], r1_out[2], phi1_phys, a1_phys);
        /* Strictly L_z-preserving 3D orbital energy closure (P1-2): hold azimuthal velocity vt1_d
         * (and R1n, hence L_z = R1n * vt1_d) strictly fixed! If anharmonic vertical overshoot makes
         * V_eff(R1n, z1) > E0_out, bisect |z1| toward z=0 at fixed (R1n, vt1_d); then close exact
         * E1_out == E0_out via meridional-only (vr1_d, vz1), else fall back to kdk_fallback()! */
        double v_mer_tgt_sq = 2.0 * (E0_out - phi1_phys) - vt1_d * vt1_d;
        if(v_mer_tgt_sq < 0.0 && fabs(z1) > 1.0e-12) {
            double r_mid_z[3];
            for(int d = 0; d < 3; d++) {
                const double eR1 = cpd * eR0[d] + spd * eT0[d];
                r_mid_z[d] = R1n * eR1;
            }
            double phi_z0 = 0.0, a_z0[3] = {0, 0, 0};
            ml_ss_eval_learned_3d_dev(sp_eff, sh_eff, r_mid_z[0], r_mid_z[1], r_mid_z[2], phi_z0, a_z0);
            if(2.0 * (E0_out - phi_z0) - vt1_d * vt1_d >= 0.0) {
                double s_lo = 0.0, s_hi = 1.0;
                for(int it = 0; it < 12; it++) {
                    const double s_mid = 0.5 * (s_lo + s_hi);
                    const double z_try = s_mid * z1;
                    double r_try[3];
                    for(int d = 0; d < 3; d++) {
                        const double eR1 = cpd * eR0[d] + spd * eT0[d];
                        r_try[d] = R1n * eR1 + z_try * sh_eff.disk_axis[d];
                    }
                    double p_try = 0.0, a_try[3] = {0, 0, 0};
                    ml_ss_eval_learned_3d_dev(sp_eff, sh_eff, r_try[0], r_try[1], r_try[2], p_try, a_try);
                    if(2.0 * (E0_out - p_try) - vt1_d * vt1_d >= 0.0) {s_lo = s_mid;} else {s_hi = s_mid;}
                }
                z1 *= s_lo;
                for(int d = 0; d < 3; d++) {
                    const double eR1 = cpd * eR0[d] + spd * eT0[d];
                    r1_out[d] = R1n * eR1 + z1 * sh_eff.disk_axis[d];
                }
                ml_ss_eval_learned_3d_dev(sp_eff, sh_eff, r1_out[0], r1_out[1], r1_out[2], phi1_phys, a1_phys);
                v_mer_tgt_sq = 2.0 * (E0_out - phi1_phys) - vt1_d * vt1_d;
            }
        }
        if(v_mer_tgt_sq < 0.0 && R0n > 1.0e-12) {
            /* Radial turning-point overshoot at z=0 (e.g., near r_min spline boundary): bisect R1n
             * toward R0n updating vt1_d = L_2d_mag / R_try at every step so L_z = R * vt is BITWISE-EXACT!
             * At (R0n, z=0), 2*(E0_out - Phi_eff(R0n, 0)) - (L_2d/R0n)^2 = vR0^2 + vz0^2 + 2*(Phi(R0,z0)-Phi(R0,0)) >= 0
             * holds identically in ml_ss_eval_learned_3d_dev even across spline/c0 boundaries! */
            double r_0_vec[3];
            for(int d = 0; d < 3; d++) {
                const double eR1 = cpd * eR0[d] + spd * eT0[d];
                r_0_vec[d] = R0n * eR1;
            }
            double phi_r0 = 0.0, a_r0[3] = {0, 0, 0};
            ml_ss_eval_learned_3d_dev(sp_eff, sh_eff, r_0_vec[0], r_0_vec[1], r_0_vec[2], phi_r0, a_r0);
            const double vt_r0 = L_2d_mag / R0n;
            if(2.0 * (E0_out - phi_r0) - vt_r0 * vt_r0 >= 0.0) {
                double t_lo = 0.0, t_hi = 1.0;
                for(int it = 0; it < 16; it++) {
                    const double t_mid = 0.5 * (t_lo + t_hi);
                    const double R_try = (1.0 - t_mid) * R1n + t_mid * R0n;
                    const double vt_try = L_2d_mag / R_try;
                    double r_try[3];
                    for(int d = 0; d < 3; d++) {
                        const double eR1 = cpd * eR0[d] + spd * eT0[d];
                        r_try[d] = R_try * eR1;
                    }
                    double p_try = 0.0, a_try[3] = {0, 0, 0};
                    ml_ss_eval_learned_3d_dev(sp_eff, sh_eff, r_try[0], r_try[1], r_try[2], p_try, a_try);
                    if(2.0 * (E0_out - p_try) - vt_try * vt_try >= 0.0) {t_hi = t_mid;} else {t_lo = t_mid;}
                }
                const double R_new = (1.0 - t_hi) * R1n + t_hi * R0n;
                if(fabs(R_new - R1n) <= 0.05 * R1n) {
                    R1n   = R_new;
                    vt1_d = L_2d_mag / R1n;
                    z1    = 0.0;
                    for(int d = 0; d < 3; d++) {
                        const double eR1 =  cpd * eR0[d] + spd * eT0[d];
                        const double eT1 = -spd * eR0[d] + cpd * eT0[d];
                        r1_out[d] = R1n * eR1;
                        v1_out[d] = vr1_d * eR1 + vt1_d * eT1 + vz1 * sh_eff.disk_axis[d];
                    }
                    ml_ss_eval_learned_3d_dev(sp_eff, sh_eff, r1_out[0], r1_out[1], r1_out[2], phi1_phys, a1_phys);
                    v_mer_tgt_sq = 2.0 * (E0_out - phi1_phys) - vt1_d * vt1_d;
                }
            }
        }
        const double v_mer_sq = vr1_d * vr1_d + vz1 * vz1;
        const double v_tot_sq = vt1_d * vt1_d + v_mer_sq;
        if(v_mer_tgt_sq >= 0.0 && isfinite(v_mer_tgt_sq) &&
           fabs(v_mer_tgt_sq - v_mer_sq) <= 0.05 * (v_tot_sq + 1.0e-30)) {
            if(v_mer_sq > 1.0e-30) {
                const double sm = sqrt(v_mer_tgt_sq / v_mer_sq);
                vr1_d *= sm;
                vz1   *= sm;
            } else {
                const double sgn = (e_d >= 1.0e-6) ? (sin(eta1_d) >= 0.0 ? 1.0 : -1.0) : (vR0_rad >= 0.0 ? 1.0 : -1.0);
                vr1_d = sgn * sqrt(v_mer_tgt_sq);
                vz1   = 0.0;
            }
            for(int d = 0; d < 3; d++) {
                const double eR1 =  cpd * eR0[d] + spd * eT0[d];
                const double eT1 = -spd * eR0[d] + cpd * eT0[d];
                v1_out[d] = vr1_d * eR1 + vt1_d * eT1 + vz1 * sh_eff.disk_axis[d];
            }
        }
        E1_out = 0.5 * (v1_out[0]*v1_out[0] + v1_out[1]*v1_out[1] + v1_out[2]*v1_out[2]) + phi1_phys;
        if(!isfinite(E1_out) || fabs(E1_out - E0_out) > 1.0e-4 * (fabs(E0_out) + 1.0e-12)) {
            return kdk_fallback();
        }
        double u_cur = (u0_raw > u_min) ? u0_raw : u_min, duc_tot = 0.0;
        const double inv_tc0_d = ml_ss_eval_inv_tc0_dev(
            sp_grav, sh_grav, r0[0], r0[1], r0[2],
            r0_com[0]+xc0_0, r0_com[1]+xc0_1, r0_com[2]+xc0_2, beta_on, beta_v);
        const double pdv_scale = (pdv_scale_in > 0.0 && isfinite(pdv_scale_in))
            ? pdv_scale_in
            : ml_ss_eval_pdv_scale_dev(
                  sh_eff, r0[0], r0[1], r0[2], beta_on, beta_v, u_irr, u_cur, inv_tc0_d, dt_w);
        const bool has_vert_hz = (sh_eff.disk_kz < 1.0 - 1.0e-12 && nu_bar > 1.0e-12 &&
                                  (fabs(z0) > 1.0e-12 || fabs(vz0) > 1.0e-12));
        if(has_vert_hz && e_d >= 1.0e-6) {
            /* Certified 2-frequency (om_r_d, 2*nu_bar) linear superposition for pressure-supported
             * hydrostatic disks (R15 P0-2): integrates radial h_R(R) at om_r_d AND vertical h_z(a_d, z)
             * at 2*nu_bar time-resolved in the exact same intervals as COOL_DISK_BETA, failing closed
             * to kdk_fallback() if e_d > 0.20, if radial-vertical cross-coupling sidebands exceed 5%
             * of u_ref with e_d > 0.08, or if the combined lower envelope approaches u_min! */
            double pa_s = 0.0, dpa_s = 0.0, d2pa_s = 0.0;
            ml_ss_spline_eval_dev(sp_eff, a_d, pa_s, dpa_s, d2pa_s);
            const double nu_a = (dpa_s > 0.0 && kz_orb > 0.0) ? sqrt(kz_orb * dpa_s / a_d) : nu0;
            const double u_ref_v = ((u_cur > u_irr) ? u_cur : u_irr) + u_min + 1.0e-30;
            const double z_amp2 = z0*z0 + ((nu0 > 1.0e-12) ? (vz0*vz0 / (nu0*nu0)) : 0.0);
            const double hz_amp_est = (sh_eff.disk_hz_cap > 0.0)
                ? ((1.0 - sh_eff.disk_kz) * sh_eff.disk_hz_cap)
                : ((1.0 - sh_eff.disk_kz) * 0.5 * (dpa_s > 0.0 ? dpa_s : 0.0) * z_amp2 / (a_d + 1.0e-30));
            const double sideband_est = 1.5 * e_d * pdv_scale * hz_amp_est / (ML_SS_GAS_GAMMA * u_ref_v);
            if(e_d > 0.20 || (sideband_est > 0.05 && e_d > 0.08)) {return kdk_fallback();}
            auto eval_state_disk_rad_at = [&](double dM_arg, double tm_eval, double &inv_tc_out, double &h_baro_out) -> bool {
                double eta_q = 0.0, Mq = 0.0, dpsiq = 0.0;
                if(!ml_ss_invert_monotone_M_dev(a_mon_d, M0_d + dM_arg, eta_q)) {return false;}
                eval_Md(eta_q, Mq, dpsiq);
                const double Rqn = a_d * (1.0 - e_d * cos(eta_q));
                const double dpsi_q = fmod(om_phi_d * tm_eval + (dpsiq - dpsi0_d), ML_SS_TWO_PI);
                const double cpq = cos(dpsi_q), spq = sin(dpsi_q);
                const double rq_vec[3] = {
                    Rqn * (cpq * eR0[0] + spq * eT0[0]),
                    Rqn * (cpq * eR0[1] + spq * eT0[1]),
                    Rqn * (cpq * eR0[2] + spq * eT0[2])
                };
                double pg = 0.0, ag[3] = {0.0, 0.0, 0.0};
                ml_ss_eval_learned_3d_dev(sp_grav, sh_grav, rq_vec[0], rq_vec[1], rq_vec[2], pg, ag);
                double rb_q[3] = {rb0[0], rb0[1], rb0[2]}, vb_q[3] = {vb0[0], vb0[1], vb0[2]};
                if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, tm_eval, rb_q, vb_q);}
                const double xw0 = rq_vec[0] + rb_q[0] + xc0_0 + vc0_0*tm_eval + 0.5*ac0_0*tm_eval*tm_eval;
                const double xw1 = rq_vec[1] + rb_q[1] + xc0_1 + vc0_1*tm_eval + 0.5*ac0_1*tm_eval*tm_eval;
                const double xw2 = rq_vec[2] + rb_q[2] + xc0_2 + vc0_2*tm_eval + 0.5*ac0_2*tm_eval*tm_eval;
                const double rw  = sqrt(xw0*xw0 + xw1*xw1 + xw2*xw2);
                const double agn = sqrt(ag[0]*ag[0] + ag[1]*ag[1] + ag[2]*ag[2]);
                inv_tc_out = (rw > 0.0 && agn > 0.0 && beta_v > 0.0) ? (sqrt(agn / rw) / beta_v) : 0.0;
                h_baro_out = ml_ss_eval_hydro_enthalpy_dev(sp_eff, sh_eff, sp_grav, sh_grav, rq_vec[0], rq_vec[1], rq_vec[2]);
                return isfinite(inv_tc_out) && isfinite(h_baro_out);
            };
            double s_a = (nu0 > 1.0e-12 && nu_a > 1.0e-12) ? sqrt(nu0 / nu_a) : 1.0;
            if(s_a > 2.0) {s_a = 2.0;} if(s_a < 0.5) {s_a = 0.5;}
            auto eval_state_disk_vert_at = [&](double /*dM_arg*/, double tm_eval, double &inv_tc_out, double &h_z_out) -> bool {
                const double th_q = nu_bar * tm_eval;
                const double zq = s_a * (z0 * cos(th_q) + (vz0 / nu0) * sin(th_q));
                const double rq_vec[3] = {
                    a_d * eR0[0] + zq * nx,
                    a_d * eR0[1] + zq * ny,
                    a_d * eR0[2] + zq * nz
                };
                double pg = 0.0, ag[3] = {0.0, 0.0, 0.0};
                ml_ss_eval_learned_3d_dev(sp_grav, sh_grav, rq_vec[0], rq_vec[1], rq_vec[2], pg, ag);
                double rb_q[3] = {rb0[0], rb0[1], rb0[2]}, vb_q[3] = {vb0[0], vb0[1], vb0[2]};
                if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, tm_eval, rb_q, vb_q);}
                const double xw0 = rq_vec[0] + rb_q[0] + xc0_0 + vc0_0*tm_eval + 0.5*ac0_0*tm_eval*tm_eval;
                const double xw1 = rq_vec[1] + rb_q[1] + xc0_1 + vc0_1*tm_eval + 0.5*ac0_1*tm_eval*tm_eval;
                const double xw2 = rq_vec[2] + rb_q[2] + xc0_2 + vc0_2*tm_eval + 0.5*ac0_2*tm_eval*tm_eval;
                const double rw  = sqrt(xw0*xw0 + xw1*xw1 + xw2*xw2);
                const double agn = sqrt(ag[0]*ag[0] + ag[1]*ag[1] + ag[2]*ag[2]);
                inv_tc_out = (rw > 0.0 && agn > 0.0 && beta_v > 0.0) ? (sqrt(agn / rw) / beta_v) : 0.0;
                const double eps_cyl = (sp_eff.r_min > 0.0) ? (1.0e-6 * sp_eff.r_min) : 1.0e-10;
                const double Reff = sqrt(a_d * a_d + eps_cyl * eps_cyl);
                const double reff = sqrt(a_d * a_d + zq * zq + eps_cyl * eps_cyl);
                double pe_R = 0.0, dpe_R = 0.0, pe_r = 0.0, dpe_r = 0.0;
                ml_ss_eval_mono_only_dev(sp_eff, sh_eff, Reff, pe_R, dpe_R);
                ml_ss_eval_mono_only_dev(sp_eff, sh_eff, reff, pe_r, dpe_r);
                const double dPhi_z = (pe_r > pe_R) ? (pe_r - pe_R) : 0.0;
                double fs_v = 1.0;
                ml_ss_disk_hz_eval_dev(dPhi_z, sh_eff.disk_kz, sh_eff.disk_hz_cap, h_z_out, fs_v);
                return isfinite(inv_tc_out) && isfinite(h_z_out);
            };
            double u_rad = u_cur, duc_rad = 0.0, u_rad_min = u_cur, r1_min = 0.0, r1_max = 0.0;
            const bool cert_per = (sh_eff.axisym_z != 0 && sh_grav.axisym_z != 0);
            if(!ml_ss_cycle_decomposed_betacool_pdv_dev(
                    dt_w, om_r_d, lam_h, u0_raw, pdv_scale, u_irr, u_min, beta_on, beta_v,
                    eval_state_disk_rad_at, u_rad, duc_rad, &u_rad_min, false, 0.0,
                    cert_per, &r1_min, &r1_max)) {
                return kdk_fallback();
            }
            double du_z = 0.0, duc_z = 0.0, du_z_min = 0.0, r2_min = 0.0, r2_max = 0.0;
            if(!ml_ss_cycle_decomposed_betacool_pdv_dev(
                    dt_w, 2.0 * nu_bar, lam_h, 0.0, pdv_scale, 0.0, u_min, beta_on, beta_v,
                    eval_state_disk_vert_at, du_z, duc_z, &du_z_min, true, u_ref_v,
                    cert_per, &r2_min, &r2_max)) {
                return kdk_fallback();
            }
            /* R16 P0-4: Bound the exact linear-superposition cooling-rate mismatch |(r1 - r2)*du_z|
             * using the exact [r_min, r_max] intervals observed in both passes, bounding BOTH endpoint
             * u error (err_u <= 0.02) AND cumulative cooling flux Q_cool error (err_q <= 0.10), and
             * folding err_u directly into the combined floor-inactivity margin! */
            double err_u = 0.0, err_q = 0.0;
            if(beta_on && beta_v > 0.0) {
                const double dr1 = fabs(r1_max - r2_min), dr2 = fabs(r2_max - r1_min);
                const double dr_max = (dr1 > dr2) ? dr1 : dr2;
                const double r_fl   = (r1_min < r2_min) ? r1_min : r2_min;
                const double dt_eff = (r_fl > 1.0e-12 && (1.0 / r_fl) < dt_w) ? (1.0 / r_fl) : dt_w;
                const double du_abs = (fabs(du_z) > fabs(du_z_min)) ? fabs(du_z) : fabs(du_z_min);
                err_u = dt_eff * dr_max * du_abs / u_ref_v;
                err_q = dt_w   * dr_max * du_abs / u_ref_v;
            }
            if(!isfinite(err_u) || !isfinite(err_q) || err_u > 0.02 || err_q > 0.10 ||
               !(u_rad_min + du_z_min - err_u * u_ref_v > 1.01 * u_min) ||
               !(u_rad + du_z > 1.01 * u_min)) {
                return kdk_fallback();
            }
            u_cur   = u_rad + du_z;
            duc_tot = duc_rad + duc_z;
            if(path_out) {*path_out = 2;}
        } else {
            const double om_th_d = has_vert_hz ? (2.0 * nu_bar) : om_r_d;
            const bool cert_per = (sh_eff.axisym_z != 0 && sh_grav.axisym_z != 0);
            if(!ml_ss_cycle_decomposed_betacool_pdv_dev(
                    dt_w, om_th_d, lam_h, u0_raw, pdv_scale, u_irr, u_min, beta_on, beta_v,
                    eval_state_disk_at, u_cur, duc_tot, nullptr, false, 0.0, cert_per)) {
                return kdk_fallback();
            }
            if(path_out) {*path_out = 1;}
        }
        for(int d = 0; d < 3; d++) {r1_out[d] += rb1[d]; v1_out[d] += vb1[d];}
        L1_out[0] = r1_out[1]*v1_out[2] - r1_out[2]*v1_out[1];
        L1_out[1] = r1_out[2]*v1_out[0] - r1_out[0]*v1_out[2];
        L1_out[2] = r1_out[0]*v1_out[1] - r1_out[1]*v1_out[0];
        u1_out = u_cur; du_cool_out = duc_tot;
        return isfinite(E1_out) && isfinite(r1_out[0]) && isfinite(v1_out[0]) && isfinite(u1_out) && isfinite(du_cool_out);
    }

    /* Non-disk general 3D gas path: step-by-step secular + torus trajectory quadrature across N_COOL = 16 nodes! */
    const double L0_mag = sqrt(L0_rel[0]*L0_rel[0] + L0_rel[1]*L0_rel[1] + L0_rel[2]*L0_rel[2]);
    if(!(r0n > 1.0e-30) || !(L0_mag > 1.0e-20)) {return kdk_fallback();}
    const double er0[3] = {r0[0]/r0n, r0[1]/r0n, r0[2]/r0n};
    const double eL0[3] = {L0_rel[0]/L0_mag, L0_rel[1]/L0_mag, L0_rel[2]/L0_mag};
    const double et0[3] = {eL0[1]*er0[2] - eL0[2]*er0[1], eL0[2]*er0[0] - eL0[0]*er0[2], eL0[0]*er0[1] - eL0[1]*er0[0]};
    const double vr0 = (r0[0]*v0_rel[0] + r0[1]*v0_rel[1] + r0[2]*v0_rel[2]) / r0n;
    double E_mono = 0.0, rp = 0.0, ra = 0.0, a_eff = 0.0, e_eff = 0.0;
    if(!ml_ss_orbit_elements_3d_dev(sp_eff, sh_eff, r0, v0_rel, E0_out, L0_mag, er0, et0, E_mono, rp, ra, a_eff, e_eff) ||
       e_eff > 0.992 || a_eff < sp_eff.r_min * 0.25 || a_eff > sp_eff.r_max * 1.5) {
        return kdk_fallback();
    }
    const double u_a = (log(a_eff) - ln_a_mid) / (ln_a_half > 1.0e-12 ? ln_a_half : 1.0);
    const double u_e = 2.0 * e_eff - 1.0;
    double tor_in[2] = {u_a, u_e}, tor_out[10] = {0.0};
    double buf_a[ML_MAX_ONLINE_WIDTH], buf_b[ML_MAX_ONLINE_WIDTH];
    ml_eval_forward(tor_arch, d_tor_params, nullptr, tor_in, tor_out, buf_a, buf_b);
    double om_r_ref = 0.0, om_phi_ref = 0.0;
    ml_ss_epicyclic_ref_dev(sp_eff, a_eff, om_r_ref, om_phi_ref);
    const double om_r_mono = om_r_ref * exp(e_eff * tor_out[0]);
    const double om_phi_mono = om_phi_ref * exp(e_eff * tor_out[1]);
    if(sh_eff.any_nonzero && (dt_w * om_r_mono <= ML_SS_TWO_PI)) {return kdk_fallback();}
    double a_mon[4] = {e_eff*(-1.0+tor_out[2]), e_eff*tor_out[3], e_eff*tor_out[4], e_eff*tor_out[5]};
    ml_ss_project_monotone_coeffs_dev(a_mon);
    const double b_az[4] = {e_eff*tor_out[6], e_eff*tor_out[7], e_eff*tor_out[8], e_eff*tor_out[9]};
    double eta0 = 0.0, e_cur[3] = {0.0, 0.0, 0.0};
    if(e_eff >= 1.0e-6) {
        double ce = (a_eff - r0n) / (a_eff * e_eff);
        if(ce >  1.0) {ce =  1.0;}
        if(ce < -1.0) {ce = -1.0;}
        eta0 = acos(ce);
        if(vr0 < 0.0) {eta0 = -eta0;}
        const double nu0_k = ml_ss_kepler_nu_dev(eta0, e_eff);
        const double cn = cos(nu0_k), sn = sin(nu0_k);
        for(int d = 0; d < 3; d++) {e_cur[d] = e_eff * (cn * er0[d] - sn * et0[d]);}
    } else {
        for(int d = 0; d < 3; d++) {e_cur[d] = e_eff * er0[d];}
    }
    auto eval_M3 = [&](double eta, double &Mv, double &dpv) {
        const double s1 = sin(eta), c1 = cos(eta);
        const double s2 = 2.0*s1*c1, c2 = 2.0*c1*c1 - 1.0;
        const double s3 = s2*c1 + c2*s1, s4 = 2.0*s2*c2;
        Mv = eta + a_mon[0]*s1 + 0.5*a_mon[1]*s2 + (1.0/3.0)*a_mon[2]*s3 + 0.25*a_mon[3]*s4;
        dpv = (ml_ss_kepler_nu_dev(eta, e_eff) - (eta - e_eff*s1)) + b_az[0]*s1 + b_az[1]*s2 + b_az[2]*s3 + b_az[3]*s4;
    };
    double M0 = 0.0, dpsi0 = 0.0;
    eval_M3(eta0, M0, dpsi0);
    double L_hat[3] = {eL0[0], eL0[1], eL0[2]}, er_cur[3] = {er0[0], er0[1], er0[2]}, et_cur[3] = {et0[0], et0[1], et0[2]};
    double L_cur = L0_mag, dM_tot = 0.0, dPsi_sec = 0.0;
    double u_cur = (u0_raw > u_min) ? u0_raw : u_min, duc_tot = 0.0;
    const double inv_tc0_3d = ml_ss_eval_inv_tc0_dev(
        sp_grav, sh_grav, r0[0], r0[1], r0[2],
        r0_com[0]+xc0_0, r0_com[1]+xc0_1, r0_com[2]+xc0_2, beta_on, beta_v);
    const double pdv_scale_3d = (pdv_scale_in > 0.0 && isfinite(pdv_scale_in))
        ? pdv_scale_in
        : ml_ss_eval_pdv_scale_dev(
              sh_eff, r0[0], r0[1], r0[2], beta_on, beta_v, u_irr, u_cur, inv_tc0_3d, dt_w);
    const double h_sub = dt_w / (double)N_COOL;
    const double max_dL_rate = r_cut * (F_max_phys + 1.0e-12);
    for(int m = 0; m < N_COOL; m++) {
        double s_m[6] = {0.0};
        if(sh_eff.any_nonzero) {
            double sin8[8] = {e_cur[0], e_cur[1], e_cur[2], L_hat[0], L_hat[1], L_hat[2], u_a, u_e};
            ml_eval_forward(sec_arch, d_sec_params, nullptr, sin8, s_m, buf_a, buf_b);
        }
        const double rot_h[3] = {0.5*h_sub*om_r_mono*s_m[0], 0.5*h_sub*om_r_mono*s_m[1], 0.5*h_sub*om_r_mono*s_m[2]};
        double er_m[3], et_m[3];
        ml_ss_rodrigues_dev(rot_h, er_cur, er_m);
        ml_ss_rodrigues_dev(rot_h, et_cur, et_m);
        const double dM_sub = om_r_mono * (1.0 + s_m[4]) * h_sub;
        const double dP_sub = om_phi_mono * (1.0 + s_m[5]) * h_sub;
        const double om_r_sub = om_r_mono * (1.0 + s_m[4]);
        const double om_p_sub = om_phi_mono * (1.0 + s_m[5]);
        const double t_sub0 = (double)m * h_sub;
        auto eval_state_3d = [&](double dM_rel, double dt_rel, double &inv_tc_out, double &h_baro_out) -> bool {
            double eta_q = 0.0, Mq = 0.0, dpsiq = 0.0;
            if(!ml_ss_invert_monotone_M_dev(a_mon, M0 + dM_tot + dM_rel, eta_q)) {return false;}
            eval_M3(eta_q, Mq, dpsiq);
            const double rqn = (e_eff >= 1.0e-6) ? (a_eff * (1.0 - e_eff * cos(eta_q))) : r0n;
            const double dp_q = fmod(dPsi_sec + om_p_sub * dt_rel + (dpsiq - dpsi0), ML_SS_TWO_PI);
            const double cq = cos(dp_q), sq = sin(dp_q);
            const double rq_vec[3] = {rqn*(cq*er_m[0]+sq*et_m[0]), rqn*(cq*er_m[1]+sq*et_m[1]), rqn*(cq*er_m[2]+sq*et_m[2])};
            double pg = 0.0, ag[3] = {0.0, 0.0, 0.0};
            ml_ss_eval_learned_3d_dev(sp_grav, sh_grav, rq_vec[0], rq_vec[1], rq_vec[2], pg, ag);
            const double tm_g = t_sub0 + dt_rel;
            double rb_q[3] = {rb0[0], rb0[1], rb0[2]}, vb_q[3] = {vb0[0], vb0[1], vb0[2]};
            if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, tm_g, rb_q, vb_q);}
            const double xw0 = rq_vec[0] + rb_q[0] + xc0_0 + vc0_0*tm_g + 0.5*ac0_0*tm_g*tm_g;
            const double xw1 = rq_vec[1] + rb_q[1] + xc0_1 + vc0_1*tm_g + 0.5*ac0_1*tm_g*tm_g;
            const double xw2 = rq_vec[2] + rb_q[2] + xc0_2 + vc0_2*tm_g + 0.5*ac0_2*tm_g*tm_g;
            const double rw  = sqrt(xw0*xw0 + xw1*xw1 + xw2*xw2);
            const double agn = sqrt(ag[0]*ag[0] + ag[1]*ag[1] + ag[2]*ag[2]);
            inv_tc_out = (rw > 0.0 && agn > 0.0 && beta_v > 0.0) ? (sqrt(agn / rw) / beta_v) : 0.0;
            h_baro_out = ml_ss_eval_hydro_enthalpy_dev(sp_eff, sh_eff, sp_grav, sh_grav, rq_vec[0], rq_vec[1], rq_vec[2]);
            return isfinite(inv_tc_out) && isfinite(h_baro_out);
        };
        double u_next_sub = u_cur, duc_sub = 0.0;
        if(!ml_ss_cycle_decomposed_betacool_pdv_dev(
                h_sub, om_r_sub, lam_h, u_cur, pdv_scale_3d, u_irr, u_min, beta_on, beta_v,
                eval_state_3d, u_next_sub, duc_sub)) {
            return kdk_fallback();
        }
        u_cur    = u_next_sub;
        duc_tot += duc_sub;
        if(sh_eff.any_nonzero) {
            const double rot_f[3] = {h_sub*om_r_mono*s_m[0], h_sub*om_r_mono*s_m[1], h_sub*om_r_mono*s_m[2]};
            double Ln[3], en[3], ern[3], etn[3];
            ml_ss_rodrigues_dev(rot_f, L_hat, Ln); ml_ss_rodrigues_dev(rot_f, e_cur, en);
            ml_ss_rodrigues_dev(rot_f, er_cur, ern); ml_ss_rodrigues_dev(rot_f, et_cur, etn);
            for(int d = 0; d < 3; d++) {L_hat[d]=Ln[d]; e_cur[d]=en[d]; er_cur[d]=ern[d]; et_cur[d]=etn[d];}
            double dlnL = om_r_mono * s_m[3];
            if(fabs(dlnL) * L_cur > max_dL_rate && max_dL_rate > 0.0) {dlnL = (dlnL > 0.0 ? 1.0 : -1.0) * (max_dL_rate / L_cur);}
            L_cur *= exp(dlnL * h_sub);
        }
        dM_tot   += dM_sub;
        dPsi_sec += dP_sub;
    }
    double eta1 = 0.0, M1c = 0.0, dpsi1 = 0.0;
    if(!ml_ss_invert_monotone_M_dev(a_mon, M0 + dM_tot, eta1)) {return kdk_fallback();}
    eval_M3(eta1, M1c, dpsi1);
    const double r1n = (e_eff >= 1.0e-6) ? (a_eff * (1.0 - e_eff * cos(eta1))) : r0n;
    const double dpsi_tot = fmod(dPsi_sec + (dpsi1 - dpsi0), ML_SS_TWO_PI);
    const double cp = cos(dpsi_tot), sp_s = sin(dpsi_tot);
    double er1[3], et1[3];
    for(int d = 0; d < 3; d++) {
        er1[d] =  cp * er_cur[d] + sp_s * et_cur[d];
        et1[d] = -sp_s * er_cur[d] + cp * et_cur[d];
        r1_out[d] = r1n * er1[d];
    }
    double phi1_l = 0.0, a1_l[3] = {0, 0, 0};
    ml_ss_eval_learned_3d_dev(sp_eff, sh_eff, r1_out[0], r1_out[1], r1_out[2], phi1_l, a1_l);
    const double vt1 = L_cur / r1n;
    const double v2_av = 2.0 * (E0_out - phi1_l);
    const double vr1 = (v2_av > vt1 * vt1)
        ? (((e_eff >= 1.0e-6) ? (sin(eta1) >= 0.0 ? 1.0 : -1.0) : (vr0 >= 0.0 ? 1.0 : -1.0)) * sqrt(v2_av - vt1*vt1))
        : 0.0;
    for(int d = 0; d < 3; d++) {v1_out[d] = vr1 * er1[d] + vt1 * et1[d];}
    E1_out = 0.5 * (v1_out[0]*v1_out[0] + v1_out[1]*v1_out[1] + v1_out[2]*v1_out[2]) + phi1_l;
    for(int d = 0; d < 3; d++) {r1_out[d] += rb1[d]; v1_out[d] += vb1[d];}
    L1_out[0] = r1_out[1]*v1_out[2] - r1_out[2]*v1_out[1];
    L1_out[1] = r1_out[2]*v1_out[0] - r1_out[0]*v1_out[2];
    L1_out[2] = r1_out[0]*v1_out[1] - r1_out[1]*v1_out[0];
    u1_out = u_cur; du_cool_out = duc_tot;
    return isfinite(E1_out) && isfinite(r1_out[0]) && isfinite(v1_out[0]) && isfinite(u1_out) && isfinite(du_cool_out);
    } /* !AllowInlineKdk */
}

bool ml_ss_launch_gas_thermo_mlp_kernel(
    const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *[7], Kokkos::DefaultExecutionSpace> &d_in,
    const Kokkos::View<double *[3], Kokkos::DefaultExecutionSpace> &d_gas_in,
    int n_gas, double dt_w, double r_cut, double v_circ_ref, double u_ref, double u_min,
    const MlArchSpec &th_arch, const double *d_th_params,
    const MlSsAnchorTraj &anc_traj, double lam_scale)
{
    if(n_gas <= 0) {return true;}
    /* Strict fail-closed architecture, layer-chain, and parameter-bounds validation */
    if(!d_th_params || th_arch.in_dim != 4 || th_arch.n_layers <= 0 || th_arch.n_layers > ML_MAX_LAYERS) {return false;}
    int prev_dim = th_arch.in_dim;
    for(int l = 0; l < th_arch.n_layers; l++) {
        const MlLayerDesc &L = th_arch.layers[l];
        if(L.kind != ML_LAYER_DENSE || L.in_dim != prev_dim || L.out_dim <= 0 ||
           L.in_dim > ML_MAX_ONLINE_WIDTH || L.out_dim > ML_MAX_ONLINE_WIDTH) {return false;}
        if(L.act_kind != ML_ACT_LINEAR && L.act_kind != ML_ACT_TANH && L.act_kind != ML_ACT_SILU) {return false;}
        const uint64_t end_off = (uint64_t)L.param_offset + (uint64_t)L.in_dim * (uint64_t)L.out_dim + (uint64_t)L.out_dim;
        if(end_off > (uint64_t)th_arch.n_params) {return false;}
        prev_dim = L.out_dim;
    }
    if(prev_dim < 1) {return false;}
    const double r_sc = (r_cut > 1.0e-6) ? r_cut : 1.0e-6;
    const double v_sc = (v_circ_ref > 1.0e-6) ? v_circ_ref : 1.0e-6;
    const double u_sc = (u_ref > 1.0e-12) ? u_ref : 1.0e-12;
    Kokkos::parallel_for("ml_ss_gas_thermo_mlp",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_gas),
        KOKKOS_LAMBDA(const int g) {
            double rb0[3] = {0.0, 0.0, 0.0}, vb0[3] = {0.0, 0.0, 0.0};
            if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, 0.0, rb0, vb0);}
            const double rx = d_in(g, 0) - rb0[0], ry = d_in(g, 1) - rb0[1], rz = d_in(g, 2) - rb0[2];
            const double vx = d_in(g, 3) - vb0[0], vy = d_in(g, 4) - vb0[1], vz = d_in(g, 5) - vb0[2];
            const double r  = sqrt(rx*rx + ry*ry + rz*rz) + 1.0e-12;
            const double vr = (rx*vx + ry*vy + rz*vz) / r;
            const double u0 = (d_gas_in(g, 0) > u_min) ? d_gas_in(g, 0) : u_min;
            double f0 = log(r / r_sc);
            if(f0 < -3.0) {f0 = -3.0;} else if(f0 > 1.0) {f0 = 1.0;}
            double f1 = vr / v_sc;
            if(f1 < -2.0) {f1 = -2.0;} else if(f1 > 2.0) {f1 = 2.0;}
            double f2 = rz / r;
            if(f2 < -1.0) {f2 = -1.0;} else if(f2 > 1.0) {f2 = 1.0;}
            double f3 = log(u0 / u_sc);
            if(f3 < -3.0) {f3 = -3.0;} else if(f3 > 3.0) {f3 = 3.0;}
            double x_in[4] = {f0, f1, f2, f3};
            double y_out[ML_MAX_ONLINE_WIDTH];
            double b0[ML_MAX_ONLINE_WIDTH], b1[ML_MAX_ONLINE_WIDTH];
            ml_eval_forward(th_arch, d_th_params, nullptr, x_in, y_out, b0, b1);
            const double sc_out = (isfinite(lam_scale) && lam_scale > 0.0) ? lam_scale : 1.0;
            d_gas_in(g, 1) = ss_select_gas_hydro_rate(1.0, y_out[0] * sc_out, dt_w);
        });
    return true;
}

void ml_ss_launch_neural_gas_propose_kernel(
    const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *[7], Kokkos::DefaultExecutionSpace> &d_in,
    const Kokkos::View<double *[3], Kokkos::DefaultExecutionSpace> &d_gas_in,
    const Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> &d_out,
    const Kokkos::View<double *[2], Kokkos::DefaultExecutionSpace> &d_gas_out,
    const Kokkos::View<int *, Kokkos::DefaultExecutionSpace> &d_ok,
    int n_local, double dt_w, double r_cut, double F_max_phys,
    const MlSsMonopoleSpline &sp_eff, const MlSsPot3dShells &sh_eff,
    const MlSsMonopoleSpline &sp_grav, const MlSsPot3dShells &sh_grav,
    const MlArchSpec &tor_arch, const double *d_tor_params,
    const MlArchSpec &sec_arch, const double *d_sec_params,
    double xc0_0, double xc0_1, double xc0_2,
    double vc0_0, double vc0_1, double vc0_2,
    double ac0_0, double ac0_1, double ac0_2,
    int beta_on, double beta_v, double u_irr, double u_min,
    const MlSsAnchorTraj &anc_traj,
    int *d_path_out)
{
    if(n_local <= 0) {return;}
    /* Two-pass compacted GPU dispatch using persistent g_anc_ws views (zero per-window device allocs!):
     *   Pass 1: Ultra-lean O(1) neural action-angle + vertical-slab kernel with ZERO KDK loop compiled in,
     *           eliminating Blackwell/MI250X register spills and warp divergence on fallback cells.
     *   Pass 2: Executed strictly on cells flagged d_need_kdk(k)==1 using original d_in/d_gas_in. */
    if(!g_anc_ws) {g_anc_ws = std::make_unique<MlSsAncSolveWs>();}
    g_anc_ws->ensure_gas_kdk(n_local);
    auto d_need_kdk = Kokkos::subview(g_anc_ws->d_need_kdk, std::make_pair(0, n_local));
    int n_kdk = 0;
    Kokkos::parallel_reduce("ml_ss_neural_gas_propose_p1",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_local),
        KOKKOS_LAMBDA(const int k, int &lkdk) {
            const double r0[3] = {d_in(k, 0), d_in(k, 1), d_in(k, 2)};
            const double v0[3] = {d_in(k, 3), d_in(k, 4), d_in(k, 5)};
            double r1[3] = {0, 0, 0}, v1[3] = {0, 0, 0}, L0[3] = {0, 0, 0}, L1[3] = {0, 0, 0};
            double E0 = 0.0, E1 = 0.0, u1 = 0.0, duc = 0.0;
            int path_k = 0, nk = 0;
            const bool ok = ml_ss_eval_neural_gas_one_dev<false>(
                r0, v0, d_gas_in(k, 0), d_gas_in(k, 1), d_gas_in(k, 2), dt_w, r_cut, F_max_phys,
                sp_eff, sh_eff, sp_grav, sh_grav, tor_arch, d_tor_params, sec_arch, d_sec_params,
                xc0_0, xc0_1, xc0_2, vc0_0, vc0_1, vc0_2, ac0_0, ac0_1, ac0_2,
                beta_on, beta_v, u_irr, u_min, anc_traj, r1, v1, E0, E1, L0, L1, u1, duc, &path_k, &nk);
            d_need_kdk(k) = nk;
            lkdk += nk;
            if(!nk) {
                d_out(k, 0) = r1[0]; d_out(k, 1) = r1[1]; d_out(k, 2) = r1[2];
                d_out(k, 3) = v1[0]; d_out(k, 4) = v1[1]; d_out(k, 5) = v1[2];
                d_out(k, 6) = E0;    d_out(k, 7) = E1;
                d_out(k, 8) = L0[0]; d_out(k, 9) = L0[1]; d_out(k, 10) = L0[2];
                d_out(k, 11) = L1[0]; d_out(k, 12) = L1[1]; d_out(k, 13) = L1[2];
                d_gas_out(k, 0) = u1;
                d_gas_out(k, 1) = duc;
                d_ok(k) = ok ? 1 : 0;
                if(d_path_out) {d_path_out[k] = path_k;}
            }
        }, n_kdk);

    if(n_kdk > 0) {
        /* Compact fallback indices strictly on device via Kokkos::parallel_scan (ZERO host flag copy,
         * ZERO host scan, ZERO host-to-device index copy, ZERO per-window device allocation!). */
        auto d_kidx = Kokkos::subview(g_anc_ws->d_kidx, std::make_pair(0, n_kdk));
        Kokkos::parallel_scan("ml_ss_neural_gas_compact_kdk",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_local),
            KOKKOS_LAMBDA(const int k, int &update, const bool final_pass) {
                const int flag = d_need_kdk(k);
                if(final_pass && flag && update < n_kdk) {
                    d_kidx(update) = k;
                }
                update += flag;
            });
        Kokkos::parallel_for("ml_ss_neural_gas_propose_p2_kdk",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_kdk),
            KOKKOS_LAMBDA(const int idx) {
                const int k = d_kidx(idx);
                const double r0[3] = {d_in(k, 0), d_in(k, 1), d_in(k, 2)};
                const double v0[3] = {d_in(k, 3), d_in(k, 4), d_in(k, 5)};
                double r1[3] = {0, 0, 0}, v1[3] = {0, 0, 0}, L0[3] = {0, 0, 0}, L1[3] = {0, 0, 0};
                double E0 = 0.0, E1 = 0.0, u1 = 0.0, duc = 0.0;
                int path_k = 0;
                const bool ok = ml_ss_eval_neural_gas_one_dev<true>(
                    r0, v0, d_gas_in(k, 0), d_gas_in(k, 1), d_gas_in(k, 2), dt_w, r_cut, F_max_phys,
                    sp_eff, sh_eff, sp_grav, sh_grav, tor_arch, d_tor_params, sec_arch, d_sec_params,
                    xc0_0, xc0_1, xc0_2, vc0_0, vc0_1, vc0_2, ac0_0, ac0_1, ac0_2,
                    beta_on, beta_v, u_irr, u_min, anc_traj, r1, v1, E0, E1, L0, L1, u1, duc, &path_k, nullptr);
                d_out(k, 0) = r1[0]; d_out(k, 1) = r1[1]; d_out(k, 2) = r1[2];
                d_out(k, 3) = v1[0]; d_out(k, 4) = v1[1]; d_out(k, 5) = v1[2];
                d_out(k, 6) = E0;    d_out(k, 7) = E1;
                d_out(k, 8) = L0[0]; d_out(k, 9) = L0[1]; d_out(k, 10) = L0[2];
                d_out(k, 11) = L1[0]; d_out(k, 12) = L1[1]; d_out(k, 13) = L1[2];
                d_gas_out(k, 0) = u1;
                d_gas_out(k, 1) = duc;
                d_ok(k) = ok ? 1 : 0;
                if(d_path_out) {d_path_out[k] = path_k;}
            });
    }
}

#ifndef GIZMO_ML_STANDALONE_TEST
/* 4. Mode 1 O(1) Companion-Pinned 3D Neural Super-Stepper GPU Inference Kernel */
void ml_ss_launch_neural_propose_kernel(
    const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *[7], Kokkos::DefaultExecutionSpace> &d_in,
    const Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> &d_out,
    const Kokkos::View<int *, Kokkos::DefaultExecutionSpace> &d_ok,
    int n_local, int pot_kind, double dt_w, double r_cut, double F_max_phys,
    const MlSsMonopoleSpline &sp, const MlSsPot3dShells &sh,
    const MlArchSpec &tor_arch, const double *d_tor_params,
    const MlArchSpec &sec_arch, const double *d_sec_params,
    const MlSsAnchorTraj &anc_traj)
{
    const double ln_a_min  = log(sp.r_min * 0.8);
    const double ln_a_max  = log(sp.r_max * 1.2);
    const double ln_a_mid  = 0.5 * (ln_a_min + ln_a_max);
    const double ln_a_half = 0.5 * (ln_a_max - ln_a_min);
    Kokkos::parallel_for("ml_ss_neural_propose",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_local),
        KOKKOS_LAMBDA(const int k) {
            const double r0_com[3] = {d_in(k, 0), d_in(k, 1), d_in(k, 2)};
            const double v0_com[3] = {d_in(k, 3), d_in(k, 4), d_in(k, 5)};
            const int is_bh        = (d_in(k, 6) > 0.5) ? 1 : 0;
            double rb0[3] = {0.0, 0.0, 0.0}, vb0[3] = {0.0, 0.0, 0.0};
            double rb1_end[3] = {0.0, 0.0, 0.0}, vb1_end[3] = {0.0, 0.0, 0.0};
            if(pot_kind == 0 && anc_traj.active) {
                ml_ss_eval_anchor_traj_dev(anc_traj, 0.0, rb0, vb0);
                ml_ss_eval_anchor_traj_dev(anc_traj, dt_w, rb1_end, vb1_end);
            }
            const double r0[3] = {r0_com[0] - rb0[0], r0_com[1] - rb0[1], r0_com[2] - rb0[2]};
            const double v0[3] = {v0_com[0] - vb0[0], v0_com[1] - vb0[1], v0_com[2] - vb0[2]};
            const double r0n   = sqrt(r0[0]*r0[0] + r0[1]*r0[1] + r0[2]*r0[2]);
            const double v0sq  = v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2];

            /* Evaluate learned E0_l (for exact energy reconstruction) and physical E0 (for conservation audit) */
            double phi0_l = 0.0, a0_l[3] = {0, 0, 0};
            ml_ss_eval_learned_3d_dev(sp, sh, r0[0], r0[1], r0[2], phi0_l, a0_l);
            const double E0_l = 0.5 * v0sq + phi0_l;

            double phi0_phys = phi0_l, a0_phys[3] = {a0_l[0], a0_l[1], a0_l[2]};
            if(pot_kind != 0) {
                ml_ss_fixed_field_eval_dev(pot_kind, r0[0], r0[1], r0[2], phi0_phys, a0_phys);
            }
            const double E0_phys = 0.5 * v0sq + phi0_phys;

            const double L0[3] = {
                r0[1]*v0[2] - r0[2]*v0[1],
                r0[2]*v0[0] - r0[0]*v0[2],
                r0[0]*v0[1] - r0[1]*v0[0]
            };
            const double L0_com[3] = {
                r0_com[1]*v0_com[2] - r0_com[2]*v0_com[1],
                r0_com[2]*v0_com[0] - r0_com[0]*v0_com[2],
                r0_com[0]*v0_com[1] - r0_com[1]*v0_com[0]
            };
            const double L0_mag = sqrt(L0[0]*L0[0] + L0[1]*L0[1] + L0[2]*L0[2]);

            /* Anchor BH reads converged coupled trajectory endpoint (Stage 2 closes exact Newton's 3rd law!). */
            if(pot_kind == 0 && is_bh != 0) {
                double rb1[3] = {r0_com[0], r0_com[1], r0_com[2]}, vb1[3] = {v0_com[0], v0_com[1], v0_com[2]};
                if(anc_traj.active) {ml_ss_eval_anchor_traj_dev(anc_traj, dt_w, rb1, vb1);}
                const double E0_bh = 0.5 * (v0_com[0]*v0_com[0] + v0_com[1]*v0_com[1] + v0_com[2]*v0_com[2]);
                d_out(k, 0) = rb1[0]; d_out(k, 1) = rb1[1]; d_out(k, 2) = rb1[2];
                d_out(k, 3) = vb1[0]; d_out(k, 4) = vb1[1]; d_out(k, 5) = vb1[2];
                d_out(k, 6) = E0_bh;  d_out(k, 7) = E0_bh;
                d_out(k, 8) = L0_com[0]; d_out(k, 9) = L0_com[1]; d_out(k, 10) = L0_com[2];
                d_out(k, 11) = L0_com[0]; d_out(k, 12) = L0_com[1]; d_out(k, 13) = L0_com[2];
                d_ok(k) = 1;
                return;
            }
            /* Genuine moving-anchor regime (|delta r_bh| > 5e-3 * r_min or tv_v > 5e-3 * v_ref):
             * route directly through live moving-anchor KDK integrator using anc_traj! */
            if(pot_kind == 0 && anc_traj.active && anc_traj.use_kdk_mode) {
                double r1[3] = {r0_com[0], r0_com[1], r0_com[2]}, v1[3] = {v0_com[0], v0_com[1], v0_com[2]};
                double a[3] = {a0_l[0], a0_l[1], a0_l[2]};
                double rb_c[3] = {rb0[0], rb0[1], rb0[2]}, vb_c[3] = {vb0[0], vb0[1], vb0[2]};
                double w_anc = 0.0, t_cur = 0.0, ptmp = phi0_l;
                int st = 0;
                bool ok_ma = true;
                while(t_cur < dt_w && st < 500000) {
                    const double amag = sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]);
                    const double qx = r1[0]-rb_c[0], qy = r1[1]-rb_c[1], qz = r1[2]-rb_c[2];
                    const double r_soft = sqrt(qx*qx + qy*qy + qz*qz + sp.eps_c*sp.eps_c);
                    double h = (amag > 1.0e-30) ? (0.01 * sqrt(r_soft / amag)) : (dt_w - t_cur);
                    if(h > dt_w - t_cur) {h = dt_w - t_cur;}
                    if(!(h > 0.0) || !isfinite(h)) {ok_ma = false; break;}
                    const double hh = 0.5 * h;
                    const double a_prev[3]  = {a[0], a[1], a[2]};
                    const double rb_prev[3] = {rb_c[0], rb_c[1], rb_c[2]};
                    for(int d = 0; d < 3; d++) {v1[d] += hh * a[d]; r1[d] += h * v1[d];}
                    t_cur += h;
                    ml_ss_eval_anchor_traj_dev(anc_traj, t_cur, rb_c, vb_c);
                    ml_ss_eval_learned_3d_dev(sp, sh, r1[0]-rb_c[0], r1[1]-rb_c[1], r1[2]-rb_c[2], ptmp, a);
                    w_anc += 0.5 * ((a_prev[0]+a[0])*(rb_c[0]-rb_prev[0]) +
                                    (a_prev[1]+a[1])*(rb_c[1]-rb_prev[1]) +
                                    (a_prev[2]+a[2])*(rb_c[2]-rb_prev[2]));
                    for(int d = 0; d < 3; d++) {v1[d] += hh * a[d];}
                    st++;
                }
                if(t_cur < dt_w * (1.0 - 1.0e-12)) {ok_ma = false;}
                double rb1[3], vb1[3];
                ml_ss_eval_anchor_traj_dev(anc_traj, dt_w, rb1, vb1);
                double p1 = 0.0, a1[3];
                ml_ss_eval_learned_3d_dev(sp, sh, r1[0]-rb1[0], r1[1]-rb1[1], r1[2]-rb1[2], p1, a1);
                const double E0_ma = 0.5 * (v0_com[0]*v0_com[0] + v0_com[1]*v0_com[1] + v0_com[2]*v0_com[2]) + phi0_l;
                const double E1_ma = 0.5 * (v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2]) + p1 - w_anc;
                const double L1_c[3] = {
                    r1[1]*v1[2] - r1[2]*v1[1],
                    r1[2]*v1[0] - r1[0]*v1[2],
                    r1[0]*v1[1] - r1[1]*v1[0]
                };
                d_out(k, 0) = r1[0]; d_out(k, 1) = r1[1]; d_out(k, 2) = r1[2];
                d_out(k, 3) = v1[0]; d_out(k, 4) = v1[1]; d_out(k, 5) = v1[2];
                d_out(k, 6) = E0_ma; d_out(k, 7) = E1_ma;
                d_out(k, 8) = L0_com[0]; d_out(k, 9) = L0_com[1]; d_out(k, 10) = L0_com[2];
                d_out(k, 11) = L1_c[0]; d_out(k, 12) = L1_c[1]; d_out(k, 13) = L1_c[2];
                d_ok(k) = (ok_ma && isfinite(E1_ma)) ? 1 : 0;
                return;
            }
            auto emit_rk4_fallback = [&](int max_steps) {
                double r1[3], v1[3];
                const bool rk_ok = ml_ss_rk4_learned_3d_dev(sp, sh, r0, v0, dt_w, max_steps, r1, v1);
                double phi1_phys = 0.0, a1_phys[3] = {0, 0, 0};
                if(pot_kind != 0) {
                    ml_ss_fixed_field_eval_dev(pot_kind, r1[0], r1[1], r1[2], phi1_phys, a1_phys);
                } else {
                    ml_ss_eval_learned_3d_dev(sp, sh, r1[0], r1[1], r1[2], phi1_phys, a1_phys);
                }
                const double E1_phys = 0.5 * (v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2]) + phi1_phys;
                const double r1c[3] = {r1[0] + rb1_end[0], r1[1] + rb1_end[1], r1[2] + rb1_end[2]};
                const double v1c[3] = {v1[0] + vb1_end[0], v1[1] + vb1_end[1], v1[2] + vb1_end[2]};
                const double L1[3] = {
                    r1c[1]*v1c[2] - r1c[2]*v1c[1],
                    r1c[2]*v1c[0] - r1c[0]*v1c[2],
                    r1c[0]*v1c[1] - r1c[1]*v1c[0]
                };
                d_out(k, 0) = r1c[0]; d_out(k, 1) = r1c[1]; d_out(k, 2) = r1c[2];
                d_out(k, 3) = v1c[0]; d_out(k, 4) = v1c[1]; d_out(k, 5) = v1c[2];
                d_out(k, 6) = E0_phys; d_out(k, 7) = E1_phys;
                d_out(k, 8) = L0_com[0]; d_out(k, 9) = L0_com[1]; d_out(k, 10) = L0_com[2];
                d_out(k, 11) = L1[0]; d_out(k, 12) = L1[1]; d_out(k, 13) = L1[2];
                d_ok(k) = (rk_ok && isfinite(E1_phys)) ? 1 : 0;
            };

            if(!(r0n > 1.0e-30) || !(L0_mag > 1.0e-20)) {
                if(pot_kind == 0) {emit_rk4_fallback(400); return;}
                d_ok(k) = 0; return;
            }

            /* Flattened hydrostatic gas-disk separable O(1)-in-L neural action-angle + vertical adiabatic
             * harmonic oscillator propagator: evolves in-plane (R, phi) via trained ss_torus_map in Phi_0(R)
             * and vertical (z, v_z) along disk_axis at nu_z(R) = sqrt(disk_kz * Phi_0'(R)/R), eliminating
             * tilted-plane secular drift while preserving disk scale height H/R and exact L_z! */
            if(sh.gas_disk_vert) {
                const double nx = sh.disk_axis[0], ny = sh.disk_axis[1], nz = sh.disk_axis[2];
                const double z0  = r0[0]*nx + r0[1]*ny + r0[2]*nz;
                const double vz0 = v0[0]*nx + v0[1]*ny + v0[2]*nz;
                const double R0[3]  = {r0[0] - z0*nx,  r0[1] - z0*ny,  r0[2] - z0*nz};
                const double vR0[3] = {v0[0] - vz0*nx, v0[1] - vz0*ny, v0[2] - vz0*nz};
                const double R0n    = sqrt(R0[0]*R0[0] + R0[1]*R0[1] + R0[2]*R0[2]);
                const double Lz_2d  = (R0[1]*vR0[2] - R0[2]*vR0[1])*nx
                                    + (R0[2]*vR0[0] - R0[0]*vR0[2])*ny
                                    + (R0[0]*vR0[1] - R0[1]*vR0[0])*nz;
                const double L_2d_mag = fabs(Lz_2d);
                if(!(R0n > 1.0e-12) || !(L_2d_mag > 1.0e-20)) {
                    emit_rk4_fallback(400);
                    return;
                }
                const double sgn_L = (Lz_2d >= 0.0) ? 1.0 : -1.0;
                const double eR0[3] = {R0[0]/R0n, R0[1]/R0n, R0[2]/R0n};
                const double eT0[3] = {
                    sgn_L * (ny*eR0[2] - nz*eR0[1]),
                    sgn_L * (nz*eR0[0] - nx*eR0[2]),
                    sgn_L * (nx*eR0[1] - ny*eR0[0])
                };
                const double vR0_rad = vR0[0]*eR0[0] + vR0[1]*eR0[1] + vR0[2]*eR0[2];
                double p0_s = 0.0, dp0_s = 0.0, d2p0_s = 0.0;
                ml_ss_spline_eval_dev(sp, R0n, p0_s, dp0_s, d2p0_s);
                const double E_2d = 0.5 * (vR0[0]*vR0[0] + vR0[1]*vR0[1] + vR0[2]*vR0[2]) + p0_s;
                double rp_d = 0.0, ra_d = 0.0, rc_d = 0.0;
                if(!ml_ss_find_turning_points_dev(sp, E_2d, L_2d_mag, R0n, rp_d, ra_d, rc_d)) {
                    emit_rk4_fallback(400);
                    return;
                }
                const double a_d = 0.5 * (ra_d + rp_d);
                const double e_d = (ra_d > rp_d) ? ((ra_d - rp_d) / (ra_d + rp_d)) : 0.0;
                if(e_d > 0.992 || a_d < sp.r_min * 0.25 || a_d > sp.r_max * 1.5) {
                    emit_rk4_fallback(400);
                    return;
                }
                const double u_ad = (log(a_d) - ln_a_mid) / (ln_a_half > 1.0e-12 ? ln_a_half : 1.0);
                const double u_ed = 2.0 * e_d - 1.0;
                double tor_in[2] = {u_ad, u_ed}, tor_out[10] = {0.0};
                double buf_a[ML_MAX_ONLINE_WIDTH], buf_b[ML_MAX_ONLINE_WIDTH];
                ml_eval_forward(tor_arch, d_tor_params, nullptr, tor_in, tor_out, buf_a, buf_b);
                double om_r_ref_d = 0.0, om_phi_ref_d = 0.0;
                ml_ss_epicyclic_ref_dev(sp, a_d, om_r_ref_d, om_phi_ref_d);
                const double om_r_d    = om_r_ref_d   * exp(e_d * tor_out[0]);
                const double om_phi_d  = om_phi_ref_d * exp(e_d * tor_out[1]);
                double a_mon_d[4] = {
                    e_d * (-1.0 + tor_out[2]), e_d * tor_out[3], e_d * tor_out[4], e_d * tor_out[5]
                };
                ml_ss_project_monotone_coeffs_dev(a_mon_d);
                const double b_az_d[4] = {
                    e_d * tor_out[6], e_d * tor_out[7], e_d * tor_out[8], e_d * tor_out[9]
                };
                double eta0_d = 0.0;
                if(e_d >= 1.0e-6) {
                    double ce = (a_d - R0n) / (a_d * e_d);
                    if(ce >  1.0) {ce =  1.0;}
                    if(ce < -1.0) {ce = -1.0;}
                    eta0_d = acos(ce);
                    if(vR0_rad < 0.0) {eta0_d = -eta0_d;}
                }
                auto eval_Md = [&](double eta, double &Mv, double &dpv) {
                    const double s1 = sin(eta), c1 = cos(eta);
                    const double s2 = 2.0*s1*c1, c2 = 2.0*c1*c1 - 1.0;
                    const double s3 = s2*c1 + c2*s1;
                    const double s4 = 2.0*s2*c2;
                    Mv = eta + a_mon_d[0]*s1 + 0.5*a_mon_d[1]*s2 + (1.0/3.0)*a_mon_d[2]*s3 + 0.25*a_mon_d[3]*s4;
                    const double nu_k  = ml_ss_kepler_nu_dev(eta, e_d);
                    const double M_kep = eta - e_d * s1;
                    dpv = (nu_k - M_kep) + b_az_d[0]*s1 + b_az_d[1]*s2 + b_az_d[2]*s3 + b_az_d[3]*s4;
                };
                double M0_d = 0.0, dpsi0_d = 0.0, eta1_d = 0.0, M1_d = 0.0, dpsi1_d = 0.0;
                eval_Md(eta0_d, M0_d, dpsi0_d);
                if(!ml_ss_invert_monotone_M_dev(a_mon_d, M0_d + om_r_d * dt_w, eta1_d)) {
                    emit_rk4_fallback(400);
                    return;
                }
                eval_Md(eta1_d, M1_d, dpsi1_d);
                const double R1n = (e_d >= 1.0e-6) ? (a_d * (1.0 - e_d * cos(eta1_d))) : R0n;
                const double dpsi_d = fmod(om_phi_d * dt_w + (dpsi1_d - dpsi0_d), ML_SS_TWO_PI);
                const double cpd = cos(dpsi_d), spd = sin(dpsi_d);
                double p1_s = 0.0, dp1_s = 0.0, d2p1_s = 0.0;
                ml_ss_spline_eval_dev(sp, R1n, p1_s, dp1_s, d2p1_s);
                const double vt1_d = L_2d_mag / R1n;
                const double v2_2d = 2.0 * (E_2d - p1_s);
                const double vr1_d = (v2_2d > vt1_d * vt1_d)
                    ? (((e_d >= 1.0e-6) ? (sin(eta1_d) >= 0.0 ? 1.0 : -1.0) : (vR0_rad >= 0.0 ? 1.0 : -1.0))
                       * sqrt(v2_2d - vt1_d * vt1_d))
                    : 0.0;
                const double nu0 = (dp0_s > 0.0 && sh.disk_kz > 0.0) ? sqrt(sh.disk_kz * dp0_s / R0n) : 0.0;
                const double nu1 = (dp1_s > 0.0 && sh.disk_kz > 0.0) ? sqrt(sh.disk_kz * dp1_s / R1n) : 0.0;
                double z1 = z0, vz1 = vz0;
                if(nu0 > 1.0e-12 && nu1 > 1.0e-12) {
                    const double nu_bar = 0.5 * (nu0 + nu1);
                    const double th_z   = nu_bar * dt_w;
                    double s_ad = sqrt(nu0 / nu1);
                    if(s_ad > 2.0) {s_ad = 2.0;}
                    if(s_ad < 0.5) {s_ad = 0.5;}
                    const double cz = cos(th_z), sz = sin(th_z);
                    z1  = s_ad * (z0 * cz + (vz0 / nu0) * sz);
                    vz1 = (1.0 / s_ad) * (-nu0 * z0 * sz + vz0 * cz);
                } else {
                    z1  = z0 + vz0 * dt_w;
                    vz1 = vz0;
                }
                double r1[3], v1[3];
                for(int d = 0; d < 3; d++) {
                    const double eR1 =  cpd * eR0[d] + spd * eT0[d];
                    const double eT1 = -spd * eR0[d] + cpd * eT0[d];
                    r1[d] = R1n * eR1 + z1 * sh.disk_axis[d];
                    v1[d] = vr1_d * eR1 + vt1_d * eT1 + vz1 * sh.disk_axis[d];
                }
                double phi1_phys = 0.0, a1_phys[3] = {0, 0, 0};
                ml_ss_eval_learned_3d_dev(sp, sh, r1[0], r1[1], r1[2], phi1_phys, a1_phys);
                const double E1_phys = 0.5 * (v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2]) + phi1_phys;
                const double r1c[3] = {r1[0] + rb1_end[0], r1[1] + rb1_end[1], r1[2] + rb1_end[2]};
                const double v1c[3] = {v1[0] + vb1_end[0], v1[1] + vb1_end[1], v1[2] + vb1_end[2]};
                const double L1[3] = {
                    r1c[1]*v1c[2] - r1c[2]*v1c[1],
                    r1c[2]*v1c[0] - r1c[0]*v1c[2],
                    r1c[0]*v1c[1] - r1c[1]*v1c[0]
                };
                d_out(k, 0) = r1c[0]; d_out(k, 1) = r1c[1]; d_out(k, 2) = r1c[2];
                d_out(k, 3) = v1c[0]; d_out(k, 4) = v1c[1]; d_out(k, 5) = v1c[2];
                d_out(k, 6) = E0_phys; d_out(k, 7) = E1_phys;
                d_out(k, 8) = L0_com[0]; d_out(k, 9) = L0_com[1]; d_out(k, 10) = L0_com[2];
                d_out(k, 11) = L1[0]; d_out(k, 12) = L1[1]; d_out(k, 13) = L1[2];
                d_ok(k) = (isfinite(E1_phys) && isfinite(r1c[0]) && isfinite(v1c[0])) ? 1 : 0;
                return;
            }

            const double er0[3] = {r0[0]/r0n, r0[1]/r0n, r0[2]/r0n};
            const double eL0[3] = {L0[0]/L0_mag, L0[1]/L0_mag, L0[2]/L0_mag};
            const double et0[3] = {
                eL0[1]*er0[2] - eL0[2]*er0[1],
                eL0[2]*er0[0] - eL0[0]*er0[2],
                eL0[0]*er0[1] - eL0[1]*er0[0]
            };

            /* Orbit-averaged 3D element extraction via exact SSOT helper (100% phase-invariant!) */
            const double vr0 = (r0[0]*v0[0] + r0[1]*v0[1] + r0[2]*v0[2]) / r0n;
            double E_mono = 0.0, rp = 0.0, ra = 0.0, a_eff = 0.0, e_eff = 0.0;
            if(!ml_ss_orbit_elements_3d_dev(sp, sh, r0, v0, E0_l, L0_mag, er0, et0,
                                            E_mono, rp, ra, a_eff, e_eff) ||
               (pot_kind == 0 && (e_eff > 0.992 || a_eff < sp.r_min * 0.25 || a_eff > sp.r_max * 1.5))) {
                if(pot_kind == 0) {emit_rk4_fallback(400); return;}
                d_ok(k) = 0; return;
            }
            const double u_a   = (log(a_eff) - ln_a_mid) / (ln_a_half > 1.0e-12 ? ln_a_half : 1.0);
            const double u_e   = 2.0 * e_eff - 1.0;

            /* 1. Evaluate trained ss_torus_map inline in registers! */
            double tor_in[2] = {u_a, u_e}, tor_out[10] = {0.0};
            double buf_a[ML_MAX_ONLINE_WIDTH], buf_b[ML_MAX_ONLINE_WIDTH];
            ml_eval_forward(tor_arch, d_tor_params, nullptr, tor_in, tor_out, buf_a, buf_b);

            double om_r_ref = 0.0, om_phi_ref = 0.0;
            ml_ss_epicyclic_ref_dev(sp, a_eff, om_r_ref, om_phi_ref);
            const double om_r_mono   = om_r_ref   * exp(e_eff * tor_out[0]);
            const double om_phi_mono = om_phi_ref * exp(e_eff * tor_out[1]);

            /* Two-Scale strictly O(1)-in-L Learned-Potential Propagator:
             *  - Boundary/sub-orbit regime (non-spherical 3D potential & N_orb <= 1.0):
             *    bounded O(1) (<= 200 steps) periapse-safe RK4 directly in the learned conservative 3D potential!
             *  - Deep-hierarchy super-stepping regime (pure Kepler OR N_orb > 1.0 up to 100,000+):
             *    strictly O(1) Engine 1 Neural Action-Angle + Secular Flow (ss_torus_map + ss_secular_3d)! */
            const double T_orb_est = ML_SS_TWO_PI / (om_r_mono > 1.0e-30 ? om_r_mono : 1.0);
            const double N_orb_win = dt_w / T_orb_est;
            if(sh.any_nonzero && N_orb_win <= 1.0) {
                emit_rk4_fallback(200);
                return;
            }

            /* e-factored harmonics vanish identically as e -> 0 (zero bias at e = 0, 5e-5, 1e-4!) */
            double a_mon[4] = {
                e_eff * (-1.0 + tor_out[2]),
                e_eff * tor_out[3],
                e_eff * tor_out[4],
                e_eff * tor_out[5]
            };
            ml_ss_project_monotone_coeffs_dev(a_mon);
            const double b_az[4] = {
                e_eff * tor_out[6],
                e_eff * tor_out[7],
                e_eff * tor_out[8],
                e_eff * tor_out[9]
            };

            /* Initial radial phase eta0 and smooth eccentricity vector e_vec = e_eff * e_hat (singularity-free at e=0!) */
            double eta0 = 0.0;
            double e_vec[3] = {0.0, 0.0, 0.0};
            if(e_eff >= 1.0e-6) {
                double cos_eta0 = (a_eff - r0n) / (a_eff * e_eff);
                if(cos_eta0 >  1.0) {cos_eta0 =  1.0;}
                if(cos_eta0 < -1.0) {cos_eta0 = -1.0;}
                eta0 = acos(cos_eta0);
                if(vr0 < 0.0) {eta0 = -eta0;}
                const double nu0 = ml_ss_kepler_nu_dev(eta0, e_eff);
                const double cn = cos(nu0), sn = sin(nu0);
                for(int d = 0; d < 3; d++) {
                    const double e_hat_d = cn * er0[d] - sn * et0[d];
                    e_vec[d] = e_eff * e_hat_d;
                }
            } else {
                /* Smooth position triad for exact circular orbits e_eff < 1e-6 down to e = 0 */
                eta0 = 0.0;
                for(int d = 0; d < 3; d++) {e_vec[d] = e_eff * er0[d];}
            }

            /* 2. Integrate 3D secular ODE via ss_secular_3d (O(1) slow-timescale midpoint steps!) */
            double L_hat[3]  = {eL0[0], eL0[1], eL0[2]};
            double e_cur[3]  = {e_vec[0], e_vec[1], e_vec[2]};
            double er_cur[3] = {er0[0], er0[1], er0[2]};
            double et_cur[3] = {et0[0], et0[1], et0[2]};
            double L_cur     = L0_mag;

            double dM_tot   = 0.0;
            double dPsi_sec = 0.0;

            auto eval_sec = [&](const double ev[3], const double lh[3], double out6[6]) {
                if(!sh.any_nonzero) {
                    for(int j = 0; j < 6; j++) {out6[j] = 0.0;}
                    return;
                }
                double sin8[8] = {ev[0], ev[1], ev[2], lh[0], lh[1], lh[2], u_a, u_e};
                ml_eval_forward(sec_arch, d_sec_params, nullptr, sin8, out6, buf_a, buf_b);
            };

            double s0[6] = {0.0};
            eval_sec(e_cur, L_hat, s0);
            const double om_sec_mag = om_r_mono * sqrt(s0[0]*s0[0] + s0[1]*s0[1] + s0[2]*s0[2]);
            int n_sec = 1;
            if(sh.any_nonzero && om_sec_mag * dt_w > 0.05) {
                n_sec = (int)ceil((om_sec_mag * dt_w) / 0.05);
                if(n_sec > 32) {n_sec = 32;}
            }
            const double h_sec = dt_w / (double)n_sec;
            const double max_dL_rate = r_cut * (F_max_phys + 1.0e-12);

            for(int is = 0; is < n_sec; is++) {
                double s_beg[6] = {0.0};
                if(is == 0) {for(int j = 0; j < 6; j++) {s_beg[j] = s0[j];}}
                else        {eval_sec(e_cur, L_hat, s_beg);}

                /* Midpoint Rodrigues step for exact constant-Lz cone & triaxial secular evolution.
                 * When the learned 3D potential is axisymmetric around z (sh.axisym_z == 1),
                 * enforce exact Noether conservation of L_z by rotating strictly around z_hat! */
                if(sh.axisym_z) {
                    const double sin_i2 = 1.0 - L_hat[2] * L_hat[2];
                    double om_z_beg = 0.0;
                    if(sin_i2 > 2.5e-3) {
                        const double z_dot_om = s_beg[2] - L_hat[2] * (L_hat[0]*s_beg[0] + L_hat[1]*s_beg[1] + L_hat[2]*s_beg[2]);
                        om_z_beg = om_r_mono * (z_dot_om / sin_i2);
                        if(om_z_beg >  0.25 * om_r_mono) {om_z_beg =  0.25 * om_r_mono;}
                        if(om_z_beg < -0.25 * om_r_mono) {om_z_beg = -0.25 * om_r_mono;}
                    }
                    const double rot_half[3] = {0.0, 0.0, 0.5 * h_sec * om_z_beg};
                    double L_mid[3], e_mid[3];
                    ml_ss_rodrigues_dev(rot_half, L_hat, L_mid);
                    ml_ss_rodrigues_dev(rot_half, e_cur, e_mid);
                    double s_mid[6] = {0.0};
                    eval_sec(e_mid, L_mid, s_mid);
                    double om_z_mid = 0.0;
                    if(sin_i2 > 2.5e-3) {
                        const double z_dot_m = s_mid[2] - L_mid[2] * (L_mid[0]*s_mid[0] + L_mid[1]*s_mid[1] + L_mid[2]*s_mid[2]);
                        om_z_mid = om_r_mono * (z_dot_m / sin_i2);
                        if(om_z_mid >  0.25 * om_r_mono) {om_z_mid =  0.25 * om_r_mono;}
                        if(om_z_mid < -0.25 * om_r_mono) {om_z_mid = -0.25 * om_r_mono;}
                    }
                    const double rot_full[3] = {0.0, 0.0, h_sec * om_z_mid};
                    double L_nxt[3], e_nxt[3], er_nxt[3], et_nxt[3];
                    ml_ss_rodrigues_dev(rot_full, L_hat, L_nxt);
                    ml_ss_rodrigues_dev(rot_full, e_cur, e_nxt);
                    ml_ss_rodrigues_dev(rot_full, er_cur, er_nxt);
                    ml_ss_rodrigues_dev(rot_full, et_cur, et_nxt);
                    for(int d = 0; d < 3; d++) {
                        L_hat[d] = L_nxt[d]; e_cur[d] = e_nxt[d]; er_cur[d] = er_nxt[d]; et_cur[d] = et_nxt[d];
                    }
                    const double om_r_eff   = om_r_mono   * (1.0 + s_mid[4]);
                    const double om_phi_eff = om_phi_mono * (1.0 + s_mid[5]) - om_z_mid * L_hat[2];
                    dM_tot   += om_r_eff   * h_sec;
                    dPsi_sec += om_phi_eff * h_sec;
                } else {
                    const double rot_half[3] = {
                        0.5 * h_sec * om_r_mono * s_beg[0],
                        0.5 * h_sec * om_r_mono * s_beg[1],
                        0.5 * h_sec * om_r_mono * s_beg[2]
                    };
                    double L_mid[3], e_mid[3];
                    ml_ss_rodrigues_dev(rot_half, L_hat, L_mid);
                    ml_ss_rodrigues_dev(rot_half, e_cur, e_mid);

                    double s_mid[6] = {0.0};
                    eval_sec(e_mid, L_mid, s_mid);
                    const double rot_full[3] = {
                        h_sec * om_r_mono * s_mid[0],
                        h_sec * om_r_mono * s_mid[1],
                        h_sec * om_r_mono * s_mid[2]
                    };
                    double L_nxt[3], e_nxt[3], er_nxt[3], et_nxt[3];
                    ml_ss_rodrigues_dev(rot_full, L_hat, L_nxt);
                    ml_ss_rodrigues_dev(rot_full, e_cur, e_nxt);
                    ml_ss_rodrigues_dev(rot_full, er_cur, er_nxt);
                    ml_ss_rodrigues_dev(rot_full, et_cur, et_nxt);
                    for(int d = 0; d < 3; d++) {
                        L_hat[d] = L_nxt[d]; e_cur[d] = e_nxt[d]; er_cur[d] = er_nxt[d]; et_cur[d] = et_nxt[d];
                    }

                    /* Physical torque bound clamp on dlnL_dt */
                    double dlnL = om_r_mono * s_mid[3];
                    if(fabs(dlnL) * L_cur > max_dL_rate && max_dL_rate > 0.0) {
                        dlnL = (dlnL > 0.0 ? 1.0 : -1.0) * (max_dL_rate / L_cur);
                    }
                    L_cur *= exp(dlnL * h_sec);

                    const double om_r_eff   = om_r_mono   * (1.0 + s_mid[4]);
                    const double om_phi_eff = om_phi_mono * (1.0 + s_mid[5]);
                    dM_tot   += om_r_eff   * h_sec;
                    dPsi_sec += om_phi_eff * h_sec;
                }
            }

            /* 3. Advance monotone radial mean anomaly M(eta0) -> M1 and invert to eta1! */
            auto eval_M_and_dpsi = [&](double eta, double &M_v, double &dpsi_v) {
                const double s1 = sin(eta),      c1 = cos(eta);
                const double s2 = 2.0 * s1 * c1, c2 = 2.0 * c1 * c1 - 1.0;
                const double s3 = s2 * c1 + c2 * s1;
                const double s4 = 2.0 * s2 * c2;
                M_v = eta + a_mon[0]*s1 + 0.5*a_mon[1]*s2 + (1.0/3.0)*a_mon[2]*s3 + 0.25*a_mon[3]*s4;
                const double nu_k  = ml_ss_kepler_nu_dev(eta, e_eff);
                const double M_kep = eta - e_eff * s1;
                dpsi_v = (nu_k - M_kep) + b_az[0]*s1 + b_az[1]*s2 + b_az[2]*s3 + b_az[3]*s4;
            };

            double M0 = 0.0, dpsi0 = 0.0;
            eval_M_and_dpsi(eta0, M0, dpsi0);
            double eta1 = 0.0;
            if(!ml_ss_invert_monotone_M_dev(a_mon, M0 + dM_tot, eta1)) {
                if(pot_kind == 0) {emit_rk4_fallback(400); return;}
                d_ok(k) = 0; return;
            }
            double M1_chk = 0.0, dpsi1 = 0.0;
            eval_M_and_dpsi(eta1, M1_chk, dpsi1);

            double r1n = (e_eff >= 1.0e-6) ? (a_eff * (1.0 - e_eff * cos(eta1))) : r0n;
            const double dpsi_tot = fmod(dPsi_sec + (dpsi1 - dpsi0), ML_SS_TWO_PI);
            const double cp = cos(dpsi_tot), sp_s = sin(dpsi_tot);

            double er1[3], et1[3], r1[3];
            for(int d = 0; d < 3; d++) {
                er1[d] =  cp * er_cur[d] + sp_s * et_cur[d];
                et1[d] = -sp_s * er_cur[d] + cp * et_cur[d];
                r1[d]  = r1n * er1[d];
            }

            /* Reconstruct energy- & L-exact velocity in the learned 3D potential!
             * If 3D non-spherical barrier slightly exceeds E0_l at a turning point (2*(E0_l-phi1_l) < vt1^2),
             * bisect r1n smoothly toward the well interior a_eff onto the exact 3D turning surface
             * U_eff,3D(r1) = E0_l -> preserves BOTH E and L_z with zero velocity clamping! */
            double phi1_l = 0.0, a1_l[3] = {0, 0, 0};
            ml_ss_eval_learned_3d_dev(sp, sh, r1[0], r1[1], r1[2], phi1_l, a1_l);
            double vt1 = L_cur / r1n;
            double v2_avail = 2.0 * (E0_l - phi1_l);
            if(v2_avail < vt1 * vt1) {
                double r_bad = r1n, r_good = -1.0;
                const double cands[9] = {
                    a_eff, 0.92*r1n, 1.08*r1n, 0.80*r1n, 1.25*r1n,
                    0.65*r1n, 1.50*r1n, 0.45*r1n, 2.00*r1n
                };
                for(int ic = 0; ic < 9; ic++) {
                    const double rc_try = cands[ic];
                    if(!(rc_try > 1.0e-12)) {continue;}
                    double pg = 0.0, ag[3] = {0, 0, 0};
                    ml_ss_eval_learned_3d_dev(sp, sh, rc_try*er1[0], rc_try*er1[1], rc_try*er1[2], pg, ag);
                    const double vt_g = L_cur / rc_try;
                    if(2.0 * (E0_l - pg) >= vt_g * vt_g) {r_good = rc_try; break;}
                }
                if(r_good > 0.0) {
                    for(int it = 0; it < 20; it++) {
                        const double rm = 0.5 * (r_bad + r_good);
                        double pm_t = 0.0, am_t[3];
                        ml_ss_eval_learned_3d_dev(sp, sh, rm*er1[0], rm*er1[1], rm*er1[2], pm_t, am_t);
                        const double vtm = L_cur / rm;
                        if(2.0 * (E0_l - pm_t) >= vtm * vtm) {r_good = rm;} else {r_bad = rm;}
                    }
                    r1n = r_good;
                    for(int d = 0; d < 3; d++) {r1[d] = r1n * er1[d];}
                    ml_ss_eval_learned_3d_dev(sp, sh, r1[0], r1[1], r1[2], phi1_l, a1_l);
                    vt1 = L_cur / r1n;
                    v2_avail = 2.0 * (E0_l - phi1_l);
                }
            }
            double vr1 = 0.0;
            if(v2_avail > vt1 * vt1) {
                const double vr_mag = sqrt(v2_avail - vt1 * vt1);
                const double sgn = (e_eff >= 1.0e-6) ? (sin(eta1) >= 0.0 ? 1.0 : -1.0)
                                                     : (vr0 >= 0.0 ? 1.0 : -1.0);
                vr1 = sgn * vr_mag;
            } else if(v2_avail > 0.0) {
                vt1 = sqrt(v2_avail);
                vr1 = 0.0;
            } else {
                if(pot_kind == 0) {emit_rk4_fallback(400); return;}
                d_ok(k) = 0;
                return;
            }

            double v1[3];
            for(int d = 0; d < 3; d++) {
                v1[d] = vr1 * er1[d] + vt1 * et1[d];
            }

            double phi1_phys = phi1_l, a1_phys[3] = {a1_l[0], a1_l[1], a1_l[2]};
            if(pot_kind != 0) {
                ml_ss_fixed_field_eval_dev(pot_kind, r1[0], r1[1], r1[2], phi1_phys, a1_phys);
            }
            const double E1_phys = 0.5 * (v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2]) + phi1_phys;
            const double r1c[3] = {r1[0] + rb1_end[0], r1[1] + rb1_end[1], r1[2] + rb1_end[2]};
            const double v1c[3] = {v1[0] + vb1_end[0], v1[1] + vb1_end[1], v1[2] + vb1_end[2]};
            const double L1[3] = {
                r1c[1]*v1c[2] - r1c[2]*v1c[1],
                r1c[2]*v1c[0] - r1c[0]*v1c[2],
                r1c[0]*v1c[1] - r1c[1]*v1c[0]
            };

            d_out(k, 0) = r1c[0]; d_out(k, 1) = r1c[1]; d_out(k, 2) = r1c[2];
            d_out(k, 3) = v1c[0]; d_out(k, 4) = v1c[1]; d_out(k, 5) = v1c[2];
            d_out(k, 6) = E0_phys; d_out(k, 7) = E1_phys;
            d_out(k, 8) = L0_com[0]; d_out(k, 9) = L0_com[1]; d_out(k, 10) = L0_com[2];
            d_out(k, 11) = L1[0]; d_out(k, 12) = L1[1]; d_out(k, 13) = L1[2];
            d_ok(k) = (isfinite(E1_phys) && isfinite(r1c[0]) && isfinite(v1c[0])) ? 1 : 0;
        });
}

#endif /* !GIZMO_ML_STANDALONE_TEST */

/* 18 columns per knot: [dp_x,dp_y,dp_z, dv_x,dv_y,dv_z, g_x,g_y,g_z, J_x,J_y,J_z, D_x,D_y,D_z, Q_x,Q_y,Q_z] */

/* Cancellation-free binary-doubling complex geometric sums (R13 P0-1):
 *   S0 = sum_{j=0}^{K-1} w^j
 *   S1 = sum_{j=0}^{K-1} j * w^j
 *   S2 = sum_{j=0}^{K-1} j^2 * w^j
 * for w = exp(i * dphi): ZERO division by (1 - w), ZERO small-angle cancellation for ANY (dphi, K),
 * running in O(log2 K) <= 20 iterations even for K = 1,000,000 orbits per segment! */
KOKKOS_INLINE_FUNCTION
void ml_ss_geom_sum012_dev(double dphi, int K,
                           double &s0r, double &s0i,
                           double &s1r, double &s1i,
                           double &s2r, double &s2i)
{
    s0r = 0.0; s0i = 0.0; s1r = 0.0; s1i = 0.0; s2r = 0.0; s2i = 0.0;
    if(K <= 0) {return;}
    const double dm = remainder(dphi, ML_SS_TWO_PI);
    double z_br = cos(dm), z_bi = sin(dm);
    double b0r = 1.0, b0i = 0.0, b1r = 0.0, b1i = 0.0, b2r = 0.0, b2i = 0.0;
    double z_ar = 1.0, z_ai = 0.0;
    double n_acc = 0.0, n_blk = 1.0;
    int rem = K;
    while(rem > 0) {
        if(rem & 1) {
            const double t0r = z_ar*b0r - z_ai*b0i, t0i = z_ar*b0i + z_ai*b0r;
            const double p1r = b1r + n_acc * b0r,    p1i = b1i + n_acc * b0i;
            const double p2r = b2r + 2.0 * n_acc * b1r + (n_acc * n_acc) * b0r;
            const double p2i = b2i + 2.0 * n_acc * b1i + (n_acc * n_acc) * b0i;
            s0r += t0r; s0i += t0i;
            s1r += z_ar*p1r - z_ai*p1i; s1i += z_ar*p1i + z_ai*p1r;
            s2r += z_ar*p2r - z_ai*p2i; s2i += z_ar*p2i + z_ai*p2r;
            const double nzr = z_ar*z_br - z_ai*z_bi, nzi = z_ar*z_bi + z_ai*z_br;
            z_ar = nzr; z_ai = nzi;
            n_acc += n_blk;
        }
        const double q1r = b1r + n_blk * b0r, q1i = b1i + n_blk * b0i;
        const double q2r = b2r + 2.0 * n_blk * b1r + (n_blk * n_blk) * b0r;
        const double q2i = b2i + 2.0 * n_blk * b1i + (n_blk * n_blk) * b0i;
        const double nb0r = b0r + (z_br*b0r - z_bi*b0i), nb0i = b0i + (z_br*b0i + z_bi*b0r);
        const double nb1r = b1r + (z_br*q1r - z_bi*q1i), nb1i = b1i + (z_br*q1i + z_bi*q1r);
        const double nb2r = b2r + (z_br*q2r - z_bi*q2i), nb2i = b2i + (z_br*q2i + z_bi*q2r);
        b0r = nb0r; b0i = nb0i; b1r = nb1r; b1i = nb1i; b2r = nb2r; b2i = nb2i;
        const double dzr = z_br*z_br - z_bi*z_bi, dzi = 2.0 * z_br * z_bi;
        z_br = dzr; z_bi = dzi;
        n_blk *= 2.0;
        rem >>= 1;
    }
}

/* 4d. O(1)-in-L Mode 1 GPU 33-knot stationary-anchor verification kernel (R9 P0-2 + R11 P0-3):
 * Uses the EXACT SAME anchor-comoving frame (r0 = r0_c - r0_bh, v0_rel = v0 - v0_bh) as the
 * production neural propagators so knot certification and propagation always evaluate the identical
 * orbit! Accumulates exact O(1) cycle-decomposed segment gravity impulse J_seg (cols 9..11) and
 * double-integrated displacement D_seg (cols 12..14) with zero 32-segment Nyquist aliasing even
 * over hundreds/thousands of deep-hierarchy orbits! Any accelerating anchor is rejected by
 * ml_ss_certify_stationary_anchor_knots() and routed straight to moving-anchor KDK Picard. */
void ml_ss_launch_neural_anchor_knots_kernel(
    const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *[9], Kokkos::DefaultExecutionSpace> &d_mem,
    const Kokkos::View<double[ML_SS_ANC_KNOTS][ML_SS_ANC_SUM_COLS], Kokkos::DefaultExecutionSpace> &d_sums,
    const Kokkos::View<double *[3], Kokkos::DefaultExecutionSpace> &d_sub_j,
    int M_grid,
    const Kokkos::View<int[1], Kokkos::DefaultExecutionSpace> &d_need_kdk,
    int n_other_local, double dt_w, double G_const, double h_bh,
    double r0_bh0, double r0_bh1, double r0_bh2,
    double v0_bh0, double v0_bh1, double v0_bh2,
    const MlSsMonopoleSpline &sp_grav, const MlSsPot3dShells &sh_grav,
    const MlArchSpec &tor_g, const double *p_tor_g,
    const MlSsMonopoleSpline &sp_gas, const MlSsPot3dShells &sh_gas,
    const MlArchSpec &tor_f, const double *p_tor_f,
    int has_gas_nn)
{
    constexpr int NSEG = ML_SS_ANC_KNOTS - 1;
    const double dt_seg = dt_w / (double)NSEG;
    const int n_sub_seg = (M_grid >= NSEG) ? (M_grid / NSEG) : 4;
    const double h_sub  = (M_grid > 0) ? (dt_w / (double)M_grid) : (dt_seg / 4.0);
    Kokkos::parallel_for("ml_ss_nn_anc_knots",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_other_local),
        KOKKOS_LAMBDA(const int k) {
            constexpr double GL2_OFF = 0.28867513459481288; /* 1 / (2*sqrt(3)) */
            constexpr double GL8_X[4] = {
                1.8343464249564984e-01, 5.2553240991632899e-01,
                7.9666647741362673e-01, 9.6028985649753618e-01
            };
            constexpr double GL8_W[4] = {
                3.6268378337836182e-01, 3.1370664587788716e-01,
                2.2238103445337445e-01, 1.0122853629037652e-01
            };
            constexpr double GL16_X[8] = {
                9.5012509837637441e-02, 2.8160355077925892e-01,
                4.5801677765722737e-01, 6.1787624440264377e-01,
                7.5540440835500311e-01, 8.6563120238783164e-01,
                9.4457502307323260e-01, 9.8940093499164994e-01
            };
            constexpr double GL16_W[8] = {
                1.8945061045506859e-01, 1.8260341504492361e-01,
                1.6915651939500262e-01, 1.4959598881657665e-01,
                1.2462897125553395e-01, 9.5158511682492994e-02,
                6.2253523938647609e-02, 2.7152459411754055e-02
            };
            const double r0_c[3] = {d_mem(k, 0), d_mem(k, 1), d_mem(k, 2)};
            const double v0_c[3] = {d_mem(k, 3), d_mem(k, 4), d_mem(k, 5)};
            const double mk      = d_mem(k, 6);
            const double hk      = d_mem(k, 7);
            const int is_g       = (has_gas_nn != 0 && d_mem(k, 8) > 0.5) ? 1 : 0;
            if(!(mk > 0.0)) {return;}
            const double hij     = (h_bh > hk) ? h_bh : hk;
            const double r0[3]   = {r0_c[0] - r0_bh0, r0_c[1] - r0_bh1, r0_c[2] - r0_bh2};
            const double v0[3]   = {v0_c[0] - v0_bh0, v0_c[1] - v0_bh1, v0_c[2] - v0_bh2};
            const MlSsMonopoleSpline &sp = is_g ? sp_gas : sp_grav;
            const MlSsPot3dShells    &sh = is_g ? sh_gas : sh_grav;
            const MlArchSpec         &ta = is_g ? tor_f  : tor_g;
            const double             *tp = is_g ? p_tor_f : p_tor_g;

            auto accum_k = [&](int m_idx, double tm_k, const double qm[3], const double vm_rel[3]) {
                const double rb0 = r0_bh0 + v0_bh0 * tm_k;
                const double rb1 = r0_bh1 + v0_bh1 * tm_k;
                const double rb2 = r0_bh2 + v0_bh2 * tm_k;
                const double rc0 = qm[0] + rb0, rc1 = qm[1] + rb1, rc2 = qm[2] + rb2;
                const double vc0 = vm_rel[0] + v0_bh0, vc1 = vm_rel[1] + v0_bh1, vc2 = vm_rel[2] + v0_bh2;
                Kokkos::atomic_add(&d_sums(m_idx, 0), mk * (rc0 - r0_c[0] - v0_c[0] * tm_k));
                Kokkos::atomic_add(&d_sums(m_idx, 1), mk * (rc1 - r0_c[1] - v0_c[1] * tm_k));
                Kokkos::atomic_add(&d_sums(m_idx, 2), mk * (rc2 - r0_c[2] - v0_c[2] * tm_k));
                Kokkos::atomic_add(&d_sums(m_idx, 3), mk * (vc0 - v0_c[0]));
                Kokkos::atomic_add(&d_sums(m_idx, 4), mk * (vc1 - v0_c[1]));
                Kokkos::atomic_add(&d_sums(m_idx, 5), mk * (vc2 - v0_c[2]));
                const double dx = qm[0], dy = qm[1], dz = qm[2];
                const double df = G_const * mk * ml_ss_soft_dphi_dr_over_r_dev(dx*dx + dy*dy + dz*dz, hij);
                Kokkos::atomic_add(&d_sums(m_idx, 6), dx * df);
                Kokkos::atomic_add(&d_sums(m_idx, 7), dy * df);
                Kokkos::atomic_add(&d_sums(m_idx, 8), dz * df);
            };
            auto accum_seg_jdq = [&](int seg_idx, const double J_s[3], const double D_s[3], const double Q_s[3]) {
                Kokkos::atomic_add(&d_sums(seg_idx,  9), J_s[0]);
                Kokkos::atomic_add(&d_sums(seg_idx, 10), J_s[1]);
                Kokkos::atomic_add(&d_sums(seg_idx, 11), J_s[2]);
                Kokkos::atomic_add(&d_sums(seg_idx, 12), D_s[0]);
                Kokkos::atomic_add(&d_sums(seg_idx, 13), D_s[1]);
                Kokkos::atomic_add(&d_sums(seg_idx, 14), D_s[2]);
                Kokkos::atomic_add(&d_sums(seg_idx, 15), Q_s[0]);
                Kokkos::atomic_add(&d_sums(seg_idx, 16), Q_s[1]);
                Kokkos::atomic_add(&d_sums(seg_idx, 17), Q_s[2]);
            };
            accum_k(0, 0.0, r0, v0);

            auto rk4_fallback_knots = [&]() {
                double q[3] = {r0[0], r0[1], r0[2]}, v[3] = {v0[0], v0[1], v0[2]};
                double df0 = G_const * mk * ml_ss_soft_dphi_dr_over_r_dev(q[0]*q[0]+q[1]*q[1]+q[2]*q[2], hij);
                double g_prev[3] = {q[0]*df0, q[1]*df0, q[2]*df0};
                const int nsub_rk = n_sub_seg;
                const double dt_sub = dt_seg / (double)nsub_rk;
                for(int seg = 0; seg < NSEG; seg++) {
                    double J_s[3] = {0.0, 0.0, 0.0}, D_s[3] = {0.0, 0.0, 0.0}, Q_s[3] = {0.0, 0.0, 0.0};
                    for(int s = 0; s < nsub_rk; s++) {
                        double qn[3], vn[3];
                        if(!ml_ss_rk4_learned_3d_dev(sp, sh, q, v, dt_sub, 500, qn, vn)) {
                            Kokkos::atomic_add(&d_need_kdk(0), 1);
                            return;
                        }
                        q[0]=qn[0]; q[1]=qn[1]; q[2]=qn[2]; v[0]=vn[0]; v[1]=vn[1]; v[2]=vn[2];
                        const double r2_rk = q[0]*q[0]+q[1]*q[1]+q[2]*q[2];
                        const double om_rk2 = G_const * sp.M_c * ml_ss_soft_dphi_dr_over_r_dev(r2_rk, hij);
                        if(om_rk2 > 0.0 && (ML_SS_TWO_PI / sqrt(om_rk2)) < 4.0 * h_sub) {
                            Kokkos::atomic_add(&d_need_kdk(0), 1);
                            return;
                        }
                        const double dfn = G_const * mk * ml_ss_soft_dphi_dr_over_r_dev(r2_rk, hij);
                        const double g_cur[3] = {q[0]*dfn, q[1]*dfn, q[2]*dfn};
                        const double t_mid     = ((double)s + 0.5) * dt_sub;
                        const double t_rem_mid = dt_seg - t_mid;
                        const double w_quad    = t_mid * t_rem_mid;
                        const int gj = seg * nsub_rk + s;
                        for(int d = 0; d < 3; d++) {
                            const double dg = 0.5 * (g_prev[d] + g_cur[d]) * dt_sub;
                            J_s[d] += dg;
                            D_s[d] += t_rem_mid * dg;
                            Q_s[d] += w_quad * dg;
                            if(gj < M_grid) {Kokkos::atomic_add(&d_sub_j(gj, d), dg);}
                            g_prev[d] = g_cur[d];
                        }
                    }
                    accum_k(seg + 1, (double)(seg + 1) * dt_seg, q, v);
                    accum_seg_jdq(seg, J_s, D_s, Q_s);
                }
            };

            const double ln_a_mid  = 0.5 * (log(sp.r_min * 0.8) + log(sp.r_max * 1.2));
            const double ln_a_half = 0.5 * (log(sp.r_max * 1.2) - log(sp.r_min * 0.8));
            double buf_a[ML_MAX_ONLINE_WIDTH], buf_b[ML_MAX_ONLINE_WIDTH];

            if(sh.gas_disk_vert) {
                const double nx = sh.disk_axis[0], ny = sh.disk_axis[1], nz = sh.disk_axis[2];
                const double z0  = r0[0]*nx + r0[1]*ny + r0[2]*nz;
                const double vz0 = v0[0]*nx + v0[1]*ny + v0[2]*nz;
                const double R0[3]  = {r0[0] - z0*nx, r0[1] - z0*ny, r0[2] - z0*nz};
                const double vR0[3] = {v0[0] - vz0*nx, v0[1] - vz0*ny, v0[2] - vz0*nz};
                const double R0n    = sqrt(R0[0]*R0[0] + R0[1]*R0[1] + R0[2]*R0[2]);
                const double Lz_2d  = (R0[1]*vR0[2] - R0[2]*vR0[1])*nx
                                    + (R0[2]*vR0[0] - R0[0]*vR0[2])*ny
                                    + (R0[0]*vR0[1] - R0[1]*vR0[0])*nz;
                const double L2 = fabs(Lz_2d);
                if(!(R0n > 1.0e-12) || !(L2 > 1.0e-20)) {rk4_fallback_knots(); return;}
                const double sgn_L = (Lz_2d >= 0.0) ? 1.0 : -1.0;
                const double eR0[3] = {R0[0]/R0n, R0[1]/R0n, R0[2]/R0n};
                const double eT0[3] = {
                    sgn_L*(ny*eR0[2]-nz*eR0[1]), sgn_L*(nz*eR0[0]-nx*eR0[2]), sgn_L*(nx*eR0[1]-ny*eR0[0])
                };
                const double vR0_rad = vR0[0]*eR0[0] + vR0[1]*eR0[1] + vR0[2]*eR0[2];
                double p0_s = 0.0, dp0_s = 0.0, d2p0_s = 0.0;
                ml_ss_spline_eval_dev(sp, R0n, p0_s, dp0_s, d2p0_s);
                const double E_2d = 0.5*(vR0[0]*vR0[0]+vR0[1]*vR0[1]+vR0[2]*vR0[2]) + p0_s;
                double rp = 0.0, ra = 0.0, rc = 0.0;
                if(!ml_ss_find_turning_points_dev(sp, E_2d, L2, R0n, rp, ra, rc)) {rk4_fallback_knots(); return;}
                const double a_d = 0.5*(ra + rp), e_d = (ra > rp) ? ((ra - rp)/(ra + rp)) : 0.0;
                if(e_d > 0.992 || a_d < sp.r_min*0.25 || a_d > sp.r_max*1.5) {rk4_fallback_knots(); return;}
                double tin[2] = {(log(a_d)-ln_a_mid)/(ln_a_half > 1e-12 ? ln_a_half : 1.0), 2.0*e_d - 1.0};
                double tout[10] = {0.0};
                ml_eval_forward(ta, tp, nullptr, tin, tout, buf_a, buf_b);
                double om_r_ref_ak = 0.0, om_phi_ref_ak = 0.0;
                ml_ss_epicyclic_ref_dev(sp, a_d, om_r_ref_ak, om_phi_ref_ak);
                const double om_r = om_r_ref_ak   * exp(e_d * tout[0]);
                const double om_p = om_phi_ref_ak * exp(e_d * tout[1]);
                double am[4] = {e_d*(-1.0+tout[2]), e_d*tout[3], e_d*tout[4], e_d*tout[5]};
                ml_ss_project_monotone_coeffs_dev(am);
                const double ba[4] = {e_d*tout[6], e_d*tout[7], e_d*tout[8], e_d*tout[9]};
                double eta0 = 0.0;
                if(e_d >= 1.0e-6) {
                    double ce = (a_d - R0n) / (a_d * e_d);
                    if(ce > 1.0) {ce = 1.0;} if(ce < -1.0) {ce = -1.0;}
                    eta0 = acos(ce);
                    if(vR0_rad < 0.0) {eta0 = -eta0;}
                }
                auto evM = [&](double eta, double &Mv, double &dpv) {
                    const double s1 = sin(eta), c1 = cos(eta), s2 = 2.0*s1*c1, c2 = 2.0*c1*c1 - 1.0;
                    const double s3 = s2*c1 + c2*s1, s4 = 2.0*s2*c2;
                    Mv  = eta + am[0]*s1 + 0.5*am[1]*s2 + (1.0/3.0)*am[2]*s3 + 0.25*am[3]*s4;
                    dpv = (ml_ss_kepler_nu_dev(eta, e_d) - (eta - e_d*s1)) + ba[0]*s1 + ba[1]*s2 + ba[2]*s3 + ba[3]*s4;
                };
                double M0 = 0.0, dp0 = 0.0;
                evM(eta0, M0, dp0);
                /* R16 P0-5: Match capped vertical dynamics via energy-matched kz_orb AND use the
                 * exact full 3D softened gravitational reaction g3 = df*zm matching the coupled KDK
                 * anchor solver identically (never understating vertical anchor impulses!). */
                const double kz_anc = sh.vert_slab.valid ? 1.0 : ml_ss_disk_kz_orb_dev(sp, sh, R0n, z0, vz0);
                const double nu0 = (dp0_s > 0.0 && kz_anc > 0.0) ? sqrt(kz_anc * dp0_s / R0n) : 0.0;
                auto eval_disk_g_frame = [&](double t_ev, double &g1, double &g2, double &g3, double &g3_im) -> bool {
                    double et = 0.0, Mv = 0.0, dpv = 0.0;
                    if(!ml_ss_invert_monotone_M_dev(am, M0 + om_r * t_ev, et)) {return false;}
                    evM(et, Mv, dpv);
                    const double Rm = (e_d >= 1.0e-6) ? (a_d * (1.0 - e_d * cos(et))) : R0n;
                    const double dp = fmod(om_p * t_ev + (dpv - dp0), ML_SS_TWO_PI);
                    const double zm  = (nu0 > 1.0e-12) ? (z0 * cos(nu0*t_ev) + (vz0/nu0) * sin(nu0*t_ev)) : (z0 + vz0*t_ev);
                    const double vzm = (nu0 > 1.0e-12) ? (-nu0 * z0 * sin(nu0*t_ev) + vz0 * cos(nu0*t_ev)) : vz0;
                    const double df  = G_const * mk * ml_ss_soft_dphi_dr_over_r_dev(Rm*Rm + zm*zm, hij);
                    g1 = df * Rm * cos(dp);
                    g2 = df * Rm * sin(dp);
                    g3 = df * zm;
                    g3_im = (nu0 > 1.0e-12) ? (df * (-vzm / nu0)) : 0.0;
                    return true;
                };
                const double T_r = (fabs(om_r) > 1.0e-12) ? (ML_SS_TWO_PI / fabs(om_r)) : 1.0e30;
                const bool z_per_ok = (nu0 > 1.0e-12) || (fabs(z0) <= 1.0e-12 && fabs(vz0) <= 1.0e-12);
                for(int seg = 0; seg < NSEG; seg++) {
                    const double t_a = (double)seg * dt_seg;
                    const double t_b = (seg + 1 == NSEG) ? dt_w : ((double)(seg + 1) * dt_seg);
                    const double h_s = t_b - t_a;
                    /* Endpoint knot m = seg + 1 */
                    double etm = 0.0, Mm = 0.0, dpm = 0.0;
                    if(!ml_ss_invert_monotone_M_dev(am, M0 + om_r * t_b, etm)) {Kokkos::atomic_add(&d_need_kdk(0), 1); return;}
                    evM(etm, Mm, dpm);
                    const double Rm = (e_d >= 1.0e-6) ? (a_d * (1.0 - e_d * cos(etm))) : R0n;
                    const double dp = fmod(om_p * t_b + (dpm - dp0), ML_SS_TWO_PI);
                    const double cpd = cos(dp), spd = sin(dp);
                    double pm_s = 0.0, dpm_s = 0.0, d2pm_s = 0.0;
                    ml_ss_spline_eval_dev(sp, Rm, pm_s, dpm_s, d2pm_s);
                    const double vtm = L2 / Rm;
                    const double v2m = 2.0 * (E_2d - pm_s);
                    const double vrm = (v2m > vtm*vtm) ? (((e_d >= 1e-6) ? (sin(etm) >= 0.0 ? 1.0 : -1.0) : (vR0_rad >= 0.0 ? 1.0 : -1.0)) * sqrt(v2m - vtm*vtm)) : 0.0;
                    const double zm  = (nu0 > 1.0e-12) ? (z0 * cos(nu0*t_b) + (vz0/nu0) * sin(nu0*t_b)) : (z0 + vz0*t_b);
                    const double vzm = (nu0 > 1.0e-12) ? (-nu0 * z0 * sin(nu0*t_b) + vz0 * cos(nu0*t_b)) : vz0;
                    double qm[3], vm[3];
                    for(int d = 0; d < 3; d++) {
                        const double eR1 = cpd*eR0[d] + spd*eT0[d], eT1 = -spd*eR0[d] + cpd*eT0[d];
                        qm[d] = Rm*eR1 + zm*sh.disk_axis[d];
                        vm[d] = vrm*eR1 + vtm*eT1 + vzm*sh.disk_axis[d];
                    }
                    accum_k(seg + 1, t_b, qm, vm);

                    /* Exact O(log K) cycle-decomposed segment moments (M0, M1, M2) -> (J_seg, D_seg, Q_seg) in orbital frame */
                    const int K_cyc = (z_per_ok && h_s > T_r) ? (int)floor(h_s / T_r) : 0;
                    double M0f[3] = {0.0, 0.0, 0.0}, M1f[3] = {0.0, 0.0, 0.0}, M2f[3] = {0.0, 0.0, 0.0};
                    double h_rem = h_s, t_rem0 = t_a, t_off = 0.0;
                    if(K_cyc >= 1) {
                        double j1r = 0.0, j1i = 0.0, m1r = 0.0, m1i = 0.0, m2r = 0.0, m2i = 0.0;
                        double j1zr = 0.0, j1zi = 0.0, m1zr = 0.0, m1zi = 0.0, m2zr = 0.0, m2zi = 0.0;
                        for(int q = 0; q < 8; q++) {
                            for(int sgn = -1; sgn <= 1; sgn += 2) {
                                const double tau  = 0.5 * (1.0 + (double)sgn * GL16_X[q]) * T_r;
                                const double wq   = 0.5 * GL16_W[q] * T_r;
                                const double tau2 = tau * tau;
                                double g1 = 0.0, g2 = 0.0, g3 = 0.0, g3i = 0.0;
                                if(!eval_disk_g_frame(t_a + tau, g1, g2, g3, g3i)) {Kokkos::atomic_add(&d_need_kdk(0), 1); return;}
                                j1r  += wq * g1;         j1i  += wq * g2;
                                m1r  += wq * tau  * g1;  m1i  += wq * tau  * g2;
                                m2r  += wq * tau2 * g1;  m2i  += wq * tau2 * g2;
                                j1zr += wq * g3;         j1zi += wq * g3i;
                                m1zr += wq * tau  * g3;  m1zi += wq * tau  * g3i;
                                m2zr += wq * tau2 * g3;  m2zi += wq * tau2 * g3i;
                            }
                        }
                        double s0r = 0.0, s0i = 0.0, s1r = 0.0, s1i = 0.0, s2r = 0.0, s2i = 0.0;
                        ml_ss_geom_sum012_dev(om_p * T_r, K_cyc, s0r, s0i, s1r, s1i, s2r, s2i);
                        const double Tr2 = T_r * T_r;
                        M0f[0] = s0r*j1r - s0i*j1i;
                        M0f[1] = s0r*j1i + s0i*j1r;
                        M1f[0] = T_r*(s1r*j1r - s1i*j1i) + (s0r*m1r - s0i*m1i);
                        M1f[1] = T_r*(s1r*j1i + s1i*j1r) + (s0r*m1i + s0i*m1r);
                        M2f[0] = Tr2*(s2r*j1r - s2i*j1i) + 2.0*T_r*(s1r*m1r - s1i*m1i) + (s0r*m2r - s0i*m2i);
                        M2f[1] = Tr2*(s2r*j1i + s2i*j1r) + 2.0*T_r*(s1r*m1i + s1i*m1r) + (s0r*m2i + s0i*m2r);
                        double z0r = 0.0, z0i = 0.0, z1r = 0.0, z1i = 0.0, z2r = 0.0, z2i = 0.0;
                        ml_ss_geom_sum012_dev(nu0 * T_r, K_cyc, z0r, z0i, z1r, z1i, z2r, z2i);
                        M0f[2] = z0r*j1zr - z0i*j1zi;
                        M1f[2] = T_r*(z1r*j1zr - z1i*j1zi) + (z0r*m1zr - z0i*m1zi);
                        M2f[2] = Tr2*(z2r*j1zr - z2i*j1zi) + 2.0*T_r*(z1r*m1zr - z1i*m1zi) + (z0r*m2zr - z0i*m2zi);
                        t_off  = (double)K_cyc * T_r;
                        h_rem  = h_s - t_off;
                        t_rem0 = t_a + t_off;
                    }
                    if(h_rem > 1.0e-30) {
                        for(int q = 0; q < 4; q++) {
                            for(int sgn = -1; sgn <= 1; sgn += 2) {
                                const double tau = 0.5 * (1.0 + (double)sgn * GL8_X[q]) * h_rem;
                                const double wq  = 0.5 * GL8_W[q] * h_rem;
                                const double s_loc = t_off + tau;
                                const double s2    = s_loc * s_loc;
                                double g1 = 0.0, g2 = 0.0, g3 = 0.0, g3i = 0.0;
                                if(!eval_disk_g_frame(t_rem0 + tau, g1, g2, g3, g3i)) {Kokkos::atomic_add(&d_need_kdk(0), 1); return;}
                                M0f[0] += wq * g1;         M0f[1] += wq * g2;         M0f[2] += wq * g3;
                                M1f[0] += wq * s_loc * g1; M1f[1] += wq * s_loc * g2; M1f[2] += wq * s_loc * g3;
                                M2f[0] += wq * s2 * g1;    M2f[1] += wq * s2 * g2;    M2f[2] += wq * s2 * g3;
                            }
                        }
                    }
                    double Jf[3], Df[3], Qf[3];
                    for(int c3 = 0; c3 < 3; c3++) {
                        Jf[c3] = M0f[c3];
                        Df[c3] = h_s * M0f[c3] - M1f[c3];
                        Qf[c3] = h_s * M1f[c3] - M2f[c3];
                    }
                    double J_s[3], D_s[3], Q_s[3];
                    for(int d = 0; d < 3; d++) {
                        J_s[d] = Jf[0]*eR0[d] + Jf[1]*eT0[d] + Jf[2]*sh.disk_axis[d];
                        D_s[d] = Df[0]*eR0[d] + Df[1]*eT0[d] + Df[2]*sh.disk_axis[d];
                        Q_s[d] = Qf[0]*eR0[d] + Qf[1]*eT0[d] + Qf[2]*sh.disk_axis[d];
                    }
                    accum_seg_jdq(seg, J_s, D_s, Q_s);
                }
                /* Nyquist-resolved fine sub-grid deposition: FAIL CLOSED to moving-anchor KDK if ANY
                 * particle orbit is unresolved on M_grid (T_eff < 4*h_sub) (R15 P0-1)! */
                const double T_eff_d = (nu0 > fabs(om_r)) ? (ML_SS_TWO_PI / nu0) : T_r;
                if(T_eff_d >= 4.0 * h_sub) {
                    for(int j = 0; j < M_grid; j++) {
                        const double t0_j = (double)j * h_sub;
                        double ga1 = 0.0, ga2 = 0.0, ga3 = 0.0, ga3i = 0.0;
                        double gb1 = 0.0, gb2 = 0.0, gb3 = 0.0, gb3i = 0.0;
                        if(!eval_disk_g_frame(t0_j + (0.5 - GL2_OFF) * h_sub, ga1, ga2, ga3, ga3i) ||
                           !eval_disk_g_frame(t0_j + (0.5 + GL2_OFF) * h_sub, gb1, gb2, gb3, gb3i)) {
                            Kokkos::atomic_add(&d_need_kdk(0), 1); return;
                        }
                        const double j1 = 0.5 * h_sub * (ga1 + gb1);
                        const double j2 = 0.5 * h_sub * (ga2 + gb2);
                        const double j3 = 0.5 * h_sub * (ga3 + gb3);
                        for(int d = 0; d < 3; d++) {
                            Kokkos::atomic_add(&d_sub_j(j, d), j1*eR0[d] + j2*eT0[d] + j3*sh.disk_axis[d]);
                        }
                    }
                } else {
                    Kokkos::atomic_add(&d_need_kdk(0), 1);
                    return;
                }
                return;
            }

            /* General 3D non-disk neural orbit knots */
            const double r0n = sqrt(r0[0]*r0[0] + r0[1]*r0[1] + r0[2]*r0[2]);
            const double L0[3] = {r0[1]*v0[2]-r0[2]*v0[1], r0[2]*v0[0]-r0[0]*v0[2], r0[0]*v0[1]-r0[1]*v0[0]};
            const double L0_mag = sqrt(L0[0]*L0[0] + L0[1]*L0[1] + L0[2]*L0[2]);
            if(!(r0n > 1.0e-12) || !(L0_mag > 1.0e-20)) {rk4_fallback_knots(); return;}
            const double er0[3] = {r0[0]/r0n, r0[1]/r0n, r0[2]/r0n};
            const double eL0[3] = {L0[0]/L0_mag, L0[1]/L0_mag, L0[2]/L0_mag};
            const double et0[3] = {eL0[1]*er0[2]-eL0[2]*er0[1], eL0[2]*er0[0]-eL0[0]*er0[2], eL0[0]*er0[1]-eL0[1]*er0[0]};
            const double vr0 = (r0[0]*v0[0] + r0[1]*v0[1] + r0[2]*v0[2]) / r0n;
            double phi0_l = 0.0, a0_l[3] = {0, 0, 0};
            ml_ss_eval_learned_3d_dev(sp, sh, r0[0], r0[1], r0[2], phi0_l, a0_l);
            const double E0_l = 0.5*(v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]) + phi0_l;
            double E_m = 0.0, rp = 0.0, ra = 0.0, a_e = 0.0, e_e = 0.0;
            if(!ml_ss_orbit_elements_3d_dev(sp, sh, r0, v0, E0_l, L0_mag, er0, et0, E_m, rp, ra, a_e, e_e) ||
               e_e > 0.992 || a_e < sp.r_min*0.25 || a_e > sp.r_max*1.5) {
                rk4_fallback_knots(); return;
            }
            double tin[2] = {(log(a_e)-ln_a_mid)/(ln_a_half > 1e-12 ? ln_a_half : 1.0), 2.0*e_e - 1.0};
            double tout[10] = {0.0};
            ml_eval_forward(ta, tp, nullptr, tin, tout, buf_a, buf_b);
            double om_r_ref_ak3 = 0.0, om_phi_ref_ak3 = 0.0;
            ml_ss_epicyclic_ref_dev(sp, a_e, om_r_ref_ak3, om_phi_ref_ak3);
            const double om_r = om_r_ref_ak3   * exp(e_e * tout[0]);
            const double om_p = om_phi_ref_ak3 * exp(e_e * tout[1]);
            if(sh.any_nonzero && (dt_w * om_r <= ML_SS_TWO_PI)) {rk4_fallback_knots(); return;}
            double am[4] = {e_e*(-1.0+tout[2]), e_e*tout[3], e_e*tout[4], e_e*tout[5]};
            ml_ss_project_monotone_coeffs_dev(am);
            const double ba[4] = {e_e*tout[6], e_e*tout[7], e_e*tout[8], e_e*tout[9]};
            double eta0 = 0.0;
            if(e_e >= 1.0e-6) {
                double ce = (a_e - r0n) / (a_e * e_e);
                if(ce > 1.0) {ce = 1.0;} if(ce < -1.0) {ce = -1.0;}
                eta0 = acos(ce);
                if(vr0 < 0.0) {eta0 = -eta0;}
            }
            auto evM3 = [&](double eta, double &Mv, double &dpv) {
                const double s1 = sin(eta), c1 = cos(eta), s2 = 2.0*s1*c1, c2 = 2.0*c1*c1 - 1.0;
                const double s3 = s2*c1 + c2*s1, s4 = 2.0*s2*c2;
                Mv  = eta + am[0]*s1 + 0.5*am[1]*s2 + (1.0/3.0)*am[2]*s3 + 0.25*am[3]*s4;
                dpv = (ml_ss_kepler_nu_dev(eta, e_e) - (eta - e_e*s1)) + ba[0]*s1 + ba[1]*s2 + ba[2]*s3 + ba[3]*s4;
            };
            double M0 = 0.0, dp0 = 0.0;
            evM3(eta0, M0, dp0);
            auto eval_3d_g_frame = [&](double t_ev, double &g1, double &g2) -> bool {
                double et = 0.0, Mv = 0.0, dpv = 0.0;
                if(!ml_ss_invert_monotone_M_dev(am, M0 + om_r * t_ev, et)) {return false;}
                evM3(et, Mv, dpv);
                const double rm = (e_e >= 1.0e-6) ? (a_e * (1.0 - e_e * cos(et))) : r0n;
                const double dp = fmod(om_p * t_ev + (dpv - dp0), ML_SS_TWO_PI);
                const double df = G_const * mk * ml_ss_soft_dphi_dr_over_r_dev(rm*rm, hij);
                g1 = df * rm * cos(dp);
                g2 = df * rm * sin(dp);
                return true;
            };
            const double T_r3 = (fabs(om_r) > 1.0e-12) ? (ML_SS_TWO_PI / fabs(om_r)) : 1.0e30;
            for(int seg = 0; seg < NSEG; seg++) {
                const double t_a = (double)seg * dt_seg;
                const double t_b = (seg + 1 == NSEG) ? dt_w : ((double)(seg + 1) * dt_seg);
                const double h_s = t_b - t_a;
                double etm = 0.0, Mm = 0.0, dpm = 0.0;
                if(!ml_ss_invert_monotone_M_dev(am, M0 + om_r * t_b, etm)) {Kokkos::atomic_add(&d_need_kdk(0), 1); return;}
                evM3(etm, Mm, dpm);
                const double rm = (e_e >= 1.0e-6) ? (a_e * (1.0 - e_e * cos(etm))) : r0n;
                const double dp = fmod(om_p * t_b + (dpm - dp0), ML_SS_TWO_PI);
                const double cp = cos(dp), sp_s = sin(dp);
                double qm[3], er1[3], et1[3];
                for(int d = 0; d < 3; d++) {
                    er1[d] =  cp*er0[d] + sp_s*et0[d];
                    et1[d] = -sp_s*er0[d] + cp*et0[d];
                    qm[d]  = rm * er1[d];
                }
                double pm_l = 0.0, am_l[3] = {0, 0, 0};
                ml_ss_eval_learned_3d_dev(sp, sh, qm[0], qm[1], qm[2], pm_l, am_l);
                const double vtm = L0_mag / rm;
                const double v2m = 2.0 * (E0_l - pm_l);
                const double vrm = (v2m > vtm*vtm) ? (((e_e >= 1e-6) ? (sin(etm) >= 0.0 ? 1.0 : -1.0) : (vr0 >= 0.0 ? 1.0 : -1.0)) * sqrt(v2m - vtm*vtm)) : 0.0;
                double vm[3];
                for(int d = 0; d < 3; d++) {vm[d] = vrm*er1[d] + vtm*et1[d];}
                accum_k(seg + 1, t_b, qm, vm);

                const int K_cyc = (h_s > T_r3) ? (int)floor(h_s / T_r3) : 0;
                double M0f[2] = {0.0, 0.0}, M1f[2] = {0.0, 0.0}, M2f[2] = {0.0, 0.0};
                double h_rem = h_s, t_rem0 = t_a, t_off = 0.0;
                if(K_cyc >= 1) {
                    double j1r = 0.0, j1i = 0.0, m1r = 0.0, m1i = 0.0, m2r = 0.0, m2i = 0.0;
                    for(int q = 0; q < 8; q++) {
                        for(int sgn = -1; sgn <= 1; sgn += 2) {
                            const double tau  = 0.5 * (1.0 + (double)sgn * GL16_X[q]) * T_r3;
                            const double wq   = 0.5 * GL16_W[q] * T_r3;
                            const double tau2 = tau * tau;
                            double g1 = 0.0, g2 = 0.0;
                            if(!eval_3d_g_frame(t_a + tau, g1, g2)) {Kokkos::atomic_add(&d_need_kdk(0), 1); return;}
                            j1r += wq * g1;        j1i += wq * g2;
                            m1r += wq * tau  * g1; m1i += wq * tau  * g2;
                            m2r += wq * tau2 * g1; m2i += wq * tau2 * g2;
                        }
                    }
                    double s0r = 0.0, s0i = 0.0, s1r = 0.0, s1i = 0.0, s2r = 0.0, s2i = 0.0;
                    ml_ss_geom_sum012_dev(om_p * T_r3, K_cyc, s0r, s0i, s1r, s1i, s2r, s2i);
                    const double Tr2 = T_r3 * T_r3;
                    M0f[0] = s0r*j1r - s0i*j1i;
                    M0f[1] = s0r*j1i + s0i*j1r;
                    M1f[0] = T_r3*(s1r*j1r - s1i*j1i) + (s0r*m1r - s0i*m1i);
                    M1f[1] = T_r3*(s1r*j1i + s1i*j1r) + (s0r*m1i + s0i*m1r);
                    M2f[0] = Tr2*(s2r*j1r - s2i*j1i) + 2.0*T_r3*(s1r*m1r - s1i*m1i) + (s0r*m2r - s0i*m2i);
                    M2f[1] = Tr2*(s2r*j1i + s2i*j1r) + 2.0*T_r3*(s1r*m1i + s1i*m1r) + (s0r*m2i + s0i*m2r);
                    t_off  = (double)K_cyc * T_r3;
                    h_rem  = h_s - t_off;
                    t_rem0 = t_a + t_off;
                }
                if(h_rem > 1.0e-30) {
                    for(int q = 0; q < 4; q++) {
                        for(int sgn = -1; sgn <= 1; sgn += 2) {
                            const double tau = 0.5 * (1.0 + (double)sgn * GL8_X[q]) * h_rem;
                            const double wq  = 0.5 * GL8_W[q] * h_rem;
                            const double s_loc = t_off + tau;
                            const double s2    = s_loc * s_loc;
                            double g1 = 0.0, g2 = 0.0;
                            if(!eval_3d_g_frame(t_rem0 + tau, g1, g2)) {Kokkos::atomic_add(&d_need_kdk(0), 1); return;}
                            M0f[0] += wq * g1;         M0f[1] += wq * g2;
                            M1f[0] += wq * s_loc * g1; M1f[1] += wq * s_loc * g2;
                            M2f[0] += wq * s2 * g1;    M2f[1] += wq * s2 * g2;
                        }
                    }
                }
                const double Jf[2] = {M0f[0], M0f[1]};
                const double Df[2] = {h_s*M0f[0] - M1f[0], h_s*M0f[1] - M1f[1]};
                const double Qf[2] = {h_s*M1f[0] - M2f[0], h_s*M1f[1] - M2f[1]};
                double J_s[3], D_s[3], Q_s[3];
                for(int d = 0; d < 3; d++) {
                    J_s[d] = Jf[0]*er0[d] + Jf[1]*et0[d];
                    D_s[d] = Df[0]*er0[d] + Df[1]*et0[d];
                    Q_s[d] = Qf[0]*er0[d] + Qf[1]*et0[d];
                }
                accum_seg_jdq(seg, J_s, D_s, Q_s);
            }
            /* Nyquist-resolved fine sub-grid deposition: FAIL CLOSED to moving-anchor KDK if ANY
             * particle orbit is unresolved on M_grid (T_r3 < 4*h_sub) (R15 P0-1)! */
            if(T_r3 >= 4.0 * h_sub) {
                for(int j = 0; j < M_grid; j++) {
                    const double t0_j = (double)j * h_sub;
                    double ga1 = 0.0, ga2 = 0.0, gb1 = 0.0, gb2 = 0.0;
                    if(!eval_3d_g_frame(t0_j + (0.5 - GL2_OFF) * h_sub, ga1, ga2) ||
                       !eval_3d_g_frame(t0_j + (0.5 + GL2_OFF) * h_sub, gb1, gb2)) {
                        Kokkos::atomic_add(&d_need_kdk(0), 1); return;
                    }
                    const double j1 = 0.5 * h_sub * (ga1 + gb1);
                    const double j2 = 0.5 * h_sub * (ga2 + gb2);
                    for(int d = 0; d < 3; d++) {
                        Kokkos::atomic_add(&d_sub_j(j, d), j1*er0[d] + j2*et0[d]);
                    }
                }
            } else {
                Kokkos::atomic_add(&d_need_kdk(0), 1);
                return;
            }
        });
}

/* Shared stationary-anchor fast-path admission gate (R10 P0-1 + R11 P0-3 + R14/R15 P0-1):
 * Certifies BOTH excursion/drift AND the omitted anchor-frame fictitious acceleration -r_bh''
 * across every particle radius up to r_cut (v_cut = sqrt(G*m_bh/r_cut)), combining exact O(log K)
 * cycle-decomposed segment integrals WITH the Nyquist-resolved M_grid partial-segment impulse grid
 * (any unresolved orbit fails closed to moving-anchor KDK before reaching this gate!). */
bool ml_ss_certify_stationary_anchor_knots(
    const double glob_f[ML_SS_ANC_KNOTS * ML_SS_ANC_SUM_COLS],
    const double *glob_sub_j, int M_grid,
    double m_bh, double dt_w, double G_const,
    double r_ref, double r_cut, const double r0_bh[3], const double v0_bh[3],
    MlSsAnchorTraj &tr_out)
{
    if(!(m_bh > 0.0) || !(dt_w > 0.0) || !(r_ref > 0.0) || !(r_cut > 0.0) ||
       !std::isfinite(m_bh) || !std::isfinite(dt_w) ||
       glob_sub_j == nullptr || M_grid <= 0) {
        return false;
    }
    constexpr int NSEG = ML_SS_ANC_KNOTS - 1;
    const double dt_seg = dt_w / (double)NSEG;
    MlSsAnchorTraj tr{};
    tr.active    = 1;
    tr.dt_span   = dt_w;
    tr.r_min_ref = r_ref;
    double max_disp = 0.0, max_dv = 0.0;
    const double v_ref = sqrt(std::max(1.0e-12, G_const * m_bh / r_ref));
    const double v_cut = sqrt(std::max(1.0e-12, G_const * m_bh / std::max(r_cut, r_ref)));
    for(int m = 0; m < ML_SS_ANC_KNOTS; m++) {
        const double tm = (m == NSEG) ? dt_w : ((double)m * dt_seg);
        double dp2 = 0.0, dv2 = 0.0;
        for(int d = 0; d < 3; d++) {
            const double rb_ball = r0_bh[d] + v0_bh[d] * tm;
            tr.r[m][d]  = rb_ball - glob_f[m * ML_SS_ANC_SUM_COLS + d] / m_bh;
            tr.v[m][d]  = v0_bh[d] - glob_f[m * ML_SS_ANC_SUM_COLS + 3 + d] / m_bh;
            const double gm = glob_f[m * ML_SS_ANC_SUM_COLS + 6 + d];
            if(!std::isfinite(tr.r[m][d]) || !std::isfinite(tr.v[m][d]) || !std::isfinite(gm)) {
                return false;
            }
            const double d1 = tr.r[m][d] - r0_bh[d];
            const double d3 = tr.v[m][d] - v0_bh[d];
            dp2 += d1 * d1; dv2 += d3 * d3;
        }
        if(sqrt(dp2) > max_disp) {max_disp = sqrt(dp2);}
        if(sqrt(dv2) > max_dv)   {max_dv   = sqrt(dv2);}
    }
    /* Accumulate exact O(log K) cycle-decomposed direct-gravity velocity impulse, double-integrated
     * displacement, AND exact intra-segment quadratic moment Q_seg over [0, dt_w] (R13 P0-1: identical
     * bounds as ml_ss_solve_coupled_anchor_traj_kdk_collective — catches K >= 1 periodic reflex!) */
    double g_imp[3] = {0.0, 0.0, 0.0}, r_gimp[3] = {0.0, 0.0, 0.0};
    double r_gimp_k[ML_SS_ANC_KNOTS][3] = {{0.0}};
    double dv_grav_max = 0.0, dv_intra_max = 0.0, dr_intra_max = 0.0, work = 0.0;
    for(int m = 0; m < NSEG; m++) {
        const double h_seg = (m + 1 == NSEG) ? (dt_w - (double)m * dt_seg) : dt_seg;
        double D_ac[3], Q_ac[3], ga_ac[3], gb_ac[3];
        for(int d = 0; d < 3; d++) {
            const double J_md = glob_f[m * ML_SS_ANC_SUM_COLS +  9 + d];
            const double D_md = glob_f[m * ML_SS_ANC_SUM_COLS + 12 + d];
            const double Q_md = glob_f[m * ML_SS_ANC_SUM_COLS + 15 + d];
            if(!std::isfinite(J_md) || !std::isfinite(D_md) || !std::isfinite(Q_md)) {return false;}
            r_gimp[d] += g_imp[d] * h_seg + D_md;
            r_gimp_k[m + 1][d] = r_gimp[d];
            g_imp[d]  += J_md;
            work      += (h_seg > 1.0e-30 ? (J_md / h_seg) : 0.0) * (tr.r[m + 1][d] - tr.r[m][d]);
            const double g_bar = (h_seg > 1.0e-30) ? (J_md / h_seg) : 0.0;
            D_ac[d]  = D_md - 0.5 * h_seg * J_md;
            Q_ac[d]  = Q_md - (h_seg * h_seg / 6.0) * J_md;
            ga_ac[d] = glob_f[m * ML_SS_ANC_SUM_COLS + 6 + d] - g_bar;
            gb_ac[d] = glob_f[(m + 1) * ML_SS_ANC_SUM_COLS + 6 + d] - g_bar;
        }
        const double dvg_c = sqrt(g_imp[0]*g_imp[0] + g_imp[1]*g_imp[1] + g_imp[2]*g_imp[2]);
        if(dvg_c > dv_grav_max) {dv_grav_max = dvg_c;}
        if(h_seg > 1.0e-30) {
            const double vs = sqrt(D_ac[0]*D_ac[0] + D_ac[1]*D_ac[1] + D_ac[2]*D_ac[2]) / h_seg;
            const double dot_a = -(ga_ac[0]*Q_ac[0] + ga_ac[1]*Q_ac[1] + ga_ac[2]*Q_ac[2]) / (2.0 * h_seg);
            const double dot_b = -(gb_ac[0]*Q_ac[0] + gb_ac[1]*Q_ac[1] + gb_ac[2]*Q_ac[2]) / (2.0 * h_seg);
            const double vc2 = std::max(0.0, std::max(dot_a, dot_b));
            const double v_in = vs + hypot(vs, sqrt(vc2));
            const double dr_in = sqrt(Q_ac[0]*Q_ac[0] + Q_ac[1]*Q_ac[1] + Q_ac[2]*Q_ac[2]) / (2.0 * h_seg);
            if(v_in  > dv_intra_max) {dv_intra_max = v_in;}
            if(dr_in > dr_intra_max) {dr_intra_max = dr_in;}
        }
    }
    double max_chord_diff = 0.0, dr_grav_chord = 0.0;
    const double v_ch[3] = {
        (tr.r[NSEG][0] - r0_bh[0]) / dt_w,
        (tr.r[NSEG][1] - r0_bh[1]) / dt_w,
        (tr.r[NSEG][2] - r0_bh[2]) / dt_w
    };
    const double vg_ch[3] = {
        r_gimp_k[NSEG][0] / dt_w, r_gimp_k[NSEG][1] / dt_w, r_gimp_k[NSEG][2] / dt_w
    };
    for(int m = 1; m < NSEG; m++) {
        const double tm = (double)m * dt_seg;
        double cd2 = 0.0, gd2 = 0.0;
        for(int d = 0; d < 3; d++) {
            const double dc = tr.r[m][d] - (r0_bh[d] + v_ch[d] * tm);
            const double dg = r_gimp_k[m][d] - vg_ch[d] * tm;
            cd2 += dc * dc;
            gd2 += dg * dg;
        }
        const double cd = sqrt(cd2), gd = sqrt(gd2);
        if(cd > max_chord_diff) {max_chord_diff = cd;}
        if(gd > dr_grav_chord)  {dr_grav_chord  = gd;}
    }
    /* Exact Nyquist-resolved fine-grid partial-segment impulse & chord-deviation bound PLUS
     * unconditional unresolved-tail triangle bound (R14 P0-1: zero multi-frequency cancellation kernel!) */
    const double h_grid = dt_w / (double)M_grid;
    double dv_grid_max = 0.0, dr_grid_chord = 0.0;
    double vg_run[3] = {0.0, 0.0, 0.0}, rg_run[3] = {0.0, 0.0, 0.0};
    std::vector<double> rg_pts;
    try {rg_pts.assign((size_t)(M_grid + 1) * 3u, 0.0);} catch(...) {return false;}
    for(int j = 0; j < M_grid; j++) {
        for(int d = 0; d < 3; d++) {
            const double Jj = glob_sub_j[(size_t)j * 3u + (size_t)d];
            if(!std::isfinite(Jj)) {return false;}
            rg_run[d] += vg_run[d] * h_grid + 0.5 * Jj * h_grid;
            vg_run[d] += Jj;
            rg_pts[(size_t)(j + 1) * 3u + (size_t)d] = rg_run[d];
        }
        const double vm = sqrt(vg_run[0]*vg_run[0] + vg_run[1]*vg_run[1] + vg_run[2]*vg_run[2]);
        if(vm > dv_grid_max) {dv_grid_max = vm;}
    }
    const double vg_sub_ch[3] = {rg_run[0] / dt_w, rg_run[1] / dt_w, rg_run[2] / dt_w};
    for(int j = 1; j < M_grid; j++) {
        const double tj = (double)j * h_grid;
        double gd2 = 0.0;
        for(int d = 0; d < 3; d++) {
            const double dg = rg_pts[(size_t)j * 3u + (size_t)d] - vg_sub_ch[d] * tj;
            gd2 += dg * dg;
        }
        const double gd = sqrt(gd2);
        if(gd > dr_grid_chord) {dr_grid_chord = gd;}
    }
    const double r_cut_eff = std::max(r_cut, r_ref);
    const double vg_ch_mag = sqrt(vg_ch[0]*vg_ch[0] + vg_ch[1]*vg_ch[1] + vg_ch[2]*vg_ch[2]);
    if(!(max_disp        <= 5.0e-3 * r_cut_eff &&
         max_chord_diff  <= 5.0e-3 * r_ref &&
         max_dv          <= 5.0e-3 * v_cut &&
         dv_grav_max     <= 5.0e-3 * v_cut &&
         vg_ch_mag       <= 5.0e-3 * v_cut &&
         dv_grid_max     <= 5.0e-3 * v_cut &&
         dr_grid_chord   <= 5.0e-3 * r_ref &&
         dv_intra_max    <= 5.0e-3 * v_cut &&
         dr_intra_max    <= 5.0e-3 * r_ref &&
         dr_grav_chord   <= 5.0e-3 * r_ref)) {
        return false;
    }
    if(!(std::isfinite(work) && fabs(work) <= 1.0e-4 * m_bh * v_ref * v_ref)) {return false;}
    tr.disp_max     = max_disp;
    tr.use_kdk_mode = 0;
    tr.work_coupled = work;
    tr.work_valid   = 1;
    tr_out = tr;
    return true;
}

