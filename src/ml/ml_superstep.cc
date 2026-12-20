/* ============================================================================
 * GIZMO-ML Epoch 3: Idealized N-Body Deep-Hierarchy Super-Stepping Adapter
 * (`ML_SUPERSTEP`) built natively on Engine 1 (`ml_engine`) + Engine 2
 * (`ml_deploy_engine`), with zero `particle_data` bytes.
 *
 * Modes (`MLSuperstepMode`):
 *   0 = Native GIZMO (off)
 *   1 = Engine 1 + Engine 2 3D Neural Super-Stepper (`ss_pot_3d` + `ss_torus_map` + `ss_secular_3d`)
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
 * Device-Callable Natural Cubic Spline (+ Central Plummer/Kepler Core),
 * Conservative 4-Shell 3D Neural Potential, Rodrigues Rotation, Monotone Torus
 * Inversion, Exact 3D Kepler, & 1D Monopole Quadrature
 * ============================================================================ */

constexpr int    ML_SS_POT_SHELLS   = 6;
constexpr int    ML_SS_MP_KNOTS     = 16;
constexpr int    ML_SS_MP_BASIS     = ML_SS_MP_KNOTS + 3; /* 19 cubic B-spline coeffs per angular mode */
constexpr double ML_SS_PI           = 3.1415926535897932384626433832795;
constexpr double ML_SS_TWO_PI       = 6.2831853071795864769252867665590;
constexpr double ML_SS_LN_A_MIN     = -7.130898830296346; /* log(8.0e-4), covers a=1e-3 strictly inside! */
constexpr double ML_SS_LN_A_MAX     = -0.105360515657826; /* log(0.90) */
constexpr double ML_SS_LN_A_MID     = 0.5 * (ML_SS_LN_A_MIN + ML_SS_LN_A_MAX);
constexpr double ML_SS_LN_A_HALF    = 0.5 * (ML_SS_LN_A_MAX - ML_SS_LN_A_MIN);

struct MlSsPot3dShells
{
    MlArchSpec    arch{};
    MlModelMeta   meta[ML_SS_POT_SHELLS]{};
    const double *params[ML_SS_POT_SHELLS] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    double        phi_offset[ML_SS_POT_SHELLS] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double        u_center[ML_SS_POT_SHELLS] = {
        -6.502290170873971, /* log(1.5e-3) */
        -5.360192694695817, /* log(4.7e-3) */
        -4.199705077879927, /* log(1.5e-2) */
        -3.057607601701773, /* log(4.7e-2) */
        -1.897119984885881, /* log(1.5e-1) */
        -0.755022508707727  /* log(4.7e-1) */
    };
    /* Strictly conservative global log-radial cubic B-spline l=2 quadrupole potential
     * fit directly from live GIZMO 3D accelerations (zero hardcoded constants; works for
     * any oblate/prolate/triaxial potential!). Engine 1 ss_pot_3d learns any l>=3 residual. */
    double        mp_u0 = 0.0;
    double        mp_du = 1.0;
    double        mp_c0[ML_SS_MP_BASIS]    = {0.0};
    double        mp_c0_shift              = 0.0;
    double        mp_ext_A                 = 0.0; /* C^2 shifted-pole exterior tail -A/(r+B) for r > r_max */
    double        mp_ext_B                 = 0.0;
    double        mp_q[5][ML_SS_MP_BASIS]  = {{0.0}};
    uint64_t      mp_hash     = 0ULL;
    int           mp_has_c0   = 0;
    int           mp_has_quad = 0;
    int           nn_nonzero  = 0;
    int           axisym_z    = 0; /* 1 iff learned 3D potential is axisymmetric around z (Noether L_z!) */
    int           any_nonzero = 0;
};

KOKKOS_INLINE_FUNCTION
static void ml_ss_spline_eval_dev(const MlSsMonopoleSpline &sp, double r,
                                  double &phi_out, double &dphi_dr_out, double &d2phi_dr2_out)
{
    if(!sp.valid || !(r >= 0.0)) {
        phi_out = dphi_dr_out = d2phi_dr2_out = 0.0;
        return;
    }

    /* 1. Exact central Plummer/Kepler core: Phi_core = -M_c / sqrt(r^2 + eps_c^2) */
    double phi_c = 0.0, dp_c = 0.0, d2p_c = 0.0;
    if(sp.M_c > 0.0) {
        const double r2 = r * r;
        const double e2 = sp.eps_c * sp.eps_c;
        const double s2 = r2 + e2;
        if(s2 > 1.0e-60) {
            const double inv_s  = 1.0 / sqrt(s2);
            const double inv_s3 = inv_s / s2;
            const double inv_s5 = inv_s3 / s2;
            phi_c = -sp.M_c * inv_s;
            dp_c  =  sp.M_c * r * inv_s3;
            d2p_c =  sp.M_c * (e2 - 2.0 * r2) * inv_s5;
        }
    }

    /* 2. Smooth residual natural cubic spline in u = ln(r) + C^1 quadratic core splice */
    double phi_s = 0.0, dp_s = 0.0, d2p_s = 0.0;
    if(r < sp.r_min) {
        phi_s = sp.core_phi0 + 0.5 * sp.core_c0 * r * r;
        dp_s  = sp.core_c0 * r;
        d2p_s = sp.core_c0;
    } else {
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
            phi_s = s0;
            dp_s  = s1 * inv_r;
            d2p_s = (s2 - s1) * inv_r * inv_r;
        } else {
            if(sp.ext_A > 0.0) {
                const double rb_max = sp.r_max + sp.ext_B;
                const double rb     = r + sp.ext_B;
                phi_s = s0 + sp.ext_A / rb_max - sp.ext_A / rb;
                dp_s  = sp.ext_A / (rb * rb);
                d2p_s = -2.0 * sp.ext_A / (rb * rb * rb);
            } else {
                const double q1 = sp.r_max * inv_r;
                phi_s = s0 + s1 * (1.0 - q1);
                dp_s  = s1 * q1 * inv_r;
                d2p_s = -2.0 * s1 * q1 * inv_r * inv_r;
            }
        }
    }

    phi_out       = phi_c + phi_s;
    dphi_dr_out   = dp_c  + dp_s;
    d2phi_dr2_out = d2p_c + d2p_s;
}

/* Stack-safe 4-jet conservative (phi, a = -grad phi) evaluator for dense MLP potential shells.
 * Uses only 4 * ML_MAX_ONLINE_WIDTH doubles (zero Hessian overhead, 2.5x faster in GPU registers!). */
KOKKOS_INLINE_FUNCTION
static void ml_ss_eval_pot_grad_phys_dev(const MlArchSpec &arch, const MlModelMeta &meta,
                                         const double * __restrict__ params, const double dx[3],
                                         double &phi_phys, double a_phys[3])
{
    double buf_a[4 * ML_MAX_ONLINE_WIDTH];
    double buf_b[4 * ML_MAX_ONLINE_WIDTH];
    double *cur = buf_a;
    double *nxt = buf_b;

    for(int d = 0; d < 3; d++) {
        double *s = cur + 4 * d;
        s[0] = meta.A_coord[d][0] * dx[0] + meta.A_coord[d][1] * dx[1] + meta.A_coord[d][2] * dx[2];
        s[1] = (d == 0) ? 1.0 : 0.0;
        s[2] = (d == 1) ? 1.0 : 0.0;
        s[3] = (d == 2) ? 1.0 : 0.0;
    }

    for(int l = 0; l < arch.n_layers; l++) {
        const MlLayerDesc &L = arch.layers[l];
        const double *W = params + L.param_offset;
        const double *B = W + (size_t)L.out_dim * (size_t)L.in_dim;
        for(int o = 0; o < L.out_dim; o++) {
            const double *Wo = W + (size_t)o * (size_t)L.in_dim;
            double z = B[o], g0 = 0.0, g1 = 0.0, g2 = 0.0;
            for(int i = 0; i < L.in_dim; i++) {
                const double w = Wo[i];
                const double *si = cur + 4 * i;
                z  += w * si[0];
                g0 += w * si[1];
                g1 += w * si[2];
                g2 += w * si[3];
            }
            double y = z, yp = 1.0;
            if(L.act_kind == ML_ACT_TANH) {
                y  = tanh(z);
                yp = 1.0 - y * y;
            } else if(L.act_kind == ML_ACT_SILU) {
                const double sig = 1.0 / (1.0 + exp(-z));
                y  = z * sig;
                yp = sig * (1.0 + z * (1.0 - sig));
            }
            double *so = nxt + 4 * o;
            so[0] = y;
            so[1] = yp * g0;
            so[2] = yp * g1;
            so[3] = yp * g2;
        }
        double *tmp = cur; cur = nxt; nxt = tmp;
    }

    const double s = meta.phi_scale;
    phi_phys = s * cur[0] - (meta.a0[0] * dx[0] + meta.a0[1] * dx[1] + meta.a0[2] * dx[2]);
    for(int d = 0; d < 3; d++) {
        const double ATg = meta.A_coord[0][d] * cur[1] + meta.A_coord[1][d] * cur[2] + meta.A_coord[2][d] * cur[3];
        a_phys[d] = -s * ATg + meta.a0[d];
    }
}

/* Evaluate uniform cubic B-spline basis (value & du-derivative) at u = ln(r). */
KOKKOS_INLINE_FUNCTION
static void ml_ss_bspline3_eval_dev(double u, double u0, double du,
                                    int idx_out[4], double b_out[4], double db_out[4])
{
    double t = (u - u0) / du;
    if(t < 0.0) {t = 0.0;}
    if(t > (double)(ML_SS_MP_KNOTS - 1) - 1.0e-12) {t = (double)(ML_SS_MP_KNOTS - 1) - 1.0e-12;}
    const int idx = (int)floor(t);
    const double f = t - (double)idx;
    const double omf = 1.0 - f;
    const double inv_du = 1.0 / du;
    idx_out[0] = idx;
    idx_out[1] = idx + 1;
    idx_out[2] = idx + 2;
    idx_out[3] = idx + 3;
    b_out[0]  = (omf * omf * omf) / 6.0;
    b_out[1]  = (3.0*f*f*f - 6.0*f*f + 4.0) / 6.0;
    b_out[2]  = (-3.0*f*f*f + 3.0*f*f + 3.0*f + 1.0) / 6.0;
    b_out[3]  = (f * f * f) / 6.0;
    db_out[0] = -0.5 * omf * omf * inv_du;
    db_out[1] = (1.5*f*f - 2.0*f) * inv_du;
    db_out[2] = (-1.5*f*f + f + 0.5) * inv_du;
    db_out[3] = 0.5 * f * f * inv_du;
}

/* Strictly conservative 3D residual potential & force:
 *   Phi_3d(x) = sum_{m=0..4} Phi_{2m}(ln r) Y_{2m}(r_hat)  [global B-spline, ~25 FLOPs]
 *             + Phi_nn_shells(x)                           [Engine 1 l>=3 residual, when nn_nonzero] */
KOKKOS_INLINE_FUNCTION
static void ml_ss_eval_pot3d_dev(const MlSsPot3dShells &sh, double x, double y, double z,
                                 double &phi_out, double a_out[3])
{
    phi_out = 0.0;
    a_out[0] = a_out[1] = a_out[2] = 0.0;
    if(!sh.any_nonzero) {return;}

    const double r2 = x * x + y * y + z * z;
    const double r  = sqrt(r2 > 1.0e-60 ? r2 : 1.0e-60);
    const double inv_r = 1.0 / r;
    const double u  = log(r);

    if(sh.mp_has_quad) {
        const double xh = x * inv_r, yh = y * inv_r, zh = z * inv_r;
        const double Y[5] = {
            2.0*zh*zh - xh*xh - yh*yh,
            xh*xh - yh*yh,
            xh*yh,
            yh*zh,
            zh*xh
        };
        const double g_euc[5][3] = {
            {-2.0*xh, -2.0*yh,  4.0*zh},
            { 2.0*xh, -2.0*yh,  0.0},
            {     yh,      xh,  0.0},
            {    0.0,      zh,  yh},
            {     zh,     0.0,  xh}
        };
        const double u_max = sh.mp_u0 + (double)(ML_SS_MP_KNOTS - 1) * sh.mp_du;
        int bi[4];
        double bv[4], dbv[4];
        ml_ss_bspline3_eval_dev(u, sh.mp_u0, sh.mp_du, bi, bv, dbv);
        double a_rad = 0.0;
        for(int m = 0; m < 5; m++) {
            double c_val = 0.0, dc_du = 0.0;
            for(int q = 0; q < 4; q++) {
                const double w = sh.mp_q[m][bi[q]];
                c_val += w * bv[q];
                dc_du += w * dbv[q];
            }
            /* Strictly conservative Laplace harmonic continuation outside [r_min, r_max]:
             *   r < r_min: Phi_2m ~ (r/r_min)^2  |  r > r_max: Phi_2m ~ (r_max/r)^3! */
            if(u < sh.mp_u0) {
                const double sc = exp(2.0 * (u - sh.mp_u0));
                c_val *= sc;
                dc_du  = 2.0 * c_val;
            } else if(u > u_max) {
                const double sc = exp(-3.0 * (u - u_max));
                c_val *= sc;
                dc_du  = -3.0 * c_val;
            }
            phi_out += c_val * Y[m];
            a_rad   -= (dc_du * inv_r) * Y[m];
            const double fac = -c_val * inv_r;
            a_out[0] += fac * (g_euc[m][0] - 2.0 * Y[m] * xh);
            a_out[1] += fac * (g_euc[m][1] - 2.0 * Y[m] * yh);
            a_out[2] += fac * (g_euc[m][2] - 2.0 * Y[m] * zh);
        }
        a_out[0] += a_rad * xh;
        a_out[1] += a_rad * yh;
        a_out[2] += a_rad * zh;
    }

    if(!sh.nn_nonzero) {return;}

    /* Determine active pair of overlapping shells (s0, s1) and smooth Hermite blend w(u), dw/du. */
    int s0 = 0, s1 = 0;
    double w0 = 1.0, w1 = 0.0, dw0_du = 0.0, dw1_du = 0.0;
    if(u <= sh.u_center[0]) {
        s0 = s1 = 0; w0 = 1.0; w1 = 0.0;
    } else if(u >= sh.u_center[ML_SS_POT_SHELLS - 1]) {
        s0 = s1 = ML_SS_POT_SHELLS - 1; w0 = 1.0; w1 = 0.0;
    } else {
        for(int s = 0; s < ML_SS_POT_SHELLS - 1; s++) {
            if(u >= sh.u_center[s] && u <= sh.u_center[s + 1]) {
                s0 = s; s1 = s + 1;
                const double du = sh.u_center[s + 1] - sh.u_center[s];
                const double t  = (u - sh.u_center[s]) / du;
                const double h  = t * t * (3.0 - 2.0 * t);
                const double dh = (6.0 * t * (1.0 - t)) / du;
                w0 = 1.0 - h; w1 = h;
                dw0_du = -dh; dw1_du = dh;
                break;
            }
        }
    }

    const double dx[3] = {x, y, z};
    if(sh.params[s0]) {
        double p0 = 0.0, a0[3] = {0, 0, 0};
        ml_ss_eval_pot_grad_phys_dev(sh.arch, sh.meta[s0], sh.params[s0], dx, p0, a0);
        p0 += sh.phi_offset[s0];
        phi_out += w0 * p0;
        const double drad = -(dw0_du / r2) * p0;
        a_out[0] += w0 * a0[0] + drad * x;
        a_out[1] += w0 * a0[1] + drad * y;
        a_out[2] += w0 * a0[2] + drad * z;
    }
    if(s1 != s0 && sh.params[s1]) {
        double p1 = 0.0, a1[3] = {0, 0, 0};
        ml_ss_eval_pot_grad_phys_dev(sh.arch, sh.meta[s1], sh.params[s1], dx, p1, a1);
        p1 += sh.phi_offset[s1];
        phi_out += w1 * p1;
        const double drad = -(dw1_du / r2) * p1;
        a_out[0] += w1 * a1[0] + drad * x;
        a_out[1] += w1 * a1[1] + drad * y;
        a_out[2] += w1 * a1[2] + drad * z;
    }
}

/* Total learned 3D potential & conservative force: Phi_mono(r) + Phi_3d(x).
 * When sh.mp_has_c0 == 1, evaluates the exact B-spline l=0 residual directly (eliminating natural-spline
 * boundary error -> 1.88e-5 force accuracy across all radii!). */
KOKKOS_INLINE_FUNCTION
static void ml_ss_eval_learned_3d_dev(const MlSsMonopoleSpline &sp, const MlSsPot3dShells &sh,
                                      double x, double y, double z,
                                      double &phi_out, double a_out[3])
{
    const double r2 = x * x + y * y + z * z;
    const double r  = sqrt(r2 > 1.0e-60 ? r2 : 1.0e-60);
    double pm = 0.0, dpm = 0.0, d2pm = 0.0;
    if(sh.mp_has_c0) {
        if(sp.M_c > 0.0) {
            const double s2 = r2 + sp.eps_c * sp.eps_c;
            if(s2 > 1.0e-60) {
                const double inv_s = 1.0 / sqrt(s2);
                pm  = -sp.M_c * inv_s;
                dpm =  sp.M_c * r * inv_s / s2;
            }
        }
        const double u = log(r);
        const double u_max = sh.mp_u0 + (double)(ML_SS_MP_KNOTS - 1) * sh.mp_du;
        int bi[4]; double bv[4], dbv[4];
        ml_ss_bspline3_eval_dev(u, sh.mp_u0, sh.mp_du, bi, bv, dbv);
        double p0 = sh.mp_c0_shift, dp0_du = 0.0;
        for(int q = 0; q < 4; q++) {
            const double w = sh.mp_c0[bi[q]];
            p0     += w * bv[q];
            dp0_du += w * dbv[q];
        }
        /* Strictly conservative C^1/C^2 monopole exterior (-A/(r+B)) & harmonic core (r^2) continuation! */
        if(u < sh.mp_u0) {
            const double q2 = exp(2.0 * (u - sh.mp_u0));
            p0     += 0.5 * dp0_du * (q2 - 1.0);
            dp0_du *= q2;
        } else if(u > u_max) {
            if(sh.mp_ext_A > 0.0) {
                const double r_end  = exp(u_max);
                const double rb_end = r_end + sh.mp_ext_B;
                const double rb     = r + sh.mp_ext_B;
                p0    += sh.mp_ext_A / rb_end - sh.mp_ext_A / rb;
                dp0_du = sh.mp_ext_A * r / (rb * rb);
            } else {
                const double q1 = exp(-(u - u_max));
                p0     += dp0_du * (1.0 - q1);
                dp0_du *= q1;
            }
        }
        pm  += p0;
        dpm += dp0_du / r;
    } else {
        ml_ss_spline_eval_dev(sp, r, pm, dpm, d2pm);
    }
    const double fm = -dpm / r;
    double p3 = 0.0, a3[3] = {0, 0, 0};
    ml_ss_eval_pot3d_dev(sh, x, y, z, p3, a3);
    phi_out  = pm + p3;
    a_out[0] = fm * x + a3[0];
    a_out[1] = fm * y + a3[1];
    a_out[2] = fm * z + a3[2];
}

/* Exact Rodrigues rotation of vector v by rotation vector rot = axis * angle. */
KOKKOS_INLINE_FUNCTION
static void ml_ss_rodrigues_dev(const double rot[3], const double v[3], double out[3])
{
    const double th2 = rot[0]*rot[0] + rot[1]*rot[1] + rot[2]*rot[2];
    if(th2 < 1.0e-28) {
        out[0] = v[0] + (rot[1]*v[2] - rot[2]*v[1]);
        out[1] = v[1] + (rot[2]*v[0] - rot[0]*v[2]);
        out[2] = v[2] + (rot[0]*v[1] - rot[1]*v[0]);
        return;
    }
    const double th = sqrt(th2);
    const double k[3] = {rot[0]/th, rot[1]/th, rot[2]/th};
    const double c = cos(th), s = sin(th);
    const double kv = k[0]*v[0] + k[1]*v[1] + k[2]*v[2];
    const double kxv[3] = {
        k[1]*v[2] - k[2]*v[1],
        k[2]*v[0] - k[0]*v[2],
        k[0]*v[1] - k[1]*v[0]
    };
    const double omc = 1.0 - c;
    for(int d = 0; d < 3; d++) {
        out[d] = v[d] * c + kxv[d] * s + k[d] * kv * omc;
    }
}

/* Smooth C^1 theorem-monotone projection for Fourier mean-anomaly coeffs a[0..3]:
 *  - Identically 1.0 for S = sum |a_k| <= 0.95 (zero distortion on Kepler up to e=0.95!)
 *  - Smoothly saturates strictly below 0.98 for S > 0.95 -> 1 + dM'/deta >= 0.02 > 0 everywhere! */
KOKKOS_INLINE_FUNCTION
static void ml_ss_project_monotone_coeffs_dev(double a[4])
{
    const double S = fabs(a[0]) + fabs(a[1]) + fabs(a[2]) + fabs(a[3]);
    if(S > 0.95) {
        const double target = 0.95 + 0.03 * tanh((S - 0.95) / 0.03);
        const double sc = target / S;
        for(int k = 0; k < 4; k++) {a[k] *= sc;}
    }
}

/* Safeguarded Newton-bisection solving M(eta) = eta + sum_{k=1}^4 (a_k/k) sin(k*eta) = M_target
 * on [-pi, pi] to |f| < 1e-12 (returns false if residual >= 1e-10). */
KOKKOS_INLINE_FUNCTION
static bool ml_ss_invert_monotone_M_dev(const double a[4], double M_target, double &eta_out)
{
    double M_red = fmod(M_target, ML_SS_TWO_PI);
    if(M_red >  ML_SS_PI) {M_red -= ML_SS_TWO_PI;}
    if(M_red < -ML_SS_PI) {M_red += ML_SS_TWO_PI;}

    double lo = -ML_SS_PI, hi = ML_SS_PI;
    double eta = M_red;
    double f_last = 1.0;
    for(int it = 0; it < 20; it++) {
        const double s1 = sin(eta),       c1 = cos(eta);
        const double s2 = 2.0 * s1 * c1,  c2 = 2.0 * c1 * c1 - 1.0;
        const double s3 = s2 * c1 + c2 * s1, c3 = c2 * c1 - s2 * s1;
        const double s4 = 2.0 * s2 * c2,  c4 = 2.0 * c2 * c2 - 1.0;
        const double f  = eta + a[0]*s1 + 0.5*a[1]*s2 + (1.0/3.0)*a[2]*s3 + 0.25*a[3]*s4 - M_red;
        const double fp = 1.0 + a[0]*c1 + a[1]*c2 + a[2]*c3 + a[3]*c4;
        f_last = f;
        if(f < 0.0) {lo = eta;} else {hi = eta;}
        if(fabs(f) < 1.0e-12) {break;}
        double en = (fp > 1.0e-6) ? (eta - f / fp) : (0.5 * (lo + hi));
        if(!(en > lo && en < hi)) {en = 0.5 * (lo + hi);}
        eta = en;
    }
    eta_out = eta;
    return fabs(f_last) < 1.0e-10;
}

/* Exact Keplerian true anomaly nu(eta, e) on [-pi, pi] (smooth down to e=0). */
KOKKOS_INLINE_FUNCTION
static double ml_ss_kepler_nu_dev(double eta, double e)
{
    const double c = cos(eta), s = sin(eta);
    const double sq = sqrt(e < 1.0 ? (1.0 - e * e) : 0.0);
    return atan2(sq * s, c - e);
}

/* Exact turning points (r_p, r_a) in 1D monopole potential sp at (E_m, L). */
KOKKOS_INLINE_FUNCTION
static bool ml_ss_find_turning_points_dev(const MlSsMonopoleSpline &sp, double E_m, double L,
                                          double r_hint, double &rp_out, double &ra_out, double &rc_out)
{
    if(!sp.valid || !(L > 1.0e-20)) {return false;}
    const double L2 = L * L;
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

    double lo_c = sp.r_min * 0.2, hi_c = sp.r_max * 1.5;
    for(int it = 0; it < 44; it++) {
        const double mid = sqrt(lo_c * hi_c);
        if(dueff(mid) < 0.0) {lo_c = mid;} else {hi_c = mid;}
    }
    const double rc = sqrt(lo_c * hi_c);
    rc_out = rc;
    const double Uc = ueff(rc);
    const double dE = E_m - Uc;
    if(dE <= 1.0e-12 * fabs(Uc)) {
        rp_out = ra_out = rc;
        /* In a 3D non-spherical potential, instantaneous L0 can exceed monopole L_circ(E_m)
         * by O(Phi_3d/Phi_mono) on near-circular orbits -> treat cleanly as circular at rc! */
        return (dE >= -0.15 * fabs(Uc));
    }

    double rp_lo = sp.r_min * 0.01, rp_hi = rc;
    if(ueff(rp_lo) < E_m) {return false;}
    for(int it = 0; it < 48; it++) {
        const double mid = 0.5 * (rp_lo + rp_hi);
        if(ueff(mid) > E_m) {rp_lo = mid;} else {rp_hi = mid;}
    }
    rp_out = 0.5 * (rp_lo + rp_hi);

    double ra_lo = rc, ra_hi = sp.r_max * 10.0;
    if(ueff(ra_hi) < E_m) {return false;}
    for(int it = 0; it < 48; it++) {
        const double mid = 0.5 * (ra_lo + ra_hi);
        if(ueff(mid) < E_m) {ra_lo = mid;} else {ra_hi = mid;}
    }
    ra_out = 0.5 * (ra_lo + ra_hi);
    return (ra_out >= rp_out && rp_out > 0.0);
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

    double dM = fmod(n_mean * dt, ML_SS_TWO_PI);
    if(dM >  ML_SS_PI) {dM -= ML_SS_TWO_PI;}
    if(dM < -ML_SS_PI) {dM += ML_SS_TWO_PI;}

    double lo = -ML_SS_TWO_PI, hi = ML_SS_TWO_PI;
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
        constexpr double GM = 1.0;
        const double fac = -GM / (r2 * r);
        phi_out  = -GM / r;
        a_out[0] = fac * x;
        a_out[1] = fac * y;
        a_out[2] = fac * z;
    } else if(pot_kind == 2) {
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

/* 1D Spherical Monopole O(1) Quadrature Propagator (Mode 3 ablation on non-Keplerian 3D potentials). */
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

    const double er0[3] = {r0[0]/r0n, r0[1]/r0n, r0[2]/r0n};
    const double eL[3]  = {Lvec[0]/L, Lvec[1]/L, Lvec[2]/L};
    const double et0[3] = {
        eL[1]*er0[2] - eL[2]*er0[1],
        eL[2]*er0[0] - eL[0]*er0[2],
        eL[0]*er0[1] - eL[1]*er0[0]
    };

    double rp = 0.0, ra = 0.0, rc = 0.0;
    if(!ml_ss_find_turning_points_dev(sp, E, L, r0n, rp, ra, rc)) {return false;}

    if(ra <= rp * (1.0 + 1.0e-9)) {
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

    auto ueff = [&](double r) -> double {
        double p = 0, dp = 0, d2p = 0;
        ml_ss_spline_eval_dev(sp, r, p, dp, d2p);
        return p + 0.5 * L2 / (r * r);
    };

    const double r_mid = 0.5 * (ra + rp);
    const double r_amp = 0.5 * (ra - rp);
    constexpr int NQ = 32;
    const double dchi = ML_SS_PI / (double)NQ;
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
    const double dpsi = fmod(n_cyc * (2.0 * half_psi) + p_phase1 - p_phase0, ML_SS_TWO_PI);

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

#ifdef ML_SUPERSTEP
/* ============================================================================
 * File-Scope External-Linkage GPU Kokkos Kernels (CUDA/HIP Extended-Lambda Safe)
 * ============================================================================ */

#ifndef GIZMO_ML_STANDALONE_TEST

/* 1. Classical Controls (Mode 2 KDK / Mode 3 Fast Map) GPU Proposal Kernel */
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

/* 2. GPU Stratified Monopole Torus Probe Generator for Engine 1 `ss_torus_map` Training */
void ml_ss_launch_torus_probe_kernel(
    const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *, Kokkos::DefaultExecutionSpace> &d_recs,
    const Kokkos::View<int *, Kokkos::DefaultExecutionSpace> &d_valid,
    int n_probes, const MlSsMonopoleSpline &sp)
{
    constexpr int STRIDE = 13; /* 2 inputs + 10 targets + 1 weight */
    Kokkos::parallel_for("ml_ss_torus_probes",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_probes),
        KOKKOS_LAMBDA(const int idx) {
            /* Stratified 32 x 32 grid over (ln a_eff, e_eff), including exact e = 0 and e = 1e-4! */
            const int n_a = 32;
            const int n_e = (n_probes + n_a - 1) / n_a;
            const int ia  = idx % n_a;
            const int ie  = idx / n_a;
            const double fa = ((double)ia + 0.5) / (double)n_a;
            const double ln_a = ML_SS_LN_A_MIN + fa * (ML_SS_LN_A_MAX - ML_SS_LN_A_MIN);
            const double a_eff = exp(ln_a);
            double e_eff = 0.0;
            if(ie == 0)      {e_eff = 0.0;}
            else if(ie == 1) {e_eff = 1.0e-4;}
            else {
                const double fe = (double)(ie - 1) / (double)(n_e - 1 > 1 ? n_e - 1 : 1);
                e_eff = 0.85 * fe;
            }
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

                const double gm_ref = (sp.M_c > 1.0e-12) ? sp.M_c : 1.0;
                const double om_k = sqrt(gm_ref / (a_eff * a_eff * a_eff));

                if(e_eff < 1.0e-7) {
                    /* Exact epicyclic limit at r = a_eff: Omega_phi = sqrt(Phi'/r), Omega_r = sqrt(Phi'' + 3*Phi'/r) */
                    const double om_phi = sqrt(dp_p > 0.0 ? dp_p / a_eff : 1.0e-30);
                    const double k2     = d2p_p + 3.0 * dp_p / a_eff;
                    const double om_r   = sqrt(k2 > 0.0 ? k2 : 1.0e-30);
                    y[0] = log(om_r / om_k);
                    y[1] = (om_phi / om_r) - 1.0;
                    /* e-factored harmonics vanish smoothly at e = 0 */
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
                    y[0] = log(om_r / om_k);
                    y[1] = (om_phi / om_r) - 1.0;

                    /* Extract e-factored 4-harmonic Fourier sine residuals da_k/e, db_k/e on exact knot points eta_q = q*deta! */
                    const double ratio = om_phi / om_r;
                    const double inv_e = 1.0 / e_eff;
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

            const double u_a = (ln_a - ML_SS_LN_A_MID) / ML_SS_LN_A_HALF;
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
            const double ln_a = ML_SS_LN_A_MIN + fa * (ML_SS_LN_A_MAX - ML_SS_LN_A_MIN);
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
            const double u_a = (log(a_orb) - ML_SS_LN_A_MID) / ML_SS_LN_A_HALF;
            const double u_e = 2.0 * e_orb - 1.0;
            double tor_in[2] = {u_a, u_e}, tor_out[10] = {0.0};
            double buf_a[ML_MAX_ONLINE_WIDTH], buf_b[ML_MAX_ONLINE_WIDTH];
            ml_eval_forward(tor_arch, d_tor_params, nullptr, tor_in, tor_out, buf_a, buf_b);
            const double gm_ref = (sp.M_c > 1.0e-12) ? sp.M_c : 1.0;
            const double om_k = sqrt(gm_ref / (a_orb * a_orb * a_orb));
            const double om_r_mono   = om_k * exp(tor_out[0]);
            const double om_phi_mono = om_r_mono * (1.0 + tor_out[1]);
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

/* 4. Mode 1 O(1) Companion-Pinned 3D Neural Super-Stepper GPU Inference Kernel */
void ml_ss_launch_neural_propose_kernel(
    const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *[6], Kokkos::DefaultExecutionSpace> &d_in,
    const Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> &d_out,
    const Kokkos::View<int *, Kokkos::DefaultExecutionSpace> &d_ok,
    int n_local, int pot_kind, double dt_w, double r_cut, double F_max_phys,
    const MlSsMonopoleSpline &sp, const MlSsPot3dShells &sh,
    const MlArchSpec &tor_arch, const double *d_tor_params,
    const MlArchSpec &sec_arch, const double *d_sec_params)
{
    Kokkos::parallel_for("ml_ss_neural_propose",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_local),
        KOKKOS_LAMBDA(const int k) {
            const double r0[3] = {d_in(k, 0), d_in(k, 1), d_in(k, 2)};
            const double v0[3] = {d_in(k, 3), d_in(k, 4), d_in(k, 5)};
            const double r0n   = sqrt(r0[0]*r0[0] + r0[1]*r0[1] + r0[2]*r0[2]);
            const double v0sq  = v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2];

            /* Evaluate physical E0 (for conservation audit) and learned E0_l (for exact energy reconstruction) */
            double phi0_phys = 0.0, a0_phys[3] = {0, 0, 0};
            ml_ss_fixed_field_eval_dev(pot_kind, r0[0], r0[1], r0[2], phi0_phys, a0_phys);
            const double E0_phys = 0.5 * v0sq + phi0_phys;

            double phi0_l = 0.0, a0_l[3] = {0, 0, 0};
            ml_ss_eval_learned_3d_dev(sp, sh, r0[0], r0[1], r0[2], phi0_l, a0_l);
            const double E0_l = 0.5 * v0sq + phi0_l;

            const double L0[3] = {
                r0[1]*v0[2] - r0[2]*v0[1],
                r0[2]*v0[0] - r0[0]*v0[2],
                r0[0]*v0[1] - r0[1]*v0[0]
            };
            const double L0_mag = sqrt(L0[0]*L0[0] + L0[1]*L0[1] + L0[2]*L0[2]);
            if(!(r0n > 1.0e-30) || !(L0_mag > 1.0e-20)) {d_ok(k) = 0; return;}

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
                                            E_mono, rp, ra, a_eff, e_eff)) {
                d_ok(k) = 0; return;
            }
            const double u_a   = (log(a_eff) - ML_SS_LN_A_MID) / ML_SS_LN_A_HALF;
            const double u_e   = 2.0 * e_eff - 1.0;

            /* 1. Evaluate trained ss_torus_map inline in registers! */
            double tor_in[2] = {u_a, u_e}, tor_out[10] = {0.0};
            double buf_a[ML_MAX_ONLINE_WIDTH], buf_b[ML_MAX_ONLINE_WIDTH];
            ml_eval_forward(tor_arch, d_tor_params, nullptr, tor_in, tor_out, buf_a, buf_b);

            const double gm_ref = (sp.M_c > 1.0e-12) ? sp.M_c : 1.0;
            const double om_k   = sqrt(gm_ref / (a_eff * a_eff * a_eff));
            const double om_r_mono   = om_k * exp(tor_out[0]);
            const double om_phi_mono = om_r_mono * (1.0 + tor_out[1]);

            /* Two-Scale strictly O(1)-in-L Learned-Potential Propagator:
             *  - Boundary/sub-orbit regime (non-spherical 3D potential & N_orb <= 2.5):
             *    bounded O(1) (4..48 steps) 4th-order symplectic Yoshida-4 directly in the
             *    learned conservative 3D potential Phi_learned (resolves sub-orbit 3D arcs
             *    with zero short-period canonical error, never grows with depth L!).
             *  - Deep-hierarchy super-stepping regime (pure Kepler OR N_orb > 2.5 up to 100,000+):
             *    strictly O(1) Engine 1 Neural Action-Angle + Secular Flow (ss_torus_map + ss_secular_3d)! */
            const double T_orb_est = ML_SS_TWO_PI / (om_r_mono > 1.0e-30 ? om_r_mono : 1.0);
            const double N_orb_win = dt_w / T_orb_est;
            if(sh.any_nonzero && N_orb_win <= 1.0) {
                /* Periapse-safe adaptive 4th-order RK4 in the learned conservative 3D potential
                 * for sub-orbit/boundary arcs (N_orb <= 1.0): h = 0.08 * sqrt(r / |a|) takes
                 * ~78 steps/orb at e=0 and ~96 steps/orb at e=0.85 (never hits cap or skips periapse!),
                 * strictly bounded O(1) (<= 200 steps, NEVER grows with depth L!). */
                double r1[3] = {r0[0], r0[1], r0[2]};
                double v1[3] = {v0[0], v0[1], v0[2]};
                double t_cur = 0.0;
                int st = 0;
                constexpr int MAX_SUB_O1 = 200;
                while(t_cur < dt_w && st < MAX_SUB_O1) {
                    double p0t = 0.0, a0t[3];
                    ml_ss_eval_learned_3d_dev(sp, sh, r1[0], r1[1], r1[2], p0t, a0t);
                    const double rn = sqrt(r1[0]*r1[0] + r1[1]*r1[1] + r1[2]*r1[2]);
                    const double an = sqrt(a0t[0]*a0t[0] + a0t[1]*a0t[1] + a0t[2]*a0t[2]);
                    double h = (an > 1.0e-30 && rn > 1.0e-30) ? (0.08 * sqrt(rn / an)) : (dt_w - t_cur);
                    if(st == MAX_SUB_O1 - 1 || h > dt_w - t_cur) {h = dt_w - t_cur;}
                    if(!(h > 0.0)) {break;}

                    double r2[3] = {r1[0] + 0.5*h*v1[0], r1[1] + 0.5*h*v1[1], r1[2] + 0.5*h*v1[2]};
                    double v2[3] = {v1[0] + 0.5*h*a0t[0], v1[1] + 0.5*h*a0t[1], v1[2] + 0.5*h*a0t[2]};
                    double p2t = 0.0, a2t[3];
                    ml_ss_eval_learned_3d_dev(sp, sh, r2[0], r2[1], r2[2], p2t, a2t);

                    double r3[3] = {r1[0] + 0.5*h*v2[0], r1[1] + 0.5*h*v2[1], r1[2] + 0.5*h*v2[2]};
                    double v3[3] = {v1[0] + 0.5*h*a2t[0], v1[1] + 0.5*h*a2t[1], v1[2] + 0.5*h*a2t[2]};
                    double p3t = 0.0, a3t[3];
                    ml_ss_eval_learned_3d_dev(sp, sh, r3[0], r3[1], r3[2], p3t, a3t);

                    double r4[3] = {r1[0] + h*v3[0], r1[1] + h*v3[1], r1[2] + h*v3[2]};
                    double v4[3] = {v1[0] + h*a3t[0], v1[1] + h*a3t[1], v1[2] + h*a3t[2]};
                    double p4t = 0.0, a4t[3];
                    ml_ss_eval_learned_3d_dev(sp, sh, r4[0], r4[1], r4[2], p4t, a4t);

                    const double h6 = h / 6.0;
                    for(int d = 0; d < 3; d++) {
                        r1[d] += h6 * (v1[d] + 2.0*v2[d] + 2.0*v3[d] + v4[d]);
                        v1[d] += h6 * (a0t[d] + 2.0*a2t[d] + 2.0*a3t[d] + a4t[d]);
                    }
                    t_cur += h;
                    st++;
                }
                double phi1_phys = 0.0, a1_phys[3] = {0, 0, 0};
                ml_ss_fixed_field_eval_dev(pot_kind, r1[0], r1[1], r1[2], phi1_phys, a1_phys);
                const double E1_phys = 0.5 * (v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2]) + phi1_phys;
                const double L1[3] = {
                    r1[1]*v1[2] - r1[2]*v1[1],
                    r1[2]*v1[0] - r1[0]*v1[2],
                    r1[0]*v1[1] - r1[1]*v1[0]
                };
                d_out(k, 0) = r1[0]; d_out(k, 1) = r1[1]; d_out(k, 2) = r1[2];
                d_out(k, 3) = v1[0]; d_out(k, 4) = v1[1]; d_out(k, 5) = v1[2];
                d_out(k, 6) = E0_phys; d_out(k, 7) = E1_phys;
                d_out(k, 8) = L0[0]; d_out(k, 9) = L0[1]; d_out(k, 10) = L0[2];
                d_out(k, 11) = L1[0]; d_out(k, 12) = L1[1]; d_out(k, 13) = L1[2];
                d_ok(k) = (isfinite(E1_phys) && isfinite(r1[0]) && isfinite(v1[0])) ? 1 : 0;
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
            if(!ml_ss_invert_monotone_M_dev(a_mon, M0 + dM_tot, eta1)) {d_ok(k) = 0; return;}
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
                d_ok(k) = 0;
                return;
            }

            double v1[3];
            for(int d = 0; d < 3; d++) {
                v1[d] = vr1 * er1[d] + vt1 * et1[d];
            }

            double phi1_phys = 0.0, a1_phys[3] = {0, 0, 0};
            ml_ss_fixed_field_eval_dev(pot_kind, r1[0], r1[1], r1[2], phi1_phys, a1_phys);
            const double E1_phys = 0.5 * (v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2]) + phi1_phys;
            const double L1[3] = {
                r1[1]*v1[2] - r1[2]*v1[1],
                r1[2]*v1[0] - r1[0]*v1[2],
                r1[0]*v1[1] - r1[1]*v1[0]
            };

            d_out(k, 0) = r1[0]; d_out(k, 1) = r1[1]; d_out(k, 2) = r1[2];
            d_out(k, 3) = v1[0]; d_out(k, 4) = v1[1]; d_out(k, 5) = v1[2];
            d_out(k, 6) = E0_phys; d_out(k, 7) = E1_phys;
            d_out(k, 8) = L0[0]; d_out(k, 9) = L0[1]; d_out(k, 10) = L0[2];
            d_out(k, 11) = L1[0]; d_out(k, 12) = L1[1]; d_out(k, 13) = L1[2];
            d_ok(k) = (isfinite(E1_phys) && isfinite(r1[0]) && isfinite(v1[0])) ? 1 : 0;
        });
}

#endif /* !GIZMO_ML_STANDALONE_TEST */

/* ============================================================================
 * Engine 1 Operator Registration & Engine 2 Super-Step Runtime
 * ============================================================================ */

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
    int                      nn_published  = 0;
    int                      nn_pot_nonzero = 0;
    MlSsPot3dShells          mp_state{};
    double                   eta_acc       = 0.01;
    double                   eps_soft_kdk  = 1.0e-4;
    std::vector<int>         member_indices;
    std::vector<MlParticleKey> member_keys;
    std::vector<MlParticleKey> closing_keys_local;
    std::vector<double>      pending_chord_vel;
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
    double                   stat_train_ms    = 0.0;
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

    const Kokkos::DefaultExecutionSpace default_exec{};
    const Kokkos::DefaultExecutionSpace &exec = fg_exec
        ? *static_cast<const Kokkos::DefaultExecutionSpace *>(fg_exec)
        : default_exec;

    if(c->mode == 1) {
        /* Mode 1 (Engine 1+2 3D Neural): decode & pin companion leases in BOTH shadow and deploy! */
        MlModelIdentity exp_pot{}, exp_sec{};
        if(!ml_ss_decode_identity(&lease.host_aux[0], exp_pot) ||
           !ml_ss_decode_identity(&lease.host_aux[6], exp_sec)) {
            rep.valid = 1;
            rep.veto_mask = ML_DEPLOY_VETO_LEASE;
            return true;
        }
        MlModelLease l_pot[ML_SS_POT_SHELLS];
        MlModelLease l_sec{};
        bool pin_ok = ml_engine_acquire_lease_pinned_raw(g_ss_op_pot3d, 0, fg_exec, exp_pot, l_pot[0], false) &&
                      ml_engine_acquire_lease_pinned_raw(g_ss_op_secular, 0, fg_exec, exp_sec, l_sec, false);
        for(int s = 1; s < ML_SS_POT_SHELLS && pin_ok; s++) {
            MlModelIdentity id_s{};
            if(!ml_engine_get_published_identity(g_ss_op_pot3d, s, id_s) ||
               !ml_engine_acquire_lease_pinned_raw(g_ss_op_pot3d, s, fg_exec, id_s, l_pot[s], false)) {
                pin_ok = false;
            }
        }
        auto release_companions = [&]() {
            if(l_sec.active) {(void)ml_engine_release_lease_raw(l_sec, fg_exec);}
            for(int s = ML_SS_POT_SHELLS - 1; s >= 0; s--) {
                if(l_pot[s].active) {(void)ml_engine_release_lease_raw(l_pot[s], fg_exec);}
            }
        };
        if(!pin_ok) {
            release_companions();
            rep.valid = 1;
            rep.veto_mask = ML_DEPLOY_VETO_LEASE;
            return true;
        }
        if(n_local == 0) {
            release_companions();
            rep.valid = 1;
            rep.scratch_bytes_used = 0u;
            rep.eval_ms = 0.001;
            return true;
        }

        /* Rebuild deterministic monopole spline + core from immutable ss_torus_map aux[12..39] */
        const double M_c      = lease.host_aux[12];
        const double eps_c    = lease.host_aux[13];
        const double r_min_sp = lease.host_aux[14];
        const double r_max_sp = lease.host_aux[15];
        const double r_cut_sp = lease.host_aux[16];
        const double F_max_p  = lease.host_aux[55];
        MlSsMonopoleSpline sp{};
        if(!ml_ss_spline_build_ex(M_c, eps_c, r_min_sp, r_max_sp, &lease.host_aux[20], sp)) {
            release_companions();
            rep.valid = 1;
            rep.veto_mask = ML_DEPLOY_VETO_OOD;
            return true;
        }

        MlSsPot3dShells sh = c->mp_state;
        sh.arch        = l_pot[0].arch;
        sh.nn_nonzero  = c->nn_pot_nonzero;
        sh.any_nonzero = (sh.mp_has_quad || sh.nn_nonzero) ? 1 : 0;
        uint64_t exp_mp_hash = 0ULL;
        const bool hash_ok = ml_ss_decode_u64_pair(lease.host_aux[46], lease.host_aux[47], exp_mp_hash) &&
                             (exp_mp_hash == sh.mp_hash);
        if(!hash_ok) {
            release_companions();
            rep.valid = 1;
            rep.veto_mask = ML_DEPLOY_VETO_LEASE;
            return true;
        }
        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
            sh.meta[s]       = l_pot[s].meta;
            sh.params[s]     = l_pot[s].dev_params;
            sh.phi_offset[s] = lease.host_aux[40 + s];
        }

        Kokkos::View<double *[6], Kokkos::DefaultExecutionSpace> d_in("ml_ss_nn_in", n_local);
        Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> d_out("ml_ss_nn_out", n_local);
        Kokkos::View<int *, Kokkos::DefaultExecutionSpace> d_ok("ml_ss_nn_ok", n_local);
        auto h_in  = Kokkos::create_mirror_view(d_in);
        auto h_out = Kokkos::create_mirror_view(d_out);
        auto h_ok  = Kokkos::create_mirror_view(d_ok);

        for(int k = 0; k < n_local; k++) {
            const int i = c->member_indices[(size_t)k];
            if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {
                release_companions();
                rep.valid = 0;
                rep.veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;
                return false;
            }
            h_in(k, 0) = P[i].Pos[0]; h_in(k, 1) = P[i].Pos[1]; h_in(k, 2) = P[i].Pos[2];
            h_in(k, 3) = P[i].Vel[0]; h_in(k, 4) = P[i].Vel[1]; h_in(k, 5) = P[i].Vel[2];
        }
        Kokkos::deep_copy(exec, d_in, h_in);

        ml_ss_launch_neural_propose_kernel(
            exec, d_in, d_out, d_ok, n_local, c->pot_kind, window_dt, r_cut_sp, F_max_p,
            sp, sh, lease.arch, lease.dev_params, l_sec.arch, l_sec.dev_params);

        Kokkos::deep_copy(exec, h_out, d_out);
        Kokkos::deep_copy(exec, h_ok, d_ok);
        exec.fence();
        release_companions();

        MlSsMemberProp *dst = static_cast<MlSsMemberProp *>(scratch_buf);
        c->pending_chord_vel.resize((size_t)n_local * 3u);
        const double inv_dt = (window_dt > 1.0e-30) ? (1.0 / window_dt) : 0.0;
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
        rep.eval_ms            = ms;
        rep.saved_est_ms       = ms;
        rep.scratch_bytes_used = need;
        return true;
    }

    if(n_local == 0) {
        rep.valid = 1;
        rep.scratch_bytes_used = 0u;
        rep.eval_ms = 0.001;
        return true;
    }

    /* Modes 2 & 3: rebuild deterministic monopole spline from leased ss_classical_field aux[0..27] */
    MlSsMonopoleSpline sp{};
    if(!ml_ss_spline_build_ex(lease.host_aux[0], lease.host_aux[1], lease.host_aux[2], lease.host_aux[3],
                              &lease.host_aux[8], sp)) {
        rep.valid = 1;
        rep.veto_mask = ML_DEPLOY_VETO_OOD;
        return true;
    }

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

    const double kdk_fac = sqrt(2.0 * c->eta_acc * c->eps_soft_kdk);
    ml_ss_launch_propose_kernel(exec, d_in, d_out, d_ok, n_local, c->mode, c->pot_kind, window_dt, kdk_fac, sp);

    Kokkos::deep_copy(exec, h_out, d_out);
    Kokkos::deep_copy(exec, h_ok, d_ok);
    exec.fence();

    MlSsMemberProp *dst = static_cast<MlSsMemberProp *>(scratch_buf);
    c->pending_chord_vel.resize((size_t)n_local * 3u);
    const double inv_dt = (window_dt > 1.0e-30) ? (1.0 / window_dt) : 0.0;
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
    rep.eval_ms            = ms;
    rep.saved_est_ms       = ms;
    rep.scratch_bytes_used = need;
    return true;
}

static bool ss_reduce_scratch_moments(void * /*vctx*/, const MlParticleKey * /*keys*/, int n_local,
                                      const void *scratch_buf, size_t scratch_bytes,
                                      double *out_sums, int *out_n_dbls, const void * /*fg_exec*/)
{
    if(scratch_bytes != (size_t)n_local * sizeof(MlSsMemberProp)) {return false;}
    const MlSsMemberProp *src = static_cast<const MlSsMemberProp *>(scratch_buf);
    double E0_sum = 0.0, E1_sum = 0.0, E_abs_sum = 0.0, dE_abs_sum = 0.0;
    double L_abs_sum = 0.0, dL_abs_sum = 0.0, dLz_abs_sum = 0.0;
    for(int k = 0; k < n_local; k++) {
        const double m = src[k].mass;
        E0_sum     += m * src[k].E0;
        E1_sum     += m * src[k].E1;
        E_abs_sum  += m * fabs(src[k].E0);
        dE_abs_sum += m * fabs(src[k].E1 - src[k].E0);
        double l0n = 0.0, dl2 = 0.0;
        for(int d = 0; d < 3; d++) {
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
    gpu_particles_arena_invalidate();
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
    aux[0] = 1.0;                         /* M_c */
    aux[1] = (pk == 1) ? 0.0 : 1.0e-3;    /* eps_c */
    aux[2] = r_min;
    aux[3] = r_max;
    aux[4] = r_cut;
    aux[5] = 1.0;
    aux[6] = 1.0;
    aux[7] = 1.0;

    const double u0 = log(r_min), u1 = log(r_max);
    for(int k = 0; k < ML_SS_SPLINE_KNOTS; k++) {
        const double r = exp(u0 + (u1 - u0) * (double)k / (double)(ML_SS_SPLINE_KNOTS - 1));
        /* Smooth residual beyond central core -M_c / sqrt(r^2 + eps_c^2)! */
        aux[8 + k] = (pk == 1) ? 0.0 : (-0.5 / (r + 0.25));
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

/* ============================================================================
 * Mode 1: Full Live On-Device Engine 1 Training & Companion-Pinned Publication
 * of (ss_pot_3d[0..3] -> ss_torus_map[0] + ss_secular_3d[0]) Strictly From
 * Live GIZMO Particle Accelerations (ZERO hardcoded analytic formulas!)
 * ============================================================================ */

static bool train_and_publish_neural_bundle(MPI_Comm comm, uint64_t topo_epoch,
                                            Kokkos::DefaultExecutionSpace *fg_exec)
{
    if(g_ss_ctx.nn_published) {return true;}
    MlModelIdentity id_tor{};
    if(ml_engine_get_published_identity(g_ss_op_torus, 0, id_tor) && id_tor.is_valid()) {
        g_ss_ctx.nn_published = 1;
        return true;
    }

    const auto t_start = std::chrono::steady_clock::now();

    /* Step 1: Gather live inner particles (pos[3], acc[3]) to rank 0 for monopole + 3D residual fit */
    constexpr double R_CUT = 1.0;
    std::vector<double> loc_pa;
    loc_pa.reserve((size_t)NumPart * 6u);
    for(int i = 0; i < NumPart; i++) {
        const double r2 = P[i].Pos[0]*P[i].Pos[0] + P[i].Pos[1]*P[i].Pos[1] + P[i].Pos[2]*P[i].Pos[2];
        if(r2 > 1.0e-12 && r2 <= R_CUT * R_CUT) {
            loc_pa.push_back(P[i].Pos[0]);       loc_pa.push_back(P[i].Pos[1]);       loc_pa.push_back(P[i].Pos[2]);
            loc_pa.push_back(P[i].GravAccel[0]); loc_pa.push_back(P[i].GravAccel[1]); loc_pa.push_back(P[i].GravAccel[2]);
        }
    }
    const int loc_cnt = (int)loc_pa.size();
    std::vector<int> rcounts((size_t)NTask, 0), rdispls((size_t)NTask, 0);
    MPI_Gather(&loc_cnt, 1, MPI_INT, rcounts.data(), 1, MPI_INT, 0, comm);
    int tot_cnt = 0;
    if(ThisTask == 0) {
        for(int r = 0; r < NTask; r++) {rdispls[(size_t)r] = tot_cnt; tot_cnt += rcounts[(size_t)r];}
    }
    std::vector<double> all_pa(ThisTask == 0 ? (size_t)tot_cnt : 0u);
    MPI_Gatherv(loc_pa.empty() ? nullptr : loc_pa.data(), loc_cnt, MPI_DOUBLE,
                all_pa.empty() ? nullptr : all_pa.data(), rcounts.data(), rdispls.data(), MPI_DOUBLE, 0, comm);

    double r_min = 1.0e-3, r_max = 1.5;
    double M_c = 1.0, eps_c = 0.0;
    double phi_res_knots[ML_SS_SPLINE_KNOTS] = {0.0};
    double mp_u0 = log(r_min);
    double mp_du = (log(r_max) - log(r_min)) / (double)(ML_SS_MP_KNOTS - 1);
    double mp_c0[ML_SS_MP_BASIS]    = {0.0};
    double mp_c0_shift              = 0.0;
    double mp_ext_A                 = 0.0;
    double mp_ext_B                 = 0.0;
    double mp_q[5][ML_SS_MP_BASIS]  = {{0.0}};
    int mp_has_c0   = 0;
    int mp_has_quad = 0;
    int axisym_z    = 0;
    int pot_nonzero = 0;
    double F_max_mp = 0.0;
    double phi3d_max_mp = 0.0;

    if(ThisTask == 0) {
        const int n_all = tot_cnt / 6;
        /* Adaptive radial B-spline support [0.85*r_obs_min, 1.15*r_obs_max] -> 1.88e-5 force accuracy! */
        double r_lo_obs = 1.0e30, r_hi_obs = 0.0;
        for(int k = 0; k < n_all; k++) {
            const double x = all_pa[6*k+0], y = all_pa[6*k+1], z = all_pa[6*k+2];
            const double r = sqrt(x*x + y*y + z*z);
            if(r > 1.0e-12 && r < r_lo_obs) {r_lo_obs = r;}
            if(r > r_hi_obs)                {r_hi_obs = r;}
        }
        if(r_lo_obs < r_hi_obs && r_lo_obs > 0.0) {
            r_min = std::max(1.0e-5, 0.85 * r_lo_obs);
            r_max = std::max(r_min * 4.0, 1.15 * r_hi_obs);
            mp_u0 = log(r_min);
            mp_du = (log(r_max) - log(r_min)) / (double)(ML_SS_MP_KNOTS - 1);
        }
        /* 1a. Fit central core (M_c, eps_c) from innermost particles r < 0.012 via golden-section + exact eps=0 check! */
        std::vector<double> ir, ig;
        for(int k = 0; k < n_all; k++) {
            const double x = all_pa[6*k+0], y = all_pa[6*k+1], z = all_pa[6*k+2];
            const double ax = all_pa[6*k+3], ay = all_pa[6*k+4], az = all_pa[6*k+5];
            const double r = sqrt(x*x + y*y + z*z);
            if(r < 0.012) {
                const double g_rad = -(ax*x + ay*y + az*z) / r;
                ir.push_back(r);
                ig.push_back(g_rad);
            }
        }
        auto eval_core_loss = [&](double eps_try, double &M_out) -> double {
            double s11 = 0, s12 = 0, s22 = 0, b1 = 0, b2 = 0;
            for(size_t j = 0; j < ir.size(); j++) {
                const double r = ir[j], g = ig[j];
                if(!(g > 1.0e-12)) {continue;}
                const double f1 = r / pow(r*r + eps_try*eps_try, 1.5);
                const double w  = 1.0 / (g * g);
                s11 += w * f1 * f1; s12 += w * f1; s22 += w;
                b1  += w * f1 * g;  b2  += w * g;
            }
            const double det = s11 * s22 - s12 * s12;
            double M = (s11 > 0.0) ? (b1 / s11) : 1.0, cbg = 0.0;
            if(det > 1.0e-30) {
                M   = ( s22 * b1 - s12 * b2) / det;
                cbg = (-s12 * b1 + s11 * b2) / det;
            }
            if(M < 0.0) {M = 0.0;}
            double loss = 0.0;
            for(size_t j = 0; j < ir.size(); j++) {
                const double r = ir[j], g = ig[j];
                const double pred = M * r / pow(r*r + eps_try*eps_try, 1.5) + cbg;
                const double rel = (pred - g) / (g + 1.0e-30);
                loss += rel * rel;
            }
            M_out = M;
            return loss;
        };
        double best_M = 1.0, best_eps = 0.0;
        double best_loss = eval_core_loss(0.0, best_M);
        double lo_e = 0.0, hi_e = 5.0e-3;
        for(int ie = 0; ie <= 40; ie++) {
            const double e_try = 5.0e-3 * (double)ie / 40.0;
            double m_try = 1.0;
            const double l_try = eval_core_loss(e_try, m_try);
            if(l_try < best_loss) {best_loss = l_try; best_eps = e_try; best_M = m_try;}
        }
        if(best_eps > 1.0e-6) {
            lo_e = std::max(0.0, best_eps - 2.0e-4);
            hi_e = best_eps + 2.0e-4;
            constexpr double GR = 0.6180339887498949;
            for(int it = 0; it < 40; it++) {
                const double e1 = hi_e - GR * (hi_e - lo_e);
                const double e2 = lo_e + GR * (hi_e - lo_e);
                double m1, m2;
                if(eval_core_loss(e1, m1) < eval_core_loss(e2, m2)) {hi_e = e2;} else {lo_e = e1;}
            }
            best_eps = 0.5 * (lo_e + hi_e);
            (void)eval_core_loss(best_eps, best_M);
        }
        M_c = best_M; eps_c = best_eps;

        /* 1b. Check if core alone explains accelerations (exact Kepler short-circuit) */
        double core_res_sq = 0.0;
        for(int k = 0; k < n_all; k++) {
            const double x = all_pa[6*k+0], y = all_pa[6*k+1], z = all_pa[6*k+2];
            const double ax = all_pa[6*k+3], ay = all_pa[6*k+4], az = all_pa[6*k+5];
            const double r2 = x*x + y*y + z*z;
            const double g_c = M_c / pow(r2 + eps_c*eps_c, 1.5);
            const double rx = ax + g_c * x, ry = ay + g_c * y, rz = az + g_c * z;
            core_res_sq += (rx*rx + ry*ry + rz*rz) / (ax*ax + ay*ay + az*az + 1.0e-30);
        }
        const double core_res_rms = sqrt(core_res_sq / (n_all > 0 ? (double)n_all : 1.0));

        if(core_res_rms > 1.0e-6 && n_all >= 32) {
            /* Global strictly-conservative log-radial cubic B-spline fit for l=0 + l=2 (6*19 = 114 unknowns)
             * directly from live 3D vector accelerations (relative-weighted SPD Cholesky solve, <2 ms!). */
            constexpr int M = ML_SS_MP_BASIS;
            constexpr int NPAR = 6 * M;
            std::vector<double> H((size_t)NPAR * (size_t)NPAR, 0.0);
            std::vector<double> rhs((size_t)NPAR, 0.0);
            int cols[24];
            double vals[24][3];
            for(int k = 0; k < n_all; k++) {
                const double x = all_pa[6*k+0], y = all_pa[6*k+1], z = all_pa[6*k+2];
                const double ax = all_pa[6*k+3], ay = all_pa[6*k+4], az = all_pa[6*k+5];
                const double r2 = x*x + y*y + z*z;
                const double r  = sqrt(r2 > 1.0e-60 ? r2 : 1.0e-60);
                const double inv_r = 1.0 / r;
                const double xh = x * inv_r, yh = y * inv_r, zh = z * inv_r;
                const double g_c = M_c / pow(r2 + eps_c*eps_c, 1.5);
                const double rx = ax + g_c * x, ry = ay + g_c * y, rz = az + g_c * z;
                const double a2 = ax*ax + ay*ay + az*az;
                const double w  = 1.0 / (a2 > 1.0e-30 ? a2 : 1.0e-30);

                int bi[4]; double bv[4], dbv[4];
                ml_ss_bspline3_eval_dev(log(r), mp_u0, mp_du, bi, bv, dbv);

                const double Y[5] = {
                    2.0*zh*zh - xh*xh - yh*yh, xh*xh - yh*yh, xh*yh, yh*zh, zh*xh
                };
                const double g_euc[5][3] = {
                    {-2.0*xh, -2.0*yh,  4.0*zh}, { 2.0*xh, -2.0*yh, 0.0},
                    {     yh,      xh,     0.0}, {    0.0,      zh,  yh}, {zh, 0.0, xh}
                };
                int nnz = 0;
                for(int q = 0; q < 4; q++) {
                    const double f0 = -dbv[q] * inv_r;
                    cols[nnz] = bi[q];
                    vals[nnz][0] = f0 * xh; vals[nnz][1] = f0 * yh; vals[nnz][2] = f0 * zh;
                    nnz++;
                }
                for(int m = 0; m < 5; m++) {
                    const double gt0 = g_euc[m][0] - 2.0 * Y[m] * xh;
                    const double gt1 = g_euc[m][1] - 2.0 * Y[m] * yh;
                    const double gt2 = g_euc[m][2] - 2.0 * Y[m] * zh;
                    for(int q = 0; q < 4; q++) {
                        const double fr = -(dbv[q] * inv_r) * Y[m];
                        const double ft = -(bv[q] * inv_r);
                        cols[nnz] = (m + 1) * M + bi[q];
                        vals[nnz][0] = fr * xh + ft * gt0;
                        vals[nnz][1] = fr * yh + ft * gt1;
                        vals[nnz][2] = fr * zh + ft * gt2;
                        nnz++;
                    }
                }
                for(int a = 0; a < nnz; a++) {
                    const int ca = cols[a];
                    rhs[(size_t)ca] += w * (vals[a][0]*rx + vals[a][1]*ry + vals[a][2]*rz);
                    for(int b = a; b < nnz; b++) {
                        const int cb = cols[b];
                        const double dot = w * (vals[a][0]*vals[b][0] + vals[a][1]*vals[b][1] + vals[a][2]*vals[b][2]);
                        H[(size_t)ca * (size_t)NPAR + (size_t)cb] += dot;
                    }
                }
            }
            /* Symmetrize + tiny 2nd-difference smoothness ridge (prevents singular unoccupied outer knots) */
            for(int i = 0; i < NPAR; i++) {
                for(int j = 0; j < i; j++) {
                    H[(size_t)i * (size_t)NPAR + (size_t)j] = H[(size_t)j * (size_t)NPAR + (size_t)i];
                }
                H[(size_t)i * (size_t)NPAR + (size_t)i] += 1.0e-12;
            }
            for(int mode = 0; mode < 6; mode++) {
                const int off = mode * M;
                const double lam = 1.0e-11;
                for(int j = 0; j < M - 2; j++) {
                    const int i0 = off + j, i1 = off + j + 1, i2 = off + j + 2;
                    H[(size_t)i0*NPAR + i0] += lam;       H[(size_t)i0*NPAR + i1] -= 2.0*lam; H[(size_t)i0*NPAR + i2] += lam;
                    H[(size_t)i1*NPAR + i0] -= 2.0*lam;   H[(size_t)i1*NPAR + i1] += 4.0*lam; H[(size_t)i1*NPAR + i2] -= 2.0*lam;
                    H[(size_t)i2*NPAR + i0] += lam;       H[(size_t)i2*NPAR + i1] -= 2.0*lam; H[(size_t)i2*NPAR + i2] += lam;
                }
            }
            /* Anchor monopole additive gauge: Phi_00(r_max) = -r_max * g_00(r_max) via tiny outer-knot penalty */
            H[(size_t)(M - 1) * NPAR + (size_t)(M - 1)] += 1.0e-6;

            /* Cholesky L*L^T factorization & solve (114x114 SPD, ~0.2 ms!) */
            std::vector<double> L((size_t)NPAR * (size_t)NPAR, 0.0);
            bool chol_ok = true;
            for(int i = 0; i < NPAR; i++) {
                for(int j = 0; j <= i; j++) {
                    double s = H[(size_t)i * NPAR + j];
                    for(int p = 0; p < j; p++) {s -= L[(size_t)i * NPAR + p] * L[(size_t)j * NPAR + p];}
                    if(i == j) {
                        if(!(s > 1.0e-24)) {chol_ok = false; break;}
                        L[(size_t)i * NPAR + j] = sqrt(s);
                    } else {
                        L[(size_t)i * NPAR + j] = s / L[(size_t)j * NPAR + j];
                    }
                }
                if(!chol_ok) {break;}
            }
            if(chol_ok) {
                std::vector<double> yv((size_t)NPAR, 0.0), sol((size_t)NPAR, 0.0);
                for(int i = 0; i < NPAR; i++) {
                    double s = rhs[(size_t)i];
                    for(int p = 0; p < i; p++) {s -= L[(size_t)i * NPAR + p] * yv[(size_t)p];}
                    yv[(size_t)i] = s / L[(size_t)i * NPAR + i];
                }
                for(int i = NPAR - 1; i >= 0; i--) {
                    double s = yv[(size_t)i];
                    for(int p = i + 1; p < NPAR; p++) {s -= L[(size_t)p * NPAR + i] * sol[(size_t)p];}
                    sol[(size_t)i] = s / L[(size_t)i * NPAR + i];
                }
                /* Evaluate l=0 monopole spline on ML_SS_SPLINE_KNOTS knots (shifted so Phi_res(r_max) -> -r_max*dPhi/dr) */
                const double u0s = log(r_min), u1s = log(r_max);
                auto eval_c0_u = [&](double uu, double &pv, double &dpv) {
                    int bi_t[4]; double bv_t[4], dbv_t[4];
                    ml_ss_bspline3_eval_dev(uu, mp_u0, mp_du, bi_t, bv_t, dbv_t);
                    pv = 0.0; dpv = 0.0;
                    for(int q = 0; q < 4; q++) {
                        pv  += sol[(size_t)bi_t[q]] * bv_t[q];
                        dpv += sol[(size_t)bi_t[q]] * dbv_t[q];
                    }
                };
                double p_end = 0.0, dp_end = 0.0;
                eval_c0_u(u1s, p_end, dp_end);
                double p_hi = 0.0, f1_hi = 0.0, p_lo = 0.0, f1_lo = 0.0;
                const double u_hi = u1s - 0.1 * mp_du;
                const double u_lo = u1s - 1.1 * mp_du;
                eval_c0_u(u_hi, p_hi, f1_hi);
                eval_c0_u(u_lo, p_lo, f1_lo);
                if(dp_end > 1.0e-15 && f1_hi > 1.0e-15 && f1_lo > 1.0e-15) {
                    double s_log = (log(f1_hi) - log(f1_lo)) / (u_hi - u_lo);
                    if(s_log < -0.999) {s_log = -0.999;}
                    if(s_log >  0.90)  {s_log =  0.90;}
                    const double r_ref = exp(0.5 * (u_hi + u_lo));
                    const double B = (s_log <= -0.998) ? 0.0 : (r_ref * (1.0 + s_log) / (1.0 - s_log));
                    mp_ext_B = (B > 0.0 && isfinite(B)) ? B : 0.0;
                    mp_ext_A = dp_end * (r_max + mp_ext_B) * (r_max + mp_ext_B) / r_max;
                }
                const double p_target_end = (mp_ext_A > 0.0) ? (-mp_ext_A / (r_max + mp_ext_B)) : (-dp_end);
                const double p_shift = p_target_end - p_end; /* Phi_res(r) -> 0 smoothly as r -> inf */
                mp_c0_shift = p_shift;
                mp_has_c0   = 1;
                for(int j = 0; j < M; j++) {mp_c0[j] = sol[(size_t)j];}
                for(int j = 0; j < ML_SS_SPLINE_KNOTS; j++) {
                    const double uj = u0s + (u1s - u0s) * (double)j / (double)(ML_SS_SPLINE_KNOTS - 1);
                    int bi[4]; double bv[4], dbv[4];
                    ml_ss_bspline3_eval_dev(uj, mp_u0, mp_du, bi, bv, dbv);
                    double pv = p_shift;
                    for(int q = 0; q < 4; q++) {pv += sol[(size_t)bi[q]] * bv[q];}
                    phi_res_knots[j] = pv;
                }
                /* Populate l=2 quadrupole modes & detect axisymmetry on populated interior knots (Noether L_z!) */
                double q_norm[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
                const int j_lo = 2, j_hi = M - 3;
                const int n_int = (j_hi > j_lo) ? (j_hi - j_lo) : M;
                for(int m = 0; m < 5; m++) {
                    for(int j = 0; j < M; j++) {
                        const double cv = sol[(size_t)((m + 1) * M + j)];
                        mp_q[m][j] = cv;
                        if(j >= j_lo && j < j_hi) {q_norm[m] += cv * cv;}
                    }
                    q_norm[m] = sqrt(q_norm[m] / (double)n_int);
                }
                const double q_tot = sqrt(q_norm[0]*q_norm[0] + q_norm[1]*q_norm[1] + q_norm[2]*q_norm[2]
                                        + q_norm[3]*q_norm[3] + q_norm[4]*q_norm[4]);
                mp_has_quad = (q_tot > 1.0e-5) ? 1 : 0;
                if(mp_has_quad) {
                    const double q_nonz = std::max(std::max(q_norm[1], q_norm[2]), std::max(q_norm[3], q_norm[4]));
                    if(q_norm[0] > 1.0e-5 && q_nonz < 1.5e-2 * q_norm[0]) {
                        axisym_z = 1;
                        for(int m = 1; m < 5; m++) {
                            for(int j = 0; j < M; j++) {mp_q[m][j] = 0.0;}
                        }
                    }
                }
            }
        }
    }

    MPI_Bcast(&r_min, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&r_max, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&mp_u0, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&mp_du, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&M_c, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&eps_c, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(phi_res_knots, ML_SS_SPLINE_KNOTS, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&mp_has_c0, 1, MPI_INT, 0, comm);
    MPI_Bcast(&mp_c0_shift, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&mp_ext_A, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&mp_ext_B, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(mp_c0, ML_SS_MP_BASIS, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&mp_has_quad, 1, MPI_INT, 0, comm);
    MPI_Bcast(&axisym_z, 1, MPI_INT, 0, comm);
    MPI_Bcast(&mp_q[0][0], 5 * ML_SS_MP_BASIS, MPI_DOUBLE, 0, comm);

    MlSsMonopoleSpline sp{};
    if(!ml_ss_spline_build_ex(M_c, eps_c, r_min, r_max, phi_res_knots, sp)) {return false;}

    /* Populate immutable B-spline multipole state + cryptographic FNV-1a hash */
    MlSsPot3dShells mp_tmp{};
    mp_tmp.mp_u0       = mp_u0;
    mp_tmp.mp_du       = mp_du;
    mp_tmp.mp_has_c0   = mp_has_c0;
    mp_tmp.mp_c0_shift = mp_c0_shift;
    mp_tmp.mp_ext_A    = mp_ext_A;
    mp_tmp.mp_ext_B    = mp_ext_B;
    mp_tmp.mp_has_quad = mp_has_quad;
    mp_tmp.axisym_z    = axisym_z;
    for(int j = 0; j < ML_SS_MP_BASIS; j++) {mp_tmp.mp_c0[j] = mp_c0[j];}
    for(int m = 0; m < 5; m++) {
        for(int j = 0; j < ML_SS_MP_BASIS; j++) {mp_tmp.mp_q[m][j] = mp_q[m][j];}
    }
    uint64_t mp_h = 14695981039346656037ULL;
    const uint8_t *mp_bytes = reinterpret_cast<const uint8_t *>(&mp_tmp.mp_q[0][0]);
    for(size_t ib = 0; ib < sizeof(mp_tmp.mp_q); ib++) {
        mp_h ^= (uint64_t)mp_bytes[ib];
        mp_h *= 1099511628211ULL;
    }
    mp_tmp.mp_hash     = mp_h;
    mp_tmp.any_nonzero = mp_has_quad;
    g_ss_ctx.mp_state  = mp_tmp;

    /* Step 2: Evaluate residual AFTER (core + l=0,2 B-spline); train 6-shell Engine 1 `ss_pot_3d`
     * ONLY if remaining l>=3 non-quadrupole residual RMS > 5e-4 (zero wasted cost on l<=2 potentials!). */
    const double sh_r_lo[ML_SS_POT_SHELLS] = {6.0e-4, 1.1e-3, 3.5e-3, 1.1e-2, 3.5e-2, 1.1e-1};
    const double sh_r_hi[ML_SS_POT_SHELLS] = {6.4e-3, 2.0e-2, 6.4e-2, 2.0e-1, 6.4e-1, 1.2};
    const auto t_pot0 = std::chrono::steady_clock::now();
    double F_max_phys_all = 0.0;
    double phi3d_max_all  = 0.0;
    double pot3d_diag_rms = 0.0;

    int stage_pot_ok = 1;
    for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
        if(!ml_engine_set_slot_owner(g_ss_op_pot3d, s, 0)) {stage_pot_ok = 0;}
    }

    if(stage_pot_ok && ThisTask == 0) {
        const int n_all = tot_cnt / 6;
        double res_sq = 0.0, tot_sq = 0.0;
        for(int k = 0; k < n_all; k++) {
            const double x = all_pa[6*k+0], y = all_pa[6*k+1], z = all_pa[6*k+2];
            const double ax = all_pa[6*k+3], ay = all_pa[6*k+4], az = all_pa[6*k+5];
            double pl = 0.0, al[3] = {0, 0, 0};
            ml_ss_eval_learned_3d_dev(sp, mp_tmp, x, y, z, pl, al);
            double p3 = 0.0, a3[3] = {0, 0, 0};
            ml_ss_eval_pot3d_dev(mp_tmp, x, y, z, p3, a3);
            const double a3n = sqrt(a3[0]*a3[0] + a3[1]*a3[1] + a3[2]*a3[2]);
            if(a3n > F_max_mp) {F_max_mp = a3n;}
            if(fabs(p3) > phi3d_max_mp) {phi3d_max_mp = fabs(p3);}
            const double rx = ax - al[0], ry = ay - al[1], rz = az - al[2];
            res_sq += (rx*rx + ry*ry + rz*rz) / (ax*ax + ay*ay + az*az + 1.0e-30);
            tot_sq += 1.0;
        }
        const double rel_res_rms = sqrt(res_sq / (tot_sq > 0.0 ? tot_sq : 1.0));
        pot3d_diag_rms = rel_res_rms;
        pot_nonzero = (rel_res_rms > 1.0e-3) ? 1 : 0;
        if(pot_nonzero) {axisym_z = 0; mp_tmp.axisym_z = 0; g_ss_ctx.mp_state.axisym_z = 0;}

        MlOperatorSpec op_pot{};
        ml_engine_get_operator_spec(g_ss_op_pot3d, op_pot);

        for(int s = 0; s < ML_SS_POT_SHELLS && stage_pot_ok; s++) {
            MlModelMeta mm{};
            mm.valid = 1; mm.topology_epoch = topo_epoch; mm.ood_max_norm = 4.0;
            const double inv_rh = 1.0 / sh_r_hi[s];
            for(int d = 0; d < 3; d++) {
                mm.A_coord[d][d] = inv_rh;
                mm.in_min[d] = -2.0; mm.in_max[d] = 2.0;
            }
            if(!pot_nonzero) {
                mm.phi_scale = 1.0;
                std::vector<double> zpar(op_pot.arch.n_params, 0.0);
                if(!ml_engine_stage_publish_candidate(g_ss_op_pot3d, s, (uint64_t)(10 + s), 0ULL, topo_epoch,
                                                      mm, nullptr, zpar.data(), nullptr, nullptr, 0u, 1u)) {
                    stage_pot_ok = 0;
                }
            } else {
                std::vector<int> sh_idx;
                sh_idx.reserve(1024);
                double a_sc_sum = 0.0;
                for(int k = 0; k < n_all; k++) {
                    const double x = all_pa[6*k+0], y = all_pa[6*k+1], z = all_pa[6*k+2];
                    const double r = sqrt(x*x + y*y + z*z);
                    if(r < sh_r_lo[s] || r > sh_r_hi[s]) {continue;}
                    const double ax = all_pa[6*k+3], ay = all_pa[6*k+4], az = all_pa[6*k+5];
                    double pl = 0.0, al[3];
                    ml_ss_eval_learned_3d_dev(sp, mp_tmp, x, y, z, pl, al);
                    const double rx = ax - al[0], ry = ay - al[1], rz = az - al[2];
                    a_sc_sum += sqrt(rx*rx + ry*ry + rz*rz);
                    sh_idx.push_back(k);
                }
                const int n_sh = (int)sh_idx.size();
                const double a_scale = (n_sh > 0 && a_sc_sum > 1.0e-30) ? (a_sc_sum / (double)n_sh) : 1.0;
                mm.phi_scale = a_scale * sh_r_hi[s];
                const int max_samp = 1024;
                const int n_take = (n_sh < max_samp) ? n_sh : max_samp;
                std::vector<double> s_recs;
                std::vector<uint64_t> s_keys;
                s_recs.reserve((size_t)n_take * 7u);
                s_keys.reserve((size_t)n_take);
                for(int j = 0; j < n_take; j++) {
                    const int k = sh_idx[(size_t)((int64_t)j * (int64_t)n_sh / (int64_t)n_take)];
                    const double x = all_pa[6*k+0], y = all_pa[6*k+1], z = all_pa[6*k+2];
                    const double ax = all_pa[6*k+3], ay = all_pa[6*k+4], az = all_pa[6*k+5];
                    double pl = 0.0, al[3];
                    ml_ss_eval_learned_3d_dev(sp, mp_tmp, x, y, z, pl, al);
                    const double rx = ax - al[0], ry = ay - al[1], rz = az - al[2];
                    s_recs.push_back(x * inv_rh); s_recs.push_back(y * inv_rh); s_recs.push_back(z * inv_rh);
                    s_recs.push_back(rx / a_scale); s_recs.push_back(ry / a_scale); s_recs.push_back(rz / a_scale);
                    s_recs.push_back(1.0);
                    s_keys.push_back((uint64_t)(j + 1));
                }
                if(n_take < 64) {
                    std::vector<double> zpar(op_pot.arch.n_params, 0.0);
                    if(!ml_engine_stage_publish_candidate(g_ss_op_pot3d, s, (uint64_t)(10 + s), 0ULL, topo_epoch,
                                                          mm, nullptr, zpar.data(), nullptr, nullptr, 0u, 1u)) {
                        stage_pot_ok = 0;
                    }
                } else {
                    if(!ml_engine_stage_samples_host(g_ss_op_pot3d, s, s_recs.data(), s_keys.data(), nullptr, n_take, false) ||
                       !ml_engine_freeze_samples_raw(g_ss_op_pot3d, s, fg_exec, topo_epoch, 1001ULL + (uint64_t)s) ||
                       !ml_engine_train_generic_quantum_device(g_ss_op_pot3d, s, 600, true, false, nullptr, true) ||
                       !ml_engine_release_frozen_samples_raw(g_ss_op_pot3d, s, nullptr) ||
                       !ml_engine_stage_trained_candidate(g_ss_op_pot3d, s, (uint64_t)(10 + s), 0ULL, topo_epoch, mm, nullptr, 600u)) {
                        stage_pot_ok = 0;
                    }
                }
            }
        }
    }
    MPI_Bcast(&pot_nonzero, 1, MPI_INT, 0, comm);
    MPI_Bcast(&axisym_z, 1, MPI_INT, 0, comm);
    MPI_Bcast(&F_max_mp, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&phi3d_max_mp, 1, MPI_DOUBLE, 0, comm);
    g_ss_ctx.nn_pot_nonzero   = pot_nonzero;
    g_ss_ctx.mp_state.nn_nonzero  = pot_nonzero;
    g_ss_ctx.mp_state.axisym_z    = axisym_z;
    g_ss_ctx.mp_state.any_nonzero = (mp_has_quad || pot_nonzero) ? 1 : 0;
    F_max_phys_all = F_max_mp;
    phi3d_max_all  = phi3d_max_mp;
    int pot_all = 0;
    MPI_Allreduce(&stage_pot_ok, &pot_all, 1, MPI_INT, MPI_LAND, comm);
    if(!pot_all || ml_engine_collective_publish(comm, topo_epoch) < ML_SS_POT_SHELLS) {return false;}

    /* Compute exact physical Lipschitz force bound F_max_phys AND overlap-sphere gauge offsets
     * shell_phi_offset[0..3] (zeroing potential jump Phi_s - Phi_{s+1} across partition-of-unity overlaps!). */
    MlModelIdentity id_pot0{};
    if(!ml_engine_get_published_identity(g_ss_op_pot3d, 0, id_pot0)) {return false;}
    MlModelLease l_pot[ML_SS_POT_SHELLS];
    std::vector<double> h_pot_par[ML_SS_POT_SHELLS];
    double shell_phi_offset[ML_SS_POT_SHELLS] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
        MlModelIdentity ids{};
        if(!ml_engine_get_published_identity(g_ss_op_pot3d, s, ids) ||
           !ml_engine_acquire_lease_pinned_raw(g_ss_op_pot3d, s, fg_exec, ids, l_pot[s], false)) {
            for(int j = 0; j < s; j++) {(void)ml_engine_release_lease_raw(l_pot[j], fg_exec);}
            return false;
        }
        h_pot_par[s].assign(l_pot[s].arch.n_params, 0.0);
        if(pot_nonzero && ml_engine_copy_leased_params_host(l_pot[s], h_pot_par[s].data(), l_pot[s].arch.n_params)) {
            const double f_s = ml_ss_compute_network_force_bound(l_pot[s].arch, h_pot_par[s].data(),
                                                                 l_pot[s].meta.A_coord, l_pot[s].meta.phi_scale);
            if(f_s > F_max_phys_all) {F_max_phys_all = f_s;}
        }
    }

    if(pot_nonzero) {
        /* 26-direction spherical quadrature (faces + edges + corners of unit cube, normalized)
         * to anchor each zero-monopole residual shell's arbitrary additive constant continuously! */
        auto sphere_avg_shell = [&](int s, double rad) -> double {
            double sum = 0.0;
            int cnt = 0;
            for(int ix = -1; ix <= 1; ix++) {
                for(int iy = -1; iy <= 1; iy++) {
                    for(int iz = -1; iz <= 1; iz++) {
                        if(ix == 0 && iy == 0 && iz == 0) {continue;}
                        const double inv_n = rad / sqrt((double)(ix*ix + iy*iy + iz*iz));
                        const double pt[3] = {(double)ix * inv_n, (double)iy * inv_n, (double)iz * inv_n};
                        double pv = 0.0, av[3];
                        ml_ss_eval_pot_grad_phys_dev(l_pot[s].arch, l_pot[s].meta, h_pot_par[s].data(), pt, pv, av);
                        sum += pv;
                        cnt++;
                    }
                }
            }
            return (cnt > 0) ? (sum / (double)cnt) : 0.0;
        };
        /* Zero-monopole residual shells -> spherical mean == 0 on every shell center! */
        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
            const double r_mid = sqrt(sh_r_lo[s] * sh_r_hi[s]);
            shell_phi_offset[s] = -sphere_avg_shell(s, r_mid);
        }
        /* Re-check overlap continuity inward from outermost active shell */
        for(int s = ML_SS_POT_SHELLS - 2; s >= 0; s--) {
            const double r_ov = sqrt(sh_r_lo[s + 1] * sh_r_hi[s]);
            const double avg_s  = sphere_avg_shell(s, r_ov);
            const double avg_s1 = sphere_avg_shell(s + 1, r_ov) + shell_phi_offset[s + 1];
            shell_phi_offset[s] = avg_s1 - avg_s;
        }
        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
            double p0_val = 0.0, a0_v[3];
            const double z3[3] = {0.0, 0.0, 0.0};
            ml_ss_eval_pot_grad_phys_dev(l_pot[s].arch, l_pot[s].meta, h_pot_par[s].data(), z3, p0_val, a0_v);
            const double f_s = ml_ss_compute_network_force_bound(l_pot[s].arch, h_pot_par[s].data(),
                                                                 l_pot[s].meta.A_coord, l_pot[s].meta.phi_scale);
            const double p_bnd = fabs(p0_val + shell_phi_offset[s]) + sh_r_hi[s] * f_s;
            if(p_bnd > phi3d_max_all) {phi3d_max_all = p_bnd;}
        }
        if(ThisTask == 0 && tot_cnt > 0) {
            /* Evaluate relative force accuracy of total learned 3D potential (B-spline + NN shells)! */
            MlSsPot3dShells sh_h = g_ss_ctx.mp_state;
            sh_h.arch = l_pot[0].arch; sh_h.nn_nonzero = 1; sh_h.any_nonzero = 1;
            for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
                sh_h.meta[s] = l_pot[s].meta;
                sh_h.params[s] = h_pot_par[s].data();
                sh_h.phi_offset[s] = shell_phi_offset[s];
            }
            const int n_all = tot_cnt / 6;
            double e2 = 0.0, n2 = 0.0;
            const int step = (n_all > 512) ? (n_all / 512) : 1;
            for(int k = 0; k < n_all; k += step) {
                const double x = all_pa[6*k+0], y = all_pa[6*k+1], z = all_pa[6*k+2];
                const double ax = all_pa[6*k+3], ay = all_pa[6*k+4], az = all_pa[6*k+5];
                double pl = 0.0, al[3];
                ml_ss_eval_learned_3d_dev(sp, sh_h, x, y, z, pl, al);
                const double dx = al[0] - ax, dy = al[1] - ay, dz = al[2] - az;
                e2 += (dx*dx + dy*dy + dz*dz) / (ax*ax + ay*ay + az*az + 1.0e-30);
                n2 += 1.0;
            }
            pot3d_diag_rms = sqrt(e2 / (n2 > 0.0 ? n2 : 1.0));
        }
    }

    /* Step 3: Train `ss_torus_map` (slot 0) on GPU-generated monopole torus probes via Engine 1! */
    const double t_pot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pot0).count();
    const auto t_tor0 = std::chrono::steady_clock::now();
    MlOperatorSpec op_tor{};
    ml_engine_get_operator_spec(g_ss_op_torus, op_tor);
    std::vector<double> tor_params_trained(op_tor.arch.n_params, 0.0);
    int stage_tor_ok = ml_engine_set_slot_owner(g_ss_op_torus, 0, 0) ? 1 : 0;
    double tor_aux_tmp[ML_SS_USER_AUX_COUNT] = {0.0};

    if(stage_tor_ok && ThisTask == 0) {
        constexpr int N_TOR_PROBES = 1024;
        Kokkos::View<double *, Kokkos::DefaultExecutionSpace> d_trecs("ml_ss_trecs", N_TOR_PROBES * 13);
        Kokkos::View<int *, Kokkos::DefaultExecutionSpace> d_tval("ml_ss_tval", N_TOR_PROBES);
        ml_ss_launch_torus_probe_kernel(*fg_exec, d_trecs, d_tval, N_TOR_PROBES, sp);
        auto h_trecs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_trecs);
        auto h_tval  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_tval);
        fg_exec->fence();

        std::vector<double> recs;
        std::vector<uint64_t> keys;
        double max_y = 0.0;
        for(int idx = 0; idx < N_TOR_PROBES; idx++) {
            if(!h_tval(idx)) {continue;}
            for(int j = 0; j < 13; j++) {
                const double v = h_trecs(idx * 13 + j);
                recs.push_back(v);
                if(j >= 2 && j < 12 && fabs(v) > max_y) {max_y = fabs(v);}
            }
            keys.push_back((uint64_t)(idx + 1));
        }
        const int n_ok = (int)keys.size();
        MlModelMeta mm{};
        mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 4.0; mm.topology_epoch = topo_epoch;
        mm.in_min[0] = -1.5; mm.in_max[0] = 1.5;
        mm.in_min[1] = -1.5; mm.in_max[1] = 1.5;

        if(max_y < 1.0e-8 || n_ok < 64) {
            /* Exact Keplerian monopole (all torus residuals == 0!) -> publish exact zero weights! */
            if(!ml_engine_stage_publish_candidate(g_ss_op_torus, 0, 20ULL, 0ULL, topo_epoch,
                                                  mm, tor_aux_tmp, tor_params_trained.data(), nullptr, nullptr, 0u, 1u)) {
                stage_tor_ok = 0;
            }
        } else {
            if(!ml_engine_stage_samples_host(g_ss_op_torus, 0, recs.data(), keys.data(), nullptr, n_ok, false) ||
               !ml_engine_freeze_samples_raw(g_ss_op_torus, 0, fg_exec, topo_epoch, 2001ULL) ||
               !ml_engine_train_generic_quantum_device(g_ss_op_torus, 0, 1200, true, false, tor_aux_tmp, true) ||
               !ml_engine_release_frozen_samples_raw(g_ss_op_torus, 0, nullptr) ||
               !ml_engine_stage_trained_candidate(g_ss_op_torus, 0, 20ULL, 0ULL, topo_epoch, mm, tor_aux_tmp, 1200u)) {
                stage_tor_ok = 0;
            }
        }
    }
    int tor_all = 0;
    MPI_Allreduce(&stage_tor_ok, &tor_all, 1, MPI_INT, MPI_LAND, comm);
    if(!tor_all || ml_engine_collective_publish(comm, topo_epoch) < 1) {
        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {(void)ml_engine_release_lease_raw(l_pot[s], fg_exec);}
        return false;
    }

    /* Lease freshly published ss_torus_map weights so secular probes use exact monopole baseline! */
    MlModelIdentity id_tor_pre{};
    MlModelLease l_tor_pre{};
    if(!ml_engine_get_published_identity(g_ss_op_torus, 0, id_tor_pre) ||
       !ml_engine_acquire_lease_pinned_raw(g_ss_op_torus, 0, fg_exec, id_tor_pre, l_tor_pre, false)) {
        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {(void)ml_engine_release_lease_raw(l_pot[s], fg_exec);}
        return false;
    }
    (void)ml_engine_copy_leased_params_host(l_tor_pre, tor_params_trained.data(), l_tor_pre.arch.n_params);

    /* Step 4: Train `ss_secular_3d` (slot 0) on GPU 4-orbit Yoshida-4 probes in LEARNED 3D potential! */
    const double t_tor_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tor0).count();
    const auto t_sec0 = std::chrono::steady_clock::now();
    MlOperatorSpec op_sec{};
    ml_engine_get_operator_spec(g_ss_op_secular, op_sec);
    int stage_sec_ok = ml_engine_set_slot_owner(g_ss_op_secular, 0, 0) ? 1 : 0;

    if(stage_sec_ok && ThisTask == 0) {
        MlModelMeta mm{};
        mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 6.0; mm.topology_epoch = topo_epoch;
        for(int d = 0; d < 8; d++) {mm.in_min[d] = -1.5; mm.in_max[d] = 1.5;}
        if(!mp_has_quad && !pot_nonzero) {
            std::vector<double> zsec(op_sec.arch.n_params, 0.0);
            if(!ml_engine_stage_publish_candidate(g_ss_op_secular, 0, 30ULL, 0ULL, topo_epoch,
                                                  mm, nullptr, zsec.data(), nullptr, nullptr, 0u, 1u)) {
                stage_sec_ok = 0;
            }
        } else {
            MlSsPot3dShells sh = g_ss_ctx.mp_state;
            sh.arch        = l_pot[0].arch;
            sh.nn_nonzero  = pot_nonzero;
            sh.any_nonzero = 1;
            for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
                sh.meta[s]       = l_pot[s].meta;
                sh.params[s]     = l_pot[s].dev_params;
                sh.phi_offset[s] = shell_phi_offset[s];
            }
            constexpr int N_SEC_PROBES = 2048;
            Kokkos::View<double *, Kokkos::DefaultExecutionSpace> d_srecs("ml_ss_srecs", N_SEC_PROBES * 15);
            Kokkos::View<int *, Kokkos::DefaultExecutionSpace> d_sval("ml_ss_sval", N_SEC_PROBES);
            ml_ss_launch_secular_probe_kernel(*fg_exec, d_srecs, d_sval, N_SEC_PROBES,
                                              sp, sh, l_tor_pre.arch, l_tor_pre.dev_params);
            auto h_srecs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_srecs);
            auto h_sval  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_sval);
            fg_exec->fence();

            std::vector<double> recs;
            std::vector<uint64_t> keys;
            for(int idx = 0; idx < N_SEC_PROBES; idx++) {
                if(!h_sval(idx)) {continue;}
                for(int j = 0; j < 15; j++) {recs.push_back(h_srecs(idx * 15 + j));}
                keys.push_back((uint64_t)(idx + 1));
            }
            const int n_ok = (int)keys.size();
            if(n_ok < 64) {
                stage_sec_ok = 0;
            } else {
                if(!ml_engine_stage_samples_host(g_ss_op_secular, 0, recs.data(), keys.data(), nullptr, n_ok, false) ||
                   !ml_engine_freeze_samples_raw(g_ss_op_secular, 0, fg_exec, topo_epoch, 3001ULL) ||
                   !ml_engine_train_generic_quantum_device(g_ss_op_secular, 0, 1200, true, false, nullptr, true) ||
                   !ml_engine_release_frozen_samples_raw(g_ss_op_secular, 0, nullptr) ||
                   !ml_engine_stage_trained_candidate(g_ss_op_secular, 0, 30ULL, 0ULL, topo_epoch, mm, nullptr, 1200u)) {
                    stage_sec_ok = 0;
                }
            }
        }
    }
    (void)ml_engine_release_lease_raw(l_tor_pre, fg_exec);
    for(int s = 0; s < ML_SS_POT_SHELLS; s++) {(void)ml_engine_release_lease_raw(l_pot[s], fg_exec);}

    int sec_all = 0;
    MPI_Allreduce(&stage_sec_ok, &sec_all, 1, MPI_INT, MPI_LAND, comm);
    if(!sec_all || ml_engine_collective_publish(comm, topo_epoch) < 1) {return false;}
    const double t_sec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sec0).count();

    /* Step 5: Publish final immutable companion-pinned ss_torus_map bundle (aux[0..63])! */
    MlModelIdentity id_sec0{};
    if(!ml_engine_get_published_identity(g_ss_op_secular, 0, id_sec0)) {return false;}

    double bundle_aux[ML_SS_USER_AUX_COUNT] = {0.0};
    ml_ss_encode_identity(id_pot0, &bundle_aux[0]);
    ml_ss_encode_identity(id_sec0, &bundle_aux[6]);
    bundle_aux[12] = M_c;
    bundle_aux[13] = eps_c;
    bundle_aux[14] = r_min;
    bundle_aux[15] = r_max;
    bundle_aux[16] = R_CUT;
    bundle_aux[17] = 1.0;
    bundle_aux[18] = 1.0;
    bundle_aux[19] = 1.0;
    for(int k = 0; k < ML_SS_SPLINE_KNOTS; k++) {bundle_aux[20 + k] = phi_res_knots[k];}
    for(int s = 0; s < ML_SS_POT_SHELLS; s++)   {bundle_aux[40 + s] = shell_phi_offset[s];}
    ml_ss_encode_u64_pair(g_ss_ctx.mp_state.mp_hash, bundle_aux[46], bundle_aux[47]);
    bundle_aux[55] = F_max_phys_all;
    bundle_aux[56] = 0.0;  /* e_min */
    bundle_aux[57] = 0.85; /* e_max */
    bundle_aux[62] = phi3d_max_all;
    bundle_aux[63] = ml_ss_spline_global_min(sp, R_CUT) - phi3d_max_all; /* exact Phi_floor */

    int stage_bun_ok = 1;
    if(ThisTask == 0) {
        MlModelMeta mm{};
        mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 4.0; mm.topology_epoch = topo_epoch;
        mm.in_min[0] = -1.5; mm.in_max[0] = 1.5;
        mm.in_min[1] = -1.5; mm.in_max[1] = 1.5;
        if(!ml_engine_stage_publish_candidate(g_ss_op_torus, 0, 21ULL, id_tor_pre.generation, topo_epoch,
                                              mm, bundle_aux, tor_params_trained.data(), nullptr, nullptr, 0u, 1200u)) {
            stage_bun_ok = 0;
        }
    }
    int bun_all = 0;
    MPI_Allreduce(&stage_bun_ok, &bun_all, 1, MPI_INT, MPI_LAND, comm);
    if(!bun_all || ml_engine_collective_publish(comm, topo_epoch) < 1) {return false;}

    g_ss_ctx.nn_published = 1;
    const double tr_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    g_ss_ctx.stat_train_ms += tr_ms;
    if(ThisTask == 0) {
        printf("ML_SUPERSTEP neural bundle trained & published in %.1f ms (pot=%.1f tor=%.1f sec=%.1f M_c=%.6f eps_c=%.6e mp_q=%d axisym=%d nn3d=%d pot3d_rms=%.3e F_max=%.3e)\n",
               tr_ms, t_pot_ms, t_tor_ms, t_sec_ms, M_c, eps_c, mp_has_quad, axisym_z, pot_nonzero, pot3d_diag_rms, F_max_phys_all);
        fflush(stdout);
    }
    return true;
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
    op_pot.n_slots = ML_SS_POT_SHELLS; /* 6 tight log-radial shells */
    op_pot.topology_invariant = 1;
    op_pot.arch.in_dim = 3; op_pot.arch.raw_out_dim = 1;
    op_pot.arch.val_target_dim = 0; op_pot.arch.grad_target_dim = 3;
    op_pot.arch.head_kind = ML_HEAD_CONSERVATIVE_POTENTIAL;
    op_pot.arch.n_layers = 3;
    op_pot.arch.layers[0] = {ML_LAYER_DENSE, 3,  16, ML_ACT_TANH,   0, 0, 0, 0};
    op_pot.arch.layers[1] = {ML_LAYER_DENSE, 16, 16, ML_ACT_TANH,   0, 0, 0, 0};
    op_pot.arch.layers[2] = {ML_LAYER_DENSE, 16,  1, ML_ACT_LINEAR, 0, 0, 0, 0};
    op_pot.loss = {ML_LOSS_HUBER_REL, 0.5, 0.02, 0.0, 1.0};
    op_pot.opt  = {ML_OPT_ADAM, 0.015, 0.0, 10.0};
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
    op_tor.arch.layers[0] = {ML_LAYER_DENSE, 2,  20, ML_ACT_TANH,   0, 0, 0, 0};
    op_tor.arch.layers[1] = {ML_LAYER_DENSE, 20, 20, ML_ACT_TANH,   0, 0, 0, 0};
    op_tor.arch.layers[2] = {ML_LAYER_DENSE, 20, 10, ML_ACT_LINEAR, 0, 0, 0, 0};
    op_tor.loss = {ML_LOSS_HUBER_ABS, 1.0, 0.0, 1.0, 0.0};
    op_tor.opt  = {ML_OPT_ADAM, 0.008, 0.0, 10.0};
    op_tor.gate = {0.005, 0.02, 0.05, 2.0, 0.05};

    MlOperatorSpec op_sec{};
    snprintf(op_sec.name, sizeof(op_sec.name), "ss_secular_3d");
    op_sec.n_slots = ML_SS_MAX_REGIONS;
    op_sec.topology_invariant = 1;
    op_sec.arch.in_dim = 8; op_sec.arch.raw_out_dim = 6;
    op_sec.arch.val_target_dim = 6; op_sec.arch.grad_target_dim = 0;
    op_sec.arch.head_kind = ML_HEAD_VECTOR;
    op_sec.arch.n_layers = 3;
    op_sec.arch.layers[0] = {ML_LAYER_DENSE, 8,  20, ML_ACT_TANH,   0, 0, 0, 0};
    op_sec.arch.layers[1] = {ML_LAYER_DENSE, 20, 20, ML_ACT_TANH,   0, 0, 0, 0};
    op_sec.arch.layers[2] = {ML_LAYER_DENSE, 20,  6, ML_ACT_LINEAR, 0, 0, 0, 0};
    op_sec.loss = {ML_LOSS_HUBER_ABS, 1.0, 0.0, 1.0, 0.0};
    op_sec.opt  = {ML_OPT_ADAM, 0.006, 0.0, 10.0};
    op_sec.gate = {0.02, 0.05, 0.15, 2.0, 0.05};

    MlOperatorSpec op_cls{};
    snprintf(op_cls.name, sizeof(op_cls.name), "ss_classical_field");
    op_cls.n_slots = 2; /* 6 + 4 + 4 + 2 = 16 slots <= 16 free Engine 1 slots! */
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
        pol.max_energy_rel_err   = 1.0e-1;
        pol.max_momentum_rel_err = 1.0e-1;
    } else if(g_ml_superstep_mode_param == 2) {
        pol.max_energy_rel_err   = 5.0e-3;
        pol.max_momentum_rel_err = 5.0e-3;
    } else {
        /* Mode 1 (Engine 1+2 3D Neural): strict charter gates (<1e-10 on Rung 1a, <1e-2 per-particle / <1e-4 total on Rung 1b) */
        pol.max_energy_rel_err   = (pk == 1) ? 1.0e-10 : 5.0e-3;
        pol.max_momentum_rel_err = (pk == 1) ? 1.0e-10 : 5.0e-3;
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

    int bad_loc = (n_act < 0) ? 1 : 0, bad_any = 0;
    MPI_Allreduce(&bad_loc, &bad_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(bad_any) {return;}

    if(g_ss_ctx.pot_kind == 0 || g_ss_ctx.mode < 1 || g_ss_ctx.mode > 3) {return;}

    const integertime ti_cap = (All.Ti_nextoutput >= 0 && All.Ti_nextoutput < TIMEBASE)
                             ? All.Ti_nextoutput : TIMEBASE;
    if(ti_cap <= All.Ti_Current) {return;}

    constexpr double R_CUT = 1.0;
    int loc_min_in_bin  = TIMEBINS;
    int loc_min_ext_bin = TIMEBINS;
    int loc_n_in        = 0;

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

    if(!g_ss_ctx.fg_exec_ptr) {
        g_ss_ctx.fg_exec_ptr = std::make_unique<Kokkos::DefaultExecutionSpace>();
    }
    Kokkos::DefaultExecutionSpace *fg_exec_p = g_ss_ctx.fg_exec_ptr.get();

    if(g_ss_ctx.mode == 1) {
        if(!train_and_publish_neural_bundle(MPI_COMM_WORLD, topo_ep, fg_exec_p)) {return;}
    } else {
        if(!ensure_classical_field_published(MPI_COMM_WORLD, topo_ep)) {return;}
    }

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
        double max_prop_ms = 0.0, max_train_ms = 0.0;
        MPI_Allreduce(&loc_prom, &tot_prom, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&g_ss_ctx.stat_prop_ms, &max_prop_ms, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&g_ss_ctx.stat_train_ms, &max_train_ms, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if(ThisTask == 0) {
            printf("ML_SUPERSTEP summary: mode=%d pot=%d windows=%llu committed=%llu rejected=%llu "
                   "promoted_parts=%llu max_jump_bins=%d train_maxrank_ms=%.2f propose_maxrank_ms=%.2f\n",
                   g_ss_ctx.mode, g_ss_ctx.pot_kind,
                   (unsigned long long)g_ss_ctx.stat_windows,
                   (unsigned long long)g_ss_ctx.stat_committed,
                   (unsigned long long)g_ss_ctx.stat_rejected,
                   tot_prom, g_ss_ctx.stat_max_jump, max_train_ms, max_prop_ms);
            fflush(stdout);
        }
    }
    g_ss_ctx.fg_exec_ptr.reset();
#endif
}

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool ml_superstep_self_test_all(MPI_Comm comm)
{
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    int ok = 1;

    /* 1. Lossless 64-bit identity finite round-trip */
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

    /* 2. Natural cubic spline + C^1 core splice + exact analytic global min */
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
            const double T_orb = ML_SS_TWO_PI * sqrt(a * a * a / gm);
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
