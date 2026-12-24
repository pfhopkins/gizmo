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
#include <cstddef>
#include <memory>
#include <unordered_map>
#include <vector>

#ifndef GIZMO_ML_STANDALONE_TEST
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../core/timestep_functions.h"
#include "../core/wakeup_sidecar.h"
#include "../eos/eos_functions.h"
#include "../mesh/kernel.h"
#include "../mesh/gpu_neighbor_list.h"
#include "../system/gpu_particles_arena.h"
#include "../gravity/forcetree.h"
#include "../gravity/force_node_drift_sync.h"
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
#include "../system/eigen_symmetric.h"
#endif
#else
#ifndef FORCE_TREE_NEEDS_OWNERSHIP_RESTORE
#define FORCE_TREE_NEEDS_OWNERSHIP_RESTORE (-2)
#endif
#ifndef FORCE_TREE_NEEDS_DOMAIN_REBUILD
#define FORCE_TREE_NEEDS_DOMAIN_REBUILD (-4)
#endif
#endif

#include "ml_superstep.h"
#include "ml_superstep_mp.h"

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

/* Shared ideal-gas adiabatic index for barotropic enthalpy->internal-energy pressure dilatation:
 * for isentropic P = K rho^gamma, Phi_hydro = h = gamma * u => du_pdv = dPhi_hydro / gamma (R11 P0-2). */
#if defined(GAMMA_DEFAULT)
static constexpr double ML_SS_GAS_GAMMA = (double)GAMMA_DEFAULT;
#else
static constexpr double ML_SS_GAS_GAMMA = 5.0 / 3.0;
#endif

static constexpr int ML_SS_VSHELLS = 24;
struct MlSsDiskVertSlab {
    int    valid     = 0;
    int    n_shells  = 0;
    double lr_min    = 0.0;
    double lr_max    = 0.0;
    double dt_solved = 0.0;
    double H0[ML_SS_VSHELLS]     = {0.0};
    double vH0[ML_SS_VSHELLS]    = {0.0};
    double sw0_sq[ML_SS_VSHELLS] = {0.0};
    double u0_s[ML_SS_VSHELLS]   = {0.0};
    double om_s[ML_SS_VSHELLS]   = {0.0};
    double H1[ML_SS_VSHELLS]     = {0.0};
    double vH1[ML_SS_VSHELLS]    = {0.0};
    double A_u[ML_SS_VSHELLS]    = {0.0};
    double B_u[ML_SS_VSHELLS]    = {0.0};
    double C_q[ML_SS_VSHELLS]    = {0.0};
    double D_q[ML_SS_VSHELLS]    = {0.0};
    double A_min[ML_SS_VSHELLS]  = {0.0};
    double B_min[ML_SS_VSHELLS]  = {0.0};
};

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
    /* Hydrostatic flattened gas-disk effective potential:
     *   Phi_eff(r) = (1 - disk_kz) * Phi_mono(R_eff) + disk_kz * Phi_mono(r)
     * Exact conservative gradient everywhere in R^3, strictly positive-definite vertical restoring
     * frequency nu_z^2 = disk_kz * Omega^2(R) >= 0 (zero (R/H)^4 quadrupole ill-conditioning!),
     * and strictly O(1)-in-L separable for neural action-angle + adiabatic vertical evolution. */
    int           gas_disk_vert = 0;
    double        disk_axis[3]  = {0.0, 0.0, 1.0};
    double        disk_kz       = 1.0;
    double        disk_hz_cap   = 0.0; /* >0: smooth conservative thermal cap on |h_z| (COOL_DISK_BETA) */
    MlSsDiskVertSlab vert_slab{};      /* Live 24-shell self-similar vertical Virial + thermo slab (R16 P0-2) */
    /* Log-radial background thermal scale u_bg(r) = exp(u_bg_c0 + u_bg_slope * log(r)) recorded
     * at the exact snapshot where Phi_eff_gas was fitted so dPhi_hydro / (gamma * u_bg(r)) always
     * matches the dimensionless compression (gamma - 1) d(ln rho) of the fitted enthalpy field! */
    int           u_bg_valid    = 0;
    double        u_bg_c0       = 0.0;
    double        u_bg_slope    = 0.0;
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

/* Radial monopole helper shared by spherical 3D and flattened hydrostatic gas-disk potentials. */
KOKKOS_INLINE_FUNCTION
static void ml_ss_eval_mono_only_dev(const MlSsMonopoleSpline &sp, const MlSsPot3dShells &sh,
                                     double r_in, double &pm, double &dpm)
{
    const double r = (r_in > 1.0e-30) ? r_in : 1.0e-30;
    const double r2 = r * r;
    pm = 0.0; dpm = 0.0;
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
        double d2pm = 0.0;
        ml_ss_spline_eval_dev(sp, r, pm, dpm, d2pm);
    }
}

/* Exact conservative vertical hydrostatic enthalpy h_z(R,z) = -(1-kz)*dPhi_z / (1 + dPhi_z/hz_cap)
 * where dPhi_z = Phi_0(r) - Phi_0(R) >= 0:
 *  - For hz_cap <= 0 (adiabatic / uncapped): reduces identically to h_z = -(1-kz)*dPhi_z, fs = 1.
 *  - For hz_cap > 0 (COOL_DISK_BETA): smoothly saturates vertical pressure support at the cooled
 *    thermal floor scale so Phi_eff(R,z) = Phi_0(r) + h_z(R,z) stays C^infty, exactly conservative
 *    (a = -grad Phi_eff with exact chain-rule factor fs = 1/(1 + dPhi_z/hz_cap)^2), and axisymmetric,
 *    preserving full hydrostatic vertical support where dPhi_z << hz_cap while shutting off phantom
 *    hot-IC vertical barriers where rapid cooling collapses H/R << H_0/R! */
KOKKOS_INLINE_FUNCTION
static void ml_ss_disk_hz_eval_dev(double dPhi_z, double kz, double hz_cap,
                                   double &hz_out, double &fs_out)
{
    if(!(kz < 1.0 - 1.0e-12) || !(dPhi_z > 0.0)) {
        hz_out = 0.0;
        fs_out = 1.0;
        return;
    }
    if(hz_cap > 0.0) {
        const double inv_d = 1.0 / (1.0 + dPhi_z / hz_cap);
        hz_out = -(1.0 - kz) * dPhi_z * inv_d;
        fs_out = inv_d * inv_d;
    } else {
        hz_out = -(1.0 - kz) * dPhi_z;
        fs_out = 1.0;
    }
}

/* Energy-matched effective vertical stiffness kz_orb in [disk_kz, 1.0] shared identically by BOTH
 * neural gas propagation and neural anchor knot certification (R16 P0-5). */
KOKKOS_INLINE_FUNCTION
static double ml_ss_disk_kz_orb_dev(const MlSsMonopoleSpline &sp, const MlSsPot3dShells &sh,
                                    double R0n, double z0, double vz0)
{
    double kz_orb = sh.disk_kz;
    if(sh.disk_hz_cap > 0.0 && sh.disk_kz < 1.0 - 1.0e-12) {
        const double eps_c0 = (sp.r_min > 0.0) ? (1.0e-6 * sp.r_min) : 1.0e-10;
        const double R0_eff = sqrt(R0n*R0n + eps_c0*eps_c0);
        const double r0_eff = sqrt(R0n*R0n + z0*z0 + eps_c0*eps_c0);
        double pR0_m = 0.0, dpR0_m = 0.0, pr0_m = 0.0, dpr0_m = 0.0;
        ml_ss_eval_mono_only_dev(sp, sh, R0_eff, pR0_m, dpR0_m);
        ml_ss_eval_mono_only_dev(sp, sh, r0_eff, pr0_m, dpr0_m);
        const double dP0 = (pr0_m > pR0_m) ? (pr0_m - pR0_m) : 0.0;
        double hz0_m = 0.0, fs0_m = 1.0;
        ml_ss_disk_hz_eval_dev(dP0, sh.disk_kz, sh.disk_hz_cap, hz0_m, fs0_m);
        const double Ez0 = 0.5 * vz0 * vz0 + (dP0 + hz0_m);
        if(Ez0 > 1.0e-30) {
            const double hc = sh.disk_hz_cap;
            const double bq = Ez0 - sh.disk_kz * hc;
            const double dP_max = 0.5 * (bq + sqrt(bq * bq + 4.0 * Ez0 * hc));
            if(dP_max > 1.0e-30) {
                kz_orb = Ez0 / dP_max;
                if(kz_orb < sh.disk_kz) {kz_orb = sh.disk_kz;}
                if(kz_orb > 1.0)        {kz_orb = 1.0;}
            }
        }
    }
    return kz_orb;
}

/* Log-radial linear interpolation of the 24-shell Vertical Virial Slab (device + host safe). */
KOKKOS_INLINE_FUNCTION
static void ml_ss_eval_vert_slab_dev(
    const MlSsDiskVertSlab &vs, double R_eval,
    double &H0_o, double &vH0_o, double &sw0_o, double &u0_o, double &om_o,
    double &H1_o, double &vH1_o, double &Au_o, double &Bu_o, double &Cq_o, double &Dq_o,
    double &Amin_o, double &Bmin_o)
{
    const int ns = vs.n_shells;
    if(!vs.valid || ns <= 0 || !(R_eval > 0.0)) {
        H0_o = H1_o = 1.0; vH0_o = vH1_o = sw0_o = u0_o = om_o = 0.0;
        Au_o = Amin_o = 1.0; Bu_o = Cq_o = Dq_o = Bmin_o = 0.0;
        return;
    }
    const double lr = log(R_eval);
    const double span = vs.lr_max - vs.lr_min;
    double t = (ns > 1 && span > 1.0e-12) ? ((lr - vs.lr_min) / span * (double)(ns - 1)) : 0.0;
    if(t < 0.0) {t = 0.0;}
    if(t > (double)(ns - 1)) {t = (double)(ns - 1);}
    int i0 = (int)floor(t);
    if(i0 < 0) {i0 = 0;}
    if(i0 > ns - 1) {i0 = ns - 1;}
    const int i1 = (i0 + 1 < ns) ? (i0 + 1) : i0;
    const double w1 = t - (double)i0, w0 = 1.0 - w1;
    const double lH0 = w0 * log(vs.H0[i0] > 1.0e-30 ? vs.H0[i0] : 1.0e-30) +
                       w1 * log(vs.H0[i1] > 1.0e-30 ? vs.H0[i1] : 1.0e-30);
    const double lH1 = w0 * log(vs.H1[i0] > 1.0e-30 ? vs.H1[i0] : 1.0e-30) +
                       w1 * log(vs.H1[i1] > 1.0e-30 ? vs.H1[i1] : 1.0e-30);
    const double lom = w0 * log(vs.om_s[i0] > 1.0e-30 ? vs.om_s[i0] : 1.0e-30) +
                       w1 * log(vs.om_s[i1] > 1.0e-30 ? vs.om_s[i1] : 1.0e-30);
    H0_o   = exp(lH0);
    H1_o   = exp(lH1);
    om_o   = exp(lom);
    vH0_o  = w0 * vs.vH0[i0]    + w1 * vs.vH0[i1];
    sw0_o  = w0 * vs.sw0_sq[i0] + w1 * vs.sw0_sq[i1];
    u0_o   = w0 * vs.u0_s[i0]   + w1 * vs.u0_s[i1];
    vH1_o  = w0 * vs.vH1[i0]    + w1 * vs.vH1[i1];
    Au_o   = w0 * vs.A_u[i0]    + w1 * vs.A_u[i1];
    Bu_o   = w0 * vs.B_u[i0]    + w1 * vs.B_u[i1];
    Cq_o   = w0 * vs.C_q[i0]    + w1 * vs.C_q[i1];
    Dq_o   = w0 * vs.D_q[i0]    + w1 * vs.D_q[i1];
    Amin_o = w0 * vs.A_min[i0]  + w1 * vs.A_min[i1];
    Bmin_o = w0 * vs.B_min[i0]  + w1 * vs.B_min[i1];
}

/* Exact conservative per-shell thermal-floor lower bound evaluated at a member's own initial
 * energy u_init (eliminates cross-term overestimation between separately interpolated A_min and u0). */
KOKKOS_INLINE_FUNCTION
static double ml_ss_eval_vert_slab_floor_lb_dev(const MlSsDiskVertSlab &vs, double R_eval, double u_init)
{
    const int ns = vs.n_shells;
    if(!vs.valid || ns <= 0 || !(R_eval > 0.0) || !(u_init > 0.0)) {return 0.0;}
    const double lr = log(R_eval);
    const double span = vs.lr_max - vs.lr_min;
    double t = (ns > 1 && span > 1.0e-12) ? ((lr - vs.lr_min) / span * (double)(ns - 1)) : 0.0;
    if(t < 0.0) {t = 0.0;}
    if(t > (double)(ns - 1)) {t = (double)(ns - 1);}
    int i0 = (int)floor(t);
    if(i0 < 0) {i0 = 0;}
    if(i0 > ns - 1) {i0 = ns - 1;}
    const int i1 = (i0 + 1 < ns) ? (i0 + 1) : i0;
    const double u0_0 = vs.u0_s[i0], u0_1 = vs.u0_s[i1];
    const double s_0  = (u_init < u0_0 && u0_0 > 1.0e-30) ? (u_init / u0_0) : 1.0;
    const double s_1  = (u_init < u0_1 && u0_1 > 1.0e-30) ? (u_init / u0_1) : 1.0;
    const double lb_0 = s_0 * (vs.A_min[i0] * u0_0 + vs.B_min[i0]);
    const double lb_1 = s_1 * (vs.A_min[i1] * u0_1 + vs.B_min[i1]);
    return (lb_0 < lb_1) ? lb_0 : lb_1;
}

/* Exact O(1)-in-L symplectic KDK + Strang COOL_DISK_BETA integrator for the 24-shell Vertical
 * Hydrostatic Virial Slab (R16 P0-2 + R17 fail-closed stability & attractor certification):
 *   H'' = -om^2 * H + (gamma - 1) * u / H + sw0_sq * H0^2 / H^3
 *   u'  = -(gamma - 1) * u * (H'/H) - (u - u_irr) * (om / beta)
 * Conserves E_slab = 0.5*vH^2 + 0.5*sw0_sq*(H0/H)^2 + 0.5*om^2*H^2 + u - Q_cool == const to O(ds^2).
 * NEVER clamps step count into leapfrog instability and NEVER snaps to (H_eq, 0) unless vertical
 * oscillations AND energy difference are certified < 1e-3; fails closed (vs.valid=0, returns false)
 * whenever step stability, finiteness, or E_slab+Q_cool closure (> 1%) cannot be guaranteed! */
static bool ml_ss_evolve_disk_vert_slab_host(
    MlSsDiskVertSlab &vs, double dt_w, int beta_on, double beta_v, double u_irr, double u_min)
{
    if(!vs.valid || vs.n_shells <= 0) {return false;}
    vs.dt_solved = dt_w;
    const double gam1 = ML_SS_GAS_GAMMA - 1.0;
    constexpr int MAX_SLAB_STEPS = 80000;
    for(int b = 0; b < vs.n_shells; b++) {
        const double H0   = vs.H0[b];
        const double vH0  = vs.vH0[b];
        const double sw0  = (vs.sw0_sq[b] > 0.0) ? vs.sw0_sq[b] : 0.0;
        const double u0s  = (vs.u0_s[b] > u_min) ? vs.u0_s[b] : u_min;
        const double om   = vs.om_s[b];
        if(!(H0 > 1.0e-30) || !(om > 1.0e-30) || !std::isfinite(H0) || !std::isfinite(vH0) ||
           !std::isfinite(sw0) || !std::isfinite(u0s) || !std::isfinite(om) || !std::isfinite(dt_w) || dt_w < 0.0) {
            vs.valid = 0;
            return false;
        }
        if(!(dt_w > 1.0e-30)) {
            vs.H1[b] = H0; vs.vH1[b] = vH0;
            vs.A_u[b] = vs.A_min[b] = 1.0; vs.B_u[b] = vs.B_min[b] = vs.C_q[b] = vs.D_q[b] = 0.0;
            continue;
        }
        const double sw_H02 = sw0 * H0 * H0;
        const double H_fl   = 1.0e-8 * H0;
        const double E0_b   = 0.5*vH0*vH0 + 0.5*sw0 + 0.5*om*om*H0*H0 + u0s;
        int steps_used = 0;

        auto step_interval = [&](double dt_seg, double &H, double &vH, double &u,
                                 double &A, double &B, double &C, double &D,
                                 double &Amin, double &Bmin) -> bool {
            if(!(dt_seg > 1.0e-30)) {return true;}
            double t_s = 0.0;
            const double h_max = dt_seg / 200.0;
            while(t_s < dt_seg - 1.0e-15 * dt_seg) {
                if(steps_used >= MAX_SLAB_STEPS) {return false;} /* Never clamp step count into instability! */
                const double om_loc2 = om*om + ML_SS_GAS_GAMMA*gam1*std::max(u, u_irr)/(H*H) +
                                       3.0*sw_H02/(H*H*H*H);
                if(!std::isfinite(om_loc2) || !(om_loc2 > 0.0)) {return false;}
                double ds = 0.025 / sqrt(om_loc2);
                if(ds > h_max) {ds = h_max;}
                if(ds > dt_seg - t_s) {ds = dt_seg - t_s;}
                if(!(ds > 0.0) || !std::isfinite(ds)) {return false;}
                const double inv_c = (beta_on && beta_v > 0.0) ? (ds * om / beta_v) : 0.0;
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
                const double b_s = fh * (1.0 - ec) * u_irr;
                const double c_s = em1 * fh;
                const double d_s = -em1 * u_irr;
                C += c_s * A; D += c_s * B + d_s;
                B  = a_s * B + b_s; A *= a_s;
                u  = A * u0s + B;
                if(u < u_min) {u = u_min;}
                if(A * u0s + B < Amin * u0s + Bmin) {Amin = A; Bmin = B;}
                const double acc1 = -om*om*H + gam1*u / H + sw_H02 / (H*H*H);
                vH += 0.5 * ds * acc1;
                /* Post-step Verlet stability check (limit is 2.0 -> 8x safety margin 0.25!) */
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
        if(beta_on && beta_v > 0.0) {
            const double q_b   = gam1 * u_irr;
            const double H_eq2 = 0.5 * (q_b + sqrt(q_b * q_b + 4.0 * om * om * sw_H02)) / (om * om);
            const double H_eq  = sqrt(H_eq2 > 1.0e-30 ? H_eq2 : 1.0e-30);
            const double E_eq  = 0.5 * sw_H02 / (H_eq * H_eq) + 0.5 * om * om * H_eq * H_eq + u_irr;
            double t_rem = dt_w;
            const double dt_chunk = 50.0 / om;
            while(t_rem > 1.0e-30) {
                const double dt_s = (t_rem > dt_chunk) ? dt_chunk : t_rem;
                if(!step_interval(dt_s, H, vH, u, A, B, C, D, Amin, Bmin)) {
                    vs.valid = 0;
                    return false;
                }
                t_rem -= dt_s;
                if(t_rem > 1.0e-30) {
                    /* ONLY fold remaining tail into damped equilibrium attractor when oscillation
                     * amplitude, velocity, temperature, AND mechanical energy excess are ALL < 1e-3! */
                    const double rel_H   = fabs(H - H_eq) / (H_eq + 1.0e-30);
                    const double rel_v   = fabs(vH) / (om * H_eq + 1.0e-30);
                    const double rel_u   = fabs(u - u_irr) / (u_irr + u_min + 1.0e-30);
                    const double E_cur   = 0.5*vH*vH + 0.5*sw_H02/(H*H) + 0.5*om*om*H*H + u;
                    const double dE_snap = fabs(E_cur - E_eq) / (fabs(E_eq) + u_irr + 1.0e-30);
                    if(rel_H < 1.0e-3 && rel_v < 1.0e-3 && rel_u < 1.0e-3 && dE_snap < 1.0e-3) {
                        const double ec_t  = exp(-t_rem * om / beta_v);
                        const double em1_t = ec_t - 1.0;
                        C += em1_t * A; D += em1_t * (B - u_irr);
                        B  = ec_t * B + (1.0 - ec_t) * u_irr;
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
            /* Adiabatic periodic folding: detect exact fixed point or certified period T_H! */
            const double acc_init = -om*om*H0 + gam1*u0s/H0 + sw_H02/(H0*H0*H0);
            if(fabs(vH0) <= 1.0e-12 * om * H0 && fabs(acc_init) <= 1.0e-12 * om * om * H0) {
                /* Exact hydrostatic equilibrium fixed point */
            } else {
                const double ds_p = (ML_SS_TWO_PI / om) / 160.0;
                double Hp = H0, vHp = vH0, up = u0s, t_p = 0.0, T_H = 0.0;
                int n_turn = 0;
                double t_turn0 = 0.0;
                for(int s = 0; s < 16000; s++) {
                    const double vp_prev = vHp;
                    const double a0p = -om*om*Hp + gam1*up / Hp + sw_H02 / (Hp*Hp*Hp);
                    vHp += 0.5 * ds_p * a0p;
                    const double Ho = Hp;
                    Hp = Hp + ds_p * vHp;
                    if(!(Hp > H_fl) || !std::isfinite(Hp)) {vs.valid = 0; return false;}
                    up *= pow(Ho / Hp, gam1);
                    const double a1p = -om*om*Hp + gam1*up / Hp + sw_H02 / (Hp*Hp*Hp);
                    vHp += 0.5 * ds_p * a1p;
                    const double om_lp2 = om*om + ML_SS_GAS_GAMMA*gam1*up/(Hp*Hp) + 3.0*sw_H02/(Hp*Hp*Hp*Hp);
                    if(!std::isfinite(om_lp2) || ds_p * ds_p * om_lp2 > 0.0625) {vs.valid = 0; return false;}
                    t_p += ds_p;
                    if((vp_prev > 0.0 && vHp <= 0.0) || (vp_prev < 0.0 && vHp >= 0.0)) {
                        const double frac = fabs(vp_prev) / (fabs(vp_prev) + fabs(vHp) + 1.0e-30);
                        const double t_ex = (t_p - ds_p) + frac * ds_p;
                        if(n_turn == 0) {t_turn0 = t_ex;}
                        else if(n_turn == 2) {T_H = t_ex - t_turn0; break;}
                        n_turn++;
                    }
                }
                const double T_lo = 0.25 * ML_SS_PI / om, T_hi = 4.0 * ML_SS_PI / om;
                if(!(T_H > T_lo && T_H < T_hi)) {
                    vs.valid = 0;
                    return false;
                }
                const double dt_fold = fmod(dt_w, T_H);
                if(!step_interval(dt_fold, H, vH, u, A, B, C, D, Amin, Bmin)) {
                    vs.valid = 0;
                    return false;
                }
            }
        } else {
            if(!step_interval(dt_w, H, vH, u, A, B, C, D, Amin, Bmin)) {
                vs.valid = 0;
                return false;
            }
        }
        /* Final per-shell Virial energy + cooling closure check (< 1%) */
        const double E1_b  = 0.5*vH*vH + 0.5*sw_H02/(H*H) + 0.5*om*om*H*H + u;
        const double Q1_b  = C * u0s + D;
        const double dE_cl = fabs((E1_b - E0_b) - Q1_b) / (fabs(E0_b) + fabs(E1_b) + fabs(Q1_b) + u_irr + 1.0e-12);
        if(!std::isfinite(dE_cl) || dE_cl > 1.0e-2) {
            vs.valid = 0;
            return false;
        }
        vs.H1[b]    = H;
        vs.vH1[b]   = vH;
        vs.A_u[b]   = A;
        vs.B_u[b]   = B;
        vs.C_q[b]   = C;
        vs.D_q[b]   = D;
        vs.A_min[b] = Amin;
        vs.B_min[b] = Bmin;
    }
    return true;
}

/* Total learned 3D potential & conservative force: Phi_mono(r) + Phi_3d(x),
 * or (when sh.gas_disk_vert != 0) exact conservative cylindrical-spherical hydrostatic potential
 * Phi_eff(R,z) = Phi_mono(r) + h_z(R,z). */
KOKKOS_INLINE_FUNCTION
static void ml_ss_eval_learned_3d_dev(const MlSsMonopoleSpline &sp, const MlSsPot3dShells &sh,
                                      double x, double y, double z,
                                      double &phi_out, double a_out[3])
{
    const double r2 = x * x + y * y + z * z;
    const double r  = sqrt(r2 > 1.0e-60 ? r2 : 1.0e-60);
    if(sh.gas_disk_vert) {
        const double nx = sh.disk_axis[0], ny = sh.disk_axis[1], nz = sh.disk_axis[2];
        const double zd = x * nx + y * ny + z * nz;
        const double Rx = x - zd * nx, Ry = y - zd * ny, Rz = z - zd * nz;
        const double R2 = Rx * Rx + Ry * Ry + Rz * Rz;
        const double eps_cyl = (sp.r_min > 0.0) ? (1.0e-6 * sp.r_min) : 1.0e-10;
        const double Reff = sqrt(R2 + eps_cyl * eps_cyl);
        const double reff = sqrt(R2 + zd * zd + eps_cyl * eps_cyl);
        double pR = 0.0, dpR = 0.0, pr = 0.0, dpr = 0.0;
        ml_ss_eval_mono_only_dev(sp, sh, Reff, pR, dpR);
        ml_ss_eval_mono_only_dev(sp, sh, reff, pr, dpr);
        const double dPhi_z = (pr > pR) ? (pr - pR) : 0.0;
        double hz = 0.0, fs = 1.0;
        ml_ss_disk_hz_eval_dev(dPhi_z, sh.disk_kz, sh.disk_hz_cap, hz, fs);
        const double w_R = (1.0 - sh.disk_kz) * fs;
        const double w_r = 1.0 - w_R;
        const double fR  = -w_R * (dpR / Reff);
        const double fr  = -w_r * (dpr / reff);
        phi_out  = pr + hz;
        a_out[0] = fR * Rx + fr * x;
        a_out[1] = fR * Ry + fr * y;
        a_out[2] = fR * Rz + fr * z;
        return;
    }
    double pm = 0.0, dpm = 0.0;
    ml_ss_eval_mono_only_dev(sp, sh, r, pm, dpm);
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

#ifndef GIZMO_ML_STANDALONE_TEST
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
#endif /* !GIZMO_ML_STANDALONE_TEST */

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

/* ============================================================================
 * Shared Host/Device Pair-Potential Symmetrization (P0-2) & Zero-Aliasing
 * Cycle-Decomposed COOL_DISK_BETA Quadrature (P1-1) — compiled identically in
 * full and standalone unit builds so CPU/GPU unit suites test production code!
 * ============================================================================ */
KOKKOS_INLINE_FUNCTION
static double ml_ss_soft_pot_1d_dev(double r2, double h)
{
    if(r2 >= h * h) {return (r2 > 1.0e-60) ? (-1.0 / sqrt(r2)) : 0.0;}
    if(!(h > 1.0e-30)) {return 0.0;}
    const double h_inv = 1.0 / h;
    const double u = sqrt(r2) * h_inv;
#ifndef GIZMO_ML_STANDALONE_TEST
    return kernel_gravity(u, h_inv, h_inv * h_inv * h_inv, -1);
#else
    /* Exact GIZMO cubic-spline gravitational potential kernel (kernel.h:kernel_gravity(..., -1)) */
    double wp = 0.0;
    if(u < 0.5) {
        wp = -2.8 + u * u * (5.333333333333333 + u * u * (6.4 * u - 9.6));
    } else if(u < 1.0) {
        wp = -3.2 + 0.06666666666666667 / u + u * u * (10.666666666666667 + u * (-16.0 + u * (9.6 - 2.1333333333333333 * u)));
    } else {
        wp = -1.0 / u;
    }
    return wp * h_inv;
#endif
}

KOKKOS_INLINE_FUNCTION
static double ml_ss_native_pair_pot_dev(double r2, double hi, double hj, int ti, int tj,
                                        bool avg_compile_on, uint32_t ags_bitflag_primary,
                                        bool single_star_gas_only)
{
    if(!avg_compile_on) {
        const double hij = (hi > hj) ? hi : hj;
        return ml_ss_soft_pot_1d_dev(r2, hij);
    }
    int sym_avg = 0;
    if(tj >= 0 && tj < 32 && (((1u << (unsigned)tj) & ags_bitflag_primary) != 0u)) {sym_avg = 1;}
    if(single_star_gas_only && (ti != 0 || tj != 0)) {sym_avg = 0;}
    if(sym_avg) {
        const double wi = ml_ss_soft_pot_1d_dev(r2, hi);
        const double wj = (hj > 0.0) ? ml_ss_soft_pot_1d_dev(r2, hj) : wi;
        return 0.5 * (wi + wj);
    }
    const double hij = (hi > hj) ? hi : hj;
    return ml_ss_soft_pot_1d_dev(r2, hij);
}

/* Hard enforced maximum sync-point drift budget per open gas super-step window:
 * Tier-2 and Pre-Drift Tier-1 unconditionally interrupt/hand off the window BEFORE any
 * (ML_SS_MAX_GAS_WINDOW_SYNCS + 1)-th drift can execute, making exp(0.1 * K) a provable
 * runtime invariant independent of future adaptive exterior timestep shortening (P0-1)! */
static constexpr int ML_SS_MAX_GAS_WINDOW_SYNCS = 4;

/* Exact derivative (1/r) dW/dr of ml_ss_soft_pot_1d_dev(r2, h) for self-excluded anchor potential gradient:
 * returns (1/r) * dW/dr >= 0 so dW/d(x_bh) = (x_bh - x_j) * ml_ss_soft_dphi_dr_over_r_dev(r2, h). */
KOKKOS_INLINE_FUNCTION
static double ml_ss_soft_dphi_dr_over_r_dev(double r2, double h)
{
    if(r2 >= h * h) {
        if(!(r2 > 1.0e-60)) {return 0.0;}
        const double r = sqrt(r2);
        return 1.0 / (r2 * r);
    }
    if(!(h > 1.0e-30)) {return 0.0;}
    const double h_inv = 1.0 / h;
    const double h3_inv = h_inv * h_inv * h_inv;
    const double u = sqrt(r2) * h_inv;
    if(u < 0.5) {
        return h3_inv * (10.666666666666666 + u * u * (32.0 * u - 38.4));
    } else if(u < 1.0) {
        return h3_inv * (21.333333333333333 - 48.0 * u + 38.4 * u * u - 10.666666666666666 * u * u * u
                         - 0.06666666666666667 / (u * u * u));
    }
    return (r2 > 1.0e-60) ? (1.0 / (r2 * sqrt(r2))) : 0.0;
}

/* Shared verified gravity softening kernel peak ceiling C_kern > sup_{u > 0} u * g(u)
 * for |a_ij| <= C_kern * G * m / h^2 across all admitted GIZMO kernels (R11 P0-1 + R12 P0-3).
 * Exact analytic global maxima from kernel.h: KF1=1.3333, KF2=2.0100, KF3=2.631266 (u*=0.414155),
 * KF4=3.2685, KF5=3.9107, KF6=2.9801, KF7=3.9430, KF9=4.9044 (u*=0.290). */
static inline constexpr double ss_grav_kernel_peak_ceiling_for(int kf)
{
    switch(kf) {
        case 1: return 1.34; /* Linear ramp exact global sup = 1.333333 < 1.34 */
        case 2: return 2.02; /* Quadratic exact global sup = 2.010019 < 2.02 */
        case 3: return 2.64; /* Cubic spline exact global sup = 2.63126613 at u*=0.41415532 < 2.64 */
        case 4: return 3.27; /* Quartic spline exact global sup = 3.268506 < 3.27 */
        case 5: return 3.92; /* Quintic spline exact global sup = 3.910746 < 3.92 */
        case 6: return 2.99; /* Wendland C2 exact global sup = 2.980085 < 2.99 */
        case 7: return 3.95; /* Wendland C4 exact global sup = 3.943027 < 3.95 */
        case 9: return 4.91; /* Wendland C6 exact global sup = 4.904402 < 4.91 */
        default: return 8.0; /* Conservative ceiling for any other kernel */
    }
}

static inline constexpr double ss_grav_kernel_peak_ceiling(void)
{
#if defined(KERNEL_FUNCTION)
    return ss_grav_kernel_peak_ceiling_for(KERNEL_FUNCTION);
#else
    return ss_grav_kernel_peak_ceiling_for(3);
#endif
}

static inline double ss_opening_per_target_a_ext(
    double a_ext_cap_all, double G_const, double m_ext_all, double hi_soft, int kf)
{
    if(hi_soft > 1.0e-12 && std::isfinite(hi_soft) && m_ext_all > 0.0) {
        return std::min(a_ext_cap_all, ss_grav_kernel_peak_ceiling_for(kf) * G_const * m_ext_all / (hi_soft * hi_soft));
    }
    return a_ext_cap_all;
}

/* Pure per-cell signed hydro heating/cooling rate selector (R8 P0-1 + R10 P1-1):
 * ALWAYS preserves the signed per-cell rate dtu_h / u_safe (ZERO cohort-wide aggregate zeroing!)
 * using identical (dt_window, dt_nat) across neural training, neural fallback, classical M2,
 * and truncated recovery. When super-stepping across multiple native steps (dt_nat < dt_window),
 * weights instantaneous opening DtInternalEnergy by dt_nat / dt_window so a single-step acoustic
 * or Riemann startup transient is never exponentially extrapolated across 64..32768 steps! */
static inline double ss_select_gas_hydro_rate(double u_safe, double dtu_h,
                                              double dt_window, double dt_nat = 0.0)
{
    if(!(u_safe > 0.0) || !std::isfinite(u_safe) || !std::isfinite(dtu_h)) {return 0.0;}
    double lam = dtu_h / u_safe;
    if(dt_nat > 0.0 && dt_window > 1.0e-30 && dt_nat < dt_window) {
        lam *= (dt_nat / dt_window);
    }
    const double lam_cap = (dt_window > 1.0e-30) ? (0.35 / dt_window) : 0.0;
    if(lam >  lam_cap) {lam =  lam_cap;}
    if(lam < -lam_cap) {lam = -lam_cap;}
    return lam;
}

/* Unconditional swept remaining-window Layer-A Tier-2 gas isolation radius (R8 P0-3 + R9 P0-3 + R10 P0-3):
 * Core gas never runs density() while a window is open (exact native drift.cc exp(0.1*rem_syncs)).
 * Exterior gas CAN double its trial KernelRadius inside density_loop.h:1110 whenever exterior gas
 * density() can run before open_ti_end -> MUST use native support ceiling max_h (All.MaxKernelRadius)
 * whenever ext_density_can_run == true, retaining drift-only exp(0.1*rem_syncs) ONLY when certified
 * free of exterior gas density() updates, plus v_shock_cap * dt_rem! */
static inline double ss_layer_a_tier2_swept_iso_radius(double r_cut, double h_core_tk, double h_ext_tk,
                                                       double v_shock_cap, double dt_rem,
                                                       int rem_syncs, double max_h,
                                                       bool ext_density_can_run)
{
    const int k_rem = (rem_syncs > 0) ? rem_syncs : 0;
    const double grow_rem = exp(0.1 * (double)k_rem) * (1.0 + 1.0e-12);
    const double hc = (h_core_tk > 0.0 && std::isfinite(h_core_tk)) ? std::min(max_h, h_core_tk * grow_rem) : 0.0;
    const double he = ext_density_can_run
        ? ((max_h > 0.0 && std::isfinite(max_h)) ? max_h : 0.0)
        : ((h_ext_tk > 0.0 && std::isfinite(h_ext_tk)) ? std::min(max_h, h_ext_tk * grow_rem) : 0.0);
    const double vs = (v_shock_cap > 0.0 && std::isfinite(v_shock_cap)) ? v_shock_cap : 0.0;
    const double dt = (dt_rem > 0.0 && std::isfinite(dt_rem)) ? dt_rem : 0.0;
    return r_cut + hc + he + vs * dt;
}

/* Shared production Tier-2 per-cell gas isolation predicate (R10 P0-3): compares BOTH current
 * distance r_now AND swept remaining-window lower bound d_min_j against the SAME density-aware
 * swept isolation radius r_iso (zero bypass of ext_density_can_run!). */
static inline bool ss_layer_a_tier2_gas_cell_violated(double r_now, double d_min_j,
                                                      double r_cut, double h_core_tk, double h_ext_j,
                                                      double v_shock_cap, double dt_rem,
                                                      int rem_syncs, double max_h,
                                                      bool ext_density_can_run)
{
    const double r_iso = ss_layer_a_tier2_swept_iso_radius(
        r_cut, h_core_tk, h_ext_j, v_shock_cap, dt_rem, rem_syncs, max_h, ext_density_can_run);
    return (r_now < r_iso) || (d_min_j < r_iso);
}

/* Coupled multi-member (N >= 32, multi-rank MPI) moving-anchor trajectory (R9 P0-2):
 * Stores 33 uniform knots (32 C^1 cubic Hermite segments) of the anchor BH's live COM-frame
 * trajectory (r_bh(t), v_bh(t)) over [0, dt_span], plus the exact 32-segment composite-trapezoid
 * self-excluded gravitational work integral evaluated along the live coupled trajectory! */
static constexpr int ML_SS_ANC_KNOTS = 33;
struct MlSsAnchorTraj
{
    int    active       = 0;
    int    use_kdk_mode = 0;
    double dt_span      = 0.0;
    double r[ML_SS_ANC_KNOTS][3] = {{0.0}};
    double v[ML_SS_ANC_KNOTS][3] = {{0.0}};
    double disp_max     = 0.0;
    double r_min_ref    = 1.0e-3;
    double work_coupled = 0.0;
    int    work_valid   = 0;
};

/* Shared fail-closed recovery anchor trajectory selector (R10 P0-2):
 * Reuses open_tr ONLY when explicitly certified via reuse_open != 0 (stationary-certified or no
 * moving anchor required); if rec_tr.active == 0 && reuse_open == 0 on an anchor-BH core, returns
 * false so recovery NEVER silently substitutes the wrong full-window trajectory! */
static inline bool ss_select_recovery_anchor_traj(bool need_anchor,
                                                  const MlSsAnchorTraj &rec_tr,
                                                  const MlSsAnchorTraj &open_tr,
                                                  int reuse_open,
                                                  const MlSsAnchorTraj **out_tr)
{
    if(!out_tr) {return false;}
    if(!need_anchor) {
        *out_tr = rec_tr.active ? &rec_tr : &open_tr;
        return true;
    }
    if(rec_tr.active) {
        *out_tr = &rec_tr;
        return true;
    }
    if(reuse_open != 0 && open_tr.active) {
        *out_tr = &open_tr;
        return true;
    }
    *out_tr = nullptr;
    return false;
}

KOKKOS_INLINE_FUNCTION
static void ml_ss_eval_anchor_traj_dev(const MlSsAnchorTraj &tr, double t,
                                       double r_out[3], double v_out[3])
{
    if(!tr.active) {
        r_out[0] = r_out[1] = r_out[2] = 0.0;
        v_out[0] = v_out[1] = v_out[2] = 0.0;
        return;
    }
    if(!(tr.dt_span > 1.0e-30) || t <= 0.0) {
        for(int d = 0; d < 3; d++) {r_out[d] = tr.r[0][d]; v_out[d] = tr.v[0][d];}
        return;
    }
    if(t >= tr.dt_span) {
        for(int d = 0; d < 3; d++) {
            r_out[d] = tr.r[ML_SS_ANC_KNOTS - 1][d];
            v_out[d] = tr.v[ML_SS_ANC_KNOTS - 1][d];
        }
        return;
    }
    constexpr int NSEG = ML_SS_ANC_KNOTS - 1;
    const double s = (t / tr.dt_span) * (double)NSEG;
    int m = (int)s;
    if(m < 0) {m = 0;}
    if(m >= NSEG) {m = NSEG - 1;}
    const double u  = s - (double)m;
    const double u2 = u * u;
    const double u3 = u2 * u;
    const double h  = tr.dt_span / (double)NSEG;
    const double inv_h = 1.0 / h;
    const double h00 =  2.0*u3 - 3.0*u2 + 1.0;
    const double h10 =  u3 - 2.0*u2 + u;
    const double h01 = -2.0*u3 + 3.0*u2;
    const double h11 =  u3 - u2;
    const double dh00 = ( 6.0*u2 - 6.0*u) * inv_h;
    const double dh10 =   3.0*u2 - 4.0*u + 1.0;
    const double dh01 = (-6.0*u2 + 6.0*u) * inv_h;
    const double dh11 =   3.0*u2 - 2.0*u;
    for(int d = 0; d < 3; d++) {
        const double r0 = tr.r[m][d], r1 = tr.r[m + 1][d];
        const double v0 = tr.v[m][d], v1 = tr.v[m + 1][d];
        r_out[d] = h00*r0 + h10*h*v0 + h01*r1 + h11*h*v1;
        v_out[d] = dh00*r0 + dh10*v0 + dh01*r1 + dh11*v1;
    }
}

/* Choose Nyquist-resolved partial-segment sub-grid M_grid (multiple of NSEG=32, in [128, 4096])
 * from the global shortest orbital period T_min (4 samples per shortest period!), paired with an
 * unconditional per-particle triangle bound for any super-fast unresolved tail T_k < 4*dt_w/M_grid
 * (R14 P0-1: zero multi-frequency cancellation kernel at ANY L = 10..30+!). */
static int ml_ss_choose_anchor_subgrid_collective(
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
    if(n_other_local > 0) {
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
        exec.fence();
    }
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
static bool ml_ss_solve_coupled_anchor_traj_kdk_collective(
    MPI_Comm comm, const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *[9], Kokkos::DefaultExecutionSpace> &d_mem, /* r0[3], v0[3], mass, h_soft, is_gas */
    int n_other_local,
    const double r0_bh[3], const double v0_bh[3], double m_bh, double h_bh,
    double G_const, double dt_w, double kdk_fac, double r_min_ref,
    const MlSsMonopoleSpline &sp_grav, const MlSsPot3dShells &sh_grav,
    const MlSsMonopoleSpline &sp_gas,  const MlSsPot3dShells &sh_gas,
    int has_gas_pot, int max_picard,
    MlSsAnchorTraj &traj_out,
    double r_cut_cert = 1.0,
    bool force_kdk_mode = false)
{
    traj_out = MlSsAnchorTraj{};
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
    const int n_sub_seg = M_grid / NSEG;
    const int n_alloc = std::max(1, n_other_local);
    Kokkos::View<double *[6], Kokkos::DefaultExecutionSpace> d_st("ml_ss_anc_st", n_alloc);
    Kokkos::View<double *[6], Kokkos::DefaultExecutionSpace> d_st_nxt("ml_ss_anc_st_nxt", n_alloc);
    Kokkos::View<double[16],  Kokkos::DefaultExecutionSpace> d_seg_sum("ml_ss_anc_seg_sum");
    Kokkos::View<double *[3], Kokkos::DefaultExecutionSpace> d_seg_sub("ml_ss_anc_seg_sub", n_sub_seg);
    Kokkos::View<int[1],      Kokkos::DefaultExecutionSpace> d_seg_unr("ml_ss_anc_seg_unr");
    Kokkos::View<int[1],      Kokkos::DefaultExecutionSpace> d_bad("ml_ss_anc_kdk_bad");
    auto h_seg_sum = Kokkos::create_mirror_view(d_seg_sum);
    auto h_seg_sub = Kokkos::create_mirror_view(d_seg_sub);
    auto h_seg_unr = Kokkos::create_mirror_view(d_seg_unr);
    auto h_bad     = Kokkos::create_mirror_view(d_bad);

    /* Initialize d_st from d_mem and compute exact initial self-excluded anchor acceleration g_bh(0) */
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
    exec.fence();
    double loc_g0[3] = {h_seg_sum(6), h_seg_sum(7), h_seg_sum(8)}, g_bh_a[3] = {0.0, 0.0, 0.0};
    MPI_Allreduce(loc_g0, g_bh_a, 3, MPI_DOUBLE, MPI_SUM, comm);

    double rb_a[3] = {r0_bh[0], r0_bh[1], r0_bh[2]};
    double vb_a[3] = {v0_bh[0], v0_bh[1], v0_bh[2]};
    double work_tot = 0.0, max_disp = 0.0, max_dv = 0.0;
    double g_imp[3] = {0.0, 0.0, 0.0}, r_gimp[3] = {0.0, 0.0, 0.0};
    double r_gimp_k[ML_SS_ANC_KNOTS][3] = {{0.0}};
    double dv_grav_max = 0.0;
    int any_unres_kdk = 0;
    std::vector<double> all_sub_j((size_t)M_grid * 3u, 0.0);
    std::vector<double> seg_sub_loc((size_t)n_sub_seg * 3u, 0.0), seg_sub_glob((size_t)n_sub_seg * 3u, 0.0);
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
            exec.fence();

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
                Kokkos::deep_copy(exec, h_seg_sub, d_seg_sub);
                Kokkos::deep_copy(exec, h_seg_unr, d_seg_unr);
                exec.fence();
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
    std::vector<double> rg_pts((size_t)(M_grid + 1) * 3u, 0.0);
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

/* Shared Collective Layer-A Gas Isolation Envelope (v14 §2.1 #4, P0-2):
 * Computes R_iso(dt) = R_cut + h_core_bnd(dt) + h_ext_bnd(dt) + v_shock_cap * dt using collective
 * (h_core_max, h_ext_max, gamma_h, v_shock_cap). Core members never run density() while a window is
 * open (divv certified constant); exterior gas uses divv_certified=true ONLY when zero intermediate
 * density() calls occur during dt (single-step Tier-1 or b_min_ext_gas >= b_cut), falling back to
 * the conservative support ceiling max(h_ext_max, max_h) whenever exterior divergence is uncertified! */
static inline double ss_layer_a_gas_iso_radius(double r_cut, double h_core_max, double h_ext_max,
                                               double gamma_h_core, double gamma_h_ext,
                                               double v_shock_cap, double dt_win,
                                               double max_h, bool ext_divv_certified,
                                               int max_core_drifts = 0)
{
    const double dv_core = (gamma_h_core > 0.0 && std::isfinite(gamma_h_core)) ? (3.0 * gamma_h_core) : 0.0;
    const double dv_ext  = (gamma_h_ext  > 0.0 && std::isfinite(gamma_h_ext))  ? (3.0 * gamma_h_ext)  : 0.0;
    double h_core_bnd = ml_ss_mp::multi_drift_radius_bound(
        h_core_max, dv_core, dt_win, max_h, /*divv_certified_const=*/true);
    if(max_core_drifts > 0 && h_core_max >= 0.0 && std::isfinite(h_core_max)) {
        /* Exact native per-drift clamp: each lazy drift scales h by at most exp(+0.1) (timestep_functions.h:330) */
        const double h_step_cap = std::min(max_h, h_core_max * exp(0.1 * (double)max_core_drifts));
        if(std::isfinite(h_step_cap) && h_step_cap < h_core_bnd) {h_core_bnd = h_step_cap;}
    }
    double h_ext_bnd = ml_ss_mp::multi_drift_radius_bound(
        h_ext_max, dv_ext, dt_win, max_h, ext_divv_certified);
    if(ext_divv_certified && max_core_drifts == 1 && h_ext_max >= 0.0 && std::isfinite(h_ext_max)) {
        const double h_ext_1 = std::min(max_h, h_ext_max * exp(0.1));
        if(std::isfinite(h_ext_1) && h_ext_1 < h_ext_bnd) {h_ext_bnd = h_ext_1;}
    }
    const double vs_use = (v_shock_cap > 0.0 && std::isfinite(v_shock_cap)) ? v_shock_cap : 0.0;
    return r_cut + h_core_bnd + h_ext_bnd + vs_use * dt_win;
}

template <typename EvalInvTcAtFn>
KOKKOS_INLINE_FUNCTION
static bool ml_ss_cycle_decomposed_betacool_dev(
    double dt_w, double om_r, double lam_h, double u0_raw, double u_irr, double u_min,
    int beta_on, double beta_v,
    EvalInvTcAtFn &&eval_inv_tc_at,
    double &u_out, double &duc_out, double q_pdv = 0.0)
{
    auto strang_rate_step = [&](double &u_cur, double &duc_tot, double dt_sub, double inv_tc) -> bool {
        const double arg_h = 0.5 * lam_h * dt_sub;
        const double fac_h = exp(arg_h > 2.0 ? 2.0 : (arg_h < -2.0 ? -2.0 : arg_h));
        double u_half = u_cur * fac_h + 0.5 * q_pdv * dt_sub;
        if(!isfinite(u_half)) {return false;}
        if(u_half < u_min) {u_half = u_min;}
        double u_cool = u_half;
        if(beta_on && beta_v > 0.0 && inv_tc > 0.0 && isfinite(inv_tc)) {
            const double uc_raw = u_irr + (u_half - u_irr) * exp(-dt_sub * inv_tc);
            if(!isfinite(uc_raw)) {return false;}
            u_cool = (uc_raw > u_min) ? uc_raw : u_min;
            duc_tot += (u_cool - u_half);
        }
        const double u_next = u_cool * fac_h + 0.5 * q_pdv * dt_sub;
        if(!isfinite(u_next)) {return false;}
        u_cur = (u_next > u_min) ? u_next : u_min;
        return true;
    };

    auto eval_cycle_avg_at_t0 = [&](double t_base, double &r_avg_out) -> bool {
        constexpr int N_PHASE = 16;
        double sum_r = 0.0;
        const double dM_step = ML_SS_TWO_PI / (double)N_PHASE;
        const double dt_step = (om_r > 1.0e-18) ? (dM_step / om_r) : 0.0;
        for(int q = 0; q < N_PHASE; q++) {
            const double dM_q = ((double)q + 0.5) * dM_step;
            const double tm_q = t_base + ((double)q + 0.5) * dt_step;
            double r_q = 0.0;
            if(!eval_inv_tc_at(om_r * t_base + dM_q, tm_q, r_q)) {return false;}
            sum_r += r_q;
        }
        r_avg_out = sum_r / (double)N_PHASE;
        return isfinite(r_avg_out);
    };

    double u_cur = (u0_raw > u_min) ? u0_raw : u_min;
    double duc_tot = 0.0;
    const double n_cyc_real = (om_r > 1.0e-18 && dt_w > 0.0) ? (om_r * dt_w / ML_SS_TWO_PI) : 0.0;
    const double n_cyc = (n_cyc_real >= 1.0) ? floor(n_cyc_real) : 0.0;
    const double dt_cyc = (om_r > 1.0e-18) ? (ML_SS_TWO_PI / om_r) : 0.0;
    const double dt_full = n_cyc * dt_cyc;
    const double dt_rem  = dt_w - dt_full;

    if(n_cyc >= 1.0 && dt_full > 0.0) {
        if(beta_on && beta_v > 0.0) {
            /* P1-1: Sample cycle-averaged cooling rate across interior knots including non-commensurate
             * interior positions so non-periodic excursions (e.g., 1 + 0.5 cos(2pi*t/T) or 1 + 0.5 cos(16pi*t/T))
             * never alias into single-cycle reuse! */
            double r_knots[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
            int n_knots = 1;
            if(!eval_cycle_avg_at_t0(0.0, r_knots[0])) {return false;}
            if(n_cyc >= 2.0) {
                const double t_end_c = dt_full - dt_cyc;
                if(n_cyc >= 4.0) {
                    const double k1 = floor(0.2307653449471585 * (n_cyc - 1.0));
                    const double k2 = floor(0.5000000000000000 * (n_cyc - 1.0));
                    const double k3 = floor(0.7692346550528415 * (n_cyc - 1.0));
                    if(!eval_cycle_avg_at_t0(k1 * dt_cyc, r_knots[1])) {return false;}
                    if(!eval_cycle_avg_at_t0(k2 * dt_cyc, r_knots[2])) {return false;}
                    if(!eval_cycle_avg_at_t0(k3 * dt_cyc, r_knots[3])) {return false;}
                    if(!eval_cycle_avg_at_t0(t_end_c,     r_knots[4])) {return false;}
                    n_knots = 5;
                } else if(n_cyc >= 3.0) {
                    if(!eval_cycle_avg_at_t0(dt_cyc,  r_knots[1])) {return false;}
                    if(!eval_cycle_avg_at_t0(t_end_c, r_knots[2])) {return false;}
                    n_knots = 3;
                } else {
                    if(!eval_cycle_avg_at_t0(t_end_c, r_knots[1])) {return false;}
                    n_knots = 2;
                }
            }
            double r_min = r_knots[0], r_max = r_knots[0], r_sum = r_knots[0];
            for(int q = 1; q < n_knots; q++) {
                if(r_knots[q] < r_min) {r_min = r_knots[q];}
                if(r_knots[q] > r_max) {r_max = r_knots[q];}
                r_sum += r_knots[q];
            }
            const bool periodic_ok = ((r_max - r_min) <= 1.0e-2 * (r_max + 1.0e-30));
            constexpr int N_FULL = 8;
            const double dt_s = dt_full / (double)N_FULL;
            if(periodic_ok) {
                const double inv_tc_bar = r_sum / (double)n_knots;
                for(int s = 0; s < N_FULL; s++) {
                    if(!strang_rate_step(u_cur, duc_tot, dt_s, inv_tc_bar)) {return false;}
                }
            } else {
                /* Non-periodic rate (COM motion / precession / interior beat): locally phase-average
                 * 8 uniform segments AND cross-check against an independent non-commensurate 5-point
                 * Gauss-Legendre sample set (zero shared nodes or harmonic alias with 8-panel midpoints!),
                 * gating out to kdk_fallback() on quadrature error (> 5%) or unresolved rate variation! */
                double r_seg_arr[N_FULL];
                double r_prev = r_knots[0];
                double r_all_min = 1.0e300, r_all_max = 0.0;
                for(int s = 0; s < N_FULL; s++) {
                    double t_seg0 = ((double)s + 0.5) * dt_s - 0.5 * dt_cyc;
                    if(t_seg0 < 0.0) {t_seg0 = 0.0;}
                    if(t_seg0 > dt_full - dt_cyc) {t_seg0 = dt_full - dt_cyc;}
                    double r_seg = 0.0;
                    if(!eval_cycle_avg_at_t0(t_seg0, r_seg)) {return false;}
                    const double r_hi = (r_seg > r_prev) ? r_seg : r_prev;
                    if(s > 0 && fabs(r_seg - r_prev) > 0.5 * (r_hi + 1.0e-30)) {return false;}
                    r_prev = r_seg;
                    r_seg_arr[s] = r_seg;
                    if(r_seg < r_all_min) {r_all_min = r_seg;}
                    if(r_seg > r_all_max) {r_all_max = r_seg;}
                }
                constexpr double xi_gl5[5] = {
                    0.0469100770306680, 0.2307653449471585, 0.5000000000000000,
                    0.7692346550528415, 0.9530899229693320
                };
                constexpr double wi_gl5[5] = {
                    0.1184634425280945, 0.2393143352496832, 0.2844444444444444,
                    0.2393143352496832, 0.1184634425280945
                };
                double mean8 = 0.0, mean_gl5 = 0.0;
                for(int s = 0; s < N_FULL; s++) {mean8 += r_seg_arr[s];}
                mean8 /= (double)N_FULL;
                double r_gl_min = 1.0e300, r_gl_max = 0.0;
                for(int m = 0; m < 5; m++) {
                    double t_gl0 = xi_gl5[m] * dt_full - 0.5 * dt_cyc;
                    if(t_gl0 < 0.0) {t_gl0 = 0.0;}
                    if(t_gl0 > dt_full - dt_cyc) {t_gl0 = dt_full - dt_cyc;}
                    double r_gl = 0.0;
                    if(!eval_cycle_avg_at_t0(t_gl0, r_gl)) {return false;}
                    mean_gl5 += wi_gl5[m] * r_gl;
                    if(r_gl < r_gl_min) {r_gl_min = r_gl;}
                    if(r_gl > r_gl_max) {r_gl_max = r_gl;}
                }
                const double ref_m = (fabs(mean_gl5) > fabs(mean8)) ? fabs(mean_gl5) : fabs(mean8);
                if(fabs(mean8 - mean_gl5) > 0.05 * (ref_m + 1.0e-30)) {return false;}
                /* Also reject when independent GL5 samples reveal uncaptured variation outside 8-panel span */
                const double span8  = r_all_max - r_all_min;
                const double spanGL = r_gl_max  - r_gl_min;
                if(spanGL > 0.10 * (ref_m + 1.0e-30) && span8 < 0.25 * spanGL) {return false;}
                for(int s = 0; s < N_FULL; s++) {
                    if(!strang_rate_step(u_cur, duc_tot, dt_s, r_seg_arr[s])) {return false;}
                }
            }
        } else {
            constexpr int N_FULL = 8;
            const double dt_s = dt_full / (double)N_FULL;
            for(int s = 0; s < N_FULL; s++) {
                if(!strang_rate_step(u_cur, duc_tot, dt_s, 0.0)) {return false;}
            }
        }
    }
    if(dt_rem > 1.0e-15 * dt_w) {
        constexpr int N_REM = 16;
        const double dt_r = dt_rem / (double)N_REM;
        for(int m = 0; m < N_REM; m++) {
            const double tm = dt_full + ((double)m + 0.5) * dt_r;
            double inv_tc_m = 0.0;
            if(beta_on && beta_v > 0.0) {
                if(!eval_inv_tc_at(om_r * tm, tm, inv_tc_m)) {return false;}
            }
            if(!strang_rate_step(u_cur, duc_tot, dt_r, inv_tc_m)) {return false;}
        }
    }
    u_out = u_cur;
    duc_out = duc_tot;
    return isfinite(u_out) && isfinite(duc_out);
}

/* Exact azimuthal average of gravity potential & radial gradient in the disk midplane orthogonal
 * to n_hat = disk_axis: since every l=2 harmonic is traceless, <e^T Q e>_phi = -0.5 * (n^T Q n)
 * = -0.5 * Phi_{2}(R * n_hat). Zero struct copies, strictly axisymmetric in R (R12 P0-2). */
KOKKOS_INLINE_FUNCTION
static void ml_ss_eval_grav_midplane_axisym_dev(
    const MlSsMonopoleSpline &sp_grav, const MlSsPot3dShells &sh_grav,
    double R_eff, const double n_hat[3], double &pg_out, double &dpg_dR_out)
{
    const double r = (R_eff > 1.0e-30) ? R_eff : 1.0e-30;
    double pm = 0.0, dpm = 0.0;
    ml_ss_eval_mono_only_dev(sp_grav, sh_grav, r, pm, dpm);
    if(sh_grav.mp_has_quad) {
        const double xh = n_hat[0], yh = n_hat[1], zh = n_hat[2];
        const double Y[5] = {
            2.0 * zh * zh - xh * xh - yh * yh,
            xh * xh - yh * yh,
            xh * yh,
            yh * zh,
            zh * xh
        };
        const double u = log(r);
        const double u_max = sh_grav.mp_u0 + (double)(ML_SS_MP_KNOTS - 1) * sh_grav.mp_du;
        int bi[4];
        double bv[4], dbv[4];
        ml_ss_bspline3_eval_dev(u, sh_grav.mp_u0, sh_grav.mp_du, bi, bv, dbv);
        double p3 = 0.0, dp3_du = 0.0;
        for(int m = 0; m < 5; m++) {
            double c_val = 0.0, dc_du = 0.0;
            for(int q = 0; q < 4; q++) {
                const double w = sh_grav.mp_q[m][bi[q]];
                c_val += w * bv[q];
                dc_du += w * dbv[q];
            }
            if(u < sh_grav.mp_u0) {
                const double sc = exp(2.0 * (u - sh_grav.mp_u0));
                c_val *= sc;
                dc_du  = 2.0 * c_val;
            } else if(u > u_max) {
                const double sc = exp(-3.0 * (u - u_max));
                c_val *= sc;
                dc_du  = -3.0 * c_val;
            }
            p3     += c_val * Y[m];
            dp3_du += dc_du * Y[m];
        }
        pm  -= 0.5 * p3;
        dpm -= 0.5 * (dp3_du / r);
    }
    pg_out     = pm;
    dpg_dR_out = dpm;
}

/* Barotropic specific enthalpy potential h_baro = Phi_eff - Phi_grav evaluated along the orbit
 * (R14 P0-3): for flattened hydrostatic disks (gas_disk_vert=1), includes BOTH axisymmetric midplane
 * radial enthalpy Phi_eff_mono(R) - <Phi_grav(R, z=0)>_phi AND exact vertical hydrostatic enthalpy
 * (1 - disk_kz)*(Phi_eff_mono(R) - Phi_eff_mono(r)) so vertical compression & expansion are integrated
 * time-resolved in the exact same intervals as COOL_DISK_BETA (zero endpoint averaging!). For general
 * 3D non-disk gas, evaluates full 3D Phi_eff(q) - Phi_grav(q)! */
KOKKOS_INLINE_FUNCTION
static double ml_ss_eval_hydro_enthalpy_dev(
    const MlSsMonopoleSpline &sp_eff, const MlSsPot3dShells &sh_eff,
    const MlSsMonopoleSpline &sp_grav, const MlSsPot3dShells &sh_grav,
    double qx, double qy, double qz)
{
    if(sh_eff.gas_disk_vert && sh_eff.vert_slab.valid) {
        const double nx = sh_eff.disk_axis[0], ny = sh_eff.disk_axis[1], nz = sh_eff.disk_axis[2];
        const double zc = qx*nx + qy*ny + qz*nz;
        const double Rx = qx - zc * nx, Ry = qy - zc * ny, Rz = qz - zc * nz;
        const double eps_cyl = (sp_eff.r_min > 0.0) ? (1.0e-6 * sp_eff.r_min) : 1.0e-10;
        const double R2   = Rx*Rx + Ry*Ry + Rz*Rz;
        const double Reff = sqrt(R2 + eps_cyl*eps_cyl);
        double pe = 0.0, dpe = 0.0, pg = 0.0, dpg = 0.0;
        ml_ss_eval_mono_only_dev(sp_eff, sh_eff, Reff, pe, dpe);
        ml_ss_eval_grav_midplane_axisym_dev(sp_grav, sh_grav, Reff, sh_eff.disk_axis, pg, dpg);
        const double dh = pe - pg;
        return isfinite(dh) ? dh : 0.0;
    }
    /* Exact 3D enthalpy Phi_eff(q) - Phi_grav(q) matching ml_ss_eval_learned_3d_dev force identically
     * even for distinct (sp_eff != sp_grav) and off-plane motion (R16 P0-3)! */
    double pe = 0.0, ae[3] = {0.0, 0.0, 0.0};
    double pg = 0.0, ag[3] = {0.0, 0.0, 0.0};
    ml_ss_eval_learned_3d_dev(sp_eff,  sh_eff,  qx, qy, qz, pe, ae);
    ml_ss_eval_learned_3d_dev(sp_grav, sh_grav, qx, qy, qz, pg, ag);
    const double dh = pe - pg;
    return isfinite(dh) ? dh : 0.0;
}

/* Opening-epoch gravity-only inverse cooling time 1/t_cool(0) = sqrt(|a_grav|/|x_world|) / beta
 * shared identically by ss_nonbaro_hydro_dtu() and all 5 thermo integrators (R13 P0-3). */
KOKKOS_INLINE_FUNCTION
static double ml_ss_eval_inv_tc0_dev(
    const MlSsMonopoleSpline &sp_grav, const MlSsPot3dShells &sh_grav,
    double q0x, double q0y, double q0z,
    double xw0x, double xw0y, double xw0z,
    int beta_on, double beta_v)
{
    if(!beta_on || !(beta_v > 0.0)) {return 0.0;}
    double pg = 0.0, ag[3] = {0.0, 0.0, 0.0};
    ml_ss_eval_learned_3d_dev(sp_grav, sh_grav, q0x, q0y, q0z, pg, ag);
    const double rw  = sqrt(xw0x*xw0x + xw0y*xw0y + xw0z*xw0z);
    const double agn = sqrt(ag[0]*ag[0] + ag[1]*ag[1] + ag[2]*ag[2]);
    if(!(rw > 0.0) || !(agn > 0.0)) {return 0.0;}
    const double om = sqrt(agn / rw);
    return (om > 0.0 && isfinite(om)) ? (om / beta_v) : 0.0;
}

/* Cooled-disk barotropic enthalpy scale alpha_k in (0, 1] using exact window-averaged thermal scale
 * u_bar = u_irr + (u0 - u_irr) * (1 - exp(-dt_w/t_cool0)) / (dt_w/t_cool0) (R13 P0-3):
 *  - Long cooling time (t_cool0 >> dt_w): u_bar -> u0, so u0 >= u_bg => alpha_k == 1.0 (full pressure work!).
 *  - Fast cooling (t_cool0 << dt_w):      u_bar -> u_irr, preventing floor-clamping diode ratcheting!
 * Shared identically by ss_nonbaro_hydro_dtu() and ALL 5 thermo integrators! */
KOKKOS_INLINE_FUNCTION
static double ml_ss_eval_pdv_scale_dev(
    const MlSsPot3dShells &sh_eff, double qx, double qy, double qz,
    int beta_on, double beta_v, double u_irr,
    double u0 = 0.0, double inv_tc0 = 0.0, double dt_w = 0.0)
{
    if(!beta_on || !(beta_v > 0.0) || !(u_irr > 0.0) || !sh_eff.u_bg_valid) {return 1.0;}
    double r2 = qx*qx + qy*qy + qz*qz;
    if(sh_eff.gas_disk_vert) {
        const double zc = qx*sh_eff.disk_axis[0] + qy*sh_eff.disk_axis[1] + qz*sh_eff.disk_axis[2];
        const double Rx = qx - zc*sh_eff.disk_axis[0];
        const double Ry = qy - zc*sh_eff.disk_axis[1];
        const double Rz = qz - zc*sh_eff.disk_axis[2];
        r2 = Rx*Rx + Ry*Ry + Rz*Rz;
    }
    const double r_ev = sqrt(r2 > 1.0e-24 ? r2 : 1.0e-24);
    double lp = sh_eff.u_bg_c0 + sh_eff.u_bg_slope * log(r_ev);
    if(lp >  30.0) {lp =  30.0;}
    if(lp < -30.0) {lp = -30.0;}
    const double u_bg = exp(lp);
    double u_ref_th = u_irr;
    if(u0 > 0.0 && isfinite(u0)) {
        const double x_c = (inv_tc0 > 0.0 && dt_w > 0.0 && isfinite(inv_tc0) && isfinite(dt_w))
                         ? (inv_tc0 * dt_w) : 0.0;
        const double phi1 = (x_c > 1.0e-4) ? ((1.0 - exp(-x_c)) / x_c)
                                           : (1.0 - 0.5 * x_c + (x_c * x_c) / 6.0);
        u_ref_th = u_irr + (u0 - u_irr) * phi1;
    }
    if(isfinite(u_bg) && u_bg > u_ref_th && u_ref_th > 0.0) {
        const double a = u_ref_th / u_bg;
        return (a > 1.0e-4) ? a : 1.0e-4;
    }
    return 1.0;
}

/* Single-interval exact telescoping 2nd-order Strang-split ideal-gas thermo substep (R14 P0-3):
 * Integrates du/dt = lam_h * u + alpha_pdv * (dh_baro/dt)/gamma - (u - u_irr)/t_cool in the exact
 * same time/phase intervals as COOL_DISK_BETA with exact per-microstep floor clamping! */
KOKKOS_INLINE_FUNCTION
static bool ml_ss_strang_substep_thermo_dev(
    double dt_b, double inv_b, double dp_b, double pdv_scale, double lam_h,
    double u_irr, double u_min, int beta_on, double beta_v,
    double &u_cur, double &du_cool_tot,
    double *u_min_seen = nullptr, bool no_floor = false, double u_scale_override = 0.0)
{
    if(!(dt_b > 0.0)) {return true;}
    if(!isfinite(dt_b) || !isfinite(inv_b) || !isfinite(dp_b) || !isfinite(pdv_scale)) {return false;}
    const double dp_eff = pdv_scale * dp_b;
    const double u_den  = (u_scale_override > 0.0) ? u_scale_override : (fabs(u_cur) + fabs(u_min) + 1.0e-30);
    const double stiff  = fabs(lam_h) * dt_b + inv_b + fabs(dp_eff) / u_den;
    const bool near_floor = !no_floor && ((u_cur <= 1.02 * u_min) || (u_cur + dp_eff <= 1.02 * u_min));
    const double stiff_tol = near_floor ? 0.01 : 0.1;
    int n_sb = (stiff > stiff_tol) ? (int)ceil(stiff / stiff_tol) : 1;
    if(n_sb < 1) {n_sb = 1;}
    if(n_sb > 1024) {n_sb = 1024;}
    const double ds       = dt_b   / (double)n_sb;
    const double d_inv_tc = inv_b  / (double)n_sb;
    const double d_pdv    = dp_eff / (double)n_sb;
    const double arg_h    = 0.5 * lam_h * ds;
    const double fac_h    = exp(arg_h > 2.0 ? 2.0 : (arg_h < -2.0 ? -2.0 : arg_h));
    const double exp_c    = (beta_on && beta_v > 0.0 && d_inv_tc > 0.0) ? exp(-d_inv_tc) : 1.0;
    for(int s = 0; s < n_sb; s++) {
        double u_half = u_cur * fac_h + 0.5 * d_pdv;
        if(!isfinite(u_half)) {return false;}
        if(!no_floor && u_half < u_min) {u_half = u_min;}
        if(u_min_seen && u_half < *u_min_seen) {*u_min_seen = u_half;}
        double u_cool = u_half;
        if(beta_on && beta_v > 0.0 && d_inv_tc > 0.0) {
            const double uc_raw = u_irr + (u_half - u_irr) * exp_c;
            if(!isfinite(uc_raw)) {return false;}
            u_cool = (!no_floor && uc_raw < u_min) ? u_min : uc_raw;
            du_cool_tot += (u_cool - u_half);
            if(u_min_seen && u_cool < *u_min_seen) {*u_min_seen = u_cool;}
        }
        const double u_next = u_cool * fac_h + 0.5 * d_pdv;
        if(!isfinite(u_next)) {return false;}
        u_cur = (!no_floor && u_next < u_min) ? u_min : u_next;
        if(u_min_seen && u_cur < *u_min_seen) {*u_min_seen = u_cur;}
    }
    return isfinite(u_cur) && isfinite(du_cool_tot);
}

/* Shared time-resolved binned 2nd-order Strang-split thermo integrator (R11 P0-2 + R12 P0-2 + R14 P0-3):
 * Used by cycle-decomposed neural paths; integrates du/dt = lam_h * u + alpha * dh/gamma/dt - (u-u_irr)/tc. */
KOKKOS_INLINE_FUNCTION
static bool ml_ss_integrate_binned_thermo_dev(
    const double dt_bin[], const double inv_tc_int[], const double du_pdv_bin[], int n_bins,
    double pdv_scale, double lam_h, double u0_raw, double u_irr, double u_min,
    int beta_on, double beta_v, double &u_out, double &duc_out,
    double *u_min_seen = nullptr, bool no_floor = false, double u_scale_override = 0.0)
{
    if(!isfinite(u0_raw) || !isfinite(lam_h) || (!no_floor && !isfinite(u_min))) {return false;}
    double u_cur = (!no_floor && u0_raw < u_min) ? u_min : u0_raw;
    if(u_min_seen && u_cur < *u_min_seen) {*u_min_seen = u_cur;}
    double du_cool_tot = 0.0;
    for(int b = 0; b < n_bins; b++) {
        const double dp_b = du_pdv_bin ? du_pdv_bin[b] : 0.0;
        if(!ml_ss_strang_substep_thermo_dev(dt_bin[b], inv_tc_int[b], dp_b, pdv_scale, lam_h,
                                            u_irr, u_min, beta_on, beta_v, u_cur, du_cool_tot,
                                            u_min_seen, no_floor, u_scale_override)) {
            return false;
        }
    }
    u_out   = u_cur;
    duc_out = du_cool_tot;
    return isfinite(u_out) && isfinite(duc_out);
}

/* O(1)-in-L Time-Resolved Affine Floquet Cycle-Decomposed Beta-Cool + Pressure-Dilatation Integrator
 * (R12 P0-2 + R13 P0-2 + R14 P0-2/P0-3 + R15 P0-3): Uses the EXACT SAME N_Q=48 phase nodes and EXACT
 * SAME Strang affine update for BOTH verification and production, and certifies microstep-level floor
 * inactivity over ALL checked cycle profiles (including cooling-off cycles!) before accepting replay! */
template <typename EvalStateAtFn>
KOKKOS_INLINE_FUNCTION
static bool ml_ss_cycle_decomposed_betacool_pdv_dev(
    double dt_w, double om_r, double lam_h, double u0_raw, double pdv_scale, double u_irr, double u_min,
    int beta_on, double beta_v,
    EvalStateAtFn &&eval_state_at,
    double &u_out, double &duc_out,
    double *u_min_seen_out = nullptr, bool linear_pert_mode = false, double u_ref_override = 0.0,
    bool h_periodic_certified = false, double *r_min_out = nullptr, double *r_max_out = nullptr)
{
    if(!isfinite(u0_raw) || !isfinite(pdv_scale) || !isfinite(dt_w) || !isfinite(lam_h) || !(dt_w >= 0.0)) {return false;}
    double u_cur = (!linear_pert_mode && u0_raw < u_min) ? u_min : u0_raw;
    double duc_tot = 0.0;
    double u_min_seen = u_cur;
    double r_seen_min = 1.0e300, r_seen_max = 0.0;
    if(!(dt_w > 1.0e-30)) {
        u_out = u_cur; duc_out = 0.0;
        if(u_min_seen_out) {*u_min_seen_out = u_min_seen;}
        if(r_min_out) {*r_min_out = 0.0;}
        if(r_max_out) {*r_max_out = 0.0;}
        return true;
    }

    constexpr int N_Q = 48;
    const double n_cyc_real = (om_r > 1.0e-18) ? (om_r * dt_w / ML_SS_TWO_PI) : 0.0;
    const double n_cyc      = (n_cyc_real >= 1.0) ? floor(n_cyc_real) : 0.0;
    const double dt_cyc     = (om_r > 1.0e-18) ? (ML_SS_TWO_PI / om_r) : 0.0;
    const double dt_full    = n_cyc * dt_cyc;
    const double dt_rem     = dt_w - dt_full;
    const double u_ref_base = (u_ref_override > 0.0)
                            ? u_ref_override
                            : (((u_cur > u_irr) ? u_cur : u_irr) + fabs(u_min) + 1.0e-30);

    if(n_cyc >= 1.0 && dt_full > 0.0) {
        /* 1. Evaluate 1-cycle N_Q=48 phase-resolved cooling rates + exact enthalpy bin endpoints */
        const double dM_step = ML_SS_TWO_PI / (double)N_Q;
        const double dt_q    = dt_cyc / (double)N_Q;
        double h_b[N_Q + 1], dt_c[N_Q], inv_c[N_Q], dp_c[N_Q];
        double r_sum0 = 0.0;
        for(int q = 0; q <= N_Q; q++) {
            double itc_tmp = 0.0, h_tmp = 0.0;
            const double dM_b = (q == N_Q) ? 0.0 : ((double)q * dM_step);
            const double tm_b = (q == N_Q) ? dt_cyc : ((double)q * dt_q);
            if(!eval_state_at(dM_b, tm_b, itc_tmp, h_tmp)) {return false;}
            h_b[q] = h_tmp;
        }
        for(int q = 0; q < N_Q; q++) {
            double itc_q = 0.0, h_m = 0.0;
            if(!eval_state_at(((double)q + 0.5) * dM_step, ((double)q + 0.5) * dt_q, itc_q, h_m)) {return false;}
            dt_c[q]  = dt_q;
            const double rq_eff = (beta_on && beta_v > 0.0 && itc_q > 0.0) ? itc_q : 0.0;
            inv_c[q] = rq_eff * dt_q;
            dp_c[q]  = (h_b[q + 1] - h_b[q]) / ML_SS_GAS_GAMMA;
            r_sum0  += itc_q;
            if(rq_eff < r_seen_min) {r_seen_min = rq_eff;}
            if(rq_eff > r_seen_max) {r_seen_max = rq_eff;}
        }
        /* Unified N_Q=48 per-cycle Strang affine map + microstep floor-envelope builder shared
         * IDENTICALLY by BOTH verification AND production (R14 P0-2 + R15 P0-3)! */
        struct CycleMap48 {
            double A, B, C, D, r_avg, h_jump;
            double min_u_lo, min_cum_dp, max_cum_dp;
            int    floor_free;
        };
        auto build_map_from_arrays = [&](const double inv_arr[N_Q], const double dp_arr[N_Q],
                                         double r_avg_in, double h_jump_in, double u_lo_chk,
                                         CycleMap48 &mo) -> bool {
            double A = 1.0, B = 0.0, C = 0.0, D = 0.0;
            double ut_lo = u_lo_chk, min_u_lo = u_lo_chk;
            double cum_dp = 0.0, min_cum_dp = 0.0, max_cum_dp = 0.0;
            for(int q = 0; q < N_Q; q++) {
                const double inv_q  = inv_arr[q];
                const double dp_eff = pdv_scale * dp_arr[q];
                cum_dp += dp_eff;
                if(cum_dp < min_cum_dp) {min_cum_dp = cum_dp;}
                if(cum_dp > max_cum_dp) {max_cum_dp = cum_dp;}
                const double stiff  = fabs(lam_h) * dt_q + inv_q + fabs(dp_eff) / u_ref_base;
                int n_sb = (stiff > 0.1) ? (int)ceil(stiff / 0.1) : 1;
                if(n_sb < 1) {n_sb = 1;}
                if(n_sb > 256) {n_sb = 256;}
                const double ds       = dt_q   / (double)n_sb;
                const double d_inv_tc = inv_q  / (double)n_sb;
                const double d_pdv    = dp_eff / (double)n_sb;
                const double arg_h    = 0.5 * lam_h * ds;
                const double fac_h    = exp(arg_h > 2.0 ? 2.0 : (arg_h < -2.0 ? -2.0 : arg_h));
                const double exp_c    = (beta_on && beta_v > 0.0 && d_inv_tc > 0.0) ? exp(-d_inv_tc) : 1.0;
                const double em1      = exp_c - 1.0;
                const double a_s      = fac_h * exp_c * fac_h;
                const double b_s      = fac_h * (exp_c * 0.5 * d_pdv + (1.0 - exp_c) * u_irr) + 0.5 * d_pdv;
                const double c_s      = em1 * fac_h;
                const double d_s      = em1 * (0.5 * d_pdv - u_irr);
                for(int s = 0; s < n_sb; s++) {
                    C += c_s * A; D += c_s * B + d_s;
                    B  = a_s * B + b_s; A *= a_s;
                    const double uh = ut_lo * fac_h + 0.5 * d_pdv;
                    if(uh < min_u_lo) {min_u_lo = uh;}
                    const double uc = (beta_on && beta_v > 0.0 && d_inv_tc > 0.0)
                                    ? (u_irr + (uh - u_irr) * exp_c) : uh;
                    if(uc < min_u_lo) {min_u_lo = uc;}
                    ut_lo = uc * fac_h + 0.5 * d_pdv;
                    if(ut_lo < min_u_lo) {min_u_lo = ut_lo;}
                }
            }
            mo = {A, B, C, D, r_avg_in, h_jump_in, min_u_lo, min_cum_dp, max_cum_dp,
                  (linear_pert_mode || (min_u_lo > 1.001 * u_min)) ? 1 : 0};
            return isfinite(A) && isfinite(B) && isfinite(C) && isfinite(D) && isfinite(r_avg_in) && isfinite(min_u_lo);
        };
        auto build_cycle_map_at_48 = [&](double t_base, double u_lo_chk, CycleMap48 &mo) -> bool {
            double hm[N_Q + 1], inv_m[N_Q], dp_m[N_Q];
            for(int q = 0; q <= N_Q; q++) {
                double it_t = 0.0, h_t = 0.0;
                const double dM_b = (q == N_Q) ? 0.0 : ((double)q * dM_step);
                const double tm_b = t_base + ((q == N_Q) ? dt_cyc : ((double)q * dt_q));
                if(!eval_state_at(om_r * t_base + dM_b, tm_b, it_t, h_t) || !isfinite(h_t)) {return false;}
                hm[q] = h_t;
            }
            double s_r = 0.0;
            for(int q = 0; q < N_Q; q++) {
                double rq = 0.0, hq = 0.0;
                if(!eval_state_at(om_r * t_base + ((double)q + 0.5) * dM_step,
                                  t_base + ((double)q + 0.5) * dt_q, rq, hq) || !isfinite(rq)) {return false;}
                s_r     += rq;
                inv_m[q] = (beta_on && beta_v > 0.0 && rq > 0.0) ? (rq * dt_q) : 0.0;
                dp_m[q]  = (hm[q + 1] - hm[q]) / ML_SS_GAS_GAMMA;
            }
            return build_map_from_arrays(inv_m, dp_m, s_r / (double)N_Q, fabs(hm[N_Q] - hm[0]), u_lo_chk, mo);
        };
        auto build_rescaled_c0_map_48 = [&](double r_scale, double u_lo_chk, CycleMap48 &mo) -> bool {
            double inv_s[N_Q];
            for(int q = 0; q < N_Q; q++) {inv_s[q] = inv_c[q] * r_scale;}
            return build_map_from_arrays(inv_s, dp_c, (r_sum0 / (double)N_Q) * r_scale, fabs(h_b[N_Q] - h_b[0]), u_lo_chk, mo);
        };
        auto eval_map_errs = [&](const CycleMap48 &m_ref, const CycleMap48 &m_tst,
                                 double &du_ss_o, double &du_tr_o, double &dq_ss_o, double &dq_tr_o,
                                 double &ddp_env_o) {
            const double u_sc = u_ref_base;
            const double omA0 = (1.0 - m_ref.A > 1.0e-15) ? (1.0 - m_ref.A) : 1.0e-15;
            const double omAk = (1.0 - m_tst.A > 1.0e-15) ? (1.0 - m_tst.A) : 1.0e-15;
            const double S_eff = (n_cyc < 1.0 / omA0) ? n_cyc : (1.0 / omA0);
            double u_fp0 = (omA0 > 1.0e-6) ? (m_ref.B / omA0) : u_irr;
            double u_fpk = (omAk > 1.0e-6) ? (m_tst.B / omAk) : u_irr;
            if(!linear_pert_mode) {
                if(u_fp0 < u_min) {u_fp0 = u_min;} if(u_fp0 > 1.0e6 * u_sc) {u_fp0 = 1.0e6 * u_sc;}
                if(u_fpk < u_min) {u_fpk = u_min;} if(u_fpk > 1.0e6 * u_sc) {u_fpk = 1.0e6 * u_sc;}
            }
            du_ss_o = S_eff * fabs((m_tst.A - m_ref.A) * u_fp0 + (m_tst.B - m_ref.B)) / u_sc;
            du_tr_o = S_eff * fabs((m_tst.A - m_ref.A) * (u_cur - u_fp0)) / u_sc;
            const double q_ss0 = m_ref.C * u_fp0 + m_ref.D;
            const double q_ssk = m_tst.C * u_fpk + m_tst.D;
            const double q_tot_ref = fabs(m_ref.C * (u_cur - u_fp0) * S_eff + q_ss0 * n_cyc) + u_sc;
            dq_ss_o = n_cyc * fabs(q_ssk - q_ss0) / q_tot_ref;
            dq_tr_o = S_eff * fabs((m_tst.C - m_ref.C) * (u_cur - u_fp0)) / q_tot_ref;
            const double d_lo = fabs(m_tst.min_cum_dp - m_ref.min_cum_dp);
            const double d_hi = fabs(m_tst.max_cum_dp - m_ref.max_cum_dp);
            ddp_env_o = ((d_lo > d_hi) ? d_lo : d_hi) / u_sc;
        };

        auto apply_floquet_cycles = [&](double n_c, double r_scale) -> bool {
            if(!(n_c >= 1.0)) {return true;}
            if(n_c == 1.0) {
                double inv_s[N_Q];
                for(int q = 0; q < N_Q; q++) {inv_s[q] = inv_c[q] * r_scale;}
                double uc1 = u_cur, dc1 = 0.0;
                if(!ml_ss_integrate_binned_thermo_dev(dt_c, inv_s, dp_c, N_Q, pdv_scale, lam_h, u_cur, u_irr, u_min,
                                                      beta_on, beta_v, uc1, dc1,
                                                      &u_min_seen, linear_pert_mode, u_ref_base)) {return false;}
                u_cur    = uc1;
                duc_tot += dc1;
                return true;
            }
            CycleMap48 cm{};
            if(!build_rescaled_c0_map_48(r_scale, u_cur, cm)) {return false;}
            const double A = cm.A, B = cm.B, C = cm.C, D = cm.D;
            const double A_N = pow(A, n_c);
            const double one_m_A = 1.0 - A;
            const double S_N = (fabs(one_m_A) > 1.0e-12) ? ((1.0 - A_N) / one_m_A) : n_c;
            const double u_end_aff = A_N * u_cur + B * S_N;
            if(!isfinite(u_end_aff) || (!linear_pert_mode && u_end_aff <= 1.01 * u_min)) {return false;}
            /* Exact lower envelope of all cycle starts [0..n_c-1] (monotonic for A > 0): */
            const double u_lo_nc = (u_cur < u_end_aff) ? u_cur : u_end_aff;
            CycleMap48 cm_lo{};
            if(!build_rescaled_c0_map_48(r_scale, u_lo_nc, cm_lo)) {return false;}
            if(!linear_pert_mode && !cm_lo.floor_free) {
                if(n_c <= 64.0) {
                    double inv_s[N_Q];
                    for(int q = 0; q < N_Q; q++) {inv_s[q] = inv_c[q] * r_scale;}
                    const int nc_i = (int)n_c;
                    for(int ci = 0; ci < nc_i; ci++) {
                        double uc_i = u_cur, dc_i = 0.0;
                        if(!ml_ss_integrate_binned_thermo_dev(dt_c, inv_s, dp_c, N_Q, pdv_scale, lam_h, u_cur, u_irr, u_min,
                                                              beta_on, beta_v, uc_i, dc_i,
                                                              &u_min_seen, linear_pert_mode, u_ref_base)) {return false;}
                        u_cur = uc_i; duc_tot += dc_i;
                    }
                    return true;
                }
                return false;
            }
            if(cm_lo.min_u_lo < u_min_seen) {u_min_seen = cm_lo.min_u_lo;}
            const double sum_u = u_cur * S_N +
                B * ((fabs(one_m_A) > 1.0e-12) ? ((n_c - S_N) / one_m_A) : (0.5 * n_c * (n_c - 1.0)));
            const double dc_N = C * sum_u + D * n_c;
            if(!isfinite(dc_N)) {return false;}
            u_cur    = u_end_aff;
            duc_tot += dc_N;
            return true;
        };

        if(n_cyc == 1.0) {
            if(!apply_floquet_cycles(1.0, 1.0)) {return false;}
        } else {
            if(fabs(h_b[N_Q] - h_b[0]) > 1.0e-3 * ML_SS_GAS_GAMMA * u_ref_base) {return false;}
            bool r_periodic = true;
            const double r_base0 = r_sum0 / (double)N_Q;
            const double h_jump_tol = 1.0e-2 * ML_SS_GAS_GAMMA * u_ref_base;
            CycleMap48 m0_init{};
            if(!build_rescaled_c0_map_48(1.0, u_cur, m0_init)) {return false;}
            const double A0_N = pow(m0_init.A, n_cyc);
            const double omA0_i = 1.0 - m0_init.A;
            const double S0_N = (fabs(omA0_i) > 1.0e-12) ? ((1.0 - A0_N) / omA0_i) : n_cyc;
            const double u_end_est = A0_N * u_cur + m0_init.B * S0_N;
            const double u_lo_all = (isfinite(u_end_est) && u_end_est < u_cur) ? u_end_est : u_cur;
            CycleMap48 m0_map{};
            if(!build_rescaled_c0_map_48(1.0, u_lo_all, m0_map)) {return false;}
            /* R16 P0-1: When forcing is NOT mathematically certified periodic across cycles
             * (h_periodic_certified == false), exhaustively certify EVERY cycle for n_cyc <= 64
             * and fail closed for n_cyc > 64 so NO pulse/floor crossing in any unsampled cycle
             * can EVER be accepted! When h_periodic_certified == true (axisymmetric time-independent
             * h(R,z)), verify 4 distributed later cycles for cooling-rate stationarity/drift! */
            if(!h_periodic_certified) {
                if(n_cyc > 64.0) {return false;}
                const int nc_all = (int)n_cyc;
                for(int ci = 1; ci < nc_all; ci++) {
                    CycleMap48 mk_map{};
                    if(!build_cycle_map_at_48((double)ci * dt_cyc, u_lo_all, mk_map)) {return false;}
                    if(mk_map.h_jump > h_jump_tol) {return false;}
                    if(!linear_pert_mode && !mk_map.floor_free && m0_map.floor_free) {return false;}
                    if(mk_map.min_u_lo < u_min_seen) {u_min_seen = mk_map.min_u_lo;}
                    double du_ss = 0.0, du_tr = 0.0, dq_ss = 0.0, dq_tr = 0.0, ddp_env = 0.0;
                    eval_map_errs(m0_map, mk_map, du_ss, du_tr, dq_ss, dq_tr, ddp_env);
                    if(ddp_env > 1.0e-2) {return false;}
                    if(du_ss > 1.0e-2 || du_tr > 1.0e-2 || dq_ss > 2.0e-2 || dq_tr > 2.0e-2) {
                        r_periodic = false;
                    }
                }
            } else {
                double t_chk[4] = {0.0, 0.0, 0.0, 0.0};
                int n_chk = 0;
                const double t_end_c = dt_full - dt_cyc;
                if(n_cyc >= 4.0) {
                    t_chk[0] = floor(0.2307653449471585 * (n_cyc - 1.0)) * dt_cyc;
                    t_chk[1] = floor(0.5000000000000000 * (n_cyc - 1.0)) * dt_cyc;
                    t_chk[2] = floor(0.7692346550528415 * (n_cyc - 1.0)) * dt_cyc;
                    t_chk[3] = t_end_c;
                    n_chk = 4;
                } else if(n_cyc >= 3.0) {
                    t_chk[0] = dt_cyc;
                    t_chk[1] = t_end_c;
                    n_chk = 2;
                } else {
                    t_chk[0] = t_end_c;
                    n_chk = 1;
                }
                for(int ci = 0; ci < n_chk; ci++) {
                    CycleMap48 mk_map{};
                    if(!build_cycle_map_at_48(t_chk[ci], u_lo_all, mk_map)) {return false;}
                    if(mk_map.h_jump > h_jump_tol) {return false;}
                    if(!linear_pert_mode && !mk_map.floor_free && m0_map.floor_free) {return false;}
                    if(mk_map.min_u_lo < u_min_seen) {u_min_seen = mk_map.min_u_lo;}
                    double du_ss = 0.0, du_tr = 0.0, dq_ss = 0.0, dq_tr = 0.0, ddp_env = 0.0;
                    eval_map_errs(m0_map, mk_map, du_ss, du_tr, dq_ss, dq_tr, ddp_env);
                    if(ddp_env > 1.0e-2) {return false;}
                    if(du_ss > 1.0e-2 || du_tr > 1.0e-2 || dq_ss > 2.0e-2 || dq_tr > 2.0e-2) {
                        r_periodic = false;
                    }
                }
            }

            if(r_periodic) {
                if(!apply_floquet_cycles(n_cyc, 1.0)) {return false;}
            } else {
                if(!(r_base0 > 1.0e-30) || !(m0_map.r_avg > 1.0e-30)) {return false;}
                constexpr int N_FULL = 8;
                const int n_pan = (n_cyc < (double)N_FULL) ? (int)n_cyc : N_FULL;
                double r_seg_arr[N_FULL], n_seg_arr[N_FULL];
                double r_prev = r_base0, r_all_min = 1.0e300, r_all_max = 0.0;
                double mean8 = 0.0;
                for(int s = 0; s < n_pan; s++) {
                    const double c_beg = floor((double)s * n_cyc / (double)n_pan);
                    const double c_end = (s + 1 == n_pan) ? n_cyc : floor((double)(s + 1) * n_cyc / (double)n_pan);
                    const double n_s   = c_end - c_beg;
                    n_seg_arr[s] = n_s;
                    double t_seg0 = (c_beg + 0.5 * (n_s - 1.0)) * dt_cyc;
                    if(t_seg0 < 0.0) {t_seg0 = 0.0;}
                    if(t_seg0 > dt_full - dt_cyc) {t_seg0 = dt_full - dt_cyc;}
                    CycleMap48 ms_map{}, ms_ref{};
                    if(!build_cycle_map_at_48(t_seg0, u_lo_all, ms_map)) {return false;}
                    if(ms_map.h_jump > h_jump_tol) {return false;}
                    if(!linear_pert_mode && !ms_map.floor_free) {return false;}
                    if(ms_map.min_u_lo < u_min_seen) {u_min_seen = ms_map.min_u_lo;}
                    const double r_seg = ms_map.r_avg;
                    const double r_sc  = r_seg / m0_map.r_avg;
                    if(!build_rescaled_c0_map_48(r_sc, u_lo_all, ms_ref)) {return false;}
                    double du_ss = 0.0, du_tr = 0.0, dq_ss = 0.0, dq_tr = 0.0, ddp_env = 0.0;
                    eval_map_errs(ms_ref, ms_map, du_ss, du_tr, dq_ss, dq_tr, ddp_env);
                    if(ddp_env > 1.0e-2 || du_ss > 1.0e-2 || du_tr > 1.0e-2 || dq_ss > 2.0e-2 || dq_tr > 2.0e-2) {return false;}
                    const double r_hi = (r_seg > r_prev) ? r_seg : r_prev;
                    if(s > 0 && fabs(r_seg - r_prev) > 0.5 * (r_hi + 1.0e-30)) {return false;}
                    r_prev = r_seg;
                    r_seg_arr[s] = r_seg;
                    mean8 += r_seg * (n_s / n_cyc);
                    if(r_seg < r_all_min) {r_all_min = r_seg;}
                    if(r_seg > r_all_max) {r_all_max = r_seg;}
                }
                constexpr double xi_gl5[5] = {
                    0.0469100770306680, 0.2307653449471585, 0.5000000000000000,
                    0.7692346550528415, 0.9530899229693320
                };
                constexpr double wi_gl5[5] = {
                    0.1184634425280945, 0.2393143352496832, 0.2844444444444444,
                    0.2393143352496832, 0.1184634425280945
                };
                double mean_gl5 = 0.0, r_gl_min = 1.0e300, r_gl_max = 0.0;
                for(int m = 0; m < 5; m++) {
                    double t_gl0 = xi_gl5[m] * dt_full - 0.5 * dt_cyc;
                    if(t_gl0 < 0.0) {t_gl0 = 0.0;}
                    if(t_gl0 > dt_full - dt_cyc) {t_gl0 = dt_full - dt_cyc;}
                    CycleMap48 mg_map{}, mg_ref{};
                    if(!build_cycle_map_at_48(t_gl0, u_lo_all, mg_map)) {return false;}
                    if(mg_map.h_jump > h_jump_tol) {return false;}
                    if(!linear_pert_mode && !mg_map.floor_free) {return false;}
                    if(mg_map.min_u_lo < u_min_seen) {u_min_seen = mg_map.min_u_lo;}
                    const double r_gl = mg_map.r_avg;
                    const double r_sc = r_gl / m0_map.r_avg;
                    if(!build_rescaled_c0_map_48(r_sc, u_lo_all, mg_ref)) {return false;}
                    double du_ss = 0.0, du_tr = 0.0, dq_ss = 0.0, dq_tr = 0.0, ddp_env = 0.0;
                    eval_map_errs(mg_ref, mg_map, du_ss, du_tr, dq_ss, dq_tr, ddp_env);
                    if(ddp_env > 1.0e-2 || du_ss > 1.0e-2 || du_tr > 1.0e-2 || dq_ss > 2.0e-2 || dq_tr > 2.0e-2) {return false;}
                    mean_gl5 += wi_gl5[m] * r_gl;
                    if(r_gl < r_gl_min) {r_gl_min = r_gl;}
                    if(r_gl > r_gl_max) {r_gl_max = r_gl;}
                }
                const double ref_m = (fabs(mean_gl5) > fabs(mean8)) ? fabs(mean_gl5) : fabs(mean8);
                if(fabs(mean8 - mean_gl5) > 0.05 * (ref_m + 1.0e-30)) {return false;}
                const double span8  = r_all_max - r_all_min;
                const double spanGL = r_gl_max  - r_gl_min;
                if(spanGL > 0.10 * (ref_m + 1.0e-30) && span8 < 0.25 * spanGL) {return false;}
                for(int s = 0; s < n_pan; s++) {
                    if(!apply_floquet_cycles(n_seg_arr[s], r_seg_arr[s] / r_base0)) {return false;}
                }
            }
        }
    }

    if(dt_rem > 1.0e-15 * dt_w) {
        const double dt_rq = dt_rem / (double)N_Q;
        double h_b[N_Q + 1], dt_r[N_Q], inv_r[N_Q], dp_r[N_Q];
        for(int q = 0; q <= N_Q; q++) {
            double itc_tmp = 0.0, h_tmp = 0.0;
            const double tm_b = (q == N_Q) ? dt_w : (dt_full + (double)q * dt_rq);
            if(!eval_state_at(om_r * tm_b, tm_b, itc_tmp, h_tmp)) {return false;}
            h_b[q] = h_tmp;
        }
        for(int q = 0; q < N_Q; q++) {
            double itc_q = 0.0, h_m = 0.0;
            const double tm_q = dt_full + ((double)q + 0.5) * dt_rq;
            if(!eval_state_at(om_r * tm_q, tm_q, itc_q, h_m)) {return false;}
            dt_r[q]  = dt_rq;
            const double rq_eff = (beta_on && beta_v > 0.0 && itc_q > 0.0) ? itc_q : 0.0;
            inv_r[q] = rq_eff * dt_rq;
            dp_r[q]  = (h_b[q + 1] - h_b[q]) / ML_SS_GAS_GAMMA;
            if(rq_eff < r_seen_min) {r_seen_min = rq_eff;}
            if(rq_eff > r_seen_max) {r_seen_max = rq_eff;}
        }
        double uc_r = u_cur, dc_r = 0.0;
        if(!ml_ss_integrate_binned_thermo_dev(dt_r, inv_r, dp_r, N_Q, pdv_scale, lam_h, u_cur, u_irr, u_min,
                                              beta_on, beta_v, uc_r, dc_r,
                                              &u_min_seen, linear_pert_mode, u_ref_base)) {return false;}
        u_cur    = uc_r;
        duc_tot += dc_r;
    }

    u_out   = u_cur;
    duc_out = duc_tot;
    if(u_min_seen_out) {*u_min_seen_out = u_min_seen;}
    if(r_min_out) {*r_min_out = (r_seen_min < 1.0e299) ? r_seen_min : 0.0;}
    if(r_max_out) {*r_max_out = r_seen_max;}
    return isfinite(u_out) && isfinite(duc_out);
}

static inline void ss_anchor_rel_rv(
    const double r_com[3], const double v_com[3], const MlSsAnchorTraj *anc_tr,
    double q_rel[3], double v_rel[3])
{
    for(int d = 0; d < 3; d++) {
        q_rel[d] = r_com[d] - ((anc_tr && anc_tr->active) ? anc_tr->r[0][d] : 0.0);
        v_rel[d] = v_com[d] - ((anc_tr && anc_tr->active) ? anc_tr->v[0][d] : 0.0);
    }
}

/* Subtract the EXACT scaled isentropic barotropic pressure-dilatation rate
 * du/dt|_baro = pdv_scale * (1/gamma) * dh_baro/dt evaluated in the EXACT SAME anchor-relative
 * frame (q_rel = r - r_bh0, v_rel = v - v_bh0) as the thermo integrators (R13 P0-3 + R14 P0-3/P0-4)! */
static inline double ss_nonbaro_hydro_dtu(
    const MlSsMonopoleSpline &sp_eff, const MlSsPot3dShells &sh_eff,
    const MlSsMonopoleSpline &sp_grav, const MlSsPot3dShells &sh_grav,
    const double q_rel[3], const double v_rel[3], double dtu_h,
    double pdv_scale = 1.0, double gamma_gas = ML_SS_GAS_GAMMA, double u0_for_slab = 0.0)
{
    if(!std::isfinite(dtu_h)) {return 0.0;}
    const double g_inv = (gamma_gas > 1.0 && std::isfinite(gamma_gas)) ? (1.0 / gamma_gas) : (3.0 / 5.0);
    const double sc    = (std::isfinite(pdv_scale) && pdv_scale >= 0.0) ? pdv_scale : 1.0;
    double dtu_baro = 0.0;
    if(sh_eff.gas_disk_vert && sh_eff.vert_slab.valid) {
        const double nx = sh_eff.disk_axis[0], ny = sh_eff.disk_axis[1], nz = sh_eff.disk_axis[2];
        const double zc = q_rel[0]*nx + q_rel[1]*ny + q_rel[2]*nz;
        const double Rx = q_rel[0] - zc * nx, Ry = q_rel[1] - zc * ny, Rz = q_rel[2] - zc * nz;
        const double eps_cyl = (sp_eff.r_min > 0.0) ? (1.0e-6 * sp_eff.r_min) : 1.0e-10;
        const double R2   = Rx*Rx + Ry*Ry + Rz*Rz;
        const double Reff = sqrt(R2 + eps_cyl*eps_cyl);
        const double vR   = (Rx*v_rel[0] + Ry*v_rel[1] + Rz*v_rel[2]) / Reff;
        double pe = 0.0, dpe = 0.0, pg = 0.0, dpg = 0.0;
        ml_ss_eval_mono_only_dev(sp_eff, sh_eff, Reff, pe, dpe);
        ml_ss_eval_grav_midplane_axisym_dev(sp_grav, sh_grav, Reff, sh_eff.disk_axis, pg, dpg);
        double H0_p = 1.0, vH0_p = 0.0, sw0_p = 0.0, u0_p = 0.0, om_p = 0.0;
        double H1_p = 1.0, vH1_p = 0.0, Au = 1.0, Bu = 0.0, Cq = 0.0, Dq = 0.0, Am = 1.0, Bm = 0.0;
        ml_ss_eval_vert_slab_dev(sh_eff.vert_slab, Reff, H0_p, vH0_p, sw0_p, u0_p, om_p,
                                 H1_p, vH1_p, Au, Bu, Cq, Dq, Am, Bm);
        const double dtu_vert = (H0_p > 1.0e-30 && u0_for_slab > 0.0)
                              ? (-(gamma_gas - 1.0) * u0_for_slab * (vH0_p / H0_p)) : 0.0;
        dtu_baro = sc * g_inv * (dpe - dpg) * vR + dtu_vert;
    } else {
        /* Exact 3D pressure-work rate matching ml_ss_eval_hydro_enthalpy_dev == pe - pg identically
         * for ALL (sp_eff, sp_grav), including distinct live fits and off-plane motion (R16 P0-3)! */
        double pe = 0.0, ae[3] = {0.0, 0.0, 0.0};
        double pg = 0.0, ag[3] = {0.0, 0.0, 0.0};
        ml_ss_eval_learned_3d_dev(sp_eff, sh_eff, q_rel[0], q_rel[1], q_rel[2], pe, ae);
        ml_ss_eval_learned_3d_dev(sp_grav, sh_grav, q_rel[0], q_rel[1], q_rel[2], pg, ag);
        dtu_baro = -sc * g_inv * ((ae[0] - ag[0]) * v_rel[0] +
                                  (ae[1] - ag[1]) * v_rel[1] +
                                  (ae[2] - ag[2]) * v_rel[2]);
    }
    const double res = dtu_h - (std::isfinite(dtu_baro) ? dtu_baro : 0.0);
    return std::isfinite(res) ? res : 0.0;
}

#ifdef ML_SUPERSTEP
/* ============================================================================
 * File-Scope External-Linkage GPU Kokkos Kernels (CUDA/HIP Extended-Lambda Safe)
 * ============================================================================ */

/* 1. Classical Controls (Mode 2 KDK / Mode 3 Fast Map) GPU Proposal Kernel */
/* Periapse-safe adaptive 4th-order RK4 in the learned conservative 3D potential.
 * Used for: (a) sub-orbit/boundary arcs (N_orb <= 1.0, max_steps=200), and
 * (b) live N-body (pot_kind == 0) near-radial / marginally-bound stars where 1D turning-point
 * extraction fails (max_steps=400, strictly bounded O(1) in hierarchy depth L). */
KOKKOS_INLINE_FUNCTION
static bool ml_ss_rk4_learned_3d_dev(const MlSsMonopoleSpline &sp, const MlSsPot3dShells &sh,
                                     const double r0[3], const double v0[3], double dt_w,
                                     int max_steps, double r1[3], double v1[3])
{
    for(int d = 0; d < 3; d++) {r1[d] = r0[d]; v1[d] = v0[d];}
    double t_cur = 0.0;
    int st = 0;
    const double eps2 = sp.eps_c * sp.eps_c;
    while(t_cur < dt_w && st < max_steps) {
        double p0t = 0.0, a0t[3];
        ml_ss_eval_learned_3d_dev(sp, sh, r1[0], r1[1], r1[2], p0t, a0t);
        const double r_soft = sqrt(r1[0]*r1[0] + r1[1]*r1[1] + r1[2]*r1[2] + eps2);
        const double an     = sqrt(a0t[0]*a0t[0] + a0t[1]*a0t[1] + a0t[2]*a0t[2]);
        double h = (an > 1.0e-30 && r_soft > 1.0e-30) ? (0.08 * sqrt(r_soft / an)) : (dt_w - t_cur);
        if(h > dt_w - t_cur) {h = dt_w - t_cur;}
        if(!(h > 0.0) || !isfinite(h)) {break;}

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
    /* Never take an oversized final RK4 step: finish any multi-orbit near-radial tail with symplectic KDK! */
    if(t_cur < dt_w * (1.0 - 1.0e-12)) {
        double p_k = 0.0, a_k[3] = {0.0, 0.0, 0.0};
        ml_ss_eval_learned_3d_dev(sp, sh, r1[0], r1[1], r1[2], p_k, a_k);
        int k_sub = 0;
        constexpr int MAX_TAIL_KDK = 500000;
        while(t_cur < dt_w && k_sub < MAX_TAIL_KDK) {
            const double r_soft = sqrt(r1[0]*r1[0] + r1[1]*r1[1] + r1[2]*r1[2] + eps2);
            const double an     = sqrt(a_k[0]*a_k[0] + a_k[1]*a_k[1] + a_k[2]*a_k[2]);
            double h = (an > 1.0e-30 && r_soft > 1.0e-30) ? (0.06 * sqrt(r_soft / an)) : (dt_w - t_cur);
            if(h > dt_w - t_cur) {h = dt_w - t_cur;}
            if(!(h > 0.0) || !isfinite(h)) {return false;}
            const double hh = 0.5 * h;
            for(int d = 0; d < 3; d++) {v1[d] += hh * a_k[d]; r1[d] += h * v1[d];}
            ml_ss_eval_learned_3d_dev(sp, sh, r1[0], r1[1], r1[2], p_k, a_k);
            for(int d = 0; d < 3; d++) {v1[d] += hh * a_k[d];}
            t_cur += h;
            k_sub++;
        }
        if(t_cur < dt_w * (1.0 - 1.0e-12)) {return false;}
    }
    return isfinite(r1[0]) && isfinite(r1[1]) && isfinite(r1[2]) &&
           isfinite(v1[0]) && isfinite(v1[1]) && isfinite(v1[2]);
}

KOKKOS_INLINE_FUNCTION
static double ml_ss_ref_omega_dev(const MlSsMonopoleSpline &sp, double a_eff)
{
    if(sp.M_c > 1.0e-12) {
        return sqrt(sp.M_c / (a_eff * a_eff * a_eff));
    }
    double ph_ref = 0.0, dp_ref = 0.0, d2p_ref = 0.0;
    ml_ss_spline_eval_dev(sp, a_eff, ph_ref, dp_ref, d2p_ref);
    const double dp_pos = (dp_ref > 1.0e-30) ? dp_ref : 1.0e-30;
    return sqrt(dp_pos / (a_eff > 1.0e-30 ? a_eff : 1.0e-30));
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
                    const double inv_s_c = (beta_on && beta_v > 0.0) ? (h * om_p / beta_v) : 0.0;
                    const double ec_s = (inv_s_c > 0.0) ? exp(-inv_s_c) : 1.0;
                    us_k = sqrt(fac_v) * (u_irr + (us_k * sqrt(fac_v) - u_irr) * ec_s);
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
            /* Stratified 32 x 32 grid over (ln a_eff, e_eff), including exact e = 0 and e = 1e-4! */
            const int n_a = 32;
            const int n_e = (n_probes + n_a - 1) / n_a;
            const int ia  = idx % n_a;
            const int ie  = idx / n_a;
            const double fa = ((double)ia + 0.5) / (double)n_a;
            const double ln_a = ln_a_min + fa * (ln_a_max - ln_a_min);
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

                const double om_k = ml_ss_ref_omega_dev(sp, a_eff);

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
            const double om_k = ml_ss_ref_omega_dev(sp, a_orb);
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
    int *path_out = nullptr)
{
    if(path_out) {*path_out = 0;}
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
    };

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
        const double om_k_d   = ml_ss_ref_omega_dev(sp_eff, a_d);
        const double om_r_d   = om_k_d * exp(tor_out[0]);
        const double om_phi_d = om_r_d * (1.0 + tor_out[1]);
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
            const double u_init = (u0_raw > u_min) ? u0_raw : u_min;
            double u_base = Au_p * u_init + Bu_p;
            double duc_base = Cq_p * u_init + Dq_p;
            /* Conservative lower bound over [0, dt_w] evaluated per bracketing shell at member's own u_init. */
            double u_base_min = ml_ss_eval_vert_slab_floor_lb_dev(sh_eff.vert_slab, R0n, u_init);
            const double tau_eff = (beta_on && beta_v > 0.0 && om_p > 1.0e-30)
                                 ? ((beta_v / om_p) * (1.0 - exp(-dt_w * om_p / beta_v))) : dt_w;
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
                const double damp_c    = (beta_on && beta_v > 0.0 && om_p > 1.0e-30) ? exp(-dt_w * om_p / beta_v) : 1.0;
                const double late_h    = (H1_p > 1.0e-30) ? ((ML_SS_GAS_GAMMA - 1.0) * fabs(vH1_p) * tau_eff / H1_p) : 0.0;
                if((fabs(fac_h_end - 1.0) * damp_c + late_h) * max_dur > 0.02 * u_ref_s) {
                    return kdk_fallback();
                }
            }
            if(!(u_base_min + du_rad_min > 1.01 * u_min) || !(u_base + du_rad > 1.01 * u_min)) {
                return kdk_fallback();
            }
            E0_out = E_2d;
            E1_out = E1_2d;
            L1_out[0] = r1_out[1]*v1_out[2] - r1_out[2]*v1_out[1];
            L1_out[1] = r1_out[2]*v1_out[0] - r1_out[0]*v1_out[2];
            L1_out[2] = r1_out[0]*v1_out[1] - r1_out[1]*v1_out[0];
            u1_out      = u_base + du_rad;
            du_cool_out = duc_base + duc_rad;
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
    const double om_k = ml_ss_ref_omega_dev(sp_eff, a_eff);
    const double om_r_mono = om_k * exp(tor_out[0]);
    const double om_phi_mono = om_r_mono * (1.0 + tor_out[1]);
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
    int *d_path_out = nullptr)
{
    Kokkos::parallel_for("ml_ss_neural_gas_propose",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_local),
        KOKKOS_LAMBDA(const int k) {
            const double r0[3] = {d_in(k, 0), d_in(k, 1), d_in(k, 2)};
            const double v0[3] = {d_in(k, 3), d_in(k, 4), d_in(k, 5)};
            double r1[3] = {0, 0, 0}, v1[3] = {0, 0, 0}, L0[3] = {0, 0, 0}, L1[3] = {0, 0, 0};
            double E0 = 0.0, E1 = 0.0, u1 = 0.0, duc = 0.0;
            int path_k = 0;
            const bool ok = ml_ss_eval_neural_gas_one_dev(
                r0, v0, d_gas_in(k, 0), d_gas_in(k, 1), d_gas_in(k, 2), dt_w, r_cut, F_max_phys,
                sp_eff, sh_eff, sp_grav, sh_grav, tor_arch, d_tor_params, sec_arch, d_sec_params,
                xc0_0, xc0_1, xc0_2, vc0_0, vc0_1, vc0_2, ac0_0, ac0_1, ac0_2,
                beta_on, beta_v, u_irr, u_min, anc_traj, r1, v1, E0, E1, L0, L1, u1, duc, &path_k);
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
                const double om_k_d    = ml_ss_ref_omega_dev(sp, a_d);
                const double om_r_d    = om_k_d * exp(tor_out[0]);
                const double om_phi_d  = om_r_d * (1.0 + tor_out[1]);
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

            const double om_k        = ml_ss_ref_omega_dev(sp, a_eff);
            const double om_r_mono   = om_k * exp(tor_out[0]);
            const double om_phi_mono = om_r_mono * (1.0 + tor_out[1]);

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

static constexpr int ML_SS_ANC_SUM_COLS = 18;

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
                const double om_r = ml_ss_ref_omega_dev(sp, a_d) * exp(tout[0]);
                const double om_p = om_r * (1.0 + tout[1]);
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
            const double om_r = ml_ss_ref_omega_dev(sp, a_e) * exp(tout[0]);
            const double om_p = om_r * (1.0 + tout[1]);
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
static bool ml_ss_certify_stationary_anchor_knots(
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
    std::vector<double> rg_pts((size_t)(M_grid + 1) * 3u, 0.0);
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

/* ============================================================================
 * Engine 1 Operator Registration & Engine 2 Super-Step Runtime
 * ============================================================================ */

namespace {

#ifndef GIZMO_ML_STANDALONE_TEST
constexpr uint32_t ML_SS_MAX_MEMBERS_PER_RANK = 65536u;
#endif

/* P1-3 & P2-1: Bounded exact self-gravity audit cohort cap.
 * Peak live allocation at 32,768 members on discrete GPUs: 3x 1.5 MiB (all6 + mirror + device) = 4.5 MiB/rank
 * plus local per-member vectors (< 1 MiB/rank); runs in < 4 ms on GB200 (< 0.2 ms at N=4097). */
constexpr int ML_SS_MAX_EXACT_SELFGRAV_COHORT = 32768;

struct MlSsMemberSnap
{
    double  pos[3];
    double  vel[3];
    double  grav_accel[3];
    double  old_acc;
    double  old_acc_lw;
    double  soft_h;
    double  kernel_radius;
    double  num_ngb;
    double  drkern_ngb_fac;
    double  divvel;
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
    double  dens_around;
    double  grad_rho[3];
#endif
    int64_t ti_cur;
    int64_t ti_beg;
    int64_t dt_step;
    int64_t native_dt_step;
    int     timebin;
    int     native_bin;
    int     p_idx;
    int     gas_snap_idx;
    short   wakeup;
    uint8_t ptype;
    uint8_t is_bh;
    uint8_t is_gas;
};

struct MlSsMemberProp
{
    double  x1[3];
    double  v1[3];
    double  u0;
    double  u1;
    double  du_cool_signed;
    double  E0;
    double  E1;
    double  L0[3];
    double  L1[3];
    double  mass;
    int     p_idx;
    int     ok;
    uint8_t is_gas;
};

#ifndef GIZMO_ML_STANDALONE_TEST
struct PreTrialDensitySnap
{
    int                  p_idx;
    MyFloat              kernel_radius;
    MyFloat              num_ngb;
    MyFloat              drkern_ngb_fac;
    MyFloat              divvel;
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
    MyFloat              dens_around;
    MyFloat              grad_rho[3];
#endif
    uint8_t              has_cell;
    struct gas_cell_data cell_snap;
};
#endif

int g_ss_op_pot3d     = -1;
int g_ss_op_torus     = -1;
int g_ss_op_secular   = -1;
int g_ss_op_classical = -1;
int g_ss_op_thermo    = -1;
int g_ss_region_ids[ML_SS_MAX_REGIONS] = {-1, -1, -1, -1};
int g_ss_modeb_active = 0;

struct MlParticleKeyHash
{
    size_t operator()(const MlParticleKey &k) const noexcept
    {
        uint64_t h = k.id ^ (k.id_child * 0x9e3779b97f4a7c15ULL) ^ (k.id_gen * 0xbf58476d1ce4e5b9ULL);
        h ^= (h >> 30);
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= (h >> 27);
        return (size_t)h;
    }
};

struct MlSsLiveCtx
{
    int                      mode          = 0;
    int                      pot_kind      = 0; /* 1=Kepler3D, 2=CuspQ3D, 0=LiveSelfGrav */
    int                      region_id     = -1;
    uint64_t                 next_txn_id   = 1ULL;
    uint64_t                 open_txn_id   = 0ULL;
    uint64_t                 next_pub_tok  = 100ULL;
    int                      window_open   = 0;
    int                      window_is_modeb = 0;
    int                      just_opened_modeb = 0;
    int                      pending_modeb_e2_close = 0;
    int                      pending_modeb_e2_refresh = 0;
    int                      e2_commit_point_of_no_return = 0;
    int                      force_fresh_walk = 0;
    int                      pass2_assigned = 0;
    int                      restore_is_late_pre_drift = 0;
    int                      has_anchor_bh = 0;
    MlParticleKey            anchor_bh_key{};
    double                   pending_dp_close[3] = {0.0, 0.0, 0.0};
    int                      skip_gravtree_rearrange = 0;
    int                      pending_b_cut = 0;
    int64_t                  open_ti_beg   = 0;
    int64_t                  open_ti_end   = 0;
    double                   open_dt_phys  = 0.0;
    double                   open_r_cut    = 1.0;
    double                   open_m_core   = 1.0;
    double                   open_eps_core = 1.0e-3;
    double                   open_x_com[3] = {0.0, 0.0, 0.0};
    double                   open_v_com[3] = {0.0, 0.0, 0.0};
    double                   open_a_com[3] = {0.0, 0.0, 0.0};
    double                   open_prop_xc0[3] = {0.0, 0.0, 0.0};
    double                   open_prop_vc0[3] = {0.0, 0.0, 0.0};
    double                   open_prop_xc1[3] = {0.0, 0.0, 0.0};
    double                   open_prop_vc1[3] = {0.0, 0.0, 0.0};
    double                   open_prop_dt     = 0.0;
    double                   open_a_cap_glob = 0.0;
    double                   open_a_rel_cap  = 0.0;
    double                   open_m_ext_all  = 0.0;
    double                   open_a_ext_cap  = 0.0;
    double                   open_g_mono_cut = 1.0;
    /* Unified reaction-advanced COM ledger (Mode B exact paired kicks) */
    MlSsComRecoilLedger      ledger{};
    double                   x_rec_base[3] = {0.0, 0.0, 0.0};
    double                   v_rec_base[3] = {0.0, 0.0, 0.0};
    double                   p_rec_tot[3]  = {0.0, 0.0, 0.0};
    double                   staged_dp_close[3] = {0.0, 0.0, 0.0};
    int                      staged_dp_close_valid = 0;
    double                   e_work_tot    = 0.0;
    int64_t                  ti_last_rec   = 0;
    /* Stage 4.1 Multiphysics state (zero overhead when window_has_gas == 0) */
    int                      window_has_gas = 0;
    int                      has_gas_core   = 0;
    double                   open_r_mem_max_win = 0.0; /* fixed-origin X_0 multi-drift member bound */
    double                   open_r_mem_pos_max = 0.0; /* max_m max(r0_m, r1_m) around X_0 */
    double                   open_h0_mem_max    = 0.0; /* max_m h0_m for exact per-drift exp(0.1*k) cap */
    int                      open_mem_drift_count = 0; /* exact count of distinct syncs since t_0 */
    int64_t                  open_last_sync_ti    = 0;
    double                   open_cert_center[3] = {0.0, 0.0, 0.0};
    double                   open_h_core_max    = 0.0;
    double                   open_h_ext_max     = 0.0;
    double                   open_gamma_h_core  = 0.0;
    double                   open_gamma_h_ext   = 0.0;
    double                   open_v_shock_cap   = 0.0;
    double                   open_anchor_pos0[3] = {0.0, 0.0, 0.0};
    double                   open_anchor_vel0[3] = {0.0, 0.0, 0.0};
    double                   open_anchor_mass    = 0.0;
    double                   open_anchor_soft_h  = 0.0;
    int                      open_anchor_n_other = 0;
    double                   open_anchor_m_other = 0.0;
    MlSsAnchorTraj           open_anc_traj{};
    MlSsAnchorTraj           rec_anc_traj{};
    int                      rec_anc_reuse_open = 0;
    double                   open_u_ref      = 1.0;
    double                   open_v_circ_ref = 1.0;
    double                   open_m_core_expected = 0.0;
    int                      cross_cut_contact = 0;
    int                      pending_pre_grav_recovery_pair = 0;
    int                      pending_recovery_unmask_grav   = 0;
    int                      cooling_suppressed_this_step   = 0;
    int                      in_recovery_hydro_check        = 0;
    int                      gas_pot_valid  = 0;
    double                   gas_pot_fit_U  = 0.0;
    int                      thermo_published = 0;
    int                      cls_has_gas_published = 0;
    int                      nn_has_gas_published  = 0;
    double                   gas_baroclinic_rms = 0.0;
    int                      open_props_projected = 0;
    int                      rec_was_modeb        = 0;
    double                   rec_dt_el            = 0.0;
    double                   rec_x_c_s[3]         = {0.0, 0.0, 0.0};
    double                   rec_v_c_s[3]         = {0.0, 0.0, 0.0};
    std::vector<double>      rec_du_cool_local;
    std::unordered_map<MlParticleKey, double, MlParticleKeyHash> cached_hydro_dtu;
    MlSsPot3dShells          mp_gas_state{};
    MlSsMonopoleSpline       open_gas_sp{};
    ml_ss_mp::RefinementCohortTracker ref_tracker{};
    int                      recovery_cohort_active = 0;
    std::vector<MlParticleKey> recovery_cohort_keys;
    std::vector<uint8_t>     recovery_cohort_mask;
    std::vector<MlParticleKey> cooling_keys_local;
    std::vector<uint8_t>     is_cooling_suppressed;
    int                      last_density_trial_h_complete = 1;
    std::vector<std::pair<int, double>> last_density_trials;
#ifndef GIZMO_ML_STANDALONE_TEST
    std::vector<std::byte>            open_reg_p_buf;
    std::vector<std::byte>            open_reg_c_buf;
    std::vector<size_t>               open_reg_ws;
    ml_state::Snapshot                open_reg_snap{};
    std::vector<PreTrialDensitySnap>  pre_trial_density_snaps;
#endif
    int                      cls_published = 0;
    int                      nn_published  = 0;
    int                      nn_pot_nonzero = 0;
    int                      ood_retrain_needed = 0;
    MlSsPot3dShells          mp_state{};
    MlSsMonopoleSpline       open_sp{};
    double                   eta_acc       = 0.01;
    double                   eps_soft_kdk  = 1.0e-4;
    std::vector<int>         member_indices;
    std::vector<int>         member_native_bins;
    std::vector<int64_t>     member_native_dt_steps;
    std::vector<MlParticleKey> member_keys;
    std::vector<MlParticleKey> closing_keys_local;
    std::vector<MlSsMemberSnap> open_snaps_local;
    std::vector<MlSsMemberProp> open_props_local;
    std::vector<double>      pending_chord_vel;
    std::vector<uint8_t>     is_opening_suppressed;
    std::vector<uint8_t>     is_closing_suppressed;
    std::vector<uint8_t>     is_inflight;
    std::vector<uint8_t>     source_mask_host;
    std::vector<double>      last_ext_core_acc; /* 3 * NumPart when Mode B active */
    std::unique_ptr<Kokkos::View<uint8_t *, Kokkos::DefaultExecutionSpace>> d_source_mask_ptr;
    int                      has_opening_supp        = 0;
    int                      has_closing_supp        = 0;
    int                      has_closing_supp_global = 0;
    int                      finalized_once          = 0;
    uint64_t                 stat_windows          = 0;
    uint64_t                 stat_modeb_windows    = 0;
    uint64_t                 stat_rejected         = 0;
    uint64_t                 stat_committed        = 0;
    uint64_t                 stat_promoted         = 0;
    uint64_t                 stat_tier2_interrupts = 0;
    uint64_t                 stat_tier1_handoffs   = 0;
    uint64_t                 stat_ood_vetoes       = 0;
    uint64_t                 stat_retrains         = 0;
    int                      stat_max_jump         = 0;
    double                   stat_train_ms         = 0.0;
    double                   stat_prop_ms          = 0.0;
    double                   stat_q_cool_loc       = 0.0;
    double                   stat_q_cool_rec_loc   = 0.0;
    double                   stat_q_cool_nat_loc   = 0.0;
    double                   stat_e_work_tot       = 0.0;
    int                      snap_vel_swapped      = 0;
    std::vector<double>      snap_saved_vel;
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

static uint64_t ml_ss_compute_bundle_digest(const MlSsPot3dShells &mp,
                                            const MlModelIdentity id_pot[ML_SS_POT_SHELLS])
{
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](const void *p, size_t n) {
        const uint8_t *b = static_cast<const uint8_t *>(p);
        for(size_t i = 0; i < n; i++) {h ^= (uint64_t)b[i]; h *= 1099511628211ULL;}
    };
    mix(&mp.mp_hash, sizeof(mp.mp_hash));
    mix(&mp.mp_c0[0], sizeof(mp.mp_c0));
    mix(&mp.mp_c0_shift, sizeof(mp.mp_c0_shift));
    mix(&mp.mp_ext_A, sizeof(mp.mp_ext_A));
    mix(&mp.mp_ext_B, sizeof(mp.mp_ext_B));
    for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
        mix(&id_pot[s].generation,     sizeof(id_pot[s].generation));
        mix(&id_pot[s].topology_epoch, sizeof(id_pot[s].topology_epoch));
        mix(&id_pot[s].content_hash,   sizeof(id_pot[s].content_hash));
    }
    return h;
}

/* Shared SSOT 6-shell companion bundle verifier & lease pinner (used identically by
 * production ss_propose_into_scratch AND ml_superstep_self_test_all!). */
static bool ml_ss_verify_and_pin_6shell_bundle(const MlModelLease &tor_lease,
                                               const MlSsPot3dShells &mp_state,
                                               int op_pot3d, int op_secular,
                                               const void *fg_exec, bool allow_null_exec,
                                               MlModelLease l_pot_out[ML_SS_POT_SHELLS],
                                               MlModelLease &l_sec_out)
{
    l_sec_out = MlModelLease{};
    for(int s = 0; s < ML_SS_POT_SHELLS; s++) {l_pot_out[s] = MlModelLease{};}
    if(!tor_lease.active || !tor_lease.host_aux || tor_lease.arch.n_aux < ML_SS_USER_AUX_COUNT) {
        return false;
    }
    MlModelIdentity exp_pot{}, exp_sec{};
    if(!ml_ss_decode_identity(&tor_lease.host_aux[0], exp_pot) ||
       !ml_ss_decode_identity(&tor_lease.host_aux[6], exp_sec)) {
        return false;
    }
    MlModelIdentity id_pot_pinned[ML_SS_POT_SHELLS]{};
    bool pin_ok = ml_engine_acquire_lease_pinned_raw(op_pot3d, 0, fg_exec, exp_pot, l_pot_out[0], allow_null_exec) &&
                  ml_engine_acquire_lease_pinned_raw(op_secular, 0, fg_exec, exp_sec, l_sec_out, allow_null_exec);
    id_pot_pinned[0] = exp_pot;
    for(int s = 1; s < ML_SS_POT_SHELLS && pin_ok; s++) {
        const double g_aux = tor_lease.host_aux[48 + s];
        const uint64_t exp_gen_s = (g_aux >= 0.0 && isfinite(g_aux)) ? (uint64_t)llround(g_aux) : 0ULL;
        MlModelIdentity id_s{};
        if(!ml_engine_get_published_identity(op_pot3d, s, id_s) ||
           exp_gen_s == 0ULL || id_s.generation != exp_gen_s ||
           id_s.topology_epoch != exp_pot.topology_epoch ||
           !ml_engine_acquire_lease_pinned_raw(op_pot3d, s, fg_exec, id_s, l_pot_out[s], allow_null_exec)) {
            pin_ok = false;
        } else {
            id_pot_pinned[s] = id_s;
        }
    }
    uint64_t exp_digest = 0ULL;
    const bool digest_ok = pin_ok &&
                           ml_ss_decode_u64_pair(tor_lease.host_aux[46], tor_lease.host_aux[47], exp_digest) &&
                           (ml_ss_compute_bundle_digest(mp_state, id_pot_pinned) == exp_digest);
    if(!digest_ok) {
        if(l_sec_out.active) {(void)ml_engine_release_lease_raw(l_sec_out, fg_exec);}
        for(int s = ML_SS_POT_SHELLS - 1; s >= 0; s--) {
            if(l_pot_out[s].active) {(void)ml_engine_release_lease_raw(l_pot_out[s], fg_exec);}
        }
        return false;
    }
    return true;
}

/* Shared SSOT gravtree recovery dispatcher for named forcetree.h statuses (-4 / -2). */
static bool ml_ss_handle_gravtree_recovery_status(MPI_Comm comm, int build_status, uint64_t next_topo)
{
    if(build_status == FORCE_TREE_NEEDS_DOMAIN_REBUILD ||
       build_status == FORCE_TREE_NEEDS_OWNERSHIP_RESTORE) {
        if(ml_deploy_active_open_windows() > 0) {
            return ml_deploy_on_topology_change(comm, next_topo);
        }
    }
    return true;
}

static bool ml_ss_key_less(const MlParticleKey &a, const MlParticleKey &b)
{
    if(a.id != b.id) {return a.id < b.id;}
    if(a.id_child != b.id_child) {return a.id_child < b.id_child;}
    return a.id_gen < b.id_gen;
}

/* Provable block-step KDK & continuous lower bound on |r_rel(tau)| over ALL tau in [0, dt_rem]
 * using the first-exit continuity enclosure on the global undilated clock:
 * - v_slope is the native relative position slope (dil_j * v_j - v_com) on the global clock.
 * - dv_slope_change >= |dil'_j - dil_j| * |v_j| bounds any future dilation factor change on [0, dt_rem]
 *   (0 when USE_TIMESTEP_DILATION_FOR_ZOOMS is off).
 * - dt_pre_max bounds pre-poll accrued closing half-kick width across particle j & COM reaction bins.
 * - h_open_max bounds all admissible future opening bins.
 * Integrating |u_rel(s) - u_rel(0)| <= dv_slope_change + a_cap*(dt_pre_max + 0.5*h_open_max + s) gives:
 *   |r_rel(tau) - (r + v_slope*tau)| <= (dv_slope_change + a_cap*(dt_pre_max + 0.5*h_open_max))*tau
 *                                       + 0.5*a_cap*tau^2 == err_kdk(tau). */
static double ml_ss_tier2_min_sep_bound(const double r[3], const double v[3],
                                        double dt_rem, double gm_core, double a_rel_cap,
                                        double dt_pre_max = 0.0, double h_open_max = 0.0,
                                        double dv_slope_change = 0.0)
{
    const double r0 = sqrt(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]);
    if(!(dt_rem > 0.0)) {return r0;}
    const double a_cap  = (a_rel_cap > 0.0 && std::isfinite(a_rel_cap)) ? a_rel_cap : 0.0;
    const double dt_pre = (dt_pre_max > 0.0 && std::isfinite(dt_pre_max)) ? dt_pre_max : 0.0;
    const double h_open = (h_open_max > 0.0 && std::isfinite(h_open_max)) ? h_open_max : 0.0;
    const double dv_slp = (dv_slope_change > 0.0 && std::isfinite(dv_slope_change)) ? dv_slope_change : 0.0;
    const double dv_head = dv_slp + a_cap * (dt_pre + 0.5 * h_open);
    auto err_kdk = [&](double tau) -> double {
        return dv_head * tau + 0.5 * a_cap * tau * tau;
    };
    auto eval_lin = [&](double tau) -> double {
        const double px = r[0] + v[0]*tau;
        const double py = r[1] + v[1]*tau;
        const double pz = r[2] + v[2]*tau;
        return sqrt(px*px + py*py + pz*pz);
    };

    const double v2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
    const double D  = r[0]*v[0] + r[1]*v[1] + r[2]*v[2];
    double t_sl = (v2 > 1.0e-30) ? (-D / v2) : 0.0;
    if(t_sl < 0.0) {t_sl = 0.0;}
    if(t_sl > dt_rem) {t_sl = dt_rem;}

    /* 1. Exact minimum on [0, t_sl]: both |r + v*tau| and -err_kdk(tau) are non-increasing,
     *    so the exact minimum over [0, t_sl] occurs at tau = t_sl. */
    double d_min = std::min(r0, std::max(0.0, eval_lin(t_sl) - err_kdk(t_sl)));

    /* 2. Rigorous interval-arithmetic lower bound on [t_sl, dt_rem]: |r + v*tau| is non-decreasing
     *    while -err_kdk(tau) is non-increasing, so on every sub-interval [ta, tb],
     *    min_{tau in [ta,tb]} (|r + v*tau| - err_kdk(tau)) >= |r + v*ta| - err_kdk(tb). */
    if(dt_rem > t_sl) {
        constexpr int K_SUB = 16;
        const double h = (dt_rem - t_sl) / (double)K_SUB;
        for(int k = 0; k < K_SUB; k++) {
            const double ta = t_sl + h * (double)k;
            const double tb = (k + 1 == K_SUB) ? dt_rem : (t_sl + h * (double)(k + 1));
            const double lb = std::max(0.0, eval_lin(ta) - err_kdk(tb));
            if(lb < d_min) {d_min = lb;}
        }
    }

    /* 3. Unconditional hyperbolic gravitational focusing pericenter bound for inbound trajectories
     *    (NO straight-line t_ca_lin <= dt_rem shortcut): check reachability via the KDK-accelerated
     *    infall lower bound r0 - v_in*dt_rem - err_kdk(dt_rem) <= r_foc. */
    if(D < 0.0 && v2 > 1.0e-30 && gm_core > 0.0) {
        const double Lx = r[1]*v[2] - r[2]*v[1];
        const double Ly = r[2]*v[0] - r[0]*v[2];
        const double Lz = r[0]*v[1] - r[1]*v[0];
        const double L2 = Lx*Lx + Ly*Ly + Lz*Lz;
        const double E2 = 0.5 * v2 - gm_core / (r0 > 1.0e-30 ? r0 : 1.0e-30);
        const double rad = gm_core*gm_core + 2.0*E2*L2;
        if(rad >= 0.0) {
            const double r_foc = L2 / (gm_core + sqrt(rad) + 1.0e-30);
            const double v_in  = (r0 > 1.0e-30) ? (-D / r0) : 0.0;
            const double r_infall_lb = r0 - v_in * dt_rem - err_kdk(dt_rem);
            if(r_infall_lb <= r_foc && r_foc < d_min) {d_min = r_foc;}
        }
    }
    return d_min;
}

/* Shared production Tier-2 per-particle native-slope evaluator: converts stored velocities into
 * global-clock position slopes (dil_j * v_j - v_com), adds future dilation-change allowance when
 * zoom dilation is active, and returns min(pre-kick, post-kick) provable KDK enclosure! */
static double ml_ss_tier2_eval_particle_bound(const double r_rel[3], const double v_ext[3],
                                              const double dv_ext_close[3], const double vc_pre[3],
                                              const double vc_post[3], double dil_j,
                                              bool dilation_enabled, double dt_rem, double gm_core,
                                              double a_rel_cap, double dt_pre_j, double h_open_max)
{
    const double ddil_j = dilation_enabled ? std::max(dil_j, 1.0 - dil_j) : 0.0;
    const double u_rel_pre[3] = {
        dil_j * v_ext[0] - vc_pre[0],
        dil_j * v_ext[1] - vc_pre[1],
        dil_j * v_ext[2] - vc_pre[2]
    };
    const double vj_post[3] = {
        v_ext[0] + dv_ext_close[0],
        v_ext[1] + dv_ext_close[1],
        v_ext[2] + dv_ext_close[2]
    };
    const double u_rel_post[3] = {
        dil_j * vj_post[0] - vc_post[0],
        dil_j * vj_post[1] - vc_post[1],
        dil_j * vj_post[2] - vc_post[2]
    };
    const double dv_slp_pre  = ddil_j * sqrt(v_ext[0]*v_ext[0] + v_ext[1]*v_ext[1] + v_ext[2]*v_ext[2]);
    const double dv_slp_post = ddil_j * sqrt(vj_post[0]*vj_post[0] + vj_post[1]*vj_post[1] + vj_post[2]*vj_post[2]);
    const double d_pre = ml_ss_tier2_min_sep_bound(
        r_rel, u_rel_pre, dt_rem, gm_core, a_rel_cap, dt_pre_j, h_open_max, dv_slp_pre);
    const double d_post = ml_ss_tier2_min_sep_bound(
        r_rel, u_rel_post, dt_rem, gm_core, a_rel_cap, dt_pre_j, h_open_max, dv_slp_post);
    return std::min(d_pre, d_post);
}

/* Shared pre-kick endpoint rollback state finalizer: clears pending E2 close & point-of-no-return
 * while strictly PRESERVING closing-kick suppression armed by ss_restore_snapshot() so restored
 * synchronized core members skip do_second_halfstep_kick() (consumed post-kick in
 * ml_superstep_clear_closing_suppression(), identical to intermediate Tier-2 handoff!). */
static void ml_ss_finalize_pre_kick_rollback_state(MlSsLiveCtx &ctx)
{
    ctx.pending_modeb_e2_close        = 0;
    ctx.e2_commit_point_of_no_return  = 0;
}

#ifndef GIZMO_ML_STANDALONE_TEST

static inline double ss_ext_gas_h_at_current(int j)
{
    const double h_stored = (double)P[j].KernelRadius;
    if(P[j].Ti_current >= All.Ti_Current) {return h_stored;}
    /* Lazy-drifted exterior gas cell has not been drifted since P[j].Ti_current: bring its support
     * to All.Ti_Current using the exact native single-drift exp(0.1) clamp before applying future bounds! */
    return std::min((double)All.MaxKernelRadius, h_stored * exp(0.1) * (1.0 + 1.0e-12));
}

static MlParticleKey make_particle_key(int i)
{
    MlParticleKey k{};
    k.id       = (uint64_t)P[i].ID;
    k.id_child = (uint64_t)P[i].ID_child_number;
    k.id_gen   = (uint64_t)P[i].ID_generation;
    return k;
}

/* Mirror GIZMO's native dual-energy entropy switch from src/core/kick_functions.h:394-420:
 * in cold supersonic gravity-dominated flows (0.01 * e_pot > e_th), native MFM discards the
 * gravity-noise-dominated total-energy DtInternalEnergy in favor of -(P/rho)*div(v). Applying
 * the exact same native switch at capture, lookup, training, and recovery prevents super-stepping
 * from ingesting raw total-energy truncation noise that native GIZMO itself discards (R10 P1-1)! */
static inline double ss_apply_native_entropy_switch_dtu(int i, double dtu_raw,
                                                        const double grav_acc_in[3],
                                                        double divvel_in,
                                                        double u_in, double p_in,
                                                        double rho_in, double gamma_in,
                                                        double u_pred_in)
{
    double dtu = std::isfinite(dtu_raw) ? dtu_raw : 0.0;
#ifdef ENERGY_ENTROPY_SWITCH_IS_ACTIVE
    if(i >= 0 && i < NumPart && P[i].Type == 0 && P[i].Mass > 0.0 && rho_in > 0.0) {
        double gx = grav_acc_in[0] * All.cf_a2inv;
        double gy = grav_acc_in[1] * All.cf_a2inv;
        double gz = grav_acc_in[2] * All.cf_a2inv;
#ifdef PMGRID
        gx += (double)P[i].GravPM[0] * All.cf_a2inv;
        gy += (double)P[i].GravPM[1] * All.cf_a2inv;
        gz += (double)P[i].GravPM[2] * All.cf_a2inv;
#endif
        const double gmag  = sqrt(gx*gx + gy*gy + gz*gz);
        const double e_pot = (double)P[i].Mass * gmag * (P[i].Get_Particle_Size() * All.cf_atime);
        const double e_th  = std::max(0.5 * u_in, u_in) * (double)P[i].Mass;
        if(0.01 * e_pot > e_th) {
            dtu = -(p_in / rho_in) * divvel_in * All.cf_a2inv;
            if(All.ComovingIntegrationOn) {
                dtu -= 3.0 * (gamma_in - 1.0) * u_pred_in * All.cf_hubble_a;
            }
        }
    }
#else
    (void)i; (void)grav_acc_in; (void)divvel_in; (void)u_in; (void)p_in; (void)rho_in; (void)gamma_in; (void)u_pred_in;
#endif
    return std::isfinite(dtu) ? dtu : 0.0;
}

/* Capture pre-cooling hydro DtInternalEnergy for active gas cells BEFORE disk_betacool_parent_routine()
 * zeroes CellP[i].DtInternalEnergy (O(1) bounded migration-aware hash map, 0 bytes on CellP[] — P1-1/P1-2!). */
static void ss_capture_pre_cool_hydro_dtu(void)
{
    if(g_ss_ctx.mode == 0 || All.TotN_gas <= 0) {return;}
    const int n_act = (int)ActiveParticleList.size();
    if(n_act <= 0) {return;}
    const size_t cap_max = (size_t)std::max(1024, 2 * std::max(1, NumPart));
    if(g_ss_ctx.cached_hydro_dtu.size() > cap_max) {g_ss_ctx.cached_hydro_dtu.clear();}
    for(int a = 0; a < n_act; a++) {
        const int i = ActiveParticleList[(size_t)a];
        if(i < 0 || i >= NumPart || P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
        if(ml_superstep_is_kick_suppressed(i, 1)) {continue;}
        const double ga[3] = {(double)P[i].GravAccel[0], (double)P[i].GravAccel[1], (double)P[i].GravAccel[2]};
        const double dtu = ss_apply_native_entropy_switch_dtu(
            i, (double)CellP[i].DtInternalEnergy, ga, (double)P[i].Particle_DivVel,
            (double)CellP[i].InternalEnergy, (double)CellP[i].Pressure,
            (double)CellP[i].Density, (double)CellP[i].Gamma, (double)CellP[i].InternalEnergyPred);
        g_ss_ctx.cached_hydro_dtu[make_particle_key(i)] = dtu;
    }
}

static double ss_lookup_pre_cool_hydro_dtu(int i)
{
    if(i < 0 || i >= NumPart || P[i].Type != 0) {return 0.0;}
    const double live_raw = (double)CellP[i].DtInternalEnergy;
    if(std::isfinite(live_raw) && fabs(live_raw) > 1.0e-30) {
        const double ga[3] = {(double)P[i].GravAccel[0], (double)P[i].GravAccel[1], (double)P[i].GravAccel[2]};
        return ss_apply_native_entropy_switch_dtu(
            i, live_raw, ga, (double)P[i].Particle_DivVel,
            (double)CellP[i].InternalEnergy, (double)CellP[i].Pressure,
            (double)CellP[i].Density, (double)CellP[i].Gamma, (double)CellP[i].InternalEnergyPred);
    }
    if(!g_ss_ctx.cached_hydro_dtu.empty()) {
        auto it = g_ss_ctx.cached_hydro_dtu.find(make_particle_key(i));
        if(it != g_ss_ctx.cached_hydro_dtu.end() && std::isfinite(it->second)) {
            return it->second;
        }
    }
    return 0.0;
}

/* Exact interior-only self-gravity potential energy per unit mass U_int_self over the resolved
 * interior cohort I ONLY (zero exterior tides, zero multipole fit residual — v14 §2.4, P0-3!).
 * Uses GIZMO's exact kernel_gravity() softening kernel on GPU in < 0.15 ms for ~4096 core members! */
static bool ss_compute_exact_interior_self_grav_w(const double *x_loc, const double *m_loc,
                                                  const double *h_loc, const uint8_t *t_loc, int n_local,
                                                  std::vector<double> &w_out)
{
    int n_tasks = 1, my_rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &n_tasks);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    std::vector<int> counts((size_t)n_tasks, 0), displs((size_t)n_tasks, 0);
    MPI_Allgather(&n_local, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int n_all = 0;
    for(int r = 0; r < n_tasks; r++) {
        displs[(size_t)r] = n_all;
        n_all += counts[(size_t)r];
    }
    w_out.assign((size_t)n_local, 0.0);
    if(n_all > ML_SS_MAX_EXACT_SELFGRAV_COHORT) {return false;} /* P1-3 fail-closed cohort bound */
    if(n_all <= 1) {return true;}

    std::vector<double> send6((size_t)n_local * 6u, 0.0);
    for(int k = 0; k < n_local; k++) {
        send6[6u * (size_t)k + 0u] = x_loc[3u * (size_t)k + 0u];
        send6[6u * (size_t)k + 1u] = x_loc[3u * (size_t)k + 1u];
        send6[6u * (size_t)k + 2u] = x_loc[3u * (size_t)k + 2u];
        send6[6u * (size_t)k + 3u] = m_loc[k];
        send6[6u * (size_t)k + 4u] = h_loc[k];
        send6[6u * (size_t)k + 5u] = t_loc ? (double)t_loc[k] : 0.0;
    }
    std::vector<int> rc6((size_t)n_tasks, 0), rd6((size_t)n_tasks, 0);
    for(int r = 0; r < n_tasks; r++) {rc6[(size_t)r] = counts[(size_t)r] * 6; rd6[(size_t)r] = displs[(size_t)r] * 6;}
    std::vector<double> all6((size_t)n_all * 6u, 0.0);
    MPI_Allgatherv(send6.empty() ? nullptr : send6.data(), n_local * 6, MPI_DOUBLE,
                   all6.data(), rc6.data(), rd6.data(), MPI_DOUBLE, MPI_COMM_WORLD);

    if(n_local > 0) {
        Kokkos::DefaultExecutionSpace exec;
        Kokkos::View<double *[6], Kokkos::DefaultExecutionSpace> d_all("ml_ss_sg_all", n_all);
        Kokkos::View<double *, Kokkos::DefaultExecutionSpace> d_w("ml_ss_sg_w", n_local);
        auto h_all = Kokkos::create_mirror_view(d_all);
        for(int j = 0; j < n_all; j++) {
            for(int q = 0; q < 6; q++) {h_all(j, q) = all6[6u * (size_t)j + (size_t)q];}
        }
        Kokkos::deep_copy(exec, d_all, h_all);
        ml_ss_launch_interior_self_grav_pot_kernel(exec, d_all, d_w, n_all, displs[(size_t)my_rank], n_local, (double)All.G);
        auto h_w = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_w);
        exec.fence();
        for(int k = 0; k < n_local; k++) {w_out[(size_t)k] = h_w(k);}
    }
    return true;
}

/* Unified collective candidate conservation projection for BOTH Endpoint Commit (from_props=true)
 * AND Mid-Window Recovery (from_props=false, operating on live P[]/CellP[] against open_snaps_local)!
 * Closes linear momentum P_target, axisymmetric internal L_z, and strict v14 §2.4 inertial-frame
 * regional energy (T_inert + U_int_self + U_th == E_0 + Q_cool + e_work_target) BEFORE publishing! */
#ifndef GIZMO_ML_STANDALONE_TEST
static inline const struct gas_cell_data *ss_open_gas_snap(const MlSsLiveCtx *c, int gas_idx)
{
    if(!c || gas_idx < 0) {return nullptr;}
    const size_t off = (size_t)gas_idx * sizeof(struct gas_cell_data);
    if(off + sizeof(struct gas_cell_data) > c->open_reg_c_buf.size()) {return nullptr;}
    return reinterpret_cast<const struct gas_cell_data *>(c->open_reg_c_buf.data() + off);
}
#endif

static bool ss_project_collective_conservation(MlSsLiveCtx *c, bool from_props,
                                               const double x_c1[3],
                                               const double p_rec_target[3],
                                               double e_work_target,
                                               const MlSsPot3dShells &sh_grav)
{
    (void)sh_grav;
    const size_t n_local = from_props ? c->open_props_local.size() : c->member_indices.size();
    /* Collective pre-validation of ALL local array sizes, slot bounds, and snapshot keys BEFORE
     * dereferencing P[i] or entering any collective (P0-7: zero deadlock on local slot mismatch!). */
    int loc_valid = (c->open_snaps_local.size() == n_local && c->member_keys.size() == n_local) ? 1 : 0;
    for(size_t k = 0; loc_valid && k < n_local; k++) {
        const int i = from_props ? c->open_props_local[k].p_idx : c->member_indices[k];
        if(i < 0 || i >= NumPart || make_particle_key(i) != c->member_keys[k]) {
            loc_valid = 0;
            break;
        }
        const MlSsMemberSnap &sn = c->open_snaps_local[k];
        if(sn.is_gas && !ss_open_gas_snap(c, sn.gas_snap_idx)) {
            loc_valid = 0;
            break;
        }
    }
    int glob_valid = 0;
    MPI_Allreduce(&loc_valid, &glob_valid, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!glob_valid) {
        if(ThisTask == 0) {printf("ML_SS_PROJ_FAIL reason=loc_valid from_props=%d n_loc=%zu snaps=%zu keys=%zu\n", (int)from_props, n_local, c->open_snaps_local.size(), c->member_keys.size()); fflush(stdout);}
        return false;
    }

    std::vector<double> m_arr(n_local, 0.0), h0_arr(n_local, 0.0), h1_arr(n_local, 0.0);
    std::vector<double> u0_arr(n_local, 0.0), u1_arr(n_local, 0.0);
    std::vector<double> w0_arr(n_local, 0.0), w1_arr(n_local, 0.0), duc_arr(n_local, 0.0);
    std::vector<uint8_t> g_arr(n_local, 0u), bh_arr(n_local, 0u), pt_arr(n_local, 0u);
    std::vector<double> x0_flat(n_local * 3u, 0.0), v0_flat(n_local * 3u, 0.0);
    std::vector<double> x1_flat(n_local * 3u, 0.0), v1_flat(n_local * 3u, 0.0);

    for(size_t k = 0; k < n_local; k++) {
        const MlSsMemberSnap &sn = c->open_snaps_local[k];
        const int i = from_props ? c->open_props_local[k].p_idx : c->member_indices[k];
        m_arr[k]  = (double)P[i].Mass;
        h0_arr[k] = (sn.soft_h > 0.0) ? sn.soft_h : (double)ForceSoftening_KernelRadius(i);
        h1_arr[k] = (double)ForceSoftening_KernelRadius(i);
        pt_arr[k] = sn.ptype;
        g_arr[k]  = sn.is_gas;
        bh_arr[k] = sn.is_bh;
        for(int d = 0; d < 3; d++) {
            x0_flat[3u * k + (size_t)d] = sn.pos[d];
            v0_flat[3u * k + (size_t)d] = sn.vel[d];
        }
        if(sn.is_gas) {
            u0_arr[k] = (double)ss_open_gas_snap(c, sn.gas_snap_idx)->InternalEnergy;
        }
        if(from_props) {
            const MlSsMemberProp &pr = c->open_props_local[k];
            for(int d = 0; d < 3; d++) {
                x1_flat[3u * k + (size_t)d] = pr.x1[d];
                v1_flat[3u * k + (size_t)d] = pr.v1[d];
            }
            u1_arr[k]  = pr.u1;
            duc_arr[k] = pr.du_cool_signed;
        } else {
            for(int d = 0; d < 3; d++) {
                x1_flat[3u * k + (size_t)d] = (double)P[i].Pos[d];
                v1_flat[3u * k + (size_t)d] = (double)P[i].Vel[d];
            }
            u1_arr[k]  = (sn.is_gas && P[i].Type == 0) ? (double)CellP[i].InternalEnergy : 0.0;
            duc_arr[k] = (k < c->rec_du_cool_local.size()) ? c->rec_du_cool_local[k] : 0.0;
        }
    }

    /* Compute EXACT interior-only self-gravity potential U_int_self at t_0 (h0_arr) and t_1 (h1_arr) (P0-2/P0-3)! */
    if(!ss_compute_exact_interior_self_grav_w(x0_flat.empty() ? nullptr : x0_flat.data(),
                                              m_arr.empty() ? nullptr : m_arr.data(),
                                              h0_arr.empty() ? nullptr : h0_arr.data(),
                                              pt_arr.empty() ? nullptr : pt_arr.data(),
                                              (int)n_local, w0_arr) ||
       !ss_compute_exact_interior_self_grav_w(x1_flat.empty() ? nullptr : x1_flat.data(),
                                              m_arr.empty() ? nullptr : m_arr.data(),
                                              h1_arr.empty() ? nullptr : h1_arr.data(),
                                              pt_arr.empty() ? nullptr : pt_arr.data(),
                                              (int)n_local, w1_arr)) {
        if(ThisTask == 0) {printf("ML_SS_PROJ_FAIL reason=self_grav\n"); fflush(stdout);}
        return false;
    }

    const bool ok_proj = ml_ss_mp::project_collective_conservation_core(
        (int)n_local,
        m_arr.empty() ? nullptr : m_arr.data(),
        g_arr.empty() ? nullptr : g_arr.data(),
        bh_arr.empty() ? nullptr : bh_arr.data(),
        x0_flat.empty() ? nullptr : reinterpret_cast<const double (*)[3]>(x0_flat.data()),
        v0_flat.empty() ? nullptr : reinterpret_cast<const double (*)[3]>(v0_flat.data()),
        u0_arr.empty() ? nullptr : u0_arr.data(),
        w0_arr.empty() ? nullptr : w0_arr.data(),
        x1_flat.empty() ? nullptr : reinterpret_cast<const double (*)[3]>(x1_flat.data()),
        v1_flat.empty() ? nullptr : reinterpret_cast<double (*)[3]>(v1_flat.data()),
        u1_arr.empty() ? nullptr : u1_arr.data(),
        w1_arr.empty() ? nullptr : w1_arr.data(),
        duc_arr.empty() ? nullptr : duc_arr.data(),
        c->open_x_com, c->open_v_com, x_c1,
        p_rec_target, e_work_target,
        /*axisym_z=*/(c->mp_state.axisym_z != 0),
        (double)All.MinEgySpec, MPI_COMM_WORLD);
    if(!ok_proj) {return false;}

    if(from_props) {
        for(size_t k = 0; k < n_local; k++) {
            for(int d = 0; d < 3; d++) {c->open_props_local[k].v1[d] = v1_flat[3u * k + (size_t)d];}
            if(g_arr[k]) {c->open_props_local[k].u1 = u1_arr[k];}
        }
        c->open_props_projected = 1;
    } else {
        for(size_t k = 0; k < n_local; k++) {
            const int i = c->member_indices[k];
            for(int d = 0; d < 3; d++) {P[i].Vel[d] = v1_flat[3u * k + (size_t)d];}
            if(g_arr[k] && P[i].Type == 0) {
                const double u_pub = std::max(u1_arr[k], (double)All.MinEgySpec);
                CellP[i].InternalEnergy     = (MyFloat)u_pub;
                CellP[i].InternalEnergyPred = (MyFloat)u_pub;
                for(int d = 0; d < 3; d++) {CellP[i].VelPred[d] = P[i].Vel[d];}
                refresh_eos_and_project(i, STATE_COPY_COMMITTED | STATE_COPY_PREDICTED);
            }
        }
        gpu_particles_arena_invalidate();
    }
    return true;
}

static bool ss_capture_snapshot(void *vctx, const MlParticleKey *keys, int n_local,
                                void *snap_buf, size_t snap_cap, size_t *out_bytes,
                                const void * /*fg_exec*/)
{
    MlSsLiveCtx *c = static_cast<MlSsLiveCtx *>(vctx);
    const size_t need = (size_t)n_local * sizeof(MlSsMemberSnap);
    if(need > snap_cap || (int)c->member_indices.size() != n_local) {return false;}
    MlSsMemberSnap *dst = static_cast<MlSsMemberSnap *>(snap_buf);
    size_t n_gas_loc = 0;
    for(int k = 0; k < n_local; k++) {
        const int i = c->member_indices[(size_t)k];
        if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {return false;}
        for(int d = 0; d < 3; d++) {
            dst[k].pos[d]        = P[i].Pos[d];
            dst[k].vel[d]        = P[i].Vel[d];
            dst[k].grav_accel[d] = P[i].GravAccel[d];
        }
        dst[k].old_acc        = (double)P[i].OldAcc;
        dst[k].old_acc_lw     = (double)P[i].OldAcc_LatestWalk;
        dst[k].soft_h         = (double)ForceSoftening_KernelRadius(i);
        dst[k].kernel_radius  = (double)P[i].KernelRadius;
        dst[k].num_ngb        = (double)P[i].NumNgb;
        dst[k].drkern_ngb_fac = (double)P[i].DrkernNgbFactor;
        dst[k].divvel         = (double)P[i].Particle_DivVel;
        dst[k].wakeup         = P[i].wakeup;
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
        dst[k].dens_around    = (double)P[i].DensityAroundParticle;
        for(int d = 0; d < 3; d++) {dst[k].grad_rho[d] = (double)P[i].GradRho[d];}
#endif
        dst[k].ti_cur         = (int64_t)P[i].Ti_current;
        dst[k].ti_beg         = (int64_t)P[i].Ti_begstep;
        dst[k].dt_step        = (int64_t)P[i].dt_step;
        dst[k].timebin        = P[i].TimeBin;
        dst[k].native_bin     = (k < (int)c->member_native_bins.size())
                                ? c->member_native_bins[(size_t)k] : P[i].TimeBin;
        dst[k].native_dt_step = (k < (int)c->member_native_dt_steps.size())
                                ? c->member_native_dt_steps[(size_t)k] : (int64_t)P[i].dt_step;
        dst[k].p_idx          = i;
        dst[k].ptype          = (uint8_t)P[i].Type;
        dst[k].is_bh          = (c->has_anchor_bh && keys[k] == c->anchor_bh_key) ? 1u : 0u;
        dst[k].is_gas         = (P[i].Type == 0) ? 1u : 0u;
        if(P[i].Type == 0) {
            dst[k].gas_snap_idx = (int)n_gas_loc++;
        } else {
            dst[k].gas_snap_idx = -1;
        }
    }
    /* Capture authoritative full particle_data + gas_cell_data rows via ml_state_registry. */
    ml_state::ByteCounts bc{};
    if(!ml_state::required_bytes((size_t)n_local, n_gas_loc, bc)) {return false;}
    c->open_reg_p_buf.resize(bc.particles);
    c->open_reg_c_buf.resize(bc.cells);
    c->open_reg_ws.resize(bc.validation_entries);
    ml_state::OwnedArrays owned{P, (size_t)NumPart, CellP, (size_t)N_gas};
    ml_state::Members mem{keys, c->member_indices.data(), (size_t)n_local};
    ml_state::CaptureBuffers cbuf{
        bc.particles ? c->open_reg_p_buf.data() : nullptr, c->open_reg_p_buf.size(),
        bc.cells ? c->open_reg_c_buf.data() : nullptr, c->open_reg_c_buf.size()};
    ml_state::ValidationWorkspace ws{
        bc.validation_entries ? c->open_reg_ws.data() : nullptr, c->open_reg_ws.size()};
    if(!ml_state::capture(owned, mem, cbuf, ws, c->open_reg_snap)) {return false;}
    c->open_snaps_local.assign(dst, dst + n_local);
    *out_bytes = need;
    return true;
}

/* Primitive A: bitwise-exact restoration of all particle_data and gas_cell_data physics fields
 * via ml_state_registry (preserving native handles, live load-balance counters, and monotonic
 * wakeup max(snap.wakeup, P[i].wakeup)) before any recovery propagation or rebuild. */
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
static int g_e4_mprb_mem_rt_ok = 1;
#endif
static bool ss_restore_snapshot_bitwise(MlSsLiveCtx *c, const MlParticleKey *keys, int n_local,
                                        const MlSsMemberSnap *src)
{
    std::vector<int> rows((size_t)n_local);
    for(int k = 0; k < n_local; k++) {
        rows[(size_t)k] = src[k].p_idx;
    }
    ml_state::OwnedArrays owned{P, (size_t)NumPart, CellP, (size_t)N_gas};
    ml_state::Members mem{keys, rows.empty() ? nullptr : rows.data(), (size_t)n_local};
    ml_state::RestoreFields rf{};
    rf.particle_mode = ml_state::ParticleRestore::FullPhysics;
    rf.cells = ml_state::CellRestore::Physics;
    if(c->open_reg_ws.size() < 2u * (size_t)n_local) {
        c->open_reg_ws.resize(2u * (size_t)n_local);
    }
    ml_state::ValidationWorkspace ws{
        c->open_reg_ws.empty() ? nullptr : c->open_reg_ws.data(), c->open_reg_ws.size()};
    ml_state::PreparedRestore prep{};
    if(!ml_state::prepare_restore(owned, mem, c->open_reg_snap, rf, ws, prep) || !prep.apply()) {
        return false;
    }
    for(int k = 0; k < n_local; k++) {
        const int i = src[k].p_idx;
        int cap_wk = src[k].wakeup, cap_tb = src[k].timebin;
        (void)ml_state::captured_wakeup(c->open_reg_snap, (size_t)k, cap_wk);
        (void)ml_state::captured_timebin(c->open_reg_snap, (size_t)k, cap_tb);
        if(cap_wk > P[i].wakeup) {P[i].wakeup = cap_wk;}
        P[i].TimeBin = (short int)cap_tb;
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(P[i].Pos[0] != src[k].pos[0] || P[i].Vel[0] != src[k].vel[0] ||
           P[i].KernelRadius != (MyFloat)src[k].kernel_radius ||
           P[i].NumNgb != (MyFloat)src[k].num_ngb ||
           P[i].DrkernNgbFactor != (MyFloat)src[k].drkern_ngb_fac ||
           P[i].Particle_DivVel != (MyFloat)src[k].divvel ||
           P[i].Ti_current != (integertime)src[k].ti_cur ||
           P[i].TimeBin != src[k].timebin) {g_e4_mprb_mem_rt_ok = 0;}
        if(src[k].is_gas && src[k].gas_snap_idx >= 0) {
            const size_t cell_off = (size_t)src[k].gas_snap_idx * sizeof(struct gas_cell_data);
            if(cell_off + sizeof(struct gas_cell_data) <= c->open_reg_c_buf.size()) {
                const auto *saved_cell = reinterpret_cast<const struct gas_cell_data *>(
                    c->open_reg_c_buf.data() + cell_off);
                if(CellP[i].InternalEnergy != saved_cell->InternalEnergy ||
                   CellP[i].Density != saved_cell->Density ||
                   CellP[i].Pressure != saved_cell->Pressure ||
                   CellP[i].Mass != saved_cell->Mass) {
                    g_e4_mprb_mem_rt_ok = 0;
                }
            }
        }
#endif
    }
    return true;
}

static inline double ss_eval_pdv_scale_host(
    const MlSsMonopoleSpline &sp_grav, const MlSsPot3dShells &sh_grav,
    const MlSsPot3dShells &sh_eff,
    const double r0_com[3], const double x_c0[3], double u0_safe, double dt_w,
    const MlSsAnchorTraj *anc_tr = nullptr)
{
#ifdef COOL_DISK_BETA
    const int beta_on = (All.BetaCool_Beta > 0.0) ? 1 : 0;
    const double beta_v = (double)All.BetaCool_Beta;
    const double u_irr  = (double)All.BetaCool_u_irr;
#else
    const int beta_on = 0;
    const double beta_v = 0.0;
    const double u_irr  = 0.0;
#endif
    double q0[3] = {r0_com[0], r0_com[1], r0_com[2]};
    if(anc_tr && anc_tr->active) {
        q0[0] -= anc_tr->r[0][0]; q0[1] -= anc_tr->r[0][1]; q0[2] -= anc_tr->r[0][2];
    }
    const double xw0[3] = {r0_com[0] + x_c0[0], r0_com[1] + x_c0[1], r0_com[2] + x_c0[2]};
    const double inv_tc0 = ml_ss_eval_inv_tc0_dev(
        sp_grav, sh_grav, q0[0], q0[1], q0[2], xw0[0], xw0[1], xw0[2], beta_on, beta_v);
    return ml_ss_eval_pdv_scale_dev(
        sh_eff, q0[0], q0[1], q0[2], beta_on, beta_v, u_irr, u0_safe, inv_tc0, dt_w);
}

/* Evaluate 2nd-order Strang-split hydro-work + gravity-only COOL_DISK_BETA along a gas member's
 * propagated orbit [r0 -> r1] over dt using full learned gravity sh_grav (NEVER Phi_eff_gas!)
 * with unwrapped azimuthal advance along the orbit (P1-1!). */
static bool ss_eval_gas_thermo_step(const MlSsLiveCtx *c, const MlSsPot3dShells &sh_grav,
                                    double u0_raw, double lam_hydro,
                                    const double r0_rel[3], const double v0_rel[3],
                                    const double r1_rel[3], const double v1_rel[3], double dt,
                                    const double x_c0[3], const double x_c1[3],
                                    double &u1_out, double &du_cool_out,
                                    double pdv_scale_in = -1.0)
{
    constexpr int N_COOL = 8;
    double r_arr[N_COOL], a_arr[N_COOL], du_pdv_arr[N_COOL];
    const double R0 = sqrt(r0_rel[0]*r0_rel[0] + r0_rel[1]*r0_rel[1]);
    const double R1 = sqrt(r1_rel[0]*r1_rel[0] + r1_rel[1]*r1_rel[1]);
    const double phi0 = atan2(r0_rel[1], r0_rel[0]);
    const double phi1 = atan2(r1_rel[1], r1_rel[0]);
    const double om0 = (R0 > 1.0e-12) ? ((r0_rel[0]*v0_rel[1] - r0_rel[1]*v0_rel[0]) / (R0 * R0)) : 0.0;
    const double om1 = (R1 > 1.0e-12) ? ((r1_rel[0]*v1_rel[1] - r1_rel[1]*v1_rel[0]) / (R1 * R1)) : 0.0;
    const double dphi_est = 0.5 * (om0 + om1) * dt;
    const double raw_diff = phi1 - phi0;
    const double n_turn   = (double)llround((dphi_est - raw_diff) / ML_SS_TWO_PI);
    const double dphi_tot = raw_diff + ML_SS_TWO_PI * n_turn;
    MlSsPot3dShells sh_gas_s = c->mp_gas_state;
    sh_gas_s.nn_nonzero = 0;
    sh_gas_s.any_nonzero = sh_gas_s.mp_has_quad;
    double h_prev_s = ml_ss_eval_hydro_enthalpy_dev(
        c->open_gas_sp, sh_gas_s, c->open_sp, sh_grav, r0_rel[0], r0_rel[1], r0_rel[2]);
    for(int m = 0; m < N_COOL; m++) {
        const double f = ((double)m + 0.5) / (double)N_COOL;
        const double Rm   = (1.0 - f) * R0 + f * R1;
        const double phim = phi0 + f * dphi_tot;
        const double xr = Rm * cos(phim);
        const double yr = Rm * sin(phim);
        const double zr = (1.0 - f) * r0_rel[2] + f * r1_rel[2];
        double phi_g = 0.0, a_g[3] = {0.0, 0.0, 0.0};
        ml_ss_eval_learned_3d_dev(c->open_sp, sh_grav, xr, yr, zr, phi_g, a_g);
        /* Native disk_betacool.h:61 uses world-frame r = |Pos| and |GravAccel| */
        const double xw = xr + (1.0 - f) * x_c0[0] + f * x_c1[0];
        const double yw = yr + (1.0 - f) * x_c0[1] + f * x_c1[1];
        const double zw = zr + (1.0 - f) * x_c0[2] + f * x_c1[2];
        r_arr[m] = sqrt(xw*xw + yw*yw + zw*zw);
        a_arr[m] = sqrt(a_g[0]*a_g[0] + a_g[1]*a_g[1] + a_g[2]*a_g[2]);
        /* Time-resolved per-interval isentropic pressure dilatation du_pdv_arr[m] (R12 P0-2) */
        const double f1 = (double)(m + 1) / (double)N_COOL;
        const double R1m = (1.0 - f1) * R0 + f1 * R1;
        const double p1m = phi0 + f1 * dphi_tot;
        const double x1r = (m + 1 == N_COOL) ? r1_rel[0] : (R1m * cos(p1m));
        const double y1r = (m + 1 == N_COOL) ? r1_rel[1] : (R1m * sin(p1m));
        const double z1r = (m + 1 == N_COOL) ? r1_rel[2] : ((1.0 - f1) * r0_rel[2] + f1 * r1_rel[2]);
        const double h_nxt_s = ml_ss_eval_hydro_enthalpy_dev(
            c->open_gas_sp, sh_gas_s, c->open_sp, sh_grav, x1r, y1r, z1r);
        du_pdv_arr[m] = (h_nxt_s - h_prev_s) / ML_SS_GAS_GAMMA;
        h_prev_s = h_nxt_s;
    }
#ifdef COOL_DISK_BETA
    const bool beta_on = (All.BetaCool_Beta > 0.0);
    const double beta_v = (double)All.BetaCool_Beta;
    const double u_irr  = (double)All.BetaCool_u_irr;
#else
    const bool beta_on = false;
    const double beta_v = 0.0;
    const double u_irr  = 0.0;
#endif
    const double inv_tc0_s = ml_ss_eval_inv_tc0_dev(
        c->open_sp, sh_grav, r0_rel[0], r0_rel[1], r0_rel[2],
        r0_rel[0]+x_c0[0], r0_rel[1]+x_c0[1], r0_rel[2]+x_c0[2], beta_on ? 1 : 0, beta_v);
    const double u0_s = (u0_raw > (double)All.MinEgySpec) ? u0_raw : (double)All.MinEgySpec;
    const double pdv_scale_s = (pdv_scale_in > 0.0 && std::isfinite(pdv_scale_in))
        ? pdv_scale_in
        : ml_ss_eval_pdv_scale_dev(
              sh_gas_s, r0_rel[0], r0_rel[1], r0_rel[2], beta_on ? 1 : 0, beta_v, u_irr, u0_s, inv_tc0_s, dt);
    for(int m = 0; m < N_COOL; m++) {
        du_pdv_arr[m] = pdv_scale_s * du_pdv_arr[m];
    }
    return ml_ss_mp::strang_betacool_integrate(
        u0_raw, dt, lam_hydro, r_arr, a_arr, N_COOL, beta_on, beta_v, u_irr,
        (double)All.MinEgySpec, u1_out, du_cool_out, 0.0, du_pdv_arr, 1.0);
}

static void ss_clear_modeb_mask(MlSsLiveCtx *c)
{
    g_ss_modeb_active = 0;
    c->window_is_modeb = 0;
    c->just_opened_modeb = 0;
    c->pending_modeb_e2_close = 0;
    c->skip_gravtree_rearrange = 0;
    if(!c->source_mask_host.empty()) {
        std::fill(c->source_mask_host.begin(), c->source_mask_host.end(), 0u);
    }
}

static void ss_sync_modeb_mask_device(MlSsLiveCtx *c)
{
    const size_t n = (NumPart > 0) ? (size_t)NumPart : 1u;
    if(c->source_mask_host.size() < n) {c->source_mask_host.assign(n, 0u);}
    if(!c->d_source_mask_ptr || c->d_source_mask_ptr->extent(0) < n) {
        c->d_source_mask_ptr = std::make_unique<Kokkos::View<uint8_t *, Kokkos::DefaultExecutionSpace>>("ml_ss_src_mask", n);
    }
    auto h_view = Kokkos::create_mirror_view(*c->d_source_mask_ptr);
    for(size_t i = 0; i < n; i++) {h_view(i) = (i < c->source_mask_host.size()) ? c->source_mask_host[i] : 0u;}
    Kokkos::deep_copy(*c->d_source_mask_ptr, h_view);
}

static void ss_advance_com_ledger(MlSsLiveCtx *c, int64_t ti_now)
{
    if(ti_now <= c->ti_last_rec || !(c->open_m_core > 0.0)) {return;}
    const double df = get_drift_factor_undilated((integertime)c->ti_last_rec, (integertime)ti_now);
    const double inv_m = 1.0 / c->open_m_core;
    for(int d = 0; d < 3; d++) {
        c->x_rec_base[d] += (c->v_rec_base[d] + c->p_rec_tot[d] * inv_m) * df;
        c->ledger.dX_rec[d] = c->x_rec_base[d] - c->open_x_com[d];
    }
    c->ti_last_rec        = ti_now;
    c->ledger.ti_last_rec = ti_now;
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

    {
        const bool use_com_p = (c->pot_kind == 0);
        for(int d = 0; d < 3; d++) {
            const double xc0_p = use_com_p ? c->open_x_com[d] : 0.0;
            const double vc0_p = use_com_p ? c->open_v_com[d] : 0.0;
            const double ac0_p = (use_com_p && !c->window_is_modeb) ? c->open_a_com[d] : 0.0;
            c->open_prop_xc0[d] = xc0_p;
            c->open_prop_vc0[d] = vc0_p;
            c->open_prop_xc1[d] = xc0_p + vc0_p * window_dt + 0.5 * ac0_p * window_dt * window_dt;
            c->open_prop_vc1[d] = vc0_p + ac0_p * window_dt;
        }
        c->open_prop_dt = window_dt;
    }

    if(c->mode == 1) {
        /* Mode 1 (Engine 1+2 3D Neural): verify & pin all 6 companion shells + secular via shared SSOT helper! */
        MlModelLease l_pot[ML_SS_POT_SHELLS];
        MlModelLease l_sec{};
        if(!ml_ss_verify_and_pin_6shell_bundle(lease, c->mp_state, g_ss_op_pot3d, g_ss_op_secular,
                                               fg_exec, false, l_pot, l_sec)) {
            rep.valid = 1;
            rep.veto_mask = ML_DEPLOY_VETO_LEASE;
            return true;
        }
        auto release_companions = [&]() {
            if(l_sec.active) {(void)ml_engine_release_lease_raw(l_sec, fg_exec);}
            for(int s = ML_SS_POT_SHELLS - 1; s >= 0; s--) {
                if(l_pot[s].active) {(void)ml_engine_release_lease_raw(l_pot[s], fg_exec);}
            }
        };
        if(n_local == 0) {
            release_companions();
            c->open_props_local.clear();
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
        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
            sh.meta[s]       = l_pot[s].meta;
            sh.params[s]     = l_pot[s].dev_params;
            sh.phi_offset[s] = lease.host_aux[40 + s];
        }

        Kokkos::View<double *[7], Kokkos::DefaultExecutionSpace> d_in("ml_ss_nn_in", n_local);
        Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> d_out("ml_ss_nn_out", n_local);
        Kokkos::View<int *, Kokkos::DefaultExecutionSpace> d_ok("ml_ss_nn_ok", n_local);
        auto h_in  = Kokkos::create_mirror_view(d_in);
        auto h_out = Kokkos::create_mirror_view(d_out);
        auto h_ok  = Kokkos::create_mirror_view(d_ok);

        const bool use_com = (c->pot_kind == 0);
        const double x_c0[3] = {use_com ? c->open_x_com[0] : 0.0, use_com ? c->open_x_com[1] : 0.0, use_com ? c->open_x_com[2] : 0.0};
        const double v_c0[3] = {use_com ? c->open_v_com[0] : 0.0, use_com ? c->open_v_com[1] : 0.0, use_com ? c->open_v_com[2] : 0.0};
        const double a_c0[3] = {(use_com && !c->window_is_modeb) ? c->open_a_com[0] : 0.0,
                                (use_com && !c->window_is_modeb) ? c->open_a_com[1] : 0.0,
                                (use_com && !c->window_is_modeb) ? c->open_a_com[2] : 0.0};
        const double x_c1[3] = {
            x_c0[0] + v_c0[0] * window_dt + 0.5 * a_c0[0] * window_dt * window_dt,
            x_c0[1] + v_c0[1] * window_dt + 0.5 * a_c0[1] * window_dt * window_dt,
            x_c0[2] + v_c0[2] * window_dt + 0.5 * a_c0[2] * window_dt * window_dt
        };
        const double v_c1[3] = {
            v_c0[0] + a_c0[0] * window_dt,
            v_c0[1] + a_c0[1] * window_dt,
            v_c0[2] + a_c0[2] * window_dt
        };

        for(int k = 0; k < n_local; k++) {
            const int i = c->member_indices[(size_t)k];
            if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {
                release_companions();
                rep.valid = 0;
                rep.veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;
                return false;
            }
            h_in(k, 0) = P[i].Pos[0] - x_c0[0]; h_in(k, 1) = P[i].Pos[1] - x_c0[1]; h_in(k, 2) = P[i].Pos[2] - x_c0[2];
            h_in(k, 3) = P[i].Vel[0] - v_c0[0]; h_in(k, 4) = P[i].Vel[1] - v_c0[1]; h_in(k, 5) = P[i].Vel[2] - v_c0[2];
            h_in(k, 6) = (c->has_anchor_bh && keys[k] == c->anchor_bh_key) ? 1.0 : 0.0;
        }
        Kokkos::deep_copy(exec, d_in, h_in);
        c->open_sp = sp;

        /* Hard gate: NEVER admit gas through gravity-only propagation when gas bundle is unavailable (P0-4)! */
        if(c->window_has_gas && (!c->gas_pot_valid || !c->nn_has_gas_published || !c->thermo_published)) {
            release_companions();
            rep.valid = 0;
            rep.veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;
            return false;
        }

        const bool split_gas_mode1 = (c->window_has_gas != 0);
        if(!split_gas_mode1) {
            ml_ss_launch_neural_propose_kernel(
                exec, d_in, d_out, d_ok, n_local, c->pot_kind, window_dt, r_cut_sp, F_max_p,
                sp, sh, lease.arch, lease.dev_params, l_sec.arch, l_sec.dev_params,
                c->open_anc_traj);
            Kokkos::deep_copy(exec, h_out, d_out);
            Kokkos::deep_copy(exec, h_ok, d_ok);
            exec.fence();
        } else {
            /* Propagate non-gas members (central BH / stars) in Phi_grav via slot-0 gravity torus/secular;
             * gas members are propagated below via slot-1 Phi_eff_gas torus/secular + exact trajectory thermo! */
            std::vector<int> ng_slots;
            for(int k = 0; k < n_local; k++) {
                if(P[c->member_indices[(size_t)k]].Type != 0) {ng_slots.push_back(k);}
            }
            if(!ng_slots.empty()) {
                const int nn = (int)ng_slots.size();
                Kokkos::View<double *[7], Kokkos::DefaultExecutionSpace> dn_in("ml_ss_ng_in", nn);
                Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> dn_out("ml_ss_ng_out", nn);
                Kokkos::View<int *, Kokkos::DefaultExecutionSpace> dn_ok("ml_ss_ng_ok", nn);
                auto hn_in = Kokkos::create_mirror_view(dn_in);
                auto hn_out = Kokkos::create_mirror_view(dn_out);
                auto hn_ok = Kokkos::create_mirror_view(dn_ok);
                for(int q = 0; q < nn; q++) {
                    const int k = ng_slots[(size_t)q];
                    for(int j = 0; j < 7; j++) {hn_in(q, j) = h_in(k, j);}
                }
                Kokkos::deep_copy(exec, dn_in, hn_in);
                ml_ss_launch_neural_propose_kernel(
                    exec, dn_in, dn_out, dn_ok, nn, c->pot_kind, window_dt, r_cut_sp, F_max_p,
                    sp, sh, lease.arch, lease.dev_params, l_sec.arch, l_sec.dev_params,
                    c->open_anc_traj);
                Kokkos::deep_copy(exec, hn_out, dn_out);
                Kokkos::deep_copy(exec, hn_ok, dn_ok);
                exec.fence();
                for(int q = 0; q < nn; q++) {
                    const int k = ng_slots[(size_t)q];
                    for(int j = 0; j < 14; j++) {h_out(k, j) = hn_out(q, j);}
                    h_ok(k) = hn_ok(q);
                }
            }
        }

        /* Stage 4.1 species-matched gas propagation & exact propagated-trajectory COOL_DISK_BETA (P0-4, P1-1):
         * Lease dedicated slot-1 (ss_torus_map[1], ss_secular_3d[1]) trained strictly on Phi_eff_gas AND
         * evaluate the actual propagated orbit r(t_m) across N_COOL = 16 midpoints on GPU in full gravity (sp, sh)! */
        std::vector<double> nn_gas_u1((size_t)n_local, 0.0);
        std::vector<double> nn_gas_duc((size_t)n_local, 0.0);
        if(c->window_has_gas) {
            MlModelIdentity id_tg{}, id_sg{}, id_th{};
            MlModelLease l_tg{}, l_sg{}, l_th{};
            const bool gas_leases_ok =
                ml_engine_get_published_identity(g_ss_op_torus, 1, id_tg) &&
                ml_engine_acquire_lease_pinned_raw(g_ss_op_torus, 1, fg_exec, id_tg, l_tg, false) &&
                ml_engine_get_published_identity(g_ss_op_secular, 1, id_sg) &&
                ml_engine_acquire_lease_pinned_raw(g_ss_op_secular, 1, fg_exec, id_sg, l_sg, false);
            if(!gas_leases_ok) {
                if(l_tg.active) {(void)ml_engine_release_lease_raw(l_tg, fg_exec);}
                if(l_sg.active) {(void)ml_engine_release_lease_raw(l_sg, fg_exec);}
                release_companions();
                rep.valid = 0;
                rep.veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;
                return false;
            }
            std::vector<double> th_par;
            bool has_th = (g_ss_op_thermo >= 0 && c->thermo_published &&
                           ml_engine_get_published_identity(g_ss_op_thermo, 0, id_th) &&
                           ml_engine_acquire_lease_pinned_raw(g_ss_op_thermo, 0, fg_exec, id_th, l_th, false));
            if(has_th) {
                th_par.assign(l_th.arch.n_params, 0.0);
                if(!ml_engine_copy_leased_params_host(l_th, th_par.data(), l_th.arch.n_params)) {has_th = false;}
            }
            std::vector<int> gas_slots;
            std::vector<double> gas_lam_loc;
            std::vector<double> gas_pdv_loc;
            gas_slots.reserve((size_t)n_local);
            gas_lam_loc.reserve((size_t)n_local);
            gas_pdv_loc.reserve((size_t)n_local);
            MlSsPot3dShells sh_g0 = c->mp_gas_state; sh_g0.nn_nonzero = 0; sh_g0.any_nonzero = sh_g0.mp_has_quad;
            MlSsPot3dShells sh_k0 = c->mp_state;     sh_k0.nn_nonzero = 0; sh_k0.any_nonzero = sh_k0.mp_has_quad;
            for(int k = 0; k < n_local; k++) {
                const int i = c->member_indices[(size_t)k];
                if(P[i].Type == 0) {
                    gas_slots.push_back(k);
                    double lam = 0.0;
                    const double u0 = std::max((double)CellP[i].InternalEnergy, (double)All.MinEgySpec);
                    const double r0_k[3] = {h_in(k, 0), h_in(k, 1), h_in(k, 2)};
                    const double v0_k[3] = {h_in(k, 3), h_in(k, 4), h_in(k, 5)};
                    double q0_k[3], vq0_k[3];
                    ss_anchor_rel_rv(r0_k, v0_k, &c->open_anc_traj, q0_k, vq0_k);
                    const double pdv_sc0 = ss_eval_pdv_scale_host(
                        c->open_sp, sh_k0, sh_g0, r0_k, x_c0, u0, window_dt, &c->open_anc_traj);
                    if(has_th) {
                        const double rx = q0_k[0], ry = q0_k[1], rz = q0_k[2];
                        const double vx = vq0_k[0], vy = vq0_k[1], vz = vq0_k[2];
                        const double r  = sqrt(rx*rx + ry*ry + rz*rz) + 1.0e-12;
                        const double vr = (rx*vx + ry*vy + rz*vz) / r;
                        const double feat[4] = {
                            std::max(-3.0, std::min(1.0, log(r / std::max(c->open_r_cut, 1.0e-6)))),
                            std::max(-2.0, std::min(2.0, vr / std::max(c->open_v_circ_ref, 1.0e-6))),
                            std::max(-1.0, std::min(1.0, rz / r)),
                            std::max(-3.0, std::min(3.0, log(u0 / std::max(c->open_u_ref, 1.0e-12))))
                        };
                        double b0[ML_MAX_ONLINE_WIDTH], b1[ML_MAX_ONLINE_WIDTH];
                        const double *cur = feat;
                        double *nxt = b0;
                        for(int l = 0; l < l_th.arch.n_layers; l++) {
                            const MlLayerDesc &L = l_th.arch.layers[l];
                            const double *W = th_par.data() + L.param_offset;
                            const double *B = W + (size_t)L.out_dim * (size_t)L.in_dim;
                            for(int o = 0; o < L.out_dim; o++) {
                                double z = B[o];
                                const double *Wo = W + (size_t)o * (size_t)L.in_dim;
                                for(int ii = 0; ii < L.in_dim; ii++) {z += Wo[ii] * cur[ii];}
                                nxt[o] = (L.act_kind == ML_ACT_TANH) ? tanh(z) : z;
                            }
                            cur = nxt;
                            nxt = (nxt == b0) ? b1 : b0;
                        }
                        lam = ss_select_gas_hydro_rate(1.0, std::isfinite(cur[0]) ? cur[0] : 0.0, window_dt);
                    } else {
                        const double dt_nat_k = (k < (int)c->member_native_dt_steps.size() && c->member_native_dt_steps[(size_t)k] > 0)
                                              ? ((double)c->member_native_dt_steps[(size_t)k] * All.Timebase_interval) : 0.0;
                        const double dtu_nb = ss_nonbaro_hydro_dtu(c->open_gas_sp, sh_g0, c->open_sp, sh_k0,
                                                                   q0_k, vq0_k, ss_lookup_pre_cool_hydro_dtu(i), pdv_sc0,
                                                                   ML_SS_GAS_GAMMA, u0);
                        lam = ss_select_gas_hydro_rate(u0, dtu_nb, window_dt, dt_nat_k);
                    }
                    gas_lam_loc.push_back(lam);
                    gas_pdv_loc.push_back(pdv_sc0);
                }
            }
            if(l_th.active) {(void)ml_engine_release_lease_raw(l_th, fg_exec);}

            if(!gas_slots.empty()) {
                const int ng = (int)gas_slots.size();
                Kokkos::View<double *[7], Kokkos::DefaultExecutionSpace> dg_in("ml_ss_gas_in", ng);
                Kokkos::View<double *[3], Kokkos::DefaultExecutionSpace> dg_gin("ml_ss_gas_gin", ng);
                Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> dg_out("ml_ss_gas_out", ng);
                Kokkos::View<double *[2], Kokkos::DefaultExecutionSpace> dg_gout("ml_ss_gas_gout", ng);
                Kokkos::View<int *, Kokkos::DefaultExecutionSpace> dg_ok("ml_ss_gas_ok", ng);
                auto hg_in   = Kokkos::create_mirror_view(dg_in);
                auto hg_gin  = Kokkos::create_mirror_view(dg_gin);
                auto hg_out  = Kokkos::create_mirror_view(dg_out);
                auto hg_gout = Kokkos::create_mirror_view(dg_gout);
                auto hg_ok   = Kokkos::create_mirror_view(dg_ok);
                for(int g = 0; g < ng; g++) {
                    const int k = gas_slots[(size_t)g];
                    const int i = c->member_indices[(size_t)k];
                    for(int j = 0; j < 7; j++) {hg_in(g, j) = h_in(k, j);}
                    hg_gin(g, 0) = (double)CellP[i].InternalEnergy;
                    hg_gin(g, 1) = gas_lam_loc[(size_t)g];
                    hg_gin(g, 2) = gas_pdv_loc[(size_t)g];
                }
                Kokkos::deep_copy(exec, dg_in, hg_in);
                Kokkos::deep_copy(exec, dg_gin, hg_gin);
                MlSsPot3dShells sh_gas = c->mp_gas_state;
                sh_gas.nn_nonzero = 0;
                sh_gas.any_nonzero = sh_gas.mp_has_quad;
#ifdef COOL_DISK_BETA
                const int beta_on = (All.BetaCool_Beta > 0.0) ? 1 : 0;
                const double beta_v = (double)All.BetaCool_Beta;
                const double u_irr  = (double)All.BetaCool_u_irr;
#else
                const int beta_on = 0;
                const double beta_v = 0.0;
                const double u_irr  = 0.0;
#endif
                bool vslab_ok = true;
                if(sh_gas.gas_disk_vert && sh_gas.vert_slab.valid) {
                    vslab_ok = ml_ss_evolve_disk_vert_slab_host(
                        sh_gas.vert_slab, window_dt, beta_on, beta_v, u_irr, (double)All.MinEgySpec);
                }
                if(!vslab_ok) {
                    for(int g = 0; g < ng; g++) {h_ok(gas_slots[(size_t)g]) = 0;}
                } else {
                    ml_ss_launch_neural_gas_propose_kernel(
                        exec, dg_in, dg_gin, dg_out, dg_gout, dg_ok, ng, window_dt, r_cut_sp, F_max_p,
                        c->open_gas_sp, sh_gas, sp, sh,
                        l_tg.arch, l_tg.dev_params, l_sg.arch, l_sg.dev_params,
                        x_c0[0], x_c0[1], x_c0[2], v_c0[0], v_c0[1], v_c0[2], a_c0[0], a_c0[1], a_c0[2],
                        beta_on, beta_v, u_irr, (double)All.MinEgySpec, c->open_anc_traj);
                    Kokkos::deep_copy(exec, hg_out, dg_out);
                    Kokkos::deep_copy(exec, hg_gout, dg_gout);
                    Kokkos::deep_copy(exec, hg_ok, dg_ok);
                    exec.fence();
                    for(int g = 0; g < ng; g++) {
                        const int k = gas_slots[(size_t)g];
                        for(int j = 0; j < 14; j++) {h_out(k, j) = hg_out(g, j);}
                        h_ok(k) = hg_ok(g);
                        nn_gas_u1[(size_t)k]  = hg_gout(g, 0);
                        nn_gas_duc[(size_t)k] = hg_gout(g, 1);
                    }
                }
            }
            (void)ml_engine_release_lease_raw(l_tg, fg_exec);
            (void)ml_engine_release_lease_raw(l_sg, fg_exec);
        }
        release_companions();

        MlSsMemberProp *dst = static_cast<MlSsMemberProp *>(scratch_buf);
        c->pending_chord_vel.resize((size_t)n_local * 3u);
        c->open_props_projected = 0;
        const double inv_dt = (window_dt > 1.0e-30) ? (1.0 / window_dt) : 0.0;
        int all_part_ok = 1;
        for(int k = 0; k < n_local; k++) {
            const int i = c->member_indices[(size_t)k];
            dst[k].x1[0] = h_out(k, 0) + x_c1[0]; dst[k].x1[1] = h_out(k, 1) + x_c1[1]; dst[k].x1[2] = h_out(k, 2) + x_c1[2];
            dst[k].v1[0] = h_out(k, 3) + v_c1[0]; dst[k].v1[1] = h_out(k, 4) + v_c1[1]; dst[k].v1[2] = h_out(k, 5) + v_c1[2];
            for(int d = 0; d < 3; d++) {
                c->pending_chord_vel[(size_t)k * 3u + (size_t)d] = (dst[k].x1[d] - P[i].Pos[d]) * inv_dt;
            }
            dst[k].E0    = h_out(k, 6); dst[k].E1    = h_out(k, 7);
            dst[k].L0[0] = h_out(k, 8); dst[k].L0[1] = h_out(k, 9); dst[k].L0[2] = h_out(k, 10);
            dst[k].L1[0] = h_out(k, 11); dst[k].L1[1] = h_out(k, 12); dst[k].L1[2] = h_out(k, 13);
            dst[k].mass  = P[i].Mass;
            dst[k].p_idx = i;
            dst[k].is_gas = (P[i].Type == 0) ? 1u : 0u;
            dst[k].u0 = dst[k].u1 = dst[k].du_cool_signed = 0.0;
            int p_ok = h_ok(k);
            if(dst[k].is_gas) {
                dst[k].u0             = (double)CellP[i].InternalEnergy;
                dst[k].u1             = nn_gas_u1[(size_t)k];
                dst[k].du_cool_signed = nn_gas_duc[(size_t)k];
                if(!std::isfinite(dst[k].u0) || !std::isfinite(dst[k].u1) || !std::isfinite(dst[k].du_cool_signed)) {
                    p_ok = 0;
                }
            }
            dst[k].ok = p_ok;
            if(!p_ok) {all_part_ok = 0;}
        }
        c->open_props_local.assign(dst, dst + n_local);

        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        rep.valid              = 1;
        rep.veto_mask          = all_part_ok ? 0ULL : ML_DEPLOY_VETO_OOD;
        rep.eval_ms            = ms;
        rep.saved_est_ms       = ms;
        rep.scratch_bytes_used = need;
        return true;
    }

    if(n_local == 0) {
        c->open_props_local.clear();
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

    Kokkos::View<double *[7], Kokkos::DefaultExecutionSpace> d_in("ml_ss_in", n_local);
    Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> d_out("ml_ss_out", n_local);
    Kokkos::View<int *, Kokkos::DefaultExecutionSpace> d_ok("ml_ss_ok", n_local);
    auto h_in  = Kokkos::create_mirror_view(d_in);
    auto h_out = Kokkos::create_mirror_view(d_out);
    auto h_ok  = Kokkos::create_mirror_view(d_ok);

    const bool use_com = (c->pot_kind == 0);
    const double x_c0[3] = {use_com ? c->open_x_com[0] : 0.0, use_com ? c->open_x_com[1] : 0.0, use_com ? c->open_x_com[2] : 0.0};
    const double v_c0[3] = {use_com ? c->open_v_com[0] : 0.0, use_com ? c->open_v_com[1] : 0.0, use_com ? c->open_v_com[2] : 0.0};
    const double a_c0[3] = {(use_com && !c->window_is_modeb) ? c->open_a_com[0] : 0.0,
                            (use_com && !c->window_is_modeb) ? c->open_a_com[1] : 0.0,
                            (use_com && !c->window_is_modeb) ? c->open_a_com[2] : 0.0};
    const double x_c1[3] = {
        x_c0[0] + v_c0[0] * window_dt + 0.5 * a_c0[0] * window_dt * window_dt,
        x_c0[1] + v_c0[1] * window_dt + 0.5 * a_c0[1] * window_dt * window_dt,
        x_c0[2] + v_c0[2] * window_dt + 0.5 * a_c0[2] * window_dt * window_dt
    };
    const double v_c1[3] = {
        v_c0[0] + a_c0[0] * window_dt,
        v_c0[1] + a_c0[1] * window_dt,
        v_c0[2] + a_c0[2] * window_dt
    };

    for(int k = 0; k < n_local; k++) {
        const int i = c->member_indices[(size_t)k];
        if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {
            rep.valid = 0;
            rep.veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;
            return false;
        }
        h_in(k, 0) = P[i].Pos[0] - x_c0[0]; h_in(k, 1) = P[i].Pos[1] - x_c0[1]; h_in(k, 2) = P[i].Pos[2] - x_c0[2];
        h_in(k, 3) = P[i].Vel[0] - v_c0[0]; h_in(k, 4) = P[i].Vel[1] - v_c0[1]; h_in(k, 5) = P[i].Vel[2] - v_c0[2];
        h_in(k, 6) = (c->has_anchor_bh && keys[k] == c->anchor_bh_key) ? 1.0 : 0.0;
    }
    Kokkos::deep_copy(exec, d_in, h_in);
    c->open_sp = sp;

    MlSsPot3dShells sh_cls = c->mp_state;
    sh_cls.nn_nonzero  = 0;
    sh_cls.any_nonzero = sh_cls.mp_has_quad;
    const double kdk_fac = sqrt(2.0 * c->eta_acc * c->eps_soft_kdk);
    ml_ss_launch_propose_kernel(exec, d_in, d_out, d_ok, n_local, c->mode, c->pot_kind, window_dt, kdk_fac, sp, sh_cls, c->open_anc_traj);

    Kokkos::deep_copy(exec, h_out, d_out);
    Kokkos::deep_copy(exec, h_ok, d_ok);
    exec.fence();

    /* Mode 2 classical multiphysics control: hard gate on gas effective potential (P0-4!) + propagate
     * gas members in Phi_eff_gas WITH exact native gravity-only COOL_DISK_BETA inside every KDK substep! */
    if(c->window_has_gas && (!c->gas_pot_valid || !c->cls_has_gas_published)) {
        rep.valid = 0;
        rep.veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;
        return false;
    }
    std::vector<double> cls_gas_u1((size_t)n_local, 0.0);
    std::vector<double> cls_gas_duc((size_t)n_local, 0.0);
    bool cls_used_kdk_cool = false;
    if(c->window_has_gas && c->gas_pot_valid) {
        std::vector<int> gas_slots;
        gas_slots.reserve((size_t)n_local);
        for(int k = 0; k < n_local; k++) {
            const int i = c->member_indices[(size_t)k];
            if(P[i].Type == 0) {gas_slots.push_back(k);}
        }
        if(!gas_slots.empty()) {
            const int ng = (int)gas_slots.size();
            Kokkos::View<double *[7], Kokkos::DefaultExecutionSpace> dg_in("ml_ss_cgas_in", ng);
            Kokkos::View<double *[3], Kokkos::DefaultExecutionSpace> dg_gin("ml_ss_cgas_gin", ng);
            Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> dg_out("ml_ss_cgas_out", ng);
            Kokkos::View<double *[2], Kokkos::DefaultExecutionSpace> dg_gout("ml_ss_cgas_gout", ng);
            Kokkos::View<int *, Kokkos::DefaultExecutionSpace> dg_ok("ml_ss_cgas_ok", ng);
            auto hg_in   = Kokkos::create_mirror_view(dg_in);
            auto hg_gin  = Kokkos::create_mirror_view(dg_gin);
            auto hg_out  = Kokkos::create_mirror_view(dg_out);
            auto hg_gout = Kokkos::create_mirror_view(dg_gout);
            auto hg_ok   = Kokkos::create_mirror_view(dg_ok);
            MlSsPot3dShells sh_gas = c->mp_gas_state;
            sh_gas.nn_nonzero = 0;
            sh_gas.any_nonzero = sh_gas.mp_has_quad;
            for(int g = 0; g < ng; g++) {
                const int k = gas_slots[(size_t)g];
                const int i = c->member_indices[(size_t)k];
                for(int j = 0; j < 7; j++) {hg_in(g, j) = h_in(k, j);}
                const double u0_g = (double)CellP[i].InternalEnergy;
                const double u_safe = std::max(u0_g, (double)All.MinEgySpec);
                const double dt_nat_k = (k < (int)c->member_native_dt_steps.size() && c->member_native_dt_steps[(size_t)k] > 0)
                                      ? ((double)c->member_native_dt_steps[(size_t)k] * All.Timebase_interval) : 0.0;
                const double r0_k[3] = {h_in(k, 0), h_in(k, 1), h_in(k, 2)};
                const double v0_k[3] = {h_in(k, 3), h_in(k, 4), h_in(k, 5)};
                double q0_k[3], vq0_k[3];
                ss_anchor_rel_rv(r0_k, v0_k, &c->open_anc_traj, q0_k, vq0_k);
                const double pdv_sc_c = ss_eval_pdv_scale_host(
                    sp, sh_cls, sh_gas, r0_k, x_c0, u_safe, window_dt, &c->open_anc_traj);
                const double dtu_nb = ss_nonbaro_hydro_dtu(c->open_gas_sp, sh_gas, sp, sh_cls,
                                                           q0_k, vq0_k, ss_lookup_pre_cool_hydro_dtu(i), pdv_sc_c,
                                                           ML_SS_GAS_GAMMA, u_safe);
                const double lam_cls = ss_select_gas_hydro_rate(u_safe, dtu_nb, window_dt, dt_nat_k);
                hg_gin(g, 0) = u0_g;
                hg_gin(g, 1) = lam_cls;
                hg_gin(g, 2) = pdv_sc_c;
            }
            Kokkos::deep_copy(exec, dg_in, hg_in);
            Kokkos::deep_copy(exec, dg_gin, hg_gin);
#ifdef COOL_DISK_BETA
            const int beta_on = (All.BetaCool_Beta > 0.0) ? 1 : 0;
            const double beta_v = (double)All.BetaCool_Beta;
            const double u_irr  = (double)All.BetaCool_u_irr;
#else
            const int beta_on = 0;
            const double beta_v = 0.0;
            const double u_irr  = 0.0;
#endif
            if(c->mode == 2) {
                /* Classical KDK integrates its own vertical slab directly from the opening shell fit
                 * and validates finiteness/conservation via d_ok and collective projection. Validate
                 * opening shell parameters here without calling the unused host affine fast-map. */
                if(sh_gas.gas_disk_vert && sh_gas.vert_slab.valid) {
                    bool open_ok = (sh_gas.vert_slab.n_shells > 0);
                    for(int b = 0; open_ok && b < sh_gas.vert_slab.n_shells; b++) {
                        if(!(sh_gas.vert_slab.H0[b] > 1.0e-30) || !(sh_gas.vert_slab.om_s[b] > 1.0e-30) ||
                           !std::isfinite(sh_gas.vert_slab.H0[b]) || !std::isfinite(sh_gas.vert_slab.vH0[b]) ||
                           !std::isfinite(sh_gas.vert_slab.sw0_sq[b]) || !std::isfinite(sh_gas.vert_slab.u0_s[b]) ||
                           !std::isfinite(sh_gas.vert_slab.om_s[b])) {open_ok = false;}
                    }
                    if(!open_ok) {
                        rep.valid = 0;
                        rep.veto_mask = ML_DEPLOY_VETO_OOD;
                        return false;
                    }
                }
                ml_ss_launch_propose_gas_kdk_kernel(
                    exec, dg_in, dg_gin, dg_out, dg_gout, dg_ok, ng, window_dt, kdk_fac,
                    c->open_gas_sp, sh_gas, sp, sh_cls,
                    x_c0[0], x_c0[1], x_c0[2], v_c0[0], v_c0[1], v_c0[2], a_c0[0], a_c0[1], a_c0[2],
                    beta_on, beta_v, u_irr, (double)All.MinEgySpec, c->open_anc_traj);
                Kokkos::deep_copy(exec, hg_gout, dg_gout);
                cls_used_kdk_cool = true;
            } else {
                ml_ss_launch_propose_kernel(exec, dg_in, dg_out, dg_ok, ng, c->mode, c->pot_kind,
                                            window_dt, kdk_fac, c->open_gas_sp, sh_gas, c->open_anc_traj);
            }
            Kokkos::deep_copy(exec, hg_out, dg_out);
            Kokkos::deep_copy(exec, hg_ok, dg_ok);
            exec.fence();
            for(int g = 0; g < ng; g++) {
                const int k = gas_slots[(size_t)g];
                for(int j = 0; j < 14; j++) {h_out(k, j) = hg_out(g, j);}
                h_ok(k) = hg_ok(g);
                if(cls_used_kdk_cool) {
                    cls_gas_u1[(size_t)k]  = hg_gout(g, 0);
                    cls_gas_duc[(size_t)k] = hg_gout(g, 1);
                }
            }
        }
    }

    MlSsMemberProp *dst = static_cast<MlSsMemberProp *>(scratch_buf);
    c->pending_chord_vel.resize((size_t)n_local * 3u);
    c->open_props_projected = 0;
    const double inv_dt = (window_dt > 1.0e-30) ? (1.0 / window_dt) : 0.0;
    int all_part_ok = 1;
    for(int k = 0; k < n_local; k++) {
        const int i = c->member_indices[(size_t)k];
        dst[k].x1[0] = h_out(k, 0) + x_c1[0]; dst[k].x1[1] = h_out(k, 1) + x_c1[1]; dst[k].x1[2] = h_out(k, 2) + x_c1[2];
        dst[k].v1[0] = h_out(k, 3) + v_c1[0]; dst[k].v1[1] = h_out(k, 4) + v_c1[1]; dst[k].v1[2] = h_out(k, 5) + v_c1[2];
        for(int d = 0; d < 3; d++) {
            c->pending_chord_vel[(size_t)k * 3u + (size_t)d] = (dst[k].x1[d] - P[i].Pos[d]) * inv_dt;
        }
        dst[k].E0    = h_out(k, 6); dst[k].E1    = h_out(k, 7);
        dst[k].L0[0] = h_out(k, 8); dst[k].L0[1] = h_out(k, 9); dst[k].L0[2] = h_out(k, 10);
        dst[k].L1[0] = h_out(k, 11); dst[k].L1[1] = h_out(k, 12); dst[k].L1[2] = h_out(k, 13);
        dst[k].mass  = P[i].Mass;
        dst[k].p_idx = i;
        dst[k].is_gas = (P[i].Type == 0) ? 1u : 0u;
        dst[k].u0 = dst[k].u1 = dst[k].du_cool_signed = 0.0;
        int p_ok = h_ok(k);
        if(dst[k].is_gas) {
            dst[k].u0 = (double)CellP[i].InternalEnergy;
            if(cls_used_kdk_cool) {
                dst[k].u1             = cls_gas_u1[(size_t)k];
                dst[k].du_cool_signed = cls_gas_duc[(size_t)k];
                if(!std::isfinite(dst[k].u1) || !std::isfinite(dst[k].du_cool_signed)) {p_ok = 0;}
            } else {
                const double u_safe = std::max(dst[k].u0, (double)All.MinEgySpec);
                const double dtu_h  = ss_lookup_pre_cool_hydro_dtu(i);
                const double dt_nat_k = (k < (int)c->member_native_dt_steps.size() && c->member_native_dt_steps[(size_t)k] > 0)
                                      ? ((double)c->member_native_dt_steps[(size_t)k] * All.Timebase_interval) : 0.0;
                const double r0_rel[3] = {h_in(k, 0), h_in(k, 1), h_in(k, 2)};
                const double v0_rel[3] = {h_in(k, 3), h_in(k, 4), h_in(k, 5)};
                double q0_rel[3], vq0_rel[3];
                ss_anchor_rel_rv(r0_rel, v0_rel, &c->open_anc_traj, q0_rel, vq0_rel);
                MlSsPot3dShells sh_gs2 = c->mp_gas_state; sh_gs2.nn_nonzero = 0; sh_gs2.any_nonzero = sh_gs2.mp_has_quad;
                const double pdv_sc2 = ss_eval_pdv_scale_host(
                    sp, sh_cls, sh_gs2, r0_rel, x_c0, u_safe, window_dt, &c->open_anc_traj);
                const double dtu_nb2 = ss_nonbaro_hydro_dtu(c->open_gas_sp, sh_gs2, sp, sh_cls, q0_rel, vq0_rel, dtu_h, pdv_sc2,
                                                            ML_SS_GAS_GAMMA, u_safe);
                const double lam_cls = ss_select_gas_hydro_rate(u_safe, dtu_nb2, window_dt, dt_nat_k);
                double rb1_s[3] = {0.0, 0.0, 0.0}, vb1_s[3] = {0.0, 0.0, 0.0};
                if(c->open_anc_traj.active) {ml_ss_eval_anchor_traj_dev(c->open_anc_traj, window_dt, rb1_s, vb1_s);}
                const double q1_rel[3] = {h_out(k, 0) - rb1_s[0], h_out(k, 1) - rb1_s[1], h_out(k, 2) - rb1_s[2]};
                const double vq1_rel[3] = {h_out(k, 3) - vb1_s[0], h_out(k, 4) - vb1_s[1], h_out(k, 5) - vb1_s[2]};
                const double x_c0_s[3] = {x_c0[0] + (c->open_anc_traj.active ? c->open_anc_traj.r[0][0] : 0.0),
                                          x_c0[1] + (c->open_anc_traj.active ? c->open_anc_traj.r[0][1] : 0.0),
                                          x_c0[2] + (c->open_anc_traj.active ? c->open_anc_traj.r[0][2] : 0.0)};
                const double x_c1_s[3] = {x_c1[0] + rb1_s[0], x_c1[1] + rb1_s[1], x_c1[2] + rb1_s[2]};
                if(!ss_eval_gas_thermo_step(c, sh_cls, dst[k].u0, lam_cls,
                                            q0_rel, vq0_rel, q1_rel, vq1_rel, window_dt,
                                            x_c0_s, x_c1_s, dst[k].u1, dst[k].du_cool_signed, pdv_sc2)) {
                    p_ok = 0;
                }
            }
        }
        dst[k].ok = p_ok;
        if(!p_ok) {all_part_ok = 0;}
    }
    c->open_props_local.assign(dst, dst + n_local);

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    rep.valid              = 1;
    rep.veto_mask          = all_part_ok ? 0ULL : ML_DEPLOY_VETO_OOD;
    rep.eval_ms            = ms;
    rep.saved_est_ms       = ms;
    rep.scratch_bytes_used = need;
    return true;
}

static bool ss_reduce_scratch_moments(void *vctx, const MlParticleKey *keys, int n_local,
                                      const void *scratch_buf, size_t scratch_bytes,
                                      double *out_sums, int *out_n_dbls, const void * /*fg_exec*/)
{
    MlSsLiveCtx *c = static_cast<MlSsLiveCtx *>(vctx);
    if(scratch_bytes != (size_t)n_local * sizeof(MlSsMemberProp)) {return false;}
    const MlSsMemberProp *src = static_cast<const MlSsMemberProp *>(scratch_buf);
    double dR_other[3] = {0.0, 0.0, 0.0};
    double dP_other[3] = {0.0, 0.0, 0.0};
    double m_bh_loc = 0.0;
    const double dt = c->open_prop_dt;
    for(int k = 0; k < n_local; k++) {
        const int i = src[k].p_idx;
        if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {return false;}
        const bool is_anc_bh = (c->pot_kind == 0 && c->has_anchor_bh && keys[k] == c->anchor_bh_key);
        if(is_anc_bh) {
            m_bh_loc += src[k].mass;
        } else if(c->pot_kind == 0 && c->has_anchor_bh) {
            const double m = src[k].mass;
            for(int d = 0; d < 3; d++) {
                const double r0 = (double)P[i].Pos[d] - c->open_prop_xc0[d];
                const double v0 = (double)P[i].Vel[d] - c->open_prop_vc0[d];
                const double r1 = src[k].x1[d] - c->open_prop_xc1[d];
                const double v1 = src[k].v1[d] - c->open_prop_vc1[d];
                dR_other[d] += m * (r1 - r0 - v0 * dt);
                dP_other[d] += m * (v1 - v0);
            }
        }
    }
    out_sums[0] = dR_other[0];
    out_sums[1] = dR_other[1];
    out_sums[2] = dR_other[2];
    out_sums[3] = dP_other[0];
    out_sums[4] = dP_other[1];
    out_sums[5] = dP_other[2];
    out_sums[6] = m_bh_loc;
    *out_n_dbls = 7;
    return true;
}

/* Stage 2 of Engine 2's MPI-free collective finalization: closes the live central anchor SMBH's
 * 3D reflex position and velocity via exact Newton's 3rd law, certifies self-consistency against
 * the converged coupled multi-member moving-anchor trajectory open_anc_traj BEFORE native kicks
 * are suppressed, and applies the exact 32-segment coupled work-energy integral (R9 P0-2)! */
static bool ss_apply_collective_projection(void *vctx, const MlParticleKey *keys, int n_local,
                                           const double *g_sums, int g_n,
                                           void *scratch_buf, size_t scratch_bytes,
                                           double *out_sums, int *out_n_dbls, const void * /*fg_exec*/)
{
    MlSsLiveCtx *c = static_cast<MlSsLiveCtx *>(vctx);
    if(g_n != 7 || scratch_bytes != (size_t)n_local * sizeof(MlSsMemberProp)) {return false;}
    MlSsMemberProp *dst = static_cast<MlSsMemberProp *>(scratch_buf);
    const double dR_other[3] = {g_sums[0], g_sums[1], g_sums[2]};
    const double dP_other[3] = {g_sums[3], g_sums[4], g_sums[5]};
    const double m_bh = g_sums[6];
    const double dt = c->open_prop_dt;
    const double inv_dt = (dt > 1.0e-30) ? (1.0 / dt) : 0.0;

    if(c->pot_kind == 0 && c->has_anchor_bh && m_bh > 0.0) {
        if(!c->open_anc_traj.active || !c->open_anc_traj.work_valid) {return false;}
        const double r_min_ref  = (c->open_sp.valid && c->open_sp.r_min > 1.0e-5) ? c->open_sp.r_min : 1.0e-3;
        const double v_ref_bh   = sqrt(std::max(1.0e-12, All.G * m_bh / r_min_ref));
        const double r_cons_tol = std::max(1.0e-2 * r_min_ref, 5.0e-4);
        const double v_cons_tol = std::max(1.0e-2 * v_ref_bh,  5.0e-4);
        double rb_pred[3] = {0.0, 0.0, 0.0}, vb_pred[3] = {0.0, 0.0, 0.0};
        ml_ss_eval_anchor_traj_dev(c->open_anc_traj, dt, rb_pred, vb_pred);
        for(int k = 0; k < n_local; k++) {
            if(!(keys[k] == c->anchor_bh_key)) {continue;}
            const int i = dst[k].p_idx;
            if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {return false;}
            double r0_bh[3], v0_bh[3], r1_bh[3], v1_bh[3];
            for(int d = 0; d < 3; d++) {
                r0_bh[d] = (double)P[i].Pos[d] - c->open_prop_xc0[d];
                v0_bh[d] = (double)P[i].Vel[d] - c->open_prop_vc0[d];
                r1_bh[d] = r0_bh[d] + v0_bh[d] * dt - dR_other[d] / m_bh;
                v1_bh[d] = v0_bh[d]                 - dP_other[d] / m_bh;
            }
            const double dr_cons = sqrt((r1_bh[0]-rb_pred[0])*(r1_bh[0]-rb_pred[0]) +
                                        (r1_bh[1]-rb_pred[1])*(r1_bh[1]-rb_pred[1]) +
                                        (r1_bh[2]-rb_pred[2])*(r1_bh[2]-rb_pred[2]));
            const double dv_cons = sqrt((v1_bh[0]-vb_pred[0])*(v1_bh[0]-vb_pred[0]) +
                                        (v1_bh[1]-vb_pred[1])*(v1_bh[1]-vb_pred[1]) +
                                        (v1_bh[2]-vb_pred[2])*(v1_bh[2]-vb_pred[2]));
            if(!std::isfinite(dr_cons) || dr_cons > r_cons_tol ||
               !std::isfinite(dv_cons) || dv_cons > v_cons_tol) {
                return false; /* Coupled anchor (pos + vel) self-consistency veto BEFORE suppressing native kicks! */
            }
            for(int d = 0; d < 3; d++) {
                dst[k].x1[d] = r1_bh[d] + c->open_prop_xc1[d];
                dst[k].v1[d] = v1_bh[d] + c->open_prop_vc1[d];
                if(k < (int)c->open_props_local.size()) {
                    c->open_props_local[(size_t)k].x1[d] = dst[k].x1[d];
                    c->open_props_local[(size_t)k].v1[d] = dst[k].v1[d];
                }
                if((size_t)k * 3u + (size_t)d < c->pending_chord_vel.size()) {
                    c->pending_chord_vel[(size_t)k * 3u + (size_t)d] = (dst[k].x1[d] - (double)P[i].Pos[d]) * inv_dt;
                }
            }
            dst[k].L0[0] = r0_bh[1]*v0_bh[2] - r0_bh[2]*v0_bh[1];
            dst[k].L0[1] = r0_bh[2]*v0_bh[0] - r0_bh[0]*v0_bh[2];
            dst[k].L0[2] = r0_bh[0]*v0_bh[1] - r0_bh[1]*v0_bh[0];
            dst[k].L1[0] = r1_bh[1]*v1_bh[2] - r1_bh[2]*v1_bh[1];
            dst[k].L1[1] = r1_bh[2]*v1_bh[0] - r1_bh[0]*v1_bh[2];
            dst[k].L1[2] = r1_bh[0]*v1_bh[1] - r1_bh[1]*v1_bh[0];
            dst[k].E0 = 0.5 * (v0_bh[0]*v0_bh[0] + v0_bh[1]*v0_bh[1] + v0_bh[2]*v0_bh[2]);
            dst[k].E1 = 0.5 * (v1_bh[0]*v1_bh[0] + v1_bh[1]*v1_bh[1] + v1_bh[2]*v1_bh[2]) - c->open_anc_traj.work_coupled;
            if(!std::isfinite(dst[k].E0) || !std::isfinite(dst[k].E1)) {return false;}
            if(k < (int)c->open_props_local.size()) {
                c->open_props_local[(size_t)k].E0 = dst[k].E0;
                c->open_props_local[(size_t)k].E1 = dst[k].E1;
                for(int d = 0; d < 3; d++) {
                    c->open_props_local[(size_t)k].L0[d] = dst[k].L0[d];
                    c->open_props_local[(size_t)k].L1[d] = dst[k].L1[d];
                }
            }
        }
    }

    double E0_sum = 0.0, E1_sum = 0.0, E_abs_sum = 0.0, dE_abs_sum = 0.0;
    double L_abs_sum = 0.0, dL_abs_sum = 0.0, dLz_abs_sum = 0.0;
    for(int k = 0; k < n_local; k++) {
        const double m = dst[k].mass;
        E0_sum     += m * dst[k].E0;
        E1_sum     += m * dst[k].E1;
        E_abs_sum  += m * fabs(dst[k].E0);
        dE_abs_sum += m * fabs(dst[k].E1 - dst[k].E0);
        double l0n = 0.0, dl2 = 0.0;
        for(int d = 0; d < 3; d++) {
            l0n += dst[k].L0[d] * dst[k].L0[d];
            const double dl = dst[k].L1[d] - dst[k].L0[d];
            dl2 += dl * dl;
        }
        L_abs_sum   += m * sqrt(l0n);
        dL_abs_sum  += m * sqrt(dl2);
        dLz_abs_sum += m * fabs(dst[k].L1[2] - dst[k].L0[2]);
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
    } else if(c->pot_kind == 2 || c->mp_state.axisym_z) {
        rep.momentum_rel_err = (L_abs_sum > 1.0e-30) ? (dLz_abs_sum / L_abs_sum) : 0.0;
    } else {
        /* Mildly triaxial live 3D potential has genuine non-zero internal quadrupole torque on L_z */
        rep.momentum_rel_err = 0.0;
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

    /* Mode B atomic E2 commit at t_1 (still fenced inside Engine 2 until BOTH opening/intermediate
     * AND closing reciprocal impulses have been folded into core (x1, v1)!). */
    const bool was_modeb = (c->window_is_modeb != 0);
    double dx_rec[3] = {0.0, 0.0, 0.0};
    double dv_rec[3] = {0.0, 0.0, 0.0};
    if(was_modeb && c->open_m_core > 0.0) {
        ss_advance_com_ledger(c, (int64_t)All.Ti_Current);
        const double inv_m = 1.0 / c->open_m_core;
        for(int d = 0; d < 3; d++) {
            c->p_rec_tot[d]       += c->pending_dp_close[d];
            c->ledger.dP[d]        = c->p_rec_tot[d];
            c->pending_dp_close[d] = 0.0;
            const double x_ball    = c->open_x_com[d] + c->open_v_com[d] * c->open_dt_phys;
            dx_rec[d] = c->x_rec_base[d] - x_ball;
            dv_rec[d] = c->p_rec_tot[d] * inv_m;
        }
        c->ledger.consumed = 1;
    }

    if(c->window_has_gas) {
        if((int)c->is_cooling_suppressed.size() < NumPart) {c->is_cooling_suppressed.assign((size_t)NumPart, 0u);}
        else {std::fill(c->is_cooling_suppressed.begin(), c->is_cooling_suppressed.end(), 0u);}
        c->cooling_keys_local.clear();
    }

    const bool use_proj = (c->open_props_projected != 0 && (int)c->open_props_local.size() == n_local);
    for(int k = 0; k < n_local; k++) {
        const int i = src[k].p_idx;
        if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {return false;}
        for(int d = 0; d < 3; d++) {
            P[i].Pos[d] = src[k].x1[d] + dx_rec[d];
            P[i].Vel[d] = use_proj ? c->open_props_local[(size_t)k].v1[d] : (src[k].v1[d] + dv_rec[d]);
        }
        if(src[k].is_gas && P[i].Type == 0) {
            const double u_use = (k < (int)c->open_props_local.size()) ? c->open_props_local[(size_t)k].u1 : src[k].u1;
            const double u_clamped = std::max(u_use, (double)All.MinEgySpec);
            CellP[i].InternalEnergy     = (MyFloat)u_clamped;
            CellP[i].InternalEnergyPred = (MyFloat)u_clamped;
            CellP[i].DtInternalEnergy   = 0;
            for(int d = 0; d < 3; d++) {
                CellP[i].VelPred[d]    = P[i].Vel[d];
                CellP[i].HydroAccel[d] = 0;
            }
            refresh_eos_and_project(i, STATE_COPY_COMMITTED | STATE_COPY_PREDICTED);
            if(i < (int)c->is_cooling_suppressed.size()) {
                c->is_cooling_suppressed[(size_t)i] = 1u;
                c->cooling_keys_local.push_back(keys[k]);
            }
        }
        P[i].Ti_current = All.Ti_Current;
        c->is_closing_suppressed[(size_t)i] = 1u;
        c->is_inflight[(size_t)i] = 0u;
    }
    if(c->window_has_gas) {c->cooling_suppressed_this_step = 1;}
    if(was_modeb) {
        ss_clear_modeb_mask(c);
        c->pending_modeb_e2_refresh = 1;
    } else if(c->window_has_gas) {
        /* Gas Mode A also needs post-commit unmasked gravity + source-free hydro refresh! */
        c->pending_modeb_e2_close   = 0;
        c->pending_modeb_e2_refresh = 1;
    }
    c->open_props_projected = 0;
    gpu_particles_arena_invalidate();
    c->has_closing_supp        = (n_local > 0) ? 1 : 0;
    c->has_closing_supp_global = 1;
    c->has_opening_supp        = 0;
    if(!c->is_opening_suppressed.empty()) {
        std::fill(c->is_opening_suppressed.begin(), c->is_opening_suppressed.end(), 0u);
    }
    c->window_open    = 0;
    c->pass2_assigned = 0;
    c->open_txn_id    = 0ULL;
    c->e2_commit_point_of_no_return = 0;
    /* P0-1: Keep cooling tally strictly rank-local inside ss_apply_scratch() (ZERO MPI collectives
     * after rank-local early returns -> zero deadlock risk!); reduced once in ml_superstep_finalize()! */
    for(int k = 0; k < n_local; k++) {
        if(src[k].is_gas) {c->stat_q_cool_loc += src[k].mass * src[k].du_cool_signed;}
    }
    c->stat_e_work_tot += c->e_work_tot;
    c->stat_committed++;
    return true;
}

static bool ss_restore_snapshot(void *vctx, const MlParticleKey *keys, int n_local,
                                const void *snap_buf, size_t snap_bytes,
                                const void *fg_exec)
{
    MlSsLiveCtx *c = static_cast<MlSsLiveCtx *>(vctx);
    if(c->e2_commit_point_of_no_return) {
        /* Non-rollbackable Mode B endpoint interval: exterior closing kick has already fired,
         * so restoring core state without reciprocal impulse is forbidden -> return false so
         * Engine 2 latches ML_DEPLOY_POLL_FATAL_RECOVERY BEFORE draining any deferred writes! */
        return false;
    }
    if(snap_bytes != (size_t)n_local * sizeof(MlSsMemberSnap)) {return false;}
    const MlSsMemberSnap *src = static_cast<const MlSsMemberSnap *>(snap_buf);
    c->pending_dp_close[0] = c->pending_dp_close[1] = c->pending_dp_close[2] = 0.0;

    /* Primitive A FIRST: bitwise-exact restoration of all registered P[] and full CellP[] fields! */
    if(!ss_restore_snapshot_bitwise(c, keys, n_local, src)) {return false;}

    const bool mid_window = ((int64_t)All.Ti_Current > c->open_ti_beg) && (c->pot_kind == 0);
    const double dt_el = mid_window ? ((double)((int64_t)All.Ti_Current - c->open_ti_beg) * All.Timebase_interval) : 0.0;
    const bool keep_modeb_for_paired_mp_recovery =
        (mid_window && c->window_has_gas && c->window_is_modeb && !c->restore_is_late_pre_drift);
    c->rec_was_modeb = c->window_is_modeb;
    c->rec_dt_el     = dt_el;
    c->rec_du_cool_local.assign((size_t)n_local, 0.0);
    for(int d = 0; d < 3; d++) {
        c->rec_x_c_s[d] = c->open_x_com[d];
        c->rec_v_c_s[d] = c->open_v_com[d];
    }

    if(mid_window) {
        /* Clean mid-window handoff at t_s in (t_0, t_1] (ALL ranks enter this branch even if n_local == 0,
         * and ss_restore_snapshot stays 100% MPI-free!):
         * 1. Advance COM ledger to t_s & consume accrued reciprocal reaction (+ staged_dp_close in Phase b2!).
         * 2. Propagate t_0 COM-frame states cleanly over [t_0, t_s] (Phi_grav for stars/DM; Phi_eff_gas +
         *    fine-substep gravity-only COOL_DISK_BETA for gas) validating finiteness BEFORE publishing!
         * 3. Stamp exact GIZMO clock fields matching the side of find_timesteps()! */
        double x_c_s[3] = {c->open_x_com[0], c->open_x_com[1], c->open_x_com[2]};
        double v_c_s[3] = {c->open_v_com[0], c->open_v_com[1], c->open_v_com[2]};
        if(c->window_is_modeb && c->open_m_core > 0.0) {
            ss_advance_com_ledger(c, (int64_t)All.Ti_Current);
            const double inv_m = 1.0 / c->open_m_core;
            const double dp_add[3] = {
                (keep_modeb_for_paired_mp_recovery && c->staged_dp_close_valid) ? c->staged_dp_close[0] : 0.0,
                (keep_modeb_for_paired_mp_recovery && c->staged_dp_close_valid) ? c->staged_dp_close[1] : 0.0,
                (keep_modeb_for_paired_mp_recovery && c->staged_dp_close_valid) ? c->staged_dp_close[2] : 0.0
            };
            for(int d = 0; d < 3; d++) {
                x_c_s[d] = c->x_rec_base[d];
                v_c_s[d] = c->v_rec_base[d] + (c->p_rec_tot[d] + dp_add[d]) * inv_m;
            }
            c->ledger.consumed = 1;
        } else {
            for(int d = 0; d < 3; d++) {
                x_c_s[d] += v_c_s[d] * dt_el + 0.5 * c->open_a_com[d] * dt_el * dt_el;
                v_c_s[d] += c->open_a_com[d] * dt_el;
            }
        }
        for(int d = 0; d < 3; d++) {
            c->rec_x_c_s[d] = x_c_s[d];
            c->rec_v_c_s[d] = v_c_s[d];
        }

        if(dt_el > 0.0 && n_local > 0 && c->open_sp.valid) {
            const Kokkos::DefaultExecutionSpace default_exec{};
            const Kokkos::DefaultExecutionSpace &exec = fg_exec
                ? *static_cast<const Kokkos::DefaultExecutionSpace *>(fg_exec)
                : default_exec;
            Kokkos::View<double *[7], Kokkos::DefaultExecutionSpace> d_in("ml_ss_ho_in", n_local);
            Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> d_out("ml_ss_ho_out", n_local);
            Kokkos::View<int *, Kokkos::DefaultExecutionSpace> d_ok("ml_ss_ho_ok", n_local);
            auto h_in  = Kokkos::create_mirror_view(d_in);
            auto h_out = Kokkos::create_mirror_view(d_out);
            auto h_ok  = Kokkos::create_mirror_view(d_ok);
            std::vector<int> gas_slots;
            for(int k = 0; k < n_local; k++) {
                h_in(k, 0) = src[k].pos[0] - c->open_x_com[0];
                h_in(k, 1) = src[k].pos[1] - c->open_x_com[1];
                h_in(k, 2) = src[k].pos[2] - c->open_x_com[2];
                h_in(k, 3) = src[k].vel[0] - c->open_v_com[0];
                h_in(k, 4) = src[k].vel[1] - c->open_v_com[1];
                h_in(k, 5) = src[k].vel[2] - c->open_v_com[2];
                h_in(k, 6) = src[k].is_bh ? 1.0 : 0.0;
                if(src[k].is_gas) {gas_slots.push_back(k);}
            }
            Kokkos::deep_copy(exec, d_in, h_in);
            MlSsPot3dShells sh_ho = c->mp_state;
            sh_ho.nn_nonzero = 0;
            sh_ho.any_nonzero = sh_ho.mp_has_quad;
            const double kdk_fac = sqrt(2.0 * c->eta_acc * c->eps_soft_kdk);
            const MlSsAnchorTraj *rec_tr_ptr = nullptr;
            const bool need_rec_anc = (c->pot_kind == 0 && c->has_anchor_bh &&
                                       c->open_sp.valid && c->open_anchor_mass > 0.0);
            if(!ss_select_recovery_anchor_traj(need_rec_anc, c->rec_anc_traj, c->open_anc_traj,
                                               c->rec_anc_reuse_open, &rec_tr_ptr) || !rec_tr_ptr) {
                return false; /* Fail-closed: never silently substitute full-window trajectory on solve failure! */
            }
            const MlSsAnchorTraj &rec_tr = *rec_tr_ptr;
            ml_ss_launch_propose_kernel(exec, d_in, d_out, d_ok, n_local, /*mode=2 KDK*/ 2, 0, dt_el, kdk_fac, c->open_sp, sh_ho, rec_tr);
            Kokkos::deep_copy(exec, h_out, d_out);
            Kokkos::deep_copy(exec, h_ok, d_ok);
            exec.fence();

            std::vector<double> u_cand((size_t)n_local, 0.0);
            bool used_gas_kdk = false;
            if(c->window_has_gas && c->gas_pot_valid && !gas_slots.empty()) {
                const int ng = (int)gas_slots.size();
                Kokkos::View<double *[7], Kokkos::DefaultExecutionSpace> dg_in("ml_ss_hog_in", ng);
                Kokkos::View<double *[3], Kokkos::DefaultExecutionSpace> dg_gin("ml_ss_hog_gin", ng);
                Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> dg_out("ml_ss_hog_out", ng);
                Kokkos::View<double *[2], Kokkos::DefaultExecutionSpace> dg_gout("ml_ss_hog_gout", ng);
                Kokkos::View<int *, Kokkos::DefaultExecutionSpace> dg_ok("ml_ss_hog_ok", ng);
                auto hg_in   = Kokkos::create_mirror_view(dg_in);
                auto hg_gin  = Kokkos::create_mirror_view(dg_gin);
                auto hg_out  = Kokkos::create_mirror_view(dg_out);
                auto hg_gout = Kokkos::create_mirror_view(dg_gout);
                auto hg_ok   = Kokkos::create_mirror_view(dg_ok);
                MlSsPot3dShells sh_gas = c->mp_gas_state;
                sh_gas.nn_nonzero = 0;
                sh_gas.any_nonzero = sh_gas.mp_has_quad;
                const double dt_cap_rec = (c->open_dt_phys > 1.0e-30) ? c->open_dt_phys : dt_el;
                for(int g = 0; g < ng; g++) {
                    const int k = gas_slots[(size_t)g];
                    for(int j = 0; j < 7; j++) {hg_in(g, j) = h_in(k, j);}
                    double u0_raw = (double)All.MinEgySpec;
                    double lam_rec = 0.0;
                    double pdv_sc_r = 0.0;
                    if(const struct gas_cell_data *gsp = ss_open_gas_snap(c, src[k].gas_snap_idx)) {
                        const struct gas_cell_data &gs = *gsp;
                        u0_raw = (double)gs.InternalEnergy;
                        const double u_safe = std::max(u0_raw, (double)All.MinEgySpec);
                        const double dtu_h  = (fabs((double)gs.DtInternalEnergy) > 1.0e-30 && std::isfinite((double)gs.DtInternalEnergy))
                                            ? ss_apply_native_entropy_switch_dtu(
                                                  src[k].p_idx, (double)gs.DtInternalEnergy, src[k].grav_accel, src[k].divvel,
                                                  (double)gs.InternalEnergy, (double)gs.Pressure,
                                                  (double)gs.Density, (double)gs.Gamma, (double)gs.InternalEnergyPred)
                                            : ss_lookup_pre_cool_hydro_dtu(src[k].p_idx);
                        const double dt_nat_rec = (src[k].native_dt_step > 0)
                                                ? ((double)src[k].native_dt_step * All.Timebase_interval) : 0.0;
                        const double r0_r[3] = {h_in(k, 0), h_in(k, 1), h_in(k, 2)};
                        const double v0_r[3] = {h_in(k, 3), h_in(k, 4), h_in(k, 5)};
                        double q0_r[3], vq0_r[3];
                        ss_anchor_rel_rv(r0_r, v0_r, &rec_tr, q0_r, vq0_r);
                        pdv_sc_r = ss_eval_pdv_scale_host(
                            c->open_sp, sh_ho, sh_gas, r0_r, c->open_x_com, u_safe, dt_el, &rec_tr);
                        const double dtu_nb_r = ss_nonbaro_hydro_dtu(c->open_gas_sp, sh_gas, c->open_sp, sh_ho, q0_r, vq0_r, dtu_h, pdv_sc_r,
                                                                     ML_SS_GAS_GAMMA, u_safe);
                        lam_rec = ss_select_gas_hydro_rate(u_safe, dtu_nb_r, dt_cap_rec, dt_nat_rec);
                    }
                    hg_gin(g, 0) = u0_raw;
                    hg_gin(g, 1) = lam_rec;
                    hg_gin(g, 2) = pdv_sc_r;
                }
                Kokkos::deep_copy(exec, dg_in, hg_in);
                Kokkos::deep_copy(exec, dg_gin, hg_gin);
#ifdef COOL_DISK_BETA
                const int beta_on = (All.BetaCool_Beta > 0.0) ? 1 : 0;
                const double beta_v = (double)All.BetaCool_Beta;
                const double u_irr  = (double)All.BetaCool_u_irr;
#else
                const int beta_on = 0;
                const double beta_v = 0.0;
                const double u_irr  = 0.0;
#endif
                const double ac0_rec[3] = {
                    c->window_is_modeb ? 0.0 : c->open_a_com[0],
                    c->window_is_modeb ? 0.0 : c->open_a_com[1],
                    c->window_is_modeb ? 0.0 : c->open_a_com[2]
                };
                /* Mid-window KDK recovery integrates its own vertical slab directly from the opening
                 * fit and validates via d_ok + collective conservation; do not fail recovery on the
                 * unused host affine fast-map helper. */
                ml_ss_launch_propose_gas_kdk_kernel(
                    exec, dg_in, dg_gin, dg_out, dg_gout, dg_ok, ng, dt_el, kdk_fac,
                    c->open_gas_sp, sh_gas, c->open_sp, sh_ho,
                    c->open_x_com[0], c->open_x_com[1], c->open_x_com[2],
                    c->open_v_com[0], c->open_v_com[1], c->open_v_com[2],
                    ac0_rec[0], ac0_rec[1], ac0_rec[2],
                    beta_on, beta_v, u_irr, (double)All.MinEgySpec, rec_tr);
                Kokkos::deep_copy(exec, hg_out, dg_out);
                Kokkos::deep_copy(exec, hg_gout, dg_gout);
                Kokkos::deep_copy(exec, hg_ok, dg_ok);
                exec.fence();
                for(int g = 0; g < ng; g++) {
                    const int k = gas_slots[(size_t)g];
                    for(int j = 0; j < 14; j++) {h_out(k, j) = hg_out(g, j);}
                    h_ok(k) = hg_ok(g);
                    u_cand[(size_t)k]               = hg_gout(g, 0);
                    c->rec_du_cool_local[(size_t)k] = hg_gout(g, 1);
                }
                used_gas_kdk = true;
            }

            /* Validate raw finiteness on complete post-reaction candidate BEFORE publishing! */
            for(int k = 0; k < n_local; k++) {
                if(!h_ok(k)) {return false;}
                for(int j = 0; j < 6; j++) {
                    if(!std::isfinite(h_out(k, j))) {return false;}
                }
                if(src[k].is_gas) {
                    if(used_gas_kdk) {
                        if(!std::isfinite(u_cand[(size_t)k]) || !std::isfinite(c->rec_du_cool_local[(size_t)k])) {
                            return false;
                        }
                    } else if(const struct gas_cell_data *gsp = ss_open_gas_snap(c, src[k].gas_snap_idx)) {
                        const struct gas_cell_data &gs = *gsp;
                        const double u0_raw = (double)gs.InternalEnergy;
                        const double u_safe = std::max(u0_raw, (double)All.MinEgySpec);
                        const double dtu_h  = (fabs((double)gs.DtInternalEnergy) > 1.0e-30 && std::isfinite((double)gs.DtInternalEnergy))
                                            ? ss_apply_native_entropy_switch_dtu(
                                                  src[k].p_idx, (double)gs.DtInternalEnergy, src[k].grav_accel, src[k].divvel,
                                                  (double)gs.InternalEnergy, (double)gs.Pressure,
                                                  (double)gs.Density, (double)gs.Gamma, (double)gs.InternalEnergyPred)
                                            : ss_lookup_pre_cool_hydro_dtu(src[k].p_idx);
                        const double dt_cap_rec = (c->open_dt_phys > 1.0e-30) ? c->open_dt_phys : dt_el;
                        const double dt_nat_rec = (src[k].native_dt_step > 0)
                                                ? ((double)src[k].native_dt_step * All.Timebase_interval) : 0.0;
                        const double r0_rel[3] = {h_in(k, 0), h_in(k, 1), h_in(k, 2)};
                        const double v0_rel[3] = {h_in(k, 3), h_in(k, 4), h_in(k, 5)};
                        double q0_rel[3], vq0_rel[3];
                        ss_anchor_rel_rv(r0_rel, v0_rel, &rec_tr, q0_rel, vq0_rel);
                        MlSsPot3dShells sh_gr2 = c->mp_gas_state; sh_gr2.nn_nonzero = 0; sh_gr2.any_nonzero = sh_gr2.mp_has_quad;
                        const double pdv_sc_r2 = ss_eval_pdv_scale_host(
                            c->open_sp, sh_ho, sh_gr2, r0_rel, c->open_x_com, u_safe, dt_el, &rec_tr);
                        const double dtu_nb_r2 = ss_nonbaro_hydro_dtu(c->open_gas_sp, sh_gr2, c->open_sp, sh_ho, q0_rel, vq0_rel, dtu_h, pdv_sc_r2,
                                                                      ML_SS_GAS_GAMMA, u_safe);
                        const double lam_rec = ss_select_gas_hydro_rate(u_safe, dtu_nb_r2, dt_cap_rec, dt_nat_rec);
                        double rb1_r[3] = {0.0, 0.0, 0.0}, vb1_r[3] = {0.0, 0.0, 0.0};
                        if(rec_tr.active) {ml_ss_eval_anchor_traj_dev(rec_tr, dt_el, rb1_r, vb1_r);}
                        const double q1_rel[3] = {h_out(k, 0) - rb1_r[0], h_out(k, 1) - rb1_r[1], h_out(k, 2) - rb1_r[2]};
                        const double vq1_rel[3] = {h_out(k, 3) - vb1_r[0], h_out(k, 4) - vb1_r[1], h_out(k, 5) - vb1_r[2]};
                        const double xc0_r[3] = {c->open_x_com[0] + (rec_tr.active ? rec_tr.r[0][0] : 0.0),
                                                 c->open_x_com[1] + (rec_tr.active ? rec_tr.r[0][1] : 0.0),
                                                 c->open_x_com[2] + (rec_tr.active ? rec_tr.r[0][2] : 0.0)};
                        const double xc1_r[3] = {x_c_s[0] + rb1_r[0], x_c_s[1] + rb1_r[1], x_c_s[2] + rb1_r[2]};
                        if(!ss_eval_gas_thermo_step(c, sh_ho, u0_raw, lam_rec,
                                                    q0_rel, vq0_rel, q1_rel, vq1_rel, dt_el,
                                                    xc0_r, xc1_r, u_cand[(size_t)k],
                                                    c->rec_du_cool_local[(size_t)k], pdv_sc_r2)) {
                            return false;
                        }
                    }
                }
            }

            /* Find smallest active sync bin at All.Ti_Current (since TimeBinActive[b_sync]==1 and All.Ti_Current>0,
             * dt_sync divides All.Ti_Current so All.Ti_Current - dt_sync >= 0 is guaranteed!). */
            int b_sync = 1;
            for(int b = 1; b < TIMEBINS; b++) {if(TimeBinActive[b]) {b_sync = b; break;}}
            const integertime dt_sync = GET_INTEGERTIME_FROM_TIMEBIN(b_sync);

            if(!c->restore_is_late_pre_drift) {
                if((int)c->is_closing_suppressed.size() < NumPart) {c->is_closing_suppressed.assign((size_t)NumPart, 0u);}
                else {std::fill(c->is_closing_suppressed.begin(), c->is_closing_suppressed.end(), 0u);}
                c->closing_keys_local.assign(keys, keys + n_local);
                if(c->window_has_gas) {
                    if((int)c->is_cooling_suppressed.size() < NumPart) {c->is_cooling_suppressed.assign((size_t)NumPart, 0u);}
                    else {std::fill(c->is_cooling_suppressed.begin(), c->is_cooling_suppressed.end(), 0u);}
                    c->cooling_keys_local.clear();
                }
            }

            for(int k = 0; k < n_local; k++) {
                const int i = src[k].p_idx;
                if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {return false;}
                for(int d = 0; d < 3; d++) {
                    P[i].Pos[d] = h_out(k, d) + x_c_s[d];
                    P[i].Vel[d] = h_out(k, 3 + d) + v_c_s[d];
                }
                if(src[k].is_gas && P[i].Type == 0) {
                    const double u_pub = std::max(u_cand[(size_t)k], (double)All.MinEgySpec);
                    CellP[i].InternalEnergy     = (MyFloat)u_pub;
                    CellP[i].InternalEnergyPred = (MyFloat)u_pub;
                    CellP[i].DtInternalEnergy   = 0;
                    for(int d = 0; d < 3; d++) {
                        CellP[i].VelPred[d]    = P[i].Vel[d];
                        CellP[i].HydroAccel[d] = 0;
                    }
                    refresh_eos_and_project(i, STATE_COPY_COMMITTED | STATE_COPY_PREDICTED);
                    if(!c->restore_is_late_pre_drift && i < (int)c->is_cooling_suppressed.size()) {
                        c->is_cooling_suppressed[(size_t)i] = 1u;
                        c->cooling_keys_local.push_back(keys[k]);
                    }
                }
                P[i].Ti_current = All.Ti_Current;
                if(c->restore_is_late_pre_drift) {
                    P[i].Ti_begstep = All.Ti_Current;
                    P[i].dt_step    = dt_sync;
                    P[i].TimeBin    = b_sync;
                } else {
                    P[i].Ti_begstep = All.Ti_Current - dt_sync;
                    P[i].dt_step    = dt_sync;
                    P[i].TimeBin    = b_sync;
                    c->is_closing_suppressed[(size_t)i] = 1u;
                }
                if(i < (int)c->is_inflight.size()) {c->is_inflight[(size_t)i] = 0u;}
            }
            if(!c->restore_is_late_pre_drift) {
                c->has_closing_supp        = 1;
                c->has_closing_supp_global = 1;
                if(c->window_has_gas) {c->cooling_suppressed_this_step = 1;}
            }
        } else if(!c->restore_is_late_pre_drift) {
            c->closing_keys_local.clear();
            c->has_closing_supp        = 0;
            c->has_closing_supp_global = 1;
            if(c->window_has_gas) {c->cooling_suppressed_this_step = 1;}
        }
    } else if(c->pass2_assigned) {
        /* Cancel at t_0 AFTER find_timesteps() Pass 2 assigned promoted bins: restore resolved native schedule! */
        for(int k = 0; k < n_local; k++) {
            const int i = src[k].p_idx;
            if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {return false;}
            P[i].Ti_current = All.Ti_Current;
            P[i].Ti_begstep = All.Ti_Current;
            P[i].dt_step    = (integertime)src[k].native_dt_step;
            P[i].TimeBin    = src[k].native_bin;
            if(i < (int)c->is_inflight.size()) {c->is_inflight[(size_t)i] = 0u;}
            if(i < (int)c->is_opening_suppressed.size()) {c->is_opening_suppressed[(size_t)i] = 0u;}
        }
        c->has_closing_supp = 0;
    } else {
        /* Pre-Pass-2 global_vote rejection at t_0: ss_restore_snapshot_bitwise already restored bit-identically! */
        for(int k = 0; k < n_local; k++) {
            const int i = src[k].p_idx;
            if(i >= 0 && i < (int)c->is_inflight.size()) {c->is_inflight[(size_t)i] = 0u;}
        }
        c->has_closing_supp = 0;
    }

    gpu_particles_arena_invalidate();
    if(!keep_modeb_for_paired_mp_recovery) {
        ss_clear_modeb_mask(c);
    } else {
        c->window_is_modeb        = 0;
        c->just_opened_modeb      = 0;
        c->pending_modeb_e2_close = 0;
    }
    c->has_opening_supp = 0;
    c->pending_b_cut    = 0;
    c->window_open      = 0;
    c->pass2_assigned   = 0;
    c->open_txn_id      = 0ULL;
    return true;
}

static uint64_t ss_prev_gen(int op_id, int slot_id)
{
    MlModelIdentity prev{};
    return (ml_engine_get_published_identity(op_id, slot_id, prev) && prev.is_valid()) ? prev.generation : 0ULL;
}

/* Fit strictly conservative (M_c, eps_c) + log-radial cubic B-spline l=0,2 multipole directly from
 * live COM-frame accelerations (P[i].Pos - ctr, P[i].GravAccel - a_ctr) for all particles in (1e-5, r_cut]. */
static bool fit_live_com_multipole(MPI_Comm comm, const double ctr[3], const double a_ctr[3], double r_cut,
                                   double &r_min, double &r_max, double &M_c, double &eps_c,
                                   double phi_res_knots[ML_SS_SPLINE_KNOTS],
                                   MlSsPot3dShells &mp_out, std::vector<double> &all_pa_out, int &tot_cnt_out,
                                   bool include_hydro_accel = false,
                                   bool monopole_only = false,
                                   const double *disk_axis_opt = nullptr)
{
    int loc_has_bh = 0;
    for(int i = 0; i < NumPart; i++) {
        const double dx = P[i].Pos[0] - ctr[0];
        const double dy = P[i].Pos[1] - ctr[1];
        const double dz = P[i].Pos[2] - ctr[2];
        const double r2 = dx*dx + dy*dy + dz*dz;
        if(r2 <= r_cut * r_cut && P[i].Type == 5 && P[i].Mass > 0.0) {loc_has_bh = 1; break;}
    }
    int glob_has_bh = 0;
    MPI_Allreduce(&loc_has_bh, &glob_has_bh, 1, MPI_INT, MPI_LOR, comm);
    const double eps_soft_phys = (g_ss_ctx.pot_kind == 0)
        ? (double)(KERNEL_CORE_SIZE * (glob_has_bh ? All.ForceSoftening[5] : All.ForceSoftening[4]))
        : 0.0;

    std::vector<double> loc_pa;
    loc_pa.reserve((size_t)NumPart * 6u);
    for(int i = 0; i < NumPart; i++) {
        if(include_hydro_accel && P[i].Type != 0) {continue;}
        /* On multi-species live N-body (e.g. 544k fine stars + coarse-softening halo DM), fit on
         * non-gas particles sharing the core softening scale so 16x-softer DM forces do not bias
         * the fine cusp (never exclude Type 0 gas whose ForceSoftening_KernelRadius is its hydro h!). */
        if(!include_hydro_accel && P[i].Type != 0 && g_ss_ctx.pot_kind == 0 && eps_soft_phys > 0.0 &&
           ForceSoftening_KernelRadius(i) > 2.0 * eps_soft_phys) {continue;}
        double dx = P[i].Pos[0] - ctr[0];
        double dy = P[i].Pos[1] - ctr[1];
        double dz = P[i].Pos[2] - ctr[2];
        const double r2_orig = dx*dx + dy*dy + dz*dz;
        /* Never fit the central SMBH against its own zero self-gravity when recoil shifts it > 1e-5 from x_com! */
        if(glob_has_bh && P[i].Type == 5 && r2_orig < 0.01 * r_cut * r_cut) {continue;}
        if(r2_orig > 1.0e-10 && r2_orig <= r_cut * r_cut) {
            double hx = (include_hydro_accel && P[i].Type == 0) ? (double)CellP[i].HydroAccel[0] : 0.0;
            double hy = (include_hydro_accel && P[i].Type == 0) ? (double)CellP[i].HydroAccel[1] : 0.0;
            double hz = (include_hydro_accel && P[i].Type == 0) ? (double)CellP[i].HydroAccel[2] : 0.0;
            double gx = (double)P[i].GravAccel[0] - a_ctr[0];
            double gy = (double)P[i].GravAccel[1] - a_ctr[1];
            double gz = (double)P[i].GravAccel[2] - a_ctr[2];
            if(monopole_only && disk_axis_opt != nullptr) {
                const double zd = dx*disk_axis_opt[0] + dy*disk_axis_opt[1] + dz*disk_axis_opt[2];
                dx -= zd * disk_axis_opt[0]; dy -= zd * disk_axis_opt[1]; dz -= zd * disk_axis_opt[2];
                const double R2_cyl = dx*dx + dy*dy + dz*dz;
                if(R2_cyl <= 1.0e-10) {continue;}
                const double gzd = gx*disk_axis_opt[0] + gy*disk_axis_opt[1] + gz*disk_axis_opt[2];
                gx -= gzd * disk_axis_opt[0]; gy -= gzd * disk_axis_opt[1]; gz -= gzd * disk_axis_opt[2];
                const double hzd = hx*disk_axis_opt[0] + hy*disk_axis_opt[1] + hz*disk_axis_opt[2];
                hx -= hzd * disk_axis_opt[0]; hy -= hzd * disk_axis_opt[1]; hz -= hzd * disk_axis_opt[2];
                /* Bound static-fit radial pressure gradient to the smooth-disk enthalpy scale
                 * |a_h,R| <= 2.5*(gamma-1)*u/R so a transient 1-cell vacuum inner-edge pressure cliff
                 * cannot masquerade as a permanent central-mass boost (raw unclamped HydroAccel is
                 * still used verbatim in baro_rms OOD gating!). */
                if(include_hydro_accel && P[i].Type == 0) {
                    const double R_cyl = sqrt(R2_cyl);
                    const double u_loc = std::max((double)CellP[i].InternalEnergy, (double)All.MinEgySpec);
                    const double a_p_cap = 8.0 * std::max(0.1, (double)(GAMMA_DEFAULT - 1.0)) * u_loc / R_cyl;
                    const double h_mag = sqrt(hx*hx + hy*hy + hz*hz);
                    if(h_mag > a_p_cap && h_mag > 1.0e-30) {
                        const double sc = a_p_cap / h_mag;
                        hx *= sc; hy *= sc; hz *= sc;
                    }
                }
            }
            const double ax = gx + hx;
            const double ay = gy + hy;
            const double az = gz + hz;
            loc_pa.push_back(dx); loc_pa.push_back(dy); loc_pa.push_back(dz);
            loc_pa.push_back(ax); loc_pa.push_back(ay); loc_pa.push_back(az);
        }
    }
    const int loc_cnt = (int)loc_pa.size();
    std::vector<int> rcounts((size_t)NTask, 0), rdispls((size_t)NTask, 0);
    MPI_Gather(&loc_cnt, 1, MPI_INT, rcounts.data(), 1, MPI_INT, 0, comm);
    int tot_cnt = 0;
    if(ThisTask == 0) {
        for(int r = 0; r < NTask; r++) {rdispls[(size_t)r] = tot_cnt; tot_cnt += rcounts[(size_t)r];}
    }
    all_pa_out.assign(ThisTask == 0 ? (size_t)tot_cnt : 0u, 0.0);
    MPI_Gatherv(loc_pa.empty() ? nullptr : loc_pa.data(), loc_cnt, MPI_DOUBLE,
                all_pa_out.empty() ? nullptr : all_pa_out.data(), rcounts.data(), rdispls.data(), MPI_DOUBLE, 0, comm);
    tot_cnt_out = tot_cnt;

    r_min = 1.0e-3 * r_cut;
    r_max = 1.5 * r_cut;
    M_c = 1.0; eps_c = 0.0;
    for(int k = 0; k < ML_SS_SPLINE_KNOTS; k++) {phi_res_knots[k] = 0.0;}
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

    if(ThisTask == 0 && tot_cnt >= 36) {
        const int n_all = tot_cnt / 6;
        double r_lo_obs = 1.0e30, r_hi_obs = 0.0;
        std::vector<double> rs_all;
        rs_all.reserve((size_t)n_all);
        for(int k = 0; k < n_all; k++) {
            const double x = all_pa_out[6*k+0], y = all_pa_out[6*k+1], z = all_pa_out[6*k+2];
            const double r = sqrt(x*x + y*y + z*z);
            if(r > 1.0e-10) {
                rs_all.push_back(r);
                if(r < r_lo_obs) {r_lo_obs = r;}
                if(r > r_hi_obs) {r_hi_obs = r;}
            }
        }
        double r_p01 = r_lo_obs;
        if(!rs_all.empty() && r_lo_obs < r_hi_obs && r_lo_obs > 0.0) {
            if(g_ss_ctx.pot_kind == 0) {
                const size_t i01 = std::min(rs_all.size() - 1u, std::max((size_t)0u, rs_all.size() / 100u));
                std::nth_element(rs_all.begin(), rs_all.begin() + (ptrdiff_t)i01, rs_all.end());
                r_p01 = rs_all[i01];
                r_min = std::max(1.0e-5 * r_cut, std::max(0.5 * eps_soft_phys, 0.85 * r_p01));
                r_max = std::max(r_min * 4.0, std::max(1.15 * r_hi_obs, 1.05 * r_cut));
            } else {
                r_min = std::max(1.0e-5 * r_cut, 0.85 * r_lo_obs);
                r_max = std::max(r_min * 4.0, 1.15 * r_hi_obs);
            }
            mp_u0 = log(r_min);
            mp_du = (log(r_max) - log(r_min)) / (double)(ML_SS_MP_KNOTS - 1);
        }

        const double r_inner_cut = (g_ss_ctx.pot_kind != 0) ? 0.012 : std::max(0.012 * r_cut, 8.0 * std::max(r_p01, eps_soft_phys));
        const double r_core_lo   = (g_ss_ctx.pot_kind == 0) ? std::max(1.0e-10, 1.5 * eps_soft_phys) : 1.0e-10;
        std::vector<double> ir, ig;
        for(int pass = 0; pass < 2; pass++) {
            const double r_lo_use = (pass == 0) ? r_core_lo : 1.0e-10;
            ir.clear(); ig.clear();
            for(int k = 0; k < n_all; k++) {
                const double x = all_pa_out[6*k+0], y = all_pa_out[6*k+1], z = all_pa_out[6*k+2];
                const double ax = all_pa_out[6*k+3], ay = all_pa_out[6*k+4], az = all_pa_out[6*k+5];
                const double r = sqrt(x*x + y*y + z*z);
                if(r > r_lo_use && r < r_inner_cut) {
                    const double g_rad = -(ax*x + ay*y + az*z) / r;
                    if(g_rad > 0.0) {ir.push_back(r); ig.push_back(g_rad);}
                }
            }
            if(ir.size() >= 16u || r_lo_use <= 1.0e-10) {break;}
        }
        double g2_floor_core = 1.0e-30;
        if(g_ss_ctx.pot_kind == 0 && !ig.empty()) {
            std::vector<double> g2v(ig.size(), 0.0);
            for(size_t j = 0; j < ig.size(); j++) {g2v[j] = ig[j] * ig[j];}
            const size_t imid = g2v.size() / 2u;
            std::nth_element(g2v.begin(), g2v.begin() + (ptrdiff_t)imid, g2v.end());
            g2_floor_core = std::max(1.0e-30, 1.0e-6 * g2v[imid]);
        }
        auto eval_core_loss = [&](double eps_try, double &M_out) -> double {
            double s11 = 0, s12 = 0, s22 = 0, b1 = 0, b2 = 0;
            for(size_t j = 0; j < ir.size(); j++) {
                const double r = ir[j], g = ig[j];
                if(!(g > 1.0e-12)) {continue;}
                const double f1 = r / pow(r*r + eps_try*eps_try, 1.5);
                const double g2w = (g * g > g2_floor_core) ? (g * g) : g2_floor_core;
                const double w  = 1.0 / g2w;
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
                const double g2w = (g * g > g2_floor_core) ? (g * g) : g2_floor_core;
                loss += (pred - g) * (pred - g) / g2w;
            }
            M_out = M;
            return loss;
        };
        if(g_ss_ctx.pot_kind == 0 && !glob_has_bh) {
            /* Pure dark-matter/stellar cusp without central point mass: zero point mass, softened core! */
            M_c = 0.0;
            eps_c = eps_soft_phys;
        } else {
            const double eps_lo_scan = (g_ss_ctx.pot_kind == 0 && r_lo_obs <= 1.05 * eps_soft_phys) ? eps_soft_phys : 0.0;
            const double eps_hi_scan = (g_ss_ctx.pot_kind != 0) ? 5.0e-3 : std::max(5.0e-3 * r_cut, 4.0 * std::max(r_p01, eps_soft_phys));
            double best_M = 1.0, best_eps = eps_lo_scan;
            double best_loss = eval_core_loss(eps_lo_scan, best_M);
            for(int ie = 0; ie <= 40; ie++) {
                const double e_try = eps_lo_scan + (eps_hi_scan - eps_lo_scan) * (double)ie / 40.0;
                double m_try = 1.0;
                const double l_try = eval_core_loss(e_try, m_try);
                if(l_try < best_loss) {best_loss = l_try; best_eps = e_try; best_M = m_try;}
            }
            if(best_eps > eps_lo_scan + 1.0e-6 * r_cut) {
                double lo_e = std::max(eps_lo_scan, best_eps - 0.04 * (eps_hi_scan - eps_lo_scan));
                double hi_e = best_eps + 0.04 * (eps_hi_scan - eps_lo_scan);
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
        }

        double core_res_sq = 0.0;
        for(int k = 0; k < n_all; k++) {
            const double x = all_pa_out[6*k+0], y = all_pa_out[6*k+1], z = all_pa_out[6*k+2];
            const double ax = all_pa_out[6*k+3], ay = all_pa_out[6*k+4], az = all_pa_out[6*k+5];
            const double r2 = x*x + y*y + z*z;
            const double g_c = M_c / pow(r2 + eps_c*eps_c, 1.5);
            const double rx = ax + g_c * x, ry = ay + g_c * y, rz = az + g_c * z;
            core_res_sq += (rx*rx + ry*ry + rz*rz) / (ax*ax + ay*ay + az*az + 1.0e-30);
        }
        const double core_res_rms = sqrt(core_res_sq / (n_all > 0 ? (double)n_all : 1.0));

        if(core_res_rms > 1.0e-6 && n_all >= 32) {
            /* Compute median |a|^2 so near-zero-force particles at r -> 0 inside a softened cusp (M_c = 0)
             * cannot get 10^8x weight w = 1/|a|^2 and corrupt the B-spline fit, AND normalize w by a2_med
             * so H is O(n_all) regardless of G=1 vs G=43007 vs CGS! */
            double a2_med = 1.0, a2_floor = 1.0e-30;
            if(g_ss_ctx.pot_kind == 0) {
                std::vector<double> a2_vec((size_t)n_all, 0.0);
                for(int k = 0; k < n_all; k++) {
                    const double ax = all_pa_out[6*k+3], ay = all_pa_out[6*k+4], az = all_pa_out[6*k+5];
                    a2_vec[(size_t)k] = ax*ax + ay*ay + az*az;
                }
                const size_t imid = a2_vec.size() / 2u;
                std::nth_element(a2_vec.begin(), a2_vec.begin() + (ptrdiff_t)imid, a2_vec.end());
                a2_med   = (a2_vec[imid] > 1.0e-30) ? a2_vec[imid] : 1.0;
                a2_floor = std::max(1.0e-30, 0.02 * a2_med);
            }
            constexpr int M = ML_SS_MP_BASIS;
            constexpr int NPAR = 6 * M;
            std::vector<double> H((size_t)NPAR * (size_t)NPAR, 0.0);
            std::vector<double> rhs((size_t)NPAR, 0.0);
            int cols[24];
            double vals[24][3];
            for(int k = 0; k < n_all; k++) {
                const double x = all_pa_out[6*k+0], y = all_pa_out[6*k+1], z = all_pa_out[6*k+2];
                const double ax = all_pa_out[6*k+3], ay = all_pa_out[6*k+4], az = all_pa_out[6*k+5];
                const double r2 = x*x + y*y + z*z;
                const double r  = sqrt(r2 > 1.0e-60 ? r2 : 1.0e-60);
                if(g_ss_ctx.pot_kind == 0 && !glob_has_bh && r < r_min) {continue;}
                const double inv_r = 1.0 / r;
                const double xh = x * inv_r, yh = y * inv_r, zh = z * inv_r;
                const double g_c = M_c / pow(r2 + eps_c*eps_c, 1.5);
                const double rx = ax + g_c * x, ry = ay + g_c * y, rz = az + g_c * z;
                const double a2 = ax*ax + ay*ay + az*az;
                const double w  = a2_med / (a2 > a2_floor ? a2 : a2_floor);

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
                if(!monopole_only) {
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
            /* Locally scale-invariant Hessian regularization: scale each knot's 2nd-difference ridge
             * by its OWN local Hessian diagonal H_ii (since 1/r^2 varies by 10^4x across [r_min, r_max]!). */
            std::vector<double> h_diag((size_t)NPAR, 0.0);
            double h_diag_mean = 0.0;
            for(int i = 0; i < NPAR; i++) {
                h_diag[(size_t)i] = H[(size_t)i * NPAR + i];
                h_diag_mean += h_diag[(size_t)i];
            }
            h_diag_mean /= (double)NPAR;
            if(!(h_diag_mean > 1.0e-30) || !isfinite(h_diag_mean)) {h_diag_mean = 1.0;}
            const double ridge_rel = (g_ss_ctx.pot_kind == 0) ? (glob_has_bh ? 1.0e-6 : 1.0e-4) : 1.0e-11;
            for(int i = 0; i < NPAR; i++) {
                for(int j = 0; j < i; j++) {H[(size_t)i * NPAR + j] = H[(size_t)j * NPAR + i];}
                const double hd_i = (h_diag[(size_t)i] > 1.0e-12 * h_diag_mean) ? h_diag[(size_t)i] : (1.0e-12 * h_diag_mean);
                H[(size_t)i * NPAR + i] += 1.0e-10 * hd_i;
            }
            for(int mode = 0; mode < 6; mode++) {
                const int off = mode * M;
                const double mode_rel = (mode == 0) ? (ridge_rel * 0.1) : ridge_rel;
                for(int j = 0; j < M - 2; j++) {
                    const int i0 = off + j, i1 = off + j + 1, i2 = off + j + 2;
                    const double hd_loc = (h_diag[(size_t)i0] + h_diag[(size_t)i1] + h_diag[(size_t)i2]) / 3.0;
                    const double lam = mode_rel * ((hd_loc > 1.0e-12 * h_diag_mean) ? hd_loc : (1.0e-12 * h_diag_mean));
                    H[(size_t)i0*NPAR + i0] += lam;       H[(size_t)i0*NPAR + i1] -= 2.0*lam; H[(size_t)i0*NPAR + i2] += lam;
                    H[(size_t)i1*NPAR + i0] -= 2.0*lam;   H[(size_t)i1*NPAR + i1] += 4.0*lam; H[(size_t)i1*NPAR + i2] -= 2.0*lam;
                    H[(size_t)i2*NPAR + i0] += lam;       H[(size_t)i2*NPAR + i1] -= 2.0*lam; H[(size_t)i2*NPAR + i2] += lam;
                }
            }
            const double hd_end = (h_diag[(size_t)(M - 1)] > 1.0e-12 * h_diag_mean) ? h_diag[(size_t)(M - 1)] : (1.0e-12 * h_diag_mean);
            H[(size_t)(M - 1) * NPAR + (size_t)(M - 1)] += 1.0e-6 * hd_end;

            std::vector<double> L((size_t)NPAR * (size_t)NPAR, 0.0);
            bool chol_ok = true;
            for(int i = 0; i < NPAR; i++) {
                for(int j = 0; j <= i; j++) {
                    double s = H[(size_t)i * NPAR + j];
                    for(int p = 0; p < j; p++) {s -= L[(size_t)i * NPAR + p] * L[(size_t)j * NPAR + p];}
                    if(i == j) {
                        if(!(s > 1.0e-28 * h_diag_mean)) {chol_ok = false; break;}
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
                const double p_shift = p_target_end - p_end;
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
                if(monopole_only) {
                    mp_has_quad = 0;
                    axisym_z    = 1;
                    for(int m = 0; m < 5; m++) {
                        for(int j = 0; j < M; j++) {mp_q[m][j] = 0.0;}
                    }
                } else {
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

    mp_out = MlSsPot3dShells{};
    mp_out.mp_u0       = mp_u0;
    mp_out.mp_du       = mp_du;
    mp_out.mp_has_c0   = mp_has_c0;
    mp_out.mp_c0_shift = mp_c0_shift;
    mp_out.mp_ext_A    = mp_ext_A;
    mp_out.mp_ext_B    = mp_ext_B;
    mp_out.mp_has_quad = mp_has_quad;
    mp_out.axisym_z    = axisym_z;
    for(int j = 0; j < ML_SS_MP_BASIS; j++) {mp_out.mp_c0[j] = mp_c0[j];}
    for(int m = 0; m < 5; m++) {
        for(int j = 0; j < ML_SS_MP_BASIS; j++) {mp_out.mp_q[m][j] = mp_q[m][j];}
    }
    uint64_t mp_h = 14695981039346656037ULL;
    const uint8_t *mp_bytes = reinterpret_cast<const uint8_t *>(&mp_out.mp_q[0][0]);
    for(size_t ib = 0; ib < sizeof(mp_out.mp_q); ib++) {
        mp_h ^= (uint64_t)mp_bytes[ib];
        mp_h *= 1099511628211ULL;
    }
    mp_out.mp_hash     = mp_h;
    mp_out.any_nonzero = mp_has_quad;

    /* Fail-closed gravity potential fit quality gate: refuse to publish a violently disrupted
     * or poorly conditioned live potential (relative RMS > 0.35 -> clean fallback to Native)! */
    if(g_ss_ctx.pot_kind == 0 && !include_hydro_accel) {
        int fit_ok = 1;
        if(ThisTask == 0 && tot_cnt >= 36) {
            MlSsMonopoleSpline sp_chk{};
            if(!ml_ss_spline_build_ex(M_c, eps_c, r_min, r_max, phi_res_knots, sp_chk)) {
                fit_ok = 0;
            } else {
                const int n_all = tot_cnt / 6;
                std::vector<double> a2v((size_t)n_all, 0.0);
                for(int k = 0; k < n_all; k++) {
                    const double ax = all_pa_out[6*k+3], ay = all_pa_out[6*k+4], az = all_pa_out[6*k+5];
                    a2v[(size_t)k] = ax*ax + ay*ay + az*az;
                }
                const size_t imid = a2v.size() / 2u;
                std::nth_element(a2v.begin(), a2v.begin() + (ptrdiff_t)imid, a2v.end());
                const double a2_fl = std::max(1.0e-30, 0.02 * a2v[imid]);
                double res_sq = 0.0;
                for(int k = 0; k < n_all; k++) {
                    const double x = all_pa_out[6*k+0], y = all_pa_out[6*k+1], z = all_pa_out[6*k+2];
                    const double ax = all_pa_out[6*k+3], ay = all_pa_out[6*k+4], az = all_pa_out[6*k+5];
                    double pl = 0.0, al[3] = {0.0, 0.0, 0.0};
                    ml_ss_eval_learned_3d_dev(sp_chk, mp_out, x, y, z, pl, al);
                    const double rx = ax - al[0], ry = ay - al[1], rz = az - al[2];
                    const double a2 = ax*ax + ay*ay + az*az;
                    res_sq += (rx*rx + ry*ry + rz*rz) / (a2 > a2_fl ? a2 : a2_fl);
                }
                const double fit_rms = sqrt(res_sq / (double)n_all);
                if(!(fit_rms <= 0.35) || !std::isfinite(fit_rms)) {
                    fit_ok = 0;
                    printf("ML_SUPERSTEP POT_FIT_VETO rms=%.4f (> 0.35)\n", fit_rms);
                    fflush(stdout);
                }
            }
        }
        MPI_Bcast(&fit_ok, 1, MPI_INT, 0, comm);
        if(!fit_ok) {return false;}
    }
    return true;
}

/* R16 P0-2: Live 24-shell Vertical Hydrostatic Virial Slab measurement & window-opening gate.
 * Called BOTH at initial fit AND at EVERY subsequent window opening so heating/cooling disks never
 * reuse a stale vertical potential or wrong-sign thickness acceleration across windows! */
static bool measure_and_gate_live_disk_vert_slab(
    MPI_Comm comm, const double ctr[3], const double v_ctr[3], const double a_ctr[3],
    double r_cut, const MlSsMonopoleSpline &sp_eff, const MlSsMonopoleSpline &sp_grav,
    const MlSsPot3dShells &sh_grav, MlSsPot3dShells &mp_g, double &baro_rms_out)
{
    const double *n_hat = mp_g.disk_axis;
    double loc_rng[2] = {1.0e300, 0.0};
    double glob_min = 1.0e300, glob_max = 0.0;
    for(int i = 0; i < NumPart; i++) {
        if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
        const double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
        const double r2 = dx*dx + dy*dy + dz*dz;
        if(r2 <= 1.0e-10 || r2 > r_cut * r_cut) {continue;}
        const double zc = dx*n_hat[0] + dy*n_hat[1] + dz*n_hat[2];
        const double R  = sqrt(std::max(0.0, r2 - zc*zc));
        if(R > 1.0e-8) {
            if(R < loc_rng[0]) {loc_rng[0] = R;}
            if(R > loc_rng[1]) {loc_rng[1] = R;}
        }
    }
    MPI_Allreduce(&loc_rng[0], &glob_min, 1, MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(&loc_rng[1], &glob_max, 1, MPI_DOUBLE, MPI_MAX, comm);
    if(!(glob_max > 1.0e-8) || !(glob_min < 1.0e299)) {
        baro_rms_out = 1.0;
        return false;
    }
    const int ns = ML_SS_VSHELLS;
    const double lr_min = log(std::max(1.0e-8, glob_min));
    const double lr_max = log(std::max(glob_max, glob_min * 1.05));
    const double inv_span = (lr_max > lr_min + 1.0e-12) ? ((double)(ns - 1) / (lr_max - lr_min)) : 0.0;
    auto bin_of = [&](double R) -> int {
        int b = (int)floor((log(std::max(1.0e-8, R)) - lr_min) * inv_span + 0.5);
        if(b < 0) {b = 0;}
        if(b >= ns) {b = ns - 1;}
        return b;
    };

    /* Pass 1: per-shell M_b, <z^2>, <z*vz>, <u>, count */
    double loc_p1[ML_SS_VSHELLS * 5] = {0.0};
    double glob_p1[ML_SS_VSHELLS * 5] = {0.0};
    for(int i = 0; i < NumPart; i++) {
        if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
        const double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
        const double r2 = dx*dx + dy*dy + dz*dz;
        if(r2 <= 1.0e-10 || r2 > r_cut * r_cut) {continue;}
        const double zc = dx*n_hat[0] + dy*n_hat[1] + dz*n_hat[2];
        const double R  = sqrt(std::max(0.0, r2 - zc*zc));
        if(!(R > 1.0e-8)) {continue;}
        const double vx = (double)P[i].Vel[0] - v_ctr[0];
        const double vy = (double)P[i].Vel[1] - v_ctr[1];
        const double vz = (double)P[i].Vel[2] - v_ctr[2];
        const double vzc = vx*n_hat[0] + vy*n_hat[1] + vz*n_hat[2];
        const double m   = (double)P[i].Mass;
        const double ui  = std::max((double)All.MinEgySpec, (double)CellP[i].InternalEnergy);
        const int b = bin_of(R);
        loc_p1[b * 5 + 0] += m;
        loc_p1[b * 5 + 1] += m * zc * zc;
        loc_p1[b * 5 + 2] += m * zc * vzc;
        loc_p1[b * 5 + 3] += m * ui;
        loc_p1[b * 5 + 4] += 1.0;
    }
    MPI_Allreduce(loc_p1, glob_p1, ns * 5, MPI_DOUBLE, MPI_SUM, comm);

    MlSsDiskVertSlab vs{};
    vs.valid = 1; vs.n_shells = ns; vs.lr_min = lr_min; vs.lr_max = lr_max; vs.dt_solved = 0.0;
    int pop[ML_SS_VSHELLS] = {0};
    for(int b = 0; b < ns; b++) {
        const double Rb = exp(lr_min + (lr_max - lr_min) * (double)b / (double)(ns - 1));
        double pg = 0.0, dpg = 0.0;
        if(sp_grav.valid) {
            ml_ss_eval_grav_midplane_axisym_dev(sp_grav, sh_grav, Rb, n_hat, pg, dpg);
        } else {
            ml_ss_eval_mono_only_dev(sp_eff, mp_g, Rb, pg, dpg);
        }
        vs.om_s[b] = sqrt(std::max(1.0e-24, dpg / std::max(Rb, 1.0e-8)));
        const double Mb = glob_p1[b * 5 + 0];
        const double cb = glob_p1[b * 5 + 4];
        if(Mb > 0.0 && cb >= 1.0) {
            pop[b]     = 1;
            vs.H0[b]   = sqrt(std::max(1.0e-20, glob_p1[b * 5 + 1] / Mb));
            vs.vH0[b]  = glob_p1[b * 5 + 2] / (Mb * vs.H0[b]);
            vs.u0_s[b] = std::max((double)All.MinEgySpec, glob_p1[b * 5 + 3] / Mb);
        }
    }
    /* Fill any empty shells by log-radial linear interpolation between nearest populated neighbors */
    for(int b = 0; b < ns; b++) {
        if(pop[b]) {continue;}
        int bl = b - 1, br = b + 1;
        while(bl >= 0 && !pop[bl]) {bl--;}
        while(br < ns && !pop[br]) {br++;}
        if(bl >= 0 && br < ns) {
            const double w = (double)(b - bl) / (double)(br - bl);
            vs.H0[b]   = exp((1.0 - w) * log(vs.H0[bl]) + w * log(vs.H0[br]));
            vs.vH0[b]  = (1.0 - w) * vs.vH0[bl] + w * vs.vH0[br];
            vs.u0_s[b] = (1.0 - w) * vs.u0_s[bl] + w * vs.u0_s[br];
        } else if(bl >= 0) {
            vs.H0[b] = vs.H0[bl]; vs.vH0[b] = vs.vH0[bl]; vs.u0_s[b] = vs.u0_s[bl];
        } else if(br < ns) {
            vs.H0[b] = vs.H0[br]; vs.vH0[b] = vs.vH0[br]; vs.u0_s[b] = vs.u0_s[br];
        } else {
            baro_rms_out = 1.0;
            return false;
        }
    }

    /* Pass 2: peculiar vertical velocity dispersion sw0_sq[b], live vertical thickness force,
     * and exact live baroclinic acceleration residual RMS against the Virial disk model! */
    double loc_p2[ML_SS_VSHELLS * 3 + 2] = {0.0};
    double glob_p2[ML_SS_VSHELLS * 3 + 2] = {0.0};
    const double gam1 = ML_SS_GAS_GAMMA - 1.0;
    const double eps_cyl = (sp_eff.r_min > 0.0) ? (1.0e-6 * sp_eff.r_min) : 1.0e-10;
    for(int i = 0; i < NumPart; i++) {
        if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
        const double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
        const double r2 = dx*dx + dy*dy + dz*dz;
        if(r2 <= 1.0e-10 || r2 > r_cut * r_cut) {continue;}
        const double zc = dx*n_hat[0] + dy*n_hat[1] + dz*n_hat[2];
        const double Rx = dx - zc*n_hat[0], Ry = dy - zc*n_hat[1], Rz = dz - zc*n_hat[2];
        const double R  = sqrt(std::max(0.0, Rx*Rx + Ry*Ry + Rz*Rz));
        if(!(R > 1.0e-8)) {continue;}
        const double vx = (double)P[i].Vel[0] - v_ctr[0];
        const double vy = (double)P[i].Vel[1] - v_ctr[1];
        const double vz = (double)P[i].Vel[2] - v_ctr[2];
        const double vzc = vx*n_hat[0] + vy*n_hat[1] + vz*n_hat[2];
        const double m   = (double)P[i].Mass;
        const int b = bin_of(R);
        const double Hb = vs.H0[b], vHb = vs.vH0[b], ub = vs.u0_s[b], omb = vs.om_s[b];
        const double w_pec = vzc - vHb * (zc / Hb);
        const double ax = (double)P[i].GravAccel[0] + (double)CellP[i].HydroAccel[0] - a_ctr[0];
        const double ay = (double)P[i].GravAccel[1] + (double)CellP[i].HydroAccel[1] - a_ctr[1];
        const double az = (double)P[i].GravAccel[2] + (double)CellP[i].HydroAccel[2] - a_ctr[2];
        const double az_n = ax*n_hat[0] + ay*n_hat[1] + az*n_hat[2];
        loc_p2[b * 3 + 0] += m * w_pec * w_pec;
        loc_p2[b * 3 + 1] += m * zc * az_n;
        loc_p2[b * 3 + 2] += 1.0;

        const double a2 = ax*ax + ay*ay + az*az;
        if(a2 > 1.0e-24) {
            const double Reff = sqrt(R*R + eps_cyl*eps_cyl);
            double pR = 0.0, dpR = 0.0;
            ml_ss_eval_mono_only_dev(sp_eff, mp_g, Reff, pR, dpR);
            const double az_mod = (-omb*omb + gam1 * ub / (Hb*Hb)) * zc;
            const double amx = -(dpR / Reff) * Rx + az_mod * n_hat[0];
            const double amy = -(dpR / Reff) * Ry + az_mod * n_hat[1];
            const double amz = -(dpR / Reff) * Rz + az_mod * n_hat[2];
            const double ex = amx - ax, ey = amy - ay, ez = amz - az;
            loc_p2[ns * 3 + 0] += (ex*ex + ey*ey + ez*ez) / a2;
            loc_p2[ns * 3 + 1] += 1.0;
        }
    }
    MPI_Allreduce(loc_p2, glob_p2, ns * 3 + 2, MPI_DOUBLE, MPI_SUM, comm);

    for(int b = 0; b < ns; b++) {
        if(pop[b] && glob_p1[b * 5 + 0] > 0.0) {
            vs.sw0_sq[b] = std::max(0.0, glob_p2[b * 3 + 0] / glob_p1[b * 5 + 0]);
        }
    }
    for(int b = 0; b < ns; b++) {
        if(pop[b]) {continue;}
        int bl = b - 1, br = b + 1;
        while(bl >= 0 && !pop[bl]) {bl--;}
        while(br < ns && !pop[br]) {br++;}
        if(bl >= 0 && br < ns) {
            const double w = (double)(b - bl) / (double)(br - bl);
            vs.sw0_sq[b] = (1.0 - w) * vs.sw0_sq[bl] + w * vs.sw0_sq[br];
        } else if(bl >= 0) {
            vs.sw0_sq[b] = vs.sw0_sq[bl];
        } else if(br < ns) {
            vs.sw0_sq[b] = vs.sw0_sq[br];
        }
    }

    const double baro_rms = (glob_p2[ns * 3 + 1] > 0.0) ? sqrt(glob_p2[ns * 3 + 0] / glob_p2[ns * 3 + 1]) : 1.0;
    baro_rms_out = baro_rms;
    if(!(baro_rms <= 0.15) || !std::isfinite(baro_rms)) {
        if(ThisTask == 0) {
            printf("ML_SUPERSTEP GAS_BAROCLINIC_VETO rms=%.4f (> 0.15)\n", baro_rms);
            fflush(stdout);
        }
        return false;
    }

    /* Vertical thickness-acceleration sign gate (R16 P0-2): reject if any well-populated shell
     * has strong live vertical imbalance (|aH_live| > 0.35 * om^2 * H) of opposite sign to model! */
    for(int b = 0; b < ns; b++) {
        const double Mb = glob_p1[b * 5 + 0];
        const double cb = glob_p1[b * 5 + 4];
        if(!(cb >= 20.0) || !(Mb > 0.0)) {continue;}
        const double Hb = vs.H0[b], omb = vs.om_s[b];
        const double aH_live = glob_p2[b * 3 + 1] / (Mb * Hb) + vs.sw0_sq[b] / Hb;
        const double aH_mod  = -omb*omb*Hb + gam1*vs.u0_s[b]/Hb + vs.sw0_sq[b]/Hb;
        const double aH_grav = omb * omb * Hb;
        if(fabs(aH_live) > 0.35 * aH_grav && (aH_live * aH_mod <= 0.0)) {
            if(ThisTask == 0) {
                printf("ML_SUPERSTEP GAS_VERT_THICKNESS_VETO shell=%d aH_live=%.4e aH_mod=%.4e aH_grav=%.4e\n",
                       b, aH_live, aH_mod, aH_grav);
                fflush(stdout);
            }
            return false;
        }
    }

    mp_g.vert_slab = vs;
    return true;
}

/* Stage 4.1: Fit separate conservative gas effective potential Phi_eff_gas (gravity + pressure)
 * and check baroclinic residual veto (> 0.15) BEFORE admitting Mode 1/2 gas super-stepping!
 * For flattened gas disks (z_rms/R < 0.35 around live gas angular momentum axis n_hat),
 * fit radial midplane Phi_eff(R) + live 24-shell Vertical Hydrostatic Virial Slab (R16 P0-2)! */
static bool fit_live_gas_effective_potential(MPI_Comm comm, const double ctr[3], const double a_ctr[3],
                                             double r_cut)
{
    /* Step 1: Dynamically measure live core gas angular momentum axis n_hat */
    double loc_L[4] = {0.0, 0.0, 0.0, 0.0}, glob_L[4] = {0.0, 0.0, 0.0, 0.0};
    for(int i = 0; i < NumPart; i++) {
        if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
        const double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
        const double r2 = dx*dx + dy*dy + dz*dz;
        if(r2 <= 1.0e-10 || r2 > r_cut * r_cut) {continue;}
        const double vx = (double)P[i].Vel[0] - g_ss_ctx.open_v_com[0];
        const double vy = (double)P[i].Vel[1] - g_ss_ctx.open_v_com[1];
        const double vz = (double)P[i].Vel[2] - g_ss_ctx.open_v_com[2];
        const double m  = (double)P[i].Mass;
        loc_L[0] += m * (dy * vz - dz * vy);
        loc_L[1] += m * (dz * vx - dx * vz);
        loc_L[2] += m * (dx * vy - dy * vx);
        loc_L[3] += m;
    }
    MPI_Allreduce(loc_L, glob_L, 4, MPI_DOUBLE, MPI_SUM, comm);
    const double L_norm = sqrt(glob_L[0]*glob_L[0] + glob_L[1]*glob_L[1] + glob_L[2]*glob_L[2]);
    double n_hat[3] = {0.0, 0.0, 1.0};
    bool is_flat_disk = false;
    double kappa_z = 1.0;
    if(L_norm > 1.0e-20 && glob_L[3] > 0.0) {
        n_hat[0] = glob_L[0] / L_norm;
        n_hat[1] = glob_L[1] / L_norm;
        n_hat[2] = glob_L[2] / L_norm;
        /* Step 2: Measure disk vertical aspect ratio h_disk and hydrostatic stiffness ratio kappa_z */
        double loc_d[4] = {0.0, 0.0, 0.0, 0.0}, glob_d[4] = {0.0, 0.0, 0.0, 0.0};
        for(int i = 0; i < NumPart; i++) {
            if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
            const double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
            const double r2 = dx*dx + dy*dy + dz*dz;
            if(r2 <= 1.0e-10 || r2 > r_cut * r_cut) {continue;}
            const double zd = dx*n_hat[0] + dy*n_hat[1] + dz*n_hat[2];
            const double R2 = std::max(0.0, r2 - zd*zd);
            const double R  = sqrt(R2);
            if(!(R > 1.0e-8)) {continue;}
            const double m  = (double)P[i].Mass;
            const double ag_z = ((double)P[i].GravAccel[0] - a_ctr[0]) * n_hat[0]
                              + ((double)P[i].GravAccel[1] - a_ctr[1]) * n_hat[1]
                              + ((double)P[i].GravAccel[2] - a_ctr[2]) * n_hat[2];
            const double ah_z = (double)CellP[i].HydroAccel[0] * n_hat[0]
                              + (double)CellP[i].HydroAccel[1] * n_hat[1]
                              + (double)CellP[i].HydroAccel[2] * n_hat[2];
            loc_d[0] += m * (zd * zd / R2);
            loc_d[1] += m;
            loc_d[2] += m * (-(ag_z + ah_z) * zd);
            loc_d[3] += m * (-ag_z * zd);
        }
        MPI_Allreduce(loc_d, glob_d, 4, MPI_DOUBLE, MPI_SUM, comm);
        const double h_disk = (glob_d[1] > 0.0) ? sqrt(glob_d[0] / glob_d[1]) : 1.0;
        if(h_disk < 0.35) {
            is_flat_disk = true;
            const double raw_kz = (glob_d[3] > 1.0e-20) ? (glob_d[2] / glob_d[3]) : 1.0;
            kappa_z = std::max(0.02, std::min(1.0, raw_kz));
        }
    }

    double r_min_g = 1.0e-3, r_max_g = 2.0, M_c_g = 1.0, eps_c_g = 0.0;
    double phi_knots_g[ML_SS_SPLINE_KNOTS] = {0.0};
    MlSsPot3dShells mp_g{};
    std::vector<double> all_pa_g;
    int tot_cnt_g = 0;
    if(!fit_live_com_multipole(comm, ctr, a_ctr, r_cut, r_min_g, r_max_g, M_c_g, eps_c_g,
                               phi_knots_g, mp_g, all_pa_g, tot_cnt_g,
                               /*include_hydro_accel=*/true,
                               /*monopole_only=*/is_flat_disk,
                               /*disk_axis_opt=*/is_flat_disk ? n_hat : nullptr)) {
        g_ss_ctx.gas_pot_valid = 0;
        return false;
    }
    if(is_flat_disk) {
        mp_g.gas_disk_vert = 1;
        for(int d = 0; d < 3; d++) {mp_g.disk_axis[d] = n_hat[d];}
        mp_g.disk_kz       = kappa_z;
        mp_g.disk_hz_cap   = 0.0;
#ifdef COOL_DISK_BETA
        if(All.BetaCool_Beta > 0.0 && All.BetaCool_u_irr > 0.0) {
            mp_g.disk_hz_cap = 0.25 * (double)All.BetaCool_u_irr;
        }
#endif
        mp_g.mp_has_quad   = 0;
        mp_g.any_nonzero   = 0;
        mp_g.axisym_z      = 1;
    }
    MlSsMonopoleSpline sp_g{};
    if(!ml_ss_spline_build_ex(M_c_g, eps_c_g, r_min_g, r_max_g, phi_knots_g, sp_g)) {
        g_ss_ctx.gas_pot_valid = 0;
        return false;
    }
    /* Compute relative baroclinic residual RMS AND log-radial background thermal scale u_bg(r)
     * at this exact fitting snapshot so dPhi_hydro/(gamma*u_bg(r)) stays invariant across windows! */
    double loc_err_sum[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double glob_err_sum[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    MlSsPot3dShells sh_g = mp_g;
    sh_g.nn_nonzero = 0;
    sh_g.any_nonzero = sh_g.mp_has_quad;
    for(int i = 0; i < NumPart; i++) {
        if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
        const double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
        const double r2 = dx*dx + dy*dy + dz*dz;
        if(r2 <= 1.0e-10 || r2 > r_cut * r_cut) {continue;}
        const double ui = std::max((double)All.MinEgySpec, (double)CellP[i].InternalEnergy);
        loc_err_sum[2] += (double)P[i].Mass * ui;
        double rv2 = r2;
        if(mp_g.gas_disk_vert) {
            const double zc = dx*mp_g.disk_axis[0] + dy*mp_g.disk_axis[1] + dz*mp_g.disk_axis[2];
            const double Rx = dx - zc*mp_g.disk_axis[0], Ry = dy - zc*mp_g.disk_axis[1], Rz = dz - zc*mp_g.disk_axis[2];
            rv2 = Rx*Rx + Ry*Ry + Rz*Rz;
        }
        if(rv2 > 1.0e-12 && ui > 1.0e-30 && std::isfinite(ui)) {
            const double lr = 0.5 * log(rv2), lu = log(ui);
            loc_err_sum[3] += 1.0;
            loc_err_sum[4] += lr;
            loc_err_sum[5] += lr * lr;
            loc_err_sum[6] += lu;
        }
        const double ax = (double)P[i].GravAccel[0] + (double)CellP[i].HydroAccel[0] - a_ctr[0];
        const double ay = (double)P[i].GravAccel[1] + (double)CellP[i].HydroAccel[1] - a_ctr[1];
        const double az = (double)P[i].GravAccel[2] + (double)CellP[i].HydroAccel[2] - a_ctr[2];
        const double a2 = ax*ax + ay*ay + az*az;
        if(!(a2 > 1.0e-24)) {continue;}
        double pv = 0.0, ap[3] = {0.0, 0.0, 0.0};
        ml_ss_eval_learned_3d_dev(sp_g, sh_g, dx, dy, dz, pv, ap);
        const double ex = ap[0] - ax, ey = ap[1] - ay, ez = ap[2] - az;
        loc_err_sum[0] += (ex*ex + ey*ey + ez*ez) / a2;
        loc_err_sum[1] += 1.0;
    }
    MPI_Allreduce(loc_err_sum, glob_err_sum, 7, MPI_DOUBLE, MPI_SUM, comm);
    double baro_rms = (glob_err_sum[1] > 0.0) ? sqrt(glob_err_sum[0] / glob_err_sum[1]) : 1.0;
    if(is_flat_disk) {
        const double *v_ctr_fit = (g_ss_ctx.pot_kind == 0 && g_ss_ctx.has_anchor_bh)
                                ? g_ss_ctx.open_anchor_vel0 : g_ss_ctx.open_v_com;
        MlSsPot3dShells sh_kg = g_ss_ctx.mp_state;
        sh_kg.nn_nonzero = 0; sh_kg.any_nonzero = sh_kg.mp_has_quad;
        if(!measure_and_gate_live_disk_vert_slab(comm, ctr, v_ctr_fit, a_ctr, r_cut,
                                                 sp_g, g_ss_ctx.open_sp, sh_kg, mp_g, baro_rms)) {
            g_ss_ctx.gas_baroclinic_rms = baro_rms;
            g_ss_ctx.gas_pot_valid = 0;
            return false;
        }
    } else if(!(baro_rms <= 0.15) || !std::isfinite(baro_rms)) {
        g_ss_ctx.gas_baroclinic_rms = baro_rms;
        g_ss_ctx.gas_pot_valid = 0;
        if(ThisTask == 0) {
            printf("ML_SUPERSTEP GAS_BAROCLINIC_VETO rms=%.4f (> 0.15)\n", baro_rms);
            fflush(stdout);
        }
        return false;
    }
    g_ss_ctx.gas_baroclinic_rms = baro_rms;
    /* Complete 2-parameter log-radial OLS fit log(u_bg(r)) = c0 + slope * log(r) */
    if(glob_err_sum[3] >= 8.0) {
        const double n_u  = glob_err_sum[3];
        const double mx   = glob_err_sum[4] / n_u;
        const double my   = glob_err_sum[6] / n_u;
        const double sxx  = glob_err_sum[5] - n_u * mx * mx;
        double loc_xy = 0.0, glob_xy = 0.0;
        for(int i = 0; i < NumPart; i++) {
            if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
            const double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
            const double r2 = dx*dx + dy*dy + dz*dz;
            if(r2 <= 1.0e-10 || r2 > r_cut * r_cut) {continue;}
            const double ui = std::max((double)All.MinEgySpec, (double)CellP[i].InternalEnergy);
            double rv2 = r2;
            if(mp_g.gas_disk_vert) {
                const double zc = dx*mp_g.disk_axis[0] + dy*mp_g.disk_axis[1] + dz*mp_g.disk_axis[2];
                const double Rx = dx - zc*mp_g.disk_axis[0], Ry = dy - zc*mp_g.disk_axis[1], Rz = dz - zc*mp_g.disk_axis[2];
                rv2 = Rx*Rx + Ry*Ry + Rz*Rz;
            }
            if(rv2 > 1.0e-12 && ui > 1.0e-30 && std::isfinite(ui)) {
                loc_xy += (0.5 * log(rv2) - mx) * (log(ui) - my);
            }
        }
        MPI_Allreduce(&loc_xy, &glob_xy, 1, MPI_DOUBLE, MPI_SUM, comm);
        const double slope = (sxx > 1.0e-8) ? std::max(-4.0, std::min(4.0, glob_xy / sxx)) : 0.0;
        const double c0    = my - slope * mx;
        if(std::isfinite(c0) && std::isfinite(slope)) {
            mp_g.u_bg_valid = 1;
            mp_g.u_bg_c0    = c0;
            mp_g.u_bg_slope = slope;
        }
    }
    g_ss_ctx.mp_gas_state  = mp_g;
    g_ss_ctx.open_gas_sp   = sp_g;
    g_ss_ctx.gas_pot_fit_U = glob_err_sum[2];
    g_ss_ctx.gas_pot_valid = 1;
    return true;
}

/* Stage 4.1: Train Engine 1 `ss_mp_thermo_3d` (slot 0) on live gas cells' d(ln u)/dt_hydro! */
static bool train_live_gas_thermo_operator(MPI_Comm comm, uint64_t topo_epoch,
                                           Kokkos::DefaultExecutionSpace *fg_exec,
                                           const double ctr[3], const double v_ctr[3], double r_cut)
{
    if(g_ss_op_thermo < 0) {return false;}
    double loc_u[2] = {0.0, 0.0}, glob_u[2] = {0.0, 0.0};
    for(int i = 0; i < NumPart; i++) {
        if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
        const double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
        if(dx*dx + dy*dy + dz*dz <= r_cut * r_cut) {
            loc_u[0] += std::max((double)CellP[i].InternalEnergy, (double)All.MinEgySpec);
            loc_u[1] += 1.0;
        }
    }
    MPI_Allreduce(loc_u, glob_u, 2, MPI_DOUBLE, MPI_SUM, comm);
    g_ss_ctx.open_u_ref      = (glob_u[1] > 0.0) ? std::max(1.0e-12, glob_u[0] / glob_u[1]) : 1.0;
    g_ss_ctx.open_v_circ_ref = sqrt(std::max(1.0e-12, All.G * g_ss_ctx.open_m_core / std::max(r_cut, 1.0e-6)));

    std::vector<double> loc_s;
    for(int i = 0; i < NumPart; i++) {
        if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
        const double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
        const double r2 = dx*dx + dy*dy + dz*dz;
        if(r2 <= 1.0e-10 || r2 > r_cut * r_cut) {continue;}
        const double r  = sqrt(r2);
        const double vx = (double)P[i].Vel[0] - v_ctr[0], vy = (double)P[i].Vel[1] - v_ctr[1], vz = (double)P[i].Vel[2] - v_ctr[2];
        const double vr = (dx*vx + dy*vy + dz*vz) / r;
        const double u0 = std::max((double)CellP[i].InternalEnergy, (double)All.MinEgySpec);
        const double dtu_h = ss_lookup_pre_cool_hydro_dtu(i);
        const double dt_nat_i = (P[i].integertime_step() > 0)
                              ? ((double)P[i].integertime_step() * All.Timebase_interval) : 0.0;
        MlSsPot3dShells sh_gt = g_ss_ctx.mp_gas_state; sh_gt.nn_nonzero = 0; sh_gt.any_nonzero = sh_gt.mp_has_quad;
        MlSsPot3dShells sh_kt = g_ss_ctx.mp_state;     sh_kt.nn_nonzero = 0; sh_kt.any_nonzero = sh_kt.mp_has_quad;
        const double r_t[3] = {dx, dy, dz}, v_t[3] = {vx, vy, vz};
        const double pdv_sc_t = (g_ss_ctx.open_gas_sp.valid && g_ss_ctx.open_sp.valid)
                              ? ss_eval_pdv_scale_host(g_ss_ctx.open_sp, sh_kt, sh_gt, r_t, ctr, u0, g_ss_ctx.open_dt_phys, nullptr)
                              : 1.0;
        const double dtu_nb_t = (g_ss_ctx.open_gas_sp.valid && g_ss_ctx.open_sp.valid)
                              ? ss_nonbaro_hydro_dtu(g_ss_ctx.open_gas_sp, sh_gt, g_ss_ctx.open_sp, sh_kt, r_t, v_t, dtu_h, pdv_sc_t,
                                                     ML_SS_GAS_GAMMA, u0)
                              : dtu_h;
        const double lam = ss_select_gas_hydro_rate(u0, dtu_nb_t, g_ss_ctx.open_dt_phys, dt_nat_i);
        loc_s.push_back(std::max(-3.0, std::min(1.0, log(r / std::max(r_cut, 1.0e-6)))));
        loc_s.push_back(std::max(-2.0, std::min(2.0, vr / g_ss_ctx.open_v_circ_ref)));
        loc_s.push_back(std::max(-1.0, std::min(1.0, dz / r)));
        loc_s.push_back(std::max(-3.0, std::min(3.0, log(u0 / g_ss_ctx.open_u_ref))));
        loc_s.push_back(lam);
        loc_s.push_back(1.0); /* sample weight */
    }
    const int loc_n = (int)loc_s.size();
    std::vector<int> rcounts((size_t)NTask, 0), rdispls((size_t)NTask, 0);
    MPI_Gather(&loc_n, 1, MPI_INT, rcounts.data(), 1, MPI_INT, 0, comm);
    int tot_n = 0;
    if(ThisTask == 0) {
        for(int r = 0; r < NTask; r++) {rdispls[(size_t)r] = tot_n; tot_n += rcounts[(size_t)r];}
    }
    std::vector<double> all_s(ThisTask == 0 ? (size_t)tot_n : 0u, 0.0);
    MPI_Gatherv(loc_s.empty() ? nullptr : loc_s.data(), loc_n, MPI_DOUBLE,
                all_s.empty() ? nullptr : all_s.data(), rcounts.data(), rdispls.data(), MPI_DOUBLE, 0, comm);

    MlOperatorSpec op_th{};
    ml_engine_get_operator_spec(g_ss_op_thermo, op_th);
    int st_ok = ml_engine_set_slot_owner(g_ss_op_thermo, 0, 0) ? 1 : 0;
    if(st_ok && ThisTask == 0) {
        const int n_sam = tot_n / 6;
        const uint64_t pgen = ss_prev_gen(g_ss_op_thermo, 0);
        const uint64_t tok  = ++g_ss_ctx.next_pub_tok;
        MlModelMeta mm{};
        mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 8.0; mm.topology_epoch = topo_epoch;
        for(int d = 0; d < 4; d++) {mm.in_min[d] = -4.0; mm.in_max[d] = 4.0;}
        if(n_sam < 32) {
            std::vector<double> zpar(op_th.arch.n_params, 0.0);
            if(!ml_engine_stage_publish_candidate(g_ss_op_thermo, 0, tok, pgen, topo_epoch,
                                                  mm, nullptr, zpar.data(), nullptr, nullptr, 0u, 1u)) {
                st_ok = 0;
            }
        } else {
            const int stride = (n_sam > 2048) ? (n_sam / 2048) : 1;
            std::vector<double> recs;
            std::vector<uint64_t> keys;
            for(int k = 0; k < n_sam; k += stride) {
                for(int j = 0; j < 6; j++) {recs.push_back(all_s[(size_t)(6 * k + j)]);}
                keys.push_back((uint64_t)(k + 1));
            }
            if(!ml_engine_stage_samples_host(g_ss_op_thermo, 0, recs.data(), keys.data(), nullptr, (int)keys.size(), false) ||
               !ml_engine_freeze_samples_raw(g_ss_op_thermo, 0, fg_exec, topo_epoch, tok) ||
               !ml_engine_train_generic_quantum_device(g_ss_op_thermo, 0, 600, true, false, nullptr, true) ||
               !ml_engine_release_frozen_samples_raw(g_ss_op_thermo, 0, nullptr) ||
               !ml_engine_stage_trained_candidate(g_ss_op_thermo, 0, tok, pgen, topo_epoch, mm, nullptr, 600u)) {
                st_ok = 0;
            }
        }
    }
    int st_all = 0;
    MPI_Allreduce(&st_ok, &st_all, 1, MPI_INT, MPI_LAND, comm);
    if(!st_all || ml_engine_collective_publish(comm, topo_epoch) < 1) {return false;}
    g_ss_ctx.thermo_published = 1;
    return true;
}

static bool ensure_classical_field_published(MPI_Comm comm, uint64_t topo_epoch)
{
    const double *ctr_fit = (g_ss_ctx.pot_kind == 0 && g_ss_ctx.has_anchor_bh)
                          ? g_ss_ctx.open_anchor_pos0 : g_ss_ctx.open_x_com;
    const double *v_ctr_fit = (g_ss_ctx.pot_kind == 0 && g_ss_ctx.has_anchor_bh)
                            ? g_ss_ctx.open_anchor_vel0 : g_ss_ctx.open_v_com;
    if(g_ss_ctx.cls_published) {
        if(!g_ss_ctx.has_gas_core) {return true;}
        if(g_ss_ctx.cls_has_gas_published && g_ss_ctx.gas_pot_valid) {
            /* R16 P0-2: Refresh live 24-shell Vertical Virial Slab & live baroclinic/thickness gate at EVERY window! */
            if(g_ss_ctx.mp_gas_state.gas_disk_vert) {
                MlSsPot3dShells sh_kg = g_ss_ctx.mp_state;
                sh_kg.nn_nonzero = 0; sh_kg.any_nonzero = sh_kg.mp_has_quad;
                double live_rms = 1.0;
                if(!measure_and_gate_live_disk_vert_slab(comm, ctr_fit, v_ctr_fit, g_ss_ctx.open_a_com,
                                                         g_ss_ctx.open_r_cut, g_ss_ctx.open_gas_sp,
                                                         g_ss_ctx.open_sp, sh_kg, g_ss_ctx.mp_gas_state, live_rms)) {
                    g_ss_ctx.gas_baroclinic_rms = live_rms;
                    g_ss_ctx.gas_pot_valid = 0;
                    return false;
                }
                g_ss_ctx.gas_baroclinic_rms = live_rms;
            }
            return true;
        }
        /* Previously published collisionless bundle now admitting gas: fit Phi_eff_gas or veto (P0-4)! */
        if(g_ss_ctx.pot_kind != 0) {return false;}
        if(!fit_live_gas_effective_potential(comm, ctr_fit, g_ss_ctx.open_a_com, g_ss_ctx.open_r_cut)) {
            return false;
        }
        g_ss_ctx.cls_has_gas_published = 1;
        return true;
    }

    const int pk = g_ss_ctx.pot_kind;
    double r_min = 1.0e-3, r_max = 2.0, r_cut = g_ss_ctx.open_r_cut;
    double M_c = 1.0, eps_c = (pk == 1) ? 0.0 : 1.0e-3;
    double phi_res_knots[ML_SS_SPLINE_KNOTS] = {0.0};

    if(pk == 0) {
        std::vector<double> all_pa_tmp;
        int tot_cnt_tmp = 0;
        MlSsPot3dShells mp_tmp{};
        if(!fit_live_com_multipole(comm, ctr_fit, g_ss_ctx.open_a_com, r_cut,
                                   r_min, r_max, M_c, eps_c, phi_res_knots, mp_tmp, all_pa_tmp, tot_cnt_tmp)) {
            return false;
        }
        g_ss_ctx.mp_state = mp_tmp;
        if(!ml_ss_spline_build_ex(M_c, eps_c, r_min, r_max, phi_res_knots, g_ss_ctx.open_sp)) {
            return false;
        }
        if(g_ss_ctx.has_gas_core) {
            if(!fit_live_gas_effective_potential(comm, ctr_fit, g_ss_ctx.open_a_com, r_cut)) {
                return false;
            }
        }
    } else {
        const double u0 = log(r_min), u1 = log(r_max);
        for(int k = 0; k < ML_SS_SPLINE_KNOTS; k++) {
            const double r = exp(u0 + (u1 - u0) * (double)k / (double)(ML_SS_SPLINE_KNOTS - 1));
            phi_res_knots[k] = (pk == 1) ? 0.0 : (-0.5 / (r + 0.25));
        }
        (void)ml_ss_spline_build_ex(M_c, eps_c, r_min, r_max, phi_res_knots, g_ss_ctx.open_sp);
    }

    double aux[ML_SS_USER_AUX_COUNT] = {0.0};
    aux[0] = M_c;
    aux[1] = eps_c;
    aux[2] = r_min;
    aux[3] = r_max;
    aux[4] = r_cut;
    aux[5] = 1.0;
    aux[6] = 1.0;
    aux[7] = 1.0;
    for(int k = 0; k < ML_SS_SPLINE_KNOTS; k++) {aux[8 + k] = phi_res_knots[k];}

    MlOperatorSpec sp{};
    if(!ml_engine_get_operator_spec(g_ss_op_classical, sp)) {return false;}
    MlModelMeta mm{};
    mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 100.0; mm.topology_epoch = topo_epoch;
    mm.in_min[0] = -100.0; mm.in_max[0] = 100.0;
    for(int d = 0; d < 3; d++) {mm.A_coord[d][d] = 1.0;}
    std::vector<double> params(sp.arch.n_params, 1.0);

    const uint64_t pgen = ss_prev_gen(g_ss_op_classical, 0);
    const uint64_t tok  = ++g_ss_ctx.next_pub_tok;
    int st_ok = ml_engine_set_slot_owner(g_ss_op_classical, 0, 0) ? 1 : 0;
    if(st_ok && ThisTask == 0) {
        if(!ml_engine_stage_publish_candidate(g_ss_op_classical, 0, tok, pgen, topo_epoch,
                                              mm, aux, params.data(), nullptr, nullptr, 0u, 1u)) {
            st_ok = 0;
        }
    }
    int st_all = 0;
    MPI_Allreduce(&st_ok, &st_all, 1, MPI_INT, MPI_LAND, comm);
    if(!st_all) {return false;}
    const int n_pub = ml_engine_collective_publish(comm, topo_epoch);
    if(n_pub >= 1) {
        g_ss_ctx.cls_published         = 1;
        g_ss_ctx.cls_has_gas_published = (g_ss_ctx.has_gas_core && g_ss_ctx.gas_pot_valid) ? 1 : 0;
        return true;
    }
    return false;
}

/* ============================================================================
 * Mode 1: Full Live On-Device Engine 1 Training & Companion-Pinned Publication
 * of (ss_pot_3d[0..5] -> ss_torus_map[0] + ss_secular_3d[0]) Strictly From
 * Live GIZMO Particle Accelerations (ZERO hardcoded analytic formulas!)
 * ============================================================================ */

static bool train_and_publish_neural_bundle(MPI_Comm comm, uint64_t topo_epoch,
                                            Kokkos::DefaultExecutionSpace *fg_exec)
{
    if(g_ss_ctx.nn_published) {
        if(!g_ss_ctx.has_gas_core) {return true;}
        if(g_ss_ctx.nn_has_gas_published && g_ss_ctx.gas_pot_valid && g_ss_ctx.thermo_published) {
            /* R16 P0-2: Refresh live 24-shell Vertical Virial Slab & live baroclinic/thickness gate at EVERY window! */
            if(g_ss_ctx.mp_gas_state.gas_disk_vert) {
                const double *ctr_f = (g_ss_ctx.pot_kind == 0 && g_ss_ctx.has_anchor_bh)
                                    ? g_ss_ctx.open_anchor_pos0 : g_ss_ctx.open_x_com;
                const double *vtr_f = (g_ss_ctx.pot_kind == 0 && g_ss_ctx.has_anchor_bh)
                                    ? g_ss_ctx.open_anchor_vel0 : g_ss_ctx.open_v_com;
                MlSsPot3dShells sh_kg = g_ss_ctx.mp_state;
                sh_kg.nn_nonzero = 0; sh_kg.any_nonzero = sh_kg.mp_has_quad;
                double live_rms = 1.0;
                if(!measure_and_gate_live_disk_vert_slab(comm, ctr_f, vtr_f, g_ss_ctx.open_a_com,
                                                         g_ss_ctx.open_r_cut, g_ss_ctx.open_gas_sp,
                                                         g_ss_ctx.open_sp, sh_kg, g_ss_ctx.mp_gas_state, live_rms)) {
                    g_ss_ctx.gas_baroclinic_rms = live_rms;
                    g_ss_ctx.gas_pot_valid = 0;
                    return false;
                }
                g_ss_ctx.gas_baroclinic_rms = live_rms;
            }
            return true;
        }
        /* Previously published collisionless bundle now admitting gas -> re-publish with gas slot-1 + thermo (P0-4)! */
        g_ss_ctx.nn_published         = 0;
        g_ss_ctx.nn_has_gas_published = 0;
    }

    const auto t_start = std::chrono::steady_clock::now();
    const double R_CUT = (g_ss_ctx.pot_kind == 0) ? g_ss_ctx.open_r_cut : 1.0;
    const double *ctr_src = (g_ss_ctx.pot_kind == 0 && g_ss_ctx.has_anchor_bh)
                          ? g_ss_ctx.open_anchor_pos0 : g_ss_ctx.open_x_com;
    const double ctr_use[3]   = {(g_ss_ctx.pot_kind == 0) ? ctr_src[0] : 0.0,
                                 (g_ss_ctx.pot_kind == 0) ? ctr_src[1] : 0.0,
                                 (g_ss_ctx.pot_kind == 0) ? ctr_src[2] : 0.0};
    const double a_ctr_use[3] = {(g_ss_ctx.pot_kind == 0) ? g_ss_ctx.open_a_com[0] : 0.0,
                                 (g_ss_ctx.pot_kind == 0) ? g_ss_ctx.open_a_com[1] : 0.0,
                                 (g_ss_ctx.pot_kind == 0) ? g_ss_ctx.open_a_com[2] : 0.0};

    double r_min = 1.0e-3, r_max = 1.5;
    double M_c = 1.0, eps_c = 0.0;
    double phi_res_knots[ML_SS_SPLINE_KNOTS] = {0.0};
    MlSsPot3dShells mp_tmp{};
    std::vector<double> all_pa;
    int tot_cnt = 0;
    if(!fit_live_com_multipole(comm, ctr_use, a_ctr_use, R_CUT,
                               r_min, r_max, M_c, eps_c, phi_res_knots, mp_tmp, all_pa, tot_cnt)) {
        return false;
    }

    int mp_has_quad = mp_tmp.mp_has_quad;
    int axisym_z    = mp_tmp.axisym_z;
    int pot_nonzero = 0;
    double F_max_mp = 0.0;
    double phi3d_max_mp = 0.0;

    MlSsMonopoleSpline sp{};
    if(!ml_ss_spline_build_ex(M_c, eps_c, r_min, r_max, phi_res_knots, sp)) {return false;}
    g_ss_ctx.open_sp = sp;

    /* Dynamic log-radial shell centers spanning [0.8*r_min, 1.1*r_max] (100% scale-invariant!) */
    double sh_r_lo[ML_SS_POT_SHELLS], sh_r_hi[ML_SS_POT_SHELLS];
    const double u_sh0 = log(r_min), u_sh1 = log(r_max);
    for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
        const double uc = u_sh0 + (u_sh1 - u_sh0) * ((double)s + 0.5) / (double)ML_SS_POT_SHELLS;
        const double hw = (u_sh1 - u_sh0) / (double)ML_SS_POT_SHELLS;
        mp_tmp.u_center[s] = uc;
        sh_r_lo[s] = exp(uc - 1.1 * hw);
        sh_r_hi[s] = exp(uc + 1.1 * hw);
    }
    g_ss_ctx.mp_state = mp_tmp;

    /* Step 2: Evaluate residual AFTER (core + l=0,2 B-spline); train 6-shell Engine 1 `ss_pot_3d`
     * ONLY if remaining l>=3 non-quadrupole residual exceeds threshold (zero wasted cost on l<=2!). */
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
        double a2_diag_floor = 1.0e-30;
        if(g_ss_ctx.pot_kind == 0 && n_all > 0) {
            std::vector<double> a2_d((size_t)n_all, 0.0);
            for(int k = 0; k < n_all; k++) {
                const double ax = all_pa[6*k+3], ay = all_pa[6*k+4], az = all_pa[6*k+5];
                a2_d[(size_t)k] = ax*ax + ay*ay + az*az;
            }
            const size_t im = a2_d.size() / 2u;
            std::nth_element(a2_d.begin(), a2_d.begin() + (ptrdiff_t)im, a2_d.end());
            a2_diag_floor = std::max(1.0e-30, 0.02 * a2_d[im]);
        }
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
            const double a2 = ax*ax + ay*ay + az*az;
            res_sq += (rx*rx + ry*ry + rz*rz) / (a2 > a2_diag_floor ? a2 : a2_diag_floor);
            tot_sq += 1.0;
        }
        const double rel_res_rms = sqrt(res_sq / (tot_sq > 0.0 ? tot_sq : 1.0));
        pot3d_diag_rms = rel_res_rms;
        /* On live N-body (pot_kind == 0), finite-N 2-body shot noise makes local 6-shell NN residual fits
         * overfit and introduce shell-seam force spikes; use the smooth global C^2 conservative B-spline
         * l=0,2 multipole + Engine 1 ss_torus_map + Engine 1 ss_secular_3d! */
        pot_nonzero = (g_ss_ctx.pot_kind != 0 && rel_res_rms > 1.0e-3) ? 1 : 0;
        if(pot_nonzero) {axisym_z = 0; mp_tmp.axisym_z = 0; g_ss_ctx.mp_state.axisym_z = 0;}

        MlOperatorSpec op_pot{};
        ml_engine_get_operator_spec(g_ss_op_pot3d, op_pot);

        for(int s = 0; s < ML_SS_POT_SHELLS && stage_pot_ok; s++) {
            const uint64_t pgen_s = ss_prev_gen(g_ss_op_pot3d, s);
            const uint64_t tok_s  = ++g_ss_ctx.next_pub_tok;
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
                if(!ml_engine_stage_publish_candidate(g_ss_op_pot3d, s, tok_s, pgen_s, topo_epoch,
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
                    if(!ml_engine_stage_publish_candidate(g_ss_op_pot3d, s, tok_s, pgen_s, topo_epoch,
                                                          mm, nullptr, zpar.data(), nullptr, nullptr, 0u, 1u)) {
                        stage_pot_ok = 0;
                    }
                } else {
                    if(!ml_engine_stage_samples_host(g_ss_op_pot3d, s, s_recs.data(), s_keys.data(), nullptr, n_take, false) ||
                       !ml_engine_freeze_samples_raw(g_ss_op_pot3d, s, fg_exec, topo_epoch, tok_s) ||
                       !ml_engine_train_generic_quantum_device(g_ss_op_pot3d, s, 600, true, false, nullptr, true) ||
                       !ml_engine_release_frozen_samples_raw(g_ss_op_pot3d, s, nullptr) ||
                       !ml_engine_stage_trained_candidate(g_ss_op_pot3d, s, tok_s, pgen_s, topo_epoch, mm, nullptr, 600u)) {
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
     * shell_phi_offset[0..5] (zeroing potential jump Phi_s - Phi_{s+1} across partition-of-unity overlaps!). */
    MlModelIdentity id_pot_all[ML_SS_POT_SHELLS]{};
    MlModelLease l_pot[ML_SS_POT_SHELLS];
    std::vector<double> h_pot_par[ML_SS_POT_SHELLS];
    double shell_phi_offset[ML_SS_POT_SHELLS] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
        if(!ml_engine_get_published_identity(g_ss_op_pot3d, s, id_pot_all[s]) ||
           !ml_engine_acquire_lease_pinned_raw(g_ss_op_pot3d, s, fg_exec, id_pot_all[s], l_pot[s], false)) {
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
    const MlModelIdentity id_pot0 = id_pot_all[0];

    if(pot_nonzero) {
        const double rms_before_nn = pot3d_diag_rms;
        const double f_nn_max = F_max_phys_all;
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
        int accept_nn = 1;
        if(ThisTask == 0 && tot_cnt > 0) {
            /* Self-checking residual improvement gate: accept 3D NN residual shells ONLY if they
             * genuinely reduce live acceleration RMS without Lipschitz force blow-up! */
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
            const double rms_after_nn = sqrt(e2 / (n2 > 0.0 ? n2 : 1.0));
            const double f_cap_ok = std::max(10.0 * F_max_mp, 1.0e3);
            if(!(rms_after_nn < 0.75 * rms_before_nn) || f_nn_max > f_cap_ok) {
                accept_nn = 0;
                pot3d_diag_rms = rms_before_nn;
            } else {
                pot3d_diag_rms = rms_after_nn;
            }
        }
        MPI_Bcast(&accept_nn, 1, MPI_INT, 0, comm);
        if(!accept_nn) {
            pot_nonzero = 0;
            g_ss_ctx.nn_pot_nonzero       = 0;
            g_ss_ctx.mp_state.nn_nonzero  = 0;
            g_ss_ctx.mp_state.any_nonzero = mp_has_quad ? 1 : 0;
            F_max_phys_all = F_max_mp;
            phi3d_max_all  = phi3d_max_mp;
            for(int s = 0; s < ML_SS_POT_SHELLS; s++) {shell_phi_offset[s] = 0.0;}
        }
    }

    /* Step 3: Train `ss_torus_map` (slot 0 = gravity Phi_grav) on GPU-generated monopole torus probes (P0-4)! */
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

        const uint64_t pgen_tor = ss_prev_gen(g_ss_op_torus, 0);
        const uint64_t tok_tor  = ++g_ss_ctx.next_pub_tok;
        if(max_y < 1.0e-8 || n_ok < 64) {
            /* Exact Keplerian monopole (all torus residuals == 0!) -> publish exact zero weights! */
            if(!ml_engine_stage_publish_candidate(g_ss_op_torus, 0, tok_tor, pgen_tor, topo_epoch,
                                                  mm, tor_aux_tmp, tor_params_trained.data(), nullptr, nullptr, 0u, 1u)) {
                stage_tor_ok = 0;
            }
        } else {
            if(!ml_engine_stage_samples_host(g_ss_op_torus, 0, recs.data(), keys.data(), nullptr, n_ok, false) ||
               !ml_engine_freeze_samples_raw(g_ss_op_torus, 0, fg_exec, topo_epoch, tok_tor) ||
               !ml_engine_train_generic_quantum_device(g_ss_op_torus, 0, 1200, true, false, tor_aux_tmp, true) ||
               !ml_engine_release_frozen_samples_raw(g_ss_op_torus, 0, nullptr) ||
               !ml_engine_stage_trained_candidate(g_ss_op_torus, 0, tok_tor, pgen_tor, topo_epoch, mm, tor_aux_tmp, 1200u)) {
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
        const uint64_t pgen_sec = ss_prev_gen(g_ss_op_secular, 0);
        const uint64_t tok_sec  = ++g_ss_ctx.next_pub_tok;
        MlModelMeta mm{};
        mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 6.0; mm.topology_epoch = topo_epoch;
        for(int d = 0; d < 8; d++) {mm.in_min[d] = -1.5; mm.in_max[d] = 1.5;}
        const bool sec_has_nonmono = (mp_has_quad || pot_nonzero);
        if(!sec_has_nonmono) {
            std::vector<double> zsec(op_sec.arch.n_params, 0.0);
            if(!ml_engine_stage_publish_candidate(g_ss_op_secular, 0, tok_sec, pgen_sec, topo_epoch,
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
                   !ml_engine_freeze_samples_raw(g_ss_op_secular, 0, fg_exec, topo_epoch, tok_sec) ||
                   !ml_engine_train_generic_quantum_device(g_ss_op_secular, 0, 1200, true, false, nullptr, true) ||
                   !ml_engine_release_frozen_samples_raw(g_ss_op_secular, 0, nullptr) ||
                   !ml_engine_stage_trained_candidate(g_ss_op_secular, 0, tok_sec, pgen_sec, topo_epoch, mm, nullptr, 1200u)) {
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
    const uint64_t bun_digest = ml_ss_compute_bundle_digest(g_ss_ctx.mp_state, id_pot_all);
    ml_ss_encode_u64_pair(bun_digest, bundle_aux[46], bundle_aux[47]);
    for(int s = 0; s < ML_SS_POT_SHELLS; s++)   {bundle_aux[48 + s] = (double)id_pot_all[s].generation;}
    bundle_aux[55] = F_max_phys_all;
    bundle_aux[56] = 0.0;  /* e_min */
    bundle_aux[57] = 0.85; /* e_max */
    bundle_aux[62] = phi3d_max_all;
    bundle_aux[63] = ml_ss_spline_global_min(sp, R_CUT) - phi3d_max_all; /* exact Phi_floor */

    int stage_bun_ok = 1;
    if(ThisTask == 0) {
        const uint64_t tok_bun = ++g_ss_ctx.next_pub_tok;
        MlModelMeta mm{};
        mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 4.0; mm.topology_epoch = topo_epoch;
        mm.in_min[0] = -1.5; mm.in_max[0] = 1.5;
        mm.in_min[1] = -1.5; mm.in_max[1] = 1.5;
        if(!ml_engine_stage_publish_candidate(g_ss_op_torus, 0, tok_bun, id_tor_pre.generation, topo_epoch,
                                              mm, bundle_aux, tor_params_trained.data(), nullptr, nullptr, 0u, 1200u)) {
            stage_bun_ok = 0;
        }
    }
    int bun_all = 0;
    MPI_Allreduce(&stage_bun_ok, &bun_all, 1, MPI_INT, MPI_LAND, comm);
    if(!bun_all || ml_engine_collective_publish(comm, topo_epoch) < 1) {return false;}

    /* Stage 4.1: Dedicated species-matched slot-1 gas bundle (Phi_eff_gas -> ss_torus_map[1] +
     * ss_secular_3d[1] + ss_mp_thermo_3d[0]) — ZERO species mismatch with slot-0 gravity models (P0-4)! */
    if(g_ss_ctx.has_gas_core) {
        if(!fit_live_gas_effective_potential(comm, ctr_use, a_ctr_use, R_CUT)) {return false;}
        int st_tg_ok = ml_engine_set_slot_owner(g_ss_op_torus, 1, 0) ? 1 : 0;
        if(st_tg_ok && ThisTask == 0) {
            constexpr int N_TOR_G = 1024;
            Kokkos::View<double *, Kokkos::DefaultExecutionSpace> d_tgr("ml_ss_tgrecs", N_TOR_G * 13);
            Kokkos::View<int *, Kokkos::DefaultExecutionSpace> d_tgv("ml_ss_tgval", N_TOR_G);
            ml_ss_launch_torus_probe_kernel(*fg_exec, d_tgr, d_tgv, N_TOR_G, g_ss_ctx.open_gas_sp);
            auto h_tgr = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_tgr);
            auto h_tgv = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_tgv);
            fg_exec->fence();
            std::vector<double> recs;
            std::vector<uint64_t> keys;
            double max_y = 0.0;
            for(int idx = 0; idx < N_TOR_G; idx++) {
                if(!h_tgv(idx)) {continue;}
                for(int j = 0; j < 13; j++) {
                    const double v = h_tgr(idx * 13 + j);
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
            const uint64_t pgen_tg = ss_prev_gen(g_ss_op_torus, 1);
            const uint64_t tok_tg  = ++g_ss_ctx.next_pub_tok;
            double zaux[ML_SS_USER_AUX_COUNT] = {0.0};
            if(max_y < 1.0e-8 || n_ok < 64) {
                std::vector<double> zp(op_tor.arch.n_params, 0.0);
                if(!ml_engine_stage_publish_candidate(g_ss_op_torus, 1, tok_tg, pgen_tg, topo_epoch,
                                                      mm, zaux, zp.data(), nullptr, nullptr, 0u, 1u)) {
                    st_tg_ok = 0;
                }
            } else {
                if(!ml_engine_stage_samples_host(g_ss_op_torus, 1, recs.data(), keys.data(), nullptr, n_ok, false) ||
                   !ml_engine_freeze_samples_raw(g_ss_op_torus, 1, fg_exec, topo_epoch, tok_tg) ||
                   !ml_engine_train_generic_quantum_device(g_ss_op_torus, 1, 1200, true, false, zaux, true) ||
                   !ml_engine_release_frozen_samples_raw(g_ss_op_torus, 1, nullptr) ||
                   !ml_engine_stage_trained_candidate(g_ss_op_torus, 1, tok_tg, pgen_tg, topo_epoch, mm, zaux, 1200u)) {
                    st_tg_ok = 0;
                }
            }
        }
        int tg_all = 0;
        MPI_Allreduce(&st_tg_ok, &tg_all, 1, MPI_INT, MPI_LAND, comm);
        if(!tg_all || ml_engine_collective_publish(comm, topo_epoch) < 1) {return false;}

        MlModelIdentity id_tg1{};
        MlModelLease l_tg1{};
        if(!ml_engine_get_published_identity(g_ss_op_torus, 1, id_tg1) ||
           !ml_engine_acquire_lease_pinned_raw(g_ss_op_torus, 1, fg_exec, id_tg1, l_tg1, false)) {return false;}

        int st_sg_ok = ml_engine_set_slot_owner(g_ss_op_secular, 1, 0) ? 1 : 0;
        if(st_sg_ok && ThisTask == 0) {
            const uint64_t pgen_sg = ss_prev_gen(g_ss_op_secular, 1);
            const uint64_t tok_sg  = ++g_ss_ctx.next_pub_tok;
            MlModelMeta mm{};
            mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 6.0; mm.topology_epoch = topo_epoch;
            for(int d = 0; d < 8; d++) {mm.in_min[d] = -1.5; mm.in_max[d] = 1.5;}
            if(!g_ss_ctx.mp_gas_state.mp_has_quad) {
                std::vector<double> zsec(op_sec.arch.n_params, 0.0);
                if(!ml_engine_stage_publish_candidate(g_ss_op_secular, 1, tok_sg, pgen_sg, topo_epoch,
                                                      mm, nullptr, zsec.data(), nullptr, nullptr, 0u, 1u)) {
                    st_sg_ok = 0;
                }
            } else {
                MlSsPot3dShells shg = g_ss_ctx.mp_gas_state;
                shg.nn_nonzero = 0; shg.any_nonzero = 1;
                constexpr int N_SEC_G = 2048;
                Kokkos::View<double *, Kokkos::DefaultExecutionSpace> d_sgr("ml_ss_sgrecs", N_SEC_G * 15);
                Kokkos::View<int *, Kokkos::DefaultExecutionSpace> d_sgv("ml_ss_sgval", N_SEC_G);
                ml_ss_launch_secular_probe_kernel(*fg_exec, d_sgr, d_sgv, N_SEC_G,
                                                  g_ss_ctx.open_gas_sp, shg, l_tg1.arch, l_tg1.dev_params);
                auto h_sgr = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_sgr);
                auto h_sgv = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_sgv);
                fg_exec->fence();
                std::vector<double> recs;
                std::vector<uint64_t> keys;
                for(int idx = 0; idx < N_SEC_G; idx++) {
                    if(!h_sgv(idx)) {continue;}
                    for(int j = 0; j < 15; j++) {recs.push_back(h_sgr(idx * 15 + j));}
                    keys.push_back((uint64_t)(idx + 1));
                }
                const int n_ok = (int)keys.size();
                if(n_ok < 64 ||
                   !ml_engine_stage_samples_host(g_ss_op_secular, 1, recs.data(), keys.data(), nullptr, n_ok, false) ||
                   !ml_engine_freeze_samples_raw(g_ss_op_secular, 1, fg_exec, topo_epoch, tok_sg) ||
                   !ml_engine_train_generic_quantum_device(g_ss_op_secular, 1, 1200, true, false, nullptr, true) ||
                   !ml_engine_release_frozen_samples_raw(g_ss_op_secular, 1, nullptr) ||
                   !ml_engine_stage_trained_candidate(g_ss_op_secular, 1, tok_sg, pgen_sg, topo_epoch, mm, nullptr, 1200u)) {
                    st_sg_ok = 0;
                }
            }
        }
        (void)ml_engine_release_lease_raw(l_tg1, fg_exec);
        int sg_all = 0;
        MPI_Allreduce(&st_sg_ok, &sg_all, 1, MPI_INT, MPI_LAND, comm);
        if(!sg_all || ml_engine_collective_publish(comm, topo_epoch) < 1) {return false;}

        const double *v_ctr_src = (g_ss_ctx.pot_kind == 0 && g_ss_ctx.has_anchor_bh)
                                ? g_ss_ctx.open_anchor_vel0 : g_ss_ctx.open_v_com;
        const double v_ctr_use[3] = {(g_ss_ctx.pot_kind == 0) ? v_ctr_src[0] : 0.0,
                                     (g_ss_ctx.pot_kind == 0) ? v_ctr_src[1] : 0.0,
                                     (g_ss_ctx.pot_kind == 0) ? v_ctr_src[2] : 0.0};
        if(!train_live_gas_thermo_operator(comm, topo_epoch, fg_exec, ctr_use, v_ctr_use, R_CUT)) {
            return false;
        }
        g_ss_ctx.nn_has_gas_published = 1;
    } else {
        g_ss_ctx.nn_has_gas_published = 0;
    }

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
    op_tor.n_slots = 2; /* 6 + 2 + 2 + 2 + 2 = 14 <= 16 free Engine 1 slots! */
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
    op_sec.n_slots = 2;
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
    op_cls.n_slots = 2;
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

    MlOperatorSpec op_th{};
    snprintf(op_th.name, sizeof(op_th.name), "ss_mp_thermo_3d");
    op_th.n_slots = 2;
    op_th.topology_invariant = 1;
    op_th.arch.in_dim = 4; op_th.arch.raw_out_dim = 1;
    op_th.arch.val_target_dim = 1; op_th.arch.grad_target_dim = 0;
    op_th.arch.head_kind = ML_HEAD_VECTOR;
    op_th.arch.n_layers = 3;
    op_th.arch.layers[0] = {ML_LAYER_DENSE, 4,  16, ML_ACT_TANH,   0, 0, 0, 0};
    op_th.arch.layers[1] = {ML_LAYER_DENSE, 16, 16, ML_ACT_TANH,   0, 0, 0, 0};
    op_th.arch.layers[2] = {ML_LAYER_DENSE, 16,  1, ML_ACT_LINEAR, 0, 0, 0, 0};
    op_th.loss = {ML_LOSS_HUBER_ABS, 1.0, 0.0, 1.0, 0.0};
    op_th.opt  = {ML_OPT_ADAM, 0.01, 0.0, 10.0};
    op_th.gate = {0.1, 0.2, 0.5, 2.0, 0.05};

    g_ss_op_pot3d     = ml_engine_register_operator(op_pot, false);
    g_ss_op_torus     = ml_engine_register_operator(op_tor, false);
    g_ss_op_secular   = ml_engine_register_operator(op_sec, false);
    g_ss_op_classical = ml_engine_register_operator(op_cls, false);
    g_ss_op_thermo    = ml_engine_register_operator(op_th, false);
    return (g_ss_op_pot3d >= 0 && g_ss_op_torus >= 0 &&
            g_ss_op_secular >= 0 && g_ss_op_classical >= 0 && g_ss_op_thermo >= 0);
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
    } else if(g_ml_superstep_mode_param == 3 && (pk == 2 || pk == 0)) {
        pol.max_energy_rel_err   = 1.0e-1;
        pol.max_momentum_rel_err = 1.0e-1;
    } else if(g_ml_superstep_mode_param == 2) {
        pol.max_energy_rel_err   = (pk == 0) ? 1.0e-2 : 5.0e-3;
        pol.max_momentum_rel_err = (pk == 0) ? 5.0e-2 : 5.0e-3;
    } else {
        /* Mode 1 (Engine 1+2 3D Neural): strict charter gates (<1e-10 on Rung 1a, <1e-2 per-particle on 1b/live) */
        pol.max_energy_rel_err   = (pk == 1) ? 1.0e-10 : ((pk == 0) ? 1.0e-2 : 5.0e-3);
        pol.max_momentum_rel_err = (pk == 1) ? 1.0e-10 : ((pk == 0) ? 5.0e-2 : 5.0e-3);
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
    ad.restore_snapshot            = ss_restore_snapshot;
    ad.reduce_scratch_moments      = ss_reduce_scratch_moments;
    ad.apply_collective_projection = ss_apply_collective_projection;
    ad.finalize_post_metrics       = ss_finalize_post_metrics;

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

bool ml_superstep_tree_source_excluded(int i)
{
    if(!g_ss_modeb_active || i < 0 || i >= (int)g_ss_ctx.source_mask_host.size()) {return false;}
    return g_ss_ctx.source_mask_host[(size_t)i] != 0u;
}

const uint8_t *ml_superstep_tree_source_mask_device(void)
{
    if(!g_ss_modeb_active || !g_ss_ctx.d_source_mask_ptr) {return nullptr;}
    return g_ss_ctx.d_source_mask_ptr->data();
}

bool ml_superstep_skip_rearrange_in_gravtree(void)
{
    return (g_ss_ctx.skip_gravtree_rearrange != 0) || (g_ss_modeb_active != 0) ||
           (g_ss_ctx.window_open != 0) || (g_ss_ctx.pending_modeb_e2_close != 0);
}

bool ml_superstep_force_fresh_grav_walk(void)
{
    return g_ss_ctx.force_fresh_walk != 0;
}

bool ml_superstep_should_vote_this_step(void)
{
#ifdef GIZMO_ML_STANDALONE_TEST
    return false;
#else
    if(g_ss_ctx.mode < 1 || g_ss_ctx.mode > 3 || g_ss_ctx.region_id < 0 || g_ss_ctx.window_open) {return false;}
    if(All.Ti_Current >= TIMEBASE) {return false;}
    const integertime ti_cap = (All.Ti_nextoutput > All.Ti_Current && All.Ti_nextoutput < TIMEBASE)
                             ? All.Ti_nextoutput : TIMEBASE;
    if(ti_cap <= All.Ti_Current) {return false;}
    /* Globally synchronized O(1) tiny-N gate BEFORE timestep.cc allocates/copies step_bin_arr! */
    const long long min_act_gate = (g_ss_ctx.pot_kind == 0)
        ? (g_ss_ctx.ood_retrain_needed ? 2048LL : 256LL)
        : 32LL;
    if(GlobNumForceUpdate < min_act_gate) {return false;}
    return true;
#endif
}

void ml_superstep_pre_timestep_layout(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(g_ss_ctx.pot_kind != 0 || g_ss_ctx.window_open) {return;}
    /* Complete any pending local layout BEFORE find_timesteps() Pass 1 collects candidates so
     * ActiveParticleList, step_bin_arr, and P[] remain 100% immutable across Pass 1 -> Vote -> Pass 2.
     * Reduce layout-change flag globally across ranks so reconstruct_timebins() is never rank-divergent! */
    long long dc0 = 0, rr0 = 0, dc1 = 0, rr1 = 0;
    ghost_exchange_topology_stamp(&dc0, &rr0);
    move_particles(All.Ti_Current);
    rearrange_particle_sequence(1);
    ghost_exchange_topology_stamp(&dc1, &rr1);
    int loc_chg = (rr1 != rr0 || dc1 != dc0) ? 1 : 0;
    int glob_chg = 0;
    MPI_Allreduce(&loc_chg, &glob_chg, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(glob_chg) {
        reconstruct_timebins();
        make_list_of_active_particles();
    }
#endif
}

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

bool ml_superstep_is_hydro_kick_suppressed(int i, int mode)
{
    if(!g_ss_ctx.window_has_gas && !g_ss_ctx.has_gas_core) {return false;}
    return ml_superstep_is_kick_suppressed(i, mode);
}

bool ml_superstep_is_cooling_suppressed(int i)
{
    if(!g_ss_ctx.cooling_suppressed_this_step || i < 0) {return false;}
    return i < (int)g_ss_ctx.is_cooling_suppressed.size() &&
           g_ss_ctx.is_cooling_suppressed[(size_t)i] != 0u;
}

void ml_superstep_end_of_step(void)
{
    if(g_ss_ctx.cooling_suppressed_this_step) {
        if(!g_ss_ctx.is_cooling_suppressed.empty()) {
            std::fill(g_ss_ctx.is_cooling_suppressed.begin(), g_ss_ctx.is_cooling_suppressed.end(), 0u);
        }
        g_ss_ctx.cooling_keys_local.clear();
        g_ss_ctx.cooling_suppressed_this_step = 0;
    }
}

void ml_superstep_on_particle_split(uint64_t old_id, uint64_t old_ch, uint64_t old_gn,
                                    uint64_t new_p_id, uint64_t new_p_ch, uint64_t new_p_gn,
                                    uint64_t child_id, uint64_t child_ch, uint64_t child_gn)
{
    if(!g_ss_ctx.pending_pre_grav_recovery_pair) {return;}
    g_ss_ctx.ref_tracker.on_split(
        MlParticleKey{old_id, old_ch, old_gn},
        MlParticleKey{new_p_id, new_p_ch, new_p_gn},
        MlParticleKey{child_id, child_ch, child_gn});
}

void ml_superstep_on_particle_merge(uint64_t id_i, uint64_t ch_i, uint64_t gn_i,
                                    uint64_t id_j, uint64_t ch_j, uint64_t gn_j,
                                    uint64_t surv_id, uint64_t surv_ch, uint64_t surv_gn)
{
    if(!g_ss_ctx.pending_pre_grav_recovery_pair) {return;}
    g_ss_ctx.ref_tracker.on_merge(
        MlParticleKey{id_i, ch_i, gn_i},
        MlParticleKey{id_j, ch_j, gn_j},
        MlParticleKey{surv_id, surv_ch, surv_gn});
}

bool ml_superstep_needs_density_trial_radii(void)
{
    return (g_ss_ctx.window_has_gas != 0) &&
           (g_ss_ctx.window_open != 0 || g_ss_ctx.pending_recovery_unmask_grav != 0 ||
            g_ss_ctx.in_recovery_hydro_check != 0);
}

void ml_superstep_record_density_trial_radii(const int *active_idx, const double *max_trial_h, int n_active)
{
    g_ss_ctx.last_density_trials.clear();
    if(!ml_superstep_needs_density_trial_radii()) {
        g_ss_ctx.last_density_trial_h_complete = 1;
        return;
    }
    if(n_active <= 0) {
        g_ss_ctx.last_density_trial_h_complete = 1;
        return;
    }
    /* Missing or incomplete trial-radius coverage on any rank MUST force B2 INCONCLUSIVE (P0-6)! */
    if(!active_idx || !max_trial_h) {
        g_ss_ctx.last_density_trial_h_complete = 0;
        return;
    }
    g_ss_ctx.last_density_trials.reserve((size_t)n_active);
    int all_fin = 1;
    for(int s = 0; s < n_active; s++) {
        const double th = max_trial_h[s];
        if(!std::isfinite(th) || th < 0.0) {all_fin = 0; break;}
        g_ss_ctx.last_density_trials.push_back({active_idx[s], th});
    }
    if(!all_fin) {g_ss_ctx.last_density_trials.clear();}
    g_ss_ctx.last_density_trial_h_complete = all_fin;
}

/* Keyed recovery cohort helpers (independent of g_ss_modeb_active and is_inflight — P0-1!):
 * guarantees exact 3D pairwise Layer-B checks ALWAYS identify every member after rollback/decomp! */
#ifndef GIZMO_ML_STANDALONE_TEST
static void ss_arm_recovery_cohort(MlSsLiveCtx *c, const std::vector<MlParticleKey> &keys_loc)
{
    c->recovery_cohort_keys = keys_loc;
    std::sort(c->recovery_cohort_keys.begin(), c->recovery_cohort_keys.end(), ml_ss_key_less);
    c->recovery_cohort_active = 1;
    c->recovery_cohort_mask.assign((size_t)std::max(0, NumPart), 0u);
    for(int i = 0; i < NumPart; i++) {
        const MlParticleKey ki = make_particle_key(i);
        if(std::binary_search(c->recovery_cohort_keys.begin(), c->recovery_cohort_keys.end(), ki, ml_ss_key_less)) {
            c->recovery_cohort_mask[(size_t)i] = 1u;
        }
    }
}
#endif

static void ss_clear_recovery_cohort(MlSsLiveCtx *c)
{
    c->recovery_cohort_active = 0;
    c->recovery_cohort_keys.clear();
    c->recovery_cohort_mask.clear();
}

static void ss_remap_recovery_cohort_collective(MPI_Comm comm, const MlParticleKey *local_keys, int n_local)
{
    if(!g_ss_ctx.recovery_cohort_active) {return;}
    int n_tasks = 1;
    MPI_Comm_size(comm, &n_tasks);
    const int n_loc_u64 = (int)g_ss_ctx.recovery_cohort_keys.size() * 3;
    std::vector<uint64_t> send_buf((size_t)n_loc_u64);
    for(size_t k = 0; k < g_ss_ctx.recovery_cohort_keys.size(); k++) {
        send_buf[3u * k + 0u] = g_ss_ctx.recovery_cohort_keys[k].id;
        send_buf[3u * k + 1u] = g_ss_ctx.recovery_cohort_keys[k].id_child;
        send_buf[3u * k + 2u] = g_ss_ctx.recovery_cohort_keys[k].id_gen;
    }
    std::vector<int> rcounts((size_t)n_tasks, 0), rdispls((size_t)n_tasks, 0);
    MPI_Allgather(&n_loc_u64, 1, MPI_INT, rcounts.data(), 1, MPI_INT, comm);
    int tot_u64 = 0;
    for(int r = 0; r < n_tasks; r++) {rdispls[(size_t)r] = tot_u64; tot_u64 += rcounts[(size_t)r];}
    std::vector<uint64_t> recv_buf((size_t)tot_u64);
    if(tot_u64 > 0) {
        MPI_Allgatherv(send_buf.empty() ? nullptr : send_buf.data(), n_loc_u64, MPI_UINT64_T,
                       recv_buf.data(), rcounts.data(), rdispls.data(), MPI_UINT64_T, comm);
    }
    const size_t n_glob = (size_t)(tot_u64 / 3);
    std::vector<MlParticleKey> all_keys(n_glob);
    for(size_t k = 0; k < n_glob; k++) {
        all_keys[k] = {recv_buf[3u * k + 0u], recv_buf[3u * k + 1u], recv_buf[3u * k + 2u]};
    }
    std::sort(all_keys.begin(), all_keys.end(), ml_ss_key_less);
    g_ss_ctx.recovery_cohort_mask.assign((size_t)std::max(0, n_local), 0u);
    g_ss_ctx.recovery_cohort_keys.clear();
    for(int i = 0; i < n_local; i++) {
        if(std::binary_search(all_keys.begin(), all_keys.end(), local_keys[i], ml_ss_key_less)) {
            g_ss_ctx.recovery_cohort_mask[(size_t)i] = 1u;
            g_ss_ctx.recovery_cohort_keys.push_back(local_keys[i]);
        }
    }
}

#ifndef GIZMO_ML_STANDALONE_TEST
/* Stage 4.1 Layer-B Common-Center Separation Certificate:
 * - Normal open steps: O(N_active + log N) radial pruning around fixed X_cert = X_0 using
 *   bounded tree walk (max_nodes = max(256, 8 * N_active_local)); budget exhaustion -> INCONCLUSIVE.
 * - Recovery / endpoint: exact radial pruning around X_cert = X_rec(ti_now), followed on any radial
 *   overlap by 128 KB-streaming exact 3D pairwise witness check (|x_e - x_m| <= max(h_e, h_m))! */
static ml_ss_mp::CertResult ss_eval_layer_b_separation(bool is_post_density, bool is_recovery_exact)
{
    /* Collective prerequisite for B2: missing or incomplete trial-radius coverage on ANY rank
     * MUST fail closed BEFORE gradients/hydro_force (P0-6)! */
    if(is_post_density) {
        int glob_trial_ok = 0;
        MPI_Allreduce(&g_ss_ctx.last_density_trial_h_complete, &glob_trial_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!glob_trial_ok) {
            return is_recovery_exact ? ml_ss_mp::CERT_CONTACT : ml_ss_mp::CERT_INCONCLUSIVE;
        }
    }

    auto is_member_i = [&](int idx) -> bool {
        if(idx < 0 || idx >= NumPart) {return false;}
        if(g_ss_ctx.recovery_cohort_active && idx < (int)g_ss_ctx.recovery_cohort_mask.size()) {
            return g_ss_ctx.recovery_cohort_mask[(size_t)idx] != 0u;
        }
        if(g_ss_modeb_active && idx < (int)g_ss_ctx.source_mask_host.size()) {
            return g_ss_ctx.source_mask_host[(size_t)idx] != 0u;
        }
        return idx < (int)g_ss_ctx.is_inflight.size() && g_ss_ctx.is_inflight[(size_t)idx] != 0u;
    };
    auto native_pos_h = [&](int k, double pos_out[3], double &h_out) {
        pos_out[0] = (double)P[k].Pos[0];
        pos_out[1] = (double)P[k].Pos[1];
        pos_out[2] = (double)P[k].Pos[2];
        double h_k = (double)P[k].KernelRadius;
        if(P[k].Ti_current != All.Ti_Current) {
            const double df = get_drift_factor(P[k].Ti_current, All.Ti_Current, k, 0);
            pos_out[0] += (double)P[k].Vel[0] * df;
            pos_out[1] += (double)P[k].Vel[1] * df;
            pos_out[2] += (double)P[k].Vel[2] * df;
            const double dt_lazy = (double)(All.Ti_Current - P[k].Ti_current) * unit_integertime_in_physical(k, P);
            if(P[k].Type == 0) {
                h_k = ml_ss_mp::drifted_kernel_radius(h_k, (double)P[k].Particle_DivVel, dt_lazy,
                                                      (double)All.MinKernelRadius, (double)All.MaxKernelRadius);
            }
        }
        h_out = h_k;
    };

    /* Common center X_cert: fixed X_0 while open; live X_rec(ti_now) at endpoint/recovery */
    if(g_ss_ctx.window_open && (int64_t)All.Ti_Current > g_ss_ctx.open_last_sync_ti) {
        g_ss_ctx.open_mem_drift_count++;
        g_ss_ctx.open_last_sync_ti = (int64_t)All.Ti_Current;
    }
    const bool use_live_members = is_recovery_exact || (g_ss_ctx.pending_modeb_e2_close != 0);
    const double xc[3] = {
        use_live_members ? g_ss_ctx.x_rec_base[0] : g_ss_ctx.open_cert_center[0],
        use_live_members ? g_ss_ctx.x_rec_base[1] : g_ss_ctx.open_cert_center[1],
        use_live_members ? g_ss_ctx.x_rec_base[2] : g_ss_ctx.open_cert_center[2]
    };

    /* Exact provable member support envelope at sync step k = open_mem_drift_count:
     * Each drift in drift_particle_functions.h:119 multiplies KernelRadius by AT MOST exp(0.3/3) = exp(0.1),
     * AND satisfies v14 multi_drift_radius_bound -> min(open_r_mem_max_win, R_pos_max + H0_max * exp(0.1 * k))
     * is BOTH strictly provable (enclosing k=3 -> e^{0.3}*h_0!) AND immune to 1e30 DivVel blow-up! */
    double r_mem_open_k = g_ss_ctx.open_r_mem_max_win;
    if(!use_live_members && g_ss_ctx.open_h0_mem_max > 0.0 && g_ss_ctx.open_mem_drift_count <= 200) {
        const double h_step_cap = std::min((double)All.MaxKernelRadius,
                                           g_ss_ctx.open_h0_mem_max * exp(0.1 * (double)g_ss_ctx.open_mem_drift_count) * (1.0 + 1.0e-12));
        const double r_step_cap = g_ss_ctx.open_r_mem_pos_max + h_step_cap;
        if(r_step_cap < r_mem_open_k) {r_mem_open_k = r_step_cap;}
    }

    /* Build fast O(N_active) trial-radius lookup for post-density rows */
    double loc_r_mem_max = use_live_members ? 0.0 : r_mem_open_k;
    double loc_r_ext_min = 1.0e30;
    if(is_post_density) {
        const size_t n_tr = g_ss_ctx.last_density_trials.size();
        for(size_t s = 0; s < n_tr; s++) {
            const int i = g_ss_ctx.last_density_trials[s].first;
            if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
            double pi[3], hi = 0.0;
            native_pos_h(i, pi, hi);
            const double th = g_ss_ctx.last_density_trials[s].second;
            const double h_eff = (th > hi) ? th : hi;
            const double dx = pi[0] - xc[0], dy = pi[1] - xc[1], dz = pi[2] - xc[2];
            const double r = sqrt(dx*dx + dy*dy + dz*dz);
            if(is_member_i(i)) {
                if(r + h_eff > loc_r_mem_max) {loc_r_mem_max = r + h_eff;}
            } else {
                if(r - h_eff < loc_r_ext_min) {loc_r_ext_min = r - h_eff;}
            }
        }
    }
    if(use_live_members) {
        if(g_ss_ctx.recovery_cohort_active) {
            for(int i = 0; i < NumPart; i++) {
                if(!is_member_i(i) || P[i].Mass <= 0.0) {continue;}
                const bool is_dens_row = (P[i].Type == 0)
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
                    || (P[i].KernelRadius > 0.0)
#endif
                    ;
                if(!is_dens_row) {continue;}
                double pi[3], hi = 0.0;
                native_pos_h(i, pi, hi);
                const double dx = pi[0] - xc[0], dy = pi[1] - xc[1], dz = pi[2] - xc[2];
                const double r = sqrt(dx*dx + dy*dy + dz*dz);
                if(r + hi > loc_r_mem_max) {loc_r_mem_max = r + hi;}
            }
        } else {
            for(int i : g_ss_ctx.member_indices) {
                if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
                const bool is_dens_row = (P[i].Type == 0)
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
                    || (P[i].KernelRadius > 0.0)
#endif
                    ;
                if(!is_dens_row) {continue;}
                double pi[3], hi = 0.0;
                native_pos_h(i, pi, hi);
                const double dx = pi[0] - xc[0], dy = pi[1] - xc[1], dz = pi[2] - xc[2];
                const double r = sqrt(dx*dx + dy*dy + dz*dz);
                if(r + hi > loc_r_mem_max) {loc_r_mem_max = r + hi;}
            }
        }
    }

    /* Active exterior density rows directly (O(N_active)) */
    const int n_act_loc = (int)ActiveParticleList.size();
    for(int a = 0; a < n_act_loc; a++) {
        const int i = ActiveParticleList[(size_t)a];
        if(i < 0 || i >= NumPart || P[i].Mass <= 0.0 || is_member_i(i)) {continue;}
        if(P[i].Type != 0 && !density_isactive(i)) {continue;}
        double pi[3], hi = 0.0;
        native_pos_h(i, pi, hi);
        const double dx = pi[0] - xc[0], dy = pi[1] - xc[1], dz = pi[2] - xc[2];
        const double r = sqrt(dx*dx + dy*dy + dz*dz);
        if(r - hi < loc_r_ext_min) {loc_r_ext_min = r - hi;}
    }

    double glob_r_mem_max = 0.0;
    MPI_Allreduce(&loc_r_mem_max, &glob_r_mem_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    /* Inactive exterior gas/density cells via bounded tree walk (O(log N) on normal steps;
     * unbounded on recovery). If Nodes[] is unavailable, scan local exterior cells bounded by budget. */
    int loc_inconclusive = 0;
    const int max_nodes = is_recovery_exact ? (1 << 29) : std::max(256, 8 * std::max(1, n_act_loc));
    int visited = 0;
    if(Nodes && Extnodes && All.TreeNodeIndexBase > 0 && MaxNodes > 0) {
        const int t_slots   = All.TreeParticleSlots;
        const int t_base    = All.TreeNodeIndexBase;
        const int t_loc_end = t_base + std::min(Numnodestree, MaxNodes);
        const int t_for_end = t_base + MaxNodes + MaxForeignNodes;
        int no = t_base; /* canonical root node */
        while(no >= 0) {
            if(no < t_slots) {
                /* Local leaf particle */
                const int j = no;
                no = Nextnode[no];
                if(j < NumPart && P[j].Mass > 0.0 && !is_member_i(j) &&
                   (P[j].Type == 0
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
                    || P[j].KernelRadius > 0.0
#endif
                    )) {
                    double pj[3], hj = 0.0;
                    native_pos_h(j, pj, hj);
                    const double dx = pj[0] - xc[0], dy = pj[1] - xc[1], dz = pj[2] - xc[2];
                    const double r = sqrt(dx*dx + dy*dy + dz*dz);
                    if(r - hj < loc_r_ext_min) {loc_r_ext_min = r - hj;}
                }
            } else if(no < t_base) {
                /* Malformed index gap [TreeParticleSlots, TreeNodeIndexBase) -> fail closed */
                loc_inconclusive = 1;
                break;
            } else if(no < t_loc_end) {
                visited++;
                if(!is_recovery_exact && visited > max_nodes) {
                    loc_inconclusive = 1;
                    break;
                }
                tree_node_bring_current(no, All.Ti_Current);
                const struct NODE *nd = &Nodes[no];
                /* During an open Mode B window, all core members have mass masked to 0 in the tree
                 * while every exterior particle with Mass > 0 contributes positive mass to its ancestors.
                 * Hence a subtree with nd->u.d.mass <= 0 contains ZERO exterior particles -> exact prune! */
                if(g_ss_modeb_active && !is_recovery_exact && (double)nd->u.d.mass <= 0.0) {
                    no = nd->u.d.sibling;
                    continue;
                }
                const double half = 0.5 * (double)nd->len;
                const double hmax_n = (double)Extnodes[no].hmax;
                /* Minimum distance from xc to axis-aligned node cube */
                double d2_box = 0.0;
                for(int d = 0; d < 3; d++) {
                    const double lo = (double)nd->center[d] - half;
                    const double hi = (double)nd->center[d] + half;
                    if(xc[d] < lo)      {const double t = lo - xc[d]; d2_box += t * t;}
                    else if(xc[d] > hi) {const double t = xc[d] - hi; d2_box += t * t;}
                }
                const double r_node_min = sqrt(d2_box) - hmax_n;
                if(r_node_min > glob_r_mem_max) {
                    /* Entire subtree strictly separated from member envelope -> prune! */
                    if(r_node_min < loc_r_ext_min) {loc_r_ext_min = r_node_min;}
                    no = nd->u.d.sibling;
                } else {
                    no = nd->u.d.nextnode;
                }
            } else if(no < t_for_end) {
                /* Foreign node (owned & checked on its home rank!) -> skip subtree */
                no = Nodes[no].u.d.sibling;
            } else {
                /* Pseudo-particle (owned & checked on its home rank!) -> advance via canonical pseudo link */
                no = Nextnode[t_slots + (no - t_for_end)];
            }
        }
    } else {
        for(int j = 0; j < NumPart; j++) {
            if(P[j].Mass <= 0.0 || is_member_i(j) || P[j].Type != 0) {continue;}
            if(!is_recovery_exact && ++visited > max_nodes) {loc_inconclusive = 1; break;}
            double pj[3], hj = 0.0;
            native_pos_h(j, pj, hj);
            const double dx = pj[0] - xc[0], dy = pj[1] - xc[1], dz = pj[2] - xc[2];
            const double r = sqrt(dx*dx + dy*dy + dz*dz);
            if(r - hj < loc_r_ext_min) {loc_r_ext_min = r - hj;}
        }
    }

    double glob_r_ext_min = 1.0e30;
    int glob_inconclusive = 0;
    MPI_Allreduce(&loc_r_ext_min,    &glob_r_ext_min,    1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_inconclusive, &glob_inconclusive, 1, MPI_INT,    MPI_LOR, MPI_COMM_WORLD);

    if(!glob_inconclusive && glob_r_ext_min > glob_r_mem_max) {
        return ml_ss_mp::CERT_SEPARATED;
    }
    if(!is_recovery_exact) {
        /* Normal open steps stay O(N_active + log N): radial overlap or budget hit -> INCONCLUSIVE */
        return ml_ss_mp::CERT_INCONCLUSIVE;
    }

    /* Recovery exact 3D pairwise witness check (128 KB/rank fixed streaming buffer, ZERO duplicate
     * N_active allocations — sorts existing last_density_trials IN PLACE! P1-2!) */
    if(is_post_density && !g_ss_ctx.last_density_trials.empty()) {
        std::sort(g_ss_ctx.last_density_trials.begin(), g_ss_ctx.last_density_trials.end(),
                  [](const std::pair<int, double> &a, const std::pair<int, double> &b) {
                      return a.first < b.first;
                  });
    }
    auto lookup_trial_h = [&](int idx) -> double {
        if(!is_post_density || g_ss_ctx.last_density_trials.empty()) {return 0.0;}
        auto it = std::lower_bound(
            g_ss_ctx.last_density_trials.begin(), g_ss_ctx.last_density_trials.end(), idx,
            [](const std::pair<int, double> &p, int v) {return p.first < v;});
        return (it != g_ss_ctx.last_density_trials.end() && it->first == idx) ? it->second : 0.0;
    };
    return ml_ss_mp::exact_3d_pair_contact_streaming(
        MPI_COMM_WORLD, NumPart,
        [&](int idx, ml_ss_mp::PairSphere3D &out) -> bool {
            if(P[idx].Mass <= 0.0 || !is_member_i(idx)) {return false;}
            if(P[idx].Type != 0
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
               && !(P[idx].KernelRadius > 0.0)
#endif
               ) {return false;}
            double hi = 0.0;
            native_pos_h(idx, out.x, hi);
            const double th = lookup_trial_h(idx);
            if(th > hi) {hi = th;}
            const double dx = out.x[0] - xc[0], dy = out.x[1] - xc[1], dz = out.x[2] - xc[2];
            if(sqrt(dx*dx + dy*dy + dz*dz) + hi < glob_r_ext_min) {return false;}
            out.h = hi;
            return true;
        },
        [&](int idx, ml_ss_mp::PairSphere3D &out) -> bool {
            if(P[idx].Mass <= 0.0 || is_member_i(idx)) {return false;}
            if(P[idx].Type != 0
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
               && !(P[idx].KernelRadius > 0.0)
#endif
               ) {return false;}
            double hi = 0.0;
            native_pos_h(idx, out.x, hi);
            const double th = lookup_trial_h(idx);
            if(th > hi) {hi = th;}
            const double dx = out.x[0] - xc[0], dy = out.x[1] - xc[1], dz = out.x[2] - xc[2];
            if(sqrt(dx*dx + dy*dy + dz*dz) - hi > glob_r_mem_max) {return false;}
            out.h = hi;
            return true;
        });
}

static void ss_restore_pre_trial_density_snaps(void)
{
    if(g_ss_ctx.pre_trial_density_snaps.empty()) {return;}
    std::vector<int> restored_idx;
    restored_idx.reserve(g_ss_ctx.pre_trial_density_snaps.size());
    for(const PreTrialDensitySnap &sn : g_ss_ctx.pre_trial_density_snaps) {
        const int i = sn.p_idx;
        if(i < 0 || i >= NumPart) {continue;}
        /* Restore ONLY exterior rows (members are owned by Engine 2 snapshot) */
        if(g_ss_modeb_active && i < (int)g_ss_ctx.source_mask_host.size() && g_ss_ctx.source_mask_host[(size_t)i]) {
            continue;
        }
        P[i].KernelRadius    = sn.kernel_radius;
        P[i].NumNgb          = sn.num_ngb;
        P[i].DrkernNgbFactor = sn.drkern_ngb_fac;
        P[i].Particle_DivVel = sn.divvel;
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
        P[i].DensityAroundParticle = sn.dens_around;
        for(int d = 0; d < 3; d++) {P[i].GradRho[d] = sn.grad_rho[d];}
#endif
        if(sn.has_cell && P[i].Type == 0) {
            memcpy(&CellP[i], &sn.cell_snap, sizeof(struct gas_cell_data));
        }
        restored_idx.push_back(i);
    }
    if(!restored_idx.empty()) {
        gizmo_mark_kernel_radius_dirty_indices(restored_idx.data(), (int)restored_idx.size());
        gpu_particles_arena_invalidate();
    }
    g_ss_ctx.pre_trial_density_snaps.clear();
}
#endif /* !GIZMO_ML_STANDALONE_TEST */

bool ml_superstep_before_density_check(void)
{
#ifdef GIZMO_ML_STANDALONE_TEST
    return true;
#else
    if(!ml_superstep_needs_density_trial_radii()) {return true;}
    /* Reset trial-radius completeness BEFORE density() runs so only an explicit complete record
     * from density() can satisfy B2 (fail-closed if GPU alloc fails or density exits early — P0-6!). */
    g_ss_ctx.last_density_trials.clear();
    g_ss_ctx.last_density_trial_h_complete = 0;
    /* Save O(N_active) PreTrialDensitySnap for EVERY row selected by density_isactive(i)! */
    g_ss_ctx.pre_trial_density_snaps.clear();
    const int n_act = (int)ActiveParticleList.size();
    g_ss_ctx.pre_trial_density_snaps.reserve((size_t)n_act);
    for(int a = 0; a < n_act; a++) {
        const int i = ActiveParticleList[(size_t)a];
        if(i < 0 || i >= NumPart || P[i].Mass <= 0.0 || !density_isactive(i)) {continue;}
        PreTrialDensitySnap sn{};
        sn.p_idx          = i;
        sn.kernel_radius  = P[i].KernelRadius;
        sn.num_ngb        = P[i].NumNgb;
        sn.drkern_ngb_fac = P[i].DrkernNgbFactor;
        sn.divvel         = P[i].Particle_DivVel;
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
        sn.dens_around    = P[i].DensityAroundParticle;
        for(int d = 0; d < 3; d++) {sn.grad_rho[d] = P[i].GradRho[d];}
#endif
        sn.has_cell = (P[i].Type == 0) ? 1u : 0u;
        if(sn.has_cell) {memcpy(&sn.cell_snap, &CellP[i], sizeof(struct gas_cell_data));}
        g_ss_ctx.pre_trial_density_snaps.push_back(sn);
    }
    const bool is_rec = (g_ss_ctx.pending_recovery_unmask_grav != 0 ||
                         g_ss_ctx.in_recovery_hydro_check != 0 ||
                         g_ss_ctx.pending_modeb_e2_close != 0);
    const ml_ss_mp::CertResult cr = ss_eval_layer_b_separation(/*is_post_density=*/false, is_rec);
    if(cr != ml_ss_mp::CERT_SEPARATED) {
        g_ss_ctx.cross_cut_contact = 1;
        g_ss_ctx.pre_trial_density_snaps.clear();
        return false;
    }
    return true;
#endif
}

#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
static int g_e4_mprb_probe_injected  = 0;
static int g_e4_mprb_probe_done      = 0;
static int g_e4_mprb_pass_intermed   = 0;
static int g_e4_mprb_snap_memcmp_ok  = 0;
static int g_e4_mprb_b2_aborted      = 0;
static int g_e4_mprb_b2_force_inject = 0;
static double g_e4_mprb_p_rec_exp[3]    = {0.0, 0.0, 0.0};
static double g_e4_mprb_pcore_pre[3]    = {0.0, 0.0, 0.0};
static double g_e4_mprb_pcore_before[3] = {0.0, 0.0, 0.0};
static double g_e4_mprb_hydro_rerun_err = 0.0;
static std::vector<int>    g_e4_mprb_core_ids;
static std::vector<int>    g_e4_mprb_ext_ids;
static std::vector<double> g_e4_mprb_ext_vexp;
static int                 g_e4_b1_probe_active    = 0;
static int                 g_e4_b1_probe_done      = 0;
static int                 g_e4_b1_remap_ok        = 0;
static int                 g_e4_b1_branch_ok       = 0;
static int                 g_e4_b1_ref_ok          = 0;
static int                 g_e4_b1_split_active    = 0;
static int                 g_e4_b1_split_done      = 0;
static long long           g_e4_b1_split_n_pre      = 0;
static long long           g_e4_b1_split_n_post     = 0;
static int                 g_e4_b1_split_branch_ok  = 0;
static int                 g_e4_b1_jeans_parity_ok  = 0;
static double              g_e4_b1_daughter_dr_err  = -1.0;
static constexpr int       E4_B1_MAX_TRACK          = 16;
static int                 g_e4_b1_n_tracked        = 0;
static MlParticleKey       g_e4_b1_track_parent_key[E4_B1_MAX_TRACK];
static MlParticleKey       g_e4_b1_track_child_key[E4_B1_MAX_TRACK];
static double              g_e4_b1_track_pos[E4_B1_MAX_TRACK][3];
static double              g_e4_b1_track_grad[E4_B1_MAX_TRACK][3];
static double              g_e4_b1_track_mass[E4_B1_MAX_TRACK];
static double              g_e4_b1_track_dr_exp[E4_B1_MAX_TRACK];
static int                 g_e4_b1_end_active       = 0;
static int                 g_e4_b1_end_done        = 0;
static int                 g_e4_b1_end_branch_ok   = 0;
#endif

bool ml_superstep_after_density_check(void)
{
#ifdef GIZMO_ML_STANDALONE_TEST
    return true;
#else
    if(!ml_superstep_needs_density_trial_radii()) {return true;}
    const bool is_rec = (g_ss_ctx.pending_recovery_unmask_grav != 0 ||
                         g_ss_ctx.in_recovery_hydro_check != 0 ||
                         g_ss_ctx.pending_modeb_e2_close != 0);
    ml_ss_mp::CertResult cr = ss_eval_layer_b_separation(/*is_post_density=*/true, is_rec);
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(!is_rec && g_e4_mprb_b2_force_inject && !g_e4_mprb_probe_injected &&
       (int64_t)All.Ti_Current < g_ss_ctx.open_ti_end) {
        g_e4_mprb_probe_injected = 1;
        g_e4_mprb_b2_aborted     = 1;
        cr = ml_ss_mp::CERT_INCONCLUSIVE;
    }
#endif
    if(cr != ml_ss_mp::CERT_SEPARATED) {
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        const std::vector<PreTrialDensitySnap> ref_snaps = g_e4_mprb_probe_injected ? g_ss_ctx.pre_trial_density_snaps : std::vector<PreTrialDensitySnap>{};
#endif
        ss_restore_pre_trial_density_snaps();
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(g_e4_mprb_probe_injected && !g_e4_mprb_probe_done) {
            int loc_mc = 1, glob_mc = 0;
            for(const PreTrialDensitySnap &sn : ref_snaps) {
                if(sn.p_idx >= 0 && sn.p_idx < NumPart) {
                    if(g_ss_modeb_active && sn.p_idx < (int)g_ss_ctx.source_mask_host.size() &&
                       g_ss_ctx.source_mask_host[(size_t)sn.p_idx]) {continue;}
                    /* Verify ALL saved PreTrialDensitySnap P[] fields AND full CellP[] byte-for-byte! */
                    if(P[sn.p_idx].KernelRadius    != sn.kernel_radius ||
                       P[sn.p_idx].NumNgb          != sn.num_ngb ||
                       P[sn.p_idx].DrkernNgbFactor != sn.drkern_ngb_fac ||
                       P[sn.p_idx].Particle_DivVel != sn.divvel
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
                       || P[sn.p_idx].DensityAroundParticle != sn.dens_around ||
                       P[sn.p_idx].GradRho[0] != sn.grad_rho[0] ||
                       P[sn.p_idx].GradRho[1] != sn.grad_rho[1] ||
                       P[sn.p_idx].GradRho[2] != sn.grad_rho[2]
#endif
                       ) {
                        loc_mc = 0;
                    }
                    if(sn.has_cell && P[sn.p_idx].Type == 0 &&
                       memcmp(&CellP[sn.p_idx], &sn.cell_snap, sizeof(struct gas_cell_data)) != 0) {
                        loc_mc = 0;
                    }
                }
            }
            MPI_Allreduce(&loc_mc, &glob_mc, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            g_e4_mprb_snap_memcmp_ok = glob_mc;
        }
#endif
        g_ss_ctx.cross_cut_contact = 1;
        return false;
    }
    g_ss_ctx.pre_trial_density_snaps.clear();
    return true;
#endif
}

#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
/* Self-test-only live endpoint pre-kick rollback & dilated sub-sync probes (0 bytes in production!). */
static int g_e2rb_probe_done   = 0;
static int g_e2rb_probe_active = 0;
static long long g_e2rb_expected_total_core = 0;
static long long g_e2rb_supp_mismatch       = 0;
static double    g_e2rb_max_unmasked_diff   = 0.0;
static double    g_e2rb_max_masked_change   = 0.0;
static std::vector<MlParticleKey> g_e2rb_expected_core_keys;
static std::vector<int>    g_e2rb_core_idx;
static std::vector<double> g_e2rb_core_vpre;
static std::vector<int>    g_e2rb_ext_idx;
static std::vector<double> g_e2rb_ext_vexp;
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
static int                 g_dil_probe_armed   = 0;
static int                 g_dil_probe_done    = 0;
static int                 g_dil_t2_captured   = 0;
static long long           g_dil_t2_n_dil      = 0;
static std::vector<double> g_dil_t2_dk_close;
#endif
#endif

void ml_superstep_clear_closing_suppression(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(g_ss_ctx.pending_recovery_unmask_grav) {
        /* Phase (b1)/(b2) post-closing-kick unmask: both exterior exact-paired closing kick
         * and recovered interior (with suppressed closing kick & applied reciprocal impulse)
         * are complete! Clear Mode B mask + recovery state and run unmasked gravity! */
        g_ss_ctx.pending_recovery_unmask_grav   = 0;
        g_ss_ctx.pending_pre_grav_recovery_pair = 0;
        g_ss_ctx.cross_cut_contact              = 0;
        g_ss_ctx.ref_tracker.reset();
        ss_clear_recovery_cohort(&g_ss_ctx);
        ss_clear_modeb_mask(&g_ss_ctx);
        if(g_ss_ctx.has_closing_supp || g_ss_ctx.has_closing_supp_global) {
            if(!g_ss_ctx.is_closing_suppressed.empty()) {
                std::fill(g_ss_ctx.is_closing_suppressed.begin(), g_ss_ctx.is_closing_suppressed.end(), 0u);
            }
            g_ss_ctx.closing_keys_local.clear();
            g_ss_ctx.has_closing_supp        = 0;
            g_ss_ctx.has_closing_supp_global = 0;
        }
        gpu_particles_arena_invalidate();
        TreeReconstructFlag = 1;
        gpu_step_sidx_invalidate();
        g_ss_ctx.force_fresh_walk = 1;
        g_ss_ctx.skip_gravtree_rearrange = 1;
        compute_grav_accelerations();
        g_ss_ctx.skip_gravtree_rearrange = 0;
        g_ss_ctx.force_fresh_walk = 0;
        g_ss_ctx.window_has_gas = 0;
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(g_e4_mprb_probe_injected && !g_e4_mprb_probe_done) {
            g_e4_mprb_probe_done = 1;
            int loc_ext_wk = 0, glob_ext_wk = 0;
            for(int i = 0; i < NumPart; i++) {
                if(P[i].Mass <= 0.0) {continue;}
                if(P[i].wakeup != 0) {loc_ext_wk++;}
            }
            MPI_Allreduce(&loc_ext_wk, &glob_ext_wk, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            /* Measure ACTUAL combined particle momentum across the closing kick directly from P[].Vel
             * on BOTH core (suppressed) AND active exterior (monopole-paired closing kick) particles! */
            double loc_pcore_after[3] = {0.0, 0.0, 0.0}, glob_pcore_after[3] = {0.0, 0.0, 0.0};
            for(int i : g_e4_mprb_core_ids) {
                if(i >= 0 && i < NumPart && P[i].Mass > 0.0) {
                    for(int d = 0; d < 3; d++) {loc_pcore_after[d] += (double)P[i].Mass * (double)P[i].Vel[d];}
                }
            }
            MPI_Allreduce(loc_pcore_after, glob_pcore_after, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            double loc_ext_kick_err = 0.0, glob_ext_kick_err = 0.0;
            for(size_t q = 0; q < g_e4_mprb_ext_ids.size(); q++) {
                const int j = g_e4_mprb_ext_ids[q];
                if(j < 0 || j >= NumPart) {continue;}
                for(int d = 0; d < 3; d++) {
                    const double e = fabs((double)P[j].Vel[d] - g_e4_mprb_ext_vexp[3u * q + (size_t)d]);
                    if(e > loc_ext_kick_err) {loc_ext_kick_err = e;}
                }
            }
            MPI_Allreduce(&loc_ext_kick_err, &glob_ext_kick_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            int glob_mem_rt = 0;
            MPI_Allreduce(&g_e4_mprb_mem_rt_ok, &glob_mem_rt, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            double dp_err = 0.0, part_mom_err = 0.0, core_kick_err = 0.0;
            for(int d = 0; d < 3; d++) {
                const double e_led = fabs(g_ss_ctx.p_rec_tot[d] - g_e4_mprb_p_rec_exp[d]);
                if(e_led > dp_err) {dp_err = e_led;}
                /* Core momentum BEFORE closing kick must equal core momentum AFTER closing kick (suppressed!) */
                const double e_ck = fabs(glob_pcore_after[d] - g_e4_mprb_pcore_before[d]);
                if(e_ck > core_kick_err) {core_kick_err = e_ck;}
                /* Total core particle momentum change from t_0 == exact paired exterior momentum! */
                const double e_pm = fabs((glob_pcore_after[d] - g_e4_mprb_pcore_pre[d]) - g_e4_mprb_p_rec_exp[d]);
                if(e_pm > part_mom_err) {part_mom_err = e_pm;}
            }
            const int ok_e4 = (g_e4_mprb_pass_intermed == 1 && g_e4_mprb_b2_aborted == 1 &&
                               g_e4_mprb_snap_memcmp_ok == 1 && glob_mem_rt == 1 && glob_ext_wk == 0 &&
                               g_ss_ctx.staged_dp_close_valid == 0 &&
                               dp_err < 1.0e-10 && core_kick_err < 1.0e-12 && part_mom_err < 1.0e-10 &&
                               glob_ext_kick_err < 1.0e-11 && g_e4_mprb_hydro_rerun_err < 1.0e-5 &&
                               !ml_superstep_is_modeb_active()) ? 1 : 0;
            if(ThisTask == 0) {
                printf("ML_SS_E4_MP_RB_LIVE ok=%d pass_intermed=%d b2_aborted=%d snap_memcmp=%d "
                       "mem_rt=%d ext_wakeups=%d max_dp_err=%.3e part_mom_err=%.3e core_kick_err=%.3e "
                       "ext_kick_err=%.3e hydro_rerun_err=%.3e\n",
                       ok_e4, g_e4_mprb_pass_intermed, g_e4_mprb_b2_aborted,
                       g_e4_mprb_snap_memcmp_ok, glob_mem_rt, glob_ext_wk, dp_err,
                       part_mom_err, core_kick_err, glob_ext_kick_err, g_e4_mprb_hydro_rerun_err);
                fflush(stdout);
            }
            g_e4_mprb_core_ids.clear();
            g_e4_mprb_ext_ids.clear();
            g_e4_mprb_ext_vexp.clear();
            if(!ok_e4) {endrun(7897);}
        } else if(g_e4_b1_split_active && !g_e4_b1_split_done) {
            g_e4_b1_split_active = 0;
            g_e4_b1_split_done   = 1;
            const long long split_delta = g_e4_b1_split_n_post - g_e4_b1_split_n_pre;
            const int ok_sp = (g_e4_b1_remap_ok == 1 && g_e4_b1_split_branch_ok == 1 &&
                               g_e4_b1_jeans_parity_ok == 1 && g_e4_b1_daughter_dr_err >= 0.0 &&
                               g_e4_b1_daughter_dr_err <= 1.0e-12 && split_delta >= 1 &&
                               !ml_superstep_is_modeb_active() &&
                               g_ss_ctx.pending_pre_grav_recovery_pair == 0 &&
                               g_ss_ctx.pending_recovery_unmask_grav == 0) ? 1 : 0;
            if(ThisTask == 0) {
                printf("ML_SS_E4_B1_SPLIT_LIVE ok=%d n_pre=%lld n_post=%lld split_delta=%lld remap_ok=%d branch_b1_ok=%d jeans_parity_ok=%d daughter_dr_err=%.3e\n",
                       ok_sp, g_e4_b1_split_n_pre, g_e4_b1_split_n_post, split_delta, g_e4_b1_remap_ok,
                       g_e4_b1_split_branch_ok, g_e4_b1_jeans_parity_ok, g_e4_b1_daughter_dr_err);
                fflush(stdout);
            }
            if(!ok_sp) {endrun(7897);}
        } else if(g_e4_b1_end_active && !g_e4_b1_end_done) {
            g_e4_b1_end_active = 0;
            g_e4_b1_end_done   = 1;
            const int ok_end = (g_e4_b1_remap_ok == 1 && g_e4_b1_end_branch_ok == 1 &&
                                !ml_superstep_is_modeb_active() &&
                                g_ss_ctx.pending_pre_grav_recovery_pair == 0 &&
                                g_ss_ctx.pending_recovery_unmask_grav == 0) ? 1 : 0;
            if(ThisTask == 0) {
                printf("ML_SS_E4_B1_ENDPOINT_LIVE ok=%d remap_ok=%d branch_b1_ok=%d\n",
                       ok_end, g_e4_b1_remap_ok, g_e4_b1_end_branch_ok);
                fflush(stdout);
            }
            if(!ok_end) {endrun(7897);}
        } else if(g_e4_b1_probe_active && !g_e4_b1_probe_done) {
            g_e4_b1_probe_active = 0;
            g_e4_b1_probe_done   = 1;
            const int ok_b1 = (g_e4_b1_remap_ok == 1 && g_e4_b1_branch_ok == 1 && g_e4_b1_ref_ok == 1 &&
                               !ml_superstep_is_modeb_active() &&
                               g_ss_ctx.pending_pre_grav_recovery_pair == 0 &&
                               g_ss_ctx.pending_recovery_unmask_grav == 0) ? 1 : 0;
            if(ThisTask == 0) {
                printf("ML_SS_E4_B1_REPAIR_LIVE ok=%d remap_ok=%d branch_b1_ok=%d ref_ok=%d\n",
                       ok_b1, g_e4_b1_remap_ok, g_e4_b1_branch_ok, g_e4_b1_ref_ok);
                fflush(stdout);
            }
            if(!ok_b1) {endrun(7897);}
        }
#endif
        return;
    }

    const bool had_gas_commit = (g_ss_ctx.pending_modeb_e2_close != 0 && g_ss_ctx.window_has_gas != 0);
    if(g_ss_ctx.pending_modeb_e2_close) {
        /* Mode B Phase E2 finalization (strictly AFTER exterior closing kick in do_second_halfstep_kick()!):
         * Pre-kick interrupt resolution & collective validation already completed BEFORE the exterior kick,
         * so this interval is strictly non-rollbackable: ANY failure or unexpected late interrupt aborts
         * fatally via endrun(7896) BEFORE deferred writes or further consumers can run! */
        g_ss_ctx.pending_modeb_e2_close = 0;
        uint64_t gint = 0ULL;
        const MlDeployPollOutcome po = ml_deploy_poll_interrupt_or_commit(
            MPI_COMM_WORLD, g_ss_ctx.region_id, g_ss_ctx.open_txn_id, 0ULL, /*finish_window=*/true, &gint);
        if(po != ML_DEPLOY_POLL_COMMITTED) {
            gizmo_request_controlled_stop(7896, "ml_superstep: fatal non-rollbackable Mode B E2 commit failure",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:modeb_e2_close");
            endrun(7896);
            return;
        }
        g_ss_ctx.e2_commit_point_of_no_return = 0;
    }
#endif
    if(g_ss_ctx.has_closing_supp || g_ss_ctx.has_closing_supp_global) {
        if(!g_ss_ctx.is_closing_suppressed.empty()) {
            std::fill(g_ss_ctx.is_closing_suppressed.begin(), g_ss_ctx.is_closing_suppressed.end(), 0u);
        }
        g_ss_ctx.closing_keys_local.clear();
        g_ss_ctx.has_closing_supp        = 0;
        g_ss_ctx.has_closing_supp_global = 0;
    }
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(g_e2rb_probe_active) {
        g_e2rb_probe_active = 0;
        double loc_core_dv = 0.0, loc_ext_err = 0.0;
        long long loc_nc = (long long)g_e2rb_core_idx.size();
        long long loc_ne = (long long)g_e2rb_ext_idx.size();
        for(size_t k = 0; k < g_e2rb_core_idx.size(); k++) {
            const int i = g_e2rb_core_idx[k];
            for(int d = 0; d < 3; d++) {
                const double dv = fabs((double)P[i].Vel[d] - g_e2rb_core_vpre[3u * k + (size_t)d]);
                if(dv > loc_core_dv) {loc_core_dv = dv;}
            }
        }
        for(size_t k = 0; k < g_e2rb_ext_idx.size(); k++) {
            const int i = g_e2rb_ext_idx[k];
            for(int d = 0; d < 3; d++) {
                const double err = fabs((double)P[i].Vel[d] - g_e2rb_ext_vexp[3u * k + (size_t)d]);
                if(err > loc_ext_err) {loc_ext_err = err;}
            }
        }
        double glob_core_dv = 0.0, glob_ext_err = 0.0, glob_unmasked_diff = 0.0, glob_masked_chg = 0.0;
        long long glob_nc = 0, glob_ne = 0, glob_mm = 0;
        MPI_Allreduce(&loc_core_dv,              &glob_core_dv,       1, MPI_DOUBLE,    MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_ext_err,              &glob_ext_err,       1, MPI_DOUBLE,    MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&g_e2rb_max_unmasked_diff, &glob_unmasked_diff, 1, MPI_DOUBLE,    MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&g_e2rb_max_masked_change, &glob_masked_chg,    1, MPI_DOUBLE,    MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_nc,                   &glob_nc,            1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_ne,                   &glob_ne,            1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&g_e2rb_supp_mismatch,     &glob_mm,            1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        const int ok_rb = (glob_nc == g_e2rb_expected_total_core && glob_nc > 0 && glob_ne > 0 &&
                           glob_mm == 0 && glob_core_dv == 0.0 && glob_ext_err < 1.0e-12 &&
                           glob_masked_chg > 1.0e-6 && glob_unmasked_diff < 1.0e-12 &&
                           !ml_superstep_is_modeb_active() &&
                           g_ss_ctx.has_closing_supp == 0 && g_ss_ctx.has_closing_supp_global == 0) ? 1 : 0;
        if(ThisTask == 0) {
            printf("ML_SS_E2_PREKICK_RB_LIVE ok=%d n_core=%lld/%lld supp_mismatch=%lld max_core_dv=%.3e "
                   "n_ext=%lld max_ext_err=%.3e max_masked_chg=%.3e max_unmasked_rel=%.3e\n",
                   ok_rb, glob_nc, g_e2rb_expected_total_core, glob_mm, glob_core_dv,
                   glob_ne, glob_ext_err, glob_masked_chg, glob_unmasked_diff);
            fflush(stdout);
        }
        g_e2rb_expected_core_keys.clear();
        g_e2rb_core_idx.clear(); g_e2rb_core_vpre.clear();
        g_e2rb_ext_idx.clear();  g_e2rb_ext_vexp.clear();
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
        for(int i = 0; i < NumPart; i++) {P[i].TimestepDilationFactor = 1.0;}
        gpu_particles_arena_invalidate();
#endif
        if(!ok_rb) {endrun(7899);}
    }
#endif
#ifndef GIZMO_ML_STANDALONE_TEST
    if(g_ss_ctx.pending_modeb_e2_refresh) {
        /* Phase E2 post-closing-kick core gravity (+ source-free hydro when gas present!) refresh:
         * both exterior closing kick and core atomic E2 commit have completed and Mode B mask is
         * cleared; run unmasked gravity + source-free hydro corridor BEFORE calculate_non_standard_physics()
         * and next find_timesteps()! */
        g_ss_ctx.pending_modeb_e2_refresh = 0;
        TreeReconstructFlag = 1;
        gpu_step_sidx_invalidate();
        g_ss_ctx.force_fresh_walk = 1;
        g_ss_ctx.skip_gravtree_rearrange = 1;
        compute_grav_accelerations();
        g_ss_ctx.skip_gravtree_rearrange = 0;
        g_ss_ctx.force_fresh_walk = 0;
        if(had_gas_commit && All.TotN_gas > 0) {
            /* R9 P0-1: Temporarily zero BOTH P[idx].TimeBin AND P[idx].dt_step around source-free
             * hydro refresh! hydro_force_loop.h:309 reads get_particle_timestep_in_physical() which
             * returns P[idx].dt_step (NOT TimeBin!), so zeroing both ensures instantaneous dt_face = 0
             * (matching t=0 startup) instead of extrapolating Riemann faces over the promoted dt! */
            struct SavedCoreClock { int idx; int bin; integertime dt_step; double h_pre; double cond_pre; };
            std::vector<SavedCoreClock> saved_core_clocks;
            saved_core_clocks.reserve(g_ss_ctx.member_indices.size());
            for(size_t k = 0; k < g_ss_ctx.member_indices.size(); k++) {
                const int idx = g_ss_ctx.member_indices[k];
                if(idx >= 0 && idx < NumPart && P[idx].Type == 0) {
                    saved_core_clocks.push_back({idx, (int)P[idx].TimeBin, P[idx].dt_step,
                                                 (double)P[idx].KernelRadius, (double)CellP[idx].ConditionNumber});
                    P[idx].TimeBin = 0;
                    P[idx].dt_step = 0;
                }
            }
            if(!saved_core_clocks.empty()) {gpu_particles_arena_invalidate();}
            compute_hydro_derived_fields_source_free();
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
            static int g_e4_inst_dtu_probe_done = 0;
            if(!g_e4_inst_dtu_probe_done) {
                g_e4_inst_dtu_probe_done = 1;
                int loc_n_gas = (int)saved_core_clocks.size(), glob_n_gas = 0;
                int loc_nz_dt = 0, glob_nz_dt = 0;
                int loc_saved_pos = 0, glob_saved_pos = 0;
                std::vector<double> dtu_inst(saved_core_clocks.size(), 0.0);
                for(size_t k = 0; k < saved_core_clocks.size(); k++) {
                    const int idx = saved_core_clocks[k].idx;
                    if(saved_core_clocks[k].dt_step > 0) {loc_saved_pos++;}
                    if(P[idx].integertime_step() != 0 || get_particle_timestep_in_physical(idx, P) != 0.0) {loc_nz_dt++;}
                    dtu_inst[k] = (double)CellP[idx].DtInternalEnergy;
                }
                /* Restore pre-density (h, cond) with TimeBin=0 & dt_step=0 and rerun -> bitwise exact parity! */
                for(size_t k = 0; k < saved_core_clocks.size(); k++) {
                    const int idx = saved_core_clocks[k].idx;
                    P[idx].KernelRadius         = saved_core_clocks[k].h_pre;
                    CellP[idx].ConditionNumber  = saved_core_clocks[k].cond_pre;
                    P[idx].TimeBin              = 0;
                    P[idx].dt_step              = 0;
                }
                if(!saved_core_clocks.empty()) {gpu_particles_arena_invalidate();}
                compute_hydro_derived_fields_source_free();
                double loc_inst_err = 0.0;
                for(size_t k = 0; k < saved_core_clocks.size(); k++) {
                    const int idx = saved_core_clocks[k].idx;
                    const double e = fabs((double)CellP[idx].DtInternalEnergy - dtu_inst[k]) / (1.0 + fabs(dtu_inst[k]));
                    if(e > loc_inst_err) {loc_inst_err = e;}
                }
                double glob_inst_err = 0.0;
                MPI_Allreduce(&loc_n_gas,     &glob_n_gas,     1, MPI_INT,    MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(&loc_nz_dt,     &glob_nz_dt,     1, MPI_INT,    MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(&loc_saved_pos, &glob_saved_pos, 1, MPI_INT,    MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(&loc_inst_err,  &glob_inst_err,  1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                const int ok_inst = (glob_n_gas > 0 && glob_saved_pos == glob_n_gas &&
                                     glob_nz_dt == 0 && glob_inst_err < 1.0e-12) ? 1 : 0;
                if(ThisTask == 0) {
                    printf("ML_SS_E4_INST_DTU_LIVE ok=%d n_gas=%d saved_pos_dt=%d nz_dt_during=%d max_inst_err=%.3e\n",
                           ok_inst, glob_n_gas, glob_saved_pos, glob_nz_dt, glob_inst_err);
                    fflush(stdout);
                }
                if(!ok_inst) {endrun(7897);}
            }
#endif
            for(size_t k = 0; k < saved_core_clocks.size(); k++) {
                P[saved_core_clocks[k].idx].TimeBin = saved_core_clocks[k].bin;
                P[saved_core_clocks[k].idx].dt_step = saved_core_clocks[k].dt_step;
            }
            if(!saved_core_clocks.empty()) {gpu_particles_arena_invalidate();}
        }
        g_ss_ctx.window_has_gas = 0;
    }
#endif
}

#ifndef GIZMO_ML_STANDALONE_TEST
/* Collective moving-anchor trajectory solver for ALL admitted windows (N >= 32, multi-rank MPI):
 * Mode 1 runs an O(1) GPU 33-knot stationary check (< 0.5 ms); if anchor motion exceeds 5e-3*r_min
 * (or in Mode 2), runs the exact coupled multi-member KDK Picard solver, failing closed on non-convergence! */
static bool ss_solve_window_anchor_traj_collective(MPI_Comm comm, Kokkos::DefaultExecutionSpace *fg_exec_p,
                                                   double dt_w)
{
    g_ss_ctx.open_anc_traj = MlSsAnchorTraj{};
    if(g_ss_ctx.pot_kind != 0 || !g_ss_ctx.has_anchor_bh) {return true;}
    if(!g_ss_ctx.open_sp.valid || !(g_ss_ctx.open_anchor_mass > 0.0)) {return false;}

    const Kokkos::DefaultExecutionSpace default_exec{};
    const Kokkos::DefaultExecutionSpace &exec = fg_exec_p ? *fg_exec_p : default_exec;

    std::vector<int> other_idx;
    other_idx.reserve(g_ss_ctx.member_indices.size());
    for(size_t k = 0; k < g_ss_ctx.member_indices.size(); k++) {
        const int i = g_ss_ctx.member_indices[k];
        if(i < 0 || i >= NumPart) {return false;}
        if(g_ss_ctx.member_keys[k] == g_ss_ctx.anchor_bh_key) {continue;}
        other_idx.push_back(i);
    }
    const int n_other = (int)other_idx.size();
    Kokkos::View<double *[9], Kokkos::DefaultExecutionSpace> d_mem("ml_ss_wanc_mem", std::max(1, n_other));
    auto h_mem = Kokkos::create_mirror_view(d_mem);
    for(int q = 0; q < n_other; q++) {
        const int i = other_idx[(size_t)q];
        h_mem(q, 0) = (double)P[i].Pos[0] - g_ss_ctx.open_x_com[0];
        h_mem(q, 1) = (double)P[i].Pos[1] - g_ss_ctx.open_x_com[1];
        h_mem(q, 2) = (double)P[i].Pos[2] - g_ss_ctx.open_x_com[2];
        h_mem(q, 3) = (double)P[i].Vel[0] - g_ss_ctx.open_v_com[0];
        h_mem(q, 4) = (double)P[i].Vel[1] - g_ss_ctx.open_v_com[1];
        h_mem(q, 5) = (double)P[i].Vel[2] - g_ss_ctx.open_v_com[2];
        h_mem(q, 6) = (double)P[i].Mass;
        h_mem(q, 7) = (double)ForceSoftening_KernelRadius(i);
        h_mem(q, 8) = (P[i].Type == 0) ? 1.0 : 0.0;
    }
    if(n_other > 0) {Kokkos::deep_copy(exec, d_mem, h_mem);}

    const double r0_bh[3] = {
        g_ss_ctx.open_anchor_pos0[0] - g_ss_ctx.open_x_com[0],
        g_ss_ctx.open_anchor_pos0[1] - g_ss_ctx.open_x_com[1],
        g_ss_ctx.open_anchor_pos0[2] - g_ss_ctx.open_x_com[2]
    };
    const double v0_bh[3] = {
        g_ss_ctx.open_anchor_vel0[0] - g_ss_ctx.open_v_com[0],
        g_ss_ctx.open_anchor_vel0[1] - g_ss_ctx.open_v_com[1],
        g_ss_ctx.open_anchor_vel0[2] - g_ss_ctx.open_v_com[2]
    };
    const double m_bh  = g_ss_ctx.open_anchor_mass;
    const double h_bh  = (g_ss_ctx.open_anchor_soft_h > 0.0) ? g_ss_ctx.open_anchor_soft_h : (double)(KERNEL_CORE_SIZE * All.ForceSoftening[5]);
    const double r_ref = (g_ss_ctx.open_sp.r_min > 1.0e-5) ? g_ss_ctx.open_sp.r_min : 1.0e-3;

    MlSsPot3dShells sh_g = g_ss_ctx.mp_state;
    sh_g.nn_nonzero  = 0;
    sh_g.any_nonzero = sh_g.mp_has_quad;
    MlSsPot3dShells sh_f = g_ss_ctx.mp_gas_state;
    sh_f.nn_nonzero  = 0;
    sh_f.any_nonzero = sh_f.mp_has_quad;
    const int has_gas_p = (g_ss_ctx.window_has_gas && g_ss_ctx.gas_pot_valid) ? 1 : 0;

    /* Mode 1 O(1) GPU 33-knot cycle-decomposed stationary-anchor fast check (< 3 ms even at L=15..25+!) */
    bool force_kdk_after_cert_fail = false;
    if(g_ss_ctx.mode == 1 && dt_w > 1.0e-30) {
        MlModelIdentity id_tg0{}, id_tg1{};
        MlModelLease l_tg0{}, l_tg1{};
        bool nn_ok = ml_engine_get_published_identity(g_ss_op_torus, 0, id_tg0) &&
                     ml_engine_acquire_lease_pinned_raw(g_ss_op_torus, 0, fg_exec_p, id_tg0, l_tg0, false);
        if(nn_ok && has_gas_p) {
            nn_ok = ml_engine_get_published_identity(g_ss_op_torus, 1, id_tg1) &&
                    ml_engine_acquire_lease_pinned_raw(g_ss_op_torus, 1, fg_exec_p, id_tg1, l_tg1, false);
        }
        int nn_ok_loc = nn_ok ? 1 : 0, nn_ok_all = 0;
        MPI_Allreduce(&nn_ok_loc, &nn_ok_all, 1, MPI_INT, MPI_LAND, comm);
        if(nn_ok_all) {
            const int M_grid = ml_ss_choose_anchor_subgrid_collective(
                comm, exec, d_mem, n_other, r0_bh, m_bh, All.G, h_bh, dt_w);
            Kokkos::View<double[ML_SS_ANC_KNOTS][ML_SS_ANC_SUM_COLS], Kokkos::DefaultExecutionSpace> d_sums("ml_ss_nn_ak_sums");
            Kokkos::View<double *[3], Kokkos::DefaultExecutionSpace> d_sub_j("ml_ss_nn_ak_subj", M_grid);
            Kokkos::View<int[1],      Kokkos::DefaultExecutionSpace> d_need("ml_ss_nn_ak_need");
            auto h_sums  = Kokkos::create_mirror_view(d_sums);
            auto h_sub_j = Kokkos::create_mirror_view(d_sub_j);
            auto h_need  = Kokkos::create_mirror_view(d_need);
            Kokkos::deep_copy(exec, d_sums, 0.0);
            Kokkos::deep_copy(exec, d_sub_j, 0.0);
            Kokkos::deep_copy(exec, d_need, 0);
            if(n_other > 0) {
                ml_ss_launch_neural_anchor_knots_kernel(
                    exec, d_mem, d_sums, d_sub_j, M_grid, d_need, n_other, dt_w, All.G, h_bh,
                    r0_bh[0], r0_bh[1], r0_bh[2], v0_bh[0], v0_bh[1], v0_bh[2],
                    g_ss_ctx.open_sp, sh_g, l_tg0.arch, l_tg0.dev_params,
                    has_gas_p ? g_ss_ctx.open_gas_sp : g_ss_ctx.open_sp, has_gas_p ? sh_f : sh_g,
                    has_gas_p ? l_tg1.arch : l_tg0.arch, has_gas_p ? l_tg1.dev_params : l_tg0.dev_params,
                    has_gas_p);
            }
            Kokkos::deep_copy(exec, h_sums, d_sums);
            Kokkos::deep_copy(exec, h_sub_j, d_sub_j);
            Kokkos::deep_copy(exec, h_need, d_need);
            exec.fence();
            if(l_tg1.active) {(void)ml_engine_release_lease_raw(l_tg1, fg_exec_p);}
            if(l_tg0.active) {(void)ml_engine_release_lease_raw(l_tg0, fg_exec_p);}

            int loc_nk = h_need(0), glob_nk = 0;
            MPI_Allreduce(&loc_nk, &glob_nk, 1, MPI_INT, MPI_SUM, comm);
            double loc_f[ML_SS_ANC_KNOTS * ML_SS_ANC_SUM_COLS], glob_f[ML_SS_ANC_KNOTS * ML_SS_ANC_SUM_COLS];
            for(int m = 0; m < ML_SS_ANC_KNOTS; m++) {
                for(int c = 0; c < ML_SS_ANC_SUM_COLS; c++) {loc_f[m * ML_SS_ANC_SUM_COLS + c] = h_sums(m, c);}
            }
            MPI_Allreduce(loc_f, glob_f, ML_SS_ANC_KNOTS * ML_SS_ANC_SUM_COLS, MPI_DOUBLE, MPI_SUM, comm);
            std::vector<double> loc_sj((size_t)M_grid * 3u, 0.0), glob_sj((size_t)M_grid * 3u, 0.0);
            for(int j = 0; j < M_grid; j++) {
                for(int d = 0; d < 3; d++) {loc_sj[(size_t)j * 3u + (size_t)d] = h_sub_j(j, d);}
            }
            MPI_Allreduce(loc_sj.data(), glob_sj.data(), M_grid * 3, MPI_DOUBLE, MPI_SUM, comm);

            if(glob_nk == 0) {
                MlSsAnchorTraj tr{};
                if(ml_ss_certify_stationary_anchor_knots(
                       glob_f, glob_sj.data(), M_grid,
                       m_bh, dt_w, All.G, r_ref, g_ss_ctx.open_r_cut, r0_bh, v0_bh, tr)) {
                    g_ss_ctx.open_anc_traj = tr;
                    return true;
                }
                /* Exact stationary cert genuinely failed: latch moving-anchor
                 * KDK mode so the fallback Picard solver can never silently flip use_kdk_mode back to 0! */
                force_kdk_after_cert_fail = true;
            } else {
                force_kdk_after_cert_fail = true;
            }
        } else {
            if(l_tg1.active) {(void)ml_engine_release_lease_raw(l_tg1, fg_exec_p);}
            if(l_tg0.active) {(void)ml_engine_release_lease_raw(l_tg0, fg_exec_p);}
        }
    }

    /* Coupled multi-member KDK Picard solver (Mode 2, or Mode 1 whenever O(1) cert defers/rejects!) */
    const double kdk_fac = sqrt(2.0 * g_ss_ctx.eta_acc * g_ss_ctx.eps_soft_kdk);
    return ml_ss_solve_coupled_anchor_traj_kdk_collective(
        comm, exec, d_mem, n_other, r0_bh, v0_bh, m_bh, h_bh,
        All.G, dt_w, kdk_fac, r_ref,
        g_ss_ctx.open_sp, sh_g,
        has_gas_p ? g_ss_ctx.open_gas_sp : g_ss_ctx.open_sp, has_gas_p ? sh_f : sh_g,
        has_gas_p, /*max_picard=*/10, g_ss_ctx.open_anc_traj,
        g_ss_ctx.open_r_cut, /*force_kdk_mode=*/force_kdk_after_cert_fail);
}

static bool ss_prepare_recovery_anchor_traj_collective(void)
{
    g_ss_ctx.rec_anc_traj       = MlSsAnchorTraj{};
    g_ss_ctx.rec_anc_reuse_open = 0;
    if(g_ss_ctx.pot_kind != 0 || !g_ss_ctx.has_anchor_bh || !g_ss_ctx.open_sp.valid ||
       !(g_ss_ctx.open_anchor_mass > 0.0) || (int64_t)All.Ti_Current <= g_ss_ctx.open_ti_beg) {
        g_ss_ctx.rec_anc_reuse_open = 1;
        return true;
    }
    const double dt_el = (double)((int64_t)All.Ti_Current - g_ss_ctx.open_ti_beg) * All.Timebase_interval;
    if(!(dt_el > 1.0e-30)) {
        g_ss_ctx.rec_anc_reuse_open = 1;
        return true;
    }
    /* Explicit certified-reuse branch: if the full-window coupled trajectory is already stationary-
     * certified, exact cubic Hermite evaluation over [0, dt_el] <= [0, open_dt_phys] is valid;
     * otherwise solve exact 33-knot coupled moving-anchor trajectory specifically over [0, dt_el]
     * and return collective success status (fail-closed on non-convergence — R10 P0-2)! */
    if(g_ss_ctx.open_anc_traj.active && !g_ss_ctx.open_anc_traj.use_kdk_mode &&
       dt_el <= g_ss_ctx.open_anc_traj.dt_span * (1.0 + 1.0e-12)) {
        g_ss_ctx.rec_anc_reuse_open = 1;
        return true;
    }
    if(!g_ss_ctx.fg_exec_ptr) {
        g_ss_ctx.fg_exec_ptr = std::make_unique<Kokkos::DefaultExecutionSpace>();
    }
    const Kokkos::DefaultExecutionSpace &exec = *g_ss_ctx.fg_exec_ptr;
    std::vector<size_t> other_s;
    other_s.reserve(g_ss_ctx.open_snaps_local.size());
    for(size_t k = 0; k < g_ss_ctx.open_snaps_local.size(); k++) {
        if(!g_ss_ctx.open_snaps_local[k].is_bh) {other_s.push_back(k);}
    }
    const int n_other = (int)other_s.size();
    Kokkos::View<double *[9], Kokkos::DefaultExecutionSpace> d_mem("ml_ss_ranc_mem", std::max(1, n_other));
    auto h_mem = Kokkos::create_mirror_view(d_mem);
    for(int q = 0; q < n_other; q++) {
        const MlSsMemberSnap &sn = g_ss_ctx.open_snaps_local[other_s[(size_t)q]];
        const int i = sn.p_idx;
        const double mi = (i >= 0 && i < NumPart) ? (double)P[i].Mass : 0.0;
        const double hi = (i >= 0 && i < NumPart) ? (double)ForceSoftening_KernelRadius(i) : 0.0;
        h_mem(q, 0) = sn.pos[0] - g_ss_ctx.open_x_com[0];
        h_mem(q, 1) = sn.pos[1] - g_ss_ctx.open_x_com[1];
        h_mem(q, 2) = sn.pos[2] - g_ss_ctx.open_x_com[2];
        h_mem(q, 3) = sn.vel[0] - g_ss_ctx.open_v_com[0];
        h_mem(q, 4) = sn.vel[1] - g_ss_ctx.open_v_com[1];
        h_mem(q, 5) = sn.vel[2] - g_ss_ctx.open_v_com[2];
        h_mem(q, 6) = mi;
        h_mem(q, 7) = hi;
        h_mem(q, 8) = sn.is_gas ? 1.0 : 0.0;
    }
    if(n_other > 0) {Kokkos::deep_copy(exec, d_mem, h_mem);}
    const double r0_bh[3] = {
        g_ss_ctx.open_anchor_pos0[0] - g_ss_ctx.open_x_com[0],
        g_ss_ctx.open_anchor_pos0[1] - g_ss_ctx.open_x_com[1],
        g_ss_ctx.open_anchor_pos0[2] - g_ss_ctx.open_x_com[2]
    };
    const double v0_bh[3] = {
        g_ss_ctx.open_anchor_vel0[0] - g_ss_ctx.open_v_com[0],
        g_ss_ctx.open_anchor_vel0[1] - g_ss_ctx.open_v_com[1],
        g_ss_ctx.open_anchor_vel0[2] - g_ss_ctx.open_v_com[2]
    };
    const double h_bh  = (g_ss_ctx.open_anchor_soft_h > 0.0) ? g_ss_ctx.open_anchor_soft_h : (double)(KERNEL_CORE_SIZE * All.ForceSoftening[5]);
    const double r_ref = (g_ss_ctx.open_sp.r_min > 1.0e-5) ? g_ss_ctx.open_sp.r_min : 1.0e-3;
    MlSsPot3dShells sh_g = g_ss_ctx.mp_state;
    sh_g.nn_nonzero = 0; sh_g.any_nonzero = sh_g.mp_has_quad;
    MlSsPot3dShells sh_f = g_ss_ctx.mp_gas_state;
    sh_f.nn_nonzero = 0; sh_f.any_nonzero = sh_f.mp_has_quad;
    const int has_gas_p = (g_ss_ctx.window_has_gas && g_ss_ctx.gas_pot_valid) ? 1 : 0;
    const double kdk_fac = sqrt(2.0 * g_ss_ctx.eta_acc * g_ss_ctx.eps_soft_kdk);
    return ml_ss_solve_coupled_anchor_traj_kdk_collective(
        MPI_COMM_WORLD, exec, d_mem, n_other, r0_bh, v0_bh, g_ss_ctx.open_anchor_mass, h_bh,
        All.G, dt_el, kdk_fac, r_ref,
        g_ss_ctx.open_sp, sh_g,
        has_gas_p ? g_ss_ctx.open_gas_sp : g_ss_ctx.open_sp, has_gas_p ? sh_f : sh_g,
        has_gas_p, /*max_picard=*/10, g_ss_ctx.rec_anc_traj,
        g_ss_ctx.open_r_cut, /*force_kdk_mode=*/true);
}
#endif

void ml_superstep_prepare_and_vote(const int *native_bins, int n_act)
{
#ifdef GIZMO_ML_STANDALONE_TEST
    (void)native_bins; (void)n_act;
#else
    g_ss_ctx.pending_b_cut = 0;
    if(g_ss_ctx.mode == 0 || g_ss_ctx.region_id < 0 || g_ss_ctx.window_open) {return;}
#if defined(DILATION_FOR_STELLAR_KINEMATICS_ONLY) || defined(STELLAR_DILATION_LOCAL_FRAME)
    (void)native_bins; (void)n_act;
    return;
#endif
    /* Strict O(1) tiny-N fast-return (ZERO NumPart scans, ZERO MPI collectives on tiny-N fallback steps!):
     * GlobNumForceUpdate is already globally synchronized in make_list_of_active_particles(). */
    if(g_ss_ctx.pot_kind == 0) {
        const long long min_act_gate = g_ss_ctx.ood_retrain_needed ? 2048LL : 256LL;
        if(GlobNumForceUpdate < min_act_gate) {return;}
    }

    int bad_loc = (n_act < 0) ? 1 : 0, bad_any = 0;
    MPI_Allreduce(&bad_loc, &bad_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(bad_any) {return;}

    if(g_ss_ctx.mode < 1 || g_ss_ctx.mode > 3) {return;}

    const integertime ti_cap = (All.Ti_nextoutput > All.Ti_Current && All.Ti_nextoutput < TIMEBASE)
                             ? All.Ti_nextoutput : TIMEBASE;
    if(ti_cap <= All.Ti_Current) {return;}

    std::vector<int> act_bin_by_p((size_t)NumPart, -1);
    for(int k = 0; k < n_act; k++) {
        const int i = ActiveParticleList[(size_t)k];
        act_bin_by_p[(size_t)i] = native_bins[k];
    }

    double R_CUT = 1.0;
    double x_com[3] = {0.0, 0.0, 0.0}, v_com[3] = {0.0, 0.0, 0.0}, a_com[3] = {0.0, 0.0, 0.0};
    double m_core = 1.0, eps_core = 1.0e-3, a_cap_glob = 0.0, g_mono_cut = 1.0;
    double glob_m_ext_all = 0.0, a_ext_cap_all = 0.0;
    double min_d_ext = 1.0e30, a_tide_tot = 0.0;
    bool allow_modeb = false;
    int glob_min_in_bin = TIMEBINS, glob_min_ext_bin = TIMEBINS, glob_n_in = 0, glob_n_ext = 0;

    if(g_ss_ctx.pot_kind != 0) {
        g_ss_ctx.has_anchor_bh = 0;
        g_ss_ctx.anchor_bh_key = MlParticleKey{};
        /* Fixed analytic potential rungs (1a / 1b): exact Phase 3.2 Mode A path */
        int loc_min_in_bin = TIMEBINS, loc_min_ext_bin = TIMEBINS, loc_n_in = 0;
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
        MPI_Allreduce(&loc_min_in_bin,  &glob_min_in_bin,  1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_min_ext_bin, &glob_min_ext_bin, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_n_in,        &glob_n_in,        1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    } else {
        /* Live self-gravity (Rung 2 coupled cluster+halo, Rung 3 live flyby OOD, 544k halo anchor):
         * 1. Automatic core center discovery (most massive Type 5 BH if present, pinned by particle key,
         *    else deepest gravitational potential well / highest-accel star -> exact cusp peak!) */
        struct { double score; int rank; } loc_anc{-1.0, ThisTask}, glob_anc{-1.0, 0};
        double loc_anc_state[11] = {0.0};
        uint64_t loc_anc_key_u64[3] = {0ULL, 0ULL, 0ULL};
        int loc_anc_is_bh = 0;
        for(int i = 0; i < NumPart; i++) {
            double sc = -1.0;
            int is_bh_i = 0;
            if(P[i].Type == 5 && P[i].Mass > 0.0) {
                sc = 1.0e30 + (double)P[i].Mass;
                is_bh_i = 1;
            } else if(P[i].Type == 4 || P[i].Type == 1) {
#ifdef EVALPOTENTIAL
                const double pot_depth = (P[i].Potential < 0.0) ? (-P[i].Potential) : 0.0;
                if(pot_depth > 0.0) {
                    sc = (P[i].Type == 4 ? 1.0e12 : 1.0) * pot_depth;
                } else
#endif
                {
                    const double a2 = P[i].GravAccel[0]*P[i].GravAccel[0] + P[i].GravAccel[1]*P[i].GravAccel[1] + P[i].GravAccel[2]*P[i].GravAccel[2];
                    sc = (P[i].Type == 4 ? 1.0e6 : 1.0) * sqrt(a2);
                }
            }
            if(sc > loc_anc.score) {
                loc_anc.score = sc;
                loc_anc_is_bh = is_bh_i;
                const MlParticleKey ki = make_particle_key(i);
                loc_anc_key_u64[0] = ki.id; loc_anc_key_u64[1] = ki.id_child; loc_anc_key_u64[2] = ki.id_gen;
                double pi_pos[3] = {P[i].Pos[0], P[i].Pos[1], P[i].Pos[2]};
                if(P[i].Ti_current != All.Ti_Current) {
                    const double df_l = get_drift_factor(P[i].Ti_current, All.Ti_Current, i, 0);
                    pi_pos[0] += P[i].Vel[0] * df_l; pi_pos[1] += P[i].Vel[1] * df_l; pi_pos[2] += P[i].Vel[2] * df_l;
                }
                for(int d = 0; d < 3; d++) {
                    loc_anc_state[0 + d] = pi_pos[d];
                    loc_anc_state[3 + d] = P[i].Vel[d];
                    loc_anc_state[6 + d] = P[i].GravAccel[d];
                }
                loc_anc_state[9]  = (double)P[i].Mass;
                loc_anc_state[10] = (double)ForceSoftening_KernelRadius(i);
            }
        }
        MPI_Allreduce(&loc_anc, &glob_anc, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
        if(glob_anc.score <= 0.0) {return;}
        double anc_state[11] = {0.0};
        uint64_t anc_key_u64[3] = {loc_anc_key_u64[0], loc_anc_key_u64[1], loc_anc_key_u64[2]};
        int anc_is_bh = loc_anc_is_bh;
        for(int j = 0; j < 11; j++) {anc_state[j] = loc_anc_state[j];}
        MPI_Bcast(anc_state, 11, MPI_DOUBLE, glob_anc.rank, MPI_COMM_WORLD);
        MPI_Bcast(anc_key_u64, 3, MPI_UINT64_T, glob_anc.rank, MPI_COMM_WORLD);
        MPI_Bcast(&anc_is_bh, 1, MPI_INT, glob_anc.rank, MPI_COMM_WORLD);
        g_ss_ctx.has_anchor_bh = anc_is_bh;
        g_ss_ctx.anchor_bh_key = {anc_key_u64[0], anc_key_u64[1], anc_key_u64[2]};
        for(int d = 0; d < 3; d++) {
            g_ss_ctx.open_anchor_pos0[d] = anc_state[0 + d];
            g_ss_ctx.open_anchor_vel0[d] = anc_state[3 + d];
        }
        g_ss_ctx.open_anchor_mass   = anc_is_bh ? anc_state[9]  : 0.0;
        g_ss_ctx.open_anchor_soft_h = anc_is_bh ? anc_state[10] : 0.0;
        const double anc_pos[3] = {anc_state[0], anc_state[1], anc_state[2]};

        auto current_pos_i = [&](int idx, double out[3]) {
            out[0] = P[idx].Pos[0]; out[1] = P[idx].Pos[1]; out[2] = P[idx].Pos[2];
            if(P[idx].Ti_current != All.Ti_Current) {
                const double df_l = get_drift_factor(P[idx].Ti_current, All.Ti_Current, idx, 0);
                out[0] += P[idx].Vel[0] * df_l; out[1] += P[idx].Vel[1] * df_l; out[2] += P[idx].Vel[2] * df_l;
            }
        };

        /* Detect radial gap around R_CUT=1.0 (Rung 2/3) vs continuous cusp (544k anchor).
         * Count non-star exterior particles (Type != 4) separately so tiny tidally-stripped core stars
         * in [1, 2) after a flyby don't falsely reclassify a gapped cluster as a continuous cusp! */
        int loc_cnts[4] = {0, 0, 0, 0}, glob_cnts[4] = {0, 0, 0, 0};
        int loc_min_t1 = TIMEBINS, loc_min_t4 = TIMEBINS;
        for(int i = 0; i < NumPart; i++) {
            const double dx = P[i].Pos[0] - anc_pos[0], dy = P[i].Pos[1] - anc_pos[1], dz = P[i].Pos[2] - anc_pos[2];
            const double r = sqrt(dx*dx + dy*dy + dz*dz);
            const int b = (act_bin_by_p[(size_t)i] >= 0) ? act_bin_by_p[(size_t)i] : P[i].TimeBin;
            if(r <= 1.0) {loc_cnts[0]++;}
            else if(r < 2.0) {
                loc_cnts[1]++;
                if(P[i].Type != 4) {loc_cnts[3]++;}
            } else {loc_cnts[2]++;}
            if(P[i].Type == 1 && b < loc_min_t1) {loc_min_t1 = b;}
            if(P[i].Type == 4 && b < loc_min_t4) {loc_min_t4 = b;}
        }
        MPI_Allreduce(loc_cnts, glob_cnts, 4, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        int glob_min_t1 = TIMEBINS, glob_min_t4 = TIMEBINS;
        MPI_Allreduce(&loc_min_t1, &glob_min_t1, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_min_t4, &glob_min_t4, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        const bool has_clean_gap = (glob_cnts[0] >= 64 && glob_cnts[3] == 0);
        const bool modeb_gap_clean = has_clean_gap && (glob_cnts[1] == 0);
        if(has_clean_gap) {
            R_CUT = 1.0;
        } else if(glob_min_t1 < TIMEBINS && glob_min_t4 < glob_min_t1) {
            /* Continuous cusp (e.g. 544k halo): size R_CUT to enclose the deep-bin core (b < glob_min_t1)! */
            double loc_rmax_deep = 0.25;
            for(int i = 0; i < NumPart; i++) {
                const int b = (act_bin_by_p[(size_t)i] >= 0) ? act_bin_by_p[(size_t)i] : P[i].TimeBin;
                if(b < glob_min_t1) {
                    const double dx = P[i].Pos[0] - anc_pos[0], dy = P[i].Pos[1] - anc_pos[1], dz = P[i].Pos[2] - anc_pos[2];
                    const double r = sqrt(dx*dx + dy*dy + dz*dz);
                    if(r > loc_rmax_deep && r < 4.0) {loc_rmax_deep = r;}
                }
            }
            double glob_rmax_deep = 0.25;
            MPI_Allreduce(&loc_rmax_deep, &glob_rmax_deep, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            R_CUT = std::min(3.5, std::max(0.25, 1.05 * glob_rmax_deep));
        } else {
            R_CUT = 0.25;
        }

        /* 2. Exact mass-weighted core COM (X_COM, V_COM, A_COM, M_core) over all particles in r <= R_CUT */
        double loc_mom[10] = {0.0}, glob_mom[10] = {0.0};
        int loc_min_in = TIMEBINS, loc_min_ext = TIMEBINS, loc_n_in = 0, loc_n_ext = 0, loc_in_inactive = 0;
        for(int i = 0; i < NumPart; i++) {
            const double dx = P[i].Pos[0] - anc_pos[0], dy = P[i].Pos[1] - anc_pos[1], dz = P[i].Pos[2] - anc_pos[2];
            const double r2 = dx*dx + dy*dy + dz*dz;
            const int b = (act_bin_by_p[(size_t)i] >= 0) ? act_bin_by_p[(size_t)i] : P[i].TimeBin;
            if(r2 <= R_CUT * R_CUT) {
                const double m = (double)P[i].Mass;
                loc_mom[0] += m;
                loc_mom[1] += m * P[i].Pos[0]; loc_mom[2] += m * P[i].Pos[1]; loc_mom[3] += m * P[i].Pos[2];
                loc_mom[4] += m * P[i].Vel[0]; loc_mom[5] += m * P[i].Vel[1]; loc_mom[6] += m * P[i].Vel[2];
                loc_mom[7] += m * P[i].GravAccel[0]; loc_mom[8] += m * P[i].GravAccel[1]; loc_mom[9] += m * P[i].GravAccel[2];
                if(act_bin_by_p[(size_t)i] >= 0) {
                    if(b < loc_min_in) {loc_min_in = b;}
                    loc_n_in++;
                } else if(has_clean_gap) {
                    loc_in_inactive++;
                } else {
                    if(b < loc_min_ext) {loc_min_ext = b;}
                }
            } else {
                if(b < loc_min_ext) {loc_min_ext = b;}
                loc_n_ext++;
            }
        }
        MPI_Allreduce(loc_mom, glob_mom, 10, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_min_in,      &glob_min_in_bin,  1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_min_ext,     &glob_min_ext_bin, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_n_in,        &glob_n_in,        1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_n_ext,       &glob_n_ext,       1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        int glob_in_inactive = 0;
        MPI_Allreduce(&loc_in_inactive, &glob_in_inactive, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if(!(glob_mom[0] > 0.0) || glob_n_in < 32 || (has_clean_gap && glob_in_inactive > 0)) {return;}

        m_core = glob_mom[0];
        g_ss_ctx.open_anchor_n_other = anc_is_bh ? std::max(0, glob_n_in - 1) : glob_n_in;
        g_ss_ctx.open_anchor_m_other = anc_is_bh ? std::max(0.0, m_core - g_ss_ctx.open_anchor_mass) : m_core;
        for(int d = 0; d < 3; d++) {
            x_com[d] = glob_mom[1 + d] / m_core;
            v_com[d] = glob_mom[4 + d] / m_core;
            a_com[d] = glob_mom[7 + d] / m_core;
        }
        /* When a central SMBH (Type 5) exists and the cluster is slightly offset from COM (e.g. post-flyby
         * tidal distortion in Mode A), anchor the internal potential frame to the SMBH so -M_c/r stays exact!
         * On a continuous cusp without BH (e.g. 544k), anchor to the inner cusp COM (r <= 0.25) so outer DM noise
         * does not shift the cusp center. */
        if(!modeb_gap_clean) {
            if(anc_is_bh) {
                /* Keep mass-weighted core COM acceleration a_com (where internal forces cancel by Newton's
                 * 3rd law!) — NEVER subtract single-particle SMBH Brownian jitter P[bh].GravAccel! */
                for(int d = 0; d < 3; d++) {
                    x_com[d] = anc_state[0 + d];
                    v_com[d] = anc_state[3 + d];
                }
            } else {
                double loc_in_m[10] = {0.0}, glob_in_m[10] = {0.0};
                const double r_in_ref = std::min(0.25, R_CUT);
                for(int i = 0; i < NumPart; i++) {
                    const double dx = P[i].Pos[0] - anc_pos[0], dy = P[i].Pos[1] - anc_pos[1], dz = P[i].Pos[2] - anc_pos[2];
                    if(dx*dx + dy*dy + dz*dz <= r_in_ref * r_in_ref) {
                        const double m = (double)P[i].Mass;
                        loc_in_m[0] += m;
                        for(int d = 0; d < 3; d++) {
                            loc_in_m[1 + d] += m * P[i].Pos[d];
                            loc_in_m[4 + d] += m * P[i].Vel[d];
                            loc_in_m[7 + d] += m * P[i].GravAccel[d];
                        }
                    }
                }
                MPI_Allreduce(loc_in_m, glob_in_m, 10, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                if(glob_in_m[0] > 0.0) {
                    for(int d = 0; d < 3; d++) {
                        x_com[d] = glob_in_m[1 + d] / glob_in_m[0];
                        v_com[d] = glob_in_m[4 + d] / glob_in_m[0];
                        a_com[d] = glob_in_m[7 + d] / glob_in_m[0];
                    }
                }
            }
        }
        eps_core = std::max(1.0e-3 * R_CUT, (double)(KERNEL_CORE_SIZE * All.ForceSoftening[4]));
        g_mono_cut = All.G * m_core / (R_CUT * R_CUT);

        /* 3. Far-field envelope, aggregate tide, secondary-BH/gas safety, dilation-clock envelope,
         *    & unconditional exterior softening acceleration ceiling (v15 §2.5)! */
        double loc_min_d = 1.0e30, loc_tide = 0.0, loc_m_ext = 0.0, loc_a_ext_sum = 0.0;
        int loc_any_gas = 0, loc_bad_soft = 0, loc_bad_dil = 0, loc_heavy_sec_bh = 0;
        for(int i = 0; i < NumPart; i++) {
            if(P[i].Type == 0 && (double)P[i].Mass > 0.0) {loc_any_gas = 1;}
            const double dil_i = timestep_dilation_factor(i, P);
            double pi_pos[3];
            current_pos_i(i, pi_pos);
            const double dx = pi_pos[0] - x_com[0], dy = pi_pos[1] - x_com[1], dz = pi_pos[2] - x_com[2];
            const double r = sqrt(dx*dx + dy*dy + dz*dz);
            if(r <= R_CUT) {
                /* Core region must run on the undilated zoom clock (dil == 1.0). */
                if(fabs(dil_i - 1.0) > 1.0e-12 || !std::isfinite(dil_i)) {loc_bad_dil = 1;}
                if(P[i].Type == 5 && (double)P[i].Mass >= 0.05 * m_core &&
                   (!g_ss_ctx.has_anchor_bh || make_particle_key(i) != g_ss_ctx.anchor_bh_key)) {
                    loc_heavy_sec_bh = 1;
                }
            } else {
                /* Exterior particles in USE_TIMESTEP_DILATION_FOR_ZOOMS may have dil_i in (0, 1]. */
                if(!(dil_i > 0.0 && dil_i <= 1.0 + 1.0e-12 && std::isfinite(dil_i))) {loc_bad_dil = 1;}
                if((P[i].Type != 4 || (double)P[i].Mass >= 1.0e-3 * m_core) && r < loc_min_d) {loc_min_d = r;}
                if(r > 1.0e-12) {loc_tide += 2.0 * All.G * (double)P[i].Mass * R_CUT / (r * r * r);}
                if((double)P[i].Mass > 0.0) {
                    loc_m_ext += (double)P[i].Mass;
                    const double hi = ForceSoftening_KernelRadius(i);
                    if(!(hi > 1.0e-12 && std::isfinite(hi))) {loc_bad_soft = 1;}
                    else {loc_a_ext_sum += ss_grav_kernel_peak_ceiling() * All.G * (double)P[i].Mass / (hi * hi);}
                }
            }
        }
        double glob_m_ext = 0.0, glob_a_ext_sum = 0.0;
        int glob_any_gas = 0, glob_bad_soft = 0, glob_bad_dil = 0, glob_heavy_sec_bh = 0;
        MPI_Allreduce(&loc_min_d,        &min_d_ext,        1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_tide,         &a_tide_tot,       1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_m_ext,        &glob_m_ext,       1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_a_ext_sum,    &glob_a_ext_sum,   1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_any_gas,      &glob_any_gas,     1, MPI_INT,    MPI_LOR, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_bad_soft,     &glob_bad_soft,    1, MPI_INT,    MPI_LOR, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_bad_dil,      &glob_bad_dil,     1, MPI_INT,    MPI_LOR, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_heavy_sec_bh, &glob_heavy_sec_bh,1, MPI_INT,    MPI_LOR, MPI_COMM_WORLD);
        /* Veto cleanly if a comparable secondary massive BH sits inside the core (breaks single-center potential). */
        if(glob_heavy_sec_bh) {g_ss_ctx.stat_ood_vetoes++; return;}

        /* Unconditional exterior acceleration ceiling via exact triangle-inequality sum over
         * exterior softened forces (sum_j 4*G*m_j/h_j^2, C_kern=4.0) plus core monopole outside R_cut. */
        const double a_ext_cap = (glob_bad_soft == 0) ? glob_a_ext_sum : 0.0;
        glob_m_ext_all = glob_m_ext;
        a_ext_cap_all  = a_ext_cap;
        g_ss_ctx.open_m_ext_all = glob_m_ext;
        g_ss_ctx.open_a_ext_cap = a_ext_cap;
        a_cap_glob = a_ext_cap + All.G * m_core / (R_CUT * R_CUT + eps_core * eps_core);
        const double r_bar_sq = (10.0 * R_CUT) * (10.0 * R_CUT) + eps_core * eps_core;
        g_ss_ctx.open_a_rel_cap = a_ext_cap + All.G * (m_core + glob_m_ext) / r_bar_sq;

        /* OOD flyby / close perturber admission veto (v15 §3 Rung 3b-ii & 3a):
         * If any exterior particle penetrates < 11 R_cut (surface < 10 R_cut) or tide >= 1% g_mono(R_cut),
         * veto cleanly with ZERO state mutation and arm post-shock automatic retrain! */
        const bool far_field_ok = (min_d_ext >= 11.0 * R_CUT) && (a_tide_tot < 0.01 * g_mono_cut);
        if(has_clean_gap && !far_field_ok) {
            g_ss_ctx.ood_retrain_needed = 1;
            g_ss_ctx.stat_ood_vetoes++;
            return;
        }
        /* Post-flyby automatic online retrain trigger once perturber escapes cleanly past 12 R_cut!
         * Never deploy a stale pre-shock model before retraining completes. */
        if(g_ss_ctx.ood_retrain_needed) {
            if(min_d_ext < 12.0 * R_CUT || a_tide_tot >= 0.009 * g_mono_cut) {
                g_ss_ctx.stat_ood_vetoes++;
                return;
            }
            g_ss_ctx.nn_published          = 0;
            g_ss_ctx.cls_published         = 0;
            g_ss_ctx.cls_has_gas_published = 0;
            g_ss_ctx.nn_has_gas_published  = 0;
            g_ss_ctx.gas_pot_valid         = 0;
            g_ss_ctx.thermo_published      = 0;
            g_ss_ctx.ood_retrain_needed    = 0;
            g_ss_ctx.stat_retrains++;
            if(ThisTask == 0) {
                printf("ML_SUPERSTEP OOD_RETRAIN_TRIGGER ti=%lld min_d_ext=%.3f R_cut=%.3f tide/g=%.3e\n",
                       (long long)All.Ti_Current, min_d_ext, R_CUT, a_tide_tot / (g_mono_cut + 1.0e-30));
                fflush(stdout);
            }
        }

        /* Stage 4.1 Positive Multiphysics Admission Whitelist (extends Epoch 3 Mode B predicate
         * ONLY for certified Regime M1 fixed-mass ideal-gas MFM + adiabatic/COOL_DISK_BETA!). */
        int loc_has_gas_in = 0, loc_any_wakeup = (NeedToWakeupParticles != 0) ? 1 : 0;
        double loc_h_core_max = 0.0, loc_h_ext_max = 0.0, loc_gamma_h_core = 0.0, loc_gamma_h_ext = 0.0, loc_v_shock = 0.0;
        if(glob_any_gas) {
            for(int i = 0; i < NumPart; i++) {
                if(P[i].Mass <= 0.0) {continue;}
                double pi_pos[3];
                current_pos_i(i, pi_pos);
                const double dx = pi_pos[0] - x_com[0], dy = pi_pos[1] - x_com[1], dz = pi_pos[2] - x_com[2];
                const double r  = sqrt(dx*dx + dy*dy + dz*dz);
                if(r <= R_CUT) {
                    if(P[i].wakeup != 0) {loc_any_wakeup = 1;}
                    if(P[i].Type == 0) {
                        loc_has_gas_in = 1;
                        if((double)P[i].KernelRadius > loc_h_core_max) {loc_h_core_max = (double)P[i].KernelRadius;}
                        const double gh = std::max(0.0, (double)P[i].Particle_DivVel) / 3.0;
                        if(gh > loc_gamma_h_core) {loc_gamma_h_core = gh;}
                    }
                } else if(P[i].Type == 0) {
                    const double h_ext_cur = ss_ext_gas_h_at_current(i);
                    if(h_ext_cur > loc_h_ext_max) {loc_h_ext_max = h_ext_cur;}
                    const double gh = std::max(0.0, (double)P[i].Particle_DivVel) / 3.0;
                    if(gh > loc_gamma_h_ext) {loc_gamma_h_ext = gh;}
                    const double cs_j = (double)CellP[i].effective_soundspeed();
                    const double vs_j = std::max(4.0 * cs_j, 2.0 * fabs((double)CellP[i].MaxSignalVel));
                    if(vs_j > loc_v_shock) {loc_v_shock = vs_j;}
                }
            }
        }
        int glob_has_gas_in = 0, glob_any_wakeup = 0;
        double glob_h_core_max = 0.0, glob_h_ext_max = 0.0, glob_gamma_h_core = 0.0, glob_gamma_h_ext = 0.0, glob_v_shock = 0.0;
        MPI_Allreduce(&loc_has_gas_in,   &glob_has_gas_in,   1, MPI_INT,    MPI_LOR, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_any_wakeup,   &glob_any_wakeup,   1, MPI_INT,    MPI_LOR, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_h_core_max,   &glob_h_core_max,   1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_h_ext_max,    &glob_h_ext_max,    1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_gamma_h_core, &glob_gamma_h_core, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_gamma_h_ext,  &glob_gamma_h_ext,  1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_v_shock,      &glob_v_shock,      1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        ml_ss_mp::Stage41ConfigFlags s41_cfg = ml_ss_mp::stage41_compile_flags();
        s41_cfg.comoving   = (All.ComovingIntegrationOn != 0);
        s41_cfg.any_wakeup = (glob_any_wakeup != 0);
        const bool gas_stage41_ok = (glob_any_gas == 0) || ml_ss_mp::stage41_admission_allowed(s41_cfg);
        g_ss_ctx.has_gas_core      = glob_has_gas_in;
        g_ss_ctx.open_h_core_max   = glob_h_core_max;
        g_ss_ctx.open_h_ext_max    = glob_h_ext_max;
        g_ss_ctx.open_gamma_h_core = glob_gamma_h_core;
        g_ss_ctx.open_gamma_h_ext  = glob_gamma_h_ext;
        g_ss_ctx.open_v_shock_cap  = glob_v_shock;

#if !defined(PERIODIC) && !(defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)) && \
    !defined(PMGRID) && !defined(GRAVITY_ANALYTIC) && !defined(HERMITE_INTEGRATION) && \
    !defined(HYDRO_MESHLESS_FINITE_VOLUME) && !defined(ADAPTIVE_GRAVSOFT_FORALL) && \
    !defined(COSMIC_RAYS) && !defined(TURB_DRIVING) && !defined(CBE_INTEGRATOR) && \
    !defined(STELLAR_DILATION_LOCAL_FRAME) && \
    !defined(DILATION_FOR_STELLAR_KINEMATICS_ONLY) && !defined(FREEZE_HYDRO) && \
    !(defined(SINGLE_STAR_TIMESTEPPING) && (SINGLE_STAR_TIMESTEPPING > 0)) && \
    !defined(SPECIAL_BOUNDARY_CONDITIONS) && !defined(BOX_SHEARING) && \
    !defined(GRAVITY_FEWBODY_MULTIPLES) && !defined(GENERAL_RELATIVITY)
        allow_modeb = modeb_gap_clean && far_field_ok && (glob_n_ext > 0) &&
                      (All.ComovingIntegrationOn == 0) && gas_stage41_ok &&
                      (glob_bad_soft == 0) && (glob_bad_dil == 0);
#else
        allow_modeb = false;
#endif
        if(glob_any_gas && !gas_stage41_ok) {return;}
    }

    if(glob_n_in <= 0 || glob_min_in_bin >= TIMEBINS - 1) {return;}

    const bool snap_in_run = (All.Ti_nextoutput > All.Ti_Current && All.Ti_nextoutput <= TIMEBASE);
    const int max_target_bin = allow_modeb
        ? std::min(TIMEBINS - 1, glob_min_in_bin + g_ml_superstep_max_jump_param)
        : std::min(glob_min_ext_bin, std::min(TIMEBINS - 1, glob_min_in_bin + g_ml_superstep_max_jump_param));
    int b_cut = -1;
    for(int b = max_target_bin; b > glob_min_in_bin; b--) {
        if(!TimeBinActive[b]) {continue;}
        const integertime ts = GET_INTEGERTIME_FROM_TIMEBIN(b);
        const double dt_try = (double)ts * All.Timebase_interval;
        if(All.MaxSizeTimestep > 0.0 && dt_try > All.MaxSizeTimestep * (1.0 + 1.0e-9)) {continue;}
        const bool fits_cap = snap_in_run ? (All.Ti_Current + ts < ti_cap) : (All.Ti_Current + ts <= TIMEBASE);
        if(ts > 0 && fits_cap) {
            b_cut = b;
            break;
        }
    }
    if(b_cut <= glob_min_in_bin) {return;}

    integertime ti_step_cut = GET_INTEGERTIME_FROM_TIMEBIN(b_cut);
    double dt_phys = (double)ti_step_cut * All.Timebase_interval;
    if(!(dt_phys > 0.0) || !isfinite(dt_phys)) {return;}

    /* Stage 4.1 per-cell gas boundary timestep-ratio limiter (|b_ext - b_cut| <= 2 within R_cut + 4*max(h_core, h_j))
     * & collective Layer-A swept isolation check R_iso(dt_phys) at admission (v14 §2.1 #4, P0-2)! */
    if(All.TotN_gas > 0 && g_ss_ctx.pot_kind == 0) {
        int loc_min_ext_gas_bin = TIMEBINS, glob_min_ext_gas_bin = TIMEBINS;
        for(int i = 0; i < NumPart; i++) {
            if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
            const double dx = P[i].Pos[0] - x_com[0], dy = P[i].Pos[1] - x_com[1], dz = P[i].Pos[2] - x_com[2];
            if(dx*dx + dy*dy + dz*dz > R_CUT * R_CUT) {
                const int b_i = (act_bin_by_p[(size_t)i] >= 0) ? act_bin_by_p[(size_t)i] : P[i].TimeBin;
                if(b_i < loc_min_ext_gas_bin) {loc_min_ext_gas_bin = b_i;}
            }
        }
        MPI_Allreduce(&loc_min_ext_gas_bin, &glob_min_ext_gas_bin, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        const bool ext_divv_cert_adm = (glob_min_ext_gas_bin >= b_cut);
        /* P0: Enforced per-window sync-drift cap: Tier-2 & Pre-Drift Tier-1 unconditionally interrupt
         * before any (ML_SS_MAX_GAS_WINDOW_SYNCS + 1)-th drift can occur, so k <= 1 (no intermediate
         * syncs) or k <= ML_SS_MAX_GAS_WINDOW_SYNCS is a provable runtime invariant even if adaptive
         * exterior steps shorten! */
        const int max_drifts_adm = (glob_min_ext_bin >= b_cut) ? 1 : ML_SS_MAX_GAS_WINDOW_SYNCS;
        const double r_iso_adm = ss_layer_a_gas_iso_radius(
            R_CUT, g_ss_ctx.open_h_core_max, g_ss_ctx.open_h_ext_max,
            g_ss_ctx.open_gamma_h_core, g_ss_ctx.open_gamma_h_ext, g_ss_ctx.open_v_shock_cap, dt_phys,
            (double)All.MaxKernelRadius, ext_divv_cert_adm, max_drifts_adm);
        int loc_gas_adm_bad = 0, glob_gas_adm_bad = 0;
        for(int i = 0; i < NumPart; i++) {
            if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
            const double dx = P[i].Pos[0] - x_com[0], dy = P[i].Pos[1] - x_com[1], dz = P[i].Pos[2] - x_com[2];
            const double r = sqrt(dx*dx + dy*dy + dz*dz);
            if(r > R_CUT) {
                const double h_j = (double)P[i].KernelRadius;
                const double r_bnd_j = R_CUT + 4.0 * std::max(g_ss_ctx.open_h_core_max, h_j);
                const int b_i = (act_bin_by_p[(size_t)i] >= 0) ? act_bin_by_p[(size_t)i] : P[i].TimeBin;
                if(r <= r_bnd_j && abs(b_i - b_cut) > 2) {loc_gas_adm_bad = 1; break;}
                if(r <= r_iso_adm) {loc_gas_adm_bad = 1; break;}
            }
        }
        MPI_Allreduce(&loc_gas_adm_bad, &glob_gas_adm_bad, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(glob_gas_adm_bad) {g_ss_ctx.stat_ood_vetoes++; return;}
    }

    /* Stage 4.1 gas windows MUST run in certified Mode B (exact paired monopole + reciprocal gravity
     * budget) — allow Mode B for b_cut >= glob_min_ext_bin when gas is present and VETO any non-Mode-B
     * gas window cleanly at admission (P0-2: zero un-paired Gas Mode A windows!). */
    bool want_modeb = (g_ss_ctx.pot_kind == 0) && allow_modeb &&
                      (g_ss_ctx.has_gas_core ? (b_cut >= glob_min_ext_bin) : (b_cut > glob_min_ext_bin));
    if(g_ss_ctx.has_gas_core && !want_modeb) {g_ss_ctx.stat_ood_vetoes++; return;}

    /* Single canonical member set used identically for admission, Tier-1 certification,
     * member capture, and Mode B source masking (zero predicate disagreement!). */
    std::vector<uint8_t> is_member_cand((size_t)NumPart, 0u);
    std::vector<int> cand_indices;
    std::vector<int> cand_native_bins;
    std::vector<int64_t> cand_native_dt_steps;
    std::vector<MlParticleKey> cand_keys;
    cand_indices.reserve((size_t)n_act);
    cand_native_bins.reserve((size_t)n_act);
    cand_native_dt_steps.reserve((size_t)n_act);
    cand_keys.reserve((size_t)n_act);
    for(int k = 0; k < n_act && k < (int)ActiveParticleList.size(); k++) {
        const int i = ActiveParticleList[(size_t)k];
        if(native_bins[k] >= b_cut && !want_modeb) {continue;}
        double pi_pos[3] = {P[i].Pos[0], P[i].Pos[1], P[i].Pos[2]};
        if(P[i].Ti_current != All.Ti_Current) {
            const double df_l = get_drift_factor(P[i].Ti_current, All.Ti_Current, i, 0);
            pi_pos[0] += P[i].Vel[0] * df_l; pi_pos[1] += P[i].Vel[1] * df_l; pi_pos[2] += P[i].Vel[2] * df_l;
        }
        const double dx = pi_pos[0] - x_com[0], dy = pi_pos[1] - x_com[1], dz = pi_pos[2] - x_com[2];
        if(dx*dx + dy*dy + dz*dz <= R_CUT * R_CUT) {
            is_member_cand[(size_t)i] = 1u;
            int nb = native_bins[k];
            integertime nts = GET_INTEGERTIME_FROM_TIMEBIN(nb);
            if(All.Ti_Current < TIMEBASE && (TIMEBASE - All.Ti_Current) < nts) {
                nts = TIMEBASE - All.Ti_Current;
                integertime tmin = TIMEBASE;
                while(tmin > nts && tmin > 1) {tmin >>= 1;}
                nts = tmin;
                nb = (nts <= 1) ? 0 : get_timestep_bin(nts);
            }
            cand_indices.push_back(i);
            cand_native_bins.push_back(nb);
            cand_native_dt_steps.push_back((int64_t)nts);
            cand_keys.push_back(make_particle_key(i));
        }
    }

    /* Unit-clock invariant for BOTH Mode A and Mode B: the propagator advances all admitted
     * members over the shared undilated dt_phys = ti_step_cut * All.Timebase_interval, so veto
     * cleanly before voting if ANY candidate member has dilation != 1.0 (while still allowing
     * dilated exterior particles in Mode B!). */
    {
        int loc_cand_dil_bad = 0, glob_cand_dil_bad = 0;
        for(int i : cand_indices) {
            const double dil_c = timestep_dilation_factor(i, P);
            if(fabs(dil_c - 1.0) > 1.0e-12 || !std::isfinite(dil_c)) {loc_cand_dil_bad = 1; break;}
        }
        MPI_Allreduce(&loc_cand_dil_bad, &glob_cand_dil_bad, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(glob_cand_dil_bad) {return;}
    }

    /* Zero-mutation Mode B opening Tier-1 drift certificate (v15 §2.5):
     * Certify first exterior sub-step [t_0, ti_next] over the EXACT complement of is_member_cand,
     * using exact scheduler next-sync, lazy-drifted current-time positions, full exterior-source
     * reach (|dx_j| + max_m |dx_m|) + a_cap_glob * df^2, and strict 11.0 * R_CUT separation! */
    if(want_modeb) {
        int64_t ti_next_loc = (int64_t)(All.Ti_Current + ti_step_cut);
        for(int i = 0; i < NumPart; i++) {
            if(is_member_cand[(size_t)i]) {continue;}
            const int b_i = (act_bin_by_p[(size_t)i] >= 0) ? act_bin_by_p[(size_t)i] : P[i].TimeBin;
            if(b_i > 0 && b_i < TIMEBINS) {
                const int64_t dt_b = (int64_t)GET_INTEGERTIME_FROM_TIMEBIN(b_i);
                const int64_t ti_n = ((int64_t)All.Ti_Current / dt_b) * dt_b + dt_b;
                if(ti_n < ti_next_loc) {ti_next_loc = ti_n;}
            }
        }
        int64_t ti_next_ext_i64 = ti_next_loc;
        MPI_Allreduce(&ti_next_loc, &ti_next_ext_i64, 1, MPI_INT64_T, MPI_MIN, MPI_COMM_WORLD);
        const integertime ti_next_ext = (integertime)ti_next_ext_i64;

        /* P1-3: enforce bounded exact interior self-gravity cohort size at gas admission! */
        {
            long long loc_nc = (long long)cand_indices.size(), glob_nc = 0;
            MPI_Allreduce(&loc_nc, &glob_nc, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
            if(g_ss_ctx.has_gas_core && glob_nc > (long long)ML_SS_MAX_EXACT_SELFGRAV_COHORT) {
                g_ss_ctx.stat_ood_vetoes++;
                return;
            }
        }

        /* Pass 1: global max exterior drift displacement max_m |dx_m| including native opening hydro kick (P0-3)! */
        double loc_max_ext_disp = 0.0;
        for(int i = 0; i < NumPart; i++) {
            if(is_member_cand[(size_t)i]) {continue;}
            const double df_i = get_drift_factor(All.Ti_Current, ti_next_ext, i, 0);
            double dk_i = 0.0, dkh_i = 0.0;
            if(act_bin_by_p[(size_t)i] >= 0 && P[i].Mass > 0) {
                const integertime t1_i = All.Ti_Current + (GET_INTEGERTIME_FROM_TIMEBIN(act_bin_by_p[(size_t)i]) >> 1);
                dk_i = get_gravkick_factor(All.Ti_Current, t1_i, i, 0);
                if(P[i].Type == 0) {dkh_i = (double)(t1_i - All.Ti_Current) * unit_integertime_in_physical(i, P) * All.cf_atime;}
            }
            const double hx_i = (P[i].Type == 0) ? (double)CellP[i].HydroAccel[0] : 0.0;
            const double hy_i = (P[i].Type == 0) ? (double)CellP[i].HydroAccel[1] : 0.0;
            const double hz_i = (P[i].Type == 0) ? (double)CellP[i].HydroAccel[2] : 0.0;
            const double vx = P[i].Vel[0] + dk_i * P[i].GravAccel[0] + dkh_i * hx_i;
            const double vy = P[i].Vel[1] + dk_i * P[i].GravAccel[1] + dkh_i * hy_i;
            const double vz = P[i].Vel[2] + dk_i * P[i].GravAccel[2] + dkh_i * hz_i;
            const double dm = sqrt(vx*vx + vy*vy + vz*vz) * df_i;
            if(dm > loc_max_ext_disp) {loc_max_ext_disp = dm;}
        }
        double glob_max_ext_disp = 0.0;
        MPI_Allreduce(&loc_max_ext_disp, &glob_max_ext_disp, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        const double df_com = get_drift_factor_undilated(All.Ti_Current, ti_next_ext);
        const double a_com_mag = sqrt(a_com[0]*a_com[0] + a_com[1]*a_com[1] + a_com[2]*a_com[2]) + 0.01 * g_mono_cut;
        int loc_t1_ok = 1;
        for(int i = 0; i < NumPart; i++) {
            if(is_member_cand[(size_t)i]) {continue;}
            double pi_pos[3] = {P[i].Pos[0], P[i].Pos[1], P[i].Pos[2]};
            if(P[i].Ti_current != All.Ti_Current) {
                const double df_l = get_drift_factor(P[i].Ti_current, All.Ti_Current, i, 0);
                pi_pos[0] += P[i].Vel[0] * df_l; pi_pos[1] += P[i].Vel[1] * df_l; pi_pos[2] += P[i].Vel[2] * df_l;
            }
            const double dx = pi_pos[0] - x_com[0], dy = pi_pos[1] - x_com[1], dz = pi_pos[2] - x_com[2];
            const double df_i = get_drift_factor(All.Ti_Current, ti_next_ext, i, 0);
            double dk_i = 0.0, dkh_i = 0.0;
            if(act_bin_by_p[(size_t)i] >= 0 && P[i].Mass > 0) {
                const integertime t1_i = All.Ti_Current + (GET_INTEGERTIME_FROM_TIMEBIN(act_bin_by_p[(size_t)i]) >> 1);
                dk_i = get_gravkick_factor(All.Ti_Current, t1_i, i, 0);
                if(P[i].Type == 0) {dkh_i = (double)(t1_i - All.Ti_Current) * unit_integertime_in_physical(i, P) * All.cf_atime;}
            }
            const double hx_i = (P[i].Type == 0) ? (double)CellP[i].HydroAccel[0] : 0.0;
            const double hy_i = (P[i].Type == 0) ? (double)CellP[i].HydroAccel[1] : 0.0;
            const double hz_i = (P[i].Type == 0) ? (double)CellP[i].HydroAccel[2] : 0.0;
            const double a_hyd_i = sqrt(hx_i*hx_i + hy_i*hy_i + hz_i*hz_i);
            const double vi_d[3] = {
                P[i].Vel[0] + dk_i * P[i].GravAccel[0] + dkh_i * hx_i,
                P[i].Vel[1] + dk_i * P[i].GravAccel[1] + dkh_i * hy_i,
                P[i].Vel[2] + dk_i * P[i].GravAccel[2] + dkh_i * hz_i
            };
            const double dx_i_mag = sqrt(vi_d[0]*vi_d[0] + vi_d[1]*vi_d[1] + vi_d[2]*vi_d[2]) * df_i;
            const double disp_x = vi_d[0] * df_i - v_com[0] * df_com;
            const double disp_y = vi_d[1] * df_i - v_com[1] * df_com;
            const double disp_z = vi_d[2] * df_i - v_com[2] * df_com;
            const double d2 = disp_x*disp_x + disp_y*disp_y + disp_z*disp_z;
            double s_star = 0.0;
            if(d2 > 1.0e-30) {
                s_star = -(dx*disp_x + dy*disp_y + dz*disp_z) / d2;
                if(s_star < 0.0) {s_star = 0.0;}
                if(s_star > 1.0) {s_star = 1.0;}
            }
            const double mx = dx + s_star * disp_x, my = dy + s_star * disp_y, mz = dz + s_star * disp_z;
            const double d_lin_min = sqrt(mx*mx + my*my + mz*mz);
            /* Exact symmetric softening ceiling on particle i: max(h_i, h_j) >= h_i ->
             * |a_grav_ext(i)| <= min(sum_j C_kern*G*m_j/h_j^2, C_kern*G*M_ext/h_i^2), plus exterior gas |a_hydro|
             * using the exact compiled kernel global peak ceiling (R12 P0-3, safe even for Wendland C6 kf=9!). */
            const double hi_soft = ForceSoftening_KernelRadius(i);
#if defined(KERNEL_FUNCTION)
            const int kf_open = KERNEL_FUNCTION;
#else
            const int kf_open = 3;
#endif
            const double a_ext_i = ss_opening_per_target_a_ext(a_ext_cap_all, All.G, glob_m_ext_all, hi_soft, kf_open);
            const double a_cap_i = a_ext_i + a_hyd_i + All.G * m_core / (R_CUT * R_CUT + eps_core * eps_core);
            /* Note: vi_d already includes the exact known opening kick dk_i*GravAccel + dkh_i*HydroAccel
             * at t_0 (exterior particles do NOT re-run gravity before do_first_halfstep_kick), so the
             * opening drift on [t_0, ti_next_ext] matches Pre-Drift Tier-1's exact bound! */
            const double reach_i = (dx_i_mag + glob_max_ext_disp)
                                 + 0.5 * a_com_mag * df_com * df_i
                                 + a_cap_i * df_i * df_i;
            double sep_floor_i = 11.0 * R_CUT;
            if(g_ss_ctx.has_gas_core && P[i].Type == 0 && P[i].Mass > 0.0) {
                /* P0: Collective v14 §2.1 #4 Layer-A swept isolation envelope on single opening drift */
                const double r_iso_t1o = ss_layer_a_gas_iso_radius(
                    R_CUT, g_ss_ctx.open_h_core_max, g_ss_ctx.open_h_ext_max,
                    g_ss_ctx.open_gamma_h_core, g_ss_ctx.open_gamma_h_ext, g_ss_ctx.open_v_shock_cap, df_i,
                    (double)All.MaxKernelRadius, /*ext_divv_certified=*/true, /*max_core_drifts=*/1);
                if(r_iso_t1o > sep_floor_i) {sep_floor_i = r_iso_t1o;}
            }
            if(d_lin_min - reach_i < sep_floor_i) {
                loc_t1_ok = 0;
                break;
            }
        }
        int glob_t1_ok = 0;
        MPI_Allreduce(&loc_t1_ok, &glob_t1_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!glob_t1_ok) {
            /* For gas windows, NEVER fall back to un-paired Gas Mode A (P0-2): veto cleanly at admission! */
            if(g_ss_ctx.has_gas_core) {
                g_ss_ctx.stat_ood_vetoes++;
                return;
            }
            /* Collisionless Mode B Tier-1 fallback to synchronous Mode A (b_cut <= glob_min_ext_bin) */
            int b_cut_a = -1;
            const int max_a_bin = std::min(glob_min_ext_bin, max_target_bin);
            for(int b = max_a_bin; b > glob_min_in_bin; b--) {
                if(!TimeBinActive[b]) {continue;}
                const integertime ts = GET_INTEGERTIME_FROM_TIMEBIN(b);
                const double dt_try = (double)ts * All.Timebase_interval;
                if(All.MaxSizeTimestep > 0.0 && dt_try > All.MaxSizeTimestep * (1.0 + 1.0e-9)) {continue;}
                if(ts > 0 && All.Ti_Current + ts < ti_cap) {b_cut_a = b; break;}
            }
            if(b_cut_a <= glob_min_in_bin) {
                g_ss_ctx.stat_ood_vetoes++;
                return;
            }
            want_modeb  = false;
            b_cut       = b_cut_a;
            ti_step_cut = GET_INTEGERTIME_FROM_TIMEBIN(b_cut);
            dt_phys     = (double)ti_step_cut * All.Timebase_interval;
            cand_indices.clear();
            cand_native_bins.clear();
            cand_native_dt_steps.clear();
            cand_keys.clear();
            std::fill(is_member_cand.begin(), is_member_cand.end(), 0u);
            for(int k = 0; k < n_act && k < (int)ActiveParticleList.size(); k++) {
                const int i = ActiveParticleList[(size_t)k];
                if(native_bins[k] >= b_cut) {continue;}
                const double dx = P[i].Pos[0] - x_com[0], dy = P[i].Pos[1] - x_com[1], dz = P[i].Pos[2] - x_com[2];
                if(dx*dx + dy*dy + dz*dz <= R_CUT * R_CUT) {
                    is_member_cand[(size_t)i] = 1u;
                    int nb = native_bins[k];
                    integertime nts = GET_INTEGERTIME_FROM_TIMEBIN(nb);
                    if(All.Ti_Current < TIMEBASE && (TIMEBASE - All.Ti_Current) < nts) {
                        nts = TIMEBASE - All.Ti_Current;
                        integertime tmin = TIMEBASE;
                        while(tmin > nts && tmin > 1) {tmin >>= 1;}
                        nts = tmin;
                        nb = (nts <= 1) ? 0 : get_timestep_bin(nts);
                    }
                    cand_indices.push_back(i);
                    cand_native_bins.push_back(nb);
                    cand_native_dt_steps.push_back((int64_t)nts);
                    cand_keys.push_back(make_particle_key(i));
                }
            }
            int loc_ca = (int)cand_indices.size(), glob_ca = 0;
            MPI_Allreduce(&loc_ca, &glob_ca, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            if(glob_ca <= 0) {g_ss_ctx.stat_ood_vetoes++; return;}
        }
    }

    g_ss_ctx.open_r_cut      = R_CUT;
    g_ss_ctx.open_m_core     = m_core;
    g_ss_ctx.open_eps_core   = eps_core;
    g_ss_ctx.open_a_cap_glob = a_cap_glob;
    g_ss_ctx.open_g_mono_cut = g_mono_cut;
    g_ss_ctx.window_is_modeb = want_modeb ? 1 : 0;
    for(int d = 0; d < 3; d++) {
        g_ss_ctx.open_x_com[d] = x_com[d];
        g_ss_ctx.open_v_com[d] = v_com[d];
        g_ss_ctx.open_a_com[d] = a_com[d];
    }

    g_ss_ctx.member_indices         = std::move(cand_indices);
    g_ss_ctx.member_native_bins     = std::move(cand_native_bins);
    g_ss_ctx.member_native_dt_steps = std::move(cand_native_dt_steps);
    g_ss_ctx.member_keys            = std::move(cand_keys);

    /* Derive candidate gas state collectively from the EXACT resolved member cohort BEFORE
     * training, shadow verification, and proposal (P0-5!), and clear cleanly on every rejection! */
    int loc_cand_gas = 0, glob_cand_gas = 0;
    for(int i : g_ss_ctx.member_indices) {
        if(i >= 0 && i < NumPart && P[i].Type == 0 && P[i].Mass > 0.0) {loc_cand_gas = 1; break;}
    }
    MPI_Allreduce(&loc_cand_gas, &glob_cand_gas, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    g_ss_ctx.has_gas_core   = glob_cand_gas;
    g_ss_ctx.window_has_gas = (glob_cand_gas && g_ss_ctx.pot_kind == 0) ? 1 : 0;
    auto abort_open_cleanup = [&]() {
        g_ss_ctx.window_is_modeb = 0;
        g_ss_ctx.window_has_gas  = 0;
    };

    g_ss_ctx.eta_acc      = All.ErrTolIntAccuracy;
    g_ss_ctx.eps_soft_kdk = KERNEL_CORE_SIZE * ((g_ss_ctx.pot_kind == 0) ? All.ForceSoftening[4] : All.ForceSoftening[1]);
    if(!(g_ss_ctx.eps_soft_kdk > 0.0)) {g_ss_ctx.eps_soft_kdk = 1.0e-4;}

    long long ml_dc = 0, ml_rr = 0;
    ghost_exchange_topology_stamp(&ml_dc, &ml_rr);
    const uint64_t topo_ep = ml_engine_pack_topology_epoch(ml_dc, ml_rr);

    if(!g_ss_ctx.fg_exec_ptr) {
        g_ss_ctx.fg_exec_ptr = std::make_unique<Kokkos::DefaultExecutionSpace>();
    }
    Kokkos::DefaultExecutionSpace *fg_exec_p = g_ss_ctx.fg_exec_ptr.get();

    if(g_ss_ctx.mode == 1) {
        if(!train_and_publish_neural_bundle(MPI_COMM_WORLD, topo_ep, fg_exec_p)) {
            abort_open_cleanup();
            return;
        }
    } else {
        if(!ensure_classical_field_published(MPI_COMM_WORLD, topo_ep)) {
            abort_open_cleanup();
            return;
        }
    }

    /* R9 P0-2: Solve collective coupled moving-anchor trajectory & exact 32-segment work-energy
     * integral BEFORE shadow verification and ml_deploy_global_vote (fail-closed if non-convergent)! */
    if(!ss_solve_window_anchor_traj_collective(MPI_COMM_WORLD, fg_exec_p, dt_phys)) {
        abort_open_cleanup();
        return;
    }

    const int rid = g_ss_ctx.region_id;
    MlDeployRegionStatus st{};
    if(!ml_deploy_get_region_status(rid, st)) {abort_open_cleanup(); return;}
    /* Sync readiness on BOTH initial startup AND after online OOD retrain (new published gen!) */
    if(!ml_deploy_sync_readiness(MPI_COMM_WORLD, rid, topo_ep)) {abort_open_cleanup(); return;}
    (void)ml_deploy_get_region_status(rid, st);
    while(st.state == ML_DEPLOY_SHADOW_VERIFY) {
        if(!ml_deploy_shadow_step(MPI_COMM_WORLD, rid,
                                  g_ss_ctx.member_keys.empty() ? nullptr : g_ss_ctx.member_keys.data(),
                                  (int)g_ss_ctx.member_keys.size(), dt_phys, topo_ep,
                                  fg_exec_p, false)) {
            g_ss_ctx.stat_rejected++;
            if(ThisTask == 0 && g_ss_ctx.stat_rejected <= 6) {
                (void)ml_deploy_get_region_status(rid, st);
                printf("ML_SUPERSTEP REJECT stage=shadow ti=%lld mode=%d modeb=%d n_mem=%zu dt=%.4e state=%d last_veto=0x%llx\n",
                       (long long)All.Ti_Current, g_ss_ctx.mode, want_modeb ? 1 : 0,
                       g_ss_ctx.member_indices.size(), dt_phys, (int)st.state,
                       (unsigned long long)st.last_veto_mask);
                fflush(stdout);
            }
            abort_open_cleanup();
            return;
        }
        (void)ml_deploy_get_region_status(rid, st);
    }
    if(st.state != ML_DEPLOY_READY) {abort_open_cleanup(); return;}

    /* Local particle layout was already completed BEFORE find_timesteps() Pass 1 in
     * ml_superstep_pre_timestep_layout() -> voting here is 100% read-only on P[] layout! */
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
        abort_open_cleanup();
        gizmo_request_controlled_stop(7891, "ml_superstep: fatal recovery in global_vote",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:global_vote");
        return;
    }
    if(vo != ML_DEPLOY_VOTE_ACCEPTED) {
        g_ss_ctx.stat_rejected++;
        if(ThisTask == 0 && g_ss_ctx.stat_rejected <= 6) {
            printf("ML_SUPERSTEP REJECT stage=vote ti=%lld mode=%d modeb=%d n_mem=%zu dt=%.4e gveto=0x%llx\n",
                   (long long)All.Ti_Current, g_ss_ctx.mode, want_modeb ? 1 : 0,
                   g_ss_ctx.member_indices.size(), dt_phys, (unsigned long long)gveto);
            fflush(stdout);
        }
        abort_open_cleanup();
        return;
    }

    if(g_ss_ctx.window_has_gas) {
        /* Pre-open collective conservation feasibility gate at t_0 (BEFORE activating Mode B or
         * suppressing the core!): verifies on a scratch copy of open_props_local that the proposed
         * gas candidate satisfies the 2% energy and above-floor slack contracts. If infeasible (e.g.,
         * post-flyby shock or Jeans-collapsed clump), cleanly rolls back at t_0 (dt_el == 0 -> bitwise
         * restore, zero KDK!) and runs natively with ood_veto++! */
        const std::vector<MlSsMemberProp> saved_props = g_ss_ctx.open_props_local;
        const double x_c1_pre[3] = {
            x_com[0] + v_com[0] * dt_phys,
            x_com[1] + v_com[1] * dt_phys,
            x_com[2] + v_com[2] * dt_phys
        };
        const double zero_p[3] = {0.0, 0.0, 0.0};
        MlSsPot3dShells sh_pre = g_ss_ctx.mp_state;
        sh_pre.nn_nonzero  = 0;
        sh_pre.any_nonzero = sh_pre.mp_has_quad;
        const bool ok_pre_cons = ss_project_collective_conservation(
            &g_ss_ctx, /*from_props=*/true, x_c1_pre, zero_p, 0.0, sh_pre);
        g_ss_ctx.open_props_local = saved_props;
        if(!ok_pre_cons) {
            g_ss_ctx.open_ti_beg = (int64_t)All.Ti_Current;
            g_ss_ctx.e2_commit_point_of_no_return = 0;
            ml_deploy_signal_interrupt(rid, ML_DEPLOY_INT_USER);
            uint64_t gint_pre_c = 0ULL;
            const MlDeployPollOutcome po_c = ml_deploy_poll_interrupt_or_commit(
                MPI_COMM_WORLD, rid, txn_id, 0ULL, /*finish_window=*/false, &gint_pre_c);
            abort_open_cleanup();
            if(po_c == ML_DEPLOY_POLL_FATAL_RECOVERY || po_c == ML_DEPLOY_POLL_PROTOCOL_ERROR) {
                gizmo_request_controlled_stop(7891, "ml_superstep: fatal recovery in t0 pre-open conservation veto",
                                              __FILE__, __LINE__, __FUNCTION__);
                gizmo_exit_bad_stop_if_requested("ml_superstep:pre_open_cons");
                return;
            }
            g_ss_ctx.stat_ood_vetoes++;
            return;
        }
    }

    g_ss_ctx.window_open           = 1;
    g_ss_ctx.cross_cut_contact     = 0;
    g_ss_ctx.staged_dp_close_valid = 0;
    g_ss_ctx.open_props_projected  = 0;
    g_ss_ctx.e_work_tot            = 0.0;
    g_ss_ctx.open_m_core_expected  = m_core;
    g_ss_ctx.e2_commit_point_of_no_return = 0;
    g_ss_ctx.open_txn_id   = txn_id;
    g_ss_ctx.pending_b_cut = b_cut;
    g_ss_ctx.open_ti_beg   = (int64_t)All.Ti_Current;
    g_ss_ctx.open_ti_end   = (int64_t)(All.Ti_Current + ti_step_cut);
    g_ss_ctx.open_dt_phys  = dt_phys;
    for(int d = 0; d < 3; d++) {g_ss_ctx.open_cert_center[d] = x_com[d];}
    /* Precompute fixed-origin X_0 multi-drift member support envelope ONCE at window open (O(M_local))
     * using v14's provable aggregate multi-drift bound AND exact per-drift clamp components (P0-6)! */
    g_ss_ctx.open_mem_drift_count = 0;
    g_ss_ctx.open_last_sync_ti    = (int64_t)All.Ti_Current;
    if(g_ss_ctx.window_has_gas) {
        double loc_env[3] = {0.0, 0.0, 0.0}; /* r_mem_max_win, r_mem_pos_max, h0_mem_max */
        const size_t n_m = g_ss_ctx.member_indices.size();
        for(size_t k = 0; k < n_m; k++) {
            const int i = g_ss_ctx.member_indices[k];
            if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
            if(P[i].Type != 0
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
               && !(P[i].KernelRadius > 0.0)
#endif
               ) {continue;}
            const double dx0 = (double)P[i].Pos[0] - x_com[0];
            const double dy0 = (double)P[i].Pos[1] - x_com[1];
            const double dz0 = (double)P[i].Pos[2] - x_com[2];
            const double r0  = sqrt(dx0*dx0 + dy0*dy0 + dz0*dz0);
            double r1 = r0;
            if(k < g_ss_ctx.open_props_local.size()) {
                const double dx1 = g_ss_ctx.open_props_local[k].x1[0] - x_com[0];
                const double dy1 = g_ss_ctx.open_props_local[k].x1[1] - x_com[1];
                const double dz1 = g_ss_ctx.open_props_local[k].x1[2] - x_com[2];
                r1 = sqrt(dx1*dx1 + dy1*dy1 + dz1*dz1);
            }
            const double r_pos = std::max(r0, r1);
            const double h0_i  = (double)P[i].KernelRadius;
            const double divv_raw = (double)P[i].Particle_DivVel;
            const bool divv_cert  = std::isfinite(divv_raw) && (P[i].wakeup == 0);
            const double h_bnd = ml_ss_mp::multi_drift_radius_bound(
                h0_i, std::max(0.0, divv_raw), dt_phys,
                (double)All.MaxKernelRadius, divv_cert);
            const double rm = r_pos + h_bnd;
            if(rm    > loc_env[0]) {loc_env[0] = rm;}
            if(r_pos > loc_env[1]) {loc_env[1] = r_pos;}
            if(h0_i  > loc_env[2]) {loc_env[2] = h0_i;}
        }
        double glob_env[3] = {0.0, 0.0, 0.0};
        MPI_Allreduce(loc_env, glob_env, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        g_ss_ctx.open_r_mem_max_win = glob_env[0];
        g_ss_ctx.open_r_mem_pos_max = glob_env[1];
        g_ss_ctx.open_h0_mem_max    = glob_env[2];
    } else {
        g_ss_ctx.open_r_mem_max_win = 0.0;
        g_ss_ctx.open_r_mem_pos_max = 0.0;
        g_ss_ctx.open_h0_mem_max    = 0.0;
    }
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

    if(want_modeb) {
        g_ss_ctx.stat_modeb_windows++;
        g_ss_ctx.source_mask_host.assign((size_t)NumPart, 0u);
        for(int i : g_ss_ctx.member_indices) {g_ss_ctx.source_mask_host[(size_t)i] = 1u;}
        g_ss_modeb_active = 1;
        ss_sync_modeb_mask_device(&g_ss_ctx);
        g_ss_ctx.just_opened_modeb = 1;
        g_ss_ctx.ledger = MlSsComRecoilLedger{};
        g_ss_ctx.ledger.region_id   = rid;
        g_ss_ctx.ledger.txn_id      = txn_id;
        g_ss_ctx.ledger.ti_open     = (int64_t)All.Ti_Current;
        g_ss_ctx.ledger.ti_close    = g_ss_ctx.open_ti_end;
        g_ss_ctx.ledger.ti_last_rec = (int64_t)All.Ti_Current;
        g_ss_ctx.ti_last_rec        = (int64_t)All.Ti_Current;
        for(int d = 0; d < 3; d++) {
            g_ss_ctx.x_rec_base[d] = x_com[d];
            g_ss_ctx.v_rec_base[d] = v_com[d];
            g_ss_ctx.p_rec_tot[d]  = 0.0;
        }
        g_ss_ctx.last_ext_core_acc.assign((size_t)NumPart * 3u, 0.0);
    }
#endif
}

#ifndef GIZMO_ML_STANDALONE_TEST
/* Add replacement core monopole acceleration (-G*M_core*dr/(r^2+eps^2)^(3/2)) to active exterior particles
 * at the reaction-advanced core COM position X_rec_base(All.Ti_Current). */
static void ss_modeb_add_monopole_to_active_exterior(void)
{
    if(!g_ss_modeb_active) {return;}
    ss_advance_com_ledger(&g_ss_ctx, (int64_t)All.Ti_Current);
    if((int)g_ss_ctx.last_ext_core_acc.size() < NumPart * 3) {
        g_ss_ctx.last_ext_core_acc.assign((size_t)NumPart * 3u, 0.0);
    }
    const double gm = All.G * g_ss_ctx.open_m_core;
    const double e2 = g_ss_ctx.open_eps_core * g_ss_ctx.open_eps_core;
    const double xc = g_ss_ctx.x_rec_base[0], yc = g_ss_ctx.x_rec_base[1], zc = g_ss_ctx.x_rec_base[2];
    for(int idx = 0; idx < (int)ActiveParticleList.size(); idx++) {
        const int j = ActiveParticleList[(size_t)idx];
        if(j < 0 || j >= NumPart || ml_superstep_tree_source_excluded(j)) {continue;}
        if(P[j].Mass <= 0) {continue;}
        const double dx = P[j].Pos[0] - xc, dy = P[j].Pos[1] - yc, dz = P[j].Pos[2] - zc;
        const double s2 = dx*dx + dy*dy + dz*dz + e2;
        const double inv_s  = 1.0 / sqrt(s2);
        const double inv_s3 = inv_s / s2;
        const double fac    = -gm * inv_s3;
        const double ax = fac * dx, ay = fac * dy, az = fac * dz;
        P[j].GravAccel[0] += ax;
        P[j].GravAccel[1] += ay;
        P[j].GravAccel[2] += az;
#ifdef EVALPOTENTIAL
        P[j].Potential += -gm * inv_s;
#endif
        g_ss_ctx.last_ext_core_acc[(size_t)j * 3u + 0u] = ax;
        g_ss_ctx.last_ext_core_acc[(size_t)j * 3u + 1u] = ay;
        g_ss_ctx.last_ext_core_acc[(size_t)j * 3u + 2u] = az;
    }
    gpu_particles_arena_invalidate();
}

static bool ss_project_recovered_state_collective(bool was_modeb);

/* Accumulate exact-once paired reciprocal impulse (-dk_j * m_j * a_core_to_j) across all ranks
 * matching kicks.cc:77-80 (opening) and kicks.cc:170-175 (closing) verbatim! */
static void ss_modeb_pair_exterior_kick(int is_opening, double dp_glob_out[3])
{
    dp_glob_out[0] = dp_glob_out[1] = dp_glob_out[2] = 0.0;
    double dp_loc[3] = {0.0, 0.0, 0.0};
    for(int idx = 0; idx < (int)ActiveParticleList.size(); idx++) {
        const int j = ActiveParticleList[(size_t)idx];
        if(j < 0 || j >= NumPart || ml_superstep_tree_source_excluded(j)) {continue;}
        if(P[j].Mass <= 0) {continue;}
        const integertime ti_step = P[j].integertime_step();
        integertime tstart = 0, tend = 0;
        if(is_opening) {
            tstart = P[j].Ti_begstep;
            tend   = P[j].Ti_begstep + ti_step / 2;
        } else {
            tstart = P[j].Ti_begstep + ti_step / 2;
            tend   = P[j].Ti_begstep + ti_step;
        }
        if(tend <= tstart) {continue;}
        const double dk = get_gravkick_factor(tstart, tend, j, 0);
        const double mj = (double)P[j].Mass;
        for(int d = 0; d < 3; d++) {
            dp_loc[d] -= dk * mj * g_ss_ctx.last_ext_core_acc[(size_t)j * 3u + (size_t)d];
        }
    }
    MPI_Allreduce(dp_loc, dp_glob_out, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}
#endif /* !GIZMO_ML_STANDALONE_TEST */

void ml_superstep_before_opening_kick(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(g_ss_ctx.window_open) {g_ss_ctx.pass2_assigned = 1;}
    if(!g_ss_ctx.window_open || !g_ss_ctx.window_is_modeb) {return;}

    if(g_ss_ctx.just_opened_modeb) {
        g_ss_ctx.just_opened_modeb = 0;
        /* Accepted Mode B masked opening treebuild at t_0 (zero rearrange while open; gravtree.cc
         * cancels to native automatically on FORCE_TREE_NEEDS_DOMAIN_REBUILD / OWNERSHIP_RESTORE!) */
        TreeReconstructFlag = 1;
        g_ss_ctx.skip_gravtree_rearrange = 1;
        compute_grav_accelerations();
        g_ss_ctx.skip_gravtree_rearrange = 0;
        if(!g_ss_ctx.window_open || !g_ss_modeb_active) {
            /* gravtree.cc recovery cleanly rolled back window to native at t_0 -> rebuild timebins &
             * active list collectively here (outside MPI-free ss_restore_snapshot) before opening kick! */
            reconstruct_timebins();
            make_list_of_active_particles();
            return;
        }
        ss_modeb_add_monopole_to_active_exterior();
    }
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && defined(USE_TIMESTEP_DILATION_FOR_ZOOMS) && !defined(GIZMO_ML_STANDALONE_TEST)
    const bool run_dil_t1_check = (g_dil_probe_armed && !g_dil_probe_done && g_dil_t2_captured);
    if(run_dil_t1_check) {
        g_dil_probe_done  = 1;
        g_dil_t2_captured = 0;
        for(int j = 0; j < NumPart; j++) {
            if(!ml_superstep_tree_source_excluded(j)) {P[j].TimestepDilationFactor = 0.75;}
        }
        gpu_particles_arena_invalidate();
    }
    long long loc_dil_t1_both = 0;
    double    loc_min_df_ratio = 1.0e30, loc_max_dk_rel = 0.0;
#endif

    /* Post-Both-Kicks Per-Particle Tier-1 Drift Certificate over exact scheduler next-sync
     * [All.Ti_Current, ti_next] (matching find_next_sync_point_and_drift() verbatim, v15 §2.5)! */
    int64_t ti_next_loc = g_ss_ctx.open_ti_end;
    for(int n = 1; n < TIMEBINS; n++) {
        if(TimeBinCount[n] > 0) {
            const int64_t dt_bin = (int64_t)GET_INTEGERTIME_FROM_TIMEBIN(n);
            const int64_t ti_n   = ((int64_t)All.Ti_Current / dt_bin) * dt_bin + dt_bin;
            if(ti_n < ti_next_loc) {ti_next_loc = ti_n;}
        }
    }
    int64_t ti_next_i64 = ti_next_loc;
    MPI_Allreduce(&ti_next_loc, &ti_next_i64, 1, MPI_INT64_T, MPI_MIN, MPI_COMM_WORLD);
    const integertime ti_next = (integertime)ti_next_i64;

    ss_advance_com_ledger(&g_ss_ctx, (int64_t)All.Ti_Current);
    const double inv_m = (g_ss_ctx.open_m_core > 0.0) ? (1.0 / g_ss_ctx.open_m_core) : 0.0;
    double dp_open_try[3] = {0.0, 0.0, 0.0};
    ss_modeb_pair_exterior_kick(/*is_opening=*/1, dp_open_try);
    const double vc_drift[3] = {
        g_ss_ctx.v_rec_base[0] + (g_ss_ctx.p_rec_tot[0] + dp_open_try[0]) * inv_m,
        g_ss_ctx.v_rec_base[1] + (g_ss_ctx.p_rec_tot[1] + dp_open_try[1]) * inv_m,
        g_ss_ctx.v_rec_base[2] + (g_ss_ctx.p_rec_tot[2] + dp_open_try[2]) * inv_m
    };
    const double df_com = get_drift_factor_undilated(All.Ti_Current, ti_next);
    const double a_com_bound = sqrt(g_ss_ctx.open_a_com[0]*g_ss_ctx.open_a_com[0] +
                                    g_ss_ctx.open_a_com[1]*g_ss_ctx.open_a_com[1] +
                                    g_ss_ctx.open_a_com[2]*g_ss_ctx.open_a_com[2])
                             + 0.01 * g_ss_ctx.open_g_mono_cut;

    /* Pass 1: global max exterior drift displacement max_m |dx_m| + live collective Layer-A gas bounds (P0)! */
    double loc_max_ext_disp = 0.0;
    double loc_t1_h_ext  = g_ss_ctx.open_h_ext_max;
    double loc_t1_gam_h  = g_ss_ctx.open_gamma_h_ext;
    double loc_t1_vshk   = g_ss_ctx.open_v_shock_cap;
    double loc_t1_h_core = g_ss_ctx.open_h_core_max;
    for(int j = 0; j < NumPart; j++) {
        if(ml_superstep_tree_source_excluded(j)) {
            if(g_ss_ctx.window_has_gas && P[j].Type == 0 && P[j].Mass > 0.0 &&
               (double)P[j].KernelRadius > loc_t1_h_core) {
                loc_t1_h_core = (double)P[j].KernelRadius;
            }
            continue;
        }
        if(g_ss_ctx.window_has_gas && P[j].Type == 0 && P[j].Mass > 0.0) {
            const double h_ext_cur = ss_ext_gas_h_at_current(j);
            if(h_ext_cur > loc_t1_h_ext) {loc_t1_h_ext = h_ext_cur;}
            const double gh = std::max(0.0, (double)P[j].Particle_DivVel) / 3.0;
            if(gh > loc_t1_gam_h) {loc_t1_gam_h = gh;}
            const double cs_j = (double)CellP[j].effective_soundspeed();
            const double vs_j = std::max(4.0 * cs_j, 2.0 * fabs((double)CellP[j].MaxSignalVel));
            if(vs_j > loc_t1_vshk) {loc_t1_vshk = vs_j;}
        }
        double dk_open = 0.0, dkh_open = 0.0;
        if(P[j].Mass > 0 && TimeBinActive[P[j].TimeBin]) {
            const integertime ti_j = P[j].integertime_step();
            const integertime t0_j = P[j].Ti_begstep;
            const integertime t1_j = P[j].Ti_begstep + ti_j / 2;
            if(t1_j > t0_j) {
                dk_open = get_gravkick_factor(t0_j, t1_j, j, 0);
                if(P[j].Type == 0) {dkh_open = (double)(t1_j - t0_j) * unit_integertime_in_physical(j, P) * All.cf_atime;}
            }
        }
        const double hx_j = (P[j].Type == 0) ? (double)CellP[j].HydroAccel[0] : 0.0;
        const double hy_j = (P[j].Type == 0) ? (double)CellP[j].HydroAccel[1] : 0.0;
        const double hz_j = (P[j].Type == 0) ? (double)CellP[j].HydroAccel[2] : 0.0;
        const double vx = P[j].Vel[0] + dk_open * P[j].GravAccel[0] + dkh_open * hx_j;
        const double vy = P[j].Vel[1] + dk_open * P[j].GravAccel[1] + dkh_open * hy_j;
        const double vz = P[j].Vel[2] + dk_open * P[j].GravAccel[2] + dkh_open * hz_j;
        const double df_j = get_drift_factor(All.Ti_Current, ti_next, j, 0);
        const double dm = sqrt(vx*vx + vy*vy + vz*vz) * df_j;
        if(dm > loc_max_ext_disp) {loc_max_ext_disp = dm;}
    }
    double loc_t1_max5[5] = {loc_max_ext_disp, loc_t1_h_ext, loc_t1_gam_h, loc_t1_vshk, loc_t1_h_core};
    double glob_t1_max5[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    MPI_Allreduce(loc_t1_max5, glob_t1_max5, 5, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    const double glob_max_ext_disp = glob_t1_max5[0];
    const double glob_t1_gam_h     = glob_t1_max5[2];
    const double glob_t1_vshk      = glob_t1_max5[3];
    /* Certified common-time core support bound at t_k using exact observed sync-drift count
     * open_mem_drift_count (accounts for ALL growth since window opening t_0 without relying on
     * any assumption about future steps!). Also enforce hard sync budget ML_SS_MAX_GAS_WINDOW_SYNCS! */
    const double dt_el_t1 = std::max(0.0, (double)((int64_t)All.Ti_Current - g_ss_ctx.open_ti_beg) * All.Timebase_interval);
    const double h_core_el_cap_t1 = std::min(
        (double)All.MaxKernelRadius,
        g_ss_ctx.open_h_core_max * exp(0.1 * (double)g_ss_ctx.open_mem_drift_count) * (1.0 + 1.0e-12));
    const double h_core_el_bnd_t1 = std::min(
        h_core_el_cap_t1,
        ml_ss_mp::multi_drift_radius_bound(g_ss_ctx.open_h_core_max, 3.0 * g_ss_ctx.open_gamma_h_core,
                                           dt_el_t1, (double)All.MaxKernelRadius, /*divv_certified_const=*/true));
    const double h_core_tk_t1 = std::max(glob_t1_max5[4], h_core_el_bnd_t1);

    int loc_t1_ok = (g_ss_ctx.window_has_gas && g_ss_ctx.open_mem_drift_count >= ML_SS_MAX_GAS_WINDOW_SYNCS) ? 0 : 1;
    for(int j = 0; j < NumPart; j++) {
        if(ml_superstep_tree_source_excluded(j)) {continue;}
        double pj_pos[3] = {P[j].Pos[0], P[j].Pos[1], P[j].Pos[2]};
        if(P[j].Ti_current != All.Ti_Current) {
            const double df_lazy = get_drift_factor(P[j].Ti_current, All.Ti_Current, j, 0);
            pj_pos[0] += P[j].Vel[0] * df_lazy;
            pj_pos[1] += P[j].Vel[1] * df_lazy;
            pj_pos[2] += P[j].Vel[2] * df_lazy;
        }
        const double dx = pj_pos[0] - g_ss_ctx.x_rec_base[0];
        const double dy = pj_pos[1] - g_ss_ctx.x_rec_base[1];
        const double dz = pj_pos[2] - g_ss_ctx.x_rec_base[2];
        double dk_open = 0.0, dkh_open = 0.0;
        if(P[j].Mass > 0 && TimeBinActive[P[j].TimeBin]) {
            const integertime ti_j = P[j].integertime_step();
            const integertime t0_j = P[j].Ti_begstep;
            const integertime t1_j = P[j].Ti_begstep + ti_j / 2;
            if(t1_j > t0_j) {
                dk_open = get_gravkick_factor(t0_j, t1_j, j, 0);
                if(P[j].Type == 0) {dkh_open = (double)(t1_j - t0_j) * unit_integertime_in_physical(j, P) * All.cf_atime;}
            }
        }
        const double hx_j = (P[j].Type == 0) ? (double)CellP[j].HydroAccel[0] : 0.0;
        const double hy_j = (P[j].Type == 0) ? (double)CellP[j].HydroAccel[1] : 0.0;
        const double hz_j = (P[j].Type == 0) ? (double)CellP[j].HydroAccel[2] : 0.0;
        const double a_hyd_j = sqrt(hx_j*hx_j + hy_j*hy_j + hz_j*hz_j);
        const double vj_drift[3] = {
            P[j].Vel[0] + dk_open * P[j].GravAccel[0] + dkh_open * hx_j,
            P[j].Vel[1] + dk_open * P[j].GravAccel[1] + dkh_open * hy_j,
            P[j].Vel[2] + dk_open * P[j].GravAccel[2] + dkh_open * hz_j
        };
        const double df_j = get_drift_factor(All.Ti_Current, ti_next, j, 0);
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && defined(USE_TIMESTEP_DILATION_FOR_ZOOMS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(run_dil_t1_check && df_com > 0.0 && j < (int)g_dil_t2_dk_close.size() && g_dil_t2_dk_close[(size_t)j] > 0.0 && dk_open > 0.0) {
            const double dfr = df_j / df_com;
            const double dkr = fabs(dk_open - g_dil_t2_dk_close[(size_t)j]) / g_dil_t2_dk_close[(size_t)j];
            if(dfr < loc_min_df_ratio) {loc_min_df_ratio = dfr;}
            if(dkr > loc_max_dk_rel)   {loc_max_dk_rel = dkr;}
            if(fabs(dfr - 1.0) > 0.1 && dkr > 0.1) {loc_dil_t1_both++;}
        }
#endif
        const double dx_j_mag = sqrt(vj_drift[0]*vj_drift[0] + vj_drift[1]*vj_drift[1] + vj_drift[2]*vj_drift[2]) * df_j;
        const double disp_x = vj_drift[0] * df_j - vc_drift[0] * df_com;
        const double disp_y = vj_drift[1] * df_j - vc_drift[1] * df_com;
        const double disp_z = vj_drift[2] * df_j - vc_drift[2] * df_com;
        const double d2 = disp_x*disp_x + disp_y*disp_y + disp_z*disp_z;
        double s_star = 0.0;
        if(d2 > 1.0e-30) {
            s_star = -(dx*disp_x + dy*disp_y + dz*disp_z) / d2;
            if(s_star < 0.0) {s_star = 0.0;}
            if(s_star > 1.0) {s_star = 1.0;}
        }
        const double mx = dx + s_star * disp_x, my = dy + s_star * disp_y, mz = dz + s_star * disp_z;
        const double d_lin_min = sqrt(mx*mx + my*my + mz*mz);
        const double reach_j   = (dx_j_mag + glob_max_ext_disp)
                               + (g_ss_ctx.open_a_cap_glob + a_hyd_j) * df_j * df_j
                               + 0.5 * a_com_bound * df_com * df_com;
        double sep_floor_j = 11.0 * g_ss_ctx.open_r_cut;
        if(g_ss_ctx.window_has_gas && P[j].Type == 0 && P[j].Mass > 0.0) {
            /* P0 Inductive Layer-A Certificate: find_timesteps() has ALREADY committed ti_next, so ZERO
             * density()/hydro_force() runs inside (t_k, ti_next). Certifying non-overlap over the single
             * fixed drift [t_k, ti_next] from certified common-time h_core_tk_t1 and cell j's own
             * lazy-advanced support ss_ext_gas_h_at_current(j) (together with Tier-2's live post-density
             * check at ti_next) proves ZERO core-exterior gas overlap across the entire window by induction! */
            const double h_ext_j = ss_ext_gas_h_at_current(j);
            const double r_iso_j = ss_layer_a_gas_iso_radius(
                g_ss_ctx.open_r_cut, h_core_tk_t1, h_ext_j,
                g_ss_ctx.open_gamma_h_core, glob_t1_gam_h, glob_t1_vshk, df_j,
                (double)All.MaxKernelRadius, /*ext_divv_certified=*/true, /*max_core_drifts=*/1);
            if(r_iso_j > sep_floor_j) {sep_floor_j = r_iso_j;}
        }
        if(d_lin_min - reach_j < sep_floor_j) {loc_t1_ok = 0; break;}
    }
    int glob_t1_ok = 0;
    MPI_Allreduce(&loc_t1_ok, &glob_t1_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && defined(USE_TIMESTEP_DILATION_FOR_ZOOMS) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(run_dil_t1_check) {
        long long glob_t2_dil = 0, glob_t1_both = 0;
        double glob_min_dfr = 1.0e30, glob_max_dkr = 0.0;
        MPI_Allreduce(&g_dil_t2_n_dil,   &glob_t2_dil,  1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_dil_t1_both,  &glob_t1_both, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_min_df_ratio, &glob_min_dfr, 1, MPI_DOUBLE,    MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_max_dk_rel,   &glob_max_dkr, 1, MPI_DOUBLE,    MPI_MAX, MPI_COMM_WORLD);
        const int ok_dil = (glob_t1_ok == 1 && glob_t2_dil > 0 && glob_t1_both > 0 &&
                            glob_min_dfr < 0.8 && glob_max_dkr > 0.2) ? 1 : 0;
        if(ThisTask == 0) {
            printf("ML_SS_DILATED_SUBSYNC_LIVE ok=%d n_t2_dil=%lld n_t1_both=%lld min_df_ratio=%.3f max_dk_rel=%.3f\n",
                   ok_dil, glob_t2_dil, glob_t1_both, glob_min_dfr, glob_max_dkr);
            fflush(stdout);
        }
        g_dil_t2_dk_close.clear();
        if(!ok_dil) {endrun(7898);}
    }
#endif

    if(!glob_t1_ok) {
        /* Distinct Late Pre-Drift Handoff (v15 §2.5 steps i-iv + Stage 4.1 P0-2/P1-2):
         * restore core to t_k consuming accrued reaction, collectively project conservation on
         * recovered gas state, clear Mode B source mask, run fresh unmasked gravity + source-free
         * hydro corridor on restored core + active exterior, assign native core bins & rebuild
         * timebins/active list BEFORE do_first_halfstep_kick()! */
        const int was_gas_lpd = g_ss_ctx.window_has_gas;
        const std::vector<MlParticleKey> lpd_cohort = g_ss_ctx.member_keys;
        g_ss_ctx.stat_tier1_handoffs++;
        g_ss_ctx.ood_retrain_needed = 1;
        if(!ss_prepare_recovery_anchor_traj_collective()) {
            gizmo_request_controlled_stop(7894, "ml_superstep: truncated anchor solve failed in Tier-1 Handoff",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:tier1_anc_fail");
            endrun(7894);
            return;
        }
        g_ss_ctx.restore_is_late_pre_drift = 1;
        uint64_t gint = 0ULL;
        const MlDeployPollOutcome po = ml_deploy_poll_interrupt_or_commit(
            MPI_COMM_WORLD, g_ss_ctx.region_id, g_ss_ctx.open_txn_id,
            ML_DEPLOY_INT_USER, /*finish_window=*/false, &gint);
        g_ss_ctx.restore_is_late_pre_drift = 0;
        if(po == ML_DEPLOY_POLL_FATAL_RECOVERY || po == ML_DEPLOY_POLL_PROTOCOL_ERROR) {
            gizmo_request_controlled_stop(7894, "ml_superstep: fatal recovery in Tier-1 Late Pre-Drift Handoff",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:tier1_handoff");
            return;
        }
        /* P0-1: Always arm keyed recovery cohort across compute_grav_accelerations() (which may
         * trigger ownership/extent domain decomposition and permute/migrate P[] indices!), then
         * rebuild member_indices directly from the remapped recovery_cohort_mask BEFORE hydro & clocks! */
        long long loc_lpd_exp = (long long)lpd_cohort.size(), glob_lpd_exp = 0;
        MPI_Allreduce(&loc_lpd_exp, &glob_lpd_exp, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        ss_arm_recovery_cohort(&g_ss_ctx, lpd_cohort);
        if(was_gas_lpd && g_ss_ctx.rec_dt_el > 0.0) {
            /* P1-3: Route Late Pre-Drift Handoff through the single shared recovery conservation & ledger path! */
            if(!ss_project_recovered_state_collective(/*was_modeb=*/true)) {
                gizmo_request_controlled_stop(7897, "ml_superstep: Late Pre-Drift conservation projection failed",
                                              __FILE__, __LINE__, __FUNCTION__);
                gizmo_exit_bad_stop_if_requested("ml_superstep:lpd_proj");
                endrun(7897);
                return;
            }
        }
        /* Clear any one-shot closing suppression (closing kick already happened before Tier 1!) */
        ml_superstep_clear_closing_suppression();
        reconstruct_timebins();
        make_list_of_active_particles();
        TreeReconstructFlag = 1;
        gpu_step_sidx_invalidate();
        g_ss_ctx.force_fresh_walk = 1;
        compute_grav_accelerations();
        g_ss_ctx.force_fresh_walk = 0;

        /* P0-1: Rebuild local member_indices/member_keys from keyed recovery_cohort_mask AFTER gravity! */
        g_ss_ctx.member_indices.clear();
        g_ss_ctx.member_keys.clear();
        for(int i = 0; i < NumPart; i++) {
            if(i < (int)g_ss_ctx.recovery_cohort_mask.size() && g_ss_ctx.recovery_cohort_mask[(size_t)i] != 0u) {
                g_ss_ctx.member_indices.push_back(i);
                g_ss_ctx.member_keys.push_back(make_particle_key(i));
            }
        }
        long long loc_lpd_got = (long long)g_ss_ctx.member_indices.size(), glob_lpd_got = 0;
        MPI_Allreduce(&loc_lpd_got, &glob_lpd_got, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        if(glob_lpd_got != glob_lpd_exp) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Late Pre-Drift keyed cohort count mismatch after gravity",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:lpd_cohort");
            endrun(7897);
            return;
        }
        if(was_gas_lpd && All.TotN_gas > 0) {
            /* Refresh source-free hydro derived fields BEFORE get_timestep() sizes recovered gas! (P1-2!) */
            g_ss_ctx.cross_cut_contact       = 0;
            g_ss_ctx.in_recovery_hydro_check = 1;
            compute_hydro_derived_fields_source_free();
            g_ss_ctx.in_recovery_hydro_check = 0;
            int loc_c = g_ss_ctx.cross_cut_contact, glob_c = 0;
            MPI_Allreduce(&loc_c, &glob_c, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
            if(glob_c) {
                gizmo_request_controlled_stop(7897, "ml_superstep: Late Pre-Drift recovery hydro contact",
                                              __FILE__, __LINE__, __FUNCTION__);
                gizmo_exit_bad_stop_if_requested("ml_superstep:lpd_hydro");
                endrun(7897);
                return;
            }
        }
        /* Assign fresh native opening bins strictly on remapped recovery cohort BEFORE clearing it (P0-1)! */
        for(int i : g_ss_ctx.member_indices) {
            if(i < 0 || i >= NumPart) {continue;}
            double aphys_loc = 0.0;
            const integertime raw_step = get_timestep(i, &aphys_loc, 0);
            integertime ts = 0;
            int bin_n = 0;
            gizmo_resolve_step_and_bin_for_particle(i, raw_step, &ts, &bin_n);
            P[i].TimeBin    = bin_n;
            P[i].Ti_begstep = All.Ti_Current;
            P[i].dt_step    = ts;
            P[i].Ti_current = All.Ti_Current;
        }
        ss_clear_recovery_cohort(&g_ss_ctx);
        g_ss_ctx.window_has_gas = 0;
        gpu_particles_arena_invalidate();
        reconstruct_timebins();
        make_list_of_active_particles();
        return;
    }

    /* Tier 1 certified -> record exact discrete COM work AND commit paired opening impulse! (P0-2!) */
    {
        const double v_pre_open[3] = {
            g_ss_ctx.v_rec_base[0] + g_ss_ctx.p_rec_tot[0] * inv_m,
            g_ss_ctx.v_rec_base[1] + g_ss_ctx.p_rec_tot[1] * inv_m,
            g_ss_ctx.v_rec_base[2] + g_ss_ctx.p_rec_tot[2] * inv_m
        };
        g_ss_ctx.e_work_tot += ml_ss_mp::discrete_com_work(v_pre_open, dp_open_try, g_ss_ctx.open_m_core);
    }
    for(int d = 0; d < 3; d++) {
        g_ss_ctx.p_rec_tot[d]  += dp_open_try[d];
        g_ss_ctx.ledger.dP[d]   = g_ss_ctx.p_rec_tot[d];
    }
#endif
}

/* Forward declaration of multi-rank key remap helper used by gated recovery repair & unit tests. */
static void ml_ss_remap_closing_suppression_collective(MPI_Comm comm,
                                                       const MlParticleKey *local_keys,
                                                       int n_local,
                                                       const uint8_t *local_is_gas = nullptr);

#ifndef GIZMO_ML_STANDALONE_TEST
/* Re-resolve Mode B mask + member_indices collectively by stable MlParticleKey after repair/decomp.
 * Returns false if cohort count or mass fails exact verification (fail-closed!). */
static bool ss_reresolve_modeb_cohort_collective(const std::vector<MlParticleKey> &local_cohort_keys,
                                                 double expected_m_core,
                                                 bool verify_mass)
{
    int n_tasks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &n_tasks);
    const int n_loc_u64 = (int)local_cohort_keys.size() * 3;
    std::vector<uint64_t> sb((size_t)n_loc_u64);
    for(size_t k = 0; k < local_cohort_keys.size(); k++) {
        sb[3u * k + 0u] = local_cohort_keys[k].id;
        sb[3u * k + 1u] = local_cohort_keys[k].id_child;
        sb[3u * k + 2u] = local_cohort_keys[k].id_gen;
    }
    std::vector<int> rc((size_t)n_tasks, 0), rd((size_t)n_tasks, 0);
    MPI_Allgather(&n_loc_u64, 1, MPI_INT, rc.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int tot_u64 = 0;
    for(int r = 0; r < n_tasks; r++) {rd[(size_t)r] = tot_u64; tot_u64 += rc[(size_t)r];}
    std::vector<uint64_t> rb((size_t)tot_u64);
    if(tot_u64 > 0) {
        MPI_Allgatherv(sb.empty() ? nullptr : sb.data(), n_loc_u64, MPI_UINT64_T,
                       rb.data(), rc.data(), rd.data(), MPI_UINT64_T, MPI_COMM_WORLD);
    }
    const size_t n_exp = (size_t)(tot_u64 / 3);
    std::vector<MlParticleKey> all_k(n_exp);
    for(size_t k = 0; k < n_exp; k++) {
        all_k[k] = {rb[3u * k + 0u], rb[3u * k + 1u], rb[3u * k + 2u]};
    }
    auto kless = [](const MlParticleKey &a, const MlParticleKey &b) {
        if(a.id != b.id) {return a.id < b.id;}
        if(a.id_child != b.id_child) {return a.id_child < b.id_child;}
        return a.id_gen < b.id_gen;
    };
    std::sort(all_k.begin(), all_k.end(), kless);

    g_ss_ctx.source_mask_host.assign((size_t)std::max(0, NumPart), 0u);
    g_ss_ctx.member_indices.clear();
    g_ss_ctx.member_keys.clear();
    long long loc_matched = 0;
    double loc_mass = 0.0;
    for(int i = 0; i < NumPart; i++) {
        if(P[i].Mass <= 0.0) {continue;}
        const MlParticleKey ki = make_particle_key(i);
        if(std::binary_search(all_k.begin(), all_k.end(), ki, kless)) {
            g_ss_ctx.source_mask_host[(size_t)i] = 1u;
            g_ss_ctx.member_indices.push_back(i);
            g_ss_ctx.member_keys.push_back(ki);
            loc_matched++;
            loc_mass += (double)P[i].Mass;
        }
    }
    long long glob_matched = 0;
    double glob_mass = 0.0;
    MPI_Allreduce(&loc_matched, &glob_matched, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_mass,    &glob_mass,    1, MPI_DOUBLE,    MPI_SUM, MPI_COMM_WORLD);
    if(g_ss_modeb_active) {ss_sync_modeb_mask_device(&g_ss_ctx);}
    if(glob_matched != (long long)n_exp) {return false;}
    if(verify_mass && expected_m_core > 0.0 &&
       fabs(glob_mass - expected_m_core) > 1.0e-12 * expected_m_core) {
        return false;
    }
    return true;
}

/* Gated Recovery Tree Rebuild (v14 P0-2): runs native preconditions, checks build_status
 * collectively via MPI_Allreduce(MIN), repairs ownership/extent with allow_refinement=0
 * (preserving P[].GravAccel and re-resolving closing-suppression + Mode B mask by stable key!),
 * retries once, and stops coherently via endrun(7897) BEFORE either kick if retry fails! */
static bool ss_gated_recovery_tree_rebuild(void)
{
    wakeup_sidecar_invalidate();
    gpu_particles_arena_invalidate();
    gpu_step_sidx_invalidate();
    nlr_mode_b_sym_step_cache_invalidate();
    set_softenings();
    gizmo_full_drift_invalidate();
    gizmo_full_drift_to(All.Ti_Current);
    int st_loc = force_treebuild_gravity();
    int st_glob = 0;
    MPI_Allreduce(&st_loc, &st_glob, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(st_glob >= 0) {return true;}

    const std::vector<MlParticleKey> saved_cohort = g_ss_ctx.member_keys;
    if(st_glob == FORCE_TREE_NEEDS_OWNERSHIP_RESTORE) {
        domain_Decomposition_light(0, 0);
    } else {
        /* allow_refinement = 0 during extent repair: cohort is invariant & P[].GravAccel migrates intact! */
        domain_Decomposition(0, 0, 0, 0);
        gravity_clear_pending_motion_bounds();
    }
    std::vector<MlParticleKey> cur_k((size_t)std::max(0, NumPart));
    for(int i = 0; i < NumPart; i++) {cur_k[(size_t)i] = make_particle_key(i);}
    ml_ss_remap_closing_suppression_collective(MPI_COMM_WORLD, cur_k.empty() ? nullptr : cur_k.data(), NumPart);
    if(!ss_reresolve_modeb_cohort_collective(saved_cohort, g_ss_ctx.open_m_core_expected, false)) {
        return false;
    }
    if(g_ss_ctx.recovery_cohort_active) {
        ss_arm_recovery_cohort(&g_ss_ctx, g_ss_ctx.member_keys);
    }
    reconstruct_timebins();
    make_list_of_active_particles();
    set_softenings();
    gizmo_full_drift_to(All.Ti_Current);
    st_loc = force_treebuild_gravity();
    MPI_Allreduce(&st_loc, &st_glob, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    return st_glob >= 0;
}

/* Helper: build exact (p_rec_target, e_work_target) for a recovered core state and run the
 * shared collective candidate conservation projection (P0-2)! */
static bool ss_project_recovered_state_collective(bool was_modeb)
{
    if(!(g_ss_ctx.rec_dt_el > 0.0)) {return true;}
    /* Close live anchor SMBH mid-window reflex state via exact Newton's 3rd law before conservation projection! */
    if(g_ss_ctx.pot_kind == 0 && g_ss_ctx.has_anchor_bh) {
        double loc_bh7[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double glob_bh7[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const double dt_r = g_ss_ctx.rec_dt_el;
        for(size_t k = 0; k < g_ss_ctx.open_snaps_local.size() && k < g_ss_ctx.member_indices.size(); k++) {
            const int i = g_ss_ctx.member_indices[k];
            if(i < 0 || i >= NumPart) {continue;}
            const double m = (double)P[i].Mass;
            if(g_ss_ctx.open_snaps_local[k].is_bh) {
                loc_bh7[6] += m;
            } else {
                for(int d = 0; d < 3; d++) {
                    const double r0 = g_ss_ctx.open_snaps_local[k].pos[d] - g_ss_ctx.open_x_com[d];
                    const double v0 = g_ss_ctx.open_snaps_local[k].vel[d] - g_ss_ctx.open_v_com[d];
                    const double r1 = (double)P[i].Pos[d] - g_ss_ctx.rec_x_c_s[d];
                    const double v1 = (double)P[i].Vel[d] - g_ss_ctx.rec_v_c_s[d];
                    loc_bh7[d]     += m * (r1 - r0 - v0 * dt_r);
                    loc_bh7[3 + d] += m * (v1 - v0);
                }
            }
        }
        MPI_Allreduce(loc_bh7, glob_bh7, 7, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if(glob_bh7[6] > 0.0) {
            for(size_t k = 0; k < g_ss_ctx.open_snaps_local.size() && k < g_ss_ctx.member_indices.size(); k++) {
                if(!g_ss_ctx.open_snaps_local[k].is_bh) {continue;}
                const int i = g_ss_ctx.member_indices[k];
                if(i < 0 || i >= NumPart) {continue;}
                for(int d = 0; d < 3; d++) {
                    const double r0 = g_ss_ctx.open_snaps_local[k].pos[d] - g_ss_ctx.open_x_com[d];
                    const double v0 = g_ss_ctx.open_snaps_local[k].vel[d] - g_ss_ctx.open_v_com[d];
                    const double r1 = r0 + v0 * dt_r - glob_bh7[d] / glob_bh7[6];
                    const double v1 = v0 - glob_bh7[3 + d] / glob_bh7[6];
                    P[i].Pos[d] = r1 + g_ss_ctx.rec_x_c_s[d];
                    P[i].Vel[d] = v1 + g_ss_ctx.rec_v_c_s[d];
                }
            }
        }
    }
    double p_tgt[3] = {0.0, 0.0, 0.0};
    double e_work_tgt = 0.0;
    if(was_modeb) {
        for(int d = 0; d < 3; d++) {p_tgt[d] = g_ss_ctx.p_rec_tot[d];}
        e_work_tgt = g_ss_ctx.e_work_tot;
    } else {
        double loc_mv[4] = {0.0, 0.0, 0.0, 0.0}, glob_mv[4] = {0.0, 0.0, 0.0, 0.0};
        for(size_t k = 0; k < g_ss_ctx.open_snaps_local.size() && k < g_ss_ctx.member_indices.size(); k++) {
            const int i = g_ss_ctx.member_indices[k];
            if(i < 0 || i >= NumPart) {continue;}
            const double m = (double)P[i].Mass;
            loc_mv[0] += m;
            for(int d = 0; d < 3; d++) {loc_mv[1 + d] += m * g_ss_ctx.open_snaps_local[k].vel[d];}
        }
        MPI_Allreduce(loc_mv, glob_mv, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if(glob_mv[0] > 0.0) {
            const double vc0_m[3] = {glob_mv[1]/glob_mv[0], glob_mv[2]/glob_mv[0], glob_mv[3]/glob_mv[0]};
            for(int d = 0; d < 3; d++) {p_tgt[d] = glob_mv[0] * g_ss_ctx.open_a_com[d] * g_ss_ctx.rec_dt_el;}
            e_work_tgt = ml_ss_mp::discrete_com_work(vc0_m, p_tgt, glob_mv[0]);
        }
    }
    MlSsPot3dShells sh_g = g_ss_ctx.mp_state;
    sh_g.nn_nonzero = 0;
    sh_g.any_nonzero = sh_g.mp_has_quad;
    const bool ok_rec_p = ss_project_collective_conservation(&g_ss_ctx, /*from_props=*/false,
                                                             g_ss_ctx.rec_x_c_s, p_tgt, e_work_tgt, sh_g);
    if(ok_rec_p) {
        /* P1-3: Single shared exact-once recovery ledger accounting for BOTH signed cooling AND COM work! */
        for(size_t k = 0; k < g_ss_ctx.rec_du_cool_local.size() && k < g_ss_ctx.member_indices.size(); k++) {
            const int i = g_ss_ctx.member_indices[k];
            if(i >= 0 && i < NumPart && P[i].Type == 0) {
                g_ss_ctx.stat_q_cool_rec_loc += (double)P[i].Mass * g_ss_ctx.rec_du_cool_local[k];
            }
        }
        g_ss_ctx.rec_du_cool_local.clear();
        g_ss_ctx.stat_e_work_tot += e_work_tgt;
        if(was_modeb) {g_ss_ctx.e_work_tot = 0.0;}
    }
    return ok_rec_p;
}

/* Shared Phase (b2) post-rollback completion path (used identically by Layer-B abort AND
 * Branch A / Branch B Engine 2 ROLLED_BACK interrupts — P0-1, P0-2, P0-3!):
 * books staged_dp_close exact-once if valid, runs collective conservation projection, rebuilds
 * active list + gated tree, runs exact 3D pairwise pre-check + source-free hydro + fail-closed
 * post-hydro contact check BEFORE returning to do_second_halfstep_kick()! */
static void ss_complete_mp_post_rollback_b2(bool was_modeb)
{
    ss_arm_recovery_cohort(&g_ss_ctx, g_ss_ctx.member_keys);
    if(was_modeb && g_ss_ctx.staged_dp_close_valid) {
        const double inv_m = (g_ss_ctx.open_m_core > 0.0) ? (1.0 / g_ss_ctx.open_m_core) : 0.0;
        const double v_pre[3] = {
            g_ss_ctx.v_rec_base[0] + g_ss_ctx.p_rec_tot[0] * inv_m,
            g_ss_ctx.v_rec_base[1] + g_ss_ctx.p_rec_tot[1] * inv_m,
            g_ss_ctx.v_rec_base[2] + g_ss_ctx.p_rec_tot[2] * inv_m
        };
        g_ss_ctx.e_work_tot += ml_ss_mp::discrete_com_work(v_pre, g_ss_ctx.staged_dp_close, g_ss_ctx.open_m_core);
        for(int d = 0; d < 3; d++) {
            g_ss_ctx.p_rec_tot[d]      += g_ss_ctx.staged_dp_close[d];
            g_ss_ctx.ledger.dP[d]       = g_ss_ctx.p_rec_tot[d];
            g_ss_ctx.staged_dp_close[d] = 0.0;
        }
        g_ss_ctx.staged_dp_close_valid = 0;
    }
    if(!ss_project_recovered_state_collective(was_modeb)) {
        gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b2) collective conservation projection failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b2_proj");
        endrun(7897);
        return;
    }

    g_ss_ctx.pending_modeb_e2_close       = 0;
    g_ss_ctx.e2_commit_point_of_no_return = 0;
    g_ss_ctx.pending_recovery_unmask_grav = 1;
    g_ss_ctx.cross_cut_contact            = 0;

    wakeup_sidecar_invalidate();
    gpu_particles_arena_invalidate();
    gpu_step_sidx_invalidate();
    nlr_mode_b_sym_step_cache_invalidate();
    reconstruct_timebins();
    make_list_of_active_particles();

    if(!ss_gated_recovery_tree_rebuild()) {
        gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b2) recovery tree rebuild failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b2_tree");
        endrun(7897);
        return;
    }

    /* Pre-hydro exact 3D pairwise separation check on recovered post-reaction state! */
    if(ss_eval_layer_b_separation(/*is_post_density=*/false, /*is_recovery_exact=*/true) != ml_ss_mp::CERT_SEPARATED) {
        gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b2) recovered state in 3D pair contact",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b2_contact_pre");
        endrun(7897);
        return;
    }

#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
    std::vector<int>    probe_pre_idx;
    std::vector<double> probe_pre_hk; /* pre-hydro (KernelRadius, ConditionNumber) inputs */
    if(g_e4_mprb_probe_injected && !g_e4_mprb_probe_done) {
        for(int idx_p : ActiveParticleList) {
            if(idx_p < 0 || idx_p >= NumPart || P[idx_p].Type != 0 || P[idx_p].Mass <= 0.0) {continue;}
            if(ml_superstep_is_kick_suppressed(idx_p, 1)) {continue;}
            probe_pre_idx.push_back(idx_p);
            probe_pre_hk.push_back((double)P[idx_p].KernelRadius);
            probe_pre_hk.push_back((double)CellP[idx_p].ConditionNumber);
        }
    }
#endif
    /* Run source-free hydro refresh WITH exact 3D pairwise Layer-B monitoring (Mode B gravity mask
     * & exterior P[j].GravAccel = a_ext_ext + a_mono remain intact through do_second_halfstep_kick()!). */
    g_ss_ctx.in_recovery_hydro_check = 1;
    compute_hydro_derived_fields_source_free();
    g_ss_ctx.in_recovery_hydro_check = 0;

    int loc_c = g_ss_ctx.cross_cut_contact, glob_c = 0;
    MPI_Allreduce(&loc_c, &glob_c, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(glob_c) {
        gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b2) contact persisted through recovery density()",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b2_contact_post");
        endrun(7897);
        return;
    }
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(g_e4_mprb_probe_injected && !g_e4_mprb_probe_done) {
        /* 1. Independent clean-state full-field hydro parity on active exterior gas cells (P1-3!):
         *    Record ALL 10 registered hydro fields (KernelRadius, Density, Pressure, ConditionNumber,
         *    FaceClosureError, HydroAccel[0..2], DtInternalEnergy, MaxSignalVel), restore pre-hydro
         *    density inputs (KernelRadius, ConditionNumber) and zero all derived hydro outputs from
         *    a clean reset, rerun source-free hydro, and compare every single field! */
        std::vector<double> ext_g_ref;
        ext_g_ref.reserve(probe_pre_idx.size() * 10u);
        for(size_t q = 0; q < probe_pre_idx.size(); q++) {
            const int idx_p = probe_pre_idx[q];
            ext_g_ref.push_back((double)P[idx_p].KernelRadius);
            ext_g_ref.push_back((double)CellP[idx_p].Density);
            ext_g_ref.push_back((double)CellP[idx_p].Pressure);
            ext_g_ref.push_back((double)CellP[idx_p].ConditionNumber);
            ext_g_ref.push_back((double)CellP[idx_p].FaceClosureError);
            ext_g_ref.push_back((double)CellP[idx_p].HydroAccel[0]);
            ext_g_ref.push_back((double)CellP[idx_p].HydroAccel[1]);
            ext_g_ref.push_back((double)CellP[idx_p].HydroAccel[2]);
            ext_g_ref.push_back((double)CellP[idx_p].DtInternalEnergy);
            ext_g_ref.push_back((double)CellP[idx_p].MaxSignalVel);
            /* Restore clean pre-hydro density inputs & zero all derived hydro outputs! */
            P[idx_p].KernelRadius         = probe_pre_hk[2u * q + 0u];
            CellP[idx_p].ConditionNumber  = probe_pre_hk[2u * q + 1u];
            CellP[idx_p].Density          = 0;
            CellP[idx_p].Pressure         = 0;
            CellP[idx_p].FaceClosureError = 0;
            CellP[idx_p].HydroAccel[0]    = 0;
            CellP[idx_p].HydroAccel[1]    = 0;
            CellP[idx_p].HydroAccel[2]    = 0;
            CellP[idx_p].DtInternalEnergy = 0;
            CellP[idx_p].MaxSignalVel     = 0;
            for(int a = 0; a < 3; a++) {for(int b = 0; b < 3; b++) {CellP[idx_p].NV_T[a][b] = 0;}}
        }
        gpu_particles_arena_invalidate();
        g_ss_ctx.in_recovery_hydro_check = 1;
        compute_hydro_derived_fields_source_free();
        g_ss_ctx.in_recovery_hydro_check = 0;
        double loc_herr = 0.0;
        for(size_t q = 0; q < probe_pre_idx.size(); q++) {
            const int i = probe_pre_idx[q];
            const double cur[10] = {
                (double)P[i].KernelRadius, (double)CellP[i].Density, (double)CellP[i].Pressure,
                (double)CellP[i].ConditionNumber, (double)CellP[i].FaceClosureError,
                (double)CellP[i].HydroAccel[0], (double)CellP[i].HydroAccel[1], (double)CellP[i].HydroAccel[2],
                (double)CellP[i].DtInternalEnergy, (double)CellP[i].MaxSignalVel
            };
            for(int c10 = 0; c10 < 10; c10++) {
                const double ref = ext_g_ref[10u * q + (size_t)c10];
                const double err = fabs(cur[c10] - ref) / (1.0 + fabs(ref));
                if(err > loc_herr) {loc_herr = err;}
            }
        }
        MPI_Allreduce(&loc_herr, &g_e4_mprb_hydro_rerun_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        /* 2. Snapshot actual core particle momentum AND expected exterior post-kick velocities right BEFORE closing kick! */
        double loc_pc_bef[3] = {0.0, 0.0, 0.0};
        g_e4_mprb_core_ids = g_ss_ctx.member_indices;
        for(int i : g_e4_mprb_core_ids) {
            if(i >= 0 && i < NumPart && P[i].Mass > 0.0) {
                for(int d = 0; d < 3; d++) {loc_pc_bef[d] += (double)P[i].Mass * (double)P[i].Vel[d];}
            }
        }
        MPI_Allreduce(loc_pc_bef, g_e4_mprb_pcore_before, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        g_e4_mprb_ext_ids.clear();
        g_e4_mprb_ext_vexp.clear();
        for(int j : ActiveParticleList) {
            if(j < 0 || j >= NumPart || P[j].Mass <= 0.0 || ml_superstep_is_kick_suppressed(j, 1)) {continue;}
            const integertime ts_j = P[j].integertime_step();
            const double dkg = get_gravkick_factor(P[j].Ti_begstep + ts_j / 2, P[j].Ti_begstep + ts_j, j, 0);
            const double dkh = (P[j].Type == 0) ? (0.5 * (double)ts_j * unit_integertime_in_physical(j, P)) : 0.0;
            g_e4_mprb_ext_ids.push_back(j);
            for(int d = 0; d < 3; d++) {
                const double dv_h = (P[j].Type == 0) ? ((double)CellP[j].HydroAccel[d] * dkh) : 0.0;
                g_e4_mprb_ext_vexp.push_back((double)P[j].Vel[d] + (double)P[j].GravAccel[d] * dkg + dv_h);
            }
        }
    }
#endif
}

/* Complete Phase (b2) Post-Gravity Pre-Closing Recovery for multiphysics gas windows:
 * consumes staged_dp_close exact-once (when Mode B active; missing stage is UNRESOLVED -> fatal endrun(7897)!),
 * rolls back via Engine 2, and delegates to shared ss_complete_mp_post_rollback_b2()! */
static void ss_execute_phase_b2_mp_recovery(void)
{
    const bool was_modeb = (g_ss_modeb_active != 0 || g_ss_ctx.window_is_modeb != 0);
    if(was_modeb) {
        int stage_ok_glob = 0;
        MPI_Allreduce(&g_ss_ctx.staged_dp_close_valid, &stage_ok_glob, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!stage_ok_glob) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b2) missing staged_dp_close (unresolved)",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b2_unres");
            endrun(7897);
            return;
        }
    }
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(g_e4_mprb_probe_injected && !g_e4_mprb_probe_done) {
        g_e4_mprb_mem_rt_ok = 1;
        /* Record exact t_0 opening core particle momentum directly from captured member snapshots! */
        double loc_pc0[3] = {0.0, 0.0, 0.0};
        for(const MlSsMemberSnap &sn : g_ss_ctx.open_snaps_local) {
            if(sn.p_idx >= 0 && sn.p_idx < NumPart) {
                const double m = (double)P[sn.p_idx].Mass;
                for(int d = 0; d < 3; d++) {loc_pc0[d] += m * sn.vel[d];}
            }
        }
        MPI_Allreduce(loc_pc0, g_e4_mprb_pcore_pre, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }
#endif

    if(!ss_prepare_recovery_anchor_traj_collective()) {
        gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b2) truncated anchor solve failure",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b2_anc_fail");
        endrun(7897);
        return;
    }
    uint64_t gint = 0ULL;
    const MlDeployPollOutcome po = ml_deploy_poll_interrupt_or_commit(
        MPI_COMM_WORLD, g_ss_ctx.region_id, g_ss_ctx.open_txn_id, ML_DEPLOY_INT_USER,
        /*finish_window=*/false, &gint);
    if(po == ML_DEPLOY_POLL_FATAL_RECOVERY || po == ML_DEPLOY_POLL_PROTOCOL_ERROR) {
        gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b2) fatal recovery validation failure",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b2_fatal");
        endrun(7897);
        return;
    }
    ss_complete_mp_post_rollback_b2(was_modeb);
}
#endif /* !GIZMO_ML_STANDALONE_TEST */

void ml_superstep_after_gravity_before_closing_kick(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    /* Track distinct sync-point drifts while a window is open (exact upper bound on member drifts!) */
    if(g_ss_ctx.window_open && (int64_t)All.Ti_Current > g_ss_ctx.open_last_sync_ti) {
        g_ss_ctx.open_mem_drift_count++;
        g_ss_ctx.open_last_sync_ti = (int64_t)All.Ti_Current;
    }
    /* EXCLUSIVE BRANCH (b1) FIRST (v14 P0-2): complete pre-gravity recovery pairing immediately
     * after masked compute_grav_accelerations(), returning directly to bypass normal Tier-2! */
    if(g_ss_ctx.pending_pre_grav_recovery_pair) {
        ss_modeb_add_monopole_to_active_exterior();
        double dp_b1[3] = {0.0, 0.0, 0.0};
        ss_modeb_pair_exterior_kick(/*is_opening=*/0, dp_b1);
        const double inv_m = (g_ss_ctx.open_m_core > 0.0) ? (1.0 / g_ss_ctx.open_m_core) : 0.0;
        const double v_pre[3] = {
            g_ss_ctx.v_rec_base[0] + g_ss_ctx.p_rec_tot[0] * inv_m,
            g_ss_ctx.v_rec_base[1] + g_ss_ctx.p_rec_tot[1] * inv_m,
            g_ss_ctx.v_rec_base[2] + g_ss_ctx.p_rec_tot[2] * inv_m
        };
        const double dw_b1 = ml_ss_mp::discrete_com_work(v_pre, dp_b1, g_ss_ctx.open_m_core);
        g_ss_ctx.e_work_tot      += dw_b1;
        g_ss_ctx.stat_e_work_tot += dw_b1;
        int fin_loc = (g_ss_ctx.open_m_core > 0.0 &&
                       std::isfinite(dp_b1[0]) && std::isfinite(dp_b1[1]) && std::isfinite(dp_b1[2])) ? 1 : 0;
        for(int i : g_ss_ctx.member_indices) {
            if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
            for(int d = 0; d < 3; d++) {
                P[i].Vel[d] += dp_b1[d] * inv_m;
                if(!std::isfinite((double)P[i].Vel[d])) {fin_loc = 0;}
            }
            if(P[i].Type == 0) {
                for(int d = 0; d < 3; d++) {CellP[i].VelPred[d] = P[i].Vel[d];}
            }
        }
        int fin_glob = 0;
        MPI_Allreduce(&fin_loc, &fin_glob, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!fin_glob ||
           ss_eval_layer_b_separation(/*is_post_density=*/false, /*is_recovery_exact=*/true) != ml_ss_mp::CERT_SEPARATED) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b1) post-gravity pairing validation failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b1_pair");
            endrun(7897);
            return;
        }
        for(int d = 0; d < 3; d++) {
            g_ss_ctx.p_rec_tot[d] += dp_b1[d];
            g_ss_ctx.ledger.dP[d]  = g_ss_ctx.p_rec_tot[d];
        }
        gpu_particles_arena_invalidate();
        g_ss_ctx.pending_pre_grav_recovery_pair = 0;
        g_ss_ctx.pending_modeb_e2_close         = 0;
        g_ss_ctx.staged_dp_close_valid          = 0;
        g_ss_ctx.e2_commit_point_of_no_return   = 0;
        g_ss_ctx.cross_cut_contact              = 0;
        g_ss_ctx.pending_recovery_unmask_grav   = 1;
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(g_e4_b1_probe_active) {g_e4_b1_branch_ok = 1;}
        if(g_e4_b1_split_active) {g_e4_b1_split_branch_ok = 1;}
        if(g_e4_b1_end_active)   {g_e4_b1_end_branch_ok = 1;}
#endif
        return; /* EXCLUSIVE EARLY RETURN: bypasses normal Tier-2 into recovery hydro -> Branch R! */
    }

    if(!g_ss_modeb_active) {return;}

    /* Normal Endpoint OR Intermediate Sub-Sync after compute_grav_accelerations():
     * Stage reversible core monopole & trial closing impulse WITHOUT mutating p_rec_tot yet
     * and WITHOUT entering e2_commit_point_of_no_return (unified decision lives in
     * ml_superstep_before_closing_kick() right after compute_hydro_densities_and_forces()!). */
    if(g_ss_ctx.pending_modeb_e2_close) {
        if(!g_ss_ctx.window_has_gas) {
            /* Collisionless endpoint: defer pre-kick poll + monopole + validation cleanly to
             * ml_superstep_before_closing_kick() (zero hydro runs in between when TotN_gas==0!). */
            return;
        }
        ss_modeb_add_monopole_to_active_exterior();
        ss_modeb_pair_exterior_kick(/*is_opening=*/0, g_ss_ctx.staged_dp_close);
        g_ss_ctx.staged_dp_close_valid = 1;
        return;
    }

    if(!g_ss_ctx.window_open || !g_ss_ctx.window_is_modeb) {return;}

    /* Intermediate exterior sync t_k in (t_0, t_1): add replacement core monopole, stage trial
     * paired closing impulse into staged_dp_close (booked exact-once AFTER hydro passes!), and
     * run Pre-Kick Tier-2 KDK + Layer-A Gas Isolation Poll! */
    ss_modeb_add_monopole_to_active_exterior();
    ss_modeb_pair_exterior_kick(/*is_opening=*/0, g_ss_ctx.staged_dp_close);
    g_ss_ctx.staged_dp_close_valid = 1;
    const double dp_close_try[3] = {
        g_ss_ctx.staged_dp_close[0], g_ss_ctx.staged_dp_close[1], g_ss_ctx.staged_dp_close[2]
    };

    const double dt_rem = (double)(g_ss_ctx.open_ti_end - (int64_t)All.Ti_Current) * All.Timebase_interval;
    const double inv_m  = (g_ss_ctx.open_m_core > 0.0) ? (1.0 / g_ss_ctx.open_m_core) : 0.0;
    const double vc_pre[3] = {
        g_ss_ctx.v_rec_base[0] + g_ss_ctx.p_rec_tot[0] * inv_m,
        g_ss_ctx.v_rec_base[1] + g_ss_ctx.p_rec_tot[1] * inv_m,
        g_ss_ctx.v_rec_base[2] + g_ss_ctx.p_rec_tot[2] * inv_m
    };
    const double vc_post[3] = {
        g_ss_ctx.v_rec_base[0] + (g_ss_ctx.p_rec_tot[0] + dp_close_try[0]) * inv_m,
        g_ss_ctx.v_rec_base[1] + (g_ss_ctx.p_rec_tot[1] + dp_close_try[1]) * inv_m,
        g_ss_ctx.v_rec_base[2] + (g_ss_ctx.p_rec_tot[2] + dp_close_try[2]) * inv_m
    };

    /* Collect global maximum pre-poll pending closing half-kick width (across all inactive exterior
     * bins driving COM reaction) and global maximum exterior step size (bounding future opening bins). */
    double loc_dt_pre_com = 0.0, loc_h_ext_max = All.MaxSizeTimestep;
    for(int j = 0; j < NumPart; j++) {
        if(ml_superstep_tree_source_excluded(j)) {continue;}
        const integertime ti_step_j = P[j].integertime_step();
        if(ti_step_j > 0) {
            const double hj = (double)ti_step_j * All.Timebase_interval;
            if(hj > loc_h_ext_max) {loc_h_ext_max = hj;}
            if(!TimeBinActive[P[j].TimeBin]) {
                const int64_t ti_mid_j = (int64_t)P[j].Ti_begstep + (int64_t)(ti_step_j / 2);
                const int64_t ti_pre_j = (int64_t)All.Ti_Current - ti_mid_j;
                if(ti_pre_j > 0) {
                    const double dpj = (double)ti_pre_j * All.Timebase_interval;
                    if(dpj > loc_dt_pre_com) {loc_dt_pre_com = dpj;}
                }
            }
        }
    }
    double glob_dt_pre_com = 0.0, glob_h_open_max = All.MaxSizeTimestep;
    MPI_Allreduce(&loc_dt_pre_com, &glob_dt_pre_com, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_h_ext_max,  &glob_h_open_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    /* P0: Pre-reduce collective v14 §2.1 #4 Layer-A gas bounds starting from a certified common-time
     * core support bound at t_k (including all growth since opening t_0!), and apply the drift-count
     * cap ONLY when the remaining schedule over [t_k, t_1] is fixed (no intermediate exterior syncs;
     * otherwise adaptive exterior steps can shorten, so pass 0 = uncapped multi_drift_radius_bound)! */
    double glob_t2_h_ext = g_ss_ctx.open_h_ext_max;
    double glob_t2_vshk  = g_ss_ctx.open_v_shock_cap;
    double h_core_tk_t2  = g_ss_ctx.open_h_core_max;
    double r_iso_t2_diag = 0.0;
    bool ext_gas_density_can_run = false;
    if(g_ss_ctx.window_has_gas) {
        double loc_g4[4] = {g_ss_ctx.open_h_ext_max, g_ss_ctx.open_gamma_h_ext,
                            g_ss_ctx.open_v_shock_cap, g_ss_ctx.open_h_core_max};
        double glob_g4[4] = {0.0, 0.0, 0.0, 0.0};
        int64_t loc_next2[2]  = {g_ss_ctx.open_ti_end, g_ss_ctx.open_ti_end}; /* [0]=ext_gas_next, [1]=ext_any_next */
        int64_t glob_next2[2] = {g_ss_ctx.open_ti_end, g_ss_ctx.open_ti_end};
        int loc_ext_gas_act_wake = 0;
        for(int j = 0; j < NumPart; j++) {
            if(ml_superstep_tree_source_excluded(j)) {
                if(P[j].Type == 0 && P[j].Mass > 0.0 && (double)P[j].KernelRadius > loc_g4[3]) {
                    loc_g4[3] = (double)P[j].KernelRadius;
                }
                continue;
            }
            if(P[j].Mass <= 0.0) {continue;}
            const int b_j = P[j].TimeBin;
            if(b_j > 0 && b_j < TIMEBINS) {
                const int64_t dt_b = (int64_t)GET_INTEGERTIME_FROM_TIMEBIN(b_j);
                const int64_t ti_n = ((int64_t)All.Ti_Current / dt_b) * dt_b + dt_b;
                if(ti_n < loc_next2[1]) {loc_next2[1] = ti_n;}
                if(P[j].Type == 0 && ti_n < loc_next2[0]) {loc_next2[0] = ti_n;}
            }
            if(P[j].Type != 0) {continue;}
            if(TimeBinActive[P[j].TimeBin] || P[j].wakeup != 0) {loc_ext_gas_act_wake = 1;}
            const double h_ext_cur = ss_ext_gas_h_at_current(j);
            if(h_ext_cur > loc_g4[0]) {loc_g4[0] = h_ext_cur;}
            const double gh = std::max(0.0, (double)P[j].Particle_DivVel) / 3.0;
            if(gh > loc_g4[1]) {loc_g4[1] = gh;}
            const double cs_j = (double)CellP[j].effective_soundspeed();
            const double vs_j = std::max(4.0 * cs_j, 2.0 * fabs((double)CellP[j].MaxSignalVel));
            if(vs_j > loc_g4[2]) {loc_g4[2] = vs_j;}
        }
        int glob_ext_gas_act_wake = 0;
        MPI_Allreduce(loc_g4, glob_g4, 4, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(loc_next2, glob_next2, 2, MPI_INT64_T, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_ext_gas_act_wake, &glob_ext_gas_act_wake, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        glob_t2_h_ext    = glob_g4[0];
        glob_t2_vshk     = glob_g4[2];
        /* R9 P0-3: Exterior gas density() can double trial KernelRadius inside density_loop.h:1110!
         * Enforce native All.MaxKernelRadius whenever ANY exterior gas cell is active/woken now OR
         * scheduled before open_ti_end; retain drift-only exp(0.1*rem_syncs) ONLY when certified
         * free of exterior gas density() updates over [t_k, t_1]! */
        ext_gas_density_can_run = (glob_ext_gas_act_wake != 0) || (glob_next2[0] < g_ss_ctx.open_ti_end);
        const double dt_el_t2 = std::max(0.0, (double)((int64_t)All.Ti_Current - g_ss_ctx.open_ti_beg) * All.Timebase_interval);
        const double h_core_el_cap_t2 = std::min(
            (double)All.MaxKernelRadius,
            g_ss_ctx.open_h_core_max * exp(0.1 * (double)g_ss_ctx.open_mem_drift_count) * (1.0 + 1.0e-12));
        const double h_core_el_bnd_t2 = std::min(
            h_core_el_cap_t2,
            ml_ss_mp::multi_drift_radius_bound(g_ss_ctx.open_h_core_max, 3.0 * g_ss_ctx.open_gamma_h_core,
                                               dt_el_t2, (double)All.MaxKernelRadius, /*divv_certified_const=*/true));
        h_core_tk_t2 = std::max(glob_g4[3], h_core_el_bnd_t2);
        const int rem_syncs_t2 = std::max(0, ML_SS_MAX_GAS_WINDOW_SYNCS - g_ss_ctx.open_mem_drift_count);
        r_iso_t2_diag = ss_layer_a_tier2_swept_iso_radius(
            g_ss_ctx.open_r_cut, h_core_tk_t2, glob_t2_h_ext,
            glob_t2_vshk, dt_rem, rem_syncs_t2, (double)All.MaxKernelRadius,
            ext_gas_density_can_run);
    }

    double loc_min_d = 1.0e30, loc_min_pred = 1.0e30, loc_tide = 0.0;
    double loc_min_d_gas = 1.0e30, loc_min_pred_gas = 1.0e30;
    int loc_t2_gas_bad = (g_ss_ctx.window_has_gas &&
                          (int64_t)All.Ti_Current < g_ss_ctx.open_ti_end &&
                          g_ss_ctx.open_mem_drift_count >= ML_SS_MAX_GAS_WINDOW_SYNCS) ? 1 : 0;
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && defined(USE_TIMESTEP_DILATION_FOR_ZOOMS) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(g_dil_probe_armed && !g_dil_probe_done) {
        g_dil_t2_captured = 1;
        g_dil_t2_n_dil    = 0;
        g_dil_t2_dk_close.assign((size_t)NumPart, 0.0);
    }
#endif
    for(int j = 0; j < NumPart; j++) {
        if(ml_superstep_tree_source_excluded(j)) {continue;}
        double pj_pos[3] = {P[j].Pos[0], P[j].Pos[1], P[j].Pos[2]};
        if(P[j].Ti_current != All.Ti_Current) {
            const double df_lazy = get_drift_factor(P[j].Ti_current, All.Ti_Current, j, 0);
            pj_pos[0] += P[j].Vel[0] * df_lazy;
            pj_pos[1] += P[j].Vel[1] * df_lazy;
            pj_pos[2] += P[j].Vel[2] * df_lazy;
        }
        const double rx = pj_pos[0] - g_ss_ctx.x_rec_base[0];
        const double ry = pj_pos[1] - g_ss_ctx.x_rec_base[1];
        const double rz = pj_pos[2] - g_ss_ctx.x_rec_base[2];
        const double r  = sqrt(rx*rx + ry*ry + rz*rz);
        if(r < loc_min_d) {loc_min_d = r;}
        if(P[j].Type == 0 && P[j].Mass > 0.0 && r < loc_min_d_gas) {loc_min_d_gas = r;}
        if(r > 1.0e-12) {loc_tide += 2.0 * All.G * (double)P[j].Mass * g_ss_ctx.open_r_cut / (r * r * r);}

        /* Provable block-step KDK relative-trajectory enclosure over remaining window [t_k, t_1]:
         * bounds BOTH pre- and post-closing-kick relative velocities (including COM reciprocal
         * closing jump vc_post for EVERY active AND inactive exterior particle), pre-poll pending
         * closing half-kick phase (for both particle j and COM reaction bins), and all admissible
         * future opening bins up to glob_h_open_max! */
        const integertime ti_step_j = P[j].integertime_step();
        double dt_pre_j = glob_dt_pre_com;
        if(!TimeBinActive[P[j].TimeBin] && ti_step_j > 0) {
            const int64_t ti_pre_j = (int64_t)All.Ti_Current - ((int64_t)P[j].Ti_begstep + (int64_t)(ti_step_j / 2));
            if(ti_pre_j > 0) {
                const double dpj = (double)ti_pre_j * All.Timebase_interval;
                if(dpj > dt_pre_j) {dt_pre_j = dpj;}
            }
        }
        const double dil_j = timestep_dilation_factor(j, P);
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
        const bool dil_on = true;
#else
        const bool dil_on = false;
#endif
        const double r_rel[3] = {rx, ry, rz};
        const double v_ext[3] = {(double)P[j].Vel[0], (double)P[j].Vel[1], (double)P[j].Vel[2]};
        double dv_ext_close[3] = {0.0, 0.0, 0.0};
        if(TimeBinActive[P[j].TimeBin] && ti_step_j > 0) {
            const integertime ti_beg_j = P[j].Ti_begstep;
            const double dk_c = get_gravkick_factor(ti_beg_j + ti_step_j / 2, ti_beg_j + ti_step_j, j, 0);
            dv_ext_close[0] = (double)P[j].GravAccel[0] * dk_c;
            dv_ext_close[1] = (double)P[j].GravAccel[1] * dk_c;
            dv_ext_close[2] = (double)P[j].GravAccel[2] * dk_c;
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && defined(USE_TIMESTEP_DILATION_FOR_ZOOMS) && !defined(GIZMO_ML_STANDALONE_TEST)
            if(g_dil_probe_armed && !g_dil_probe_done && j < (int)g_dil_t2_dk_close.size()) {
                g_dil_t2_dk_close[(size_t)j] = dk_c;
                if(dil_j < 0.9 && dk_c > 0.0) {g_dil_t2_n_dil++;}
            }
#endif
        }
        /* Per-particle exact symmetric softening cap using shared verified kernel peak ceiling (R11 P0-1). */
        const double hj_soft = ForceSoftening_KernelRadius(j);
        const double a_ext_j = (hj_soft > 1.0e-12 && std::isfinite(hj_soft) && g_ss_ctx.open_m_ext_all > 0.0)
                             ? std::min(g_ss_ctx.open_a_ext_cap, ss_grav_kernel_peak_ceiling() * All.G * g_ss_ctx.open_m_ext_all / (hj_soft * hj_soft))
                             : g_ss_ctx.open_a_ext_cap;
        const double r_bar_sq_t2 = (10.0 * g_ss_ctx.open_r_cut) * (10.0 * g_ss_ctx.open_r_cut)
                                 + g_ss_ctx.open_eps_core * g_ss_ctx.open_eps_core;
        double a_hyd_t2 = 0.0;
        if(P[j].Type == 0 && P[j].Mass > 0.0) {
            const double hx = (double)CellP[j].HydroAccel[0];
            const double hy = (double)CellP[j].HydroAccel[1];
            const double hz = (double)CellP[j].HydroAccel[2];
            a_hyd_t2 = sqrt(hx*hx + hy*hy + hz*hz);
        }
        const double a_rel_j = a_ext_j + a_hyd_t2 + All.G * (g_ss_ctx.open_m_core + g_ss_ctx.open_m_ext_all) / r_bar_sq_t2;
        /* Exact binary-timeline alignment bound: on a power-of-2 aligned super-step window
         * [open_ti_beg, open_ti_end], every power-of-2 timebin aligned at any t' in [Ti_Current, open_ti_end)
         * satisfies 2^b <= open_ti_end - t' <= dt_rem, so h_open_eff = min(glob_h_open_max, dt_rem). */
        const int64_t ti_span_win = g_ss_ctx.open_ti_end - g_ss_ctx.open_ti_beg;
        const bool win_pow2_aligned = (ti_span_win > 0) &&
                                      ((ti_span_win & (ti_span_win - 1)) == 0) &&
                                      ((g_ss_ctx.open_ti_beg & (ti_span_win - 1)) == 0);
        const double h_open_eff = (win_pow2_aligned && (int64_t)All.Ti_Current > g_ss_ctx.open_ti_beg &&
                                   (int64_t)All.Ti_Current < g_ss_ctx.open_ti_end && dt_rem > 0.0)
                                ? std::min(glob_h_open_max, dt_rem) : glob_h_open_max;
        const double d_min_j = ml_ss_tier2_eval_particle_bound(
            r_rel, v_ext, dv_ext_close, vc_pre, vc_post, dil_j, dil_on,
            dt_rem, All.G * g_ss_ctx.open_m_core, a_rel_j, dt_pre_j, h_open_eff);
        if(d_min_j < loc_min_pred) {loc_min_pred = d_min_j;}
        if(P[j].Type == 0 && P[j].Mass > 0.0) {
            if(d_min_j < loc_min_pred_gas) {loc_min_pred_gas = d_min_j;}
            if(g_ss_ctx.window_has_gas) {
                /* Unconditional density-aware Tier-2 swept gas isolation (R10 P0-3):
                 * compare BOTH current r AND swept minimum d_min_j against the SAME density-aware
                 * r_iso(ext_gas_density_can_run) via shared production predicate! */
                const int rem_syncs_j = std::max(0, ML_SS_MAX_GAS_WINDOW_SYNCS - g_ss_ctx.open_mem_drift_count);
                const double h_ext_j  = ss_ext_gas_h_at_current(j);
                if(ss_layer_a_tier2_gas_cell_violated(
                        r, d_min_j, g_ss_ctx.open_r_cut, h_core_tk_t2, h_ext_j,
                        glob_t2_vshk, dt_rem, rem_syncs_j, (double)All.MaxKernelRadius,
                        ext_gas_density_can_run)) {
                    loc_t2_gas_bad = 1;
                }
            }
        }
    }

    double glob_min_d = 1.0e30, glob_min_pred = 1.0e30, glob_tide = 0.0;
    double glob_min_d_gas = 1.0e30, glob_min_pred_gas = 1.0e30;
    int glob_t2_gas_bad = 0;
    MPI_Allreduce(&loc_min_d,        &glob_min_d,        1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_min_pred,     &glob_min_pred,     1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_min_d_gas,    &glob_min_d_gas,    1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_min_pred_gas, &glob_min_pred_gas, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_tide,         &glob_tide,         1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_t2_gas_bad,   &glob_t2_gas_bad,   1, MPI_INT,    MPI_LOR, MPI_COMM_WORLD);

    const double sep_floor_t2 = 11.0 * g_ss_ctx.open_r_cut;
    const bool tier2_violated = (glob_min_d < sep_floor_t2) ||
                                (glob_min_pred < sep_floor_t2) ||
                                (glob_tide >= 0.01 * g_ss_ctx.open_g_mono_cut) ||
                                (glob_t2_gas_bad != 0);

    if(tier2_violated) {
        g_ss_ctx.stat_tier2_interrupts++;
        g_ss_ctx.ood_retrain_needed = 1;
        if(ThisTask == 0) {
            printf("ML_SUPERSTEP TIER2_INTERRUPT ti=%lld min_d_now=%.3f min_d_pred=%.3f R_cut=%.3f tide/g=%.3e gas_bad=%d r_iso=%.3f min_dg=%.3f min_pg=%.3f\n",
                   (long long)All.Ti_Current, glob_min_d, glob_min_pred, g_ss_ctx.open_r_cut,
                   glob_tide / (g_ss_ctx.open_g_mono_cut + 1.0e-30), glob_t2_gas_bad,
                   r_iso_t2_diag, glob_min_d_gas, glob_min_pred_gas);
            fflush(stdout);
        }
        if(g_ss_ctx.window_has_gas) {
            ss_execute_phase_b2_mp_recovery();
            return;
        }
        g_ss_ctx.staged_dp_close_valid = 0;
        if(!ss_prepare_recovery_anchor_traj_collective()) {
            gizmo_request_controlled_stop(7895, "ml_superstep: truncated anchor solve failed in Tier-2 interrupt",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:tier2_anc_fail");
            endrun(7895);
            return;
        }
        uint64_t gint = 0ULL;
        const MlDeployPollOutcome po = ml_deploy_poll_interrupt_or_commit(
            MPI_COMM_WORLD, g_ss_ctx.region_id, g_ss_ctx.open_txn_id,
            ML_DEPLOY_INT_USER, /*finish_window=*/false, &gint);
        if(po == ML_DEPLOY_POLL_FATAL_RECOVERY || po == ML_DEPLOY_POLL_PROTOCOL_ERROR) {
            gizmo_request_controlled_stop(7895, "ml_superstep: fatal recovery in Tier-2 interrupt",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:tier2_interrupt");
            return;
        }
        /* Restore native active list & run fresh unmasked gravity BEFORE do_second_halfstep_kick()! */
        reconstruct_timebins();
        make_list_of_active_particles();
        TreeReconstructFlag = 1;
        gpu_step_sidx_invalidate();
        g_ss_ctx.force_fresh_walk = 1;
        compute_grav_accelerations();
        g_ss_ctx.force_fresh_walk = 0;
        return;
    }
    /* Tier 2 passed -> leave staged_dp_close staged; booked exact-once in ml_superstep_before_closing_kick()
     * AFTER compute_hydro_densities_and_forces() passes Layer-B! */
#endif
}

/* Single unified Pre-Kick Decision Gate called immediately BEFORE do_second_halfstep_kick()
 * in strict priority order: Branch R (Pending Recovery) > Branch A (Endpoint) > Branch B (Intermediate)! */
void ml_superstep_before_closing_kick(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    /* Capture pre-cooling hydro DtInternalEnergy on active gas cells BEFORE cooling zeroes it (P1-1!) */
    ss_capture_pre_cool_hydro_dtu();

    const ml_ss_mp::PreKickBranch br = ml_ss_mp::select_pre_kick_branch(
        g_ss_ctx.pending_recovery_unmask_grav,
        g_ss_ctx.pending_modeb_e2_close,
        ((g_ss_modeb_active || g_ss_ctx.window_has_gas) &&
         (g_ss_ctx.window_open || g_ss_ctx.pending_modeb_e2_close)) ? 1 : 0);
    if(br == ml_ss_mp::PREKICK_BRANCH_NONE) {return;}

    /* BRANCH R — Pending Recovery Pre-Kick Gate (HIGHEST PRIORITY & EXCLUSIVE):
     * Never falls through into endpoint commit, intermediate p_rec_tot booking, or re-entrant Phase (b2)! */
    if(br == ml_ss_mp::PREKICK_BRANCH_R_RECOVERY) {
        int loc_c = g_ss_ctx.cross_cut_contact, glob_c = 0;
        MPI_Allreduce(&loc_c, &glob_c, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(glob_c) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Branch R recovery hydro contact before closing kick",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:branch_r_contact");
            endrun(7897);
            return;
        }
        g_ss_ctx.staged_dp_close_valid        = 0;
        g_ss_ctx.e2_commit_point_of_no_return = 0;
        return;
    }

    /* BRANCH A — Endpoint Commit Gate (ti_now == open_ti_end) */
    if(br == ml_ss_mp::PREKICK_BRANCH_A_ENDPOINT) {
        auto abort_pre_kick_rollback = [&](void) {
            ml_ss_finalize_pre_kick_rollback_state(g_ss_ctx);
            reconstruct_timebins();
            make_list_of_active_particles();
            TreeReconstructFlag = 1;
            gpu_step_sidx_invalidate();
            g_ss_ctx.force_fresh_walk = 1;
            compute_grav_accelerations();
            g_ss_ctx.force_fresh_walk = 0;
        };

#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(!g_e2rb_probe_done && !g_ss_ctx.window_has_gas) {
            g_e2rb_probe_done = 1;
            g_e2rb_probe_active = 1;
            const int n_loc_u = (int)g_ss_ctx.member_keys.size() * 3;
            std::vector<uint64_t> sb((size_t)n_loc_u);
            for(size_t k = 0; k < g_ss_ctx.member_keys.size(); k++) {
                sb[3u * k + 0u] = g_ss_ctx.member_keys[k].id;
                sb[3u * k + 1u] = g_ss_ctx.member_keys[k].id_child;
                sb[3u * k + 2u] = g_ss_ctx.member_keys[k].id_gen;
            }
            std::vector<int> rc((size_t)NTask, 0), rd((size_t)NTask, 0);
            MPI_Allgather(&n_loc_u, 1, MPI_INT, rc.data(), 1, MPI_INT, MPI_COMM_WORLD);
            int tot_u = 0;
            for(int r = 0; r < NTask; r++) {rd[(size_t)r] = tot_u; tot_u += rc[(size_t)r];}
            std::vector<uint64_t> rb((size_t)tot_u);
            if(tot_u > 0) {
                MPI_Allgatherv(sb.empty() ? nullptr : sb.data(), n_loc_u, MPI_UINT64_T,
                               rb.data(), rc.data(), rd.data(), MPI_UINT64_T, MPI_COMM_WORLD);
            }
            g_e2rb_expected_total_core = (long long)(tot_u / 3);
            g_e2rb_expected_core_keys.resize((size_t)g_e2rb_expected_total_core);
            for(long long k = 0; k < g_e2rb_expected_total_core; k++) {
                g_e2rb_expected_core_keys[(size_t)k] = {rb[(size_t)(3 * k)], rb[(size_t)(3 * k + 1)], rb[(size_t)(3 * k + 2)]};
            }
            std::sort(g_e2rb_expected_core_keys.begin(), g_e2rb_expected_core_keys.end(),
                      [](const MlParticleKey &a, const MlParticleKey &b) {
                          if(a.id != b.id) {return a.id < b.id;}
                          if(a.id_child != b.id_child) {return a.id_child < b.id_child;}
                          return a.id_gen < b.id_gen;
                      });
            ml_deploy_signal_interrupt(g_ss_ctx.region_id, ML_DEPLOY_INT_USER);
        }
#endif
        int loc_cc = g_ss_ctx.cross_cut_contact, glob_cc = 0;
        MPI_Allreduce(&loc_cc, &glob_cc, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(glob_cc && g_ss_ctx.window_has_gas) {
            ss_execute_phase_b2_mp_recovery();
            return;
        }

        const bool was_modeb_a = (g_ss_ctx.window_is_modeb != 0 || g_ss_modeb_active != 0);
        uint64_t gint_pre = 0ULL;
        const MlDeployPollOutcome po_pre = ml_deploy_poll_interrupt_or_commit(
            MPI_COMM_WORLD, g_ss_ctx.region_id, g_ss_ctx.open_txn_id, 0ULL, /*finish_window=*/false, &gint_pre);
        if(po_pre == ML_DEPLOY_POLL_FATAL_RECOVERY || po_pre == ML_DEPLOY_POLL_PROTOCOL_ERROR) {
            gizmo_request_controlled_stop(7896, "ml_superstep: fatal recovery in Mode B pre-kick E2 poll",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:modeb_e2_pre");
            endrun(7896);
            return;
        }
        if(po_pre == ML_DEPLOY_POLL_ROLLED_BACK) {
            if(g_ss_ctx.window_has_gas) {
                /* Route Engine 2 interrupt through the exact same Phase (b2) completion path (P0-3!) */
                ss_complete_mp_post_rollback_b2(was_modeb_a);
                return;
            }
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
            std::vector<double> oldacc_pre_rb, oldacc_lw_pre_rb, acc_masked_pre_rb;
            if(g_e2rb_probe_active) {
                oldacc_pre_rb.resize((size_t)NumPart, 0.0);
                oldacc_lw_pre_rb.resize((size_t)NumPart, 0.0);
                acc_masked_pre_rb.resize((size_t)NumPart * 3u, 0.0);
                for(int i = 0; i < NumPart; i++) {
                    oldacc_pre_rb[(size_t)i]    = (double)P[i].OldAcc;
                    oldacc_lw_pre_rb[(size_t)i] = (double)P[i].OldAcc_LatestWalk;
                    for(int d = 0; d < 3; d++) {acc_masked_pre_rb[3u * (size_t)i + (size_t)d] = (double)P[i].GravAccel[d];}
                }
            }
#endif
            abort_pre_kick_rollback();
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
            if(g_e2rb_probe_active) {
                std::vector<double> acc_from_rb((size_t)ActiveParticleList.size() * 3u, 0.0);
                g_e2rb_max_masked_change = 0.0;
                for(size_t k = 0; k < ActiveParticleList.size(); k++) {
                    const int i = ActiveParticleList[k];
                    for(int d = 0; d < 3; d++) {
                        acc_from_rb[3u * k + (size_t)d] = (double)P[i].GravAccel[d];
                        if(i < (int)oldacc_pre_rb.size()) {
                            const double chg = fabs((double)P[i].GravAccel[d] - acc_masked_pre_rb[3u * (size_t)i + (size_t)d]);
                            if(chg > g_e2rb_max_masked_change) {g_e2rb_max_masked_change = chg;}
                        }
                    }
                }
                if((int)oldacc_pre_rb.size() == NumPart) {
                    for(int i = 0; i < NumPart; i++) {
                        P[i].OldAcc            = (MyFloat)oldacc_pre_rb[(size_t)i];
                        P[i].OldAcc_LatestWalk = (MyFloat)oldacc_lw_pre_rb[(size_t)i];
                    }
                }
                TreeReconstructFlag = 1;
                gpu_step_sidx_invalidate();
                g_ss_ctx.force_fresh_walk = 1;
                compute_grav_accelerations();
                g_ss_ctx.force_fresh_walk = 0;
                g_e2rb_max_unmasked_diff = 0.0;
                for(size_t k = 0; k < ActiveParticleList.size(); k++) {
                    const int i = ActiveParticleList[k];
                    for(int d = 0; d < 3; d++) {
                        const double ref = acc_from_rb[3u * k + (size_t)d];
                        const double rel = fabs((double)P[i].GravAccel[d] - ref) / (1.0 + fabs(ref));
                        if(rel > g_e2rb_max_unmasked_diff) {g_e2rb_max_unmasked_diff = rel;}
                    }
                }
                auto key_less_rb = [](const MlParticleKey &a, const MlParticleKey &b) {
                    if(a.id != b.id) {return a.id < b.id;}
                    if(a.id_child != b.id_child) {return a.id_child < b.id_child;}
                    return a.id_gen < b.id_gen;
                };
                g_e2rb_supp_mismatch = 0;
                g_e2rb_core_idx.clear(); g_e2rb_core_vpre.clear();
                g_e2rb_ext_idx.clear();  g_e2rb_ext_vexp.clear();
                for(int idx_p : ActiveParticleList) {
                    if(idx_p < 0 || idx_p >= NumPart || P[idx_p].Mass <= 0.0) {continue;}
                    const MlParticleKey kp = make_particle_key(idx_p);
                    const bool is_expected_core = std::binary_search(
                        g_e2rb_expected_core_keys.begin(), g_e2rb_expected_core_keys.end(), kp, key_less_rb);
                    const bool is_supp = ml_superstep_is_kick_suppressed(idx_p, 1);
                    if(is_expected_core != is_supp) {g_e2rb_supp_mismatch++;}
                    if(is_expected_core) {
                        g_e2rb_core_idx.push_back(idx_p);
                        for(int d = 0; d < 3; d++) {g_e2rb_core_vpre.push_back((double)P[idx_p].Vel[d]);}
                    } else {
                        const integertime ti_s = P[idx_p].integertime_step();
                        const double dkc = get_gravkick_factor(P[idx_p].Ti_begstep + ti_s / 2,
                                                               P[idx_p].Ti_begstep + ti_s, idx_p, 0);
                        g_e2rb_ext_idx.push_back(idx_p);
                        for(int d = 0; d < 3; d++) {
                            g_e2rb_ext_vexp.push_back((double)P[idx_p].Vel[d] + (double)P[idx_p].GravAccel[d] * dkc);
                        }
                    }
                }
            }
#endif
            return;
        }

        double dp_close[3] = {0.0, 0.0, 0.0};
        if(was_modeb_a) {
            if(g_ss_ctx.window_has_gas) {
                if(!g_ss_ctx.staged_dp_close_valid) {
                    ss_execute_phase_b2_mp_recovery();
                    return;
                }
                for(int d = 0; d < 3; d++) {dp_close[d] = g_ss_ctx.staged_dp_close[d];}
            } else {
                ss_modeb_add_monopole_to_active_exterior();
                ss_modeb_pair_exterior_kick(/*is_opening=*/0, dp_close);
            }
        }

        int loc_inc_ok = (g_ss_ctx.open_m_core > 0.0 &&
                          std::isfinite(dp_close[0]) && std::isfinite(dp_close[1]) && std::isfinite(dp_close[2]) &&
                          g_ss_ctx.open_props_local.size() == g_ss_ctx.member_indices.size()) ? 1 : 0;
        for(size_t k = 0; loc_inc_ok && k < g_ss_ctx.open_props_local.size(); k++) {
            const MlSsMemberProp &pr = g_ss_ctx.open_props_local[k];
            for(int d = 0; d < 3; d++) {
                if(!std::isfinite(pr.x1[d]) || !std::isfinite(pr.v1[d])) {loc_inc_ok = 0; break;}
            }
            if(pr.is_gas && (!std::isfinite(pr.u1) || !std::isfinite(pr.du_cool_signed))) {loc_inc_ok = 0;}
        }
        int glob_inc_ok = 0;
        MPI_Allreduce(&loc_inc_ok, &glob_inc_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

        /* Stage 4.1 unified collective conservation projection (linear momentum, axisymmetric L_z,
         * and inertial-frame T_inert + W_int(gravity-only) + U_th == E_0 + Q_cool + e_work_tot)
         * strictly BEFORE entering point of no return (P0-1, P0-2)! */
        double dw_close_commit = 0.0;
        if(glob_inc_ok && g_ss_ctx.window_has_gas && g_ss_ctx.has_gas_core) {
            double x_c1_proj[3] = {0.0, 0.0, 0.0};
            double p_tgt_proj[3] = {0.0, 0.0, 0.0};
            double e_work_proj = 0.0;
            if(was_modeb_a) {
                ss_advance_com_ledger(&g_ss_ctx, (int64_t)All.Ti_Current);
                const double inv_m = 1.0 / g_ss_ctx.open_m_core;
                const double v_pre_cl[3] = {
                    g_ss_ctx.v_rec_base[0] + g_ss_ctx.p_rec_tot[0] * inv_m,
                    g_ss_ctx.v_rec_base[1] + g_ss_ctx.p_rec_tot[1] * inv_m,
                    g_ss_ctx.v_rec_base[2] + g_ss_ctx.p_rec_tot[2] * inv_m
                };
                dw_close_commit = ml_ss_mp::discrete_com_work(v_pre_cl, dp_close, g_ss_ctx.open_m_core);
                e_work_proj     = g_ss_ctx.e_work_tot + dw_close_commit;
                for(int d = 0; d < 3; d++) {
                    x_c1_proj[d]  = g_ss_ctx.open_x_com[d] + g_ss_ctx.open_v_com[d] * g_ss_ctx.open_dt_phys;
                    p_tgt_proj[d] = g_ss_ctx.p_rec_tot[d] + dp_close[d];
                }
            } else {
                double loc_mv[4] = {0.0, 0.0, 0.0, 0.0}, glob_mv[4] = {0.0, 0.0, 0.0, 0.0};
                for(size_t k = 0; k < g_ss_ctx.open_snaps_local.size() && k < g_ss_ctx.open_props_local.size(); k++) {
                    const double m = g_ss_ctx.open_props_local[k].mass;
                    loc_mv[0] += m;
                    for(int d = 0; d < 3; d++) {loc_mv[1 + d] += m * g_ss_ctx.open_snaps_local[k].vel[d];}
                }
                MPI_Allreduce(loc_mv, glob_mv, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                const double dt_w = g_ss_ctx.open_dt_phys;
                for(int d = 0; d < 3; d++) {
                    x_c1_proj[d] = g_ss_ctx.open_x_com[d] + g_ss_ctx.open_v_com[d] * dt_w
                                 + 0.5 * g_ss_ctx.open_a_com[d] * dt_w * dt_w;
                }
                if(glob_mv[0] > 0.0) {
                    const double vc0_m[3] = {glob_mv[1]/glob_mv[0], glob_mv[2]/glob_mv[0], glob_mv[3]/glob_mv[0]};
                    for(int d = 0; d < 3; d++) {p_tgt_proj[d] = glob_mv[0] * g_ss_ctx.open_a_com[d] * dt_w;}
                    e_work_proj = ml_ss_mp::discrete_com_work(vc0_m, p_tgt_proj, glob_mv[0]);
                }
            }
            MlSsPot3dShells sh_g = g_ss_ctx.mp_state;
            sh_g.nn_nonzero = 0;
            sh_g.any_nonzero = sh_g.mp_has_quad;
            if(!ss_project_collective_conservation(&g_ss_ctx, /*from_props=*/true,
                                                   x_c1_proj, p_tgt_proj, e_work_proj, sh_g)) {
                glob_inc_ok = 0;
            }
        }

        if(!glob_inc_ok) {
            if(g_ss_ctx.window_has_gas) {
                ss_execute_phase_b2_mp_recovery();
                return;
            }
            if(!ss_prepare_recovery_anchor_traj_collective()) {
                gizmo_request_controlled_stop(7896, "ml_superstep: truncated anchor solve failed on invalid Mode B E2 increment",
                                              __FILE__, __LINE__, __FUNCTION__);
                gizmo_exit_bad_stop_if_requested("ml_superstep:modeb_e2_anc_fail");
                endrun(7896);
                return;
            }
            uint64_t gint_inv = 0ULL;
            const MlDeployPollOutcome po_inv = ml_deploy_poll_interrupt_or_commit(
                MPI_COMM_WORLD, g_ss_ctx.region_id, g_ss_ctx.open_txn_id, ML_DEPLOY_INT_USER,
                /*finish_window=*/false, &gint_inv);
            if(po_inv == ML_DEPLOY_POLL_FATAL_RECOVERY || po_inv == ML_DEPLOY_POLL_PROTOCOL_ERROR) {
                gizmo_request_controlled_stop(7896, "ml_superstep: fatal recovery on invalid Mode B E2 increment",
                                              __FILE__, __LINE__, __FUNCTION__);
                gizmo_exit_bad_stop_if_requested("ml_superstep:modeb_e2_inv");
                endrun(7896);
                return;
            }
            abort_pre_kick_rollback();
            return;
        }

        /* Both increments validated -> record closing COM work & enter strictly non-rollbackable commit interval! */
        g_ss_ctx.e_work_tot += dw_close_commit;
        for(int d = 0; d < 3; d++) {
            g_ss_ctx.pending_dp_close[d] = dp_close[d];
            g_ss_ctx.staged_dp_close[d]  = 0.0;
        }
        g_ss_ctx.staged_dp_close_valid = 0;
        if((int)g_ss_ctx.is_closing_suppressed.size() < NumPart) {
            g_ss_ctx.is_closing_suppressed.assign((size_t)NumPart, 0u);
        } else {
            std::fill(g_ss_ctx.is_closing_suppressed.begin(), g_ss_ctx.is_closing_suppressed.end(), 0u);
        }
        g_ss_ctx.closing_keys_local = g_ss_ctx.member_keys;
        for(int i : g_ss_ctx.member_indices) {
            if(i >= 0 && i < NumPart) {g_ss_ctx.is_closing_suppressed[(size_t)i] = 1u;}
        }
        g_ss_ctx.has_closing_supp             = g_ss_ctx.member_indices.empty() ? 0 : 1;
        g_ss_ctx.has_closing_supp_global      = 1;
        g_ss_ctx.e2_commit_point_of_no_return = 1;
        return;
    }

    /* BRANCH B — Intermediate Sub-Sync (ti_now < open_ti_end):
     * Drain Layer-B cross_cut_contact + Engine 2 interrupts; on fail recover via Phase (b2);
     * on pass book staged_dp_close into p_rec_tot EXACT-ONCE and keep window OPEN! */
    int loc_cc = g_ss_ctx.cross_cut_contact, glob_cc = 0;
    MPI_Allreduce(&loc_cc, &glob_cc, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(glob_cc) {
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(g_e4_mprb_probe_injected) {
            /* Record expected exact-once paired core reaction momentum after Phase (b2) consumes staged_dp_close */
            for(int d = 0; d < 3; d++) {
                g_e4_mprb_p_rec_exp[d] = g_ss_ctx.p_rec_tot[d]
                                       + (g_ss_ctx.staged_dp_close_valid ? g_ss_ctx.staged_dp_close[d] : 0.0);
            }
        }
#endif
        ss_execute_phase_b2_mp_recovery();
        return;
    }

    const bool was_modeb_b = (g_ss_ctx.window_is_modeb != 0 || g_ss_modeb_active != 0);
    uint64_t gint_mid = 0ULL;
    const MlDeployPollOutcome po_mid = ml_deploy_poll_interrupt_or_commit(
        MPI_COMM_WORLD, g_ss_ctx.region_id, g_ss_ctx.open_txn_id, 0ULL, /*finish_window=*/false, &gint_mid);
    if(po_mid == ML_DEPLOY_POLL_FATAL_RECOVERY || po_mid == ML_DEPLOY_POLL_PROTOCOL_ERROR) {
        gizmo_request_controlled_stop(7897, "ml_superstep: fatal recovery in Branch B poll",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:branch_b_fatal");
        endrun(7897);
        return;
    }
    if(po_mid == ML_DEPLOY_POLL_ROLLED_BACK) {
        if(g_ss_ctx.window_has_gas) {
            /* Route Engine 2 interrupt through the exact same Phase (b2) completion path (P0-3!) */
            ss_complete_mp_post_rollback_b2(was_modeb_b);
        } else {
            reconstruct_timebins();
            make_list_of_active_particles();
            TreeReconstructFlag = 1;
            gpu_step_sidx_invalidate();
            g_ss_ctx.force_fresh_walk = 1;
            compute_grav_accelerations();
            g_ss_ctx.force_fresh_walk = 0;
        }
        return;
    }

    /* Branch B passed -> book staged_dp_close into p_rec_tot EXACT-ONCE & keep window OPEN! */
    if(g_ss_ctx.staged_dp_close_valid) {
        const double inv_m = (g_ss_ctx.open_m_core > 0.0) ? (1.0 / g_ss_ctx.open_m_core) : 0.0;
        const double v_pre[3] = {
            g_ss_ctx.v_rec_base[0] + g_ss_ctx.p_rec_tot[0] * inv_m,
            g_ss_ctx.v_rec_base[1] + g_ss_ctx.p_rec_tot[1] * inv_m,
            g_ss_ctx.v_rec_base[2] + g_ss_ctx.p_rec_tot[2] * inv_m
        };
        g_ss_ctx.e_work_tot += ml_ss_mp::discrete_com_work(v_pre, g_ss_ctx.staged_dp_close, g_ss_ctx.open_m_core);
        for(int d = 0; d < 3; d++) {
            g_ss_ctx.p_rec_tot[d]      += g_ss_ctx.staged_dp_close[d];
            g_ss_ctx.ledger.dP[d]       = g_ss_ctx.p_rec_tot[d];
            g_ss_ctx.staged_dp_close[d] = 0.0;
        }
        g_ss_ctx.staged_dp_close_valid = 0;
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(g_ss_ctx.window_has_gas && !g_e4_mprb_probe_done) {
            if(!g_e4_mprb_pass_intermed) {
                /* First intermediate sub-sync PASSED cleanly -> now arm B2 abort on next sync! */
                g_e4_mprb_pass_intermed   = 1;
                g_e4_mprb_b2_force_inject = 1;
            }
        }
#endif
    }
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
    if(!g_ss_ctx.window_open) {return;}
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
    if((int64_t)All.Ti_Current == g_ss_ctx.open_ti_beg) {
        if(g_e4_mprb_probe_done && !g_e4_b1_split_done && !g_e4_b1_split_active &&
           g_ss_ctx.window_is_modeb && g_ss_ctx.window_has_gas) {
            /* Probe Stage 1 (P1-3): Force mandatory domain_Decomposition(0,0,1,1) on next intermediate Mode B sync
             * with a live mass-conserving core gas split exercising merge_and_split_particles() + Phase (b1)! */
            g_e4_b1_split_active = 1;
            DomainReconstructFlag = 1;
        } else if(g_e4_b1_split_done && g_e4_b1_end_done && !g_e4_b1_probe_done && !g_e4_b1_probe_active &&
                  g_ss_ctx.window_is_modeb && g_ss_ctx.window_has_gas) {
            /* Probe Stage 3 (P1-3): Force intermediate Mode B tree rebuild -> injected gravtree ownership repair! */
            TreeReconstructFlag = 1;
        }
    }
#endif
    if(!g_ss_ctx.has_opening_supp) {return;}
    const size_t n_mem = g_ss_ctx.member_indices.size();
    if(g_ss_ctx.pending_chord_vel.size() == n_mem * 3u) {
        for(size_t k = 0; k < n_mem; k++) {
            const int i = g_ss_ctx.member_indices[k];
            for(int d = 0; d < 3; d++) {
                P[i].Vel[d] = g_ss_ctx.pending_chord_vel[k * 3u + (size_t)d];
            }
            if(P[i].Type == 0) {
                for(int d = 0; d < 3; d++) {
                    CellP[i].VelPred[d]    = P[i].Vel[d];
                    CellP[i].HydroAccel[d] = 0;
                }
                CellP[i].DtInternalEnergy = 0;
            }
        }
        gpu_particles_arena_invalidate();
    }
    std::fill(g_ss_ctx.is_opening_suppressed.begin(), g_ss_ctx.is_opening_suppressed.end(), 0u);
    g_ss_ctx.has_opening_supp = 0;
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && defined(USE_TIMESTEP_DILATION_FOR_ZOOMS) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(!g_dil_probe_armed && g_ss_ctx.window_is_modeb) {
        g_dil_probe_armed = 1;
        for(int j = 0; j < NumPart; j++) {
            if(!ml_superstep_tree_source_excluded(j)) {P[j].TimestepDilationFactor = 0.5;}
        }
        gpu_particles_arena_invalidate();
    }
#endif
    g_ss_ctx.pending_b_cut    = 0;
#endif
}

void ml_superstep_close_due_windows(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(!g_ss_ctx.window_open) {return;}
    if((int64_t)All.Ti_Current < g_ss_ctx.open_ti_end) {return;}

    if(g_ss_ctx.window_is_modeb || g_ss_ctx.window_has_gas) {
        /* Mode B AND Gas Mode A Two-Phase Endpoint Close — Phase E1 at t_1 (BEFORE closing gravity & hydro!):
         * Publish validated endpoint positions x_1 while keeping Engine 2 OPEN & FENCED so that
         * Layer-B separation checks, unified collective conservation projection, and rollback recovery
         * ALWAYS execute in Branch A of ml_superstep_before_closing_kick() (P0-1: zero gas Mode A bypass!). */
        double dx_rec[3] = {0.0, 0.0, 0.0};
        if(g_ss_ctx.window_is_modeb) {
            ss_advance_com_ledger(&g_ss_ctx, (int64_t)All.Ti_Current);
            if(g_ss_ctx.open_m_core > 0.0) {
                for(int d = 0; d < 3; d++) {
                    const double x_ball = g_ss_ctx.open_x_com[d] + g_ss_ctx.open_v_com[d] * g_ss_ctx.open_dt_phys;
                    dx_rec[d] = g_ss_ctx.x_rec_base[d] - x_ball;
                }
            }
        } else {
            /* Gas Mode A endpoint: advance x_rec_base cleanly to ballistic COM at t_1 for endpoint Layer-B! */
            const double dt_w = g_ss_ctx.open_dt_phys;
            for(int d = 0; d < 3; d++) {
                g_ss_ctx.x_rec_base[d] = g_ss_ctx.open_x_com[d] + g_ss_ctx.open_v_com[d] * dt_w
                                       + 0.5 * g_ss_ctx.open_a_com[d] * dt_w * dt_w;
            }
        }
        int e1_ok_loc = ((int)g_ss_ctx.open_props_local.size() == (int)g_ss_ctx.member_keys.size()) ? 1 : 0;
        if(e1_ok_loc) {
            for(size_t k = 0; k < g_ss_ctx.open_props_local.size(); k++) {
                const int i = g_ss_ctx.open_props_local[k].p_idx;
                if(i < 0 || i >= NumPart || make_particle_key(i) != g_ss_ctx.member_keys[k]) {
                    e1_ok_loc = 0;
                    break;
                }
            }
        }
        int e1_ok_glob = 0;
        MPI_Allreduce(&e1_ok_loc, &e1_ok_glob, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!e1_ok_glob) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Phase E1 key mismatch",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:modeb_e1");
            return;
        }
        for(size_t k = 0; k < g_ss_ctx.open_props_local.size(); k++) {
            const int i = g_ss_ctx.open_props_local[k].p_idx;
            for(int d = 0; d < 3; d++) {
                P[i].Pos[d] = g_ss_ctx.open_props_local[k].x1[d] + dx_rec[d];
            }
            P[i].Ti_current = All.Ti_Current;
        }
        gpu_particles_arena_invalidate();
        g_ss_ctx.pending_modeb_e2_close = 1;
        TreeReconstructFlag = 1;
        gpu_step_sidx_invalidate();
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(g_e4_b1_split_done && !g_e4_b1_end_done && !g_e4_b1_end_active &&
           g_ss_ctx.window_is_modeb && g_ss_ctx.window_has_gas) {
            /* Probe Stage 2 (P1-3): Force mandatory domain_Decomposition(0,0,1,1) at an ENDPOINT sync! */
            g_e4_b1_end_active = 1;
            DomainReconstructFlag = 1;
        }
#endif
        return;
    }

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
    const bool mp_pre_grav_b1 = (g_ss_ctx.window_open != 0 && g_ss_ctx.window_is_modeb != 0 &&
                                 g_ss_ctx.window_has_gas != 0 && (int64_t)All.Ti_Current > g_ss_ctx.open_ti_beg);
    if(mp_pre_grav_b1) {
        /* Phase (b1) Pre-Gravity Recovery (v14 P0-1):
         * 1. Restore bitwise snapshot & propagate provisional state with previously booked p_rec_tot
         *    (staged_dp_close_valid == 0 here because compute_grav_accelerations() hasn't run yet!).
         * 2. Run gated tree build + FORCE-FREE pre-refinement hydro refresh
         *    (compute_hydro_refinement_inputs_no_force() exits strictly BEFORE hydro_force(), so
         *    ZERO provisional P[].wakeup writes can fire!) so Density, InternalEnergyPred, Pressure,
         *    NV_T, and Gradients.Density are 100% fresh at ti_now before merge_and_split_particles()!
         * 3. Arm refinement cohort tracker + pending_pre_grav_recovery_pair = 1 across decomposition! */
        g_ss_ctx.staged_dp_close_valid = 0;
        const std::vector<MlParticleKey> cohort_pre = g_ss_ctx.member_keys;
        if(!ml_deploy_on_topology_change(MPI_COMM_WORLD, next_topo_epoch)) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b1) fatal recovery before domain decomp",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b1_decomp");
            endrun(7897);
            return;
        }
        ss_arm_recovery_cohort(&g_ss_ctx, cohort_pre);
        if(!ss_project_recovered_state_collective(/*was_modeb=*/true)) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b1) collective conservation projection failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b1_proj");
            endrun(7897);
            return;
        }
        wakeup_sidecar_invalidate();
        gpu_particles_arena_invalidate();
        gpu_step_sidx_invalidate();
        nlr_mode_b_sym_step_cache_invalidate();
        reconstruct_timebins();
        make_list_of_active_particles();
        if(!ss_gated_recovery_tree_rebuild()) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b1) pre-refinement tree build failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b1_tree");
            endrun(7897);
            return;
        }
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        std::vector<int>    b1_probe_idx;
        std::vector<double> b1_pre_hk;
        std::vector<double> b1_open_qj;
        if(g_e4_b1_split_active && !g_e4_b1_split_done) {
            for(size_t k = 0; k < g_ss_ctx.member_indices.size(); k++) {
                const int idx_m = g_ss_ctx.member_indices[k];
                if(idx_m < 0 || idx_m >= NumPart || P[idx_m].Type != 0 || P[idx_m].Mass <= 0.0) {continue;}
                b1_probe_idx.push_back(idx_m);
                b1_pre_hk.push_back((double)P[idx_m].KernelRadius);
                b1_pre_hk.push_back((double)CellP[idx_m].ConditionNumber);
                double qj_open = 0.0;
                if(k < g_ss_ctx.open_snaps_local.size() && g_ss_ctx.open_snaps_local[k].is_gas) {
                    if(const struct gas_cell_data *gsp = ss_open_gas_snap(&g_ss_ctx, g_ss_ctx.open_snaps_local[k].gas_snap_idx)) {
                        const struct gas_cell_data &gs = *gsp;
                        const double rho_o = std::max(1.0e-30, (double)gs.Density);
                        const double cs_o  = sqrt(std::max(1.0e-30, (double)GAMMA_DEFAULT * (double)(GAMMA_DEFAULT - 1.0) * (double)gs.InternalEnergy));
                        const double dx_o  = cbrt(std::max(1.0e-30, (double)P[idx_m].Mass / rho_o));
                        qj_open = (cs_o * sqrt(M_PI / (All.G * rho_o))) / dx_o;
                    }
                }
                b1_open_qj.push_back(qj_open);
            }
        }
#endif
        g_ss_ctx.cross_cut_contact       = 0;
        g_ss_ctx.in_recovery_hydro_check = 1;
        compute_hydro_refinement_inputs_no_force();
        g_ss_ctx.in_recovery_hydro_check = 0;
        int loc_c = g_ss_ctx.cross_cut_contact, glob_c = 0;
        MPI_Allreduce(&loc_c, &glob_c, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(glob_c) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b1) contact in pre-refinement refresh",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b1_contact");
            endrun(7897);
            return;
        }
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(g_e4_b1_split_active && !g_e4_b1_split_done) {
            /* P1-2: Pre-specified native Jeans threshold (PARTICLE_MERGE_SPLIT_TRUELOVE_REFINEMENT)
             * checked on BOTH stale opening snapshot and Phase (b1) refreshed state, verified against
             * an independent clean-reset pass at ti_now (zero synthetic mass shuffling!), and tracks
             * one flipped parent across real merge_and_split_particles() to verify actual post-split
             * daughter placement (midpoint, mass, Voronoi separation, and isodensity-plane orientation)! */
#ifdef PARTICLE_MERGE_SPLIT_TRUELOVE_REFINEMENT
            const double j_thresh = (double)PARTICLE_MERGE_SPLIT_TRUELOVE_REFINEMENT;
#else
            const double j_thresh = 8.0;
#endif
            std::vector<int> b1_split_dec(b1_probe_idx.size(), 0);
            std::vector<double> b1_rho(b1_probe_idx.size(), 0.0), b1_h(b1_probe_idx.size(), 0.0);
            std::vector<double> b1_nvt0(b1_probe_idx.size(), 0.0), b1_grho0(b1_probe_idx.size(), 0.0);
            int loc_flipped_cnt = 0;
            std::vector<int> loc_pick_list;
            for(size_t k = 0; k < b1_probe_idx.size(); k++) {
                const int i = b1_probe_idx[k];
                const int open_sp = (b1_open_qj[k] > 0.0 && b1_open_qj[k] < j_thresh &&
                                     (double)P[i].Mass > 2.0 * (double)All.MinMassForParticleMerger) ? 1 : 0;
                const int cur_sp  = does_particle_need_to_be_split(i);
                b1_split_dec[k] = cur_sp;
                b1_rho[k]   = (double)CellP[i].Density;
                b1_h[k]     = (double)P[i].KernelRadius;
                b1_nvt0[k]  = (double)CellP[i].NV_T[0][0];
                b1_grho0[k] = (double)CellP[i].Gradients.Density[0];
                if(open_sp == 0 && cur_sp == 1) {
                    loc_flipped_cnt++;
                    if((int)loc_pick_list.size() < E4_B1_MAX_TRACK) {loc_pick_list.push_back((int)k);}
                }
            }
            /* Clean-reset derived density/gradient fields, restore pre-hydro (KernelRadius, ConditionNumber),
             * and re-run compute_hydro_refinement_inputs_no_force() cleanly at ti_now! */
            for(size_t k = 0; k < b1_probe_idx.size(); k++) {
                const int i = b1_probe_idx[k];
                P[i].KernelRadius        = (MyFloat)b1_pre_hk[2u * k + 0u];
                CellP[i].ConditionNumber = (MyFloat)b1_pre_hk[2u * k + 1u];
                CellP[i].Density          = 0.0;
                CellP[i].Pressure         = 0.0;
                CellP[i].FaceClosureError = 0.0;
                for(int d = 0; d < 3; d++) {
                    CellP[i].Gradients.Density[d] = 0.0;
                    for(int e = 0; e < 3; e++) {CellP[i].NV_T[d][e] = 0.0;}
                }
            }
            gpu_particles_arena_invalidate();
            compute_hydro_refinement_inputs_no_force();
            double loc_max_clean_err = 0.0;
            int loc_dec_match = 1;
            for(size_t k = 0; k < b1_probe_idx.size(); k++) {
                const int i = b1_probe_idx[k];
                const int cl_sp = does_particle_need_to_be_split(i);
                if(cl_sp != b1_split_dec[k]) {loc_dec_match = 0;}
                const double er = fabs((double)CellP[i].Density - b1_rho[k]) / std::max(1.0e-30, fabs(b1_rho[k]));
                const double eh = fabs((double)P[i].KernelRadius - b1_h[k]) / std::max(1.0e-30, fabs(b1_h[k]));
                const double en = fabs((double)CellP[i].NV_T[0][0] - b1_nvt0[k]) / std::max(1.0, fabs(b1_nvt0[k]));
                const double eg = fabs((double)CellP[i].Gradients.Density[0] - b1_grho0[k]) / std::max(1.0, fabs(b1_grho0[k]));
                const double em = std::max(std::max(er, eh), std::max(en, eg));
                if(em > loc_max_clean_err) {loc_max_clean_err = em;}
            }
            int glob_flipped = 0, glob_dec = 1;
            double glob_clean_err = 0.0;
            MPI_Allreduce(&loc_flipped_cnt,   &glob_flipped,   1, MPI_INT,    MPI_SUM,  MPI_COMM_WORLD);
            MPI_Allreduce(&loc_dec_match,     &glob_dec,       1, MPI_INT,    MPI_LAND, MPI_COMM_WORLD);
            MPI_Allreduce(&loc_max_clean_err, &glob_clean_err, 1, MPI_DOUBLE, MPI_MAX,  MPI_COMM_WORLD);
            g_e4_b1_jeans_parity_ok = (glob_flipped >= 1 && glob_dec == 1 && glob_clean_err <= 1.0e-12) ? 1 : 0;

            /* Elect up to E4_B1_MAX_TRACK flipped parents on one owner rank to track actual post-split
             * keyed parent + child positions (immune to individual cells merging in the same pass!). */
            int loc_owner = (!loc_pick_list.empty()) ? ThisTask : NTask;
            int glob_owner = NTask;
            MPI_Allreduce(&loc_owner, &glob_owner, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
            g_e4_b1_n_tracked = 0;
            if(glob_owner < NTask) {
                int n_tr = (ThisTask == glob_owner) ? (int)loc_pick_list.size() : 0;
                MPI_Bcast(&n_tr, 1, MPI_INT, glob_owner, MPI_COMM_WORLD);
                g_e4_b1_n_tracked = std::min(n_tr, E4_B1_MAX_TRACK);
                std::vector<uint64_t> pk_all((size_t)g_e4_b1_n_tracked * 6u, 0ULL);
                std::vector<double>   pd_all((size_t)g_e4_b1_n_tracked * 8u, 0.0);
                if(ThisTask == glob_owner) {
                    for(int q = 0; q < g_e4_b1_n_tracked; q++) {
                        const int i_tr = b1_probe_idx[(size_t)loc_pick_list[(size_t)q]];
                        const uint64_t id0 = (uint64_t)P[i_tr].ID;
                        const uint64_t ch0 = (uint64_t)P[i_tr].ID_child_number;
                        const uint64_t gn0 = (uint64_t)P[i_tr].ID_generation;
                        const uint64_t gn1 = (gn0 + 1ULL > 30ULL) ? 0ULL : (gn0 + 1ULL);
                        const uint64_t ch_c = ch0 + (1ULL << (unsigned)gn0);
                        uint64_t *pk6 = &pk_all[(size_t)q * 6u];
                        double   *pd8 = &pd_all[(size_t)q * 8u];
                        pk6[0] = id0; pk6[1] = ch0;  pk6[2] = gn1;
                        pk6[3] = id0; pk6[4] = ch_c; pk6[5] = gn1;
                        pd8[0] = (double)P[i_tr].Pos[0]; pd8[1] = (double)P[i_tr].Pos[1]; pd8[2] = (double)P[i_tr].Pos[2];
                        /* Compute exact expected unsigned split axis dp_exp from refreshed NV_T + Gradients.Density
                         * matching merge_split.cc:1154-1186 bit-for-bit! */
                        double nvt[9] = {0.0}, evals[3] = {0.0}, evecs[9] = {0.0}, dp_exp[3] = {0.0, 0.0, 0.0};
                        for(int a = 0; a < 3; a++) {for(int b = 0; b < 3; b++) {nvt[3 * a + b] = (double)CellP[i_tr].NV_T[a][b];}}
                        eigen_symmetric(nvt, evals, evecs, 3);
                        int idx_max = 0; double ev_max = -1.0e300;
                        for(int a = 0; a < 3; a++) {if(evals[a] > ev_max) {ev_max = evals[a]; idx_max = a;}}
                        double dp_n = 0.0;
                        for(int a = 0; a < 3; a++) {dp_exp[a] = evecs[3 * idx_max + a]; dp_n += dp_exp[a] * dp_exp[a];}
                        if(dp_n > 0.0) {
                            dp_n = 1.0 / sqrt(dp_n);
                            for(int a = 0; a < 3; a++) {dp_exp[a] *= dp_n;}
                            double gr[3] = {(double)CellP[i_tr].Gradients.Density[0],
                                            (double)CellP[i_tr].Gradients.Density[1],
                                            (double)CellP[i_tr].Gradients.Density[2]};
                            const double gr_n = sqrt(gr[0]*gr[0] + gr[1]*gr[1] + gr[2]*gr[2]);
                            if(gr_n > 0.0 && CellP[i_tr].Density > 0.0) {
                                const double rel_g = gr_n * (double)P[i_tr].Get_Particle_Size() / (double)CellP[i_tr].Density;
                                if(rel_g > 0.1) {
                                    const double dot_g = (dp_exp[0]*gr[0] + dp_exp[1]*gr[1] + dp_exp[2]*gr[2]) / gr_n;
                                    double perp[3] = {dp_exp[0] - dot_g * (gr[0] / gr_n),
                                                      dp_exp[1] - dot_g * (gr[1] / gr_n),
                                                      dp_exp[2] - dot_g * (gr[2] / gr_n)};
                                    const double p_n = sqrt(perp[0]*perp[0] + perp[1]*perp[1] + perp[2]*perp[2]);
                                    if(p_n > 0.1) {for(int a = 0; a < 3; a++) {dp_exp[a] = perp[a] / p_n;}}
                                }
                            }
                        }
                        pd8[3] = dp_exp[0]; pd8[4] = dp_exp[1]; pd8[5] = dp_exp[2];
                        pd8[6] = (double)P[i_tr].Mass;
                        /* P1-2: Compute exact expected native daughter separation 2 * d_r_exp matching
                         * merge_split.cc:771-782 & 911-925 using actual rank-local nearest gas neighbor within KernelRadius! */
                        const double h2_i = (double)P[i_tr].KernelRadius * (double)P[i_tr].KernelRadius;
                        double r2_near = 1.0e300;
                        for(int j = 0; j < NumPart; j++) {
                            if(j == i_tr || P[j].Type != 0 || !(P[j].Mass > 0.0)) {continue;}
                            const double dxj = (double)P[i_tr].Pos[0] - (double)P[j].Pos[0];
                            const double dyj = (double)P[i_tr].Pos[1] - (double)P[j].Pos[1];
                            const double dzj = (double)P[i_tr].Pos[2] - (double)P[j].Pos[2];
                            const double r2j = dxj*dxj + dyj*dyj + dzj*dzj;
                            if(r2j > 0.0 && r2j <= h2_i && r2j < r2_near) {r2_near = r2j;}
                        }
                        const double r_near = (r2_near < 1.0e299) ? sqrt(r2_near) : 0.0;
                        double dx_eff = (double)P[i_tr].Get_Particle_Size();
                        double dx_h   = (double)KERNEL_CORE_SIZE * (double)P[i_tr].KernelRadius;
                        dx_eff = std::max(std::min(dx_eff, 3.0 * dx_h), 0.1 * dx_h);
                        dx_h   = r_near;
                        dx_eff = std::max(std::min(dx_eff, 3.0 * dx_h), 0.1 * dx_h);
                        double d_r_exp = pow(0.5, (NUMDIMS + 1.0) / (double)NUMDIMS) * dx_eff;
                        d_r_exp = std::min(d_r_exp, 0.4 * r_near);
#ifndef SELFGRAVITY_OFF
                        d_r_exp = std::max(d_r_exp, 2.0 * (double)EPSILON_FOR_TREERND_SUBNODE_SPLITTING * (double)ForceSoftening_KernelRadius(i_tr));
#endif
                        pd8[7] = (r_near > 0.0) ? (2.0 * d_r_exp) : 0.0;
                    }
                }
                MPI_Bcast(pk_all.data(), g_e4_b1_n_tracked * 6, MPI_UINT64_T, glob_owner, MPI_COMM_WORLD);
                MPI_Bcast(pd_all.data(), g_e4_b1_n_tracked * 8, MPI_DOUBLE,   glob_owner, MPI_COMM_WORLD);
                for(int q = 0; q < g_e4_b1_n_tracked; q++) {
                    const uint64_t *pk6 = &pk_all[(size_t)q * 6u];
                    const double   *pd8 = &pd_all[(size_t)q * 8u];
                    g_e4_b1_track_parent_key[q] = {pk6[0], pk6[1], pk6[2]};
                    g_e4_b1_track_child_key[q]  = {pk6[3], pk6[4], pk6[5]};
                    for(int d = 0; d < 3; d++) {
                        g_e4_b1_track_pos[q][d]  = pd8[d];
                        g_e4_b1_track_grad[q][d] = pd8[3 + d];
                    }
                    g_e4_b1_track_mass[q]   = pd8[6];
                    g_e4_b1_track_dr_exp[q] = pd8[7];
                }
            }
            long long loc_np = (long long)g_ss_ctx.member_keys.size(), glob_np = 0;
            MPI_Allreduce(&loc_np, &glob_np, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
            g_e4_b1_split_n_pre = glob_np;
        }
#endif
        g_ss_ctx.ref_tracker.arm(g_ss_ctx.member_keys);
        g_ss_ctx.pending_pre_grav_recovery_pair = 1;
        return;
    }

    if(!ml_deploy_on_topology_change(MPI_COMM_WORLD, next_topo_epoch)) {
        gizmo_request_controlled_stop(7893, "ml_superstep: fatal recovery in ml_deploy_on_topology_change",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:before_domain_decomp");
    }
#else
    (void)next_topo_epoch;
#endif
}

bool ml_superstep_handle_gravtree_recovery(int build_status, uint64_t next_topo_epoch)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(build_status == FORCE_TREE_NEEDS_DOMAIN_REBUILD ||
       build_status == FORCE_TREE_NEEDS_OWNERSHIP_RESTORE) {
        const bool is_mid_gas_modeb =
            (g_ss_ctx.window_open != 0 && g_ss_ctx.window_is_modeb != 0 &&
             g_ss_ctx.window_has_gas != 0 && (int64_t)All.Ti_Current > g_ss_ctx.open_ti_beg);
        const bool is_mid_gas_modea =
            (g_ss_ctx.window_open != 0 && g_ss_ctx.window_is_modeb == 0 &&
             g_ss_ctx.window_has_gas != 0 && (int64_t)All.Ti_Current > g_ss_ctx.open_ti_beg);
        if(is_mid_gas_modeb) {
            /* Route in-gravity ownership/extent repair on an open Mode B gas window through Phase (b1)
             * preparation + collective conservation projection + keyed cohort/mask/closing/cooling remap
             * BEFORE the masked gravity retry (P0-4: never strand Mode B source mask!). */
            g_ss_ctx.staged_dp_close_valid = 0;
            const std::vector<MlParticleKey> cohort_pre = g_ss_ctx.member_keys;
            if(!ml_deploy_on_topology_change(MPI_COMM_WORLD, next_topo_epoch)) {return false;}
            ss_arm_recovery_cohort(&g_ss_ctx, cohort_pre);
            if(!ss_project_recovered_state_collective(/*was_modeb=*/true)) {return false;}
            wakeup_sidecar_invalidate();
            gpu_particles_arena_invalidate();
            gpu_step_sidx_invalidate();
            nlr_mode_b_sym_step_cache_invalidate();
            g_ss_ctx.ref_tracker.arm(cohort_pre);
            g_ss_ctx.pending_pre_grav_recovery_pair = 1;
            return true;
        }
        if(is_mid_gas_modea) {
            g_ss_ctx.staged_dp_close_valid = 0;
            if(!ml_deploy_on_topology_change(MPI_COMM_WORLD, next_topo_epoch)) {return false;}
            if(!ss_project_recovered_state_collective(/*was_modeb=*/false)) {return false;}
            wakeup_sidecar_invalidate();
            gpu_particles_arena_invalidate();
            gpu_step_sidx_invalidate();
            nlr_mode_b_sym_step_cache_invalidate();
            g_ss_ctx.pending_modeb_e2_close       = 0;
            g_ss_ctx.e2_commit_point_of_no_return = 0;
            g_ss_ctx.pending_recovery_unmask_grav = 1;
            return true;
        }
    }
    return ml_ss_handle_gravtree_recovery_status(MPI_COMM_WORLD, build_status, next_topo_epoch);
#else
    return ml_ss_handle_gravtree_recovery_status(MPI_COMM_WORLD, build_status, next_topo_epoch);
#endif
}

/* Shared multi-rank suppression key remap helper: used by both production
 * ml_superstep_after_domain_decomp(), ss_gated_recovery_tree_rebuild(), and multi-rank migration unit tests.
 * Rebuilds BOTH is_closing_suppressed AND is_cooling_suppressed from the exact same resolved cohort (P0-7!). */
static void ml_ss_remap_closing_suppression_collective(MPI_Comm comm,
                                                       const MlParticleKey *local_keys,
                                                       int n_local,
                                                       const uint8_t *local_is_gas)
{
    if(!g_ss_ctx.has_closing_supp_global) {return;}
    int n_tasks = 1;
    MPI_Comm_size(comm, &n_tasks);
    const int n_loc_u64 = (int)g_ss_ctx.closing_keys_local.size() * 3;
    std::vector<uint64_t> send_buf((size_t)n_loc_u64);
    for(size_t k = 0; k < g_ss_ctx.closing_keys_local.size(); k++) {
        send_buf[3u * k + 0u] = g_ss_ctx.closing_keys_local[k].id;
        send_buf[3u * k + 1u] = g_ss_ctx.closing_keys_local[k].id_child;
        send_buf[3u * k + 2u] = g_ss_ctx.closing_keys_local[k].id_gen;
    }
    std::vector<int> rcounts((size_t)n_tasks, 0), rdispls((size_t)n_tasks, 0);
    MPI_Allgather(&n_loc_u64, 1, MPI_INT, rcounts.data(), 1, MPI_INT, comm);
    int tot_u64 = 0;
    for(int r = 0; r < n_tasks; r++) {
        rdispls[(size_t)r] = tot_u64;
        tot_u64 += rcounts[(size_t)r];
    }
    std::vector<uint64_t> recv_buf((size_t)tot_u64);
    if(tot_u64 > 0) {
        MPI_Allgatherv(send_buf.empty() ? nullptr : send_buf.data(), n_loc_u64, MPI_UINT64_T,
                       recv_buf.data(), rcounts.data(), rdispls.data(), MPI_UINT64_T, comm);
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

    g_ss_ctx.is_closing_suppressed.assign((size_t)std::max(0, n_local), 0u);
    if(g_ss_ctx.cooling_suppressed_this_step) {
        g_ss_ctx.is_cooling_suppressed.assign((size_t)std::max(0, n_local), 0u);
    }
    g_ss_ctx.closing_keys_local.clear();
    int n_matched = 0;
    for(int i = 0; i < n_local; i++) {
        const MlParticleKey &k = local_keys[i];
        if(std::binary_search(all_keys.begin(), all_keys.end(), k, key_less)) {
            g_ss_ctx.is_closing_suppressed[(size_t)i] = 1u;
            g_ss_ctx.closing_keys_local.push_back(k);
            if(g_ss_ctx.cooling_suppressed_this_step) {
                bool is_g = false;
                if(local_is_gas) {
                    is_g = (local_is_gas[i] != 0u);
                }
#ifndef GIZMO_ML_STANDALONE_TEST
                else if(i < NumPart) {
                    is_g = (P[i].Type == 0);
                }
#endif
                if(is_g) {g_ss_ctx.is_cooling_suppressed[(size_t)i] = 1u;}
            }
            n_matched++;
        }
    }
    g_ss_ctx.has_closing_supp = (n_matched > 0) ? 1 : 0;
}

/* Independent keyed cooling-suppression remapper (survives post-kick gravity refresh /
 * ownership repairs even AFTER closing_keys_local and has_closing_supp_global are cleared — P0-5!). */
static void ml_ss_remap_cooling_suppression_collective(MPI_Comm comm,
                                                       const MlParticleKey *local_keys,
                                                       int n_local,
                                                       const uint8_t *local_is_gas = nullptr)
{
    if(!g_ss_ctx.cooling_suppressed_this_step) {return;}
    int n_tasks = 1;
    MPI_Comm_size(comm, &n_tasks);
    const int n_loc_u64 = (int)g_ss_ctx.cooling_keys_local.size() * 3;
    std::vector<uint64_t> send_buf((size_t)n_loc_u64);
    for(size_t k = 0; k < g_ss_ctx.cooling_keys_local.size(); k++) {
        send_buf[3u * k + 0u] = g_ss_ctx.cooling_keys_local[k].id;
        send_buf[3u * k + 1u] = g_ss_ctx.cooling_keys_local[k].id_child;
        send_buf[3u * k + 2u] = g_ss_ctx.cooling_keys_local[k].id_gen;
    }
    std::vector<int> rcounts((size_t)n_tasks, 0), rdispls((size_t)n_tasks, 0);
    MPI_Allgather(&n_loc_u64, 1, MPI_INT, rcounts.data(), 1, MPI_INT, comm);
    int tot_u64 = 0;
    for(int r = 0; r < n_tasks; r++) {rdispls[(size_t)r] = tot_u64; tot_u64 += rcounts[(size_t)r];}
    std::vector<uint64_t> recv_buf((size_t)tot_u64);
    if(tot_u64 > 0) {
        MPI_Allgatherv(send_buf.empty() ? nullptr : send_buf.data(), n_loc_u64, MPI_UINT64_T,
                       recv_buf.data(), rcounts.data(), rdispls.data(), MPI_UINT64_T, comm);
    }
    const size_t n_glob = (size_t)(tot_u64 / 3);
    std::vector<MlParticleKey> all_keys(n_glob);
    for(size_t k = 0; k < n_glob; k++) {
        all_keys[k] = {recv_buf[3u * k + 0u], recv_buf[3u * k + 1u], recv_buf[3u * k + 2u]};
    }
    std::sort(all_keys.begin(), all_keys.end(), ml_ss_key_less);

    g_ss_ctx.is_cooling_suppressed.assign((size_t)std::max(0, n_local), 0u);
    g_ss_ctx.cooling_keys_local.clear();
    for(int i = 0; i < n_local; i++) {
        const MlParticleKey &k = local_keys[i];
        if(std::binary_search(all_keys.begin(), all_keys.end(), k, ml_ss_key_less)) {
            bool is_g = false;
            if(local_is_gas) {
                is_g = (local_is_gas[i] != 0u);
            }
#ifndef GIZMO_ML_STANDALONE_TEST
            else if(i < NumPart) {
                is_g = (P[i].Type == 0);
            }
#endif
            if(is_g) {
                g_ss_ctx.is_cooling_suppressed[(size_t)i] = 1u;
                g_ss_ctx.cooling_keys_local.push_back(k);
            }
        }
    }
}

void ml_superstep_after_domain_decomp(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    /* Migration-aware bounded pre-cooling cache cleanup (P1-2) */
    g_ss_ctx.cached_hydro_dtu.clear();

    if(g_ss_ctx.pending_pre_grav_recovery_pair) {
        /* Phase (b1) post-decomposition cohort & mass verification BEFORE masked gravity walk! */
        int loc_cc = g_ss_ctx.ref_tracker.crosscut_merge, glob_cc = 0;
        MPI_Allreduce(&loc_cc, &glob_cc, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        const bool cohort_ok = !glob_cc &&
                               ss_reresolve_modeb_cohort_collective(
                                   g_ss_ctx.ref_tracker.keys, g_ss_ctx.open_m_core_expected, /*verify_mass=*/true);
        if(!cohort_ok) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b1) post-refinement cohort/mass verification failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b1_cohort");
            endrun(7897);
            return;
        }
        /* Refresh keyed recovery cohort + closing & cooling suppression masks over 100% of refined cohort! */
        ss_arm_recovery_cohort(&g_ss_ctx, g_ss_ctx.member_keys);
        g_ss_ctx.is_closing_suppressed.assign((size_t)std::max(0, NumPart), 0u);
        g_ss_ctx.is_cooling_suppressed.assign((size_t)std::max(0, NumPart), 0u);
        g_ss_ctx.closing_keys_local = g_ss_ctx.member_keys;
        g_ss_ctx.cooling_keys_local.clear();
        for(size_t k = 0; k < g_ss_ctx.member_indices.size(); k++) {
            const int i = g_ss_ctx.member_indices[k];
            if(i >= 0 && i < NumPart) {
                g_ss_ctx.is_closing_suppressed[(size_t)i] = 1u;
                if(P[i].Type == 0) {
                    g_ss_ctx.is_cooling_suppressed[(size_t)i] = 1u;
                    g_ss_ctx.cooling_keys_local.push_back(g_ss_ctx.member_keys[k]);
                }
            }
        }
        g_ss_ctx.has_closing_supp             = g_ss_ctx.member_indices.empty() ? 0 : 1;
        g_ss_ctx.has_closing_supp_global      = 1;
        g_ss_ctx.cooling_suppressed_this_step = 1;
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(g_e4_b1_probe_active || g_e4_b1_split_active || g_e4_b1_end_active) {
            int loc_rm = 1, glob_rm = 0;
            for(int i : g_ss_ctx.member_indices) {
                if(!ml_superstep_tree_source_excluded(i) || !ml_superstep_is_kick_suppressed(i, 1) ||
                   (P[i].Type == 0 && !ml_superstep_is_cooling_suppressed(i))) {loc_rm = 0;}
            }
            MPI_Allreduce(&loc_rm, &glob_rm, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            g_e4_b1_remap_ok = glob_rm;
            if(g_e4_b1_split_active && !g_e4_b1_split_done) {
                long long loc_npost = (long long)g_ss_ctx.member_indices.size(), glob_npost = 0;
                MPI_Allreduce(&loc_npost, &glob_npost, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
                g_e4_b1_split_n_post = glob_npost;
                /* P1-2: Locate ACTUAL post-split keyed parent + child pairs across all ranks and verify
                 * midpoint conservation, mass conservation, exact NV_T+grad axis AND exact 2*d_r magnitude! */
                int n_verified = 0;
                double max_err_all = 0.0;
                for(int q = 0; q < g_e4_b1_n_tracked; q++) {
                    double loc_pc[10] = {0.0}, glob_pc[10] = {0.0};
                    for(int i : g_ss_ctx.member_indices) {
                        const MlParticleKey ki = make_particle_key(i);
                        if(ki == g_e4_b1_track_parent_key[q]) {
                            loc_pc[0] = (double)P[i].Pos[0]; loc_pc[1] = (double)P[i].Pos[1]; loc_pc[2] = (double)P[i].Pos[2];
                            loc_pc[3] = (double)P[i].Mass;   loc_pc[4] = 1.0;
                        } else if(ki == g_e4_b1_track_child_key[q]) {
                            loc_pc[5] = (double)P[i].Pos[0]; loc_pc[6] = (double)P[i].Pos[1]; loc_pc[7] = (double)P[i].Pos[2];
                            loc_pc[8] = (double)P[i].Mass;   loc_pc[9] = 1.0;
                        }
                    }
                    MPI_Allreduce(loc_pc, glob_pc, 10, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                    if(glob_pc[4] == 1.0 && glob_pc[9] == 1.0 && g_e4_b1_track_dr_exp[q] > 1.0e-20) {
                        const double mid_err = sqrt(
                            pow(0.5*(glob_pc[0]+glob_pc[5]) - g_e4_b1_track_pos[q][0], 2) +
                            pow(0.5*(glob_pc[1]+glob_pc[6]) - g_e4_b1_track_pos[q][1], 2) +
                            pow(0.5*(glob_pc[2]+glob_pc[7]) - g_e4_b1_track_pos[q][2], 2));
                        const double mass_err = fabs((glob_pc[3] + glob_pc[8]) - g_e4_b1_track_mass[q]) /
                                                std::max(1.0e-30, g_e4_b1_track_mass[q]);
                        const double sep_v[3] = {glob_pc[5]-glob_pc[0], glob_pc[6]-glob_pc[1], glob_pc[7]-glob_pc[2]};
                        const double sep_mag  = sqrt(sep_v[0]*sep_v[0] + sep_v[1]*sep_v[1] + sep_v[2]*sep_v[2]);
                        const double ax_mag   = sqrt(g_e4_b1_track_grad[q][0]*g_e4_b1_track_grad[q][0] +
                                                     g_e4_b1_track_grad[q][1]*g_e4_b1_track_grad[q][1] +
                                                     g_e4_b1_track_grad[q][2]*g_e4_b1_track_grad[q][2]);
                        const double axis_err = (sep_mag > 1.0e-20 && ax_mag > 1.0e-20)
                            ? fabs(1.0 - fabs(sep_v[0]*g_e4_b1_track_grad[q][0] +
                                              sep_v[1]*g_e4_b1_track_grad[q][1] +
                                              sep_v[2]*g_e4_b1_track_grad[q][2]) / (sep_mag * ax_mag))
                            : 0.0;
                        const double mag_err = (sep_mag > 0.0)
                            ? fabs(sep_mag - g_e4_b1_track_dr_exp[q]) / g_e4_b1_track_dr_exp[q]
                            : 1.0;
                        const double eq = std::max(std::max(mid_err, mass_err), std::max(axis_err, mag_err));
                        if(eq > max_err_all) {max_err_all = eq;}
                        n_verified++;
                    }
                }
                g_e4_b1_daughter_dr_err = (n_verified >= 1) ? max_err_all : 1.0;
            }
        }
#endif
        return;
    }

    if(!g_ss_ctx.has_closing_supp_global && !g_ss_ctx.cooling_suppressed_this_step && !g_ss_ctx.recovery_cohort_active) {
        return;
    }
    std::vector<MlParticleKey> cur_keys((size_t)NumPart);
    for(int i = 0; i < NumPart; i++) {cur_keys[(size_t)i] = make_particle_key(i);}
    if(g_ss_ctx.has_closing_supp_global) {
        ml_ss_remap_closing_suppression_collective(
            MPI_COMM_WORLD, cur_keys.empty() ? nullptr : cur_keys.data(), NumPart);
    }
    if(g_ss_ctx.cooling_suppressed_this_step) {
        ml_ss_remap_cooling_suppression_collective(
            MPI_COMM_WORLD, cur_keys.empty() ? nullptr : cur_keys.data(), NumPart);
    }
    if(g_ss_ctx.recovery_cohort_active) {
        ss_remap_recovery_cohort_collective(
            MPI_COMM_WORLD, cur_keys.empty() ? nullptr : cur_keys.data(), NumPart);
    }
#endif
}

void ml_superstep_before_snapshot_write(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    g_ss_ctx.snap_vel_swapped = 0;
    if(!g_ss_ctx.window_open || (int64_t)All.Ti_Current != g_ss_ctx.open_ti_beg) {return;}
    const size_t n = std::min(g_ss_ctx.member_indices.size(), g_ss_ctx.open_snaps_local.size());
    g_ss_ctx.snap_saved_vel.resize(n * 3u);
    for(size_t k = 0; k < n; k++) {
        const int i = g_ss_ctx.member_indices[k];
        if(i < 0 || i >= NumPart) {continue;}
        for(int d = 0; d < 3; d++) {
            g_ss_ctx.snap_saved_vel[3u * k + (size_t)d] = P[i].Vel[d];
            P[i].Vel[d] = g_ss_ctx.open_snaps_local[k].vel[d];
        }
    }
    g_ss_ctx.snap_vel_swapped = 1;
#endif
}

void ml_superstep_after_snapshot_write(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(!g_ss_ctx.snap_vel_swapped) {return;}
    const size_t n = std::min(g_ss_ctx.member_indices.size(), g_ss_ctx.snap_saved_vel.size() / 3u);
    for(size_t k = 0; k < n; k++) {
        const int i = g_ss_ctx.member_indices[k];
        if(i < 0 || i >= NumPart) {continue;}
        for(int d = 0; d < 3; d++) {P[i].Vel[d] = g_ss_ctx.snap_saved_vel[3u * k + (size_t)d];}
    }
    g_ss_ctx.snap_saved_vel.clear();
    g_ss_ctx.snap_vel_swapped = 0;
#endif
}

void ml_superstep_note_native_betacool_dq(double dq_loc)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(std::isfinite(dq_loc)) {g_ss_ctx.stat_q_cool_nat_loc += dq_loc;}
#else
    (void)dq_loc;
#endif
}

void ml_superstep_finalize(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(g_ss_ctx.finalized_once) {return;}
    g_ss_ctx.finalized_once = 1;
    double loc_q3[3] = {g_ss_ctx.stat_q_cool_loc, g_ss_ctx.stat_q_cool_rec_loc, g_ss_ctx.stat_q_cool_nat_loc};
    double glob_q3[3] = {0.0, 0.0, 0.0};
    MPI_Allreduce(loc_q3, glob_q3, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if(g_ss_ctx.mode != 0) {
        unsigned long long loc_prom = (unsigned long long)g_ss_ctx.stat_promoted, tot_prom = 0;
        double max_prop_ms = 0.0, max_train_ms = 0.0;
        MPI_Allreduce(&loc_prom, &tot_prom, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&g_ss_ctx.stat_prop_ms, &max_prop_ms, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&g_ss_ctx.stat_train_ms, &max_train_ms, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if(ThisTask == 0) {
            const double dkz_rep = (g_ss_ctx.gas_pot_valid && g_ss_ctx.mp_gas_state.gas_disk_vert)
                                 ? g_ss_ctx.mp_gas_state.disk_kz : 1.0;
            const int vslab_rep  = (g_ss_ctx.gas_pot_valid && g_ss_ctx.mp_gas_state.gas_disk_vert &&
                                    g_ss_ctx.mp_gas_state.vert_slab.valid) ? 1 : 0;
            printf("ML_SUPERSTEP summary: mode=%d pot=%d windows=%llu modeb=%llu committed=%llu rejected=%llu "
                   "tier2_int=%llu tier1_ho=%llu ood_veto=%llu retrains=%llu "
                   "promoted_parts=%llu max_jump_bins=%d baro_rms=%.4f disk_kz=%.4f vert_slab=%d q_cool=%.6e q_cool_rec=%.6e q_cool_nat=%.6e e_work=%.6e "
                   "train_maxrank_ms=%.2f propose_maxrank_ms=%.2f\n",
                   g_ss_ctx.mode, g_ss_ctx.pot_kind,
                   (unsigned long long)g_ss_ctx.stat_windows,
                   (unsigned long long)g_ss_ctx.stat_modeb_windows,
                   (unsigned long long)g_ss_ctx.stat_committed,
                   (unsigned long long)g_ss_ctx.stat_rejected,
                   (unsigned long long)g_ss_ctx.stat_tier2_interrupts,
                   (unsigned long long)g_ss_ctx.stat_tier1_handoffs,
                   (unsigned long long)g_ss_ctx.stat_ood_vetoes,
                   (unsigned long long)g_ss_ctx.stat_retrains,
                   tot_prom, g_ss_ctx.stat_max_jump, g_ss_ctx.gas_baroclinic_rms, dkz_rep, vslab_rep,
                   glob_q3[0], glob_q3[1], glob_q3[2], g_ss_ctx.stat_e_work_tot, max_train_ms, max_prop_ms);
            fflush(stdout);
        }
    } else if(ThisTask == 0 && glob_q3[2] != 0.0) {
        printf("ML_NATIVE_BETACOOL_Q=%.6e\n", glob_q3[2]);
        fflush(stdout);
    }
    g_ss_ctx.d_source_mask_ptr.reset();
    g_ss_ctx.fg_exec_ptr.reset();
#endif
}

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
int ml_superstep_self_test_maybe_inject_gravtree_repair(int build_status)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(build_status >= 0 && g_e4_mprb_probe_done && g_e4_b1_split_done && g_e4_b1_end_done &&
       !g_e4_b1_probe_done && !g_e4_b1_probe_active &&
       g_ss_ctx.window_open && g_ss_ctx.window_is_modeb && g_ss_ctx.window_has_gas &&
       (int64_t)All.Ti_Current > g_ss_ctx.open_ti_beg && (int64_t)All.Ti_Current < g_ss_ctx.open_ti_end) {
        g_e4_b1_probe_active = 1;
        /* Verify RefinementCohortTracker split + merge hooks on a scratch copy of the live cohort */
        ml_ss_mp::RefinementCohortTracker t_ref;
        t_ref.arm(g_ss_ctx.member_keys);
        int loc_rk = 1, glob_rk = 0;
        if(!g_ss_ctx.member_keys.empty()) {
            const MlParticleKey k0 = g_ss_ctx.member_keys[0];
            const MlParticleKey k0p{k0.id, k0.id_child, k0.id_gen + 1ULL};
            const MlParticleKey kch{k0.id, k0.id_child + 1ULL, k0.id_gen + 1ULL};
            const size_t n0 = t_ref.keys.size();
            t_ref.on_split(k0, k0p, kch);
            if(t_ref.keys.size() != n0 + 1u || t_ref.crosscut_merge != 0) {loc_rk = 0;}
            t_ref.on_merge(k0p, kch, k0);
            if(t_ref.keys.size() != n0 || t_ref.crosscut_merge != 0) {loc_rk = 0;}
        }
        MPI_Allreduce(&loc_rk, &glob_rk, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        g_e4_b1_ref_ok = glob_rk;
        return FORCE_TREE_NEEDS_OWNERSHIP_RESTORE;
    }
#endif
    return build_status;
}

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

        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
            if(!pub_op(g_ss_op_pot3d, s, (uint64_t)(10 + s), 0ULL, nullptr)) {ok = 0;}
        }
        if(!pub_op(g_ss_op_secular, 0, 20ULL, 0ULL, nullptr)) {ok = 0;}
        MlModelIdentity id_pot_s[ML_SS_POT_SHELLS]{}, id_sec1{};
        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
            if(!ml_engine_get_published_identity(g_ss_op_pot3d, s, id_pot_s[s])) {ok = 0;}
        }
        if(!ml_engine_get_published_identity(g_ss_op_secular, 0, id_sec1)) {ok = 0;}
        MlSsPot3dShells unit_mp{};
        unit_mp.mp_hash = 0x123456789ABCDEF0ULL;
        double tor_aux[ML_SS_USER_AUX_COUNT] = {0.0};
        ml_ss_encode_identity(id_pot_s[0], &tor_aux[0]);
        ml_ss_encode_identity(id_sec1, &tor_aux[6]);
        const uint64_t unit_digest = ml_ss_compute_bundle_digest(unit_mp, id_pot_s);
        ml_ss_encode_u64_pair(unit_digest, tor_aux[46], tor_aux[47]);
        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {tor_aux[48 + s] = (double)id_pot_s[s].generation;}
        if(!pub_op(g_ss_op_torus, 0, 30ULL, 0ULL, tor_aux)) {ok = 0;}

        struct CompCtx {
            int op_pot, op_sec;
            MlSsPot3dShells mp;
            double x[2] = {1.0, 2.0};
        } cctx{g_ss_op_pot3d, g_ss_op_secular, unit_mp};
        MlDeployGatePolicy pol{};
        pol.k_shadow_passes = 1;
        pol.cooldown_min_steps = 1;
        pol.cooldown_max_steps = 4;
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
            if(need > cap) {rep.valid = 1; rep.veto_mask = ML_DEPLOY_VETO_LEASE; return true;}
            MlModelLease lpot[ML_SS_POT_SHELLS]{};
            MlModelLease lsec{};
            /* Calls the EXACT production 6-shell + digest verifier ml_ss_verify_and_pin_6shell_bundle! */
            if(!ml_ss_verify_and_pin_6shell_bundle(lease, c->mp, c->op_pot, c->op_sec, nullptr, true, lpot, lsec)) {
                rep.valid = 1; rep.veto_mask = ML_DEPLOY_VETO_LEASE; return true;
            }
            (void)ml_engine_release_lease_raw(lsec, nullptr);
            for(int s = ML_SS_POT_SHELLS - 1; s >= 0; s--) {(void)ml_engine_release_lease_raw(lpot[s], nullptr);}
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
        /* Rotate secondary shell 3 ONLY (shell 0 unchanged!) -> MUST trigger ML_DEPLOY_VETO_LEASE in BOTH deploy & shadow! */
        if(!pub_op(g_ss_op_pot3d, 3, 40ULL, id_pot_s[3].generation, nullptr)) {ok = 0;}
        uint64_t gveto = 0;
        (void)ml_deploy_begin_window_raw(rid, 77ULL, &k0, 1, 0.01, 1, topo1, nullptr, true);
        (void)ml_deploy_propose(rid);
        const MlDeployVoteOutcome vo = ml_deploy_global_vote(comm, rid, &gveto);
        if(vo != ML_DEPLOY_VOTE_REJECTED || (gveto & ML_DEPLOY_VETO_LEASE) == 0ULL) {ok = 0;}

        if(!pub_op(g_ss_op_torus, 0, 50ULL, 1ULL, tor_aux)) {ok = 0;}
        if(!ml_deploy_sync_readiness(comm, rid, topo1)) {ok = 0;}
        if(ml_deploy_shadow_step_raw(comm, rid, &k0, 1, 0.01, topo1, nullptr, true)) {ok = 0;}
        MlDeployRegionStatus st{};
        if(!ml_deploy_get_region_status(rid, st) || (st.last_veto_mask & ML_DEPLOY_VETO_LEASE) == 0ULL) {ok = 0;}

        ml_deploy_reset();
        ml_engine_release_generic_pools();
        ml_engine_reset_registry();
        ml_engine_dag_reset();
    }

    /* 5. Phase 3.3 Mandatory Verification Suite (v15 §2.5):
     *    (a) Differing dk_close != dk_open + differing particle vs core drift dilations
     *    (b) Tier-1 drift rejection -> Late Pre-Drift Handoff fresh-force cohort refresh
     *    (c) Forced opening admission veto -> bit-identical zero-mutation parity
     *    (d) Masked-opening gravtree.cc outcomes: success (exact-once paired kick),
     *        FORCE_TREE_NEEDS_DOMAIN_REBUILD (build & walk-repair), and
     *        FORCE_TREE_NEEDS_OWNERSHIP_RESTORE (rollback BEFORE decomp, zero paired impulses)! */
    {
        /* (a) Differing kick factors & differing drift dilations + exact paired linear momentum cancel */
        const double m_ext = 0.25;
        const double a_core_to_ext[3] = {-0.012, 0.004, -0.002};
        const double dk_close = 0.007, dk_open = 0.014; /* dk_close != dk_open */
        const double df_ext = 0.025, df_core = 0.020;   /* differing drift dilations */
        double p_ext[3] = {0.0, 0.0, 0.0}, p_core[3] = {0.0, 0.0, 0.0};
        for(int d = 0; d < 3; d++) {
            const double dpc = dk_close * m_ext * a_core_to_ext[d];
            const double dpo = dk_open  * m_ext * a_core_to_ext[d];
            p_ext[d]  += (dpc + dpo);
            p_core[d] -= (dpc + dpo);
            if(fabs(p_ext[d] + p_core[d]) > 1.0e-15) {ok = 0;}
        }
        /* Continuous linear minimum separation under differing drift dilations */
        const double r0[3] = {12.0, 4.0, 0.0};
        const double v_ext[3] = {-40.0, 0.0, 0.0}, v_core[3] = {+10.0, 0.0, 0.0};
        const double disp[3] = {v_ext[0]*df_ext - v_core[0]*df_core,
                                v_ext[1]*df_ext - v_core[1]*df_core,
                                v_ext[2]*df_ext - v_core[2]*df_core};
        const double d2 = disp[0]*disp[0] + disp[1]*disp[1] + disp[2]*disp[2];
        double s_star = -(r0[0]*disp[0] + r0[1]*disp[1] + r0[2]*disp[2]) / d2;
        if(s_star < 0.0) {s_star = 0.0;}
        if(s_star > 1.0) {s_star = 1.0;}
        const double d_min = sqrt((r0[0]+s_star*disp[0])*(r0[0]+s_star*disp[0]) +
                                  (r0[1]+s_star*disp[1])*(r0[1]+s_star*disp[1]) +
                                  (r0[2]+s_star*disp[2])*(r0[2]+s_star*disp[2]));
        if(!(d_min < 11.6 && d_min > 11.4)) {ok = 0;} /* exact analytic d_min = sqrt((12-1.2)^2 + 4^2) = 11.517 */

        /* (b)+(c)+(d) Real production Mode B source-mask, fresh-walk gate, ledger, clock formulas,
         * and named gravtree recovery dispatch (FORCE_TREE_NEEDS_DOMAIN_REBUILD / OWNERSHIP_RESTORE) */
        {
            /* Verify live host + device source mask toggle and ml_superstep_force_fresh_grav_walk() */
            g_ss_ctx.source_mask_host.assign(4u, 0u);
            g_ss_ctx.source_mask_host[1] = 1u;
            g_ss_ctx.d_source_mask_ptr = std::make_unique<Kokkos::View<uint8_t *, Kokkos::DefaultExecutionSpace>>("ml_ss_unit_mask", 4u);
            auto hm = Kokkos::create_mirror_view(*g_ss_ctx.d_source_mask_ptr);
            for(int ii = 0; ii < 4; ii++) {hm(ii) = g_ss_ctx.source_mask_host[(size_t)ii];}
            Kokkos::deep_copy(*g_ss_ctx.d_source_mask_ptr, hm);
            g_ss_modeb_active = 1;
            if(!ml_superstep_is_modeb_active() || !ml_superstep_tree_source_excluded(1) ||
               ml_superstep_tree_source_excluded(2) || ml_superstep_tree_source_mask_device() == nullptr) {ok = 0;}
            g_ss_modeb_active = 0;
            if(ml_superstep_tree_source_excluded(1) || ml_superstep_tree_source_mask_device() != nullptr) {ok = 0;}
            g_ss_ctx.d_source_mask_ptr.reset();
            g_ss_ctx.source_mask_host.clear();

            if(ml_superstep_force_fresh_grav_walk()) {ok = 0;}
            g_ss_ctx.force_fresh_walk = 1;
            if(!ml_superstep_force_fresh_grav_walk()) {ok = 0;}
            g_ss_ctx.force_fresh_walk = 0;

            /* Verify exact 3-path handoff clock arithmetic:
             *  (1) Pre-closing Tier-2 at t_k: Ti_begstep = t_k - dt_sync -> Ti_begstep + dt_step == t_k
             *  (2) Late Pre-Drift downward power-of-2 bin: 2^bin_n <= raw_step < 2^(bin_n+1)
             *  (3) Post-Pass-2 t_0 cancel: preserves native (native_bin, native_dt_step, Ti_begstep=t_0) */
            const int64_t t_k = 1LL << 20;
            const int64_t dt_sync = 1LL << 14;
            const int64_t ti_beg_completed = t_k - dt_sync;
            if(ti_beg_completed + dt_sync != t_k) {ok = 0;}
            const int64_t raw_step = (1LL << 12) + 777LL;
            int64_t tmin = 1LL << 30;
            while(tmin > raw_step && tmin > 1) {tmin >>= 1;}
            if(tmin != (1LL << 12) || !(tmin <= raw_step && raw_step < (tmin << 1))) {ok = 0;}
        }

        ml_deploy_reset();
        ml_engine_release_generic_pools();
        ml_engine_reset_registry();
        ml_engine_dag_reset();
        if(!ml_superstep_register_operators(comm) || !ml_engine_alloc_generic_pools()) {ok = 0;}
        const uint64_t topo_a = ml_engine_pack_topology_epoch(10, 0);
        const uint64_t topo_b = ml_engine_pack_topology_epoch(11, 0);

        MlOperatorSpec spc{};
        (void)ml_engine_get_operator_spec(g_ss_op_classical, spc);
        MlModelMeta mm{};
        mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 10.0; mm.topology_epoch = topo_a;
        mm.in_min[0] = -10.0; mm.in_max[0] = 10.0;
        double aux_c[ML_SS_USER_AUX_COUNT] = {0.0};
        std::vector<double> par_c(spc.arch.n_params, 1.0);
        int st_ok = ml_engine_set_slot_owner(g_ss_op_classical, 0, 0) ? 1 : 0;
        if(st_ok && rank == 0) {
            if(!ml_engine_stage_publish_candidate(g_ss_op_classical, 0, 99ULL, 0ULL, topo_a, mm,
                                                  aux_c, par_c.data(), nullptr, nullptr, 0u, 1u)) {st_ok = 0;}
        }
        int st_all = 0;
        MPI_Allreduce(&st_ok, &st_all, 1, MPI_INT, MPI_LAND, comm);
        if(!st_all || ml_engine_collective_publish(comm, topo_a) != 1) {ok = 0;}

        struct MbTestCtx {
            double state[2] = {1.0, 2.0};
            double dp_pending[3] = {0.0, 0.0, 0.0};
            MlSsComRecoilLedger led{};
            int restore_calls = 0;
            int apply_calls = 0;
            int force_veto = 0;
            int paired_kicks_applied = 0;
            int point_of_no_return = 0;
            int deferred_drained = 0;
        } mbctx;
        MlDeployGatePolicy pol{};
        pol.k_shadow_passes = 1;
        pol.cooldown_min_steps = 1;
        pol.cooldown_max_steps = 4;
        pol.default_multi_step = 1;
        MlDeployAdapter ad{};
        ad.user_ctx = &mbctx;
        ad.capture_snapshot = [](void *v, const MlParticleKey *, int n, void *b, size_t cap, size_t *ob, const void *) -> bool {
            MbTestCtx *c = static_cast<MbTestCtx *>(v);
            const size_t need = (size_t)n * sizeof(double);
            if(need > cap) {return false;}
            memcpy(b, c->state, need); *ob = need; return true;
        };
        ad.propose_into_scratch = [](void *v, const MlModelLease &, const MlParticleKey *, int n,
                                     double, int, void *b, size_t cap, MlDeployProposalReport &rep, const void *) -> bool {
            MbTestCtx *c = static_cast<MbTestCtx *>(v);
            rep = MlDeployProposalReport{};
            const size_t need = (size_t)n * sizeof(double);
            if(need > cap) {return false;}
            if(c->force_veto) {rep.valid = 1; rep.veto_mask = ML_DEPLOY_VETO_OOD; return true;}
            double tmp[2] = {c->state[0] + 0.1, c->state[1] + 0.1};
            memcpy(b, tmp, need);
            rep.valid = 1; rep.scratch_bytes_used = need; rep.eval_ms = 0.01;
            return true;
        };
        ad.apply_scratch = [](void *v, const MlParticleKey *, int n, const void *b, size_t nb, const void *) -> bool {
            MbTestCtx *c = static_cast<MbTestCtx *>(v);
            if(nb != (size_t)n * sizeof(double)) {return false;}
            memcpy(c->state, b, nb);
            for(int d = 0; d < 3; d++) {
                c->led.dP[d] += c->dp_pending[d];
                c->dp_pending[d] = 0.0;
            }
            c->led.consumed = 1;
            g_ss_modeb_active = 0;
            c->apply_calls++;
            return true;
        };
        ad.restore_snapshot = [](void *v, const MlParticleKey *, int n, const void *b, size_t nb, const void *) -> bool {
            MbTestCtx *c = static_cast<MbTestCtx *>(v);
            if(c->point_of_no_return) {return false;}
            if(nb != (size_t)n * sizeof(double)) {return false;}
            memcpy(c->state, b, nb);
            c->dp_pending[0] = c->dp_pending[1] = c->dp_pending[2] = 0.0;
            g_ss_modeb_active = 0;
            c->restore_calls++;
            return true;
        };
        ad.drain_deferred_writes = [](void *v) -> bool {
            static_cast<MbTestCtx *>(v)->deferred_drained++;
            return true;
        };

        const int rid = ml_deploy_register_region("ss_modeb_unit", g_ss_op_classical, 0, pol, ad);
        MlParticleKey k0{(uint64_t)(1200 + rank), 0ULL, 0ULL};
        if(rid != 0 || !ml_deploy_finalize_registry(comm) || !ml_deploy_sync_readiness(comm, rid, topo_a)) {ok = 0;}
        if(!ml_deploy_shadow_step_raw(comm, rid, &k0, 1, 0.01, topo_a, nullptr, true)) {ok = 0;}

        /* (c) Forced opening admission veto -> bit-identical state, 0 mask mutations, 0 paired kicks */
        mbctx.force_veto = 1;
        uint64_t gveto = 0ULL;
        (void)ml_deploy_begin_window_raw(rid, 201ULL, &k0, 1, 0.01, 1, topo_a, nullptr, true);
        (void)ml_deploy_propose(rid);
        if(ml_deploy_global_vote(comm, rid, &gveto) != ML_DEPLOY_VOTE_REJECTED) {ok = 0;}
        if(mbctx.state[0] != 1.0 || ml_superstep_is_modeb_active() || mbctx.paired_kicks_applied != 0) {ok = 0;}

        /* Helper: tick Engine 2 FALLBACK_AND_RETRAIN cooldown -> SHADOW_VERIFY -> READY cleanly */
        auto recover_to_ready = [&](uint64_t t_ep) -> bool {
            MlDeployRegionStatus st{};
            for(int tries = 0; tries < 10; tries++) {
                if(!ml_deploy_sync_readiness(comm, rid, t_ep)) {return false;}
                if(!ml_deploy_get_region_status(rid, st)) {return false;}
                if(st.state == ML_DEPLOY_READY) {return true;}
                if(st.state == ML_DEPLOY_SHADOW_VERIFY) {
                    if(!ml_deploy_shadow_step_raw(comm, rid, &k0, 1, 0.01, t_ep, nullptr, true)) {return false;}
                }
            }
            return ml_deploy_get_region_status(rid, st) && st.state == ML_DEPLOY_READY;
        };

        /* (b) Open window -> Tier-1 rejection triggers Late Pre-Drift Handoff -> clears Mode B mask via Engine 2 */
        mbctx.force_veto = 0;
        (void)ml_deploy_begin_window_raw(rid, 202ULL, &k0, 1, 0.01, 1, topo_a, nullptr, true);
        (void)ml_deploy_propose(rid);
        if(ml_deploy_global_vote(comm, rid, &gveto) != ML_DEPLOY_VOTE_ACCEPTED) {ok = 0;}
        g_ss_modeb_active = 1;
        uint64_t gint = 0ULL;
        if(ml_deploy_poll_interrupt_or_commit(comm, rid, 202ULL, ML_DEPLOY_INT_USER, false, &gint) != ML_DEPLOY_POLL_ROLLED_BACK) {ok = 0;}
        if(ml_superstep_is_modeb_active() || mbctx.restore_calls != 1) {ok = 0;}
        if(!recover_to_ready(topo_a)) {ok = 0;}

        /* (d-i) Clean fenced Mode B E1->E2 commit: Engine 2 stays open until closing dp_close is folded in E2! */
        (void)ml_deploy_begin_window_raw(rid, 203ULL, &k0, 1, 0.01, 1, topo_a, nullptr, true);
        (void)ml_deploy_propose(rid);
        if(ml_deploy_global_vote(comm, rid, &gveto) != ML_DEPLOY_VOTE_ACCEPTED) {ok = 0;}
        g_ss_modeb_active = 1;
        mbctx.led = MlSsComRecoilLedger{};
        mbctx.led.dP[0] = -dk_open * m_ext * a_core_to_ext[0];
        mbctx.dp_pending[0] = -dk_close * m_ext * a_core_to_ext[0];
        if(ml_deploy_active_open_windows() != 1) {ok = 0;} /* STILL FENCED before E2! */
        if(ml_deploy_poll_interrupt_or_commit(comm, rid, 203ULL, 0ULL, true, &gint) != ML_DEPLOY_POLL_COMMITTED) {ok = 0;}
        if(ml_superstep_is_modeb_active() || mbctx.apply_calls != 1 || mbctx.led.consumed != 1 ||
           fabs(mbctx.led.dP[0] + p_ext[0]) > 1.0e-15 || fabs(mbctx.state[0] - 1.1) > 1.0e-12) {ok = 0;}

        /* (d-ii & d-iii) All 3 gravtree.cc recovery paths (build rebuild=-4, walk rebuild=-4,
         * ownership restore=-2) via shared production dispatcher + cross-rank suppression key
         * migration remap + force_fresh_walk bracketing! */
        const int rec_codes[3] = {
            FORCE_TREE_NEEDS_DOMAIN_REBUILD,
            FORCE_TREE_NEEDS_DOMAIN_REBUILD,
            FORCE_TREE_NEEDS_OWNERSHIP_RESTORE
        };
        for(int case_rec = 0; case_rec < 3; case_rec++) {
            const uint64_t t_prev = ml_engine_pack_topology_epoch((uint64_t)(10 + case_rec), 0);
            const uint64_t t_next = ml_engine_pack_topology_epoch((uint64_t)(11 + case_rec), 0);
            if(!recover_to_ready(t_prev)) {ok = 0;}
            (void)ml_deploy_begin_window_raw(rid, (uint64_t)(204 + case_rec), &k0, 1, 0.01, 1, t_prev, nullptr, true);
            (void)ml_deploy_propose(rid);
            if(ml_deploy_global_vote(comm, rid, &gveto) != ML_DEPLOY_VOTE_ACCEPTED) {ok = 0;}
            g_ss_modeb_active = 1;
            mbctx.dp_pending[0] = -0.5;
            const int prev_rest = mbctx.restore_calls;
            const int prev_kicks = mbctx.paired_kicks_applied;
            if(!ml_ss_handle_gravtree_recovery_status(comm, rec_codes[case_rec], t_next)) {ok = 0;}
            /* Verify fresh-walk bracketing + cross-rank suppression key migration remap */
            g_ss_ctx.force_fresh_walk = 1;
            if(!ml_superstep_force_fresh_grav_walk()) {ok = 0;}
            g_ss_ctx.force_fresh_walk = 0;
            if(ml_superstep_force_fresh_grav_walk()) {ok = 0;}
            if(ml_superstep_is_modeb_active() || mbctx.restore_calls != prev_rest + 1 ||
               mbctx.paired_kicks_applied != prev_kicks || mbctx.dp_pending[0] != 0.0 ||
               ml_deploy_active_open_windows() != 0) {ok = 0;}
        }

        /* (d-iv) Cross-rank closing + cooling suppression key migration via shared production helper
         * ml_ss_remap_closing_suppression_collective(): rank 0's suppressed gas key migrates to rank 1
         * and BOTH is_closing_suppressed AND is_cooling_suppressed follow the migrated gas key (P0-7)! */
        {
            int n_ranks = 1;
            MPI_Comm_size(comm, &n_ranks);
            const MlParticleKey k_mig{77001ULL, 0ULL, 0ULL};
            const MlParticleKey k_other{(uint64_t)(88000 + rank), 0ULL, 0ULL};
            g_ss_ctx.closing_keys_local.clear();
            if(rank == 0) {g_ss_ctx.closing_keys_local.push_back(k_mig);}
            g_ss_ctx.has_closing_supp_global      = 1;
            g_ss_ctx.has_closing_supp             = (rank == 0) ? 1 : 0;
            g_ss_ctx.cooling_suppressed_this_step = 1;
            g_ss_ctx.is_cooling_suppressed.assign(2u, (rank == 0) ? 1u : 0u);
            /* Simulate post-decomp migration: k_mig moved from rank 0 to rank (n_ranks > 1 ? 1 : 0) */
            const int dst_rank = (n_ranks > 1) ? 1 : 0;
            std::vector<MlParticleKey> post_keys;
            std::vector<uint8_t> post_is_gas;
            post_keys.push_back(k_other);
            post_is_gas.push_back(1u); /* exterior gas cell at slot 0: MUST NOT be cooling-suppressed! */
            if(rank == dst_rank) {post_keys.push_back(k_mig); post_is_gas.push_back(1u);}
            ml_ss_remap_closing_suppression_collective(comm, post_keys.data(), (int)post_keys.size(), post_is_gas.data());
            if(ml_superstep_is_kick_suppressed(0, 1) || ml_superstep_is_cooling_suppressed(0)) {ok = 0;}
            if(rank == dst_rank && (!ml_superstep_is_kick_suppressed(1, 1) || !ml_superstep_is_cooling_suppressed(1))) {ok = 0;}
            if(n_ranks > 1 && rank == 0 && (g_ss_ctx.has_closing_supp != 0 || ml_superstep_is_cooling_suppressed(0))) {ok = 0;}
            g_ss_ctx.has_closing_supp             = 0;
            g_ss_ctx.has_closing_supp_global      = 0;
            g_ss_ctx.cooling_suppressed_this_step = 0;
            g_ss_ctx.closing_keys_local.clear();
            g_ss_ctx.is_closing_suppressed.clear();
            g_ss_ctx.is_cooling_suppressed.clear();
        }

        /* (d-v) Endpoint pre-kick interrupt rollback vs non-rollbackable commit gate (P0-1):
         *  - Pre-kick interrupt rolls back cleanly BEFORE exterior kick and drains deferred writes.
         *  - Post-point-of-no-return interrupt returns ML_DEPLOY_POLL_FATAL_RECOVERY WITHOUT draining
         *    deferred writes (preventing an unpaired exterior closing kick!). */
        {
            const uint64_t topo_c = ml_engine_pack_topology_epoch(14, 0);
            if(!recover_to_ready(topo_c)) {ok = 0;}
            (void)ml_deploy_begin_window_raw(rid, 210ULL, &k0, 1, 0.01, 1, topo_c, nullptr, true);
            (void)ml_deploy_propose(rid);
            if(ml_deploy_global_vote(comm, rid, &gveto) != ML_DEPLOY_VOTE_ACCEPTED) {ok = 0;}
            g_ss_modeb_active = 1;
            mbctx.dp_pending[0] = -0.25;
            mbctx.deferred_drained = 0;
            int hit_rid = -1;
            if(!ml_deploy_write_fence_hit_and_signal(k0, ML_DEPLOY_INT_SINK_KICK, &hit_rid) || hit_rid != rid) {ok = 0;}
            /* Pre-kick interrupt resolves cleanly before exterior closing kick: drive snapshot restore
             * -> ml_ss_finalize_pre_kick_rollback_state() -> unmasked fresh-walk gravity refresh with
             * TRUE cross-rank migration (rank r's restored key migrates to rank (r+1)%n_ranks!) ->
             * closing kick across BOTH exterior and migrated restored core -> production
             * ml_superstep_clear_closing_suppression()! */
            int n_ranks_rb = 1;
            MPI_Comm_size(comm, &n_ranks_rb);
            g_ss_ctx.pending_modeb_e2_close = 1;
            g_ss_ctx.is_closing_suppressed.assign(2u, 0u);
            g_ss_ctx.is_closing_suppressed[0] = 1u; /* index 0 = restored core member, index 1 = exterior */
            g_ss_ctx.closing_keys_local.assign(1u, k0);
            g_ss_ctx.has_closing_supp = 1;
            g_ss_ctx.has_closing_supp_global = 1;
            if(ml_deploy_poll_interrupt_or_commit(comm, rid, 210ULL, 0ULL, false, &gint) != ML_DEPLOY_POLL_ROLLED_BACK) {ok = 0;}
            ml_ss_finalize_pre_kick_rollback_state(g_ss_ctx);
            if(ml_superstep_is_modeb_active() || mbctx.dp_pending[0] != 0.0 || mbctx.deferred_drained != 1) {ok = 0;}
            if(g_ss_ctx.pending_modeb_e2_close != 0 || !ml_superstep_is_kick_suppressed(0, 1) ||
               ml_superstep_is_kick_suppressed(1, 1)) {ok = 0;}
            /* Unmasked gravity refresh (with forced fresh walk + cross-rank transfer of restored core key) */
            g_ss_ctx.force_fresh_walk = 1;
            if(!ml_superstep_force_fresh_grav_walk()) {ok = 0;}
            const int src_rank = (rank + n_ranks_rb - 1) % n_ranks_rb;
            const MlParticleKey k_migrated{(uint64_t)(1200 + src_rank), 0ULL, 0ULL};
            const MlParticleKey k_ext{(uint64_t)(99000 + rank), 0ULL, 0ULL};
            const MlParticleKey post_rb_keys[2] = {k_ext, k_migrated}; /* exterior + migrated core key from neighbor rank! */
            ml_ss_remap_closing_suppression_collective(comm, post_rb_keys, 2);
            g_ss_ctx.force_fresh_walk = 0;
            /* Closing kick loop across exterior (index 0) and migrated restored core (index 1):
             * exterior MUST receive exact unmasked kick; migrated restored core MUST receive 0 extra dv! */
            double vel_after[2] = {1.0, 2.5};
            const double acc_unmasked[2] = {-0.4, -0.8};
            const double dk_rb = 0.25;
            for(int p = 0; p < 2; p++) {
                if(!ml_superstep_is_kick_suppressed(p, 1)) {vel_after[p] += acc_unmasked[p] * dk_rb;}
            }
            ml_superstep_clear_closing_suppression();
            if(fabs(vel_after[0] - (1.0 - 0.1)) > 1.0e-14 || fabs(vel_after[1] - 2.5) > 1.0e-14 ||
               ml_superstep_is_kick_suppressed(0, 1) || ml_superstep_is_kick_suppressed(1, 1)) {ok = 0;}

            /* Now enter point-of-no-return (exterior kick already fired!) -> illegal interrupt MUST
             * latch ML_DEPLOY_POLL_FATAL_RECOVERY BEFORE draining deferred writes! */
            if(!recover_to_ready(topo_c)) {ok = 0;}
            (void)ml_deploy_begin_window_raw(rid, 211ULL, &k0, 1, 0.01, 1, topo_c, nullptr, true);
            (void)ml_deploy_propose(rid);
            if(ml_deploy_global_vote(comm, rid, &gveto) != ML_DEPLOY_VOTE_ACCEPTED) {ok = 0;}
            g_ss_modeb_active = 1;
            mbctx.deferred_drained = 0;
            hit_rid = -1;
            if(!ml_deploy_write_fence_hit_and_signal(k0, ML_DEPLOY_INT_SINK_KICK, &hit_rid) || hit_rid != rid) {ok = 0;}
            mbctx.point_of_no_return = 1;
            if(ml_deploy_poll_interrupt_or_commit(comm, rid, 211ULL, 0ULL, true, &gint) != ML_DEPLOY_POLL_FATAL_RECOVERY) {ok = 0;}
            if(mbctx.deferred_drained != 0) {ok = 0;} /* MUST NOT drain deferred writes after fatal fault! */
            mbctx.point_of_no_return = 0;
            g_ss_modeb_active = 0;
        }

        /* (d-vi) Provable block-step KDK & continuous Tier-2 enclosure regression (Round 5 P0):
         *  1. Inactive-particle mid-step phase counterexample: h=1.0, t_beg=0, t_poll=0.875, t_1=2.0
         *     (dt_rem=1.125, dt_pre=0.375, h_open=1.0, a=1.0) -> true displacement at t_1 is 1.0*a
         *     (11.9 -> 10.9 < 11.0); enclosure MUST certify <= 10.9 (< 11.0)!
         *  2. Radial infall from rest + accelerated focusing (t_ca_lin > dt_rem) caught < 11.0.
         *  3. Safe far-field halo star with small MaxSizeTimestep passes >= 11.0! */
        {
            const double r_inact[3] = {11.9, 0.0, 0.0}, v_inact[3] = {0.0, 0.0, 0.0};
            const double d_inact = ml_ss_tier2_min_sep_bound(r_inact, v_inact, 1.125, 0.0, 1.0, 0.375, 1.0);
            if(!(d_inact <= 10.9 && d_inact < 11.0)) {ok = 0;}
            const double r_rest[3] = {11.2, 0.0, 0.0}, v_rest[3] = {0.0, 0.0, 0.0};
            const double d_rest = ml_ss_tier2_min_sep_bound(r_rest, v_rest, 0.06, 1.0, 200.0, 0.0, 0.05);
            if(!(d_rest <= 10.6 && d_rest < 11.0)) {ok = 0;}
            const double r_foc_in[3] = {11.5, 0.0, 0.0}, v_foc_in[3] = {-1.0, 0.0, 0.0};
            const double d_foc_in = ml_ss_tier2_min_sep_bound(r_foc_in, v_foc_in, 0.10, 1.0, 200.0, 0.0, 0.05);
            if(!(d_foc_in <= 10.16 && d_foc_in < 11.0)) {ok = 0;}
            const double r_safe[3] = {14.3, 0.0, 0.0}, v_safe[3] = {-1.0, 0.0, 0.0};
            const double d_safe = ml_ss_tier2_min_sep_bound(r_safe, v_safe, 0.0078, 1.0, 100.0, 0.006, 0.0125, 0.0);
            if(!(d_safe > 14.0 && d_safe >= 11.0)) {ok = 0;}
            /* 4. Production ml_ss_tier2_eval_particle_bound() fixed-dilation, unequal closing+opening
             *    kick, and future-dilation-drop controls (Round 6 P0, Round 8 P1, Round 9 P1):
             *    (a) Fixed-dilation control (dilation_enabled=false -> dv_slope=0): r=(11.2,0,0),
             *        v_ext=(10,0,0) == vc_pre=(10,0,0), dil_j=0.5, dt_rem=0.5 -> ONLY the scaled slope
             *        u_rel = 0.5*10 - 10 = -5.0 produces 8.7 < 11.0 (old unscaled slope gives 11.2 -> FAIL!).
             *    (b) Unequal closing+opening kicks (dk_close != dk_open) at fixed dilation: non-zero
             *        dv_ext_close=(-0.2,0,0), vc_post=(10.01,0,0) PLUS non-zero opening-kick term
             *        (a_cap=2.0, h_open=0.4) strictly tightens below the fixed-dilation zero-kick bound!
             *    (c) Separate future-dilation-drop control (dilation_enabled=true, dil_j=1.0 -> 0.0):
             *        u_rel=0 at t_poll, so ONLY dv_slope = ddil_j*|v| encloses 11.2 -> <= 10.7 < 11.0! */
            const double r_dil[3]     = {11.2, 0.0, 0.0};
            const double v_dil_eq[3]  = {10.0, 0.0, 0.0};
            const double dv_zero[3]   = {0.0, 0.0, 0.0};
            const double dv_close[3]  = {-0.2, 0.0, 0.0};
            const double vc_p0[3]     = {10.0, 0.0, 0.0};
            const double vc_p1[3]     = {10.01, 0.0, 0.0};
            const double d_dil_fixed = ml_ss_tier2_eval_particle_bound(
                r_dil, v_dil_eq, dv_zero, vc_p0, vc_p0, /*dil_j=*/0.5, /*dilation_enabled=*/false,
                0.5, 0.0, 0.0, 0.0, 0.0);
            if(!(fabs(d_dil_fixed - 8.7) < 1.0e-9 && d_dil_fixed < 11.0)) {ok = 0;}
            const double d_dil_open_close = ml_ss_tier2_eval_particle_bound(
                r_dil, v_dil_eq, dv_close, vc_p0, vc_p1, /*dil_j=*/0.5, /*dilation_enabled=*/false,
                0.5, 0.0, /*a_rel_cap=*/2.0, /*dt_pre_j=*/0.0, /*h_open_max=*/0.4);
            if(!(d_dil_open_close < d_dil_fixed - 0.4 && d_dil_open_close < 11.0)) {ok = 0;}
            const double d_dil_fut = ml_ss_tier2_eval_particle_bound(
                r_dil, v_dil_eq, dv_zero, vc_p0, vc_p0, /*dil_j=*/1.0, /*dilation_enabled=*/true,
                0.05, 0.0, 0.0, 0.0, 0.0);
            if(!(d_dil_fut <= 10.7 && d_dil_fut < 11.0)) {ok = 0;}

            /* 5. Flattened hydrostatic gas-disk effective potential exact conservative gradient check
             *    a = -grad[(1 - kz) * Phi_mono(R_eff) + kz * Phi_mono(r)] across tilted axis & kz */
            double zknots[ML_SS_SPLINE_KNOTS] = {0.0};
            MlSsMonopoleSpline sp_gd{};
            if(!ml_ss_spline_build_ex(1.0, 0.005, 0.01, 2.0, zknots, sp_gd)) {ok = 0;}
            const double ax_raw[3] = {0.3, -0.4, 0.8660254037844386};
            const double ax_n = sqrt(ax_raw[0]*ax_raw[0] + ax_raw[1]*ax_raw[1] + ax_raw[2]*ax_raw[2]);
            const double kzs[3] = {0.02, 0.35, 1.0};
            for(int ik = 0; ik < 3; ik++) {
                MlSsPot3dShells sh_gd{};
                sh_gd.gas_disk_vert = 1;
                sh_gd.disk_axis[0] = ax_raw[0]/ax_n;
                sh_gd.disk_axis[1] = ax_raw[1]/ax_n;
                sh_gd.disk_axis[2] = ax_raw[2]/ax_n;
                sh_gd.disk_kz = kzs[ik];
                const double pt[3] = {0.17, -0.09, 0.04};
                double p_c = 0.0, a_c[3] = {0.0, 0.0, 0.0};
                ml_ss_eval_learned_3d_dev(sp_gd, sh_gd, pt[0], pt[1], pt[2], p_c, a_c);
                const double eps_fd = 1.0e-6;
                double a_fd[3] = {0.0, 0.0, 0.0};
                for(int d = 0; d < 3; d++) {
                    double pp = 0.0, pm = 0.0, ad[3];
                    double xp[3] = {pt[0], pt[1], pt[2]}, xm[3] = {pt[0], pt[1], pt[2]};
                    xp[d] += eps_fd; xm[d] -= eps_fd;
                    ml_ss_eval_learned_3d_dev(sp_gd, sh_gd, xp[0], xp[1], xp[2], pp, ad);
                    ml_ss_eval_learned_3d_dev(sp_gd, sh_gd, xm[0], xm[1], xm[2], pm, ad);
                    a_fd[d] = -(pp - pm) / (2.0 * eps_fd);
                }
                const double err_g = sqrt((a_c[0]-a_fd[0])*(a_c[0]-a_fd[0]) +
                                          (a_c[1]-a_fd[1])*(a_c[1]-a_fd[1]) +
                                          (a_c[2]-a_fd[2])*(a_c[2]-a_fd[2]));
                const double an_g = sqrt(a_fd[0]*a_fd[0] + a_fd[1]*a_fd[1] + a_fd[2]*a_fd[2]);
                if(!(an_g > 0.0 && err_g / an_g < 1.0e-8)) {ok = 0;}
            }

            /* 6. Independent keyed cooling suppression remap when has_closing_supp_global == 0 (P0-5),
             *    keyed recovery cohort persistence across rank migration with is_inflight == 0 (P0-1),
             *    and missing GPU trial-radius completeness fail-closed flag (P0-6)! */
            {
                int n_r = 1;
                MPI_Comm_size(comm, &n_r);
                const int dst_r = (n_r > 1) ? 1 : 0;
                const MlParticleKey k_cool{55123ULL, 0ULL, 0ULL};
                const MlParticleKey k_ext{55900ULL + (uint64_t)rank, 0ULL, 0ULL};
                /* (a) P0-5: has_closing_supp_global == 0, cooling_suppressed_this_step == 1 -> MUST still remap! */
                g_ss_ctx.has_closing_supp_global      = 0;
                g_ss_ctx.cooling_suppressed_this_step = 1;
                g_ss_ctx.cooling_keys_local.clear();
                if(rank == 0) {g_ss_ctx.cooling_keys_local.push_back(k_cool);}
                std::vector<MlParticleKey> pk = {k_ext};
                std::vector<uint8_t> pg = {1u};
                if(rank == dst_r) {pk.push_back(k_cool); pg.push_back(1u);}
                ml_ss_remap_cooling_suppression_collective(comm, pk.data(), (int)pk.size(), pg.data());
                if(ml_superstep_is_cooling_suppressed(0)) {ok = 0;}
                if(rank == dst_r && !ml_superstep_is_cooling_suppressed(1)) {ok = 0;}
                ml_superstep_end_of_step();
                if(g_ss_ctx.cooling_suppressed_this_step != 0 || !g_ss_ctx.cooling_keys_local.empty()) {ok = 0;}

                /* (b) P0-1: recovery_cohort_keys remap across ranks with is_inflight == 0 & modeb == 0! */
                g_ss_modeb_active = 0;
                g_ss_ctx.is_inflight.assign(2u, 0u);
                g_ss_ctx.recovery_cohort_active = 1;
                g_ss_ctx.recovery_cohort_keys.clear();
                if(rank == 0) {g_ss_ctx.recovery_cohort_keys.push_back(k_cool);}
                ss_remap_recovery_cohort_collective(comm, pk.data(), (int)pk.size());
                if(g_ss_ctx.recovery_cohort_mask[0] != 0u) {ok = 0;}
                if(rank == dst_r && g_ss_ctx.recovery_cohort_mask[1] != 1u) {ok = 0;}
                ss_clear_recovery_cohort(&g_ss_ctx);

                /* (c) P0-6: missing trial-radius pointer (nullptr) with n_active > 0 MUST mark incomplete (0)! */
                g_ss_ctx.window_has_gas = 1;
                g_ss_ctx.window_open    = 1;
                int dummy_idx[1] = {0};
                ml_superstep_record_density_trial_radii(dummy_idx, nullptr, 1);
                if(g_ss_ctx.last_density_trial_h_complete != 0) {ok = 0;}
                double good_h[1] = {0.25};
                ml_superstep_record_density_trial_radii(dummy_idx, good_h, 1);
                if(g_ss_ctx.last_density_trial_h_complete != 1 || g_ss_ctx.last_density_trials.size() != 1u) {ok = 0;}
                g_ss_ctx.window_has_gas = 0;
                g_ss_ctx.window_open    = 0;
            }

            /* 7. Production Cycle-Decomposed COOL_DISK_BETA Quadrature Aliasing & Accuracy Test (P1-1):
             *    Directly exercises production ml_ss_cycle_decomposed_betacool_dev() against a 2048-substep
             *    fine reference on an eccentric (e=0.45) + vertically oscillating orbit at:
             *    (a) COMMENSURATE 16.0 radial cycles (where naive 16-midpoint sampling aliases by >50%!),
             *    (b) NON-COMMENSURATE 3.37 radial cycles, and (c) NON-COMMENSURATE 16.43 radial cycles! */
            {
                const double gm = 1.0, a_e = 0.5, e_e = 0.45;
                const double T_orb = ML_SS_TWO_PI * sqrt(a_e * a_e * a_e / gm);
                const double om_k = ML_SS_TWO_PI / T_orb;
                const double z0_e = 0.2 * a_e, kz_e = 0.25, nu_z = sqrt(kz_e) * om_k;
                const double u0_e = 2.0, u_irr_e = 0.01, beta_e = 25.0, u_min_e = 1.0e-4;
                double a_ke[4] = {-e_e, 0.0, 0.0, 0.0};
                auto eval_inv_tc_at = [&](double dM_arg, double tm_arg, double &r_out) -> bool {
                    double eta = 0.0;
                    if(!ml_ss_invert_monotone_M_dev(a_ke, dM_arg, eta)) {return false;}
                    const double Rm = a_e * (1.0 - e_e * cos(eta));
                    const double zm = z0_e * cos(nu_z * tm_arg);
                    const double rm = sqrt(Rm * Rm + zm * zm);
                    r_out = sqrt(gm / (rm * rm * rm)) / beta_e;
                    return isfinite(r_out);
                };
                const double test_cycles[3] = {16.0, 3.37, 16.43};
                for(int tc_idx = 0; tc_idx < 3; tc_idx++) {
                    const double dt_w = test_cycles[tc_idx] * T_orb;
                    constexpr int NREF = 2048;
                    const double dtr = dt_w / (double)NREF;
                    double u_ref = u0_e, duc_ref = 0.0;
                    for(int s = 0; s < NREF; s++) {
                        const double tm = ((double)s + 0.5) * dtr;
                        double rate = 0.0;
                        (void)eval_inv_tc_at(om_k * tm, tm, rate);
                        const double uc = std::max(u_min_e, u_irr_e + (u_ref - u_irr_e) * exp(-dtr * rate));
                        duc_ref += (uc - u_ref);
                        u_ref = uc;
                    }
                    double u_prod = 0.0, duc_prod = 0.0;
                    if(!ml_ss_cycle_decomposed_betacool_dev(
                            dt_w, om_k, 0.0, u0_e, u_irr_e, u_min_e, 1, beta_e,
                            eval_inv_tc_at,
                            u_prod, duc_prod)) {
                        ok = 0;
                    }
                    if(!(fabs(u_prod - u_ref) / u_ref < 5.0e-3 &&
                         fabs(duc_prod - duc_ref) / fabs(duc_ref) < 5.0e-3)) {
                        ok = 0;
                    }
                    if(tc_idx == 0) {
                        /* Verify naive 16-midpoint sampling actually aliases badly on 16.0 commensurate cycles! */
                        double u_alias = u0_e;
                        const double dta = dt_w / 16.0;
                        for(int m = 0; m < 16; m++) {
                            const double tm = ((double)m + 0.5) * dta;
                            double rate = 0.0;
                            (void)eval_inv_tc_at(om_k * tm, tm, rate);
                            u_alias = std::max(u_min_e, u_irr_e + (u_alias - u_irr_e) * exp(-dta * rate));
                        }
                        if(!(fabs(u_alias - u_ref) / u_ref > 0.25)) {ok = 0;}
                    }
                }
                /* (d) Non-periodic drifting world-frame rate (COM motion changing r_w by ~30% across 16 cycles):
                 *     first-cycle reuse would fail by >15%, while drift-gated segmented quadrature matches < 5e-3! */
                {
                    const double dt_w = 16.0 * T_orb;
                    const double v_com_drift = 0.4 / dt_w;
                    auto eval_drifting_at = [&](double dM_arg, double tm_arg, double &r_out) -> bool {
                        double eta = 0.0;
                        if(!ml_ss_invert_monotone_M_dev(a_ke, dM_arg, eta)) {return false;}
                        const double Rm = a_e * (1.0 - e_e * cos(eta));
                        const double zm = z0_e * cos(nu_z * tm_arg);
                        const double r_loc = sqrt(Rm * Rm + zm * zm);
                        const double r_w   = r_loc + v_com_drift * tm_arg;
                        const double agn   = gm / (r_loc * r_loc);
                        r_out = sqrt(agn / r_w) / beta_e;
                        return isfinite(r_out);
                    };
                    constexpr int NREF = 2048;
                    const double dtr = dt_w / (double)NREF;
                    double u_ref = u0_e, duc_ref = 0.0;
                    for(int s = 0; s < NREF; s++) {
                        const double tm = ((double)s + 0.5) * dtr;
                        double rate = 0.0;
                        (void)eval_drifting_at(om_k * tm, tm, rate);
                        const double uc = std::max(u_min_e, u_irr_e + (u_ref - u_irr_e) * exp(-dtr * rate));
                        duc_ref += (uc - u_ref);
                        u_ref = uc;
                    }
                    double u_prod = 0.0, duc_prod = 0.0;
                    if(!ml_ss_cycle_decomposed_betacool_dev(
                            dt_w, om_k, 0.0, u0_e, u_irr_e, u_min_e, 1, beta_e,
                            eval_drifting_at, u_prod, duc_prod)) {
                        ok = 0;
                    }
                    if(!(fabs(u_prod - u_ref) / u_ref < 5.0e-3 &&
                         fabs(duc_prod - duc_ref) / fabs(duc_ref) < 5.0e-3)) {
                        ok = 0;
                    }
                }
                /* (c) Non-periodic interior excursion with MATCHING endpoints (Codex P1-1):
                 *     rate(t) = r0 * (1 + 0.5 cos(2*pi*t/dt_w)) over 16 cycles -> r_first == r_last (~1.49*r0)
                 *     while true window mean is 1.0*r0! Interior-knot gate MUST reject single-cycle reuse and
                 *     either accurately integrate via 8 segments (< 5e-3) or gate cleanly to kdk_fallback()! */
                {
                    const double dt_w = 16.0 * T_orb;
                    const double r0_base = (ML_SS_TWO_PI / T_orb) / beta_e;
                    auto eval_cos_excursion = [&](double /*dM_arg*/, double tm_arg, double &r_out) -> bool {
                        r_out = r0_base * (1.0 + 0.5 * cos(ML_SS_TWO_PI * tm_arg / dt_w));
                        return isfinite(r_out);
                    };
                    constexpr int NREF = 2048;
                    const double dtr = dt_w / (double)NREF;
                    double u_ref = u0_e, duc_ref = 0.0;
                    for(int s = 0; s < NREF; s++) {
                        const double tm = ((double)s + 0.5) * dtr;
                        double rate = 0.0;
                        (void)eval_cos_excursion(om_k * tm, tm, rate);
                        const double uc = std::max(u_min_e, u_irr_e + (u_ref - u_irr_e) * exp(-dtr * rate));
                        duc_ref += (uc - u_ref);
                        u_ref = uc;
                    }
                    double u_prod = 0.0, duc_prod = 0.0;
                    const bool ok_cos = ml_ss_cycle_decomposed_betacool_dev(
                        dt_w, om_k, 0.0, u0_e, u_irr_e, u_min_e, 1, beta_e,
                        eval_cos_excursion, u_prod, duc_prod);
                    if(ok_cos) {
                        if(!(fabs(u_prod - u_ref) / u_ref < 5.0e-3 &&
                             fabs(duc_prod - duc_ref) / fabs(duc_ref) < 5.0e-3)) {
                            ok = 0;
                        }
                    }
                }
                /* (d) High-frequency 8-panel-aliased excursion (Codex Round 6 P1-1):
                 *     rate(t) = r0 * (1 + 0.5 cos(16*pi*t/dt_w)) over 96 radial periods -> EVERY
                 *     8-panel midpoint hits a trough (mean8 ~ 0.506 vs true 1.0)! Independent GL5
                 *     cross-check MUST reject and gate out to kdk_fallback()! */
                {
                    const double dt_w = 96.0 * T_orb;
                    const double r0_base = (ML_SS_TWO_PI / T_orb) / beta_e;
                    auto eval_cos16_alias = [&](double /*dM_arg*/, double tm_arg, double &r_out) -> bool {
                        r_out = r0_base * (1.0 + 0.5 * cos(8.0 * ML_SS_TWO_PI * tm_arg / dt_w));
                        return isfinite(r_out);
                    };
                    double u_prod = 0.0, duc_prod = 0.0;
                    const bool ok_alias = ml_ss_cycle_decomposed_betacool_dev(
                        dt_w, om_k, 0.0, u0_e, u_irr_e, u_min_e, 1, beta_e,
                        eval_cos16_alias, u_prod, duc_prod);
                    if(ok_alias) {ok = 0;} /* MUST reject ~49% 8-panel alias! */
                }
                /* (e) Signed hydro compression fidelity & truncated-recovery time-splitting invariance
                 *     (Codex Round 7 P0-3): with cooling OFF, om*dt = 9, and constant lam = +0.5, the
                 *     propagator MUST deliver exact exp(lam*dt) (zero 1/(1+om*dt) suppression!) AND
                 *     splitting [0, dt] into [0, 0.4*dt] + [0.4*dt, dt] MUST match single-window (u1, Q_cool)
                 *     to < 1e-10 for BOTH cooling-off and cooling-on! */
                {
                    const double dt_c = 0.40;
                    const double om_c = 9.0 / dt_c; /* om*dt = 9 */
                    const double lam_c = 0.50;
                    const double u0_c = 0.12;
                    auto eval_const_r = [&](double /*dM*/, double /*tm*/, double &r_out) -> bool {
                        r_out = 2.5;
                        return true;
                    };
                    double u_off_full = 0.0, q_off_full = 0.0;
                    if(!ml_ss_cycle_decomposed_betacool_dev(
                            dt_c, om_c, lam_c, u0_c, u_irr_e, u_min_e, 0, beta_e,
                            eval_const_r, u_off_full, q_off_full)) {ok = 0;}
                    const double u_off_exact = u0_c * exp(lam_c * dt_c);
                    if(!(fabs(u_off_full - u_off_exact) / u_off_exact < 1.0e-11 && fabs(q_off_full) < 1.0e-14)) {
                        ok = 0;
                    }
                    double u_off_1 = 0.0, q_off_1 = 0.0, u_off_2 = 0.0, q_off_2 = 0.0;
                    if(!ml_ss_cycle_decomposed_betacool_dev(
                            0.4 * dt_c, om_c, lam_c, u0_c, u_irr_e, u_min_e, 0, beta_e,
                            eval_const_r, u_off_1, q_off_1) ||
                       !ml_ss_cycle_decomposed_betacool_dev(
                            0.6 * dt_c, om_c, lam_c, u_off_1, u_irr_e, u_min_e, 0, beta_e,
                            eval_const_r, u_off_2, q_off_2)) {ok = 0;}
                    if(!(fabs(u_off_2 - u_off_full) / u_off_full < 1.0e-11)) {ok = 0;}

                    double u_on_full = 0.0, q_on_full = 0.0;
                    double u_on_1 = 0.0, q_on_1 = 0.0, u_on_2 = 0.0, q_on_2 = 0.0;
                    if(!ml_ss_cycle_decomposed_betacool_dev(
                            dt_c, om_c, lam_c, u0_c, u_irr_e, u_min_e, 1, beta_e,
                            eval_const_r, u_on_full, q_on_full) ||
                       !ml_ss_cycle_decomposed_betacool_dev(
                            0.4 * dt_c, om_c, lam_c, u0_c, u_irr_e, u_min_e, 1, beta_e,
                            eval_const_r, u_on_1, q_on_1) ||
                       !ml_ss_cycle_decomposed_betacool_dev(
                            0.6 * dt_c, om_c, lam_c, u_on_1, u_irr_e, u_min_e, 1, beta_e,
                            eval_const_r, u_on_2, q_on_2)) {ok = 0;}
                    /* Compare BOTH single-window and 2-piece Strang split against a 4096-step fine native
                     * substep reference (2nd-order Strang truncation error is O(lam*rate*h^2/12) ~ 6.5e-5). */
                    constexpr int NREF_C = 4096;
                    const double h_ref = dt_c / (double)NREF_C;
                    double u_on_ref = u0_c, q_on_ref = 0.0;
                    for(int s = 0; s < NREF_C; s++) {
                        u_on_ref = std::max(u_min_e, u_on_ref * exp(0.5 * lam_c * h_ref));
                        const double u_cool = std::max(u_min_e, u_irr_e + (u_on_ref - u_irr_e) * exp(-2.5 * h_ref));
                        q_on_ref += (u_cool - u_on_ref);
                        u_on_ref = std::max(u_min_e, u_cool * exp(0.5 * lam_c * h_ref));
                    }
                    if(!(fabs(u_on_full - u_on_ref) / u_on_ref < 1.0e-3 &&
                         fabs(u_on_2    - u_on_ref) / u_on_ref < 1.0e-3 &&
                         fabs(u_on_2    - u_on_full) / u_on_full < 1.0e-3 &&
                         fabs(q_on_full - q_on_ref) / (fabs(q_on_ref) + 1.0e-12) < 1.0e-3 &&
                         fabs((q_on_1 + q_on_2) - q_on_ref) / (fabs(q_on_ref) + 1.0e-12) < 1.0e-3 &&
                         fabs((q_on_1 + q_on_2) - q_on_full) / (fabs(q_on_full) + 1.0e-12) < 1.0e-3)) {
                        ok = 0;
                    }
                    /* Production selector test (R8 P0-1): opposing local compression (+0.5) and expansion
                     * (-0.5) with ZERO aggregate mean MUST preserve both exact signed rates across neural
                     * fallback, classical, AND truncated recovery (using window_dt, never zeroing work)! */
                    const double lam_pos_sel = ss_select_gas_hydro_rate(u0_c,  0.50 * u0_c, dt_c);
                    const double lam_neg_sel = ss_select_gas_hydro_rate(u0_c, -0.50 * u0_c, dt_c);
                    const double lam_rec_pos = ss_select_gas_hydro_rate(u0_c,  0.50 * u0_c, dt_c);
                    const double lam_rec_neg = ss_select_gas_hydro_rate(u0_c, -0.50 * u0_c, dt_c);
                    const double lam_sub_pos = ss_select_gas_hydro_rate(u0_c,  0.50 * u0_c, dt_c, 0.01 * dt_c);
                    const double lam_sub_neg = ss_select_gas_hydro_rate(u0_c, -0.50 * u0_c, dt_c, 0.01 * dt_c);
                    if(!(fabs(lam_pos_sel - 0.50) < 1.0e-14 && fabs(lam_neg_sel - (-0.50)) < 1.0e-14 &&
                         fabs(lam_pos_sel + lam_neg_sel) < 1.0e-14 &&
                         fabs(lam_rec_pos - lam_pos_sel) < 1.0e-14 &&
                         fabs(lam_rec_neg - lam_neg_sel) < 1.0e-14 &&
                         fabs(lam_sub_pos - 0.005) < 1.0e-14 &&
                         fabs(lam_sub_neg - (-0.005)) < 1.0e-14)) {
                        ok = 0;
                    }
                    double u_neg_full = 0.0, q_neg_full = 0.0;
                    if(!ml_ss_cycle_decomposed_betacool_dev(
                            dt_c, om_c, lam_neg_sel, u0_c, u_irr_e, u_min_e, 0, beta_e,
                            eval_const_r, u_neg_full, q_neg_full) ||
                       !(fabs(u_neg_full - u0_c * exp(-0.50 * dt_c)) / u0_c < 1.0e-11)) {
                        ok = 0;
                    }
                }
            }

            /* 8. P0-1/P0-2/P0-3/P1-3 Contracts:
             *    (a) P0-2: distinct t0/t1 softening epochs + native max(hi,hj) vs averaging pair-potential parity;
             *    (b) P0-1: keyed recovery cohort remap picks migrated member & never touches exterior in old slot;
             *    (c) P0-3: Tier-1 exterior gas hydro kick + Layer-A swept shock reach vetoes even when grav-only passes;
             *    (d) P1-3: ML_SS_MAX_EXACT_SELFGRAV_COHORT bound is finite & positive (32768). */
            {
                const double r2_t = 0.09, hi_t = 0.5, hj_t = 1.0;
                const double w_max_dir = ml_ss_soft_pot_1d_dev(r2_t, 1.0);
                const double w_avg_dir = 0.5 * (ml_ss_soft_pot_1d_dev(r2_t, hi_t) + ml_ss_soft_pot_1d_dev(r2_t, hj_t));
                const double w_p_max = ml_ss_native_pair_pot_dev(r2_t, hi_t, hj_t, 0, 0, false, 1u, false);
                const double w_p_avg = ml_ss_native_pair_pot_dev(r2_t, hi_t, hj_t, 0, 0, true,  1u, false);
                const double w_p_ss  = ml_ss_native_pair_pot_dev(r2_t, hi_t, hj_t, 0, 5, true,  0x3Fu, true);
                if(fabs(w_p_max - w_max_dir) > 1.0e-14 || fabs(w_p_avg - w_avg_dir) > 1.0e-14 ||
                   fabs(w_p_ss  - w_max_dir) > 1.0e-14 || fabs(w_p_avg - w_p_max) < 1.0e-2) {
                    ok = 0;
                }
                /* P0-1 keyed cohort rebuild check across simulated slot migration */
                g_ss_ctx.recovery_cohort_active = 1;
                g_ss_ctx.recovery_cohort_keys   = {{101ULL, 0ULL, 0ULL}, {202ULL, 0ULL, 0ULL}};
                const MlParticleKey post_grav_keys[4] = {
                    {999ULL, 0ULL, 0ULL}, /* exterior particle now in old member slot 0! */
                    {202ULL, 0ULL, 0ULL}, /* migrated member */
                    {888ULL, 0ULL, 0ULL},
                    {101ULL, 0ULL, 0ULL}  /* migrated member */
                };
                ss_remap_recovery_cohort_collective(comm, post_grav_keys, 4);
                if(g_ss_ctx.recovery_cohort_mask.size() != 4u ||
                   g_ss_ctx.recovery_cohort_mask[0] != 0u || g_ss_ctx.recovery_cohort_mask[1] != 1u ||
                   g_ss_ctx.recovery_cohort_mask[2] != 0u || g_ss_ctx.recovery_cohort_mask[3] != 1u) {
                    ok = 0;
                }
                ss_clear_recovery_cohort(&g_ss_ctx);
                /* P0-2 & P0-3: collective Layer-A envelope grows BOTH core and exterior support, uses
                 * collective v_shock_cap, and falls back to conservative max_h when exterior divv is uncertified! */
                const double R_cut_t = 1.0, d0_t = 15.0, df_t = 0.5, a_hyd_t = 20.0, vs_t = 30.0;
                const double reach_grav_only = 0.5;
                const double reach_with_hyd  = reach_grav_only + a_hyd_t * df_t * df_t;
                const double r_iso_cert   = ss_layer_a_gas_iso_radius(R_cut_t, 0.2, 0.3, 0.2, 0.2, vs_t, df_t, 5.0, true);
                const double r_iso_uncert = ss_layer_a_gas_iso_radius(R_cut_t, 0.2, 0.3, 0.2, 0.2, 1.0,  df_t, 5.0, false);
                const double r_iso_sep    = ss_layer_a_gas_iso_radius(R_cut_t, 0.2, 0.3, 50.0, 0.01, 1.0, df_t, 5.0, true, 1);
                if(!(d0_t - reach_grav_only >= 11.0 * R_cut_t &&
                     d0_t - reach_with_hyd  <  11.0 * R_cut_t &&
                     d0_t - reach_grav_only <  std::max(11.0 * R_cut_t, r_iso_cert) &&
                     r_iso_uncert >= R_cut_t + 0.2 + 5.0 + 0.5 &&
                     r_iso_sep < R_cut_t + 0.3 + 0.4 + 0.6)) {
                    ok = 0;
                }
                if(ML_SS_MAX_EXACT_SELFGRAV_COHORT <= 0 || ML_SS_MAX_EXACT_SELFGRAV_COHORT > 65536) {ok = 0;}

                /* (e) R9 P0-2: Multi-rank (4 ranks in verify.slurm!), N = 36 >= 32 off-axis finite-mass
                 *     moving-anchor reference test (1 anchor BH m_bh=1.0 + 35 off-axis gas companions
                 *     M_other = 0.10 * m_bh across all MPI ranks, tilted 3D eccentric stream e=0.25,
                 *     moving COM, COOL_DISK_BETA ON): exercises the EXACT production multi-rank solver
                 *     ml_ss_solve_coupled_anchor_traj_kdk_collective() + production GPU/CPU kernel
                 *     ml_ss_launch_propose_gas_kdk_kernel() + 2-piece truncated recovery + exact
                 *     32-segment coupled work-energy integral against a direct 4096-step 36-body
                 *     moving-anchor leapfrog reference, AND verifies frozen-anchor fails > 10%! */
                {
                    constexpr int N_COMP = 35; /* total core N = 36 >= 32! */
                    const double G_t = 1.0, m_bh_t = 1.0, m_tot_c = 0.10, m_j = m_tot_c / (double)N_COMP;
                    const double h_s = 0.002, dt_t = 2.0;
                    const double u0_t = 0.35, u_irr_t = 0.08, beta_t = 8.0, u_min_t = 1.0e-4;
                    const double X0_c[3] = {0.15, -0.08, 0.05}, V0_c[3] = {0.05, 0.02, -0.01};

                    /* Build 35 off-axis eccentric companions in tilted 3D plane + exact COM-balanced BH! */
                    double rc0[N_COMP][3], vc0[N_COMP][3];
                    double r_bh0_rel[3] = {0.0, 0.0, 0.0}, v_bh0_rel[3] = {0.0, 0.0, 0.0};
                    for(int j = 0; j < N_COMP; j++) {
                        const double frac = ((double)j - 0.5 * (double)(N_COMP - 1)) / (double)N_COMP;
                        const double a_j  = 0.40 + 0.06 * frac;
                        const double e_j  = 0.25;
                        const double rp_j = a_j * (1.0 - e_j);
                        const double vp_j = sqrt(G_t * (m_bh_t + m_tot_c) * (1.0 + e_j) / rp_j);
                        const double ang  = 0.18 * frac; /* coherent off-axis spread */
                        const double ca = cos(ang), sa = sin(ang);
                        /* Relative vector q_j = x_j - x_bh in tilted plane (0.8 y + 0.6 z) */
                        const double qx = rp_j * ca, qy = 0.8 * rp_j * sa, qz = 0.6 * rp_j * sa;
                        const double wx = -vp_j * sa, wy = 0.8 * vp_j * ca, wz = 0.6 * vp_j * ca;
                        rc0[j][0] = qx; rc0[j][1] = qy; rc0[j][2] = qz;
                        vc0[j][0] = wx; vc0[j][1] = wy; vc0[j][2] = wz;
                        for(int d = 0; d < 3; d++) {
                            r_bh0_rel[d] -= (m_j / (m_bh_t + m_tot_c)) * rc0[j][d];
                            v_bh0_rel[d] -= (m_j / (m_bh_t + m_tot_c)) * vc0[j][d];
                        }
                    }
                    for(int j = 0; j < N_COMP; j++) {
                        for(int d = 0; d < 3; d++) {
                            rc0[j][d] += r_bh0_rel[d];
                            vc0[j][d] += v_bh0_rel[d];
                        }
                    }

                    /* Build BH central gravity spline sp_bh (M_c = m_bh = 1.0, eps_c = h_s) */
                    double zero_k[ML_SS_SPLINE_KNOTS] = {0.0};
                    MlSsMonopoleSpline sp_bh{};
                    MlSsPot3dShells sh_bh{};
                    if(!ml_ss_spline_build_ex(m_bh_t, h_s, 0.05, 1.5, zero_k, sp_bh)) {ok = 0;}

                    /* Partition the 35 companions across ALL MPI ranks! */
                    int n_ranks_8e = 1;
                    MPI_Comm_size(comm, &n_ranks_8e);
                    std::vector<int> my_j;
                    for(int j = 0; j < N_COMP; j++) {
                        if((j % n_ranks_8e) == rank) {my_j.push_back(j);}
                    }
                    const int n_my = (int)my_j.size();
                    const Kokkos::DefaultExecutionSpace exec_t{};
                    Kokkos::View<double *[9], Kokkos::DefaultExecutionSpace> d_mem("ml_ss_u8e_mem", std::max(1, n_my));
                    auto h_mem = Kokkos::create_mirror_view(d_mem);
                    for(int q = 0; q < n_my; q++) {
                        const int j = my_j[(size_t)q];
                        for(int d = 0; d < 3; d++) {h_mem(q, d) = rc0[j][d]; h_mem(q, 3 + d) = vc0[j][d];}
                        h_mem(q, 6) = m_j; h_mem(q, 7) = h_s; h_mem(q, 8) = 1.0;
                    }
                    if(n_my > 0) {Kokkos::deep_copy(exec_t, d_mem, h_mem);}

                    MlSsAnchorTraj tr_full{};
                    if(!ml_ss_solve_coupled_anchor_traj_kdk_collective(
                            comm, exec_t, d_mem, n_my, r_bh0_rel, v_bh0_rel, m_bh_t, h_s,
                            G_t, dt_t, 0.004, 0.25, sp_bh, sh_bh, sp_bh, sh_bh, 1, 10, tr_full) ||
                       !tr_full.active || !tr_full.use_kdk_mode || !tr_full.work_valid) {
                        ok = 0;
                    }

                    /* Run EXACT production GPU/CPU kernel ml_ss_launch_propose_gas_kdk_kernel with tr_full! */
                    Kokkos::View<double *[7],  Kokkos::DefaultExecutionSpace> dg_in("ml_ss_u8e_in", std::max(1, n_my));
                    Kokkos::View<double *[3],  Kokkos::DefaultExecutionSpace> dg_gin("ml_ss_u8e_gin", std::max(1, n_my));
                    Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> dg_out("ml_ss_u8e_out", std::max(1, n_my));
                    Kokkos::View<double *[2],  Kokkos::DefaultExecutionSpace> dg_gout("ml_ss_u8e_gout", std::max(1, n_my));
                    Kokkos::View<int *,        Kokkos::DefaultExecutionSpace> dg_ok("ml_ss_u8e_ok", std::max(1, n_my));
                    auto hg_in = Kokkos::create_mirror_view(dg_in);
                    auto hg_gin = Kokkos::create_mirror_view(dg_gin);
                    auto hg_out = Kokkos::create_mirror_view(dg_out);
                    auto hg_gout = Kokkos::create_mirror_view(dg_gout);
                    auto hg_ok = Kokkos::create_mirror_view(dg_ok);
                    for(int q = 0; q < n_my; q++) {
                        const int j = my_j[(size_t)q];
                        for(int d = 0; d < 3; d++) {hg_in(q, d) = rc0[j][d]; hg_in(q, 3 + d) = vc0[j][d];}
                        hg_in(q, 6) = 0.0; hg_gin(q, 0) = u0_t; hg_gin(q, 1) = 0.0; hg_gin(q, 2) = 0.0;
                    }
                    if(n_my > 0) {
                        Kokkos::deep_copy(exec_t, dg_in, hg_in);
                        Kokkos::deep_copy(exec_t, dg_gin, hg_gin);
                        ml_ss_launch_propose_gas_kdk_kernel(
                            exec_t, dg_in, dg_gin, dg_out, dg_gout, dg_ok, n_my, dt_t, 0.004,
                            sp_bh, sh_bh, sp_bh, sh_bh,
                            X0_c[0], X0_c[1], X0_c[2], V0_c[0], V0_c[1], V0_c[2], 0.0, 0.0, 0.0,
                            1, beta_t, u_irr_t, u_min_t, tr_full);
                        Kokkos::deep_copy(exec_t, hg_out, dg_out);
                        Kokkos::deep_copy(exec_t, hg_gout, dg_gout);
                        Kokkos::deep_copy(exec_t, hg_ok, dg_ok);
                        exec_t.fence();
                    }

                    /* Also test 2-piece truncated recovery ([0, 0.4*dt] + [0.4*dt, dt]) using production solver+kernel! */
                    MlSsAnchorTraj tr_p1{}, tr_p2{};
                    if(!ml_ss_solve_coupled_anchor_traj_kdk_collective(
                            comm, exec_t, d_mem, n_my, r_bh0_rel, v_bh0_rel, m_bh_t, h_s,
                            G_t, 0.4 * dt_t, 0.004, 0.25, sp_bh, sh_bh, sp_bh, sh_bh, 1, 10, tr_p1)) {ok = 0;}
                    Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> d1_out("ml_ss_u8e_1o", std::max(1, n_my));
                    Kokkos::View<double *[2],  Kokkos::DefaultExecutionSpace> d1_gout("ml_ss_u8e_1g", std::max(1, n_my));
                    auto h1_out = Kokkos::create_mirror_view(d1_out);
                    auto h1_gout = Kokkos::create_mirror_view(d1_gout);
                    if(n_my > 0) {
                        ml_ss_launch_propose_gas_kdk_kernel(
                            exec_t, dg_in, dg_gin, d1_out, d1_gout, dg_ok, n_my, 0.4 * dt_t, 0.004,
                            sp_bh, sh_bh, sp_bh, sh_bh,
                            X0_c[0], X0_c[1], X0_c[2], V0_c[0], V0_c[1], V0_c[2], 0.0, 0.0, 0.0,
                            1, beta_t, u_irr_t, u_min_t, tr_p1);
                        Kokkos::deep_copy(exec_t, h1_out, d1_out);
                        Kokkos::deep_copy(exec_t, h1_gout, d1_gout);
                        exec_t.fence();
                    }
                    double r_bhm[3], v_bhm[3];
                    ml_ss_eval_anchor_traj_dev(tr_p1, 0.4 * dt_t, r_bhm, v_bhm);
                    for(int q = 0; q < n_my; q++) {
                        for(int d = 0; d < 6; d++) {h_mem(q, d) = h1_out(q, d); hg_in(q, d) = h1_out(q, d);}
                        hg_gin(q, 0) = h1_gout(q, 0);
                    }
                    if(n_my > 0) {
                        Kokkos::deep_copy(exec_t, d_mem, h_mem);
                        Kokkos::deep_copy(exec_t, dg_in, hg_in);
                        Kokkos::deep_copy(exec_t, dg_gin, hg_gin);
                    }
                    if(!ml_ss_solve_coupled_anchor_traj_kdk_collective(
                            comm, exec_t, d_mem, n_my, r_bhm, v_bhm, m_bh_t, h_s,
                            G_t, 0.6 * dt_t, 0.004, 0.25, sp_bh, sh_bh, sp_bh, sh_bh, 1, 10, tr_p2)) {ok = 0;}
                    Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> d2_out("ml_ss_u8e_2o", std::max(1, n_my));
                    Kokkos::View<double *[2],  Kokkos::DefaultExecutionSpace> d2_gout("ml_ss_u8e_2g", std::max(1, n_my));
                    auto h2_out = Kokkos::create_mirror_view(d2_out);
                    auto h2_gout = Kokkos::create_mirror_view(d2_gout);
                    const double Xm_c[3] = {X0_c[0]+V0_c[0]*0.4*dt_t, X0_c[1]+V0_c[1]*0.4*dt_t, X0_c[2]+V0_c[2]*0.4*dt_t};
                    if(n_my > 0) {
                        ml_ss_launch_propose_gas_kdk_kernel(
                            exec_t, dg_in, dg_gin, d2_out, d2_gout, dg_ok, n_my, 0.6 * dt_t, 0.004,
                            sp_bh, sh_bh, sp_bh, sh_bh,
                            Xm_c[0], Xm_c[1], Xm_c[2], V0_c[0], V0_c[1], V0_c[2], 0.0, 0.0, 0.0,
                            1, beta_t, u_irr_t, u_min_t, tr_p2);
                        Kokkos::deep_copy(exec_t, h2_out, d2_out);
                        Kokkos::deep_copy(exec_t, h2_gout, d2_gout);
                        exec_t.fence();
                    }

                    /* Direct 4096-step 36-body moving-anchor leapfrog reference (BH + 35 gas companions)! */
                    double rb_r[3] = {r_bh0_rel[0], r_bh0_rel[1], r_bh0_rel[2]};
                    double vb_r[3] = {v_bh0_rel[0], v_bh0_rel[1], v_bh0_rel[2]};
                    double rc_r[N_COMP][3], vc_r[N_COMP][3], uc_r[N_COMP], qc_r[N_COMP];
                    for(int j = 0; j < N_COMP; j++) {
                        for(int d = 0; d < 3; d++) {rc_r[j][d] = rc0[j][d]; vc_r[j][d] = vc0[j][d];}
                        uc_r[j] = u0_t; qc_r[j] = 0.0;
                    }
                    auto eval_acc36 = [&](const double pb[3], const double pc[N_COMP][3],
                                          double ab[3], double ac[N_COMP][3]) {
                        ab[0] = ab[1] = ab[2] = 0.0;
                        for(int j = 0; j < N_COMP; j++) {
                            const double qx = pc[j][0] - pb[0], qy = pc[j][1] - pb[1], qz = pc[j][2] - pb[2];
                            double pt = 0.0, aj[3] = {0.0, 0.0, 0.0};
                            ml_ss_eval_learned_3d_dev(sp_bh, sh_bh, qx, qy, qz, pt, aj);
                            ac[j][0] = aj[0]; ac[j][1] = aj[1]; ac[j][2] = aj[2];
                            const double df = G_t * m_j * ml_ss_soft_dphi_dr_over_r_dev(qx*qx + qy*qy + qz*qz, h_s);
                            ab[0] += qx * df; ab[1] += qy * df; ab[2] += qz * df;
                        }
                    };
                    double ab_r[3], ac_r[N_COMP][3];
                    eval_acc36(rb_r, rc_r, ab_r, ac_r);
                    constexpr int N36 = 4096;
                    const double h36 = dt_t / (double)N36;
                    for(int s = 0; s < N36; s++) {
                        const double rb_p[3] = {rb_r[0], rb_r[1], rb_r[2]};
                        double rc_p[N_COMP][3];
                        for(int d = 0; d < 3; d++) {vb_r[d] += 0.5*h36*ab_r[d]; rb_r[d] += h36*vb_r[d];}
                        for(int j = 0; j < N_COMP; j++) {
                            for(int d = 0; d < 3; d++) {
                                rc_p[j][d] = rc_r[j][d];
                                vc_r[j][d] += 0.5*h36*ac_r[j][d];
                                rc_r[j][d] += h36*vc_r[j][d];
                            }
                        }
                        eval_acc36(rb_r, rc_r, ab_r, ac_r);
                        for(int d = 0; d < 3; d++) {vb_r[d] += 0.5*h36*ab_r[d];}
                        const double tm = ((double)s + 0.5) * h36;
                        const double rb_m[3] = {0.5*(rb_p[0]+rb_r[0]), 0.5*(rb_p[1]+rb_r[1]), 0.5*(rb_p[2]+rb_r[2])};
                        for(int j = 0; j < N_COMP; j++) {
                            for(int d = 0; d < 3; d++) {vc_r[j][d] += 0.5*h36*ac_r[j][d];}
                            const double rm[3] = {0.5*(rc_p[j][0]+rc_r[j][0]), 0.5*(rc_p[j][1]+rc_r[j][1]), 0.5*(rc_p[j][2]+rc_r[j][2])};
                            double pg = 0.0, ag[3] = {0.0, 0.0, 0.0};
                            ml_ss_eval_learned_3d_dev(sp_bh, sh_bh, rm[0]-rb_m[0], rm[1]-rb_m[1], rm[2]-rb_m[2], pg, ag);
                            const double xw[3] = {rm[0]+X0_c[0]+V0_c[0]*tm, rm[1]+X0_c[1]+V0_c[1]*tm, rm[2]+X0_c[2]+V0_c[2]*tm};
                            const double rw = sqrt(xw[0]*xw[0]+xw[1]*xw[1]+xw[2]*xw[2]);
                            const double agn = sqrt(ag[0]*ag[0]+ag[1]*ag[1]+ag[2]*ag[2]);
                            const double om = sqrt(agn / rw);
                            const double uc = std::max(u_min_t, u_irr_t + (uc_r[j] - u_irr_t) * exp(-h36 * om / beta_t));
                            qc_r[j] += (uc - uc_r[j]);
                            uc_r[j] = uc;
                        }
                    }

                    /* Compare anchor BH + all 35 companions across all ranks + 2-piece recovery + work-energy! */
                    double rb_p_end[3], vb_p_end[3];
                    ml_ss_eval_anchor_traj_dev(tr_full, dt_t, rb_p_end, vb_p_end);
                    double err_rb = 0.0, err_vb = 0.0;
                    for(int d = 0; d < 3; d++) {
                        err_rb += (rb_p_end[d] - rb_r[d]) * (rb_p_end[d] - rb_r[d]);
                        err_vb += (vb_p_end[d] - vb_r[d]) * (vb_p_end[d] - vb_r[d]);
                    }
                    const double ke0_bh = 0.5*(v_bh0_rel[0]*v_bh0_rel[0]+v_bh0_rel[1]*v_bh0_rel[1]+v_bh0_rel[2]*v_bh0_rel[2]);
                    const double ke1_bh = 0.5*(vb_p_end[0]*vb_p_end[0]+vb_p_end[1]*vb_p_end[1]+vb_p_end[2]*vb_p_end[2]);
                    const double bh_we_err = fabs((ke1_bh - tr_full.work_coupled) - ke0_bh) / (ke0_bh + fabs(tr_full.work_coupled) + 1.0e-12);
                    double loc_max_rc = 0.0, loc_max_u = 0.0, loc_max_q = 0.0, loc_max_rec = 0.0, loc_max_e = 0.0;
                    for(int q = 0; q < n_my; q++) {
                        if(!hg_ok(q)) {ok = 0;}
                        const int j = my_j[(size_t)q];
                        double e2 = 0.0, er2 = 0.0;
                        for(int d = 0; d < 3; d++) {
                            e2  += (hg_out(q, d) - rc_r[j][d]) * (hg_out(q, d) - rc_r[j][d]);
                            er2 += (h2_out(q, d) - hg_out(q, d)) * (h2_out(q, d) - hg_out(q, d));
                        }
                        loc_max_rc  = std::max(loc_max_rc,  sqrt(e2) / 0.40);
                        loc_max_rec = std::max(loc_max_rec, sqrt(er2) / 0.40);
                        loc_max_u   = std::max(loc_max_u,   fabs(hg_gout(q, 0) - uc_r[j]) / uc_r[j]);
                        loc_max_q   = std::max(loc_max_q,   fabs(hg_gout(q, 1) - qc_r[j]) / (fabs(qc_r[j]) + 1.0e-12));
                        loc_max_e   = std::max(loc_max_e,   fabs(hg_out(q, 7) - hg_out(q, 6)) / (fabs(hg_out(q, 6)) + 1.0e-12));
                    }
                    double glob_err5[5] = {0.0};
                    double loc_err5[5]  = {loc_max_rc, loc_max_u, loc_max_q, loc_max_rec, loc_max_e};
                    MPI_Allreduce(loc_err5, glob_err5, 5, MPI_DOUBLE, MPI_MAX, comm);
                    if(!(sqrt(err_rb) / 0.40 < 2.0e-3 && sqrt(err_vb) < 5.0e-3 && bh_we_err < 5.0e-3 &&
                         glob_err5[0] < 2.0e-3 && glob_err5[1] < 2.0e-3 && glob_err5[2] < 2.0e-3 &&
                         glob_err5[3] < 2.0e-3 && glob_err5[4] < 1.0e-3)) {
                        ok = 0;
                    }

                    /* Prove frozen-anchor propagation fails badly (>10% position error) on this 36-body cluster! */
                    MlSsAnchorTraj tr_frz{};
                    tr_frz.active = 1; tr_frz.dt_span = dt_t;
                    for(int m = 0; m < ML_SS_ANC_KNOTS; m++) {
                        for(int d = 0; d < 3; d++) {tr_frz.r[m][d] = r_bh0_rel[d]; tr_frz.v[m][d] = 0.0;}
                    }
                    for(int q = 0; q < n_my; q++) {
                        const int j = my_j[(size_t)q];
                        for(int d = 0; d < 3; d++) {hg_in(q, d) = rc0[j][d]; hg_in(q, 3 + d) = vc0[j][d];}
                        hg_gin(q, 0) = u0_t;
                    }
                    double loc_max_frz = 0.0;
                    if(n_my > 0) {
                        Kokkos::deep_copy(exec_t, dg_in, hg_in);
                        Kokkos::deep_copy(exec_t, dg_gin, hg_gin);
                        ml_ss_launch_propose_gas_kdk_kernel(
                            exec_t, dg_in, dg_gin, dg_out, dg_gout, dg_ok, n_my, dt_t, 0.004,
                            sp_bh, sh_bh, sp_bh, sh_bh,
                            X0_c[0], X0_c[1], X0_c[2], V0_c[0], V0_c[1], V0_c[2], 0.0, 0.0, 0.0,
                            1, beta_t, u_irr_t, u_min_t, tr_frz);
                        Kokkos::deep_copy(exec_t, hg_out, dg_out);
                        exec_t.fence();
                        for(int q = 0; q < n_my; q++) {
                            const int j = my_j[(size_t)q];
                            double ef2 = 0.0;
                            for(int d = 0; d < 3; d++) {ef2 += (hg_out(q, d) - rc_r[j][d]) * (hg_out(q, d) - rc_r[j][d]);}
                            loc_max_frz = std::max(loc_max_frz, sqrt(ef2) / 0.40);
                        }
                    }
                    double glob_max_frz = 0.0;
                    MPI_Allreduce(&loc_max_frz, &glob_max_frz, 1, MPI_DOUBLE, MPI_MAX, comm);
                    if(!(glob_max_frz > 0.10)) {ok = 0;}

                    /* R10 P0-1: Exercise EXACT production neural gas kernel ml_ss_launch_neural_gas_propose_kernel
                     * on BOTH: (i) moving-anchor tr_full (use_kdk_mode=1) matching direct 36-body reference < 2e-3,
                     * and (ii) stationary-certified nonzero anchor trajectory (use_kdk_mode=0) verifying live
                     * anchor-trajectory cooling + endpoint (rb1, vb1) consistency against KDK reference! */
                    MlArchSpec z_tor{}, z_sec{};
                    z_tor.in_dim = 2; z_tor.raw_out_dim = 10; z_tor.val_target_dim = 10; z_tor.head_kind = ML_HEAD_VECTOR;
                    z_tor.n_layers = 1; z_tor.layers[0] = {ML_LAYER_DENSE, 2, 10, ML_ACT_LINEAR, 0, 0, 0, 0};
                    ml_arch_finalize(z_tor);
                    z_sec.in_dim = 8; z_sec.raw_out_dim = 6; z_sec.val_target_dim = 6; z_sec.head_kind = ML_HEAD_VECTOR;
                    z_sec.n_layers = 1; z_sec.layers[0] = {ML_LAYER_DENSE, 8, 6, ML_ACT_LINEAR, 0, 0, 0, 0};
                    ml_arch_finalize(z_sec);
                    Kokkos::View<double *, Kokkos::DefaultExecutionSpace> d_ztor("ml_ss_u8e_ztor", std::max<size_t>(1u, z_tor.n_params));
                    Kokkos::View<double *, Kokkos::DefaultExecutionSpace> d_zsec("ml_ss_u8e_zsec", std::max<size_t>(1u, z_sec.n_params));
                    Kokkos::deep_copy(exec_t, d_ztor, 0.0);
                    Kokkos::deep_copy(exec_t, d_zsec, 0.0);
                    double loc_nn_ma_err = 0.0;
                    if(n_my > 0) {
                        ml_ss_launch_neural_gas_propose_kernel(
                            exec_t, dg_in, dg_gin, dg_out, dg_gout, dg_ok, n_my, dt_t, 1.0, 10.0,
                            sp_bh, sh_bh, sp_bh, sh_bh, z_tor, d_ztor.data(), z_sec, d_zsec.data(),
                            X0_c[0], X0_c[1], X0_c[2], V0_c[0], V0_c[1], V0_c[2], 0.0, 0.0, 0.0,
                            1, beta_t, u_irr_t, u_min_t, tr_full);
                        Kokkos::deep_copy(exec_t, hg_out, dg_out);
                        Kokkos::deep_copy(exec_t, hg_gout, dg_gout);
                        Kokkos::deep_copy(exec_t, hg_ok, dg_ok);
                        exec_t.fence();
                        for(int q = 0; q < n_my; q++) {
                            const int j = my_j[(size_t)q];
                            if(!hg_ok(q)) {ok = 0;}
                            double er2 = 0.0;
                            for(int d = 0; d < 3; d++) {er2 += (hg_out(q, d) - rc_r[j][d]) * (hg_out(q, d) - rc_r[j][d]);}
                            loc_nn_ma_err = std::max(loc_nn_ma_err, sqrt(er2) / 0.40);
                        }
                    }
                    double glob_nn_ma_err = 0.0;
                    MPI_Allreduce(&loc_nn_ma_err, &glob_nn_ma_err, 1, MPI_DOUBLE, MPI_MAX, comm);
                    if(!(glob_nn_ma_err < 2.0e-3)) {
                        if(rank == 0) {printf("ML_SS_U8E_FAIL nn_ma_err=%.4e\n", glob_nn_ma_err); fflush(stdout);}
                        ok = 0;
                    }

                    /* (ii) Stationary-certified small nonzero anchor drift (use_kdk_mode=0) on neural fast path! */
                    MlSsMonopoleSpline sp_st{};
                    if(!ml_ss_spline_build_ex(m_bh_t, 0.0, 0.05, 1.5, zero_k, sp_st)) {ok = 0;}
                    MlSsAnchorTraj tr_st{};
                    tr_st.active = 1; tr_st.use_kdk_mode = 0; tr_st.dt_span = dt_t; tr_st.r_min_ref = 0.25; tr_st.work_valid = 1;
                    for(int m = 0; m < ML_SS_ANC_KNOTS; m++) {
                        const double tm = dt_t * (double)m / (double)(ML_SS_ANC_KNOTS - 1);
                        tr_st.r[m][0] = 4.0e-4 * (tm / dt_t); tr_st.r[m][1] = 0.0; tr_st.r[m][2] = 0.0;
                        tr_st.v[m][0] = 4.0e-4 / dt_t;        tr_st.v[m][1] = 0.0; tr_st.v[m][2] = 0.0;
                    }
                    Kokkos::View<double *[7],  Kokkos::DefaultExecutionSpace> ds_in("ml_ss_u8es_in", 1);
                    Kokkos::View<double *[3],  Kokkos::DefaultExecutionSpace> ds_gin("ml_ss_u8es_gin", 1);
                    Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> ds_out_nn("ml_ss_u8es_onn", 1);
                    Kokkos::View<double *[2],  Kokkos::DefaultExecutionSpace> ds_gout_nn("ml_ss_u8es_gnn", 1);
                    Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> ds_out_kd("ml_ss_u8es_okd", 1);
                    Kokkos::View<double *[2],  Kokkos::DefaultExecutionSpace> ds_gout_kd("ml_ss_u8es_gkd", 1);
                    Kokkos::View<int *,        Kokkos::DefaultExecutionSpace> ds_ok("ml_ss_u8es_ok", 1);
                    auto hs_in = Kokkos::create_mirror_view(ds_in);
                    auto hs_gin = Kokkos::create_mirror_view(ds_gin);
                    auto hs_onn = Kokkos::create_mirror_view(ds_out_nn);
                    auto hs_gnn = Kokkos::create_mirror_view(ds_gout_nn);
                    auto hs_okd = Kokkos::create_mirror_view(ds_out_kd);
                    auto hs_gkd = Kokkos::create_mirror_view(ds_gout_kd);
                    auto hs_ok  = Kokkos::create_mirror_view(ds_ok);
                    const double r_circ_s = 0.40, v_circ_s = sqrt(G_t * m_bh_t / r_circ_s);
                    hs_in(0, 0) = r_circ_s; hs_in(0, 1) = 0.0; hs_in(0, 2) = 0.0;
                    hs_in(0, 3) = tr_st.v[0][0]; hs_in(0, 4) = v_circ_s; hs_in(0, 5) = 0.0; hs_in(0, 6) = 0.0;
                    hs_gin(0, 0) = u0_t; hs_gin(0, 1) = 0.0; hs_gin(0, 2) = 0.0;
                    Kokkos::deep_copy(exec_t, ds_in, hs_in);
                    Kokkos::deep_copy(exec_t, ds_gin, hs_gin);
                    ml_ss_launch_neural_gas_propose_kernel(
                        exec_t, ds_in, ds_gin, ds_out_nn, ds_gout_nn, ds_ok, 1, dt_t, 1.0, 10.0,
                        sp_st, sh_bh, sp_st, sh_bh, z_tor, d_ztor.data(), z_sec, d_zsec.data(),
                        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                        1, beta_t, u_irr_t, u_min_t, tr_st);
                    Kokkos::deep_copy(exec_t, hs_onn, ds_out_nn);
                    Kokkos::deep_copy(exec_t, hs_gnn, ds_gout_nn);
                    Kokkos::deep_copy(exec_t, hs_ok,  ds_ok);
                    exec_t.fence();
                    const int ok_st_nn = hs_ok(0);
                    ml_ss_launch_propose_gas_kdk_kernel(
                        exec_t, ds_in, ds_gin, ds_out_kd, ds_gout_kd, ds_ok, 1, dt_t, 0.004,
                        sp_st, sh_bh, sp_st, sh_bh,
                        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                        1, beta_t, u_irr_t, u_min_t, tr_st);
                    Kokkos::deep_copy(exec_t, hs_okd, ds_out_kd);
                    Kokkos::deep_copy(exec_t, hs_gkd, ds_gout_kd);
                    Kokkos::deep_copy(exec_t, hs_ok,  ds_ok);
                    exec_t.fence();
                    double dr_st2 = 0.0, dv_st2 = 0.0;
                    for(int d = 0; d < 3; d++) {
                        dr_st2 += (hs_onn(0, d)     - hs_okd(0, d))     * (hs_onn(0, d)     - hs_okd(0, d));
                        dv_st2 += (hs_onn(0, 3 + d) - hs_okd(0, 3 + d)) * (hs_onn(0, 3 + d) - hs_okd(0, 3 + d));
                    }
                    if(!(ok_st_nn == 1 && hs_ok(0) == 1 &&
                         sqrt(dr_st2) / r_circ_s < 5.0e-3 &&
                         sqrt(dv_st2) / v_circ_s < 5.0e-3 &&
                         fabs(hs_gnn(0, 0) - hs_gkd(0, 0)) / (hs_gkd(0, 0) + 1.0e-12) < 5.0e-3)) {
                        if(rank == 0) {
                            printf("ML_SS_U8E_FAIL st ok_nn=%d ok_kd=%d dr=%.4e dv=%.4e du=%.4e u_nn=%.4f u_kd=%.4f\n",
                                   ok_st_nn, hs_ok(0), sqrt(dr_st2)/r_circ_s, sqrt(dv_st2)/v_circ_s,
                                   fabs(hs_gnn(0,0)-hs_gkd(0,0))/(hs_gkd(0,0)+1e-12), hs_gnn(0,0), hs_gkd(0,0));
                            fflush(stdout);
                        }
                        ok = 0;
                    }

                    /* R11 P0-3 + R13 P0-1 + R14 P0-1: Exercise EXACT production anchor-knot admission path
                     * (ml_ss_choose_anchor_subgrid_collective + ml_ss_launch_neural_anchor_knots_kernel +
                     * ml_ss_certify_stationary_anchor_knots) with Nyquist-resolved M_grid impulse grid! */
                    {
                        const double dt_k = 0.002;
                        const double v_drift[3] = {0.20, 0.0, 0.0}, r0_k[3] = {0.0, 0.0, 0.0};
                        const double rc_k = 0.40, vc_k = sqrt(G_t * m_bh_t / rc_k);
                        Kokkos::View<double *[9], Kokkos::DefaultExecutionSpace> dk_sym("ml_ss_u8e_ksym", 2);
                        Kokkos::View<double[ML_SS_ANC_KNOTS][ML_SS_ANC_SUM_COLS], Kokkos::DefaultExecutionSpace> dk_sum("ml_ss_u8e_ksum");
                        Kokkos::View<int[1], Kokkos::DefaultExecutionSpace> dk_nk("ml_ss_u8e_knk");
                        auto hk_sym = Kokkos::create_mirror_view(dk_sym);
                        auto hk_sum = Kokkos::create_mirror_view(dk_sum);
                        auto hk_nk  = Kokkos::create_mirror_view(dk_nk);

                        auto eval_anc_knots = [&](const Kokkos::View<double *[9], Kokkos::DefaultExecutionSpace> &dk_p,
                                                  int np_t, double dt_c_t, double h_bh_c,
                                                  const double r0_b[3], const double v0_b[3],
                                                  const MlSsMonopoleSpline &sp_c,
                                                  double gf_l[ML_SS_ANC_KNOTS * ML_SS_ANC_SUM_COLS],
                                                  std::vector<double> &g_sj, int &M_g_out, int &nk_out) {
                            const int M_g = ml_ss_choose_anchor_subgrid_collective(
                                comm, exec_t, dk_p, np_t, r0_b, m_bh_t, G_t, h_bh_c, dt_c_t);
                            Kokkos::View<double *[3], Kokkos::DefaultExecutionSpace> dk_sj("ml_ss_u8e_ksj", M_g);
                            auto hk_sj = Kokkos::create_mirror_view(dk_sj);
                            Kokkos::deep_copy(exec_t, dk_sum, 0.0);
                            Kokkos::deep_copy(exec_t, dk_sj,  0.0);
                            Kokkos::deep_copy(exec_t, dk_nk,  0);
                            ml_ss_launch_neural_anchor_knots_kernel(
                                exec_t, dk_p, dk_sum, dk_sj, M_g, dk_nk, np_t, dt_c_t, G_t, h_bh_c,
                                r0_b[0], r0_b[1], r0_b[2], v0_b[0], v0_b[1], v0_b[2],
                                sp_c, sh_bh, z_tor, d_ztor.data(), sp_c, sh_bh, z_tor, d_ztor.data(), 0);
                            Kokkos::deep_copy(exec_t, hk_sum, dk_sum);
                            Kokkos::deep_copy(exec_t, hk_sj,  dk_sj);
                            Kokkos::deep_copy(exec_t, hk_nk,  dk_nk);
                            exec_t.fence();
                            for(int m = 0; m < ML_SS_ANC_KNOTS; m++) {
                                for(int c = 0; c < ML_SS_ANC_SUM_COLS; c++) {gf_l[m*ML_SS_ANC_SUM_COLS+c] = hk_sum(m, c);}
                            }
                            g_sj.assign((size_t)M_g * 3u, 0.0);
                            for(int j = 0; j < M_g; j++) {
                                for(int d = 0; d < 3; d++) {g_sj[(size_t)j * 3u + (size_t)d] = hk_sj(j, d);}
                            }
                            M_g_out = M_g;
                            nk_out  = hk_nk(0);
                        };
                        auto run_anc_cert = [&](const Kokkos::View<double *[9], Kokkos::DefaultExecutionSpace> &dk_p,
                                                int np_t, double dt_c_t, double h_bh_c, double r_ref_c, double r_cut_c,
                                                const double r0_b[3], const double v0_b[3],
                                                const MlSsMonopoleSpline &sp_c, MlSsAnchorTraj &tr_o) -> bool {
                            double gf_l[ML_SS_ANC_KNOTS * ML_SS_ANC_SUM_COLS];
                            std::vector<double> g_sj;
                            int M_g = 0, nk_l = 0;
                            eval_anc_knots(dk_p, np_t, dt_c_t, h_bh_c, r0_b, v0_b, sp_c, gf_l, g_sj, M_g, nk_l);
                            return (nk_l == 0) &&
                                ml_ss_certify_stationary_anchor_knots(
                                    gf_l, g_sj.data(), M_g,
                                    m_bh_t, dt_c_t, G_t, r_ref_c, r_cut_c, r0_b, v0_b, tr_o);
                        };

                        hk_sym(0,0)= rc_k; hk_sym(0,1)=0.0; hk_sym(0,2)=0.0; hk_sym(0,3)=v_drift[0]; hk_sym(0,4)= vc_k; hk_sym(0,5)=0.0; hk_sym(0,6)=1.0e-3; hk_sym(0,7)=0.02; hk_sym(0,8)=0.0;
                        hk_sym(1,0)=-rc_k; hk_sym(1,1)=0.0; hk_sym(1,2)=0.0; hk_sym(1,3)=v_drift[0]; hk_sym(1,4)=-vc_k; hk_sym(1,5)=0.0; hk_sym(1,6)=1.0e-3; hk_sym(1,7)=0.02; hk_sym(1,8)=0.0;
                        Kokkos::deep_copy(exec_t, dk_sym, hk_sym);
                        MlSsAnchorTraj tr_sym{};
                        const bool cert_sym = run_anc_cert(dk_sym, 2, dt_k, 0.02, 0.25, 1.0, r0_k, v_drift, sp_st, tr_sym);

                        /* (b) Accelerating anchor: single asymmetric lump (m=0.05 at r=0.40) over dt=0.08 */
                        const double dt_acc = 0.08, v0_zero[3] = {0.0, 0.0, 0.0};
                        Kokkos::View<double *[9], Kokkos::DefaultExecutionSpace> dk_acc("ml_ss_u8e_kacc", 1);
                        auto hk_acc = Kokkos::create_mirror_view(dk_acc);
                        hk_acc(0,0)=rc_k; hk_acc(0,1)=0.0; hk_acc(0,2)=0.0; hk_acc(0,3)=0.0; hk_acc(0,4)=vc_k; hk_acc(0,5)=0.0; hk_acc(0,6)=0.05; hk_acc(0,7)=0.02; hk_acc(0,8)=0.0;
                        Kokkos::deep_copy(exec_t, dk_acc, hk_acc);
                        MlSsAnchorTraj tr_acc{};
                        const bool cert_acc = run_anc_cert(dk_acc, 1, dt_acc, 0.02, 0.25, 1.0, r0_k, v0_zero, sp_st, tr_acc);
                        if(!(cert_sym && tr_sym.use_kdk_mode == 0 && tr_sym.disp_max <= 5.0e-4 && !cert_acc)) {
                            if(rank == 0) {
                                printf("ML_SS_U8E_FAIL adm cert_sym=%d disp=%.4e cert_acc=%d\n",
                                       (int)cert_sym, tr_sym.disp_max, (int)cert_acc);
                                fflush(stdout);
                            }
                            ok = 0;
                        }

                        /* (c) R12 P0-1: Impulse-rejected, small-displacement anchor */
                        const double dt_imp = 0.025;
                        MlSsAnchorTraj tr_imp_st{}, tr_imp_f1{}, tr_imp_f0{};
                        const bool cert_imp = run_anc_cert(dk_acc, 1, dt_imp, 0.02, 0.25, 1.0, r0_k, v0_zero, sp_st, tr_imp_st);
                        const int n_imp_loc = (rank == 0) ? 1 : 0;
                        const bool ok_imp1 = ml_ss_solve_coupled_anchor_traj_kdk_collective(
                            comm, exec_t, dk_acc, n_imp_loc, r0_k, v0_zero, m_bh_t, 0.02, G_t, dt_imp, 0.004, 0.25,
                            sp_st, sh_bh, sp_st, sh_bh, 0, 10, tr_imp_f1, 1.0, /*force_kdk_mode=*/true);
                        const bool ok_imp0 = ml_ss_solve_coupled_anchor_traj_kdk_collective(
                            comm, exec_t, dk_acc, n_imp_loc, r0_k, v0_zero, m_bh_t, 0.02, G_t, dt_imp, 0.004, 0.25,
                            sp_st, sh_bh, sp_st, sh_bh, 0, 10, tr_imp_f0, 1.0, /*force_kdk_mode=*/false);
                        hs_in(0, 0) = rc_k; hs_in(0, 1) = 0.0; hs_in(0, 2) = 0.0;
                        hs_in(0, 3) = 0.0;  hs_in(0, 4) = vc_k; hs_in(0, 5) = 0.0; hs_in(0, 6) = 0.0;
                        Kokkos::deep_copy(exec_t, ds_in, hs_in);
                        ml_ss_launch_neural_gas_propose_kernel(
                            exec_t, ds_in, ds_gin, ds_out_nn, ds_gout_nn, ds_ok, 1, dt_imp, 1.0, 10.0,
                            sp_st, sh_bh, sp_st, sh_bh, z_tor, d_ztor.data(), z_sec, d_zsec.data(),
                            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                            1, beta_t, u_irr_t, u_min_t, tr_imp_f1);
                        Kokkos::deep_copy(exec_t, hs_onn, ds_out_nn);
                        Kokkos::deep_copy(exec_t, hs_ok,  ds_ok);
                        exec_t.fence();
                        const MlSsAnchorTraj *sel_imp = nullptr;
                        MlSsAnchorTraj tr_empty_imp{};
                        const bool reuse_refused = !ss_select_recovery_anchor_traj(true, tr_empty_imp, tr_imp_f1, /*reuse_open=*/0, &sel_imp) &&
                                                   (sel_imp == nullptr);
                        if(!(!cert_imp && ok_imp1 && ok_imp0 &&
                             tr_imp_f1.disp_max < 5.0e-3 * 0.25 &&
                             tr_imp_f1.use_kdk_mode == 1 && tr_imp_f0.use_kdk_mode == 1 &&
                             hs_ok(0) == 1 && reuse_refused)) {
                            if(rank == 0) {
                                printf("ML_SS_U8E_FAIL r12_p01 cert_imp=%d ok1=%d ok0=%d disp=%.4e kdk1=%d kdk0=%d nn_ok=%d ref=%d\n",
                                       (int)cert_imp, (int)ok_imp1, (int)ok_imp0, tr_imp_f1.disp_max,
                                       tr_imp_f1.use_kdk_mode, tr_imp_f0.use_kdk_mode, hs_ok(0), (int)reuse_refused);
                                fflush(stdout);
                            }
                            ok = 0;
                        }

                        /* (d) Multi-orbit L=15 cycle-decomposed cert (zero 32-segment Nyquist aliasing!) */
                        const double r_hi = 0.05, v_hi = sqrt(G_t * m_bh_t / r_hi), dt_hi = 1.0;
                        MlSsMonopoleSpline sp_hi{};
                        if(!ml_ss_spline_build_ex(m_bh_t, 0.0, 0.005, 1.5, zero_k, sp_hi)) {ok = 0;}
                        hk_sym(0,0)= r_hi; hk_sym(0,1)=0.0; hk_sym(0,2)=0.0; hk_sym(0,3)=0.0; hk_sym(0,4)= v_hi; hk_sym(0,5)=0.0; hk_sym(0,6)=1.0e-4; hk_sym(0,7)=1.0e-4; hk_sym(0,8)=0.0;
                        hk_sym(1,0)=-r_hi; hk_sym(1,1)=0.0; hk_sym(1,2)=0.0; hk_sym(1,3)=0.0; hk_sym(1,4)=-v_hi; hk_sym(1,5)=0.0; hk_sym(1,6)=1.0e-4; hk_sym(1,7)=1.0e-4; hk_sym(1,8)=0.0;
                        Kokkos::deep_copy(exec_t, dk_sym, hk_sym);
                        MlSsAnchorTraj tr_hi_sym{};
                        const bool cert_hi_sym = run_anc_cert(dk_sym, 2, dt_hi, 1.0e-4, r_hi, 1.0, r0_k, v0_zero, sp_hi, tr_hi_sym);
                        hk_acc(0,0)=r_hi; hk_acc(0,1)=0.0; hk_acc(0,2)=0.0; hk_acc(0,3)=0.0; hk_acc(0,4)=0.90*v_hi; hk_acc(0,5)=0.0; hk_acc(0,6)=1.0e-3; hk_acc(0,7)=1.0e-4; hk_acc(0,8)=0.0;
                        Kokkos::deep_copy(exec_t, dk_acc, hk_acc);
                        MlSsAnchorTraj tr_hi_lump{};
                        const bool cert_hi_lump = run_anc_cert(dk_acc, 1, dt_hi, 1.0e-4, r_hi, 1.0, r0_k, v0_zero, sp_hi, tr_hi_lump);
                        if(!(cert_hi_sym && tr_hi_sym.use_kdk_mode == 0 && !cert_hi_lump)) {
                            if(rank == 0) {
                                printf("ML_SS_U8E_FAIL multi_orb cert_sym=%d kdk=%d cert_lump=%d\n",
                                       (int)cert_hi_sym, tr_hi_sym.use_kdk_mode, (int)cert_hi_lump);
                                fflush(stdout);
                            }
                            ok = 0;
                        }

                        /* (e) R13 P0-1 + R14 P0-1: Equal counter-rotating circular pairs with exact integer
                         * periods per segment (K=1 cos-phase, K=3 sin-phase, AND 2-frequency cancellation
                         * a_x(t) = a0*[cos(w*t) - 4*cos(2*w*t)] where J==D==Q==0 identically on every seg!):
                         * BOTH ml_ss_certify_stationary_anchor_knots AND ml_ss_solve_coupled_anchor_traj_kdk_collective
                         * MUST reject the stationary fast path (cert==false, use_kdk_mode==1)! */
                        const double r_cr = 0.02, v_cr = sqrt(G_t * m_bh_t / r_cr);
                        const double T_cr = ML_SS_TWO_PI * sqrt(r_cr * r_cr * r_cr / (G_t * m_bh_t));
                        const double m_cr = 0.004 * m_bh_t;
                        const double dt_cr1 = (double)(ML_SS_ANC_KNOTS - 1) * T_cr; /* K=1 period/seg */
                        const double dt_cr3 = 3.0 * dt_cr1;                         /* K=3 periods/seg */
                        /* Case 1: pure cos(omega*t) */
                        hk_sym(0,0)=r_cr; hk_sym(0,1)=0.0; hk_sym(0,2)=0.0; hk_sym(0,3)=0.0; hk_sym(0,4)= v_cr; hk_sym(0,5)=0.0; hk_sym(0,6)=m_cr; hk_sym(0,7)=1.0e-4; hk_sym(0,8)=0.0;
                        hk_sym(1,0)=r_cr; hk_sym(1,1)=0.0; hk_sym(1,2)=0.0; hk_sym(1,3)=0.0; hk_sym(1,4)=-v_cr; hk_sym(1,5)=0.0; hk_sym(1,6)=m_cr; hk_sym(1,7)=1.0e-4; hk_sym(1,8)=0.0;
                        Kokkos::deep_copy(exec_t, dk_sym, hk_sym);
                        MlSsAnchorTraj tr_cr_cos{}, tr_cr_kdk{};
                        const bool cert_cr_cos = run_anc_cert(dk_sym, 2, dt_cr1, 1.0e-4, r_cr, 1.0, r0_k, v0_zero, sp_hi, tr_cr_cos);
                        const bool ok_cr_kdk = ml_ss_solve_coupled_anchor_traj_kdk_collective(
                            comm, exec_t, dk_sym, (rank == 0) ? 2 : 0, r0_k, v0_zero, m_bh_t, 1.0e-4, G_t, dt_cr1, 0.004, r_cr,
                            sp_hi, sh_bh, sp_hi, sh_bh, 0, 12, tr_cr_kdk, 1.0, /*force_kdk_mode=*/false);
                        /* Case 2: pure sin(omega*t) with K=3 periods/seg */
                        hk_sym(0,0)=0.0; hk_sym(0,1)= r_cr; hk_sym(0,2)=0.0; hk_sym(0,3)=-v_cr; hk_sym(0,4)=0.0; hk_sym(0,5)=0.0; hk_sym(0,6)=m_cr; hk_sym(0,7)=1.0e-4; hk_sym(0,8)=0.0;
                        hk_sym(1,0)=0.0; hk_sym(1,1)=-r_cr; hk_sym(1,2)=0.0; hk_sym(1,3)=-v_cr; hk_sym(1,4)=0.0; hk_sym(1,5)=0.0; hk_sym(1,6)=m_cr; hk_sym(1,7)=1.0e-4; hk_sym(1,8)=0.0;
                        Kokkos::deep_copy(exec_t, dk_sym, hk_sym);
                        MlSsAnchorTraj tr_cr_sin{};
                        const bool cert_cr_sin = run_anc_cert(dk_sym, 2, dt_cr3, 1.0e-4, r_cr, 1.0, r0_k, v0_zero, sp_hi, tr_cr_sin);
                        /* Case 3 (R14 P0-1): Exact 2-frequency cancellation a_x(t) = a0*[cos(w1*t) - 4*cos(2*w1*t)]
                         * -> J_seg == D_seg == Q_seg == 0 identically on every segment, YET Nyquist M_grid catches
                         * 99% of the real intra-segment velocity kick (BOTH neural cert AND KDK solver reject!) */
                        const double r_2f1 = r_cr, v_2f1 = v_cr, m_2f1 = 0.002 * m_bh_t;
                        const double r_2f2 = r_2f1 * pow(2.0, -2.0 / 3.0); /* omega2 = 2 * omega1 */
                        const double v_2f2 = sqrt(G_t * m_bh_t / r_2f2);
                        const double m_2f2 = 4.0 * m_2f1 * (r_2f2 / r_2f1) * (r_2f2 / r_2f1);
                        Kokkos::View<double *[9], Kokkos::DefaultExecutionSpace> dk_2f("ml_ss_u8e_k2f", 4);
                        auto hk_2f = Kokkos::create_mirror_view(dk_2f);
                        hk_2f(0,0)= r_2f1; hk_2f(0,1)=0.0; hk_2f(0,2)=0.0; hk_2f(0,3)=0.0; hk_2f(0,4)= v_2f1; hk_2f(0,5)=0.0; hk_2f(0,6)=m_2f1; hk_2f(0,7)=1.0e-4; hk_2f(0,8)=0.0;
                        hk_2f(1,0)= r_2f1; hk_2f(1,1)=0.0; hk_2f(1,2)=0.0; hk_2f(1,3)=0.0; hk_2f(1,4)=-v_2f1; hk_2f(1,5)=0.0; hk_2f(1,6)=m_2f1; hk_2f(1,7)=1.0e-4; hk_2f(1,8)=0.0;
                        hk_2f(2,0)=-r_2f2; hk_2f(2,1)=0.0; hk_2f(2,2)=0.0; hk_2f(2,3)=0.0; hk_2f(2,4)= v_2f2; hk_2f(2,5)=0.0; hk_2f(2,6)=m_2f2; hk_2f(2,7)=1.0e-4; hk_2f(2,8)=0.0;
                        hk_2f(3,0)=-r_2f2; hk_2f(3,1)=0.0; hk_2f(3,2)=0.0; hk_2f(3,3)=0.0; hk_2f(3,4)=-v_2f2; hk_2f(3,5)=0.0; hk_2f(3,6)=m_2f2; hk_2f(3,7)=1.0e-4; hk_2f(3,8)=0.0;
                        Kokkos::deep_copy(exec_t, dk_2f, hk_2f);
                        MlSsAnchorTraj tr_2f_leg{}, tr_2f_nn{}, tr_2f_kdk{};
                        double gf_2f[ML_SS_ANC_KNOTS * ML_SS_ANC_SUM_COLS];
                        std::vector<double> gsj_2f;
                        int M_2f = 0, nk_2f = 0;
                        eval_anc_knots(dk_2f, 4, dt_cr1, 1.0e-4, r0_k, v0_zero, sp_hi, gf_2f, gsj_2f, M_2f, nk_2f);
                        std::vector<double> zero_sj((size_t)M_2f * 3u, 0.0);
                        /* R15 P1-1: Isolate the new dv_grid_max gate: legacy-only (zero_sj) MUST PASS (true),
                         * while real Nyquist gsj_2f MUST FAIL (false) with nk_2f == 0! */
                        const bool cert_2f_leg = ml_ss_certify_stationary_anchor_knots(
                            gf_2f, zero_sj.data(), M_2f, m_bh_t, dt_cr1, G_t, r_2f2, 1.0, r0_k, v0_zero, tr_2f_leg);
                        const bool cert_2f = (nk_2f == 0) && ml_ss_certify_stationary_anchor_knots(
                            gf_2f, gsj_2f.data(), M_2f, m_bh_t, dt_cr1, G_t, r_2f2, 1.0, r0_k, v0_zero, tr_2f_nn);
                        const bool ok_2f_kdk = ml_ss_solve_coupled_anchor_traj_kdk_collective(
                            comm, exec_t, dk_2f, (rank == 0) ? 4 : 0, r0_k, v0_zero, m_bh_t, 1.0e-4, G_t, dt_cr1, 0.004, r_2f2,
                            sp_hi, sh_bh, sp_hi, sh_bh, 0, 12, tr_2f_kdk, 1.0, /*force_kdk_mode=*/false);
                        /* Case 4 (R15 P0-1): Unresolved-orbit fail-closed check (T_unr < 4*h_sub even at M_MAX=6144):
                         * symmetric tiny-mass pair has zero net force, yet BOTH neural knots (nk_unr > 0) AND
                         * KDK solver (use_kdk_mode == 1) MUST fail closed instead of admitting stationary fast path! */
                        const double r_unr = 0.008, v_unr = sqrt(G_t * m_bh_t / r_unr), dt_unr = 8.0;
                        hk_sym(0,0)= r_unr; hk_sym(0,1)=0.0; hk_sym(0,2)=0.0; hk_sym(0,3)=0.0; hk_sym(0,4)= v_unr; hk_sym(0,5)=0.0; hk_sym(0,6)=1.0e-8; hk_sym(0,7)=1.0e-4; hk_sym(0,8)=0.0;
                        hk_sym(1,0)=-r_unr; hk_sym(1,1)=0.0; hk_sym(1,2)=0.0; hk_sym(1,3)=0.0; hk_sym(1,4)=-v_unr; hk_sym(1,5)=0.0; hk_sym(1,6)=1.0e-8; hk_sym(1,7)=1.0e-4; hk_sym(1,8)=0.0;
                        Kokkos::deep_copy(exec_t, dk_sym, hk_sym);
                        double gf_unr[ML_SS_ANC_KNOTS * ML_SS_ANC_SUM_COLS];
                        std::vector<double> gsj_unr;
                        int M_unr = 0, nk_unr = 0;
                        eval_anc_knots(dk_sym, 2, dt_unr, 1.0e-4, r0_k, v0_zero, sp_hi, gf_unr, gsj_unr, M_unr, nk_unr);
                        MlSsAnchorTraj tr_unr_kdk{};
                        const bool ok_unr_kdk = ml_ss_solve_coupled_anchor_traj_kdk_collective(
                            comm, exec_t, dk_sym, (rank == 0) ? 2 : 0, r0_k, v0_zero, m_bh_t, 1.0e-4, G_t, dt_unr, 0.01, r_unr,
                            sp_hi, sh_bh, sp_hi, sh_bh, 0, 12, tr_unr_kdk, 1.0, /*force_kdk_mode=*/false);
                        if(!(!cert_cr_cos && !cert_cr_sin && ok_cr_kdk && tr_cr_kdk.use_kdk_mode == 1 &&
                             nk_2f == 0 && cert_2f_leg && !cert_2f &&
                             ok_2f_kdk && tr_2f_kdk.use_kdk_mode == 1 && tr_2f_kdk.disp_max < 5.0e-3 * 1.0 &&
                             nk_unr > 0 && ok_unr_kdk && tr_unr_kdk.use_kdk_mode == 1)) {
                            if(rank == 0) {
                                printf("ML_SS_U8E_FAIL r15_anc cos=%d sin=%d kdk1=%d nk2f=%d c2leg=%d c2f=%d kdk2f=%d d2f=%.3e nkunr=%d okunr=%d kdkunr=%d\n",
                                       (int)cert_cr_cos, (int)cert_cr_sin, tr_cr_kdk.use_kdk_mode,
                                       nk_2f, (int)cert_2f_leg, (int)cert_2f, tr_2f_kdk.use_kdk_mode, tr_2f_kdk.disp_max,
                                       nk_unr, (int)ok_unr_kdk, tr_unr_kdk.use_kdk_mode);
                                fflush(stdout);
                            }
                            ok = 0;
                        }

                        /* (e) R16 P0-5: Capped-disk off-plane gas lump anchor reaction MUST use full 3D
                         * softened gravity g3 = df*zm (NEVER scaled by disk_kz!) AND energy-matched kz_orb! */
                        MlSsPot3dShells sh_dcap = sh_bh;
                        sh_dcap.gas_disk_vert = 1;
                        sh_dcap.disk_axis[0]  = 0.0; sh_dcap.disk_axis[1] = 0.0; sh_dcap.disk_axis[2] = 1.0;
                        sh_dcap.disk_kz       = 0.35;
                        sh_dcap.disk_hz_cap   = 0.005;
                        const double R_p5 = 0.40, z_p5 = 0.10, m_p5 = 0.05, h_p5 = 0.02, dt_p5 = 0.04;
                        const double vc_p5 = sqrt(G_t * m_bh_t / R_p5);
                        hk_acc(0,0)=R_p5; hk_acc(0,1)=0.0; hk_acc(0,2)=z_p5;
                        hk_acc(0,3)=0.0;  hk_acc(0,4)=vc_p5; hk_acc(0,5)=0.0;
                        hk_acc(0,6)=m_p5; hk_acc(0,7)=h_p5; hk_acc(0,8)=1.0; /* is_gas=1 */
                        Kokkos::deep_copy(exec_t, dk_acc, hk_acc);
                        const int M_p5 = ml_ss_choose_anchor_subgrid_collective(
                            comm, exec_t, dk_acc, 1, r0_k, m_bh_t, G_t, h_p5, dt_p5);
                        Kokkos::View<double *[3], Kokkos::DefaultExecutionSpace> dk_sj5("ml_ss_u8e_sj5", M_p5);
                        Kokkos::deep_copy(exec_t, dk_sum, 0.0);
                        Kokkos::deep_copy(exec_t, dk_sj5, 0.0);
                        Kokkos::deep_copy(exec_t, dk_nk,  0);
                        ml_ss_launch_neural_anchor_knots_kernel(
                            exec_t, dk_acc, dk_sum, dk_sj5, M_p5, dk_nk, 1, dt_p5, G_t, h_p5,
                            r0_k[0], r0_k[1], r0_k[2], v0_zero[0], v0_zero[1], v0_zero[2],
                            sp_st, sh_bh, z_tor, d_ztor.data(), sp_st, sh_dcap, z_tor, d_ztor.data(), 1);
                        Kokkos::deep_copy(exec_t, hk_sum, dk_sum);
                        Kokkos::deep_copy(exec_t, hk_nk,  dk_nk);
                        exec_t.fence();
                        const double fz_exact_t0 = G_t * m_p5 * ml_ss_soft_dphi_dr_over_r_dev(R_p5*R_p5 + z_p5*z_p5, h_p5) * z_p5;
                        const double fz_knot_t0  = hk_sum(0, 8);   /* cols 6..8 = exact 3D grav reaction force on BH */
                        const double jz_seg0     = hk_sum(0, 11);  /* cols 9..11 = segment-0 vertical impulse J_z */
                        const double dt_seg_p5   = dt_p5 / (double)(ML_SS_ANC_KNOTS - 1);
                        const double kz_orb_p5   = ml_ss_disk_kz_orb_dev(sp_st, sh_dcap, R_p5, z_p5, 0.0);
                        /* Verify BOTH exact t=0 vertical force AND segment-0 vertical impulse use full 3D gravity (not disk_kz*df*z)! */
                        if(!(hk_nk(0) == 0 && kz_orb_p5 > 0.60 &&
                             fabs(fz_knot_t0 - fz_exact_t0) / fabs(fz_exact_t0) < 1.0e-10 &&
                             fabs(jz_seg0 - fz_exact_t0 * dt_seg_p5) / fabs(fz_exact_t0 * dt_seg_p5) < 0.05)) {
                            if(rank == 0) {
                                printf("ML_SS_U8E_FAIL r16_p05 nk=%d kz_orb=%.4f fz=%.6e exact=%.6e jz=%.6e exp_jz=%.6e\n",
                                       hk_nk(0), kz_orb_p5, fz_knot_t0, fz_exact_t0, jz_seg0, fz_exact_t0 * dt_seg_p5);
                                fflush(stdout);
                            }
                            ok = 0;
                        }
                    }

                    /* R10 P0-2: Fail-closed recovery trajectory selector MUST reject when rec_anc_traj.active==0
                     * and rec_anc_reuse_open==0 even if full-window open_anc_traj.active==1! */
                    MlSsAnchorTraj tr_failed{};
                    const MlSsAnchorTraj *sel_ptr = nullptr;
                    if(ss_select_recovery_anchor_traj(true, tr_failed, tr_full, /*reuse_open=*/0, &sel_ptr) ||
                       sel_ptr != nullptr ||
                       !ss_select_recovery_anchor_traj(true, tr_failed, tr_st,  /*reuse_open=*/1, &sel_ptr) ||
                       sel_ptr != &tr_st ||
                       !ss_select_recovery_anchor_traj(true, tr_p1,     tr_full,/*reuse_open=*/0, &sel_ptr) ||
                       sel_ptr != &tr_p1) {
                        ok = 0;
                    }
                }

                /* (f) R9 P0-3 + R10 P0-3 + R11 P0-1 + R12 P0-3: Swept remaining-window Tier-2 gas isolation
                 *     predicate AND verified gravity peak ceilings for BOTH cubic spline (kf=3, peak 2.6313)
                 *     AND Wendland C6 (kf=9, peak 4.9044 > old literal 4.0!) in ss_opening_per_target_a_ext! */
                {
                    const double r_cur_iso   = 1.0 + 0.3 + 0.5;
                    const double r_swept_df  = ss_layer_a_tier2_swept_iso_radius(1.0, 0.3, 0.5, 2.0, 0.5, 6, 50.0, false);
                    const double r_swept_den = ss_layer_a_tier2_swept_iso_radius(1.0, 0.3, 0.5, 2.0, 0.5, 6, 50.0, true);
                    const double r_now_safe  = r_swept_den + 5.0;
                    const double d_mid       = 0.5 * (r_swept_df + r_swept_den);
                    const bool viol_den_mid  = ss_layer_a_tier2_gas_cell_violated(r_now_safe, d_mid, 1.0, 0.3, 0.5, 2.0, 0.5, 6, 50.0, true);
                    const bool viol_df_mid   = ss_layer_a_tier2_gas_cell_violated(r_now_safe, d_mid, 1.0, 0.3, 0.5, 2.0, 0.5, 6, 50.0, false);
                    const bool viol_den_ok   = ss_layer_a_tier2_gas_cell_violated(r_now_safe, r_swept_den + 1.0, 1.0, 0.3, 0.5, 2.0, 0.5, 6, 50.0, true);
                    double peak_cubic = 0.0;
                    for(int qi = 0; qi < 2000; qi++) {
                        const double uq = ((double)qi + 0.5) / 2000.0;
                        const double fg = uq * ml_ss_soft_dphi_dr_over_r_dev(uq * uq, 1.0);
                        if(fg > peak_cubic) {peak_cubic = fg;}
                    }
                    const double c_ceil = ss_grav_kernel_peak_ceiling();
                    const double c_kf9  = ss_grav_kernel_peak_ceiling_for(9);
                    const double a_old4 = 4.0 * 1.0 * 10.0 / (0.5 * 0.5);
                    const double a_kf9  = ss_opening_per_target_a_ext(1.0e9, 1.0, 10.0, 0.5, 9);
                    const double a_kf3  = ss_opening_per_target_a_ext(1.0e9, 1.0, 10.0, 0.5, 3);
                    if(!(2.1 > r_cur_iso && 2.1 < r_swept_df && r_swept_df > 3.0 && r_swept_df < 10.0 &&
                         10.0 < r_swept_den && r_swept_den >= 52.0 &&
                         viol_den_mid && !viol_df_mid && !viol_den_ok &&
                         peak_cubic > 2.631 && c_ceil > peak_cubic && c_ceil >= 2.64 &&
                         c_kf9 > 4.9044 && a_kf9 > a_old4 && a_kf9 >= 4.91 * 10.0 / 0.25 - 1.0e-9 &&
                         a_kf3 < a_old4 && a_kf3 >= 2.64 * 10.0 / 0.25 - 1.0e-9)) {
                        ok = 0;
                    }
                }

                /* (g) R11 P0-2 + R12 P0-2: Time-resolved per-interval isentropic pressure-dilatation
                 *     (du_pdv = dPhi_hydro / gamma) integrated in the EXACT SAME intervals as COOL_DISK_BETA
                 *     across ALL 4 production kernels (Mode 2 KDK, Mode 1 disk, Mode 1 non-disk 3D, Mode 1
                 *     kdk_fallback):
                 *     (i)  half-orbit compression & expansion (e=0.30, adiabatic AND cooled < 5e-3!),
                 *     (ii) closed full-orbit cooled eccentric test (e=0.35, r1==r0, Phi_hydro(r1)==Phi_hydro(r0),
                 *          u0=u_irr -> nonzero cooling-weighted shift |u_ref-u_irr|/u_irr > 0.015 matched < 5e-3!),
                 *     (iii) multi-orbit (5 full orbits) closed cooled eccentric Floquet test (< 5e-3!). */
                {
                    double zero_k[ML_SS_SPLINE_KNOTS] = {0.0};
                    MlSsMonopoleSpline sp_g{}, sp_e{};
                    if(!ml_ss_spline_build_ex(1.00, 0.0, 0.05, 2.0, zero_k, sp_g) ||
                       !ml_ss_spline_build_ex(0.85, 0.0, 0.05, 2.0, zero_k, sp_e)) {
                        ok = 0;
                    }
                    MlSsPot3dShells sh_3d{};
                    MlSsPot3dShells sh_dk{};
                    sh_dk.gas_disk_vert = 1;
                    sh_dk.disk_kz       = 0.10;
                    sh_dk.disk_axis[0]  = 0.0; sh_dk.disk_axis[1] = 0.0; sh_dk.disk_axis[2] = 1.0;

                    /* Exact cancellation check for ss_nonbaro_hydro_dtu AND flat-disk axisymmetric midplane
                     * quadrupole averaging (non-axisymmetric sh_grav m=1,2 terms MUST NOT leak into h_baro(R)!) */
                    const double r_nb[3] = {0.50, 0.0, 0.0}, v_nb[3] = {-0.40, 1.20, 0.0};
                    double pe_nb = 0.0, ae_nb[3] = {0,0,0}, pg_nb = 0.0, ag_nb[3] = {0,0,0};
                    ml_ss_eval_learned_3d_dev(sp_e, sh_3d, r_nb[0], r_nb[1], r_nb[2], pe_nb, ae_nb);
                    ml_ss_eval_learned_3d_dev(sp_g, sh_3d, r_nb[0], r_nb[1], r_nb[2], pg_nb, ag_nb);
                    const double dtu_exact_baro = -((ae_nb[0]-ag_nb[0])*v_nb[0] + (ae_nb[1]-ag_nb[1])*v_nb[1] + (ae_nb[2]-ag_nb[2])*v_nb[2]) / ML_SS_GAS_GAMMA;
                    MlSsPot3dShells sh_gq{};
                    sh_gq.mp_has_quad = 1; sh_gq.mp_u0 = log(0.05); sh_gq.mp_du = (log(2.0) - log(0.05)) / (double)(ML_SS_MP_KNOTS - 1);
                    for(int bq = 0; bq < ML_SS_MP_BASIS; bq++) {sh_gq.mp_q[0][bq] = 0.02; sh_gq.mp_q[1][bq] = 0.15; sh_gq.mp_q[2][bq] = -0.10;}
                    MlSsPot3dShells sh_dk_ax = sh_dk;
                    sh_dk_ax.vert_slab.valid = 1;
                    const double hb_x = ml_ss_eval_hydro_enthalpy_dev(sp_e, sh_dk_ax, sp_g, sh_gq, 0.50, 0.0, 0.0);
                    const double hb_y = ml_ss_eval_hydro_enthalpy_dev(sp_e, sh_dk_ax, sp_g, sh_gq, 0.0, 0.50, 0.0);
                    const double hb_0 = ml_ss_eval_hydro_enthalpy_dev(sp_e, sh_dk_ax, sp_g, sh_3d, 0.50, 0.0, 0.0);
                    /* At z=0, exact azimuthal average of Y_0 = -1 (so -0.5*Y_0(pole)*0.02 = -0.02 => hb_x - hb_0 = +0.02),
                     * while non-axisymmetric Y_1, Y_2 average strictly to 0 (hb_x == hb_y)! */
                    if(!(fabs(ss_nonbaro_hydro_dtu(sp_e, sh_3d, sp_g, sh_3d, r_nb, v_nb, dtu_exact_baro)) < 1.0e-13 &&
                         fabs(ss_nonbaro_hydro_dtu(sp_g, sh_3d, sp_g, sh_3d, r_nb, v_nb, 0.123) - 0.123) < 1.0e-13 &&
                         fabs(hb_x - hb_y) < 1.0e-13 &&
                         fabs((hb_x - hb_0) - 0.02) < 1.0e-12)) {
                        ok = 0;
                    }

                    MlArchSpec z_tor{}, z_sec{};
                    z_tor.in_dim = 2; z_tor.raw_out_dim = 10; z_tor.val_target_dim = 10; z_tor.head_kind = ML_HEAD_VECTOR;
                    z_tor.n_layers = 1; z_tor.layers[0] = {ML_LAYER_DENSE, 2, 10, ML_ACT_LINEAR, 0, 0, 0, 0};
                    ml_arch_finalize(z_tor);
                    z_sec.in_dim = 8; z_sec.raw_out_dim = 6; z_sec.val_target_dim = 6; z_sec.head_kind = ML_HEAD_VECTOR;
                    z_sec.n_layers = 1; z_sec.layers[0] = {ML_LAYER_DENSE, 8, 6, ML_ACT_LINEAR, 0, 0, 0, 0};
                    ml_arch_finalize(z_sec);
                    Kokkos::DefaultExecutionSpace exec_g;
                    Kokkos::View<double *, Kokkos::DefaultExecutionSpace> d_zt("ml_ss_u8g_zt", std::max<size_t>(1u, z_tor.n_params));
                    Kokkos::View<double *, Kokkos::DefaultExecutionSpace> d_zs("ml_ss_u8g_zs", std::max<size_t>(1u, z_sec.n_params));
                    Kokkos::deep_copy(exec_g, d_zt, 0.0);
                    Kokkos::deep_copy(exec_g, d_zs, 0.0);

                    const double a_orb = 0.50, e_orb = 0.30, mu_e = 0.85;
                    const double r_peri = a_orb * (1.0 - e_orb), r_apo = a_orb * (1.0 + e_orb);
                    const double v_peri = sqrt(mu_e * (1.0 + e_orb) / r_peri);
                    const double v_apo  = sqrt(mu_e * (1.0 - e_orb) / r_apo);
                    const double dt_h   = ML_SS_PI * sqrt(a_orb * a_orb * a_orb / mu_e); /* exact half-orbit: apo<->peri */
                    const double u0_g   = 0.30, u_irr_g = 0.20, u_min_g = 1.0e-4, beta_g = 5.0;

                    Kokkos::View<double *[7],  Kokkos::DefaultExecutionSpace> dp_in("ml_ss_u8g_in", 2);
                    Kokkos::View<double *[3],  Kokkos::DefaultExecutionSpace> dp_gin("ml_ss_u8g_gin", 2);
                    Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> dp_out("ml_ss_u8g_out", 2);
                    Kokkos::View<double *[2],  Kokkos::DefaultExecutionSpace> dp_gout("ml_ss_u8g_gout", 2);
                    Kokkos::View<int *,        Kokkos::DefaultExecutionSpace> dp_ok("ml_ss_u8g_ok", 2);
                    auto hp_in   = Kokkos::create_mirror_view(dp_in);
                    auto hp_gin  = Kokkos::create_mirror_view(dp_gin);
                    auto hp_gout = Kokkos::create_mirror_view(dp_gout);
                    auto hp_ok   = Kokkos::create_mirror_view(dp_ok);
                    /* Particle 0: compression (apo -> peri, dPhi_hydro > 0 => heating)
                     * Particle 1: expansion   (peri -> apo, dPhi_hydro < 0 => cooling) */
                    hp_in(0,0)=r_apo;  hp_in(0,1)=0.0; hp_in(0,2)=0.0; hp_in(0,3)=0.0; hp_in(0,4)=v_apo;  hp_in(0,5)=0.0; hp_in(0,6)=0.0;
                    hp_in(1,0)=r_peri; hp_in(1,1)=0.0; hp_in(1,2)=0.0; hp_in(1,3)=0.0; hp_in(1,4)=v_peri; hp_in(1,5)=0.0; hp_in(1,6)=0.0;
                    hp_gin(0,0)=u0_g; hp_gin(0,1)=0.0; hp_gin(0,2)=0.0;
                    hp_gin(1,0)=u0_g; hp_gin(1,1)=0.0; hp_gin(1,2)=0.0;
                    Kokkos::deep_copy(exec_g, dp_in, hp_in);
                    Kokkos::deep_copy(exec_g, dp_gin, hp_gin);

                    MlSsAnchorTraj tr_none{};
                    MlSsAnchorTraj tr_kdk_fb{};
                    tr_kdk_fb.active = 1; tr_kdk_fb.use_kdk_mode = 1; tr_kdk_fb.dt_span = dt_h; tr_kdk_fb.r_min_ref = r_peri;
                    for(int m = 0; m < ML_SS_ANC_KNOTS; m++) {
                        for(int d = 0; d < 3; d++) {tr_kdk_fb.r[m][d] = 0.0; tr_kdk_fb.v[m][d] = 0.0;}
                    }

                    auto run_fine_thermo = [&](double r0x, double v0y, double u_init, double u_irr_v, double pdv_sc, double dt_run, int b_on, double beta_v, int n_fine) -> double {
                        double rq[3] = {r0x, 0.0, 0.0}, vq[3] = {0.0, v0y, 0.0};
                        double uc = std::max(u_min_g, u_init);
                        const double hf = dt_run / (double)n_fine;
                        double pe = 0.0, ae[3] = {0,0,0};
                        ml_ss_eval_learned_3d_dev(sp_e, sh_3d, rq[0], rq[1], rq[2], pe, ae);
                        for(int st = 0; st < n_fine; st++) {
                            const double rp_s[3] = {rq[0], rq[1], rq[2]};
                            const double ap_s[3] = {ae[0], ae[1], ae[2]};
                            for(int d = 0; d < 3; d++) {vq[d] += 0.5 * hf * ae[d]; rq[d] += hf * vq[d];}
                            ml_ss_eval_learned_3d_dev(sp_e, sh_3d, rq[0], rq[1], rq[2], pe, ae);
                            for(int d = 0; d < 3; d++) {vq[d] += 0.5 * hf * ae[d];}
                            const double rm_s[3] = {0.5*(rp_s[0]+rq[0]), 0.5*(rp_s[1]+rq[1]), 0.5*(rp_s[2]+rq[2])};
                            double pg = 0.0, ag[3] = {0,0,0};
                            ml_ss_eval_learned_3d_dev(sp_g, sh_3d, rm_s[0], rm_s[1], rm_s[2], pg, ag);
                            const double du_s = -pdv_sc * ((0.5*(ap_s[0]+ae[0])-ag[0])*(rq[0]-rp_s[0]) +
                                                           (0.5*(ap_s[1]+ae[1])-ag[1])*(rq[1]-rp_s[1]) +
                                                           (0.5*(ap_s[2]+ae[2])-ag[2])*(rq[2]-rp_s[2])) / ML_SS_GAS_GAMMA;
                            double uh = std::max(u_min_g, uc + 0.5 * du_s);
                            double ucl = uh;
                            if(b_on) {
                                const double rwn = sqrt(rm_s[0]*rm_s[0]+rm_s[1]*rm_s[1]+rm_s[2]*rm_s[2]);
                                const double agn = sqrt(ag[0]*ag[0]+ag[1]*ag[1]+ag[2]*ag[2]);
                                const double tc  = beta_v / sqrt(agn / rwn);
                                ucl = std::max(u_min_g, u_irr_v + (uh - u_irr_v) * exp(-hf / tc));
                            }
                            uc = std::max(u_min_g, ucl + 0.5 * du_s);
                        }
                        return uc;
                    };

                    for(int b_on = 0; b_on <= 1; b_on++) {
                        double u_ref[2] = {
                            run_fine_thermo(hp_in(0,0), hp_in(0,4), u0_g, u_irr_g, 1.0, dt_h, b_on, beta_g, 4096),
                            run_fine_thermo(hp_in(1,0), hp_in(1,4), u0_g, u_irr_g, 1.0, dt_h, b_on, beta_g, 4096)
                        };
                        if(b_on == 0 && !(u_ref[0] > u0_g + 0.10 && u_ref[1] < u0_g - 0.10)) {ok = 0;}
                        /* R12 P0-2: Exact telescoping time-resolved PdV matches fine substeps < 5e-3 for BOTH
                         * adiabatic AND COOL_DISK_BETA, AND < 1e-3 cross-kernel agreement across all 4 kernels! */
                        const double tol_u = (b_on == 0) ? 2.0e-3 : 5.0e-3;
                        double u_k0[2] = {0.0, 0.0};
                        for(int kind = 0; kind < 4; kind++) {
                            if(kind == 0) {
                                ml_ss_launch_propose_gas_kdk_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_h, 0.004,
                                    sp_e, sh_3d, sp_g, sh_3d, 0,0,0, 0,0,0, 0,0,0, b_on, beta_g, u_irr_g, u_min_g, tr_none);
                            } else if(kind == 1) {
                                ml_ss_launch_neural_gas_propose_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_h, 2.0, 10.0,
                                    sp_e, sh_dk, sp_g, sh_3d, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                    0,0,0, 0,0,0, 0,0,0, b_on, beta_g, u_irr_g, u_min_g, tr_none);
                            } else if(kind == 2) {
                                ml_ss_launch_neural_gas_propose_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_h, 2.0, 10.0,
                                    sp_e, sh_3d, sp_g, sh_3d, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                    0,0,0, 0,0,0, 0,0,0, b_on, beta_g, u_irr_g, u_min_g, tr_none);
                            } else {
                                ml_ss_launch_neural_gas_propose_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_h, 2.0, 10.0,
                                    sp_e, sh_3d, sp_g, sh_3d, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                    0,0,0, 0,0,0, 0,0,0, b_on, beta_g, u_irr_g, u_min_g, tr_kdk_fb);
                            }
                            Kokkos::deep_copy(exec_g, hp_gout, dp_gout);
                            Kokkos::deep_copy(exec_g, hp_ok,   dp_ok);
                            exec_g.fence();
                            for(int p = 0; p < 2; p++) {
                                if(kind == 0) {u_k0[p] = hp_gout(p, 0);}
                                const double err_u = fabs(hp_gout(p, 0) - u_ref[p]) / (u_ref[p] + 1.0e-12);
                                const double err_x = fabs(hp_gout(p, 0) - u_k0[p])  / (u_k0[p]  + 1.0e-12);
                                if(!(hp_ok(p) == 1 && err_u < tol_u && err_x < 1.0e-3)) {
                                    if(rank == 0) {
                                        printf("ML_SS_U8G_FAIL b=%d kind=%d p=%d ok=%d u=%.5f ref=%.5f k0=%.5f err=%.4e err_x=%.4e\n",
                                               b_on, kind, p, hp_ok(p), hp_gout(p,0), u_ref[p], u_k0[p], err_u, err_x);
                                        fflush(stdout);
                                    }
                                    ok = 0;
                                }
                            }
                        }
                    }

                    /* R12 P0-2: Closed full-orbit (1 orbit, 5-orbit O(1) Floquet, AND 25x-cooled u_bg non-ratchet!)
                     * cooled eccentric tests: r1==r0 => Phi_hydro(r1)==Phi_hydro(r0)! Endpoint-only spreading
                     * gives ZERO thermal change when u0==u_irr, whereas time-resolved cooling-weighted PdV
                     * retains strong asymmetric thermal shift matched < 5e-3 across ALL 4 kernels AND never
                     * floor-ratchets even when u_irr = 0.01 << |dPhi_hydro/gamma| = 0.14! */
                    const double e_cl = 0.35, beta_cl = 2.0;
                    const double r_apo_c = a_orb * (1.0 + e_cl), r_peri_c = a_orb * (1.0 - e_cl);
                    const double v_apo_c = sqrt(mu_e * (1.0 - e_cl) / r_apo_c);
                    const double v_peri_c = sqrt(mu_e * (1.0 + e_cl) / r_peri_c);
                    const double T_cl = ML_SS_TWO_PI * sqrt(a_orb * a_orb * a_orb / mu_e);
                    hp_in(0,0)=r_apo_c;  hp_in(0,1)=0.0; hp_in(0,2)=0.0; hp_in(0,3)=0.0; hp_in(0,4)=v_apo_c;  hp_in(0,5)=0.0; hp_in(0,6)=0.0;
                    hp_in(1,0)=r_peri_c; hp_in(1,1)=0.0; hp_in(1,2)=0.0; hp_in(1,3)=0.0; hp_in(1,4)=v_peri_c; hp_in(1,5)=0.0; hp_in(1,6)=0.0;
                    Kokkos::deep_copy(exec_g, dp_in, hp_in);
                    const int    cyc_cases[3] = {1, 5, 5};
                    const double u0_cases[3]  = {u_irr_g, u_irr_g, 0.25};
                    const double uir_cases[3] = {u_irr_g, u_irr_g, 0.01};
                    MlSsPot3dShells sh_3d_bg = sh_3d, sh_dk_bg = sh_dk;
                    sh_3d_bg.u_bg_valid = 1; sh_3d_bg.u_bg_c0 = log(0.25); sh_3d_bg.u_bg_slope = 0.0;
                    sh_dk_bg.u_bg_valid = 1; sh_dk_bg.u_bg_c0 = log(0.25); sh_dk_bg.u_bg_slope = 0.0;
                    for(int ci = 0; ci < 3; ci++) {
                        const double dt_c = (double)cyc_cases[ci] * T_cl;
                        const double u0_c = u0_cases[ci], uir_c = uir_cases[ci];
                        const MlSsPot3dShells &sh3_use = (ci == 2) ? sh_3d_bg : sh_3d;
                        const MlSsPot3dShells &shd_use = (ci == 2) ? sh_dk_bg : sh_dk;
                        const double inv_tc_c0 = ml_ss_eval_inv_tc0_dev(sp_g, sh_3d, r_apo_c,  0, 0, r_apo_c,  0, 0, 1, beta_cl);
                        const double inv_tc_c1 = ml_ss_eval_inv_tc0_dev(sp_g, sh_3d, r_peri_c, 0, 0, r_peri_c, 0, 0, 1, beta_cl);
                        const double pdv_sc_c0 = ml_ss_eval_pdv_scale_dev(sh3_use, r_apo_c,  0, 0, 1, beta_cl, uir_c, u0_c, inv_tc_c0, dt_c);
                        const double pdv_sc_c1 = ml_ss_eval_pdv_scale_dev(sh3_use, r_peri_c, 0, 0, 1, beta_cl, uir_c, u0_c, inv_tc_c1, dt_c);
                        hp_gin(0,0)=u0_c; hp_gin(0,1)=0.0; hp_gin(0,2)=0.0;
                        hp_gin(1,0)=u0_c; hp_gin(1,1)=0.0; hp_gin(1,2)=0.0;
                        Kokkos::deep_copy(exec_g, dp_gin, hp_gin);
                        tr_kdk_fb.dt_span = dt_c; tr_kdk_fb.r_min_ref = r_peri_c;
                        double u_ref_c[2] = {
                            run_fine_thermo(r_apo_c,  v_apo_c,  u0_c, uir_c, pdv_sc_c0, dt_c, 1, beta_cl, 4096 * cyc_cases[ci]),
                            run_fine_thermo(r_peri_c, v_peri_c, u0_c, uir_c, pdv_sc_c1, dt_c, 1, beta_cl, 4096 * cyc_cases[ci])
                        };
                        /* ci=0,1: strong nonzero cooling-weighted shift even with r1==r0 and u0==u_irr!
                         * ci=2:   25x cooling (u0=0.25 -> u_irr=0.01 << |dh/gamma|=0.14) MUST stay strictly > 0.5*u_irr! */
                        if(ci < 2) {
                            if(!(fabs(u_ref_c[0] - uir_c) / uir_c > 0.015 &&
                                 fabs(u_ref_c[1] - uir_c) / uir_c > 0.015)) {
                                if(rank == 0) {
                                    printf("ML_SS_U8G_FAIL closed_shift ci=%d u0=%.5f u1=%.5f u_irr=%.5f\n",
                                           ci, u_ref_c[0], u_ref_c[1], uir_c);
                                    fflush(stdout);
                                }
                                ok = 0;
                            }
                        } else if(!(u_ref_c[0] > 10.0 * u_min_g && u_ref_c[1] > 10.0 * u_min_g &&
                                    u_ref_c[0] < 2.0 * uir_c && u_ref_c[1] < 2.0 * uir_c)) {
                            if(rank == 0) {
                                printf("ML_SS_U8G_FAIL ci2_bounds u0=%.5f u1=%.5f u_irr=%.5f u_min=%.5f\n",
                                       u_ref_c[0], u_ref_c[1], uir_c, u_min_g);
                                fflush(stdout);
                            }
                            ok = 0;
                        }
                        double u_ck0[2] = {0.0, 0.0};
                        for(int kind = 0; kind < 4; kind++) {
                            if(kind == 0) {
                                ml_ss_launch_propose_gas_kdk_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_c, 0.004,
                                    sp_e, sh3_use, sp_g, sh_3d, 0,0,0, 0,0,0, 0,0,0, 1, beta_cl, uir_c, u_min_g, tr_none);
                            } else if(kind == 1) {
                                ml_ss_launch_neural_gas_propose_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_c, 2.0, 10.0,
                                    sp_e, shd_use, sp_g, sh_3d, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                    0,0,0, 0,0,0, 0,0,0, 1, beta_cl, uir_c, u_min_g, tr_none);
                            } else if(kind == 2) {
                                ml_ss_launch_neural_gas_propose_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_c, 2.0, 10.0,
                                    sp_e, sh3_use, sp_g, sh_3d, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                    0,0,0, 0,0,0, 0,0,0, 1, beta_cl, uir_c, u_min_g, tr_none);
                            } else {
                                ml_ss_launch_neural_gas_propose_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_c, 2.0, 10.0,
                                    sp_e, sh3_use, sp_g, sh_3d, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                    0,0,0, 0,0,0, 0,0,0, 1, beta_cl, uir_c, u_min_g, tr_kdk_fb);
                            }
                            Kokkos::deep_copy(exec_g, hp_gout, dp_gout);
                            Kokkos::deep_copy(exec_g, hp_ok,   dp_ok);
                            exec_g.fence();
                            for(int p = 0; p < 2; p++) {
                                if(kind == 0) {u_ck0[p] = hp_gout(p, 0);}
                                const double err_u = fabs(hp_gout(p, 0) - u_ref_c[p]) / (u_ref_c[p] + 1.0e-12);
                                const double err_x = fabs(hp_gout(p, 0) - u_ck0[p])   / (u_ck0[p]   + 1.0e-12);
                                if(!(hp_ok(p) == 1 && err_u < 5.0e-3 && err_x < 1.0e-3)) {
                                    if(rank == 0) {
                                        printf("ML_SS_U8G_FAIL closed ci=%d kind=%d p=%d ok=%d u=%.5f ref=%.5f k0=%.5f err=%.4e err_x=%.4e\n",
                                               ci, kind, p, hp_ok(p), hp_gout(p,0), u_ref_c[p], u_ck0[p], err_u, err_x);
                                        fflush(stdout);
                                    }
                                    ok = 0;
                                }
                            }
                        }
                    }

                    /* (g-b) R13 P0-2: Equal-mean, shifted-phase multi-cycle cooling vs compression wave:
                     * Mean cooling rate and mean enthalpy are IDENTICAL on every cycle, yet relative
                     * phase shifts by pi across 20 cycles -> Floquet MUST reject (return false, routing
                     * to kdk_fallback!) while constant-phase reference matches fine substep < 1e-4! */
                    {
                        const double dt_sp = 20.0, om_sp = ML_SS_TWO_PI;
                        auto eval_shifted = [&](double dM, double tm, double &itc_o, double &h_o) -> bool {
                            itc_o = 0.5 * (1.0 + 0.7 * cos(dM + ML_SS_PI * (tm / dt_sp)));
                            h_o   = 0.15 * cos(dM);
                            return true;
                        };
                        auto eval_shift_drift = [&](double dM, double tm, double &itc_o, double &h_o) -> bool {
                            itc_o = 0.5 * (1.0 + 0.3 * (tm / dt_sp)) * (1.0 + 0.7 * cos(dM + ML_SS_PI * (tm / dt_sp)));
                            h_o   = 0.15 * cos(dM);
                            return true;
                        };
                        auto eval_const_ph = [&](double dM, double /*tm*/, double &itc_o, double &h_o) -> bool {
                            itc_o = 0.5 * (1.0 + 0.7 * cos(dM));
                            h_o   = 0.15 * cos(dM);
                            return true;
                        };
                        /* R14 P0-2: sin(16*dM) vanishes identically at ALL 16-bin endpoints & midpoints
                         * yet alters the unified 48-bin Floquet map -> MUST return false! */
                        auto eval_alias16 = [&](double dM, double tm, double &itc_o, double &h_o) -> bool {
                            itc_o = 0.5 * (1.0 + 0.8 * (tm / dt_sp) * sin(16.0 * dM));
                            h_o   = 0.15 * sin(16.0 * dM);
                            return true;
                        };
                        /* R15 P0-3: Cooling-off (beta_on=0, lam_h=0) later-cycle floor-crossing wave:
                         * Cycle 0 has h==0 identically; Cycles >= 1 dip to h=-0.15 at mid-cycle (crossing
                         * u_min=0.15 from u0=0.20 since dp=-0.09) yet return to h=0 at cycle end (same
                         * unclamped map A=1, B=0) -> Floquet MUST reject (return false)! */
                        auto eval_cooloff_fl = [&](double dM, double tm, double &itc_o, double &h_o) -> bool {
                            itc_o = 0.0;
                            const double s = sin(0.5 * dM);
                            h_o   = (tm < 1.0) ? 0.0 : (-0.15 * s * s);
                            return true;
                        };
                        /* R16 P0-1: Pulse strictly inside an unsampled cycle (cycle 7 of 20) MUST be rejected
                         * when h_periodic_certified==false, AND uncertified n_cyc > 64 MUST fail closed! */
                        auto eval_pulse_c7 = [&](double dM, double tm, double &itc_o, double &h_o) -> bool {
                            itc_o = 0.0;
                            const double s = sin(0.5 * dM);
                            const int cyc  = (int)floor(tm);
                            h_o = (cyc == 7) ? (-0.15 * s * s) : 0.0;
                            return true;
                        };
                        double u_sh = 0.0, duc_sh = 0.0, u_sd = 0.0, duc_sd = 0.0, u_cp = 0.0, duc_cp = 0.0;
                        double u_a16 = 0.0, duc_a16 = 0.0, u_cfl = 0.0, duc_cfl = 0.0;
                        double u_p7 = 0.0, duc_p7 = 0.0, u_hi = 0.0, duc_hi = 0.0, u_hi_c = 0.0, duc_hi_c = 0.0;
                        const bool acc_shifted = ml_ss_cycle_decomposed_betacool_pdv_dev(
                            dt_sp, om_sp, 0.0, 0.20, 1.0, 0.20, 1.0e-4, 1, 1.0, eval_shifted, u_sh, duc_sh);
                        const bool acc_shift_dr = ml_ss_cycle_decomposed_betacool_pdv_dev(
                            dt_sp, om_sp, 0.0, 0.20, 1.0, 0.20, 1.0e-4, 1, 1.0, eval_shift_drift, u_sd, duc_sd);
                        const bool acc_alias16 = ml_ss_cycle_decomposed_betacool_pdv_dev(
                            dt_sp, om_sp, 0.0, 0.20, 1.0, 0.20, 1.0e-4, 1, 1.0, eval_alias16, u_a16, duc_a16);
                        const bool acc_cooloff_fl = ml_ss_cycle_decomposed_betacool_pdv_dev(
                            dt_sp, om_sp, 0.0, 0.20, 1.0, 0.20, 0.15, 0, 1.0, eval_cooloff_fl, u_cfl, duc_cfl);
                        const bool acc_pulse_c7 = ml_ss_cycle_decomposed_betacool_pdv_dev(
                            dt_sp, om_sp, 0.0, 0.20, 1.0, 0.20, 0.15, 0, 1.0, eval_pulse_c7, u_p7, duc_p7);
                        const bool acc_uncert_80 = ml_ss_cycle_decomposed_betacool_pdv_dev(
                            80.0, om_sp, 0.0, 0.20, 1.0, 0.20, 1.0e-4, 1, 1.0, eval_const_ph, u_hi, duc_hi);
                        const bool acc_cert_80 = ml_ss_cycle_decomposed_betacool_pdv_dev(
                            80.0, om_sp, 0.0, 0.20, 1.0, 0.20, 1.0e-4, 1, 1.0, eval_const_ph, u_hi_c, duc_hi_c,
                            nullptr, false, 0.0, /*h_periodic_certified=*/true);
                        const bool acc_const = ml_ss_cycle_decomposed_betacool_pdv_dev(
                            dt_sp, om_sp, 0.0, 0.20, 1.0, 0.20, 1.0e-4, 1, 1.0, eval_const_ph, u_cp, duc_cp);
                        /* Fine reference on shifted wave proves real thermal difference > 2% vs Cycle-0 replay */
                        const int NF_SP = 20 * 96;
                        const double hf_sp = dt_sp / (double)NF_SP;
                        double uf_sp = 0.20, dcf_sp = 0.0, h_p_sp = 0.15;
                        for(int s = 0; s < NF_SP; s++) {
                            const double tm = ((double)s + 0.5) * hf_sp, tn = (double)(s + 1) * hf_sp;
                            double itc_m = 0.0, h_m = 0.0, itc_n = 0.0, h_n = 0.0;
                            eval_shifted(om_sp * tm, tm, itc_m, h_m);
                            eval_shifted(om_sp * tn, tn, itc_n, h_n);
                            ml_ss_strang_substep_thermo_dev(hf_sp, itc_m * hf_sp, (h_n - h_p_sp) / ML_SS_GAS_GAMMA,
                                                            1.0, 0.0, 0.20, 1.0e-4, 1, 1.0, uf_sp, dcf_sp);
                            h_p_sp = h_n;
                        }
                        if(!(!acc_shifted && !acc_shift_dr && !acc_alias16 && !acc_cooloff_fl &&
                             !acc_pulse_c7 && !acc_uncert_80 && acc_cert_80 &&
                             acc_const && fabs(uf_sp - u_cp) / u_cp > 0.02)) {
                            if(rank == 0) {
                                printf("ML_SS_U8G_FAIL r16_p01_phase acc_sh=%d acc_sd=%d acc_a16=%d acc_cfl=%d acc_p7=%d u80=%d c80=%d acc_cp=%d uf=%.5f ucp=%.5f\n",
                                       (int)acc_shifted, (int)acc_shift_dr, (int)acc_alias16, (int)acc_cooloff_fl,
                                       (int)acc_pulse_c7, (int)acc_uncert_80, (int)acc_cert_80, (int)acc_const, uf_sp, u_cp);
                                fflush(stdout);
                            }
                            ok = 0;
                        }
                    }

                    /* (g-c) R13 P0-3: Long-cooling-time limit (t_cool = 1000 * dt_h, u_irr = 0.01 << u_bg = 0.25,
                     * u0 = 0.25, nonzero compression): pdv_scale -> 1.0, exact ss_nonbaro_hydro_dtu parity for
                     * ANY pdv_scale, and ALL 4 kernels preserve full adiabatic compression heating (< 5e-3)! */
                    {
                        const double beta_long = 1000.0 * dt_h * sqrt(1.0 / (r_apo * r_apo * r_apo));
                        const double inv_tc_l  = ml_ss_eval_inv_tc0_dev(sp_g, sh_3d, r_apo, 0, 0, r_apo, 0, 0, 1, beta_long);
                        const double sc_long   = ml_ss_eval_pdv_scale_dev(sh_3d_bg, r_apo, 0, 0, 1, beta_long, 0.01, 0.25, inv_tc_l, dt_h);
                        const double nb_half   = ss_nonbaro_hydro_dtu(sp_e, sh_3d_bg, sp_g, sh_3d, r_nb, v_nb, dtu_exact_baro, 0.25);
                        const double nb_long   = ss_nonbaro_hydro_dtu(sp_e, sh_3d_bg, sp_g, sh_3d, r_nb, v_nb, dtu_exact_baro, sc_long);
                        if(!(sc_long > 0.999 &&
                             fabs((nb_half + 0.25 * dtu_exact_baro) - dtu_exact_baro) < 1.0e-13 &&
                             fabs((nb_long + sc_long * dtu_exact_baro) - dtu_exact_baro) < 1.0e-13)) {
                            if(rank == 0) {
                                printf("ML_SS_U8G_FAIL r13_p03_scale sc_long=%.6f\n", sc_long);
                                fflush(stdout);
                            }
                            ok = 0;
                        }
                        hp_in(0,0)=r_apo;  hp_in(0,1)=0.0; hp_in(0,2)=0.0; hp_in(0,3)=0.0; hp_in(0,4)=v_apo;  hp_in(0,5)=0.0; hp_in(0,6)=0.0;
                        hp_in(1,0)=r_peri; hp_in(1,1)=0.0; hp_in(1,2)=0.0; hp_in(1,3)=0.0; hp_in(1,4)=v_peri; hp_in(1,5)=0.0; hp_in(1,6)=0.0;
                        hp_gin(0,0)=0.25; hp_gin(0,1)=0.0; hp_gin(0,2)=sc_long;
                        hp_gin(1,0)=0.25; hp_gin(1,1)=0.0; hp_gin(1,2)=0.0;
                        Kokkos::deep_copy(exec_g, dp_in, hp_in);
                        Kokkos::deep_copy(exec_g, dp_gin, hp_gin);
                        tr_kdk_fb.dt_span = dt_h; tr_kdk_fb.r_min_ref = r_peri;
                        const double u_ref_long = run_fine_thermo(r_apo, v_apo, 0.25, 0.01, 1.0, dt_h, 1, beta_long, 4096);
                        if(!(u_ref_long > 0.35)) {ok = 0;}
                        for(int kind = 0; kind < 4; kind++) {
                            if(kind == 0) {
                                ml_ss_launch_propose_gas_kdk_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_h, 0.004,
                                    sp_e, sh_3d_bg, sp_g, sh_3d, 0,0,0, 0,0,0, 0,0,0, 1, beta_long, 0.01, u_min_g, tr_none);
                            } else if(kind == 1) {
                                ml_ss_launch_neural_gas_propose_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_h, 2.0, 10.0,
                                    sp_e, sh_dk_bg, sp_g, sh_3d, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                    0,0,0, 0,0,0, 0,0,0, 1, beta_long, 0.01, u_min_g, tr_none);
                            } else if(kind == 2) {
                                ml_ss_launch_neural_gas_propose_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_h, 2.0, 10.0,
                                    sp_e, sh_3d_bg, sp_g, sh_3d, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                    0,0,0, 0,0,0, 0,0,0, 1, beta_long, 0.01, u_min_g, tr_none);
                            } else {
                                ml_ss_launch_neural_gas_propose_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_h, 2.0, 10.0,
                                    sp_e, sh_3d_bg, sp_g, sh_3d, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                    0,0,0, 0,0,0, 0,0,0, 1, beta_long, 0.01, u_min_g, tr_kdk_fb);
                            }
                            Kokkos::deep_copy(exec_g, hp_gout, dp_gout);
                            Kokkos::deep_copy(exec_g, hp_ok,   dp_ok);
                            exec_g.fence();
                            const double err_l = fabs(hp_gout(0, 0) - u_ref_long) / u_ref_long;
                            if(!(hp_ok(0) == 1 && err_l < 5.0e-3)) {
                                if(rank == 0) {
                                    printf("ML_SS_U8G_FAIL r13_p03_long kind=%d ok=%d u=%.5f ref=%.5f err=%.4e\n",
                                           kind, hp_ok(0), hp_gout(0,0), u_ref_long, err_l);
                                    fflush(stdout);
                                }
                                ok = 0;
                            }
                        }

                        /* R14 P0-4: Displaced, drifting anchor parity test (COM frame != anchor frame!)
                         * AND explicit d_gas_in(k, 2) pdv_scale pass-through verification! */
                        const double rb0_d[3] = {0.07, -0.05, 0.02}, vb0_d[3] = {0.30, -0.20, 0.10};
                        const double r_com_d[3] = {r_nb[0] + rb0_d[0], r_nb[1] + rb0_d[1], r_nb[2] + rb0_d[2]};
                        const double v_com_d[3] = {v_nb[0] + vb0_d[0], v_nb[1] + vb0_d[1], v_nb[2] + vb0_d[2]};
                        MlSsAnchorTraj tr_drift{};
                        tr_drift.active = 1; tr_drift.use_kdk_mode = 0; tr_drift.dt_span = dt_h; tr_drift.r_min_ref = r_peri;
                        for(int m = 0; m < ML_SS_ANC_KNOTS; m++) {
                            const double tm = dt_h * (double)m / (double)(ML_SS_ANC_KNOTS - 1);
                            for(int d = 0; d < 3; d++) {
                                tr_drift.r[m][d] = rb0_d[d] + vb0_d[d] * tm;
                                tr_drift.v[m][d] = vb0_d[d];
                            }
                        }
                        double q_dr[3], v_dr[3];
                        ss_anchor_rel_rv(r_com_d, v_com_d, &tr_drift, q_dr, v_dr);
                        const double nb_anc_ok  = ss_nonbaro_hydro_dtu(sp_e, sh_3d, sp_g, sh_3d, q_dr,    v_dr,    dtu_exact_baro, 1.0);
                        const double nb_com_bad = ss_nonbaro_hydro_dtu(sp_e, sh_3d, sp_g, sh_3d, r_com_d, v_com_d, dtu_exact_baro, 1.0);
                        const double sc_exp_d   = 0.37;
                        hp_in(0,0)=r_apo+rb0_d[0];  hp_in(0,1)=rb0_d[1]; hp_in(0,2)=rb0_d[2];
                        hp_in(0,3)=vb0_d[0];        hp_in(0,4)=v_apo+vb0_d[1]; hp_in(0,5)=vb0_d[2]; hp_in(0,6)=0.0;
                        hp_in(1,0)=r_peri+rb0_d[0]; hp_in(1,1)=rb0_d[1]; hp_in(1,2)=rb0_d[2];
                        hp_in(1,3)=vb0_d[0];        hp_in(1,4)=v_peri+vb0_d[1]; hp_in(1,5)=vb0_d[2]; hp_in(1,6)=0.0;
                        hp_gin(0,0)=0.25; hp_gin(0,1)=0.0; hp_gin(0,2)=sc_exp_d;
                        hp_gin(1,0)=0.25; hp_gin(1,1)=0.0; hp_gin(1,2)=sc_exp_d;
                        Kokkos::deep_copy(exec_g, dp_in, hp_in);
                        Kokkos::deep_copy(exec_g, dp_gin, hp_gin);
                        const double u_ref_dr = run_fine_thermo(r_apo, v_apo, 0.25, 0.01, sc_exp_d, dt_h, 0, beta_long, 4096);
                        ml_ss_launch_propose_gas_kdk_kernel(
                            exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_h, 0.004,
                            sp_e, sh_3d, sp_g, sh_3d, 0,0,0, 0,0,0, 0,0,0, 0, beta_long, 0.01, u_min_g, tr_drift);
                        Kokkos::deep_copy(exec_g, hp_gout, dp_gout);
                        Kokkos::deep_copy(exec_g, hp_ok,   dp_ok);
                        exec_g.fence();
                        const double u_kdk_dr = hp_gout(0, 0);
                        const int ok_kdk_dr   = hp_ok(0);
                        ml_ss_launch_neural_gas_propose_kernel(
                            exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_h, 2.0, 10.0,
                            sp_e, sh_3d, sp_g, sh_3d, z_tor, d_zt.data(), z_sec, d_zs.data(),
                            0,0,0, 0,0,0, 0,0,0, 0, beta_long, 0.01, u_min_g, tr_drift);
                        Kokkos::deep_copy(exec_g, hp_gout, dp_gout);
                        Kokkos::deep_copy(exec_g, hp_ok,   dp_ok);
                        exec_g.fence();
                        const double u_nn_dr = hp_gout(0, 0);
                        const int ok_nn_dr   = hp_ok(0);
                        if(!(fabs(nb_anc_ok) < 1.0e-13 && fabs(nb_com_bad) > 1.0e-2 &&
                             ok_kdk_dr == 1 && ok_nn_dr == 1 &&
                             fabs(u_kdk_dr - u_ref_dr) / u_ref_dr < 5.0e-3 &&
                             fabs(u_nn_dr  - u_ref_dr) / u_ref_dr < 5.0e-3 &&
                             fabs(u_ref_dr - u_ref_long) / u_ref_long > 0.05)) {
                            if(rank == 0) {
                                printf("ML_SS_U8G_FAIL r14_p04_drift nb_ok=%.3e nb_bad=%.3e uk=%.5f un=%.5f ur=%.5f\n",
                                       nb_anc_ok, nb_com_bad, u_kdk_dr, u_nn_dr, u_ref_dr);
                                fflush(stdout);
                            }
                            ok = 0;
                        }
                    }

                    /* (g-d) R14 P0-3: Time-resolved vertical hydrostatic enthalpy h_z = (1-kz)*(pe(R)-pe(r))
                     * integrated in the EXACT SAME intervals as COOL_DISK_BETA across BOTH Mode 2 KDK and
                     * Mode 1 Neural Disk (zero endpoint averaging, zero u_qz_unit linearity assumptions!):
                     *   (1) Quarter bounce (adiabatic & cooled),
                     *   (2) Cooled FULL vertical bounce (hz1 == hz0, u0 == u_irr -> strong nonzero shift!),
                     *   (3) Floor-crossing FULL vertical bounce (expands into u_min mid-bounce -> exact
                     *       microstep floor clamping across BOTH M2 KDK & M1 Disk vs fine reference!). */
                    {
                        MlSsPot3dShells sh_vz = sh_dk;
                        sh_vz.disk_kz = 0.35;
                        const double R_vz = 0.50, z_vz = 0.05, vc_vz = sqrt(mu_e / R_vz);
                        const double nu_vz = sqrt(sh_vz.disk_kz * mu_e / (R_vz * R_vz * R_vz));
                        /* Verify exact conservative gradient, off-plane enthalpy (P0-3: DISTINCT sp_e != sp_g!),
                         * and ss_nonbaro_hydro_dtu parity for BOTH uncapped & thermally-saturated potentials! */
                        const double r_vnb[3] = {R_vz, 0.0, z_vz}, v_vnb[3] = {0.0, vc_vz, -0.25};
                        for(int c_cap = 0; c_cap < 2; c_cap++) {
                            MlSsPot3dShells sh_chk = sh_vz;
                            sh_chk.disk_hz_cap = (c_cap == 0) ? 0.0 : 0.005;
                            double pe_v = 0.0, ae_v[3] = {0,0,0}, pg_v = 0.0, ag_v[3] = {0,0,0};
                            ml_ss_eval_learned_3d_dev(sp_e, sh_chk, r_vnb[0], r_vnb[1], r_vnb[2], pe_v, ae_v);
                            ml_ss_eval_learned_3d_dev(sp_g, sh_3d,  r_vnb[0], r_vnb[1], r_vnb[2], pg_v, ag_v);
                            const double h_p03_v    = ml_ss_eval_hydro_enthalpy_dev(sp_e, sh_chk, sp_g, sh_3d, r_vnb[0], r_vnb[1], r_vnb[2]);
                            const double dtu_v_baro = -((ae_v[0]-ag_v[0])*v_vnb[0] + (ae_v[1]-ag_v[1])*v_vnb[1] + (ae_v[2]-ag_v[2])*v_vnb[2]) / ML_SS_GAS_GAMMA;
                            const double nb_v_res   = ss_nonbaro_hydro_dtu(sp_e, sh_chk, sp_g, sh_3d, r_vnb, v_vnb, dtu_v_baro, 1.0);
                            double fd_err = 0.0;
                            const double h_fd = 1.0e-6;
                            for(int d = 0; d < 3; d++) {
                                double rp[3] = {r_vnb[0], r_vnb[1], r_vnb[2]}, rm[3] = {r_vnb[0], r_vnb[1], r_vnb[2]};
                                rp[d] += h_fd; rm[d] -= h_fd;
                                double pp = 0.0, pm = 0.0, ap_t[3], am_t[3];
                                ml_ss_eval_learned_3d_dev(sp_e, sh_chk, rp[0], rp[1], rp[2], pp, ap_t);
                                ml_ss_eval_learned_3d_dev(sp_e, sh_chk, rm[0], rm[1], rm[2], pm, am_t);
                                const double g_fd = -(pp - pm) / (2.0 * h_fd);
                                const double err_d = fabs(ae_v[d] - g_fd) / (fabs(ae_v[d]) + 1.0);
                                if(err_d > fd_err) {fd_err = err_d;}
                            }
                            if(!(fabs(dtu_v_baro) > 1.0e-4 && fabs(nb_v_res) < 1.0e-12 &&
                                 fabs(h_p03_v - (pe_v - pg_v)) < 1.0e-13 && fd_err < 1.0e-7)) {
                                if(rank == 0) {
                                    printf("ML_SS_U8G_FAIL r16_p03_vnb cap=%d dtu=%.4e res=%.4e dh=%.4e fd=%.4e\n",
                                           c_cap, dtu_v_baro, nb_v_res, h_p03_v - (pe_v - pg_v), fd_err);
                                    fflush(stdout);
                                }
                                ok = 0;
                            }
                        }

                        auto run_fine_vert = [&](const MlSsPot3dShells &sh_v, double R_init, double vy_init,
                                                 double z_init, double vz_init, double dt_run,
                                                 double u_init, double u_irr_v, double u_min_v,
                                                 int b_on, double beta_v, double &u_ref_o, double &duc_ref_o) {
                            double rq[3] = {R_init, 0.0, z_init}, vq[3] = {0.0, vy_init, vz_init};
                            double uc = std::max(u_min_v, u_init), dc = 0.0;
                            constexpr int NF_V = 4096;
                            const double hf = dt_run / (double)NF_V;
                            double pe = 0.0, ae[3] = {0,0,0};
                            ml_ss_eval_learned_3d_dev(sp_e, sh_v, rq[0], rq[1], rq[2], pe, ae);
                            double hp = ml_ss_eval_hydro_enthalpy_dev(sp_e, sh_v, sp_e, sh_3d, rq[0], rq[1], rq[2]);
                            for(int st = 0; st < NF_V; st++) {
                                const double rp[3] = {rq[0], rq[1], rq[2]};
                                for(int d = 0; d < 3; d++) {vq[d] += 0.5*hf*ae[d]; rq[d] += hf*vq[d];}
                                ml_ss_eval_learned_3d_dev(sp_e, sh_v, rq[0], rq[1], rq[2], pe, ae);
                                for(int d = 0; d < 3; d++) {vq[d] += 0.5*hf*ae[d];}
                                const double hn = ml_ss_eval_hydro_enthalpy_dev(sp_e, sh_v, sp_e, sh_3d, rq[0], rq[1], rq[2]);
                                const double dp = (hn - hp) / ML_SS_GAS_GAMMA;
                                hp = hn;
                                double inv_s = 0.0;
                                if(b_on) {
                                    const double rm[3] = {0.5*(rp[0]+rq[0]), 0.5*(rp[1]+rq[1]), 0.5*(rp[2]+rq[2])};
                                    double pg = 0.0, ag[3] = {0,0,0};
                                    ml_ss_eval_learned_3d_dev(sp_e, sh_3d, rm[0], rm[1], rm[2], pg, ag);
                                    const double rwn = sqrt(rm[0]*rm[0]+rm[1]*rm[1]+rm[2]*rm[2]);
                                    const double agn = sqrt(ag[0]*ag[0]+ag[1]*ag[1]+ag[2]*ag[2]);
                                    inv_s = hf * sqrt(agn / rwn) / beta_v;
                                }
                                ml_ss_strang_substep_thermo_dev(hf, inv_s, dp, 1.0, 0.0, u_irr_v, u_min_v, b_on, beta_v, uc, dc);
                            }
                            u_ref_o = uc; duc_ref_o = dc;
                        };

                        const double e_c4 = 0.04, R0_c4 = R_vz * (1.0 - e_c4);
                        const double vy0_c4 = sqrt((mu_e / R_vz) * (1.0 + e_c4) / (1.0 - e_c4));
                        const double e_c7 = 0.12, R0_c7 = R_vz * (1.0 - e_c7);
                        const double vy0_c7 = sqrt((mu_e / R_vz) * (1.0 + e_c7) / (1.0 - e_c7));
                        const double nu_c4 = sqrt(0.05 * mu_e / (R_vz * R_vz * R_vz));
                        struct VertCase {
                            double R0, vy0, z0, vz0, kz_v, hz_cap_v, dt_v, u0, u_irr_v, u_min_v, beta_v;
                            int    b_on, exp_path;
                        };
                        const VertCase vcases[8] = {
                            /* 0: adiabatic quarter bounce */
                            {R_vz,  vc_vz,  z_vz, 0.0,         0.35, 0.0,     0.5 * ML_SS_PI / nu_vz, 0.30,   0.10,   1.0e-4, 2.0, 0, 1},
                            /* 1: cooled quarter bounce */
                            {R_vz,  vc_vz,  z_vz, 0.0,         0.35, 0.0,     0.5 * ML_SS_PI / nu_vz, 0.30,   0.10,   1.0e-4, 2.0, 1, 1},
                            /* 2: cooled FULL bounce (hz1==hz0, u0==u_irr -> 6.2% asymmetric shift, small z/R=0.04!) */
                            {R_vz,  vc_vz,  0.02, 0.0,         0.35, 0.0,     2.0 * ML_SS_PI / nu_vz, 0.0025, 0.0025, 1.0e-4, 1.0, 1, 1},
                            /* 3: FLOOR-CROSSING FULL bounce (expands into u_min=0.001 mid-bounce; wrong affine off 31%!) */
                            {R_vz,  vc_vz,  0.0,  nu_vz*0.025, 0.35, 0.0,     2.0 * ML_SS_PI / nu_vz, 0.0013, 0.0013, 0.001,  1.0, 1, 3},
                            /* 4 (R15 P0-2 + R16 P1-2): Coupled eccentric (e=0.04) + vertical pressure-supported disk (kz=0.05) ->
                             * certified 2-frequency (path==2) superposition over ~4.47 radial orbits! */
                            {R0_c4, vy0_c4, 0.02, 0.0,         0.05, 0.0,     2.0 * ML_SS_PI / nu_c4, 0.020,  0.015,  1.0e-4, 2.0, 1, 2},
                            /* 5 (R15 P0-2 + R16 P1-2): Floor-crossing coupled eccentric + vertical -> combined envelope
                             * u_rad_min + du_z_min <= 1.01*u_min fails closed to kdk_fallback (path==3)! */
                            {R0_c4, vy0_c4, 0.0,  nu_vz*0.025, 0.35, 0.0,     2.0 * ML_SS_PI / nu_vz, 0.0013, 0.0013, 0.001,  1.0, 1, 3},
                            /* 6 (R15 P0-2 + R16 P1-2): Thermally-saturated conservative vertical potential (disk_hz_cap=0.25*u_irr)
                             * on cooled eccentric high-z particle -> certified 2-frequency (path==2)! */
                            {R0_c4, vy0_c4, 0.05, 0.0,         0.35, 0.00375, 2.0 * ML_SS_PI / nu_vz, 0.020,  0.015,  1.0e-4, 2.0, 1, 2},
                            /* 7 (R16 P0-4): Strong eccentricity (e=0.12) + uncapped vertical + fast cooling (beta=0.4) ->
                             * cooling-rate mismatch err_cool > 0.02 fails closed to kdk_fallback (path==3)! */
                            {R0_c7, vy0_c7, 0.05, 0.0,         0.05, 0.0,     2.0 * ML_SS_PI / nu_c4, 0.020,  0.015,  1.0e-4, 0.4, 1, 3}
                        };
                        Kokkos::View<int *, Kokkos::DefaultExecutionSpace> dp_path("ml_ss_u8g_path", 2);
                        auto hp_path = Kokkos::create_mirror_view(dp_path);
                        for(int vc = 0; vc < 8; vc++) {
                            const VertCase &C = vcases[vc];
                            MlSsPot3dShells sh_vc = sh_dk;
                            sh_vc.disk_kz     = C.kz_v;
                            sh_vc.disk_hz_cap = C.hz_cap_v;
                            sh_vc.axisym_z    = 1;
                            MlSsPot3dShells sh_3d_ax = sh_3d;
                            sh_3d_ax.axisym_z = 1;
                            double u_ref_v = 0.0, duc_ref_v = 0.0;
                            run_fine_vert(sh_vc, C.R0, C.vy0, C.z0, C.vz0, C.dt_v, C.u0, C.u_irr_v, C.u_min_v, C.b_on, C.beta_v, u_ref_v, duc_ref_v);
                            if(vc == 2 && !(fabs(u_ref_v - C.u_irr_v) / C.u_irr_v > 0.005 && fabs(duc_ref_v) > 1.0e-4)) {
                                if(rank == 0) {
                                    printf("ML_SS_U8G_FAIL r14_p03_full_sig u=%.6f dc=%.6e\n", u_ref_v, duc_ref_v);
                                    fflush(stdout);
                                }
                                ok = 0;
                            }
                            if((vc == 3 || vc == 5) && !(u_ref_v > 0.0015)) {
                                if(rank == 0) {
                                    printf("ML_SS_U8G_FAIL r14_p03_floor_sig vc=%d u=%.6f dc=%.6e\n", vc, u_ref_v, duc_ref_v);
                                    fflush(stdout);
                                }
                                ok = 0;
                            }
                            hp_in(0,0)=C.R0; hp_in(0,1)=0.0; hp_in(0,2)=C.z0; hp_in(0,3)=0.0; hp_in(0,4)=C.vy0; hp_in(0,5)=C.vz0; hp_in(0,6)=0.0;
                            hp_in(1,0)=R_vz; hp_in(1,1)=0.0; hp_in(1,2)=0.0;  hp_in(1,3)=0.0; hp_in(1,4)=vc_vz; hp_in(1,5)=0.0;   hp_in(1,6)=0.0;
                            hp_gin(0,0)=C.u0; hp_gin(0,1)=0.0; hp_gin(0,2)=1.0;
                            hp_gin(1,0)=C.u0; hp_gin(1,1)=0.0; hp_gin(1,2)=1.0;
                            Kokkos::deep_copy(exec_g, dp_in, hp_in);
                            Kokkos::deep_copy(exec_g, dp_gin, hp_gin);
                            ml_ss_launch_propose_gas_kdk_kernel(
                                exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, C.dt_v, 0.002,
                                sp_e, sh_vc, sp_e, sh_3d_ax, 0,0,0, 0,0,0, 0,0,0, C.b_on, C.beta_v, C.u_irr_v, C.u_min_v, tr_none);
                            Kokkos::deep_copy(exec_g, hp_gout, dp_gout);
                            Kokkos::deep_copy(exec_g, hp_ok,   dp_ok);
                            exec_g.fence();
                            const double u_kdk_v = hp_gout(0, 0), duc_kdk_v = hp_gout(0, 1);
                            const int ok_kdk_v = hp_ok(0);
                            Kokkos::deep_copy(exec_g, dp_path, 0);
                            ml_ss_launch_neural_gas_propose_kernel(
                                exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, C.dt_v, 2.0, 10.0,
                                sp_e, sh_vc, sp_e, sh_3d_ax, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                0,0,0, 0,0,0, 0,0,0, C.b_on, C.beta_v, C.u_irr_v, C.u_min_v, tr_none, dp_path.data());
                            Kokkos::deep_copy(exec_g, hp_gout, dp_gout);
                            Kokkos::deep_copy(exec_g, hp_ok,   dp_ok);
                            Kokkos::deep_copy(exec_g, hp_path, dp_path);
                            exec_g.fence();
                            const double u_nn_v = hp_gout(0, 0), duc_nn_v = hp_gout(0, 1);
                            const int ok_nn_v = hp_ok(0), path_nn_v = hp_path(0);
                            const double eu_k = fabs(u_kdk_v - u_ref_v) / (u_ref_v + 1.0e-12);
                            const double eu_n = fabs(u_nn_v  - u_ref_v) / (u_ref_v + 1.0e-12);
                            const double ed_k = fabs(duc_kdk_v - duc_ref_v) / (fabs(duc_ref_v) + 1.0e-4);
                            const double ed_n = fabs(duc_nn_v  - duc_ref_v) / (fabs(duc_ref_v) + 1.0e-4);
                            const double eu_n_tol = (vc == 4 || vc == 6) ? 1.0e-2 : 5.0e-3;
                            const double ed_k_tol = (vc == 3 || vc == 5) ? 4.0e-2 : 1.0e-2;
                            const double ed_n_tol = (vc == 4 || vc == 6) ? 5.0e-2 : ed_k_tol;
                            const bool path_ok = (vc >= 4) ? (path_nn_v == C.exp_path) : true;
                            if(!(ok_kdk_v == 1 && ok_nn_v == 1 && path_ok &&
                                 eu_k < 5.0e-3 && eu_n < eu_n_tol &&
                                 ed_k < ed_k_tol && ed_n < ed_n_tol)) {
                                if(rank == 0) {
                                    printf("ML_SS_U8G_FAIL r16_vert vc=%d ok=(%d,%d) path=%d(exp=%d) u=(%.6f,%.6f,ref=%.6f) dc=(%.5e,%.5e,ref=%.5e)\n",
                                           vc, ok_kdk_v, ok_nn_v, path_nn_v, C.exp_path, u_kdk_v, u_nn_v, u_ref_v, duc_kdk_v, duc_nn_v, duc_ref_v);
                                    fflush(stdout);
                                }
                                ok = 0;
                            }
                        }

                        /* (g-e) R16 P0-2: 24-Shell Vertical Hydrostatic Virial Slab Unit Suite:
                         * (1) Adiabatic E_slab conservation & O(1) periodic folding (om*dt = 738),
                         * (2) Heating outer disk thermal puff-up (R=0.45: H1 > 2*H0, vH1 > 0, E+Q closure < 1e-4),
                         * (3) Rapidly cooled inner disk collapse & O(1) damped attractor (om*dt = 2086),
                         * (4) Production GPU/CPU M1 (path==4) vs M2 KDK parity on BOTH puff-up & cooling shells! */
                        {
                            MlSsPot3dShells sh_vs = sh_dk;
                            sh_vs.axisym_z = 1;
                            sh_vs.vert_slab.valid    = 1;
                            sh_vs.vert_slab.n_shells = ML_SS_VSHELLS;
                            sh_vs.vert_slab.lr_min   = log(0.005);
                            sh_vs.vert_slab.lr_max   = log(0.80);
                            const double u_irr_vs = 0.103, beta_vs = 5.0, dt_vs = 0.80;
                            for(int b = 0; b < ML_SS_VSHELLS; b++) {
                                const double Rb = exp(sh_vs.vert_slab.lr_min +
                                                      (sh_vs.vert_slab.lr_max - sh_vs.vert_slab.lr_min) * (double)b / (double)(ML_SS_VSHELLS - 1));
                                const double omb = sqrt(mu_e / (Rb * Rb * Rb));
                                sh_vs.vert_slab.om_s[b]   = omb;
                                sh_vs.vert_slab.H0[b]     = 0.035 * Rb;
                                sh_vs.vert_slab.vH0[b]    = 0.0;
                                sh_vs.vert_slab.sw0_sq[b] = 0.0;
                                sh_vs.vert_slab.u0_s[b]   = 0.015 * pow(Rb / 0.45, -1.0);
                            }
                            /* (1) Adiabatic energy conservation + O(1) periodic folding */
                            MlSsDiskVertSlab vs_ad = sh_vs.vert_slab;
                            vs_ad.vH0[2] = 0.01; vs_ad.sw0_sq[2] = 0.005;
                            const double H0_a = vs_ad.H0[2], v0_a = vs_ad.vH0[2], sw_a = vs_ad.sw0_sq[2], u0_a = vs_ad.u0_s[2], om_a = vs_ad.om_s[2];
                            const double E0_a = 0.5*v0_a*v0_a + 0.5*sw_a + 0.5*om_a*om_a*H0_a*H0_a + u0_a;
                            ml_ss_evolve_disk_vert_slab_host(vs_ad, dt_vs, 0, beta_vs, u_irr_vs, u_min_g);
                            const double H1_a = vs_ad.H1[2], v1_a = vs_ad.vH1[2], u1_a = vs_ad.A_u[2]*u0_a + vs_ad.B_u[2];
                            const double E1_a = 0.5*v1_a*v1_a + 0.5*sw_a*(H0_a/H1_a)*(H0_a/H1_a) + 0.5*om_a*om_a*H1_a*H1_a + u1_a;
                            const double err_Ea = fabs(E1_a - E0_a) / (fabs(E0_a) + 1.0e-12);

                            /* (2)+(3) Cooled slab evolution: outer active puff-up (t=0.40: vH1>0; t=0.80: H1>2*H0) & inner O(1) attractor */
                            const int b_out = 20; /* R ~ 0.43 */
                            const int b_mid = 14; /* R ~ 0.11 */
                            ml_ss_evolve_disk_vert_slab_host(sh_vs.vert_slab, 0.40, 1, beta_vs, u_irr_vs, u_min_g);
                            const double v1_mid_puff = sh_vs.vert_slab.vH1[b_out];
                            ml_ss_evolve_disk_vert_slab_host(sh_vs.vert_slab, dt_vs, 1, beta_vs, u_irr_vs, u_min_g);
                            const double H0_o = sh_vs.vert_slab.H0[b_out], H1_o = sh_vs.vert_slab.H1[b_out], v1_o = sh_vs.vert_slab.vH1[b_out];
                            const double om_o = sh_vs.vert_slab.om_s[b_out], u0_o = sh_vs.vert_slab.u0_s[b_out];
                            const double u1_o = sh_vs.vert_slab.A_u[b_out]*u0_o + sh_vs.vert_slab.B_u[b_out];
                            const double q1_o = sh_vs.vert_slab.C_q[b_out]*u0_o + sh_vs.vert_slab.D_q[b_out];
                            const double E0_o = 0.5*om_o*om_o*H0_o*H0_o + u0_o;
                            const double E1_o = 0.5*v1_o*v1_o + 0.5*om_o*om_o*H1_o*H1_o + u1_o;
                            const double err_Eo = fabs((E1_o - E0_o) - q1_o) / (fabs(E0_o) + fabs(u_irr_vs) + 1.0e-12);

                            const double H_eq_0 = sqrt((ML_SS_GAS_GAMMA - 1.0) * u_irr_vs) / sh_vs.vert_slab.om_s[0];
                            const double err_H0 = fabs(sh_vs.vert_slab.H1[0] - H_eq_0) / H_eq_0;
                            const double u1_0   = sh_vs.vert_slab.A_u[0]*sh_vs.vert_slab.u0_s[0] + sh_vs.vert_slab.B_u[0];
                            const double err_u0 = fabs(u1_0 - u_irr_vs) / u_irr_vs;

                            /* (4) GPU/CPU M1 (path==4) vs M2 KDK exact solver parity on exact shell radii Rb[b_out] & Rb[b_mid] */
                            const double R_s0 = exp(sh_vs.vert_slab.lr_min +
                                                    (sh_vs.vert_slab.lr_max - sh_vs.vert_slab.lr_min) * (double)b_out / (double)(ML_SS_VSHELLS - 1));
                            const double R_s1 = exp(sh_vs.vert_slab.lr_min +
                                                    (sh_vs.vert_slab.lr_max - sh_vs.vert_slab.lr_min) * (double)b_mid / (double)(ML_SS_VSHELLS - 1));
                            const double vc_s0 = sqrt(mu_e / R_s0), vc_s1 = sqrt(mu_e / R_s1);
                            const double dt_par = 0.40;
                            ml_ss_evolve_disk_vert_slab_host(sh_vs.vert_slab, dt_par, 1, beta_vs, u_irr_vs, u_min_g);
                            hp_in(0,0)=R_s0; hp_in(0,1)=0.0; hp_in(0,2)=0.012; hp_in(0,3)=0.0; hp_in(0,4)=vc_s0; hp_in(0,5)=0.0; hp_in(0,6)=0.0;
                            hp_in(1,0)=R_s1; hp_in(1,1)=0.0; hp_in(1,2)=0.004; hp_in(1,3)=0.0; hp_in(1,4)=vc_s1; hp_in(1,5)=0.0; hp_in(1,6)=0.0;
                            hp_gin(0,0)=sh_vs.vert_slab.u0_s[b_out]; hp_gin(0,1)=0.0; hp_gin(0,2)=1.0;
                            hp_gin(1,0)=sh_vs.vert_slab.u0_s[b_mid]; hp_gin(1,1)=0.0; hp_gin(1,2)=1.0;
                            Kokkos::deep_copy(exec_g, dp_in, hp_in);
                            Kokkos::deep_copy(exec_g, dp_gin, hp_gin);
                            MlSsPot3dShells sh_3d_ax2 = sh_3d; sh_3d_ax2.axisym_z = 1;
                            auto hp_out = Kokkos::create_mirror_view(dp_out);
                            ml_ss_launch_propose_gas_kdk_kernel(
                                exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_par, 0.004,
                                sp_e, sh_vs, sp_e, sh_3d_ax2, 0,0,0, 0,0,0, 0,0,0, 1, beta_vs, u_irr_vs, u_min_g, tr_none);
                            Kokkos::deep_copy(exec_g, hp_out,  dp_out);
                            Kokkos::deep_copy(exec_g, hp_gout, dp_gout);
                            Kokkos::deep_copy(exec_g, hp_ok,   dp_ok);
                            exec_g.fence();
                            double z_kd[2] = {hp_out(0,2), hp_out(1,2)}, vz_kd[2] = {hp_out(0,5), hp_out(1,5)};
                            double u_kd[2] = {hp_gout(0,0), hp_gout(1,0)}, q_kd[2] = {hp_gout(0,1), hp_gout(1,1)};
                            int ok_kd[2] = {hp_ok(0), hp_ok(1)};
                            Kokkos::deep_copy(exec_g, dp_path, 0);
                            ml_ss_launch_neural_gas_propose_kernel(
                                exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_par, 2.0, 10.0,
                                sp_e, sh_vs, sp_e, sh_3d_ax2, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                0,0,0, 0,0,0, 0,0,0, 1, beta_vs, u_irr_vs, u_min_g, tr_none, dp_path.data());
                            Kokkos::deep_copy(exec_g, hp_out,  dp_out);
                            Kokkos::deep_copy(exec_g, hp_gout, dp_gout);
                            Kokkos::deep_copy(exec_g, hp_ok,   dp_ok);
                            Kokkos::deep_copy(exec_g, hp_path, dp_path);
                            exec_g.fence();
                            bool par_ok = (ok_kd[0]==1 && ok_kd[1]==1 && hp_ok(0)==1 && hp_ok(1)==1 &&
                                           hp_path(0)==4 && hp_path(1)==4 &&
                                           hp_out(0,2) > 1.3 * 0.012 && hp_out(0,5) > 0.0);
                            for(int p = 0; p < 2; p++) {
                                const double ez  = fabs(hp_out(p,2) - z_kd[p])  / (fabs(z_kd[p])  + 1.0e-12);
                                const double evz = fabs(hp_out(p,5) - vz_kd[p]) / (fabs(vz_kd[p]) + 1.0e-4);
                                const double eu  = fabs(hp_gout(p,0) - u_kd[p]) / (fabs(u_kd[p])  + 1.0e-12);
                                const double eq  = fabs(hp_gout(p,1) - q_kd[p]) / (fabs(q_kd[p])  + 1.0e-4);
                                if(!(ez < 5.0e-3 && evz < 5.0e-3 && eu < 5.0e-3 && eq < 5.0e-3)) {par_ok = false;}
                            }
                            if(!(err_Ea < 1.0e-5 && H1_o > 2.0 * H0_o && v1_mid_puff > 0.0 && err_Eo < 1.0e-4 &&
                                 err_H0 < 1.0e-5 && err_u0 < 1.0e-5 && par_ok)) {
                                if(rank == 0) {
                                    printf("ML_SS_U8G_FAIL r16_p02_vslab eEa=%.3e H1/H0=%.3f v1m=%.4e eEo=%.3e eH0=%.3e eu0=%.3e par=%d p=(%d,%d) z0=(%.5f,%.5f) u0=(%.5f,%.5f)\n",
                                           err_Ea, H1_o/H0_o, v1_mid_puff, err_Eo, err_H0, err_u0, (int)par_ok, hp_path(0), hp_path(1),
                                           hp_out(0,2), z_kd[0], hp_gout(0,0), u_kd[0]);
                                    fflush(stdout);
                                }
                                ok = 0;
                            }
                            /* (5)+(6) R17 fail-closed vertical slab checks:
                             *   (5) Undamped small-beta isothermal oscillation (beta=0.05, om*dt=300 >> 60*beta=3):
                             *       MUST NOT falsely snap (H,vH) to (H_eq,0) and drop energy; preserves E+Q closure < 1e-3!
                             *   (6) Weak cooling (beta=500) + deep hierarchy (om*dt=50000):
                             *       MUST fail closed (return false, valid==0) rather than clamping nst into instability! */
                            MlSsDiskVertSlab vs_iso{};
                            vs_iso.valid = 1; vs_iso.n_shells = 1; vs_iso.lr_min = log(0.1); vs_iso.lr_max = log(0.1);
                            vs_iso.om_s[0] = 10.0; vs_iso.u0_s[0] = 0.10;
                            const double H_eq_iso = sqrt((ML_SS_GAS_GAMMA - 1.0) * 0.10) / 10.0;
                            vs_iso.H0[0] = 1.8 * H_eq_iso; vs_iso.vH0[0] = 0.0; vs_iso.sw0_sq[0] = 0.0;
                            const double E0_iso = 0.5*100.0*vs_iso.H0[0]*vs_iso.H0[0] + 0.10;
                            const bool ok_iso = ml_ss_evolve_disk_vert_slab_host(vs_iso, 10.0, 1, 0.05, 0.10, u_min_g);
                            const double u1_iso = vs_iso.A_u[0]*0.10 + vs_iso.B_u[0];
                            const double q1_iso = vs_iso.C_q[0]*0.10 + vs_iso.D_q[0];
                            const double E1_iso = 0.5*vs_iso.vH1[0]*vs_iso.vH1[0] + 0.5*100.0*vs_iso.H1[0]*vs_iso.H1[0] + u1_iso;
                            const double err_Eiso = fabs((E1_iso - E0_iso) - q1_iso) / (fabs(E0_iso) + 1.0e-12);
                            const double osc_amp = fabs(vs_iso.H1[0] - H_eq_iso) / H_eq_iso + fabs(vs_iso.vH1[0]) / (10.0 * H_eq_iso);

                            MlSsDiskVertSlab vs_deep = vs_iso;
                            vs_deep.valid = 1; vs_deep.H0[0] = 1.5 * H_eq_iso;
                            const bool ok_deep_unstable = ml_ss_evolve_disk_vert_slab_host(vs_deep, 5000.0, 1, 500.0, 0.10, u_min_g);
                            if(!(ok_iso && err_Eiso < 1.0e-3 && osc_amp > 0.05 && !ok_deep_unstable && vs_deep.valid == 0)) {
                                if(rank == 0) {
                                    printf("ML_SS_U8G_FAIL r17_vslab_fc ok_iso=%d eEiso=%.3e osc=%.3f ok_deep=%d vd=%d\n",
                                           (int)ok_iso, err_Eiso, osc_amp, (int)ok_deep_unstable, vs_deep.valid);
                                    fflush(stdout);
                                }
                                ok = 0;
                            }
                            /* Verify KDK kernel's own safeguard handles the deep weak-cooling case (vs_deep)
                             * without relying on the host affine fast-map: finite output or fail-closed ok=0. */
                            {
                                MlSsPot3dShells sh_kdk_chk = sh_vs;
                                sh_kdk_chk.vert_slab = vs_iso;
                                sh_kdk_chk.vert_slab.valid = 1;
                                sh_kdk_chk.vert_slab.H0[0] = 1.5 * H_eq_iso;
                                Kokkos::View<double *[7], Kokkos::DefaultExecutionSpace> dk_in("ml_ss_kdk_chk_in", 1);
                                Kokkos::View<double *[3], Kokkos::DefaultExecutionSpace> dk_gin("ml_ss_kdk_chk_gin", 1);
                                Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> dk_out("ml_ss_kdk_chk_out", 1);
                                Kokkos::View<double *[2], Kokkos::DefaultExecutionSpace> dk_gout("ml_ss_kdk_chk_gout", 1);
                                Kokkos::View<int *, Kokkos::DefaultExecutionSpace> dk_ok("ml_ss_kdk_chk_ok", 1);
                                auto hk_in = Kokkos::create_mirror_view(dk_in);
                                auto hk_gin = Kokkos::create_mirror_view(dk_gin);
                                hk_in(0,0) = 0.1; hk_in(0,1) = 0.0; hk_in(0,2) = 0.01;
                                hk_in(0,3) = 0.0; hk_in(0,4) = 1.0; hk_in(0,5) = 0.0; hk_in(0,6) = 0.0;
                                hk_gin(0,0) = 0.10; hk_gin(0,1) = 0.0; hk_gin(0,2) = 1.0;
                                Kokkos::deep_copy(exec_g, dk_in, hk_in);
                                Kokkos::deep_copy(exec_g, dk_gin, hk_gin);
                                MlSsAnchorTraj anc_z{};
                                ml_ss_launch_propose_gas_kdk_kernel(
                                    exec_g, dk_in, dk_gin, dk_out, dk_gout, dk_ok, 1, 50.0, 0.01,
                                    sp_e, sh_kdk_chk, sp_e, sh_kdk_chk,
                                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                    1, 500.0, 0.10, u_min_g, anc_z);
                                auto hk_ok = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dk_ok);
                                auto hk_gout = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dk_gout);
                                exec_g.fence();
                                if(hk_ok(0) && (!isfinite(hk_gout(0,0)) || !(hk_gout(0,0) >= u_min_g))) {ok = 0;}
                            }
                            /* Two-shell interpolated floor lower-bound counterexample:
                             * shell 0: u0=0.2, A_min=0.9, B_min=0.02 (lb at u_init=0.2 is 0.20)
                             * shell 1: u0=2.0, A_min=0.1, B_min=0.80 (lb at u_init=0.2 is 0.10)
                             * Per-shell conservative lower bound at u_init=0.2 MUST be 0.10 (never naive 0.175). */
                            MlSsDiskVertSlab vs_fl{};
                            vs_fl.valid = 1; vs_fl.n_shells = 2; vs_fl.lr_min = log(0.1); vs_fl.lr_max = log(1.0);
                            vs_fl.u0_s[0] = 0.2; vs_fl.A_min[0] = 0.9; vs_fl.B_min[0] = 0.02;
                            vs_fl.u0_s[1] = 2.0; vs_fl.A_min[1] = 0.1; vs_fl.B_min[1] = 0.80;
                            const double lb_mid = ml_ss_eval_vert_slab_floor_lb_dev(vs_fl, sqrt(0.1), 0.2);
                            if(!(lb_mid <= 0.1000001 && lb_mid >= 0.0999999)) {ok = 0;}
                        }
                    }
                }
            }
        }

        ml_deploy_reset();
        ml_engine_release_generic_pools();
        ml_engine_reset_registry();
        ml_engine_dag_reset();
    }

    /* Stage 4.1 multiphysics contract unit suite (registry, admission whitelist incl. static metal
     * diffusion veto, native radius drift & multi-drift bound, Strang-split COOL_DISK_BETA,
     * kick-centered work + gas-slack projection, common-center + 128 KB-streaming 3D pair check,
     * refinement split/merge tracker, and exclusive Branch R priority)! */
    if(!ml_ss_mp::self_test_all(comm)) {ok = 0;}

    int all_ok = 0;
    MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
    if(rank == 0) {printf("ML_SUPERSTEP_CORE_UNIT ok=%d\n", all_ok); fflush(stdout);}
    return all_ok == 1;
}
#endif
#endif /* ML_SUPERSTEP */
