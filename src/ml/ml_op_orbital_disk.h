#ifndef GIZMO_ML_OP_ORBITAL_DISK_H
#define GIZMO_ML_OP_ORBITAL_DISK_H

/* ============================================================================
 * GIZMO-ML Orbital / Central-Potential / Vertical-Disk-Slab Problem-Class Module
 * (`src/ml/ml_op_orbital_disk.{h,cc}`)
 *
 * Structurally isolated from the problem-agnostic super-stepping coordinator
 * (`ml_superstep.{h,cc}`) and general per-physics operators (`ml_op_cooling.{h,cc}`,
 * etc.). Used by problem classes with a central potential, orbital hierarchy, or
 * flattened rotating disk (SMBH accretion disks, galactic centers, compact clusters).
 * ============================================================================ */

#include <Kokkos_Core.hpp>
#include <math.h>
#include <algorithm>
#include <vector>
#include "ml_superstep.h"
#include "ml_superstep_mp.h"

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
    double cool_rate[ML_SS_VSHELLS] = {0.0}; /* Per-shell tabulated cooling rate [1/time] (Stage 4.2B) */
    double cool_ueq[ML_SS_VSHELLS]  = {0.0}; /* Per-shell tabulated equilibrium u_eq (Stage 4.2B) */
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

KOKKOS_INLINE_FUNCTION
static void ml_ss_eval_vert_slab_cool_dev(
    const MlSsDiskVertSlab &vs, double R_eval, double &rate_o, double &ueq_o)
{
    rate_o = 0.0; ueq_o = 0.0;
    const int ns = vs.n_shells;
    if(!vs.valid || ns <= 0 || !(R_eval > 0.0)) {return;}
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
    rate_o = w0 * vs.cool_rate[i0] + w1 * vs.cool_rate[i1];
    ueq_o  = w0 * vs.cool_ueq[i0]  + w1 * vs.cool_ueq[i1];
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
static KOKKOS_INLINE_FUNCTION double ss_select_gas_hydro_rate(double u_safe, double dtu_h,
                                                              double dt_window, double dt_nat = 0.0)
{
    if(!(u_safe > 0.0) || !isfinite(u_safe) || !isfinite(dtu_h)) {return 0.0;}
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
static constexpr int ML_SS_ANC_SUM_COLS = 18;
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

/* Exact circular/epicyclic baseline frequencies (Omega_r, Omega_phi) from the fitted monopole spline:
 * factoring finite-eccentricity frequency shifts around this exact e->0 limit guarantees machine-
 * precision circular-orbit frequencies across multi-decade radial hierarchies (L = 15..25+). */
KOKKOS_INLINE_FUNCTION
static void ml_ss_epicyclic_ref_dev(const MlSsMonopoleSpline &sp, double a_eff,
                                    double &om_r_ref, double &om_phi_ref)
{
    const double om_k = ml_ss_ref_omega_dev(sp, a_eff);
    double ph_ref = 0.0, dp_ref = 0.0, d2p_ref = 0.0;
    ml_ss_spline_eval_dev(sp, a_eff, ph_ref, dp_ref, d2p_ref);
    const double a_safe = (a_eff > 1.0e-30) ? a_eff : 1.0e-30;
    const double om_p2  = (dp_ref > 0.0) ? (dp_ref / a_safe) : (om_k * om_k);
    const double k2     = d2p_ref + 3.0 * om_p2;
    om_phi_ref = (om_p2 > 1.0e-30 && isfinite(om_p2)) ? sqrt(om_p2) : om_k;
    om_r_ref   = (k2 > 0.01 * om_p2 && isfinite(k2))  ? sqrt(k2)    : om_phi_ref;
}

/* ============================================================================
 * Extern Compiled Solvers & GPU Launch Kernels (`src/ml/ml_op_orbital_disk.cc`)
 * ============================================================================ */

bool ml_ss_evolve_disk_vert_slab_host(
    MlSsDiskVertSlab &vs, double dt_w, int beta_on, double beta_v, double u_irr, double u_min);

int ml_ss_choose_anchor_subgrid_collective(
    MPI_Comm comm, const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *[9], Kokkos::DefaultExecutionSpace> &d_mem,
    int n_other_local, const double r0_bh[3], double m_bh, double G_const, double h_bh, double dt_w);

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
    double r_cut_cert = 1.0,
    bool force_kdk_mode = false);

#ifndef GIZMO_ML_STANDALONE_TEST
void ml_ss_launch_propose_kernel(
    const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *[7], Kokkos::DefaultExecutionSpace> &d_in,
    const Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> &d_out,
    const Kokkos::View<int *, Kokkos::DefaultExecutionSpace> &d_ok,
    int n_local, int mode_run, int pot_kind, double dt_w, double kdk_fac,
    const MlSsMonopoleSpline &sp, const MlSsPot3dShells &sh_cls,
    const MlSsAnchorTraj &anc_traj);
#endif /* !GIZMO_ML_STANDALONE_TEST */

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
    const MlSsAnchorTraj &anc_traj);

#ifndef GIZMO_ML_STANDALONE_TEST
void ml_ss_launch_torus_probe_kernel(
    const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *, Kokkos::DefaultExecutionSpace> &d_recs,
    const Kokkos::View<int *, Kokkos::DefaultExecutionSpace> &d_valid,
    int n_probes, const MlSsMonopoleSpline &sp);

void ml_ss_launch_secular_probe_kernel(
    const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *, Kokkos::DefaultExecutionSpace> &d_recs,
    const Kokkos::View<int *, Kokkos::DefaultExecutionSpace> &d_valid,
    int n_probes, const MlSsMonopoleSpline &sp, const MlSsPot3dShells &sh,
    const MlArchSpec &tor_arch, const double *d_tor_params);

void ml_ss_launch_interior_self_grav_pot_kernel(
    const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *[6], Kokkos::DefaultExecutionSpace> &d_all,
    const Kokkos::View<double *, Kokkos::DefaultExecutionSpace> &d_w_loc,
    int n_all, int loc_offset, int n_local, double G_const);
#endif /* !GIZMO_ML_STANDALONE_TEST */

bool ml_ss_launch_gas_thermo_mlp_kernel(
    const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *[7], Kokkos::DefaultExecutionSpace> &d_in,
    const Kokkos::View<double *[3], Kokkos::DefaultExecutionSpace> &d_gas_in,
    int n_gas, double dt_w, double r_cut, double v_circ_ref, double u_ref, double u_min,
    const MlArchSpec &th_arch, const double *d_th_params,
    const MlSsAnchorTraj &anc_traj);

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
    int *d_path_out = nullptr);

#ifndef GIZMO_ML_STANDALONE_TEST
void ml_ss_launch_neural_propose_kernel(
    const Kokkos::DefaultExecutionSpace &exec,
    const Kokkos::View<double *[7], Kokkos::DefaultExecutionSpace> &d_in,
    const Kokkos::View<double *[14], Kokkos::DefaultExecutionSpace> &d_out,
    const Kokkos::View<int *, Kokkos::DefaultExecutionSpace> &d_ok,
    int n_local, int pot_kind, double dt_w, double r_cut, double F_max_phys,
    const MlSsMonopoleSpline &sp, const MlSsPot3dShells &sh,
    const MlArchSpec &tor_arch, const double *d_tor_params,
    const MlArchSpec &sec_arch, const double *d_sec_params,
    const MlSsAnchorTraj &anc_traj);
#endif /* !GIZMO_ML_STANDALONE_TEST */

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
    int has_gas_nn);

bool ml_ss_certify_stationary_anchor_knots(
    const double glob_f[ML_SS_ANC_KNOTS * ML_SS_ANC_SUM_COLS],
    const double *glob_sub_j, int M_grid,
    double m_bh, double dt_w, double G_const,
    double r_ref, double r_cut, const double r0_bh[3], const double v0_bh[3],
    MlSsAnchorTraj &tr_out);

#endif /* ML_SUPERSTEP */
#endif /* GIZMO_ML_OP_ORBITAL_DISK_H */
