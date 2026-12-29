/* ============================================================================
 * GIZMO-ML General Geometry-Agnostic 3D Learned Core-Flow Super-Stepper
 * (`src/ml/ml_op_core_flow.cc`)
 *
 * General geometry-agnostic 3D learned core-flow super-stepper:
 *  - Dynamic complete-radius spatial hash neighbor query (`span = ceil(2.2*h_i/w)`
 *    + exact Euclidean ball filter `r_ij < 2.2*h_i`) guaranteeing machine-precision
 *    SO(3) rotation equivariance even with unequal smoothing lengths.
 *  - Explicit Rank-0 (rest fixed point), Rank-1 (axial/radial collapse or blast),
 *    and Rank-2 (full 3D right-handed triad) SO(3)-equivariant intrinsic frame.
 *  - Exact SSOT thermal baseline split (zero cooling double-counting).
 *  - Online self-supervised calibration using exact elapsed `dt_cal_actual` and
 *    `cal_epoch` aux binding via asynchronous Engine 1 DAG submission.
 *  - GPU-batched Mode 1 (Neural), Mode 2 (Classical local self-gravity + pressure
 *    KDK sub-stepper), and Mode 3 (Classical zero-residual O(1) predictor).
 * ============================================================================ */

#include <Kokkos_Core.hpp>
#include <mpi.h>

#ifndef GIZMO_ML_STANDALONE_TEST
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../mesh/kernel.h"
#if defined(COOLING) && !defined(RADTRANSFER)
#include "../cooling/cooling.h"
#endif
#if !defined(HYDRO_SPH) && !defined(MAGNETIC) && !defined(GENERAL_RELATIVITY) && \
    (!defined(EOS_GENERAL) || (defined(COOL_MOLECFRAC_NONEQM) && !defined(EOS_ELASTIC) && !defined(EOS_TILLOTSON) && !defined(EOS_HELMHOLTZ) && !defined(EOS_ANEOS)))
#include "../hydro/hydro_structs.h"
#include "../hydro/reconstruct_face_states.h"
#include "../hydro/reimann.h"
#include "../hydro/hydro_riemann_policy.h"
#if (defined(HYDRO_MESHLESS_FINITE_MASS) || defined(HYDRO_MESHLESS_FINITE_VOLUME)) && \
    !defined(KERNEL_CRK_FACES) && !defined(EOS_ELASTIC) && !defined(HYDRO_REGULAR_GRID)
#include "../hydro/compute_finitevol_faces_functions.h"
#define ML_CF_USE_NATIVE_FACES 1
#endif
#define ML_CF_USE_NATIVE_RIEMANN 1
#endif
#endif

#ifdef ML_NEURAL_POTENTIAL

#include "ml_op_core_flow.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

namespace ml_cf_detail {
struct MlCfPairWorkAcc {
    double dphi;
    double ag_int[3];
    KOKKOS_INLINE_FUNCTION MlCfPairWorkAcc& operator+=(const MlCfPairWorkAcc &o) {
        dphi      += o.dphi;
        ag_int[0] += o.ag_int[0]; ag_int[1] += o.ag_int[1]; ag_int[2] += o.ag_int[2];
        return *this;
    }
};
struct MlCfKdkPairAcc {
    double ag[3];
    double ap[3];
    double du;
    double drho;
    double fail;
    KOKKOS_INLINE_FUNCTION MlCfKdkPairAcc& operator+=(const MlCfKdkPairAcc &o) {
        ag[0] += o.ag[0]; ag[1] += o.ag[1]; ag[2] += o.ag[2];
        ap[0] += o.ap[0]; ap[1] += o.ap[1]; ap[2] += o.ap[2];
        du    += o.du;
        drho  += o.drho;
        fail  += o.fail;
        return *this;
    }
};
struct MlCfMfmBAcc {
    double E[6];
    double fw[3];
    double ngb_w;
    double ngb_rdw;
    KOKKOS_INLINE_FUNCTION MlCfMfmBAcc& operator+=(const MlCfMfmBAcc &o) {
        for(int k = 0; k < 6; k++) {E[k] += o.E[k];}
        for(int k = 0; k < 3; k++) {fw[k] += o.fw[k];}
        ngb_w   += o.ngb_w;
        ngb_rdw += o.ngb_rdw;
        return *this;
    }
};
struct MlCfWorkTorqueAcc {
    double w;
    double dL[3];
    KOKKOS_INLINE_FUNCTION MlCfWorkTorqueAcc& operator+=(const MlCfWorkTorqueAcc &o) {
        w     += o.w;
        dL[0] += o.dL[0]; dL[1] += o.dL[1]; dL[2] += o.dL[2];
        return *this;
    }
};
struct MlCfMfmGradAcc {
    double m[15];   /* sum_j (q_j - q_i) * dx_h * W_ij for q in {rho, P, vx, vy, vz} */
    double qmin[5];
    double qmax[5];
    KOKKOS_INLINE_FUNCTION MlCfMfmGradAcc& operator+=(const MlCfMfmGradAcc &o) {
        for(int k = 0; k < 15; k++) {m[k] += o.m[k];}
        for(int c = 0; c < 5; c++) {
            if(o.qmin[c] < qmin[c]) {qmin[c] = o.qmin[c];}
            if(o.qmax[c] > qmax[c]) {qmax[c] = o.qmax[c];}
        }
        return *this;
    }
};
struct MlCfMfmLimAcc {
    double alpha[5];
    KOKKOS_INLINE_FUNCTION MlCfMfmLimAcc& operator+=(const MlCfMfmLimAcc &o) {
        for(int c = 0; c < 5; c++) {
            if(o.alpha[c] < alpha[c]) {alpha[c] = o.alpha[c];}
        }
        return *this;
    }
};
struct MlCfNgbAcc {
    double wsum;
    double dx_s[3];
    double dv_s[3];
    double dv2_s;
    double div_num;
    double div_den;
    double rho_s;
    double u_s;
    double w_gas;
    int    cnt;
    KOKKOS_INLINE_FUNCTION MlCfNgbAcc& operator+=(const MlCfNgbAcc &o) {
        wsum    += o.wsum;
        dx_s[0] += o.dx_s[0]; dx_s[1] += o.dx_s[1]; dx_s[2] += o.dx_s[2];
        dv_s[0] += o.dv_s[0]; dv_s[1] += o.dv_s[1]; dv_s[2] += o.dv_s[2];
        dv2_s   += o.dv2_s;
        div_num += o.div_num;
        div_den += o.div_den;
        rho_s   += o.rho_s;
        u_s     += o.u_s;
        w_gas   += o.w_gas;
        cnt     += o.cnt;
        return *this;
    }
};
} /* namespace ml_cf_detail */

namespace Kokkos {
template <>
struct reduction_identity<ml_cf_detail::MlCfNgbAcc> {
    KOKKOS_FORCEINLINE_FUNCTION static ml_cf_detail::MlCfNgbAcc sum() {
        return {0.0, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0};
    }
};
template <>
struct reduction_identity<ml_cf_detail::MlCfPairWorkAcc> {
    KOKKOS_FORCEINLINE_FUNCTION static ml_cf_detail::MlCfPairWorkAcc sum() {
        return {0.0, {0.0, 0.0, 0.0}};
    }
};
template <>
struct reduction_identity<ml_cf_detail::MlCfKdkPairAcc> {
    KOKKOS_FORCEINLINE_FUNCTION static ml_cf_detail::MlCfKdkPairAcc sum() {
        return {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 0.0, 0.0, 0.0};
    }
};
template <>
struct reduction_identity<ml_cf_detail::MlCfMfmBAcc> {
    KOKKOS_FORCEINLINE_FUNCTION static ml_cf_detail::MlCfMfmBAcc sum() {
        return {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 0.0, 0.0};
    }
};
template <>
struct reduction_identity<ml_cf_detail::MlCfWorkTorqueAcc> {
    KOKKOS_FORCEINLINE_FUNCTION static ml_cf_detail::MlCfWorkTorqueAcc sum() {
        return {0.0, {0.0, 0.0, 0.0}};
    }
};
template <>
struct reduction_identity<ml_cf_detail::MlCfMfmGradAcc> {
    KOKKOS_FORCEINLINE_FUNCTION static ml_cf_detail::MlCfMfmGradAcc sum() {
        ml_cf_detail::MlCfMfmGradAcc z{};
        for(int k = 0; k < 15; k++) {z.m[k] = 0.0;}
        for(int c = 0; c < 5; c++) {z.qmin[c] = 1.0e300; z.qmax[c] = -1.0e300;}
        return z;
    }
};
template <>
struct reduction_identity<ml_cf_detail::MlCfMfmLimAcc> {
    KOKKOS_FORCEINLINE_FUNCTION static ml_cf_detail::MlCfMfmLimAcc sum() {
        return {{1.0, 1.0, 1.0, 1.0, 1.0}};
    }
};
} /* namespace Kokkos */

namespace {

using MlCfExecSpace = Kokkos::DefaultExecutionSpace;
using MlCfMemSpace  = MlCfExecSpace::memory_space;

static inline MlCfExecSpace cf_fg_exec() {return MlCfExecSpace{};}

constexpr int    ML_CF_MAX_GRID_AXIS = 16;
constexpr int    ML_CF_MAX_CELLS     = ML_CF_MAX_GRID_AXIS * ML_CF_MAX_GRID_AXIS * ML_CF_MAX_GRID_AXIS; /* 4096 */
constexpr int    ML_CF_MAX_TEACH     = 512;
constexpr double ML_CF_NGB_RAD_FAC   = 2.2;

#if defined(__GNUC__) || defined(__clang__)
#define ML_CF_NOINLINE __attribute__((noinline))
#else
#define ML_CF_NOINLINE
#endif

KOKKOS_INLINE_FUNCTION double ml_cf_fmax(double a, double b) {return (a > b) ? a : b;}
KOKKOS_INLINE_FUNCTION double ml_cf_clamp(double x, double lo, double hi)
{
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

KOKKOS_INLINE_FUNCTION void ml_cf_wrap_delta(double &dx, double &dy, double &dz,
                                             double bx, double by, double bz)
{
    if(bx > 0.0) {if(dx > 0.5 * bx) dx -= bx; else if(dx < -0.5 * bx) dx += bx;}
    if(by > 0.0) {if(dy > 0.5 * by) dy -= by; else if(dy < -0.5 * by) dy += by;}
    if(bz > 0.0) {if(dz > 0.5 * bz) dz -= bz; else if(dz < -0.5 * bz) dz += bz;}
}

/* Native GIZMO single-softening gravitational kernel_gravity(u, h_inv, h3_inv, -1/+1)
 * matching gravtree_force_kernel.h bit-for-bit (so d(wp)/dr == r * fac identically). */
KOKKOS_INLINE_FUNCTION void ml_cf_kernel_grav_1_dev(double r, double r2, double h_grav,
                                                    double &wp_out, double &fac_out)
{
    if(r >= h_grav) {
        if(!(r2 > 1.0e-60)) {wp_out = 0.0; fac_out = 0.0; return;}
        wp_out  = -1.0 / r;
        fac_out =  1.0 / (r2 * r);
    } else {
        if(!(h_grav > 1.0e-30)) {wp_out = 0.0; fac_out = 0.0; return;}
        const double h_inv  = 1.0 / h_grav;
        const double h3_inv = h_inv * h_inv * h_inv;
        const double u      = r * h_inv;
#ifndef GIZMO_ML_STANDALONE_TEST
        wp_out  = kernel_gravity(u, h_inv, h3_inv, -1);
        fac_out = kernel_gravity(u, h_inv, h3_inv,  1);
#else
        if(u < 0.5) {
            wp_out  = (-2.8 + u * u * (5.333333333333333 + u * u * (6.4 * u - 9.6))) * h_inv;
            fac_out = (10.666666666666666 + u * u * (32.0 * u - 38.4)) * h3_inv;
        } else if(u < 1.0) {
            wp_out  = (-3.2 + 0.06666666666666667 / u + u * u * (10.666666666666667 + u * (-16.0 + u * (9.6 - 2.1333333333333333 * u)))) * h_inv;
            fac_out = (21.333333333333333 - 48.0 * u + 38.4 * u * u - 10.666666666666666 * u * u * u
                       - 0.06666666666666667 / (u * u * u)) * h3_inv;
        } else {
            wp_out  = -1.0 / r;
            fac_out =  1.0 / (r2 * r);
        }
#endif
    }
}

/* Native GIZMO cubic-spline / configured kernel W(r, h_own) matching kernel_main(mode=-1). */
KOKKOS_INLINE_FUNCTION double ml_cf_kernel_W_dev(double r, double h_own)
{
    if(!(r >= 0.0) || !(h_own > 1.0e-30) || r >= h_own) {return 0.0;}
    const double h_inv  = 1.0 / h_own;
    const double h3_inv = h_inv * h_inv * h_inv;
    const double u      = r * h_inv;
#ifndef GIZMO_ML_STANDALONE_TEST
    double wp = 0.0, dWdr = 0.0;
    kernel_main(u, h3_inv, h3_inv * h_inv, &wp, &dWdr, -1);
    return wp;
#else
    const double coeff = 2.5464790894703255 * h3_inv; /* 8/pi * h^-3 */
    if(u < 0.5) {return coeff * (1.0 + 6.0 * (u - 1.0) * u * u);}
    const double t = 1.0 - u;
    return coeff * (2.0 * t * t * t);
#endif
}

/* Native GIZMO dW/dr / r for AGS zeta pair force correction matching grav_ags_zeta_pair_corr() bit-for-bit. */
KOKKOS_INLINE_FUNCTION double ml_cf_kernel_dWdr_over_r_dev(double r, double h_own)
{
    if(!(r > 0.0) || !(h_own > 1.0e-30) || r >= h_own) {return 0.0;}
    const double h_inv  = 1.0 / h_own;
    const double h3_inv = h_inv * h_inv * h_inv;
    const double u      = r * h_inv;
#ifndef GIZMO_ML_STANDALONE_TEST
    double wp = 0.0, dWdr = 0.0;
    kernel_main(u, h3_inv, h3_inv * h_inv, &wp, &dWdr, 1);
    return dWdr / r;
#else
    /* 3D cubic spline derivative dW/dr / r (NORM = 8/pi) matching GIZMO kernel_main(mode=1) */
    const double coeff = 2.5464790894703255 * h3_inv * h_inv; /* 8/pi * h^-4 */
    double dWdu = 0.0;
    if(u < 0.5) {dWdu = 6.0 * u * (3.0 * u - 2.0);}
    else if(u < 1.0) {const double t = 1.0 - u; dWdu = -6.0 * t * t;}
    return (coeff * dWdu) / r;
#endif
}

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
/* Fixed/max-softening wrapper for self-test host references. */
KOKKOS_INLINE_FUNCTION void ml_cf_native_grav_pair_dev(double r2, double hi_grav, double hj_grav,
                                                       double &wp_out, double &fac_out)
{
    const double r = (r2 > 0.0) ? sqrt(r2) : 0.0;
    const double h_grav = (hi_grav > hj_grav) ? hi_grav : hj_grav;
    ml_cf_kernel_grav_1_dev(r, r2, h_grav, wp_out, fac_out);
}
#endif

/* Full native GIZMO gravitational pair law matching gravtree_force_kernel.h:grav_force_pair()
 * bit-for-bit, including ADAPTIVE_GRAVSOFT_SYMMETRIZE_FORCE_BY_AVERAGING and grav_ags_zeta_pair_corr().
 * Outputs: wp_out (pair potential per unit G*m_i*m_j) and fac_accel_out (so a_i += G * fac_accel_out * dr). */
KOKKOS_INLINE_FUNCTION void ml_cf_native_grav_pair_ags_dev(double r2, double hi_grav, double hj_grav,
                                                           double mi_mass, double mj_mass,
                                                           double zi, double zj,
                                                           int sym_avg, int include_zeta,
                                                           double &wp_out, double &fac_accel_out)
{
    const double r = (r2 > 0.0) ? sqrt(r2) : 0.0;
    if(r >= hi_grav && r >= hj_grav) {
        /* Singular unsoftened Newtonian branch: guard r -> 0 while preserving finite softened
         * potential (-2.8/h) for distinct coincident softened particles below! */
        if(!(r2 > 1.0e-60)) {wp_out = 0.0; fac_accel_out = 0.0; return;}
        wp_out        = -1.0 / r;
        fac_accel_out =  mj_mass / (r2 * r);
        return;
    }
    if(sym_avg) {
        double wp_i = 0.0, fac_i = 0.0, wp_j = 0.0, fac_j = 0.0;
        ml_cf_kernel_grav_1_dev(r, r2, hi_grav, wp_i, fac_i);
        ml_cf_kernel_grav_1_dev(r, r2, hj_grav, wp_j, fac_j);
        wp_out        = 0.5 * (wp_i + wp_j);
        fac_accel_out = (r2 > 1.0e-60) ? (mj_mass * 0.5 * (fac_i + fac_j)) : 0.0;
    } else {
        double wp_m = 0.0, fac_m = 0.0;
        const double hm = (hi_grav > hj_grav) ? hi_grav : hj_grav;
        ml_cf_kernel_grav_1_dev(r, r2, hm, wp_m, fac_m);
        wp_out        = wp_m;
        fac_accel_out = (r2 > 1.0e-60) ? (mj_mass * fac_m) : 0.0;
    }
    if(include_zeta && r2 > 1.0e-60 && mi_mass > 0.0 && mj_mass > 0.0) {
        double fac_corr = 0.0;
        if(zi != 0.0 && r < hi_grav) {fac_corr += -(zi / mi_mass) * ml_cf_kernel_dWdr_over_r_dev(r, hi_grav);}
        if(zj != 0.0 && r < hj_grav) {fac_corr += -(zj / mi_mass) * ml_cf_kernel_dWdr_over_r_dev(r, hj_grav);}
        if(isfinite(fac_corr)) {fac_accel_out += fac_corr;}
    }
}

/* Exact Hopkins (2015) MFM Riemann pair flux across antisymmetric face area A_ij (pointing
 * from i -> j, A_ji = -A_ij) using piecewise-linear slope-limited face-reconstructed states
 * in the moving face frame v_f = 0.5*(v_i+v_j). In full GIZMO builds, dispatches directly
 * through native src/hydro/reimann.h Riemann_solver<false>() (supporting HYDRO_REPLACE_RIEMANN_KT,
 * HLLC, KT fallback, exact Riemann fallback, 1st-order cell-centered retry, zero-velocity
 * retry, and a symmetric pair-once MFM entropic face switch using cnum_i^2 + cnum_j^2,
 * closely mirroring hydro_core_meshless_functions.h:922-1180). Geometric cell-volume density evolution uses the moving MFM face speed
 * v_f = 0.5*(v_i+v_j) directly (never Fluxes.p/P_M, so KT enthalpy diffusion cannot induce
 * spurious density drift at stationary contacts!). Returns false if all Riemann attempts still
 * fail to yield positive finite pressure so the caller rejects the entire proposal collectively. */
KOKKOS_INLINE_FUNCTION bool ml_cf_mfm_hllc_pair_dev(double Ax, double Ay, double Az,
                                                    double dv_cell_x, double dv_cell_y, double dv_cell_z,
                                                    double vL_rel_x, double vL_rel_y, double vL_rel_z,
                                                    double vR_rel_x, double vR_rel_y, double vR_rel_z,
                                                    double mi_mass, double ri_cell, double rj_cell,
                                                    double Pi_cell, double Pj_cell,
                                                    double ui_cell, double uj_cell,
                                                    double csi_cell, double csj_cell,
                                                    double ri_f, double rj_f,
                                                    double Pi_f, double Pj_f,
                                                    double ui_f, double uj_f,
                                                    double csi_f, double csj_f,
                                                    double vdotr2_phys, double dwkV2_i, double dwkV2_j,
                                                    double cnum_i, double cnum_j, double leak_vs_tol,
                                                    double vi_corr, double vj_corr,
                                                    double &ax_out, double &ay_out, double &az_out,
                                                    double &du_out, double &dlnr_out)
{
    ax_out = 0.0; ay_out = 0.0; az_out = 0.0; du_out = 0.0; dlnr_out = 0.0;
    const double A2 = Ax * Ax + Ay * Ay + Az * Az;
    if(!(A2 > 1.0e-60)) {return true;}
    if(!(mi_mass > 1.0e-30)) {return false;}
    const double A_mag = sqrt(A2);
    const double invA  = 1.0 / A_mag;
    const double nx = Ax * invA, ny = Ay * invA, nz = Az * invA;
    const double dv_n_cell = dv_cell_x * nx + dv_cell_y * ny + dv_cell_z * nz;
    const double vL_cell   = -0.5 * dv_n_cell;

#ifdef ML_CF_USE_NATIVE_RIEMANN
#ifndef EOS_GENERAL
    (void)ui_cell; (void)uj_cell; (void)ui_f; (void)uj_f; (void)csi_f; (void)csj_f;
#endif
    volatile int use_1st_order = (leak_vs_tol > 1.0) ? 1 : 0;
#if defined(GALSF) || defined(COOLING)
    if(fabs(vdotr2_phys) * UNIT_VEL_IN_KMS > 1000.0) {use_1st_order = 1;}
#endif
#if defined(HYDRO_FACE_VOLUME_RECONSTRUCTION_CORRECTION)
    if(vi_corr * vj_corr < 0.999) {use_1st_order = 1;}
    const double ri_c_eff = ri_cell * vi_corr, Pi_c_eff = Pi_cell * vi_corr;
    const double rj_c_eff = rj_cell * vj_corr, Pj_c_eff = Pj_cell * vj_corr;
#else
    (void)vi_corr; (void)vj_corr;
    const double ri_c_eff = ri_cell, Pi_c_eff = Pi_cell;
    const double rj_c_eff = rj_cell, Pj_c_eff = Pj_cell;
#endif
    /* Exact native approach speed (hydro_core_meshless_functions.h:536-540):
     * max of radial vdotr2_phys and face-normal dv_n_cell approach speeds! */
    double v2_app = 0.0;
    if(vdotr2_phys < 0.0) {v2_app = vdotr2_phys * vdotr2_phys;}
    if(dv_n_cell   < 0.0) {const double vf2 = dv_n_cell * dv_n_cell; if(vf2 > v2_app) {v2_app = vf2;}}
    /* Shared native press_tot_limiter & 3-stage Riemann retry policy (src/hydro/hydro_riemann_policy.h) */
    const double press_tot_limiter = hydro_mfm_compute_press_tot_limiter(
        Pi_cell, Pj_cell, ri_cell, rj_cell, v2_app, 0.0, 0.0, 1.0, (use_1st_order != 0) ? 0 : 1);
    const Vec3<double> n_unit{nx, ny, nz};
    struct Input_vec_Riemann rv{};
    struct Riemann_outputs ro{};
    if(use_1st_order != 0) {
        rv.L.rho = ri_c_eff; rv.L.p = Pi_c_eff; rv.L.v = Vec3<double>{-0.5*dv_cell_x, -0.5*dv_cell_y, -0.5*dv_cell_z};
        rv.R.rho = rj_c_eff; rv.R.p = Pj_c_eff; rv.R.v = Vec3<double>{ 0.5*dv_cell_x,  0.5*dv_cell_y,  0.5*dv_cell_z};
#ifdef EOS_GENERAL
        rv.L.u = ui_cell; rv.L.cs = csi_cell;
        rv.R.u = uj_cell; rv.R.cs = csj_cell;
#endif
    } else {
        /* Caller already reconstructed (ri_f, rj_f, Pi_f, Pj_f, vL_rel, vR_rel) via native
         * reconstruct_face_states() on volume-corrected states when applicable! */
        rv.L.rho = ri_f; rv.L.p = Pi_f; rv.L.v = Vec3<double>{vL_rel_x, vL_rel_y, vL_rel_z};
        rv.R.rho = rj_f; rv.R.p = Pj_f; rv.R.v = Vec3<double>{vR_rel_x, vR_rel_y, vR_rel_z};
#ifdef EOS_GENERAL
        rv.L.u = ui_f; rv.L.cs = csi_f;
        rv.R.u = uj_f; rv.R.cs = csj_f;
#endif
    }
    const bool riemann_pos = hydro_mfm_riemann_solve_with_retries(
        rv, &ro, press_tot_limiter,
        [&](struct Input_vec_Riemann &v_in, struct Riemann_outputs *o_out, double ptl) {
            *o_out = {};
            Riemann_solver<false>(v_in, o_out, n_unit, ptl);
        },
        [&](struct Input_vec_Riemann &v_in) {
            v_in = {};
            v_in.L.rho = ri_cell; v_in.L.p = Pi_cell; v_in.L.v = Vec3<double>{-0.5*dv_cell_x, -0.5*dv_cell_y, -0.5*dv_cell_z};
            v_in.R.rho = rj_cell; v_in.R.p = Pj_cell; v_in.R.v = Vec3<double>{ 0.5*dv_cell_x,  0.5*dv_cell_y,  0.5*dv_cell_z};
#ifdef EOS_GENERAL
            v_in.L.u = ui_cell; v_in.L.cs = csi_cell;
            v_in.R.u = uj_cell; v_in.R.cs = csj_cell;
#endif
        },
        [&](struct Input_vec_Riemann &v_in) {
            v_in = {};
            v_in.L.rho = ri_cell; v_in.L.p = Pi_cell; v_in.L.v = Vec3<double>{0.0, 0.0, 0.0};
            v_in.R.rho = rj_cell; v_in.R.p = Pj_cell; v_in.R.v = Vec3<double>{0.0, 0.0, 0.0};
#ifdef EOS_GENERAL
            v_in.L.u = ui_cell; v_in.L.cs = csi_cell;
            v_in.R.u = uj_cell; v_in.R.cs = csj_cell;
#endif
        });
    if(!riemann_pos || !(ro.P_M > 0.0) || !isfinite(ro.P_M) || !isfinite(ro.Fluxes.p) ||
       !isfinite(ro.Fluxes.v[0]) || !isfinite(ro.Fluxes.v[1]) || !isfinite(ro.Fluxes.v[2])) {
        return false;
    }
    const double inv_m = 1.0 / mi_mass;
    const double fx = (double)ro.Fluxes.v[0], fy = (double)ro.Fluxes.v[1], fz = (double)ro.Fluxes.v[2];
    const double fp = (double)ro.Fluxes.p;
    ax_out = -(A_mag * inv_m) * fx;
    ay_out = -(A_mag * inv_m) * fy;
    az_out = -(A_mag * inv_m) * fz;
    /* Exact pairwise-conserving thermal work: m_i du_i/dt = -(Fluxes.p + Fluxes.v . (v_f - v_i)) * A_mag */
    du_out = -(A_mag * inv_m) * (fp + 0.5 * (fx * dv_cell_x + fy * dv_cell_y + fz * dv_cell_z));

#if defined(HYDRO_MESHLESS_FINITE_MASS) && !defined(HYDRO_DISABLE_ENTROPIC_FACE_SWITCH) && \
    (SLOPE_LIMITER_TOLERANCE < 2) && !defined(GENERAL_RELATIVITY)
    /* Shared native MFM entropic face switch via src/hydro/hydro_riemann_policy.h!
     * Strictly symmetric trigger & strictly antisymmetric energy shift (dK + dU == 0 to machine precision). */
    {
        double eps_big = 0.5, eps_small = 1.0e-3;
        hydro_mfm_entropic_eps_bounds(eps_big, eps_small);
        const double cmin_cell = (csi_cell < csj_cell) ? csi_cell : csj_cell;
        const double SM_over_ceff = (cmin_cell > 1.0e-30) ? (fabs((double)ro.S_M) / cmin_cell) : 1.0e30;
        if((SM_over_ceff < eps_big) || (leak_vs_tol > 1.0)) {
            const double facenorm_pm = (double)ro.P_M * A_mag;
            const double PdV_fac     = (double)ro.P_M * vdotr2_phys;
            const double PdV_i       = dwkV2_i * PdV_fac;
            const double PdV_j       = dwkV2_j * PdV_fac;
            const double du_old_rel  = -facenorm_pm * (double)ro.S_M; /* n_native = -n_cf => S_M_nat = -ro.S_M */
            const double du_new_rel  = 0.5 * (PdV_i - PdV_j);
            const double cnum_danger = (double)CONDITION_NUMBER_DANGER;
            const double cnum2_pair  = cnum_i * cnum_i + cnum_j * cnum_j;
            const double cnum_crit2  = cnum_danger * cnum_danger;
            const double th_i        = Pi_cell / ml_cf_fmax(1.0e-30, ri_cell);
            const double th_j        = Pj_cell / ml_cf_fmax(1.0e-30, rj_cell);
            const int use_ent = hydro_mfm_entropic_face_switch_decide(
                SM_over_ceff, eps_small, cnum2_pair, cnum_crit2, th_i, th_j,
                du_old_rel, du_new_rel, facenorm_pm, 0.5 * dv_n_cell, -0.5 * dv_n_cell, 1);
            if(use_ent) {
                du_out += (du_new_rel - du_old_rel) * inv_m;
            }
        }
    }
#else
    (void)csi_cell; (void)csj_cell; (void)vdotr2_phys; (void)dwkV2_i; (void)dwkV2_j;
    (void)cnum_i; (void)cnum_j; (void)leak_vs_tol;
#endif
    /* Exact Lagrangian MFM geometric volume evolution from moving mesh face velocity v_f = 0.5*(v_i+v_j):
     * dV_i/dt = sum_j (v_f - v_i).A_ij => d(ln rho_i)/dt = -(1/V_i) dV_i/dt = (ri_cell/m_i) * vL_cell * A_mag.
     * Strictly decoupled from Riemann energy flux so KT enthalpy diffusion causes ZERO spurious density drift! */
    dlnr_out = (ri_cell * inv_m) * vL_cell * A_mag;
    return true;
#else
    (void)rj_cell; (void)Pi_cell; (void)Pj_cell; (void)ui_cell; (void)uj_cell; (void)ui_f; (void)uj_f;
    (void)csi_cell; (void)csj_cell;
    (void)vdotr2_phys; (void)dwkV2_i; (void)dwkV2_j; (void)cnum_i; (void)cnum_j; (void)leak_vs_tol;
    (void)vi_corr; (void)vj_corr;
    /* Standalone/non-gas fallback: exact HLLC Riemann solver */
    const double vL = vL_rel_x * nx + vL_rel_y * ny + vL_rel_z * nz;
    const double vR = vR_rel_x * nx + vR_rel_y * ny + vR_rel_z * nz;
    const double SL = (vL - csi_f < vR - csj_f) ? (vL - csi_f) : (vR - csj_f);
    const double SR = (vL + csi_f > vR + csj_f) ? (vL + csi_f) : (vR + csj_f);
    const double denom = ri_f * (SL - vL) - rj_f * (SR - vR);
    double S_star = 0.0, P_star = 0.5 * (Pi_f + Pj_f);
    if(fabs(denom) > 1.0e-30) {
        S_star = (Pj_f - Pi_f + ri_f * vL * (SL - vL) - rj_f * vR * (SR - vR)) / denom;
        const double PL_s = Pi_f + ri_f * (SL - vL) * (S_star - vL);
        const double PR_s = Pj_f + rj_f * (SR - vR) * (S_star - vR);
        P_star = 0.5 * (PL_s + PR_s);
    }
    if(!(P_star > 0.0) || !isfinite(P_star) || !isfinite(S_star)) {return false;}
    const double inv_m = 1.0 / mi_mass;
    const double ffac  = -P_star * inv_m;
    ax_out   = ffac * Ax;
    ay_out   = ffac * Ay;
    az_out   = ffac * Az;
    du_out   = (P_star * inv_m) * (vL_cell - S_star) * A_mag;
    dlnr_out = (ri_cell * inv_m) * vL_cell * A_mag;
    return true;
#endif
}

/* Invert symmetric 3x3 MFM matrix E = [e00,e01,e02,e11,e12,e22] using native GIZMO diagonal
 * conditioning (matching density_loop.h:138-156) up to 10*CONDITION_NUMBER_DANGER!
 * Returns 1 if well-conditioned (cond_out = cond < 100 for 2nd-order gradients), 0 otherwise
 * (sets cond_out = 1e9 on complete conditioning failure so compute_finitevol_faces ALWAYS triggers
 * its RSPH kernel-gradient fallback with cond^2 = 1e18 >> 1e12 + cnumcrit2!). */
KOKKOS_INLINE_FUNCTION int ml_cf_invert_sym3x3_dev(const double E[6], double B_out[6], double &cond_out)
{
    for(int q = 0; q < 6; q++) {B_out[q] = 0.0;}
    cond_out = 1.0e9;
    double e00 = E[0], e01 = E[1], e02 = E[2], e11 = E[3], e12 = E[4], e22 = E[5];
    const double tr = e00 + e11 + e22;
    if(!(tr > 1.0e-30) || !isfinite(tr)) {return 0;}
#if defined(CONDITION_NUMBER_DANGER)
    const double cond_thresh = 10.0 * (double)(CONDITION_NUMBER_DANGER);
#else
    const double cond_thresh = 1000.0;
#endif
    double cond_add = 1.05 * (tr / 3.0) / cond_thresh;
    for(int iter = 0; iter < 200; iter++) {
        const double c00 = e11 * e22 - e12 * e12;
        const double c01 = e02 * e12 - e01 * e22;
        const double c02 = e01 * e12 - e02 * e11;
        const double c11 = e00 * e22 - e02 * e02;
        const double c12 = e01 * e02 - e00 * e12;
        const double c22 = e00 * e11 - e01 * e01;
        const double det = e00 * c00 + e01 * c01 + e02 * c02;
        const double tr_cur = (e00 + e11 + e22) / 3.0;
        if(det > 1.0e-18 * tr_cur * tr_cur * tr_cur && isfinite(det)) {
            const double inv_det = 1.0 / det;
            const double b00 = c00 * inv_det, b01 = c01 * inv_det, b02 = c02 * inv_det;
            const double b11 = c11 * inv_det, b12 = c12 * inv_det, b22 = c22 * inv_det;
            const double ef2 = e00*e00 + e11*e11 + e22*e22 + 2.0*(e01*e01 + e02*e02 + e12*e12);
            const double bf2 = b00*b00 + b11*b11 + b22*b22 + 2.0*(b01*b01 + b02*b02 + b12*b12);
            const double cond = sqrt(ef2 * bf2) / 3.0;
            if(cond > 0.0 && cond < cond_thresh && isfinite(cond)) {
                B_out[0] = b00; B_out[1] = b01; B_out[2] = b02;
                B_out[3] = b11; B_out[4] = b12; B_out[5] = b22;
                cond_out = cond;
                return (cond < 100.0) ? 1 : 0;
            }
        }
        if(!(cond_add > 0.0) || !isfinite(cond_add)) {break;}
        e00 += cond_add; e11 += cond_add; e22 += cond_add;
        cond_add *= 1.2;
    }
    return 0;
}

/* Pack/unpack cal_epoch + normalization scales into MlDagRequest::aux[0..31] */
struct MlCfNormAux {
    uint64_t cal_epoch = 0ULL;
    double   in_mid[10]  = {0.0};
    double   in_half[10] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    double   y_scale[6]  = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    int      n_in        = 0;
    int      n_out       = 0;
};

static inline void ml_cf_pack_aux(const MlCfNormAux &na, double aux[ML_CF_AUX_COUNT])
{
    for(int k = 0; k < ML_CF_AUX_COUNT; k++) {aux[k] = 0.0;}
    aux[0] = (double)(na.cal_epoch & 0xFFFFFFFFULL);
    aux[1] = (double)(na.cal_epoch >> 32);
    aux[2] = 1.0; /* valid marker */
    aux[3] = (double)na.n_in;
    aux[4] = (double)na.n_out;
    for(int i = 0; i < na.n_in && i < 10; i++) {
        aux[5 + i]      = na.in_mid[i];
        aux[15 + i]     = na.in_half[i];
    }
    for(int o = 0; o < na.n_out && o < 6; o++) {
        aux[25 + o]     = na.y_scale[o];
    }
}

static inline bool ml_cf_unpack_aux(const double *aux, uint32_t n_aux, int expect_in, int expect_out, MlCfNormAux &na)
{
    if(!aux || n_aux < 32u || !(aux[2] > 0.5)) {return false;}
    if((int)std::floor(aux[3] + 0.5) != expect_in || (int)std::floor(aux[4] + 0.5) != expect_out) {return false;}
    const double lo_r = std::floor(aux[0] + 0.5);
    const double hi_r = std::floor(aux[1] + 0.5);
    if(!std::isfinite(lo_r) || !std::isfinite(hi_r) || lo_r < 0.0 || hi_r < 0.0) {return false;}
    na.cal_epoch = ((uint64_t)((uint32_t)hi_r) << 32) | (uint64_t)((uint32_t)lo_r);
    na.n_in      = expect_in;
    na.n_out     = expect_out;
    for(int i = 0; i < expect_in; i++) {
        na.in_mid[i]  = aux[5 + i];
        na.in_half[i] = aux[15 + i];
        if(!std::isfinite(na.in_mid[i]) || !std::isfinite(na.in_half[i]) || !(na.in_half[i] > 1.0e-12)) {return false;}
    }
    for(int o = 0; o < expect_out; o++) {
        na.y_scale[o] = aux[25 + o];
        if(!std::isfinite(na.y_scale[o]) || !(na.y_scale[o] > 1.0e-12)) {return false;}
    }
    return true;
}

/* ============================================================================
 * SO(3)-Equivariant Intrinsic Orthonormal Frame Builder (Rank 0, Rank 1, Rank 2)
 * ============================================================================ */

KOKKOS_INLINE_FUNCTION
void ml_cf_build_intrinsic_frame_dev(const double a_i[3], const double v_rel[3],
                                     const double d_ngb[3], const double a_hyd[3],
                                     double a_sc, double v_sc, double h_i,
                                     double e1[3], double e2[3], double e3[3],
                                     int &frame_rank)
{
    auto norm3 = [](const double u[3]) -> double {
        return sqrt(u[0]*u[0] + u[1]*u[1] + u[2]*u[2]);
    };
    const double an = norm3(a_i);
    const double vn = norm3(v_rel);
    const double dn = norm3(d_ngb);

    /* Primary axis e1 (deterministic priority: a_i -> v_rel -> d_ngb) */
    bool have_e1 = false;
    if(an > 1.0e-12 * a_sc) {
        e1[0] = a_i[0] / an; e1[1] = a_i[1] / an; e1[2] = a_i[2] / an;
        have_e1 = true;
    } else if(vn > 1.0e-12 * v_sc) {
        e1[0] = v_rel[0] / vn; e1[1] = v_rel[1] / vn; e1[2] = v_rel[2] / vn;
        have_e1 = true;
    } else if(dn > 1.0e-12 * h_i) {
        e1[0] = d_ngb[0] / dn; e1[1] = d_ngb[1] / dn; e1[2] = d_ngb[2] / dn;
        have_e1 = true;
    }

    if(!have_e1) {
        /* Rank-0 exact rest equilibrium fixed point */
        frame_rank = 0;
        for(int d = 0; d < 3; d++) {e1[d] = 0.0; e2[d] = 0.0; e3[d] = 0.0;}
        return;
    }

    /* Secondary axis e2 via Gram-Schmidt against e1 (priority: v_rel -> d_ngb -> a_hyd) */
    auto try_second = [&](const double cand[3], double min_abs) -> bool {
        const double cn = norm3(cand);
        if(!(cn > min_abs)) {return false;}
        const double proj = cand[0]*e1[0] + cand[1]*e1[1] + cand[2]*e1[2];
        const double px = cand[0] - proj * e1[0];
        const double py = cand[1] - proj * e1[1];
        const double pz = cand[2] - proj * e1[2];
        const double pn = sqrt(px*px + py*py + pz*pz);
        if(pn > 1.0e-10 * cn) {
            e2[0] = px / pn; e2[1] = py / pn; e2[2] = pz / pn;
            return true;
        }
        return false;
    };

    bool have_e2 = try_second(v_rel, 1.0e-12 * v_sc);
    if(!have_e2) {have_e2 = try_second(d_ngb, 1.0e-12 * h_i);}
    if(!have_e2) {have_e2 = try_second(a_hyd, 1.0e-12 * a_sc);}

    if(!have_e2) {
        /* Rank-1 collinear / radial collapse or blast outflow: axial-only e1 residual! */
        frame_rank = 1;
        for(int d = 0; d < 3; d++) {e2[d] = 0.0; e3[d] = 0.0;}
        return;
    }

    /* Rank-2 full right-handed SO(3) orthonormal triad */
    e3[0] = e1[1]*e2[2] - e1[2]*e2[1];
    e3[1] = e1[2]*e2[0] - e1[0]*e2[2];
    e3[2] = e1[0]*e2[1] - e1[1]*e2[0];
    frame_rank = 2;
}

/* ============================================================================
 * Compact Device State & Spatial Hash Neighbor Moments
 * ============================================================================ */

struct MlCfNgbSummary {
    double d_ngb[3];   /* x_ngb_avg - x_i */
    double dv_ngb[3];  /* v_ngb_avg - v_i */
    double rho_ngb;
    double u_ngb;
    double divv;
    double sigma_v;
    int    n_ngb;
};

struct MlCfGridParams {
    double origin[3];
    double inv_w;
    double w;
    int    nx, ny, nz;
};

struct MlCfDevWs {
    Kokkos::View<MlCfMemberState*, MlCfMemSpace> d_mem;
    Kokkos::View<MlCfNgbSummary*,  MlCfMemSpace> d_ngb;
    Kokkos::View<int*,             MlCfMemSpace> d_cell_off;
    Kokkos::View<int*,             MlCfMemSpace> d_sorted_idx;
    Kokkos::View<double*,          MlCfMemSpace> d_u_base;
    Kokkos::View<double*,          MlCfMemSpace> d_duc;
    Kokkos::View<double*[3],       MlCfMemSpace> d_r0_rel;
    Kokkos::View<double*[3],       MlCfMemSpace> d_r1_rel;
    Kokkos::View<double*[4],       MlCfMemSpace> d_open_ag0; /* cached opening (ag_int0[3], wp0_row_sum) hoisted across retries */
    Kokkos::View<double*[2],       MlCfMemSpace> d_work_h1;  /* pre-allocated endpoint grav softening [0]=tgt,[1]=src for work reduction */
    Kokkos::View<double*[3],       MlCfMemSpace> d_kdk_pos;  /* pre-allocated Mode 2 KDK buffers (zero rank-local alloc before MPI!) */
    Kokkos::View<double*[3],       MlCfMemSpace> d_kdk_vel;
    Kokkos::View<double*[3],       MlCfMemSpace> d_kdk_vel_half;
    Kokkos::View<double*[3],       MlCfMemSpace> d_kdk_acc;
    Kokkos::View<double*,          MlCfMemSpace> d_kdk_u;
    Kokkos::View<double*,          MlCfMemSpace> d_kdk_rho;
    Kokkos::View<double*[3],       MlCfMemSpace> d_kdk_aext;
    Kokkos::View<double*,          MlCfMemSpace> d_kdk_u_new;
    Kokkos::View<double*,          MlCfMemSpace> d_kdk_rho_new;
    Kokkos::View<double*,          MlCfMemSpace> d_kdk_du_rate;
    Kokkos::View<double*,          MlCfMemSpace> d_kdk_drho_rate;
    Kokkos::View<double*,          MlCfMemSpace> d_kdk_du_prev;
    Kokkos::View<double*,          MlCfMemSpace> d_kdk_drho_prev;
    Kokkos::View<double*[10],      MlCfMemSpace> d_kdk_mfm_B;
    Kokkos::View<double*[15],      MlCfMemSpace> d_kdk_mfm_grad;
    Kokkos::View<double*,          MlCfMemSpace> d_kdk_pack;
    Kokkos::View<int*,             MlCfMemSpace> d_kdk_fail;
    Kokkos::View<MlCfMemberOut*,   MlCfMemSpace> d_out;
    /* Pre-allocated host mirrors (zero rank-local host allocation after collective ws.ensure()!) */
    Kokkos::View<MlCfMemberState*, MlCfMemSpace>::HostMirror h_mem;
    Kokkos::View<MlCfNgbSummary*,  MlCfMemSpace>::HostMirror h_ngb;
    Kokkos::View<int*,             MlCfMemSpace>::HostMirror h_cell_off;
    Kokkos::View<int*,             MlCfMemSpace>::HostMirror h_sorted_idx;
    Kokkos::View<double*,          MlCfMemSpace>::HostMirror h_u_base;
    Kokkos::View<double*,          MlCfMemSpace>::HostMirror h_duc;
    Kokkos::View<double*[3],       MlCfMemSpace>::HostMirror h_r0_rel;
    Kokkos::View<double*[3],       MlCfMemSpace>::HostMirror h_r1_rel;
    Kokkos::View<double*[2],       MlCfMemSpace>::HostMirror h_work_h1;
    Kokkos::View<double*,          MlCfMemSpace>::HostMirror h_kdk_u;
    Kokkos::View<double*,          MlCfMemSpace>::HostMirror h_kdk_rho;
    Kokkos::View<double*,          MlCfMemSpace>::HostMirror h_kdk_pack;
    Kokkos::View<MlCfMemberOut*,   MlCfMemSpace>::HostMirror h_out;
    /* Pre-sized host staging buffers for proposal & conservation projection (0 post-check allocs!) */
    std::vector<MlCfMemberOut> h_all_out;
    std::vector<double>        h_proj_r0_rel;
    std::vector<double>        h_proj_r1_rel;
    std::vector<double>        h_proj_r0_com;
    std::vector<double>        h_proj_r1_com;
    std::vector<double>        h_proj_rho1;
    size_t   cap_mem          = 0u;
    int      alloc_fence_faulted = 0;
    bool     open_cache_valid = false;
    int      open_cache_n     = 0;
    int      open_cache_rank  = -1;
    int      open_cache_nranks= 0;
    uint64_t open_cache_hash  = 0ULL;

    bool ensure(size_t n_all)
    {
        if(alloc_fence_faulted) {return false;}
        const size_t need = std::max<size_t>(1u, n_all);
        if(need <= cap_mem && d_cell_off.extent(0) == (size_t)(ML_CF_MAX_CELLS + 1)) {return true;}
        const size_t ncap = std::max<size_t>(64u, need + (need >> 2));
        try {
            const MlCfExecSpace fg_exec = cf_fg_exec();
            d_mem         = Kokkos::View<MlCfMemberState*, MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_mem"), ncap);
            d_ngb         = Kokkos::View<MlCfNgbSummary*,  MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_ngb"), ncap);
            d_sorted_idx  = Kokkos::View<int*,             MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_sidx"), ncap);
            d_u_base      = Kokkos::View<double*,          MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_ubase"), ncap);
            d_duc         = Kokkos::View<double*,          MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_duc"), ncap);
            d_r0_rel      = Kokkos::View<double*[3],       MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_r0rel"), ncap);
            d_r1_rel      = Kokkos::View<double*[3],       MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_r1rel"), ncap);
            d_open_ag0    = Kokkos::View<double*[4],       MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_open_ag0"), ncap);
            d_work_h1     = Kokkos::View<double*[2],       MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_work_h1"), ncap);
            d_kdk_pos       = Kokkos::View<double*[3],       MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_kdk_pos"), ncap);
            d_kdk_vel       = Kokkos::View<double*[3],       MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_kdk_vel"), ncap);
            d_kdk_vel_half  = Kokkos::View<double*[3],       MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_kdk_vh"), ncap);
            d_kdk_acc       = Kokkos::View<double*[3],       MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_kdk_acc"), ncap);
            d_kdk_u         = Kokkos::View<double*,          MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_kdk_u"), ncap);
            d_kdk_rho       = Kokkos::View<double*,          MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_kdk_rho"), ncap);
            d_kdk_aext      = Kokkos::View<double*[3],       MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_kdk_aext"), ncap);
            d_kdk_u_new     = Kokkos::View<double*,          MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_kdk_unew"), ncap);
            d_kdk_rho_new   = Kokkos::View<double*,          MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_kdk_rnew"), ncap);
            d_kdk_du_rate   = Kokkos::View<double*,          MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_kdk_dur"), ncap);
            d_kdk_drho_rate = Kokkos::View<double*,          MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_kdk_drr"), ncap);
            d_kdk_du_prev   = Kokkos::View<double*,          MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_kdk_dup"), ncap);
            d_kdk_drho_prev = Kokkos::View<double*,          MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_kdk_drp"), ncap);
            d_kdk_mfm_B     = Kokkos::View<double*[10],      MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_kdk_mfmB"), ncap);
            d_kdk_mfm_grad  = Kokkos::View<double*[15],      MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_kdk_mfmG"), ncap);
            d_kdk_pack      = Kokkos::View<double*,          MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_kdk_pack"), ncap * 15u);
            d_kdk_fail      = Kokkos::View<int*,             MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_kdk_fail"), ncap);
            d_out         = Kokkos::View<MlCfMemberOut*,   MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_out"), ncap);
            d_cell_off    = Kokkos::View<int*,             MlCfMemSpace>(Kokkos::view_alloc(fg_exec, "ml_cf_coff"), ML_CF_MAX_CELLS + 1);
            h_mem         = Kokkos::create_mirror_view(d_mem);
            h_ngb         = Kokkos::create_mirror_view(d_ngb);
            h_sorted_idx  = Kokkos::create_mirror_view(d_sorted_idx);
            h_cell_off    = Kokkos::create_mirror_view(d_cell_off);
            h_u_base      = Kokkos::create_mirror_view(d_u_base);
            h_duc         = Kokkos::create_mirror_view(d_duc);
            h_r0_rel      = Kokkos::create_mirror_view(d_r0_rel);
            h_r1_rel      = Kokkos::create_mirror_view(d_r1_rel);
            h_work_h1     = Kokkos::create_mirror_view(d_work_h1);
            h_kdk_u       = Kokkos::create_mirror_view(d_kdk_u);
            h_kdk_rho     = Kokkos::create_mirror_view(d_kdk_rho);
            h_kdk_pack    = Kokkos::create_mirror_view(d_kdk_pack);
            h_out         = Kokkos::create_mirror_view(d_out);
            h_all_out.resize(ncap);
            h_proj_r0_rel.assign(ncap * 3u, 0.0);
            h_proj_r1_rel.assign(ncap * 3u, 0.0);
            h_proj_r0_com.assign(ncap * 3u, 0.0);
            h_proj_r1_com.assign(ncap * 3u, 0.0);
            h_proj_rho1.assign(ncap, 1.0);
            /* Confirm foreground zero-init completion before any host write through potentially
             * aliased host mirrors (e.g., KOKKOS_ENABLE_CUDA_UVM / unified memory spaces). */
            bool init_f_ok = true;
            try { fg_exec.fence(); } catch(...) { init_f_ok = false; }
            if(!init_f_ok) {
                alloc_fence_faulted = 1;
                cap_mem = 0u;
                open_cache_valid = false;
                return false;
            }
            cap_mem       = ncap;
            open_cache_valid = false;
            return true;
        } catch(...) {
            cap_mem = 0u;
            open_cache_valid = false;
            return false;
        }
    }

    void free_all()
    {
        Kokkos::fence();
        d_mem         = {};
        d_ngb         = {};
        d_cell_off    = {};
        d_sorted_idx  = {};
        d_u_base      = {};
        d_duc         = {};
        d_r0_rel      = {};
        d_r1_rel      = {};
        d_open_ag0    = {};
        d_work_h1     = {};
        d_kdk_pos       = {};
        d_kdk_vel       = {};
        d_kdk_vel_half  = {};
        d_kdk_acc       = {};
        d_kdk_u         = {};
        d_kdk_rho       = {};
        d_kdk_aext      = {};
        d_kdk_u_new     = {};
        d_kdk_rho_new   = {};
        d_kdk_du_rate   = {};
        d_kdk_drho_rate = {};
        d_kdk_du_prev   = {};
        d_kdk_drho_prev = {};
        d_kdk_mfm_B     = {};
        d_kdk_mfm_grad  = {};
        d_kdk_pack      = {};
        d_kdk_fail      = {};
        d_out         = {};
        h_mem         = {};
        h_ngb         = {};
        h_cell_off    = {};
        h_sorted_idx  = {};
        h_u_base      = {};
        h_duc         = {};
        h_r0_rel      = {};
        h_r1_rel      = {};
        h_work_h1     = {};
        h_kdk_u       = {};
        h_kdk_rho     = {};
        h_kdk_pack    = {};
        h_out         = {};
        h_all_out.clear();
        h_proj_r0_rel.clear();
        h_proj_r1_rel.clear();
        h_proj_r0_com.clear();
        h_proj_r1_com.clear();
        h_proj_rho1.clear();
        cap_mem       = 0u;
        alloc_fence_faulted = 0;
        open_cache_valid = false;
    }
};

/* Build deterministic host spatial hash cell-list and copy to device (O(M) total, exact span lookup) */
static MlCfGridParams ml_cf_build_grid_and_upload(MlCfDevWs &ws,
                                                  const std::vector<MlCfMemberState> &all_mem,
                                                  const MlCfPocketMeta &meta)
{
    const int n_all = (int)all_mem.size();
    double bmin[3] = {1.0e30, 1.0e30, 1.0e30};
    double bmax[3] = {-1.0e30, -1.0e30, -1.0e30};
    std::vector<double> hs;
    hs.reserve((size_t)n_all);
    for(int i = 0; i < n_all; i++) {
        double dx = all_mem[(size_t)i].x[0] - meta.x_com[0];
        double dy = all_mem[(size_t)i].x[1] - meta.x_com[1];
        double dz = all_mem[(size_t)i].x[2] - meta.x_com[2];
        ml_cf_wrap_delta(dx, dy, dz, meta.box_L[0], meta.box_L[1], meta.box_L[2]);
        const double rel[3] = {dx, dy, dz};
        for(int d = 0; d < 3; d++) {
            if(rel[d] < bmin[d]) {bmin[d] = rel[d];}
            if(rel[d] > bmax[d]) {bmax[d] = rel[d];}
        }
        hs.push_back(std::max(1.0e-12, all_mem[(size_t)i].h));
    }
    double h95 = 0.1 * meta.r_cut;
    if(!hs.empty()) {
        const size_t k95 = (size_t)((95 * (int)hs.size()) / 100);
        std::nth_element(hs.begin(), hs.begin() + (std::ptrdiff_t)k95, hs.end());
        h95 = hs[k95];
    }
    double ext_max = 1.0e-6;
    for(int d = 0; d < 3; d++) {
        const double ex = bmax[d] - bmin[d];
        if(ex > ext_max) {ext_max = ex;}
    }
    /* Pad cell width strictly above ext_max / ML_CF_MAX_GRID_AXIS so [bmin - pad, bmax] lies
     * strictly inside [0, ML_CF_MAX_GRID_AXIS * w) with zero upper-edge cell overflow/clamping. */
    const double w_min_axis = (ext_max * (1.0 + 1.0e-6)) / (double)ML_CF_MAX_GRID_AXIS;
    double w = std::max(ML_CF_NGB_RAD_FAC * h95, w_min_axis);
    if(!(w > 1.0e-12)) {w = 1.0;}
    MlCfGridParams gp{};
    gp.w     = w;
    gp.inv_w = 1.0 / w;
    for(int d = 0; d < 3; d++) {
        gp.origin[d] = bmin[d] - 1.0e-7 * w;
        const int nc = (int)std::ceil((bmax[d] - gp.origin[d]) * gp.inv_w) + 1;
        const int clamped = std::max(1, std::min(ML_CF_MAX_GRID_AXIS, nc));
        if(d == 0) {gp.nx = clamped;} else if(d == 1) {gp.ny = clamped;} else {gp.nz = clamped;}
    }
    const int n_cells = gp.nx * gp.ny * gp.nz;
    std::vector<int> c_cnt((size_t)n_cells, 0);
    std::vector<int> p_cell((size_t)n_all, 0);
    for(int i = 0; i < n_all; i++) {
        double dx = all_mem[(size_t)i].x[0] - meta.x_com[0];
        double dy = all_mem[(size_t)i].x[1] - meta.x_com[1];
        double dz = all_mem[(size_t)i].x[2] - meta.x_com[2];
        ml_cf_wrap_delta(dx, dy, dz, meta.box_L[0], meta.box_L[1], meta.box_L[2]);
        const int ix = std::max(0, std::min(gp.nx - 1, (int)std::floor((dx - gp.origin[0]) * gp.inv_w)));
        const int iy = std::max(0, std::min(gp.ny - 1, (int)std::floor((dy - gp.origin[1]) * gp.inv_w)));
        const int iz = std::max(0, std::min(gp.nz - 1, (int)std::floor((dz - gp.origin[2]) * gp.inv_w)));
        const int cid = (iz * gp.ny + iy) * gp.nx + ix;
        p_cell[(size_t)i] = cid;
        c_cnt[(size_t)cid]++;
    }
    std::vector<int> c_off((size_t)(ML_CF_MAX_CELLS + 1), n_all);
    int run = 0;
    for(int c = 0; c < n_cells; c++) {
        c_off[(size_t)c] = run;
        run += c_cnt[(size_t)c];
    }
    c_off[(size_t)n_cells] = run;
    std::vector<int> cursor = c_off;
    std::vector<int> sorted_idx((size_t)n_all, 0);
    for(int i = 0; i < n_all; i++) {
        const int cid = p_cell[(size_t)i];
        sorted_idx[(size_t)(cursor[(size_t)cid]++)] = i;
    }

    auto h_mem  = ws.h_mem;
    auto h_sidx = ws.h_sorted_idx;
    auto h_coff = ws.h_cell_off;
    for(int i = 0; i < n_all; i++) {
        h_mem(i)  = all_mem[(size_t)i];
        h_sidx(i) = sorted_idx[(size_t)i];
    }
    for(int c = 0; c <= ML_CF_MAX_CELLS; c++) {h_coff(c) = c_off[(size_t)c];}
    const MlCfExecSpace fg_exec = cf_fg_exec();
    Kokkos::deep_copy(fg_exec, ws.d_mem, h_mem);
    Kokkos::deep_copy(fg_exec, ws.d_sorted_idx, h_sidx);
    Kokkos::deep_copy(fg_exec, ws.d_cell_off, h_coff);
    return gp;
}

/* Complete-radius SO(3)-invariant neighbor summary kernel:
 * Uses Kokkos::TeamPolicy (one team per source member) with periodic-complete spatial-grid pruning
 * (`d_cell_off`, `d_sorted_idx`), distributing all candidate-cell entries round-robin across team
 * threads with a single team reduction and exact Euclidean ball filter `r2 < (2.2 * h_i)^2`. */
ML_CF_NOINLINE
static void ml_cf_compute_ngb_summaries_dev(MlCfDevWs &ws, int n_all,
                                            const MlCfGridParams &gp,
                                            const MlCfPocketMeta &meta)
{
    if(n_all <= 0) {return;}
#ifndef GIZMO_ML_STANDALONE_TEST
    GIZMO_GPU_ENSURE_ALL_FRESH();
#endif
    auto d_mem  = ws.d_mem;
    auto d_ngb  = ws.d_ngb;
    auto d_coff = ws.d_cell_off;
    auto d_sidx = ws.d_sorted_idx;
    const double xc0 = meta.x_com[0], xc1 = meta.x_com[1], xc2 = meta.x_com[2];
    const double bx  = meta.box_L[0], by  = meta.box_L[1], bz  = meta.box_L[2];

    using TeamPol = Kokkos::TeamPolicy<MlCfExecSpace>;
    using TeamMem = typename TeamPol::member_type;
    using NgbAcc  = ml_cf_detail::MlCfNgbAcc;
    const MlCfExecSpace fg_exec = cf_fg_exec();

    Kokkos::parallel_for("ml_cf_ngb_summary", TeamPol(fg_exec, n_all, Kokkos::AUTO),
        KOKKOS_LAMBDA(const TeamMem &tm) {
            const int i = tm.league_rank();
            const MlCfMemberState mi = d_mem(i);
            const double hi   = ml_cf_member_length(mi);
            const double rad  = ML_CF_NGB_RAD_FAC * hi;
            const double rad2 = rad * rad;

            double rxi = mi.x[0] - xc0, ryi = mi.x[1] - xc1, rzi = mi.x[2] - xc2;
            ml_cf_wrap_delta(rxi, ryi, rzi, bx, by, bz);

            /* Periodic-complete deduplicated candidate cell masks along each axis (n <= ML_CF_MAX_GRID_AXIS=16):
             * Evaluates shifts s in {-1, 0, +1} whenever box_L[d] > 0 so pairs straddling +-0.5*box_L
             * are ALWAYS visited exactly once with zero missed periodic neighbors! */
            auto axis_mask = [&](double rc, double org, int nc, double bL) -> uint32_t {
                uint32_t mask = 0u;
                const int s_lo = (bL > 0.0) ? -1 : 0;
                const int s_hi = (bL > 0.0) ?  1 : 0;
                for(int s = s_lo; s <= s_hi; s++) {
                    const double cs = rc + (double)s * bL;
                    const double lo_f = floor((cs - rad - org) * gp.inv_w);
                    const double hi_f = floor((cs + rad - org) * gp.inv_w);
                    if(s == 0) {
                        const int lo = (lo_f < 0.0) ? 0 : ((lo_f >= (double)nc) ? (nc - 1) : (int)lo_f);
                        const int hi = (hi_f < 0.0) ? 0 : ((hi_f >= (double)nc) ? (nc - 1) : (int)hi_f);
                        for(int c = lo; c <= hi; c++) {mask |= (1u << (unsigned)c);}
                    } else {
                        if(!(hi_f >= 0.0) || !(lo_f < (double)nc)) {continue;}
                        const int lo = (lo_f < 0.0) ? 0 : (int)lo_f;
                        const int hi = (hi_f >= (double)nc) ? (nc - 1) : (int)hi_f;
                        for(int c = lo; c <= hi; c++) {mask |= (1u << (unsigned)c);}
                    }
                }
                return mask;
            };
            const uint32_t mx = axis_mask(rxi, gp.origin[0], gp.nx, bx);
            const uint32_t my = axis_mask(ryi, gp.origin[1], gp.ny, by);
            const uint32_t mz = axis_mask(rzi, gp.origin[2], gp.nz, bz);
            const int nt = tm.team_size();

            NgbAcc acc = Kokkos::reduction_identity<NgbAcc>::sum();
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, nt),
                [&](const int tid, NgbAcc &loc) {
                    int off = 0;
                    for(int iz = 0; iz < gp.nz; iz++) {
                        if(!(mz & (1u << (unsigned)iz))) {continue;}
                        for(int iy = 0; iy < gp.ny; iy++) {
                            if(!(my & (1u << (unsigned)iy))) {continue;}
                            for(int ix = 0; ix < gp.nx; ix++) {
                                if(!(mx & (1u << (unsigned)ix))) {continue;}
                                const int cid   = (iz * gp.ny + iy) * gp.nx + ix;
                                const int p_beg = d_coff(cid);
                                const int p_end = d_coff(cid + 1);
                                const int len   = p_end - p_beg;
                                if(len <= 0) {continue;}
                                int q = tid - (off % nt);
                                if(q < 0) {q += nt;}
                                for(; q < len; q += nt) {
                                    const int j = d_sidx(p_beg + q);
                                    if(j == i) {continue;}
                                    const MlCfMemberState mj = d_mem(j);
                                    double dx = mj.x[0] - mi.x[0];
                                    double dy = mj.x[1] - mi.x[1];
                                    double dz = mj.x[2] - mi.x[2];
                                    ml_cf_wrap_delta(dx, dy, dz, bx, by, bz);
                                    const double r2 = dx*dx + dy*dy + dz*dz;
                                    if(!(r2 < rad2)) {continue;}
                                    const double qr = sqrt(r2) / rad;
                                    const double om = 1.0 - qr;
                                    const double wt = (om * om) * (mj.mass > 0.0 ? mj.mass : 1.0);
                                    const double dvx = mj.v[0] - mi.v[0];
                                    const double dvy = mj.v[1] - mi.v[1];
                                    const double dvz = mj.v[2] - mi.v[2];
                                    loc.wsum    += wt;
                                    loc.dx_s[0] += wt * dx;  loc.dx_s[1] += wt * dy;  loc.dx_s[2] += wt * dz;
                                    loc.dv_s[0] += wt * dvx; loc.dv_s[1] += wt * dvy; loc.dv_s[2] += wt * dvz;
                                    loc.dv2_s   += wt * (dvx*dvx + dvy*dvy + dvz*dvz);
                                    loc.div_num += wt * (dvx*dx + dvy*dy + dvz*dz);
                                    loc.div_den += wt * (r2 + 0.01 * hi * hi);
                                    if(mj.is_gas) {
                                        loc.w_gas += wt;
                                        loc.rho_s += wt * ml_cf_fmax(1.0e-30, mj.rho);
                                        loc.u_s   += wt * ml_cf_fmax(1.0e-30, mj.u);
                                    }
                                    loc.cnt++;
                                }
                                off += len;
                            }
                        }
                    }
                }, acc);

            Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                MlCfNgbSummary ns{};
                ns.n_ngb = acc.cnt;
                if(acc.wsum > 1.0e-30 && acc.cnt > 0) {
                    const double inv_w = 1.0 / acc.wsum;
                    ns.d_ngb[0]  = acc.dx_s[0] * inv_w; ns.d_ngb[1]  = acc.dx_s[1] * inv_w; ns.d_ngb[2]  = acc.dx_s[2] * inv_w;
                    ns.dv_ngb[0] = acc.dv_s[0] * inv_w; ns.dv_ngb[1] = acc.dv_s[1] * inv_w; ns.dv_ngb[2] = acc.dv_s[2] * inv_w;
                    const double mean_dv2 = ns.dv_ngb[0]*ns.dv_ngb[0] + ns.dv_ngb[1]*ns.dv_ngb[1] + ns.dv_ngb[2]*ns.dv_ngb[2];
                    const double var_v = acc.dv2_s * inv_w - mean_dv2;
                    ns.sigma_v = (var_v > 0.0) ? sqrt(var_v) : 0.0;
                    ns.divv    = (acc.div_den > 1.0e-30) ? (3.0 * acc.div_num / acc.div_den) : 0.0;
                    ns.rho_ngb = (acc.w_gas > 1.0e-30) ? (acc.rho_s / acc.w_gas) : ml_cf_fmax(1.0e-30, mi.rho);
                    ns.u_ngb   = (acc.w_gas > 1.0e-30) ? (acc.u_s / acc.w_gas)   : ml_cf_fmax(1.0e-30, mi.u);
                } else {
                    ns.d_ngb[0] = ns.d_ngb[1] = ns.d_ngb[2] = 0.0;
                    ns.dv_ngb[0] = ns.dv_ngb[1] = ns.dv_ngb[2] = 0.0;
                    ns.sigma_v = 0.0;
                    ns.divv    = 0.0;
                    ns.rho_ngb = ml_cf_fmax(1.0e-30, mi.rho);
                    ns.u_ngb   = ml_cf_fmax(1.0e-30, mi.u);
                }
                d_ngb(i) = ns;
            });
        });
}

/* Global pocket reference scales (strictly invariant under 3D rotations & Galilean boosts) */
struct MlCfScales {
    double v_sc   = 1.0;
    double a_sc   = 1.0;
    double rho_sc = 1.0;
    double u_sc   = 1.0;
};

static MlCfScales ml_cf_compute_scales(const std::vector<MlCfMemberState> &all_mem,
                                       const MlCfPocketMeta &meta)
{
    MlCfScales sc{};
    double v2_sum = 0.0, a2_sum = 0.0, lrho_sum = 0.0, lu_sum = 0.0;
    int ng = 0;
    const int n = (int)all_mem.size();
    for(int i = 0; i < n; i++) {
        const MlCfMemberState &m = all_mem[(size_t)i];
        const double vr0 = m.v[0] - meta.v_com[0], vr1 = m.v[1] - meta.v_com[1], vr2 = m.v[2] - meta.v_com[2];
        const double ar0 = (m.a_grav[0] + m.a_hyd[0]) - meta.a_com[0];
        const double ar1 = (m.a_grav[1] + m.a_hyd[1]) - meta.a_com[1];
        const double ar2 = (m.a_grav[2] + m.a_hyd[2]) - meta.a_com[2];
        v2_sum += vr0*vr0 + vr1*vr1 + vr2*vr2 + m.cs*m.cs;
        a2_sum += ar0*ar0 + ar1*ar1 + ar2*ar2;
        if(m.is_gas) {
            lrho_sum += std::log(std::max(1.0e-30, m.rho));
            lu_sum   += std::log(std::max(meta.u_min, m.u));
            ng++;
        }
    }
    if(n > 0) {
        sc.v_sc = std::max(1.0e-6, std::sqrt(v2_sum / (double)n));
        sc.a_sc = std::max(1.0e-6, std::sqrt(a2_sum / (double)n));
    }
    if(ng > 0) {
        sc.rho_sc = std::exp(lrho_sum / (double)ng);
        sc.u_sc   = std::exp(lu_sum / (double)ng);
    }
    return sc;
}

/* Compute exact invariant features & local intrinsic frame for member i (used identically in calibration & eval) */
KOKKOS_INLINE_FUNCTION
void ml_cf_build_features_dev(const MlCfMemberState &m, const MlCfNgbSummary &ns,
                              const MlCfPocketMeta &meta, const MlCfScales &sc, double dt_w,
                              double e1[3], double e2[3], double e3[3], int &frame_rank,
                              double &sig_x, double &sig_v,
                              double f_kin[ML_CF_KIN_IN], double f_th[ML_CF_TH_IN])
{
    const double v_rel[3] = {m.v[0] - meta.v_com[0], m.v[1] - meta.v_com[1], m.v[2] - meta.v_com[2]};
    const double a_tot[3] = {
        (m.a_grav[0] + m.a_hyd[0]) - meta.a_com[0],
        (m.a_grav[1] + m.a_hyd[1]) - meta.a_com[1],
        (m.a_grav[2] + m.a_hyd[2]) - meta.a_com[2]
    };
    const double ag_rel[3] = {
        m.a_grav[0] - meta.a_com[0],
        m.a_grav[1] - meta.a_com[1],
        m.a_grav[2] - meta.a_com[2]
    };
    const double hi = ml_cf_member_length(m);
    ml_cf_build_intrinsic_frame_dev(a_tot, v_rel, ns.d_ngb, m.a_hyd, sc.a_sc, sc.v_sc, hi,
                                    e1, e2, e3, frame_rank);

    const double ag_mag = sqrt(ag_rel[0]*ag_rel[0] + ag_rel[1]*ag_rel[1] + ag_rel[2]*ag_rel[2]);
    const double ah_mag = sqrt(m.a_hyd[0]*m.a_hyd[0] + m.a_hyd[1]*m.a_hyd[1] + m.a_hyd[2]*m.a_hyd[2]);
    const double at_mag = sqrt(a_tot[0]*a_tot[0] + a_tot[1]*a_tot[1] + a_tot[2]*a_tot[2]);
    const double dt_loc = ml_cf_fmax(1.0e-30, m.dt_loc > 0.0 ? m.dt_loc : (0.1 * dt_w));
    const double tau    = ml_cf_clamp(log(ml_cf_fmax(1.0e-6, dt_w / dt_loc)), -4.0, 12.0);
    /* Local dynamical saturation time: dt_kick == dt_w for dt_w << tau_dyn (exact 2nd-order
     * ballistic baseline & unit-test accuracy), smoothly saturating at tau_dyn on deep 512x jumps
     * so constant-acceleration extrapolation never overshoots virial/sound speeds. */
    const double dt_kick = ml_cf_eval_dt_kick(m, sc.v_sc, dt_w);
    const double div_dt  = ml_cf_clamp(ns.divv * dt_kick, -2.0, 2.0);

    sig_x = 0.5 * at_mag * dt_kick * dt_w + m.cs * dt_w + 1.0e-12 * hi;
    sig_v = at_mag * dt_kick + m.cs + 1.0e-12 * sc.v_sc;

    const double vr_e1  = (frame_rank >= 1) ? (v_rel[0]*e1[0] + v_rel[1]*e1[1] + v_rel[2]*e1[2]) : 0.0;
    const double vr_e2  = (frame_rank >= 2) ? (v_rel[0]*e2[0] + v_rel[1]*e2[1] + v_rel[2]*e2[2]) : 0.0;
    const double d_e1   = (frame_rank >= 1) ? (ns.d_ngb[0]*e1[0] + ns.d_ngb[1]*e1[1] + ns.d_ngb[2]*e1[2]) : 0.0;
    const double dv_e1  = (frame_rank >= 1) ? (ns.dv_ngb[0]*e1[0] + ns.dv_ngb[1]*e1[1] + ns.dv_ngb[2]*e1[2]) : 0.0;
    const double rho_i  = ml_cf_fmax(1.0e-30, m.rho);
    const double lrr    = m.is_gas ? ml_cf_clamp(log(rho_i / ml_cf_fmax(1.0e-30, ns.rho_ngb)), -6.0, 6.0) : 0.0;

    f_kin[0] = tau;
    f_kin[1] = ml_cf_clamp(vr_e1 / sc.v_sc, -6.0, 6.0);
    f_kin[2] = ml_cf_clamp(vr_e2 / sc.v_sc, -6.0, 6.0);
    f_kin[3] = ml_cf_clamp(ag_mag * dt_w / sc.v_sc, 0.0, 12.0);
    f_kin[4] = ml_cf_clamp(ah_mag * dt_w / sc.v_sc, 0.0, 12.0);
    f_kin[5] = ml_cf_clamp(d_e1 / hi, -4.0, 4.0);
    f_kin[6] = ml_cf_clamp(dv_e1 / sc.v_sc, -6.0, 6.0);
    f_kin[7] = div_dt;
    f_kin[8] = lrr;

    if(m.is_gas) {
        const double u_i = ml_cf_fmax(meta.u_min, m.u);
        f_th[0] = tau;
        f_th[1] = div_dt;
        f_th[2] = ml_cf_clamp(ns.sigma_v / (m.cs + sc.v_sc), 0.0, 10.0);
        f_th[3] = ml_cf_clamp(log(rho_i / ml_cf_fmax(1.0e-30, sc.rho_sc)), -8.0, 8.0);
        f_th[4] = lrr;
        f_th[5] = ml_cf_clamp(log(u_i / ml_cf_fmax(meta.u_min, sc.u_sc)), -8.0, 8.0);
        f_th[6] = ml_cf_clamp(log(u_i / ml_cf_fmax(meta.u_min, ns.u_ngb)), -6.0, 6.0);
        f_th[7] = asinh(ml_cf_clamp(m.dtu_hyd * dt_w / u_i, -100.0, 100.0));
        f_th[8] = ml_cf_clamp(ah_mag * dt_w / (m.cs + sc.v_sc), 0.0, 12.0);
        f_th[9] = ml_cf_clamp(log(ml_cf_fmax(0.0, m.Z_met) / 0.02 + 1.0e-2), -5.0, 5.0);
    } else {
        for(int f = 0; f < ML_CF_TH_IN; f++) {f_th[f] = 0.0;}
    }
}

/* ============================================================================
 * Per-Pocket Calibration Buffer & Global Module State
 * ============================================================================ */

struct MlCfCalSnap {
    bool                         active      = false;
    uint64_t                     cal_epoch   = 0ULL;
    int64_t                      ti_open     = 0;
    int64_t                      ti_target   = 0;
    MlCfPocketMeta               meta{};
    MlCfScales                   scales{};
    std::vector<MlCfMemberState> open_all;
    std::vector<MlCfNgbSummary>  open_ngb;
};

struct MlCfCtx {
    int           op_kin        = -1;
    int           op_thermo     = -1;
    int           finalized     = 0;
    int           fence_faulted = 0;
    uint64_t      next_seed     = 910000ULL;
    MlCfDevWs     ws{};
    MlCfCalSnap   cal[ML_CF_MAX_POCKETS];
    MlModelLease  retained_l_kin{};
    MlModelLease  retained_l_th{};

    uint64_t stat_calls      = 0ULL;
    uint64_t stat_cals       = 0ULL;
    uint64_t stat_async_subs = 0ULL;
    double   stat_train_ms   = 0.0;
    double   stat_eval_ms    = 0.0;
};

static MlCfCtx g_cf_ctx{};

/* Deterministic multi-rank gather of compact pocket members (sorted by MlParticleKey for 1G==NG parity!) */
static bool ml_cf_gather_members_sorted(MPI_Comm comm,
                                        const MlCfMemberState *loc_mem, int n_loc,
                                        const double *loc_u_base, const double *loc_duc,
                                        std::vector<MlCfMemberState> &all_mem,
                                        std::vector<double> &all_ubase,
                                        std::vector<double> &all_duc,
                                        std::vector<int> &loc_to_sorted)
{
    int n_ranks = 1, my_rank = 0;
    MPI_Comm_size(comm, &n_ranks);
    MPI_Comm_rank(comm, &my_rank);

    std::vector<int> counts;
    std::vector<int> displs;
    int loc_prep_ok = 1;
    try {
        counts.assign((size_t)n_ranks, 0);
        displs.assign((size_t)n_ranks, 0);
    } catch(...) {
        loc_prep_ok = 0;
    }
    int all_prep_ok = 0;
    MPI_Allreduce(&loc_prep_ok, &all_prep_ok, 1, MPI_INT, MPI_LAND, comm);
    if(!all_prep_ok) {return false;}

    MPI_Allgather(&n_loc, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
    int n_tot = 0;
    for(int r = 0; r < n_ranks; r++) {
        displs[(size_t)r] = n_tot;
        n_tot += counts[(size_t)r];
    }
    if(n_tot <= 0 || n_tot > ML_CF_MAX_MEMBERS) {return false;}

    int has_ub_loc = (loc_u_base != nullptr) ? 1 : 0, has_ub_any = 0;
    MPI_Allreduce(&has_ub_loc, &has_ub_any, 1, MPI_INT, MPI_LOR, comm);

    std::vector<int> bcounts, bdispls;
    std::vector<MlCfMemberState> raw_all;
    std::vector<double> raw_ub, raw_duc, loc_ub_buf, loc_du_buf;
    int loc_alloc_ok = 1;
    try {
        bcounts.resize((size_t)n_ranks);
        bdispls.resize((size_t)n_ranks);
        for(int r = 0; r < n_ranks; r++) {
            bcounts[(size_t)r] = counts[(size_t)r] * (int)sizeof(MlCfMemberState);
            bdispls[(size_t)r] = displs[(size_t)r] * (int)sizeof(MlCfMemberState);
        }
        raw_all.resize((size_t)n_tot);
        raw_ub.assign((size_t)n_tot, -1.0);
        raw_duc.assign((size_t)n_tot, 0.0);
        if(has_ub_any) {
            loc_ub_buf.assign((size_t)std::max(1, n_loc), -1.0);
            loc_du_buf.assign((size_t)std::max(1, n_loc), 0.0);
            for(int k = 0; k < n_loc; k++) {
                loc_ub_buf[(size_t)k] = loc_u_base ? loc_u_base[k] : -1.0;
                loc_du_buf[(size_t)k] = loc_duc    ? loc_duc[k]    : 0.0;
            }
        }
    } catch(...) {
        loc_alloc_ok = 0;
    }
    int all_alloc_ok = 0;
    MPI_Allreduce(&loc_alloc_ok, &all_alloc_ok, 1, MPI_INT, MPI_LAND, comm);
    if(!all_alloc_ok) {return false;}

    MPI_Allgatherv(loc_mem, n_loc * (int)sizeof(MlCfMemberState), MPI_BYTE,
                   raw_all.data(), bcounts.data(), bdispls.data(), MPI_BYTE, comm);
    if(has_ub_any) {
        MPI_Allgatherv(loc_ub_buf.data(), n_loc, MPI_DOUBLE, raw_ub.data(), counts.data(), displs.data(), MPI_DOUBLE, comm);
        MPI_Allgatherv(loc_du_buf.data(), n_loc, MPI_DOUBLE, raw_duc.data(), counts.data(), displs.data(), MPI_DOUBLE, comm);
    }

    int loc_post_ok = 1;
    try {
        std::vector<int> perm((size_t)n_tot);
        for(int i = 0; i < n_tot; i++) {perm[(size_t)i] = i;}
        std::sort(perm.begin(), perm.end(), [&](int a, int b) {
            const MlParticleKey &ka = raw_all[(size_t)a].key;
            const MlParticleKey &kb = raw_all[(size_t)b].key;
            if(ka.id != kb.id) {return ka.id < kb.id;}
            if(ka.id_child != kb.id_child) {return ka.id_child < kb.id_child;}
            return ka.id_gen < kb.id_gen;
        });

        all_mem.resize((size_t)n_tot);
        all_ubase.resize((size_t)n_tot);
        all_duc.resize((size_t)n_tot);
        std::vector<int> raw_to_sorted((size_t)n_tot, 0);
        for(int s = 0; s < n_tot; s++) {
            const int r = perm[(size_t)s];
            all_mem[(size_t)s]   = raw_all[(size_t)r];
            all_ubase[(size_t)s] = raw_ub[(size_t)r];
            all_duc[(size_t)s]   = raw_duc[(size_t)r];
            raw_to_sorted[(size_t)r] = s;
        }
        loc_to_sorted.resize((size_t)n_loc);
        const int my_off = displs[(size_t)my_rank];
        for(int k = 0; k < n_loc; k++) {
            loc_to_sorted[(size_t)k] = raw_to_sorted[(size_t)(my_off + k)];
        }
    } catch(...) {
        loc_post_ok = 0;
    }
    int all_post_ok = 0;
    MPI_Allreduce(&loc_post_ok, &all_post_ok, 1, MPI_INT, MPI_LAND, comm);
    if(!all_post_ok) {
        all_mem.clear(); all_ubase.clear(); all_duc.clear(); loc_to_sorted.clear();
        return false;
    }
    return true;
}

#if (defined(COOLING) && !defined(RADTRANSFER) && !defined(GIZMO_ML_STANDALONE_TEST)) || defined(ML_ENGINE_ENABLE_SELF_TESTS)
/* Shared SSOT positivity-preserving, equilibrium-safe 2nd-order log-Richardson implicit cooling helpers:
 *   1. ml_cf_richardson_log_candidate(): computes u_R = u2^2 / u1 = exp(2*ln(u2) - ln(u1)) from
 *      1 full backward-Euler step u1 = B(u_old, dt) and 2 half steps u2 = B(B(u_old, dt/2), dt/2).
 *   2. ml_cf_richardson_accept_noncrossing(): verifies the native net rate du_dt_cand at u_cand
 *      has NOT reversed sign relative to (u2 - u_old) (rejecting any stiff equilibrium crossing
 *      such as du/dt=-lambda*(u-u_eq) at lambda*dt=10 by falling back cleanly to u2!). */
static inline double ml_cf_richardson_log_candidate(double u_old, double u1_in, double u2_in, double u_min)
{
    const double u1 = std::max(u_min, u1_in);
    const double u2 = std::max(u_min, u2_in);
    double u_cand = u2;
    if(u1 > 1.01 * u_min && u2 > 1.01 * u_min && (u2 - u_old) * (u1 - u_old) > 0.0) {
        const double lrat = std::log(u2 / u1);
        if(std::isfinite(lrat) && std::fabs(lrat) <= 0.5) {
            const double u_rich = u2 * (u2 / u1);
            if(std::isfinite(u_rich) && u_rich > 0.0) {
                u_cand = std::max(u_min, u_rich);
            }
        }
    }
    return u_cand;
}

static inline double ml_cf_richardson_accept_noncrossing(double u_old, double u2_in, double u_cand_in,
                                                         double du_dt_cand, double u_min,
                                                         bool *accepted_extrap_out = nullptr)
{
    const double u2     = std::max(u_min, u2_in);
    const double u_cand = std::max(u_min, u_cand_in);
    const bool is_extrap = (u_cand != u2);
    const bool crossed_eq = !std::isfinite(du_dt_cand) || ((u2 - u_old) * du_dt_cand < 0.0);
    if(is_extrap && !crossed_eq) {
        if(accepted_extrap_out) {*accepted_extrap_out = true;}
        return u_cand;
    }
    if(accepted_extrap_out) {*accepted_extrap_out = false;}
    return u2;
}

/* Shared SSOT probe-handoff selector used identically by production apply_substep_cooling() and
 * unit tests: maps native GetNetCoolingRate (+cooling, -heating) + strict probe_valid_out status
 * to exact (u_out, ne_out), guaranteeing invalid probes (probe_ok==0, even with rate_cand==0)
 * ALWAYS fall back to (u2, ne2)! */
static inline void ml_cf_richardson_select_with_probe(double u_old, double u2_in, double u_cand_in,
                                                      double ne2_in, double ne_cand_in,
                                                      double net_cool_rate_cand, uint8_t probe_ok,
                                                      double u_min, double &u_out, double &ne_out)
{
    bool acc_extrap = false;
    const double du_dt_cand = (probe_ok != 0u)
                              ? (-net_cool_rate_cand)
                              : std::numeric_limits<double>::quiet_NaN();
    u_out  = ml_cf_richardson_accept_noncrossing(u_old, u2_in, u_cand_in, du_dt_cand, u_min, &acc_extrap);
    ne_out = acc_extrap ? ne_cand_in : ne2_in;
}
#endif

/* Mode 2 Classical Local Core KDK Sub-Stepper (internal classical control benchmark & shadow reference).
 * Uses TeamPolicy + MPI row-sharding across comm ranks and exact MFM Gauss-divergence telescoping for
 * external boundary hydro momentum & energy flux (zero MFM-vs-SPH interior subtraction). */
ML_CF_NOINLINE
static bool ml_cf_propose_classical_kdk_dev(MPI_Comm comm, MlCfDevWs &ws,
                                            const std::vector<MlCfMemberState> &all_mem,
                                            const MlCfPocketMeta &meta, double dt_w,
                                            double dt_min_loc, int sub_mult = 1,
                                            const int *loc_pidx_opt = nullptr, int n_loc = 0,
                                            const std::vector<int> *loc_to_sorted_opt = nullptr,
                                            double *loc_ne_out_opt = nullptr)
{
    const int n_all = (int)all_mem.size();
    if(n_all <= 0) {return false;}
#ifndef GIZMO_ML_STANDALONE_TEST
    const double cfl_fac = (All.CourantFac > 0.0 && All.CourantFac <= 0.5) ? (double)All.CourantFac : 0.2;
#else
    const double cfl_fac = 0.2;
#endif
    const int sub_mult_eff = (sub_mult < 1) ? 1 : sub_mult;
    /* Sub-step count scaled to local dynamical/Courant time from SSOT ML_CF_MAX_JUMP_BINS:
     * 4096 base / 16384 refined ensures 1x, 2x, AND 4x recovery refinements all execute across
     * the entire admitted <=12-bin CoreFlow range! */
    const bool valid_dt = (dt_min_loc < 1.0e299 && dt_min_loc > 1.0e-30);
    const double req_sub_base = valid_dt ? std::ceil(dt_w / dt_min_loc) : 1.0e9;
    const double req_sub = req_sub_base * (double)sub_mult_eff;
    if(!valid_dt || req_sub_base > (double)ML_CF_MAX_KDK_BASE_SUB || req_sub > (double)ML_CF_MAX_KDK_REF_SUB) {
        return false;
    }
    int n_sub = (int)req_sub_base;
    if(n_sub < 4) {n_sub = 4;}
    n_sub *= sub_mult_eff;
    if(n_sub > ML_CF_MAX_KDK_REF_SUB) {
        return false;
    }
    const double hdt = dt_w / (double)n_sub;

    int my_rank = 0, n_ranks = 1;
    if(comm != MPI_COMM_NULL) {
        MPI_Comm_rank(comm, &my_rank);
        MPI_Comm_size(comm, &n_ranks);
    }

#if defined(COOLING) && !defined(RADTRANSFER) && !defined(GIZMO_ML_STANDALONE_TEST)
    int cool_req_loc = (meta.has_gas && loc_pidx_opt != nullptr && loc_to_sorted_opt != nullptr && n_loc > 0) ? 1 : 0;
    int cool_req_any = cool_req_loc;
    if(comm != MPI_COMM_NULL && n_ranks > 1) {
        MPI_Allreduce(&cool_req_loc, &cool_req_any, 1, MPI_INT, MPI_LOR, comm);
    }
    int cool_valid_loc = (!cool_req_any || n_loc == 0 ||
                          (loc_pidx_opt != nullptr && loc_to_sorted_opt != nullptr &&
                           (int)loc_to_sorted_opt->size() >= n_loc)) ? 1 : 0;
    int cool_valid_all = cool_valid_loc;
    if(comm != MPI_COMM_NULL && n_ranks > 1) {
        MPI_Allreduce(&cool_valid_loc, &cool_valid_all, 1, MPI_INT, MPI_LAND, comm);
    }
    const bool use_substep_cool = (meta.has_gas != 0 && cool_req_any != 0 && cool_valid_all != 0);
    std::vector<int>    cool_loc_k, cool_pidx, cool_si;
    std::vector<double> cool_ne, cool_u_in, cool_rho_in, cool_dt_in, cool_dt_half;
    std::vector<double> cool_u1, cool_ne1, cool_umid, cool_nemid, cool_u2, cool_ne2;
    std::vector<double> cool_ucand, cool_rate_cand, cool_ne_cand;
    std::vector<uint8_t> cool_probe_ok;
    std::vector<double> cool_u_sync, cool_du_sync, cool_duc_acc;
    if(use_substep_cool) {
        int ca_loc = 1;
        try {
            cool_u_sync.assign((size_t)n_all, 0.0);
            cool_du_sync.assign((size_t)n_all, 0.0);
            cool_duc_acc.assign((size_t)n_all, 0.0);
            for(int k = 0; k < n_loc; k++) {
                const int si = (*loc_to_sorted_opt)[(size_t)k];
                if(si >= 0 && si < n_all && all_mem[(size_t)si].is_gas) {
                    cool_loc_k.push_back(k);
                    cool_pidx.push_back(loc_pidx_opt[k]);
                    cool_si.push_back(si);
                    cool_ne.push_back(all_mem[(size_t)si].ne);
                }
            }
            const size_t nlg = cool_pidx.size();
            cool_u_in.resize(nlg, 0.0);
            cool_rho_in.resize(nlg, 0.0);
            cool_dt_in.resize(nlg, 0.0);
            cool_dt_half.resize(nlg, 0.0);
            cool_u1.resize(nlg, 0.0);
            cool_ne1.resize(nlg, 0.0);
            cool_umid.resize(nlg, 0.0);
            cool_nemid.resize(nlg, 0.0);
            cool_u2.resize(nlg, 0.0);
            cool_ne2.resize(nlg, 0.0);
            cool_ucand.resize(nlg, 0.0);
            cool_rate_cand.resize(nlg, 0.0);
            cool_ne_cand.resize(nlg, 0.0);
            cool_probe_ok.resize(nlg, 0u);
        } catch(...) {
            ca_loc = 0;
        }
        int ca_all = ca_loc;
        if(comm != MPI_COMM_NULL && n_ranks > 1) {
            MPI_Allreduce(&ca_loc, &ca_all, 1, MPI_INT, MPI_LAND, comm);
        }
        if(!ca_all) {return false;}
    }
#else
    (void)loc_pidx_opt; (void)n_loc; (void)loc_to_sorted_opt; (void)loc_ne_out_opt;
    const bool use_substep_cool = false;
#endif

    /* Exact MFM Gauss-divergence telescoping boundary force & COM-frame energy flux (strictly when
     * an exterior gas collar exists). Interior MFM faces cancel identically to machine precision;
     * zero per-cell MFM-minus-SPH residual subtraction! */
    double F_bndry[3] = {0.0, 0.0, 0.0};
    double E_bndry_rate = 0.0;
    double M_bndry = 0.0, M_gas = 0.0;
    int use_bndry_subset = 0;
    if(meta.has_bndry_collar != 0 && meta.has_gas != 0) {
        for(int i = 0; i < n_all; i++) {
            const auto &mi = all_mem[(size_t)i];
            if(!mi.is_gas) {continue;}
            const double m = mi.mass;
            M_gas += m;
            if(mi.is_bndry != 0) {M_bndry += m; use_bndry_subset = 1;}
            F_bndry[0] += m * mi.a_hyd[0];
            F_bndry[1] += m * mi.a_hyd[1];
            F_bndry[2] += m * mi.a_hyd[2];
            E_bndry_rate += m * ml_cf_com_bndry_power_rate(mi, meta.v_com[0], meta.v_com[1], meta.v_com[2]);
        }
    }
    const double M_b_eff = use_bndry_subset ? M_bndry : M_gas;
    double ab0 = 0.0, ab1 = 0.0, ab2 = 0.0, dub_ext = 0.0;
    if(M_b_eff > 1.0e-30) {
        ab0 = F_bndry[0] / M_b_eff;
        ab1 = F_bndry[1] / M_b_eff;
        ab2 = F_bndry[2] / M_b_eff;
        double P_mech_b = 0.0;
        for(int i = 0; i < n_all; i++) {
            const auto &mi = all_mem[(size_t)i];
            if(!mi.is_gas) {continue;}
            if(use_bndry_subset && mi.is_bndry == 0) {continue;}
            P_mech_b += mi.mass * (ab0*(mi.v[0] - meta.v_com[0]) +
                                   ab1*(mi.v[1] - meta.v_com[1]) +
                                   ab2*(mi.v[2] - meta.v_com[2]));
        }
        dub_ext = (E_bndry_rate - P_mech_b) / M_b_eff;
    }
    const int apply_bndry_hyd = (M_b_eff > 1.0e-30) ? 1 : 0;

    auto d_pos   = ws.d_kdk_pos;
    auto d_vel   = ws.d_kdk_vel;
    auto d_acc   = ws.d_kdk_acc;
    auto d_u     = ws.d_kdk_u;
    auto d_rho   = ws.d_kdk_rho;
    auto d_mem   = ws.d_mem;
    auto d_duc   = ws.d_duc;
    auto d_fail  = ws.d_kdk_fail;
    auto d_out   = ws.d_out;
    const double bx = meta.box_L[0], by = meta.box_L[1], bz = meta.box_L[2];
    const int grav_per = (meta.grav_periodic != 0) ? 1 : 0;
    const double Gc = meta.G_const;
    const double gam = meta.gamma_gas;
    const double u_min = meta.u_min;

    const MlCfExecSpace fg_exec = cf_fg_exec();
    auto all_ok_vote = [&](int ok_loc) -> bool {
        int ok_all = ok_loc;
        if(comm != MPI_COMM_NULL && n_ranks > 1) {
            MPI_Allreduce(&ok_loc, &ok_all, 1, MPI_INT, MPI_LAND, comm);
        }
        return ok_all != 0;
    };
    auto fence_and_vote = [&](int launch_ok) -> bool {
        int fence_ok = 1;
        try {
            fg_exec.fence();
        } catch(...) {
            fence_ok = 0;
        }
        int f_all = fence_ok;
        if(comm != MPI_COMM_NULL && n_ranks > 1) {
            MPI_Allreduce(&fence_ok, &f_all, 1, MPI_INT, MPI_LAND, comm);
        }
        if(!f_all) {
            g_cf_ctx.fence_faulted = 1;
            return false;
        }
        return all_ok_vote(launch_ok);
    };

    int init_ok = 1;
    try {
#ifndef GIZMO_ML_STANDALONE_TEST
        GIZMO_GPU_ENSURE_ALL_FRESH();
#endif
        Kokkos::parallel_for("ml_cf_kdk_init", Kokkos::RangePolicy<MlCfExecSpace>(fg_exec, 0, n_all),
            KOKKOS_LAMBDA(const int i) {
                const MlCfMemberState mi = d_mem(i);
                for(int d = 0; d < 3; d++) {
                    d_pos(i, d) = mi.x[d];
                    d_vel(i, d) = mi.v[d];
                    d_acc(i, d) = 0.0;
                }
                d_u(i)    = ml_cf_fmax(u_min, mi.u);
                d_rho(i)  = ml_cf_fmax(1.0e-30, mi.rho);
                if(use_substep_cool) {d_duc(i) = 0.0;}
                d_fail(i) = 0;
            });
    } catch(...) {
        init_ok = 0;
    }
    if(!fence_and_vote(init_ok)) {return false;}

    auto d_aext      = ws.d_kdk_aext;
    auto d_vel_half  = ws.d_kdk_vel_half;
    auto d_u_save    = ws.d_kdk_u_new;
    auto d_rho_save  = ws.d_kdk_rho_new;
    auto d_du_rate   = ws.d_kdk_du_rate;
    auto d_drho_rate = ws.d_kdk_drho_rate;
    auto d_du_prev   = ws.d_kdk_du_prev;
    auto d_drho_prev = ws.d_kdk_drho_prev;
    auto d_mfm_B     = ws.d_kdk_mfm_B;
    auto d_mfm_grad  = ws.d_kdk_mfm_grad;
    auto d_pack      = ws.d_kdk_pack;
    auto h_pack      = ws.h_kdk_pack;
    const int has_gas_pocket = (meta.has_gas != 0) ? 1 : 0;

    using TeamPol    = Kokkos::TeamPolicy<MlCfExecSpace>;
    using TeamMem    = typename TeamPol::member_type;
    using KdkPairAcc = ml_cf_detail::MlCfKdkPairAcc;
    using MfmBAcc    = ml_cf_detail::MlCfMfmBAcc;
    using MfmGradAcc = ml_cf_detail::MlCfMfmGradAcc;
    using MfmLimAcc  = ml_cf_detail::MlCfMfmLimAcc;
    const int n_loc_rows = (n_all > my_rank) ? ((n_all - my_rank + n_ranks - 1) / n_ranks) : 0;

    auto compute_internal_accel = [&](bool subtract_to_ext) -> bool {
        /* Step A (gas pockets only): build per-cell Hopkins (2015) MFM inverse gradient matrix B_i,
         * native FaceClosureError (matching density_loop.h:170-185), native DrkernNgbFactor grad-h
         * correction (matching density_loop.cc:749-769), and evolved support radius h_sup_i. */
        if(has_gas_pocket) {
            int b_ok = 1;
            try {
                if(n_ranks > 1) {
                    Kokkos::parallel_for("ml_cf_kdk_zero_Bpack",
                        Kokkos::RangePolicy<MlCfExecSpace>(fg_exec, 0, n_all * 10),
                        KOKKOS_LAMBDA(const int idx) {d_pack(idx) = 0.0;});
                }
                if(n_loc_rows > 0) {
                    Kokkos::parallel_for("ml_cf_kdk_mfm_B", TeamPol(fg_exec, n_loc_rows, Kokkos::AUTO),
                        KOKKOS_LAMBDA(const TeamMem &tm) {
                            const int i = my_rank + tm.league_rank() * n_ranks;
                        const MlCfMemberState mi = d_mem(i);
                        if(!mi.is_gas) {
                            Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                                if(n_ranks > 1) {
                                    for(int q = 0; q < 10; q++) {d_pack(i * 10 + q) = 0.0;}
                                } else {
                                    for(int q = 0; q < 10; q++) {d_mfm_B(i, q) = 0.0;}
                                }
                            });
                            return;
                        }
                        const double xi = d_pos(i, 0), yi = d_pos(i, 1), zi = d_pos(i, 2);
                        const double hi_sup0 = (mi.h_kernel > 0.0) ? mi.h_kernel : (2.0 * ml_cf_fmax(1.0e-6, mi.h));
                        const double h_sup_i = subtract_to_ext ? hi_sup0
                                             : ml_cf_evolved_kernel_radius(hi_sup0, mi.rho, d_rho(i), mi.h_kern_min, mi.h_kern_max);
                        const double h2_i = h_sup_i * h_sup_i;
                        MfmBAcc ea = Kokkos::reduction_identity<MfmBAcc>::sum();
                        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_all),
                            [&](const int j, MfmBAcc &loc) {
                                if(j == i) {return;}
                                const MlCfMemberState mj = d_mem(j);
                                if(!mj.is_gas) {return;}
                                double dx = d_pos(j, 0) - xi;
                                double dy = d_pos(j, 1) - yi;
                                double dz = d_pos(j, 2) - zi;
                                ml_cf_wrap_delta(dx, dy, dz, bx, by, bz);
                                const double r2 = dx*dx + dy*dy + dz*dz;
                                if(!(r2 > 1.0e-30 && r2 < h2_i)) {return;}
                                const double r = sqrt(r2);
                                const double w = ml_cf_kernel_W_dev(r, h_sup_i);
                                const double r_dwdr = ml_cf_kernel_dWdr_over_r_dev(r, h_sup_i) * r2;
                                loc.E[0]    += w * dx * dx;
                                loc.E[1]    += w * dx * dy;
                                loc.E[2]    += w * dx * dz;
                                loc.E[3]    += w * dy * dy;
                                loc.E[4]    += w * dy * dz;
                                loc.E[5]    += w * dz * dz;
                                loc.fw[0]   += w * dx;
                                loc.fw[1]   += w * dy;
                                loc.fw[2]   += w * dz;
                                loc.ngb_w   += w;
                                loc.ngb_rdw += r_dwdr;
                            }, ea);
                        Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                            double B[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                            double cond_i = 1.0e9;
                            (void)ml_cf_invert_sym3x3_dev(ea.E, B, cond_i);
                            double fce_i = 0.0;
                            if(cond_i < 1.0e8) {
                                const double ri_c = ml_cf_fmax(1.0e-30, d_rho(i));
                                const double Vi_c = mi.mass / ri_c;
                                const double tr_E = ea.E[0] + ea.E[3] + ea.E[5];
                                const double dx2  = Vi_c * tr_E;
                                if(dx2 > 1.0e-30) {
                                    const double fo0 = 2.0 * Vi_c * (B[0]*ea.fw[0] + B[1]*ea.fw[1] + B[2]*ea.fw[2]);
                                    const double fo1 = 2.0 * Vi_c * (B[1]*ea.fw[0] + B[3]*ea.fw[1] + B[4]*ea.fw[2]);
                                    const double fo2 = 2.0 * Vi_c * (B[2]*ea.fw[0] + B[4]*ea.fw[1] + B[5]*ea.fw[2]);
                                    const double dl  = (fabs(fo0) + fabs(fo1) + fabs(fo2)) / 3.0;
                                    fce_i = dl / (6.0 * dx2);
                                    if(!isfinite(fce_i)) {fce_i = 0.0;}
                                }
                            }
                            /* Exact native DrkernNgbFactor grad-h correction (density_loop.cc:749-769) */
                            const double w0 = ml_cf_kernel_W_dev(0.0, h_sup_i);
                            const double ngb_tot = ea.ngb_w + w0;
                            double drk_fac = 1.0;
                            if(ngb_tot > 1.0e-30) {
                                const double drk_raw = -(3.0 * ngb_tot + ea.ngb_rdw) / (3.0 * ngb_tot);
                                if(drk_raw > -0.9 && isfinite(drk_raw)) {drk_fac = 1.0 / (1.0 + drk_raw);}
                            }
                            if(n_ranks > 1) {
                                for(int q = 0; q < 6; q++) {d_pack(i * 10 + q) = B[q];}
                                d_pack(i * 10 + 6) = cond_i;
                                d_pack(i * 10 + 7) = h_sup_i;
                                d_pack(i * 10 + 8) = fce_i;
                                d_pack(i * 10 + 9) = drk_fac;
                            } else {
                                for(int q = 0; q < 6; q++) {d_mfm_B(i, q) = B[q];}
                                d_mfm_B(i, 6) = cond_i;
                                d_mfm_B(i, 7) = h_sup_i;
                                d_mfm_B(i, 8) = fce_i;
                                d_mfm_B(i, 9) = drk_fac;
                            }
                        });
                    });
            }
                if(n_ranks > 1) {
                    const auto d_sub = Kokkos::subview(d_pack, std::make_pair(0, n_all * 10));
                    const auto h_sub = Kokkos::subview(h_pack, std::make_pair(0, n_all * 10));
                    Kokkos::deep_copy(fg_exec, h_sub, d_sub);
                }
            } catch(...) {
                b_ok = 0;
            }
            if(!fence_and_vote(b_ok)) {return false;}
            if(n_ranks > 1) {
                const auto d_sub = Kokkos::subview(d_pack, std::make_pair(0, n_all * 10));
                const auto h_sub = Kokkos::subview(h_pack, std::make_pair(0, n_all * 10));
                MPI_Allreduce(MPI_IN_PLACE, h_sub.data(), n_all * 10, MPI_DOUBLE, MPI_SUM, comm);
                int bu_ok = 1;
                try {
                    Kokkos::deep_copy(fg_exec, d_sub, h_sub);
                    Kokkos::parallel_for("ml_cf_kdk_unpack_B", Kokkos::RangePolicy<MlCfExecSpace>(fg_exec, 0, n_all),
                        KOKKOS_LAMBDA(const int i) {
                            for(int q = 0; q < 10; q++) {d_mfm_B(i, q) = d_pack(i * 10 + q);}
                        });
                } catch(...) {
                    bu_ok = 0;
                }
                if(!fence_and_vote(bu_ok)) {return false;}
            }

            /* Step A2 (gas pockets): Hopkins (2015) least-squares primitive gradients (rho, P, vx, vy, vz)
             * with exact Barth-Jespersen TVD slope limiting for 2nd-order MUSCL face reconstruction! */
            int g_ok = 1;
            try {
                if(n_ranks > 1) {
                    Kokkos::parallel_for("ml_cf_kdk_zero_Gpack",
                        Kokkos::RangePolicy<MlCfExecSpace>(fg_exec, 0, n_all * 15),
                        KOKKOS_LAMBDA(const int idx) {d_pack(idx) = 0.0;});
                }
                if(n_loc_rows > 0) {
                    Kokkos::parallel_for("ml_cf_kdk_mfm_grad", TeamPol(fg_exec, n_loc_rows, Kokkos::AUTO),
                        KOKKOS_LAMBDA(const TeamMem &tm) {
                            const int i = my_rank + tm.league_rank() * n_ranks;
                        const MlCfMemberState mi = d_mem(i);
                        if(!mi.is_gas || !(d_mfm_B(i, 6) > 0.0 && d_mfm_B(i, 6) < 100.0)) {
                            Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                                if(n_ranks > 1) {
                                    for(int q = 0; q < 15; q++) {d_pack(i * 15 + q) = 0.0;}
                                } else {
                                    for(int q = 0; q < 15; q++) {d_mfm_grad(i, q) = 0.0;}
                                }
                            });
                            return;
                        }
                        const double xi = d_pos(i, 0), yi = d_pos(i, 1), zi = d_pos(i, 2);
                        const double gi = (mi.gamma_eos > 1.0) ? mi.gamma_eos : gam;
                        const double qi[5] = {
                            d_rho(i), (gi - 1.0) * d_rho(i) * d_u(i),
                            d_vel(i, 0), d_vel(i, 1), d_vel(i, 2)
                        };
                        const double h_sup_i = d_mfm_B(i, 7);
                        const double h2_i = h_sup_i * h_sup_i;
                        MfmGradAcc ga = Kokkos::reduction_identity<MfmGradAcc>::sum();
                        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_all),
                            [&](const int j, MfmGradAcc &loc) {
                                if(j == i) {return;}
                                const MlCfMemberState mj = d_mem(j);
                                if(!mj.is_gas) {return;}
                                double dx = d_pos(j, 0) - xi;
                                double dy = d_pos(j, 1) - yi;
                                double dz = d_pos(j, 2) - zi;
                                ml_cf_wrap_delta(dx, dy, dz, bx, by, bz);
                                const double r2 = dx*dx + dy*dy + dz*dz;
                                if(!(r2 > 1.0e-30 && r2 < h2_i)) {return;}
                                const double w = ml_cf_kernel_W_dev(sqrt(r2), h_sup_i);
                                const double gj = (mj.gamma_eos > 1.0) ? mj.gamma_eos : gam;
                                const double qj[5] = {
                                    d_rho(j), (gj - 1.0) * d_rho(j) * d_u(j),
                                    d_vel(j, 0), d_vel(j, 1), d_vel(j, 2)
                                };
                                for(int c = 0; c < 5; c++) {
                                    const double dq = qj[c] - qi[c];
                                    loc.m[c * 3 + 0] += w * dq * dx;
                                    loc.m[c * 3 + 1] += w * dq * dy;
                                    loc.m[c * 3 + 2] += w * dq * dz;
                                    if(qj[c] < loc.qmin[c]) {loc.qmin[c] = qj[c];}
                                    if(qj[c] > loc.qmax[c]) {loc.qmax[c] = qj[c];}
                                }
                            }, ga);
                        const double b00 = d_mfm_B(i, 0), b01 = d_mfm_B(i, 1), b02 = d_mfm_B(i, 2);
                        const double b11 = d_mfm_B(i, 3), b12 = d_mfm_B(i, 4), b22 = d_mfm_B(i, 5);
                        double gr[15];
                        for(int c = 0; c < 5; c++) {
                            const double m0 = ga.m[c*3+0], m1 = ga.m[c*3+1], m2 = ga.m[c*3+2];
                            gr[c*3+0] = b00*m0 + b01*m1 + b02*m2;
                            gr[c*3+1] = b01*m0 + b11*m1 + b12*m2;
                            gr[c*3+2] = b02*m0 + b12*m1 + b22*m2;
                        }
                        double dmin[5], dmax[5];
                        for(int c = 0; c < 5; c++) {
                            const double qlo = (ga.qmin[c] < qi[c]) ? ga.qmin[c] : qi[c];
                            const double qhi = (ga.qmax[c] > qi[c]) ? ga.qmax[c] : qi[c];
                            dmin[c] = qlo - qi[c]; /* <= 0 */
                            dmax[c] = qhi - qi[c]; /* >= 0 */
                        }
                        MfmLimAcc la = Kokkos::reduction_identity<MfmLimAcc>::sum();
                        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_all),
                            [&](const int j, MfmLimAcc &loc) {
                                if(j == i) {return;}
                                const MlCfMemberState mj = d_mem(j);
                                if(!mj.is_gas) {return;}
                                double dx = d_pos(j, 0) - xi;
                                double dy = d_pos(j, 1) - yi;
                                double dz = d_pos(j, 2) - zi;
                                ml_cf_wrap_delta(dx, dy, dz, bx, by, bz);
                                const double r2 = dx*dx + dy*dy + dz*dz;
                                if(!(r2 > 1.0e-30 && r2 < h2_i)) {return;}
                                const double fx = 0.5 * dx, fy = 0.5 * dy, fz = 0.5 * dz;
                                for(int c = 0; c < 5; c++) {
                                    const double df = gr[c*3+0]*fx + gr[c*3+1]*fy + gr[c*3+2]*fz;
                                    double a_c = 1.0;
                                    if(df > 1.0e-30)       {a_c = dmax[c] / df;}
                                    else if(df < -1.0e-30) {a_c = dmin[c] / df;}
                                    if(a_c < 0.0) {a_c = 0.0;}
                                    if(a_c < loc.alpha[c]) {loc.alpha[c] = a_c;}
                                }
                            }, la);
                        Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                            for(int c = 0; c < 5; c++) {
                                const double ac = (la.alpha[c] < 1.0) ? la.alpha[c] : 1.0;
                                for(int d = 0; d < 3; d++) {
                                    const double gv = ac * gr[c*3+d];
                                    const double vf = isfinite(gv) ? gv : 0.0;
                                    if(n_ranks > 1) {d_pack(i * 15 + c*3 + d) = vf;}
                                    else            {d_mfm_grad(i, c*3 + d) = vf;}
                                }
                            }
                        });
                    });
            }
                if(n_ranks > 1) {
                    const auto d_sub = Kokkos::subview(d_pack, std::make_pair(0, n_all * 15));
                    const auto h_sub = Kokkos::subview(h_pack, std::make_pair(0, n_all * 15));
                    Kokkos::deep_copy(fg_exec, h_sub, d_sub);
                }
            } catch(...) {
                g_ok = 0;
            }
            if(!fence_and_vote(g_ok)) {return false;}
            if(n_ranks > 1) {
                const auto d_sub = Kokkos::subview(d_pack, std::make_pair(0, n_all * 15));
                const auto h_sub = Kokkos::subview(h_pack, std::make_pair(0, n_all * 15));
                MPI_Allreduce(MPI_IN_PLACE, h_sub.data(), n_all * 15, MPI_DOUBLE, MPI_SUM, comm);
                int gu_ok = 1;
                try {
                    Kokkos::deep_copy(fg_exec, d_sub, h_sub);
                    Kokkos::parallel_for("ml_cf_kdk_unpack_G", Kokkos::RangePolicy<MlCfExecSpace>(fg_exec, 0, n_all),
                        KOKKOS_LAMBDA(const int i) {
                            for(int q = 0; q < 15; q++) {d_mfm_grad(i, q) = d_pack(i * 15 + q);}
                        });
                } catch(...) {
                    gu_ok = 0;
                }
                if(!fence_and_vote(gu_ok)) {return false;}
            }
        }

        const int stride = subtract_to_ext ? 9 : 6;
        int p_ok = 1;
        try {
            if(n_ranks > 1) {
                Kokkos::parallel_for("ml_cf_kdk_zero_pack",
                    Kokkos::RangePolicy<MlCfExecSpace>(fg_exec, 0, n_all * stride),
                    KOKKOS_LAMBDA(const int idx) {d_pack(idx) = 0.0;});
            }
            if(n_loc_rows > 0) {
                Kokkos::parallel_for("ml_cf_kdk_pair", TeamPol(fg_exec, n_loc_rows, Kokkos::AUTO),
                    KOKKOS_LAMBDA(const TeamMem &tm) {
                        const int i = my_rank + tm.league_rank() * n_ranks;
                    const MlCfMemberState mi = d_mem(i);
                    const double xi = d_pos(i, 0), yi = d_pos(i, 1), zi = d_pos(i, 2);
                    const double vxi = d_vel(i, 0), vyi = d_vel(i, 1), vzi = d_vel(i, 2);
                    double hg_i = 0.0, zi_eff = 0.0;
                    bool c2f_i = false;
                    ml_cf_evolved_grav_soft_and_zeta(mi, subtract_to_ext ? 0.0 : d_rho(i), hg_i, zi_eff, &c2f_i);
                    if(!subtract_to_ext && c2f_i && tm.team_rank() == 0) {d_fail(i) = 1;}
                    const double gi  = (mi.gamma_eos > 1.0) ? mi.gamma_eos : gam;
                    const double ri  = d_rho(i);
                    const double Pi  = mi.is_gas ? ((gi - 1.0) * ri * d_u(i)) : 0.0;
                    const double Vi  = (mi.is_gas && ri > 1.0e-30) ? (mi.mass / ri) : 0.0;
                    const double hi_sup = mi.is_gas ? d_mfm_B(i, 7) : 0.0;
                    const double cnum_i = mi.is_gas ? d_mfm_B(i, 6) : 1.0e9;
                    const double drk_i  = mi.is_gas ? d_mfm_B(i, 9) : 1.0;
                    const double csi_c  = mi.is_gas ? sqrt(gi * Pi / ml_cf_fmax(1.0e-30, ri)) : 0.0;

                    KdkPairAcc pa{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 0.0, 0.0, 0.0};
                    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_all),
                        [&](const int j, KdkPairAcc &loc) {
                            if(j == i) {return;}
                            const MlCfMemberState mj = d_mem(j);
                            double dx_g = d_pos(j, 0) - xi;
                            double dy_g = d_pos(j, 1) - yi;
                            double dz_g = d_pos(j, 2) - zi;
                            double dx_h = dx_g, dy_h = dy_g, dz_h = dz_g;
                            ml_cf_wrap_delta(dx_h, dy_h, dz_h, bx, by, bz);
                            if(grav_per) {dx_g = dx_h; dy_g = dy_h; dz_g = dz_h;}
                            const double r2_g = dx_g*dx_g + dy_g*dy_g + dz_g*dz_g;
                            const double r2_h = dx_h*dx_h + dy_h*dy_h + dz_h*dz_h;
                            if(Gc > 0.0) {
                                double hg_tgt_j_unused = 0.0, hg_src_j = 0.0, zj_eff = 0.0;
                                ml_cf_evolved_grav_soft_and_zeta(mj, subtract_to_ext ? 0.0 : d_rho(j), hg_tgt_j_unused, zj_eff, nullptr, &hg_src_j);
                                const int pbit_j  = (mj.ptype >= 0 && mj.ptype < 31) ? (1 << mj.ptype) : 0;
                                const int sym_avg = ((mi.ags_sym_mask  & pbit_j) != 0) ? 1 : 0;
                                const int use_z   = (((mi.ags_zeta_mask & pbit_j) != 0) && (zi_eff != 0.0 || zj_eff != 0.0)) ? 1 : 0;
                                double wp_dummy = 0.0, fac_accel = 0.0;
                                ml_cf_native_grav_pair_ags_dev(r2_g, hg_i, hg_src_j, mi.mass, mj.mass,
                                                               zi_eff, zj_eff, sym_avg, use_z,
                                                               wp_dummy, fac_accel);
                                const double gfac = Gc * fac_accel;
                                loc.ag[0] += gfac * dx_g; loc.ag[1] += gfac * dy_g; loc.ag[2] += gfac * dz_g;
                            }
                            if(mi.is_gas && mj.is_gas && r2_h > 1.0e-30) {
                                const double hj_sup = d_mfm_B(j, 7);
                                const double hmax = (hi_sup > hj_sup) ? hi_sup : hj_sup;
                                if(r2_h < hmax * hmax) {
                                    const double r = sqrt(r2_h);
                                    const double rj = d_rho(j);
                                    const double Vj = (rj > 1.0e-30) ? (mj.mass / rj) : 0.0;
                                    const double dwk_i = (r < hi_sup) ? (ml_cf_kernel_dWdr_over_r_dev(r, hi_sup) * r) : 0.0;
                                    const double dwk_j = (r < hj_sup) ? (ml_cf_kernel_dWdr_over_r_dev(r, hj_sup) * r) : 0.0;
                                    const double cnum_j = d_mfm_B(j, 6);
                                    const double psize_i = cbrt(ml_cf_fmax(1.0e-30, Vi));
                                    const double psize_j = cbrt(ml_cf_fmax(1.0e-30, Vj));
                                    double Ax = 0.0, Ay = 0.0, Az = 0.0;
                                    double vi_corr = 1.0, vj_corr = 1.0;
#ifdef ML_CF_USE_NATIVE_FACES
                                    /* Exact shared native GIZMO MFM face construction via compute_finitevol_faces_functions.h! */
                                    struct CfFaceCell {
                                        SymmetricTensor2<MyDouble> NV_T;
                                        MyFloat ConditionNumber;
                                    };
                                    struct CfFaceKernel {
                                        Vec3<double> dp;
                                        double r, wk_i, wk_j, dwk_i, dwk_j;
                                    };
                                    CfFaceCell ci_f{}, cj_f{};
                                    ci_f.NV_T[0][0] = d_mfm_B(i,0); ci_f.NV_T[0][1] = ci_f.NV_T[1][0] = d_mfm_B(i,1);
                                    ci_f.NV_T[0][2] = ci_f.NV_T[2][0] = d_mfm_B(i,2); ci_f.NV_T[1][1] = d_mfm_B(i,3);
                                    ci_f.NV_T[1][2] = ci_f.NV_T[2][1] = d_mfm_B(i,4); ci_f.NV_T[2][2] = d_mfm_B(i,5);
                                    ci_f.ConditionNumber = (MyFloat)cnum_i;
                                    cj_f.NV_T[0][0] = d_mfm_B(j,0); cj_f.NV_T[0][1] = cj_f.NV_T[1][0] = d_mfm_B(j,1);
                                    cj_f.NV_T[0][2] = cj_f.NV_T[2][0] = d_mfm_B(j,2); cj_f.NV_T[1][1] = d_mfm_B(j,3);
                                    cj_f.NV_T[1][2] = cj_f.NV_T[2][1] = d_mfm_B(j,4); cj_f.NV_T[2][2] = d_mfm_B(j,5);
                                    cj_f.ConditionNumber = (MyFloat)cnum_j;
                                    CfFaceKernel ck_f{};
                                    ck_f.dp    = Vec3<double>{-dx_h, -dy_h, -dz_h}; /* native convention: x_i - x_j */
                                    ck_f.r     = r;
                                    ck_f.wk_i  = (r < hi_sup) ? ml_cf_kernel_W_dev(r, hi_sup) : 0.0;
                                    ck_f.wk_j  = (r < hj_sup) ? ml_cf_kernel_W_dev(r, hj_sup) : 0.0;
                                    ck_f.dwk_i = dwk_i;
                                    ck_f.dwk_j = dwk_j;
                                    const double cnum_crit2_f = ((double)CONDITION_NUMBER_DANGER) * ((double)CONDITION_NUMBER_DANGER) - cnum_i * cnum_i;
                                    Vec3<double> fav{};
                                    double fan = 0.0;
                                    compute_finitevol_faces(ci_f, cj_f, ck_f, 1.0 / r, r2_h, Vi, Vj,
                                                            psize_i, psize_j, cnum_crit2_f,
                                                            fav, fan, vi_corr, vj_corr);
                                    /* Propagate any failed moment-matrix conditioning (or one-sided zero face)
                                     * straight into the shared native kernel-gradient (RSPH) fallback! */
                                    if(!(fan > 1.0e-30) || cnum_i >= 1.0e8 || cnum_j >= 1.0e8) {
                                        const double fk = kernel_gradient_face_area(ck_f, Vi, Vj, Vi, Vj);
                                        fav = ck_f.dp * fk;
                                        vi_corr = 1.0; vj_corr = 1.0;
                                    }
                                    /* Native Face_Area_Vec points j -> i; negate for CoreFlow i -> j (strictly A_ji = -A_ij) */
                                    Ax = -fav[0]; Ay = -fav[1]; Az = -fav[2];
#else
                                    /* Standalone fallback: antisymmetric Hopkins (2015) MFM face area A_ij (i -> j) */
                                    const int wc_i = (cnum_i > 0.0 && cnum_i < 100.0) ? 1 : 0;
                                    if(r < hi_sup) {
                                        if(wc_i) {
                                            const double wi = Vi * ml_cf_kernel_W_dev(r, hi_sup);
                                            Ax += wi * (d_mfm_B(i, 0)*dx_h + d_mfm_B(i, 1)*dy_h + d_mfm_B(i, 2)*dz_h);
                                            Ay += wi * (d_mfm_B(i, 1)*dx_h + d_mfm_B(i, 3)*dy_h + d_mfm_B(i, 4)*dz_h);
                                            Az += wi * (d_mfm_B(i, 2)*dx_h + d_mfm_B(i, 4)*dy_h + d_mfm_B(i, 5)*dz_h);
                                        } else {
                                            const double ci = -(Vi * Vi) * ml_cf_kernel_dWdr_over_r_dev(r, hi_sup);
                                            Ax += ci * dx_h; Ay += ci * dy_h; Az += ci * dz_h;
                                        }
                                    }
                                    if(r < hj_sup) {
                                        if(cnum_j > 0.0 && cnum_j < 100.0) {
                                            const double wj = Vj * ml_cf_kernel_W_dev(r, hj_sup);
                                            Ax += wj * (d_mfm_B(j, 0)*dx_h + d_mfm_B(j, 1)*dy_h + d_mfm_B(j, 2)*dz_h);
                                            Ay += wj * (d_mfm_B(j, 1)*dx_h + d_mfm_B(j, 3)*dy_h + d_mfm_B(j, 4)*dz_h);
                                            Az += wj * (d_mfm_B(j, 2)*dx_h + d_mfm_B(j, 4)*dy_h + d_mfm_B(j, 5)*dz_h);
                                        } else {
                                            const double cj = -(Vj * Vj) * ml_cf_kernel_dWdr_over_r_dev(r, hj_sup);
                                            Ax += cj * dx_h; Ay += cj * dy_h; Az += cj * dz_h;
                                        }
                                    }
                                    if(Ax*dx_h + Ay*dy_h + Az*dz_h <= 0.0) {
                                        const double cf = -(Vi * Vi) * ml_cf_kernel_dWdr_over_r_dev(r, hi_sup)
                                                          -(Vj * Vj) * ml_cf_kernel_dWdr_over_r_dev(r, hj_sup);
                                        Ax = cf * dx_h; Ay = cf * dy_h; Az = cf * dz_h;
                                    }
#endif
                                    const double gj  = (mj.gamma_eos > 1.0) ? mj.gamma_eos : gam;
                                    const double Pj  = (gj - 1.0) * rj * d_u(j);
                                    const double csj_c = sqrt(gj * Pj / ml_cf_fmax(1.0e-30, rj));
                                    const double dv_cx = d_vel(j, 0) - vxi, dv_cy = d_vel(j, 1) - vyi, dv_cz = d_vel(j, 2) - vzi;
                                    const double vdotr2_phys = (dv_cx * dx_h + dv_cy * dy_h + dv_cz * dz_h) / r;
                                    const double leak_vs_tol = 0.5 * (d_mfm_B(i, 8) + d_mfm_B(j, 8));
                                    /* Shared native MFM pairwise slope-limited face reconstruction at x_f = 0.5*(x_i+x_j)
                                     * matching hydro_core_meshless_functions.h:667-805 bit-for-bit! */
                                    const double fx = 0.5 * dx_h, fy = 0.5 * dy_h, fz = 0.5 * dz_h;
                                    double ri_f = ri, rj_f = rj, Pi_f = Pi, Pj_f = Pj;
                                    double vL_rx = -0.5*dv_cx, vL_ry = -0.5*dv_cy, vL_rz = -0.5*dv_cz;
                                    double vR_rx =  0.5*dv_cx, vR_ry =  0.5*dv_cy, vR_rz =  0.5*dv_cz;
#ifdef ML_CF_USE_NATIVE_RIEMANN
                                    int recon_mode = (leak_vs_tol > 1.0) ? 0 : 1;
#if defined(GALSF) || defined(COOLING)
                                    if(fabs(vdotr2_phys) * UNIT_VEL_IN_KMS > 1000.0) {recon_mode = 0;}
#endif
#if defined(HYDRO_FACE_VOLUME_RECONSTRUCTION_CORRECTION)
                                    if(vi_corr * vj_corr < 0.999) {recon_mode = 0;}
                                    const double ri_rc = ri * vi_corr, Pi_rc = Pi * vi_corr;
                                    const double rj_rc = rj * vj_corr, Pj_rc = Pj * vj_corr;
#else
                                    const double ri_rc = ri, Pi_rc = Pi;
                                    const double rj_rc = rj, Pj_rc = Pj;
#endif
                                    double dist_i[3] = { fx,  fy,  fz};
                                    double dist_j[3] = {-fx, -fy, -fz};
                                    MyFloat gr_i[3] = {(MyFloat)d_mfm_grad(i,0), (MyFloat)d_mfm_grad(i,1), (MyFloat)d_mfm_grad(i,2)};
                                    MyFloat gr_j[3] = {(MyFloat)d_mfm_grad(j,0), (MyFloat)d_mfm_grad(j,1), (MyFloat)d_mfm_grad(j,2)};
                                    MyFloat gp_i[3] = {(MyFloat)d_mfm_grad(i,3), (MyFloat)d_mfm_grad(i,4), (MyFloat)d_mfm_grad(i,5)};
                                    MyFloat gp_j[3] = {(MyFloat)d_mfm_grad(j,3), (MyFloat)d_mfm_grad(j,4), (MyFloat)d_mfm_grad(j,5)};
                                    MyFloat gvxi[3] = {(MyFloat)d_mfm_grad(i,6), (MyFloat)d_mfm_grad(i,7), (MyFloat)d_mfm_grad(i,8)};
                                    MyFloat gvxj[3] = {(MyFloat)d_mfm_grad(j,6), (MyFloat)d_mfm_grad(j,7), (MyFloat)d_mfm_grad(j,8)};
                                    MyFloat gvyi[3] = {(MyFloat)d_mfm_grad(i,9), (MyFloat)d_mfm_grad(i,10),(MyFloat)d_mfm_grad(i,11)};
                                    MyFloat gvyj[3] = {(MyFloat)d_mfm_grad(j,9), (MyFloat)d_mfm_grad(j,10),(MyFloat)d_mfm_grad(j,11)};
                                    MyFloat gvzi[3] = {(MyFloat)d_mfm_grad(i,12),(MyFloat)d_mfm_grad(i,13),(MyFloat)d_mfm_grad(i,14)};
                                    MyFloat gvzj[3] = {(MyFloat)d_mfm_grad(j,12),(MyFloat)d_mfm_grad(j,13),(MyFloat)d_mfm_grad(j,14)};
                                    /* reconstruct_face_states writes cell i into *Q_R and cell j into *Q_L */
                                    reconstruct_face_states(ri_rc, gr_i, rj_rc, gr_j, dist_i, dist_j, &rj_f, &ri_f, recon_mode);
                                    reconstruct_face_states(Pi_rc, gp_i, Pj_rc, gp_j, dist_i, dist_j, &Pj_f, &Pi_f, recon_mode);
                                    reconstruct_face_states(-0.5*dv_cx, gvxi, 0.5*dv_cx, gvxj, dist_i, dist_j, &vR_rx, &vL_rx, recon_mode);
                                    reconstruct_face_states(-0.5*dv_cy, gvyi, 0.5*dv_cy, gvyj, dist_i, dist_j, &vR_ry, &vL_ry, recon_mode);
                                    reconstruct_face_states(-0.5*dv_cz, gvzi, 0.5*dv_cz, gvzj, dist_i, dist_j, &vR_rz, &vL_rz, recon_mode);
#else
                                    ri_f  = ml_cf_clamp(ri + (d_mfm_grad(i,0)*fx + d_mfm_grad(i,1)*fy + d_mfm_grad(i,2)*fz), 0.25*ri, 4.0*ri);
                                    Pi_f  = ml_cf_clamp(Pi + (d_mfm_grad(i,3)*fx + d_mfm_grad(i,4)*fy + d_mfm_grad(i,5)*fz), 0.25*Pi, 4.0*Pi);
                                    rj_f  = ml_cf_clamp(rj - (d_mfm_grad(j,0)*fx + d_mfm_grad(j,1)*fy + d_mfm_grad(j,2)*fz), 0.25*rj, 4.0*rj);
                                    Pj_f  = ml_cf_clamp(Pj - (d_mfm_grad(j,3)*fx + d_mfm_grad(j,4)*fy + d_mfm_grad(j,5)*fz), 0.25*Pj, 4.0*Pj);
                                    vL_rx = -0.5*dv_cx + (d_mfm_grad(i,6)*fx  + d_mfm_grad(i,7)*fy  + d_mfm_grad(i,8)*fz);
                                    vL_ry = -0.5*dv_cy + (d_mfm_grad(i,9)*fx  + d_mfm_grad(i,10)*fy + d_mfm_grad(i,11)*fz);
                                    vL_rz = -0.5*dv_cz + (d_mfm_grad(i,12)*fx + d_mfm_grad(i,13)*fy + d_mfm_grad(i,14)*fz);
                                    vR_rx =  0.5*dv_cx - (d_mfm_grad(j,6)*fx  + d_mfm_grad(j,7)*fy  + d_mfm_grad(j,8)*fz);
                                    vR_ry =  0.5*dv_cy - (d_mfm_grad(j,9)*fx  + d_mfm_grad(j,10)*fy + d_mfm_grad(j,11)*fz);
                                    vR_rz =  0.5*dv_cz - (d_mfm_grad(j,12)*fx + d_mfm_grad(j,13)*fy + d_mfm_grad(j,14)*fz);
#endif
                                    const double csi_f = sqrt(gi * Pi_f / ml_cf_fmax(1.0e-30, ri_f));
                                    const double csj_f = sqrt(gj * Pj_f / ml_cf_fmax(1.0e-30, rj_f));
                                    const double ui_f  = Pi_f / ml_cf_fmax(1.0e-30, (gi - 1.0) * ri_f);
                                    const double uj_f  = Pj_f / ml_cf_fmax(1.0e-30, (gj - 1.0) * rj_f);
                                    /* Enforce evolving native MFM Courant limit (timestep_functions.h:1442):
                                     * if mid-window shock/collapse shrinks psize or boosts vsig past CFL, flag failure
                                     * so the caller automatically doubles substeps (2x -> 4x) or rejects cleanly! */
                                    const double vsig_ij  = csi_c + csj_c - ((vdotr2_phys < 0.0) ? vdotr2_phys : 0.0);
                                    const double psize_ij = (psize_i < psize_j) ? psize_i : psize_j;
                                    if(psize_ij > 1.0e-30 && hdt * vsig_ij > 2.0 * cfl_fac * psize_ij) {
                                        loc.fail += 1.0;
                                    }
                                    const double dwkV2_i = dwk_i * Vi * Vi * drk_i;
                                    const double dwkV2_j = dwk_j * Vj * Vj * d_mfm_B(j, 9);
                                    double ax_p = 0.0, ay_p = 0.0, az_p = 0.0, du_p = 0.0, dlnr_p = 0.0;
                                    if(!ml_cf_mfm_hllc_pair_dev(Ax, Ay, Az,
                                                                dv_cx, dv_cy, dv_cz,
                                                                vL_rx, vL_ry, vL_rz,
                                                                vR_rx, vR_ry, vR_rz,
                                                                mi.mass, ri, rj, Pi, Pj, d_u(i), d_u(j), csi_c, csj_c,
                                                                ri_f, rj_f, Pi_f, Pj_f, ui_f, uj_f, csi_f, csj_f,
                                                                vdotr2_phys, dwkV2_i, dwkV2_j, cnum_i, cnum_j, leak_vs_tol,
                                                                vi_corr, vj_corr,
                                                                ax_p, ay_p, az_p, du_p, dlnr_p)) {
                                        loc.fail += 1.0;
                                    } else {
                                        loc.ap[0] += ax_p; loc.ap[1] += ay_p; loc.ap[2] += az_p;
                                        loc.du    += du_p;
                                        loc.drho  += dlnr_p; /* exact MFM d(ln rho_i)/dt! */
                                    }
                                }
                            }
                        }, pa);

                    Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                        const bool is_b_target = (apply_bndry_hyd != 0) && (mi.is_gas != 0) &&
                                                 (!use_bndry_subset || (mi.is_bndry != 0));
                        if(subtract_to_ext) {
                            const double aex0 = (mi.a_grav[0] - pa.ag[0]) + (is_b_target ? ab0 : 0.0);
                            const double aex1 = (mi.a_grav[1] - pa.ag[1]) + (is_b_target ? ab1 : 0.0);
                            const double aex2 = (mi.a_grav[2] - pa.ag[2]) + (is_b_target ? ab2 : 0.0);
                            const double acc0 = pa.ag[0] + pa.ap[0] + aex0;
                            const double acc1 = pa.ag[1] + pa.ap[1] + aex1;
                            const double acc2 = pa.ag[2] + pa.ap[2] + aex2;
                            if(n_ranks > 1) {
                                d_pack(i * 9 + 0) = aex0; d_pack(i * 9 + 1) = aex1; d_pack(i * 9 + 2) = aex2;
                                d_pack(i * 9 + 3) = acc0; d_pack(i * 9 + 4) = acc1; d_pack(i * 9 + 5) = acc2;
                                d_pack(i * 9 + 6) = pa.du;
                                d_pack(i * 9 + 7) = pa.drho;
                                d_pack(i * 9 + 8) = pa.fail;
                            } else {
                                d_aext(i, 0)   = aex0; d_aext(i, 1) = aex1; d_aext(i, 2) = aex2;
                                d_acc(i, 0)    = acc0; d_acc(i, 1)  = acc1; d_acc(i, 2)  = acc2;
                                d_du_rate(i)   = pa.du;
                                d_drho_rate(i) = pa.drho;
                                if(pa.fail > 0.0) {d_fail(i) = 1;}
                            }
                        } else {
                            const double acc0 = pa.ag[0] + pa.ap[0] + d_aext(i, 0);
                            const double acc1 = pa.ag[1] + pa.ap[1] + d_aext(i, 1);
                            const double acc2 = pa.ag[2] + pa.ap[2] + d_aext(i, 2);
                            if(n_ranks > 1) {
                                d_pack(i * 6 + 0) = acc0; d_pack(i * 6 + 1) = acc1; d_pack(i * 6 + 2) = acc2;
                                d_pack(i * 6 + 3) = pa.du;
                                d_pack(i * 6 + 4) = pa.drho;
                                d_pack(i * 6 + 5) = (pa.fail > 0.0 || c2f_i) ? 1.0 : 0.0;
                            } else {
                                d_acc(i, 0)    = acc0; d_acc(i, 1) = acc1; d_acc(i, 2) = acc2;
                                d_du_rate(i)   = pa.du;
                                d_drho_rate(i) = pa.drho;
                                if(pa.fail > 0.0) {d_fail(i) = 1;}
                            }
                        }
                    });
                });
        }
            if(n_ranks > 1) {
                const auto d_sub = Kokkos::subview(d_pack, std::make_pair(0, n_all * stride));
                const auto h_sub = Kokkos::subview(h_pack, std::make_pair(0, n_all * stride));
                Kokkos::deep_copy(fg_exec, h_sub, d_sub);
            }
        } catch(...) {
            p_ok = 0;
        }
        if(!fence_and_vote(p_ok)) {return false;}
        if(n_ranks > 1) {
            const auto d_sub = Kokkos::subview(d_pack, std::make_pair(0, n_all * stride));
            const auto h_sub = Kokkos::subview(h_pack, std::make_pair(0, n_all * stride));
            MPI_Allreduce(MPI_IN_PLACE, h_sub.data(), n_all * stride, MPI_DOUBLE, MPI_SUM, comm);
            int pu_ok = 1;
            try {
                Kokkos::deep_copy(fg_exec, d_sub, h_sub);
                if(subtract_to_ext) {
                    Kokkos::parallel_for("ml_cf_kdk_unpack_ext", Kokkos::RangePolicy<MlCfExecSpace>(fg_exec, 0, n_all),
                        KOKKOS_LAMBDA(const int i) {
                            d_aext(i, 0)   = d_pack(i * 9 + 0); d_aext(i, 1) = d_pack(i * 9 + 1); d_aext(i, 2) = d_pack(i * 9 + 2);
                            d_acc(i, 0)    = d_pack(i * 9 + 3); d_acc(i, 1)  = d_pack(i * 9 + 4); d_acc(i, 2)  = d_pack(i * 9 + 5);
                            d_du_rate(i)   = d_pack(i * 9 + 6);
                            d_drho_rate(i) = d_pack(i * 9 + 7);
                            if(d_pack(i * 9 + 8) > 0.0) {d_fail(i) = 1;}
                        });
                } else {
                    Kokkos::parallel_for("ml_cf_kdk_unpack_step", Kokkos::RangePolicy<MlCfExecSpace>(fg_exec, 0, n_all),
                        KOKKOS_LAMBDA(const int i) {
                            d_acc(i, 0)    = d_pack(i * 6 + 0); d_acc(i, 1) = d_pack(i * 6 + 1); d_acc(i, 2) = d_pack(i * 6 + 2);
                            d_du_rate(i)   = d_pack(i * 6 + 3);
                            d_drho_rate(i) = d_pack(i * 6 + 4);
                            if(d_pack(i * 6 + 5) > 0.0) {d_fail(i) = 1;}
                        });
                }
            } catch(...) {
                pu_ok = 0;
            }
            if(!fence_and_vote(pu_ok)) {return false;}
        }
        return true;
    };

    /* 2nd-order time-centered Heun-KDK substepper with symmetric Strang-split 2nd-order L-stable
     * log-Richardson cooling (cancels DoCooling's 1st-order backward-Euler local O(dt^2) error via
     * u_R = u_2^2 / u_1 while preserving strict positivity and L-stability, with separate opening
     * and closing half-calls on every substep — never merging non-composing steps!). For gas pockets,
     * opening rates for each subsequent substep are recomputed from the corrected, cooled state. */
    auto apply_substep_cooling = [&](double dt_cool) -> bool {
#if defined(COOLING) && !defined(RADTRANSFER) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(!use_substep_cool || !(dt_cool > 0.0)) {return true;}
        const auto d_u_sub   = Kokkos::subview(d_u,         std::make_pair(0, n_all));
        const auto h_u_sub   = Kokkos::subview(ws.h_kdk_u,  std::make_pair(0, n_all));
        const auto d_r_sub   = Kokkos::subview(d_rho,       std::make_pair(0, n_all));
        const auto h_r_sub   = Kokkos::subview(ws.h_kdk_rho,std::make_pair(0, n_all));
        const auto d_duc_sub = Kokkos::subview(d_duc,       std::make_pair(0, n_all));
        const auto h_duc_sub = Kokkos::subview(ws.h_duc,    std::make_pair(0, n_all));
        int c_ok_loc = 1;
        try {
            Kokkos::deep_copy(fg_exec, h_u_sub, d_u_sub);
            Kokkos::deep_copy(fg_exec, h_r_sub, d_r_sub);
        } catch(...) {
            c_ok_loc = 0;
        }
        if(!fence_and_vote(c_ok_loc)) {return false;}
        const int nlg = (int)cool_pidx.size();
        const double dt_half = 0.5 * dt_cool;
        if(c_ok_loc) {
            for(int g = 0; g < nlg; g++) {
                const int si = cool_si[(size_t)g];
                cool_u_in[(size_t)g]    = std::max(u_min, h_u_sub(si));
                cool_rho_in[(size_t)g]  = std::max(1.0e-30, h_r_sub(si));
                cool_dt_in[(size_t)g]   = dt_cool;
                cool_dt_half[(size_t)g] = dt_half;
            }
        }
        if(c_ok_loc && nlg > 0) {
            /* 2nd-order L-stable log-Richardson implicit cooling built on native DoCooling:
             * 1 full step B(u0, dt) -> u1 AND 2 half steps B(B(u0, dt/2), dt/2) -> u2. */
            if(!ml_cooling_eval_exact_batch(nlg, cool_pidx.data(),
                                            cool_u_in.data(), cool_rho_in.data(),
                                            cool_dt_in.data(), cool_ne.data(),
                                            cool_u1.data(), cool_ne1.data(),
                                            nullptr, nullptr, nullptr) ||
               !ml_cooling_eval_exact_batch(nlg, cool_pidx.data(),
                                            cool_u_in.data(), cool_rho_in.data(),
                                            cool_dt_half.data(), cool_ne.data(),
                                            cool_umid.data(), cool_nemid.data(),
                                            nullptr, nullptr, nullptr) ||
               !ml_cooling_eval_exact_batch(nlg, cool_pidx.data(),
                                            cool_umid.data(), cool_rho_in.data(),
                                            cool_dt_half.data(), cool_nemid.data(),
                                            cool_u2.data(), cool_ne2.data(),
                                            nullptr, nullptr, nullptr)) {
                c_ok_loc = 0;
            } else {
                /* Verify each extrapolated candidate against native GetNetCoolingRate at the same
                 * density (rejecting any stiff equilibrium crossing) and refresh Ne at u_cand! */
                for(int g = 0; g < nlg; g++) {
                    cool_ucand[(size_t)g] = ml_cf_richardson_log_candidate(
                        cool_u_in[(size_t)g], cool_u1[(size_t)g], cool_u2[(size_t)g], u_min);
                }
                if(!ml_cooling_eval_exact_batch(nlg, cool_pidx.data(),
                                                cool_ucand.data(), cool_rho_in.data(),
                                                nullptr, cool_ne2.data(),
                                                nullptr, cool_ne_cand.data(),
                                                cool_rate_cand.data(), nullptr, nullptr,
                                                cool_probe_ok.data())) {
                    c_ok_loc = 0;
                }
            }
        }
        int c_ok_all = c_ok_loc;
        if(comm != MPI_COMM_NULL && n_ranks > 1) {
            MPI_Allreduce(&c_ok_loc, &c_ok_all, 1, MPI_INT, MPI_LAND, comm);
        }
        if(!c_ok_all) {return false;}
        std::fill(cool_u_sync.begin(),  cool_u_sync.end(),  0.0);
        std::fill(cool_du_sync.begin(), cool_du_sync.end(), 0.0);
        for(int g = 0; g < nlg; g++) {
            const int si = cool_si[(size_t)g];
            const double u_old = cool_u_in[(size_t)g];
            double u_new = 0.0, ne_new = 0.0;
            ml_cf_richardson_select_with_probe(u_old, cool_u2[(size_t)g], cool_ucand[(size_t)g],
                                               cool_ne2[(size_t)g], cool_ne_cand[(size_t)g],
                                               cool_rate_cand[(size_t)g], cool_probe_ok[(size_t)g],
                                               u_min, u_new, ne_new);
            const double du_g = u_new - u_old;
            cool_u_sync[(size_t)si]  = u_new;
            cool_du_sync[(size_t)si] = du_g;
            cool_ne[(size_t)g]       = ne_new;
        }
        if(comm != MPI_COMM_NULL && n_ranks > 1) {
            MPI_Allreduce(MPI_IN_PLACE, cool_u_sync.data(),  n_all, MPI_DOUBLE, MPI_SUM, comm);
            MPI_Allreduce(MPI_IN_PLACE, cool_du_sync.data(), n_all, MPI_DOUBLE, MPI_SUM, comm);
        }
        for(int i = 0; i < n_all; i++) {
            if(all_mem[(size_t)i].is_gas) {
                h_u_sub(i)              = std::max(u_min, cool_u_sync[(size_t)i]);
                cool_duc_acc[(size_t)i] += cool_du_sync[(size_t)i];
                h_duc_sub(i)            = cool_duc_acc[(size_t)i];
            } else {
                h_duc_sub(i)            = 0.0;
            }
        }
        int cu_ok = 1;
        try {
            Kokkos::deep_copy(fg_exec, d_u_sub,   h_u_sub);
            Kokkos::deep_copy(fg_exec, d_duc_sub, h_duc_sub);
        } catch(...) {
            cu_ok = 0;
        }
        return fence_and_vote(cu_ok);
#else
        (void)dt_cool;
        return true;
#endif
    };

    const double max_disp  = 0.65 * ml_cf_fmax(1.0e-6, meta.r_cut);
    const double max_disp2 = max_disp * max_disp;
    if(use_substep_cool) {
        if(!apply_substep_cooling(0.5 * hdt)) {return false;}
    }
    if(!compute_internal_accel(true)) {return false;}
    for(int s = 0; s < n_sub; s++) {
        const double t_s     = (double)(s + 1) * hdt;
        const double dcom_s0 = meta.v_com[0] * t_s + 0.5 * meta.a_com[0] * t_s * t_s;
        const double dcom_s1 = meta.v_com[1] * t_s + 0.5 * meta.a_com[1] * t_s * t_s;
        const double dcom_s2 = meta.v_com[2] * t_s + 0.5 * meta.a_com[2] * t_s * t_s;
        int dp_ok = 1;
        try {
            Kokkos::parallel_for("ml_cf_kdk_drift_pred", Kokkos::RangePolicy<MlCfExecSpace>(fg_exec, 0, n_all),
                KOKKOS_LAMBDA(const int i) {
                    const MlCfMemberState mi = d_mem(i);
                    for(int d = 0; d < 3; d++) {
                        const double vh  = d_vel(i, d) + 0.5 * hdt * d_acc(i, d);
                        d_vel_half(i, d) = vh;
                        d_pos(i, d)     += hdt * vh;
                        d_vel(i, d)      = vh + 0.5 * hdt * d_acc(i, d);
                    }
                    double dx_s = (d_pos(i, 0) - mi.x[0]) - dcom_s0;
                    double dy_s = (d_pos(i, 1) - mi.x[1]) - dcom_s1;
                    double dz_s = (d_pos(i, 2) - mi.x[2]) - dcom_s2;
                    ml_cf_wrap_delta(dx_s, dy_s, dz_s, bx, by, bz);
                    if(!isfinite(dx_s) || !isfinite(dy_s) || !isfinite(dz_s) ||
                       (dx_s*dx_s + dy_s*dy_s + dz_s*dz_s > max_disp2)) {
                        d_fail(i) = 1;
                    }
                    if(mi.is_gas) {
                        const double u0   = d_u(i);
                        const double rho0 = d_rho(i);
                        const double du0  = d_du_rate(i);
                        const double dr0  = d_drho_rate(i);
                        d_u_save(i)    = u0;
                        d_rho_save(i)  = rho0;
                        d_du_prev(i)   = du0;
                        d_drho_prev(i) = dr0;
                        const bool is_b_target = (apply_bndry_hyd != 0) && (!use_bndry_subset || (mi.is_bndry != 0));
                        const double lim = 0.5 * u0 / hdt;
                        const double du_cool_sub = use_substep_cool ? 0.0 : (d_duc(i) / (double)n_sub);
                        const double du_b_i = is_b_target ? dub_ext : 0.0;
                        /* Enforce native hydro_toplevel.cc:259 PdV cutoff when kernel radius >= 0.99*MaxKernelRadius */
                        const bool hit_hmax_p = (mi.h_kern_max > 0.0 && d_mfm_B(i, 7) >= 0.99 * mi.h_kern_max);
                        const double du_hyd_p = hit_hmax_p ? 0.0 : (ml_cf_clamp(du0, -lim, lim) + du_b_i);
                        d_u(i)   = ml_cf_fmax(u_min, u0 + hdt * du_hyd_p + du_cool_sub);
                        /* d_drho_rate holds exact MFM log-density rate d(ln rho)/dt (rho0 * exp(dlnr*hdt))!
                         * Never silently clamp away an unstable substep: flag d_fail(i) so caller refines/rejects! */
                        const double dln_r_raw = dr0 * hdt;
                        if(!isfinite(dln_r_raw) || fabs(dln_r_raw) > 0.25 || !isfinite(du0)) {d_fail(i) = 1;}
                        const double dln_r = ml_cf_clamp(dln_r_raw, -0.25, 0.25);
                        d_rho(i) = ml_cf_fmax(1.0e-30, rho0 * exp(dln_r));
                    }
                });
        } catch(...) {
            dp_ok = 0;
        }
        if(!fence_and_vote(dp_ok)) {return false;}
        if(!compute_internal_accel(false)) {return false;}
        int kc_ok = 1;
        try {
            Kokkos::parallel_for("ml_cf_kdk_kick_corr", Kokkos::RangePolicy<MlCfExecSpace>(fg_exec, 0, n_all),
                KOKKOS_LAMBDA(const int i) {
                    const MlCfMemberState mi = d_mem(i);
                    for(int d = 0; d < 3; d++) {
                        d_vel(i, d) = d_vel_half(i, d) + 0.5 * hdt * d_acc(i, d);
                    }
                    if(mi.is_gas) {
                        const double u0      = d_u_save(i);
                        const double rho0    = d_rho_save(i);
                        const double du_mid  = 0.5 * (d_du_prev(i) + d_du_rate(i));
                        /* Exact 2nd-order trapezoidal log-density rate average: 0.5*(dlnr(t0) + dlnr(t1))! */
                        const double dlnr_m  = 0.5 * (d_drho_prev(i) + d_drho_rate(i));
                        const bool is_b_target = (apply_bndry_hyd != 0) && (!use_bndry_subset || (mi.is_bndry != 0));
                        const double lim = 0.5 * u0 / hdt;
                        const double du_cool_sub = use_substep_cool ? 0.0 : (d_duc(i) / (double)n_sub);
                        const double du_b_i = is_b_target ? dub_ext : 0.0;
                        const bool hit_hmax_c = (mi.h_kern_max > 0.0 && d_mfm_B(i, 7) >= 0.99 * mi.h_kern_max);
                        const double du_hyd_c = hit_hmax_c ? 0.0 : (ml_cf_clamp(du_mid, -lim, lim) + du_b_i);
                        d_u(i)   = ml_cf_fmax(u_min, u0 + hdt * du_hyd_c + du_cool_sub);
                        const double dln_r_raw = dlnr_m * hdt;
                        if(!isfinite(dln_r_raw) || fabs(dln_r_raw) > 0.25 || !isfinite(du_mid)) {d_fail(i) = 1;}
                        const double dln_r = ml_cf_clamp(dln_r_raw, -0.25, 0.25);
                        d_rho(i) = ml_cf_fmax(1.0e-30, rho0 * exp(dln_r));
                    }
                });
        } catch(...) {
            kc_ok = 0;
        }
        if(!fence_and_vote(kc_ok)) {return false;}
        /* Closing Strang cooling half-step for substep s (preserved as separate half-call!). */
        if(use_substep_cool) {
            if(!apply_substep_cooling(0.5 * hdt)) {return false;}
        }
        /* For remaining substeps: run opening Strang half-step of substep s+1 and recompute
         * opening hydro/gravity rates from the exact corrected, cooled state (for collisionless
         * pockets d_pos did not change in kick_corr so d_acc is already exact!). */
        if(s + 1 < n_sub) {
            if(use_substep_cool) {
                if(!apply_substep_cooling(0.5 * hdt)) {return false;}
            }
            if(has_gas_pocket) {
                if(!compute_internal_accel(false)) {return false;}
            }
        }
    }

    const double dcom0 = meta.v_com[0] * dt_w + 0.5 * meta.a_com[0] * dt_w * dt_w;
    const double dcom1 = meta.v_com[1] * dt_w + 0.5 * meta.a_com[1] * dt_w * dt_w;
    const double dcom2 = meta.v_com[2] * dt_w + 0.5 * meta.a_com[2] * dt_w * dt_w;
    int loc_any_fail = 0;
    int pack_launch_ok = 1;
    try {
        Kokkos::parallel_for("ml_cf_kdk_pack", Kokkos::RangePolicy<MlCfExecSpace>(fg_exec, 0, n_all),
            KOKKOS_LAMBDA(const int i) {
                const MlCfMemberState mi = d_mem(i);
                MlCfMemberOut o{};
                for(int d = 0; d < 3; d++) {
                    o.x1[d] = d_pos(i, d);
                    o.v1[d] = d_vel(i, d);
                }
                const double du_cool = d_duc(i);
                const double u_final = mi.is_gas ? ml_cf_fmax(u_min, d_u(i)) : 0.0;
                o.u1             = u_final;
                o.rho1           = d_rho(i);
                o.du_cool_signed = du_cool;
                /* Galilean-invariant moving-frame internal displacement gate (invariant under uniform V_boost) */
                double dx = (o.x1[0] - mi.x[0]) - dcom0;
                double dy = (o.x1[1] - mi.x[1]) - dcom1;
                double dz = (o.x1[2] - mi.x[2]) - dcom2;
                ml_cf_wrap_delta(dx, dy, dz, bx, by, bz);
                const double disp2 = dx*dx + dy*dy + dz*dz;
                o.ok = (d_fail(i) == 0 &&
                        isfinite(o.x1[0]) && isfinite(o.x1[1]) && isfinite(o.x1[2]) &&
                        isfinite(o.v1[0]) && isfinite(o.v1[1]) && isfinite(o.v1[2]) &&
                        isfinite(o.u1) && isfinite(o.rho1) && (disp2 <= max_disp * max_disp)) ? 1 : 0;
                d_out(i) = o;
            });
        Kokkos::parallel_reduce("ml_cf_kdk_fail_chk", Kokkos::RangePolicy<MlCfExecSpace>(fg_exec, 0, n_all),
            KOKKOS_LAMBDA(const int i, int &mx) {
                const int f = (d_fail(i) != 0) ? 1 : 0;
                if(f > mx) {mx = f;}
            }, Kokkos::Max<int>(loc_any_fail));
    } catch(...) {
        pack_launch_ok = 0;
        loc_any_fail   = 1;
    }
    if(!fence_and_vote(pack_launch_ok)) {return false;}
    int glob_any_fail = loc_any_fail;
    if(comm != MPI_COMM_NULL && n_ranks > 1) {
        MPI_Allreduce(&loc_any_fail, &glob_any_fail, 1, MPI_INT, MPI_MAX, comm);
    }
#if defined(COOLING) && !defined(RADTRANSFER) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(glob_any_fail == 0 && use_substep_cool && loc_ne_out_opt != nullptr) {
        for(int k = 0; k < n_loc; k++) {loc_ne_out_opt[k] = -1.0;}
        for(size_t g = 0; g < cool_loc_k.size(); g++) {
            loc_ne_out_opt[cool_loc_k[g]] = cool_ne[g];
        }
    }
#endif
    return (glob_any_fail == 0);
}

/* Mode 1 (Neural SO(3)-Equivariant O(1) GPU) & Mode 3 (Zero-Residual O(1) GPU) unified kernel */
ML_CF_NOINLINE
static void ml_cf_propose_o1_gpu_dev(MlCfDevWs &ws, int n_all,
                                     const MlCfPocketMeta &meta, const MlCfScales &sc, double dt_w,
                                     bool use_kin_nn, const MlArchSpec &kin_arch, const double *d_kin_par,
                                     const MlCfNormAux &na_kin,
                                     bool use_th_nn, const MlArchSpec &th_arch, const double *d_th_par,
                                     const MlCfNormAux &na_th)
{
    if(n_all <= 0) {return;}
#ifndef GIZMO_ML_STANDALONE_TEST
    GIZMO_GPU_ENSURE_ALL_FRESH();
#endif
    auto d_mem   = ws.d_mem;
    auto d_ngb   = ws.d_ngb;
    auto d_ubase = ws.d_u_base;
    auto d_duc   = ws.d_duc;
    auto d_out   = ws.d_out;
    const double vc0 = meta.v_com[0], vc1 = meta.v_com[1], vc2 = meta.v_com[2];
    const double dcom0 = meta.v_com[0] * dt_w + 0.5 * meta.a_com[0] * dt_w * dt_w;
    const double dcom1 = meta.v_com[1] * dt_w + 0.5 * meta.a_com[1] * dt_w * dt_w;
    const double dcom2 = meta.v_com[2] * dt_w + 0.5 * meta.a_com[2] * dt_w * dt_w;
    const double bx = meta.box_L[0], by = meta.box_L[1], bz = meta.box_L[2];

    const MlCfExecSpace fg_exec = cf_fg_exec();
    Kokkos::parallel_for("ml_cf_propose_o1", Kokkos::RangePolicy<MlCfExecSpace>(fg_exec, 0, n_all),
        KOKKOS_LAMBDA(const int i) {
            const MlCfMemberState mi = d_mem(i);
            const MlCfNgbSummary  ns = d_ngb(i);
            double e1[3], e2[3], e3[3];
            int frame_rank = 0;
            double sig_x = 0.0, sig_v = 0.0;
            double f_kin[ML_CF_KIN_IN], f_th[ML_CF_TH_IN];
            ml_cf_build_features_dev(mi, ns, meta, sc, dt_w, e1, e2, e3, frame_rank,
                                     sig_x, sig_v, f_kin, f_th);

            /* Direct O(1) dynamically saturated Lagrangian kinematic baseline (SSOT with calibration,
             * bounded for arbitrarily deep multi-hundred-t_dyn super-steps). */
            const double hi_m = ml_cf_member_length(mi);
            double dtk_m = 0.0, x1[3] = {0.0, 0.0, 0.0}, v1[3] = {0.0, 0.0, 0.0};
            ml_cf_kinematic_baseline(mi, sc.v_sc, dt_w, dtk_m, x1, v1);

            double ba[ML_MAX_ONLINE_WIDTH], bb[ML_MAX_ONLINE_WIDTH];
            if(use_kin_nn && d_kin_par != nullptr && frame_rank >= 1) {
                double xn[ML_CF_KIN_IN], yo[ML_CF_KIN_OUT];
                for(int f = 0; f < ML_CF_KIN_IN; f++) {
                    xn[f] = ml_cf_clamp((f_kin[f] - na_kin.in_mid[f]) / na_kin.in_half[f], -4.0, 4.0);
                }
                ml_eval_forward(kin_arch, d_kin_par, nullptr, xn, yo, ba, bb);
                /* Smooth quadratic OOD taper when dt_w extrapolates beyond calibration horizon (1.0 in-range) */
                const double tau_ex_k = ml_cf_fmax(0.0, f_kin[0] - (na_kin.in_mid[0] + na_kin.in_half[0]));
                const double w_ood_k  = 1.0 / (1.0 + 0.5 * tau_ex_k * tau_ex_k);
                double dx_loc[3] = {0.0, 0.0, 0.0};
                double dv_loc[3] = {0.0, 0.0, 0.0};
                for(int d = 0; d < 3; d++) {
                    dx_loc[d] = w_ood_k * ml_cf_clamp(yo[d]     * na_kin.y_scale[d],     -2.0, 2.0);
                    dv_loc[d] = w_ood_k * ml_cf_clamp(yo[3 + d] * na_kin.y_scale[3 + d], -2.0, 2.0);
                }
                if(frame_rank == 1) {
                    /* Rank-1 collinear/radial flow: strictly axial e1 residual for SO(3) equivariance. */
                    dx_loc[1] = dx_loc[2] = 0.0;
                    dv_loc[1] = dv_loc[2] = 0.0;
                }
                double dx_add[3], dv_add[3], dx_add_sq = 0.0, dv_add_sq = 0.0;
                for(int d = 0; d < 3; d++) {
                    dx_add[d] = sig_x * (dx_loc[0] * e1[d] + dx_loc[1] * e2[d] + dx_loc[2] * e3[d]);
                    dv_add[d] = sig_v * (dv_loc[0] * e1[d] + dv_loc[1] * e2[d] + dv_loc[2] * e3[d]);
                    dx_add_sq += dx_add[d] * dx_add[d];
                    dv_add_sq += dv_add[d] * dv_add[d];
                }
                /* Smooth zero-floor OOD position & velocity caps (no discontinuity; vanishes at far OOD
                 * so deep 10+ level jumps never overshoot virial/sound speeds or trip energy conservation). */
                const double vrel_m  = sqrt((mi.v[0]-vc0)*(mi.v[0]-vc0) + (mi.v[1]-vc1)*(mi.v[1]-vc1) + (mi.v[2]-vc2)*(mi.v[2]-vc2));
                const double v_ref_m = ml_cf_fmax(vrel_m, ml_cf_fmax(mi.cs, sc.v_sc));
                const double dx_cap  = 1.50 * w_ood_k * hi_m + 1.0e-12;
                const double dv_cap  = 0.25 * w_ood_k * v_ref_m + 1.0e-12;
                const double dx_fac = (dx_add_sq > dx_cap * dx_cap) ? (dx_cap / sqrt(dx_add_sq)) : 1.0;
                const double dv_fac = (dv_add_sq > dv_cap * dv_cap) ? (dv_cap / sqrt(dv_add_sq)) : 1.0;
                for(int d = 0; d < 3; d++) {
                    x1[d] += dx_fac * dx_add[d];
                    v1[d] += dv_fac * dv_add[d];
                }
            }

            /* Thermodynamics (SSOT baseline u_base + learned multi-step residual; single cooling source). */
            double u1 = 0.0, rho1 = mi.rho, du_cool = d_duc(i);
            if(mi.is_gas) {
                const double div_dt   = ml_cf_clamp(ns.divv * dtk_m, -1.5, 1.5);
                const double u_ad     = ml_cf_thermal_baseline(mi.u, mi.dtu_hyd, dtk_m, meta.u_min);
                const double u_base   = (d_ubase(i) > 0.0) ? ml_cf_fmax(meta.u_min, d_ubase(i)) : u_ad;
                const double rho_base = ml_cf_fmax(1.0e-30, mi.rho) * exp(ml_cf_clamp(-div_dt, -2.0, 2.0));
                double dxi_u = 0.0, dln_rho = 0.0;
                if(use_th_nn && d_th_par != nullptr) {
                    double xt[ML_CF_TH_IN], yt[ML_CF_TH_OUT];
                    for(int f = 0; f < ML_CF_TH_IN; f++) {
                        xt[f] = ml_cf_clamp((f_th[f] - na_th.in_mid[f]) / na_th.in_half[f], -4.0, 4.0);
                    }
                    ml_eval_forward(th_arch, d_th_par, nullptr, xt, yt, ba, bb);
                    const double tau_ex_t = ml_cf_fmax(0.0, f_th[0] - (na_th.in_mid[0] + na_th.in_half[0]));
                    const double w_ood_t  = 1.0 / (1.0 + 0.5 * tau_ex_t * tau_ex_t);
                    /* Smooth zero-floor OOD thermal log-ratio clamp: 0.50 (in-range) -> 0.0 (far OOD) */
                    const double u_lim    = 0.50 * w_ood_t;
                    dxi_u   = ml_cf_clamp(w_ood_t * yt[0] * na_th.y_scale[0], -u_lim, u_lim);
                    dln_rho = ml_cf_clamp(w_ood_t * yt[1] * na_th.y_scale[1], -u_lim, u_lim);
                }
                u1   = ml_cf_fmax(meta.u_min, u_base * exp(dxi_u));
                rho1 = rho_base * exp(ml_cf_clamp(dln_rho, -2.0, 2.0));
            }

            /* Galilean-invariant moving-frame displacement bound: reject internal jumps > 0.65 * r_cut */
            double dx_int = (x1[0] - mi.x[0]) - dcom0;
            double dy_int = (x1[1] - mi.x[1]) - dcom1;
            double dz_int = (x1[2] - mi.x[2]) - dcom2;
            ml_cf_wrap_delta(dx_int, dy_int, dz_int, bx, by, bz);
            const double disp2 = dx_int*dx_int + dy_int*dy_int + dz_int*dz_int;
            const double max_disp = 0.65 * ml_cf_fmax(1.0e-6, meta.r_cut);
            const bool ok_i = isfinite(x1[0]) && isfinite(x1[1]) && isfinite(x1[2]) &&
                              isfinite(v1[0]) && isfinite(v1[1]) && isfinite(v1[2]) &&
                              isfinite(u1) && isfinite(rho1) && (disp2 <= max_disp * max_disp);

            MlCfMemberOut o{};
            for(int d = 0; d < 3; d++) {o.x1[d] = x1[d]; o.v1[d] = v1[d];}
            o.u1 = u1; o.rho1 = rho1; o.du_cool_signed = du_cool;
            o.ok = ok_i ? 1 : 0;
            d_out(i) = o;
        });
}

struct MlCfConsDiag {
    double W_work = 0.0;
    double dE_pre = 0.0;
    double E_ref  = 1.0;
    double alpha  = 0.0;
};

/* Self-contained MPI-sharded GPU TeamPolicy evaluation of path-independent native GIZMO
 * kernel_gravity + AGS potential energy change -(Phi_int(x1,h1)-Phi_int(x0,h0)), exact opening
 * external tidal gravity work & torque (subtracting full native AGS+zeta interior force), and
 * exact MFM Gauss-divergence telescoping boundary hydro energy flux (without injecting non-central
 * interior MFM face torque into dL_ext). Consistent across Modes 1, 2, and 3. */
static bool ml_cf_compute_work_dev(MPI_Comm comm, MlCfDevWs &ws,
                                   const std::vector<MlCfMemberState> &all_mem,
                                   const std::vector<double> &r0_com,
                                   const std::vector<double> &r1_com,
                                   const MlCfPocketMeta &meta, double dt_w,
                                   double &W_work_out, double dL_ext_out[3] = nullptr,
                                   const std::vector<double> *rho1_opt = nullptr)
{
    const int n = (int)all_mem.size();
    W_work_out = 0.0;
    if(dL_ext_out) {dL_ext_out[0] = dL_ext_out[1] = dL_ext_out[2] = 0.0;}
    int my_rank = 0, n_ranks = 1;
    if(comm != MPI_COMM_NULL) {
        MPI_Comm_rank(comm, &my_rank);
        MPI_Comm_size(comm, &n_ranks);
    }
    {
        int ff_loc = g_cf_ctx.fence_faulted ? 1 : 0, ff_any = ff_loc;
        if(comm != MPI_COMM_NULL && n_ranks > 1) {
            MPI_Allreduce(&ff_loc, &ff_any, 1, MPI_INT, MPI_LOR, comm);
        }
        if(ff_any) {g_cf_ctx.fence_faulted = 1; return false;}
    }
    int ws_ok_loc = (n > 0 && ws.ensure((size_t)n)) ? 1 : 0;
    int ws_ok_all = ws_ok_loc;
    if(comm != MPI_COMM_NULL && n_ranks > 1) {
        MPI_Allreduce(&ws_ok_loc, &ws_ok_all, 1, MPI_INT, MPI_LAND, comm);
    }
    if(!ws_ok_all) {return false;}
    auto h_mem = ws.h_mem;
    auto h_r0  = ws.h_r0_rel;
    auto h_r1  = ws.h_r1_rel;
    auto d_h1  = ws.d_work_h1;
    auto h_h1  = ws.h_work_h1;
    int c2f_loc = 0;
    for(int i = 0; i < n; i++) {
        h_mem(i) = all_mem[(size_t)i];
        const double rho1_i = (rho1_opt && (int)rho1_opt->size() >= n) ? (*rho1_opt)[(size_t)i] : 0.0;
        double hg1_tgt_i = 0.0, hg1_src_i = 0.0, z1_unused = 0.0;
        bool c2f_i = false;
        ml_cf_evolved_grav_soft_and_zeta(all_mem[(size_t)i], rho1_i, hg1_tgt_i, z1_unused, &c2f_i, &hg1_src_i);
        if(c2f_i) {c2f_loc = 1;}
        h_h1(i, 0) = hg1_tgt_i;
        h_h1(i, 1) = hg1_src_i;
        for(int d = 0; d < 3; d++) {
            h_r0(i, d) = r0_com[(size_t)i*3u + (size_t)d];
            h_r1(i, d) = r1_com[(size_t)i*3u + (size_t)d];
        }
    }
    int c2f_any = c2f_loc;
    if(comm != MPI_COMM_NULL && n_ranks > 1) {
        MPI_Allreduce(&c2f_loc, &c2f_any, 1, MPI_INT, MPI_LOR, comm);
    }
    if(c2f_any != 0) {return false;}
    const MlCfExecSpace fg_exec = cf_fg_exec();
    int wk_up_ok = 1;
    try {
        Kokkos::deep_copy(fg_exec, ws.d_mem,    h_mem);
        Kokkos::deep_copy(fg_exec, ws.d_r0_rel, h_r0);
        Kokkos::deep_copy(fg_exec, ws.d_r1_rel, h_r1);
        Kokkos::deep_copy(fg_exec, d_h1,        h_h1);
    } catch(...) {
        wk_up_ok = 0;
    }
    int wk_up_f_ok = 1;
    try { fg_exec.fence(); } catch(...) { wk_up_f_ok = 0; }
    int wk_up_f_all = wk_up_f_ok;
    if(comm != MPI_COMM_NULL && n_ranks > 1) {
        MPI_Allreduce(&wk_up_f_ok, &wk_up_f_all, 1, MPI_INT, MPI_LAND, comm);
    }
    if(!wk_up_f_all) {g_cf_ctx.fence_faulted = 1; return false;}
    int wk_up_all = wk_up_ok;
    if(comm != MPI_COMM_NULL && n_ranks > 1) {
        MPI_Allreduce(&wk_up_ok, &wk_up_all, 1, MPI_INT, MPI_LAND, comm);
    }
    if(!wk_up_all) {return false;}

    /* Exact opening self-gravity hash (hoists & reuses O(M^2) opening wp0 + ag_int0 across all
     * proposal retries & Mode 2 1x/2x/4x refinements; remaining endpoint sweep is O(M^2) capped at
     * ML_CF_MAX_MEMBERS=2048 on GPU TeamPolicy and fully charged into proposal overhead/wallclock). */
    uint64_t open_h = 14695981039346656037ULL;
    auto hash_bytes = [&](const void *p, size_t nb) {
        const uint8_t *b = static_cast<const uint8_t *>(p);
        for(size_t k = 0; k < nb; k++) {open_h ^= (uint64_t)b[k]; open_h *= 1099511628211ULL;}
    };
    hash_bytes(&n, sizeof(n));
    hash_bytes(&meta.G_const, sizeof(meta.G_const));
    hash_bytes(&meta.grav_periodic, sizeof(meta.grav_periodic));
    hash_bytes(meta.box_L, sizeof(meta.box_L));
    hash_bytes(r0_com.data(), (size_t)n * 3u * sizeof(double));
    for(int i = 0; i < n; i++) {
        const auto &m = all_mem[(size_t)i];
        hash_bytes(m.x, sizeof(m.x));
        hash_bytes(&m.mass, sizeof(m.mass));
        hash_bytes(&m.h, sizeof(m.h));
        hash_bytes(&m.h_kernel, sizeof(m.h_kernel));
        hash_bytes(&m.h_soft_floor, sizeof(m.h_soft_floor));
        hash_bytes(&m.h_soft_cap, sizeof(m.h_soft_cap));
        hash_bytes(&m.eps_grav, sizeof(m.eps_grav));
        hash_bytes(&m.ags_zeta, sizeof(m.ags_zeta));
        hash_bytes(&m.ptype, sizeof(m.ptype));
        hash_bytes(&m.ags_sym_mask, sizeof(m.ags_sym_mask));
        hash_bytes(&m.ags_zeta_mask, sizeof(m.ags_zeta_mask));
    }
    const int use_open_cache = (ws.open_cache_valid && ws.open_cache_n == n &&
                                ws.open_cache_rank == my_rank && ws.open_cache_nranks == n_ranks &&
                                ws.open_cache_hash == open_h) ? 1 : 0;

    auto d_mem_e   = ws.d_mem;
    auto d_r0_e    = ws.d_r0_rel;
    auto d_r1_e    = ws.d_r1_rel;
    auto d_open_e  = ws.d_open_ag0;
    const double Gc  = meta.G_const;
    const double vc0 = meta.v_com[0], vc1 = meta.v_com[1], vc2 = meta.v_com[2];
    const double ac0 = meta.a_com[0], ac1 = meta.a_com[1], ac2 = meta.a_com[2];
    const double bx = meta.box_L[0], by = meta.box_L[1], bz = meta.box_L[2];
    const int grav_per = (meta.grav_periodic != 0) ? 1 : 0;
    const int has_bndry_collar = (meta.has_bndry_collar != 0) ? 1 : 0;

    using TeamPol = Kokkos::TeamPolicy<MlCfExecSpace>;
    using TeamMem = typename TeamPol::member_type;
    using PairAcc = ml_cf_detail::MlCfPairWorkAcc;
    using WTAcc   = ml_cf_detail::MlCfWorkTorqueAcc;
    WTAcc wt_loc{0.0, {0.0, 0.0, 0.0}};

    const int n_loc_rows = (n > my_rank) ? ((n - my_rank + n_ranks - 1) / n_ranks) : 0;
    int wk_red_ok = 1;
    if(n_loc_rows > 0) {
      try {
        Kokkos::parallel_reduce("ml_cf_grav_work_exact", TeamPol(fg_exec, n_loc_rows, Kokkos::AUTO),
        KOKKOS_LAMBDA(const TeamMem &tm, WTAcc &wt_acc) {
            const int i = my_rank + tm.league_rank() * n_ranks;
            const MlCfMemberState mi = d_mem_e(i);
            const double m_i  = mi.mass;
            double hg_i0 = 0.0, zi0 = 0.0;
            ml_cf_evolved_grav_soft_and_zeta(mi, 0.0, hg_i0, zi0);
            const double hg_i1 = d_h1(i, 0);
            const double x0 = d_r0_e(i, 0), y0 = d_r0_e(i, 1), z0 = d_r0_e(i, 2);
            const double x1 = d_r1_e(i, 0), y1 = d_r1_e(i, 1), z1 = d_r1_e(i, 2);
            double drx = x1 - x0, dry = y1 - y0, drz = z1 - z0;
            ml_cf_wrap_delta(drx, dry, drz, bx, by, bz);

            PairAcc pa{0.0, {0.0, 0.0, 0.0}};
            double wp0_row = 0.0;
            if(Gc > 0.0) {
                if(use_open_cache) {
                    /* Cache hit: reuse hoisted opening (ag_int0, wp0_row); evaluate ONLY endpoint wp1! */
                    double wp1_row = 0.0;
                    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n),
                        [&](const int j, double &lwp1) {
                            if(j == i) {return;}
                            const MlCfMemberState mj = d_mem_e(j);
                            double dx1_g = d_r1_e(j, 0) - x1, dy1_g = d_r1_e(j, 1) - y1, dz1_g = d_r1_e(j, 2) - z1;
                            if(grav_per) {
                                ml_cf_wrap_delta(dx1_g, dy1_g, dz1_g, bx, by, bz);
                            } else if(bx > 0.0 || by > 0.0 || bz > 0.0) {
                                double drjx = d_r1_e(j, 0) - d_r0_e(j, 0);
                                double drjy = d_r1_e(j, 1) - d_r0_e(j, 1);
                                double drjz = d_r1_e(j, 2) - d_r0_e(j, 2);
                                ml_cf_wrap_delta(drjx, drjy, drjz, bx, by, bz);
                                dx1_g = (mj.x[0] + drjx) - (mi.x[0] + drx);
                                dy1_g = (mj.x[1] + drjy) - (mi.x[1] + dry);
                                dz1_g = (mj.x[2] + drjz) - (mi.x[2] + drz);
                            }
                            const double hg_j1_src = d_h1(j, 1);
                            const double r1sq_g = dx1_g*dx1_g + dy1_g*dy1_g + dz1_g*dz1_g;
                            const int pbit_j  = (mj.ptype >= 0 && mj.ptype < 31) ? (1 << mj.ptype) : 0;
                            const int sym_avg = ((mi.ags_sym_mask & pbit_j) != 0) ? 1 : 0;
                            double wp1 = 0.0, fac1 = 0.0;
                            ml_cf_native_grav_pair_ags_dev(r1sq_g, hg_i1, hg_j1_src, m_i, mj.mass,
                                                           0.0, 0.0, sym_avg, 0, wp1, fac1);
                            lwp1 += 0.5 * Gc * m_i * mj.mass * wp1;
                        }, wp1_row);
                    pa.ag_int[0] = d_open_e(i, 0);
                    pa.ag_int[1] = d_open_e(i, 1);
                    pa.ag_int[2] = d_open_e(i, 2);
                    wp0_row      = d_open_e(i, 3);
                    pa.dphi      = wp1_row - wp0_row;
                } else {
                    /* Cache miss: compute opening (ag_int0, wp0_row) AND endpoint wp1, caching opening terms */
                    double wp1_row = 0.0;
                    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n),
                        [&](const int j, PairAcc &loc) {
                            if(j == i) {return;}
                            const MlCfMemberState mj = d_mem_e(j);
                            double dx0_g = d_r0_e(j, 0) - x0, dy0_g = d_r0_e(j, 1) - y0, dz0_g = d_r0_e(j, 2) - z0;
                            if(grav_per) {
                                ml_cf_wrap_delta(dx0_g, dy0_g, dz0_g, bx, by, bz);
                            } else if(bx > 0.0 || by > 0.0 || bz > 0.0) {
                                dx0_g = mj.x[0] - mi.x[0];
                                dy0_g = mj.x[1] - mi.x[1];
                                dz0_g = mj.x[2] - mi.x[2];
                            }
                            double hg_j0_tgt_unused = 0.0, hg_j0_src = 0.0, zj0 = 0.0;
                            ml_cf_evolved_grav_soft_and_zeta(mj, 0.0, hg_j0_tgt_unused, zj0, nullptr, &hg_j0_src);
                            const double r0sq_g = dx0_g*dx0_g + dy0_g*dy0_g + dz0_g*dz0_g;
                            const int pbit_j  = (mj.ptype >= 0 && mj.ptype < 31) ? (1 << mj.ptype) : 0;
                            const int sym_avg = ((mi.ags_sym_mask  & pbit_j) != 0) ? 1 : 0;
                            const int use_z0  = (((mi.ags_zeta_mask & pbit_j) != 0) && (zi0 != 0.0 || zj0 != 0.0)) ? 1 : 0;
                            double wp0 = 0.0, fac0 = 0.0;
                            ml_cf_native_grav_pair_ags_dev(r0sq_g, hg_i0, hg_j0_src, m_i, mj.mass,
                                                           zi0, zj0, sym_avg, use_z0, wp0, fac0);
                            const double gf0 = Gc * fac0;
                            loc.dphi      += 0.5 * Gc * m_i * mj.mass * wp0;
                            loc.ag_int[0] += gf0 * dx0_g;
                            loc.ag_int[1] += gf0 * dy0_g;
                            loc.ag_int[2] += gf0 * dz0_g;
                        }, pa);
                    wp0_row = pa.dphi;
                    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n),
                        [&](const int j, double &lwp1) {
                            if(j == i) {return;}
                            const MlCfMemberState mj = d_mem_e(j);
                            double dx1_g = d_r1_e(j, 0) - x1, dy1_g = d_r1_e(j, 1) - y1, dz1_g = d_r1_e(j, 2) - z1;
                            if(grav_per) {
                                ml_cf_wrap_delta(dx1_g, dy1_g, dz1_g, bx, by, bz);
                            } else if(bx > 0.0 || by > 0.0 || bz > 0.0) {
                                double drjx = d_r1_e(j, 0) - d_r0_e(j, 0);
                                double drjy = d_r1_e(j, 1) - d_r0_e(j, 1);
                                double drjz = d_r1_e(j, 2) - d_r0_e(j, 2);
                                ml_cf_wrap_delta(drjx, drjy, drjz, bx, by, bz);
                                dx1_g = (mj.x[0] + drjx) - (mi.x[0] + drx);
                                dy1_g = (mj.x[1] + drjy) - (mi.x[1] + dry);
                                dz1_g = (mj.x[2] + drjz) - (mi.x[2] + drz);
                            }
                            const double hg_j1_src = d_h1(j, 1);
                            const double r1sq_g = dx1_g*dx1_g + dy1_g*dy1_g + dz1_g*dz1_g;
                            const int pbit_j  = (mj.ptype >= 0 && mj.ptype < 31) ? (1 << mj.ptype) : 0;
                            const int sym_avg = ((mi.ags_sym_mask & pbit_j) != 0) ? 1 : 0;
                            double wp1 = 0.0, fac1 = 0.0;
                            ml_cf_native_grav_pair_ags_dev(r1sq_g, hg_i1, hg_j1_src, m_i, mj.mass,
                                                           0.0, 0.0, sym_avg, 0, wp1, fac1);
                            lwp1 += 0.5 * Gc * m_i * mj.mass * wp1;
                        }, wp1_row);
                    pa.dphi = wp1_row - wp0_row;
                }
            }

            Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                if(!use_open_cache) {
                    d_open_e(i, 0) = pa.ag_int[0];
                    d_open_e(i, 1) = pa.ag_int[1];
                    d_open_e(i, 2) = pa.ag_int[2];
                    d_open_e(i, 3) = wp0_row;
                }
                const double aex = (mi.a_grav[0] - ac0) - pa.ag_int[0];
                const double aey = (mi.a_grav[1] - ac1) - pa.ag_int[1];
                const double aez = (mi.a_grav[2] - ac2) - pa.ag_int[2];
                double w_ext = m_i * (aex * drx + aey * dry + aez * drz);
                /* Exact opening external gravitational tidal torque r0 x a_grav_ext(r0).
                 * Do NOT sum r0 x a_hyd across gas members: on irregular MFM meshes non-central
                 * interior faces have nonzero (r_i - r_j) x F_ij even though F_ij == -F_ji! */
                const double dLx = m_i * (y0 * aez - z0 * aey) * dt_w;
                const double dLy = m_i * (z0 * aex - x0 * aez) * dt_w;
                const double dLz = m_i * (x0 * aey - y0 * aex) * dt_w;
                if(has_bndry_collar && mi.is_gas != 0) {
                    /* Exact MFM Gauss-divergence telescoping across all interior faces in Omega x Omega:
                     * sum_i m_i * (etot_hyd_rate - a_hyd.v_com) == exact COM-frame external boundary power
                     * even when committed P[i].Vel != predicted CellP[i].VelPred! */
                    w_ext += m_i * ml_cf_com_bndry_power_rate(mi, vc0, vc1, vc2) * dt_w;
                }
                wt_acc.w     += (-pa.dphi) + w_ext;
                wt_acc.dL[0] += dLx;
                wt_acc.dL[1] += dLy;
                wt_acc.dL[2] += dLz;
            });
        }, wt_loc);
      } catch(...) {
        wk_red_ok = 0;
      }
    }
    int wk_red_f_ok = 1;
    try { fg_exec.fence(); } catch(...) { wk_red_f_ok = 0; }
    int wk_red_f_all = wk_red_f_ok;
    if(comm != MPI_COMM_NULL && n_ranks > 1) {
        MPI_Allreduce(&wk_red_f_ok, &wk_red_f_all, 1, MPI_INT, MPI_LAND, comm);
    }
    if(!wk_red_f_all) {
        if(!use_open_cache) {ws.open_cache_valid = false;}
        g_cf_ctx.fence_faulted = 1;
        return false;
    }
    int wk_red_all = wk_red_ok;
    if(comm != MPI_COMM_NULL && n_ranks > 1) {
        MPI_Allreduce(&wk_red_ok, &wk_red_all, 1, MPI_INT, MPI_LAND, comm);
    }
    if(!wk_red_all) {
        if(!use_open_cache) {ws.open_cache_valid = false;}
        return false;
    }
    if(!use_open_cache) {
        ws.open_cache_n      = n;
        ws.open_cache_rank   = my_rank;
        ws.open_cache_nranks = n_ranks;
        ws.open_cache_hash   = open_h;
        ws.open_cache_valid  = true;
    }
    double loc4[4] = {wt_loc.w, wt_loc.dL[0], wt_loc.dL[1], wt_loc.dL[2]};
    double tot4[4] = {loc4[0], loc4[1], loc4[2], loc4[3]};
    if(comm != MPI_COMM_NULL && n_ranks > 1) {
        MPI_Allreduce(loc4, tot4, 4, MPI_DOUBLE, MPI_SUM, comm);
    }
    W_work_out = tot4[0];
    if(dL_ext_out) {
        dL_ext_out[0] = tot4[1];
        dL_ext_out[1] = tot4[2];
        dL_ext_out[2] = tot4[3];
    }
    return std::isfinite(tot4[0]) &&
           std::isfinite(tot4[1]) && std::isfinite(tot4[2]) && std::isfinite(tot4[3]);
}

/* Bounded conservation projection on pocket members: preserves COM linear momentum P and
 * internal 3D angular momentum L to roundoff, and applies a mode-aware bounded thermal-slack
 * energy closure (Mode 2: |dE|/E_ref <= 0.02, |alpha| < 0.05; Modes 1/3: |dE|/E_ref <= 0.10,
 * |alpha| < 0.15; fail-closed if exceeded). */
static bool ml_cf_project_bounded_conservation(MPI_Comm comm, MlCfDevWs &ws, int mode,
                                               const std::vector<MlCfMemberState> &all_mem,
                                               const MlCfPocketMeta &meta, double dt_w,
                                               std::vector<MlCfMemberOut> &all_out,
                                               MlCfConsDiag *diag_out = nullptr)
{
    const int n = (int)all_mem.size();
    if(n <= 0) {return false;}
    const double bx = meta.box_L[0], by = meta.box_L[1], bz = meta.box_L[2];
    const double ref0[3] = {meta.x_com[0], meta.x_com[1], meta.x_com[2]};
    const double ref1[3] = {
        meta.x_com[0] + meta.v_com[0] * dt_w + 0.5 * meta.a_com[0] * dt_w * dt_w,
        meta.x_com[1] + meta.v_com[1] * dt_w + 0.5 * meta.a_com[1] * dt_w * dt_w,
        meta.x_com[2] + meta.v_com[2] * dt_w + 0.5 * meta.a_com[2] * dt_w * dt_w
    };

    /* Compute periodic-wrapped opening coordinates relative to ref0, then lift each closing
     * coordinate x1 into its opening image via minimum-image moving-frame displacement so a
     * member crossing +-0.5*box_L from ref0/ref1 NEVER jumps by +-box_L! Uses pre-sized workspace
     * buffers (0 post-check heap allocations) and agrees collectively on endpoint validity,
     * 0.99*MaxKernelRadius cutoff across ALL modes/isolated pockets, and M_tot BEFORE MPI_Allreduce! */
    bool pre_ok_loc = (n > 0) && ws.ensure((size_t)n) && ((int)all_out.size() >= n);
    std::vector<double> &r0_rel = ws.h_proj_r0_rel;
    std::vector<double> &r1_rel = ws.h_proj_r1_rel;
    double M_tot = 0.0;
    double P0[3] = {0,0,0}, P1[3] = {0,0,0}, dX0_m[3] = {0,0,0}, dX1_m[3] = {0,0,0};
    for(int i = 0; i < n && pre_ok_loc; i++) {
        if(!all_out[(size_t)i].ok) {pre_ok_loc = false; break;}
        /* Reject any gas endpoint reaching the native 0.99*MaxKernelRadius PdV cutoff in ANY mode! */
        if(all_mem[(size_t)i].is_gas && all_mem[(size_t)i].h_kern_max > 0.0) {
            const double h_end = ml_cf_evolved_kernel_radius(
                all_mem[(size_t)i].h_kernel, all_mem[(size_t)i].rho, all_out[(size_t)i].rho1,
                all_mem[(size_t)i].h_kern_min, all_mem[(size_t)i].h_kern_max);
            if(!std::isfinite(h_end) || h_end >= 0.99 * all_mem[(size_t)i].h_kern_max) {
                pre_ok_loc = false; break;
            }
        }
        const double m = all_mem[(size_t)i].mass;
        M_tot += m;
        double dx0 = all_mem[(size_t)i].x[0] - ref0[0];
        double dy0 = all_mem[(size_t)i].x[1] - ref0[1];
        double dz0 = all_mem[(size_t)i].x[2] - ref0[2];
        ml_cf_wrap_delta(dx0, dy0, dz0, bx, by, bz);
        double d_int_x = (all_out[(size_t)i].x1[0] - all_mem[(size_t)i].x[0]) - (ref1[0] - ref0[0]);
        double d_int_y = (all_out[(size_t)i].x1[1] - all_mem[(size_t)i].x[1]) - (ref1[1] - ref0[1]);
        double d_int_z = (all_out[(size_t)i].x1[2] - all_mem[(size_t)i].x[2]) - (ref1[2] - ref0[2]);
        ml_cf_wrap_delta(d_int_x, d_int_y, d_int_z, bx, by, bz);
        const double dx1 = dx0 + d_int_x;
        const double dy1 = dy0 + d_int_y;
        const double dz1 = dz0 + d_int_z;
        r0_rel[(size_t)i*3u + 0u] = dx0; r0_rel[(size_t)i*3u + 1u] = dy0; r0_rel[(size_t)i*3u + 2u] = dz0;
        r1_rel[(size_t)i*3u + 0u] = dx1; r1_rel[(size_t)i*3u + 1u] = dy1; r1_rel[(size_t)i*3u + 2u] = dz1;
        dX0_m[0] += m * dx0; dX0_m[1] += m * dy0; dX0_m[2] += m * dz0;
        dX1_m[0] += m * dx1; dX1_m[1] += m * dy1; dX1_m[2] += m * dz1;
        for(int d = 0; d < 3; d++) {
            P0[d] += m * all_mem[(size_t)i].v[d];
            P1[d] += m * all_out[(size_t)i].v1[d];
        }
    }
    if(!(M_tot > 0.0)) {pre_ok_loc = false;}
    int pre_i = pre_ok_loc ? 1 : 0;
    if(comm != MPI_COMM_NULL) {
        int pre_all = 0;
        MPI_Allreduce(&pre_i, &pre_all, 1, MPI_INT, MPI_LAND, comm);
        pre_i = pre_all;
    }
    if(!pre_i) {return false;}

    /* Compute external gravitational+boundary-hydro work W_grav_work and external torque impulse
     * dL_ext (meta.a_com already carries the exact MFM+gravity net COM acceleration via pairwise
     * flux antisymmetry, avoiding any MFM-vs-SPH discretization mismatch on isolated pockets). */
    double W_grav_work = 0.0;
    double dL_ext[3]   = {0.0, 0.0, 0.0};
    {
        std::vector<double> &r0_com = ws.h_proj_r0_com;
        std::vector<double> &r1_com = ws.h_proj_r1_com;
        std::vector<double> &rho1_v = ws.h_proj_rho1;
        for(int i = 0; i < n; i++) {
            rho1_v[(size_t)i] = all_out[(size_t)i].rho1;
            for(int d = 0; d < 3; d++) {
                r0_com[(size_t)i*3u + (size_t)d] = r0_rel[(size_t)i*3u + (size_t)d] - dX0_m[d] / M_tot;
                r1_com[(size_t)i*3u + (size_t)d] = r1_rel[(size_t)i*3u + (size_t)d] - dX1_m[d] / M_tot;
            }
        }
        if(!ml_cf_compute_work_dev(comm, ws, all_mem, r0_com, r1_com, meta, dt_w, W_grav_work, dL_ext, &rho1_v)) {return false;}
    }

    /* 1. Exact linear momentum & COM position closure using exact net COM acceleration meta.a_com */
    double xc0[3], vc0[3], xc1_tgt[3], vc1_tgt[3], vc1_cur[3];
    for(int d = 0; d < 3; d++) {
        xc0[d]     = ref0[d] + dX0_m[d] / M_tot;
        vc0[d]     = P0[d] / M_tot;
        xc1_tgt[d] = xc0[d] + vc0[d] * dt_w + 0.5 * meta.a_com[d] * dt_w * dt_w;
        vc1_tgt[d] = vc0[d] + meta.a_com[d] * dt_w;
        vc1_cur[d] = P1[d] / M_tot;
    }
    for(int i = 0; i < n; i++) {
        for(int d = 0; d < 3; d++) {
            /* Preserve each member's original coordinate image (never teleport by +-box_L across a
             * periodic seam under BOX_PERIODIC + GRAVITY_NOT_PERIODIC, matching ml_cf_compute_work_dev). */
            const double r0c = r0_rel[(size_t)i*3u + (size_t)d] - dX0_m[d] / M_tot;
            const double r1c = r1_rel[(size_t)i*3u + (size_t)d] - dX1_m[d] / M_tot;
            all_out[(size_t)i].x1[d] = all_mem[(size_t)i].x[d] + (r1c - r0c) + (xc1_tgt[d] - xc0[d]);
            all_out[(size_t)i].v1[d] += (vc1_tgt[d] - vc1_cur[d]);
        }
    }

    /* 2. Exact internal 3D angular momentum projection onto L_tgt = L0 + dL_ext via I_ab * dOmega_b = (L_tgt - L1)_a */
    double L0[3] = {0,0,0}, L1[3] = {0,0,0}, L_ref = 0.0;
    double Imat[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    for(int i = 0; i < n; i++) {
        const double m = all_mem[(size_t)i].mass;
        const double r0[3] = {
            r0_rel[(size_t)i*3u + 0u] - dX0_m[0] / M_tot,
            r0_rel[(size_t)i*3u + 1u] - dX0_m[1] / M_tot,
            r0_rel[(size_t)i*3u + 2u] - dX0_m[2] / M_tot
        };
        const double v0[3] = {all_mem[(size_t)i].v[0]-vc0[0], all_mem[(size_t)i].v[1]-vc0[1], all_mem[(size_t)i].v[2]-vc0[2]};
        const double r1[3] = {
            r1_rel[(size_t)i*3u + 0u] - dX1_m[0] / M_tot,
            r1_rel[(size_t)i*3u + 1u] - dX1_m[1] / M_tot,
            r1_rel[(size_t)i*3u + 2u] - dX1_m[2] / M_tot
        };
        const double v1[3] = {all_out[(size_t)i].v1[0]-vc1_tgt[0], all_out[(size_t)i].v1[1]-vc1_tgt[1], all_out[(size_t)i].v1[2]-vc1_tgt[2]};
        const double l0x = m*(r0[1]*v0[2]-r0[2]*v0[1]), l0y = m*(r0[2]*v0[0]-r0[0]*v0[2]), l0z = m*(r0[0]*v0[1]-r0[1]*v0[0]);
        L0[0] += l0x; L0[1] += l0y; L0[2] += l0z;
        L_ref += std::sqrt(l0x*l0x + l0y*l0y + l0z*l0z);
        L1[0] += m*(r1[1]*v1[2]-r1[2]*v1[1]); L1[1] += m*(r1[2]*v1[0]-r1[0]*v1[2]); L1[2] += m*(r1[0]*v1[1]-r1[1]*v1[0]);
        const double r1sq = r1[0]*r1[0] + r1[1]*r1[1] + r1[2]*r1[2];
        for(int a = 0; a < 3; a++) {
            for(int b = 0; b < 3; b++) {
                Imat[a][b] += m * ((a == b ? r1sq : 0.0) - r1[a] * r1[b]);
            }
        }
    }
    /* Enforce exact 3D angular momentum L1 = L0 + dL_grav_ext on closed-boundary pockets
     * (all collisionless pockets and isolated gas pockets). On open-boundary embedded gas pockets,
     * preserve the proposal's own angular momentum L1 without injecting non-central interior MFM
     * face torque (Mode 1 angular momentum is verified directly against native MFM in shadow verify). */
    const bool close_ang_mom = (!meta.has_gas || !meta.has_bndry_collar);
    const double L_tgt[3] = {
        close_ang_mom ? (L0[0] + dL_ext[0]) : L1[0],
        close_ang_mom ? (L0[1] + dL_ext[1]) : L1[1],
        close_ang_mom ? (L0[2] + dL_ext[2]) : L1[2]
    };
    const double dL[3]    = {L_tgt[0] - L1[0], L_tgt[1] - L1[1], L_tgt[2] - L1[2]};
    const double dL_mag   = std::sqrt(dL[0]*dL[0] + dL[1]*dL[1] + dL[2]*dL[2]);
    const double L_ext_m  = std::sqrt(dL_ext[0]*dL_ext[0] + dL_ext[1]*dL_ext[1] + dL_ext[2]*dL_ext[2]);
    const double trI = Imat[0][0] + Imat[1][1] + Imat[2][2];
    const double det = Imat[0][0]*(Imat[1][1]*Imat[2][2] - Imat[1][2]*Imat[2][1])
                     - Imat[0][1]*(Imat[1][0]*Imat[2][2] - Imat[1][2]*Imat[2][0])
                     + Imat[0][2]*(Imat[1][0]*Imat[2][1] - Imat[1][1]*Imat[2][0]);
    const bool have_invI = (trI > 1.0e-30) && (std::fabs(det) > 1.0e-18 * trI * trI * trI);
    double invI[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    if(have_invI) {
        const double inv_det = 1.0 / det;
        invI[0][0] =  (Imat[1][1]*Imat[2][2] - Imat[1][2]*Imat[2][1]) * inv_det;
        invI[0][1] = -(Imat[0][1]*Imat[2][2] - Imat[0][2]*Imat[2][1]) * inv_det;
        invI[0][2] =  (Imat[0][1]*Imat[1][2] - Imat[0][2]*Imat[1][1]) * inv_det;
        invI[1][0] = -(Imat[1][0]*Imat[2][2] - Imat[1][2]*Imat[2][0]) * inv_det;
        invI[1][1] =  (Imat[0][0]*Imat[2][2] - Imat[0][2]*Imat[2][0]) * inv_det;
        invI[1][2] = -(Imat[0][0]*Imat[1][2] - Imat[0][2]*Imat[1][0]) * inv_det;
        invI[2][0] =  (Imat[1][0]*Imat[2][1] - Imat[1][1]*Imat[2][0]) * inv_det;
        invI[2][1] = -(Imat[0][0]*Imat[2][1] - Imat[0][1]*Imat[2][0]) * inv_det;
        invI[2][2] =  (Imat[0][0]*Imat[1][1] - Imat[0][1]*Imat[1][0]) * inv_det;
    }
    if(close_ang_mom && dL_mag > 1.0e-12 * std::max({1.0e-30, L_ref, L_ext_m})) {
        if(!have_invI) {return false;}
        double dw[3];
        for(int a = 0; a < 3; a++) {
            dw[a] = invI[a][0]*dL[0] + invI[a][1]*dL[1] + invI[a][2]*dL[2];
            if(!std::isfinite(dw[a])) {return false;}
        }
        for(int i = 0; i < n; i++) {
            const double r1[3] = {
                r1_rel[(size_t)i*3u + 0u] - dX1_m[0] / M_tot,
                r1_rel[(size_t)i*3u + 1u] - dX1_m[1] / M_tot,
                r1_rel[(size_t)i*3u + 2u] - dX1_m[2] / M_tot
            };
            /* dv = dw x r1 leaves COM linear momentum identically zero! */
            all_out[(size_t)i].v1[0] += dw[1]*r1[2] - dw[2]*r1[1];
            all_out[(size_t)i].v1[1] += dw[2]*r1[0] - dw[0]*r1[2];
            all_out[(size_t)i].v1[2] += dw[0]*r1[1] - dw[1]*r1[0];
        }
    }

    /* 3. Mode-aware bounded total internal energy closure: T_1 + U_1 = T_0 + U_0 + Q_cool + W_ext_tot
     *    Uses orthogonal decomposition v_rel = (omega_L x r1) + v_free where omega_L = I^{-1} L_tgt,
     *    so scaling v_free -> sqrt(1+alpha)*v_free and (u1-u_min) -> (1+alpha)*(u1-u_min) preserves
     *    COM position X, linear momentum P, and angular momentum L_tgt = L0 + dL_ext to roundoff! */
    double omega_L[3] = {0.0, 0.0, 0.0};
    if(have_invI) {
        for(int a = 0; a < 3; a++) {omega_L[a] = invI[a][0]*L_tgt[0] + invI[a][1]*L_tgt[1] + invI[a][2]*L_tgt[2];}
    }

    double E0_tot = 0.0, E1_tot = 0.0, Q_cool = 0.0, gas_slack = 0.0, K1_free = 0.0;
    for(int i = 0; i < n; i++) {
        const double m = all_mem[(size_t)i].mass;
        const double v0[3] = {all_mem[(size_t)i].v[0]-vc0[0], all_mem[(size_t)i].v[1]-vc0[1], all_mem[(size_t)i].v[2]-vc0[2]};
        const double v1[3] = {all_out[(size_t)i].v1[0]-vc1_tgt[0], all_out[(size_t)i].v1[1]-vc1_tgt[1], all_out[(size_t)i].v1[2]-vc1_tgt[2]};
        const double r1[3] = {
            r1_rel[(size_t)i*3u + 0u] - dX1_m[0] / M_tot,
            r1_rel[(size_t)i*3u + 1u] - dX1_m[1] / M_tot,
            r1_rel[(size_t)i*3u + 2u] - dX1_m[2] / M_tot
        };
        const double k0 = 0.5 * m * (v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2]);
        const double k1 = 0.5 * m * (v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2]);
        if(have_invI) {
            const double vf0 = v1[0] - (omega_L[1]*r1[2] - omega_L[2]*r1[1]);
            const double vf1 = v1[1] - (omega_L[2]*r1[0] - omega_L[0]*r1[2]);
            const double vf2 = v1[2] - (omega_L[0]*r1[1] - omega_L[1]*r1[0]);
            K1_free += 0.5 * m * (vf0*vf0 + vf1*vf1 + vf2*vf2);
        }
        E0_tot += k0 + (all_mem[(size_t)i].is_gas ? (m * all_mem[(size_t)i].u) : 0.0);
        E1_tot += k1 + (all_mem[(size_t)i].is_gas ? (m * all_out[(size_t)i].u1) : 0.0);
        if(all_mem[(size_t)i].is_gas) {
            Q_cool    += m * all_out[(size_t)i].du_cool_signed;
            gas_slack += m * std::max(0.0, all_out[(size_t)i].u1 - meta.u_min);
        }
    }
    const double dE    = (E0_tot + Q_cool + W_grav_work) - E1_tot;
    const double E_ref = std::max(1.0e-30, 0.5 * (std::fabs(E0_tot) + std::fabs(E1_tot)));
    /* Open-boundary gas pocket face-resolved cross-boundary torque veto:
     * Uses ONLY native MFM faces with strictly ONE endpoint in the pocket (zero shell-to-interior
     * cancellation!), minus the exact torque applied by uniform boundary acceleration a_b.
     * Fails closed if an open-boundary gas pocket lacks a face-resolved exterior torque measurement! */
    if(meta.has_gas && meta.has_bndry_collar) {
        if(!meta.has_face_torque) {return false;}
        double Fb[3] = {0.0, 0.0, 0.0}, Mb = 0.0, Mg = 0.0;
        int use_bsub = 0;
        for(int i = 0; i < n; i++) {
            const auto &mi = all_mem[(size_t)i];
            if(!mi.is_gas) {continue;}
            Fb[0] += mi.mass * mi.a_hyd[0];
            Fb[1] += mi.mass * mi.a_hyd[1];
            Fb[2] += mi.mass * mi.a_hyd[2];
            Mg    += mi.mass;
            if(mi.is_bndry != 0) {Mb += mi.mass; use_bsub = 1;}
        }
        double tau_app[3] = {0.0, 0.0, 0.0};
        const double Mb_eff = use_bsub ? Mb : Mg;
        if(Mb_eff > 1.0e-30) {
            const double ab[3] = {Fb[0] / Mb_eff, Fb[1] / Mb_eff, Fb[2] / Mb_eff};
            for(int i = 0; i < n; i++) {
                const auto &mi = all_mem[(size_t)i];
                if(!mi.is_gas || (use_bsub && mi.is_bndry == 0)) {continue;}
                const double rx = r0_rel[(size_t)i*3u + 0u] - dX0_m[0] / M_tot;
                const double ry = r0_rel[(size_t)i*3u + 1u] - dX0_m[1] / M_tot;
                const double rz = r0_rel[(size_t)i*3u + 2u] - dX0_m[2] / M_tot;
                tau_app[0] += mi.mass * (ry * ab[2] - rz * ab[1]);
                tau_app[1] += mi.mass * (rz * ab[0] - rx * ab[2]);
                tau_app[2] += mi.mass * (rx * ab[1] - ry * ab[0]);
            }
        }
        const double tau_om[3] = {
            meta.tau_bndry_face[0] - tau_app[0],
            meta.tau_bndry_face[1] - tau_app[1],
            meta.tau_bndry_face[2] - tau_app[2]
        };
        const double dL_bndry_omitted = std::sqrt(tau_om[0]*tau_om[0] + tau_om[1]*tau_om[1] + tau_om[2]*tau_om[2]) * dt_w;
        const double L_scale = std::max(L_ref, std::max(1.0e-30, meta.r_cut * std::sqrt(M_tot * E_ref)));
        const double L_tol   = (mode == 2) ? 0.02 : 0.05;
        if(!std::isfinite(dL_bndry_omitted) || dL_bndry_omitted > L_tol * L_scale) {return false;}
    }
    const double dE_tol    = meta.has_gas ? ((mode == 2) ? 0.02 : 0.10) : ((mode == 2) ? 0.005 : 0.01);
    const double alpha_tol = (mode == 2) ? 0.05 : 0.15;
    double alpha_used = 0.0;
    if(diag_out) {
        diag_out->W_work = W_grav_work;
        diag_out->dE_pre = dE;
        diag_out->E_ref  = E_ref;
        diag_out->alpha  = 0.0;
    }
    if(!std::isfinite(dE) || std::fabs(dE) > dE_tol * E_ref) {return false;}
    auto verify_final_endpoints = [&]() -> bool {
        const double max_disp  = 0.65 * std::max(1.0e-6, meta.r_cut);
        const double max_disp2 = max_disp * max_disp;
        for(int i = 0; i < n; i++) {
            const MlCfMemberOut &o = all_out[(size_t)i];
            for(int d = 0; d < 3; d++) {
                if(!std::isfinite(o.x1[d]) || !std::isfinite(o.v1[d])) {return false;}
            }
            if(all_mem[(size_t)i].is_gas &&
               (!std::isfinite(o.u1) || !(o.u1 >= meta.u_min * (1.0 - 1.0e-12)) ||
                !std::isfinite(o.rho1) || !(o.rho1 > 0.0))) {
                return false;
            }
            /* Unwrapped moving-frame internal displacement bound: matches exact raw (x1 - x0)
             * that feeds pending_chord_vel and GRAVITY_NOT_PERIODIC commits (no hidden +-box_L wrap!). */
            const double dx = (o.x1[0] - all_mem[(size_t)i].x[0]) - (xc1_tgt[0] - xc0[0]);
            const double dy = (o.x1[1] - all_mem[(size_t)i].x[1]) - (xc1_tgt[1] - xc0[1]);
            const double dz = (o.x1[2] - all_mem[(size_t)i].x[2]) - (xc1_tgt[2] - xc0[2]);
            if(dx*dx + dy*dy + dz*dz > max_disp2) {return false;}
        }
        return true;
    };

    if(!meta.has_gas) {
        /* Pure collisionless pockets: strict tight gate (0.5% Mode 2, 1% Modes 1/3), ZERO velocity
         * thermostatting, and report signed dE/E_ref (caller tracks signed + quadratic drift budget). */
        if(!verify_final_endpoints()) {return false;}
        if(diag_out) {diag_out->alpha = dE / E_ref;}
        return true;
    }
    if(std::fabs(dE) > 1.0e-12 * E_ref) {
        const double E_reservoir = K1_free + gas_slack;
        if(!(E_reservoir > 1.0e-30) || !((E1_tot + dE) > 0.0)) {return false;}
        const double alpha = dE / E_reservoir;
        if(!std::isfinite(alpha) || std::fabs(alpha) >= alpha_tol || (1.0 + alpha) <= 0.0) {return false;}
        alpha_used = alpha;
        const double s_v = std::sqrt(1.0 + alpha);
        for(int i = 0; i < n; i++) {
            if(have_invI && K1_free > 1.0e-30) {
                const double r1[3] = {
                    r1_rel[(size_t)i*3u + 0u] - dX1_m[0] / M_tot,
                    r1_rel[(size_t)i*3u + 1u] - dX1_m[1] / M_tot,
                    r1_rel[(size_t)i*3u + 2u] - dX1_m[2] / M_tot
                };
                const double vrot[3] = {
                    omega_L[1]*r1[2] - omega_L[2]*r1[1],
                    omega_L[2]*r1[0] - omega_L[0]*r1[2],
                    omega_L[0]*r1[1] - omega_L[1]*r1[0]
                };
                for(int d = 0; d < 3; d++) {
                    const double vf = (all_out[(size_t)i].v1[d] - vc1_tgt[d]) - vrot[d];
                    all_out[(size_t)i].v1[d] = vc1_tgt[d] + vrot[d] + s_v * vf;
                }
            }
            if(all_mem[(size_t)i].is_gas) {
                const double sl = std::max(0.0, all_out[(size_t)i].u1 - meta.u_min);
                all_out[(size_t)i].u1 = meta.u_min + sl * (1.0 + alpha);
            }
        }
    }
    if(!verify_final_endpoints()) {return false;}
    if(diag_out) {diag_out->alpha = alpha_used;}
    return true;
}

} /* anonymous namespace */

/* ============================================================================
 * Public Lifecycle, Calibration & Proposal API
 * ============================================================================ */

bool ml_op_core_flow_register_operators(MPI_Comm comm)
{
    (void)comm;
    if(g_cf_ctx.op_kin >= 0 && g_cf_ctx.op_thermo >= 0) {return true;}

    /* 1. cf_kin_3d: 9 -> 16 -> 16 -> 6 (534 params, stride = 16 <= ML_MAX_ONLINE_SAMPLE_STRIDE) */
    MlOperatorSpec sp_k{};
    std::snprintf(sp_k.name, sizeof(sp_k.name), "cf_kin_3d");
    sp_k.n_slots              = ML_CF_MAX_POCKETS;
    sp_k.topology_invariant   = 1;
    sp_k.arch.in_dim          = ML_CF_KIN_IN;
    sp_k.arch.raw_out_dim     = ML_CF_KIN_OUT;
    sp_k.arch.val_target_dim  = ML_CF_KIN_OUT;
    sp_k.arch.grad_target_dim = 0;
    sp_k.arch.head_kind       = ML_HEAD_VECTOR;
    sp_k.arch.n_layers        = 3;
    sp_k.arch.n_aux           = (uint32_t)ML_CF_AUX_COUNT;
    sp_k.arch.layers[0]       = {ML_LAYER_DENSE, ML_CF_KIN_IN, ML_CF_KIN_H,   ML_ACT_TANH,   0, 0, 0, 0};
    sp_k.arch.layers[1]       = {ML_LAYER_DENSE, ML_CF_KIN_H,  ML_CF_KIN_H,   ML_ACT_TANH,   0, 0, 0, 0};
    sp_k.arch.layers[2]       = {ML_LAYER_DENSE, ML_CF_KIN_H,  ML_CF_KIN_OUT, ML_ACT_LINEAR, 0, 0, 0, 0};
    sp_k.loss                 = {ML_LOSS_HUBER_ABS, 0.5, 1.0, 1.0, 0.0};
    sp_k.opt                  = {ML_OPT_ADAM, 0.010, 2.0e-3, 5.0};
    sp_k.gate                 = {0.45, 0.95, 2.50, 0.1, 0.15};

    /* 2. cf_thermo_3d: 10 -> 16 -> 16 -> 2 (482 params, stride = 13 <= 16) */
    MlOperatorSpec sp_t{};
    std::snprintf(sp_t.name, sizeof(sp_t.name), "cf_thermo_3d");
    sp_t.n_slots              = ML_CF_MAX_POCKETS;
    sp_t.topology_invariant   = 1;
    sp_t.arch.in_dim          = ML_CF_TH_IN;
    sp_t.arch.raw_out_dim     = ML_CF_TH_OUT;
    sp_t.arch.val_target_dim  = ML_CF_TH_OUT;
    sp_t.arch.grad_target_dim = 0;
    sp_t.arch.head_kind       = ML_HEAD_VECTOR;
    sp_t.arch.n_layers        = 3;
    sp_t.arch.n_aux           = (uint32_t)ML_CF_AUX_COUNT;
    sp_t.arch.layers[0]       = {ML_LAYER_DENSE, ML_CF_TH_IN, ML_CF_TH_H,   ML_ACT_TANH,   0, 0, 0, 0};
    sp_t.arch.layers[1]       = {ML_LAYER_DENSE, ML_CF_TH_H,  ML_CF_TH_H,   ML_ACT_TANH,   0, 0, 0, 0};
    sp_t.arch.layers[2]       = {ML_LAYER_DENSE, ML_CF_TH_H,  ML_CF_TH_OUT, ML_ACT_LINEAR, 0, 0, 0, 0};
    sp_t.loss                 = {ML_LOSS_HUBER_ABS, 0.5, 0.75, 1.0, 0.0};
    sp_t.opt                  = {ML_OPT_ADAM, 0.010, 2.0e-3, 5.0};
    sp_t.gate                 = {0.45, 0.95, 2.50, 0.1, 0.15};

    g_cf_ctx.op_kin    = ml_engine_register_operator(sp_k, false);
    g_cf_ctx.op_thermo = ml_engine_register_operator(sp_t, false);
    g_cf_ctx.finalized = 0;
    return (g_cf_ctx.op_kin >= 0 && g_cf_ctx.op_thermo >= 0);
}

int ml_op_core_flow_kin_op_id(void)    {return g_cf_ctx.op_kin;}
int ml_op_core_flow_thermo_op_id(void) {return g_cf_ctx.op_thermo;}

void ml_op_core_flow_reset_pocket(int pocket_slot)
{
    if(pocket_slot < 0 || pocket_slot >= ML_CF_MAX_POCKETS) {return;}
    g_cf_ctx.cal[pocket_slot] = MlCfCalSnap{};
}

bool ml_op_core_flow_has_fatal_fence_fault(void)
{
    return (g_cf_ctx.fence_faulted != 0 || g_cf_ctx.ws.alloc_fence_faulted != 0);
}

void ml_op_core_flow_finalize(void)
{
    if(g_cf_ctx.finalized) {return;}
    g_cf_ctx.finalized = 1;
    bool drain_ok = true;
    if(g_cf_ctx.fence_faulted || g_cf_ctx.ws.alloc_fence_faulted) {
        try {
            Kokkos::fence();
        } catch(...) {
            drain_ok = false;
        }
    }
    if(drain_ok) {
        if(g_cf_ctx.retained_l_kin.active) {(void)ml_engine_release_lease_raw(g_cf_ctx.retained_l_kin, nullptr);}
        if(g_cf_ctx.retained_l_th.active)  {(void)ml_engine_release_lease_raw(g_cf_ctx.retained_l_th,  nullptr);}
        g_cf_ctx.fence_faulted = 0;
        g_cf_ctx.ws.alloc_fence_faulted = 0;
        g_cf_ctx.ws.free_all();
    }
    for(int p = 0; p < ML_CF_MAX_POCKETS; p++) {g_cf_ctx.cal[p] = MlCfCalSnap{};}
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    unsigned long long loc_sub = (unsigned long long)g_cf_ctx.stat_async_subs, glob_sub = 0ULL;
    double glob_train_ms = 0.0, glob_eval_ms = 0.0;
    MPI_Allreduce(&loc_sub, &glob_sub, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&g_cf_ctx.stat_train_ms, &glob_train_ms, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&g_cf_ctx.stat_eval_ms,  &glob_eval_ms,  1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if(rank == 0 && (g_cf_ctx.stat_calls > 0ULL || g_cf_ctx.stat_cals > 0ULL || glob_sub > 0ULL)) {
        printf("ML_OP_CORE_FLOW summary: calls=%llu cals=%llu async_sub=%llu train_ms=%.2f eval_ms=%.2f\n",
               (unsigned long long)g_cf_ctx.stat_calls,
               (unsigned long long)g_cf_ctx.stat_cals,
               glob_sub,
               glob_train_ms, glob_eval_ms);
        fflush(stdout);
    }
}

bool ml_op_core_flow_is_ready(int pocket_slot, uint64_t cal_epoch, bool need_thermo)
{
    if(pocket_slot < 0 || pocket_slot >= ML_CF_MAX_POCKETS || g_cf_ctx.op_kin < 0) {return false;}
    MlModelIdentity id_k{};
    MlModelLease l_k{};
    if(!ml_engine_get_published_identity(g_cf_ctx.op_kin, pocket_slot, id_k) || id_k.generation == 0ULL) {return false;}
    if(!ml_engine_acquire_lease_pinned_raw(g_cf_ctx.op_kin, pocket_slot, nullptr, id_k, l_k, true)) {return false;}
    MlCfNormAux na_k{};
    const bool ok_k = ml_cf_unpack_aux(l_k.host_aux, l_k.arch.n_aux, ML_CF_KIN_IN, ML_CF_KIN_OUT, na_k) &&
                      (cal_epoch == 0ULL || na_k.cal_epoch == cal_epoch);
    (void)ml_engine_release_lease_raw(l_k, nullptr);
    if(!ok_k) {return false;}
    if(!need_thermo) {return true;}

    if(g_cf_ctx.op_thermo < 0) {return false;}
    MlModelIdentity id_t{};
    MlModelLease l_t{};
    if(!ml_engine_get_published_identity(g_cf_ctx.op_thermo, pocket_slot, id_t) || id_t.generation == 0ULL) {return false;}
    if(!ml_engine_acquire_lease_pinned_raw(g_cf_ctx.op_thermo, pocket_slot, nullptr, id_t, l_t, true)) {return false;}
    MlCfNormAux na_t{};
    const bool ok_t = ml_cf_unpack_aux(l_t.host_aux, l_t.arch.n_aux, ML_CF_TH_IN, ML_CF_TH_OUT, na_t) &&
                      (cal_epoch == 0ULL || na_t.cal_epoch == cal_epoch);
    (void)ml_engine_release_lease_raw(l_t, nullptr);
    return ok_t;
}

bool ml_op_core_flow_get_published_ids(int pocket_slot, bool need_thermo,
                                       MlModelIdentity &kin_id_out,
                                       MlModelIdentity &th_id_out)
{
    kin_id_out = MlModelIdentity{};
    th_id_out  = MlModelIdentity{};
    if(pocket_slot < 0 || pocket_slot >= ML_CF_MAX_POCKETS || g_cf_ctx.op_kin < 0) {return false;}
    if(!ml_engine_get_published_identity(g_cf_ctx.op_kin, pocket_slot, kin_id_out) || !kin_id_out.is_valid()) {
        return false;
    }
    if(need_thermo) {
        if(g_cf_ctx.op_thermo < 0 ||
           !ml_engine_get_published_identity(g_cf_ctx.op_thermo, pocket_slot, th_id_out) ||
           !th_id_out.is_valid()) {
            return false;
        }
    }
    return true;
}

bool ml_op_core_flow_is_training_inflight(MPI_Comm comm, int pocket_slot)
{
    if(pocket_slot < 0 || pocket_slot >= ML_CF_MAX_POCKETS || g_cf_ctx.op_kin < 0) {return false;}
    int busy_loc = 0, busy_glob = 0;
    MlDagSlotStatus sk{};
    if(ml_engine_dag_get_slot_status(g_cf_ctx.op_kin, pocket_slot, sk) &&
       ml_dag_slot_has_pending_work(sk)) {busy_loc = 1;}
    if(!busy_loc && g_cf_ctx.op_thermo >= 0) {
        MlDagSlotStatus st{};
        if(ml_engine_dag_get_slot_status(g_cf_ctx.op_thermo, pocket_slot, st) &&
           ml_dag_slot_has_pending_work(st)) {busy_loc = 1;}
    }
    MPI_Allreduce(&busy_loc, &busy_glob, 1, MPI_INT, MPI_LOR, comm);
    return (busy_glob != 0);
}

bool ml_op_core_flow_has_active_calibration(int pocket_slot, int64_t *ti_target_out)
{
    if(pocket_slot < 0 || pocket_slot >= ML_CF_MAX_POCKETS) {return false;}
    if(!g_cf_ctx.cal[pocket_slot].active) {return false;}
    if(ti_target_out) {*ti_target_out = g_cf_ctx.cal[pocket_slot].ti_target;}
    return true;
}

const std::vector<MlCfMemberState> *ml_op_core_flow_get_cal_open_all(int pocket_slot)
{
    if(pocket_slot < 0 || pocket_slot >= ML_CF_MAX_POCKETS || !g_cf_ctx.cal[pocket_slot].active) {
        return nullptr;
    }
    return &g_cf_ctx.cal[pocket_slot].open_all;
}

bool ml_op_core_flow_begin_calibration(MPI_Comm comm, int pocket_slot, uint64_t cal_epoch,
                                       int64_t ti_open, int64_t ti_target,
                                       const MlCfPocketMeta &meta,
                                       const MlCfMemberState *loc_members, int n_loc)
{
    if(pocket_slot < 0 || pocket_slot >= ML_CF_MAX_POCKETS || ti_target <= ti_open) {return false;}
    {
        int ff_loc = g_cf_ctx.fence_faulted ? 1 : 0, ff_any = 0;
        MPI_Allreduce(&ff_loc, &ff_any, 1, MPI_INT, MPI_LOR, comm);
        if(ff_any) {g_cf_ctx.fence_faulted = 1; return false;}
    }
    std::vector<MlCfMemberState> all_mem;
    std::vector<double> all_ub, all_duc;
    std::vector<int> loc_map;
    if(!ml_cf_gather_members_sorted(comm, loc_members, n_loc, nullptr, nullptr, all_mem, all_ub, all_duc, loc_map)) {
        return false;
    }
    const int n_all = (int)all_mem.size();
    /* Stage workspace, spatial hash grid, GPU neighbor summaries, and open_ngb collectively
     * BEFORE marking cs.active=true; confirm fg_exec.fence() BEFORE reading h_ngb so async D2H
     * completes cleanly without stalling Engine 1's background training stream! */
    const MlCfExecSpace fg_exec = cf_fg_exec();
    std::vector<MlCfNgbSummary> staged_ngb;
    MlCfScales staged_scales{};
    int prep_ok = 0;
    try {
        if(g_cf_ctx.ws.ensure((size_t)n_all)) {
            const MlCfGridParams gp = ml_cf_build_grid_and_upload(g_cf_ctx.ws, all_mem, meta);
            ml_cf_compute_ngb_summaries_dev(g_cf_ctx.ws, n_all, gp, meta);
            Kokkos::deep_copy(fg_exec, g_cf_ctx.ws.h_ngb, g_cf_ctx.ws.d_ngb);
            prep_ok = 1;
        }
    } catch(...) {
        prep_ok = 0;
    }
    int prep_f_ok = g_cf_ctx.ws.alloc_fence_faulted ? 0 : 1;
    if(prep_f_ok) {
        try { fg_exec.fence(); } catch(...) { prep_f_ok = 0; }
    }
    int prep_f_all = 0;
    MPI_Allreduce(&prep_f_ok, &prep_f_all, 1, MPI_INT, MPI_LAND, comm);
    if(!prep_f_all) {
        g_cf_ctx.fence_faulted = 1;
        return false;
    }
    if(prep_ok) {
        try {
            staged_scales = ml_cf_compute_scales(all_mem, meta);
            staged_ngb.resize((size_t)n_all);
            for(int i = 0; i < n_all; i++) {staged_ngb[(size_t)i] = g_cf_ctx.ws.h_ngb(i);}
        } catch(...) {
            prep_ok = 0;
        }
    }
    int prep_all = 0;
    MPI_Allreduce(&prep_ok, &prep_all, 1, MPI_INT, MPI_LAND, comm);
    if(!prep_all) {return false;}

    MlCfCalSnap &cs = g_cf_ctx.cal[pocket_slot];
    cs.active    = true;
    cs.cal_epoch = cal_epoch;
    cs.ti_open   = ti_open;
    cs.ti_target = ti_target;
    cs.meta      = meta;
    cs.scales    = staged_scales;
    cs.open_all  = std::move(all_mem);
    cs.open_ngb  = std::move(staged_ngb);
    return true;
}

bool ml_op_core_flow_finish_calibration_async(MPI_Comm comm, int pocket_slot,
                                              uint64_t topo_epoch,
                                              double dt_cal_actual,
                                              const MlCfMemberState *loc_end_members, int n_loc_end,
                                              const double *loc_u_base_end)
{
    if(pocket_slot < 0 || pocket_slot >= ML_CF_MAX_POCKETS) {return false;}
    MlCfCalSnap &cs = g_cf_ctx.cal[pocket_slot];
    if(!cs.active || !(dt_cal_actual > 0.0) || !std::isfinite(dt_cal_actual)) {
        cs.active = false;
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<MlCfMemberState> end_all;
    std::vector<double> end_ub, end_duc;
    std::vector<int> loc_map;
    if(!ml_cf_gather_members_sorted(comm, loc_end_members, n_loc_end, loc_u_base_end, nullptr,
                                    end_all, end_ub, end_duc, loc_map)) {
        cs.active = false;
        return false;
    }

    int my_rank = 0, n_ranks = 1;
    MPI_Comm_rank(comm, &my_rank);
    MPI_Comm_size(comm, &n_ranks);
    const int owner = pocket_slot % n_ranks;
    int sub_ok = 1;
    if(g_cf_ctx.op_kin < 0) {
        if(!ml_op_core_flow_register_operators(comm)) {sub_ok = 0;}
    }
    if(sub_ok && (!ml_engine_set_slot_owner(g_cf_ctx.op_kin, pocket_slot, owner) ||
                  !ml_engine_set_slot_owner(g_cf_ctx.op_thermo, pocket_slot, owner))) {
        sub_ok = 0;
    }

    if(sub_ok && my_rank == owner) {
      try {
        /* Build exact key -> end-index lookup */
        struct KeyHash {
            size_t operator()(const MlParticleKey &k) const noexcept {return (size_t)ml_deploy_hash_particle_key(k);}
        };
        std::unordered_map<MlParticleKey, int, KeyHash> end_map;
        end_map.reserve(end_all.size() * 2u);
        for(int j = 0; j < (int)end_all.size(); j++) {end_map[end_all[(size_t)j].key] = j;}

        std::vector<double> kin_X, kin_Y, th_X, th_Y;
        const int n_open = (int)cs.open_all.size();
        int n_gas_open = 0;
        for(int i = 0; i < n_open; i++) {
            if(cs.open_all[(size_t)i].is_gas) {n_gas_open++;}
        }
        const int kin_stride = std::max(1, (n_open + ML_CF_MAX_TEACH - 1) / ML_CF_MAX_TEACH);
        const int gas_stride = std::max(1, (n_gas_open + ML_CF_MAX_TEACH - 1) / ML_CF_MAX_TEACH);
        for(int i = 0, gas_seen = 0; i < n_open; i++) {
            const MlCfMemberState &m0 = cs.open_all[(size_t)i];
            const bool want_kin = ((i % kin_stride) == 0);
            bool want_gas = false;
            if(m0.is_gas) {
                want_gas = ((gas_seen % gas_stride) == 0);
                gas_seen++;
            }
            if(!want_kin && !want_gas) {continue;}
            auto it = end_map.find(m0.key);
            if(it == end_map.end()) {continue;}
            const int j = it->second;
            const MlCfMemberState &m1 = end_all[(size_t)j];
            const MlCfNgbSummary  &ns = cs.open_ngb[(size_t)i];

            double e1[3], e2[3], e3[3], sig_x = 0.0, sig_v = 0.0;
            int frame_rank = 0;
            double f_kin[ML_CF_KIN_IN], f_th[ML_CF_TH_IN];
            ml_cf_build_features_dev(m0, ns, cs.meta, cs.scales, dt_cal_actual,
                                     e1, e2, e3, frame_rank, sig_x, sig_v, f_kin, f_th);

            double dtk_c = 0.0, xb_c[3] = {0.0, 0.0, 0.0}, vb_c[3] = {0.0, 0.0, 0.0};
            ml_cf_kinematic_baseline(m0, cs.scales.v_sc, dt_cal_actual, dtk_c, xb_c, vb_c);
            if(want_kin && frame_rank >= 1) {
                double dx_res[3], dv_res[3];
                for(int d = 0; d < 3; d++) {
                    dx_res[d] = m1.x[d] - xb_c[d];
                    dv_res[d] = m1.v[d] - vb_c[d];
                }
                ml_cf_wrap_delta(dx_res[0], dx_res[1], dx_res[2], cs.meta.box_L[0], cs.meta.box_L[1], cs.meta.box_L[2]);
                double yk[ML_CF_KIN_OUT] = {0.0};
                yk[0] = (dx_res[0]*e1[0] + dx_res[1]*e1[1] + dx_res[2]*e1[2]) / sig_x;
                yk[3] = (dv_res[0]*e1[0] + dv_res[1]*e1[1] + dv_res[2]*e1[2]) / sig_v;
                if(frame_rank >= 2) {
                    yk[1] = (dx_res[0]*e2[0] + dx_res[1]*e2[1] + dx_res[2]*e2[2]) / sig_x;
                    yk[2] = (dx_res[0]*e3[0] + dx_res[1]*e3[1] + dx_res[2]*e3[2]) / sig_x;
                    yk[4] = (dv_res[0]*e2[0] + dv_res[1]*e2[1] + dv_res[2]*e2[2]) / sig_v;
                    yk[5] = (dv_res[0]*e3[0] + dv_res[1]*e3[1] + dv_res[2]*e3[2]) / sig_v;
                }
                bool fin = true;
                for(int o = 0; o < ML_CF_KIN_OUT; o++) {
                    if(!std::isfinite(yk[o]) || std::fabs(yk[o]) > 10.0) {fin = false;}
                }
                if(fin) {
                    for(int f = 0; f < ML_CF_KIN_IN; f++)  {kin_X.push_back(f_kin[f]);}
                    for(int o = 0; o < ML_CF_KIN_OUT; o++) {kin_Y.push_back(ml_cf_clamp(yk[o], -2.0, 2.0));}
                }
            }

            if(want_gas && m0.is_gas && m1.is_gas) {
                /* Skip migrated gas cells lacking a cooling baseline when cooling is enabled
                 * (prevents teaching cooling into the residual on top of deployment's cooled baseline). */
                if(cs.meta.use_cooling && !(end_ub[(size_t)j] > 0.0)) {continue;}
                /* Shared thermal baseline (matches deployment u_base and rho_base). */
                const double div_dt   = ml_cf_clamp(ns.divv * dtk_c, -1.5, 1.5);
                const double u_ad     = ml_cf_thermal_baseline(m0.u, m0.dtu_hyd, dtk_c, cs.meta.u_min);
                const double u_base   = (end_ub[(size_t)j] > 0.0) ? std::max(cs.meta.u_min, end_ub[(size_t)j]) : u_ad;
                const double rho_base = std::max(1.0e-30, m0.rho) * std::exp(ml_cf_clamp(-div_dt, -2.0, 2.0));
                const double u_nat    = std::max(cs.meta.u_min, m1.u);
                const double dxi_u    = std::log(u_nat / u_base);
                const double dln_r    = std::log(std::max(1.0e-30, m1.rho) / rho_base);
                if(std::isfinite(dxi_u) && std::isfinite(dln_r) && std::fabs(dxi_u) < 6.0 && std::fabs(dln_r) < 6.0) {
                    for(int f = 0; f < ML_CF_TH_IN; f++) {th_X.push_back(f_th[f]);}
                    th_Y.push_back(ml_cf_clamp(dxi_u, -2.5, 2.5));
                    th_Y.push_back(ml_cf_clamp(dln_r, -2.5, 2.5));
                }
            }
        }

        auto stage_op = [&](int op_id, int n_in, int n_out,
                            const std::vector<double> &Xr, const std::vector<double> &Yr,
                            MlDagRequest &dreq_out) -> bool {
            const int n_sam = (int)(Yr.size() / (size_t)n_out);
            if(n_sam < 32) {return false;}
            MlCfNormAux na{};
            na.cal_epoch = cs.cal_epoch;
            na.n_in = n_in; na.n_out = n_out;
            for(int f = 0; f < n_in; f++) {
                double lo = Xr[(size_t)f], hi = Xr[(size_t)f];
                for(int s = 1; s < n_sam; s++) {
                    const double v = Xr[(size_t)s * (size_t)n_in + (size_t)f];
                    if(v < lo) {lo = v;}
                    if(v > hi) {hi = v;}
                }
                na.in_mid[f]  = 0.5 * (lo + hi);
                na.in_half[f] = std::max(0.25, 0.5 * (hi - lo));
            }
            for(int o = 0; o < n_out; o++) {
                double s2 = 0.0;
                for(int s = 0; s < n_sam; s++) {
                    const double a = Yr[(size_t)s * (size_t)n_out + (size_t)o];
                    s2 += a * a;
                }
                const double rms = std::sqrt(s2 / (double)n_sam);
                na.y_scale[o] = std::min(1.5, std::max(0.05, 1.5 * rms));
            }
            const int rec_w = n_in + n_out + 1;
            std::vector<double> recs((size_t)n_sam * (size_t)rec_w, 0.0);
            std::vector<uint64_t> keys((size_t)n_sam, 0ULL);
            for(int s = 0; s < n_sam; s++) {
                double *dst = &recs[(size_t)s * (size_t)rec_w];
                for(int f = 0; f < n_in; f++) {
                    dst[f] = ml_cf_clamp((Xr[(size_t)s*(size_t)n_in + (size_t)f] - na.in_mid[f]) / na.in_half[f], -4.0, 4.0);
                }
                for(int o = 0; o < n_out; o++) {
                    dst[n_in + o] = ml_cf_clamp(Yr[(size_t)s*(size_t)n_out + (size_t)o] / na.y_scale[o], -2.0, 2.0);
                }
                dst[n_in + n_out] = 1.0;
                keys[(size_t)s]   = (uint64_t)(s + 1);
            }
            if(!ml_engine_stage_samples_host(op_id, pocket_slot, recs.data(), keys.data(), nullptr, n_sam, false)) {
                return false;
            }
            dreq_out = MlDagRequest{};
            dreq_out.topology_epoch = topo_epoch;
            dreq_out.split_seed     = g_cf_ctx.next_seed++;
            dreq_out.total_steps    = 128;
            dreq_out.quantum_steps  = 16;
            dreq_out.priority       = 3.0;
            dreq_out.warm_start     = 0;
            dreq_out.local_only     = 0;
            dreq_out.n_aux          = (uint32_t)ML_CF_AUX_COUNT;
            ml_cf_pack_aux(na, dreq_out.aux);
            dreq_out.meta.valid          = 1;
            dreq_out.meta.phi_scale      = 1.0;
            dreq_out.meta.ood_max_norm   = 8.0;
            dreq_out.meta.topology_epoch = topo_epoch;
            for(int f = 0; f < n_in; f++) {dreq_out.meta.in_min[f] = -4.0; dreq_out.meta.in_max[f] = 4.0;}
            return true;
        };

        /* Check BOTH kinematic and (when has_gas) thermal row counts AND stage BOTH sample sets
         * BEFORE submitting either DAG job so a thermal staging failure NEVER leaves a half-submitted pair! */
        const int n_kin_sam = (int)(kin_Y.size() / (size_t)ML_CF_KIN_OUT);
        const int n_th_sam  = (int)(th_Y.size()  / (size_t)ML_CF_TH_OUT);
        if(n_kin_sam < 32 || (cs.meta.has_gas && n_th_sam < 32)) {
            sub_ok = 0;
        } else {
            MlDagRequest dreq_kin{}, dreq_th{};
            if(!stage_op(g_cf_ctx.op_kin, ML_CF_KIN_IN, ML_CF_KIN_OUT, kin_X, kin_Y, dreq_kin)) {sub_ok = 0;}
            if(sub_ok && cs.meta.has_gas) {
                if(!stage_op(g_cf_ctx.op_thermo, ML_CF_TH_IN, ML_CF_TH_OUT, th_X, th_Y, dreq_th)) {sub_ok = 0;}
            }
            if(sub_ok) {
                if(ml_engine_dag_submit(g_cf_ctx.op_kin, pocket_slot, dreq_kin) == 0ULL) {sub_ok = 0;}
                if(sub_ok && cs.meta.has_gas) {
                    if(ml_engine_dag_submit(g_cf_ctx.op_thermo, pocket_slot, dreq_th) == 0ULL) {sub_ok = 0;}
                }
            }
        }
        if(sub_ok) {g_cf_ctx.stat_async_subs++;}
      } catch(...) {
        sub_ok = 0;
      }
    }

    int all_sub_ok = 0;
    MPI_Allreduce(&sub_ok, &all_sub_ok, 1, MPI_INT, MPI_LAND, comm);
    cs.active = false;
    g_cf_ctx.stat_cals++;
    g_cf_ctx.stat_train_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return (all_sub_ok != 0);
}

/* Exact 4th-order Makino & Aarseth (1992) Hermite PEC(EC) direct-sum sub-cycler for compact
 * pure-collisionless / tight sink-binary pockets (2..32 members, e.g. STARFORGE HERMITE_INTEGRATION
 * sink binaries). Preserves exact pairwise softened gravity + analytical jerk + smooth far-field
 * background acceleration a_ext = a_grav(0) - a_int(0), achieving <1e-8 energy conservation! */
static bool ml_cf_propose_hermite_fewbody_host(MPI_Comm comm, MlCfDevWs &ws,
                                               const std::vector<MlCfMemberState> &all_mem,
                                               const MlCfPocketMeta &meta,
                                               double dt_w, double dt_min_loc, int mult_cur)
{
    const int n = (int)all_mem.size();
    if(n < 2 || n > 64 || !(dt_w > 0.0) || !std::isfinite(dt_w)) {return false;}
    const double G = meta.G_const;
    const double dt_ref = (dt_min_loc > 0.0 && std::isfinite(dt_min_loc)) ? dt_min_loc : (0.1 * dt_w);
    const int n_sub_raw = (int)std::ceil((dt_w / std::max(1.0e-30, 0.25 * dt_ref)) * (double)std::max(1, mult_cur));
    const int n_sub = std::max(4, std::min(ML_CF_MAX_KDK_REF_SUB, n_sub_raw));
    const double h = dt_w / (double)n_sub;

    std::vector<double> x((size_t)(3 * n), 0.0), v((size_t)(3 * n), 0.0);
    std::vector<double> a((size_t)(3 * n), 0.0), j((size_t)(3 * n), 0.0);
    std::vector<double> a_ext((size_t)(3 * n), 0.0);
    std::vector<double> m((size_t)n, 0.0), eps((size_t)n, 0.0);
    for(int i = 0; i < n; i++) {
        m[(size_t)i] = all_mem[(size_t)i].mass;
        const double ei = (all_mem[(size_t)i].eps_grav > 0.0) ? all_mem[(size_t)i].eps_grav
                        : std::max(1.0e-12, all_mem[(size_t)i].h / 2.8);
        eps[(size_t)i] = ei;
        for(int d = 0; d < 3; d++) {
            x[(size_t)(3 * i + d)] = all_mem[(size_t)i].x[d];
            v[(size_t)(3 * i + d)] = all_mem[(size_t)i].v[d];
        }
    }

    auto eval_int_aj = [&](const std::vector<double> &xp, const std::vector<double> &vp,
                           std::vector<double> &ao, std::vector<double> &jo, bool add_ext) {
        std::fill(ao.begin(), ao.end(), 0.0);
        std::fill(jo.begin(), jo.end(), 0.0);
        for(int i = 0; i < n; i++) {
            double ai0 = add_ext ? a_ext[(size_t)(3 * i + 0)] : 0.0;
            double ai1 = add_ext ? a_ext[(size_t)(3 * i + 1)] : 0.0;
            double ai2 = add_ext ? a_ext[(size_t)(3 * i + 2)] : 0.0;
            double ji0 = 0.0, ji1 = 0.0, ji2 = 0.0;
            const double xi0 = xp[(size_t)(3 * i + 0)], xi1 = xp[(size_t)(3 * i + 1)], xi2 = xp[(size_t)(3 * i + 2)];
            const double vi0 = vp[(size_t)(3 * i + 0)], vi1 = vp[(size_t)(3 * i + 1)], vi2 = vp[(size_t)(3 * i + 2)];
            const double ei  = eps[(size_t)i];
            for(int k = 0; k < n; k++) {
                if(k == i) {continue;}
                double dx = xi0 - xp[(size_t)(3 * k + 0)];
                double dy = xi1 - xp[(size_t)(3 * k + 1)];
                double dz = xi2 - xp[(size_t)(3 * k + 2)];
                if(meta.grav_periodic) {
                    if(meta.box_L[0] > 0.0) {dx -= meta.box_L[0] * std::round(dx / meta.box_L[0]);}
                    if(meta.box_L[1] > 0.0) {dy -= meta.box_L[1] * std::round(dy / meta.box_L[1]);}
                    if(meta.box_L[2] > 0.0) {dz -= meta.box_L[2] * std::round(dz / meta.box_L[2]);}
                }
                const double dvx = vi0 - vp[(size_t)(3 * k + 0)];
                const double dvy = vi1 - vp[(size_t)(3 * k + 1)];
                const double dvz = vi2 - vp[(size_t)(3 * k + 2)];
                const double eij = std::max(ei, eps[(size_t)k]);
                const double s2  = dx*dx + dy*dy + dz*dz + eij*eij;
                const double s   = std::sqrt(s2);
                const double inv_s3 = 1.0 / (s2 * s);
                const double inv_s5 = inv_s3 / s2;
                const double gm  = G * m[(size_t)k];
                const double rv  = dx*dvx + dy*dvy + dz*dvz;
                ai0 -= gm * dx * inv_s3;
                ai1 -= gm * dy * inv_s3;
                ai2 -= gm * dz * inv_s3;
                ji0 -= gm * (dvx * inv_s3 - 3.0 * rv * dx * inv_s5);
                ji1 -= gm * (dvy * inv_s3 - 3.0 * rv * dy * inv_s5);
                ji2 -= gm * (dvz * inv_s3 - 3.0 * rv * dz * inv_s5);
            }
            ao[(size_t)(3 * i + 0)] = ai0; ao[(size_t)(3 * i + 1)] = ai1; ao[(size_t)(3 * i + 2)] = ai2;
            jo[(size_t)(3 * i + 0)] = ji0; jo[(size_t)(3 * i + 1)] = ji1; jo[(size_t)(3 * i + 2)] = ji2;
        }
    };

    /* Compute smooth far-field background acceleration a_ext = a_grav(0) - a_int(0) */
    eval_int_aj(x, v, a, j, false);
    for(int i = 0; i < n; i++) {
        for(int d = 0; d < 3; d++) {
            a_ext[(size_t)(3 * i + d)] = all_mem[(size_t)i].a_grav[d] - a[(size_t)(3 * i + d)];
            a[(size_t)(3 * i + d)]     = all_mem[(size_t)i].a_grav[d];
        }
    }

    std::vector<double> xp((size_t)(3 * n), 0.0), vp((size_t)(3 * n), 0.0);
    std::vector<double> a1((size_t)(3 * n), 0.0), j1((size_t)(3 * n), 0.0);
    const double h2 = h * h, h3 = h2 * h, h4 = h3 * h, h5 = h4 * h;
    for(int st = 0; st < n_sub; st++) {
        for(int q = 0; q < 3 * n; q++) {
            xp[(size_t)q] = x[(size_t)q] + h * v[(size_t)q] + 0.5 * h2 * a[(size_t)q] + (h3 / 6.0) * j[(size_t)q];
            vp[(size_t)q] = v[(size_t)q] + h * a[(size_t)q] + 0.5 * h2 * j[(size_t)q];
        }
        for(int it = 0; it < 2; it++) {
            eval_int_aj(xp, vp, a1, j1, true);
            for(int q = 0; q < 3 * n; q++) {
                const double da = a[(size_t)q] - a1[(size_t)q];
                const double a2 = (-6.0 * da - h * (4.0 * j[(size_t)q] + 2.0 * j1[(size_t)q])) / h2;
                const double a3 = (12.0 * da + 6.0 * h * (j[(size_t)q] + j1[(size_t)q])) / h3;
                const double x_base = x[(size_t)q] + h * v[(size_t)q] + 0.5 * h2 * a[(size_t)q] + (h3 / 6.0) * j[(size_t)q];
                const double v_base = v[(size_t)q] + h * a[(size_t)q] + 0.5 * h2 * j[(size_t)q];
                xp[(size_t)q] = x_base + (h4 / 24.0) * a2 + (h5 / 120.0) * a3;
                vp[(size_t)q] = v_base + (h3 / 6.0)  * a2 + (h4 / 24.0)  * a3;
            }
        }
        x.swap(xp);
        v.swap(vp);
        a.swap(a1);
        j.swap(j1);
    }

    int fin_ok = 1;
    for(int i = 0; i < n; i++) {
        MlCfMemberOut o{};
        for(int d = 0; d < 3; d++) {
            o.x1[d] = x[(size_t)(3 * i + d)];
            o.v1[d] = v[(size_t)(3 * i + d)];
            if(!std::isfinite(o.x1[d]) || !std::isfinite(o.v1[d])) {fin_ok = 0;}
        }
        o.u1             = all_mem[(size_t)i].u;
        o.rho1           = all_mem[(size_t)i].rho;
        o.du_cool_signed = 0.0;
        o.ok             = fin_ok;
        ws.h_out(i)      = o;
    }
    int all_fin = 0;
    MPI_Allreduce(&fin_ok, &all_fin, 1, MPI_INT, MPI_LAND, comm);
    if(!all_fin) {return false;}
    try {
        const MlCfExecSpace fg_exec = cf_fg_exec();
        Kokkos::deep_copy(fg_exec,
            Kokkos::subview(ws.d_out, std::make_pair(0, n)),
            Kokkos::subview(ws.h_out, std::make_pair(0, n)));
        fg_exec.fence();
    } catch(...) {
        g_cf_ctx.fence_faulted = 1;
        return false;
    }
    return true;
}

bool ml_op_core_flow_propose_collective(MPI_Comm comm, int mode,
                                        const MlCfPocketMeta &meta,
                                        double dt_w,
                                        const MlCfMemberState *loc_members, int n_loc,
                                        const double *loc_u_base_opt,
                                        const double *loc_duc_opt,
                                        MlCfMemberOut *loc_out,
                                        double *eval_ms_out,
                                        double *signed_alpha_out,
                                        double *rel_de_out,
                                        int kdk_sub_mult,
                                        const int *loc_pidx_opt,
                                        double *loc_ne_out_opt)
{
    if(signed_alpha_out) {*signed_alpha_out = 0.0;}
    if(rel_de_out)       {*rel_de_out = 0.0;}
    const auto t0 = std::chrono::steady_clock::now();
    /* RAII timer ensures ALL proposal attempts (including rejected/failed calls) are charged. */
    struct PropScopeTimer {
        std::chrono::steady_clock::time_point start;
        double *out_ptr;
        ~PropScopeTimer() {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            g_cf_ctx.stat_eval_ms += ms;
            if(out_ptr) {*out_ptr = ms;}
        }
    } scope_timer{t0, eval_ms_out};
    if(meta.pocket_slot < 0 || meta.pocket_slot >= ML_CF_MAX_POCKETS || !(dt_w >= 0.0) || !std::isfinite(dt_w)) {
        return false;
    }
    {
        int ff_loc = g_cf_ctx.fence_faulted ? 1 : 0, ff_all = 0;
        MPI_Allreduce(&ff_loc, &ff_all, 1, MPI_INT, MPI_LOR, comm);
        if(ff_all) {
            g_cf_ctx.fence_faulted = 1;
            return false;
        }
    }

    std::vector<MlCfMemberState> all_mem;
    std::vector<double> all_ub, all_duc;
    std::vector<int> loc_to_sorted;
    if(!ml_cf_gather_members_sorted(comm, loc_members, n_loc, loc_u_base_opt, loc_duc_opt,
                                    all_mem, all_ub, all_duc, loc_to_sorted)) {
        return false;
    }
    const int n_all = (int)all_mem.size();
    /* Collectively guard workspace ensure, host spatial-hash grid build, and device upload so a
     * rank-local std::bad_alloc NEVER exits early and strands MPI peers on later reductions! */
    MlCfExecSpace fg_exec = cf_fg_exec();
    MlCfGridParams gp{};
    int ws_ok = 0;
    try {
        if(g_cf_ctx.ws.ensure((size_t)n_all)) {
            gp = ml_cf_build_grid_and_upload(g_cf_ctx.ws, all_mem, meta);
            auto h_ub = g_cf_ctx.ws.h_u_base;
            auto h_du = g_cf_ctx.ws.h_duc;
            for(int i = 0; i < n_all; i++) {h_ub(i) = all_ub[(size_t)i]; h_du(i) = all_duc[(size_t)i];}
            Kokkos::deep_copy(fg_exec, g_cf_ctx.ws.d_u_base, h_ub);
            Kokkos::deep_copy(fg_exec, g_cf_ctx.ws.d_duc, h_du);
            ws_ok = 1;
        }
    } catch(...) {
        ws_ok = 0;
    }
    int ws_f_ok = g_cf_ctx.ws.alloc_fence_faulted ? 0 : 1;
    if(ws_f_ok) {
        try {
            fg_exec.fence();
        } catch(...) {
            ws_f_ok = 0;
        }
    }
    int ws_f_all = 0;
    MPI_Allreduce(&ws_f_ok, &ws_f_all, 1, MPI_INT, MPI_LAND, comm);
    if(!ws_f_all) {
        g_cf_ctx.fence_faulted = 1;
        return false;
    }
    int ws_all = 0;
    MPI_Allreduce(&ws_ok, &ws_all, 1, MPI_INT, MPI_LAND, comm);
    if(!ws_all) {return false;}

    if(mode == 2 || (!meta.has_gas && n_all <= 32 && meta.has_hermite_sinks != 0)) {
        /* Compact collisionless / tight sink-binary pockets (2..32 members): exact 4th-order Hermite
         * PEC(EC) sub-cycling (Claude P0-2, STARFORGE HERMITE_INTEGRATION) with <1e-8 energy drift!
         * Larger or gas pockets use the GPU local MFM-HLLC Heun-KDK sub-stepper. */
        double dt_min_loc = 1.0e300;
        for(int i = 0; i < n_all; i++) {
            if(all_mem[(size_t)i].dt_loc > 0.0 && all_mem[(size_t)i].dt_loc < dt_min_loc) {
                dt_min_loc = all_mem[(size_t)i].dt_loc;
            }
        }
        bool kdk_ok = false;
        int mult_cur = std::max(1, kdk_sub_mult);
        if(!meta.has_gas && n_all <= 32 && meta.has_hermite_sinks != 0) {
            kdk_ok = ml_cf_propose_hermite_fewbody_host(comm, g_cf_ctx.ws, all_mem, meta, dt_w, dt_min_loc, mult_cur);
            if(g_cf_ctx.fence_faulted) {return false;}
        } else {
            for(int ref = 0; ref < 3 && !kdk_ok; ref++) {
                kdk_ok = ml_cf_propose_classical_kdk_dev(comm, g_cf_ctx.ws, all_mem, meta, dt_w, dt_min_loc, mult_cur,
                                                         loc_pidx_opt, n_loc, &loc_to_sorted, loc_ne_out_opt);
                if(g_cf_ctx.fence_faulted) {return false;}
                if(!kdk_ok) {mult_cur *= 2;}
            }
        }
        if(!kdk_ok) {return false;}
    } else {
        /* Compute complete-radius SO(3)-invariant neighbor summaries on GPU (launch & fence guarded separately!) */
        int ngb_launch_ok = 1;
        try {
            ml_cf_compute_ngb_summaries_dev(g_cf_ctx.ws, n_all, gp, meta);
        } catch(...) {
            ngb_launch_ok = 0;
        }
        int ngb_fence_ok = 1;
        try {
            fg_exec.fence();
        } catch(...) {
            ngb_fence_ok = 0;
        }
        int ngb_f_all = 0;
        MPI_Allreduce(&ngb_fence_ok, &ngb_f_all, 1, MPI_INT, MPI_LAND, comm);
        if(!ngb_f_all) {
            g_cf_ctx.fence_faulted = 1;
            return false;
        }
        int ngb_all = 0;
        MPI_Allreduce(&ngb_launch_ok, &ngb_all, 1, MPI_INT, MPI_LAND, comm);
        if(!ngb_all) {return false;}
        const MlCfScales sc = ml_cf_compute_scales(all_mem, meta);

        MlModelLease l_kin{}, l_th{};
        MlCfNormAux na_kin{}, na_th{};
        bool use_kin = false, use_th = false;

        if(mode == 1) {
            int k_ok = 0, t_ok = meta.has_gas ? 0 : 1;
            MlModelIdentity idk{}, idt{};
            if(g_cf_ctx.op_kin >= 0 &&
               ml_engine_get_published_identity(g_cf_ctx.op_kin, meta.pocket_slot, idk) &&
               idk.generation > 0ULL &&
               ml_engine_acquire_lease_pinned_raw(g_cf_ctx.op_kin, meta.pocket_slot, &fg_exec, idk, l_kin, false) &&
               l_kin.dev_params != nullptr &&
               ml_cf_unpack_aux(l_kin.host_aux, l_kin.arch.n_aux, ML_CF_KIN_IN, ML_CF_KIN_OUT, na_kin) &&
               (meta.cal_epoch == 0ULL || na_kin.cal_epoch == meta.cal_epoch)) {
                k_ok = 1;
            }
            if(meta.has_gas && g_cf_ctx.op_thermo >= 0 &&
               ml_engine_get_published_identity(g_cf_ctx.op_thermo, meta.pocket_slot, idt) &&
               idt.generation > 0ULL &&
               ml_engine_acquire_lease_pinned_raw(g_cf_ctx.op_thermo, meta.pocket_slot, &fg_exec, idt, l_th, false) &&
               l_th.dev_params != nullptr &&
               ml_cf_unpack_aux(l_th.host_aux, l_th.arch.n_aux, ML_CF_TH_IN, ML_CF_TH_OUT, na_th) &&
               (meta.cal_epoch == 0ULL || na_th.cal_epoch == meta.cal_epoch)) {
                t_ok = 1;
            }
            int kt_loc = (k_ok && t_ok) ? 1 : 0, kt_all = 0;
            MPI_Allreduce(&kt_loc, &kt_all, 1, MPI_INT, MPI_LAND, comm);
            if(!kt_all) {
                if(l_kin.active) {(void)ml_engine_release_lease_raw(l_kin, &fg_exec);}
                if(l_th.active)  {(void)ml_engine_release_lease_raw(l_th,  &fg_exec);}
                return false;
            }
            use_kin = true;
            use_th  = (meta.has_gas != 0);
        }

        MlArchSpec dummy_arch{};
        int o1_launch_ok = 1;
        try {
            ml_cf_propose_o1_gpu_dev(g_cf_ctx.ws, n_all, meta, sc, dt_w,
                                     use_kin, use_kin ? l_kin.arch : dummy_arch, use_kin ? l_kin.dev_params : nullptr, na_kin,
                                     use_th,  use_th  ? l_th.arch  : dummy_arch, use_th  ? l_th.dev_params  : nullptr, na_th);
        } catch(...) {
            o1_launch_ok = 0;
        }
        int o1_fence_ok = 1;
        try {
            fg_exec.fence();
        } catch(...) {
            o1_fence_ok = 0;
        }
        int o1_f_all = 0;
        MPI_Allreduce(&o1_fence_ok, &o1_f_all, 1, MPI_INT, MPI_LAND, comm);
        if(!o1_f_all) {
            /* Unconfirmed device fence: latch fatal fault and retain both workspace & leases until shutdown drain! */
            g_cf_ctx.fence_faulted = 1;
            if(l_kin.active) {g_cf_ctx.retained_l_kin = std::move(l_kin);}
            if(l_th.active)  {g_cf_ctx.retained_l_th  = std::move(l_th);}
            return false;
        }
        if(l_kin.active) {(void)ml_engine_release_lease_raw(l_kin, &fg_exec);}
        if(l_th.active)  {(void)ml_engine_release_lease_raw(l_th,  &fg_exec);}
        int o1_all = 0;
        MPI_Allreduce(&o1_launch_ok, &o1_all, 1, MPI_INT, MPI_LAND, comm);
        if(!o1_all) {return false;}
    }

    int rd_ok = 1;
    try {
        Kokkos::deep_copy(fg_exec, g_cf_ctx.ws.h_out, g_cf_ctx.ws.d_out);
    } catch(...) {
        rd_ok = 0;
    }
    int rd_f_ok = 1;
    try {
        fg_exec.fence();
    } catch(...) {
        rd_f_ok = 0;
    }
    int rd_f_all = 0;
    MPI_Allreduce(&rd_f_ok, &rd_f_all, 1, MPI_INT, MPI_LAND, comm);
    if(!rd_f_all) {
        g_cf_ctx.fence_faulted = 1;
        return false;
    }
    int rd_all = 0;
    MPI_Allreduce(&rd_ok, &rd_all, 1, MPI_INT, MPI_LAND, comm);
    if(!rd_all) {return false;}
    std::vector<MlCfMemberOut> &all_out = g_cf_ctx.ws.h_all_out;
    for(int i = 0; i < n_all; i++) {all_out[(size_t)i] = g_cf_ctx.ws.h_out(i);}

    MlCfConsDiag cdiag{};
    int proj_ok = ml_cf_project_bounded_conservation(comm, g_cf_ctx.ws, mode, all_mem, meta, dt_w, all_out, &cdiag) ? 1 : 0;
    int all_ok = 0;
    MPI_Allreduce(&proj_ok, &all_ok, 1, MPI_INT, MPI_LAND, comm);
    if(!all_ok) {return false;}

    if(signed_alpha_out) {*signed_alpha_out = cdiag.alpha;}
    if(rel_de_out)       {*rel_de_out = std::fabs(cdiag.dE_pre) / std::max(1.0e-30, cdiag.E_ref);}

    for(int k = 0; k < n_loc; k++) {
        loc_out[k] = all_out[(size_t)loc_to_sorted[(size_t)k]];
    }
    g_cf_ctx.stat_calls++;
    return true;
}

void ml_op_core_flow_get_stats(uint64_t *calls, uint64_t *cals, uint64_t *async_subs,
                               double *train_ms, double *eval_ms)
{
    if(calls)      {*calls      = g_cf_ctx.stat_calls;}
    if(cals)       {*cals       = g_cf_ctx.stat_cals;}
    if(async_subs) {*async_subs = g_cf_ctx.stat_async_subs;}
    if(train_ms)   {*train_ms   = g_cf_ctx.stat_train_ms;}
    if(eval_ms)    {*eval_ms    = g_cf_ctx.stat_eval_ms;}
}

/* ============================================================================
 * Core-Flow Unit Suite: SO(3) Equivariance (Unequal h + Rank 0/1/2),
 * Galilean Invariance, Zero Cooling Double-Counting, Async DAG Calibration,
 * Exact (M, P, L, E) Conservation, & Multi-Rank MPI Parity
 * ============================================================================ */

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool ml_op_core_flow_self_test_all(MPI_Comm comm)
{
    int rank = 0, n_ranks = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &n_ranks);
    int ok = 1;

    /* Reset Engine 1 & Engine 2 cleanly so cf_kin_3d & cf_thermo_3d register independently of prior unit suites */
    ml_deploy_reset();
    ml_engine_finalize();
    ml_engine_init();
    g_cf_ctx.op_kin    = -1;
    g_cf_ctx.op_thermo = -1;
    for(int p = 0; p < ML_CF_MAX_POCKETS; p++) {g_cf_ctx.cal[p] = MlCfCalSnap{};}

    if(!ml_op_core_flow_register_operators(comm) || !ml_engine_alloc_generic_pools()) {ok = 0;}

    auto sync_ok = [&]() -> bool {
        int g = 0;
        MPI_Allreduce(&ok, &g, 1, MPI_INT, MPI_LAND, comm);
        if(!g) {ok = 0;}
        return (g != 0);
    };

    /* Test B1: 3D SO(3) Rotation Equivariance + Galilean Boost Invariance with Unequal h */
    double max_rot_err = 0.0;
    if(sync_ok()) {
        /* Build a 64-particle 3D asymmetric cloud with 4x unequal smoothing lengths */
        constexpr int N_ROT = 64;
        std::vector<MlCfMemberState> base((size_t)N_ROT);
        for(int i = 0; i < N_ROT; i++) {
            const double th = 0.37 * (double)i;
            const double ph = 0.71 * (double)i;
            const double r  = 0.08 + 0.32 * (double)(i % 8) / 7.0;
            base[(size_t)i].key       = {(uint64_t)(i + 1), 0ULL, 0ULL};
            base[(size_t)i].x[0]      = r * std::sin(th) * std::cos(ph);
            base[(size_t)i].x[1]      = r * std::sin(th) * std::sin(ph);
            base[(size_t)i].x[2]      = r * std::cos(th);
            base[(size_t)i].v[0]      = -0.5 * base[(size_t)i].x[1] + 0.2 * std::cos(th);
            base[(size_t)i].v[1]      =  0.5 * base[(size_t)i].x[0] - 0.1 * std::sin(ph);
            base[(size_t)i].v[2]      =  0.15 * base[(size_t)i].x[2];
            base[(size_t)i].a_grav[0] = -2.0 * base[(size_t)i].x[0];
            base[(size_t)i].a_grav[1] = -2.0 * base[(size_t)i].x[1];
            base[(size_t)i].a_grav[2] = -2.5 * base[(size_t)i].x[2];
            base[(size_t)i].a_hyd[0]  =  0.3 * base[(size_t)i].x[0] + 0.05;
            base[(size_t)i].a_hyd[1]  =  0.2 * base[(size_t)i].x[1] - 0.03;
            base[(size_t)i].a_hyd[2]  =  0.4 * base[(size_t)i].x[2] + 0.02;
            base[(size_t)i].mass      = 1.0 / (double)N_ROT;
            base[(size_t)i].rho       = 1.0 + 2.0 * std::exp(-r * r);
            base[(size_t)i].u         = 0.5 + 0.2 * r;
            base[(size_t)i].h         = (i % 4 == 0) ? 0.35 : 0.08; /* 4.4x unequal h crossing cell boundaries! */
            base[(size_t)i].cs        = std::sqrt((2.0 / 3.0) * base[(size_t)i].u);
            base[(size_t)i].dt_loc    = 0.01;
            base[(size_t)i].is_gas    = 1;
        }
        /* Arbitrary 3D rotation Q in SO(3) (Euler angles 0.73, 1.19, -0.54) + Galilean boost */
        const double ca = std::cos(0.73), sa = std::sin(0.73);
        const double cb = std::cos(1.19), sb = std::sin(1.19);
        const double cg = std::cos(-0.54), sg = std::sin(-0.54);
        const double Q[3][3] = {
            { ca*cb*cg - sa*sg, -ca*cb*sg - sa*cg, ca*sb},
            { sa*cb*cg + ca*sg, -sa*cb*sg + ca*cg, sa*sb},
            {-sb*cg,             sb*sg,            cb}
        };
        const double shift_x[3] = {12.5, -7.3, 4.1};
        const double boost_v[3] = {-3.2, 5.4, 1.8};
        auto rot_vec = [&](const double in[3], double out[3]) {
            for(int a = 0; a < 3; a++) {out[a] = Q[a][0]*in[0] + Q[a][1]*in[1] + Q[a][2]*in[2];}
        };

        std::vector<MlCfMemberState> rot = base;
        for(int i = 0; i < N_ROT; i++) {
            rot_vec(base[(size_t)i].x,      rot[(size_t)i].x);
            rot_vec(base[(size_t)i].v,      rot[(size_t)i].v);
            rot_vec(base[(size_t)i].a_grav, rot[(size_t)i].a_grav);
            rot_vec(base[(size_t)i].a_hyd,  rot[(size_t)i].a_hyd);
            for(int d = 0; d < 3; d++) {
                rot[(size_t)i].x[d] += shift_x[d];
                rot[(size_t)i].v[d] += boost_v[d];
            }
        }
        MlCfPocketMeta m0{}, m1{};
        m0.r_cut = 1.0; m0.has_gas = 1;
        m1 = m0;
        for(int d = 0; d < 3; d++) {m1.x_com[d] = shift_x[d]; m1.v_com[d] = boost_v[d];}

        /* Compare GPU neighbor summaries & invariant features on Rank 0 */
        if(g_cf_ctx.ws.ensure((size_t)N_ROT)) {
            const MlCfExecSpace fg_u = cf_fg_exec();
            MlCfGridParams gp0 = ml_cf_build_grid_and_upload(g_cf_ctx.ws, base, m0);
            ml_cf_compute_ngb_summaries_dev(g_cf_ctx.ws, N_ROT, gp0, m0);
            Kokkos::deep_copy(fg_u, g_cf_ctx.ws.h_ngb, g_cf_ctx.ws.d_ngb);
            fg_u.fence();
            std::vector<MlCfNgbSummary> ngb0_copy((size_t)N_ROT);
            for(int i = 0; i < N_ROT; i++) {ngb0_copy[(size_t)i] = g_cf_ctx.ws.h_ngb(i);}
            MlCfScales sc0 = ml_cf_compute_scales(base, m0);

            MlCfGridParams gp1 = ml_cf_build_grid_and_upload(g_cf_ctx.ws, rot, m1);
            ml_cf_compute_ngb_summaries_dev(g_cf_ctx.ws, N_ROT, gp1, m1);
            Kokkos::deep_copy(fg_u, g_cf_ctx.ws.h_ngb, g_cf_ctx.ws.d_ngb);
            fg_u.fence();
            auto h_ngb1 = g_cf_ctx.ws.h_ngb;
            MlCfScales sc1 = ml_cf_compute_scales(rot, m1);

            for(int i = 0; i < N_ROT; i++) {
                double e10[3], e20[3], e30[3], sx0, sv0, fk0[ML_CF_KIN_IN], ft0[ML_CF_TH_IN];
                double e11[3], e21[3], e31[3], sx1, sv1, fk1[ML_CF_KIN_IN], ft1[ML_CF_TH_IN];
                int rk0 = 0, rk1 = 0;
                ml_cf_build_features_dev(base[(size_t)i], ngb0_copy[(size_t)i], m0, sc0, 0.05, e10, e20, e30, rk0, sx0, sv0, fk0, ft0);
                ml_cf_build_features_dev(rot[(size_t)i],  h_ngb1(i), m1, sc1, 0.05, e11, e21, e31, rk1, sx1, sv1, fk1, ft1);
                if(rk0 != rk1) {ok = 0;}
                for(int f = 0; f < ML_CF_KIN_IN; f++) {max_rot_err = std::max(max_rot_err, std::fabs(fk0[f] - fk1[f]));}
                for(int f = 0; f < ML_CF_TH_IN;  f++) {max_rot_err = std::max(max_rot_err, std::fabs(ft0[f] - ft1[f]));}
                double qe1[3]; rot_vec(e10, qe1);
                for(int d = 0; d < 3; d++) {max_rot_err = std::max(max_rot_err, std::fabs(qe1[d] - e11[d]));}
            }
            if(!(max_rot_err < 1.0e-7)) {ok = 0;}

            /* Test B1b: Periodic seam neighbor completeness (pairs straddling ±0.5*box_L!) */
            std::vector<MlCfMemberState> per_m(4);
            for(int i = 0; i < 4; i++) {
                per_m[(size_t)i].key  = {(uint64_t)(9000 + i), 0ULL, 0ULL};
                per_m[(size_t)i].mass = 0.25;
                per_m[(size_t)i].h    = 0.04; /* rad = 2.2 * 0.04 = 0.088 > 0.04 seam separation */
                per_m[(size_t)i].rho  = 1.0;
                per_m[(size_t)i].u    = 1.0;
                per_m[(size_t)i].is_gas = 1;
            }
            per_m[0].x[0] = 0.02; per_m[0].x[1] = 0.50; per_m[0].x[2] = 0.50; /* rel x = -0.48 */
            per_m[1].x[0] = 0.98; per_m[1].x[1] = 0.50; per_m[1].x[2] = 0.50; /* rel x = +0.48, wrapped dx = 0.04! */
            per_m[2].x[0] = 0.50; per_m[2].x[1] = 0.02; per_m[2].x[2] = 0.50; /* rel y = -0.48 */
            per_m[3].x[0] = 0.50; per_m[3].x[1] = 0.98; per_m[3].x[2] = 0.50; /* rel y = +0.48, wrapped dy = 0.04! */
            MlCfPocketMeta m_per{};
            m_per.r_cut = 0.5; m_per.has_gas = 1;
            m_per.x_com[0] = 0.50; m_per.x_com[1] = 0.50; m_per.x_com[2] = 0.50;
            m_per.box_L[0] = 1.0;  m_per.box_L[1] = 1.0;  m_per.box_L[2] = 1.0;
            MlCfGridParams gp_per = ml_cf_build_grid_and_upload(g_cf_ctx.ws, per_m, m_per);
            ml_cf_compute_ngb_summaries_dev(g_cf_ctx.ws, 4, gp_per, m_per);
            Kokkos::deep_copy(fg_u, g_cf_ctx.ws.h_ngb, g_cf_ctx.ws.d_ngb);
            fg_u.fence();
            auto h_per = g_cf_ctx.ws.h_ngb;
            if(h_per(0).n_ngb != 1 || h_per(1).n_ngb != 1 || h_per(2).n_ngb != 1 || h_per(3).n_ngb != 1 ||
               std::fabs(h_per(0).d_ngb[0] + 0.04) > 1.0e-12 || std::fabs(h_per(1).d_ngb[0] - 0.04) > 1.0e-12 ||
               std::fabs(h_per(2).d_ngb[1] + 0.04) > 1.0e-12 || std::fabs(h_per(3).d_ngb[1] - 0.04) > 1.0e-12) {
                ok = 0;
            }
        } else {ok = 0;}
    }

    /* Test B2: Rank-0 (rest equilibrium) & Rank-1 (pure radial collapse / blast outflow) frame safety */
    if(sync_ok()) {
        const double z3[3] = {0,0,0};
        double e1[3], e2[3], e3[3];
        int rk = -1;
        ml_cf_build_intrinsic_frame_dev(z3, z3, z3, z3, 1.0, 1.0, 0.1, e1, e2, e3, rk);
        if(rk != 0) {ok = 0;}
        const double rad_a[3] = {0.6, 0.8, 0.0};
        const double rad_v[3] = {-0.3, -0.4, 0.0};
        const double rad_d[3] = {0.06, 0.08, 0.0};
        ml_cf_build_intrinsic_frame_dev(rad_a, rad_v, rad_d, rad_a, 1.0, 1.0, 0.1, e1, e2, e3, rk);
        if(rk != 1 || std::fabs(e1[0] - 0.6) > 1.0e-12 || std::fabs(e1[1] - 0.8) > 1.0e-12 ||
           e2[0] != 0.0 || e3[0] != 0.0) {ok = 0;}
    }

    /* Test B3 & B4: End-to-End Self-Supervised Calibration (with Cooling-Only Zero Double-Counting Control)
     *               -> Async Engine 1 DAG Train -> Collective Publish -> GPU Proposal ->
     *               Exact (M, P, L, E) Conservation + Mode 1 Beats Mode 3 + Multi-Rank Parity! */
    double m1_err = 1.0, m3_err = 0.0, dP_err = 1.0, dL_err = 1.0, dE_err = 1.0;
    if(sync_ok()) {
        constexpr int N_TOT = 256;
        const double dt_cal = 0.12;
        const double cool_rate = 2.0; /* exact analytic exponential cooling exp(-cool_rate * dt) */
        const double cool_fac  = std::exp(-cool_rate * dt_cal);

        /* Build exact zero-COM 3D harmonic+compression pocket and partition across all MPI ranks */
        std::vector<MlCfMemberState> all_s0((size_t)N_TOT);
        double xc_sum[3] = {0,0,0}, vc_sum[3] = {0,0,0};
        for(int i = 0; i < N_TOT; i++) {
            const double th = 0.29 * (double)(i + 1);
            const double ph = 0.61 * (double)(i + 1);
            const double r  = 0.12 + 0.40 * (double)(i % 16) / 15.0;
            MlCfMemberState &s0 = all_s0[(size_t)i];
            s0.key       = {(uint64_t)(i + 100), 0ULL, 0ULL};
            s0.x[0]      = r * std::sin(th) * std::cos(ph);
            s0.x[1]      = r * std::sin(th) * std::sin(ph);
            s0.x[2]      = r * std::cos(th);
            s0.v[0]      = -0.6 * s0.x[0] - 0.3 * s0.x[1];
            s0.v[1]      = -0.6 * s0.x[1] + 0.3 * s0.x[0];
            s0.v[2]      = -0.5 * s0.x[2];
            for(int d = 0; d < 3; d++) {xc_sum[d] += s0.x[d]; vc_sum[d] += s0.v[d];}
        }
        for(int i = 0; i < N_TOT; i++) {
            for(int d = 0; d < 3; d++) {
                all_s0[(size_t)i].x[d] -= xc_sum[d] / (double)N_TOT;
                all_s0[(size_t)i].v[d] -= vc_sum[d] / (double)N_TOT;
            }
        }
        std::vector<MlCfMemberState> loc0, loc1_nat;
        std::vector<double> loc_ubase, loc_duc;
        for(int i = 0; i < N_TOT; i++) {
            if((i % n_ranks) != rank) {continue;}
            MlCfMemberState s0 = all_s0[(size_t)i];
            const double r = std::sqrt(s0.x[0]*s0.x[0] + s0.x[1]*s0.x[1] + s0.x[2]*s0.x[2]);
            const double om2 = 4.0; /* nonlinear harmonic + compression core flow */
            s0.a_grav[0] = -om2 * s0.x[0]; s0.a_grav[1] = -om2 * s0.x[1]; s0.a_grav[2] = -om2 * s0.x[2];
            s0.a_hyd[0]  =  0.2 * s0.x[0]; s0.a_hyd[1]  =  0.2 * s0.x[1]; s0.a_hyd[2]  =  0.2 * s0.x[2];
            s0.mass      = 1.0 / (double)N_TOT;
            s0.rho       = 2.0 * std::exp(-r * r);
            s0.u         = 1.0 + 0.3 * r;
            s0.h         = 0.15;
            s0.cs        = std::sqrt((2.0 / 3.0) * s0.u);
            s0.dt_loc    = 0.005;
            s0.is_gas    = 1;

            /* Analytic exact ground truth at dt_cal (with higher-order jerk & exact exponential cooling!) */
            MlCfMemberState s1 = s0;
            const double w_eff = std::sqrt(om2 - 0.2);
            const double cw = std::cos(w_eff * dt_cal), sw = std::sin(w_eff * dt_cal);
            for(int d = 0; d < 3; d++) {
                s1.x[d] = s0.x[d] * cw + (s0.v[d] / w_eff) * sw;
                s1.v[d] = -s0.x[d] * w_eff * sw + s0.v[d] * cw;
            }
            /* Ground-truth thermal evolution: exact cooling baseline * mild nonlinear compression (1.02) */
            const double ub_i = s0.u * cool_fac;
            s1.u   = ub_i * 1.02;
            s1.rho = s0.rho * 1.12;
            loc0.push_back(s0);
            loc1_nat.push_back(s1);
            loc_ubase.push_back(ub_i);
            loc_duc.push_back(ub_i - s0.u); /* exact radiative cooling loss */
        }

        MlCfPocketMeta meta{};
        meta.pocket_slot = 0;
        meta.cal_epoch   = 42ULL;
        meta.r_cut       = 1.0;
        meta.G_const     = 0.0; /* pure external harmonic field (zero self-gravity) */
        meta.has_gas     = 1;
        meta.use_cooling = 1;
        meta.u_min       = 1.0e-6;

        /* Stale epoch check: cal_epoch 42 must NOT be ready before training */
        if(ml_op_core_flow_is_ready(0, 42ULL, true)) {ok = 0;}

        if(!ml_op_core_flow_begin_calibration(comm, 0, 42ULL, 100, 200, meta, loc0.data(), (int)loc0.size()) ||
           !ml_op_core_flow_finish_calibration_async(comm, 0, 10ULL, dt_cal, loc1_nat.data(), (int)loc1_nat.size(), loc_ubase.data())) {
            ok = 0;
        }
        /* Pump Engine 1 async DAG on slot owner (rank 0) */
        if(rank == 0) {
            for(int p = 0; p < 128; p++) {
                (void)ml_engine_dag_dispatch(ML_IDLE_PHASE_EXPLICIT, true);
                (void)ml_engine_dag_poll();
            }
        }
        const int npub = ml_engine_collective_publish(comm, 10ULL);
        if(npub < 2 || !ml_op_core_flow_is_ready(0, 42ULL, true)) {ok = 0;}
        /* Epoch-binding negative control: different cal_epoch 99 MUST return not-ready! */
        if(ml_op_core_flow_is_ready(0, 99ULL, true)) {ok = 0;}

        std::vector<MlCfMemberOut> out_m1(loc0.size()), out_m3(loc0.size());
        if(!ml_op_core_flow_propose_collective(comm, 1, meta, dt_cal, loc0.data(), (int)loc0.size(),
                                               loc_ubase.data(), loc_duc.data(), out_m1.data()) ||
           !ml_op_core_flow_propose_collective(comm, 3, meta, dt_cal, loc0.data(), (int)loc0.size(),
                                               loc_ubase.data(), loc_duc.data(), out_m3.data())) {
            ok = 0;
        } else {
            double loc_s[16] = {0.0}, glob_s[16] = {0.0};
            for(size_t k = 0; k < loc0.size(); k++) {
                const double m = loc0[k].mass;
                const double e1_x = (out_m1[k].x1[0]-loc1_nat[k].x[0])*(out_m1[k].x1[0]-loc1_nat[k].x[0])
                                  + (out_m1[k].x1[1]-loc1_nat[k].x[1])*(out_m1[k].x1[1]-loc1_nat[k].x[1])
                                  + (out_m1[k].x1[2]-loc1_nat[k].x[2])*(out_m1[k].x1[2]-loc1_nat[k].x[2]);
                const double e3_x = (out_m3[k].x1[0]-loc1_nat[k].x[0])*(out_m3[k].x1[0]-loc1_nat[k].x[0])
                                  + (out_m3[k].x1[1]-loc1_nat[k].x[1])*(out_m3[k].x1[1]-loc1_nat[k].x[1])
                                  + (out_m3[k].x1[2]-loc1_nat[k].x[2])*(out_m3[k].x1[2]-loc1_nat[k].x[2]);
                const double e1_u = std::fabs(out_m1[k].u1 - loc1_nat[k].u) / loc1_nat[k].u;
                const double e3_u = std::fabs(out_m3[k].u1 - loc1_nat[k].u) / loc1_nat[k].u;
                loc_s[0] += e1_x; loc_s[1] += e3_x;
                loc_s[2] += e1_u; loc_s[3] += e3_u;
                for(int d = 0; d < 3; d++) {
                    loc_s[4 + d] += m * (out_m1[k].v1[d] - loc0[k].v[d]);
                }
                const double L0x = loc0[k].x[1]*loc0[k].v[2] - loc0[k].x[2]*loc0[k].v[1];
                const double L1x = out_m1[k].x1[1]*out_m1[k].v1[2] - out_m1[k].x1[2]*out_m1[k].v1[1];
                loc_s[7] += m * (L1x - L0x);
                const double k0 = 0.5*m*(loc0[k].v[0]*loc0[k].v[0]+loc0[k].v[1]*loc0[k].v[1]+loc0[k].v[2]*loc0[k].v[2]);
                const double k1 = 0.5*m*(out_m1[k].v1[0]*out_m1[k].v1[0]+out_m1[k].v1[1]*out_m1[k].v1[1]+out_m1[k].v1[2]*out_m1[k].v1[2]);
                const double wg = m * (loc0[k].a_grav[0]*(out_m1[k].x1[0]-loc0[k].x[0])
                                     + loc0[k].a_grav[1]*(out_m1[k].x1[1]-loc0[k].x[1])
                                     + loc0[k].a_grav[2]*(out_m1[k].x1[2]-loc0[k].x[2]));
                loc_s[8] += k0 + m * loc0[k].u + m * out_m1[k].du_cool_signed + wg;
                loc_s[9] += k1 + m * out_m1[k].u1;
                /* Zero cooling double-counting check: u1 must stay near loc1_nat.u (NOT cooled twice to ~u0*cool_fac^2!) */
                loc_s[10] += m * out_m1[k].u1;
                loc_s[11] += m * loc1_nat[k].u;
            }
            MPI_Allreduce(loc_s, glob_s, 12, MPI_DOUBLE, MPI_SUM, comm);
            m1_err = std::sqrt(glob_s[0] / (double)N_TOT);
            m3_err = std::sqrt(glob_s[1] / (double)N_TOT);
            dP_err = std::sqrt(glob_s[4]*glob_s[4] + glob_s[5]*glob_s[5] + glob_s[6]*glob_s[6]);
            dL_err = std::fabs(glob_s[7]);
            dE_err = std::fabs(glob_s[9] - glob_s[8]) / (std::fabs(glob_s[8]) + 1.0e-12);
            const double cool_u_rel = std::fabs(glob_s[10] - glob_s[11]) / (glob_s[11] + 1.0e-12);
            /* Mode 1 MUST beat Mode 3 by >2x on position error AND conserve P, L, E to roundoff after projection. */
            if(!(m1_err < 0.5 * m3_err) || !(dP_err < 1.0e-12) || !(dL_err < 1.0e-12) ||
               !(dE_err < 1.0e-12) || !(cool_u_rel < 0.10)) {
                ok = 0;
            }
            /* Test B3b: Large uniform Galilean boost (|V_boost|*dt_cal >> 0.65*r_cut) MUST preserve
             * BOTH admission AND endpoint equivariance across Modes 1 and 3! */
            const double v_boost[3] = {1000.0, -750.0, 500.0};
            std::vector<MlCfMemberState> loc0_b = loc0;
            for(auto &s : loc0_b) {
                for(int d = 0; d < 3; d++) {s.v[d] += v_boost[d];}
            }
            MlCfPocketMeta meta_b = meta;
            for(int d = 0; d < 3; d++) {meta_b.v_com[d] += v_boost[d];}
            std::vector<MlCfMemberOut> out_m1_b(loc0.size()), out_m3_b(loc0.size());
            if(!ml_op_core_flow_propose_collective(comm, 1, meta_b, dt_cal, loc0_b.data(), (int)loc0_b.size(),
                                                   loc_ubase.data(), loc_duc.data(), out_m1_b.data()) ||
               !ml_op_core_flow_propose_collective(comm, 3, meta_b, dt_cal, loc0_b.data(), (int)loc0_b.size(),
                                                   loc_ubase.data(), loc_duc.data(), out_m3_b.data())) {
                ok = 0;
            } else {
                double max_b_err = 0.0;
                for(size_t k = 0; k < loc0.size(); k++) {
                    for(int d = 0; d < 3; d++) {
                        max_b_err = std::max(max_b_err, std::fabs(out_m1_b[k].x1[d] - (out_m1[k].x1[d] + v_boost[d] * dt_cal)));
                        max_b_err = std::max(max_b_err, std::fabs(out_m1_b[k].v1[d] - (out_m1[k].v1[d] + v_boost[d])));
                        max_b_err = std::max(max_b_err, std::fabs(out_m3_b[k].x1[d] - (out_m3[k].x1[d] + v_boost[d] * dt_cal)));
                        max_b_err = std::max(max_b_err, std::fabs(out_m3_b[k].v1[d] - (out_m3[k].v1[d] + v_boost[d])));
                    }
                }
                double glob_b_err = 0.0;
                MPI_Allreduce(&max_b_err, &glob_b_err, 1, MPI_DOUBLE, MPI_MAX, comm);
                if(!(glob_b_err < 1.0e-8)) {ok = 0;}
            }
        }
    }

    /* Test B4: Spiral-shell self-gravitating gas cloud with Plummer softening (G_const=1.0, r_cut=0.55)
     *          verifying GPU Delta-Phi + boundary hydro work kernel, Mode 2 KDK (with Monaghan AV +
     *          boundary hydro) truncation error, known-positive boundary-hydro AND tidal-gravity
     *          sensitivity rejection, near-threshold gate bounds, and strict no-thermostat collisionless
     *          energy checking with cumulative drift reporting. */
    if(sync_ok()) {
        constexpr int N_SG = 32;
        const double dt_sg = 0.005;
        std::vector<MlCfMemberState> all_sg((size_t)N_SG);
        for(int i = 0; i < N_SG; i++) {
            const double th = 0.53 * (double)i + 0.2;
            const double ph = 1.17 * (double)i;
            const double r  = 0.18 + 0.34 * (double)(i % 8) / 7.0;
            MlCfMemberState s{};
            s.key      = {(uint64_t)(5000 + i), 0ULL, 0ULL};
            s.x[0]     = r * std::sin(th) * std::cos(ph);
            s.x[1]     = r * std::sin(th) * std::sin(ph);
            s.x[2]     = r * std::cos(th);
            s.v[0]     = -0.50 * s.x[0] - 0.25 * s.x[1];
            s.v[1]     = -0.50 * s.x[1] + 0.25 * s.x[0];
            s.v[2]     = -0.40 * s.x[2];
            s.mass     = 1.0 / (double)N_SG;
            s.rho      = 1.5;
            s.u        = 1.0;
            s.h        = 0.16;
            s.eps_grav = 0.12;
            s.cs       = std::sqrt((2.0 / 3.0) * s.u);
            s.dt_loc   = 0.00125;
            s.is_gas   = 1;
            s.is_bndry = ml_cf_classify_boundary_gas(r, r, s.h, s.h, 0.3, 0.3, dt_sg, 0.55);
            s.a_hyd[0] =  0.40 * s.x[0] + 0.05;
            s.a_hyd[1] =  0.30 * s.x[1] - 0.04;
            s.a_hyd[2] = -0.20 * s.x[2] + 0.03;
            s.dtu_hyd     =  18.0; /* boundary PdV work > 2.5% of E_ref */
            s.dtu_hyd_raw =  18.0;
            all_sg[(size_t)i] = s;
        }
        double xm[3] = {0,0,0}, vm[3] = {0,0,0};
        for(int i = 0; i < N_SG; i++) {
            for(int d = 0; d < 3; d++) {xm[d] += all_sg[(size_t)i].x[d] / N_SG; vm[d] += all_sg[(size_t)i].v[d] / N_SG;}
        }
        for(int i = 0; i < N_SG; i++) {
            for(int d = 0; d < 3; d++) {all_sg[(size_t)i].x[d] -= xm[d]; all_sg[(size_t)i].v[d] -= vm[d];}
        }
        for(int i = 0; i < N_SG; i++) {
            const double hg_i = 2.8 * all_sg[(size_t)i].eps_grav;
            for(int j = 0; j < N_SG; j++) {
                if(j == i) {continue;}
                const double dx = all_sg[(size_t)j].x[0] - all_sg[(size_t)i].x[0];
                const double dy = all_sg[(size_t)j].x[1] - all_sg[(size_t)i].x[1];
                const double dz = all_sg[(size_t)j].x[2] - all_sg[(size_t)i].x[2];
                const double r2 = dx*dx + dy*dy + dz*dz;
                const double hg_j = 2.8 * all_sg[(size_t)j].eps_grav;
                double wp_d = 0.0, fac_g = 0.0;
                ml_cf_native_grav_pair_dev(r2, hg_i, hg_j, wp_d, fac_g);
                const double gf = all_sg[(size_t)j].mass * fac_g;
                all_sg[(size_t)i].a_grav[0] += gf * dx;
                all_sg[(size_t)i].a_grav[1] += gf * dy;
                all_sg[(size_t)i].a_grav[2] += gf * dz;
            }
            /* Strong external tidal acceleration exceeding the 2% Mode 2 gate when dropped in step 3b */
            all_sg[(size_t)i].a_grav[0] += -85.0 * all_sg[(size_t)i].x[0];
            all_sg[(size_t)i].a_grav[1] += -85.0 * all_sg[(size_t)i].x[1];
            all_sg[(size_t)i].a_grav[2] += -85.0 * all_sg[(size_t)i].x[2];
        }
        MlCfPocketMeta m_sg{};
        m_sg.pocket_slot = 0; m_sg.r_cut = 0.55; m_sg.G_const = 1.0; m_sg.has_gas = 1;
        m_sg.has_bndry_collar = 1; m_sg.has_face_torque = 1; m_sg.u_min = 1.0e-6;
        for(int i = 0; i < N_SG; i++) {
            for(int d = 0; d < 3; d++) {
                m_sg.a_com[d] += all_sg[(size_t)i].mass * (all_sg[(size_t)i].a_grav[d] + all_sg[(size_t)i].a_hyd[d]);
            }
        }

        /* 1. GPU reduction vs fully independent inline host double-loop reference (< 1e-10 rel error) */
        if(rank == 0) {
            std::vector<double> r0_c((size_t)N_SG * 3u), r1_c((size_t)N_SG * 3u);
            for(int i = 0; i < N_SG; i++) {
                for(int d = 0; d < 3; d++) {
                    r0_c[(size_t)i*3u + (size_t)d] = all_sg[(size_t)i].x[d];
                    r1_c[(size_t)i*3u + (size_t)d] = all_sg[(size_t)i].x[d] + dt_sg * all_sg[(size_t)i].v[d]
                                                   + 0.5 * dt_sg * dt_sg * (all_sg[(size_t)i].a_grav[d] + 0.1 * all_sg[(size_t)i].a_hyd[d]);
                }
            }
            double w_dev = 0.0;
            if(!ml_cf_compute_work_dev(MPI_COMM_SELF, g_cf_ctx.ws, all_sg, r0_c, r1_c, m_sg, dt_sg, w_dev)) {ok = 0;}
            double w_host = 0.0;
            for(int i = 0; i < N_SG; i++) {
                const auto &mi = all_sg[(size_t)i];
                const double x0 = r0_c[(size_t)i*3u+0u], y0 = r0_c[(size_t)i*3u+1u], z0 = r0_c[(size_t)i*3u+2u];
                const double drx = r1_c[(size_t)i*3u+0u] - x0, dry = r1_c[(size_t)i*3u+1u] - y0, drz = r1_c[(size_t)i*3u+2u] - z0;
                const double hg_i = 2.8 * mi.eps_grav;
                double dp = 0.0, ag_dx = 0.0;
                for(int j = 0; j < N_SG; j++) {
                    if(j == i) {continue;}
                    const auto &mj = all_sg[(size_t)j];
                    const double hg_j = 2.8 * mj.eps_grav;
                    const double dx0 = r0_c[(size_t)j*3u+0u] - x0, dy0 = r0_c[(size_t)j*3u+1u] - y0, dz0 = r0_c[(size_t)j*3u+2u] - z0;
                    const double dx1 = r1_c[(size_t)j*3u+0u] - r1_c[(size_t)i*3u+0u];
                    const double dy1 = r1_c[(size_t)j*3u+1u] - r1_c[(size_t)i*3u+1u];
                    const double dz1 = r1_c[(size_t)j*3u+2u] - r1_c[(size_t)i*3u+2u];
                    const double r0sq = dx0*dx0 + dy0*dy0 + dz0*dz0;
                    const double r1sq = dx1*dx1 + dy1*dy1 + dz1*dz1;
                    double wp0 = 0.0, fac0 = 0.0, wp1 = 0.0, fac1 = 0.0;
                    ml_cf_native_grav_pair_dev(r0sq, hg_i, hg_j, wp0, fac0);
                    ml_cf_native_grav_pair_dev(r1sq, hg_i, hg_j, wp1, fac1);
                    const double dx0_dr = dx0*drx + dy0*dry + dz0*drz;
                    dp += 0.5 * m_sg.G_const * mi.mass * mj.mass * (wp1 - wp0);
                    ag_dx += (m_sg.G_const * mj.mass * fac0) * dx0_dr;
                }
                double we = mi.mass * ((mi.a_grav[0] - m_sg.a_com[0])*drx +
                                       (mi.a_grav[1] - m_sg.a_com[1])*dry +
                                       (mi.a_grav[2] - m_sg.a_com[2])*drz - ag_dx);
                if(m_sg.has_bndry_collar && mi.is_gas) {
                    we += mi.mass * (mi.a_hyd[0]*(mi.v[0] - m_sg.v_com[0]) +
                                     mi.a_hyd[1]*(mi.v[1] - m_sg.v_com[1]) +
                                     mi.a_hyd[2]*(mi.v[2] - m_sg.v_com[2]) + mi.dtu_hyd_raw) * dt_sg;
                }
                w_host += (-dp) + we;
            }
            const double w_rel = std::fabs(w_dev - w_host) / (std::fabs(w_host) + 1.0e-12);
            if(!(std::fabs(w_host) > 1.0e-3) || !(w_rel < 1.0e-10)) {ok = 0;}
        }

        /* 2. Mode 2 KDK (TeamPolicy + MPI-sharded, 1x & 2x Richardson convergence check) positive pass +
         *    truncation |dE_pre|/E_ref < 5e-3, plus asymmetric single-rank invalid-endpoint rejection check. */
        std::vector<MlCfMemberState> loc_sg;
        for(int i = 0; i < N_SG; i++) {if(i % n_ranks == rank) {loc_sg.push_back(all_sg[(size_t)i]);}}
        std::vector<MlCfMemberOut> out_sg(loc_sg.size()), out_sg_2x(loc_sg.size());
        if(!ml_op_core_flow_propose_collective(comm, 2, m_sg, dt_sg, loc_sg.data(), (int)loc_sg.size(),
                                               nullptr, nullptr, out_sg.data(), nullptr, nullptr, nullptr, 1) ||
           !ml_op_core_flow_propose_collective(comm, 2, m_sg, dt_sg, loc_sg.data(), (int)loc_sg.size(),
                                               nullptr, nullptr, out_sg_2x.data(), nullptr, nullptr, nullptr, 2)) {
            ok = 0;
        } else {
            double loc_r2[2] = {0.0, 0.0}, glob_r2[2] = {0.0, 0.0};
            for(size_t k = 0; k < loc_sg.size(); k++) {
                for(int d = 0; d < 3; d++) {
                    const double dv = out_sg[k].v1[d] - out_sg_2x[k].v1[d];
                    loc_r2[0] += dv * dv;
                    loc_r2[1] += out_sg_2x[k].v1[d] * out_sg_2x[k].v1[d];
                }
            }
            MPI_Allreduce(loc_r2, glob_r2, 2, MPI_DOUBLE, MPI_SUM, comm);
            if(!(std::sqrt(glob_r2[0] / (glob_r2[1] + 1.0e-12)) < 5.0e-3)) {ok = 0;}
        }
        {
            std::vector<MlCfMemberOut> asym_out((size_t)N_SG);
            for(int i = 0; i < N_SG; i++) {
                for(int d = 0; d < 3; d++) {
                    asym_out[(size_t)i].x1[d] = all_sg[(size_t)i].x[d];
                    asym_out[(size_t)i].v1[d] = all_sg[(size_t)i].v[d];
                }
                asym_out[(size_t)i].u1 = all_sg[(size_t)i].u;
                asym_out[(size_t)i].rho1 = all_sg[(size_t)i].rho;
                asym_out[(size_t)i].ok = 1;
            }
            if(rank == 0) {asym_out[0].ok = 0;} /* invalidate on rank 0 ONLY -> ALL ranks must unanimously reject! */
            if(ml_cf_project_bounded_conservation(comm, g_cf_ctx.ws, 1, all_sg, m_sg, dt_sg, asym_out)) {ok = 0;}
        }
        if(ok && rank == 0 && g_cf_ctx.ws.ensure((size_t)N_SG)) {
            const MlCfExecSpace fg_u2 = cf_fg_exec();
            (void)ml_cf_build_grid_and_upload(g_cf_ctx.ws, all_sg, m_sg);
            {
                auto h_ub = g_cf_ctx.ws.h_u_base;
                auto h_du = g_cf_ctx.ws.h_duc;
                for(int i = 0; i < N_SG; i++) {h_ub(i) = -1.0; h_du(i) = 0.0;}
                Kokkos::deep_copy(fg_u2, g_cf_ctx.ws.d_u_base, h_ub);
                Kokkos::deep_copy(fg_u2, g_cf_ctx.ws.d_duc, h_du);
                fg_u2.fence();
            }
            double dt_min_sg = 1.0e300;
            for(int i = 0; i < N_SG; i++) {
                if(all_sg[(size_t)i].dt_loc > 0.0 && all_sg[(size_t)i].dt_loc < dt_min_sg) {
                    dt_min_sg = all_sg[(size_t)i].dt_loc;
                }
            }
            if(!ml_cf_propose_classical_kdk_dev(MPI_COMM_SELF, g_cf_ctx.ws, all_sg, m_sg, dt_sg, dt_min_sg, 1)) {ok = 0;}
            Kokkos::deep_copy(fg_u2, g_cf_ctx.ws.h_out, g_cf_ctx.ws.d_out);
            fg_u2.fence();
            auto h_kdk = g_cf_ctx.ws.h_out;
            std::vector<MlCfMemberOut> kdk_raw((size_t)N_SG);
            for(int i = 0; i < N_SG; i++) {kdk_raw[(size_t)i] = h_kdk(i);}
            std::vector<MlCfMemberOut> kdk_proj = kdk_raw;
            MlCfConsDiag d_kdk{};
            if(!ml_cf_project_bounded_conservation(MPI_COMM_SELF, g_cf_ctx.ws, 2, all_sg, m_sg, dt_sg, kdk_proj, &d_kdk) ||
               !(std::fabs(d_kdk.W_work) > 2.5e-2 * d_kdk.E_ref) ||
               !(std::fabs(d_kdk.dE_pre) / d_kdk.E_ref < 5.0e-3)) {
                ok = 0;
            }

            /* 3. Known-positive ledger sensitivity checks (BOTH boundary hydro AND tidal gravity):
             *    (a) Dropping boundary dtu_hyd from the ledger input only MUST reject Mode 2.
             *    (b) Dropping external tidal gravity from the ledger input only MUST reject Mode 2. */
            std::vector<MlCfMemberState> all_sg_nodtu = all_sg;
            for(auto &s : all_sg_nodtu) {s.dtu_hyd = 0.0; s.dtu_hyd_raw = 0.0;}
            std::vector<MlCfMemberOut> kdk_nodtu = kdk_raw;
            if(ml_cf_project_bounded_conservation(MPI_COMM_SELF, g_cf_ctx.ws, 2, all_sg_nodtu, m_sg, dt_sg, kdk_nodtu)) {ok = 0;}

            std::vector<MlCfMemberState> all_sg_notide = all_sg;
            for(auto &s : all_sg_notide) {
                s.a_grav[0] += 85.0 * s.x[0]; s.a_grav[1] += 85.0 * s.x[1]; s.a_grav[2] += 85.0 * s.x[2];
            }
            std::vector<MlCfMemberOut> kdk_notide = kdk_raw;
            MlCfConsDiag d_notide{};
            if(ml_cf_project_bounded_conservation(MPI_COMM_SELF, g_cf_ctx.ws, 2, all_sg_notide, m_sg, dt_sg, kdk_notide, &d_notide) ||
               !(std::fabs(d_notide.dE_pre) > 0.02 * d_notide.E_ref)) {ok = 0;}

            /* 4. Calibrated near-threshold P/L-preserving negative controls (copying projected kdk_proj):
             *    - 0.04 * E_ref: Mode 2 (tol=0.02) MUST reject, Mode 1 (tol=0.10) MUST accept.
             *    - 0.12 * E_ref: Mode 1 (tol=0.10) MUST reject. */
            auto make_perturbed = [&](double frac) {
                std::vector<MlCfMemberOut> p = kdk_proj;
                const double du = frac * d_kdk.E_ref;
                for(int i = 0; i < N_SG; i++) {p[(size_t)i].u1 -= du;}
                return p;
            };
            auto p04_m2 = make_perturbed(0.04);
            auto p04_m1 = make_perturbed(0.04);
            auto p12_m1 = make_perturbed(0.12);
            if(ml_cf_project_bounded_conservation(MPI_COMM_SELF, g_cf_ctx.ws, 2, all_sg, m_sg, dt_sg, p04_m2))  {ok = 0;}
            if(!ml_cf_project_bounded_conservation(MPI_COMM_SELF, g_cf_ctx.ws, 1, all_sg, m_sg, dt_sg, p04_m1)) {ok = 0;}
            if(ml_cf_project_bounded_conservation(MPI_COMM_SELF, g_cf_ctx.ws, 1, all_sg, m_sg, dt_sg, p12_m1))  {ok = 0;}

            /* 5. Pure collisionless check (has_gas=0, pure radial v so L0==0 identically):
             *    Mode 2 rejects 0.8% (>0.5% gate) and accepts 0.2% with bit-exact ZERO velocity
             *    thermostatting (< 1e-14) while reporting |dE|/E_ref into diag.alpha for budget cap! */
            std::vector<MlCfMemberState> all_dm = all_sg;
            for(auto &s : all_dm) {
                s.is_gas = 0; s.is_bndry = 0; s.u = 0.0;
                s.v[0] = -0.50 * s.x[0]; s.v[1] = -0.50 * s.x[1]; s.v[2] = -0.50 * s.x[2]; /* pure radial: L==0 */
                s.a_grav[0] = s.a_grav[1] = s.a_grav[2] = 0.0;
            }
            MlCfPocketMeta m_dm = m_sg;
            m_dm.has_gas = 0; m_dm.G_const = 0.0;
            m_dm.a_com[0] = m_dm.a_com[1] = m_dm.a_com[2] = 0.0;
            std::vector<MlCfMemberOut> dm_ok((size_t)N_SG), dm_bad((size_t)N_SG);
            for(int i = 0; i < N_SG; i++) {
                for(int d = 0; d < 3; d++) {
                    dm_ok[(size_t)i].x1[d]  = all_dm[(size_t)i].x[d];
                    dm_ok[(size_t)i].v1[d]  = all_dm[(size_t)i].v[d] * 1.001; /* ~0.2% dK < 0.5% */
                    dm_bad[(size_t)i].x1[d] = all_dm[(size_t)i].x[d];
                    dm_bad[(size_t)i].v1[d] = all_dm[(size_t)i].v[d] * 1.004; /* ~0.8% dK > 0.5% */
                }
                dm_ok[(size_t)i].ok = 1; dm_bad[(size_t)i].ok = 1;
            }
            if(ml_cf_project_bounded_conservation(MPI_COMM_SELF, g_cf_ctx.ws, 2, all_dm, m_dm, dt_sg, dm_bad))  {ok = 0;}
            const double v_pre = dm_ok[0].v1[0];
            MlCfConsDiag d_dm{};
            if(!ml_cf_project_bounded_conservation(MPI_COMM_SELF, g_cf_ctx.ws, 2, all_dm, m_dm, dt_sg, dm_ok, &d_dm)) {ok = 0;}
            if(std::fabs(dm_ok[0].v1[0] - v_pre) > 1.0e-14 || !(std::fabs(d_dm.alpha) > 1.5e-3)) {ok = 0;}

            /* 5b. Anisotropic quadrupole tidal torque preservation check (P0-7):
             *     Non-spherical cloud tilted 45 deg in anisotropic tide a_ext = (-10*x, -2*y, 0)
             *     has zero net force (sum m a_ext = 0) and NONZERO torque tau_z != 0!
             *     Projection MUST conserve L1_z == L0_z + dL_ext_z (NOT cancel torque back to L0_z!). */
            {
                std::vector<MlCfMemberState> tq_m(8);
                std::vector<MlCfMemberOut>   tq_o(8);
                const double dt_tq = 0.01;
                double dL_z_ref = 0.0;
                for(int i = 0; i < 8; i++) {
                    const double sgn = (i < 4) ? 1.0 : -1.0;
                    const double r0x = sgn * (0.30 + 0.05 * (double)(i % 4));
                    const double r0y = sgn * (0.25 + 0.04 * (double)(i % 4));
                    const double r0z = (i % 2 == 0) ? 0.10 : -0.10;
                    tq_m[(size_t)i].key  = {(uint64_t)(8100 + i), 0ULL, 0ULL};
                    tq_m[(size_t)i].mass = 0.125;
                    tq_m[(size_t)i].x[0] = r0x; tq_m[(size_t)i].x[1] = r0y; tq_m[(size_t)i].x[2] = r0z;
                    tq_m[(size_t)i].v[0] = 0.0; tq_m[(size_t)i].v[1] = 0.0; tq_m[(size_t)i].v[2] = 0.0;
                    tq_m[(size_t)i].a_grav[0] = -10.0 * r0x;
                    tq_m[(size_t)i].a_grav[1] =  -2.0 * r0y;
                    tq_m[(size_t)i].a_grav[2] =   0.0;
                    tq_m[(size_t)i].u = 1.0; tq_m[(size_t)i].rho = 1.0; tq_m[(size_t)i].h = 0.1; tq_m[(size_t)i].is_gas = 1;
                    for(int d = 0; d < 3; d++) {
                        tq_o[(size_t)i].x1[d] = tq_m[(size_t)i].x[d] + 0.5 * tq_m[(size_t)i].a_grav[d] * dt_tq * dt_tq;
                        tq_o[(size_t)i].v1[d] = tq_m[(size_t)i].a_grav[d] * dt_tq;
                    }
                    tq_o[(size_t)i].u1 = 1.0; tq_o[(size_t)i].rho1 = 1.0; tq_o[(size_t)i].ok = 1;
                    dL_z_ref += tq_m[(size_t)i].mass * (tq_m[(size_t)i].x[0] * tq_m[(size_t)i].a_grav[1] -
                                                        tq_m[(size_t)i].x[1] * tq_m[(size_t)i].a_grav[0]) * dt_tq;
                }
                MlCfPocketMeta m_tq{};
                m_tq.r_cut = 1.0; m_tq.G_const = 0.0; m_tq.has_gas = 1; m_tq.u_min = 1.0e-6;
                if(!ml_cf_project_bounded_conservation(MPI_COMM_SELF, g_cf_ctx.ws, 1, tq_m, m_tq, dt_tq, tq_o)) {
                    ok = 0;
                } else {
                    double L1z = 0.0;
                    for(int i = 0; i < 8; i++) {
                        L1z += tq_m[(size_t)i].mass * (tq_o[(size_t)i].x1[0]*tq_o[(size_t)i].v1[1] -
                                                       tq_o[(size_t)i].x1[1]*tq_o[(size_t)i].v1[0]);
                    }
                    if(!(std::fabs(dL_z_ref) > 1.0e-3) || !(std::fabs(L1z - dL_z_ref) < 1.0e-12)) {ok = 0;}
                }
            }

            /* 5c. Seam-straddling BOX_PERIODIC + GRAVITY_NOT_PERIODIC image-preservation check:
             *     A pair straddling x=0.05 / x=9.95 in box_L=10 with grav_periodic=0 MUST retain its
             *     original coordinate images after COM projection (no +-box_L wrap) and match the exact
             *     bare separation (mj.x + dr_j) - (mi.x + dr_i) used by ml_cf_compute_work_dev! */
            {
                std::vector<MlCfMemberState> sm(4);
                std::vector<MlCfMemberOut>   so(4);
                const double dt_sm = 0.01;
                const double xs[4] = {0.05, 9.95, 0.08, 9.92};
                const double ys[4] = {5.00, 5.00, 5.06, 4.94};
                for(int i = 0; i < 4; i++) {
                    sm[(size_t)i].key  = {(uint64_t)(8200 + i), 0ULL, 0ULL};
                    sm[(size_t)i].mass = 0.25;
                    sm[(size_t)i].x[0] = xs[i]; sm[(size_t)i].x[1] = ys[i]; sm[(size_t)i].x[2] = 5.0;
                    sm[(size_t)i].v[0] = (i % 2 == 0) ? 0.2 : -0.2;
                    sm[(size_t)i].v[1] = (i < 2) ? 0.1 : -0.1;
                    sm[(size_t)i].v[2] = 0.0;
                    sm[(size_t)i].h = 0.1; sm[(size_t)i].eps_grav = 0.1;
                    sm[(size_t)i].u = 1.0; sm[(size_t)i].rho = 1.0; sm[(size_t)i].is_gas = 1;
                    for(int d = 0; d < 3; d++) {
                        so[(size_t)i].x1[d] = sm[(size_t)i].x[d] + sm[(size_t)i].v[d] * dt_sm;
                        so[(size_t)i].v1[d] = sm[(size_t)i].v[d];
                    }
                    so[(size_t)i].u1 = 1.0; so[(size_t)i].rho1 = 1.0; so[(size_t)i].ok = 1;
                }
                MlCfPocketMeta m_sm{};
                m_sm.r_cut = 1.0; m_sm.G_const = 0.0; m_sm.has_gas = 1; m_sm.u_min = 1.0e-6;
                m_sm.box_L[0] = 10.0; m_sm.box_L[1] = 10.0; m_sm.box_L[2] = 10.0;
                m_sm.grav_periodic = 0;
                m_sm.x_com[0] = 0.0; m_sm.x_com[1] = 5.0; m_sm.x_com[2] = 5.0;
                if(!ml_cf_project_bounded_conservation(MPI_COMM_SELF, g_cf_ctx.ws, 1, sm, m_sm, dt_sm, so)) {
                    ok = 0;
                } else {
                    for(int i = 0; i < 4; i++) {
                        /* Must stay in original image (within 0.05 of opening bare coordinate, NOT shifted by +-10!) */
                        if(std::fabs(so[(size_t)i].x1[0] - sm[(size_t)i].x[0]) > 0.05) {ok = 0;}
                    }
                    const double bare_sep_actual = so[1].x1[0] - so[0].x1[0];
                    const double bare_sep_expect = (sm[1].x[0] + sm[1].v[0]*dt_sm) - (sm[0].x[0] + sm[0].v[0]*dt_sm);
                    if(std::fabs(bare_sep_actual - bare_sep_expect) > 1.0e-12) {ok = 0;}
                }
            }

            /* 5d. Non-central interior MFM force couple check (P0-3):
             *     Embedded gas pocket (has_bndry_collar=1) with equal-and-opposite non-central interior
             *     forces (sum m a_hyd == 0, sum m r0 x a_hyd != 0) MUST yield dL_ext == 0 (zero spurious
             *     interior torque) and leave L1 strictly untouched! */
            {
                std::vector<MlCfMemberState> nc_m(4);
                std::vector<MlCfMemberOut>   nc_o(4);
                const double dt_nc = 0.01;
                const double px[4] = { 0.2, -0.2,  0.0,  0.0};
                const double py[4] = { 0.0,  0.0,  0.2, -0.2};
                const double ay[4] = { 5.0, -5.0,  0.0,  0.0}; /* non-central couple: sum F=0, sum r x F = 2.0 != 0! */
                for(int i = 0; i < 4; i++) {
                    nc_m[(size_t)i].key  = {(uint64_t)(8300 + i), 0ULL, 0ULL};
                    nc_m[(size_t)i].mass = 0.25;
                    nc_m[(size_t)i].x[0] = px[i]; nc_m[(size_t)i].x[1] = py[i]; nc_m[(size_t)i].x[2] = 0.0;
                    nc_m[(size_t)i].a_hyd[1] = ay[i];
                    nc_m[(size_t)i].u = 1.0; nc_m[(size_t)i].rho = 1.0; nc_m[(size_t)i].h = 0.1; nc_m[(size_t)i].is_gas = 1;
                    nc_o[(size_t)i].x1[0] = px[i]; nc_o[(size_t)i].x1[1] = py[i]; nc_o[(size_t)i].x1[2] = 0.0;
                    nc_o[(size_t)i].u1 = 1.0; nc_o[(size_t)i].rho1 = 1.0; nc_o[(size_t)i].ok = 1;
                }
                MlCfPocketMeta m_nc{};
                m_nc.r_cut = 1.0; m_nc.G_const = 0.0; m_nc.has_gas = 1; m_nc.has_bndry_collar = 1; m_nc.has_face_torque = 1; m_nc.u_min = 1.0e-6;
                std::vector<double> r0_nc(12, 0.0), r1_nc(12, 0.0);
                for(int i = 0; i < 4; i++) {r0_nc[(size_t)i*3u] = r1_nc[(size_t)i*3u] = px[i]; r0_nc[(size_t)i*3u+1u] = r1_nc[(size_t)i*3u+1u] = py[i];}
                double w_nc = 0.0, dL_nc[3] = {1.0, 1.0, 1.0};
                if(!ml_cf_compute_work_dev(MPI_COMM_SELF, g_cf_ctx.ws, nc_m, r0_nc, r1_nc, m_nc, dt_nc, w_nc, dL_nc) ||
                   std::fabs(dL_nc[2]) > 1.0e-14 ||
                   !ml_cf_project_bounded_conservation(MPI_COMM_SELF, g_cf_ctx.ws, 1, nc_m, m_nc, dt_nc, nc_o)) {
                    ok = 0;
                } else {
                    double L1z_nc = 0.0;
                    for(int i = 0; i < 4; i++) {
                        L1z_nc += nc_m[(size_t)i].mass * (nc_o[(size_t)i].x1[0]*nc_o[(size_t)i].v1[1] -
                                                          nc_o[(size_t)i].x1[1]*nc_o[(size_t)i].v1[0]);
                    }
                    if(std::fabs(L1z_nc) > 1.0e-14) {ok = 0;}
                }
            }

            /* 5e. Open-boundary gas face-resolved cross-boundary torque veto check:
             *     Even when interior shell-to-interior forces cancel cell-total a_hyd to ZERO,
             *     a nonzero exterior face-resolved couple tau_bndry_face (AND missing has_face_torque)
             *     MUST be rejected by ml_cf_project_bounded_conservation()! */
            {
                std::vector<MlCfMemberState> bt_m(4);
                std::vector<MlCfMemberOut>   bt_o(4);
                const double dt_bt = 0.05;
                const double px[4] = { 0.8, -0.8,  0.0,  0.0};
                const double py[4] = { 0.0,  0.0,  0.8, -0.8};
                for(int i = 0; i < 4; i++) {
                    bt_m[(size_t)i].key  = {(uint64_t)(8400 + i), 0ULL, 0ULL};
                    bt_m[(size_t)i].mass = 0.25;
                    bt_m[(size_t)i].x[0] = px[i]; bt_m[(size_t)i].x[1] = py[i]; bt_m[(size_t)i].x[2] = 0.0;
                    /* Cell-total a_hyd == 0 (simulating exact shell-to-interior cancellation!) */
                    bt_m[(size_t)i].u = 1.0; bt_m[(size_t)i].rho = 1.0; bt_m[(size_t)i].h = 0.1;
                    bt_m[(size_t)i].is_gas = 1; bt_m[(size_t)i].is_bndry = 1;
                    bt_o[(size_t)i].x1[0] = px[i]; bt_o[(size_t)i].x1[1] = py[i]; bt_o[(size_t)i].x1[2] = 0.0;
                    bt_o[(size_t)i].u1 = 1.0; bt_o[(size_t)i].rho1 = 1.0; bt_o[(size_t)i].ok = 1;
                }
                MlCfPocketMeta m_bt{};
                m_bt.r_cut = 1.0; m_bt.G_const = 0.0; m_bt.has_gas = 1; m_bt.has_bndry_collar = 1; m_bt.u_min = 1.0e-6;
                /* Unmeasured face torque must fail closed: */
                if(ml_cf_project_bounded_conservation(MPI_COMM_SELF, g_cf_ctx.ws, 1, bt_m, m_bt, dt_bt, bt_o)) {ok = 0;}
                /* Nonzero exterior face couple despite a_hyd == 0 must also fail closed: */
                m_bt.has_face_torque = 1; m_bt.tau_bndry_face[2] = 8.0;
                if(ml_cf_project_bounded_conservation(MPI_COMM_SELF, g_cf_ctx.ws, 1, bt_m, m_bt, dt_bt, bt_o)) {ok = 0;}
            }

            /* 5b. Internal MFM face total-energy cancellation with unequal committed vs predicted velocities:
             *     Verify hydro_toplevel.cc primitive conversion (subtracting VelPred/a) cancels internal
             *     F_12 = -F_21, F_E,12 = -F_E,21 to machine precision even when P[i].Vel != VelPred! */
            {
                const double F12[3] = {1.3, -0.7, 0.4};
                const double FE12   = 2.15;
                const double m1 = 1.2, m2 = 0.8;
                const double vp1[3] = {0.5, -1.1, 0.3}, vp2[3] = {-0.9, 0.4, 1.2};
                const double vc_t[3] = {0.2, 0.3, -0.5};
                MlCfMemberState c1{}, c2{};
                c1.is_gas = 1; c1.mass = m1; c1.v[0] = 2.5; c1.v[1] = -3.0; c1.v[2] = 1.7; /* != vp1 */
                c2.is_gas = 1; c2.mass = m2; c2.v[0] = -1.4; c2.v[1] = 2.2; c2.v[2] = -0.8; /* != vp2 */
                for(int d = 0; d < 3; d++) {c1.a_hyd[d] = F12[d] / m1; c2.a_hyd[d] = -F12[d] / m2;}
                /* Native hydro_toplevel.cc:227 primitive conversion using VelPred (a=1): */
                c1.dtu_hyd_raw = ( FE12 - (vp1[0]*F12[0] + vp1[1]*F12[1] + vp1[2]*F12[2])) / m1;
                c2.dtu_hyd_raw = (-FE12 - (vp2[0]*(-F12[0]) + vp2[1]*(-F12[1]) + vp2[2]*(-F12[2]))) / m2;
                c1.etot_hyd_rate = c1.dtu_hyd_raw + c1.a_hyd[0]*vp1[0] + c1.a_hyd[1]*vp1[1] + c1.a_hyd[2]*vp1[2];
                c2.etot_hyd_rate = c2.dtu_hyd_raw + c2.a_hyd[0]*vp2[0] + c2.a_hyd[1]*vp2[1] + c2.a_hyd[2]*vp2[2];
                c1.has_etot_hyd_rate = 1;
                c2.has_etot_hyd_rate = 1;
                const double p_int_tot = m1 * ml_cf_com_bndry_power_rate(c1, vc_t[0], vc_t[1], vc_t[2]) +
                                         m2 * ml_cf_com_bndry_power_rate(c2, vc_t[0], vc_t[1], vc_t[2]);
                if(std::fabs(p_int_tot) > 1.0e-14) {ok = 0;}
            }

            /* 5c. Periodic seam-crossing image lift check: member at +0.49*L moving +0.02*L
             *     relative to ref0 MUST produce raw displacement +0.02*L (never -0.98*L)! */
            {
                std::vector<MlCfMemberState> pm_m(2);
                std::vector<MlCfMemberOut>   pm_o(2);
                pm_m[0].key = {9001ULL, 0ULL, 0ULL}; pm_m[0].mass = 1.0; pm_m[0].x[0] = 4.90; pm_m[0].v[0] =  2.0; pm_m[0].h = 0.5;
                pm_m[1].key = {9002ULL, 0ULL, 0ULL}; pm_m[1].mass = 1.0; pm_m[1].x[0] = 5.10; pm_m[1].v[0] = -2.0; pm_m[1].h = 0.5;
                pm_o[0].x1[0] = 5.10; pm_o[0].v1[0] =  2.0; pm_o[0].ok = 1;
                pm_o[1].x1[0] = 4.90; pm_o[1].v1[0] = -2.0; pm_o[1].ok = 1;
                MlCfPocketMeta m_pm{};
                m_pm.r_cut = 1.0; m_pm.G_const = 0.0; m_pm.box_L[0] = m_pm.box_L[1] = m_pm.box_L[2] = 10.0;
                m_pm.x_com[0] = 0.0; /* puts pm_m[0] at +0.49*L, pm_o[0] at +0.51*L across periodic seam! */
                if(!ml_cf_project_bounded_conservation(MPI_COMM_SELF, g_cf_ctx.ws, 1, pm_m, m_pm, 0.1, pm_o) ||
                   std::fabs((pm_o[0].x1[0] - pm_m[0].x[0]) - 0.20) > 1.0e-12 ||
                   std::fabs((pm_o[1].x1[0] - pm_m[1].x[0]) + 0.20) > 1.0e-12) {
                    ok = 0;
                }
            }

            /* 5d. Cubic-spline kernel regularity & exact MFM-HLLC 2-cell conservation/sign check:
             *     (a) |dW/dr| vanishes linearly as r -> 0 (no close-pair force blowup!).
             *     (b) For an ASYMMETRIC approaching pair (rho_i!=rho_j, P_i!=P_j, S_star!=0):
             *         repulsive acceleration (a_i < 0, a_j > 0), exact pairwise momentum conservation
             *         (m_i a_i + m_j a_j == 0), positive shock heating & log-density compression,
             *         and exact pairwise total energy conservation (dK/dt + dU/dt == 0 to < 1e-13)! */
            {
                const double r_small = 1.0e-4, r_med = 1.0e-3;
                const double dw1 = ml_cf_kernel_dWdr_over_r_dev(r_small, 1.0);
                const double dw2 = ml_cf_kernel_dWdr_over_r_dev(r_med,   1.0);
                const double f_small = std::fabs(dw1 * r_small);
                const double f_med   = std::fabs(dw2 * r_med);
                if(!(dw1 < 0.0) || !(dw2 < 0.0) || !(f_med > 0.0) || std::fabs((f_small / f_med) - 0.1) > 1.0e-2) {
                    ok = 0;
                }
                const double mi_t = 0.8, mj_t = 1.3, ri_t = 1.2, rj_t = 2.1, Pi_t = 0.7, Pj_t = 1.6;
                const double csi_t = std::sqrt((5.0/3.0) * Pi_t / ri_t), csj_t = std::sqrt((5.0/3.0) * Pj_t / rj_t);
                const double Ax_t = 0.4, Ay_t = -0.1, Az_t = 0.2;
                const double vi_t[3] = {1.1, -0.3, 0.2}, vj_t[3] = {-0.7, 0.4, -0.5};
                double aix=0, aiy=0, aiz=0, dui=0, dlnri=0;
                double ajx=0, ajy=0, ajz=0, duj=0, dlnrj=0;
                const double dvx_t = vj_t[0]-vi_t[0], dvy_t = vj_t[1]-vi_t[1], dvz_t = vj_t[2]-vi_t[2];
                /* Test with non-zero reconstructed face velocity offsets to verify exact conservation! */
                const double dvLx = -0.5*dvx_t + 0.08, dvLy = -0.5*dvy_t - 0.03, dvLz = -0.5*dvz_t + 0.02;
                const double dvRx =  0.5*dvx_t - 0.05, dvRy =  0.5*dvy_t + 0.04, dvRz =  0.5*dvz_t - 0.01;
                const double ui_t = Pi_t / ((2.0/3.0) * ri_t), uj_t = Pj_t / ((2.0/3.0) * rj_t);
                const bool ok_ij = ml_cf_mfm_hllc_pair_dev( Ax_t,  Ay_t,  Az_t,  dvx_t,  dvy_t,  dvz_t,
                                                            dvLx,  dvLy,  dvLz,  dvRx,  dvRy,  dvRz,
                                                           mi_t, ri_t, rj_t, Pi_t, Pj_t, ui_t, uj_t, csi_t, csj_t,
                                                           ri_t, rj_t, Pi_t, Pj_t, ui_t, uj_t, csi_t, csj_t,
                                                           -1.0, -0.05, -0.03, 1.5, 1.5, 0.0, 1.0, 1.0,
                                                           aix, aiy, aiz, dui, dlnri);
                const bool ok_ji = ml_cf_mfm_hllc_pair_dev(-Ax_t, -Ay_t, -Az_t, -dvx_t, -dvy_t, -dvz_t,
                                                            dvRx,  dvRy,  dvRz,  dvLx,  dvLy,  dvLz,
                                                           mj_t, rj_t, ri_t, Pj_t, Pi_t, uj_t, ui_t, csj_t, csi_t,
                                                           rj_t, ri_t, Pj_t, Pi_t, uj_t, ui_t, csj_t, csi_t,
                                                           -1.0, -0.03, -0.05, 1.5, 1.5, 0.0, 1.0, 1.0,
                                                           ajx, ajy, ajz, duj, dlnrj);
                double bx_f = 0.0, by_f = 0.0, bz_f = 0.0, bdu_f = 0.0, bdr_f = 0.0;
                const bool ok_bad = ml_cf_mfm_hllc_pair_dev(Ax_t, Ay_t, Az_t, 0.0, 0.0, 0.0,
                                                            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                                            mi_t, ri_t, rj_t, -1.0, -1.0, 0.0, 0.0, csi_t, csj_t,
                                                            ri_t, rj_t, -1.0, -1.0, 0.0, 0.0, csi_t, csj_t,
                                                            0.0, 0.0, 0.0, 1.5, 1.5, 0.0, 1.0, 1.0,
                                                            bx_f, by_f, bz_f, bdu_f, bdr_f);
                /* Stationary equal-pressure unequal-density contact: MUST produce zero density drift
                 * across all Riemann solvers (including KT with SLOPE_LIMITER_TOLERANCE=0)! */
                double sc_ax = 0.0, sc_ay = 0.0, sc_az = 0.0, sc_du = 0.0, sc_dlnr = 1.0;
                const double sc_csi = std::sqrt((5.0/3.0) * 1.0 / 1.0);
                const double sc_csj = std::sqrt((5.0/3.0) * 1.0 / 4.0);
                const bool ok_sc = ml_cf_mfm_hllc_pair_dev(Ax_t, Ay_t, Az_t, 0.0, 0.0, 0.0,
                                                           0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                                           1.0, 1.0, 4.0, 1.0, 1.0, 1.5, 0.375, sc_csi, sc_csj,
                                                           1.0, 4.0, 1.0, 1.0, 1.5, 0.375, sc_csi, sc_csj,
                                                           0.0, -0.05, -0.02, 1.5, 1.5, 0.0, 1.0, 1.0,
                                                           sc_ax, sc_ay, sc_az, sc_du, sc_dlnr);
                /* Slow contact pair verifying symmetric entropic face switch & machine-precision dK+dU==0! */
                double es_aix = 0.0, es_aiy = 0.0, es_aiz = 0.0, es_dui = 0.0, es_dri = 0.0;
                double es_ajx = 0.0, es_ajy = 0.0, es_ajz = 0.0, es_duj = 0.0, es_drj = 0.0;
                const double es_vi[3] = {0.01, 0.0, 0.0}, es_vj[3] = {-0.01, 0.0, 0.0};
                const double es_dvx = es_vj[0] - es_vi[0];
                const double es_csi = std::sqrt((5.0/3.0) * 1.005 / 1.0);
                const double es_csj = std::sqrt((5.0/3.0) * 1.000 / 1.2);
                const double es_ui  = 1.005 / ((2.0/3.0) * 1.0), es_uj = 1.000 / ((2.0/3.0) * 1.2);
                const bool ok_esi = ml_cf_mfm_hllc_pair_dev( 0.5, 0.0, 0.0,  es_dvx, 0.0, 0.0,
                                                            -0.5*es_dvx, 0.0, 0.0,  0.5*es_dvx, 0.0, 0.0,
                                                            0.9, 1.0, 1.2, 1.005, 1.000, es_ui, es_uj, es_csi, es_csj,
                                                            1.0, 1.2, 1.005, 1.000, es_ui, es_uj, es_csi, es_csj,
                                                            -0.02, -0.06, -0.04, 1.5, 1.5, 0.0, 1.0, 1.0,
                                                            es_aix, es_aiy, es_aiz, es_dui, es_dri);
                const bool ok_esj = ml_cf_mfm_hllc_pair_dev(-0.5, 0.0, 0.0, -es_dvx, 0.0, 0.0,
                                                             0.5*es_dvx, 0.0, 0.0, -0.5*es_dvx, 0.0, 0.0,
                                                            1.1, 1.2, 1.0, 1.000, 1.005, es_uj, es_ui, es_csj, es_csi,
                                                            1.2, 1.0, 1.000, 1.005, es_uj, es_ui, es_csj, es_csi,
                                                            -0.02, -0.04, -0.06, 1.5, 1.5, 0.0, 1.0, 1.0,
                                                            es_ajx, es_ajy, es_ajz, es_duj, es_drj);
                const double es_dK = 0.9 * (es_vi[0] * es_aix) + 1.1 * (es_vj[0] * es_ajx);
                const double es_dU = 0.9 * es_dui + 1.1 * es_duj;
                const double dp_err = std::fabs(mi_t*aix + mj_t*ajx) + std::fabs(mi_t*aiy + mj_t*ajy) + std::fabs(mi_t*aiz + mj_t*ajz);
                const double dK_dt  = mi_t*(vi_t[0]*aix + vi_t[1]*aiy + vi_t[2]*aiz)
                                    + mj_t*(vj_t[0]*ajx + vj_t[1]*ajy + vj_t[2]*ajz);
                const double dU_dt  = mi_t*dui + mj_t*duj;
                /* Verify exact HLLC Rankine-Hugoniot shock star pressure P* > max(Pi, Pj) under compression! */
                const double P_star_eff = -(mi_t * aix) / Ax_t;
                if(!ok_ij || !ok_ji || ok_bad || !ok_sc || std::fabs(sc_dlnr) > 1.0e-15 ||
                   !ok_esi || !ok_esj || std::fabs(es_dK + es_dU) > 1.0e-13 * (std::fabs(es_dU) + 1.0e-12) ||
                   !(P_star_eff > std::max(Pi_t, Pj_t)) || !(aix < 0.0) || !(ajx > 0.0) ||
                   !(dU_dt > 0.0) || !(dlnri + dlnrj > 0.0) ||
                   dp_err > 1.0e-13 || std::fabs(dK_dt + dU_dt) > 1.0e-13 * std::fabs(dU_dt)) {
                    ok = 0;
                }
            }

            /* 5e. Mode 2 Heun-KDK substep refinement convergence check on compressing gas:
             *     Verify v, rho, and u converge monotonically under substep refinement (1x -> 2x -> 4x vs 16x)! */
            {
                const int N_CG = 16;
                std::vector<MlCfMemberState> cg_all((size_t)N_CG);
                MlCfPocketMeta m_cg{};
                m_cg.r_cut = 1.0; m_cg.G_const = 0.0; m_cg.gamma_gas = 5.0 / 3.0;
                m_cg.u_min = 1.0e-4; m_cg.has_gas = 1;
                for(int i = 0; i < N_CG; i++) {
                    const double th = 2.0 * M_PI * (double)i / (double)N_CG;
                    const double rad = 0.40 + 0.04 * (double)(i % 3);
                    const double zz  = 0.10 * ((i % 2 == 0) ? 1.0 : -1.0);
                    cg_all[(size_t)i].key = {(uint64_t)(9000 + i), 0ULL, 0ULL};
                    cg_all[(size_t)i].x[0] = rad * std::cos(th);
                    cg_all[(size_t)i].x[1] = rad * std::sin(th);
                    cg_all[(size_t)i].x[2] = zz;
                    /* Smooth subsonic inward compression (avoids crossing the discrete MFM entropic face switch) */
                    cg_all[(size_t)i].v[0] = -0.35 * cg_all[(size_t)i].x[0];
                    cg_all[(size_t)i].v[1] = -0.35 * cg_all[(size_t)i].x[1];
                    cg_all[(size_t)i].v[2] = -0.35 * cg_all[(size_t)i].x[2];
                    cg_all[(size_t)i].mass = 0.05;
                    cg_all[(size_t)i].h = 0.45;
                    cg_all[(size_t)i].h_kernel = 0.90;
                    cg_all[(size_t)i].eps_grav = 0.05;
                    cg_all[(size_t)i].dt_loc = 0.01;
                    cg_all[(size_t)i].is_gas = 1;
                    cg_all[(size_t)i].rho = 1.0;
                    cg_all[(size_t)i].u = 1.0;
                    cg_all[(size_t)i].gamma_eos = 5.0 / 3.0;
                    cg_all[(size_t)i].cs = std::sqrt((5.0 / 3.0) * (2.0 / 3.0) * 1.0);
                }
                const double dt_cg = 0.04;
                std::vector<double> ub_cg((size_t)N_CG, 1.0), duc_cg((size_t)N_CG, 0.0);
                std::vector<MlCfMemberOut> o1((size_t)N_CG), o2((size_t)N_CG), o4((size_t)N_CG), oref((size_t)N_CG);
                if(!g_cf_ctx.ws.ensure((size_t)N_CG)) {
                    ok = 0;
                } else {
                    auto run_cg = [&](int mult, std::vector<MlCfMemberOut> &out_v) -> bool {
                        const MlCfExecSpace fg_cg = cf_fg_exec();
                        for(int i = 0; i < N_CG; i++) {
                            g_cf_ctx.ws.h_mem(i) = cg_all[(size_t)i];
                            g_cf_ctx.ws.h_duc(i) = duc_cg[(size_t)i];
                        }
                        Kokkos::deep_copy(fg_cg, Kokkos::subview(g_cf_ctx.ws.d_mem, std::make_pair(0, N_CG)),
                                          Kokkos::subview(g_cf_ctx.ws.h_mem, std::make_pair(0, N_CG)));
                        Kokkos::deep_copy(fg_cg, Kokkos::subview(g_cf_ctx.ws.d_duc, std::make_pair(0, N_CG)),
                                          Kokkos::subview(g_cf_ctx.ws.h_duc, std::make_pair(0, N_CG)));
                        fg_cg.fence();
                        const bool step_ok = ml_cf_propose_classical_kdk_dev(MPI_COMM_SELF, g_cf_ctx.ws, cg_all, m_cg, dt_cg, 0.01, mult);
                        Kokkos::deep_copy(fg_cg, Kokkos::subview(g_cf_ctx.ws.h_out, std::make_pair(0, N_CG)),
                                          Kokkos::subview(g_cf_ctx.ws.d_out, std::make_pair(0, N_CG)));
                        fg_cg.fence();
                        for(int i = 0; i < N_CG; i++) {out_v[(size_t)i] = g_cf_ctx.ws.h_out(i);}
                        return step_ok;
                    };
                    if(!run_cg(1, o1) || !run_cg(2, o2) || !run_cg(4, o4) || !run_cg(16, oref)) {ok = 0;}
                    /* Known-negative evolving-CFL guard check: huge dt_w=2.0 with dt_loc=0.5 MUST fail CFL! */
                    if(ml_cf_propose_classical_kdk_dev(MPI_COMM_SELF, g_cf_ctx.ws, cg_all, m_cg, 2.0, 0.5, 1)) {ok = 0;}
                    for(int i = 0; i < N_CG; i++) {
                        if(!o1[(size_t)i].ok || !o2[(size_t)i].ok || !o4[(size_t)i].ok || !oref[(size_t)i].ok) {ok = 0;}
                    }
                    auto max_errs = [&](const std::vector<MlCfMemberOut> &o, double &ev, double &er, double &eu) {
                        ev = er = eu = 0.0;
                        for(int i = 0; i < N_CG; i++) {
                            const double dv = std::sqrt(
                                (o[(size_t)i].v1[0] - oref[(size_t)i].v1[0])*(o[(size_t)i].v1[0] - oref[(size_t)i].v1[0]) +
                                (o[(size_t)i].v1[1] - oref[(size_t)i].v1[1])*(o[(size_t)i].v1[1] - oref[(size_t)i].v1[1]) +
                                (o[(size_t)i].v1[2] - oref[(size_t)i].v1[2])*(o[(size_t)i].v1[2] - oref[(size_t)i].v1[2]));
                            const double dr = std::fabs(o[(size_t)i].rho1 - oref[(size_t)i].rho1);
                            const double du = std::fabs(o[(size_t)i].u1   - oref[(size_t)i].u1);
                            if(dv > ev) {ev = dv;} if(dr > er) {er = dr;} if(du > eu) {eu = du;}
                        }
                    };
                    double ev1=0, er1=0, eu1=0, ev2=0, er2=0, eu2=0, ev4=0, er4=0, eu4=0;
                    max_errs(o1, ev1, er1, eu1);
                    max_errs(o2, ev2, er2, eu2);
                    max_errs(o4, ev4, er4, eu4);
                    /* Every quantity (v, rho, u) must show genuine non-zero compression and 2nd-order refinement! */
                    if(!(ev1 > 0.0) || !(er1 > 0.0) || !(eu1 > 0.0) ||
                       !(ev2 < 0.4 * ev1) || !(er2 < 0.4 * er1) || !(eu2 < 0.4 * eu1) ||
                       !(ev4 < 0.4 * ev2) || !(er4 < 0.4 * er2) || !(eu4 < 0.4 * eu2)) {
                        ok = 0;
                    }
                }
            }

            /* 6. Member length-scale, neighbor search, & h=0 collisionless cap check:
             *    (a) Gas keeps exact h regardless of eps_grav; h=0 collisionless uses 2.8*eps_grav.
             *    (b) Neighbor summaries are non-empty on h=0 collisionless members (known-positive vs
             *        old 1e-12 radius) and deploy baseline stays aligned with ml_cf_kinematic_baseline.
             *    (c) Mode 1 learned position residual on h=0 collisionless members is NOT zeroed! */
            {
                MlCfMemberState g_chk{}; g_chk.is_gas = 1; g_chk.h = 0.01; g_chk.eps_grav = 0.50;
                MlCfMemberState d_chk{}; d_chk.is_gas = 0; d_chk.h = 0.0;  d_chk.eps_grav = 0.12;
                if(std::fabs(ml_cf_member_length(g_chk) - 0.01) > 1.0e-15 ||
                   std::fabs(ml_cf_member_length(d_chk) - 2.8 * 0.12) > 1.0e-15) {
                    ok = 0;
                }
            }
            std::vector<MlCfMemberState> dm_h0 = all_dm;
            for(auto &s : dm_h0) {s.h = 0.0; s.eps_grav = 0.12; s.a_grav[0] = -2.0 * s.x[0];}
            if(!g_cf_ctx.ws.ensure((size_t)N_SG)) {
                ok = 0;
            } else {
                MlCfPocketMeta m_h0 = m_dm; m_h0.r_cut = 1.0;
                MlCfExecSpace fg_e = cf_fg_exec();
                MlCfGridParams gp_h0 = ml_cf_build_grid_and_upload(g_cf_ctx.ws, dm_h0, m_h0);
                ml_cf_compute_ngb_summaries_dev(g_cf_ctx.ws, N_SG, gp_h0, m_h0);
                Kokkos::deep_copy(fg_e, g_cf_ctx.ws.h_ngb, g_cf_ctx.ws.d_ngb);
                fg_e.fence();
                auto h_ngb_h0 = g_cf_ctx.ws.h_ngb;
                int ngb_nonempty = 0;
                for(int i = 0; i < N_SG; i++) {if(h_ngb_h0(i).n_ngb > 0) {ngb_nonempty++;}}
                if(ngb_nonempty == 0) {ok = 0;}
                MlCfScales sc_h0 = ml_cf_compute_scales(dm_h0, m_h0);
                MlModelIdentity id_k{}; MlModelLease l_k{}; MlCfNormAux na_k{};
                const bool got_id    = (g_cf_ctx.op_kin >= 0) &&
                                       ml_engine_get_published_identity(g_cf_ctx.op_kin, 0, id_k) &&
                                       (id_k.generation > 0ULL);
                const bool got_lease = got_id &&
                                       ml_engine_acquire_lease_pinned_raw(g_cf_ctx.op_kin, 0, &fg_e, id_k, l_k, false);
                if(!got_lease || l_k.dev_params == nullptr ||
                   !ml_cf_unpack_aux(l_k.host_aux, l_k.arch.n_aux, ML_CF_KIN_IN, ML_CF_KIN_OUT, na_k)) {
                    ok = 0;
                } else {
                    MlArchSpec d_a{}; MlCfNormAux d_n{};
                    ml_cf_propose_o1_gpu_dev(g_cf_ctx.ws, N_SG, m_h0, sc_h0, dt_sg,
                                             false, d_a, nullptr, d_n, false, d_a, nullptr, d_n);
                    Kokkos::deep_copy(fg_e, g_cf_ctx.ws.h_out, g_cf_ctx.ws.d_out);
                    fg_e.fence();
                    auto h_o0 = g_cf_ctx.ws.h_out;
                    std::vector<double> x_m3((size_t)N_SG);
                    for(int i = 0; i < N_SG; i++) {
                        x_m3[(size_t)i] = h_o0(i).x1[0];
                        double dtk_chk = 0.0, xb_chk[3] = {0,0,0}, vb_chk[3] = {0,0,0};
                        ml_cf_kinematic_baseline(dm_h0[(size_t)i], sc_h0.v_sc, dt_sg, dtk_chk, xb_chk, vb_chk);
                        for(int d = 0; d < 3; d++) {
                            if(std::fabs(h_o0(i).x1[d] - xb_chk[d]) > 1.0e-14 ||
                               std::fabs(h_o0(i).v1[d] - vb_chk[d]) > 1.0e-14) {ok = 0;}
                        }
                    }
                    ml_cf_propose_o1_gpu_dev(g_cf_ctx.ws, N_SG, m_h0, sc_h0, dt_sg,
                                             true, l_k.arch, l_k.dev_params, na_k, false, d_a, nullptr, d_n);
                    Kokkos::deep_copy(fg_e, g_cf_ctx.ws.h_out, g_cf_ctx.ws.d_out);
                    fg_e.fence();
                    auto h_o1 = g_cf_ctx.ws.h_out;
                    double max_dx_h0 = 0.0;
                    for(int i = 0; i < N_SG; i++) {max_dx_h0 = std::max(max_dx_h0, std::fabs(h_o1(i).x1[0] - x_m3[(size_t)i]));}
                    if(!(max_dx_h0 > 1.0e-10)) {ok = 0;}
                }
                if(got_lease) {(void)ml_engine_release_lease_raw(l_k, &fg_e);}
            }

            /* 7. Second-order convergence + stiff equilibrium-crossing guard for log-Richardson cooling:
             *    (a) Smooth nonlinear cooling du/dt = -2.0 * (u^1.5 - 0.1^1.5) over T=0.4:
             *        halving dt (N=8 -> N=16) must drop error against N=512 reference by >= 3.5x (O(dt^2)).
             *    (b) Stiff equilibrium-crossing regression: du/dt = -lambda*(u - 1), u0=2, lambda*dt=10
             *        (u1=12/11, u2=37/36 -> raw u2^2/u1=0.9683 < 1.0): rate-sign check MUST reject
             *        crossing and return exact u2=37/36 > 1.0 (plus heating mirror u0=0.5 <= 1.0)! */
            {
                auto cool_rate_nl = [](double u) -> double {
                    return -2.0 * (std::pow(std::max(1.0e-6, u), 1.5) - std::pow(0.1, 1.5));
                };
                auto be_cool_step = [](double u0, double dt) -> double {
                    const double u_eq = 0.1, k_c = 2.0, eq15 = std::pow(u_eq, 1.5);
                    double u = u0;
                    for(int it = 0; it < 20; it++) {
                        const double f  = u - u0 + dt * k_c * (std::pow(u, 1.5) - eq15);
                        const double df = 1.0 + 1.5 * dt * k_c * std::sqrt(u);
                        u = std::max(1.0e-6, u - f / df);
                    }
                    return u;
                };
                auto run_rich = [&](int n_steps) -> double {
                    const double dt = 0.4 / (double)n_steps;
                    double u = 1.0;
                    for(int s = 0; s < n_steps; s++) {
                        const double u1    = be_cool_step(u, dt);
                        const double um    = be_cool_step(u, 0.5 * dt);
                        const double u2    = be_cool_step(um, 0.5 * dt);
                        const double ucand = ml_cf_richardson_log_candidate(u, u1, u2, 1.0e-6);
                        u = ml_cf_richardson_accept_noncrossing(u, u2, ucand, cool_rate_nl(ucand), 1.0e-6);
                    }
                    return u;
                };
                const double u_ref = run_rich(512);
                const double e8    = std::fabs(run_rich(8)  - u_ref);
                const double e16   = std::fabs(run_rich(16) - u_ref);
                const double e_be8 = std::fabs([&]() {
                    double u = 1.0;
                    for(int s = 0; s < 8; s++) {u = be_cool_step(u, 0.4 / 8.0);}
                    return u;
                }() - u_ref);
                if(!std::isfinite(e8) || !std::isfinite(e16) || !(e16 > 0.0) ||
                   !(e8 / e16 >= 3.5) || !(e8 < 0.25 * e_be8)) {
                    ok = 0;
                }
                /* Stiff linear relaxation du/dt = -10*(u - 1) at dt=1 (lambda*dt=10):
                 * Explicitly assert BOTH raw candidates cross u_eq=1.0 AND both guarded calls reject
                 * extrapolation and return exact u2 (plus NaN probe status rejects extrapolation!). */
                {
                    const double u0 = 2.0, u1 = 12.0 / 11.0, u2 = 37.0 / 36.0;
                    const double uc = ml_cf_richardson_log_candidate(u0, u1, u2, 1.0e-6);
                    bool acc_c = true;
                    const double uf = ml_cf_richardson_accept_noncrossing(u0, u2, uc, -10.0 * (uc - 1.0), 1.0e-6, &acc_c);
                    if(!(uc < 1.0) || acc_c || !(uf > 1.0) || std::fabs(uf - u2) > 1.0e-14) {ok = 0;}
                }
                {
                    const double u0 = 0.5, u1 = (u0 + 10.0) / 11.0;
                    const double um = (u0 + 5.0) / 6.0, u2 = (um + 5.0) / 6.0;
                    const double uc = ml_cf_richardson_log_candidate(u0, u1, u2, 1.0e-6);
                    bool acc_h = true;
                    const double uf = ml_cf_richardson_accept_noncrossing(u0, u2, uc, -10.0 * (uc - 1.0), 1.0e-6, &acc_h);
                    if(!(uc > 1.0) || acc_h || !(uf < 1.0) || std::fabs(uf - u2) > 1.0e-14) {ok = 0;}
                }
                {
                    /* Production probe_valid_out handoff regression:
                     * (a) Invalid probe (probe_ok=0) with finite default rate=0.0 MUST reject
                     *     extrapolation and return exact (u2, ne2) (never u_cand or ne_cand!).
                     * (b) Valid non-crossing probe (probe_ok=1, rate=+0.5 cooling) accepts (u_cand, ne_cand).
                     * (c) Valid crossing probe (probe_ok=1, rate=-0.5 heating on cooling step) returns (u2, ne2). */
                    const double u0 = 2.0, u1 = 1.9, u2 = 1.85, ne2 = 0.42, ne_cand = 0.77;
                    const double uc = ml_cf_richardson_log_candidate(u0, u1, u2, 1.0e-6);
                    double u_inv = 0.0, ne_inv = 0.0, u_ok = 0.0, ne_ok = 0.0, u_x = 0.0, ne_x = 0.0;
                    ml_cf_richardson_select_with_probe(u0, u2, uc, ne2, ne_cand, 0.0, 0u, 1.0e-6, u_inv, ne_inv);
                    ml_cf_richardson_select_with_probe(u0, u2, uc, ne2, ne_cand, +0.5, 1u, 1.0e-6, u_ok, ne_ok);
                    ml_cf_richardson_select_with_probe(u0, u2, uc, ne2, ne_cand, -0.5, 1u, 1.0e-6, u_x, ne_x);
                    if(!(uc < u2) ||
                       !(u_inv == u2) || !(ne_inv == ne2) ||
                       !(u_ok  == uc) || !(ne_ok  == ne_cand) ||
                       !(u_x   == u2) || !(ne_x   == ne2)) {
                        ok = 0;
                    }
                }
            }
        }
    }

    int g_ok = 0;
    MPI_Allreduce(&ok, &g_ok, 1, MPI_INT, MPI_LAND, comm);
    if(rank == 0) {
        printf("ML_OP_CORE_FLOW_UNIT: %s (rot_err=%.2e m1_pos=%.4e m3_pos=%.4e dP=%.2e dL=%.2e dE=%.2e)\n",
               g_ok ? "PASS" : "FAIL", max_rot_err, m1_err, m3_err, dP_err, dL_err, dE_err);
        fflush(stdout);
    }
    return (g_ok != 0);
}
#endif

#endif /* ML_NEURAL_POTENTIAL */
