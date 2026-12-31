/* Multi-Clump L1 Deep-Hierarchy Gravity Propagator.
 *
 * Implements the unified scale-free, zero-refusal multi-clump gravitational base-propagator
 * for L1 sub-window transactions:
 *   - Deterministic scale-free spatial clump partitioning (1 <= K_clump <= 16) with iterative
 *     fixed-point well-separatedness merge (d_cc' >= 2*(r_max,c + r_max,c')) and live
 *     per-microstep separation & R_31 containment guards.
 *   - Direct tiny-N clumps (1 <= N_c <= 512): fused single MPI_Allgatherv across all direct
 *     clumps, native cubic-spline softening + AGS_Zeta + TreePM erfc short-range cutoff,
 *     exact analytical pairwise Hermite jerk, and SINGLE_STAR_TIMESTEPPING binary sub-cycling.
 *   - Multipole + Head::Potential clumps (N_c > 512): multiplicity-4 C^2-folded cubic B-spline
 *     nodal basis (phi_tilde_0 = B_0 + B_1 + B_2, 34 -> 32), Greville radii R_eff[0..31],
 *     dimensionless regular orthonormal solid harmonics (adaptive l_max in {2, 4} for c/a < 0.5),
 *     addition-theorem-normalized adaptive 16-pt Gauss-Legendre K_l^harm(R_a, R_b), analytic
 *     i=i self-force removal, exact COM-Jacobian subtraction, and full moving-source
 *     material-derivative Hermite jerk.
 *   - Inter-clump full central second-moment Hamiltonian (trace included) with degree-7 C^3
 *     septic smoothstep taper on [0.95*rcut, rcut] under PMGRID.
 *   - Operator-consistent symplectic gravitational BRIDGE split (H_grav = H_slow + H_fast,
 *     recursive up to depth 4) composed separately with shared native non-grav gas kicks and
 *     exact-inverted per-particle Boris Coriolis under BOX_SHEARING.
 */

#include <Kokkos_Core.hpp>
#include "ml_deep_rollout_grav.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifndef GIZMO_GPU_FUNCTION
#define GIZMO_GPU_FUNCTION KOKKOS_FUNCTION
#endif
#ifndef GIZMO_ML_STANDALONE_TEST
#include "../declarations/precompiler_logic.h"
#include "../declarations/constants.h"
#else
#if (defined(BOX_SPATIAL_DIMENSION) && (BOX_SPATIAL_DIMENSION == 1)) || defined(ONEDIM)
#define NUMDIMS 1
#elif (defined(BOX_SPATIAL_DIMENSION) && (BOX_SPATIAL_DIMENSION == 2)) || defined(TWODIMS) || \
      (defined(BOX_SHEARING) && ((BOX_SHEARING == 1) || (BOX_SHEARING == 2)))
#define NUMDIMS 2
#else
#define NUMDIMS 3
#endif
#endif
#include "../mesh/kernel.h"

namespace ml_deep_grav {

namespace {

using ExecSpace = Kokkos::DefaultExecutionSpace;

/* ============================================================================
 * 1. Native Kernel Gravity (All KERNEL_FUNCTION 1..9) & TreePM Short-Range
 *    (Direct reuse of src/mesh/kernel.h + src/gravity/gravtree_force_kernel.h)
 * ============================================================================ */

KOKKOS_INLINE_FUNCTION double periodic_wrap_delta(double d, double box, bool periodic)
{
    if(!periodic || box <= 0.0) {return d;}
    const double half = 0.5 * box;
    if(d >  half) {d -= box;}
    if(d < -half) {d += box;}
    return d;
}

KOKKOS_INLINE_FUNCTION double periodic_wrap_pos(double x, double box, bool periodic)
{
    if(!periodic || box <= 0.0) {return x;}
    while(x >= box) {x -= box;}
    while(x <  0.0) {x += box;}
    return x;
}

KOKKOS_INLINE_FUNCTION double native_kernel_grav_force(double r, double h)
{
    if(h <= 0.0 || r >= h) {return (r > 0.0) ? (1.0 / (r * r * r)) : 0.0;}
    const double hi  = 1.0 / h;
    const double hi3 = hi * hi * hi;
    return kernel_gravity(r * hi, hi, hi3, 1);
}

KOKKOS_INLINE_FUNCTION double native_kernel_grav_pot(double r, double h)
{
    if(h <= 0.0 || r >= h) {return (r > 0.0) ? (-1.0 / r) : 0.0;}
    const double hi  = 1.0 / h;
    const double hi3 = hi * hi * hi;
    return kernel_gravity(r * hi, hi, hi3, -1);
}

/* -(1/r) * d[native_kernel_grav_force(r, h)]/dr (exact native kernel_gravity mode == 2) */
KOKKOS_INLINE_FUNCTION double native_kernel_grav_tidal(double r, double h)
{
    if(h <= 0.0 || r >= h) {
        if(r <= 0.0) {return 0.0;}
        const double r2 = r * r;
        return 3.0 / (r2 * r2 * r);
    }
    const double hi  = 1.0 / h;
    const double hi3 = hi * hi * hi;
    return kernel_gravity(r * hi, hi, hi3, 2);
}

/* (dW/dr)/r and -(1/r)*d[(dW/dr)/r]/dr using native kernel_main() for ALL KERNEL_FUNCTION 1..9 */
KOKKOS_INLINE_FUNCTION void native_kernel_dWdr_and_deriv(double r, double h,
                                                         double &dWdr_over_r,
                                                         double &neg_invr_d_dWdr_over_r)
{
    if(h <= 0.0 || r >= h || r <= 0.0) {
        dWdr_over_r = 0.0;
        neg_invr_d_dWdr_over_r = 0.0;
        return;
    }
    const double hi  = 1.0 / h;
    const double hi3 = hi * hi * hi;
    const double hi4 = hi3 * hi;
    const double u   = r * hi;
    double wk = 0.0, dWdr = 0.0;
    kernel_main(u, hi3, hi4, &wk, &dWdr, 1);
    dWdr_over_r = dWdr / r;

    /* Dimensionless central difference in u on f(u) = (dW/dr)/(u*h) for exact jerk on all kernels */
    const double du = 1.0e-6;
    const double up = (u + du < 1.0 - 1.0e-8) ? (u + du) : (1.0 - 1.0e-8);
    const double um = (u - du > 1.0e-8) ? (u - du) : 1.0e-8;
    const double span = up - um;
    if(span > 1.0e-12) {
        double wp_p = 0.0, dw_p = 0.0, wp_m = 0.0, dw_m = 0.0;
        kernel_main(up, hi3, hi4, &wp_p, &dw_p, 1);
        kernel_main(um, hi3, hi4, &wp_m, &dw_m, 1);
        const double fp = dw_p / (up * h);
        const double fm = dw_m / (um * h);
        const double df_dr = ((fp - fm) / span) * hi;
        neg_invr_d_dWdr_over_r = -df_dr / r;
    } else {
        neg_invr_d_dWdr_over_r = 0.0;
    }
}

KOKKOS_INLINE_FUNCTION void pm_shortrange_factors(double r, double asmth,
                                                  double &f_pot, double &f_acc, double &f_tidal_extra)
{
    if(asmth <= 0.0) {
        f_pot = 1.0; f_acc = 1.0; f_tidal_extra = 0.0;
        return;
    }
    constexpr double kTwoOverSqrtPi = 1.1283791670955125739;
    const double u  = r / (2.0 * asmth);
    const double em = exp(-u * u);
    f_pot = erfc(u);
    f_acc = f_pot + kTwoOverSqrtPi * u * em;
    /* -(1/r) * df_acc/dr = (4/sqrt(pi)) * u^3 * exp(-u^2) / r^2 */
    f_tidal_extra = (r > 0.0) ? (2.0 * kTwoOverSqrtPi * u * u * u * em / (r * r)) : 0.0;
}

/* ============================================================================
 * 2. Adaptive 16-pt Gauss-Legendre & Shell Kernel K_l^harm(R_a, R_b)
 * ============================================================================ */

static inline double legendre_p(int l, double mu)
{
    if(l == 0) {return 1.0;}
    if(l == 1) {return mu;}
    if(l == 2) {return 0.5 * (3.0 * mu * mu - 1.0);}
    if(l == 3) {return 0.5 * mu * (5.0 * mu * mu - 3.0);}
    const double m2 = mu * mu;
    return 0.125 * (35.0 * m2 * m2 - 30.0 * m2 + 3.0);
}

static inline double gl16_eval_panel(double x0, double x1,
                                     double (*fn)(double, const void *), const void *ctx)
{
    static constexpr double kNodes[8] = {
        0.095012509837637440185, 0.281603550779258913230,
        0.458016777657227386342, 0.617876244402643748447,
        0.755404408355003033895, 0.865631202387831743880,
        0.944575023073232576078, 0.989400934991649932596
    };
    static constexpr double kWeights[8] = {
        0.189450610455068496285, 0.182603415044923588867,
        0.169156519395002538189, 0.149595988816576732081,
        0.124628971255533872052, 0.095158511682492784810,
        0.062253523938647892863, 0.027152459411754094852
    };
    const double mid  = 0.5 * (x0 + x1);
    const double half = 0.5 * (x1 - x0);
    double sum = 0.0;
    for(int i = 0; i < 8; i++) {
        const double dx = half * kNodes[i];
        sum += kWeights[i] * (fn(mid - dx, ctx) + fn(mid + dx, ctx));
    }
    return half * sum;
}

static double gl16_adaptive_rec(double x0, double x1, double whole, double tol, int depth,
                                double (*fn)(double, const void *), const void *ctx,
                                bool &converged)
{
    const double xm    = 0.5 * (x0 + x1);
    const double left  = gl16_eval_panel(x0, xm, fn, ctx);
    const double right = gl16_eval_panel(xm, x1, fn, ctx);
    const double fine  = left + right;
    const double err   = std::fabs(fine - whole);
    if(err <= tol) {return fine;}
    if(depth <= 0) {
        if(err > 100.0 * tol) {converged = false;}
        return fine;
    }
    return gl16_adaptive_rec(x0, xm, left,  0.5 * tol, depth - 1, fn, ctx, converged)
         + gl16_adaptive_rec(xm, x1, right, 0.5 * tol, depth - 1, fn, ctx, converged);
}

struct ShellKernelCtx {
    int    l;
    double a2_b2_e2;
    double inv_2ab;
    double two_ab;
    bool   pm_active;
    double inv_2rs;
    double rcut;
    bool   use_spline;
    double H_soft;
    double inv_H;
};

static inline double spline_s_vsoft(double s, double H_soft, double inv_H)
{
    if(!(H_soft > 0.0) || s >= H_soft) {return 1.0;}
    const double u = s * inv_H;
    if(!(u > 0.0)) {return 0.0;}
    return -u * kernel_gravity(u, 1.0, 1.0, -1);
}

static inline double spline_vsoft(double s, double H_soft, double inv_H)
{
    if(!(H_soft > 0.0) || s >= H_soft) {return (s > 0.0) ? (1.0 / s) : 0.0;}
    const double u = s * inv_H;
    return -kernel_gravity(u, inv_H, inv_H * inv_H * inv_H, -1);
}

static double shell_kernel_s_integrand(double s, const void *p)
{
    const auto &c = *static_cast<const ShellKernelCtx *>(p);
    const double mu  = std::clamp((c.a2_b2_e2 - s * s) * c.inv_2ab, -1.0, 1.0);
    const double fsr = c.pm_active ? std::erfc(s * c.inv_2rs) : 1.0;
    const double sv  = c.use_spline ? spline_s_vsoft(s, c.H_soft, c.inv_H) : 1.0;
    return sv * fsr * legendre_p(c.l, mu);
}

static double shell_kernel_mu_integrand(double mu, const void *p)
{
    const auto &c = *static_cast<const ShellKernelCtx *>(p);
    const double s2 = c.a2_b2_e2 - c.two_ab * mu;
    const double s  = std::sqrt((s2 > 0.0) ? s2 : 0.0);
    if(c.pm_active && c.rcut > 0.0 && s >= c.rcut) {return 0.0;}
    const double fsr = c.pm_active ? std::erfc(s * c.inv_2rs) : 1.0;
    const double vs  = c.use_spline ? spline_vsoft(s, c.H_soft, c.inv_H)
                                    : ((s > 0.0) ? (1.0 / s) : 0.0);
    return vs * fsr * legendre_p(c.l, mu);
}

/* ============================================================================
 * 3. Orthonormal Real Regular Solid Spherical Harmonics R_{lm}(x, y, z)
 *    with Exact 1st & 2nd Cartesian Derivatives for l in [0..4]
 *    R_{lm}(r) = r^l * Y_{lm}(r_hat), where int_{S^2} Y_{lm} Y_{l'm'} dOmega = delta.
 *    Satisfies sum_{m=-l}^l R_{lm}(r1) R_{lm}(r2) = ((2l+1)/(4*pi)) (r1*r2)^l P_l(cos theta).
 * ============================================================================ */

KOKKOS_INLINE_FUNCTION int mode_degree_l(int mode)
{
    if(mode == 0) {return 0;}
    if(mode < 4)  {return 1;}
    if(mode < 9)  {return 2;}
    if(mode < 16) {return 3;}
    return 4;
}

KOKKOS_INLINE_FUNCTION void eval_orthonormal_solid_harmonics(
    double x, double y, double z, int l_max, bool need_hess,
    double R[kNModesL4],
    double dR[kNModesL4][3],
    double d2R[kNModesL4][6]) /* [xx, xy, xz, yy, yz, zz] */
{
    /* Precomputed normalization constants sqrt((2l+1)/(4*pi)) */
    constexpr double kC0 = 0.28209479177387814347; /* sqrt(1/(4*pi)) */
    constexpr double kC1 = 0.48860251190291992159; /* sqrt(3/(4*pi)) */
    constexpr double kC2 = 0.63078313050504001212; /* sqrt(5/(4*pi)) */
    constexpr double kC3 = 0.74635266518023078212; /* sqrt(7/(4*pi)) */
    constexpr double kC4 = 0.84628437532163448204; /* sqrt(9/(4*pi)) */

    const double x2 = x * x, y2 = y * y, z2 = z * z;
    const double xy = x * y, xz = x * z, yz = y * z;

    /* l = 0: mode 0 */
    R[0] = kC0;
    dR[0][0] = 0.0; dR[0][1] = 0.0; dR[0][2] = 0.0;
    if(need_hess) {for(int h = 0; h < 6; h++) {d2R[0][h] = 0.0;}}

    /* l = 1: modes 1 (z), 2 (x), 3 (y) */
    R[1] = kC1 * z; dR[1][0] = 0.0; dR[1][1] = 0.0; dR[1][2] = kC1;
    R[2] = kC1 * x; dR[2][0] = kC1; dR[2][1] = 0.0; dR[2][2] = 0.0;
    R[3] = kC1 * y; dR[3][0] = 0.0; dR[3][1] = kC1; dR[3][2] = 0.0;
    if(need_hess) {
        for(int m = 1; m <= 3; m++) {for(int h = 0; h < 6; h++) {d2R[m][h] = 0.0;}}
    }

    /* l = 2: modes 4..8 */
    constexpr double kS3   = 1.7320508075688772935;
    constexpr double kC2h  = 0.5 * kC2;
    constexpr double kC2s3 = kC2 * kS3;
    constexpr double kC2h3 = 0.5 * kC2 * kS3;

    /* m=4: c2 * 0.5*(2z^2 - x^2 - y^2) */
    R[4]     = kC2h * (2.0 * z2 - x2 - y2);
    dR[4][0] = -kC2 * x;
    dR[4][1] = -kC2 * y;
    dR[4][2] =  2.0 * kC2 * z;
    /* m=5: c2 * sqrt(3) * x*z */
    R[5]     = kC2s3 * xz;
    dR[5][0] = kC2s3 * z; dR[5][1] = 0.0; dR[5][2] = kC2s3 * x;
    /* m=6: c2 * sqrt(3) * y*z */
    R[6]     = kC2s3 * yz;
    dR[6][0] = 0.0; dR[6][1] = kC2s3 * z; dR[6][2] = kC2s3 * y;
    /* m=7: c2 * (sqrt(3)/2) * (x^2 - y^2) */
    R[7]     = kC2h3 * (x2 - y2);
    dR[7][0] =  kC2s3 * x; dR[7][1] = -kC2s3 * y; dR[7][2] = 0.0;
    /* m=8: c2 * sqrt(3) * x*y */
    R[8]     = kC2s3 * xy;
    dR[8][0] = kC2s3 * y; dR[8][1] = kC2s3 * x; dR[8][2] = 0.0;

    if(need_hess) {
        d2R[4][0] = -kC2; d2R[4][1] = 0.0;   d2R[4][2] = 0.0;
        d2R[4][3] = -kC2; d2R[4][4] = 0.0;   d2R[4][5] = 2.0 * kC2;

        d2R[5][0] = 0.0;  d2R[5][1] = 0.0;   d2R[5][2] = kC2s3;
        d2R[5][3] = 0.0;  d2R[5][4] = 0.0;   d2R[5][5] = 0.0;

        d2R[6][0] = 0.0;  d2R[6][1] = 0.0;   d2R[6][2] = 0.0;
        d2R[6][3] = 0.0;  d2R[6][4] = kC2s3; d2R[6][5] = 0.0;

        d2R[7][0] =  kC2s3; d2R[7][1] = 0.0; d2R[7][2] = 0.0;
        d2R[7][3] = -kC2s3; d2R[7][4] = 0.0; d2R[7][5] = 0.0;

        d2R[8][0] = 0.0;  d2R[8][1] = kC2s3; d2R[8][2] = 0.0;
        d2R[8][3] = 0.0;  d2R[8][4] = 0.0;   d2R[8][5] = 0.0;
    }

    if(l_max < 3) {return;}

    /* l = 3: modes 9..15 */
    constexpr double k3_0  = kC3 * 0.5;
    constexpr double k3_1  = kC3 * 0.61237243569579452455; /* sqrt(3/8) */
    constexpr double k3_2  = kC3 * 1.9364916731037084426;  /* sqrt(15)/2 */
    constexpr double k3_3  = kC3 * 0.79056941504209483300; /* sqrt(5/8) */

    /* m=9: k3_0 * z * (2z^2 - 3x^2 - 3y^2) */
    R[9]     = k3_0 * z * (2.0 * z2 - 3.0 * x2 - 3.0 * y2);
    dR[9][0] = k3_0 * (-6.0 * xz);
    dR[9][1] = k3_0 * (-6.0 * yz);
    dR[9][2] = k3_0 * (6.0 * z2 - 3.0 * x2 - 3.0 * y2);
    /* m=10: k3_1 * x * (4z^2 - x^2 - y^2) */
    R[10]     = k3_1 * x * (4.0 * z2 - x2 - y2);
    dR[10][0] = k3_1 * (4.0 * z2 - 3.0 * x2 - y2);
    dR[10][1] = k3_1 * (-2.0 * xy);
    dR[10][2] = k3_1 * (8.0 * xz);
    /* m=11: k3_1 * y * (4z^2 - x^2 - y^2) */
    R[11]     = k3_1 * y * (4.0 * z2 - x2 - y2);
    dR[11][0] = k3_1 * (-2.0 * xy);
    dR[11][1] = k3_1 * (4.0 * z2 - x2 - 3.0 * y2);
    dR[11][2] = k3_1 * (8.0 * yz);
    /* m=12: k3_2 * z * (x^2 - y^2) */
    R[12]     = k3_2 * z * (x2 - y2);
    dR[12][0] = k3_2 * (2.0 * xz);
    dR[12][1] = k3_2 * (-2.0 * yz);
    dR[12][2] = k3_2 * (x2 - y2);
    /* m=13: k3_2 * 2*x*y*z */
    R[13]     = k3_2 * (2.0 * xy * z);
    dR[13][0] = k3_2 * (2.0 * yz);
    dR[13][1] = k3_2 * (2.0 * xz);
    dR[13][2] = k3_2 * (2.0 * xy);
    /* m=14: k3_3 * (x^3 - 3*x*y^2) */
    R[14]     = k3_3 * x * (x2 - 3.0 * y2);
    dR[14][0] = k3_3 * (3.0 * x2 - 3.0 * y2);
    dR[14][1] = k3_3 * (-6.0 * xy);
    dR[14][2] = 0.0;
    /* m=15: k3_3 * (3*x^2*y - y^3) */
    R[15]     = k3_3 * y * (3.0 * x2 - y2);
    dR[15][0] = k3_3 * (6.0 * xy);
    dR[15][1] = k3_3 * (3.0 * x2 - 3.0 * y2);
    dR[15][2] = 0.0;

    if(need_hess) {
        d2R[9][0]  = k3_0 * (-6.0 * z); d2R[9][1]  = 0.0;            d2R[9][2]  = k3_0 * (-6.0 * x);
        d2R[9][3]  = k3_0 * (-6.0 * z); d2R[9][4]  = k3_0 * (-6.0 * y); d2R[9][5] = k3_0 * (12.0 * z);

        d2R[10][0] = k3_1 * (-6.0 * x); d2R[10][1] = k3_1 * (-2.0 * y); d2R[10][2] = k3_1 * (8.0 * z);
        d2R[10][3] = k3_1 * (-2.0 * x); d2R[10][4] = 0.0;               d2R[10][5] = k3_1 * (8.0 * x);

        d2R[11][0] = k3_1 * (-2.0 * y); d2R[11][1] = k3_1 * (-2.0 * x); d2R[11][2] = 0.0;
        d2R[11][3] = k3_1 * (-6.0 * y); d2R[11][4] = k3_1 * (8.0 * z);  d2R[11][5] = k3_1 * (8.0 * y);

        d2R[12][0] = k3_2 * (2.0 * z);  d2R[12][1] = 0.0;               d2R[12][2] = k3_2 * (2.0 * x);
        d2R[12][3] = k3_2 * (-2.0 * z); d2R[12][4] = k3_2 * (-2.0 * y); d2R[12][5] = 0.0;

        d2R[13][0] = 0.0;               d2R[13][1] = k3_2 * (2.0 * z);  d2R[13][2] = k3_2 * (2.0 * y);
        d2R[13][3] = 0.0;               d2R[13][4] = k3_2 * (2.0 * x);  d2R[13][5] = 0.0;

        d2R[14][0] = k3_3 * (6.0 * x);  d2R[14][1] = k3_3 * (-6.0 * y); d2R[14][2] = 0.0;
        d2R[14][3] = k3_3 * (-6.0 * x); d2R[14][4] = 0.0;               d2R[14][5] = 0.0;

        d2R[15][0] = k3_3 * (6.0 * y);  d2R[15][1] = k3_3 * (6.0 * x);  d2R[15][2] = 0.0;
        d2R[15][3] = k3_3 * (-6.0 * y); d2R[15][4] = 0.0;               d2R[15][5] = 0.0;
    }

    if(l_max < 4) {return;}

    /* l = 4: modes 16..24 */
    constexpr double k4_0 = kC4 * 0.125;
    constexpr double k4_1 = kC4 * 0.79056941504209483300; /* sqrt(5/8) */
    constexpr double k4_2 = kC4 * 0.55901699437494742410; /* sqrt(5)/4 */
    constexpr double k4_3 = kC4 * 2.0916500663351889919;  /* sqrt(35/8) */
    constexpr double k4_4 = kC4 * 0.73950997288745200422; /* sqrt(35)/8 */

    const double rho2 = x2 + y2;
    /* m=16: k4_0 * (8z^4 - 24z^2(x^2+y^2) + 3(x^2+y^2)^2) */
    R[16]     = k4_0 * (8.0 * z2 * z2 - 24.0 * z2 * rho2 + 3.0 * rho2 * rho2);
    dR[16][0] = k4_0 * (12.0 * x * rho2 - 48.0 * x * z2);
    dR[16][1] = k4_0 * (12.0 * y * rho2 - 48.0 * y * z2);
    dR[16][2] = k4_0 * (32.0 * z * z2 - 48.0 * z * rho2);

    /* m=17: k4_1 * x * z * (4z^2 - 3x^2 - 3y^2) */
    R[17]     = k4_1 * xz * (4.0 * z2 - 3.0 * rho2);
    dR[17][0] = k4_1 * z * (4.0 * z2 - 9.0 * x2 - 3.0 * y2);
    dR[17][1] = k4_1 * (-6.0 * xy * z);
    dR[17][2] = k4_1 * x * (12.0 * z2 - 3.0 * rho2);

    /* m=18: k4_1 * y * z * (4z^2 - 3x^2 - 3y^2) */
    R[18]     = k4_1 * yz * (4.0 * z2 - 3.0 * rho2);
    dR[18][0] = k4_1 * (-6.0 * xy * z);
    dR[18][1] = k4_1 * z * (4.0 * z2 - 3.0 * x2 - 9.0 * y2);
    dR[18][2] = k4_1 * y * (12.0 * z2 - 3.0 * rho2);

    /* m=19: k4_2 * (6z^2 - x^2 - y^2) * (x^2 - y^2) = k4_2 * (6z^2(x^2-y^2) - x^4 + y^4) */
    R[19]     = k4_2 * (6.0 * z2 - rho2) * (x2 - y2);
    dR[19][0] = k4_2 * (12.0 * x * z2 - 4.0 * x * x2);
    dR[19][1] = k4_2 * (-12.0 * y * z2 + 4.0 * y * y2);
    dR[19][2] = k4_2 * (12.0 * z * (x2 - y2));

    /* m=20: k4_2 * 2*x*y * (6z^2 - x^2 - y^2) */
    R[20]     = k4_2 * (2.0 * xy) * (6.0 * z2 - rho2);
    dR[20][0] = k4_2 * y * (12.0 * z2 - 6.0 * x2 - 2.0 * y2);
    dR[20][1] = k4_2 * x * (12.0 * z2 - 2.0 * x2 - 6.0 * y2);
    dR[20][2] = k4_2 * (24.0 * xy * z);

    /* m=21: k4_3 * z * (x^3 - 3*x*y^2) */
    R[21]     = k4_3 * xz * (x2 - 3.0 * y2);
    dR[21][0] = k4_3 * z * (3.0 * x2 - 3.0 * y2);
    dR[21][1] = k4_3 * (-6.0 * xy * z);
    dR[21][2] = k4_3 * x * (x2 - 3.0 * y2);

    /* m=22: k4_3 * z * (3*x^2*y - y^3) */
    R[22]     = k4_3 * yz * (3.0 * x2 - y2);
    dR[22][0] = k4_3 * (6.0 * xy * z);
    dR[22][1] = k4_3 * z * (3.0 * x2 - 3.0 * y2);
    dR[22][2] = k4_3 * y * (3.0 * x2 - y2);

    /* m=23: k4_4 * (x^4 - 6*x^2*y^2 + y^4) */
    R[23]     = k4_4 * (x2 * x2 - 6.0 * x2 * y2 + y2 * y2);
    dR[23][0] = k4_4 * (4.0 * x * x2 - 12.0 * x * y2);
    dR[23][1] = k4_4 * (-12.0 * x2 * y + 4.0 * y * y2);
    dR[23][2] = 0.0;

    /* m=24: k4_4 * (4*x^3*y - 4*x*y^3) */
    R[24]     = k4_4 * (4.0 * xy * (x2 - y2));
    dR[24][0] = k4_4 * (12.0 * x2 * y - 4.0 * y * y2);
    dR[24][1] = k4_4 * (4.0 * x * x2 - 12.0 * x * y2);
    dR[24][2] = 0.0;

    if(need_hess) {
        d2R[16][0] = k4_0 * (36.0 * x2 + 12.0 * y2 - 48.0 * z2);
        d2R[16][1] = k4_0 * (24.0 * xy);
        d2R[16][2] = k4_0 * (-96.0 * xz);
        d2R[16][3] = k4_0 * (12.0 * x2 + 36.0 * y2 - 48.0 * z2);
        d2R[16][4] = k4_0 * (-96.0 * yz);
        d2R[16][5] = k4_0 * (96.0 * z2 - 48.0 * rho2);

        d2R[17][0] = k4_1 * (-18.0 * xz);
        d2R[17][1] = k4_1 * (-6.0 * yz);
        d2R[17][2] = k4_1 * (12.0 * z2 - 9.0 * x2 - 3.0 * y2);
        d2R[17][3] = k4_1 * (-6.0 * xz);
        d2R[17][4] = k4_1 * (-6.0 * xy);
        d2R[17][5] = k4_1 * (24.0 * xz);

        d2R[18][0] = k4_1 * (-6.0 * yz);
        d2R[18][1] = k4_1 * (-6.0 * xz);
        d2R[18][2] = k4_1 * (-6.0 * xy);
        d2R[18][3] = k4_1 * (-18.0 * yz);
        d2R[18][4] = k4_1 * (12.0 * z2 - 3.0 * x2 - 9.0 * y2);
        d2R[18][5] = k4_1 * (24.0 * yz);

        d2R[19][0] = k4_2 * (12.0 * z2 - 12.0 * x2);
        d2R[19][1] = 0.0;
        d2R[19][2] = k4_2 * (24.0 * xz);
        d2R[19][3] = k4_2 * (-12.0 * z2 + 12.0 * y2);
        d2R[19][4] = k4_2 * (-24.0 * yz);
        d2R[19][5] = k4_2 * (12.0 * (x2 - y2));

        d2R[20][0] = k4_2 * (-12.0 * xy);
        d2R[20][1] = k4_2 * (12.0 * z2 - 6.0 * rho2);
        d2R[20][2] = k4_2 * (24.0 * yz);
        d2R[20][3] = k4_2 * (-12.0 * xy);
        d2R[20][4] = k4_2 * (24.0 * xz);
        d2R[20][5] = k4_2 * (24.0 * xy);

        d2R[21][0] = k4_3 * (6.0 * xz);
        d2R[21][1] = k4_3 * (-6.0 * yz);
        d2R[21][2] = k4_3 * (3.0 * x2 - 3.0 * y2);
        d2R[21][3] = k4_3 * (-6.0 * xz);
        d2R[21][4] = k4_3 * (-6.0 * xy);
        d2R[21][5] = 0.0;

        d2R[22][0] = k4_3 * (6.0 * yz);
        d2R[22][1] = k4_3 * (6.0 * xz);
        d2R[22][2] = k4_3 * (6.0 * xy);
        d2R[22][3] = k4_3 * (-6.0 * yz);
        d2R[22][4] = k4_3 * (3.0 * x2 - 3.0 * y2);
        d2R[22][5] = 0.0;

        d2R[23][0] = k4_4 * (12.0 * x2 - 12.0 * y2);
        d2R[23][1] = k4_4 * (-24.0 * xy);
        d2R[23][2] = 0.0;
        d2R[23][3] = k4_4 * (-12.0 * x2 + 12.0 * y2);
        d2R[23][4] = 0.0;
        d2R[23][5] = 0.0;

        d2R[24][0] = k4_4 * (24.0 * xy);
        d2R[24][1] = k4_4 * (12.0 * x2 - 12.0 * y2);
        d2R[24][2] = 0.0;
        d2R[24][3] = k4_4 * (-24.0 * xy);
        d2R[24][4] = 0.0;
        d2R[24][5] = 0.0;
    }
}

/* ============================================================================
 * 4. Symmetric 3x3 Eigenvalues (for Principal Axis Partition & c/a Axis Ratio)
 * ============================================================================ */

static void sym3_eig(const double M[6], double evals[3], double evec_max[3])
{
    /* Jacobi iterations on 3x3 symmetric matrix M = [xx, xy, xz, yy, yz, zz] */
    double A[3][3] = {
        {M[0], M[1], M[2]},
        {M[1], M[3], M[4]},
        {M[2], M[4], M[5]}
    };
    double V[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0}
    };
    for(int iter = 0; iter < 32; iter++) {
        int p = 0, q = 1;
        double mx = std::fabs(A[0][1]);
        if(std::fabs(A[0][2]) > mx) {mx = std::fabs(A[0][2]); p = 0; q = 2;}
        if(std::fabs(A[1][2]) > mx) {mx = std::fabs(A[1][2]); p = 1; q = 2;}
        if(mx <= 1.0e-30) {break;}
        const double diff = A[q][q] - A[p][p];
        double t = 0.0;
        if(std::fabs(A[p][q]) < 1.0e-30 * std::fabs(diff)) {
            t = A[p][q] / diff;
        } else {
            const double phi = 0.5 * diff / A[p][q];
            t = 1.0 / (std::fabs(phi) + std::sqrt(phi * phi + 1.0));
            if(phi < 0.0) {t = -t;}
        }
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        const double tau = s / (1.0 + c);
        const double apq = A[p][q];
        A[p][q] = A[q][p] = 0.0;
        A[p][p] -= t * apq;
        A[q][q] += t * apq;
        for(int r = 0; r < 3; r++) {
            if(r != p && r != q) {
                const double arp = A[r][p], arq = A[r][q];
                A[r][p] = A[p][r] = arp - s * (arq + tau * arp);
                A[r][q] = A[q][r] = arq + s * (arp - tau * arq);
            }
            const double vrp = V[r][p], vrq = V[r][q];
            V[r][p] = vrp - s * (vrq + tau * vrp);
            V[r][q] = vrq + s * (vrp - tau * vrq);
        }
    }
    int ord[3] = {0, 1, 2};
    if(A[ord[0]][ord[0]] > A[ord[1]][ord[1]]) {std::swap(ord[0], ord[1]);}
    if(A[ord[1]][ord[1]] > A[ord[2]][ord[2]]) {std::swap(ord[1], ord[2]);}
    if(A[ord[0]][ord[0]] > A[ord[1]][ord[1]]) {std::swap(ord[0], ord[1]);}
    evals[0] = A[ord[0]][ord[0]];
    evals[1] = A[ord[1]][ord[1]];
    evals[2] = A[ord[2]][ord[2]];
    const int kmax = ord[2];
    evec_max[0] = V[0][kmax];
    evec_max[1] = V[1][kmax];
    evec_max[2] = V[2][kmax];
}

/* ============================================================================
 * 5. Cosmology / Time Factor Helpers
 * ============================================================================ */

static inline double eval_gravkick(const GravRolloutConfig &cfg, int cohort_idx, int64_t ti_a, int64_t ti_b)
{
    if(cfg.hooks.get_gravkick_factor) {
        return cfg.hooks.get_gravkick_factor(cfg.hooks.user_ctx, cohort_idx, ti_a, ti_b);
    }
    return static_cast<double>(ti_b - ti_a) * cfg.timebase_interval;
}

static inline double eval_drift(const GravRolloutConfig &cfg, int cohort_idx, int64_t ti_a, int64_t ti_b)
{
    if(cfg.hooks.get_drift_factor) {
        return cfg.hooks.get_drift_factor(cfg.hooks.user_ctx, cohort_idx, ti_a, ti_b);
    }
    return static_cast<double>(ti_b - ti_a) * cfg.timebase_interval;
}

static inline double eval_phys_dt(const GravRolloutConfig &cfg, int cohort_idx, int64_t ti_a, int64_t ti_b)
{
    if(cfg.hooks.get_phys_dt) {
        return cfg.hooks.get_phys_dt(cfg.hooks.user_ctx, cohort_idx, ti_a, ti_b);
    }
    return static_cast<double>(ti_b - ti_a) * cfg.timebase_interval;
}

static inline void eval_boris_coriolis(const GravRolloutConfig &cfg,
                                       const double u[3], const double a_non_cor[3],
                                       double dt_phys, double a_cor_out[3])
{
    if(cfg.hooks.eval_shearing_coriolis_boris) {
        cfg.hooks.eval_shearing_coriolis_boris(u, a_non_cor, dt_phys,
                                               cfg.shearing_omega, cfg.shearing_phi_coord, a_cor_out);
    } else {
        shearing_sheet_coriolis_boris_accel_default(u, a_non_cor, dt_phys,
                                                    cfg.shearing_omega, cfg.shearing_phi_coord, a_cor_out);
    }
}

/* ============================================================================
 * 6. Multipole Clump Basis State (Device-Friendly POD) & Force/Jerk Evaluator
 * ============================================================================ */

struct MultipoleBasisPOD {
    int    l_max   = 2;
    int    n_modes = kNModesL2;
    double R_0     = 0.0;
    double R_31    = 0.0;
    double r_half_0 = 0.0;
    double eps_med = 0.0;
    double H_med   = 0.0;
    double T[kNKnotVec];
    double R_eff[kNShell];
    double H_shell[kNShell];
    double R_ext_knot[kExtNShell];
    double K_harm[kLMaxCap + 1][kNShell][kNShell];
};

/* Pre-allocated per-window device workspace for a multipole subset (allocated ONCE at window setup:
 * ZERO per-microstep device malloc/free and ZERO per-microstep K_harm/T H2D transfers!). */
struct MultipoleWorkspace {
    int  n_cap        = 0;
    bool hermite_cap  = false;
    bool ready        = false;
    Kokkos::View<double*, ExecSpace> d_pos;
    Kokkos::View<double*, ExecSpace> d_vel;
    Kokkos::View<double*, ExecSpace> d_m;
    Kokkos::View<double*, ExecSpace> d_T;
    Kokkos::View<double*, ExecSpace> d_K;
    Kokkos::View<double*, ExecSpace> d_q;
    Kokkos::View<double*, ExecSpace> d_Phi;
    Kokkos::View<double*, ExecSpace> d_Phidot;
    Kokkos::View<double*, ExecSpace> d_araw;
    Kokkos::View<double*, ExecSpace> d_jraw;
    Kokkos::View<double*, ExecSpace> d_com;
    Kokkos::View<double*, ExecSpace>::HostMirror h_pos;
    Kokkos::View<double*, ExecSpace>::HostMirror h_vel;
    Kokkos::View<double*, ExecSpace>::HostMirror h_m;
    Kokkos::View<double*, ExecSpace>::HostMirror h_q;
    Kokkos::View<double*, ExecSpace>::HostMirror h_Phi;
    Kokkos::View<double*, ExecSpace>::HostMirror h_Phidot;
    Kokkos::View<double*, ExecSpace>::HostMirror h_araw;
    Kokkos::View<double*, ExecSpace>::HostMirror h_jraw;
    Kokkos::View<double*, ExecSpace>::HostMirror h_com;
    std::vector<double> q_loc;
    std::vector<double> q_glb;
};

static bool init_multipole_workspace_collective(const MultipoleBasisPOD &basis,
                                                int n_sub, bool need_hermite,
                                                MultipoleWorkspace &ws,
                                                MPI_Comm comm)
{
    int loc_err = 0, glb_err = 0;
    const int cap = std::max(n_sub, 1);
    const int n_coeff = basis.n_modes * kNShell;
    const int red_len = (need_hermite ? 2 * n_coeff : n_coeff) + 1;
    try {
        ws.n_cap       = cap;
        ws.hermite_cap = need_hermite;
        ws.d_pos    = Kokkos::View<double*, ExecSpace>("ml_dg_m_pos",  static_cast<size_t>(cap) * 3ULL);
        ws.d_vel    = Kokkos::View<double*, ExecSpace>("ml_dg_m_vel",  static_cast<size_t>(cap) * 3ULL);
        ws.d_m      = Kokkos::View<double*, ExecSpace>("ml_dg_m_mass", static_cast<size_t>(cap));
        ws.d_T      = Kokkos::View<double*, ExecSpace>("ml_dg_m_T",    static_cast<size_t>(kNKnotVec));
        ws.d_K      = Kokkos::View<double*, ExecSpace>("ml_dg_m_K",    static_cast<size_t>((kLMaxCap + 1) * kNShell * kNShell));
        ws.d_q      = Kokkos::View<double*, ExecSpace>("ml_dg_m_q",    static_cast<size_t>(red_len));
        ws.d_Phi    = Kokkos::View<double*, ExecSpace>("ml_dg_m_Phi",  static_cast<size_t>(n_coeff));
        ws.d_Phidot = Kokkos::View<double*, ExecSpace>("ml_dg_m_Phid", static_cast<size_t>(need_hermite ? n_coeff : 1));
        ws.d_araw   = Kokkos::View<double*, ExecSpace>("ml_dg_m_araw", static_cast<size_t>(cap) * 3ULL);
        ws.d_jraw   = Kokkos::View<double*, ExecSpace>("ml_dg_m_jraw", static_cast<size_t>(need_hermite ? cap : 1) * 3ULL);
        ws.d_com    = Kokkos::View<double*, ExecSpace>("ml_dg_m_com",  8ULL);

        ws.h_pos    = Kokkos::create_mirror_view(ws.d_pos);
        ws.h_vel    = Kokkos::create_mirror_view(ws.d_vel);
        ws.h_m      = Kokkos::create_mirror_view(ws.d_m);
        ws.h_q      = Kokkos::create_mirror_view(ws.d_q);
        ws.h_Phi    = Kokkos::create_mirror_view(ws.d_Phi);
        ws.h_Phidot = Kokkos::create_mirror_view(ws.d_Phidot);
        ws.h_araw   = Kokkos::create_mirror_view(ws.d_araw);
        ws.h_jraw   = Kokkos::create_mirror_view(ws.d_jraw);
        ws.h_com    = Kokkos::create_mirror_view(ws.d_com);
        ws.q_loc.assign(static_cast<size_t>(red_len), 0.0);
        ws.q_glb.assign(static_cast<size_t>(red_len), 0.0);

        /* Upload pinned T[] and K_harm[][][] ONCE per window */
        auto h_T = Kokkos::create_mirror_view(ws.d_T);
        auto h_K = Kokkos::create_mirror_view(ws.d_K);
        for(int k = 0; k < kNKnotVec; k++) {h_T(k) = basis.T[k];}
        for(int l = 0; l <= kLMaxCap; l++) {
            for(int k = 0; k < kNShell; k++) {
                for(int kp = 0; kp < kNShell; kp++) {
                    h_K((l * kNShell + k) * kNShell + kp) = basis.K_harm[l][k][kp];
                }
            }
        }
        Kokkos::deep_copy(ws.d_T, h_T);
        Kokkos::deep_copy(ws.d_K, h_K);
        ExecSpace().fence("ml_dg_m_ws_init");
        ws.ready = true;
    } catch(...) {
        loc_err = 1;
        ws.ready = false;
    }
    MPI_Allreduce(&loc_err, &glb_err, 1, MPI_INT, MPI_MAX, comm);
    if(glb_err != 0) {ws.ready = false;}
    return (glb_err == 0);
}

/* Pre-allocated per-window Head::Potential device workspace */
struct PotEvalWorkspace {
    int  n_cap = 0; /* sized 2*n_sub when hermite_active else n_sub */
    bool ready = false;
    Kokkos::View<double*, ExecSpace>  d_in;
    Kokkos::View<double*, ExecSpace>  d_phi;
    Kokkos::View<double*, ExecSpace>  d_acc;
    Kokkos::View<uint8_t*, ExecSpace> d_ood;
    Kokkos::View<double*, ExecSpace>::HostMirror  h_in;
    Kokkos::View<double*, ExecSpace>::HostMirror  h_phi;
    Kokkos::View<double*, ExecSpace>::HostMirror  h_acc;
    Kokkos::View<uint8_t*, ExecSpace>::HostMirror h_ood;
    std::vector<double> ax_tmp, ay_tmp, az_tmp;
    std::vector<double> jx_tmp, jy_tmp, jz_tmp, h_fd_tmp;
};

static bool init_pot_workspace_collective(int n_sub, bool need_hermite,
                                          PotEvalWorkspace &pws, MPI_Comm comm)
{
    int loc_err = 0, glb_err = 0;
    const int n_q = std::max(need_hermite ? (2 * n_sub) : n_sub, 1);
    try {
        pws.n_cap = n_q;
        pws.d_in  = Kokkos::View<double*, ExecSpace>("ml_dg_pot_in",   static_cast<size_t>(n_q) * 3ULL);
        pws.d_phi = Kokkos::View<double*, ExecSpace>("ml_dg_pot_phi",  static_cast<size_t>(n_q));
        pws.d_acc = Kokkos::View<double*, ExecSpace>("ml_dg_pot_acc",  static_cast<size_t>(n_q) * 3ULL);
        pws.d_ood = Kokkos::View<uint8_t*, ExecSpace>("ml_dg_pot_ood", static_cast<size_t>(n_q));
        pws.h_in  = Kokkos::create_mirror_view(pws.d_in);
        pws.h_phi = Kokkos::create_mirror_view(pws.d_phi);
        pws.h_acc = Kokkos::create_mirror_view(pws.d_acc);
        pws.h_ood = Kokkos::create_mirror_view(pws.d_ood);
        pws.ax_tmp.assign(static_cast<size_t>(std::max(n_sub, 1)), 0.0);
        pws.ay_tmp.assign(static_cast<size_t>(std::max(n_sub, 1)), 0.0);
        pws.az_tmp.assign(static_cast<size_t>(std::max(n_sub, 1)), 0.0);
        if(need_hermite) {
            pws.jx_tmp.assign(static_cast<size_t>(std::max(n_sub, 1)), 0.0);
            pws.jy_tmp.assign(static_cast<size_t>(std::max(n_sub, 1)), 0.0);
            pws.jz_tmp.assign(static_cast<size_t>(std::max(n_sub, 1)), 0.0);
            pws.h_fd_tmp.assign(static_cast<size_t>(std::max(n_sub, 1)), 0.0);
        }
        pws.ready = true;
    } catch(...) {
        loc_err = 1;
        pws.ready = false;
    }
    MPI_Allreduce(&loc_err, &glb_err, 1, MPI_INT, MPI_MAX, comm);
    if(glb_err != 0) {pws.ready = false;}
    return (glb_err == 0);
}

/* Build pinned multipole basis for a subset of particles (either full clump or BRIDGE fast subset).
 * Every rank enters all collectives in S1-S3 order regardless of local subset count. */
static bool build_multipole_basis_collective(
    const GravRolloutConfig &cfg,
    const std::vector<double> &x, const std::vector<double> &y, const std::vector<double> &z,
    const std::vector<double> &vx, const std::vector<double> &vy, const std::vector<double> &vz,
    const std::vector<double> &mass, const std::vector<double> &soft,
    const std::vector<int> &subset_idx,
    double dt_win_phys,
    MultipoleBasisPOD &basis,
    double x_com0_out[3],
    double &M_tot_out,
    double &axis_ca_out,
    MPI_Comm comm)
{
    /* S1: [M, sum(m*x), sum(m*y), sum(m*z), sum(m*vx), sum(m*vy), sum(m*vz), err] */
    double s1_loc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    double s1_glb[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for(int i : subset_idx) {
        const double mi = mass[i];
        if(!(mi >= 0.0) || !std::isfinite(mi) ||
           !std::isfinite(x[i]) || !std::isfinite(y[i]) || !std::isfinite(z[i]) ||
           !std::isfinite(vx[i]) || !std::isfinite(vy[i]) || !std::isfinite(vz[i])) {
            s1_loc[7] = 1.0;
            break;
        }
        s1_loc[0] += mi;
        s1_loc[1] += mi * x[i];
        s1_loc[2] += mi * y[i];
        s1_loc[3] += mi * z[i];
        s1_loc[4] += mi * vx[i];
        s1_loc[5] += mi * vy[i];
        s1_loc[6] += mi * vz[i];
    }
    MPI_Allreduce(s1_loc, s1_glb, 8, MPI_DOUBLE, MPI_SUM, comm);
    if(s1_glb[7] > 0.5 || !(s1_glb[0] > 0.0) || !std::isfinite(s1_glb[0])) {return false;}

    const double M_c = s1_glb[0];
    const double xc[3] = {s1_glb[1] / M_c, s1_glb[2] / M_c, s1_glb[3] / M_c};
    const double vc[3] = {s1_glb[4] / M_c, s1_glb[5] / M_c, s1_glb[6] / M_c};
    M_tot_out = M_c;
    x_com0_out[0] = xc[0]; x_com0_out[1] = xc[1]; x_com0_out[2] = xc[2];

    /* S2: MAX [r_max0, eps_max, r_vel_bound, -r_min_pos, -eps_min] AND central inertia I0[6] */
    double s2_max_loc[5] = {0.0, 0.0, 0.0, -1.0e300, -1.0e300};
    double s2_max_glb[5] = {0.0, 0.0, 0.0, -1.0e300, -1.0e300};
    double I0_loc[6] = {0, 0, 0, 0, 0, 0};
    double I0_glb[6] = {0, 0, 0, 0, 0, 0};
    for(int i : subset_idx) {
        const double rx = periodic_wrap_delta(x[i] - xc[0], cfg.BoxSize, cfg.periodic);
        const double ry = periodic_wrap_delta(y[i] - xc[1], cfg.BoxSize, cfg.periodic);
        const double rz = periodic_wrap_delta(z[i] - xc[2], cfg.BoxSize, cfg.periodic);
        const double r  = std::sqrt(rx * rx + ry * ry + rz * rz);
        const double dvx = vx[i] - vc[0], dvy = vy[i] - vc[1], dvz = vz[i] - vc[2];
        const double vrel = std::sqrt(dvx * dvx + dvy * dvy + dvz * dvz);
        const double r_vb = r + vrel * std::fabs(dt_win_phys);
        const double ep   = (soft[i] > 0.0) ? soft[i] : 0.0;
        if(r > s2_max_loc[0])    {s2_max_loc[0] = r;}
        if(ep > s2_max_loc[1])   {s2_max_loc[1] = ep;}
        if(r_vb > s2_max_loc[2]) {s2_max_loc[2] = r_vb;}
        if(r > 0.0 && -r > s2_max_loc[3])   {s2_max_loc[3] = -r;}
        if(ep > 0.0 && -ep > s2_max_loc[4]) {s2_max_loc[4] = -ep;}
        const double mi = mass[i];
        I0_loc[0] += mi * rx * rx;
        I0_loc[1] += mi * rx * ry;
        I0_loc[2] += mi * rx * rz;
        I0_loc[3] += mi * ry * ry;
        I0_loc[4] += mi * ry * rz;
        I0_loc[5] += mi * rz * rz;
    }
    MPI_Allreduce(s2_max_loc, s2_max_glb, 5, MPI_DOUBLE, MPI_MAX, comm);
    MPI_Allreduce(I0_loc, I0_glb, 6, MPI_DOUBLE, MPI_SUM, comm);

    const double r_max0    = s2_max_glb[0];
    const double eps_max   = s2_max_glb[1];
    const double r_vb_max  = s2_max_glb[2];
    const double r_min_pos = (s2_max_glb[3] > -1.0e299) ? (-s2_max_glb[3]) : (1.0e-6 * r_max0);
    const double eps_min   = (s2_max_glb[4] > -1.0e299) ? (-s2_max_glb[4]) : 0.0;

    /* Strict log/zero guards BEFORE any log() */
    if(!(r_max0 > 0.0) || !std::isfinite(r_max0)) {return false;}
    const double r_reg = std::max(eps_min, 1.0e-6 * r_max0);
    if(!(r_max0 > 1.01 * r_reg)) {return false;}

    /* Inertia axis ratio c/a -> adaptive l_max in {2, 4} */
    double evals[3], evec_max[3];
    sym3_eig(I0_glb, evals, evec_max);
    double ca = 1.0;
    if(evals[2] > 0.0) {
        const double lmin = (evals[0] > 0.0) ? evals[0] : 0.0;
        ca = std::sqrt(lmin / evals[2]);
    }
    axis_ca_out   = ca;
    basis.l_max   = (ca < 0.5) ? 4 : 2;
    basis.n_modes = (basis.l_max == 4) ? kNModesL4 : kNModesL2;

    /* S3: 577-bin log-radius & log-softening histograms (slot kHistTotal-1 = non-finite error) */
    const double log_r_span   = std::log(1.0 + r_max0 / r_reg);
    const bool   eps_has_span = (eps_min > 0.0 && eps_max > 1.01 * eps_min);
    const double log_eps_span = eps_has_span ? std::log(eps_max / eps_min) : 1.0;
    double h_loc[kHistTotal] = {0};
    double h_glb[kHistTotal] = {0};
    for(int i : subset_idx) {
        const double rx = periodic_wrap_delta(x[i] - xc[0], cfg.BoxSize, cfg.periodic);
        const double ry = periodic_wrap_delta(y[i] - xc[1], cfg.BoxSize, cfg.periodic);
        const double rz = periodic_wrap_delta(z[i] - xc[2], cfg.BoxSize, cfg.periodic);
        const double r  = std::sqrt(rx * rx + ry * ry + rz * rz);
        if(!std::isfinite(r) || !std::isfinite(soft[i]) || !std::isfinite(mass[i]) || !(mass[i] >= 0.0)) {
            h_loc[kHistTotal - 1] += 1.0;
            continue;
        }
        const double lr = std::log(1.0 + r / r_reg) / log_r_span;
        int br = static_cast<int>(lr * static_cast<double>(kHistBinsR));
        if(br < 0) {br = 0;}
        if(br >= kHistBinsR) {br = kHistBinsR - 1;}
        h_loc[br] += mass[i];
        if(eps_has_span && soft[i] > 0.0) {
            const double le = std::log(std::max(soft[i], eps_min) / eps_min) / log_eps_span;
            int be = static_cast<int>(le * static_cast<double>(kHistBinsEps));
            if(be < 0) {be = 0;}
            if(be >= kHistBinsEps) {be = kHistBinsEps - 1;}
            h_loc[kHistBinsR + be] += mass[i];
        }
    }
    MPI_Allreduce(h_loc, h_glb, kHistTotal, MPI_DOUBLE, MPI_SUM, comm);
    if(h_glb[kHistTotal - 1] > 0.5) {return false;}

    /* Compute r_half_0, eps_med, and 32 strictly increasing radial knots R_knot[0..31] */
    auto hist_r_quantile = [&](double q) -> double {
        const double target = q * M_c;
        double acc = 0.0;
        for(int b = 0; b < kHistBinsR; b++) {
            const double nxt = acc + h_glb[b];
            if(nxt >= target || b == kHistBinsR - 1) {
                const double frac = (h_glb[b] > 0.0) ? std::clamp((target - acc) / h_glb[b], 0.0, 1.0) : 0.5;
                const double u = (static_cast<double>(b) + frac) / static_cast<double>(kHistBinsR);
                return r_reg * std::expm1(u * log_r_span);
            }
            acc = nxt;
        }
        return r_max0;
    };

    const double r_half_0 = hist_r_quantile(0.5);
    if(!(r_half_0 > 0.0) || !std::isfinite(r_half_0)) {return false;}

    double H_med = std::max(eps_max, 1.0e-6 * r_max0);
    if(eps_has_span) {
        double m_eps_tot = 0.0;
        for(int b = 0; b < kHistBinsEps; b++) {m_eps_tot += h_glb[kHistBinsR + b];}
        if(m_eps_tot > 0.0) {
            const double target = 0.5 * m_eps_tot;
            double acc = 0.0;
            for(int b = 0; b < kHistBinsEps; b++) {
                const double nxt = acc + h_glb[kHistBinsR + b];
                if(nxt >= target || b == kHistBinsEps - 1) {
                    const double frac = (h_glb[kHistBinsR + b] > 0.0)
                                        ? std::clamp((target - acc) / h_glb[kHistBinsR + b], 0.0, 1.0) : 0.5;
                    const double u = (static_cast<double>(b) + frac) / static_cast<double>(kHistBinsEps);
                    H_med = eps_min * std::exp(u * log_eps_span);
                    break;
                }
                acc = nxt;
            }
        }
    }
    if(!(H_med > 0.0) || !std::isfinite(H_med)) {H_med = 1.0e-6 * r_max0;}
    const double plum_fac = cfg.use_spline_multipole ? KERNEL_FAC_FROM_FORCESOFT_TO_PLUMMER : 1.0;
    const double eps_med  = std::max(H_med * plum_fac, 1.0e-6 * r_max0);

    /* Pin R_0 > 0 and velocity-aware outer knot R_31 */
    double R_0  = std::max(0.5 * r_min_pos, 1.0e-6 * r_max0);
    const double R_31 = std::clamp(r_vb_max, 1.25 * r_max0, 2.0 * r_max0);
    if(R_0 >= 0.25 * r_max0) {R_0 = 0.1 * r_max0;}

    double R_knot[kNShell];
    R_knot[0]           = R_0;
    R_knot[kNShell - 1] = R_31;
    for(int k = 1; k < kNShell - 1; k++) {
        const double q  = static_cast<double>(k) / static_cast<double>(kNShell - 1);
        double rk       = hist_r_quantile(q);
        /* Blend lightly with log-spaced grid in degenerate flat shells to preserve strict monotonicity */
        const double r_log = R_0 * std::pow(R_31 / R_0, q);
        if(!(rk > R_0) || !(rk < R_31)) {rk = r_log;}
        R_knot[k] = rk;
    }
    /* Enforce strict monotonicity inside (R_0, R_31) */
    bool mono_ok = true;
    for(int k = 1; k < kNShell - 1; k++) {
        const double lo = R_knot[k - 1] * (1.0 + 1.0e-3);
        if(R_knot[k] < lo) {R_knot[k] = lo;}
    }
    if(R_knot[kNShell - 2] >= R_31 * (1.0 - 1.0e-3)) {mono_ok = false;}
    if(!mono_ok) {
        /* Fallback strictly-increasing geometric knots between R_0 and R_31 */
        const double ratio = std::pow(R_31 / R_0, 1.0 / static_cast<double>(kNShell - 1));
        for(int k = 1; k < kNShell - 1; k++) {R_knot[k] = R_0 * std::pow(ratio, static_cast<double>(k));}
    }

    /* Exact 16-knot radial grid for conservative external potential Phi_ext (q = k/15, k = 0..15) */
    basis.R_ext_knot[0]              = R_0;
    basis.R_ext_knot[kExtNShell - 1] = R_31;
    for(int k = 1; k < kExtNShell - 1; k++) {
        const double q     = static_cast<double>(k) / static_cast<double>(kExtNShell - 1);
        double rk          = hist_r_quantile(q);
        const double r_log = R_0 * std::pow(R_31 / R_0, q);
        if(!(rk > R_0) || !(rk < R_31)) {rk = r_log;}
        basis.R_ext_knot[k] = rk;
    }
    bool ext_mono_ok = true;
    for(int k = 1; k < kExtNShell - 1; k++) {
        const double lo = basis.R_ext_knot[k - 1] * (1.0 + 1.0e-3);
        if(basis.R_ext_knot[k] < lo) {basis.R_ext_knot[k] = lo;}
    }
    if(basis.R_ext_knot[kExtNShell - 2] >= R_31 * (1.0 - 1.0e-3)) {ext_mono_ok = false;}
    if(!ext_mono_ok) {
        const double ratio = std::pow(R_31 / R_0, 1.0 / static_cast<double>(kExtNShell - 1));
        for(int k = 1; k < kExtNShell - 1; k++) {basis.R_ext_knot[k] = R_0 * std::pow(ratio, static_cast<double>(k));}
    }

    basis.R_0      = R_0;
    basis.R_31     = R_31;
    basis.r_half_0 = r_half_0;
    basis.eps_med  = eps_med;
    basis.H_med    = H_med;
    build_clamped_knot_vector(R_knot, basis.T, basis.R_eff);

    /* Per-shell mass-weighted mean softening H_shell[0..kNShell-1] for mixed-softening cohorts */
    double hs_loc[2 * kNShell] = {0.0}, hs_glb[2 * kNShell] = {0.0};
    for(int i : subset_idx) {
        const double rx = periodic_wrap_delta(x[i] - xc[0], cfg.BoxSize, cfg.periodic);
        const double ry = periodic_wrap_delta(y[i] - xc[1], cfg.BoxSize, cfg.periodic);
        const double rz = periodic_wrap_delta(z[i] - xc[2], cfg.BoxSize, cfg.periodic);
        const double r  = std::sqrt(rx * rx + ry * ry + rz * rz);
        int lo = 0, hi = kNShell - 1;
        while(lo < hi) {
            const int mid = (lo + hi) >> 1;
            if(r > R_knot[mid]) {lo = mid + 1;} else {hi = mid;}
        }
        const int sb = std::clamp(lo, 0, kNShell - 1);
        const double hi_s = (soft[i] > 0.0 && std::isfinite(soft[i])) ? soft[i] : H_med;
        hs_loc[sb]           += mass[i] * hi_s;
        hs_loc[kNShell + sb] += mass[i];
    }
    MPI_Allreduce(hs_loc, hs_glb, 2 * kNShell, MPI_DOUBLE, MPI_SUM, comm);
    for(int k = 0; k < kNShell; k++) {
        basis.H_shell[k] = (hs_glb[kNShell + k] > 0.0 && std::isfinite(hs_glb[k]))
                           ? std::max(hs_glb[k] / hs_glb[kNShell + k], 1.0e-6 * r_max0)
                           : H_med;
    }

    /* Precompute symmetric K_l^harm(R_eff[a], R_eff[b]) for l = 0..l_max */
    bool all_conv = true;
    for(int l = 0; l <= basis.l_max; l++) {
        for(int a = 0; a < kNShell; a++) {
            for(int b = a; b < kNShell; b++) {
                bool conv = true;
                const double val = cfg.use_spline_multipole
                    ? compute_shell_green_kharm_spline(
                          l, basis.R_eff[a], basis.R_eff[b], basis.H_shell[a], basis.H_shell[b],
                          cfg.pm_active, cfg.pm_asmth, cfg.pm_rcut, &conv)
                    : compute_shell_green_kharm(
                          l, basis.R_eff[a], basis.R_eff[b], eps_med,
                          cfg.pm_active, cfg.pm_asmth, cfg.pm_rcut, &conv);
                if(!conv || !std::isfinite(val)) {all_conv = false;}
                basis.K_harm[l][a][b] = val;
                basis.K_harm[l][b][a] = val;
            }
        }
    }
    int conv_loc = all_conv ? 1 : 0;
    int conv_glb = 0;
    MPI_Allreduce(&conv_loc, &conv_glb, 1, MPI_INT, MPI_LAND, comm);
    return (conv_glb != 0);
}

/* Piegl & Tiller Algorithm A2.3 for cubic (p=3) B-spline values and 1st/2nd derivatives on span s */
KOKKOS_INLINE_FUNCTION void eval_cubic_bspline_span_ders_dev(double r, int s, const double *T,
                                                             double ders[3][4])
{
    double ndu[4][4];
    double left[4], right[4];
    ndu[0][0] = 1.0;
    for(int j = 1; j <= 3; j++) {
        left[j]  = r - T[s + 1 - j];
        right[j] = T[s + j] - r;
        double saved = 0.0;
        for(int k = 0; k < j; k++) {
            ndu[j][k] = right[k + 1] + left[j - k];
            const double temp = ndu[k][j - 1] / ndu[j][k];
            ndu[k][j] = saved + right[k + 1] * temp;
            saved = left[j - k] * temp;
        }
        ndu[j][j] = saved;
    }
    for(int j = 0; j <= 3; j++) {ders[0][j] = ndu[j][3];}

    double a[2][4];
    for(int j = 0; j <= 3; j++) {
        int s1 = 0, s2 = 1;
        a[0][0] = 1.0;
        for(int k = 1; k <= 2; k++) {
            double d = 0.0;
            const int rk = j - k;
            const int pk = 3 - k;
            if(j >= k) {
                a[s2][0] = a[s1][0] / ndu[pk + 1][rk];
                d = a[s2][0] * ndu[rk][pk];
            }
            const int j1 = (rk >= -1) ? 1 : -rk;
            const int j2 = (j - 1 <= pk) ? (k - 1) : (3 - j);
            for(int m = j1; m <= j2; m++) {
                a[s2][m] = (a[s1][m] - a[s1][m - 1]) / ndu[pk + 1][rk + m];
                d += a[s2][m] * ndu[rk + m][pk];
            }
            if(j <= pk) {
                a[s2][k] = -a[s1][k - 1] / ndu[pk + 1][j];
                d += a[s2][k] * ndu[j][pk];
            }
            ders[k][j] = d;
            const int tmp = s1; s1 = s2; s2 = tmp;
        }
    }
    for(int j = 0; j <= 3; j++) {
        ders[1][j] *= 3.0;
        ders[2][j] *= 6.0;
    }
}

template <int K>
static inline void build_clamped_knot_vector_n(const double R_knot[K],
                                               double T_out[K + 6],
                                               double R_eff_out[K])
{
    /* Multiplicity-4 clamped ends: T[0..3]=R_0, T[4..K+1]=R_1..R_{K-2}, T[K+2..K+5]=R_{K-1} */
    T_out[0] = T_out[1] = T_out[2] = T_out[3] = R_knot[0];
    for(int k = 1; k <= K - 2; k++) {T_out[3 + k] = R_knot[k];}
    T_out[K + 2] = T_out[K + 3] = T_out[K + 4] = T_out[K + 5] = R_knot[K - 1];

    if(R_eff_out) {
        R_eff_out[0] = R_knot[0];
        for(int j = 1; j < K; j++) {
            R_eff_out[j] = (T_out[j + 3] + T_out[j + 4] + T_out[j + 5]) / 3.0;
        }
    }
}

template <int K>
KOKKOS_INLINE_FUNCTION bool eval_folded_c2_cubic_bspline_n_dev(double r, const double *T,
                                                               int idx[4], double phi[4], double d1[4], double d2[4], int &n_act)
{
    constexpr int kLast = K + 2;
    if(!(r >= 0.0) || !(r == r) || r > T[kLast]) {
        n_act = 0;
        return false;
    }
    if(r <= T[3]) {
        n_act  = 1;
        idx[0] = 0;
        phi[0] = 1.0;
        d1[0]  = 0.0;
        d2[0]  = 0.0;
        return true;
    }
    int s = kLast - 1;
    if(r < T[kLast]) {
        int lo = 3, hi = kLast;
        while(hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if(r < T[mid]) {hi = mid;} else {lo = mid;}
        }
        s = lo;
    }
    double ders[3][4];
    eval_cubic_bspline_span_ders_dev(r, s, T, ders);
    n_act = 0;
    for(int j = 0; j < 4; j++) {
        const int raw_m = s - 3 + j;
        const int fidx  = (raw_m <= 2) ? 0 : (raw_m - 2);
        if(n_act > 0 && idx[n_act - 1] == fidx) {
            phi[n_act - 1] += ders[0][j];
            d1[n_act - 1]  += ders[1][j];
            d2[n_act - 1]  += ders[2][j];
        } else {
            idx[n_act] = fidx;
            phi[n_act] = ders[0][j];
            d1[n_act]  = ders[1][j];
            d2[n_act]  = ders[2][j];
            n_act++;
        }
    }
    return true;
}

KOKKOS_INLINE_FUNCTION bool eval_folded_c2_cubic_bspline_dev(double r, const double T[kNKnotVec],
                                                             int idx[4], double phi[4], double d1[4], double d2[4], int &n_act)
{
    return eval_folded_c2_cubic_bspline_n_dev<kNShell>(r, T, idx, phi, d1, d2, n_act);
}

/* Evaluate self-force-free, COM-Jacobian-exact multipole acceleration (and optional Hermite jerk)
 * for a subset of particles (either full clump c or BRIDGE multipole fast subset F) on ExecSpace,
 * reusing pre-allocated per-window workspace views (ZERO per-step device allocs or K/T H2D copies).
 * Returns false if any particle exceeds R_31 (increments r31_rejects) or on device/alloc error. */
static bool eval_multipole_subset_forces(
    const GravRolloutConfig &cfg,
    const MultipoleBasisPOD &basis,
    MultipoleWorkspace &ws,
    const std::vector<double> &x, const std::vector<double> &y, const std::vector<double> &z,
    const std::vector<double> &vx, const std::vector<double> &vy, const std::vector<double> &vz,
    const std::vector<double> &mass,
    const std::vector<int> &subset_idx,
    const double x_com[3], const double v_com[3], double M_c,
    bool compute_jerk,
    std::vector<double> &ax_out, std::vector<double> &ay_out, std::vector<double> &az_out,
    std::vector<double> *jx_out, std::vector<double> *jy_out, std::vector<double> *jz_out,
    double &U_self_out, double &int_com_res_out, uint64_t &r31_rejects,
    MPI_Comm comm)
{
    const int n_modes = basis.n_modes;
    const int n_coeff = n_modes * kNShell;
    const int n_sub   = static_cast<int>(subset_idx.size());
    const int red_len = (compute_jerk ? 2 * n_coeff : n_coeff) + 1;

    int prep_err_loc = (!ws.ready || n_sub > ws.n_cap || (compute_jerk && !ws.hermite_cap)) ? 1 : 0;
    int prep_err_glb = 0;
    if(prep_err_loc == 0) {
        try {
            if(static_cast<int>(ws.q_loc.size()) < red_len) {
                ws.q_loc.assign(static_cast<size_t>(red_len), 0.0);
                ws.q_glb.assign(static_cast<size_t>(red_len), 0.0);
            } else {
                std::fill(ws.q_loc.begin(), ws.q_loc.begin() + red_len, 0.0);
                std::fill(ws.q_glb.begin(), ws.q_glb.begin() + red_len, 0.0);
            }
            for(int s = 0; s < n_sub; s++) {
                const int i = subset_idx[s];
                ws.h_pos(3 * s + 0) = periodic_wrap_delta(x[i] - x_com[0], cfg.BoxSize, cfg.periodic);
                ws.h_pos(3 * s + 1) = periodic_wrap_delta(y[i] - x_com[1], cfg.BoxSize, cfg.periodic);
                ws.h_pos(3 * s + 2) = periodic_wrap_delta(z[i] - x_com[2], cfg.BoxSize, cfg.periodic);
                ws.h_vel(3 * s + 0) = compute_jerk ? (vx[i] - v_com[0]) : 0.0;
                ws.h_vel(3 * s + 1) = compute_jerk ? (vy[i] - v_com[1]) : 0.0;
                ws.h_vel(3 * s + 2) = compute_jerk ? (vz[i] - v_com[2]) : 0.0;
                ws.h_m(s)           = mass[i];
            }
            if(n_sub > 0) {
                Kokkos::deep_copy(ws.d_pos, ws.h_pos);
                Kokkos::deep_copy(ws.d_vel, ws.h_vel);
                Kokkos::deep_copy(ws.d_m,   ws.h_m);
                Kokkos::deep_copy(ws.d_q,   0.0);
            }
        } catch(...) {
            prep_err_loc = 1;
        }
    }
    MPI_Allreduce(&prep_err_loc, &prep_err_glb, 1, MPI_INT, MPI_MAX, comm);
    if(prep_err_glb != 0) {return false;}

    const int l_max = basis.l_max;
    const double R_0 = basis.R_0;
    const double eps_med = basis.eps_med;

    /* Pass 1: Parallel moment projection on ExecSpace */
    int p1_err_loc = 0, p1_err_glb = 0;
    if(n_sub > 0) {
        try {
            const double *p_pos  = ws.d_pos.data();
            const double *p_vel  = ws.d_vel.data();
            const double *p_m    = ws.d_m.data();
            const double *p_T    = ws.d_T.data();
            double *p_q          = ws.d_q.data();

            Kokkos::parallel_for("ml_dg_mult_proj", Kokkos::RangePolicy<ExecSpace>(0, n_sub),
                KOKKOS_LAMBDA(const int s) {
                    const double rx = p_pos[3 * s + 0];
                    const double ry = p_pos[3 * s + 1];
                    const double rz = p_pos[3 * s + 2];
                    const double r  = sqrt(rx * rx + ry * ry + rz * rz);
                    int idx[4], n_act = 0;
                    double phi[4], d1[4], d2[4];
                    if(!eval_folded_c2_cubic_bspline_dev(r, p_T, idx, phi, d1, d2, n_act)) {
                        Kokkos::atomic_add(&p_q[red_len - 1], 1.0);
                        return;
                    }
                    double Rlm[kNModesL4], dRlm[kNModesL4][3], d2Rlm[kNModesL4][6];
                    eval_orthonormal_solid_harmonics(rx, ry, rz, l_max, false, Rlm, dRlm, d2Rlm);

                    const double mi     = p_m[s];
                    const bool   above  = (r > R_0);
                    const double inv_r  = above ? (1.0 / r) : 0.0;
                    const double s_reg  = r * r + eps_med * eps_med;
                    const double inv_s  = 1.0 / s_reg;
                    const double inv_sr = 1.0 / sqrt(s_reg);
                    double w_l[kLMaxCap + 1];
                    w_l[0] = 1.0;
                    for(int l = 1; l <= l_max; l++) {w_l[l] = w_l[l - 1] * inv_sr;}

                    const double vrx   = p_vel[3 * s + 0];
                    const double vry   = p_vel[3 * s + 1];
                    const double vrz   = p_vel[3 * s + 2];
                    const double rdotv = rx * vrx + ry * vry + rz * vrz;

                    for(int m = 0; m < n_modes; m++) {
                        const int l = mode_degree_l(m);
                        const double wl  = w_l[l];
                        const double w1r = -static_cast<double>(l) * wl * inv_s; /* w'(r)/r */
                        const double Rm  = Rlm[m];
                        const double dR_dot_v = compute_jerk
                            ? (dRlm[m][0] * vrx + dRlm[m][1] * vry + dRlm[m][2] * vrz) : 0.0;
                        for(int a = 0; a < n_act; a++) {
                            const int k = idx[a];
                            const double gk = phi[a] * wl;
                            Kokkos::atomic_add(&p_q[m * kNShell + k], mi * gk * Rm);
                            if(compute_jerk) {
                                const double p1r  = above ? (d1[a] * inv_r) : 0.0;
                                const double cB   = p1r * wl + phi[a] * w1r;
                                const double bdot = cB * rdotv * Rm + gk * dR_dot_v;
                                Kokkos::atomic_add(&p_q[n_coeff + m * kNShell + k], mi * bdot);
                            }
                        }
                    }
                });
            ExecSpace().fence("ml_dg_mult_proj");
            Kokkos::deep_copy(ws.h_q, ws.d_q);
            for(int k = 0; k < red_len; k++) {ws.q_loc[k] = ws.h_q(k);}
        } catch(...) {
            p1_err_loc = 1;
        }
    }
    MPI_Allreduce(&p1_err_loc, &p1_err_glb, 1, MPI_INT, MPI_MAX, comm);
    if(p1_err_glb != 0) {return false;}

    MPI_Allreduce(ws.q_loc.data(), ws.q_glb.data(), red_len, MPI_DOUBLE, MPI_SUM, comm);
    if(ws.q_glb[red_len - 1] > 0.5) {
        r31_rejects++;
        return false;
    }

    /* Pass 2: Contract Phi_tot[m, k] = sum_{k'} K_harm[l][k][k'] * q[m, k'] (and Phidot_tot) */
    int p2_err_loc = 0, p2_err_glb = 0;
    try {
        for(int m = 0; m < n_modes; m++) {
            const int l = mode_degree_l(m);
            const double *qm = ws.q_glb.data() + m * kNShell;
            for(int k = 0; k < kNShell; k++) {
                double s = 0.0;
                const double *Krow = basis.K_harm[l][k];
                for(int kp = 0; kp < kNShell; kp++) {s += Krow[kp] * qm[kp];}
                ws.h_Phi(m * kNShell + k) = s;
            }
            if(compute_jerk) {
                const double *qdm = ws.q_glb.data() + n_coeff + m * kNShell;
                for(int k = 0; k < kNShell; k++) {
                    double s = 0.0;
                    const double *Krow = basis.K_harm[l][k];
                    for(int kp = 0; kp < kNShell; kp++) {s += Krow[kp] * qdm[kp];}
                    ws.h_Phidot(m * kNShell + k) = s;
                }
            }
        }
        Kokkos::deep_copy(ws.d_Phi, ws.h_Phi);
        if(compute_jerk) {Kokkos::deep_copy(ws.d_Phidot, ws.h_Phidot);}
        Kokkos::deep_copy(ws.d_com, 0.0);
    } catch(...) {
        p2_err_loc = 1;
    }
    MPI_Allreduce(&p2_err_loc, &p2_err_glb, 1, MPI_INT, MPI_MAX, comm);
    if(p2_err_glb != 0) {return false;}

    /* Pass 3: Parallel self-force-free raw force (+ full material-derivative Hermite jerk) on ExecSpace */
    double com_loc[8] = {0, 0, 0, 0, 0, 0, 0, 0}; /* [Fcom[3], U_self, Jcom[3], a2_sum] */
    double com_glb[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    int p3_err_loc = 0, p3_err_glb = 0;
    const double G = cfg.G;
    if(n_sub > 0) {
        try {
            const double *p_pos  = ws.d_pos.data();
            const double *p_vel  = ws.d_vel.data();
            const double *p_m    = ws.d_m.data();
            const double *p_T    = ws.d_T.data();
            const double *p_K    = ws.d_K.data();
            const double *p_Phi  = ws.d_Phi.data();
            const double *p_Phid = ws.d_Phidot.data();
            double *p_araw       = ws.d_araw.data();
            double *p_jraw       = ws.d_jraw.data();
            double *p_com        = ws.d_com.data();

            Kokkos::parallel_for("ml_dg_mult_force", Kokkos::RangePolicy<ExecSpace>(0, n_sub),
                KOKKOS_LAMBDA(const int s) {
                    const double rx = p_pos[3 * s + 0];
                    const double ry = p_pos[3 * s + 1];
                    const double rz = p_pos[3 * s + 2];
                    const double r  = sqrt(rx * rx + ry * ry + rz * rz);
                    int idx[4], n_act = 0;
                    double phi[4], d1[4], d2[4];
                    eval_folded_c2_cubic_bspline_dev(r, p_T, idx, phi, d1, d2, n_act);

                    double Rlm[kNModesL4], dRlm[kNModesL4][3], d2Rlm[kNModesL4][6];
                    eval_orthonormal_solid_harmonics(rx, ry, rz, l_max, compute_jerk, Rlm, dRlm, d2Rlm);

                    const double mi     = p_m[s];
                    const bool   above  = (r > R_0);
                    const double inv_r  = above ? (1.0 / r) : 0.0;
                    const double inv_r2 = inv_r * inv_r;
                    const double inv_r3 = inv_r2 * inv_r;
                    const double s_reg  = r * r + eps_med * eps_med;
                    const double inv_s  = 1.0 / s_reg;
                    const double inv_sr = 1.0 / sqrt(s_reg);
                    double w_l[kLMaxCap + 1];
                    w_l[0] = 1.0;
                    for(int l = 1; l <= l_max; l++) {w_l[l] = w_l[l - 1] * inv_sr;}

                    const double vrx   = p_vel[3 * s + 0];
                    const double vry   = p_vel[3 * s + 1];
                    const double vrz   = p_vel[3 * s + 2];
                    const double rdotv = rx * vrx + ry * vry + rz * vrz;

                    double ax = 0.0, ay = 0.0, az = 0.0;
                    double jx = 0.0, jy = 0.0, jz = 0.0;
                    double pot_i = 0.0;

                    for(int m = 0; m < n_modes; m++) {
                        const int l = mode_degree_l(m);
                        const double wl  = w_l[l];
                        const double w1r = -static_cast<double>(l) * wl * inv_s; /* w'(r)/r */
                        const double w2r = static_cast<double>(l * (l + 2)) * wl * inv_s * inv_s; /* (1/r) d(w'/r)/dr */
                        const double Rm = Rlm[m];
                        const double dRx = dRlm[m][0], dRy = dRlm[m][1], dRz = dRlm[m][2];
                        const double dR_dot_v = compute_jerk ? (dRx * vrx + dRy * vry + dRz * vrz) : 0.0;

                        double b_loc[4], bdot_loc[4];
                        double dbx[4], dby[4], dbz[4];
                        double gk_loc[4], cB_loc[4];
                        for(int a = 0; a < n_act; a++) {
                            const double gk  = phi[a] * wl;
                            const double p1r = above ? (d1[a] * inv_r) : 0.0;
                            const double cB  = p1r * wl + phi[a] * w1r;
                            gk_loc[a] = gk;
                            cB_loc[a] = cB;
                            b_loc[a]  = gk * Rm;
                            const double c_rad = cB * Rm;
                            dbx[a] = c_rad * rx + gk * dRx;
                            dby[a] = c_rad * ry + gk * dRy;
                            dbz[a] = c_rad * rz + gk * dRz;
                            bdot_loc[a] = compute_jerk ? (dbx[a] * vrx + dby[a] * vry + dbz[a] * vrz) : 0.0;
                        }

                        for(int a = 0; a < n_act; a++) {
                            const int ka = idx[a];
                            double self_phi = 0.0, self_phidot = 0.0;
                            const double *Krow = p_K + (l * kNShell + ka) * kNShell;
                            for(int b = 0; b < n_act; b++) {
                                const double Kab = Krow[idx[b]];
                                self_phi += Kab * b_loc[b];
                                if(compute_jerk) {self_phidot += Kab * bdot_loc[b];}
                            }
                            const double Phi_i = p_Phi[m * kNShell + ka] - mi * self_phi;
                            pot_i += Phi_i * b_loc[a];
                            ax    += Phi_i * dbx[a];
                            ay    += Phi_i * dby[a];
                            az    += Phi_i * dbz[a];

                            if(compute_jerk) {
                                const double Phidot_i = p_Phid[m * kNShell + ka] - mi * self_phidot;
                                jx += Phidot_i * dbx[a];
                                jy += Phidot_i * dby[a];
                                jz += Phidot_i * dbz[a];

                                const double gk  = gk_loc[a];
                                const double cB  = cB_loc[a];
                                const double p1r = above ? (d1[a] * inv_r) : 0.0;
                                const double p2r = above ? (d2[a] * inv_r2 - d1[a] * inv_r3) : 0.0;
                                const double cA  = p2r * wl + 2.0 * p1r * w1r + phi[a] * w2r;

                                const double hRx = d2Rlm[m][0] * vrx + d2Rlm[m][1] * vry + d2Rlm[m][2] * vrz;
                                const double hRy = d2Rlm[m][1] * vrx + d2Rlm[m][3] * vry + d2Rlm[m][4] * vrz;
                                const double hRz = d2Rlm[m][2] * vrx + d2Rlm[m][4] * vry + d2Rlm[m][5] * vrz;

                                const double c_r  = cA * Rm * rdotv + cB * dR_dot_v;
                                const double c_dR = cB * rdotv;
                                const double c_v  = cB * Rm;

                                jx += Phi_i * (c_r * rx + c_v * vrx + c_dR * dRx + gk * hRx);
                                jy += Phi_i * (c_r * ry + c_v * vry + c_dR * dRy + gk * hRy);
                                jz += Phi_i * (c_r * rz + c_v * vrz + c_dR * dRz + gk * hRz);
                            }
                        }
                    }

                    const double axg = G * ax, ayg = G * ay, azg = G * az;
                    p_araw[3 * s + 0] = axg;
                    p_araw[3 * s + 1] = ayg;
                    p_araw[3 * s + 2] = azg;
                    Kokkos::atomic_add(&p_com[0], mi * axg);
                    Kokkos::atomic_add(&p_com[1], mi * ayg);
                    Kokkos::atomic_add(&p_com[2], mi * azg);
                    Kokkos::atomic_add(&p_com[3], -0.5 * G * mi * pot_i);
                    Kokkos::atomic_add(&p_com[7], mi * (axg * axg + ayg * ayg + azg * azg));
                    if(compute_jerk) {
                        const double jxg = G * jx, jyg = G * jy, jzg = G * jz;
                        p_jraw[3 * s + 0] = jxg;
                        p_jraw[3 * s + 1] = jyg;
                        p_jraw[3 * s + 2] = jzg;
                        Kokkos::atomic_add(&p_com[4], mi * jxg);
                        Kokkos::atomic_add(&p_com[5], mi * jyg);
                        Kokkos::atomic_add(&p_com[6], mi * jzg);
                    }
                });
            ExecSpace().fence("ml_dg_mult_force");
            Kokkos::deep_copy(ws.h_com, ws.d_com);
            for(int k = 0; k < 8; k++) {com_loc[k] = ws.h_com(k);}
            Kokkos::deep_copy(ws.h_araw, ws.d_araw);
            if(compute_jerk) {Kokkos::deep_copy(ws.h_jraw, ws.d_jraw);}
        } catch(...) {
            p3_err_loc = 1;
        }
    }
    MPI_Allreduce(&p3_err_loc, &p3_err_glb, 1, MPI_INT, MPI_MAX, comm);
    if(p3_err_glb != 0) {return false;}

    /* Pass 4: COM-Jacobian subtraction guaranteeing sum_{i in c} m_i a_i^self === 0 */
    MPI_Allreduce(com_loc, com_glb, 8, MPI_DOUBLE, MPI_SUM, comm);
    const double acx = com_glb[0] / M_c;
    const double acy = com_glb[1] / M_c;
    const double acz = com_glb[2] / M_c;
    const double jcx = compute_jerk ? (com_glb[4] / M_c) : 0.0;
    const double jcy = compute_jerk ? (com_glb[5] / M_c) : 0.0;
    const double jcz = compute_jerk ? (com_glb[6] / M_c) : 0.0;

    double res_loc[3] = {0, 0, 0}, res_glb[3] = {0, 0, 0};
    for(int s = 0; s < n_sub; s++) {
        const int i = subset_idx[s];
        const double asx = ws.h_araw(3 * s + 0) - acx;
        const double asy = ws.h_araw(3 * s + 1) - acy;
        const double asz = ws.h_araw(3 * s + 2) - acz;
        ax_out[i] += asx;
        ay_out[i] += asy;
        az_out[i] += asz;
        res_loc[0] += mass[i] * asx;
        res_loc[1] += mass[i] * asy;
        res_loc[2] += mass[i] * asz;
        if(compute_jerk && jx_out && jy_out && jz_out) {
            (*jx_out)[i] += (ws.h_jraw(3 * s + 0) - jcx);
            (*jy_out)[i] += (ws.h_jraw(3 * s + 1) - jcy);
            (*jz_out)[i] += (ws.h_jraw(3 * s + 2) - jcz);
        }
    }
    MPI_Allreduce(res_loc, res_glb, 3, MPI_DOUBLE, MPI_SUM, comm);
    const double a_rms = std::sqrt(std::max(com_glb[7] / M_c, 0.0));
    const double r_mag = std::sqrt(res_glb[0] * res_glb[0] + res_glb[1] * res_glb[1] + res_glb[2] * res_glb[2]);
    int_com_res_out = (a_rms > 0.0) ? (r_mag / (M_c * a_rms)) : 0.0;
    U_self_out = com_glb[3];
    return true;
}

/* ============================================================================
 * 7. Direct Tiny-N Clump Solver (Fused Single MPI_Allgatherv + Parallel Kokkos)
 * ============================================================================ */

constexpr int kDirPackW = 11; /* [x, y, z, vx, vy, vz, mass, soft, zeta, ptype, group_id] */

struct DirectGatherPlan {
    int n_ranks = 1;
    int my_rank = 0;
    int n_dir_loc = 0;
    int n_dir_glob = 0;
    std::vector<int> local_indices; /* cohort indices participating in direct gather */
    std::vector<int> counts;        /* in doubles */
    std::vector<int> displs;        /* in doubles */
    std::vector<double> send_buf;
    std::vector<double> recv_buf;
    /* Pre-allocated per-window Kokkos device buffers for parallel pair evaluation */
    Kokkos::View<double*, ExecSpace> d_recv;
    Kokkos::View<int*,    ExecSpace> d_excl_g;
    Kokkos::View<double*, ExecSpace> d_out_a;  /* 3 * n_dir_loc */
    Kokkos::View<double*, ExecSpace> d_out_j;  /* 3 * n_dir_loc */
    Kokkos::View<double*, ExecSpace> d_out_ex; /* 3 * n_dir_loc */
    Kokkos::View<double*, ExecSpace> d_res;    /* 6: [Fx, Fy, Fz, sum(m*a^2), M_dir, u_loc] */
    Kokkos::View<double*, ExecSpace>::HostMirror h_recv;
    Kokkos::View<int*,    ExecSpace>::HostMirror h_excl_g;
    Kokkos::View<double*, ExecSpace>::HostMirror h_out_a;
    Kokkos::View<double*, ExecSpace>::HostMirror h_out_j;
    Kokkos::View<double*, ExecSpace>::HostMirror h_out_ex;
    Kokkos::View<double*, ExecSpace>::HostMirror h_res;
};

/* Empty-rank-safe S0_dir_a/b plan construction + one-time Kokkos workspace allocation */
static bool build_direct_gather_plan(const std::vector<int> &dir_indices,
                                     DirectGatherPlan &plan,
                                     MPI_Comm comm)
{
    MPI_Comm_size(comm, &plan.n_ranks);
    MPI_Comm_rank(comm, &plan.my_rank);

    long long err_cd_loc = 0, err_cd_glb = 0;
    try {
        plan.local_indices = dir_indices;
        plan.n_dir_loc = static_cast<int>(dir_indices.size());
        plan.counts.assign(static_cast<size_t>(plan.n_ranks), 0);
        plan.displs.assign(static_cast<size_t>(plan.n_ranks), 0);
    } catch(...) {
        err_cd_loc = 1;
    }
    MPI_Allreduce(&err_cd_loc, &err_cd_glb, 1, MPI_LONG_LONG, MPI_SUM, comm);
    if(err_cd_glb != 0) {return false;}

    int my_cnt = plan.n_dir_loc * kDirPackW;
    MPI_Allgather(&my_cnt, 1, MPI_INT, plan.counts.data(), 1, MPI_INT, comm);

    long long total_dbl = 0;
    long long err_buf_loc = 0, err_buf_glb = 0;
    for(int r = 0; r < plan.n_ranks; r++) {
        if(plan.counts[r] < 0 || total_dbl > static_cast<long long>(std::numeric_limits<int>::max()) - plan.counts[r]) {
            err_buf_loc = 1;
            break;
        }
        plan.displs[r] = static_cast<int>(total_dbl);
        total_dbl += plan.counts[r];
    }
    plan.n_dir_glob = static_cast<int>(total_dbl / kDirPackW);
    try {
        plan.send_buf.assign(static_cast<size_t>(std::max(my_cnt, 1)), 0.0);
        plan.recv_buf.assign(static_cast<size_t>(std::max<long long>(total_dbl, 1LL)), 0.0);
        const size_t n_loc_cap = static_cast<size_t>(std::max(plan.n_dir_loc, 1));
        const size_t n_rec_cap = static_cast<size_t>(std::max<long long>(total_dbl, 1LL));
        plan.d_recv   = Kokkos::View<double*, ExecSpace>("ml_dg_dir_recv", n_rec_cap);
        plan.d_excl_g = Kokkos::View<int*,    ExecSpace>("ml_dg_dir_excl", n_loc_cap);
        plan.d_out_a  = Kokkos::View<double*, ExecSpace>("ml_dg_dir_a",    n_loc_cap * 3ULL);
        plan.d_out_j  = Kokkos::View<double*, ExecSpace>("ml_dg_dir_j",    n_loc_cap * 3ULL);
        plan.d_out_ex = Kokkos::View<double*, ExecSpace>("ml_dg_dir_ex",   n_loc_cap * 3ULL);
        plan.d_res    = Kokkos::View<double*, ExecSpace>("ml_dg_dir_res",  6ULL);
        plan.h_recv   = Kokkos::create_mirror_view(plan.d_recv);
        plan.h_excl_g = Kokkos::create_mirror_view(plan.d_excl_g);
        plan.h_out_a  = Kokkos::create_mirror_view(plan.d_out_a);
        plan.h_out_j  = Kokkos::create_mirror_view(plan.d_out_j);
        plan.h_out_ex = Kokkos::create_mirror_view(plan.d_out_ex);
        plan.h_res    = Kokkos::create_mirror_view(plan.d_res);
    } catch(...) {
        err_buf_loc = 1;
    }
    MPI_Allreduce(&err_buf_loc, &err_buf_glb, 1, MPI_LONG_LONG, MPI_SUM, comm);
    return (err_buf_glb == 0);
}

/* Fused single MPI_Allgatherv evaluation across ALL direct clumps (matching group_id),
 * executed in parallel via Kokkos::parallel_for with native kernel_gravity/kernel_main
 * and exact gravtree_force_kernel.h per-type AGS symmetrization & zeta gating. */
static bool eval_direct_clumps_fused(
    const GravRolloutConfig &cfg,
    DirectGatherPlan &plan,
    const std::vector<double> &x, const std::vector<double> &y, const std::vector<double> &z,
    const std::vector<double> &vx, const std::vector<double> &vy, const std::vector<double> &vz,
    const std::vector<double> &mass, const std::vector<double> &soft,
    const std::vector<double> &zeta, const std::vector<int> &ptype,
    const std::vector<int> &group_id,
    bool compute_jerk,
    std::vector<double> &ax_out, std::vector<double> &ay_out, std::vector<double> &az_out,
    std::vector<double> *jx_out, std::vector<double> *jy_out, std::vector<double> *jz_out,
    double &U_self_out, double &int_com_res_out,
    MPI_Comm comm,
    const std::vector<int> *exclude_partner_local = nullptr,
    std::vector<double> *ax_excl_out = nullptr,
    std::vector<double> *ay_excl_out = nullptr,
    std::vector<double> *az_excl_out = nullptr,
    const std::vector<int> *super_flag_in = nullptr,
    const std::vector<double> *comp_dx_in = nullptr,
    const std::vector<double> *comp_dy_in = nullptr,
    const std::vector<double> *comp_dz_in = nullptr,
    const std::vector<double> *comp_mass_in = nullptr)
{
    if(plan.n_dir_glob <= 0) {
        U_self_out = 0.0;
        int_com_res_out = 0.0;
        return true;
    }

    for(int s = 0; s < plan.n_dir_loc; s++) {
        const int i = plan.local_indices[s];
        double *dst = plan.send_buf.data() + static_cast<size_t>(s) * kDirPackW;
        dst[0]  = x[i];
        dst[1]  = y[i];
        dst[2]  = z[i];
        dst[3]  = vx[i];
        dst[4]  = vy[i];
        dst[5]  = vz[i];
        dst[6]  = mass[i];
        dst[7]  = soft[i];
        dst[8]  = zeta[i];
        dst[9]  = static_cast<double>(ptype[i]);
        dst[10] = static_cast<double>(group_id[i]);
    }
    const int my_cnt = plan.n_dir_loc * kDirPackW;
    MPI_Allgatherv(plan.send_buf.data(), my_cnt, MPI_DOUBLE,
                   plan.recv_buf.data(), plan.counts.data(), plan.displs.data(), MPI_DOUBLE, comm);

    const int my_global_off = plan.displs[plan.my_rank] / kDirPackW;
    const int n_dir_loc     = plan.n_dir_loc;
    const int n_dir_glob    = plan.n_dir_glob;
    const double G          = cfg.G;
    const double box_size   = cfg.BoxSize;
    const bool   periodic   = cfg.periodic;
    const bool   pm_active  = cfg.pm_active;
    const double pm_asmth   = cfg.pm_asmth;
    const double pm_rcut    = cfg.pm_rcut;
    const bool   ags_sym    = cfg.ags_symmetrize_avg;
    const bool   ags_forgas = cfg.ags_forgas;
    const int    ags_forall = cfg.ags_forall_mask;
    const bool   ags_legacy = cfg.ags_active;
    const bool   ags_on     = ags_legacy || ags_forgas || (ags_forall != 0);
    const bool   ss_sink    = cfg.single_star_sink_dynamics;
    const bool   want_excl  = (ax_excl_out && ay_excl_out && az_excl_out);
    int ags_bits[6];
    for(int tp = 0; tp < 6; tp++) {ags_bits[tp] = cfg.ags_shared_bitflag[tp];}

    double loc6[6] = {0, 0, 0, 0, 0, 0}; /* [Fx, Fy, Fz, sum(m*a^2), M_dir, u_loc] */
    int k_err_loc = 0, k_err_glb = 0;
    if(n_dir_loc > 0) {
        try {
            const size_t tot_dbl = static_cast<size_t>(n_dir_glob) * kDirPackW;
            for(size_t k = 0; k < tot_dbl; k++) {plan.h_recv(k) = plan.recv_buf[k];}
            for(int s = 0; s < n_dir_loc; s++) {
                int eg = -1;
                const int i = plan.local_indices[s];
                if(exclude_partner_local) {
                    const int partner_loc = (*exclude_partner_local)[i];
                    if(partner_loc >= 0) {
                        for(int sp = 0; sp < n_dir_loc; sp++) {
                            if(plan.local_indices[sp] == partner_loc) {
                                eg = my_global_off + sp;
                                break;
                            }
                        }
                    }
                }
                /* Cross-rank binary companion exclusion inside the gathered direct clump:
                 * match partner globally across recv_buf by (comp_dx, comp_mass) when partner is
                 * not local on this rank so companion attraction is never included in COM_GravAccel. */
                if(eg < 0 && want_excl && super_flag_in && (*super_flag_in)[i] >= 2 &&
                   comp_dx_in && comp_dy_in && comp_dz_in && comp_mass_in && (*comp_mass_in)[i] > 0.0) {
                    const int g_i = my_global_off + s;
                    const double xi = x[i], yi = y[i], zi = z[i];
                    const double cdx = (*comp_dx_in)[i], cdy = (*comp_dy_in)[i], cdz = (*comp_dz_in)[i];
                    const double cm  = (*comp_mass_in)[i];
                    const double csep = std::sqrt(cdx * cdx + cdy * cdy + cdz * cdz);
                    const double pos_tol = 1.0e-4 * std::max(csep, soft[i]);
                    const double m_tol   = 1.0e-6 * std::max(cm, 1.0e-30);
                    const int cid_i = group_id[i];
                    double best_err = pos_tol;
                    if(pos_tol > 0.0) {
                        for(int g_j = 0; g_j < n_dir_glob; g_j++) {
                            if(g_j == g_i) {continue;}
                            const double *src = plan.recv_buf.data() + static_cast<size_t>(g_j) * kDirPackW;
                            if(static_cast<int>(src[10] + 0.5) != cid_i) {continue;}
                            if(std::fabs(src[6] - cm) > m_tol) {continue;}
                            const double dx = periodic_wrap_delta(src[0] - xi, box_size, periodic);
                            const double dy = periodic_wrap_delta(src[1] - yi, box_size, periodic);
                            const double dz = periodic_wrap_delta(src[2] - zi, box_size, periodic);
                            const double ex = dx - cdx, ey = dy - cdy, ez = dz - cdz;
                            const double err = std::sqrt(ex * ex + ey * ey + ez * ez);
                            if(err <= best_err) {
                                best_err = err;
                                eg = g_j;
                            }
                        }
                    }
                }
                plan.h_excl_g(s) = eg;
            }
            Kokkos::deep_copy(plan.d_recv,   plan.h_recv);
            Kokkos::deep_copy(plan.d_excl_g, plan.h_excl_g);
            Kokkos::deep_copy(plan.d_res,    0.0);

            const double *p_recv = plan.d_recv.data();
            const int    *p_excl = plan.d_excl_g.data();
            double       *p_oa   = plan.d_out_a.data();
            double       *p_oj   = plan.d_out_j.data();
            double       *p_oex  = plan.d_out_ex.data();
            double       *p_res  = plan.d_res.data();
            const int b0 = ags_bits[0], b1 = ags_bits[1], b2 = ags_bits[2],
                      b3 = ags_bits[3], b4 = ags_bits[4], b5 = ags_bits[5];

            Kokkos::parallel_for("ml_dg_dir_pairs", Kokkos::RangePolicy<ExecSpace>(0, n_dir_loc),
                KOKKOS_LAMBDA(const int s) {
                    const int g_i = my_global_off + s;
                    const double *me = p_recv + static_cast<size_t>(g_i) * kDirPackW;
                    const double xi = me[0], yi = me[1], zi = me[2];
                    const double vxi = me[3], vyi = me[4], vzi = me[5];
                    const double mi = me[6], hi = me[7], zti = me[8];
                    const int    ti = static_cast<int>(me[9] + 0.5);
                    const int    cid = static_cast<int>(me[10] + 0.5);
                    const int    excl_g = p_excl[s];
                    const int    bits[6] = {b0, b1, b2, b3, b4, b5};
                    const int    ti_mask = (ti >= 0 && ti < 6) ? bits[ti] : 0;

                    double ax = 0.0, ay = 0.0, az = 0.0;
                    double jx = 0.0, jy = 0.0, jz = 0.0;
                    double ax_ex = 0.0, ay_ex = 0.0, az_ex = 0.0;
                    double pot_i = 0.0;

                    for(int g_j = 0; g_j < n_dir_glob; g_j++) {
                        if(g_j == g_i) {continue;}
                        const double *src = p_recv + static_cast<size_t>(g_j) * kDirPackW;
                        if(static_cast<int>(src[10] + 0.5) != cid) {continue;}

                        const double dx = periodic_wrap_delta(src[0] - xi, box_size, periodic);
                        const double dy = periodic_wrap_delta(src[1] - yi, box_size, periodic);
                        const double dz = periodic_wrap_delta(src[2] - zi, box_size, periodic);
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if(!(r2 > 0.0)) {continue;}
                        const double r = sqrt(r2);
                        if(pm_active && pm_rcut > 0.0 && r >= pm_rcut) {continue;}

                        const double mj  = src[6];
                        const double hj  = src[7];
                        const double ztj = src[8];
                        const int    tj  = static_cast<int>(src[9] + 0.5);
                        const int    tj_mask = (tj >= 0 && tj < 6) ? bits[tj] : 0;

                        double fac_acc = 0.0, fac_pot = 0.0, fac_tid = 0.0;
                        if(r >= hi && r >= hj) {
                            fac_acc = mj / (r2 * r);
                            fac_pot = -mj / r;
                            fac_tid = 3.0 * mj / (r2 * r2 * r);
                        } else {
                            /* Match src/gravity/gravtree_force_kernel.h:319-355 exactly */
                            bool sym_avg = false;
                            if(ags_sym && hi > 0.0 && hj > 0.0 && tj >= 0 && tj < 6) {
                                if(((1 << tj) & ti_mask) != 0) {sym_avg = true;}
                                if(ss_sink && (ti != 0 || tj != 0)) {sym_avg = false;}
                            }
                            if(sym_avg) {
                                fac_acc = 0.5 * mj * (native_kernel_grav_force(r, hi) + native_kernel_grav_force(r, hj));
                                fac_pot = 0.5 * mj * (native_kernel_grav_pot(r, hi)   + native_kernel_grav_pot(r, hj));
                                fac_tid = 0.5 * mj * (native_kernel_grav_tidal(r, hi) + native_kernel_grav_tidal(r, hj));
                            } else {
                                const double hg = (hj > hi) ? hj : hi;
                                fac_acc = mj * native_kernel_grav_force(r, hg);
                                fac_pot = mj * native_kernel_grav_pot(r, hg);
                                fac_tid = mj * native_kernel_grav_tidal(r, hg);
                            }
                            if(ags_on && mi > 0.0 && mj > 0.0) {
                                /* Match src/gravity/gravtree_force_kernel.h:256-282 exactly */
                                bool add_pri = (zti != 0.0 && hi > 0.0 && r < hi);
                                bool add_sec = (ztj != 0.0 && hj > 0.0 && r < hj);
                                if(ti != 0 || tj != 0) {
                                    if(ags_forall != 0 && ti >= 0 && ti < 6 && tj >= 0 && tj < 6) {
                                        if(!((1 << ti) & ags_forall) || !((1 << tj) & ti_mask)) {add_pri = false;}
                                        if(!((1 << tj) & ags_forall) || !((1 << ti) & tj_mask)) {add_sec = false;}
                                    } else {
                                        add_pri = false;
                                        add_sec = false;
                                    }
                                } else {
                                    /* Both gas (ti==0 && tj==0): active iff ags_forgas, (ags_forall & 1), or legacy ags_active */
                                    if(!(ags_forgas || (ags_forall & 1) || ags_legacy)) {
                                        add_pri = false;
                                        add_sec = false;
                                    }
                                }
                                if(add_pri) {
                                    double dWo_i = 0.0, dtid_i = 0.0;
                                    native_kernel_dWdr_and_deriv(r, hi, dWo_i, dtid_i);
                                    fac_acc += -(zti / mi) * dWo_i;
                                    fac_tid += -(zti / mi) * dtid_i;
                                }
                                if(add_sec) {
                                    double dWo_j = 0.0, dtid_j = 0.0;
                                    native_kernel_dWdr_and_deriv(r, hj, dWo_j, dtid_j);
                                    fac_acc += -(ztj / mi) * dWo_j;
                                    fac_tid += -(ztj / mi) * dtid_j;
                                }
                            }
                        }

                        double f_pm_pot = 1.0, f_pm_acc = 1.0, f_pm_tid_ex = 0.0;
                        if(pm_active && pm_asmth > 0.0) {
                            pm_shortrange_factors(r, pm_asmth, f_pm_pot, f_pm_acc, f_pm_tid_ex);
                        }
                        const double fa = fac_acc * f_pm_acc;
                        const double fp = fac_pot * f_pm_pot;
                        ax    += fa * dx;
                        ay    += fa * dy;
                        az    += fa * dz;
                        pot_i += fp;

                        if(g_j != excl_g) {
                            ax_ex += fa * dx;
                            ay_ex += fa * dy;
                            az_ex += fa * dz;
                        }

                        if(compute_jerk) {
                            const double dvx = src[3] - vxi;
                            const double dvy = src[4] - vyi;
                            const double dvz = src[5] - vzi;
                            const double rdv = dx * dvx + dy * dvy + dz * dvz;
                            const double ft  = fac_tid * f_pm_acc + fac_acc * f_pm_tid_ex;
                            jx += fa * dvx - ft * rdv * dx;
                            jy += fa * dvy - ft * rdv * dy;
                            jz += fa * dvz - ft * rdv * dz;
                        }
                    }

                    const double agx = G * ax, agy = G * ay, azg = G * az;
                    p_oa[3 * s + 0] = agx;
                    p_oa[3 * s + 1] = agy;
                    p_oa[3 * s + 2] = azg;
                    if(compute_jerk) {
                        p_oj[3 * s + 0] = G * jx;
                        p_oj[3 * s + 1] = G * jy;
                        p_oj[3 * s + 2] = G * jz;
                    }
                    if(want_excl) {
                        p_oex[3 * s + 0] = G * ax_ex;
                        p_oex[3 * s + 1] = G * ay_ex;
                        p_oex[3 * s + 2] = G * az_ex;
                    }
                    Kokkos::atomic_add(&p_res[0], mi * agx);
                    Kokkos::atomic_add(&p_res[1], mi * agy);
                    Kokkos::atomic_add(&p_res[2], mi * azg);
                    Kokkos::atomic_add(&p_res[3], mi * (agx * agx + agy * agy + azg * azg));
                    Kokkos::atomic_add(&p_res[4], mi);
                    Kokkos::atomic_add(&p_res[5], 0.5 * G * mi * pot_i);
                });
            ExecSpace().fence("ml_dg_dir_pairs");
            Kokkos::deep_copy(plan.h_out_a, plan.d_out_a);
            if(compute_jerk) {Kokkos::deep_copy(plan.h_out_j,  plan.d_out_j);}
            if(want_excl)    {Kokkos::deep_copy(plan.h_out_ex, plan.d_out_ex);}
            Kokkos::deep_copy(plan.h_res, plan.d_res);
            for(int k = 0; k < 6; k++) {loc6[k] = plan.h_res(k);}
        } catch(...) {
            k_err_loc = 1;
        }
    }
    MPI_Allreduce(&k_err_loc, &k_err_glb, 1, MPI_INT, MPI_MAX, comm);
    if(k_err_glb != 0) {return false;}

    for(int s = 0; s < n_dir_loc; s++) {
        const int i = plan.local_indices[s];
        ax_out[i] += plan.h_out_a(3 * s + 0);
        ay_out[i] += plan.h_out_a(3 * s + 1);
        az_out[i] += plan.h_out_a(3 * s + 2);
        if(compute_jerk && jx_out && jy_out && jz_out) {
            (*jx_out)[i] += plan.h_out_j(3 * s + 0);
            (*jy_out)[i] += plan.h_out_j(3 * s + 1);
            (*jz_out)[i] += plan.h_out_j(3 * s + 2);
        }
        if(want_excl) {
            (*ax_excl_out)[i] += plan.h_out_ex(3 * s + 0);
            (*ay_excl_out)[i] += plan.h_out_ex(3 * s + 1);
            (*az_excl_out)[i] += plan.h_out_ex(3 * s + 2);
        }
    }

    double glob[6] = {0, 0, 0, 0, 0, 0};
    MPI_Allreduce(loc6, glob, 6, MPI_DOUBLE, MPI_SUM, comm);
    U_self_out = glob[5];
    const double M_dir = glob[4];
    const double a_rms = (M_dir > 0.0) ? std::sqrt(std::max(glob[3] / M_dir, 0.0)) : 0.0;
    const double r_mag = std::sqrt(glob[0] * glob[0] + glob[1] * glob[1] + glob[2] * glob[2]);
    int_com_res_out = (M_dir > 0.0 && a_rms > 0.0) ? (r_mag / (M_dir * a_rms)) : 0.0;
    return true;
}

/* ============================================================================
 * 8. Inter-Clump Full Central Second-Moment Energy, Forces, and Hermite Jerk
 * ============================================================================ */

static void compute_interclump_pair_g(const double d[3], double Mc, double Mcp,
                                      const double Ic[6], const double Icp[6],
                                      const GravRolloutConfig &cfg,
                                      double g_out[3], double &A_out, double &B_out,
                                      double n_out[3], double &U_pair_out,
                                      double &V1_out, double &V2_out, double &V3_out)
{
    const double D2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    if(!(D2 > 0.0)) {
        g_out[0] = g_out[1] = g_out[2] = 0.0;
        n_out[0] = n_out[1] = n_out[2] = 0.0;
        A_out = B_out = U_pair_out = V1_out = V2_out = V3_out = 0.0;
        return;
    }
    const double D = std::sqrt(D2);
    const double iD = 1.0 / D;
    n_out[0] = d[0] * iD; n_out[1] = d[1] * iD; n_out[2] = d[2] * iD;

    double V = 0.0, V1 = 0.0, V2 = 0.0, V3 = 0.0;
    eval_interclump_V_d0123(D, cfg.G, cfg.pm_active, cfg.pm_asmth, cfg.pm_rcut, V, V1, V2, V3);
    V1_out = V1; V2_out = V2; V3_out = V3;

    const double A = V1 * iD;
    const double B = V2 - A;
    A_out = A; B_out = B;

    double S[6];
    for(int h = 0; h < 6; h++) {S[h] = Mc * Icp[h] + Mcp * Ic[h];}
    const double T0 = S[0] + S[3] + S[5];
    const double Px = S[0] * n_out[0] + S[1] * n_out[1] + S[2] * n_out[2];
    const double Py = S[1] * n_out[0] + S[3] * n_out[1] + S[4] * n_out[2];
    const double Pz = S[2] * n_out[0] + S[4] * n_out[1] + S[5] * n_out[2];
    const double Q  = Px * n_out[0] + Py * n_out[1] + Pz * n_out[2];

    U_pair_out = Mc * Mcp * V + 0.5 * (A * T0 + B * Q);

    const double B_over_D = B * iD;
    const double scalar_n = Mc * Mcp * V1 + 0.5 * (B_over_D * T0 + (V3 - 3.0 * B_over_D) * Q);
    g_out[0] = scalar_n * n_out[0] + B_over_D * Px;
    g_out[1] = scalar_n * n_out[1] + B_over_D * Py;
    g_out[2] = scalar_n * n_out[2] + B_over_D * Pz;
}

static void add_interclump_forces_and_jerk(
    const GravRolloutConfig &cfg,
    int K_clump,
    const double M_c[kMaxClumps],
    const double x_com[kMaxClumps][3],
    const double v_com[kMaxClumps][3],
    const double I_c[kMaxClumps][6],
    const double Idot_c[kMaxClumps][6],
    const std::vector<double> &x, const std::vector<double> &y, const std::vector<double> &z,
    const std::vector<double> &vx, const std::vector<double> &vy, const std::vector<double> &vz,
    const std::vector<int> &clump_id,
    bool compute_jerk, double dt_sub_phys,
    std::vector<double> &ax, std::vector<double> &ay, std::vector<double> &az,
    std::vector<double> *jx, std::vector<double> *jy, std::vector<double> *jz,
    double &U_inter_out)
{
    U_inter_out = 0.0;
    if(K_clump <= 1) {return;}

    double a_com_clump[kMaxClumps][3] = {{0}};
    double j_com_clump[kMaxClumps][3] = {{0}};
    /* Accumulate symmetric tidal tensor T_tid[c][6] and its time derivative Tdot_tid[c][6] per clump */
    double T_tid[kMaxClumps][6]    = {{0}};
    double Tdot_tid[kMaxClumps][6] = {{0}};

    for(int c = 0; c < K_clump; c++) {
        for(int cp = c + 1; cp < K_clump; cp++) {
            double d[3] = {
                periodic_wrap_delta(x_com[cp][0] - x_com[c][0], cfg.BoxSize, cfg.periodic),
                periodic_wrap_delta(x_com[cp][1] - x_com[c][1], cfg.BoxSize, cfg.periodic),
                periodic_wrap_delta(x_com[cp][2] - x_com[c][2], cfg.BoxSize, cfg.periodic)
            };
            double g[3], n[3], A = 0.0, B = 0.0, U_pair = 0.0, V1 = 0.0, V2 = 0.0, V3 = 0.0;
            compute_interclump_pair_g(d, M_c[c], M_c[cp], I_c[c], I_c[cp], cfg,
                                      g, A, B, n, U_pair, V1, V2, V3);
            U_inter_out += U_pair;

            const double iMc  = 1.0 / M_c[c];
            const double iMcp = 1.0 / M_c[cp];
            for(int k = 0; k < 3; k++) {
                a_com_clump[c][k]  +=  g[k] * iMc;
                a_com_clump[cp][k] -=  g[k] * iMcp;
            }
            /* Symmetric Hessian H_{ab} = A * delta_{ab} + B * n_a * n_b */
            const double H[6] = {
                A + B * n[0] * n[0], B * n[0] * n[1], B * n[0] * n[2],
                A + B * n[1] * n[1], B * n[1] * n[2],
                A + B * n[2] * n[2]
            };
            for(int h = 0; h < 6; h++) {
                T_tid[c][h]  += M_c[cp] * H[h];
                T_tid[cp][h] += M_c[c]  * H[h];
            }

            if(compute_jerk) {
                const double dd[3] = {
                    v_com[cp][0] - v_com[c][0],
                    v_com[cp][1] - v_com[c][1],
                    v_com[cp][2] - v_com[c][2]
                };
                const double D = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                const double v_mag = std::sqrt(dd[0] * dd[0] + dd[1] * dd[1] + dd[2] * dd[2]);
                double Idot_mag = 0.0;
                for(int h = 0; h < 6; h++) {
                    Idot_mag = std::max(Idot_mag, std::fabs(Idot_c[c][h]) + std::fabs(Idot_c[cp][h]));
                }
                if(D > 0.0 && (v_mag > 0.0 || Idot_mag > 0.0)) {
                    /* Analytical dH/dt for tidal tensor */
                    const double Ddot = dd[0] * n[0] + dd[1] * n[1] + dd[2] * n[2];
                    const double iD   = 1.0 / D;
                    const double Adot = (B * iD) * Ddot;
                    const double Bdot = (V3 - B * iD) * Ddot;
                    const double ndot[3] = {
                        (dd[0] - Ddot * n[0]) * iD,
                        (dd[1] - Ddot * n[1]) * iD,
                        (dd[2] - Ddot * n[2]) * iD
                    };
                    const double Hdot[6] = {
                        Adot + Bdot * n[0] * n[0] + 2.0 * B * n[0] * ndot[0],
                        Bdot * n[0] * n[1] + B * (ndot[0] * n[1] + n[0] * ndot[1]),
                        Bdot * n[0] * n[2] + B * (ndot[0] * n[2] + n[0] * ndot[2]),
                        Adot + Bdot * n[1] * n[1] + 2.0 * B * n[1] * ndot[1],
                        Bdot * n[1] * n[2] + B * (ndot[1] * n[2] + n[1] * ndot[2]),
                        Adot + Bdot * n[2] * n[2] + 2.0 * B * n[2] * ndot[2]
                    };
                    for(int h = 0; h < 6; h++) {
                        Tdot_tid[c][h]  += M_c[cp] * Hdot[h];
                        Tdot_tid[cp][h] += M_c[c]  * Hdot[h];
                    }
                    /* Scale-free centered directional derivative of COM pair force g(t) along (dd, Idot) */
                    double t_scale = std::numeric_limits<double>::infinity();
                    if(v_mag > 0.0) {t_scale = std::min(t_scale, D / v_mag);}
                    const double tr_c  = std::fabs(I_c[c][0])  + std::fabs(I_c[c][3])  + std::fabs(I_c[c][5]);
                    const double tr_cp = std::fabs(I_c[cp][0]) + std::fabs(I_c[cp][3]) + std::fabs(I_c[cp][5]);
                    for(int h = 0; h < 6; h++) {
                        const double idc  = std::fabs(Idot_c[c][h]);
                        const double idcp = std::fabs(Idot_c[cp][h]);
                        if(idc > 0.0) {
                            const double ic_sc = std::max(tr_c, std::fabs(I_c[c][h]));
                            if(ic_sc > 0.0) {t_scale = std::min(t_scale, ic_sc / idc);}
                        }
                        if(idcp > 0.0) {
                            const double icp_sc = std::max(tr_cp, std::fabs(I_c[cp][h]));
                            if(icp_sc > 0.0) {t_scale = std::min(t_scale, icp_sc / idcp);}
                        }
                    }
                    if(!std::isfinite(t_scale) || !(t_scale > 0.0)) {
                        t_scale = (dt_sub_phys > 0.0) ? dt_sub_phys : 1.0;
                    }
                    const double dt_fd = 1.0e-6 * t_scale;
                    double d_p[3], d_m[3], Ic_p[6], Ic_m[6], Icp_p[6], Icp_m[6];
                    for(int k = 0; k < 3; k++) {
                        d_p[k] = d[k] + dt_fd * dd[k];
                        d_m[k] = d[k] - dt_fd * dd[k];
                    }
                    for(int h = 0; h < 6; h++) {
                        Ic_p[h]  = I_c[c][h]  + dt_fd * Idot_c[c][h];
                        Ic_m[h]  = I_c[c][h]  - dt_fd * Idot_c[c][h];
                        Icp_p[h] = I_c[cp][h] + dt_fd * Idot_c[cp][h];
                        Icp_m[h] = I_c[cp][h] - dt_fd * Idot_c[cp][h];
                    }
                    double gp[3], gm[3], tmpn[3], tA, tB, tU, t1, t2, t3;
                    compute_interclump_pair_g(d_p, M_c[c], M_c[cp], Ic_p, Icp_p, cfg, gp, tA, tB, tmpn, tU, t1, t2, t3);
                    compute_interclump_pair_g(d_m, M_c[c], M_c[cp], Ic_m, Icp_m, cfg, gm, tA, tB, tmpn, tU, t1, t2, t3);
                    const double inv_2dt = 0.5 / dt_fd;
                    for(int k = 0; k < 3; k++) {
                        const double gdot = (gp[k] - gm[k]) * inv_2dt;
                        j_com_clump[c][k]  += gdot * iMc;
                        j_com_clump[cp][k] -= gdot * iMcp;
                    }
                }
            }
        }
    }

    const int n_loc = static_cast<int>(x.size());
    for(int i = 0; i < n_loc; i++) {
        const int c = clump_id[i];
        const double rx = periodic_wrap_delta(x[i] - x_com[c][0], cfg.BoxSize, cfg.periodic);
        const double ry = periodic_wrap_delta(y[i] - x_com[c][1], cfg.BoxSize, cfg.periodic);
        const double rz = periodic_wrap_delta(z[i] - x_com[c][2], cfg.BoxSize, cfg.periodic);
        const double *T = T_tid[c];
        ax[i] += a_com_clump[c][0] - (T[0] * rx + T[1] * ry + T[2] * rz);
        ay[i] += a_com_clump[c][1] - (T[1] * rx + T[3] * ry + T[4] * rz);
        az[i] += a_com_clump[c][2] - (T[2] * rx + T[4] * ry + T[5] * rz);
        if(compute_jerk && jx && jy && jz) {
            const double vrx = vx[i] - v_com[c][0];
            const double vry = vy[i] - v_com[c][1];
            const double vrz = vz[i] - v_com[c][2];
            const double *Td = Tdot_tid[c];
            (*jx)[i] += j_com_clump[c][0] - (Td[0] * rx + Td[1] * ry + Td[2] * rz) - (T[0] * vrx + T[1] * vry + T[2] * vrz);
            (*jy)[i] += j_com_clump[c][1] - (Td[1] * rx + Td[3] * ry + Td[4] * rz) - (T[1] * vrx + T[3] * vry + T[4] * vrz);
            (*jz)[i] += j_com_clump[c][2] - (Td[2] * rx + Td[4] * ry + Td[5] * rz) - (T[2] * vrx + T[4] * vry + T[5] * vrz);
        }
    }
}

/* ============================================================================
 * 9. Head::Potential Lease Evaluation for Multipole Clumps (Device-Backed,
 *    COM-Jacobian-Exact, Energy-Consistent, with Scale-Free Hermite Jerk)
 * ============================================================================ */

static bool eval_head_potential_clump(
    const GravRolloutConfig &cfg,
    const MultipoleBasisPOD &basis,
    PotEvalWorkspace &pws,
    const std::vector<double> &x, const std::vector<double> &y, const std::vector<double> &z,
    const std::vector<double> &vx, const std::vector<double> &vy, const std::vector<double> &vz,
    const std::vector<double> &mass,
    const std::vector<int> &subset_idx,
    const double x_com[3], const double v_com[3], double M_c,
    bool compute_jerk,
    std::vector<double> &ax, std::vector<double> &ay, std::vector<double> &az,
    std::vector<double> *jx, std::vector<double> *jy, std::vector<double> *jz,
    double &U_pot_out,
    uint64_t &ood_rejects,
    MPI_Comm comm)
{
    U_pot_out = 0.0;
    if(!cfg.pot_lease || !cfg.pot_lease->valid) {return true;}
    const int n_sub = static_cast<int>(subset_idx.size());
    const double inv_rh    = (basis.r_half_0 > 0.0) ? (1.0 / basis.r_half_0) : 1.0;
    const double phi_scale = cfg.G * M_c * inv_rh;
    const double a_scale   = phi_scale * inv_rh;

    int loc_ok = (pws.ready && n_sub <= pws.n_cap && (!compute_jerk || (2 * n_sub) <= pws.n_cap)) ? 1 : 0;
    double pot_red_loc[5] = {0.0, 0.0, 0.0, 0.0, 0.0}; /* [sum m*ax, sum m*ay, sum m*az, sum m, sum m*phi] */
    double pot_red_glb[5] = {0.0, 0.0, 0.0, 0.0, 0.0};

    if(loc_ok && n_sub > 0) {
        try {
            for(int s = 0; s < n_sub; s++) {
                const int i = subset_idx[s];
                pws.h_in(3 * s + 0) = periodic_wrap_delta(x[i] - x_com[0], cfg.BoxSize, cfg.periodic) * inv_rh;
                pws.h_in(3 * s + 1) = periodic_wrap_delta(y[i] - x_com[1], cfg.BoxSize, cfg.periodic) * inv_rh;
                pws.h_in(3 * s + 2) = periodic_wrap_delta(z[i] - x_com[2], cfg.BoxSize, cfg.periodic) * inv_rh;
            }
            Kokkos::deep_copy(pws.d_in, pws.h_in);
            const bool eval_ok = ml_schema_dag::eval_potential_batch_device(
                *cfg.pot_lease, pws.d_in.data(), pws.d_phi.data(), pws.d_acc.data(), pws.d_ood.data(),
                static_cast<uint64_t>(n_sub), cfg.pot_ood_pad_frac, nullptr);
            ExecSpace().fence("ml_dg_pot_eval");
            if(!eval_ok) {
                loc_ok = 0;
            } else {
                Kokkos::deep_copy(pws.h_phi, pws.d_phi);
                Kokkos::deep_copy(pws.h_acc, pws.d_acc);
                Kokkos::deep_copy(pws.h_ood, pws.d_ood);
                for(int s = 0; s < n_sub; s++) {
                    if(pws.h_ood(s) == 0u ||
                       !std::isfinite(pws.h_phi(s)) ||
                       !std::isfinite(pws.h_acc(3 * s + 0)) ||
                       !std::isfinite(pws.h_acc(3 * s + 1)) ||
                       !std::isfinite(pws.h_acc(3 * s + 2))) {
                        loc_ok = 0;
                        break;
                    }
                    const int i = subset_idx[s];
                    const double mi = mass[i];
                    const double apx = a_scale * pws.h_acc(3 * s + 0);
                    const double apy = a_scale * pws.h_acc(3 * s + 1);
                    const double apz = a_scale * pws.h_acc(3 * s + 2);
                    pws.ax_tmp[s] = apx;
                    pws.ay_tmp[s] = apy;
                    pws.az_tmp[s] = apz;
                    pot_red_loc[0] += mi * apx;
                    pot_red_loc[1] += mi * apy;
                    pot_red_loc[2] += mi * apz;
                    pot_red_loc[3] += mi;
                    pot_red_loc[4] += mi * (phi_scale * pws.h_phi(s));
                }
            }
        } catch(...) {
            loc_ok = 0;
        }
    }
    int glb_ok = 0;
    MPI_Allreduce(&loc_ok, &glb_ok, 1, MPI_INT, MPI_LAND, comm);
    if(!glb_ok) {
        ood_rejects++;
        return false;
    }

    /* Exact COM-Jacobian subtraction on Head::Potential accelerations -> sum_i m_i * a_pot_i === 0 */
    MPI_Allreduce(pot_red_loc, pot_red_glb, 5, MPI_DOUBLE, MPI_SUM, comm);
    const double M_pot = pot_red_glb[3];
    const double acx = (M_pot > 0.0) ? (pot_red_glb[0] / M_pot) : 0.0;
    const double acy = (M_pot > 0.0) ? (pot_red_glb[1] / M_pot) : 0.0;
    const double acz = (M_pot > 0.0) ? (pot_red_glb[2] / M_pot) : 0.0;
    for(int s = 0; s < n_sub; s++) {
        const int i = subset_idx[s];
        ax[i] += pws.ax_tmp[s] - acx;
        ay[i] += pws.ay_tmp[s] - acy;
        az[i] += pws.az_tmp[s] - acz;
    }
    /* Exact Hamiltonian for frozen pointwise potential phi_net(r_i - x_COM):
     *   U_pot = +1.0 * sum_j m_j * phi_net(r_j - x_COM)
     * Differentiating wrt r_i (including d(x_COM)/dr_i = (m_i/M) * I) yields
     *   -(1/m_i) grad_{r_i} U_pot = -grad phi_net(r_i - x_COM) + (1/M) sum_j m_j grad phi_net(r_j - x_COM)
     *                             = a_raw_i - a_COM_mean,
     * matching the COM-subtracted acceleration applied above exactly (factor 0.5 applies only
     * to bilinear pair potentials where differentiating hits both particles i and j). */
    U_pot_out = pot_red_glb[4];

    /* Optional scale-free directional FD Hermite material-derivative jerk (v_rel . grad a_pot) with COM subtraction */
    if(compute_jerk && jx && jy && jz) {
        double v2_loc[2] = {0.0, 0.0}, v2_glb[2] = {0.0, 0.0};
        for(int s = 0; s < n_sub; s++) {
            const int i = subset_idx[s];
            const double vrx = vx[i] - v_com[0];
            const double vry = vy[i] - v_com[1];
            const double vrz = vz[i] - v_com[2];
            v2_loc[0] += mass[i] * (vrx * vrx + vry * vry + vrz * vrz);
            v2_loc[1] += mass[i];
        }
        MPI_Allreduce(v2_loc, v2_glb, 2, MPI_DOUBLE, MPI_SUM, comm);
        const double v_rms_c = (v2_glb[1] > 0.0) ? std::sqrt(std::max(v2_glb[0] / v2_glb[1], 0.0)) : 0.0;

        int j_ok_loc = 1, j_ok_glb = 0;
        double jcom_loc[4] = {0.0, 0.0, 0.0, 0.0}, jcom_glb[4] = {0.0, 0.0, 0.0, 0.0};
        if(n_sub > 0 && v_rms_c > 0.0 && basis.r_half_0 > 0.0) {
            try {
                for(int s = 0; s < n_sub; s++) {
                    const int i = subset_idx[s];
                    const double rx  = periodic_wrap_delta(x[i] - x_com[0], cfg.BoxSize, cfg.periodic);
                    const double ry  = periodic_wrap_delta(y[i] - x_com[1], cfg.BoxSize, cfg.periodic);
                    const double rz  = periodic_wrap_delta(z[i] - x_com[2], cfg.BoxSize, cfg.periodic);
                    const double vrx = vx[i] - v_com[0];
                    const double vry = vy[i] - v_com[1];
                    const double vrz = vz[i] - v_com[2];
                    const double vmag = std::sqrt(vrx * vrx + vry * vry + vrz * vrz);
                    const double vden = std::max(vmag, v_rms_c);
                    const double h_fd = 1.0e-5 * basis.r_half_0 / vden;
                    pws.h_fd_tmp[s] = h_fd;
                    const int sp = 2 * s;
                    const int sm = 2 * s + 1;
                    pws.h_in(3 * sp + 0) = (rx + h_fd * vrx) * inv_rh;
                    pws.h_in(3 * sp + 1) = (ry + h_fd * vry) * inv_rh;
                    pws.h_in(3 * sp + 2) = (rz + h_fd * vrz) * inv_rh;
                    pws.h_in(3 * sm + 0) = (rx - h_fd * vrx) * inv_rh;
                    pws.h_in(3 * sm + 1) = (ry - h_fd * vry) * inv_rh;
                    pws.h_in(3 * sm + 2) = (rz - h_fd * vrz) * inv_rh;
                }
                Kokkos::deep_copy(pws.d_in, pws.h_in);
                const bool ok_j = ml_schema_dag::eval_potential_batch_device(
                    *cfg.pot_lease, pws.d_in.data(), pws.d_phi.data(), pws.d_acc.data(), pws.d_ood.data(),
                    static_cast<uint64_t>(2 * n_sub), cfg.pot_ood_pad_frac, nullptr);
                ExecSpace().fence("ml_dg_pot_jerk");
                if(!ok_j) {
                    j_ok_loc = 0;
                } else {
                    Kokkos::deep_copy(pws.h_acc, pws.d_acc);
                    Kokkos::deep_copy(pws.h_ood, pws.d_ood);
                    for(int s = 0; s < n_sub; s++) {
                        const int sp = 2 * s, sm = 2 * s + 1;
                        if(pws.h_ood(sp) == 0u || pws.h_ood(sm) == 0u) {
                            j_ok_loc = 0;
                            break;
                        }
                        const double inv_2h = 0.5 / pws.h_fd_tmp[s];
                        const double jpx = a_scale * (pws.h_acc(3 * sp + 0) - pws.h_acc(3 * sm + 0)) * inv_2h;
                        const double jpy = a_scale * (pws.h_acc(3 * sp + 1) - pws.h_acc(3 * sm + 1)) * inv_2h;
                        const double jpz = a_scale * (pws.h_acc(3 * sp + 2) - pws.h_acc(3 * sm + 2)) * inv_2h;
                        if(!std::isfinite(jpx) || !std::isfinite(jpy) || !std::isfinite(jpz)) {
                            j_ok_loc = 0;
                            break;
                        }
                        pws.jx_tmp[s] = jpx;
                        pws.jy_tmp[s] = jpy;
                        pws.jz_tmp[s] = jpz;
                        const double mi = mass[subset_idx[s]];
                        jcom_loc[0] += mi * jpx;
                        jcom_loc[1] += mi * jpy;
                        jcom_loc[2] += mi * jpz;
                        jcom_loc[3] += mi;
                    }
                }
            } catch(...) {
                j_ok_loc = 0;
            }
        }
        MPI_Allreduce(&j_ok_loc, &j_ok_glb, 1, MPI_INT, MPI_LAND, comm);
        if(!j_ok_glb) {
            ood_rejects++;
            return false;
        }
        if(v_rms_c > 0.0 && basis.r_half_0 > 0.0) {
            MPI_Allreduce(jcom_loc, jcom_glb, 4, MPI_DOUBLE, MPI_SUM, comm);
            const double M_j = jcom_glb[3];
            const double jcx = (M_j > 0.0) ? (jcom_glb[0] / M_j) : 0.0;
            const double jcy = (M_j > 0.0) ? (jcom_glb[1] / M_j) : 0.0;
            const double jcz = (M_j > 0.0) ? (jcom_glb[2] / M_j) : 0.0;
            for(int s = 0; s < n_sub; s++) {
                const int i = subset_idx[s];
                (*jx)[i] += pws.jx_tmp[s] - jcx;
                (*jy)[i] += pws.jy_tmp[s] - jcy;
                (*jz)[i] += pws.jz_tmp[s] - jcz;
            }
        }
    }
    return true;
}

/* ============================================================================
 * 10. Full-System State & Collective Force Evaluator (with Live Guards)
 * ============================================================================ */

/* ============================================================================
 * 10b. Conservative Spatially-Varying External Potential Phi_ext,c(r) Fitted at t0
 *      - Multipole clumps (N_c > 512): 16-knot C^2-at-R_0 B-spline x l_max=2 solid harmonics
 *        (fixed inertial x_ext = x_COM(t0), gauge c[0,15]=0, NUMDIMS-aware active modes,
 *         sparse 36-col banded Kokkos accumulation, rank-0 SPD Cholesky + MPI_Bcast).
 *      - Direct clumps (16 <= N_c <= 512): nondimensionalized L_ref-scaled 9-param quadratic
 *        tidal potential Phi_ext(r_tilde) = -L_ref*(g0.r_tilde + 0.5*r_tilde^T T_tilde r_tilde).
 * ============================================================================ */

enum ExtPotKind : int {
    EXT_POT_NONE      = 0,
    EXT_POT_BSPLINE   = 1,
    EXT_POT_QUADRATIC = 2
};

constexpr int kExtMaxModes = kNModesL2; /* 9 */
constexpr int kExtMaxP     = kExtMaxModes * kExtNShell; /* 144 */

struct ExtPotClump {
    ExtPotKind kind      = EXT_POT_NONE;
    double     x_ext[3]  = {0.0, 0.0, 0.0};
    double     R_0       = 0.0;
    double     R_max     = 0.0; /* R_31 for B-spline, 2*r_max0 for quadratic */
    double     eps_reg   = 0.0;
    double     L_ref     = 1.0;
    double     T_ext[kExtNKnotVec]{};
    double     c_bspl[kExtMaxModes * kExtNShell]{}; /* full [m * kExtNShell + k], unused modes = 0 */
    double     g0[3]     = {0.0, 0.0, 0.0};
    double     T_tid[6]  = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}; /* [xx, xy, xz, yy, yz, zz] in physical units */
};

static inline void get_ext_active_modes(int modes_out[kExtMaxModes], int &n_modes_out)
{
#if (NUMDIMS == 1)
    modes_out[0] = 0; modes_out[1] = 2; modes_out[2] = 7;
    n_modes_out = 3;
#elif (NUMDIMS == 2)
    modes_out[0] = 0; modes_out[1] = 2; modes_out[2] = 3;
    modes_out[3] = 4; modes_out[4] = 7; modes_out[5] = 8;
    n_modes_out = 6;
#else
    for(int m = 0; m < kExtMaxModes; m++) {modes_out[m] = m;}
    n_modes_out = kExtMaxModes;
#endif
}

/* Dense symmetric positive-definite Cholesky solver (G stored upper-packed or full n x n).
 * Returns false if matrix is not numerically SPD. */
static bool solve_spd_cholesky(int n, const std::vector<double> &A_upper,
                               const std::vector<double> &b, std::vector<double> &x_out)
{
    if(n <= 0) {return false;}
    std::vector<double> L(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
    auto idx_up = [n](int r, int c) -> size_t {
        return static_cast<size_t>(r) * static_cast<size_t>(n) - (static_cast<size_t>(r) * static_cast<size_t>(r - 1)) / 2ULL
             + static_cast<size_t>(c - r);
    };
    for(int i = 0; i < n; i++) {
        for(int j = 0; j <= i; j++) {
            double s = A_upper[idx_up(j, i)];
            for(int k = 0; k < j; k++) {
                s -= L[static_cast<size_t>(i) * n + k] * L[static_cast<size_t>(j) * n + k];
            }
            if(i == j) {
                if(!(s > 0.0) || !std::isfinite(s)) {return false;}
                L[static_cast<size_t>(i) * n + j] = std::sqrt(s);
            } else {
                L[static_cast<size_t>(i) * n + j] = s / L[static_cast<size_t>(j) * n + j];
            }
        }
    }
    std::vector<double> y(static_cast<size_t>(n), 0.0);
    for(int i = 0; i < n; i++) {
        double s = b[static_cast<size_t>(i)];
        for(int k = 0; k < i; k++) {s -= L[static_cast<size_t>(i) * n + k] * y[static_cast<size_t>(k)];}
        y[static_cast<size_t>(i)] = s / L[static_cast<size_t>(i) * n + i];
    }
    x_out.assign(static_cast<size_t>(n), 0.0);
    for(int i = n - 1; i >= 0; i--) {
        double s = y[static_cast<size_t>(i)];
        for(int k = i + 1; k < n; k++) {s -= L[static_cast<size_t>(k) * n + i] * x_out[static_cast<size_t>(k)];}
        x_out[static_cast<size_t>(i)] = s / L[static_cast<size_t>(i) * n + i];
        if(!std::isfinite(x_out[static_cast<size_t>(i)])) {return false;}
    }
    return true;
}

/* Evaluate conservative external potential, acceleration, and optional Hermite jerk at one point.
 * Returns false if |r - x_ext| exceeds R_max (triggers clean t0 reject -> r31_rejects++). */
KOKKOS_INLINE_FUNCTION bool eval_ext_pot_point_dev(
    const ExtPotClump &ep,
    double px, double py, double pz,
    double vx, double vy, double vz,
    double boxsize, bool periodic,
    bool compute_jerk,
    double &phi_out,
    double &ax_out, double &ay_out, double &az_out,
    double &jx_out, double &jy_out, double &jz_out)
{
    phi_out = 0.0;
    ax_out = ay_out = az_out = 0.0;
    jx_out = jy_out = jz_out = 0.0;
    if(ep.kind == EXT_POT_NONE) {return true;}

    const double rx = periodic_wrap_delta(px - ep.x_ext[0], boxsize, periodic);
    const double ry = periodic_wrap_delta(py - ep.x_ext[1], boxsize, periodic);
    const double rz = periodic_wrap_delta(pz - ep.x_ext[2], boxsize, periodic);
    const double r  = sqrt(rx * rx + ry * ry + rz * rz);
    if(!(r <= ep.R_max) || !(r == r)) {return false;}

    if(ep.kind == EXT_POT_QUADRATIC) {
        const double Txx = ep.T_tid[0], Txy = ep.T_tid[1], Txz = ep.T_tid[2];
        const double Tyy = ep.T_tid[3], Tyz = ep.T_tid[4], Tzz = ep.T_tid[5];
        const double Trx = Txx * rx + Txy * ry + Txz * rz;
        const double Try = Txy * rx + Tyy * ry + Tyz * rz;
        const double Trz = Txz * rx + Tyz * ry + Tzz * rz;
        phi_out = -(ep.g0[0] * rx + ep.g0[1] * ry + ep.g0[2] * rz
                    + 0.5 * (rx * Trx + ry * Try + rz * Trz));
        ax_out  = ep.g0[0] + Trx;
        ay_out  = ep.g0[1] + Try;
        az_out  = ep.g0[2] + Trz;
        if(compute_jerk) {
            jx_out = Txx * vx + Txy * vy + Txz * vz;
            jy_out = Txy * vx + Tyy * vy + Tyz * vz;
            jz_out = Txz * vx + Tyz * vy + Tzz * vz;
        }
        return true;
    }

    int idx[4], n_act = 0;
    double phi[4], d1[4], d2[4];
    if(!eval_folded_c2_cubic_bspline_n_dev<kExtNShell>(r, ep.T_ext, idx, phi, d1, d2, n_act)) {
        return false;
    }
    double Rlm[kNModesL4], dRlm[kNModesL4][3], d2Rlm[kNModesL4][6];
    eval_orthonormal_solid_harmonics(rx, ry, rz, 2, compute_jerk, Rlm, dRlm, d2Rlm);

    const bool   above  = (r > ep.R_0);
    const double inv_r  = above ? (1.0 / r) : 0.0;
    const double inv_r2 = inv_r * inv_r;
    const double inv_r3 = inv_r2 * inv_r;
    const double s_reg  = r * r + ep.eps_reg * ep.eps_reg;
    const double inv_s  = 1.0 / s_reg;
    const double inv_sr = 1.0 / sqrt(s_reg);
    double w_l[3] = {1.0, inv_sr, inv_sr * inv_sr};
    const double rdotv = rx * vx + ry * vy + rz * vz;

    double pot_s = 0.0;
    double ax = 0.0, ay = 0.0, az = 0.0;
    double jx = 0.0, jy = 0.0, jz = 0.0;
    for(int m = 0; m < kExtMaxModes; m++) {
        const int l = mode_degree_l(m);
        const double wl  = w_l[l];
        const double w1r = -static_cast<double>(l) * wl * inv_s;
        const double w2r = static_cast<double>(l * (l + 2)) * wl * inv_s * inv_s;
        const double Rm  = Rlm[m];
        const double dRx = dRlm[m][0], dRy = dRlm[m][1], dRz = dRlm[m][2];
        const double dR_dot_v = compute_jerk ? (dRx * vx + dRy * vy + dRz * vz) : 0.0;
        const double hRx = compute_jerk ? (d2Rlm[m][0] * vx + d2Rlm[m][1] * vy + d2Rlm[m][2] * vz) : 0.0;
        const double hRy = compute_jerk ? (d2Rlm[m][1] * vx + d2Rlm[m][3] * vy + d2Rlm[m][4] * vz) : 0.0;
        const double hRz = compute_jerk ? (d2Rlm[m][2] * vx + d2Rlm[m][4] * vy + d2Rlm[m][5] * vz) : 0.0;
        for(int a = 0; a < n_act; a++) {
            const int ka = idx[a];
            const double cmk = ep.c_bspl[m * kExtNShell + ka];
            if(cmk == 0.0) {continue;}
            const double gk  = phi[a] * wl;
            const double p1r = above ? (d1[a] * inv_r) : 0.0;
            const double cB  = p1r * wl + phi[a] * w1r;
            const double c_rad = cB * Rm;
            pot_s += cmk * (gk * Rm);
            ax    += cmk * (c_rad * rx + gk * dRx);
            ay    += cmk * (c_rad * ry + gk * dRy);
            az    += cmk * (c_rad * rz + gk * dRz);
            if(compute_jerk) {
                const double p2r  = above ? (d2[a] * inv_r2 - d1[a] * inv_r3) : 0.0;
                const double cA   = p2r * wl + 2.0 * p1r * w1r + phi[a] * w2r;
                const double c_r  = cA * Rm * rdotv + cB * dR_dot_v;
                const double c_dR = cB * rdotv;
                const double c_v  = cB * Rm;
                jx += cmk * (c_r * rx + c_v * vx + c_dR * dRx + gk * hRx);
                jy += cmk * (c_r * ry + c_v * vy + c_dR * dRy + gk * hRy);
                jz += cmk * (c_r * rz + c_v * vz + c_dR * dRz + gk * hRz);
            }
        }
    }
    phi_out = -pot_s;
    ax_out  = ax;
    ay_out  = ay;
    az_out  = az;
    jx_out  = jx;
    jy_out  = jy;
    jz_out  = jz;
    return true;
}

struct FullRolloutState {
    const GravRolloutConfig *cfg = nullptr;
    MPI_Comm comm = MPI_COMM_WORLD;
    int n_loc = 0;
    int64_t n_glob = 0;

    int K_clump = 1;
    GravRolloutRegime clump_regime[kMaxClumps];
    int64_t clump_n_glob[kMaxClumps];
    double  clump_M[kMaxClumps];
    double  clump_r_scale[kMaxClumps];
    MultipoleBasisPOD  clump_basis[kMaxClumps];
    MultipoleWorkspace clump_ws[kMaxClumps];
    PotEvalWorkspace   clump_pot_ws[kMaxClumps];
    ExtPotClump        clump_ext_pot[kMaxClumps];
    std::vector<int> clump_id;
    std::vector<int> clump_members[kMaxClumps];
    DirectGatherPlan dir_plan;
    bool has_direct = false;

    /* Live particle state */
    std::vector<double> x, y, z;
    std::vector<double> vx, vy, vz;
    std::vector<double> mass, mass_pred, mass_new, soft, zeta;
    std::vector<double> ax_nongrav0, ay_nongrav0, az_nongrav0;
    std::vector<int>    ptype, timebin, super_flag, partner_loc;

    /* Live SINGLE_STAR_TIMESTEPPING binary companion state */
    bool has_comp_input = false;
    std::vector<double> comp_dx, comp_dy, comp_dz;
    std::vector<double> comp_dvx, comp_dvy, comp_dvz;
    std::vector<double> comp_mass;

    /* Anchors & live accelerations/jerks */
    std::vector<double> anc_x, anc_y, anc_z;
    std::vector<double> com_anc_x, com_anc_y, com_anc_z;
    std::vector<double> ax, ay, az;
    std::vector<double> jx, jy, jz;
    std::vector<double> com_ax, com_ay, com_az;

    /* Anchor tracking */
    double anchor_pos[3] = {0, 0, 0};

    /* Diagnostics */
    uint64_t r31_rejects    = 0;
    uint64_t sep_rejects    = 0;
    uint64_t excise_rejects = 0;
    uint64_t ood_rejects    = 0;
    uint64_t anc_work_rejects = 0;
    uint64_t ext_pot_fits_ok  = 0;
    uint64_t ext_pot_fits_rej = 0;
    double   ext_pot_res_ratio = 1.0;
    double   max_int_com_res = 0.0;
    double   last_U_total    = 0.0;
};

/* Fit conservative Phi_ext,c(r) to the complete S4 residual st.anc (after self + inter + analytic +
 * Head::Potential + Coriolis are already subtracted) using sparse banded Kokkos accumulation and
 * rank-0 SPD Cholesky + MPI_Bcast. Subtracts fitted a_ext(r_0) from st.anc (and st.com_anc). */
static bool fit_ext_pot_clumps_collective(FullRolloutState &st)
{
    const auto &cfg = *st.cfg;
    if(!cfg.enable_conservative_ext_pot || cfg.zero_anchor_pure_self) {return true;}

    int my_rank = 0;
    MPI_Comm_rank(st.comm, &my_rank);

    for(int c = 0; c < st.K_clump; c++) {
        ExtPotClump &ep = st.clump_ext_pot[c];
        ep = ExtPotClump{};
        const auto &mem = st.clump_members[c];
        const int n_sub = static_cast<int>(mem.size());

        /* Collective clump COM(t0), r_max0, a_rms2, and N_c */
        double s1_loc[6] = {0, 0, 0, 0, 0, 0}, s1_glb[6] = {0, 0, 0, 0, 0, 0};
        for(int i : mem) {
            const double mi = st.mass[i];
            const double a2 = st.anc_x[i] * st.anc_x[i] + st.anc_y[i] * st.anc_y[i] + st.anc_z[i] * st.anc_z[i];
            s1_loc[0] += mi;
            s1_loc[1] += mi * st.x[i];
            s1_loc[2] += mi * st.y[i];
            s1_loc[3] += mi * st.z[i];
            s1_loc[4] += a2;
            s1_loc[5] += 1.0;
        }
        MPI_Allreduce(s1_loc, s1_glb, 6, MPI_DOUBLE, MPI_SUM, st.comm);
        const double Nc = s1_glb[5];
        if(!(s1_glb[0] > 0.0) || !(Nc >= 16.0)) {continue;}
        const double a_rms2 = s1_glb[4] / Nc;
        if(!(a_rms2 > 0.0) || !std::isfinite(a_rms2)) {continue;}
        const double xc0[3] = {s1_glb[1] / s1_glb[0], s1_glb[2] / s1_glb[0], s1_glb[3] / s1_glb[0]};
        const double w_floor = 0.01 * a_rms2;

        if(st.clump_regime[c] == GRAV_REGIME_MULTIPOLE) {
            const MultipoleBasisPOD &bas = st.clump_basis[c];
            ep.x_ext[0] = xc0[0]; ep.x_ext[1] = xc0[1]; ep.x_ext[2] = xc0[2];
            ep.R_0      = bas.R_0;
            ep.R_max    = bas.R_31;
            ep.eps_reg  = bas.eps_med;
            build_clamped_knot_vector_n<kExtNShell>(bas.R_ext_knot, ep.T_ext, nullptr);

            int act_modes[kExtMaxModes];
            int n_act_m = 0;
            get_ext_active_modes(act_modes, n_act_m);
            /* Map (slot_m in [0..n_act_m-1], k in [0..kExtNShell-1]) -> col in [0..P_free-1],
             * fixing gauge on (slot_m==0, k==kExtNShell-1) -> -1 (c[0, 15] === 0). */
            const int P_free = n_act_m * kExtNShell - 1;
            const size_t n_up = (static_cast<size_t>(P_free) * static_cast<size_t>(P_free + 1)) / 2ULL;
            const size_t tot_red = n_up + static_cast<size_t>(P_free);

            int err_loc = 0, err_glb = 0;
            std::vector<double> gb_loc, gb_glb;
            try {
                gb_loc.assign(tot_red, 0.0);
                gb_glb.assign(tot_red, 0.0);
                if(n_sub > 0) {
                    Kokkos::View<double*, ExecSpace> d_pos("ml_dg_ep_pos", static_cast<size_t>(n_sub) * 3ULL);
                    Kokkos::View<double*, ExecSpace> d_anc("ml_dg_ep_anc", static_cast<size_t>(n_sub) * 3ULL);
                    Kokkos::View<double*, ExecSpace> d_T("ml_dg_ep_T", kExtNKnotVec);
                    Kokkos::View<int*,    ExecSpace> d_modes("ml_dg_ep_m", n_act_m);
                    Kokkos::View<double*, ExecSpace> d_gb("ml_dg_ep_gb", tot_red);
                    auto h_pos = Kokkos::create_mirror_view(d_pos);
                    auto h_anc = Kokkos::create_mirror_view(d_anc);
                    auto h_T   = Kokkos::create_mirror_view(d_T);
                    auto h_m   = Kokkos::create_mirror_view(d_modes);
                    for(int s = 0; s < n_sub; s++) {
                        const int i = mem[s];
                        h_pos(3 * s + 0) = periodic_wrap_delta(st.x[i] - xc0[0], cfg.BoxSize, cfg.periodic);
                        h_pos(3 * s + 1) = periodic_wrap_delta(st.y[i] - xc0[1], cfg.BoxSize, cfg.periodic);
                        h_pos(3 * s + 2) = periodic_wrap_delta(st.z[i] - xc0[2], cfg.BoxSize, cfg.periodic);
                        h_anc(3 * s + 0) = st.anc_x[i];
                        h_anc(3 * s + 1) = st.anc_y[i];
                        h_anc(3 * s + 2) = st.anc_z[i];
                    }
                    for(int k = 0; k < kExtNKnotVec; k++) {h_T(k) = ep.T_ext[k];}
                    for(int k = 0; k < n_act_m; k++) {h_m(k) = act_modes[k];}
                    Kokkos::deep_copy(d_pos, h_pos);
                    Kokkos::deep_copy(d_anc, h_anc);
                    Kokkos::deep_copy(d_T,   h_T);
                    Kokkos::deep_copy(d_modes, h_m);
                    Kokkos::deep_copy(d_gb, 0.0);

                    const double R_0_loc = ep.R_0;
                    const double eps_loc = ep.eps_reg;
                    const double *p_pos  = d_pos.data();
                    const double *p_anc  = d_anc.data();
                    const double *p_T    = d_T.data();
                    const int    *p_m    = d_modes.data();
                    double       *p_gb   = d_gb.data();

                    Kokkos::parallel_for("ml_dg_extpot_accum", Kokkos::RangePolicy<ExecSpace>(0, n_sub),
                        KOKKOS_LAMBDA(const int s) {
                            const double rx = p_pos[3 * s + 0];
                            const double ry = p_pos[3 * s + 1];
                            const double rz = p_pos[3 * s + 2];
                            const double ax = p_anc[3 * s + 0];
                            const double ay = p_anc[3 * s + 1];
                            const double az = p_anc[3 * s + 2];
                            const double r  = sqrt(rx * rx + ry * ry + rz * rz);
                            int idx[4], n_act = 0;
                            double phi[4], d1[4], d2[4];
                            if(!eval_folded_c2_cubic_bspline_n_dev<kExtNShell>(r, p_T, idx, phi, d1, d2, n_act)) {return;}
                            double Rlm[kNModesL4], dRlm[kNModesL4][3], d2Rlm[kNModesL4][6];
                            eval_orthonormal_solid_harmonics(rx, ry, rz, 2, false, Rlm, dRlm, d2Rlm);
                            const double wi = 1.0 / (ax * ax + ay * ay + az * az + w_floor);
                            const bool   above  = (r > R_0_loc);
                            const double inv_r  = above ? (1.0 / r) : 0.0;
                            const double s_reg  = r * r + eps_loc * eps_loc;
                            const double inv_s  = 1.0 / s_reg;
                            const double inv_sr = 1.0 / sqrt(s_reg);
                            double w_l[3] = {1.0, inv_sr, inv_sr * inv_sr};

                            int    cols[36];
                            double jx[36], jy[36], jz[36];
                            int nnz = 0;
                            for(int sm = 0; sm < n_act_m; sm++) {
                                const int m = p_m[sm];
                                const int l = mode_degree_l(m);
                                const double wl  = w_l[l];
                                const double w1r = -static_cast<double>(l) * wl * inv_s;
                                const double Rm  = Rlm[m];
                                const double dRx = dRlm[m][0], dRy = dRlm[m][1], dRz = dRlm[m][2];
                                for(int a = 0; a < n_act; a++) {
                                    const int ka = idx[a];
                                    if(sm == 0 && ka == kExtNShell - 1) {continue;} /* gauge c[0,15]=0 */
                                    const int raw = sm * kExtNShell + ka;
                                    const int col = (raw > (kExtNShell - 1)) ? (raw - 1) : raw;
                                    const double gk  = phi[a] * wl;
                                    const double p1r = above ? (d1[a] * inv_r) : 0.0;
                                    const double c_rad = (p1r * wl + phi[a] * w1r) * Rm;
                                    cols[nnz] = col;
                                    jx[nnz]   = c_rad * rx + gk * dRx;
                                    jy[nnz]   = c_rad * ry + gk * dRy;
                                    jz[nnz]   = c_rad * rz + gk * dRz;
                                    nnz++;
                                }
                            }
                            for(int p = 0; p < nnz; p++) {
                                const int cp = cols[p];
                                const double rhs_p = wi * (jx[p] * ax + jy[p] * ay + jz[p] * az);
                                Kokkos::atomic_add(&p_gb[n_up + static_cast<size_t>(cp)], rhs_p);
                                for(int q = p; q < nnz; q++) {
                                    const int cq = cols[q];
                                    const int r0 = (cp <= cq) ? cp : cq;
                                    const int c0 = (cp <= cq) ? cq : cp;
                                    const size_t uoff = static_cast<size_t>(r0) * static_cast<size_t>(P_free)
                                                      - (static_cast<size_t>(r0) * static_cast<size_t>(r0 - 1)) / 2ULL
                                                      + static_cast<size_t>(c0 - r0);
                                    const double gpq = wi * (jx[p] * jx[q] + jy[p] * jy[q] + jz[p] * jz[q]);
                                    Kokkos::atomic_add(&p_gb[uoff], gpq);
                                }
                            }
                        });
                    ExecSpace().fence("ml_dg_extpot_accum");
                    auto h_gb = Kokkos::create_mirror_view(d_gb);
                    Kokkos::deep_copy(h_gb, d_gb);
                    for(size_t k = 0; k < tot_red; k++) {gb_loc[k] = h_gb(k);}
                }
            } catch(...) {
                err_loc = 1;
            }
            MPI_Allreduce(&err_loc, &err_glb, 1, MPI_INT, MPI_MAX, st.comm);
            if(err_glb != 0) {return false;}
            MPI_Allreduce(gb_loc.data(), gb_glb.data(), static_cast<int>(tot_red), MPI_DOUBLE, MPI_SUM, st.comm);

            /* Rank-0 SPD Cholesky with scale-free second-difference radial smoothness + tiny ridge */
            int solve_ok = 0;
            std::vector<double> c_full(static_cast<size_t>(kExtMaxP), 0.0);
            if(my_rank == 0) {
                auto uoff = [P_free](int r0, int c0) -> size_t {
                    if(r0 > c0) {std::swap(r0, c0);}
                    return static_cast<size_t>(r0) * static_cast<size_t>(P_free)
                         - (static_cast<size_t>(r0) * static_cast<size_t>(r0 - 1)) / 2ULL
                         + static_cast<size_t>(c0 - r0);
                };
                double trG = 0.0;
                for(int p = 0; p < P_free; p++) {trG += gb_glb[uoff(p, p)];}
                if(trG > 0.0 && std::isfinite(trG)) {
                    const double scale_g = trG / static_cast<double>(P_free);
                    const double lam0 = 1.0e-8 * scale_g;
                    const double lam2 = 1.0e-4 * scale_g;
                    std::vector<double> A_up(gb_glb.begin(), gb_glb.begin() + static_cast<std::ptrdiff_t>(n_up));
                    std::vector<double> b_vec(gb_glb.begin() + static_cast<std::ptrdiff_t>(n_up), gb_glb.end());
                    for(int p = 0; p < P_free; p++) {A_up[uoff(p, p)] += lam0;}
                    /* Second-difference penalty sum_k (c_{m,k} - 2 c_{m,k+1} + c_{m,k+2})^2 per active mode */
                    auto col_of = [](int sm, int k) -> int {
                        if(sm == 0 && k == kExtNShell - 1) {return -1;}
                        const int raw = sm * kExtNShell + k;
                        return (raw > (kExtNShell - 1)) ? (raw - 1) : raw;
                    };
                    for(int sm = 0; sm < n_act_m; sm++) {
                        for(int k = 0; k <= kExtNShell - 3; k++) {
                            const int cc[3] = {col_of(sm, k), col_of(sm, k + 1), col_of(sm, k + 2)};
                            const double wt[3] = {1.0, -2.0, 1.0};
                            for(int a = 0; a < 3; a++) {
                                if(cc[a] < 0) {continue;}
                                for(int b = a; b < 3; b++) {
                                    if(cc[b] < 0) {continue;}
                                    A_up[uoff(cc[a], cc[b])] += lam2 * wt[a] * wt[b];
                                }
                            }
                        }
                    }
                    std::vector<double> sol;
                    if(solve_spd_cholesky(P_free, A_up, b_vec, sol)) {
                        solve_ok = 1;
                        for(int sm = 0; sm < n_act_m; sm++) {
                            const int m = act_modes[sm];
                            for(int k = 0; k < kExtNShell; k++) {
                                const int col = col_of(sm, k);
                                c_full[static_cast<size_t>(m * kExtNShell + k)] = (col >= 0) ? sol[static_cast<size_t>(col)] : 0.0;
                            }
                        }
                    }
                }
            }
            MPI_Bcast(&solve_ok, 1, MPI_INT, 0, st.comm);
            if(solve_ok) {
                MPI_Bcast(c_full.data(), kExtMaxP, MPI_DOUBLE, 0, st.comm);
                for(int k = 0; k < kExtMaxP; k++) {ep.c_bspl[k] = c_full[static_cast<size_t>(k)];}
                ep.kind = EXT_POT_BSPLINE;
            }
        } else {
            /* Direct tiny-N clump (16 <= N_c <= 512): nondimensionalized L_ref-scaled 9-param quadratic tidal fit */
            double rm_loc[2] = {0.0, 0.0}, rm_glb[2] = {0.0, 0.0};
            for(int i : mem) {
                const double rx = periodic_wrap_delta(st.x[i] - xc0[0], cfg.BoxSize, cfg.periodic);
                const double ry = periodic_wrap_delta(st.y[i] - xc0[1], cfg.BoxSize, cfg.periodic);
                const double rz = periodic_wrap_delta(st.z[i] - xc0[2], cfg.BoxSize, cfg.periodic);
                const double r  = std::sqrt(rx * rx + ry * ry + rz * rz);
                if(r > rm_loc[0]) {rm_loc[0] = r;}
                if(st.soft[i] > rm_loc[1]) {rm_loc[1] = st.soft[i];}
            }
            MPI_Allreduce(rm_loc, rm_glb, 2, MPI_DOUBLE, MPI_MAX, st.comm);
            const double L_ref = std::max(rm_glb[0], std::max(rm_glb[1], 1.0e-30));
            if(!(rm_glb[0] > 0.0) || !std::isfinite(L_ref)) {continue;}
            const double inv_L = 1.0 / L_ref;

            /* 9 nondimensional params: [g0x, g0y, g0z, Txx, Txy, Txz, Tyy, Tyz, Tzz] */
            constexpr int P9 = 9;
            constexpr int kUp9 = (P9 * (P9 + 1)) / 2; /* 45 */
            double gb9_loc[kUp9 + P9] = {0.0}, gb9_glb[kUp9 + P9] = {0.0};
            auto uoff9 = [](int r0, int c0) -> int {
                if(r0 > c0) {std::swap(r0, c0);}
                return r0 * P9 - (r0 * (r0 - 1)) / 2 + (c0 - r0);
            };
            for(int i : mem) {
                const double tx = periodic_wrap_delta(st.x[i] - xc0[0], cfg.BoxSize, cfg.periodic) * inv_L;
                const double ty = periodic_wrap_delta(st.y[i] - xc0[1], cfg.BoxSize, cfg.periodic) * inv_L;
                const double tz = periodic_wrap_delta(st.z[i] - xc0[2], cfg.BoxSize, cfg.periodic) * inv_L;
                const double ax = st.anc_x[i], ay = st.anc_y[i], az = st.anc_z[i];
                const double wi = 1.0 / (ax * ax + ay * ay + az * az + w_floor);
                const double Jx[P9] = {1.0, 0.0, 0.0, tx,  ty,  tz,  0.0, 0.0, 0.0};
                const double Jy[P9] = {0.0, 1.0, 0.0, 0.0, tx,  0.0, ty,  tz,  0.0};
                const double Jz[P9] = {0.0, 0.0, 1.0, 0.0, 0.0, tx,  0.0, ty,  tz };
                for(int p = 0; p < P9; p++) {
                    gb9_loc[kUp9 + p] += wi * (Jx[p] * ax + Jy[p] * ay + Jz[p] * az);
                    for(int q = p; q < P9; q++) {
                        gb9_loc[uoff9(p, q)] += wi * (Jx[p] * Jx[q] + Jy[p] * Jy[q] + Jz[p] * Jz[q]);
                    }
                }
            }
            MPI_Allreduce(gb9_loc, gb9_glb, kUp9 + P9, MPI_DOUBLE, MPI_SUM, st.comm);

            int solve_ok = 0;
            double p9_sol[P9] = {0.0};
            if(my_rank == 0) {
                double trG = 0.0;
                for(int p = 0; p < P9; p++) {trG += gb9_glb[uoff9(p, p)];}
                if(trG > 0.0 && std::isfinite(trG)) {
                    const double lam0 = 1.0e-6 * (trG / static_cast<double>(P9));
                    std::vector<double> A_up(gb9_glb, gb9_glb + kUp9);
                    std::vector<double> b_vec(gb9_glb + kUp9, gb9_glb + kUp9 + P9);
                    for(int p = 0; p < P9; p++) {A_up[uoff9(p, p)] += lam0;}
                    std::vector<double> sol;
                    if(solve_spd_cholesky(P9, A_up, b_vec, sol)) {
                        solve_ok = 1;
                        for(int p = 0; p < P9; p++) {p9_sol[p] = sol[static_cast<size_t>(p)];}
                    }
                }
            }
            MPI_Bcast(&solve_ok, 1, MPI_INT, 0, st.comm);
            if(solve_ok) {
                MPI_Bcast(p9_sol, P9, MPI_DOUBLE, 0, st.comm);
                ep.kind     = EXT_POT_QUADRATIC;
                ep.x_ext[0] = xc0[0]; ep.x_ext[1] = xc0[1]; ep.x_ext[2] = xc0[2];
                ep.R_max    = 2.0 * rm_glb[0];
                ep.L_ref    = L_ref;
                ep.g0[0]    = p9_sol[0]; ep.g0[1] = p9_sol[1]; ep.g0[2] = p9_sol[2];
                for(int k = 0; k < 6; k++) {ep.T_tid[k] = p9_sol[3 + k] * inv_L;}
            }
        }

        /* Collective zero-regression acceptance gate (rank-0 decides & broadcasts) */
        if(ep.kind != EXT_POT_NONE) {
            double res_loc[3] = {0.0, 0.0, 0.0}, res_glb[3] = {0.0, 0.0, 0.0};
            for(int i : mem) {
                double phi = 0, ex = 0, ey = 0, ez = 0, jx = 0, jy = 0, jz = 0;
                const bool ok = eval_ext_pot_point_dev(ep, st.x[i], st.y[i], st.z[i], 0, 0, 0,
                                                       cfg.BoxSize, cfg.periodic, false,
                                                       phi, ex, ey, ez, jx, jy, jz);
                if(!ok || !std::isfinite(ex) || !std::isfinite(ey) || !std::isfinite(ez)) {
                    res_loc[2] += 1.0;
                    continue;
                }
                const double a2 = st.anc_x[i] * st.anc_x[i] + st.anc_y[i] * st.anc_y[i] + st.anc_z[i] * st.anc_z[i];
                const double wi = 1.0 / (a2 + w_floor);
                const double dx = st.anc_x[i] - ex, dy = st.anc_y[i] - ey, dz = st.anc_z[i] - ez;
                res_loc[0] += wi * a2;
                res_loc[1] += wi * (dx * dx + dy * dy + dz * dz);
            }
            MPI_Allreduce(res_loc, res_glb, 3, MPI_DOUBLE, MPI_SUM, st.comm);
            int accept = 0;
            double ratio = 1.0;
            if(my_rank == 0) {
                if(res_glb[2] < 0.5 && res_glb[0] > 0.0 && std::isfinite(res_glb[1]) &&
                   res_glb[1] < 0.75 * res_glb[0]) {
                    accept = 1;
                    ratio = res_glb[1] / res_glb[0];
                }
            }
            MPI_Bcast(&accept, 1, MPI_INT, 0, st.comm);
            MPI_Bcast(&ratio,  1, MPI_DOUBLE, 0, st.comm);
            if(accept) {
                st.ext_pot_fits_ok++;
                if(ratio < st.ext_pot_res_ratio) {st.ext_pot_res_ratio = ratio;}
                for(int i : mem) {
                    double phi = 0, ex = 0, ey = 0, ez = 0, jx = 0, jy = 0, jz = 0;
                    (void)eval_ext_pot_point_dev(ep, st.x[i], st.y[i], st.z[i], 0, 0, 0,
                                                 cfg.BoxSize, cfg.periodic, false,
                                                 phi, ex, ey, ez, jx, jy, jz);
                    st.anc_x[i] -= ex;
                    st.anc_y[i] -= ey;
                    st.anc_z[i] -= ez;
                    st.com_anc_x[i] -= ex;
                    st.com_anc_y[i] -= ey;
                    st.com_anc_z[i] -= ez;
                }
            } else {
                ep = ExtPotClump{};
                st.ext_pot_fits_rej++;
            }
        }
    }
    return true;
}

static bool add_ext_pot_subset(FullRolloutState &st, const std::vector<int> &subset_idx,
                               bool use_all_particles, bool compute_jerk,
                               std::vector<double> &ax_out, std::vector<double> &ay_out, std::vector<double> &az_out,
                               std::vector<double> *jx_out, std::vector<double> *jy_out, std::vector<double> *jz_out,
                               std::vector<double> *com_ax_out, std::vector<double> *com_ay_out, std::vector<double> *com_az_out,
                               double &U_ext_out)
{
    U_ext_out = 0.0;
    bool any_active = false;
    for(int c = 0; c < st.K_clump; c++) {
        if(st.clump_ext_pot[c].kind != EXT_POT_NONE) {any_active = true; break;}
    }
    if(!any_active) {return true;}

    const auto &cfg = *st.cfg;
    const int n_iter = use_all_particles ? st.n_loc : static_cast<int>(subset_idx.size());
    int r_err_loc = 0, r_err_glb = 0;
    double u_loc = 0.0, u_glb = 0.0;
    for(int k = 0; k < n_iter; k++) {
        const int i = use_all_particles ? k : subset_idx[k];
        const int c = st.clump_id[i];
        const ExtPotClump &ep = st.clump_ext_pot[c];
        if(ep.kind == EXT_POT_NONE) {continue;}
        double phi = 0, ex = 0, ey = 0, ez = 0, jx = 0, jy = 0, jz = 0;
        if(!eval_ext_pot_point_dev(ep, st.x[i], st.y[i], st.z[i],
                                   compute_jerk ? st.vx[i] : 0.0,
                                   compute_jerk ? st.vy[i] : 0.0,
                                   compute_jerk ? st.vz[i] : 0.0,
                                   cfg.BoxSize, cfg.periodic, compute_jerk,
                                   phi, ex, ey, ez, jx, jy, jz)) {
            r_err_loc = 1;
            break;
        }
        ax_out[i] += ex;
        ay_out[i] += ey;
        az_out[i] += ez;
        if(compute_jerk && jx_out && jy_out && jz_out) {
            (*jx_out)[i] += jx;
            (*jy_out)[i] += jy;
            (*jz_out)[i] += jz;
        }
        if(com_ax_out && com_ay_out && com_az_out) {
            (*com_ax_out)[i] += ex;
            (*com_ay_out)[i] += ey;
            (*com_az_out)[i] += ez;
        }
        u_loc += st.mass[i] * phi;
    }
    MPI_Allreduce(&r_err_loc, &r_err_glb, 1, MPI_INT, MPI_LOR, st.comm);
    if(r_err_glb != 0) {
        st.r31_rejects++;
        return false;
    }
    MPI_Allreduce(&u_loc, &u_glb, 1, MPI_DOUBLE, MPI_SUM, st.comm);
    U_ext_out = u_glb;
    return true;
}

/* Evaluate full non-Coriolis gravitational acceleration:
 *   a_all = a_self (Direct + Multipole) + a_inter + a_analytic + a_pot_NN + (add_anchor ? Delta_a_anchor : 0)
 * Strict collective dependency order:
 *   (a) Unconditional [M_c, sum(m*x), (sum(m*v)), err] SUM -> live x_COM,c (and v_COM,c)
 *   (b) Central moments [I_c[6], (Idot_c[6]), err] SUM + [r_max,c, err] MAX -> verify sep & R_31
 *   (c) Per-clump interior forces (Direct fused Allgatherv + Multipole + Head::Potential) + Inter-clump + Analytic */
static bool eval_full_system_gravity(FullRolloutState &st, double t_phys,
                                     bool add_anchor, bool compute_jerk, double dt_sub_phys,
                                     std::vector<double> &ax_out,
                                     std::vector<double> &ay_out,
                                     std::vector<double> &az_out,
                                     std::vector<double> *jx_out,
                                     std::vector<double> *jy_out,
                                     std::vector<double> *jz_out,
                                     std::vector<double> *com_ax_out = nullptr,
                                     std::vector<double> *com_ay_out = nullptr,
                                     std::vector<double> *com_az_out = nullptr)
{
    const auto &cfg = *st.cfg;
    const int n = st.n_loc;
    const int K = st.K_clump;

    int alloc_err_loc = 0, alloc_err_glb = 0;
    try {
        ax_out.assign(static_cast<size_t>(n), 0.0);
        ay_out.assign(static_cast<size_t>(n), 0.0);
        az_out.assign(static_cast<size_t>(n), 0.0);
        if(compute_jerk && jx_out && jy_out && jz_out) {
            jx_out->assign(static_cast<size_t>(n), 0.0);
            jy_out->assign(static_cast<size_t>(n), 0.0);
            jz_out->assign(static_cast<size_t>(n), 0.0);
        }
        if(com_ax_out && com_ay_out && com_az_out) {
            com_ax_out->assign(static_cast<size_t>(n), 0.0);
            com_ay_out->assign(static_cast<size_t>(n), 0.0);
            com_az_out->assign(static_cast<size_t>(n), 0.0);
        }
    } catch(...) {
        alloc_err_loc = 1;
    }
    MPI_Allreduce(&alloc_err_loc, &alloc_err_glb, 1, MPI_INT, MPI_MAX, st.comm);
    if(alloc_err_glb != 0) {return false;}

    /* Update live anchor position if anchor particle is inside cohort */
    double anchor_loc[4] = {0.0, 0.0, 0.0, 0.0};
    double anchor_glb[4] = {0.0, 0.0, 0.0, 0.0};
    if(cfg.anchor_cohort_idx >= 0 && cfg.anchor_cohort_idx < n) {
        anchor_loc[0] = st.x[cfg.anchor_cohort_idx];
        anchor_loc[1] = st.y[cfg.anchor_cohort_idx];
        anchor_loc[2] = st.z[cfg.anchor_cohort_idx];
        anchor_loc[3] = 1.0;
    }
    if(cfg.analytic_grav_on) {
        MPI_Allreduce(anchor_loc, anchor_glb, 4, MPI_DOUBLE, MPI_SUM, st.comm);
        if(anchor_glb[3] > 0.5) {
            st.anchor_pos[0] = anchor_glb[0] / anchor_glb[3];
            st.anchor_pos[1] = anchor_glb[1] / anchor_glb[3];
            st.anchor_pos[2] = anchor_glb[2] / anchor_glb[3];
        } else {
            const double dt_el = t_phys - cfg.t_phys_start;
            for(int k = 0; k < 3; k++) {st.anchor_pos[k] = cfg.anchor_pos0[k] + dt_el * cfg.anchor_vel0[k];}
        }
    }

    double U_tot = 0.0;

    if(cfg.selfgravity_on) {
        /* (a) Live global COM (unconditional, ALL K >= 1; fixed stack arrays -> zero heap throw!) */
        const int stride_a = compute_jerk ? 7 : 4;
        double a_loc[7 * kMaxClumps + 1] = {0};
        double a_glb[7 * kMaxClumps + 1] = {0};
        for(int i = 0; i < n; i++) {
            if(!std::isfinite(st.x[i]) || !std::isfinite(st.y[i]) || !std::isfinite(st.z[i])) {
                a_loc[stride_a * K] = 1.0;
                break;
            }
            const int c = st.clump_id[i];
            const double mi = st.mass[i];
            a_loc[stride_a * c + 0] += mi;
            a_loc[stride_a * c + 1] += mi * st.x[i];
            a_loc[stride_a * c + 2] += mi * st.y[i];
            a_loc[stride_a * c + 3] += mi * st.z[i];
            if(compute_jerk) {
                a_loc[stride_a * c + 4] += mi * st.vx[i];
                a_loc[stride_a * c + 5] += mi * st.vy[i];
                a_loc[stride_a * c + 6] += mi * st.vz[i];
            }
        }
        MPI_Allreduce(a_loc, a_glb, stride_a * K + 1, MPI_DOUBLE, MPI_SUM, st.comm);
        if(a_glb[stride_a * K] > 0.5) {return false;}

        double M_live[kMaxClumps] = {0};
        double x_com[kMaxClumps][3] = {{0}};
        double v_com[kMaxClumps][3] = {{0}};
        for(int c = 0; c < K; c++) {
            M_live[c] = a_glb[stride_a * c + 0];
            if(!(M_live[c] > 0.0)) {return false;}
            x_com[c][0] = a_glb[stride_a * c + 1] / M_live[c];
            x_com[c][1] = a_glb[stride_a * c + 2] / M_live[c];
            x_com[c][2] = a_glb[stride_a * c + 3] / M_live[c];
            if(compute_jerk) {
                v_com[c][0] = a_glb[stride_a * c + 4] / M_live[c];
                v_com[c][1] = a_glb[stride_a * c + 5] / M_live[c];
                v_com[c][2] = a_glb[stride_a * c + 6] / M_live[c];
            }
        }

        /* (b) Live central moments I_c[6] (and Idot_c[6] if Hermite) + live r_max,c(m) MAX */
        const int stride_b = compute_jerk ? 12 : 6;
        double b_sum_loc[12 * kMaxClumps + 1] = {0};
        double b_sum_glb[12 * kMaxClumps + 1] = {0};
        double b_max_loc[kMaxClumps + 1]      = {0};
        double b_max_glb[kMaxClumps + 1]      = {0};

        for(int i = 0; i < n; i++) {
            const int c = st.clump_id[i];
            const double rx = periodic_wrap_delta(st.x[i] - x_com[c][0], cfg.BoxSize, cfg.periodic);
            const double ry = periodic_wrap_delta(st.y[i] - x_com[c][1], cfg.BoxSize, cfg.periodic);
            const double rz = periodic_wrap_delta(st.z[i] - x_com[c][2], cfg.BoxSize, cfg.periodic);
            const double r  = std::sqrt(rx * rx + ry * ry + rz * rz);
            if(r > b_max_loc[c]) {b_max_loc[c] = r;}
            const double mi = st.mass[i];
            b_sum_loc[stride_b * c + 0] += mi * rx * rx;
            b_sum_loc[stride_b * c + 1] += mi * rx * ry;
            b_sum_loc[stride_b * c + 2] += mi * rx * rz;
            b_sum_loc[stride_b * c + 3] += mi * ry * ry;
            b_sum_loc[stride_b * c + 4] += mi * ry * rz;
            b_sum_loc[stride_b * c + 5] += mi * rz * rz;
            if(compute_jerk) {
                const double vrx = st.vx[i] - v_com[c][0];
                const double vry = st.vy[i] - v_com[c][1];
                const double vrz = st.vz[i] - v_com[c][2];
                b_sum_loc[stride_b * c + 6]  += mi * (2.0 * rx * vrx);
                b_sum_loc[stride_b * c + 7]  += mi * (rx * vry + ry * vrx);
                b_sum_loc[stride_b * c + 8]  += mi * (rx * vrz + rz * vrx);
                b_sum_loc[stride_b * c + 9]  += mi * (2.0 * ry * vry);
                b_sum_loc[stride_b * c + 10] += mi * (ry * vrz + rz * vry);
                b_sum_loc[stride_b * c + 11] += mi * (2.0 * rz * vrz);
            }
        }
        MPI_Allreduce(b_sum_loc, b_sum_glb, stride_b * K + 1, MPI_DOUBLE, MPI_SUM, st.comm);
        MPI_Allreduce(b_max_loc, b_max_glb, K + 1, MPI_DOUBLE, MPI_MAX, st.comm);
        if(b_sum_glb[stride_b * K] > 0.5 || b_max_glb[K] > 0.5) {return false;}

        /* Live R_31 bound & inter-clump well-separatedness guard BEFORE any force eval */
        for(int c = 0; c < K; c++) {
            if(st.clump_regime[c] == GRAV_REGIME_MULTIPOLE && b_max_glb[c] > st.clump_basis[c].R_31) {
                st.r31_rejects++;
                return false;
            }
            if(cfg.periodic && cfg.BoxSize > 0.0) {
                const double box_lim = (st.clump_regime[c] == GRAV_REGIME_DIRECT)
                                       ? (0.45 * cfg.BoxSize) : (0.25 * cfg.BoxSize);
                if(b_max_glb[c] > box_lim) {
                    st.sep_rejects++;
                    return false;
                }
            }
            /* Update scale-free clump radius scale for FD steps */
            if(st.clump_regime[c] == GRAV_REGIME_MULTIPOLE && st.clump_basis[c].r_half_0 > 0.0) {
                st.clump_r_scale[c] = st.clump_basis[c].r_half_0;
            } else {
                const double trI = b_sum_glb[stride_b * c + 0] + b_sum_glb[stride_b * c + 3] + b_sum_glb[stride_b * c + 5];
                const double r_rms = (M_live[c] > 0.0 && trI > 0.0) ? std::sqrt(trI / M_live[c]) : b_max_glb[c];
                st.clump_r_scale[c] = (r_rms > 0.0) ? r_rms : b_max_glb[c];
            }
        }
        for(int c = 0; c < K; c++) {
            for(int cp = c + 1; cp < K; cp++) {
                const double dx = periodic_wrap_delta(x_com[cp][0] - x_com[c][0], cfg.BoxSize, cfg.periodic);
                const double dy = periodic_wrap_delta(x_com[cp][1] - x_com[c][1], cfg.BoxSize, cfg.periodic);
                const double dz = periodic_wrap_delta(x_com[cp][2] - x_com[c][2], cfg.BoxSize, cfg.periodic);
                const double d_cc = std::sqrt(dx * dx + dy * dy + dz * dz);
                if(d_cc < 2.0 * (b_max_glb[c] + b_max_glb[cp])) {
                    st.sep_rejects++;
                    return false;
                }
            }
        }

        double I_live[kMaxClumps][6]    = {{0}};
        double Idot_live[kMaxClumps][6] = {{0}};
        for(int c = 0; c < K; c++) {
            for(int h = 0; h < 6; h++) {I_live[c][h] = b_sum_glb[stride_b * c + h];}
            if(compute_jerk) {
                for(int h = 0; h < 6; h++) {Idot_live[c][h] = b_sum_glb[stride_b * c + 6 + h];}
            }
        }

        /* (c) Per-clump interior forces: Fused Direct + per-clump Multipole + Head::Potential */
        if(st.has_direct) {
            double u_dir = 0.0, res_dir = 0.0;
            const std::vector<int> *excl_ptr = cfg.single_star_binary ? &st.partner_loc : nullptr;
            if(!eval_direct_clumps_fused(cfg, st.dir_plan, st.x, st.y, st.z, st.vx, st.vy, st.vz,
                                         st.mass, st.soft, st.zeta, st.ptype, st.clump_id,
                                         compute_jerk, ax_out, ay_out, az_out, jx_out, jy_out, jz_out,
                                         u_dir, res_dir, st.comm,
                                         excl_ptr, com_ax_out, com_ay_out, com_az_out,
                                         cfg.single_star_binary ? &st.super_flag : nullptr,
                                         (cfg.single_star_binary && st.has_comp_input) ? &st.comp_dx : nullptr,
                                         (cfg.single_star_binary && st.has_comp_input) ? &st.comp_dy : nullptr,
                                         (cfg.single_star_binary && st.has_comp_input) ? &st.comp_dz : nullptr,
                                         (cfg.single_star_binary && st.has_comp_input) ? &st.comp_mass : nullptr)) {
                return false;
            }
            U_tot += u_dir;
            st.max_int_com_res = std::max(st.max_int_com_res, res_dir);
        }

        for(int c = 0; c < K; c++) {
            if(st.clump_regime[c] != GRAV_REGIME_MULTIPOLE) {continue;}
            double u_m = 0.0, res_m = 0.0;
            if(!eval_multipole_subset_forces(cfg, st.clump_basis[c], st.clump_ws[c],
                                             st.x, st.y, st.z, st.vx, st.vy, st.vz, st.mass,
                                             st.clump_members[c], x_com[c], v_com[c], M_live[c],
                                             compute_jerk, ax_out, ay_out, az_out, jx_out, jy_out, jz_out,
                                             u_m, res_m, st.r31_rejects, st.comm)) {
                return false;
            }
            U_tot += u_m;
            st.max_int_com_res = std::max(st.max_int_com_res, res_m);

            /* Optional Head::Potential residual model lease on multipole clumps */
            if(cfg.pot_lease && cfg.pot_lease->valid) {
                double u_pot = 0.0;
                if(!eval_head_potential_clump(cfg, st.clump_basis[c], st.clump_pot_ws[c],
                                              st.x, st.y, st.z, st.vx, st.vy, st.vz, st.mass,
                                              st.clump_members[c], x_com[c], v_com[c], M_live[c],
                                              compute_jerk, ax_out, ay_out, az_out, jx_out, jy_out, jz_out,
                                              u_pot, st.ood_rejects, st.comm)) {
                    return false;
                }
                U_tot += u_pot;
            }

            /* Propagate smooth multipole (+ Head::Potential) background acceleration to COM_GravAccel */
            if(com_ax_out && com_ay_out && com_az_out) {
                for(int i : st.clump_members[c]) {
                    (*com_ax_out)[i] += ax_out[i];
                    (*com_ay_out)[i] += ay_out[i];
                    (*com_az_out)[i] += az_out[i];
                }
            }
        }

        /* Inter-clump COM + full central second-moment tidal forces & jerk */
        if(K > 1) {
            double u_inter = 0.0;
            add_interclump_forces_and_jerk(cfg, K, M_live, x_com, v_com, I_live, Idot_live,
                                           st.x, st.y, st.z, st.vx, st.vy, st.vz, st.clump_id,
                                           compute_jerk, dt_sub_phys,
                                           ax_out, ay_out, az_out, jx_out, jy_out, jz_out,
                                           u_inter);
            U_tot += u_inter;
            /* Also add inter-clump accelerations into binary COM external accel if requested */
            if(com_ax_out && com_ay_out && com_az_out) {
                int dum_err_loc = 0, dum_err_glb = 0;
                std::vector<double> dum_x, dum_y, dum_z;
                try {
                    dum_x.assign(static_cast<size_t>(n), 0.0);
                    dum_y.assign(static_cast<size_t>(n), 0.0);
                    dum_z.assign(static_cast<size_t>(n), 0.0);
                } catch(...) {
                    dum_err_loc = 1;
                }
                MPI_Allreduce(&dum_err_loc, &dum_err_glb, 1, MPI_INT, MPI_MAX, st.comm);
                if(dum_err_glb != 0) {return false;}
                double dum_u = 0.0;
                add_interclump_forces_and_jerk(cfg, K, M_live, x_com, v_com, I_live, Idot_live,
                                               st.x, st.y, st.z, st.vx, st.vy, st.vz, st.clump_id,
                                               false, dt_sub_phys, dum_x, dum_y, dum_z, nullptr, nullptr, nullptr, dum_u);
                for(int i = 0; i < n; i++) {
                    (*com_ax_out)[i] += dum_x[i];
                    (*com_ay_out)[i] += dum_y[i];
                    (*com_az_out)[i] += dum_z[i];
                }
            }
        }
    } /* if(cfg.selfgravity_on) */

    /* Analytic gravity (tidal/vertical/external; Coriolis composed separately under BOX_SHEARING) */
    int excise_loc = 0, excise_glb = 0;
    if(cfg.analytic_grav_on && cfg.hooks.eval_analytic_point) {
        for(int i = 0; i < n; i++) {
            const double p[3] = {st.x[i], st.y[i], st.z[i]};
            const double v[3] = {st.vx[i], st.vy[i], st.vz[i]};
            double a_an[3] = {0.0, 0.0, 0.0};
            bool hit = false;
            cfg.hooks.eval_analytic_point(cfg.hooks.user_ctx, i, p, v, st.anchor_pos,
                                          st.ptype[i], st.mass[i], t_phys, a_an, &hit);
            if(hit || !std::isfinite(a_an[0]) || !std::isfinite(a_an[1]) || !std::isfinite(a_an[2])) {
                excise_loc = 1;
                break;
            }
            ax_out[i] += a_an[0];
            ay_out[i] += a_an[1];
            az_out[i] += a_an[2];
            if(com_ax_out && com_ay_out && com_az_out) {
                (*com_ax_out)[i] += a_an[0];
                (*com_ay_out)[i] += a_an[1];
                (*com_az_out)[i] += a_an[2];
            }
            if(compute_jerk && jx_out && jy_out && jz_out) {
                /* Scale-free directional derivative of analytic gravity along v_i (0 identically if v_i == 0) */
                const double vm = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                if(vm > 0.0) {
                    const int cid = (i < static_cast<int>(st.clump_id.size())) ? st.clump_id[i] : 0;
                    const double r_clump = (cid >= 0 && cid < K) ? st.clump_r_scale[cid] : 0.0;
                    double r_scale = std::max(st.soft[i], r_clump);
                    if(!(r_scale > 0.0)) {
                        const double dx_a = periodic_wrap_delta(p[0] - st.anchor_pos[0], cfg.BoxSize, cfg.periodic);
                        const double dy_a = periodic_wrap_delta(p[1] - st.anchor_pos[1], cfg.BoxSize, cfg.periodic);
                        const double dz_a = periodic_wrap_delta(p[2] - st.anchor_pos[2], cfg.BoxSize, cfg.periodic);
                        r_scale = std::sqrt(dx_a * dx_a + dy_a * dy_a + dz_a * dz_a);
                    }
                    if(!(r_scale > 0.0) && dt_sub_phys > 0.0) {r_scale = vm * dt_sub_phys;}
                    if(r_scale > 0.0) {
                        const double eps = 1.0e-6 * r_scale / vm;
                        const double pp[3] = {p[0] + eps * v[0], p[1] + eps * v[1], p[2] + eps * v[2]};
                        const double pm[3] = {p[0] - eps * v[0], p[1] - eps * v[1], p[2] - eps * v[2]};
                        double ap[3] = {0, 0, 0}, am[3] = {0, 0, 0};
                        bool hp = false, hm = false;
                        cfg.hooks.eval_analytic_point(cfg.hooks.user_ctx, i, pp, v, st.anchor_pos,
                                                      st.ptype[i], st.mass[i], t_phys + eps, ap, &hp);
                        cfg.hooks.eval_analytic_point(cfg.hooks.user_ctx, i, pm, v, st.anchor_pos,
                                                      st.ptype[i], st.mass[i], t_phys - eps, am, &hm);
                        if(!hp && !hm) {
                            const double inv_2e = 0.5 / eps;
                            (*jx_out)[i] += (ap[0] - am[0]) * inv_2e;
                            (*jy_out)[i] += (ap[1] - am[1]) * inv_2e;
                            (*jz_out)[i] += (ap[2] - am[2]) * inv_2e;
                        }
                    }
                }
            }
        }
        MPI_Allreduce(&excise_loc, &excise_glb, 1, MPI_INT, MPI_LOR, st.comm);
        if(excise_glb != 0) {
            st.excise_rejects++;
            return false;
        }
    }

    /* Conservative spatially-varying external potential Phi_ext,c(r) (fitted at t0 in S4) */
    {
        double u_ext = 0.0;
        const std::vector<int> empty_sub;
        if(!add_ext_pot_subset(st, empty_sub, true, compute_jerk,
                               ax_out, ay_out, az_out, jx_out, jy_out, jz_out,
                               com_ax_out, com_ay_out, com_az_out, u_ext)) {
            return false;
        }
        U_tot += u_ext;
    }

    /* Add frozen t0 residual anchor Delta_a_anchor_res (outer kicks only!) */
    if(add_anchor && !cfg.zero_anchor_pure_self) {
        for(int i = 0; i < n; i++) {
            ax_out[i] += st.anc_x[i];
            ay_out[i] += st.anc_y[i];
            az_out[i] += st.anc_z[i];
            if(com_ax_out && com_ay_out && com_az_out) {
                (*com_ax_out)[i] += st.com_anc_x[i];
                (*com_ay_out)[i] += st.com_anc_y[i];
                (*com_az_out)[i] += st.com_anc_z[i];
            }
        }
    }

    st.last_U_total = U_tot;
    return true;
}

/* ============================================================================
 * 11. Operator-Consistent Gravitational BRIDGE Fast Solver (Direct or Multipole)
 * ============================================================================ */

struct BridgeFastSolver {
    bool               use_direct = true;
    int64_t            n_fast_glob = 0;
    std::vector<int>   fast_idx;
    std::vector<int>   fast_group; /* all 0 for fast subset */
    DirectGatherPlan   dir_plan;
    MultipoleBasisPOD  mult_basis;
    MultipoleWorkspace mult_ws;
    double             M_fast = 0.0;
};

static bool init_bridge_fast_solver(FullRolloutState &st,
                                    const std::vector<int> &fast_idx,
                                    int64_t n_fast_glob,
                                    double dt_win_phys,
                                    BridgeFastSolver &fs)
{
    const auto &cfg = *st.cfg;
    fs.n_fast_glob = n_fast_glob;
    fs.use_direct  = (n_fast_glob <= kDirectMaxN);

    int loc_err = 0, glb_err = 0;
    try {
        fs.fast_idx = fast_idx;
        if(cfg.selfgravity_on && fs.use_direct) {
            fs.fast_group.assign(static_cast<size_t>(st.n_loc), 0);
        }
    } catch(...) {
        loc_err = 1;
    }
    MPI_Allreduce(&loc_err, &glb_err, 1, MPI_INT, MPI_MAX, st.comm);
    if(glb_err != 0) {return false;}
    if(!cfg.selfgravity_on) {return true;}

    if(fs.use_direct) {
        return build_direct_gather_plan(fs.fast_idx, fs.dir_plan, st.comm);
    } else {
        double xc0[3] = {0, 0, 0}, ca = 1.0;
        if(!build_multipole_basis_collective(cfg, st.x, st.y, st.z, st.vx, st.vy, st.vz,
                                             st.mass, st.soft, fs.fast_idx, dt_win_phys,
                                             fs.mult_basis, xc0, fs.M_fast, ca, st.comm)) {
            return false;
        }
        return init_multipole_workspace_collective(fs.mult_basis, static_cast<int>(fs.fast_idx.size()),
                                                   false, fs.mult_ws, st.comm);
    }
}

/* Evaluate exact fast-only gravity a_i^FF = a_self,FF(x_F) + a_analytic(x_F) for i in fast_idx.
 * NEVER adds Delta_a_anchor, Head::Potential, or non-grav gas kicks (strictly outer kicks!). */
static bool eval_bridge_fast_gravity(FullRolloutState &st, BridgeFastSolver &fs,
                                     double t_phys,
                                     std::vector<double> &ax_f,
                                     std::vector<double> &ay_f,
                                     std::vector<double> &az_f)
{
    const auto &cfg = *st.cfg;
    int loc_err = 0, glb_err = 0;
    try {
        ax_f.assign(static_cast<size_t>(st.n_loc), 0.0);
        ay_f.assign(static_cast<size_t>(st.n_loc), 0.0);
        az_f.assign(static_cast<size_t>(st.n_loc), 0.0);
    } catch(...) {
        loc_err = 1;
    }
    MPI_Allreduce(&loc_err, &glb_err, 1, MPI_INT, MPI_MAX, st.comm);
    if(glb_err != 0) {return false;}

    if(cfg.selfgravity_on && fs.n_fast_glob > 0) {
        if(fs.use_direct) {
            double u_f = 0.0, res_f = 0.0;
            if(!eval_direct_clumps_fused(cfg, fs.dir_plan, st.x, st.y, st.z, st.vx, st.vy, st.vz,
                                         st.mass, st.soft, st.zeta, st.ptype, fs.fast_group,
                                         false, ax_f, ay_f, az_f, nullptr, nullptr, nullptr,
                                         u_f, res_f, st.comm)) {
                return false;
            }
        } else {
            /* Live F-COM */
            double fcom_loc[5] = {0, 0, 0, 0, 0}, fcom_glb[5] = {0, 0, 0, 0, 0};
            for(int i : fs.fast_idx) {
                const double mi = st.mass[i];
                fcom_loc[0] += mi;
                fcom_loc[1] += mi * st.x[i];
                fcom_loc[2] += mi * st.y[i];
                fcom_loc[3] += mi * st.z[i];
            }
            MPI_Allreduce(fcom_loc, fcom_glb, 5, MPI_DOUBLE, MPI_SUM, st.comm);
            if(!(fcom_glb[0] > 0.0)) {return false;}
            const double xc[3] = {fcom_glb[1] / fcom_glb[0], fcom_glb[2] / fcom_glb[0], fcom_glb[3] / fcom_glb[0]};
            const double vc[3] = {0.0, 0.0, 0.0};
            double u_f = 0.0, res_f = 0.0;
            if(!eval_multipole_subset_forces(cfg, fs.mult_basis, fs.mult_ws,
                                             st.x, st.y, st.z, st.vx, st.vy, st.vz, st.mass,
                                             fs.fast_idx, xc, vc, fcom_glb[0],
                                             false, ax_f, ay_f, az_f, nullptr, nullptr, nullptr,
                                             u_f, res_f, st.r31_rejects, st.comm)) {
                return false;
            }
        }
    }

    if(cfg.analytic_grav_on && cfg.hooks.eval_analytic_point) {
        int ex_loc = 0, ex_glb = 0;
        for(int i : fs.fast_idx) {
            const double p[3] = {st.x[i], st.y[i], st.z[i]};
            const double v[3] = {st.vx[i], st.vy[i], st.vz[i]};
            double a_an[3] = {0, 0, 0};
            bool hit = false;
            cfg.hooks.eval_analytic_point(cfg.hooks.user_ctx, i, p, v, st.anchor_pos,
                                          st.ptype[i], st.mass[i], t_phys, a_an, &hit);
            if(hit || !std::isfinite(a_an[0]) || !std::isfinite(a_an[1]) || !std::isfinite(a_an[2])) {
                ex_loc = 1;
                break;
            }
            ax_f[i] += a_an[0];
            ay_f[i] += a_an[1];
            az_f[i] += a_an[2];
        }
        MPI_Allreduce(&ex_loc, &ex_glb, 1, MPI_INT, MPI_LOR, st.comm);
        if(ex_glb != 0) {
            st.excise_rejects++;
            return false;
        }
    }

    /* Static one-body conservative external potential Phi_ext,c(r) belongs inside H_grav,fast
     * for fast particles (cancelled cleanly from slow outer kicks via a_all - a_FF). */
    {
        double u_ext_f = 0.0;
        if(!add_ext_pot_subset(st, fs.fast_idx, false, false,
                               ax_f, ay_f, az_f, nullptr, nullptr, nullptr,
                               nullptr, nullptr, nullptr, u_ext_f)) {
            return false;
        }
    }
    return true;
}

/* Recursive inner fast evolution for H_grav,fast = T_F + U_FF(x_F) + U_analytic(x_F)
 * over [ti_0, ti_1] (supports nesting up to depth cfg.bridge_max_depth). */
static bool advance_bridge_fast_recursive(FullRolloutState &st,
                                          BridgeFastSolver &parent_fs,
                                          int64_t ti_0, int64_t ti_1,
                                          int depth, int &max_depth_used)
{
    const auto &cfg = *st.cfg;
    if(depth > max_depth_used) {max_depth_used = depth;}
    const int64_t dti_span = ti_1 - ti_0;
    if(dti_span <= 0) {return true;}

    /* Find finest bin in this fast subset */
    int b_min_loc = cfg.max_timebins, b_min_glb = cfg.max_timebins;
    for(int i : parent_fs.fast_idx) {
        if(st.timebin[i] < b_min_loc) {b_min_loc = st.timebin[i];}
    }
    MPI_Allreduce(&b_min_loc, &b_min_glb, 1, MPI_INT, MPI_MIN, st.comm);
    const int64_t h_finest = (b_min_glb < cfg.max_timebins && b_min_glb >= 0) ? (1LL << b_min_glb) : dti_span;
    const int64_t n_sub    = std::max<int64_t>(1LL, dti_span / std::min(h_finest, dti_span));
    const int cap = std::max(1, cfg.bridge_outer_cap);

    /* Check if we should recurse one deeper BRIDGE level */
    if(n_sub > cap && depth < cfg.bridge_max_depth) {
        const int64_t h_mid = std::max<int64_t>(h_finest, dti_span / cap);
        const int64_t M_mid = dti_span / h_mid;
        std::vector<int> sub_fast, sub_slow;
        int br_err_loc = 0, br_err_glb = 0;
        try {
            for(int i : parent_fs.fast_idx) {
                const int64_t dti_i = (st.timebin[i] >= 0 && st.timebin[i] < 62) ? (1LL << st.timebin[i]) : dti_span;
                if(dti_i < h_mid) {sub_fast.push_back(i);}
                else              {sub_slow.push_back(i);}
            }
        } catch(...) {
            br_err_loc = 1;
        }
        MPI_Allreduce(&br_err_loc, &br_err_glb, 1, MPI_INT, MPI_MAX, st.comm);
        if(br_err_glb != 0) {return false;}
        long long cnt_loc[2] = {static_cast<long long>(sub_fast.size()), static_cast<long long>(sub_slow.size())};
        long long cnt_glb[2] = {0, 0};
        MPI_Allreduce(cnt_loc, cnt_glb, 2, MPI_LONG_LONG, MPI_SUM, st.comm);
        if(cnt_glb[0] > 0 && cnt_glb[1] > 0) {
            BridgeFastSolver child_fs;
            const double dt_span_phys = eval_phys_dt(cfg, -1, ti_0, ti_1);
            if(!init_bridge_fast_solver(st, sub_fast, cnt_glb[0], dt_span_phys, child_fs)) {return false;}

            std::vector<double> ax_p, ay_p, az_p, ax_c, ay_c, az_c;
            double t_cur = cfg.t_phys_start + eval_phys_dt(cfg, -1, cfg.ti_start, ti_0);
            if(!eval_bridge_fast_gravity(st, parent_fs, t_cur, ax_p, ay_p, az_p)) {return false;}
            if(!eval_bridge_fast_gravity(st, child_fs,  t_cur, ax_c, ay_c, az_c)) {return false;}

            for(int64_t m = 0; m < M_mid; m++) {
                const int64_t ta  = ti_0 + m * h_mid;
                const int64_t tb  = ta + h_mid;
                const int64_t tm  = ta + (h_mid / 2);

                for(int i : sub_slow) {
                    const double dk1 = eval_gravkick(cfg, i, ta, tm);
                    st.vx[i] += dk1 * ax_p[i];
                    st.vy[i] += dk1 * ay_p[i];
                    st.vz[i] += dk1 * az_p[i];
                }
                for(int i : sub_fast) {
                    const double dk1 = eval_gravkick(cfg, i, ta, tm);
                    st.vx[i] += dk1 * (ax_p[i] - ax_c[i]);
                    st.vy[i] += dk1 * (ay_p[i] - ay_c[i]);
                    st.vz[i] += dk1 * (az_p[i] - az_c[i]);
                }
                for(int i : sub_slow) {
                    const double dd = eval_drift(cfg, i, ta, tb);
                    st.x[i] = periodic_wrap_pos(st.x[i] + dd * st.vx[i], cfg.BoxSize, cfg.periodic);
                    st.y[i] = periodic_wrap_pos(st.y[i] + dd * st.vy[i], cfg.BoxSize, cfg.periodic);
                    st.z[i] = periodic_wrap_pos(st.z[i] + dd * st.vz[i], cfg.BoxSize, cfg.periodic);
                }
                if(!advance_bridge_fast_recursive(st, child_fs, ta, tb, depth + 1, max_depth_used)) {
                    return false;
                }
                t_cur = cfg.t_phys_start + eval_phys_dt(cfg, -1, cfg.ti_start, tb);
                if(!eval_bridge_fast_gravity(st, parent_fs, t_cur, ax_p, ay_p, az_p)) {return false;}
                if(!eval_bridge_fast_gravity(st, child_fs,  t_cur, ax_c, ay_c, az_c)) {return false;}

                for(int i : sub_slow) {
                    const double dk2 = eval_gravkick(cfg, i, tm, tb);
                    st.vx[i] += dk2 * ax_p[i];
                    st.vy[i] += dk2 * ay_p[i];
                    st.vz[i] += dk2 * az_p[i];
                }
                for(int i : sub_fast) {
                    const double dk2 = eval_gravkick(cfg, i, tm, tb);
                    st.vx[i] += dk2 * (ax_p[i] - ax_c[i]);
                    st.vy[i] += dk2 * (ay_p[i] - ay_c[i]);
                    st.vz[i] += dk2 * (az_p[i] - az_c[i]);
                }
            }
            return true;
        }
    }

    /* Base case: uniform symplectic KDK over n_sub steps on parent_fs.fast_idx */
    const int64_t h_step = dti_span / n_sub;
    std::vector<double> ax_f, ay_f, az_f;
    double t_cur = cfg.t_phys_start + eval_phys_dt(cfg, -1, cfg.ti_start, ti_0);
    if(!eval_bridge_fast_gravity(st, parent_fs, t_cur, ax_f, ay_f, az_f)) {return false;}

    for(int64_t m = 0; m < n_sub; m++) {
        const int64_t ta = ti_0 + m * h_step;
        const int64_t tb = (m == n_sub - 1) ? ti_1 : (ta + h_step);
        const int64_t tm = ta + (tb - ta) / 2;

        for(int i : parent_fs.fast_idx) {
            const double dk1 = eval_gravkick(cfg, i, ta, tm);
            const double dd  = eval_drift(cfg, i, ta, tb);
            st.vx[i] += dk1 * ax_f[i];
            st.vy[i] += dk1 * ay_f[i];
            st.vz[i] += dk1 * az_f[i];
            st.x[i]   = periodic_wrap_pos(st.x[i] + dd * st.vx[i], cfg.BoxSize, cfg.periodic);
            st.y[i]   = periodic_wrap_pos(st.y[i] + dd * st.vy[i], cfg.BoxSize, cfg.periodic);
            st.z[i]   = periodic_wrap_pos(st.z[i] + dd * st.vz[i], cfg.BoxSize, cfg.periodic);
        }
        t_cur = cfg.t_phys_start + eval_phys_dt(cfg, -1, cfg.ti_start, tb);
        if(!eval_bridge_fast_gravity(st, parent_fs, t_cur, ax_f, ay_f, az_f)) {return false;}
        for(int i : parent_fs.fast_idx) {
            const double dk2 = eval_gravkick(cfg, i, tm, tb);
            st.vx[i] += dk2 * ax_f[i];
            st.vy[i] += dk2 * ay_f[i];
            st.vz[i] += dk2 * az_f[i];
        }
    }
    return true;
}

/* ============================================================================
 * 12. SINGLE_STAR_TIMESTEPPING Adaptive 4th-Order Hermite Binary Super-Stepper
 *     (Matches src/gravity/binary_functions.h::odeint_super_timestep() exactly)
 * ============================================================================ */

static bool hermite_binary_superstep_builtin(double G, double m_self, double m_comp,
                                             double h_soft, double dt_super,
                                             double comp_dx_io[3], double comp_dv_io[3],
                                             double drift_dx_out[3], double kick_dv_out[3])
{
    drift_dx_out[0] = drift_dx_out[1] = drift_dx_out[2] = 0.0;
    kick_dv_out[0]  = kick_dv_out[1]  = kick_dv_out[2]  = 0.0;
    const double total_mass = m_self + m_comp;
    if(!(total_mass > 0.0) || !(dt_super >= 0.0) || !(h_soft > 0.0)) {return false;}
    if(dt_super == 0.0) {return true;}

    auto grav_accel_jerk = [&](const double dx[3], const double dv[3], double acc[3], double jerk[3]) {
        const double r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
        const double r  = std::sqrt(r2);
        const double dv_dot_dx = dv[0] * dx[0] + dv[1] * dx[1] + dv[2] * dx[2];
        const double fac  = total_mass * native_kernel_grav_force(r, h_soft);
        const double fac2 = total_mass * native_kernel_grav_tidal(r, h_soft);
        for(int k = 0; k < 3; k++) {
            acc[k]  = G * (-dx[k] * fac);
            jerk[k] = G * (-dv[k] * fac + dv_dot_dx * fac2 * dx[k]);
        }
    };

    /* Effective 1-body coordinates matching binary_functions.h:213 (dx = -comp_dx, dv = -comp_dv) */
    double dx[3] = {-comp_dx_io[0], -comp_dx_io[1], -comp_dx_io[2]};
    double dv[3] = {-comp_dv_io[0], -comp_dv_io[1], -comp_dv_io[2]};
    const double r_eff = KERNEL_FAC_FROM_FORCESOFT_TO_PLUMMER * h_soft;
    const double r_eff2 = r_eff * r_eff;

    double t = 0.0;
    constexpr int kMaxHermiteIter = 1000000;
    int iter = 0;
    while(t < dt_super) {
        if(++iter > kMaxHermiteIter) {return false;}
        const double vSqr = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2];
        const double rSqr = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2] + r_eff2;
        const double rate = std::sqrt(vSqr / rSqr) + std::sqrt((G * total_mass) / std::sqrt(rSqr * rSqr * rSqr));
        if(!(rate > 0.0) || !std::isfinite(rate)) {return false;}
        double dt = std::min(0.1 / rate, dt_super - t);
        if(!(dt > 0.0)) {break;}

        double old_acc[3], old_jerk[3], new_acc[3], new_jerk[3];
        const double old_dx[3] = {dx[0], dx[1], dx[2]};
        const double old_dv[3] = {dv[0], dv[1], dv[2]};
        grav_accel_jerk(old_dx, old_dv, old_acc, old_jerk);

        const double dt2 = dt * dt;
        const double dt3 = dt2 * dt;
        for(int k = 0; k < 3; k++) {
            dx[k] = old_dx[k] + old_dv[k] * dt + 0.5 * dt2 * old_acc[k] + (dt3 / 6.0) * old_jerk[k];
            dv[k] = old_dv[k] + old_acc[k] * dt + 0.5 * dt2 * old_jerk[k];
        }
        grav_accel_jerk(dx, dv, new_acc, new_jerk);
        for(int k = 0; k < 3; k++) {
            dv[k] = old_dv[k] + 0.5 * (new_acc[k] + old_acc[k]) * dt + (dt2 / 12.0) * (old_jerk[k] - new_jerk[k]);
            dx[k] = old_dx[k] + 0.5 * (dv[k] + old_dv[k]) * dt       + (dt2 / 12.0) * (old_acc[k] - new_acc[k]);
        }
        t += dt;
    }

    const double two_body_factor = -m_comp / total_mass;
    for(int k = 0; k < 3; k++) {
        drift_dx_out[k] = (-dx[k] - comp_dx_io[k]) * two_body_factor;
        kick_dv_out[k]  = (-dv[k] - comp_dv_io[k]) * two_body_factor;
        comp_dx_io[k]   = -dx[k];
        comp_dv_io[k]   = -dv[k];
        if(!std::isfinite(comp_dx_io[k]) || !std::isfinite(comp_dv_io[k]) ||
           !std::isfinite(drift_dx_out[k]) || !std::isfinite(kick_dv_out[k])) {
            return false;
        }
    }
    return true;
}

static bool subcycle_binary_pair_drift(const GravRolloutConfig &cfg,
                                       FullRolloutState &st,
                                       int i, int j, double dd, double dt_phys)
{
    const double mi = st.mass[i], mj = st.mass[j];
    const double mtot = mi + mj;
    if(!(mtot > 0.0) || !(dd >= 0.0)) {return false;}
    const double xcom[3] = {
        (mi * st.x[i] + mj * st.x[j]) / mtot,
        (mi * st.y[i] + mj * st.y[j]) / mtot,
        (mi * st.z[i] + mj * st.z[j]) / mtot
    };
    const double vcom[3] = {
        (mi * st.vx[i] + mj * st.vx[j]) / mtot,
        (mi * st.vy[i] + mj * st.vy[j]) / mtot,
        (mi * st.vz[i] + mj * st.vz[j]) / mtot
    };
    double comp_dx[3] = {
        periodic_wrap_delta(st.x[j] - st.x[i], cfg.BoxSize, cfg.periodic),
        periodic_wrap_delta(st.y[j] - st.y[i], cfg.BoxSize, cfg.periodic),
        periodic_wrap_delta(st.z[j] - st.z[i], cfg.BoxSize, cfg.periodic)
    };
    double comp_dv[3] = {st.vx[j] - st.vx[i], st.vy[j] - st.vy[i], st.vz[j] - st.vz[i]};
    double drift_dx[3] = {0, 0, 0}, kick_dv[3] = {0, 0, 0};
    const double hg = std::max(st.soft[i], st.soft[j]);
    if(!hermite_binary_superstep_builtin(cfg.G, mi, mj, hg, dt_phys, comp_dx, comp_dv, drift_dx, kick_dv)) {
        return false;
    }

    double xcom1[3];
    for(int k = 0; k < 3; k++) {xcom1[k] = periodic_wrap_pos(xcom[k] + dd * vcom[k], cfg.BoxSize, cfg.periodic);}
    const double fi = mj / mtot, fj = mi / mtot;
    st.x[i]  = periodic_wrap_pos(xcom1[0] - fi * comp_dx[0], cfg.BoxSize, cfg.periodic);
    st.y[i]  = periodic_wrap_pos(xcom1[1] - fi * comp_dx[1], cfg.BoxSize, cfg.periodic);
    st.z[i]  = periodic_wrap_pos(xcom1[2] - fi * comp_dx[2], cfg.BoxSize, cfg.periodic);
    st.vx[i] = vcom[0] - fi * comp_dv[0];
    st.vy[i] = vcom[1] - fi * comp_dv[1];
    st.vz[i] = vcom[2] - fi * comp_dv[2];

    st.x[j]  = periodic_wrap_pos(xcom1[0] + fj * comp_dx[0], cfg.BoxSize, cfg.periodic);
    st.y[j]  = periodic_wrap_pos(xcom1[1] + fj * comp_dx[1], cfg.BoxSize, cfg.periodic);
    st.z[j]  = periodic_wrap_pos(xcom1[2] + fj * comp_dx[2], cfg.BoxSize, cfg.periodic);
    st.vx[j] = vcom[0] + fj * comp_dv[0];
    st.vy[j] = vcom[1] + fj * comp_dv[1];
    st.vz[j] = vcom[2] + fj * comp_dv[2];

    st.comp_dx[i] =  comp_dx[0]; st.comp_dy[i] =  comp_dx[1]; st.comp_dz[i] =  comp_dx[2];
    st.comp_dvx[i] = comp_dv[0]; st.comp_dvy[i] = comp_dv[1]; st.comp_dvz[i] = comp_dv[2];
    st.comp_dx[j] = -comp_dx[0]; st.comp_dy[j] = -comp_dx[1]; st.comp_dz[j] = -comp_dx[2];
    st.comp_dvx[j] = -comp_dv[0]; st.comp_dvy[j] = -comp_dv[1]; st.comp_dvz[j] = -comp_dv[2];
    return true;
}

/* ============================================================================
 * 13. Deterministic Scale-Free Spatial Clump Partition & Fixed-Point Merge (S0_clump)
 * ============================================================================ */

static bool partition_and_merge_clumps_collective(FullRolloutState &st)
{
    const auto &cfg = *st.cfg;
    const int n = st.n_loc;
    int init_err_loc = 0, init_err_glb = 0;
    try {
        st.clump_id.assign(static_cast<size_t>(n), 0);
    } catch(...) {
        init_err_loc = 1;
    }
    MPI_Allreduce(&init_err_loc, &init_err_glb, 1, MPI_INT, MPI_MAX, st.comm);
    if(init_err_glb != 0) {return false;}
    int K = 1;

    const int max_k = std::clamp(cfg.max_clumps, 1, kMaxClumps);
    if(cfg.enable_multiclump && max_k > 1 && cfg.selfgravity_on && st.n_glob >= 4) {
        /* Up to 4 recursive principal-axis bisection passes (1 -> 2 -> 4 -> 8 -> 16) using stack arrays */
        for(int pass = 0; pass < 4 && K < max_k; pass++) {
            double m_loc[4 * kMaxClumps] = {0}, m_glb[4 * kMaxClumps] = {0};
            for(int i = 0; i < n; i++) {
                const int c = st.clump_id[i];
                const double mi = st.mass[i];
                m_loc[4 * c + 0] += mi;
                m_loc[4 * c + 1] += mi * st.x[i];
                m_loc[4 * c + 2] += mi * st.y[i];
                m_loc[4 * c + 3] += mi * st.z[i];
            }
            MPI_Allreduce(m_loc, m_glb, 4 * K, MPI_DOUBLE, MPI_SUM, st.comm);

            double xc[kMaxClumps][3] = {{0}};
            for(int c = 0; c < K; c++) {
                if(m_glb[4 * c + 0] > 0.0) {
                    xc[c][0] = m_glb[4 * c + 1] / m_glb[4 * c + 0];
                    xc[c][1] = m_glb[4 * c + 2] / m_glb[4 * c + 0];
                    xc[c][2] = m_glb[4 * c + 3] / m_glb[4 * c + 0];
                }
            }

            double I_loc[6 * kMaxClumps] = {0}, I_glb[6 * kMaxClumps] = {0};
            for(int i = 0; i < n; i++) {
                const int c = st.clump_id[i];
                const double rx = periodic_wrap_delta(st.x[i] - xc[c][0], cfg.BoxSize, cfg.periodic);
                const double ry = periodic_wrap_delta(st.y[i] - xc[c][1], cfg.BoxSize, cfg.periodic);
                const double rz = periodic_wrap_delta(st.z[i] - xc[c][2], cfg.BoxSize, cfg.periodic);
                const double mi = st.mass[i];
                I_loc[6 * c + 0] += mi * rx * rx;
                I_loc[6 * c + 1] += mi * rx * ry;
                I_loc[6 * c + 2] += mi * rx * rz;
                I_loc[6 * c + 3] += mi * ry * ry;
                I_loc[6 * c + 4] += mi * ry * rz;
                I_loc[6 * c + 5] += mi * rz * rz;
            }
            MPI_Allreduce(I_loc, I_glb, 6 * K, MPI_DOUBLE, MPI_SUM, st.comm);

            double axis[kMaxClumps][3] = {{0}};
            double spread[kMaxClumps]  = {0};
            for(int c = 0; c < K; c++) {
                double ev[3], emax[3];
                sym3_eig(I_glb + 6 * c, ev, emax);
                axis[c][0] = emax[0]; axis[c][1] = emax[1]; axis[c][2] = emax[2];
                spread[c]  = (m_glb[4 * c + 0] > 0.0 && ev[2] > 0.0) ? std::sqrt(ev[2] / m_glb[4 * c + 0]) : 0.0;
            }

            /* 32-bin 1D projection histogram along principal axis per clump to detect genuine bimodal gaps */
            constexpr int kPBins = 32;
            double pmin_loc[kMaxClumps], pmax_loc[kMaxClumps], pmin_glb[kMaxClumps] = {0}, pmax_glb[kMaxClumps] = {0};
            for(int c = 0; c < K; c++) {pmin_loc[c] = 1.0e300; pmax_loc[c] = -1.0e300;}
            for(int i = 0; i < n; i++) {
                const int c = st.clump_id[i];
                const double rx = periodic_wrap_delta(st.x[i] - xc[c][0], cfg.BoxSize, cfg.periodic);
                const double ry = periodic_wrap_delta(st.y[i] - xc[c][1], cfg.BoxSize, cfg.periodic);
                const double rz = periodic_wrap_delta(st.z[i] - xc[c][2], cfg.BoxSize, cfg.periodic);
                const double pr = rx * axis[c][0] + ry * axis[c][1] + rz * axis[c][2];
                if(pr < pmin_loc[c]) {pmin_loc[c] = pr;}
                if(pr > pmax_loc[c]) {pmax_loc[c] = pr;}
            }
            MPI_Allreduce(pmin_loc, pmin_glb, K, MPI_DOUBLE, MPI_MIN, st.comm);
            MPI_Allreduce(pmax_loc, pmax_glb, K, MPI_DOUBLE, MPI_MAX, st.comm);

            long long ph_loc[kMaxClumps * kPBins] = {0}, ph_glb[kMaxClumps * kPBins] = {0};
            for(int i = 0; i < n; i++) {
                const int c = st.clump_id[i];
                const double span = pmax_glb[c] - pmin_glb[c];
                if(!(span > 0.0)) {continue;}
                const double rx = periodic_wrap_delta(st.x[i] - xc[c][0], cfg.BoxSize, cfg.periodic);
                const double ry = periodic_wrap_delta(st.y[i] - xc[c][1], cfg.BoxSize, cfg.periodic);
                const double rz = periodic_wrap_delta(st.z[i] - xc[c][2], cfg.BoxSize, cfg.periodic);
                const double pr = rx * axis[c][0] + ry * axis[c][1] + rz * axis[c][2];
                int b = static_cast<int>(((pr - pmin_glb[c]) / span) * static_cast<double>(kPBins));
                if(b < 0) {b = 0;}
                if(b >= kPBins) {b = kPBins - 1;}
                ph_loc[c * kPBins + b]++;
            }
            MPI_Allreduce(ph_loc, ph_glb, K * kPBins, MPI_LONG_LONG, MPI_SUM, st.comm);

            /* Find widest empty interior gap in each clump */
            int split_new_id[kMaxClumps];
            double split_thr[kMaxClumps];
            for(int c = 0; c < K; c++) {split_new_id[c] = -1; split_thr[c] = 0.0;}

            int K_next = K;
            for(int c = 0; c < K && K_next < max_k; c++) {
                const double span = pmax_glb[c] - pmin_glb[c];
                if(!(span > 0.0) || !(spread[c] > 0.0)) {continue;}
                int best_len = 0, best_start = -1;
                int run_len = 0, run_start = -1;
                long long left_cnt = 0, tot_cnt = 0;
                for(int b = 0; b < kPBins; b++) {tot_cnt += ph_glb[c * kPBins + b];}
                if(tot_cnt < 2) {continue;}
                for(int b = 0; b < kPBins; b++) {
                    if(ph_glb[c * kPBins + b] == 0 && left_cnt > 0 && left_cnt < tot_cnt) {
                        if(run_len == 0) {run_start = b;}
                        run_len++;
                        if(run_len > best_len) {best_len = run_len; best_start = run_start;}
                    } else {
                        run_len = 0;
                    }
                    left_cnt += ph_glb[c * kPBins + b];
                }
                /* Require a clear empty gap (>= 4 bins = 12.5% of span) to propose split */
                if(best_len >= 4 && best_start >= 0) {
                    const double gap_mid = (static_cast<double>(best_start) + 0.5 * static_cast<double>(best_len))
                                           / static_cast<double>(kPBins);
                    split_thr[c]    = pmin_glb[c] + gap_mid * span;
                    split_new_id[c] = K_next++;
                }
            }
            if(K_next == K) {break;} /* No more gaps found */
            for(int i = 0; i < n; i++) {
                const int c = st.clump_id[i];
                if(split_new_id[c] >= 0) {
                    const double rx = periodic_wrap_delta(st.x[i] - xc[c][0], cfg.BoxSize, cfg.periodic);
                    const double ry = periodic_wrap_delta(st.y[i] - xc[c][1], cfg.BoxSize, cfg.periodic);
                    const double rz = periodic_wrap_delta(st.z[i] - xc[c][2], cfg.BoxSize, cfg.periodic);
                    const double pr = rx * axis[c][0] + ry * axis[c][1] + rz * axis[c][2];
                    if(pr >= split_thr[c]) {st.clump_id[i] = split_new_id[c];}
                }
            }
            K = K_next;
        }

        /* Iterative fixed-point merge (<= 15 passes) until ALL pairs satisfy d_cc' >= 2*(r_max,c + r_max,c') */
        for(int mp = 0; mp < 15 && K > 1; mp++) {
            double m_loc[4 * kMaxClumps] = {0}, m_glb[4 * kMaxClumps] = {0};
            for(int i = 0; i < n; i++) {
                const int c = st.clump_id[i];
                const double mi = st.mass[i];
                m_loc[4 * c + 0] += mi;
                m_loc[4 * c + 1] += mi * st.x[i];
                m_loc[4 * c + 2] += mi * st.y[i];
                m_loc[4 * c + 3] += mi * st.z[i];
            }
            MPI_Allreduce(m_loc, m_glb, 4 * K, MPI_DOUBLE, MPI_SUM, st.comm);

            double xc[kMaxClumps][3] = {{0}};
            for(int c = 0; c < K; c++) {
                if(m_glb[4 * c + 0] > 0.0) {
                    xc[c][0] = m_glb[4 * c + 1] / m_glb[4 * c + 0];
                    xc[c][1] = m_glb[4 * c + 2] / m_glb[4 * c + 0];
                    xc[c][2] = m_glb[4 * c + 3] / m_glb[4 * c + 0];
                }
            }

            double rmax_loc[kMaxClumps] = {0}, rmax_glb[kMaxClumps] = {0};
            for(int i = 0; i < n; i++) {
                const int c = st.clump_id[i];
                const double rx = periodic_wrap_delta(st.x[i] - xc[c][0], cfg.BoxSize, cfg.periodic);
                const double ry = periodic_wrap_delta(st.y[i] - xc[c][1], cfg.BoxSize, cfg.periodic);
                const double rz = periodic_wrap_delta(st.z[i] - xc[c][2], cfg.BoxSize, cfg.periodic);
                const double r  = std::sqrt(rx * rx + ry * ry + rz * rz);
                if(r > rmax_loc[c]) {rmax_loc[c] = r;}
            }
            MPI_Allreduce(rmax_loc, rmax_glb, K, MPI_DOUBLE, MPI_MAX, st.comm);

            /* Merge closest violating pair (or any empty clump) */
            int parent[kMaxClumps];
            for(int c = 0; c < K; c++) {parent[c] = c;}
            auto find_root = [&](int c) {
                while(parent[c] != c) {parent[c] = parent[parent[c]]; c = parent[c];}
                return c;
            };
            bool any_merged = false;
            for(int c = 0; c < K; c++) {
                for(int cp = c + 1; cp < K; cp++) {
                    if(!(m_glb[4 * c + 0] > 0.0) || !(m_glb[4 * cp + 0] > 0.0)) {continue;}
                    const double dx = periodic_wrap_delta(xc[cp][0] - xc[c][0], cfg.BoxSize, cfg.periodic);
                    const double dy = periodic_wrap_delta(xc[cp][1] - xc[c][1], cfg.BoxSize, cfg.periodic);
                    const double dz = periodic_wrap_delta(xc[cp][2] - xc[c][2], cfg.BoxSize, cfg.periodic);
                    const double d_cc = std::sqrt(dx * dx + dy * dy + dz * dz);
                    const double sep_mult = (st.n_glob <= kDirectMaxN) ? 3.0 : 2.0;
                    if(d_cc < sep_mult * (rmax_glb[c] + rmax_glb[cp])) {
                        const int rc = find_root(c), rcp = find_root(cp);
                        if(rc != rcp) {parent[rcp] = rc; any_merged = true;}
                    }
                }
            }
            /* Also ensure SINGLE_STAR_TIMESTEPPING binary partners stay in the same clump */
            if(cfg.single_star_binary) {
                int pair_merge_loc[kMaxClumps * kMaxClumps];
                int pair_merge_glb[kMaxClumps * kMaxClumps];
                std::memset(pair_merge_loc, 0, sizeof(pair_merge_loc));
                for(int i = 0; i < n; i++) {
                    if(st.super_flag[i] >= 2 && st.partner_loc[i] >= 0) {
                        const int c1 = st.clump_id[i], c2 = st.clump_id[st.partner_loc[i]];
                        if(c1 != c2) {pair_merge_loc[std::min(c1, c2) * kMaxClumps + std::max(c1, c2)] = 1;}
                    }
                }
                MPI_Allreduce(pair_merge_loc, pair_merge_glb, kMaxClumps * kMaxClumps, MPI_INT, MPI_LOR, st.comm);
                for(int c = 0; c < K; c++) {
                    for(int cp = c + 1; cp < K; cp++) {
                        if(pair_merge_glb[c * kMaxClumps + cp]) {
                            const int rc = find_root(c), rcp = find_root(cp);
                            if(rc != rcp) {parent[rcp] = rc; any_merged = true;}
                        }
                    }
                }
            }
            if(!any_merged) {break;}

            int remap[kMaxClumps];
            for(int c = 0; c < K; c++) {remap[c] = -1;}
            int K_new = 0;
            for(int c = 0; c < K; c++) {
                if(!(m_glb[4 * c + 0] > 0.0)) {continue;}
                const int r = find_root(c);
                if(remap[r] < 0) {remap[r] = K_new++;}
                remap[c] = remap[r];
            }
            for(int i = 0; i < n; i++) {st.clump_id[i] = remap[st.clump_id[i]];}
            K = std::max(K_new, 1);
        }
    }

    /* Final clump counts & member index lists (exception-safe with collective error check) */
    long long cnt_loc[kMaxClumps + 1] = {0}, cnt_glb[kMaxClumps + 1] = {0};
    try {
        for(int c = 0; c < kMaxClumps; c++) {st.clump_members[c].clear();}
        for(int i = 0; i < n; i++) {
            const int c = st.clump_id[i];
            cnt_loc[c]++;
            st.clump_members[c].push_back(i);
        }
    } catch(...) {
        cnt_loc[K] = 1LL;
    }
    MPI_Allreduce(cnt_loc, cnt_glb, K + 1, MPI_LONG_LONG, MPI_SUM, st.comm);
    if(cnt_glb[K] != 0) {return false;}

    st.K_clump = K;
    for(int c = 0; c < K; c++) {
        st.clump_n_glob[c] = cnt_glb[c];
        st.clump_regime[c] = (cnt_glb[c] <= kDirectMaxN) ? GRAV_REGIME_DIRECT : GRAV_REGIME_MULTIPOLE;
        st.clump_r_scale[c] = 0.0;
    }
    return true;
}

} /* anonymous namespace */

/* ============================================================================
 * Public Exposed Mathematical Primitives
 * ============================================================================ */

void build_clamped_knot_vector(const double R_knot[kNShell],
                               double T_out[kNKnotVec],
                               double R_eff_out[kNShell])
{
    build_clamped_knot_vector_n<kNShell>(R_knot, T_out, R_eff_out);
}

bool eval_folded_c2_cubic_bspline(double r, const double T[kNKnotVec],
                                  int idx[4], double phi[4], double d1[4], double d2[4], int &n_act)
{
    return eval_folded_c2_cubic_bspline_dev(r, T, idx, phi, d1, d2, n_act);
}

double eval_raw_b2_d2_at_r0(const double T[kNKnotVec])
{
    double ders[3][4];
    eval_cubic_bspline_span_ders_dev(T[3], 3, T, ders);
    /* On span s=3, j=2 corresponds to raw B_{3-3+2} = B_2 */
    return ders[2][2];
}

double compute_shell_green_kharm(int l, double Ra, double Rb, double eps_med,
                                 bool pm_active, double asmth, double rcut,
                                 bool *converged_out)
{
    bool conv = true;
    const double a = std::min(Ra, Rb);
    const double b = std::max(Ra, Rb);
    const double a2_b2_e2 = a * a + b * b + eps_med * eps_med;
    const double two_ab   = 2.0 * a * b;
    const double len_ref  = std::max(std::max(a, b), eps_med);
    if(!(len_ref > 0.0)) {
        if(converged_out) {*converged_out = false;}
        return 0.0;
    }
    /* Homogeneous absolute floor (degree -1 in length) preserves exact scale covariance
     * while preventing impossible sub-ULP tolerances when higher-l multipoles cancel. */
    const double scale_ref = (4.0 * M_PI) / len_ref;
    const bool   pm_on = (pm_active && asmth > 0.0);
    const double inv_2rs = pm_on ? (0.5 / asmth) : 0.0;

    /* Exact nonsingular limit when a*b == 0 or 2ab << a^2 + b^2 + eps^2:
     * K_l^harm = (4*pi/(2l+1)) * ((2l+1)/2) * int_{-1}^1 (f_sr(s)/s) P_l(mu) dmu
     *          = 2*pi * int_{-1}^1 (f_sr(s)/s) P_l(mu) dmu */
    if(two_ab <= 1.0e-4 * a2_b2_e2) {
        if(a == 0.0) {
            if(converged_out) {*converged_out = true;}
            if(l > 0) {return 0.0;}
            const double s0 = std::sqrt(a2_b2_e2);
            if(pm_active && rcut > 0.0 && s0 >= rcut) {return 0.0;}
            const double fsr = pm_on ? std::erfc(s0 * inv_2rs) : 1.0;
            return (s0 > 0.0) ? ((4.0 * M_PI) * fsr / s0) : 0.0;
        }
        ShellKernelCtx ctx{l, a2_b2_e2, 0.0, two_ab, pm_on, inv_2rs, rcut, false, 0.0, 0.0};
        constexpr double pref = 2.0 * M_PI;
        const double whole = gl16_eval_panel(-1.0, 1.0, shell_kernel_mu_integrand, &ctx);
        const double tol   = std::max(1.0e-12 * std::fabs(whole), 1.0e-12 * (scale_ref / pref));
        const double res   = pref * gl16_adaptive_rec(-1.0, 1.0, whole, tol, 8, shell_kernel_mu_integrand, &ctx, conv);
        if(converged_out) {*converged_out = conv;}
        return res;
    }

    /* Nonsingular s-variable integral:
     * K_l^harm(a, b) = (4*pi/(2l+1)) * ((2l+1)/(2ab)) * int_{s_min}^{s_max} f_sr(s) P_l(mu(s)) ds
     *                = (2*pi / (a*b)) * int_{s_min}^{s_max} f_sr(s) P_l(mu(s)) ds */
    const double s_min = std::sqrt((b - a) * (b - a) + eps_med * eps_med);
    double s_max = std::sqrt((b + a) * (b + a) + eps_med * eps_med);
    if(pm_active && rcut > 0.0 && rcut < s_max) {s_max = rcut;}
    if(!(s_max > s_min)) {
        if(converged_out) {*converged_out = true;}
        return 0.0;
    }

    ShellKernelCtx ctx{l, a2_b2_e2, 1.0 / two_ab, two_ab, pm_on, inv_2rs, rcut, false, 0.0, 0.0};
    const double pref = (4.0 * M_PI) / two_ab;
    const double whole = gl16_eval_panel(s_min, s_max, shell_kernel_s_integrand, &ctx);
    const double tol   = std::max(1.0e-12 * std::fabs(whole), 1.0e-12 * (scale_ref / pref));
    const double res   = pref * gl16_adaptive_rec(s_min, s_max, whole, tol, 8, shell_kernel_s_integrand, &ctx, conv);
    if(converged_out) {*converged_out = conv;}
    return res;
}

static double compute_shell_green_kharm_spline_single(int l, double Ra, double Rb, double H_soft,
                                                      bool pm_active, double asmth, double rcut,
                                                      bool *converged_out)
{
    bool conv = true;
    const double a = std::min(Ra, Rb);
    const double b = std::max(Ra, Rb);
    const double a2_b2  = a * a + b * b;
    const double two_ab = 2.0 * a * b;
    const double inv_H  = (H_soft > 0.0) ? (1.0 / H_soft) : 0.0;
    const double len_ref = std::max(std::max(a, b), H_soft * KERNEL_FAC_FROM_FORCESOFT_TO_PLUMMER);
    if(!(len_ref > 0.0)) {
        if(converged_out) {*converged_out = false;}
        return 0.0;
    }
    const double scale_ref = (4.0 * M_PI) / len_ref;
    const bool   pm_on     = (pm_active && asmth > 0.0);
    const double inv_2rs   = pm_on ? (0.5 / asmth) : 0.0;

    if(two_ab <= 1.0e-4 * a2_b2 || a == 0.0) {
        if(a == 0.0) {
            if(converged_out) {*converged_out = true;}
            if(l > 0) {return 0.0;}
            if(pm_active && rcut > 0.0 && b >= rcut) {return 0.0;}
            const double fsr = pm_on ? std::erfc(b * inv_2rs) : 1.0;
            return (4.0 * M_PI) * fsr * spline_vsoft(b, H_soft, inv_H);
        }
        ShellKernelCtx ctx{l, a2_b2, 0.0, two_ab, pm_on, inv_2rs, rcut, true, H_soft, inv_H};
        constexpr double pref = 2.0 * M_PI;
        const double whole = gl16_eval_panel(-1.0, 1.0, shell_kernel_mu_integrand, &ctx);
        const double tol   = std::max(1.0e-12 * std::fabs(whole), 1.0e-12 * (scale_ref / pref));
        const double res   = pref * gl16_adaptive_rec(-1.0, 1.0, whole, tol, 8, shell_kernel_mu_integrand, &ctx, conv);
        if(converged_out) {*converged_out = conv;}
        return res;
    }

    const double s_min = b - a;
    double s_max = b + a;
    if(pm_active && rcut > 0.0 && rcut < s_max) {s_max = rcut;}
    if(!(s_max > s_min)) {
        if(converged_out) {*converged_out = true;}
        return 0.0;
    }

    /* Derive exact spline knot breakpoints from compiled KERNEL_FUNCTION for 1-pass GL16 accuracy */
    double pts[6];
    int n_pts = 0;
    pts[n_pts++] = s_min;
    if(H_soft > 0.0) {
#if (KERNEL_FUNCTION == 3)
        const double bp[2] = {0.5 * H_soft, H_soft};
        for(double v : bp) {if(v > s_min && v < s_max) {pts[n_pts++] = v;}}
#elif (KERNEL_FUNCTION == 4)
        const double bp[3] = {0.2 * H_soft, 0.6 * H_soft, H_soft};
        for(double v : bp) {if(v > s_min && v < s_max) {pts[n_pts++] = v;}}
#elif (KERNEL_FUNCTION == 5)
        const double bp[3] = {(1.0 / 3.0) * H_soft, (2.0 / 3.0) * H_soft, H_soft};
        for(double v : bp) {if(v > s_min && v < s_max) {pts[n_pts++] = v;}}
#else
        if(H_soft > s_min && H_soft < s_max) {pts[n_pts++] = H_soft;}
#endif
    }
    pts[n_pts++] = s_max;

    ShellKernelCtx ctx{l, a2_b2, 1.0 / two_ab, two_ab, pm_on, inv_2rs, rcut, true, H_soft, inv_H};
    const double pref = (4.0 * M_PI) / two_ab;
    const double tol_base = 1.0e-12 * (scale_ref / pref);
    double sum_int = 0.0;
    for(int p = 0; p < n_pts - 1; p++) {
        const double whole = gl16_eval_panel(pts[p], pts[p + 1], shell_kernel_s_integrand, &ctx);
        const double tol   = std::max(1.0e-12 * std::fabs(whole), tol_base);
        sum_int += gl16_adaptive_rec(pts[p], pts[p + 1], whole, tol, 8, shell_kernel_s_integrand, &ctx, conv);
    }
    if(converged_out) {*converged_out = conv;}
    return pref * sum_int;
}

double compute_shell_green_kharm_spline(int l, double Ra, double Rb, double H_a, double H_b,
                                        bool pm_active, double asmth, double rcut,
                                        bool *converged_out)
{
#ifdef ADAPTIVE_GRAVSOFT_SYMMETRIZE_FORCE_BY_AVERAGING
    bool c1 = true, c2 = true;
    const double v1 = compute_shell_green_kharm_spline_single(l, Ra, Rb, H_a, pm_active, asmth, rcut, &c1);
    const double v2 = (H_a == H_b) ? v1
                    : compute_shell_green_kharm_spline_single(l, Ra, Rb, H_b, pm_active, asmth, rcut, &c2);
    if(converged_out) {*converged_out = (c1 && c2);}
    return 0.5 * (v1 + v2);
#else
    return compute_shell_green_kharm_spline_single(l, Ra, Rb, std::max(H_a, H_b),
                                                   pm_active, asmth, rcut, converged_out);
#endif
}

void eval_interclump_V_d0123(double D, double G, bool pm_active, double asmth, double rcut,
                             double &V, double &V1, double &V2, double &V3)
{
    V = V1 = V2 = V3 = 0.0;
    if(!(D > 0.0)) {return;}
    if(pm_active && rcut > 0.0 && D >= rcut) {return;}

    double f0 = 1.0, f1 = 0.0, f2 = 0.0, f3 = 0.0;
    if(pm_active && asmth > 0.0) {
        constexpr double kTwoOverSqrtPi = 1.1283791670955125739;
        const double c0 = 0.5 / asmth;
        const double u  = D * c0;
        const double em = std::exp(-u * u);
        f0 = std::erfc(u);
        f1 = -kTwoOverSqrtPi * c0 * em;
        f2 = -2.0 * u * c0 * f1;
        f3 = (4.0 * u * u - 2.0) * c0 * c0 * f1;
    }
    const double iD  = 1.0 / D;
    const double iD2 = iD * iD;
    const double iD3 = iD2 * iD;
    const double iD4 = iD2 * iD2;

    const double g0 = -G * (iD * f0);
    const double g1 = -G * (iD * f1 - iD2 * f0);
    const double g2 = -G * (iD * f2 - 2.0 * iD2 * f1 + 2.0 * iD3 * f0);
    const double g3 = -G * (iD * f3 - 3.0 * iD2 * f2 + 6.0 * iD3 * f1 - 6.0 * iD4 * f0);

    /* Degree-7 C^3 septic smoothstep taper w(tau) on [0.95*rcut, rcut] */
    double w0 = 1.0, w1 = 0.0, w2 = 0.0, w3 = 0.0;
    if(pm_active && rcut > 0.0) {
        const double r0 = 0.95 * rcut;
        if(D > r0) {
            const double inv_span = 1.0 / (rcut - r0);
            const double t   = (D - r0) * inv_span;
            const double omt = 1.0 - t;
            const double t2  = t * t, t3 = t2 * t, t4 = t2 * t2;
            const double omt2 = omt * omt, omt3 = omt2 * omt;
            w0 = 1.0 - t4 * (35.0 - 84.0 * t + 70.0 * t2 - 20.0 * t3);
            const double wt1 = -140.0 * t3 * omt3;
            const double wt2 = -420.0 * t2 * omt2 * (1.0 - 2.0 * t);
            const double wt3 = -420.0 * t * omt * (2.0 - 10.0 * t + 10.0 * t2);
            w1 = wt1 * inv_span;
            w2 = wt2 * inv_span * inv_span;
            w3 = wt3 * inv_span * inv_span * inv_span;
        }
    }

    V  = g0 * w0;
    V1 = g1 * w0 + g0 * w1;
    V2 = g2 * w0 + 2.0 * g1 * w1 + g0 * w2;
    V3 = g3 * w0 + 3.0 * g2 * w1 + 3.0 * g1 * w2 + g0 * w3;
}

void shearing_sheet_coriolis_boris_accel_default(const double u[3], const double a_non_cor[3],
                                                 double dt_phys, double omega, int phi_coord,
                                                 double a_cor_out[3])
{
    a_cor_out[0] = 0.0; a_cor_out[1] = 0.0; a_cor_out[2] = 0.0;
    const int ph = (phi_coord == 2) ? 2 : 1;
    if(dt_phys <= 0.0) {
        a_cor_out[0]  =  2.0 * omega * u[ph];
        a_cor_out[ph] = -2.0 * omega * u[0];
        return;
    }
    const double vm_x  = u[0]  + 0.5 * dt_phys * a_non_cor[0];
    const double vm_ph = u[ph] + 0.5 * dt_phys * a_non_cor[ph];
    const double t     = omega * dt_phys;
    const double s     = 2.0 * t / (1.0 + t * t);
    const double vt_x  = vm_x  + t * vm_ph;
    const double vt_ph = vm_ph - t * vm_x;
    a_cor_out[0]  =  s * vt_ph / dt_phys;
    a_cor_out[ph] = -s * vt_x  / dt_phys;
}

bool invert_boris_closing_kick(const double w[3],
                               const double a_grav_non_cor_roll[3],
                               const double a_nongrav_t0[3],
                               const double dv_nongrav[3],
                               double k_eff, double dt_l1_phys,
                               double omega, int phi_coord,
                               double u_out[3], double *det_out)
{
    const int ph    = (phi_coord == 2) ? 2 : 1;
    const int other = 3 - ph;
    u_out[other] = w[other] - k_eff * a_grav_non_cor_roll[other] - dv_nongrav[other];

    double alpha = 1.0, beta = 0.0, bx = 0.0, bph = 0.0;
    if(dt_l1_phys <= 0.0) {
        alpha = 1.0;
        beta  = 2.0 * omega * k_eff;
    } else {
        const double t     = omega * dt_l1_phys;
        const double s     = 2.0 * t / (1.0 + t * t);
        const double gamma = k_eff * s / dt_l1_phys;
        alpha = 1.0 - gamma * t;
        beta  = gamma;
        const double ax_tot  = a_grav_non_cor_roll[0]  + a_nongrav_t0[0];
        const double aph_tot = a_grav_non_cor_roll[ph] + a_nongrav_t0[ph];
        bx  = 0.5 * s * (-t * ax_tot + aph_tot);
        bph = 0.5 * s * (-ax_tot - t * aph_tot);
    }

    const double det = alpha * alpha + beta * beta;
    if(det_out) {*det_out = det;}
    if(!(det > 1.0e-12) || !std::isfinite(det)) {
        u_out[0] = u_out[1] = u_out[2] = 0.0;
        return false;
    }
    const double rx  = w[0]  - k_eff * (a_grav_non_cor_roll[0]  + bx)  - dv_nongrav[0];
    const double rph = w[ph] - k_eff * (a_grav_non_cor_roll[ph] + bph) - dv_nongrav[ph];
    u_out[0]  = (alpha * rx - beta * rph) / det;
    u_out[ph] = (beta  * rx + alpha * rph) / det;
    return std::isfinite(u_out[0]) && std::isfinite(u_out[1]) && std::isfinite(u_out[2]);
}

/* ============================================================================
 * Primary Collective Rollout Entry Point (Dependency-Ordered S0 -> S5)
 * ============================================================================ */

GravRolloutRegime execute_deep_grav_rollout_collective(const GravRolloutConfig &cfg,
                                                       const GravRolloutInput &in,
                                                       GravRolloutOutput &out,
                                                       GravRolloutDiag &diag,
                                                       MPI_Comm comm)
{
    diag = GravRolloutDiag{};
    int my_rank = 0;
    MPI_Comm_rank(comm, &my_rank);

    /* ---- S0: Validate inputs, pre-allocate rollout state, reduce [N_glob, err] + b_min ---- */
    FullRolloutState st;
    st.cfg   = &cfg;
    st.comm  = comm;
    st.n_loc = in.n_loc;

    long long s0_loc[2] = {static_cast<long long>(in.n_loc), 0LL};
    long long s0_glb[2] = {0LL, 0LL};
    int b_min_loc = cfg.max_timebins, b_min_glb = cfg.max_timebins;

    if(in.n_loc < 0 || cfg.dti_l1 <= 0 || cfg.ti_end != cfg.ti_start + cfg.dti_l1) {
        s0_loc[1] = 1LL;
    }
    if(in.n_loc > 0 && (!in.x0 || !in.y0 || !in.z0 || !in.vx0 || !in.vy0 || !in.vz0 || !in.mass || !in.soft)) {
        s0_loc[1] = 1LL;
    }
    if(in.n_loc > 0 && !cfg.zero_anchor_pure_self && (!in.ax_nat0 || !in.ay_nat0 || !in.az_nat0)) {
        s0_loc[1] = 1LL;
    }

    if(s0_loc[1] == 0LL) {
        try {
            const size_t N = static_cast<size_t>(in.n_loc);
            st.x.assign(in.x0, in.x0 + N);
            st.y.assign(in.y0, in.y0 + N);
            st.z.assign(in.z0, in.z0 + N);
            st.vx.assign(in.vx0, in.vx0 + N);
            st.vy.assign(in.vy0, in.vy0 + N);
            st.vz.assign(in.vz0, in.vz0 + N);
            st.mass.assign(in.mass, in.mass + N);
            st.mass_pred.assign(in.mass_pred ? in.mass_pred : in.mass,
                                (in.mass_pred ? in.mass_pred : in.mass) + N);
            st.mass_new.assign(in.mass_new ? in.mass_new : in.mass,
                               (in.mass_new ? in.mass_new : in.mass) + N);
            st.soft.assign(in.soft, in.soft + N);
            if(in.ags_zeta) {st.zeta.assign(in.ags_zeta, in.ags_zeta + N);}
            else            {st.zeta.assign(N, 0.0);}
            if(in.ax_nongrav0 && in.ay_nongrav0 && in.az_nongrav0) {
                st.ax_nongrav0.assign(in.ax_nongrav0, in.ax_nongrav0 + N);
                st.ay_nongrav0.assign(in.ay_nongrav0, in.ay_nongrav0 + N);
                st.az_nongrav0.assign(in.az_nongrav0, in.az_nongrav0 + N);
            } else {
                st.ax_nongrav0.assign(N, 0.0);
                st.ay_nongrav0.assign(N, 0.0);
                st.az_nongrav0.assign(N, 0.0);
            }
            if(in.ptype) {st.ptype.assign(in.ptype, in.ptype + N);}
            else         {st.ptype.assign(N, 0);}
            if(in.timebin) {st.timebin.assign(in.timebin, in.timebin + N);}
            else           {st.timebin.assign(N, cfg.l1_bin);}
            if(in.super_timestep_flag) {st.super_flag.assign(in.super_timestep_flag, in.super_timestep_flag + N);}
            else                       {st.super_flag.assign(N, 0);}
            if(in.binary_partner_local_idx) {st.partner_loc.assign(in.binary_partner_local_idx, in.binary_partner_local_idx + N);}
            else                            {st.partner_loc.assign(N, -1);}

            st.has_comp_input = (in.comp_dx0 && in.comp_dy0 && in.comp_dz0 &&
                                 in.comp_dvx0 && in.comp_dvy0 && in.comp_dvz0);
            if(st.has_comp_input) {
                st.comp_dx.assign(in.comp_dx0, in.comp_dx0 + N);
                st.comp_dy.assign(in.comp_dy0, in.comp_dy0 + N);
                st.comp_dz.assign(in.comp_dz0, in.comp_dz0 + N);
                st.comp_dvx.assign(in.comp_dvx0, in.comp_dvx0 + N);
                st.comp_dvy.assign(in.comp_dvy0, in.comp_dvy0 + N);
                st.comp_dvz.assign(in.comp_dvz0, in.comp_dvz0 + N);
            } else {
                st.comp_dx.assign(N, 0.0); st.comp_dy.assign(N, 0.0); st.comp_dz.assign(N, 0.0);
                st.comp_dvx.assign(N, 0.0); st.comp_dvy.assign(N, 0.0); st.comp_dvz.assign(N, 0.0);
            }
            if(in.comp_mass) {st.comp_mass.assign(in.comp_mass, in.comp_mass + N);}
            else             {st.comp_mass.assign(N, 0.0);}

            st.anc_x.assign(N, 0.0); st.anc_y.assign(N, 0.0); st.anc_z.assign(N, 0.0);
            st.com_anc_x.assign(N, 0.0); st.com_anc_y.assign(N, 0.0); st.com_anc_z.assign(N, 0.0);
            st.ax.assign(N, 0.0);    st.ay.assign(N, 0.0);    st.az.assign(N, 0.0);
            st.jx.assign(N, 0.0);    st.jy.assign(N, 0.0);    st.jz.assign(N, 0.0);
            st.com_ax.assign(N, 0.0); st.com_ay.assign(N, 0.0); st.com_az.assign(N, 0.0);

            for(int i = 0; i < in.n_loc; i++) {
                if(st.timebin[i] < b_min_loc) {b_min_loc = st.timebin[i];}
                /* SINGLE_STAR_TIMESTEPPING: require either explicit comp_dx0/hook OR local cohort partner */
                if(cfg.single_star_binary && st.super_flag[i] >= 2) {
                    if(!st.has_comp_input && !cfg.hooks.eval_binary_superstep) {
                        const int p = st.partner_loc[i];
                        if(p < 0 || p >= in.n_loc || p == i) {s0_loc[1] = 1LL;}
                    } else if(!cfg.hooks.eval_binary_superstep && !(st.comp_mass[i] > 0.0)) {
                        s0_loc[1] = 1LL;
                    }
                }
            }
        } catch(...) {
            s0_loc[1] = 1LL;
        }
    }
    if(cfg.inject_err_rank == my_rank && cfg.inject_err_step == 0) {s0_loc[1] = 1LL;}

    MPI_Allreduce(s0_loc, s0_glb, 2, MPI_LONG_LONG, MPI_SUM, comm);
    MPI_Allreduce(&b_min_loc, &b_min_glb, 1, MPI_INT, MPI_MIN, comm);
    if(s0_glb[1] != 0 || s0_glb[0] <= 0) {return GRAV_REGIME_NATIVE_ABORT;}

    st.n_glob = s0_glb[0];
    const int64_t h_finest = (b_min_glb >= 0 && b_min_glb < 62) ? (1LL << b_min_glb) : cfg.dti_l1;
    const int64_t M_tot    = std::max<int64_t>(1LL, cfg.dti_l1 / std::min(h_finest, cfg.dti_l1));
    diag.n_glob = st.n_glob;
    diag.b_min  = b_min_glb;
    diag.M_tot  = M_tot;

    /* ---- S0_clump: Scale-free spatial clump partitioning & well-separatedness merge ---- */
    if(!partition_and_merge_clumps_collective(st)) {return GRAV_REGIME_NATIVE_ABORT;}

    /* ---- S0_dir_a/b: Fused single MPI_Allgatherv plan across ALL direct clumps ---- */
    std::vector<int> dir_indices;
    int n_dir_clumps = 0, n_mult_clumps = 0;
    int dir_alloc_loc = 0, dir_alloc_glb = 0;
    try {
        for(int c = 0; c < st.K_clump; c++) {
            if(st.clump_regime[c] == GRAV_REGIME_DIRECT) {
                n_dir_clumps++;
                for(int i : st.clump_members[c]) {dir_indices.push_back(i);}
            } else {
                n_mult_clumps++;
            }
        }
    } catch(...) {
        dir_alloc_loc = 1;
    }
    MPI_Allreduce(&dir_alloc_loc, &dir_alloc_glb, 1, MPI_INT, MPI_MAX, comm);
    if(dir_alloc_glb != 0) {return GRAV_REGIME_NATIVE_ABORT;}
    st.has_direct = (n_dir_clumps > 0);
    if(st.has_direct) {
        if(!build_direct_gather_plan(dir_indices, st.dir_plan, comm)) {return GRAV_REGIME_NATIVE_ABORT;}
    }

    /* ---- S1-S3: Pin t0 multipole bases & pre-allocate per-window workspaces ONCE ---- */
    const bool use_hermite = cfg.hermite_active && (cfg.hermite_type_mask != 0);
    const double dt_win_phys = eval_phys_dt(cfg, -1, cfg.ti_start, cfg.ti_end);
    for(int c = 0; c < st.K_clump; c++) {
        auto &cd = diag.clumps[c];
        cd.regime = st.clump_regime[c];
        cd.n_glob = st.clump_n_glob[c];
        if(st.clump_regime[c] == GRAV_REGIME_MULTIPOLE) {
            double xc0[3] = {0, 0, 0}, Mc = 0.0, ca = 1.0;
            if(!build_multipole_basis_collective(cfg, st.x, st.y, st.z, st.vx, st.vy, st.vz,
                                                 st.mass, st.soft, st.clump_members[c], dt_win_phys,
                                                 st.clump_basis[c], xc0, Mc, ca, comm)) {
                return GRAV_REGIME_NATIVE_ABORT;
            }
            if(!init_multipole_workspace_collective(st.clump_basis[c],
                                                    static_cast<int>(st.clump_members[c].size()),
                                                    use_hermite, st.clump_ws[c], comm)) {
                return GRAV_REGIME_NATIVE_ABORT;
            }
            if(cfg.pot_lease && cfg.pot_lease->valid) {
                if(!init_pot_workspace_collective(static_cast<int>(st.clump_members[c].size()),
                                                  use_hermite, st.clump_pot_ws[c], comm)) {
                    return GRAV_REGIME_NATIVE_ABORT;
                }
            }
            st.clump_M[c]       = Mc;
            st.clump_r_scale[c] = st.clump_basis[c].r_half_0;
            cd.l_max            = st.clump_basis[c].l_max;
            cd.n_modes          = st.clump_basis[c].n_modes;
            cd.axis_ca          = ca;
            cd.M_tot            = Mc;
            cd.x_com0[0]        = xc0[0]; cd.x_com0[1] = xc0[1]; cd.x_com0[2] = xc0[2];
            cd.r_half_0         = st.clump_basis[c].r_half_0;
            cd.eps_med          = st.clump_basis[c].eps_med;
            cd.R_0              = st.clump_basis[c].R_0;
            cd.R_31             = st.clump_basis[c].R_31;
            diag.M_tot_all     += Mc;
        } else {
            double mc_loc = 0.0, mc_glb = 0.0;
            for(int i : st.clump_members[c]) {mc_loc += st.mass[i];}
            MPI_Allreduce(&mc_loc, &mc_glb, 1, MPI_DOUBLE, MPI_SUM, comm);
            st.clump_M[c]  = mc_glb;
            cd.M_tot       = mc_glb;
            diag.M_tot_all += mc_glb;
        }
    }
    diag.n_clumps = st.K_clump;

    /* ---- S4: Force-only evaluation at t0 -> Delta_a_anchor(t0) ---- */
    if(!eval_full_system_gravity(st, cfg.t_phys_start, false, use_hermite, dt_win_phys,
                                 st.ax, st.ay, st.az,
                                 use_hermite ? &st.jx : nullptr,
                                 use_hermite ? &st.jy : nullptr,
                                 use_hermite ? &st.jz : nullptr,
                                 cfg.single_star_binary ? &st.com_ax : nullptr,
                                 cfg.single_star_binary ? &st.com_ay : nullptr,
                                 cfg.single_star_binary ? &st.com_az : nullptr)) {
        diag.r31_rejects    = st.r31_rejects;
        diag.sep_rejects    = st.sep_rejects;
        diag.excise_rejects = st.excise_rejects;
        diag.ood_rejects    = st.ood_rejects;
        return GRAV_REGIME_NATIVE_ABORT;
    }
    diag.E_self_0 = st.last_U_total;

    if(!cfg.zero_anchor_pure_self) {
        for(int i = 0; i < st.n_loc; i++) {
            double a_cor0[3] = {0.0, 0.0, 0.0};
            if(cfg.box_shearing) {
                const double u0[3] = {st.vx[i], st.vy[i], st.vz[i]};
                const double dt_prev = in.dt_prev_phys ? in.dt_prev_phys[i] : 0.0;
                const double a_nc0[3] = {
                    st.ax[i] + st.ax_nongrav0[i],
                    st.ay[i] + st.ay_nongrav0[i],
                    st.az[i] + st.az_nongrav0[i]
                };
                eval_boris_coriolis(cfg, u0, a_nc0, dt_prev, a_cor0);
            }
            st.anc_x[i] = in.ax_nat0[i] - (st.ax[i] + a_cor0[0]);
            st.anc_y[i] = in.ay_nat0[i] - (st.ay[i] + a_cor0[1]);
            st.anc_z[i] = in.az_nat0[i] - (st.az[i] + a_cor0[2]);
            /* For SINGLE_STAR_TIMESTEPPING super-timestepped binaries (super_flag >= 2), anchor
             * COM_GravAccel separately to exact native COM_GravAccel(t0) (or analytic companion-subtracted
             * GravAccel(t0) matching gravtree.cc:1619) so companion attraction NEVER leaks into COM kicks
             * even when the partner lives on another rank or outside the cohort. */
            if(cfg.single_star_binary && st.super_flag[i] >= 2) {
                double ac0[3] = {in.ax_nat0[i], in.ay_nat0[i], in.az_nat0[i]};
                if(in.ax_com0 && in.ay_com0 && in.az_com0) {
                    ac0[0] = in.ax_com0[i];
                    ac0[1] = in.ay_com0[i];
                    ac0[2] = in.az_com0[i];
                } else {
                    double cdx[3] = {0.0, 0.0, 0.0}, mc = 0.0, hs = st.soft[i];
                    if(st.has_comp_input && st.comp_mass[i] > 0.0) {
                        cdx[0] = st.comp_dx[i]; cdx[1] = st.comp_dy[i]; cdx[2] = st.comp_dz[i];
                        mc = st.comp_mass[i];
                    } else if(st.partner_loc[i] >= 0) {
                        const int p = st.partner_loc[i];
                        cdx[0] = periodic_wrap_delta(st.x[p] - st.x[i], cfg.BoxSize, cfg.periodic);
                        cdx[1] = periodic_wrap_delta(st.y[p] - st.y[i], cfg.BoxSize, cfg.periodic);
                        cdx[2] = periodic_wrap_delta(st.z[p] - st.z[i], cfg.BoxSize, cfg.periodic);
                        mc = st.mass[p];
                        hs = std::max(st.soft[i], st.soft[p]);
                    }
                    const double dr = std::sqrt(cdx[0] * cdx[0] + cdx[1] * cdx[1] + cdx[2] * cdx[2]);
                    if(dr > 0.0 && mc > 0.0) {
                        const double fac = mc * native_kernel_grav_force(dr, hs) * cfg.G;
                        ac0[0] -= cdx[0] * fac;
                        ac0[1] -= cdx[1] * fac;
                        ac0[2] -= cdx[2] * fac;
                    }
                }
                double a_cor_com0[3] = {0.0, 0.0, 0.0};
                if(cfg.box_shearing) {
                    const double u0[3] = {st.vx[i], st.vy[i], st.vz[i]};
                    const double dt_prev = in.dt_prev_phys ? in.dt_prev_phys[i] : 0.0;
                    const double a_nc0[3] = {
                        st.com_ax[i] + st.ax_nongrav0[i],
                        st.com_ay[i] + st.ay_nongrav0[i],
                        st.com_az[i] + st.az_nongrav0[i]
                    };
                    eval_boris_coriolis(cfg, u0, a_nc0, dt_prev, a_cor_com0);
                }
                st.com_anc_x[i] = ac0[0] - (st.com_ax[i] + a_cor_com0[0]);
                st.com_anc_y[i] = ac0[1] - (st.com_ay[i] + a_cor_com0[1]);
                st.com_anc_z[i] = ac0[2] - (st.com_az[i] + a_cor_com0[2]);
            } else {
                st.com_anc_x[i] = st.anc_x[i];
                st.com_anc_y[i] = st.anc_y[i];
                st.com_anc_z[i] = st.anc_z[i];
            }
            /* Full non-Coriolis accel at t0 now includes complete residual Delta_a_anchor */
            st.ax[i] += st.anc_x[i];
            st.ay[i] += st.anc_y[i];
            st.az[i] += st.anc_z[i];
            if(cfg.single_star_binary) {
                st.com_ax[i] += st.com_anc_x[i];
                st.com_ay[i] += st.com_anc_y[i];
                st.com_az[i] += st.com_anc_z[i];
            }
        }

        /* Fit conservative spatially-varying external potential Phi_ext,c(r) against complete
         * S4 residual st.anc (after Head::Potential is already subtracted -> zero double-counting!),
         * reducing st.anc to the tiny non-conservative residual Delta_a_anchor_res. */
        if(!fit_ext_pot_clumps_collective(st)) {
            return GRAV_REGIME_NATIVE_ABORT;
        }
        diag.ext_pot_fits_ok   = st.ext_pot_fits_ok;
        diag.ext_pot_fits_rej  = st.ext_pot_fits_rej;
        diag.ext_pot_res_ratio = st.ext_pot_res_ratio;

        /* Refresh t0 potential energy and Hermite jerk with fitted Phi_ext,c(r) */
        if(st.ext_pot_fits_ok > 0) {
            double u_ext0 = 0.0;
            std::vector<double> dum_ax(static_cast<size_t>(st.n_loc), 0.0);
            std::vector<double> dum_ay(static_cast<size_t>(st.n_loc), 0.0);
            std::vector<double> dum_az(static_cast<size_t>(st.n_loc), 0.0);
            const std::vector<int> empty_sub;
            if(!add_ext_pot_subset(st, empty_sub, true, use_hermite,
                                   dum_ax, dum_ay, dum_az,
                                   use_hermite ? &st.jx : nullptr,
                                   use_hermite ? &st.jy : nullptr,
                                   use_hermite ? &st.jz : nullptr,
                                   nullptr, nullptr, nullptr, u_ext0)) {
                diag.r31_rejects = st.r31_rejects;
                return GRAV_REGIME_NATIVE_ABORT;
            }
            diag.E_self_0 += u_ext0;
        }

        /* Secular anchor-work physical-realizability guard (rejects unmodeled dissipative anchors cleanly at t0) */
        if(cfg.enable_conservative_ext_pot) {
            double aw_loc[2] = {0.0, 0.0}, aw_glb[2] = {0.0, 0.0};
            for(int i = 0; i < st.n_loc; i++) {
                const double da = std::sqrt(st.anc_x[i] * st.anc_x[i] + st.anc_y[i] * st.anc_y[i] + st.anc_z[i] * st.anc_z[i]);
                const double v2 = st.vx[i] * st.vx[i] + st.vy[i] * st.vy[i] + st.vz[i] * st.vz[i];
                aw_loc[0] += st.mass[i] * da * std::sqrt(v2);
                aw_loc[1] += 0.5 * st.mass[i] * v2;
            }
            MPI_Allreduce(aw_loc, aw_glb, 2, MPI_DOUBLE, MPI_SUM, comm);
            if(aw_glb[1] > 0.0 && (aw_glb[0] * dt_win_phys) / (2.0 * aw_glb[1]) > 0.25) {
                st.anc_work_rejects++;
                diag.anc_work_rejects = st.anc_work_rejects;
                return GRAV_REGIME_NATIVE_ABORT;
            }
        }
    }

    /* Apply PM opening kick ONCE at t0 iff pm_synced_at_t0 (NEVER apply dtk_pm_close!) */
    if(cfg.pm_desc.pm_synced_at_t0 && cfg.pm_desc.dtk_pm_open != 0.0 &&
       in.ax_pm0 && in.ay_pm0 && in.az_pm0) {
        const double dkp = cfg.pm_desc.dtk_pm_open;
        for(int i = 0; i < st.n_loc; i++) {
            const double mf = (st.mass_new[i] > 0.0) ? (st.mass_pred[i] / st.mass_new[i]) : 1.0;
            st.vx[i] += (mf * dkp) * in.ax_pm0[i];
            st.vy[i] += (mf * dkp) * in.ay_pm0[i];
            st.vz[i] += (mf * dkp) * in.az_pm0[i];
        }
    }

    /* ---- M-Loop: Uniform Symplectic KDK / Hermite OR Operator-Consistent Gravitational BRIDGE ---- */
    const int cap = std::max(1, cfg.bridge_outer_cap);
    int64_t h_outer = (M_tot > cap) ? std::max<int64_t>(h_finest, cfg.dti_l1 / cap) : std::min(h_finest, cfg.dti_l1);
    int64_t M_outer = std::max<int64_t>(1LL, cfg.dti_l1 / h_outer);

    /* Determine whether BRIDGE split is active at level 0 */
    std::vector<int> slow_idx, fast_idx;
    bool use_bridge = false;
    BridgeFastSolver fast_solver;
    if(M_tot > cap && cfg.bridge_max_depth >= 1) {
        int bsplit_loc = 0, bsplit_glb = 0;
        try {
            for(int i = 0; i < st.n_loc; i++) {
                const int64_t dti_i = (st.timebin[i] >= 0 && st.timebin[i] < 62) ? (1LL << st.timebin[i]) : cfg.dti_l1;
                if(dti_i < h_outer) {fast_idx.push_back(i);}
                else                {slow_idx.push_back(i);}
            }
        } catch(...) {
            bsplit_loc = 1;
        }
        MPI_Allreduce(&bsplit_loc, &bsplit_glb, 1, MPI_INT, MPI_MAX, comm);
        if(bsplit_glb != 0) {return GRAV_REGIME_NATIVE_ABORT;}
        long long sc_loc[3] = {static_cast<long long>(fast_idx.size()), static_cast<long long>(slow_idx.size()), 0LL};
        long long sc_glb[3] = {0, 0, 0};
        if(cfg.single_star_binary) {
            for(int i : fast_idx) {if(st.super_flag[i] >= 2) {sc_loc[2] = 1LL; break;}}
            for(int i : slow_idx) {if(st.super_flag[i] >= 2) {sc_loc[2] = 1LL; break;}}
        }
        MPI_Allreduce(sc_loc, sc_glb, 3, MPI_LONG_LONG, MPI_SUM, comm);
        if(sc_glb[0] > 0 && sc_glb[1] > 0 && sc_glb[2] == 0) {
            if(!init_bridge_fast_solver(st, fast_idx, sc_glb[0], dt_win_phys, fast_solver)) {
                return GRAV_REGIME_NATIVE_ABORT;
            }
            use_bridge = true;
            diag.bridge_depth_used = 1;
        }
    }
    if(!use_bridge) {
        /* Never advance fast particles at coarse h_outer > h_finest when BRIDGE is inactive
         * (e.g. binary super-stepping active, empty slow/fast split, or bridge_max_depth == 0). */
        h_outer = std::min(h_finest, cfg.dti_l1);
        M_outer = M_tot;
        if(M_outer > cap) {
            return GRAV_REGIME_NATIVE_ABORT;
        }
    }

    bool rollout_ok = true;
    std::vector<double> ax_ff, ay_ff, az_ff;
    if(use_bridge) {
        rollout_ok = eval_bridge_fast_gravity(st, fast_solver, cfg.t_phys_start, ax_ff, ay_ff, az_ff);
    }

    for(int64_t m = 0; m < M_outer && rollout_ok; m++) {
        if(cfg.inject_err_rank == my_rank && cfg.inject_err_step == static_cast<int>(m + 1)) {
            rollout_ok = false;
        }
        int step_ok_loc = rollout_ok ? 1 : 0, step_ok_glb = 0;
        MPI_Allreduce(&step_ok_loc, &step_ok_glb, 1, MPI_INT, MPI_LAND, comm);
        if(!step_ok_glb) {rollout_ok = false; break;}

        const int64_t ta  = cfg.ti_start + m * h_outer;
        const int64_t tb  = (m == M_outer - 1) ? cfg.ti_end : (ta + h_outer);
        const int64_t tm  = ta + (tb - ta) / 2;
        const double dt_s_glb = eval_phys_dt(cfg, -1, ta, tb);

        if(use_bridge) {
            /* Outer opening half-kick: S gets a_all, F gets a_all - a_FF (exact cancellation!) */
            for(int i : slow_idx) {
                const double dk1  = eval_gravkick(cfg, i, ta, tm);
                const double dt_s = eval_phys_dt(cfg, i, ta, tb);
                double a_cor[3] = {0, 0, 0};
                if(cfg.box_shearing) {
                    const double u[3]   = {st.vx[i], st.vy[i], st.vz[i]};
                    const double anc[3] = {st.ax[i] + st.ax_nongrav0[i], st.ay[i] + st.ay_nongrav0[i], st.az[i] + st.az_nongrav0[i]};
                    eval_boris_coriolis(cfg, u, anc, dt_s, a_cor);
                }
                double dv_ng[3] = {0, 0, 0};
                if(cfg.hooks.eval_nongrav_gas_kick) {
                    cfg.hooks.eval_nongrav_gas_kick(cfg.hooks.user_ctx, i, ta, tm, dv_ng);
                }
                const double mf = (st.mass_new[i] > 0.0) ? (st.mass_pred[i] / st.mass_new[i]) : 1.0;
                const double k1 = mf * dk1;
                st.vx[i] += k1 * (st.ax[i] + a_cor[0]) + dv_ng[0];
                st.vy[i] += k1 * (st.ay[i] + a_cor[1]) + dv_ng[1];
                st.vz[i] += k1 * (st.az[i] + a_cor[2]) + dv_ng[2];
            }
            for(int i : fast_idx) {
                const double dk1  = eval_gravkick(cfg, i, ta, tm);
                const double dt_s = eval_phys_dt(cfg, i, ta, tb);
                const double asx = st.ax[i] - ax_ff[i];
                const double asy = st.ay[i] - ay_ff[i];
                const double asz = st.az[i] - az_ff[i];
                double a_cor[3] = {0, 0, 0};
                if(cfg.box_shearing) {
                    const double u[3]   = {st.vx[i], st.vy[i], st.vz[i]};
                    const double anc[3] = {st.ax[i] + st.ax_nongrav0[i], st.ay[i] + st.ay_nongrav0[i], st.az[i] + st.az_nongrav0[i]};
                    eval_boris_coriolis(cfg, u, anc, dt_s, a_cor);
                }
                double dv_ng[3] = {0, 0, 0};
                if(cfg.hooks.eval_nongrav_gas_kick) {
                    cfg.hooks.eval_nongrav_gas_kick(cfg.hooks.user_ctx, i, ta, tm, dv_ng);
                }
                const double mf = (st.mass_new[i] > 0.0) ? (st.mass_pred[i] / st.mass_new[i]) : 1.0;
                const double k1 = mf * dk1;
                st.vx[i] += k1 * (asx + a_cor[0]) + dv_ng[0];
                st.vy[i] += k1 * (asy + a_cor[1]) + dv_ng[1];
                st.vz[i] += k1 * (asz + a_cor[2]) + dv_ng[2];
            }

            /* Slow drift + Fast recursive BRIDGE inner sub-stepping */
            for(int i : slow_idx) {
                const double dd = eval_drift(cfg, i, ta, tb);
                st.x[i] = periodic_wrap_pos(st.x[i] + dd * st.vx[i], cfg.BoxSize, cfg.periodic);
                st.y[i] = periodic_wrap_pos(st.y[i] + dd * st.vy[i], cfg.BoxSize, cfg.periodic);
                st.z[i] = periodic_wrap_pos(st.z[i] + dd * st.vz[i], cfg.BoxSize, cfg.periodic);
            }
            if(!advance_bridge_fast_recursive(st, fast_solver, ta, tb, 1, diag.bridge_depth_used)) {
                rollout_ok = false;
                break;
            }

            /* Re-evaluate full-system gravity and fast-only gravity at tb */
            const double t_b = cfg.t_phys_start + eval_phys_dt(cfg, -1, cfg.ti_start, tb);
            if(!eval_full_system_gravity(st, t_b, true, use_hermite, dt_s_glb,
                                         st.ax, st.ay, st.az,
                                         use_hermite ? &st.jx : nullptr,
                                         use_hermite ? &st.jy : nullptr,
                                         use_hermite ? &st.jz : nullptr,
                                         cfg.single_star_binary ? &st.com_ax : nullptr,
                                         cfg.single_star_binary ? &st.com_ay : nullptr,
                                         cfg.single_star_binary ? &st.com_az : nullptr)) {
                rollout_ok = false;
                break;
            }
            if(!eval_bridge_fast_gravity(st, fast_solver, t_b, ax_ff, ay_ff, az_ff)) {
                rollout_ok = false;
                break;
            }

            /* Outer closing half-kick */
            for(int i : slow_idx) {
                const double dk2  = eval_gravkick(cfg, i, tm, tb);
                const double dt_s = eval_phys_dt(cfg, i, ta, tb);
                double a_cor[3] = {0, 0, 0};
                if(cfg.box_shearing) {
                    const double u[3]   = {st.vx[i], st.vy[i], st.vz[i]};
                    const double anc[3] = {st.ax[i] + st.ax_nongrav0[i], st.ay[i] + st.ay_nongrav0[i], st.az[i] + st.az_nongrav0[i]};
                    eval_boris_coriolis(cfg, u, anc, dt_s, a_cor);
                }
                double dv_ng[3] = {0, 0, 0};
                if(cfg.hooks.eval_nongrav_gas_kick) {
                    cfg.hooks.eval_nongrav_gas_kick(cfg.hooks.user_ctx, i, tm, tb, dv_ng);
                }
                const double mf = (st.mass_new[i] > 0.0) ? (st.mass_pred[i] / st.mass_new[i]) : 1.0;
                const double k2 = mf * dk2;
                st.vx[i] += k2 * (st.ax[i] + a_cor[0]) + dv_ng[0];
                st.vy[i] += k2 * (st.ay[i] + a_cor[1]) + dv_ng[1];
                st.vz[i] += k2 * (st.az[i] + a_cor[2]) + dv_ng[2];
            }
            for(int i : fast_idx) {
                const double dk2  = eval_gravkick(cfg, i, tm, tb);
                const double dt_s = eval_phys_dt(cfg, i, ta, tb);
                const double asx = st.ax[i] - ax_ff[i];
                const double asy = st.ay[i] - ay_ff[i];
                const double asz = st.az[i] - az_ff[i];
                double a_cor[3] = {0, 0, 0};
                if(cfg.box_shearing) {
                    const double u[3]   = {st.vx[i], st.vy[i], st.vz[i]};
                    const double anc[3] = {st.ax[i] + st.ax_nongrav0[i], st.ay[i] + st.ay_nongrav0[i], st.az[i] + st.az_nongrav0[i]};
                    eval_boris_coriolis(cfg, u, anc, dt_s, a_cor);
                }
                double dv_ng[3] = {0, 0, 0};
                if(cfg.hooks.eval_nongrav_gas_kick) {
                    cfg.hooks.eval_nongrav_gas_kick(cfg.hooks.user_ctx, i, tm, tb, dv_ng);
                }
                const double mf = (st.mass_new[i] > 0.0) ? (st.mass_pred[i] / st.mass_new[i]) : 1.0;
                const double k2 = mf * dk2;
                st.vx[i] += k2 * (asx + a_cor[0]) + dv_ng[0];
                st.vy[i] += k2 * (asy + a_cor[1]) + dv_ng[1];
                st.vz[i] += k2 * (asz + a_cor[2]) + dv_ng[2];
            }
        } else {
            /* Uniform KDK (with Hermite P(EC) for Hermite-type particles and binary sub-cycling) */
            std::vector<double> hx0, hy0, hz0, hvx0, hvy0, hvz0, hax0, hay0, haz0, hjx0, hjy0, hjz0;
            std::vector<uint8_t> bin_done;
            int step_alloc_loc = 0, step_alloc_glb = 0;
            try {
                if(use_hermite) {
                    hx0 = st.x; hy0 = st.y; hz0 = st.z;
                    hvx0 = st.vx; hvy0 = st.vy; hvz0 = st.vz;
                    hax0 = st.ax; hay0 = st.ay; haz0 = st.az;
                    hjx0 = st.jx; hjy0 = st.jy; hjz0 = st.jz;
                }
                bin_done.assign(static_cast<size_t>(st.n_loc), 0u);
            } catch(...) {
                step_alloc_loc = 1;
            }
            MPI_Allreduce(&step_alloc_loc, &step_alloc_glb, 1, MPI_INT, MPI_MAX, comm);
            if(step_alloc_glb != 0) {rollout_ok = false; break;}

            /* Opening half-kick + Drift (or Hermite Predictor / Adaptive Hermite Binary Super-Step) */
            int bin_err_loc = 0, bin_err_glb = 0;
            for(int i = 0; i < st.n_loc; i++) {
                const double dk1  = eval_gravkick(cfg, i, ta, tm);
                const double dd   = eval_drift(cfg, i, ta, tb);
                const double dt_s = eval_phys_dt(cfg, i, ta, tb);
                const bool is_herm = use_hermite && (((1 << st.ptype[i]) & cfg.hermite_type_mask) != 0);
                if(is_herm) {
                    /* 4th-order Hermite predictor */
                    const double h = dd;
                    const double h2 = 0.5 * h * h;
                    const double h3 = (1.0 / 6.0) * h * h * h;
                    st.x[i]  = periodic_wrap_pos(hx0[i] + h * hvx0[i] + h2 * hax0[i] + h3 * hjx0[i], cfg.BoxSize, cfg.periodic);
                    st.y[i]  = periodic_wrap_pos(hy0[i] + h * hvy0[i] + h2 * hay0[i] + h3 * hjy0[i], cfg.BoxSize, cfg.periodic);
                    st.z[i]  = periodic_wrap_pos(hz0[i] + h * hvz0[i] + h2 * haz0[i] + h3 * hjz0[i], cfg.BoxSize, cfg.periodic);
                    st.vx[i] = hvx0[i] + h * hax0[i] + h2 * hjx0[i];
                    st.vy[i] = hvy0[i] + h * hay0[i] + h2 * hjy0[i];
                    st.vz[i] = hvz0[i] + h * haz0[i] + h2 * hjz0[i];
                    continue;
                }
                const bool is_bin = cfg.single_star_binary && (st.super_flag[i] >= 2);
                if(is_bin) {
                    if(cfg.hooks.eval_binary_superstep || st.has_comp_input) {
                        const double mf_i = (st.mass_new[i] > 0.0) ? (st.mass_pred[i] / st.mass_new[i]) : 1.0;
                        st.vx[i] += (mf_i * dk1) * st.com_ax[i];
                        st.vy[i] += (mf_i * dk1) * st.com_ay[i];
                        st.vz[i] += (mf_i * dk1) * st.com_az[i];
                        double cdx[3] = {st.comp_dx[i], st.comp_dy[i], st.comp_dz[i]};
                        double cdv[3] = {st.comp_dvx[i], st.comp_dvy[i], st.comp_dvz[i]};
                        const double cdx_vel_pre_x = cdv[0];
                        const double cdx_vel_pre_y = cdv[1];
                        const double cdx_vel_pre_z = cdv[2];
                        double ddx[3] = {0, 0, 0}, dkv[3] = {0, 0, 0};
                        bool bok = true;
                        if(cfg.hooks.eval_binary_superstep) {
                            cfg.hooks.eval_binary_superstep(cfg.hooks.user_ctx, i, dt_s, cdx, cdv, ddx, dkv);
                            for(int k = 0; k < 3; k++) {
                                if(!std::isfinite(cdx[k]) || !std::isfinite(cdv[k]) ||
                                   !std::isfinite(ddx[k]) || !std::isfinite(dkv[k])) {bok = false;}
                            }
                        } else {
                            bok = hermite_binary_superstep_builtin(cfg.G, st.mass[i], st.comp_mass[i],
                                                                   st.soft[i], dt_s, cdx, cdv, ddx, dkv);
                        }
                        if(!bok) {bin_err_loc = 1; break;}
                        st.comp_dx[i]  = cdx[0]; st.comp_dy[i]  = cdx[1]; st.comp_dz[i]  = cdx[2];
                        st.comp_dvx[i] = cdv[0]; st.comp_dvy[i] = cdv[1]; st.comp_dvz[i] = cdv[2];
                        /* Match native timestep_functions.h:1251-1259: drift COM_Vel = Vel + (m_comp/M_tot)*comp_dv,
                         * then apply binary drift_dx and kick_dv! */
                        const double mtot_b = st.mass[i] + st.comp_mass[i];
                        const double f_comp = (mtot_b > 0.0) ? (st.comp_mass[i] / mtot_b) : 0.0;
                        const double vcom_x = st.vx[i] + f_comp * cdx_vel_pre_x;
                        const double vcom_y = st.vy[i] + f_comp * cdx_vel_pre_y;
                        const double vcom_z = st.vz[i] + f_comp * cdx_vel_pre_z;
                        st.x[i]  = periodic_wrap_pos(st.x[i] + dd * vcom_x + ddx[0], cfg.BoxSize, cfg.periodic);
                        st.y[i]  = periodic_wrap_pos(st.y[i] + dd * vcom_y + ddx[1], cfg.BoxSize, cfg.periodic);
                        st.z[i]  = periodic_wrap_pos(st.z[i] + dd * vcom_z + ddx[2], cfg.BoxSize, cfg.periodic);
                        st.vx[i] += dkv[0];
                        st.vy[i] += dkv[1];
                        st.vz[i] += dkv[2];
                        continue;
                    }
                    if(st.partner_loc[i] >= 0) {
                        if(bin_done[i]) {continue;}
                        const int j = st.partner_loc[i];
                        bin_done[i] = 1u; bin_done[j] = 1u;
                        const double dk1_j = eval_gravkick(cfg, j, ta, tm);
                        const double mf_i = (st.mass_new[i] > 0.0) ? (st.mass_pred[i] / st.mass_new[i]) : 1.0;
                        const double mf_j = (st.mass_new[j] > 0.0) ? (st.mass_pred[j] / st.mass_new[j]) : 1.0;
                        st.vx[i] += (mf_i * dk1)   * st.com_ax[i];
                        st.vy[i] += (mf_i * dk1)   * st.com_ay[i];
                        st.vz[i] += (mf_i * dk1)   * st.com_az[i];
                        st.vx[j] += (mf_j * dk1_j) * st.com_ax[j];
                        st.vy[j] += (mf_j * dk1_j) * st.com_ay[j];
                        st.vz[j] += (mf_j * dk1_j) * st.com_az[j];
                        if(!subcycle_binary_pair_drift(cfg, st, i, j, dd, dt_s)) {bin_err_loc = 1; break;}
                        continue;
                    }
                }
                double a_cor[3] = {0, 0, 0};
                if(cfg.box_shearing) {
                    const double u[3]   = {st.vx[i], st.vy[i], st.vz[i]};
                    const double anc[3] = {st.ax[i] + st.ax_nongrav0[i], st.ay[i] + st.ay_nongrav0[i], st.az[i] + st.az_nongrav0[i]};
                    eval_boris_coriolis(cfg, u, anc, dt_s, a_cor);
                }
                double dv_ng[3] = {0, 0, 0};
                if(cfg.hooks.eval_nongrav_gas_kick) {
                    cfg.hooks.eval_nongrav_gas_kick(cfg.hooks.user_ctx, i, ta, tm, dv_ng);
                }
                const double mf = (st.mass_new[i] > 0.0) ? (st.mass_pred[i] / st.mass_new[i]) : 1.0;
                const double k1 = mf * dk1;
                st.vx[i] += k1 * (st.ax[i] + a_cor[0]) + dv_ng[0];
                st.vy[i] += k1 * (st.ay[i] + a_cor[1]) + dv_ng[1];
                st.vz[i] += k1 * (st.az[i] + a_cor[2]) + dv_ng[2];
                st.x[i]   = periodic_wrap_pos(st.x[i] + dd * st.vx[i], cfg.BoxSize, cfg.periodic);
                st.y[i]   = periodic_wrap_pos(st.y[i] + dd * st.vy[i], cfg.BoxSize, cfg.periodic);
                st.z[i]   = periodic_wrap_pos(st.z[i] + dd * st.vz[i], cfg.BoxSize, cfg.periodic);
            }
            MPI_Allreduce(&bin_err_loc, &bin_err_glb, 1, MPI_INT, MPI_MAX, comm);
            if(bin_err_glb != 0) {rollout_ok = false; break;}

            /* Force (+ Jerk) evaluation at tb */
            const double t_b = cfg.t_phys_start + eval_phys_dt(cfg, -1, cfg.ti_start, tb);
            if(!eval_full_system_gravity(st, t_b, true, use_hermite, dt_s_glb,
                                         st.ax, st.ay, st.az,
                                         use_hermite ? &st.jx : nullptr,
                                         use_hermite ? &st.jy : nullptr,
                                         use_hermite ? &st.jz : nullptr,
                                         cfg.single_star_binary ? &st.com_ax : nullptr,
                                         cfg.single_star_binary ? &st.com_ay : nullptr,
                                         cfg.single_star_binary ? &st.com_az : nullptr)) {
                rollout_ok = false;
                break;
            }

            /* Closing half-kick (or Hermite Corrector) */
            for(int i = 0; i < st.n_loc; i++) {
                const bool is_herm = use_hermite && (((1 << st.ptype[i]) & cfg.hermite_type_mask) != 0);
                if(is_herm) {
                    const double h  = eval_drift(cfg, i, ta, tb);
                    const double h2 = (1.0 / 12.0) * h * h;
                    const double vx1 = hvx0[i] + 0.5 * h * (hax0[i] + st.ax[i]) + h2 * (hjx0[i] - st.jx[i]);
                    const double vy1 = hvy0[i] + 0.5 * h * (hay0[i] + st.ay[i]) + h2 * (hjy0[i] - st.jy[i]);
                    const double vz1 = hvz0[i] + 0.5 * h * (haz0[i] + st.az[i]) + h2 * (hjz0[i] - st.jz[i]);
                    st.x[i]  = periodic_wrap_pos(hx0[i] + 0.5 * h * (hvx0[i] + vx1) + h2 * (hax0[i] - st.ax[i]), cfg.BoxSize, cfg.periodic);
                    st.y[i]  = periodic_wrap_pos(hy0[i] + 0.5 * h * (hvy0[i] + vy1) + h2 * (hay0[i] - st.ay[i]), cfg.BoxSize, cfg.periodic);
                    st.z[i]  = periodic_wrap_pos(hz0[i] + 0.5 * h * (hvz0[i] + vz1) + h2 * (haz0[i] - st.az[i]), cfg.BoxSize, cfg.periodic);
                    st.vx[i] = vx1; st.vy[i] = vy1; st.vz[i] = vz1;
                    continue;
                }
                const double dk2  = eval_gravkick(cfg, i, tm, tb);
                const bool is_bin = cfg.single_star_binary && (st.super_flag[i] >= 2) &&
                                    (cfg.hooks.eval_binary_superstep || st.has_comp_input || st.partner_loc[i] >= 0);
                if(is_bin) {
                    const double mf = (st.mass_new[i] > 0.0) ? (st.mass_pred[i] / st.mass_new[i]) : 1.0;
                    st.vx[i] += (mf * dk2) * st.com_ax[i];
                    st.vy[i] += (mf * dk2) * st.com_ay[i];
                    st.vz[i] += (mf * dk2) * st.com_az[i];
                    continue;
                }
                const double dt_s = eval_phys_dt(cfg, i, ta, tb);
                double a_cor[3] = {0, 0, 0};
                if(cfg.box_shearing) {
                    const double u[3]   = {st.vx[i], st.vy[i], st.vz[i]};
                    const double anc[3] = {st.ax[i] + st.ax_nongrav0[i], st.ay[i] + st.ay_nongrav0[i], st.az[i] + st.az_nongrav0[i]};
                    eval_boris_coriolis(cfg, u, anc, dt_s, a_cor);
                }
                double dv_ng[3] = {0, 0, 0};
                if(cfg.hooks.eval_nongrav_gas_kick) {
                    cfg.hooks.eval_nongrav_gas_kick(cfg.hooks.user_ctx, i, tm, tb, dv_ng);
                }
                const double mf = (st.mass_new[i] > 0.0) ? (st.mass_pred[i] / st.mass_new[i]) : 1.0;
                const double k2 = mf * dk2;
                st.vx[i] += k2 * (st.ax[i] + a_cor[0]) + dv_ng[0];
                st.vy[i] += k2 * (st.ay[i] + a_cor[1]) + dv_ng[1];
                st.vz[i] += k2 * (st.az[i] + a_cor[2]) + dv_ng[2];
            }
        }
    }

    /* ---- S5: Unconditional Post-Final-Drift Closing-Kick Inversion & Collective Verification ---- */
    std::vector<double> v_pre_x, v_pre_y, v_pre_z;
    std::vector<double> a_grav_end_x, a_grav_end_y, a_grav_end_z;

    long long err_end_loc = rollout_ok ? 0LL : 1LL;
    uint64_t boris_det_loc = 0;

    if(rollout_ok) {
        try {
            v_pre_x.assign(static_cast<size_t>(st.n_loc), 0.0);
            v_pre_y.assign(static_cast<size_t>(st.n_loc), 0.0);
            v_pre_z.assign(static_cast<size_t>(st.n_loc), 0.0);
            a_grav_end_x.assign(static_cast<size_t>(st.n_loc), 0.0);
            a_grav_end_y.assign(static_cast<size_t>(st.n_loc), 0.0);
            a_grav_end_z.assign(static_cast<size_t>(st.n_loc), 0.0);
        } catch(...) {
            err_end_loc = 1LL;
        }
    }

    if(rollout_ok && err_end_loc == 0LL) {
        const int64_t ti_macro_mid = cfg.ti_start + cfg.dti_l1 / 2;

        for(int i = 0; i < st.n_loc; i++) {
            const double dk_macro_close = eval_gravkick(cfg, i, ti_macro_mid, cfg.ti_end);
            const double dt_l1_phys     = eval_phys_dt(cfg, i, cfg.ti_start, cfg.ti_end);
            const double mf = (st.mass_new[i] > 0.0) ? (st.mass_pred[i] / st.mass_new[i]) : 1.0;
            const double k_eff = mf * dk_macro_close;
            double dv_ng_close[3] = {0.0, 0.0, 0.0};
            if(cfg.hooks.eval_nongrav_gas_kick) {
                cfg.hooks.eval_nongrav_gas_kick(cfg.hooks.user_ctx, i, ti_macro_mid, cfg.ti_end, dv_ng_close);
            }
            const double w[3]   = {st.vx[i], st.vy[i], st.vz[i]};
            /* Match kick_functions.h:666: for SINGLE_STAR_TIMESTEPPING super-timestepped binaries
             * (super_flag >= 2), the native closing kick applies COM_GravAccel, NOT full GravAccel! */
            const bool is_bin_close = cfg.single_star_binary && (st.super_flag[i] >= 2);
            const double agr_close[3] = {
                is_bin_close ? st.com_ax[i] : st.ax[i],
                is_bin_close ? st.com_ay[i] : st.ay[i],
                is_bin_close ? st.com_az[i] : st.az[i]
            };
            const double ang[3] = {st.ax_nongrav0[i], st.ay_nongrav0[i], st.az_nongrav0[i]};

            if(cfg.box_shearing) {
                double u_pre[3] = {0, 0, 0};
                double det = 0.0;
                if(!invert_boris_closing_kick(w, agr_close, ang, dv_ng_close, k_eff, dt_l1_phys,
                                              cfg.shearing_omega, cfg.shearing_phi_coord, u_pre, &det)) {
                    boris_det_loc++;
                    err_end_loc = 1LL;
                    break;
                }
                double a_cor_end[3] = {0, 0, 0};
                const double a_nc_end[3] = {agr_close[0] + ang[0], agr_close[1] + ang[1], agr_close[2] + ang[2]};
                eval_boris_coriolis(cfg, u_pre, a_nc_end, dt_l1_phys, a_cor_end);
                v_pre_x[i] = u_pre[0]; v_pre_y[i] = u_pre[1]; v_pre_z[i] = u_pre[2];
                a_grav_end_x[i] = st.ax[i] + a_cor_end[0];
                a_grav_end_y[i] = st.ay[i] + a_cor_end[1];
                a_grav_end_z[i] = st.az[i] + a_cor_end[2];
                if(is_bin_close) {
                    st.com_ax[i] += a_cor_end[0];
                    st.com_ay[i] += a_cor_end[1];
                    st.com_az[i] += a_cor_end[2];
                }
            } else {
                v_pre_x[i] = w[0] - k_eff * agr_close[0] - dv_ng_close[0];
                v_pre_y[i] = w[1] - k_eff * agr_close[1] - dv_ng_close[1];
                v_pre_z[i] = w[2] - k_eff * agr_close[2] - dv_ng_close[2];
                a_grav_end_x[i] = st.ax[i];
                a_grav_end_y[i] = st.ay[i];
                a_grav_end_z[i] = st.az[i];
            }

            if(!std::isfinite(st.x[i]) || !std::isfinite(st.y[i]) || !std::isfinite(st.z[i]) ||
               !std::isfinite(v_pre_x[i]) || !std::isfinite(v_pre_y[i]) || !std::isfinite(v_pre_z[i]) ||
               !std::isfinite(st.vx[i]) || !std::isfinite(st.vy[i]) || !std::isfinite(st.vz[i]) ||
               !std::isfinite(a_grav_end_x[i]) || !std::isfinite(a_grav_end_y[i]) || !std::isfinite(a_grav_end_z[i])) {
                err_end_loc = 1LL;
                break;
            }
        }
    }

    long long err_end_glb = 0LL;
    unsigned long long bdet_loc = static_cast<unsigned long long>(boris_det_loc), bdet_glb = 0ULL;
    MPI_Allreduce(&err_end_loc, &err_end_glb, 1, MPI_LONG_LONG, MPI_SUM, comm);
    MPI_Allreduce(&bdet_loc, &bdet_glb, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm);

    diag.E_self_1          = st.last_U_total;
    diag.max_int_com_res   = st.max_int_com_res;
    diag.r31_rejects       = st.r31_rejects;
    diag.sep_rejects       = st.sep_rejects;
    diag.excise_rejects    = st.excise_rejects;
    diag.boris_det_rejects = static_cast<uint64_t>(bdet_glb);
    diag.ood_rejects       = st.ood_rejects;
    diag.anc_work_rejects  = st.anc_work_rejects;
    diag.ext_pot_fits_ok   = st.ext_pot_fits_ok;
    diag.ext_pot_fits_rej  = st.ext_pot_fits_rej;
    diag.ext_pot_res_ratio = st.ext_pot_res_ratio;

    /* STRICT CONTRACT: Write ZERO bytes to `out` unless err_end_glb == 0! */
    if(err_end_glb != 0LL) {
        diag.regime = GRAV_REGIME_NATIVE_ABORT;
        return GRAV_REGIME_NATIVE_ABORT;
    }

    for(int i = 0; i < st.n_loc; i++) {
        if(out.x_t1) {out.x_t1[i] = st.x[i];}
        if(out.y_t1) {out.y_t1[i] = st.y[i];}
        if(out.z_t1) {out.z_t1[i] = st.z[i];}
        if(out.v_pre_x) {out.v_pre_x[i] = v_pre_x[i];}
        if(out.v_pre_y) {out.v_pre_y[i] = v_pre_y[i];}
        if(out.v_pre_z) {out.v_pre_z[i] = v_pre_z[i];}
        if(out.v_roll_x) {out.v_roll_x[i] = st.vx[i];}
        if(out.v_roll_y) {out.v_roll_y[i] = st.vy[i];}
        if(out.v_roll_z) {out.v_roll_z[i] = st.vz[i];}
        if(out.a_grav_x) {out.a_grav_x[i] = a_grav_end_x[i];}
        if(out.a_grav_y) {out.a_grav_y[i] = a_grav_end_y[i];}
        if(out.a_grav_z) {out.a_grav_z[i] = a_grav_end_z[i];}
        if(out.jerk_x) {out.jerk_x[i] = st.jx[i];}
        if(out.jerk_y) {out.jerk_y[i] = st.jy[i];}
        if(out.jerk_z) {out.jerk_z[i] = st.jz[i];}
        if(out.com_grav_x) {out.com_grav_x[i] = st.com_ax[i];}
        if(out.com_grav_y) {out.com_grav_y[i] = st.com_ay[i];}
        if(out.com_grav_z) {out.com_grav_z[i] = st.com_az[i];}
        if(out.comp_dx1)   {out.comp_dx1[i]   = st.comp_dx[i];}
        if(out.comp_dy1)   {out.comp_dy1[i]   = st.comp_dy[i];}
        if(out.comp_dz1)   {out.comp_dz1[i]   = st.comp_dz[i];}
        if(out.comp_dvx1)  {out.comp_dvx1[i]  = st.comp_dvx[i];}
        if(out.comp_dvy1)  {out.comp_dvy1[i]  = st.comp_dvy[i];}
        if(out.comp_dvz1)  {out.comp_dvz1[i]  = st.comp_dvz[i];}
    }

    if(n_dir_clumps > 0 && n_mult_clumps > 0) {diag.regime = GRAV_REGIME_MIXED_CLUMPS;}
    else if(n_mult_clumps > 0)                {diag.regime = GRAV_REGIME_MULTIPOLE;}
    else                                      {diag.regime = GRAV_REGIME_DIRECT;}
    return diag.regime;
}

} /* namespace ml_deep_grav */
