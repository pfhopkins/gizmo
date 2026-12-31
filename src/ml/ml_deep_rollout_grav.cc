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

namespace ml_deep_grav {

namespace {

using ExecSpace = Kokkos::DefaultExecutionSpace;

/* ============================================================================
 * 1. Native Cubic-Spline Gravity & TreePM Short-Range Kernels
 *    (Matching src/mesh/kernel.h KERNEL_FUNCTION==3 and src/gravity/gravtree_force_kernel.h)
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

KOKKOS_INLINE_FUNCTION double cubic_kernel_grav_force(double r, double h)
{
    if(h <= 0.0 || r >= h) {return (r > 0.0) ? (1.0 / (r * r * r)) : 0.0;}
    const double hi  = 1.0 / h;
    const double hi3 = hi * hi * hi;
    const double u   = r * hi;
    if(u < 0.5) {
        return hi3 * ((32.0 / 3.0) + u * u * (32.0 * u - 38.4));
    }
    const double u3 = u * u * u;
    return hi3 * ((64.0 / 3.0) - 48.0 * u + 38.4 * u * u
                  - (32.0 / 3.0) * u3 - (1.0 / 15.0) / u3);
}

KOKKOS_INLINE_FUNCTION double cubic_kernel_grav_pot(double r, double h)
{
    if(h <= 0.0 || r >= h) {return (r > 0.0) ? (-1.0 / r) : 0.0;}
    const double hi = 1.0 / h;
    const double u  = r * hi;
    if(u < 0.5) {
        return hi * (-2.8 + u * u * ((16.0 / 3.0) + u * u * (6.4 * u - 9.6)));
    }
    return hi * (-3.2 + (1.0 / 15.0) / u
                 + u * u * ((32.0 / 3.0) + u * (-16.0 + u * (9.6 - (32.0 / 15.0) * u))));
}

/* -(1/r) * d[cubic_kernel_grav_force(r, h)]/dr  (matches kernel_gravity mode == 2) */
KOKKOS_INLINE_FUNCTION double cubic_kernel_grav_tidal(double r, double h)
{
    if(h <= 0.0 || r >= h) {
        if(r <= 0.0) {return 0.0;}
        const double r2 = r * r;
        return 3.0 / (r2 * r2 * r);
    }
    const double hi  = 1.0 / h;
    const double hi5 = hi * hi * hi * hi * hi;
    const double u   = r * hi;
    if(u < 0.5) {
        return hi5 * (76.8 - 96.0 * u);
    }
    const double u2 = u * u;
    const double u5 = u2 * u2 * u;
    return hi5 * (-0.2 / u5 + 48.0 / u - 76.8 + 32.0 * u);
}

/* dW/dr and -(1/r)*d[(dW/dr)/r]/dr for cubic spline (KERNEL_FUNCTION == 3, 3D KERNEL_NORM = 8/pi) */
KOKKOS_INLINE_FUNCTION void cubic_kernel_dWdr_and_deriv(double r, double h,
                                                        double &dWdr_over_r,
                                                        double &neg_invr_d_dWdr_over_r)
{
    if(h <= 0.0 || r >= h || r <= 0.0) {
        dWdr_over_r = 0.0;
        neg_invr_d_dWdr_over_r = 0.0;
        return;
    }
    constexpr double kNorm = 8.0 / M_PI;
    const double hi  = 1.0 / h;
    const double hi4 = hi * hi * hi * hi;
    const double hi5 = hi4 * hi;
    const double u   = r * hi;
    if(u < 0.5) {
        /* dW/dr = norm * hi4 * u * (18u - 12) => (dW/dr)/r = norm * hi5 * (18u - 12)
         * d[(dW/dr)/r]/dr = norm * hi5 * 18 * hi => -(1/r) d[...]/dr = -18 * norm * hi6 / r */
        dWdr_over_r = kNorm * hi5 * (18.0 * u - 12.0);
        neg_invr_d_dWdr_over_r = -18.0 * kNorm * hi5 * hi / r;
    } else {
        const double om = 1.0 - u;
        /* dW/dr = -6 * norm * hi4 * (1-u)^2 => (dW/dr)/r = -6 * norm * hi5 * (1-u)^2 / u
         * d[(1-u)^2/u]/du = (-2u(1-u) - (1-u)^2)/u^2 = -(1-u)(1+u)/u^2 */
        dWdr_over_r = -6.0 * kNorm * hi5 * (om * om) / u;
        const double df_du = 6.0 * kNorm * hi5 * om * (1.0 + u) / (u * u);
        neg_invr_d_dWdr_over_r = -(df_du * hi) / r;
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
};

static double shell_kernel_s_integrand(double s, const void *p)
{
    const auto &c = *static_cast<const ShellKernelCtx *>(p);
    const double mu  = (c.a2_b2_e2 - s * s) * c.inv_2ab;
    const double fsr = c.pm_active ? std::erfc(s * c.inv_2rs) : 1.0;
    return fsr * legendre_p(c.l, mu);
}

static double shell_kernel_mu_integrand(double mu, const void *p)
{
    const auto &c = *static_cast<const ShellKernelCtx *>(p);
    const double s2 = c.a2_b2_e2 - c.two_ab * mu;
    const double s  = std::sqrt((s2 > 0.0) ? s2 : 0.0);
    if(c.pm_active && c.rcut > 0.0 && s >= c.rcut) {return 0.0;}
    const double fsr = c.pm_active ? std::erfc(s * c.inv_2rs) : 1.0;
    return (s > 0.0) ? ((fsr / s) * legendre_p(c.l, mu)) : 0.0;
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

static inline double eval_gravkick(const GravRolloutConfig &cfg, int64_t ti_a, int64_t ti_b)
{
    if(cfg.hooks.get_gravkick_factor) {
        return cfg.hooks.get_gravkick_factor(cfg.hooks.user_ctx, ti_a, ti_b);
    }
    return static_cast<double>(ti_b - ti_a) * cfg.timebase_interval;
}

static inline double eval_drift(const GravRolloutConfig &cfg, int64_t ti_a, int64_t ti_b)
{
    if(cfg.hooks.get_drift_factor) {
        return cfg.hooks.get_drift_factor(cfg.hooks.user_ctx, ti_a, ti_b);
    }
    return static_cast<double>(ti_b - ti_a) * cfg.timebase_interval;
}

static inline double eval_phys_dt(const GravRolloutConfig &cfg, int64_t ti_a, int64_t ti_b)
{
    if(cfg.hooks.get_phys_dt) {
        return cfg.hooks.get_phys_dt(cfg.hooks.user_ctx, ti_a, ti_b);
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
    double T[kNKnotVec];
    double R_eff[kNShell];
    double inv_Reff_pow[kLMaxCap + 1][kNShell];
    double K_harm[kLMaxCap + 1][kNShell][kNShell];
};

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

    /* S3: 577-bin log-radius & log-softening histograms */
    const double log_r_span   = std::log(1.0 + r_max0 / r_reg);
    const bool   eps_has_span = (eps_min > 0.0 && eps_max > 1.01 * eps_min);
    const double log_eps_span = eps_has_span ? std::log(eps_max / eps_min) : 1.0;
    std::vector<double> h_loc(kHistTotal, 0.0), h_glb(kHistTotal, 0.0);
    for(int i : subset_idx) {
        const double rx = periodic_wrap_delta(x[i] - xc[0], cfg.BoxSize, cfg.periodic);
        const double ry = periodic_wrap_delta(y[i] - xc[1], cfg.BoxSize, cfg.periodic);
        const double rz = periodic_wrap_delta(z[i] - xc[2], cfg.BoxSize, cfg.periodic);
        const double r  = std::sqrt(rx * rx + ry * ry + rz * rz);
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
    MPI_Allreduce(h_loc.data(), h_glb.data(), kHistTotal, MPI_DOUBLE, MPI_SUM, comm);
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

    double eps_med = std::max(eps_max, 1.0e-6 * r_max0);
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
                    eps_med = eps_min * std::exp(u * log_eps_span);
                    break;
                }
                acc = nxt;
            }
        }
    }
    if(!(eps_med > 0.0) || !std::isfinite(eps_med)) {eps_med = 1.0e-6 * r_max0;}

    /* Pin R_0 > 0 and velocity-aware outer knot R_31 */
    double R_0  = std::max(0.5 * r_min_pos, 1.0e-6 * r_max0);
    const double R_31 = std::clamp(r_vb_max, 1.25 * r_max0, 2.0 * r_max0);
    if(R_0 >= 0.25 * r_max0) {R_0 = 0.1 * r_max0;}

    double R_knot[kNShell];
    R_knot[0]          = R_0;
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

    basis.R_0      = R_0;
    basis.R_31     = R_31;
    basis.r_half_0 = r_half_0;
    basis.eps_med  = eps_med;
    build_clamped_knot_vector(R_knot, basis.T, basis.R_eff);

    for(int l = 0; l <= kLMaxCap; l++) {
        for(int k = 0; k < kNShell; k++) {
            basis.inv_Reff_pow[l][k] = (l == 0) ? 1.0 : std::pow(basis.R_eff[k], -l);
        }
    }

    /* Precompute symmetric K_l^harm(R_eff[a], R_eff[b]) for l = 0..l_max */
    bool all_conv = true;
    for(int l = 0; l <= basis.l_max; l++) {
        for(int a = 0; a < kNShell; a++) {
            for(int b = a; b < kNShell; b++) {
                bool conv = true;
                const double val = compute_shell_green_kharm(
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
KOKKOS_INLINE_FUNCTION void eval_cubic_bspline_span_ders_dev(double r, int s, const double T[kNKnotVec],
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

KOKKOS_INLINE_FUNCTION bool eval_folded_c2_cubic_bspline_dev(double r, const double T[kNKnotVec],
                                                             int idx[4], double phi[4], double d1[4], double d2[4], int &n_act)
{
    if(!(r >= 0.0) || !(r == r) || r > T[34]) {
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
    int s = 33;
    if(r < T[34]) {
        int lo = 3, hi = 34;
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

/* Evaluate self-force-free, COM-Jacobian-exact multipole acceleration (and optional Hermite jerk)
 * for a subset of particles (either full clump c or BRIDGE multipole fast subset F) on ExecSpace.
 * Returns false if any particle exceeds R_31 (increments r31_rejects). */
static bool eval_multipole_subset_forces(
    const GravRolloutConfig &cfg,
    const MultipoleBasisPOD &basis,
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

    std::vector<double> q_loc(static_cast<size_t>(red_len), 0.0);
    std::vector<double> q_glb(static_cast<size_t>(red_len), 0.0);

    /* Device-backed particle and basis views (zero-copy alias on CPU HostSpace, true GPU on CUDA) */
    Kokkos::View<double*, ExecSpace> d_pos("ml_dg_m_pos", static_cast<size_t>(std::max(n_sub, 1)) * 3ULL);
    Kokkos::View<double*, ExecSpace> d_vel("ml_dg_m_vel", static_cast<size_t>(std::max(n_sub, 1)) * 3ULL);
    Kokkos::View<double*, ExecSpace> d_m("ml_dg_m_mass",  static_cast<size_t>(std::max(n_sub, 1)));
    Kokkos::View<double*, ExecSpace> d_T("ml_dg_m_T",     static_cast<size_t>(kNKnotVec));
    Kokkos::View<double*, ExecSpace> d_K("ml_dg_m_K",     static_cast<size_t>((kLMaxCap + 1) * kNShell * kNShell));
    Kokkos::View<double*, ExecSpace> d_q("ml_dg_m_q",     static_cast<size_t>(red_len));

    auto h_pos = Kokkos::create_mirror_view(d_pos);
    auto h_vel = Kokkos::create_mirror_view(d_vel);
    auto h_m   = Kokkos::create_mirror_view(d_m);
    auto h_T   = Kokkos::create_mirror_view(d_T);
    auto h_K   = Kokkos::create_mirror_view(d_K);

    for(int s = 0; s < n_sub; s++) {
        const int i = subset_idx[s];
        h_pos(3 * s + 0) = periodic_wrap_delta(x[i] - x_com[0], cfg.BoxSize, cfg.periodic);
        h_pos(3 * s + 1) = periodic_wrap_delta(y[i] - x_com[1], cfg.BoxSize, cfg.periodic);
        h_pos(3 * s + 2) = periodic_wrap_delta(z[i] - x_com[2], cfg.BoxSize, cfg.periodic);
        h_vel(3 * s + 0) = compute_jerk ? (vx[i] - v_com[0]) : 0.0;
        h_vel(3 * s + 1) = compute_jerk ? (vy[i] - v_com[1]) : 0.0;
        h_vel(3 * s + 2) = compute_jerk ? (vz[i] - v_com[2]) : 0.0;
        h_m(s)           = mass[i];
    }
    for(int k = 0; k < kNKnotVec; k++) {h_T(k) = basis.T[k];}
    for(int l = 0; l <= kLMaxCap; l++) {
        for(int k = 0; k < kNShell; k++) {
            for(int kp = 0; kp < kNShell; kp++) {
                h_K((l * kNShell + k) * kNShell + kp) = basis.K_harm[l][k][kp];
            }
        }
    }
    Kokkos::deep_copy(d_pos, h_pos);
    Kokkos::deep_copy(d_vel, h_vel);
    Kokkos::deep_copy(d_m, h_m);
    Kokkos::deep_copy(d_T, h_T);
    Kokkos::deep_copy(d_K, h_K);
    Kokkos::deep_copy(d_q, 0.0);

    const int l_max = basis.l_max;
    const double R_0 = basis.R_0;
    const double eps_med = basis.eps_med;

    /* Pass 1: Parallel moment projection on ExecSpace */
    if(n_sub > 0) {
        const double *p_pos  = d_pos.data();
        const double *p_vel  = d_vel.data();
        const double *p_m    = d_m.data();
        const double *p_T    = d_T.data();
        double *p_q          = d_q.data();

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
        auto h_q = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_q);
        for(int k = 0; k < red_len; k++) {q_loc[k] = h_q(k);}
    }

    MPI_Allreduce(q_loc.data(), q_glb.data(), red_len, MPI_DOUBLE, MPI_SUM, comm);
    if(q_glb[red_len - 1] > 0.5) {
        r31_rejects++;
        return false;
    }

    /* Pass 2: Contract Phi_tot[m, k] = sum_{k'} K_harm[l][k][k'] * q[m, k'] (and Phidot_tot) */
    Kokkos::View<double*, ExecSpace> d_Phi("ml_dg_m_Phi", static_cast<size_t>(n_coeff));
    Kokkos::View<double*, ExecSpace> d_Phidot("ml_dg_m_Phid", static_cast<size_t>(compute_jerk ? n_coeff : 1));
    auto h_Phi    = Kokkos::create_mirror_view(d_Phi);
    auto h_Phidot = Kokkos::create_mirror_view(d_Phidot);

    for(int m = 0; m < n_modes; m++) {
        const int l = mode_degree_l(m);
        const double *qm = q_glb.data() + m * kNShell;
        for(int k = 0; k < kNShell; k++) {
            double s = 0.0;
            const double *Krow = basis.K_harm[l][k];
            for(int kp = 0; kp < kNShell; kp++) {s += Krow[kp] * qm[kp];}
            h_Phi(m * kNShell + k) = s;
        }
        if(compute_jerk) {
            const double *qdm = q_glb.data() + n_coeff + m * kNShell;
            for(int k = 0; k < kNShell; k++) {
                double s = 0.0;
                const double *Krow = basis.K_harm[l][k];
                for(int kp = 0; kp < kNShell; kp++) {s += Krow[kp] * qdm[kp];}
                h_Phidot(m * kNShell + k) = s;
            }
        }
    }
    Kokkos::deep_copy(d_Phi, h_Phi);
    if(compute_jerk) {Kokkos::deep_copy(d_Phidot, h_Phidot);}

    /* Pass 3: Parallel self-force-free raw force (+ full material-derivative Hermite jerk) on ExecSpace */
    double com_loc[8] = {0, 0, 0, 0, 0, 0, 0, 0}; /* [Fcom[3], U_self, Jcom[3], a2_sum] */
    double com_glb[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    Kokkos::View<double*, ExecSpace> d_araw("ml_dg_m_araw", static_cast<size_t>(std::max(n_sub, 1)) * 3ULL);
    Kokkos::View<double*, ExecSpace> d_jraw("ml_dg_m_jraw", static_cast<size_t>(compute_jerk ? std::max(n_sub, 1) : 1) * 3ULL);
    Kokkos::View<double*, ExecSpace> d_com("ml_dg_m_com",   8ULL);
    Kokkos::deep_copy(d_com, 0.0);

    const double G = cfg.G;
    if(n_sub > 0) {
        const double *p_pos  = d_pos.data();
        const double *p_vel  = d_vel.data();
        const double *p_m    = d_m.data();
        const double *p_T    = d_T.data();
        const double *p_K    = d_K.data();
        const double *p_Phi  = d_Phi.data();
        const double *p_Phid = d_Phidot.data();
        double *p_araw       = d_araw.data();
        double *p_jraw       = d_jraw.data();
        double *p_com        = d_com.data();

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
        auto h_com = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_com);
        for(int k = 0; k < 8; k++) {com_loc[k] = h_com(k);}
    }

    /* Pass 4: COM-Jacobian subtraction guaranteeing sum_{i in c} m_i a_i^self === 0 */
    MPI_Allreduce(com_loc, com_glb, 8, MPI_DOUBLE, MPI_SUM, comm);
    const double acx = com_glb[0] / M_c;
    const double acy = com_glb[1] / M_c;
    const double acz = com_glb[2] / M_c;
    const double jcx = compute_jerk ? (com_glb[4] / M_c) : 0.0;
    const double jcy = compute_jerk ? (com_glb[5] / M_c) : 0.0;
    const double jcz = compute_jerk ? (com_glb[6] / M_c) : 0.0;

    auto h_araw = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_araw);
    auto h_jraw = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_jraw);

    double res_loc[3] = {0, 0, 0}, res_glb[3] = {0, 0, 0};
    for(int s = 0; s < n_sub; s++) {
        const int i = subset_idx[s];
        const double asx = h_araw(3 * s + 0) - acx;
        const double asy = h_araw(3 * s + 1) - acy;
        const double asz = h_araw(3 * s + 2) - acz;
        ax_out[i] += asx;
        ay_out[i] += asy;
        az_out[i] += asz;
        res_loc[0] += mass[i] * asx;
        res_loc[1] += mass[i] * asy;
        res_loc[2] += mass[i] * asz;
        if(compute_jerk && jx_out && jy_out && jz_out) {
            (*jx_out)[i] += (h_jraw(3 * s + 0) - jcx);
            (*jy_out)[i] += (h_jraw(3 * s + 1) - jcy);
            (*jz_out)[i] += (h_jraw(3 * s + 2) - jcz);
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
 * 7. Direct Tiny-N Clump Solver (Fused Single MPI_Allgatherv across Direct Clumps)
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
};

/* Empty-rank-safe S0_dir_a/b plan construction */
static bool build_direct_gather_plan(const std::vector<int> &dir_indices,
                                     DirectGatherPlan &plan,
                                     MPI_Comm comm)
{
    MPI_Comm_size(comm, &plan.n_ranks);
    MPI_Comm_rank(comm, &plan.my_rank);
    plan.local_indices = dir_indices;
    plan.n_dir_loc = static_cast<int>(dir_indices.size());

    long long err_cd_loc = 0, err_cd_glb = 0;
    try {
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
    } catch(...) {
        err_buf_loc = 1;
    }
    MPI_Allreduce(&err_buf_loc, &err_buf_glb, 1, MPI_LONG_LONG, MPI_SUM, comm);
    return (err_buf_glb == 0);
}

/* Fused single MPI_Allgatherv evaluation across ALL direct clumps (matching group_id).
 * Also computes optional binary COM external accel (excluding own binary partner) if requested. */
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
    std::vector<double> *az_excl_out = nullptr)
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
    const double G = cfg.G;
    double u_loc = 0.0;
    double res_loc[5] = {0, 0, 0, 0, 0}; /* [Fx, Fy, Fz, sum(m*a^2), M_dir] */

    for(int s = 0; s < plan.n_dir_loc; s++) {
        const int i   = plan.local_indices[s];
        const int g_i = my_global_off + s;
        const int cid = group_id[i];
        const double xi = x[i], yi = y[i], zi = z[i];
        const double vxi = vx[i], vyi = vy[i], vzi = vz[i];
        const double mi = mass[i], hi = soft[i], zti = zeta[i];
        const int    ti = ptype[i];

        /* Optional partner exclusion index in global gathered array (same rank) */
        int excl_g = -1;
        if(exclude_partner_local && (*exclude_partner_local)[i] >= 0) {
            const int partner_loc = (*exclude_partner_local)[i];
            for(int sp = 0; sp < plan.n_dir_loc; sp++) {
                if(plan.local_indices[sp] == partner_loc) {
                    excl_g = my_global_off + sp;
                    break;
                }
            }
        }

        double ax = 0.0, ay = 0.0, az = 0.0;
        double jx = 0.0, jy = 0.0, jz = 0.0;
        double ax_ex = 0.0, ay_ex = 0.0, az_ex = 0.0;
        double pot_i = 0.0;

        for(int g_j = 0; g_j < plan.n_dir_glob; g_j++) {
            if(g_j == g_i) {continue;}
            const double *src = plan.recv_buf.data() + static_cast<size_t>(g_j) * kDirPackW;
            if(static_cast<int>(src[10] + 0.5) != cid) {continue;}

            const double dx = periodic_wrap_delta(src[0] - xi, cfg.BoxSize, cfg.periodic);
            const double dy = periodic_wrap_delta(src[1] - yi, cfg.BoxSize, cfg.periodic);
            const double dz = periodic_wrap_delta(src[2] - zi, cfg.BoxSize, cfg.periodic);
            const double r2 = dx * dx + dy * dy + dz * dz;
            if(!(r2 > 0.0)) {continue;}
            const double r = std::sqrt(r2);
            if(cfg.pm_active && cfg.pm_rcut > 0.0 && r >= cfg.pm_rcut) {continue;}

            const double mj  = src[6];
            const double hj  = src[7];
            const double ztj = src[8];
            const int    tj  = static_cast<int>(src[9] + 0.5);

            double fac_acc = 0.0, fac_pot = 0.0, fac_tid = 0.0;
            if(r >= hi && r >= hj) {
                fac_acc = mj / (r2 * r);
                fac_pot = -mj / r;
                fac_tid = 3.0 * mj / (r2 * r2 * r);
            } else {
                const bool use_avg = cfg.ags_symmetrize_avg && (hi > 0.0) && (hj > 0.0);
                if(use_avg) {
                    fac_acc = 0.5 * mj * (cubic_kernel_grav_force(r, hi) + cubic_kernel_grav_force(r, hj));
                    fac_pot = 0.5 * mj * (cubic_kernel_grav_pot(r, hi)   + cubic_kernel_grav_pot(r, hj));
                    fac_tid = 0.5 * mj * (cubic_kernel_grav_tidal(r, hi) + cubic_kernel_grav_tidal(r, hj));
                } else {
                    const double hg = (hj > hi) ? hj : hi;
                    fac_acc = mj * cubic_kernel_grav_force(r, hg);
                    fac_pot = mj * cubic_kernel_grav_pot(r, hg);
                    fac_tid = mj * cubic_kernel_grav_tidal(r, hg);
                }
                if(cfg.ags_active && mi > 0.0 && mj > 0.0) {
                    /* Match grav_ags_zeta_pair_corr for shared gas/AGS pairs */
                    double dWo_i = 0.0, dtid_i = 0.0, dWo_j = 0.0, dtid_j = 0.0;
                    const bool ok_type = (ti == 0 && tj == 0) || cfg.ags_symmetrize_avg;
                    if(ok_type && zti != 0.0 && hi > 0.0 && r < hi) {
                        cubic_kernel_dWdr_and_deriv(r, hi, dWo_i, dtid_i);
                        fac_acc += -(zti / mi) * dWo_i;
                        fac_tid += -(zti / mi) * dtid_i;
                    }
                    if(ok_type && ztj != 0.0 && hj > 0.0 && r < hj) {
                        cubic_kernel_dWdr_and_deriv(r, hj, dWo_j, dtid_j);
                        fac_acc += -(ztj / mi) * dWo_j;
                        fac_tid += -(ztj / mi) * dtid_j;
                    }
                }
            }

            double f_pm_pot = 1.0, f_pm_acc = 1.0, f_pm_tid_ex = 0.0;
            if(cfg.pm_active && cfg.pm_asmth > 0.0) {
                pm_shortrange_factors(r, cfg.pm_asmth, f_pm_pot, f_pm_acc, f_pm_tid_ex);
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

        const double agx = G * ax, agy = G * ay, agz = G * az;
        ax_out[i] += agx;
        ay_out[i] += agy;
        az_out[i] += agz;
        if(compute_jerk && jx_out && jy_out && jz_out) {
            (*jx_out)[i] += G * jx;
            (*jy_out)[i] += G * jy;
            (*jz_out)[i] += G * jz;
        }
        if(ax_excl_out && ay_excl_out && az_excl_out) {
            (*ax_excl_out)[i] += G * ax_ex;
            (*ay_excl_out)[i] += G * ay_ex;
            (*az_excl_out)[i] += G * az_ex;
        }
        u_loc      += 0.5 * G * mi * pot_i;
        res_loc[0] += mi * agx;
        res_loc[1] += mi * agy;
        res_loc[2] += mi * agz;
        res_loc[3] += mi * (agx * agx + agy * agy + agz * agz);
        res_loc[4] += mi;
    }

    double glob[6] = {0, 0, 0, 0, 0, 0};
    double loc6[6] = {res_loc[0], res_loc[1], res_loc[2], res_loc[3], res_loc[4], u_loc};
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
    bool compute_jerk,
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
                    /* Centered directional derivative of COM pair force g(t) along (dd, Idot) */
                    double dt_fd = 1.0e-6;
                    if(v_mag > 0.0) {dt_fd = std::min(dt_fd, 1.0e-6 * D / v_mag);}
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
 * 9. Head::Potential Lease Evaluation for Multipole Clumps (Device-Backed)
 * ============================================================================ */

static bool eval_head_potential_clump(
    const GravRolloutConfig &cfg,
    const MultipoleBasisPOD &basis,
    const std::vector<double> &x, const std::vector<double> &y, const std::vector<double> &z,
    const std::vector<int> &subset_idx,
    const double x_com[3], double M_c,
    std::vector<double> &ax, std::vector<double> &ay, std::vector<double> &az,
    uint64_t &ood_rejects,
    MPI_Comm comm)
{
    if(!cfg.pot_lease || !cfg.pot_lease->valid) {return true;}
    const int n_sub = static_cast<int>(subset_idx.size());
    const double inv_rh = (basis.r_half_0 > 0.0) ? (1.0 / basis.r_half_0) : 1.0;
    const double a_scale = cfg.G * M_c * inv_rh * inv_rh;

    int loc_ok = 1;
    if(n_sub > 0) {
        try {
            Kokkos::View<double*, ExecSpace>  d_in("ml_dg_pot_in", static_cast<size_t>(n_sub) * 3ULL);
            Kokkos::View<double*, ExecSpace>  d_phi("ml_dg_pot_phi", static_cast<size_t>(n_sub));
            Kokkos::View<double*, ExecSpace>  d_acc("ml_dg_pot_acc", static_cast<size_t>(n_sub) * 3ULL);
            Kokkos::View<uint8_t*, ExecSpace> d_ood("ml_dg_pot_ood", static_cast<size_t>(n_sub));

            auto h_in  = Kokkos::create_mirror_view(d_in);
            auto h_acc = Kokkos::create_mirror_view(d_acc);
            auto h_ood = Kokkos::create_mirror_view(d_ood);
            for(int s = 0; s < n_sub; s++) {
                const int i = subset_idx[s];
                h_in(3 * s + 0) = periodic_wrap_delta(x[i] - x_com[0], cfg.BoxSize, cfg.periodic) * inv_rh;
                h_in(3 * s + 1) = periodic_wrap_delta(y[i] - x_com[1], cfg.BoxSize, cfg.periodic) * inv_rh;
                h_in(3 * s + 2) = periodic_wrap_delta(z[i] - x_com[2], cfg.BoxSize, cfg.periodic) * inv_rh;
            }
            Kokkos::deep_copy(d_in, h_in);
            const bool eval_ok = ml_schema_dag::eval_potential_batch_device(
                *cfg.pot_lease, d_in.data(), d_phi.data(), d_acc.data(), d_ood.data(),
                static_cast<uint64_t>(n_sub), cfg.pot_ood_pad_frac, nullptr);
            ExecSpace().fence("ml_dg_pot_eval");
            if(!eval_ok) {
                loc_ok = 0;
            } else {
                Kokkos::deep_copy(h_acc, d_acc);
                Kokkos::deep_copy(h_ood, d_ood);
                for(int s = 0; s < n_sub; s++) {
                    if(h_ood(s) == 0u ||
                       !std::isfinite(h_acc(3 * s + 0)) ||
                       !std::isfinite(h_acc(3 * s + 1)) ||
                       !std::isfinite(h_acc(3 * s + 2))) {
                        loc_ok = 0;
                        break;
                    }
                    const int i = subset_idx[s];
                    ax[i] += a_scale * h_acc(3 * s + 0);
                    ay[i] += a_scale * h_acc(3 * s + 1);
                    az[i] += a_scale * h_acc(3 * s + 2);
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
    return true;
}

/* ============================================================================
 * 10. Full-System State & Collective Force Evaluator (with Live Guards)
 * ============================================================================ */

struct FullRolloutState {
    const GravRolloutConfig *cfg = nullptr;
    MPI_Comm comm = MPI_COMM_WORLD;
    int n_loc = 0;
    int64_t n_glob = 0;

    int K_clump = 1;
    GravRolloutRegime clump_regime[kMaxClumps];
    int64_t clump_n_glob[kMaxClumps];
    double  clump_M[kMaxClumps];
    MultipoleBasisPOD clump_basis[kMaxClumps];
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

    /* Anchors & live accelerations/jerks */
    std::vector<double> anc_x, anc_y, anc_z;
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
    double   max_int_com_res = 0.0;
    double   last_U_total    = 0.0;
};

/* Evaluate full non-Coriolis gravitational acceleration:
 *   a_all = a_self (Direct + Multipole) + a_inter + a_analytic + a_pot_NN + (add_anchor ? Delta_a_anchor : 0)
 * Strict collective dependency order:
 *   (a) Unconditional [M_c, sum(m*x), (sum(m*v)), err] SUM -> live x_COM,c (and v_COM,c)
 *   (b) Central moments [I_c[6], (Idot_c[6]), err] SUM + [r_max,c, err] MAX -> verify sep & R_31
 *   (c) Per-clump interior forces (Direct fused Allgatherv + Multipole + Head::Potential) + Inter-clump + Analytic */
static bool eval_full_system_gravity(FullRolloutState &st, double t_phys,
                                     bool add_anchor, bool compute_jerk,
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
        /* (a) Live global COM (unconditional, ALL K >= 1) */
        const int stride_a = compute_jerk ? 7 : 4;
        std::vector<double> a_loc(static_cast<size_t>(stride_a * K + 1), 0.0);
        std::vector<double> a_glb(static_cast<size_t>(stride_a * K + 1), 0.0);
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
        MPI_Allreduce(a_loc.data(), a_glb.data(), stride_a * K + 1, MPI_DOUBLE, MPI_SUM, st.comm);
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
        std::vector<double> b_sum_loc(static_cast<size_t>(stride_b * K + 1), 0.0);
        std::vector<double> b_sum_glb(static_cast<size_t>(stride_b * K + 1), 0.0);
        std::vector<double> b_max_loc(static_cast<size_t>(K + 1), 0.0);
        std::vector<double> b_max_glb(static_cast<size_t>(K + 1), 0.0);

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
        MPI_Allreduce(b_sum_loc.data(), b_sum_glb.data(), stride_b * K + 1, MPI_DOUBLE, MPI_SUM, st.comm);
        MPI_Allreduce(b_max_loc.data(), b_max_glb.data(), K + 1, MPI_DOUBLE, MPI_MAX, st.comm);
        if(b_sum_glb[stride_b * K] > 0.5 || b_max_glb[K] > 0.5) {return false;}

        /* Live R_31 bound & inter-clump well-separatedness guard BEFORE any force eval */
        for(int c = 0; c < K; c++) {
            if(st.clump_regime[c] == GRAV_REGIME_MULTIPOLE && b_max_glb[c] > st.clump_basis[c].R_31) {
                st.r31_rejects++;
                return false;
            }
            if(cfg.periodic && cfg.BoxSize > 0.0 && b_max_glb[c] > 0.25 * cfg.BoxSize) {
                st.sep_rejects++;
                return false;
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
                                         excl_ptr, com_ax_out, com_ay_out, com_az_out)) {
                return false;
            }
            U_tot += u_dir;
            st.max_int_com_res = std::max(st.max_int_com_res, res_dir);
        }

        for(int c = 0; c < K; c++) {
            if(st.clump_regime[c] != GRAV_REGIME_MULTIPOLE) {continue;}
            double u_m = 0.0, res_m = 0.0;
            if(!eval_multipole_subset_forces(cfg, st.clump_basis[c],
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
                if(!eval_head_potential_clump(cfg, st.clump_basis[c], st.x, st.y, st.z,
                                              st.clump_members[c], x_com[c], M_live[c],
                                              ax_out, ay_out, az_out, st.ood_rejects, st.comm)) {
                    return false;
                }
            }
        }

        /* Inter-clump COM + full central second-moment tidal forces & jerk */
        if(K > 1) {
            double u_inter = 0.0;
            add_interclump_forces_and_jerk(cfg, K, M_live, x_com, v_com, I_live, Idot_live,
                                           st.x, st.y, st.z, st.vx, st.vy, st.vz, st.clump_id,
                                           compute_jerk, ax_out, ay_out, az_out, jx_out, jy_out, jz_out,
                                           u_inter);
            U_tot += u_inter;
            /* Also add inter-clump accelerations into binary COM external accel if requested */
            if(com_ax_out && com_ay_out && com_az_out) {
                std::vector<double> dum_x(static_cast<size_t>(n), 0.0), dum_y(static_cast<size_t>(n), 0.0), dum_z(static_cast<size_t>(n), 0.0);
                double dum_u = 0.0;
                add_interclump_forces_and_jerk(cfg, K, M_live, x_com, v_com, I_live, Idot_live,
                                               st.x, st.y, st.z, st.vx, st.vy, st.vz, st.clump_id,
                                               false, dum_x, dum_y, dum_z, nullptr, nullptr, nullptr, dum_u);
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
            cfg.hooks.eval_analytic_point(cfg.hooks.user_ctx, p, v, st.anchor_pos,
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
                /* Directional derivative of analytic gravity along v_i (0 identically if v_i == 0) */
                const double vm = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                if(vm > 0.0) {
                    const double r_scale = std::max(std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]), 1.0);
                    const double eps = 1.0e-6 * r_scale / vm;
                    const double pp[3] = {p[0] + eps * v[0], p[1] + eps * v[1], p[2] + eps * v[2]};
                    const double pm[3] = {p[0] - eps * v[0], p[1] - eps * v[1], p[2] - eps * v[2]};
                    double ap[3] = {0, 0, 0}, am[3] = {0, 0, 0};
                    bool hp = false, hm = false;
                    cfg.hooks.eval_analytic_point(cfg.hooks.user_ctx, pp, v, st.anchor_pos,
                                                  st.ptype[i], st.mass[i], t_phys + eps, ap, &hp);
                    cfg.hooks.eval_analytic_point(cfg.hooks.user_ctx, pm, v, st.anchor_pos,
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
        MPI_Allreduce(&excise_loc, &excise_glb, 1, MPI_INT, MPI_LOR, st.comm);
        if(excise_glb != 0) {
            st.excise_rejects++;
            return false;
        }
    }

    /* Add frozen t0 anchor Delta_a_anchor (outer kicks only!) */
    if(add_anchor && !cfg.zero_anchor_pure_self) {
        for(int i = 0; i < n; i++) {
            ax_out[i] += st.anc_x[i];
            ay_out[i] += st.anc_y[i];
            az_out[i] += st.anc_z[i];
            if(com_ax_out && com_ay_out && com_az_out) {
                (*com_ax_out)[i] += st.anc_x[i];
                (*com_ay_out)[i] += st.anc_y[i];
                (*com_az_out)[i] += st.anc_z[i];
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
    bool              use_direct = true;
    int64_t           n_fast_glob = 0;
    std::vector<int>  fast_idx;
    std::vector<int>  fast_group; /* all 0 for fast subset */
    DirectGatherPlan  dir_plan;
    MultipoleBasisPOD mult_basis;
    double            M_fast = 0.0;
};

static bool init_bridge_fast_solver(FullRolloutState &st,
                                    const std::vector<int> &fast_idx,
                                    int64_t n_fast_glob,
                                    double dt_win_phys,
                                    BridgeFastSolver &fs)
{
    const auto &cfg = *st.cfg;
    fs.n_fast_glob = n_fast_glob;
    fs.fast_idx    = fast_idx;
    fs.use_direct  = (n_fast_glob <= kDirectMaxN);
    if(!cfg.selfgravity_on) {return true;}

    if(fs.use_direct) {
        fs.fast_group.assign(static_cast<size_t>(st.n_loc), 0);
        return build_direct_gather_plan(fast_idx, fs.dir_plan, st.comm);
    } else {
        double xc0[3] = {0, 0, 0}, ca = 1.0;
        return build_multipole_basis_collective(cfg, st.x, st.y, st.z, st.vx, st.vy, st.vz,
                                                st.mass, st.soft, fast_idx, dt_win_phys,
                                                fs.mult_basis, xc0, fs.M_fast, ca, st.comm);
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
    ax_f.assign(static_cast<size_t>(st.n_loc), 0.0);
    ay_f.assign(static_cast<size_t>(st.n_loc), 0.0);
    az_f.assign(static_cast<size_t>(st.n_loc), 0.0);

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
            if(!eval_multipole_subset_forces(cfg, fs.mult_basis,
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
            cfg.hooks.eval_analytic_point(cfg.hooks.user_ctx, p, v, st.anchor_pos,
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
        for(int i : parent_fs.fast_idx) {
            const int64_t dti_i = (st.timebin[i] >= 0 && st.timebin[i] < 62) ? (1LL << st.timebin[i]) : dti_span;
            if(dti_i < h_mid) {sub_fast.push_back(i);}
            else              {sub_slow.push_back(i);}
        }
        long long cnt_loc[2] = {static_cast<long long>(sub_fast.size()), static_cast<long long>(sub_slow.size())};
        long long cnt_glb[2] = {0, 0};
        MPI_Allreduce(cnt_loc, cnt_glb, 2, MPI_LONG_LONG, MPI_SUM, st.comm);
        if(cnt_glb[0] > 0 && cnt_glb[1] > 0) {
            BridgeFastSolver child_fs;
            const double dt_span_phys = eval_phys_dt(cfg, ti_0, ti_1);
            if(!init_bridge_fast_solver(st, sub_fast, cnt_glb[0], dt_span_phys, child_fs)) {return false;}

            std::vector<double> ax_p, ay_p, az_p, ax_c, ay_c, az_c;
            double t_cur = cfg.t_phys_start + eval_phys_dt(cfg, cfg.ti_start, ti_0);
            if(!eval_bridge_fast_gravity(st, parent_fs, t_cur, ax_p, ay_p, az_p)) {return false;}
            if(!eval_bridge_fast_gravity(st, child_fs,  t_cur, ax_c, ay_c, az_c)) {return false;}

            for(int64_t m = 0; m < M_mid; m++) {
                const int64_t ta  = ti_0 + m * h_mid;
                const int64_t tb  = ta + h_mid;
                const int64_t tm  = ta + (h_mid / 2);
                const double dk1  = eval_gravkick(cfg, ta, tm);
                const double dd   = eval_drift(cfg, ta, tb);
                const double dk2  = eval_gravkick(cfg, tm, tb);

                for(int i : sub_slow) {
                    st.vx[i] += dk1 * ax_p[i];
                    st.vy[i] += dk1 * ay_p[i];
                    st.vz[i] += dk1 * az_p[i];
                }
                for(int i : sub_fast) {
                    st.vx[i] += dk1 * (ax_p[i] - ax_c[i]);
                    st.vy[i] += dk1 * (ay_p[i] - ay_c[i]);
                    st.vz[i] += dk1 * (az_p[i] - az_c[i]);
                }
                for(int i : sub_slow) {
                    st.x[i] = periodic_wrap_pos(st.x[i] + dd * st.vx[i], cfg.BoxSize, cfg.periodic);
                    st.y[i] = periodic_wrap_pos(st.y[i] + dd * st.vy[i], cfg.BoxSize, cfg.periodic);
                    st.z[i] = periodic_wrap_pos(st.z[i] + dd * st.vz[i], cfg.BoxSize, cfg.periodic);
                }
                if(!advance_bridge_fast_recursive(st, child_fs, ta, tb, depth + 1, max_depth_used)) {
                    return false;
                }
                t_cur = cfg.t_phys_start + eval_phys_dt(cfg, cfg.ti_start, tb);
                if(!eval_bridge_fast_gravity(st, parent_fs, t_cur, ax_p, ay_p, az_p)) {return false;}
                if(!eval_bridge_fast_gravity(st, child_fs,  t_cur, ax_c, ay_c, az_c)) {return false;}

                for(int i : sub_slow) {
                    st.vx[i] += dk2 * ax_p[i];
                    st.vy[i] += dk2 * ay_p[i];
                    st.vz[i] += dk2 * az_p[i];
                }
                for(int i : sub_fast) {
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
    double t_cur = cfg.t_phys_start + eval_phys_dt(cfg, cfg.ti_start, ti_0);
    if(!eval_bridge_fast_gravity(st, parent_fs, t_cur, ax_f, ay_f, az_f)) {return false;}

    for(int64_t m = 0; m < n_sub; m++) {
        const int64_t ta = ti_0 + m * h_step;
        const int64_t tb = (m == n_sub - 1) ? ti_1 : (ta + h_step);
        const int64_t tm = ta + (tb - ta) / 2;
        const double dk1 = eval_gravkick(cfg, ta, tm);
        const double dd  = eval_drift(cfg, ta, tb);
        const double dk2 = eval_gravkick(cfg, tm, tb);

        for(int i : parent_fs.fast_idx) {
            st.vx[i] += dk1 * ax_f[i];
            st.vy[i] += dk1 * ay_f[i];
            st.vz[i] += dk1 * az_f[i];
            st.x[i]   = periodic_wrap_pos(st.x[i] + dd * st.vx[i], cfg.BoxSize, cfg.periodic);
            st.y[i]   = periodic_wrap_pos(st.y[i] + dd * st.vy[i], cfg.BoxSize, cfg.periodic);
            st.z[i]   = periodic_wrap_pos(st.z[i] + dd * st.vz[i], cfg.BoxSize, cfg.periodic);
        }
        t_cur = cfg.t_phys_start + eval_phys_dt(cfg, cfg.ti_start, tb);
        if(!eval_bridge_fast_gravity(st, parent_fs, t_cur, ax_f, ay_f, az_f)) {return false;}
        for(int i : parent_fs.fast_idx) {
            st.vx[i] += dk2 * ax_f[i];
            st.vy[i] += dk2 * ay_f[i];
            st.vz[i] += dk2 * az_f[i];
        }
    }
    return true;
}

/* ============================================================================
 * 12. SINGLE_STAR_TIMESTEPPING Binary Pair Sub-Cycled Drift Helper
 * ============================================================================ */

static void subcycle_binary_pair_drift(const GravRolloutConfig &cfg,
                                       FullRolloutState &st,
                                       int i, int j, double dd, double dk)
{
    /* Advance binary COM with external acceleration (already kicked half-step),
     * and sub-cycle internal two-body softened attraction over n_sub = 16 symplectic KDK substeps. */
    const double mi = st.mass[i], mj = st.mass[j];
    const double mtot = mi + mj;
    if(!(mtot > 0.0) || !(dd > 0.0)) {return;}

    double xcom[3] = {
        (mi * st.x[i] + mj * st.x[j]) / mtot,
        (mi * st.y[i] + mj * st.y[j]) / mtot,
        (mi * st.z[i] + mj * st.z[j]) / mtot
    };
    double vcom[3] = {
        (mi * st.vx[i] + mj * st.vx[j]) / mtot,
        (mi * st.vy[i] + mj * st.vy[j]) / mtot,
        (mi * st.vz[i] + mj * st.vz[j]) / mtot
    };
    double rrel[3] = {
        periodic_wrap_delta(st.x[j] - st.x[i], cfg.BoxSize, cfg.periodic),
        periodic_wrap_delta(st.y[j] - st.y[i], cfg.BoxSize, cfg.periodic),
        periodic_wrap_delta(st.z[j] - st.z[i], cfg.BoxSize, cfg.periodic)
    };
    double vrel[3] = {st.vx[j] - st.vx[i], st.vy[j] - st.vy[i], st.vz[j] - st.vz[i]};

    /* Drift COM linearly over dd */
    for(int k = 0; k < 3; k++) {xcom[k] = periodic_wrap_pos(xcom[k] + dd * vcom[k], cfg.BoxSize, cfg.periodic);}

    /* Internal two-body sub-cycling */
    constexpr int kBinSub = 16;
    const double h_d = dd / static_cast<double>(kBinSub);
    const double h_k = dk / static_cast<double>(kBinSub);
    const double hg  = std::max(st.soft[i], st.soft[j]);

    auto eval_rel_acc = [&](const double r[3], double a_rel[3]) {
        const double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
        const double rm = std::sqrt(r2);
        if(!(rm > 0.0)) {a_rel[0] = a_rel[1] = a_rel[2] = 0.0; return;}
        double fac = cubic_kernel_grav_force(rm, hg);
        if(cfg.pm_active && cfg.pm_asmth > 0.0) {
            double fp, fa, ft;
            pm_shortrange_factors(rm, cfg.pm_asmth, fp, fa, ft);
            fac *= fa;
        }
        const double s = -cfg.G * mtot * fac;
        a_rel[0] = s * r[0]; a_rel[1] = s * r[1]; a_rel[2] = s * r[2];
    };

    double ar[3];
    eval_rel_acc(rrel, ar);
    for(int s = 0; s < kBinSub; s++) {
        for(int k = 0; k < 3; k++) {vrel[k] += 0.5 * h_k * ar[k];}
        for(int k = 0; k < 3; k++) {rrel[k] += h_d * vrel[k];}
        eval_rel_acc(rrel, ar);
        for(int k = 0; k < 3; k++) {vrel[k] += 0.5 * h_k * ar[k];}
    }

    const double fi = mj / mtot, fj = mi / mtot;
    st.x[i]  = periodic_wrap_pos(xcom[0] - fi * rrel[0], cfg.BoxSize, cfg.periodic);
    st.y[i]  = periodic_wrap_pos(xcom[1] - fi * rrel[1], cfg.BoxSize, cfg.periodic);
    st.z[i]  = periodic_wrap_pos(xcom[2] - fi * rrel[2], cfg.BoxSize, cfg.periodic);
    st.vx[i] = vcom[0] - fi * vrel[0];
    st.vy[i] = vcom[1] - fi * vrel[1];
    st.vz[i] = vcom[2] - fi * vrel[2];

    st.x[j]  = periodic_wrap_pos(xcom[0] + fj * rrel[0], cfg.BoxSize, cfg.periodic);
    st.y[j]  = periodic_wrap_pos(xcom[1] + fj * rrel[1], cfg.BoxSize, cfg.periodic);
    st.z[j]  = periodic_wrap_pos(xcom[2] + fj * rrel[2], cfg.BoxSize, cfg.periodic);
    st.vx[j] = vcom[0] + fj * vrel[0];
    st.vy[j] = vcom[1] + fj * vrel[1];
    st.vz[j] = vcom[2] + fj * vrel[2];
}

/* ============================================================================
 * 13. Deterministic Scale-Free Spatial Clump Partition & Fixed-Point Merge (S0_clump)
 * ============================================================================ */

static bool partition_and_merge_clumps_collective(FullRolloutState &st)
{
    const auto &cfg = *st.cfg;
    const int n = st.n_loc;
    st.clump_id.assign(static_cast<size_t>(n), 0);
    int K = 1;

    const int max_k = std::clamp(cfg.max_clumps, 1, kMaxClumps);
    if(cfg.enable_multiclump && max_k > 1 && cfg.selfgravity_on && st.n_glob >= 4) {
        /* Up to 4 recursive principal-axis bisection passes (1 -> 2 -> 4 -> 8 -> 16) */
        for(int pass = 0; pass < 4 && K < max_k; pass++) {
            /* Compute COM and central inertia for each existing clump */
            std::vector<double> m_loc(static_cast<size_t>(4 * K), 0.0), m_glb(static_cast<size_t>(4 * K), 0.0);
            for(int i = 0; i < n; i++) {
                const int c = st.clump_id[i];
                const double mi = st.mass[i];
                m_loc[4 * c + 0] += mi;
                m_loc[4 * c + 1] += mi * st.x[i];
                m_loc[4 * c + 2] += mi * st.y[i];
                m_loc[4 * c + 3] += mi * st.z[i];
            }
            MPI_Allreduce(m_loc.data(), m_glb.data(), 4 * K, MPI_DOUBLE, MPI_SUM, st.comm);

            double xc[kMaxClumps][3] = {{0}};
            for(int c = 0; c < K; c++) {
                if(m_glb[4 * c + 0] > 0.0) {
                    xc[c][0] = m_glb[4 * c + 1] / m_glb[4 * c + 0];
                    xc[c][1] = m_glb[4 * c + 2] / m_glb[4 * c + 0];
                    xc[c][2] = m_glb[4 * c + 3] / m_glb[4 * c + 0];
                }
            }

            std::vector<double> I_loc(static_cast<size_t>(6 * K), 0.0), I_glb(static_cast<size_t>(6 * K), 0.0);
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
            MPI_Allreduce(I_loc.data(), I_glb.data(), 6 * K, MPI_DOUBLE, MPI_SUM, st.comm);

            double axis[kMaxClumps][3] = {{0}};
            double spread[kMaxClumps]  = {0};
            for(int c = 0; c < K; c++) {
                double ev[3], emax[3];
                sym3_eig(I_glb.data() + 6 * c, ev, emax);
                axis[c][0] = emax[0]; axis[c][1] = emax[1]; axis[c][2] = emax[2];
                spread[c]  = (m_glb[4 * c + 0] > 0.0 && ev[2] > 0.0) ? std::sqrt(ev[2] / m_glb[4 * c + 0]) : 0.0;
            }

            /* 32-bin 1D projection histogram along principal axis per clump to detect genuine bimodal gaps */
            constexpr int kPBins = 32;
            std::vector<double> pmin_loc(static_cast<size_t>(K), 1.0e300), pmax_loc(static_cast<size_t>(K), -1.0e300);
            std::vector<double> pmin_glb(static_cast<size_t>(K), 0.0),     pmax_glb(static_cast<size_t>(K), 0.0);
            for(int i = 0; i < n; i++) {
                const int c = st.clump_id[i];
                const double rx = periodic_wrap_delta(st.x[i] - xc[c][0], cfg.BoxSize, cfg.periodic);
                const double ry = periodic_wrap_delta(st.y[i] - xc[c][1], cfg.BoxSize, cfg.periodic);
                const double rz = periodic_wrap_delta(st.z[i] - xc[c][2], cfg.BoxSize, cfg.periodic);
                const double pr = rx * axis[c][0] + ry * axis[c][1] + rz * axis[c][2];
                if(pr < pmin_loc[c]) {pmin_loc[c] = pr;}
                if(pr > pmax_loc[c]) {pmax_loc[c] = pr;}
            }
            MPI_Allreduce(pmin_loc.data(), pmin_glb.data(), K, MPI_DOUBLE, MPI_MIN, st.comm);
            MPI_Allreduce(pmax_loc.data(), pmax_glb.data(), K, MPI_DOUBLE, MPI_MAX, st.comm);

            std::vector<long long> ph_loc(static_cast<size_t>(K * kPBins), 0LL), ph_glb(static_cast<size_t>(K * kPBins), 0LL);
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
            MPI_Allreduce(ph_loc.data(), ph_glb.data(), K * kPBins, MPI_LONG_LONG, MPI_SUM, st.comm);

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
            std::vector<double> m_loc(static_cast<size_t>(4 * K), 0.0), m_glb(static_cast<size_t>(4 * K), 0.0);
            for(int i = 0; i < n; i++) {
                const int c = st.clump_id[i];
                const double mi = st.mass[i];
                m_loc[4 * c + 0] += mi;
                m_loc[4 * c + 1] += mi * st.x[i];
                m_loc[4 * c + 2] += mi * st.y[i];
                m_loc[4 * c + 3] += mi * st.z[i];
            }
            MPI_Allreduce(m_loc.data(), m_glb.data(), 4 * K, MPI_DOUBLE, MPI_SUM, st.comm);

            double xc[kMaxClumps][3] = {{0}};
            for(int c = 0; c < K; c++) {
                if(m_glb[4 * c + 0] > 0.0) {
                    xc[c][0] = m_glb[4 * c + 1] / m_glb[4 * c + 0];
                    xc[c][1] = m_glb[4 * c + 2] / m_glb[4 * c + 0];
                    xc[c][2] = m_glb[4 * c + 3] / m_glb[4 * c + 0];
                }
            }

            std::vector<double> rmax_loc(static_cast<size_t>(K), 0.0), rmax_glb(static_cast<size_t>(K), 0.0);
            for(int i = 0; i < n; i++) {
                const int c = st.clump_id[i];
                const double rx = periodic_wrap_delta(st.x[i] - xc[c][0], cfg.BoxSize, cfg.periodic);
                const double ry = periodic_wrap_delta(st.y[i] - xc[c][1], cfg.BoxSize, cfg.periodic);
                const double rz = periodic_wrap_delta(st.z[i] - xc[c][2], cfg.BoxSize, cfg.periodic);
                const double r  = std::sqrt(rx * rx + ry * ry + rz * rz);
                if(r > rmax_loc[c]) {rmax_loc[c] = r;}
            }
            MPI_Allreduce(rmax_loc.data(), rmax_glb.data(), K, MPI_DOUBLE, MPI_MAX, st.comm);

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
                    if(d_cc < 2.0 * (rmax_glb[c] + rmax_glb[cp])) {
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

    /* Final clump counts */
    std::vector<long long> cnt_loc(static_cast<size_t>(K + 1), 0LL), cnt_glb(static_cast<size_t>(K + 1), 0LL);
    for(int c = 0; c < kMaxClumps; c++) {st.clump_members[c].clear();}
    for(int i = 0; i < n; i++) {
        const int c = st.clump_id[i];
        cnt_loc[c]++;
        st.clump_members[c].push_back(i);
    }
    MPI_Allreduce(cnt_loc.data(), cnt_glb.data(), K + 1, MPI_LONG_LONG, MPI_SUM, st.comm);
    if(cnt_glb[K] != 0) {return false;}

    st.K_clump = K;
    for(int c = 0; c < K; c++) {
        st.clump_n_glob[c] = cnt_glb[c];
        st.clump_regime[c] = (cnt_glb[c] <= kDirectMaxN) ? GRAV_REGIME_DIRECT : GRAV_REGIME_MULTIPOLE;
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
    /* Multiplicity-4 clamped ends: T[0..3]=R_0, T[4..33]=R_1..R_30, T[34..37]=R_31 */
    T_out[0] = T_out[1] = T_out[2] = T_out[3] = R_knot[0];
    for(int k = 1; k <= 30; k++) {T_out[3 + k] = R_knot[k];}
    T_out[34] = T_out[35] = T_out[36] = T_out[37] = R_knot[kNShell - 1];

    /* Greville abscissae: phi_tilde_0 pinned at R_0; phi_tilde_j = B_{j+2} at (T[j+3]+T[j+4]+T[j+5])/3 */
    R_eff_out[0] = R_knot[0];
    for(int j = 1; j < kNShell; j++) {
        R_eff_out[j] = (T_out[j + 3] + T_out[j + 4] + T_out[j + 5]) / 3.0;
    }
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
        ShellKernelCtx ctx{l, a2_b2_e2, 0.0, two_ab, pm_on, inv_2rs, rcut};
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

    ShellKernelCtx ctx{l, a2_b2_e2, 1.0 / two_ab, two_ab, pm_on, inv_2rs, rcut};
    const double pref = (4.0 * M_PI) / two_ab;
    const double whole = gl16_eval_panel(s_min, s_max, shell_kernel_s_integrand, &ctx);
    const double tol   = std::max(1.0e-12 * std::fabs(whole), 1.0e-12 * (scale_ref / pref));
    const double res   = pref * gl16_adaptive_rec(s_min, s_max, whole, tol, 8, shell_kernel_s_integrand, &ctx, conv);
    if(converged_out) {*converged_out = conv;}
    return res;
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

            st.anc_x.assign(N, 0.0); st.anc_y.assign(N, 0.0); st.anc_z.assign(N, 0.0);
            st.ax.assign(N, 0.0);    st.ay.assign(N, 0.0);    st.az.assign(N, 0.0);
            st.jx.assign(N, 0.0);    st.jy.assign(N, 0.0);    st.jz.assign(N, 0.0);
            st.com_ax.assign(N, 0.0); st.com_ay.assign(N, 0.0); st.com_az.assign(N, 0.0);

            for(int i = 0; i < in.n_loc; i++) {
                if(st.timebin[i] < b_min_loc) {b_min_loc = st.timebin[i];}
                /* SINGLE_STAR_TIMESTEPPING: partner outside cohort -> clean reject at t0 */
                if(cfg.single_star_binary && st.super_flag[i] >= 2) {
                    const int p = st.partner_loc[i];
                    if(p < 0 || p >= in.n_loc || p == i) {s0_loc[1] = 1LL;}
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
    for(int c = 0; c < st.K_clump; c++) {
        if(st.clump_regime[c] == GRAV_REGIME_DIRECT) {
            n_dir_clumps++;
            for(int i : st.clump_members[c]) {dir_indices.push_back(i);}
        } else {
            n_mult_clumps++;
        }
    }
    st.has_direct = (n_dir_clumps > 0);
    if(st.has_direct) {
        if(!build_direct_gather_plan(dir_indices, st.dir_plan, comm)) {return GRAV_REGIME_NATIVE_ABORT;}
    }

    /* ---- S1-S3: Pin t0 multipole bases for all N_c > 512 clumps ---- */
    const double dt_win_phys = eval_phys_dt(cfg, cfg.ti_start, cfg.ti_end);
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
            st.clump_M[c] = Mc;
            cd.l_max      = st.clump_basis[c].l_max;
            cd.n_modes    = st.clump_basis[c].n_modes;
            cd.axis_ca    = ca;
            cd.M_tot      = Mc;
            cd.x_com0[0]  = xc0[0]; cd.x_com0[1] = xc0[1]; cd.x_com0[2] = xc0[2];
            cd.r_half_0   = st.clump_basis[c].r_half_0;
            cd.eps_med    = st.clump_basis[c].eps_med;
            cd.R_0        = st.clump_basis[c].R_0;
            cd.R_31       = st.clump_basis[c].R_31;
            diag.M_tot_all += Mc;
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
    const bool use_hermite = cfg.hermite_active && (cfg.hermite_type_mask != 0);
    if(!eval_full_system_gravity(st, cfg.t_phys_start, false, use_hermite,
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
            /* Full non-Coriolis accel at t0 now includes Delta_a_anchor */
            st.ax[i] += st.anc_x[i];
            st.ay[i] += st.anc_y[i];
            st.az[i] += st.anc_z[i];
            if(cfg.single_star_binary) {
                st.com_ax[i] += st.anc_x[i];
                st.com_ay[i] += st.anc_y[i];
                st.com_az[i] += st.anc_z[i];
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
    const int64_t h_outer = (M_tot > cap) ? std::max<int64_t>(h_finest, cfg.dti_l1 / cap) : h_finest;
    const int64_t M_outer = std::max<int64_t>(1LL, cfg.dti_l1 / h_outer);

    /* Determine whether BRIDGE split is active at level 0 */
    std::vector<int> slow_idx, fast_idx;
    bool use_bridge = false;
    BridgeFastSolver fast_solver;
    if(M_tot > cap && cfg.bridge_max_depth >= 1) {
        for(int i = 0; i < st.n_loc; i++) {
            const int64_t dti_i = (st.timebin[i] >= 0 && st.timebin[i] < 62) ? (1LL << st.timebin[i]) : cfg.dti_l1;
            if(dti_i < h_outer) {fast_idx.push_back(i);}
            else                {slow_idx.push_back(i);}
        }
        long long sc_loc[2] = {static_cast<long long>(fast_idx.size()), static_cast<long long>(slow_idx.size())};
        long long sc_glb[2] = {0, 0};
        MPI_Allreduce(sc_loc, sc_glb, 2, MPI_LONG_LONG, MPI_SUM, comm);
        if(sc_glb[0] > 0 && sc_glb[1] > 0) {
            if(!init_bridge_fast_solver(st, fast_idx, sc_glb[0], dt_win_phys, fast_solver)) {
                return GRAV_REGIME_NATIVE_ABORT;
            }
            use_bridge = true;
            diag.bridge_depth_used = 1;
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
        const double dk1  = eval_gravkick(cfg, ta, tm);
        const double dd   = eval_drift(cfg, ta, tb);
        const double dk2  = eval_gravkick(cfg, tm, tb);
        const double dt_s = eval_phys_dt(cfg, ta, tb);

        if(use_bridge) {
            /* Outer opening half-kick: S gets a_all, F gets a_all - a_FF (exact cancellation!) */
            for(int i : slow_idx) {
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
                st.x[i] = periodic_wrap_pos(st.x[i] + dd * st.vx[i], cfg.BoxSize, cfg.periodic);
                st.y[i] = periodic_wrap_pos(st.y[i] + dd * st.vy[i], cfg.BoxSize, cfg.periodic);
                st.z[i] = periodic_wrap_pos(st.z[i] + dd * st.vz[i], cfg.BoxSize, cfg.periodic);
            }
            if(!advance_bridge_fast_recursive(st, fast_solver, ta, tb, 1, diag.bridge_depth_used)) {
                rollout_ok = false;
                break;
            }

            /* Re-evaluate full-system gravity and fast-only gravity at tb */
            const double t_b = cfg.t_phys_start + eval_phys_dt(cfg, cfg.ti_start, tb);
            if(!eval_full_system_gravity(st, t_b, true, use_hermite,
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
            if(use_hermite) {
                hx0 = st.x; hy0 = st.y; hz0 = st.z;
                hvx0 = st.vx; hvy0 = st.vy; hvz0 = st.vz;
                hax0 = st.ax; hay0 = st.ay; haz0 = st.az;
                hjx0 = st.jx; hjy0 = st.jy; hjz0 = st.jz;
            }

            /* Opening half-kick + Drift (or Hermite Predictor) */
            std::vector<uint8_t> bin_done(static_cast<size_t>(st.n_loc), 0u);
            for(int i = 0; i < st.n_loc; i++) {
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
                const bool is_bin = cfg.single_star_binary && (st.super_flag[i] >= 2) && (st.partner_loc[i] >= 0);
                if(is_bin) {
                    if(bin_done[i]) {continue;}
                    const int j = st.partner_loc[i];
                    bin_done[i] = 1u; bin_done[j] = 1u;
                    /* External COM half-kick on both binary partners */
                    const double mf_i = (st.mass_new[i] > 0.0) ? (st.mass_pred[i] / st.mass_new[i]) : 1.0;
                    const double mf_j = (st.mass_new[j] > 0.0) ? (st.mass_pred[j] / st.mass_new[j]) : 1.0;
                    st.vx[i] += (mf_i * dk1) * st.com_ax[i];
                    st.vy[i] += (mf_i * dk1) * st.com_ay[i];
                    st.vz[i] += (mf_i * dk1) * st.com_az[i];
                    st.vx[j] += (mf_j * dk1) * st.com_ax[j];
                    st.vy[j] += (mf_j * dk1) * st.com_ay[j];
                    st.vz[j] += (mf_j * dk1) * st.com_az[j];
                    subcycle_binary_pair_drift(cfg, st, i, j, dd, dk1 + dk2);
                    continue;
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

            /* Force (+ Jerk) evaluation at tb */
            const double t_b = cfg.t_phys_start + eval_phys_dt(cfg, cfg.ti_start, tb);
            if(!eval_full_system_gravity(st, t_b, true, use_hermite,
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
                    const double h  = dd;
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
                const bool is_bin = cfg.single_star_binary && (st.super_flag[i] >= 2) && (st.partner_loc[i] >= 0);
                if(is_bin) {
                    const double mf = (st.mass_new[i] > 0.0) ? (st.mass_pred[i] / st.mass_new[i]) : 1.0;
                    st.vx[i] += (mf * dk2) * st.com_ax[i];
                    st.vy[i] += (mf * dk2) * st.com_ay[i];
                    st.vz[i] += (mf * dk2) * st.com_az[i];
                    continue;
                }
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
    std::vector<double> v_pre_x(static_cast<size_t>(st.n_loc), 0.0);
    std::vector<double> v_pre_y(static_cast<size_t>(st.n_loc), 0.0);
    std::vector<double> v_pre_z(static_cast<size_t>(st.n_loc), 0.0);
    std::vector<double> a_grav_end_x(static_cast<size_t>(st.n_loc), 0.0);
    std::vector<double> a_grav_end_y(static_cast<size_t>(st.n_loc), 0.0);
    std::vector<double> a_grav_end_z(static_cast<size_t>(st.n_loc), 0.0);

    long long err_end_loc = rollout_ok ? 0LL : 1LL;
    uint64_t boris_det_loc = 0;

    if(rollout_ok) {
        const int64_t ti_macro_mid = cfg.ti_start + cfg.dti_l1 / 2;
        const double  dk_macro_close = eval_gravkick(cfg, ti_macro_mid, cfg.ti_end);
        const double  dt_l1_phys     = eval_phys_dt(cfg, cfg.ti_start, cfg.ti_end);

        for(int i = 0; i < st.n_loc; i++) {
            const double mf = (st.mass_new[i] > 0.0) ? (st.mass_pred[i] / st.mass_new[i]) : 1.0;
            const double k_eff = mf * dk_macro_close;
            double dv_ng_close[3] = {0.0, 0.0, 0.0};
            if(cfg.hooks.eval_nongrav_gas_kick) {
                cfg.hooks.eval_nongrav_gas_kick(cfg.hooks.user_ctx, i, ti_macro_mid, cfg.ti_end, dv_ng_close);
            }
            const double w[3]   = {st.vx[i], st.vy[i], st.vz[i]};
            const double agr[3] = {st.ax[i], st.ay[i], st.az[i]};
            const double ang[3] = {st.ax_nongrav0[i], st.ay_nongrav0[i], st.az_nongrav0[i]};

            if(cfg.box_shearing) {
                double u_pre[3] = {0, 0, 0};
                double det = 0.0;
                if(!invert_boris_closing_kick(w, agr, ang, dv_ng_close, k_eff, dt_l1_phys,
                                              cfg.shearing_omega, cfg.shearing_phi_coord, u_pre, &det)) {
                    boris_det_loc++;
                    err_end_loc = 1LL;
                    break;
                }
                double a_cor_end[3] = {0, 0, 0};
                const double a_nc_end[3] = {agr[0] + ang[0], agr[1] + ang[1], agr[2] + ang[2]};
                eval_boris_coriolis(cfg, u_pre, a_nc_end, dt_l1_phys, a_cor_end);
                v_pre_x[i] = u_pre[0]; v_pre_y[i] = u_pre[1]; v_pre_z[i] = u_pre[2];
                a_grav_end_x[i] = agr[0] + a_cor_end[0];
                a_grav_end_y[i] = agr[1] + a_cor_end[1];
                a_grav_end_z[i] = agr[2] + a_cor_end[2];
            } else {
                v_pre_x[i] = w[0] - k_eff * agr[0] - dv_ng_close[0];
                v_pre_y[i] = w[1] - k_eff * agr[1] - dv_ng_close[1];
                v_pre_z[i] = w[2] - k_eff * agr[2] - dv_ng_close[2];
                a_grav_end_x[i] = agr[0];
                a_grav_end_y[i] = agr[1];
                a_grav_end_z[i] = agr[2];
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
    }

    if(n_dir_clumps > 0 && n_mult_clumps > 0) {diag.regime = GRAV_REGIME_MIXED_CLUMPS;}
    else if(n_mult_clumps > 0)                {diag.regime = GRAV_REGIME_MULTIPOLE;}
    else                                      {diag.regime = GRAV_REGIME_DIRECT;}
    return diag.regime;
}

} /* namespace ml_deep_grav */
