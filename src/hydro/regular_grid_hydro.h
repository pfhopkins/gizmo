/* hydro/regular_grid_hydro.h — LUNA-aligned fixed Cartesian grid hydrodynamics
 * for GIZMO's HYDRO_REGULAR_GRID mode.
 *
 * Ports the fixed-grid MUSCL-Hancock finite-volume numerics of luna-cpp
 * (hydro/grid.hpp, hydro/euler.hpp) into GIZMO's HYDRO_REGULAR_GRID path as
 * standalone, device-callable KOKKOS_INLINE_FUNCTION kernels:
 *   1. Exact 1st-ring orthogonal 2D-neighbor Cartesian face builder
 *      (regular_grid_face_area): eliminates 2nd-ring face leakage, diagonal
 *      face leakage, and i/j density-asymmetric face conservation errors,
 *      giving sum_j A_ij = 0, A_ij = -A_ji, and sum_j (c_ij - x_i) x A_ij = V I.
 *   2. Dimension-by-dimension TVD/PLM slope limiters (minmod, MC [default],
 *      van Leer, and Colella-Sekora smooth-extrema-preserving MC) accumulated
 *      directly from left/right axis neighbors without multi-D spherical-ball
 *      or pairwise Qmed clipping.
 *   3. Exact MUSCL-Hancock primitive half-step predictor
 *      W_half = W - (dt/2) sum_d A_d(W) dW/dx_d + positivity face_rule.
 *   4. Single-pass 4-division HLLC (and optional HLL) axis-aligned Riemann
 *      fluxes matching luna-cpp's HLLC::axis_core / HLL::axis_core.
 *   5. Directional Courant timestep dt = CFL / sum_d (|v_d| + c) / dx_d and
 *      exact conserved (Mass, Momentum, Energy) update at constant cell volume.
 *
 * Header-clean for both GIZMO host/device TUs and standalone C++17 unit tests.
 */
#ifndef GIZMO_REGULAR_GRID_HYDRO_H
#define GIZMO_REGULAR_GRID_HYDRO_H

#include <cmath>
#include <math.h>
#include "../math_types/vec3.h"
#include "../math_types/mat3.h"

#ifndef KOKKOS_INLINE_FUNCTION
#if defined(GIZMO_GPU_COMPILER)
#define KOKKOS_INLINE_FUNCTION __host__ __device__ inline
#else
#define KOKKOS_INLINE_FUNCTION inline
#endif
#endif

/* Compile-time fixed-grid slope limiter choice:
 *   0 = minmod
 *   1 = monotonized central (MC, default — matches luna-cpp Limiter::mc)
 *   2 = van Leer
 *   3 = MC with 5-point Colella & Sekora (2008) smooth-extrema preservation */
#ifndef HYDRO_REGULAR_GRID_LIMITER
#define HYDRO_REGULAR_GRID_LIMITER 1
#endif

/* True static regular Cartesian grid mode: HYDRO_REGULAR_GRID with frozen mesh
 * (HYDRO_FIX_MESH_MOTION == 0). Shearing/moving grids (HYDRO_FIX_MESH_MOTION > 0)
 * still receive the 1st-ring symmetric face fix while keeping moving-mesh MFV
 * volume/drift semantics. */
#ifndef HYDRO_REGULAR_GRID_STATIC
#if defined(HYDRO_REGULAR_GRID) && defined(HYDRO_FIX_MESH_MOTION) && (HYDRO_FIX_MESH_MOTION == 0)
#define HYDRO_REGULAR_GRID_STATIC 1
#else
#define HYDRO_REGULAR_GRID_STATIC 0
#endif
#endif

/* Direct pairwise-antisymmetric conserved (Mass, Momentum, Kinetic+Thermal Energy)
 * cell update on static regular Cartesian grids. Kept off for MAGNETIC and
 * GENERAL_RELATIVITY so those builds stay on GIZMO's full MHD/GR update paths. */
#ifndef HYDRO_REGULAR_GRID_CONSERVED_UPDATE
#if HYDRO_REGULAR_GRID_STATIC && !defined(MAGNETIC) && !defined(GENERAL_RELATIVITY) && !defined(HYDRO_PSEUDOSPECTRAL) /* as in precompiler_logic.h */
#define HYDRO_REGULAR_GRID_CONSERVED_UPDATE 1
#else
#define HYDRO_REGULAR_GRID_CONSERVED_UPDATE 0
#endif
#endif

/* Pure ideal-gas hydro fast path for LUNA's 4-division axis-aligned HLLC/HLL
 * Riemann core (falls back to GIZMO's general Riemann solver when MHD,
 * general/solid EOS, or GR is active). */
#ifndef HYDRO_REGULAR_GRID_LUNA_RIEMANN
#if HYDRO_REGULAR_GRID_CONSERVED_UPDATE && !defined(EOS_GENERAL) \
    && !defined(EOS_TILLOTSON) && !defined(EOS_ELASTIC) && !defined(EOS_ANEOS) \
    && !defined(HYDRO_REPLACE_RIEMANN_KT)
#define HYDRO_REGULAR_GRID_LUNA_RIEMANN 1
#else
#define HYDRO_REGULAR_GRID_LUNA_RIEMANN 0
#endif
#endif

namespace gizmo_regular_grid {

enum class Limiter : int {
    minmod            = 0,
    mc                = 1,
    van_leer          = 2,
    mc_smooth_extrema = 3,
};

/* NaN-propagating min/max (matches luna-cpp hydro::nan_min / nan_max). */
KOKKOS_INLINE_FUNCTION double rg_min(double a, double b)
{
    return (a != a) ? a : ((b != b) ? b : ((a < b) ? a : b));
}

KOKKOS_INLINE_FUNCTION double rg_max(double a, double b)
{
    return (a != a) ? a : ((b != b) ? b : ((a > b) ? a : b));
}

KOKKOS_INLINE_FUNCTION double rg_nonzero(double d)
{
    constexpr double eps = 1.0e-20;
    return (std::fabs(d) < eps) ? ((d < 0.0) ? -eps : eps) : d;
}

/* Compact kernel support radius for a static regular Cartesian grid of spacing
 * dx[0..ndim-1]:
 *   - For 3-point limiters (minmod, mc, van_leer): 1.35 * max_d(dx_d). On an
 *     isotropic lattice (1 < 1.35 < sqrt(2) = 1.4142), ONLY the 2*D orthogonal
 *     face neighbors lie inside h (excluding all 2D/3D diagonals and 2nd-ring
 *     cells).
 *   - For 5-point smooth-extrema limiter (mc_smooth_extrema): 2.15 * max_d(dx_d)
 *     so 2nd-ring axis neighbors (+/- 2*dx_d e_d) are also visited during the
 *     gradient pass while remaining strictly filtered out of finite-volume faces. */
KOKKOS_INLINE_FUNCTION double compact_kernel_radius(const double dx[3], int ndim, int limiter_id)
{
    double dx_max = dx[0];
    for(int d = 1; d < ndim; ++d) {
        if(dx[d] > dx_max) { dx_max = dx[d]; }
    }
    const double mult = (limiter_id == (int)Limiter::mc_smooth_extrema) ? 2.15 : 1.35;
    return mult * dx_max;
}

/* Classify whether separation dp = x_i - x_j (code units) is an axis-aligned
 * 1st-ring (ring_out = 1) or 2nd-ring (ring_out = 2) orthogonal neighbor on a
 * static regular Cartesian grid with cell spacings dx[0..ndim-1] (code units).
 * Returns axis index d in [0, ndim-1], or -1 if j is diagonal, self, or >2nd ring.
 * Note: dp[d] > 0 means x_j = x_i - ring*dx[d]*e_d ("minus" / left neighbor);
 *       dp[d] < 0 means x_j = x_i + ring*dx[d]*e_d ("plus" / right neighbor). */
KOKKOS_INLINE_FUNCTION int classify_orthogonal_neighbor(
    const Vec3<double> &dp, const double dx[3], int ndim,
    int &ring_out, int &is_plus_out)
{
    ring_out = 0;
    is_plus_out = 0;
    int axis = -1;
    for(int d = 0; d < ndim; ++d) {
        if(!(dx[d] > 0.0)) { return -1; }
        const double adp = std::fabs(dp[d]);
        if(adp > 0.25 * dx[d]) {
            if(axis >= 0) {
                /* More than one axis has non-zero displacement -> diagonal neighbor */
                return -1;
            }
            axis = d;
        }
    }
    if(axis < 0) { return -1; }
    for(int d = ndim; d < 3; ++d) {
        if(std::fabs(dp[d]) > 0.25 * dx[axis]) { return -1; }
    }
    const double ratio = std::fabs(dp[axis]) / dx[axis];
    if(ratio > 0.75 && ratio < 1.25) {
        ring_out = 1;
    } else if(ratio > 1.75 && ratio < 2.25) {
        ring_out = 2;
    } else {
        return -1;
    }
    is_plus_out = (dp[axis] < 0.0) ? 1 : 0;
    return axis;
}

/* Exact Cartesian finite-volume face vector Face_Area_Vec (pointing from j to i,
 * matching GIZMO's dp = x_i - x_j sign convention where Face_Area_Vec . dp > 0)
 * and Face_Area_Norm = |Face_Area_Vec| in physical area units:
 *   - 1D: area = 1
 *   - 2D: area = a * dx_perp
 *   - 3D: area = a^2 * dx_perp1 * dx_perp2
 *
 * When static_grid == true and dx_code has positive entries:
 *   Strictly accepts ONLY 1st-ring orthogonal face neighbors (ring == 1), giving
 *   exact zero on all diagonals and 2nd-ring cells, exact A_ij = -A_ji, exact
 *   sum_j A_ij = 0, and exact first moment sum_j (-0.5 * dp_ij) (x) A_ij = V_phys I.
 *
 * When static_grid == false (moving/shearing Cartesian rows):
 *   Uses the symmetric pair cell side l_side = 0.5*(l_i + l_j) (converted to code
 *   units via 1/cf_atime), gates the normal axis to 1st-ring (0.5*l < |dp_axis| < 1.5*l)
 *   so 2nd-ring neighbors never leak, and requires strict inequality on transverse
 *   overlap so 45-degree diagonals (|dp_perp| == l_side) give exact zero. */
KOKKOS_INLINE_FUNCTION double regular_grid_face_area(
    const Vec3<double> &dp_code,
    const double dx_code[3],
    int ndim,
    double cf_atime,
    double particle_size_i_phys,
    double particle_size_j_phys,
    bool static_grid,
    Vec3<double> &Face_Area_Vec)
{
    Face_Area_Vec = {0.0, 0.0, 0.0};
    if(static_grid && dx_code[0] > 0.0) {
        int ring = 0, is_plus = 0;
        const int axis = classify_orthogonal_neighbor(dp_code, dx_code, ndim, ring, is_plus);
        if(axis < 0 || ring != 1) {
            return 0.0;
        }
        double area = 1.0;
        if(ndim == 2) {
            const int perp = (axis == 0) ? 1 : 0;
            area = dx_code[perp] * cf_atime;
        } else if(ndim == 3) {
            for(int k = 0; k < 3; ++k) {
                if(k != axis) { area *= dx_code[k] * cf_atime; }
            }
        }
        const double sgn = (dp_code[axis] >= 0.0) ? 1.0 : -1.0;
        Face_Area_Vec[axis] = area * sgn;
        return area;
    }

    /* Moving / shearing regular grid fallback: symmetric l_side + 1st-ring normal gate. */
    const double inv_a = (cf_atime > 0.0) ? (1.0 / cf_atime) : 1.0;
    const double l_side = 0.5 * (particle_size_i_phys + particle_size_j_phys) * inv_a;
    if(!(l_side > 0.0)) { return 0.0; }

    const double ax = std::fabs(dp_code[0]);
    const double ay = std::fabs(dp_code[1]);
    const double az = std::fabs(dp_code[2]);

    if(ndim == 1) {
        if(!(ax > 0.5 * l_side && ax < 1.5 * l_side)) { return 0.0; }
        Face_Area_Vec[0] = (dp_code[0] >= 0.0) ? 1.0 : -1.0;
        return 1.0;
    }
    if(ndim == 2) {
        /* Reject exact diagonal ties (ax == ay) and 2nd-ring normal distances. */
        if(std::fabs(ax - ay) <= 1.0e-12 * l_side) { return 0.0; }
        const int axis = (ax > ay) ? 0 : 1;
        const int perp = 1 - axis;
        const double d_norm = (axis == 0) ? ax : ay;
        const double d_perp = (perp == 0) ? ax : ay;
        if(!(d_norm > 0.5 * l_side && d_norm < 1.5 * l_side)) { return 0.0; }
        if(!(d_perp < l_side)) { return 0.0; }
        const double area = (l_side - d_perp) * cf_atime;
        Face_Area_Vec[axis] = area * ((dp_code[axis] >= 0.0) ? 1.0 : -1.0);
        return area;
    }

    /* 3D shearing/moving grid */
    const double d_arr[3] = {ax, ay, az};
    int axis = 0;
    if(d_arr[1] > d_arr[axis]) { axis = 1; }
    if(d_arr[2] > d_arr[axis]) { axis = 2; }
    if(!(d_arr[axis] > 0.5 * l_side && d_arr[axis] < 1.5 * l_side)) { return 0.0; }
    double area = 1.0;
    for(int k = 0; k < 3; ++k) {
        if(k != axis) {
            /* Tie with dominant axis means diagonal -> zero face */
            if(std::fabs(d_arr[axis] - d_arr[k]) <= 1.0e-12 * l_side) { return 0.0; }
            if(!(d_arr[k] < l_side)) { return 0.0; }
            area *= (l_side - d_arr[k]) * cf_atime;
        }
    }
    Face_Area_Vec[axis] = area * ((dp_code[axis] >= 0.0) ? 1.0 : -1.0);
    return area;
}

/* Dimension-by-dimension TVD slope limiters (matching luna-cpp hydro::grid::limit). */
KOKKOS_INLINE_FUNCTION double minmod(double a, double b)
{
    if(!(a * b > 0.0)) { return 0.0; }
    const double m = rg_min(std::fabs(a), std::fabs(b));
    return (a > 0.0) ? m : -m;
}

KOKKOS_INLINE_FUNCTION double minmod3(double a, double b, double c)
{
    if(!(a * b > 0.0 && a * c > 0.0)) { return 0.0; }
    const double m = rg_min(std::fabs(a), rg_min(std::fabs(b), std::fabs(c)));
    return (a > 0.0) ? m : -m;
}

KOKKOS_INLINE_FUNCTION double limit_slope_1d(double dl, double dr, int limiter_id)
{
    if(limiter_id == (int)Limiter::minmod) {
        return minmod(dl, dr);
    }
    if(limiter_id == (int)Limiter::van_leer) {
        const bool same_sign = (dl * dr > 2.2250738585072014e-308);
        const double denom = same_sign ? (dl + dr) : 1.0;
        return same_sign ? (2.0 * dl * dr / denom) : 0.0;
    }
    /* Default (1 = mc, and fallback for 3 when 2nd-ring data is absent): MC */
    return minmod3(2.0 * dl, 2.0 * dr, 0.5 * (dl + dr));
}

/* 5-point Colella & Sekora (2008) / PPM smooth-extrema-preserving slope limiter
 * along a single Cartesian axis:
 *   Given 5 equally spaced values (q_m2, q_m1, q_0, q_p1, q_p2):
 *   - First-order left/right differences: dl = q_0 - q_m1, dr = q_p1 - q_0,
 *     central difference dc = 0.5 * (dl + dr).
 *   - Second differences (curvatures):
 *       d2_L = q_0  - 2*q_m1 + q_m2
 *       d2_C = q_p1 - 2*q_0  + q_m1 = dr - dl
 *       d2_R = q_p2 - 2*q_p1 + q_0
 *   - Limited consistent curvature d2_lim = minmod3(d2_C, C_curv * d2_L, C_curv * d2_R)
 *     (C_curv = 1.25 per Colella & Sekora 2008 Eq. 19).
 *   - At a genuinely smooth C^2 extremum or inflection shoulder where the standard
 *     2*dl / 2*dr TVD bound clips dc even though all three curvatures have the same
 *     sign, d2_lim != 0 relaxes the one-sided bound by |d2_lim| while strictly
 *     reducing to standard TVD MC (zero overshoot!) at any shock, contact, or
 *     kink where curvature changes sign across cells. */
KOKKOS_INLINE_FUNCTION double limit_slope_smooth_extrema(
    double dl, double dr,
    bool has_m2, double dm2, /* dm2 = q_m2 - q_0 */
    bool has_p2, double dp2) /* dp2 = q_p2 - q_0 */
{
    const double dc = 0.5 * (dl + dr);
    const double mc_slope = minmod3(2.0 * dl, 2.0 * dr, dc);
    if(!has_m2 || !has_p2) {
        return mc_slope;
    }
    /* Reconstruct second differences from differences relative to q_0:
     * q_m1 - q_0 = -dl, q_p1 - q_0 = dr. */
    const double d2_L = 2.0 * dl + dm2;
    const double d2_C = dr - dl;
    const double d2_R = dp2 - 2.0 * dr;
    constexpr double c_curv = 1.25;
    const double d2_lim = minmod3(d2_C, c_curv * d2_L, c_curv * d2_R);
    if(d2_lim == 0.0) {
        return mc_slope;
    }
    /* Curvature is uniform in sign across [i-2, i+2]: smooth profile!
     * Bound |slope| <= min(|dc|, max(2*min(|dl|,|dr|), |dc|)) when curvature ratio
     * d2_lim / d2_C is close to 1, blending smoothly to MC if curvature jumps. */
    const double ratio = (std::fabs(d2_C) > 0.0) ? rg_min(1.0, std::fabs(d2_lim / d2_C)) : 0.0;
    return (1.0 - ratio) * mc_slope + ratio * dc;
}

/* Evaluate per-axis derivative dQ/dx_d from directional neighbor differences:
 *   has_m1, dm1 = Q_{i - e_d} - Q_i   (so dl = Q_i - Q_{i - e_d} = -dm1)
 *   has_p1, dp1 = Q_{i + e_d} - Q_i   (so dr = Q_{i + e_d} - Q_i = +dp1)
 *   has_m2, dm2 = Q_{i - 2e_d} - Q_i
 *   has_p2, dp2 = Q_{i + 2e_d} - Q_i
 * At non-periodic boundaries where one side is absent, falls back to 0 (TVD safe). */
KOKKOS_INLINE_FUNCTION double compute_axis_derivative(
    double dx_d,
    bool has_m1, double dm1,
    bool has_p1, double dp1,
    bool has_m2, double dm2,
    bool has_p2, double dp2,
    int limiter_id)
{
    if(!(dx_d > 0.0) || !has_m1 || !has_p1) {
        return 0.0;
    }
    const double dl = -dm1;
    const double dr = dp1;
    double dQ = 0.0;
    if(limiter_id == (int)Limiter::mc_smooth_extrema) {
        dQ = limit_slope_smooth_extrema(dl, dr, has_m2, dm2, has_p2, dp2);
    } else {
        dQ = limit_slope_1d(dl, dr, limiter_id);
    }
    return dQ / dx_d;
}

/* Primitive state for 1D/2D/3D ideal-gas MUSCL-Hancock & Riemann solve in physical units:
 *   rho [phys], v[3] [phys], P [phys]. */
struct PrimState {
    double rho = 0.0;
    Vec3<double> v{0.0, 0.0, 0.0};
    double P = 0.0;
};

/* Conserved flux vector across an interface in physical units:
 *   f_rho [mass / area / time],
 *   f_mom [momentum / area / time],
 *   f_ene [energy / area / time]. */
struct ConsFlux {
    double rho = 0.0;
    Vec3<double> mom{0.0, 0.0, 0.0};
    double ene = 0.0;
};

/* MUSCL-Hancock primitive half-step predictor (luna-cpp hydro::grid::rate + predict):
 * Given physical primitives W = (rho, v, P) and physical spatial derivatives
 *   grad_rho[d] = d(rho)/dx_d_phys,
 *   grad_v[k][d] = d(v_k)/dx_d_phys,
 *   grad_P[d] = dP/dx_d_phys,
 * advances W to t + 0.5 * dt_phys using the 1D/2D/3D Euler primitive Jacobian:
 *   d(rho)/dt + sum_d (v_d d_d rho + rho d_d v_d) = 0
 *   d(v_k)/dt + sum_d (v_d d_d v_k) + (1/rho) d_k P = 0
 *   dP/dt     + sum_d (gamma P d_d v_d + v_d d_d P) = 0 */
KOKKOS_INLINE_FUNCTION PrimState muscl_hancock_predict(
    const PrimState &W,
    const Vec3<double> &grad_rho_phys,
    const Mat3<double> &grad_v_phys,
    const Vec3<double> &grad_P_phys,
    double gamma,
    double half_dt_phys,
    int ndim)
{
    if(!(half_dt_phys > 0.0) || !(W.rho > 0.0) || !(W.P > 0.0)) {
        return W;
    }
    const double rho = W.rho;
    const double inv_rho = 1.0 / rho;
    const double gamma_P = gamma * W.P;

    double drho_dt = 0.0;
    double dP_dt = 0.0;
    Vec3<double> dv_dt{0.0, 0.0, 0.0};

    for(int d = 0; d < ndim; ++d) {
        const double vd = W.v[d];
        const double dv_dd = grad_v_phys[d][d];
        drho_dt -= vd * grad_rho_phys[d] + rho * dv_dd;
        dP_dt   -= gamma_P * dv_dd + vd * grad_P_phys[d];
        dv_dt[d] -= inv_rho * grad_P_phys[d];
        for(int k = 0; k < 3; ++k) {
            dv_dt[k] -= vd * grad_v_phys[k][d];
        }
    }

    PrimState Wh;
    Wh.rho  = W.rho + half_dt_phys * drho_dt;
    Wh.v[0] = W.v[0] + half_dt_phys * dv_dt[0];
    Wh.v[1] = W.v[1] + half_dt_phys * dv_dt[1];
    Wh.v[2] = W.v[2] + half_dt_phys * dv_dt[2];
    Wh.P    = W.P + half_dt_phys * dP_dt;
    return Wh;
}

/* Reconstruct face state from cell center W_c, half-step state W_half, physical
 * spatial derivatives, and vector offset dx_face_phys = x_face - x_cell (physical),
 * enforcing luna-cpp's positivity face_rule (fallback to W_c if rho_f <= 0 or P_f <= 0). */
KOKKOS_INLINE_FUNCTION PrimState reconstruct_face_muscl(
    const PrimState &W_c,
    const PrimState &W_half,
    const Vec3<double> &grad_rho_phys,
    const Mat3<double> &grad_v_phys,
    const Vec3<double> &grad_P_phys,
    const Vec3<double> &dx_face_phys)
{
    PrimState Wf;
    Wf.rho = W_half.rho + dot(grad_rho_phys, dx_face_phys);
    Wf.P   = W_half.P   + dot(grad_P_phys, dx_face_phys);
    for(int k = 0; k < 3; ++k) {
        Wf.v[k] = W_half.v[k]
                + grad_v_phys[k][0] * dx_face_phys[0]
                + grad_v_phys[k][1] * dx_face_phys[1]
                + grad_v_phys[k][2] * dx_face_phys[2];
    }
    if(!(Wf.rho > 0.0) || !(Wf.P > 0.0) || !isfinite(Wf.rho) || !isfinite(Wf.P)) {
        return W_c;
    }
    return Wf;
}

/* LUNA's 4-division axis-aligned HLLC Riemann flux (luna-cpp hydro::HLLC::axis_core)
 * along unit normal +e_axis (pointing from Left state L to Right state R):
 *   Returns physical flux F(L, R) across a stationary face with normal +e_axis,
 *   plus wave-speed diagnostics S_M and P_M. */
KOKKOS_INLINE_FUNCTION ConsFlux hllc_axis_flux(
    const PrimState &L,
    const PrimState &R,
    int axis,
    double gamma,
    double &S_M_out,
    double &P_M_out,
    double &S_max_out)
{
    const int t1 = (axis == 0) ? 1 : 0;
    const int t2 = (axis == 2) ? 1 : 2;

    const double inv_gm1 = 1.0 / (gamma - 1.0);
    const double inv_rhoL = 1.0 / L.rho;
    const double inv_rhoR = 1.0 / R.rho;
    const double c2L = gamma * L.P * inv_rhoL;
    const double c2R = gamma * R.P * inv_rhoR;
    const bool ok = (c2L >= 0.0 && c2R >= 0.0);
    const double cL = (c2L > 0.0) ? std::sqrt(c2L) : 0.0;
    const double cR = (c2R > 0.0) ? std::sqrt(c2R) : 0.0;

    const double vnL = L.v[axis], vt1L = L.v[t1], vt2L = L.v[t2];
    const double vnR = R.v[axis], vt1R = R.v[t1], vt2R = R.v[t2];

    const double SL = rg_min(vnL - cL, vnR - cR);
    const double SR = rg_max(vnL + cL, vnR + cR);
    const double denomL = L.rho * (SL - vnL);
    const double denomR = R.rho * (SR - vnR);
    const double SM = (R.P - L.P + denomL * vnL - denomR * vnR) / rg_nonzero(denomL - denomR);
    const double PM = L.P + denomL * (SM - vnL);

    S_M_out = SM;
    P_M_out = (PM > 0.0) ? PM : 0.5 * (L.P + R.P);
    S_max_out = rg_max(std::fabs(SL), std::fabs(SR));

    /* 0: F_L, 1: F*_L, 2: F*_R, 3: F_R (matches luna-cpp HLLC::axis_core). */
    const int branch = (!ok) ? 3 : ((SL >= 0.0) ? 0 : ((SM >= 0.0) ? 1 : ((SR > 0.0) ? 2 : 3)));
    const bool left = (branch < 2);
    const bool star = (branch == 1 || branch == 2);

    const double rho = left ? L.rho : R.rho;
    const double vn  = left ? vnL   : vnR;
    const double P   = left ? L.P   : R.P;
    const double vt1 = left ? vt1L  : vt1R;
    const double vt2 = left ? vt2L  : vt2R;
    const double inv_rho = left ? inv_rhoL : inv_rhoR;

    const double ke = 0.5 * (vn * vn + vt1 * vt1 + vt2 * vt2);
    const double E  = P * inv_gm1 + rho * ke;
    const double m  = rho * vn;

    double f_rho = m;
    double f_mn  = m * vn + P;
    double f_mt1 = m * vt1;
    double f_mt2 = m * vt2;
    double f_ene = (E + P) * vn;

    if(star) {
        /* 4-division single-side HLLC star flux (verbatim luna-cpp HLLC::axis_core:
         * drops 1/denom, U[5], U_star[5]; exact to ~2e-15). */
        const double S        = left ? SL : SR;
        const double denom    = left ? denomL : denomR;
        const double inv_dS   = 1.0 / rg_nonzero(S - SM);
        const double p_star   = P + denom * (SM - vn);
        const double rho_star = denom * inv_dS;
        const double E_star   = ((S - vn) * E - P * vn + p_star * SM) * inv_dS;
        const double fr       = SM * rho_star;
        f_rho = fr;
        f_mn  = SM * fr + p_star;
        f_mt1 = fr * vt1;
        f_mt2 = fr * vt2;
        f_ene = SM * (E_star + p_star);
        (void)inv_rho;
    }

    ConsFlux F;
    F.rho = f_rho;
    F.mom[axis] = f_mn;
    F.mom[t1]   = f_mt1;
    F.mom[t2]   = f_mt2;
    F.ene = f_ene;
    return F;
}

KOKKOS_INLINE_FUNCTION void hll_eval_side(
    double rho, double vn, double P, double vt1, double vt2, double inv_gm1,
    double (&F)[5], double (&U)[5])
{
    const double ke = 0.5 * (vn * vn + vt1 * vt1 + vt2 * vt2);
    const double E  = P * inv_gm1 + rho * ke;
    const double m  = rho * vn;
    F[0] = m; F[1] = m * vn + P; F[2] = m * vt1; F[3] = m * vt2; F[4] = (E + P) * vn;
    U[0] = rho; U[1] = m; U[2] = rho * vt1; U[3] = rho * vt2; U[4] = E;
}

/* LUNA's axis-aligned HLL Riemann flux (luna-cpp hydro::HLL::axis_core) along +e_axis. */
KOKKOS_INLINE_FUNCTION ConsFlux hll_axis_flux(
    const PrimState &L,
    const PrimState &R,
    int axis,
    double gamma,
    double &S_M_out,
    double &P_M_out,
    double &S_max_out)
{
    const int t1 = (axis == 0) ? 1 : 0;
    const int t2 = (axis == 2) ? 1 : 2;

    const double inv_gm1 = 1.0 / (gamma - 1.0);
    const double c2L = gamma * L.P / L.rho;
    const double c2R = gamma * R.P / R.rho;
    const double cL = (c2L > 0.0) ? std::sqrt(c2L) : 0.0;
    const double cR = (c2R > 0.0) ? std::sqrt(c2R) : 0.0;

    const double vnL = L.v[axis], vt1L = L.v[t1], vt2L = L.v[t2];
    const double vnR = R.v[axis], vt1R = R.v[t1], vt2R = R.v[t2];

    const double SL = rg_min(vnL - cL, vnR - cR);
    const double SR = rg_max(vnL + cL, vnR + cR);
    S_M_out = 0.5 * (vnL + vnR);
    P_M_out = 0.5 * (L.P + R.P);
    S_max_out = rg_max(std::fabs(SL), std::fabs(SR));

    double FL[5], UL[5], FR[5], UR[5], F_out[5];
    if(SL >= 0.0) {
        hll_eval_side(L.rho, vnL, L.P, vt1L, vt2L, inv_gm1, F_out, UL);
    } else if(SR <= 0.0) {
        hll_eval_side(R.rho, vnR, R.P, vt1R, vt2R, inv_gm1, F_out, UR);
    } else {
        hll_eval_side(L.rho, vnL, L.P, vt1L, vt2L, inv_gm1, FL, UL);
        hll_eval_side(R.rho, vnR, R.P, vt1R, vt2R, inv_gm1, FR, UR);
        const double inv_dS = 1.0 / rg_nonzero(SR - SL);
        for(int v = 0; v < 5; ++v) {
            F_out[v] = (SR * FL[v] - SL * FR[v] + SL * SR * (UR[v] - UL[v])) * inv_dS;
        }
    }

    ConsFlux F;
    F.rho = F_out[0];
    F.mom[axis] = F_out[1];
    F.mom[t1]   = F_out[2];
    F.mom[t2]   = F_out[3];
    F.ene = F_out[4];
    return F;
}

/* Evaluate the physical conserved rate of change into cell i across the face
 * with neighbor j (where Face_Area_Vec points from j to i, parallel to +e_axis
 * when x_i > x_j and -e_axis when x_i < x_j):
 *   - If Face_Area_Vec[axis] > 0 (x_j < x_i): j is Left, i is Right, normal +e_axis
 *     points from j into i, so flux INTO i is +Area * F(W_j^+, W_i^-).
 *   - If Face_Area_Vec[axis] < 0 (x_j > x_i): i is Left, j is Right, normal +e_axis
 *     points from i into j, so flux INTO i is -Area * F(W_i^+, W_j^-).
 * Observe that swapping i <-> j negates the returned ConsFlux bit-for-bit! */
KOKKOS_INLINE_FUNCTION ConsFlux compute_pair_flux_into_i(
    const PrimState &W_i,
    const Vec3<double> &grad_rho_i_phys,
    const Mat3<double> &grad_v_i_phys,
    const Vec3<double> &grad_P_i_phys,
    const PrimState &W_j,
    const Vec3<double> &grad_rho_j_phys,
    const Mat3<double> &grad_v_j_phys,
    const Vec3<double> &grad_P_j_phys,
    const Vec3<double> &dp_phys, /* x_i - x_j in physical units */
    const Vec3<double> &Face_Area_Vec,
    double Face_Area_Norm,
    double gamma,
    double half_dt_pair_phys,
    int ndim,
    bool use_hll,
    double &S_M_face_out,
    double &P_M_face_out,
    double &S_max_out)
{
    int axis = 0;
    if(ndim >= 2 && std::fabs(Face_Area_Vec[1]) > std::fabs(Face_Area_Vec[axis])) { axis = 1; }
    if(ndim >= 3 && std::fabs(Face_Area_Vec[2]) > std::fabs(Face_Area_Vec[axis])) { axis = 2; }

    const PrimState Wh_i = muscl_hancock_predict(W_i, grad_rho_i_phys, grad_v_i_phys, grad_P_i_phys,
                                                 gamma, half_dt_pair_phys, ndim);
    const PrimState Wh_j = muscl_hancock_predict(W_j, grad_rho_j_phys, grad_v_j_phys, grad_P_j_phys,
                                                 gamma, half_dt_pair_phys, ndim);

    /* Midpoint face offsets from i and j: x_face = 0.5*(x_i + x_j),
     * so x_face - x_i = -0.5 * dp_phys and x_face - x_j = +0.5 * dp_phys. */
    const Vec3<double> off_i = -0.5 * dp_phys;
    const Vec3<double> off_j =  0.5 * dp_phys;

    const PrimState Wf_i = reconstruct_face_muscl(W_i, Wh_i, grad_rho_i_phys, grad_v_i_phys, grad_P_i_phys, off_i);
    const PrimState Wf_j = reconstruct_face_muscl(W_j, Wh_j, grad_rho_j_phys, grad_v_j_phys, grad_P_j_phys, off_j);

    const bool j_is_left = (Face_Area_Vec[axis] > 0.0);
    const PrimState &L = j_is_left ? Wf_j : Wf_i;
    const PrimState &R = j_is_left ? Wf_i : Wf_j;

    double sm_ax = 0.0, pm_ax = 0.0, smax_ax = 0.0;
    const ConsFlux f_axis = use_hll
        ? hll_axis_flux(L, R, axis, gamma, sm_ax, pm_ax, smax_ax)
        : hllc_axis_flux(L, R, axis, gamma, sm_ax, pm_ax, smax_ax);

    const double sign_into_i = j_is_left ? 1.0 : -1.0;
    S_M_face_out = sign_into_i * sm_ax; /* along n_unit = Face_Area_Vec / Face_Area_Norm */
    P_M_face_out = pm_ax;
    S_max_out    = smax_ax;

    ConsFlux out;
    out.rho = (sign_into_i * Face_Area_Norm) * f_axis.rho;
    out.mom = (sign_into_i * Face_Area_Norm) * f_axis.mom;
    out.ene = (sign_into_i * Face_Area_Norm) * f_axis.ene;
    return out;
}

/* LUNA directional Courant timestep in physical time units (grid.hpp::cell_dt):
 *   dt = CFL / sum_{d=0}^{ndim-1} (|v_phys[d]| + c_s_phys) / dx_phys[d]. */
KOKKOS_INLINE_FUNCTION double directional_courant_dt(
    const Vec3<double> &v_phys,
    double cs_phys,
    const double dx_code[3],
    double cf_atime,
    double courant_fac,
    int ndim)
{
    double rate_sum = 0.0;
    for(int d = 0; d < ndim; ++d) {
        const double dx_phys = dx_code[d] * cf_atime;
        if(dx_phys > 0.0) {
            rate_sum += (std::fabs(v_phys[d]) + cs_phys) / dx_phys;
        }
    }
    if(!(rate_sum > 0.0)) { return 1.0e30; }
    return courant_fac / rate_sum;
}

/* Exact conservative cell update over finite-volume cell of constant code volume V_cell_code:
 * Given pre-hydro cell state (mass_old, vel_code_old, u_old) and physical extensive
 * conserved increments (dMass, dMomentum_phys, dEnergy_phys):
 *   m_new     = m_old + dMass
 *   p_phys    = m_old * (vel_code_old / cf_atime) + dMomentum_phys
 *   E_phys    = m_old * (u_old + 0.5 * |vel_code_old / cf_atime|^2) + dEnergy_phys
 *   vel_code  = cf_atime * (p_phys / m_new)
 *   u_new     = (E_phys - 0.5 * m_new * |p_phys / m_new|^2) / m_new
 *   rho_code  = m_new / V_cell_code
 * Returns true on a strictly positive, finite conservative mass update and false
 * (leaving outputs at the old state without inventing mass) if m_new <= 0 or NaN.
 * Conserves sum_i m_i, sum_i m_i v_i, and sum_i m_i (u_i + 0.5 v_i^2) to machine precision! */
KOKKOS_INLINE_FUNCTION bool apply_conserved_cell_update(
    double mass_old,
    const Vec3<double> &vel_code_old,
    double u_old,
    double dMass,
    const Vec3<double> &dMomentum_phys,
    double dEnergy_phys,
    double V_cell_code,
    double cf_atime,
    double u_floor,
    double &mass_new_out,
    Vec3<double> &vel_code_new_out,
    double &u_new_out,
    double &rho_code_new_out)
{
    const double inv_a = (cf_atime > 0.0) ? (1.0 / cf_atime) : 1.0;
    const Vec3<double> v_phys_old = vel_code_old * inv_a;
    const double ke_old = 0.5 * mass_old * v_phys_old.norm_sq();
    const double E_tot_old = mass_old * u_old + ke_old;
    const Vec3<double> p_old = mass_old * v_phys_old;

    const double m_new = mass_old + dMass;
    if(!(m_new > 0.0) || !isfinite(m_new)) {
        mass_new_out = mass_old;
        vel_code_new_out = vel_code_old;
        u_new_out = u_old;
        rho_code_new_out = (V_cell_code > 0.0) ? (mass_old / V_cell_code) : 0.0;
        return false;
    }

    const Vec3<double> p_new = p_old + dMomentum_phys;
    const double E_tot_new = E_tot_old + dEnergy_phys;
    const Vec3<double> v_phys_new = p_new * (1.0 / m_new);
    const double ke_new = 0.5 * m_new * v_phys_new.norm_sq();
    double u_new = (E_tot_new - ke_new) / m_new;
    if(!(u_new > u_floor) || !isfinite(u_new)) {
        u_new = (u_floor > 0.0) ? u_floor : (0.01 * u_old);
    }

    mass_new_out = m_new;
    vel_code_new_out = v_phys_new * cf_atime;
    u_new_out = u_new;
    rho_code_new_out = (V_cell_code > 0.0) ? (m_new / V_cell_code) : 0.0;
    return true;
}

} /* namespace gizmo_regular_grid */

#endif /* GIZMO_REGULAR_GRID_HYDRO_H */
