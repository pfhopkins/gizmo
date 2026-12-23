/* differentiable_hydro_mhd.h -- Kokkos device-callable adjoint microkernels
 * and Griewank-Walther Revolve scheduler for GIZMO's MFM/MFV Hydro & Ideal MHD
 * pipeline (HYDRO_DIFFERENTIABLE).
 *
 * Every adjoint kernel in this header differentiates GIZMO's actual forward
 * equations in:
 *   - hydro/density_loop.h          (KernelRadius IFT, Density, NV_T inverse, DrkernNgbFactor)
 *   - hydro/gradient_functions.h    (least-squares gradients + local_slopelimiter_3_impl)
 *   - hydro/compute_finitevol_faces_functions.h  (MFM/MFV face area + Lanson-Vila + RSPH fallback)
 *   - hydro/reconstruct_face_states.h            (pairwise overshoot/midpoint face limiter)
 *   - hydro/reimann.h               (HLLC hydro & HLLD+Dedner MHD Riemann solvers)
 *   - hydro/hydro_core_meshless_functions.h      (frame de-boost + MFM entropic switch)
 *   - hydro/hydro_toplevel.cc       (Powell div(B), Dedner phi, primitive rate reduction)
 *   - core/kick_functions.h & core/drift_particle_functions.h (KDK kicks & drift)
 *
 * All pair/cell adjoints are allocation-free KOKKOS_INLINE_FUNCTION routines
 * that run directly over GIZMO's live P[], CellP[], and corridor CSR.
 */

#ifndef GIZMO_DIFFERENTIABLE_HYDRO_MHD_H
#define GIZMO_DIFFERENTIABLE_HYDRO_MHD_H

#include <cmath>
#include <cstdint>
#include <Kokkos_Core.hpp>

namespace gizmo_diff {

/* ============================================================================
 * 1. Griewank & Walther (2000) Revolve Binomial Checkpointing Schedule
 * ============================================================================ */
struct RevolveSchedule {
    static long long binom_max_steps(int snaps, int reps)
    {
        if(snaps <= 0 || reps < 0) {return 0;}
        long long res = 1;
        for(int i = 1; i <= snaps; ++i)
        {
            res = res * (reps + i) / i;
            if(res > 1000000000LL) {return 1000000000LL;}
        }
        return res;
    }

    static int choose_jump(int steps, int snaps)
    {
        if(steps <= 1 || snaps <= 1) {return steps;}
        int reps = 0;
        while(binom_max_steps(snaps, reps) < steps) {++reps;}
        if(reps == 0) {return 1;}
        long long jump = binom_max_steps(snaps - 1, reps - 1);
        if(jump < 1) {jump = 1;}
        if(jump >= steps) {jump = steps - 1;}
        return static_cast<int>(jump);
    }
};

/* ============================================================================
 * 2. Exact Second Radial Kernel Derivative d^2 W / dr^2 (for DrkernNgbFactor
 *    and MFM entropic-switch PdV adjoints, matching mesh/kernel.h)
 * ============================================================================ */
KOKKOS_INLINE_FUNCTION
void kernel_derivs_with_d2w(double r, double h, double &wk, double &dwk_dr,
                            double &dwk_dh, double &d2wk_dr2, double &d2wk_drdh)
{
    if(!(r < h) || !(h > 0.0))
    {
        wk = dwk_dr = dwk_dh = d2wk_dr2 = d2wk_drdh = 0.0;
        return;
    }
    double hinv = 0.0, hinv3 = 0.0, hinv4 = 0.0;
    kernel_hinv(h, &hinv, &hinv3, &hinv4);
    const double u = r * hinv;
    kernel_main(u, hinv3, hinv4, &wk, &dwk_dr, 0);
    /* Euler homogeneity: W(r, h) = h^{-d} W_hat(r/h) => dW/dh = -(d/h * W + u * dW/dr) */
    dwk_dh = -(NUMDIMS * hinv * wk + u * dwk_dr);

#if (KERNEL_FUNCTION == 3)
    /* Exact Morris (1996) / GIZMO cubic spline 2nd derivative */
    if(u < 0.5)
    {
        d2wk_dr2 = KERNEL_NORM * hinv4 * hinv * (-12.0 + 36.0 * u);
    }
    else
    {
        d2wk_dr2 = KERNEL_NORM * hinv4 * hinv * (12.0 * (1.0 - u));
    }
#elif (KERNEL_FUNCTION == 6)
    /* Exact Wendland-C2 2nd derivative */
    const double t = 1.0 - u;
#if (NUMDIMS == 1)
    d2wk_dr2 = KERNEL_NORM * hinv4 * hinv * (12.0 * t * (3.0 * u - 1.0));
#else
    d2wk_dr2 = KERNEL_NORM * hinv4 * hinv * (20.0 * t * t * (4.0 * u - 1.0));
#endif
#else
    /* Scale-invariant dimensionless central difference in u for other GIZMO kernels */
    const double du = 1.0e-5;
    const double u_lo = (u > du) ? (u - du) : 0.0;
    const double u_hi = (u + du < 1.0) ? (u + du) : 1.0;
    double w_lo = 0.0, dw_lo = 0.0, w_hi = 0.0, dw_hi = 0.0;
    kernel_main(u_lo, hinv3, hinv4, &w_lo, &dw_lo, 0);
    kernel_main(u_hi, hinv3, hinv4, &w_hi, &dw_hi, 0);
    d2wk_dr2 = (u_hi > u_lo) ? ((dw_hi - dw_lo) * hinv / (u_hi - u_lo)) : 0.0;
#endif
    /* Euler homogeneity of degree -(d+1) for dW/dr */
    d2wk_drdh = -((NUMDIMS + 1) * hinv * dwk_dr + u * d2wk_dr2);
}

/* ============================================================================
 * 3. Exact Reverse-Mode Adjoint of GIZMO's reconstruct_face_states()
 *    Matches hydro/reconstruct_face_states.h (Q_R = cell i side, Q_L = cell j side)
 * ============================================================================ */
KOKKOS_INLINE_FUNCTION
void reconstruct_face_states_adjoint(
    double q_i, const double grad_i[3], double q_j, const double grad_j[3],
    const double dist_i[3], const double dist_j[3], int mode,
    double q_l_bar, double q_r_bar,
    double &q_i_bar, double grad_i_bar[3], double &q_j_bar, double grad_j_bar[3],
    double dist_i_bar[3], double dist_j_bar[3],
    double *q_l_out = nullptr, double *q_r_out = nullptr)
{
    if(mode == 0)
    {
        if(q_r_out) {*q_r_out = q_i;}
        if(q_l_out) {*q_l_out = q_j;}
        q_i_bar += q_r_bar;
        q_j_bar += q_l_bar;
        return;
    }
    if(q_i == q_j)
    {
        if(q_r_out) {*q_r_out = q_i;}
        if(q_l_out) {*q_l_out = q_i;}
        const double half_sum = 0.5 * (q_l_bar + q_r_bar);
        q_i_bar += half_sum;
        q_j_bar += half_sum;
        return;
    }

    const double q_r0 = q_i + grad_i[0] * dist_i[0] + grad_i[1] * dist_i[1] + grad_i[2] * dist_i[2];
    const double q_l0 = q_j + grad_j[0] * dist_j[0] + grad_j[1] * dist_j[1] + grad_j[2] * dist_j[2];

    double fac_minmax = 0.5;
    double fac_meddev = 0.375;
#ifdef MAGNETIC
    if(mode == 1) {fac_minmax = 0.5; fac_meddev = 0.375;}
    if(mode == 2) {fac_minmax = 0.0; fac_meddev = 0.25;}
#else
#if (SLOPE_LIMITER_TOLERANCE == 2)
    fac_minmax = 0.75;
    fac_meddev = 0.40;
#endif
#endif
#if (SLOPE_LIMITER_TOLERANCE == 0)
    fac_minmax = 0.0;
    fac_meddev = 0.0;
#endif

    const bool i_lt_j = (q_i < q_j);
    const double q_min = i_lt_j ? q_i : q_j;
    const double q_max = i_lt_j ? q_j : q_i;
    const double q_med = 0.5 * (q_i + q_j);
    const double dq = q_max - q_min;

    const double q_max_eff_raw = q_max + fac_minmax * dq;
    const double q_min_eff_raw = q_min - fac_minmax * dq;
    double q_max_eff = q_max_eff_raw;
    double q_min_eff = q_min_eff_raw;
    const bool harm_max = (mode > 0) && (q_max < 0.0) && (q_max_eff_raw > 0.0);
    const bool harm_min = (mode > 0) && (q_min > 0.0) && (q_min_eff_raw < 0.0);
    if(harm_max) {q_max_eff = (q_max * q_max) / (2.0 * q_max - q_max_eff_raw);}
    if(harm_min) {q_min_eff = (q_min * q_min) / (2.0 * q_min - q_min_eff_raw);}

    const double q_med_max_raw = q_med + fac_meddev * dq;
    const double q_med_min_raw = q_med - fac_meddev * dq;
    const bool cap_med_max = (q_med_max_raw > q_max_eff);
    const bool cap_med_min = (q_med_min_raw < q_min_eff);
    const double q_med_max = cap_med_max ? q_max_eff : q_med_max_raw;
    const double q_med_min = cap_med_min ? q_min_eff : q_med_min_raw;

    /* Forward clamp branches */
    double q_r = q_r0, q_l = q_l0;
    int r_branch = 0; /* 0=linear, 1=q_min_eff, 2=q_med_max, 3=q_max_eff, 4=q_med_min */
    int l_branch = 0;
    if(i_lt_j)
    {
        if(q_r < q_min_eff) {q_r = q_min_eff; r_branch = 1;}
        if(q_r > q_med_max) {q_r = q_med_max; r_branch = 2;}
        if(q_l > q_max_eff) {q_l = q_max_eff; l_branch = 3;}
        if(q_l < q_med_min) {q_l = q_med_min; l_branch = 4;}
    }
    else
    {
        if(q_r > q_max_eff) {q_r = q_max_eff; r_branch = 3;}
        if(q_r < q_med_min) {q_r = q_med_min; r_branch = 4;}
        if(q_l < q_min_eff) {q_l = q_min_eff; l_branch = 1;}
        if(q_l > q_med_max) {q_l = q_med_max; l_branch = 2;}
    }
    if(q_r_out) {*q_r_out = q_r;}
    if(q_l_out) {*q_l_out = q_l;}

    /* Reverse pass */
    double q_r0_bar = 0.0, q_l0_bar = 0.0;
    double q_min_eff_bar = 0.0, q_max_eff_bar = 0.0;
    double q_med_min_bar = 0.0, q_med_max_bar = 0.0;

    if(r_branch == 0)      {q_r0_bar += q_r_bar;}
    else if(r_branch == 1) {q_min_eff_bar += q_r_bar;}
    else if(r_branch == 2) {q_med_max_bar += q_r_bar;}
    else if(r_branch == 3) {q_max_eff_bar += q_r_bar;}
    else                   {q_med_min_bar += q_r_bar;}

    if(l_branch == 0)      {q_l0_bar += q_l_bar;}
    else if(l_branch == 1) {q_min_eff_bar += q_l_bar;}
    else if(l_branch == 2) {q_med_max_bar += q_l_bar;}
    else if(l_branch == 3) {q_max_eff_bar += q_l_bar;}
    else                   {q_med_min_bar += q_l_bar;}

    double q_med_bar = 0.0, dq_bar = 0.0;
    if(cap_med_max) {q_max_eff_bar += q_med_max_bar;}
    else            {q_med_bar += q_med_max_bar; dq_bar += fac_meddev * q_med_max_bar;}

    if(cap_med_min) {q_min_eff_bar += q_med_min_bar;}
    else            {q_med_bar += q_med_min_bar; dq_bar -= fac_meddev * q_med_min_bar;}

    double q_min_bar = 0.0, q_max_bar = 0.0;
    double q_max_eff_raw_bar = 0.0, q_min_eff_raw_bar = 0.0;
    if(harm_max)
    {
        const double den = 2.0 * q_max - q_max_eff_raw;
        const double inv_den = 1.0 / den;
        const double inv_den2 = inv_den * inv_den;
        q_max_bar += q_max_eff_bar * (2.0 * q_max * den - 2.0 * q_max * q_max) * inv_den2;
        q_max_eff_raw_bar += q_max_eff_bar * (q_max * q_max) * inv_den2;
    }
    else
    {
        q_max_eff_raw_bar += q_max_eff_bar;
    }
    if(harm_min)
    {
        const double den = 2.0 * q_min - q_min_eff_raw;
        const double inv_den = 1.0 / den;
        const double inv_den2 = inv_den * inv_den;
        q_min_bar += q_min_eff_bar * (2.0 * q_min * den - 2.0 * q_min * q_min) * inv_den2;
        q_min_eff_raw_bar += q_min_eff_bar * (q_min * q_min) * inv_den2;
    }
    else
    {
        q_min_eff_raw_bar += q_min_eff_bar;
    }

    q_max_bar += q_max_eff_raw_bar;
    dq_bar    += fac_minmax * q_max_eff_raw_bar;
    q_min_bar += q_min_eff_raw_bar;
    dq_bar    -= fac_minmax * q_min_eff_raw_bar;

    q_max_bar += dq_bar;
    q_min_bar -= dq_bar;

    q_i_bar += 0.5 * q_med_bar + (i_lt_j ? q_min_bar : q_max_bar) + q_r0_bar;
    q_j_bar += 0.5 * q_med_bar + (i_lt_j ? q_max_bar : q_min_bar) + q_l0_bar;

    for(int d = 0; d < 3; ++d)
    {
        grad_i_bar[d] += q_r0_bar * dist_i[d];
        dist_i_bar[d] += q_r0_bar * grad_i[d];
        grad_j_bar[d] += q_l0_bar * dist_j[d];
        dist_j_bar[d] += q_l0_bar * grad_j[d];
    }
}

/* ============================================================================
 * 4. Exact Reverse-Mode Adjoint of GIZMO's compute_finitevol_faces()
 *    Matches hydro/compute_finitevol_faces_functions.h (non-comoving cf_atime == 1)
 * ============================================================================ */
KOKKOS_INLINE_FUNCTION
void compute_finitevol_faces_adjoint(
    const double dp[3], double r, double v_i, double v_j,
    double wk_i, double wk_j, double dwk_i, double dwk_j,
    const SymmetricTensor2<MyDouble> &nvt_i, const SymmetricTensor2<MyDouble> &nvt_j,
    double cnum_j, double cnumcrit2,
    double particle_size_i, double particle_size_j,
    const double face_area_bar_in[3], double face_norm_bar_in, const double n_unit_bar_in[3],
    double dp_bar[3], double &v_i_bar, double &v_j_bar,
    double &wk_i_bar, double &wk_j_bar, double &dwk_i_bar, double &dwk_j_bar,
    double nvt_i_bar[6], double nvt_j_bar[6])
{
    double wt_i = v_i, wt_j = v_j;
    const double v_min = (v_i < v_j) ? v_i : v_j;
    const bool use_centered_wt = ((fabs(v_i - v_j) / v_min) / NUMDIMS > 1.25);
    const double lv_den = v_i * wk_i + v_j * wk_j;
    if(use_centered_wt)
    {
        wt_i = wt_j = v_i * v_j * (wk_i + wk_j) / lv_den;
    }

    double nvt_i_dp[3], nvt_j_dp[3];
    for(int a = 0; a < 3; ++a)
    {
        nvt_i_dp[a] = nvt_i[a][0] * dp[0] + nvt_i[a][1] * dp[1] + nvt_i[a][2] * dp[2];
        nvt_j_dp[a] = nvt_j[a][0] * dp[0] + nvt_j[a][1] * dp[1] + nvt_j[a][2] * dp[2];
    }

    double area[3];
    for(int a = 0; a < 3; ++a) {area[a] = wk_i * wt_i * nvt_i_dp[a] + wk_j * wt_j * nvt_j_dp[a];}
    double area_sq = area[0] * area[0] + area[1] * area[1] + area[2] * area[2];
    const double area_dot_dp = area[0] * dp[0] + area[1] * dp[1] + area[2] * dp[2];
    const bool use_rsph_fallback = (cnum_j * cnum_j > 1.0e12 + cnumcrit2) || (area_dot_dp < 0.0);
    double face_kernel = 0.0;
    if(use_rsph_fallback)
    {
        face_kernel = -(wt_i * v_i * dwk_i + wt_j * v_j * dwk_j) / r;
        for(int a = 0; a < 3; ++a) {area[a] = dp[a] * face_kernel;}
        area_sq = face_kernel * face_kernel * r * r;
    }
    double area_norm = sqrt(area_sq);
    if(area_norm <= 0.0) {return;}

    double area_bar[3] = {face_area_bar_in[0], face_area_bar_in[1], face_area_bar_in[2]};
    double area_norm_bar = face_norm_bar_in;
    double n_unit[3] = {area[0] / area_norm, area[1] / area_norm, area[2] / area_norm};

    /* Backprop n_unit = area / area_norm */
    const double n_dot_nb = n_unit[0] * n_unit_bar_in[0] + n_unit[1] * n_unit_bar_in[1] + n_unit[2] * n_unit_bar_in[2];
    const double inv_anorm = 1.0 / area_norm;
    for(int a = 0; a < 3; ++a)
    {
        area_bar[a] += (n_unit_bar_in[a] - n_dot_nb * n_unit[a]) * inv_anorm;
    }

#if (SLOPE_LIMITER_TOLERANCE == 0)
    const double a_max = DMIN(Get_Particle_Expected_Area(particle_size_i),
                              Get_Particle_Expected_Area(particle_size_j));
    if(area_norm > a_max)
    {
        const double scale = a_max / area_norm;
        const double a_dot_ab = area[0] * area_bar[0] + area[1] * area_bar[1] + area[2] * area_bar[2];
        for(int a = 0; a < 3; ++a) {area_bar[a] *= scale;}
        area_norm_bar = -a_dot_ab * scale * inv_anorm;
    }
#else
    (void)particle_size_i; (void)particle_size_j;
#endif

    /* Backprop area_norm = |area| */
    for(int a = 0; a < 3; ++a) {area_bar[a] += area_norm_bar * n_unit[a];}

    double wt_i_bar = 0.0, wt_j_bar = 0.0;
    if(use_rsph_fallback)
    {
        double fk_bar = 0.0;
        for(int a = 0; a < 3; ++a)
        {
            dp_bar[a] += area_bar[a] * face_kernel;
            fk_bar    += area_bar[a] * dp[a];
        }
        const double inv_r = 1.0 / r;
        const double r_bar = -fk_bar * face_kernel * inv_r;
        for(int a = 0; a < 3; ++a) {dp_bar[a] += r_bar * dp[a] * inv_r;}
        const double c_fk = -fk_bar * inv_r;
        wt_i_bar  += c_fk * v_i * dwk_i;
        v_i_bar   += c_fk * wt_i * dwk_i;
        dwk_i_bar += c_fk * wt_i * v_i;
        wt_j_bar  += c_fk * v_j * dwk_j;
        v_j_bar   += c_fk * wt_j * dwk_j;
        dwk_j_bar += c_fk * wt_j * v_j;
    }
    else
    {
        const double ci = wk_i * wt_i;
        const double cj = wk_j * wt_j;
        double dot_i = 0.0, dot_j = 0.0;
        for(int a = 0; a < 3; ++a)
        {
            dot_i += area_bar[a] * nvt_i_dp[a];
            dot_j += area_bar[a] * nvt_j_dp[a];
        }
        wk_i_bar += wt_i * dot_i;
        wt_i_bar += wk_i * dot_i;
        wk_j_bar += wt_j * dot_j;
        wt_j_bar += wk_j * dot_j;

        /* Accumulate into symmetric upper-triangular NV_T bars (00,01,02,11,12,22) and dp_bar */
        for(int a = 0; a < 3; ++a)
        {
            for(int b = 0; b < 3; ++b)
            {
                dp_bar[b] += (ci * nvt_i[a][b] + cj * nvt_j[a][b]) * area_bar[a];
                const int r_idx = (a <= b) ? a : b;
                const int c_idx = (a <= b) ? b : a;
                const int flat = (r_idx == 0) ? c_idx : ((r_idx == 1) ? (2 + c_idx) : 5);
                nvt_i_bar[flat] += ci * area_bar[a] * dp[b];
                nvt_j_bar[flat] += cj * area_bar[a] * dp[b];
            }
        }
    }

    if(use_centered_wt)
    {
        const double wt_bar = wt_i_bar + wt_j_bar;
        const double inv_den = 1.0 / lv_den;
        const double wk_sum = wk_i + wk_j;
        const double w_val = wt_i;
        v_i_bar  += wt_bar * (v_j * wk_sum - w_val * wk_i) * inv_den;
        v_j_bar  += wt_bar * (v_i * wk_sum - w_val * wk_j) * inv_den;
        wk_i_bar += wt_bar * (v_i * v_j - w_val * v_i) * inv_den;
        wk_j_bar += wt_bar * (v_i * v_j - w_val * v_j) * inv_den;
    }
    else
    {
        v_i_bar += wt_i_bar;
        v_j_bar += wt_j_bar;
    }
}

/* ============================================================================
 * 5. Exact Reverse-Mode Adjoint of GIZMO's local_slopelimiter_3_impl()
 *    Matches hydro/gradient_functions.h:960-992
 * ============================================================================ */
KOKKOS_INLINE_FUNCTION
void local_slopelimiter_adjoint(
    const double g_in[3], double valmax, double valmin, double alim, double h_lim,
    double shoot_tol, int pos_preserve, double d_max, double val_cen,
    const double g_out_bar[3],
    double g_in_bar[3], double &valmax_bar, double &valmin_bar,
    double &alim_bar, double &h_lim_bar, double &d_max_bar, double &val_cen_bar)
{
    double d_abs2 = g_in[0] * g_in[0] + g_in[1] * g_in[1] + g_in[2] * g_in[2];
    if(!(d_abs2 > 0.0))
    {
        for(int d = 0; d < 3; ++d) {g_in_bar[d] += g_out_bar[d];}
        return;
    }
    const double d_abs = sqrt(d_abs2);
    const double fabs_max = fabs(valmax);
    const double fabs_min = fabs(valmin);
    const bool swapped = (fabs_max < fabs_min);
    const double abs_max = swapped ? fabs_min : fabs_max;
    const double abs_min = swapped ? fabs_max : fabs_min;

    const double overshoot_cand = abs_min + shoot_tol * abs_max;
    const bool overshoot_capped = (overshoot_cand >= abs_max);
    const double f_corr = overshoot_capped ? abs_max : overshoot_cand;
    const double cfac_main = f_corr / (alim * h_lim * d_abs);

    double cfac = cfac_main;
    bool pos_active = false;
    int fmin_branch = 0; /* 0=val_cen, 1=0, 2=MIN_REAL*val_cen, 3=0.5*(val_cen+valmin), 4=val_cen-f_corr */
    double fmin = val_cen;
    if(pos_preserve == 1)
    {
        const double cand_a = 0.5 * (val_cen + valmin);
        const double cand_b = val_cen - f_corr;
        const bool ab_is_a = (cand_a <= cand_b);
        const double inner1 = ab_is_a ? cand_a : cand_b;
        const double floor_min = MIN_REAL_NUMBER * val_cen;
        const bool floor_wins = (floor_min >= inner1);
        const double inner2 = floor_wins ? floor_min : inner1;
        const bool zero_wins = (0.0 >= inner2);
        const double inner3 = zero_wins ? 0.0 : inner2;
        if(val_cen <= inner3)
        {
            fmin = val_cen; fmin_branch = 0;
        }
        else if(zero_wins)
        {
            fmin = 0.0; fmin_branch = 1;
        }
        else if(floor_wins)
        {
            fmin = floor_min; fmin_branch = 2;
        }
        else if(ab_is_a)
        {
            fmin = cand_a; fmin_branch = 3;
        }
        else
        {
            fmin = cand_b; fmin_branch = 4;
        }
        const double cfac_pos = ((val_cen - fmin) / d_max) / d_abs;
        if(cfac_pos < cfac)
        {
            cfac = cfac_pos;
            pos_active = true;
        }
    }

    if(!(cfac < 1.0))
    {
        for(int d = 0; d < 3; ++d) {g_in_bar[d] += g_out_bar[d];}
        return;
    }

    /* g_out = cfac * g_in */
    double cfac_bar = 0.0;
    for(int d = 0; d < 3; ++d)
    {
        g_in_bar[d] += cfac * g_out_bar[d];
        cfac_bar    += g_in[d] * g_out_bar[d];
    }

    double d_abs_bar = 0.0;
    double f_corr_bar = 0.0;
    if(pos_active)
    {
        const double inv_dd = 1.0 / (d_max * d_abs);
        const double diff = val_cen - fmin;
        val_cen_bar += cfac_bar * inv_dd;
        const double fmin_bar = -cfac_bar * inv_dd;
        d_max_bar -= cfac_bar * diff * inv_dd / d_max;
        d_abs_bar -= cfac_bar * diff * inv_dd / d_abs;

        if(fmin_branch == 0)      {val_cen_bar += fmin_bar;}
        else if(fmin_branch == 2) {val_cen_bar += MIN_REAL_NUMBER * fmin_bar;}
        else if(fmin_branch == 3) {val_cen_bar += 0.5 * fmin_bar; valmin_bar += 0.5 * fmin_bar;}
        else if(fmin_branch == 4) {val_cen_bar += fmin_bar; f_corr_bar -= fmin_bar;}
    }
    else
    {
        const double inv_den = 1.0 / (alim * h_lim * d_abs);
        f_corr_bar += cfac_bar * inv_den;
        alim_bar   -= cfac_bar * cfac_main / alim;
        h_lim_bar  -= cfac_bar * cfac_main / h_lim;
        d_abs_bar  -= cfac_bar * cfac_main / d_abs;
    }

    for(int d = 0; d < 3; ++d) {g_in_bar[d] += d_abs_bar * (g_in[d] / d_abs);}

    double abs_max_bar = 0.0, abs_min_bar = 0.0;
    if(overshoot_capped)
    {
        abs_max_bar += f_corr_bar;
    }
    else
    {
        abs_min_bar += f_corr_bar;
        abs_max_bar += shoot_tol * f_corr_bar;
    }
    const double fabs_max_bar = swapped ? abs_min_bar : abs_max_bar;
    const double fabs_min_bar = swapped ? abs_max_bar : abs_min_bar;
    if(valmax != 0.0) {valmax_bar += (valmax > 0.0 ? 1.0 : -1.0) * fabs_max_bar;}
    if(valmin != 0.0) {valmin_bar += (valmin > 0.0 ? 1.0 : -1.0) * fabs_min_bar;}
}

/* ============================================================================
 * 6. Exact Reverse-Mode Adjoint of GIZMO's HLLC Hydro Riemann Solver
 *    Matches hydro/reimann.h:250-515 (get_wavespeeds_and_pressure_star +
 *    MFM simple fluxes / MFV HLLC_fluxes).
 * ============================================================================ */
KOKKOS_INLINE_FUNCTION
void hllc_gizmo_adjoint(
    double rho_l, double p_l, const double v_l[3],
    double rho_r, double p_r, const double v_r[3],
    const double n_unit[3], double press_tot_limiter, bool is_mfv,
    double flux_rho_bar, const double flux_v_bar[3], double flux_p_bar,
    double p_m_bar_ext, double s_m_bar_ext,
    double &rho_l_bar, double &p_l_bar, double v_l_bar[3],
    double &rho_r_bar, double &p_r_bar, double v_r_bar[3],
    double n_unit_bar[3])
{
    const double gamma = GAMMA_DEFAULT;
    const double gm1 = gamma - 1.0;
    const double cs_l = sqrt(gamma * p_l / rho_l);
    const double cs_r = sqrt(gamma * p_r / rho_r);
    const double u_l = p_l / (gm1 * rho_l);
    const double u_r = p_r / (gm1 * rho_r);
    const double v2_l = v_l[0] * v_l[0] + v_l[1] * v_l[1] + v_l[2] * v_l[2];
    const double v2_r = v_r[0] * v_r[0] + v_r[1] * v_r[1] + v_r[2] * v_r[2];
    const double h_l = p_l / rho_l + u_l + 0.5 * v2_l;
    const double h_r = p_r / rho_r + u_r + 0.5 * v2_r;
    const double vl_n = v_l[0] * n_unit[0] + v_l[1] * n_unit[1] + v_l[2] * n_unit[2];
    const double vr_n = v_r[0] * n_unit[0] + v_r[1] * n_unit[1] + v_r[2] * n_unit[2];

    /* Vacuum guard (matches reimann.h:379) */
    if((vr_n - vl_n) > DMAX(cs_l, cs_r)) {return;}

    /* Branch 1: Gaburov HLLC wavespeeds */
    int ws_branch = 0;
    double s_l = DMIN(vl_n, vr_n) - DMAX(cs_l, cs_r);
    double s_r = DMAX(vl_n, vr_n) + DMAX(cs_l, cs_r);
    double rwt_l = rho_l * (s_l - vl_n);
    double rwt_r = rho_r * (s_r - vr_n);
    double s_m = ((p_r - p_l) + rwt_l * vl_n - rwt_r * vr_n) / (rwt_l - rwt_r);
    double p_m = (p_l * rwt_r - p_r * rwt_l + rwt_l * rwt_r * (vr_n - vl_n)) / (rwt_r - rwt_l);
    if(p_m <= MIN_REAL_NUMBER) {p_m = MIN_REAL_NUMBER; s_m = s_l = s_r = 0.0;}

    /* Branch 2: Roe fallback */
    double sqrt_rl = 0.0, sqrt_rr = 0.0, inv_sqr = 0.0;
    double v_roe[3] = {0.0, 0.0, 0.0}, v_roe_n = 0.0, h_roe = 0.0, cs_roe = 0.0;
    if((p_m <= 0.0) || isnan(p_m) || (p_m > press_tot_limiter))
    {
        ws_branch = 1;
        sqrt_rl = sqrt(rho_l);
        sqrt_rr = sqrt(rho_r);
        inv_sqr = 1.0 / (sqrt_rl + sqrt_rr);
        for(int d = 0; d < 3; ++d) {v_roe[d] = (sqrt_rl * v_l[d] + sqrt_rr * v_r[d]) * inv_sqr;}
        v_roe_n = v_roe[0] * n_unit[0] + v_roe[1] * n_unit[1] + v_roe[2] * n_unit[2];
        h_roe = (sqrt_rl * h_l + sqrt_rr * h_r) * inv_sqr;
        const double v_roe2 = v_roe[0] * v_roe[0] + v_roe[1] * v_roe[1] + v_roe[2] * v_roe[2];
        cs_roe = sqrt(DMAX(1.0e-30, gm1 * (h_roe - 0.5 * v_roe2)));
        s_r = DMAX(vr_n + cs_r, v_roe_n + cs_roe);
        s_l = DMIN(vl_n - cs_l, v_roe_n - cs_roe);
        rwt_r =  rho_r * (s_r - vr_n);
        rwt_l = -rho_l * (s_l - vl_n);
        s_m = ((rwt_r * vr_n + rwt_l * vl_n) + (p_l - p_r)) / (rwt_r + rwt_l);
        p_m = rho_l * (vl_n - s_l) * (vl_n - s_m) + p_l;
        if(p_m <= MIN_REAL_NUMBER) {p_m = MIN_REAL_NUMBER; s_m = s_l = s_r = 0.0;}

        if((p_m <= 0.0) || isnan(p_m) || (p_m > press_tot_limiter))
        {
            ws_branch = 2;
            p_m = 0.5 * ((p_l + p_r) + (vl_n - vr_n) * 0.25 * (rho_l + rho_r) * (cs_l + cs_r));
            s_m = 0.5 * (vr_n + vl_n) + 2.0 * (p_l - p_r) / ((rho_l + rho_r) * (cs_l + cs_r));
            const double s_plus = DMAX(DMAX(fabs(vl_n - cs_l), fabs(vr_n - cs_r)),
                                       DMAX(fabs(vl_n + cs_l), fabs(vr_n + cs_r)));
            s_l = -s_plus; s_r = s_plus;
            if(s_m < s_l) {s_m = s_l;}
            if(s_m > s_r) {s_m = s_r;}
            if(p_m <= MIN_REAL_NUMBER) {p_m = MIN_REAL_NUMBER; s_m = s_l = s_r = 0.0;}
        }
    }
    if(!(p_m > MIN_REAL_NUMBER) || isnan(p_m)) {return;}

    /* Reverse Stage A: Fluxes -> (p_m, s_m, s_l, s_r, rho_l/r, p_l/r, v_l/r, h_l/r, vl_n, vr_n, n_unit) */
    double p_m_bar = p_m_bar_ext;
    double s_m_bar = s_m_bar_ext;
    double s_l_bar = 0.0, s_r_bar = 0.0;
    double h_l_bar = 0.0, h_r_bar = 0.0;
    double vl_n_bar = 0.0, vr_n_bar = 0.0;
    double cs_l_bar = 0.0, cs_r_bar = 0.0;

    if(!is_mfv)
    {
        /* MFM: Fluxes.rho = 0, Fluxes.v = P_M * n_unit, Fluxes.p = P_M * S_M */
        for(int d = 0; d < 3; ++d)
        {
            p_m_bar       += flux_v_bar[d] * n_unit[d];
            n_unit_bar[d] += flux_v_bar[d] * p_m;
        }
        p_m_bar += flux_p_bar * s_m;
        s_m_bar += flux_p_bar * p_m;
    }
    else
    {
        /* MFV: HLLC_fluxes (v_line_frame = 0) */
        const double tol_s = 1.0e-12 * (fabs(s_l) + fabs(s_r) + MIN_REAL_NUMBER);
        if((fabs(s_m - s_l) < tol_s) || (fabs(s_m - s_r) < tol_s) || (fabs(s_m) < tol_s))
        {
            for(int d = 0; d < 3; ++d)
            {
                p_m_bar       += flux_v_bar[d] * n_unit[d];
                n_unit_bar[d] += flux_v_bar[d] * p_m;
            }
            p_m_bar += flux_p_bar * s_m;
            s_m_bar += flux_p_bar * p_m;
        }
        else if(0.0 < s_l)
        {
            const double frho = rho_l * vl_n;
            double frho_bar = flux_rho_bar;
            for(int d = 0; d < 3; ++d)
            {
                frho_bar      += flux_v_bar[d] * v_l[d];
                v_l_bar[d]    += flux_v_bar[d] * frho;
                p_l_bar       += flux_v_bar[d] * n_unit[d];
                n_unit_bar[d] += flux_v_bar[d] * p_l;
            }
            rho_l_bar += flux_p_bar * h_l * vl_n + frho_bar * vl_n;
            h_l_bar   += flux_p_bar * rho_l * vl_n;
            vl_n_bar  += flux_p_bar * rho_l * h_l + frho_bar * rho_l;
        }
        else if(s_l <= 0.0 && 0.0 <= s_m)
        {
            const double nfac_raw = rho_l * (s_l - vl_n) / (s_l - s_m);
            const bool nfac_pos = (nfac_raw >= 0.0);
            const double nfac = nfac_pos ? nfac_raw : 0.0;
            const double frho = rho_l * (vl_n - s_l) + nfac * s_l;
            const double e_k = rho_l * h_l - p_l;
            const double term_inner = e_k / rho_l + (s_m - vl_n) * (s_m + p_l / (rho_l * (s_l - vl_n)));
            const double dv2 = nfac * s_l * (s_m - vl_n) + p_l;

            double frho_bar = flux_rho_bar;
            double dv2_bar = 0.0;
            for(int d = 0; d < 3; ++d)
            {
                frho_bar      += flux_v_bar[d] * v_l[d];
                v_l_bar[d]    += flux_v_bar[d] * frho;
                dv2_bar       += flux_v_bar[d] * n_unit[d];
                n_unit_bar[d] += flux_v_bar[d] * dv2;
            }
            /* Backprop dv2 */
            double nfac_bar = dv2_bar * s_l * (s_m - vl_n);
            s_l_bar  += dv2_bar * nfac * (s_m - vl_n);
            s_m_bar  += dv2_bar * nfac * s_l;
            vl_n_bar -= dv2_bar * nfac * s_l;
            p_l_bar  += dv2_bar;

            /* Backprop flux_p = (rho_l*h_l*vl_n - e_k*s_l) + s_l * nfac * term_inner */
            double e_k_bar = -flux_p_bar * s_l + flux_p_bar * s_l * nfac / rho_l;
            rho_l_bar += flux_p_bar * h_l * vl_n - flux_p_bar * s_l * nfac * e_k / (rho_l * rho_l);
            h_l_bar   += flux_p_bar * rho_l * vl_n;
            vl_n_bar  += flux_p_bar * rho_l * h_l;
            s_l_bar   += flux_p_bar * (-e_k + nfac * term_inner);
            nfac_bar  += flux_p_bar * s_l * term_inner;

            const double ti_bar = flux_p_bar * s_l * nfac;
            const double p_over = p_l / (rho_l * (s_l - vl_n));
            const double q_m = s_m + p_over;
            s_m_bar  += ti_bar * (q_m + (s_m - vl_n));
            vl_n_bar -= ti_bar * q_m;
            const double po_bar = ti_bar * (s_m - vl_n);
            p_l_bar   += po_bar / (rho_l * (s_l - vl_n));
            rho_l_bar -= po_bar * p_over / rho_l;
            const double ds_bar = -po_bar * p_over / (s_l - vl_n);
            s_l_bar   += ds_bar;
            vl_n_bar  -= ds_bar;

            /* Backprop e_k = rho_l * h_l - p_l */
            rho_l_bar += e_k_bar * h_l;
            h_l_bar   += e_k_bar * rho_l;
            p_l_bar   -= e_k_bar;

            /* Backprop frho */
            rho_l_bar += frho_bar * (vl_n - s_l);
            vl_n_bar  += frho_bar * rho_l;
            s_l_bar   += frho_bar * (-rho_l + nfac);
            nfac_bar  += frho_bar * s_l;

            /* Backprop nfac */
            if(nfac_pos)
            {
                const double inv_d = 1.0 / (s_l - s_m);
                rho_l_bar += nfac_bar * (s_l - vl_n) * inv_d;
                vl_n_bar  -= nfac_bar * rho_l * inv_d;
                s_l_bar   += nfac_bar * (rho_l - nfac) * inv_d;
                s_m_bar   += nfac_bar * nfac * inv_d;
            }
        }
        else if(s_m <= 0.0 && 0.0 <= s_r)
        {
            const double nfac_raw = rho_r * (s_r - vr_n) / (s_r - s_m);
            const bool nfac_pos = (nfac_raw >= 0.0);
            const double nfac = nfac_pos ? nfac_raw : 0.0;
            const double frho = rho_r * (vr_n - s_r) + nfac * s_r;
            const double e_k = rho_r * h_r - p_r;
            const double term_inner = e_k / rho_r + (s_m - vr_n) * (s_m + p_r / (rho_r * (s_r - vr_n)));
            const double dv2 = nfac * s_r * (s_m - vr_n) + p_r;

            double frho_bar = flux_rho_bar;
            double dv2_bar = 0.0;
            for(int d = 0; d < 3; ++d)
            {
                frho_bar      += flux_v_bar[d] * v_r[d];
                v_r_bar[d]    += flux_v_bar[d] * frho;
                dv2_bar       += flux_v_bar[d] * n_unit[d];
                n_unit_bar[d] += flux_v_bar[d] * dv2;
            }
            double nfac_bar = dv2_bar * s_r * (s_m - vr_n);
            s_r_bar  += dv2_bar * nfac * (s_m - vr_n);
            s_m_bar  += dv2_bar * nfac * s_r;
            vr_n_bar -= dv2_bar * nfac * s_r;
            p_r_bar  += dv2_bar;

            double e_k_bar = -flux_p_bar * s_r + flux_p_bar * s_r * nfac / rho_r;
            rho_r_bar += flux_p_bar * h_r * vr_n - flux_p_bar * s_r * nfac * e_k / (rho_r * rho_r);
            h_r_bar   += flux_p_bar * rho_r * vr_n;
            vr_n_bar  += flux_p_bar * rho_r * h_r;
            s_r_bar   += flux_p_bar * (-e_k + nfac * term_inner);
            nfac_bar  += flux_p_bar * s_r * term_inner;

            const double ti_bar = flux_p_bar * s_r * nfac;
            const double p_over = p_r / (rho_r * (s_r - vr_n));
            const double q_m = s_m + p_over;
            s_m_bar  += ti_bar * (q_m + (s_m - vr_n));
            vr_n_bar -= ti_bar * q_m;
            const double po_bar = ti_bar * (s_m - vr_n);
            p_r_bar   += po_bar / (rho_r * (s_r - vr_n));
            rho_r_bar -= po_bar * p_over / rho_r;
            const double ds_bar = -po_bar * p_over / (s_r - vr_n);
            s_r_bar   += ds_bar;
            vr_n_bar  -= ds_bar;

            rho_r_bar += e_k_bar * h_r;
            h_r_bar   += e_k_bar * rho_r;
            p_r_bar   -= e_k_bar;

            rho_r_bar += frho_bar * (vr_n - s_r);
            vr_n_bar  += frho_bar * rho_r;
            s_r_bar   += frho_bar * (-rho_r + nfac);
            nfac_bar  += frho_bar * s_r;

            if(nfac_pos)
            {
                const double inv_d = 1.0 / (s_r - s_m);
                rho_r_bar += nfac_bar * (s_r - vr_n) * inv_d;
                vr_n_bar  -= nfac_bar * rho_r * inv_d;
                s_r_bar   += nfac_bar * (rho_r - nfac) * inv_d;
                s_m_bar   += nfac_bar * nfac * inv_d;
            }
        }
        else
        {
            const double frho = rho_r * vr_n;
            double frho_bar = flux_rho_bar;
            for(int d = 0; d < 3; ++d)
            {
                frho_bar      += flux_v_bar[d] * v_r[d];
                v_r_bar[d]    += flux_v_bar[d] * frho;
                p_r_bar       += flux_v_bar[d] * n_unit[d];
                n_unit_bar[d] += flux_v_bar[d] * p_r;
            }
            rho_r_bar += flux_p_bar * h_r * vr_n + frho_bar * vr_n;
            h_r_bar   += flux_p_bar * rho_r * vr_n;
            vr_n_bar  += flux_p_bar * rho_r * h_r + frho_bar * rho_r;
        }
    }

    /* Reverse Stage B: Wavespeeds & (P_M, S_M) -> (rho, p, v, cs, h, n_unit) */
    if(ws_branch == 0)
    {
        /* Gaburov branch */
        const double den_p = rwt_r - rwt_l;
        const double inv_dp = 1.0 / den_p;
        const double inv_ds = -inv_dp; /* rwt_l - rwt_r */

        /* P_M = (p_l*rwt_r - p_r*rwt_l + rwt_l*rwt_r*(vr_n - vl_n)) / (rwt_r - rwt_l) */
        double rwt_l_bar = p_m_bar * (-p_r + rwt_r * (vr_n - vl_n) + p_m) * inv_dp;
        double rwt_r_bar = p_m_bar * ( p_l + rwt_l * (vr_n - vl_n) - p_m) * inv_dp;
        p_l_bar  += p_m_bar * rwt_r * inv_dp;
        p_r_bar  -= p_m_bar * rwt_l * inv_dp;
        vr_n_bar += p_m_bar * rwt_l * rwt_r * inv_dp;
        vl_n_bar -= p_m_bar * rwt_l * rwt_r * inv_dp;

        /* S_M = ((p_r - p_l) + rwt_l*vl_n - rwt_r*vr_n) / (rwt_l - rwt_r) */
        p_r_bar   += s_m_bar * inv_ds;
        p_l_bar   -= s_m_bar * inv_ds;
        rwt_l_bar += s_m_bar * (vl_n - s_m) * inv_ds;
        rwt_r_bar += s_m_bar * (-vr_n + s_m) * inv_ds;
        vl_n_bar  += s_m_bar * rwt_l * inv_ds;
        vr_n_bar  -= s_m_bar * rwt_r * inv_ds;

        /* rwt_l = rho_l * (s_l - vl_n), rwt_r = rho_r * (s_r - vr_n) */
        rho_l_bar += rwt_l_bar * (s_l - vl_n);
        s_l_bar   += rwt_l_bar * rho_l;
        vl_n_bar  -= rwt_l_bar * rho_l;

        rho_r_bar += rwt_r_bar * (s_r - vr_n);
        s_r_bar   += rwt_r_bar * rho_r;
        vr_n_bar  -= rwt_r_bar * rho_r;

        /* s_l = min(vl_n, vr_n) - max(cs_l, cs_r), s_r = max(vl_n, vr_n) + max(cs_l, cs_r) */
        if(vl_n <= vr_n) {vl_n_bar += s_l_bar; vr_n_bar += s_r_bar;}
        else             {vr_n_bar += s_l_bar; vl_n_bar += s_r_bar;}
        if(cs_l >= cs_r) {cs_l_bar += s_r_bar - s_l_bar;}
        else             {cs_r_bar += s_r_bar - s_l_bar;}
    }
    else if(ws_branch == 1)
    {
        /* Roe branch */
        /* P_M = rho_l * (vl_n - s_l) * (vl_n - s_m) + p_l */
        p_l_bar   += p_m_bar;
        rho_l_bar += p_m_bar * (vl_n - s_l) * (vl_n - s_m);
        vl_n_bar  += p_m_bar * rho_l * ((vl_n - s_m) + (vl_n - s_l));
        s_l_bar   -= p_m_bar * rho_l * (vl_n - s_m);
        s_m_bar   -= p_m_bar * rho_l * (vl_n - s_l);

        /* S_M = (rwt_r*vr_n + rwt_l*vl_n + p_l - p_r) / (rwt_r + rwt_l) */
        const double inv_sum = 1.0 / (rwt_r + rwt_l);
        double rwt_r_bar = s_m_bar * (vr_n - s_m) * inv_sum;
        double rwt_l_bar = s_m_bar * (vl_n - s_m) * inv_sum;
        vr_n_bar += s_m_bar * rwt_r * inv_sum;
        vl_n_bar += s_m_bar * rwt_l * inv_sum;
        p_l_bar  += s_m_bar * inv_sum;
        p_r_bar  -= s_m_bar * inv_sum;

        /* rwt_r = rho_r*(s_r - vr_n), rwt_l = -rho_l*(s_l - vl_n) */
        rho_r_bar += rwt_r_bar * (s_r - vr_n);
        s_r_bar   += rwt_r_bar * rho_r;
        vr_n_bar  -= rwt_r_bar * rho_r;

        rho_l_bar += rwt_l_bar * (vl_n - s_l);
        vl_n_bar  += rwt_l_bar * rho_l;
        s_l_bar   -= rwt_l_bar * rho_l;

        /* s_r = max(vr_n + cs_r, v_roe_n + cs_roe), s_l = min(vl_n - cs_l, v_roe_n - cs_roe) */
        double v_roe_n_bar = 0.0, cs_roe_bar = 0.0;
        if(vr_n + cs_r >= v_roe_n + cs_roe) {vr_n_bar += s_r_bar; cs_r_bar += s_r_bar;}
        else                                {v_roe_n_bar += s_r_bar; cs_roe_bar += s_r_bar;}
        if(vl_n - cs_l <= v_roe_n - cs_roe) {vl_n_bar += s_l_bar; cs_l_bar -= s_l_bar;}
        else                                {v_roe_n_bar += s_l_bar; cs_roe_bar -= s_l_bar;}

        double v_roe_bar[3] = {v_roe_n_bar * n_unit[0], v_roe_n_bar * n_unit[1], v_roe_n_bar * n_unit[2]};
        for(int d = 0; d < 3; ++d) {n_unit_bar[d] += v_roe_n_bar * v_roe[d];}
        double h_roe_bar = 0.0;
        const double v_roe2 = v_roe[0] * v_roe[0] + v_roe[1] * v_roe[1] + v_roe[2] * v_roe[2];
        if(gm1 * (h_roe - 0.5 * v_roe2) > 1.0e-30)
        {
            const double fac = 0.5 * gm1 * cs_roe_bar / cs_roe;
            h_roe_bar += fac;
            for(int d = 0; d < 3; ++d) {v_roe_bar[d] -= fac * v_roe[d];}
        }
        double srl_bar = h_roe_bar * (h_l - h_roe) * inv_sqr;
        double srr_bar = h_roe_bar * (h_r - h_roe) * inv_sqr;
        h_l_bar += h_roe_bar * sqrt_rl * inv_sqr;
        h_r_bar += h_roe_bar * sqrt_rr * inv_sqr;
        for(int d = 0; d < 3; ++d)
        {
            srl_bar    += v_roe_bar[d] * (v_l[d] - v_roe[d]) * inv_sqr;
            srr_bar    += v_roe_bar[d] * (v_r[d] - v_roe[d]) * inv_sqr;
            v_l_bar[d] += v_roe_bar[d] * sqrt_rl * inv_sqr;
            v_r_bar[d] += v_roe_bar[d] * sqrt_rr * inv_sqr;
        }
        rho_l_bar += 0.5 * srl_bar / sqrt_rl;
        rho_r_bar += 0.5 * srr_bar / sqrt_rr;
    }
    else
    {
        /* Primitive/Rusanov fallback branch */
        const double rsum = rho_l + rho_r;
        const double csum = cs_l + cs_r;
        const double rcs = rsum * csum;
        const double s_m_raw = 0.5 * (vr_n + vl_n) + 2.0 * (p_l - p_r) / rcs;
        const double s_plus = DMAX(DMAX(fabs(vl_n - cs_l), fabs(vr_n - cs_r)),
                                   DMAX(fabs(vl_n + cs_l), fabs(vr_n + cs_r)));
        double s_plus_bar = s_r_bar - s_l_bar;
        double s_m_raw_bar = 0.0;
        if(s_m_raw < -s_plus)     {s_plus_bar -= s_m_bar;}
        else if(s_m_raw > s_plus) {s_plus_bar += s_m_bar;}
        else                      {s_m_raw_bar = s_m_bar;}

        p_l_bar  += 0.5 * p_m_bar + 2.0 * s_m_raw_bar / rcs;
        p_r_bar  += 0.5 * p_m_bar - 2.0 * s_m_raw_bar / rcs;
        vl_n_bar += 0.125 * p_m_bar * rcs + 0.5 * s_m_raw_bar;
        vr_n_bar += -0.125 * p_m_bar * rcs + 0.5 * s_m_raw_bar;
        const double rcs_bar = 0.125 * p_m_bar * (vl_n - vr_n) - 2.0 * s_m_raw_bar * (p_l - p_r) / (rcs * rcs);
        rho_l_bar += rcs_bar * csum;
        rho_r_bar += rcs_bar * csum;
        cs_l_bar  += rcs_bar * rsum;
        cs_r_bar  += rcs_bar * rsum;

        /* s_plus max derivative */
        const double a0 = fabs(vl_n - cs_l), a1 = fabs(vr_n - cs_r), a2 = fabs(vl_n + cs_l), a3 = fabs(vr_n + cs_r);
        if(a0 >= a1 && a0 >= a2 && a0 >= a3)
        {
            const double sg = (vl_n - cs_l >= 0.0) ? 1.0 : -1.0;
            vl_n_bar += sg * s_plus_bar; cs_l_bar -= sg * s_plus_bar;
        }
        else if(a1 >= a2 && a1 >= a3)
        {
            const double sg = (vr_n - cs_r >= 0.0) ? 1.0 : -1.0;
            vr_n_bar += sg * s_plus_bar; cs_r_bar -= sg * s_plus_bar;
        }
        else if(a2 >= a3)
        {
            const double sg = (vl_n + cs_l >= 0.0) ? 1.0 : -1.0;
            vl_n_bar += sg * s_plus_bar; cs_l_bar += sg * s_plus_bar;
        }
        else
        {
            const double sg = (vr_n + cs_r >= 0.0) ? 1.0 : -1.0;
            vr_n_bar += sg * s_plus_bar; cs_r_bar += sg * s_plus_bar;
        }
    }

    /* Reverse Stage C: (cs, h, vl_n, vr_n) -> (rho, p, v, n_unit) */
    for(int d = 0; d < 3; ++d)
    {
        v_l_bar[d]    += vl_n_bar * n_unit[d] + h_l_bar * v_l[d];
        v_r_bar[d]    += vr_n_bar * n_unit[d] + h_r_bar * v_r[d];
        n_unit_bar[d] += vl_n_bar * v_l[d] + vr_n_bar * v_r[d];
    }
    const double h_pref = gamma / gm1;
    p_l_bar   += h_l_bar * (h_pref / rho_l) + 0.5 * cs_l_bar * (gamma / (rho_l * cs_l));
    rho_l_bar -= h_l_bar * (h_pref * p_l / (rho_l * rho_l)) + 0.5 * cs_l_bar * (cs_l / rho_l);
    p_r_bar   += h_r_bar * (h_pref / rho_r) + 0.5 * cs_r_bar * (gamma / (rho_r * cs_r));
    rho_r_bar -= h_r_bar * (h_pref * p_r / (rho_r * rho_r)) + 0.5 * cs_r_bar * (cs_r / rho_r);
}

#ifdef MAGNETIC
/* ============================================================================
 * 7. Exact Reverse-Mode Adjoint of GIZMO's Ideal MHD HLLD + Dedner Solver
 *    Matches hydro/reimann.h:990-1505 (rotate_states_to_face, Gaburov/Dedner
 *    normal-B & phi interface solution, HLLD 5-wave fan, Face_MagneticPressure,
 *    rotate_fluxes_back_to_lab).
 * ============================================================================ */
KOKKOS_INLINE_FUNCTION
void cfast_mhd_adjoint(
    double rho, double cs2rho, double b2, double bx2,
    double cf_bar,
    double &rho_bar, double &cs2rho_bar, double &b2_bar, double &bx2_bar)
{
    const double tmp = cs2rho + b2;
    const double disc_raw = tmp * tmp - 4.0 * cs2rho * bx2;
    const double disc = (disc_raw > 0.0) ? disc_raw : 0.0;
    const double sqd = sqrt(disc);
    const double cf = sqrt(0.5 * (tmp + sqd) / rho);
    if(!(cf > 0.0)) {return;}

    const double num_bar = cf_bar * 0.25 / (rho * cf);
    rho_bar -= cf_bar * 0.5 * cf / rho;
    double tmp_bar = num_bar;
    if(disc_raw > 0.0 && sqd > 0.0)
    {
        const double disc_bar = num_bar / (2.0 * sqd);
        tmp_bar    += disc_bar * 2.0 * tmp;
        cs2rho_bar -= disc_bar * 4.0 * bx2;
        bx2_bar    -= disc_bar * 4.0 * cs2rho;
    }
    cs2rho_bar += tmp_bar;
    b2_bar     += tmp_bar;
}

KOKKOS_INLINE_FUNCTION
void hlld_star_state_forward(
    double rho, double vx, double vy, double vz, double by, double bz,
    double bx, double s_side, double s_m, double p_m, double small_num,
    double &rho_s, double &vy_s, double &vz_s, double &by_s, double &bz_s, bool &degen)
{
    const double rwt = rho * (s_side - vx);
    rho_s = rwt / (s_side - s_m);
    const double denom = rwt * (s_side - s_m) - bx * bx;
    degen = (fabs(denom) < small_num * p_m);
    if(degen)
    {
        vy_s = vy; vz_s = vz; by_s = by; bz_s = bz;
    }
    else
    {
        const double inv_d = 1.0 / denom;
        const double f_v = inv_d * (s_m - vx) * bx;
        vy_s = vy - by * f_v;
        vz_s = vz - bz * f_v;
        const double f_b = inv_d * (rwt * (s_side - vx) - bx * bx);
        by_s = by * f_b;
        bz_s = bz * f_b;
    }
}

KOKKOS_INLINE_FUNCTION
void hlld_star_state_adjoint(
    double rho, double vx, double vy, double vz, double by, double bz,
    double bx, double s_side, double s_m, double p_m, double small_num,
    double rho_s_bar, double vy_s_bar, double vz_s_bar, double by_s_bar, double bz_s_bar,
    double &rho_bar, double &vx_bar, double &vy_bar, double &vz_bar,
    double &by_bar, double &bz_bar, double &bx_bar, double &s_side_bar, double &s_m_bar)
{
    const double rwt = rho * (s_side - vx);
    const double ds_m = s_side - s_m;
    const double rho_s = rwt / ds_m;
    const double bx2 = bx * bx;
    const double denom = rwt * ds_m - bx2;
    const bool degen = (fabs(denom) < small_num * p_m);

    double rwt_bar = 0.0;
    double ds_m_bar = 0.0;
    if(degen)
    {
        vy_bar += vy_s_bar; vz_bar += vz_s_bar;
        by_bar += by_s_bar; bz_bar += bz_s_bar;
    }
    else
    {
        const double inv_d = 1.0 / denom;
        const double num_v = (s_m - vx) * bx;
        const double f_v = inv_d * num_v;
        const double num_b = rwt * (s_side - vx) - bx2;
        const double f_b = inv_d * num_b;

        vy_bar += vy_s_bar;
        vz_bar += vz_s_bar;
        by_bar += -vy_s_bar * f_v + by_s_bar * f_b;
        bz_bar += -vz_s_bar * f_v + bz_s_bar * f_b;
        const double f_v_bar = -(vy_s_bar * by + vz_s_bar * bz);
        const double f_b_bar = by_s_bar * by + bz_s_bar * bz;

        const double denom_bar = -(f_v_bar * f_v + f_b_bar * f_b) * inv_d;
        const double num_v_bar = f_v_bar * inv_d;
        const double num_b_bar = f_b_bar * inv_d;

        s_m_bar    += num_v_bar * bx;
        vx_bar     -= num_v_bar * bx;
        bx_bar     += num_v_bar * (s_m - vx);

        rwt_bar    += num_b_bar * (s_side - vx);
        s_side_bar += num_b_bar * rwt;
        vx_bar     -= num_b_bar * rwt;
        bx_bar     -= num_b_bar * 2.0 * bx;

        rwt_bar    += denom_bar * ds_m;
        ds_m_bar   += denom_bar * rwt;
        bx_bar     -= denom_bar * 2.0 * bx;
    }

    rwt_bar  += rho_s_bar / ds_m;
    ds_m_bar -= rho_s_bar * rho_s / ds_m;

    s_side_bar += ds_m_bar;
    s_m_bar    -= ds_m_bar;

    rho_bar    += rwt_bar * (s_side - vx);
    s_side_bar += rwt_bar * rho;
    vx_bar     -= rwt_bar * rho;
}

KOKKOS_INLINE_FUNCTION
void hlld_gizmo_adjoint(
    double rho_l, double p_l, const double v_l_lab[3], const double b_l_lab[3], double phi_l,
    double rho_r, double p_r, const double v_r_lab[3], const double b_r_lab[3], double phi_r,
    const double n_unit[3], double press_tot_limiter, bool is_mfv,
    double flux_rho_bar, const double flux_v_lab_bar[3], double flux_p_bar, const double flux_b_lab_bar[3],
    double b_norm_corr_bar_ext, double phi_norm_mean_bar_ext, double phi_norm_db_bar_ext,
    double face_pmag_bar_ext, double p_m_bar_ext, double s_m_bar_ext,
    double &rho_l_bar, double &p_l_bar, double v_l_lab_bar[3], double b_l_lab_bar[3], double &phi_l_bar,
    double &rho_r_bar, double &p_r_bar, double v_r_lab_bar[3], double b_r_lab_bar[3], double &phi_r_bar,
    double n_unit_bar[3])
{
    const double small_num = 1.0e-11;
    const double gamma = GAMMA_DEFAULT;
    const double gm1 = gamma - 1.0;

    /* ---- Forward Step 1: Orthonormal face rotation basis (n, m, p) ---- */
    const double n_b[3] = {n_unit[0], n_unit[1], n_unit[2]};
    double m_b[3], p_b[3];
    const bool degen_rot = (n_b[0] == 0.0 && n_b[1] == 0.0);
    double mm = 1.0;
    if(degen_rot)
    {
        m_b[0] = 1.0; m_b[1] = 0.0; m_b[2] = 0.0;
        p_b[0] = 0.0; p_b[1] = 1.0; p_b[2] = 0.0;
    }
    else
    {
        mm = sqrt(n_b[0] * n_b[0] + n_b[1] * n_b[1]);
        m_b[0] = -n_b[1] / mm;
        m_b[1] =  n_b[0] / mm;
        m_b[2] = 0.0;
        p_b[0] = n_b[1] * m_b[2] - n_b[2] * m_b[1];
        p_b[1] = n_b[2] * m_b[0] - n_b[0] * m_b[2];
        p_b[2] = n_b[0] * m_b[1] - n_b[1] * m_b[0];
    }

    auto dot3 = [](const double a[3], const double b[3]) {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    };
    const double vl[3] = {dot3(v_l_lab, n_b), dot3(v_l_lab, m_b), dot3(v_l_lab, p_b)};
    const double vr[3] = {dot3(v_r_lab, n_b), dot3(v_r_lab, m_b), dot3(v_r_lab, p_b)};
    const double bl0[3] = {dot3(b_l_lab, n_b), dot3(b_l_lab, m_b), dot3(b_l_lab, p_b)};
    const double br0[3] = {dot3(b_r_lab, n_b), dot3(b_r_lab, m_b), dot3(b_r_lab, p_b)};

    /* ---- Forward Step 2: Pre-correction fast speeds & Gaburov/Dedner interface Bx, phi ---- */
    const double cs2rho_l = DMAX(p_l, gamma * p_l);
    const double cs2rho_r = DMAX(p_r, gamma * p_r);
    const double b2_l0 = bl0[0] * bl0[0] + bl0[1] * bl0[1] + bl0[2] * bl0[2];
    const double b2_r0 = br0[0] * br0[0] + br0[1] * br0[1] + br0[2] * br0[2];
    auto eval_cfast = [](double rho, double cs2rho, double b2, double bx2) {
        const double t = cs2rho + b2;
        const double d = t * t - 4.0 * cs2rho * bx2;
        return sqrt(0.5 * (t + sqrt((d > 0.0) ? d : 0.0)) / rho);
    };
    const double c_l0 = eval_cfast(rho_l, cs2rho_l, b2_l0, bl0[0] * bl0[0]);
    const double c_r0 = eval_cfast(rho_r, cs2rho_r, b2_r0, br0[0] * br0[0]);

    double bx_mean = 0.5 * (bl0[0] + br0[0]);
    double bx = bx_mean;
#ifdef DIVBCLEANING_DEDNER
    const double cinv = 1.0 / (c_l0 + c_r0);
    bx_mean = cinv * (bl0[0] * c_l0 + br0[0] * c_r0);
    const double corr_p = cinv * (phi_l - phi_r);
    const double corr_p_abs = fabs(corr_p);
    const double corr_b_abs = DEDNER_IMPLICIT_LIMITER * fabs(bx_mean);
    const bool corr_clamped = (corr_p_abs > corr_b_abs);
    const double corr_norm = corr_clamped ? (corr_b_abs / corr_p_abs) : 1.0;
    bx = bx_mean + corr_norm * corr_p;
#else
    (void)phi_l; (void)phi_r; (void)phi_norm_mean_bar_ext; (void)phi_norm_db_bar_ext;
#endif
    const double bx2 = bx * bx;

    /* ---- Forward Step 3: Post-correction fast speeds & wavespeeds (S_L, S_R, S_M, P_M) ---- */
    const double vx_l = vl[0], vx_r = vr[0];
    const double b2_l = bx2 + bl0[1] * bl0[1] + bl0[2] * bl0[2];
    const double b2_r = bx2 + br0[1] * br0[1] + br0[2] * br0[2];
    const double pt_l = p_l + 0.5 * b2_l;
    const double pt_r = p_r + 0.5 * b2_r;
    const double cfast_l = eval_cfast(rho_l, cs2rho_l, b2_l, bx2);
    const double cfast_r = eval_cfast(rho_r, cs2rho_r, b2_r, bx2);
    const double c_eff = DMAX(cfast_l, cfast_r);

    int ws_branch = 0; /* 0=Gaburov, 1=Roe, 2=Rusanov */
    double s_l = DMIN(vx_l, vx_r) - c_eff;
    double s_r = DMAX(vx_l, vx_r) + c_eff;
    double rwt_l = rho_l * (s_l - vx_l);
    double rwt_r = rho_r * (s_r - vx_r);
    double s_m = ((pt_r - pt_l) + rwt_l * vx_l - rwt_r * vx_r) / (rwt_l - rwt_r);
    double p_m = pt_l + rwt_l * (s_m - vx_l);
    int within_vac = 0;
    if((vx_r - vx_l) > c_eff) {p_m = MIN_REAL_NUMBER; within_vac = 1;}

    double sqrt_rl = 0.0, sqrt_rr = 0.0, inv_sqr = 0.0, vx_roe = 0.0, cs_roe = 0.0;
    if((p_m <= 0.0) || isnan(p_m) || (p_m > press_tot_limiter))
    {
        ws_branch = 1;
        sqrt_rl = sqrt(rho_l); sqrt_rr = sqrt(rho_r);
        inv_sqr = 1.0 / (sqrt_rl + sqrt_rr);
        vx_roe = (sqrt_rl * vx_l + sqrt_rr * vx_r) * inv_sqr;
        cs_roe = (sqrt_rl * cfast_l + sqrt_rr * cfast_r) * inv_sqr;
        s_r = DMAX(vx_r + cfast_r, vx_roe + cs_roe);
        s_l = DMIN(vx_l - cfast_l, vx_roe - cs_roe);
        rwt_l = rho_l * (s_l - vx_l);
        rwt_r = rho_r * (s_r - vx_r);
        s_m = ((pt_r - pt_l) + rwt_l * vx_l - rwt_r * vx_r) / (rwt_l - rwt_r);
        p_m = pt_l + rwt_l * (s_m - vx_l);
        if((p_m <= 0.0) || isnan(p_m) || (p_m > press_tot_limiter))
        {
            ws_branch = 2;
            const double s_plus = DMAX(fabs(vx_l), fabs(vx_r)) + c_eff;
            s_l = -s_plus; s_r = s_plus;
            rwt_l = rho_l * (s_l - vx_l);
            rwt_r = rho_r * (s_r - vx_r);
            s_m = ((pt_r - pt_l) + rwt_l * vx_l - rwt_r * vx_r) / (rwt_l - rwt_r);
            p_m = pt_l + rwt_l * (s_m - vx_l);
        }
    }
    if(p_m <= MIN_REAL_NUMBER) {p_m = MIN_REAL_NUMBER; within_vac = 1;}

    double bx_bar = b_norm_corr_bar_ext;
    double c_l0_bar = 0.0, c_r0_bar = 0.0;
    double bl0_bar[3] = {0.0, 0.0, 0.0}, br0_bar[3] = {0.0, 0.0, 0.0};
    double vl_bar[3] = {0.0, 0.0, 0.0}, vr_bar[3] = {0.0, 0.0, 0.0};
    double m_b_bar[3] = {0.0, 0.0, 0.0}, p_b_bar[3] = {0.0, 0.0, 0.0};
    double n_b_bar[3] = {0.0, 0.0, 0.0};

    if(within_vac == 0 && p_m > 0.0 && !isnan(p_m))
    {
        /* ---- Forward Step 4: HLLD 5-wave fan fluxes ---- */
        const double vf = is_mfv ? 0.0 : s_m;
        double f_rho = 0.0, f_p = 0.0;
        double f_v[3] = {0.0, 0.0, 0.0};
        double f_b[3] = {-vf * bx, 0.0, 0.0};

        const double v2_l = vl[0] * vl[0] + vl[1] * vl[1] + vl[2] * vl[2];
        const double v2_r = vr[0] * vr[0] + vr[1] * vr[1] + vr[2] * vr[2];
        const double e_l = p_l / gm1 + 0.5 * b2_l + 0.5 * rho_l * v2_l;
        const double e_r = p_r / gm1 + 0.5 * b2_r + 0.5 * rho_r * v2_r;
        const double vdotb_l = vx_l * bx + vl[1] * bl0[1] + vl[2] * bl0[2];
        const double vdotb_r = vx_r * bx + vr[1] * br0[1] + vr[2] * br0[2];

        /* Region ID: 0=L, 1=L*, 2=L**, 3=R, 4=R*, 5=R** */
        int reg = 0;
        double us_rho = 0.0, us_vy = 0.0, us_vz = 0.0, us_by = 0.0, us_bz = 0.0, us_e = 0.0;
        double vs_rho = 0.0, vs_vy = 0.0, vs_vz = 0.0, vs_by = 0.0, vs_bz = 0.0;
        double uss_vy = 0.0, uss_vz = 0.0, uss_by = 0.0, uss_bz = 0.0, uss_e = 0.0;
        double sq_us = 0.0, sq_vs = 0.0, s_star = 0.0;
        double vdotb_us = 0.0, vdotb_uss = 0.0;
        bool dummy_deg = false;
        const double sign_bx = (bx < 0.0) ? -1.0 : 1.0;

        if(vf <= s_m)
        {
            f_rho = rho_l * vx_l;
            f_p   = (e_l + pt_l) * vx_l - vdotb_l * bx;
            f_v[0] = f_rho * vx_l - bx2 + pt_l;
            f_v[1] = f_rho * vl[1] - bl0[1] * bx;
            f_v[2] = f_rho * vl[2] - bl0[2] * bx;
            f_b[1] = bl0[1] * vx_l - bx * vl[1];
            f_b[2] = bl0[2] * vx_l - bx * vl[2];
            if(vf < s_l)
            {
                reg = 0;
                if(vf != 0.0)
                {
                    f_rho -= vf * rho_l;
                    f_p   -= vf * e_l;
                    for(int k = 0; k < 3; ++k) {f_v[k] -= vf * rho_l * vl[k];}
                    f_b[1] -= vf * bl0[1];
                    f_b[2] -= vf * bl0[2];
                }
            }
            else
            {
                hlld_star_state_forward(rho_l, vx_l, vl[1], vl[2], bl0[1], bl0[2], bx, s_l, s_m, p_m, small_num,
                                        us_rho, us_vy, us_vz, us_by, us_bz, dummy_deg);
                hlld_star_state_forward(rho_r, vx_r, vr[1], vr[2], br0[1], br0[2], bx, s_r, s_m, p_m, small_num,
                                        vs_rho, vs_vy, vs_vz, vs_by, vs_bz, dummy_deg);
                sq_us = sqrt(us_rho);
                sq_vs = sqrt(vs_rho);
                s_star = s_m - fabs(bx) / sq_us;
                vdotb_us = s_m * bx + us_vy * us_by + us_vz * us_bz;
                us_e = (e_l * (s_l - vx_l) - pt_l * vx_l + p_m * s_m + bx * (vdotb_l - vdotb_us)) / (s_l - s_m);

                f_rho -= s_l * rho_l;
                f_p   -= s_l * e_l;
                for(int k = 0; k < 3; ++k) {f_v[k] -= s_l * rho_l * vl[k];}
                f_b[1] -= s_l * bl0[1];
                f_b[2] -= s_l * bl0[2];

                if((vf <= s_star) || (0.5 * bx2 < small_num * p_m))
                {
                    reg = 1;
                    const double dS = s_l - vf;
                    f_rho += dS * us_rho;
                    f_p   += dS * us_e;
                    f_v[0] += dS * us_rho * s_m;
                    f_v[1] += dS * us_rho * us_vy;
                    f_v[2] += dS * us_rho * us_vz;
                    f_b[1] += dS * us_by;
                    f_b[2] += dS * us_bz;
                }
                else
                {
                    reg = 2;
                    const double dS1 = s_l - s_star;
                    f_rho += dS1 * us_rho;
                    f_p   += dS1 * us_e;
                    f_v[0] += dS1 * us_rho * s_m;
                    f_v[1] += dS1 * us_rho * us_vy;
                    f_v[2] += dS1 * us_rho * us_vz;
                    f_b[1] += dS1 * us_by;
                    f_b[2] += dS1 * us_bz;

                    const double irw = 1.0 / (sq_us + sq_vs);
                    uss_vy = irw * (sq_us * us_vy + sq_vs * vs_vy + (vs_by - us_by) * sign_bx);
                    uss_vz = irw * (sq_us * us_vz + sq_vs * vs_vz + (vs_bz - us_bz) * sign_bx);
                    uss_by = irw * (sq_us * vs_by + sq_vs * us_by + sq_us * sq_vs * (vs_vy - us_vy) * sign_bx);
                    uss_bz = irw * (sq_us * vs_bz + sq_vs * us_bz + sq_us * sq_vs * (vs_vz - us_vz) * sign_bx);
                    vdotb_uss = s_m * bx + uss_vy * uss_by + uss_vz * uss_bz;
                    uss_e = us_e - sq_us * (vdotb_us - vdotb_uss) * sign_bx;

                    const double dS2 = s_star - vf;
                    f_rho += dS2 * us_rho;
                    f_p   += dS2 * uss_e;
                    f_v[0] += dS2 * us_rho * s_m;
                    f_v[1] += dS2 * us_rho * uss_vy;
                    f_v[2] += dS2 * us_rho * uss_vz;
                    f_b[1] += dS2 * uss_by;
                    f_b[2] += dS2 * uss_bz;
                }
            }
        }
        else
        {
            f_rho = rho_r * vx_r;
            f_p   = (e_r + pt_r) * vx_r - vdotb_r * bx;
            f_v[0] = f_rho * vx_r - bx2 + pt_r;
            f_v[1] = f_rho * vr[1] - br0[1] * bx;
            f_v[2] = f_rho * vr[2] - br0[2] * bx;
            f_b[1] = br0[1] * vx_r - bx * vr[1];
            f_b[2] = br0[2] * vx_r - bx * vr[2];
            if(vf >= s_r)
            {
                reg = 3;
                if(vf != 0.0)
                {
                    f_rho -= vf * rho_r;
                    f_p   -= vf * e_r;
                    for(int k = 0; k < 3; ++k) {f_v[k] -= vf * rho_r * vr[k];}
                    f_b[1] -= vf * br0[1];
                    f_b[2] -= vf * br0[2];
                }
            }
            else
            {
                hlld_star_state_forward(rho_r, vx_r, vr[1], vr[2], br0[1], br0[2], bx, s_r, s_m, p_m, small_num,
                                        us_rho, us_vy, us_vz, us_by, us_bz, dummy_deg);
                sq_us = sqrt(us_rho);
                s_star = s_m + fabs(bx) / sq_us;
                vdotb_us = s_m * bx + us_vy * us_by + us_vz * us_bz;
                us_e = (e_r * (s_r - vx_r) - pt_r * vx_r + p_m * s_m + bx * (vdotb_r - vdotb_us)) / (s_r - s_m);

                f_rho -= s_r * rho_r;
                f_p   -= s_r * e_r;
                for(int k = 0; k < 3; ++k) {f_v[k] -= s_r * rho_r * vr[k];}
                f_b[1] -= s_r * br0[1];
                f_b[2] -= s_r * br0[2];

                if((vf >= s_star) || (0.5 * bx2 < small_num * p_m))
                {
                    reg = 4;
                    const double dS = s_r - vf;
                    f_rho += dS * us_rho;
                    f_p   += dS * us_e;
                    f_v[0] += dS * us_rho * s_m;
                    f_v[1] += dS * us_rho * us_vy;
                    f_v[2] += dS * us_rho * us_vz;
                    f_b[1] += dS * us_by;
                    f_b[2] += dS * us_bz;
                }
                else
                {
                    reg = 5;
                    const double dS1 = s_r - s_star;
                    f_rho += dS1 * us_rho;
                    f_p   += dS1 * us_e;
                    f_v[0] += dS1 * us_rho * s_m;
                    f_v[1] += dS1 * us_rho * us_vy;
                    f_v[2] += dS1 * us_rho * us_vz;
                    f_b[1] += dS1 * us_by;
                    f_b[2] += dS1 * us_bz;

                    hlld_star_state_forward(rho_l, vx_l, vl[1], vl[2], bl0[1], bl0[2], bx, s_l, s_m, p_m, small_num,
                                            vs_rho, vs_vy, vs_vz, vs_by, vs_bz, dummy_deg);
                    sq_vs = sqrt(vs_rho);
                    const double irw = 1.0 / (sq_us + sq_vs);
                    uss_vy = irw * (sq_us * us_vy + sq_vs * vs_vy + (us_by - vs_by) * sign_bx);
                    uss_vz = irw * (sq_us * us_vz + sq_vs * vs_vz + (us_bz - vs_bz) * sign_bx);
                    uss_by = irw * (sq_us * vs_by + sq_vs * us_by + sq_us * sq_vs * (us_vy - vs_vy) * sign_bx);
                    uss_bz = irw * (sq_us * vs_bz + sq_vs * us_bz + sq_us * sq_vs * (us_vz - vs_vz) * sign_bx);
                    vdotb_uss = s_m * bx + uss_vy * uss_by + uss_vz * uss_bz;
                    uss_e = us_e + sq_us * (vdotb_us - vdotb_uss) * sign_bx;

                    const double dS2 = s_star - vf;
                    f_rho += dS2 * us_rho;
                    f_p   += dS2 * uss_e;
                    f_v[0] += dS2 * us_rho * s_m;
                    f_v[1] += dS2 * us_rho * uss_vy;
                    f_v[2] += dS2 * us_rho * uss_vz;
                    f_b[1] += dS2 * uss_by;
                    f_b[2] += dS2 * uss_bz;
                }
            }
        }

        /* ---- Reverse Step 1: Rotate flux bars from lab frame -> face frame ---- */
        const double fv_b[3] = {dot3(flux_v_lab_bar, n_b), dot3(flux_v_lab_bar, m_b), dot3(flux_v_lab_bar, p_b)};
        const double fb_b[3] = {dot3(flux_b_lab_bar, n_b), dot3(flux_b_lab_bar, m_b), dot3(flux_b_lab_bar, p_b)};
        for(int d = 0; d < 3; ++d)
        {
            n_b_bar[d] += flux_v_lab_bar[d] * f_v[0] + flux_b_lab_bar[d] * f_b[0];
            m_b_bar[d] += flux_v_lab_bar[d] * f_v[1] + flux_b_lab_bar[d] * f_b[1];
            p_b_bar[d] += flux_v_lab_bar[d] * f_v[2] + flux_b_lab_bar[d] * f_b[2];
        }

        /* ---- Reverse Step 2: HLLD fan -> (rho, p, pt, e, v, b_tang, bx, s_l, s_r, s_m, p_m) ---- */
        double p_m_bar = p_m_bar_ext;
        double s_m_bar = s_m_bar_ext;
        double vf_bar = s_m_bar_ext; /* wait: Riemann_out->S_M = vf (which is s_m for MFM, 0 for MFV) */
        s_m_bar = 0.0;
        /* Fluxes.B[0] = -vf * bx */
        vf_bar -= fb_b[0] * bx;
        bx_bar -= fb_b[0] * vf;

        double s_l_bar = 0.0, s_r_bar = 0.0;
        double pt_l_bar = 0.0, pt_r_bar = 0.0;
        double e_l_bar = 0.0, e_r_bar = 0.0;
        double vdotb_l_bar = 0.0, vdotb_r_bar = 0.0;
        double us_rho_bar = 0.0, us_vy_bar = 0.0, us_vz_bar = 0.0, us_by_bar = 0.0, us_bz_bar = 0.0, us_e_bar = 0.0;
        double vs_rho_bar = 0.0, vs_vy_bar = 0.0, vs_vz_bar = 0.0, vs_by_bar = 0.0, vs_bz_bar = 0.0;
        double uss_vy_bar = 0.0, uss_vz_bar = 0.0, uss_by_bar = 0.0, uss_bz_bar = 0.0, uss_e_bar = 0.0;

        /* Face_MagneticPressure bar */
        if(face_pmag_bar_ext != 0.0)
        {
            if(reg == 0)
            {
                bx_bar     += face_pmag_bar_ext * bx;
                bl0_bar[1] += face_pmag_bar_ext * bl0[1];
                bl0_bar[2] += face_pmag_bar_ext * bl0[2];
            }
            else if(reg == 1)
            {
                /* 0.25 * (|B_us|^2 + |B_vs|^2) */
                bx_bar    += face_pmag_bar_ext * bx;
                us_by_bar += 0.5 * face_pmag_bar_ext * us_by;
                us_bz_bar += 0.5 * face_pmag_bar_ext * us_bz;
                vs_by_bar += 0.5 * face_pmag_bar_ext * vs_by;
                vs_bz_bar += 0.5 * face_pmag_bar_ext * vs_bz;
            }
            else if(reg == 2 || reg == 5)
            {
                bx_bar     += face_pmag_bar_ext * bx;
                uss_by_bar += face_pmag_bar_ext * uss_by;
                uss_bz_bar += face_pmag_bar_ext * uss_bz;
            }
            else if(reg == 3)
            {
                bx_bar     += face_pmag_bar_ext * bx;
                br0_bar[1] += face_pmag_bar_ext * br0[1];
                br0_bar[2] += face_pmag_bar_ext * br0[2];
            }
            else /* reg == 4 */
            {
                bx_bar    += face_pmag_bar_ext * bx;
                us_by_bar += face_pmag_bar_ext * us_by;
                us_bz_bar += face_pmag_bar_ext * us_bz;
            }
        }

        const double frho_b = flux_rho_bar;
        const double fp_b = flux_p_bar;

        if(reg <= 2) /* Left fan */
        {
            if(reg == 0)
            {
                if(vf != 0.0)
                {
                    vf_bar     -= frho_b * rho_l + fp_b * e_l
                                + fv_b[0] * rho_l * vl[0] + fv_b[1] * rho_l * vl[1] + fv_b[2] * rho_l * vl[2]
                                + fb_b[1] * bl0[1] + fb_b[2] * bl0[2];
                    rho_l_bar  -= vf * (frho_b + fv_b[0] * vl[0] + fv_b[1] * vl[1] + fv_b[2] * vl[2]);
                    e_l_bar    -= vf * fp_b;
                    for(int k = 0; k < 3; ++k) {vl_bar[k] -= vf * fv_b[k] * rho_l;}
                    bl0_bar[1] -= vf * fb_b[1];
                    bl0_bar[2] -= vf * fb_b[2];
                }
            }
            else
            {
                double s_star_bar = 0.0;
                double vdotb_us_bar = 0.0;
                double sq_us_bar = 0.0, sq_vs_bar = 0.0;
                if(reg == 1)
                {
                    const double dS = s_l - vf;
                    const double dS_bar = frho_b * us_rho + fp_b * us_e
                                        + fv_b[0] * us_rho * s_m + fv_b[1] * us_rho * us_vy + fv_b[2] * us_rho * us_vz
                                        + fb_b[1] * us_by + fb_b[2] * us_bz;
                    s_l_bar    += dS_bar;
                    vf_bar     -= dS_bar;
                    us_rho_bar += dS * (frho_b + fv_b[0] * s_m + fv_b[1] * us_vy + fv_b[2] * us_vz);
                    us_e_bar   += dS * fp_b;
                    s_m_bar    += dS * fv_b[0] * us_rho;
                    us_vy_bar  += dS * fv_b[1] * us_rho;
                    us_vz_bar  += dS * fv_b[2] * us_rho;
                    us_by_bar  += dS * fb_b[1];
                    us_bz_bar  += dS * fb_b[2];
                }
                else /* reg == 2 */
                {
                    const double dS2 = s_star - vf;
                    const double dS2_bar = frho_b * us_rho + fp_b * uss_e
                                         + fv_b[0] * us_rho * s_m + fv_b[1] * us_rho * uss_vy + fv_b[2] * us_rho * uss_vz
                                         + fb_b[1] * uss_by + fb_b[2] * uss_bz;
                    s_star_bar += dS2_bar;
                    vf_bar     -= dS2_bar;
                    us_rho_bar += dS2 * (frho_b + fv_b[0] * s_m + fv_b[1] * uss_vy + fv_b[2] * uss_vz);
                    uss_e_bar  += dS2 * fp_b;
                    s_m_bar    += dS2 * fv_b[0] * us_rho;
                    uss_vy_bar += dS2 * fv_b[1] * us_rho;
                    uss_vz_bar += dS2 * fv_b[2] * us_rho;
                    uss_by_bar += dS2 * fb_b[1];
                    uss_bz_bar += dS2 * fb_b[2];

                    /* Backprop uss_e = us_e - sq_us * (vdotb_us - vdotb_uss) * sign_bx */
                    us_e_bar     += uss_e_bar;
                    sq_us_bar    -= uss_e_bar * (vdotb_us - vdotb_uss) * sign_bx;
                    vdotb_us_bar -= uss_e_bar * sq_us * sign_bx;
                    const double vdotb_uss_bar = uss_e_bar * sq_us * sign_bx;
                    s_m_bar    += vdotb_uss_bar * bx;
                    bx_bar     += vdotb_uss_bar * s_m;
                    uss_vy_bar += vdotb_uss_bar * uss_by;
                    uss_by_bar += vdotb_uss_bar * uss_vy;
                    uss_vz_bar += vdotb_uss_bar * uss_bz;
                    uss_bz_bar += vdotb_uss_bar * uss_vz;

                    /* Backprop uss_vy, uss_vz, uss_by, uss_bz */
                    const double irw = 1.0 / (sq_us + sq_vs);
                    auto adj_uss_comp = [&](double uv, double vv, double ub, double vb,
                                            double uv_out, double ub_out,
                                            double uv_out_b, double ub_out_b,
                                            double &uv_b, double &vv_b, double &ub_b, double &vb_b) {
                        const double irw_b = -(uv_out_b * uv_out + ub_out_b * ub_out) * irw;
                        sq_us_bar += irw_b; sq_vs_bar += irw_b;
                        const double cv = uv_out_b * irw;
                        sq_us_bar += cv * uv; uv_b += cv * sq_us;
                        sq_vs_bar += cv * vv; vv_b += cv * sq_vs;
                        vb_b += cv * sign_bx; ub_b -= cv * sign_bx;
                        const double cb = ub_out_b * irw;
                        sq_us_bar += cb * (vb + sq_vs * (vv - uv) * sign_bx);
                        sq_vs_bar += cb * (ub + sq_us * (vv - uv) * sign_bx);
                        vb_b += cb * sq_us; ub_b += cb * sq_vs;
                        vv_b += cb * sq_us * sq_vs * sign_bx;
                        uv_b -= cb * sq_us * sq_vs * sign_bx;
                    };
                    adj_uss_comp(us_vy, vs_vy, us_by, vs_by, uss_vy, uss_by, uss_vy_bar, uss_by_bar,
                                 us_vy_bar, vs_vy_bar, us_by_bar, vs_by_bar);
                    adj_uss_comp(us_vz, vs_vz, us_bz, vs_bz, uss_vz, uss_bz, uss_vz_bar, uss_bz_bar,
                                 us_vz_bar, vs_vz_bar, us_bz_bar, vs_bz_bar);

                    const double dS1 = s_l - s_star;
                    const double dS1_bar = frho_b * us_rho + fp_b * us_e
                                         + fv_b[0] * us_rho * s_m + fv_b[1] * us_rho * us_vy + fv_b[2] * us_rho * us_vz
                                         + fb_b[1] * us_by + fb_b[2] * us_bz;
                    s_l_bar    += dS1_bar;
                    s_star_bar -= dS1_bar;
                    us_rho_bar += dS1 * (frho_b + fv_b[0] * s_m + fv_b[1] * us_vy + fv_b[2] * us_vz);
                    us_e_bar   += dS1 * fp_b;
                    s_m_bar    += dS1 * fv_b[0] * us_rho;
                    us_vy_bar  += dS1 * fv_b[1] * us_rho;
                    us_vz_bar  += dS1 * fv_b[2] * us_rho;
                    us_by_bar  += dS1 * fb_b[1];
                    us_bz_bar  += dS1 * fb_b[2];
                }

                /* Backprop -s_l * U_L */
                s_l_bar    -= frho_b * rho_l + fp_b * e_l
                            + fv_b[0] * rho_l * vl[0] + fv_b[1] * rho_l * vl[1] + fv_b[2] * rho_l * vl[2]
                            + fb_b[1] * bl0[1] + fb_b[2] * bl0[2];
                rho_l_bar  -= s_l * (frho_b + fv_b[0] * vl[0] + fv_b[1] * vl[1] + fv_b[2] * vl[2]);
                e_l_bar    -= s_l * fp_b;
                for(int k = 0; k < 3; ++k) {vl_bar[k] -= s_l * fv_b[k] * rho_l;}
                bl0_bar[1] -= s_l * fb_b[1];
                bl0_bar[2] -= s_l * fb_b[2];

                /* Backprop us_e = (e_l*(s_l-vx_l) - pt_l*vx_l + p_m*s_m + bx*(vdotb_l - vdotb_us)) / (s_l - s_m) */
                const double inv_dsl = 1.0 / (s_l - s_m);
                const double ce = us_e_bar * inv_dsl;
                e_l_bar      += ce * (s_l - vx_l);
                s_l_bar      += ce * (e_l - us_e);
                s_m_bar      += ce * (p_m + us_e);
                vl_bar[0]    -= ce * (e_l + pt_l);
                pt_l_bar     -= ce * vx_l;
                p_m_bar      += ce * s_m;
                bx_bar       += ce * (vdotb_l - vdotb_us);
                vdotb_l_bar  += ce * bx;
                vdotb_us_bar -= ce * bx;

                /* Backprop vdotb_us = s_m*bx + us_vy*us_by + us_vz*us_bz */
                s_m_bar   += vdotb_us_bar * bx;
                bx_bar    += vdotb_us_bar * s_m;
                us_vy_bar += vdotb_us_bar * us_by;
                us_by_bar += vdotb_us_bar * us_vy;
                us_vz_bar += vdotb_us_bar * us_bz;
                us_bz_bar += vdotb_us_bar * us_vz;

                /* Backprop s_star = s_m - fabs(bx) / sq_us */
                s_m_bar   += s_star_bar;
                bx_bar    -= s_star_bar * sign_bx / sq_us;
                sq_us_bar += s_star_bar * fabs(bx) / us_rho;

                us_rho_bar += 0.5 * sq_us_bar / sq_us;
                if(sq_vs > 0.0) {vs_rho_bar += 0.5 * sq_vs_bar / sq_vs;}

                /* Backprop U_s (left) and V_s (right) */
                hlld_star_state_adjoint(rho_l, vx_l, vl[1], vl[2], bl0[1], bl0[2], bx, s_l, s_m, p_m, small_num,
                                        us_rho_bar, us_vy_bar, us_vz_bar, us_by_bar, us_bz_bar,
                                        rho_l_bar, vl_bar[0], vl_bar[1], vl_bar[2], bl0_bar[1], bl0_bar[2],
                                        bx_bar, s_l_bar, s_m_bar);
                hlld_star_state_adjoint(rho_r, vx_r, vr[1], vr[2], br0[1], br0[2], bx, s_r, s_m, p_m, small_num,
                                        vs_rho_bar, vs_vy_bar, vs_vz_bar, vs_by_bar, vs_bz_bar,
                                        rho_r_bar, vr_bar[0], vr_bar[1], vr_bar[2], br0_bar[1], br0_bar[2],
                                        bx_bar, s_r_bar, s_m_bar);
            }

            /* Backprop F_L */
            const double fr0_l = rho_l * vx_l;
            const double fr0_l_b = frho_b + fv_b[0] * vx_l + fv_b[1] * vl[1] + fv_b[2] * vl[2];
            rho_l_bar   += fr0_l_b * vx_l;
            vl_bar[0]   += fr0_l_b * rho_l + fv_b[0] * fr0_l + fp_b * (e_l + pt_l)
                         + fb_b[1] * bl0[1] + fb_b[2] * bl0[2];
            vl_bar[1]   += fv_b[1] * fr0_l - fb_b[1] * bx;
            vl_bar[2]   += fv_b[2] * fr0_l - fb_b[2] * bx;
            e_l_bar     += fp_b * vx_l;
            pt_l_bar    += fp_b * vx_l + fv_b[0];
            vdotb_l_bar -= fp_b * bx;
            bx_bar      -= fp_b * vdotb_l + fv_b[0] * 2.0 * bx
                         + fv_b[1] * bl0[1] + fv_b[2] * bl0[2]
                         + fb_b[1] * vl[1] + fb_b[2] * vl[2];
            bl0_bar[1]  += -fv_b[1] * bx + fb_b[1] * vx_l;
            bl0_bar[2]  += -fv_b[2] * bx + fb_b[2] * vx_l;
        }
        else /* Right fan (reg == 3, 4, 5) */
        {
            if(reg == 3)
            {
                if(vf != 0.0)
                {
                    vf_bar     -= frho_b * rho_r + fp_b * e_r
                                + fv_b[0] * rho_r * vr[0] + fv_b[1] * rho_r * vr[1] + fv_b[2] * rho_r * vr[2]
                                + fb_b[1] * br0[1] + fb_b[2] * br0[2];
                    rho_r_bar  -= vf * (frho_b + fv_b[0] * vr[0] + fv_b[1] * vr[1] + fv_b[2] * vr[2]);
                    e_r_bar    -= vf * fp_b;
                    for(int k = 0; k < 3; ++k) {vr_bar[k] -= vf * fv_b[k] * rho_r;}
                    br0_bar[1] -= vf * fb_b[1];
                    br0_bar[2] -= vf * fb_b[2];
                }
            }
            else
            {
                double s_star_bar = 0.0;
                double vdotb_us_bar = 0.0;
                double sq_us_bar = 0.0, sq_vs_bar = 0.0;
                if(reg == 4)
                {
                    const double dS = s_r - vf;
                    const double dS_bar = frho_b * us_rho + fp_b * us_e
                                        + fv_b[0] * us_rho * s_m + fv_b[1] * us_rho * us_vy + fv_b[2] * us_rho * us_vz
                                        + fb_b[1] * us_by + fb_b[2] * us_bz;
                    s_r_bar    += dS_bar;
                    vf_bar     -= dS_bar;
                    us_rho_bar += dS * (frho_b + fv_b[0] * s_m + fv_b[1] * us_vy + fv_b[2] * us_vz);
                    us_e_bar   += dS * fp_b;
                    s_m_bar    += dS * fv_b[0] * us_rho;
                    us_vy_bar  += dS * fv_b[1] * us_rho;
                    us_vz_bar  += dS * fv_b[2] * us_rho;
                    us_by_bar  += dS * fb_b[1];
                    us_bz_bar  += dS * fb_b[2];
                }
                else /* reg == 5 */
                {
                    const double dS2 = s_star - vf;
                    const double dS2_bar = frho_b * us_rho + fp_b * uss_e
                                         + fv_b[0] * us_rho * s_m + fv_b[1] * us_rho * uss_vy + fv_b[2] * us_rho * uss_vz
                                         + fb_b[1] * uss_by + fb_b[2] * uss_bz;
                    s_star_bar += dS2_bar;
                    vf_bar     -= dS2_bar;
                    us_rho_bar += dS2 * (frho_b + fv_b[0] * s_m + fv_b[1] * uss_vy + fv_b[2] * uss_vz);
                    uss_e_bar  += dS2 * fp_b;
                    s_m_bar    += dS2 * fv_b[0] * us_rho;
                    uss_vy_bar += dS2 * fv_b[1] * us_rho;
                    uss_vz_bar += dS2 * fv_b[2] * us_rho;
                    uss_by_bar += dS2 * fb_b[1];
                    uss_bz_bar += dS2 * fb_b[2];

                    /* Backprop uss_e = us_e + sq_us * (vdotb_us - vdotb_uss) * sign_bx */
                    us_e_bar     += uss_e_bar;
                    sq_us_bar    += uss_e_bar * (vdotb_us - vdotb_uss) * sign_bx;
                    vdotb_us_bar += uss_e_bar * sq_us * sign_bx;
                    const double vdotb_uss_bar = -uss_e_bar * sq_us * sign_bx;
                    s_m_bar    += vdotb_uss_bar * bx;
                    bx_bar     += vdotb_uss_bar * s_m;
                    uss_vy_bar += vdotb_uss_bar * uss_by;
                    uss_by_bar += vdotb_uss_bar * uss_vy;
                    uss_vz_bar += vdotb_uss_bar * uss_bz;
                    uss_bz_bar += vdotb_uss_bar * uss_vz;

                    const double irw = 1.0 / (sq_us + sq_vs);
                    auto adj_uss_comp_r = [&](double uv, double vv, double ub, double vb,
                                              double uv_out, double ub_out,
                                              double uv_out_b, double ub_out_b,
                                              double &uv_b, double &vv_b, double &ub_b, double &vb_b) {
                        const double irw_b = -(uv_out_b * uv_out + ub_out_b * ub_out) * irw;
                        sq_us_bar += irw_b; sq_vs_bar += irw_b;
                        const double cv = uv_out_b * irw;
                        sq_us_bar += cv * uv; uv_b += cv * sq_us;
                        sq_vs_bar += cv * vv; vv_b += cv * sq_vs;
                        ub_b += cv * sign_bx; vb_b -= cv * sign_bx;
                        const double cb = ub_out_b * irw;
                        sq_us_bar += cb * (vb + sq_vs * (uv - vv) * sign_bx);
                        sq_vs_bar += cb * (ub + sq_us * (uv - vv) * sign_bx);
                        vb_b += cb * sq_us; ub_b += cb * sq_vs;
                        uv_b += cb * sq_us * sq_vs * sign_bx;
                        vv_b -= cb * sq_us * sq_vs * sign_bx;
                    };
                    adj_uss_comp_r(us_vy, vs_vy, us_by, vs_by, uss_vy, uss_by, uss_vy_bar, uss_by_bar,
                                   us_vy_bar, vs_vy_bar, us_by_bar, vs_by_bar);
                    adj_uss_comp_r(us_vz, vs_vz, us_bz, vs_bz, uss_vz, uss_bz, uss_vz_bar, uss_bz_bar,
                                   us_vz_bar, vs_vz_bar, us_bz_bar, vs_bz_bar);

                    const double dS1 = s_r - s_star;
                    const double dS1_bar = frho_b * us_rho + fp_b * us_e
                                         + fv_b[0] * us_rho * s_m + fv_b[1] * us_rho * us_vy + fv_b[2] * us_rho * us_vz
                                         + fb_b[1] * us_by + fb_b[2] * us_bz;
                    s_r_bar    += dS1_bar;
                    s_star_bar -= dS1_bar;
                    us_rho_bar += dS1 * (frho_b + fv_b[0] * s_m + fv_b[1] * us_vy + fv_b[2] * us_vz);
                    us_e_bar   += dS1 * fp_b;
                    s_m_bar    += dS1 * fv_b[0] * us_rho;
                    us_vy_bar  += dS1 * fv_b[1] * us_rho;
                    us_vz_bar  += dS1 * fv_b[2] * us_rho;
                    us_by_bar  += dS1 * fb_b[1];
                    us_bz_bar  += dS1 * fb_b[2];
                }

                /* Backprop -s_r * U_R */
                s_r_bar    -= frho_b * rho_r + fp_b * e_r
                            + fv_b[0] * rho_r * vr[0] + fv_b[1] * rho_r * vr[1] + fv_b[2] * rho_r * vr[2]
                            + fb_b[1] * br0[1] + fb_b[2] * br0[2];
                rho_r_bar  -= s_r * (frho_b + fv_b[0] * vr[0] + fv_b[1] * vr[1] + fv_b[2] * vr[2]);
                e_r_bar    -= s_r * fp_b;
                for(int k = 0; k < 3; ++k) {vr_bar[k] -= s_r * fv_b[k] * rho_r;}
                br0_bar[1] -= s_r * fb_b[1];
                br0_bar[2] -= s_r * fb_b[2];

                /* Backprop us_e = (e_r*(s_r-vx_r) - pt_r*vx_r + p_m*s_m + bx*(vdotb_r - vdotb_us)) / (s_r - s_m) */
                const double inv_dsr = 1.0 / (s_r - s_m);
                const double ce = us_e_bar * inv_dsr;
                e_r_bar      += ce * (s_r - vx_r);
                s_r_bar      += ce * (e_r - us_e);
                s_m_bar      += ce * (p_m + us_e);
                vr_bar[0]    -= ce * (e_r + pt_r);
                pt_r_bar     -= ce * vx_r;
                p_m_bar      += ce * s_m;
                bx_bar       += ce * (vdotb_r - vdotb_us);
                vdotb_r_bar  += ce * bx;
                vdotb_us_bar -= ce * bx;

                s_m_bar   += vdotb_us_bar * bx;
                bx_bar    += vdotb_us_bar * s_m;
                us_vy_bar += vdotb_us_bar * us_by;
                us_by_bar += vdotb_us_bar * us_vy;
                us_vz_bar += vdotb_us_bar * us_bz;
                us_bz_bar += vdotb_us_bar * us_vz;

                /* s_star = s_m + fabs(bx) / sq_us */
                s_m_bar   += s_star_bar;
                bx_bar    += s_star_bar * sign_bx / sq_us;
                sq_us_bar -= s_star_bar * fabs(bx) / us_rho;

                us_rho_bar += 0.5 * sq_us_bar / sq_us;
                if(reg == 5 && sq_vs > 0.0) {vs_rho_bar += 0.5 * sq_vs_bar / sq_vs;}

                hlld_star_state_adjoint(rho_r, vx_r, vr[1], vr[2], br0[1], br0[2], bx, s_r, s_m, p_m, small_num,
                                        us_rho_bar, us_vy_bar, us_vz_bar, us_by_bar, us_bz_bar,
                                        rho_r_bar, vr_bar[0], vr_bar[1], vr_bar[2], br0_bar[1], br0_bar[2],
                                        bx_bar, s_r_bar, s_m_bar);
                if(reg == 5)
                {
                    hlld_star_state_adjoint(rho_l, vx_l, vl[1], vl[2], bl0[1], bl0[2], bx, s_l, s_m, p_m, small_num,
                                            vs_rho_bar, vs_vy_bar, vs_vz_bar, vs_by_bar, vs_bz_bar,
                                            rho_l_bar, vl_bar[0], vl_bar[1], vl_bar[2], bl0_bar[1], bl0_bar[2],
                                            bx_bar, s_l_bar, s_m_bar);
                }
            }

            /* Backprop F_R */
            const double fr0_r = rho_r * vx_r;
            const double fr0_r_b = frho_b + fv_b[0] * vx_r + fv_b[1] * vr[1] + fv_b[2] * vr[2];
            rho_r_bar   += fr0_r_b * vx_r;
            vr_bar[0]   += fr0_r_b * rho_r + fv_b[0] * fr0_r + fp_b * (e_r + pt_r)
                         + fb_b[1] * br0[1] + fb_b[2] * br0[2];
            vr_bar[1]   += fv_b[1] * fr0_r - fb_b[1] * bx;
            vr_bar[2]   += fv_b[2] * fr0_r - fb_b[2] * bx;
            e_r_bar     += fp_b * vx_r;
            pt_r_bar    += fp_b * vx_r + fv_b[0];
            vdotb_r_bar -= fp_b * bx;
            bx_bar      -= fp_b * vdotb_r + fv_b[0] * 2.0 * bx
                         + fv_b[1] * br0[1] + fv_b[2] * br0[2]
                         + fb_b[1] * vr[1] + fb_b[2] * vr[2];
            br0_bar[1]  += -fv_b[1] * bx + fb_b[1] * vx_r;
            br0_bar[2]  += -fv_b[2] * bx + fb_b[2] * vx_r;
        }

        if(!is_mfv) {s_m_bar += vf_bar;}

        /* Backprop vdotb_l/r and e_l/r */
        vl_bar[0]  += vdotb_l_bar * bx;     bx_bar     += vdotb_l_bar * vx_l;
        vl_bar[1]  += vdotb_l_bar * bl0[1]; bl0_bar[1] += vdotb_l_bar * vl[1];
        vl_bar[2]  += vdotb_l_bar * bl0[2]; bl0_bar[2] += vdotb_l_bar * vl[2];
        vr_bar[0]  += vdotb_r_bar * bx;     bx_bar     += vdotb_r_bar * vx_r;
        vr_bar[1]  += vdotb_r_bar * br0[1]; br0_bar[1] += vdotb_r_bar * vr[1];
        vr_bar[2]  += vdotb_r_bar * br0[2]; br0_bar[2] += vdotb_r_bar * vr[2];

        p_l_bar   += e_l_bar / gm1;
        rho_l_bar += 0.5 * e_l_bar * v2_l;
        for(int k = 0; k < 3; ++k) {vl_bar[k] += e_l_bar * rho_l * vl[k];}
        p_r_bar   += e_r_bar / gm1;
        rho_r_bar += 0.5 * e_r_bar * v2_r;
        for(int k = 0; k < 3; ++k) {vr_bar[k] += e_r_bar * rho_r * vr[k];}
        double b2_l_bar = 0.5 * e_l_bar;
        double b2_r_bar = 0.5 * e_r_bar;

        /* ---- Reverse Step 3: P_M, S_M, S_L, S_R -> (pt_l/r, rho_l/r, vx_l/r, cfast_l/r) ---- */
        /* P_M = pt_l + rwt_l * (s_m - vx_l) */
        pt_l_bar  += p_m_bar;
        double rwt_l_bar = p_m_bar * (s_m - vx_l);
        s_m_bar   += p_m_bar * rwt_l;
        vl_bar[0] -= p_m_bar * rwt_l;

        /* S_M = ((pt_r - pt_l) + rwt_l*vx_l - rwt_r*vx_r) / (rwt_l - rwt_r) */
        const double inv_dr = 1.0 / (rwt_l - rwt_r);
        pt_r_bar  += s_m_bar * inv_dr;
        pt_l_bar  -= s_m_bar * inv_dr;
        rwt_l_bar += s_m_bar * (vx_l - s_m) * inv_dr;
        double rwt_r_bar = s_m_bar * (-vx_r + s_m) * inv_dr;
        vl_bar[0] += s_m_bar * rwt_l * inv_dr;
        vr_bar[0] -= s_m_bar * rwt_r * inv_dr;

        rho_l_bar += rwt_l_bar * (s_l - vx_l);
        s_l_bar   += rwt_l_bar * rho_l;
        vl_bar[0] -= rwt_l_bar * rho_l;
        rho_r_bar += rwt_r_bar * (s_r - vx_r);
        s_r_bar   += rwt_r_bar * rho_r;
        vr_bar[0] -= rwt_r_bar * rho_r;

        double cfast_l_bar = 0.0, cfast_r_bar = 0.0;
        if(ws_branch == 0)
        {
            if(vx_l <= vx_r) {vl_bar[0] += s_l_bar; vr_bar[0] += s_r_bar;}
            else             {vr_bar[0] += s_l_bar; vl_bar[0] += s_r_bar;}
            const double c_eff_bar = s_r_bar - s_l_bar;
            if(cfast_l >= cfast_r) {cfast_l_bar += c_eff_bar;}
            else                   {cfast_r_bar += c_eff_bar;}
        }
        else if(ws_branch == 1)
        {
            double vx_roe_bar = 0.0, cs_roe_bar = 0.0;
            if(vx_r + cfast_r >= vx_roe + cs_roe) {vr_bar[0] += s_r_bar; cfast_r_bar += s_r_bar;}
            else                                  {vx_roe_bar += s_r_bar; cs_roe_bar += s_r_bar;}
            if(vx_l - cfast_l <= vx_roe - cs_roe) {vl_bar[0] += s_l_bar; cfast_l_bar -= s_l_bar;}
            else                                  {vx_roe_bar += s_l_bar; cs_roe_bar -= s_l_bar;}
            vl_bar[0]   += vx_roe_bar * sqrt_rl * inv_sqr;
            vr_bar[0]   += vx_roe_bar * sqrt_rr * inv_sqr;
            cfast_l_bar += cs_roe_bar * sqrt_rl * inv_sqr;
            cfast_r_bar += cs_roe_bar * sqrt_rr * inv_sqr;
            const double srl_b = (vx_roe_bar * (vx_l - vx_roe) + cs_roe_bar * (cfast_l - cs_roe)) * inv_sqr;
            const double srr_b = (vx_roe_bar * (vx_r - vx_roe) + cs_roe_bar * (cfast_r - cs_roe)) * inv_sqr;
            rho_l_bar += 0.5 * srl_b / sqrt_rl;
            rho_r_bar += 0.5 * srr_b / sqrt_rr;
        }
        else
        {
            const double sp_bar = s_r_bar - s_l_bar;
            if(fabs(vx_l) >= fabs(vx_r)) {vl_bar[0] += ((vx_l >= 0.0) ? 1.0 : -1.0) * sp_bar;}
            else                         {vr_bar[0] += ((vx_r >= 0.0) ? 1.0 : -1.0) * sp_bar;}
            if(cfast_l >= cfast_r) {cfast_l_bar += sp_bar;}
            else                   {cfast_r_bar += sp_bar;}
        }

        /* Backprop post-correction cfast_l, cfast_r, pt_l, pt_r */
        double cs2rho_l_bar = 0.0, cs2rho_r_bar = 0.0, bx2_bar = 0.0;
        cfast_mhd_adjoint(rho_l, cs2rho_l, b2_l, bx2, cfast_l_bar, rho_l_bar, cs2rho_l_bar, b2_l_bar, bx2_bar);
        cfast_mhd_adjoint(rho_r, cs2rho_r, b2_r, bx2, cfast_r_bar, rho_r_bar, cs2rho_r_bar, b2_r_bar, bx2_bar);

        p_l_bar  += pt_l_bar + ((gamma * p_l >= p_l) ? gamma : 1.0) * cs2rho_l_bar;
        p_r_bar  += pt_r_bar + ((gamma * p_r >= p_r) ? gamma : 1.0) * cs2rho_r_bar;
        b2_l_bar += 0.5 * pt_l_bar;
        b2_r_bar += 0.5 * pt_r_bar;

        bx_bar     += 2.0 * bx * (bx2_bar + b2_l_bar + b2_r_bar);
        bl0_bar[1] += 2.0 * bl0[1] * b2_l_bar;
        bl0_bar[2] += 2.0 * bl0[2] * b2_l_bar;
        br0_bar[1] += 2.0 * br0[1] * b2_r_bar;
        br0_bar[2] += 2.0 * br0[2] * b2_r_bar;
    }

    /* ---- Reverse Step 4: Dedner interface Bx, phi_normal_mean, phi_normal_db ---- */
#ifdef DIVBCLEANING_DEDNER
    {
        const double pm_b = (within_vac == 0) ? phi_norm_mean_bar_ext : 0.0;
        const double pd_b = (within_vac == 0) ? phi_norm_db_bar_ext : 0.0;
        const double mean_phi_num = c_l0 * phi_r + c_r0 * phi_l;
        const double db_num = c_l0 * c_r0 * (bl0[0] - br0[0]);

        double corr_norm_bar = bx_bar * corr_p
                             + pm_b * cinv * mean_phi_num
                             + pd_b * cinv * db_num;
        double corr_p_bar = bx_bar * corr_norm;
        double bx_mean_bar = bx_bar;

        /* Backprop phi_normal_mean and phi_normal_db */
        const double cm = pm_b * corr_norm * cinv;
        const double cd = pd_b * corr_norm * cinv;
        double cinv_bar = pm_b * corr_norm * mean_phi_num + pd_b * corr_norm * db_num;
        c_l0_bar  += cm * phi_r + cd * c_r0 * (bl0[0] - br0[0]);
        c_r0_bar  += cm * phi_l + cd * c_l0 * (bl0[0] - br0[0]);
        phi_r_bar += cm * c_l0;
        phi_l_bar += cm * c_r0;
        bl0_bar[0] += cd * c_l0 * c_r0;
        br0_bar[0] -= cd * c_l0 * c_r0;

        /* Backprop corr_norm */
        if(corr_clamped && corr_p_abs > 0.0)
        {
            const double sg_b = (bx_mean >= 0.0) ? 1.0 : -1.0;
            const double sg_p = (corr_p >= 0.0) ? 1.0 : -1.0;
            bx_mean_bar += corr_norm_bar * (DEDNER_IMPLICIT_LIMITER * sg_b / corr_p_abs);
            corr_p_bar  -= corr_norm_bar * (corr_norm * sg_p / corr_p_abs);
        }

        /* Backprop corr_p = cinv * (phi_l - phi_r) */
        cinv_bar  += corr_p_bar * (phi_l - phi_r);
        phi_l_bar += corr_p_bar * cinv;
        phi_r_bar -= corr_p_bar * cinv;

        /* Backprop bx_mean = cinv * (bl0[0]*c_l0 + br0[0]*c_r0) */
        cinv_bar   += bx_mean_bar * (bl0[0] * c_l0 + br0[0] * c_r0);
        bl0_bar[0] += bx_mean_bar * cinv * c_l0;
        br0_bar[0] += bx_mean_bar * cinv * c_r0;
        c_l0_bar   += bx_mean_bar * cinv * bl0[0];
        c_r0_bar   += bx_mean_bar * cinv * br0[0];

        /* Backprop cinv = 1 / (c_l0 + c_r0) */
        const double cs_b = -cinv_bar * cinv * cinv;
        c_l0_bar += cs_b;
        c_r0_bar += cs_b;

        /* Backprop pre-correction c_l0, c_r0 */
        double cs2l0_b = 0.0, b2l0_b = 0.0, bx2l0_b = 0.0;
        double cs2r0_b = 0.0, b2r0_b = 0.0, bx2r0_b = 0.0;
        cfast_mhd_adjoint(rho_l, cs2rho_l, b2_l0, bl0[0] * bl0[0], c_l0_bar, rho_l_bar, cs2l0_b, b2l0_b, bx2l0_b);
        cfast_mhd_adjoint(rho_r, cs2rho_r, b2_r0, br0[0] * br0[0], c_r0_bar, rho_r_bar, cs2r0_b, b2r0_b, bx2r0_b);
        p_l_bar += ((gamma * p_l >= p_l) ? gamma : 1.0) * cs2l0_b;
        p_r_bar += ((gamma * p_r >= p_r) ? gamma : 1.0) * cs2r0_b;
        bl0_bar[0] += 2.0 * bl0[0] * (b2l0_b + bx2l0_b);
        bl0_bar[1] += 2.0 * bl0[1] * b2l0_b;
        bl0_bar[2] += 2.0 * bl0[2] * b2l0_b;
        br0_bar[0] += 2.0 * br0[0] * (b2r0_b + bx2r0_b);
        br0_bar[1] += 2.0 * br0[1] * b2r0_b;
        br0_bar[2] += 2.0 * br0[2] * b2r0_b;
    }
#else
    bl0_bar[0] += 0.5 * bx_bar;
    br0_bar[0] += 0.5 * bx_bar;
    (void)c_l0_bar; (void)c_r0_bar;
#endif

    /* ---- Reverse Step 5: Rotate state bars back to lab frame & backprop basis (n, m, p) ---- */
    for(int d = 0; d < 3; ++d)
    {
        v_l_lab_bar[d] += vl_bar[0] * n_b[d] + vl_bar[1] * m_b[d] + vl_bar[2] * p_b[d];
        v_r_lab_bar[d] += vr_bar[0] * n_b[d] + vr_bar[1] * m_b[d] + vr_bar[2] * p_b[d];
        b_l_lab_bar[d] += bl0_bar[0] * n_b[d] + bl0_bar[1] * m_b[d] + bl0_bar[2] * p_b[d];
        b_r_lab_bar[d] += br0_bar[0] * n_b[d] + br0_bar[1] * m_b[d] + br0_bar[2] * p_b[d];

        n_b_bar[d] += vl_bar[0] * v_l_lab[d] + vr_bar[0] * v_r_lab[d]
                    + bl0_bar[0] * b_l_lab[d] + br0_bar[0] * b_r_lab[d];
        m_b_bar[d] += vl_bar[1] * v_l_lab[d] + vr_bar[1] * v_r_lab[d]
                    + bl0_bar[1] * b_l_lab[d] + br0_bar[1] * b_r_lab[d];
        p_b_bar[d] += vl_bar[2] * v_l_lab[d] + vr_bar[2] * v_r_lab[d]
                    + bl0_bar[2] * b_l_lab[d] + br0_bar[2] * b_r_lab[d];
    }

    if(!degen_rot)
    {
        /* Backprop p_b = cross(n_b, m_b) */
        n_b_bar[0] += m_b[1] * p_b_bar[2] - m_b[2] * p_b_bar[1];
        n_b_bar[1] += m_b[2] * p_b_bar[0] - m_b[0] * p_b_bar[2];
        n_b_bar[2] += m_b[0] * p_b_bar[1] - m_b[1] * p_b_bar[0];

        m_b_bar[0] += p_b_bar[1] * n_b[2] - p_b_bar[2] * n_b[1];
        m_b_bar[1] += p_b_bar[2] * n_b[0] - p_b_bar[0] * n_b[2];
        m_b_bar[2] += p_b_bar[0] * n_b[1] - p_b_bar[1] * n_b[0];

        /* Backprop m_b = (-n_y, n_x, 0) / mm */
        const double m_dot_mb = m_b[0] * m_b_bar[0] + m_b[1] * m_b_bar[1];
        const double u0_bar = (m_b_bar[0] - m_dot_mb * m_b[0]) / mm;
        const double u1_bar = (m_b_bar[1] - m_dot_mb * m_b[1]) / mm;
        n_b_bar[0] += u1_bar;
        n_b_bar[1] -= u0_bar;
    }

    for(int d = 0; d < 3; ++d) {n_unit_bar[d] += n_b_bar[d];}
}
#endif // MAGNETIC

} // namespace gizmo_diff

#endif // GIZMO_DIFFERENTIABLE_HYDRO_MHD_H
