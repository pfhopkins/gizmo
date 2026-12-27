#pragma once

/* Shared device-callable MFM/MFV Riemann policy helpers:
 *   1. Pairwise pressure limiter (`hydro_mfm_compute_press_tot_limiter`),
 *   2. 3-stage Riemann solver + 1st-order + zero-velocity retry sequence
 *      (`hydro_mfm_riemann_solve_with_retries`),
 *   3. MFM entropic face-switch thresholds and directional heat-transfer gate
 *      (`hydro_mfm_entropic_eps_bounds`, `hydro_mfm_entropic_face_switch_decide`).
 *
 * Single source of truth shared between `src/hydro/hydro_core_meshless_functions.h`
 * and `src/ml/ml_op_core_flow.cc` so both paths execute identical numerical policy.
 */

static inline GIZMO_GPU_FUNCTION double hydro_mfm_compute_press_tot_limiter(
    double Pressure_i, double Pressure_j,
    double rho_i, double rho_j,
    double v2_approach,
    double mag_p_i, double mag_p_j,
    double cf_a3inv, int recon_mode)
{
    double press_i_tot = Pressure_i + rho_i * v2_approach;
    double press_j_tot = Pressure_j + rho_j * v2_approach;
#ifdef MAGNETIC
    press_i_tot += mag_p_i;
    press_j_tot += mag_p_j;
    double press_tot_limiter = 2.0 * 1.1 * cf_a3inv * (press_i_tot + press_j_tot);
#else
    (void)mag_p_i; (void)mag_p_j;
    double press_tot_limiter = 1.1 * cf_a3inv * DMAX(press_i_tot, press_j_tot);
#endif
#if defined(EOS_GENERAL) || defined(HYDRO_MESHLESS_FINITE_VOLUME)
    press_tot_limiter *= 2.0;
#endif
#if (SLOPE_LIMITER_TOLERANCE == 2)
    press_tot_limiter *= 100.0;
#endif
    if(recon_mode == 0)
    {
        press_tot_limiter = DMAX(press_tot_limiter,
                                 DMAX(DMAX(Pressure_i, Pressure_j),
                                      2. * DMAX(rho_i, rho_j) * v2_approach));
    }
#if defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_ANEOS)
    press_tot_limiter = 1.e10 * (press_tot_limiter + 1.);
#endif
    return press_tot_limiter;
}

#ifndef HYDRO_SPH
template <typename SolveFn, typename Build1stFn, typename BuildZeroFn>
static inline GIZMO_GPU_FUNCTION bool hydro_mfm_riemann_solve_with_retries(
    struct Input_vec_Riemann &Riemann_vec,
    struct Riemann_outputs *Riemann_out,
    double press_tot_limiter,
    SolveFn &&solve_fn,
    Build1stFn &&build_1st,
    BuildZeroFn &&build_zero)
{
    solve_fn(Riemann_vec, Riemann_out, press_tot_limiter);
    if((Riemann_out->P_M < 0) || (isnan(Riemann_out->P_M)) || (Riemann_out->P_M > 1.4 * press_tot_limiter))
    {
        /* 1st-order cell-centered retry */
        build_1st(Riemann_vec);
        solve_fn(Riemann_vec, Riemann_out, 1.4 * press_tot_limiter);
        if((Riemann_out->P_M < 0) || (isnan(Riemann_out->P_M)))
        {
            /* zero-velocity fallback */
            build_zero(Riemann_vec);
            solve_fn(Riemann_vec, Riemann_out, 2.0 * press_tot_limiter);
            if((Riemann_out->P_M < 0) || (isnan(Riemann_out->P_M)))
            {
                return false;
            }
        }
    }
    return true;
}
#endif

static inline GIZMO_GPU_FUNCTION void hydro_mfm_entropic_eps_bounds(
    double &eps_big, double &eps_small)
{
    eps_big   = 0.5;
    eps_small = 1.e-3;
#ifdef HYDRO_MESHLESS_FINITE_MASS
#if defined(FORCE_ENTROPIC_EOS_BELOW)
    eps_small = (double)(FORCE_ENTROPIC_EOS_BELOW);
#elif !defined(SELFGRAVITY_OFF)
    eps_small = 1.e-2;
    eps_big   = 0.6;
#endif
#endif
}

static inline GIZMO_GPU_FUNCTION int hydro_mfm_entropic_face_switch_decide(
    double SM_over_ceff, double eps_small,
    double cnum2, double cnumcrit2,
    double thermal_order_i, double thermal_order_j,
    double du_old, double du_new,
    double facenorm_pm, double face_vel_i, double face_vel_j,
    int init_use_entropic)
{
    volatile int use_entropic_energy_equation = init_use_entropic; /* volatile: nvc++ device-code safety */
    const double epsilon_threshold_entropic_eos_ratio = 1.001;
    if(use_entropic_energy_equation && SM_over_ceff > eps_small && cnum2 < cnumcrit2)
    {
        if(thermal_order_i > epsilon_threshold_entropic_eos_ratio * thermal_order_j)
        {
            double dtoj = -du_old + facenorm_pm * face_vel_j;
            if(dtoj > 0) { use_entropic_energy_equation = 0; }
            else { if(dtoj < 0) { if(dtoj > -du_new + facenorm_pm * face_vel_j) { use_entropic_energy_equation = 0; } } }
        } else if(epsilon_threshold_entropic_eos_ratio * thermal_order_i < thermal_order_j) {
            double dtoi = +du_old - facenorm_pm * face_vel_i;
            if(dtoi > 0) { use_entropic_energy_equation = 0; }
            else { if(dtoi < 0) { if(dtoi > +du_new - facenorm_pm * face_vel_i) { use_entropic_energy_equation = 0; } } }
        } else {
            double dtoj = -du_old + facenorm_pm * face_vel_j;
            double dtoi = +du_old - facenorm_pm * face_vel_i;
            if(dtoj < 0) { if(dtoj > -du_new + facenorm_pm * face_vel_j) { use_entropic_energy_equation = 0; } }
            if(dtoi < 0) { if(dtoi > +du_new - facenorm_pm * face_vel_i) { use_entropic_energy_equation = 0; } }
        }
    }
    if(cnum2 >= cnumcrit2) { use_entropic_energy_equation = 1; }
    return use_entropic_energy_equation;
}
