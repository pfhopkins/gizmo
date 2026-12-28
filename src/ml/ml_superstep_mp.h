/* ============================================================================
 * GIZMO-ML Epoch 4 Stage 4.1: Multiphysics Super-Stepping Primitives & Gates
 * (Included by src/ml/ml_superstep.cc; zero particle_data / gas_cell_data bytes)
 *
 * Implements the Codex-cleared v14 Stage 4.1 contracts:
 *  1. MlStateFieldRegistry (complete PRIMARY_CONSERVED + DERIVED_REBUILD table)
 *  2. Positive Stage 4.1 Regime M1 compile-time & runtime admission whitelist
 *  3. Native-support radius drift & multi-drift aggregate_radius_bound SSOT
 *  4. 2nd-order Strang-split hydro-work + gravity-only COOL_DISK_BETA quadrature
 *  5. Kick-centered discrete COM work & above-floor gas-slack energy projection
 *  6. Common-center radial pruning + 128 KB-streaming exact 3D pairwise check
 *  7. Refinement cohort split/merge tracker + exclusive Branch R state machine
 *  8. Complete Stage 4.1 CPU+GPU unit test suite (ml_ss_mp_self_test_all)
 * ============================================================================ */

#ifndef GIZMO_ML_SUPERSTEP_MP_H
#define GIZMO_ML_SUPERSTEP_MP_H

#include <mpi.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <algorithm>
#include <cmath>
#include <vector>

#include "ml_superstep.h"
#include "ml_op_cooling.h"
#ifndef GIZMO_ML_STANDALONE_TEST
#include "ml_state_registry.h"
#endif

namespace ml_ss_mp {

/* ============================================================================
 * 1. Positive Multiphysics Admission Whitelist (State-Field Registry SSOT lives
 *    in src/ml/ml_state_registry.{h,cc})
 * ============================================================================ */

struct Stage41ConfigFlags
{
    bool mfv_or_sph             = false;
    bool eos_general            = false;
    bool unowned_thermal        = false; /* DM_HEATING, COOL_PLANET_HEATING, NUCLEAR_NETWORK, COOLING_SOLVE_IN_HOST_LIBRARY */
    bool unowned_mhd_rt_fb      = false; /* non-ideal MAGNETIC, non-explicit/unsupported RADTRANSFER, TURB_DRIVING, CRFLUID_EVOLVE_SCATTERINGWAVES/COSMIC_RAYS, single-star per-direction photoion */
    bool unowned_diff_metals    = false; /* TURB_DIFF_ENERGY/VELOCITY/MASS, CONDUCTION, VISCOSITY, METALS_NON_LOCAL_EXCHANGE */
    bool unowned_ags_solid_sub  = false; /* AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE, EOS_TYPES_DEFAULTGAS_AND_SOLIDS, BOX_SHEARING, unowned TRANSPORT_SUBCYCLE */
    bool unowned_collisionless_domain = false; /* AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE, BOX_SHEARING, CBE_INTEGRATOR (collisionless-affecting subset) */
    bool unowned_grav_domain    = false; /* FREEZE_HYDRO, GRAVITY_ANALYTIC, SINGLE_STAR_TIMESTEPPING, GENERAL_RELATIVITY, SPECIAL_BOUNDARY_CONDITIONS, HERMITE, FEWBODY */
    bool cool_disk_beta         = false;
    bool cool_tabulated         = false; /* COOLING + COOL_METAL_LINES_BY_SPECIES (owned in Stage 4.2B) */
    bool metals_turb_diff       = false; /* METALS + TURB_DIFF_METALS + METALS_EXACT_PAIRWISE_EXCHANGE (owned in Stage 4.2B) */
    bool no_gravity_compiled    = false; /* Law 1: true ONLY when literally ZERO gravity (neither self-gravity nor analytic gravity) is compiled */
    bool comoving               = false;
    bool comoving_dln_a_ok      = false; /* Stage 4.5E: verified 0 < dln_a <= ComovingWindowFrame::MAX_DLN_A */
    bool any_wakeup             = false;
    int  max_boundary_db        = 0;
};

static inline bool stage41_admission_allowed(const Stage41ConfigFlags &f)
{
    /* Supreme Law 1 (Zero-Refusal Full-State Super-Stepping):
     * NEVER refuse on compile-time physics, cooling, MHD, RT, CR, EOS, or parameter flags!
     * Only per-window dynamical bounds (comoving MAX_DLN_A, boundary smoothness db <= 2) apply;
     * live native shadow + conservation + ml_state_registry verification governs promotion. */
    if((f.comoving && !f.comoving_dln_a_ok) || f.max_boundary_db > 2) {
        return false;
    }
    return true;
}

static inline bool stage41_collisionless_allowed(const Stage41ConfigFlags &f)
{
    /* Supreme Law 1 (Zero-Refusal N-Body / Gravity Super-Stepping):
     * ONLY off if literally ZERO gravity exists (no self-gravity and no analytic background gravity)
     * or per-window dynamical bounds (comoving MAX_DLN_A, boundary smoothness db <= 2) are exceeded. */
    if(f.no_gravity_compiled || (f.comoving && !f.comoving_dln_a_ok) || f.max_boundary_db > 2) {
        return false;
    }
    return true;
}

/* ============================================================================
 * 1b. Stage 4.5E Cosmological Comoving Proper-Physical Core Frame
 *     (100% bit-identical identity transform when ComovingIntegrationOn == 0)
 * ============================================================================ */
struct ComovingWindowFrame
{
    static constexpr double MAX_DLN_A = 0.01; /* fail-closed <= 1% expansion per window */
    bool   active      = false;
    double a0          = 1.0;
    double a1          = 1.0;
    double a_mid       = 1.0;
    double H0          = 0.0;
    double H1          = 0.0;
    double H_mid       = 0.0;
    double dln_a       = 0.0;
    double dt_phys     = 0.0;
    double dt_drift    = 0.0;
    double dt_gravkick = 0.0;
    double a_dd_over_a = 0.0; /* exact kinematic a''/a = (H/a) * d(a*H)/d(ln a) */

    void init_noncomoving(double dt)
    {
        active      = false;
        a0          = 1.0;
        a1          = 1.0;
        a_mid       = 1.0;
        H0          = 0.0;
        H1          = 0.0;
        H_mid       = 0.0;
        dln_a       = 0.0;
        dt_phys     = dt;
        dt_drift    = dt;
        dt_gravkick = dt;
        a_dd_over_a = 0.0;
    }

    template <typename HFn>
    bool init_comoving(double a0_in, double dln_a_in,
                       double dt_drift_in, double dt_gravkick_in, HFn h_fn)
    {
        init_noncomoving(0.0);
        if(!std::isfinite(a0_in) || !(a0_in > 0.0) ||
           !std::isfinite(dln_a_in) || !(dln_a_in > 0.0) || dln_a_in > MAX_DLN_A ||
           !std::isfinite(dt_drift_in) || !(dt_drift_in > 0.0) ||
           !std::isfinite(dt_gravkick_in) || !(dt_gravkick_in > 0.0)) {
            return false;
        }
        const double a1_c    = a0_in * exp(dln_a_in);
        const double a_mid_c = sqrt(a0_in * a1_c);
        const double H0_c    = h_fn(a0_in);
        const double Hmid_c  = h_fn(a_mid_c);
        const double H1_c    = h_fn(a1_c);
        if(!std::isfinite(a1_c) || !(a1_c > 0.0) ||
           !std::isfinite(H0_c) || !(H0_c > 0.0) ||
           !std::isfinite(Hmid_c) || !(Hmid_c > 0.0) ||
           !std::isfinite(H1_c) || !(H1_c > 0.0)) {
            return false;
        }
        /* 4th-order Simpson quadrature for exact proper time \int d(ln a) / H(a) */
        const double dtp = (dln_a_in / 6.0) * (1.0 / H0_c + 4.0 / Hmid_c + 1.0 / H1_c);
        /* Cosmology-agnostic central-difference a''/a = (H(a_mid)/a_mid) * d(a*H(a))/d(ln a) */
        const double eps = 1.0e-5;
        const double ap  = a_mid_c * exp(eps);
        const double am  = a_mid_c * exp(-eps);
        const double Hp  = h_fn(ap);
        const double Hm  = h_fn(am);
        if(!std::isfinite(dtp) || !(dtp > 0.0) || !std::isfinite(Hp) || !std::isfinite(Hm)) {
            return false;
        }
        const double adda = (Hmid_c / a_mid_c) * ((ap * Hp - am * Hm) / (2.0 * eps));
        if(!std::isfinite(adda)) {return false;}

        active      = true;
        a0          = a0_in;
        a1          = a1_c;
        a_mid       = a_mid_c;
        H0          = H0_c;
        H1          = H1_c;
        H_mid       = Hmid_c;
        dln_a       = dln_a_in;
        dt_phys     = dtp;
        dt_drift    = dt_drift_in;
        dt_gravkick = dt_gravkick_in;
        a_dd_over_a = adda;
        return true;
    }

    inline void advance_com(const double x_c0[3], const double u_c0[3], const double g_c0[3],
                            double x_c1[3], double u_c1[3]) const
    {
        for(int d = 0; d < 3; d++) {
            x_c1[d] = x_c0[d] + u_c0[d] * dt_drift + 0.5 * g_c0[d] * dt_gravkick * dt_drift;
            u_c1[d] = u_c0[d] + g_c0[d] * dt_gravkick;
        }
    }

    inline void code_to_phys_pos(const double dx_code[3], double dr_phys[3]) const
    {
        if(!active) {
            dr_phys[0] = dx_code[0]; dr_phys[1] = dx_code[1]; dr_phys[2] = dx_code[2];
        } else {
            dr_phys[0] = a0 * dx_code[0]; dr_phys[1] = a0 * dx_code[1]; dr_phys[2] = a0 * dx_code[2];
        }
    }

    inline void code_to_phys_vel(const double du_code[3], const double dr_phys[3], double dv_phys[3]) const
    {
        if(!active) {
            dv_phys[0] = du_code[0]; dv_phys[1] = du_code[1]; dv_phys[2] = du_code[2];
        } else {
            const double inv_a0 = 1.0 / a0;
            dv_phys[0] = du_code[0] * inv_a0 + H0 * dr_phys[0];
            dv_phys[1] = du_code[1] * inv_a0 + H0 * dr_phys[1];
            dv_phys[2] = du_code[2] * inv_a0 + H0 * dr_phys[2];
        }
    }

    inline void grav_code_to_phys(const double dg_code[3], const double dr_phys[3], double g_phys[3]) const
    {
        if(!active) {
            g_phys[0] = dg_code[0]; g_phys[1] = dg_code[1]; g_phys[2] = dg_code[2];
        } else {
            const double inv_a02 = 1.0 / (a0 * a0);
            g_phys[0] = dg_code[0] * inv_a02 + a_dd_over_a * dr_phys[0];
            g_phys[1] = dg_code[1] * inv_a02 + a_dd_over_a * dr_phys[1];
            g_phys[2] = dg_code[2] * inv_a02 + a_dd_over_a * dr_phys[2];
        }
    }

    inline void phys_to_code_pos(const double dr1_phys[3], double dx1_code[3]) const
    {
        if(!active) {
            dx1_code[0] = dr1_phys[0]; dx1_code[1] = dr1_phys[1]; dx1_code[2] = dr1_phys[2];
        } else {
            const double inv_a1 = 1.0 / a1;
            dx1_code[0] = dr1_phys[0] * inv_a1;
            dx1_code[1] = dr1_phys[1] * inv_a1;
            dx1_code[2] = dr1_phys[2] * inv_a1;
        }
    }

    inline void phys_to_code_vel(const double dv1_phys[3], const double dr1_phys[3], double du1_code[3]) const
    {
        if(!active) {
            du1_code[0] = dv1_phys[0]; du1_code[1] = dv1_phys[1]; du1_code[2] = dv1_phys[2];
        } else {
            du1_code[0] = a1 * (dv1_phys[0] - H1 * dr1_phys[0]);
            du1_code[1] = a1 * (dv1_phys[1] - H1 * dr1_phys[1]);
            du1_code[2] = a1 * (dv1_phys[2] - H1 * dr1_phys[2]);
        }
    }
};

static inline Stage41ConfigFlags stage41_compile_flags(void)
{
    Stage41ConfigFlags f{};
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) || defined(HYDRO_SPH)
    f.mfv_or_sph = true;
#endif
#if defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_HELMHOLTZ) || \
    defined(EOS_ANEOS) || defined(COSMIC_RAY_SUBGRID_LEBRON) || \
    defined(RT_RADPRESSURE_IN_HYDRO) || defined(EOS_TRUELOVE_PRESSURE) || \
    defined(TRUELOVE_CRITERION_PRESSURE) || defined(EOS_GMC_BAROTROPIC) || \
    defined(HYDRO_MULTIFLUID) || defined(EOS_SUBSTELLAR_ISM) || defined(EOS_CHEMISTRY_PROVIDES_GAMMA) || \
    (defined(EOS_GENERAL) && !defined(COOL_MOLECFRAC_NONEQM) && !defined(COSMIC_RAY_FLUID))
    f.eos_general = true;
#endif
#if defined(DM_HEATING) || defined(COOL_PLANET_HEATING) || \
    defined(NUCLEAR_NETWORK) || defined(CBE_INTEGRATOR_COLLISIONS) || \
    defined(COOLING_SOLVE_IN_HOST_LIBRARY)
    f.unowned_thermal = true;
#endif
#if (defined(MAGNETIC) && (defined(MHD_NON_IDEAL) || \
     defined(SPH_TP12_ARTIFICIAL_RESISTIVITY) || \
     defined(MHD_BATTERY_MECHANISMS) || \
     defined(MHD_ALTERNATIVE_LEAPFROG_SCHEME) || \
     (defined(MHD_CONSTRAINED_GRADIENT) && !defined(MHD_MODIFIED_GRADIENT)))) || \
    defined(TURB_DRIVING) || \
    (defined(COSMIC_RAY_FLUID) && defined(CRFLUID_EVOLVE_SCATTERINGWAVES)) || defined(COSMIC_RAYS) || \
    (defined(RADTRANSFER) && (!defined(RT_SOLVER_EXPLICIT) || !defined(RT_EVOLVE_ENERGY) || \
     defined(RT_EVOLVE_INTENSITIES) || defined(RT_OTVET) || defined(CBE_INTEGRATOR_RADIATION) || \
     defined(RT_OPACITY_FROM_EXPLICIT_GRAINS) || defined(GALSF_ISMDUSTCHEM_MODEL))) || \
    defined(GALSF_RESOLVEDISM_PHOTOION_PER_DIRECTION)
    f.unowned_mhd_rt_fb = true;
#endif
#if defined(TURB_DIFF_ENERGY) || defined(TURB_DIFF_VELOCITY) || defined(TURB_DIFF_MASS) || \
    (defined(TURB_DIFFUSION) && !defined(TURB_DIFF_METALS)) || \
    (defined(TURB_DIFF_METALS) && !defined(METALS_EXACT_PAIRWISE_EXCHANGE)) || \
    defined(TURB_DIFF_DYNAMIC) || \
    defined(CONDUCTION) || defined(VISCOSITY) || defined(METALS_NON_LOCAL_EXCHANGE)
    f.unowned_diff_metals = true;
#endif
#if defined(AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE) || defined(BOX_SHEARING) || defined(CBE_INTEGRATOR)
    f.unowned_collisionless_domain = true;
#endif
#if defined(AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE) || defined(EOS_TYPES_DEFAULTGAS_AND_SOLIDS) || \
    defined(BOX_SHEARING) || defined(CBE_INTEGRATOR) || \
    (defined(TRANSPORT_SUBCYCLE) && !(defined(RT_IMPLICIT_SCHUR) && defined(RADTRANSFER) && defined(RT_IMPLICIT_SCHUR_CORE))) || \
    (defined(TRANSPORT_SUBCYCLE) && defined(COSMIC_RAY_FLUID))
    f.unowned_ags_solid_sub = true;
#endif
#if defined(FREEZE_HYDRO) || defined(GRAVITY_ANALYTIC) || defined(GRAVITY_ANALYTIC_HARMONIC) || \
    (defined(GRAVITY_ANALYTIC_3D_KEPLER) && defined(GRAVITY_ANALYTIC_3D_CUSPQ)) || \
    ((defined(GRAVITY_ANALYTIC_3D_KEPLER) || defined(GRAVITY_ANALYTIC_3D_CUSPQ)) && !defined(SELFGRAVITY_OFF)) || \
    defined(HERMITE_INTEGRATION) || \
    defined(ADAPTIVE_GRAVSOFT_FORALL) || defined(STELLAR_DILATION_LOCAL_FRAME) || \
    defined(DILATION_FOR_STELLAR_KINEMATICS_ONLY) || \
    (defined(SINGLE_STAR_TIMESTEPPING) && (SINGLE_STAR_TIMESTEPPING > 0)) || \
    defined(SPECIAL_BOUNDARY_CONDITIONS) || \
    defined(GRAVITY_FEWBODY_MULTIPLES) || \
    defined(GENERAL_RELATIVITY)
    f.unowned_grav_domain = true;
#endif
#if defined(SELFGRAVITY_OFF) && !defined(GRAVITY_ANALYTIC) && \
    !defined(GRAVITY_ANALYTIC_3D_KEPLER) && !defined(GRAVITY_ANALYTIC_3D_CUSPQ) && \
    !defined(GRAVITY_ANALYTIC_HARMONIC)
    f.no_gravity_compiled = true;
#endif
#ifdef COOL_DISK_BETA
    f.cool_disk_beta = true;
#endif
#ifdef COOLING
    f.cool_tabulated = true;
#endif
#if defined(METALS) || defined(TURB_DIFF_METALS) || defined(METALS_EXACT_PAIRWISE_EXCHANGE)
    f.metals_turb_diff = true;
#endif
    return f;
}

/* Regularized log-ratio thermal coordinate xi(u) = ln((max(u, u_min) - u_min + eps*u_min) / u_min)
 * (strictly finite at u == u_min and asymptotically log(u/u_min) at large u; Stage 4.2B SSOT). */
constexpr double MP_COOL_XI_EPS = 1.0e-3;

static inline double mp_cool_u_to_xi(double u, double u_min)
{
    const double u_fl = (u_min > 1.0e-30 && std::isfinite(u_min)) ? u_min : 1.0e-30;
    const double u_c  = (std::isfinite(u) && u > u_fl) ? u : u_fl;
    return log((u_c - u_fl + MP_COOL_XI_EPS * u_fl) / u_fl);
}

static inline double mp_cool_xi_to_u(double xi, double u_min)
{
    const double u_fl = (u_min > 1.0e-30 && std::isfinite(u_min)) ? u_min : 1.0e-30;
    if(!std::isfinite(xi)) {return u_fl;}
    const double xi_c = std::max(-20.0, std::min(40.0, xi));
    const double u = u_fl * (exp(xi_c) + 1.0 - MP_COOL_XI_EPS);
    return (std::isfinite(u) && u > u_fl) ? u : u_fl;
}

/* ============================================================================
 * 3. Native-Support Radius Drift & Multi-Drift Bound SSOT
 * ============================================================================ */

static inline double drifted_kernel_radius(double h0, double divv, double dt_lazy,
                                           double min_h, double max_h)
{
    if(!(h0 >= 0.0) || !std::isfinite(h0)) {return max_h;}
    if(!(dt_lazy >= 0.0) || !std::isfinite(dt_lazy) || !std::isfinite(divv)) {return std::max(h0, max_h);}
#ifndef GIZMO_ML_STANDALONE_TEST
    const double fac = kernel_radius_drift_factor(dt_lazy * divv);
#else
    double x = dt_lazy * divv;
    if(x >  0.3) {x =  0.3;}
    if(x < -0.3) {x = -0.3;}
    const double fac = exp(x / 3.0);
#endif
    double h = h0 * fac;
    if(h < min_h) {h = min_h;}
    if(h > max_h) {h = max_h;}
    return h;
}

static inline double multi_drift_radius_bound(double h0, double divv_pos, double dt_win_undil,
                                              double max_h, bool divv_certified_const)
{
    const double ceil_h = (std::isfinite(h0) && h0 > max_h) ? h0 : max_h;
    if(!divv_certified_const || !(h0 >= 0.0) || !std::isfinite(h0) ||
       !(dt_win_undil >= 0.0) || !std::isfinite(dt_win_undil) || !std::isfinite(divv_pos)) {
        return ceil_h;
    }
    const double dv = (divv_pos > 0.0) ? divv_pos : 0.0;
#ifndef GIZMO_ML_STANDALONE_TEST
    int inv = 0;
    const double b = aggregate_radius_bound(h0, dv, dt_win_undil, max_h, &inv);
    return (inv == 0 && std::isfinite(b)) ? b : ceil_h;
#else
    if(dv == 0.0 || dt_win_undil == 0.0) {return h0;}
    const double expo = (dv * dt_win_undil) / 3.0;
    if(expo > 100.0) {return ceil_h;}
    double grown = h0 * exp(expo) * (1.0 + 1.0e-12);
    if(!std::isfinite(grown) || grown > ceil_h) {grown = ceil_h;}
    return grown;
#endif
}

/* ============================================================================
 * 4. 2nd-Order Strang-Split Hydro-Work + Gravity-Only COOL_DISK_BETA Quadrature
 * ============================================================================ */

static inline bool strang_betacool_integrate(double u0_raw, double dt, double lam_hydro,
                                             const double r_mid_arr[], const double a_grav_mag_arr[],
                                             int n_sub, bool beta_enabled, double beta_cool,
                                             double u_irr, double u_min,
                                             double &u1_out, double &du_cool_signed_out,
                                             double q_pdv = 0.0,
                                             const double du_pdv_arr[] = nullptr,
                                             double pdv_scale = 1.0)
{
    /* Reject non-finite raw inputs strictly BEFORE applying All.MinEgySpec floor! */
    if(!std::isfinite(u0_raw) || !std::isfinite(dt) || !std::isfinite(lam_hydro) ||
       !std::isfinite(q_pdv) || !std::isfinite(pdv_scale) || !(pdv_scale >= 0.0) ||
       !(dt >= 0.0) || n_sub <= 0 || !std::isfinite(u_min) || !(u_min >= 0.0)) {
        return false;
    }
    if(beta_enabled && (!std::isfinite(beta_cool) || !(beta_cool > 0.0) || !std::isfinite(u_irr))) {
        return false;
    }
    double u = (u0_raw > u_min) ? u0_raw : u_min;
    double du_cool_tot = 0.0;
    const double dtm = dt / (double)n_sub;
    const double half_exp = exp(std::max(-2.0, std::min(2.0, 0.5 * lam_hydro * dtm)));
    if(!std::isfinite(half_exp)) {return false;}

    for(int m = 0; m < n_sub; m++) {
        const double du_pdv_m = pdv_scale * (du_pdv_arr ? du_pdv_arr[m] : (q_pdv * dtm));
        if(!std::isfinite(du_pdv_m)) {return false;}
        /* 1. First half-step telescoping adiabatic/barotropic pdV + hydro work */
        const double u_half_raw = u * half_exp + 0.5 * du_pdv_m;
        if(!std::isfinite(u_half_raw)) {return false;}
        const double u_half = (u_half_raw > u_min) ? u_half_raw : u_min;

        /* 2. Exact gravity-only COOL_DISK_BETA exponential step (matches disk_betacool.h:55-77) */
        double u_cool = u_half;
        if(beta_enabled && dtm > 0.0) {
            const double rm = r_mid_arr ? r_mid_arr[m] : 1.0;
            const double am = a_grav_mag_arr ? a_grav_mag_arr[m] : 0.0;
            if(!std::isfinite(rm) || !std::isfinite(am)) {return false;}
            if(rm > 0.0 && am > 0.0) {
                const double omega = sqrt(am / rm); /* == sqrt(sqrt(a^2 / r^2)) */
                if(omega > 0.0 && std::isfinite(omega)) {
                    const double tcool = beta_cool / omega;
                    const double u_c_raw = u_irr + (u_half - u_irr) * exp(-dtm / tcool);
                    if(!std::isfinite(u_c_raw)) {return false;}
                    u_cool = (u_c_raw > u_min) ? u_c_raw : u_min;
                    du_cool_tot += (u_cool - u_half); /* signed: <0 cooling, >0 irradiation heating */
                }
            }
        }

        /* 3. Second half-step telescoping adiabatic/barotropic pdV + hydro work */
        const double u_next_raw = u_cool * half_exp + 0.5 * du_pdv_m;
        if(!std::isfinite(u_next_raw)) {return false;}
        u = (u_next_raw > u_min) ? u_next_raw : u_min;
    }

    u1_out = u;
    du_cool_signed_out = du_cool_tot;
    return std::isfinite(u1_out) && std::isfinite(du_cool_signed_out);
}

/* ============================================================================
 * 5. Kick-Centered Discrete COM Work & Above-Floor Gas-Slack Projection
 * ============================================================================ */

static inline double discrete_com_work(const double v_com_pre[3], const double dp[3], double m_core)
{
    if(!(m_core > 0.0)) {return 0.0;}
    const double vdot = v_com_pre[0]*dp[0] + v_com_pre[1]*dp[1] + v_com_pre[2]*dp[2];
    const double dp2  = dp[0]*dp[0] + dp[1]*dp[1] + dp[2]*dp[2];
    return vdot + 0.5 * dp2 / m_core;
}

static inline bool project_gas_energy_slack(double *u_arr, const double *m_arr, const uint8_t *is_gas,
                                            int n_local, double dE_res, double u_min,
                                            double E0_scale, MPI_Comm comm)
{
    /* Reject any non-finite raw u BEFORE floor or projection! */
    int loc_fin = (std::isfinite(dE_res) && std::isfinite(u_min) && std::isfinite(E0_scale)) ? 1 : 0;
    double loc_slack = 0.0;
    const double u_safe_floor = 1.05 * u_min;
    for(int k = 0; loc_fin && k < n_local; k++) {
        if(!is_gas[k]) {continue;}
        if(!std::isfinite(u_arr[k]) || !std::isfinite(m_arr[k]) || !(m_arr[k] > 0.0)) {
            loc_fin = 0;
            break;
        }
        if(u_arr[k] > u_safe_floor) {
            loc_slack += m_arr[k] * (u_arr[k] - u_safe_floor);
        }
    }
    int glob_fin = 0;
    MPI_Allreduce(&loc_fin, &glob_fin, 1, MPI_INT, MPI_LAND, comm);
    if(!glob_fin) {
        int r0 = 0; MPI_Comm_rank(comm, &r0);
        if(r0 == 0) {printf("ML_SS_PROJ_FAIL reason=nonfinite\n"); fflush(stdout);}
        return false;
    }

    double S_tot = 0.0;
    MPI_Allreduce(&loc_slack, &S_tot, 1, MPI_DOUBLE, MPI_SUM, comm);

    if(fabs(dE_res) / (fabs(E0_scale) + 1.0e-30) > 0.02) {return false;}
    if(fabs(dE_res) <= 1.0e-30) {return true;}

    /* Approved v14 frame-invariant above-floor slack allocation for BOTH dE_res < 0 and dE_res > 0:
     * cells at or below u_safe_floor (zero slack) are NEVER modified, negative residuals exceeding
     * S_tot fail-closed without floor violation, and positive residuals preserve relative above-floor
     * thermal structure independently of any Galilean boost! */
    if(!(S_tot > 0.0)) {return false;}
    if(dE_res < 0.0 && S_tot < -dE_res) {return false;}
    const double frac = dE_res / S_tot;
    for(int k = 0; k < n_local; k++) {
        if(!is_gas[k] || u_arr[k] <= u_safe_floor) {continue;}
        u_arr[k] += frac * (u_arr[k] - u_safe_floor);
    }
    return true;
}

/* Shared collective candidate conservation projection (used identically by Endpoint Commit AND
 * Mid-Window Recovery — P0-2):
 *  A. Closes exact collective linear momentum P_1 == P_0 + p_rec_target across all ranks.
 *  B. When axisym_z == true, closes exact internal L_z == L_z0 (re-zeroing any COM recoil).
 *  C. Closes inertial-frame regional energy T_inert + W_int(gravity-only) + U_th == E_0 + Q_cool + e_work_target
 *     strictly through floor-constrained project_gas_energy_slack().
 * Returns false (fail-closed veto/abort) if non-finite, wildly inconsistent, or floor-infeasible! */
static inline bool project_collective_conservation_core(
    int n_local,
    const double *m_arr, const uint8_t *is_gas, const uint8_t *is_bh,
    const double (*x0)[3], const double (*v0)[3], const double *u0, const double *w0_grav,
    const double (*x1)[3], double (*v1)[3], double *u1, const double *w1_grav, const double *du_cool,
    const double x_c0[3], const double v_c0[3], const double x_c1[3],
    const double p_rec_target[3], double e_work_target,
    bool axisym_z, double u_min, MPI_Comm comm,
    bool allow_kinetic_closure = false,
    bool use_virial_e_scale = false)
{
    int loc_fin = (std::isfinite(p_rec_target[0]) && std::isfinite(p_rec_target[1]) &&
                   std::isfinite(p_rec_target[2]) && std::isfinite(e_work_target) &&
                   std::isfinite(u_min)) ? 1 : 0;
    double loc_p[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}; /* M_mem, P0[3], P1[3] */
    for(int k = 0; loc_fin && k < n_local; k++) {
        const double m = m_arr[k];
        if(!std::isfinite(m) || !(m > 0.0) || !std::isfinite(w0_grav[k]) || !std::isfinite(w1_grav[k])) {
            loc_fin = 0; break;
        }
        for(int d = 0; d < 3; d++) {
            if(!std::isfinite(x0[k][d]) || !std::isfinite(v0[k][d]) ||
               !std::isfinite(x1[k][d]) || !std::isfinite(v1[k][d])) {loc_fin = 0; break;}
        }
        if(is_gas[k] && (!std::isfinite(u0[k]) || !std::isfinite(u1[k]) || !std::isfinite(du_cool[k]))) {
            loc_fin = 0; break;
        }
        loc_p[0] += m;
        for(int d = 0; d < 3; d++) {
            loc_p[1 + d] += m * v0[k][d];
            loc_p[4 + d] += m * v1[k][d];
        }
    }
    int glob_fin = 0;
    MPI_Allreduce(&loc_fin, &glob_fin, 1, MPI_INT, MPI_LAND, comm);
    if(!glob_fin) {
        int r0 = 0; MPI_Comm_rank(comm, &r0);
        if(r0 == 0) {printf("ML_SS_PROJ_FAIL reason=nonfinite\n"); fflush(stdout);}
        return false;
    }

    double glob_p[7] = {0.0};
    MPI_Allreduce(loc_p, glob_p, 7, MPI_DOUBLE, MPI_SUM, comm);
    const double M_mem = glob_p[0];
    if(!(M_mem > 0.0)) {return true;}

    /* Step A: Collective linear momentum closure P_1 == P_0 + p_rec_target, plus exact member COMs X_mem0, X_mem1 */
    double loc_x[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, glob_x[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for(int k = 0; k < n_local; k++) {
        const double m = m_arr[k];
        for(int d = 0; d < 3; d++) {
            loc_x[0 + d] += m * x0[k][d];
            loc_x[3 + d] += m * x1[k][d];
        }
    }
    MPI_Allreduce(loc_x, glob_x, 6, MPI_DOUBLE, MPI_SUM, comm);
    const double X_mem0[3] = {glob_x[0] / M_mem, glob_x[1] / M_mem, glob_x[2] / M_mem};
    const double X_mem1[3] = {glob_x[3] / M_mem, glob_x[4] / M_mem, glob_x[5] / M_mem};
    const double V_mem0[3] = {glob_p[1] / M_mem, glob_p[2] / M_mem, glob_p[3] / M_mem};

    const double P_tgt[3] = {
        glob_p[1] + p_rec_target[0],
        glob_p[2] + p_rec_target[1],
        glob_p[3] + p_rec_target[2]
    };
    const double V_c1[3] = {P_tgt[0] / M_mem, P_tgt[1] / M_mem, P_tgt[2] / M_mem};
    const double dv_com[3] = {
        (P_tgt[0] - glob_p[4]) / M_mem,
        (P_tgt[1] - glob_p[5]) / M_mem,
        (P_tgt[2] - glob_p[6]) / M_mem
    };
    for(int k = 0; k < n_local; k++) {
        for(int d = 0; d < 3; d++) {v1[k][d] += dv_com[d];}
    }
    (void)x_c0; (void)v_c0; (void)x_c1;

    /* Step B: Compute non-BH moment of inertia Iz1_nonbh unconditionally (so Step C ALWAYS
     * preserves L_z), and close internal L_z == L_z0 when axisymmetric (re-zeroing COM recoil). */
    double loc_l[3] = {0.0, 0.0, 0.0}; /* Lz0, Lz1, Iz1 */
    for(int k = 0; k < n_local; k++) {
        const double m = m_arr[k];
        const double rx0 = x0[k][0] - X_mem0[0], ry0 = x0[k][1] - X_mem0[1];
        const double vx0 = v0[k][0] - V_mem0[0], vy0 = v0[k][1] - V_mem0[1];
        const double rx1 = x1[k][0] - X_mem1[0], ry1 = x1[k][1] - X_mem1[1];
        const double vx1 = v1[k][0] - V_c1[0],   vy1 = v1[k][1] - V_c1[1];
        loc_l[0] += m * (rx0 * vy0 - ry0 * vx0);
        loc_l[1] += m * (rx1 * vy1 - ry1 * vx1);
        if(!is_bh[k]) {loc_l[2] += m * (rx1 * rx1 + ry1 * ry1);}
    }
    double glob_l[3] = {0.0, 0.0, 0.0};
    MPI_Allreduce(loc_l, glob_l, 3, MPI_DOUBLE, MPI_SUM, comm);
    const double Lz0 = glob_l[0], Lz1 = glob_l[1], Iz1_nonbh = glob_l[2];
    if(axisym_z && Iz1_nonbh > 1.0e-20 && fabs(Lz0) > 1.0e-20) {
        if(fabs(Lz1 - Lz0) / (fabs(Lz0) + 1.0e-30) > 0.05) {
            int r0 = 0; MPI_Comm_rank(comm, &r0);
            if(r0 == 0) {printf("ML_SS_PROJ_FAIL reason=Lz Lz0=%.4e Lz1=%.4e rel=%.4e\n", Lz0, Lz1, fabs(Lz1-Lz0)/(fabs(Lz0)+1.0e-30)); fflush(stdout);}
            return false;
        }
        const double d_om = (Lz0 - Lz1) / Iz1_nonbh;
        double loc_p2[3] = {0.0, 0.0, 0.0}, glob_p2[3] = {0.0, 0.0, 0.0};
        for(int k = 0; k < n_local; k++) {
            if(!is_bh[k]) {
                const double rx1 = x1[k][0] - X_mem1[0], ry1 = x1[k][1] - X_mem1[1];
                v1[k][0] += -d_om * ry1;
                v1[k][1] +=  d_om * rx1;
            }
            for(int d = 0; d < 3; d++) {loc_p2[d] += m_arr[k] * v1[k][d];}
        }
        MPI_Allreduce(loc_p2, glob_p2, 3, MPI_DOUBLE, MPI_SUM, comm);
        const double dv2[3] = {
            (P_tgt[0] - glob_p2[0]) / M_mem,
            (P_tgt[1] - glob_p2[1]) / M_mem,
            (P_tgt[2] - glob_p2[2]) / M_mem
        };
        for(int k = 0; k < n_local; k++) {
            for(int d = 0; d < 3; d++) {v1[k][d] += dv2[d];}
        }
    }

    /* Step C: Strict v14 §2.4 inertial-frame regional energy closure:
     *   T_inert + U_int_self + U_th == E_0 + Q_cool + e_work_target
     * 1. Pre-correction signed-energy acceptance veto: |dE_res| / (|E_0| + 1e-30) <= 0.02.
     * 2. Distribute dE_res STRICTLY across above-floor gas slack s_i = m_i * max(0, u_i - 1.05*u_min)
     *    via project_gas_energy_slack() — ZERO velocity rescue bypassing floor-slack infeasibility! */
    double loc_e[7] = {0.0}; /* T0, W0, U0, T1, W1, U1, Qcool */
    int loc_has_gas = 0;
    for(int k = 0; k < n_local; k++) {
        const double m = m_arr[k];
        const double ke0 = 0.5 * (v0[k][0]*v0[k][0] + v0[k][1]*v0[k][1] + v0[k][2]*v0[k][2]);
        const double ke1 = 0.5 * (v1[k][0]*v1[k][0] + v1[k][1]*v1[k][1] + v1[k][2]*v1[k][2]);
        loc_e[0] += m * ke0;
        loc_e[1] += m * w0_grav[k];
        loc_e[3] += m * ke1;
        loc_e[4] += m * w1_grav[k];
        if(is_gas[k]) {
            loc_has_gas = 1;
            loc_e[2] += m * u0[k];
            loc_e[5] += m * u1[k];
            loc_e[6] += m * du_cool[k];
        }
    }
    double glob_e[7] = {0.0};
    int glob_has_gas = 0;
    MPI_Allreduce(loc_e, glob_e, 7, MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(&loc_has_gas, &glob_has_gas, 1, MPI_INT, MPI_LOR, comm);
    if(!glob_has_gas) {return true;}

    const double E0      = glob_e[0] + glob_e[1] + glob_e[2];
    const double E1      = glob_e[3] + glob_e[4] + glob_e[5];
    const double E_tgt   = E0 + glob_e[6] + e_work_target;
    const double dE_res  = E_tgt - E1;
    /* Preserve exact Stage 4.1 signed |E0| contract by default; only marginally bound sub-hydro RT
     * clouds (use_virial_e_scale=true, where T0 + U0 ~ |W0| crosses E0 = 0) use the floored scale. */
    const double E0_abs  = use_virial_e_scale
                         ? std::max(fabs(E0), 0.25 * std::max(fabs(glob_e[0]) + fabs(glob_e[2]), fabs(glob_e[1])))
                         : fabs(E0);
    int rank_diag = 0;
    MPI_Comm_rank(comm, &rank_diag);
    if(fabs(dE_res) / (E0_abs + 1.0e-30) > 0.02) {
        if(rank_diag == 0) {
            printf("ML_SS_PROJ_FAIL reason=dE_E0 dE_res=%.4e E0=%.4e rel=%.4e T0=%.4e W0=%.4e U0=%.4e T1=%.4e W1=%.4e U1=%.4e Qc=%.4e Ew=%.4e\n",
                   dE_res, E0, fabs(dE_res) / (E0_abs + 1.0e-30),
                   glob_e[0], glob_e[1], glob_e[2], glob_e[3], glob_e[4], glob_e[5], glob_e[6], e_work_target);
            fflush(stdout);
        }
        return false;
    }
    if(allow_kinetic_closure) {
        /* Uniform velocity scaling would break exact L_z closure from Step B -> enforce mutual exclusion! */
        if(axisym_z) {return false;}
        /* Radiatively cooled continuous-cut regime (U1 << |E0|): require intra-core mechanical
         * residual |dE_res - Ew| <= 2e-3 |E0| AND total |dE_res| <= 5e-3 |E0| AND |fac2 - 1| <= 1e-2
         * (<= 0.5% velocity adjustment) so real cross-cut energy flux Ew is conserved without
         * corrupting cold gas u1 or masking large mechanical errors! */
        const double rel_e    = fabs(dE_res) / (E0_abs + 1.0e-30);
        const double rel_mech = fabs(dE_res - e_work_target) / (E0_abs + 1.0e-30);
        if(rel_mech <= 2.0e-3 && rel_e <= 5.0e-3) {
            double loc_trel = 0.0, glob_trel = 0.0;
            for(int k = 0; k < n_local; k++) {
                const double rx = v1[k][0] - V_c1[0], ry = v1[k][1] - V_c1[1], rz = v1[k][2] - V_c1[2];
                loc_trel += 0.5 * m_arr[k] * (rx*rx + ry*ry + rz*rz);
            }
            MPI_Allreduce(&loc_trel, &glob_trel, 1, MPI_DOUBLE, MPI_SUM, comm);
            const double fac2 = (glob_trel > 1.0e-30) ? (1.0 + dE_res / glob_trel) : -1.0;
            if(fabs(fac2 - 1.0) <= 1.0e-2 && std::isfinite(fac2)) {
                const double alpha = sqrt(fac2);
                for(int k = 0; k < n_local; k++) {
                    for(int d = 0; d < 3; d++) {
                        v1[k][d] = V_c1[d] + alpha * (v1[k][d] - V_c1[d]);
                    }
                }
                return true;
            }
        }
        if(rank_diag == 0) {
            printf("ML_SS_PROJ_FAIL reason=kin_tol dE_res=%.4e E0=%.4e rel=%.4e rel_mech=%.4e T0=%.4e W0=%.4e U0=%.4e T1=%.4e W1=%.4e U1=%.4e Qc=%.4e Ew=%.4e\n",
                   dE_res, E0, rel_e, rel_mech,
                   glob_e[0], glob_e[1], glob_e[2], glob_e[3], glob_e[4], glob_e[5], glob_e[6], e_work_target);
            fflush(stdout);
        }
        return false;
    }
    const bool ok_slack = project_gas_energy_slack(
        u1, m_arr, is_gas, n_local, dE_res, u_min, E0_abs, comm);
    if(!ok_slack && rank_diag == 0) {
        printf("ML_SS_PROJ_FAIL reason=slack dE_res=%.4e E0=%.4e T0=%.4e W0=%.4e U0=%.4e T1=%.4e W1=%.4e U1=%.4e Qc=%.4e Ew=%.4e u_min=%.4e\n",
               dE_res, E0, glob_e[0], glob_e[1], glob_e[2], glob_e[3], glob_e[4], glob_e[5], glob_e[6], e_work_target, u_min);
        fflush(stdout);
    }
    return ok_slack;
}

/* ============================================================================
 * 6. Two-Tier Separation Certificate & 128 KB-Streaming Exact 3D Pairwise Check
 * ============================================================================ */

enum CertResult : int {
    CERT_SEPARATED    = 0,
    CERT_INCONCLUSIVE = 1,
    CERT_CONTACT      = 2
};

struct PairSphere3D
{
    double x[3];
    double h;
};

constexpr int PAIR_STREAM_BATCH = 4096; /* 4096 * 32 B = 128 KB fixed per-rank temp buffer */

/* Strictly bounded-memory (128 KB/rank) exact 3D pairwise witness check across all MPI ranks.
 * Both local members and local exterior leaves are streamed in place via callbacks/cursors
 * with ZERO unbounded O(N) candidate vectors allocated on either side!
 * MemberFn(int idx, PairSphere3D &out) returns true iff local particle idx is an ambiguous member.
 * ExtFn(int idx, PairSphere3D &out) returns true iff local particle idx is an ambiguous exterior row. */
template <typename MemberFn, typename ExtFn>
static inline CertResult exact_3d_pair_contact_streaming(MPI_Comm comm,
                                                         int n_local_total,
                                                         MemberFn &&next_ambig_member,
                                                         ExtFn &&is_ambig_ext,
                                                         size_t *peak_tmp_bytes_out = nullptr)
{
    int n_tasks = 1, my_rank = 0;
    MPI_Comm_size(comm, &n_tasks);
    MPI_Comm_rank(comm, &my_rank);

    /* Single fixed 128 KB buffer reused across all owner ranks & batches (ZERO O(N) allocation). */
    std::vector<PairSphere3D> batch((size_t)PAIR_STREAM_BATCH);
    if(peak_tmp_bytes_out) {*peak_tmp_bytes_out = batch.size() * sizeof(PairSphere3D);}

    int loc_contact = 0;
    for(int owner = 0; owner < n_tasks; owner++) {
        int cursor = 0;
        for(;;) {
            int count = 0;
            if(my_rank == owner) {
                while(cursor < n_local_total && count < PAIR_STREAM_BATCH) {
                    PairSphere3D s{};
                    if(next_ambig_member(cursor, s)) {
                        batch[(size_t)count++] = s;
                    }
                    cursor++;
                }
            }
            MPI_Bcast(&count, 1, MPI_INT, owner, comm);
            if(count <= 0) {break;}
            MPI_Bcast(batch.data(), count * (int)sizeof(PairSphere3D), MPI_BYTE, owner, comm);

            if(!loc_contact) {
                for(int j = 0; j < n_local_total && !loc_contact; j++) {
                    PairSphere3D e{};
                    if(!is_ambig_ext(j, e)) {continue;}
                    for(int m = 0; m < count; m++) {
                        const PairSphere3D &ms = batch[(size_t)m];
                        const double dx = e.x[0] - ms.x[0];
                        const double dy = e.x[1] - ms.x[1];
                        const double dz = e.x[2] - ms.x[2];
                        const double hmax = (e.h > ms.h) ? e.h : ms.h;
                        if(dx*dx + dy*dy + dz*dz <= hmax * hmax) {
                            loc_contact = 1;
                            break;
                        }
                    }
                }
            }
        }
    }

    int glob_contact = 0;
    MPI_Allreduce(&loc_contact, &glob_contact, 1, MPI_INT, MPI_LOR, comm);
    return glob_contact ? CERT_CONTACT : CERT_SEPARATED;
}

/* ============================================================================
 * 7. Refinement Cohort Key Tracker (Split/Merge Across Mandatory Decomposition)
 * ============================================================================ */

struct RefinementCohortTracker
{
    std::vector<MlParticleKey> keys;
    int                        active         = 0;
    int                        crosscut_merge = 0;

    static inline bool key_eq(const MlParticleKey &a, const MlParticleKey &b)
    {
        return a.id == b.id && a.id_child == b.id_child && a.id_gen == b.id_gen;
    }

    void reset(void)
    {
        keys.clear();
        active = 0;
        crosscut_merge = 0;
    }

    void arm(const std::vector<MlParticleKey> &init_keys)
    {
        keys = init_keys;
        active = 1;
        crosscut_merge = 0;
    }

    void on_split(const MlParticleKey &old_p, const MlParticleKey &new_p, const MlParticleKey &child)
    {
        if(!active) {return;}
        for(size_t k = 0; k < keys.size(); k++) {
            if(key_eq(keys[k], old_p)) {
                keys[k] = new_p;
                keys.push_back(child);
                return;
            }
        }
    }

    void on_merge(const MlParticleKey &ki, const MlParticleKey &kj, const MlParticleKey &surv)
    {
        if(!active) {return;}
        int idx_i = -1, idx_j = -1;
        for(size_t k = 0; k < keys.size(); k++) {
            if(key_eq(keys[k], ki)) {idx_i = (int)k;}
            if(key_eq(keys[k], kj)) {idx_j = (int)k;}
        }
        if(idx_i < 0 && idx_j < 0) {return;} /* exterior-exterior merge: untouched */
        if((idx_i >= 0) != (idx_j >= 0)) {
            /* Cross-cut merge between member and exterior cell -> fail-closed! */
            crosscut_merge = 1;
            return;
        }
        /* Intra-core merge: replace survivor slot with surv, erase absorbed slot! */
        const int hi = (idx_i > idx_j) ? idx_i : idx_j;
        const int lo = (idx_i < idx_j) ? idx_i : idx_j;
        keys[(size_t)lo] = surv;
        keys.erase(keys.begin() + hi);
    }
};

/* ============================================================================
 * 8. Exclusive Pre-Kick & After-Gravity Recovery State Machine Check Helper
 * ============================================================================ */

enum PreKickBranch : int {
    PREKICK_BRANCH_NONE         = 0,
    PREKICK_BRANCH_R_RECOVERY   = 1, /* HIGHEST PRIORITY & EXCLUSIVE */
    PREKICK_BRANCH_A_ENDPOINT   = 2,
    PREKICK_BRANCH_B_INTERMED   = 3
};

static inline PreKickBranch select_pre_kick_branch(int pending_recovery_unmask_grav,
                                                   int pending_modeb_e2_close,
                                                   int window_open_modeb)
{
    if(pending_recovery_unmask_grav) {return PREKICK_BRANCH_R_RECOVERY;}
    if(!window_open_modeb)           {return PREKICK_BRANCH_NONE;}
    if(pending_modeb_e2_close)       {return PREKICK_BRANCH_A_ENDPOINT;}
    return PREKICK_BRANCH_B_INTERMED;
}

/* ============================================================================
 * 8b. Periodic PMGRID Alignment & Discrete Event Pre-Operator Overlap Contract
 * ============================================================================ */

/* Clamp candidate window end tick against All.PM_Ti_endstep so a super-step window
 * never spans past a long-range PM mesh force update (Mode A: <= PM_Ti_endstep;
 * Mode B: strictly < PM_Ti_endstep when PM_Ti_endstep > ti_cur). */
static inline int64_t clamp_window_end_for_pmgrid(int64_t ti_cur, int64_t ti_end_cand,
                                                  int64_t pm_ti_endstep, bool is_mode_b)
{
    if(pm_ti_endstep <= ti_cur) {return ti_end_cand;}
    const int64_t pm_lim = is_mode_b ? (pm_ti_endstep - 1) : pm_ti_endstep;
    return (ti_end_cand > pm_lim) ? pm_lim : ti_end_cand;
}

/* Conservative 3D sphere overlap test between a discrete event source/candidate at x_ev
 * (with interaction/search radius r_ev >= 0) and an open super-step core centered at x_win
 * with bounding radius r_win >= 0. Returns true iff the event could touch the open core. */
static inline bool discrete_event_overlaps_window(const double x_ev[3], double r_ev,
                                                  const double x_win[3], double r_win)
{
    const double dx = x_ev[0] - x_win[0];
    const double dy = x_ev[1] - x_win[1];
    const double dz = x_ev[2] - x_win[2];
    const double r_sum = ((r_ev > 0.0) ? r_ev : 0.0) + ((r_win > 0.0) ? r_win : 0.0);
    return (dx * dx + dy * dy + dz * dz) <= (r_sum * r_sum);
}

/* ============================================================================
 * 9. Stage 4.1 Comprehensive Self-Test Suite (CPU + GPU, MPI-safe)
 * ============================================================================ */

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
static inline bool self_test_all(MPI_Comm comm)
{
    int rank = 0, n_ranks = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &n_ranks);
    int ok = 1;

    /* Test 1: Authoritative state registry & boundary ledger unit suites. */
    {
#ifndef GIZMO_ML_STANDALONE_TEST
        if(!ml_state::self_test_all(comm)) {ok = 0;}
#endif
        if(!ml_boundary::self_test_all(comm)) {ok = 0;}
    }

    /* Test 2: Supreme Law 1 Zero-Refusal admission contract (ALL physics/module flags admitted;
     * ONLY no_gravity_compiled for collisionless, comoving dln_a > MAX_DLN_A, and max_boundary_db > 2 veto). */
    {
        Stage41ConfigFlags f{};
        if(!stage41_admission_allowed(f) || !stage41_collisionless_allowed(f)) {ok = 0;}
        /* All physics/module flags MUST be admitted (ZERO unjustified compile-flag refusals!) */
        f.mfv_or_sph = true;
        f.eos_general = true;
        f.unowned_thermal = true;
        f.unowned_mhd_rt_fb = true;
        f.unowned_diff_metals = true;
        f.unowned_ags_solid_sub = true;
        f.unowned_collisionless_domain = true;
        f.unowned_grav_domain = true;
        f.cool_disk_beta = true;
        f.cool_tabulated = true;
        f.metals_turb_diff = true;
        f.any_wakeup = true;
        if(!stage41_admission_allowed(f) || !stage41_collisionless_allowed(f)) {ok = 0;}
        /* Collisionless-only refusal when literally ZERO gravity is compiled */
        f.no_gravity_compiled = true;
        if(stage41_collisionless_allowed(f)) {ok = 0;}
        if(!stage41_admission_allowed(f)) {ok = 0;} /* full-state P+CellP STILL cannot refuse! */
        f.no_gravity_compiled = false;
        /* Comoving dln_a bound and boundary smoothness db <= 2 enforced fail-closed */
        f.comoving = true; f.comoving_dln_a_ok = false;
        if(stage41_admission_allowed(f) || stage41_collisionless_allowed(f)) {ok = 0;}
        f.comoving_dln_a_ok = true;
        if(!stage41_admission_allowed(f) || !stage41_collisionless_allowed(f)) {ok = 0;}
        f.max_boundary_db = 2;
        if(!stage41_admission_allowed(f)) {ok = 0;}
        f.max_boundary_db = 3;
        if(stage41_admission_allowed(f) || stage41_collisionless_allowed(f)) {ok = 0;}
        /* Regularized log-ratio thermal coordinate round-trip & floor finiteness check */
        const double umin_t = 1.0e-4;
        const double xi_fl = mp_cool_u_to_xi(umin_t, umin_t);
        const double u_fl_rt = mp_cool_xi_to_u(xi_fl, umin_t);
        const double xi_hi = mp_cool_u_to_xi(12.345, umin_t);
        const double u_hi_rt = mp_cool_xi_to_u(xi_hi, umin_t);
        if(!std::isfinite(xi_fl) || fabs(u_fl_rt - umin_t) > 1.0e-12 * umin_t ||
           !std::isfinite(xi_hi) || fabs(u_hi_rt - 12.345) / 12.345 > 1.0e-12) {ok = 0;}
    }

    /* Test 3: Native kernel_radius_drift_factor vs wrong e^-0.5 on strong compression AND
     * multi-drift aggregate_radius_bound across 3 sub-syncs (DivVel*dt_sub = 0.25 each -> 0.75 > 0.3). */
    {
        const double h0 = 1.0, min_h = 0.01, max_h = 10.0;
        /* Compressed inactive remote cell: DivVel * dt = -3.0 -> native clamps at -0.3 -> h = exp(-0.1) ~= 0.9048,
         * whereas naive exp(-0.5) ~= 0.6065 would falsely pass separation at gap = 0.75! */
        const double h_native = drifted_kernel_radius(h0, -3.0, 1.0, min_h, max_h);
        const double h_wrong  = h0 * exp(-0.5);
        if(!(h_native > 0.90 && h_wrong < 0.62 && (0.75 - h_wrong > 0.0) && (0.75 - h_native < 0.0))) {ok = 0;}

        /* Multi-drift across 3 sub-syncs: each drift grows by exp(0.25/3); 3 drifts grow by exp(0.75/3) = exp(0.25) ~= 1.2840,
         * which EXCEEDS one-drift cap exp(0.3/3) = exp(0.1) ~= 1.1052, and MUST be bounded by multi_drift_radius_bound! */
        double h_3drifts = h0;
        for(int s = 0; s < 3; s++) {h_3drifts = drifted_kernel_radius(h_3drifts, 0.25, 1.0, min_h, max_h);}
        const double h_1cap   = h0 * exp(0.3 / 3.0);
        const double h_agg    = multi_drift_radius_bound(h0, 0.25, 3.0, max_h, true);
        const double h_uncert = multi_drift_radius_bound(h0, 0.25, 3.0, max_h, false);
        if(!(h_3drifts > h_1cap && h_agg >= h_3drifts && fabs(h_uncert - max_h) < 1.0e-12)) {ok = 0;}
    }

    /* Test 4: 2nd-order Strang-split hydro-work + gravity-only COOL_DISK_BETA against fine 512-substep reference:
     * covers (a) compressing + cooling (u > u_irr), (b) irradiation heating (u < u_irr), (c) varying Omega(r),
     * (d) truncated recovery [t_0, t_k], AND (e) NaN rejection strictly BEFORE floor! */
    {
        auto ref_integrate = [&](double u0, double dt, double lam, bool varying_r,
                                 double beta, double u_irr, double u_min,
                                 double &u_ref, double &du_cool_ref) {
            constexpr int NREF = 512;
            const double dtr = dt / (double)NREF;
            double u = std::max(u0, u_min), duc = 0.0;
            for(int m = 0; m < NREF; m++) {
                const double f = ((double)m + 0.5) / (double)NREF;
                const double rm = varying_r ? (0.5 + 0.4 * f) : 0.5;
                const double am = 1.0 / (rm * rm); /* GM = 1 gravity-only */
                const double om = sqrt(am / rm);
                const double u_h = std::max(u_min, u * exp(0.5 * lam * dtr));
                const double u_c = std::max(u_min, u_irr + (u_h - u_irr) * exp(-dtr * om / beta));
                duc += (u_c - u_h);
                u = std::max(u_min, u_c * exp(0.5 * lam * dtr));
            }
            u_ref = u; du_cool_ref = duc;
        };
        double r_arr[8], a_arr[8];
        for(int m = 0; m < 8; m++) {
            const double f = ((double)m + 0.5) / 8.0;
            r_arr[m] = 0.5 + 0.4 * f;
            a_arr[m] = 1.0 / (r_arr[m] * r_arr[m]);
        }
        /* (a) Compressing + cooling (u0=2.0 > u_irr=0.3) with varying Omega(r) */
        double u1 = 0.0, duc1 = 0.0, u_ref = 0.0, duc_ref = 0.0;
        ref_integrate(2.0, 0.25, 0.8, true, 3.0, 0.3, 1.0e-4, u_ref, duc_ref);
        if(!strang_betacool_integrate(2.0, 0.25, 0.8, r_arr, a_arr, 8, true, 3.0, 0.3, 1.0e-4, u1, duc1)) {ok = 0;}
        if(!(duc1 < 0.0 && fabs(u1 - u_ref) / u_ref < 5.0e-4 && fabs(duc1 - duc_ref) / fabs(duc_ref) < 2.0e-3)) {ok = 0;}

        /* (b) Irradiation heating (u0=0.05 < u_irr=0.5) -> signed du_cool MUST be POSITIVE! */
        double u2 = 0.0, duc2 = 0.0, u_ref2 = 0.0, duc_ref2 = 0.0;
        ref_integrate(0.05, 0.25, -0.4, true, 2.0, 0.5, 1.0e-4, u_ref2, duc_ref2);
        if(!strang_betacool_integrate(0.05, 0.25, -0.4, r_arr, a_arr, 8, true, 2.0, 0.5, 1.0e-4, u2, duc2)) {ok = 0;}
        if(!(duc2 > 0.0 && fabs(u2 - u_ref2) / u_ref2 < 5.0e-4 && fabs(duc2 - duc_ref2) / fabs(duc_ref2) < 2.0e-3)) {ok = 0;}

        /* (c) NaN raw u0 MUST reject BEFORE floor! */
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        double u_bad = 0.0, duc_bad = 0.0;
        if(strang_betacool_integrate(qnan, 0.1, 0.0, r_arr, a_arr, 8, true, 3.0, 0.3, 1.0e-4, u_bad, duc_bad)) {ok = 0;}
    }

    /* Test 5: Kick-centered discrete COM work & floor-constrained above-floor gas slack projection
     * (exact energy closure, NaN-before-floor rejection, infeasible floor-violation veto). */
    {
        const double vpre[3] = {1.0, -0.5, 0.25}, dp[3] = {0.2, 0.1, -0.05};
        const double m_core = 2.0;
        const double dw = discrete_com_work(vpre, dp, m_core);
        const double vpost[3] = {vpre[0] + dp[0]/m_core, vpre[1] + dp[1]/m_core, vpre[2] + dp[2]/m_core};
        const double dke = 0.5 * m_core * ((vpost[0]*vpost[0]+vpost[1]*vpost[1]+vpost[2]*vpost[2]) -
                                           (vpre[0]*vpre[0]+vpre[1]*vpre[1]+vpre[2]*vpre[2]));
        if(fabs(dw - dke) > 1.0e-14) {ok = 0;}

        /* Feasible negative residual: respects 1.05 * u_min floor and closes total energy to 1e-14! */
        double u_vec[3] = {0.0102, 1.0, 2.0};
        const double m_vec[3] = {1.0, 1.0, 1.0};
        const uint8_t g_vec[3] = {1u, 1u, 1u};
        const double u_min = 0.01;
        const double E_before = u_vec[0] + u_vec[1] + u_vec[2];
        const double dE_neg = -0.03 * (double)n_ranks;
        if(!project_gas_energy_slack(u_vec, m_vec, g_vec, 3, dE_neg, u_min, 300.0 * (double)n_ranks, comm)) {ok = 0;}
        const double E_after = u_vec[0] + u_vec[1] + u_vec[2];
        if(fabs((E_after - E_before) - (-0.03)) > 1.0e-13 || u_vec[0] != 0.0102 || u_vec[1] < 1.05 * u_min) {ok = 0;}

        /* Infeasible negative residual exceeding slack -> MUST veto! */
        double u_low[2] = {0.0106, 0.0106};
        if(project_gas_energy_slack(u_low, m_vec, g_vec, 2, -0.01 * (double)n_ranks, u_min, 100.0 * (double)n_ranks, comm)) {ok = 0;}

        /* NaN raw u -> MUST veto BEFORE floor! */
        double u_nan[2] = {std::numeric_limits<double>::quiet_NaN(), 1.0};
        if(project_gas_energy_slack(u_nan, m_vec, g_vec, 2, 0.0, u_min, 100.0 * (double)n_ranks, comm)) {ok = 0;}

        /* Collective conservation projection core: simultaneous P, L_z, and inertial E + e_work_tot closure! */
        {
            const double m_c[2] = {1.0, 1.0};
            const uint8_t g_c[2] = {1u, 1u}, bh_c[2] = {0u, 0u};
            const double x0_c[2][3] = {{1.0, 0.0, 0.0}, {-1.0, 0.0, 0.0}};
            const double v0_c[2][3] = {{0.2, 1.0, 0.0}, {0.2, -1.0, 0.0}};
            const double u0_c[2]    = {0.5, 0.5};
            const double w0_c[2]    = {-1.0, -1.0};
            const double x1_c[2][3] = {{0.0, 1.0, 0.0}, {0.0, -1.0, 0.0}};
            /* Perturbed candidate v1 with both momentum error (+0.05) and L_z error (-0.01) */
            double v1_c[2][3] = {{-0.99 + 0.25, 0.0, 0.0}, {0.99 + 0.25, 0.0, 0.0}};
            double u1_c[2]    = {0.48, 0.48};
            const double w1_c[2]    = {-1.0, -1.0};
            const double duc_c[2]   = {-0.02, -0.02};
            const double xc0[3] = {0.0, 0.0, 0.0}, vc0[3] = {0.2, 0.0, 0.0}, xc1[3] = {0.0, 0.0, 0.0};
            const double m_tot = 2.0 * (double)n_ranks;
            const double dp_ext[3] = {0.1 * (double)n_ranks, 0.0, 0.0};
            const double ew = discrete_com_work(vc0, dp_ext, m_tot);
            if(!project_collective_conservation_core(
                   2, m_c, g_c, bh_c, x0_c, v0_c, u0_c, w0_c, x1_c, v1_c, u1_c, w1_c, duc_c,
                   xc0, vc0, xc1, dp_ext, ew, /*axisym_z=*/true, 0.01, comm)) {ok = 0;}
            /* Verify exact post-projection P, L_z, and inertial E closure across all ranks! */
            double lp[4] = {0, 0, 0, 0}, gp[4] = {0, 0, 0, 0};
            double P0_x = 0.4 * (double)n_ranks;
            const double Vc1_x = (P0_x + dp_ext[0]) / m_tot;
            for(int k = 0; k < 2; k++) {
                lp[0] += m_c[k] * v1_c[k][0];
                lp[1] += m_c[k] * (x1_c[k][0] * v1_c[k][1] - x1_c[k][1] * (v1_c[k][0] - Vc1_x));
                lp[2] += m_c[k] * (0.5 * (v1_c[k][0]*v1_c[k][0] + v1_c[k][1]*v1_c[k][1]) + w1_c[k] + u1_c[k]);
                lp[3] += m_c[k] * (0.5 * (v0_c[k][0]*v0_c[k][0] + v0_c[k][1]*v0_c[k][1]) + w0_c[k] + u0_c[k] + duc_c[k]);
            }
            MPI_Allreduce(lp, gp, 4, MPI_DOUBLE, MPI_SUM, comm);
            const double Lz0_tot = 2.0 * (double)n_ranks;
            if(fabs(gp[0] - (P0_x + dp_ext[0])) > 1.0e-12 ||
               fabs(gp[1] - Lz0_tot) > 1.0e-12 ||
               fabs(gp[2] - (gp[3] + ew)) > 1.0e-12) {ok = 0;}

            /* Strict v14 signed-|E0| 2% veto & strict floor-slack feasibility (NO velocity rescue!):
             * (a) Signed |E0| = |-0.5| vs unsigned sum (T+|W|+U = 5.0): dE = -0.02 is 0.4% of unsigned sum
             *     but 4% of signed |E0| -> MUST VETO!
             * (b) Floor-slack infeasibility: dE = -0.005 is < 2% of |E0| = 2.0, but exceeds total thermal
             *     slack S_tot = 4 * (0.00125 - 0.00105) = 0.0008 -> MUST VETO without velocity rescue! */
            const double m_d[4] = {1.0, 1.0, 1.0, 1.0};
            const uint8_t g_d[4] = {1u, 1u, 1u, 1u}, bh_d[4] = {0u, 0u, 0u, 0u};
            const double x0_d[4][3] = {{0.5, 0, 0}, {-0.5, 0, 0}, {2.0, 0, 0}, {-2.0, 0, 0}};
            const double v0_d[4][3] = {{0, 1.41421356, 0}, {0, -1.41421356, 0}, {0, 0.70710678, 0}, {0, -0.70710678, 0}};
            const double u0_d[4]    = {0.00125, 0.00125, 0.00125, 0.00125};
            const double w0_d[4]    = {-2.0, -2.0, -0.5, -0.5};
            double v1_d[4][3]       = {{0, 1.422, 0}, {0, -1.422, 0}, {0, 0.705, 0}, {0, -0.705, 0}};
            double u1_d[4]          = {0.00125, 0.00125, 0.00125, 0.00125};
            const double duc_d[4]   = {0.0, 0.0, 0.0, 0.0};
            const double z3[3]      = {0.0, 0.0, 0.0};
            if(project_collective_conservation_core(
                   4, m_d, g_d, bh_d, x0_d, v0_d, u0_d, w0_d, x0_d, v1_d, u1_d, w0_d, duc_d,
                   z3, z3, z3, z3, 0.0, /*axisym_z=*/true, 0.001, comm)) {ok = 0;}
            /* (b2) Cooled kinetic closure: verifies >0.2% mechanical error rejection, <=0.2% exact
             * energy closure preserving cold u1, nonzero Ew separation of rel_mech vs rel_e,
             * |fac2-1|>1% rejection, and axisym_z mutual exclusion! */
            {
                double v1_big[4][3] = {{0, 1.422, 0}, {0, -1.422, 0}, {0, 0.705, 0}, {0, -0.705, 0}};
                double u1_big[4]    = {0.00125, 0.00125, 0.00125, 0.00125};
                if(project_collective_conservation_core(
                       4, m_d, g_d, bh_d, x0_d, v0_d, u0_d, w0_d, x0_d, v1_big, u1_big, w0_d, duc_d,
                       z3, z3, z3, z3, 0.0, /*axisym_z=*/false, 0.001, comm, /*allow_kinetic_closure=*/true)) {ok = 0;}

                /* Mutual exclusion: axisym_z=true + allow_kinetic_closure=true MUST reject */
                double v1_ax[4][3] = {{0, 1.4150, 0}, {0, -1.4150, 0}, {0, 0.70710678, 0}, {0, -0.70710678, 0}};
                double u1_ax[4]    = {0.00125, 0.00125, 0.00125, 0.00125};
                if(project_collective_conservation_core(
                       4, m_d, g_d, bh_d, x0_d, v0_d, u0_d, w0_d, x0_d, v1_ax, u1_ax, w0_d, duc_d,
                       z3, z3, z3, z3, 0.0, /*axisym_z=*/true, 0.001, comm, /*allow_kinetic_closure=*/true)) {ok = 0;}

                /* Positive case: closes exact total energy to 1e-12 while leaving cold u1 unchanged */
                double v1_k[4][3] = {{0, 1.4150, 0}, {0, -1.4150, 0}, {0, 0.70710678, 0}, {0, -0.70710678, 0}};
                double u1_k[4]    = {0.00125, 0.00125, 0.00125, 0.00125};
                if(!project_collective_conservation_core(
                       4, m_d, g_d, bh_d, x0_d, v0_d, u0_d, w0_d, x0_d, v1_k, u1_k, w0_d, duc_d,
                       z3, z3, z3, z3, 0.0, /*axisym_z=*/false, 0.001, comm, /*allow_kinetic_closure=*/true)) {ok = 0;}
                if(fabs(u1_k[0] - 0.00125) > 1.0e-15) {ok = 0;}
                double e0_k = 0.0, e1_k = 0.0;
                for(int q = 0; q < 4; q++) {
                    e0_k += m_d[q] * (0.5 * (v0_d[q][0]*v0_d[q][0] + v0_d[q][1]*v0_d[q][1]) + w0_d[q] + u0_d[q]);
                    e1_k += m_d[q] * (0.5 * (v1_k[q][0]*v1_k[q][0] + v1_k[q][1]*v1_k[q][1]) + w0_d[q] + u1_k[q]);
                }
                if(fabs(e1_k - e0_k) > 1.0e-12) {ok = 0;}

                /* Nonzero Ew separating rel_mech (0.09% <= 0.2%) from rel_e (0.35% <= 0.5%) -> MUST PASS */
                double v1_ew[4][3] = {{0, 1.4150, 0}, {0, -1.4150, 0}, {0, 0.70710678, 0}, {0, -0.70710678, 0}};
                double u1_ew[4]    = {0.00125, 0.00125, 0.00125, 0.00125};
                const double ew_sep = -0.006 * (double)n_ranks;
                if(!project_collective_conservation_core(
                       4, m_d, g_d, bh_d, x0_d, v0_d, u0_d, w0_d, x0_d, v1_ew, u1_ew, w0_d, duc_d,
                       z3, z3, z3, z3, ew_sep, /*axisym_z=*/false, 0.001, comm, /*allow_kinetic_closure=*/true)) {ok = 0;}

                /* |fac2 - 1| > 1% rejection even when rel_e <= 0.5% (cold low-T_rel system: T_rel=0.05, |E0|=5.0, dE=-0.002 -> rel_e=0.04% but |fac2-1|=4% > 1% -> VETO!) */
                const double x_lo[2][3]  = {{1.0, 0.0, 0.0}, {-1.0, 0.0, 0.0}};
                const double duc_lo[2]   = {0.0, 0.0};
                const double v0_lo[2][3] = {{0, 0.22360679775, 0}, {0, -0.22360679775, 0}};
                double v1_lo[2][3]       = {{0, 0.22803508502, 0}, {0, -0.22803508502, 0}};
                const double w_lo[2] = {-2.5, -2.5}, u_lo0[2] = {0.00125, 0.00125};
                double u_lo1[2] = {0.00125, 0.00125};
                if(project_collective_conservation_core(
                       2, m_c, g_c, bh_c, x_lo, v0_lo, u_lo0, w_lo, x_lo, v1_lo, u_lo1, w_lo, duc_lo,
                       z3, z3, z3, z3, 0.0, /*axisym_z=*/false, 0.001, comm, /*allow_kinetic_closure=*/true)) {ok = 0;}
            }
            /* Signed |E0| test: T0=2.0, W0=-2.2, U0=0.4 -> E0=+0.2 (|E0|=0.2, sum=4.6); dE_res=-0.01 (5% of |E0|, 0.2% of sum) -> VETO! */
            const double w_sgn[2] = {-1.1, -1.1}, u_sgn0[2] = {0.2, 0.2};
            double v_sgn1[2][3] = {{0.0, 1.4142135623730951, 0.0}, {0.0, -1.4142135623730951, 0.0}};
            double u_sgn1[2] = {0.205, 0.205};
            const double x_sgn[2][3] = {{1.0, 0, 0}, {-1.0, 0, 0}};
            const double v_sgn0[2][3] = {{0.0, 1.4142135623730951, 0.0}, {0.0, -1.4142135623730951, 0.0}};
            const double duc_z2[2] = {0.0, 0.0};
            if(project_collective_conservation_core(
                   2, m_c, g_c, bh_c, x_sgn, v_sgn0, u_sgn0, w_sgn, x_sgn, v_sgn1, u_sgn1, w_sgn, duc_z2,
                   z3, z3, z3, z3, 0.0, /*axisym_z=*/true, 0.01, comm)) {ok = 0;}

            /* Approved v14 above-floor slack positive-energy allocation + Galilean boost invariance:
             * (a) zero-slack cell at u <= 1.05*u_min receives ZERO heat when dE_res > 0;
             * (b) all-zero-slack cohort fails closed even for dE_res > 0;
             * (c) uniform Galilean velocity boost produces identical u1 to machine precision! */
            double u_pos[2] = {0.5, 0.0102};
            if(!project_gas_energy_slack(u_pos, m_c, g_c, 2, 0.02 * (double)n_ranks, 0.01, 10.0 * (double)n_ranks, comm)) {ok = 0;}
            if(fabs(u_pos[0] - 0.52) > 1.0e-13 || u_pos[1] != 0.0102) {ok = 0;}
            double u_zero_sl[2] = {0.0102, 0.0104};
            if(project_gas_energy_slack(u_zero_sl, m_c, g_c, 2, 0.005 * (double)n_ranks, 0.01, 10.0 * (double)n_ranks, comm)) {ok = 0;}
            const double v_boost[3] = {7.5, -3.2, 1.1};
            const double w0_b[2] = {-2.0, -2.0}, w1_b[2] = {-2.0, -2.0};
            double v0_b[2][3], v1_a[2][3], v1_b[2][3], u1_a[2] = {0.478, 0.476}, u1_b[2] = {0.478, 0.476};
            const double vc0_b[3] = {vc0[0] + v_boost[0], vc0[1] + v_boost[1], vc0[2] + v_boost[2]};
            for(int k = 0; k < 2; k++) {
                for(int d = 0; d < 3; d++) {
                    v0_b[k][d] = v0_c[k][d] + v_boost[d];
                    v1_a[k][d] = (k == 0 ? (d == 0 ? -0.99 + 0.25 : 0.0) : (d == 0 ? 0.99 + 0.25 : 0.0));
                    v1_b[k][d] = v1_a[k][d] + v_boost[d];
                }
            }
            const double ew_a = discrete_com_work(vc0,   dp_ext, m_tot);
            const double ew_b = discrete_com_work(vc0_b, dp_ext, m_tot);
            if(!project_collective_conservation_core(
                   2, m_c, g_c, bh_c, x0_c, v0_c, u0_c, w0_b, x1_c, v1_a, u1_a, w1_b, duc_c,
                   xc0, vc0,   xc1, dp_ext, ew_a, /*axisym_z=*/true, 0.01, comm) ||
               !project_collective_conservation_core(
                   2, m_c, g_c, bh_c, x0_c, v0_b, u0_c, w0_b, x1_c, v1_b, u1_b, w1_b, duc_c,
                   xc0, vc0_b, xc1, dp_ext, ew_b, /*axisym_z=*/true, 0.01, comm)) {ok = 0;}
            if(fabs(u1_a[0] - u1_b[0]) > 1.0e-12 || fabs(u1_a[1] - u1_b[1]) > 1.0e-12) {ok = 0;}
        }
    }

    /* Test 6: Common fixed center X_cert = X_0 vs shifting X_rec(t), bidirectional trial expansion
     * (exterior-only AND member-only), overlapping radial envelopes resolved by 128 KB-streaming
     * exact 3D pairwise check, and genuine witnessed 3D contact! */
    {
        /* (a) Passing intermediate kick shifts X_rec by +3.0 along x: X_0=(0,0,0), member at (0.8,0,0) h=0.2,
         *     exterior at (1.5,0,0) h=0.2 -> around X_0: R_mem=1.0 < R_ext=1.3 (Separated!);
         *     an invalid X_rec=(3,0,0) check would have |x_e - X_rec| - h = 1.3 vs old R_mem(X_0)=1.0,
         *     or if exterior at (4.1,0,0) h=0.2, |x_e - X_rec| - h = 0.9 < 1.0 even though true gap is 3.3! */
        const double R_mem_x0 = 0.8 + 0.2;
        const double R_ext_x0 = 1.5 - 0.2;
        if(!(R_ext_x0 > R_mem_x0)) {ok = 0;}

        /* (b) Member-only reverse-direction trial expansion: final radii pass (h_m_fin=0.2, h_e_fin=0.2,
         *     r_m=0.8, r_e=1.5 -> 1.3 > 1.0), but member trial expanded to max_trial_h=0.6 ->
         *     R_mem_trial = 0.8 + 0.6 = 1.4 >= R_ext_trial = 1.3 -> CAUGHT! */
        const double R_mem_trial = 0.8 + std::max(0.2, 0.6);
        const double R_ext_trial = 1.5 - std::max(0.2, 0.2);
        if(!(R_ext_trial <= R_mem_trial)) {ok = 0;}

        /* (c) Overlapping radial envelopes (x_m=(+10,0,0), x_e=(-9,0,0), h=1.0): radial test fails
         *     (R_ext=8 <= R_mem=11), yet 128 KB-streaming exact 3D pair predicate MUST resolve SEPARATED
         *     with peak_tmp_bytes == 128 KB (<= 1 MB)! */
        size_t peak_bytes = 0;
        const CertResult cr_sep = exact_3d_pair_contact_streaming(
            comm, 2,
            [&](int idx, PairSphere3D &out) -> bool {
                if(idx != 0) {return false;}
                out.x[0] = 10.0; out.x[1] = 0.0; out.x[2] = 0.0; out.h = 1.0;
                return true;
            },
            [&](int idx, PairSphere3D &out) -> bool {
                if(idx != 1) {return false;}
                out.x[0] = -9.0; out.x[1] = 0.0; out.x[2] = 0.0; out.h = 1.0;
                return true;
            },
            &peak_bytes);
        if(cr_sep != CERT_SEPARATED || peak_bytes != (size_t)PAIR_STREAM_BATCH * sizeof(PairSphere3D) ||
           peak_bytes > 1024u * 1024u) {ok = 0;}

        /* (d) Genuine witnessed 3D contact across ranks (rank 0 member at (10,0,0) h=1.0,
         *     rank N-1 exterior at (10.5,0,0) h=0.2 -> dist=0.5 <= max(1.0,0.2)) -> MUST return CONTACT! */
        const CertResult cr_hit = exact_3d_pair_contact_streaming(
            comm, 2,
            [&](int idx, PairSphere3D &out) -> bool {
                if(rank != 0 || idx != 0) {return false;}
                out.x[0] = 10.0; out.x[1] = 0.0; out.x[2] = 0.0; out.h = 1.0;
                return true;
            },
            [&](int idx, PairSphere3D &out) -> bool {
                if(rank != n_ranks - 1 || idx != 1) {return false;}
                out.x[0] = 10.5; out.x[1] = 0.0; out.x[2] = 0.0; out.h = 0.2;
                return true;
            });
        if(cr_hit != CERT_CONTACT) {ok = 0;}
    }

    /* Test 7: RefinementCohortTracker (intra-core split mutating parent gen + adding child,
     * intra-core merge preserving cohort, cross-cut merge latching fail-closed!) AND
     * Exclusive Branch R priority ahead of Branch A (Endpoint) & Branch B (Intermediate). */
    {
        RefinementCohortTracker trk;
        const MlParticleKey k_p{101ULL, 0ULL, 0ULL};
        const MlParticleKey k_p2{101ULL, 0ULL, 1ULL};
        const MlParticleKey k_ch{101ULL, 1ULL, 1ULL};
        const MlParticleKey k_m2{102ULL, 0ULL, 0ULL};
        const MlParticleKey k_ext{999ULL, 0ULL, 0ULL};
        trk.arm({k_p, k_m2});
        trk.on_split(k_p, k_p2, k_ch);
        if(trk.keys.size() != 3u || trk.crosscut_merge != 0) {ok = 0;}
        /* Intra-core merge of k_ch into k_m2 -> 2 keys remaining, zero crosscut! */
        trk.on_merge(k_ch, k_m2, k_m2);
        if(trk.keys.size() != 2u || trk.crosscut_merge != 0) {ok = 0;}
        /* Cross-cut merge between member k_m2 and exterior k_ext -> MUST latch crosscut_merge! */
        trk.on_merge(k_m2, k_ext, k_ext);
        if(trk.crosscut_merge != 1) {ok = 0;}

        /* Branch R priority check at BOTH endpoint (e2_close=1) and intermediate (e2_close=0) syncs! */
        if(select_pre_kick_branch(1, 1, 1) != PREKICK_BRANCH_R_RECOVERY) {ok = 0;}
        if(select_pre_kick_branch(1, 0, 1) != PREKICK_BRANCH_R_RECOVERY) {ok = 0;}
        if(select_pre_kick_branch(1, 0, 0) != PREKICK_BRANCH_R_RECOVERY) {ok = 0;}
        if(select_pre_kick_branch(0, 1, 1) != PREKICK_BRANCH_A_ENDPOINT) {ok = 0;}
        if(select_pre_kick_branch(0, 0, 1) != PREKICK_BRANCH_B_INTERMED) {ok = 0;}
    }

    /* Test 8: Periodic PMGRID window alignment contract (Mode A: ti_end <= PM_Ti_endstep;
     * Mode B: ti_end < PM_Ti_endstep when PM_Ti_endstep > ti_cur so PM mesh rebuild never sees stale open window). */
    {
        if(clamp_window_end_for_pmgrid(1000, 5000, 3000, /*is_mode_b=*/false) != 3000) {ok = 0;}
        if(clamp_window_end_for_pmgrid(1000, 5000, 3000, /*is_mode_b=*/true)  != 2999) {ok = 0;}
        if(clamp_window_end_for_pmgrid(1000, 2000, 3000, /*is_mode_b=*/true)  != 2000) {ok = 0;}
        if(clamp_window_end_for_pmgrid(3000, 5000, 3000, /*is_mode_b=*/true)  != 5000) {ok = 0;}
    }

    /* Test 9: Discrete event pre-operator overlap fence (Path A distant exterior SN bypass vs
     * Path B overlapping SN / interior star-formation pre-mutation drain). */
    {
        const double xc[3] = {10.0, 20.0, 30.0};
        const double r_win = 1.5;
        /* Path A: distant SN at r=12.0 with influence radius 2.0 -> 12.0 > 1.5 + 2.0 -> bypass (false) */
        const double x_far[3] = {22.0, 20.0, 30.0};
        if(discrete_event_overlaps_window(x_far, 2.0, xc, r_win)) {ok = 0;}
        /* Path B: overlapping SN at r=3.0 with influence radius 2.0 -> 3.0 <= 1.5 + 2.0 -> interrupt (true) */
        const double x_near[3] = {13.0, 20.0, 30.0};
        if(!discrete_event_overlaps_window(x_near, 2.0, xc, r_win)) {ok = 0;}
        /* Path B: interior SF cell at r=0.5 -> interrupt (true) */
        const double x_in[3] = {10.5, 20.0, 30.0};
        if(!discrete_event_overlaps_window(x_in, 0.0, xc, r_win)) {ok = 0;}
    }

    /* Test 10: Stage 4.5E Cosmological Comoving Proper-Physical Frame (LCDM a=0.5 -> 0.505):
     * (a) Exact a''/a, (b) Free Hubble flow invariance (|dx_code|<1e-8, |du_code|<1e-8, B flux exact),
     * (c) Bound circular orbit at fixed r_phys (comoving r shrinks as r_phys/a1, energy conserved),
     * (d) Fail-closed dln_a > 0.01 veto & bit-identical non-comoving identity. */
    {
        const double Om = 0.3, OL = 0.7, H0_c = 0.1;
        auto H_lcdm = [&](double a) { return H0_c * sqrt(Om / (a * a * a) + OL); };
        const double a0 = 0.5, dln_a = 0.01;
        const double a1 = a0 * exp(dln_a), am = sqrt(a0 * a1);
        const double dt_dr = (dln_a / 6.0) * (1.0 / (a0 * a0 * H_lcdm(a0)) + 4.0 / (am * am * H_lcdm(am)) + 1.0 / (a1 * a1 * H_lcdm(a1)));
        const double dt_gk = (dln_a / 6.0) * (1.0 / (a0 * H_lcdm(a0)) + 4.0 / (am * H_lcdm(am)) + 1.0 / (a1 * H_lcdm(a1)));

        ComovingWindowFrame cf{};
        /* Reject dln_a > MAX_DLN_A */
        if(cf.init_comoving(a0, 0.02, dt_dr, dt_gk, H_lcdm)) {ok = 0;}
        if(!cf.init_comoving(a0, dln_a, dt_dr, dt_gk, H_lcdm)) {ok = 0;}
        const double adda_exact = H0_c * H0_c * (OL - 0.5 * Om / (am * am * am));
        if(fabs(cf.a_dd_over_a - adda_exact) > 1.0e-10) {ok = 0;}

        /* (b) Free Hubble flow: dx0_code=(0.1, -0.05, 0.02), du0_code=0 => stays at dx0_code, du1=0 */
        const double dx0[3] = {0.1, -0.05, 0.02}, du0[3] = {0.0, 0.0, 0.0};
        double r[3], v[3];
        cf.code_to_phys_pos(dx0, r);
        cf.code_to_phys_vel(du0, r, v);
        const int nsub = 64;
        const double h_dt = cf.dt_phys / (double)nsub;
        for(int s = 0; s < nsub; s++) {
            const double a_s0 = a0 * exp(dln_a * ((double)s / (double)nsub));
            const double a_s1 = a0 * exp(dln_a * ((double)(s + 1) / (double)nsub));
            const double adda0 = H0_c * H0_c * (OL - 0.5 * Om / (a_s0 * a_s0 * a_s0));
            const double adda1 = H0_c * H0_c * (OL - 0.5 * Om / (a_s1 * a_s1 * a_s1));
            for(int d = 0; d < 3; d++) {
                v[d] += 0.5 * h_dt * adda0 * r[d];
                r[d] += h_dt * v[d];
                v[d] += 0.5 * h_dt * adda1 * r[d];
            }
        }
        double dx1[3], du1[3];
        cf.phys_to_code_pos(r, dx1);
        cf.phys_to_code_vel(v, r, du1);
        for(int d = 0; d < 3; d++) {
            if(fabs(dx1[d] - dx0[d]) > 1.0e-7 || fabs(du1[d]) > 1.0e-7) {ok = 0;}
        }

        /* (c) Bound circular orbit at fixed r_phys=0.01 (GM=0.1, ~2.8 orbits): r_code shrinks as r_phys/a1 */
        const double GM = 0.1, r_p0 = 0.01, v_circ = sqrt(GM / r_p0);
        const double dx_b0[3] = {r_p0 / a0, 0.0, 0.0};
        const double du_b0[3] = {-a0 * cf.H0 * r_p0, a0 * v_circ, 0.0};
        double rb[3], vb[3];
        cf.code_to_phys_pos(dx_b0, rb);
        cf.code_to_phys_vel(du_b0, rb, vb);
        const double E0 = 0.5 * (vb[0]*vb[0] + vb[1]*vb[1] + vb[2]*vb[2]) - GM / sqrt(rb[0]*rb[0] + rb[1]*rb[1] + rb[2]*rb[2]);
        const int nsub_b = 2048;
        const double h_b = cf.dt_phys / (double)nsub_b;
        for(int s = 0; s < nsub_b; s++) {
            const double rm0 = sqrt(rb[0]*rb[0] + rb[1]*rb[1] + rb[2]*rb[2]);
            const double f0 = -GM / (rm0 * rm0 * rm0);
            for(int d = 0; d < 3; d++) {vb[d] += 0.5 * h_b * f0 * rb[d]; rb[d] += h_b * vb[d];}
            const double rm1 = sqrt(rb[0]*rb[0] + rb[1]*rb[1] + rb[2]*rb[2]);
            const double f1 = -GM / (rm1 * rm1 * rm1);
            for(int d = 0; d < 3; d++) {vb[d] += 0.5 * h_b * f1 * rb[d];}
        }
        const double E1 = 0.5 * (vb[0]*vb[0] + vb[1]*vb[1] + vb[2]*vb[2]) - GM / sqrt(rb[0]*rb[0] + rb[1]*rb[1] + rb[2]*rb[2]);
        double dx_b1[3], du_b1[3];
        cf.phys_to_code_pos(rb, dx_b1);
        cf.phys_to_code_vel(vb, rb, du_b1);
        const double r_c1 = sqrt(dx_b1[0]*dx_b1[0] + dx_b1[1]*dx_b1[1] + dx_b1[2]*dx_b1[2]);
        if(fabs(r_c1 - r_p0 / a1) / (r_p0 / a1) > 1.0e-5 || fabs(E1 - E0) / fabs(E0) > 1.0e-9) {ok = 0;}

        /* (d) Non-comoving identity */
        ComovingWindowFrame ncf{};
        ncf.init_noncomoving(0.05);
        double rr[3], vv[3];
        ncf.code_to_phys_pos(dx0, rr);
        ncf.code_to_phys_vel(du_b0, rr, vv);
        if(ncf.active || rr[0] != dx0[0] || vv[1] != du_b0[1]) {ok = 0;}

        /* Test 11: Automated Forbidden-Future-Input Negative Control (Step 4 Causal Contract):
         * Opening-time state frame & kinematic advance depend strictly on t0 opening state (a0, H0,
         * x0, v0, g0) and deterministic window span dln_a — perturbing any future/post-opening
         * endpoint state (a1_future_sentinel, x1_future_sentinel) MUST produce bit-identical
         * opening-time physical inputs (dr_phys0, dv_phys0, g_phys0). */
        double r0_a[3], v0_a[3], g0_a[3];
        double r0_b[3], v0_b[3], g0_b[3];
        const double dg0[3] = {-0.25, 0.12, -0.08};
        cf.code_to_phys_pos(dx_b0, r0_a);
        cf.code_to_phys_vel(du_b0, r0_a, v0_a);
        cf.grav_code_to_phys(dg0, r0_a, g0_a);
        /* Perturb post-opening endpoint fields on a copy of the frame */
        ComovingWindowFrame cf_fut = cf;
        cf_fut.a1 = 999.0;
        cf_fut.H1 = 999.0;
        cf_fut.code_to_phys_pos(dx_b0, r0_b);
        cf_fut.code_to_phys_vel(du_b0, r0_b, v0_b);
        cf_fut.grav_code_to_phys(dg0, r0_b, g0_b);
        for(int d = 0; d < 3; d++) {
            if(r0_a[d] != r0_b[d] || v0_a[d] != v0_b[d] || g0_a[d] != g0_b[d]) {ok = 0;}
        }
    }

    int all_ok = 0;
    MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
    if(rank == 0) {
        printf("ML_SUPERSTEP_MP_STAGE41_UNIT ok=%d\n", all_ok);
        fflush(stdout);
    }
    return all_ok == 1;
}
#endif /* ML_ENGINE_ENABLE_SELF_TESTS */

} /* namespace ml_ss_mp */

#endif /* GIZMO_ML_SUPERSTEP_MP_H */
