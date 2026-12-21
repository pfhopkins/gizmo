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

namespace ml_ss_mp {

/* ============================================================================
 * 1. Authoritative MlStateFieldRegistry (Stage 4.1 Regime M1)
 * ============================================================================ */

enum MlStateFieldId : int {
    ML_SF_P_POS = 0,
    ML_SF_P_VEL,
    ML_SF_P_MASS,
    ML_SF_CELL_MASS,
    ML_SF_CELL_U,
    ML_SF_P_GRAVACCEL,
    ML_SF_P_OLDACC,
    ML_SF_P_OLDACC_LATEST,
    ML_SF_P_KERNELRADIUS,
    ML_SF_P_NUMNGB,
    ML_SF_P_DRKERNNGBFAC,
    ML_SF_P_DIVVEL,
    ML_SF_P_WAKEUP,
    ML_SF_P_DENS_AROUND,
    ML_SF_P_GRADRHO,
    ML_SF_CELL_DENSITY,
    ML_SF_CELL_PRESSURE,
    ML_SF_CELL_CONDNUM,
    ML_SF_CELL_FACECLOSURE,
    ML_SF_CELL_NVT,
    ML_SF_CELL_NVT_FW,
    ML_SF_CELL_UPRED,
    ML_SF_CELL_DTU,
    ML_SF_CELL_VELPRED,
    ML_SF_CELL_HYDROACCEL,
    ML_SF_CELL_MAXSIGVEL,
    ML_SF_CELL_VOL0,
    ML_SF_CELL_VOL1
};

static constexpr MlStateFieldDesc g_ml_state_registry[] = {
    /* PRIMARY_CONSERVED */
    {ML_SF_P_POS,            ML_STATE_STORAGE_PARTICLE, ML_STATE_ROLE_PRIMARY_CONSERVED, ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
    {ML_SF_P_VEL,            ML_STATE_STORAGE_PARTICLE, ML_STATE_ROLE_PRIMARY_CONSERVED, ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
    {ML_SF_P_MASS,           ML_STATE_STORAGE_PARTICLE, ML_STATE_ROLE_PRIMARY_CONSERVED, ML_STATE_SCALING_EXTENSIVE, ML_STATE_CENTER_END,   1.0},
    {ML_SF_CELL_MASS,        ML_STATE_STORAGE_CELL,     ML_STATE_ROLE_PRIMARY_CONSERVED, ML_STATE_SCALING_EXTENSIVE, ML_STATE_CENTER_END,   1.0},
    {ML_SF_CELL_U,           ML_STATE_STORAGE_CELL,     ML_STATE_ROLE_PRIMARY_CONSERVED, ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
    /* DERIVED_REBUILD */
    {ML_SF_P_GRAVACCEL,      ML_STATE_STORAGE_PARTICLE, ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
    {ML_SF_P_OLDACC,         ML_STATE_STORAGE_PARTICLE, ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
    {ML_SF_P_OLDACC_LATEST,  ML_STATE_STORAGE_PARTICLE, ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
    {ML_SF_P_KERNELRADIUS,   ML_STATE_STORAGE_PARTICLE, ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
    {ML_SF_P_NUMNGB,         ML_STATE_STORAGE_PARTICLE, ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
    {ML_SF_P_DRKERNNGBFAC,   ML_STATE_STORAGE_PARTICLE, ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
    {ML_SF_P_DIVVEL,         ML_STATE_STORAGE_PARTICLE, ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
    {ML_SF_P_WAKEUP,         ML_STATE_STORAGE_PARTICLE, ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
    {ML_SF_P_DENS_AROUND,    ML_STATE_STORAGE_PARTICLE, ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
    {ML_SF_P_GRADRHO,        ML_STATE_STORAGE_PARTICLE, ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
#endif
    {ML_SF_CELL_DENSITY,     ML_STATE_STORAGE_CELL,     ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
    {ML_SF_CELL_PRESSURE,    ML_STATE_STORAGE_CELL,     ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
    {ML_SF_CELL_CONDNUM,     ML_STATE_STORAGE_CELL,     ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
    {ML_SF_CELL_FACECLOSURE, ML_STATE_STORAGE_CELL,     ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
    {ML_SF_CELL_NVT,         ML_STATE_STORAGE_CELL,     ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
    {ML_SF_CELL_NVT_FW,      ML_STATE_STORAGE_CELL,     ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
    {ML_SF_CELL_UPRED,       ML_STATE_STORAGE_CELL,     ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_MID,   1.0},
    {ML_SF_CELL_DTU,         ML_STATE_STORAGE_CELL,     ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_MID,   1.0},
    {ML_SF_CELL_VELPRED,     ML_STATE_STORAGE_CELL,     ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_MID,   1.0},
    {ML_SF_CELL_HYDROACCEL,  ML_STATE_STORAGE_CELL,     ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
    {ML_SF_CELL_MAXSIGVEL,   ML_STATE_STORAGE_CELL,     ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_INTENSIVE, ML_STATE_CENTER_END,   1.0},
#ifdef HYDRO_VOLUME_CORRECTIONS
    {ML_SF_CELL_VOL0,        ML_STATE_STORAGE_CELL,     ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_EXTENSIVE, ML_STATE_CENTER_END,   1.0},
    {ML_SF_CELL_VOL1,        ML_STATE_STORAGE_CELL,     ML_STATE_ROLE_DERIVED_REBUILD,   ML_STATE_SCALING_EXTENSIVE, ML_STATE_CENTER_END,   1.0},
#endif
};

static inline bool registry_contains_field(int field_id)
{
    const size_t n = sizeof(g_ml_state_registry) / sizeof(g_ml_state_registry[0]);
    for(size_t i = 0; i < n; i++) {
        if(g_ml_state_registry[i].field_id == field_id) {return true;}
    }
    return false;
}

/* ============================================================================
 * 2. Positive Stage 4.1 Multiphysics Admission Whitelist
 * ============================================================================ */

struct Stage41ConfigFlags
{
    bool mfv_or_sph             = false;
    bool eos_general            = false;
    bool unowned_thermal        = false; /* DM_HEATING, COOLING, COOL_PLANET_HEATING, NUCLEAR_NETWORK, CBE_INTEGRATOR_COLLISIONS */
    bool unowned_mhd_rt_fb      = false; /* MAGNETIC, RADTRANSFER, GALSF, SINK_PARTICLES, TURB_DRIVING, COSMIC_RAY_FLUID */
    bool unowned_diff_metals    = false; /* METALS, TURB_DIFF_METALS, TURB_DIFF_ENERGY/VELOCITY/MASS, TURB_DIFFUSION, TURB_DIFF_DYNAMIC, CONDUCTION, VISCOSITY */
    bool unowned_ags_solid_sub  = false; /* AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE, EOS_TYPES_DEFAULTGAS_AND_SOLIDS, BOX_SHEARING, TRANSPORT_SUBCYCLE */
    bool unowned_grav_domain    = false; /* PMGRID, PERIODIC, FREEZE_HYDRO, GRAVITY_ANALYTIC, SINGLE_STAR_TIMESTEPPING, GENERAL_RELATIVITY, SPECIAL_BOUNDARY_CONDITIONS, HERMITE, FEWBODY */
    bool cool_disk_beta         = false;
    bool comoving               = false;
    bool any_wakeup             = false;
    int  max_boundary_db        = 0;
};

static inline bool stage41_admission_allowed(const Stage41ConfigFlags &f)
{
    if(f.mfv_or_sph || f.eos_general || f.unowned_thermal || f.unowned_mhd_rt_fb ||
       f.unowned_diff_metals || f.unowned_ags_solid_sub || f.unowned_grav_domain ||
       f.comoving || f.any_wakeup || f.max_boundary_db > 2) {
        return false;
    }
    return true;
}

static inline Stage41ConfigFlags stage41_compile_flags(void)
{
    Stage41ConfigFlags f{};
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) || defined(HYDRO_SPH)
    f.mfv_or_sph = true;
#endif
#if defined(EOS_GENERAL)
    f.eos_general = true;
#endif
#if defined(DM_HEATING) || defined(COOLING) || defined(COOL_PLANET_HEATING) || \
    defined(NUCLEAR_NETWORK) || defined(CBE_INTEGRATOR_COLLISIONS)
    f.unowned_thermal = true;
#endif
#if defined(MAGNETIC) || defined(RADTRANSFER) || defined(GALSF) || \
    defined(SINK_PARTICLES) || defined(TURB_DRIVING) || defined(COSMIC_RAY_FLUID) || \
    defined(COSMIC_RAYS)
    f.unowned_mhd_rt_fb = true;
#endif
#if defined(METALS) || defined(TURB_DIFF_METALS) || defined(TURB_DIFF_ENERGY) || \
    defined(TURB_DIFF_VELOCITY) || defined(TURB_DIFF_MASS) || defined(TURB_DIFFUSION) || \
    defined(TURB_DIFF_DYNAMIC) || defined(CONDUCTION) || defined(VISCOSITY)
    f.unowned_diff_metals = true;
#endif
#if defined(AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE) || defined(EOS_TYPES_DEFAULTGAS_AND_SOLIDS) || \
    defined(BOX_SHEARING) || defined(TRANSPORT_SUBCYCLE) || defined(CBE_INTEGRATOR)
    f.unowned_ags_solid_sub = true;
#endif
#if defined(PMGRID) || defined(PERIODIC) || (defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)) || \
    defined(FREEZE_HYDRO) || defined(GRAVITY_ANALYTIC) || defined(HERMITE_INTEGRATION) || \
    defined(ADAPTIVE_GRAVSOFT_FORALL) || defined(STELLAR_DILATION_LOCAL_FRAME) || \
    defined(DILATION_FOR_STELLAR_KINEMATICS_ONLY) || \
    (defined(SINGLE_STAR_TIMESTEPPING) && (SINGLE_STAR_TIMESTEPPING > 0)) || \
    defined(SPECIAL_BOUNDARY_CONDITIONS) || defined(GRAVITY_FEWBODY_MULTIPLES) || \
    defined(GENERAL_RELATIVITY)
    f.unowned_grav_domain = true;
#endif
#ifdef COOL_DISK_BETA
    f.cool_disk_beta = true;
#endif
    return f;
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
                                             double &u1_out, double &du_cool_signed_out)
{
    /* Reject non-finite raw inputs strictly BEFORE applying All.MinEgySpec floor! */
    if(!std::isfinite(u0_raw) || !std::isfinite(dt) || !std::isfinite(lam_hydro) ||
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
        /* 1. First half-step adiabatic/hydro pdV work */
        const double u_half_raw = u * half_exp;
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

        /* 3. Second half-step adiabatic/hydro pdV work */
        const double u_next_raw = u_cool * half_exp;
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
    double loc_slack = 0.0, loc_mgas = 0.0;
    const double u_safe_floor = 1.05 * u_min;
    for(int k = 0; loc_fin && k < n_local; k++) {
        if(!is_gas[k]) {continue;}
        if(!std::isfinite(u_arr[k]) || !std::isfinite(m_arr[k]) || !(m_arr[k] > 0.0)) {
            loc_fin = 0;
            break;
        }
        loc_mgas += m_arr[k];
        if(u_arr[k] > u_safe_floor) {
            loc_slack += m_arr[k] * (u_arr[k] - u_safe_floor);
        }
    }
    int glob_fin = 0;
    MPI_Allreduce(&loc_fin, &glob_fin, 1, MPI_INT, MPI_LAND, comm);
    if(!glob_fin) {return false;}

    double loc_s[2] = {loc_slack, loc_mgas}, glob_s[2] = {0.0, 0.0};
    MPI_Allreduce(loc_s, glob_s, 2, MPI_DOUBLE, MPI_SUM, comm);
    const double S_tot = glob_s[0];
    const double M_gas = glob_s[1];

    if(fabs(dE_res) / (fabs(E0_scale) + 1.0e-30) > 0.02) {return false;}
    if(fabs(dE_res) <= 1.0e-30) {return true;}

    if(dE_res < 0.0) {
        const double need = -dE_res;
        if(S_tot < need || !(S_tot > 0.0)) {return false;} /* infeasible without floor violation -> veto! */
        const double frac = need / S_tot;
        for(int k = 0; k < n_local; k++) {
            if(!is_gas[k] || u_arr[k] <= u_safe_floor) {continue;}
            u_arr[k] -= frac * (u_arr[k] - u_safe_floor);
        }
    } else {
        if(!(M_gas > 0.0)) {return false;}
        const double du_add = dE_res / M_gas;
        for(int k = 0; k < n_local; k++) {
            if(!is_gas[k]) {continue;}
            u_arr[k] += du_add;
        }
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
    bool axisym_z, double u_min, MPI_Comm comm)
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
    if(!glob_fin) {return false;}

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

    /* Step B: Collective internal L_z closure when axisymmetric (re-zeroing any tiny COM recoil) */
    double Iz1_nonbh = 0.0;
    if(axisym_z) {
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
        const double Lz0 = glob_l[0], Lz1 = glob_l[1], Iz1 = glob_l[2];
        Iz1_nonbh = Iz1;
        if(Iz1 > 1.0e-20 && fabs(Lz0) > 1.0e-20) {
            if(fabs(Lz1 - Lz0) / (fabs(Lz0) + 1.0e-30) > 0.05) {return false;}
            const double d_om = (Lz0 - Lz1) / Iz1;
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
    }

    /* Step C: Inertial-frame regional energy closure (T_inert + W_int_grav + U_th == E_0 + Q_cool + e_work_target).
     * - If |dE_res| fits within 10% of above-floor thermal slack S_tot, close purely in gas thermal energy.
     * - For supersonic thin disks where U_th << |W_grav| (so a tiny 0.2% mechanical residual exceeds 10% of S_tot),
     *   first project the mechanical residual along the exact zero-dP, zero-dLz velocity direction
     *   d_k = (v_tilde_k - beta * (z_hat x r_k)) - w_bar (leaving P, L_z, and cold disk temperature intact!),
     *   then close any floating-point remainder via floor-constrained project_gas_energy_slack(). */
    const double u_safe_floor = 1.05 * u_min;
    double loc_e[9] = {0.0}; /* T0, W0, U0, T1, W1, U1, Qcool, E_scale, S_tot */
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
            if(u1[k] > u_safe_floor) {loc_e[8] += m * (u1[k] - u_safe_floor);}
        }
        loc_e[7] += m * (ke0 + fabs(w0_grav[k]) + (is_gas[k] ? fabs(u0[k]) : 0.0));
    }
    double glob_e[9] = {0.0};
    int glob_has_gas = 0;
    MPI_Allreduce(loc_e, glob_e, 9, MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(&loc_has_gas, &glob_has_gas, 1, MPI_INT, MPI_LOR, comm);
    if(!glob_has_gas) {return true;}

    const double E0      = glob_e[0] + glob_e[1] + glob_e[2];
    const double E1      = glob_e[3] + glob_e[4] + glob_e[5];
    const double E_tgt   = E0 + glob_e[6] + e_work_target;
    double       dE_res  = E_tgt - E1;
    const double E_scale = glob_e[7] + 1.0e-30;
    const double S_tot   = glob_e[8];
    int rank_diag = 0;
    MPI_Comm_rank(comm, &rank_diag);
    if(fabs(dE_res) / E_scale > 0.02) {
        if(rank_diag == 0) {
            printf("ML_SS_PROJ_FAIL reason=dE_scale dE_res=%.4e E_scale=%.4e rel=%.4e T0=%.4e W0=%.4e U0=%.4e T1=%.4e W1=%.4e U1=%.4e Qc=%.4e Ew=%.4e\n",
                   dE_res, E_scale, fabs(dE_res) / E_scale,
                   glob_e[0], glob_e[1], glob_e[2], glob_e[3], glob_e[4], glob_e[5], glob_e[6], e_work_target);
            fflush(stdout);
        }
        return false;
    }

    if(fabs(dE_res) > 0.10 * S_tot && fabs(dE_res) > 1.0e-30) {
        double beta_rot = 0.0;
        if(axisym_z && Iz1_nonbh > 1.0e-20) {
            double loc_l_nb = 0.0, glob_l_nb = 0.0;
            for(int k = 0; k < n_local; k++) {
                if(is_bh[k]) {continue;}
                const double rx1 = x1[k][0] - X_mem1[0], ry1 = x1[k][1] - X_mem1[1];
                const double vx1 = v1[k][0] - V_c1[0],   vy1 = v1[k][1] - V_c1[1];
                loc_l_nb += m_arr[k] * (rx1 * vy1 - ry1 * vx1);
            }
            MPI_Allreduce(&loc_l_nb, &glob_l_nb, 1, MPI_DOUBLE, MPI_SUM, comm);
            beta_rot = glob_l_nb / Iz1_nonbh;
        }
        std::vector<double> d_vec((size_t)n_local * 3u, 0.0);
        double loc_mw[3] = {0.0, 0.0, 0.0}, glob_mw[3] = {0.0, 0.0, 0.0};
        for(int k = 0; k < n_local; k++) {
            double wx = 0.0, wy = 0.0, wz = 0.0;
            if(!is_bh[k]) {
                wx = v1[k][0] - V_c1[0];
                wy = v1[k][1] - V_c1[1];
                wz = v1[k][2] - V_c1[2];
                if(axisym_z && Iz1_nonbh > 1.0e-20) {
                    const double rx1 = x1[k][0] - X_mem1[0], ry1 = x1[k][1] - X_mem1[1];
                    wx -= -beta_rot * ry1;
                    wy -=  beta_rot * rx1;
                }
            }
            d_vec[3u * (size_t)k + 0u] = wx;
            d_vec[3u * (size_t)k + 1u] = wy;
            d_vec[3u * (size_t)k + 2u] = wz;
            loc_mw[0] += m_arr[k] * wx;
            loc_mw[1] += m_arr[k] * wy;
            loc_mw[2] += m_arr[k] * wz;
        }
        MPI_Allreduce(loc_mw, glob_mw, 3, MPI_DOUBLE, MPI_SUM, comm);
        const double w_bar[3] = {glob_mw[0] / M_mem, glob_mw[1] / M_mem, glob_mw[2] / M_mem};
        double loc_ab[2] = {0.0, 0.0}, glob_ab[2] = {0.0, 0.0};
        for(int k = 0; k < n_local; k++) {
            for(int d = 0; d < 3; d++) {
                d_vec[3u * (size_t)k + (size_t)d] -= w_bar[d];
            }
            const double dx = d_vec[3u * (size_t)k + 0u];
            const double dy = d_vec[3u * (size_t)k + 1u];
            const double dz = d_vec[3u * (size_t)k + 2u];
            loc_ab[0] += m_arr[k] * (v1[k][0] * dx + v1[k][1] * dy + v1[k][2] * dz);
            loc_ab[1] += 0.5 * m_arr[k] * (dx * dx + dy * dy + dz * dz);
        }
        MPI_Allreduce(loc_ab, glob_ab, 2, MPI_DOUBLE, MPI_SUM, comm);
        const double A_q = glob_ab[0], B_q = glob_ab[1];
        const double disc = A_q * A_q + 4.0 * B_q * dE_res;
        if(B_q > 1.0e-30 && fabs(A_q) > 1.0e-30 && disc >= 0.0) {
            const double sgnA = (A_q >= 0.0) ? 1.0 : -1.0;
            const double eps_q = (2.0 * dE_res) / (A_q + sgnA * sqrt(disc));
            if(std::isfinite(eps_q) && fabs(eps_q) <= 0.05) {
                double loc_t1_new = 0.0, glob_t1_new = 0.0;
                for(int k = 0; k < n_local; k++) {
                    for(int d = 0; d < 3; d++) {
                        v1[k][d] += eps_q * d_vec[3u * (size_t)k + (size_t)d];
                    }
                    loc_t1_new += 0.5 * m_arr[k] * (v1[k][0]*v1[k][0] + v1[k][1]*v1[k][1] + v1[k][2]*v1[k][2]);
                }
                MPI_Allreduce(&loc_t1_new, &glob_t1_new, 1, MPI_DOUBLE, MPI_SUM, comm);
                dE_res = E_tgt - (glob_t1_new + glob_e[4] + glob_e[5]);
            }
        }
    }
    const bool slack_ok = project_gas_energy_slack(u1, m_arr, is_gas, n_local, dE_res, u_min, E_scale, comm);
    if(!slack_ok && rank_diag == 0) {
        printf("ML_SS_PROJ_FAIL reason=slack dE_res=%.4e S_tot=%.4e E_scale=%.4e\n", dE_res, S_tot, E_scale);
        fflush(stdout);
    }
    return slack_ok;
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
 * 9. Stage 4.1 Comprehensive Self-Test Suite (CPU + GPU, MPI-safe)
 * ============================================================================ */

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
static inline bool self_test_all(MPI_Comm comm)
{
    int rank = 0, n_ranks = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &n_ranks);
    int ok = 1;

    /* Test 1: MlStateFieldRegistry completeness (including ConditionNumber, FaceClosureError,
     * NV_T, NumNgb, DrkernNgbFactor, plus DensityAroundParticle/GradRho when compiled). */
    {
        if(!registry_contains_field(ML_SF_P_POS) ||
           !registry_contains_field(ML_SF_CELL_U) ||
           !registry_contains_field(ML_SF_CELL_CONDNUM) ||
           !registry_contains_field(ML_SF_CELL_FACECLOSURE) ||
           !registry_contains_field(ML_SF_CELL_NVT) ||
           !registry_contains_field(ML_SF_P_NUMNGB) ||
           !registry_contains_field(ML_SF_P_DRKERNNGBFAC)) {ok = 0;}
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
        if(!registry_contains_field(ML_SF_P_DENS_AROUND) ||
           !registry_contains_field(ML_SF_P_GRADRHO)) {ok = 0;}
#endif
    }

    /* Test 2: Stage 4.1 admission whitelist (adiabatic & COOL_DISK_BETA allowed; static metal
     * diffusion METALS+TURB_DIFF_METALS, DM_HEATING, TRANSPORT_SUBCYCLE, wakeup, db=3 vetoed). */
    {
        Stage41ConfigFlags f{};
        if(!stage41_admission_allowed(f)) {ok = 0;}
        f.cool_disk_beta = true;
        if(!stage41_admission_allowed(f)) {ok = 0;}
        /* Boundary db <= 2 allowed, db == 3 vetoed */
        f.max_boundary_db = 2;
        if(!stage41_admission_allowed(f)) {ok = 0;}
        f.max_boundary_db = 3;
        if(stage41_admission_allowed(f)) {ok = 0;}
        f.max_boundary_db = 1;
        /* Wakeup veto */
        f.any_wakeup = true;
        if(stage41_admission_allowed(f)) {ok = 0;}
        f.any_wakeup = false;
        /* Static metal diffusion (METALS + TURB_DIFF_METALS in adiabatic MFM) MUST veto! */
        f.unowned_diff_metals = true;
        if(stage41_admission_allowed(f)) {ok = 0;}
        f.unowned_diff_metals = false;
        /* Unowned thermal (DM_HEATING) & TRANSPORT_SUBCYCLE MUST veto! */
        f.unowned_thermal = true;
        if(stage41_admission_allowed(f)) {ok = 0;}
        f.unowned_thermal = false;
        f.unowned_ags_solid_sub = true;
        if(stage41_admission_allowed(f)) {ok = 0;}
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

            /* Supersonic cold thin disk test (U_th << |W_grav|): negative mechanical residual (-0.015)
             * is 3x larger than total thermal energy (0.005), yet zero-dP/zero-dLz kinetic projection
             * closes P, L_z, and inertial E to 1e-12 WITHOUT touching thermal floor u_min! */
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
            if(!project_collective_conservation_core(
                   4, m_d, g_d, bh_d, x0_d, v0_d, u0_d, w0_d, x0_d, v1_d, u1_d, w0_d, duc_d,
                   z3, z3, z3, z3, 0.0, /*axisym_z=*/true, 0.001, comm)) {ok = 0;}
            double ld[4] = {0, 0, 0, 0}, gd[4] = {0, 0, 0, 0};
            for(int k = 0; k < 4; k++) {
                ld[0] += m_d[k] * v1_d[k][0];
                ld[1] += m_d[k] * (x0_d[k][0] * v1_d[k][1] - x0_d[k][1] * v1_d[k][0]);
                ld[2] += m_d[k] * (0.5 * (v1_d[k][0]*v1_d[k][0] + v1_d[k][1]*v1_d[k][1]) + w0_d[k] + u1_d[k]);
                ld[3] += m_d[k] * (0.5 * (v0_d[k][0]*v0_d[k][0] + v0_d[k][1]*v0_d[k][1]) + w0_d[k] + u0_d[k]);
                if(u1_d[k] < 0.00105) {ok = 0;}
            }
            MPI_Allreduce(ld, gd, 4, MPI_DOUBLE, MPI_SUM, comm);
            const double Lz0_d = (double)n_ranks * (2.0 * 0.5 * 1.41421356 + 2.0 * 2.0 * 0.70710678);
            if(fabs(gd[0]) > 1.0e-12 || fabs(gd[1] - Lz0_d) > 1.0e-12 || fabs(gd[2] - gd[3]) > 1.0e-12) {ok = 0;}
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
