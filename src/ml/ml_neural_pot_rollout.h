#ifndef ML_NEURAL_POT_ROLLOUT_H
#define ML_NEURAL_POT_ROLLOUT_H

#ifdef ML_NEURAL_POTENTIAL

#include <cstdint>
#include <mpi.h>

#ifndef GIZMO_ML_STANDALONE_TEST
#include "../GIZMO_config.h"
#include "../declarations/precompiler_logic.h"
#endif

/* Single-Source-of-Truth gravity admission predicates (Law 1: off ONLY when literally zero gravity exists). */
#if defined(GRAVITY_ANALYTIC) || defined(GRAVITY_ANALYTIC_HARMONIC) || \
    defined(GRAVITY_ANALYTIC_3D_KEPLER) || defined(GRAVITY_ANALYTIC_3D_CUSPQ)
#define ML_ANALYTIC_GRAVITY_ACTIVE 1
#else
#define ML_ANALYTIC_GRAVITY_ACTIVE 0
#endif

#if !defined(SELFGRAVITY_OFF) || ML_ANALYTIC_GRAVITY_ACTIVE || \
    defined(STARFORGE_GMC_TURBINIT) || defined(STARFORGE_FILAMENT_TURBINIT) || \
    defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES) || \
    defined(BOX_SHEARING) || defined(GRAIN_RDI_TESTPROBLEM)
#define ML_ANY_GRAVITY_ACTIVE 1
#else
#define ML_ANY_GRAVITY_ACTIVE 0
#endif

namespace ml_schema_dag {
struct SchemaModelLease;
}

namespace ml_neural_pot {

/* Pure on-the-fly ML Neural Potential frame bound to a published Head::Potential generation.
 * All scales are purely empirical from the active cohort at capture time (zero hardcoded scales). */
struct NeuralPotFrame {
    uint64_t generation   = 0ULL;
    double   x0[3]        = {0.0, 0.0, 0.0}; /* cohort empirical origin at t0 */
    double   v0[3]        = {0.0, 0.0, 0.0}; /* co-moving Galilean drift velocity (canonical Vel) */
    double   r0           = 1.0;             /* empirical spatial scale (acceleration-weighted geometric radius) */
    double   a0           = 1.0;             /* cohort empirical RMS acceleration scale */
    int64_t  ref_dti_ceil = 0;               /* training reference cohort timestep ceiling */
    bool     valid        = false;
};

struct RolloutHooks {
    const void *user_ctx = nullptr;
    void (*eval_nongrav_gas_kick)(const void *ctx, int cohort_idx,
                                  int64_t ti_a, int64_t ti_b,
                                  double dv_out[3]) = nullptr;
    void (*eval_shearing_coriolis_boris)(const double u[3], const double a_non_cor[3],
                                         double dt_phys, int phi_coord, double omega,
                                         double a_cor_out[3], bool *det_ok) = nullptr;
    double (*get_gravkick_factor)(const void *ctx, int cohort_idx,
                                  int64_t ti_a, int64_t ti_b) = nullptr;
    double (*get_drift_factor)(const void *ctx, int cohort_idx,
                               int64_t ti_a, int64_t ti_b) = nullptr;
    double (*get_phys_dt)(const void *ctx, int cohort_idx,
                          int64_t ti_a, int64_t ti_b) = nullptr;
    bool (*eval_binary_superstep)(const void *ctx, int cohort_idx, double dt_phys,
                                  double pos[3], double vel[3],
                                  double comp_dx[3], double comp_dv[3],
                                  double a_com_out[3]) = nullptr;
};

struct RolloutConfig {
    int64_t  ti_start   = 0;
    int64_t  ti_end     = 0;
    int64_t  dti_l1     = 0;
    int      n_substeps = 1;
    double   BoxSize    = 0.0;
    bool     periodic   = false;
    bool     pm_synced_at_t0    = false;
    double   dtk_pm_open        = 0.0;
    bool     box_shearing       = false;
    int      shearing_phi_coord = 1;
    double   shearing_omega     = 0.0;
    bool     hermite_active     = false;
    bool     single_star_binary = false;
    double   ood_pad_frac       = 0.05;
    double   max_da_t0_rms      = 0.08;
    double   max_rollout_ms     = 0.0; /* Law 2 measured-cost budget bound (0 = unbounded) */
    NeuralPotFrame frame{};
    const ml_schema_dag::SchemaModelLease *pot_lease = nullptr;
    RolloutHooks hooks{};
};

struct RolloutInput {
    int n_loc = 0;
    const double *x0 = nullptr, *y0 = nullptr, *z0 = nullptr;
    const double *vx0 = nullptr, *vy0 = nullptr, *vz0 = nullptr;
    const double *ax0 = nullptr, *ay0 = nullptr, *az0 = nullptr; /* pure short-range GravAccel at t0 */
    const double *ax_pm0 = nullptr, *ay_pm0 = nullptr, *az_pm0 = nullptr;
    const double *ax_ng0 = nullptr, *ay_ng0 = nullptr, *az_ng0 = nullptr; /* gas Hydro+Turb+Rad accel at t0 */
    const uint8_t *hermite_elig = nullptr;
    const uint8_t *has_gas = nullptr;
    const int64_t *dti_i = nullptr; /* optional per-particle native integer timestep for adaptive KDK */
    const uint8_t *super_timestep_flag = nullptr;
    const double *ax_com0 = nullptr, *ay_com0 = nullptr, *az_com0 = nullptr;
    const double *com_vx0 = nullptr, *com_vy0 = nullptr, *com_vz0 = nullptr;
    const double *comp_dx0 = nullptr, *comp_dy0 = nullptr, *comp_dz0 = nullptr;
    const double *comp_dvx0 = nullptr, *comp_dvy0 = nullptr, *comp_dvz0 = nullptr;
    const double *comp_mass_frac = nullptr; /* comp_Mass / (Mass + comp_Mass) */
};

struct RolloutOutput {
    double *x_t1 = nullptr, *y_t1 = nullptr, *z_t1 = nullptr;
    double *v_pre_x = nullptr, *v_pre_y = nullptr, *v_pre_z = nullptr;
    double *v_roll_x = nullptr, *v_roll_y = nullptr, *v_roll_z = nullptr;
    double *a_grav_x = nullptr, *a_grav_y = nullptr, *a_grav_z = nullptr;
    double  *dtk_excess = nullptr; /* dtk_macro - dtk_sub_i for KDK closing-kick correction */
    int64_t *dti_sub    = nullptr; /* exact fine integer substep length for closing-kick correction */
    double *jerk_x = nullptr, *jerk_y = nullptr, *jerk_z = nullptr;
    double *com_grav_x = nullptr, *com_grav_y = nullptr, *com_grav_z = nullptr;
    double *comp_dx1 = nullptr, *comp_dy1 = nullptr, *comp_dz1 = nullptr;
    double *comp_dvx1 = nullptr, *comp_dvy1 = nullptr, *comp_dvz1 = nullptr;
};

struct RolloutDiag {
    uint64_t ood_rejects          = 0ULL;
    uint64_t nonfinite_rejects    = 0ULL;
    uint64_t boris_det_rejects    = 0ULL;
    bool     da_t0_measured       = false;
    bool     da_t0_rejected       = false;
    bool     budget_deferred      = false;
    bool     budget_precheck      = false;
    bool     substep_unrepresentable = false;
    int64_t  launches_planned     = 0;
    double   da_t0_rms            = 0.0; /* RMS |a_theta(x0) - a_nat(x0)| / |a_nat(x0)| */
};

/* Pure on-the-fly ML symplectic KDK / Hermite rollout calling ONLY Head::Potential
 * (eval_potential_batch_device). Returns true on globally valid rollout with 0 OOD,
 * 0 non-finite, and live t0 force agreement within cfg.max_da_t0_rms; leaves out untouched on false. */
bool execute_neural_pot_rollout_collective(const RolloutConfig &cfg,
                                           const RolloutInput &in,
                                           RolloutOutput &out,
                                           RolloutDiag &diag,
                                           MPI_Comm comm);

void release_workspace(void);

} /* namespace ml_neural_pot */

#endif /* ML_NEURAL_POTENTIAL */
#endif /* ML_NEURAL_POT_ROLLOUT_H */
