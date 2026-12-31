#ifndef ML_DEEP_ROLLOUT_GRAV_H
#define ML_DEEP_ROLLOUT_GRAV_H

/* Multi-Clump L1 Deep-Hierarchy Gravity Propagator.
 *
 * Implements the unified scale-free, zero-refusal multi-clump gravitational base-propagator
 * plugged into ml_whole_state_step.cc's L1 sub-window transaction:
 *   - Deterministic scale-free spatial clump partitioning (1 <= K_clump <= 16) with iterative
 *     fixed-point well-separatedness merge (d_cc' >= 2*(r_max,c + r_max,c')) and live
 *     per-microstep separation & R_31 containment guards.
 *   - Two-regime interior solvers:
 *       1. Direct tiny-N (1 <= N_c <= 512): fused single MPI_Allgatherv across all direct clumps,
 *          native cubic-spline softening + AGS_Zeta + TreePM erfc short-range cutoff, analytical
 *          pairwise Hermite jerk, and SINGLE_STAR_TIMESTEPPING binary COM/sub-cycle support.
 *       2. Multipole + Head::Potential (N_c > 512): multiplicity-4 C^2-folded cubic B-spline
 *          nodal basis (phi_tilde_0 = B_0 + B_1 + B_2, 34->32), dimensionless regular solid
 *          harmonics (adaptive l_max in {2, 4} when c/a < 0.5), addition-theorem-normalized
 *          adaptive 16-pt Gauss-Legendre K_l^harm(R_k, R_k'), analytic i=i self-force removal,
 *          exact COM-Jacobian subtraction, and full moving-source material-derivative Hermite jerk.
 *   - Exact full central second-moment inter-clump Hamiltonian (trace included) with degree-7 C^3
 *     septic smoothstep taper on [0.95*r_cut, r_cut] under PMGRID.
 *   - Operator-consistent symplectic gravitational BRIDGE split (H_grav = H_slow + H_fast,
 *     recursive up to depth 4) composed separately with shared native non-grav gas kicks and
 *     exact-inverted per-particle Boris Coriolis under BOX_SHEARING.
 */

#include <mpi.h>
#include <cstdint>
#include <cstddef>

#ifndef GIZMO_ML_STANDALONE_TEST
#include "../GIZMO_config.h"
#include "../declarations/precompiler_logic.h"
#endif
#include "ml_engine_schema_dag.h"

/* Single-Source-of-Truth gravity admission predicate. */
#if !defined(SELFGRAVITY_OFF) || defined(GRAVITY_ANALYTIC) || \
    defined(STARFORGE_GMC_TURBINIT) || defined(STARFORGE_FILAMENT_TURBINIT) || \
    defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES) || \
    defined(BOX_SHEARING) || defined(GRAIN_RDI_TESTPROBLEM) || \
    defined(GRAVITY_ANALYTIC_HARMONIC) || defined(GRAVITY_ANALYTIC_3D_KEPLER) || \
    defined(GRAVITY_ANALYTIC_3D_CUSPQ)
#define ML_ANY_GRAVITY_ACTIVE 1
#else
#define ML_ANY_GRAVITY_ACTIVE 0
#endif

namespace ml_deep_grav {

constexpr int kMaxClumps    = 16;
constexpr int kDirectMaxN   = 512;
constexpr int kNShell       = 32;
constexpr int kNRawSpline   = 34; /* 31 intervals + multiplicity-4 clamped ends -> 34 B-splines -> 32 folded */
constexpr int kNKnotVec     = 38; /* 4 + 30 + 4 = 38 clamped knots */
constexpr int kExtNShell    = 16; /* coarse conservative external potential radial B-spline basis */
constexpr int kExtNKnotVec  = kExtNShell + 6; /* 22 clamped knots (mult-4 ends -> 18 raw -> 16 folded) */
constexpr int kLMaxCap      = 4;
constexpr int kNModesL2     = 9;
constexpr int kNModesL4     = 25;
constexpr int kNCoeffMax    = kNShell * kNModesL4; /* 800 */
constexpr int kHistBinsR    = 512;
constexpr int kHistBinsEps  = 64;
constexpr int kHistTotal    = kHistBinsR + kHistBinsEps + 1; /* 577 */
constexpr int kBridgeCap    = 64;
constexpr int kBridgeMaxDep = 4;

enum GravRolloutRegime : int {
    GRAV_REGIME_NATIVE_ABORT   = 0,
    GRAV_REGIME_FALLBACK_WS_L1 = 1,
    GRAV_REGIME_DIRECT         = 2,
    GRAV_REGIME_MULTIPOLE      = 3,
    GRAV_REGIME_MIXED_CLUMPS   = 4
};

/* Immutable PM window descriptor constructed ONCE pre-find_timesteps and verified post-find_timesteps. */
struct WsPmWindowDesc {
    bool     pm_synced_at_t0 = false;
    int64_t  ti_pm_beg_new   = 0;
    int64_t  ti_pm_end_new   = 0;
    int64_t  ti_pm_nat       = 0;
    double   dtk_pm_open     = 0.0; /* get_gravkick_factor(t0, t0 + ti_pm_nat/2) iff pm_synced_at_t0 */
    bool     pm_closes_at_t1 = false;
    double   dtk_pm_close    = 0.0; /* native closing PM kick at t1 (NEVER applied inside rollout) */
};

/* Stateless native physics & cosmology callbacks supplied by ml_whole_state_step.cc (or unit harness). */
struct GravNativeHooks {
    const void *user_ctx = nullptr;

    /* Analytic gravity at (cohort_idx, pos, vel, anchor_pos, ptype, mass, t_phys) -> acc_out[3], excise_hit.
     * Note: under BOX_SHEARING, acc_out contains tidal/vertical terms ONLY; Coriolis is composed
     * separately via eval_shearing_coriolis_boris. */
    void (*eval_analytic_point)(const void *ctx, int cohort_idx,
                                const double pos[3], const double vel[3],
                                const double anchor_pos[3],
                                int ptype, double mass, double t_phys,
                                double acc_out[3], bool *excise_hit) = nullptr;

    /* Native adaptive Hermite two-body super-timestep integrator for SINGLE_STAR_TIMESTEPPING > 0
     * (matching src/gravity/binary_functions.h::odeint_super_timestep). When nullptr, the rollout
     * uses the built-in adaptive 4th-order Hermite two-body integrator with native kernel_gravity. */
    void (*eval_binary_superstep)(const void *ctx, int cohort_idx, double dt_phys,
                                  double comp_dx_io[3], double comp_dv_io[3],
                                  double drift_dx_out[3], double kick_dv_out[3]) = nullptr;

    /* Non-gravitational gas momentum delta dv_out[3] over integer-time interval [ti_a, ti_b]
     * matching kick_functions.h:425, 652-664 (HydroAccel/Rad_Accel with cf_atime*dt_hydrokick,
     * TurbAccel with dt_gravkick, mass_pred/mass_new). */
    void (*eval_nongrav_gas_kick)(const void *ctx, int cohort_idx,
                                  int64_t ti_a, int64_t ti_b,
                                  double dv_out[3]) = nullptr;

    /* Pure per-particle Boris Coriolis effective acceleration matching src/core/accel.cc:307-334.
     * If nullptr when box_shearing==true, ml_deep_rollout_grav uses the exact built-in formula. */
    void (*eval_shearing_coriolis_boris)(const double u[3], const double a_non_cor[3],
                                         double dt_phys, double omega, int phi_coord,
                                         double a_cor_out[3]) = nullptr;

    /* Cosmological / physical kick, drift, and elapsed-time interval factors.
     * cohort_idx >= 0 selects per-particle timestep dilation (e.g. DILATION_FOR_STELLAR_KINEMATICS_ONLY);
     * cohort_idx == -1 requests the undilated clump/window-global interval.
     * If nullptr, non-comoving defaults (ti_b - ti_a) * timebase_interval are used. */
    double (*get_gravkick_factor)(const void *ctx, int cohort_idx, int64_t ti_a, int64_t ti_b) = nullptr;
    double (*get_drift_factor)(const void *ctx, int cohort_idx, int64_t ti_a, int64_t ti_b)    = nullptr;
    double (*get_phys_dt)(const void *ctx, int cohort_idx, int64_t ti_a, int64_t ti_b)         = nullptr;
};

struct GravRolloutConfig {
    int64_t        ti_start          = 0;
    int64_t        ti_end            = 0;
    int64_t        dti_l1            = 0;
    int            l1_bin            = 0;
    int            max_timebins      = 40; /* TIMEBINS sentinel on empty ranks */
    double         t_phys_start      = 0.0;
    double         timebase_interval = 1.0;

    double         G                 = 1.0;
    double         BoxSize           = 0.0;
    bool           periodic          = false;
    bool           selfgravity_on    = true;
    bool           analytic_grav_on  = false;
    bool           pm_active         = false;
    double         pm_asmth          = 0.0;
    double         pm_rcut           = 0.0;
    bool           ags_active                = false;
    bool           ags_forgas                = false; /* ADAPTIVE_GRAVSOFT_FORGAS */
    int            ags_forall_mask           = 0;     /* ADAPTIVE_GRAVSOFT_FORALL bitmask (0 if off) */
    bool           ags_symmetrize_avg        = false; /* ADAPTIVE_GRAVSOFT_SYMMETRIZE_FORCE_BY_AVERAGING */
    bool           single_star_sink_dynamics = false; /* SINGLE_STAR_SINK_DYNAMICS */
    int            ags_shared_bitflag[6]     = {1, 0, 0, 0, 0, 0}; /* gravtree_ags_kernel_shared_bitflag(tp) */

    bool           box_shearing       = false;
    int            shearing_phi_coord = 1;
    double         shearing_omega     = 0.0;

    bool           hermite_active     = false;
    int            hermite_type_mask  = 0;
    bool           single_star_binary = false;

    /* Live anchor particle tracking under GRAVITY_ANALYTIC_ANCHOR_TO_PARTICLE */
    int            anchor_cohort_idx  = -1; /* >= 0 if anchor sink is inside cohort on this rank */
    double         anchor_pos0[3]     = {0.0, 0.0, 0.0};
    double         anchor_vel0[3]     = {0.0, 0.0, 0.0};

    WsPmWindowDesc pm_desc{};

    /* Optional published Head::Potential residual model lease (N_c > 512 clumps) */
    const ml_schema_dag::SchemaModelLease *pot_lease = nullptr;
    double         pot_ood_pad_frac   = 0.15;

    bool           enable_multiclump  = true;
    bool           use_spline_multipole = true; /* exact GIZMO native kernel_gravity softening in K_l^harm */
    bool           enable_conservative_ext_pot = true; /* conservative Phi_ext(r) fitted at t0 */
    int            max_clumps         = kMaxClumps;
    int            bridge_outer_cap   = kBridgeCap;
    int            bridge_max_depth   = kBridgeMaxDep;

    GravNativeHooks hooks{};

    /* Unit-test diagnostics (always false / -1 in production) */
    bool           zero_anchor_pure_self = false;
    int            inject_err_rank       = -1;
    int            inject_err_step       = -1;
};

/* Immutable t0 cohort state (length n_loc on each rank; n_loc == 0 allowed). */
struct GravRolloutInput {
    int           n_loc = 0;
    const double *x0 = nullptr, *y0 = nullptr, *z0 = nullptr;
    const double *vx0 = nullptr, *vy0 = nullptr, *vz0 = nullptr;
    const double *ax_nat0 = nullptr, *ay_nat0 = nullptr, *az_nat0 = nullptr; /* short-range GravAccel(t0) */
    const double *ax_com0 = nullptr, *ay_com0 = nullptr, *az_com0 = nullptr; /* exact native COM_GravAccel(t0), optional */
    const double *ax_pm0  = nullptr, *ay_pm0  = nullptr, *az_pm0  = nullptr; /* GravPM(t0), optional */
    const double *ax_nongrav0 = nullptr, *ay_nongrav0 = nullptr, *az_nongrav0 = nullptr; /* Hydro+Turb+Rad at t0, optional */
    const double *mass = nullptr;
    const double *mass_pred = nullptr; /* optional: nullptr -> mass */
    const double *mass_new  = nullptr; /* optional: nullptr -> mass */
    const double *soft = nullptr;      /* ForceSoftening_KernelRadius */
    const double *ags_zeta = nullptr;  /* optional */
    const int    *ptype = nullptr;     /* optional: nullptr -> type 0 */
    const int    *timebin = nullptr;   /* l1_ro_bins[a]; optional: nullptr -> cfg.l1_bin */
    const double *dt_prev_phys = nullptr; /* previous step physical dt for BOX_SHEARING t0 anchor, optional */
    const double *jerk0_x = nullptr, *jerk0_y = nullptr, *jerk0_z = nullptr; /* optional */
    const int    *super_timestep_flag = nullptr; /* optional */
    const int    *binary_partner_local_idx = nullptr; /* cohort index [0..n_loc-1] or -1 if outside cohort, optional */
    const double *comp_dx0 = nullptr, *comp_dy0 = nullptr, *comp_dz0 = nullptr; /* optional binary companion separation */
    const double *comp_dvx0 = nullptr, *comp_dvy0 = nullptr, *comp_dvz0 = nullptr; /* optional binary relative velocity */
    const double *comp_mass = nullptr; /* optional binary companion mass */
};

/* Output buffers written ONLY AFTER unconditional S5 collective err_end == 0. */
struct GravRolloutOutput {
    double *x_t1 = nullptr, *y_t1 = nullptr, *z_t1 = nullptr;
    double *v_pre_x = nullptr, *v_pre_y = nullptr, *v_pre_z = nullptr; /* exact v_base_pre_close(t1) */
    double *v_roll_x = nullptr, *v_roll_y = nullptr, *v_roll_z = nullptr;
    double *a_grav_x = nullptr, *a_grav_y = nullptr, *a_grav_z = nullptr; /* a_grav_roll(t1) incl. dt_l1 Boris if shearing */
    double *jerk_x = nullptr, *jerk_y = nullptr, *jerk_z = nullptr; /* optional (Hermite) */
    double *com_grav_x = nullptr, *com_grav_y = nullptr, *com_grav_z = nullptr; /* optional (binary COM_GravAccel) */
    double *comp_dx1 = nullptr, *comp_dy1 = nullptr, *comp_dz1 = nullptr; /* optional evolved binary comp_dx */
    double *comp_dvx1 = nullptr, *comp_dvy1 = nullptr, *comp_dvz1 = nullptr; /* optional evolved binary comp_dv */
};

struct ClumpBasisDiag {
    GravRolloutRegime regime   = GRAV_REGIME_NATIVE_ABORT;
    int               l_max    = 2;
    int               n_modes  = kNModesL2;
    double            axis_ca  = 1.0;
    int64_t           n_glob   = 0;
    double            M_tot    = 0.0;
    double            x_com0[3] = {0.0, 0.0, 0.0};
    double            r_half_0 = 0.0;
    double            eps_med  = 0.0;
    double            R_0      = 0.0;
    double            R_31     = 0.0;
};

struct GravRolloutDiag {
    GravRolloutRegime regime            = GRAV_REGIME_NATIVE_ABORT;
    int               n_clumps          = 0;
    int64_t           n_glob            = 0;
    int               b_min             = 0;
    int64_t           M_tot             = 0;
    int               bridge_depth_used = 0;
    uint64_t          r31_rejects       = 0;
    uint64_t          sep_rejects       = 0;
    uint64_t          excise_rejects    = 0;
    uint64_t          boris_det_rejects = 0;
    uint64_t          ood_rejects       = 0;
    uint64_t          anc_work_rejects  = 0;
    uint64_t          ext_pot_fits_ok   = 0;
    uint64_t          ext_pot_fits_rej  = 0;
    double            ext_pot_res_ratio = 1.0;
    double            M_tot_all         = 0.0;
    double            E_self_0          = 0.0;
    double            E_self_1          = 0.0;
    double            max_int_com_res   = 0.0;
    ClumpBasisDiag    clumps[kMaxClumps];
};

/* ---- Primary Collective Rollout Entry Point ---- */
GravRolloutRegime execute_deep_grav_rollout_collective(const GravRolloutConfig &cfg,
                                                       const GravRolloutInput &in,
                                                       GravRolloutOutput &out,
                                                       GravRolloutDiag &diag,
                                                       MPI_Comm comm);

/* ---- Exposed Mathematical Primitives (shared with standalone unit tests) ---- */

/* Build 38-element clamped knot vector T[0..37] (multiplicity 4 at R_0 and R_31) and 32 Greville
 * radii R_eff[0..31] from 32 strictly increasing radial knots R_knot[0..31] (R_0 > 0). */
void build_clamped_knot_vector(const double R_knot[kNShell],
                               double T_out[kNKnotVec],
                               double R_eff_out[kNShell]);

/* Evaluate multiplicity-4 C^2-folded cubic B-spline nodal basis phi_tilde_k(r), dphi/dr, d2phi/dr2
 * for r in [0, R_31]. Returns active knot indices idx[0..n_act-1] (n_act <= 4) with phi_tilde_0 = B_0+B_1+B_2.
 * Returns false iff r > R_31 (caller triggers clean window reject & r31_rejects++). */
bool eval_folded_c2_cubic_bspline(double r, const double T[kNKnotVec],
                                  int idx[4], double phi[4], double d1[4], double d2[4], int &n_act);

/* Diagnostic helper: returns raw B_2''(R_0^+) on the clamped knot vector T[0..37] (proving B_2''(R_0^+) != 0
 * so folding all three B_0+B_1+B_2 is strictly required for C^2 continuity at R_0). */
double eval_raw_b2_d2_at_r0(const double T[kNKnotVec]);

/* Unified nonsingular s-variable adaptive 16-pt Gauss-Legendre shell kernel K_l^harm(R_a, R_b)
 * absorbing the exact 4*pi/(2l+1) spherical-harmonic addition theorem factor for orthonormal Y_{lm}.
 * Max recursion depth 8, rel tol 1e-12; sets *converged_out = false on non-convergence. */
double compute_shell_green_kharm(int l, double Ra, double Rb, double eps_med,
                                 bool pm_active, double asmth, double rcut,
                                 bool *converged_out = nullptr);

/* Exact GIZMO native kernel_gravity softened shell kernel K_l^harm(R_a, R_b) using the compiled
 * symmetric pair softening rule (max(H_a, H_b) or averaged 0.5*(K(H_a)+K(H_b)) under AGS averaging)
 * and exact Hamiltonian TreePM screening V_soft(s)*erfc(s/(2*asmth)). */
double compute_shell_green_kharm_spline(int l, double Ra, double Rb, double H_a, double H_b,
                                        bool pm_active, double asmth, double rcut,
                                        bool *converged_out = nullptr);

/* Inter-clump screened potential V(D) and exact analytical derivatives V'(D), V''(D), V'''(D)
 * with degree-7 C^3 septic smoothstep taper on [0.95*rcut, rcut] under PMGRID. */
void eval_interclump_V_d0123(double D, double G, bool pm_active, double asmth, double rcut,
                             double &V, double &V1, double &V2, double &V3);

/* Built-in pure per-particle Boris Coriolis effective acceleration matching src/core/accel.cc:307-334. */
void shearing_sheet_coriolis_boris_accel_default(const double u[3], const double a_non_cor[3],
                                                 double dt_phys, double omega, int phi_coord,
                                                 double a_cor_out[3]);

/* Exact closed-form affine 2x2 Boris closing-kick inversion at t1 retaining affine offset b and
 * actual kick/mass factor k_eff = (mass_pred/mass_new)*dt_gravkick.
 * Returns false (det <= 1e-12 -> err_end = 1 in S5) on near-singular matrix. */
bool invert_boris_closing_kick(const double w[3],
                               const double a_grav_non_cor_roll[3],
                               const double a_nongrav_t0[3],
                               const double dv_nongrav[3],
                               double k_eff, double dt_l1_phys,
                               double omega, int phi_coord,
                               double u_out[3], double *det_out = nullptr);

} /* namespace ml_deep_grav */

#endif /* ML_DEEP_ROLLOUT_GRAV_H */
