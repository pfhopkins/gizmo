/* ============================================================================
 * GIZMO-ML Epoch 3: Idealized N-Body Deep-Hierarchy Super-Stepping Adapter
 * (`ML_SUPERSTEP`) built natively on Engine 1 (`ml_engine`) + Engine 2
 * (`ml_deploy_engine`), with zero `particle_data` bytes and a clean Epoch 4
 * multiphysics seam.
 *
 * Modes (`MLSuperstepMode`):
 *   0 = Native GIZMO (off)
 *   1 = Engine 1 + Engine 2 Neural Super-Stepper (`ss_pot_3d` + `ss_torus_map` + `ss_secular_3d`)
 *   2 = Classical KDK Control (`ss_classical_field` through Engine 2)
 *   3 = Classical Fast Map Control (Exact Analytic Kepler on Rung 1a / 1D Quadrature on 1b/2)
 * ============================================================================ */

#ifndef GIZMO_ML_SUPERSTEP_H
#define GIZMO_ML_SUPERSTEP_H

#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <mpi.h>

#ifdef ML_NEURAL_POTENTIAL
#include "ml_engine.h"
#include "ml_deploy_engine.h"
#endif

constexpr int ML_SS_MAX_REGIONS     = 4;
constexpr int ML_SS_SPLINE_KNOTS    = 20;
constexpr int ML_SS_QUAD_KNOTS      = 4;
constexpr int ML_SS_USER_AUX_COUNT  = 64;
constexpr int ML_SS_MAX_JUMP_DEF    = 25;

/* ============================================================================
 * Minimal Epoch 4 Multiphysics Seam (Reserved Metadata & Conservation Ledger)
 * ============================================================================ */

enum MlStateStorageKind : int {
    ML_STATE_STORAGE_PARTICLE = 0, /* P[] */
    ML_STATE_STORAGE_CELL     = 1  /* CellP[] */
};

enum MlStateFieldRole : int {
    ML_STATE_ROLE_PRIMARY_CONSERVED = 0,
    ML_STATE_ROLE_DERIVED_REBUILD   = 1
};

enum MlStateScalingKind : int {
    ML_STATE_SCALING_EXTENSIVE = 0,
    ML_STATE_SCALING_INTENSIVE = 1
};

enum MlStateTimeCenter : int {
    ML_STATE_CENTER_START = 0,
    ML_STATE_CENTER_MID   = 1,
    ML_STATE_CENTER_END   = 2
};

struct MlStateFieldDesc
{
    int    field_id;
    int    storage;     /* MlStateStorageKind */
    int    role;        /* MlStateFieldRole */
    int    scaling;     /* MlStateScalingKind */
    int    time_center; /* MlStateTimeCenter */
    double unit_scale;
};

/* Signed extensive boundary exchange ledger committed/consumed/rolled-back exact-once via Engine 2. */
struct MlBoundaryExchangeLedger
{
    int      region_id;
    uint64_t txn_id;
    int64_t  ti_open;
    int64_t  ti_close;
    int64_t  ti_last_rec;
    int      owner_rank;
    int      consumed;
    double   dM;
    double   dP[3];
    double   dX_rec[3];
    double   dL[3];
    double   dE_tot;
    double   dE_therm;
    double   dMetals_sum;
    double   dRadE_sum;
};

/* ============================================================================
 * Lossless Finite 64-bit Identity Encoding (Two Exact 32-bit Integer Doubles)
 * ============================================================================ */

static inline void ml_ss_encode_u64_pair(uint64_t w, double &lo_out, double &hi_out)
{
    lo_out = (double)(w & 0xFFFFFFFFULL);
    hi_out = (double)(w >> 32);
}

static inline bool ml_ss_decode_u64_pair(double lo_in, double hi_in, uint64_t &w_out)
{
    if(!isfinite(lo_in) || !isfinite(hi_in)) {return false;}
    if(lo_in < 0.0 || lo_in > 4294967295.0 || hi_in < 0.0 || hi_in > 4294967295.0) {return false;}
    const double lo_r = floor(lo_in + 0.5);
    const double hi_r = floor(hi_in + 0.5);
    if(fabs(lo_in - lo_r) > 1.0e-9 || fabs(hi_in - hi_r) > 1.0e-9) {return false;}
    w_out = ((uint64_t)((uint32_t)hi_r) << 32) | (uint64_t)((uint32_t)lo_r);
    return true;
}

#ifdef ML_NEURAL_POTENTIAL
static inline void ml_ss_encode_identity(const MlModelIdentity &id, double dst[6])
{
    ml_ss_encode_u64_pair(id.generation,     dst[0], dst[1]);
    ml_ss_encode_u64_pair(id.topology_epoch, dst[2], dst[3]);
    ml_ss_encode_u64_pair(id.content_hash,   dst[4], dst[5]);
}

static inline bool ml_ss_decode_identity(const double src[6], MlModelIdentity &id_out)
{
    uint64_t g = 0, t = 0, h = 0;
    if(!ml_ss_decode_u64_pair(src[0], src[1], g)) {return false;}
    if(!ml_ss_decode_u64_pair(src[2], src[3], t)) {return false;}
    if(!ml_ss_decode_u64_pair(src[4], src[5], h)) {return false;}
    id_out.generation     = g;
    id_out.topology_epoch = t;
    id_out.content_hash   = h;
    return true;
}

/* Exact physical acceleration magnitude bound F_max >= sup ||grad_x Phi_theta(x)||_2
 * directly through a finalized MlArchSpec + physical transform (A_coord, phi_scale). */
static inline double ml_ss_compute_network_force_bound(const MlArchSpec &arch,
                                                       const double *params,
                                                       const double A_coord[3][3],
                                                       double phi_scale)
{
    if(!params || !isfinite(phi_scale)) {return 1.0e300;}
    double a_frob2 = 0.0;
    for(int i = 0; i < 3; i++) {
        for(int j = 0; j < 3; j++) {
            if(!isfinite(A_coord[i][j])) {return 1.0e300;}
            a_frob2 += A_coord[i][j] * A_coord[i][j];
        }
    }
    double prod = fabs(phi_scale) * sqrt(a_frob2);
    for(int l = 0; l < arch.n_layers; l++) {
        const MlLayerDesc &L = arch.layers[l];
        if(L.kind == ML_LAYER_DENSE || L.kind == ML_LAYER_RESIDUAL) {
            const double *W = params + L.param_offset;
            const int nw = L.out_dim * L.in_dim;
            double wf2 = 0.0;
            for(int k = 0; k < nw; k++) {
                if(!isfinite(W[k])) {return 1.0e300;}
                wf2 += W[k] * W[k];
            }
            double c_act = 1.0;
            if(L.act_kind == ML_ACT_SILU)      {c_act = 1.10;}
            else if(L.act_kind == ML_ACT_GELU_TANH) {c_act = 1.13;}
            const double layer_lip = c_act * sqrt(wf2) + ((L.kind == ML_LAYER_RESIDUAL) ? 1.0 : 0.0);
            prod *= layer_lip;
        }
    }
    return isfinite(prod) ? prod : 1.0e300;
}
#endif

/* ============================================================================
 * Deterministic Natural Cubic Spline in u = ln(r) with C^1 Quadratic Core Splice
 * and Exact Analytic Global Minimum Over [0, R_cut]
 * ============================================================================ */

struct MlSsMonopoleSpline
{
    double M_c   = 0.0;   /* central point-mass/Plummer core GM_c (subtracted before splining residual!) */
    double eps_c = 0.0;   /* central core softening (0 for exact Kepler point mass) */
    double r_min = 1.0e-3;
    double r_max = 1.0;
    double u_min = -6.907755278982137;
    double u_max = 0.0;
    double du    = 1.0;
    double y[ML_SS_SPLINE_KNOTS] = {};
    double m[ML_SS_SPLINE_KNOTS] = {}; /* second derivatives wrt u at knots (natural: m[0]=m[K-1]=0) */
    double phi_rmin_dr = 0.0;          /* dPhi_res/dr at r = r_min+ */
    double core_phi0   = 0.0;          /* Phi_res(0) under C^1 even-quadratic splice on [0, r_min] */
    double core_c0     = 0.0;          /* Phi_res'(r_min) / r_min */
    double ext_A       = 0.0;          /* C^2 shifted-pole exterior tail -A/(r+B) for r > r_max */
    double ext_B       = 0.0;
    int    valid       = 0;
};

bool   ml_ss_spline_build(double r_min, double r_max, const double phi_knots[ML_SS_SPLINE_KNOTS], MlSsMonopoleSpline &out);
bool   ml_ss_spline_build_ex(double M_c, double eps_c, double r_min, double r_max,
                             const double phi_res_knots[ML_SS_SPLINE_KNOTS], MlSsMonopoleSpline &out);
void   ml_ss_spline_eval_d012(const MlSsMonopoleSpline &sp, double r, double &phi_out, double &dphi_dr_out, double &d2phi_dr2_out);
double ml_ss_spline_global_min(const MlSsMonopoleSpline &sp, double r_cut);

/* Exact 3D universal Kepler propagator (Mode 3 reference & oracle on Rung 1a). */
bool   ml_ss_kepler_propagate_3d(double gm, const double r0[3], const double v0[3], double dt,
                                 double r1[3], double v1[3]);

/* ============================================================================
 * GIZMO Runtime Parameter & Lifecycle Hooks (Zero particle_data Bytes)
 * ============================================================================ */

extern int g_ml_superstep_mode_param;
extern int g_ml_superstep_max_jump_param;

#ifdef ML_SUPERSTEP
void ml_superstep_set_params(int mode, int max_jump_bins);
int  ml_superstep_get_mode(void);
bool ml_superstep_register_operators(MPI_Comm comm);
bool ml_superstep_register_deploy_regions(MPI_Comm comm);
void ml_superstep_preflight_bytes(long long *dev_bytes, long long *pin_bytes);

/* Two-pass find_timesteps() integration:
 *  - ml_superstep_should_vote_this_step(): O(1) fast gate before Pass-1 staging (0 allocs / 0 MPI on tiny-N).
 *  - ml_superstep_pre_timestep_layout(): completes required particle layout BEFORE Pass-1 candidate scan.
 *  - ml_superstep_prepare_and_vote(): strictly read-only on P[] layout after Pass 1 computes native_bins[]. */
bool ml_superstep_should_vote_this_step(void);
void ml_superstep_pre_timestep_layout(void);
void ml_superstep_prepare_and_vote(const int *native_bins, int n_act);
int  ml_superstep_maybe_promote_bin(int i, int native_bin);

/* Kick suppression & drift arming (CPU + GPU parity; Stage 4.1 adds hydro kick & cooling suppression). */
bool ml_superstep_has_kick_suppression(int mode);
bool ml_superstep_is_kick_suppressed(int i, int mode);
bool ml_superstep_is_hydro_kick_suppressed(int i, int mode);
bool ml_superstep_is_cooling_suppressed(int i);
void ml_superstep_note_native_betacool_dq(double dq_loc);
void ml_superstep_clear_closing_suppression(void);
void ml_superstep_before_opening_kick(void);
void ml_superstep_arm_drift_after_opening_kick(void);
void ml_superstep_before_closing_kick(void);
void ml_superstep_end_of_step(void);

/* Stage 4.1 Layer-B density trial-radius & pre/post-density separation hooks (0 overhead when inactive). */
bool ml_superstep_needs_density_trial_radii(void);
void ml_superstep_record_density_trial_radii(const int *active_idx, const double *max_trial_h, int n_active);
bool ml_superstep_before_density_check(void);
bool ml_superstep_after_density_check(void);

/* Stage 4.1 refinement hooks preserving native merge_and_split_particles() across Phase (b1) recovery. */
void ml_superstep_on_particle_split(uint64_t old_id, uint64_t old_ch, uint64_t old_gn,
                                    uint64_t new_p_id, uint64_t new_p_ch, uint64_t new_p_gn,
                                    uint64_t child_id, uint64_t child_ch, uint64_t child_gn);
void ml_superstep_on_particle_merge(uint64_t id_i, uint64_t ch_i, uint64_t gn_i,
                                    uint64_t id_j, uint64_t ch_j, uint64_t gn_j,
                                    uint64_t surv_id, uint64_t surv_ch, uint64_t surv_gn);

/* Endpoint close & intermediate Mode B sub-sync polling (Pre-Kick Tier-2 & Phase E2 close). */
void ml_superstep_close_due_windows(void);
void ml_superstep_after_gravity_before_closing_kick(void);
bool ml_superstep_is_window_open(void);
bool ml_superstep_is_inflight_member(int i);

/* Mode B 5-path tree-only source mask (NEVER modifies P[i].Mass; NULL/false when inactive). */
bool           ml_superstep_is_modeb_active(void);
bool           ml_superstep_tree_source_excluded(int i);
const uint8_t *ml_superstep_tree_source_mask_device(void);
bool           ml_superstep_skip_rearrange_in_gravtree(void);
bool           ml_superstep_force_fresh_grav_walk(void);

/* Domain decomposition, snapshot write & shutdown hooks. */
void ml_superstep_before_domain_decomp(uint64_t next_topo_epoch);
bool ml_superstep_handle_gravtree_recovery(int build_status, uint64_t next_topo_epoch);
void ml_superstep_after_domain_decomp(void);
void ml_superstep_before_snapshot_write(void);
void ml_superstep_after_snapshot_write(void);
void ml_superstep_finalize(void);

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool ml_superstep_self_test_all(MPI_Comm comm);
int  ml_superstep_self_test_maybe_inject_gravtree_repair(int build_status);
#endif
#endif /* ML_SUPERSTEP */

#endif /* GIZMO_ML_SUPERSTEP_H */
