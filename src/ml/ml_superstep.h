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
#include "ml_boundary_ledger.h"
#endif

constexpr int ML_SS_MAX_REGIONS     = 4;
constexpr int ML_SS_SPLINE_KNOTS    = 20;
constexpr int ML_SS_QUAD_KNOTS      = 4;
constexpr int ML_SS_USER_AUX_COUNT  = 64;
constexpr int ML_SS_MAX_JUMP_DEF    = 25;

/* Mode B COM recoil accumulator (general cross-boundary flux/source/topology
 * accounting lives in src/ml/ml_boundary_ledger.{h,cc}; state-field reflection
 * and capture/restore live in src/ml/ml_state_registry.{h,cc}). */
struct MlSsComRecoilLedger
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
/* Cross-cut pairwise MFM momentum & total-energy flux accumulator view (0 bytes in P/CellP;
 * ml_cc_pe == nullptr when no continuous-cut gas window is open -> 1-branch bypass). */
struct MlCrossCutKey {
    uint64_t id;
    uint64_t child;
    uint64_t gen;
};

struct MlCrossCutFluxView {
    const MlCrossCutKey *keys;        /* sorted global core member keys (shared/UVM) */
    int                  n_keys;
    double               xc[3];       /* open core center */
    double               rb2;         /* fast spatial prefilter radius^2 */
    double              *pe_accum;    /* 4 doubles [dp_x, dp_y, dp_z, dE] (shared/UVM), nullptr if idle */
    double              *rad_e_accum; /* N_RT_FREQ_BINS doubles [dE_rad_band] (shared/UVM), nullptr if idle/!RT */
    int                  n_rad_bins;
    double              *mhd_b_accum; /* 4 doubles [dVB_x, dVB_y, dVB_z, dPhi] (shared/UVM), nullptr if idle/!MAGNETIC */
    double              *cr_e_accum;      /* N_CR_PARTICLE_BINS doubles [dE_cr_bin] (shared/UVM), nullptr if idle/!CR */
    double              *cr_n_accum;      /* N_CR_PARTICLE_BINS doubles [dN_cr_bin] (shared/UVM), nullptr if idle/!SPECTRUM */
    double              *cr_cell_e_accum; /* [cr_cell_cap * n_cr_bins] per-key boundary cell energy credits (UVM), optional */
    double              *cr_cell_n_accum; /* [cr_cell_cap * n_cr_bins] per-key boundary cell number credits (UVM), optional */
    int                  n_cr_bins;
    int                  cr_cell_cap;
    /* CoreFlow face-resolved cross-boundary MFM force & torque accumulators (strictly 1 endpoint in pocket!) */
    const MlCrossCutKey *cf_keys;      /* concatenated sorted keys across up to 4 CoreFlow pockets (shared/UVM) */
    const int           *cf_key_off;   /* 5 ints [off_0..off_4] (shared/UVM) */
    const double        *cf_xc;        /* 4*3 doubles [xc0,xc1,xc2] measurement center per pocket (shared/UVM) */
    double              *cf_ft_accum;  /* 4*6 doubles [Fx,Fy,Fz,taux,tauy,tauz] per pocket (shared/UVM) */
    double               cf_box_L[3];  /* >0 periodic wrap length per axis for lever arm (0 = non-periodic) */
    int                  cf_n_pockets; /* 0..4 active CoreFlow face-tracked pockets (0 when idle -> 1-branch bypass) */
};

enum MlSsEventKind : int {
    ML_SS_EVENT_MECH_FB      = 1,
    ML_SS_EVENT_STARFORM     = 2,
    ML_SS_EVENT_SINK_SWALLOW = 3,
    ML_SS_EVENT_RT_INJECT    = 4,
    ML_SS_EVENT_MERGE_SPLIT  = 5,
    ML_SS_EVENT_LOCAL_FB     = 6,
    ML_SS_EVENT_SINK_SPAWN   = 7
};

#ifdef KOKKOS_INLINE_FUNCTION
KOKKOS_INLINE_FUNCTION
#else
inline
#endif
int ml_ss_crosscut_key_find(const MlCrossCutKey *keys, int n_keys,
                            uint64_t id, uint64_t child, uint64_t gen)
{
    int lo = 0, hi = n_keys;
    while(lo < hi) {
        const int mid = lo + ((hi - lo) >> 1);
        const MlCrossCutKey &k = keys[mid];
        if(k.id < id || (k.id == id && (k.child < child || (k.child == child && k.gen < gen)))) {
            lo = mid + 1;
        } else if(k.id == id && k.child == child && k.gen == gen) {
            return mid;
        } else {
            hi = mid;
        }
    }
    return -1;
}

#ifdef KOKKOS_INLINE_FUNCTION
KOKKOS_INLINE_FUNCTION
#else
inline
#endif
bool ml_ss_crosscut_key_hit(const MlCrossCutKey *keys, int n_keys,
                            uint64_t id, uint64_t child, uint64_t gen)
{
    return ml_ss_crosscut_key_find(keys, n_keys, id, child, gen) >= 0;
}

/* Precompute per-active pocket membership bitmask ONCE in load_active() so non-pocket cells
 * pay ZERO binary searches and ZERO shared-memory reads inside the hot neighbor pair loop!
 * Uses O(1) sorted-ID range fast-reject [k_min.id, k_max.id] before binary search. */
#ifdef KOKKOS_INLINE_FUNCTION
KOKKOS_INLINE_FUNCTION
#else
inline
#endif
uint32_t ml_ss_cf_active_pocket_mask(const MlCrossCutFluxView &v,
                                     uint64_t aid, uint64_t ach, uint64_t agen)
{
    if(v.cf_n_pockets <= 0 || v.cf_keys == nullptr || v.cf_key_off == nullptr) {return 0u;}
    uint32_t mask = 0u;
    const int np = (v.cf_n_pockets < 32) ? v.cf_n_pockets : 32;
    for(int p = 0; p < np; p++) {
        const int off = v.cf_key_off[p];
        const int n_p = v.cf_key_off[p + 1] - off;
        if(n_p <= 0) {continue;}
        const MlCrossCutKey *kp = v.cf_keys + off;
        if(aid < kp[0].id || aid > kp[n_p - 1].id) {continue;}
        if(ml_ss_crosscut_key_hit(kp, n_p, aid, ach, agen)) {
            mask |= (1u << p);
        }
    }
    return mask;
}

/* Given an active cell ALREADY confirmed inside pocket p (via ml_ss_cf_active_pocket_mask),
 * test whether neighbor (nid, nch, ngen) lies OUTSIDE pocket p and compute its periodic-wrapped
 * lever arm around pocket p's reference center (BOX_SHEARING is compile-time vetoed in
 * ml_superstep_mp.h:104 so axis-aligned periodic wrapping is exact for all admitted builds). */
#ifdef KOKKOS_INLINE_FUNCTION
KOKKOS_INLINE_FUNCTION
#else
inline
#endif
bool ml_ss_cf_face_match_nbr(const MlCrossCutFluxView &v, int p,
                             double ax, double ay, double az,
                             uint64_t nid, uint64_t nch, uint64_t ngen,
                             double &rx_out, double &ry_out, double &rz_out)
{
    if(p < 0 || p >= v.cf_n_pockets || v.cf_keys == nullptr || v.cf_key_off == nullptr ||
       v.cf_xc == nullptr || v.cf_ft_accum == nullptr) {return false;}
    const int off = v.cf_key_off[p];
    const int n_p = v.cf_key_off[p + 1] - off;
    if(n_p <= 0) {return false;}
    const MlCrossCutKey *kp = v.cf_keys + off;
    if(nid >= kp[0].id && nid <= kp[n_p - 1].id &&
       ml_ss_crosscut_key_hit(kp, n_p, nid, nch, ngen)) {return false;}
    double rx = ax - v.cf_xc[p * 3 + 0];
    double ry = ay - v.cf_xc[p * 3 + 1];
    double rz = az - v.cf_xc[p * 3 + 2];
    if(v.cf_box_L[0] > 0.0) {if(rx > 0.5*v.cf_box_L[0]) rx -= v.cf_box_L[0]; else if(rx < -0.5*v.cf_box_L[0]) rx += v.cf_box_L[0];}
    if(v.cf_box_L[1] > 0.0) {if(ry > 0.5*v.cf_box_L[1]) ry -= v.cf_box_L[1]; else if(ry < -0.5*v.cf_box_L[1]) ry += v.cf_box_L[1];}
    if(v.cf_box_L[2] > 0.0) {if(rz > 0.5*v.cf_box_L[2]) rz -= v.cf_box_L[2]; else if(rz < -0.5*v.cf_box_L[2]) rz += v.cf_box_L[2];}
    rx_out = rx; ry_out = ry; rz_out = rz;
    return true;
}

/* Convenience wrapper testing both active-in-p and neighbor-outside-p in one call (used by unit tests). */
#ifdef KOKKOS_INLINE_FUNCTION
KOKKOS_INLINE_FUNCTION
#else
inline
#endif
bool ml_ss_cf_face_match_one(const MlCrossCutFluxView &v, int p,
                             double ax, double ay, double az,
                             uint64_t aid, uint64_t ach, uint64_t agen,
                             uint64_t nid, uint64_t nch, uint64_t ngen,
                             double &rx_out, double &ry_out, double &rz_out)
{
    if(p < 0 || p >= 32) {return false;}
    if((ml_ss_cf_active_pocket_mask(v, aid, ach, agen) & (1u << p)) == 0u) {return false;}
    return ml_ss_cf_face_match_nbr(v, p, ax, ay, az, nid, nch, ngen, rx_out, ry_out, rz_out);
}

bool ml_superstep_has_cooling_suppression(void);
bool ml_superstep_is_cooling_suppressed(int i);
bool ml_superstep_has_mg_member_fence(void);
bool ml_superstep_is_mg_fenced_gas_cell(int i);
void ml_superstep_note_native_betacool_dq(double dq_loc);
void ml_superstep_harvest_metal_exchange(const int *touched, int n_touched);
MlCrossCutFluxView ml_superstep_get_crosscut_flux_view(void);
void ml_superstep_harvest_crosscut_hydro_flux(void);
void ml_superstep_intercept_core_wakeups(void);
void ml_superstep_handle_unexpected_wakeup(int idx_p);
void ml_superstep_clear_closing_suppression(void);
void ml_superstep_before_opening_kick(void);
void ml_superstep_arm_drift_after_opening_kick(void);
void ml_superstep_before_closing_kick(void);
void ml_superstep_capture_pre_cool_hydro(void);
void ml_superstep_before_discrete_event(int event_kind);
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
void ml_superstep_on_tree_step(int tree_rebuilt);
void ml_superstep_after_gravity_before_closing_kick(void);
/* Exact analytic global suprema for softened gravity kernels |a_ij| <= C_kern * G * m / h^2 (SSOT). */
static inline constexpr double ss_grav_kernel_peak_ceiling_for(int kf)
{
    switch(kf) {
        case 1: return 1.34; /* Linear ramp exact global sup = 1.333333 < 1.34 */
        case 2: return 2.02; /* Quadratic exact global sup = 2.010019 < 2.02 */
        case 3: return 2.64; /* Cubic spline exact global sup = 2.63126613 at u*=0.41415532 < 2.64 */
        case 4: return 3.27; /* Quartic spline exact global sup = 3.268506 < 3.27 */
        case 5: return 3.92; /* Quintic spline exact global sup = 3.910746 < 3.92 */
        case 6: return 2.99; /* Wendland C2 exact global sup = 2.980085 < 2.99 */
        case 7: return 3.95; /* Wendland C4 exact global sup = 3.943027 < 3.95 */
        case 9: return 4.91; /* Wendland C6 exact global sup = 4.904402 < 4.91 */
        default: return 8.0; /* Conservative ceiling for any other kernel */
    }
}

static inline constexpr double ss_grav_kernel_peak_ceiling(void)
{
#if defined(KERNEL_FUNCTION)
    return ss_grav_kernel_peak_ceiling_for(KERNEL_FUNCTION);
#else
    return ss_grav_kernel_peak_ceiling_for(3);
#endif
}

bool ml_superstep_is_window_open(void);
bool ml_superstep_is_primary_window_open(void);
void ml_superstep_set_drain_for_restart(bool drain);
bool ml_superstep_has_cf_closing_at(int64_t ti_target);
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
void ml_superstep_before_local_rearrange(void);
void ml_superstep_after_local_rearrange(void);
void ml_superstep_note_rearrange_dst(int slot);
void ml_superstep_note_rearrange_overflow(void);
void ml_superstep_note_global_timebin_counts(const long long *tot_count, const long long *tot_count_gas, int n_bins);
/* Fail-closed diagnostic limiter census + Stage 4A Phase-2 post-assign selective promotion. */
bool ml_superstep_s4a_census_enabled(void);
bool ml_superstep_s4a_census_acquire_dev_bufs(int n_steps, double **d_uncov_out, uint8_t **d_uid_out);
void ml_superstep_s4a_patch_dev_fallbacks(int n_fb, const int *h_act_k, const double *h_uncov, const uint8_t *h_uid);
void ml_superstep_s4a_record_census(int n_steps, bool on_device,
                                    const double *d_uncov, const uint8_t *d_uid,
                                    const double *h_uncov, const uint8_t *h_uid);
void ml_superstep_post_assign_dist_vote(int n_steps, bool on_device, double dt_displacement,
                                        const double *d_uncov, const double *h_uncov);
void ml_superstep_on_dist_live_wakeup(int i);
void ml_superstep_finalize(void);

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool ml_superstep_self_test_all(MPI_Comm comm);
int  ml_superstep_self_test_maybe_inject_gravtree_repair(int build_status);
#endif
#endif /* ML_SUPERSTEP */

#endif /* GIZMO_ML_SUPERSTEP_H */
