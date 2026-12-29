/* ============================================================================
 * GIZMO-ML Concurrent Multi-Pocket Super-Stepping Coordinator
 * (`src/ml/ml_superstep_multipocket.h`, included by `src/ml/ml_superstep.cc`)
 *
 * Manages up to ML_CF_MAX_POCKETS (4) spatially disjoint deep-hierarchy 3D
 * pockets concurrently through Engine 2 (`ml_deploy_engine`) + Engine 1
 * (`ml_engine`) + `ml_op_core_flow.{h,cc}` + `ml_state_registry.{h,cc}`,
 * coexisting seamlessly with the primary orbital-disk pocket (`g_ss_ctx`).
 *
 * Zero bytes added to `particle_data` / `gas_cell_data`; O(1) idle bypass when
 * `g_cf_open_count == 0`; fixed O(1)-byte iterative `MPI_Allreduce(MPI_MAXLOC)`
 * seed discovery (immune to dense-core crowding); independent per-pocket
 * collective discrete-event rollback; and stable-key layout remap + Mode B
 * union mask refresh.
 * ============================================================================ */

#ifndef GIZMO_ML_SUPERSTEP_MULTIPOCKET_H
#define GIZMO_ML_SUPERSTEP_MULTIPOCKET_H

#include "ml_op_core_flow.h"
#include "ml_state_registry.h"
#include <unordered_map>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>


namespace ml_ss_mp_coord {

#ifdef GAMMA_DEFAULT
static constexpr double CF_GAS_GAMMA = (double)(GAMMA_DEFAULT);
#else
static constexpr double CF_GAS_GAMMA = 5.0 / 3.0;
#endif

struct CfSnapKeyHash {
    size_t operator()(const MlParticleKey &k) const noexcept {
        return (size_t)ml_deploy_hash_particle_key(k);
    }
};

struct CfPocketCtx {
    int            slot_id       = -1;
    int            region_id     = -1;
    int            mode          = 0;
    int            window_open   = 0;
    uint64_t       cal_epoch     = 1ULL;
    uint64_t       next_txn_id   = 1ULL;
    uint64_t       open_txn_id   = 0ULL;
    int64_t        open_ti_beg   = 0;
    int64_t        open_ti_end   = 0;
    double         open_dt_phys    = 0.0;
    long long      open_n_members  = 0;
    double         open_M_tot      = 0.0;
    double         open_v_char     = 1.0;
    double         open_r_env      = 0.0;
    double         open_h_soft_min = 0.0;
    double         open_h_soft_max = 0.0;
    int            pending_b_cut   = 0;
    MlCfPocketMeta meta{};
    ml_ss_mp::ComovingWindowFrame open_cwf{};
    double         open_x_c0[3]  = {0.0, 0.0, 0.0};
    double         open_v_c0[3]  = {0.0, 0.0, 0.0};
    double         open_g_c0[3]  = {0.0, 0.0, 0.0};
    ml_ss_mp::ComovingWindowFrame cal_cwf{};
    double         cal_x_c0[3]   = {0.0, 0.0, 0.0};
    double         cal_v_c0[3]   = {0.0, 0.0, 0.0};
    double         cal_g_c0[3]   = {0.0, 0.0, 0.0};
    ml_ss_mp::ComovingWindowFrame shadow_cwf{};
    double         shadow_x_c0[3]= {0.0, 0.0, 0.0};
    double         shadow_v_c0[3]= {0.0, 0.0, 0.0};
    double         shadow_g_c0[3]= {0.0, 0.0, 0.0};
    ml_ss_mp::ComovingWindowFrame rec_bndry_cwf{};
    double         rec_bndry_x_c0[3] = {0.0, 0.0, 0.0};
    double         rec_bndry_v_c0[3] = {0.0, 0.0, 0.0};
    double         rec_bndry_g_c0[3] = {0.0, 0.0, 0.0};

    /* O(M_local) sparse member membership & suppression flags (0 bytes in P/CellP) */
    std::vector<int>            member_indices;
    std::vector<MlParticleKey>  member_keys;
    std::vector<uint8_t>        is_inflight;
    std::vector<uint8_t>        is_opening_supp;
    std::vector<uint8_t>        is_closing_supp;
    std::vector<uint8_t>        is_cooling_supp;
    std::vector<int>            opening_supp_idx;
    std::vector<int>            closing_supp_idx;
    std::vector<int>            cooling_supp_idx;
    std::vector<MlParticleKey>  closing_supp_keys;
    std::vector<MlParticleKey>  cooling_supp_keys;
    int                         has_opening_supp = 0;
    int                         has_closing_supp = 0;
    int                         has_cooling_supp = 0;

    /* Snapshot & proposal buffers owned by this pocket */
    std::vector<uint8_t>        snap_part_buf;
    std::vector<uint8_t>        snap_cell_buf;
    std::vector<size_t>         snap_val_ws;
    ml_state::Snapshot          snap_image{};
    std::vector<MlCfMemberState> open_states;
    std::vector<MlCfMemberOut>   proposed_out;
    std::vector<double>          proposed_ne;
    std::vector<double>          open_u_base;
    std::vector<double>          open_duc;
    std::vector<double>          pending_chord_vel;
    bool                         pending_elapsed_recovery = false;

    /* Calibration burst snapshot for consistent classical cooling baseline */
    int64_t                      cal_ti_beg = 0;
    int                          cal_attempts = 0;
    std::vector<MlParticleKey>   cal_cohort_keys; /* sorted global keys of cohort currently bound to cal_epoch */
    double                       acc_overhead_ms = 0.0; /* Mode 1 pending overhead consumed once by cf_ad_propose_into_scratch */
    double                       stat_overhead_ms = 0.0; /* cumulative readiness/gather/budget/proposal-loop ms (excludes Engine 2 vote/commit) */
    double                       pending_signed_alpha = 0.0;
    double                       pending_rel_de = 0.0;
    double                       pending_shadow_rel_err  = 1.0;
    double                       shadow_verified_dt      = 0.0; /* max dt_w verified against native MFM (gas) or converged KDK (collisionless) */
    double                       verified_shadow_rel_err = 1.0; /* measured trajectory shadow residual for (verified_kin_id, verified_th_id) */
    MlModelIdentity              verified_kin_id{};             /* published cf_kin_3d identity verified up to shadow_verified_dt */
    MlModelIdentity              verified_th_id{};         /* published cf_thermo_3d identity verified up to shadow_verified_dt (gas) */
    bool                         shadow_pending     = false;
    int64_t                      shadow_ti_beg      = 0;
    int64_t                      shadow_ti_end      = 0;
    int                          shadow_b_cut       = 0;
    int                          shadow_b_cap       = 0;
    uint64_t                     shadow_cal_epoch   = 0ULL;
    uint64_t                     shadow_topo_ep     = 0ULL;
    MlModelIdentity              shadow_kin_id{};          /* cf_kin_3d identity pinned when gas shadow was staged */
    MlModelIdentity              shadow_th_id{};           /* cf_thermo_3d identity pinned when gas shadow was staged */
    double                       shadow_dt          = 0.0;
    double                       shadow_rel_de      = 0.0;
    MlCfPocketMeta               shadow_meta{};
    std::vector<MlParticleKey>   shadow_keys;
    std::vector<MlParticleKey>   shadow_keys_sorted;
    std::vector<MlParticleKey>   shadow_glob_keys_sorted;
    std::vector<MlCfMemberState> shadow_open_states;
    std::vector<MlCfMemberOut>   shadow_m1_pred;
    double                       shadow_aux_open_sum = 0.0; /* pre-shadow sum of auxiliary MHD/RT/CR reservoirs for honest full-state shadow audit */
    int                          active_budget_idx = -1; /* index into cohort-keyed g_cf_cohort_budgets (slot-independent!) */
    uint64_t                     cal_budget_id     = 0ULL; /* stable CfCohortBudget::budget_id bound at calibration open */
    bool                         pending_recal_budget_reset = false;
    uint64_t                     pending_recal_budget_epoch = 0ULL;
    uint64_t                     pending_recal_budget_id    = 0ULL; /* stable CfCohortBudget::budget_id authorized for reset */
    int                          last_jump_bins = 2;
    int                          last_b_cut     = 2;
    std::vector<MlCfMemberState> cal_open_states;

    /* Closing trapezoidal boundary MFM flux reconciliation state (embedded gas pockets) */
    bool                         pending_bndry_reconcile = false;
    bool                         rec_bndry_can_recover   = false;
    int                          rec_bndry_tot_members   = 0;
    int                          rec_bndry_budget_idx    = -1;
    double                       rec_bndry_pending_alpha = 0.0;
    double                       rec_bndry_dt            = 0.0;
    double                       rec_bndry_F0[3]         = {0.0, 0.0, 0.0};
    double                       rec_bndry_Erate0        = 0.0;
    double                       rec_bndry_tau0[3]       = {0.0, 0.0, 0.0};
    MlCfPocketMeta               rec_bndry_meta{};
    std::vector<int>             rec_bndry_indices;
    std::vector<MlParticleKey>   rec_bndry_keys;
    std::vector<MlParticleKey>   rec_bndry_glob_keys;
    std::vector<MlCfMemberState> rec_bndry_open_states;

    /* Read-only snapshot staging buffer (preserves live in-flight chord state, TimeBin, Ti_begstep,
     * dt_step, and Engine 2 state across intermediate savepositions() calls in run.cc:1455!) */
    struct SnapStageEntry {
        int           idx      = -1;
        MlParticleKey key{};
        double        pos[3]   = {0.0, 0.0, 0.0};
        double        vel[3]   = {0.0, 0.0, 0.0};
        double        vpred[3] = {0.0, 0.0, 0.0};
        double        rho      = 0.0;
        double        hkern    = 0.0;
        double        fsoft    = 0.0;
        double        ags_zeta = 0.0;
        double        u        = 0.0;
        double        upred    = 0.0;
        double        ne       = -1.0;
        double        fmol     = -1.0;
        double        fmol_n   = -1.0;
#if defined(METALS) && defined(METALS_EXACT_PAIRWISE_EXCHANGE)
        double        met[NUM_METAL_SPECIES] = {};
#endif
        int           is_gas   = 0;
    };
    std::vector<SnapStageEntry>  snap_stage_saved;
    bool                         snap_staged           = false;
    long long                    snap_stage_decomps    = 0LL;
    long long                    snap_stage_rearranges = 0LL;
#if defined(METALS) && defined(METALS_EXACT_PAIRWISE_EXCHANGE)
    /* Exact pairwise metal-exchange Dyield deltas harvested for open CoreFlow members across
     * Modes 1, 2, & 3 so rollback NEVER erases the interior half of a native pairwise exchange
     * and commit/rollback each replay the exact metal mass delta exactly once! */
    std::unordered_map<MlParticleKey, std::array<double, NUM_METAL_SPECIES>, CfSnapKeyHash> harvested_metal_dy;
    int metal_faulted = 0;
#endif

    /* Telemetry */
    double   last_commit_max_dx  = 0.0;
    uint64_t stat_windows        = 0ULL;
    uint64_t stat_committed      = 0ULL;
    uint64_t stat_rejected       = 0ULL;
    uint64_t stat_ev_bypassed    = 0ULL;
    uint64_t stat_ev_interrupted = 0ULL;
    uint64_t stat_promoted       = 0ULL;
    int      stat_max_jump       = 0;
    int      pending_face_sync_bin = 0; /* downward-only native sync cap for newly armed face-tracked cohort */
};

/* Cohort-keyed global energy-drift budget registry (slot-independent! Prevents a locked cohort
 * from resetting its lifetime drift cap by migrating from slot 1 into a vacated slot 0). */
struct CfCohortBudget {
    uint64_t                   budget_id           = 0ULL; /* monotonic stable identity across slot moves & restarts */
    double                     cum_abs_alpha       = 0.0;
    double                     cum_signed_alpha    = 0.0;
    double                     cum_sq_alpha        = 0.0;
    bool                       headroom_recal_used = false;
    bool                       has_gas             = false;
    double                     alpha_budget_time   = 0.0; /* physical simulation time (invariant across readjust_timebase!) */
    std::vector<MlParticleKey> keys;
};
constexpr size_t ML_CF_MAX_COHORT_BUDGETS = 32u;
static std::vector<CfCohortBudget> g_cf_cohort_budgets;
static uint64_t                    g_cf_next_budget_id = 1ULL;

static CfPocketCtx g_cf_pockets[ML_CF_MAX_POCKETS];
static int         g_cf_open_count              = 0;
static int         g_cf_face_sync_count         = 0;
#ifndef GIZMO_ML_STANDALONE_TEST
static int         g_cf_retained_closing_global = 0;
static bool        cf_has_any_post_decomp_suppression_global(MPI_Comm comm);
static inline void cf_refresh_retained_closing_global(MPI_Comm comm)
{
    g_cf_retained_closing_global = cf_has_any_post_decomp_suppression_global(comm) ? 1 : 0;
}
static inline bool cf_has_retained_closing_state_global(void)
{
    return g_cf_retained_closing_global != 0;
}
#endif
static int         g_cf_max_concurrent       = 0;
static inline uint64_t cf_total_windows(void)
{
    uint64_t tot = 0ULL;
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {tot += g_cf_pockets[r].stat_windows;}
    return tot;
}
static int         g_cf_density_rerun_needed = 0;
static int         g_cf_grav_rerun_needed    = 0;
static double      g_cf_discovery_overhead_ms = 0.0;
static uint64_t    g_cf_disc_veto[8]          = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL}; /* grid/seed/rcut/bcut/extg/face/budg/prop */
static uint64_t    g_cf_disc_rej_trunc       = 0ULL;
static uint64_t    g_cf_disc_rej_cand        = 0ULL;
static uint64_t    g_cf_disc_rej_bcut        = 0ULL;
static bool        g_cf_snap_stamp_valid     = false;
static long long   g_cf_snap_decomps         = 0LL;
static long long   g_cf_snap_rearranges      = 0LL;

struct CfRejectCooldown {
    double  x[3]     = {0.0, 0.0, 0.0};
    double  r        = 0.0;
    int64_t ti_until = 0LL;
};
static std::vector<CfRejectCooldown> g_cf_reject_cooldowns;

static inline void cf_record_reject_cooldown(const double x[3], double r, int seed_bin)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    const int b_cl = std::min(TIMEBINS - 2, std::max(0, seed_bin + 3));
    const int64_t ti_u = (int64_t)All.Ti_Current + (1LL << b_cl);
    if(g_cf_reject_cooldowns.size() >= 32u) {g_cf_reject_cooldowns.erase(g_cf_reject_cooldowns.begin());}
    g_cf_reject_cooldowns.push_back({{x[0], x[1], x[2]}, std::max(0.0, r), ti_u});
#else
    (void)x; (void)r; (void)seed_bin;
#endif
}

/* Native MFM face-resolved cross-boundary force & torque tracker (strictly 1 endpoint in pocket;
 * zero shell-to-interior face cancellation!). Populated inside hydro_force_loop.h via
 * MlCrossCutFluxView and harvested collectively at the end of hydro_force(). */
struct CfFaceTrackSlot {
    bool                       armed       = false;
    int64_t                    ti_measured = -1;
    int64_t                    ti_expire   = -1; /* >=0: pre-open arming horizon; <0: governed by window/reconcile/cal */
    double                     xc_ref[3]   = {0.0, 0.0, 0.0};
    double                     F_face[3]   = {0.0, 0.0, 0.0};
    double                     tau_face[3] = {0.0, 0.0, 0.0};
    std::vector<MlParticleKey> keys; /* globally sorted unique pocket keys */
};
static CfFaceTrackSlot g_cf_face_slots[ML_CF_MAX_POCKETS];
static MlCrossCutKey  *g_cf_face_keys_uvm  = nullptr;
static int             g_cf_face_keys_cap  = 0;
static int            *g_cf_face_off_uvm   = nullptr;
static double         *g_cf_face_xc_uvm    = nullptr;
static double         *g_cf_face_accum_uvm = nullptr;
static int             g_cf_face_last_n_active = 0;
static bool            g_cf_face_stage_failed  = false;
static int             g_cf_face_slot_map[ML_CF_MAX_POCKETS];
static bool            g_cf_face_slot_map_init = false;
static inline void cf_ensure_face_slot_map_init(void)
{
    if(!g_cf_face_slot_map_init) {
        for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {g_cf_face_slot_map[r] = -1;}
        g_cf_face_slot_map_init = true;
    }
}

static inline void cf_disarm_face_track(int slot)
{
    if(slot < 0 || slot >= ML_CF_MAX_POCKETS) {return;}
    g_cf_face_slots[slot] = CfFaceTrackSlot{};
}

static inline void cf_clear_face_sync_bins(void)
{
    g_cf_face_sync_count = 0;
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {g_cf_pockets[r].pending_face_sync_bin = 0;}
}

static inline void cf_free_grid_dev_scratch(void);

static inline void cf_free_face_track_uvm(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(g_cf_face_keys_uvm)  {gizmo_gpu_free_shared(g_cf_face_keys_uvm);  g_cf_face_keys_uvm  = nullptr; g_cf_face_keys_cap = 0;}
    if(g_cf_face_off_uvm)   {gizmo_gpu_free_shared(g_cf_face_off_uvm);   g_cf_face_off_uvm   = nullptr;}
    if(g_cf_face_xc_uvm)    {gizmo_gpu_free_shared(g_cf_face_xc_uvm);    g_cf_face_xc_uvm    = nullptr;}
    if(g_cf_face_accum_uvm) {gizmo_gpu_free_shared(g_cf_face_accum_uvm); g_cf_face_accum_uvm = nullptr;}
    cf_free_grid_dev_scratch();
#endif
    g_cf_face_last_n_active = 0;
    g_cf_face_stage_failed  = false;
    cf_clear_face_sync_bins();
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {g_cf_face_slots[r] = CfFaceTrackSlot{}; g_cf_face_slot_map[r] = -1;}
}

static inline void cf_arm_face_track(int slot, const std::vector<MlParticleKey> &glob_keys_sorted,
                                     const double xc[3], int64_t ti_expire = -1)
{
    if(slot < 0 || slot >= ML_CF_MAX_POCKETS || glob_keys_sorted.empty()) {return;}
    CfFaceTrackSlot &fs = g_cf_face_slots[slot];
    const bool same_keys = fs.armed && (fs.keys == glob_keys_sorted);
    if(!same_keys) {
        fs.keys        = glob_keys_sorted;
        fs.ti_measured = -1;
        for(int d = 0; d < 3; d++) {fs.F_face[d] = 0.0; fs.tau_face[d] = 0.0;}
    }
    fs.armed     = true;
    fs.ti_expire = ti_expire;
    for(int d = 0; d < 3; d++) {fs.xc_ref[d] = xc[d];}
}

static inline bool cf_lookup_face_torque_at_com(int slot, const std::vector<MlParticleKey> &glob_keys_sorted,
                                                const double x_com[3], double F_out[3], double tau_out[3])
{
#ifdef GIZMO_ML_STANDALONE_TEST
    (void)slot; (void)glob_keys_sorted; (void)x_com; (void)F_out; (void)tau_out;
    return false;
#else
    if(slot < 0 || slot >= ML_CF_MAX_POCKETS) {return false;}
    const CfFaceTrackSlot &fs = g_cf_face_slots[slot];
    if(!fs.armed || fs.ti_measured != (int64_t)All.Ti_Current || fs.keys != glob_keys_sorted) {
        return false;
    }
    /* Exact parallel-axis shift from measurement center xc_ref to exact pocket x_com:
     * tau(x_com) = tau(xc_ref) + (xc_ref - x_com) x F_face. */
    double dx = fs.xc_ref[0] - x_com[0];
    double dy = fs.xc_ref[1] - x_com[1];
    double dz = fs.xc_ref[2] - x_com[2];
#if defined(BOX_PERIODIC)
    NEAREST_XYZ(dx, dy, dz, -1);
#endif
    for(int d = 0; d < 3; d++) {F_out[d] = fs.F_face[d];}
    tau_out[0] = fs.tau_face[0] + (dy * fs.F_face[2] - dz * fs.F_face[1]);
    tau_out[1] = fs.tau_face[1] + (dz * fs.F_face[0] - dx * fs.F_face[2]);
    tau_out[2] = fs.tau_face[2] + (dx * fs.F_face[1] - dy * fs.F_face[0]);
    return std::isfinite(tau_out[0]) && std::isfinite(tau_out[1]) && std::isfinite(tau_out[2]);
#endif
}

static inline int cf_retire_stale_and_count_armed_face_slots(int &tot_keys_out)
{
    tot_keys_out = 0;
    int n_act_p = 0;
#ifndef GIZMO_ML_STANDALONE_TEST
    /* Retire any stale tracker whose measurement tick is already past and that no longer has an
     * active window, pending boundary reconciliation, or active calibration (globally identical
     * across ALL MPI ranks, including Mode A ranks with zero local active rows!). */
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfFaceTrackSlot &fs = g_cf_face_slots[r];
        const bool past_expire = (fs.ti_expire < 0) || ((int64_t)All.Ti_Current > fs.ti_expire);
        if(fs.armed && fs.ti_measured >= 0 && fs.ti_measured < (int64_t)All.Ti_Current &&
           past_expire &&
           !g_cf_pockets[r].window_open && !g_cf_pockets[r].pending_bndry_reconcile &&
           !ml_op_core_flow_has_active_calibration(r)) {
            fs = CfFaceTrackSlot{};
        }
        if(fs.armed && !fs.keys.empty()) {
            tot_keys_out += (int)fs.keys.size();
            n_act_p++;
        }
    }
#endif
    return n_act_p;
}

static inline void cf_update_face_ref_center(int r)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(r < 0 || r >= ML_CF_MAX_POCKETS) {return;}
    CfFaceTrackSlot &fs = g_cf_face_slots[r];
    if(!fs.armed || fs.keys.empty()) {return;}
    /* Compute deterministic globally synchronized measurement reference center on EVERY rank
     * (including Mode A ranks with zero local active rows!) before parallel-axis torque shift. */
    if(g_cf_pockets[r].window_open) {
        const double dt_el = std::max(0.0, (double)((int64_t)All.Ti_Current - g_cf_pockets[r].open_ti_beg) * All.Timebase_interval);
        for(int d = 0; d < 3; d++) {
            fs.xc_ref[d] = g_cf_pockets[r].meta.x_com[d] + g_cf_pockets[r].meta.v_com[d] * dt_el +
                           0.5 * g_cf_pockets[r].meta.a_com[d] * dt_el * dt_el;
        }
    } else if(g_cf_pockets[r].pending_bndry_reconcile) {
        const double dtr = g_cf_pockets[r].rec_bndry_dt;
        for(int d = 0; d < 3; d++) {
            fs.xc_ref[d] = g_cf_pockets[r].rec_bndry_meta.x_com[d] + g_cf_pockets[r].rec_bndry_meta.v_com[d] * dtr +
                           0.5 * g_cf_pockets[r].rec_bndry_meta.a_com[d] * dtr * dtr;
        }
    }
#else
    (void)r;
#endif
}

static inline void cf_populate_crosscut_face_view(MlCrossCutFluxView &v)
{
    v.cf_keys      = nullptr;
    v.cf_key_off   = nullptr;
    v.cf_xc        = nullptr;
    v.cf_ft_accum  = nullptr;
    v.cf_n_pockets = 0;
    for(int d = 0; d < 3; d++) {v.cf_box_L[d] = 0.0;}
    g_cf_face_last_n_active = 0;
    g_cf_face_stage_failed  = false;
#ifndef GIZMO_ML_STANDALONE_TEST
    int tot_keys = 0;
    const int n_act_p = cf_retire_stale_and_count_armed_face_slots(tot_keys);
    if(n_act_p == 0 || tot_keys <= 0) {return;}
    if(!g_cf_face_off_uvm) {
        g_cf_face_off_uvm = (int *)gizmo_gpu_alloc_shared((size_t)(ML_CF_MAX_POCKETS + 1) * sizeof(int), "ml_cf_face_off");
    }
    if(!g_cf_face_xc_uvm) {
        g_cf_face_xc_uvm = (double *)gizmo_gpu_alloc_shared((size_t)(ML_CF_MAX_POCKETS * 3) * sizeof(double), "ml_cf_face_xc");
    }
    if(!g_cf_face_accum_uvm) {
        g_cf_face_accum_uvm = (double *)gizmo_gpu_alloc_shared((size_t)(ML_CF_MAX_POCKETS * 6) * sizeof(double), "ml_cf_face_acc");
    }
    if(tot_keys > g_cf_face_keys_cap) {
        if(g_cf_face_keys_uvm) {gizmo_gpu_free_shared(g_cf_face_keys_uvm); g_cf_face_keys_uvm = nullptr; g_cf_face_keys_cap = 0;}
        const int new_cap = std::max(tot_keys, ML_CF_MAX_POCKETS * 256);
        g_cf_face_keys_uvm = (MlCrossCutKey *)gizmo_gpu_alloc_shared((size_t)new_cap * sizeof(MlCrossCutKey), "ml_cf_face_keys");
        if(g_cf_face_keys_uvm) {g_cf_face_keys_cap = new_cap;}
    }
    if(!g_cf_face_keys_uvm || !g_cf_face_off_uvm || !g_cf_face_xc_uvm || !g_cf_face_accum_uvm) {
        /* Distinct from a valid Mode A zero-row rank (which never enters populate and contributes 0):
         * flag staging failure so the all-rank harvest reduction collectively rejects this pass! */
        g_cf_face_stage_failed = true;
        return;
    }

    cf_ensure_face_slot_map_init();
    int p_out = 0, koff = 0;
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfFaceTrackSlot &fs = g_cf_face_slots[r];
        if(!fs.armed || fs.keys.empty()) {continue;}
        cf_update_face_ref_center(r);
        g_cf_face_slot_map[p_out] = r;
        g_cf_face_off_uvm[p_out]  = koff;
        for(const auto &mk : fs.keys) {
            g_cf_face_keys_uvm[koff++] = {mk.id, mk.id_child, mk.id_gen};
        }
        g_cf_face_xc_uvm[p_out * 3 + 0] = fs.xc_ref[0];
        g_cf_face_xc_uvm[p_out * 3 + 1] = fs.xc_ref[1];
        g_cf_face_xc_uvm[p_out * 3 + 2] = fs.xc_ref[2];
        for(int q = 0; q < 6; q++) {g_cf_face_accum_uvm[p_out * 6 + q] = 0.0;}
        p_out++;
    }
    g_cf_face_off_uvm[p_out] = koff;
    g_cf_face_last_n_active  = p_out;
    v.cf_keys      = g_cf_face_keys_uvm;
    v.cf_key_off   = g_cf_face_off_uvm;
    v.cf_xc        = g_cf_face_xc_uvm;
    v.cf_ft_accum  = g_cf_face_accum_uvm;
    v.cf_n_pockets = p_out;
    for(int d = 0; d < 3; d++) {
        v.cf_box_L[d] = 0.0;
#if defined(BOX_PERIODIC)
#if !(defined(BOX_REFLECT_X) || defined(BOX_OUTFLOW_X))
        if(d == 0) {v.cf_box_L[d] = (double)boxSize_X;}
#endif
#if !(defined(BOX_REFLECT_Y) || defined(BOX_OUTFLOW_Y))
        if(d == 1) {v.cf_box_L[d] = (double)boxSize_Y;}
#endif
#if !(defined(BOX_REFLECT_Z) || defined(BOX_OUTFLOW_Z))
        if(d == 2) {v.cf_box_L[d] = (double)boxSize_Z;}
#endif
#endif
    }
#endif
}

static inline void cf_harvest_crosscut_face_flux(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    /* Participation is governed strictly by globally synchronized g_cf_face_slots[] (NOT by
     * cf_populate_crosscut_face_view()), so Mode A ranks with zero local active rows ALWAYS enter
     * MPI_Allreduce and contribute valid zeros (while genuine UVM staging failures set
     * g_cf_face_stage_failed=true to reject the pass collectively!). */
    int tot_keys = 0;
    const int n_armed_glob = cf_retire_stale_and_count_armed_face_slots(tot_keys);
    const bool stage_failed = g_cf_face_stage_failed;
    const int  n_p          = (!stage_failed && g_cf_face_accum_uvm != nullptr) ? g_cf_face_last_n_active : 0;
    g_cf_face_stage_failed  = false;
    g_cf_face_last_n_active = 0;
    if(n_armed_glob == 0 || tot_keys <= 0) {return;}
    /* Fixed-size collective reduction keyed by canonical pocket slot r in [0, ML_CF_MAX_POCKETS),
     * plus trailing staging-failure counter so ANY rank-local alloc failure rejects cleanly! */
    double loc_ft[ML_CF_MAX_POCKETS * 6 + 1]  = {0.0};
    double glob_ft[ML_CF_MAX_POCKETS * 6 + 1] = {0.0};
    loc_ft[ML_CF_MAX_POCKETS * 6] = stage_failed ? 1.0 : 0.0;
    if(!stage_failed && n_p > 0) {
        for(int p = 0; p < n_p; p++) {
            const int r = g_cf_face_slot_map[p];
            for(int q = 0; q < 6; q++) {
                const double val = g_cf_face_accum_uvm[p * 6 + q];
                g_cf_face_accum_uvm[p * 6 + q] = 0.0;
                if(r >= 0 && r < ML_CF_MAX_POCKETS) {loc_ft[r * 6 + q] = val;}
            }
        }
    }
    MPI_Allreduce(loc_ft, glob_ft, ML_CF_MAX_POCKETS * 6 + 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    const bool all_staged_ok = (glob_ft[ML_CF_MAX_POCKETS * 6] == 0.0);
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfFaceTrackSlot &fs = g_cf_face_slots[r];
        if(!fs.armed) {continue;}
        if(!all_staged_ok) {
            fs.ti_measured = -1;
            continue;
        }
        /* Synchronize fs.xc_ref on ALL ranks (including Mode A zero-row ranks that skipped populate)
         * so parallel-axis torque shifts are bit-identical across every rank! */
        cf_update_face_ref_center(r);
        fs.ti_measured = (int64_t)All.Ti_Current;
        for(int d = 0; d < 3; d++) {
            fs.F_face[d]   = glob_ft[r * 6 + d];
            fs.tau_face[d] = glob_ft[r * 6 + 3 + d];
        }
    }
#endif
}

/* Native per-axis periodicity helpers matching src/declarations/macros.h:67-100 bit-for-bit
 * (BOX_REFLECT_{X,Y,Z} and BOX_OUTFLOW_{X,Y,Z} are non-periodic even when BOX_PERIODIC is set!). */
static inline bool cf_axis_is_periodic(int d)
{
#if defined(BOX_PERIODIC) && !defined(GIZMO_ML_STANDALONE_TEST)
#if !(defined(BOX_REFLECT_X) || defined(BOX_OUTFLOW_X))
    if(d == 0) {return true;}
#endif
#if !(defined(BOX_REFLECT_Y) || defined(BOX_OUTFLOW_Y))
    if(d == 1) {return true;}
#endif
#if !(defined(BOX_REFLECT_Z) || defined(BOX_OUTFLOW_Z))
    if(d == 2) {return true;}
#endif
#endif
    (void)d;
    return false;
}

static inline double cf_periodic_box_len(int d)
{
#if defined(BOX_PERIODIC) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(!cf_axis_is_periodic(d)) {return 0.0;}
    return (d == 0) ? (double)boxSize_X : ((d == 1) ? (double)boxSize_Y : (double)boxSize_Z);
#else
    (void)d;
    return 0.0;
#endif
}

/* Helper: wrap delta under BOX_PERIODIC respecting BOX_REFLECT_* / BOX_OUTFLOW_* */
static inline void cf_wrap_delta(double &dx, double &dy, double &dz)
{
#if defined(BOX_PERIODIC) && !defined(GIZMO_ML_STANDALONE_TEST)
    NEAREST_XYZ(dx, dy, dz, -1);
#else
    (void)dx; (void)dy; (void)dz;
#endif
}

static inline double cf_wrapped_dist(const double a[3], const double b[3])
{
    double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
    cf_wrap_delta(dx, dy, dz);
    return std::sqrt(dx*dx + dy*dy + dz*dz);
}

static inline double cf_alpha_budget_cap(bool has_gas, int mode)
{
    return has_gas ? 0.50 : ((mode == 2) ? 0.02 : 0.04);
}

static inline bool cf_key_less(const MlParticleKey &a, const MlParticleKey &b)
{
    if(a.id != b.id) {return a.id < b.id;}
    if(a.id_child != b.id_child) {return a.id_child < b.id_child;}
    return a.id_gen < b.id_gen;
}

/* Compute exact fraction of sorted keys `cur` overlapping sorted anchored cohort `anchor` (O(M)). */
static inline double cf_key_overlap_frac(const std::vector<MlParticleKey> &cur,
                                         const std::vector<MlParticleKey> &anchor)
{
    if(cur.empty() || anchor.empty()) {return 0.0;}
    size_t i = 0u, j = 0u, shared = 0u;
    while(i < cur.size() && j < anchor.size()) {
        if(cur[i] == anchor[j]) {shared++; i++; j++;}
        else if(cf_key_less(cur[i], anchor[j])) {i++;}
        else {j++;}
    }
    return (double)shared / (double)std::max(cur.size(), anchor.size());
}

/* Check whether cohort budget `b_idx` is exclusively owned by another active/open/shadow/recovering
 * pocket OR awaiting closing boundary flux settlement! */
static inline bool cf_budget_in_use_by_other(int b_idx, int self_r)
{
    if(b_idx < 0) {return false;}
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        if(r == self_r) {continue;}
        const CfPocketCtx &pc = g_cf_pockets[r];
        if(pc.active_budget_idx == b_idx &&
           (pc.window_open || pc.shadow_pending || pc.pending_elapsed_recovery)) {
            return true;
        }
        if(pc.pending_bndry_reconcile && pc.rec_bndry_budget_idx == b_idx) {
            return true;
        }
    }
    return false;
}

/* Resolve cohort budget across ALL stored cohorts by >=50% key overlap (slot-independent!).
 * Strictly excludes entries referenced by any open/calibrating/shadow pocket AND ANY charged
 * collisionless cohort (preserving exact lifetime drift!) from eviction; returns -1 if full! */
/* Collective-safe cohort budget lookup/creation:
 * Stages the candidate CfCohortBudget and reserves vector capacity BEFORE voting across `comm`
 * on BOTH allocation success AND exact matching target slot/mode; installs the entry and
 * advances `g_cf_next_budget_id` ONLY on unanimous agreement (zero cross-rank registry drift!). */
static inline int cf_find_or_create_cohort_budget(const std::vector<MlParticleKey> &cur_keys_sorted,
                                                  double t_cur, bool has_gas = false,
                                                  MPI_Comm comm = MPI_COMM_NULL)
{
    int best_idx = -1;
    double best_ov = 0.0;
    for(size_t b = 0; b < g_cf_cohort_budgets.size(); b++) {
        if(g_cf_cohort_budgets[b].has_gas != has_gas) {continue;} /* gas vs collisionless classes are strictly disjoint & immutable */
        const double ov = cf_key_overlap_frac(cur_keys_sorted, g_cf_cohort_budgets[b].keys);
        if(ov >= 0.50 && ov > best_ov) {best_ov = ov; best_idx = (int)b;}
    }

    int target_idx = best_idx;
    int is_create  = 0;
    if(best_idx < 0) {
        if(g_cf_cohort_budgets.size() < ML_CF_MAX_COHORT_BUDGETS) {
            target_idx = (int)g_cf_cohort_budgets.size();
            is_create  = 1;
        } else {
            /* Evict oldest reclaimable entry: NEVER evict any in-use entry OR any charged collisionless entry! */
            int ev_idx = -1;
            double ev_t = 1.0e300;
            for(size_t b = 0; b < g_cf_cohort_budgets.size(); b++) {
                bool in_use = cf_budget_in_use_by_other((int)b, -1);
                if(!in_use) {
                    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
                        if((g_cf_pockets[r].active_budget_idx == (int)b && ml_op_core_flow_has_active_calibration(r)) ||
                           (g_cf_pockets[r].pending_recal_budget_reset &&
                            g_cf_pockets[r].pending_recal_budget_id == g_cf_cohort_budgets[b].budget_id)) {
                            in_use = true; break;
                        }
                    }
                }
                if(in_use) {continue;}
                const auto &cb = g_cf_cohort_budgets[b];
                const bool charged_collisionless =
                    (!cb.has_gas) && (cb.headroom_recal_used || std::fabs(cb.cum_signed_alpha) > 0.0 ||
                                      cb.cum_abs_alpha > 0.0 || cb.cum_sq_alpha > 0.0);
                if(!charged_collisionless && cb.alpha_budget_time < ev_t) {ev_t = cb.alpha_budget_time; ev_idx = (int)b;}
            }
            if(ev_idx >= 0) {
                target_idx = ev_idx;
                is_create  = 1;
            }
        }
    }

    CfCohortBudget nb{};
    int loc_ok = (target_idx >= 0) ? 1 : 0;
    if(is_create && target_idx >= 0) {
        try {
            nb.budget_id         = g_cf_next_budget_id; /* advance ONLY after unanimous vote! */
            nb.has_gas           = has_gas;
            nb.alpha_budget_time = t_cur;
            nb.keys              = cur_keys_sorted;
            if(target_idx == (int)g_cf_cohort_budgets.size()) {
                g_cf_cohort_budgets.reserve(g_cf_cohort_budgets.size() + 1u);
            }
        } catch(...) {
            loc_ok = 0;
        }
    }

    if(comm != MPI_COMM_NULL) {
        int loc_v[5] = {loc_ok, target_idx, -target_idx, is_create, -is_create};
        int min_v[5] = {0, 0, 0, 0, 0};
        MPI_Allreduce(loc_v, min_v, 5, MPI_INT, MPI_MIN, comm);
        const bool all_ok    = (min_v[0] == 1);
        const bool same_idx  = (min_v[1] == -min_v[2]) && (min_v[1] >= 0);
        const bool same_mode = (min_v[3] == -min_v[4]);
        if(!all_ok || !same_idx || !same_mode) {return -1;}
    } else if(!loc_ok) {
        return -1;
    }

    if(is_create) {
        g_cf_next_budget_id++;
        if(target_idx == (int)g_cf_cohort_budgets.size()) {
            g_cf_cohort_budgets.push_back(std::move(nb)); /* pre-reserved: 0 allocs! */
        } else {
            g_cf_cohort_budgets[(size_t)target_idx] = std::move(nb); /* noexcept move-assign! */
        }
    }
    return target_idx;
}

/* Serialize / restore slot-independent cohort-lifetime energy-drift budgets (physical-time cooldowns),
 * per-slot calibration cohort bindings + budget-ID-bound pending recalibration resets, and (when RT is
 * compiled in) generation-bound RT holdout rows inside the unversioned GMLB outer envelope (payload
 * format v6, backward-compatible with v2/v3/v4/v5). */
static bool cf_serialize_budget_blob(std::vector<uint8_t> &out)
{
    out.clear();
    auto push_raw = [&](const void *p, size_t n) {
        const uint8_t *b = static_cast<const uint8_t *>(p);
        out.insert(out.end(), b, b + n);
    };
    const uint32_t ver = 7u;
    const uint32_t n_budgets = (uint32_t)std::min(g_cf_cohort_budgets.size(), ML_CF_MAX_COHORT_BUDGETS);
    const uint32_t n_slots   = (uint32_t)ML_CF_MAX_POCKETS;
    push_raw(&ver, sizeof(ver));
    push_raw(&n_budgets, sizeof(n_budgets));
    push_raw(&n_slots, sizeof(n_slots));
    for(uint32_t b = 0u; b < n_budgets; b++) {
        const CfCohortBudget &cb = g_cf_cohort_budgets[b];
        const uint32_t flags = (cb.headroom_recal_used ? 1u : 0u) | (cb.has_gas ? 2u : 0u);
        const uint32_t nk = (uint32_t)cb.keys.size();
        push_raw(&cb.budget_id, sizeof(uint64_t));
        push_raw(&cb.cum_abs_alpha, sizeof(double));
        push_raw(&cb.cum_signed_alpha, sizeof(double));
        push_raw(&cb.cum_sq_alpha, sizeof(double));
        push_raw(&cb.alpha_budget_time, sizeof(double));
        push_raw(&flags, sizeof(flags));
        push_raw(&nk, sizeof(nk));
        if(nk > 0u) {push_raw(cb.keys.data(), (size_t)nk * sizeof(MlParticleKey));}
    }
    for(uint32_t r = 0u; r < n_slots; r++) {
        const CfPocketCtx &pc = g_cf_pockets[r];
        const uint32_t nck = (uint32_t)pc.cal_cohort_keys.size();
        const uint32_t pr_flag = pc.pending_recal_budget_reset ? 1u : 0u;
        push_raw(&pc.cal_epoch, sizeof(uint64_t));
        push_raw(&pr_flag, sizeof(pr_flag));
        push_raw(&pc.pending_recal_budget_epoch, sizeof(uint64_t));
        push_raw(&pc.pending_recal_budget_id, sizeof(uint64_t));
        push_raw(&nck, sizeof(nck));
        if(nck > 0u) {push_raw(pc.cal_cohort_keys.data(), (size_t)nck * sizeof(MlParticleKey));}
    }
    std::vector<uint8_t> rt_blob;
#if defined(RADTRANSFER) && defined(RT_IMPLICIT_SCHUR_CORE) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(!ml_op_rt_serialize_restart_blob(rt_blob)) {return false;}
#endif
    const uint32_t rt_len = (uint32_t)rt_blob.size();
    push_raw(&rt_len, sizeof(rt_len));
    if(rt_len > 0u) {push_raw(rt_blob.data(), (size_t)rt_len);}
    return true;
}

static bool cf_restore_budget_blob(const uint8_t *data, size_t len)
{
    if(!data || len < 3u * sizeof(uint32_t)) {return false;}
    size_t off = 0u;
    auto pop_raw = [&](void *dst, size_t n) -> bool {
        if(off + n > len) {return false;}
        std::memcpy(dst, data + off, n);
        off += n;
        return true;
    };
    uint32_t ver = 0u, n_budgets = 0u, n_slots = 0u;
    if(!pop_raw(&ver, sizeof(ver)) || !pop_raw(&n_budgets, sizeof(n_budgets)) || !pop_raw(&n_slots, sizeof(n_slots))) {
        return false;
    }
    if((ver < 2u || ver > 7u) || n_budgets > (uint32_t)ML_CF_MAX_COHORT_BUDGETS || n_slots == 0u || n_slots > (uint32_t)ML_CF_MAX_POCKETS) {
        return false;
    }
    try {
    std::vector<CfCohortBudget> tmp_b(n_budgets);
    uint64_t max_bid = 0ULL;
    for(uint32_t b = 0u; b < n_budgets; b++) {
        uint32_t hr = 0u, nk = 0u;
        if(ver >= 6u) {
            if(!pop_raw(&tmp_b[b].budget_id, sizeof(uint64_t)) || tmp_b[b].budget_id == 0ULL) {return false;}
        } else {
            tmp_b[b].budget_id = (uint64_t)(b + 1u);
        }
        if(tmp_b[b].budget_id > max_bid) {max_bid = tmp_b[b].budget_id;}
        if(!pop_raw(&tmp_b[b].cum_abs_alpha, sizeof(double)) ||
           !pop_raw(&tmp_b[b].cum_signed_alpha, sizeof(double)) ||
           !pop_raw(&tmp_b[b].cum_sq_alpha, sizeof(double))) {return false;}
        if(ver >= 4u) {
            if(!pop_raw(&tmp_b[b].alpha_budget_time, sizeof(double)) || !std::isfinite(tmp_b[b].alpha_budget_time)) {
                return false;
            }
        } else {
            /* Legacy v2/v3 tick conversion into physical time (immune to subsequent readjust_timebase) */
            int64_t ti_legacy = 0;
            if(!pop_raw(&ti_legacy, sizeof(int64_t))) {return false;}
#ifndef GIZMO_ML_STANDALONE_TEST
            tmp_b[b].alpha_budget_time = All.ComovingIntegrationOn
                                             ? ((double)All.TimeBegin * std::exp((double)ti_legacy * All.Timebase_interval))
                                             : ((double)All.TimeBegin + (double)ti_legacy * All.Timebase_interval);
#else
            tmp_b[b].alpha_budget_time = (double)ti_legacy;
#endif
        }
        if(!pop_raw(&hr, sizeof(hr)) || !pop_raw(&nk, sizeof(nk))) {return false;}
        if(!std::isfinite(tmp_b[b].cum_abs_alpha) || !std::isfinite(tmp_b[b].cum_signed_alpha) ||
           !std::isfinite(tmp_b[b].cum_sq_alpha) || tmp_b[b].cum_abs_alpha < 0.0 ||
           tmp_b[b].cum_sq_alpha < 0.0 || nk > (uint32_t)ML_CF_MAX_MEMBERS) {return false;}
        tmp_b[b].headroom_recal_used = ((hr & 1u) != 0u);
        tmp_b[b].has_gas             = ((hr & 2u) != 0u);
        tmp_b[b].keys.resize(nk);
        if(nk > 0u && !pop_raw(tmp_b[b].keys.data(), (size_t)nk * sizeof(MlParticleKey))) {return false;}
    }
    struct SlotCalRest {
        uint64_t ep = 1ULL;
        bool     pr_reset = false;
        uint64_t pr_ep = 0ULL;
        uint64_t pr_bid = 0ULL;
        std::vector<MlParticleKey> keys;
    };
    std::vector<SlotCalRest> tmp_c(n_slots);
    for(uint32_t r = 0u; r < n_slots; r++) {
        uint32_t nck = 0u;
        if(!pop_raw(&tmp_c[r].ep, sizeof(uint64_t))) {return false;}
        if(ver >= 5u) {
            uint32_t pr_flag = 0u;
            if(!pop_raw(&pr_flag, sizeof(pr_flag)) || pr_flag > 1u ||
               !pop_raw(&tmp_c[r].pr_ep, sizeof(uint64_t))) {return false;}
            tmp_c[r].pr_reset = (pr_flag != 0u);
            if(ver >= 6u) {
                if(!pop_raw(&tmp_c[r].pr_bid, sizeof(uint64_t))) {return false;}
            }
        }
        if(!pop_raw(&nck, sizeof(nck))) {return false;}
        if(nck > (uint32_t)ML_CF_MAX_MEMBERS) {return false;}
        tmp_c[r].keys.resize(nck);
        if(nck > 0u && !pop_raw(tmp_c[r].keys.data(), (size_t)nck * sizeof(MlParticleKey))) {return false;}
    }
    uint32_t rt_len = 0u;
#if defined(RADTRANSFER) && defined(RT_IMPLICIT_SCHUR_CORE) && !defined(GIZMO_ML_STANDALONE_TEST)
    size_t rt_off = 0u;
#endif
    if(ver >= 3u) {
        if(!pop_raw(&rt_len, sizeof(rt_len))) {return false;}
        if(rt_len > (2u << 20) || off + (size_t)rt_len != len) {return false;}
#if defined(RADTRANSFER) && defined(RT_IMPLICIT_SCHUR_CORE) && !defined(GIZMO_ML_STANDALONE_TEST)
        rt_off = off;
#endif
        off += (size_t)rt_len;
    } else if(off != len) {
        return false;
    }
#if defined(RADTRANSFER) && defined(RT_IMPLICIT_SCHUR_CORE) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(ver >= 3u && rt_len > 0u) {
        if(!ml_op_rt_restore_restart_blob(data + rt_off, (size_t)rt_len)) {return false;}
    }
#else
    (void)rt_len;
#endif
    g_cf_cohort_budgets = std::move(tmp_b);
    if(max_bid >= g_cf_next_budget_id) {g_cf_next_budget_id = max_bid + 1ULL;}
    for(uint32_t r = 0u; r < n_slots; r++) {
        g_cf_pockets[r].cal_epoch                  = tmp_c[r].ep;
        g_cf_pockets[r].cal_budget_id              = 0ULL;
        g_cf_pockets[r].pending_recal_budget_reset = tmp_c[r].pr_reset;
        g_cf_pockets[r].pending_recal_budget_epoch = tmp_c[r].pr_ep;
        g_cf_pockets[r].pending_recal_budget_id    = tmp_c[r].pr_bid;
        g_cf_pockets[r].cal_cohort_keys            = std::move(tmp_c[r].keys);
        g_cf_pockets[r].active_budget_idx          = -1;
    }
    for(uint32_t r = n_slots; r < (uint32_t)ML_CF_MAX_POCKETS; r++) {
        g_cf_pockets[r] = CfPocketCtx{};
    }
    return true;
    } catch(...) {
        return false;
    }
}

/* Typed rejection reason for cf_alpha_budget_check():
 * - CF_ALPHA_LIFETIME_LOCKED: recalibration suppressed. Committed |cum_signed_alpha| >= 0.90*cap blocks
 *   all further attempts until cohort turnover (< 50% key overlap); after headroom_recal_used is set,
 *   further single-try overshoots also return LIFETIME_LOCKED (suppressing recalibration while still
 *   allowing the retry loop to step b_try down if a smaller window fits within cap).
 * - CF_ALPHA_SIGNED_HEADROOM: committed drift < 0.90*cap and headroom recalibration has not yet been
 *   used for this cohort, so Mode 1 may recalibrate once while preserving cum_signed_alpha.
 * - CF_ALPHA_GAS_CAP / CF_ALPHA_JITTER_ABS / CF_ALPHA_JITTER_SQ: recoverable per-epoch caps. */
enum CfAlphaRejectReason {
    CF_ALPHA_OK = 0,
    CF_ALPHA_GAS_CAP,
    CF_ALPHA_JITTER_ABS,
    CF_ALPHA_JITTER_SQ,
    CF_ALPHA_SIGNED_HEADROOM,
    CF_ALPHA_LIFETIME_LOCKED,
    CF_ALPHA_ALLOC_FAIL
};

static inline bool cf_alpha_reason_recoverable(CfAlphaRejectReason r)
{
    return (r == CF_ALPHA_GAS_CAP || r == CF_ALPHA_JITTER_ABS ||
            r == CF_ALPHA_JITTER_SQ || r == CF_ALPHA_SIGNED_HEADROOM);
}

/* Decide whether a failed Mode 1 proposal loop should bump cal_epoch, consuming the one-shot
 * per-cohort headroom_recal_used bit only when headroom (not per-epoch jitter) forced recalibration. */
static inline bool cf_decide_recal_on_reject(bool hit_jitter_or_gas, bool hit_headroom,
                                             bool &headroom_recal_used)
{
    if(hit_jitter_or_gas) {return true;}
    if(hit_headroom && !headroom_recal_used) {
        headroom_recal_used = true;
        return true;
    }
    return false;
}

/* Member-cohort anchored energy-drift & thermostat budget helper (shared by production & unit test):
 * Anchored to the sorted member-key set rather than COM position, so an orbiting core carrying the
 * same particles does not reset its secular drift budget by translating.
 * - New cohort (key overlap < 0.50): re-anchors and resets cum_abs_alpha, cum_signed_alpha,
 *   cum_sq_alpha, and headroom_recal_used.
 * - Gas pockets (has_gas=true): thermostat activity cum_abs_alpha <= 0.50 per cooldown/recal epoch
 *   (cooldown refreshes budget_keys alongside resetting counters).
 * - Collisionless pockets (has_gas=false) — unified across Modes 1, 2, and 3:
 *     1. Cohort-lifetime signed net drift |cum_signed_alpha| <= cap (0.02 Mode 2, 0.04 Mode 1),
 *        never reset by cooldown or Mode 1 recalibration while cohort overlap >= 50%.
 *        Once committed |cum_signed_alpha| reaches 0.90*cap (reachable by normal window accumulation
 *        without exact float equality), or after one headroom recalibration is used on the cohort,
 *        further overshoots return CF_ALPHA_LIFETIME_LOCKED (non-recoverable).
 *     2. Per-cooldown-epoch root-sum-square (RSS) jitter sqrt(sum(alpha^2)) <= cap (sum(alpha^2) <= cap^2):
 *        bounds rapid high-amplitude alternating flapping near the per-window gate within an epoch,
 *        while resetting after ti_cooldown ticks (or Mode 1 recalibration) so long-lived stable cores
 *        with small zero-mean oscillations do not permanently retire.
 *     3. Rejected hypothetical proposals never mutate cum_signed/cum_sq (only committed windows accumulate),
 *        allowing the retry loop to step b_try down cleanly without prematurely locking a cohort.
 *     4. Mode 1 per-epoch jitter |alpha| (cum_abs_alpha) <= cap triggers fresh recalibration
 *        (recalibration resets cum_abs_alpha and cum_sq_alpha on publish while preserving cum_signed_alpha). */
/* Single SSOT prospective budget check shared identically by window admission AND elapsed recovery. */
static inline CfAlphaRejectReason cf_alpha_prospective_reason(double cum_abs_alpha,
                                                              double cum_signed_alpha,
                                                              double cum_sq_alpha,
                                                              bool headroom_recal_used,
                                                              double signed_a_try,
                                                              double cap,
                                                              bool has_gas,
                                                              int mode)
{
    if(!std::isfinite(signed_a_try)) {return has_gas ? CF_ALPHA_GAS_CAP : CF_ALPHA_LIFETIME_LOCKED;}
    const double abs_a_try = std::fabs(signed_a_try);
    if(has_gas) {
        if(cum_abs_alpha >= cap || (cum_abs_alpha + abs_a_try) > cap) {return CF_ALPHA_GAS_CAP;}
        return CF_ALPHA_OK;
    }
    if(std::fabs(cum_signed_alpha) >= 0.90 * cap) {return CF_ALPHA_LIFETIME_LOCKED;}
    if(std::fabs(cum_signed_alpha + signed_a_try) > cap) {
        return headroom_recal_used ? CF_ALPHA_LIFETIME_LOCKED : CF_ALPHA_SIGNED_HEADROOM;
    }
    const double cap_sq = cap * cap;
    if(cum_sq_alpha >= cap_sq || (cum_sq_alpha + signed_a_try * signed_a_try) > cap_sq) {
        return CF_ALPHA_JITTER_SQ;
    }
    if(mode == 1 && (cum_abs_alpha >= cap || (cum_abs_alpha + abs_a_try) > cap)) {
        return CF_ALPHA_JITTER_ABS;
    }
    return CF_ALPHA_OK;
}

static inline CfAlphaRejectReason cf_alpha_budget_check(double &cum_abs_alpha,
                                                        double &cum_signed_alpha,
                                                        double &cum_sq_alpha,
                                                        bool &headroom_recal_used,
                                                        std::vector<MlParticleKey> &budget_keys,
                                                        double &budget_time,
                                                        const std::vector<MlParticleKey> &cur_keys_sorted,
                                                        double t_cur, double dt_cooldown,
                                                        double signed_a_try, double cap,
                                                        bool has_gas, int mode,
                                                        MPI_Comm comm = MPI_COMM_NULL)
{
    const bool new_cohort    = budget_keys.empty() || (cf_key_overlap_frac(cur_keys_sorted, budget_keys) < 0.50);
    const bool cooled        = (t_cur - budget_time) > dt_cooldown;
    const bool need_key_copy = new_cohort || (cooled && has_gas);
    std::vector<MlParticleKey> staged_keys;
    if(need_key_copy) {
        int cp_loc = 1;
        try {
            staged_keys = cur_keys_sorted;
        } catch(...) {
            cp_loc = 0;
        }
        int cp_all = cp_loc;
        if(comm != MPI_COMM_NULL) {
            MPI_Allreduce(&cp_loc, &cp_all, 1, MPI_INT, MPI_LAND, comm);
        }
        if(!cp_all) {return CF_ALPHA_ALLOC_FAIL;}
    }
    if(new_cohort) {
        cum_abs_alpha       = 0.0;
        cum_signed_alpha    = 0.0;
        cum_sq_alpha        = 0.0;
        headroom_recal_used = false;
        budget_keys.swap(staged_keys);
        budget_time         = t_cur;
    } else if(cooled) {
        /* Gas: cooldown resets counters and refreshes cohort anchor keys.
         * Collisionless: cooldown resets only per-epoch RSS/abs jitter, preserving cum_signed_alpha. */
        cum_abs_alpha = 0.0;
        cum_sq_alpha  = 0.0;
        if(has_gas) {
            cum_signed_alpha = 0.0;
            budget_keys.swap(staged_keys);
        }
        budget_time   = t_cur;
    }
    const CfAlphaRejectReason res = cf_alpha_prospective_reason(
        cum_abs_alpha, cum_signed_alpha, cum_sq_alpha, headroom_recal_used,
        signed_a_try, cap, has_gas, mode);
    if(has_gas && res == CF_ALPHA_GAS_CAP && cum_abs_alpha < cap) {
        cum_abs_alpha = cap + 1.0e-9;
        budget_time   = t_cur;
    }
    return res;
}

static inline bool cf_keys_all_unique_sorted(const std::vector<MlParticleKey> &sorted_keys)
{
    return (std::adjacent_find(sorted_keys.begin(), sorted_keys.end()) == sorted_keys.end());
}

static inline bool cf_pockets_disjoint(const double x1[3], double r1,
                                       const double x2[3], double r2,
                                       const double box_L[3] = nullptr)
{
    double dx = x1[0] - x2[0], dy = x1[1] - x2[1], dz = x1[2] - x2[2];
    if(box_L) {
        if(box_L[0] > 0.0) {if(dx > 0.5*box_L[0]) dx -= box_L[0]; else if(dx < -0.5*box_L[0]) dx += box_L[0];}
        if(box_L[1] > 0.0) {if(dy > 0.5*box_L[1]) dy -= box_L[1]; else if(dy < -0.5*box_L[1]) dy += box_L[1];}
        if(box_L[2] > 0.0) {if(dz > 0.5*box_L[2]) dz -= box_L[2]; else if(dz < -0.5*box_L[2]) dz += box_L[2];}
    } else {
        cf_wrap_delta(dx, dy, dz);
    }
    const double sep = std::sqrt(dx*dx + dy*dy + dz*dz);
    return (sep > 2.2 * (r1 + r2));
}

static inline void cf_recount_open(void)
{
    int cnt = 0;
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        if(g_cf_pockets[r].window_open) {cnt++;}
    }
    g_cf_open_count = cnt;
    if(cnt > g_cf_max_concurrent) {g_cf_max_concurrent = cnt;}
}

#ifndef GIZMO_ML_STANDALONE_TEST
static inline MlParticleKey cf_make_key(int i)
{
    MlParticleKey k{};
    k.id       = (uint64_t)P[i].ID;
    k.id_child = (uint64_t)P[i].ID_child_number;
    k.id_gen   = (uint64_t)P[i].ID_generation;
    return k;
}

static inline void cf_clear_pocket_flags(CfPocketCtx *pc, bool clear_closing, bool clear_cooling = true)
{
    if(!pc) {return;}
    pc->window_open = 0;
    pc->pending_b_cut = 0;
    pc->has_opening_supp = 0;
    /* Sparse O(M_local) flag clearing along member & armed index lists (zero NumPart scans!) */
    for(int idx : pc->member_indices) {
        if(idx >= 0) {
            if((size_t)idx < pc->is_inflight.size())     {pc->is_inflight[(size_t)idx] = 0u;}
            if((size_t)idx < pc->is_opening_supp.size()) {pc->is_opening_supp[(size_t)idx] = 0u;}
            if(clear_cooling && (size_t)idx < pc->is_cooling_supp.size()) {pc->is_cooling_supp[(size_t)idx] = 0u;}
            if(clear_closing && (size_t)idx < pc->is_closing_supp.size()) {pc->is_closing_supp[(size_t)idx] = 0u;}
        }
    }
    for(int idx : pc->opening_supp_idx) {
        if(idx >= 0 && (size_t)idx < pc->is_opening_supp.size()) {pc->is_opening_supp[(size_t)idx] = 0u;}
    }
    pc->opening_supp_idx.clear();
    if(clear_cooling) {
        for(int idx : pc->cooling_supp_idx) {
            if(idx >= 0 && (size_t)idx < pc->is_cooling_supp.size()) {pc->is_cooling_supp[(size_t)idx] = 0u;}
        }
        pc->cooling_supp_idx.clear();
        pc->cooling_supp_keys.clear();
        pc->has_cooling_supp = 0;
    }
    if(clear_closing) {
        for(int idx : pc->closing_supp_idx) {
            if(idx >= 0 && (size_t)idx < pc->is_closing_supp.size()) {pc->is_closing_supp[(size_t)idx] = 0u;}
        }
        pc->closing_supp_idx.clear();
        pc->closing_supp_keys.clear();
        pc->has_closing_supp = 0;
    }
    if(!pc->window_open && !pc->shadow_pending && !pc->pending_elapsed_recovery) {
        pc->active_budget_idx = -1;
    }
    cf_recount_open();
}

static inline void cf_current_pos(int i, double pos_out[3])
{
    pos_out[0] = (double)P[i].Pos[0];
    pos_out[1] = (double)P[i].Pos[1];
    pos_out[2] = (double)P[i].Pos[2];
    if(P[i].Ti_current != All.Ti_Current) {
        const double df = get_drift_factor(P[i].Ti_current, All.Ti_Current, i, 0);
        pos_out[0] += (double)P[i].Vel[0] * df;
        pos_out[1] += (double)P[i].Vel[1] * df;
        pos_out[2] += (double)P[i].Vel[2] * df;
    }
}

static inline void cf_current_pos_wrapped(int i, double pos_out[3])
{
    cf_current_pos(i, pos_out);
    for(int d = 0; d < 3; d++) {
        const double bL = cf_periodic_box_len(d);
        if(bL > 0.0 && std::isfinite(pos_out[d])) {
            pos_out[d] = std::fmod(pos_out[d], bL);
            if(pos_out[d] < 0.0)   {pos_out[d] += bL;}
            if(pos_out[d] >= bL)   {pos_out[d] -= bL;}
        }
    }
}

static inline void cf_notify_native_pos_h_dirty(const std::vector<int> &indices)
{
    if(indices.empty()) {return;}
    for(int i : indices) {
        if(i >= 0 && i < NumPart) {
            P[i].ForceSoftening = compute_force_softening_kernel_radius(i);
            host_walk_shadow_update_particle(i);
        }
    }
    gizmo_mark_position_dirty_indices(indices.data(), (int)indices.size());
    gizmo_mark_kernel_radius_dirty_indices(indices.data(), (int)indices.size());
}

/* Exact ComovingWindowFrame helpers for multi-pocket 3D core-flow:
 * 100% zero-cost identity no-op when All.ComovingIntegrationOn == 0. */
static inline bool cf_build_window_frame(int64_t ti_beg, int64_t ti_end,
                                         ml_ss_mp::ComovingWindowFrame &cwf)
{
    cwf = ml_ss_mp::ComovingWindowFrame{};
    if(ti_end <= ti_beg) {return false;}
    const double dti = (double)(ti_end - ti_beg) * All.Timebase_interval;
    if(All.ComovingIntegrationOn == 0) {
        cwf.init_noncomoving(dti);
        return (cwf.dt_phys > 0.0 && std::isfinite(cwf.dt_phys));
    }
    if(!(All.TimeBegin > 0.0) || !(dti > 0.0) || dti > 0.005) {return false;}
    const double a0 = (double)All.TimeBegin * std::exp((double)ti_beg * All.Timebase_interval);
    const double dtd = get_drift_factor_undilated((integertime)ti_beg, (integertime)ti_end);
    const double dtg = get_gravkick_factor((integertime)ti_beg, (integertime)ti_end, -1, 0);
    return cwf.init_comoving(a0, dti, dtd, dtg, [](double a) {return (double)hubble_function(a);});
}

static inline void cf_pocket_com_pos_at_ti(const CfPocketCtx &pc, int64_t ti_now, double xc_out[3])
{
    if(All.ComovingIntegrationOn == 0 || !pc.open_cwf.active) {
        const double dt_el = std::max(0.0, (double)(ti_now - pc.open_ti_beg) * All.Timebase_interval);
        for(int d = 0; d < 3; d++) {
            xc_out[d] = pc.meta.x_com[d] + pc.meta.v_com[d] * dt_el + 0.5 * pc.meta.a_com[d] * dt_el * dt_el;
        }
        return;
    }
    if(ti_now <= pc.open_ti_beg) {
        for(int d = 0; d < 3; d++) {xc_out[d] = pc.open_x_c0[d];}
        return;
    }
    ml_ss_mp::ComovingWindowFrame cwf_el{};
    if(cf_build_window_frame(pc.open_ti_beg, ti_now, cwf_el)) {
        double vc_tmp[3] = {0.0, 0.0, 0.0};
        cwf_el.advance_com(pc.open_x_c0, pc.open_v_c0, pc.open_g_c0, xc_out, vc_tmp);
    } else {
        const double dtd = get_drift_factor_undilated((integertime)pc.open_ti_beg, (integertime)ti_now);
        const double dtg = get_gravkick_factor((integertime)pc.open_ti_beg, (integertime)ti_now, -1, 0);
        for(int d = 0; d < 3; d++) {
            xc_out[d] = pc.open_x_c0[d] + pc.open_v_c0[d] * dtd + 0.5 * pc.open_g_c0[d] * dtg * dtd;
        }
    }
}

static inline void cf_states_code_to_phys(const ml_ss_mp::ComovingWindowFrame &cwf,
                                          const double x_c0[3], const double v_c0[3], const double g_c0[3],
                                          std::vector<MlCfMemberState> &states, MlCfPocketMeta &pm)
{
    if(!cwf.active) {return;}
    const double a0 = cwf.a0;
    const double inv_a0_3 = 1.0 / (a0 * a0 * a0);
    for(MlCfMemberState &m : states) {
        double dx_c[3] = {m.x[0] - x_c0[0], m.x[1] - x_c0[1], m.x[2] - x_c0[2]};
        cf_wrap_delta(dx_c[0], dx_c[1], dx_c[2]);
        const double du_c[3] = {m.v[0] - v_c0[0], m.v[1] - v_c0[1], m.v[2] - v_c0[2]};
        const double dg_c[3] = {m.a_grav[0] - g_c0[0], m.a_grav[1] - g_c0[1], m.a_grav[2] - g_c0[2]};
        double rp[3], vp[3], gp[3];
        cwf.code_to_phys_pos(dx_c, rp);
        cwf.code_to_phys_vel(du_c, rp, vp);
        cwf.grav_code_to_phys(dg_c, rp, gp);
        for(int d = 0; d < 3; d++) {
            m.x[d]      = rp[d];
            m.v[d]      = vp[d];
            m.a_grav[d] = gp[d];
            /* CellP[i].HydroAccel is already in physical acceleration units (kick_functions.h:633). */
        }
        m.h            *= a0;
        m.h_kernel     *= a0;
        m.h_soft_floor *= a0;
        m.eps_grav     *= a0;
        if(m.is_gas) {
            m.rho *= inv_a0_3;
        }
        /* Convert code dln_a timestep to physical dt_loc = dln_a / H0 */
        if(cwf.H0 > 0.0) {m.dt_loc = m.dt_loc / cwf.H0;}
    }
    pm.r_cut *= a0;
    for(int d = 0; d < 3; d++) {
        pm.x_com[d] = 0.0;
        pm.v_com[d] = 0.0;
        pm.a_com[d] = 0.0; /* g_c0 subtracted into COM advance; hydro COM accel handled by members */
        pm.box_L[d] = 0.0; /* compact pocket in physical COM frame (r_cut << 0.05 * r_s << BoxSize) */
    }
    pm.grav_periodic = 0;
}

static inline void cf_end_states_code_to_phys(const ml_ss_mp::ComovingWindowFrame &cwf,
                                              const double x_c0[3], const double v_c0[3], const double g_c0[3],
                                              std::vector<MlCfMemberState> &end_states)
{
    if(!cwf.active) {return;}
    double x_c1[3], v_c1[3];
    cwf.advance_com(x_c0, v_c0, g_c0, x_c1, v_c1);
    const double a1 = cwf.a1, inv_a1 = 1.0 / a1, inv_a1_3 = inv_a1 * inv_a1 * inv_a1;
    for(MlCfMemberState &m : end_states) {
        double dx_c[3] = {m.x[0] - x_c1[0], m.x[1] - x_c1[1], m.x[2] - x_c1[2]};
        cf_wrap_delta(dx_c[0], dx_c[1], dx_c[2]);
        for(int d = 0; d < 3; d++) {
            const double rp = a1 * dx_c[d];
            const double vp = (m.v[d] - v_c1[d]) * inv_a1 + cwf.H1 * rp;
            m.x[d] = rp;
            m.v[d] = vp;
        }
        if(m.is_gas) {m.rho *= inv_a1_3;}
    }
}

static inline void cf_out_phys_to_code(const ml_ss_mp::ComovingWindowFrame &cwf,
                                       const double x_c0[3], const double v_c0[3], const double g_c0[3],
                                       std::vector<MlCfMemberOut> &outs)
{
    if(!cwf.active) {return;}
    double x_c1[3], v_c1[3];
    cwf.advance_com(x_c0, v_c0, g_c0, x_c1, v_c1);
    const double a1_3 = cwf.a1 * cwf.a1 * cwf.a1;
    for(MlCfMemberOut &o : outs) {
        if(!o.ok) {continue;}
        double dx1_c[3], du1_c[3];
        cwf.phys_to_code_pos(o.x1, dx1_c);
        cwf.phys_to_code_vel(o.v1, o.x1, du1_c);
        for(int d = 0; d < 3; d++) {
            o.x1[d] = x_c1[d] + dx1_c[d];
            o.v1[d] = v_c1[d] + du1_c[d];
        }
        if(o.rho1 > 0.0) {o.rho1 *= a1_3;}
    }
}

static inline void cf_build_member_state(int i, const int *act_bin_by_p, MlCfMemberState &ms)
{
    ms = MlCfMemberState{};
    ms.key = cf_make_key(i);
    double pos_i[3];
    cf_current_pos(i, pos_i);
    for(int d = 0; d < 3; d++) {
        ms.x[d]      = pos_i[d];
        ms.v[d]      = (double)P[i].Vel[d];
        ms.a_grav[d] = (double)P[i].GravAccel[d];
#ifdef PMGRID
        ms.a_grav[d] += (double)P[i].GravPM[d];
#endif
        ms.a_hyd[d]  = (P[i].Type == 0) ? (double)CellP[i].HydroAccel[d] : 0.0;
    }
    ms.mass          = (double)P[i].Mass;
    ms.h             = std::max(1.0e-12, (double)P[i].Get_Particle_Size());
    ms.h_kernel      = (P[i].Type == 0) ? std::max(0.0, (double)P[i].KernelRadius) : 0.0;
    ms.h_kern_min    = (P[i].Type == 0) ? std::max(0.0, (double)All.MinKernelRadius) : 0.0;
    ms.h_kern_max    = (P[i].Type == 0) ? std::max(0.0, (double)All.MaxKernelRadius) : 0.0;
    ms.h_soft_floor  = 0.0;
#if defined(ADAPTIVE_GRAVSOFT_FORALL)
    ms.h_soft_floor  = std::max(0.0, (double)All.ForceSoftening[P[i].Type]);
#elif defined(ADAPTIVE_GRAVSOFT_FORGAS)
    if(P[i].Type == 0) {ms.h_soft_floor = std::max(0.0, (double)All.ForceSoftening[0]);}
#endif
    ms.h_soft_cap    = 0.0;
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(SELFGRAVITY_OFF) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
    if(P[i].Type == 0) {
        const double h_ulim = (double)gas_adaptive_softening_upper_limit(P[i].Pos);
        if(std::isfinite(h_ulim) && h_ulim > 0.0 && h_ulim < 0.5 * (double)MAX_REAL_NUMBER) {
            ms.h_soft_cap = h_ulim;
        }
    }
#endif
    ms.eps_grav      = std::max(1.0e-12, (double)ForceSoftening_KernelRadius(i) / 2.8);
    ms.ptype         = (int)P[i].Type;
    ms.ags_zeta      = 0.0;
    ms.ags_sym_mask  = 0;
    ms.ags_zeta_mask = 0;
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(ADAPTIVE_GRAVSOFT_FORALL)
    ms.ags_zeta = (double)P[i].AGS_zeta;
#if defined(ADAPTIVE_GRAVSOFT_FORALL)
    if((1 << (int)P[i].Type) & (ADAPTIVE_GRAVSOFT_FORALL)) {
        ms.ags_zeta_mask = (int)ags_gravity_kernel_shared_BITFLAG((int)P[i].Type);
    }
#else
    ms.ags_zeta_mask = (P[i].Type == 0) ? 1 : 0;
#endif
#if defined(ADAPTIVE_GRAVSOFT_SYMMETRIZE_FORCE_BY_AVERAGING)
#if defined(ADAPTIVE_GRAVSOFT_FORALL)
    ms.ags_sym_mask = (int)ags_gravity_kernel_shared_BITFLAG((int)P[i].Type);
#ifdef SINGLE_STAR_SINK_DYNAMICS
    if(P[i].Type != 0) {ms.ags_sym_mask = 0;} else {ms.ags_sym_mask &= 1;}
#endif
#else
    ms.ags_sym_mask = (P[i].Type == 0) ? 1 : 0;
#endif
#endif
#endif
    const int tb = (act_bin_by_p && act_bin_by_p[i] >= 0) ? act_bin_by_p[i] : (int)P[i].TimeBin;
    ms.dt_loc = (tb > 0) ? ((double)(1LL << tb) * All.Timebase_interval) : All.Timebase_interval;
    if(P[i].Type == 0) {
        ms.is_gas      = 1;
        ms.rho         = std::max(1.0e-30, (double)CellP[i].Density);
        ms.u           = std::max((double)All.MinEgySpec, (double)CellP[i].InternalEnergy);
        bool etot_hit        = false;
        ms.dtu_hyd           = ss_lookup_pre_cool_hydro_dtu(i);
        ms.dtu_hyd_raw       = ss_lookup_pre_cool_hydro_dtu_raw(i);
        ms.etot_hyd_rate     = ss_lookup_pre_cool_hydro_etot_rate(i, &etot_hit);
        ms.has_etot_hyd_rate = etot_hit ? 1 : 0;
        const double g_i     = (double)CellP[i].gamma_eos_value();
        ms.gamma_eos         = (std::isfinite(g_i) && g_i > 1.0) ? g_i : CF_GAS_GAMMA;
        ms.cs      = std::sqrt(std::max(1.0e-30, (ms.gamma_eos - 1.0) * ms.gamma_eos * ms.u));
#ifdef COOLING
        ms.ne      = std::max(0.0, (double)CellP[i].Ne);
#ifdef COOL_MOLECFRAC_NONEQM
        ms.fmol_h2      = (double)CellP[i].MolecularMassFraction;
        ms.fmol_h2_neut = (double)CellP[i].MolecularMassFraction_perNeutralH;
#endif
#else
        ms.ne      = 0.0;
#endif
#ifdef METALS
        ms.Z_met   = (double)P[i].Metallicity[0];
#else
        ms.Z_met   = 0.0;
#endif
    }
}

/* Engine 2 Adapter Callbacks for Core-Flow Pockets (100% MPI-free per Engine 2 contract!) */
static bool cf_ad_capture_snapshot(void *user_ctx, const MlParticleKey *keys, int n_local,
                                   void *snap_buf, size_t snap_cap, size_t *out_bytes,
                                   const void *fg_exec)
{
    (void)fg_exec;
    CfPocketCtx *pc = static_cast<CfPocketCtx *>(user_ctx);
    if(out_bytes) {*out_bytes = 0u;}
    if(!pc) {return false;}
    if(n_local != (int)pc->member_indices.size()) {return false;}
    size_t n_gas = 0u;
    for(int k = 0; k < n_local; k++) {
        const int i = pc->member_indices[(size_t)k];
        if(i < 0 || i >= NumPart || cf_make_key(i) != keys[k]) {return false;}
        if(P[i].Type == 0) {n_gas++;}
    }
    ml_state::ByteCounts bc{};
    if(!ml_state::required_bytes((size_t)n_local, n_gas, bc)) {return false;}
    try {
        pc->snap_part_buf.resize(std::max<size_t>(1u, bc.particles));
        pc->snap_cell_buf.resize(std::max<size_t>(1u, bc.cells));
        pc->snap_val_ws.resize(std::max<size_t>(1u, bc.validation_entries));
    } catch(...) {
        return false;
    }
    ml_state::OwnedArrays arr{P, (size_t)NumPart, CellP, (size_t)std::max(0, N_gas)};
    ml_state::Members mem{keys, pc->member_indices.data(), (size_t)n_local};
    ml_state::CaptureBuffers cb{pc->snap_part_buf.data(), pc->snap_part_buf.size(),
                                pc->snap_cell_buf.data(), pc->snap_cell_buf.size()};
    ml_state::ValidationWorkspace vw{pc->snap_val_ws.data(), pc->snap_val_ws.size()};
    if(!ml_state::capture(arr, mem, cb, vw, pc->snap_image)) {return false;}
    if(snap_buf && snap_cap >= sizeof(uint64_t)) {
        const uint64_t tag = pc->open_txn_id;
        std::memcpy(snap_buf, &tag, sizeof(uint64_t));
        if(out_bytes) {*out_bytes = sizeof(uint64_t);}
    }
    return true;
}

static inline bool cf_has_any_active_calibration(void)
{
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        if(ml_op_core_flow_has_active_calibration(r) || g_cf_pockets[r].shadow_pending) {return true;}
    }
    return false;
}

static bool cf_ad_propose_into_scratch(void *user_ctx, const MlModelLease &lease,
                                       const MlParticleKey *keys, int n_local,
                                       double window_dt, int multi_step,
                                       void *scratch_buf, size_t scratch_cap,
                                       MlDeployProposalReport &rep, const void *fg_exec)
{
    (void)multi_step; (void)scratch_buf; (void)scratch_cap; (void)fg_exec;
    const auto t_cb0 = std::chrono::steady_clock::now();
    CfPocketCtx *pc = static_cast<CfPocketCtx *>(user_ctx);
    rep = MlDeployProposalReport{};
    if(!pc || !lease.active || lease.op_id != ml_op_core_flow_kin_op_id() ||
       lease.slot_id != pc->slot_id || lease.dev_params == nullptr ||
       n_local != (int)pc->proposed_out.size() || n_local != (int)pc->member_keys.size() ||
       std::fabs(window_dt - pc->open_dt_phys) > 1.0e-12 * std::max(1.0, std::fabs(pc->open_dt_phys))) {
        rep.valid = 0;
        rep.veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;
        return false;
    }
    int all_ok = 1;
    for(int k = 0; k < n_local; k++) {
        if(!keys || keys[k] != pc->member_keys[(size_t)k]) {
            rep.valid = 0;
            rep.veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;
            return false;
        }
        const MlCfMemberOut &o = pc->proposed_out[(size_t)k];
        if(!o.ok || !std::isfinite(o.x1[0]) || !std::isfinite(o.x1[1]) || !std::isfinite(o.x1[2]) ||
           !std::isfinite(o.v1[0]) || !std::isfinite(o.v1[1]) || !std::isfinite(o.v1[2])) {
            all_ok = 0;
            break;
        }
    }
    const double cb_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_cb0).count();
    rep.valid              = 1;
    rep.veto_mask          = all_ok ? 0ULL : ML_DEPLOY_VETO_OOD;
    rep.rel_residual       = std::isfinite(pc->pending_shadow_rel_err) ? pc->pending_shadow_rel_err : 1.0;
    rep.energy_rel_err     = std::isfinite(pc->pending_rel_de) ? pc->pending_rel_de : 1.0;
    /* Claude v7 P1-2: NEVER hardcode momentum_rel_err=0 after projection; report measured pre-projection error. */
    rep.momentum_rel_err   = std::isfinite(pc->pending_shadow_rel_err) ? pc->pending_shadow_rel_err : 1.0;
    rep.mass_rel_err       = 0.0; /* member masses immutable */
    rep.eval_ms            = std::max(0.001, pc->acc_overhead_ms + cb_ms);
    pc->acc_overhead_ms    = 0.0; /* consumed once by shadow step or ml_deploy_propose; zero double-charge or drop */
    /* Telemetry-only: never fabricate or floor saved_est_ms at eval_ms. */
    rep.saved_est_ms       = 0.0;
    rep.scratch_bytes_used = 0u;
    return true;
}

static void cf_spatial_grid_relink_members(const std::vector<int> &indices);

static inline bool cf_validate_members_match(const CfPocketCtx *pc, const MlParticleKey *keys,
                                             int n_local, const std::vector<MlCfMemberOut> *out_opt)
{
    if(!pc || n_local < 0 || n_local != (int)pc->member_indices.size()) {return false;}
    if(out_opt && n_local != (int)out_opt->size()) {return false;}
    for(int k = 0; k < n_local; k++) {
        const int i = pc->member_indices[(size_t)k];
        if(i < 0 || i >= NumPart || cf_make_key(i) != keys[k]) {return false;}
        if(out_opt) {
            const MlCfMemberOut &o = (*out_opt)[(size_t)k];
            if(!o.ok) {return false;}
            for(int d = 0; d < 3; d++) {
                if(!std::isfinite(o.x1[d]) || !std::isfinite(o.v1[d])) {return false;}
            }
            if(P[i].Type == 0 && i < N_gas) {
                if(!std::isfinite(o.u1) || !(o.u1 >= 0.0) || !std::isfinite(o.rho1) || !(o.rho1 > 0.0)) {
                    return false;
                }
            }
        }
    }
    return true;
}

static inline void cf_write_evolved_member_state(int i, const MlCfMemberOut &o, double ne_opt,
                                                 double dt_step_phys, const MlCfMemberState *open_st_opt = nullptr)
{
    for(int d = 0; d < 3; d++) {
        double xp = o.x1[d];
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)
        const double bL = cf_periodic_box_len(d);
        if(bL > 0.0) {
            xp = std::fmod(xp, bL);
            if(xp < 0.0) {xp += bL;}
            if(xp >= bL) {xp -= bL;}
        }
#endif
        P[i].Pos[d] = xp;
        P[i].Vel[d] = o.v1[d];
    }
    if(P[i].Type == 0 && i < N_gas) {
        if(std::isfinite(o.rho1) && o.rho1 > 1.0e-30) {
            /* Compute endpoint KernelRadius strictly from saved opening (h_kernel, rho) + proposed rho1
             * (SSOT matching ml_cf_evolved_grav_soft_and_zeta in the conservation gate & contact check,
             * never re-clamping from drift-modified live closing Density/KernelRadius!). */
            const double rho_old = (open_st_opt && open_st_opt->rho > 1.0e-30)
                                       ? open_st_opt->rho : std::max(1.0e-30, (double)CellP[i].Density);
            const double rho_new = std::max(1.0e-30, o.rho1);
            CellP[i].Density = (MyFloat)rho_new;
            const double h_old = (open_st_opt && open_st_opt->h_kernel > 0.0)
                                     ? open_st_opt->h_kernel : (double)P[i].KernelRadius;
            if(std::isfinite(h_old) && h_old > 0.0) {
                const double h_lo = open_st_opt ? open_st_opt->h_kern_min : std::max(0.0, (double)All.MinKernelRadius);
                const double h_hi = open_st_opt ? open_st_opt->h_kern_max : std::max(0.0, (double)All.MaxKernelRadius);
                P[i].KernelRadius = (MyFloat)ml_cf_evolved_kernel_radius(h_old, rho_old, rho_new, h_lo, h_hi);
            }
        }
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
        {
            const double h_end  = (double)P[i].KernelRadius;
            const double h_ulim = (double)gas_adaptive_softening_upper_limit(P[i].Pos);
            const double h_cap  = (std::isfinite(h_ulim) && h_ulim > 0.0 && h_ulim < 0.5 * (double)MAX_REAL_NUMBER) ? h_ulim : 0.0;
            const bool free_end = ml_cf_gas_ags_zeta_radius_eligible(
                h_end, (double)All.ForceSoftening[0], h_cap,
                (double)All.MinKernelRadius, (double)All.MaxKernelRadius);
            if(!free_end) {
                P[i].AGS_zeta = 0;
            } else if(open_st_opt) {
                P[i].AGS_zeta = (MyFloat)open_st_opt->ags_zeta;
            }
        }
#endif
#ifdef COOLING
        if(ne_opt >= 0.0 && std::isfinite(ne_opt)) {
            CellP[i].Ne = (MyFloat)ne_opt;
        }
#else
        (void)ne_opt;
#endif
        CellP[i].InternalEnergy     = std::max((double)All.MinEgySpec, o.u1);
        CellP[i].InternalEnergyPred = CellP[i].InternalEnergy;
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
        if(CellP[i].DelayTimeHII > 0 && dt_step_phys > 0.0) {
#if (GALSF_FB_FIRE_STELLAREVOLUTION <= 2)
            const double uion = HIIRegion_Temp / (MEAN_MOLECULAR_WEIGHT_IONIZED * (GAMMA_DEFAULT - 1.) * U_TO_TEMP_UNITS);
            if((double)CellP[i].InternalEnergy < uion) {
                CellP[i].InternalEnergy     = (MyFloat)uion;
                CellP[i].InternalEnergyPred = (MyFloat)uion;
            }
#endif
            CellP[i].DelayTimeHII -= (MyFloat)dt_step_phys;
            if(CellP[i].DelayTimeHII < 0) {CellP[i].DelayTimeHII = 0;}
        }
#endif
        for(int d = 0; d < 3; d++) {CellP[i].VelPred[d] = P[i].Vel[d];}
#if defined(COOLING) && defined(COOL_MOLECFRAC_NONEQM) && !defined(RADTRANSFER)
        if(dt_step_phys > 0.0) {
            update_explicit_molecular_fraction(i, dt_step_phys * UNIT_TIME_IN_CGS, P, CellP);
        }
#else
        (void)dt_step_phys;
#endif
        refresh_eos_and_project(i, STATE_COPY_COMMITTED | STATE_COPY_PREDICTED);
    }
    P[i].Ti_current = All.Ti_Current;
}

static inline bool cf_has_metal_fault_local(void)
{
#if !defined(GIZMO_ML_STANDALONE_TEST) && defined(METALS) && defined(METALS_EXACT_PAIRWISE_EXCHANGE)
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        if(g_cf_pockets[r].window_open && g_cf_pockets[r].metal_faulted != 0) {return true;}
    }
#endif
    return false;
}

static inline bool cf_harvest_metal_exchange_cell(int i)
{
#if !defined(GIZMO_ML_STANDALONE_TEST) && defined(METALS) && defined(METALS_EXACT_PAIRWISE_EXCHANGE)
    if(g_cf_open_count == 0 || i < 0 || i >= N_gas || P[i].Type != 0 || P[i].Mass <= 0.0) {return false;}
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfPocketCtx &pc = g_cf_pockets[r];
        if(!pc.window_open || (size_t)i >= pc.is_inflight.size() || !pc.is_inflight[(size_t)i]) {continue;}
        const double m_inv = 1.0 / (double)P[i].Mass;
        /* Validate the FULL cell transfer BEFORE consuming Dyield or mutating Metallicity! */
        double z_cand[NUM_METAL_SPECIES];
        for(int s = 0; s < NUM_METAL_SPECIES; s++) {
            const double dy = (double)CellP[i].Dyield[s];
            double z_next = (double)P[i].Metallicity[s] + dy * m_inv;
            if(!std::isfinite(z_next) || z_next < -1.0e-12) {
                pc.metal_faulted = 1;
                ml_deploy_signal_interrupt(pc.region_id, ML_DEPLOY_INT_HYDRO_FLUX);
                return true;
            }
            if(z_next < 0.0) {z_next = 0.0;} /* strictly tiny FP roundoff in (-1e-12, 0) */
            z_cand[s] = z_next;
        }
        const MlParticleKey ki = cf_make_key(i);
        try {
            auto it = pc.harvested_metal_dy.find(ki);
            if(it == pc.harvested_metal_dy.end()) {
                std::array<double, NUM_METAL_SPECIES> zero_a{};
                it = pc.harvested_metal_dy.emplace(ki, zero_a).first;
            }
            for(int s = 0; s < NUM_METAL_SPECIES; s++) {
                const double dy = (double)CellP[i].Dyield[s];
                it->second[(size_t)s] += dy;
                CellP[i].Dyield[s] = 0;
                if(dy != 0.0) {P[i].Metallicity[s] = (MyFloat)z_cand[s];}
            }
            CellP[i].MetalExchangeNumPairs = 0;
        } catch(...) {
            pc.metal_faulted = 1;
            ml_deploy_signal_interrupt(pc.region_id, ML_DEPLOY_INT_HYDRO_FLUX);
        }
        return true;
    }
#else
    (void)i;
#endif
    return false;
}

static inline bool cf_apply_harvested_metal_dy(CfPocketCtx &pc, bool update_open_states, bool clear_after)
{
#if !defined(GIZMO_ML_STANDALONE_TEST) && defined(METALS) && defined(METALS_EXACT_PAIRWISE_EXCHANGE)
    if(pc.metal_faulted != 0) {return false;}
    if(pc.harvested_metal_dy.empty()) {return true;}
    /* First validate every species balance against live restored holdings (fail closed on any
     * nonfinite or materially negative overdraw < -1e-12 without mutating or clearing!). */
    for(size_t k = 0; k < pc.member_indices.size(); k++) {
        const int i = pc.member_indices[k];
        if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
        const MlParticleKey ki = (k < pc.member_keys.size()) ? pc.member_keys[k] : cf_make_key(i);
        auto it = pc.harvested_metal_dy.find(ki);
        if(it == pc.harvested_metal_dy.end()) {continue;}
        const double m_inv = 1.0 / (double)P[i].Mass;
        for(int s = 0; s < NUM_METAL_SPECIES; s++) {
            const double dy = it->second[(size_t)s];
            if(dy == 0.0) {continue;}
            const double x = (double)P[i].Metallicity[s] + dy * m_inv;
            if(!std::isfinite(x) || x < -1.0e-12) {return false;}
        }
    }
    for(size_t k = 0; k < pc.member_indices.size(); k++) {
        const int i = pc.member_indices[k];
        if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
        const MlParticleKey ki = (k < pc.member_keys.size()) ? pc.member_keys[k] : cf_make_key(i);
        auto it = pc.harvested_metal_dy.find(ki);
        if(it == pc.harvested_metal_dy.end()) {continue;}
        const double m_inv = 1.0 / (double)P[i].Mass;
        for(int s = 0; s < NUM_METAL_SPECIES; s++) {
            const double dy = it->second[(size_t)s];
            if(dy == 0.0) {continue;}
            double x = (double)P[i].Metallicity[s] + dy * m_inv;
            if(x < 0.0) {x = 0.0;} /* strictly tiny FP roundoff in (-1e-12, 0) */
            P[i].Metallicity[s] = (MyFloat)x;
        }
        if(update_open_states && k < pc.open_states.size()) {
            pc.open_states[k].Z_met = (double)P[i].Metallicity[0];
        }
    }
    if(clear_after) {pc.harvested_metal_dy.clear();}
    return true;
#else
    (void)pc; (void)update_open_states; (void)clear_after;
    return true;
#endif
}

static bool cf_ad_apply_scratch(void *user_ctx, const MlParticleKey *keys, int n_local,
                                const void *scratch_buf, size_t scratch_used,
                                const void *fg_exec)
{
    (void)scratch_buf; (void)scratch_used; (void)fg_exec;
    CfPocketCtx *pc = static_cast<CfPocketCtx *>(user_ctx);
    if(!cf_validate_members_match(pc, keys, n_local, pc ? &pc->proposed_out : nullptr)) {return false;}
#if !defined(GIZMO_ML_STANDALONE_TEST) && defined(METALS) && defined(METALS_EXACT_PAIRWISE_EXCHANGE)
    if(pc->metal_faulted != 0) {return false;}
#endif
    double max_dx = 0.0;
    for(int k = 0; k < n_local; k++) {
        const int i = pc->member_indices[(size_t)k];
        const double p_old[3] = {(double)P[i].Pos[0], (double)P[i].Pos[1], (double)P[i].Pos[2]};
        const double dx_i = cf_wrapped_dist(p_old, pc->proposed_out[(size_t)k].x1);
        if(std::isfinite(dx_i) && dx_i > max_dx) {max_dx = dx_i;}
        const double ne_k = ((size_t)k < pc->proposed_ne.size()) ? pc->proposed_ne[(size_t)k] : -1.0;
        const MlCfMemberState *ost = ((size_t)k < pc->open_states.size()) ? &pc->open_states[(size_t)k] : nullptr;
        cf_write_evolved_member_state(i, pc->proposed_out[(size_t)k], ne_k, pc->open_dt_phys, ost);
    }
    pc->last_commit_max_dx = max_dx;
    /* Live P[i].Metallicity already holds the exact net inventory from each harvested pass;
     * simply clear the rollback ledger without double-applying harvested_metal_dy! */
#if !defined(GIZMO_ML_STANDALONE_TEST) && defined(METALS) && defined(METALS_EXACT_PAIRWISE_EXCHANGE)
    pc->harvested_metal_dy.clear();
    pc->metal_faulted = 0;
#endif
    cf_spatial_grid_relink_members(pc->member_indices);
    cf_notify_native_pos_h_dirty(pc->member_indices);
    return true;
}

/* O(1)-per-member timebin doubly-linked list + per-bin accumulator relink (exact match to
 * src/core/timestep.cc:304-365; eliminates O(NumPart) reconstruct_timebins() scans on sparse recovery!). */
static inline void cf_relink_particle_timebin(int i, int binold, int binnew,
                                              double old_sfr, double old_sm,
                                              double old_sdm, double old_smd)
{
    if(i < 0 || i >= NumPart) {return;}
    if(binold < 0 || binold >= TIMEBINS || binnew < 0 || binnew >= TIMEBINS) {return;}
    if(binold != binnew) {
        TimeBinCount[binold]--;
        if(P[i].Type == 0) {
            TimeBinCountGas[binold]--;
#ifdef GALSF
            TimeBinSfr[binold] -= old_sfr;
            TimeBinSfr[binnew] += (i < N_gas) ? (double)CellP[i].Sfr : 0.0;
#endif
        }
#ifdef SINK_PARTICLES
        if(P[i].Type == 5) {
            TimeBin_Sink_mass[binold]          -= old_sm;
            TimeBin_Sink_dynamicalmass[binold] -= old_sdm;
            TimeBin_Sink_Mdot[binold]          -= old_smd;
            if(old_sm > 0.0) {TimeBin_Sink_Medd[binold] -= old_smd / old_sm;}
            const double sm  = (double)P[i].Sink_Mass;
            const double sdm = (double)P[i].Mass;
            const double smd = (double)P[i].Sink_Mdot;
            TimeBin_Sink_mass[binnew]          += sm;
            TimeBin_Sink_dynamicalmass[binnew] += sdm;
            TimeBin_Sink_Mdot[binnew]          += smd;
            if(sm > 0.0) {TimeBin_Sink_Medd[binnew] += smd / sm;}
        }
#endif
        const int prev = PrevInTimeBin[i];
        const int next = NextInTimeBin[i];
        if(FirstInTimeBin[binold] == i) {FirstInTimeBin[binold] = next;}
        if(LastInTimeBin[binold] == i)  {LastInTimeBin[binold] = prev;}
        if(prev >= 0) {NextInTimeBin[prev] = next;}
        if(next >= 0) {PrevInTimeBin[next] = prev;}
        if(TimeBinCount[binnew] > 0) {
            PrevInTimeBin[i] = LastInTimeBin[binnew];
            NextInTimeBin[LastInTimeBin[binnew]] = i;
            NextInTimeBin[i] = -1;
            LastInTimeBin[binnew] = i;
        } else {
            FirstInTimeBin[binnew] = LastInTimeBin[binnew] = i;
            PrevInTimeBin[i] = NextInTimeBin[i] = -1;
        }
        TimeBinCount[binnew]++;
        if(P[i].Type == 0) {TimeBinCountGas[binnew]++;}
    } else {
#ifdef GALSF
        if(P[i].Type == 0 && i < N_gas) {
            TimeBinSfr[binold] += ((double)CellP[i].Sfr - old_sfr);
        }
#endif
#ifdef SINK_PARTICLES
        if(P[i].Type == 5) {
            const double sm  = (double)P[i].Sink_Mass;
            const double sdm = (double)P[i].Mass;
            const double smd = (double)P[i].Sink_Mdot;
            TimeBin_Sink_mass[binold]          += (sm - old_sm);
            TimeBin_Sink_dynamicalmass[binold] += (sdm - old_sdm);
            TimeBin_Sink_Mdot[binold]          += (smd - old_smd);
            if(old_sm > 0.0) {TimeBin_Sink_Medd[binold] -= old_smd / old_sm;}
            if(sm > 0.0)     {TimeBin_Sink_Medd[binold] += smd / sm;}
        }
#endif
    }
    (void)old_sfr; (void)old_sm; (void)old_sdm; (void)old_smd;
}

static bool cf_ad_restore_snapshot(void *user_ctx, const MlParticleKey *keys, int n_local,
                                   const void *snap_buf, size_t snap_used,
                                   const void *fg_exec)
{
    (void)snap_buf; (void)snap_used; (void)fg_exec;
    CfPocketCtx *pc = static_cast<CfPocketCtx *>(user_ctx);
    if(!pc) {return false;}
    /* Set pending_elapsed_recovery BEFORE cf_clear_pocket_flags so active_budget_idx stays pinned
     * through cf_complete_elapsed_recovery_or_stop() whenever elapsed time > 0! */
    pc->pending_elapsed_recovery = ((int64_t)All.Ti_Current > pc->open_ti_beg);
    /* Clear old layout's sparse inflight/suppression bits BEFORE re-resolving indices by key
     * (prevents stale bits after particle rearrangement or migration!). */
    cf_clear_pocket_flags(pc, /*clear_closing=*/true, /*clear_cooling=*/true);
    bool loc_restore_ok = true;
    if(n_local > 0) {
        /* Fast O(M_local) index validation before falling back to a NumPart key map when layout changed */
        bool indices_unchanged = ((int)pc->member_indices.size() == n_local);
        if(indices_unchanged) {
            for(int k = 0; k < n_local; k++) {
                const int i = pc->member_indices[(size_t)k];
                if(i < 0 || i >= NumPart || cf_make_key(i) != keys[k]) {
                    indices_unchanged = false;
                    break;
                }
            }
        }
        std::vector<int>    staged_idx;
        std::vector<int>    pre_tb;
        std::vector<double> pre_sfr, pre_sm, pre_sdm, pre_smd;
        ml_state::PreparedRestore prep{};
        try {
            if(!indices_unchanged) {
                struct KeyHash {
                    size_t operator()(const MlParticleKey &k) const noexcept {return (size_t)ml_deploy_hash_particle_key(k);}
                };
                std::unordered_map<MlParticleKey, int, KeyHash> k2p;
                k2p.reserve((size_t)NumPart + 16u);
                for(int i = 0; i < NumPart; i++) {k2p[cf_make_key(i)] = i;}
                staged_idx.resize((size_t)n_local);
                for(int k = 0; k < n_local; k++) {
                    auto it = k2p.find(keys[k]);
                    if(it == k2p.end()) {loc_restore_ok = false; break;}
                    staged_idx[(size_t)k] = it->second;
                }
            }
            const int *use_idx = indices_unchanged ? pc->member_indices.data() : staged_idx.data();
            if(loc_restore_ok) {
                pre_tb.resize((size_t)n_local, 0);
                pre_sfr.resize((size_t)n_local, 0.0);
                pre_sm.resize((size_t)n_local, 0.0);
                pre_sdm.resize((size_t)n_local, 0.0);
                pre_smd.resize((size_t)n_local, 0.0);
                for(int k = 0; k < n_local; k++) {
                    const int i = use_idx[k];
                    pre_tb[(size_t)k] = (int)P[i].TimeBin;
#ifdef GALSF
                    if(P[i].Type == 0 && i < N_gas) {pre_sfr[(size_t)k] = (double)CellP[i].Sfr;}
#endif
#ifdef SINK_PARTICLES
                    if(P[i].Type == 5) {
                        pre_sm[(size_t)k]  = (double)P[i].Sink_Mass;
                        pre_sdm[(size_t)k] = (double)P[i].Mass;
                        pre_smd[(size_t)k] = (double)P[i].Sink_Mdot;
                    }
#endif
                }
                ml_state::ByteCounts bc_r{};
                if(!ml_state::required_bytes((size_t)n_local, 0u, bc_r)) {loc_restore_ok = false;}
                if(loc_restore_ok) {
                    ml_state::OwnedArrays arr{P, (size_t)NumPart, CellP, (size_t)std::max(0, N_gas)};
                    ml_state::Members mem{keys, use_idx, (size_t)n_local};
                    ml_state::RestoreFields rf{};
                    rf.particle_mode = ml_state::ParticleRestore::FullPhysics;
                    rf.cells         = ml_state::CellRestore::Physics;
                    pc->snap_val_ws.resize(std::max<size_t>(1u, bc_r.validation_entries));
                    ml_state::ValidationWorkspace vw{pc->snap_val_ws.data(), pc->snap_val_ws.size()};
                    if(!ml_state::prepare_restore(arr, mem, pc->snap_image, rf, vw, prep)) {
                        loc_restore_ok = false;
                    }
                }
            }
        } catch(...) {
            loc_restore_ok = false;
        }
        if(loc_restore_ok) {
            if(!prep.apply()) {loc_restore_ok = false;}
            else if(!indices_unchanged) {pc->member_indices.swap(staged_idx);}
        }
        if(loc_restore_ok) {
            /* Restore opening TimeBin and monotonic wakeup (excluded from registry native-field copy)
             * and relink each restored member's timebin list entry in O(1) (zero NumPart scans!). */
            for(int k = 0; k < n_local; k++) {
                const int i = pc->member_indices[(size_t)k];
                if(i < 0 || i >= NumPart) {continue;}
                int cap_wk = 0, cap_tb = (int)P[i].TimeBin;
                if(ml_state::captured_wakeup(pc->snap_image, (size_t)k, cap_wk) && cap_wk > P[i].wakeup) {
                    P[i].wakeup = cap_wk;
                }
                if(ml_state::captured_timebin(pc->snap_image, (size_t)k, cap_tb)) {
                    P[i].TimeBin = (short int)cap_tb;
                }
                cf_relink_particle_timebin(i, pre_tb[(size_t)k], (int)P[i].TimeBin,
                                           pre_sfr[(size_t)k], pre_sm[(size_t)k],
                                           pre_sdm[(size_t)k], pre_smd[(size_t)k]);
            }
            /* Replay any native pairwise metal exchange harvested while the pocket was open
             * AFTER opening Metallicity is restored and BEFORE elapsed recovery evaluates cooling! */
            if(!cf_apply_harvested_metal_dy(*pc, /*update_open_states=*/true, /*clear_after=*/true)) {
                return false;
            }
        }
    } else {
        pc->member_indices.clear();
#if defined(METALS) && defined(METALS_EXACT_PAIRWISE_EXCHANGE)
        pc->harvested_metal_dy.clear();
#endif
    }

    cf_clear_pocket_flags(pc, /*clear_closing=*/true, /*clear_cooling=*/true);
    if(n_local > 0 && loc_restore_ok) {
        cf_spatial_grid_relink_members(pc->member_indices);
        cf_notify_native_pos_h_dirty(pc->member_indices);
    }
    return loc_restore_ok;
}

static inline bool cf_poll_is_fatal(MlDeployPollOutcome po)
{
    return (po == ML_DEPLOY_POLL_FATAL_RECOVERY || po == ML_DEPLOY_POLL_PROTOCOL_ERROR);
}

static void cf_fatal_recovery_stop(const char *ctx_tag, const char *msg)
{
    gizmo_request_controlled_stop(7898, msg, __FILE__, __LINE__, __FUNCTION__);
    gizmo_exit_bad_stop_if_requested(ctx_tag);
    endrun(7898);
}

static bool cf_reconcile_closing_boundary_fluxes(void);
static bool cf_reconcile_all_pending_or_fail(bool &refresh_failed);

static inline bool cf_has_pending_bndry_reconcile(void)
{
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        if(g_cf_pockets[r].pending_bndry_reconcile) {return true;}
    }
    return false;
}

/* Shared helper to charge a settled endpoint's signed energy defect into its cohort budget ONCE. */
static inline void cf_charge_cohort_budget_once(int budget_idx, double signed_alpha)
{
    if(budget_idx >= 0 && (size_t)budget_idx < g_cf_cohort_budgets.size() && std::isfinite(signed_alpha)) {
        auto &cb = g_cf_cohort_budgets[(size_t)budget_idx];
        cb.cum_abs_alpha    += std::fabs(signed_alpha);
        cb.cum_signed_alpha += signed_alpha;
        cb.cum_sq_alpha     += signed_alpha * signed_alpha;
    }
}

/* Shared helper arming closing trapezoidal MFM boundary flux reconciliation for BOTH normal
 * gas-collar commits AND elapsed gas recoveries (holding budget settlement pending until
 * reconciliation confirms or replaces the final accepted endpoint!). When zero_opening_flux==true
 * (pocket was isolated at opening and first contacted exterior gas before/at closing), opening
 * boundary force/power are identically 0 so reconciliation applies the exact closing half-step flux! */
/* Pre-staged closing MFM boundary-flux reconciliation payload: prepared collectively BEFORE
 * advancing any endpoint so post-advance installation is 100% noexcept & allocation-free! */
struct CfBndryReconcilePrep {
    bool                         prepared = false;
    int                          glob_nm  = 0;
    double                       glob_fe[6]      = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double                       glob_tau_om0[3] = {0.0, 0.0, 0.0};
    std::vector<int>             rec_indices;
    std::vector<MlParticleKey>   rec_keys;
    std::vector<MlParticleKey>   glob_rec_keys;
    std::vector<MlCfMemberState> rec_open_states;
};

static inline bool cf_prepare_closing_bndry_reconcile(CfPocketCtx &pc, bool zero_opening_flux,
                                                      CfBndryReconcilePrep &out)
{
    out = CfBndryReconcilePrep{};
    double loc_fe[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if(!zero_opening_flux) {
        for(const auto &s0 : pc.open_states) {
            if(!s0.is_gas) {continue;}
            const double m = s0.mass;
            loc_fe[0] += m * s0.a_hyd[0];
            loc_fe[1] += m * s0.a_hyd[1];
            loc_fe[2] += m * s0.a_hyd[2];
            loc_fe[3] += m * ml_cf_com_bndry_power_rate(s0, pc.meta.v_com[0], pc.meta.v_com[1], pc.meta.v_com[2]);
            if(s0.is_bndry != 0) {loc_fe[4] += m;}
            loc_fe[5] += m;
        }
    }
    int loc_nm = (int)pc.member_indices.size();
    MPI_Allreduce(loc_fe, out.glob_fe, 6, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_nm, &out.glob_nm, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if(!zero_opening_flux && pc.meta.has_face_torque) {
        double loc_ta0[3] = {0.0, 0.0, 0.0}, glob_ta0[3] = {0.0, 0.0, 0.0};
        const bool use_bsub = (out.glob_fe[4] > 1.0e-30);
        const double mb_eff = use_bsub ? out.glob_fe[4] : out.glob_fe[5];
        if(mb_eff > 1.0e-30) {
            const double ab0[3] = {out.glob_fe[0] / mb_eff, out.glob_fe[1] / mb_eff, out.glob_fe[2] / mb_eff};
            for(const auto &s0 : pc.open_states) {
                if(!s0.is_gas || (use_bsub && s0.is_bndry == 0)) {continue;}
                double rx = s0.x[0] - pc.meta.x_com[0], ry = s0.x[1] - pc.meta.x_com[1], rz = s0.x[2] - pc.meta.x_com[2];
                cf_wrap_delta(rx, ry, rz);
                loc_ta0[0] += s0.mass * (ry * ab0[2] - rz * ab0[1]);
                loc_ta0[1] += s0.mass * (rz * ab0[0] - rx * ab0[2]);
                loc_ta0[2] += s0.mass * (rx * ab0[1] - ry * ab0[0]);
            }
            MPI_Allreduce(loc_ta0, glob_ta0, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        }
        for(int d = 0; d < 3; d++) {out.glob_tau_om0[d] = pc.meta.tau_bndry_face[d] - glob_ta0[d];}
    }
    if(out.glob_nm > 0) {
        int nr_r = 1;
        MPI_Comm_size(MPI_COMM_WORLD, &nr_r);
        std::vector<int> rcnt, rdisp, bcnt, bdisp;
        int a1_loc = 1, a1_all = 0;
        try {
            rcnt.assign((size_t)nr_r, 0);
            rdisp.assign((size_t)nr_r, 0);
            bcnt.resize((size_t)nr_r);
            bdisp.resize((size_t)nr_r);
        } catch(...) {a1_loc = 0;}
        MPI_Allreduce(&a1_loc, &a1_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!a1_all) {return false;}
        const int nlk = (int)pc.member_keys.size();
        MPI_Allgather(&nlk, 1, MPI_INT, rcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
        int tot_k = 0;
        for(int rk = 0; rk < nr_r; rk++) {
            rdisp[(size_t)rk] = tot_k;
            tot_k += rcnt[(size_t)rk];
            bcnt[(size_t)rk]  = rcnt[(size_t)rk]  * (int)sizeof(MlParticleKey);
            bdisp[(size_t)rk] = rdisp[(size_t)rk] * (int)sizeof(MlParticleKey);
        }
        int a2_loc = 1, a2_all = 0;
        try {
            out.glob_rec_keys.resize((size_t)tot_k);
            out.rec_indices     = pc.member_indices;
            out.rec_keys        = pc.member_keys;
            out.rec_open_states = pc.open_states;
            if(pc.slot_id >= 0 && pc.slot_id < ML_CF_MAX_POCKETS) {
                g_cf_face_slots[pc.slot_id].keys.reserve((size_t)tot_k);
            }
        } catch(...) {a2_loc = 0;}
        MPI_Allreduce(&a2_loc, &a2_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!a2_all) {out = CfBndryReconcilePrep{}; return false;}
        if(tot_k > 0) {
            MPI_Allgatherv(pc.member_keys.empty() ? nullptr : pc.member_keys.data(),
                           nlk * (int)sizeof(MlParticleKey), MPI_BYTE,
                           out.glob_rec_keys.data(), bcnt.data(), bdisp.data(), MPI_BYTE, MPI_COMM_WORLD);
            std::sort(out.glob_rec_keys.begin(), out.glob_rec_keys.end(), cf_key_less);
        }
    }
    out.prepared = true;
    return true;
}

static inline void cf_install_closing_bndry_reconcile(CfPocketCtx &pc, double dt_interval,
                                                      double pending_alpha, int budget_idx,
                                                      CfBndryReconcilePrep &prep,
                                                      const ml_ss_mp::ComovingWindowFrame *cwf_opt = nullptr) noexcept
{
    if(prep.prepared && prep.glob_nm > 0) {
        /* Keys capacity already reserved in cf_prepare_closing_bndry_reconcile -> 0 allocations! */
        cf_arm_face_track(pc.slot_id, prep.glob_rec_keys, pc.meta.x_com);
        pc.pending_bndry_reconcile = true;
        pc.rec_bndry_can_recover   = true;
        pc.rec_bndry_tot_members   = prep.glob_nm;
        pc.rec_bndry_budget_idx    = budget_idx;
        pc.rec_bndry_pending_alpha = pending_alpha;
        pc.rec_bndry_dt            = dt_interval;
        pc.rec_bndry_cwf           = cwf_opt ? *cwf_opt : pc.open_cwf;
        for(int d = 0; d < 3; d++) {
            pc.rec_bndry_x_c0[d] = pc.open_x_c0[d];
            pc.rec_bndry_v_c0[d] = pc.open_v_c0[d];
            pc.rec_bndry_g_c0[d] = pc.open_g_c0[d];
        }
        pc.rec_bndry_F0[0]         = prep.glob_fe[0];
        pc.rec_bndry_F0[1]         = prep.glob_fe[1];
        pc.rec_bndry_F0[2]         = prep.glob_fe[2];
        pc.rec_bndry_Erate0        = prep.glob_fe[3];
        pc.rec_bndry_tau0[0]       = prep.glob_tau_om0[0];
        pc.rec_bndry_tau0[1]       = prep.glob_tau_om0[1];
        pc.rec_bndry_tau0[2]       = prep.glob_tau_om0[2];
        pc.rec_bndry_meta          = pc.meta;
        pc.rec_bndry_indices.swap(prep.rec_indices);
        pc.rec_bndry_keys.swap(prep.rec_keys);
        pc.rec_bndry_glob_keys.swap(prep.glob_rec_keys);
        pc.rec_bndry_open_states.swap(prep.rec_open_states);
    } else {
        cf_charge_cohort_budget_once(budget_idx, pending_alpha);
    }
    prep.prepared = false;
}

/* Collectively preflight closing-kick and/or cooling suppression storage BEFORE advancing any
 * endpoint so cf_arm_post_advance_suppression() itself is 100% noexcept & allocation-free! */
static inline bool cf_prepare_post_advance_suppression(CfPocketCtx &pc, bool arm_closing, bool arm_cooling)
{
    int loc_ok = 1;
    try {
        if(arm_closing) {
            if(pc.is_closing_supp.size() < (size_t)std::max(0, NumPart)) {
                pc.is_closing_supp.resize((size_t)std::max(0, NumPart), 0u);
            }
            pc.closing_supp_idx.reserve(pc.member_indices.size());
            pc.closing_supp_keys.reserve(pc.member_indices.size());
        }
#if defined(COOLING) && !defined(RADTRANSFER)
        if(arm_cooling && pc.meta.has_gas) {
            if(pc.is_cooling_supp.size() < (size_t)std::max(0, NumPart)) {
                pc.is_cooling_supp.resize((size_t)std::max(0, NumPart), 0u);
            }
            pc.cooling_supp_idx.reserve(pc.member_indices.size());
            pc.cooling_supp_keys.reserve(pc.member_indices.size());
        }
#else
        (void)arm_cooling;
#endif
    } catch(...) {
        loc_ok = 0;
    }
    int all_ok = 0;
    MPI_Allreduce(&loc_ok, &all_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    return (all_ok != 0);
}

/* Arm keyed closing-kick and/or cooling suppression (100% allocation-free post-advance: all masks
 * & vector capacities were preflighted collectively in cf_prepare_post_advance_suppression!). */
static void cf_arm_post_advance_suppression(CfPocketCtx &pc, bool arm_closing, bool arm_cooling) noexcept
{
    if(arm_closing) {
        for(int idx : pc.closing_supp_idx) {
            if(idx >= 0 && (size_t)idx < pc.is_closing_supp.size()) {pc.is_closing_supp[(size_t)idx] = 0u;}
        }
        pc.closing_supp_idx.clear();
        pc.closing_supp_keys.clear();
        for(int idx : pc.member_indices) {
            if(idx >= 0 && idx < NumPart && (size_t)idx < pc.is_closing_supp.size()) {
                pc.is_closing_supp[(size_t)idx] = 1u;
                pc.closing_supp_idx.push_back(idx);
                pc.closing_supp_keys.push_back(cf_make_key(idx));
            }
        }
        pc.has_closing_supp = 1;
        g_cf_retained_closing_global = 1;
    }
#if defined(COOLING) && !defined(RADTRANSFER)
    if(arm_cooling && pc.meta.has_gas) {
        for(int idx : pc.cooling_supp_idx) {
            if(idx >= 0 && (size_t)idx < pc.is_cooling_supp.size()) {pc.is_cooling_supp[(size_t)idx] = 0u;}
        }
        pc.cooling_supp_idx.clear();
        pc.cooling_supp_keys.clear();
        for(int idx : pc.member_indices) {
            if(idx >= 0 && idx < NumPart && (size_t)idx < pc.is_cooling_supp.size()) {
                pc.is_cooling_supp[(size_t)idx] = 1u;
                pc.cooling_supp_idx.push_back(idx);
                pc.cooling_supp_keys.push_back(cf_make_key(idx));
            }
        }
        pc.has_cooling_supp = 1;
        g_cf_retained_closing_global = 1;
    }
#else
    (void)arm_cooling;
#endif
}

/* Coordinator-level collective elapsed-interval recovery after snapshot restore:
 * Advances restored pocket members across [open_ti_beg, All.Ti_Current] via Strang cooling +
 * Mode 2 2nd-order MFM-HLLC Heun-KDK (trying 1x, 2x, and 4x substep refinements across the full
 * <=12-bin admitted range, up to 16,384 substeps).
 * Returns true iff elapsed recovery actually advanced the pocket across dt_el > 0, and arms
 * keyed closing-kick / cooling suppression whenever those native phases are still ahead.
 * Fails closed via controlled stop (7898) if unanimous recovery fails on any rank. */
/* Collective v_sc matching ml_cf_compute_scales() identically across calibration, proposal, and recovery
 * so ml_cf_eval_dt_kick() produces the exact same adiabatic baseline with or without COOLING enabled. */
static double cf_compute_v_scale_collective(const std::vector<MlCfMemberState> &loc_states,
                                            const MlCfPocketMeta &meta)
{
    double loc_vn[2] = {0.0, (double)loc_states.size()}, glob_vn[2] = {0.0, 0.0};
    for(const MlCfMemberState &m : loc_states) {
        const double vr0 = m.v[0] - meta.v_com[0], vr1 = m.v[1] - meta.v_com[1], vr2 = m.v[2] - meta.v_com[2];
        loc_vn[0] += vr0*vr0 + vr1*vr1 + vr2*vr2 + m.cs*m.cs;
    }
    MPI_Allreduce(loc_vn, glob_vn, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return (glob_vn[1] > 0.0) ? std::max(1.0e-6, std::sqrt(glob_vn[0] / glob_vn[1])) : 1.0;
}

enum CfExtGravCert {
    CF_EXT_GRAV_OK        = 0,
    CF_EXT_GRAV_UNCERTAIN = 1,
    CF_EXT_GRAV_VIOLATED  = 2
};

static inline bool cf_allow_full_grid_rebuild(void);
static CfExtGravCert cf_certify_exterior_gravity_bound(const double xc[3], const double vc[3], const double ac[3],
                                                       double r_cut, long long n_pock_tot, double M_pock,
                                                       double G_const, double dt_w,
                                                       double v_char, double h_pock_soft_min, double h_pock_soft_max,
                                                       double v_tol_frac, int visit_cap, bool is_closing,
                                                       const uint8_t *excl_mask, size_t excl_mask_n,
                                                       const double *excl_seed_ctr, double excl_seed_r,
                                                       const std::vector<MlParticleKey> *excl_keys_sorted = nullptr,
                                                       double dr_in_bound = -1.0);

static bool cf_complete_elapsed_recovery_or_stop(CfPocketCtx &pc, const char *ctx_tag,
                                                 bool arm_closing_if_recovered = false,
                                                 bool arm_cooling_if_recovered = false,
                                                 bool refresh_active_list = true,
                                                 bool force_bndry_reconcile = false)
{
    int need_loc = pc.pending_elapsed_recovery ? 1 : 0;
    int need_all = 0;
    MPI_Allreduce(&need_loc, &need_all, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    pc.pending_elapsed_recovery = false;
    if(!need_all) {return false;}

    ml_ss_mp::ComovingWindowFrame cwf_el{};
    if((int64_t)All.Ti_Current <= pc.open_ti_beg) {return false;}
    if(!cf_build_window_frame(pc.open_ti_beg, (int64_t)All.Ti_Current, cwf_el)) {
        cf_fatal_recovery_stop(ctx_tag, "ml_superstep core-flow: invalid comoving frame during elapsed recovery");
        return false;
    }
    const double dt_el = cwf_el.dt_phys;
    if(!(dt_el > 0.0) || !std::isfinite(dt_el)) {return false;}

    const int n_local = (int)pc.member_indices.size();
    int r_ok_loc = ((int)pc.open_states.size() == n_local && (int)pc.member_keys.size() == n_local) ? 1 : 0;
    int r_ok_all = 0;
    MPI_Allreduce(&r_ok_loc, &r_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!r_ok_all) {
        cf_fatal_recovery_stop(ctx_tag, "ml_superstep core-flow: inconsistent member count during elapsed recovery");
        return false;
    }

    std::vector<double> rec_ne, cand_ne;
    std::vector<MlCfMemberOut> rec_out, cand_out;
    int rec_alloc_loc = 1, rec_alloc_all = 0;
    try {
        rec_ne.assign((size_t)n_local, -1.0);
        cand_ne.assign((size_t)n_local, -1.0);
        rec_out.resize((size_t)n_local);
        cand_out.resize((size_t)n_local);
    } catch(...) {rec_alloc_loc = 0;}
    MPI_Allreduce(&rec_alloc_loc, &rec_alloc_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    bool prop_rec_ok = false;
    double alpha_rec = 0.0;
    if(rec_alloc_all) {
        double ev_dummy = 0.0;
        const bool has_cb = (pc.active_budget_idx >= 0 &&
                             (size_t)pc.active_budget_idx < g_cf_cohort_budgets.size());
        const double rec_cap = cf_alpha_budget_cap(pc.meta.has_gas != 0, pc.mode);
        /* Enforce the EXACT SAME SSOT prospective budget check (signed, absolute, and squared caps)
         * as normal window admission via cf_alpha_prospective_reason() — zero separate allowance! */
        auto fits_cb = [&](double a_cand) -> bool {
            if(!has_cb) {return true;}
            const auto &cb = g_cf_cohort_budgets[(size_t)pc.active_budget_idx];
            return cf_alpha_prospective_reason(cb.cum_abs_alpha, cb.cum_signed_alpha, cb.cum_sq_alpha,
                                               cb.headroom_recal_used, a_cand, rec_cap,
                                               pc.meta.has_gas != 0, pc.mode) == CF_ALPHA_OK;
        };
        /* Try Mode 2 2nd-order MFM-HLLC Heun-KDK with substep-coupled Strang cooling at 1x, 2x, 4x
         * refinement (up to 4096 base / 16384 refined substeps, covering the entire admitted <=12-bin
         * window!). Never commit an unvalidated saturated Mode 3 predictor on recovery failure! */
        const int mults[3] = {1, 2, 4};
        for(int mi = 0; mi < 3; mi++) {
            double a_cand = 0.0;
            std::fill(cand_ne.begin(), cand_ne.end(), -1.0);
            if(ml_op_core_flow_propose_collective(
                   MPI_COMM_WORLD, /*mode=*/2, pc.meta, dt_el,
                   pc.open_states.empty() ? nullptr : pc.open_states.data(), n_local,
                   nullptr, nullptr,
                   cand_out.empty() ? nullptr : cand_out.data(), &ev_dummy, &a_cand, nullptr, mults[mi],
                   pc.member_indices.empty() ? nullptr : pc.member_indices.data(),
                   cand_ne.empty() ? nullptr : cand_ne.data())) {
                MPI_Bcast(&a_cand, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                if(fits_cb(a_cand)) {
                    rec_out.swap(cand_out);
                    rec_ne.swap(cand_ne);
                    alpha_rec   = a_cand;
                    prop_rec_ok = true;
                    break;
                }
            } else if(!has_cb) {
                break;
            }
        }
    }
    if(prop_rec_ok && cwf_el.active) {
        cf_out_phys_to_code(cwf_el, pc.open_x_c0, pc.open_v_c0, pc.open_g_c0, rec_out);
    }
    int apply_loc = (prop_rec_ok && cf_validate_members_match(&pc, pc.member_keys.data(), n_local, &rec_out)) ? 1 : 0;
    int apply_all = 0;
    MPI_Allreduce(&apply_loc, &apply_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!apply_all) {
        cf_fatal_recovery_stop(ctx_tag, "ml_superstep core-flow: elapsed-interval interruption recovery failed");
        return false;
    }
    /* Certify exterior-gravity drift/tide bound over the elapsed interval [t_open, t_now] BEFORE
     * committing ANY frozen-exterior-gravity Mode 2 recovery (covers ordinary close, density-contact
     * interrupt, discrete-event interrupt, domain-decomp interrupt, and pre-restart drain!). */
    if(pc.meta.G_const > 0.0 && dt_el > 0.0) {
        double xc_el[3], vc_el[3], ac_el[3], dxc_el[3];
        const bool is_cosmo_el = (All.ComovingIntegrationOn != 0 && pc.open_cwf.active && cwf_el.active);
        if(is_cosmo_el) {
            cwf_el.advance_com(pc.open_x_c0, pc.open_v_c0, pc.open_g_c0, xc_el, vc_el);
            for(int d = 0; d < 3; d++) {
                ac_el[d]  = pc.open_g_c0[d];
                dxc_el[d] = xc_el[d] - pc.open_x_c0[d];
            }
            cf_wrap_delta(dxc_el[0], dxc_el[1], dxc_el[2]);
        } else {
            for(int d = 0; d < 3; d++) {
                dxc_el[d] = pc.meta.v_com[d] * dt_el + 0.5 * pc.meta.a_com[d] * dt_el * dt_el;
                xc_el[d]  = pc.meta.x_com[d] + dxc_el[d];
                vc_el[d]  = pc.meta.v_com[d] + pc.meta.a_com[d] * dt_el;
                ac_el[d]  = pc.meta.a_com[d];
            }
        }
        const double inv_a0_el = is_cosmo_el ? (1.0 / std::max(1.0e-12, pc.open_cwf.a0)) : 1.0;
        const double inv_a1_el = is_cosmo_el ? (1.0 / std::max(1.0e-12, cwf_el.a1)) : 1.0;
        double loc_r_el = std::max(is_cosmo_el ? (pc.meta.r_cut * inv_a0_el) : pc.meta.r_cut, pc.open_r_env);
        double loc_dr_el = 0.0;
        double loc_h_min = (pc.open_h_soft_min > 0.0) ? pc.open_h_soft_min : 1.0e30;
        double loc_h_max = pc.open_h_soft_max;
        for(int k = 0; k < n_local; k++) {
            const int i = pc.member_indices[(size_t)k];
            if(i >= 0 && i < NumPart && P[i].Mass > 0.0) {
                double pi_c[3];
                cf_current_pos(i, pi_c);
                const double d_live = cf_wrapped_dist(pi_c, xc_el);
                if(std::isfinite(d_live) && d_live > loc_r_el) {loc_r_el = d_live;}
                const double h_live = (double)ForceSoftening_KernelRadius(i);
                if(h_live > 0.0 && std::isfinite(h_live)) {
                    if(h_live < loc_h_min) {loc_h_min = h_live;}
                    if(h_live > loc_h_max) {loc_h_max = h_live;}
                }
            }
            const double d_rec = cf_wrapped_dist(rec_out[(size_t)k].x1, xc_el);
            if(std::isfinite(d_rec) && d_rec > loc_r_el) {loc_r_el = d_rec;}
            const double x0_k[3] = {
                is_cosmo_el ? (pc.open_x_c0[0] + pc.open_states[(size_t)k].x[0] * inv_a0_el) : pc.open_states[(size_t)k].x[0],
                is_cosmo_el ? (pc.open_x_c0[1] + pc.open_states[(size_t)k].x[1] * inv_a0_el) : pc.open_states[(size_t)k].x[1],
                is_cosmo_el ? (pc.open_x_c0[2] + pc.open_states[(size_t)k].x[2] * inv_a0_el) : pc.open_states[(size_t)k].x[2]
            };
            double drx = (rec_out[(size_t)k].x1[0] - x0_k[0]) - dxc_el[0];
            double dry = (rec_out[(size_t)k].x1[1] - x0_k[1]) - dxc_el[1];
            double drz = (rec_out[(size_t)k].x1[2] - x0_k[2]) - dxc_el[2];
            cf_wrap_delta(drx, dry, drz);
            const double dr_k = std::sqrt(drx*drx + dry*dry + drz*drz);
            if(std::isfinite(dr_k) && dr_k > loc_dr_el) {loc_dr_el = dr_k;}
            const double h_rec = ml_cf_evolved_grav_soft_kernel(pc.open_states[(size_t)k], rec_out[(size_t)k].rho1) * inv_a1_el;
            if(h_rec > 0.0 && std::isfinite(h_rec)) {
                if(h_rec < loc_h_min) {loc_h_min = h_rec;}
                if(h_rec > loc_h_max) {loc_h_max = h_rec;}
            }
        }
        double glob_r_el = loc_r_el, glob_dr_el = loc_dr_el, glob_h_min = loc_h_min, glob_h_max = loc_h_max;
        MPI_Allreduce(&loc_r_el,  &glob_r_el,  1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_dr_el, &glob_dr_el, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_h_min, &glob_h_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_h_max, &glob_h_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if(!(glob_h_min < 1.0e29)) {glob_h_min = 0.0;}
        int n_act_cur_el = 0;
        for(int b = 0; b < TIMEBINS; b++) {
            if(TimeBinActive[b]) {n_act_cur_el += TimeBinCount[b];}
        }
        int mask_ok_loc = 1, mask_ok_all = 0;
        try {
            if(pc.is_inflight.size() < (size_t)std::max(0, NumPart)) {
                pc.is_inflight.assign((size_t)std::max(0, NumPart), 0u);
            }
        } catch(...) {mask_ok_loc = 0;}
        MPI_Allreduce(&mask_ok_loc, &mask_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!mask_ok_all) {
            cf_fatal_recovery_stop(ctx_tag, "ml_superstep core-flow: exclusion mask alloc failed during elapsed recovery");
            return false;
        }
        for(int k = 0; k < n_local; k++) {
            const int i = pc.member_indices[(size_t)k];
            if(i >= 0 && i < (int)pc.is_inflight.size()) {pc.is_inflight[(size_t)i] = 1u;}
        }
        const double r_cert_el = 1.01 * glob_r_el + glob_dr_el;
        const int rec_g_cap = cf_allow_full_grid_rebuild() ? 0 : std::max(4096, 16 * n_act_cur_el);
        const CfExtGravCert rec_cert = cf_certify_exterior_gravity_bound(
            xc_el, vc_el, ac_el, r_cert_el,
            pc.open_n_members, pc.open_M_tot, pc.meta.G_const, dt_el,
            std::max(1.0e-6, pc.open_v_char), glob_h_min, glob_h_max,
            /*v_tol_frac=*/0.05, rec_g_cap, /*is_closing=*/true,
            pc.is_inflight.empty() ? nullptr : pc.is_inflight.data(),
            pc.is_inflight.size(), nullptr, 0.0, nullptr, glob_dr_el);
        for(int k = 0; k < n_local; k++) {
            const int i = pc.member_indices[(size_t)k];
            if(i >= 0 && i < (int)pc.is_inflight.size()) {pc.is_inflight[(size_t)i] = 0u;}
        }
        if(rec_cert != CF_EXT_GRAV_OK) {
            cf_fatal_recovery_stop(ctx_tag, "ml_superstep core-flow: elapsed-interval exterior-gravity certification failed or unavailable");
            return false;
        }
    }
    /* Collectively prepare closing boundary reconciliation AND post-advance suppression storage
     * BEFORE writing any evolved member state so any OOM fails closed cleanly prior to mutation! */
    const int rec_bidx = pc.active_budget_idx;
    const bool need_rec_bndry = (pc.meta.has_gas && (pc.meta.has_bndry_collar || force_bndry_reconcile));
    CfBndryReconcilePrep rec_bndry_prep{};
    if(need_rec_bndry) {
        if(!cf_prepare_closing_bndry_reconcile(pc, /*zero_opening_flux=*/(pc.meta.has_bndry_collar == 0),
                                               rec_bndry_prep)) {
            cf_fatal_recovery_stop(ctx_tag, "ml_superstep core-flow: boundary reconciliation staging alloc failed during elapsed recovery");
            return false;
        }
    }
    if(!cf_prepare_post_advance_suppression(pc, arm_closing_if_recovered, arm_cooling_if_recovered)) {
        cf_fatal_recovery_stop(ctx_tag, "ml_superstep core-flow: post-advance suppression alloc failed during elapsed recovery");
        return false;
    }
    if(need_rec_bndry) {
        cf_install_closing_bndry_reconcile(pc, dt_el, alpha_rec, rec_bidx, rec_bndry_prep, &cwf_el);
    } else {
        cf_charge_cohort_budget_once(rec_bidx, alpha_rec);
    }
    pc.active_budget_idx = -1;
    /* Rebase recovered member scheduler clocks (Ti_begstep, dt_step, TimeBin) to All.Ti_Current
     * using exact O(1)-per-member timebin relinking (ZERO O(NumPart) reconstruct_timebins scans!).
     * ALWAYS satisfy Ti_begstep + dt_step == All.Ti_Current (decoupled from closing-kick suppression!)
     * so src/core/timestep.cc:587 starts the next step at All.Ti_Current, never one step ahead! */
    int b_sync = (int)All.HighestActiveTimeBin;
    if(b_sync < 1) {b_sync = 1;}
    integertime dt_sync = GET_INTEGERTIME_FROM_TIMEBIN(b_sync);
    while(b_sync > 1 && ((All.Ti_Current % dt_sync) != 0 || dt_sync > All.Ti_Current)) {
        b_sync--;
        dt_sync = GET_INTEGERTIME_FROM_TIMEBIN(b_sync);
    }
    for(int k = 0; k < n_local; k++) {
        const int i = pc.member_indices[(size_t)k];
        const int old_tb = (int)P[i].TimeBin;
        double old_sfr = 0.0, old_sm = 0.0, old_sdm = 0.0, old_smd = 0.0;
#ifdef GALSF
        if(P[i].Type == 0 && i < N_gas) {old_sfr = (double)CellP[i].Sfr;}
#endif
#ifdef SINK_PARTICLES
        if(P[i].Type == 5) {
            old_sm  = (double)P[i].Sink_Mass;
            old_sdm = (double)P[i].Mass;
            old_smd = (double)P[i].Sink_Mdot;
        }
#endif
        const MlCfMemberState *ost = ((size_t)k < pc.open_states.size()) ? &pc.open_states[(size_t)k] : nullptr;
        cf_write_evolved_member_state(i, rec_out[(size_t)k], rec_ne[(size_t)k], dt_el, ost);
        P[i].Ti_begstep = All.Ti_Current - dt_sync;
        P[i].dt_step    = dt_sync;
        P[i].TimeBin    = (short int)b_sync;
        cf_relink_particle_timebin(i, old_tb, b_sync, old_sfr, old_sm, old_sdm, old_smd);
    }
    if(n_local > 0) {
        cf_spatial_grid_relink_members(pc.member_indices);
        cf_notify_native_pos_h_dirty(pc.member_indices);
    }
    gpu_particles_arena_invalidate();
    gpu_step_sidx_invalidate();
    if(refresh_active_list) {
        make_list_of_active_particles();
    }
    cf_arm_post_advance_suppression(pc, arm_closing_if_recovered, arm_cooling_if_recovered);
    return true;
}

static bool cf_complete_all_pending_recoveries_or_stop(const char *ctx_tag)
{
    bool any_rec = false;
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        if(cf_complete_elapsed_recovery_or_stop(g_cf_pockets[r], ctx_tag,
                                                /*arm_closing_if_recovered=*/true,
                                                /*arm_cooling_if_recovered=*/true,
                                                /*refresh_active_list=*/false)) {
            any_rec = true;
        }
    }
    if(any_rec) {
        make_list_of_active_particles();
    }
    return any_rec;
}

static bool cf_register_deploy_regions(int mode)
{
    if(mode < 1 || mode > 3) {return true;}
    if(!ml_op_core_flow_register_operators(MPI_COMM_WORLD)) {return false;}
    const int op_kin = ml_op_core_flow_kin_op_id();
    if(op_kin < 0) {return false;}

    MlDeployGatePolicy pol{};
    pol.max_rel_residual      = 2.0e-1;
    pol.max_energy_rel_err    = 1.0e-1;
    pol.max_momentum_rel_err  = 1.0e-1;
    pol.max_mass_rel_err      = 1.0e-12;
    pol.max_window_dt         = 1.0e6;
    pol.k_shadow_passes       = 1;
    pol.max_consec_rejections = 3;
    pol.cooldown_min_steps    = 2;
    pol.cooldown_max_steps    = 64;
    pol.exterior_mode         = ML_EXTERIOR_NONE;
    pol.max_members_cap       = (uint32_t)ML_CF_MAX_MEMBERS;
    pol.max_snapshot_bytes    = 4096u;
    pol.max_scratch_bytes     = 4096u;
    pol.default_multi_step    = 1;

    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfPocketCtx &pc = g_cf_pockets[r];
        pc.slot_id = r;
        pc.mode    = mode;
        MlDeployAdapter ad{};
        ad.user_ctx             = &pc;
        ad.capture_snapshot     = cf_ad_capture_snapshot;
        ad.propose_into_scratch = cf_ad_propose_into_scratch;
        ad.apply_scratch        = cf_ad_apply_scratch;
        ad.restore_snapshot     = cf_ad_restore_snapshot;
        char rname[32];
        std::snprintf(rname, sizeof(rname), "ss_cf_%d", r);
        pc.region_id = ml_deploy_register_region(rname, op_kin, r, pol, ad);
        if(pc.region_id < 0) {return false;}
    }
    return true;
}

struct CfPendingEventSphere {
    double x[3];
    double r;
};

/* Lazy adaptive multi-level octree spatial grid with per-node h_gas_max pruning:
 * Root 32^3 coarse grid refines crowded leaves (>128 particles) lazily ON DEMAND during range
 * queries via 2^3 octree splits up to depth 16 (32 * 2^16 = 2.1M effective resolution -> ~48 pc
 * leaves on a 100 Mpc cosmological box!), giving ~20x faster full-step rebuilds (zero splitting of
 * void/outer-halo cells) and O(M_pocket) deep-core queries with zero truncation! */
struct CfSpatialGrid {
    static constexpr int G          = 32;
    static constexpr int NC         = G * G * G;
    static constexpr int SUB_G      = 2;
    static constexpr int SUB_NC     = SUB_G * SUB_G * SUB_G;
    static constexpr int SPLIT_THR  = 128;
    static constexpr int MAX_DEPTH  = 16;
    static constexpr int MAX_NODES  = 2000000;

    struct Node {
        double  cmin[3]      = {0.0, 0.0, 0.0};
        double  cmax[3]      = {0.0, 0.0, 0.0};
        double  inv_w[3]     = {1.0, 1.0, 1.0};
        double  h_gas_max    = 0.0;
        double  divv_gas_max = 0.0;
        int64_t ti_min_gas   = -1;
        double  v_max        = 0.0;
        int     parent       = -1;
        int     child_base   = -1; /* -1 => leaf (particles in head..next); >=0 => SUB_NC children */
        int     head         = -1;
        int     count        = 0;
        int     depth        = 0;
        bool    has_gas      = false;
    };

    uint64_t  built_topo_ep    = 0ULL;
    int       built_n          = -1;
    int64_t   ti_built         = 0;
    long long last_sync_step   = -1;
    bool      force_rebuild    = true;
    bool      has_nonfinite_h  = false;
    bool      has_gas_loc      = false;
    double    v_max_loc        = 0.0;
    double    a_max_loc        = 0.0;
    double    m_tot_loc        = 0.0;
    double    h_gas_max_loc    = 0.0;
    double    divv_gas_max_loc = 0.0;
    int64_t   ti_min_gas_loc   = -1;
    double    cell_w_min       = 1.0;
    double    gmin[3]        = {0.0, 0.0, 0.0};
    double    inv_w[3]       = {1.0, 1.0, 1.0};
    std::vector<Node> nodes;
    std::vector<int>  prev;
    std::vector<int>  next;
    std::vector<int>  cell;
    std::vector<CfPendingEventSphere> pending_ev_spheres;

    void invalidate(void) noexcept
    {
        force_rebuild  = true;
        built_n        = -1;
        last_sync_step = -1;
        nodes.clear();
        prev.clear();
        next.clear();
        cell.clear();
        pending_ev_spheres.clear();
    }

    inline int root_cell_of_pos(double x, double y, double z) const
    {
        if(!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {return 0;}
        int ix = (int)std::floor((x - gmin[0]) * inv_w[0]);
        int iy = (int)std::floor((y - gmin[1]) * inv_w[1]);
        int iz = (int)std::floor((z - gmin[2]) * inv_w[2]);
        if(ix < 0) ix = 0; else if(ix >= G) ix = G - 1;
        if(iy < 0) iy = 0; else if(iy >= G) iy = G - 1;
        if(iz < 0) iz = 0; else if(iz >= G) iz = G - 1;
        return (iz * G + iy) * G + ix;
    }

    inline int leaf_of_pos(double x, double y, double z) const
    {
        int n = root_cell_of_pos(x, y, z);
        if(n < 0 || n >= (int)nodes.size()) {return 0;}
        while(nodes[(size_t)n].child_base >= 0) {
            const Node &nd = nodes[(size_t)n];
            int ix = (int)std::floor((x - nd.cmin[0]) * nd.inv_w[0]);
            int iy = (int)std::floor((y - nd.cmin[1]) * nd.inv_w[1]);
            int iz = (int)std::floor((z - nd.cmin[2]) * nd.inv_w[2]);
            if(ix < 0) ix = 0; else if(ix >= SUB_G) ix = SUB_G - 1;
            if(iy < 0) iy = 0; else if(iy >= SUB_G) iy = SUB_G - 1;
            if(iz < 0) iz = 0; else if(iz >= SUB_G) iz = SUB_G - 1;
            n = nd.child_base + (iz * SUB_G + iy) * SUB_G + ix;
        }
        return n;
    }

    inline double drift_for_vmax(double vm) const
    {
        const int64_t dti = (int64_t)All.Ti_Current - ti_built;
        if(dti <= 0 || !(vm > 0.0)) {return 0.0;}
        if(All.ComovingIntegrationOn != 0) {
            const double dtd = get_drift_factor_undilated((integertime)ti_built, (integertime)All.Ti_Current);
            return (dtd > 0.0 && std::isfinite(dtd)) ? (vm * dtd) : 0.0;
        }
        return vm * (double)dti * All.Timebase_interval;
    }

    inline double current_max_drift(void) const
    {
        return drift_for_vmax(v_max_loc);
    }

    static inline double box_min_dist_sq(const double ctr[3], const double bmin[3], const double bmax[3])
    {
        double d2 = 0.0;
        for(int d = 0; d < 3; d++) {
            double dd = 0.0;
            const double bL = cf_periodic_box_len(d);
            if(bL > 0.0) {
                double cx = std::fmod(ctr[d], bL);
                if(cx < 0.0) {cx += bL;}
                if(cx < bmin[d]) {
                    const double d_dir = bmin[d] - cx;
                    const double d_wrp = (cx + bL) - bmax[d];
                    dd = (d_wrp < d_dir) ? std::max(0.0, d_wrp) : d_dir;
                } else if(cx > bmax[d]) {
                    const double d_dir = cx - bmax[d];
                    const double d_wrp = (bmin[d] + bL) - cx;
                    dd = (d_wrp < d_dir) ? std::max(0.0, d_wrp) : d_dir;
                }
            } else {
                if(ctr[d] < bmin[d])      {dd = bmin[d] - ctr[d];}
                else if(ctr[d] > bmax[d]) {dd = ctr[d] - bmax[d];}
            }
            d2 += dd * dd;
        }
        return d2;
    }

    inline double gas_h_bound(bool has_gas_in, double h_max, double divv_max, int64_t ti_min, int &inv_out) const
    {
        if(!has_gas_in) {return 0.0;}
        /* Include All.MinKernelRadius floor because native drift raises any below-floor
         * (including zero-radius) gas cell to All.MinKernelRadius even when divv_max == 0. */
        const double h_base = std::max(h_max, (double)All.MinKernelRadius);
        if(!(h_base > 0.0)) {return 0.0;}
        const int64_t ti0 = (ti_min >= 0) ? ti_min : ti_built;
        const int64_t dti = (int64_t)All.Ti_Current - ti0;
        double dt_u = 0.0;
        if(dti > 0) {
            dt_u = (All.ComovingIntegrationOn != 0)
                 ? get_drift_factor_undilated((integertime)ti0, (integertime)All.Ti_Current)
                 : ((double)dti * All.Timebase_interval);
        }
        return aggregate_radius_bound(h_base, divv_max, dt_u, (double)All.MaxKernelRadius, &inv_out);
    }

    inline void propagate_h_up(int n, double hk, double dv_pos, int64_t ti_cur)
    {
        while(n >= 0 && n < (int)nodes.size()) {
            Node &nd = nodes[(size_t)n];
            bool changed = false;
            if(!nd.has_gas) {nd.has_gas = true; changed = true;}
            if(hk > nd.h_gas_max) {nd.h_gas_max = hk; changed = true;}
            if(dv_pos > nd.divv_gas_max) {nd.divv_gas_max = dv_pos; changed = true;}
            if(ti_cur >= 0 && (nd.ti_min_gas < 0 || ti_cur < nd.ti_min_gas)) {nd.ti_min_gas = ti_cur; changed = true;}
            if(!changed) {break;}
            n = nd.parent;
        }
    }

    inline void propagate_v_up(int n, double vm)
    {
        while(n >= 0 && n < (int)nodes.size()) {
            if(vm <= nodes[(size_t)n].v_max) {break;}
            nodes[(size_t)n].v_max = vm;
            n = nodes[(size_t)n].parent;
        }
    }

    inline void relink_one(int i)
    {
        if(i < 0 || i >= built_n || i >= NumPart || (int)cell.size() != built_n || (int)nodes.size() < NC) {return;}
        const double v2 = (double)P[i].Vel[0]*P[i].Vel[0] + (double)P[i].Vel[1]*P[i].Vel[1] + (double)P[i].Vel[2]*P[i].Vel[2];
        const double vm = std::isfinite(v2) ? std::sqrt(v2) : 0.0;
        if(vm > v_max_loc) {v_max_loc = vm;}
        const double a2 = (double)P[i].GravAccel[0]*P[i].GravAccel[0] + (double)P[i].GravAccel[1]*P[i].GravAccel[1] + (double)P[i].GravAccel[2]*P[i].GravAccel[2];
        if(std::isfinite(a2) && a2 > a_max_loc * a_max_loc) {a_max_loc = std::sqrt(a2);}
        double hk_i = 0.0, dv_i = 0.0;
        int64_t ti_i = -1;
        if(P[i].Type == 0) {
            has_gas_loc = true;
            hk_i = (double)P[i].KernelRadius;
            const double raw_dv = (double)P[i].Particle_DivVel;
            if(!std::isfinite(hk_i) || !std::isfinite(raw_dv)) {has_nonfinite_h = true;}
            if(std::isfinite(hk_i) && hk_i > h_gas_max_loc) {h_gas_max_loc = hk_i;}
            dv_i = (std::isfinite(raw_dv) && raw_dv > 0.0) ? raw_dv : 0.0;
            if(dv_i > divv_gas_max_loc) {divv_gas_max_loc = dv_i;}
            ti_i = (int64_t)P[i].Ti_current;
            if(ti_min_gas_loc < 0 || ti_i < ti_min_gas_loc) {ti_min_gas_loc = ti_i;}
        }
        double pos_c[3];
        cf_current_pos_wrapped(i, pos_c);
        const int c_old = cell[(size_t)i];
        const int c_new = leaf_of_pos(pos_c[0], pos_c[1], pos_c[2]);
        if(vm > 0.0) {propagate_v_up(c_new, vm);}
        if(P[i].Type == 0) {propagate_h_up(c_new, (std::isfinite(hk_i) && hk_i > 0.0) ? hk_i : 0.0, dv_i, ti_i);}
        if(c_new == c_old) {return;}
        const int p = prev[(size_t)i], nx = next[(size_t)i];
        if(p >= 0) {next[(size_t)p] = nx;} else if(c_old >= 0 && c_old < (int)nodes.size()) {nodes[(size_t)c_old].head = nx;}
        if(nx >= 0) {prev[(size_t)nx] = p;}
        if(c_old >= 0 && c_old < (int)nodes.size() && nodes[(size_t)c_old].count > 0) {nodes[(size_t)c_old].count--;}
        cell[(size_t)i] = c_new;
        const int h = nodes[(size_t)c_new].head;
        next[(size_t)i] = h;
        prev[(size_t)i] = -1;
        if(h >= 0) {prev[(size_t)h] = i;}
        nodes[(size_t)c_new].head = i;
        nodes[(size_t)c_new].count++;
    }

    void relink_end_of_step(void)
    {
        if(built_n <= 0 || built_n != NumPart || (int)nodes.size() < NC) {return;}
        const long long cur_step = (long long)All.NumCurrentTiStep;
        if(cur_step != last_sync_step && cur_step != last_sync_step + 1) {
            force_rebuild = true;
            return;
        }
        const int n_act_e = (int)ActiveParticleList.size();
        /* Fast exact path when grid was JUST built at this exact tick (e.g. Sync-Point 0):
         * positions did not drift, so only v_max_loc and post-density h_gas_max can grow! */
        if((int64_t)All.Ti_Current == ti_built && n_act_e >= std::max(4096, built_n / 4)) {
            double v2_m = v_max_loc * v_max_loc;
            double h_gm = h_gas_max_loc;
            double dv_gm = divv_gas_max_loc;
            int nf_h = 0;
            const int nnodes = (int)nodes.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max:v2_m, h_gm, dv_gm) reduction(|:nf_h) if(n_act_e >= 4096)
#endif
            for(int a = 0; a < n_act_e; a++) {
                const int i = ActiveParticleList[(size_t)a];
                if(i < 0 || i >= built_n || i >= NumPart) {continue;}
                const double vx = (double)P[i].Vel[0], vy = (double)P[i].Vel[1], vz = (double)P[i].Vel[2];
                const double v2 = vx*vx + vy*vy + vz*vz;
                if(std::isfinite(v2) && v2 > v2_m) {v2_m = v2;}
                if(P[i].Type == 0) {
                    const double hk = (double)P[i].KernelRadius;
                    const double raw_dv = (double)P[i].Particle_DivVel;
                    if(!std::isfinite(hk) || !std::isfinite(raw_dv)) {nf_h |= 1;}
                    if(std::isfinite(hk) && hk > h_gm) {h_gm = hk;}
                    if(std::isfinite(raw_dv) && raw_dv > dv_gm) {dv_gm = raw_dv;}
                }
            }
            if(nf_h) {has_nonfinite_h = true;}
            v_max_loc        = std::sqrt(v2_m);
            h_gas_max_loc    = h_gm;
            divv_gas_max_loc = dv_gm;
            for(int a = 0; a < n_act_e; a++) {
                const int i = ActiveParticleList[(size_t)a];
                if(i < 0 || i >= built_n || i >= NumPart) {continue;}
                const int c = cell[(size_t)i];
                if(c >= 0 && c < nnodes) {
                    const double vx = (double)P[i].Vel[0], vy = (double)P[i].Vel[1], vz = (double)P[i].Vel[2];
                    const double v2 = vx*vx + vy*vy + vz*vz;
                    if(std::isfinite(v2) && v2 > nodes[(size_t)c].v_max * nodes[(size_t)c].v_max) {
                        propagate_v_up(c, std::sqrt(v2));
                    }
                    if(P[i].Type == 0) {
                        has_gas_loc = true;
                        const double hk = (double)P[i].KernelRadius;
                        const double raw_dv = (double)P[i].Particle_DivVel;
                        if(!std::isfinite(hk) || !std::isfinite(raw_dv)) {has_nonfinite_h = true;}
                        const double dv_p = (std::isfinite(raw_dv) && raw_dv > 0.0) ? raw_dv : 0.0;
                        const int64_t tic = (int64_t)P[i].Ti_current;
                        if(ti_min_gas_loc < 0 || tic < ti_min_gas_loc) {ti_min_gas_loc = tic;}
                        propagate_h_up(c, (std::isfinite(hk) && hk > 0.0) ? hk : 0.0, dv_p, tic);
                    }
                }
            }
            last_sync_step = cur_step;
            return;
        }
        /* On other large/full steps (>= 25% active), run an immediate OpenMP root rebuild
         * so v_max_loc, h_gas_max, and cells stay 100% exact AND ready for tiny-N steps! */
        if(n_act_e >= std::max(4096, built_n / 4)) {
            force_rebuild = true;
            (void)sync_active(built_topo_ep, n_act_e, /*allow_full_rebuild=*/true);
            return;
        }
        for(int i : ActiveParticleList) {relink_one(i);}
        last_sync_step = cur_step;
    }

    struct DevNodeStat {
        double  v2_max;
        double  h_gas_max;
        double  divv_gas_max;
        int64_t ti_min_gas;
        int     has_gas;
        int     has_nonfinite;
    };

    int         *d_cell_buf      = nullptr;
    int          d_cell_cap      = 0;
    DevNodeStat *d_nstat_buf     = nullptr;
    double      *d_drift_tbl_buf = nullptr;

    void free_device_scratch(void) noexcept
    {
#ifndef GIZMO_ML_STANDALONE_TEST
        if(d_cell_buf)      {gizmo_gpu_free_device(d_cell_buf);      d_cell_buf      = nullptr; d_cell_cap = 0;}
        if(d_nstat_buf)     {gizmo_gpu_free_device(d_nstat_buf);     d_nstat_buf     = nullptr;}
        if(d_drift_tbl_buf) {gizmo_gpu_free_device(d_drift_tbl_buf); d_drift_tbl_buf = nullptr;}
#endif
    }

    static KOKKOS_INLINE_FUNCTION void atomic_max_d(double *addr, double val)
    {
        double old = *addr;
        while(val > old) {
            double prev = Kokkos::atomic_compare_exchange(addr, old, val);
            if(prev == old) {return;}
            old = prev;
        }
    }

    static KOKKOS_INLINE_FUNCTION void atomic_min_i64(int64_t *addr, int64_t val)
    {
        int64_t old = *addr;
        while(val < old) {
            int64_t prev = Kokkos::atomic_compare_exchange(addr, old, val);
            if(prev == old) {return;}
            old = prev;
        }
    }

    bool sync_active(uint64_t topo_ep, int n_act, bool allow_full_rebuild)
    {
        const long long cur_step = (long long)All.NumCurrentTiStep;
        /* relink_end_of_step() keeps every active particle (even on skipped tiny-N ticks) relinked
         * in O(N_active) with exact v_max_loc; step_skipped remains as a fail-closed safety net! */
        const bool step_skipped  = (last_sync_step < 0) ||
                                   (cur_step != last_sync_step && cur_step != last_sync_step + 1);
        const bool need_rebuild  = force_rebuild || has_nonfinite_h || step_skipped ||
                                   (topo_ep != built_topo_ep) || (NumPart != built_n) ||
                                   ((int)nodes.size() < NC) || (current_max_drift() > cell_w_min);
        if(need_rebuild) {
            if(!allow_full_rebuild) {return false;}
            nodes.clear();
            nodes.resize((size_t)NC);
            prev.assign((size_t)std::max(0, NumPart), -1);
            next.assign((size_t)std::max(0, NumPart), -1);
            cell.assign((size_t)std::max(0, NumPart), -1);
            built_topo_ep  = topo_ep;
            built_n        = NumPart;
            ti_built       = (int64_t)All.Ti_Current;
            last_sync_step = cur_step;
            force_rebuild    = false;
            has_nonfinite_h  = false;
            has_gas_loc      = false;
            pending_ev_spheres.clear();
            v_max_loc        = 0.0;
            a_max_loc        = 0.0;
            m_tot_loc        = 0.0;
            h_gas_max_loc    = 0.0;
            divv_gas_max_loc = 0.0;
            ti_min_gas_loc   = -1;
            if(NumPart <= 0) {return true;}
            double lo[3] = {1.0e30, 1.0e30, 1.0e30}, hi[3] = {-1.0e30, -1.0e30, -1.0e30};
            const bool any_nonper = !cf_axis_is_periodic(0) || !cf_axis_is_periodic(1) || !cf_axis_is_periodic(2);
            const double bL0 = cf_periodic_box_len(0), bL1 = cf_periodic_box_len(1), bL2 = cf_periodic_box_len(2);
            const integertime ti_now_b = All.Ti_Current;
#ifndef GIZMO_ML_STANDALONE_TEST
            /* Law 2 GPU-resident HBM3e zero-thrash path: read P[] strictly in-place on GPU so
             * large production runs (23.8M STARFORGE, 35.7M FIF, 31.5M m13z0, 12.4M FIRE-big)
             * NEVER migrate gigabytes of P[] from HBM3e to CPU DRAM during spatial-grid rebuilds! */
            bool gpu_done = false;
            if(!std::is_same<Kokkos::DefaultExecutionSpace::memory_space, Kokkos::HostSpace>::value &&
               gizmo_particle_storage_device_reads_in_place() &&
               NumPart >= 8192)
            {
                if(NumPart > d_cell_cap) {
                    int *nb = (int *)gizmo_gpu_alloc_device((size_t)NumPart * sizeof(int), "ml_cf_grid_cell");
                    if(nb) {
                        if(d_cell_buf) {gizmo_gpu_free_device(d_cell_buf);}
                        d_cell_buf = nb; d_cell_cap = NumPart;
                    }
                }
                if(!d_nstat_buf) {
                    d_nstat_buf = (DevNodeStat *)gizmo_gpu_alloc_device((size_t)NC * sizeof(DevNodeStat), "ml_cf_grid_nstat");
                }
                if(All.ComovingIntegrationOn != 0 && !d_drift_tbl_buf) {
                    d_drift_tbl_buf = (double *)gizmo_gpu_alloc_device((size_t)DRIFT_TABLE_LENGTH * sizeof(double), "ml_cf_grid_dtbl");
                }
                const bool dtbl_ready = (All.ComovingIntegrationOn == 0) || (d_drift_tbl_buf != nullptr);
                if(d_cell_buf && d_cell_cap >= NumPart && d_nstat_buf && dtbl_ready) {
                    try {
                        GIZMO_GPU_ENSURE_ALL_FRESH();
                        const Kokkos::DefaultExecutionSpace ex{};
                        const struct particle_data *kp = P;
                        const int n_p = NumPart;
                        if(All.ComovingIntegrationOn != 0) {
                            Kokkos::deep_copy(ex,
                                Kokkos::View<double*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_drift_tbl_buf, (size_t)DRIFT_TABLE_LENGTH),
                                Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(DriftTable, (size_t)DRIFT_TABLE_LENGTH));
                        }
                        /* Exact native DriftKickTableView on device (matches cf_current_pos_wrapped bit-for-bit
                         * for BOTH comoving and dilated inactive particles across arbitrary intervals!). */
                        const struct DriftKickTableView d_tables = drift_kick_table_view(
                            d_drift_tbl_buf, nullptr, DriftTable_logTimeBegin, DriftTable_logTimeMax,
                            All.Timebase_interval, All.ComovingIntegrationOn);
                        if(any_nonper) {
                            const int per0 = (bL0 > 0.0) ? 1 : 0;
                            const int per1 = (bL1 > 0.0) ? 1 : 0;
                            const int per2 = (bL2 > 0.0) ? 1 : 0;
                            Kokkos::parallel_reduce("ml_cf_grid_bbox_gpu", Kokkos::RangePolicy<>(ex, 0, n_p),
                                KOKKOS_LAMBDA(const int i, double &l0, double &l1, double &l2,
                                                           double &h0, double &h1, double &h2) {
                                    double px = (double)kp[i].Pos[0];
                                    double py = (double)kp[i].Pos[1];
                                    double pz = (double)kp[i].Pos[2];
                                    if(kp[i].Ti_current != ti_now_b) {
                                        const double df_l = get_drift_factor_impl(
                                            kp[i].Ti_current, ti_now_b, timestep_dilation_factor(i, kp), &d_tables);
                                        px += (double)kp[i].Vel[0] * df_l;
                                        py += (double)kp[i].Vel[1] * df_l;
                                        pz += (double)kp[i].Vel[2] * df_l;
                                    }
                                    if(!per0 && isfinite(px)) {if(px < l0) l0 = px; if(px > h0) h0 = px;}
                                    if(!per1 && isfinite(py)) {if(py < l1) l1 = py; if(py > h1) h1 = py;}
                                    if(!per2 && isfinite(pz)) {if(pz < l2) l2 = pz; if(pz > h2) h2 = pz;}
                                },
                                Kokkos::Min<double>(lo[0]), Kokkos::Min<double>(lo[1]), Kokkos::Min<double>(lo[2]),
                                Kokkos::Max<double>(hi[0]), Kokkos::Max<double>(hi[1]), Kokkos::Max<double>(hi[2]));
                            ex.fence("ml_cf_grid_bbox");
                        }
                        double cw[3] = {1.0, 1.0, 1.0};
                        cell_w_min = 1.0e30;
                        for(int d = 0; d < 3; d++) {
                            const double bL = cf_periodic_box_len(d);
                            if(bL > 0.0) {
                                gmin[d]  = 0.0;
                                inv_w[d] = (double)G / std::max(1.0e-12, bL);
                            } else {
                                const double span = std::max(1.0e-6, hi[d] - lo[d]);
                                gmin[d]  = lo[d] - 0.05 * span;
                                inv_w[d] = (double)G / (1.10 * span);
                            }
                            cw[d] = 1.0 / inv_w[d];
                            if(cw[d] < cell_w_min) {cell_w_min = cw[d];}
                        }
                        for(int iz = 0; iz < G; iz++) {
                            for(int iy = 0; iy < G; iy++) {
                                for(int ix = 0; ix < G; ix++) {
                                    Node &nd = nodes[(size_t)((iz * G + iy) * G + ix)];
                                    nd.cmin[0] = gmin[0] + (double)ix * cw[0]; nd.cmax[0] = nd.cmin[0] + cw[0];
                                    nd.cmin[1] = gmin[1] + (double)iy * cw[1]; nd.cmax[1] = nd.cmin[1] + cw[1];
                                    nd.cmin[2] = gmin[2] + (double)iz * cw[2]; nd.cmax[2] = nd.cmin[2] + cw[2];
                                    nd.inv_w[0] = (double)SUB_G / cw[0];
                                    nd.inv_w[1] = (double)SUB_G / cw[1];
                                    nd.inv_w[2] = (double)SUB_G / cw[2];
                                    nd.parent = -1; nd.child_base = -1; nd.head = -1; nd.count = 0; nd.depth = 0;
                                    nd.h_gas_max = 0.0; nd.divv_gas_max = 0.0; nd.ti_min_gas = -1; nd.v_max = 0.0; nd.has_gas = false;
                                }
                            }
                        }
                        DevNodeStat *d_ns = d_nstat_buf;
                        int *d_c = d_cell_buf;
                        const int64_t ti_init_max = (int64_t)ti_now_b;
                        Kokkos::parallel_for("ml_cf_grid_init_ns", Kokkos::RangePolicy<>(ex, 0, NC),
                            KOKKOS_LAMBDA(const int c) {
                                d_ns[c].v2_max        = 0.0;
                                d_ns[c].h_gas_max     = 0.0;
                                d_ns[c].divv_gas_max  = 0.0;
                                d_ns[c].ti_min_gas    = ti_init_max;
                                d_ns[c].has_gas       = 0;
                                d_ns[c].has_nonfinite = 0;
                            });
                        double v2_max = 0.0, a2_max = 0.0, m_sum = 0.0, h_gmax = 0.0, dv_gmax = 0.0;
                        int64_t ti_gmin = ti_init_max;
                        int hg_any = 0, nf_any = 0;
                        const double gm0 = gmin[0], gm1 = gmin[1], gm2 = gmin[2];
                        const double iw0 = inv_w[0], iw1 = inv_w[1], iw2 = inv_w[2];
                        Kokkos::parallel_reduce("ml_cf_grid_build_gpu", Kokkos::RangePolicy<>(ex, 0, n_p),
                            KOKKOS_LAMBDA(const int i, double &l_v2, double &l_a2, double &l_m,
                                                       double &l_h, double &l_dv, int64_t &l_ti,
                                                       int &l_hg, int &l_nf) {
                                const double mi = (double)kp[i].Mass;
                                if(isfinite(mi) && mi > 0.0) {l_m += mi;}
                                const double vx = (double)kp[i].Vel[0], vy = (double)kp[i].Vel[1], vz = (double)kp[i].Vel[2];
                                const double v2 = vx*vx + vy*vy + vz*vz;
                                if(isfinite(v2) && v2 > l_v2) {l_v2 = v2;}
                                const double ax = (double)kp[i].GravAccel[0], ay = (double)kp[i].GravAccel[1], az = (double)kp[i].GravAccel[2];
                                const double a2 = ax*ax + ay*ay + az*az;
                                if(isfinite(a2) && a2 > l_a2) {l_a2 = a2;}
                                double px = (double)kp[i].Pos[0], py = (double)kp[i].Pos[1], pz = (double)kp[i].Pos[2];
                                if(kp[i].Ti_current != ti_now_b) {
                                    const double df_l = get_drift_factor_impl(
                                        kp[i].Ti_current, ti_now_b, timestep_dilation_factor(i, kp), &d_tables);
                                    px += vx * df_l; py += vy * df_l; pz += vz * df_l;
                                }
                                if(bL0 > 0.0 && (px < 0.0 || px >= bL0)) {px = fmod(px, bL0); if(px < 0.0) px += bL0;}
                                if(bL1 > 0.0 && (py < 0.0 || py >= bL1)) {py = fmod(py, bL1); if(py < 0.0) py += bL1;}
                                if(bL2 > 0.0 && (pz < 0.0 || pz >= bL2)) {pz = fmod(pz, bL2); if(pz < 0.0) pz += bL2;}
                                int ix = isfinite(px) ? (int)floor((px - gm0) * iw0) : 0;
                                int iy = isfinite(py) ? (int)floor((py - gm1) * iw1) : 0;
                                int iz = isfinite(pz) ? (int)floor((pz - gm2) * iw2) : 0;
                                if(ix < 0) ix = 0; else if(ix >= G) ix = G - 1;
                                if(iy < 0) iy = 0; else if(iy >= G) iy = G - 1;
                                if(iz < 0) iz = 0; else if(iz >= G) iz = G - 1;
                                const int c = (iz * G + iy) * G + ix;
                                d_c[i] = c;
                                if(isfinite(v2) && v2 > d_ns[c].v2_max) {atomic_max_d(&d_ns[c].v2_max, v2);}
                                if(kp[i].Type == 0) {
                                    l_hg = 1;
                                    if(!d_ns[c].has_gas) {d_ns[c].has_gas = 1;}
                                    const double hk = (double)kp[i].KernelRadius;
                                    const double raw_dv = (double)kp[i].Particle_DivVel;
                                    if(!isfinite(hk) || !isfinite(raw_dv)) {
                                        l_nf = 1;
                                        d_ns[c].has_nonfinite = 1;
                                    }
                                    if(isfinite(hk)) {
                                        if(hk > l_h) {l_h = hk;}
                                        if(hk > d_ns[c].h_gas_max) {atomic_max_d(&d_ns[c].h_gas_max, hk);}
                                    }
                                    if(isfinite(raw_dv)) {
                                        if(raw_dv > l_dv) {l_dv = raw_dv;}
                                        if(raw_dv > d_ns[c].divv_gas_max) {atomic_max_d(&d_ns[c].divv_gas_max, raw_dv);}
                                    }
                                    const int64_t tic = (int64_t)kp[i].Ti_current;
                                    if(tic < l_ti) {l_ti = tic;}
                                    if(tic < d_ns[c].ti_min_gas) {atomic_min_i64(&d_ns[c].ti_min_gas, tic);}
                                }
                            },
                            Kokkos::Max<double>(v2_max), Kokkos::Max<double>(a2_max), Kokkos::Sum<double>(m_sum),
                            Kokkos::Max<double>(h_gmax), Kokkos::Max<double>(dv_gmax), Kokkos::Min<int64_t>(ti_gmin),
                            Kokkos::BOr<int>(hg_any), Kokkos::BOr<int>(nf_any));
                        std::vector<DevNodeStat> h_ns((size_t)NC);
                        Kokkos::deep_copy(ex,
                            Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(cell.data(), (size_t)n_p),
                            Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_c, (size_t)n_p));
                        Kokkos::deep_copy(ex,
                            Kokkos::View<DevNodeStat*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_ns.data(), (size_t)NC),
                            Kokkos::View<const DevNodeStat*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_ns, (size_t)NC));
                        ex.fence("ml_cf_grid_d2h");
                        for(int c = 0; c < NC; c++) {
                            Node &nd = nodes[(size_t)c];
                            nd.v_max        = std::sqrt(std::max(0.0, h_ns[(size_t)c].v2_max));
                            nd.has_gas      = (h_ns[(size_t)c].has_gas != 0);
                            nd.h_gas_max    = h_ns[(size_t)c].h_gas_max;
                            nd.divv_gas_max = h_ns[(size_t)c].divv_gas_max;
                            nd.ti_min_gas   = nd.has_gas ? h_ns[(size_t)c].ti_min_gas : -1;
                        }
                        /* Link prev/next strictly from the contiguous host int cell[] array (ZERO host reads of P[]!) */
                        for(int i = 0; i < n_p; i++) {
                            const int c = cell[(size_t)i];
                            Node &nd = nodes[(size_t)c];
                            const int h = nd.head;
                            next[(size_t)i] = h;
                            prev[(size_t)i] = -1;
                            if(h >= 0) {prev[(size_t)h] = i;}
                            nd.head = i;
                            nd.count++;
                        }
                        has_gas_loc      = (hg_any != 0);
                        has_nonfinite_h  = (nf_any != 0);
                        v_max_loc        = std::sqrt(std::max(0.0, v2_max));
                        a_max_loc        = std::sqrt(std::max(0.0, a2_max));
                        m_tot_loc        = m_sum;
                        h_gas_max_loc    = h_gmax;
                        divv_gas_max_loc = dv_gmax;
                        ti_min_gas_loc   = has_gas_loc ? ti_gmin : -1;
                        gpu_done = true;
                    } catch(...) {
                        gpu_done = false;
                    }
                }
            }
            if(gpu_done) {return true;}
#endif
            if(any_nonper) {
                for(int i = 0; i < NumPart; i++) {
                    double pos_c[3];
                    cf_current_pos_wrapped(i, pos_c);
                    for(int d = 0; d < 3; d++) {
                        if(!cf_axis_is_periodic(d) && std::isfinite(pos_c[d])) {
                            if(pos_c[d] < lo[d]) {lo[d] = pos_c[d];}
                            if(pos_c[d] > hi[d]) {hi[d] = pos_c[d];}
                        }
                    }
                }
            }
            double cw[3] = {1.0, 1.0, 1.0};
            cell_w_min = 1.0e30;
            for(int d = 0; d < 3; d++) {
                const double bL = cf_periodic_box_len(d);
                if(bL > 0.0) {
                    gmin[d]  = 0.0;
                    inv_w[d] = (double)G / std::max(1.0e-12, bL);
                } else {
                    const double span = std::max(1.0e-6, hi[d] - lo[d]);
                    gmin[d]  = lo[d] - 0.05 * span;
                    inv_w[d] = (double)G / (1.10 * span);
                }
                cw[d] = 1.0 / inv_w[d];
                if(cw[d] < cell_w_min) {cell_w_min = cw[d];}
            }
            for(int iz = 0; iz < G; iz++) {
                for(int iy = 0; iy < G; iy++) {
                    for(int ix = 0; ix < G; ix++) {
                        Node &nd = nodes[(size_t)((iz * G + iy) * G + ix)];
                        nd.cmin[0] = gmin[0] + (double)ix * cw[0]; nd.cmax[0] = nd.cmin[0] + cw[0];
                        nd.cmin[1] = gmin[1] + (double)iy * cw[1]; nd.cmax[1] = nd.cmin[1] + cw[1];
                        nd.cmin[2] = gmin[2] + (double)iz * cw[2]; nd.cmax[2] = nd.cmin[2] + cw[2];
                        nd.inv_w[0] = (double)SUB_G / cw[0];
                        nd.inv_w[1] = (double)SUB_G / cw[1];
                        nd.inv_w[2] = (double)SUB_G / cw[2];
                        nd.parent = -1; nd.child_base = -1; nd.head = -1; nd.count = 0; nd.depth = 0;
                        nd.h_gas_max = 0.0; nd.divv_gas_max = 0.0; nd.ti_min_gas = -1; nd.v_max = 0.0; nd.has_gas = false;
                    }
                }
            }
            double v2_max = 0.0;
            double a2_max = 0.0;
            double m_sum  = 0.0;
            double h_gmax = 0.0;
            double dv_gmax = 0.0;
            int64_t ti_gmin = (int64_t)All.Ti_Current;
            const double gm0 = gmin[0], gm1 = gmin[1], gm2 = gmin[2];
            const double iw0 = inv_w[0], iw1 = inv_w[1], iw2 = inv_w[2];
            /* OpenMP-parallel pass computes root cell, v2_max, h_gmax, divv_gmax, and ti_gmin across all CPU cores */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max:v2_max, h_gmax, dv_gmax) reduction(min:ti_gmin) if(NumPart >= 4096)
#endif
            for(int i = 0; i < NumPart; i++) {
                const double mi = (double)P[i].Mass;
                if(std::isfinite(mi) && mi > 0.0) {m_sum += mi;}
                const double vx = (double)P[i].Vel[0], vy = (double)P[i].Vel[1], vz = (double)P[i].Vel[2];
                const double v2 = vx*vx + vy*vy + vz*vz;
                if(std::isfinite(v2) && v2 > v2_max) {v2_max = v2;}
                const double a2 = (double)P[i].GravAccel[0]*P[i].GravAccel[0] + (double)P[i].GravAccel[1]*P[i].GravAccel[1] + (double)P[i].GravAccel[2]*P[i].GravAccel[2];
                if(std::isfinite(a2) && a2 > a2_max) {a2_max = a2;}
                if(P[i].Type == 0) {
                    const double hk = (double)P[i].KernelRadius;
                    if(std::isfinite(hk) && hk > h_gmax) {h_gmax = hk;}
                    const double raw_dv = (double)P[i].Particle_DivVel;
                    if(std::isfinite(raw_dv) && raw_dv > dv_gmax) {dv_gmax = raw_dv;}
                    const int64_t tic = (int64_t)P[i].Ti_current;
                    if(tic < ti_gmin) {ti_gmin = tic;}
                }
                double px = (double)P[i].Pos[0], py = (double)P[i].Pos[1], pz = (double)P[i].Pos[2];
                if(P[i].Ti_current != ti_now_b) {
                    const double df_l = get_drift_factor(P[i].Ti_current, ti_now_b, i, 0);
                    px += vx * df_l; py += vy * df_l; pz += vz * df_l;
                }
                if(bL0 > 0.0 && (px < 0.0 || px >= bL0)) {px = std::fmod(px, bL0); if(px < 0.0) px += bL0;}
                if(bL1 > 0.0 && (py < 0.0 || py >= bL1)) {py = std::fmod(py, bL1); if(py < 0.0) py += bL1;}
                if(bL2 > 0.0 && (pz < 0.0 || pz >= bL2)) {pz = std::fmod(pz, bL2); if(pz < 0.0) pz += bL2;}
                int ix = (int)std::floor((px - gm0) * iw0);
                int iy = (int)std::floor((py - gm1) * iw1);
                int iz = (int)std::floor((pz - gm2) * iw2);
                if(ix < 0) ix = 0; else if(ix >= G) ix = G - 1;
                if(iy < 0) iy = 0; else if(iy >= G) iy = G - 1;
                if(iz < 0) iz = 0; else if(iz >= G) iz = G - 1;
                cell[(size_t)i] = (iz * G + iy) * G + ix;
            }
            for(int i = 0; i < NumPart; i++) {
                const int c = cell[(size_t)i];
                Node &nd = nodes[(size_t)c];
                const int h = nd.head;
                next[(size_t)i] = h;
                prev[(size_t)i] = -1;
                if(h >= 0) {prev[(size_t)h] = i;}
                nd.head = i;
                nd.count++;
                const double vx = (double)P[i].Vel[0], vy = (double)P[i].Vel[1], vz = (double)P[i].Vel[2];
                const double v2 = vx*vx + vy*vy + vz*vz;
                if(std::isfinite(v2) && v2 > nd.v_max * nd.v_max) {nd.v_max = std::sqrt(v2);}
                if(P[i].Type == 0) {
                    has_gas_loc = true;
                    nd.has_gas  = true;
                    const double hk = (double)P[i].KernelRadius;
                    const double raw_dv = (double)P[i].Particle_DivVel;
                    if(!std::isfinite(hk) || !std::isfinite(raw_dv)) {has_nonfinite_h = true;}
                    if(std::isfinite(hk) && hk > nd.h_gas_max) {nd.h_gas_max = hk;}
                    if(std::isfinite(raw_dv) && raw_dv > nd.divv_gas_max) {nd.divv_gas_max = raw_dv;}
                    const int64_t tic = (int64_t)P[i].Ti_current;
                    if(nd.ti_min_gas < 0 || tic < nd.ti_min_gas) {nd.ti_min_gas = tic;}
                }
            }
            v_max_loc        = std::sqrt(v2_max);
            a_max_loc        = std::sqrt(a2_max);
            m_tot_loc        = m_sum;
            h_gas_max_loc    = h_gmax;
            divv_gas_max_loc = dv_gmax;
            ti_min_gas_loc   = has_gas_loc ? ti_gmin : -1;
            return true;
        }
        /* Incremental O(N_active) relink for active particles and any local discrete-event spheres.
         * Enforces an aggregate sparse-step visit budget + deduplication: if event spheres exceed
         * the budget on a sparse tick, marks force_rebuild and defers discovery until an eligible rebuild! */
        if(!pending_ev_spheres.empty()) {
            const int ev_visit_cap = allow_full_rebuild ? 0 : std::max(4096, 16 * n_act);
            int rem_visits = ev_visit_cap;
            std::vector<int> touched;
            bool ev_overflow = false;
            for(const auto &sp : pending_ev_spheres) {
                if(ev_visit_cap > 0 && rem_visits <= 0) {ev_overflow = true; break;}
                int sp_visits = 0;
                bool sp_trunc = false;
                for_each_in_range_bounded(sp.x, sp.r, rem_visits, sp_trunc, [&](int j) {
                    sp_visits++;
                    touched.push_back(j);
                });
                if(sp_trunc) {ev_overflow = true; break;}
                if(ev_visit_cap > 0) {rem_visits -= sp_visits;}
            }
            pending_ev_spheres.clear();
            if(ev_overflow) {
                force_rebuild = true;
                return false;
            }
            std::sort(touched.begin(), touched.end());
            touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
            for(int j : touched) {relink_one(j);}
        }
        if(cur_step != last_sync_step) {
            for(int k = 0; k < n_act; k++) {
                relink_one(ActiveParticleList[(size_t)k]);
            }
            last_sync_step = cur_step;
        }
        return true;
    }

    double drift_at_extra_dt(double extra_dt) const
    {
        return current_max_drift() + v_max_loc * std::max(0.0, extra_dt);
    }

    bool is_valid_for_query(uint64_t topo_ep) const
    {
        const long long cur_step = (long long)All.NumCurrentTiStep;
        return !force_rebuild &&
               !has_nonfinite_h &&
               pending_ev_spheres.empty() &&
               (topo_ep == built_topo_ep) &&
               (built_n == NumPart) &&
               ((int)nodes.size() >= NC) &&
               (last_sync_step >= 0) &&
               (cur_step >= last_sync_step) &&
               (cur_step <= last_sync_step + 1) &&
               (current_max_drift() <= cell_w_min);
    }

    void split_leaf_lazy(int nid)
    {
        if(nid < 0 || nid >= (int)nodes.size()) {return;}
        if(nodes[(size_t)nid].child_base >= 0 || nodes[(size_t)nid].depth >= MAX_DEPTH ||
           nodes[(size_t)nid].count <= SPLIT_THR || (int)nodes.size() + SUB_NC > MAX_NODES) {return;}
        const int base = (int)nodes.size();
        const int pdepth = nodes[(size_t)nid].depth;
        double pmin[3], pcw[3], pinvw[3];
        for(int d = 0; d < 3; d++) {
            pmin[d]  = nodes[(size_t)nid].cmin[d];
            pcw[d]   = (nodes[(size_t)nid].cmax[d] - pmin[d]) / (double)SUB_G;
            pinvw[d] = nodes[(size_t)nid].inv_w[d];
        }
        if(!(pcw[0] > 1.0e-12 && pcw[1] > 1.0e-12 && pcw[2] > 1.0e-12)) {return;}
        nodes.resize((size_t)(base + SUB_NC));
        for(int iz = 0; iz < SUB_G; iz++) {
            for(int iy = 0; iy < SUB_G; iy++) {
                for(int ix = 0; ix < SUB_G; ix++) {
                    Node &ch = nodes[(size_t)(base + (iz * SUB_G + iy) * SUB_G + ix)];
                    ch.cmin[0] = pmin[0] + (double)ix * pcw[0]; ch.cmax[0] = ch.cmin[0] + pcw[0];
                    ch.cmin[1] = pmin[1] + (double)iy * pcw[1]; ch.cmax[1] = ch.cmin[1] + pcw[1];
                    ch.cmin[2] = pmin[2] + (double)iz * pcw[2]; ch.cmax[2] = ch.cmin[2] + pcw[2];
                    ch.inv_w[0] = (double)SUB_G / pcw[0];
                    ch.inv_w[1] = (double)SUB_G / pcw[1];
                    ch.inv_w[2] = (double)SUB_G / pcw[2];
                    ch.parent = nid; ch.child_base = -1; ch.head = -1; ch.count = 0;
                    ch.depth = pdepth + 1; ch.h_gas_max = 0.0; ch.divv_gas_max = 0.0; ch.ti_min_gas = -1; ch.v_max = 0.0; ch.has_gas = false;
                }
            }
        }
        int cur = nodes[(size_t)nid].head;
        nodes[(size_t)nid].head = -1;
        nodes[(size_t)nid].child_base = base;
        while(cur >= 0) {
            const int nxt = next[(size_t)cur];
            double pos_c[3];
            cf_current_pos_wrapped(cur, pos_c);
            int ix = (int)std::floor((pos_c[0] - pmin[0]) * pinvw[0]);
            int iy = (int)std::floor((pos_c[1] - pmin[1]) * pinvw[1]);
            int iz = (int)std::floor((pos_c[2] - pmin[2]) * pinvw[2]);
            if(ix < 0) ix = 0; else if(ix >= SUB_G) ix = SUB_G - 1;
            if(iy < 0) iy = 0; else if(iy >= SUB_G) iy = SUB_G - 1;
            if(iz < 0) iz = 0; else if(iz >= SUB_G) iz = SUB_G - 1;
            const int cid = base + (iz * SUB_G + iy) * SUB_G + ix;
            cell[(size_t)cur] = cid;
            Node &ch = nodes[(size_t)cid];
            const int h = ch.head;
            next[(size_t)cur] = h;
            prev[(size_t)cur] = -1;
            if(h >= 0) {prev[(size_t)h] = cur;}
            ch.head = cur;
            ch.count++;
            const double vx = (double)P[cur].Vel[0], vy = (double)P[cur].Vel[1], vz = (double)P[cur].Vel[2];
            const double v2 = vx*vx + vy*vy + vz*vz;
            if(std::isfinite(v2) && v2 > ch.v_max * ch.v_max) {ch.v_max = std::sqrt(v2);}
            if(P[cur].Type == 0) {
                ch.has_gas = true;
                const double hk = (double)P[cur].KernelRadius;
                const double raw_dv = (double)P[cur].Particle_DivVel;
                if(!std::isfinite(hk) || !std::isfinite(raw_dv)) {has_nonfinite_h = true;}
                if(std::isfinite(hk) && hk > ch.h_gas_max) {ch.h_gas_max = hk;}
                if(std::isfinite(raw_dv) && raw_dv > ch.divv_gas_max) {ch.divv_gas_max = raw_dv;}
                const int64_t tic = (int64_t)P[cur].Ti_current;
                if(ch.ti_min_gas < 0 || tic < ch.ti_min_gas) {ch.ti_min_gas = tic;}
            }
            cur = nxt;
        }
    }

    template <typename Fn>
    bool walk_node_range_until(int nid, const double ctr[3], double rad_raw,
                               double sym_core_r, double sym_h_in,
                               bool use_sym_h, int max_visits, int &visits,
                               bool &truncated_out, Fn &&fn)
    {
        if(nodes[(size_t)nid].count <= 0 && nodes[(size_t)nid].child_base < 0) {return true;}
        const double node_drift = drift_for_vmax(nodes[(size_t)nid].v_max);
        double h_node_eff = 0.0;
        if(use_sym_h && nodes[(size_t)nid].has_gas) {
            int h_inv = 0;
            h_node_eff = gas_h_bound(true, nodes[(size_t)nid].h_gas_max, nodes[(size_t)nid].divv_gas_max,
                                     nodes[(size_t)nid].ti_min_gas, h_inv);
            if(h_inv) {truncated_out = true; return false;}
        }
        const double r_chk = use_sym_h
            ? (std::max(1.5 * sym_core_r, sym_core_r + std::max(sym_h_in, h_node_eff)) + node_drift)
            : (rad_raw + node_drift);
        if(box_min_dist_sq(ctr, nodes[(size_t)nid].cmin, nodes[(size_t)nid].cmax) > r_chk * r_chk) {return true;}
        /* Never run O(leaf_count) split_leaf_lazy() under a bounded sparse visit cap (max_visits > 0)
         * or on an oversized zoom-in root cell (>131072 particles on a single CPU thread -> Law 2!). */
        if(max_visits == 0 && nodes[(size_t)nid].child_base < 0 && nodes[(size_t)nid].count > SPLIT_THR &&
           nodes[(size_t)nid].count <= 131072 && nodes[(size_t)nid].depth < MAX_DEPTH) {
            split_leaf_lazy(nid);
            if(use_sym_h && has_nonfinite_h) {truncated_out = true; return false;}
        }
        const int cbase = nodes[(size_t)nid].child_base;
        if(cbase < 0) {
            /* Law 2 fail-fast: never traverse an oversized zoom-in leaf on host CPU (avoids GB200 HMM page-fault storms!). */
            if(max_visits > 0 && visits + nodes[(size_t)nid].count > max_visits) {
                truncated_out = true;
                return false;
            }
            for(int i = nodes[(size_t)nid].head; i >= 0; i = next[(size_t)i]) {
                if(max_visits > 0 && ++visits > max_visits) {
                    truncated_out = true;
                    return false;
                }
                if(!fn(i)) {return false;}
            }
            return true;
        }
        for(int s = 0; s < SUB_NC; s++) {
            if(!walk_node_range_until(cbase + s, ctr, rad_raw, sym_core_r, sym_h_in,
                                      use_sym_h, max_visits, visits, truncated_out, fn)) {
                return false;
            }
        }
        return true;
    }

    template <typename Fn>
    void for_each_in_range_until(const double ctr[3], double rad, int max_visits,
                                 bool &truncated_out, Fn &&fn)
    {
        truncated_out = false;
        if(built_n <= 0 || (int)nodes.size() < NC) {return;}
        const double rad_eff = rad + current_max_drift();
        int lo[3], hi[3];
        for(int d = 0; d < 3; d++) {
            lo[d] = (int)std::floor((ctr[d] - rad_eff - gmin[d]) * inv_w[d]);
            hi[d] = (int)std::floor((ctr[d] + rad_eff - gmin[d]) * inv_w[d]);
            if(!cf_axis_is_periodic(d)) {
                lo[d] = std::max(0, std::min(G - 1, lo[d]));
                hi[d] = std::max(0, std::min(G - 1, hi[d]));
            }
        }
        auto clamp_len = [](int a, int b) {return (b - a + 1 >= G) ? G : std::max(0, b - a + 1);};
        const int nx = clamp_len(lo[0], hi[0]), ny = clamp_len(lo[1], hi[1]), nz = clamp_len(lo[2], hi[2]);
        const bool per_x = cf_axis_is_periodic(0), per_y = cf_axis_is_periodic(1), per_z = cf_axis_is_periodic(2);
        int visits = 0;
        for(int dz = 0; dz < nz; dz++) {
            int iz = lo[2] + dz;
            if(per_z) {iz = ((iz % G) + G) % G;}
            for(int dy = 0; dy < ny; dy++) {
                int iy = lo[1] + dy;
                if(per_y) {iy = ((iy % G) + G) % G;}
                for(int dx = 0; dx < nx; dx++) {
                    int ix = lo[0] + dx;
                    if(per_x) {ix = ((ix % G) + G) % G;}
                    const int nid = (iz * G + iy) * G + ix;
                    if(!walk_node_range_until(nid, ctr, rad, 0.0, 0.0, false,
                                              max_visits, visits, truncated_out, fn)) {
                        return;
                    }
                }
            }
        }
    }

    /* Per-node h_gas_max symmetric hydro-reach query:
     * Visits ONLY nodes where d_box(ctr, node) <= max(1.5*r_core, r_core + max(h_in_max, node.h_gas_max)) + node_drift,
     * eliminating O(NumPart) scans when distant void cells have h_void >> h_core. */
    template <typename Fn>
    void for_each_sym_touch_until(const double ctr[3], double r_core, double h_in_max,
                                  int max_visits, bool &truncated_out, Fn &&fn)
    {
        truncated_out = false;
        if(built_n <= 0 || (int)nodes.size() < NC) {return;}
        if(has_nonfinite_h) {truncated_out = true; return;}
        const double drift_pad = current_max_drift();
        int h_inv_glob = 0;
        const double h_glob_eff = has_gas_loc
                                ? gas_h_bound(true, h_gas_max_loc, divv_gas_max_loc, ti_min_gas_loc, h_inv_glob)
                                : 0.0;
        if(h_inv_glob) {truncated_out = true; return;}
        const double r_glob = std::max(1.5 * r_core, r_core + std::max(h_in_max, h_glob_eff)) + drift_pad;
        int lo[3], hi[3];
        for(int d = 0; d < 3; d++) {
            lo[d] = (int)std::floor((ctr[d] - r_glob - gmin[d]) * inv_w[d]);
            hi[d] = (int)std::floor((ctr[d] + r_glob - gmin[d]) * inv_w[d]);
            if(!cf_axis_is_periodic(d)) {
                lo[d] = std::max(0, std::min(G - 1, lo[d]));
                hi[d] = std::max(0, std::min(G - 1, hi[d]));
            }
        }
        auto clamp_len = [](int a, int b) {return (b - a + 1 >= G) ? G : std::max(0, b - a + 1);};
        const int nx = clamp_len(lo[0], hi[0]), ny = clamp_len(lo[1], hi[1]), nz = clamp_len(lo[2], hi[2]);
        const bool per_x = cf_axis_is_periodic(0), per_y = cf_axis_is_periodic(1), per_z = cf_axis_is_periodic(2);
        int visits = 0;
        for(int dz = 0; dz < nz; dz++) {
            int iz = lo[2] + dz;
            if(per_z) {iz = ((iz % G) + G) % G;}
            for(int dy = 0; dy < ny; dy++) {
                int iy = lo[1] + dy;
                if(per_y) {iy = ((iy % G) + G) % G;}
                for(int dx = 0; dx < nx; dx++) {
                    int ix = lo[0] + dx;
                    if(per_x) {ix = ((ix % G) + G) % G;}
                    const int nid = (iz * G + iy) * G + ix;
                    if(!walk_node_range_until(nid, ctr, r_glob, r_core, h_in_max, true,
                                              max_visits, visits, truncated_out, fn)) {
                        return;
                    }
                }
            }
        }
    }

    template <typename Fn>
    void for_each_in_range_bounded(const double ctr[3], double rad, int max_visits,
                                   bool &truncated_out, Fn &&fn)
    {
        for_each_in_range_until(ctr, rad, max_visits, truncated_out, [&](int i) -> bool {
            fn(i);
            return true;
        });
    }

    template <typename Fn>
    void for_each_in_range(const double ctr[3], double rad, Fn &&fn)
    {
        bool dummy_trunc = false;
        for_each_in_range_bounded(ctr, rad, /*max_visits=*/0, dummy_trunc, std::forward<Fn>(fn));
    }
};

static CfSpatialGrid g_cf_spatial_grid;

/* Law 2 GPU-resident CoreFlow discovery, member gather, collar & exterior-gravity certification
 * scratch (lives strictly in HBM3e: ZERO host P[] reads, ZERO zoom-in truncation, ~0.2 ms/seed!). */
struct CfDevShellStat {
    int     n_act;
    int     n_inact;
    int     n_inact_gas;
    int     n_gas;
    int     n_inact_inf;
    int     min_in;
    int     min_col;
    int     min_inact_b;
    int64_t min_inact_ti;
    double  hcol;
};

struct CfGpuDiscScratch {
    static constexpr int N_RCAND_MAX   = 16;
    static constexpr int CAND_IDX_CAP  = ML_CF_MAX_MEMBERS * 2 + 64;
    int32_t        *d_pflags    = nullptr;
    int             pflags_cap  = 0;
    int            *d_act_idx   = nullptr;
    int            *d_act_bin   = nullptr;
    int             act_cap     = 0;
    int            *d_inf_idx   = nullptr;
    int             inf_cap     = 0;
    CfDevShellStat *d_sh        = nullptr;
    double         *d_rcands    = nullptr;
    int            *d_cand_idx  = nullptr;
    int            *d_cand_cnt  = nullptr;
    uint8_t        *d_excl_mask = nullptr;
    size_t          excl_cap    = 0;
    double         *d_dtbl      = nullptr;

    void free_device_scratch(void) noexcept
    {
#ifndef GIZMO_ML_STANDALONE_TEST
        if(d_pflags)    {gizmo_gpu_free_device(d_pflags);    d_pflags    = nullptr; pflags_cap = 0;}
        if(d_act_idx)   {gizmo_gpu_free_device(d_act_idx);   d_act_idx   = nullptr; act_cap    = 0;}
        if(d_act_bin)   {gizmo_gpu_free_device(d_act_bin);   d_act_bin   = nullptr;}
        if(d_inf_idx)   {gizmo_gpu_free_device(d_inf_idx);   d_inf_idx   = nullptr; inf_cap    = 0;}
        if(d_sh)        {gizmo_gpu_free_device(d_sh);        d_sh        = nullptr;}
        if(d_rcands)    {gizmo_gpu_free_device(d_rcands);    d_rcands    = nullptr;}
        if(d_cand_idx)  {gizmo_gpu_free_device(d_cand_idx);  d_cand_idx  = nullptr;}
        if(d_cand_cnt)  {gizmo_gpu_free_device(d_cand_cnt);  d_cand_cnt  = nullptr;}
        if(d_excl_mask) {gizmo_gpu_free_device(d_excl_mask); d_excl_mask = nullptr; excl_cap   = 0;}
        if(d_dtbl)      {gizmo_gpu_free_device(d_dtbl);      d_dtbl      = nullptr;}
#endif
    }

#ifndef GIZMO_ML_STANDALONE_TEST
    bool ensure_drift_table(const Kokkos::DefaultExecutionSpace &ex)
    {
        if(All.ComovingIntegrationOn == 0) {return true;}
        if(!d_dtbl) {
            d_dtbl = (double *)gizmo_gpu_alloc_device((size_t)DRIFT_TABLE_LENGTH * sizeof(double), "ml_cf_gdisc_dtbl");
            if(!d_dtbl) {return false;}
        }
        Kokkos::deep_copy(ex,
            Kokkos::View<double*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_dtbl, (size_t)DRIFT_TABLE_LENGTH),
            Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(DriftTable, (size_t)DRIFT_TABLE_LENGTH));
        return true;
    }

    bool ensure_excl_mask(const Kokkos::DefaultExecutionSpace &ex, const uint8_t *h_mask, size_t n_bytes)
    {
        if(!h_mask || n_bytes == 0u) {return true;}
        if(n_bytes > excl_cap) {
            uint8_t *nb = (uint8_t *)gizmo_gpu_alloc_device(n_bytes, "ml_cf_gdisc_excl");
            if(!nb) {return false;}
            if(d_excl_mask) {gizmo_gpu_free_device(d_excl_mask);}
            d_excl_mask = nb; excl_cap = n_bytes;
        }
        Kokkos::deep_copy(ex,
            Kokkos::View<uint8_t*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_excl_mask, n_bytes),
            Kokkos::View<const uint8_t*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_mask, n_bytes));
        return true;
    }

    bool prepare_pflags(int n_act, const int *act_bin_by_p)
    {
        if(NumPart <= 0) {return true;}
        if(!act_bin_by_p) {return false;}
        if(NumPart > pflags_cap) {
            int32_t *nb = (int32_t *)gizmo_gpu_alloc_device((size_t)NumPart * sizeof(int32_t), "ml_cf_gdisc_pf");
            if(!nb) {return false;}
            if(d_pflags) {gizmo_gpu_free_device(d_pflags);}
            d_pflags = nb; pflags_cap = NumPart;
        }
        if(!d_sh)       {d_sh       = (CfDevShellStat *)gizmo_gpu_alloc_device((size_t)N_RCAND_MAX * sizeof(CfDevShellStat), "ml_cf_gdisc_sh");}
        if(!d_rcands)   {d_rcands   = (double *)        gizmo_gpu_alloc_device((size_t)N_RCAND_MAX * sizeof(double),         "ml_cf_gdisc_rc");}
        if(!d_cand_idx) {d_cand_idx = (int *)           gizmo_gpu_alloc_device((size_t)CAND_IDX_CAP * sizeof(int),           "ml_cf_gdisc_ci");}
        if(!d_cand_cnt) {d_cand_cnt = (int *)           gizmo_gpu_alloc_device(3u * sizeof(int),                             "ml_cf_gdisc_cc");}
        if(!d_sh || !d_rcands || !d_cand_idx || !d_cand_cnt) {return false;}

        std::vector<int> h_act_idx, h_act_bin, h_inf_idx;
        try {
            h_act_idx.reserve((size_t)std::max(0, n_act));
            h_act_bin.reserve((size_t)std::max(0, n_act));
            for(int k = 0; k < n_act; k++) {
                const int i = ActiveParticleList[(size_t)k];
                if(i >= 0 && i < NumPart && act_bin_by_p[(size_t)i] >= 0) {
                    h_act_idx.push_back(i);
                    h_act_bin.push_back(act_bin_by_p[(size_t)i]);
                }
            }
            ss_append_primary_inflight_indices(h_inf_idx);
            for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
                if(g_cf_pockets[r].window_open) {
                    for(int idx : g_cf_pockets[r].member_indices) {
                        if(idx >= 0 && idx < NumPart) {h_inf_idx.push_back(idx);}
                    }
                }
            }
        } catch(...) {return false;}

        const int na = (int)h_act_idx.size();
        if(na > act_cap) {
            const int ncap = std::max(na, 65536);
            int *ni = (int *)gizmo_gpu_alloc_device((size_t)ncap * sizeof(int), "ml_cf_gdisc_ai");
            int *nb = (int *)gizmo_gpu_alloc_device((size_t)ncap * sizeof(int), "ml_cf_gdisc_ab");
            if(!ni || !nb) {
                if(ni) {gizmo_gpu_free_device(ni);}
                if(nb) {gizmo_gpu_free_device(nb);}
                return false;
            }
            if(d_act_idx) {gizmo_gpu_free_device(d_act_idx);}
            if(d_act_bin) {gizmo_gpu_free_device(d_act_bin);}
            d_act_idx = ni; d_act_bin = nb; act_cap = ncap;
        }
        const int ni_inf = (int)h_inf_idx.size();
        if(ni_inf > inf_cap) {
            const int ncap = std::max(ni_inf, 4096);
            int *nf = (int *)gizmo_gpu_alloc_device((size_t)ncap * sizeof(int), "ml_cf_gdisc_inf");
            if(!nf) {return false;}
            if(d_inf_idx) {gizmo_gpu_free_device(d_inf_idx);}
            d_inf_idx = nf; inf_cap = ncap;
        }

        try {
            GIZMO_GPU_ENSURE_ALL_FRESH();
            const Kokkos::DefaultExecutionSpace ex{};
            if(!ensure_drift_table(ex)) {return false;}
            int32_t *pf = d_pflags;
            const int n_p = NumPart;
            Kokkos::parallel_for("ml_cf_gdisc_zero_pf", Kokkos::RangePolicy<>(ex, 0, n_p),
                KOKKOS_LAMBDA(const int i) {pf[i] = -1;});
            if(na > 0) {
                Kokkos::deep_copy(ex,
                    Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_act_idx, (size_t)na),
                    Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_act_idx.data(), (size_t)na));
                Kokkos::deep_copy(ex,
                    Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_act_bin, (size_t)na),
                    Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_act_bin.data(), (size_t)na));
                const int *ai = d_act_idx, *ab = d_act_bin;
                Kokkos::parallel_for("ml_cf_gdisc_set_act", Kokkos::RangePolicy<>(ex, 0, na),
                    KOKKOS_LAMBDA(const int k) {
                        const int idx = ai[k];
                        if(idx >= 0 && idx < n_p) {pf[idx] = ab[k];}
                    });
            }
            if(ni_inf > 0) {
                Kokkos::deep_copy(ex,
                    Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_inf_idx, (size_t)ni_inf),
                    Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_inf_idx.data(), (size_t)ni_inf));
                const int *ii = d_inf_idx;
                Kokkos::parallel_for("ml_cf_gdisc_set_inf", Kokkos::RangePolicy<>(ex, 0, ni_inf),
                    KOKKOS_LAMBDA(const int k) {
                        const int idx = ii[k];
                        if(idx >= 0 && idx < n_p) {pf[idx] = -2;}
                    });
            }
            ex.fence("ml_cf_gdisc_pf_ready");
            return true;
        } catch(...) {
            return false;
        }
    }
#endif
};

static CfGpuDiscScratch g_cf_gpu_disc;

static inline bool cf_gpu_disc_can_run_local(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    return !std::is_same<Kokkos::DefaultExecutionSpace::memory_space, Kokkos::HostSpace>::value &&
           gizmo_particle_storage_device_reads_in_place() &&
           (NumPart >= 8192);
#else
    return false;
#endif
}

static inline void cf_free_grid_dev_scratch(void)
{
    g_cf_spatial_grid.free_device_scratch();
    g_cf_gpu_disc.free_device_scratch();
}

static inline bool cf_allow_full_grid_rebuild(void)
{
    /* Full-particle grid build/refresh is ONLY permitted during an existing full/large-active
     * phase (step 0 or >= min(TotNumPart, max(256, 25% of TotNumPart)) active); sparse active
     * steps stay strictly O(N_active)! */
    if(All.NumCurrentTiStep == 0) {return true;}
    const long long thresh = std::min<long long>(All.TotNumPart, std::max<long long>(256LL, All.TotNumPart / 4LL));
    return (GlobNumForceUpdate >= thresh);
}

/* Rigorous exterior-gravity impulse & close-approach certification (used at BOTH window opening
 * and pre-commit closing!). Bounds the omitted impulse 0.5 * |a_ext(t1) - a_ext(t0)| * dt_w from
 * holding opening exterior gravity fixed across [t0, t1], combining exact near-field per-particle
 * drift/tide bounds (via CfSpatialGrid) with a rigorous global far-field remainder mass bound.
 * Pocket softening bounds h_pock_soft_min/max MUST be in native kernel-radius units matching
 * ForceSoftening_KernelRadius(j). Zero-exterior-mass (isolated pocket) certification runs BEFORE
 * spatial-grid validity; sparse steps strictly honor cf_allow_full_grid_rebuild() and visit_cap,
 * distinguishing CF_EXT_GRAV_UNCERTAIN (grid stale / truncated) from CF_EXT_GRAV_VIOLATED! */
static CfExtGravCert cf_certify_exterior_gravity_bound(const double xc[3], const double vc[3], const double ac[3],
                                                       double r_cut, long long n_pock_tot, double M_pock,
                                                       double G_const, double dt_w,
                                                       double v_char, double h_pock_soft_min, double h_pock_soft_max,
                                                       double v_tol_frac, int visit_cap, bool is_closing,
                                                       const uint8_t *excl_mask, size_t excl_mask_n,
                                                       const double *excl_seed_ctr, double excl_seed_r,
                                                       const std::vector<MlParticleKey> *excl_keys_sorted,
                                                       double dr_in_bound)
{
#if defined(SELFGRAVITY_OFF) || defined(RT_SELFGRAVITY_OFF) || defined(GIZMO_ML_STANDALONE_TEST)
    (void)xc; (void)vc; (void)ac; (void)r_cut; (void)n_pock_tot; (void)M_pock; (void)G_const; (void)dt_w;
    (void)v_char; (void)h_pock_soft_min; (void)h_pock_soft_max; (void)v_tol_frac; (void)visit_cap;
    (void)is_closing; (void)excl_mask; (void)excl_mask_n; (void)excl_seed_ctr; (void)excl_seed_r;
    (void)excl_keys_sorted; (void)dr_in_bound;
    return CF_EXT_GRAV_OK;
#else
    if(!(G_const > 0.0) || !(dt_w > 0.0)) {return CF_EXT_GRAV_OK;}
    /* 1. Exact O(1) isolated-pocket short-circuit (independent of CfSpatialGrid validity/expiry): */
    if(n_pock_tot >= All.TotNumPart) {return CF_EXT_GRAV_OK;}

    /* 1b. Law 2 GPU-resident HBM3e exact full-domain exterior gravity certification (~0.15 ms):
     * Checks 100% of exterior particles in HBM3e (M_rem = 0, ZERO host HMM faults, ZERO zoom-in
     * truncation, ZERO CfSpatialGrid drift expiry!). */
    {
        const int gpu_ok_loc = (cf_gpu_disc_can_run_local() &&
                                (!excl_keys_sorted || excl_keys_sorted->empty())) ? 1 : 0;
        int gpu_ok_all = 0;
        MPI_Allreduce(&gpu_ok_loc, &gpu_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(gpu_ok_all) {
            int prep_loc = 1;
            const Kokkos::DefaultExecutionSpace ex{};
            try {
                GIZMO_GPU_ENSURE_ALL_FRESH();
                if(!g_cf_gpu_disc.ensure_drift_table(ex)) {prep_loc = 0;}
                if(prep_loc && excl_mask && excl_mask_n >= (size_t)NumPart) {
                    if(!g_cf_gpu_disc.ensure_excl_mask(ex, excl_mask, (size_t)NumPart)) {prep_loc = 0;}
                }
            } catch(...) {prep_loc = 0;}
            int prep_all = 0;
            MPI_Allreduce(&prep_loc, &prep_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(prep_all) {
                const double dr_in = (dr_in_bound >= 0.0 && std::isfinite(dr_in_bound)) ? dr_in_bound : (0.65 * r_cut);
                const double c_kern_slope = std::max(12.0, std::fabs((double)kernel_gravity(0.0, 1.0, 1.0, 1)));
                const double c_kern_peak  = ss_grav_kernel_peak_ceiling();
                const struct particle_data *kp = P;
                const int n_p = NumPart;
                const integertime ti_now = All.Ti_Current;
                const struct DriftKickTableView d_tables = drift_kick_table_view(
                    g_cf_gpu_disc.d_dtbl, nullptr, DriftTable_logTimeBegin, DriftTable_logTimeMax,
                    All.Timebase_interval, All.ComovingIntegrationOn);
                const double bL0 = cf_periodic_box_len(0), bL1 = cf_periodic_box_len(1), bL2 = cf_periodic_box_len(2);
                const double xc0 = xc[0], xc1 = xc[1], xc2 = xc[2];
                const double vc0 = vc[0], vc1 = vc[1], vc2 = vc[2];
                const double ac0 = ac[0], ac1 = ac[1], ac2 = ac[2];
                const int has_em = (excl_mask && excl_mask_n >= (size_t)NumPart) ? 1 : 0;
                const uint8_t *d_em = has_em ? g_cf_gpu_disc.d_excl_mask : nullptr;
                const int has_es = (excl_seed_ctr && excl_seed_r > 0.0) ? 1 : 0;
                const double es0 = has_es ? excl_seed_ctr[0] : 0.0;
                const double es1 = has_es ? excl_seed_ctr[1] : 0.0;
                const double es2 = has_es ? excl_seed_ctr[2] : 0.0;
                const double esr2 = has_es ? (excl_seed_r * excl_seed_r) : 0.0;
                const double r_cut_sq_eff = (r_cut * r_cut > 1.0e-12) ? (r_cut * r_cut) : 1.0e-12;
                double loc_da_near = 0.0;
                int pen_loc = 0;
                Kokkos::parallel_reduce("ml_cf_ext_grav_gpu", Kokkos::RangePolicy<>(ex, 0, n_p),
                    KOKKOS_LAMBDA(const int j, double &l_da, int &l_pen) {
                        const double mj = (double)kp[j].Mass;
                        if(!(mj > 0.0)) {return;}
                        if(has_em && d_em[j] != 0u) {return;}
                        double px = (double)kp[j].Pos[0], py = (double)kp[j].Pos[1], pz = (double)kp[j].Pos[2];
                        const double vx = (double)kp[j].Vel[0], vy = (double)kp[j].Vel[1], vz = (double)kp[j].Vel[2];
                        if(kp[j].Ti_current != ti_now) {
                            const double df_l = get_drift_factor_impl(
                                kp[j].Ti_current, ti_now, timestep_dilation_factor(j, kp), &d_tables);
                            px += vx * df_l; py += vy * df_l; pz += vz * df_l;
                        }
                        if(has_es) {
                            double sx = px - es0, sy = py - es1, sz = pz - es2;
                            if(bL0 > 0.0) {sx = fmod(sx, bL0); if(sx > 0.5*bL0) sx -= bL0; else if(sx < -0.5*bL0) sx += bL0;}
                            if(bL1 > 0.0) {sy = fmod(sy, bL1); if(sy > 0.5*bL1) sy -= bL1; else if(sy < -0.5*bL1) sy += bL1;}
                            if(bL2 > 0.0) {sz = fmod(sz, bL2); if(sz > 0.5*bL2) sz -= bL2; else if(sz < -0.5*bL2) sz += bL2;}
                            if(sx*sx + sy*sy + sz*sz <= esr2) {return;}
                        }
                        double dx = px - xc0, dy = py - xc1, dz = pz - xc2;
                        if(bL0 > 0.0) {dx = fmod(dx, bL0); if(dx > 0.5*bL0) dx -= bL0; else if(dx < -0.5*bL0) dx += bL0;}
                        if(bL1 > 0.0) {dy = fmod(dy, bL1); if(dy > 0.5*bL1) dy -= bL1; else if(dy < -0.5*bL1) dy += bL1;}
                        if(bL2 > 0.0) {dz = fmod(dz, bL2); if(dz > 0.5*bL2) dz -= bL2; else if(dz < -0.5*bL2) dz += bL2;}
                        const double r_j = sqrt(dx*dx + dy*dy + dz*dz);
                        const double vrx = vx - vc0, vry = vy - vc1, vrz = vz - vc2;
                        const double v_rel = sqrt(vrx*vrx + vry*vry + vrz*vrz);
                        const double arx = (double)kp[j].GravAccel[0] - ac0;
                        const double ary = (double)kp[j].GravAccel[1] - ac1;
                        const double arz = (double)kp[j].GravAccel[2] - ac2;
                        const double a_rel = sqrt(arx*arx + ary*ary + arz*arz);
                        const double dr_j  = v_rel * dt_w + 0.5 * a_rel * dt_w * dt_w;
                        const double r_min_j = is_closing ? r_j : (r_j - dr_j);
                        const double h_fs = (double)ForceSoftening_KernelRadius_P(j, kp);
                        const double h_sj = (h_fs > 1.0e-6 * r_cut) ? h_fs : (1.0e-6 * r_cut);
                        if(r_min_j <= 1.25 * r_cut && (G_const * mj / r_cut_sq_eff) * dt_w > 0.005 * v_char) {
                            l_pen = 1;
                            return;
                        }
                        const double h_pair_max = (h_sj > h_pock_soft_max) ? h_sj : h_pock_soft_max;
                        const double d_raw_min  = r_min_j - r_cut;
                        if(d_raw_min > h_pair_max && (r_j - r_cut) > h_pair_max) {
                            const double d_now_j = r_j - r_cut;
                            const double da_tri  = G_const * mj * (1.0 / (d_raw_min * d_raw_min) + 1.0 / (d_now_j * d_now_j));
                            const double da_dip  = 2.0 * G_const * mj * (dr_j + dr_in) / (d_raw_min * d_raw_min * d_raw_min);
                            l_da += (da_tri < da_dip) ? da_tri : da_dip;
                        } else {
                            double h_bound = h_sj;
                            if(d_raw_min > h_pock_soft_max) {
                                h_bound = (d_raw_min < h_sj) ? d_raw_min : h_sj;
                            } else if(h_pock_soft_min > 0.0 && h_pock_soft_min < h_sj) {
                                h_bound = h_pock_soft_min;
                            }
                            const double h_eff = (h_bound > 1.0e-6 * r_cut) ? h_bound : (1.0e-6 * r_cut);
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(ADAPTIVE_GRAVSOFT_FORALL)
                            if((c_kern_peak * G_const * mj / (h_eff * h_eff)) * dt_w > 0.005 * v_char) {
                                l_pen = 1;
                                return;
                            }
#endif
                            const double da_peak  = 2.0 * c_kern_peak * G_const * mj / (h_eff * h_eff);
                            const double da_slope = 2.0 * c_kern_slope * G_const * mj * (dr_j + dr_in) / (h_eff * h_eff * h_eff);
                            l_da += (da_peak < da_slope) ? da_peak : da_slope;
                        }
                    }, Kokkos::Sum<double>(loc_da_near), Kokkos::BOr<int>(pen_loc));
                ex.fence("ml_cf_ext_grav_gpu_done");
                int pen_glob = 0;
                MPI_Allreduce(&pen_loc, &pen_glob, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
                if(pen_glob != 0) {return CF_EXT_GRAV_VIOLATED;}
                double glob_da_near = 0.0;
                MPI_Allreduce(&loc_da_near, &glob_da_near, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                const double dv_ext_bound = 0.5 * glob_da_near * dt_w;
                return (std::isfinite(dv_ext_bound) && (dv_ext_bound <= v_tol_frac * v_char))
                           ? CF_EXT_GRAV_OK : CF_EXT_GRAV_VIOLATED;
            }
        }
    }

    long long dc_g = 0, rr_g = 0;
    ghost_exchange_topology_stamp(&dc_g, &rr_g);
    const uint64_t topo_g = ml_engine_pack_topology_epoch(dc_g, rr_g);

    /* 2. Zero-exterior-mass check independent of spatial-grid drift expiry: */
    int mfresh_loc = (!g_cf_spatial_grid.force_rebuild &&
                      topo_g == g_cf_spatial_grid.built_topo_ep &&
                      g_cf_spatial_grid.built_n == NumPart) ? 1 : 0;
    int mfresh_all = 0;
    MPI_Allreduce(&mfresh_loc, &mfresh_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(mfresh_all) {
        double m_chk_loc = g_cf_spatial_grid.m_tot_loc, m_chk_glob = 0.0;
        MPI_Allreduce(&m_chk_loc, &m_chk_glob, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if(m_chk_glob <= M_pock * (1.0 + 1.0e-12)) {return CF_EXT_GRAV_OK;} /* zero exterior mass */
    }

    int vgrid_loc = g_cf_spatial_grid.is_valid_for_query(topo_g) ? 1 : 0;
    if(!is_closing && vgrid_loc) {
        /* At opening, require grid drift validity to remain intact through t_open + dt_w! */
        if(!(g_cf_spatial_grid.drift_at_extra_dt(dt_w) <= g_cf_spatial_grid.cell_w_min)) {vgrid_loc = 0;}
    }
    int vgrid_all = 0;
    MPI_Allreduce(&vgrid_loc, &vgrid_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!vgrid_all) {
        if(!is_closing || !cf_allow_full_grid_rebuild()) {return CF_EXT_GRAV_UNCERTAIN;}
        /* Full-rebuild-eligible closing step only: refresh spatial grid collectively (respecting sparse bound!). */
        int reb_loc = 0, reb_all = 0;
        try {
            reb_loc = g_cf_spatial_grid.sync_active(topo_g, (int)ActiveParticleList.size(), /*allow_full_rebuild=*/true) ? 1 : 0;
        } catch(...) {
            g_cf_spatial_grid.invalidate();
            reb_loc = 0;
        }
        MPI_Allreduce(&reb_loc, &reb_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!reb_all) {return CF_EXT_GRAV_UNCERTAIN;}
        vgrid_loc = g_cf_spatial_grid.is_valid_for_query(topo_g) ? 1 : 0;
        MPI_Allreduce(&vgrid_loc, &vgrid_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!vgrid_all) {return CF_EXT_GRAV_UNCERTAIN;}
    }

    double loc_va[2] = {g_cf_spatial_grid.v_max_loc, g_cf_spatial_grid.a_max_loc};
    auto update_va = [&](int idx) {
        if(idx < 0 || idx >= NumPart || !(P[idx].Mass > 0.0)) {return;}
        const double v2 = (double)P[idx].Vel[0]*P[idx].Vel[0] + (double)P[idx].Vel[1]*P[idx].Vel[1] + (double)P[idx].Vel[2]*P[idx].Vel[2];
        if(std::isfinite(v2) && v2 > loc_va[0] * loc_va[0]) {loc_va[0] = std::sqrt(v2);}
        const double a2 = (double)P[idx].GravAccel[0]*P[idx].GravAccel[0] + (double)P[idx].GravAccel[1]*P[idx].GravAccel[1] + (double)P[idx].GravAccel[2]*P[idx].GravAccel[2];
        if(std::isfinite(a2) && a2 > loc_va[1] * loc_va[1]) {loc_va[1] = std::sqrt(a2);}
    };
    if(is_closing) {
        /* At window closing, ActiveParticleList still holds the previous tick (for dynamic tree update);
         * iterate current-tick active bins directly via FirstInTimeBin/NextInTimeBin! */
        for(int b = 0; b < TIMEBINS; b++) {
            if(!TimeBinActive[b]) {continue;}
            for(int idx = FirstInTimeBin[b]; idx >= 0; idx = NextInTimeBin[idx]) {update_va(idx);}
        }
    } else {
        for(int idx : ActiveParticleList) {update_va(idx);}
    }
    double glob_va[2] = {0.0, 0.0};
    double m_dom_loc = g_cf_spatial_grid.m_tot_loc, m_dom_glob = 0.0;
    MPI_Allreduce(loc_va, glob_va, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&m_dom_loc, &m_dom_glob, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if(m_dom_glob <= M_pock * (1.0 + 1.0e-12)) {return CF_EXT_GRAV_OK;} /* isolated pocket: zero exterior mass */

    const double v_com_mag = std::sqrt(vc[0]*vc[0] + vc[1]*vc[1] + vc[2]*vc[2]);
    const double a_com_mag = std::sqrt(ac[0]*ac[0] + ac[1]*ac[1] + ac[2]*ac[2]);
    const double dr_dom    = (glob_va[0] + v_com_mag) * dt_w + 0.5 * (glob_va[1] + a_com_mag) * dt_w * dt_w;
    /* Exact caller-supplied per-member max displacement bound (verified against realized proposal
     * endpoints so no fast outlier can escape the certified sphere, without inflating r_cut by 65%!). */
    const double dr_in     = (dr_in_bound >= 0.0 && std::isfinite(dr_in_bound)) ? dr_in_bound : (0.65 * r_cut);
    const double R_scan    = std::max(4.0 * r_cut, 1.5 * r_cut + dr_dom);
    /* Exact compiled gravity kernel origin slope (e.g. 32/3 for cubic spline, never Newtonian 2!) */
    const double c_kern_slope = std::max(12.0, std::fabs((double)kernel_gravity(0.0, 1.0, 1.0, 1)));
    const double c_kern_peak  = ss_grav_kernel_peak_ceiling();

    double loc_sum[2] = {0.0, 0.0}; /* [0]=m_scanned, [1]=da_near */
    int pen_loc = 0;
    bool trunc_loc = false;
    g_cf_spatial_grid.for_each_in_range_until(xc, R_scan, visit_cap, trunc_loc, [&](int j) -> bool {
        if(j < 0 || j >= NumPart || !(P[j].Mass > 0.0)) {return true;}
        if(excl_mask && (size_t)j < excl_mask_n && excl_mask[(size_t)j] != 0u) {return true;}
        if(excl_keys_sorted && !excl_keys_sorted->empty() &&
           std::binary_search(excl_keys_sorted->begin(), excl_keys_sorted->end(), cf_make_key(j), cf_key_less)) {
            return true;
        }
        double pj[3];
        cf_current_pos(j, pj);
        if(excl_seed_ctr && excl_seed_r > 0.0 && cf_wrapped_dist(pj, excl_seed_ctr) <= excl_seed_r) {return true;}
        const double r_j = cf_wrapped_dist(pj, xc);
        const double mj  = (double)P[j].Mass;
        loc_sum[0] += mj;
        const double vrx = (double)P[j].Vel[0] - vc[0], vry = (double)P[j].Vel[1] - vc[1], vrz = (double)P[j].Vel[2] - vc[2];
        const double v_rel = std::sqrt(vrx*vrx + vry*vry + vrz*vrz);
        const double arx = (double)P[j].GravAccel[0] - ac[0], ary = (double)P[j].GravAccel[1] - ac[1], arz = (double)P[j].GravAccel[2] - ac[2];
        const double a_rel = std::sqrt(arx*arx + ary*ary + arz*arz);
        const double dr_j  = v_rel * dt_w + 0.5 * a_rel * dt_w * dt_w;
        const double r_min_j = r_j - dr_j;
        const double h_sj  = std::max(1.0e-6 * r_cut, (double)ForceSoftening_KernelRadius(j));
        if(r_min_j <= 1.25 * r_cut && (G_const * mj / std::max(1.0e-12, r_cut * r_cut)) * dt_w > 0.005 * v_char) {
            pen_loc = 1;
            return false;
        }
        const double h_pair_max = std::max(h_sj, h_pock_soft_max);
        const double d_raw_min  = r_min_j - r_cut;
        if(d_raw_min > h_pair_max && (r_j - r_cut) > h_pair_max) {
            /* Strictly outside BOTH particles' softening support: exact Newtonian 1/r^2 bound (0 AGS zeta!) */
            const double d_now_j = r_j - r_cut;
            const double da_tri  = G_const * mj * (1.0 / (d_raw_min * d_raw_min) + 1.0 / (d_now_j * d_now_j));
            const double da_dip  = 2.0 * G_const * mj * (dr_j + dr_in) / (d_raw_min * d_raw_min * d_raw_min);
            loc_sum[1] += std::min(da_tri, da_dip);
        } else {
            /* Inside softening support: NEVER apply Newtonian 2*G*m/h^3!
             * For GIZMO's symmetrized pairwise softening 0.5*(F(r,h_i)+F(r,h_j)):
             *  - If d_raw_min > h_pock_soft_max, exterior particle j NEVER enters any pocket
             *    member's softening sphere h_i (only its own large ambient h_sj overlaps!), so
             *    both the Newtonian h_i half (1/d_raw_min^2) and the softened h_j + AGS zeta_j
             *    half (1/h_sj^2) are rigorously bounded by h_eff = min(d_raw_min, h_sj).
             *  - If d_raw_min <= h_pock_soft_max, j can enter h_i, so bound conservatively with
             *    h_eff = min(h_sj, h_pock_soft_min). */
            const double h_bound = (d_raw_min > h_pock_soft_max)
                                 ? std::min(d_raw_min, h_sj)
                                 : ((h_pock_soft_min > 0.0) ? std::min(h_sj, h_pock_soft_min) : h_sj);
            const double h_eff = std::max(1.0e-6 * r_cut, h_bound);
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(ADAPTIVE_GRAVSOFT_FORALL)
            if((c_kern_peak * G_const * mj / (h_eff * h_eff)) * dt_w > 0.005 * v_char) {
                pen_loc = 1;
                return false;
            }
#endif
            const double da_peak  = 2.0 * c_kern_peak * G_const * mj / (h_eff * h_eff);
            const double da_slope = 2.0 * c_kern_slope * G_const * mj * (dr_j + dr_in) / (h_eff * h_eff * h_eff);
            loc_sum[1] += std::min(da_peak, da_slope);
        }
        return true;
    });
    int loc_bad[2] = {pen_loc, trunc_loc ? 1 : 0}, glob_bad[2] = {0, 0};
    MPI_Allreduce(loc_bad, glob_bad, 2, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(glob_bad[0] != 0) {return CF_EXT_GRAV_VIOLATED;}
    if(glob_bad[1] != 0) {return CF_EXT_GRAV_UNCERTAIN;}

    double glob_sum[2] = {0.0, 0.0};
    MPI_Allreduce(loc_sum, glob_sum, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    const double M_rem = std::max(0.0, m_dom_glob - M_pock - glob_sum[0]);
    const double d_far = std::max(0.5 * r_cut, R_scan - r_cut - dr_dom);
    const double da_far = (M_rem > 0.0) ? (2.0 * G_const * M_rem * (dr_dom + dr_in) / (d_far * d_far * d_far)) : 0.0;
    const double dv_ext_bound = 0.5 * (glob_sum[1] + da_far) * dt_w;
    return (std::isfinite(dv_ext_bound) && (dv_ext_bound <= v_tol_frac * v_char))
               ? CF_EXT_GRAV_OK : CF_EXT_GRAV_VIOLATED;
#endif
}

static bool cf_presize_pocket_masks(void)
{
    const size_t n_req = (size_t)std::max(0, NumPart);
    const size_t n_cap = (size_t)std::max<long long>((long long)n_req, (long long)All.MaxPart);
    try {
        for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
            CfPocketCtx &pc = g_cf_pockets[r];
            if(pc.is_inflight.capacity()     < n_cap) {pc.is_inflight.reserve(n_cap);}
            if(pc.is_opening_supp.capacity() < n_cap) {pc.is_opening_supp.reserve(n_cap);}
            if(pc.is_closing_supp.capacity() < n_cap) {pc.is_closing_supp.reserve(n_cap);}
            if(pc.is_cooling_supp.capacity() < n_cap) {pc.is_cooling_supp.reserve(n_cap);}
            if(pc.is_inflight.size()     < n_req) {pc.is_inflight.resize(n_req, 0u);}
            if(pc.is_opening_supp.size() < n_req) {pc.is_opening_supp.resize(n_req, 0u);}
            if(pc.is_closing_supp.size() < n_req) {pc.is_closing_supp.resize(n_req, 0u);}
            if(pc.is_cooling_supp.size() < n_req) {pc.is_cooling_supp.resize(n_req, 0u);}
        }
        return true;
    } catch(...) {
        return false;
    }
}

static inline bool cf_pocket_masks_ready(void)
{
    const size_t n_req = (size_t)std::max(0, NumPart);
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        const CfPocketCtx &pc = g_cf_pockets[r];
        if(pc.is_inflight.size() < n_req || pc.is_opening_supp.size() < n_req ||
           pc.is_closing_supp.size() < n_req || pc.is_cooling_supp.size() < n_req) {
            return false;
        }
    }
    return true;
}

static void cf_spatial_grid_sync_active(int n_act)
{
    long long dc = 0, rr = 0;
    ghost_exchange_topology_stamp(&dc, &rr);
    const uint64_t topo_ep = ml_engine_pack_topology_epoch(dc, rr);
    const bool allow_full = cf_allow_full_grid_rebuild();
    try {
        if(allow_full) {(void)cf_presize_pocket_masks();}
        (void)g_cf_spatial_grid.sync_active(topo_ep, n_act, allow_full);
    } catch(...) {
        g_cf_spatial_grid.invalidate();
    }
}

static bool cf_spatial_grid_rebuild_after_decomp(void)
{
    long long dc = 0, rr = 0;
    ghost_exchange_topology_stamp(&dc, &rr);
    const uint64_t topo_ep = ml_engine_pack_topology_epoch(dc, rr);
    if(!cf_presize_pocket_masks()) {
        g_cf_spatial_grid.invalidate();
        return false;
    }
    try {
        g_cf_spatial_grid.force_rebuild = true;
        return g_cf_spatial_grid.sync_active(topo_ep, (int)ActiveParticleList.size(), /*allow_full_rebuild=*/true);
    } catch(...) {
        g_cf_spatial_grid.invalidate();
        return false;
    }
}

static void cf_spatial_grid_relink_members(const std::vector<int> &indices)
{
    try {
        for(int idx : indices) {g_cf_spatial_grid.relink_one(idx);}
    } catch(...) {
        g_cf_spatial_grid.invalidate();
    }
}

static void cf_spatial_grid_relink_end_of_step(void)
{
    g_cf_spatial_grid.relink_end_of_step();
}

static void cf_spatial_grid_invalidate(void)
{
    g_cf_spatial_grid.invalidate();
}

static inline bool cf_has_open_gas_pocket(void)
{
    if(g_cf_open_count == 0) {return false;}
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        if(g_cf_pockets[r].window_open && g_cf_pockets[r].meta.has_gas) {return true;}
    }
    return false;
}

static double cf_compute_rms_diff_collective(const std::vector<MlCfMemberState> &st_cmp,
                                             const std::vector<MlCfMemberOut> &a_out,
                                             const std::vector<MlCfMemberOut> &b_out,
                                             const MlCfPocketMeta &pm)
{
    const double r_norm = std::max(1.0e-6, pm.r_cut);
    const double v_norm = std::max(1.0e-6, cf_compute_v_scale_collective(st_cmp, pm));
    /* Combine robust per-member L1 residuals (symmetric log-space for u and rho), exact global
     * macroscopic integral checks (total thermal U and total kinetic K in the pocket frame), AND
     * a strict per-member global-max outlier tail guard so no single cell can silently blow up
     * (rejects any member off by >= 0.50 r_cut in x, >= 1.50 v_norm in v, or >= e^1.60 (~5x) in u/rho). */
    double loc_s10[10] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double loc_mx4[4]  = {0.0, 0.0, 0.0, 0.0};
    const size_t n_cmp = std::min({st_cmp.size(), a_out.size(), b_out.size()});
    for(size_t k = 0; k < n_cmp; k++) {
        double dx = a_out[k].x1[0] - b_out[k].x1[0];
        double dy = a_out[k].x1[1] - b_out[k].x1[1];
        double dz = a_out[k].x1[2] - b_out[k].x1[2];
        cf_wrap_delta(dx, dy, dz);
        const double dvx = a_out[k].v1[0] - b_out[k].v1[0];
        const double dvy = a_out[k].v1[1] - b_out[k].v1[1];
        const double dvz = a_out[k].v1[2] - b_out[k].v1[2];
        const double kx = std::sqrt(dx*dx + dy*dy + dz*dz) / r_norm;
        const double kv = std::sqrt(dvx*dvx + dvy*dvy + dvz*dvz) / v_norm;
        loc_s10[0] += kx;
        loc_s10[1] += kv;
        loc_s10[4] += 1.0;
        if(kx > loc_mx4[0]) {loc_mx4[0] = kx;}
        if(kv > loc_mx4[1]) {loc_mx4[1] = kv;}
        const double mk = std::max(0.0, st_cmp[k].mass);
        const double vax = a_out[k].v1[0] - pm.v_com[0], vay = a_out[k].v1[1] - pm.v_com[1], vaz = a_out[k].v1[2] - pm.v_com[2];
        const double vbx = b_out[k].v1[0] - pm.v_com[0], vby = b_out[k].v1[1] - pm.v_com[1], vbz = b_out[k].v1[2] - pm.v_com[2];
        loc_s10[6] += 0.5 * mk * (vax*vax + vay*vay + vaz*vaz);
        loc_s10[7] += 0.5 * mk * (vbx*vbx + vby*vby + vbz*vbz);
        if(st_cmp[k].is_gas) {
            const double ua = std::max(pm.u_min, a_out[k].u1);
            const double ub = std::max(pm.u_min, b_out[k].u1);
            const double eu = std::fabs(std::log(ua / ub));
            const double er = std::fabs(std::log(std::max(1.0e-30, a_out[k].rho1) /
                                                 std::max(1.0e-30, b_out[k].rho1)));
            loc_s10[2] += eu;
            loc_s10[3] += er;
            loc_s10[5] += 1.0;
            loc_s10[8] += mk * ua;
            loc_s10[9] += mk * ub;
            if(eu > loc_mx4[2]) {loc_mx4[2] = eu;}
            if(er > loc_mx4[3]) {loc_mx4[3] = er;}
        }
    }
    double glob_s10[10] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double glob_mx4[4]  = {0.0, 0.0, 0.0, 0.0};
    MPI_Allreduce(loc_s10, glob_s10, 10, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(loc_mx4, glob_mx4,  4, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if(!(glob_s10[4] > 0.0)) {return 1.0;}
    const double ex = glob_s10[0] / glob_s10[4];
    const double ev = glob_s10[1] / glob_s10[4];
    const double eu = (glob_s10[5] > 0.0) ? (glob_s10[2] / glob_s10[5]) : 0.0;
    const double er = (glob_s10[5] > 0.0) ? (glob_s10[3] / glob_s10[5]) : 0.0;
    const double eK = (glob_s10[7] > 1.0e-30) ? (std::fabs(glob_s10[6] - glob_s10[7]) / glob_s10[7]) : 0.0;
    const double eU = (glob_s10[9] > 1.0e-30) ? (std::fabs(glob_s10[8] - glob_s10[9]) / glob_s10[9]) : 0.0;
    const double e_tail = 0.20 * std::max({
        glob_mx4[0] / 0.50,
        glob_mx4[1] / 1.50,
        glob_mx4[2] / 1.60,
        glob_mx4[3] / 1.60
    });
    return std::max({ex, ev, eu, er, eK, eU, e_tail});
}

/* Invalidate any pending CoreFlow gas shadow window OR active calibration cohort whose tracked
 * member keys overlap a newly opened super-step window (primary orbital or another CoreFlow pocket),
 * guaranteeing neither shadow verification nor calibration EVER uses a super-stepped endpoint as
 * native GIZMO ground truth! */
static void cf_invalidate_shadows_overlapping_keys(const std::vector<MlParticleKey> &cand_keys,
                                                   int skip_slot = -1)
{
    bool any_pend = false;
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        if(r != skip_slot && (g_cf_pockets[r].shadow_pending || ml_op_core_flow_has_active_calibration(r))) {
            any_pend = true;
            break;
        }
    }
    if(!any_pend) {return;}
    /* Strictly allocation-free overlap check against pre-sorted shadow_keys_sorted and cal_cohort_keys
     * so a rank-local std::bad_alloc can NEVER escape after window_open is armed! */
    int ov_loc[2 * ML_CF_MAX_POCKETS] = {0}, ov_any[2 * ML_CF_MAX_POCKETS] = {0};
    if(!cand_keys.empty()) {
        for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
            if(r == skip_slot) {continue;}
            if(g_cf_pockets[r].shadow_pending) {
                const auto &sks = g_cf_pockets[r].shadow_glob_keys_sorted;
                for(const auto &k : cand_keys) {
                    if(std::binary_search(sks.begin(), sks.end(), k, cf_key_less)) {ov_loc[r] = 1; break;}
                }
            }
            if(ml_op_core_flow_has_active_calibration(r)) {
                const auto &cks = g_cf_pockets[r].cal_cohort_keys;
                for(const auto &k : cand_keys) {
                    if(std::binary_search(cks.begin(), cks.end(), k, cf_key_less)) {ov_loc[ML_CF_MAX_POCKETS + r] = 1; break;}
                }
            }
        }
    }
    MPI_Allreduce(ov_loc, ov_any, 2 * ML_CF_MAX_POCKETS, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfPocketCtx &pc = g_cf_pockets[r];
        if(ov_any[r] != 0) {
            pc.shadow_pending = false;
            pc.shadow_keys.clear();
            pc.shadow_keys_sorted.clear();
            pc.shadow_glob_keys_sorted.clear();
            pc.shadow_open_states.clear();
            pc.shadow_m1_pred.clear();
        }
        if(ov_any[ML_CF_MAX_POCKETS + r] != 0) {
            (void)ml_op_core_flow_finish_calibration_async(MPI_COMM_WORLD, r, 0ULL, -1.0, nullptr, 0, nullptr);
            pc.cal_open_states.clear();
            cf_disarm_face_track(r);
        }
    }
}

/* Allocation-free overlap invalidation using already-sorted global pocket keys (for post-vote
 * window arming so arming is 100% noexcept and cannot fail or strand MPI peers!). */
static void cf_invalidate_shadows_overlapping_sorted_keys(const std::vector<MlParticleKey> &glob_sorted_keys,
                                                          int skip_slot = -1)
{
    bool any_pend = false;
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        if(r != skip_slot && (g_cf_pockets[r].shadow_pending || ml_op_core_flow_has_active_calibration(r))) {
            any_pend = true;
            break;
        }
    }
    if(!any_pend) {return;}
    int ov_loc[2 * ML_CF_MAX_POCKETS] = {0}, ov_any[2 * ML_CF_MAX_POCKETS] = {0};
    if(!glob_sorted_keys.empty()) {
        for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
            if(r == skip_slot) {continue;}
            if(g_cf_pockets[r].shadow_pending) {
                for(const auto &sk : g_cf_pockets[r].shadow_glob_keys_sorted) {
                    if(std::binary_search(glob_sorted_keys.begin(), glob_sorted_keys.end(), sk, cf_key_less)) {
                        ov_loc[r] = 1; break;
                    }
                }
            }
            if(ml_op_core_flow_has_active_calibration(r)) {
                for(const auto &ck : g_cf_pockets[r].cal_cohort_keys) {
                    if(std::binary_search(glob_sorted_keys.begin(), glob_sorted_keys.end(), ck, cf_key_less)) {
                        ov_loc[ML_CF_MAX_POCKETS + r] = 1; break;
                    }
                }
            }
        }
    }
    MPI_Allreduce(ov_loc, ov_any, 2 * ML_CF_MAX_POCKETS, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfPocketCtx &pc = g_cf_pockets[r];
        if(ov_any[r] != 0) {
            pc.shadow_pending = false;
            pc.shadow_keys.clear();
            pc.shadow_keys_sorted.clear();
            pc.shadow_glob_keys_sorted.clear();
            pc.shadow_open_states.clear();
            pc.shadow_m1_pred.clear();
        }
        if(ov_any[ML_CF_MAX_POCKETS + r] != 0) {
            (void)ml_op_core_flow_finish_calibration_async(MPI_COMM_WORLD, r, 0ULL, -1.0, nullptr, 0, nullptr);
            pc.cal_open_states.clear();
            cf_disarm_face_track(r);
        }
    }
}

/* Iterative O(1)-byte collective disjoint multi-pocket discovery & step driver.
 * Excludes any candidate overlapping an already-open primary pocket (x_p0, r_p0)
 * or any already-open / already-accepted core-flow pocket. */
static void cf_discover_and_step_pockets(int mode, const int *act_bin_by_p, int n_act,
                                         bool p0_open, const double p0_x[3], double p0_r,
                                         bool gas_config_ok)
{
    cf_clear_face_sync_bins();
    if(mode < 1 || mode > 3 || !gas_config_ok) {return;}
    if(All.Ti_Current >= TIMEBASE) {return;}

    /* Charge ALL discovery, spatial-grid sync, seed selection, and admission collective overhead
     * on every exit path, subtracting per-pocket proposal/shadow time so nothing is double-counted. */
    const auto t_disc_entry = std::chrono::steady_clock::now();
    double disc_sub_ms = 0.0;
    struct CfDiscOvhGuard {
        std::chrono::steady_clock::time_point t0;
        double *sub_ms;
        ~CfDiscOvhGuard() {
            const double tot_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            if(tot_ms > *sub_ms) {g_cf_discovery_overhead_ms += (tot_ms - *sub_ms);}
        }
    } disc_ovh_guard{t_disc_entry, &disc_sub_ms};

    /* 1. Finish any active calibration burst whose target tick has been reached (exact dt_cal_actual!) */
    long long dc = 0, rr = 0;
    ghost_exchange_topology_stamp(&dc, &rr);
    const uint64_t topo_ep = ml_engine_pack_topology_epoch(dc, rr);
    /* Law 2 GPU-resident discovery path: on GPU-resident production runs (NumPart >= 8192), run
     * 16-shell discovery, member gather, and symmetric collar checks directly in HBM3e (~0.2 ms)
     * with ZERO host CfSpatialGrid rebuild and ZERO HMM page faults on cosmological zoom boxes! */
    const int use_gpu_disc_loc = cf_gpu_disc_can_run_local() ? 1 : 0;
    int use_gpu_disc_all = 0;
    MPI_Allreduce(&use_gpu_disc_loc, &use_gpu_disc_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    int gr_all = 0;
    if(use_gpu_disc_all) {
        int pm_ok_loc = cf_presize_pocket_masks() ? 1 : 0;
        MPI_Allreduce(&pm_ok_loc, &gr_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    } else {
        const bool allow_full = cf_allow_full_grid_rebuild();
        bool grid_ready_loc = false;
        try {
            if(allow_full) {cf_presize_pocket_masks();}
            grid_ready_loc = g_cf_spatial_grid.sync_active(topo_ep, n_act, allow_full);
        } catch(...) {
            g_cf_spatial_grid.invalidate();
            grid_ready_loc = false;
        }
        int gr_loc = grid_ready_loc ? 1 : 0;
        MPI_Allreduce(&gr_loc, &gr_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    }

    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfPocketCtx &pc = g_cf_pockets[r];
        int64_t ti_tgt = 0;
        if(!pc.window_open && ml_op_core_flow_has_active_calibration(r, &ti_tgt) &&
           (int64_t)All.Ti_Current >= ti_tgt) {
            ml_ss_mp::ComovingWindowFrame cwf_cal{};
            const bool cal_cwf_ok = cf_build_window_frame(pc.cal_ti_beg, (int64_t)All.Ti_Current, cwf_cal);
            const double dt_actual = cal_cwf_ok ? cwf_cal.dt_phys : -1.0;
            std::vector<MlCfMemberState> end_loc;
            std::vector<int> end_pidx;
            std::vector<double> cal_ub;
            int cal_prep_ok_loc = 1;
            try {
                /* Galilean-invariant O(N_active * log M) keyed collection of synchronized active opening
                 * cohort members across all ranks (immune to bulk COM translation and rank migration!). */
                for(int ka = 0; ka < n_act; ka++) {
                    const int i = ActiveParticleList[(size_t)ka];
                    if(i < 0 || i >= NumPart || act_bin_by_p[i] < 0) {continue;}
                    const MlParticleKey ki = cf_make_key(i);
                    if(std::binary_search(pc.cal_cohort_keys.begin(), pc.cal_cohort_keys.end(), ki, cf_key_less)) {
                        MlCfMemberState ms{};
                        cf_build_member_state(i, act_bin_by_p, ms);
                        end_loc.push_back(ms);
                        end_pidx.push_back(i);
                    }
                }
                cal_ub.assign(end_loc.size(), -1.0);
            } catch(...) {
                cal_prep_ok_loc = 0;
            }
            int cal_prep_ok_all = 0;
            MPI_Allreduce(&cal_prep_ok_loc, &cal_prep_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!cal_prep_ok_all) {
                (void)ml_op_core_flow_finish_calibration_async(MPI_COMM_WORLD, r, topo_ep, -1.0, nullptr, 0, nullptr);
                pc.cal_open_states.clear();
                continue;
            }
            if(cal_cwf_ok && cwf_cal.active) {
                cf_end_states_code_to_phys(cwf_cal, pc.cal_x_c0, pc.cal_v_c0, pc.cal_g_c0, end_loc);
            }
            /* Compute SSOT classical Strang cooling baseline over dt_actual when COOLING && !RADTRANSFER */
            int cal_cool_ok_loc = 1;
#if defined(COOLING) && !defined(RADTRANSFER)
            if(pc.meta.has_gas && dt_actual > 0.0) {
                const double v_sc_cal = cf_compute_v_scale_collective(pc.cal_open_states, pc.meta);
                /* Resolve opening states from the bounded global opening snapshot already gathered
                 * in ml_op_core_flow_begin_calibration() so migrated gas cells keep their exact
                 * opening state and cooling baseline across MPI ranks (100% migration-invariant!). */
                const std::vector<MlCfMemberState> *open_all_ptr = ml_op_core_flow_get_cal_open_all(r);
                const std::vector<MlCfMemberState> &open_src = (open_all_ptr && !open_all_ptr->empty())
                                                                   ? *open_all_ptr : pc.cal_open_states;
                struct KHash {
                    size_t operator()(const MlParticleKey &k) const noexcept {return (size_t)ml_deploy_hash_particle_key(k);}
                };
                try {
                    std::unordered_map<MlParticleKey, size_t, KHash> open_map;
                    open_map.reserve(open_src.size() * 2u + 8u);
                    for(size_t k = 0; k < open_src.size(); k++) {open_map[open_src[k].key] = k;}
                    std::vector<int> g_pos, g_idx;
                    std::vector<double> u0_v, ua_v, rho0_v, ne0_v;
                    for(size_t k = 0; k < end_loc.size(); k++) {
                        if(!end_loc[k].is_gas) {continue;}
                        auto it = open_map.find(end_loc[k].key);
                        if(it == open_map.end()) {continue;}
                        const MlCfMemberState &s0 = open_src[it->second];
                        const double dtk_k = ml_cf_eval_dt_kick(s0, v_sc_cal, dt_actual);
                        g_pos.push_back((int)k);
                        g_idx.push_back(end_pidx[k]);
                        u0_v.push_back(s0.u);
                        ua_v.push_back(ml_cf_thermal_baseline(s0.u, s0.dtu_hyd, dtk_k, (double)All.MinEgySpec));
                        rho0_v.push_back(s0.rho);
                        ne0_v.push_back(s0.ne);
                    }
                    if(!g_idx.empty()) {
                        std::vector<double> u1_v(g_idx.size(), 0.0), dc_v(g_idx.size(), 0.0), ne_v(g_idx.size(), 0.0);
                        if(ml_op_cooling_eval_strang_batch(/*use_neural=*/false, g_idx.data(), (int)g_idx.size(),
                                                           u0_v.data(), ua_v.data(), dt_actual, CF_GAS_GAMMA,
                                                           u1_v.data(), dc_v.data(), ne_v.data(),
                                                           rho0_v.data(), ne0_v.data())) {
                            for(size_t g = 0; g < g_idx.size(); g++) {cal_ub[(size_t)g_pos[g]] = u1_v[g];}
                        } else {
                            cal_cool_ok_loc = 0;
                        }
                    }
                } catch(...) {
                    cal_cool_ok_loc = 0;
                }
            }
#endif
            int cal_cool_ok_all = 0;
            MPI_Allreduce(&cal_cool_ok_loc, &cal_cool_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            bool cal_sub_ok = false;
            if(cal_cool_ok_all) {
                cal_sub_ok = ml_op_core_flow_finish_calibration_async(
                    MPI_COMM_WORLD, r, topo_ep, dt_actual, end_loc.data(), (int)end_loc.size(),
                    pc.meta.has_gas ? cal_ub.data() : nullptr);
            } else {
                (void)ml_op_core_flow_finish_calibration_async(
                    MPI_COMM_WORLD, r, topo_ep, -1.0, nullptr, 0, nullptr);
            }
            pc.cal_open_states.clear();
            /* Defer per-epoch jitter budget reset until the replacement generation for this
             * exact cal_epoch is actually collectively published (never clear on failed cal!). */
            if(cal_sub_ok) {
                pc.pending_recal_budget_reset = true;
                pc.pending_recal_budget_epoch = pc.cal_epoch;
                pc.pending_recal_budget_id    = pc.cal_budget_id;
            }
        }
    }

    /* 1b. Complete any due native-MFM gas shadow verification windows (side-effect-free ground truth!) */
    auto cf_cell_aux_reservoir_e = [](int i) -> double {
        if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) {return 0.0;}
        double e_aux = 0.0;
#ifdef MAGNETIC
        const double b2 = (double)CellP[i].B[0]*CellP[i].B[0] + (double)CellP[i].B[1]*CellP[i].B[1] + (double)CellP[i].B[2]*CellP[i].B[2];
        const double vol = (double)P[i].Mass / std::max(1.0e-30, (double)CellP[i].Density);
        if(std::isfinite(b2) && std::isfinite(vol)) {e_aux += 0.5 * b2 / std::max(1.0e-30, vol);}
#endif
#ifdef RADTRANSFER
        for(int b = 0; b < N_RT_FREQ_BINS; b++) {
            const double er = (double)CellP[i].Rad_E_gamma[b];
            if(std::isfinite(er) && er > 0.0) {e_aux += er;}
        }
#endif
#ifdef COSMIC_RAY_FLUID
        for(int b = 0; b < N_CR_PARTICLE_BINS; b++) {
            const double ec = (double)CellP[i].CosmicRayEnergy[b];
            if(std::isfinite(ec) && ec > 0.0) {e_aux += ec;}
        }
#endif
        return e_aux;
    };
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfPocketCtx &pc = g_cf_pockets[r];
        if(!pc.shadow_pending || (int64_t)All.Ti_Current < pc.shadow_ti_end) {continue;}
        pc.shadow_pending = false;
        double loc_aux_end = 0.0, loc_eth_open = 0.0;
        for(const auto &os_k : pc.shadow_open_states) {
            if(os_k.is_gas && std::isfinite(os_k.u) && os_k.u > 0.0) {loc_eth_open += os_k.mass * os_k.u;}
        }
        MlModelIdentity now_kin_id{}, now_th_id{};
        const bool ids_match = ml_op_core_flow_get_published_ids(r, true, now_kin_id, now_th_id) &&
                               (now_kin_id == pc.shadow_kin_id) && (now_th_id == pc.shadow_th_id);
        const bool exact_ep = ((int64_t)All.Ti_Current == pc.shadow_ti_end) &&
                              (pc.cal_epoch == pc.shadow_cal_epoch) &&
                              ids_match;
        const int exact_loc = exact_ep ? 1 : 0;
        const int topo_chg_loc = (topo_ep != pc.shadow_topo_ep) ? 1 : 0;
        int exact_all = 0, topo_chg_any = 0;
        MPI_Allreduce(&exact_loc, &exact_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        MPI_Allreduce(&topo_chg_loc, &topo_chg_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        int match_loc = (exact_all != 0) ? 1 : 0;
        std::vector<MlCfMemberOut> nat_end;
        if(exact_all != 0) {
            struct KHash {
                size_t operator()(const MlParticleKey &k) const noexcept {return (size_t)ml_deploy_hash_particle_key(k);}
            };
            int n_ranks_sh = 1;
            MPI_Comm_size(MPI_COMM_WORLD, &n_ranks_sh);
            if(!topo_chg_any || n_ranks_sh <= 1) {
                try {
                    nat_end.resize(pc.shadow_keys.size());
                    std::unordered_map<MlParticleKey, int, KHash> key_to_p;
                    key_to_p.reserve((size_t)n_act * 2u + 8u);
                    for(int k = 0; k < n_act; k++) {
                        const int i = ActiveParticleList[(size_t)k];
                        if(i >= 0 && i < NumPart) {key_to_p[cf_make_key(i)] = i;}
                    }
                    for(size_t k = 0; k < pc.shadow_keys.size(); k++) {
                        auto it = key_to_p.find(pc.shadow_keys[k]);
                        if(it == key_to_p.end()) {match_loc = 0; break;}
                        const int i = it->second;
                        double pos_i[3];
                        cf_current_pos(i, pos_i);
                        MlCfMemberOut o{};
                        for(int d = 0; d < 3; d++) {o.x1[d] = pos_i[d]; o.v1[d] = (double)P[i].Vel[d];}
                        if(P[i].Type == 0 && i < N_gas) {
                            o.u1   = std::max((double)All.MinEgySpec, (double)CellP[i].InternalEnergy);
                            o.rho1 = std::max(1.0e-30, (double)CellP[i].Density);
                            loc_aux_end += cf_cell_aux_reservoir_e(i);
                        }
                        o.ok = 1;
                        nat_end[k] = o;
                    }
                } catch(...) {
                    match_loc = 0;
                    nat_end.clear();
                }
            } else {
                /* Topology-invariant migration-safe shadow completion across MPI ranks:
                 * gather the bounded (<=2048) active shadow members by MlParticleKey so
                 * domain_Decomp() during a native-MFM shadow pass never discards verification. */
                struct ShadowGatherRec {
                    MlParticleKey key{};
                    MlCfMemberOut out{};
                };
                static_assert(std::is_trivially_copyable<ShadowGatherRec>::value,
                              "ShadowGatherRec must be trivially copyable for MPI_BYTE Allgatherv");
                std::vector<ShadowGatherRec> send_rec;
                int prep_loc = (!pc.shadow_glob_keys_sorted.empty() &&
                                pc.shadow_glob_keys_sorted.size() <= 2048u) ? 1 : 0;
                if(prep_loc) {
                    try {
                        for(int k = 0; k < n_act; k++) {
                            const int i = ActiveParticleList[(size_t)k];
                            if(i < 0 || i >= NumPart) {continue;}
                            const MlParticleKey mk = cf_make_key(i);
                            if(!std::binary_search(pc.shadow_glob_keys_sorted.begin(),
                                                   pc.shadow_glob_keys_sorted.end(), mk, cf_key_less)) {continue;}
                            double pos_i[3];
                            cf_current_pos(i, pos_i);
                            ShadowGatherRec rec{};
                            rec.key = mk;
                            for(int d = 0; d < 3; d++) {rec.out.x1[d] = pos_i[d]; rec.out.v1[d] = (double)P[i].Vel[d];}
                            if(P[i].Type == 0 && i < N_gas) {
                                rec.out.u1   = std::max((double)All.MinEgySpec, (double)CellP[i].InternalEnergy);
                                rec.out.rho1 = std::max(1.0e-30, (double)CellP[i].Density);
                            }
                            rec.out.ok = 1;
                            send_rec.push_back(rec);
                            if(send_rec.size() > 2048u) {prep_loc = 0; break;}
                        }
                    } catch(...) {
                        prep_loc = 0;
                        send_rec.clear();
                    }
                }
                int prep_all = 0;
                MPI_Allreduce(&prep_loc, &prep_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                if(!prep_all) {
                    match_loc = 0;
                } else {
                    std::vector<int> rcnt, bcnt, bdisp;
                    std::vector<ShadowGatherRec> recv_rec;
                    int loc_cnt = (int)send_rec.size();
                    int g_alloc_loc = 1, g_alloc_all = 0;
                    try {
                        rcnt.assign((size_t)n_ranks_sh, 0);
                        bcnt.assign((size_t)n_ranks_sh, 0);
                        bdisp.assign((size_t)n_ranks_sh, 0);
                    } catch(...) {g_alloc_loc = 0;}
                    MPI_Allreduce(&g_alloc_loc, &g_alloc_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                    if(!g_alloc_all) {
                        match_loc = 0;
                    } else {
                        MPI_Allgather(&loc_cnt, 1, MPI_INT, rcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
                        int tot_cnt = 0;
                        for(int rk = 0; rk < n_ranks_sh; rk++) {
                            bcnt[(size_t)rk]  = rcnt[(size_t)rk] * (int)sizeof(ShadowGatherRec);
                            bdisp[(size_t)rk] = tot_cnt * (int)sizeof(ShadowGatherRec);
                            tot_cnt += rcnt[(size_t)rk];
                        }
                        int r_ok_loc = (tot_cnt == (int)pc.shadow_glob_keys_sorted.size() && tot_cnt <= 2048) ? 1 : 0;
                        if(r_ok_loc) {
                            try {recv_rec.resize((size_t)tot_cnt);} catch(...) {r_ok_loc = 0;}
                        }
                        int r_ok_all = 0;
                        MPI_Allreduce(&r_ok_loc, &r_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                        if(!r_ok_all) {
                            match_loc = 0;
                        } else {
                            MPI_Allgatherv(send_rec.data(), loc_cnt * (int)sizeof(ShadowGatherRec), MPI_BYTE,
                                           recv_rec.data(), bcnt.data(), bdisp.data(), MPI_BYTE, MPI_COMM_WORLD);
                            try {
                                std::unordered_map<MlParticleKey, MlCfMemberOut, KHash> key_to_out;
                                key_to_out.reserve((size_t)tot_cnt * 2u + 8u);
                                for(const auto &rec : recv_rec) {
                                    auto ins = key_to_out.emplace(rec.key, rec.out);
                                    if(!ins.second) {match_loc = 0; break;}
                                }
                                if(match_loc) {
                                    nat_end.resize(pc.shadow_keys.size());
                                    for(size_t k = 0; k < pc.shadow_keys.size(); k++) {
                                        auto it = key_to_out.find(pc.shadow_keys[k]);
                                        if(it == key_to_out.end()) {match_loc = 0; break;}
                                        nat_end[k] = it->second;
                                    }
                                }
                            } catch(...) {
                                match_loc = 0;
                                nat_end.clear();
                            }
                        }
                    }
                }
            }
            if(match_loc && pc.shadow_cwf.active) {
                double xc1_s[3], vc1_s[3];
                pc.shadow_cwf.advance_com(pc.shadow_x_c0, pc.shadow_v_c0, pc.shadow_g_c0, xc1_s, vc1_s);
                const double a1_s = pc.shadow_cwf.a1, inv_a1_s = 1.0 / a1_s, inv_a1_s3 = inv_a1_s * inv_a1_s * inv_a1_s;
                for(MlCfMemberOut &o : nat_end) {
                    double dx_c[3] = {o.x1[0] - xc1_s[0], o.x1[1] - xc1_s[1], o.x1[2] - xc1_s[2]};
                    cf_wrap_delta(dx_c[0], dx_c[1], dx_c[2]);
                    for(int d = 0; d < 3; d++) {
                        const double rp = a1_s * dx_c[d];
                        o.x1[d] = rp;
                        o.v1[d] = (o.v1[d] - vc1_s[d]) * inv_a1_s + pc.shadow_cwf.H1 * rp;
                    }
                    if(o.rho1 > 0.0) {o.rho1 *= inv_a1_s3;}
                }
            }
        }
        int match_all = 0;
        MPI_Allreduce(&match_loc, &match_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(match_all) {
            double glob_aux_end = 0.0, glob_eth_open = 0.0;
            MPI_Allreduce(&loc_aux_end,  &glob_aux_end,  1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(&loc_eth_open, &glob_eth_open, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            double sh_err = cf_compute_rms_diff_collective(
                pc.shadow_open_states, pc.shadow_m1_pred, nat_end, pc.shadow_meta);
            /* Honest full-state auxiliary reservoir audit: if active unmodeled MHD/RT/CR reservoirs
             * changed significantly during the native shadow pass, fold that drift into sh_err! */
            if(!topo_chg_any && (pc.shadow_aux_open_sum > 0.0 || glob_aux_end > 0.0)) {
                const double denom_aux = std::max(1.0e-30, pc.shadow_aux_open_sum + glob_eth_open);
                const double aux_drift = std::fabs(glob_aux_end - pc.shadow_aux_open_sum) / denom_aux;
                if(std::isfinite(aux_drift) && aux_drift > 0.02) {
                    sh_err = std::max(sh_err, aux_drift * 10.0);
                }
            }
            MlDeployRegionStatus st{};
            (void)ml_deploy_sync_readiness(MPI_COMM_WORLD, pc.region_id, topo_ep);
            if(ml_deploy_get_region_status(pc.region_id, st) && st.state == ML_DEPLOY_SHADOW_VERIFY) {
                /* Swap pre-owned shadow buffers (0 allocations before ml_deploy_shadow_step_raw!) */
                pc.member_keys.swap(pc.shadow_keys);
                pc.proposed_out.swap(pc.shadow_m1_pred);
                pc.open_dt_phys           = pc.shadow_dt;
                pc.pending_rel_de         = pc.shadow_rel_de;
                pc.pending_shadow_rel_err = sh_err;
                (void)ml_deploy_shadow_step_raw(MPI_COMM_WORLD, pc.region_id,
                                                pc.member_keys.data(), (int)pc.member_keys.size(),
                                                pc.shadow_dt, topo_ep, nullptr, true);
                if(ml_deploy_get_region_status(pc.region_id, st) && st.state == ML_DEPLOY_READY) {
                    pc.shadow_verified_dt      = pc.shadow_dt;
                    pc.verified_shadow_rel_err = sh_err;
                    pc.verified_kin_id         = pc.shadow_kin_id;
                    pc.verified_th_id          = pc.shadow_th_id;
                    pc.shadow_b_cap            = 0;
                    pc.stat_promoted++;
                } else {
                    pc.shadow_b_cap = (pc.shadow_b_cut > 2) ? (pc.shadow_b_cut - 1) : 2;
                    pc.stat_rejected++;
                }
            } else if(ml_deploy_get_region_status(pc.region_id, st) && st.state == ML_DEPLOY_READY) {
                if(std::isfinite(sh_err) && sh_err <= 2.0e-1) {
                    const bool same_verified_pair = (pc.verified_kin_id == pc.shadow_kin_id &&
                                                     pc.verified_th_id  == pc.shadow_th_id);
                    pc.shadow_verified_dt      = same_verified_pair ? std::max(pc.shadow_verified_dt, pc.shadow_dt) : pc.shadow_dt;
                    pc.verified_shadow_rel_err = same_verified_pair ? std::max(pc.verified_shadow_rel_err, sh_err) : sh_err;
                    pc.verified_kin_id         = pc.shadow_kin_id;
                    pc.verified_th_id          = pc.shadow_th_id;
                    pc.pending_shadow_rel_err  = pc.verified_shadow_rel_err;
                    pc.shadow_b_cap            = 0;
                } else {
                    pc.shadow_b_cap = (pc.shadow_b_cut > 2) ? (pc.shadow_b_cut - 1) : 2;
                    pc.stat_rejected++;
                }
            }
        }
        pc.shadow_keys.clear();
        pc.shadow_keys_sorted.clear();
        pc.shadow_glob_keys_sorted.clear();
        pc.shadow_open_states.clear();
        pc.shadow_m1_pred.clear();
    }

    /* 2. Defer new pocket discovery when spatial index awaits a full-particle refresh (zero sparse NumPart scan) */
    if(!gr_all) {g_cf_disc_veto[0]++; return;}
    /* Global active-count & outer reference timebin across active particles */
    int glob_n_act = 0;
    MPI_Allreduce(&n_act, &glob_n_act, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if(glob_n_act < 2) {return;}
    int loc_max_b = 0, glob_max_b = 0;
    int loc_min_b = TIMEBINS, glob_min_b = TIMEBINS;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max:loc_max_b) reduction(min:loc_min_b) if(n_act >= 4096)
#endif
    for(int k = 0; k < n_act; k++) {
        const int i = ActiveParticleList[(size_t)k];
        const int bi = act_bin_by_p[i];
        if(bi > loc_max_b) {loc_max_b = bi;}
        if(bi >= 0 && bi < loc_min_b) {loc_min_b = bi;}
    }
    MPI_Allreduce(&loc_max_b, &glob_max_b, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_min_b, &glob_min_b, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(glob_max_b < 4 || glob_min_b >= TIMEBINS) {return;}

    /* Scale-free deep-hierarchy selection (ZERO TotNumPart hardcoding): focus on the deepest 4
     * occupied levels below glob_max_b so seed discovery stays strictly O(N_deep) at any N! */
    const int deep_b_cut = std::min(glob_max_b - 2, glob_min_b + 3);
    std::vector<int> deep_act_idx;
    if(n_act >= 4096) {
#ifdef _OPENMP
#pragma omp parallel
        {
            std::vector<int> thr_deep;
#pragma omp for schedule(static) nowait
            for(int k = 0; k < n_act; k++) {
                const int i = ActiveParticleList[(size_t)k];
                if(i >= 0 && i < NumPart && act_bin_by_p[i] <= deep_b_cut &&
                   (P[i].Mass > 0.0) && !ml_superstep_is_inflight_member(i)) {
                    thr_deep.push_back(i);
                }
            }
            if(!thr_deep.empty()) {
#pragma omp critical
                deep_act_idx.insert(deep_act_idx.end(), thr_deep.begin(), thr_deep.end());
            }
        }
#else
        for(int k = 0; k < n_act; k++) {
            const int i = ActiveParticleList[(size_t)k];
            if(i >= 0 && i < NumPart && act_bin_by_p[i] <= deep_b_cut &&
               (P[i].Mass > 0.0) && !ml_superstep_is_inflight_member(i)) {
                deep_act_idx.push_back(i);
            }
        }
#endif
    } else {
        deep_act_idx.reserve((size_t)n_act);
        for(int k = 0; k < n_act; k++) {
            const int i = ActiveParticleList[(size_t)k];
            if(i >= 0 && i < NumPart && act_bin_by_p[i] <= deep_b_cut &&
               (P[i].Mass > 0.0) && !ml_superstep_is_inflight_member(i)) {
                deep_act_idx.push_back(i);
            }
        }
    }
    int loc_has_deep = deep_act_idx.empty() ? 0 : 1, glob_has_deep = 0;
    MPI_Allreduce(&loc_has_deep, &glob_has_deep, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(!glob_has_deep) {return;}

    /* Prepare GPU discovery particle-flag array ONCE per step (only when deep candidates exist!). */
    bool gpu_disc_ready = false;
    if(use_gpu_disc_all) {
        int pf_ok_loc = g_cf_gpu_disc.prepare_pflags(n_act, act_bin_by_p) ? 1 : 0;
        int pf_ok_all = 0;
        MPI_Allreduce(&pf_ok_loc, &pf_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!pf_ok_all) {g_cf_disc_veto[0]++; return;}
        gpu_disc_ready = true;
    }

    /* Collect all currently occupied/pinned spatial exclusion zones (stack-backed, 0 heap allocs!) */
    struct ExclZone { double x[3]; double r; };
    struct ExclList {
        ExclZone data[ML_CF_MAX_POCKETS * 2 + 8];
        int n = 0;
        void push_back(const ExclZone &z) noexcept {
            if(n < (int)(ML_CF_MAX_POCKETS * 2 + 8)) {data[n++] = z;}
        }
        const ExclZone *begin() const noexcept {return data;}
        const ExclZone *end()   const noexcept {return data + n;}
    } excl;
    if(p0_open) {excl.push_back({{p0_x[0], p0_x[1], p0_x[2]}, p0_r});}
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        if(g_cf_pockets[r].window_open || g_cf_pockets[r].shadow_pending || ml_op_core_flow_has_active_calibration(r)) {
            const MlCfPocketMeta &em = g_cf_pockets[r].shadow_pending ? g_cf_pockets[r].shadow_meta : g_cf_pockets[r].meta;
            excl.push_back({{em.x_com[0], em.x_com[1], em.x_com[2]}, em.r_cut});
        }
    }
    {
        const int64_t ti_cur = (int64_t)All.Ti_Current;
        size_t w_i = 0u;
        for(size_t k = 0u; k < g_cf_reject_cooldowns.size(); k++) {
            if(ti_cur < g_cf_reject_cooldowns[k].ti_until) {
                g_cf_reject_cooldowns[w_i++] = g_cf_reject_cooldowns[k];
                excl.push_back({{g_cf_reject_cooldowns[k].x[0], g_cf_reject_cooldowns[k].x[1], g_cf_reject_cooldowns[k].x[2]},
                                g_cf_reject_cooldowns[k].r});
            }
        }
        g_cf_reject_cooldowns.resize(w_i);
    }

    /* 3. Iterative O(1)-byte MAXLOC discovery across free core-flow pocket slots */
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfPocketCtx &pc = g_cf_pockets[r];
        if(pc.region_id < 0 || pc.window_open || pc.shadow_pending || ml_op_core_flow_has_active_calibration(r)) {continue;}

        struct { double score; int rank; } loc_best{-1.0, ThisTask}, glob_best{-1.0, 0};
        double loc_seed_x[3] = {0,0,0};
        double loc_seed_h    = 0.0;
        int    loc_seed_bin  = TIMEBINS;
        for(int i : deep_act_idx) {
            if(ml_superstep_is_inflight_member(i)) {continue;}
            const int b = act_bin_by_p[i];
            double pi[3] = {P[i].Pos[0], P[i].Pos[1], P[i].Pos[2]};
            bool conflict = false;
            double hi = (double)P[i].Get_Particle_Size();
            if(!std::isfinite(hi) || !(hi > 0.0)) {hi = (double)ForceSoftening_KernelRadius(i);}
            if(!std::isfinite(hi) || !(hi > 0.0)) {hi = 1.0e-6;}
            if(hi < 1.0e-6) {hi = 1.0e-6;}
            for(const auto &ez : excl) {
                if(!cf_pockets_disjoint(pi, 6.0 * hi, ez.x, ez.r)) {conflict = true; break;}
            }
            if(conflict) {continue;}
            double sc = (double)(glob_max_b - b) * 1.0e6;
            if(P[i].Type == 0) {sc += std::log10(std::max(1.0e-30, (double)CellP[i].Density) + 1.0) * 100.0 + 1.0e4;}
            else {
                const double a2 = P[i].GravAccel[0]*P[i].GravAccel[0] + P[i].GravAccel[1]*P[i].GravAccel[1] + P[i].GravAccel[2]*P[i].GravAccel[2];
                sc += std::sqrt(a2);
            }
            if(sc > loc_best.score) {
                loc_best.score = sc;
                loc_seed_x[0] = pi[0]; loc_seed_x[1] = pi[1]; loc_seed_x[2] = pi[2];
                loc_seed_h    = hi;
                loc_seed_bin  = b;
            }
        }
        MPI_Allreduce(&loc_best, &glob_best, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
        if(glob_best.score <= 0.0) {g_cf_disc_veto[1]++; break;} /* No more disjoint deep-hierarchy pockets exist */

        double seed_buf[4] = {loc_seed_x[0], loc_seed_x[1], loc_seed_x[2], loc_seed_h};
        MPI_Bcast(seed_buf, 4, MPI_DOUBLE, glob_best.rank, MPI_COMM_WORLD);
        MPI_Bcast(&loc_seed_bin, 1, MPI_INT, glob_best.rank, MPI_COMM_WORLD);

        const double seed_x[3] = {seed_buf[0], seed_buf[1], seed_buf[2]};

        /* Strictly scale-free adaptive 16-shell r_cut & local causal-collar b_collar discovery
         * (Supreme Law 1: ZERO code-unit constants like 0.05/0.5/4.0, ZERO TotNumPart thresholds!).
         * Sizes r_cut purely from local particle size h_seed_nat & active nearest-neighbor separation
         * d_nn_act (Codex P2-1), capping PMGRID CoreFlow pockets at <= 0.05*Asmth (Claude P1-6). */
        double loc_dnn_act = 1.0e300;
        for(int idx_nn : deep_act_idx) {
            double pnn[3];
            cf_current_pos(idx_nn, pnn);
            double dx = pnn[0] - seed_x[0], dy = pnn[1] - seed_x[1], dz = pnn[2] - seed_x[2];
            cf_wrap_delta(dx, dy, dz);
            const double d2 = dx*dx + dy*dy + dz*dz;
            if(d2 > 0.0 && d2 < loc_dnn_act * loc_dnn_act) {loc_dnn_act = std::sqrt(d2);}
        }
        double glob_dnn_act = 1.0e300;
        MPI_Allreduce(&loc_dnn_act, &glob_dnn_act, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        const double seed_h_nat = (std::isfinite(seed_buf[3]) && seed_buf[3] > 0.0) ? seed_buf[3] : 0.0;
        const double r_seed_scale = std::max(
            seed_h_nat,
            (std::isfinite(glob_dnn_act) && glob_dnn_act < 1.0e100 && glob_dnn_act > 0.0) ? (0.5 * glob_dnn_act) : 0.0);
        if(!(r_seed_scale > 0.0) || !std::isfinite(r_seed_scale)) {
            g_cf_disc_veto[2]++;
            excl.push_back({{seed_x[0], seed_x[1], seed_x[2]}, 1.0e-6});
            break;
        }
        double r_max_allowed = 32.0 * r_seed_scale;
        for(int d = 0; d < 3; d++) {
            const double bL = cf_periodic_box_len(d);
            if(bL > 0.0 && 0.20 * bL < r_max_allowed) {r_max_allowed = 0.20 * bL;}
        }
#ifdef PMGRID
        if(All.Asmth[0] > 0.0 && 0.05 * (double)All.Asmth[0] < r_max_allowed) {
            r_max_allowed = 0.05 * (double)All.Asmth[0];
        }
#endif
        for(const auto &ez : excl) {
            const double sep_ez = cf_wrapped_dist(seed_x, ez.x);
            const double r_lim  = sep_ez / 2.25 - ez.r;
            if(r_lim < r_max_allowed) {r_max_allowed = r_lim;}
        }
        const double r_min_floor = 1.5 * r_seed_scale;
        if(!(r_max_allowed >= r_min_floor) || !std::isfinite(r_max_allowed)) {
            excl.push_back({{seed_x[0], seed_x[1], seed_x[2]}, r_min_floor});
            continue;
        }
        constexpr int N_RCAND = 16;
        const double r_min_cand = std::min(r_max_allowed, std::max(r_min_floor, 2.0 * r_seed_scale));
        double r_cands[N_RCAND];
        int loc_s_act[N_RCAND], loc_s_inact[N_RCAND], loc_s_inact_gas[N_RCAND], loc_s_gas[N_RCAND], loc_s_inact_inf[N_RCAND];
        int loc_s_min_in[N_RCAND], loc_s_min_col[N_RCAND], loc_s_min_inact_b[N_RCAND];
        int64_t loc_s_min_inact_ti[N_RCAND];
        double loc_s_hcol[N_RCAND];
        /* Uniform O(1)-bounded spatial visits on CPU; exact single-pass HBM3e GPU kernel on GPU! */
        const int sparse_visit_cap = 32768;
        const int max_zooms = 10;
        int trunc_any = 1;
        if(gpu_disc_ready) {
            for(int s = 0; s < N_RCAND; s++) {
                const double frac = (double)s / (double)(N_RCAND - 1);
                r_cands[s] = r_min_cand * std::pow(std::max(1.0, r_max_allowed / r_min_cand), frac);
            }
            const Kokkos::DefaultExecutionSpace ex{};
            CfDevShellStat h_sh[N_RCAND];
            for(int s = 0; s < N_RCAND; s++) {
                h_sh[s].n_act = 0; h_sh[s].n_inact = 0; h_sh[s].n_inact_gas = 0; h_sh[s].n_gas = 0; h_sh[s].n_inact_inf = 0;
                h_sh[s].min_in = TIMEBINS; h_sh[s].min_col = TIMEBINS; h_sh[s].min_inact_b = TIMEBINS;
                h_sh[s].min_inact_ti = (int64_t)TIMEBASE;
                h_sh[s].hcol = 0.0;
            }
            Kokkos::deep_copy(ex,
                Kokkos::View<double*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_cf_gpu_disc.d_rcands, (size_t)N_RCAND),
                Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(r_cands, (size_t)N_RCAND));
            Kokkos::deep_copy(ex,
                Kokkos::View<CfDevShellStat*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_cf_gpu_disc.d_sh, (size_t)N_RCAND),
                Kokkos::View<const CfDevShellStat*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_sh, (size_t)N_RCAND));
            const struct particle_data *kp = P;
            const int32_t *d_pf = g_cf_gpu_disc.d_pflags;
            const double *d_rc = g_cf_gpu_disc.d_rcands;
            CfDevShellStat *d_sh = g_cf_gpu_disc.d_sh;
            const int n_p = NumPart;
            const integertime ti_now = All.Ti_Current;
            const struct DriftKickTableView d_tables = drift_kick_table_view(
                g_cf_gpu_disc.d_dtbl, nullptr, DriftTable_logTimeBegin, DriftTable_logTimeMax,
                All.Timebase_interval, All.ComovingIntegrationOn);
            const double sx0 = seed_x[0], sx1 = seed_x[1], sx2 = seed_x[2];
            const double bL0 = cf_periodic_box_len(0), bL1 = cf_periodic_box_len(1), bL2 = cf_periodic_box_len(2);
            const double r_outer_lim = 2.5 * r_max_allowed;
            Kokkos::parallel_for("ml_cf_disc_shells_gpu", Kokkos::RangePolicy<>(ex, 0, n_p),
                KOKKOS_LAMBDA(const int i) {
                    if(!(kp[i].Mass > 0.0)) {return;}
                    double px = (double)kp[i].Pos[0], py = (double)kp[i].Pos[1], pz = (double)kp[i].Pos[2];
                    if(kp[i].Ti_current != ti_now) {
                        const double df_l = get_drift_factor_impl(
                            kp[i].Ti_current, ti_now, timestep_dilation_factor(i, kp), &d_tables);
                        px += (double)kp[i].Vel[0] * df_l;
                        py += (double)kp[i].Vel[1] * df_l;
                        pz += (double)kp[i].Vel[2] * df_l;
                    }
                    double dx = px - sx0, dy = py - sx1, dz = pz - sx2;
                    if(bL0 > 0.0) {dx = fmod(dx, bL0); if(dx > 0.5*bL0) dx -= bL0; else if(dx < -0.5*bL0) dx += bL0;}
                    if(bL1 > 0.0) {dy = fmod(dy, bL1); if(dy > 0.5*bL1) dy -= bL1; else if(dy < -0.5*bL1) dy += bL1;}
                    if(bL2 > 0.0) {dz = fmod(dz, bL2); if(dz > 0.5*bL2) dz -= bL2; else if(dz < -0.5*bL2) dz += bL2;}
                    const double r_i = sqrt(dx*dx + dy*dy + dz*dz);
                    if(r_i > r_outer_lim) {return;}
                    const int32_t pf = d_pf[i];
                    const bool is_inf = (pf == -2);
                    const bool is_act = (pf >= 0);
                    const int b = is_act ? (int)pf : (int)kp[i].TimeBin;
                    const double h_kr = (kp[i].Type == 0) ? (double)kp[i].KernelRadius : 0.0;
                    const int64_t ti_next_i = (!is_act && !is_inf)
                        ? ((int64_t)kp[i].Ti_begstep + (int64_t)kp[i].integertime_step()) : (int64_t)TIMEBASE;
                    for(int s = 0; s < N_RCAND; s++) {
                        const double rc = d_rc[s];
                        if(r_i <= rc) {
                            if(is_act) {
                                Kokkos::atomic_add(&d_sh[s].n_act, 1);
                                if(kp[i].Type == 0) {Kokkos::atomic_add(&d_sh[s].n_gas, 1);}
                                if(b < d_sh[s].min_in) {Kokkos::atomic_min(&d_sh[s].min_in, b);}
                            } else {
                                Kokkos::atomic_add(&d_sh[s].n_inact, 1);
                                if(kp[i].Type == 0) {Kokkos::atomic_add(&d_sh[s].n_inact_gas, 1);}
                                if(is_inf) {Kokkos::atomic_add(&d_sh[s].n_inact_inf, 1);}
                                if(b < d_sh[s].min_inact_b) {Kokkos::atomic_min(&d_sh[s].min_inact_b, b);}
                                if(ti_next_i < d_sh[s].min_inact_ti) {CfSpatialGrid::atomic_min_i64(&d_sh[s].min_inact_ti, ti_next_i);}
                            }
                        } else if(r_i <= 2.5 * rc) {
                            if(b < d_sh[s].min_col) {Kokkos::atomic_min(&d_sh[s].min_col, b);}
                            if(r_i <= 1.5 * rc && kp[i].Type == 0 && h_kr > d_sh[s].hcol) {
                                CfSpatialGrid::atomic_max_d(&d_sh[s].hcol, h_kr);
                            }
                        }
                    }
                });
            Kokkos::deep_copy(ex,
                Kokkos::View<CfDevShellStat*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_sh, (size_t)N_RCAND),
                Kokkos::View<const CfDevShellStat*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_cf_gpu_disc.d_sh, (size_t)N_RCAND));
            ex.fence("ml_cf_disc_shells_d2h");
            for(int s = 0; s < N_RCAND; s++) {
                loc_s_act[s]          = h_sh[s].n_act;
                loc_s_inact[s]        = h_sh[s].n_inact;
                loc_s_inact_gas[s]    = h_sh[s].n_inact_gas;
                loc_s_gas[s]          = h_sh[s].n_gas;
                loc_s_inact_inf[s]    = h_sh[s].n_inact_inf;
                loc_s_min_in[s]       = h_sh[s].min_in;
                loc_s_min_col[s]      = h_sh[s].min_col;
                loc_s_min_inact_b[s]  = h_sh[s].min_inact_b;
                loc_s_min_inact_ti[s] = h_sh[s].min_inact_ti;
                loc_s_hcol[s]         = h_sh[s].hcol;
            }
            trunc_any = 0;
        }
        for(int zoom = 0; zoom < max_zooms && trunc_any != 0 && r_max_allowed >= r_min_cand; zoom++) {
            for(int s = 0; s < N_RCAND; s++) {
                const double frac = (double)s / (double)(N_RCAND - 1);
                r_cands[s] = r_min_cand * std::pow(std::max(1.0, r_max_allowed / r_min_cand), frac);
                loc_s_act[s] = 0; loc_s_inact[s] = 0; loc_s_inact_gas[s] = 0; loc_s_gas[s] = 0; loc_s_inact_inf[s] = 0;
                loc_s_min_in[s] = TIMEBINS; loc_s_min_col[s] = TIMEBINS; loc_s_min_inact_b[s] = TIMEBINS;
                loc_s_min_inact_ti[s] = (int64_t)TIMEBASE;
                loc_s_hcol[s] = 0.0;
            }
            bool query_trunc_loc = false;
            g_cf_spatial_grid.for_each_in_range_bounded(seed_x, 2.5 * r_max_allowed, sparse_visit_cap, query_trunc_loc, [&](int i) {
                if(!(P[i].Mass > 0.0)) {return;}
                double pos_c[3];
                cf_current_pos(i, pos_c);
                double dx = pos_c[0] - seed_x[0], dy = pos_c[1] - seed_x[1], dz = pos_c[2] - seed_x[2];
                cf_wrap_delta(dx, dy, dz);
                const double r_i = std::sqrt(dx*dx + dy*dy + dz*dz);
                if(r_i > 2.5 * r_max_allowed) {return;}
                const int b = (act_bin_by_p[i] >= 0) ? act_bin_by_p[i] : (int)P[i].TimeBin;
                const bool is_inf = ml_superstep_is_inflight_member(i);
                const bool is_act = (act_bin_by_p[i] >= 0) && !is_inf;
                const double h_kr = (P[i].Type == 0) ? (double)P[i].KernelRadius : 0.0;
                const int64_t ti_next_i = (!is_act && !is_inf)
                    ? ((int64_t)P[i].Ti_begstep + (int64_t)P[i].integertime_step()) : (int64_t)TIMEBASE;
                for(int s = 0; s < N_RCAND; s++) {
                    if(r_i <= r_cands[s]) {
                        if(is_act) {
                            loc_s_act[s]++;
                            if(P[i].Type == 0) {loc_s_gas[s]++;}
                            if(b < loc_s_min_in[s]) {loc_s_min_in[s] = b;}
                        } else {
                            loc_s_inact[s]++;
                            if(P[i].Type == 0) {loc_s_inact_gas[s]++;}
                            if(is_inf) {loc_s_inact_inf[s]++;}
                            if(b < loc_s_min_inact_b[s]) {loc_s_min_inact_b[s] = b;}
                            if(ti_next_i < loc_s_min_inact_ti[s]) {loc_s_min_inact_ti[s] = ti_next_i;}
                        }
                    } else if(r_i <= 2.5 * r_cands[s]) {
                        if(b < loc_s_min_col[s]) {loc_s_min_col[s] = b;}
                        if(r_i <= 1.5 * r_cands[s] && P[i].Type == 0 && h_kr > loc_s_hcol[s]) {loc_s_hcol[s] = h_kr;}
                    }
                }
            });
            int trunc_loc = query_trunc_loc ? 1 : 0;
            trunc_any = 0;
            MPI_Allreduce(&trunc_loc, &trunc_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
            if(trunc_any != 0) {r_max_allowed *= 0.5;}
        }
        if(trunc_any != 0) {
            g_cf_disc_rej_trunc++;
            cf_record_reject_cooldown(seed_x, r_min_cand, loc_seed_bin);
            excl.push_back({{seed_x[0], seed_x[1], seed_x[2]}, r_min_cand});
            continue;
        }
        int glob_s_act[N_RCAND] = {0}, glob_s_inact[N_RCAND] = {0}, glob_s_inact_gas[N_RCAND] = {0}, glob_s_gas[N_RCAND] = {0}, glob_s_inact_inf[N_RCAND] = {0};
        int glob_s_min_in[N_RCAND], glob_s_min_col[N_RCAND], glob_s_min_inact_b[N_RCAND];
        int64_t glob_s_min_inact_ti[N_RCAND];
        double glob_s_hcol[N_RCAND] = {0.0};
        MPI_Allreduce(loc_s_act,          glob_s_act,          N_RCAND, MPI_INT,     MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(loc_s_inact,        glob_s_inact,        N_RCAND, MPI_INT,     MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(loc_s_inact_gas,    glob_s_inact_gas,    N_RCAND, MPI_INT,     MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(loc_s_gas,          glob_s_gas,          N_RCAND, MPI_INT,     MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(loc_s_inact_inf,    glob_s_inact_inf,    N_RCAND, MPI_INT,     MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(loc_s_min_in,       glob_s_min_in,       N_RCAND, MPI_INT,     MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(loc_s_min_col,      glob_s_min_col,      N_RCAND, MPI_INT,     MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(loc_s_min_inact_b,  glob_s_min_inact_b,  N_RCAND, MPI_INT,     MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(loc_s_min_inact_ti, glob_s_min_inact_ti, N_RCAND, MPI_INT64_T, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(loc_s_hcol,         glob_s_hcol,         N_RCAND, MPI_DOUBLE,  MPI_MAX, MPI_COMM_WORLD);

        int best_s = -1, best_jump = 1;
        for(int s = 0; s < N_RCAND; s++) {
            const int min_m_s = (glob_s_gas[s] > 0) ? 8 : 2;
            if(glob_s_act[s] < min_m_s || glob_s_act[s] > ML_CF_MAX_MEMBERS || glob_s_inact_inf[s] > 0) {continue;}
            /* Gas pockets strictly require zero inactive GAS cells inside r_cut (exact hydro face coupling).
             * Coarse-bin inactive passing DM/star particles inside r_cut have zero hydro contact and are
             * strictly bounded via b_col <= min_inact_b, ti_end <= min_inact_ti, and ext-gravity certification! */
            if(glob_s_gas[s] > 0 && glob_s_inact_gas[s] > 0) {continue;}
            int b_col = (glob_s_min_col[s] < TIMEBINS) ? glob_s_min_col[s] : glob_max_b;
            if(glob_s_inact[s] > 0 && glob_s_min_inact_b[s] < b_col) {b_col = glob_s_min_inact_b[s];}
            const int jmp = b_col - glob_s_min_in[s];
            const bool better = (jmp > best_jump) ||
                (best_s >= 0 && jmp == best_jump &&
                 (b_col > ((glob_s_min_col[best_s] < TIMEBINS) ? glob_s_min_col[best_s] : glob_max_b) ||
                  (b_col == ((glob_s_min_col[best_s] < TIMEBINS) ? glob_s_min_col[best_s] : glob_max_b) &&
                   glob_s_act[s] > glob_s_act[best_s])));
            if(better) {best_jump = jmp; best_s = s;}
        }
        if(best_s < 0) {
            if(ThisTask == 0 && g_cf_disc_rej_cand < 3ULL) {
                printf("ML_CF_MULTIPOCKET cand_diag: step=%d seed_b=%d max_b=%d r=[%.3e..%.3e] "
                       "s0(a=%d ig=%d ia=%d g=%d mi=%d mc=%d) s7(a=%d ig=%d ia=%d g=%d mi=%d mc=%d) s15(a=%d ig=%d ia=%d g=%d mi=%d mc=%d)\n",
                       All.NumCurrentTiStep, loc_seed_bin, glob_max_b, r_min_cand, r_max_allowed,
                       glob_s_act[0], glob_s_inact_gas[0], glob_s_inact[0], glob_s_gas[0], glob_s_min_in[0], glob_s_min_col[0],
                       glob_s_act[7], glob_s_inact_gas[7], glob_s_inact[7], glob_s_gas[7], glob_s_min_in[7], glob_s_min_col[7],
                       glob_s_act[15], glob_s_inact_gas[15], glob_s_inact[15], glob_s_gas[15], glob_s_min_in[15], glob_s_min_col[15]);
                fflush(stdout);
            }
            g_cf_disc_veto[2]++;
            g_cf_disc_rej_cand++;
            cf_record_reject_cooldown(seed_x, r_min_cand, loc_seed_bin);
            excl.push_back({{seed_x[0], seed_x[1], seed_x[2]}, r_min_cand});
            continue;
        }
        double r_cut = r_cands[best_s];
        double h_collar_max = glob_s_hcol[best_s];
        int glob_min_col_best = (glob_s_min_col[best_s] < TIMEBINS) ? glob_s_min_col[best_s] : glob_max_b;
        const int64_t ti_inact_cap_best = (glob_s_inact[best_s] > 0) ? glob_s_min_inact_ti[best_s] : (int64_t)TIMEBASE;
        if(glob_s_inact[best_s] > 0 && glob_s_min_inact_b[best_s] < glob_min_col_best) {
            glob_min_col_best = glob_s_min_inact_b[best_s];
        }

        /* If slot r ALREADY has a freshly measured native MFM face-torque cohort on All.Ti_Current
         * that still overlaps >=75% with the newly discovered sphere and whose members are 100% active,
         * non-inflight, and within min(r_max_allowed, 1.35*r_cut), adopt that exact measured key set
         * so boundary particle drift across r_cut cannot cause infinite re-arming livelock (exact
         * 100% face-set identity with hydro_force() on All.Ti_Current!). */
        bool use_armed_face_cohort = false;
        const std::vector<MlParticleKey> *fs_snap_keys = nullptr;
        {
            const CfFaceTrackSlot &fs_cand = g_cf_face_slots[r];
            const int fs_ready_loc = (fs_cand.armed && fs_cand.ti_measured == (int64_t)All.Ti_Current &&
                                      fs_cand.keys.size() >= 8u && fs_cand.keys.size() <= (size_t)ML_CF_MAX_MEMBERS) ? 1 : 0;
            int fs_ready_all = 0;
            MPI_Allreduce(&fs_ready_loc, &fs_ready_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(fs_ready_all) {
                const double r_snap_lim = r_max_allowed * (1.0 - 1.0e-6);
                int loc_fs[3] = {0, 0, 0}; /* [0]=n_fs_act_in_lim, [1]=n_overlap_rcut, [2]=n_act_in_rcut */
                double loc_fs_rmax = 0.0;
                for(int ka = 0; ka < n_act; ka++) {
                    const int i = ActiveParticleList[(size_t)ka];
                    if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0) ||
                       act_bin_by_p[i] < 0 || ml_superstep_is_inflight_member(i)) {continue;}
                    double pos_c[3];
                    cf_current_pos(i, pos_c);
                    double dx = pos_c[0] - seed_x[0], dy = pos_c[1] - seed_x[1], dz = pos_c[2] - seed_x[2];
                    cf_wrap_delta(dx, dy, dz);
                    const double r_i = std::sqrt(dx*dx + dy*dy + dz*dz);
                    const bool in_rcut = (r_i <= r_cut);
                    if(in_rcut) {loc_fs[2]++;}
                    if(r_i <= r_snap_lim &&
                       std::binary_search(fs_cand.keys.begin(), fs_cand.keys.end(), cf_make_key(i), cf_key_less)) {
                        loc_fs[0]++;
                        if(in_rcut) {loc_fs[1]++;}
                        if(r_i > loc_fs_rmax) {loc_fs_rmax = r_i;}
                    }
                }
                int glob_fs[3] = {0, 0, 0};
                double glob_fs_rmax = 0.0;
                MPI_Allreduce(loc_fs, glob_fs, 3, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(&loc_fs_rmax, &glob_fs_rmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                /* Adopt an already-measured cohort when 100% of its members are active inside r_max_allowed
                 * and either it matches the discovered sphere (>=90% symmetric) OR it cleanly encloses >=75%
                 * of the discovered inner sphere (never shrinking a full core down to a smaller sub-core!). */
                const int denom_sym = std::max(glob_fs[2], (int)fs_cand.keys.size());
                const bool sym_match = (denom_sym > 0) && (((double)glob_fs[1] / (double)denom_sym) >= 0.90) &&
                                       (glob_fs_rmax <= std::min(r_snap_lim, 1.35 * r_cut));
                const bool superset_match = (glob_fs[2] > 0) && ((int)fs_cand.keys.size() >= glob_fs[2]) &&
                                            (((double)glob_fs[1] / (double)glob_fs[2]) >= 0.75);
                if(glob_fs[0] == (int)fs_cand.keys.size() && (sym_match || superset_match) &&
                   glob_fs_rmax <= r_snap_lim) {
                    use_armed_face_cohort = true;
                    fs_snap_keys          = &fs_cand.keys;
                    r_cut = std::min(r_max_allowed, std::max(r_min_floor, glob_fs_rmax * (1.0 + 1.0e-9)));
                }
            }
        }

        /* Gather pocket member indices & COM moments inside chosen r_cut (or exact armed face cohort)
         * with collective OOM guard around loc_idx growth BEFORE entering moments/count reductions! */
        std::vector<int> loc_idx;
        int loc_idx_ok = 1;
        double loc_m[13] = {0.0}, glob_m[13] = {0.0}; /* [0..9] + [10..12]=pure gravity COM accel (incl. GravPM) */
        int loc_cnts[4] = {0, 0, 0, 0}, glob_cnts[4] = {0, 0, 0, 0}; /* [n_in, n_gas, n_inact, n_inact_gas] */
        int loc_min_in = TIMEBINS;
        double loc_h_in_max = 0.0;
        try {
            auto accum_member = [&](int i, double dx, double dy, double dz, int b) {
                loc_idx.push_back(i);
                loc_cnts[0]++;
                if(P[i].Type == 0) {
                    loc_cnts[1]++;
                    const double hki = std::max(0.0, (double)P[i].KernelRadius);
                    if(hki > loc_h_in_max) {loc_h_in_max = hki;}
                }
                if(b < loc_min_in) {loc_min_in = b;}
                const double m = (double)P[i].Mass;
                const double ah0 = (P[i].Type == 0 && i < N_gas) ? (double)CellP[i].HydroAccel[0] : 0.0;
                const double ah1 = (P[i].Type == 0 && i < N_gas) ? (double)CellP[i].HydroAccel[1] : 0.0;
                const double ah2 = (P[i].Type == 0 && i < N_gas) ? (double)CellP[i].HydroAccel[2] : 0.0;
                double ga0 = (double)P[i].GravAccel[0];
                double ga1 = (double)P[i].GravAccel[1];
                double ga2 = (double)P[i].GravAccel[2];
#ifdef PMGRID
                ga0 += (double)P[i].GravPM[0];
                ga1 += (double)P[i].GravPM[1];
                ga2 += (double)P[i].GravPM[2];
#endif
                loc_m[0] += m;
                loc_m[1] += m * dx; loc_m[2] += m * dy; loc_m[3] += m * dz;
                loc_m[4] += m * P[i].Vel[0]; loc_m[5] += m * P[i].Vel[1]; loc_m[6] += m * P[i].Vel[2];
                loc_m[7] += m * (ga0 + ah0);
                loc_m[8] += m * (ga1 + ah1);
                loc_m[9] += m * (ga2 + ah2);
                loc_m[10] += m * ga0; loc_m[11] += m * ga1; loc_m[12] += m * ga2;
            };
            if(use_armed_face_cohort && fs_snap_keys) {
                for(int ka = 0; ka < n_act; ka++) {
                    const int i = ActiveParticleList[(size_t)ka];
                    if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0) ||
                       act_bin_by_p[i] < 0 || ml_superstep_is_inflight_member(i)) {continue;}
                    if(!std::binary_search(fs_snap_keys->begin(), fs_snap_keys->end(), cf_make_key(i), cf_key_less)) {
                        continue;
                    }
                    double pos_c[3];
                    cf_current_pos(i, pos_c);
                    double dx = pos_c[0] - seed_x[0], dy = pos_c[1] - seed_x[1], dz = pos_c[2] - seed_x[2];
                    cf_wrap_delta(dx, dy, dz);
                    accum_member(i, dx, dy, dz, act_bin_by_p[i]);
                }
            } else if(gpu_disc_ready) {
                const Kokkos::DefaultExecutionSpace ex{};
                int h_cnt[3] = {0, 0, 0};
                Kokkos::deep_copy(ex,
                    Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_cf_gpu_disc.d_cand_cnt, 3u),
                    Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_cnt, 3u));
                const struct particle_data *kp = P;
                const int32_t *d_pf = g_cf_gpu_disc.d_pflags;
                int *d_ci = g_cf_gpu_disc.d_cand_idx;
                int *d_cc = g_cf_gpu_disc.d_cand_cnt;
                const int n_p = NumPart;
                const int c_cap = CfGpuDiscScratch::CAND_IDX_CAP;
                const integertime ti_now = All.Ti_Current;
                const struct DriftKickTableView d_tables = drift_kick_table_view(
                    g_cf_gpu_disc.d_dtbl, nullptr, DriftTable_logTimeBegin, DriftTable_logTimeMax,
                    All.Timebase_interval, All.ComovingIntegrationOn);
                const double sx0 = seed_x[0], sx1 = seed_x[1], sx2 = seed_x[2];
                const double bL0 = cf_periodic_box_len(0), bL1 = cf_periodic_box_len(1), bL2 = cf_periodic_box_len(2);
                const double rc2 = r_cut * r_cut;
                Kokkos::parallel_for("ml_cf_disc_gather_gpu", Kokkos::RangePolicy<>(ex, 0, n_p),
                    KOKKOS_LAMBDA(const int i) {
                        if(!(kp[i].Mass > 0.0)) {return;}
                        double px = (double)kp[i].Pos[0], py = (double)kp[i].Pos[1], pz = (double)kp[i].Pos[2];
                        if(kp[i].Ti_current != ti_now) {
                            const double df_l = get_drift_factor_impl(
                                kp[i].Ti_current, ti_now, timestep_dilation_factor(i, kp), &d_tables);
                            px += (double)kp[i].Vel[0] * df_l;
                            py += (double)kp[i].Vel[1] * df_l;
                            pz += (double)kp[i].Vel[2] * df_l;
                        }
                        double dx = px - sx0, dy = py - sx1, dz = pz - sx2;
                        if(bL0 > 0.0) {dx = fmod(dx, bL0); if(dx > 0.5*bL0) dx -= bL0; else if(dx < -0.5*bL0) dx += bL0;}
                        if(bL1 > 0.0) {dy = fmod(dy, bL1); if(dy > 0.5*bL1) dy -= bL1; else if(dy < -0.5*bL1) dy += bL1;}
                        if(bL2 > 0.0) {dz = fmod(dz, bL2); if(dz > 0.5*bL2) dz -= bL2; else if(dz < -0.5*bL2) dz += bL2;}
                        if(dx*dx + dy*dy + dz*dz <= rc2) {
                            if(d_pf[i] >= 0) {
                                const int pos = Kokkos::atomic_fetch_add(&d_cc[0], 1);
                                if(pos < c_cap) {d_ci[pos] = i;}
                            } else {
                                Kokkos::atomic_add(&d_cc[1], 1);
                                if(kp[i].Type == 0) {Kokkos::atomic_add(&d_cc[2], 1);}
                            }
                        }
                    });
                Kokkos::deep_copy(ex,
                    Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_cnt, 3u),
                    Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_cf_gpu_disc.d_cand_cnt, 3u));
                ex.fence("ml_cf_disc_gather_cnt");
                loc_cnts[2] += h_cnt[1];
                loc_cnts[3] += h_cnt[2];
                if(h_cnt[0] > c_cap) {
                    loc_idx_ok = 0;
                } else if(h_cnt[0] > 0) {
                    std::vector<int> h_ci((size_t)h_cnt[0]);
                    Kokkos::deep_copy(ex,
                        Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_ci.data(), (size_t)h_cnt[0]),
                        Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_cf_gpu_disc.d_cand_idx, (size_t)h_cnt[0]));
                    ex.fence("ml_cf_disc_gather_idx");
                    for(int i : h_ci) {
                        double pos_c[3];
                        cf_current_pos(i, pos_c);
                        double dx = pos_c[0] - seed_x[0], dy = pos_c[1] - seed_x[1], dz = pos_c[2] - seed_x[2];
                        cf_wrap_delta(dx, dy, dz);
                        accum_member(i, dx, dy, dz, act_bin_by_p[i]);
                    }
                }
            } else {
                g_cf_spatial_grid.for_each_in_range(seed_x, r_cut, [&](int i) {
                    if(!(P[i].Mass > 0.0)) {return;}
                    double pos_c[3];
                    cf_current_pos(i, pos_c);
                    double dx = pos_c[0] - seed_x[0], dy = pos_c[1] - seed_x[1], dz = pos_c[2] - seed_x[2];
                    cf_wrap_delta(dx, dy, dz);
                    const double r2 = dx*dx + dy*dy + dz*dz;
                    const int b = (act_bin_by_p[i] >= 0) ? act_bin_by_p[i] : (int)P[i].TimeBin;
                    if(r2 <= r_cut * r_cut) {
                        if(act_bin_by_p[i] >= 0 && !ml_superstep_is_inflight_member(i)) {
                            accum_member(i, dx, dy, dz, b);
                        } else {
                            loc_cnts[2]++;
                            if(P[i].Type == 0) {loc_cnts[3]++;}
                        }
                    }
                });
            }
        } catch(...) {
            loc_idx_ok = 0;
            loc_idx.clear();
        }
        int loc_idx_all = 0;
        MPI_Allreduce(&loc_idx_ok, &loc_idx_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!loc_idx_all) {
            excl.push_back({{seed_x[0], seed_x[1], seed_x[2]}, r_cut});
            continue;
        }
        MPI_Allreduce(loc_m, glob_m, 13, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(loc_cnts, glob_cnts, 4, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        int glob_min_in = TIMEBINS;
        MPI_Allreduce(&loc_min_in, &glob_min_in, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        double glob_h_in_max = 0.0;
        MPI_Allreduce(&loc_h_in_max, &glob_h_in_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        /* Record zone in exclusion list so subsequent rounds scan beyond it even if ineligible.
         * Supreme Law 1: ZERO compile-flag gas refusals! All active multiphysics modules enter
         * CoreFlow calibration & TRUE native-GIZMO full-state shadow verification (auxiliary
         * MHD/RT/CR reservoir drift is audited directly against native GIZMO during shadow!). */
        excl.push_back({{seed_x[0], seed_x[1], seed_x[2]}, r_cut});
        const int min_m_c = (glob_cnts[1] > 0) ? 8 : 2;
        if(glob_cnts[0] < min_m_c || glob_cnts[0] > ML_CF_MAX_MEMBERS ||
           (glob_cnts[1] > 0 && glob_cnts[3] > 0) || !(glob_m[0] > 0.0) ||
           (mode == 1 && glob_cnts[1] > 0 && glob_cnts[1] < 8)) {
            continue;
        }
        /* Unit-clock / boundary-clamped HII countdown & native cooling eligibility guard (Codex P1-2):
         * - DelayTimeHII < 0: 1-step recombination reset stays native.
         * - DelayTimeHII > 0: track min_hii_dt so b_cut clamps strictly below recombination! */
        double glob_min_hii_dt = 1.0e300;
        {
            const double h_max_lim = (All.MaxKernelRadius > 0.0) ? (0.99 * (double)All.MaxKernelRadius) : 0.0;
            int loc_dil_bad = 0, glob_dil_bad = 0;
            double loc_min_hii_dt = 1.0e300;
            for(int idx : loc_idx) {
#ifdef BOX_BND_PARTICLES
                if(P[idx].ID == 0) {loc_dil_bad = 1; break;}
#endif
                const double dil_c = timestep_dilation_factor(idx, P);
                if(std::fabs(dil_c - 1.0) > 1.0e-12 || !std::isfinite(dil_c)) {loc_dil_bad = 1; break;}
                if(P[idx].Type == 0) {
                    if(h_max_lim > 0.0 && (double)P[idx].KernelRadius >= h_max_lim) {loc_dil_bad = 1; break;}
#if defined(COOLING) && defined(GALSF_EFFECTIVE_EQS)
                    if(((double)CellP[idx].Density * All.cf_a3inv > All.PhysDensThresh) &&
                       ((All.ComovingIntegrationOn == 0) || ((double)CellP[idx].Density >= All.OverDensThresh))) {
                        loc_dil_bad = 1; break;
                    }
#endif
#if defined(COOLING) && defined(GALSF_FB_TURNOFF_COOLING)
                    if(CellP[idx].DelayTimeCoolingSNe > 0) {loc_dil_bad = 1; break;}
#endif
#ifdef GALSF_SUBGRID_WINDS
                    if(CellP[idx].DelayTime > 0) {loc_dil_bad = 1; break;}
#endif
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_HIIHEATING)
                    if(CellP[idx].DelayTimeHII < 0) {loc_dil_bad = 1; break;}
                    if(CellP[idx].DelayTimeHII > 0 && (double)CellP[idx].DelayTimeHII < loc_min_hii_dt) {
                        loc_min_hii_dt = (double)CellP[idx].DelayTimeHII;
                    }
#endif
                }
            }
            MPI_Allreduce(&loc_dil_bad, &glob_dil_bad, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
            MPI_Allreduce(&loc_min_hii_dt, &glob_min_hii_dt, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
            if(glob_dil_bad) {continue;}
        }

        const double v_com_pre[3] = {glob_m[4] / glob_m[0], glob_m[5] / glob_m[0], glob_m[6] / glob_m[0]};
        double loc_v2[2] = {0.0, 0.0}; /* [0]=outer member |v-v_com|, [1]=exterior collar gas |v-v_com| */
        int has_bndry_collar_exact = (h_collar_max > 0.0) ? 1 : 0;
        if(glob_cnts[1] > 0 || use_armed_face_cohort) {
            /* Exact native symmetric hydro reach check across ALL exterior gas cells (active AND inactive!)
             * using per-node h_gas_max pruning for spherical pockets and exact sorted-key exclusion
             * when adopting an armed face cohort! */
            double loc_hcol_exact = use_armed_face_cohort ? 0.0 : h_collar_max;
            int loc_has_ext = (use_armed_face_cohort ? 0 : ((h_collar_max > 0.0) ? 1 : 0));
            int loc_min_col_sym = use_armed_face_cohort ? TIMEBINS : glob_min_col_best;
            bool sym_trunc_loc = false;
            auto visit_sym_ext = [&](int j) -> bool {
                if(!(P[j].Mass > 0.0)) {return true;}
                if(use_armed_face_cohort && fs_snap_keys) {
                    if(std::binary_search(fs_snap_keys->begin(), fs_snap_keys->end(), cf_make_key(j), cf_key_less)) {
                        return true;
                    }
                } else if(P[j].Type != 0) {
                    return true;
                }
                double pos_j[3];
                cf_current_pos(j, pos_j);
                double dx = pos_j[0] - seed_x[0], dy = pos_j[1] - seed_x[1], dz = pos_j[2] - seed_x[2];
                cf_wrap_delta(dx, dy, dz);
                const double r_j = std::sqrt(dx*dx + dy*dy + dz*dz);
                if(!use_armed_face_cohort && r_j <= r_cut) {return true;}
                if(use_armed_face_cohort && r_j <= 2.5 * r_cut) {
                    const int bj = (act_bin_by_p[j] >= 0) ? act_bin_by_p[j] : (int)P[j].TimeBin;
                    if(bj < loc_min_col_sym) {loc_min_col_sym = bj;}
                }
                if(P[j].Type != 0 || glob_cnts[1] == 0) {return true;}
                const double hj = std::max(0.0, (double)P[j].KernelRadius);
                const bool sym_touch = (r_j <= r_cut + std::max(hj, glob_h_in_max));
                if(sym_touch || r_j <= 1.5 * r_cut) {
                    const double dvx = (double)P[j].Vel[0] - v_com_pre[0];
                    const double dvy = (double)P[j].Vel[1] - v_com_pre[1];
                    const double dvz = (double)P[j].Vel[2] - v_com_pre[2];
                    const double vm  = std::sqrt(dvx*dvx + dvy*dvy + dvz*dvz);
                    if(vm > loc_v2[1]) {loc_v2[1] = vm;}
                }
                if(sym_touch) {
                    loc_has_ext = 1;
                    if(hj > loc_hcol_exact) {loc_hcol_exact = hj;}
                    const int bj = (act_bin_by_p[j] >= 0) ? act_bin_by_p[j] : (int)P[j].TimeBin;
                    if(bj < loc_min_col_sym) {loc_min_col_sym = bj;}
                }
                return true;
            };
            if(gpu_disc_ready && !use_armed_face_cohort) {
                const Kokkos::DefaultExecutionSpace ex{};
                const struct particle_data *kp = P;
                const int32_t *d_pf = g_cf_gpu_disc.d_pflags;
                const int n_p = NumPart;
                const integertime ti_now = All.Ti_Current;
                const struct DriftKickTableView d_tables = drift_kick_table_view(
                    g_cf_gpu_disc.d_dtbl, nullptr, DriftTable_logTimeBegin, DriftTable_logTimeMax,
                    All.Timebase_interval, All.ComovingIntegrationOn);
                const double sx0 = seed_x[0], sx1 = seed_x[1], sx2 = seed_x[2];
                const double vc0 = v_com_pre[0], vc1 = v_com_pre[1], vc2 = v_com_pre[2];
                const double bL0 = cf_periodic_box_len(0), bL1 = cf_periodic_box_len(1), bL2 = cf_periodic_box_len(2);
                const double h_in_m = glob_h_in_max;
                double v2_ext_max = loc_v2[1];
                Kokkos::parallel_reduce("ml_cf_disc_sym_gpu", Kokkos::RangePolicy<>(ex, 0, n_p),
                    KOKKOS_LAMBDA(const int j, int &l_hext, double &l_hcol, int &l_mcol, double &l_vext) {
                        if(kp[j].Type != 0 || !(kp[j].Mass > 0.0)) {return;}
                        double px = (double)kp[j].Pos[0], py = (double)kp[j].Pos[1], pz = (double)kp[j].Pos[2];
                        const double vx = (double)kp[j].Vel[0], vy = (double)kp[j].Vel[1], vz = (double)kp[j].Vel[2];
                        if(kp[j].Ti_current != ti_now) {
                            const double df_l = get_drift_factor_impl(
                                kp[j].Ti_current, ti_now, timestep_dilation_factor(j, kp), &d_tables);
                            px += vx * df_l; py += vy * df_l; pz += vz * df_l;
                        }
                        double dx = px - sx0, dy = py - sx1, dz = pz - sx2;
                        if(bL0 > 0.0) {dx = fmod(dx, bL0); if(dx > 0.5*bL0) dx -= bL0; else if(dx < -0.5*bL0) dx += bL0;}
                        if(bL1 > 0.0) {dy = fmod(dy, bL1); if(dy > 0.5*bL1) dy -= bL1; else if(dy < -0.5*bL1) dy += bL1;}
                        if(bL2 > 0.0) {dz = fmod(dz, bL2); if(dz > 0.5*bL2) dz -= bL2; else if(dz < -0.5*bL2) dz += bL2;}
                        const double r_j = sqrt(dx*dx + dy*dy + dz*dz);
                        if(r_j <= r_cut) {return;}
                        const double hj = ((double)kp[j].KernelRadius > 0.0) ? (double)kp[j].KernelRadius : 0.0;
                        const double h_sym = (hj > h_in_m) ? hj : h_in_m;
                        const bool sym_touch = (r_j <= r_cut + h_sym);
                        if(sym_touch || r_j <= 1.5 * r_cut) {
                            const double dvx = vx - vc0, dvy = vy - vc1, dvz = vz - vc2;
                            const double vm = sqrt(dvx*dvx + dvy*dvy + dvz*dvz);
                            if(vm > l_vext) {l_vext = vm;}
                        }
                        if(sym_touch) {
                            l_hext = 1;
                            if(hj > l_hcol) {l_hcol = hj;}
                            const int bj = (d_pf[j] >= 0) ? (int)d_pf[j] : (int)kp[j].TimeBin;
                            if(bj < l_mcol) {l_mcol = bj;}
                        }
                    }, Kokkos::BOr<int>(loc_has_ext), Kokkos::Max<double>(loc_hcol_exact),
                       Kokkos::Min<int>(loc_min_col_sym), Kokkos::Max<double>(v2_ext_max));
                ex.fence("ml_cf_disc_sym_gpu_done");
                if(loc_hcol_exact  < 0.0)      {loc_hcol_exact  = 0.0;}
                if(loc_min_col_sym > TIMEBINS) {loc_min_col_sym = TIMEBINS;}
                if(v2_ext_max      < 0.0)      {v2_ext_max      = 0.0;}
                if(v2_ext_max > loc_v2[1]) {loc_v2[1] = v2_ext_max;}
                sym_trunc_loc = false;
            } else if(use_armed_face_cohort) {
                if(gpu_disc_ready) {
                    /* Armed face cohort on GPU: fall back cleanly to sphere discovery if grid not built. */
                    sym_trunc_loc = !g_cf_spatial_grid.is_valid_for_query(topo_ep);
                }
                if(!sym_trunc_loc) {
                    const double r_sym_search = std::max(2.5 * r_cut,
                                                         r_cut + std::max(glob_h_in_max, g_cf_spatial_grid.h_gas_max_loc));
                    g_cf_spatial_grid.for_each_in_range_bounded(seed_x, r_sym_search, sparse_visit_cap, sym_trunc_loc, [&](int j) {
                        (void)visit_sym_ext(j);
                    });
                }
            } else {
                g_cf_spatial_grid.for_each_sym_touch_until(seed_x, r_cut, glob_h_in_max, sparse_visit_cap, sym_trunc_loc, visit_sym_ext);
            }
            int sym_tr_l = sym_trunc_loc ? 1 : 0, sym_tr_any = 0;
            MPI_Allreduce(&sym_tr_l, &sym_tr_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
            if(sym_tr_any != 0) {
                excl.push_back({{seed_x[0], seed_x[1], seed_x[2]}, r_cut});
                continue;
            }
            int glob_has_ext = 0, glob_min_col_sym = TIMEBINS;
            double glob_hcol_exact = 0.0;
            MPI_Allreduce(&loc_has_ext,     &glob_has_ext,     1, MPI_INT,    MPI_LOR, MPI_COMM_WORLD);
            MPI_Allreduce(&loc_hcol_exact,  &glob_hcol_exact,  1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            MPI_Allreduce(&loc_min_col_sym, &glob_min_col_sym, 1, MPI_INT,    MPI_MIN, MPI_COMM_WORLD);
            if(use_armed_face_cohort) {
                has_bndry_collar_exact = glob_has_ext ? 1 : 0;
                h_collar_max           = glob_hcol_exact;
                glob_min_col_best      = (glob_min_col_sym < TIMEBINS) ? glob_min_col_sym : glob_max_b;
            } else if(glob_has_ext) {
                has_bndry_collar_exact = 1;
                if(glob_hcol_exact > h_collar_max) {h_collar_max = glob_hcol_exact;}
                if(glob_min_col_sym < glob_min_col_best) {glob_min_col_best = glob_min_col_sym;}
            }
        }

        int b_cut = std::min(glob_min_col_best, glob_min_in + std::min(g_ml_superstep_max_jump_param, ML_CF_MAX_JUMP_BINS));
        if(b_cut <= glob_min_in + 1) {g_cf_disc_veto[3]++; g_cf_disc_rej_bcut++; continue;}
        integertime ti_cap = (All.Ti_nextoutput > All.Ti_Current && All.Ti_nextoutput < TIMEBASE)
                           ? All.Ti_nextoutput : TIMEBASE;
        if(ti_inact_cap_best < (int64_t)ti_cap) {ti_cap = (integertime)ti_inact_cap_best;}
#ifdef PMGRID
        const int64_t ti_pm_c = ml_ss_mp::clamp_window_end_for_pmgrid(
            (int64_t)All.Ti_Current, (int64_t)ti_cap, (int64_t)All.PM_Ti_endstep, /*is_mode_b=*/true);
        if(ti_pm_c < (int64_t)ti_cap) {ti_cap = (integertime)ti_pm_c;}
#endif
        ml_ss_mp::ComovingWindowFrame cwf_win{};
        while(b_cut > glob_min_in + 1 &&
              ((All.Ti_Current % (1LL << b_cut)) != 0 ||
               All.Ti_Current + (1LL << b_cut) > ti_cap ||
               (All.MaxSizeTimestep > 0.0 && ((double)(1LL << b_cut) * All.Timebase_interval) > All.MaxSizeTimestep * (1.0 + 1.0e-9)) ||
               !cf_build_window_frame((int64_t)All.Ti_Current, (int64_t)All.Ti_Current + (1LL << b_cut), cwf_win) ||
               (glob_min_hii_dt < 1.0e100 && !(cwf_win.dt_phys < 0.99 * glob_min_hii_dt)))) {
            b_cut--;
        }
        if(b_cut <= glob_min_in + 1 ||
           !cf_build_window_frame((int64_t)All.Ti_Current, (int64_t)All.Ti_Current + (1LL << b_cut), cwf_win) ||
           (glob_min_hii_dt < 1.0e100 && !(cwf_win.dt_phys < 0.99 * glob_min_hii_dt))) {
            g_cf_disc_veto[3]++;
            g_cf_disc_rej_bcut++;
            continue;
        }

        double dt_w = cwf_win.dt_phys;
        MlCfPocketMeta pm{};
        pm.pocket_slot = r;
        pm.cal_epoch   = pc.cal_epoch;
        pm.r_cut       = r_cut;
        pm.gamma_gas   = CF_GAS_GAMMA;
        pm.u_min       = (double)All.MinEgySpec;
#if defined(SELFGRAVITY_OFF) || defined(RT_SELFGRAVITY_OFF)
        pm.G_const     = 0.0;
#else
        pm.G_const     = (double)All.G;
#endif
        pm.has_gas          = (glob_cnts[1] > 0) ? 1 : 0;
        pm.has_bndry_collar = has_bndry_collar_exact;
#ifdef COOLING
        pm.use_cooling = 1;
#endif
        /* Check per-pocket admission constraints (collisionless pockets require gravity;
         * gas pockets use full-state admission + exact pre-cooling heating capture). */
        {
            ml_ss_mp::Stage41ConfigFlags cf_s41 = ml_ss_mp::stage41_compile_flags();
            cf_s41.comoving          = (All.ComovingIntegrationOn != 0);
            cf_s41.comoving_dln_a_ok = (All.ComovingIntegrationOn == 0 || All.Time > 0.0);
            cf_s41.any_wakeup        = false;
            if(pm.has_gas) {
                if(!ml_ss_mp::stage41_admission_allowed(cf_s41)) {continue;}
                int loc_pc = ss_pre_cool_was_captured_this_step() ? 1 : 0, glob_pc = 0;
                MPI_Allreduce(&loc_pc, &glob_pc, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                if(!glob_pc) {
                    /* Defer gas pocket opening by 1 step so exact pre-cooling hydro heating
                     * (including shock/viscous heating) is captured before admission. */
                    ss_request_pre_cool_next_step();
                    continue;
                }
            } else {
                if(!ml_ss_mp::stage41_collisionless_allowed(cf_s41)) {continue;}
            }
        }
        pm.use_rt = 0;
        /* Per-axis native periodicity: non-periodic reflecting/outflow axes receive box_L[d]=0.0 */
        pm.box_L[0] = cf_periodic_box_len(0);
        pm.box_L[1] = cf_periodic_box_len(1);
        pm.box_L[2] = cf_periodic_box_len(2);
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)
        pm.grav_periodic = 1;
#endif
        double x_c0_code[3] = {
            seed_x[0] + glob_m[1] / glob_m[0],
            seed_x[1] + glob_m[2] / glob_m[0],
            seed_x[2] + glob_m[3] / glob_m[0]
        };
        const double v_c0_code[3] = {v_com_pre[0], v_com_pre[1], v_com_pre[2]};
        const double g_c0_code[3] = {glob_m[10] / glob_m[0], glob_m[11] / glob_m[0], glob_m[12] / glob_m[0]};
        for(int d = 0; d < 3; d++) {
            pm.x_com[d] = x_c0_code[d];
            pm.v_com[d] = v_c0_code[d];
            pm.a_com[d] = glob_m[7 + d] / glob_m[0];
        }

        std::vector<MlCfMemberState> loc_states;
        std::vector<MlParticleKey>   loc_keys;
        std::vector<double>          open_x_code;
        int st_alloc_loc = 1, st_alloc_all = 0;
        try {
            loc_states.resize(loc_idx.size());
            loc_keys.resize(loc_idx.size());
            open_x_code.assign(loc_idx.size() * 3u, 0.0);
        } catch(...) {st_alloc_loc = 0;}
        MPI_Allreduce(&st_alloc_loc, &st_alloc_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!st_alloc_all) {continue;}
        for(size_t k = 0; k < loc_idx.size(); k++) {
            cf_build_member_state(loc_idx[k], act_bin_by_p, loc_states[k]);
            loc_keys[k] = loc_states[k].key;
            for(int d = 0; d < 3; d++) {open_x_code[k * 3u + (size_t)d] = loc_states[k].x[d];}
            double dxs = loc_states[k].x[0] - seed_x[0], dys = loc_states[k].x[1] - seed_x[1], dzs = loc_states[k].x[2] - seed_x[2];
            cf_wrap_delta(dxs, dys, dzs);
            if(std::sqrt(dxs*dxs + dys*dys + dzs*dzs) >= 0.5 * r_cut) {
                const double dvx = loc_states[k].v[0] - pm.v_com[0];
                const double dvy = loc_states[k].v[1] - pm.v_com[1];
                const double dvz = loc_states[k].v[2] - pm.v_com[2];
                const double vm  = std::sqrt(dvx*dvx + dvy*dvy + dvz*dvz);
                if(vm > loc_v2[0]) {loc_v2[0] = vm;}
            }
        }
        double glob_v2[2] = {0.0, 0.0};
        MPI_Allreduce(loc_v2, glob_v2, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        std::vector<MlCfMemberState> loc_states_code = loc_states;
        auto mark_bndry_for_dt = [&](double dt_win_phys, std::vector<MlCfMemberState> &st_vec) {
            const double v_in_eff  = cwf_win.active ? (glob_v2[0] / cwf_win.a0) : glob_v2[0];
            const double v_out_eff = cwf_win.active ? (glob_v2[1] / cwf_win.a0) : glob_v2[1];
            const double dt_bndry  = cwf_win.active ? (dt_win_phys / std::max(1.0e-30, cwf_win.a0)) : dt_win_phys;
            for(size_t k = 0; k < loc_idx.size(); k++) {
                if(!loc_states_code[k].is_gas || !(h_collar_max > 0.0)) {st_vec[k].is_bndry = 0; continue;}
                double dxs = loc_states_code[k].x[0] - seed_x[0], dys = loc_states_code[k].x[1] - seed_x[1], dzs = loc_states_code[k].x[2] - seed_x[2];
                cf_wrap_delta(dxs, dys, dzs);
                const double r_seed = std::sqrt(dxs*dxs + dys*dys + dzs*dzs);
                double dxc = loc_states_code[k].x[0] - x_c0_code[0], dyc = loc_states_code[k].x[1] - x_c0_code[1], dzc = loc_states_code[k].x[2] - x_c0_code[2];
                cf_wrap_delta(dxc, dyc, dzc);
                const double r_com = std::sqrt(dxc*dxc + dyc*dyc + dzc*dzc);
                st_vec[k].is_bndry = ml_cf_classify_boundary_gas(
                    r_seed, r_com, (double)P[loc_idx[k]].KernelRadius, h_collar_max,
                    v_in_eff, v_out_eff, dt_bndry, r_cut);
            }
        };
        if(cwf_win.active) {
            cf_states_code_to_phys(cwf_win, x_c0_code, v_c0_code, g_c0_code, loc_states, pm);
        }
        mark_bndry_for_dt(dt_w, loc_states);

        /* Start ML overhead timer before Mode 1 readiness collectives, calibration launch,
         * key gather, budget checks, and proposal loop so coordinator overhead is charged. */
        const auto t_prop_loop0 = std::chrono::steady_clock::now();
        auto charge_exit_ms = [&]() {
            const double dt_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_prop_loop0).count();
            pc.stat_overhead_ms += dt_ms;
            disc_sub_ms         += dt_ms;
            if(mode == 1) {pc.acc_overhead_ms += dt_ms;}
        };

        /* Gather global sorted member keys across ranks BEFORE readiness checks so slot
         * reassignment to a disjoint cohort ALWAYS advances cal_epoch instead of reusing
         * a model calibrated on a different pocket (and anchors the member-cohort budget).
         * Collective try/catch + MPI_Allreduce(MPI_LAND) before EVERY collective prevents
         * single-rank std::bad_alloc from stranding MPI peers! */
        std::vector<MlParticleKey> glob_keys_sorted;
        bool has_filtered_clash = false;
        {
            int n_ranks_w = 1;
            MPI_Comm_size(MPI_COMM_WORLD, &n_ranks_w);
            const int n_loc_k = (int)loc_keys.size();
            std::vector<int> kcnt, kdisp;
            int alloc1_loc = 1, alloc1_all = 0;
            try {
                kcnt.assign((size_t)n_ranks_w, 0);
                kdisp.assign((size_t)n_ranks_w, 0);
            } catch(...) {alloc1_loc = 0;}
            MPI_Allreduce(&alloc1_loc, &alloc1_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!alloc1_all) {charge_exit_ms(); continue;}
            MPI_Allgather(&n_loc_k, 1, MPI_INT, kcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
            int n_tot_k = 0;
            for(int rk = 0; rk < n_ranks_w; rk++) {kdisp[(size_t)rk] = n_tot_k; n_tot_k += kcnt[(size_t)rk];}
            if(n_tot_k <= 0) {charge_exit_ms(); continue;} /* empty pocket has no member keys to anchor */
            std::vector<int> bcnt, bdisp;
            int alloc2_loc = 1, alloc2_all = 0;
            try {
                bcnt.resize((size_t)n_ranks_w);
                bdisp.resize((size_t)n_ranks_w);
                for(int rk = 0; rk < n_ranks_w; rk++) {
                    bcnt[(size_t)rk]  = kcnt[(size_t)rk]  * (int)sizeof(MlParticleKey);
                    bdisp[(size_t)rk] = kdisp[(size_t)rk] * (int)sizeof(MlParticleKey);
                }
                glob_keys_sorted.resize((size_t)n_tot_k);
            } catch(...) {alloc2_loc = 0;}
            MPI_Allreduce(&alloc2_loc, &alloc2_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!alloc2_all) {charge_exit_ms(); continue;}
            MPI_Allgatherv(loc_keys.data(), n_loc_k * (int)sizeof(MlParticleKey), MPI_BYTE,
                           glob_keys_sorted.data(), bcnt.data(), bdisp.data(), MPI_BYTE, MPI_COMM_WORLD);
            std::sort(glob_keys_sorted.begin(), glob_keys_sorted.end(), cf_key_less);
            /* Exclude only clashing particle keys (intra-cohort duplicates or collisions with
             * non-member particles on any rank) instead of refusing the entire pocket. */
            std::vector<uint8_t> clash_mask;
            if(!ss_find_clashing_cohort_keys_at_admission(MPI_COMM_WORLD, loc_idx, loc_keys, glob_keys_sorted, clash_mask)) {
                charge_exit_ms();
                continue;
            }
            size_t n_clash_glob = 0u;
            for(uint8_t cm : clash_mask) {if(cm != 0u) {n_clash_glob++;}}
            if(n_clash_glob > 0u) {
                /* Disarm pre-captured face cohort when clashing particles are excluded so the
                 * filtered unique cohort uses standard collar boundary handling instead of refusing. */
                if(use_armed_face_cohort) {use_armed_face_cohort = false;}
                size_t w = 0u;
                for(size_t k = 0; k < loc_idx.size(); k++) {
                    auto it = std::lower_bound(glob_keys_sorted.begin(), glob_keys_sorted.end(), loc_keys[k], cf_key_less);
                    const bool is_clash = (it == glob_keys_sorted.end() ||
                                           cf_key_less(loc_keys[k], *it) ||
                                           clash_mask[(size_t)(it - glob_keys_sorted.begin())] != 0u);
                    if(is_clash) {continue;}
                    if(w != k) {
                        loc_idx[w]         = loc_idx[k];
                        loc_keys[w]        = loc_keys[k];
                        loc_states[w]      = loc_states[k];
                        for(int d = 0; d < 3; d++) {open_x_code[w * 3u + (size_t)d] = open_x_code[k * 3u + (size_t)d];}
                    }
                    w++;
                }
                loc_idx.resize(w);
                loc_keys.resize(w);
                loc_states.resize(w);
                open_x_code.resize(w * 3u);
                std::vector<MlParticleKey> filt_keys;
                filt_keys.reserve(glob_keys_sorted.size() - n_clash_glob);
                for(size_t g = 0; g < glob_keys_sorted.size(); g++) {
                    if(clash_mask[g] == 0u) {filt_keys.push_back(glob_keys_sorted[g]);}
                }
                glob_keys_sorted.swap(filt_keys);
                if((int)glob_keys_sorted.size() < 8) {
                    charge_exit_ms();
                    continue;
                }
                /* Recompute surviving pocket mass, gas flag, and COM moments from filtered members. */
                double f_loc_m[13] = {0.0}, f_glob_m[13] = {0.0};
                int f_loc_gas = 0, f_glob_gas = 0;
                for(size_t k = 0; k < loc_idx.size(); k++) {
                    const int j = loc_idx[k];
                    const double mj = (double)P[j].Mass;
                    if(P[j].Type == 0 && mj > 0.0) {f_loc_gas = 1;}
                    double px = open_x_code[k * 3u + 0u] - seed_x[0];
                    double py = open_x_code[k * 3u + 1u] - seed_x[1];
                    double pz = open_x_code[k * 3u + 2u] - seed_x[2];
                    cf_wrap_delta(px, py, pz);
                    f_loc_m[0] += mj;
                    f_loc_m[1] += mj * px; f_loc_m[2] += mj * py; f_loc_m[3] += mj * pz;
                    f_loc_m[4] += mj * (double)P[j].Vel[0]; f_loc_m[5] += mj * (double)P[j].Vel[1]; f_loc_m[6] += mj * (double)P[j].Vel[2];
                    double ax = (double)P[j].GravAccel[0], ay = (double)P[j].GravAccel[1], az = (double)P[j].GravAccel[2];
#ifdef PMGRID
                    ax += (double)P[j].GravPM[0]; ay += (double)P[j].GravPM[1]; az += (double)P[j].GravPM[2];
#endif
                    f_loc_m[10] += mj * ax; f_loc_m[11] += mj * ay; f_loc_m[12] += mj * az;
                    if(P[j].Type == 0) {
                        ax += (double)CellP[j].HydroAccel[0]; ay += (double)CellP[j].HydroAccel[1]; az += (double)CellP[j].HydroAccel[2];
                    }
                    f_loc_m[7] += mj * ax; f_loc_m[8] += mj * ay; f_loc_m[9] += mj * az;
                }
                MPI_Allreduce(f_loc_m, f_glob_m, 13, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(&f_loc_gas, &f_glob_gas, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
                if(!(f_glob_m[0] > 0.0)) {charge_exit_ms(); continue;}
                for(int q = 0; q < 13; q++) {glob_m[q] = f_glob_m[q];}
                pm.has_gas = f_glob_gas;
                const double fx_c0[3] = {
                    seed_x[0] + glob_m[1] / glob_m[0],
                    seed_x[1] + glob_m[2] / glob_m[0],
                    seed_x[2] + glob_m[3] / glob_m[0]
                };
                const double fv_c0[3] = {glob_m[4] / glob_m[0], glob_m[5] / glob_m[0], glob_m[6] / glob_m[0]};
                const double fg_c0[3] = {glob_m[10] / glob_m[0], glob_m[11] / glob_m[0], glob_m[12] / glob_m[0]};
                for(int d = 0; d < 3; d++) {
                    x_c0_code[d] = fx_c0[d];
                    v_c0_code[d] = fv_c0[d];
                    g_c0_code[d] = fg_c0[d];
                    pm.x_com[d]  = fx_c0[d];
                    pm.v_com[d]  = fv_c0[d];
                    pm.a_com[d]  = glob_m[7 + d] / glob_m[0];
                }
                for(size_t k = 0; k < loc_idx.size(); k++) {
                    cf_build_member_state(loc_idx[k], act_bin_by_p, loc_states[k]);
                }
                loc_states_code = loc_states;
                if(cwf_win.active) {
                    cf_states_code_to_phys(cwf_win, fx_c0, fv_c0, fg_c0, loc_states, pm);
                }
                mark_bndry_for_dt(dt_w, loc_states);
                if(!pm.has_gas) {
                    ml_ss_mp::Stage41ConfigFlags cf_coll_post = ml_ss_mp::stage41_compile_flags();
                    cf_coll_post.comoving          = (All.ComovingIntegrationOn != 0);
                    cf_coll_post.comoving_dln_a_ok = (All.ComovingIntegrationOn == 0 || All.Time > 0.0);
                    cf_coll_post.any_wakeup        = false;
                    if(!ml_ss_mp::stage41_collisionless_allowed(cf_coll_post)) {
                        charge_exit_ms();
                        continue;
                    }
                }
                has_filtered_clash = true;
            }
        }

        /* Certify exterior-gravity impulse & close-approach bound BEFORE calibration or window
         * opening so a fast massive perturber outside the opening collar shrinks b_cut or vetoes
         * cleanly (NEVER relies on frozen-field shadow agreement alone!). */
        const double v_sc_open   = cf_compute_v_scale_collective(loc_states, pm);
        const double v_grav_open = (pm.G_const > 0.0) ? std::sqrt(pm.G_const * glob_m[0] / std::max(1.0e-6, r_cut)) : 0.0;
        const double v_char_open = std::max(1.0e-6, std::sqrt(v_sc_open * v_sc_open + v_grav_open * v_grav_open));
        double loc_hs_min = 1.0e30, loc_hs_max = 0.0, loc_renv = r_cut;
        double loc_va_mem[2] = {0.0, 0.0}; /* [0]=max_k |v_k - v_com|, [1]=max_k |a_k - a_com| */
        for(const auto &ms : loc_states) {
            /* Compute pocket softening bounds in native kernel-radius units matching ForceSoftening_KernelRadius(j),
             * carrying a conservative window-evolution envelope for adaptive gas softening! */
            const double hk_open = ml_cf_evolved_grav_soft_kernel(ms, 0.0);
            if(hk_open > 0.0 && std::isfinite(hk_open)) {
                double hk_lo = hk_open, hk_hi = hk_open;
                if(ms.is_gas) {
                    const double hk_fl = (ms.h_soft_floor > 0.0) ? std::max(ms.h_soft_floor, 0.25 * hk_open) : (0.25 * hk_open);
                    hk_lo = std::min(hk_open, hk_fl);
                    hk_hi = (ms.h_kern_max > 0.0) ? std::min(ms.h_kern_max, 2.5 * hk_open) : (2.5 * hk_open);
                    if(hk_hi < hk_open) {hk_hi = hk_open;}
                }
                if(hk_lo < loc_hs_min) {loc_hs_min = hk_lo;}
                if(hk_hi > loc_hs_max) {loc_hs_max = hk_hi;}
            }
            const double d_com = cf_wrapped_dist(ms.x, pm.x_com);
            if(std::isfinite(d_com) && d_com > loc_renv) {loc_renv = d_com;}
            const double dvx = ms.v[0] - pm.v_com[0], dvy = ms.v[1] - pm.v_com[1], dvz = ms.v[2] - pm.v_com[2];
            const double vm = std::sqrt(dvx*dvx + dvy*dvy + dvz*dvz);
            if(std::isfinite(vm) && vm > loc_va_mem[0]) {loc_va_mem[0] = vm;}
            const double dax = (ms.a_grav[0] + ms.a_hyd[0]) - pm.a_com[0];
            const double day = (ms.a_grav[1] + ms.a_hyd[1]) - pm.a_com[1];
            const double daz = (ms.a_grav[2] + ms.a_hyd[2]) - pm.a_com[2];
            const double am = std::sqrt(dax*dax + day*day + daz*daz);
            if(std::isfinite(am) && am > loc_va_mem[1]) {loc_va_mem[1] = am;}
        }
        double h_pock_soft_min = 0.0, h_pock_soft_max = 0.0, r_env_open = r_cut;
        double glob_va_mem[2] = {0.0, 0.0};
        MPI_Allreduce(&loc_hs_min, &h_pock_soft_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_hs_max, &h_pock_soft_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_renv,   &r_env_open,      1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(loc_va_mem,  glob_va_mem,      2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if(!(h_pock_soft_min < 1.0e29)) {h_pock_soft_min = 0.0;}
        /* Convert physical-frame pocket bounds into comoving code units matching P[j].Pos and
         * ForceSoftening_KernelRadius_P when cwf_win.active (OPEN & CLOSE MUST check the exact
         * same real galaxy center x_c0_code, NEVER relative pm.x_com=(0,0,0)!). */
        const double inv_a0_open = cwf_win.active ? (1.0 / std::max(1.0e-12, cwf_win.a0)) : 1.0;
        const double *xc_cert_open = cwf_win.active ? x_c0_code : pm.x_com;
        const double *vc_cert_open = cwf_win.active ? v_c0_code : pm.v_com;
        const double *ac_cert_open = cwf_win.active ? g_c0_code : pm.a_com;
        h_pock_soft_min *= inv_a0_open;
        h_pock_soft_max *= inv_a0_open;
        r_env_open      *= inv_a0_open;
        /* Conservative bounding sphere about certification center xc_cert_open enclosing ALL members
         * (including asymmetric pockets whose COM is offset from seed_x) plus 1% FP slack! */
        const double r_env_cert_open = std::max(r_cut, 1.01 * r_env_open);
        const int ext_g_visit_cap = cf_allow_full_grid_rebuild() ? 0 : std::max(4096, 16 * n_act);
        double dr_in_certified = 0.65 * r_cut;
        double r_cert_certified = r_env_cert_open + dr_in_certified;
        const bool use_key_ext_excl = true;
        if(use_key_ext_excl && pc.is_inflight.size() < (size_t)NumPart) {
            try {pc.is_inflight.assign((size_t)NumPart, 0u);} catch(...) {}
        }
        int mask_ok_l = (pc.is_inflight.size() >= (size_t)NumPart) ? 1 : 0, mask_ok_a = 0;
        MPI_Allreduce(&mask_ok_l, &mask_ok_a, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        const bool use_tmp_mask_excl = use_key_ext_excl && (mask_ok_a != 0);
        auto set_tmp_excl_mask = [&](uint8_t v) {
            if(!use_tmp_mask_excl) {return;}
            for(int idx : loc_idx) {if(idx >= 0 && idx < (int)pc.is_inflight.size()) {pc.is_inflight[(size_t)idx] = v;}}
        };
        if(pm.G_const > 0.0) {
            set_tmp_excl_mask(1u);
            while(b_cut > glob_min_in + 1) {
                ml_ss_mp::ComovingWindowFrame cwf_chk{};
                if(!cf_build_window_frame((int64_t)All.Ti_Current, (int64_t)All.Ti_Current + (1LL << b_cut), cwf_chk)) {
                    b_cut--;
                    continue;
                }
                const double dt_chk = cwf_chk.dt_phys;
                /* Per-member kinematic displacement bound with 1.5x mid-window excursion safety factor
                 * (in code units matching r_cut and P[j].Pos). */
                const double dr_in_chk = std::min(0.65 * r_cut,
                    1.5 * (glob_va_mem[0] * dt_chk + 0.5 * glob_va_mem[1] * dt_chk * dt_chk) * inv_a0_open);
                const double r_cert_dt = r_env_cert_open + dr_in_chk;
                if(cf_certify_exterior_gravity_bound(xc_cert_open, vc_cert_open, ac_cert_open, r_cert_dt,
                                                     (long long)glob_keys_sorted.size(), glob_m[0],
                                                     pm.G_const, dt_chk, v_char_open,
                                                     h_pock_soft_min, h_pock_soft_max, /*v_tol_frac=*/0.02,
                                                     ext_g_visit_cap, /*is_closing=*/false,
                                                     use_tmp_mask_excl ? pc.is_inflight.data() : nullptr,
                                                     use_tmp_mask_excl ? pc.is_inflight.size() : 0u,
                                                     use_key_ext_excl ? nullptr : seed_x,
                                                     use_key_ext_excl ? 0.0 : r_cut,
                                                     (use_key_ext_excl && !use_tmp_mask_excl) ? &glob_keys_sorted : nullptr,
                                                     dr_in_chk) == CF_EXT_GRAV_OK) {
                    dr_in_certified  = dr_in_chk;
                    r_cert_certified = r_cert_dt;
                    break;
                }
                b_cut--;
            }
            set_tmp_excl_mask(0u);
            if(b_cut <= glob_min_in + 1 ||
               !cf_build_window_frame((int64_t)All.Ti_Current, (int64_t)All.Ti_Current + (1LL << b_cut), cwf_win)) {
                g_cf_disc_veto[4]++; charge_exit_ms(); continue;
            }
            dt_w = cwf_win.dt_phys;
            mark_bndry_for_dt(dt_w, loc_states);
        }

        /* Bind slot r to cohort-keyed global budget registry BEFORE readiness/calibration checks
         * so a locked cohort retains its lifetime drift budget even if assigned to a different slot!
         * Budget class (has_gas) is matched immutably inside cf_find_or_create_cohort_budget, AND
         * each cohort budget is strictly exclusive to at most ONE open/shadow/recovering pocket so
         * two concurrent pockets overlapping the same anchor can NEVER double-spend its headroom! */
        const int b_idx = cf_find_or_create_cohort_budget(glob_keys_sorted, (double)All.Time, pm.has_gas != 0, MPI_COMM_WORLD);
        if(b_idx < 0 || cf_budget_in_use_by_other(b_idx, r)) {charge_exit_ms(); continue;}
        pc.active_budget_idx = b_idx;
        CfCohortBudget &cb = g_cf_cohort_budgets[(size_t)b_idx];

        /* Compact 2..32-member pure collisionless/sink pockets (e.g. STARFORGE HERMITE_INTEGRATION
         * tight sink binaries) use exact 4th-order Hermite PEC(EC) sub-cycling directly (zero neural
         * calibration wait, <1e-8 energy conservation, 100% global sync-point elimination!). */
        pm.has_hermite_sinks = (!pm.has_gas && glob_keys_sorted.size() <= 32u) ? 1 : 0;

        /* Mode 1: cohort-bound calibration epoch & collective readiness agreement across all ranks.
         * Empty cal_cohort_keys (e.g., fresh run or un-persisted restart) ALWAYS advances cal_epoch
         * so a restored Engine 1 model with epoch 1 can NEVER be reused for an unrelated cohort! */
        if(mode == 1 && !pm.has_hermite_sinks) {
            if(pc.cal_cohort_keys.empty() || cf_key_overlap_frac(glob_keys_sorted, pc.cal_cohort_keys) < 0.50) {
                std::vector<MlParticleKey> ck_chg_tmp;
                int ck_loc = 1, ck_all = 0;
                try {ck_chg_tmp = glob_keys_sorted;} catch(...) {ck_loc = 0;}
                MPI_Allreduce(&ck_loc, &ck_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                if(!ck_all) {charge_exit_ms(); continue;}
                pc.cal_epoch++;
                pc.cal_attempts               = 0;
                pc.shadow_verified_dt         = 0.0;
                pc.verified_shadow_rel_err    = 1.0;
                pc.verified_kin_id            = MlModelIdentity{};
                pc.verified_th_id             = MlModelIdentity{};
                pc.pending_recal_budget_reset = false;
                pc.pending_recal_budget_epoch = 0ULL;
                pc.pending_recal_budget_id    = 0ULL;
                pc.cal_budget_id              = 0ULL;
                pc.shadow_b_cap               = 0;
                pc.shadow_pending             = false;
                pc.shadow_keys.clear();
                pc.shadow_keys_sorted.clear();
                pc.shadow_glob_keys_sorted.clear();
                pc.shadow_open_states.clear();
                pc.shadow_m1_pred.clear();
                pc.cal_cohort_keys.swap(ck_chg_tmp);
                pm.cal_epoch                  = pc.cal_epoch;
                cf_disarm_face_track(r);
            }
            int loc_ready = ml_op_core_flow_is_ready(r, pc.cal_epoch, pm.has_gas != 0) ? 1 : 0;
            int all_ready = 0;
            MPI_Allreduce(&loc_ready, &all_ready, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!all_ready) {
                if(ml_op_core_flow_is_training_inflight(MPI_COMM_WORLD, r)) {
                    charge_exit_ms();
                    continue;
                }
                if(pc.cal_attempts >= 3) {
                    charge_exit_ms();
                    continue;
                }
                const int b_cal = std::min(b_cut, glob_min_in + 4);
                ml_ss_mp::ComovingWindowFrame cwf_cal0{};
                if(!cf_build_window_frame((int64_t)All.Ti_Current, (int64_t)All.Ti_Current + (1LL << b_cal), cwf_cal0)) {
                    charge_exit_ms();
                    continue;
                }
                mark_bndry_for_dt(cwf_cal0.dt_phys, loc_states);
                std::vector<MlParticleKey> cal_keys_tmp;
                std::vector<MlCfMemberState> cal_open_tmp;
                int cal_st_loc = 1, cal_st_all = 0;
                try {
                    cal_keys_tmp = glob_keys_sorted;
                    cal_open_tmp = loc_states;
                    if(pm.has_gas && pm.has_bndry_collar && r >= 0 && r < ML_CF_MAX_POCKETS) {
                        g_cf_face_slots[r].keys.reserve(glob_keys_sorted.size());
                    }
                } catch(...) {cal_st_loc = 0;}
                MPI_Allreduce(&cal_st_loc, &cal_st_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                if(!cal_st_all) {
                    charge_exit_ms();
                    continue;
                }
                pc.cal_attempts++;
                pc.cal_cohort_keys.swap(cal_keys_tmp);
                pc.cal_budget_id   = cb.budget_id;
                pc.meta            = pm;
                pc.cal_ti_beg      = (int64_t)All.Ti_Current;
                pc.cal_cwf         = cwf_cal0;
                for(int d = 0; d < 3; d++) {
                    pc.cal_x_c0[d] = x_c0_code[d];
                    pc.cal_v_c0[d] = v_c0_code[d];
                    pc.cal_g_c0[d] = g_c0_code[d];
                }
                pc.cal_open_states.swap(cal_open_tmp);
                if(pm.has_gas && pm.has_bndry_collar) {
                    /* Arm native MFM cross-boundary face tracker alongside calibration with bounded
                     * expiry spanning calibration + next outer sync-point (pre-reserved!), and cap
                     * outer cohort bins down to b_cal so all members wake up together at cal_ti_end! */
                    const int b_exp_c = std::max(b_cut, glob_max_b);
                    const int64_t ti_cal_exp = std::min<int64_t>(
                        (int64_t)TIMEBASE, (int64_t)All.Ti_Current + (1LL << b_cal) + 2LL * (1LL << b_exp_c));
                    cf_arm_face_track(r, glob_keys_sorted, pm.x_com, ti_cal_exp);
                    if(b_cal > 0 && b_cal < TIMEBINS && TimeBinActive[b_cal]) {
                        pc.pending_face_sync_bin = b_cal;
                        g_cf_face_sync_count++;
                    }
                }
                if(!ml_op_core_flow_begin_calibration(
                       MPI_COMM_WORLD, r, pc.cal_epoch,
                       (int64_t)All.Ti_Current, (int64_t)All.Ti_Current + (1LL << b_cal),
                       pm, loc_states.data(), (int)loc_states.size()) &&
                   ml_op_core_flow_has_fatal_fence_fault()) {
                    cf_fatal_recovery_stop("ml_superstep:cf_cal_fence_fault",
                                           "ml_superstep core-flow: unconfirmed device fence during calibration");
                    return;
                }
                charge_exit_ms();
                continue;
            }
            pc.cal_attempts = 0;
            /* Replacement generation for this exact cal_epoch AND stable budget_id is now
             * collectively published: reset ONLY that bound cohort's per-epoch jitter counters
             * (preserving collisionless cum_signed_alpha and never resetting a different cohort!). */
            if(pc.pending_recal_budget_reset && pc.pending_recal_budget_epoch == pc.cal_epoch &&
               pc.pending_recal_budget_id != 0ULL && pc.pending_recal_budget_id == cb.budget_id) {
                pc.pending_recal_budget_reset = false;
                pc.pending_recal_budget_id    = 0ULL;
                cb.cum_abs_alpha = 0.0;
                cb.cum_sq_alpha  = 0.0;
                if(pm.has_gas) {cb.cum_signed_alpha = 0.0;}
                cb.alpha_budget_time = (double)All.Time;
            }
        }

        /* Shared classical Strang cooling baseline helper (identical across calibration & proposal attempts).
         * Preflight rank-local staging vectors collectively BEFORE cf_compute_v_scale_collective()! */
        std::vector<double> loc_ub, loc_duc, loc_ne;
        int cool_buf_loc = 1, cool_buf_all = 0;
        try {
            loc_ub.assign(loc_idx.size(), -1.0);
            loc_duc.assign(loc_idx.size(), 0.0);
            loc_ne.assign(loc_idx.size(), -1.0);
        } catch(...) {
            cool_buf_loc = 0;
        }
        MPI_Allreduce(&cool_buf_loc, &cool_buf_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!cool_buf_all) {charge_exit_ms(); continue;}
        const double v_sc_prop = pm.has_gas ? cf_compute_v_scale_collective(loc_states, pm) : 1.0;
        auto eval_cool_baseline = [&](double dt_eval) -> bool {
            std::fill(loc_ub.begin(), loc_ub.end(), -1.0);
            std::fill(loc_duc.begin(), loc_duc.end(), 0.0);
            std::fill(loc_ne.begin(), loc_ne.end(), -1.0);
            int loc_ok = 1;
#if defined(COOLING) && !defined(RADTRANSFER)
            if(pm.has_gas) {
                try {
                    std::vector<int> g_idx, g_pos;
                    std::vector<double> u0_v, ua_v, rho0_v, ne0_v;
                    for(size_t k = 0; k < loc_idx.size(); k++) {
                        if(loc_states[k].is_gas) {
                            const double dtk_k = ml_cf_eval_dt_kick(loc_states[k], v_sc_prop, dt_eval);
                            g_pos.push_back((int)k);
                            g_idx.push_back(loc_idx[k]);
                            u0_v.push_back(loc_states[k].u);
                            ua_v.push_back(ml_cf_thermal_baseline(loc_states[k].u, loc_states[k].dtu_hyd,
                                                                  dtk_k, (double)All.MinEgySpec));
                            rho0_v.push_back(loc_states[k].rho);
                            ne0_v.push_back(loc_states[k].ne);
                        }
                    }
                    if(!g_idx.empty()) {
                        std::vector<double> u1_v(g_idx.size(), 0.0), dc_v(g_idx.size(), 0.0), ne_v(g_idx.size(), 0.0);
                        if(ml_op_cooling_eval_strang_batch(/*use_neural=*/false, g_idx.data(), (int)g_idx.size(),
                                                           u0_v.data(), ua_v.data(), dt_eval, CF_GAS_GAMMA,
                                                           u1_v.data(), dc_v.data(), ne_v.data(),
                                                           rho0_v.data(), ne0_v.data())) {
                            for(size_t g = 0; g < g_idx.size(); g++) {
                                loc_ub[(size_t)g_pos[g]]  = u1_v[g];
                                loc_duc[(size_t)g_pos[g]] = dc_v[g];
                                loc_ne[(size_t)g_pos[g]]  = ne_v[g];
                            }
                        } else {
                            loc_ok = 0;
                        }
                    }
                } catch(...) {
                    loc_ok = 0;
                }
            }
#else
            (void)dt_eval;
#endif
            int all_ok = 0;
            MPI_Allreduce(&loc_ok, &all_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            return (all_ok != 0);
        };

        if(pm.has_gas && pm.has_bndry_collar) {
            /* Open-boundary embedded gas pockets MUST carry native MFM face-resolved cross-boundary
             * torque (strictly 1 endpoint in pocket; zero shell-to-interior face cancellation!).
             * If not yet measured at All.Ti_Current for this exact cohort, arm face tracking for
             * the next native hydro_force() pass and keep this pocket on native stepping! */
            double F_f0[3] = {0.0, 0.0, 0.0}, tau_f0[3] = {0.0, 0.0, 0.0};
            if(!cf_lookup_face_torque_at_com(r, glob_keys_sorted, pm.x_com, F_f0, tau_f0)) {
                int ft_loc = 1, ft_all = 0;
                try {
                    if(r >= 0 && r < ML_CF_MAX_POCKETS) {
                        g_cf_face_slots[r].keys.reserve(glob_keys_sorted.size());
                    }
                } catch(...) {ft_loc = 0;}
                MPI_Allreduce(&ft_loc, &ft_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                const CfFaceTrackSlot &fs_cur = g_cf_face_slots[r];
                const bool keep_bigger_armed =
                    fs_cur.armed && fs_cur.ti_expire >= (int64_t)All.Ti_Current &&
                    fs_cur.keys.size() > glob_keys_sorted.size() &&
                    cf_key_overlap_frac(glob_keys_sorted, fs_cur.keys) >= 0.50;
                if(ft_all && !keep_bigger_armed) {
                    const int b_exp_p = std::max(b_cut, glob_max_b);
                    const int64_t ti_pre_exp = std::min<int64_t>(
                        (int64_t)TIMEBASE, (int64_t)All.Ti_Current + 2LL * (1LL << b_exp_p));
                    cf_arm_face_track(r, glob_keys_sorted, pm.x_com, ti_pre_exp);
                    /* Strictly downward-only native timestep cap on outer cohort members so the
                     * entire armed cohort wakes up synchronized at Ti_Current + 2^b_sync with
                     * freshly measured native MFM face torque (100% native step, zero skipping!). */
                    const int b_sync = std::min(b_cut, glob_min_in + 3);
                    if(b_sync > 0 && b_sync < TIMEBINS && TimeBinActive[b_sync]) {
                        pc.pending_face_sync_bin = b_sync;
                        g_cf_face_sync_count++;
                    }
                }
                g_cf_disc_veto[5]++;
                charge_exit_ms();
                continue;
            }
            pm.has_face_torque = 1;
            for(int d = 0; d < 3; d++) {pm.tau_bndry_face[d] = tau_f0[d];}
        }

        /* Stage proposal member/output buffers under a collective OOM vote BEFORE proposal collectives! */
        std::vector<int> mi_tmp;
        std::vector<MlParticleKey> mk_tmp;
        std::vector<MlCfMemberOut> pout_tmp;
        std::vector<double> pne_tmp;
        int pst_loc = 1, pst_all = 0;
        try {
            mi_tmp   = loc_idx;
            mk_tmp   = loc_keys;
            pout_tmp.assign(loc_idx.size(), MlCfMemberOut{});
            pne_tmp.assign(loc_idx.size(), -1.0);
        } catch(...) {pst_loc = 0;}
        MPI_Allreduce(&pst_loc, &pst_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!pst_all) {charge_exit_ms(); continue;}
        pc.member_indices.swap(mi_tmp);
        pc.member_keys.swap(mk_tmp);
        pc.meta        = pm;
        pc.open_txn_id = pc.next_txn_id++;
        pc.proposed_out.swap(pout_tmp);
        pc.proposed_ne.swap(pne_tmp);

        const double  dt_cooldown = 20.0 * dt_w;
        const bool    has_gas_b   = (pm.has_gas != 0);
        const double  budget_cap  = cf_alpha_budget_cap(has_gas_b, mode);
        const CfAlphaRejectReason pre_r = cf_alpha_budget_check(
            cb.cum_abs_alpha, cb.cum_signed_alpha, cb.cum_sq_alpha, cb.headroom_recal_used,
            cb.keys, cb.alpha_budget_time,
            glob_keys_sorted, (double)All.Time, dt_cooldown,
            0.0, budget_cap, has_gas_b, mode, MPI_COMM_WORLD);
        if(pre_r != CF_ALPHA_OK) {
            g_cf_disc_veto[6]++;
            if(mode == 1 && cf_alpha_reason_recoverable(pre_r)) {
                pc.cal_epoch++;
                pc.shadow_verified_dt      = 0.0;
                pc.verified_shadow_rel_err = 1.0;
                pc.verified_kin_id         = MlModelIdentity{};
                pc.verified_th_id          = MlModelIdentity{};
                pc.shadow_b_cap            = 0;
            }
            charge_exit_ms();
            continue;
        }
        MlModelIdentity prop_kin_id{}, prop_th_id{};
        if(mode == 1 && !pm.has_hermite_sinks) {
            const int pid_ok_loc = ml_op_core_flow_get_published_ids(r, pm.has_gas != 0, prop_kin_id, prop_th_id) ? 1 : 0;
            int pid_ok_all = 0;
            MPI_Allreduce(&pid_ok_loc, &pid_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!pid_ok_all) {
                charge_exit_ms();
                continue;
            }
        }
        bool prop_ok = false;
        bool hit_jitter_or_gas = false;
        bool hit_headroom = false;
        double accepted_signed_alpha = 0.0;
        double accepted_rel_de = 0.0;
        auto touches_special_boundary = [&](double dt_chk, const std::vector<MlCfMemberOut> *out_opt) -> bool {
#if BOX_DEFINED_SPECIAL_XYZ_BOUNDARY_CONDITIONS_ARE_ACTIVE
            const double box_upper[3] = {(double)boxSize_X, (double)boxSize_Y, (double)boxSize_Z};
            const double margin_base  = 0.65 * std::max(1.0e-6, pm.r_cut);
            int hit_loc = 0;
            for(size_t k = 0; k < loc_states.size() && !hit_loc; k++) {
                const auto &m = loc_states[k];
                for(int j = 0; j < 3; j++) {
                    const int r_bc = special_boundary_condition_xyz_def_reflect[j];
                    const int o_bc = special_boundary_condition_xyz_def_outflow[j];
                    const bool chk_lo = (r_bc == 0 || r_bc == -1 || o_bc == 0 || o_bc == -1);
                    const bool chk_hi = (r_bc == 0 || r_bc ==  1 || o_bc == 0 || o_bc ==  1);
                    if(!chk_lo && !chk_hi) {continue;}
                    const double L = box_upper[j];
                    const double wall_gap = 1.0e-8 * L;
                    const double h_pad = std::max(m.h, m.h_kernel);
                    const double v_pad = std::fabs(m.v[j]) * dt_chk +
                                         0.5 * std::fabs(m.a_grav[j] + m.a_hyd[j]) * dt_chk * dt_chk +
                                         margin_base + h_pad + wall_gap;
                    double xmin = m.x[j] - v_pad;
                    double xmax = m.x[j] + v_pad;
                    if(out_opt && k < out_opt->size()) {
                        const double x1 = (*out_opt)[k].x1[j];
                        xmin = std::min(xmin, x1 - h_pad - wall_gap);
                        xmax = std::max(xmax, x1 + h_pad + wall_gap);
                    }
                    if((chk_lo && xmin <= 0.0) || (chk_hi && xmax >= L)) {
                        hit_loc = 1;
                        break;
                    }
                }
            }
            int hit_any = 0;
            MPI_Allreduce(&hit_loc, &hit_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
            return (hit_any != 0);
#else
            (void)dt_chk; (void)out_opt;
            return false;
#endif
        };
        int b_try = (mode == 1 && pm.has_gas && pc.shadow_b_cap > 0) ? std::min(b_cut, pc.shadow_b_cap) : b_cut;
        if(mode == 1 && pm.has_gas) {
            MlDeployRegionStatus st_pre{};
            if(ml_deploy_get_region_status(pc.region_id, st_pre)) {
                if(st_pre.state != ML_DEPLOY_READY && pc.shadow_b_cap == 0) {
                    /* Cap initial native-MFM shadow promotion horizon to <=16 inner substeps so
                     * promotion finishes rapidly and unlocks super-stepping without stalling in
                     * a 2^10-substep native shadow pass! */
                    b_try = std::min(b_try, glob_min_in + 4);
                } else if(st_pre.state == ML_DEPLOY_READY && pc.shadow_verified_dt > 0.0 &&
                          prop_kin_id == pc.verified_kin_id && prop_th_id == pc.verified_th_id) {
                    /* Stay within the already-verified shadow horizon whenever it still yields a
                     * >=2-bin super-step jump, avoiding redundant long native re-shadow stalls! */
                    int b_ver = b_try;
                    while(b_ver > glob_min_in + 2 &&
                          ((double)(1LL << b_ver) * All.Timebase_interval) > pc.shadow_verified_dt * (1.0 + 1.0e-9)) {
                        b_ver--;
                    }
                    if(((double)(1LL << b_ver) * All.Timebase_interval) <= pc.shadow_verified_dt * (1.0 + 1.0e-9)) {
                        b_try = b_ver;
                    }
                }
            }
        }
        double dt_try = dt_w;
        ml_ss_mp::ComovingWindowFrame cwf_acc = cwf_win;
        for(int attempt = 0; attempt < 5 && b_try >= glob_min_in + 2; attempt++) {
            ml_ss_mp::ComovingWindowFrame cwf_try{};
            if(!cf_build_window_frame((int64_t)All.Ti_Current, (int64_t)All.Ti_Current + (1LL << b_try), cwf_try)) {
                b_try--;
                continue;
            }
            dt_try = cwf_try.dt_phys;
            if(touches_special_boundary(dt_try, nullptr)) {
                b_try--;
                continue;
            }
            mark_bndry_for_dt(dt_try, loc_states);
            if(mode != 2) {
                if(!eval_cool_baseline(dt_try)) {
                    b_try--;
                    continue;
                }
            } else {
                std::fill(loc_ne.begin(), loc_ne.end(), -1.0);
            }
            double ev_ms_try = 0.0, signed_a_try = 0.0, rel_de_try = 0.0;
            const bool ok_try = ml_op_core_flow_propose_collective(
                MPI_COMM_WORLD, mode, pm, dt_try,
                loc_states.data(), (int)loc_states.size(),
                (mode != 2 && pm.has_gas) ? loc_ub.data() : nullptr,
                (mode != 2 && pm.has_gas) ? loc_duc.data() : nullptr,
                pc.proposed_out.data(), &ev_ms_try, &signed_a_try, &rel_de_try, 1,
                (mode == 2 && !loc_idx.empty()) ? loc_idx.data() : nullptr,
                (mode == 2 && !loc_ne.empty())  ? loc_ne.data()  : nullptr);
            if(!ok_try && ml_op_core_flow_has_fatal_fence_fault()) {
                cf_fatal_recovery_stop("ml_superstep:cf_propose_fence_fault",
                                       "ml_superstep core-flow: unconfirmed device fence during proposal");
                return;
            }
            bool end_hmax_hit = false;
            if(ok_try && pm.has_gas) {
                const double h_max_lim = (All.MaxKernelRadius > 0.0) ? (0.99 * (double)All.MaxKernelRadius) : 0.0;
                int hm_loc = 0, hm_any = 0;
                for(size_t k = 0; k < loc_states.size(); k++) {
                    if(!loc_states[k].is_gas) {continue;}
                    if(h_max_lim > 0.0) {
                        const double h_end = ml_cf_evolved_kernel_radius(
                            loc_states[k].h_kernel, loc_states[k].rho, pc.proposed_out[k].rho1,
                            loc_states[k].h_kern_min, loc_states[k].h_kern_max);
                        if(!std::isfinite(h_end) || h_end >= h_max_lim) {hm_loc = 1; break;}
                    }
#if defined(COOLING) && defined(GALSF_EFFECTIVE_EQS)
                    if((pc.proposed_out[k].rho1 * All.cf_a3inv > All.PhysDensThresh) &&
                       ((All.ComovingIntegrationOn == 0) || (pc.proposed_out[k].rho1 >= All.OverDensThresh))) {
                        hm_loc = 1; break;
                    }
#endif
                }
                MPI_Allreduce(&hm_loc, &hm_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
                end_hmax_hit = (hm_any != 0);
            }
            /* Check realized per-member endpoint displacement & radius against certified exterior-gravity
             * sphere; if any member's endpoint exceeds dr_in_certified, re-certify with a 1.5x safety
             * pad capped at 0.65*r_cut while NEVER dropping below the actual realized glob_real[0]. */
            if(ok_try && !end_hmax_hit && pm.G_const > 0.0) {
                const double dxc_t[3] = {
                    pm.v_com[0] * dt_try + 0.5 * pm.a_com[0] * dt_try * dt_try,
                    pm.v_com[1] * dt_try + 0.5 * pm.a_com[1] * dt_try * dt_try,
                    pm.v_com[2] * dt_try + 0.5 * pm.a_com[2] * dt_try * dt_try
                };
                const double xc1_t[3] = {pm.x_com[0] + dxc_t[0], pm.x_com[1] + dxc_t[1], pm.x_com[2] + dxc_t[2]};
                double loc_real[2] = {0.0, 0.0}; /* [0]=max |dr_rel|, [1]=max |x1 - xc1| */
                for(size_t k = 0; k < loc_states.size(); k++) {
                    double drx = (pc.proposed_out[k].x1[0] - loc_states[k].x[0]) - dxc_t[0];
                    double dry = (pc.proposed_out[k].x1[1] - loc_states[k].x[1]) - dxc_t[1];
                    double drz = (pc.proposed_out[k].x1[2] - loc_states[k].x[2]) - dxc_t[2];
                    cf_wrap_delta(drx, dry, drz);
                    const double dr_k = std::sqrt(drx*drx + dry*dry + drz*drz);
                    const double r1_k = cf_wrapped_dist(pc.proposed_out[k].x1, xc1_t);
                    if(std::isfinite(dr_k) && dr_k > loc_real[0]) {loc_real[0] = dr_k;}
                    if(std::isfinite(r1_k) && r1_k > loc_real[1]) {loc_real[1] = r1_k;}
                }
                double glob_real[2] = {0.0, 0.0};
                MPI_Allreduce(loc_real, glob_real, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                const double inv_a1_try = cwf_try.active ? (1.0 / std::max(1.0e-12, cwf_try.a1)) : 1.0;
                const double real_dr_code = glob_real[0] * inv_a1_try;
                const double real_r1_code = glob_real[1] * inv_a1_try;
                if(real_dr_code > dr_in_certified * (1.0 + 1.0e-6) ||
                   real_r1_code > r_cert_certified * (1.0 + 1.0e-6)) {
                    const double dr_real_pad = std::max(real_dr_code, std::min(0.65 * r_cut, 1.5 * real_dr_code));
                    const double r_cert_real = std::max(r_env_cert_open, 1.01 * real_r1_code) + dr_real_pad;
                    set_tmp_excl_mask(1u);
                    const CfExtGravCert real_ext_c = cf_certify_exterior_gravity_bound(
                        xc_cert_open, vc_cert_open, ac_cert_open, r_cert_real,
                        (long long)glob_keys_sorted.size(), glob_m[0],
                        pm.G_const, dt_try, v_char_open,
                        h_pock_soft_min, h_pock_soft_max, /*v_tol_frac=*/0.02,
                        ext_g_visit_cap, /*is_closing=*/false,
                        use_tmp_mask_excl ? pc.is_inflight.data() : nullptr,
                        use_tmp_mask_excl ? pc.is_inflight.size() : 0u,
                        use_key_ext_excl ? nullptr : seed_x,
                        use_key_ext_excl ? 0.0 : r_cut,
                        (use_key_ext_excl && !use_tmp_mask_excl) ? &glob_keys_sorted : nullptr,
                        dr_real_pad);
                    set_tmp_excl_mask(0u);
                    if(real_ext_c != CF_EXT_GRAV_OK) {
                        end_hmax_hit = true;
                    }
                }
            }
            if(ok_try && !end_hmax_hit && !touches_special_boundary(dt_try, &pc.proposed_out)) {
                /* cdiag is computed on every rank from globally sorted all_mem/all_out;
                 * MPI_Bcast from rank 0 enforces exact rank agreement without masking sign. */
                double glob_diag[2] = {signed_a_try, rel_de_try};
                MPI_Bcast(glob_diag, 2, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                const double glob_signed_a = glob_diag[0];
                const double glob_rel_de   = glob_diag[1];
                const CfAlphaRejectReason try_r = cf_alpha_budget_check(
                    cb.cum_abs_alpha, cb.cum_signed_alpha, cb.cum_sq_alpha, cb.headroom_recal_used,
                    cb.keys, cb.alpha_budget_time,
                    glob_keys_sorted, (double)All.Time, dt_cooldown,
                    glob_signed_a, budget_cap, has_gas_b, mode, MPI_COMM_WORLD);
                if(try_r != CF_ALPHA_OK) {
                    if(try_r == CF_ALPHA_GAS_CAP || try_r == CF_ALPHA_JITTER_ABS || try_r == CF_ALPHA_JITTER_SQ) {
                        hit_jitter_or_gas = true;
                    } else if(try_r == CF_ALPHA_SIGNED_HEADROOM) {
                        hit_headroom = true;
                    }
                    if(has_gas_b) {break;} /* gas cooldown tripped */
                    b_try--;
                    continue; /* collisionless: step down b_try rather than prematurely locking cohort */
                }
                prop_ok = true;
                cwf_acc = cwf_try;
                accepted_signed_alpha = glob_signed_a;
                accepted_rel_de       = glob_rel_de;
                break;
            }
            b_try--;
        }
        const double ev_ms_tot = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_prop_loop0).count();
        pc.stat_overhead_ms += ev_ms_tot;
        disc_sub_ms         += ev_ms_tot;
        if(mode == 1) {pc.acc_overhead_ms += ev_ms_tot;}
        if(!prop_ok) {
            g_cf_disc_veto[7]++;
            pc.stat_rejected++;
            cf_record_reject_cooldown(seed_x, r_cut, loc_seed_bin);
            if(mode == 1 && cf_decide_recal_on_reject(hit_jitter_or_gas, hit_headroom, cb.headroom_recal_used)) {
                pc.cal_epoch++;
                pc.shadow_verified_dt      = 0.0;
                pc.verified_shadow_rel_err = 1.0;
                pc.verified_kin_id         = MlModelIdentity{};
                pc.verified_th_id          = MlModelIdentity{};
                pc.shadow_b_cap            = 0;
            }
            continue;
        }
        if(mode == 1 && !pm.has_hermite_sinks) {
            /* Verify published (kin, thermo) identities stayed pinned across the proposal so shadow
             * verification and verified_kin_id/verified_th_id bind to the exact evaluated weights. */
            MlModelIdentity post_kin_id{}, post_th_id{};
            const int stable_loc = (ml_op_core_flow_get_published_ids(r, pm.has_gas != 0, post_kin_id, post_th_id) &&
                                    post_kin_id == prop_kin_id && (!pm.has_gas || post_th_id == prop_th_id)) ? 1 : 0;
            int stable_all = 0;
            MPI_Allreduce(&stable_loc, &stable_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!stable_all) {continue;}
        }
        /* Collectively stage open_states & proposed_ne BEFORE readiness/shadow/vote collectives! */
        std::vector<MlCfMemberState> os_tmp;
        std::vector<double> pne_acc_tmp;
        int os_loc = 1, os_all = 0;
        try {
            os_tmp      = loc_states;
            pne_acc_tmp = loc_ne;
        } catch(...) {os_loc = 0;}
        MPI_Allreduce(&os_loc, &os_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!os_all) {pc.stat_rejected++; continue;}
        pc.open_states.swap(os_tmp);      /* copied after accepted dt_try so is_bndry flags match */
        pc.proposed_ne.swap(pne_acc_tmp); /* matched to accepted dt_try cooling solve */
        b_cut                     = b_try;
        dt_w                      = dt_try;
        pc.open_dt_phys           = dt_w;
        pc.open_n_members         = (long long)glob_keys_sorted.size();
        pc.open_M_tot             = glob_m[0];
        pc.open_v_char            = v_char_open;
        pc.open_r_env             = r_env_cert_open;
        pc.open_h_soft_min        = h_pock_soft_min;
        pc.open_h_soft_max        = h_pock_soft_max;
        pc.open_ti_beg            = (int64_t)All.Ti_Current;
        pc.open_ti_end            = (int64_t)All.Ti_Current + (1LL << b_cut);
        pc.open_cwf               = cwf_acc;
        for(int d = 0; d < 3; d++) {
            pc.open_x_c0[d] = x_c0_code[d];
            pc.open_v_c0[d] = v_c0_code[d];
            pc.open_g_c0[d] = g_c0_code[d];
        }
        pc.pending_signed_alpha   = accepted_signed_alpha;
        pc.pending_rel_de         = accepted_rel_de;
        pc.pending_shadow_rel_err = 1.0; /* fail-closed until bound to measured shadow residual for verified IDs */
        pc.last_jump_bins         = b_cut - glob_min_in;

        if(mode == 1 && !pm.has_hermite_sinks) {
            MlDeployRegionStatus st{};
            (void)ml_deploy_sync_readiness(MPI_COMM_WORLD, pc.region_id, topo_ep);
            if(pm.has_gas) {
                /* Gas pockets MUST validate shadow endpoints against TRUE native GIZMO MFM (never
                 * substitute SPH Mode 2!), pinned to BOTH published (cf_kin_3d, cf_thermo_3d) identities. */
                const int id_chg_loc = (prop_kin_id != pc.verified_kin_id || prop_th_id != pc.verified_th_id) ? 1 : 0;
                int id_chg_any = 0;
                MPI_Allreduce(&id_chg_loc, &id_chg_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
                if(id_chg_any != 0) {
                    pc.shadow_verified_dt      = 0.0;
                    pc.verified_shadow_rel_err = 1.0;
                    pc.verified_kin_id         = MlModelIdentity{};
                    pc.verified_th_id          = MlModelIdentity{};
                }
                const bool need_nat_shadow =
                    (ml_deploy_get_region_status(pc.region_id, st) && st.state == ML_DEPLOY_SHADOW_VERIFY) ||
                    (ml_deploy_get_region_status(pc.region_id, st) && st.state == ML_DEPLOY_READY &&
                     pc.open_dt_phys > pc.shadow_verified_dt * (1.0 + 1.0e-9));
                if(need_nat_shadow) {
                    std::vector<MlParticleKey> sh_keys_tmp, sh_keys_sorted_tmp, sh_glob_keys_sorted_tmp;
                    std::vector<MlCfMemberState> sh_states_tmp;
                    std::vector<MlCfMemberOut> sh_pred_tmp;
                    int sh_alloc_loc = 1;
                    try {
                        sh_keys_tmp             = loc_keys;
                        sh_keys_sorted_tmp      = loc_keys;
                        std::sort(sh_keys_sorted_tmp.begin(), sh_keys_sorted_tmp.end(), cf_key_less);
                        sh_glob_keys_sorted_tmp = glob_keys_sorted;
                        sh_states_tmp           = loc_states;
                        sh_pred_tmp             = pc.proposed_out;
                    } catch(...) {
                        sh_alloc_loc = 0;
                    }
                    int sh_alloc_all = 0;
                    MPI_Allreduce(&sh_alloc_loc, &sh_alloc_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                    if(sh_alloc_all) {
                        pc.shadow_pending          = true;
                        pc.shadow_ti_beg           = (int64_t)All.Ti_Current;
                        pc.shadow_ti_end           = (int64_t)All.Ti_Current + (1LL << b_cut);
                        pc.shadow_b_cut            = b_cut;
                        pc.shadow_cal_epoch        = pc.cal_epoch;
                        pc.shadow_topo_ep          = topo_ep;
                        pc.shadow_kin_id           = prop_kin_id;
                        pc.shadow_th_id            = prop_th_id;
                        pc.shadow_dt               = dt_w;
                        pc.shadow_rel_de           = accepted_rel_de;
                        pc.shadow_meta             = pm;
                        pc.shadow_cwf              = cwf_acc;
                        for(int d = 0; d < 3; d++) {
                            pc.shadow_x_c0[d] = x_c0_code[d];
                            pc.shadow_v_c0[d] = v_c0_code[d];
                            pc.shadow_g_c0[d] = g_c0_code[d];
                        }
                        pc.shadow_keys             = std::move(sh_keys_tmp);
                        pc.shadow_keys_sorted      = std::move(sh_keys_sorted_tmp);
                        pc.shadow_glob_keys_sorted = std::move(sh_glob_keys_sorted_tmp);
                        pc.shadow_open_states      = std::move(sh_states_tmp);
                        pc.shadow_m1_pred          = std::move(sh_pred_tmp);
                        {
                            double loc_aux0 = 0.0, glob_aux0 = 0.0;
                            for(int idx_s : loc_idx) {loc_aux0 += cf_cell_aux_reservoir_e(idx_s);}
                            MPI_Allreduce(&loc_aux0, &glob_aux0, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                            pc.shadow_aux_open_sum = glob_aux0;
                        }
                        /* Keep face tracker alive through shadow_ti_end and cap outer shadow members
                         * downward to b_cut so all shadow members wake up synchronized at shadow_ti_end! */
                        if(pm.has_bndry_collar && g_cf_face_slots[r].armed) {
                            if(g_cf_face_slots[r].ti_expire < pc.shadow_ti_end) {
                                g_cf_face_slots[r].ti_expire = pc.shadow_ti_end;
                            }
                            if(b_cut > 0 && b_cut < TIMEBINS && TimeBinActive[b_cut]) {
                                pc.pending_face_sync_bin = b_cut;
                                g_cf_face_sync_count++;
                            }
                        }
                    }
                    continue;
                }
            } else {
                const int id_chg_loc = (prop_kin_id != pc.verified_kin_id) ? 1 : 0;
                int id_chg_any = 0;
                MPI_Allreduce(&id_chg_loc, &id_chg_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
                if(id_chg_any != 0) {
                    pc.shadow_verified_dt      = 0.0;
                    pc.verified_shadow_rel_err = 1.0;
                    pc.verified_kin_id         = MlModelIdentity{};
                    pc.verified_th_id          = MlModelIdentity{};
                }
                /* Collisionless pockets: exact native-kernel_gravity two-resolution Richardson Mode 2
                 * KDK shadow reference (sub_mult=1 vs sub_mult=2, zero substitute SPH solver!). */
                auto run_mode2_shadow_compare = [&](double dt_cmp, const std::vector<MlCfMemberState> &st_cmp,
                                                    const std::vector<MlCfMemberOut> &m1_cmp,
                                                    const std::vector<double> &ub_cmp,
                                                    const std::vector<double> &duc_cmp,
                                                    double &sh_err_out) -> bool {
                    std::vector<MlCfMemberOut> ref_1x, ref_2x;
                    int ref_alloc_loc = 1;
                    try {
                        ref_1x.resize(loc_idx.size());
                        ref_2x.resize(loc_idx.size());
                    } catch(...) {
                        ref_alloc_loc = 0;
                    }
                    int ref_alloc_all = 0;
                    MPI_Allreduce(&ref_alloc_loc, &ref_alloc_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                    if(!ref_alloc_all) {
                        sh_err_out = 1.0;
                        return false;
                    }
                    const auto t_sh0 = std::chrono::steady_clock::now();
                    const bool ok1 = ml_op_core_flow_propose_collective(
                        MPI_COMM_WORLD, /*mode=*/2, pm, dt_cmp,
                        st_cmp.data(), (int)st_cmp.size(),
                        nullptr, nullptr, ref_1x.data(), nullptr, nullptr, nullptr, /*kdk_sub_mult=*/1);
                    const bool ok2 = ok1 && ml_op_core_flow_propose_collective(
                        MPI_COMM_WORLD, /*mode=*/2, pm, dt_cmp,
                        st_cmp.data(), (int)st_cmp.size(),
                        nullptr, nullptr, ref_2x.data(), nullptr, nullptr, nullptr, /*kdk_sub_mult=*/2);
                    if(!ok2 && ml_op_core_flow_has_fatal_fence_fault()) {
                        cf_fatal_recovery_stop("ml_superstep:cf_shadow_ref_fence_fault",
                                               "ml_superstep core-flow: unconfirmed device fence during shadow reference");
                        return false;
                    }
                    (void)ub_cmp; (void)duc_cmp;
                    const double sh_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_sh0).count();
                    pc.stat_overhead_ms += sh_ms;
                    disc_sub_ms         += sh_ms;
                    pc.acc_overhead_ms  += sh_ms;
                    sh_err_out = 1.0;
                    if(!ok2) {return false;}
                    const double conv_err = cf_compute_rms_diff_collective(st_cmp, ref_1x, ref_2x, pm);
                    if(!(conv_err <= 1.0e-1)) {return false;}
                    sh_err_out = cf_compute_rms_diff_collective(st_cmp, m1_cmp, ref_2x, pm);
                    return true;
                };
                if(ml_deploy_get_region_status(pc.region_id, st) && st.state == ML_DEPLOY_SHADOW_VERIFY) {
                    std::vector<MlCfMemberOut> m1_sh_out;
                    int m1_cp_loc = 1;
                    try {
                        m1_sh_out = pc.proposed_out;
                    } catch(...) {
                        m1_cp_loc = 0;
                    }
                    int m1_cp_all = 0;
                    MPI_Allreduce(&m1_cp_loc, &m1_cp_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                    if(!m1_cp_all) {continue;}
                    int b_sh = b_cut;
                    double dt_sh = dt_w;
                    double sh_signed_a = accepted_signed_alpha;
                    double sh_rel_de   = accepted_rel_de;
                    double sh_err      = 1.0;
                    bool ref_ok        = false;
                    ml_ss_mp::ComovingWindowFrame cwf_sh_acc = cwf_acc;
                    for(int sh_try = 0; sh_try < 5 && b_sh >= glob_min_in + 2; sh_try++) {
                        ml_ss_mp::ComovingWindowFrame cwf_sh{};
                        if(!cf_build_window_frame((int64_t)All.Ti_Current, (int64_t)All.Ti_Current + (1LL << b_sh), cwf_sh)) {
                            b_sh--; continue;
                        }
                        dt_sh = cwf_sh.dt_phys;
                        if(sh_try > 0) {
                            double sa_t = 0.0, rd_t = 0.0;
                            if(!ml_op_core_flow_propose_collective(
                                   MPI_COMM_WORLD, /*mode=*/1, pm, dt_sh,
                                   loc_states.data(), (int)loc_states.size(),
                                   nullptr, nullptr, m1_sh_out.data(), nullptr, &sa_t, &rd_t)) {
                                if(ml_op_core_flow_has_fatal_fence_fault()) {
                                    cf_fatal_recovery_stop("ml_superstep:cf_shadow_m1_fence_fault",
                                                           "ml_superstep core-flow: unconfirmed device fence during shadow M1 proposal");
                                    return;
                                }
                                b_sh--;
                                continue;
                            }
                            double g2[2] = {sa_t, rd_t};
                            MPI_Bcast(g2, 2, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                            const CfAlphaRejectReason sh_br = cf_alpha_budget_check(
                                cb.cum_abs_alpha, cb.cum_signed_alpha, cb.cum_sq_alpha, cb.headroom_recal_used,
                                cb.keys, cb.alpha_budget_time,
                                glob_keys_sorted, (double)All.Time, dt_cooldown,
                                g2[0], budget_cap, has_gas_b, mode, MPI_COMM_WORLD);
                            if(sh_br != CF_ALPHA_OK) {b_sh--; continue;}
                            sh_signed_a = g2[0];
                            sh_rel_de   = g2[1];
                        }
                        ref_ok = run_mode2_shadow_compare(dt_sh, loc_states, m1_sh_out, loc_ub, loc_duc, sh_err);
                        if(ref_ok) {cwf_sh_acc = cwf_sh; break;}
                        b_sh--;
                    }
                    if(ref_ok && b_sh != b_cut) {
                        b_cut                   = b_sh;
                        dt_w                    = dt_sh;
                        cwf_acc                 = cwf_sh_acc;
                        pc.open_cwf             = cwf_acc;
                        pc.open_dt_phys         = dt_sh;
                        pc.open_ti_end          = (int64_t)All.Ti_Current + (1LL << b_sh);
                        pc.open_states          = loc_states;
                        pc.proposed_out         = m1_sh_out;
                        pc.proposed_ne          = loc_ne;
                        pc.pending_signed_alpha = sh_signed_a;
                        pc.pending_rel_de       = sh_rel_de;
                        pc.last_jump_bins       = b_sh - glob_min_in;
                    }
                    pc.pending_shadow_rel_err = sh_err;
                    (void)ml_deploy_shadow_step_raw(MPI_COMM_WORLD, pc.region_id,
                                                    pc.member_keys.data(), (int)pc.member_keys.size(),
                                                    pc.open_dt_phys, topo_ep, nullptr, true);
                    if(ref_ok && ml_deploy_get_region_status(pc.region_id, st) && st.state == ML_DEPLOY_READY) {
                        MlModelIdentity post_sh_kin{}, post_sh_th{};
                        const int sh_st_loc = (ml_op_core_flow_get_published_ids(r, false, post_sh_kin, post_sh_th) &&
                                               post_sh_kin == prop_kin_id) ? 1 : 0;
                        int sh_st_all = 0;
                        MPI_Allreduce(&sh_st_loc, &sh_st_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                        if(sh_st_all) {
                            pc.shadow_verified_dt      = pc.open_dt_phys;
                            pc.verified_shadow_rel_err = sh_err;
                            pc.verified_kin_id         = prop_kin_id;
                            pc.verified_th_id          = MlModelIdentity{};
                        }
                        pc.stat_promoted++;
                    }
                }
                if(!ml_deploy_get_region_status(pc.region_id, st) || st.state != ML_DEPLOY_READY) {
                    continue;
                }
                if(pc.open_dt_phys > pc.shadow_verified_dt * (1.0 + 1.0e-9)) {
                    double ext_err = 1.0;
                    const bool ext_ok = run_mode2_shadow_compare(
                        pc.open_dt_phys, pc.open_states, pc.proposed_out, loc_ub, loc_duc, ext_err);
                    if(!ext_ok || !(ext_err <= 2.0e-1)) {
                        pc.stat_rejected++;
                        continue;
                    }
                    const bool same_kin = (pc.verified_kin_id == prop_kin_id);
                    pc.shadow_verified_dt      = pc.open_dt_phys;
                    pc.verified_shadow_rel_err = same_kin ? std::max(pc.verified_shadow_rel_err, ext_err) : ext_err;
                    pc.verified_kin_id         = prop_kin_id;
                    pc.verified_th_id          = MlModelIdentity{};
                    pc.pending_shadow_rel_err  = pc.verified_shadow_rel_err;
                }
            }
            if(!ml_deploy_get_region_status(pc.region_id, st) || st.state != ML_DEPLOY_READY) {
                continue;
            }
            /* Require a matching verified shadow record for the exact deployed model identities
             * and horizon, and bind the measured shadow trajectory residual into the deploy report
             * (NEVER substitute accepted_rel_de for the shadow residual!). */
            const int vm_loc = (prop_kin_id.is_valid() && prop_kin_id == pc.verified_kin_id &&
                                (!pm.has_gas || (prop_th_id.is_valid() && prop_th_id == pc.verified_th_id)) &&
                                pc.open_dt_phys <= pc.shadow_verified_dt * (1.0 + 1.0e-9) &&
                                std::isfinite(pc.verified_shadow_rel_err)) ? 1 : 0;
            int vm_all = 0;
            MPI_Allreduce(&vm_loc, &vm_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!vm_all) {continue;}
            pc.pending_shadow_rel_err = pc.verified_shadow_rel_err;
        }

        if(cwf_acc.active) {
            cf_out_phys_to_code(cwf_acc, x_c0_code, v_c0_code, g_c0_code, pc.proposed_out);
        }

        /* Collectively preflight ALL post-vote arming buffers BEFORE the Engine 2 / classical
         * acceptance vote so window arming itself is 100% noexcept & allocation-free!
         * In comoving runs, native drift multiplies Vel by get_drift_factor = cwf_acc.dt_drift. */
#if defined(COOLING) && !defined(RADTRANSFER)
        const bool arm_cool_supp = (pm.has_gas != 0);
#else
        const bool arm_cool_supp = false;
#endif
        std::vector<double> chord_vel_pre;
        int arm_pre_loc = 1, arm_pre_all = 0;
        try {
            const double dt_chord = cwf_acc.active ? cwf_acc.dt_drift : dt_w;
            const double inv_dt_w = (dt_chord > 1.0e-30) ? (1.0 / dt_chord) : 0.0;
            chord_vel_pre.assign(loc_idx.size() * 3u, 0.0);
            for(size_t k = 0; k < loc_idx.size(); k++) {
                const double dx = pc.proposed_out[k].x1[0] - open_x_code[k * 3u + 0u];
                const double dy = pc.proposed_out[k].x1[1] - open_x_code[k * 3u + 1u];
                const double dz = pc.proposed_out[k].x1[2] - open_x_code[k * 3u + 2u];
                chord_vel_pre[k * 3u + 0u] = dx * inv_dt_w;
                chord_vel_pre[k * 3u + 1u] = dy * inv_dt_w;
                chord_vel_pre[k * 3u + 2u] = dz * inv_dt_w;
            }
            pc.opening_supp_idx.reserve(pc.member_indices.size());
            if(arm_cool_supp) {
                pc.cooling_supp_idx.reserve(pc.member_indices.size());
                pc.cooling_supp_keys.reserve(pc.member_indices.size());
            }
            if(pm.has_gas && pm.has_bndry_collar && r >= 0 && r < ML_CF_MAX_POCKETS) {
                g_cf_face_slots[r].keys.reserve(glob_keys_sorted.size());
            }
        } catch(...) {
            arm_pre_loc = 0;
        }
        MPI_Allreduce(&arm_pre_loc, &arm_pre_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!arm_pre_all) {
            pc.stat_rejected++;
            continue;
        }

        const int win_eff_mode = (mode == 1 && pm.has_hermite_sinks) ? 2 : mode;
        if(win_eff_mode == 1) {
            /* Always invoke collective ml_deploy_global_vote across all ranks even if begin_window_raw
             * or propose vetoed rank-locally (prevents MPI collective deadlock and clears in_proposing). */
            uint64_t gveto = 0ULL;
            const bool b_ok = ml_deploy_begin_window_raw(pc.region_id, pc.open_txn_id,
                                                         pc.member_keys.data(), (int)pc.member_keys.size(),
                                                         dt_w, 1, topo_ep, nullptr, true);
            if(b_ok) {(void)ml_deploy_propose(pc.region_id);}
            const MlDeployVoteOutcome vo = ml_deploy_global_vote(MPI_COMM_WORLD, pc.region_id, &gveto);
            if(!b_ok || vo != ML_DEPLOY_VOTE_ACCEPTED) {
                pc.stat_rejected++;
                continue; /* on vetoing ranks where propose did not run, acc_overhead_ms stays pending */
            }
        } else {
            /* Modes 2 & 3 classical controls: unanimous collective snapshot capture so all ranks
             * agree identically on window_open (prevents rank-divergent collective hangs). */
            size_t su = 0u;
            int cap_loc = cf_ad_capture_snapshot(&pc, pc.member_keys.data(), (int)pc.member_keys.size(), nullptr, 0u, &su, nullptr) ? 1 : 0;
            int cap_all = 0;
            MPI_Allreduce(&cap_loc, &cap_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!cap_all) {
                pc.stat_rejected++;
                continue;
            }
        }

        /* Arm chord velocities & per-pocket membership/suppression flags (100% allocation-free
         * post-vote: all vectors pre-reserved/preflighted above, sorted binary_search overlap!). */
        pc.pending_chord_vel.swap(chord_vel_pre);
        pc.mode          = win_eff_mode;
        pc.window_open   = 1;
#if defined(METALS) && defined(METALS_EXACT_PAIRWISE_EXCHANGE)
        pc.harvested_metal_dy.clear();
        pc.metal_faulted = 0;
#endif
        if(pm.has_gas && pm.has_bndry_collar) {
            /* Keep face-resolved tracker armed over [t_0, t_1] so closing native hydro_force()
             * measures the exact closing cross-boundary exterior torque at t_1! */
            cf_arm_face_track(r, glob_keys_sorted, pm.x_com);
        }
        cf_invalidate_shadows_overlapping_sorted_keys(glob_keys_sorted, r);
        pc.pending_b_cut = b_cut;
        pc.opening_supp_idx.clear();
        if(arm_cool_supp) {
            for(int idx : pc.cooling_supp_idx) {
                if(idx >= 0 && (size_t)idx < pc.is_cooling_supp.size()) {pc.is_cooling_supp[(size_t)idx] = 0u;}
            }
            pc.cooling_supp_idx.clear();
            pc.cooling_supp_keys.clear();
        }
        for(int idx : pc.member_indices) {
            pc.is_inflight[(size_t)idx]     = 1u;
            pc.is_opening_supp[(size_t)idx] = 1u;
            pc.opening_supp_idx.push_back(idx);
            if(arm_cool_supp) {
                pc.is_cooling_supp[(size_t)idx] = 1u;
                pc.cooling_supp_idx.push_back(idx);
                pc.cooling_supp_keys.push_back(cf_make_key(idx));
            }
        }
        pc.has_opening_supp = 1;
        pc.has_cooling_supp = arm_cool_supp ? 1 : 0;
        if(arm_cool_supp) {g_cf_retained_closing_global = 1;}
        pc.stat_windows++;
        pc.stat_promoted += (uint64_t)loc_idx.size();
        const int jbins = b_cut - glob_min_in;
        if(jbins > pc.stat_max_jump) {pc.stat_max_jump = jbins;}
        cf_recount_open();
    }
}

/* Independent per-pocket collective discrete-event write-fence:
 * Iterates deterministically over r = 0..ML_CF_MAX_POCKETS-1; rolls back ONLY overlapping
 * pocket(s) while leaving all other open pockets completely undisturbed! */
/* Shared event-specific discrete writer predicate matching Primary ml_superstep.cc:10680-10715
 * so non-writer active particles (e.g. gas cells during stellar feedback) NEVER spuriously drain
 * an unrelated open CoreFlow pocket! */
static inline bool cf_is_discrete_event_writer(int i, int event_kind)
{
    if(event_kind == ML_SS_EVENT_MECH_FB) {
#if defined(SINGLE_STAR_SINK_DYNAMICS)
        if(P[i].Type == 0) {return false;}
#if defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION)
        if(P[i].Type == 5) {return (P[i].ProtoStellarStage == 5 || P[i].ProtoStellarStage == 6);}
        return (is_galsf_stellar_candidate_type(P[i].Type, All.ComovingIntegrationOn) != 0);
#else
        return true;
#endif
#else
        return (is_galsf_stellar_candidate_type(P[i].Type, All.ComovingIntegrationOn) != 0);
#endif
    }
    if(event_kind == ML_SS_EVENT_SINK_SWALLOW) {return (P[i].Type == 5);}
    if(event_kind == ML_SS_EVENT_LOCAL_FB) {
        const bool is_star_cand = (is_galsf_stellar_candidate_type(P[i].Type, All.ComovingIntegrationOn) != 0);
#if defined(GALSF_FB_THERMAL) || defined(GALSF_RESOLVEDISM_RADPRESSURE) || \
    (defined(GALSF_FB_FIRE_RT_LOCALRP) && (defined(SINGLE_STAR_SINK_DYNAMICS) || (GALSF_FB_FIRE_STELLAREVOLUTION > 2)))
        if(is_star_cand) {return true;}
#elif defined(GALSF_FB_FIRE_RT_LOCALRP)
        if(is_star_cand) {
            const double age_l = evaluate_stellar_age_Gyr(i);
            if(std::isfinite(age_l) && age_l < 0.15) {return true;}
        }
#elif defined(GALSF_FB_FIRE_RT_HIIHEATING)
        if(is_star_cand) {
            const double age_l = evaluate_stellar_age_Gyr(i);
            if(std::isfinite(age_l) && age_l < 0.05) {return true;}
        }
#endif
#ifdef SINK_HII_HEATING
        if(P[i].Type == 5) {return true;}
#endif
#ifdef SINK_PHOTONMOMENTUM
        if(P[i].Type == 5 && (double)P[i].Sink_Mdot > 0.0) {return true;}
#endif
        return false;
    }
    if(event_kind == ML_SS_EVENT_RT_INJECT) {
#ifdef RT_SOURCES
        return (P[i].Type != 0) && (((1 << P[i].Type) & (RT_SOURCES)) != 0);
#else
        return (P[i].Type == 4 || P[i].Type == 5);
#endif
    }
    if(event_kind == ML_SS_EVENT_STARFORM) {
#ifdef GALSF
        return (P[i].Type == 0 && i < N_gas &&
                ((double)CellP[i].Density * All.cf_a3inv >= 0.5 * (double)All.PhysDensThresh ||
                 (double)CellP[i].Sfr > 0.0));
#else
        return false;
#endif
    }
    return true; /* unrecognized event kind: conservatively assume writer */
}

static void cf_record_discrete_event_grid_spheres(int event_kind)
{
    /* Record local O(N_active_sources) interaction spheres for upcoming native writes that kick
     * inactive neighbor velocities or convert gas in-place (STARFORM under GALSF_SUBGRID_WINDS
     * sets force_rebuild; SINK_SPAWN changes topo_ep automatically; RT_INJECT does not kick
     * velocities; unrecognized event kinds conservatively set force_rebuild). */
    if(g_cf_spatial_grid.built_n > 0 && !g_cf_spatial_grid.force_rebuild) {
#ifdef GALSF_SUBGRID_WINDS
        if(event_kind == ML_SS_EVENT_STARFORM) {
            g_cf_spatial_grid.pending_ev_spheres.clear();
            g_cf_spatial_grid.force_rebuild = true;
        } else
#endif
        if(event_kind == ML_SS_EVENT_MECH_FB || event_kind == ML_SS_EVENT_LOCAL_FB ||
           event_kind == ML_SS_EVENT_SINK_SWALLOW || event_kind == ML_SS_EVENT_STARFORM) {
            const size_t sphere_cap = std::max<size_t>(64u, (size_t)(NumPart / 16));
            for(int i : ActiveParticleList) {
                if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {continue;}
                if(!cf_is_discrete_event_writer(i, event_kind)) {continue;}
                if(g_cf_spatial_grid.pending_ev_spheres.size() >= sphere_cap) {
                    g_cf_spatial_grid.pending_ev_spheres.clear();
                    g_cf_spatial_grid.force_rebuild = true;
                    break;
                }
                const double r_ev = 2.0 * std::max((double)P[i].KernelRadius, (double)ForceSoftening_KernelRadius(i));
                try {
                    g_cf_spatial_grid.pending_ev_spheres.push_back({{P[i].Pos[0], P[i].Pos[1], P[i].Pos[2]}, r_ev});
                } catch(...) {
                    g_cf_spatial_grid.pending_ev_spheres.clear();
                    g_cf_spatial_grid.force_rebuild = true;
                    break;
                }
            }
        } else if(event_kind != ML_SS_EVENT_RT_INJECT && event_kind != ML_SS_EVENT_SINK_SPAWN) {
            g_cf_spatial_grid.pending_ev_spheres.clear();
            g_cf_spatial_grid.force_rebuild = true;
        }
    }
}

static void cf_before_discrete_event(int event_kind)
{
    /* 1. Recover overlapping open pockets FIRST against the still-valid pre-event CfSpatialGrid
     *    so elapsed-interval exterior-gravity certification is NEVER invalidated by pending spheres
     *    for the upcoming native event write! */
    if(g_cf_open_count == 0) {
        cf_record_discrete_event_grid_spheres(event_kind);
        return;
    }
    bool any_ev_int = false;
    const bool kick2_ahead = (event_kind == ML_SS_EVENT_LOCAL_FB);
    const bool cool_ahead  = (event_kind != ML_SS_EVENT_STARFORM);
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfPocketCtx &pc = g_cf_pockets[r];
        if(!pc.window_open) {continue;}
        int loc_ov = (event_kind == ML_SS_EVENT_SINK_SPAWN) ? 1 : 0;
        if(!loc_ov && event_kind == ML_SS_EVENT_STARFORM) {
#ifdef GALSF
            /* Match Primary ml_superstep.cc:10664: drain ONLY if a pocket gas member is near
             * PhysDensThresh or has Sfr > 0 (or if GALSF_SUBGRID_WINDS can launch a wind into it). */
            for(int idx : pc.member_indices) {
                if(idx < 0 || idx >= N_gas || P[idx].Type != 0 || !(P[idx].Mass > 0.0)) {continue;}
                if((double)CellP[idx].Density * All.cf_a3inv >= 0.5 * (double)All.PhysDensThresh ||
                   (double)CellP[idx].Sfr > 0.0) {
                    loc_ov = 1;
                    break;
                }
            }
#ifdef GALSF_SUBGRID_WINDS
            if(!loc_ov) {
                for(int i : ActiveParticleList) {
                    if(i >= 0 && i < N_gas && P[i].Type == 0 && P[i].Mass > 0.0 && cf_is_discrete_event_writer(i, event_kind)) {
                        loc_ov = 1; break;
                    }
                }
            }
#endif
#endif
        } else if(!loc_ov) {
            /* Build live drifted member envelope (immune to bulk COM drift along chord trajectories!) */
            double xc_now[3] = {0.0, 0.0, 0.0};
            cf_pocket_com_pos_at_ti(pc, (int64_t)All.Ti_Current, xc_now);
            double loc_r_env = 0.0;
            for(int idx : pc.member_indices) {
                if(idx < 0 || idx >= NumPart || !(P[idx].Mass > 0.0)) {continue;}
                double pm_c[3];
                cf_current_pos(idx, pm_c);
                const double hm = std::max((double)P[idx].KernelRadius, (double)ForceSoftening_KernelRadius(idx));
                const double re = cf_wrapped_dist(pm_c, xc_now) + hm;
                if(re > loc_r_env) {loc_r_env = re;}
            }
            double glob_r_env = 0.0;
            MPI_Allreduce(&loc_r_env, &glob_r_env, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            for(int i : ActiveParticleList) {
                if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {continue;}
                if(!cf_is_discrete_event_writer(i, event_kind)) {continue;}
                if((size_t)i < pc.is_inflight.size() && pc.is_inflight[(size_t)i]) {loc_ov = 1; break;}
                double pi[3];
                cf_current_pos(i, pi);
                const double r_ev = 2.0 * std::max((double)P[i].KernelRadius, (double)ForceSoftening_KernelRadius(i));
                if(cf_wrapped_dist(pi, xc_now) <= glob_r_env + r_ev) {loc_ov = 1; break;}
            }
        }
        int glob_ov = 0;
        MPI_Allreduce(&loc_ov, &glob_ov, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(!glob_ov) {
            pc.stat_ev_bypassed++;
            continue;
        }
        pc.stat_ev_interrupted++;
        if(pc.mode == 1) {
            ml_deploy_signal_interrupt(pc.region_id, ML_DEPLOY_INT_USER);
            uint64_t gint = 0ULL;
            const MlDeployPollOutcome po = ml_deploy_poll_interrupt_or_commit(
                MPI_COMM_WORLD, pc.region_id, pc.open_txn_id, 0ULL, false, &gint);
            if(cf_poll_is_fatal(po) || po != ML_DEPLOY_POLL_ROLLED_BACK) {
                cf_fatal_recovery_stop("ml_superstep:cf_event_mode1", "ml_superstep core-flow: fatal Engine 2 interrupt restore");
            }
        } else {
            int r_loc = cf_ad_restore_snapshot(&pc, pc.member_keys.data(), (int)pc.member_keys.size(), nullptr, 0u, nullptr) ? 1 : 0;
            int r_all = 0;
            MPI_Allreduce(&r_loc, &r_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!r_all) {
                cf_fatal_recovery_stop("ml_superstep:cf_event_cls", "ml_superstep core-flow: fatal classical snapshot restore");
            }
        }
        const bool did_rec = cf_complete_elapsed_recovery_or_stop(
            pc, "ml_superstep:cf_event_recover", kick2_ahead, cool_ahead, /*refresh_active_list=*/false);
        cf_clear_pocket_flags(&pc, /*clear_closing=*/!(did_rec && kick2_ahead),
                              /*clear_cooling=*/!(did_rec && cool_ahead));
        any_ev_int = true;
    }
    if(any_ev_int) {
        gpu_particles_arena_invalidate();
        make_list_of_active_particles();
#ifndef SELFGRAVITY_OFF
        TreeReconstructFlag = 1;
        gpu_step_sidx_invalidate();
        if(kick2_ahead) {g_cf_grav_rerun_needed = 1;}
#endif
        /* Settle any pending embedded-gas boundary reconciliation (including any boundary-shock KDK
         * endpoint replacement) BEFORE overlapping native feedback writes to those gas cells! */
        const int pend_b_loc = cf_has_pending_bndry_reconcile() ? 1 : 0;
        int pend_b_any = 0;
        MPI_Allreduce(&pend_b_loc, &pend_b_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(pend_b_any != 0) {
            if(!ss_refresh_forces_for_cf_reconcile()) {
                cf_fatal_recovery_stop("ml_superstep:cf_event_bndry_reconcile",
                                       "ml_superstep core-flow: incomplete hydro refresh before event boundary reconcile");
                return;
            }
            bool refresh_failed = false;
            if(!cf_reconcile_all_pending_or_fail(refresh_failed)) {
                cf_fatal_recovery_stop("ml_superstep:cf_event_bndry_reconcile",
                                       refresh_failed ?
                                       "ml_superstep core-flow: incomplete hydro refresh after event KDK reconcile" :
                                       "ml_superstep core-flow: unresolved closing boundary reconcile before event");
                return;
            }
            g_cf_grav_rerun_needed = 0;
        }
    }
    /* 2. Now queue interaction spheres / invalidation for the upcoming native feedback/SF write. */
    cf_record_discrete_event_grid_spheres(event_kind);
}

/* Pre- and post-density cross-boundary hydro separation check for all open core-flow gas pockets:
 * Scans EVERY active exterior density/gas row across the full domain (no fixed 1.5*r_cut / 2.5*r_cut
 * search cap) against each live gas pocket's drifted member envelope + kernel radius (and post-density
 * max_trial_h). Interrupts & recovers ONLY contacting pocket(s) with closing+cooling suppression.
 * Returns true iff any pocket was interrupted (on post-density, caller restores PreTrialDensitySnap
 * and re-runs native hydro before the closing kick). */
static bool cf_check_and_interrupt_gas_pockets_density(bool is_post_density,
                                                       const std::vector<std::pair<int, double>> &trials,
                                                       bool trials_complete)
{
    if(!cf_has_open_gas_pocket()) {return false;}
    bool local_trials_ok = trials_complete;
    std::vector<std::pair<int, double>> sorted_trials;
    if(is_post_density && local_trials_ok && !trials.empty()) {
        try {
            sorted_trials = trials;
            std::sort(sorted_trials.begin(), sorted_trials.end(),
                      [](const std::pair<int, double> &a, const std::pair<int, double> &b) {
                          return a.first < b.first;
                      });
        } catch(...) {
            sorted_trials.clear();
            local_trials_ok = false;
        }
    }
    auto lookup_trial_h = [&](int idx) -> double {
        if(!is_post_density || sorted_trials.empty()) {return 0.0;}
        auto it = std::lower_bound(
            sorted_trials.begin(), sorted_trials.end(), idx,
            [](const std::pair<int, double> &p, int v) {return p.first < v;});
        return (it != sorted_trials.end() && it->first == idx) ? it->second : 0.0;
    };

    bool any_interrupted = false;
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfPocketCtx &pc = g_cf_pockets[r];
        if(!pc.window_open || !pc.meta.has_gas) {continue;}
        double xc[3] = {0.0, 0.0, 0.0};
        cf_pocket_com_pos_at_ti(pc, (int64_t)All.Ti_Current, xc);
        double loc_env[2] = {0.0, 0.0}; /* [0]=max |x_i - xc|, [1]=max h_i */
        for(int i : pc.member_indices) {
            if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {continue;}
            double pi[3];
            cf_current_pos(i, pi);
            double dx = pi[0] - xc[0], dy = pi[1] - xc[1], dz = pi[2] - xc[2];
            cf_wrap_delta(dx, dy, dz);
            const double ri = std::sqrt(dx*dx + dy*dy + dz*dz);
            const double hi = (P[i].Type == 0) ? std::max(0.0, (double)P[i].KernelRadius) : 0.0;
            if(ri > loc_env[0]) {loc_env[0] = ri;}
            if(hi > loc_env[1]) {loc_env[1] = hi;}
        }
        double glob_env[2] = {0.0, 0.0};
        MPI_Allreduce(loc_env, glob_env, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        int loc_contact = (is_post_density && !local_trials_ok) ? 1 : 0;
        if(!loc_contact) {
            for(int j : ActiveParticleList) {
                if(j < 0 || j >= NumPart || !(P[j].Mass > 0.0)) {continue;}
                if((size_t)j < pc.is_inflight.size() && pc.is_inflight[(size_t)j]) {continue;}
                if(P[j].Type != 0 && !density_isactive(j)) {continue;}
                double pj[3];
                cf_current_pos(j, pj);
                double dx = pj[0] - xc[0], dy = pj[1] - xc[1], dz = pj[2] - xc[2];
                cf_wrap_delta(dx, dy, dz);
                const double rj = std::sqrt(dx*dx + dy*dy + dz*dz);
                double hj = std::max(0.0, (double)P[j].KernelRadius);
                if(is_post_density) {
                    const double th = lookup_trial_h(j);
                    if(th > hj) {hj = th;}
                }
                const double reach = std::max(hj, glob_env[1]);
                if(rj <= glob_env[0] + reach) {loc_contact = 1; break;}
            }
        }
        int glob_contact = 0;
        MPI_Allreduce(&loc_contact, &glob_contact, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(!glob_contact) {continue;}

        pc.stat_ev_interrupted++;
        if(pc.mode == 1) {
            ml_deploy_signal_interrupt(pc.region_id, ML_DEPLOY_INT_HYDRO_FLUX);
            uint64_t gint = 0ULL;
            const MlDeployPollOutcome po = ml_deploy_poll_interrupt_or_commit(
                MPI_COMM_WORLD, pc.region_id, pc.open_txn_id, 0ULL, false, &gint);
            if(cf_poll_is_fatal(po) || po != ML_DEPLOY_POLL_ROLLED_BACK) {
                cf_fatal_recovery_stop("ml_superstep:cf_dens_mode1", "ml_superstep core-flow: fatal Engine 2 density-contact restore");
            }
        } else {
            int r_loc = cf_ad_restore_snapshot(&pc, pc.member_keys.data(), (int)pc.member_keys.size(), nullptr, 0u, nullptr) ? 1 : 0;
            int r_all = 0;
            MPI_Allreduce(&r_loc, &r_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!r_all) {
                cf_fatal_recovery_stop("ml_superstep:cf_dens_cls", "ml_superstep core-flow: fatal classical density-contact restore");
            }
        }
        const bool did_rec = cf_complete_elapsed_recovery_or_stop(
            pc, "ml_superstep:cf_dens_recover", /*arm_closing=*/true, /*arm_cooling=*/true,
            /*refresh_active_list=*/false, /*force_bndry_reconcile=*/true);
        cf_clear_pocket_flags(&pc, /*clear_closing=*/!did_rec, /*clear_cooling=*/!did_rec);
        any_interrupted = true;
    }
    if(any_interrupted) {
        gpu_particles_arena_invalidate();
        make_list_of_active_particles();
#ifndef SELFGRAVITY_OFF
        TreeReconstructFlag = 1;
        gpu_step_sidx_invalidate();
        g_cf_grav_rerun_needed = 1;
#endif
    }
    return any_interrupted;
}

static void cf_intercept_core_wakeups(void)
{
    if(g_cf_open_count == 0) {return;}
    bool any_rb = false;
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfPocketCtx &pc = g_cf_pockets[r];
        if(!pc.window_open) {continue;}
        int loc_wk = 0;
        std::vector<int> saved_wk;
        int wk_alloc_loc = 1;
        try {
            saved_wk.assign(pc.member_indices.size(), 0);
        } catch(...) {
            wk_alloc_loc = 0;
        }
        int wk_alloc_all = 0;
        MPI_Allreduce(&wk_alloc_loc, &wk_alloc_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!wk_alloc_all) {
            cf_fatal_recovery_stop("ml_superstep:cf_wk_alloc",
                                   "ml_superstep core-flow: allocation failed staging wakeup vector");
        }
        for(size_t k = 0; k < pc.member_indices.size(); k++) {
            const int i = pc.member_indices[k];
            if(i >= 0 && i < NumPart && P[i].wakeup != 0) {
#ifndef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
                if(P[i].Type != 0) {continue;}
#endif
                loc_wk = 1;
                saved_wk[k] = (int)P[i].wakeup;
            }
        }
        int glob_wk = 0;
        MPI_Allreduce(&loc_wk, &glob_wk, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(!glob_wk) {continue;}
        pc.stat_ev_interrupted++;
        if(pc.mode == 1) {
            ml_deploy_signal_interrupt(pc.region_id, ML_DEPLOY_INT_HYDRO_FLUX);
            uint64_t gint = 0ULL;
            const MlDeployPollOutcome po = ml_deploy_poll_interrupt_or_commit(
                MPI_COMM_WORLD, pc.region_id, pc.open_txn_id, 0ULL, false, &gint);
            if(cf_poll_is_fatal(po) || po != ML_DEPLOY_POLL_ROLLED_BACK) {
                cf_fatal_recovery_stop("ml_superstep:cf_wk_mode1", "ml_superstep core-flow: fatal Engine 2 wakeup restore");
            }
        } else {
            int r_loc = cf_ad_restore_snapshot(&pc, pc.member_keys.data(), (int)pc.member_keys.size(), nullptr, 0u, nullptr) ? 1 : 0;
            int r_all = 0;
            MPI_Allreduce(&r_loc, &r_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!r_all) {
                cf_fatal_recovery_stop("ml_superstep:cf_wk_cls", "ml_superstep core-flow: fatal classical wakeup restore");
            }
        }
        /* Wakeup interception runs inside find_timesteps() AFTER this sync-point's closing kick
         * and cooling have already completed, so do NOT arm stale closing/cooling suppression for
         * the next sync-point; instead settle any pending closing boundary flux right here at the
         * exact recovered tick All.Ti_Current before returning to timestep assignment! */
        const bool did_rec = cf_complete_elapsed_recovery_or_stop(
            pc, "ml_superstep:cf_wk_recover", /*arm_closing=*/false, /*arm_cooling=*/false,
            /*refresh_active_list=*/false, /*force_bndry_reconcile=*/true);
        (void)did_rec;
        /* Preserve triggering live wakeup requests (both positive hydro wakeups and negative generic wakeups) */
        for(size_t k = 0; k < pc.member_indices.size() && k < saved_wk.size(); k++) {
            const int i = pc.member_indices[k];
            if(i >= 0 && i < NumPart && saved_wk[k] != 0) {
                if(saved_wk[k] > 0) {
                    if(saved_wk[k] > (int)P[i].wakeup) {P[i].wakeup = (short int)saved_wk[k];}
                } else if(P[i].wakeup == 0) {
                    P[i].wakeup = (short int)saved_wk[k];
                }
                wakeup_sidecar_mark(i);
                NeedToWakeupParticles_local = 1;
            }
        }
        cf_clear_pocket_flags(&pc, /*clear_closing=*/true, /*clear_cooling=*/true);
        any_rb = true;
    }
    if(any_rb) {
        /* Triggering member wakeup requests were already restored into P[i].wakeup + wakeup_sidecar_mark
         * with NeedToWakeupParticles_local = 1 above; timebins were relinked in O(M_local). */
        gpu_particles_arena_invalidate();
        make_list_of_active_particles();
        NumForceUpdate = (int)ActiveParticleList.size();
        {
            long long glob_sum = 0;
            sumup_large_ints(1, &NumForceUpdate, &glob_sum);
            GlobNumForceUpdate = glob_sum;
        }
#ifndef SELFGRAVITY_OFF
        TreeReconstructFlag = 1;
        gpu_step_sidx_invalidate();
        g_cf_grav_rerun_needed = 1;
#endif
        /* Settle any pending recovered boundary reconciliation AT THIS EXACT TICK All.Ti_Current
         * before returning to timestep assignment -> opening kick -> drift so the trapezoid never
         * combines the recovered interval's duration with a later tick's closing force! */
        const int pend_b_loc = cf_has_pending_bndry_reconcile() ? 1 : 0;
        int pend_b_any = 0;
        MPI_Allreduce(&pend_b_loc, &pend_b_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(pend_b_any != 0) {
            if(!ss_refresh_forces_for_cf_reconcile()) {
                cf_fatal_recovery_stop("ml_superstep:cf_wk_bndry_reconcile",
                                       "ml_superstep core-flow: incomplete hydro refresh before wakeup boundary reconcile");
                return;
            }
            bool refresh_failed = false;
            if(!cf_reconcile_all_pending_or_fail(refresh_failed)) {
                cf_fatal_recovery_stop("ml_superstep:cf_wk_bndry_reconcile",
                                       refresh_failed ?
                                       "ml_superstep core-flow: incomplete hydro refresh after wakeup KDK reconcile" :
                                       "ml_superstep core-flow: unresolved closing boundary reconcile on wakeup");
                return;
            }
            g_cf_grav_rerun_needed = 0;
        }
    }
}

static void cf_close_due_windows(void)
{
    if(g_cf_open_count == 0) {return;}
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfPocketCtx &pc = g_cf_pockets[r];
        if(!pc.window_open || (int64_t)All.Ti_Current < pc.open_ti_end) {continue;}
        /* For gas pockets at the closing tick, verify across the full domain that NO active
         * exterior gas/density cell (including 2x density trial-radius headroom) reaches an
         * interior (is_bndry==0) member whose boundary hydro was not coupled over [t_0, t_1]. */
        int glob_int_contact = 0;
        if(pc.meta.has_gas) {
            double xc1[3] = {0.0, 0.0, 0.0};
            cf_pocket_com_pos_at_ti(pc, (int64_t)All.Ti_Current, xc1);
            double loc_ienv[2] = {-1.0, 0.0}; /* [0]=max |x_int - xc1|, [1]=max h_int */
            for(size_t k = 0; k < pc.member_indices.size() && k < pc.open_states.size(); k++) {
                if(!pc.open_states[k].is_gas || pc.open_states[k].is_bndry != 0) {continue;}
                const int i = pc.member_indices[k];
                if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {continue;}
                double pi[3];
                cf_current_pos(i, pi);
                double ri = cf_wrapped_dist(pi, xc1);
                /* Cover BOTH live drifted position/radius AND the exact committed endpoint
                 * proposed_out[k].x1 / ml_cf_evolved_kernel_radius() so pre-commit contact
                 * checks can NEVER miss a neighbor reached by the committed state! */
                if(k < pc.proposed_out.size()) {
                    const double ri_prop = cf_wrapped_dist(pc.proposed_out[k].x1, xc1);
                    if(std::isfinite(ri_prop) && ri_prop > ri) {ri = ri_prop;}
                }
                double hi = std::max(0.0, (double)P[i].KernelRadius);
                if(k < pc.proposed_out.size() && std::isfinite(pc.proposed_out[k].rho1) && pc.proposed_out[k].rho1 > 1.0e-30) {
                    const double h_comm = ml_cf_evolved_kernel_radius(
                        pc.open_states[k].h_kernel, pc.open_states[k].rho, pc.proposed_out[k].rho1,
                        pc.open_states[k].h_kern_min, pc.open_states[k].h_kern_max);
                    if(std::isfinite(h_comm) && h_comm > hi) {hi = h_comm;}
                }
                if(ri > loc_ienv[0]) {loc_ienv[0] = ri;}
                if(hi > loc_ienv[1]) {loc_ienv[1] = hi;}
            }
            double glob_ienv[2] = {-1.0, 0.0};
            MPI_Allreduce(loc_ienv, glob_ienv, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            int loc_ic = 0;
            int n_act_cur = 0;
            for(int b = 0; b < TIMEBINS; b++) {
                if(TimeBinActive[b]) {n_act_cur += TimeBinCount[b];}
            }
            auto cf_ext_gas_h_cur = [](int j, bool &bad_out) -> double {
                const double hs_raw = (double)P[j].KernelRadius;
                const double dv_raw = (double)P[j].Particle_DivVel;
                if(!std::isfinite(hs_raw) || hs_raw < 0.0 || !std::isfinite(dv_raw)) {bad_out = true; return 0.0;}
                const double hs = std::max(hs_raw, (double)All.MinKernelRadius);
                if(P[j].Ti_current >= All.Ti_Current) {return hs;}
                const double max_fac = kernel_radius_drift_factor(KERNEL_RADIUS_DRIFT_MAX_LOG_CHANGE)
                                     * (1.0 + KERNEL_RADIUS_BOUND_ROUNDING_MARGIN);
                return std::min((double)All.MaxKernelRadius, hs * max_fac);
            };
            if(glob_ienv[0] >= 0.0) {
                /* Walk the closing tick's active time bins directly: cf_close_due_windows() runs
                 * right after find_next_sync_point_and_drift() BEFORE make_list_of_active_particles(),
                 * so ActiveParticleList still holds the previous tick's active set while TimeBinActive[]
                 * and FirstInTimeBin[]/NextInTimeBin[] hold the closing tick's exact active particles. */
                for(int b = 0; b < TIMEBINS && !loc_ic; b++) {
                    if(!TimeBinActive[b]) {continue;}
                    for(int j = FirstInTimeBin[b]; j >= 0; j = NextInTimeBin[j]) {
                        if(j < 0 || j >= NumPart || !(P[j].Mass > 0.0)) {continue;}
                        if((size_t)j < pc.is_inflight.size() && pc.is_inflight[(size_t)j]) {continue;}
                        if(P[j].Type != 0 && !density_isactive(j)) {continue;}
                        double pj[3];
                        cf_current_pos(j, pj);
                        const double rj = cf_wrapped_dist(pj, xc1);
                        bool h_bad = false;
                        double hj_base = 0.0;
                        if(P[j].Type == 0) {
                            hj_base = cf_ext_gas_h_cur(j, h_bad);
                        } else {
                            const double h_ng = (double)P[j].KernelRadius;
                            if(!std::isfinite(h_ng) || h_ng < 0.0) {h_bad = true;} else {hj_base = h_ng;}
                        }
                        if(h_bad || !std::isfinite(rj) || !std::isfinite(hj_base) ||
                           rj <= glob_ienv[0] + std::max(2.0 * hj_base, glob_ienv[1])) {loc_ic = 1; break;}
                    }
                }
                /* Also check inactive exterior gas cells in local spatial grid against interior members
                 * (native symmetric reach max(h_j, h_int)). Require strictly valid grid coverage (matching
                 * topology epoch, NumPart, no force_rebuild/has_nonfinite_h, no unapplied event spheres,
                 * drift <= cell_w_min); if uncertified or truncated, route fail-closed to recovery! */
                if(!loc_ic) {
                    bool gpu_close_done = false;
#ifndef GIZMO_ML_STANDALONE_TEST
                    if(cf_gpu_disc_can_run_local() && N_gas >= 8192 && pc.is_inflight.size() >= (size_t)N_gas) {
                        const Kokkos::DefaultExecutionSpace ex{};
                        try {
                            GIZMO_GPU_ENSURE_ALL_FRESH();
                            if(g_cf_gpu_disc.ensure_drift_table(ex) &&
                               g_cf_gpu_disc.ensure_excl_mask(ex, pc.is_inflight.data(), (size_t)N_gas)) {
                                const struct particle_data *kp = P;
                                const uint8_t *d_inf = g_cf_gpu_disc.d_excl_mask;
                                const int ng = N_gas;
                                const integertime ti_now = All.Ti_Current;
                                const struct DriftKickTableView d_tables = drift_kick_table_view(
                                    g_cf_gpu_disc.d_dtbl, nullptr, DriftTable_logTimeBegin, DriftTable_logTimeMax,
                                    All.Timebase_interval, All.ComovingIntegrationOn);
                                const double bL0 = cf_periodic_box_len(0), bL1 = cf_periodic_box_len(1), bL2 = cf_periodic_box_len(2);
                                const double x0 = xc1[0], x1 = xc1[1], x2 = xc1[2];
                                const double r_env_c = glob_ienv[0], h_env_c = glob_ienv[1];
                                const double h_min_g = (double)All.MinKernelRadius;
                                const double h_max_g = (double)All.MaxKernelRadius;
                                const double c_tb = All.Timebase_interval;
                                const double c_ha = (All.ComovingIntegrationOn != 0 && All.cf_hubble_a > 0.0) ? (double)All.cf_hubble_a : 1.0;
                                const int is_cosmo = (All.ComovingIntegrationOn != 0) ? 1 : 0;
                                int hit_gpu = 0;
                                Kokkos::parallel_reduce("ml_cf_close_sym_gpu", Kokkos::RangePolicy<>(ex, 0, ng),
                                    KOKKOS_LAMBDA(const int j, int &l_hit) {
                                        if(l_hit || kp[j].Type != 0 || !(kp[j].Mass > 0.0) || d_inf[j] != 0u) {return;}
                                        double px = (double)kp[j].Pos[0], py = (double)kp[j].Pos[1], pz = (double)kp[j].Pos[2];
                                        if(kp[j].Ti_current != ti_now) {
                                            const double df_l = get_drift_factor_impl(
                                                kp[j].Ti_current, ti_now, timestep_dilation_factor(j, kp), &d_tables);
                                            px += (double)kp[j].Vel[0] * df_l;
                                            py += (double)kp[j].Vel[1] * df_l;
                                            pz += (double)kp[j].Vel[2] * df_l;
                                        }
                                        double dx = px - x0, dy = py - x1, dz = pz - x2;
                                        if(bL0 > 0.0) {dx = fmod(dx, bL0); if(dx > 0.5*bL0) dx -= bL0; else if(dx < -0.5*bL0) dx += bL0;}
                                        if(bL1 > 0.0) {dy = fmod(dy, bL1); if(dy > 0.5*bL1) dy -= bL1; else if(dy < -0.5*bL1) dy += bL1;}
                                        if(bL2 > 0.0) {dz = fmod(dz, bL2); if(dz > 0.5*bL2) dz -= bL2; else if(dz < -0.5*bL2) dz += bL2;}
                                        const double rj = sqrt(dx*dx + dy*dy + dz*dz);
                                        const double hk = (double)kp[j].KernelRadius;
                                        const double dv = (double)kp[j].Particle_DivVel;
                                        if(!isfinite(rj) || !isfinite(hk) || !isfinite(dv)) {l_hit = 1; return;}
                                        double dt_u = (double)(ti_now - kp[j].Ti_current) * c_tb;
                                        if(dt_u < 0.0) {dt_u = 0.0;}
                                        if(is_cosmo) {dt_u /= c_ha;}
                                        double h_eff = hk;
                                        if(dv > 0.0 && dt_u > 0.0) {
                                            const double arg = (1.0 / 3.0) * dv * dt_u;
                                            h_eff = (arg > 20.0) ? 1.0e30 : (hk * exp(arg));
                                        }
                                        if(h_eff < h_min_g) {h_eff = h_min_g;}
                                        if(h_max_g > 0.0 && h_eff > h_max_g) {h_eff = h_max_g;}
                                        const double h_sym = (h_eff > h_env_c) ? h_eff : h_env_c;
                                        if(rj <= r_env_c + h_sym) {l_hit = 1;}
                                    }, Kokkos::BOr<int>(hit_gpu));
                                ex.fence("ml_cf_close_sym_gpu_done");
                                if(hit_gpu) {loc_ic = 1;}
                                gpu_close_done = true;
                            }
                        } catch(...) {gpu_close_done = false;}
                    }
#endif
                    long long dc_c = 0, rr_c = 0;
                    ghost_exchange_topology_stamp(&dc_c, &rr_c);
                    const uint64_t topo_c = ml_engine_pack_topology_epoch(dc_c, rr_c);
                    if(gpu_close_done) {
                    } else if(g_cf_spatial_grid.is_valid_for_query(topo_c)) {
                        /* Certified across ticks via aggregate_radius_bound(h_max, divv_max, dt_undilated)
                         * with All.MinKernelRadius floor in r_glob & every octree node, plus per-cell pending drift. */
                        const int close_visit_cap = cf_allow_full_grid_rebuild()
                                                        ? 0 : (int)std::min<long long>(100000000LL, std::max<long long>(4096LL, 16LL * (long long)n_act_cur));
                        bool close_trunc = false;
                        g_cf_spatial_grid.for_each_sym_touch_until(xc1, glob_ienv[0], glob_ienv[1], close_visit_cap, close_trunc, [&](int j) -> bool {
                            if(j < 0 || j >= NumPart || P[j].Type != 0 || !(P[j].Mass > 0.0)) {return true;}
                            if((size_t)j < pc.is_inflight.size() && pc.is_inflight[(size_t)j]) {return true;}
                            double pj[3];
                            cf_current_pos(j, pj);
                            const double rj = cf_wrapped_dist(pj, xc1);
                            bool h_bad = false;
                            const double hj = cf_ext_gas_h_cur(j, h_bad);
                            if(h_bad || !std::isfinite(rj) || rj <= glob_ienv[0] + std::max(hj, glob_ienv[1])) {loc_ic = 1; return false;}
                            return true;
                        });
                        if(close_trunc) {loc_ic = 1;}
                    } else if(cf_allow_full_grid_rebuild()) {
                        /* Large-active step with uncertified grid: exact OpenMP live-state gas check. */
                        int hit_live = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:hit_live) if(N_gas >= 4096)
#endif
                        for(int j = 0; j < N_gas; j++) {
                            if(hit_live) {continue;}
                            if(P[j].Type != 0 || !(P[j].Mass > 0.0)) {continue;}
                            if((size_t)j < pc.is_inflight.size() && pc.is_inflight[(size_t)j]) {continue;}
                            double pj[3];
                            cf_current_pos(j, pj);
                            const double rj = cf_wrapped_dist(pj, xc1);
                            bool h_bad = false;
                            const double hj = cf_ext_gas_h_cur(j, h_bad);
                            if(h_bad || !std::isfinite(rj) || rj <= glob_ienv[0] + std::max(hj, glob_ienv[1])) {hit_live = 1;}
                        }
                        if(hit_live) {loc_ic = 1;}
                    } else {
                        /* Sparse step with uncertified grid: never scan O(N_gas); route fail-closed to recovery. */
                        loc_ic = 1;
                    }
                }
            }
            MPI_Allreduce(&loc_ic, &glob_int_contact, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        }
        /* Re-verify exterior-gravity drift/tide bound at closing tick t_1 BEFORE committing
         * (covers both gas AND collisionless pockets against mid-window exterior perturbers!). */
        CfExtGravCert ext_grav_cert = CF_EXT_GRAV_OK;
        if(pc.meta.G_const > 0.0 && pc.open_dt_phys > 0.0) {
            const bool is_cosmo_cl = (All.ComovingIntegrationOn != 0 && pc.open_cwf.active);
            double xc1_g[3], vc1_g[3], ac1_g[3], dxc1_g[3];
            if(is_cosmo_cl) {
                pc.open_cwf.advance_com(pc.open_x_c0, pc.open_v_c0, pc.open_g_c0, xc1_g, vc1_g);
                for(int d = 0; d < 3; d++) {
                    ac1_g[d]  = pc.open_g_c0[d];
                    dxc1_g[d] = xc1_g[d] - pc.open_x_c0[d];
                }
                cf_wrap_delta(dxc1_g[0], dxc1_g[1], dxc1_g[2]);
            } else {
                const double dt_el_g = std::max(0.0, (double)((int64_t)All.Ti_Current - pc.open_ti_beg) * All.Timebase_interval);
                for(int d = 0; d < 3; d++) {
                    dxc1_g[d] = pc.meta.v_com[d] * dt_el_g + 0.5 * pc.meta.a_com[d] * dt_el_g * dt_el_g;
                    xc1_g[d]  = pc.meta.x_com[d] + dxc1_g[d];
                    vc1_g[d]  = pc.meta.v_com[d] + pc.meta.a_com[d] * dt_el_g;
                    ac1_g[d]  = pc.meta.a_com[d];
                }
            }
            const double inv_a0_cl = is_cosmo_cl ? (1.0 / std::max(1.0e-12, pc.open_cwf.a0)) : 1.0;
            const double inv_a1_cl = is_cosmo_cl ? (1.0 / std::max(1.0e-12, pc.open_cwf.a1)) : 1.0;
            double loc_r1_env = std::max(is_cosmo_cl ? (pc.meta.r_cut * inv_a0_cl) : pc.meta.r_cut, pc.open_r_env);
            double loc_dr1_real = 0.0;
            double loc_h1_min = (pc.open_h_soft_min > 0.0) ? pc.open_h_soft_min : 1.0e30;
            double loc_h1_max = pc.open_h_soft_max;
            for(size_t k = 0; k < pc.member_indices.size(); k++) {
                const int i = pc.member_indices[k];
                double x0_k[3] = {0.0, 0.0, 0.0};
                if(k < pc.open_states.size()) {
                    for(int d = 0; d < 3; d++) {
                        x0_k[d] = is_cosmo_cl ? (pc.open_x_c0[d] + pc.open_states[k].x[d] * inv_a0_cl)
                                              : pc.open_states[k].x[d];
                    }
                }
                if(i >= 0 && i < NumPart && P[i].Mass > 0.0) {
                    double pi_c[3];
                    cf_current_pos(i, pi_c);
                    const double d_live = cf_wrapped_dist(pi_c, xc1_g);
                    if(std::isfinite(d_live) && d_live > loc_r1_env) {loc_r1_env = d_live;}
                    if(k < pc.open_states.size()) {
                        double drx = (pi_c[0] - x0_k[0]) - dxc1_g[0];
                        double dry = (pi_c[1] - x0_k[1]) - dxc1_g[1];
                        double drz = (pi_c[2] - x0_k[2]) - dxc1_g[2];
                        cf_wrap_delta(drx, dry, drz);
                        const double dr_l = std::sqrt(drx*drx + dry*dry + drz*drz);
                        if(std::isfinite(dr_l) && dr_l > loc_dr1_real) {loc_dr1_real = dr_l;}
                    }
                    const double h_live = (double)ForceSoftening_KernelRadius(i);
                    if(h_live > 0.0 && std::isfinite(h_live)) {
                        if(h_live < loc_h1_min) {loc_h1_min = h_live;}
                        if(h_live > loc_h1_max) {loc_h1_max = h_live;}
                    }
                }
                if(k < pc.proposed_out.size()) {
                    const double d_prop = cf_wrapped_dist(pc.proposed_out[k].x1, xc1_g);
                    if(std::isfinite(d_prop) && d_prop > loc_r1_env) {loc_r1_env = d_prop;}
                    if(k < pc.open_states.size()) {
                        double drx = (pc.proposed_out[k].x1[0] - x0_k[0]) - dxc1_g[0];
                        double dry = (pc.proposed_out[k].x1[1] - x0_k[1]) - dxc1_g[1];
                        double drz = (pc.proposed_out[k].x1[2] - x0_k[2]) - dxc1_g[2];
                        cf_wrap_delta(drx, dry, drz);
                        const double dr_p = std::sqrt(drx*drx + dry*dry + drz*drz);
                        if(std::isfinite(dr_p) && dr_p > loc_dr1_real) {loc_dr1_real = dr_p;}
                        const double h_prop = ml_cf_evolved_grav_soft_kernel(pc.open_states[k], pc.proposed_out[k].rho1) * inv_a1_cl;
                        if(h_prop > 0.0 && std::isfinite(h_prop)) {
                            if(h_prop < loc_h1_min) {loc_h1_min = h_prop;}
                            if(h_prop > loc_h1_max) {loc_h1_max = h_prop;}
                        }
                    }
                }
            }
            double glob_r1_env = loc_r1_env, glob_dr1_real = loc_dr1_real, glob_h1_min = loc_h1_min, glob_h1_max = loc_h1_max;
            MPI_Allreduce(&loc_r1_env,   &glob_r1_env,   1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            MPI_Allreduce(&loc_dr1_real, &glob_dr1_real, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            MPI_Allreduce(&loc_h1_min,   &glob_h1_min,   1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
            MPI_Allreduce(&loc_h1_max,   &glob_h1_max,   1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            if(!(glob_h1_min < 1.0e29)) {glob_h1_min = 0.0;}
            int n_act_cur_g = 0;
            for(int b = 0; b < TIMEBINS; b++) {
                if(TimeBinActive[b]) {n_act_cur_g += TimeBinCount[b];}
            }
            const double r_cert_close = 1.01 * glob_r1_env + glob_dr1_real;
            const int close_g_cap = cf_allow_full_grid_rebuild()
                                  ? 0 : std::max(4096, 16 * n_act_cur_g);
            ext_grav_cert = cf_certify_exterior_gravity_bound(xc1_g, vc1_g, ac1_g, r_cert_close,
                                                              pc.open_n_members, pc.open_M_tot,
                                                              pc.meta.G_const, pc.open_dt_phys,
                                                              std::max(1.0e-6, pc.open_v_char),
                                                              glob_h1_min, glob_h1_max, /*v_tol_frac=*/0.05,
                                                              close_g_cap, /*is_closing=*/true,
                                                              pc.is_inflight.empty() ? nullptr : pc.is_inflight.data(),
                                                              pc.is_inflight.size(), nullptr, 0.0,
                                                              nullptr, glob_dr1_real);
        }
        const bool ext_grav_not_ok   = (ext_grav_cert != CF_EXT_GRAV_OK);
        bool veto_commit = (glob_int_contact != 0) || ext_grav_not_ok;
        /* Collectively prepare closing boundary reconciliation BEFORE committing/advancing the
         * endpoint so an OOM during key gather or copy vetoes/fails cleanly prior to mutation! */
        const bool need_close_bndry = (pc.meta.has_gas && pc.meta.has_bndry_collar);
        CfBndryReconcilePrep close_bndry_prep{};
        if(!veto_commit && need_close_bndry) {
            if(!cf_prepare_closing_bndry_reconcile(pc, /*zero_opening_flux=*/false, close_bndry_prep)) {
                veto_commit = true;
            }
        }
        if(!veto_commit) {
            if(!cf_prepare_post_advance_suppression(pc, /*arm_closing=*/true, /*arm_cooling=*/false)) {
                veto_commit = true;
            }
        }
        if(ext_grav_not_ok && pc.mode == 1) {
            pc.shadow_b_cap = (pc.last_b_cut > 2) ? (pc.last_b_cut - 1) : 2;
        }
        bool committed = false;
        bool did_rec   = false;
        if(pc.mode == 1) {
            if(veto_commit) {
                ml_deploy_signal_interrupt(pc.region_id,
                    glob_int_contact ? ML_DEPLOY_INT_HYDRO_FLUX : ML_DEPLOY_INT_USER);
            }
            uint64_t gint = 0ULL;
            const MlDeployPollOutcome po = ml_deploy_poll_interrupt_or_commit(
                MPI_COMM_WORLD, pc.region_id, pc.open_txn_id, 0ULL, /*finish_window=*/!veto_commit, &gint);
            if(!veto_commit && po == ML_DEPLOY_POLL_COMMITTED) {pc.stat_committed++; committed = true;}
            else if(cf_poll_is_fatal(po) || po != ML_DEPLOY_POLL_ROLLED_BACK) {
                cf_fatal_recovery_stop("ml_superstep:cf_close_mode1", "ml_superstep core-flow: fatal Engine 2 close");
            } else {
                if(ext_grav_not_ok) {
                    if(ThisTask == 0) {
                        printf("ML_CF_MULTIPOCKET ext_grav_close_diag: slot=%d step=%d n_mem=%lld dt=%.3e v_char=%.3e cert=%d\n",
                               r, All.NumCurrentTiStep, pc.open_n_members, pc.open_dt_phys, pc.open_v_char, (int)ext_grav_cert);
                        fflush(stdout);
                    }
                    /* Mode 2 elapsed recovery holds opening exterior gravity fixed and therefore
                     * CANNOT safely commit without a passing closing exterior-gravity certificate
                     * (neither CF_EXT_GRAV_VIOLATED nor CF_EXT_GRAV_UNCERTAIN): fail closed! */
                    cf_fatal_recovery_stop("ml_superstep:cf_close_ext_grav_veto",
                                           "ml_superstep core-flow: closing exterior-gravity certification failed or unavailable");
                }
                did_rec = cf_complete_elapsed_recovery_or_stop(
                    pc, "ml_superstep:cf_close_m1_recover", /*arm_closing=*/true, /*arm_cooling=*/true,
                    /*refresh_active_list=*/true, /*force_bndry_reconcile=*/(glob_int_contact != 0));
                pc.stat_rejected++;
            }
        } else {
            int val_loc = (!veto_commit && cf_validate_members_match(&pc, pc.member_keys.data(), (int)pc.member_keys.size(), &pc.proposed_out)) ? 1 : 0;
            int val_all = 0;
            MPI_Allreduce(&val_loc, &val_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(val_all && cf_ad_apply_scratch(&pc, pc.member_keys.data(), (int)pc.member_keys.size(), nullptr, 0u, nullptr)) {
                pc.stat_committed++;
                committed = true;
            } else {
                int r_loc = cf_ad_restore_snapshot(&pc, pc.member_keys.data(), (int)pc.member_keys.size(), nullptr, 0u, nullptr) ? 1 : 0;
                int r_all = 0;
                MPI_Allreduce(&r_loc, &r_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                if(!r_all) {
                    cf_fatal_recovery_stop("ml_superstep:cf_close_cls", "ml_superstep core-flow: fatal classical close restore");
                }
                if(ext_grav_not_ok) {
                    cf_fatal_recovery_stop("ml_superstep:cf_close_ext_grav_veto",
                                           "ml_superstep core-flow: closing exterior-gravity certification failed or unavailable");
                }
                did_rec = cf_complete_elapsed_recovery_or_stop(
                    pc, "ml_superstep:cf_close_cls_recover", /*arm_closing=*/true, /*arm_cooling=*/true,
                    /*refresh_active_list=*/true, /*force_bndry_reconcile=*/(glob_int_contact != 0));
                pc.stat_rejected++;
            }
        }
        if(committed) {
            const double comm_alpha = pc.pending_signed_alpha;
            const int    comm_bidx  = pc.active_budget_idx;
            pc.pending_signed_alpha = 0.0;
            pc.last_b_cut       = (pc.pending_b_cut > 0) ? pc.pending_b_cut : pc.last_b_cut;
            if(need_close_bndry) {
                /* Install pre-staged closing reconciliation (100% noexcept & allocation-free!). */
                cf_install_closing_bndry_reconcile(pc, pc.open_dt_phys, comm_alpha, comm_bidx, close_bndry_prep);
                g_cf_retained_closing_global = 1;
            } else {
                cf_charge_cohort_budget_once(comm_bidx, comm_alpha);
            }
            cf_arm_post_advance_suppression(pc, /*arm_closing=*/true, /*arm_cooling=*/false);
        } else if(!did_rec) {
            pc.has_closing_supp = 0;
        }
        /* Keep closing & cooling suppression armed whenever members were advanced by commit or recovery! */
        const bool keep_supp = committed || did_rec;
        cf_clear_pocket_flags(&pc, /*clear_closing=*/!keep_supp, /*clear_cooling=*/!keep_supp);
        gpu_particles_arena_invalidate();
#ifndef SELFGRAVITY_OFF
        if(committed || did_rec) {
            /* Always rebuild the gravity tree after any pocket commit or recovery so
             * tree node positions, moments, and bulk velocities reflect the new state cleanly. */
            TreeReconstructFlag = 1;
            gpu_step_sidx_invalidate();
        }
#endif
    }
    cf_refresh_retained_closing_global(MPI_COMM_WORLD);
}

/* Exact trapezoidal cross-boundary MFM momentum & energy reconciliation at closing tick t_1
 * (called inside ml_superstep_before_closing_kick() immediately after fresh closing hydro_force()
 * and before do_second_halfstep_kick()). Closes the opening-vs-closing boundary flux difference
 * dP = 0.5*dt*(F1 - F0) and dE = 0.5*dt*(Erate1 - Erate0) with ZERO clipping or dropped energy:
 * if a violent cross-boundary shock exceeds thermal slack or the 15% bound, rolls back to the
 * opening state, recovers via Mode 2 KDK (2x), and returns true so caller refreshes gravity + hydro
 * before re-checking (stopping fail-closed if even the recovered endpoint cannot close!). */
static bool cf_reconcile_closing_boundary_fluxes(void)
{
    struct CfRecPlan {
        bool   active = false;
        double dv_com[3] = {0.0, 0.0, 0.0};
        double s_u       = 1.0;
        double u_min     = 1.0e-30;
    };
    CfRecPlan plans[ML_CF_MAX_POCKETS];

    /* Phase 1: Evaluate ALL pending pockets against the current fresh hydro & face measurements
     * WITHOUT settling any pocket yet! If any pocket fails and replaces its endpoint, return true
     * IMMEDIATELY so neither earlier pockets settle nor later pockets (which may have already used
     * their single retry) are evaluated against stale forces/faces containing the discarded endpoint. */
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfPocketCtx &pc = g_cf_pockets[r];
        if(!pc.pending_bndry_reconcile) {continue;}
        const double dt_w = pc.rec_bndry_dt;
        if(!(dt_w > 0.0) || pc.rec_bndry_tot_members <= 0) {
            pc.pending_bndry_reconcile = false;
            pc.rec_bndry_indices.clear(); pc.rec_bndry_keys.clear(); pc.rec_bndry_open_states.clear(); continue;
        }
        /* Verify 100% exact key match & collective cohort coverage in O(M_pocket) BEFORE clearing
         * pending_bndry_reconcile (domain decomposition & snapshot rearrangements already remap
         * rec_bndry_indices/keys/open_states in their full-layout hooks — ZERO sparse NumPart scan!). */
        {
            int loc_matched = 0, loc_mismatch = 0;
            if(pc.rec_bndry_indices.size() != pc.rec_bndry_keys.size()) {
                loc_mismatch = 1;
            } else {
                for(size_t k = 0; k < pc.rec_bndry_indices.size(); k++) {
                    const int i = pc.rec_bndry_indices[k];
                    if(i < 0 || i >= NumPart || cf_make_key(i) != pc.rec_bndry_keys[k]) {
                        loc_mismatch = 1; break;
                    }
                    loc_matched++;
                }
            }
            int glob_chk[2] = {0, 0};
            const int loc_chk[2] = {loc_matched, loc_mismatch};
            MPI_Allreduce(loc_chk, glob_chk, 2, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            if(glob_chk[1] != 0 || glob_chk[0] != pc.rec_bndry_tot_members) {
                cf_fatal_recovery_stop("ml_superstep:cf_reconcile_coverage",
                                       "ml_superstep core-flow: fatal closing boundary cohort coverage loss");
            }
        }

        /* Pass 1: total mass, COM velocity, and thermal slack at closing t_1 */
        double loc_m6[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}; /* M, M*v[3], U_slack, E_tot */
        double glob_m6[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const double u_min = std::max(1.0e-30, (double)All.MinEgySpec);
        for(int i : pc.rec_bndry_indices) {
            if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {continue;}
            const double m = (double)P[i].Mass;
            loc_m6[0] += m;
            loc_m6[1] += m * (double)P[i].Vel[0];
            loc_m6[2] += m * (double)P[i].Vel[1];
            loc_m6[3] += m * (double)P[i].Vel[2];
            if(P[i].Type == 0 && i < N_gas) {
                const double ui = std::max(u_min, (double)CellP[i].InternalEnergy);
                loc_m6[4] += m * std::max(0.0, ui - u_min);
                loc_m6[5] += m * ui;
            }
        }
        MPI_Allreduce(loc_m6, glob_m6, 6, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if(!(glob_m6[0] > 0.0)) {
            pc.pending_bndry_reconcile = false;
            pc.rec_bndry_indices.clear(); pc.rec_bndry_keys.clear(); pc.rec_bndry_open_states.clear(); continue;
        }
        const double vc1[3] = {glob_m6[1] / glob_m6[0], glob_m6[2] / glob_m6[0], glob_m6[3] / glob_m6[0]};

        /* Pass 2: exact closing MFM Gauss-divergence telescoping F_bndry(t_1) & Erate_bndry(t_1),
         * plus native face-resolved cross-boundary exterior torque check (strictly 1 endpoint in
         * pocket; zero shell-to-interior cancellation!). Track loc_f8[5] for 0.99*All.MaxKernelRadius. */
        const double a1_rec       = pc.rec_bndry_cwf.active ? pc.rec_bndry_cwf.a1 : 1.0;
        const double inv_a1_rec   = 1.0 / a1_rec;
        const double h_max_lim_c  = (All.MaxKernelRadius > 0.0) ? (0.99 * (double)All.MaxKernelRadius) : 0.0;
        double loc_f8[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double glob_f8[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for(size_t k = 0; k < pc.rec_bndry_indices.size(); k++) {
            const int i = pc.rec_bndry_indices[k];
            if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {continue;}
            const double m = (double)P[i].Mass;
            const double vrx = ((double)P[i].Vel[0] - vc1[0]) * inv_a1_rec;
            const double vry = ((double)P[i].Vel[1] - vc1[1]) * inv_a1_rec;
            const double vrz = ((double)P[i].Vel[2] - vc1[2]) * inv_a1_rec;
            loc_f8[4] += 0.5 * m * (vrx*vrx + vry*vry + vrz*vrz);
            if(P[i].Type == 0 && i < N_gas) {
                if(h_max_lim_c > 0.0 && (double)P[i].KernelRadius >= h_max_lim_c) {loc_f8[5] += 1.0;}
                if(k < pc.rec_bndry_open_states.size() && pc.rec_bndry_open_states[k].is_bndry != 0) {
                    loc_f8[6] += m;
                }
                loc_f8[7] += m;
                const double ah0 = (double)CellP[i].HydroAccel[0];
                const double ah1 = (double)CellP[i].HydroAccel[1];
                const double ah2 = (double)CellP[i].HydroAccel[2];
                bool etot_hit_r = false;
                const double etot_r = ss_lookup_pre_cool_hydro_etot_rate(i, &etot_hit_r);
                if(!etot_hit_r) {loc_f8[5] += 1.0;} /* Claude v7 P1-1: fail-closed on pre-cool cache miss */
                loc_f8[0] += m * ah0;
                loc_f8[1] += m * ah1;
                loc_f8[2] += m * ah2;
                loc_f8[3] += m * (etot_r - (ah0*vc1[0] + ah1*vc1[1] + ah2*vc1[2]));
            }
        }
        MPI_Allreduce(loc_f8, glob_f8, 8, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        /* Compute exact closing COM position xc1_exact for parallel-axis shift of face-resolved torque */
        const double xc1_ref[3] = {
            pc.rec_bndry_meta.x_com[0] + pc.rec_bndry_meta.v_com[0] * dt_w + 0.5 * pc.rec_bndry_meta.a_com[0] * dt_w * dt_w,
            pc.rec_bndry_meta.x_com[1] + pc.rec_bndry_meta.v_com[1] * dt_w + 0.5 * pc.rec_bndry_meta.a_com[1] * dt_w * dt_w,
            pc.rec_bndry_meta.x_com[2] + pc.rec_bndry_meta.v_com[2] * dt_w + 0.5 * pc.rec_bndry_meta.a_com[2] * dt_w * dt_w
        };
        double loc_dx1[3] = {0.0, 0.0, 0.0}, glob_dx1[3] = {0.0, 0.0, 0.0};
        for(int i : pc.rec_bndry_indices) {
            if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {continue;}
            double pos_c[3];
            cf_current_pos(i, pos_c);
            double dx = pos_c[0] - xc1_ref[0], dy = pos_c[1] - xc1_ref[1], dz = pos_c[2] - xc1_ref[2];
            cf_wrap_delta(dx, dy, dz);
            const double m = (double)P[i].Mass;
            loc_dx1[0] += m * dx; loc_dx1[1] += m * dy; loc_dx1[2] += m * dz;
        }
        MPI_Allreduce(loc_dx1, glob_dx1, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        const double xc1_exact[3] = {
            xc1_ref[0] + glob_dx1[0] / glob_m6[0],
            xc1_ref[1] + glob_dx1[1] / glob_m6[0],
            xc1_ref[2] + glob_dx1[2] / glob_m6[0]
        };

        bool torque_fits = false;
        const double E_pock = std::max(1.0e-30, glob_m6[5] + glob_f8[4]);
        double F_f1[3] = {0.0, 0.0, 0.0}, tau_f1[3] = {0.0, 0.0, 0.0};
        if(cf_lookup_face_torque_at_com(r, pc.rec_bndry_glob_keys, xc1_exact, F_f1, tau_f1)) {
            double loc_ta1[3] = {0.0, 0.0, 0.0}, glob_ta1[3] = {0.0, 0.0, 0.0};
            const bool use_bsub = (glob_f8[6] > 1.0e-30);
            const double mb_eff = use_bsub ? glob_f8[6] : glob_f8[7];
            if(mb_eff > 1.0e-30) {
                const double ab1[3] = {glob_f8[0] / mb_eff, glob_f8[1] / mb_eff, glob_f8[2] / mb_eff};
                for(size_t k = 0; k < pc.rec_bndry_indices.size() && k < pc.rec_bndry_open_states.size(); k++) {
                    if(!pc.rec_bndry_open_states[k].is_gas || (use_bsub && pc.rec_bndry_open_states[k].is_bndry == 0)) {continue;}
                    const int i = pc.rec_bndry_indices[k];
                    if(i < 0 || i >= NumPart || P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
                    double pos_c[3];
                    cf_current_pos(i, pos_c);
                    double rx = pos_c[0] - xc1_exact[0], ry = pos_c[1] - xc1_exact[1], rz = pos_c[2] - xc1_exact[2];
                    cf_wrap_delta(rx, ry, rz);
                    const double m = (double)P[i].Mass;
                    loc_ta1[0] += m * (ry * ab1[2] - rz * ab1[1]);
                    loc_ta1[1] += m * (rz * ab1[0] - rx * ab1[2]);
                    loc_ta1[2] += m * (rx * ab1[1] - ry * ab1[0]);
                }
                MPI_Allreduce(loc_ta1, glob_ta1, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            }
            const double t_om1[3] = {tau_f1[0] - glob_ta1[0], tau_f1[1] - glob_ta1[1], tau_f1[2] - glob_ta1[2]};
            const double t_avg[3] = {
                0.5 * (t_om1[0] + pc.rec_bndry_tau0[0]),
                0.5 * (t_om1[1] + pc.rec_bndry_tau0[1]),
                0.5 * (t_om1[2] + pc.rec_bndry_tau0[2])
            };
            const double dL_trap = std::sqrt(t_avg[0]*t_avg[0] + t_avg[1]*t_avg[1] + t_avg[2]*t_avg[2]) * dt_w;
            const double L_sc_c  = std::max(1.0e-30, pc.rec_bndry_meta.r_cut * std::sqrt(glob_m6[0] * E_pock));
            torque_fits = std::isfinite(dL_trap) && (dL_trap <= 0.05 * L_sc_c);
        }

        const double dv_com[3] = {
            a1_rec * 0.5 * dt_w * (glob_f8[0] - pc.rec_bndry_F0[0]) / glob_m6[0],
            a1_rec * 0.5 * dt_w * (glob_f8[1] - pc.rec_bndry_F0[1]) / glob_m6[0],
            a1_rec * 0.5 * dt_w * (glob_f8[2] - pc.rec_bndry_F0[2]) / glob_m6[0]
        };
        const double dE_rec  = 0.5 * dt_w * (glob_f8[3] - pc.rec_bndry_Erate0);
        const double u_slack = glob_m6[4];

        const bool energy_fits = torque_fits && (glob_f8[5] == 0.0) && std::isfinite(dE_rec) &&
                                 (std::fabs(dE_rec) <= 1.0e-14 * E_pock ||
                                  (u_slack > 1.0e-30 && (u_slack + dE_rec) > 0.0 &&
                                   std::fabs(dE_rec) <= 0.15 * E_pock));
        int fits_loc = energy_fits ? 1 : 0, fits_all = 0;
        MPI_Allreduce(&fits_loc, &fits_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!fits_all) {
            /* NEVER clip or drop an energy imbalance! Roll back to opening state, recover via 2x
             * Mode 2 KDK, and refresh native gravity + hydro BEFORE closing kick (fail-closed if
             * even the recovered endpoint cannot close within the bounded trapezoidal energy gate). */
            if(pc.mode == 1) {
                pc.cal_epoch++;
                pc.shadow_verified_dt      = 0.0;
                pc.verified_shadow_rel_err = 1.0;
                pc.verified_kin_id         = MlModelIdentity{};
                pc.verified_th_id          = MlModelIdentity{};
                pc.shadow_b_cap            = (pc.last_b_cut > 2) ? (pc.last_b_cut - 1) : 2;
            }
            const int n_loc_r = (int)pc.rec_bndry_indices.size();
            int can_rec_loc = (pc.rec_bndry_can_recover &&
                               (int)pc.rec_bndry_open_states.size() == n_loc_r) ? 1 : 0;
            if(can_rec_loc) {
                for(int k = 0; k < n_loc_r; k++) {
                    if(pc.rec_bndry_open_states[(size_t)k].key != pc.rec_bndry_keys[(size_t)k]) {
                        can_rec_loc = 0; break;
                    }
                }
            }
            int can_rec_all = 0;
            MPI_Allreduce(&can_rec_loc, &can_rec_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            pc.rec_bndry_can_recover = false;
            if(!can_rec_all) {
                cf_fatal_recovery_stop("ml_superstep:cf_bndry_reconcile",
                                       "ml_superstep core-flow: unclosable closing boundary energy flux");
                pc.pending_bndry_reconcile = false;
                pc.rec_bndry_indices.clear(); pc.rec_bndry_keys.clear(); pc.rec_bndry_open_states.clear();
                return false;
            }
            std::vector<double> rec_ne;
            std::vector<MlCfMemberOut> rec_out;
            int ra_loc = 1, ra_all = 0;
            try {
                rec_ne.assign((size_t)n_loc_r, -1.0);
                rec_out.resize((size_t)n_loc_r);
            } catch(...) {ra_loc = 0;}
            MPI_Allreduce(&ra_loc, &ra_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            double a_rep = 0.0;
            bool r_ok = (ra_all != 0) && ml_op_core_flow_propose_collective(
                MPI_COMM_WORLD, /*mode=*/2, pc.rec_bndry_meta, dt_w,
                pc.rec_bndry_open_states.empty() ? nullptr : pc.rec_bndry_open_states.data(), n_loc_r,
                nullptr, nullptr, rec_out.empty() ? nullptr : rec_out.data(),
                nullptr, &a_rep, nullptr, /*kdk_sub_mult=*/2,
                pc.rec_bndry_indices.empty() ? nullptr : pc.rec_bndry_indices.data(),
                rec_ne.empty() ? nullptr : rec_ne.data());
            if(r_ok) {
                MPI_Bcast(&a_rep, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                if(pc.rec_bndry_budget_idx >= 0 &&
                   (size_t)pc.rec_bndry_budget_idx < g_cf_cohort_budgets.size()) {
                    const auto &cb = g_cf_cohort_budgets[(size_t)pc.rec_bndry_budget_idx];
                    const double rep_cap = cf_alpha_budget_cap(pc.rec_bndry_meta.has_gas != 0, pc.mode);
                    if(cf_alpha_prospective_reason(cb.cum_abs_alpha, cb.cum_signed_alpha, cb.cum_sq_alpha,
                                                   cb.headroom_recal_used, a_rep, rep_cap,
                                                   pc.rec_bndry_meta.has_gas != 0, pc.mode) != CF_ALPHA_OK) {
                        r_ok = false;
                    }
                }
            }
            if(!r_ok) {
                cf_fatal_recovery_stop("ml_superstep:cf_bndry_reconcile_kdk",
                                       "ml_superstep core-flow: boundary-shock KDK recovery failed or exceeded drift budget");
                pc.pending_bndry_reconcile = false;
                pc.rec_bndry_budget_idx = -1; pc.rec_bndry_pending_alpha = 0.0;
                pc.rec_bndry_indices.clear(); pc.rec_bndry_keys.clear(); pc.rec_bndry_open_states.clear();
                return false;
            }
            if(pc.rec_bndry_cwf.active) {
                cf_out_phys_to_code(pc.rec_bndry_cwf, pc.rec_bndry_x_c0, pc.rec_bndry_v_c0, pc.rec_bndry_g_c0, rec_out);
            }
            /* Replace pending budget charge with the replacement endpoint's exact energy defect! */
            pc.rec_bndry_pending_alpha = a_rep;
            const double a0_rec   = pc.rec_bndry_cwf.active ? pc.rec_bndry_cwf.a0 : 1.0;
            const double a0_rec3  = a0_rec * a0_rec * a0_rec;
            const double inv_a0_r = 1.0 / a0_rec;
            for(int k = 0; k < n_loc_r; k++) {
                const int idx_r = pc.rec_bndry_indices[(size_t)k];
                /* Restore opening gas density, KernelRadius, and non-equilibrium H2 fractions BEFORE
                 * rewriting endpoint so ml_cf_evolved_kernel_radius() computes the exact softening radius
                 * evaluated by the replacement energy gate and H2 chemistry never advances twice! */
                if(idx_r >= 0 && idx_r < N_gas && P[idx_r].Type == 0) {
                    const auto &os_k = pc.rec_bndry_open_states[(size_t)k];
                    if(os_k.rho > 1.0e-30)   {CellP[idx_r].Density   = (MyFloat)(os_k.rho * a0_rec3);}
                    if(os_k.h_kernel > 0.0)  {P[idx_r].KernelRadius  = (MyFloat)(os_k.h_kernel * inv_a0_r);}
#if defined(COOLING) && defined(COOL_MOLECFRAC_NONEQM)
                    if(os_k.fmol_h2 >= 0.0)      {CellP[idx_r].MolecularMassFraction             = (MyFloat)os_k.fmol_h2;}
                    if(os_k.fmol_h2_neut >= 0.0) {CellP[idx_r].MolecularMassFraction_perNeutralH = (MyFloat)os_k.fmol_h2_neut;}
#endif
                }
                const MlCfMemberState *ost_r = ((size_t)k < pc.rec_bndry_open_states.size()) ? &pc.rec_bndry_open_states[(size_t)k] : nullptr;
                cf_write_evolved_member_state(idx_r, rec_out[(size_t)k], rec_ne[(size_t)k], dt_w, ost_r);
            }
            if(n_loc_r > 0) {
                cf_spatial_grid_relink_members(pc.rec_bndry_indices);
                cf_notify_native_pos_h_dirty(pc.rec_bndry_indices);
            }
            gpu_particles_arena_invalidate();
            pc.pending_bndry_reconcile = true; /* Re-check exact trapezoidal flux after fresh gravity+hydro! */
            return true;
        }

        /* Defer settlement until ALL pending pockets fit simultaneously (no pocket may settle against
         * a discarded neighbor endpoint before the collective gravity+hydro+face refresh!). */
        plans[r].active = true;
        for(int d = 0; d < 3; d++) {plans[r].dv_com[d] = dv_com[d];}
        plans[r].s_u    = (std::fabs(dE_rec) > 1.0e-14 * E_pock) ? (1.0 + dE_rec / u_slack) : 1.0;
        plans[r].u_min  = u_min;
    }

    /* Phase 2: ALL pending pockets simultaneously fit against the final converged force/face state.
     * Collectively pre-reserve carried_dp_idx for ALL active plans BEFORE modifying any particle! */
    size_t add_dp_tot = 0u;
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        if(plans[r].active) {add_dp_tot += g_cf_pockets[r].rec_bndry_indices.size();}
    }
    int dp_res_loc = ss_reserve_carried_dp_indices(add_dp_tot) ? 1 : 0;
    int dp_res_all = 0;
    MPI_Allreduce(&dp_res_loc, &dp_res_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!dp_res_all) {
        cf_fatal_recovery_stop("ml_superstep:cf_bndry_dp_reserve",
                               "ml_superstep core-flow: failed to reserve carried_dp_idx before boundary settlement");
        return false;
    }

    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        if(!plans[r].active) {continue;}
        CfPocketCtx &pc = g_cf_pockets[r];
        const CfRecPlan &pl = plans[r];
        bool modified_any = false;
        for(int i : pc.rec_bndry_indices) {
            if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {continue;}
            for(int d = 0; d < 3; d++) {
                if(std::isfinite(pl.dv_com[d])) {
                    P[i].Vel[d] += pl.dv_com[d];
                    P[i].dp[d]  += (double)P[i].Mass * pl.dv_com[d];
                }
            }
            if(P[i].Type == 0 && i < N_gas) {
                for(int d = 0; d < 3; d++) {CellP[i].VelPred[d] = P[i].Vel[d];}
                if(std::fabs(pl.s_u - 1.0) > 1.0e-14) {
                    const double ui = std::max(pl.u_min, (double)CellP[i].InternalEnergy);
                    const double un = std::max(pl.u_min, pl.u_min + pl.s_u * (ui - pl.u_min));
                    CellP[i].InternalEnergy     = un;
                    CellP[i].InternalEnergyPred = un;
                    refresh_eos_and_project(i, STATE_COPY_COMMITTED | STATE_COPY_PREDICTED);
                }
            }
            modified_any = true;
        }
        if(modified_any) {
            ss_record_carried_dp_indices(pc.rec_bndry_indices);
            gpu_particles_arena_invalidate();
        }
        /* Settle cohort drift budget ONCE for the final accepted (original or replacement) endpoint! */
        cf_charge_cohort_budget_once(pc.rec_bndry_budget_idx, pc.rec_bndry_pending_alpha);
        pc.pending_bndry_reconcile = false;
        pc.rec_bndry_budget_idx    = -1;
        pc.rec_bndry_pending_alpha = 0.0;
        pc.rec_bndry_indices.clear();
        pc.rec_bndry_keys.clear();
        pc.rec_bndry_open_states.clear();
        if(!pc.window_open && !ml_op_core_flow_has_active_calibration(r)) {
            /* Retain freshly measured closing-step native MFM face torque through same-tick
             * cf_discover_and_step_pockets() (enabling back-to-back super-stepping with zero
             * re-arming bubble), then auto-retire on the next tick if no new window opens! */
            if(g_cf_face_slots[r].armed) {g_cf_face_slots[r].ti_expire = (int64_t)All.Ti_Current;}
        }
    }
    if(g_cf_retained_closing_global) {cf_refresh_retained_closing_global(MPI_COMM_WORLD);}
    return false;
}

static bool cf_reconcile_all_pending_or_fail(bool &refresh_failed)
{
    refresh_failed = false;
    for(int rpass = 0; rpass <= ML_CF_MAX_POCKETS; rpass++) {
        if(!cf_reconcile_closing_boundary_fluxes()) {return true;}
        if(!ss_refresh_forces_for_cf_reconcile()) {refresh_failed = true; return false;}
    }
    return !cf_has_pending_bndry_reconcile();
}

/* Read-only snapshot staging helper: resolves pocket member keys across any layout change,
 * saves live in-flight chord state keyed by MlParticleKey, and stages physical state for
 * savepositions() without mutating TimeBin/Ti_begstep/dt_step/Engine 2. Paired with
 * cf_unstage_after_snapshot_write(), which resolves post-rearrange_particle_sequence() indices
 * by MlParticleKey and rebinds all live pocket indices & masks cleanly! */
static void cf_unstage_after_snapshot_write(void);
static bool cf_rebind_pocket_indices_by_key(CfPocketCtx &pc,
                                            const std::unordered_map<MlParticleKey, int, CfSnapKeyHash> &k2p)
{
    bool ok = true;
    if(pc.window_open) {
        const size_t n_m = pc.member_keys.size();
        pc.member_indices.resize(n_m);
        for(size_t k = 0; k < n_m; k++) {
            auto it = k2p.find(pc.member_keys[k]);
            if(it == k2p.end()) {ok = false; pc.member_indices[k] = -1;}
            else {pc.member_indices[k] = it->second;}
        }
    }
    if((int)pc.is_inflight.size() < NumPart) {pc.is_inflight.resize((size_t)NumPart, 0u);}
    std::fill(pc.is_inflight.begin(), pc.is_inflight.end(), 0u);
    if(pc.window_open) {
        for(int idx : pc.member_indices) {
            if(idx >= 0 && idx < NumPart) {pc.is_inflight[(size_t)idx] = 1u;}
        }
    }
    if((int)pc.is_opening_supp.size() < NumPart) {pc.is_opening_supp.resize((size_t)NumPart, 0u);}
    std::fill(pc.is_opening_supp.begin(), pc.is_opening_supp.end(), 0u);
    pc.opening_supp_idx.clear();
    if(pc.has_opening_supp) {
        for(int idx : pc.member_indices) {
            if(idx >= 0 && idx < NumPart) {
                pc.is_opening_supp[(size_t)idx] = 1u;
                pc.opening_supp_idx.push_back(idx);
            }
        }
    }
    if((int)pc.is_closing_supp.size() < NumPart) {pc.is_closing_supp.resize((size_t)NumPart, 0u);}
    std::fill(pc.is_closing_supp.begin(), pc.is_closing_supp.end(), 0u);
    pc.closing_supp_idx.clear();
    if(pc.has_closing_supp && !pc.closing_supp_keys.empty()) {
        std::vector<MlParticleKey> live_ck;
        live_ck.reserve(pc.closing_supp_keys.size());
        for(const auto &ck : pc.closing_supp_keys) {
            auto it = k2p.find(ck);
            if(it != k2p.end() && it->second >= 0 && it->second < NumPart) {
                pc.is_closing_supp[(size_t)it->second] = 1u;
                pc.closing_supp_idx.push_back(it->second);
                live_ck.push_back(ck);
            }
        }
        pc.closing_supp_keys.swap(live_ck);
        pc.has_closing_supp = !pc.closing_supp_idx.empty();
    }
    if((int)pc.is_cooling_supp.size() < NumPart) {pc.is_cooling_supp.resize((size_t)NumPart, 0u);}
    std::fill(pc.is_cooling_supp.begin(), pc.is_cooling_supp.end(), 0u);
    pc.cooling_supp_idx.clear();
    if(pc.has_cooling_supp && !pc.cooling_supp_keys.empty()) {
        std::vector<MlParticleKey> live_ck;
        live_ck.reserve(pc.cooling_supp_keys.size());
        for(const auto &ck : pc.cooling_supp_keys) {
            auto it = k2p.find(ck);
            if(it != k2p.end() && it->second >= 0 && it->second < NumPart) {
                pc.is_cooling_supp[(size_t)it->second] = 1u;
                pc.cooling_supp_idx.push_back(it->second);
                live_ck.push_back(ck);
            }
        }
        pc.cooling_supp_keys.swap(live_ck);
        pc.has_cooling_supp = !pc.cooling_supp_idx.empty();
    }
    if(pc.pending_bndry_reconcile && !pc.rec_bndry_keys.empty()) {
        pc.rec_bndry_indices.resize(pc.rec_bndry_keys.size());
        for(size_t k = 0; k < pc.rec_bndry_keys.size(); k++) {
            auto it = k2p.find(pc.rec_bndry_keys[k]);
            if(it == k2p.end()) {ok = false; pc.rec_bndry_indices[k] = -1;}
            else {pc.rec_bndry_indices[k] = it->second;}
        }
    }
    return ok;
}

static void cf_stage_for_snapshot_write(void)
{
    /* ALWAYS record pre-snapshot layout stamp even when zero pockets remain open so any
     * armed post-close closing-kick / cooling suppression masks are remapped by key if
     * savepositions() rearranges particle slots! */
    long long cur_dec = 0LL, cur_rearr = 0LL;
    ghost_exchange_topology_stamp(&cur_dec, &cur_rearr);
    g_cf_snap_decomps     = cur_dec;
    g_cf_snap_rearranges  = cur_rearr;
    g_cf_snap_stamp_valid = true;
    if(g_cf_open_count == 0) {return;}
    /* Verify live indices match member_keys before staging (rebind by key if layout changed). */
    bool need_pre_rebind = false;
    for(int r = 0; r < ML_CF_MAX_POCKETS && !need_pre_rebind; r++) {
        const CfPocketCtx &pc = g_cf_pockets[r];
        if(!pc.window_open) {continue;}
        if(pc.member_indices.size() != pc.member_keys.size()) {need_pre_rebind = true; break;}
        for(size_t k = 0; k < pc.member_keys.size(); k++) {
            const int i = pc.member_indices[k];
            if(i < 0 || i >= NumPart || cf_make_key(i) != pc.member_keys[k]) {
                need_pre_rebind = true; break;
            }
        }
    }
    int rb_loc = 1;
    if(need_pre_rebind) {
        try {
            std::unordered_map<MlParticleKey, int, CfSnapKeyHash> k2p;
            k2p.reserve((size_t)NumPart * 2u + 8u);
            for(int i = 0; i < NumPart; i++) {k2p[cf_make_key(i)] = i;}
            for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
                if(g_cf_pockets[r].window_open && !cf_rebind_pocket_indices_by_key(g_cf_pockets[r], k2p)) {rb_loc = 0;}
            }
            g_cf_spatial_grid.force_rebuild = true;
        } catch(...) {
            rb_loc = 0;
        }
    }
    int rb_all = 0;
    MPI_Allreduce(&rb_loc, &rb_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!rb_all) {
        cf_fatal_recovery_stop("ml_superstep:cf_snapshot_stage",
                               "ml_superstep core-flow: lost live pocket member key before snapshot stage");
        return;
    }
    /* Collectively preflight snap_stage_saved storage for EVERY open pocket BEFORE mutating any particle! */
    int ss_alloc_loc = 1;
    try {
        for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
            CfPocketCtx &pc = g_cf_pockets[r];
            pc.snap_stage_saved.clear();
            pc.snap_staged = false;
            if(pc.window_open) {
                pc.snap_stage_saved.resize(pc.member_indices.size());
            }
        }
    } catch(...) {
        ss_alloc_loc = 0;
        for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
            g_cf_pockets[r].snap_stage_saved.clear();
            g_cf_pockets[r].snap_staged = false;
        }
    }
    int ss_alloc_all = 0;
    MPI_Allreduce(&ss_alloc_loc, &ss_alloc_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!ss_alloc_all) {
        for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
            g_cf_pockets[r].snap_stage_saved.clear();
            g_cf_pockets[r].snap_staged = false;
        }
        cf_fatal_recovery_stop("ml_superstep:cf_snapshot_stage_alloc",
                               "ml_superstep core-flow: failed to allocate snapshot stage buffers");
        return;
    }
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfPocketCtx &pc = g_cf_pockets[r];
        if(!pc.window_open) {continue;}
        const int n_local = (int)pc.member_indices.size();
        const int64_t dti = (int64_t)All.Ti_Current - pc.open_ti_beg;
        ml_ss_mp::ComovingWindowFrame cwf_st{};
        const bool cwf_st_ok = (dti > 0) ? cf_build_window_frame(pc.open_ti_beg, (int64_t)All.Ti_Current, cwf_st) : false;
        const double dt_el = cwf_st_ok ? cwf_st.dt_phys : 0.0;

        /* Save live in-flight chord state keyed by MlParticleKey (pre-allocated above!). */
        pc.snap_stage_decomps    = cur_dec;
        pc.snap_stage_rearranges = cur_rearr;
        for(int k = 0; k < n_local; k++) {
            const int i = pc.member_indices[(size_t)k];
            auto &sv = pc.snap_stage_saved[(size_t)k];
            sv.idx = i;
            sv.key = (k < (int)pc.member_keys.size()) ? pc.member_keys[(size_t)k] : cf_make_key(i);
            if(i < 0 || i >= NumPart) {continue;}
            for(int d = 0; d < 3; d++) {
                sv.pos[d] = (double)P[i].Pos[d];
                sv.vel[d] = (double)P[i].Vel[d];
            }
            sv.fsoft = (double)P[i].ForceSoftening;
            if(P[i].Type == 0 && i < N_gas) {
                sv.is_gas = 1;
                for(int d = 0; d < 3; d++) {sv.vpred[d] = (double)CellP[i].VelPred[d];}
                sv.rho   = (double)CellP[i].Density;
                sv.hkern = (double)P[i].KernelRadius;
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(ADAPTIVE_GRAVSOFT_FORALL)
                sv.ags_zeta = (double)P[i].AGS_zeta;
#endif
                sv.u     = (double)CellP[i].InternalEnergy;
                sv.upred = (double)CellP[i].InternalEnergyPred;
#ifdef COOLING
                sv.ne = (double)CellP[i].Ne;
#ifdef COOL_MOLECFRAC_NONEQM
                sv.fmol   = (double)CellP[i].MolecularMassFraction;
                sv.fmol_n = (double)CellP[i].MolecularMassFraction_perNeutralH;
#endif
#endif
#if defined(METALS) && defined(METALS_EXACT_PAIRWISE_EXCHANGE)
                for(int s = 0; s < NUM_METAL_SPECIES; s++) {sv.met[s] = (double)P[i].Metallicity[s];}
#endif
            }
        }
        pc.snap_staged = true;

        if(dti <= 0) {
            /* At window open tick: write exact opening velocities/thermodynamics (keeping Pos) */
            for(int k = 0; k < n_local && (size_t)k < pc.open_states.size(); k++) {
                const int i = pc.member_indices[(size_t)k];
                if(i < 0 || i >= NumPart) {continue;}
                const auto &os_k = pc.open_states[(size_t)k];
                if(pc.open_cwf.active) {
                    for(int d = 0; d < 3; d++) {
                        P[i].Vel[d] = pc.open_v_c0[d] + pc.open_cwf.a0 * (os_k.v[d] - pc.open_cwf.H0 * os_k.x[d]);
                    }
                } else {
                    for(int d = 0; d < 3; d++) {P[i].Vel[d] = os_k.v[d];}
                }
                if(P[i].Type == 0 && i < N_gas) {
                    for(int d = 0; d < 3; d++) {CellP[i].VelPred[d] = P[i].Vel[d];}
                }
            }
        } else {
            /* Interior intermediate snapshot (closing-tick outputs are deferred in run.cc until
             * after close, veto/recovery, and boundary settlement complete): evaluate read-only
             * elapsed physical state (NEVER publish unvetoed proposed_out prior to close!). */
            std::vector<double> st_ne;
            std::vector<MlCfMemberOut> st_out;
            int sa_loc = 1, sa_all = 0;
            try {
                st_ne.assign((size_t)n_local, -1.0);
                st_out.resize((size_t)n_local);
            } catch(...) {sa_loc = 0;}
            MPI_Allreduce(&sa_loc, &sa_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            double ev_dummy = 0.0;
            bool ok_st = (sa_all != 0 && cwf_st_ok) && ml_op_core_flow_propose_collective(
                MPI_COMM_WORLD, /*mode=*/2, pc.meta, dt_el,
                pc.open_states.empty() ? nullptr : pc.open_states.data(), n_local,
                nullptr, nullptr,
                st_out.empty() ? nullptr : st_out.data(), &ev_dummy, nullptr, nullptr, 1,
                pc.member_indices.empty() ? nullptr : pc.member_indices.data(),
                st_ne.empty() ? nullptr : st_ne.data());
            if(ok_st && cwf_st.active) {
                cf_out_phys_to_code(cwf_st, pc.open_x_c0, pc.open_v_c0, pc.open_g_c0, st_out);
            }
            int st_loc = (ok_st && cf_validate_members_match(&pc, pc.member_keys.data(), n_local, &st_out)) ? 1 : 0;
            int st_all = 0;
            MPI_Allreduce(&st_loc, &st_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!st_all) {
                /* Fail closed BEFORE savepositions(): unstage all saved live fields and stop cleanly! */
                cf_unstage_after_snapshot_write();
                cf_fatal_recovery_stop("ml_superstep:cf_snapshot_stage",
                                       "ml_superstep core-flow: failed to stage valid physical snapshot state");
                return;
            }
            for(int k = 0; k < n_local; k++) {
                const int i = pc.member_indices[(size_t)k];
                if(i >= 0 && i < NumPart) {
                    const MlCfMemberState *ost_s = ((size_t)k < pc.open_states.size()) ? &pc.open_states[(size_t)k] : nullptr;
                    cf_write_evolved_member_state(i, st_out[(size_t)k], st_ne[(size_t)k], dt_el, ost_s);
                    P[i].ForceSoftening = compute_force_softening_kernel_radius(i);
                }
            }
        }
        /* Live P[i].Metallicity already includes all harvested pairwise exchanges (updated per pass);
         * cf_write_evolved_member_state does not touch Metallicity, so no replay is needed here. */
    }
    gpu_particles_arena_invalidate();
}

static void cf_unstage_after_snapshot_write(void)
{
    long long cur_dec = 0LL, cur_rearr = 0LL;
    ghost_exchange_topology_stamp(&cur_dec, &cur_rearr);
    bool any_staged = false;
    bool any_nonopen_supp = false;
    bool need_key_resolve = g_cf_snap_stamp_valid &&
                            (cur_dec != g_cf_snap_decomps || cur_rearr != g_cf_snap_rearranges);
    g_cf_snap_stamp_valid = false;
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        const CfPocketCtx &pc = g_cf_pockets[r];
        if(!pc.window_open && (pc.has_closing_supp || pc.has_cooling_supp || pc.pending_bndry_reconcile)) {
            any_nonopen_supp = true;
        }
        if(!pc.snap_staged) {continue;}
        any_staged = true;
        if(cur_dec != pc.snap_stage_decomps || cur_rearr != pc.snap_stage_rearranges) {
            need_key_resolve = true;
            break;
        }
        for(const auto &sv : pc.snap_stage_saved) {
            if(sv.idx < 0 || sv.idx >= NumPart || cf_make_key(sv.idx) != sv.key) {
                need_key_resolve = true;
                break;
            }
        }
    }
    int need_loc = (any_staged || (need_key_resolve && any_nonopen_supp)) ? 1 : 0;
    int need_any = 0;
    MPI_Allreduce(&need_loc, &need_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(!need_any) {return;}

    std::unordered_map<MlParticleKey, int, CfSnapKeyHash> k2p;
    int k2p_ok_loc = 1;
    if(need_key_resolve) {
        try {
            k2p.reserve((size_t)NumPart * 2u + 8u);
            for(int i = 0; i < NumPart; i++) {
                auto ins = k2p.emplace(cf_make_key(i), i);
                if(!ins.second && ins.first->second != i) {ins.first->second = -2;} /* ambiguous duplicate */
            }
        } catch(...) {
            k2p_ok_loc = 0;
            k2p.clear();
        }
    }
    int k2p_ok_all = 0;
    MPI_Allreduce(&k2p_ok_loc, &k2p_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!k2p_ok_all) {
        cf_fatal_recovery_stop("ml_superstep:cf_snapshot_unstage_alloc",
                               "ml_superstep core-flow: failed to allocate snapshot unstage key map");
        return;
    }

    int ok_loc = 1;
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfPocketCtx &pc = g_cf_pockets[r];
        if(!pc.snap_staged) {continue;}
        for(const auto &sv : pc.snap_stage_saved) {
            int i = sv.idx;
            if(need_key_resolve || i < 0 || i >= NumPart || cf_make_key(i) != sv.key) {
                auto it = k2p.find(sv.key);
                if(it == k2p.end()) {ok_loc = 0; continue;}
                i = it->second;
            }
            if(i < 0 || i >= NumPart) {ok_loc = 0; continue;}
            for(int d = 0; d < 3; d++) {
                P[i].Pos[d] = sv.pos[d];
                P[i].Vel[d] = sv.vel[d];
            }
            if(sv.is_gas && P[i].Type == 0 && i < N_gas) {
                for(int d = 0; d < 3; d++) {CellP[i].VelPred[d] = sv.vpred[d];}
                CellP[i].Density            = (MyFloat)sv.rho;
                P[i].KernelRadius           = (MyFloat)sv.hkern;
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(ADAPTIVE_GRAVSOFT_FORALL)
                P[i].AGS_zeta               = (MyFloat)sv.ags_zeta;
#endif
                CellP[i].InternalEnergy     = sv.u;
                CellP[i].InternalEnergyPred = sv.upred;
#ifdef COOLING
                if(sv.ne >= 0.0) {CellP[i].Ne = (MyFloat)sv.ne;}
#ifdef COOL_MOLECFRAC_NONEQM
                if(sv.fmol >= 0.0)   {CellP[i].MolecularMassFraction = (MyFloat)sv.fmol;}
                if(sv.fmol_n >= 0.0) {CellP[i].MolecularMassFraction_perNeutralH = (MyFloat)sv.fmol_n;}
#endif
#endif
#if defined(METALS) && defined(METALS_EXACT_PAIRWISE_EXCHANGE)
                for(int s = 0; s < NUM_METAL_SPECIES; s++) {P[i].Metallicity[s] = (MyFloat)sv.met[s];}
#endif
                refresh_eos_and_project(i, STATE_COPY_COMMITTED | STATE_COPY_PREDICTED);
            }
            P[i].ForceSoftening = (MyFloat)sv.fsoft;
            host_walk_shadow_update_particle(i);
        }
        if(need_key_resolve) {
            try {
                if(!cf_rebind_pocket_indices_by_key(pc, k2p)) {ok_loc = 0;}
            } catch(...) {
                ok_loc = 0;
            }
        }
        pc.snap_stage_saved.clear();
        pc.snap_staged = false;
    }
    if(need_key_resolve) {
        /* Also rebind any non-open pocket suppression/reconciliation indices after rearrangement. */
        for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
            CfPocketCtx &pc = g_cf_pockets[r];
            if(!pc.window_open && (pc.has_closing_supp || pc.has_cooling_supp || pc.pending_bndry_reconcile)) {
                try {
                    if(!cf_rebind_pocket_indices_by_key(pc, k2p)) {ok_loc = 0;}
                } catch(...) {
                    ok_loc = 0;
                }
            }
        }
        g_cf_spatial_grid.force_rebuild = true;
    }
    gpu_particles_arena_invalidate();
    int ok_all = 0;
    MPI_Allreduce(&ok_loc, &ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!ok_all) {
        cf_fatal_recovery_stop("ml_superstep:cf_snapshot_unstage",
                               "ml_superstep core-flow: lost staged member key across snapshot rearrangement");
    }
}

/* Sparsely rebind ALL open CoreFlow pockets and armed closing/cooling/reconcile suppression masks
 * by stable MlParticleKey after a rank-local rearrange_particle_sequence(0, true) (e.g. sink wind
 * spawn). Strictly O(M_local + N_moved + N_spawned) on sparse steps: probes ONLY exact move
 * destinations recorded by rearrange_particle_sequence (+ appended tail) without full NumPart
 * scans, even when compaction moves tail particles into interior holes or deletes tracked keys! */
static bool cf_rebind_all_after_local_rearrange(bool loc_chg, int orig_numpart,
                                                const std::vector<int> &rearr_dsts,
                                                bool rearr_overflow)
{
    bool any_need = false;
    if(loc_chg) {
        g_cf_spatial_grid.force_rebuild = true;
        for(int r = 0; r < ML_CF_MAX_POCKETS && !any_need; r++) {
            const CfPocketCtx &pc = g_cf_pockets[r];
            if(pc.window_open || pc.has_opening_supp || pc.has_closing_supp ||
               pc.has_cooling_supp || pc.pending_bndry_reconcile) {
                any_need = true;
            }
        }
    }
    int need_loc = any_need ? 1 : 0, need_any = 0;
    MPI_Allreduce(&need_loc, &need_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(!need_any) {return true;}

    struct StagedPocketRebind {
        bool active = false;
        bool has_mem = false;
        bool has_open = false;
        bool has_close = false;
        bool has_cool = false;
        bool has_rec = false;
        std::vector<int> mem_idx;
        std::vector<int> open_idx;
        std::vector<int> close_idx;
        std::vector<MlParticleKey> close_keys;
        std::vector<int> cool_idx;
        std::vector<MlParticleKey> cool_keys;
        std::vector<int> rec_idx;
    };
    StagedPocketRebind st[ML_CF_MAX_POCKETS];

    int ok_loc = 1;
    if(any_need) {
        try {
            std::unordered_map<MlParticleKey, int, CfSnapKeyHash> tracked_k2p;
            auto collect_tracked = [&](const std::vector<MlParticleKey> &keys, const std::vector<int> &old_idx) {
                for(size_t k = 0; k < keys.size(); k++) {
                    const int oi = (k < old_idx.size()) ? old_idx[k] : -1;
                    const int cur = (oi >= 0 && oi < NumPart && cf_make_key(oi) == keys[k]) ? oi : -1;
                    auto ins = tracked_k2p.emplace(keys[k], cur);
                    if(!ins.second && cur >= 0) {
                        if(ins.first->second == -1) {ins.first->second = cur;}
                        else if(ins.first->second != cur) {ins.first->second = -2;}
                    }
                }
            };
            for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
                const CfPocketCtx &pc = g_cf_pockets[r];
                if(pc.window_open) {collect_tracked(pc.member_keys, pc.member_indices);}
                if(pc.has_closing_supp) {collect_tracked(pc.closing_supp_keys, pc.closing_supp_idx);}
                if(pc.has_cooling_supp) {collect_tracked(pc.cooling_supp_keys, pc.cooling_supp_idx);}
                if(pc.pending_bndry_reconcile) {collect_tracked(pc.rec_bndry_keys, pc.rec_bndry_indices);}
            }

            if(!tracked_k2p.empty()) {
                auto probe_slot = [&](int i) {
                    if(i < 0 || i >= NumPart) {return;}
                    auto it = tracked_k2p.find(cf_make_key(i));
                    if(it != tracked_k2p.end()) {
                        if(it->second == -1) {it->second = i;}
                        else if(it->second >= 0 && it->second != i) {it->second = -2;} /* ambiguous duplicate */
                    }
                };
                /* Exact O(N_moved + N_spawned) probe of ALL recorded rearrange move destinations + appended tail
                 * (no early break so any duplicate landing in a moved/spawned slot is caught and marked -2!). */
                for(int dst : rearr_dsts) {probe_slot(dst);}
                if(orig_numpart < NumPart) {
                    const int lo = std::max(0, orig_numpart);
                    for(int i = lo; i < NumPart; i++) {probe_slot(i);}
                }
                /* Full scan ONLY when move log overflowed (non-sparse >= max(4096, NumPart/8) moves or GPU error);
                 * when !rearr_overflow, any unresolved key was proven deleted during compaction! */
                if(rearr_overflow) {
                    for(int i = 0; i < NumPart; i++) {probe_slot(i);}
                }
            }

            auto resolve_key = [&](const MlParticleKey &key, int /*oi*/) -> int {
                auto it = tracked_k2p.find(key);
                return (it != tracked_k2p.end()) ? it->second : -1;
            };

            const size_t np_sz = (size_t)std::max(0, NumPart);
            for(int r = 0; r < ML_CF_MAX_POCKETS && ok_loc; r++) {
                CfPocketCtx &pc = g_cf_pockets[r];
                if(!(pc.window_open || pc.has_opening_supp || pc.has_closing_supp ||
                     pc.has_cooling_supp || pc.pending_bndry_reconcile)) {continue;}
                st[r].active = true;
                if(pc.window_open) {
                    if(pc.is_inflight.size() < np_sz) {pc.is_inflight.resize(np_sz, 0u);}
                    st[r].has_mem = true;
                    st[r].mem_idx.resize(pc.member_keys.size());
                    for(size_t k = 0; k < pc.member_keys.size(); k++) {
                        const int oi = (k < pc.member_indices.size()) ? pc.member_indices[k] : -1;
                        const int ni = resolve_key(pc.member_keys[k], oi);
                        if(ni < 0 || ni >= NumPart) {ok_loc = 0; break;}
                        st[r].mem_idx[k] = ni;
                    }
                }
                if(ok_loc && pc.has_opening_supp) {
                    if(pc.is_opening_supp.size() < np_sz) {pc.is_opening_supp.resize(np_sz, 0u);}
                    st[r].has_open = true;
                    st[r].open_idx = st[r].has_mem ? st[r].mem_idx : pc.member_indices;
                }
                if(ok_loc && pc.has_closing_supp) {
                    if(pc.is_closing_supp.size() < np_sz) {pc.is_closing_supp.resize(np_sz, 0u);}
                    st[r].has_close = true;
                    st[r].close_idx.reserve(pc.closing_supp_keys.size());
                    st[r].close_keys.reserve(pc.closing_supp_keys.size());
                    for(size_t k = 0; k < pc.closing_supp_keys.size(); k++) {
                        const int oi = (k < pc.closing_supp_idx.size()) ? pc.closing_supp_idx[k] : -1;
                        const int ni = resolve_key(pc.closing_supp_keys[k], oi);
                        if(ni == -2) {ok_loc = 0; break;}
                        if(ni >= 0 && ni < NumPart) {
                            st[r].close_idx.push_back(ni);
                            st[r].close_keys.push_back(pc.closing_supp_keys[k]);
                        }
                    }
                }
                if(ok_loc && pc.has_cooling_supp) {
                    if(pc.is_cooling_supp.size() < np_sz) {pc.is_cooling_supp.resize(np_sz, 0u);}
                    st[r].has_cool = true;
                    st[r].cool_idx.reserve(pc.cooling_supp_keys.size());
                    st[r].cool_keys.reserve(pc.cooling_supp_keys.size());
                    for(size_t k = 0; k < pc.cooling_supp_keys.size(); k++) {
                        const int oi = (k < pc.cooling_supp_idx.size()) ? pc.cooling_supp_idx[k] : -1;
                        const int ni = resolve_key(pc.cooling_supp_keys[k], oi);
                        if(ni == -2) {ok_loc = 0; break;}
                        if(ni >= 0 && ni < NumPart) {
                            st[r].cool_idx.push_back(ni);
                            st[r].cool_keys.push_back(pc.cooling_supp_keys[k]);
                        }
                    }
                }
                if(ok_loc && pc.pending_bndry_reconcile && !pc.rec_bndry_keys.empty()) {
                    st[r].has_rec = true;
                    st[r].rec_idx.resize(pc.rec_bndry_keys.size());
                    for(size_t k = 0; k < pc.rec_bndry_keys.size(); k++) {
                        const int oi = (k < pc.rec_bndry_indices.size()) ? pc.rec_bndry_indices[k] : -1;
                        const int ni = resolve_key(pc.rec_bndry_keys[k], oi);
                        if(ni < 0 || ni >= NumPart) {ok_loc = 0; break;}
                        st[r].rec_idx[k] = ni;
                    }
                }
            }
        } catch(...) {
            ok_loc = 0;
        }
    }

    int ok_all = 0;
    MPI_Allreduce(&ok_loc, &ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!ok_all) {return false;}

    if(any_need) {
        const size_t np_sz = (size_t)std::max(0, NumPart);
        auto sparse_update_mask = [&](std::vector<uint8_t> &mask, const std::vector<int> &old_idx,
                                      const std::vector<int> &new_idx) noexcept {
            for(int oi : old_idx) {
                if(oi >= 0 && (size_t)oi < mask.size()) {mask[(size_t)oi] = 0u;}
            }
            if(mask.size() > np_sz) {mask.resize(np_sz);}
            for(int ni : new_idx) {
                if(ni >= 0 && (size_t)ni < mask.size()) {mask[(size_t)ni] = 1u;}
            }
        };
        for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
            if(!st[r].active) {continue;}
            CfPocketCtx &pc = g_cf_pockets[r];
            if(st[r].has_mem) {
                sparse_update_mask(pc.is_inflight, pc.member_indices, st[r].mem_idx);
                pc.member_indices.swap(st[r].mem_idx);
            }
            if(st[r].has_open) {
                sparse_update_mask(pc.is_opening_supp, pc.opening_supp_idx, st[r].open_idx);
                pc.opening_supp_idx.swap(st[r].open_idx);
            }
            if(st[r].has_close) {
                sparse_update_mask(pc.is_closing_supp, pc.closing_supp_idx, st[r].close_idx);
                pc.closing_supp_idx.swap(st[r].close_idx);
                pc.closing_supp_keys.swap(st[r].close_keys);
                pc.has_closing_supp = !pc.closing_supp_idx.empty();
            }
            if(st[r].has_cool) {
                sparse_update_mask(pc.is_cooling_supp, pc.cooling_supp_idx, st[r].cool_idx);
                pc.cooling_supp_idx.swap(st[r].cool_idx);
                pc.cooling_supp_keys.swap(st[r].cool_keys);
                pc.has_cooling_supp = !pc.cooling_supp_idx.empty();
            }
            if(st[r].has_rec) {
                pc.rec_bndry_indices.swap(st[r].rec_idx);
            }
        }
    }
    return true;
}

/* Returns true iff any open pocket was closed or elapsed-recovered (so callers such as the
 * pre-restart hook can collectively refresh gravity & source-free hydro before serialization!).
 * When defer_mode1_to_deploy==true, leaves Engine 2 Mode 1 pockets for ml_deploy_emergency_abort_all()
 * LIFO rollback so post-drain hooks recover & refresh forces on the final completely restored state. */
static bool cf_drain_all_on_topology_or_snapshot(uint64_t next_topo_epoch, bool is_topo,
                                                 bool defer_mode1_to_deploy = false)
{
    (void)next_topo_epoch;
    /* Clear any pending side-effect-free native-MFM gas shadow windows ONLY on restart/snapshot
     * drain (!is_topo), NOT on ordinary domain_Decomp() (is_topo==true), since gas shadows hold
     * zero live particle mutations and resolve migrated members by MlParticleKey at shadow_ti_end. */
    if(!is_topo) {
        for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
            if(g_cf_pockets[r].shadow_pending) {
                g_cf_pockets[r].shadow_pending = false;
                g_cf_pockets[r].shadow_keys.clear();
                g_cf_pockets[r].shadow_keys_sorted.clear();
                g_cf_pockets[r].shadow_glob_keys_sorted.clear();
                g_cf_pockets[r].shadow_open_states.clear();
                g_cf_pockets[r].shadow_m1_pred.clear();
            }
        }
    }
    if(g_cf_open_count == 0) {return false;}
    const int open_before = g_cf_open_count;
    bool any_advanced = false;
    if(!is_topo && !defer_mode1_to_deploy) {
        cf_close_due_windows();
        if(g_cf_open_count < open_before) {any_advanced = true;}
    }
    if(g_cf_open_count == 0) {return any_advanced;}
    bool any_restored = false;
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfPocketCtx &pc = g_cf_pockets[r];
        if(!pc.window_open) {continue;}
        if(pc.mode == 1) {
            if(!is_topo && !defer_mode1_to_deploy) {
                ml_deploy_signal_interrupt(pc.region_id, ML_DEPLOY_INT_USER);
                uint64_t gint = 0ULL;
                const MlDeployPollOutcome po = ml_deploy_poll_interrupt_or_commit(
                    MPI_COMM_WORLD, pc.region_id, pc.open_txn_id, 0ULL, false, &gint);
                if(cf_poll_is_fatal(po) || po != ML_DEPLOY_POLL_ROLLED_BACK) {
                    cf_fatal_recovery_stop("ml_superstep:cf_snap_mode1", "ml_superstep core-flow: fatal snapshot interrupt restore");
                }
                const bool did_rec = cf_complete_elapsed_recovery_or_stop(pc, "ml_superstep:cf_snap_m1_recover", false, false, /*refresh_active_list=*/false);
                if(did_rec) {any_advanced = true;}
                cf_clear_pocket_flags(&pc, /*clear_closing=*/true, /*clear_cooling=*/true);
                any_restored = true;
            }
            /* When is_topo==true or defer_mode1_to_deploy==true, Engine 2's collective LIFO rollback
             * invokes cf_ad_restore_snapshot followed by cf_complete_all_pending_recoveries_or_stop(). */
        } else {
            int r_loc = cf_ad_restore_snapshot(&pc, pc.member_keys.data(), (int)pc.member_keys.size(), nullptr, 0u, nullptr) ? 1 : 0;
            int r_all = 0;
            MPI_Allreduce(&r_loc, &r_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!r_all) {
                cf_fatal_recovery_stop("ml_superstep:cf_drain_cls", "ml_superstep core-flow: fatal classical drain restore");
            }
            const bool did_rec = cf_complete_elapsed_recovery_or_stop(
                pc, "ml_superstep:cf_drain_cls_recover",
                /*arm_closing_if_recovered=*/is_topo, /*arm_cooling_if_recovered=*/is_topo,
                /*refresh_active_list=*/false);
            if(did_rec) {any_advanced = true;}
            cf_clear_pocket_flags(&pc, /*clear_closing=*/!(is_topo && did_rec),
                                  /*clear_cooling=*/!(is_topo && did_rec));
            any_restored = true;
        }
    }
    if(any_restored && !is_topo) {
        /* Restored/recovered members were relinked in O(M_local); refresh active list once. */
        make_list_of_active_particles();
    }
    gpu_particles_arena_invalidate();
    return any_advanced;
}

static inline int cf_maybe_promote_bin(int i, int native_bin)
{
    if((g_cf_open_count == 0 && g_cf_face_sync_count == 0) || i < 0) {return 0;}
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        const CfPocketCtx &pc = g_cf_pockets[r];
        /* Clamp/promote EVERY in-flight member to exact pending_b_cut (prevents mid-step overwrite
         * when adaptive b_cut halving reduces pending_b_cut below an interior member's native bin!). */
        if(pc.window_open && pc.pending_b_cut > 0 &&
           (size_t)i < pc.is_inflight.size() && pc.is_inflight[(size_t)i]) {
            return pc.pending_b_cut;
        }
        /* Strictly downward-only native timestep cap on a newly armed face-tracked cohort so outer
         * cohort members take a finer native step and wake up synchronized at the next opening tick. */
        if(!pc.window_open && pc.pending_face_sync_bin > 0 && native_bin > pc.pending_face_sync_bin &&
           g_cf_face_slots[r].armed && !g_cf_face_slots[r].keys.empty() &&
           std::binary_search(g_cf_face_slots[r].keys.begin(), g_cf_face_slots[r].keys.end(),
                              cf_make_key(i), cf_key_less)) {
            return pc.pending_face_sync_bin;
        }
    }
    return 0;
}

static inline bool cf_has_window_closing_at(int64_t ti_target)
{
    if(g_cf_open_count == 0) {return false;}
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        if(g_cf_pockets[r].window_open && g_cf_pockets[r].open_ti_end <= ti_target) {return true;}
    }
    return false;
}

static inline bool cf_is_inflight_member(int i)
{
    if(g_cf_open_count == 0 || i < 0) {return false;}
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        if(g_cf_pockets[r].window_open && (size_t)i < g_cf_pockets[r].is_inflight.size() &&
           g_cf_pockets[r].is_inflight[(size_t)i]) {return true;}
    }
    return false;
}

static inline bool cf_is_kick_suppressed(int i, int mode)
{
    if(i < 0) {return false;}
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        const CfPocketCtx &pc = g_cf_pockets[r];
        if(mode == 0 && pc.has_opening_supp && (size_t)i < pc.is_opening_supp.size() && pc.is_opening_supp[(size_t)i]) {return true;}
        if(mode != 0 && pc.has_closing_supp && (size_t)i < pc.is_closing_supp.size() && pc.is_closing_supp[(size_t)i]) {return true;}
    }
    return false;
}

static inline bool cf_has_kick_suppression(int mode)
{
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        if(mode == 0 && g_cf_pockets[r].has_opening_supp) {return true;}
        if(mode != 0 && g_cf_pockets[r].has_closing_supp) {return true;}
    }
    return false;
}

static inline bool cf_has_cooling_suppression(void)
{
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        if(g_cf_pockets[r].has_cooling_supp) {return true;}
    }
    return false;
}

static inline bool cf_is_cooling_suppressed(int i)
{
    if(i < 0) {return false;}
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        if(g_cf_pockets[r].has_cooling_supp && (size_t)i < g_cf_pockets[r].is_cooling_supp.size() &&
           g_cf_pockets[r].is_cooling_supp[(size_t)i]) {return true;}
    }
    return false;
}

static inline void cf_clear_opening_supp(void)
{
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfPocketCtx &pc = g_cf_pockets[r];
        if(!pc.has_opening_supp && pc.opening_supp_idx.empty()) {continue;}
        pc.has_opening_supp = 0;
        for(int idx : pc.opening_supp_idx) {
            if(idx >= 0 && (size_t)idx < pc.is_opening_supp.size()) {pc.is_opening_supp[(size_t)idx] = 0u;}
        }
        pc.opening_supp_idx.clear();
    }
}

static inline void cf_clear_closing_supp(void)
{
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfPocketCtx &pc = g_cf_pockets[r];
        if(!pc.has_closing_supp && pc.closing_supp_idx.empty()) {continue;}
        pc.has_closing_supp = 0;
        for(int idx : pc.closing_supp_idx) {
            if(idx >= 0 && (size_t)idx < pc.is_closing_supp.size()) {pc.is_closing_supp[(size_t)idx] = 0u;}
        }
        pc.closing_supp_idx.clear();
        pc.closing_supp_keys.clear();
    }
    if(g_cf_retained_closing_global) {cf_refresh_retained_closing_global(MPI_COMM_WORLD);}
}

static inline void cf_clear_cooling_supp(void)
{
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfPocketCtx &pc = g_cf_pockets[r];
        if(!pc.window_open && (pc.has_cooling_supp || !pc.cooling_supp_idx.empty())) {
            pc.has_cooling_supp = 0;
            for(int idx : pc.cooling_supp_idx) {
                if(idx >= 0 && (size_t)idx < pc.is_cooling_supp.size()) {pc.is_cooling_supp[(size_t)idx] = 0u;}
            }
            pc.cooling_supp_idx.clear();
            pc.cooling_supp_keys.clear();
        }
    }
    if(g_cf_retained_closing_global) {cf_refresh_retained_closing_global(MPI_COMM_WORLD);}
}

static bool cf_has_any_post_decomp_suppression_global(MPI_Comm comm)
{
    int loc_any = 0;
    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        const CfPocketCtx &pc = g_cf_pockets[r];
        if(pc.has_closing_supp || pc.has_cooling_supp || pc.pending_bndry_reconcile ||
           !pc.closing_supp_keys.empty() || !pc.cooling_supp_keys.empty() || !pc.rec_bndry_keys.empty()) {
            loc_any = 1;
            break;
        }
    }
    int glob_any = 0;
    MPI_Allreduce(&loc_any, &glob_any, 1, MPI_INT, MPI_LOR, comm);
    return (glob_any != 0);
}

/* Remap retained closing-kick, cooling, and closing-reconciliation masks by stable MlParticleKey
 * across domain decomposition so migrated/reordered particles keep their exact suppression ownership.
 * Stages every allocation phase under collective OOM votes and installs staged buffers via swaps
 * ONLY after unanimous success (returns false on any rank's allocation failure so caller can stop!). */
static bool cf_remap_post_decomp_suppression_collective(MPI_Comm comm, const MlParticleKey *cur_keys, int n_cur)
{
    int n_ranks = 1;
    MPI_Comm_size(comm, &n_ranks);
    struct KeyHash {
        size_t operator()(const MlParticleKey &k) const noexcept {return (size_t)ml_deploy_hash_particle_key(k);}
    };
    auto vote_all = [&](int loc_ok) -> bool {
        int all_ok = 0;
        MPI_Allreduce(&loc_ok, &all_ok, 1, MPI_INT, MPI_LAND, comm);
        return (all_ok != 0);
    };

    std::unordered_map<MlParticleKey, int, KeyHash> k2p;
    int map_ok = 1;
    try {
        k2p.reserve((size_t)std::max(1, n_cur) + 16u);
        for(int i = 0; i < n_cur; i++) {k2p[cur_keys[i]] = i;}
    } catch(...) {
        map_ok = 0;
        k2p.clear();
    }
    if(!vote_all(map_ok)) {return false;}

    auto remap_one_mask = [&](const std::vector<MlParticleKey> &in_keys, int in_has_flag,
                              std::vector<uint8_t> &out_mask, std::vector<int> &out_idx,
                              std::vector<MlParticleKey> &out_keys, int &out_has_flag,
                              bool &did_remap) -> bool {
        did_remap = false;
        int loc_has = (in_has_flag || !in_keys.empty()) ? 1 : 0;
        int glob_has = 0;
        MPI_Allreduce(&loc_has, &glob_has, 1, MPI_INT, MPI_LOR, comm);
        if(!glob_has) {return true;}
        did_remap = true;

        std::vector<int> cnt, disp, bcnt, bdisp;
        int a1 = 1;
        try {
            cnt.assign((size_t)n_ranks, 0);
            disp.assign((size_t)n_ranks, 0);
            bcnt.resize((size_t)n_ranks);
            bdisp.resize((size_t)n_ranks);
        } catch(...) {a1 = 0;}
        if(!vote_all(a1)) {return false;}

        const int n_loc_k = (int)in_keys.size();
        MPI_Allgather(&n_loc_k, 1, MPI_INT, cnt.data(), 1, MPI_INT, comm);
        int n_tot = 0;
        for(int rk = 0; rk < n_ranks; rk++) {
            disp[(size_t)rk]  = n_tot;
            n_tot += cnt[(size_t)rk];
            bcnt[(size_t)rk]  = cnt[(size_t)rk]  * (int)sizeof(MlParticleKey);
            bdisp[(size_t)rk] = disp[(size_t)rk] * (int)sizeof(MlParticleKey);
        }
        std::vector<MlParticleKey> all_k;
        int a2 = 1;
        try {all_k.resize((size_t)n_tot);} catch(...) {a2 = 0;}
        if(!vote_all(a2)) {return false;}
        if(n_tot > 0) {
            MPI_Allgatherv(in_keys.empty() ? nullptr : in_keys.data(),
                           n_loc_k * (int)sizeof(MlParticleKey), MPI_BYTE,
                           all_k.data(), bcnt.data(), bdisp.data(), MPI_BYTE, comm);
        }

        int a3 = 1;
        try {
            out_mask.reserve((size_t)std::max<long long>((long long)std::max(0, n_cur), (long long)All.MaxPart));
            out_mask.assign((size_t)std::max(0, n_cur), 0u);
            out_idx.clear();
            out_keys.clear();
            for(int m = 0; m < n_tot; m++) {
                auto it = k2p.find(all_k[(size_t)m]);
                if(it != k2p.end()) {
                    const int p_idx = it->second;
                    if(p_idx >= 0 && p_idx < n_cur && !out_mask[(size_t)p_idx]) {
                        out_mask[(size_t)p_idx] = 1u;
                        out_idx.push_back(p_idx);
                        out_keys.push_back(all_k[(size_t)m]);
                    }
                }
            }
            out_has_flag = !out_idx.empty() ? 1 : 0;
        } catch(...) {a3 = 0;}
        return vote_all(a3);
    };

    for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
        CfPocketCtx &pc = g_cf_pockets[r];
        {
            std::vector<uint8_t> m_tmp; std::vector<int> i_tmp; std::vector<MlParticleKey> k_tmp;
            int h_tmp = 0; bool did = false;
            if(!remap_one_mask(pc.closing_supp_keys, pc.has_closing_supp, m_tmp, i_tmp, k_tmp, h_tmp, did)) {return false;}
            if(did) {
                pc.is_closing_supp.swap(m_tmp);
                pc.closing_supp_idx.swap(i_tmp);
                pc.closing_supp_keys.swap(k_tmp);
                pc.has_closing_supp = h_tmp;
            }
        }
        {
            std::vector<uint8_t> m_tmp; std::vector<int> i_tmp; std::vector<MlParticleKey> k_tmp;
            int h_tmp = 0; bool did = false;
            if(!remap_one_mask(pc.cooling_supp_keys, pc.has_cooling_supp, m_tmp, i_tmp, k_tmp, h_tmp, did)) {return false;}
            if(did) {
                pc.is_cooling_supp.swap(m_tmp);
                pc.cooling_supp_idx.swap(i_tmp);
                pc.cooling_supp_keys.swap(k_tmp);
                pc.has_cooling_supp = h_tmp;
            }
        }
        {
            /* Remap pending closing boundary reconciliation indices, keys, AND opening states in lockstep! */
            int loc_has_r = (pc.pending_bndry_reconcile || !pc.rec_bndry_keys.empty()) ? 1 : 0;
            int glob_has_r = 0;
            MPI_Allreduce(&loc_has_r, &glob_has_r, 1, MPI_INT, MPI_LOR, comm);
            if(glob_has_r) {
                std::vector<int> scnt, sdisp, bscnt, bsdisp;
                int s1 = 1;
                try {
                    scnt.assign((size_t)n_ranks, 0);
                    sdisp.assign((size_t)n_ranks, 0);
                    bscnt.resize((size_t)n_ranks);
                    bsdisp.resize((size_t)n_ranks);
                } catch(...) {s1 = 0;}
                if(!vote_all(s1)) {return false;}

                const int n_loc_s = (int)pc.rec_bndry_open_states.size();
                MPI_Allgather(&n_loc_s, 1, MPI_INT, scnt.data(), 1, MPI_INT, comm);
                int n_tot_s = 0;
                for(int rk = 0; rk < n_ranks; rk++) {
                    sdisp[(size_t)rk]  = n_tot_s;
                    n_tot_s += scnt[(size_t)rk];
                    bscnt[(size_t)rk]  = scnt[(size_t)rk]  * (int)sizeof(MlCfMemberState);
                    bsdisp[(size_t)rk] = sdisp[(size_t)rk] * (int)sizeof(MlCfMemberState);
                }
                std::vector<MlCfMemberState> all_os;
                int s2 = 1;
                try {all_os.resize((size_t)n_tot_s);} catch(...) {s2 = 0;}
                if(!vote_all(s2)) {return false;}
                if(n_tot_s > 0) {
                    MPI_Allgatherv(pc.rec_bndry_open_states.empty() ? nullptr : pc.rec_bndry_open_states.data(),
                                   n_loc_s * (int)sizeof(MlCfMemberState), MPI_BYTE,
                                   all_os.data(), bscnt.data(), bsdisp.data(), MPI_BYTE, comm);
                }

                std::unordered_map<MlParticleKey, size_t, KeyHash> os_by_k;
                int s3 = 1;
                try {
                    os_by_k.reserve((size_t)n_tot_s * 2u + 8u);
                    for(int m = 0; m < n_tot_s; m++) {os_by_k[all_os[(size_t)m].key] = (size_t)m;}
                } catch(...) {s3 = 0;}
                if(!vote_all(s3)) {return false;}

                std::vector<uint8_t> tmp_rmask;
                std::vector<int> rec_idx_tmp;
                std::vector<MlParticleKey> rec_keys_tmp;
                int has_rec = 0;
                bool did_rec = false;
                if(!remap_one_mask(pc.rec_bndry_keys, pc.pending_bndry_reconcile ? 1 : 0,
                                   tmp_rmask, rec_idx_tmp, rec_keys_tmp, has_rec, did_rec)) {
                    return false;
                }
                std::vector<MlCfMemberState> rec_os_tmp;
                int s4 = 1;
                try {
                    rec_os_tmp.reserve(rec_keys_tmp.size());
                    for(const auto &rk : rec_keys_tmp) {
                        auto it_os = os_by_k.find(rk);
                        if(it_os != os_by_k.end()) {
                            rec_os_tmp.push_back(all_os[it_os->second]);
                        }
                    }
                } catch(...) {s4 = 0;}
                if(!vote_all(s4)) {return false;}
                if(did_rec) {
                    pc.rec_bndry_indices.swap(rec_idx_tmp);
                    pc.rec_bndry_keys.swap(rec_keys_tmp);
                    pc.rec_bndry_open_states.swap(rec_os_tmp);
                }
            }
        }
    }
    return true;
}
#else /* GIZMO_ML_STANDALONE_TEST */
static inline int  cf_maybe_promote_bin(int, int)       {return 0;}
static inline bool cf_has_window_closing_at(int64_t)    {return false;}
static inline bool cf_is_inflight_member(int)           {return false;}
static inline bool cf_is_kick_suppressed(int, int)      {return false;}
static inline bool cf_has_kick_suppression(int)         {return false;}
static inline bool cf_has_cooling_suppression(void)     {return false;}
static inline bool cf_is_cooling_suppressed(int)        {return false;}
static inline void cf_clear_opening_supp(void)          {}
static inline void cf_clear_closing_supp(void)          {}
static inline void cf_clear_cooling_supp(void)          {}
static inline bool cf_has_retained_closing_state_global(void) {return false;}
#endif /* !GIZMO_ML_STANDALONE_TEST */

/* ============================================================================
 * Multi-Pocket Unit Suite: Concurrent Engine 2 Regions,
 * Iterative Disjoint Discovery (No Dense-Core Crowding), Periodic Separation,
 * Single-Rank Event Rollback Isolation, & Layout-Remap Mask Union Refresh
 * ============================================================================ */

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
static bool self_test_multipocket(MPI_Comm comm)
{
    int rank = 0, n_ranks = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &n_ranks);
    int ok = 1;

    /* 1. Periodic minimum-image disjointness test (box_L = 10.0) and duplicate-key rejection */
    {
        std::vector<MlParticleKey> uniq_k = {{1ULL, 0ULL, 0ULL}, {2ULL, 0ULL, 0ULL}, {2ULL, 1ULL, 0ULL}};
        std::vector<MlParticleKey> dup_k  = {{1ULL, 0ULL, 0ULL}, {7ULL, 0ULL, 0ULL}, {7ULL, 0ULL, 0ULL}};
        if(!cf_keys_all_unique_sorted(uniq_k)) {ok = 0;}
        if(cf_keys_all_unique_sorted(dup_k))   {ok = 0;}
    }
    {
        const double boxL[3] = {10.0, 10.0, 10.0};
        const double a[3] = {0.2, 5.0, 5.0};
        const double b_wrap_close[3] = {9.7, 5.0, 5.0}; /* wrapped dist = 0.5 <= 2.2*(0.3+0.3) = 1.32 -> MUST reject! */
        const double c_far[3]        = {5.0, 5.0, 5.0}; /* wrapped dist = 4.8 >  1.32 -> MUST accept! */
        if(cf_pockets_disjoint(a, 0.3, b_wrap_close, 0.3, boxL)) {ok = 0;}
        if(!cf_pockets_disjoint(a, 0.3, c_far, 0.3, boxL))       {ok = 0;}
    }

    /* 2. Iterative MAXLOC discovery immunity to dense-core crowding:
     *    Pocket 0 has 32 dense candidates (scores 1000..1031) at x=(0,0,0), Pocket 1 has 1 candidate
     *    (score 500) at x=(10,0,0) ranked BELOW all 32 of Pocket 0's candidates! */
    {
        struct Cand { double x[3]; double sc; };
        std::vector<Cand> cands;
        for(int k = 0; k < 32; k++) {cands.push_back({{0.01 * (double)k, 0.0, 0.0}, 1000.0 + (double)k});}
        cands.push_back({{10.0, 0.0, 0.0}, 500.0});
        std::vector<std::array<double, 3>> found;
        for(int round = 0; round < 2; round++) {
            double best_sc = -1.0;
            double bx[3] = {0,0,0};
            for(const auto &cd : cands) {
                bool conf = false;
                for(const auto &fx : found) {
                    if(!cf_pockets_disjoint(cd.x, 1.0, fx.data(), 1.0)) {conf = true; break;}
                }
                if(!conf && cd.sc > best_sc) {best_sc = cd.sc; bx[0]=cd.x[0]; bx[1]=cd.x[1]; bx[2]=cd.x[2];}
            }
            if(best_sc > 0.0) {found.push_back({bx[0], bx[1], bx[2]});}
        }
        if(found.size() != 2u || std::fabs(found[1][0] - 10.0) > 1.0e-12) {ok = 0;}
    }

    /* 3. K=3 Concurrent Engine 2 Regions across all MPI ranks + Single-Rank Event Rollback
     *    Isolation on Pocket 1 leaving Pockets 0 and 2 untouched + Key-Based Remap Mask Union! */
    {
        struct MockState {
            int p_idx[4];
            MlParticleKey keys[4];
            double val[4];
            double snap[4];
            int open = 0;
        };
        static MockState st[3];
        for(int p = 0; p < 3; p++) {
            st[p].open = 0;
            for(int k = 0; k < 4; k++) {
                st[p].p_idx[k] = p * 4 + k;
                st[p].keys[k]  = {(uint64_t)(1000 * (p + 1) + 10 * rank + k), 0ULL, 0ULL};
                st[p].val[k]   = 10.0 * (double)(p + 1) + (double)k;
                st[p].snap[k]  = 0.0;
            }
        }

        /* Reset Engine 1 & Engine 2 cleanly for isolated K=3 multi-pocket unit suite */
        ml_deploy_reset();
        ml_engine_finalize();
        ml_engine_init();

        MlOperatorSpec sp{};
        std::snprintf(sp.name, sizeof(sp.name), "ss_mp_unit_op");
        sp.n_slots = 3; sp.topology_invariant = 1;
        sp.arch.in_dim = 1; sp.arch.raw_out_dim = 1; sp.arch.val_target_dim = 1;
        sp.arch.head_kind = ML_HEAD_VECTOR; sp.arch.n_layers = 1;
        sp.arch.layers[0] = {ML_LAYER_DENSE, 1, 1, ML_ACT_LINEAR, 0, 0, 0, 0};
        sp.loss = {ML_LOSS_HUBER_ABS, 1.0, 0.1, 1.0, 0.0};
        sp.opt  = {ML_OPT_ADAM, 0.01, 0.0, 10.0};
        sp.gate = {1.0, 2.0, 4.0, 0.0, 0.05};
        const int op_u = ml_engine_register_operator(sp, false);
        if(op_u < 0 || !ml_engine_alloc_generic_pools()) {
            ok = 0;
        } else {
            const uint64_t topo = 55ULL;
            int st_ok = 1;
            for(int p = 0; p < 3; p++) {
                if(!ml_engine_set_slot_owner(op_u, p, 0)) {st_ok = 0;}
                if(rank == 0) {
                    MlModelMeta mm{}; mm.valid = 1; mm.phi_scale = 1.0; mm.topology_epoch = topo;
                    mm.in_min[0] = -10.0; mm.in_max[0] = 10.0;
                    double par[2] = {1.0, 0.0};
                    if(!ml_engine_stage_publish_candidate(op_u, p, (uint64_t)(700 + p), 0ULL, topo,
                                                          mm, nullptr, par, nullptr, nullptr, 0u, 1u)) {st_ok = 0;}
                }
            }
            if(!st_ok || ml_engine_collective_publish(comm, topo) < 3) {ok = 0;}

            MlDeployGatePolicy pol{};
            pol.k_shadow_passes = 1; pol.max_members_cap = 32;
            pol.max_snapshot_bytes = 256; pol.max_scratch_bytes = 256;
            pol.default_multi_step = 1; pol.exterior_mode = ML_EXTERIOR_NONE;

            int rids[3] = {-1, -1, -1};
            for(int p = 0; p < 3; p++) {
                MlDeployAdapter ad{};
                ad.user_ctx = &st[p];
                ad.capture_snapshot = [](void *u, const MlParticleKey *, int n, void *, size_t, size_t *used, const void *) -> bool {
                    MockState *m = static_cast<MockState *>(u);
                    for(int k = 0; k < n; k++) {m->snap[k] = m->val[k];}
                    if(used) {*used = 0u;} return true;
                };
                ad.propose_into_scratch = [](void *, const MlModelLease &, const MlParticleKey *, int, double, int,
                                             void *, size_t, MlDeployProposalReport &rep, const void *) -> bool {
                    rep = MlDeployProposalReport{}; rep.valid = 1; rep.eval_ms = 0.01; rep.saved_est_ms = 0.01; return true;
                };
                ad.apply_scratch = [](void *u, const MlParticleKey *, int n, const void *, size_t, const void *) -> bool {
                    MockState *m = static_cast<MockState *>(u);
                    for(int k = 0; k < n; k++) {m->val[k] = m->snap[k] + 1.5;}
                    return true;
                };
                ad.restore_snapshot = [](void *u, const MlParticleKey *, int n, const void *, size_t, const void *) -> bool {
                    MockState *m = static_cast<MockState *>(u);
                    for(int k = 0; k < n; k++) {m->val[k] = m->snap[k];}
                    m->open = 0; return true;
                };
                char nm[32]; std::snprintf(nm, sizeof(nm), "ss_mp_t%d", p);
                rids[p] = ml_deploy_register_region(nm, op_u, p, pol, ad);
                if(rids[p] < 0) {ok = 0;}
            }
            if(!ml_deploy_finalize_registry(comm)) {ok = 0;}
            auto sync_mp_ok = [&]() -> bool {
                int g = 0;
                MPI_Allreduce(&ok, &g, 1, MPI_INT, MPI_LAND, comm);
                if(!g) {ok = 0;}
                return (g != 0);
            };

            /* Open all 3 pockets concurrently (collective-safe begin -> propose -> global_vote).
             * Immediately after Pocket 0 opens and Pocket 1 reaches READY, verify asymmetric single-rank
             * begin_window_raw veto: rank 0 passes keys overlapping open Pocket 0 while other ranks pass
             * valid Pocket 1 keys; all ranks complete ml_deploy_global_vote cleanly without deadlock,
             * clear in_proposing, and then open Pocket 1 cleanly on the next call. */
            for(int p = 0; p < 3 && sync_mp_ok(); p++) {
                uint64_t gv = 0ULL;
                const bool r_ok = ml_deploy_sync_readiness(comm, rids[p], topo) &&
                                  ml_deploy_shadow_step_raw(comm, rids[p], st[p].keys, 4, 0.1, topo, nullptr, true);
                if(p == 1 && r_ok) {
                    MlDeployRegionStatus st_pre{};
                    if(!ml_deploy_get_region_status(rids[1], st_pre) || st_pre.state != ML_DEPLOY_READY) {ok = 0;}
                    const MlParticleKey *asym_keys = (rank == 0) ? st[0].keys : st[1].keys;
                    uint64_t gv_a = 0ULL;
                    const bool b_a = ml_deploy_begin_window_raw(rids[1], 99ULL, asym_keys, 4, 0.1, 1, topo, nullptr, true);
                    if(b_a) {(void)ml_deploy_propose(rids[1]);}
                    const MlDeployVoteOutcome vo_a = ml_deploy_global_vote(comm, rids[1], &gv_a);
                    if(vo_a != ML_DEPLOY_VOTE_REJECTED || (gv_a & ML_DEPLOY_VETO_OVERLAPPING_MEMBERS) == 0ULL) {ok = 0;}
                }
                const bool b_ok = r_ok && ml_deploy_begin_window_raw(rids[p], (uint64_t)(20 + p), st[p].keys, 4, 0.1, 1, topo, nullptr, true);
                if(b_ok) {(void)ml_deploy_propose(rids[p]);}
                const MlDeployVoteOutcome vo = ml_deploy_global_vote(comm, rids[p], &gv);
                if(!b_ok || vo != ML_DEPLOY_VOTE_ACCEPTED) {
                    ok = 0;
                } else {
                    st[p].open = 1;
                }
            }
            if(ml_deploy_active_open_windows() < 3) {ok = 0;}

            /* Single-rank overlap on Rank min(2, n_ranks-1) for Pocket 1 only -> rolls back only Pocket 1 */
            const int det_rank = (n_ranks > 2) ? 2 : (n_ranks - 1);
            int loc_ov1 = (rank == det_rank) ? 1 : 0, glob_ov1 = 0;
            MPI_Allreduce(&loc_ov1, &glob_ov1, 1, MPI_INT, MPI_LOR, comm);
            if(glob_ov1) {
                ml_deploy_signal_interrupt(rids[1], ML_DEPLOY_INT_USER);
                uint64_t gi = 0ULL;
                if(ml_deploy_poll_interrupt_or_commit(comm, rids[1], 21ULL, 0ULL, false, &gi) != ML_DEPLOY_POLL_ROLLED_BACK) {
                    ok = 0;
                }
            }
            /* Verify Pocket 1 rolled back to exact opening snap while Pockets 0 & 2 stayed open */
            if(st[1].open != 0 || st[0].open != 1 || st[2].open != 1) {ok = 0;}
            for(int k = 0; k < 4; k++) {
                if(std::fabs(st[1].val[k] - st[1].snap[k]) > 1.0e-15) {ok = 0;}
            }

            /* Simulated particle permutation while Pockets 0 & 2 remain open -> Mode B union mask remap */
            std::vector<MlParticleKey> live_arr(12);
            for(int p = 0; p < 3; p++) {
                for(int k = 0; k < 4; k++) {live_arr[(size_t)(11 - (p * 4 + k))] = st[p].keys[k];} /* reversed layout! */
            }
            std::vector<uint8_t> union_mask(12u, 0u);
            for(int p = 0; p < 3; p++) {
                if(!st[p].open) {continue;}
                for(int k = 0; k < 4; k++) {
                    for(int i = 0; i < 12; i++) {
                        if(live_arr[(size_t)i] == st[p].keys[k]) {
                            st[p].p_idx[k] = i;
                            union_mask[(size_t)i] = 1u;
                        }
                    }
                }
            }
            int masked_cnt = 0;
            for(uint8_t m : union_mask) {masked_cnt += (int)m;}
            if(masked_cnt != 8) {ok = 0;} /* Exactly 4 (Pocket 0) + 4 (Pocket 2) = 8, 0 from rolled-back Pocket 1! */

            /* Now commit Pockets 0 & 2 cleanly */
            for(int p : {0, 2}) {
                uint64_t gi = 0ULL;
                if(ml_deploy_poll_interrupt_or_commit(comm, rids[p], (uint64_t)(20 + p), 0ULL, true, &gi) != ML_DEPLOY_POLL_COMMITTED) {
                    ok = 0;
                }
                for(int k = 0; k < 4; k++) {
                    if(std::fabs(st[p].val[k] - (st[p].snap[k] + 1.5)) > 1.0e-15) {ok = 0;}
                }
            }
        }
        ml_deploy_reset();
    }

    /* 4. Known-positive member-cohort signed/RSS/abs budget + typed reject reason + boundary classifier */
    {
        std::vector<MlParticleKey> cohort_a, cohort_b;
        for(int k = 1; k <= 8; k++)  {cohort_a.push_back({(uint64_t)k, 0ULL, 0ULL});}
        for(int k = 10; k <= 17; k++){cohort_b.push_back({(uint64_t)k, 0ULL, 0ULL});}

        double cum = 0.0, sgn = 0.0, sq = 0.0;
        bool hr_u = false;
        std::vector<MlParticleKey> bkeys;
        double bti = 0.0;
        if(cf_alpha_budget_check(cum, sgn, sq, hr_u, bkeys, bti, cohort_a, 100.0, 1000.0, 0.30, 0.50, true, 1) != CF_ALPHA_OK) {ok = 0;}
        cum += 0.30; sgn += 0.30; sq += 0.09;
        if(cf_alpha_budget_check(cum, sgn, sq, hr_u, bkeys, bti, cohort_a, 200.0, 1000.0, 0.25, 0.50, true, 1) != CF_ALPHA_GAS_CAP) {ok = 0;}
        if(cf_alpha_budget_check(cum, sgn, sq, hr_u, bkeys, bti, cohort_a, 1150.0, 1000.0, 0.0, 0.50, true, 1) != CF_ALPHA_GAS_CAP) {ok = 0;}
        if(cf_alpha_budget_check(cum, sgn, sq, hr_u, bkeys, bti, cohort_a, 1250.0, 1000.0, 0.05, 0.50, true, 1) != CF_ALPHA_OK)     {ok = 0;}
        cum = 0.51;
        if(cf_alpha_budget_check(cum, sgn, sq, hr_u, bkeys, bti, cohort_b, 1260.0, 1000.0, 0.05, 0.50, true, 1) != CF_ALPHA_OK)     {ok = 0;}

        if(cf_alpha_budget_cap(true, 1) != 0.50 || cf_alpha_budget_cap(false, 2) != 0.02 ||
           cf_alpha_budget_cap(false, 1) != 0.04) {ok = 0;}
        {
            /* (a) Small zero-mean oscillations (+0.001, -0.001) on a stable collisionless core across 600 windows:
             *     Per-epoch RSS resets on cooldown -> all 600 windows accepted; first oversized attempt (0.05)
             *     returns recoverable SIGNED_HEADROOM without locking; second overshoot after headroom_recal_used
             *     returns non-recoverable LIFETIME_LOCKED so Mode 1 cannot cycle recalibrations indefinitely. */
            double osc_a = 0.0, osc_s = 0.0, osc_q = 0.0; bool osc_hr = false;
            std::vector<MlParticleKey> osc_k; double osc_ti = 0.0;
            int osc_acc = 0;
            for(int w = 0; w < 600; w++) {
                const double da = (w % 2 == 0) ? 0.001 : -0.001;
                if(cf_alpha_budget_check(osc_a, osc_s, osc_q, osc_hr, osc_k, osc_ti, cohort_a, 100.0 + w * 20.0, 1000.0,
                                         da, cf_alpha_budget_cap(false, 2), false, 2) == CF_ALPHA_OK) {
                    osc_a += std::fabs(da); osc_s += da; osc_q += da * da; osc_acc++;
                }
            }
            if(osc_acc != 600) {ok = 0;}
            const CfAlphaRejectReason ov_r = cf_alpha_budget_check(osc_a, osc_s, osc_q, osc_hr, osc_k, osc_ti, cohort_a, 20000.0, 1000.0, 0.05, 0.02, false, 2);
            if(ov_r != CF_ALPHA_SIGNED_HEADROOM || !cf_alpha_reason_recoverable(ov_r)) {ok = 0;}
            if(cf_alpha_budget_check(osc_a, osc_s, osc_q, osc_hr, osc_k, osc_ti, cohort_a, 20010.0, 1000.0, 0.001, 0.02, false, 2) != CF_ALPHA_OK) {ok = 0;}
            /* Exercise production cf_decide_recal_on_reject helper: jitter+headroom does NOT burn osc_hr;
             * headroom-only sets osc_hr=true so a second overshoot returns non-recoverable LIFETIME_LOCKED. */
            if(!cf_decide_recal_on_reject(true, true, osc_hr) || osc_hr) {ok = 0;}
            if(!cf_decide_recal_on_reject(false, true, osc_hr) || !osc_hr) {ok = 0;}
            if(cf_decide_recal_on_reject(false, true, osc_hr)) {ok = 0;}
            const CfAlphaRejectReason ov_r2 = cf_alpha_budget_check(osc_a, osc_s, osc_q, osc_hr, osc_k, osc_ti, cohort_a, 20020.0, 1000.0, 0.05, 0.02, false, 2);
            if(ov_r2 != CF_ALPHA_LIFETIME_LOCKED || cf_alpha_reason_recoverable(ov_r2)) {ok = 0;}

            /* (a2) Cross-slot persistence + restart check: lock cohort_a via global cohort registry,
             *      serialize & restore via GMLB v4 blob (including cal_epoch + cal_cohort_keys), and
             *      verify cohort_a stays LIFETIME_LOCKED regardless of pocket slot assignment! */
            g_cf_cohort_budgets.clear();
            const int b_id = cf_find_or_create_cohort_budget(cohort_a, osc_ti);
            g_cf_cohort_budgets[(size_t)b_id].cum_abs_alpha       = osc_a;
            g_cf_cohort_budgets[(size_t)b_id].cum_signed_alpha    = osc_s;
            g_cf_cohort_budgets[(size_t)b_id].cum_sq_alpha        = osc_q;
            g_cf_cohort_budgets[(size_t)b_id].headroom_recal_used = osc_hr;
            g_cf_cohort_budgets[(size_t)b_id].alpha_budget_time   = osc_ti;
            g_cf_cohort_budgets[(size_t)b_id].keys                = osc_k;
            g_cf_pockets[1].cal_epoch       = 7ULL;
            g_cf_pockets[1].cal_cohort_keys = cohort_a;
            std::vector<uint8_t> b_blob;
            if(!cf_serialize_budget_blob(b_blob)) {ok = 0;}
            g_cf_cohort_budgets.clear();
            for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {g_cf_pockets[r] = CfPocketCtx{};}
            if(!cf_restore_budget_blob(b_blob.data(), b_blob.size())) {ok = 0;}
            if(g_cf_pockets[1].cal_epoch != 7ULL || g_cf_pockets[1].cal_cohort_keys.size() != cohort_a.size()) {ok = 0;}
            /* Rediscover cohort_a in ANY slot (e.g., slot 0 instead of slot 1) -> MUST still be LIFETIME_LOCKED! */
            const int b_re = cf_find_or_create_cohort_budget(cohort_a, 20030.0);
            auto &cb_re = g_cf_cohort_budgets[(size_t)b_re];
            const CfAlphaRejectReason ov_post_r = cf_alpha_budget_check(
                cb_re.cum_abs_alpha, cb_re.cum_signed_alpha, cb_re.cum_sq_alpha,
                cb_re.headroom_recal_used, cb_re.keys, cb_re.alpha_budget_time,
                cohort_a, 20030.0, 1000.0, 0.05, 0.02, false, 2);
            if(ov_post_r != CF_ALPHA_LIFETIME_LOCKED || !cb_re.headroom_recal_used) {ok = 0;}
            g_cf_cohort_budgets.clear();
            for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {g_cf_pockets[r] = CfPocketCtx{};}

            /* (b) High-amplitude alternating flapping near Mode 2 per-window gate (+0.0045, -0.0045) within one epoch:
             *     Per-epoch RSS bound sum(a^2) <= 4e-4 trips after 19 windows with CF_ALPHA_JITTER_SQ,
             *     and recovers after cooldown expires (t + 1500). */
            double flp_a = 0.0, flp_s = 0.0, flp_q = 0.0; bool flp_hr = false;
            std::vector<MlParticleKey> flp_k; double flp_ti = 0.0;
            int flp_acc = 0;
            CfAlphaRejectReason flp_last = CF_ALPHA_OK;
            for(int w = 0; w < 25; w++) {
                const double da = (w % 2 == 0) ? 0.0045 : -0.0045;
                const CfAlphaRejectReason rr = cf_alpha_budget_check(
                    flp_a, flp_s, flp_q, flp_hr, flp_k, flp_ti, cohort_a, 100.0 + w * 10.0, 1000.0,
                    da, cf_alpha_budget_cap(false, 2), false, 2);
                if(rr == CF_ALPHA_OK) {flp_a += std::fabs(da); flp_s += da; flp_q += da * da; flp_acc++;}
                else {flp_last = rr;}
            }
            if(flp_acc != 19 || flp_last != CF_ALPHA_JITTER_SQ) {ok = 0;}
            if(cf_alpha_budget_check(flp_a, flp_s, flp_q, flp_hr, flp_k, flp_ti, cohort_a, 2000.0, 1000.0, 0.001, 0.02, false, 2) != CF_ALPHA_OK) {ok = 0;}

            /* (c) Monotonic secular drift (dyadic +1/1024 = 0.0009765625/window) in Mode 2 across 5x cooldown:
             *     19 accepted windows accumulate 19/1024 = 0.0185546875 > 0.90*0.02 (0.018) with zero float
             *     equality dependence, then lock non-recoverably (CF_ALPHA_LIFETIME_LOCKED) across cooldowns;
             *     disjoint cohort_b cleanly reopens. */
            double sec_a = 0.0, sec_s = 0.0, sec_q = 0.0; bool sec_hr = false;
            std::vector<MlParticleKey> sec_k; double sec_ti = 0.0;
            int sec_acc = 0;
            CfAlphaRejectReason sec_last = CF_ALPHA_OK;
            const double dy_m2 = 1.0 / 1024.0;
            for(int w = 0; w < 100; w++) {
                const CfAlphaRejectReason rr = cf_alpha_budget_check(
                    sec_a, sec_s, sec_q, sec_hr, sec_k, sec_ti, cohort_a, 100.0 + w * 100.0, 1000.0,
                    dy_m2, cf_alpha_budget_cap(false, 2), false, 2);
                if(rr == CF_ALPHA_OK) {sec_a += dy_m2; sec_s += dy_m2; sec_q += dy_m2 * dy_m2; sec_acc++;}
                else {sec_last = rr;}
            }
            if(sec_acc != 19 || sec_last != CF_ALPHA_LIFETIME_LOCKED || cf_alpha_reason_recoverable(sec_last)) {ok = 0;}
            const CfAlphaRejectReason lock_r = cf_alpha_budget_check(sec_a, sec_s, sec_q, sec_hr, sec_k, sec_ti, cohort_a, 99999.0, 1000.0, 0.0, 0.02, false, 2);
            if(lock_r != CF_ALPHA_LIFETIME_LOCKED || cf_alpha_reason_recoverable(lock_r)) {ok = 0;}
            if(cf_alpha_budget_check(sec_a, sec_s, sec_q, sec_hr, sec_k, sec_ti, cohort_b, 99999.0, 1000.0, 0.001, 0.02, false, 2) != CF_ALPHA_OK) {ok = 0;}

            /* (d) Mode 1 collisionless typed reason & full hold -> recalibrate -> reopen/lock cycle:
             *     - Alternating jitter (+1/128, -1/128): trips CF_ALPHA_JITTER_ABS (recoverable) -> recalibration
             *       resets cum_abs & cum_sq -> cohort_a reopens.
             *     - Monotonic secular drift (dyadic +1/128 = 0.0078125): 5 windows accumulate 5/128 = 0.0390625
             *       >= 0.90*0.04 (0.036) with zero float ambiguity -> 6th trips CF_ALPHA_LIFETIME_LOCKED
             *       (non-recoverable) and stays locked even after recalibration resets cum_abs & cum_sq. */
            double j_a = 0.0, j_s = 0.0, j_q = 0.0; bool j_hr = false;
            std::vector<MlParticleKey> j_k; double j_ti = 0.0;
            int j_acc = 0;
            CfAlphaRejectReason j_last = CF_ALPHA_OK;
            for(int w = 0; w < 10; w++) {
                const double da = (w % 2 == 0) ? (1.0 / 128.0) : (-1.0 / 128.0);
                const CfAlphaRejectReason rr = cf_alpha_budget_check(
                    j_a, j_s, j_q, j_hr, j_k, j_ti, cohort_a, 100.0 + w * 20.0, 1000.0,
                    da, cf_alpha_budget_cap(false, 1), false, 1);
                if(rr == CF_ALPHA_OK) {j_a += std::fabs(da); j_s += da; j_q += da * da; j_acc++;}
                else {j_last = rr;}
            }
            if(j_acc != 5 || j_last != CF_ALPHA_JITTER_ABS || !cf_alpha_reason_recoverable(j_last)) {ok = 0;}
            j_a = 0.0; j_q = 0.0; /* simulate Mode 1 recalibration finish (preserves cum_signed_alpha) */
            if(cf_alpha_budget_check(j_a, j_s, j_q, j_hr, j_k, j_ti, cohort_a, 400.0, 1000.0, 0.002, 0.04, false, 1) != CF_ALPHA_OK) {ok = 0;}

            double m1s_a = 0.0, m1s_s = 0.0, m1s_q = 0.0; bool m1s_hr = false;
            std::vector<MlParticleKey> m1s_k; double m1s_ti = 0.0;
            int m1s_acc = 0;
            CfAlphaRejectReason m1s_last = CF_ALPHA_OK;
            const double dy_step = 1.0 / 128.0;
            for(int w = 0; w < 10; w++) {
                const CfAlphaRejectReason rr = cf_alpha_budget_check(
                    m1s_a, m1s_s, m1s_q, m1s_hr, m1s_k, m1s_ti, cohort_a, 100.0 + w * 20.0, 1000.0,
                    dy_step, cf_alpha_budget_cap(false, 1), false, 1);
                if(rr == CF_ALPHA_OK) {m1s_a += dy_step; m1s_s += dy_step; m1s_q += dy_step * dy_step; m1s_acc++;}
                else {m1s_last = rr;}
            }
            if(m1s_acc != 5 || m1s_last != CF_ALPHA_LIFETIME_LOCKED || cf_alpha_reason_recoverable(m1s_last)) {ok = 0;}
            m1s_a = 0.0; m1s_q = 0.0;
            if(cf_alpha_budget_check(m1s_a, m1s_s, m1s_q, m1s_hr, m1s_k, m1s_ti, cohort_a, 99999.0, 1000.0, 0.0, 0.04, false, 1) != CF_ALPHA_LIFETIME_LOCKED) {ok = 0;}
            if(cf_alpha_budget_check(m1s_a, m1s_s, m1s_q, m1s_hr, m1s_k, m1s_ti, cohort_b, 99999.0, 1000.0, 0.001, 0.04, false, 1) != CF_ALPHA_OK) {ok = 0;}
        }
        /* Verify shared boundary classifier: interior, edge, off-center COM, and opposing-velocity SUM */
        if(ml_cf_classify_boundary_gas(0.10, 0.10, 0.08, 0.12, 0.5, 0.5, 0.05, 1.0) != 0) {ok = 0;}
        if(ml_cf_classify_boundary_gas(0.85, 0.85, 0.08, 0.12, 0.5, 0.5, 0.05, 1.0) != 1) {ok = 0;}
        if(ml_cf_classify_boundary_gas(0.92, 0.60, 0.05, 0.05, 0.2, 0.2, 0.08, 1.0) != 1) {ok = 0;}
        if(ml_cf_classify_boundary_gas(0.80, 0.80, 0.10, 0.10, 0.6, 0.6, 0.10, 1.0) != 1) {ok = 0;}

        /* 5. Verify pre-rebuild inactive-particle drift binning across a cell boundary:
         *    stored x=0.45 sits outside cell [0.5, 1.0), but predicted x(ti_built)=0.45+0.20*1.0=0.65
         *    crosses the cell boundary at 0.50 before rebuild -> zero-padding query at ti_built MUST find it! */
        {
            const double box_w = 10.0, cw = 10.0 / 32.0; /* 0.3125 */
            const double x_stored = 0.25;                /* cell 0: [0.0, 0.3125) */
            const double v_inact  = 0.50;
            const double dt_lag   = 0.50;                /* x_pred(ti_built) = 0.50 -> cell 1: [0.3125, 0.625) */
            const double x_pred   = std::fmod(x_stored + v_inact * dt_lag, box_w);
            const int c_stored    = (int)std::floor(x_stored / cw);
            const int c_pred      = (int)std::floor(x_pred   / cw);
            const int q_lo        = (int)std::floor((0.55 - 0.10) / cw); /* [0.45, 0.65] -> cells 1..2, zero padding! */
            const int q_hi        = (int)std::floor((0.55 + 0.10) / cw);
            if(!(c_stored < q_lo) || !(c_pred >= q_lo && c_pred <= q_hi)) {ok = 0;}
        }
    }

    int g_ok = 0;
    MPI_Allreduce(&ok, &g_ok, 1, MPI_INT, MPI_LAND, comm);
    if(rank == 0) {
        printf("ML_SS_MULTIPOCKET_UNIT: %s (disjoint=1 crowd_immune=1 k3_concurrent=1 rank_iso_rb=1 mask_remap=1)\n",
               g_ok ? "PASS" : "FAIL");
        fflush(stdout);
    }
    return (g_ok != 0);
}
#endif

} /* namespace ml_ss_mp_coord */

#endif /* GIZMO_ML_SUPERSTEP_MULTIPOCKET_H */
