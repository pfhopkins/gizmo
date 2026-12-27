#include <Kokkos_Core.hpp>
#include "ml_deploy_engine.h"

#ifdef ML_NEURAL_POTENTIAL

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

/* Global fast-path counter visible to inline ml_deploy_write_fence_hit_and_signal(). */
int g_ml_deploy_active_open_windows = 0;

namespace {

using SteadyClock = std::chrono::steady_clock;

static uint64_t double_to_u64_bits(double v)
{
    uint64_t u = 0;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static double elapsed_ms_since(SteadyClock::time_point t0)
{
    const auto dt = SteadyClock::now() - t0;
    return std::chrono::duration<double, std::milli>(dt).count();
}

static size_t next_pow2_at_least(size_t n)
{
    size_t p = 16u;
    while(p < n && p < (1ULL << 24)) {p <<= 1;}
    return p;
}

static void fence_exec_if_needed(const void *fg_exec_space, bool host_sync_only)
{
    if(host_sync_only || fg_exec_space == nullptr) {return;}
#ifdef KOKKOS_CORE_HPP
    static_cast<const Kokkos::DefaultExecutionSpace *>(fg_exec_space)->fence();
#endif
}

struct MemberHashEntry
{
    MlParticleKey key{};
    uint8_t       occupied = 0;
};

struct MemberHashTable
{
    std::vector<MemberHashEntry> table;
    std::vector<uint32_t>        occupied_slots;
    size_t                       mask = 0;

    void init_capacity(uint32_t max_members)
    {
        const size_t cap = 2u * next_pow2_at_least((size_t)std::max<uint32_t>(16u, max_members));
        table.assign(cap, MemberHashEntry{});
        occupied_slots.clear();
        occupied_slots.reserve((size_t)max_members);
        mask = cap - 1u;
    }

    /* Strict worst-case O(M_local) clear touching ONLY occupied slots. */
    void clear_fast(void)
    {
        for(uint32_t idx : occupied_slots) {
            table[idx].occupied = 0;
        }
        occupied_slots.clear();
    }

    bool insert(const MlParticleKey &key)
    {
        if(table.empty()) {return false;}
        size_t pos = (size_t)ml_deploy_hash_particle_key(key) & mask;
        for(int probe = 0; probe < ML_DEPLOY_MAX_PROBE; probe++) {
            MemberHashEntry &e = table[pos];
            if(!e.occupied) {
                e.key      = key;
                e.occupied = 1;
                occupied_slots.push_back((uint32_t)pos);
                return true;
            }
            if(e.key == key) {return true;} /* idempotent duplicate key */
            pos = (pos + 1u) & mask;
        }
        return false; /* exceeded ML_DEPLOY_MAX_PROBE = 16 */
    }

    bool contains(const MlParticleKey &key, int &probes_out) const
    {
        probes_out = 0;
        if(table.empty() || occupied_slots.empty()) {return false;}
        size_t pos = (size_t)ml_deploy_hash_particle_key(key) & mask;
        for(int probe = 0; probe < ML_DEPLOY_MAX_PROBE; probe++) {
            probes_out = probe + 1;
            const MemberHashEntry &e = table[pos];
            if(!e.occupied) {return false;}
            if(e.key == key) {return true;}
            pos = (pos + 1u) & mask;
        }
        return false;
    }
};

struct MlDeployRegionState
{
    bool               used                  = false;
    int                region_id             = -1;
    int                op_id                 = -1;
    int                slot_id               = -1;
    uint8_t            op_topology_invariant = 0;
    char               name[32]              = {0};
    char               op_name[32]           = {0};
    MlDeployGatePolicy policy{};
    uint64_t           policy_hash           = 0;
    MlDeployAdapter    adapter{};

    /* Replicated lifecycle & economics (updated ONLY from globally reduced quantities). */
    int                state                 = ML_DEPLOY_TRAINING;
    MlModelIdentity    verified_id{};
    MlModelIdentity    pending_verify_id{};
    int                shadow_passes         = 0;
    int                consec_rejections     = 0;
    int                cooldown_steps        = 0;
    int                cooldown_remaining    = 0;
    uint64_t           last_veto_mask        = 0;
    uint64_t           last_interrupt_mask   = 0;
    MlDeployEconomics  econ{};

    /* Bounded retained per-region scratch & sparse member hash (preallocated at registration). */
    MemberHashTable            member_hash;
    std::vector<MlParticleKey> local_keys;
    std::vector<uint8_t>       snap_buf;
    std::vector<uint8_t>       scratch_buf;
    size_t                     snap_bytes    = 0;
    size_t                     scratch_bytes = 0;

    /* Active transaction state (PROPOSING or OPEN_WINDOW). */
    bool                   in_proposing         = false;
    bool                   proposal_completed   = false;
    bool                   exterior_published   = false;
    bool                   local_fence_fault    = false;
    MlDeployTxnDesc        active_desc{};
    MlModelLease           active_lease{};
    const void            *active_fg_exec       = nullptr;
    bool                   active_host_sync     = false;
    uint64_t               local_veto_mask      = 0;
    uint64_t               local_interrupt_mask = 0;
    double                 local_eval_ms        = 0.0;
    double                 local_saved_est_ms   = 0.0;
    double                 agreed_saved_est_ms  = 0.0;
    MlDeployProposalReport local_report{};
};

static MlDeployRegionState g_regions[ML_DEPLOY_MAX_REGIONS];
static int                 g_n_regions              = 0;
static bool                g_registry_finalized     = false;
static bool                g_fatal_recovery_fault   = false;
static int                 g_active_proposing_region = -1;
static int                 g_active_exterior_windows = 0;
static int                 g_open_region_stack[ML_DEPLOY_MAX_REGIONS]; /* open order; rollback pops LIFO */
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
static int                 g_last_fence_probes      = 0;
#endif

/* GMLD v1 staged restart state (never mutates live g_regions during file-turn read). */
enum GmldStageStatus : int {
    GMLD_STAGE_NONE    = 0,
    GMLD_STAGE_EOF     = 1,
    GMLD_STAGE_OK      = 2,
    GMLD_STAGE_CORRUPT = 3
};

struct GmldRecord
{
    char     region_name[32] = {0};
    char     op_name[32]     = {0};
    int32_t  slot_id         = -1;
    int32_t  state           = 0;
    int32_t  shadow_passes   = 0;
    int32_t  consec_rej      = 0;
    int32_t  cooldown_steps  = 0;
    int32_t  cooldown_rem    = 0;
    uint64_t policy_hash     = 0;
    uint64_t ver_gen         = 0;
    uint64_t ver_topo        = 0;
    uint64_t ver_hash        = 0;
    uint64_t pend_gen        = 0;
    uint64_t pend_topo       = 0;
    uint64_t pend_hash       = 0;
    uint64_t econ_u64[6]     = {0};
    double   econ_f64[3]     = {0.0};
};

struct GmldStaged
{
    int                     status = GMLD_STAGE_NONE;
    std::vector<GmldRecord> recs;
    std::vector<uint8_t>    blob;
    uint64_t                digest = 0;
};

static GmldStaged g_staged_gmld;
static MlDeployBeforeRestartHookFn g_before_restart_hook       = nullptr;
static MlDeployBeforeRestartHookFn g_after_restart_drain_hook  = nullptr;
static void                       *g_before_restart_ctx        = nullptr;
static MlDeploySaveBlobHookFn      g_restart_save_blob_fn = nullptr;
static MlDeployLoadBlobHookFn      g_restart_load_blob_fn = nullptr;
static void                       *g_restart_blob_ctx     = nullptr;

static bool valid_region_id(int region_id)
{
    return region_id >= 0 && region_id < g_n_regions && g_regions[region_id].used;
}

static bool topo_epoch_matches(const MlDeployRegionState &r, uint64_t model_topo, uint64_t current_topo)
{
    if(r.op_topology_invariant != 0) {
        return ml_engine_topology_epoch_not_future(model_topo, current_topo);
    }
    return model_topo == current_topo;
}

static void push_open_window(MlDeployRegionState &r)
{
    g_open_region_stack[g_ml_deploy_active_open_windows++] = r.region_id;
    if(r.policy.exterior_mode != ML_EXTERIOR_NONE) {g_active_exterior_windows++;}
}

static void remove_open_window(MlDeployRegionState &r)
{
    for(int i = 0; i < g_ml_deploy_active_open_windows; i++) {
        if(g_open_region_stack[i] == r.region_id) {
            for(int j = i + 1; j < g_ml_deploy_active_open_windows; j++) {
                g_open_region_stack[j - 1] = g_open_region_stack[j];
            }
            g_ml_deploy_active_open_windows--;
            if(r.policy.exterior_mode != ML_EXTERIOR_NONE && g_active_exterior_windows > 0) {
                g_active_exterior_windows--;
            }
            break;
        }
    }
}

static void clear_txn_resources(MlDeployRegionState &r, bool already_fenced = false)
{
    /* Always fence active execution space before recycling snap_buf / scratch_buf / local_keys
     * unless callers have already collectively confirmed completion of all foreground work. */
    if(!already_fenced) {
        fence_exec_if_needed(r.active_fg_exec, r.active_host_sync);
    }
    r.member_hash.clear_fast();
    r.local_keys.clear();
    r.snap_bytes    = 0;
    r.scratch_bytes = 0;
    if(r.active_lease.active) {
        (void)ml_engine_release_lease_raw(r.active_lease, r.active_host_sync ? nullptr : r.active_fg_exec);
    }
    r.in_proposing         = false;
    r.proposal_completed   = false;
    r.exterior_published   = false;
    r.local_fence_fault    = false;
    if(g_active_proposing_region == r.region_id) {g_active_proposing_region = -1;}
    r.active_desc          = MlDeployTxnDesc{};
    r.active_fg_exec       = nullptr;
    r.active_host_sync     = false;
    r.local_veto_mask      = 0;
    r.local_interrupt_mask = 0;
    r.local_eval_ms        = 0.0;
    r.local_saved_est_ms   = 0.0;
    r.agreed_saved_est_ms  = 0.0;
    r.local_report         = MlDeployProposalReport{};
}

/* Discard rank-local PROPOSING scratch/snapshot/hash/lease WITHOUT calling restore_snapshot
 * and WITHOUT mutating any region's replicated lifecycle state or counters.
 * If r.local_fence_fault is latched, retain buffers & leases until safe shutdown! */
static void discard_proposing_local(MlDeployRegionState &r, bool already_fenced = false)
{
    if(!r.in_proposing) {return;}
    if(r.local_fence_fault) {
        r.in_proposing       = false;
        r.proposal_completed = false;
        r.exterior_published = false;
        if(g_active_proposing_region == r.region_id) {g_active_proposing_region = -1;}
        g_fatal_recovery_fault = true;
        return;
    }
    clear_txn_resources(r, already_fenced);
}

static void abandon_model_identity_to_training(MlDeployRegionState &r)
{
    r.verified_id        = MlModelIdentity{};
    r.pending_verify_id  = MlModelIdentity{};
    r.shadow_passes      = 0;
    r.consec_rejections  = 0;
    r.cooldown_steps     = 0;
    r.cooldown_remaining = 0;
    r.state              = ML_DEPLOY_TRAINING;
}

static void discard_all_proposing_local(bool already_fenced = false)
{
    for(int i = 0; i < g_n_regions; i++) {
        if(g_regions[i].used && g_regions[i].in_proposing) {
            discard_proposing_local(g_regions[i], already_fenced);
        }
    }
    g_active_proposing_region = -1;
}

static bool has_overlapping_open_members(const MlDeployRegionState &r)
{
    int dummy_probes = 0;
    for(const MlParticleKey &k : r.local_keys) {
        for(int o = 0; o < g_ml_deploy_active_open_windows; o++) {
            const MlDeployRegionState &open_r = g_regions[g_open_region_stack[o]];
            if(open_r.region_id == r.region_id) {continue;}
            if(open_r.member_hash.contains(k, dummy_probes)) {return true;}
        }
    }
    return false;
}

static bool drain_released_deferred_writes_collective(MPI_Comm comm)
{
    bool ok_drain_loc = true;
    for(int i = 0; i < g_n_regions; i++) {
        MlDeployRegionState &r = g_regions[i];
        if(r.used && r.adapter.drain_deferred_writes) {
            if(!r.adapter.drain_deferred_writes(r.adapter.user_ctx)) {ok_drain_loc = false;}
        }
    }
    int ok_i = ok_drain_loc ? 1 : 0, ok_all = 0;
    MPI_Allreduce(&ok_i, &ok_all, 1, MPI_INT, MPI_LAND, comm);
    if(!ok_all) {g_fatal_recovery_fault = true;}
    return ok_all != 0;
}

static void apply_replicated_rejection_and_cooldown(MlDeployRegionState &r, uint64_t reason_mask, bool force_fallback)
{
    r.last_veto_mask = reason_mask;
    /* Never promote a non-READY region (e.g. TRAINING / SHADOW_VERIFY / FALLBACK) to READY
     * or charge model rejections on an admission refusal! */
    if(!force_fallback && r.state != ML_DEPLOY_READY) {return;}
    r.consec_rejections++;
    if(force_fallback || r.consec_rejections >= r.policy.max_consec_rejections) {
        const int next_cd = (r.cooldown_steps <= 0)
                          ? r.policy.cooldown_min_steps
                          : (int)std::min<int64_t>((int64_t)r.policy.cooldown_max_steps,
                                                   (int64_t)r.cooldown_steps * 2LL);
        r.cooldown_steps     = std::max(1, next_cd);
        r.cooldown_remaining = r.cooldown_steps;
        r.state              = ML_DEPLOY_FALLBACK_AND_RETRAIN;
        if(r.adapter.on_retrain_requested) {
            r.adapter.on_retrain_requested(r.adapter.user_ctx, r.region_id, reason_mask);
        }
    } else {
        r.state = ML_DEPLOY_READY;
    }
}

static uint64_t validate_proposal_report(const MlDeployGatePolicy &pol, const MlDeployProposalReport &rep)
{
    uint64_t v = rep.veto_mask;
    if(!rep.valid) {v |= ML_DEPLOY_VETO_PROPOSAL_FAILED;}
    if(rep.scratch_bytes_used > pol.max_scratch_bytes) {v |= ML_DEPLOY_VETO_CAPACITY;}
    if(!std::isfinite(rep.rel_residual) || rep.rel_residual < 0.0 || rep.rel_residual > pol.max_rel_residual) {
        v |= ML_DEPLOY_VETO_RESIDUAL;
    }
    if(!std::isfinite(rep.energy_rel_err) || rep.energy_rel_err < 0.0 || rep.energy_rel_err > pol.max_energy_rel_err) {
        v |= ML_DEPLOY_VETO_CONSERVATION;
    }
    if(!std::isfinite(rep.momentum_rel_err) || rep.momentum_rel_err < 0.0 || rep.momentum_rel_err > pol.max_momentum_rel_err) {
        v |= ML_DEPLOY_VETO_CONSERVATION;
    }
    if(!std::isfinite(rep.mass_rel_err) || rep.mass_rel_err < 0.0 || rep.mass_rel_err > pol.max_mass_rel_err) {
        v |= ML_DEPLOY_VETO_CONSERVATION;
    }
    return v;
}

/* Symmetric 3-stage MPI-free collective finalization protocol shared identically by
 * ml_deploy_shadow_step_raw() and ml_deploy_global_vote(). All adapter callbacks remain
 * strictly MPI-free; Engine 2 enforces device fences, finite checks, collective ok/count
 * agreement, and post-projection report validation before returning. */
static uint64_t run_collective_finalization_stages(
    MPI_Comm comm, MlDeployRegionState &r,
    const MlParticleKey *keys, int n_local,
    void *scratch_buf, size_t scratch_bytes,
    MlDeployProposalReport &rep,
    const void *fg_exec, bool host_sync_only,
    bool &fence_fault_out)
{
    fence_fault_out = false;
    if(!r.adapter.reduce_scratch_moments &&
       !r.adapter.apply_collective_projection &&
       !r.adapter.finalize_post_metrics) {
        return 0ULL;
    }

    double loc_s1[ML_DEPLOY_MAX_COLLECTIVE_DOUBLES]  = {0.0};
    double glob_s1[ML_DEPLOY_MAX_COLLECTIVE_DOUBLES] = {0.0};
    int n1 = 0;
    if(r.adapter.reduce_scratch_moments) {
        bool ok1 = false;
        bool f1_ok = true;
        try {
            ok1 = r.adapter.reduce_scratch_moments(
                r.adapter.user_ctx, keys, n_local, scratch_buf, scratch_bytes,
                loc_s1, &n1, fg_exec);
        } catch(...) {
            ok1 = false;
        }
        try {
            fence_exec_if_needed(fg_exec, host_sync_only);
        } catch(...) {
            f1_ok = false;
        }
        if(!ok1 || !f1_ok || n1 < 0 || n1 > ML_DEPLOY_MAX_COLLECTIVE_DOUBLES) {
            ok1 = false;
            n1  = -1;
        } else {
            for(int k = 0; k < n1; k++) {
                if(!std::isfinite(loc_s1[k])) {ok1 = false; break;}
            }
        }
        const int chk_in[3] = {ok1 ? 1 : 0, ok1 ? n1 : -1, f1_ok ? 1 : 0};
        int chk_mn[3] = {0, 0, 0}, chk_mx[3] = {0, 0, 0};
        MPI_Allreduce(chk_in, chk_mn, 3, MPI_INT, MPI_MIN, comm);
        MPI_Allreduce(chk_in, chk_mx, 3, MPI_INT, MPI_MAX, comm);
        if(chk_mn[2] == 0) {fence_fault_out = true; g_fatal_recovery_fault = true; return ML_DEPLOY_VETO_PROPOSAL_FAILED;}
        if(chk_mn[0] == 0) {return ML_DEPLOY_VETO_PROPOSAL_FAILED;}
        if(chk_mn[1] != chk_mx[1]) {return ML_DEPLOY_VETO_PROTOCOL_MISMATCH;}
        if(n1 > 0) {
            MPI_Allreduce(loc_s1, glob_s1, n1, MPI_DOUBLE, MPI_SUM, comm);
            for(int k = 0; k < n1; k++) {
                if(!std::isfinite(glob_s1[k])) {return ML_DEPLOY_VETO_CONSERVATION;}
            }
        }
    }

    double loc_s2[ML_DEPLOY_MAX_COLLECTIVE_DOUBLES]  = {0.0};
    double glob_s2[ML_DEPLOY_MAX_COLLECTIVE_DOUBLES] = {0.0};
    int n2 = 0;
    if(r.adapter.apply_collective_projection) {
        bool ok2 = false;
        bool f2_ok = true;
        try {
            ok2 = r.adapter.apply_collective_projection(
                r.adapter.user_ctx, keys, n_local, glob_s1, n1,
                scratch_buf, scratch_bytes, loc_s2, &n2, fg_exec);
        } catch(...) {
            ok2 = false;
        }
        try {
            fence_exec_if_needed(fg_exec, host_sync_only);
        } catch(...) {
            f2_ok = false;
        }
        if(!ok2 || !f2_ok || n2 < 0 || n2 > ML_DEPLOY_MAX_COLLECTIVE_DOUBLES) {
            ok2 = false;
            n2  = -1;
        } else {
            for(int k = 0; k < n2; k++) {
                if(!std::isfinite(loc_s2[k])) {ok2 = false; break;}
            }
        }
        const int chk_in[3] = {ok2 ? 1 : 0, ok2 ? n2 : -1, f2_ok ? 1 : 0};
        int chk_mn[3] = {0, 0, 0}, chk_mx[3] = {0, 0, 0};
        MPI_Allreduce(chk_in, chk_mn, 3, MPI_INT, MPI_MIN, comm);
        MPI_Allreduce(chk_in, chk_mx, 3, MPI_INT, MPI_MAX, comm);
        if(chk_mn[2] == 0) {fence_fault_out = true; g_fatal_recovery_fault = true; return ML_DEPLOY_VETO_PROPOSAL_FAILED;}
        if(chk_mn[0] == 0) {return ML_DEPLOY_VETO_PROPOSAL_FAILED;}
        if(chk_mn[1] != chk_mx[1]) {return ML_DEPLOY_VETO_PROTOCOL_MISMATCH;}
        if(n2 > 0) {
            MPI_Allreduce(loc_s2, glob_s2, n2, MPI_DOUBLE, MPI_SUM, comm);
            for(int k = 0; k < n2; k++) {
                if(!std::isfinite(glob_s2[k])) {return ML_DEPLOY_VETO_CONSERVATION;}
            }
        }
    } else {
        n2 = n1;
        for(int k = 0; k < n1; k++) {glob_s2[k] = glob_s1[k];}
    }

    if(r.adapter.finalize_post_metrics) {
        bool ok3 = false;
        bool f3_ok = true;
        try {
            ok3 = r.adapter.finalize_post_metrics(
                r.adapter.user_ctx, keys, n_local, glob_s2, n2,
                scratch_buf, scratch_bytes, rep, fg_exec);
        } catch(...) {
            ok3 = false;
        }
        try {
            fence_exec_if_needed(fg_exec, host_sync_only);
        } catch(...) {
            f3_ok = false;
        }
        int f3_loc = f3_ok ? 1 : 0, f3_all = 0;
        MPI_Allreduce(&f3_loc, &f3_all, 1, MPI_INT, MPI_LAND, comm);
        if(!f3_all) {fence_fault_out = true; g_fatal_recovery_fault = true; return ML_DEPLOY_VETO_PROPOSAL_FAILED;}
        const uint64_t v3_loc = ok3 ? validate_proposal_report(r.policy, rep)
                                    : ML_DEPLOY_VETO_PROPOSAL_FAILED;
        uint64_t v3_glob = 0ULL;
        MPI_Allreduce(&v3_loc, &v3_glob, 1, MPI_UINT64_T, MPI_BOR, comm);
        return v3_glob;
    }

    return 0ULL;
}

static bool rollback_open_region_collective(MPI_Comm comm, MlDeployRegionState &r, uint64_t interrupt_mask)
{
    const SteadyClock::time_point t0 = SteadyClock::now();
    bool rest_ok       = true;
    bool rest_fence_ok = true;
    if(r.adapter.restore_snapshot) {
        try {
            if(!r.adapter.restore_snapshot(r.adapter.user_ctx,
                                           r.local_keys.empty() ? nullptr : r.local_keys.data(),
                                           (int)r.local_keys.size(),
                                           r.snap_buf.empty() ? nullptr : r.snap_buf.data(),
                                           r.snap_bytes, r.active_fg_exec)) {
                rest_ok = false;
            }
        } catch(...) {
            rest_ok = false;
        }
    }
    try {
        fence_exec_if_needed(r.active_fg_exec, r.active_host_sync);
    } catch(...) {
        rest_fence_ok = false;
    }
    int rf_loc = rest_fence_ok ? 1 : 0, rf_all = 0;
    MPI_Allreduce(&rf_loc, &rf_all, 1, MPI_INT, MPI_LAND, comm);
    if(!rf_all) {
        /* Unconfirmed restore fence: DO NOT invoke exterior undo or recycle transaction storage! */
        const double rb_ms_loc = elapsed_ms_since(t0);
        double rb_ms_max = 0.0;
        MPI_Allreduce(&rb_ms_loc, &rb_ms_max, 1, MPI_DOUBLE, MPI_MAX, comm);
        remove_open_window(r);
        r.in_proposing       = false;
        r.proposal_completed = false;
        r.exterior_published = false;
        if(g_active_proposing_region == r.region_id) {g_active_proposing_region = -1;}
        g_fatal_recovery_fault = true;
        r.last_interrupt_mask = interrupt_mask;
        r.econ.rolled_back++;
        r.econ.total_rollback_ms += rb_ms_max;
        apply_replicated_rejection_and_cooldown(r, interrupt_mask, true);
        return false;
    }

    bool ext_ok       = true;
    bool ext_fence_ok = true;
    if(r.exterior_published && r.adapter.rollback_exterior_proposal) {
        try {
            if(!r.adapter.rollback_exterior_proposal(r.adapter.user_ctx, r.active_fg_exec)) {
                ext_ok = false;
            }
        } catch(...) {
            ext_ok = false;
        }
        try {
            fence_exec_if_needed(r.active_fg_exec, r.active_host_sync);
        } catch(...) {
            ext_fence_ok = false;
        }
    }
    const double rb_ms_loc = elapsed_ms_since(t0);
    double rb_ms_max = 0.0;
    MPI_Allreduce(&rb_ms_loc, &rb_ms_max, 1, MPI_DOUBLE, MPI_MAX, comm);
    int ok_i = (rest_ok && ext_ok && ext_fence_ok) ? 1 : 0, ok_all = 0;
    MPI_Allreduce(&ok_i, &ok_all, 1, MPI_INT, MPI_LAND, comm);

    remove_open_window(r);
    if(ok_all) {
        clear_txn_resources(r, /*already_fenced=*/true);
    } else {
        /* Retain snap_buf/scratch_buf/local_keys (no post-vote fence or storage reuse) & latch fatal! */
        r.in_proposing       = false;
        r.proposal_completed = false;
        r.exterior_published = false;
        if(g_active_proposing_region == r.region_id) {g_active_proposing_region = -1;}
        g_fatal_recovery_fault = true;
    }
    r.last_interrupt_mask = interrupt_mask;
    r.econ.rolled_back++;
    r.econ.total_rollback_ms += rb_ms_max;
    apply_replicated_rejection_and_cooldown(r, interrupt_mask, true);
    return ok_all != 0;
}

static uint64_t hash_gmld_record(const GmldRecord &rec, uint64_t seed)
{
    uint64_t h = seed;
    h = ml_fnv1a64_bytes(rec.region_name, sizeof(rec.region_name), h);
    h = ml_fnv1a64_bytes(rec.op_name, sizeof(rec.op_name), h);
    h = ml_fnv1a64_bytes(&rec.slot_id, sizeof(rec.slot_id), h);
    h = ml_fnv1a64_bytes(&rec.state, sizeof(rec.state), h);
    h = ml_fnv1a64_bytes(&rec.shadow_passes, sizeof(rec.shadow_passes), h);
    h = ml_fnv1a64_bytes(&rec.consec_rej, sizeof(rec.consec_rej), h);
    h = ml_fnv1a64_bytes(&rec.cooldown_steps, sizeof(rec.cooldown_steps), h);
    h = ml_fnv1a64_bytes(&rec.cooldown_rem, sizeof(rec.cooldown_rem), h);
    h = ml_fnv1a64_bytes(&rec.policy_hash, sizeof(rec.policy_hash), h);
    h = ml_fnv1a64_bytes(&rec.ver_gen, sizeof(rec.ver_gen), h);
    h = ml_fnv1a64_bytes(&rec.ver_topo, sizeof(rec.ver_topo), h);
    h = ml_fnv1a64_bytes(&rec.ver_hash, sizeof(rec.ver_hash), h);
    h = ml_fnv1a64_bytes(&rec.pend_gen, sizeof(rec.pend_gen), h);
    h = ml_fnv1a64_bytes(&rec.pend_topo, sizeof(rec.pend_topo), h);
    h = ml_fnv1a64_bytes(&rec.pend_hash, sizeof(rec.pend_hash), h);
    h = ml_fnv1a64_bytes(rec.econ_u64, sizeof(rec.econ_u64), h);
    for(int i = 0; i < 3; i++) {
        const uint64_t bits = double_to_u64_bits(rec.econ_f64[i]);
        h = ml_fnv1a64_bytes(&bits, sizeof(bits), h);
    }
    return h;
}

static bool write_gmld_record(FILE *fd, const GmldRecord &rec, uint64_t &chk)
{
    auto wr = [&](const void *p, size_t n) -> bool {
        if(fwrite(p, 1, n, fd) != n) {return false;}
        chk = ml_fnv1a64_bytes(p, n, chk);
        return true;
    };
    if(!wr(rec.region_name, sizeof(rec.region_name))) {return false;}
    if(!wr(rec.op_name, sizeof(rec.op_name))) {return false;}
    if(!wr(&rec.slot_id, sizeof(rec.slot_id))) {return false;}
    if(!wr(&rec.state, sizeof(rec.state))) {return false;}
    if(!wr(&rec.shadow_passes, sizeof(rec.shadow_passes))) {return false;}
    if(!wr(&rec.consec_rej, sizeof(rec.consec_rej))) {return false;}
    if(!wr(&rec.cooldown_steps, sizeof(rec.cooldown_steps))) {return false;}
    if(!wr(&rec.cooldown_rem, sizeof(rec.cooldown_rem))) {return false;}
    if(!wr(&rec.policy_hash, sizeof(rec.policy_hash))) {return false;}
    if(!wr(&rec.ver_gen, sizeof(rec.ver_gen))) {return false;}
    if(!wr(&rec.ver_topo, sizeof(rec.ver_topo))) {return false;}
    if(!wr(&rec.ver_hash, sizeof(rec.ver_hash))) {return false;}
    if(!wr(&rec.pend_gen, sizeof(rec.pend_gen))) {return false;}
    if(!wr(&rec.pend_topo, sizeof(rec.pend_topo))) {return false;}
    if(!wr(&rec.pend_hash, sizeof(rec.pend_hash))) {return false;}
    if(!wr(rec.econ_u64, sizeof(rec.econ_u64))) {return false;}
    if(!wr(rec.econ_f64, sizeof(rec.econ_f64))) {return false;}
    return true;
}

static bool read_gmld_record(FILE *fd, GmldRecord &rec, uint64_t &chk)
{
    auto rd = [&](void *p, size_t n) -> bool {
        if(fread(p, 1, n, fd) != n) {return false;}
        chk = ml_fnv1a64_bytes(p, n, chk);
        return true;
    };
    if(!rd(rec.region_name, sizeof(rec.region_name))) {return false;}
    if(!rd(rec.op_name, sizeof(rec.op_name))) {return false;}
    if(!rd(&rec.slot_id, sizeof(rec.slot_id))) {return false;}
    if(!rd(&rec.state, sizeof(rec.state))) {return false;}
    if(!rd(&rec.shadow_passes, sizeof(rec.shadow_passes))) {return false;}
    if(!rd(&rec.consec_rej, sizeof(rec.consec_rej))) {return false;}
    if(!rd(&rec.cooldown_steps, sizeof(rec.cooldown_steps))) {return false;}
    if(!rd(&rec.cooldown_rem, sizeof(rec.cooldown_rem))) {return false;}
    if(!rd(&rec.policy_hash, sizeof(rec.policy_hash))) {return false;}
    if(!rd(&rec.ver_gen, sizeof(rec.ver_gen))) {return false;}
    if(!rd(&rec.ver_topo, sizeof(rec.ver_topo))) {return false;}
    if(!rd(&rec.ver_hash, sizeof(rec.ver_hash))) {return false;}
    if(!rd(&rec.pend_gen, sizeof(rec.pend_gen))) {return false;}
    if(!rd(&rec.pend_topo, sizeof(rec.pend_topo))) {return false;}
    if(!rd(&rec.pend_hash, sizeof(rec.pend_hash))) {return false;}
    if(!rd(rec.econ_u64, sizeof(rec.econ_u64))) {return false;}
    if(!rd(rec.econ_f64, sizeof(rec.econ_f64))) {return false;}
    return true;
}

static void demote_all_regions_to_training(void)
{
    for(int i = 0; i < g_n_regions; i++) {
        MlDeployRegionState &r = g_regions[i];
        if(!r.used) {continue;}
        clear_txn_resources(r);
        r.state               = ML_DEPLOY_TRAINING;
        r.verified_id         = MlModelIdentity{};
        r.pending_verify_id   = MlModelIdentity{};
        r.shadow_passes       = 0;
        r.consec_rejections   = 0;
        r.cooldown_steps      = 0;
        r.cooldown_remaining  = 0;
        r.last_veto_mask      = 0;
        r.last_interrupt_mask = 0;
        r.econ                = MlDeployEconomics{};
    }
    g_ml_deploy_active_open_windows = 0;
    g_active_exterior_windows       = 0;
}

} /* anonymous namespace */

uint64_t ml_deploy_compute_policy_hash(const MlDeployGatePolicy &p)
{
    uint64_t h = 14695981039346656037ULL;
    auto h_dbl = [&](double v) {
        const uint64_t u = double_to_u64_bits(v);
        h = ml_fnv1a64_bytes(&u, sizeof(u), h);
    };
    auto h_i32 = [&](int32_t v) {h = ml_fnv1a64_bytes(&v, sizeof(v), h);};
    auto h_u32 = [&](uint32_t v) {h = ml_fnv1a64_bytes(&v, sizeof(v), h);};
    h_dbl(p.max_rel_residual);
    h_dbl(p.max_energy_rel_err);
    h_dbl(p.max_momentum_rel_err);
    h_dbl(p.max_mass_rel_err);
    h_dbl(p.ood_pad_frac);
    h_dbl(p.max_window_dt);
    h_i32(p.k_shadow_passes);
    h_i32(p.max_consec_rejections);
    h_i32(p.cooldown_min_steps);
    h_i32(p.cooldown_max_steps);
    h_i32(p.exterior_mode);
    h_u32(p.max_members_cap);
    h_u32(p.max_snapshot_bytes);
    h_u32(p.max_scratch_bytes);
    h_u32(p.max_deferred_ops);
    h_i32(p.default_multi_step ? 1 : 0);
    return h;
}

void ml_deploy_reset(void)
{
    for(int i = 0; i < ML_DEPLOY_MAX_REGIONS; i++) {
        if(g_regions[i].used) {clear_txn_resources(g_regions[i]);}
        g_regions[i] = MlDeployRegionState{};
    }
    g_n_regions                     = 0;
    g_registry_finalized            = false;
    g_fatal_recovery_fault          = false;
    g_active_proposing_region       = -1;
    g_ml_deploy_active_open_windows = 0;
    g_active_exterior_windows       = 0;
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
    g_last_fence_probes             = 0;
#endif
    g_staged_gmld                   = GmldStaged{};
    g_before_restart_hook           = nullptr;
    g_after_restart_drain_hook      = nullptr;
    g_before_restart_ctx            = nullptr;
    g_restart_save_blob_fn          = nullptr;
    g_restart_load_blob_fn          = nullptr;
    g_restart_blob_ctx              = nullptr;
}

int ml_deploy_register_region(const char *region_name, int op_id, int slot_id,
                              const MlDeployGatePolicy &policy, const MlDeployAdapter &adapter)
{
    if(g_registry_finalized) {return -1;}
    if(g_n_regions >= ML_DEPLOY_MAX_REGIONS) {return -1;}
    if(!region_name || region_name[0] == '\0' || strlen(region_name) >= 32u) {return -1;}
    for(int i = 0; i < g_n_regions; i++) {
        if(strncmp(g_regions[i].name, region_name, 32u) == 0) {return -1;} /* duplicate region name */
    }

    MlOperatorSpec op_spec{};
    if(!ml_engine_get_operator_spec(op_id, op_spec)) {return -1;}
    if(slot_id < 0 || slot_id >= op_spec.n_slots) {return -1;}

    /* Validate policy parameters & callback symmetry. */
    if(!std::isfinite(policy.max_rel_residual) || policy.max_rel_residual < 0.0) {return -1;}
    if(!std::isfinite(policy.max_energy_rel_err) || policy.max_energy_rel_err < 0.0) {return -1;}
    if(!std::isfinite(policy.max_momentum_rel_err) || policy.max_momentum_rel_err < 0.0) {return -1;}
    if(!std::isfinite(policy.max_mass_rel_err) || policy.max_mass_rel_err < 0.0) {return -1;}
    if(!std::isfinite(policy.ood_pad_frac) || policy.ood_pad_frac < 0.0) {return -1;}
    if(!std::isfinite(policy.max_window_dt) || policy.max_window_dt <= 0.0) {return -1;}
    if(policy.k_shadow_passes < 1 || policy.max_consec_rejections < 1) {return -1;}
    if(policy.cooldown_min_steps < 1 || policy.cooldown_max_steps < policy.cooldown_min_steps) {return -1;}
    if(policy.exterior_mode < ML_EXTERIOR_NONE || policy.exterior_mode > ML_EXTERIOR_UNDO) {return -1;}
    if(policy.max_members_cap == 0u || policy.max_members_cap > (1u << 20)) {return -1;}
    if(policy.max_snapshot_bytes > (64u * 1024u * 1024u) || policy.max_scratch_bytes > (64u * 1024u * 1024u)) {
        return -1;
    }
    if(policy.default_multi_step != 0 && policy.default_multi_step != 1) {return -1;}
    if(adapter.apply_collective_projection && !adapter.reduce_scratch_moments) {return -1;}

    if(!adapter.capture_snapshot || !adapter.propose_into_scratch ||
       !adapter.apply_scratch || !adapter.restore_snapshot) {
        return -1;
    }
    if(policy.exterior_mode == ML_EXTERIOR_STAGED) {
        if(!adapter.publish_exterior_proposal || !adapter.apply_exterior_commit ||
           !adapter.rollback_exterior_proposal) {
            return -1;
        }
    } else if(policy.exterior_mode == ML_EXTERIOR_UNDO) {
        if(!adapter.publish_exterior_proposal || !adapter.rollback_exterior_proposal) {
            return -1;
        }
    }

    const int rid = g_n_regions++;
    MlDeployRegionState &r = g_regions[rid];
    r = MlDeployRegionState{};
    r.used                  = true;
    r.region_id             = rid;
    r.op_id                 = op_id;
    r.slot_id               = slot_id;
    r.op_topology_invariant = op_spec.topology_invariant;
    snprintf(r.name, sizeof(r.name), "%s", region_name);
    snprintf(r.op_name, sizeof(r.op_name), "%s", op_spec.name);
    r.policy                = policy;
    r.policy_hash           = ml_deploy_compute_policy_hash(policy);
    r.adapter               = adapter;
    r.state                 = ML_DEPLOY_TRAINING;

    /* Preallocate bounded per-region storage once at registration (zero per-step allocations). */
    r.member_hash.init_capacity(policy.max_members_cap);
    r.local_keys.reserve(policy.max_members_cap);
    r.snap_buf.resize(policy.max_snapshot_bytes);
    r.scratch_buf.resize(policy.max_scratch_bytes);
    return rid;
}

bool ml_deploy_finalize_registry(MPI_Comm comm)
{
    uint64_t digest = 14695981039346656037ULL;
    for(int i = 0; i < g_n_regions; i++) {
        const MlDeployRegionState &r = g_regions[i];
        digest = ml_fnv1a64_bytes(r.name, sizeof(r.name), digest);
        digest = ml_fnv1a64_bytes(r.op_name, sizeof(r.op_name), digest);
        const int32_t sl = (int32_t)r.slot_id;
        digest = ml_fnv1a64_bytes(&sl, sizeof(sl), digest);
        digest = ml_fnv1a64_bytes(&r.policy_hash, sizeof(r.policy_hash), digest);
        const uint8_t cap_bits =
            (r.adapter.reduce_scratch_moments ? 1u : 0u) |
            (r.adapter.apply_collective_projection ? 2u : 0u) |
            (r.adapter.finalize_post_metrics ? 4u : 0u);
        digest = ml_fnv1a64_bytes(&cap_bits, sizeof(cap_bits), digest);
    }
    const uint64_t loc[2] = {(uint64_t)g_n_regions, digest};
    uint64_t mn[2] = {0, 0}, mx[2] = {0, 0};
    MPI_Allreduce(loc, mn, 2, MPI_UINT64_T, MPI_MIN, comm);
    MPI_Allreduce(loc, mx, 2, MPI_UINT64_T, MPI_MAX, comm);
    if(mn[0] != mx[0] || mn[1] != mx[1]) {
        g_registry_finalized = false;
        return false;
    }
    g_registry_finalized = true;
    return true;
}

bool ml_deploy_is_registry_finalized(void) {return g_registry_finalized;}
int  ml_deploy_num_regions(void) {return g_n_regions;}
bool ml_deploy_has_fatal_fault(void) {return g_fatal_recovery_fault;}

bool ml_deploy_sync_readiness(MPI_Comm comm, int region_id, uint64_t current_topo_epoch)
{
    const bool valid_r = valid_region_id(region_id);
    const bool busy_r  = valid_r && (g_regions[region_id].state == ML_DEPLOY_OPEN_WINDOW || g_regions[region_id].in_proposing);
    const uint64_t rid_u = valid_r ? (uint64_t)region_id : UINT64_MAX;
    const uint64_t topo_cmp = (valid_r && g_regions[region_id].op_topology_invariant != 0) ? 0ULL : current_topo_epoch;
    const uint64_t ok_loc = (g_registry_finalized && !g_fatal_recovery_fault && valid_r && !busy_r) ? 1ULL : 0ULL;
    const uint64_t arg_loc[3] = {rid_u, topo_cmp, ok_loc};
    uint64_t arg_mn[3] = {0}, arg_mx[3] = {0};
    MPI_Allreduce(arg_loc, arg_mn, 3, MPI_UINT64_T, MPI_MIN, comm);
    MPI_Allreduce(arg_loc, arg_mx, 3, MPI_UINT64_T, MPI_MAX, comm);
    if(arg_mn[0] != arg_mx[0] || arg_mn[0] == UINT64_MAX || arg_mn[1] != arg_mx[1] || arg_mn[2] == 0ULL) {
        return false;
    }

    MlDeployRegionState &r = g_regions[region_id];

    MlModelIdentity cur_id{};
    const bool has_pub = ml_engine_get_published_identity(r.op_id, r.slot_id, cur_id);
    const bool topo_ok = has_pub && topo_epoch_matches(r, cur_id.topology_epoch, current_topo_epoch);

    const uint64_t id_loc[4] = {topo_ok ? 1ULL : 0ULL, cur_id.generation, cur_id.topology_epoch, cur_id.content_hash};
    uint64_t id_mn[4] = {0}, id_mx[4] = {0};
    MPI_Allreduce(id_loc, id_mn, 4, MPI_UINT64_T, MPI_MIN, comm);
    MPI_Allreduce(id_loc, id_mx, 4, MPI_UINT64_T, MPI_MAX, comm);

    const bool unanimous_valid = (id_mn[0] == 1ULL) &&
                                 (id_mn[1] == id_mx[1]) && (id_mn[1] != 0ULL) &&
                                 (id_mn[2] == id_mx[2]) &&
                                 (id_mn[3] == id_mx[3]);
    if(!unanimous_valid) {
        abandon_model_identity_to_training(r);
        return false;
    }

    const MlModelIdentity agreed_id{id_mn[1], id_mn[2], id_mn[3]};

    if(r.state == ML_DEPLOY_FALLBACK_AND_RETRAIN) {
        if(agreed_id != r.verified_id) {
            /* Fresh model published by Engine 1 -> enter shadow verification immediately. */
            r.state              = ML_DEPLOY_SHADOW_VERIFY;
            r.pending_verify_id  = agreed_id;
            r.verified_id        = MlModelIdentity{};
            r.shadow_passes      = 0;
            r.consec_rejections  = 0;
            r.cooldown_steps     = 0;
            r.cooldown_remaining = 0;
        } else if(r.cooldown_remaining > 0) {
            r.cooldown_remaining--;
            if(r.cooldown_remaining == 0) {
                /* Cooldown expired on existing model -> require re-passing shadow verification. */
                r.state             = ML_DEPLOY_SHADOW_VERIFY;
                r.pending_verify_id = agreed_id;
                r.verified_id       = MlModelIdentity{};
                r.shadow_passes     = 0;
                r.consec_rejections = 0;
            }
        }
        return true;
    }

    if(r.state == ML_DEPLOY_READY) {
        if(agreed_id != r.verified_id) {
            r.state              = ML_DEPLOY_SHADOW_VERIFY;
            r.pending_verify_id  = agreed_id;
            r.verified_id        = MlModelIdentity{};
            r.shadow_passes      = 0;
            r.consec_rejections  = 0;
            r.cooldown_steps     = 0;
            r.cooldown_remaining = 0;
        }
        return true;
    }

    if(r.state == ML_DEPLOY_SHADOW_VERIFY) {
        if(agreed_id != r.pending_verify_id) {
            r.pending_verify_id  = agreed_id;
            r.shadow_passes      = 0;
            r.consec_rejections  = 0;
            r.cooldown_steps     = 0;
            r.cooldown_remaining = 0;
        }
        return true;
    }

    /* ML_DEPLOY_TRAINING -> ML_DEPLOY_SHADOW_VERIFY */
    r.state              = ML_DEPLOY_SHADOW_VERIFY;
    r.pending_verify_id  = agreed_id;
    r.verified_id        = MlModelIdentity{};
    r.shadow_passes      = 0;
    r.consec_rejections  = 0;
    r.cooldown_steps     = 0;
    r.cooldown_remaining = 0;
    return true;
}

bool ml_deploy_shadow_step_raw(MPI_Comm comm, int region_id, const MlParticleKey *keys, int n_local,
                               double window_dt, uint64_t current_topo_epoch,
                               const void *fg_exec_space, bool host_sync_only)
{
    const bool valid_r = valid_region_id(region_id);
    const bool elig_r  = valid_r && (g_regions[region_id].state == ML_DEPLOY_SHADOW_VERIFY) &&
                         g_regions[region_id].pending_verify_id.is_valid() && !g_regions[region_id].in_proposing;
    const uint64_t rid_u = valid_r ? (uint64_t)region_id : UINT64_MAX;
    const uint64_t topo_cmp = (valid_r && g_regions[region_id].op_topology_invariant != 0) ? 0ULL : current_topo_epoch;
    const uint64_t dt_u  = double_to_u64_bits(window_dt);
    const uint64_t ok_loc = (g_registry_finalized && !g_fatal_recovery_fault && elig_r) ? 1ULL : 0ULL;
    const uint64_t arg_loc[4] = {rid_u, topo_cmp, dt_u, ok_loc};
    uint64_t arg_mn[4] = {0}, arg_mx[4] = {0};
    MPI_Allreduce(arg_loc, arg_mn, 4, MPI_UINT64_T, MPI_MIN, comm);
    MPI_Allreduce(arg_loc, arg_mx, 4, MPI_UINT64_T, MPI_MAX, comm);
    if(arg_mn[0] != arg_mx[0] || arg_mn[0] == UINT64_MAX || arg_mn[1] != arg_mx[1] ||
       arg_mn[2] != arg_mx[2] || arg_mn[3] == 0ULL) {
        return false;
    }

    MlDeployRegionState &r = g_regions[region_id];

    uint64_t veto = 0ULL;
    if(!(window_dt > 0.0) || !std::isfinite(window_dt) || window_dt > r.policy.max_window_dt) {
        veto |= ML_DEPLOY_VETO_WINDOW_DT;
    }
    if(!topo_epoch_matches(r, r.pending_verify_id.topology_epoch, current_topo_epoch)) {
        veto |= ML_DEPLOY_VETO_TOPOLOGY_EPOCH;
    }
    if(n_local < 0 || (uint32_t)n_local > r.policy.max_members_cap || (n_local > 0 && keys == nullptr)) {
        veto |= ML_DEPLOY_VETO_CAPACITY;
    }

    MlModelLease lease{};
    if(veto == 0ULL) {
        if(!ml_engine_acquire_lease_pinned_raw(r.op_id, r.slot_id, fg_exec_space, r.pending_verify_id,
                                               lease, host_sync_only)) {
            veto |= ML_DEPLOY_VETO_LEASE;
        }
    }

    MlDeployProposalReport rep{};
    const SteadyClock::time_point t0 = SteadyClock::now();
    bool fence_ok_1 = true;
    if(veto == 0ULL) {
        bool ok_prop = false;
        try {
            ok_prop = r.adapter.propose_into_scratch(
                r.adapter.user_ctx, lease, keys, n_local, window_dt, r.policy.default_multi_step,
                r.scratch_buf.empty() ? nullptr : r.scratch_buf.data(), r.scratch_buf.size(),
                rep, fg_exec_space);
        } catch(...) {
            ok_prop = false;
        }
        if(!ok_prop) {
            veto |= ML_DEPLOY_VETO_PROPOSAL_FAILED;
            if((rep.veto_mask & ML_DEPLOY_VETO_FENCE_FAULT) != 0ULL) {fence_ok_1 = false;}
        } else {
            veto |= validate_proposal_report(r.policy, rep);
            if((rep.veto_mask & ML_DEPLOY_VETO_FENCE_FAULT) != 0ULL) {fence_ok_1 = false;}
        }
        try {
            fence_exec_if_needed(fg_exec_space, host_sync_only);
        } catch(...) {
            fence_ok_1 = false;
            veto |= ML_DEPLOY_VETO_PROPOSAL_FAILED;
        }
    }

    int f1_loc = fence_ok_1 ? 1 : 0, f1_all = 0;
    MPI_Allreduce(&f1_loc, &f1_all, 1, MPI_INT, MPI_LAND, comm);
    if(!f1_all) {
        r.last_veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;
        g_fatal_recovery_fault = true;
        return false;
    }

    uint64_t global_veto = 0ULL;
    MPI_Allreduce(&veto, &global_veto, 1, MPI_UINT64_T, MPI_BOR, comm);
    long long n_loc_ll = (n_local > 0) ? (long long)n_local : 0LL;
    long long n_tot_ll = 0LL;
    MPI_Allreduce(&n_loc_ll, &n_tot_ll, 1, MPI_LONG_LONG, MPI_SUM, comm);
    if(n_tot_ll <= 0LL) {global_veto |= ML_DEPLOY_VETO_EMPTY_REGION;}

    bool fin_fence_fault = false;
    if(global_veto == 0ULL) {
        global_veto |= run_collective_finalization_stages(
            comm, r, keys, n_local,
            r.scratch_buf.empty() ? nullptr : r.scratch_buf.data(),
            rep.scratch_bytes_used, rep, fg_exec_space, host_sync_only, fin_fence_fault);
        if(fin_fence_fault) {
            r.last_veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;
            g_fatal_recovery_fault = true;
            return false;
        }
    }

    const double measured_ms = elapsed_ms_since(t0);
    const double eval_ms_loc = (rep.eval_ms > 0.0 && std::isfinite(rep.eval_ms))
                             ? std::max(rep.eval_ms, measured_ms) : measured_ms;
    /* Confirm fg_exec_space fenced cleanly before releasing shadow scratch & lease! */
    bool fence_ok_2 = true;
    try {
        fence_exec_if_needed(fg_exec_space, host_sync_only);
    } catch(...) {
        fence_ok_2 = false;
    }
    int f2_loc = fence_ok_2 ? 1 : 0, f2_all = 0;
    MPI_Allreduce(&f2_loc, &f2_all, 1, MPI_INT, MPI_LAND, comm);
    if(!f2_all) {
        r.last_veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;
        g_fatal_recovery_fault = true;
        return false;
    }
    if(lease.active) {
        if(!ml_engine_release_lease_raw(lease, host_sync_only ? nullptr : fg_exec_space)) {
            veto |= ML_DEPLOY_VETO_LEASE;
        }
    }
    uint64_t rel_veto = 0ULL;
    MPI_Allreduce(&veto, &rel_veto, 1, MPI_UINT64_T, MPI_BOR, comm);
    global_veto |= rel_veto;

    double max_eval_ms = 0.0;
    MPI_Allreduce(&eval_ms_loc, &max_eval_ms, 1, MPI_DOUBLE, MPI_MAX, comm);

    r.econ.shadow_evals++;
    r.econ.total_eval_ms += max_eval_ms;
    r.last_veto_mask = global_veto;

    if(global_veto == 0ULL) {
        r.shadow_passes++;
        if(r.shadow_passes >= r.policy.k_shadow_passes) {
            /* Keep cooldown_steps intact so same-model retry backoff doubles up to cooldown_max_steps;
             * cooldown_steps is cleared only when the model identity is abandoned or replaced. */
            r.verified_id        = r.pending_verify_id;
            r.consec_rejections  = 0;
            r.cooldown_remaining = 0;
            r.state              = ML_DEPLOY_READY;
        }
        return true;
    }
    r.shadow_passes = 0;
    return false;
}

bool ml_deploy_begin_window_raw(int region_id, uint64_t txn_id, const MlParticleKey *keys, int n_local,
                                double window_dt, int multi_step, uint64_t current_topo_epoch,
                                const void *fg_exec_space, bool host_sync_only)
{
    if(g_fatal_recovery_fault || !valid_region_id(region_id)) {return false;}
    /* Enforce single in-flight PROPOSING region per rank (concurrent disjoint OPEN_WINDOWs remain allowed). */
    if(g_active_proposing_region >= 0) {return false;}
    MlDeployRegionState &r = g_regions[region_id];
    if(r.state == ML_DEPLOY_OPEN_WINDOW || r.in_proposing) {return false;}

    clear_txn_resources(r);
    r.in_proposing               = true;
    r.proposal_completed         = false;
    g_active_proposing_region    = region_id;
    r.active_fg_exec             = fg_exec_space;
    r.active_host_sync           = host_sync_only;
    r.active_desc.region_id      = region_id;
    r.active_desc.op_id          = r.op_id;
    r.active_desc.slot_id        = r.slot_id;
    r.active_desc.multi_step     = multi_step ? 1 : 0;
    r.active_desc.txn_id         = txn_id;
    r.active_desc.window_dt      = window_dt;
    r.active_desc.expected_id    = r.verified_id;
    r.active_desc.current_topo_epoch = current_topo_epoch;

    uint64_t veto = 0ULL;
    if(!g_registry_finalized || r.state != ML_DEPLOY_READY || r.cooldown_remaining > 0 || !r.verified_id.is_valid()) {
        veto |= ML_DEPLOY_VETO_NOT_READY;
    }
    if(txn_id == 0ULL || !(window_dt > 0.0) || !std::isfinite(window_dt) || window_dt > r.policy.max_window_dt) {
        veto |= ML_DEPLOY_VETO_WINDOW_DT;
    }
    /* Bidirectional mutual exclusion for exterior-coupled windows:
     *  (a) an exterior-coupled window cannot open if ANY window is open;
     *  (b) NO window (member-only or exterior-coupled) may open while an exterior window is open. */
    if((r.policy.exterior_mode != ML_EXTERIOR_NONE && g_ml_deploy_active_open_windows > 0) ||
       g_active_exterior_windows > 0) {
        veto |= ML_DEPLOY_VETO_EXTERIOR_SERIALIZED;
    }
    if(r.verified_id.is_valid() && !topo_epoch_matches(r, r.verified_id.topology_epoch, current_topo_epoch)) {
        veto |= ML_DEPLOY_VETO_TOPOLOGY_EPOCH;
    }
    if(n_local < 0 || (uint32_t)n_local > r.policy.max_members_cap || (n_local > 0 && keys == nullptr)) {
        veto |= ML_DEPLOY_VETO_CAPACITY;
    }

    if(veto == 0ULL) {
        if(!ml_engine_acquire_lease_pinned_raw(r.op_id, r.slot_id, fg_exec_space, r.verified_id,
                                               r.active_lease, host_sync_only)) {
            veto |= ML_DEPLOY_VETO_LEASE;
        }
    }

    if(veto == 0ULL && n_local > 0) {
        /* Check overlap with all currently open member-only windows. */
        int dummy_probes = 0;
        for(int k = 0; k < n_local && veto == 0ULL; k++) {
            for(int o = 0; o < g_ml_deploy_active_open_windows; o++) {
                const MlDeployRegionState &open_r = g_regions[g_open_region_stack[o]];
                if(open_r.member_hash.contains(keys[k], dummy_probes)) {
                    veto |= ML_DEPLOY_VETO_OVERLAPPING_MEMBERS;
                    break;
                }
            }
        }
        if(veto == 0ULL) {
            try {
                r.local_keys.assign(keys, keys + n_local);
            } catch(...) {
                veto |= ML_DEPLOY_VETO_CAPTURE_FAILED;
                r.local_keys.clear();
            }
            if(veto == 0ULL) {
                for(int k = 0; k < n_local; k++) {
                    if(!r.member_hash.insert(keys[k])) {
                        veto |= ML_DEPLOY_VETO_HASH_OVERFLOW;
                        r.member_hash.clear_fast();
                        break;
                    }
                }
            }
        }
    }

    if(veto == 0ULL) {
        size_t cap_bytes = 0;
        bool ok_snap = false;
        try {
            ok_snap = r.adapter.capture_snapshot(
                r.adapter.user_ctx,
                r.local_keys.empty() ? nullptr : r.local_keys.data(),
                (int)r.local_keys.size(),
                r.snap_buf.empty() ? nullptr : r.snap_buf.data(),
                r.snap_buf.size(), &cap_bytes, fg_exec_space);
        } catch(...) {
            ok_snap = false;
        }
        try {
            fence_exec_if_needed(fg_exec_space, host_sync_only);
        } catch(...) {
            r.local_fence_fault = true;
            ok_snap = false;
        }
        if(!ok_snap || cap_bytes > r.policy.max_snapshot_bytes) {
            veto |= ML_DEPLOY_VETO_CAPTURE_FAILED;
            r.snap_bytes = 0;
        } else {
            r.snap_bytes = cap_bytes;
        }
    }

    r.local_veto_mask = veto;
    if(veto != 0ULL) {
        if(!r.local_fence_fault) {
            r.member_hash.clear_fast();
            if(r.active_lease.active) {
                (void)ml_engine_release_lease_raw(r.active_lease, host_sync_only ? nullptr : fg_exec_space);
            }
        }
        return false;
    }
    return true;
}

bool ml_deploy_propose(int region_id)
{
    if(g_fatal_recovery_fault || !valid_region_id(region_id)) {return false;}
    MlDeployRegionState &r = g_regions[region_id];
    if(!r.in_proposing) {return false;}
    if(r.local_veto_mask != 0ULL) {return false;}

    MlDeployProposalReport rep{};
    const SteadyClock::time_point t0 = SteadyClock::now();
    bool ok_prop = false;
    try {
        ok_prop = r.adapter.propose_into_scratch(
            r.adapter.user_ctx, r.active_lease,
            r.local_keys.empty() ? nullptr : r.local_keys.data(),
            (int)r.local_keys.size(),
            r.active_desc.window_dt, r.active_desc.multi_step,
            r.scratch_buf.empty() ? nullptr : r.scratch_buf.data(),
            r.scratch_buf.size(), rep, r.active_fg_exec);
    } catch(...) {
        ok_prop = false;
    }
    try {
        fence_exec_if_needed(r.active_fg_exec, r.active_host_sync);
    } catch(...) {
        r.local_fence_fault = true;
        r.local_veto_mask  |= ML_DEPLOY_VETO_PROPOSAL_FAILED;
        return false;
    }
    if((rep.veto_mask & ML_DEPLOY_VETO_FENCE_FAULT) != 0ULL) {
        r.local_fence_fault = true;
        r.local_veto_mask  |= ML_DEPLOY_VETO_PROPOSAL_FAILED;
        return false;
    }
    const double measured_ms = elapsed_ms_since(t0);

    r.local_eval_ms      = (rep.eval_ms > 0.0 && std::isfinite(rep.eval_ms)) ? rep.eval_ms : measured_ms;
    r.local_saved_est_ms = (rep.saved_est_ms >= 0.0 && std::isfinite(rep.saved_est_ms)) ? rep.saved_est_ms : 0.0;

    if(!ok_prop) {
        r.local_veto_mask |= ML_DEPLOY_VETO_PROPOSAL_FAILED;
        return false;
    }
    const uint64_t v = validate_proposal_report(r.policy, rep);
    r.local_veto_mask |= v;
    if(v != 0ULL) {return false;}
    r.local_report       = rep;
    r.scratch_bytes      = rep.scratch_bytes_used;
    r.proposal_completed = true;
    return true;
}

MlDeployVoteOutcome ml_deploy_global_vote(MPI_Comm comm, int region_id, uint64_t *out_global_veto_mask)
{
    if(out_global_veto_mask) {*out_global_veto_mask = 0ULL;}
    int fence_fault_loc = 0;
    for(int i = 0; i < g_n_regions; i++) {
        if(g_regions[i].used && g_regions[i].local_fence_fault) {fence_fault_loc = 1; break;}
    }
    int fatal_v[2] = {(g_fatal_recovery_fault || fence_fault_loc) ? 1 : 0, fence_fault_loc};
    int fatal_any_v[2] = {0, 0};
    MPI_Allreduce(fatal_v, fatal_any_v, 2, MPI_INT, MPI_LOR, comm);
    if(fatal_any_v[0]) {
        g_fatal_recovery_fault = true;
        if(fatal_any_v[1]) {
            /* Unconfirmed foreground fence during propose: retain scratch/snap storage & leases! */
            for(int i = 0; i < g_n_regions; i++) {
                if(g_regions[i].used && g_regions[i].in_proposing) {
                    g_regions[i].in_proposing       = false;
                    g_regions[i].proposal_completed = false;
                    g_regions[i].exterior_published = false;
                    if(g_active_proposing_region == g_regions[i].region_id) {g_active_proposing_region = -1;}
                }
            }
            if(out_global_veto_mask) {*out_global_veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;}
        } else {
            discard_all_proposing_local(/*already_fenced=*/true);
            if(out_global_veto_mask) {*out_global_veto_mask = ML_DEPLOY_VETO_PROTOCOL_MISMATCH;}
        }
        return ML_DEPLOY_VOTE_FATAL_RECOVERY;
    }

    const bool valid_r = valid_region_id(region_id);
    MlDeployRegionState *rp = valid_r ? &g_regions[region_id] : nullptr;
    const bool has_prop = (rp != nullptr && rp->in_proposing);

    uint64_t loc_veto = has_prop ? rp->local_veto_mask : ML_DEPLOY_VETO_PROTOCOL_MISMATCH;
    if(has_prop) {
        /* Require explicit successful ml_deploy_propose() completion before acceptance. */
        if(!rp->proposal_completed && loc_veto == 0ULL) {
            loc_veto |= ML_DEPLOY_VETO_PROPOSAL_FAILED;
        }
        /* Defense-in-depth: recheck exterior mutual exclusion & member overlap against current open windows. */
        if((rp->policy.exterior_mode != ML_EXTERIOR_NONE && g_ml_deploy_active_open_windows > 0) ||
           g_active_exterior_windows > 0) {
            loc_veto |= ML_DEPLOY_VETO_EXTERIOR_SERIALIZED;
        }
        if(has_overlapping_open_members(*rp)) {
            loc_veto |= ML_DEPLOY_VETO_OVERLAPPING_MEMBERS;
        }
    }
    const uint64_t loc_int  = has_prop ? rp->local_interrupt_mask : 0ULL;
    const uint64_t bor_in[3] = {
        (loc_veto != 0ULL || !has_prop) ? 1ULL : 0ULL,
        loc_veto,
        loc_int
    };
    uint64_t bor_out[3] = {0, 0, 0};
    MPI_Allreduce(bor_in, bor_out, 3, MPI_UINT64_T, MPI_BOR, comm);

    const MlDeployTxnDesc d = has_prop ? rp->active_desc : MlDeployTxnDesc{};
    const uint64_t topo_desc_cmp = (has_prop && rp->op_topology_invariant != 0) ? 0ULL : d.current_topo_epoch;
    const uint64_t desc_in[10] = {
        valid_r ? (uint64_t)region_id : UINT64_MAX,
        (d.op_id >= 0) ? (uint64_t)d.op_id : UINT64_MAX,
        (d.slot_id >= 0) ? (uint64_t)d.slot_id : UINT64_MAX,
        d.txn_id,
        (uint64_t)(d.multi_step ? 1 : 0),
        double_to_u64_bits(d.window_dt),
        d.expected_id.generation,
        d.expected_id.topology_epoch,
        d.expected_id.content_hash,
        topo_desc_cmp
    };
    uint64_t desc_mn[10] = {0}, desc_mx[10] = {0};
    MPI_Allreduce(desc_in, desc_mn, 10, MPI_UINT64_T, MPI_MIN, comm);
    MPI_Allreduce(desc_in, desc_mx, 10, MPI_UINT64_T, MPI_MAX, comm);

    const double eval_in  = has_prop ? rp->local_eval_ms : 0.0;
    /* Zero-member ranks use +infinity identity for MPI_MIN saved_est_ms so they never clobber member savings. */
    const double saved_in = (has_prop && !rp->local_keys.empty())
                          ? rp->local_saved_est_ms
                          : std::numeric_limits<double>::infinity();
    double max_eval_ms = 0.0, min_saved_ms = 0.0;
    MPI_Allreduce(&eval_in,  &max_eval_ms,  1, MPI_DOUBLE, MPI_MAX, comm);
    MPI_Allreduce(&saved_in, &min_saved_ms, 1, MPI_DOUBLE, MPI_MIN, comm);
    if(!std::isfinite(min_saved_ms)) {min_saved_ms = 0.0;}
    const long long n_loc_ll = has_prop ? (long long)rp->local_keys.size() : 0LL;
    long long n_tot_ll = 0LL;
    MPI_Allreduce(&n_loc_ll, &n_tot_ll, 1, MPI_LONG_LONG, MPI_SUM, comm);

    /* Wrong-region / op / slot protocol-error isolation: discard ALL rank-local PROPOSING state
     * (never stranding a proposal on another region!) WITHOUT mutating replicated counters/lifecycle. */
    const bool region_mismatch = (desc_mn[0] != desc_mx[0]) || (desc_mn[0] == UINT64_MAX) ||
                                 (desc_mn[1] != desc_mx[1]) || (desc_mn[1] == UINT64_MAX) ||
                                 (desc_mn[2] != desc_mx[2]) || (desc_mn[2] == UINT64_MAX);
    if(region_mismatch) {
        discard_all_proposing_local(/*already_fenced=*/true);
        if(out_global_veto_mask) {*out_global_veto_mask = ML_DEPLOY_VETO_PROTOCOL_MISMATCH;}
        return ML_DEPLOY_VOTE_PROTOCOL_ERROR;
    }

    /* Agreed region across all ranks. Check remaining descriptor fields for mismatch. */
    MlDeployRegionState &r = *rp;
    uint64_t global_veto = bor_out[1];
    for(int k = 3; k < 10; k++) {
        if(desc_mn[k] != desc_mx[k]) {global_veto |= ML_DEPLOY_VETO_PROTOCOL_MISMATCH;}
    }
    if(bor_out[0] != 0ULL && global_veto == 0ULL) {global_veto |= ML_DEPLOY_VETO_PROTOCOL_MISMATCH;}
    if(bor_out[2] != 0ULL) {global_veto |= ML_DEPLOY_VETO_PROTOCOL_MISMATCH;}
    if(n_tot_ll <= 0LL) {global_veto |= ML_DEPLOY_VETO_EMPTY_REGION;}

    if(global_veto == 0ULL) {
        const SteadyClock::time_point t_fin = SteadyClock::now();
        bool fin_fence_fault = false;
        global_veto |= run_collective_finalization_stages(
            comm, r,
            r.local_keys.empty() ? nullptr : r.local_keys.data(),
            (int)r.local_keys.size(),
            r.scratch_buf.empty() ? nullptr : r.scratch_buf.data(),
            r.scratch_bytes, r.local_report,
            r.active_fg_exec, r.active_host_sync, fin_fence_fault);
        if(fin_fence_fault) {
            r.in_proposing       = false;
            r.proposal_completed = false;
            r.exterior_published = false;
            if(g_active_proposing_region == r.region_id) {g_active_proposing_region = -1;}
            g_fatal_recovery_fault = true;
            if(out_global_veto_mask) {*out_global_veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;}
            return ML_DEPLOY_VOTE_FATAL_RECOVERY;
        }
        const double fin_ms_loc = elapsed_ms_since(t_fin);
        double fin_ms_max = 0.0;
        MPI_Allreduce(&fin_ms_loc, &fin_ms_max, 1, MPI_DOUBLE, MPI_MAX, comm);
        max_eval_ms += fin_ms_max;
        if(global_veto == 0ULL) {
            r.scratch_bytes = r.local_report.scratch_bytes_used;
        }
    }

    r.econ.proposals++;
    r.econ.total_eval_ms += max_eval_ms;

    if(global_veto != 0ULL) {
        if(out_global_veto_mask) {*out_global_veto_mask = global_veto;}
        clear_txn_resources(r, /*already_fenced=*/true);
        r.econ.rejected++;
        /* Preserve lifecycle & cooldown on NOT_READY admission refusal; only charge model rejections from READY! */
        if((global_veto & ML_DEPLOY_VETO_NOT_READY) != 0ULL || r.state != ML_DEPLOY_READY) {
            r.last_veto_mask = global_veto;
        } else {
            apply_replicated_rejection_and_cooldown(r, global_veto, false);
        }
        return ML_DEPLOY_VOTE_REJECTED;
    }

    /* Unanimous accept! Handle exterior proposal publication if exterior-coupled. */
    if(r.policy.exterior_mode != ML_EXTERIOR_NONE) {
        bool pub_ok       = false;
        bool pub_fence_ok = true;
        try {
            pub_ok = r.adapter.publish_exterior_proposal(
                r.adapter.user_ctx,
                r.scratch_buf.empty() ? nullptr : r.scratch_buf.data(),
                r.scratch_bytes, r.active_fg_exec);
        } catch(...) {
            pub_ok = false;
        }
        try {
            fence_exec_if_needed(r.active_fg_exec, r.active_host_sync);
        } catch(...) {
            pub_fence_ok = false;
        }
        r.exterior_published = true; /* Attempted on every rank -> undo only after unanimous fence confirmation! */
        int pub_v[2] = {(pub_ok && pub_fence_ok) ? 1 : 0, pub_fence_ok ? 1 : 0};
        int pub_all_v[2] = {0, 0};
        MPI_Allreduce(pub_v, pub_all_v, 2, MPI_INT, MPI_LAND, comm);
        const bool pub_all       = (pub_all_v[0] != 0);
        const bool pub_fence_all = (pub_all_v[1] != 0);
        if(!pub_fence_all) {
            /* Unconfirmed publication fence: DO NOT invoke exterior undo or recycle transaction storage! */
            r.in_proposing       = false;
            r.proposal_completed = false;
            r.exterior_published = false;
            if(g_active_proposing_region == r.region_id) {g_active_proposing_region = -1;}
            r.econ.rejected++;
            apply_replicated_rejection_and_cooldown(r, ML_DEPLOY_VETO_EXTERIOR_PUBLISH_FAIL, true);
            if(out_global_veto_mask) {*out_global_veto_mask = ML_DEPLOY_VETO_EXTERIOR_PUBLISH_FAIL;}
            g_fatal_recovery_fault = true;
            return ML_DEPLOY_VOTE_FATAL_RECOVERY;
        }
        if(!pub_all) {
            bool undo_ok       = true;
            bool undo_fence_ok = true;
            try {
                if(r.adapter.rollback_exterior_proposal) {
                    undo_ok = r.adapter.rollback_exterior_proposal(r.adapter.user_ctx, r.active_fg_exec);
                }
            } catch(...) {
                undo_ok = false;
            }
            try {
                fence_exec_if_needed(r.active_fg_exec, r.active_host_sync);
            } catch(...) {
                undo_fence_ok = false;
            }
            int u_i = (undo_ok && undo_fence_ok) ? 1 : 0, u_all = 0;
            MPI_Allreduce(&u_i, &u_all, 1, MPI_INT, MPI_LAND, comm);
            if(u_all) {
                clear_txn_resources(r, /*already_fenced=*/true);
            } else {
                r.in_proposing       = false;
                r.proposal_completed = false;
                r.exterior_published = false;
                if(g_active_proposing_region == r.region_id) {g_active_proposing_region = -1;}
            }
            r.econ.rejected++;
            apply_replicated_rejection_and_cooldown(r, ML_DEPLOY_VETO_EXTERIOR_PUBLISH_FAIL, !u_all);
            if(out_global_veto_mask) {*out_global_veto_mask = ML_DEPLOY_VETO_EXTERIOR_PUBLISH_FAIL;}
            if(!u_all) {
                g_fatal_recovery_fault = true;
                return ML_DEPLOY_VOTE_FATAL_RECOVERY;
            }
            return ML_DEPLOY_VOTE_REJECTED;
        }
    }

    r.econ.accepted++;
    r.last_veto_mask = 0ULL;

    if(r.active_desc.multi_step == 0) {
        /* Single-step immediate commit (callbacks + fences guarded inside voted phase!). */
        bool ok_app   = false;
        bool fence_ok = true;
        try {
            ok_app = r.adapter.apply_scratch(
                r.adapter.user_ctx,
                r.local_keys.empty() ? nullptr : r.local_keys.data(),
                (int)r.local_keys.size(),
                r.scratch_buf.empty() ? nullptr : r.scratch_buf.data(),
                r.scratch_bytes, r.active_fg_exec);
        } catch(...) {
            ok_app = false;
        }
        try {
            fence_exec_if_needed(r.active_fg_exec, r.active_host_sync);
        } catch(...) {
            fence_ok = false;
        }
        bool ok_ext = true;
        if(ok_app && fence_ok && r.policy.exterior_mode == ML_EXTERIOR_STAGED && r.adapter.apply_exterior_commit) {
            try {
                ok_ext = r.adapter.apply_exterior_commit(
                    r.adapter.user_ctx,
                    r.scratch_buf.empty() ? nullptr : r.scratch_buf.data(),
                    r.scratch_bytes, r.active_fg_exec);
            } catch(...) {
                ok_ext = false;
            }
            try {
                fence_exec_if_needed(r.active_fg_exec, r.active_host_sync);
            } catch(...) {
                fence_ok = false;
            }
        }
        int loc_v[2] = {(ok_app && ok_ext && fence_ok) ? 1 : 0, fence_ok ? 1 : 0};
        int all_v[2] = {0, 0};
        MPI_Allreduce(loc_v, all_v, 2, MPI_INT, MPI_LAND, comm);
        const bool ok_all    = (all_v[0] != 0);
        const bool fence_all = (all_v[1] != 0);
        if(!ok_all) {
            if(out_global_veto_mask) {*out_global_veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;}
            if(!fence_all) {
                /* Unconfirmed foreground fence: leave transaction storage allocated and latch fatal! */
                r.in_proposing       = false;
                r.proposal_completed = false;
                r.exterior_published = false;
                if(g_active_proposing_region == r.region_id) {g_active_proposing_region = -1;}
                g_fatal_recovery_fault = true;
                return ML_DEPLOY_VOTE_FATAL_RECOVERY;
            }
            const bool rb_ok = rollback_open_region_collective(comm, r, ML_DEPLOY_VETO_PROPOSAL_FAILED);
            return rb_ok ? ML_DEPLOY_VOTE_REJECTED : ML_DEPLOY_VOTE_FATAL_RECOVERY;
        }
        clear_txn_resources(r, /*already_fenced=*/true);
        r.econ.committed++;
        r.econ.total_saved_ms += min_saved_ms;
        r.consec_rejections = 0;
        r.state             = ML_DEPLOY_READY;
        return ML_DEPLOY_VOTE_ACCEPTED;
    }

    /* Multi-step window opens! */
    r.in_proposing        = false;
    r.proposal_completed  = false;
    if(g_active_proposing_region == r.region_id) {g_active_proposing_region = -1;}
    r.state               = ML_DEPLOY_OPEN_WINDOW;
    r.agreed_saved_est_ms = min_saved_ms;
    r.local_interrupt_mask = 0ULL;
    push_open_window(r);
    return ML_DEPLOY_VOTE_ACCEPTED;
}

MlDeployPollOutcome ml_deploy_poll_interrupt_or_commit(MPI_Comm comm, int region_id,
                                                       uint64_t expected_txn_id,
                                                       uint64_t force_interrupt_mask,
                                                       bool finish_window,
                                                       uint64_t *out_interrupt_mask)
{
    if(out_interrupt_mask) {*out_interrupt_mask = 0ULL;}
    int fatal_loc = g_fatal_recovery_fault ? 1 : 0, fatal_any = 0;
    MPI_Allreduce(&fatal_loc, &fatal_any, 1, MPI_INT, MPI_LOR, comm);
    if(fatal_any) {
        g_fatal_recovery_fault = true;
        if(out_interrupt_mask) {*out_interrupt_mask = ML_DEPLOY_INT_PROTOCOL_DIVERGENCE;}
        return ML_DEPLOY_POLL_FATAL_RECOVERY;
    }

    const bool valid_r = valid_region_id(region_id);
    const bool is_open = valid_r && (g_regions[region_id].state == ML_DEPLOY_OPEN_WINDOW);

    const uint64_t active_txn = is_open ? g_regions[region_id].active_desc.txn_id : 0ULL;
    const uint64_t loc_chk[5] = {
        valid_r ? (uint64_t)region_id : UINT64_MAX,
        expected_txn_id,
        active_txn,
        is_open ? 1ULL : 0ULL,
        finish_window ? 1ULL : 0ULL
    };
    uint64_t mn[5] = {0}, mx[5] = {0};
    MPI_Allreduce(loc_chk, mn, 5, MPI_UINT64_T, MPI_MIN, comm);
    MPI_Allreduce(loc_chk, mx, 5, MPI_UINT64_T, MPI_MAX, comm);

    const uint64_t loc_int = (is_open ? g_regions[region_id].local_interrupt_mask : 0ULL) | force_interrupt_mask;
    uint64_t global_int = 0ULL;
    MPI_Allreduce(&loc_int, &global_int, 1, MPI_UINT64_T, MPI_BOR, comm);

    /* Fail closed on region_id / txn_id divergence or non-open region without asymmetric callbacks. */
    if(mn[0] != mx[0] || mn[0] == UINT64_MAX || mn[3] == 0ULL ||
       mn[1] != mx[1] || mn[2] != mx[2] || mn[1] != mn[2] || mn[2] == 0ULL) {
        if(out_interrupt_mask) {*out_interrupt_mask = ML_DEPLOY_INT_PROTOCOL_DIVERGENCE;}
        return ML_DEPLOY_POLL_PROTOCOL_ERROR;
    }

    MlDeployRegionState &r = g_regions[region_id];
    /* Conflicting finish_window across ranks on an agreed open window -> unanimous rollback! */
    if(mn[4] != mx[4]) {
        global_int |= ML_DEPLOY_INT_PROTOCOL_DIVERGENCE;
    }

    if(global_int != 0ULL) {
        if(out_interrupt_mask) {*out_interrupt_mask = global_int;}
        const bool rb_ok = rollback_open_region_collective(comm, r, global_int);
        if(!rb_ok) {return ML_DEPLOY_POLL_FATAL_RECOVERY;}
        /* Replay any now-unfenced deferred native writes in strict head-blocking FIFO order. */
        if(!drain_released_deferred_writes_collective(comm)) {return ML_DEPLOY_POLL_FATAL_RECOVERY;}
        return ML_DEPLOY_POLL_ROLLED_BACK;
    }

    if(mn[4] == 1ULL) {
        const double saved_ms = r.agreed_saved_est_ms;
        bool ok_app = false;
        try {
            ok_app = r.adapter.apply_scratch(
                r.adapter.user_ctx,
                r.local_keys.empty() ? nullptr : r.local_keys.data(),
                (int)r.local_keys.size(),
                r.scratch_buf.empty() ? nullptr : r.scratch_buf.data(),
                r.scratch_bytes, r.active_fg_exec);
            fence_exec_if_needed(r.active_fg_exec, r.active_host_sync);
        } catch(...) {
            ok_app = false;
        }
        bool ok_ext = true;
        if(ok_app && r.policy.exterior_mode == ML_EXTERIOR_STAGED && r.adapter.apply_exterior_commit) {
            try {
                ok_ext = r.adapter.apply_exterior_commit(
                    r.adapter.user_ctx,
                    r.scratch_buf.empty() ? nullptr : r.scratch_buf.data(),
                    r.scratch_bytes, r.active_fg_exec);
                fence_exec_if_needed(r.active_fg_exec, r.active_host_sync);
            } catch(...) {
                ok_ext = false;
            }
        }
        int ok_i = (ok_app && ok_ext) ? 1 : 0, ok_all = 0;
        MPI_Allreduce(&ok_i, &ok_all, 1, MPI_INT, MPI_LAND, comm);
        if(!ok_all) {
            /* Endpoint apply failure at t_1 MUST NOT restore t_0 state or replay deferred writes:
             * exterior universe is already at t_1. Latch fatal fault immediately without post-vote
             * fence or storage reuse! */
            remove_open_window(r);
            r.in_proposing       = false;
            r.proposal_completed = false;
            r.exterior_published = false;
            if(g_active_proposing_region == r.region_id) {g_active_proposing_region = -1;}
            r.last_interrupt_mask = ML_DEPLOY_INT_PROTOCOL_DIVERGENCE;
            g_fatal_recovery_fault = true;
            if(out_interrupt_mask) {*out_interrupt_mask = ML_DEPLOY_INT_PROTOCOL_DIVERGENCE;}
            return ML_DEPLOY_POLL_FATAL_RECOVERY;
        }
        remove_open_window(r);
        clear_txn_resources(r, /*already_fenced=*/true);
        r.last_interrupt_mask = 0ULL;
        r.econ.committed++;
        r.econ.total_saved_ms += saved_ms;
        r.consec_rejections = 0;
        r.state             = ML_DEPLOY_READY;
        if(!drain_released_deferred_writes_collective(comm)) {return ML_DEPLOY_POLL_FATAL_RECOVERY;}
        return ML_DEPLOY_POLL_COMMITTED;
    }

    return ML_DEPLOY_POLL_CONTINUE;
}

bool ml_deploy_get_open_txn_desc(int region_id, MlDeployTxnDesc &out_desc)
{
    out_desc = MlDeployTxnDesc{};
    if(!valid_region_id(region_id)) {return false;}
    const MlDeployRegionState &r = g_regions[region_id];
    if(r.state != ML_DEPLOY_OPEN_WINDOW) {return false;}
    out_desc = r.active_desc;
    return true;
}

bool ml_deploy_emergency_abort_all(MPI_Comm comm, uint64_t reason_mask)
{
    /* Establish all-rank fatal/region-count agreement BEFORE any zero-region early return (no 0/1 deadlock!). */
    const int chk_loc[2] = {g_fatal_recovery_fault ? 1 : 0, g_n_regions};
    int chk_mn[2] = {0, 0}, chk_mx[2] = {0, 0};
    MPI_Allreduce(chk_loc, chk_mn, 2, MPI_INT, MPI_MIN, comm);
    MPI_Allreduce(chk_loc, chk_mx, 2, MPI_INT, MPI_MAX, comm);
    if(chk_mx[0] != 0 || chk_mn[1] != chk_mx[1]) {
        g_fatal_recovery_fault = true;
        discard_all_proposing_local(/*already_fenced=*/true);
        return false;
    }
    if(chk_mx[1] == 0) {return true;}
    discard_all_proposing_local(/*already_fenced=*/true);
    /* Verify identical open-window count across ranks, then pop in strict LIFO order. */
    int n_open = g_ml_deploy_active_open_windows;
    int n_min = 0, n_max = 0;
    MPI_Allreduce(&n_open, &n_min, 1, MPI_INT, MPI_MIN, comm);
    MPI_Allreduce(&n_open, &n_max, 1, MPI_INT, MPI_MAX, comm);
    if(n_min != n_max) {g_fatal_recovery_fault = true; return false;}

    bool all_ok = true;
    while(g_ml_deploy_active_open_windows > 0) {
        const int rid = g_open_region_stack[g_ml_deploy_active_open_windows - 1];
        int r_min = 0, r_max = 0;
        MPI_Allreduce(&rid, &r_min, 1, MPI_INT, MPI_MIN, comm);
        MPI_Allreduce(&rid, &r_max, 1, MPI_INT, MPI_MAX, comm);
        if(r_min != r_max || !valid_region_id(rid)) {g_fatal_recovery_fault = true; return false;}
        if(!rollback_open_region_collective(comm, g_regions[rid], reason_mask)) {all_ok = false;}
    }
    if(!all_ok) {g_fatal_recovery_fault = true;}
    return all_ok;
}

bool ml_deploy_on_topology_change(MPI_Comm comm, uint64_t new_topo_epoch)
{
    /* Collective agreement on fatal fault & region count BEFORE any zero-region return (prevents 0/1 deadlock). */
    const int chk_loc[2] = {g_fatal_recovery_fault ? 1 : 0, g_n_regions};
    int chk_mn[2] = {0, 0}, chk_mx[2] = {0, 0};
    MPI_Allreduce(chk_loc, chk_mn, 2, MPI_INT, MPI_MIN, comm);
    MPI_Allreduce(chk_loc, chk_mx, 2, MPI_INT, MPI_MAX, comm);
    if(chk_mx[0] != 0 || chk_mn[1] != chk_mx[1]) {
        g_fatal_recovery_fault = true;
        discard_all_proposing_local(/*already_fenced=*/true);
        return false;
    }
    if(chk_mx[1] == 0) {return true;}
    /* Strict restore-then-drain contract: roll back all open windows FIRST; only if ALL restores
     * succeed, replay deferred native writes before topology/particle-order mutation! */
    const bool ok_abort = ml_deploy_emergency_abort_all(comm, ML_DEPLOY_INT_TOPOLOGY_CHANGE);
    if(!ok_abort) {
        g_fatal_recovery_fault = true;
        return false;
    }
    const bool ok_drain = drain_released_deferred_writes_collective(comm);
    if(!ok_drain) {
        g_fatal_recovery_fault = true;
        return false;
    }
    /* Collectively reduce per-region topology invalidation across all ranks so a rank-local
     * stamp advance on one rank never splits replicated lifecycle state across ranks! */
    static_assert(ML_DEPLOY_MAX_REGIONS <= 64, "inv_loc bitmask requires ML_DEPLOY_MAX_REGIONS <= 64");
    uint64_t inv_loc = 0ULL;
    for(int i = 0; i < g_n_regions; i++) {
        const MlDeployRegionState &r = g_regions[i];
        if(!r.used || r.op_topology_invariant != 0) {continue;}
        const bool ver_stale  = r.verified_id.is_valid() && (r.verified_id.topology_epoch != new_topo_epoch);
        const bool pend_stale = r.pending_verify_id.is_valid() && (r.pending_verify_id.topology_epoch != new_topo_epoch);
        if(ver_stale || pend_stale) {inv_loc |= (1ULL << (uint64_t)i);}
    }
    uint64_t inv_all = 0ULL;
    MPI_Allreduce(&inv_loc, &inv_all, 1, MPI_UINT64_T, MPI_BOR, comm);
    for(int i = 0; i < g_n_regions; i++) {
        if((inv_all & (1ULL << (uint64_t)i)) != 0ULL) {
            abandon_model_identity_to_training(g_regions[i]);
        }
    }
    return true;
}

bool ml_deploy_write_fence_hit_and_signal_slow(const MlParticleKey &key, uint64_t interrupt_reason,
                                               int *out_hit_region_id)
{
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
    int total_probes = 0;
#endif
    bool hit_any = false;
    int first_hit = -1;
    for(int i = 0; i < g_ml_deploy_active_open_windows; i++) {
        MlDeployRegionState &r = g_regions[g_open_region_stack[i]];
        int p = 0;
        const bool hit = r.member_hash.contains(key, p);
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
        total_probes += p;
#else
        (void)p;
#endif
        if(hit) {
            r.local_interrupt_mask |= interrupt_reason;
            if(!hit_any) {first_hit = r.region_id;}
            hit_any = true;
            /* Member sets of concurrent open windows are disjoint by admission veto, so break. */
            break;
        }
    }
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
    g_last_fence_probes = total_probes;
#endif
    if(hit_any && out_hit_region_id) {*out_hit_region_id = first_hit;}
    return hit_any;
}

bool ml_deploy_is_key_fenced_slow(const MlParticleKey &key)
{
    return ml_deploy_find_fenced_region_slow(key) >= 0;
}

int ml_deploy_find_fenced_region_slow(const MlParticleKey &key)
{
    for(int i = 0; i < g_ml_deploy_active_open_windows; i++) {
        const MlDeployRegionState &r = g_regions[g_open_region_stack[i]];
        int p = 0;
        if(r.member_hash.contains(key, p)) {return r.region_id;}
    }
    return -1;
}

void ml_deploy_signal_interrupt(int region_id, uint64_t interrupt_reason)
{
    if(!valid_region_id(region_id)) {return;}
    MlDeployRegionState &r = g_regions[region_id];
    if(r.state == ML_DEPLOY_OPEN_WINDOW || r.in_proposing) {
        r.local_interrupt_mask |= interrupt_reason;
    }
}

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
int ml_deploy_last_fence_probes(void) {return g_last_fence_probes;}
#endif

bool ml_deploy_get_region_status(int region_id, MlDeployRegionStatus &out)
{
    out = MlDeployRegionStatus{};
    if(!valid_region_id(region_id)) {return false;}
    const MlDeployRegionState &r = g_regions[region_id];
    out.region_id           = r.region_id;
    out.op_id               = r.op_id;
    out.slot_id             = r.slot_id;
    out.state               = r.in_proposing ? ML_DEPLOY_PROPOSING : r.state;
    memcpy(out.name, r.name, sizeof(out.name));
    memcpy(out.op_name, r.op_name, sizeof(out.op_name));
    out.policy_hash         = r.policy_hash;
    out.verified_id         = r.verified_id;
    out.pending_verify_id   = r.pending_verify_id;
    out.open_txn            = r.active_desc;
    out.shadow_passes       = r.shadow_passes;
    out.consec_rejections   = r.consec_rejections;
    out.cooldown_steps      = r.cooldown_steps;
    out.cooldown_remaining  = r.cooldown_remaining;
    out.last_veto_mask      = r.last_veto_mask;
    out.last_interrupt_mask = r.last_interrupt_mask;
    out.econ                = r.econ;
    return true;
}

void ml_deploy_register_before_restart_hook(MlDeployBeforeRestartHookFn pre_fn,
                                            void *user_ctx,
                                            MlDeployBeforeRestartHookFn post_fn)
{
    g_before_restart_hook      = pre_fn;
    g_after_restart_drain_hook = post_fn;
    g_before_restart_ctx       = user_ctx;
}

void ml_deploy_register_restart_blob_hooks(MlDeploySaveBlobHookFn save_fn,
                                           MlDeployLoadBlobHookFn load_fn,
                                           void *user_ctx)
{
    g_restart_save_blob_fn = save_fn;
    g_restart_load_blob_fn = load_fn;
    g_restart_blob_ctx     = user_ctx;
}

bool ml_deploy_before_restart_write(MPI_Comm comm)
{
    /* Collective agreement on fatal fault, region count, AND pre/post restart hook registration
     * BEFORE any early return or callback invocation (prevents asymmetric-hook deadlock). */
    const int chk_loc[4] = {
        g_fatal_recovery_fault ? 1 : 0,
        g_n_regions,
        g_before_restart_hook ? 1 : 0,
        g_after_restart_drain_hook ? 1 : 0
    };
    int chk_mn[4] = {0, 0, 0, 0}, chk_mx[4] = {0, 0, 0, 0};
    MPI_Allreduce(chk_loc, chk_mn, 4, MPI_INT, MPI_MIN, comm);
    MPI_Allreduce(chk_loc, chk_mx, 4, MPI_INT, MPI_MAX, comm);
    if(chk_mx[0] != 0 || chk_mn[1] != chk_mx[1] || chk_mn[2] != chk_mx[2] || chk_mn[3] != chk_mx[3]) {
        g_fatal_recovery_fault = true;
        discard_all_proposing_local(/*already_fenced=*/true);
        return false;
    }
    /* Step 0: Pre-drain hook (drains non-Engine-2 classical pockets & closes due windows). */
    if(chk_mn[2] != 0) {
        int hk_loc = g_before_restart_hook(comm, g_before_restart_ctx) ? 1 : 0;
        int hk_all = 0;
        MPI_Allreduce(&hk_loc, &hk_all, 1, MPI_INT, MPI_LAND, comm);
        if(!hk_all) {
            g_fatal_recovery_fault = true;
            discard_all_proposing_local(/*already_fenced=*/true);
            return false;
        }
    }
    if(chk_mx[1] > 0) {
        /* Step 1: Discard any PROPOSING regions (never call restore_snapshot on PROPOSING!). */
        discard_all_proposing_local(/*already_fenced=*/true);

        /* Step 2: Roll back ALL OPEN_WINDOW regions in strict LIFO order BEFORE any deferred replay. */
        const bool ok_rb = ml_deploy_emergency_abort_all(comm, ML_DEPLOY_INT_RESTART);
        if(!ok_rb) {
            /* NEVER replay deferred writes onto partially restored state! */
            g_fatal_recovery_fault = true;
            return false;
        }

        /* Step 3: ONLY after all restores succeeded, drain pending deferred native writes. */
        if(!drain_released_deferred_writes_collective(comm)) {
            return false;
        }
    }
    /* Step 4: Post-drain hook AFTER all Engine 2 rollbacks and deferred-write replays completed,
     * so elapsed recovery, force refresh, and boundary reconciliation run against the FINAL state! */
    if(chk_mn[3] != 0) {
        int ph_loc = g_after_restart_drain_hook(comm, g_before_restart_ctx) ? 1 : 0;
        int ph_all = 0;
        MPI_Allreduce(&ph_loc, &ph_all, 1, MPI_INT, MPI_LAND, comm);
        if(!ph_all) {
            g_fatal_recovery_fault = true;
            return false;
        }
    }
    return true;
}

bool ml_deploy_save_state(FILE *fd)
{
    if(!fd || g_fatal_recovery_fault) {return false;}
    /* Refuse to serialize an active PROPOSING or OPEN_WINDOW region (must drain first). */
    for(int i = 0; i < g_n_regions; i++) {
        if(g_regions[i].used && (g_regions[i].in_proposing || g_regions[i].state == ML_DEPLOY_OPEN_WINDOW)) {
            return false;
        }
    }

    std::vector<GmldRecord> recs;
  try {
    recs.reserve((size_t)g_n_regions + g_staged_gmld.recs.size());
    for(int i = 0; i < g_n_regions; i++) {
        const MlDeployRegionState &r = g_regions[i];
        if(!r.used) {continue;}
        GmldRecord rec{};
        memcpy(rec.region_name, r.name, sizeof(rec.region_name));
        memcpy(rec.op_name, r.op_name, sizeof(rec.op_name));
        rec.slot_id        = (int32_t)r.slot_id;
        rec.state          = (int32_t)r.state;
        rec.shadow_passes  = (int32_t)r.shadow_passes;
        rec.consec_rej     = (int32_t)r.consec_rejections;
        rec.cooldown_steps = (int32_t)r.cooldown_steps;
        rec.cooldown_rem   = (int32_t)r.cooldown_remaining;
        rec.policy_hash    = r.policy_hash;
        rec.ver_gen        = r.verified_id.generation;
        rec.ver_topo       = r.verified_id.topology_epoch;
        rec.ver_hash       = r.verified_id.content_hash;
        rec.pend_gen       = r.pending_verify_id.generation;
        rec.pend_topo      = r.pending_verify_id.topology_epoch;
        rec.pend_hash      = r.pending_verify_id.content_hash;
        rec.econ_u64[0]    = r.econ.proposals;
        rec.econ_u64[1]    = r.econ.accepted;
        rec.econ_u64[2]    = r.econ.rejected;
        rec.econ_u64[3]    = r.econ.committed;
        rec.econ_u64[4]    = r.econ.rolled_back;
        rec.econ_u64[5]    = r.econ.shadow_evals;
        rec.econ_f64[0]    = r.econ.total_eval_ms;
        rec.econ_f64[1]    = r.econ.total_rollback_ms;
        rec.econ_f64[2]    = r.econ.total_saved_ms;
        recs.push_back(rec);
    }
    /* Preserve any unmatched validated dormant records from restart alongside live regions so
     * Mode X -> Mode 0 -> Mode X restarts never drop dormant region state even if other regions live! */
    if(g_staged_gmld.status == GMLD_STAGE_OK && !g_staged_gmld.recs.empty()) {
        for(const GmldRecord &drec : g_staged_gmld.recs) {
            bool dup = false;
            for(const GmldRecord &lrec : recs) {
                if(strncmp(drec.region_name, lrec.region_name, 32u) == 0 &&
                   strncmp(drec.op_name, lrec.op_name, 32u) == 0 &&
                   drec.slot_id == lrec.slot_id) {
                    dup = true;
                    break;
                }
            }
            if(!dup) {recs.push_back(drec);}
        }
    }
    /* Canonical deterministic order by (region_name, op_name, slot_id). */
    std::sort(recs.begin(), recs.end(), [](const GmldRecord &a, const GmldRecord &b) {
        const int c1 = strncmp(a.region_name, b.region_name, 32u);
        if(c1 != 0) {return c1 < 0;}
        const int c2 = strncmp(a.op_name, b.op_name, 32u);
        if(c2 != 0) {return c2 < 0;}
        return a.slot_id < b.slot_id;
    });

    /* Shared serialized GMLD record limit (sized for live + dormant records across subsystems). */
    constexpr uint32_t GMLD_MAX_SERIALIZED_RECS = (uint32_t)(ML_DEPLOY_MAX_REGIONS * 4);
    if(recs.size() > (size_t)GMLD_MAX_SERIALIZED_RECS) {return false;}

    uint64_t chk = 14695981039346656037ULL;
    const char magic[4] = {'G', 'M', 'L', 'D'};
    const uint32_t hdr[3] = {1u, (uint32_t)recs.size(), 0u};
    if(fwrite(magic, 1, 4, fd) != 4) {return false;}
    chk = ml_fnv1a64_bytes(magic, 4, chk);
    if(fwrite(hdr, sizeof(uint32_t), 3, fd) != 3) {return false;}
    chk = ml_fnv1a64_bytes(hdr, sizeof(hdr), chk);
    for(const GmldRecord &rec : recs) {
        if(!write_gmld_record(fd, rec, chk)) {return false;}
    }
    if(fwrite(&chk, sizeof(chk), 1, fd) != 1) {return false;}
  } catch(...) {
    return false;
  }
    /* Optional GMLB outer framing envelope ('GMLB' magic + uint32 len + payload + uint64 FNV-1a64).
     * The outer envelope is unversioned; format versioning lives inside the coordinator payload.
     * When Superstep is disabled (Mode 0, no live blob hook), re-emit any validated staged GMLB
     * blob retained from restart so Mode 2 -> Mode 0 -> Mode 2 NEVER drops lifetime drift budgets! */
    const bool have_live_blob = (g_restart_save_blob_fn != nullptr);
    const bool have_retained_blob = (!have_live_blob && g_staged_gmld.status == GMLD_STAGE_OK && !g_staged_gmld.blob.empty());
    if(have_live_blob || have_retained_blob) {
        std::vector<uint8_t> blob;
        try {
            if(have_live_blob) {
                if(!g_restart_save_blob_fn(blob, g_restart_blob_ctx) || blob.size() > (4u << 20)) {return false;}
            } else {
                blob = g_staged_gmld.blob;
                if(blob.size() > (4u << 20)) {return false;}
            }
        } catch(...) {
            return false;
        }
        const char bmagic[4] = {'G', 'M', 'L', 'B'};
        const uint32_t blen  = (uint32_t)blob.size();
        uint64_t bchk = 14695981039346656037ULL;
        if(fwrite(bmagic, 1, 4, fd) != 4) {return false;}
        bchk = ml_fnv1a64_bytes(bmagic, 4, bchk);
        if(fwrite(&blen, sizeof(blen), 1, fd) != 1) {return false;}
        bchk = ml_fnv1a64_bytes(&blen, sizeof(blen), bchk);
        if(blen > 0u) {
            if(fwrite(blob.data(), 1, blen, fd) != blen) {return false;}
            bchk = ml_fnv1a64_bytes(blob.data(), blen, bchk);
        }
        if(fwrite(&bchk, sizeof(bchk), 1, fd) != 1) {return false;}
    }
    return true;
}

bool ml_deploy_load_state_staged(FILE *fd, bool saw_eof)
{
    g_staged_gmld = GmldStaged{};
    if(saw_eof) {
        g_staged_gmld.status = GMLD_STAGE_EOF;
        return true;
    }
    if(!fd) {
        g_staged_gmld.status = GMLD_STAGE_CORRUPT;
        return false;
    }

    uint64_t chk = 14695981039346656037ULL;
    char magic[4] = {0};
    uint32_t hdr[3] = {0, 0, 0};
    if(fread(magic, 1, 4, fd) != 4 || memcmp(magic, "GMLD", 4) != 0) {
        g_staged_gmld.status = GMLD_STAGE_CORRUPT;
        return false;
    }
    chk = ml_fnv1a64_bytes(magic, 4, chk);
    if(fread(hdr, sizeof(uint32_t), 3, fd) != 3) {
        g_staged_gmld.status = GMLD_STAGE_CORRUPT;
        return false;
    }
    chk = ml_fnv1a64_bytes(hdr, sizeof(hdr), chk);
    constexpr uint32_t GMLD_MAX_SERIALIZED_RECS = (uint32_t)(ML_DEPLOY_MAX_REGIONS * 4);
    const uint32_t ver = hdr[0], n_rec = hdr[1], resv = hdr[2];
    if(ver != 1u || n_rec > GMLD_MAX_SERIALIZED_RECS || resv != 0u) {
        g_staged_gmld.status = GMLD_STAGE_CORRUPT;
        return false;
    }

    std::vector<GmldRecord> recs;
  try {
    recs.resize(n_rec);
    for(uint32_t i = 0; i < n_rec; i++) {
        if(!read_gmld_record(fd, recs[i], chk)) {
            g_staged_gmld.status = GMLD_STAGE_CORRUPT;
            return false;
        }
        /* Validate names, enum range (never PROPOSING/OPEN_WINDOW), non-negative counts, finite doubles. */
        if(recs[i].region_name[31] != '\0' || recs[i].region_name[0] == '\0' ||
           recs[i].op_name[31] != '\0' || recs[i].op_name[0] == '\0' || recs[i].slot_id < 0) {
            g_staged_gmld.status = GMLD_STAGE_CORRUPT;
            return false;
        }
        const int st = recs[i].state;
        if(st != ML_DEPLOY_TRAINING && st != ML_DEPLOY_SHADOW_VERIFY &&
           st != ML_DEPLOY_READY && st != ML_DEPLOY_FALLBACK_AND_RETRAIN) {
            g_staged_gmld.status = GMLD_STAGE_CORRUPT;
            return false;
        }
        if(recs[i].shadow_passes < 0 || recs[i].consec_rej < 0 ||
           recs[i].cooldown_steps < 0 || recs[i].cooldown_rem < 0) {
            g_staged_gmld.status = GMLD_STAGE_CORRUPT;
            return false;
        }
        for(int k = 0; k < 3; k++) {
            if(!std::isfinite(recs[i].econ_f64[k]) || recs[i].econ_f64[k] < 0.0) {
                g_staged_gmld.status = GMLD_STAGE_CORRUPT;
                return false;
            }
        }
    }

    uint64_t stored_chk = 0;
    if(fread(&stored_chk, sizeof(stored_chk), 1, fd) != 1 || stored_chk != chk) {
        g_staged_gmld.status = GMLD_STAGE_CORRUPT;
        return false;
    }

    /* Canonical sorted digest for collective cross-rank agreement. */
    std::sort(recs.begin(), recs.end(), [](const GmldRecord &a, const GmldRecord &b) {
        const int c1 = strncmp(a.region_name, b.region_name, 32u);
        if(c1 != 0) {return c1 < 0;}
        const int c2 = strncmp(a.op_name, b.op_name, 32u);
        if(c2 != 0) {return c2 < 0;}
        return a.slot_id < b.slot_id;
    });
    uint64_t dig = 14695981039346656037ULL;
    for(const GmldRecord &rec : recs) {dig = hash_gmld_record(rec, dig);}

    /* Optional GMLB outer framing envelope (clean EOF when absent; I/O read errors strictly rejected;
     * payload format version is validated by the registered coordinator load hook). */
    std::vector<uint8_t> staged_blob;
    char bmagic[4] = {0};
    const size_t n_bm = fread(bmagic, 1, 4, fd);
    if(n_bm == 0u) {
        if(ferror(fd) || !feof(fd)) {
            g_staged_gmld.status = GMLD_STAGE_CORRUPT;
            return false;
        }
    } else {
        if(n_bm != 4u || memcmp(bmagic, "GMLB", 4) != 0) {
            g_staged_gmld.status = GMLD_STAGE_CORRUPT;
            return false;
        }
        uint32_t blen = 0u;
        if(fread(&blen, sizeof(blen), 1, fd) != 1 || blen > (4u << 20)) {
            g_staged_gmld.status = GMLD_STAGE_CORRUPT;
            return false;
        }
        try {
            staged_blob.resize(blen);
        } catch(...) {
            g_staged_gmld.status = GMLD_STAGE_CORRUPT;
            return false;
        }
        if(blen > 0u && fread(staged_blob.data(), 1, blen, fd) != blen) {
            g_staged_gmld.status = GMLD_STAGE_CORRUPT;
            return false;
        }
        uint64_t bchk = 14695981039346656037ULL;
        bchk = ml_fnv1a64_bytes(bmagic, 4, bchk);
        bchk = ml_fnv1a64_bytes(&blen, sizeof(blen), bchk);
        if(blen > 0u) {bchk = ml_fnv1a64_bytes(staged_blob.data(), blen, bchk);}
        uint64_t stored_bchk = 0ULL;
        if(fread(&stored_bchk, sizeof(stored_bchk), 1, fd) != 1 || stored_bchk != bchk) {
            g_staged_gmld.status = GMLD_STAGE_CORRUPT;
            return false;
        }
        /* Reject trailing bytes or I/O errors after a valid GMLB checksum (require clean EOF). */
        uint8_t extra_b = 0u;
        if(fread(&extra_b, 1, 1, fd) != 0u || ferror(fd) || !feof(fd)) {
            g_staged_gmld.status = GMLD_STAGE_CORRUPT;
            return false;
        }
        dig = ml_fnv1a64_bytes(&bchk, sizeof(bchk), dig);
    }

    g_staged_gmld.recs   = std::move(recs);
    g_staged_gmld.blob   = std::move(staged_blob);
    g_staged_gmld.digest = dig;
    g_staged_gmld.status = GMLD_STAGE_OK;
    return true;
  } catch(...) {
    g_staged_gmld = {};
    g_staged_gmld.status = GMLD_STAGE_CORRUPT;
    return false;
  }
}

bool ml_deploy_rebind_after_restart(MPI_Comm comm, uint64_t current_topo_epoch, bool check_topo_epoch)
{
    /* Verify live registry agreement first. If zero regions are registered across all ranks
     * (e.g., restart(1) before optional modules register), validate GMLD without locking out future registration. */
    int n_min = 0, n_max = 0;
    MPI_Allreduce(&g_n_regions, &n_min, 1, MPI_INT, MPI_MIN, comm);
    MPI_Allreduce(&g_n_regions, &n_max, 1, MPI_INT, MPI_MAX, comm);
    if(n_min != n_max) {
        demote_all_regions_to_training();
        g_staged_gmld = GmldStaged{};
        return false;
    }
    if(n_max > 0 && !ml_deploy_finalize_registry(comm)) {
        demote_all_regions_to_training();
        g_staged_gmld = GmldStaged{};
        return false;
    }

    const uint64_t st_bits[3] = {
        (g_staged_gmld.status == GMLD_STAGE_EOF) ? 1ULL : 0ULL,
        (g_staged_gmld.status == GMLD_STAGE_OK) ? 1ULL : 0ULL,
        (g_staged_gmld.status == GMLD_STAGE_CORRUPT || g_staged_gmld.status == GMLD_STAGE_NONE) ? 1ULL : 0ULL
    };
    uint64_t st_any[3] = {0, 0, 0};
    MPI_Allreduce(st_bits, st_any, 3, MPI_UINT64_T, MPI_BOR, comm);

    /* Legacy restart file (all-rank EOF): clean empty TRAINING state -> return true! */
    if(st_any[0] && !st_any[1] && !st_any[2]) {
        demote_all_regions_to_training();
        g_staged_gmld = GmldStaged{};
        return true;
    }
    /* Any corrupt rank, unstaged rank, or mixed EOF/OK -> unanimous demotion & fail closed! */
    if(st_any[2] || (st_any[0] && st_any[1])) {
        demote_all_regions_to_training();
        g_staged_gmld = GmldStaged{};
        return false;
    }

    /* All ranks staged OK: verify identical record count & canonical sorted digest across all ranks! */
    const uint64_t loc_d[2] = {(uint64_t)g_staged_gmld.recs.size(), g_staged_gmld.digest};
    uint64_t mn_d[2] = {0, 0}, mx_d[2] = {0, 0};
    MPI_Allreduce(loc_d, mn_d, 2, MPI_UINT64_T, MPI_MIN, comm);
    MPI_Allreduce(loc_d, mx_d, 2, MPI_UINT64_T, MPI_MAX, comm);
    if(mn_d[0] != mx_d[0] || mn_d[1] != mx_d[1]) {
        demote_all_regions_to_training();
        g_staged_gmld = GmldStaged{};
        return false;
    }

    /* If zero regions are registered yet, retain validated non-empty staged records so late
     * post-restart region registration can bind them in a subsequent collective rebind call! */
    if(n_max == 0) {
        if(g_staged_gmld.recs.empty() && g_staged_gmld.blob.empty()) {g_staged_gmld = GmldStaged{};}
        return true;
    }

    /* Rebind every live region in canonical live-registry order (identical collective sequence on all ranks). */
    demote_all_regions_to_training();
    for(int i = 0; i < g_n_regions; i++) {
        MlDeployRegionState &r = g_regions[i];
        const GmldRecord *match = nullptr;
        for(const GmldRecord &rec : g_staged_gmld.recs) {
            if(strncmp(rec.region_name, r.name, 32u) == 0 &&
               strncmp(rec.op_name, r.op_name, 32u) == 0 &&
               rec.slot_id == r.slot_id) {
                match = &rec;
                break;
            }
        }
        int matched_loc = match ? 1 : 0, matched_all = 0;
        MPI_Allreduce(&matched_loc, &matched_all, 1, MPI_INT, MPI_LAND, comm);
        if(!matched_all) {
            /* Missing/unmatched region -> unanimously remains in TRAINING. */
            continue;
        }

        MlDeployEconomics rest_econ{};
        rest_econ.proposals         = match->econ_u64[0];
        rest_econ.accepted          = match->econ_u64[1];
        rest_econ.rejected          = match->econ_u64[2];
        rest_econ.committed         = match->econ_u64[3];
        rest_econ.rolled_back       = match->econ_u64[4];
        rest_econ.shadow_evals      = match->econ_u64[5];
        rest_econ.total_eval_ms     = match->econ_f64[0];
        rest_econ.total_rollback_ms = match->econ_f64[1];
        rest_econ.total_saved_ms    = match->econ_f64[2];

        if(match->state == ML_DEPLOY_TRAINING) {
            r.state              = ML_DEPLOY_TRAINING;
            r.consec_rejections  = match->consec_rej;
            r.cooldown_steps     = match->cooldown_steps;
            r.cooldown_remaining = match->cooldown_rem;
            r.econ               = rest_econ;
            continue;
        }
        if(match->state == ML_DEPLOY_FALLBACK_AND_RETRAIN) {
            /* Restore failed model identity so same-model cooldown is preserved across restart! */
            const MlModelIdentity saved_ver{match->ver_gen, match->ver_topo, match->ver_hash};
            r.state              = ML_DEPLOY_FALLBACK_AND_RETRAIN;
            r.verified_id        = saved_ver.is_valid() ? saved_ver : MlModelIdentity{};
            r.consec_rejections  = match->consec_rej;
            r.cooldown_steps     = match->cooldown_steps;
            r.cooldown_remaining = match->cooldown_rem;
            r.econ               = rest_econ;
            continue;
        }

        /* READY or SHADOW_VERIFY: verify Engine 1 live published identity matches unanimously! */
        const MlModelIdentity target_id = (match->state == ML_DEPLOY_READY)
            ? MlModelIdentity{match->ver_gen, match->ver_topo, match->ver_hash}
            : MlModelIdentity{match->pend_gen, match->pend_topo, match->pend_hash};
        MlModelIdentity live_id{};
        const bool has_live = ml_engine_get_published_identity(r.op_id, r.slot_id, live_id);
        const bool topo_ok  = !check_topo_epoch || topo_epoch_matches(r, live_id.topology_epoch, current_topo_epoch);
        const int id_ok_loc = (has_live && target_id.is_valid() && live_id == target_id && topo_ok) ? 1 : 0;
        int id_ok_all = 0;
        MPI_Allreduce(&id_ok_loc, &id_ok_all, 1, MPI_INT, MPI_LAND, comm);
        if(!id_ok_all) {
            /* Post-GML2-resume model mismatch on any rank -> unanimously demote to TRAINING! */
            r.state = ML_DEPLOY_TRAINING;
            r.econ  = rest_econ;
            continue;
        }

        r.econ               = rest_econ;
        r.consec_rejections  = match->consec_rej;
        r.cooldown_steps     = match->cooldown_steps;
        r.cooldown_remaining = match->cooldown_rem;

        const bool policy_same = (match->policy_hash == r.policy_hash);
        if(match->state == ML_DEPLOY_READY) {
            if(policy_same) {
                r.state             = ML_DEPLOY_READY;
                r.verified_id       = target_id;
                r.pending_verify_id = target_id;
                r.shadow_passes     = match->shadow_passes;
            } else {
                /* Policy changed across restart -> safely demote READY -> SHADOW_VERIFY (0 passes)! */
                r.state             = ML_DEPLOY_SHADOW_VERIFY;
                r.verified_id       = MlModelIdentity{};
                r.pending_verify_id = target_id;
                r.shadow_passes     = 0;
            }
        } else { /* ML_DEPLOY_SHADOW_VERIFY */
            r.state             = ML_DEPLOY_SHADOW_VERIFY;
            r.verified_id       = MlModelIdentity{};
            r.pending_verify_id = target_id;
            r.shadow_passes     = policy_same ? match->shadow_passes : 0;
        }
    }

    /* Restore optional coordinator state blob (e.g., keyed collisionless drift budgets) collectively. */
    const int has_b_loc = (!g_staged_gmld.blob.empty() && g_restart_load_blob_fn != nullptr) ? 1 : 0;
    int has_b_mn = 0, has_b_mx = 0;
    MPI_Allreduce(&has_b_loc, &has_b_mn, 1, MPI_INT, MPI_MIN, comm);
    MPI_Allreduce(&has_b_loc, &has_b_mx, 1, MPI_INT, MPI_MAX, comm);
    if(has_b_mn != has_b_mx) {
        demote_all_regions_to_training();
        g_staged_gmld = GmldStaged{};
        return false;
    }
    if(has_b_mn != 0) {
        int b_ok_loc = 0;
        try {
            b_ok_loc = g_restart_load_blob_fn(g_staged_gmld.blob.data(), g_staged_gmld.blob.size(), g_restart_blob_ctx) ? 1 : 0;
        } catch(...) {
            b_ok_loc = 0;
        }
        int b_ok_all = 0;
        MPI_Allreduce(&b_ok_loc, &b_ok_all, 1, MPI_INT, MPI_LAND, comm);
        if(!b_ok_all) {
            demote_all_regions_to_training();
            g_staged_gmld = GmldStaged{};
            return false;
        }
        g_staged_gmld.blob.clear();
    }

    /* Compact unmatched staged records IN PLACE (zero post-vote heap allocations!) so dormant
     * subsystems survive intermediate restarts even when other regions are registered. */
    size_t keep_n = 0u;
    for(size_t idx = 0u; idx < g_staged_gmld.recs.size(); idx++) {
        const GmldRecord &rec = g_staged_gmld.recs[idx];
        bool bound = false;
        for(int i = 0; i < g_n_regions; i++) {
            const MlDeployRegionState &r = g_regions[i];
            if(r.used &&
               strncmp(rec.region_name, r.name, 32u) == 0 &&
               strncmp(rec.op_name, r.op_name, 32u) == 0 &&
               rec.slot_id == r.slot_id) {
                bound = true;
                break;
            }
        }
        if(!bound) {
            if(keep_n != idx) {g_staged_gmld.recs[keep_n] = g_staged_gmld.recs[idx];}
            keep_n++;
        }
    }
    g_staged_gmld.recs.resize(keep_n);
    if(g_staged_gmld.recs.empty() && g_staged_gmld.blob.empty()) {
        g_staged_gmld = GmldStaged{};
    }
    return true;
}

#endif /* ML_NEURAL_POTENTIAL */

#ifdef ML_ENGINE_ENABLE_SELF_TESTS

#include <numeric>
#include <string>

namespace {

struct TestParticle
{
    MlParticleKey key{};
    double        val = 0.0;
};

struct DeferredWriteOp
{
    MlParticleKey key{};
    double        mul = 1.0;
    double        add = 0.0;
};

struct TestRegionCtx
{
    std::vector<TestParticle> *parts               = nullptr;
    double                    *exterior_target     = nullptr;
    double                     exterior_delta      = 0.0;
    double                     exterior_undo_val   = 0.0;
    bool                       exterior_applied    = false;
    bool                       inject_ood_veto     = false;
    bool                       inject_capture_fail = false;
    bool                       inject_restore_fail = false;
    bool                       inject_ext_commit_fail = false;
    bool                       use_real_device_eval = false;
    double                     proposal_delta      = 1.25;
    double                     eval_ms_report      = 0.15;
    double                     saved_ms_report     = 2.50;
    int                        restore_calls       = 0;
    int                        apply_calls         = 0;
    int                        retrain_calls       = 0;
    uint64_t                   last_retrain_mask   = 0;
    int                        tag_id              = -1;
    std::vector<int>          *restore_order       = nullptr;
    std::vector<DeferredWriteOp> deferred_queue;
    int                        deferred_replayed   = 0;

    int find_idx(const MlParticleKey &k) const
    {
        if(!parts) {return -1;}
        for(size_t i = 0; i < parts->size(); i++) {
            if((*parts)[i].key == k) {return (int)i;}
        }
        return -1;
    }
};

static bool test_capture_snapshot(void *vctx, const MlParticleKey *keys, int n_local,
                                  void *snap_buf, size_t snap_cap, size_t *out_bytes,
                                  const void * /*fg_exec*/)
{
    TestRegionCtx *ctx = static_cast<TestRegionCtx *>(vctx);
    if(ctx->inject_capture_fail) {return false;}
    const size_t need = (size_t)n_local * sizeof(double);
    if(need > snap_cap) {return false;}
    double *dst = static_cast<double *>(snap_buf);
    for(int i = 0; i < n_local; i++) {
        const int idx = ctx->find_idx(keys[i]);
        if(idx < 0) {return false;}
        dst[i] = (*ctx->parts)[idx].val;
    }
    *out_bytes = need;
    return true;
}

static bool test_propose_into_scratch(void *vctx, const MlModelLease &lease,
                                      const MlParticleKey *keys, int n_local,
                                      double /*window_dt*/, int /*multi_step*/,
                                      void *scratch_buf, size_t scratch_cap,
                                      MlDeployProposalReport &rep, const void *fg_exec)
{
    TestRegionCtx *ctx = static_cast<TestRegionCtx *>(vctx);
    rep = MlDeployProposalReport{};
    rep.eval_ms      = ctx->eval_ms_report;
    rep.saved_est_ms = ctx->saved_ms_report;
    if(!lease.active || lease.generation == 0ULL) {
        rep.valid = 0;
        rep.veto_mask = ML_DEPLOY_VETO_LEASE;
        return true;
    }
    if(ctx->inject_ood_veto) {
        rep.valid = 1;
        rep.veto_mask = ML_DEPLOY_VETO_OOD;
        return true;
    }
    const size_t need = (size_t)n_local * sizeof(double);
    if(need > scratch_cap) {
        rep.valid = 1;
        rep.veto_mask = ML_DEPLOY_VETO_CAPACITY;
        return true;
    }
    double *dst = static_cast<double *>(scratch_buf);
    if(ctx->use_real_device_eval && n_local > 0) {
        /* Real Engine 1 device inference via pinned stream-bound lease! */
        if(!fg_exec) {return false;}
        const Kokkos::DefaultExecutionSpace &exec = *static_cast<const Kokkos::DefaultExecutionSpace *>(fg_exec);
        Kokkos::View<double *, Kokkos::DefaultExecutionSpace>  d_in("e2_t_in", 2 * n_local);
        Kokkos::View<double *, Kokkos::DefaultExecutionSpace>  d_out("e2_t_out", n_local);
        Kokkos::View<uint8_t *, Kokkos::DefaultExecutionSpace> d_ood("e2_t_ood", n_local);
        auto h_in  = Kokkos::create_mirror_view(d_in);
        auto h_out = Kokkos::create_mirror_view(d_out);
        auto h_ood = Kokkos::create_mirror_view(d_ood);
        for(int i = 0; i < n_local; i++) {
            const int idx = ctx->find_idx(keys[i]);
            if(idx < 0) {return false;}
            const double x0 = -0.6 + 0.2 * (double)i;
            const double x1 = 0.5 * sin(3.0 * x0);
            h_in(2 * i + 0) = x0;
            h_in(2 * i + 1) = x1;
        }
        Kokkos::deep_copy(exec, d_in, h_in);
        if(!ml_engine_eval_batch_device_raw(lease, d_in.data(), d_out.data(), d_ood.data(), n_local, fg_exec)) {
            return false;
        }
        Kokkos::deep_copy(exec, h_out, d_out);
        Kokkos::deep_copy(exec, h_ood, d_ood);
        exec.fence();
        for(int i = 0; i < n_local; i++) {
            if(h_ood(i) == 0u) {
                rep.valid = 1;
                rep.veto_mask = ML_DEPLOY_VETO_OOD;
                return true;
            }
            dst[i] = h_out(i);
        }
    } else {
        for(int i = 0; i < n_local; i++) {
            const int idx = ctx->find_idx(keys[i]);
            if(idx < 0) {return false;}
            dst[i] = (*ctx->parts)[idx].val + ctx->proposal_delta * (double)lease.generation;
        }
    }
    rep.valid              = 1;
    rep.veto_mask          = 0ULL;
    rep.rel_residual       = 1.0e-5;
    rep.energy_rel_err     = 1.0e-6;
    rep.momentum_rel_err   = 1.0e-6;
    rep.mass_rel_err       = 0.0;
    rep.scratch_bytes_used = need;
    return true;
}

static bool test_apply_scratch(void *vctx, const MlParticleKey *keys, int n_local,
                               const void *scratch_buf, size_t scratch_bytes,
                               const void * /*fg_exec*/)
{
    TestRegionCtx *ctx = static_cast<TestRegionCtx *>(vctx);
    if(scratch_bytes != (size_t)n_local * sizeof(double)) {return false;}
    const double *src = static_cast<const double *>(scratch_buf);
    for(int i = 0; i < n_local; i++) {
        const int idx = ctx->find_idx(keys[i]);
        if(idx < 0) {return false;}
        (*ctx->parts)[idx].val = src[i];
    }
    ctx->apply_calls++;
    return true;
}

static bool test_restore_snapshot(void *vctx, const MlParticleKey *keys, int n_local,
                                  const void *snap_buf, size_t snap_bytes,
                                  const void * /*fg_exec*/)
{
    TestRegionCtx *ctx = static_cast<TestRegionCtx *>(vctx);
    if(ctx->inject_restore_fail) {return false;}
    if(snap_bytes != (size_t)n_local * sizeof(double)) {return false;}
    const double *src = static_cast<const double *>(snap_buf);
    for(int i = 0; i < n_local; i++) {
        const int idx = ctx->find_idx(keys[i]);
        if(idx < 0) {return false;}
        (*ctx->parts)[idx].val = src[i];
    }
    ctx->restore_calls++;
    if(ctx->restore_order && ctx->tag_id >= 0) {ctx->restore_order->push_back(ctx->tag_id);}
    return true;
}

static bool test_publish_exterior_undo(void *vctx, const void * /*scratch_buf*/, size_t /*scratch_bytes*/,
                                       const void * /*fg_exec*/)
{
    TestRegionCtx *ctx = static_cast<TestRegionCtx *>(vctx);
    if(!ctx->exterior_target) {return false;}
    ctx->exterior_undo_val = *ctx->exterior_target;
    *ctx->exterior_target += ctx->exterior_delta;
    ctx->exterior_applied  = true;
    return true;
}

static bool test_publish_exterior_staged(void *vctx, const void * /*scratch_buf*/, size_t /*scratch_bytes*/,
                                         const void * /*fg_exec*/)
{
    TestRegionCtx *ctx = static_cast<TestRegionCtx *>(vctx);
    if(!ctx->exterior_target) {return false;}
    ctx->exterior_undo_val = *ctx->exterior_target;
    ctx->exterior_applied  = false;
    return true;
}

static bool test_apply_exterior_staged(void *vctx, const void * /*scratch_buf*/, size_t /*scratch_bytes*/,
                                       const void * /*fg_exec*/)
{
    TestRegionCtx *ctx = static_cast<TestRegionCtx *>(vctx);
    if(!ctx->exterior_target) {return false;}
    if(ctx->inject_ext_commit_fail) {
        /* Simulate partial effect before returning failure! */
        *ctx->exterior_target += 0.5 * ctx->exterior_delta;
        ctx->exterior_applied = true;
        return false;
    }
    *ctx->exterior_target += ctx->exterior_delta;
    ctx->exterior_applied  = true;
    return true;
}

static bool test_rollback_exterior_undo(void *vctx, const void * /*fg_exec*/)
{
    TestRegionCtx *ctx = static_cast<TestRegionCtx *>(vctx);
    if(ctx->exterior_applied && ctx->exterior_target) {
        *ctx->exterior_target = ctx->exterior_undo_val;
        ctx->exterior_applied = false;
    }
    return true;
}

static bool test_drain_deferred_writes(void *vctx)
{
    TestRegionCtx *ctx = static_cast<TestRegionCtx *>(vctx);
    /* Strict head-blocking FIFO: stop at the first queued entry whose key is still fenced by
     * any open window. Validate the contiguous unfenced prefix before mutating any particle. */
    size_t n_ready = 0;
    while(n_ready < ctx->deferred_queue.size()) {
        if(ml_deploy_is_key_fenced(ctx->deferred_queue[n_ready].key)) {break;}
        n_ready++;
    }
    if(n_ready == 0u) {return true;}
    std::vector<int> idxs;
    idxs.reserve(n_ready);
    for(size_t i = 0; i < n_ready; i++) {
        const int idx = ctx->find_idx(ctx->deferred_queue[i].key);
        if(idx < 0) {return false;}
        idxs.push_back(idx);
    }
    for(size_t i = 0; i < n_ready; i++) {
        const DeferredWriteOp &op = ctx->deferred_queue[i];
        (*ctx->parts)[idxs[i]].val = (*ctx->parts)[idxs[i]].val * op.mul + op.add;
        ctx->deferred_replayed++;
    }
    ctx->deferred_queue.erase(ctx->deferred_queue.begin(),
                              ctx->deferred_queue.begin() + (ptrdiff_t)n_ready);
    return true;
}

static void test_on_retrain_requested(void *vctx, int /*region_id*/, uint64_t reason_mask)
{
    TestRegionCtx *ctx = static_cast<TestRegionCtx *>(vctx);
    ctx->retrain_calls++;
    ctx->last_retrain_mask = reason_mask;
}

static MlDeployAdapter make_test_adapter(TestRegionCtx *ctx, bool with_exterior_undo)
{
    MlDeployAdapter ad{};
    ad.user_ctx               = ctx;
    ad.capture_snapshot       = test_capture_snapshot;
    ad.propose_into_scratch   = test_propose_into_scratch;
    ad.apply_scratch          = test_apply_scratch;
    ad.restore_snapshot       = test_restore_snapshot;
    ad.drain_deferred_writes  = test_drain_deferred_writes;
    ad.on_retrain_requested   = test_on_retrain_requested;
    if(with_exterior_undo) {
        ad.publish_exterior_proposal  = test_publish_exterior_undo;
        ad.rollback_exterior_proposal = test_rollback_exterior_undo;
    }
    return ad;
}

static int register_test_op(const char *name, uint8_t topo_inv, int n_slots = 4)
{
    MlOperatorSpec sp{};
    snprintf(sp.name, sizeof(sp.name), "%s", name);
    sp.n_slots              = n_slots;
    sp.topology_invariant   = topo_inv;
    sp.arch.in_dim          = 2;
    sp.arch.raw_out_dim     = 1;
    sp.arch.val_target_dim  = 1;
    sp.arch.grad_target_dim = 0;
    sp.arch.head_kind       = ML_HEAD_VECTOR;
    sp.arch.n_layers        = 2;
    sp.arch.layers[0]       = {ML_LAYER_DENSE, 2, 8, ML_ACT_TANH,   0, 0, 0, 0};
    sp.arch.layers[1]       = {ML_LAYER_DENSE, 8, 1, ML_ACT_LINEAR, 0, 0, 0, 0};
    sp.loss                 = {ML_LOSS_HUBER_ABS, 1.0, 0.1, 1.0, 0.0};
    sp.opt                  = {ML_OPT_ADAM, 0.02, 0.0, 10.0};
    sp.gate                 = {0.5, 0.8, 1.0, 1.0, 0.05};
    return ml_engine_register_operator(sp, false);
}

static bool stage_candidate_collective(MPI_Comm comm, int op_id, int slot_id, uint64_t req_token,
                                       uint64_t parent_gen, uint64_t topo_ep, double target_scale,
                                       bool do_real_train)
{
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    MlOperatorSpec sp{};
    if(!ml_engine_get_operator_spec(op_id, sp)) {return false;}
    const uint32_t np = sp.arch.n_params;

    MlModelMeta meta{};
    meta.valid = 1;
    meta.phi_scale = 1.0;
    meta.ood_max_norm = 10.0;
    for(int d = 0; d < 2; d++) {meta.in_min[d] = -2.0; meta.in_max[d] = 2.0;}
    meta.topology_epoch = topo_ep;

    int stage_ok = 1;
    std::vector<double> params(np, 0.0);
    if(!ml_engine_set_slot_owner(op_id, slot_id, 0)) {stage_ok = 0;}
    if(stage_ok && rank == 0) {
        if(do_real_train) {
            constexpr int N = 128;
            std::vector<double> recs(N * sp.sample_stride, 0.0);
            std::vector<uint64_t> skeys(N);
            for(int i = 0; i < N; i++) {
                const double x0 = -1.0 + 2.0 * (double)i / (double)(N - 1);
                const double x1 = 0.5 * sin(3.0 * x0);
                const double y  = target_scale * (0.5 + 0.4 * x0 - 0.2 * x1);
                recs[i * sp.sample_stride + 0] = x0;
                recs[i * sp.sample_stride + 1] = x1;
                recs[i * sp.sample_stride + 2] = y;
                recs[i * sp.sample_stride + 3] = 1.0;
                skeys[i] = (uint64_t)(i + 1);
            }
            if(!ml_engine_stage_samples_host(op_id, slot_id, recs.data(), skeys.data(), nullptr, N, false)) {stage_ok = 0;}
            Kokkos::DefaultExecutionSpace fg;
            if(stage_ok && !ml_engine_freeze_samples(op_id, slot_id, &fg, topo_ep, 1234ULL + req_token)) {stage_ok = 0;}
            if(stage_ok && !ml_engine_train_generic_quantum_device(op_id, slot_id, 180, true, false, nullptr, true)) {stage_ok = 0;}
            MlGateResult gr{};
            if(stage_ok && (!ml_engine_eval_generic_holdout_device(op_id, slot_id, nullptr, gr) || !gr.passed)) {stage_ok = 0;}
            if(stage_ok && !ml_engine_release_frozen_samples(op_id, slot_id, nullptr)) {stage_ok = 0;}
            /* Stage the ACTUAL trained device weights from g_gen_d_work_params (no fabricated params!). */
            if(stage_ok && !ml_engine_stage_trained_candidate(op_id, slot_id, req_token, parent_gen,
                                                              topo_ep, meta, nullptr, 180u)) {
                stage_ok = 0;
            }
        } else {
            for(uint32_t i = 0; i < np; i++) {params[i] = 0.01 * target_scale * (double)((i % 5) + 1) * (double)req_token;}
            if(!ml_engine_stage_publish_candidate(op_id, slot_id, req_token, parent_gen, topo_ep,
                                                  meta, nullptr, params.data(), nullptr, nullptr, 0u, 10u)) {
                stage_ok = 0;
            }
        }
    }
    int stage_all = 0;
    MPI_Allreduce(&stage_ok, &stage_all, 1, MPI_INT, MPI_LAND, comm);
    return (stage_all != 0);
}

static bool train_and_publish_op(MPI_Comm comm, int op_id, int slot_id, uint64_t req_token,
                                 uint64_t parent_gen, uint64_t topo_ep, double target_scale,
                                 bool do_real_train)
{
    if(!stage_candidate_collective(comm, op_id, slot_id, req_token, parent_gen, topo_ep, target_scale, do_real_train)) {
        return false;
    }
    const int n_pub = ml_engine_collective_publish(comm, topo_ep);
    return (n_pub == 1);
}

static bool promote_region_to_ready(MPI_Comm comm, int rid, const std::vector<MlParticleKey> &keys,
                                    uint64_t topo_ep, int k_shadow,
                                    const void *fg_exec = nullptr, bool host_sync_only = true)
{
    if(!ml_deploy_sync_readiness(comm, rid, topo_ep)) {return false;}
    for(int s = 0; s < k_shadow; s++) {
        if(!ml_deploy_shadow_step_raw(comm, rid, keys.empty() ? nullptr : keys.data(),
                                      (int)keys.size(), 0.01, topo_ep, fg_exec, host_sync_only)) {
            return false;
        }
    }
    MlDeployRegionStatus st{};
    return ml_deploy_get_region_status(rid, st) && st.state == ML_DEPLOY_READY;
}

} /* anonymous namespace */

bool ml_deploy_self_test_all(MPI_Comm comm)
{
    int rank = 0, ntask = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &ntask);
    if(ntask < 2) {
        if(rank == 0) {printf("EPOCH2_DEPLOY_TEST FAIL requires >= 2 MPI ranks\n");}
        return false;
    }

    int all_ok = 1;
    auto check = [&](bool cond, const char *msg) {
        int loc = cond ? 1 : 0, glob = 0;
        MPI_Allreduce(&loc, &glob, 1, MPI_INT, MPI_LAND, comm);
        if(!glob) {
            if(rank == 0) {printf("EPOCH2_DEPLOY_TEST FAIL: %s\n", msg);}
            all_ok = 0;
        }
    };

    const uint64_t topo1 = ml_engine_pack_topology_epoch(1, 0);
    const uint64_t topo2 = ml_engine_pack_topology_epoch(2, 0);

    /* ========================================================================
     * SCENARIO 1: Pre-commit single-rank veto, zero-member rank, capture failure,
     *             duration/region divergence, wrong-region poll recovery, & finish conflict
     * ======================================================================== */
    {
        ml_deploy_reset();
        ml_engine_release_generic_pools();
        ml_engine_reset_registry();
        ml_engine_dag_reset();
        const int op0 = register_test_op("e2_sc1_op0", 0, 4); /* topology-dependent */
        const int op1 = register_test_op("e2_sc1_op1", 1, 4); /* topology-invariant */
        check(op0 >= 0 && op1 >= 0 && ml_engine_alloc_generic_pools(), "sc1 init");
        check(train_and_publish_op(comm, op0, 0, 1ULL, 0ULL, topo1, 1.0, false), "sc1 pub op0");
        check(train_and_publish_op(comm, op1, 0, 2ULL, 0ULL, topo1, 1.0, false), "sc1 pub op1");

        std::vector<TestParticle> parts0, parts1;
        std::vector<MlParticleKey> keys0, keys1;
        for(int i = 0; i < 4; i++) {
            MlParticleKey k{(uint64_t)(100 * (rank + 1) + i), 0ULL, 0ULL};
            parts0.push_back({k, 10.0 + (double)i + 0.1 * rank});
            keys0.push_back(k);
            MlParticleKey k1{(uint64_t)(500 * (rank + 1) + i), 0ULL, 0ULL};
            parts1.push_back({k1, 20.0 + (double)i});
            keys1.push_back(k1);
        }
        TestRegionCtx ctx0{}, ctx1{};
        ctx0.parts = &parts0;
        ctx1.parts = &parts1;

        MlDeployGatePolicy pol{};
        pol.k_shadow_passes       = 1;
        pol.max_consec_rejections = 10;
        pol.cooldown_min_steps    = 2;
        pol.cooldown_max_steps    = 4;
        const int r0 = ml_deploy_register_region("sc1_reg0", op0, 0, pol, make_test_adapter(&ctx0, false));
        const int r1 = ml_deploy_register_region("sc1_reg1", op1, 0, pol, make_test_adapter(&ctx1, false));
        check(r0 == 0 && r1 == 1 && ml_deploy_finalize_registry(comm), "sc1 finalize");

        /* (1-pre) NOT_READY admission refusal MUST NOT rewrite TRAINING or SHADOW_VERIFY to READY (P1-1)! */
        {
            uint64_t gv_nr = 0;
            (void)ml_deploy_begin_window_raw(r0, 91ULL, keys0.data(), (int)keys0.size(), 0.01, 0, topo1, nullptr, true);
            const MlDeployVoteOutcome vn1 = ml_deploy_global_vote(comm, r0, &gv_nr);
            MlDeployRegionStatus st_nr{};
            ml_deploy_get_region_status(r0, st_nr);
            check(vn1 == ML_DEPLOY_VOTE_REJECTED && (gv_nr & ML_DEPLOY_VETO_NOT_READY) != 0ULL &&
                  st_nr.state == ML_DEPLOY_TRAINING && st_nr.consec_rejections == 0,
                  "sc1 NOT_READY preserves TRAINING state");
            check(ml_deploy_sync_readiness(comm, r0, topo1), "sc1 sync to SHADOW_VERIFY");
            (void)ml_deploy_begin_window_raw(r0, 92ULL, keys0.data(), (int)keys0.size(), 0.01, 0, topo1, nullptr, true);
            const MlDeployVoteOutcome vn2 = ml_deploy_global_vote(comm, r0, &gv_nr);
            ml_deploy_get_region_status(r0, st_nr);
            check(vn2 == ML_DEPLOY_VOTE_REJECTED && (gv_nr & ML_DEPLOY_VETO_NOT_READY) != 0ULL &&
                  st_nr.state == ML_DEPLOY_SHADOW_VERIFY && st_nr.shadow_passes == 0 && st_nr.consec_rejections == 0,
                  "sc1 NOT_READY preserves SHADOW_VERIFY state");
        }
        check(promote_region_to_ready(comm, r0, keys0, topo1, 1), "sc1 r0 ready");
        check(promote_region_to_ready(comm, r1, keys1, topo1, 1), "sc1 r1 ready");

        /* (1a) Single-rank OOD veto -> unanimous reject, byte-exact unchanged state, lease released */
        const std::vector<TestParticle> snap_orig0 = parts0;
        ctx0.inject_ood_veto = (rank == 1);
        (void)ml_deploy_begin_window_raw(r0, 101ULL, keys0.data(), (int)keys0.size(), 0.01, 0, topo1, nullptr, true);
        (void)ml_deploy_propose(r0);
        uint64_t gveto = 0;
        const MlDeployVoteOutcome v1a = ml_deploy_global_vote(comm, r0, &gveto);
        ctx0.inject_ood_veto = false;
        bool unchanged_1a = (parts0.size() == snap_orig0.size());
        for(size_t i = 0; i < parts0.size() && unchanged_1a; i++) {
            if(memcmp(&parts0[i].val, &snap_orig0[i].val, sizeof(double)) != 0) {unchanged_1a = false;}
        }
        check(v1a == ML_DEPLOY_VOTE_REJECTED && (gveto & ML_DEPLOY_VETO_OOD) != 0ULL && unchanged_1a, "sc1a ood veto");
        check(ml_engine_quiesce_slot_leases_raw(op0, 0, nullptr), "sc1a lease released");

        /* (1b) Zero-member rank (rank 1 has n_local == 0) -> clean accept & commit + member savings NOT clobbered to 0! */
        const std::vector<MlParticleKey> empty_keys;
        const std::vector<MlParticleKey> &k1b = (rank == 1) ? empty_keys : keys0;
        MlDeployRegionStatus st1b_pre{};
        ml_deploy_get_region_status(r0, st1b_pre);
        check(ml_deploy_begin_window_raw(r0, 102ULL, k1b.empty() ? nullptr : k1b.data(), (int)k1b.size(),
                                         0.01, 0, topo1, nullptr, true), "sc1b begin");
        /* Interleaved proposal on r1 while r0 is PROPOSING MUST be refused (P0-4)! */
        check(!ml_deploy_begin_window_raw(r1, 999ULL, keys1.data(), (int)keys1.size(), 0.01, 0, topo1, nullptr, true),
              "sc1b interleaved proposal refused");
        check(ml_deploy_propose(r0), "sc1b propose");
        const MlDeployVoteOutcome v1b = ml_deploy_global_vote(comm, r0, &gveto);
        MlDeployRegionStatus st1b_post{};
        ml_deploy_get_region_status(r0, st1b_post);
        const bool p1b_ok = (rank == 0) ? (fabs(parts0[0].val - (snap_orig0[0].val + 1.25)) < 1e-12)
                                        : (fabs(parts0[0].val - snap_orig0[0].val) < 1e-12);
        check(v1b == ML_DEPLOY_VOTE_ACCEPTED && p1b_ok &&
              fabs((st1b_post.econ.total_saved_ms - st1b_pre.econ.total_saved_ms) - 2.50) < 1e-12,
              "sc1b zero-member commit preserves non-empty savings");

        /* Missing-propose veto (P0-6): begin -> global_vote WITHOUT ml_deploy_propose MUST reject! */
        check(ml_deploy_begin_window_raw(r0, 1025ULL, keys0.data(), (int)keys0.size(), 0.01, 0, topo1, nullptr, true), "sc1b noprop begin");
        const MlDeployVoteOutcome v_noprop = ml_deploy_global_vote(comm, r0, &gveto);
        check(v_noprop == ML_DEPLOY_VOTE_REJECTED && (gveto & ML_DEPLOY_VETO_PROPOSAL_FAILED) != 0ULL, "sc1b missing-propose rejected");

        /* Divergent rank-local topology stamp on topology_invariant op1 (P1-2) -> clean readiness & commit! */
        const uint64_t ep_local_inv = (rank == 1) ? topo2 : topo1;
        check(ml_deploy_sync_readiness(comm, r1, ep_local_inv), "sc1b topo-inv local stamp readiness");
        check(ml_deploy_begin_window_raw(r1, 1026ULL, keys1.data(), (int)keys1.size(), 0.01, 0, ep_local_inv, nullptr, true), "sc1b topo-inv begin");
        check(ml_deploy_propose(r1), "sc1b topo-inv propose");
        check(ml_deploy_global_vote(comm, r1, &gveto) == ML_DEPLOY_VOTE_ACCEPTED, "sc1b topo-inv commit");

        /* Stale topology epoch on empty rank 1 -> unanimous reject */
        const uint64_t ep_1b_stale = (rank == 1) ? topo2 : topo1;
        (void)ml_deploy_begin_window_raw(r0, 103ULL, k1b.empty() ? nullptr : k1b.data(), (int)k1b.size(),
                                         0.01, 0, ep_1b_stale, nullptr, true);
        (void)ml_deploy_propose(r0);
        const MlDeployVoteOutcome v1b_stale = ml_deploy_global_vote(comm, r0, &gveto);
        check(v1b_stale == ML_DEPLOY_VOTE_REJECTED &&
              ((gveto & (ML_DEPLOY_VETO_TOPOLOGY_EPOCH | ML_DEPLOY_VETO_PROTOCOL_MISMATCH)) != 0ULL),
              "sc1b stale topo empty rank");

        /* (1c) Capture failure on rank 1 -> unanimous reject, untouched state */
        const std::vector<TestParticle> snap_1c = parts0;
        ctx0.inject_capture_fail = (rank == 1);
        (void)ml_deploy_begin_window_raw(r0, 104ULL, keys0.data(), (int)keys0.size(), 0.01, 0, topo1, nullptr, true);
        (void)ml_deploy_propose(r0);
        const MlDeployVoteOutcome v1c = ml_deploy_global_vote(comm, r0, &gveto);
        ctx0.inject_capture_fail = false;
        check(v1c == ML_DEPLOY_VOTE_REJECTED && (gveto & ML_DEPLOY_VETO_CAPTURE_FAILED) != 0ULL &&
              fabs(parts0[0].val - snap_1c[0].val) == 0.0, "sc1c capture fail");

        /* (1d) Duration mismatch -> normal replicated reject; wrong-region vote -> PROTOCOL_ERROR without mutating counters */
        const double dt_1d = (rank == 1) ? 0.02 : 0.01;
        (void)ml_deploy_begin_window_raw(r0, 105ULL, keys0.data(), (int)keys0.size(), dt_1d, 0, topo1, nullptr, true);
        (void)ml_deploy_propose(r0);
        const MlDeployVoteOutcome v1d_dt = ml_deploy_global_vote(comm, r0, &gveto);
        check(v1d_dt == ML_DEPLOY_VOTE_REJECTED && (gveto & ML_DEPLOY_VETO_PROTOCOL_MISMATCH) != 0ULL, "sc1d dt mismatch");

        MlDeployRegionStatus st0_pre{}, st1_pre{};
        ml_deploy_get_region_status(r0, st0_pre);
        ml_deploy_get_region_status(r1, st1_pre);
        const int wrong_rid = (rank == 0) ? r0 : r1;
        const std::vector<MlParticleKey> &wk = (rank == 0) ? keys0 : keys1;
        (void)ml_deploy_begin_window_raw(wrong_rid, 106ULL, wk.data(), (int)wk.size(), 0.01, 0, topo1, nullptr, true);
        (void)ml_deploy_propose(wrong_rid);
        const MlDeployVoteOutcome v1d_reg = ml_deploy_global_vote(comm, wrong_rid, &gveto);
        MlDeployRegionStatus st0_post{}, st1_post{};
        ml_deploy_get_region_status(r0, st0_post);
        ml_deploy_get_region_status(r1, st1_post);
        check(v1d_reg == ML_DEPLOY_VOTE_PROTOCOL_ERROR &&
              st0_post.consec_rejections == st0_pre.consec_rejections &&
              st1_post.consec_rejections == st1_pre.consec_rejections &&
              st0_post.state == ML_DEPLOY_READY && st1_post.state == ML_DEPLOY_READY &&
              st0_post.econ.proposals == st0_pre.econ.proposals &&
              st1_post.econ.proposals == st1_pre.econ.proposals,
              "sc1d wrong-region vote protocol error preserves replicated state");
        check(ml_engine_quiesce_slot_leases_raw(op0, 0, nullptr) &&
              ml_engine_quiesce_slot_leases_raw(op1, 0, nullptr), "sc1d wrong-region leases released");

        /* Also verify both ranks begin r0 while READY, rank 1 votes wrong region r1 -> no stranded r0 proposal & sync_readiness succeeds (P0-5)! */
        check(ml_deploy_begin_window_raw(r0, 1065ULL, keys0.data(), (int)keys0.size(), 0.01, 0, topo1, nullptr, true), "sc1d2 begin r0");
        check(ml_deploy_propose(r0), "sc1d2 prop r0");
        const int vote_rid_asym = (rank == 0) ? r0 : r1;
        check(ml_deploy_global_vote(comm, vote_rid_asym, &gveto) == ML_DEPLOY_VOTE_PROTOCOL_ERROR, "sc1d2 asym vote err");
        check(ml_deploy_sync_readiness(comm, r0, topo1), "sc1d2 no stranded r0 proposal after asym vote");

        /* Open multi-step window on r0, trigger wrong-region terminal poll -> POLL_PROTOCOL_ERROR -> canonical recovery rollback */
        check(ml_deploy_begin_window_raw(r0, 107ULL, keys0.data(), (int)keys0.size(), 0.01, 1, topo1, nullptr, true), "sc1d open begin");
        check(ml_deploy_propose(r0), "sc1d open propose");
        check(ml_deploy_global_vote(comm, r0, &gveto) == ML_DEPLOY_VOTE_ACCEPTED, "sc1d open accept");
        uint64_t gint = 0;
        const int wrong_poll_rid = (rank == 0) ? r0 : r1;
        const MlDeployPollOutcome p1d_err = ml_deploy_poll_interrupt_or_commit(comm, wrong_poll_rid, 107ULL, 0ULL, true, &gint);
        MlDeployTxnDesc rec_desc{};
        check(p1d_err == ML_DEPLOY_POLL_PROTOCOL_ERROR && ml_deploy_get_open_txn_desc(r0, rec_desc) && rec_desc.txn_id == 107ULL,
              "sc1d wrong-region poll protocol error");
        const MlDeployPollOutcome p1d_rec = ml_deploy_poll_interrupt_or_commit(comm, rec_desc.region_id, rec_desc.txn_id,
                                                                               ML_DEPLOY_INT_USER, false, &gint);
        check(p1d_rec == ML_DEPLOY_POLL_ROLLED_BACK && ml_deploy_active_open_windows() == 0, "sc1d canonical recovery rollback");

        /* (1e) Conflicting finish_window (true vs false) -> ML_DEPLOY_INT_PROTOCOL_DIVERGENCE unanimous rollback */
        check(ml_deploy_begin_window_raw(r1, 108ULL, keys1.data(), (int)keys1.size(), 0.01, 1, topo1, nullptr, true), "sc1e begin");
        check(ml_deploy_propose(r1), "sc1e propose");
        check(ml_deploy_global_vote(comm, r1, &gveto) == ML_DEPLOY_VOTE_ACCEPTED, "sc1e accept");
        const MlDeployPollOutcome p1e = ml_deploy_poll_interrupt_or_commit(comm, r1, 108ULL, 0ULL, (rank == 0), &gint);
        check(p1e == ML_DEPLOY_POLL_ROLLED_BACK && (gint & ML_DEPLOY_INT_PROTOCOL_DIVERGENCE) != 0ULL &&
              ml_deploy_active_open_windows() == 0, "sc1e finish conflict rollback");

        /* (1e1) Same-model retry backoff doubling & cap: r1 rolled back once (cooldown=2) ->
         *       expire cooldown -> re-pass shadow verify on SAME gen=1 -> roll back 2nd time (doubles to 4) ->
         *       expire cooldown -> re-pass shadow verify -> roll back 3rd time (capped at cooldown_max_steps=4)! */
        {
            MlDeployRegionStatus st_bo{};
            ml_deploy_get_region_status(r1, st_bo);
            check(st_bo.state == ML_DEPLOY_FALLBACK_AND_RETRAIN && st_bo.cooldown_steps == 2 && st_bo.cooldown_remaining == 2,
                  "sc1e1 1st rollback cooldown=2");
            check(ml_deploy_sync_readiness(comm, r1, topo1), "sc1e1 tick1");
            check(ml_deploy_sync_readiness(comm, r1, topo1), "sc1e1 tick2 -> SHADOW_VERIFY");
            check(ml_deploy_shadow_step_raw(comm, r1, keys1.data(), (int)keys1.size(), 0.01, topo1, nullptr, true),
                  "sc1e1 same-model shadow reverify");
            ml_deploy_get_region_status(r1, st_bo);
            check(st_bo.state == ML_DEPLOY_READY && st_bo.cooldown_steps == 2, "sc1e1 READY retains backoff=2");
            /* 2nd rollback on SAME gen=1 -> doubles 2 -> 4 */
            check(ml_deploy_begin_window_raw(r1, 1081ULL, keys1.data(), (int)keys1.size(), 0.01, 1, topo1, nullptr, true), "sc1e1 rb2 begin");
            check(ml_deploy_propose(r1), "sc1e1 rb2 prop");
            check(ml_deploy_global_vote(comm, r1, &gveto) == ML_DEPLOY_VOTE_ACCEPTED, "sc1e1 rb2 acc");
            check(ml_deploy_poll_interrupt_or_commit(comm, r1, 1081ULL, ML_DEPLOY_INT_USER, false, &gint) == ML_DEPLOY_POLL_ROLLED_BACK,
                  "sc1e1 rb2 rolled back");
            ml_deploy_get_region_status(r1, st_bo);
            check(st_bo.state == ML_DEPLOY_FALLBACK_AND_RETRAIN && st_bo.cooldown_steps == 4 && st_bo.cooldown_remaining == 4,
                  "sc1e1 2nd same-model rollback doubled cooldown 2->4");
            /* Expire 4 ticks -> re-pass shadow verify -> 3rd rollback stays capped at cooldown_max_steps=4 */
            for(int t = 0; t < 4; t++) {check(ml_deploy_sync_readiness(comm, r1, topo1), "sc1e1 tick4");}
            check(ml_deploy_shadow_step_raw(comm, r1, keys1.data(), (int)keys1.size(), 0.01, topo1, nullptr, true),
                  "sc1e1 same-model shadow reverify 2");
            check(ml_deploy_begin_window_raw(r1, 1082ULL, keys1.data(), (int)keys1.size(), 0.01, 1, topo1, nullptr, true), "sc1e1 rb3 begin");
            check(ml_deploy_propose(r1), "sc1e1 rb3 prop");
            check(ml_deploy_global_vote(comm, r1, &gveto) == ML_DEPLOY_VOTE_ACCEPTED, "sc1e1 rb3 acc");
            check(ml_deploy_poll_interrupt_or_commit(comm, r1, 1082ULL, ML_DEPLOY_INT_USER, false, &gint) == ML_DEPLOY_POLL_ROLLED_BACK,
                  "sc1e1 rb3 rolled back");
            ml_deploy_get_region_status(r1, st_bo);
            check(st_bo.state == ML_DEPLOY_FALLBACK_AND_RETRAIN && st_bo.cooldown_steps == 4 && st_bo.cooldown_remaining == 4,
                  "sc1e1 3rd same-model rollback capped at cooldown_max_steps=4");
        }

        /* (1e2) Single-rank topology stamp advance on FALLBACK region with active cooldown:
         *       MUST unanimously invalidate BOTH ranks to TRAINING AND clear superseded cooldown
         *       so a freshly published & shadow-verified model at topo2 commits immediately! */
        {
            MlDeployRegionStatus st_pre_inv{};
            ml_deploy_get_region_status(r0, st_pre_inv);
            check(st_pre_inv.state == ML_DEPLOY_FALLBACK_AND_RETRAIN && st_pre_inv.cooldown_remaining > 0,
                  "sc1e2 r0 in fallback with active cooldown before topo change");
            const uint64_t asym_topo = (rank == 1) ? topo2 : topo1;
            check(ml_deploy_on_topology_change(comm, asym_topo), "sc1e2 asym 1-rank topo invalidation ok");
            MlDeployRegionStatus st_post_inv{};
            ml_deploy_get_region_status(r0, st_post_inv);
            check(st_post_inv.state == ML_DEPLOY_TRAINING &&
                  st_post_inv.cooldown_remaining == 0 && st_post_inv.cooldown_steps == 0 &&
                  st_post_inv.consec_rejections == 0,
                  "sc1e2 both ranks unanimously TRAINING with stale cooldown cleared");
            check(train_and_publish_op(comm, op0, 0, 3ULL, 1ULL, topo2, 1.1, false), "sc1e2 pub op0 gen2 at topo2");
            check(promote_region_to_ready(comm, r0, keys0, topo2, 1), "sc1e2 promote r0 ready at topo2");
            check(ml_deploy_begin_window_raw(r0, 1085ULL, keys0.data(), (int)keys0.size(), 0.01, 0, topo2, nullptr, true),
                  "sc1e2 new model not blocked by old cooldown");
            check(ml_deploy_propose(r0), "sc1e2 prop");
            check(ml_deploy_global_vote(comm, r0, &gveto) == ML_DEPLOY_VOTE_ACCEPTED, "sc1e2 commit at topo2");
        }

        /* (1f) Rollback restore failure -> ML_DEPLOY_POLL_FATAL_RECOVERY + latched fatal fault (P0-2) */
        check(ml_deploy_begin_window_raw(r0, 109ULL, keys0.data(), (int)keys0.size(), 0.01, 1, topo2, nullptr, true), "sc1f open");
        check(ml_deploy_propose(r0), "sc1f prop");
        check(ml_deploy_global_vote(comm, r0, &gveto) == ML_DEPLOY_VOTE_ACCEPTED, "sc1f acc");
        ctx0.inject_restore_fail = (rank == 1);
        const MlDeployPollOutcome p1f = ml_deploy_poll_interrupt_or_commit(comm, r0, 109ULL, ML_DEPLOY_INT_USER, false, &gint);
        ctx0.inject_restore_fail = false;
        check(p1f == ML_DEPLOY_POLL_FATAL_RECOVERY && ml_deploy_has_fatal_fault(), "sc1f restore failure latches fatal fault");

        /* (1g) 0/1 asymmetric registry count MUST fail closed without deadlocking recovery hooks (P0-3)! */
        ml_deploy_reset();
        if(rank == 1) {
            (void)ml_deploy_register_region("sc1_asym_only_r1", op0, 0, pol, make_test_adapter(&ctx0, false));
        }
        check(!ml_deploy_finalize_registry(comm), "sc1g 0/1 finalize rejected");
        check(!ml_deploy_before_restart_write(comm) && ml_deploy_has_fatal_fault(), "sc1g 0/1 restart hook no deadlock");
        ml_deploy_reset();
        if(rank == 1) {
            (void)ml_deploy_register_region("sc1_asym_only_r1", op0, 0, pol, make_test_adapter(&ctx0, false));
        }
        check(!ml_deploy_on_topology_change(comm, topo2) && ml_deploy_has_fatal_fault(), "sc1g 0/1 topology hook no deadlock");
        if(rank == 0) {printf("EPOCH2_SCENARIO1 ok=%d\n", all_ok);}
    }

    /* ========================================================================
     * SCENARIO 2: Mid-window deferred native write-fence (soft_cap + 2 batch),
     *             applied exterior kick undo, bidirectional exterior exclusion,
     *             & two-stream zero-refcount GPU event pinning
     * ======================================================================== */
    {
        ml_deploy_reset();
        ml_engine_release_generic_pools();
        ml_engine_reset_registry();
        ml_engine_dag_reset();
        const int op0 = register_test_op("e2_sc2_op0", 1, 4);
        const int op1 = register_test_op("e2_sc2_op1", 1, 4);
        check(op0 >= 0 && op1 >= 0 && ml_engine_alloc_generic_pools(), "sc2 init");
        check(train_and_publish_op(comm, op0, 0, 1ULL, 0ULL, topo1, 1.0, false), "sc2 pub op0");
        check(train_and_publish_op(comm, op1, 0, 2ULL, 0ULL, topo1, 1.0, false), "sc2 pub op1");

        std::vector<TestParticle> parts_ext, parts_mem;
        std::vector<MlParticleKey> keys_ext, keys_mem, keys_overlap;
        for(int i = 0; i < 4; i++) {
            MlParticleKey ke{(uint64_t)(1000 * (rank + 1) + i), 0ULL, 0ULL};
            parts_ext.push_back({ke, 5.0 + (double)i});
            keys_ext.push_back(ke);
            MlParticleKey km{(uint64_t)(2000 * (rank + 1) + i), 0ULL, 0ULL};
            parts_mem.push_back({km, 15.0 + (double)i});
            keys_mem.push_back(km);
        }
        keys_overlap = keys_mem;
        double non_member_ext_val = 42.0;

        TestRegionCtx ctx_ext{}, ctx_mem{}, ctx_ov{};
        ctx_ext.parts           = &parts_ext;
        ctx_ext.exterior_target = &non_member_ext_val;
        ctx_ext.exterior_delta  = 3.5;
        ctx_mem.parts           = &parts_mem;
        ctx_ov.parts            = &parts_mem;

        MlDeployGatePolicy pol_ext{};
        pol_ext.k_shadow_passes       = 1;
        pol_ext.exterior_mode         = ML_EXTERIOR_UNDO;
        pol_ext.max_deferred_ops      = 4u; /* soft_cap = 4 -> batch of soft_cap + 2 = 6 writes! */
        MlDeployGatePolicy pol_mem{};
        pol_mem.k_shadow_passes       = 1;
        pol_mem.exterior_mode         = ML_EXTERIOR_NONE;

        const int r_ext = ml_deploy_register_region("sc2_ext", op0, 0, pol_ext, make_test_adapter(&ctx_ext, true));
        const int r_mem = ml_deploy_register_region("sc2_mem", op1, 0, pol_mem, make_test_adapter(&ctx_mem, false));
        const int r_ov  = ml_deploy_register_region("sc2_ov",  op1, 1, pol_mem, make_test_adapter(&ctx_ov,  false));
        check(train_and_publish_op(comm, op1, 1, 3ULL, 0ULL, topo1, 1.0, false), "sc2 pub op1 slot1");
        check(r_ext >= 0 && r_mem >= 0 && r_ov >= 0 && ml_deploy_finalize_registry(comm), "sc2 finalize");
        check(promote_region_to_ready(comm, r_ext, keys_ext, topo1, 1), "sc2 ext ready");
        check(promote_region_to_ready(comm, r_mem, keys_mem, topo1, 1), "sc2 mem ready");
        check(promote_region_to_ready(comm, r_ov,  keys_overlap, topo1, 1), "sc2 ov ready");

        /* (2a) Open multi-step exterior-undo window -> applies +3.5 exterior kick to non-member */
        uint64_t gveto = 0, gint = 0;
        check(ml_deploy_begin_window_raw(r_ext, 201ULL, keys_ext.data(), (int)keys_ext.size(), 0.01, 1, topo1, nullptr, true), "sc2a ext begin");
        check(ml_deploy_propose(r_ext), "sc2a ext propose");
        check(ml_deploy_global_vote(comm, r_ext, &gveto) == ML_DEPLOY_VOTE_ACCEPTED, "sc2a ext open");
        check(fabs(non_member_ext_val - 45.5) < 1e-12, "sc2a exterior kick applied");

        /* (2b) Non-member probe returns false; member-only window vetoed while exterior window open! */
        const MlParticleKey non_mem_key{999999ULL, 0ULL, 0ULL};
        int hit_rid = -1;
        check(!ml_deploy_write_fence_hit_and_signal(non_mem_key, ML_DEPLOY_INT_SINK_KICK, &hit_rid), "sc2b non-member miss");
        (void)ml_deploy_begin_window_raw(r_mem, 202ULL, keys_mem.data(), (int)keys_mem.size(), 0.01, 1, topo1, nullptr, true);
        (void)ml_deploy_propose(r_mem);
        const MlDeployVoteOutcome v2b_dir1 = ml_deploy_global_vote(comm, r_mem, &gveto);
        check(v2b_dir1 == ML_DEPLOY_VOTE_REJECTED && (gveto & ML_DEPLOY_VETO_EXTERIOR_SERIALIZED) != 0ULL,
              "sc2b member-only vetoed while exterior window open");

        /* (2c) Rank 1 hits write-fence with batch of soft_cap + 2 = 6 non-commuting writes -> rollback + exact-once ordered replay */
        const double orig_member0 = parts_ext[0].val;
        double expected_r1_val = orig_member0;
        if(rank == 1) {
            const int n_batch = (int)pol_ext.max_deferred_ops + 2; /* 6 */
            for(int b = 0; b < n_batch; b++) {
                const bool hit = ml_deploy_write_fence_hit_and_signal(keys_ext[0], ML_DEPLOY_INT_SINK_KICK, &hit_rid);
                check(hit && hit_rid == r_ext, "sc2c write fence hit");
                const DeferredWriteOp op{keys_ext[0], 1.1 + 0.05 * b, 0.25 * (double)(b + 1)};
                ctx_ext.deferred_queue.push_back(op);
                expected_r1_val = expected_r1_val * op.mul + op.add;
                if(ctx_ext.deferred_queue.size() >= pol_ext.max_deferred_ops) {
                    ml_deploy_signal_interrupt(hit_rid, ML_DEPLOY_INT_DEFERRED_FULL);
                }
            }
        } else {
            /* Match rank-1 check collective inside loop (keep collectives symmetric!) */
            for(int b = 0; b < (int)pol_ext.max_deferred_ops + 2; b++) {
                check(true, "sc2c write fence hit");
            }
        }
        const MlDeployPollOutcome p2c = ml_deploy_poll_interrupt_or_commit(comm, r_ext, 201ULL, 0ULL, false, &gint);
        check(p2c == ML_DEPLOY_POLL_ROLLED_BACK &&
              (gint & ML_DEPLOY_INT_SINK_KICK) != 0ULL &&
              (gint & ML_DEPLOY_INT_DEFERRED_FULL) != 0ULL &&
              ctx_ext.restore_calls == 1 &&
              fabs(non_member_ext_val - 42.0) < 1e-12,
              "sc2c rollback restores member + undoes exterior kick + auto-drains deferred writes");
        const bool replay_ok = (rank == 1)
            ? (ctx_ext.deferred_replayed == (int)pol_ext.max_deferred_ops + 2 &&
               ctx_ext.deferred_queue.empty() && fabs(parts_ext[0].val - expected_r1_val) < 1e-12)
            : (ctx_ext.deferred_replayed == 0 && fabs(parts_ext[0].val - orig_member0) < 1e-12);
        check(replay_ok, "sc2c soft_cap+2 exact-once ordered auto-replay on rollback");

        /* Bidirectional exterior exclusion direction 2 + overlapping member-only exclusion */
        /* Re-sync r_ext back to READY (fresh gen) or use r_mem open -> veto r_ext & r_ov! */
        check(train_and_publish_op(comm, op0, 0, 4ULL, 1ULL, topo1, 1.1, false), "sc2b2 pub op0 gen2");
        check(promote_region_to_ready(comm, r_ext, keys_ext, topo1, 1), "sc2b2 ext ready");
        check(ml_deploy_begin_window_raw(r_mem, 203ULL, keys_mem.data(), (int)keys_mem.size(), 0.01, 1, topo1, nullptr, true), "sc2b2 mem open");
        check(ml_deploy_propose(r_mem), "sc2b2 mem propose");
        check(ml_deploy_global_vote(comm, r_mem, &gveto) == ML_DEPLOY_VOTE_ACCEPTED, "sc2b2 mem accepted");

        (void)ml_deploy_begin_window_raw(r_ext, 204ULL, keys_ext.data(), (int)keys_ext.size(), 0.01, 1, topo1, nullptr, true);
        (void)ml_deploy_propose(r_ext);
        const MlDeployVoteOutcome v2b_dir2 = ml_deploy_global_vote(comm, r_ext, &gveto);
        check(v2b_dir2 == ML_DEPLOY_VOTE_REJECTED && (gveto & ML_DEPLOY_VETO_EXTERIOR_SERIALIZED) != 0ULL,
              "sc2b2 exterior vetoed while member-only window open");

        (void)ml_deploy_begin_window_raw(r_ov, 205ULL, keys_overlap.data(), (int)keys_overlap.size(), 0.01, 1, topo1, nullptr, true);
        (void)ml_deploy_propose(r_ov);
        const MlDeployVoteOutcome v2b_ov = ml_deploy_global_vote(comm, r_ov, &gveto);
        check(v2b_ov == ML_DEPLOY_VOTE_REJECTED && (gveto & ML_DEPLOY_VETO_OVERLAPPING_MEMBERS) != 0ULL,
              "sc2b2 overlapping member-only window vetoed");

        check(ml_deploy_poll_interrupt_or_commit(comm, r_mem, 203ULL, 0ULL, true, &gint) == ML_DEPLOY_POLL_COMMITTED,
              "sc2b2 mem commit");

        /* (2c2) Single-step (t_0) staged exterior commit failure on rank 1 while rank 0 already applied commit -> full compensation!
         * (2c3) Multi-step endpoint (finish_window=true at t_1) 1-rank commit failure -> FATAL_RECOVERY, zero t_0 restore, zero deferred replay! */
        {
            ml_deploy_reset();
            MlDeployGatePolicy pol_stg{};
            pol_stg.k_shadow_passes = 1;
            pol_stg.exterior_mode   = ML_EXTERIOR_STAGED;
            double stg_ext_val = 42.0;
            std::vector<TestParticle> parts_stg = parts_ext;
            TestRegionCtx ctx_stg{};
            ctx_stg.parts           = &parts_stg;
            ctx_stg.exterior_target = &stg_ext_val;
            ctx_stg.exterior_delta  = 3.5;
            MlDeployAdapter ad_stg = make_test_adapter(&ctx_stg, true);
            ad_stg.publish_exterior_proposal = test_publish_exterior_staged;
            ad_stg.apply_exterior_commit     = test_apply_exterior_staged;
            const int r_stg = ml_deploy_register_region("sc2_stg", op0, 0, pol_stg, ad_stg);
            check(r_stg == 0 && ml_deploy_finalize_registry(comm), "sc2c2 stg finalize");
            check(promote_region_to_ready(comm, r_stg, keys_ext, topo1, 1), "sc2c2 stg ready");
            const double orig_stg0 = parts_stg[0].val;
            /* Single-step (multi_step=0, still at t_0): rank 0 applies +3.5, rank 1 fails partially -> compensated cleanly to 42.0! */
            check(ml_deploy_begin_window_raw(r_stg, 206ULL, keys_ext.data(), (int)keys_ext.size(), 0.01, 0, topo1, nullptr, true), "sc2c2 open");
            check(ml_deploy_propose(r_stg), "sc2c2 prop");
            ctx_stg.inject_ext_commit_fail = (rank == 1);
            const MlDeployVoteOutcome v_stg = ml_deploy_global_vote(comm, r_stg, &gveto);
            ctx_stg.inject_ext_commit_fail = false;
            check(v_stg == ML_DEPLOY_VOTE_REJECTED &&
                  fabs(stg_ext_val - 42.0) < 1e-12 &&
                  fabs(parts_stg[0].val - orig_stg0) < 1e-12,
                  "sc2c2 single-step staged exterior commit partial failure compensated across all ranks");

            /* (2c3) Multi-step endpoint (finish_window=true at t_1): 1-rank apply_exterior_commit failure MUST
             * latch FATAL_RECOVERY immediately WITHOUT calling restore_snapshot(t_0) and WITHOUT replaying deferred writes! */
            ml_deploy_reset();
            ctx_stg.restore_calls = 0;
            ctx_stg.deferred_replayed = 0;
            ctx_stg.deferred_queue.clear();
            const int r_stg2 = ml_deploy_register_region("sc2_stg_end", op0, 0, pol_stg, ad_stg);
            check(r_stg2 == 0 && ml_deploy_finalize_registry(comm), "sc2c3 finalize");
            check(promote_region_to_ready(comm, r_stg2, keys_ext, topo1, 1), "sc2c3 ready");
            check(ml_deploy_begin_window_raw(r_stg2, 207ULL, keys_ext.data(), (int)keys_ext.size(), 0.01, 1, topo1, nullptr, true), "sc2c3 open");
            check(ml_deploy_propose(r_stg2), "sc2c3 prop");
            check(ml_deploy_global_vote(comm, r_stg2, &gveto) == ML_DEPLOY_VOTE_ACCEPTED, "sc2c3 acc");
            ctx_stg.deferred_queue.push_back({keys_ext[0], 1.0, 99.0});
            ctx_stg.inject_ext_commit_fail = (rank == 1);
            const MlDeployPollOutcome p_stg2 = ml_deploy_poll_interrupt_or_commit(comm, r_stg2, 207ULL, 0ULL, true, &gint);
            ctx_stg.inject_ext_commit_fail = false;
            check(p_stg2 == ML_DEPLOY_POLL_FATAL_RECOVERY &&
                  ml_deploy_has_fatal_fault() &&
                  ctx_stg.restore_calls == 0 &&
                  ctx_stg.deferred_replayed == 0 &&
                  ctx_stg.deferred_queue.size() == 1u,
                  "sc2c3 multi-step endpoint apply failure latches FATAL_RECOVERY with zero t0 restore and zero replay");
        }

        /* (2d) Two-stream zero-refcount GPU event pinning & anti-aliasing (all 4 sub-checks!) */
        {
            ml_deploy_reset();
            ml_engine_release_generic_pools();
            ml_engine_reset_registry();
            ml_engine_dag_reset();
            const int op_gpu = register_test_op("e2_sc2_gpu", 1, 2);
            check(op_gpu >= 0 && ml_engine_alloc_generic_pools(), "sc2d reg op_gpu");
            /* Publish gen=1 -> buf 0 */
            check(train_and_publish_op(comm, op_gpu, 0, 10ULL, 0ULL, topo1, 1.0, false), "sc2d pub gen1");
            MlModelIdentity id_g1{};
            check(ml_engine_get_published_identity(op_gpu, 0, id_g1) && id_g1.generation == 1ULL, "sc2d id g1");

            auto streams = Kokkos::Experimental::partition_space(Kokkos::DefaultExecutionSpace(), 1, 1);
            Kokkos::DefaultExecutionSpace streamA = streams[0];
            Kokkos::DefaultExecutionSpace streamB = streams[1];
#if defined(KOKKOS_ENABLE_CUDA)
            check(streamA.cuda_stream() != streamB.cuda_stream(), "sc2d distinct CUDA streams");
#elif defined(KOKKOS_ENABLE_HIP)
            check(streamA.hip_stream() != streamB.hip_stream(), "sc2d distinct HIP streams");
#endif

            /* Acquire streamA + streamB pinned leases on buf 0 (gen=1) */
            MlModelLease la{}, lb{}, lhost{};
            check(ml_engine_acquire_lease_pinned(op_gpu, 0, &streamA, id_g1, la, false), "sc2d acq la");
            check(ml_engine_acquire_lease_pinned(op_gpu, 0, &streamB, id_g1, lb, false), "sc2d acq lb");
            /* Reject non-empty destination, wrong identity, null exec on device lease, AND host_sync_only device eval! */
            MlModelIdentity bad_id = id_g1; bad_id.content_hash ^= 1ULL;
            MlModelLease lbad{};
            check(!ml_engine_acquire_lease_pinned(op_gpu, 0, &streamA, id_g1, la, false), "sc2d reject live dest");
            check(!ml_engine_acquire_lease_pinned(op_gpu, 0, &streamA, bad_id, lbad, false), "sc2d reject wrong id");
            check(!ml_engine_acquire_lease_pinned(op_gpu, 0, nullptr, id_g1, lbad, false), "sc2d reject null exec on device lease");
            check(ml_engine_acquire_lease_pinned(op_gpu, 0, nullptr, id_g1, lhost, true), "sc2d acq host_sync_only");
            {
                Kokkos::View<double *, Kokkos::DefaultExecutionSpace> d_in("e2_hso_in", 2), d_out("e2_hso_out", 1);
                Kokkos::View<uint8_t *, Kokkos::DefaultExecutionSpace> d_ood("e2_hso_ood", 1);
                check(!ml_engine_eval_batch_device_raw(lhost, d_in.data(), d_out.data(), d_ood.data(), 1, &streamA),
                      "sc2d reject device eval on host_sync_only lease");
                check(!ml_engine_eval_batch_device_raw(la, d_in.data(), d_out.data(), d_ood.data(), 1, &streamB),
                      "sc2d reject device eval on wrong stream");
            }
            check(ml_engine_release_lease(lhost, nullptr), "sc2d rel lhost");

            /* Publish gen=2 -> buf 1 (hold live host lease so buf 1 cannot be reclaimed), gen=3 -> buf 2 (active) */
            check(train_and_publish_op(comm, op_gpu, 0, 11ULL, 1ULL, topo1, 1.1, false), "sc2d pub gen2");
            MlModelIdentity id_g2{};
            check(ml_engine_get_published_identity(op_gpu, 0, id_g2) && id_g2.generation == 2ULL, "sc2d id g2");
            MlModelLease l_hold_b1{};
            check(ml_engine_acquire_lease_pinned(op_gpu, 0, nullptr, id_g2, l_hold_b1, true), "sc2d hold buf1");
            check(train_and_publish_op(comm, op_gpu, 0, 12ULL, 2ULL, topo1, 1.2, false), "sc2d pub gen3");

            /* Now buf 0 is the ONLY candidate for gen=4!
             * (i) Assert candidate staging SUCCEEDS separately, then live leases block collective_publish (returns 0)! */
            check(stage_candidate_collective(comm, op_gpu, 0, 13ULL, 3ULL, topo1, 1.3, false), "sc2d(i) stage ok");
            check(ml_engine_collective_publish(comm, topo1) == 0, "sc2d(i) live lease blocks reuse");

            /* (ii) Launch ~30 ms kernel on streamA, release streamA FIRST while pending, then release completed streamB
             *      so BOTH refcounts on buf 0 drop to 0 -> prove streamA pending & streamB complete -> reuse MUST FAIL! */
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            Kokkos::View<double *, Kokkos::DefaultExecutionSpace> d_spin("e2_spin", 1);
            auto launch_spin = [&](Kokkos::DefaultExecutionSpace &sp) {
                Kokkos::parallel_for("e2_sc2d_spin", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(sp, 0, 1),
                    KOKKOS_LAMBDA(const int) {
                        double x = 1.000001;
                        for(int it = 0; it < 2000000; it++) {x = sin(x) + 1.000001;}
                        d_spin(0) = x;
                    });
            };
            launch_spin(streamA);
            check(ml_engine_release_lease(la, &streamA), "sc2d(ii) rel la while pending");
            streamB.fence();
            check(ml_engine_release_lease(lb, &streamB), "sc2d(ii) rel lb completed");
#if defined(KOKKOS_ENABLE_CUDA)
            cudaEvent_t evA = nullptr, evB = nullptr;
            cudaEventCreateWithFlags(&evA, cudaEventDisableTiming);
            cudaEventCreateWithFlags(&evB, cudaEventDisableTiming);
            cudaEventRecord(evA, streamA.cuda_stream());
            cudaEventRecord(evB, streamB.cuda_stream());
            const bool a_pending = (cudaEventQuery(evA) == cudaErrorNotReady);
            const bool b_done    = (cudaEventQuery(evB) == cudaSuccess);
            check(a_pending && b_done, "sc2d(ii) streamA actively pending while streamB complete");
#endif
            /* Assert staging succeeded separately, then collective_publish blocked while streamA event is pending! */
            check(stage_candidate_collective(comm, op_gpu, 0, 14ULL, 3ULL, topo1, 1.4, false), "sc2d(ii) stage ok");
            check(ml_engine_collective_publish(comm, topo1) == 0, "sc2d(ii) zero-refcount pending streamA event blocks reuse");
#if defined(KOKKOS_ENABLE_CUDA)
            cudaEventDestroy(evA);
            cudaEventDestroy(evB);
#endif
            /* (iii) After streamA finishes, buf 0 is cleanly reclaimed and reused for gen=4! */
            streamA.fence();
            check(train_and_publish_op(comm, op_gpu, 0, 15ULL, 3ULL, topo1, 1.5, false), "sc2d(iii) reclaim after streamA done");
#else
            check(ml_engine_release_lease(la, &streamA), "sc2d(ii) cpu rel la");
            check(ml_engine_release_lease(lb, &streamB), "sc2d(ii) cpu rel lb");
            check(train_and_publish_op(comm, op_gpu, 0, 15ULL, 3ULL, topo1, 1.5, false), "sc2d(iii) cpu reclaim");
#endif
            /* (iv) Wrong-stream release fails closed (sticky_unreusable); quiesce on streamB MUST NOT clear streamA! */
            MlModelIdentity id_g4{};
            check(ml_engine_get_published_identity(op_gpu, 0, id_g4) && id_g4.generation == 4ULL, "sc2d(iv) id g4");
            MlModelLease l_wrong{};
            check(ml_engine_acquire_lease_pinned(op_gpu, 0, &streamA, id_g4, l_wrong, false), "sc2d(iv) acq streamA");
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            launch_spin(streamA); /* streamA actively running when wrong-stream release happens! */
#endif
            check(!ml_engine_release_lease(l_wrong, &streamB), "sc2d(iv) wrong-stream release fails closed");
            /* Move active buffer off buf 0 (gen5 -> buf 1 held by l_hold_g5, gen6 -> buf 2 active) */
            check(ml_engine_release_lease(l_hold_b1, nullptr), "sc2d(iv) rel buf1");
            check(train_and_publish_op(comm, op_gpu, 0, 16ULL, 4ULL, topo1, 1.6, false), "sc2d(iv) pub gen5");
            MlModelIdentity id_g5{};
            check(ml_engine_get_published_identity(op_gpu, 0, id_g5), "sc2d(iv) id g5");
            MlModelLease l_hold_g5{};
            check(ml_engine_acquire_lease_pinned(op_gpu, 0, nullptr, id_g5, l_hold_g5, true), "sc2d(iv) hold gen5");
            check(train_and_publish_op(comm, op_gpu, 0, 17ULL, 5ULL, topo1, 1.7, false), "sc2d(iv) pub gen6");
            /* Release l_hold_g5 so ALL refcounts == 0: quiesce(&streamB) MUST STILL return false strictly because
             * buf 0 is sticky_unreusable on streamA, AND buf 0 must remain unreclaimable afterward! */
            check(ml_engine_release_lease(l_hold_g5, nullptr), "sc2d(iv) rel g5 so all refcounts==0");
            check(!ml_engine_quiesce_slot_leases(op_gpu, 0, &streamB), "sc2d(iv) quiesce on streamB cannot clear streamA sticky");
            /* Occupy buf 1 (gen7, held) & buf 2 (gen8, active) so buf 0 is again the ONLY candidate for gen9! */
            check(train_and_publish_op(comm, op_gpu, 0, 18ULL, 6ULL, topo1, 1.8, false), "sc2d(iv) pub gen7 into buf1");
            MlModelIdentity id_g7{};
            check(ml_engine_get_published_identity(op_gpu, 0, id_g7), "sc2d(iv) id g7");
            MlModelLease l_hold_g7{};
            check(ml_engine_acquire_lease_pinned(op_gpu, 0, nullptr, id_g7, l_hold_g7, true), "sc2d(iv) hold gen7");
            check(train_and_publish_op(comm, op_gpu, 0, 19ULL, 7ULL, topo1, 1.9, false), "sc2d(iv) pub gen8 into buf2");
            check(stage_candidate_collective(comm, op_gpu, 0, 20ULL, 8ULL, topo1, 2.0, false), "sc2d(iv) stage gen9 ok");
            check(ml_engine_collective_publish(comm, topo1) == 0, "sc2d(iv) sticky_unreusable blocks reuse after wrong-stream quiesce");
            /* Now release buf 1 hold, quiesce on bound streamA (proving streamA completion!), and verify gen9 SUCCEEDS! */
            check(ml_engine_release_lease(l_hold_g7, nullptr), "sc2d(iv) rel g7");
            check(ml_engine_quiesce_slot_leases(op_gpu, 0, &streamA), "sc2d(iv) quiesce on streamA clears sticky");
            check(train_and_publish_op(comm, op_gpu, 0, 21ULL, 8ULL, topo1, 2.1, false),
                  "sc2d(iv) reclaim succeeds after bound-stream quiesce");
        }
        if(rank == 0) {printf("EPOCH2_SCENARIO2 ok=%d\n", all_ok);}
    }

    /* ========================================================================
     * SCENARIO 3: Synthetic OOD shock -> automatic fallback -> fresh Engine 1
     *             training (gen=2) -> shadow verify -> re-deploy
     * ======================================================================== */
    {
        ml_deploy_reset();
        ml_engine_release_generic_pools();
        ml_engine_reset_registry();
        ml_engine_dag_reset();
        const int op0 = register_test_op("e2_sc3_op0", 1, 2);
        check(op0 >= 0 && ml_engine_alloc_generic_pools(), "sc3 init");
        check(train_and_publish_op(comm, op0, 0, 21ULL, 0ULL, topo1, 1.0, true), "sc3 train+pub gen1");

        std::vector<TestParticle> parts;
        std::vector<MlParticleKey> keys;
        for(int i = 0; i < 6; i++) {
            MlParticleKey k{(uint64_t)(3000 * (rank + 1) + i), 0ULL, 0ULL};
            parts.push_back({k, 1.0 + (double)i});
            keys.push_back(k);
        }
        TestRegionCtx ctx{};
        ctx.parts = &parts;
        ctx.use_real_device_eval = true; /* Evaluate actual Engine 1 trained weights via ml_engine_eval_batch_device_raw! */
        Kokkos::DefaultExecutionSpace fg_sc3;
        MlDeployGatePolicy pol{};
        pol.k_shadow_passes       = 2;
        pol.max_consec_rejections = 2;
        const int rid = ml_deploy_register_region("sc3_reg", op0, 0, pol, make_test_adapter(&ctx, false));
        check(rid == 0 && ml_deploy_finalize_registry(comm), "sc3 finalize");
        check(promote_region_to_ready(comm, rid, keys, topo1, 2, &fg_sc3, false), "sc3 gen1 ready after K_shadow=2");

        /* Commit 2 live windows evaluating actual Engine 1 trained gen=1 weights (target_scale=1.0) */
        uint64_t gveto = 0;
        for(int w = 0; w < 2; w++) {
            check(ml_deploy_begin_window_raw(rid, 300ULL + (uint64_t)w, keys.data(), (int)keys.size(), 0.01, 0, topo1, &fg_sc3, false), "sc3 commit begin");
            check(ml_deploy_propose(rid), "sc3 commit propose");
            check(ml_deploy_global_vote(comm, rid, &gveto) == ML_DEPLOY_VOTE_ACCEPTED, "sc3 commit accept");
        }
        const double x0_chk = -0.6, x1_chk = 0.5 * sin(3.0 * x0_chk);
        const double y_true_g1 = 1.0 * (0.5 + 0.4 * x0_chk - 0.2 * x1_chk);
        const double y_pred_g1 = parts[0].val;
        MlDeployRegionStatus st{};
        ml_deploy_get_region_status(rid, st);
        check(st.econ.committed == 2ULL && st.verified_id.generation == 1ULL &&
              fabs(y_pred_g1 - y_true_g1) < 0.12, "sc3 2 commits on trained gen1 weights");

        /* Synthetic OOD shock (2 consecutive rejections -> automatic FALLBACK_AND_RETRAIN + on_retrain_requested) */
        ctx.inject_ood_veto = true;
        for(int s = 0; s < 2; s++) {
            (void)ml_deploy_begin_window_raw(rid, 310ULL + (uint64_t)s, keys.data(), (int)keys.size(), 0.01, 0, topo1, &fg_sc3, false);
            (void)ml_deploy_propose(rid);
            check(ml_deploy_global_vote(comm, rid, &gveto) == ML_DEPLOY_VOTE_REJECTED, "sc3 ood shock reject");
        }
        ctx.inject_ood_veto = false;
        ml_deploy_get_region_status(rid, st);
        check(st.state == ML_DEPLOY_FALLBACK_AND_RETRAIN && ctx.retrain_calls == 1, "sc3 entered fallback+retrain");

        /* Engine 1 trains & publishes ACTUAL gen=2 weights on target_scale=2.0 -> shadow verify -> re-deploy */
        check(train_and_publish_op(comm, op0, 0, 22ULL, 1ULL, topo1, 2.0, true), "sc3 train+pub gen2");
        check(promote_region_to_ready(comm, rid, keys, topo1, 2, &fg_sc3, false), "sc3 gen2 ready after K_shadow=2");
        check(ml_deploy_begin_window_raw(rid, 320ULL, keys.data(), (int)keys.size(), 0.01, 0, topo1, &fg_sc3, false), "sc3 gen2 begin");
        check(ml_deploy_propose(rid), "sc3 gen2 propose");
        check(ml_deploy_global_vote(comm, rid, &gveto) == ML_DEPLOY_VOTE_ACCEPTED, "sc3 gen2 commit");
        const double y_true_g2 = 2.0 * (0.5 + 0.4 * x0_chk - 0.2 * x1_chk);
        const double y_pred_g2 = parts[0].val;
        ml_deploy_get_region_status(rid, st);
        check(st.econ.committed == 3ULL && st.verified_id.generation == 2ULL &&
              fabs(y_pred_g2 - y_true_g2) < 0.20 && fabs(y_pred_g2 - y_pred_g1) > 0.15,
              "sc3 committed actual trained gen2 weights");

        /* Direct saturation check: verify int64_t-widened doubling in apply_replicated_rejection_and_cooldown()
         * saturates cleanly at cooldown_max_steps (INT_MAX) without signed overflow (same-identity cooldown
         * expiry and shadow reverification are exercised by Scenario 1e1 above). */
        {
            MlDeployRegionState sat_r{};
            sat_r.policy.max_consec_rejections = 1;
            sat_r.policy.cooldown_min_steps    = (std::numeric_limits<int>::max() / 2) + 10;
            sat_r.policy.cooldown_max_steps    = std::numeric_limits<int>::max();
            sat_r.state                        = ML_DEPLOY_READY;
            apply_replicated_rejection_and_cooldown(sat_r, ML_DEPLOY_VETO_OOD, false);
            const int cd1 = sat_r.cooldown_steps;
            sat_r.cooldown_remaining = 0;
            sat_r.state              = ML_DEPLOY_READY;
            apply_replicated_rejection_and_cooldown(sat_r, ML_DEPLOY_VETO_OOD, false);
            check(cd1 == (std::numeric_limits<int>::max() / 2) + 10 &&
                  sat_r.cooldown_steps == std::numeric_limits<int>::max() &&
                  sat_r.cooldown_remaining == std::numeric_limits<int>::max(),
                  "sc3 direct cooldown doubling saturation at INT_MAX");
        }
        if(rank == 0) {printf("EPOCH2_SCENARIO3 ok=%d\n", all_ok);}
    }

    /* ========================================================================
     * SCENARIO 4: Production restart pre-write drain (PROPOSING + OPEN_WINDOW +
     *             deferred write) + production file-turn GMLD staging & collective
     *             reconciliation + policy-change demotion + particle reordering
     *             + all 6 negative collective controls
     * ======================================================================== */
    {
        ml_deploy_reset();
        ml_engine_release_generic_pools();
        ml_engine_reset_registry();
        ml_engine_dag_reset();
        const int op0 = register_test_op("e2_sc4_op0", 1, 2);
        const int op1 = register_test_op("e2_sc4_op1", 1, 2);
        check(op0 >= 0 && op1 >= 0 && ml_engine_alloc_generic_pools(), "sc4 init");
        check(train_and_publish_op(comm, op0, 0, 31ULL, 0ULL, topo1, 1.0, false), "sc4 pub op0");
        check(train_and_publish_op(comm, op1, 0, 32ULL, 0ULL, topo1, 1.0, false), "sc4 pub op1");

        std::vector<TestParticle> parts0, parts1;
        std::vector<MlParticleKey> keys0, keys1;
        for(int i = 0; i < 4; i++) {
            MlParticleKey k0{(uint64_t)(4000 * (rank + 1) + i), 0ULL, 0ULL};
            parts0.push_back({k0, 100.0 + (double)i});
            keys0.push_back(k0);
            MlParticleKey k1{(uint64_t)(4500 * (rank + 1) + i), 0ULL, 0ULL};
            parts1.push_back({k1, 200.0 + (double)i});
            keys1.push_back(k1);
        }
        TestRegionCtx ctx0{}, ctx1{};
        ctx0.parts = &parts0;
        ctx1.parts = &parts1;
        MlDeployGatePolicy pol{};
        pol.k_shadow_passes = 1;

        /* (4z) Zero-region restart path (empty GMLD v1 + legacy EOF + registration stays open!) */
        {
            ml_deploy_reset();
            char fz[128];
            snprintf(fz, sizeof(fz), "/tmp/gizmo_e2_sc4z_r%d.bin", rank);
            FILE *fwz = fopen(fz, "wb");
            const bool wz = fwz && ml_deploy_save_state(fwz);
            if(fwz) {fclose(fwz);}
            check(wz, "sc4z save empty GMLD v1");
            FILE *frz = fopen(fz, "rb");
            const bool rz = frz && ml_deploy_load_state_staged(frz, false);
            if(frz) {fclose(frz);}
            remove(fz);
            int rz_i = rz ? 1 : 0, rz_all = 0;
            MPI_Allreduce(&rz_i, &rz_all, 1, MPI_INT, MPI_LAND, comm);
            check(rz_all == 1 && ml_deploy_rebind_after_restart(comm, topo1, true), "sc4z zero-region empty GMLD rebind");
            check(ml_deploy_load_state_staged(nullptr, true) && ml_deploy_rebind_after_restart(comm, topo1, true),
                  "sc4z zero-region legacy EOF rebind");
            check(!ml_deploy_is_registry_finalized(), "sc4z registration still open after zero-region rebind");
        }

        const int r0 = ml_deploy_register_region("sc4_reg0", op0, 0, pol, make_test_adapter(&ctx0, false));
        const int r1 = ml_deploy_register_region("sc4_reg1", op1, 0, pol, make_test_adapter(&ctx1, false));
        check(r0 == 0 && r1 == 1 && ml_deploy_finalize_registry(comm), "sc4 finalize");
        check(promote_region_to_ready(comm, r0, keys0, topo1, 1), "sc4 r0 ready");
        check(promote_region_to_ready(comm, r1, keys1, topo1, 1), "sc4 r1 ready");

        /* (4a) Region 1 OPEN_WINDOW with pending deferred native write (+7.25); Region 0 PROPOSING (untouched!) */
        uint64_t gveto = 0;
        check(ml_deploy_begin_window_raw(r1, 401ULL, keys1.data(), (int)keys1.size(), 0.01, 1, topo1, nullptr, true), "sc4a r1 open");
        check(ml_deploy_propose(r1), "sc4a r1 prop");
        check(ml_deploy_global_vote(comm, r1, &gveto) == ML_DEPLOY_VOTE_ACCEPTED, "sc4a r1 acc");
        ctx1.deferred_queue.push_back({keys1[0], 1.0, 7.25});

        check(ml_deploy_begin_window_raw(r0, 402ULL, keys0.data(), (int)keys0.size(), 0.01, 0, topo1, nullptr, true), "sc4a r0 proposing");
        check(ml_deploy_propose(r0), "sc4a r0 prop");
        const double r0_val0_before = parts0[0].val;
        const double r1_val0_before = parts1[0].val;

        /* Exact production restart order: before_restart_write -> open file -> save P + GML2 + GMLD -> close */
        check(ml_deploy_before_restart_write(comm), "sc4a before_restart_write");
        ml_engine_before_restart_write();
        check(ctx0.restore_calls == 0 && fabs(parts0[0].val - r0_val0_before) == 0.0, "sc4a PROPOSING discarded without restore");
        check(ctx1.restore_calls == 1 && ctx1.deferred_replayed == 1 && fabs(parts1[0].val - (r1_val0_before + 7.25)) < 1e-12,
              "sc4a OPEN_WINDOW rolled back + deferred write replayed once");

        char fname[128];
        snprintf(fname, sizeof(fname), "/tmp/gizmo_e2_sc4a_r%d.bin", rank);
        FILE *fw = fopen(fname, "wb");
        check(fw != nullptr, "sc4a open write");
        const double saved_p1_val = parts1[0].val;
        const bool wr_ok = (fwrite(&saved_p1_val, sizeof(double), 1, fw) == 1) &&
                           ml_engine_save_gml2(fw) && ml_deploy_save_state(fw);
        fclose(fw);
        check(wr_ok, "sc4a save payload+GML2+GMLD");

        /* Reset & reload in exact production file-turn order (stage -> CLOSE file -> collective resume -> collective rebind) */
        ml_deploy_reset();
        ml_engine_release_generic_pools();
        ml_engine_reset_registry();
        ml_engine_dag_reset();
        const int op0_r = register_test_op("e2_sc4_op0", 1, 2);
        const int op1_r = register_test_op("e2_sc4_op1", 1, 2);
        check(op0_r == 0 && op1_r == 1 && ml_engine_alloc_generic_pools(), "sc4a re-init");
        const int r0_r = ml_deploy_register_region("sc4_reg0", op0_r, 0, pol, make_test_adapter(&ctx0, false));
        const int r1_r = ml_deploy_register_region("sc4_reg1", op1_r, 0, pol, make_test_adapter(&ctx1, false));
        check(r0_r == 0 && r1_r == 1 && ml_deploy_finalize_registry(comm), "sc4a re-finalize");

        double read_p1_val = -1.0;
        FILE *fr = fopen(fname, "rb");
        const bool rd_ok = fr && (fread(&read_p1_val, sizeof(double), 1, fr) == 1) &&
                           ml_engine_load_gml2_staged(fr, false) && ml_deploy_load_state_staged(fr, false);
        if(fr) {fclose(fr);}
        int rd_i = rd_ok ? 1 : 0, rd_all = 0;
        MPI_Allreduce(&rd_i, &rd_all, 1, MPI_INT, MPI_LAND, comm);
        check(rd_all == 1 && fabs(read_p1_val - (r1_val0_before + 7.25)) < 1e-12, "sc4a read-back payload has deferred write once");
        if(rd_all) {
            check(ml_engine_after_restart_read(comm), "sc4a GML2 after_restart");
            check(ml_deploy_rebind_after_restart(comm, topo1, true), "sc4a GMLD rebind");
        }
        MlDeployRegionStatus st0_a{}, st1_a{};
        ml_deploy_get_region_status(r0_r, st0_a);
        ml_deploy_get_region_status(r1_r, st1_a);
        /* Verify FALLBACK_AND_RETRAIN persisted cooldown on SAME model (P1-1):
         * cooldown_remaining starts at 2; first sync_readiness on same gen=1 decrements to 1, staying in FALLBACK! */
        check(st0_a.state == ML_DEPLOY_READY && st1_a.state == ML_DEPLOY_FALLBACK_AND_RETRAIN &&
              st1_a.cooldown_remaining == 2, "sc4a restored states + fallback cooldown=2");
        check(ml_deploy_sync_readiness(comm, r1_r, topo1), "sc4a same-model readiness sync");
        ml_deploy_get_region_status(r1_r, st1_a);
        check(st1_a.state == ML_DEPLOY_FALLBACK_AND_RETRAIN && st1_a.cooldown_remaining == 1,
              "sc4a same-model cooldown preserved across restart (decremented 2->1)");

        /* (4b) Clean READY restart + shuffled local particle array indices -> exact restored economics & post-restart commit */
        check(ml_deploy_begin_window_raw(r0_r, 410ULL, keys0.data(), (int)keys0.size(), 0.01, 0, topo1, nullptr, true), "sc4b pre commit");
        check(ml_deploy_propose(r0_r), "sc4b pre prop");
        check(ml_deploy_global_vote(comm, r0_r, &gveto) == ML_DEPLOY_VOTE_ACCEPTED, "sc4b pre vote");
        MlDeployRegionStatus st0_pre_save{};
        ml_deploy_get_region_status(r0_r, st0_pre_save);
        check(ml_deploy_before_restart_write(comm), "sc4b drain");
        ml_engine_before_restart_write();
        fw = fopen(fname, "wb");
        const bool wr_b = fw && ml_engine_save_gml2(fw) && ml_deploy_save_state(fw);
        if(fw) {fclose(fw);}
        check(wr_b, "sc4b save");

        /* Reverse local particle order (simulating domain decomposition / particle shuffle across restart!) */
        std::reverse(parts0.begin(), parts0.end());
        ml_deploy_reset();
        ml_engine_release_generic_pools();
        ml_engine_reset_registry();
        ml_engine_dag_reset();
        const int op0_b = register_test_op("e2_sc4_op0", 1, 2);
        const int op1_b = register_test_op("e2_sc4_op1", 1, 2);
        check(op0_b == 0 && op1_b == 1 && ml_engine_alloc_generic_pools(), "sc4b re-init");
        const int r0_b = ml_deploy_register_region("sc4_reg0", op0_b, 0, pol, make_test_adapter(&ctx0, false));
        const int r1_b = ml_deploy_register_region("sc4_reg1", op1_b, 0, pol, make_test_adapter(&ctx1, false));
        check(r0_b == 0 && r1_b == 1 && ml_deploy_finalize_registry(comm), "sc4b re-fin");
        fr = fopen(fname, "rb");
        const bool rd_b = fr && ml_engine_load_gml2_staged(fr, false) && ml_deploy_load_state_staged(fr, false);
        if(fr) {fclose(fr);}
        int rdb_i = rd_b ? 1 : 0, rdb_all = 0;
        MPI_Allreduce(&rdb_i, &rdb_all, 1, MPI_INT, MPI_LAND, comm);
        check(rdb_all == 1, "sc4b staged load all ranks");
        if(rdb_all) {
            check(ml_engine_after_restart_read(comm) && ml_deploy_rebind_after_restart(comm, topo1, true), "sc4b rebind");
        }
        MlDeployRegionStatus st0_post_b{};
        ml_deploy_get_region_status(r0_b, st0_post_b);
        check(st0_post_b.state == ML_DEPLOY_READY &&
              st0_post_b.verified_id == st0_pre_save.verified_id &&
              st0_post_b.econ.committed == st0_pre_save.econ.committed &&
              fabs(st0_post_b.econ.total_saved_ms - st0_pre_save.econ.total_saved_ms) == 0.0,
              "sc4b exact restored identity & economics");
        /* Post-restart commit with shuffled local particle indices! */
        check(ml_deploy_begin_window_raw(r0_b, 411ULL, keys0.data(), (int)keys0.size(), 0.01, 0, topo1, nullptr, true), "sc4b post begin");
        check(ml_deploy_propose(r0_b), "sc4b post prop");
        check(ml_deploy_global_vote(comm, r0_b, &gveto) == ML_DEPLOY_VOTE_ACCEPTED, "sc4b post commit shuffled");

        /* (4c) Negative collective controls:
         *  (i) All-rank legacy EOF -> clean empty TRAINING state (returns true) */
        check(ml_deploy_load_state_staged(nullptr, true), "sc4c(i) stage eof");
        check(ml_deploy_rebind_after_restart(comm, topo1, true), "sc4c(i) all-eof ok");
        ml_deploy_get_region_status(r0_b, st0_post_b);
        check(st0_post_b.state == ML_DEPLOY_TRAINING, "sc4c(i) all-eof training");

        /*  (ii) Changed policy_hash -> demotes READY -> SHADOW_VERIFY (0 shadow passes)! */
        {
            MlDeployGatePolicy pol_tight = pol;
            pol_tight.max_rel_residual = 1.0e-5; /* tighter than saved policy! */
            ml_deploy_reset();
            const int r0_p = ml_deploy_register_region("sc4_reg0", op0_b, 0, pol_tight, make_test_adapter(&ctx0, false));
            const int r1_p = ml_deploy_register_region("sc4_reg1", op1_b, 0, pol, make_test_adapter(&ctx1, false));
            check(r0_p == 0 && r1_p == 1 && ml_deploy_finalize_registry(comm), "sc4c(ii) reg");
            fr = fopen(fname, "rb");
            const bool rd_p = fr && ml_engine_load_gml2_staged(fr, false) && ml_deploy_load_state_staged(fr, false);
            if(fr) {fclose(fr);}
            int rdp_i = rd_p ? 1 : 0, rdp_all = 0;
            MPI_Allreduce(&rdp_i, &rdp_all, 1, MPI_INT, MPI_LAND, comm);
            check(rdp_all == 1 && ml_engine_after_restart_read(comm) && ml_deploy_rebind_after_restart(comm, topo1, true), "sc4c(ii) rebind");
            MlDeployRegionStatus st_p{};
            ml_deploy_get_region_status(r0_p, st_p);
            check(st_p.state == ML_DEPLOY_SHADOW_VERIFY && st_p.shadow_passes == 0, "sc4c(ii) policy-change demotion");
        }

        /* Restore original policy for controls (iii)-(vi) */
        ml_deploy_reset();
        const int r0_c = ml_deploy_register_region("sc4_reg0", op0_b, 0, pol, make_test_adapter(&ctx0, false));
        const int r1_c = ml_deploy_register_region("sc4_reg1", op1_b, 0, pol, make_test_adapter(&ctx1, false));
        check(r0_c == 0 && r1_c == 1 && ml_deploy_finalize_registry(comm), "sc4c reg");

        /*  (iii) Single-rank missing GMLD tail (mixed EOF/OK) -> unanimous demotion (rebind==false) */
        fr = fopen(fname, "rb");
        (void)ml_engine_load_gml2_staged(fr, false);
        if(rank == 1) {(void)ml_deploy_load_state_staged(nullptr, true);}
        else          {(void)ml_deploy_load_state_staged(fr, false);}
        if(fr) {fclose(fr);}
        check(!ml_deploy_rebind_after_restart(comm, topo1, true), "sc4c(iii) mixed eof/ok rejected");
        ml_deploy_get_region_status(r0_c, st0_post_b);
        check(st0_post_b.state == ML_DEPLOY_TRAINING, "sc4c(iii) unanimous training");

        /*  (iv) Single-rank corrupt checksum -> unanimous demotion */
        {
            std::vector<uint8_t> raw;
            fr = fopen(fname, "rb");
            fseek(fr, 0, SEEK_END);
            const long sz = ftell(fr);
            fseek(fr, 0, SEEK_SET);
            raw.resize((size_t)sz);
            (void)fread(raw.data(), 1, raw.size(), fr);
            fclose(fr);
            if(rank == 1 && !raw.empty()) {raw.back() ^= 0xFFu;} /* flip checksum byte on rank 1 only */
            char fcor[128];
            snprintf(fcor, sizeof(fcor), "/tmp/gizmo_e2_sc4cor_r%d.bin", rank);
            fw = fopen(fcor, "wb");
            (void)fwrite(raw.data(), 1, raw.size(), fw);
            fclose(fw);
            fr = fopen(fcor, "rb");
            (void)ml_engine_load_gml2_staged(fr, false);
            const bool stg_c = ml_deploy_load_state_staged(fr, false);
            fclose(fr);
            remove(fcor);
            check((rank == 1) ? !stg_c : stg_c, "sc4c(iv) corrupt checksum detected on rank 1");
            check(!ml_deploy_rebind_after_restart(comm, topo1, true), "sc4c(iv) unanimous demotion on corrupt");
        }

        /*  (v) Single-rank valid-checksum-but-different ONLY in cooldown_remaining -> digest mismatch -> unanimous demotion! */
        {
            char fdiv[128];
            snprintf(fdiv, sizeof(fdiv), "/tmp/gizmo_e2_sc4div_r%d.bin", rank);
            fr = fopen(fname, "rb");
            const bool rd_v = fr && ml_engine_load_gml2_staged(fr, false) && ml_deploy_load_state_staged(fr, false);
            if(fr) {fclose(fr);}
            int rdv_i = rd_v ? 1 : 0, rdv_all = 0;
            MPI_Allreduce(&rdv_i, &rdv_all, 1, MPI_INT, MPI_LAND, comm);
            check(rdv_all == 1 && ml_engine_after_restart_read(comm) && ml_deploy_rebind_after_restart(comm, topo1, true), "sc4c(v) prep");
            /* Mutate ONLY cooldown_remaining on rank 1 (keeping state, verified_id, econ, policy_hash bit-identical!) */
            if(rank == 1) {
                g_regions[r1_c].cooldown_remaining += 1;
            }
            fw = fopen(fdiv, "wb");
            check(fw && ml_deploy_save_state(fw), "sc4c(v) save valid cooldown-divergent GMLD");
            fclose(fw);
            fr = fopen(fdiv, "rb");
            check(ml_deploy_load_state_staged(fr, false), "sc4c(v) both ranks stage valid GMLD");
            fclose(fr);
            remove(fdiv);
            check(!ml_deploy_rebind_after_restart(comm, topo1, true), "sc4c(v) cooldown-only divergent valid GMLD rejected unanimously");
            ml_deploy_get_region_status(r0_c, st0_post_b);
            check(st0_post_b.state == ML_DEPLOY_TRAINING, "sc4c(v) unanimous training");
        }

        /*  (vi) Successful collective GML2 resume + 1-rank-only post-GML2 identity mismatch -> unanimous demotion! */
        fr = fopen(fname, "rb");
        const bool rd_vi = fr && ml_engine_load_gml2_staged(fr, false) && ml_deploy_load_state_staged(fr, false);
        if(fr) {fclose(fr);}
        int rdvi_i = rd_vi ? 1 : 0, rdvi_all = 0;
        MPI_Allreduce(&rdvi_i, &rdvi_all, 1, MPI_INT, MPI_LAND, comm);
        check(rdvi_all == 1 && ml_engine_after_restart_read(comm), "sc4c(vi) collective GML2 resume succeeds");
        if(rank == 1) {
            /* Inject genuine 1-rank-only published content_hash mismatch AFTER collective GML2 resume! */
            (void)ml_engine_test_perturb_published_hash_local(op0_b, 0);
        }
        check(ml_deploy_rebind_after_restart(comm, topo1, true), "sc4c(vi) rebind completes");
        ml_deploy_get_region_status(r0_c, st0_post_b);
        check(st0_post_b.state == ML_DEPLOY_TRAINING &&
              st0_post_b.econ.committed == st0_pre_save.econ.committed,
              "sc4c(vi) 1-rank post-GML2 mismatch demotes BOTH ranks to TRAINING");
        remove(fname);
        if(rank == 0) {printf("EPOCH2_SCENARIO4 ok=%d\n", all_ok);}
    }

    /* ========================================================================
     * SCENARIO 5: Idle refusal overhead (N_total = 10k / 100k / 500k),
     *             multi-window probe bounds (1 & 4 open windows), & forced probe-cap overflow
     * ======================================================================== */
    {
        ml_deploy_reset();
        ml_engine_release_generic_pools();
        ml_engine_reset_registry();
        ml_engine_dag_reset();
        const int op0 = register_test_op("e2_sc5_op0", 1, 8);
        check(op0 >= 0 && ml_engine_alloc_generic_pools(), "sc5 init");
        for(int sl = 0; sl < 5; sl++) {
            check(train_and_publish_op(comm, op0, sl, 50ULL + (uint64_t)sl, 0ULL, topo1, 1.0, false), "sc5 pub");
        }

        /* Idle refusal overhead sweep at N_total = 10k / 100k / 500k, fixed M = 64, 10,000 tiny-N steps */
        const int n_totals[3] = {10000, 100000, 500000};
        constexpr int N_STEPS = 10000;
        constexpr int M_ACT   = 64;
        for(int nt_i = 0; nt_i < 3; nt_i++) {
            std::vector<MlParticleKey> pool((size_t)n_totals[nt_i]);
            for(int i = 0; i < n_totals[nt_i]; i++) {pool[i] = {(uint64_t)(i + 1), 0ULL, 0ULL};}
            double diffs_us[5] = {0};
            for(int rep = 0; rep < 5; rep++) {
                volatile uint64_t sink = 0;
                const auto t0 = SteadyClock::now();
                for(int st = 0; st < N_STEPS; st++) {
                    for(int m = 0; m < M_ACT; m++) {sink += pool[m].id;}
                }
                const double base_us = elapsed_ms_since(t0) * 1000.0 / (double)N_STEPS;

                const auto t1 = SteadyClock::now();
                for(int st = 0; st < N_STEPS; st++) {
                    for(int m = 0; m < M_ACT; m++) {
                        if(ml_deploy_write_fence_hit_and_signal(pool[m], ML_DEPLOY_INT_SINK_KICK)) {sink++;}
                        sink += pool[m].id;
                    }
                }
                const double call_us = elapsed_ms_since(t1) * 1000.0 / (double)N_STEPS;
                diffs_us[rep] = call_us - base_us;
            }
            double mean_us = 0.0, var_us = 0.0;
            for(int r = 0; r < 5; r++) {mean_us += diffs_us[r];}
            mean_us /= 5.0;
            for(int r = 0; r < 5; r++) {var_us += (diffs_us[r] - mean_us) * (diffs_us[r] - mean_us);}
            const double sd_us = sqrt(var_us / 4.0);
            if(rank == 0) {
                printf("EPOCH2_SC5_IDLE N_total=%d M=%d steps=%d overhead_us_per_step=%.4f sd=%.4f\n",
                       n_totals[nt_i], M_ACT, N_STEPS, mean_us, sd_us);
            }
            check(mean_us < 0.5, "sc5 idle overhead < 0.5 us/step");
        }

        /* Multi-window probe bounds: 1 and 4 simultaneously open disjoint member-only windows */
        std::vector<TestParticle> p_win[4];
        std::vector<MlParticleKey> k_win[4];
        std::vector<int> lifo_order;
        TestRegionCtx ctx_win[4];
        int r_win[4] = {-1, -1, -1, -1};
        MlDeployGatePolicy pol{};
        pol.k_shadow_passes = 1;
        pol.max_members_cap = 64u;
        for(int w = 0; w < 4; w++) {
            for(int i = 0; i < 16; i++) {
                MlParticleKey k{(uint64_t)(80000 + w * 1000 + rank * 100 + i), 0ULL, 0ULL};
                p_win[w].push_back({k, (double)(w + i)});
                k_win[w].push_back(k);
            }
            ctx_win[w].parts         = &p_win[w];
            ctx_win[w].tag_id        = w;
            ctx_win[w].restore_order = &lifo_order;
            char rname[32];
            snprintf(rname, sizeof(rname), "sc5_w%d", w);
            r_win[w] = ml_deploy_register_region(rname, op0, w, pol, make_test_adapter(&ctx_win[w], false));
        }
        /* 5th region with max_members_cap = 32 (table cap = 64) for deterministic probe-cap overflow test */
        std::vector<TestParticle> p_ovf;
        TestRegionCtx ctx_ovf{};
        ctx_ovf.parts = &p_ovf;
        MlDeployGatePolicy pol_ovf{};
        pol_ovf.k_shadow_passes = 1;
        pol_ovf.max_members_cap = 32u;
        const int r_ovf = ml_deploy_register_region("sc5_ovf", op0, 4, pol_ovf, make_test_adapter(&ctx_ovf, false));
        check(r_ovf >= 0 && ml_deploy_finalize_registry(comm), "sc5 finalize");

        uint64_t gveto = 0;
        for(int w = 0; w < 4; w++) {
            check(promote_region_to_ready(comm, r_win[w], k_win[w], topo1, 1), "sc5 w ready");
            check(ml_deploy_begin_window_raw(r_win[w], 500ULL + (uint64_t)w, k_win[w].data(), (int)k_win[w].size(),
                                             0.01, 1, topo1, nullptr, true), "sc5 open begin");
            check(ml_deploy_propose(r_win[w]), "sc5 open prop");
            check(ml_deploy_global_vote(comm, r_win[w], &gveto) == ML_DEPLOY_VOTE_ACCEPTED, "sc5 open acc");
            if(w == 0 || w == 3) {
                const int n_open = w + 1;
                int max_probes = 0;
                for(int q = 0; q < 64; q++) {
                    const MlParticleKey miss_k{(uint64_t)(999000 + q), 0ULL, 0ULL};
                    (void)ml_deploy_write_fence_hit_and_signal(miss_k, 0ULL);
                    if(ml_deploy_last_fence_probes() > max_probes) {max_probes = ml_deploy_last_fence_probes();}
                }
                const bool hit_ok = ml_deploy_write_fence_hit_and_signal(k_win[w][0], 0ULL);
                if(ml_deploy_last_fence_probes() > max_probes) {max_probes = ml_deploy_last_fence_probes();}
                if(rank == 0) {
                    printf("EPOCH2_SC5_PROBES n_open=%d max_probes=%d cap=%d\n", n_open, max_probes, ML_DEPLOY_MAX_PROBE * n_open);
                }
                check(hit_ok && max_probes <= ML_DEPLOY_MAX_PROBE * n_open, "sc5 probe bound <= 16*n_open");
            }
        }
        check(ml_deploy_emergency_abort_all(comm, ML_DEPLOY_INT_USER) && ml_deploy_active_open_windows() == 0,
              "sc5 LIFO abort all 4 open windows");
        const std::vector<int> expect_lifo = {3, 2, 1, 0};
        check(lifo_order == expect_lifo, "sc5 observed exact reverse-open LIFO restore order {3,2,1,0}");

        /* Forced hash probe-cap overflow (> 16 keys hashing to bucket 0 mod 64) */
        std::vector<MlParticleKey> k_ovf;
        for(uint64_t cand_id = 1; k_ovf.size() < 17u && cand_id < 1000000ULL; cand_id++) {
            const MlParticleKey k{cand_id, 0ULL, 0ULL};
            if((ml_deploy_hash_particle_key(k) & 63ULL) == 0ULL) {
                k_ovf.push_back(k);
                p_ovf.push_back({k, (double)cand_id});
            }
        }
        check(k_ovf.size() == 17u, "sc5 generated 17 colliding keys");
        const std::vector<MlParticleKey> k_ovf_one = {k_ovf[0]};
        check(promote_region_to_ready(comm, r_ovf, k_ovf_one, topo1, 1), "sc5 ovf ready");
        const bool ovf_beg = ml_deploy_begin_window_raw(r_ovf, 599ULL, k_ovf.data(), (int)k_ovf.size(), 0.01, 0, topo1, nullptr, true);
        (void)ml_deploy_propose(r_ovf);
        const MlDeployVoteOutcome ovf_v = ml_deploy_global_vote(comm, r_ovf, &gveto);
        check(!ovf_beg && ovf_v == ML_DEPLOY_VOTE_REJECTED && (gveto & ML_DEPLOY_VETO_HASH_OVERFLOW) != 0ULL,
              "sc5 forced hash probe-cap overflow clean veto");
        if(rank == 0) {printf("EPOCH2_SCENARIO5 ok=%d\n", all_ok);}
    }

    /* ========================================================================
     * SCENARIO 6 (Epoch 3): 3-stage MPI-free collective finalization (shadow +
     *             deploy, 0-member rank, 1-rank Stage 1 failure, Stage 3 global
     *             veto, capability mismatch) & strict head-blocking FIFO drain
     * ======================================================================== */
    {
        struct CollCtx
        {
            std::vector<TestParticle> *parts = nullptr;
            int    last_multi_step   = -1;
            double target_global_sum = 0.0;
            bool   fail_stage1       = false;
            bool   force_bad_cons    = false;
            int    stage1_calls      = 0;
            int    stage2_calls      = 0;
            int    stage3_calls      = 0;
            int    find_idx(const MlParticleKey &k) const
            {
                for(size_t i = 0; i < parts->size(); i++) {
                    if((*parts)[i].key == k) {return (int)i;}
                }
                return -1;
            }
        };
        auto c_cap = [](void *v, const MlParticleKey *keys, int n, void *buf, size_t cap, size_t *ob, const void *) -> bool {
            CollCtx *c = static_cast<CollCtx *>(v);
            const size_t need = (size_t)n * sizeof(double);
            if(need > cap) {return false;}
            double *dst = static_cast<double *>(buf);
            for(int i = 0; i < n; i++) {
                const int idx = c->find_idx(keys[i]);
                if(idx < 0) {return false;}
                dst[i] = (*c->parts)[idx].val;
            }
            *ob = need;
            return true;
        };
        auto c_prop = [](void *v, const MlModelLease &lease, const MlParticleKey *keys, int n,
                         double, int multi_step, void *buf, size_t cap, MlDeployProposalReport &rep, const void *) -> bool {
            CollCtx *c = static_cast<CollCtx *>(v);
            c->last_multi_step = multi_step;
            rep = MlDeployProposalReport{};
            const size_t need = (size_t)n * sizeof(double);
            if(!lease.active || need > cap) {rep.valid = 0; return false;}
            double *dst = static_cast<double *>(buf);
            for(int i = 0; i < n; i++) {
                const int idx = c->find_idx(keys[i]);
                if(idx < 0) {return false;}
                /* Perturb each particle by +0.5; Stage 2 projects global sum back to target_global_sum! */
                dst[i] = (*c->parts)[idx].val + 0.5;
            }
            rep.valid = 1;
            rep.scratch_bytes_used = need;
            rep.eval_ms = 0.05;
            rep.saved_est_ms = 1.0;
            return true;
        };
        auto c_s1 = [](void *v, const MlParticleKey *, int n, const void *buf, size_t bytes,
                       double *out_sums, int *out_n, const void *) -> bool {
            CollCtx *c = static_cast<CollCtx *>(v);
            c->stage1_calls++;
            if(c->fail_stage1) {return false;}
            if(bytes != (size_t)n * sizeof(double)) {return false;}
            const double *src = static_cast<const double *>(buf);
            double s = 0.0;
            for(int i = 0; i < n; i++) {s += src[i];}
            out_sums[0] = s;
            out_sums[1] = (double)n;
            *out_n = 2;
            return true;
        };
        auto c_s2 = [](void *v, const MlParticleKey *, int n, const double *g_sums, int g_n,
                       void *buf, size_t bytes, double *out_post, int *out_post_n, const void *) -> bool {
            CollCtx *c = static_cast<CollCtx *>(v);
            c->stage2_calls++;
            if(g_n != 2 || g_sums[1] <= 0.0 || bytes != (size_t)n * sizeof(double)) {return false;}
            const double shift = (c->target_global_sum - g_sums[0]) / g_sums[1];
            double *dst = static_cast<double *>(buf);
            double s_after = 0.0;
            for(int i = 0; i < n; i++) {
                dst[i] += shift;
                s_after += dst[i];
            }
            out_post[0] = s_after;
            *out_post_n = 1;
            return true;
        };
        auto c_s3 = [](void *v, const MlParticleKey *, int, const double *post_g, int post_n,
                       const void *, size_t, MlDeployProposalReport &rep, const void *) -> bool {
            CollCtx *c = static_cast<CollCtx *>(v);
            c->stage3_calls++;
            if(post_n != 1) {return false;}
            const double err = fabs(post_g[0] - c->target_global_sum) / (fabs(c->target_global_sum) + 1.0);
            rep.energy_rel_err = c->force_bad_cons ? 0.5 : err;
            return true;
        };
        auto c_app = [](void *v, const MlParticleKey *keys, int n, const void *buf, size_t bytes, const void *) -> bool {
            CollCtx *c = static_cast<CollCtx *>(v);
            if(bytes != (size_t)n * sizeof(double)) {return false;}
            const double *src = static_cast<const double *>(buf);
            for(int i = 0; i < n; i++) {
                const int idx = c->find_idx(keys[i]);
                if(idx < 0) {return false;}
                (*c->parts)[idx].val = src[i];
            }
            return true;
        };
        auto c_res = [](void *v, const MlParticleKey *keys, int n, const void *buf, size_t bytes, const void *) -> bool {
            CollCtx *c = static_cast<CollCtx *>(v);
            if(bytes != (size_t)n * sizeof(double)) {return false;}
            const double *src = static_cast<const double *>(buf);
            for(int i = 0; i < n; i++) {
                const int idx = c->find_idx(keys[i]);
                if(idx < 0) {return false;}
                (*c->parts)[idx].val = src[i];
            }
            return true;
        };

        ml_deploy_reset();
        ml_engine_release_generic_pools();
        ml_engine_reset_registry();
        ml_engine_dag_reset();
        const int op0 = register_test_op("e2_sc6_op0", 1, 4);
        check(op0 >= 0 && ml_engine_alloc_generic_pools(), "sc6 init");
        check(train_and_publish_op(comm, op0, 0, 61ULL, 0ULL, topo1, 1.0, false), "sc6 pub0");
        check(train_and_publish_op(comm, op0, 1, 62ULL, 0ULL, topo1, 1.0, false), "sc6 pub1");

        std::vector<TestParticle> parts_c;
        std::vector<MlParticleKey> keys_c;
        if(rank == 0) {
            for(int i = 0; i < 4; i++) {
                MlParticleKey k{(uint64_t)(60000 + i), 0ULL, 0ULL};
                parts_c.push_back({k, 10.0 + (double)i}); /* sum = 46.0 */
                keys_c.push_back(k);
            }
        }
        CollCtx cctx{};
        cctx.parts = &parts_c;
        cctx.target_global_sum = 46.0;

        MlDeployGatePolicy pol_c{};
        pol_c.k_shadow_passes       = 1;
        pol_c.default_multi_step    = 1;
        pol_c.max_energy_rel_err    = 1.0e-10;
        MlDeployAdapter ad_c{};
        ad_c.user_ctx                    = &cctx;
        ad_c.capture_snapshot            = c_cap;
        ad_c.propose_into_scratch        = c_prop;
        ad_c.apply_scratch               = c_app;
        ad_c.restore_snapshot            = c_res;
        ad_c.reduce_scratch_moments      = c_s1;
        ad_c.apply_collective_projection = c_s2;
        ad_c.finalize_post_metrics       = c_s3;

        /* (6c) Capability-bit mismatch across ranks -> finalize_registry MUST reject! */
        MlDeployAdapter ad_bad = ad_c;
        if(rank == 1) {ad_bad.finalize_post_metrics = nullptr;}
        check(ml_deploy_register_region("sc6_cap_mm", op0, 0, pol_c, ad_bad) == 0, "sc6c reg");
        check(!ml_deploy_finalize_registry(comm), "sc6c capability mismatch rejected");

        /* (6a) 3-stage collective projection in BOTH shadow (default_multi_step=1!) & deploy with 0-member rank 1! */
        ml_deploy_reset();
        const int rc = ml_deploy_register_region("sc6_coll", op0, 0, pol_c, ad_c);
        check(rc == 0 && ml_deploy_finalize_registry(comm), "sc6a finalize");
        check(ml_deploy_sync_readiness(comm, rc, topo1), "sc6a sync");
        /* Shadow with 1-rank Stage 1 failure -> fails cleanly */
        cctx.fail_stage1 = (rank == 1);
        check(!ml_deploy_shadow_step_raw(comm, rc, keys_c.empty() ? nullptr : keys_c.data(),
                                         (int)keys_c.size(), 0.01, topo1, nullptr, true),
              "sc6b shadow 1-rank stage1 failure vetoed");
        cctx.fail_stage1 = false;
        /* Shadow with Stage 3 global conservation veto -> fails cleanly */
        cctx.force_bad_cons = true;
        check(!ml_deploy_shadow_step_raw(comm, rc, keys_c.empty() ? nullptr : keys_c.data(),
                                         (int)keys_c.size(), 0.01, topo1, nullptr, true),
              "sc6b shadow stage3 conservation vetoed");
        cctx.force_bad_cons = false;
        /* Clean shadow pass: verifies default_multi_step == 1 propagated & all 3 stages executed! */
        check(ml_deploy_shadow_step_raw(comm, rc, keys_c.empty() ? nullptr : keys_c.data(),
                                        (int)keys_c.size(), 0.01, topo1, nullptr, true),
              "sc6a shadow 3-stage projection pass with 0-member rank");
        check(cctx.last_multi_step == 1 && cctx.stage1_calls >= 1 && cctx.stage2_calls >= 1 && cctx.stage3_calls >= 1,
              "sc6a default_multi_step=1 & all 3 stages ran in shadow");
        /* Live deploy vote with Stage 1 failure on rank 1 -> rejected, state untouched */
        uint64_t gveto = 0, gint = 0;
        check(ml_deploy_begin_window_raw(rc, 601ULL, keys_c.empty() ? nullptr : keys_c.data(),
                                         (int)keys_c.size(), 0.01, 1, topo1, nullptr, true), "sc6b vote begin");
        check(ml_deploy_propose(rc), "sc6b vote prop");
        cctx.fail_stage1 = (rank == 1);
        check(ml_deploy_global_vote(comm, rc, &gveto) == ML_DEPLOY_VOTE_REJECTED &&
              (gveto & ML_DEPLOY_VETO_PROPOSAL_FAILED) != 0ULL, "sc6b deploy 1-rank stage1 failure rejected");
        cctx.fail_stage1 = false;
        /* Clean live deploy with 3-stage projection & commit */
        check(ml_deploy_begin_window_raw(rc, 602ULL, keys_c.empty() ? nullptr : keys_c.data(),
                                         (int)keys_c.size(), 0.01, 1, topo1, nullptr, true), "sc6a vote begin");
        check(ml_deploy_propose(rc), "sc6a vote prop");
        check(ml_deploy_global_vote(comm, rc, &gveto) == ML_DEPLOY_VOTE_ACCEPTED, "sc6a deploy 3-stage accept");
        check(ml_deploy_poll_interrupt_or_commit(comm, rc, 602ULL, 0ULL, true, &gint) == ML_DEPLOY_POLL_COMMITTED,
              "sc6a deploy 3-stage commit");
        double loc_sum_after = 0.0, glob_sum_after = 0.0;
        for(const auto &p : parts_c) {loc_sum_after += p.val;}
        MPI_Allreduce(&loc_sum_after, &glob_sum_after, 1, MPI_DOUBLE, MPI_SUM, comm);
        check(fabs(glob_sum_after - 46.0) < 1e-12, "sc6a exact post-projection global sum preserved");

        /* (6d) Strict head-blocking FIFO deferred-write drain across TWO disjoint open windows (rA, rB) */
        ml_deploy_reset();
        std::vector<TestParticle> parts_fifo;
        std::vector<MlParticleKey> keys_A, keys_B;
        MlParticleKey kA{(uint64_t)(70000 + rank * 10 + 1), 0ULL, 0ULL};
        MlParticleKey kB{(uint64_t)(70000 + rank * 10 + 2), 0ULL, 0ULL};
        parts_fifo.push_back({kA, 10.0});
        parts_fifo.push_back({kB, 20.0});
        keys_A.push_back(kA);
        keys_B.push_back(kB);
        TestRegionCtx ctxA{}, ctxB{};
        ctxA.parts = &parts_fifo;
        ctxB.parts = &parts_fifo;
        MlDeployGatePolicy pol_fifo{};
        pol_fifo.k_shadow_passes = 1;
        const int rA = ml_deploy_register_region("sc6_fifoA", op0, 0, pol_fifo, make_test_adapter(&ctxA, false));
        const int rB = ml_deploy_register_region("sc6_fifoB", op0, 1, pol_fifo, make_test_adapter(&ctxB, false));
        check(rA == 0 && rB == 1 && ml_deploy_finalize_registry(comm), "sc6d finalize");
        check(promote_region_to_ready(comm, rA, keys_A, topo1, 1) &&
              promote_region_to_ready(comm, rB, keys_B, topo1, 1), "sc6d ready");
        check(ml_deploy_begin_window_raw(rA, 610ULL, keys_A.data(), 1, 0.01, 1, topo1, nullptr, true) &&
              ml_deploy_propose(rA) &&
              ml_deploy_global_vote(comm, rA, &gveto) == ML_DEPLOY_VOTE_ACCEPTED, "sc6d open rA");
        check(ml_deploy_begin_window_raw(rB, 611ULL, keys_B.data(), 1, 0.01, 1, topo1, nullptr, true) &&
              ml_deploy_propose(rB) &&
              ml_deploy_global_vote(comm, rB, &gveto) == ML_DEPLOY_VOTE_ACCEPTED, "sc6d open rB");
        /* Shared FIFO queue on ctxA has [kB, kA] -> rolling back rA MUST NOT bypass fenced head kB! */
        ctxA.deferred_queue.push_back({kB, 1.0, 5.0});
        ctxA.deferred_queue.push_back({kA, 1.0, 3.0});
        check(ml_deploy_is_key_fenced(kA) && ml_deploy_is_key_fenced(kB), "sc6d both fenced while open");
        check(ml_deploy_find_fenced_region(kA) == rA &&
              ml_deploy_find_fenced_region(kB) == rB &&
              ml_deploy_find_fenced_region(MlParticleKey{999999ULL, 0ULL, 0ULL}) == -1,
              "sc6d find_fenced_region exact read-only");
        check(ml_deploy_poll_interrupt_or_commit(comm, rA, 610ULL, ML_DEPLOY_INT_USER, false, &gint) == ML_DEPLOY_POLL_ROLLED_BACK,
              "sc6d rollback rA");
        check(!ml_deploy_is_key_fenced(kA) && ml_deploy_is_key_fenced(kB) &&
              ctxA.deferred_replayed == 0 && ctxA.deferred_queue.size() == 2u &&
              fabs(parts_fifo[0].val - 10.0) < 1e-12 && fabs(parts_fifo[1].val - 20.0) < 1e-12,
              "sc6d strict head-blocking FIFO blocks kA behind fenced head kB");
        /* Now roll back rB -> kB unfences -> BOTH kB (+5) and kA (+3) drain in exact FIFO order! */
        check(ml_deploy_poll_interrupt_or_commit(comm, rB, 611ULL, ML_DEPLOY_INT_USER, false, &gint) == ML_DEPLOY_POLL_ROLLED_BACK,
              "sc6d rollback rB");
        check(!ml_deploy_is_key_fenced(kB) &&
              ctxA.deferred_replayed == 2 && ctxA.deferred_queue.empty() &&
              fabs(parts_fifo[0].val - 13.0) < 1e-12 && fabs(parts_fifo[1].val - 25.0) < 1e-12,
              "sc6d both deferred writes drained in FIFO order once head unfenced");
        if(rank == 0) {printf("EPOCH2_SCENARIO6 ok=%d\n", all_ok);}
    }

    ml_deploy_reset();
    ml_engine_release_generic_pools();
    ml_engine_reset_registry();
    ml_engine_dag_reset();
    if(rank == 0) {printf("EPOCH2_DEPLOY_ALL ok=%d\n", all_ok);}
    return all_ok != 0;
}

#endif /* ML_ENGINE_ENABLE_SELF_TESTS */
