#ifndef GIZMO_ML_DEPLOY_ENGINE_H
#define GIZMO_ML_DEPLOY_ENGINE_H

/* Engine 2 — Standalone Physics-Agnostic Deployment, Validity, Transaction & Fallback Engine.
 *
 * Architectural invariants (OPEN_epoch2_engine2_design.md v5):
 *  1. 100% main-thread-owned: communicates with Engine 1 strictly via exact pinned stream-bound
 *     reader leases (ml_engine_acquire_lease_pinned_raw) and published identity queries.
 *  2. Strictly replicated collective lifecycle, economics, and canonical region registry across
 *     all MPI ranks (zero-member ranks participate in every collective; all adapter callbacks
 *     are strictly MPI-free).
 *  3. O(1) idle write-fence fast-return (single integer check when zero windows are open),
 *     bounded O(M_local) sparse member hash table (ML_DEPLOY_MAX_PROBE = 16, occupied_slots clear),
 *     bidirectional mutual exclusion for exterior-coupled windows, and strict LIFO rollback.
 *  4. Backward-compatible GMLD v1 restart tail with pre-write drain and collective reconciliation. */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#ifndef GIZMO_ML_STANDALONE_TEST
#include "../GIZMO_config.h"
#endif

#ifdef ML_NEURAL_POTENTIAL
#include <mpi.h>
#include <vector>
#include "ml_engine.h"

constexpr int      ML_DEPLOY_MAX_REGIONS            = 32;
constexpr int      ML_DEPLOY_MAX_PROBE              = 16;
constexpr int      ML_DEPLOY_MAX_COLLECTIVE_DOUBLES = 16;
constexpr uint32_t ML_DEPLOY_DEFAULT_MAX_MEMBERS    = 8192u;
constexpr uint32_t ML_DEPLOY_DEFAULT_SNAPSHOT_BYTES = 1024u * 1024u;
constexpr uint32_t ML_DEPLOY_DEFAULT_SCRATCH_BYTES  = 1024u * 1024u;
constexpr uint32_t ML_DEPLOY_DEFAULT_DEFERRED_CAP   = 1024u;

enum MlDeployState : int {
    ML_DEPLOY_TRAINING             = 0,
    ML_DEPLOY_SHADOW_VERIFY        = 1,
    ML_DEPLOY_READY                = 2,
    ML_DEPLOY_PROPOSING            = 3,
    ML_DEPLOY_OPEN_WINDOW          = 4,
    ML_DEPLOY_FALLBACK_AND_RETRAIN = 5
};

enum MlDeployExteriorMode : int {
    ML_EXTERIOR_NONE   = 0, /* member-only window (no external side effects) */
    ML_EXTERIOR_STAGED = 1, /* exterior effects staged until unanimous commit */
    ML_EXTERIOR_UNDO   = 2  /* exterior effects tracked in exact undo ledger rolled back on interrupt */
};

enum MlDeployVetoBits : uint64_t {
    ML_DEPLOY_VETO_NONE                   = 0ULL,
    ML_DEPLOY_VETO_NOT_READY              = 1ULL << 0,
    ML_DEPLOY_VETO_LEASE                  = 1ULL << 1,
    ML_DEPLOY_VETO_TOPOLOGY_EPOCH         = 1ULL << 2,
    ML_DEPLOY_VETO_CAPACITY               = 1ULL << 3,
    ML_DEPLOY_VETO_HASH_OVERFLOW          = 1ULL << 4,
    ML_DEPLOY_VETO_EXTERIOR_SERIALIZED    = 1ULL << 5,
    ML_DEPLOY_VETO_OVERLAPPING_MEMBERS    = 1ULL << 6,
    ML_DEPLOY_VETO_CAPTURE_FAILED         = 1ULL << 7,
    ML_DEPLOY_VETO_PROPOSAL_FAILED        = 1ULL << 8,
    ML_DEPLOY_VETO_OOD                    = 1ULL << 9,
    ML_DEPLOY_VETO_CONSERVATION           = 1ULL << 10,
    ML_DEPLOY_VETO_RESIDUAL               = 1ULL << 11,
    ML_DEPLOY_VETO_WINDOW_DT              = 1ULL << 12,
    ML_DEPLOY_VETO_PROTOCOL_MISMATCH      = 1ULL << 13,
    ML_DEPLOY_VETO_EXTERIOR_PUBLISH_FAIL  = 1ULL << 14,
    ML_DEPLOY_VETO_EMPTY_REGION           = 1ULL << 15,
    ML_DEPLOY_VETO_FENCE_FAULT            = 1ULL << 16
};

enum MlDeployInterruptBits : uint64_t {
    ML_DEPLOY_INT_NONE                = 0ULL,
    ML_DEPLOY_INT_SINK_KICK           = 1ULL << 0,
    ML_DEPLOY_INT_HYDRO_FLUX          = 1ULL << 1,
    ML_DEPLOY_INT_TOPOLOGY_CHANGE     = 1ULL << 2,
    ML_DEPLOY_INT_DEFERRED_FULL       = 1ULL << 3,
    ML_DEPLOY_INT_RESTART             = 1ULL << 4,
    ML_DEPLOY_INT_PROTOCOL_DIVERGENCE = 1ULL << 5,
    ML_DEPLOY_INT_USER                = 1ULL << 6
};

enum MlDeployVoteOutcome : int {
    ML_DEPLOY_VOTE_ACCEPTED       = 0,
    ML_DEPLOY_VOTE_REJECTED       = 1,
    ML_DEPLOY_VOTE_PROTOCOL_ERROR = 2,
    ML_DEPLOY_VOTE_FATAL_RECOVERY = 3
};

enum MlDeployPollOutcome : int {
    ML_DEPLOY_POLL_CONTINUE       = 0,
    ML_DEPLOY_POLL_COMMITTED      = 1,
    ML_DEPLOY_POLL_ROLLED_BACK    = 2,
    ML_DEPLOY_POLL_PROTOCOL_ERROR = 3,
    ML_DEPLOY_POLL_FATAL_RECOVERY = 4
};

/* Stable particle key (invariant across particle array reordering & domain decomposition). */
struct MlParticleKey
{
    uint64_t id       = 0;
    uint64_t id_child = 0;
    uint64_t id_gen   = 0;

    bool operator==(const MlParticleKey &o) const
    {
        return id == o.id && id_child == o.id_child && id_gen == o.id_gen;
    }
    bool operator!=(const MlParticleKey &o) const {return !(*this == o);}
};

/* Deterministic 64-bit mixing hash for MlParticleKey (splitmix64 cascade). */
inline uint64_t ml_deploy_hash_particle_key(const MlParticleKey &k)
{
    auto mix = [](uint64_t x) -> uint64_t {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    };
    return mix(k.id ^ mix(k.id_child ^ mix(k.id_gen + 0x517cc1b727220a95ULL)));
}

/* Per-region gate tolerances, cooldown schedule, exterior-coupling mode, & bounded memory caps. */
struct MlDeployGatePolicy
{
    double   max_rel_residual      = 1.0e-3;
    double   max_energy_rel_err    = 1.0e-4;
    double   max_momentum_rel_err  = 1.0e-4;
    double   max_mass_rel_err      = 1.0e-12;
    double   ood_pad_frac          = 0.0;
    double   max_window_dt         = 1.0;
    int      k_shadow_passes       = 2;
    int      max_consec_rejections = 3;
    int      cooldown_min_steps    = 2;
    int      cooldown_max_steps    = 64;
    int      exterior_mode         = ML_EXTERIOR_NONE;
    uint32_t max_members_cap       = ML_DEPLOY_DEFAULT_MAX_MEMBERS;
    uint32_t max_snapshot_bytes    = ML_DEPLOY_DEFAULT_SNAPSHOT_BYTES;
    uint32_t max_scratch_bytes     = ML_DEPLOY_DEFAULT_SCRATCH_BYTES;
    uint32_t max_deferred_ops      = ML_DEPLOY_DEFAULT_DEFERRED_CAP;
    int      default_multi_step    = 0;
};

/* Canonical replicated transaction descriptor verified across all ranks at vote and poll boundaries. */
struct MlDeployTxnDesc
{
    int             region_id          = -1;
    int             op_id              = -1;
    int             slot_id            = -1;
    int             multi_step         = 0;
    uint64_t        txn_id             = 0;
    double          window_dt          = 0.0;
    MlModelIdentity expected_id{};
    uint64_t        current_topo_epoch = 0;
};

/* Strictly replicated economic accounting (updated ONLY from globally reduced quantities). */
struct MlDeployEconomics
{
    uint64_t proposals         = 0;
    uint64_t accepted          = 0;
    uint64_t rejected          = 0;
    uint64_t committed         = 0;
    uint64_t rolled_back       = 0;
    uint64_t shadow_evals      = 0;
    double   total_eval_ms     = 0.0;
    double   total_rollback_ms = 0.0;
    double   total_saved_ms    = 0.0;
};

/* Side-effect-free proposal report returned by adapter.propose_into_scratch(). */
struct MlDeployProposalReport
{
    int      valid              = 0;
    uint64_t veto_mask          = 0;
    double   rel_residual       = 0.0;
    double   energy_rel_err     = 0.0;
    double   momentum_rel_err   = 0.0;
    double   mass_rel_err       = 0.0;
    double   eval_ms            = 0.0;
    double   saved_est_ms       = 0.0;
    size_t   scratch_bytes_used = 0;
};

/* Physics-agnostic adapter callbacks (ALL callbacks MUST be strictly MPI-free!).
 * Device adapters MUST fence fg_exec before returning from apply_scratch / restore_snapshot
 * and MUST ensure validity metrics in MlDeployProposalReport are host-visible before returning. */
struct MlDeployAdapter
{
    void *user_ctx = nullptr;

    bool (*capture_snapshot)(void *ctx, const MlParticleKey *keys, int n_local,
                             void *snap_buf, size_t snap_cap, size_t *out_bytes,
                             const void *fg_exec) = nullptr;

    bool (*propose_into_scratch)(void *ctx, const MlModelLease &lease,
                                 const MlParticleKey *keys, int n_local,
                                 double window_dt, int multi_step,
                                 void *scratch_buf, size_t scratch_cap,
                                 MlDeployProposalReport &out_report,
                                 const void *fg_exec) = nullptr;

    bool (*apply_scratch)(void *ctx, const MlParticleKey *keys, int n_local,
                          const void *scratch_buf, size_t scratch_bytes,
                          const void *fg_exec) = nullptr;

    bool (*restore_snapshot)(void *ctx, const MlParticleKey *keys, int n_local,
                             const void *snap_buf, size_t snap_bytes,
                             const void *fg_exec) = nullptr;

    /* Required when exterior_mode == ML_EXTERIOR_STAGED or ML_EXTERIOR_UNDO. */
    bool (*publish_exterior_proposal)(void *ctx, const void *scratch_buf, size_t scratch_bytes,
                                      const void *fg_exec) = nullptr;

    /* Required when exterior_mode == ML_EXTERIOR_STAGED.
     * Note: if any rank fails apply_scratch or apply_exterior_commit, Engine 2 invokes
     * rollback_exterior_proposal on EVERY rank (including ranks where apply_exterior_commit
     * already succeeded or partially applied). */
    bool (*apply_exterior_commit)(void *ctx, const void *scratch_buf, size_t scratch_bytes,
                                  const void *fg_exec) = nullptr;

    /* Required when exterior_mode == ML_EXTERIOR_STAGED or ML_EXTERIOR_UNDO.
     * Compensation contract: MUST undo EVERY attempted exterior publication or staged commit
     * (including partial effects on a failing rank and already-applied commits on peers when
     * another rank fails); returning false latches a fatal recovery fault. */
    bool (*rollback_exterior_proposal)(void *ctx, const void *fg_exec) = nullptr;

    /* Optional: called during ml_deploy_before_restart_write() and ml_deploy_on_topology_change()
     * ONLY after all open windows have been cleanly rolled back/closed, to drain caller-owned
     * deferred native writes in exact FIFO order.
     * Producer & replay contract:
     *  - Whenever ml_deploy_write_fence_hit_and_signal() returns true, the producer defers that
     *    native write into a caller-owned queue sized for any in-flight atomic batch up to
     *    max_deferred_ops plus that batch's remaining tail; upon reaching max_deferred_ops,
     *    the producer calls ml_deploy_signal_interrupt(hit_rid, ML_DEPLOY_INT_DEFERRED_FULL).
     *  - Replay must validate/apply entries in FIFO order without leaving already-applied
     *    entries queued on error; returning false latches a fatal recovery fault. */
    bool (*drain_deferred_writes)(void *ctx) = nullptr;

    /* Optional 3-stage MPI-free collective finalization protocol (invoked identically in BOTH
     * ml_deploy_shadow_step_raw() and ml_deploy_global_vote() when registered; capability bits
     * are hashed into ml_deploy_finalize_registry()). Zero-member ranks participate with n_local == 0. */
    bool (*reduce_scratch_moments)(void *ctx, const MlParticleKey *keys, int n_local,
                                   const void *scratch_buf, size_t scratch_bytes,
                                   double *out_local_sums, int *out_n_dbls,
                                   const void *fg_exec) = nullptr;

    bool (*apply_collective_projection)(void *ctx, const MlParticleKey *keys, int n_local,
                                        const double *global_sums, int n_dbls,
                                        void *scratch_buf, size_t scratch_bytes,
                                        double *out_post_local_sums, int *out_post_n_dbls,
                                        const void *fg_exec) = nullptr;

    bool (*finalize_post_metrics)(void *ctx, const MlParticleKey *keys, int n_local,
                                  const double *post_global_sums, int post_n_dbls,
                                  const void *scratch_buf, size_t scratch_bytes,
                                  MlDeployProposalReport &inout_report,
                                  const void *fg_exec) = nullptr;

    /* Optional notification when a region enters FALLBACK_AND_RETRAIN. */
    void (*on_retrain_requested)(void *ctx, int region_id, uint64_t reason_mask) = nullptr;
};

/* Read-only snapshot of a region's replicated state for inspection & verification. */
struct MlDeployRegionStatus
{
    int               region_id           = -1;
    int               op_id               = -1;
    int               slot_id             = -1;
    int               state               = ML_DEPLOY_TRAINING;
    char              name[32]            = {0};
    char              op_name[32]         = {0};
    uint64_t          policy_hash         = 0;
    MlModelIdentity   verified_id{};
    MlModelIdentity   pending_verify_id{};
    MlDeployTxnDesc   open_txn{};
    int               shadow_passes       = 0;
    int               consec_rejections   = 0;
    int               cooldown_steps      = 0;
    int               cooldown_remaining  = 0;
    uint64_t          last_veto_mask      = 0;
    uint64_t          last_interrupt_mask = 0;
    MlDeployEconomics econ{};
};

/* Canonical deterministic policy hash (FNV-1a 64-bit over all gate/cooldown/exterior fields). */
uint64_t ml_deploy_compute_policy_hash(const MlDeployGatePolicy &policy);

/* Registry lifecycle (identical registration order across ranks, verified collectively). */
void ml_deploy_reset(void);
int  ml_deploy_register_region(const char *region_name, int op_id, int slot_id,
                               const MlDeployGatePolicy &policy, const MlDeployAdapter &adapter);
bool ml_deploy_finalize_registry(MPI_Comm comm);
bool ml_deploy_is_registry_finalized(void);
int  ml_deploy_num_regions(void);
bool ml_deploy_has_fatal_fault(void);

/* Replicated readiness sync & side-effect-free shadow verification (K_shadow consecutive passes). */
bool ml_deploy_sync_readiness(MPI_Comm comm, int region_id, uint64_t current_topo_epoch);
bool ml_deploy_shadow_step_raw(MPI_Comm comm, int region_id, const MlParticleKey *keys, int n_local,
                               double window_dt, uint64_t current_topo_epoch,
                               const void *fg_exec_space = nullptr, bool host_sync_only = false);

/* Transaction lifecycle: begin -> propose -> global_vote -> [poll_interrupt_or_commit...]. */
bool ml_deploy_begin_window_raw(int region_id, uint64_t txn_id, const MlParticleKey *keys, int n_local,
                                double window_dt, int multi_step, uint64_t current_topo_epoch,
                                const void *fg_exec_space = nullptr, bool host_sync_only = false);
bool ml_deploy_propose(int region_id);
MlDeployVoteOutcome ml_deploy_global_vote(MPI_Comm comm, int region_id,
                                          uint64_t *out_global_veto_mask = nullptr);
MlDeployPollOutcome ml_deploy_poll_interrupt_or_commit(MPI_Comm comm, int region_id,
                                                       uint64_t expected_txn_id,
                                                       uint64_t force_interrupt_mask,
                                                       bool finish_window,
                                                       uint64_t *out_interrupt_mask = nullptr);

/* Canonical open-window descriptor lookup, emergency LIFO abort, & topology-change invalidation. */
bool ml_deploy_get_open_txn_desc(int region_id, MlDeployTxnDesc &out_desc);
bool ml_deploy_emergency_abort_all(MPI_Comm comm, uint64_t reason_mask = ML_DEPLOY_INT_PROTOCOL_DIVERGENCE);
bool ml_deploy_on_topology_change(MPI_Comm comm, uint64_t new_topo_epoch);

/* O(1)-when-idle deferred-write fence & interrupt signaling.
 * Caller contract: when ml_deploy_write_fence_hit_and_signal() returns true, the caller MUST
 * NOT mutate member state in place; defer the write into a bounded caller-owned queue sized
 * for any atomic batch (soft cap policy.max_deferred_ops + in-flight batch tail) and signal
 * ML_DEPLOY_INT_DEFERRED_FULL once queued count reaches policy.max_deferred_ops. */
extern int g_ml_deploy_active_open_windows;
inline int  ml_deploy_active_open_windows(void) {return g_ml_deploy_active_open_windows;}
bool ml_deploy_write_fence_hit_and_signal_slow(const MlParticleKey &key, uint64_t interrupt_reason,
                                               int *out_hit_region_id = nullptr);
inline bool ml_deploy_write_fence_hit_and_signal(const MlParticleKey &key, uint64_t interrupt_reason,
                                                 int *out_hit_region_id = nullptr)
{
    if(g_ml_deploy_active_open_windows == 0) {return false;}
    return ml_deploy_write_fence_hit_and_signal_slow(key, interrupt_reason, out_hit_region_id);
}
bool ml_deploy_is_key_fenced_slow(const MlParticleKey &key);
inline bool ml_deploy_is_key_fenced(const MlParticleKey &key)
{
    if(g_ml_deploy_active_open_windows == 0) {return false;}
    return ml_deploy_is_key_fenced_slow(key);
}
/* Strictly read-only lookup returning the owning open region ID or -1 (zero RMW on interrupt masks). */
int ml_deploy_find_fenced_region_slow(const MlParticleKey &key);
inline int ml_deploy_find_fenced_region(const MlParticleKey &key)
{
    if(g_ml_deploy_active_open_windows == 0) {return -1;}
    return ml_deploy_find_fenced_region_slow(key);
}
void ml_deploy_signal_interrupt(int region_id, uint64_t interrupt_reason);
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
int  ml_deploy_last_fence_probes(void);
#endif
bool ml_deploy_get_region_status(int region_id, MlDeployRegionStatus &out);

/* Restart drain (optional registered pre-restart hook + PROPOSING discard + OPEN_WINDOW LIFO
 * rollback + deferred-write drain), per-rank GMLD v1 (+ optional GMLB blob) serialization, and rebinding. */
typedef bool (*MlDeployBeforeRestartHookFn)(MPI_Comm comm, void *user_ctx);
typedef bool (*MlDeploySaveBlobHookFn)(std::vector<uint8_t> &out_blob, void *user_ctx);
typedef bool (*MlDeployLoadBlobHookFn)(const uint8_t *blob, size_t len, void *user_ctx);
void ml_deploy_register_before_restart_hook(MlDeployBeforeRestartHookFn pre_fn,
                                            void *user_ctx,
                                            MlDeployBeforeRestartHookFn post_fn = nullptr);
void ml_deploy_register_restart_blob_hooks(MlDeploySaveBlobHookFn save_fn,
                                           MlDeployLoadBlobHookFn load_fn,
                                           void *user_ctx);
bool ml_deploy_before_restart_write(MPI_Comm comm);
bool ml_deploy_save_state(FILE *fd);
bool ml_deploy_load_state_staged(FILE *fd, bool saw_eof = false);
bool ml_deploy_rebind_after_restart(MPI_Comm comm, uint64_t current_topo_epoch = 0ULL,
                                    bool check_topo_epoch = false);

#ifdef KOKKOS_CORE_HPP
inline bool ml_deploy_shadow_step(MPI_Comm comm, int region_id, const MlParticleKey *keys, int n_local,
                                  double window_dt, uint64_t current_topo_epoch,
                                  const Kokkos::DefaultExecutionSpace *fg_exec = nullptr,
                                  bool host_sync_only = false)
{
    return ml_deploy_shadow_step_raw(comm, region_id, keys, n_local, window_dt, current_topo_epoch,
                                     static_cast<const void *>(fg_exec), host_sync_only);
}

inline bool ml_deploy_begin_window(int region_id, uint64_t txn_id, const MlParticleKey *keys, int n_local,
                                   double window_dt, int multi_step, uint64_t current_topo_epoch,
                                   const Kokkos::DefaultExecutionSpace *fg_exec = nullptr,
                                   bool host_sync_only = false)
{
    return ml_deploy_begin_window_raw(region_id, txn_id, keys, n_local, window_dt, multi_step,
                                      current_topo_epoch, static_cast<const void *>(fg_exec), host_sync_only);
}
#endif

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
/* Epoch 2 standalone 5-scenario multi-rank transaction verification suite (CPU & CUDA/HIP). */
bool ml_deploy_self_test_all(MPI_Comm comm);
#endif

#endif /* ML_NEURAL_POTENTIAL */

#endif /* GIZMO_ML_DEPLOY_ENGINE_H */
