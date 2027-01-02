#ifndef GIZMO_ML_ENGINE_SCHEMA_DAG_H
#define GIZMO_ML_ENGINE_SCHEMA_DAG_H

/* ============================================================================
 * Schema-Sized Idle-GPU Engine 1 Backend (ml_schema + ml_freeze)
 *
 * Architectural contract (integrated directly into Engine 1's ONE existing
 * FREEZE -> TRAIN -> VALIDATE -> PUBLISH DAG; zero second scheduler):
 *  1. Arbitrary-dimension schema-backed operators (H >= max(D_in, D_out),
 *     N_aux_all unlimited) via ml_schema::Shape / Layout / math::* +
 *     ml_freeze detached GPU FREEZE.
 *  2. Separated Global Shape Ladder (MPI_Allreduce(MAX) over S_loc in
 *     {0=full, 1=half_rows, 2=min_H, 3=defer}) vs Rank-Local Backing
 *     Placement (device vs host-pinned staging never mutates shape_hash).
 *  3. Isolated MPI_Comm_dup sample transport on main thread only, plain-malloc
 *     MPI buffers (100% Kokkos-portable), owner-local device gather bypass,
 *     1-bit kind-separated global-slot live-tag bitset, double-buffered
 *     generation-stamped Kokkos freeze_dev_stage[0..1] + fixed R_ev=16 event
 *     ring + depth-16 FIFO + starvation-free sealing swap fence.
 *  4. Dedicated ml_engine_finalize_transport() before ml_engine_finalize()
 *     (main.cc) and collective-free ml_engine_transport_retain_local() inside
 *     gizmo_clean_exit() (run.cc) before gizmo_kokkos_finalize().
 *  5. Snapshot-subtract every-step attrition piggyback (run.cc & Hermite
 *     gravtree.cc), owner-staged COLLECTING_TRAIN, window-wide dti_max
 *     coarse-bin-safe split_tick advance, and exact Case 1/2/3 integer
 *     split_tick restart reconciliation after readjust_timebase().
 *  6. Unified ml_engine_collective_publish() with ZERO Adam-moment broadcast,
 *     owner-change keep_adam=false reset, and checksummed companion v3 sidecar.
 * ============================================================================ */

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>

#ifdef ML_NEURAL_POTENTIAL
#include <mpi.h>
#include <vector>
#include <string>
#include "ml_backend.h"
#include "ml_engine_schema.h"
#include "ml_engine_freeze.h"

namespace ml_schema_dag {

constexpr int ML_SCHEMA_MAX_OPS               = 12;
constexpr int ML_SCHEMA_MAX_SLOTS_PER_OP      = 6;
constexpr int ML_SCHEMA_MAX_SLOTS_TOTAL       = 48; /* shared schema registry capacity (whole-state + cooling + gravity ops) */
constexpr int ML_SCHEMA_ATTR_WORDS            = 2 * ML_SCHEMA_MAX_SLOTS_TOTAL; /* per-slot [mixed_excl, offered_pop] */
constexpr int ML_SCHEMA_MAX_RETIRED_BACKINGS  = 2;  /* hard cap on retired SchemaArenaBackings */
constexpr int ML_SCHEMA_MAX_RETIRED_EPOCHS    = 2;  /* hard cap on retired transport epochs */
constexpr int ML_SCHEMA_RING_EVENTS_PER_SLOT  = 16; /* R_ev = 16 -> max 16*16 = 256 events total */
constexpr int ML_SCHEMA_FIFO_DEPTH            = 16; /* matches R_ev = 16 */
constexpr int ML_SCHEMA_MAX_STRATA            = 64;
constexpr int ML_SCHEMA_DEFAULT_GAP_STEPS     = 4;  /* dimensionless gap_steps = 4 */
constexpr int ML_SCHEMA_MIN_HOLDOUT_STRATUM   = 8;
constexpr int ML_SCHEMA_EOF_HEADER_BYTES      = 32; /* dedicated immutable 32-byte EOF header */
constexpr int ML_SCHEMA_PUBLISHED_RING        = 3;  /* triple-buffered published[0..2] */

enum class ShapeLadderLevel : int {
    Full     = 0,
    HalfRows = 1,
    MinWidth = 2,
    Defer    = 3
};

enum class HoldoutMode : uint32_t {
    LineageHash   = 0,
    TemporalBlock = 1
};

enum class FreezeSubstate : int {
    Idle         = 0,
    Begin        = 1,
    EnqueuePass  = 2,
    SplitTH      = 3,
    ReceiptD2H   = 4,
    Adopt        = 5
};

enum class RestartCase : int {
    None            = 0,
    UnchangedTime   = 1,
    Pow2Shift       = 2,
    ColdStart       = 3
};

/* Separated Shared Semantic Identity (rank-invariant) vs Receiver-Local Backing Identity */
struct SharedSemanticIdentity {
    uint64_t operator_id         = 0;
    uint64_t slot                = 0;
    uint64_t logical_shape_epoch = 0;
    uint64_t model_generation    = 0;
    uint64_t content_hash        = 0;
    uint32_t hash_version        = 3;
    uint64_t shape_hash          = 0;
};

struct LocalBackingIdentity {
    uint64_t resource_generation = 0;
    uint64_t buffer_generation   = 0;
    int      published_ring_idx  = -1;
};

/* Reader lease binding a foreground consumer to an exact published ring slot & backing */
struct SchemaModelLease {
    int                    op_id      = -1;
    int                    slot_id    = -1;
    SharedSemanticIdentity semantic{};
    LocalBackingIdentity   local{};
    ml_schema::ShapeView   shape{};
    const double          *d_params   = nullptr;
    const double          *d_aux      = nullptr;
    const double          *d_lower    = nullptr;
    const double          *d_upper    = nullptr;
    const double          *d_frame    = nullptr;
    const ml_schema::Layer *d_layers  = nullptr;
    const ml_schema::ModelHeader *d_header = nullptr;
    bool                   standardize_outputs = false;
    uint64_t               std_aux_offset = 0;
    bool                   host_pinned_backing = false;
    bool                   valid      = false;
    uint64_t               lease_token = 0;
};

/* Aggregate multi-owner peak memory breakdown (all spaces counted independently) */
struct AggregatePeakMemory {
    uint64_t device_bytes = 0;
    uint64_t pinned_bytes = 0;
    uint64_t host_bytes   = 0;
    uint64_t cpu_bytes    = 0;
};

/* Configuration for registering a schema-backed Engine 1 operator */
struct SchemaOpSpec {
    char                     name[32]{};
    ml_schema::ShapeSpec     shape_spec{};
    std::vector<ml_schema::LayerSpec> layers;
    uint64_t                 n_global_target   = 4096;
    uint64_t                 frame_values      = 16;
    int                      n_slots           = 1;
    int                      n_strata          = 16;
    int                      topology_invariant = 1;
    double                   priority          = 6.0;
    double                   holdout_fraction  = 0.20;
    double                   learning_rate     = 0.005;
    double                   weight_decay      = 1.0e-4;
    double                   grad_clip_norm    = 10.0;
    double                   huber_delta       = 1.0;
    ml_schema::math::Optimizer optimizer       = ml_schema::math::Optimizer::Adam;
    double                   gate_tol_med      = 0.05;
    double                   gate_tol_p95      = 0.15;
    double                   gate_tol_max      = 0.50;
    double                   min_samples_per_param = 0.0; /* 0 = check holdout count only */
    uint64_t                 external_device_mirror_bytes = 0; /* e.g. CHIMES mirror */
    bool                     standardize_outputs = false; /* per-output (mean, std, active) in extra_auxiliary; physical decode in val/eval */
};

/* Canonical sample row metadata (superset carrying ti_begin, dti, weight for FrozenRule v2) */
struct SampleRowMeta {
    ml_freeze::ObservationIdentity observation{};
    ml_freeze::GroupIdentity       group{};
    uint64_t                       route    = 0;
    uint64_t                       ti_begin = 0;
    uint64_t                       dti      = 0;
    double                         weight   = 1.0;
    uint32_t                       flags    = 0; /* ml_freeze::Eligible etc. */
};

/* Scorecard telemetry surfaced in ml_engine_finalize() & Law 5 reports */
struct SchemaEngineStats {
    int       shape_ladder_level   = 0;
    int       host_pinned_ranks    = 0;
    long long arena_deferred       = 0;
    long long retire_table_defers  = 0;
    long long stage_drops          = 0;
    long long send_drops           = 0;
    long long digest_mismatch      = 0;
    long long strata_uncert_gt_n   = 0;
    uint32_t  holdout_mode         = 0; /* 0=LineageHash, 1=TemporalBlock */
    long long freeze_passes_run    = 0;
    long long freeze_attempts_ok   = 0;
    long long freeze_attempts_fail = 0;
    long long train_steps_done     = 0;
    long long val_attempts_pass    = 0;
    long long val_attempts_fail    = 0;
    long long pub_committed        = 0;
    long long pub_rejected         = 0;
    long long split_tick_advances  = 0;
    long long remote_rows_ingested = 0;
    long long context_mismatch_drops = 0;
    long long strata_holdout[ML_SCHEMA_MAX_STRATA]{};
};

/* Companion checkpoint sidecar state for exact integer split_tick restart reconciliation */
struct SidecarSlotState {
    char     op_name[32]{};
    int32_t  slot_id               = 0;
    int32_t  owner_rank            = 0;
    uint32_t holdout_mode          = 0; /* 0=LineageHash, 1=TemporalBlock */
    uint32_t collecting_train      = 0;
    uint32_t has_split_tick        = 0;
    uint32_t reserved_pad          = 0;
    uint64_t split_tick            = 0;
    uint64_t gap_steps             = ML_SCHEMA_DEFAULT_GAP_STEPS;
    uint64_t durable_attempt_watermark = 0;
    uint64_t sim_incarnation       = 1;
    uint64_t sampling_epoch        = 1;
    uint64_t rule_generation       = 1;
    uint64_t logical_shape_epoch   = 1;
    uint64_t shape_hash            = 0;
    uint64_t model_generation      = 0;
    uint64_t last_committed_token  = 0;
    uint64_t published_cert_mask   = 0;
    double   split_time            = 0.0;
    double   time_begin            = 0.0;
    double   timebase_interval     = 0.0;
    double   cum_mixed_excl        = 0.0;
    double   cum_offered_pop       = 0.0;
    uint64_t validation_policy_hash = 0;
};

/* Exact Case 1 / Case 2 / Case 3 integer split_tick reconciliation result */
struct SplitTickReconcileOut {
    RestartCase rcase          = RestartCase::ColdStart;
    uint64_t    prev_split_tick = 0;
    bool        collecting_train = false;
    bool        cold_start_epoch = false;
};

/* Pure deterministic Case 1/2/3 split_tick reconciler (host-testable + called in ml_engine_init_runtime) */
SplitTickReconcileOut reconcile_split_tick_on_restart(
    const SidecarSlotState &saved,
    double cur_time_begin,
    double cur_timebase_interval,
    uint64_t cur_ti_current,
    int comoving_integration_on,
    uint64_t cur_sim_incarnation);

/* Pure deterministic FrozenRule v2 split_tick successor check (host-side valid_successor) */
bool valid_temporal_split_successor(uint64_t prev_split_tick, uint64_t next_split_tick);

/* Pure deterministic TemporalBlock row classification (overflow-checked)
 * Returns: 0 = Ineligible, 1 = Train, 2 = Holdout. */
int classify_temporal_block_row(uint64_t ti_begin, uint64_t dti,
                                uint64_t split_tick, uint64_t gap_steps);

/* Pure deterministic window-wide coarse-bin-safe split_tick advance gate */
bool should_advance_split_tick(bool all_train_strata_certified,
                               int highest_occupied_timebin,
                               uint64_t window_dti_max,
                               uint64_t split_tick,
                               uint64_t gap_steps,
                               uint64_t cur_ti_current);

/* Pure deterministic 1-bit kind-separated tag packer & validator */
bool compute_tag_packing(int tag_ub, int max_slots, int min_e_mod, int min_b_mod,
                         int &out_b_mod, int &out_e_mod);
int pack_transport_tag(int kind_bit, int gslot, uint64_t batch_seq, uint64_t epoch_tag,
                       int b_mod, int e_mod);

/* ---- Registration & Lifecycle ---- */
int  register_schema_operator(const SchemaOpSpec &spec, MPI_Comm comm);
int  num_schema_operators(void);
int  total_schema_slots(void);
bool get_schema_op_shape(int op_id, ml_schema::ShapeView &out);
int  get_schema_slot_owner(int op_id, int slot_id);
bool set_schema_slot_owner(int op_id, int slot_id, int owner_rank);

/* Collective transport + arena init (called from ml_engine_init_runtime AFTER readjust_timebase) */
bool init_runtime_collective(MPI_Comm world_comm, int legacy_n_ops,
                             double cur_time_begin, double cur_timebase_interval,
                             uint64_t cur_ti_current, int comoving_integration_on);

/* Process-exit transport drain (called from main.cc BEFORE ml_engine_finalize) */
void finalize_transport_collective(MPI_Comm world_comm, bool local_unsafe);

/* Strictly local, collective-free transport teardown (called from run.cc gizmo_clean_exit) */
void transport_retain_local(void);

/* Release all Kokkos-owned schema device/pinned pools (called from ml_engine_release_device_pools) */
void release_device_pools(void);

/* Assert/query zero live MPI transport requests before self-test re-registration */
bool has_live_transport_requests(void);

/* Full reset (only after finalize_transport_collective or when no live transport requests exist) */
void reset_all_for_test(void);

/* ---- Asynchronous Sample Submission & Idle Progress ---- */
/* Submit a batch of observations on any rank:
 * - If ThisTask == owner_rank: gathers directly into freeze_dev_stage[fill_idx] on producer exec
 *   (zero MPI self-send, zero self-credit!).
 * - If ThisTask != owner_rank: enqueues into plain-malloc sender buffer to answer owner credits
 *   asynchronously on main-thread idle progress. */
bool submit_samples(int op_id, int slot_id,
                    const double *values_host_or_dev, bool values_on_device,
                    const SampleRowMeta *meta_host, uint64_t n_rows,
                    uint64_t n_active_local, uint64_t topology_epoch,
                    const void *prod_exec_space = nullptr);

/* Zero-CPU-copy device-resident sample submission:
 * - On owner_rank (when !collecting_train and !host_pinned): gathers directly on prod_exec
 *   into freeze_dev_stage[fill_idx] with ZERO host copies or host loops.
 * - On non-owner ranks (or collecting_train/host_pinned): async pinned D2H without fencing. */
bool submit_samples_device(int op_id, int slot_id,
                           const double *d_values,
                           const ml_freeze::RowMeta *d_fmeta,
                           uint64_t n_rows,
                           uint64_t n_active_local,
                           uint64_t topology_epoch,
                           const void *prod_exec_space = nullptr);

/* Non-blocking main-thread MPI + FIFO event progress (called inside Engine 1 idle polls) */
bool has_transport_work(void);
void progress_transport_and_staging(bool allow_new_staging = true);

/* ---- Every-Step Attrition Piggyback ---- */
void record_attrition_local(int gslot, long long mixed_excl_delta, long long offered_pop_delta);
void attrition_snapshot_non_hermite(long long out_delta[ML_SCHEMA_ATTR_WORDS]);
void attrition_commit_non_hermite(const long long glob_delta[ML_SCHEMA_ATTR_WORDS]);
void attrition_snapshot_hermite(long long out_delta[ML_SCHEMA_ATTR_WORDS]);
void attrition_stash_hermite(const long long glob_delta[ML_SCHEMA_ATTR_WORDS]);
void attrition_consume_hermite(void);
void note_step_timebin(int highest_occupied_timebin, uint64_t cur_ti_current, double cur_time);

/* Unified Engine 1 admission candidate for schema slots (evaluated alongside legacy slots) */
struct SchemaDispatchCandidate {
    bool   ready        = false;
    bool   can_launch   = false;
    int    gslot        = -1;
    int    stage        = -1;
    int    q_steps      = 1;
    double score        = -1.0e30;
    double est_ms       = 0.0;
};

/* Per-output physical validation gate descriptor for strata_comp_gate:
 *   - Decodes pred & tgt via (asinh_s > 0) ? asinh_s * sinh(clamp(v*scale,-8,8)) : v*scale
 *   - Computes per-stratum physical RMS, |mean bias|, max |err|, target RMS (c_tgt_rms),
 *     and optional baseline input-level mean (mean_lvl when level_in_col >= 0, else 1.0)
 *   - Checks c_rms <= eff_rms, c_bias <= eff_bias, and (tol_max <= 0 || c_max <= tol_max),
 *     where eff_rms  = (tol_rms_r  > 0) ? min(tol_rms,  tol_rms_r *c_tgt_rms + tol_rms_f *mean_lvl) : tol_rms
 *           eff_bias = (tol_bias_r > 0) ? min(tol_bias, tol_bias_r*c_tgt_rms + tol_bias_f*mean_lvl) : tol_bias */
struct OutputGateSpec {
    double  scale          = 1.0;
    double  asinh_s        = 0.0;
    double  tol_rms        = 0.0;
    double  tol_rms_r      = 0.0;
    double  tol_rms_f      = 0.0;
    double  tol_bias       = 0.0;
    double  tol_bias_r     = 0.0;
    double  tol_bias_f     = 0.0;
    double  tol_max        = 0.0;
    int32_t level_in_col   = -1;
    double  level_in_half  = 0.0;
    double  level_in_mid   = 0.0;
    double  level_min      = 1.0e-4;
    int32_t slope_in_col   = -1;
    double  tol_slope      = 0.0;
    double  slope_min_var  = 1.0e-4;
    double  loss_weight    = 1.0;
    int32_t err_log_scale_col = -1;
};

/* ---- ONE-DAG Integration Hooks (called from ml_engine.cc's DAG scheduler) ---- */
void set_slot_encoding_context(int op_id, int slot_id, uint64_t context_hash);
void set_slot_output_gates(int op_id, int slot_id,
                           const OutputGateSpec *gates,
                           size_t n_out);
bool trigger_freeze_attempt(int op_id, int slot_id, int total_train_steps,
                            uint64_t topology_epoch, bool warm_start,
                            uint64_t custom_req_tok = 0ULL);
bool slot_has_pending_work(int op_id, int slot_id);
void cancel_slot_attempt(int op_id, int slot_id);
bool get_slot_published_info(int op_id, int slot_id,
                             uint64_t &out_gen, uint64_t &out_cert_mask, uint64_t &out_req_tok,
                             uint64_t *out_ctx_hash = nullptr);
uint64_t max_committed_request_token(void);
bool has_runnable_work(void);
bool any_slot_quarantined(void);
void mark_slot_quarantined(int gslot);
SchemaDispatchCandidate eval_best_candidate(bool check_budget, double q_budget_ms, double q_hard_ms,
                                            bool long_idle_host_phase = false);
void age_ready_slots(void);
void report_quantum_latency_ms(int gslot, int stage, int steps_done, double gpu_ms);
bool poll_inflight(bool bg_stream_idle);
bool dispatch_one_quantum(int target_gslot, int max_train_steps, bool sync_now,
                          void *bg_exec_ptr, GizmoGpuEvent *start_ev, GizmoGpuEvent *end_ev,
                          bool &out_entered_quarantine, int &out_quar_gslot, int &out_quar_stage,
                          int *out_dispatched_stage = nullptr, int *out_dispatched_steps = nullptr);
bool quarantine_recovery_ready(bool bg_stream_idle);
void quarantine_recover_complete(void);

/* Unified collective publish integration (called inside ml_engine_collective_publish) */
bool has_staged_publish(void);
int  collective_publish_schema_slots(MPI_Comm comm, uint64_t current_topology_epoch,
                                     bool owner_digest_ok, const void *bg_exec_ptr = nullptr);

/* ---- Inference Lease & Batched Device Evaluation ---- */
bool acquire_lease(int op_id, int slot_id, SchemaModelLease &out_lease);
bool release_lease(SchemaModelLease &lease, const void *fg_exec_space = nullptr);
bool eval_batch_device(const SchemaModelLease &lease,
                       const double *d_inputs, double *d_outputs, uint8_t *d_ood_ok,
                       uint64_t n_queries, double ood_pad_frac = 0.0,
                       const void *fg_exec_space = nullptr);

/* Batched GPU evaluation for Head::Potential returning physical (Phi, -grad Phi).
 * d_phi may be nullptr when only acceleration (-grad Phi) is needed.
 * d_neg_grad receives [n_queries * derivative_inputs] physical -dPhi/dx_r values. */
bool eval_potential_batch_device(const SchemaModelLease &lease,
                                 const double *d_inputs,
                                 double *d_phi,
                                 double *d_neg_grad,
                                 uint8_t *d_ood_ok,
                                 uint64_t n_queries,
                                 double ood_pad_frac = 0.0,
                                 const void *fg_exec_space = nullptr);

/* ---- Companion v3 Checkpoint Sidecar & Stats ---- */
bool save_v3_and_sidecar(FILE *fd);
bool load_v3_and_sidecar_staged(FILE *fd, bool saw_eof = false);
bool after_restart_read_collective(MPI_Comm comm);
void get_stats(SchemaEngineStats &out);
void print_summary_rank0(MPI_Comm comm);

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
/* Deterministic FIFO & partial-rank publication failure injection hooks */
void test_set_inject_fifo_order(int gslot, int mode);
void test_set_inject_pub_upload_fail(int gslot, int fail_rank);
/* 2CPU + 2CUDA schema DAG self-test suite */
bool self_test_phase41_all(MPI_Comm comm);
#endif

} /* namespace ml_schema_dag */

/* Public C-linkage / global Engine 1 lifecycle hooks called from core/{main,run}.cc */
void ml_engine_finalize_transport(void);
void ml_engine_transport_retain_local(void);
void ml_engine_schema_attrition_snapshot_non_hermite(long long out_delta[ml_schema_dag::ML_SCHEMA_ATTR_WORDS]);
void ml_engine_schema_attrition_commit_non_hermite(const long long glob_delta[ml_schema_dag::ML_SCHEMA_ATTR_WORDS]);
void ml_engine_schema_note_step_timebin(int highest_occupied_timebin, uint64_t cur_ti_current, double cur_time);

#endif /* ML_NEURAL_POTENTIAL */
#endif /* GIZMO_ML_ENGINE_SCHEMA_DAG_H */
