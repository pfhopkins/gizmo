/* ============================================================================
 * Schema-Sized Idle-GPU Engine 1 Backend (`src/ml/ml_engine_schema_dag.cc`):
 * Unified Kokkos/MPI asynchronous staging, FrozenRule v2 freezing, training,
 * per-stratum componentwise validation, and triple-buffered collective publish.
 * ============================================================================ */

#include <Kokkos_Core.hpp>
#ifndef GIZMO_ML_STANDALONE_TEST
#include "../declarations/allvars.h"
#include "../core/proto.h"
#endif
#include "../declarations/gpu_dispatch_templates.h"
#include "ml_engine_schema_dag.h"
#include "ml_engine.h"

#ifdef ML_NEURAL_POTENTIAL

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>
#include <utility>

namespace ml_schema_dag {

using ExecSpace = Kokkos::DefaultExecutionSpace;
using HostSpace = Kokkos::HostSpace;
#if defined(GIZMO_KOKKOS_PINNED_HOST_SPACE)
using PinnedSpace = GIZMO_KOKKOS_PINNED_HOST_SPACE;
#elif defined(KOKKOS_ENABLE_CUDA)
using PinnedSpace = Kokkos::CudaHostPinnedSpace;
#elif defined(KOKKOS_ENABLE_HIP)
using PinnedSpace = Kokkos::HIPHostPinnedSpace;
#else
using PinnedSpace = Kokkos::HostSpace;
#endif

namespace {

/* ---- Wire & Credit Plain-POD Formats (plain malloc / MPI_Alloc_mem ONLY) ---- */
struct CreditMsg {
    uint64_t epoch_tag;
    uint64_t batch_seq;
    uint64_t max_rows;
    uint64_t slot_and_flags; /* low 16 bits: gslot, bit 16..31: pool_idx */
};
static_assert(sizeof(CreditMsg) == 32, "CreditMsg must be 32 bytes");

struct DataWireHeader {
    uint64_t magic_kind; /* 0x4D4C534441544131ULL = data, 0x4D4C53454F463030ULL = 0-row EOF */
    uint64_t epoch_tag;
    uint64_t batch_seq;
    uint64_t n_rows_and_flags; /* low 32 bits: n_rows; high 32 bits: flags */
};
static_assert(sizeof(DataWireHeader) == ML_SCHEMA_EOF_HEADER_BYTES,
              "DataWireHeader must equal ML_SCHEMA_EOF_HEADER_BYTES (32)");

constexpr uint64_t kWireMagicData = 0x4D4C534441544131ULL;
constexpr uint64_t kWireMagicEof  = 0x4D4C53454F463030ULL;

constexpr bool kExecIsDevice = !std::is_same<typename ExecSpace::memory_space, Kokkos::HostSpace>::value;

/* Validation receipt copied once D2H from GPU VALIDATE stage; carries compact first-failure fields
 * for rate-limited owning-rank failure logging. */
struct ValidationReceipt {
    ml_schema::math::ValidationStatistics stats{};
    uint64_t cert_mask = 0;
    uint32_t ok        = 0;
    uint32_t nonfinite = 0;
    uint32_t fail_stratum = 0;
    uint32_t fail_comp    = 0;
    /* 0=none, 1=rms, 2=bias, 3=max, 4=slope_cnt, 5=slope_var, 6=slope, 7=vec_rms, 8=no_strata_cnt, 9=nonfin_or_fault, 10=glob_med, 11=glob_p95, 12=glob_max */
    uint32_t fail_kind    = 0;
    uint32_t fail_pad     = 0;
    double   fail_val     = 0.0;
    double   fail_lim     = 0.0;
    uint64_t stratum_hold_cnt[ML_SCHEMA_MAX_STRATA]{};
};
static_assert(sizeof(ValidationReceipt) <= 704, "ValidationReceipt must stay <= 704 bytes");

static long long g_val_fail_log_cnt = 0;
static long long g_val_pass_log_cnt = 0;

/* SplitTH receipt copied once D2H from GPU SPLIT_TH stage */
struct SplitTHReceipt {
    uint64_t n_train   = 0;
    uint64_t n_hold    = 0;
    uint32_t bad_wt    = 0;
    uint32_t pad       = 0;
    double   w_sum     = 0.0;
    uint64_t stratum_train_cnt[ML_SCHEMA_MAX_STRATA]{};
    uint64_t stratum_hold_cnt[ML_SCHEMA_MAX_STRATA]{};
};

/* ---- Aligned Arena Backing with <= 2 Retired Generations Cap ---- */
struct SchemaArenaBacking {
    uint64_t resource_generation = 0;
    uint64_t buffer_generation   = 0;
    bool     host_pinned         = false;
    size_t   arena_bytes         = 0;
    size_t   aux_bytes           = 0;
    uint64_t freeze_cols         = 0; /* exact sv.sample_stride (native FrozenRule v2 RowMeta carries ti_begin/dti/weight!) */
    uint64_t pub_wire_doubles    = 0;

    Kokkos::View<unsigned char*, ExecSpace>   dev_arena;
    Kokkos::View<unsigned char*, PinnedSpace> pin_arena;
    Kokkos::View<unsigned char*, ExecSpace>   dev_aux;
    Kokkos::View<unsigned char*, PinnedSpace> pin_aux;

    /* ml_freeze persistent device/pinned authorities, pool controls, retained A/B payloads & pinned staging */
    ml_freeze::Workspace                         freeze_ws{};
    Kokkos::View<ml_freeze::Control*, ExecSpace> dev_authority;
    Kokkos::View<ml_freeze::Control*, PinnedSpace> pin_authority_back;
    Kokkos::View<ml_freeze::PoolControl*, ExecSpace> dev_pool_ctrl;
    Kokkos::View<ml_freeze::PoolControl*, PinnedSpace> pin_pool_ctrl_back;
    Kokkos::View<double*, ExecSpace>             dev_retained_vals[2];
    Kokkos::View<double*, PinnedSpace>           pin_retained_vals[2];

    Kokkos::View<ml_freeze::Control*, PinnedSpace>        pin_authority_stage;
    Kokkos::View<ml_freeze::PoolControl*, PinnedSpace>    pin_pool_ctrl_stage;
    Kokkos::View<ml_freeze::PoolDescriptor*, PinnedSpace> pin_pool_desc_stage;
    Kokkos::View<ml_freeze::CatalogEntry*, PinnedSpace>   pin_catalog_stage;
    Kokkos::View<ml_freeze::Count*, PinnedSpace>          pin_catalog_words_stage;
    Kokkos::View<ml_freeze::Completion*, PinnedSpace>     pin_completion;

    /* GPU SPLIT_TH / TRAIN / VALIDATE / PUBLISH persistent device + pinned receipt buffers */
    Kokkos::View<SplitTHReceipt*, ExecSpace>     dev_split_rcpt;
    Kokkos::View<SplitTHReceipt*, PinnedSpace>   pin_split_rcpt;
    Kokkos::View<uint32_t*, ExecSpace>           dev_train_fault;
    Kokkos::View<uint32_t*, PinnedSpace>         pin_train_fault;
    Kokkos::View<double*, ExecSpace>             dev_w_sum;
    Kokkos::View<double*, ExecSpace>             dev_st_err_sq;
    Kokkos::View<double*, ExecSpace>             dev_st_comp_se;
    Kokkos::View<double*, ExecSpace>             dev_st_comp_bias;
    Kokkos::View<double*, ExecSpace>             dev_st_comp_max;
    Kokkos::View<double*, ExecSpace>             dev_st_comp_tgt2;
    Kokkos::View<double*, ExecSpace>             dev_st_comp_lvl;
    Kokkos::View<double*, ExecSpace>             dev_st_comp_x;
    Kokkos::View<double*, ExecSpace>             dev_st_comp_x2;
    Kokkos::View<double*, ExecSpace>             dev_st_comp_ex;
    Kokkos::View<OutputGateSpec*, ExecSpace>     dev_out_gates;
    Kokkos::View<OutputGateSpec*, PinnedSpace>   pin_out_gates;
    Kokkos::View<uint64_t*, ExecSpace>           dev_st_cnt;
    Kokkos::View<ValidationReceipt*, ExecSpace>  dev_val_rcpt;
    Kokkos::View<ValidationReceipt*, PinnedSpace> pin_val_rcpt;
    Kokkos::View<uint64_t*, ExecSpace>           dev_tape_offsets;
    Kokkos::View<double*, PinnedSpace>           pin_pub_wire;
    Kokkos::View<double*, PinnedSpace>           pin_pub_recv;
    Kokkos::View<ml_schema::ModelHeader*, PinnedSpace> pin_pub_hdr;
    Kokkos::View<double*, PinnedSpace>           pin_enq_vals;
    Kokkos::View<ml_freeze::RowMeta*, PinnedSpace> pin_enq_fmeta;

    ml_schema::Layout    layout{};
    ml_freeze::AuxLayout aux_layout{};
    int                  active_readers = 0;
    bool                 retired        = false;

    void *arena_ptr(void) const {
        return host_pinned ? static_cast<void *>(pin_arena.data())
                           : static_cast<void *>(dev_arena.data());
    }
    void *aux_ptr(void) const {
        return host_pinned ? static_cast<void *>(pin_aux.data())
                           : static_cast<void *>(dev_aux.data());
    }
    ml_freeze::Control *authority_ptr(void) const {
        return host_pinned ? pin_authority_back.data() : dev_authority.data();
    }
    ml_freeze::PoolControl *pool_ctrl_ptr(void) const {
        return host_pinned ? pin_pool_ctrl_back.data() : dev_pool_ctrl.data();
    }
    double *retained_vals_ptr(int ab) const {
        return host_pinned ? pin_retained_vals[ab].data() : dev_retained_vals[ab].data();
    }
    void release_views(void) {
        dev_arena = Kokkos::View<unsigned char*, ExecSpace>();
        pin_arena = Kokkos::View<unsigned char*, PinnedSpace>();
        dev_aux   = Kokkos::View<unsigned char*, ExecSpace>();
        pin_aux   = Kokkos::View<unsigned char*, PinnedSpace>();
        dev_authority      = Kokkos::View<ml_freeze::Control*, ExecSpace>();
        pin_authority_back = Kokkos::View<ml_freeze::Control*, PinnedSpace>();
        dev_pool_ctrl      = Kokkos::View<ml_freeze::PoolControl*, ExecSpace>();
        pin_pool_ctrl_back = Kokkos::View<ml_freeze::PoolControl*, PinnedSpace>();
        for(int ab = 0; ab < 2; ab++) {
            dev_retained_vals[ab] = Kokkos::View<double*, ExecSpace>();
            pin_retained_vals[ab] = Kokkos::View<double*, PinnedSpace>();
        }
        pin_authority_stage     = Kokkos::View<ml_freeze::Control*, PinnedSpace>();
        pin_pool_ctrl_stage     = Kokkos::View<ml_freeze::PoolControl*, PinnedSpace>();
        pin_pool_desc_stage     = Kokkos::View<ml_freeze::PoolDescriptor*, PinnedSpace>();
        pin_catalog_stage       = Kokkos::View<ml_freeze::CatalogEntry*, PinnedSpace>();
        pin_catalog_words_stage = Kokkos::View<ml_freeze::Count*, PinnedSpace>();
        pin_completion          = Kokkos::View<ml_freeze::Completion*, PinnedSpace>();
        dev_split_rcpt          = Kokkos::View<SplitTHReceipt*, ExecSpace>();
        pin_split_rcpt          = Kokkos::View<SplitTHReceipt*, PinnedSpace>();
        dev_train_fault         = Kokkos::View<uint32_t*, ExecSpace>();
        pin_train_fault         = Kokkos::View<uint32_t*, PinnedSpace>();
        dev_w_sum               = Kokkos::View<double*, ExecSpace>();
        dev_st_err_sq           = Kokkos::View<double*, ExecSpace>();
        dev_st_comp_se          = Kokkos::View<double*, ExecSpace>();
        dev_st_comp_bias        = Kokkos::View<double*, ExecSpace>();
        dev_st_comp_max         = Kokkos::View<double*, ExecSpace>();
        dev_st_comp_tgt2        = Kokkos::View<double*, ExecSpace>();
        dev_st_comp_lvl         = Kokkos::View<double*, ExecSpace>();
        dev_st_comp_x           = Kokkos::View<double*, ExecSpace>();
        dev_st_comp_x2          = Kokkos::View<double*, ExecSpace>();
        dev_st_comp_ex          = Kokkos::View<double*, ExecSpace>();
        dev_out_gates           = Kokkos::View<OutputGateSpec*, ExecSpace>();
        pin_out_gates           = Kokkos::View<OutputGateSpec*, PinnedSpace>();
        dev_st_cnt              = Kokkos::View<uint64_t*, ExecSpace>();
        dev_val_rcpt            = Kokkos::View<ValidationReceipt*, ExecSpace>();
        pin_val_rcpt            = Kokkos::View<ValidationReceipt*, PinnedSpace>();
        dev_tape_offsets        = Kokkos::View<uint64_t*, ExecSpace>();
        pin_pub_wire            = Kokkos::View<double*, PinnedSpace>();
        pin_pub_recv            = Kokkos::View<double*, PinnedSpace>();
        pin_pub_hdr             = Kokkos::View<ml_schema::ModelHeader*, PinnedSpace>();
        pin_enq_vals            = Kokkos::View<double*, PinnedSpace>();
        pin_enq_fmeta           = Kokkos::View<ml_freeze::RowMeta*, PinnedSpace>();
        freeze_ws   = ml_freeze::Workspace{};
        arena_bytes = 0;
        aux_bytes   = 0;
    }
};

/* ---- Per-Slot Double-Buffered Kokkos freeze_dev_stage[0..1] + R_ev=16 Ring ---- */
struct FifoEntry {
    uint64_t offset            = 0;
    uint64_t n_rows            = 0;
    uint64_t buffer_generation = 0;
    int      event_idx         = -1;
    int      source_kind       = 0; /* 0=owner_local, 1=recv_pool, 2=collecting_train */
    int      recv_pool_idx     = -1;
};

struct StageBuffer {
    uint64_t capacity            = 0;
    uint64_t stride              = 0; /* sample_stride */
    uint64_t freeze_cols         = 0; /* exact sample_stride (FrozenRule v2 SSOT) */
    uint64_t reserved            = 0;
    uint64_t committed_rows      = 0;
    uint64_t buffer_generation   = 1;
    uint64_t source_generation   = 1;
    uint64_t pool_rule_gen       = 0;
    uint64_t pool_sampling_epoch = 0;
    uint64_t pool_context_hash   = 0;
    bool     host_pinned         = false;

    Kokkos::View<double*, ExecSpace>               dev_vals;
    Kokkos::View<double*, PinnedSpace>             pin_vals;
    Kokkos::View<ml_freeze::RowMeta*, ExecSpace>   dev_fmeta;
    Kokkos::View<ml_freeze::RowMeta*, PinnedSpace> pin_fmeta;

    FifoEntry fifo[ML_SCHEMA_FIFO_DEPTH]{};
    int       fifo_head  = 0;
    int       fifo_count = 0;

    double *vals_ptr(void) const {
        return host_pinned ? pin_vals.data() : dev_vals.data();
    }
    ml_freeze::RowMeta *fmeta_ptr(void) const {
        return host_pinned ? pin_fmeta.data() : dev_fmeta.data();
    }
    void release(void) {
        dev_vals  = Kokkos::View<double*, ExecSpace>();
        pin_vals  = Kokkos::View<double*, PinnedSpace>();
        dev_fmeta = Kokkos::View<ml_freeze::RowMeta*, ExecSpace>();
        pin_fmeta = Kokkos::View<ml_freeze::RowMeta*, PinnedSpace>();
        capacity = stride = freeze_cols = reserved = committed_rows = 0;
        pool_rule_gen = pool_sampling_epoch = pool_context_hash = 0;
        fifo_head = fifo_count = 0;
    }
};

/* ---- Plain-malloc Async Sample Transport Slots (ZERO Kokkos/CUDA registration) ---- */
struct OwnerRecvPool {
    void        *buf       = nullptr; /* plain malloc */
    size_t       cap_bytes = 0;
    bool         in_use    = false;
    bool         h2d_busy  = false;
    int          n_posted  = 0;
    std::vector<MPI_Request> credit_reqs;
    std::vector<MPI_Request> recv_reqs;
    std::vector<int>         peer_ranks;
    std::vector<int>         credit_tags;
    std::vector<int>         data_tags;
    std::vector<CreditMsg>   credit_msgs;
    std::vector<uint8_t>     credited; /* 1 the instant matching credit Isend is posted */
    std::vector<uint8_t>     reply_done;
    std::vector<uint8_t>     credit_done;
    uint64_t                 epoch_tag = 0;
    uint64_t                 batch_seq = 0;
};

struct SenderOutSlot {
    void        *buf       = nullptr; /* plain malloc */
    size_t       cap_bytes = 0;
    bool         in_flight = false;
    MPI_Request  req       = MPI_REQUEST_NULL;
    int          data_tag  = -1;
    uint64_t     epoch_tag = 0;
    uint64_t     batch_seq = 0;
};

struct SenderEofSlot {
    DataWireHeader *hdr    = nullptr; /* dedicated immutable 32-byte malloc header */
    bool            in_flight = false;
    MPI_Request     req       = MPI_REQUEST_NULL;
    int             data_tag  = -1;
};

struct PendingEofReply {
    int      owner_rank = 0;
    int      data_tag   = 0;
    uint64_t epoch_tag  = 0;
    uint64_t batch_seq  = 0;
};

struct RetiredEpochEntry {
    bool                     active    = false;
    uint64_t                 epoch_tag = 0;
    std::vector<MPI_Request> reqs;
    std::vector<uint8_t>     is_recv;
    std::vector<uint8_t>     is_credited;
    std::vector<int>         tags;
    std::vector<void *>      owned_bufs; /* plain malloc buffers freed only after completion */
    std::vector<std::vector<CreditMsg> *> owned_credit_msgs; /* in-flight credit Isend payloads */
};

/* ---- Per-Published-Ring Slot Lease Accounting ---- */
struct PublishedRingSlot {
    bool                   occupied = false;
    int                    refcount = 0;
    SharedSemanticIdentity semantic{};
    LocalBackingIdentity   local{};
    ml_schema::ModelHeader header{};
    std::vector<double>    host_params;
    std::vector<double>    host_aux;
    std::vector<double>    host_lower;
    std::vector<double>    host_upper;
    std::vector<double>    host_frame;
};

/* ---- Schema Operator & Per-Slot State ---- */
struct SchemaOpState {
    SchemaOpSpec     spec{};
    ml_schema::Shape agreed_shape{};
    int              slot_base = 0;
    int              n_slots   = 0;
    uint64_t         logical_shape_epoch = 1;
    ShapeLadderLevel ladder_level = ShapeLadderLevel::Full;
    uint64_t         agreed_n_global_target = 4096;
    uint64_t         std_aux_offset = 0;
    bool             deferred = false;
};

struct SchemaSlotState {
    int      op_id   = -1;
    int      slot_id = -1;
    int      gslot   = -1;
    int      owner_rank = 0;
    bool     host_pinned_backing = false;

    /* Active & retired SchemaArenaBackings (hard cap <= ML_SCHEMA_MAX_RETIRED_BACKINGS) */
    std::unique_ptr<SchemaArenaBacking> active_backing;
    std::vector<std::unique_ptr<SchemaArenaBacking>> retired_backings;
    uint64_t next_resource_gen = 1;
    uint32_t credit_backoff_calls = 1u;
    uint32_t credit_skip_rem      = 0u;

    /* Double-buffered Kokkos freeze_dev_stage[0..1] + R_ev=16 event ring */
    StageBuffer   stage[2]{};
    int           fill_idx = 0;
    bool          sealing  = false;
    bool          quarantined = false;
    GizmoGpuEvent ring_ev[ML_SCHEMA_RING_EVENTS_PER_SLOT]{};
    ExecSpace     ring_ev_exec[ML_SCHEMA_RING_EVENTS_PER_SLOT]{};
    bool          ring_ev_created[ML_SCHEMA_RING_EVENTS_PER_SLOT]{};
    bool          ring_ev_in_use[ML_SCHEMA_RING_EVENTS_PER_SLOT]{};

    /* Owner-staged COLLECTING_TRAIN buffer (counted in M_peak, NEVER holds recv_pool[p]) */
    bool                       collecting_train      = false;
    bool                       collecting_upload_busy = false;
    bool                       collecting_upload_pending = false;
    uint64_t                   staged_rows_at_owner  = 0;
    std::vector<double>        collecting_vals;
    std::vector<SampleRowMeta> collecting_meta;

    /* FrozenRule v2 temporal / lineage state */
    HoldoutMode holdout_mode          = HoldoutMode::LineageHash;
    bool        has_split_tick        = false;
    uint64_t    split_tick            = 0;
    uint64_t    prev_split_tick       = 0;
    double      split_time            = 0.0;
    uint64_t    gap_steps             = ML_SCHEMA_DEFAULT_GAP_STEPS;
    uint64_t    window_dti_max        = 0;
    int         last_highest_bin      = 0;
    uint64_t    last_ti_current       = 0;
    double      last_sim_time         = 0.0;
    double      time_begin            = 0.0;
    double      timebase_interval     = 0.0;
    uint64_t    sim_incarnation       = 1;
    uint64_t    sampling_epoch        = 1;
    uint64_t    rule_generation       = 1;
    uint64_t    active_context_hash   = 0;
    uint64_t    durable_attempt_watermark = 0;
    double      cum_mixed_excl        = 0.0;
    double      cum_offered_pop       = 0.0;
    bool        pending_tb_transition = false;

    /* Per-stratum certification tracking & optional per-output physical validation gates */
    uint64_t                    stratum_holdout_cnt[ML_SCHEMA_MAX_STRATA]{};
    uint64_t                    stratum_train_cnt[ML_SCHEMA_MAX_STRATA]{};
    uint32_t                    stratum_uncert_streak[ML_SCHEMA_MAX_STRATA]{};
    uint64_t                    certified_strata_mask = 0;
    std::vector<OutputGateSpec> slot_out_gates;

    /* Multi-pass FREEZE -> TRAIN -> VALIDATE -> PUBLISH state inside Engine 1's ONE DAG */
    bool           dag_active          = false;
    int            dag_stage           = -1; /* ML_DAG_FREEZE..ML_DAG_PUBLISH */
    FreezeSubstate freeze_sub          = FreezeSubstate::Idle;
    uint64_t       active_request_tok  = 0;
    uint64_t       active_topology_ep  = 0;
    bool           active_warm_start   = true;
    int            train_steps_total   = 0;
    int            train_steps_done    = 0;
    int            pending_train_steps = 0;
    int            freeze_batch_size   = 16; /* dynamically sized for <= 0.25 ms host launch */
    int            freeze_wait_remote_polls = 0;
    bool           owner_changed_on_restart = false;
    bool           has_pending_restart_sidecar = false;
    uint64_t       pending_restart_cert_mask = 0;
    uint64_t       pending_restart_policy_hash = 0;
    int            age_dispatches      = 0;
    int            cost_refusals       = 0;
    bool           train_lat_measured  = false;
    bool           freeze_lat_measured = false;
    bool           split_lat_measured  = false;
    bool           split_lat_discounted = false;
    bool           last_freeze_was_split = false;
    double         est_split_ms        = 0.15;
    double         est_stage_ms[4]     = {0.05, 0.25, 0.12, 0.05}; /* FREEZE, TRAIN(per-step), VALIDATE, PUBLISH */
    int            active_ab           = -1; /* -1 = none, 0 or 1 = current retained A/B buffer */
    uint64_t       active_ab_rows      = 0;
    ml_freeze::FrozenRule active_ab_rule{};
    int            freeze_dst_ab       = 0;
    ml_freeze::Submission   freeze_submission{};
    ml_freeze::Cursor       freeze_cursor{};
    ml_freeze::CursorParams freeze_params{};
    ml_freeze::Completion   h_completion{};
    GizmoGpuEvent  freeze_ev{};
    GizmoGpuEvent  dag_ev{};
    GizmoGpuEvent  pub_ev{};
    GizmoGpuEvent  pub_h2d_ev{};
    bool           freeze_ev_created   = false;
    bool           dag_ev_created      = false;
    bool           pub_ev_created      = false;
    bool           pub_h2d_ev_created  = false;
    bool           freeze_ev_pending        = false;
    bool           split_ev_pending         = false;
    bool           train_ev_pending         = false;
    bool           val_ev_pending           = false;
    bool           pub_ev_pending           = false;
    bool           pub_h2d_local_busy       = false; /* LOCAL GPU resource lifetime (pin_pub_recv/hdr + pub_h2d_dst_idx) */
    bool           pub_h2d_local_ev_err     = false; /* true if event record/query failed after local H2D enqueue */
    bool           pub_h2d_ev_valid         = false; /* true ONLY after matching attempt's pub_h2d_ev.record() succeeded */
    int            pub_h2d_dst_idx          = -1;
    bool           pub_h2d_semantic_pending = false; /* GLOBAL semantic commit awaiting all-rank H2D completion */
    int            pending_pub_idx          = -1;
    uint64_t       pending_pub_gen          = 0;
    uint64_t       pending_pub_req_tok      = 0;
    uint64_t       pending_pub_cert_mask    = 0;
    uint64_t       pending_pub_ctx_hash     = 0;
    uint64_t       pending_pub_policy_hash  = 0;
    uint64_t       published_cert_mask      = 0;
    uint64_t       published_ctx_hash       = 0;
    uint64_t       published_policy_hash    = 0;
    uint64_t       active_attempt_ctx_hash  = 0;
    uint64_t       active_attempt_policy_hash = 0;
    uint64_t       n_train                  = 0;
    uint64_t       n_hold                   = 0;
    std::vector<double> pub_wire_host;

    /* Rank-local work weights & optimizer moments (device-resident in active_backing->layout.slots[0].work;
     * host copies kept ONLY for checkpoint save/restore, NEVER used for numerical training loops!) */
    std::vector<double> work_params;
    std::vector<double> work_m1;
    std::vector<double> work_m2;
    std::vector<double> work_aux;
    std::vector<double> work_lower;
    std::vector<double> work_upper;
    std::vector<double> work_frame;
    uint64_t            work_adam_step = 0;
    uint64_t            pending_work_adam_step = 0;
    bool                train_cancel_pending   = false;
    bool                work_bank_uncertain    = false;
    bool                keep_adam      = false;
    bool                dev_work_ready = false;

    /* Triple-buffered published inference ring + staged publish candidate */
    PublishedRingSlot   published[ML_SCHEMA_PUBLISHED_RING]{};
    int                 active_pub_idx           = -1;
    uint64_t            published_gen            = 0;
    uint64_t            last_committed_req_tok   = 0;
    bool                has_staged_cand          = false;
    uint64_t            staged_req_tok           = 0;
    uint64_t            staged_parent_gen        = 0;
    uint64_t            staged_topo_epoch        = 0;
    uint64_t            staged_content_hash      = 0;
    uint64_t            staged_ctx_hash          = 0;
    uint64_t            staged_policy_hash       = 0;
    std::vector<double> staged_params;
    std::vector<double> staged_aux;
    std::vector<double> staged_lower;
    std::vector<double> staged_upper;
    std::vector<double> staged_frame;
    ml_schema::ModelHeader staged_header{};

    /* Async transport state (plain malloc buffers) */
    OwnerRecvPool     recv_pool[2]{};
    SenderOutSlot     send_slot[2]{};
    SenderEofSlot     eof_slots[4]{};
    std::vector<PendingEofReply> pending_eof_replies;
    RetiredEpochEntry retired_epochs[ML_SCHEMA_MAX_RETIRED_EPOCHS]{};
    std::vector<double>        pending_send_vals;
    std::vector<SampleRowMeta> pending_send_meta;
    uint64_t                   pending_send_n_active = 0;
    Kokkos::View<double*, PinnedSpace>              pin_dev_submit_vals;
    Kokkos::View<ml_freeze::RowMeta*, PinnedSpace>  pin_dev_submit_fmeta;
    std::vector<SampleRowMeta>                      pending_dev_submit_meta;
    GizmoGpuEvent                                   dev_submit_ev{};
    bool                                            dev_submit_ev_created   = false;
    bool                                            dev_submit_ev_valid     = false;
    bool                                            dev_submit_busy         = false;
    bool                                            dev_submit_to_collect   = false;
    bool                                            dev_submit_from_fmeta   = false;
    uint64_t                           dev_submit_n_rows       = 0;
    uint64_t                           dev_submit_n_active     = 0;
    uint64_t                           dev_submit_ctx_hash     = 0;
    bool                               prod_stream_unconfirmed = false;
    ExecSpace                          last_prod_exec{};
    bool                               freeze_ws_needs_reprep  = false;
    uint64_t                   next_batch_seq        = 1;
    uint64_t                   cur_epoch_tag         = 1;
    uint64_t                   owner_cohort_cursor   = 0;
};

/* ---- Global Schema Engine 1 State ---- */
static std::vector<SchemaOpState>   g_ops;
static std::vector<SchemaSlotState> g_slots;
static MPI_Comm                     g_sample_comm   = MPI_COMM_NULL;
static MPI_Comm                     g_credit_comm   = MPI_COMM_NULL;
static int                          g_my_rank       = 0;
static int                          g_n_ranks       = 1;
static int                          g_tag_ub        = 32767;
static int                          g_tag_b_mod     = 64;
static int                          g_tag_e_mod     = 4;
static bool                         g_transport_init = false;
static bool                         g_transport_active = false;
static bool                         g_transport_retained_local = false;
static bool                         g_runtime_called = false;
static double                       g_rt_time_begin  = 0.0;
static double                       g_rt_timebase_interval = 0.0;
static uint64_t                     g_rt_ti_current  = 0ULL;
static int                          g_rt_comoving    = 0;
static std::vector<uint8_t>         g_live_tag_bits;
static std::vector<uint64_t>        g_issued_credits_to_rank;
static uint64_t                     g_received_credits_total = 0;
static std::vector<MPI_Request>                 g_sender_credit_recvs;
static std::vector<std::unique_ptr<CreditMsg>>  g_sender_credit_msgs;
static std::vector<int>                         g_sender_credit_owners;
static uint64_t                     g_next_lease_token = 1;
static SchemaEngineStats            g_stats{};

/* Snapshot-subtract every-step attrition accumulators (per-slot [mixed_excl, offered_pop]) */
static long long g_attr_local[ML_SCHEMA_ATTR_WORDS]{};
static long long g_attr_snap_nh[ML_SCHEMA_ATTR_WORDS]{};
static long long g_attr_snap_herm[ML_SCHEMA_ATTR_WORDS]{};
static long long g_attr_pend_herm[ML_SCHEMA_ATTR_WORDS]{};
static bool      g_attr_herm_valid        = false;

/* Staged restart sidecar records loaded at begrun.cc:452, reconciled at ml_engine_init_runtime() */
static std::vector<SidecarSlotState> g_staged_sidecar;
static std::vector<ml_schema::RecordEnvelope> g_staged_v3_records;
static bool g_has_staged_v3        = false;
static bool g_v3_manifest_verified = false;

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
static int g_test_inject_fifo_order[ML_SCHEMA_MAX_SLOTS_TOTAL]{};
static int g_test_inject_pub_upload_fail[ML_SCHEMA_MAX_SLOTS_TOTAL]{
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
};
#endif

static const ExecSpace &schema_bg_exec(const void *bg_exec_ptr = nullptr)
{
    if(bg_exec_ptr) {return *static_cast<const ExecSpace *>(bg_exec_ptr);}
#ifndef GIZMO_ML_STANDALONE_TEST
    const void *p = ml_engine_get_bg_exec_for_launch();
    if(p) {return *static_cast<const ExecSpace *>(p);}
#endif
    static const ExecSpace k_fallback_exec{};
    return k_fallback_exec;
}

static bool exec_space_is_idle(const ExecSpace &ex)
{
#if defined(KOKKOS_ENABLE_CUDA)
    return (cudaStreamQuery(ex.cuda_stream()) == cudaSuccess);
#elif defined(KOKKOS_ENABLE_HIP)
    return (hipStreamQuery(ex.hip_stream()) == hipSuccess);
#else
    (void)ex;
    return true;
#endif
}

static void poll_local_pub_h2d(SchemaSlotState &sl)
{
    if(!sl.pub_h2d_local_busy || sl.pub_h2d_semantic_pending || sl.pub_h2d_local_ev_err) {return;}
    if(!sl.pub_h2d_ev_created || !sl.pub_h2d_ev_valid) {
        sl.pub_h2d_local_ev_err = true;
        sl.quarantined          = true;
        return;
    }
    const int st = sl.pub_h2d_ev.query();
    if(st == GIZMO_GPU_EVENT_COMPLETE) {
        sl.pub_h2d_local_busy = false;
        sl.pub_h2d_ev_valid   = false;
        sl.pub_h2d_dst_idx    = -1;
    } else if(st == GIZMO_GPU_EVENT_ERROR) {
        sl.pub_h2d_local_ev_err = true;
        sl.quarantined          = true;
    }
}

/* ---- Live-Tag Bitset Helpers ---- */
static inline size_t live_tag_capacity(void)
{
    return (size_t)2u * (size_t)ML_SCHEMA_MAX_SLOTS_TOTAL *
           (size_t)g_tag_b_mod * (size_t)g_tag_e_mod;
}

static inline bool tag_is_live(int tag)
{
    if(tag < 0 || (size_t)tag >= g_live_tag_bits.size()) {return true;}
    return g_live_tag_bits[(size_t)tag] != 0u;
}

static inline void tag_mark_live(int tag, bool live)
{
    if(tag >= 0 && (size_t)tag < g_live_tag_bits.size()) {
        g_live_tag_bits[(size_t)tag] = live ? 1u : 0u;
    }
}

static inline double forward_sim_time(double tb, double tbi, uint64_t tick, int comoving_on)
{
    if(comoving_on != 0) {
        return tb * std::exp(static_cast<double>(tick) * tbi);
    }
    return tb + static_cast<double>(tick) * tbi;
}

static inline uint64_t choose_schema_lanes(uint64_t n_params)
{
    if(n_params <= 16384ULL)  {return 64ULL;}
    if(n_params <= 65536ULL)  {return 32ULL;}
    if(n_params <= 262144ULL) {return 16ULL;}
    return 8ULL;
}

static inline uint64_t target_output_count(const ml_schema::ShapeView &sv)
{
    if(sv.spec.head == ml_schema::Head::Potential) {
        return std::max<uint64_t>(1ULL, sv.spec.value_targets + sv.spec.gradient_targets);
    }
    return std::max<uint64_t>(1ULL, sv.spec.output);
}

static uint64_t compute_validation_policy_hash(const SchemaOpState &op, const SchemaSlotState &sl)
{
    uint64_t h = 14695981039346656037ULL;
    auto mix_u64 = [&](uint64_t v) {
        h = ml_fnv1a64_bytes(&v, sizeof(v), h);
    };
    auto mix_i32 = [&](int32_t v) {
        h = ml_fnv1a64_bytes(&v, sizeof(v), h);
    };
    auto mix_d64 = [&](double v) {
        if(v == 0.0) {v = 0.0;} /* canonicalize -0.0 -> +0.0 */
        uint64_t bits = 0ULL;
        std::memcpy(&bits, &v, sizeof(bits));
        h = ml_fnv1a64_bytes(&bits, sizeof(bits), h);
    };
    const uint64_t policy_ver = 2ULL;
    mix_u64(policy_ver);
    mix_u64(op.spec.standardize_outputs ? 1ULL : 0ULL);
    mix_u64(target_output_count(op.agreed_shape.view()));
    mix_u64(static_cast<uint64_t>(op.spec.n_strata));
    mix_d64(op.spec.gate_tol_med);
    mix_d64(op.spec.gate_tol_p95);
    mix_d64(op.spec.gate_tol_max);
    mix_d64(op.spec.min_samples_per_param);
    mix_u64(static_cast<uint64_t>(sl.slot_out_gates.size()));
    for(const OutputGateSpec &g : sl.slot_out_gates) {
        mix_d64(g.scale);
        mix_d64(g.asinh_s);
        mix_d64(g.tol_rms);
        mix_d64(g.tol_rms_r);
        mix_d64(g.tol_rms_f);
        mix_d64(g.tol_bias);
        mix_d64(g.tol_bias_r);
        mix_d64(g.tol_bias_f);
        mix_d64(g.tol_max);
        mix_i32(g.level_in_col);
        mix_d64(g.level_in_half);
        mix_d64(g.level_in_mid);
        mix_d64(g.level_min);
        mix_i32(g.slope_in_col);
        mix_d64(g.tol_slope);
        mix_d64(g.slope_min_var);
        mix_i32(g.err_log_scale_col);
        /* Note: loss_weight is training-only, not part of validation policy. */
    }
    return (h == 0ULL) ? 1ULL : h;
}

static inline uint64_t std_aux_count_for_spec(const ml_schema::ShapeSpec &sp)
{
    if(sp.head == ml_schema::Head::Potential) {return 4ULL;}
    return 3ULL * sp.output;
}

static bool build_shape_at_level(const SchemaOpSpec &spec, ShapeLadderLevel lvl,
                                 ml_schema::Shape &out_shape, uint64_t &out_n_target,
                                 uint64_t *out_std_aux_offset = nullptr)
{
    out_n_target = spec.n_global_target;
    if(lvl == ShapeLadderLevel::HalfRows) {
        out_n_target = std::max<uint64_t>(512ULL, spec.n_global_target / 2ULL);
    } else if(lvl == ShapeLadderLevel::MinWidth) {
        out_n_target = std::max<uint64_t>(512ULL, spec.n_global_target / 2ULL);
    }
    std::vector<ml_schema::LayerSpec> layers = spec.layers;
    if(lvl == ShapeLadderLevel::MinWidth && !layers.empty()) {
        const uint64_t min_h = std::max<uint64_t>(spec.shape_spec.input, spec.shape_spec.output);
        /* Pass 1: clamp hidden Dense/Residual output widths while preserving fixed Affine/Fourier widths */
        for(size_t i = 0; i + 1 < layers.size(); i++) {
            if(layers[i].kind == ml_schema::LayerKind::Affine ||
               layers[i].kind == ml_schema::LayerKind::Fourier ||
               layers[i].kind == ml_schema::LayerKind::FourierDamped ||
               layers[i].kind == ml_schema::LayerKind::AsinhRadial ||
               layers[i].kind == ml_schema::LayerKind::MultiAsinhRadial) {
                continue;
            }
            if(layers[i + 1].kind == ml_schema::LayerKind::Affine ||
               layers[i + 1].kind == ml_schema::LayerKind::Fourier ||
               layers[i + 1].kind == ml_schema::LayerKind::FourierDamped ||
               layers[i + 1].kind == ml_schema::LayerKind::AsinhRadial ||
               layers[i + 1].kind == ml_schema::LayerKind::MultiAsinhRadial) {
                continue;
            }
            if(layers[i].output > min_h) {layers[i].output = min_h;}
        }
        /* Pass 2: propagate adjacent layer input widths cleanly */
        for(size_t i = 0; i + 1 < layers.size(); i++) {
            if(layers[i + 1].kind == ml_schema::LayerKind::Fourier ||
               layers[i + 1].kind == ml_schema::LayerKind::FourierDamped ||
               layers[i + 1].kind == ml_schema::LayerKind::AsinhRadial ||
               layers[i + 1].kind == ml_schema::LayerKind::MultiAsinhRadial) {
                continue;
            }
            layers[i + 1].input = layers[i].output;
            if(layers[i + 1].kind == ml_schema::LayerKind::Affine) {
                layers[i + 1].output = layers[i + 1].input;
            }
        }
        /* Pass 3: preserve Residual whenever input == output; demote ONLY on genuine dimension mismatch */
        for(size_t i = 0; i < layers.size(); i++) {
            if(layers[i].kind == ml_schema::LayerKind::Residual &&
               layers[i].input != layers[i].output) {
                layers[i].kind = ml_schema::LayerKind::Dense;
            }
        }
    }
    ml_schema::ShapeSpec eff_spec = spec.shape_spec;
    uint64_t base_aux = eff_spec.extra_auxiliary;
    for(const auto &ls : layers) {
        if(ls.kind == ml_schema::LayerKind::Affine) {
            base_aux += 2ULL * ls.input;
        } else if(ls.kind == ml_schema::LayerKind::MultiAsinhRadial) {
            base_aux += 4ULL * ls.frequencies;
        }
    }
    if(spec.standardize_outputs) {
        eff_spec.extra_auxiliary += std_aux_count_for_spec(eff_spec);
    }
    if(out_std_aux_offset) {*out_std_aux_offset = base_aux;}
    return ml_schema::build_shape(
        eff_spec,
        ml_schema::Span<const ml_schema::LayerSpec>{layers.data(), static_cast<uint64_t>(layers.size())},
        out_shape) == ml_schema::Status::Ready;
}

/* Compute exact aggregate multi-owner M_peak across ALL spaces */
static AggregatePeakMemory compute_slot_peak_memory(const ml_schema::ShapeView &sv,
                                                    const SchemaOpSpec &spec,
                                                    uint64_t n_global_target,
                                                    bool is_owner,
                                                    bool host_pinned_placement)
{
    AggregatePeakMemory m{};
    const uint64_t n_lanes = choose_schema_lanes(sv.parameters);
    ml_schema::ResourceSpec rspec{};
    rspec.slots             = 1;
    rspec.train_rows        = n_global_target;
    rspec.holdout_rows      = n_global_target;
    rspec.training_lanes    = n_lanes;
    rspec.inference_lanes   = 128;
    rspec.gradient_lanes    = n_lanes;
    rspec.pinned_wire_bytes = (sv.parameters + sv.auxiliary + 2ULL * sv.spec.input + spec.frame_values) * sizeof(double) + 4096ULL;
    rspec.device_backend    = kExecIsDevice;
    rspec.frame_values      = spec.frame_values;

    ml_schema::Layout lay{};
    (void)ml_schema::build_layout(sv, rspec, lay);

    const uint64_t freeze_cols = sv.sample_stride;
    ml_freeze::AuxSpec aspec{};
    aspec.candidates     = 2ULL * n_global_target;
    aspec.retained       = n_global_target;
    aspec.stride         = freeze_cols;
    aspec.strata         = static_cast<uint64_t>(std::max(1, spec.n_strata));
    aspec.pools          = 2;
    aspec.reductions     = 64;
    aspec.catalog_words  = aspec.strata;
    aspec.device_backend = kExecIsDevice;
    ml_freeze::AuxLayout alay{};
    (void)ml_freeze::build_aux_layout(aspec, alay);

    /* Active + <=2 retired backings + successor arena = up to 4 backings peak */
    const uint64_t backing_dev = lay.memory.device + alay.memory.device;
    const uint64_t backing_pin = lay.memory.pinned + alay.memory.pinned;
    const uint64_t c_stage     = 2ULL * n_global_target;
    const uint64_t stage_bytes = 2ULL * c_stage * (freeze_cols * sizeof(double) + sizeof(ml_freeze::RowMeta));
    const uint64_t retained_ab = 2ULL * n_global_target * freeze_cols * sizeof(double);
    const uint64_t collect_bytes = is_owner ? (n_global_target * (sv.sample_stride * sizeof(double) + sizeof(SampleRowMeta))) : 0ULL;
    const uint64_t row_wire    = sv.sample_stride * sizeof(double) + sizeof(SampleRowMeta);
    const uint64_t recv_bytes  = is_owner ? (2ULL * n_global_target * row_wire + 4096ULL) : 0ULL;
    const uint64_t send_bytes  = 2ULL * std::min<uint64_t>(n_global_target, 512ULL) * row_wire + 4ULL * ML_SCHEMA_EOF_HEADER_BYTES;
    const uint64_t ret_ep_bytes = (uint64_t)ML_SCHEMA_MAX_RETIRED_EPOCHS * (recv_bytes / 2ULL + send_bytes / 2ULL);

    if(host_pinned_placement) {
        m.pinned_bytes += 4ULL * (backing_dev + backing_pin) + stage_bytes + retained_ab + lay.memory.pinned + 256ULL;
    } else {
        m.device_bytes += 4ULL * backing_dev + stage_bytes + retained_ab + spec.external_device_mirror_bytes;
        m.pinned_bytes += 4ULL * backing_pin + rspec.pinned_wire_bytes + 512ULL;
    }
    m.host_bytes += lay.memory.host + alay.memory.host + collect_bytes + recv_bytes + send_bytes + ret_ep_bytes;
    m.cpu_bytes  += lay.memory.cpu + alay.memory.cpu;
    return m;
}

static bool device_has_room_bytes(uint64_t dev_bytes)
{
#if defined(GIZMO_ML_STANDALONE_TEST) || (!defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP))
    (void)dev_bytes;
    return true;
#else
    return gizmo_device_has_room(static_cast<size_t>(dev_bytes), 0.25);
#endif
}


/* Scratch reviewed allocation metadata. Baseline admission estimator is unchanged. */
enum SlotPlanId { sp_nb_pin_arena,
    sp_nb_pin_aux,
    sp_nb_pin_authority_back,
    sp_nb_pin_pool_ctrl_back,
    sp_nb_pin_retained_vals_ab,
    sp_nb_dev_arena,
    sp_nb_dev_aux,
    sp_nb_dev_authority,
    sp_nb_dev_pool_ctrl,
    sp_nb_dev_retained_vals_ab,
    sp_nb_pin_authority_stage,
    sp_nb_pin_pool_ctrl_stage,
    sp_nb_pin_pool_desc_stage,
    sp_nb_pin_catalog_stage,
    sp_nb_pin_catalog_words_stage,
    sp_nb_pin_completion,
    sp_nb_dev_split_rcpt,
    sp_nb_pin_split_rcpt,
    sp_nb_dev_train_fault,
    sp_nb_pin_train_fault,
    sp_nb_dev_w_sum,
    sp_nb_dev_st_err_sq,
    sp_nb_dev_st_comp_se,
    sp_nb_dev_st_comp_bias,
    sp_nb_dev_st_comp_max,
    sp_nb_dev_st_comp_tgt2,
    sp_nb_dev_st_comp_lvl,
    sp_nb_dev_st_comp_x,
    sp_nb_dev_st_comp_x2,
    sp_nb_dev_st_comp_ex,
    sp_nb_dev_out_gates,
    sp_nb_pin_out_gates,
    sp_nb_dev_st_cnt,
    sp_nb_dev_val_rcpt,
    sp_nb_pin_val_rcpt,
    sp_nb_dev_tape_offsets,
    sp_nb_pin_pub_wire,
    sp_nb_pin_pub_recv,
    sp_nb_pin_pub_hdr,
    sp_nb_pin_enq_vals,
    sp_nb_pin_enq_fmeta,
    sp_sl_stage_b_pin_vals,
    sp_sl_stage_b_pin_fmeta,
    sp_sl_stage_b_dev_vals,
    sp_sl_stage_b_dev_fmeta,
    sp_sl_pin_dev_submit_vals,
    sp_sl_pin_dev_submit_fmeta,
    sp_sl_pub_wire_host,
    sp_sl_work_params,
    sp_sl_work_m1,
    sp_sl_work_m2,
    sp_sl_work_aux,
    sp_sl_work_lower,
    sp_sl_work_upper,
    sp_sl_work_frame,
    sp_backing_object, sp_layout_slots, sp_count };
#ifdef GIZMO_ML_STANDALONE_TEST
[[maybe_unused]] static const char *const slot_plan_names[sp_count] = { "nb->pin_arena",
    "nb->pin_aux",
    "nb->pin_authority_back",
    "nb->pin_pool_ctrl_back",
    "nb->pin_retained_vals[ab]",
    "nb->dev_arena",
    "nb->dev_aux",
    "nb->dev_authority",
    "nb->dev_pool_ctrl",
    "nb->dev_retained_vals[ab]",
    "nb->pin_authority_stage",
    "nb->pin_pool_ctrl_stage",
    "nb->pin_pool_desc_stage",
    "nb->pin_catalog_stage",
    "nb->pin_catalog_words_stage",
    "nb->pin_completion",
    "nb->dev_split_rcpt",
    "nb->pin_split_rcpt",
    "nb->dev_train_fault",
    "nb->pin_train_fault",
    "nb->dev_w_sum",
    "nb->dev_st_err_sq",
    "nb->dev_st_comp_se",
    "nb->dev_st_comp_bias",
    "nb->dev_st_comp_max",
    "nb->dev_st_comp_tgt2",
    "nb->dev_st_comp_lvl",
    "nb->dev_st_comp_x",
    "nb->dev_st_comp_x2",
    "nb->dev_st_comp_ex",
    "nb->dev_out_gates",
    "nb->pin_out_gates",
    "nb->dev_st_cnt",
    "nb->dev_val_rcpt",
    "nb->pin_val_rcpt",
    "nb->dev_tape_offsets",
    "nb->pin_pub_wire",
    "nb->pin_pub_recv",
    "nb->pin_pub_hdr",
    "nb->pin_enq_vals",
    "nb->pin_enq_fmeta",
    "sl.stage[b].pin_vals",
    "sl.stage[b].pin_fmeta",
    "sl.stage[b].dev_vals",
    "sl.stage[b].dev_fmeta",
    "sl.pin_dev_submit_vals",
    "sl.pin_dev_submit_fmeta",
    "sl.pub_wire_host",
    "sl.work_params",
    "sl.work_m1",
    "sl.work_m2",
    "sl.work_aux",
    "sl.work_lower",
    "sl.work_upper",
    "sl.work_frame",
    "backing_object", "layout_slots" };
#endif
enum SlotPlanSpace { SpDevice=0, SpPinned=1, SpHost=2 };
struct SlotPlanExtent {
    uint64_t count=0, instances=0, element_bytes=0, bytes=0;
    unsigned space=SpHost, owner=0;
};
struct SlotStoragePlan {
    ml_schema::Layout layout{};
    ml_freeze::AuxLayout aux_layout{};
    SlotPlanExtent extents[sp_count]{};
    uint64_t bytes[3]{}, owner_bytes[2][3]{};
    uint64_t stride=0, c_stage=0, wire_doubles=0, n_strata=0, n_lanes=0;
    uint64_t a_bytes=0, x_bytes=0, ret_elems=0, d_out=0, st_comp=0, n_tape_offsets=0;
    uint64_t n_rows=0, sender_rows=0, cohort=0;
    bool current_constructor_complete=false, future_peak_complete=false;
};
static bool slot_plan_add(uint64_t a,uint64_t b,uint64_t &out) {
    if(b>std::numeric_limits<uint64_t>::max()-a)return false;
    out=a+b;return true;
}
static bool slot_plan_mul(uint64_t a,uint64_t b,uint64_t &out) {
    if(b && a>std::numeric_limits<uint64_t>::max()/b)return false;
    out=a*b;return true;
}
static bool slot_plan_put(SlotStoragePlan &p,SlotPlanId id,uint64_t count,uint64_t instances,
                          uint64_t element_bytes,unsigned space,unsigned owner) {
    uint64_t one=0,bytes=0,total=0,owned=0;
    if(count>std::numeric_limits<size_t>::max() ||
       !slot_plan_mul(count,element_bytes,one) || one>std::numeric_limits<size_t>::max() ||
       !slot_plan_mul(one,instances,bytes) ||
       !slot_plan_add(p.bytes[space],bytes,total) ||
       !slot_plan_add(p.owner_bytes[owner][space],bytes,owned))return false;
    p.extents[id]=SlotPlanExtent{count,instances,element_bytes,bytes,space,owner};
    p.bytes[space]=total;p.owner_bytes[owner][space]=owned;return true;
}
template<class View> static ml_schema::Status slot_plan_view(SlotStoragePlan &p,SlotPlanId id,
        uint64_t count,uint64_t instances,unsigned owner) {
    using V=typename std::decay<View>::type;
    using M=typename V::memory_space;
    unsigned space=SpHost;
    if(std::is_same<M,Kokkos::HostSpace>::value)space=SpHost;
    else if(std::is_same<M,PinnedSpace>::value)space=SpPinned;
    else if(kExecIsDevice && std::is_same<M,typename ExecSpace::memory_space>::value)space=SpDevice;
    else return ml_schema::Status::Invalid;
    return slot_plan_put(p,id,count,instances,sizeof(typename V::non_const_value_type),space,owner)
        ? ml_schema::Status::Ready : ml_schema::Status::Overflow;
}
static ml_schema::Status build_slot_storage_plan(const ml_schema::ShapeView &sv,
        const SchemaOpSpec &spec,uint64_t n_target,int n_ranks,bool is_owner,
        bool host_pinned,SlotStoragePlan &out) {
    if(n_ranks<1)return ml_schema::Status::Invalid;
    SlotStoragePlan next{};
    uint64_t c_stage=0,ret_elems_u=0,stage_elems=0,wire_doubles=0,two_in=0,wire_bytes=0;
    uint64_t tape_offsets=0,st_comp_u=0;
    const uint64_t freeze_cols=sv.sample_stride,stride=sv.sample_stride;
    const uint64_t n_strata=static_cast<uint64_t>(std::max(1,spec.n_strata));
    const uint64_t n_lanes=choose_schema_lanes(sv.parameters);
    const uint64_t dout=target_output_count(sv);
    if(!slot_plan_mul(2,n_target,c_stage) || !slot_plan_mul(n_target,freeze_cols,ret_elems_u) ||
       !slot_plan_mul(c_stage,freeze_cols,stage_elems) ||
       !slot_plan_mul(2,sv.spec.input,two_in) ||
       !slot_plan_add(sv.parameters,sv.auxiliary,wire_doubles) ||
       !slot_plan_add(wire_doubles,two_in,wire_doubles) ||
       !slot_plan_add(wire_doubles,spec.frame_values,wire_doubles) ||
       !slot_plan_mul(wire_doubles,sizeof(double),wire_bytes) ||
       !slot_plan_add(wire_bytes,4096,wire_bytes) ||
       !slot_plan_add(sv.layers.count,1,tape_offsets) ||
       !slot_plan_mul(ML_SCHEMA_MAX_STRATA,dout,st_comp_u))return ml_schema::Status::Overflow;
    for(uint64_t v:{c_stage,ret_elems_u,stage_elems,wire_doubles,tape_offsets,st_comp_u})
        if(v>std::numeric_limits<size_t>::max())return ml_schema::Status::Overflow;
    ml_schema::ResourceSpec rspec{};
    rspec.slots=1;rspec.train_rows=n_target;rspec.holdout_rows=n_target;
    rspec.training_lanes=n_lanes;rspec.inference_lanes=128;rspec.gradient_lanes=n_lanes;
    rspec.pinned_wire_bytes=wire_bytes;rspec.device_backend=kExecIsDevice;rspec.frame_values=spec.frame_values;
    auto status=ml_schema::build_layout(sv,rspec,next.layout);
    if(status!=ml_schema::Status::Ready)return status;
    ml_freeze::AuxSpec aspec{};
    aspec.candidates=c_stage;aspec.retained=n_target;aspec.stride=freeze_cols;
    aspec.strata=n_strata;aspec.pools=2;aspec.reductions=64;aspec.catalog_words=n_strata;
    aspec.device_backend=kExecIsDevice;
    status=ml_freeze::build_aux_layout(aspec,next.aux_layout);
    if(status!=ml_schema::Status::Ready)return status;
    if(next.layout.backend_bytes>std::numeric_limits<size_t>::max() ||
       next.aux_layout.backend_bytes>std::numeric_limits<size_t>::max())return ml_schema::Status::Overflow;
    const size_t a_bytes=std::max<size_t>(64,static_cast<size_t>(next.layout.backend_bytes));
    const size_t x_bytes=std::max<size_t>(64,static_cast<size_t>(next.aux_layout.backend_bytes));
    const size_t ret_elems=static_cast<size_t>(ret_elems_u),c_stage_sz=static_cast<size_t>(c_stage);
    const size_t d_out_sz=static_cast<size_t>(dout),st_comp_sz=static_cast<size_t>(st_comp_u);
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().pin_arena)>(next,sp_nb_pin_arena,(host_pinned)?(a_bytes):0,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().pin_aux)>(next,sp_nb_pin_aux,(host_pinned)?(x_bytes):0,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().pin_authority_back)>(next,sp_nb_pin_authority_back,(host_pinned)?(1):0,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().pin_pool_ctrl_back)>(next,sp_nb_pin_pool_ctrl_back,(host_pinned)?(2):0,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().pin_retained_vals[0])>(next,sp_nb_pin_retained_vals_ab,(host_pinned)?(ret_elems):0,2,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_arena)>(next,sp_nb_dev_arena,(!host_pinned)?(a_bytes):0,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_aux)>(next,sp_nb_dev_aux,(!host_pinned)?(x_bytes):0,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_authority)>(next,sp_nb_dev_authority,(!host_pinned)?(1):0,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_pool_ctrl)>(next,sp_nb_dev_pool_ctrl,(!host_pinned)?(2):0,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_retained_vals[0])>(next,sp_nb_dev_retained_vals_ab,(!host_pinned)?(ret_elems):0,2,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().pin_authority_stage)>(next,sp_nb_pin_authority_stage,1,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().pin_pool_ctrl_stage)>(next,sp_nb_pin_pool_ctrl_stage,2,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().pin_pool_desc_stage)>(next,sp_nb_pin_pool_desc_stage,2,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().pin_catalog_stage)>(next,sp_nb_pin_catalog_stage,static_cast<size_t>(n_strata),1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().pin_catalog_words_stage)>(next,sp_nb_pin_catalog_words_stage,static_cast<size_t>(n_strata),1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().pin_completion)>(next,sp_nb_pin_completion,1,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_split_rcpt)>(next,sp_nb_dev_split_rcpt,1,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().pin_split_rcpt)>(next,sp_nb_pin_split_rcpt,1,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_train_fault)>(next,sp_nb_dev_train_fault,1,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().pin_train_fault)>(next,sp_nb_pin_train_fault,1,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_w_sum)>(next,sp_nb_dev_w_sum,1,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_st_err_sq)>(next,sp_nb_dev_st_err_sq,ML_SCHEMA_MAX_STRATA,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_st_comp_se)>(next,sp_nb_dev_st_comp_se,st_comp_sz,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_st_comp_bias)>(next,sp_nb_dev_st_comp_bias,st_comp_sz,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_st_comp_max)>(next,sp_nb_dev_st_comp_max,st_comp_sz,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_st_comp_tgt2)>(next,sp_nb_dev_st_comp_tgt2,st_comp_sz,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_st_comp_lvl)>(next,sp_nb_dev_st_comp_lvl,st_comp_sz,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_st_comp_x)>(next,sp_nb_dev_st_comp_x,st_comp_sz,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_st_comp_x2)>(next,sp_nb_dev_st_comp_x2,st_comp_sz,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_st_comp_ex)>(next,sp_nb_dev_st_comp_ex,st_comp_sz,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_out_gates)>(next,sp_nb_dev_out_gates,d_out_sz,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().pin_out_gates)>(next,sp_nb_pin_out_gates,d_out_sz,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_st_cnt)>(next,sp_nb_dev_st_cnt,ML_SCHEMA_MAX_STRATA,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_val_rcpt)>(next,sp_nb_dev_val_rcpt,1,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().pin_val_rcpt)>(next,sp_nb_pin_val_rcpt,1,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().dev_tape_offsets)>(next,sp_nb_dev_tape_offsets,static_cast<size_t>(sv.layers.count + 1ULL),1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().pin_pub_wire)>(next,sp_nb_pin_pub_wire,static_cast<size_t>(std::max<uint64_t>(1ULL, wire_doubles)),1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().pin_pub_recv)>(next,sp_nb_pin_pub_recv,static_cast<size_t>(std::max<uint64_t>(1ULL, wire_doubles)),1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().pin_pub_hdr)>(next,sp_nb_pin_pub_hdr,1,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().pin_enq_vals)>(next,sp_nb_pin_enq_vals,c_stage_sz * static_cast<size_t>(freeze_cols),1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaArenaBacking>().pin_enq_fmeta)>(next,sp_nb_pin_enq_fmeta,c_stage_sz,1,0))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaSlotState>().stage[0].pin_vals)>(next,sp_sl_stage_b_pin_vals,(host_pinned)?(static_cast<size_t>(c_stage * freeze_cols)):0,2,1))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaSlotState>().stage[0].pin_fmeta)>(next,sp_sl_stage_b_pin_fmeta,(host_pinned)?(static_cast<size_t>(c_stage)):0,2,1))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaSlotState>().stage[0].dev_vals)>(next,sp_sl_stage_b_dev_vals,(!host_pinned)?(static_cast<size_t>(c_stage * freeze_cols)):0,2,1))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaSlotState>().stage[0].dev_fmeta)>(next,sp_sl_stage_b_dev_fmeta,(!host_pinned)?(static_cast<size_t>(c_stage)):0,2,1))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaSlotState>().pin_dev_submit_vals)>(next,sp_sl_pin_dev_submit_vals,static_cast<size_t>(std::max<uint64_t>(1ULL, n_target * stride)),1,1))!=ml_schema::Status::Ready)return status;
    if((status=slot_plan_view<decltype(std::declval<SchemaSlotState>().pin_dev_submit_fmeta)>(next,sp_sl_pin_dev_submit_fmeta,static_cast<size_t>(std::max<uint64_t>(1ULL, n_target)),1,1))!=ml_schema::Status::Ready)return status;
    if(!slot_plan_put(next,sp_sl_pub_wire_host,static_cast<size_t>(std::max<uint64_t>(1ULL, wire_doubles)),1,sizeof(double),SpHost,1))return ml_schema::Status::Overflow;
    if(!slot_plan_put(next,sp_sl_work_params,static_cast<size_t>(sv.parameters),1,sizeof(double),SpHost,1))return ml_schema::Status::Overflow;
    if(!slot_plan_put(next,sp_sl_work_m1,static_cast<size_t>(sv.parameters),1,sizeof(double),SpHost,1))return ml_schema::Status::Overflow;
    if(!slot_plan_put(next,sp_sl_work_m2,static_cast<size_t>(sv.parameters),1,sizeof(double),SpHost,1))return ml_schema::Status::Overflow;
    if(!slot_plan_put(next,sp_sl_work_aux,static_cast<size_t>(sv.auxiliary),1,sizeof(double),SpHost,1))return ml_schema::Status::Overflow;
    if(!slot_plan_put(next,sp_sl_work_lower,static_cast<size_t>(sv.spec.input),1,sizeof(double),SpHost,1))return ml_schema::Status::Overflow;
    if(!slot_plan_put(next,sp_sl_work_upper,static_cast<size_t>(sv.spec.input),1,sizeof(double),SpHost,1))return ml_schema::Status::Overflow;
    if(!slot_plan_put(next,sp_sl_work_frame,static_cast<size_t>(spec.frame_values),1,sizeof(double),SpHost,1))return ml_schema::Status::Overflow;
    if(!slot_plan_put(next,sp_backing_object,1,1,sizeof(SchemaArenaBacking),SpHost,0) ||
       !slot_plan_put(next,sp_layout_slots,next.layout.slots.capacity(),1,sizeof(ml_schema::SlotLayout),SpHost,0))
        return ml_schema::Status::Overflow;
    next.stride=stride;next.c_stage=c_stage;next.wire_doubles=wire_doubles;
    next.n_strata=n_strata;next.n_lanes=n_lanes;next.a_bytes=a_bytes;next.x_bytes=x_bytes;
    next.ret_elems=ret_elems_u;next.d_out=dout;next.st_comp=st_comp_u;next.n_tape_offsets=tape_offsets;
    next.n_rows=n_target;next.sender_rows=std::max<uint64_t>(1,n_target/static_cast<uint64_t>(n_ranks));
    next.cohort=std::min<uint64_t>(static_cast<uint64_t>(n_ranks-1),std::max<uint64_t>(1,n_target/64));
    next.current_constructor_complete=true;
    // Lazy vector capacities, EOF obligations and opaque driver overhead are not an admission bound.
    next.future_peak_complete=false;(void)is_owner;
    out=std::move(next);return ml_schema::Status::Ready;
}
#ifdef GIZMO_ML_STANDALONE_TEST
struct SlotStorageReport {
    uint64_t current_constructor[3]{}, reachable_constructor[3]{}, policy_constructor[3]{};
    uint64_t owner_slots=0, nonowner_slots=0, slots=0;
    uint64_t possible_collect=0, possible_receive_payload=0, possible_send_payload=0, possible_eof_headers=0;
    bool future_peak_complete=false;
};
// Inspection only, called after owner assignments and initial construction. Never an admission input.
[[maybe_unused]] static ml_schema::Status report_slot_storage(SlotStorageReport &out) {
    SlotStorageReport next{};
    for(const auto &sl:g_slots) {
        const auto &op=g_ops[static_cast<size_t>(sl.op_id)];
        if(op.deferred || !sl.active_backing)continue;
        SlotStoragePlan p{};
        const bool owner=sl.owner_rank==g_my_rank;
        const auto status=build_slot_storage_plan(op.agreed_shape.view(),op.spec,
            op.agreed_n_global_target,g_n_ranks,owner,sl.host_pinned_backing,p);
        if(status!=ml_schema::Status::Ready)return status;
        next.slots++;if(owner)next.owner_slots++;else next.nonowner_slots++;
        for(unsigned space=0;space<3;space++) {
            uint64_t reserved=0,policy=0;
            if(!slot_plan_add(next.current_constructor[space],p.bytes[space],next.current_constructor[space]) ||
               !slot_plan_mul(p.owner_bytes[0][space],4,reserved) ||
               !slot_plan_add(reserved,p.owner_bytes[1][space],policy) ||
               !slot_plan_add(next.policy_constructor[space],policy,next.policy_constructor[space]))
                return ml_schema::Status::Overflow;
            next.reachable_constructor[space]=next.current_constructor[space];
        }
        uint64_t row=0,rows=0,peer=0,payload=0,collect=0,eof=0;
        if(!slot_plan_mul(p.stride,sizeof(double),row) || !slot_plan_add(row,sizeof(SampleRowMeta),row) ||
           !slot_plan_mul(p.sender_rows,row,rows) || !slot_plan_add(sizeof(DataWireHeader),rows,peer))
            return ml_schema::Status::Overflow;
        if(owner) {
            if(!slot_plan_mul(p.n_rows,row,collect) ||
               !slot_plan_add(next.possible_collect,collect,next.possible_collect) ||
               !slot_plan_mul(peer,p.cohort,payload) || !slot_plan_mul(payload,2,payload) ||
               !slot_plan_add(next.possible_receive_payload,payload,next.possible_receive_payload))
                return ml_schema::Status::Overflow;
        } else {
            if(!slot_plan_mul(peer,2,payload) ||
               !slot_plan_add(next.possible_send_payload,payload,next.possible_send_payload) ||
               !slot_plan_mul(4,sizeof(DataWireHeader),eof) ||
               !slot_plan_add(next.possible_eof_headers,eof,next.possible_eof_headers))
                return ml_schema::Status::Overflow;
        }
    }
    // Pending send/reply vectors, publication growth, retired epochs, preparation overlap and
    // opaque event/allocator/driver storage have no proven bound here. Not usable for admission.
    next.future_peak_complete=false;out=next;return ml_schema::Status::Ready;
}

#endif
static bool allocate_slot_backing(SchemaSlotState &sl, const SchemaOpState &op, bool host_pinned)
{
    SlotStoragePlan storage_plan{};
    if(build_slot_storage_plan(op.agreed_shape.view(),op.spec,op.agreed_n_global_target,
            g_n_ranks,sl.owner_rank==g_my_rank,host_pinned,storage_plan)!=ml_schema::Status::Ready)return false;

    if(sl.retired_backings.size() > (size_t)ML_SCHEMA_MAX_RETIRED_BACKINGS) {
        g_stats.arena_deferred++;
        return false;
    }
    const ml_schema::ShapeView sv=op.agreed_shape.view();
    const uint64_t freeze_cols=storage_plan.stride;
    const uint64_t wire_doubles=storage_plan.wire_doubles;
    auto nb = std::make_unique<SchemaArenaBacking>();
    nb->resource_generation = sl.next_resource_gen++;
    nb->buffer_generation   = 1;
    nb->host_pinned         = host_pinned;
    nb->freeze_cols         = freeze_cols;
    nb->pub_wire_doubles    = wire_doubles;
    nb->layout=std::move(storage_plan.layout);
    nb->aux_layout=storage_plan.aux_layout;

    const size_t a_bytes=static_cast<size_t>(storage_plan.a_bytes);
    const size_t x_bytes=static_cast<size_t>(storage_plan.x_bytes);
    try {
        if(host_pinned) {
            nb->pin_arena = Kokkos::View<unsigned char*, PinnedSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_schema_pin_arena"), static_cast<size_t>(storage_plan.extents[sp_nb_pin_arena].count));
            nb->pin_aux   = Kokkos::View<unsigned char*, PinnedSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_schema_pin_aux"), static_cast<size_t>(storage_plan.extents[sp_nb_pin_aux].count));
            std::memset(nb->pin_arena.data(), 0, a_bytes);
            std::memset(nb->pin_aux.data(), 0, x_bytes);
            nb->pin_authority_back = Kokkos::View<ml_freeze::Control*, PinnedSpace>("ml_fr_pin_auth", static_cast<size_t>(storage_plan.extents[sp_nb_pin_authority_back].count));
            nb->pin_pool_ctrl_back = Kokkos::View<ml_freeze::PoolControl*, PinnedSpace>("ml_fr_pin_pctrl", static_cast<size_t>(storage_plan.extents[sp_nb_pin_pool_ctrl_back].count));
            for(int ab = 0; ab < 2; ab++) {
                nb->pin_retained_vals[ab] = Kokkos::View<double*, PinnedSpace>("ml_fr_pin_ret", static_cast<size_t>(storage_plan.extents[sp_nb_pin_retained_vals_ab].count));
            }
        } else {
            nb->dev_arena = Kokkos::View<unsigned char*, ExecSpace>("ml_schema_dev_arena", static_cast<size_t>(storage_plan.extents[sp_nb_dev_arena].count));
            nb->dev_aux   = Kokkos::View<unsigned char*, ExecSpace>("ml_schema_dev_aux", static_cast<size_t>(storage_plan.extents[sp_nb_dev_aux].count));
            nb->dev_authority = Kokkos::View<ml_freeze::Control*, ExecSpace>("ml_fr_dev_auth", static_cast<size_t>(storage_plan.extents[sp_nb_dev_authority].count));
            nb->dev_pool_ctrl = Kokkos::View<ml_freeze::PoolControl*, ExecSpace>("ml_fr_dev_pctrl", static_cast<size_t>(storage_plan.extents[sp_nb_dev_pool_ctrl].count));
            for(int ab = 0; ab < 2; ab++) {
                nb->dev_retained_vals[ab] = Kokkos::View<double*, ExecSpace>("ml_fr_dev_ret", static_cast<size_t>(storage_plan.extents[sp_nb_dev_retained_vals_ab].count));
            }
        }
        nb->pin_authority_stage     = Kokkos::View<ml_freeze::Control*, PinnedSpace>("ml_fr_stg_auth", static_cast<size_t>(storage_plan.extents[sp_nb_pin_authority_stage].count));
        nb->pin_pool_ctrl_stage     = Kokkos::View<ml_freeze::PoolControl*, PinnedSpace>("ml_fr_stg_pctrl", static_cast<size_t>(storage_plan.extents[sp_nb_pin_pool_ctrl_stage].count));
        nb->pin_pool_desc_stage     = Kokkos::View<ml_freeze::PoolDescriptor*, PinnedSpace>("ml_fr_stg_pdesc", static_cast<size_t>(storage_plan.extents[sp_nb_pin_pool_desc_stage].count));
        nb->pin_catalog_stage       = Kokkos::View<ml_freeze::CatalogEntry*, PinnedSpace>("ml_fr_stg_cat", static_cast<size_t>(storage_plan.extents[sp_nb_pin_catalog_stage].count));
        nb->pin_catalog_words_stage = Kokkos::View<ml_freeze::Count*, PinnedSpace>("ml_fr_stg_cwords", static_cast<size_t>(storage_plan.extents[sp_nb_pin_catalog_words_stage].count));
        nb->pin_completion          = Kokkos::View<ml_freeze::Completion*, PinnedSpace>("ml_fr_pin_comp", static_cast<size_t>(storage_plan.extents[sp_nb_pin_completion].count));

        nb->dev_split_rcpt   = Kokkos::View<SplitTHReceipt*, ExecSpace>("ml_split_dev_rcpt", static_cast<size_t>(storage_plan.extents[sp_nb_dev_split_rcpt].count));
        nb->pin_split_rcpt   = Kokkos::View<SplitTHReceipt*, PinnedSpace>("ml_split_pin_rcpt", static_cast<size_t>(storage_plan.extents[sp_nb_pin_split_rcpt].count));
        nb->dev_train_fault  = Kokkos::View<uint32_t*, ExecSpace>("ml_tr_dev_flt", static_cast<size_t>(storage_plan.extents[sp_nb_dev_train_fault].count));
        nb->pin_train_fault  = Kokkos::View<uint32_t*, PinnedSpace>("ml_tr_pin_flt", static_cast<size_t>(storage_plan.extents[sp_nb_pin_train_fault].count));
        nb->dev_w_sum        = Kokkos::View<double*, ExecSpace>("ml_tr_dev_wsum", static_cast<size_t>(storage_plan.extents[sp_nb_dev_w_sum].count));
        nb->dev_st_err_sq    = Kokkos::View<double*, ExecSpace>("ml_val_st_sq", static_cast<size_t>(storage_plan.extents[sp_nb_dev_st_err_sq].count));
        nb->dev_st_comp_se   = Kokkos::View<double*, ExecSpace>("ml_val_st_cse", static_cast<size_t>(storage_plan.extents[sp_nb_dev_st_comp_se].count));
        nb->dev_st_comp_bias = Kokkos::View<double*, ExecSpace>("ml_val_st_cbias", static_cast<size_t>(storage_plan.extents[sp_nb_dev_st_comp_bias].count));
        nb->dev_st_comp_max  = Kokkos::View<double*, ExecSpace>("ml_val_st_cmax", static_cast<size_t>(storage_plan.extents[sp_nb_dev_st_comp_max].count));
        nb->dev_st_comp_tgt2 = Kokkos::View<double*, ExecSpace>("ml_val_st_ctgt2", static_cast<size_t>(storage_plan.extents[sp_nb_dev_st_comp_tgt2].count));
        nb->dev_st_comp_lvl  = Kokkos::View<double*, ExecSpace>("ml_val_st_clvl", static_cast<size_t>(storage_plan.extents[sp_nb_dev_st_comp_lvl].count));
        nb->dev_st_comp_x    = Kokkos::View<double*, ExecSpace>("ml_val_st_cx", static_cast<size_t>(storage_plan.extents[sp_nb_dev_st_comp_x].count));
        nb->dev_st_comp_x2   = Kokkos::View<double*, ExecSpace>("ml_val_st_cx2", static_cast<size_t>(storage_plan.extents[sp_nb_dev_st_comp_x2].count));
        nb->dev_st_comp_ex   = Kokkos::View<double*, ExecSpace>("ml_val_st_cex", static_cast<size_t>(storage_plan.extents[sp_nb_dev_st_comp_ex].count));
        nb->dev_out_gates    = Kokkos::View<OutputGateSpec*, ExecSpace>("ml_val_dev_ogates", static_cast<size_t>(storage_plan.extents[sp_nb_dev_out_gates].count));
        nb->pin_out_gates    = Kokkos::View<OutputGateSpec*, PinnedSpace>("ml_val_pin_ogates", static_cast<size_t>(storage_plan.extents[sp_nb_pin_out_gates].count));
        nb->dev_st_cnt       = Kokkos::View<uint64_t*, ExecSpace>("ml_val_st_cnt", static_cast<size_t>(storage_plan.extents[sp_nb_dev_st_cnt].count));
        nb->dev_val_rcpt     = Kokkos::View<ValidationReceipt*, ExecSpace>("ml_val_dev_rcpt", static_cast<size_t>(storage_plan.extents[sp_nb_dev_val_rcpt].count));
        nb->pin_val_rcpt     = Kokkos::View<ValidationReceipt*, PinnedSpace>("ml_val_pin_rcpt", static_cast<size_t>(storage_plan.extents[sp_nb_pin_val_rcpt].count));
        nb->dev_tape_offsets = Kokkos::View<uint64_t*, ExecSpace>("ml_tape_offs", static_cast<size_t>(storage_plan.extents[sp_nb_dev_tape_offsets].count));
        nb->pin_pub_wire     = Kokkos::View<double*, PinnedSpace>("ml_pub_wire", static_cast<size_t>(storage_plan.extents[sp_nb_pin_pub_wire].count));
        nb->pin_pub_recv     = Kokkos::View<double*, PinnedSpace>("ml_pub_recv", static_cast<size_t>(storage_plan.extents[sp_nb_pin_pub_recv].count));
        nb->pin_pub_hdr      = Kokkos::View<ml_schema::ModelHeader*, PinnedSpace>("ml_pub_hdr", static_cast<size_t>(storage_plan.extents[sp_nb_pin_pub_hdr].count));
        nb->pin_enq_vals     = Kokkos::View<double*, PinnedSpace>("ml_enq_vals", static_cast<size_t>(storage_plan.extents[sp_nb_pin_enq_vals].count));
        nb->pin_enq_fmeta    = Kokkos::View<ml_freeze::RowMeta*, PinnedSpace>("ml_enq_fmeta", static_cast<size_t>(storage_plan.extents[sp_nb_pin_enq_fmeta].count));

        nb->arena_bytes = a_bytes;
        nb->aux_bytes   = x_bytes;
    } catch(...) {
        return false;
    }

    /* Bind ml_freeze workspace and prepare it exclusively on ExecSpace ONCE at init */
    if(ml_freeze::bind_aux(nb->aux_layout, nb->aux_ptr(), nb->aux_bytes, nb->freeze_ws) != ml_schema::Status::Ready) {
        nb->release_views();
        return false;
    }
    const ExecSpace init_ex{};
    if(ml_freeze::prepare_workspace(init_ex, nb->freeze_ws, sl.durable_attempt_watermark) != ml_schema::Status::Ready) {
        nb->release_views();
        return false;
    }

    /* Precompute layer tape offsets [0..nl] on host and upload once (keep alive past init_ex.fence!) */
    std::vector<uint64_t> h_offs(static_cast<size_t>(storage_plan.n_tape_offsets), 0ULL);
    {
        uint64_t off = sv.spec.input;
        for(uint64_t l = 0; l < sv.layers.count; l++) {
            h_offs[static_cast<size_t>(l + 1ULL)] = off;
            off += sv.layers.data[l].spec.output;
        }
        Kokkos::deep_copy(init_ex, nb->dev_tape_offsets,
            Kokkos::View<const uint64_t*, HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_offs.data(), h_offs.size()));
    }

    /* Copy layer descriptors into arena once */
    if(nb->layout.layers.count > 0 && sv.layers.count == nb->layout.layers.count) {
        auto *dst_layers = reinterpret_cast<ml_schema::Layer *>(
            static_cast<unsigned char *>(nb->arena_ptr()) + nb->layout.layers.byte_offset);
        if(host_pinned) {
            std::memcpy(dst_layers, sv.layers.data, static_cast<size_t>(sv.layers.count) * sizeof(ml_schema::Layer));
        } else {
            Kokkos::deep_copy(init_ex,
                Kokkos::View<ml_schema::Layer*, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(dst_layers, static_cast<size_t>(sv.layers.count)),
                Kokkos::View<const ml_schema::Layer*, HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(sv.layers.data, static_cast<size_t>(sv.layers.count)));
        }
    }
    init_ex.fence("ml_schema_init_backing");

    if(sl.active_backing) {
        sl.active_backing->retired = true;
        if(sl.active_backing->active_readers == 0 && !sl.pub_h2d_local_busy) {
            sl.active_backing->release_views();
        } else if(sl.retired_backings.size() < (size_t)ML_SCHEMA_MAX_RETIRED_BACKINGS) {
            sl.retired_backings.push_back(std::move(sl.active_backing));
        } else {
            g_stats.arena_deferred++;
            nb->release_views();
            return false;
        }
    }
    sl.active_backing = std::move(nb);
    sl.host_pinned_backing = host_pinned;
    sl.active_ab      = -1;
    sl.active_ab_rows = 0;

    /* Allocate double-buffered freeze_dev_stage[0..1] (width = freeze_cols, ml_freeze::RowMeta directly on device) */
    const uint64_t c_stage=storage_plan.c_stage;
    const uint64_t stride  = sv.sample_stride;
    for(int b = 0; b < 2; b++) {
        sl.stage[b].release();
        sl.stage[b].capacity            = c_stage;
        sl.stage[b].stride              = stride;
        sl.stage[b].freeze_cols         = freeze_cols;
        sl.stage[b].reserved            = 0;
        sl.stage[b].committed_rows      = 0;
        sl.stage[b].buffer_generation   = 1;
        sl.stage[b].source_generation   = 1;
        sl.stage[b].pool_rule_gen       = sl.rule_generation;
        sl.stage[b].pool_sampling_epoch = sl.sampling_epoch;
        sl.stage[b].pool_context_hash   = sl.active_context_hash;
        sl.stage[b].host_pinned         = host_pinned;
        try {
            if(host_pinned) {
                sl.stage[b].pin_vals  = Kokkos::View<double*, PinnedSpace>("ml_stage_pin_v", static_cast<size_t>(storage_plan.extents[sp_sl_stage_b_pin_vals].count));
                sl.stage[b].pin_fmeta = Kokkos::View<ml_freeze::RowMeta*, PinnedSpace>("ml_stage_pin_fm", static_cast<size_t>(storage_plan.extents[sp_sl_stage_b_pin_fmeta].count));
            } else {
                sl.stage[b].dev_vals  = Kokkos::View<double*, ExecSpace>("ml_stage_dev_v", static_cast<size_t>(storage_plan.extents[sp_sl_stage_b_dev_vals].count));
                sl.stage[b].dev_fmeta = Kokkos::View<ml_freeze::RowMeta*, ExecSpace>("ml_stage_dev_fm", static_cast<size_t>(storage_plan.extents[sp_sl_stage_b_dev_fmeta].count));
            }
        } catch(...) {
            return false;
        }
    }

    /* Precreate fixed R_ev = 16 GizmoGpuEvent ring + per-slot FREEZE/DAG/PUB events ONCE at init */
    for(int e = 0; e < ML_SCHEMA_RING_EVENTS_PER_SLOT; e++) {
        if(!sl.ring_ev_created[e]) {
            sl.ring_ev_created[e] = (sl.ring_ev[e].create() == 0);
        }
        sl.ring_ev_in_use[e] = false;
    }
    if(!sl.freeze_ev_created)     {sl.freeze_ev_created     = (sl.freeze_ev.create() == 0);}
    if(!sl.dag_ev_created)        {sl.dag_ev_created        = (sl.dag_ev.create() == 0);}
    if(!sl.pub_ev_created)        {sl.pub_ev_created        = (sl.pub_ev.create() == 0);}
    if(!sl.pub_h2d_ev_created)    {sl.pub_h2d_ev_created    = (sl.pub_h2d_ev.create() == 0);}
    if(!sl.dev_submit_ev_created) {sl.dev_submit_ev_created = (sl.dev_submit_ev.create() == 0);}
    sl.freeze_ev_pending = sl.split_ev_pending = sl.train_ev_pending = sl.val_ev_pending = sl.pub_ev_pending = false;
    sl.last_freeze_was_split = false;
    sl.pub_h2d_local_busy = sl.pub_h2d_local_ev_err = sl.pub_h2d_ev_valid = sl.pub_h2d_semantic_pending = false;
    sl.pub_h2d_dst_idx = -1;
    sl.pending_pub_idx = -1;
    sl.dev_submit_busy = sl.dev_submit_ev_valid = false;
    sl.dev_submit_from_fmeta = false;
    sl.pending_dev_submit_meta.clear();
    try {
        sl.pin_dev_submit_vals = Kokkos::View<double*, PinnedSpace>("ml_dev_sub_pin", static_cast<size_t>(storage_plan.extents[sp_sl_pin_dev_submit_vals].count));
        sl.pin_dev_submit_fmeta = Kokkos::View<ml_freeze::RowMeta*, PinnedSpace>("ml_dev_sub_fmeta", static_cast<size_t>(storage_plan.extents[sp_sl_pin_dev_submit_fmeta].count));
    } catch(...) {
        return false;
    }
    sl.pub_wire_host.assign(static_cast<size_t>(storage_plan.extents[sp_sl_pub_wire_host].count), 0.0);

    /* Initialize host checkpoint mirror buffers (training itself runs 100% on GPU!) */
    sl.work_params.assign(static_cast<size_t>(storage_plan.extents[sp_sl_work_params].count), 0.0);
    sl.work_m1.assign(static_cast<size_t>(storage_plan.extents[sp_sl_work_m1].count), 0.0);
    sl.work_m2.assign(static_cast<size_t>(storage_plan.extents[sp_sl_work_m2].count), 0.0);
    sl.work_aux.assign(static_cast<size_t>(storage_plan.extents[sp_sl_work_aux].count), 0.0);
    sl.work_lower.assign(static_cast<size_t>(storage_plan.extents[sp_sl_work_lower].count), -1.0e30);
    sl.work_upper.assign(static_cast<size_t>(storage_plan.extents[sp_sl_work_upper].count), 1.0e30);
    sl.work_frame.assign(static_cast<size_t>(storage_plan.extents[sp_sl_work_frame].count), 0.0);
    sl.work_adam_step = 0;
    sl.keep_adam      = false;
    sl.dev_work_ready = false;
    return true;
}

static int acquire_ring_event(SchemaSlotState &sl)
{
    for(int e = 0; e < ML_SCHEMA_RING_EVENTS_PER_SLOT; e++) {
        if(sl.ring_ev_created[e] && !sl.ring_ev_in_use[e]) {
            sl.ring_ev_in_use[e] = true;
            return e;
        }
    }
    return -1;
}

/* Progress contiguous leading run of completed FIFO entries on filling stage */
static bool progress_slot_fifo(SchemaSlotState &sl)
{
    StageBuffer &sb = sl.stage[sl.fill_idx];
    while(sb.fifo_count > 0) {
        const FifoEntry &fe = sb.fifo[sb.fifo_head];
        int ev_st = GIZMO_GPU_EVENT_COMPLETE;
        if(fe.event_idx >= 0 && fe.event_idx < ML_SCHEMA_RING_EVENTS_PER_SLOT &&
           sl.ring_ev_created[fe.event_idx]) {
            ev_st = sl.ring_ev[fe.event_idx].query();
        }
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
        if(sl.gslot >= 0 && sl.gslot < ML_SCHEMA_MAX_SLOTS_TOTAL) {
            const int inj = g_test_inject_fifo_order[sl.gslot];
            if(inj == 1 && sb.fifo_count >= 2 && fe.offset == 0) {
                /* Force entry 0 NOT_READY while entry 1 is COMPLETE: proves ordered commit! */
                ev_st = GIZMO_GPU_EVENT_NOT_READY;
            } else if(inj == 2) {
                g_test_inject_fifo_order[sl.gslot] = 0;
                ev_st = GIZMO_GPU_EVENT_ERROR;
            }
        }
#endif
        if(ev_st == GIZMO_GPU_EVENT_NOT_READY) {
            break; /* Strict contiguous leading run: NEVER advance past unfinished earlier entry! */
        }
        if(ev_st == GIZMO_GPU_EVENT_ERROR) {
            /* Commit ZERO rows, release errored ring event, retain producer stream for recovery! */
            if(fe.event_idx >= 0 && fe.event_idx < ML_SCHEMA_RING_EVENTS_PER_SLOT) {
                sl.last_prod_exec          = sl.ring_ev_exec[fe.event_idx];
                sl.prod_stream_unconfirmed = true;
                sl.ring_ev_in_use[fe.event_idx] = false;
            }
            sl.quarantined = true;
            return false;
        }
        /* Entry complete: advance committed_rows strictly if generation matches */
        if(fe.buffer_generation == sb.buffer_generation) {
            const uint64_t end_row = fe.offset + fe.n_rows;
            if(end_row > sb.committed_rows) {sb.committed_rows = end_row;}
        }
        if(fe.event_idx >= 0 && fe.event_idx < ML_SCHEMA_RING_EVENTS_PER_SLOT) {
            sl.ring_ev_in_use[fe.event_idx] = false;
        }
        if(fe.source_kind == 2) {
            sl.collecting_upload_busy = false;
            sl.collecting_vals.clear();
            sl.collecting_meta.clear();
            sl.staged_rows_at_owner = 0;
        }
        sb.fifo_head = (sb.fifo_head + 1) % ML_SCHEMA_FIFO_DEPTH;
        sb.fifo_count--;
    }
    /* Auto-reset quiescent StageBuffer if its encoding context became stale while in-flight */
    if(!sl.sealing && sb.reserved == sb.committed_rows && sb.reserved > 0 &&
       sl.active_context_hash != 0ULL && sb.pool_context_hash != sl.active_context_hash) {
        sb.reserved            = 0;
        sb.committed_rows      = 0;
        sb.buffer_generation++;
        sb.source_generation++;
        sb.pool_rule_gen       = sl.rule_generation;
        sb.pool_sampling_epoch = sl.sampling_epoch;
        sb.pool_context_hash   = sl.active_context_hash;
    }
    return true;
}

/* Reserve & enqueue rows into filling stage[fill_idx] with ring-event FIFO tracking.
 * source_kind: 0=owner_local (excess dropped & counted in stage_drops),
 *              1=recv_pool (held to retry after swap),
 *              2=collecting_train (held to retry after swap, NEVER dropped!). */
static bool enqueue_into_filling_stage(SchemaSlotState &sl,
                                       const double *vals_src, bool vals_on_device,
                                       const SampleRowMeta *meta_src, uint64_t n_rows,
                                       int source_kind, int recv_pool_idx,
                                       const ExecSpace &prod_exec)
{
    if(n_rows == 0) {return true;}
    StageBuffer &sb = sl.stage[sl.fill_idx];
    if(sl.quarantined || sl.sealing ||
       sb.fifo_count >= ML_SCHEMA_FIFO_DEPTH ||
       sb.reserved + n_rows > sb.capacity) {
        if(source_kind == 0) {
            g_stats.stage_drops += static_cast<long long>(n_rows);
        }
        return false;
    }
    const int eidx = acquire_ring_event(sl);
    if(eidx < 0) {
        if(source_kind == 0) {
            g_stats.stage_drops += static_cast<long long>(n_rows);
        }
        return false;
    }
    const uint64_t off         = sb.reserved;
    const uint64_t stride      = sb.stride;
    const uint64_t freeze_cols = sb.freeze_cols;
    if(!sl.active_backing || stride == 0 || freeze_cols != stride) {
        sl.ring_ev_in_use[eidx] = false;
        return false;
    }
    if(sb.reserved == 0) {
        sb.pool_rule_gen       = sl.rule_generation;
        sb.pool_sampling_epoch = sl.sampling_epoch;
        sb.pool_context_hash   = sl.active_context_hash;
    } else if(sb.pool_context_hash != sl.active_context_hash) {
        /* Reject mixing rows from an incompatible encoding frame into a live stage buffer */
        sl.ring_ev_in_use[eidx] = false;
        g_stats.stage_drops += static_cast<long long>(n_rows);
        return false;
    }
    const uint64_t n_strata = static_cast<uint64_t>(std::max(1, g_ops[static_cast<size_t>(sl.op_id)].spec.n_strata));

    /* Pack native FrozenRule v2 ml_freeze::RowMeta (with ti_begin, dti, weight) directly into pinned staging */
    ml_freeze::RowMeta *fm_pin = sl.active_backing->pin_enq_fmeta.data() + off;
    double *v_pin              = sl.active_backing->pin_enq_vals.data() + off * freeze_cols;

    long long inelig_rows = 0LL;
    for(uint64_t r = 0; r < n_rows; r++) {
        const SampleRowMeta &rm = meta_src[r];
        if((rm.flags & ml_freeze::Eligible) == 0u) {inelig_rows++;}
        ml_freeze::RowMeta fm{};
        fm.observation     = rm.observation;
        fm.group           = rm.group;
        fm.route           = rm.route % n_strata;
        fm.rule_generation = sb.pool_rule_gen;
        fm.flags           = rm.flags & ml_freeze::Eligible;
        fm.ti_begin        = rm.ti_begin;
        fm.dti             = rm.dti;
        fm.weight          = rm.weight;
        fm_pin[r]          = fm;

        if(!vals_on_device) {
            double *dst_r = v_pin + r * freeze_cols;
            std::memcpy(dst_r, vals_src + r * stride, static_cast<size_t>(stride) * sizeof(double));
            dst_r[stride - 1ULL] = rm.weight; /* canonical weight column in ml_schema::sample_stride */
        } else {
            v_pin[r * freeze_cols + (stride - 1ULL)] = rm.weight;
        }
    }

    /* Enqueue async H2D or producer-stream GPU gather on prod_exec and record ring event on THAT exact instance */
    try {
        if(sb.host_pinned) {
            std::memcpy(sb.pin_fmeta.data() + off, fm_pin, static_cast<size_t>(n_rows) * sizeof(ml_freeze::RowMeta));
            if(vals_on_device) {
                double *dst = sb.pin_vals.data() + off * freeze_cols;
                const ml_freeze::RowMeta *fm_dev = sb.pin_fmeta.data() + off;
                Kokkos::parallel_for("ml_schema_stage_gather_pin",
                    Kokkos::RangePolicy<ExecSpace>(prod_exec, 0, static_cast<int64_t>(n_rows)),
                    KOKKOS_LAMBDA(const int64_t r) {
                        const uint64_t ur = static_cast<uint64_t>(r);
                        for(uint64_t c = 0; c + 1ULL < stride; c++) {
                            dst[ur * freeze_cols + c] = vals_src[ur * stride + c];
                        }
                        dst[ur * freeze_cols + (stride - 1ULL)] = fm_dev[ur].weight;
                    });
            } else {
                std::memcpy(sb.pin_vals.data() + off * freeze_cols, v_pin,
                            static_cast<size_t>(n_rows * freeze_cols) * sizeof(double));
            }
        } else {
            Kokkos::deep_copy(prod_exec,
                Kokkos::View<ml_freeze::RowMeta*, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                    sb.dev_fmeta.data() + off, static_cast<size_t>(n_rows)),
                Kokkos::View<const ml_freeze::RowMeta*, PinnedSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                    fm_pin, static_cast<size_t>(n_rows)));
            if(vals_on_device) {
                double *dst = sb.dev_vals.data() + off * freeze_cols;
                const ml_freeze::RowMeta *fm_dev = sb.dev_fmeta.data() + off;
                Kokkos::parallel_for("ml_schema_stage_gather_dev",
                    Kokkos::RangePolicy<ExecSpace>(prod_exec, 0, static_cast<int64_t>(n_rows * stride)),
                    KOKKOS_LAMBDA(const int64_t idx) {
                        const uint64_t r = static_cast<uint64_t>(idx) / stride;
                        const uint64_t c = static_cast<uint64_t>(idx) % stride;
                        dst[r * freeze_cols + c] = (c + 1ULL < stride)
                                                 ? vals_src[r * stride + c]
                                                 : fm_dev[r].weight;
                    });
            } else {
                Kokkos::deep_copy(prod_exec,
                    Kokkos::View<double*, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                        sb.dev_vals.data() + off * freeze_cols, static_cast<size_t>(n_rows * freeze_cols)),
                    Kokkos::View<const double*, PinnedSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                        v_pin, static_cast<size_t>(n_rows * freeze_cols)));
            }
        }
    } catch(...) {
        /* Partial enqueue may still be running on prod_exec: retain exact producer execution space & quarantine! */
        sl.prod_stream_unconfirmed = true;
        sl.last_prod_exec          = prod_exec;
        sl.quarantined             = true;
        return false;
    }

    sl.ring_ev_exec[eidx] = prod_exec;
    if(sl.ring_ev[eidx].record(prod_exec) != 0) {
        sl.ring_ev_in_use[eidx]    = false;
        sl.prod_stream_unconfirmed = true;
        sl.last_prod_exec          = prod_exec;
        sl.quarantined             = true;
        return false;
    }

    if(sl.holdout_mode == HoldoutMode::LineageHash) {
        record_attrition_local(sl.gslot, inelig_rows, static_cast<long long>(n_rows));
    }

    const int tail = (sb.fifo_head + sb.fifo_count) % ML_SCHEMA_FIFO_DEPTH;
    sb.fifo[tail] = FifoEntry{off, n_rows, sb.buffer_generation, eidx, source_kind, recv_pool_idx};
    sb.fifo_count++;
    sb.reserved += n_rows;
    return true;
}

/* Retire old-epoch transport requests into bounded retirement table (<= 2 retired epochs) */
static bool retire_epoch_transport(SchemaSlotState &sl)
{
    int free_idx = -1;
    for(int r = 0; r < ML_SCHEMA_MAX_RETIRED_EPOCHS; r++) {
        if(!sl.retired_epochs[r].active) {free_idx = r; break;}
    }
    if(free_idx < 0) {
        g_stats.retire_table_defers++;
        return false;
    }
    RetiredEpochEntry &re = sl.retired_epochs[free_idx];
    re = RetiredEpochEntry{};
    re.epoch_tag = sl.cur_epoch_tag;
    bool any = false;

    for(int p = 0; p < 2; p++) {
        OwnerRecvPool &rp = sl.recv_pool[p];
        if(!rp.in_use) {continue;}
        bool pool_credit_any = false;
        bool pool_recv_any   = false;
        for(size_t k = 0; k < rp.credit_reqs.size(); k++) {
            if(rp.credit_reqs[k] != MPI_REQUEST_NULL) {
                re.reqs.push_back(rp.credit_reqs[k]);
                re.is_recv.push_back(0u);
                re.is_credited.push_back(1u);
                re.tags.push_back(rp.credit_tags[k]);
                rp.credit_reqs[k] = MPI_REQUEST_NULL;
                pool_credit_any = true;
                any = true;
            }
            if(rp.recv_reqs[k] != MPI_REQUEST_NULL) {
                if(!rp.credited[k]) {
                    MPI_Cancel(&rp.recv_reqs[k]); /* Provably uncredited: cancel immediately */
                }
                re.reqs.push_back(rp.recv_reqs[k]);
                re.is_recv.push_back(1u);
                re.is_credited.push_back(rp.credited[k]);
                re.tags.push_back(rp.data_tags[k]);
                rp.recv_reqs[k] = MPI_REQUEST_NULL;
                pool_recv_any = true;
                any = true;
            }
        }
        if(pool_credit_any && !rp.credit_msgs.empty()) {
            /* Preserve heap backing of in-flight credit MPI_Isend payloads until completion! */
            re.owned_credit_msgs.push_back(new std::vector<CreditMsg>(std::move(rp.credit_msgs)));
        }
        if(pool_recv_any && rp.buf) {
            re.owned_bufs.push_back(rp.buf);
            const size_t old_cap = rp.cap_bytes;
            rp.buf = old_cap > 0 ? std::malloc(old_cap) : nullptr;
            rp.cap_bytes = rp.buf ? old_cap : 0;
        }
        rp.in_use = false;
        rp.h2d_busy = false;
        rp.n_posted = 0;
        rp.credit_reqs.clear(); rp.recv_reqs.clear();
        rp.peer_ranks.clear(); rp.credit_tags.clear(); rp.data_tags.clear();
        rp.credit_msgs.clear(); rp.credited.clear(); rp.reply_done.clear(); rp.credit_done.clear();
    }
    for(int s = 0; s < 2; s++) {
        if(sl.send_slot[s].in_flight && sl.send_slot[s].req != MPI_REQUEST_NULL) {
            re.reqs.push_back(sl.send_slot[s].req);
            re.is_recv.push_back(0u);
            re.is_credited.push_back(1u);
            re.tags.push_back(sl.send_slot[s].data_tag);
            if(sl.send_slot[s].buf) {
                re.owned_bufs.push_back(sl.send_slot[s].buf);
                const size_t old_cap = sl.send_slot[s].cap_bytes;
                sl.send_slot[s].buf = old_cap > 0 ? std::malloc(old_cap) : nullptr;
                sl.send_slot[s].cap_bytes = sl.send_slot[s].buf ? old_cap : 0;
            }
            sl.send_slot[s].req = MPI_REQUEST_NULL;
            sl.send_slot[s].in_flight = false;
            any = true;
        }
    }
    re.active = any;
    sl.cur_epoch_tag++;
    return true;
}

static void progress_retired_epochs(SchemaSlotState &sl)
{
    for(int r = 0; r < ML_SCHEMA_MAX_RETIRED_EPOCHS; r++) {
        RetiredEpochEntry &re = sl.retired_epochs[r];
        if(!re.active) {continue;}
        bool any_left = false;
        for(size_t k = 0; k < re.reqs.size(); k++) {
            if(re.reqs[k] == MPI_REQUEST_NULL) {continue;}
            int flag = 0;
            MPI_Status st{};
            MPI_Test(&re.reqs[k], &flag, &st);
            if(flag) {
                if(re.is_recv[k] && !re.is_credited[k]) {
                    int cancelled = 0;
                    MPI_Test_cancelled(&st, &cancelled);
                    (void)cancelled;
                }
                tag_mark_live(re.tags[k], false);
                re.reqs[k] = MPI_REQUEST_NULL;
            } else {
                any_left = true;
            }
        }
        if(!any_left) {
            for(void *p : re.owned_bufs) {std::free(p);}
            for(auto *cm : re.owned_credit_msgs) {delete cm;}
            re = RetiredEpochEntry{};
        }
    }
}

/* Trigger one-way LineageHash -> TemporalBlock transition */
static void trigger_temporal_block_transition(SchemaSlotState &sl)
{
    if(sl.holdout_mode == HoldoutMode::TemporalBlock) {
        sl.pending_tb_transition = false;
        return;
    }
    if(!retire_epoch_transport(sl)) {
        /* Defer mode switch until a retirement slot frees up so cur_epoch_tag advances cleanly */
        g_transport_active       = true;
        sl.pending_tb_transition = true;
        return;
    }
    sl.pending_tb_transition = false;
    g_transport_active       = true;
    sl.holdout_mode     = HoldoutMode::TemporalBlock;
    sl.sampling_epoch++;
    sl.rule_generation++;
    sl.collecting_train = true;
    sl.has_split_tick   = false;
    sl.split_tick       = 0;
    sl.window_dti_max   = 0;
    sl.staged_rows_at_owner = 0;
    sl.collecting_vals.clear();
    sl.collecting_meta.clear();
    sl.collecting_upload_pending = false;
    sl.collecting_upload_busy    = false;
    g_stats.holdout_mode = static_cast<uint32_t>(HoldoutMode::TemporalBlock);
}

/* Bound collecting_train staging strictly to agreed_n_global_target (<= sb.capacity/2)
 * using reproducible simple random sampling without replacement (Knuth Algorithm S), so every
 * row has exact uniform inclusion probability pi = remain / n_rows and exact HT weight n_rows / remain. */
static uint64_t append_to_collecting_train(SchemaSlotState &sl, const SchemaOpState &op,
                                           const double *vals, const SampleRowMeta *meta,
                                           uint64_t n_rows)
{
    if(!sl.collecting_train || !vals || !meta || n_rows == 0ULL) {return 0ULL;}
    const uint64_t cap = op.agreed_n_global_target;
    if(sl.staged_rows_at_owner >= cap) {return 0ULL;}
    const uint64_t remain = cap - sl.staged_rows_at_owner;
    const uint64_t stride = op.agreed_shape.view().sample_stride;
    if(n_rows <= remain) {
        sl.collecting_vals.insert(sl.collecting_vals.end(), vals, vals + n_rows * stride);
        sl.collecting_meta.insert(sl.collecting_meta.end(), meta, meta + n_rows);
        sl.staged_rows_at_owner += n_rows;
        return n_rows;
    }
    const double w_scale = static_cast<double>(n_rows) / static_cast<double>(remain);
    sl.collecting_vals.reserve(static_cast<size_t>((sl.staged_rows_at_owner + remain) * stride));
    sl.collecting_meta.reserve(static_cast<size_t>(sl.staged_rows_at_owner + remain));
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ sl.sampling_epoch ^
                   (sl.rule_generation * 0xbf58476d1ce4e5b9ULL) ^
                   (sl.staged_rows_at_owner * 0x94d049bb133111ebULL) ^
                   (n_rows ^ (static_cast<uint64_t>(sl.gslot + 1) << 48));
    auto next_u64 = [&rng]() -> uint64_t {
        rng += 0x9e3779b97f4a7c15ULL;
        uint64_t z = rng;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    uint64_t kept = 0ULL;
    for(uint64_t i = 0; i < n_rows && kept < remain; i++) {
        const uint64_t rem_pop = n_rows - i;
        const uint64_t rem_need = remain - kept;
        /* Rejection-sampled uniform integer in [0, rem_pop) */
        const uint64_t threshold = (0ULL - rem_pop) % rem_pop;
        uint64_t r = next_u64();
        while(r < threshold) {r = next_u64();}
        if((r % rem_pop) < rem_need) {
            const double *v_row = vals + i * stride;
            sl.collecting_vals.insert(sl.collecting_vals.end(), v_row, v_row + stride);
            SampleRowMeta rm = meta[i];
            rm.weight *= w_scale;
            sl.collecting_meta.push_back(rm);
            kept++;
        }
    }
    sl.staged_rows_at_owner += kept;
    return kept;
}

/* Mint first TemporalBlock split_tick once staged_rows_at_owner >= N_global_target */
static void maybe_mint_collecting_train(SchemaSlotState &sl, const SchemaOpState &op)
{
    if(!sl.collecting_train || sl.collecting_upload_busy || sl.collecting_upload_pending) {return;}
    if(sl.staged_rows_at_owner < op.agreed_n_global_target) {return;}
    const uint64_t minted = std::max(sl.prev_split_tick, sl.last_ti_current);
    sl.collecting_train = false;
    sl.has_split_tick   = true;
    sl.split_tick       = minted;
    sl.prev_split_tick  = minted;
    sl.split_time       = sl.last_sim_time;
    sl.window_dti_max   = 0;
    sl.rule_generation++;
    /* If filling stage is quiescent with stale pre-transition rows, reset it cleanly before upload */
    (void)progress_slot_fifo(sl);
    StageBuffer &fb = sl.stage[sl.fill_idx];
    if(!sl.sealing && fb.reserved == fb.committed_rows && fb.reserved > 0 &&
       fb.pool_rule_gen != sl.rule_generation) {
        fb.reserved            = 0;
        fb.committed_rows      = 0;
        fb.buffer_generation++;
        fb.source_generation++;
        fb.pool_rule_gen       = sl.rule_generation;
        fb.pool_sampling_epoch = sl.sampling_epoch;
        fb.pool_context_hash   = sl.active_context_hash;
    }
    /* Stamp minted rule_generation onto all staged rows & mark upload pending (retry if stage full!) */
    sl.collecting_upload_pending = true;
    const ExecSpace &ex = schema_bg_exec();
    if(enqueue_into_filling_stage(sl, sl.collecting_vals.data(), false,
                                  sl.collecting_meta.data(), sl.staged_rows_at_owner,
                                  /*source_kind=*/2, -1, ex)) {
        sl.collecting_upload_pending = false;
        sl.collecting_upload_busy    = true;
    }
}

/* Advance split_tick at completed FREEZE->TRAIN->VALIDATE->PUBLISH boundary */
static void maybe_advance_split_tick_after_attempt(SchemaSlotState &sl)
{
    if(sl.holdout_mode != HoldoutMode::TemporalBlock || !sl.has_split_tick) {return;}
    bool all_train_strata_cert = true;
    const int n_st = std::min(ML_SCHEMA_MAX_STRATA,
                              std::max(1, g_ops[sl.op_id].spec.n_strata));
    for(int s = 0; s < n_st; s++) {
        if(sl.stratum_train_cnt[s] > 0 && sl.stratum_holdout_cnt[s] < (uint64_t)ML_SCHEMA_MIN_HOLDOUT_STRATUM) {
            all_train_strata_cert = false;
            sl.stratum_uncert_streak[s]++;
            if(sl.stratum_uncert_streak[s] > 4u) {g_stats.strata_uncert_gt_n++;}
        } else if(sl.stratum_holdout_cnt[s] >= (uint64_t)ML_SCHEMA_MIN_HOLDOUT_STRATUM) {
            sl.stratum_uncert_streak[s] = 0u;
        }
    }
    if(should_advance_split_tick(all_train_strata_cert, sl.last_highest_bin,
                                 sl.window_dti_max, sl.split_tick, sl.gap_steps,
                                 sl.last_ti_current)) {
        if(valid_temporal_split_successor(sl.split_tick, sl.last_ti_current)) {
            sl.split_tick      = sl.last_ti_current;
            sl.prev_split_tick = sl.split_tick;
            sl.split_time      = sl.last_sim_time;
            sl.window_dti_max  = 0;
            sl.rule_generation++;
            g_stats.split_tick_advances++;
        }
    }
}

/* ---- Typed Slice Helper & Real GPU FREEZE / SPLIT_TH / TRAIN / VALIDATE / PUBLISH ---- */
template<class T>
static inline T *slice_ptr(unsigned char *base, ml_schema::Slice<T> s)
{
    return (base && s.count > 0) ? reinterpret_cast<T *>(base + s.byte_offset) : nullptr;
}

static inline bool same_attempt_identity(const ml_freeze::AttemptIdentity &a,
                                         const ml_freeze::AttemptIdentity &b)
{
    return a.logical_operator    == b.logical_operator    &&
           a.shape_epoch         == b.shape_epoch         &&
           a.request             == b.request             &&
           a.attempt             == b.attempt             &&
           a.resource_generation == b.resource_generation &&
           a.buffer_generation   == b.buffer_generation   &&
           a.source_generation   == b.source_generation   &&
           a.sampling_epoch      == b.sampling_epoch      &&
           a.rule_generation     == b.rule_generation     &&
           a.catalog_generation  == b.catalog_generation;
}

/* Prepare ml_freeze pools/catalog/authority on bg_exec and invoke REAL ml_freeze::begin() */
static bool freeze_begin_device(SchemaSlotState &sl, const SchemaOpState &op, const ExecSpace &bg_exec)
{
    if(!sl.active_backing) {return false;}
    SchemaArenaBacking &bk = *sl.active_backing;
    const ml_schema::ShapeView sv = op.agreed_shape.view();
    const int pin_idx = 1 - sl.fill_idx;
    const StageBuffer &pb = sl.stage[pin_idx];
    const uint64_t pin_rows = pb.committed_rows;
    const uint64_t freeze_cols = bk.freeze_cols;
    const uint64_t retained = op.agreed_n_global_target;
    const uint64_t n_strata = static_cast<uint64_t>(std::max(1, op.spec.n_strata));
    if(pin_rows == 0 || freeze_cols != sv.sample_stride) {return false;}

    const bool is_tb = (sl.holdout_mode == HoldoutMode::TemporalBlock);
    if(is_tb && !sl.has_split_tick) {return false;}
    ml_freeze::FrozenRule rule{};
    rule.schema             = sv.spec.schema  ? sv.spec.schema  : 1ULL;
    rule.units              = sv.spec.units   ? sv.spec.units   : 1ULL;
    rule.context            = sl.active_context_hash ? sl.active_context_hash : (sv.spec.context ? sv.spec.context : 1ULL);
    rule.group_namespace    = 1ULL;
    rule.operator_salt      = static_cast<uint64_t>(sl.op_id + 1) * 0x9E3779B97F4A7C15ULL;
    rule.priority_salt      = 0xBF58476D1CE4E5B9ULL;
    rule.version            = 2ULL;
    rule.rule_generation    = sl.rule_generation ? sl.rule_generation : 1ULL;
    rule.sampling_epoch     = pb.pool_sampling_epoch ? pb.pool_sampling_epoch : (sl.sampling_epoch ? sl.sampling_epoch : 1ULL);
    rule.catalog_generation = 1ULL;
    rule.holdout_fraction   = op.spec.holdout_fraction;
    rule.partition_mode     = is_tb ? ml_freeze::PartitionMode::TemporalBlock : ml_freeze::PartitionMode::LineageHash;
    rule.split_tick         = is_tb ? sl.split_tick : 0ULL;
    rule.gap_steps          = sl.gap_steps;

    ml_freeze::FrozenRule p0_rule = rule;
    p0_rule.rule_generation = pb.pool_rule_gen ? pb.pool_rule_gen : rule.rule_generation;

    ml_freeze::PoolControl p0{};
    p0.values              = pb.vals_ptr();
    p0.metadata            = pb.fmeta_ptr();
    p0.rows                = pin_rows;
    p0.row_stride          = freeze_cols;
    p0.columns             = freeze_cols;
    p0.value_elements      = pb.capacity * freeze_cols;
    p0.metadata_count      = pb.capacity;
    p0.source_identity     = 1ULL;
    p0.resource_generation = bk.resource_generation;
    p0.buffer_generation   = pb.buffer_generation;
    p0.source_generation   = pb.source_generation;
    p0.schema              = rule.schema;
    p0.units               = rule.units;
    p0.context             = pb.pool_context_hash ? pb.pool_context_hash : (sv.spec.context ? sv.spec.context : 1ULL);
    sl.active_attempt_ctx_hash = p0.context;
    p0.topology_epoch      = sl.active_topology_ep;
    p0.rule                = p0_rule;
    p0.flags               = ml_freeze::pool_ready | ml_freeze::pool_new;

    uint64_t n_pools    = 1ULL;
    uint64_t total_rows = pin_rows;
    const int dst_ab    = (sl.active_ab == 0) ? 1 : 0;

    bk.pin_pool_ctrl_stage(0) = p0;
    bk.pin_pool_desc_stage(0) = ml_freeze::PoolDescriptor{bk.pool_ctrl_ptr() + 0, p0, 0ULL};

    if(sl.active_ab >= 0 && sl.active_ab_rows > 0 &&
       ml_freeze::valid_successor(sl.active_ab_rule, rule) &&
       pin_rows + sl.active_ab_rows <= bk.aux_layout.rows) {
        ml_freeze::PoolControl p1{};
        p1.values              = bk.retained_vals_ptr(sl.active_ab);
        p1.metadata            = bk.freeze_ws.retained[sl.active_ab].data;
        p1.rows                = sl.active_ab_rows;
        p1.row_stride          = freeze_cols;
        p1.columns             = freeze_cols;
        p1.value_elements      = retained * freeze_cols;
        p1.metadata_count      = retained;
        p1.source_identity     = 2ULL;
        p1.resource_generation = bk.resource_generation;
        p1.buffer_generation   = 1ULL;
        p1.source_generation   = 1ULL;
        p1.schema              = rule.schema;
        p1.units               = rule.units;
        p1.context             = rule.context;
        p1.topology_epoch      = sl.active_topology_ep;
        p1.rule                = sl.active_ab_rule;
        p1.flags               = ml_freeze::pool_ready;
        bk.pin_pool_ctrl_stage(1) = p1;
        bk.pin_pool_desc_stage(1) = ml_freeze::PoolDescriptor{bk.pool_ctrl_ptr() + 1, p1, pin_rows};
        n_pools = 2ULL;
        total_rows += sl.active_ab_rows;
    }

    /* Populate strictly sorted CatalogEntry[0..n_strata-1] summing to <= retained */
    const uint64_t q_base = retained / n_strata;
    const uint64_t q_rem  = retained % n_strata;
    for(uint64_t s = 0; s < n_strata; s++) {
        const uint64_t q_s = q_base + (s < q_rem ? 1ULL : 0ULL);
        uint64_t h_q = 0ULL;
        if(q_s >= 2ULL && rule.holdout_fraction > 0.0) {
            h_q = std::max<uint64_t>(1ULL, static_cast<uint64_t>(std::floor(static_cast<double>(q_s) * rule.holdout_fraction + 0.5)));
            if(h_q >= q_s) {h_q = q_s / 2ULL;}
        }
        ml_freeze::CatalogEntry ce{};
        ce.identity_begin = s;
        ce.identity_words = 1ULL;
        ce.train_quota    = q_s - h_q;
        ce.holdout_quota  = h_q;
        bk.pin_catalog_stage(static_cast<size_t>(s))       = ce;
        bk.pin_catalog_words_stage(static_cast<size_t>(s)) = s;
    }

    if(sl.freeze_ws_needs_reprep) {
        /* Re-prepare with pre-increment watermark BEFORE taking the next attempt id so
         * ml_freeze::begin accepts attempt = watermark + 1 > cursor.attempt! */
        if(ml_freeze::prepare_workspace(bg_exec, bk.freeze_ws, sl.durable_attempt_watermark) != ml_schema::Status::Ready) {
            return false;
        }
        sl.freeze_ws_needs_reprep = false;
    }

    ml_freeze::Control expected{};
    expected.identity.logical_operator    = static_cast<uint64_t>(sl.op_id + 1);
    expected.identity.shape_epoch         = op.logical_shape_epoch;
    expected.identity.request             = sl.active_request_tok;
    expected.identity.attempt             = ++sl.durable_attempt_watermark;
    expected.identity.resource_generation = bk.resource_generation;
    expected.identity.buffer_generation   = pb.buffer_generation;
    expected.identity.source_generation   = pb.source_generation;
    expected.identity.sampling_epoch      = rule.sampling_epoch;
    expected.identity.rule_generation     = rule.rule_generation;
    expected.identity.catalog_generation  = rule.catalog_generation;
    expected.rule               = rule;
    expected.rows               = total_rows;
    expected.flags              = ml_freeze::attempt_ready;
    expected.arena              = bk.aux_ptr();
    expected.arena_bytes        = bk.aux_bytes;
    expected.execution_instance = bg_exec.impl_instance_id();
    expected.topology_epoch     = sl.active_topology_ep;
    expected.pools              = bk.freeze_ws.pools.data;
    expected.pool_count         = n_pools;
    expected.catalog            = bk.freeze_ws.catalog.data;
    expected.catalog_words      = bk.freeze_ws.catalog_words.data;
    expected.strata             = n_strata;
    expected.catalog_word_count = n_strata;
    expected.columns            = freeze_cols;
    expected.successor_values   = bk.retained_vals_ptr(dst_ab);
    expected.successor_metadata = bk.freeze_ws.retained[dst_ab].data;
    expected.successor_capacity = retained;
    expected.successor_elements = retained * freeze_cols;

    bk.pin_authority_stage(0) = expected;

    /* Async H2D directory + authority upload strictly on bg_exec BEFORE ml_freeze::begin */
    if(bk.host_pinned) {
        std::memcpy(bk.pool_ctrl_ptr(), bk.pin_pool_ctrl_stage.data(), static_cast<size_t>(n_pools) * sizeof(ml_freeze::PoolControl));
        std::memcpy(bk.freeze_ws.pools.data, bk.pin_pool_desc_stage.data(), static_cast<size_t>(n_pools) * sizeof(ml_freeze::PoolDescriptor));
        std::memcpy(bk.freeze_ws.catalog.data, bk.pin_catalog_stage.data(), static_cast<size_t>(n_strata) * sizeof(ml_freeze::CatalogEntry));
        std::memcpy(bk.freeze_ws.catalog_words.data, bk.pin_catalog_words_stage.data(), static_cast<size_t>(n_strata) * sizeof(ml_freeze::Count));
        *bk.authority_ptr() = expected;
    } else {
        Kokkos::deep_copy(bg_exec,
            Kokkos::View<ml_freeze::PoolControl*, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(bk.pool_ctrl_ptr(), static_cast<size_t>(n_pools)),
            Kokkos::View<const ml_freeze::PoolControl*, PinnedSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(bk.pin_pool_ctrl_stage.data(), static_cast<size_t>(n_pools)));
        Kokkos::deep_copy(bg_exec,
            Kokkos::View<ml_freeze::PoolDescriptor*, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(bk.freeze_ws.pools.data, static_cast<size_t>(n_pools)),
            Kokkos::View<const ml_freeze::PoolDescriptor*, PinnedSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(bk.pin_pool_desc_stage.data(), static_cast<size_t>(n_pools)));
        Kokkos::deep_copy(bg_exec,
            Kokkos::View<ml_freeze::CatalogEntry*, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(bk.freeze_ws.catalog.data, static_cast<size_t>(n_strata)),
            Kokkos::View<const ml_freeze::CatalogEntry*, PinnedSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(bk.pin_catalog_stage.data(), static_cast<size_t>(n_strata)));
        Kokkos::deep_copy(bg_exec,
            Kokkos::View<ml_freeze::Count*, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(bk.freeze_ws.catalog_words.data, static_cast<size_t>(n_strata)),
            Kokkos::View<const ml_freeze::Count*, PinnedSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(bk.pin_catalog_words_stage.data(), static_cast<size_t>(n_strata)));
        Kokkos::deep_copy(bg_exec,
            Kokkos::View<ml_freeze::Control*, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(bk.authority_ptr(), 1),
            bk.pin_authority_stage);
    }

    sl.freeze_dst_ab = dst_ab;
    sl.freeze_submission = ml_freeze::Submission{bk.freeze_ws, bk.authority_ptr(), expected};
    if(ml_freeze::begin(bg_exec, sl.freeze_submission) != ml_schema::Status::Ready) {
        return false;
    }

    sl.freeze_cursor = ml_freeze::Cursor{};
    sl.freeze_cursor.identity = expected.identity;
    sl.freeze_cursor.next     = ml_freeze::Primitive::ClearRows;
    sl.freeze_params = ml_freeze::cursor_params(expected, bk.aux_layout);
    return true;
}

/* Enqueue REAL bounded passes using the shared ml_freeze::advance_pass_cursor SSOT */
static bool freeze_enqueue_batch_device(SchemaSlotState &sl, const ExecSpace &bg_exec,
                                        int max_passes, bool &out_finished, int &out_passes_run)
{
    out_finished   = false;
    out_passes_run = 0;
    constexpr uint64_t kRowTile = 8192ULL;
    constexpr uint64_t kColTile = 128ULL;

    const double t0 = MPI_Wtime();
    const int host_cap = std::max(1, sl.freeze_batch_size);
    const int batch = (max_passes > 0) ? std::max(1, std::min(host_cap, max_passes)) : host_cap;
    for(int b = 0; b < batch && sl.freeze_cursor.next != ml_freeze::Primitive::Finished; b++) {
        const ml_freeze::Primitive prim = sl.freeze_cursor.next;
        const uint64_t ext = ml_freeze::pass_extent(sl.freeze_params, prim);
        ml_freeze::Pass pass{};
        pass.primitive = prim;
        if(ml_freeze::cursor_detail::rectangular(prim)) {
            const uint64_t r_end = sl.freeze_cursor.next_column
                                 ? sl.freeze_cursor.tile_end
                                 : std::min(ext, sl.freeze_cursor.next_row + kRowTile);
            const uint64_t c_end = std::min(sl.freeze_params.columns, sl.freeze_cursor.next_column + kColTile);
            pass.rows    = {sl.freeze_cursor.next_row, r_end};
            pass.columns = {sl.freeze_cursor.next_column, c_end};
        } else {
            const uint64_t r_end = std::min(ext, sl.freeze_cursor.next_row + kRowTile);
            pass.rows    = {sl.freeze_cursor.next_row, r_end};
            pass.columns = {0ULL, 0ULL};
        }
        if(ml_freeze::cursor_detail::sorting(prim)) {
            pass.width = sl.freeze_cursor.sort.width;
        } else if(ml_freeze::cursor_detail::prefix(prim) || prim == ml_freeze::Primitive::CatalogPrefix) {
            pass.width = sl.freeze_cursor.width;
        }
        if(prim == ml_freeze::Primitive::ActivePrefix || prim == ml_freeze::Primitive::CountGroups) {
            pass.scope = sl.freeze_cursor.scope;
        }

        if(ml_freeze::enqueue(bg_exec, sl.freeze_submission, pass) != ml_schema::Status::Ready) {
            (void)ml_freeze::cancel(bg_exec, sl.freeze_submission);
            return false;
        }
        if(ml_freeze::advance_pass_cursor(sl.freeze_params, sl.freeze_cursor, pass) != 0u) {
            (void)ml_freeze::cancel(bg_exec, sl.freeze_submission);
            return false;
        }
        g_stats.freeze_passes_run++;
        out_passes_run++;
    }
    const double ms = (MPI_Wtime() - t0) * 1000.0;
    /* Dynamic host-launch cap targeting <= 0.25 ms per quantum; GPU pass budget is enforced
     * separately by eval_best_candidate via per-pass est_stage_ms[ML_DAG_FREEZE]. */
    if(ms > 0.25 && sl.freeze_batch_size > 1) {sl.freeze_batch_size /= 2;}
    else if(ms < 0.10 && out_passes_run == host_cap && sl.freeze_batch_size < 64) {sl.freeze_batch_size *= 2;}

    out_finished = (sl.freeze_cursor.next == ml_freeze::Primitive::Finished);
    return true;
}

/* Async D2H copy of REAL device ml_freeze::Completion into pinned receipt + event record */
static bool freeze_receipt_d2h_device(SchemaSlotState &sl, const ExecSpace &bg_exec)
{
    static_assert(sizeof(ml_freeze::Completion) <= 256,
                  "ml_freeze::Completion must stay <= 256 bytes for pinned receipt copy");
    if(!sl.active_backing || !sl.freeze_ev_created) {return false;}
    SchemaArenaBacking &bk = *sl.active_backing;
    if(bk.host_pinned) {
        bk.pin_completion(0) = *bk.freeze_ws.completion;
    } else {
        Kokkos::deep_copy(bg_exec, bk.pin_completion,
            Kokkos::View<const ml_freeze::Completion*, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                bk.freeze_ws.completion, 1));
    }
    if(sl.freeze_ev.record(bg_exec) != 0) {
        sl.quarantined = true;
        return false;
    }
    sl.freeze_ev_pending = true;
    return true;
}

/* Device GPU SPLIT_TH kernel: reads device retained[active_ab] -> layout.slots[0].samples[0..1] + work.{lower,upper} */
static bool freeze_split_th_device(SchemaSlotState &sl, const SchemaOpState &op, const ExecSpace &bg_exec)
{
    if(!sl.active_backing || sl.active_ab < 0 || sl.active_ab_rows == 0 || !sl.freeze_ev_created) {return false;}
    SchemaArenaBacking &bk = *sl.active_backing;
    const ml_schema::ShapeView sv = op.agreed_shape.view();
    const auto &slay = bk.layout.slots[0];
    unsigned char *abase = static_cast<unsigned char *>(bk.arena_ptr());

    const uint64_t n_sel       = sl.active_ab_rows;
    const uint64_t stride      = sv.sample_stride;
    const uint64_t freeze_cols = bk.freeze_cols;
    const uint64_t D_in        = sv.spec.input;
    const uint64_t n_strata    = static_cast<uint64_t>(std::max(1, op.spec.n_strata));
    const uint64_t max_rows    = bk.layout.spec.train_rows + bk.layout.spec.holdout_rows;

    const double *src_vals             = bk.retained_vals_ptr(sl.active_ab);
    const ml_freeze::RowMeta *src_meta = bk.freeze_ws.retained[sl.active_ab].data;
    double *dst_train                  = slice_ptr(abase, slay.samples[0]);
    double *dst_hold                   = slice_ptr(abase, slay.samples[1]);
    ml_schema::Count *dst_tr_st        = slice_ptr(abase, slay.group_keys[0]);
    ml_schema::Count *dst_ho_st        = slice_ptr(abase, slay.group_keys[1]);
    double *work_lo                    = slice_ptr(abase, slay.work.lower);
    double *work_hi                    = slice_ptr(abase, slay.work.upper);
    double *work_aux                   = slice_ptr(abase, slay.work.auxiliary);
    SplitTHReceipt *d_rcpt             = bk.dev_split_rcpt.data();
    double *d_wsum                     = bk.dev_w_sum.data();

    if(!src_vals || !src_meta || !dst_train || !dst_hold || !dst_tr_st || !dst_ho_st || !work_lo || !work_hi) {
        return false;
    }

    /* Reset device split receipt + weight sum */
    Kokkos::parallel_for("ml_split_zero",
        Kokkos::RangePolicy<ExecSpace>(bg_exec, 0, 1),
        KOKKOS_LAMBDA(const int64_t) {
            *d_rcpt = SplitTHReceipt{};
            *d_wsum = 0.0;
        });

    /* Parallel device scatter into contiguous train (samples[0]) & holdout (samples[1]) */
    Kokkos::parallel_for("ml_split_scatter",
        Kokkos::RangePolicy<ExecSpace>(bg_exec, 0, static_cast<int64_t>(n_sel)),
        KOKKOS_LAMBDA(const int64_t r) {
            const uint64_t ur = static_cast<uint64_t>(r);
            const ml_freeze::RowMeta rm = src_meta[ur];
            const double *row = src_vals + ur * freeze_cols;
            const double wt   = row[stride - 1ULL];
            if(!(wt > 0.0) || !(wt == wt) || wt > 1.0e100) {
                Kokkos::atomic_exchange(&d_rcpt->bad_wt, 1u);
                return;
            }
            const bool is_hold = ((rm.flags & ml_freeze::Holdout) != 0u);
            const uint64_t st = rm.route % n_strata;
            if(is_hold) {
                const uint64_t idx = Kokkos::atomic_fetch_add(&d_rcpt->n_hold, 1ULL);
                if(idx < max_rows) {
                    double *dst = dst_hold + idx * stride;
                    for(uint64_t c = 0; c < stride; c++) {dst[c] = row[c];}
                    dst_ho_st[idx] = st;
                    if(st < static_cast<uint64_t>(ML_SCHEMA_MAX_STRATA)) {
                        Kokkos::atomic_fetch_add(&d_rcpt->stratum_hold_cnt[st], 1ULL);
                    }
                }
            } else {
                const uint64_t idx = Kokkos::atomic_fetch_add(&d_rcpt->n_train, 1ULL);
                if(idx < max_rows) {
                    double *dst = dst_train + idx * stride;
                    for(uint64_t c = 0; c < stride; c++) {dst[c] = row[c];}
                    dst_tr_st[idx] = st;
                    Kokkos::atomic_add(d_wsum, wt);
                    if(st < static_cast<uint64_t>(ML_SCHEMA_MAX_STRATA)) {
                        Kokkos::atomic_fetch_add(&d_rcpt->stratum_train_cnt[st], 1ULL);
                    }
                }
            }
        });

    /* Parallel per-dimension OOD [lower, upper] + optional leading Affine (mean, inv_std).
     * For Head::Potential, span [lower, upper] across train U holdout so cohort bbox extrema
     * assigned to holdout never drop out of the published spatial envelope (zero target leakage). */
    const bool keep_warm_aux = (sl.active_warm_start && sl.keep_adam &&
                                sl.work_adam_step > 0ULL && sl.dev_work_ready);
    const bool is_pot_bounds = (sv.spec.head == ml_schema::Head::Potential);
    const bool has_lead_affine = (!keep_warm_aux && sv.layers.count > 0 &&
                                  sv.layers.data[0].spec.kind == ml_schema::LayerKind::Affine &&
                                  work_aux != nullptr &&
                                  sv.layers.data[0].aux_offset + 2ULL * D_in <= sv.auxiliary);
    const uint64_t lead_aff_off = has_lead_affine ? sv.layers.data[0].aux_offset : 0ULL;
    Kokkos::parallel_for("ml_split_bounds",
        Kokkos::RangePolicy<ExecSpace>(bg_exec, 0, static_cast<int64_t>(D_in)),
        KOKKOS_LAMBDA(const int64_t d) {
            const uint64_t ud = static_cast<uint64_t>(d);
            const uint64_t nt = d_rcpt->n_train < max_rows ? d_rcpt->n_train : max_rows;
            const uint64_t nh = d_rcpt->n_hold  < max_rows ? d_rcpt->n_hold  : max_rows;
            const double w_tot = *d_wsum;
            if(ud == 0ULL) {d_rcpt->w_sum = w_tot;}
            if(nt == 0ULL) {return;}
            double lo =  1.0e300;
            double hi = -1.0e300;
            double sw = 0.0;
            for(uint64_t r = 0; r < nt; r++) {
                const double v = dst_train[r * stride + ud];
                const double w = dst_train[r * stride + (stride - 1ULL)];
                if(v < lo) {lo = v;}
                if(v > hi) {hi = v;}
                sw += w * v;
            }
            if(is_pot_bounds) {
                for(uint64_t r = 0; r < nh; r++) {
                    const double v = dst_hold[r * stride + ud];
                    if(v < lo) {lo = v;}
                    if(v > hi) {hi = v;}
                }
            }
            work_lo[ud] = lo;
            work_hi[ud] = hi;
            if(has_lead_affine) {
                const double mu = (w_tot > 0.0) ? (sw / w_tot) : 0.0;
                double sv2 = 0.0;
                for(uint64_t r = 0; r < nt; r++) {
                    const double dv = dst_train[r * stride + ud] - mu;
                    const double w  = dst_train[r * stride + (stride - 1ULL)];
                    sv2 += w * dv * dv;
                }
                const double var = (w_tot > 0.0 && sv2 > 0.0) ? (sv2 / w_tot) : 0.0;
                const double sd  = ::sqrt(var);
                work_aux[lead_aff_off + ud]        = mu;
                work_aux[lead_aff_off + D_in + ud] = (sd > 1.0e-12) ? (1.0 / sd) : 0.0;
            }
        });

    /* Data-driven MultiAsinhRadial anchor discovery strictly on GPU training rows:
     * Anchor 0 is pinned at (0,0,0), inv_s=1.0 (contract: MultiAsinhRadial operates on
     * caller-normalized unit-scale coordinates x = (Pos - x0)/r0, so Anchor 0 recovers the exact
     * origin-centered single-cusp AsinhRadial frame while Anchor 1 captures the empirical data
     * centroid & outer RMS scale for arbitrary uncentered inputs); Anchors 2..M-1 run team-parallel
     * |g|^2-weighted furthest-point seeding + 4 Lloyd steps with scale-free g2_eps = 1e-12 * g2_max. */
    const bool has_lead_multi_asinh = (!keep_warm_aux && sv.layers.count > 0 &&
                                       sv.layers.data[0].spec.kind == ml_schema::LayerKind::MultiAsinhRadial &&
                                       work_aux != nullptr &&
                                       sv.layers.data[0].aux_offset + 4ULL * sv.layers.data[0].spec.frequencies <= sv.auxiliary);
    if(has_lead_multi_asinh) {
        const uint64_t mar_off = sv.layers.data[0].aux_offset;
        const uint64_t n_anc   = sv.layers.data[0].spec.frequencies;
        const bool use_grad_w  = (sv.spec.head == ml_schema::Head::Potential && sv.spec.gradient_targets >= 3ULL);
        const uint64_t g_off   = D_in + sv.spec.value_targets;
        using MarTeamPol = Kokkos::TeamPolicy<ExecSpace>;
        using MarTeamMem = typename MarTeamPol::member_type;
        auto mar_kernel = KOKKOS_LAMBDA(const MarTeamMem &team) {
            const int tid = team.team_rank();
            const int tsz = team.team_size();
            const size_t scr_elems = static_cast<size_t>(148 + 2 * tsz);
            Kokkos::View<double*, typename ExecSpace::scratch_memory_space,
                         Kokkos::MemoryTraits<Kokkos::Unmanaged>> scr(team.team_scratch(0), scr_elems);
            double *sm_cen   = scr.data() + 0;    /* 48: [15][3] + global c0 at [45..47] */
            double *sm_sum_x = scr.data() + 48;   /* 48: [16][3] */
            double *sm_w_k   = scr.data() + 96;   /* 16 */
            double *sm_r2_k  = scr.data() + 112;  /* 16 */
            double *sm_cnt_k = scr.data() + 128;  /* 16 */
            double *sm_meta  = scr.data() + 144;  /* 4: {g2_eps, s_floor, s_ceil, s_glob} */
            double *sm_sc    = scr.data() + 148;  /* tsz */
            double *sm_idx   = sm_sc + tsz;       /* tsz */

            const uint64_t nt = d_rcpt->n_train < max_rows ? d_rcpt->n_train : max_rows;
            if(nt == 0ULL || n_anc <= 1ULL) {
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    for(uint64_t m = 0; m < n_anc; m++) {
                        work_aux[mar_off + 4ULL * m + 0ULL] = 0.0;
                        work_aux[mar_off + 4ULL * m + 1ULL] = 0.0;
                        work_aux[mar_off + 4ULL * m + 2ULL] = 0.0;
                        work_aux[mar_off + 4ULL * m + 3ULL] = 1.0;
                    }
                });
                return;
            }
            if(tid == 0) {
                /* Anchor 0: exact origin-centered unit-scale AsinhRadial frame */
                work_aux[mar_off + 0ULL] = 0.0;
                work_aux[mar_off + 1ULL] = 0.0;
                work_aux[mar_off + 2ULL] = 0.0;
                work_aux[mar_off + 3ULL] = 1.0;
            }

            /* Pass 0: scale-free g2_max across all training rows */
            double loc_g2max = 0.0;
            if(use_grad_w) {
                for(uint64_t r = static_cast<uint64_t>(tid); r < nt; r += static_cast<uint64_t>(tsz)) {
                    const double *row = dst_train + r * stride;
                    const double gx = row[g_off + 0ULL], gy = row[g_off + 1ULL], gz = row[g_off + 2ULL];
                    const double g2 = gx * gx + gy * gy + gz * gz;
                    if(g2 == g2 && g2 > loc_g2max) {loc_g2max = g2;}
                }
            }
            sm_sc[tid] = loc_g2max;
            if(tid == 0) {
                sm_sum_x[0] = 0.0; sm_sum_x[1] = 0.0; sm_sum_x[2] = 0.0;
                sm_w_k[0]   = 0.0; sm_r2_k[0]  = 0.0;
            }
            team.team_barrier();
            if(tid == 0) {
                double gm = 0.0;
                for(int t = 0; t < tsz; t++) {if(sm_sc[t] > gm) {gm = sm_sc[t];}}
                sm_meta[0] = (gm > 0.0) ? (1.0e-12 * gm) : 1.0;
            }
            team.team_barrier();
            const double g2_eps = sm_meta[0];

            auto row_wt_plain = [&](uint64_t r) -> double {
                const double w = dst_train[r * stride + (stride - 1ULL)];
                return (w > 0.0 && w == w) ? w : 1.0;
            };
            auto row_wt_grad = [&](uint64_t r) -> double {
                const double *row = dst_train + r * stride;
                double w = row[stride - 1ULL];
                if(!(w > 0.0) || !(w == w)) {w = 1.0;}
                if(use_grad_w) {
                    const double gx = row[g_off + 0ULL], gy = row[g_off + 1ULL], gz = row[g_off + 2ULL];
                    const double g2 = gx * gx + gy * gy + gz * gz;
                    if(g2 == g2 && g2 >= 0.0) {w *= (g2 + g2_eps);}
                    else {w *= g2_eps;}
                }
                return (w > 0.0 && w == w) ? w : g2_eps;
            };

            /* Pass 1: plain-weighted global centroid (Anchor 1) + argmax(w_grad) for local seed 0 */
            double lp_w = 0.0, lp_x = 0.0, lp_y = 0.0, lp_z = 0.0;
            double lb_w = -1.0;
            uint64_t lb_r = 0ULL;
            for(uint64_t r = static_cast<uint64_t>(tid); r < nt; r += static_cast<uint64_t>(tsz)) {
                const double *row = dst_train + r * stride;
                const double wp   = row_wt_plain(r);
                lp_w += wp; lp_x += wp * row[0]; lp_y += wp * row[1]; lp_z += wp * row[2];
                const double wg = row_wt_grad(r);
                if(wg > lb_w) {lb_w = wg; lb_r = r;}
            }
            Kokkos::atomic_add(&sm_w_k[0],   lp_w);
            Kokkos::atomic_add(&sm_sum_x[0], lp_x);
            Kokkos::atomic_add(&sm_sum_x[1], lp_y);
            Kokkos::atomic_add(&sm_sum_x[2], lp_z);
            sm_sc[tid]  = lb_w;
            sm_idx[tid] = static_cast<double>(lb_r);
            team.team_barrier();
            if(tid == 0) {
                const double wsum = sm_w_k[0];
                if(wsum > 0.0) {
                    sm_cen[45] = sm_sum_x[0] / wsum;
                    sm_cen[46] = sm_sum_x[1] / wsum;
                    sm_cen[47] = sm_sum_x[2] / wsum;
                } else {
                    sm_cen[45] = 0.0; sm_cen[46] = 0.0; sm_cen[47] = 0.0;
                }
                double bw = -1.0; uint64_t br = 0ULL;
                for(int t = 0; t < tsz; t++) {
                    const uint64_t tr = static_cast<uint64_t>(sm_idx[t]);
                    if(sm_sc[t] > bw || (sm_sc[t] == bw && tr < br)) {bw = sm_sc[t]; br = tr;}
                }
                const double *r0p = dst_train + br * stride;
                sm_cen[0] = r0p[0]; sm_cen[1] = r0p[1]; sm_cen[2] = r0p[2];
            }
            team.team_barrier();

            /* Pass 2: plain-weighted global outer RMS radius & r_span around Anchor 1 */
            const double c0x = sm_cen[45], c0y = sm_cen[46], c0z = sm_cen[47];
            double loc_r2 = 0.0, loc_span = 0.0;
            for(uint64_t r = static_cast<uint64_t>(tid); r < nt; r += static_cast<uint64_t>(tsz)) {
                const double *row = dst_train + r * stride;
                const double dx = row[0] - c0x, dy = row[1] - c0y, dz = row[2] - c0z;
                const double d2 = dx * dx + dy * dy + dz * dz;
                const double d1 = ::sqrt(d2);
                if(d1 > loc_span) {loc_span = d1;}
                loc_r2 += row_wt_plain(r) * d2;
            }
            Kokkos::atomic_add(&sm_r2_k[0], loc_r2);
            sm_sc[tid] = loc_span;
            team.team_barrier();
            if(tid == 0) {
                double r_span = 0.0;
                for(int t = 0; t < tsz; t++) {if(sm_sc[t] > r_span) {r_span = sm_sc[t];}}
                const double s_floor = (r_span > 0.0) ? (1.0e-6 * r_span) : 1.0;
                const double s_ceil  = (r_span > 0.0) ? r_span : 1.0;
                const double wsum    = sm_w_k[0];
                double s_glob = (wsum > 0.0 && sm_r2_k[0] > 0.0) ? ::sqrt(sm_r2_k[0] / wsum) : s_ceil;
                if(s_glob < s_floor) {s_glob = s_floor;}
                if(s_glob > s_ceil)  {s_glob = s_ceil;}
                work_aux[mar_off + 4ULL + 0ULL] = c0x;
                work_aux[mar_off + 4ULL + 1ULL] = c0y;
                work_aux[mar_off + 4ULL + 2ULL] = c0z;
                work_aux[mar_off + 4ULL + 3ULL] = 1.0 / s_glob;
                sm_meta[1] = s_floor;
                sm_meta[2] = s_ceil;
                sm_meta[3] = s_glob;
            }
            team.team_barrier();
            if(n_anc <= 2ULL) {return;}

            const uint64_t K = n_anc - 2ULL;
            /* Pass 3: team-parallel weighted furthest-point seeding for local anchors k=1..K-1 */
            for(uint64_t k = 1; k < K; k++) {
                double lsc = -1.0;
                uint64_t lr = k % nt;
                for(uint64_t r = static_cast<uint64_t>(tid); r < nt; r += static_cast<uint64_t>(tsz)) {
                    const double *row = dst_train + r * stride;
                    double min_d2 = 1.0e300;
                    for(uint64_t j = 0; j < k; j++) {
                        const double dx = row[0] - sm_cen[3ULL * j + 0ULL];
                        const double dy = row[1] - sm_cen[3ULL * j + 1ULL];
                        const double dz = row[2] - sm_cen[3ULL * j + 2ULL];
                        const double d2 = dx * dx + dy * dy + dz * dz;
                        if(d2 < min_d2) {min_d2 = d2;}
                    }
                    const double sc = row_wt_grad(r) * min_d2;
                    if(sc > lsc) {lsc = sc; lr = r;}
                }
                sm_sc[tid]  = lsc;
                sm_idx[tid] = static_cast<double>(lr);
                team.team_barrier();
                if(tid == 0) {
                    double bsc = -1.0; uint64_t br = k % nt;
                    for(int t = 0; t < tsz; t++) {
                        const uint64_t tr = static_cast<uint64_t>(sm_idx[t]);
                        if(sm_sc[t] > bsc || (sm_sc[t] == bsc && tr < br)) {bsc = sm_sc[t]; br = tr;}
                    }
                    const double *rp = dst_train + br * stride;
                    sm_cen[3ULL * k + 0ULL] = rp[0];
                    sm_cen[3ULL * k + 1ULL] = rp[1];
                    sm_cen[3ULL * k + 2ULL] = rp[2];
                }
                team.team_barrier();
            }

            /* Pass 4: 4 iterations of team-parallel |g|^2-weighted Lloyd refinement */
            for(int it = 0; it < 4; it++) {
                if(tid == 0) {
                    for(uint64_t k = 0; k < K; k++) {
                        sm_sum_x[3ULL * k + 0ULL] = 0.0;
                        sm_sum_x[3ULL * k + 1ULL] = 0.0;
                        sm_sum_x[3ULL * k + 2ULL] = 0.0;
                        sm_w_k[k] = 0.0;
                    }
                }
                team.team_barrier();
                double lx[16][3], lw[16];
                for(uint64_t k = 0; k < K; k++) {
                    lx[k][0] = 0.0; lx[k][1] = 0.0; lx[k][2] = 0.0; lw[k] = 0.0;
                }
                for(uint64_t r = static_cast<uint64_t>(tid); r < nt; r += static_cast<uint64_t>(tsz)) {
                    const double *row = dst_train + r * stride;
                    uint64_t best_k = 0ULL;
                    double min_d2   = 1.0e300;
                    for(uint64_t k = 0; k < K; k++) {
                        const double dx = row[0] - sm_cen[3ULL * k + 0ULL];
                        const double dy = row[1] - sm_cen[3ULL * k + 1ULL];
                        const double dz = row[2] - sm_cen[3ULL * k + 2ULL];
                        const double d2 = dx * dx + dy * dy + dz * dz;
                        if(d2 < min_d2) {min_d2 = d2; best_k = k;}
                    }
                    const double w = row_wt_grad(r);
                    lw[best_k]    += w;
                    lx[best_k][0] += w * row[0];
                    lx[best_k][1] += w * row[1];
                    lx[best_k][2] += w * row[2];
                }
                for(uint64_t k = 0; k < K; k++) {
                    if(lw[k] > 0.0) {
                        Kokkos::atomic_add(&sm_w_k[k], lw[k]);
                        Kokkos::atomic_add(&sm_sum_x[3ULL * k + 0ULL], lx[k][0]);
                        Kokkos::atomic_add(&sm_sum_x[3ULL * k + 1ULL], lx[k][1]);
                        Kokkos::atomic_add(&sm_sum_x[3ULL * k + 2ULL], lx[k][2]);
                    }
                }
                team.team_barrier();
                if(tid == 0) {
                    for(uint64_t k = 0; k < K; k++) {
                        if(sm_w_k[k] > 0.0) {
                            sm_cen[3ULL * k + 0ULL] = sm_sum_x[3ULL * k + 0ULL] / sm_w_k[k];
                            sm_cen[3ULL * k + 1ULL] = sm_sum_x[3ULL * k + 1ULL] / sm_w_k[k];
                            sm_cen[3ULL * k + 2ULL] = sm_sum_x[3ULL * k + 2ULL] / sm_w_k[k];
                        }
                    }
                }
                team.team_barrier();
            }

            /* Pass 5: team-parallel per-cluster local RMS scale with nearest-anchor fallback */
            if(tid == 0) {
                for(uint64_t k = 0; k < K; k++) {sm_w_k[k] = 0.0; sm_r2_k[k] = 0.0; sm_cnt_k[k] = 0.0;}
            }
            team.team_barrier();
            double lw[16], lr2[16], lcnt[16];
            for(uint64_t k = 0; k < K; k++) {lw[k] = 0.0; lr2[k] = 0.0; lcnt[k] = 0.0;}
            for(uint64_t r = static_cast<uint64_t>(tid); r < nt; r += static_cast<uint64_t>(tsz)) {
                const double *row = dst_train + r * stride;
                uint64_t best_k = 0ULL;
                double min_d2   = 1.0e300;
                for(uint64_t k = 0; k < K; k++) {
                    const double dx = row[0] - sm_cen[3ULL * k + 0ULL];
                    const double dy = row[1] - sm_cen[3ULL * k + 1ULL];
                    const double dz = row[2] - sm_cen[3ULL * k + 2ULL];
                    const double d2 = dx * dx + dy * dy + dz * dz;
                    if(d2 < min_d2) {min_d2 = d2; best_k = k;}
                }
                const double w = row_wt_grad(r);
                lw[best_k]   += w;
                lr2[best_k]  += w * min_d2;
                lcnt[best_k] += 1.0;
            }
            for(uint64_t k = 0; k < K; k++) {
                if(lcnt[k] > 0.0) {
                    Kokkos::atomic_add(&sm_w_k[k],   lw[k]);
                    Kokkos::atomic_add(&sm_r2_k[k],  lr2[k]);
                    Kokkos::atomic_add(&sm_cnt_k[k], lcnt[k]);
                }
            }
            team.team_barrier();
            if(tid == 0) {
                const double s_fl   = sm_meta[1];
                const double s_ce   = sm_meta[2];
                const double s_glob = sm_meta[3];
                for(uint64_t k = 0; k < K; k++) {
                    double sk = 0.0;
                    if(sm_cnt_k[k] >= 2.0 && sm_w_k[k] > 0.0 && sm_r2_k[k] > 0.0) {
                        sk = ::sqrt(sm_r2_k[k] / sm_w_k[k]);
                    } else {
                        double nn2 = 1.0e300;
                        for(uint64_t j = 0; j < K; j++) {
                            if(j == k) {continue;}
                            const double dx = sm_cen[3ULL * k + 0ULL] - sm_cen[3ULL * j + 0ULL];
                            const double dy = sm_cen[3ULL * k + 1ULL] - sm_cen[3ULL * j + 1ULL];
                            const double dz = sm_cen[3ULL * k + 2ULL] - sm_cen[3ULL * j + 2ULL];
                            const double d2 = dx * dx + dy * dy + dz * dz;
                            if(d2 > 0.0 && d2 < nn2) {nn2 = d2;}
                        }
                        sk = (nn2 < 1.0e299) ? (0.5 * ::sqrt(nn2)) : s_glob;
                    }
                    if(!(sk > s_fl) || !(sk == sk)) {sk = s_fl;}
                    if(sk > s_ce) {sk = s_ce;}
                    const uint64_t m = k + 2ULL;
                    work_aux[mar_off + 4ULL * m + 0ULL] = sm_cen[3ULL * k + 0ULL];
                    work_aux[mar_off + 4ULL * m + 1ULL] = sm_cen[3ULL * k + 1ULL];
                    work_aux[mar_off + 4ULL * m + 2ULL] = sm_cen[3ULL * k + 2ULL];
                    work_aux[mar_off + 4ULL * m + 3ULL] = 1.0 / sk;
                }
            }
        };
        int team_sz = kExecIsDevice ? 128 : 1;
        size_t scr_bytes = static_cast<size_t>(148 + 2 * team_sz) * sizeof(double);
        if(kExecIsDevice) {
            MarTeamPol probe(bg_exec, 1, Kokkos::AUTO());
            probe.set_scratch_size(0, Kokkos::PerTeam(scr_bytes));
            const int tmax = std::max(1, probe.team_size_max(mar_kernel, Kokkos::ParallelForTag()));
            team_sz   = std::min(128, tmax);
            scr_bytes = static_cast<size_t>(148 + 2 * team_sz) * sizeof(double);
        }
        MarTeamPol mpol(bg_exec, 1, team_sz);
        mpol.set_scratch_size(0, Kokkos::PerTeam(scr_bytes));
        Kokkos::parallel_for("ml_split_multi_asinh", mpol, mar_kernel);
    }

    /* Per-output target standardization (mean, std, active) computed strictly on GPU training rows:
     * - Head::Vector / SymmetricTensor: [y_mean[0..D_out-1], y_std[0..D_out-1], y_active[0..D_out-1]]
     *   Zero-variance/padded columns get active=0 (loss weight 0) while preserving physical mean_o.
     * - Head::Potential: isotropic [phi_mean, g_rms, g_rms, grad_active] preserving exact curl-free
     *   a_phys = g_rms * (-grad Phi_net) = -grad (g_rms * Phi_net). */
    const uint64_t std_off = op.std_aux_offset;
    const uint64_t std_cnt = std_aux_count_for_spec(sv.spec);
    if(!keep_warm_aux && op.spec.standardize_outputs && work_aux != nullptr && std_off + std_cnt <= sv.auxiliary) {
        if(sv.spec.head == ml_schema::Head::Potential) {
            const uint64_t n_vt = sv.spec.value_targets;
            const uint64_t n_gt = sv.spec.gradient_targets;
            Kokkos::parallel_for("ml_split_std_pot",
                Kokkos::RangePolicy<ExecSpace>(bg_exec, 0, 1),
                KOKKOS_LAMBDA(const int64_t) {
                    const uint64_t nt = d_rcpt->n_train < max_rows ? d_rcpt->n_train : max_rows;
                    const double w_tot = *d_wsum;
                    double phi_mu = 0.0, g_sq = 0.0, v_sq = 0.0;
                    if(nt > 0ULL && w_tot > 0.0) {
                        if(n_vt > 0ULL) {
                            double sp = 0.0;
                            for(uint64_t r = 0; r < nt; r++) {
                                const double *row = dst_train + r * stride;
                                sp += row[stride - 1ULL] * row[D_in];
                            }
                            phi_mu = sp / w_tot;
                            for(uint64_t r = 0; r < nt; r++) {
                                const double *row = dst_train + r * stride;
                                const double dv = row[D_in] - phi_mu;
                                v_sq += row[stride - 1ULL] * dv * dv;
                            }
                        }
                        if(n_gt > 0ULL) {
                            for(uint64_t r = 0; r < nt; r++) {
                                const double *row = dst_train + r * stride;
                                const double *gt  = row + D_in + n_vt;
                                double gn2 = 0.0;
                                for(uint64_t k = 0; k < n_gt; k++) {gn2 += gt[k] * gt[k];}
                                g_sq += row[stride - 1ULL] * (gn2 / static_cast<double>(n_gt));
                            }
                        }
                    }
                    const double g_rms = (w_tot > 0.0 && g_sq > 0.0) ? ::sqrt(g_sq / w_tot)
                                       : ((w_tot > 0.0 && v_sq > 0.0) ? ::sqrt(v_sq / w_tot) : 0.0);
                    const double active = (g_rms > 1.0e-12) ? 1.0 : 0.0;
                    work_aux[std_off + 0ULL] = phi_mu;
                    work_aux[std_off + 1ULL] = (active > 0.5) ? g_rms : 0.0;
                    work_aux[std_off + 2ULL] = active;
                    work_aux[std_off + 3ULL] = (active > 0.5) ? g_rms : 0.0;
                });
        } else {
            const uint64_t D_out = sv.spec.output;
            Kokkos::parallel_for("ml_split_std_vec",
                Kokkos::RangePolicy<ExecSpace>(bg_exec, 0, static_cast<int64_t>(D_out)),
                KOKKOS_LAMBDA(const int64_t oi) {
                    const uint64_t o  = static_cast<uint64_t>(oi);
                    const uint64_t nt = d_rcpt->n_train < max_rows ? d_rcpt->n_train : max_rows;
                    const double w_tot = *d_wsum;
                    double mu = 0.0;
                    if(nt > 0ULL && w_tot > 0.0) {
                        double sy = 0.0;
                        for(uint64_t r = 0; r < nt; r++) {
                            const double *row = dst_train + r * stride;
                            sy += row[stride - 1ULL] * row[D_in + o];
                        }
                        mu = sy / w_tot;
                    }
                    double sv2 = 0.0;
                    if(nt > 0ULL && w_tot > 0.0) {
                        for(uint64_t r = 0; r < nt; r++) {
                            const double *row = dst_train + r * stride;
                            const double dy = row[D_in + o] - mu;
                            sv2 += row[stride - 1ULL] * dy * dy;
                        }
                    }
                    const double sd = (w_tot > 0.0 && sv2 > 0.0) ? ::sqrt(sv2 / w_tot) : 0.0;
                    const double active = (sd > 1.0e-12) ? 1.0 : 0.0;
                    work_aux[std_off + o]               = mu;
                    work_aux[std_off + D_out + o]       = (active > 0.5) ? sd : 0.0;
                    work_aux[std_off + 2ULL * D_out + o] = active;
                });
        }
    }

    Kokkos::deep_copy(bg_exec, bk.pin_split_rcpt, bk.dev_split_rcpt);
    if(sl.freeze_ev.record(bg_exec) != 0) {
        sl.quarantined = true;
        return false;
    }
    sl.split_ev_pending = true;
    return true;
}

/* Upload host checkpoint work weights/moments -> device work slices (restart / cold-init helper) */
static void sync_work_host_to_device(SchemaSlotState &sl, const SchemaOpState &op, const ExecSpace &exec)
{
    if(!sl.active_backing) {return;}
    SchemaArenaBacking &bk = *sl.active_backing;
    const auto &ws = bk.layout.slots[0].work;
    unsigned char *abase = static_cast<unsigned char *>(bk.arena_ptr());
    auto h2d = [&](const ml_schema::Slice<double> &slice, const std::vector<double> &src) {
        if(slice.count == 0 || src.empty()) {return;}
        const size_t n = std::min<size_t>(static_cast<size_t>(slice.count), src.size());
        double *dst = slice_ptr(abase, slice);
        if(bk.host_pinned) {
            std::memcpy(dst, src.data(), n * sizeof(double));
        } else {
            Kokkos::deep_copy(exec,
                Kokkos::View<double*, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(dst, n),
                Kokkos::View<const double*, HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(src.data(), n));
        }
    };
    h2d(ws.parameters, sl.work_params);
    h2d(ws.moment1,    sl.work_m1);
    h2d(ws.moment2,    sl.work_m2);
    h2d(ws.auxiliary,  sl.work_aux);
    h2d(ws.lower,      sl.work_lower);
    h2d(ws.upper,      sl.work_upper);
    h2d(ws.frame,      sl.work_frame);
    sl.dev_work_ready = true;
}

/* Nested team reduction reuses the stable scaled-norm algebra and the
 * existing prepared partials. No global host reduction or extra arena slice. */
struct SchemaNormJoin {
    using reducer = SchemaNormJoin;
    using value_type = ml_schema::math::SquaredNorm;
    using result_view_type = Kokkos::View<value_type, Kokkos::AnonymousSpace, Kokkos::MemoryUnmanaged>;
    static_assert(sizeof(value_type) % sizeof(int) == 0, "Norm shuffle payload must contain whole int-sized pieces");
    static_assert(std::is_trivially_copyable<value_type>::value, "Norm shuffle payload must be trivially copyable");
    value_type &value;
    KOKKOS_INLINE_FUNCTION SchemaNormJoin(value_type &v) : value(v) {}
    KOKKOS_INLINE_FUNCTION void init(value_type &v) const {v = value_type{};}
    KOKKOS_INLINE_FUNCTION void join(value_type &dst, const value_type &src) const
    {dst = ml_schema::math::squared_norm_merge(dst, src);}
    KOKKOS_INLINE_FUNCTION value_type &reference() const {return value;}
};

struct SchemaNormTile {
    const double *gradient;
    ml_schema::math::SquaredNorm *partials;
    uint64_t parameters, tiles;
    using Team = typename Kokkos::TeamPolicy<ExecSpace>::member_type;
    KOKKOS_INLINE_FUNCTION void operator()(const Team &team) const
    {
        const uint64_t l = static_cast<uint64_t>(team.league_rank());
        const ml_schema::math::Tile tile{(l * parameters) / tiles, ((l + 1ULL) * parameters) / tiles};
        ml_schema::math::SquaredNorm norm{};
        if(!ml_schema::math::valid_tile(tile, parameters) || (tile.begin != tile.end && !gradient)) {
            norm.faults |= ml_schema::math::StatsBadTile;
        } else {
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, tile.begin, tile.end),
                [&](const uint64_t p, ml_schema::math::SquaredNorm &value) {
                    ml_schema::math::squared_norm_push(value, gradient[p]);
                }, SchemaNormJoin(norm));
        }
        Kokkos::single(Kokkos::PerTeam(team), [&]() {partials[l] = norm;});
    }
};

/* train_chunk_device validates 0 < tiles <= INT_MAX before this narrowing. */
static Kokkos::TeamPolicy<ExecSpace> schema_norm_policy(const ExecSpace &ex, const SchemaNormTile &kernel)
{
    using Policy = Kokkos::TeamPolicy<ExecSpace>;
    int team_size = 1;
    if(kExecIsDevice) {
        const Policy probe(ex, static_cast<int>(kernel.tiles), Kokkos::AUTO());
        const int maximum = std::max(1, probe.team_size_max(kernel, Kokkos::ParallelForTag()));
        while(team_size < 128 && 2 * team_size <= maximum) {team_size *= 2;}
    }
    return Policy(ex, static_cast<int>(kernel.tiles), team_size);
}

/* REAL GPU tiled forward + backward + SquaredNorm clip + Adam chunk on bg_exec (ZERO host numerical loops!) */
static bool train_chunk_device(SchemaSlotState &sl, const SchemaOpState &op, int n_steps, const ExecSpace &bg_exec)
{
    if(!sl.active_backing || sl.n_train == 0 || !sl.dag_ev_created) {return false;}
    SchemaArenaBacking &bk = *sl.active_backing;
    const ml_schema::ShapeView sv = op.agreed_shape.view();
    if(sv.parameters == 0 || sv.layers.count == 0) {return false;}

    const auto &slay = bk.layout.slots[0];
    unsigned char *abase = static_cast<unsigned char *>(bk.arena_ptr());

    double *d_work_params    = slice_ptr(abase, slay.work.parameters);
    double *d_work_m1        = slice_ptr(abase, slay.work.moment1);
    double *d_work_m2        = slice_ptr(abase, slay.work.moment2);
    double *d_params         = slice_ptr(abase, slay.private_models[0].parameters);
    double *d_m1             = slice_ptr(abase, slay.private_models[0].moment1);
    double *d_m2             = slice_ptr(abase, slay.private_models[0].moment2);
    if(!d_work_params || !d_work_m1 || !d_work_m2 || !d_params || !d_m1 || !d_m2) {return false;}
    const double *d_aux      = slice_ptr(abase, slay.work.auxiliary);
    if(!d_aux) {
        for(uint64_t l = 0; l < sv.layers.count; l++) {
            const auto lk = sv.layers.data[l].spec.kind;
            if(lk == ml_schema::LayerKind::Affine || lk == ml_schema::LayerKind::MultiAsinhRadial) {return false;}
        }
    }
    const double *d_train    = slice_ptr(abase, slay.samples[0]);
    double *d_pgrad          = slice_ptr(abase, slay.partial_gradient);
    double *d_lgrad          = slice_ptr(abase, slay.lane_gradients);
    double *d_tape           = slice_ptr(abase, slay.train_tape);
    double *d_pre            = slice_ptr(abase, slay.preactivation);
    double *d_adj            = slice_ptr(abase, slay.adjoint);
    ml_schema::math::SquaredNorm *d_gnorm = slice_ptr(abase, slay.gradient_norm);
    const ml_schema::Layer *d_layers      = slice_ptr(abase, bk.layout.layers);
    const uint64_t *d_tape_offs           = bk.dev_tape_offsets.data();
    const double *d_wsum                  = bk.dev_w_sum.data();
    uint32_t *d_fault                     = bk.dev_train_fault.data();

    const uint64_t D_in      = sv.spec.input;
    const uint64_t D_out     = sv.spec.output;
    const uint64_t stride    = sv.sample_stride;
    const uint64_t nl        = sv.layers.count;
    const uint64_t mw        = std::max<uint64_t>(sv.max_width, std::max(D_in, D_out));
    const uint64_t n_params  = sv.parameters;
    const uint64_t tape_el   = sv.tape_elements;
    const uint64_t n_train   = sl.n_train;
    const uint64_t batch_rows = std::min<uint64_t>(n_train, 512ULL);
    const uint64_t n_lanes   = std::min<uint64_t>(
        std::min<uint64_t>(bk.layout.spec.training_lanes, bk.layout.spec.gradient_lanes),
        std::max<uint64_t>(1ULL, batch_rows));
    const uint64_t g_lanes = std::min<uint64_t>(bk.layout.spec.gradient_lanes, std::max<uint64_t>(1ULL, n_params));
    if(g_lanes == 0ULL || g_lanes > static_cast<uint64_t>(INT_MAX)) {return false;}
    const bool is_potential  = (sv.spec.head == ml_schema::Head::Potential &&
                                sv.spec.gradient_targets > 0ULL &&
                                sv.spec.derivative_inputs > 0ULL);
    const uint64_t n_ch      = std::max<uint64_t>(1ULL, sv.training_derivative_channels);
    const uint64_t d_deriv   = is_potential ? sv.spec.derivative_inputs : 0ULL;
    const uint64_t n_v_tgt   = sv.spec.value_targets;
    const uint64_t n_g_tgt   = sv.spec.gradient_targets;
    const uint64_t tape_scalar_el = tape_el / n_ch;
    const bool std_on        = (op.spec.standardize_outputs && d_aux != nullptr &&
                                op.std_aux_offset + std_aux_count_for_spec(sv.spec) <= sv.auxiliary);
    const uint64_t std_off   = op.std_aux_offset;
    const size_t shmem_elems = static_cast<size_t>(2ULL * tape_el + 2ULL * n_ch * mw);
    const size_t shmem_bytes = shmem_elems * sizeof(double);
    const uint64_t b_tile    = (!is_potential && kExecIsDevice && 4u * shmem_bytes <= 45056u) ? 4ULL
                             : ((!is_potential && kExecIsDevice && 2u * shmem_bytes <= 45056u) ? 2ULL : 1ULL);
    const size_t team_shmem_elems = static_cast<size_t>(b_tile) * shmem_elems;
    const size_t team_shmem_bytes = team_shmem_elems * sizeof(double);
    const bool use_shmem     = (kExecIsDevice && team_shmem_bytes <= 45056u);
    const double huber_delta = op.spec.huber_delta;
    const double grad_clip   = op.spec.grad_clip_norm;
    const double lr          = op.spec.learning_rate;
    const double wd          = op.spec.weight_decay;
    const auto   opt_kind    = op.spec.optimizer;

    /* Deterministic GPU Xavier initialization on cold start, or snapshot work -> candidate bank
     * so slay.work stays untouched until the entire chunk finishes fault-free (transactional commit). */
    uint64_t cand_adam_step = sl.work_adam_step;
    if(cand_adam_step == 0 && !sl.keep_adam) {
        const uint64_t seed_base = 0x9E3779B97F4A7C15ULL ^ sv.hash ^ static_cast<uint64_t>(sl.gslot + 1);
        uint64_t last_param_l = nl;
        for(uint64_t l = 0; l < nl; l++) {
            if(sv.layers.data[l].parameters > 0) {last_param_l = l;}
        }
        Kokkos::parallel_for("ml_tr_xavier",
            Kokkos::RangePolicy<ExecSpace>(bg_exec, 0, static_cast<int64_t>(n_params)),
            KOKKOS_LAMBDA(const int64_t pi) {
                const uint64_t p = static_cast<uint64_t>(pi);
                double val = 0.0;
                for(uint64_t l = 0; l < nl; l++) {
                    const ml_schema::Layer L = d_layers[l];
                    if(L.parameters == 0) {continue;}
                    if(p >= L.parameter_offset && p < L.parameter_offset + L.parameters) {
                        const uint64_t rel = p - L.parameter_offset;
                        const uint64_t n_w = L.spec.output * L.spec.input;
                        /* Zero-initialize the last parameterized linear output layer for vector heads
                         * (exact residual-identity start, keeping unused zero-padded outputs gradient-free);
                         * for Head::Potential keep small non-zero Xavier so hidden gradients flow on step 0. */
                        const bool is_last_lin   = (l == last_param_l) &&
                                                   (L.spec.activation == ml_schema::Activation::Linear);
                        const bool zero_out_head = (!is_potential) && is_last_lin;
                        if(rel < n_w && !zero_out_head) {
                            uint64_t x = seed_base + (p + 1ULL) * 0xBF58476D1CE4E5B9ULL;
                            x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
                            x ^= x >> 27; x *= 0x94D049BB133111EBULL;
                            x ^= x >> 31;
                            const double u = (static_cast<double>(x & 0xFFFFFFFFULL) / 4294967296.0) * 2.0 - 1.0;
                            const double scale_fac = (is_potential && is_last_lin) ? 0.25 : 1.0;
                            val = scale_fac * ::sqrt(2.0 / static_cast<double>(L.spec.input + L.spec.output)) * u;
                        }
                        break;
                    }
                }
                d_params[p] = val;
                d_m1[p]     = 0.0;
                d_m2[p]     = 0.0;
            });
    } else {
        Kokkos::parallel_for("ml_tr_snap_cand",
            Kokkos::RangePolicy<ExecSpace>(bg_exec, 0, static_cast<int64_t>(n_params)),
            KOKKOS_LAMBDA(const int64_t pi) {
                const uint64_t p = static_cast<uint64_t>(pi);
                d_params[p] = d_work_params[p];
                d_m1[p]     = d_work_m1[p];
                d_m2[p]     = d_work_m2[p];
            });
    }

    Kokkos::parallel_for("ml_tr_clr_flt",
        Kokkos::RangePolicy<ExecSpace>(bg_exec, 0, 1),
        KOKKOS_LAMBDA(const int64_t) { *d_fault = 0u; });

    /* Upload optional per-output training loss weights (default 1.0 when unset or non-positive). */
    const bool use_out_w = (!is_potential && !sl.slot_out_gates.empty() &&
                            bk.pin_out_gates.extent(0) >= D_out && bk.dev_out_gates.extent(0) >= D_out);
    if(use_out_w) {
        for(uint64_t o = 0; o < D_out; o++) {
            OutputGateSpec g{};
            if(o < sl.slot_out_gates.size()) {g = sl.slot_out_gates[static_cast<size_t>(o)];}
            if(!std::isfinite(g.loss_weight) || g.loss_weight <= 0.0) {g.loss_weight = 1.0;}
            bk.pin_out_gates(o) = g;
        }
        Kokkos::deep_copy(bg_exec, bk.dev_out_gates, bk.pin_out_gates);
    }
    const OutputGateSpec *d_out_w = use_out_w ? bk.dev_out_gates.data() : nullptr;

    using TeamPol = Kokkos::TeamPolicy<ExecSpace>;
    using TeamMem = typename TeamPol::member_type;
    const SchemaNormTile norm_kernel{d_pgrad, d_gnorm, n_params, g_lanes};
    const auto norm_policy = schema_norm_policy(bg_exec, norm_kernel);
    const double batch_scale = static_cast<double>(n_train) / static_cast<double>(batch_rows);
    const uint64_t thresh_nt = (0ULL - n_train) % n_train;

    for(int step = 0; step < n_steps; step++) {
        const uint64_t step_seed = 0x9E3779B97F4A7C15ULL ^ sv.hash ^
                                   (cand_adam_step * 0xBF58476D1CE4E5B9ULL) ^
                                   (static_cast<uint64_t>(sl.gslot + 1) * 0x94D049BB133111EBULL);

        if(!is_potential) {
            /* 1a. Head::Vector / SymmetricTensor: team-parallel micro-batched (b_tile in {1,2,4})
             * forward/backward with register weight reuse, per-output standardization, and active masking. */
            auto fwd_bwd_kernel = KOKKOS_LAMBDA(const TeamMem &team) {
                const uint64_t lane = static_cast<uint64_t>(team.league_rank());
                double *g_lane = d_lgrad + lane * n_params;
                double *scr_base = nullptr;
                if(use_shmem) {
                    Kokkos::View<double*, typename ExecSpace::scratch_memory_space,
                                 Kokkos::MemoryTraits<Kokkos::Unmanaged>> scr(team.team_scratch(0), team_shmem_elems);
                    scr_base = scr.data();
                }

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_params),
                    [&](const uint64_t p) { g_lane[p] = 0.0; });
                team.team_barrier();

                const double w_sum = *d_wsum;
                if(!(w_sum > 0.0) || !(w_sum == w_sum)) {
                    Kokkos::single(Kokkos::PerTeam(team), [&]() { Kokkos::atomic_exchange(d_fault, 1u); });
                    return;
                }
                const double inv_w_denom = batch_scale / w_sum;
                const double *y_mean   = std_on ? (d_aux + std_off) : nullptr;
                const double *y_std    = std_on ? (d_aux + std_off + D_out) : nullptr;
                const double *y_active = std_on ? (d_aux + std_off + 2ULL * D_out) : nullptr;

                for(uint64_t idx0 = lane * b_tile; idx0 < batch_rows; idx0 += n_lanes * b_tile) {
                    const uint64_t nb = (idx0 + b_tile <= batch_rows) ? b_tile : (batch_rows - idx0);
                    uint64_t r_b[4] = {0ULL, 0ULL, 0ULL, 0ULL};
                    double   w_b[4] = {0.0, 0.0, 0.0, 0.0};
                    double *tape_b[4] = {nullptr, nullptr, nullptr, nullptr};
                    double *pre_b[4]  = {nullptr, nullptr, nullptr, nullptr};
                    double *adj0_b[4] = {nullptr, nullptr, nullptr, nullptr};
                    double *adj1_b[4] = {nullptr, nullptr, nullptr, nullptr};

                    for(uint64_t bi = 0; bi < nb; bi++) {
                        const uint64_t idx = idx0 + bi;
                        uint64_t r = idx;
                        if(batch_rows < n_train) {
                            uint64_t st = step_seed ^ ((idx + 1ULL) * 0x9E3779B97F4A7C15ULL);
                            uint64_t rnd = 0ULL;
                            do {
                                st += 0x9E3779B97F4A7C15ULL;
                                uint64_t z = st;
                                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                                rnd = z ^ (z >> 31);
                            } while(rnd < thresh_nt);
                            r = rnd % n_train;
                        }
                        r_b[bi] = r;
                        w_b[bi] = d_train[r * stride + (stride - 1ULL)] * inv_w_denom;
                        if(use_shmem) {
                            double *slot = scr_base + bi * shmem_elems;
                            tape_b[bi] = slot;
                            pre_b[bi]  = slot + tape_el;
                            adj0_b[bi] = slot + 2ULL * tape_el;
                            adj1_b[bi] = adj0_b[bi] + mw;
                        } else {
                            tape_b[bi] = d_tape + lane * tape_el;
                            pre_b[bi]  = d_pre  + lane * tape_el;
                            adj0_b[bi] = d_adj  + lane * 2ULL * mw;
                            adj1_b[bi] = adj0_b[bi] + mw;
                        }
                    }

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, D_in),
                        [&](const uint64_t i) {
                            for(uint64_t bi = 0; bi < nb; bi++) {
                                tape_b[bi][i] = d_train[r_b[bi] * stride + i];
                            }
                        });
                    team.team_barrier();

                    /* Forward through all layers with nb-row weight reuse */
                    for(uint64_t l = 0; l < nl; l++) {
                        const ml_schema::Layer L = d_layers[l];
                        const uint64_t off_in  = d_tape_offs[l];
                        const uint64_t off_out = d_tape_offs[l + 1ULL];

                        if(L.spec.kind == ml_schema::LayerKind::Affine && d_aux) {
                            const double *mean = d_aux + L.aux_offset;
                            const double *inv  = mean + L.spec.input;
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, L.spec.input),
                                [&](const uint64_t i) {
                                    const double mu = mean[i], iv = inv[i];
                                    for(uint64_t bi = 0; bi < nb; bi++) {
                                        tape_b[bi][off_out + i] = ml_schema::math::affine_d012(tape_b[bi][off_in + i], mu, iv).value;
                                    }
                                });
                        } else if(L.spec.kind == ml_schema::LayerKind::AsinhRadial) {
                            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                                for(uint64_t bi = 0; bi < nb; bi++) {
                                    const double xv[3] = {tape_b[bi][off_in + 0], tape_b[bi][off_in + 1], tape_b[bi][off_in + 2]};
                                    double q[4], J[4][3];
                                    ml_schema::math::asinh_radial_3to4(xv, q, J);
                                    for(int o = 0; o < 4; o++) {tape_b[bi][off_out + (uint64_t)o] = q[o];}
                                }
                            });
                        } else if(L.spec.kind == ml_schema::LayerKind::MultiAsinhRadial && d_aux) {
                            const double *anc_base = d_aux + L.aux_offset;
                            const uint64_t n_anc   = L.spec.frequencies;
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_anc),
                                [&](const uint64_t m) {
                                    const double *anc = anc_base + 4ULL * m;
                                    for(uint64_t bi = 0; bi < nb; bi++) {
                                        const double xv[3] = {tape_b[bi][off_in + 0], tape_b[bi][off_in + 1], tape_b[bi][off_in + 2]};
                                        double q[4], J[4][3];
                                        ml_schema::math::asinh_radial_shifted_3to4(xv, anc, anc[3], q, J);
                                        for(int o = 0; o < 4; o++) {tape_b[bi][off_out + 4ULL * m + (uint64_t)o] = q[o];}
                                    }
                                });
                        } else if(L.spec.kind == ml_schema::LayerKind::Fourier ||
                                  L.spec.kind == ml_schema::LayerKind::FourierDamped) {
                            const bool damped = (L.spec.kind == ml_schema::LayerKind::FourierDamped);
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, L.spec.output),
                                [&](const uint64_t o) {
                                    const auto ff = ml_schema::math::fourier_feature(o, L.spec.input);
                                    for(uint64_t bi = 0; bi < nb; bi++) {
                                        const double xv = tape_b[bi][off_in + ff.input];
                                        tape_b[bi][off_out + o] = ff.identity ? xv
                                                                              : (damped ? ml_schema::math::fourier_damped_d012(xv, ff.frequency, ff.cosine).value
                                                                                        : ml_schema::math::fourier_d012(xv, ff.frequency, ff.cosine).value);
                                    }
                                });
                        } else {
                            const double *W = d_params + L.parameter_offset;
                            const double *b = W + L.spec.output * L.spec.input;
                            const uint64_t l_in = L.spec.input;
                            const bool is_res = (L.spec.kind == ml_schema::LayerKind::Residual);
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, L.spec.output),
                                [&](const uint64_t o) {
                                    const double *wrow = W + o * l_in;
                                    const double bo = b[o];
                                    double z0 = bo, z1 = bo, z2 = bo, z3 = bo;
                                    for(uint64_t k = 0; k < l_in; k++) {
                                        const double wv = wrow[k];
                                        z0 += wv * tape_b[0][off_in + k];
                                        if(nb > 1ULL) {z1 += wv * tape_b[1][off_in + k];}
                                        if(nb > 2ULL) {z2 += wv * tape_b[2][off_in + k];}
                                        if(nb > 3ULL) {z3 += wv * tape_b[3][off_in + k];}
                                    }
                                    const double zv[4] = {z0, z1, z2, z3};
                                    for(uint64_t bi = 0; bi < nb; bi++) {
                                        pre_b[bi][off_out + o] = zv[bi];
                                        const auto act = ml_schema::math::activation_d012(L.spec.activation, zv[bi]);
                                        tape_b[bi][off_out + o] = is_res
                                                                ? ml_schema::math::dense_finalize(act, tape_b[bi][off_in + o])
                                                                : ml_schema::math::dense_finalize(act);
                                    }
                                });
                        }
                        team.team_barrier();
                    }

                    /* Output Huber derivative (standardized & active-masked when std_on == true) */
                    const uint64_t off_last = d_tape_offs[nl];
                    double **adj_cur = adj0_b;
                    double **adj_nxt = adj1_b;
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, D_out),
                        [&](const uint64_t o) {
                            const bool col_active = (!std_on) || (y_active[o] > 0.5 && y_std[o] > 1.0e-12);
                            const double mu_o  = std_on ? y_mean[o] : 0.0;
                            const double inv_s = (std_on && col_active) ? (1.0 / y_std[o]) : 1.0;
                            for(uint64_t bi = 0; bi < nb; bi++) {
                                const double yp = tape_b[bi][off_last + o];
                                if(!(yp == yp) || ::fabs(yp) > 1.0e100) {
                                    Kokkos::atomic_exchange(d_fault, 1u);
                                    adj_cur[bi][o] = 0.0;
                                } else if(!col_active) {
                                    adj_cur[bi][o] = 0.0;
                                } else {
                                    const double tgt_raw = d_train[r_b[bi] * stride + D_in + o];
                                    const double tgt_eff = std_on ? ((tgt_raw - mu_o) * inv_s) : tgt_raw;
                                    const auto ld = ml_schema::math::huber(yp, tgt_eff, huber_delta, 1.0);
                                    const double ow = (use_out_w && d_out_w) ? d_out_w[o].loss_weight : 1.0;
                                    adj_cur[bi][o] = w_b[bi] * ow * ld.derivative;
                                }
                            }
                        });
                    team.team_barrier();

                    /* Reverse through layers with nb-row tiled weight-gradient accumulation */
                    for(int64_t li = static_cast<int64_t>(nl) - 1; li >= 0; li--) {
                        const uint64_t l = static_cast<uint64_t>(li);
                        const ml_schema::Layer L = d_layers[l];
                        if(L.spec.kind == ml_schema::LayerKind::Affine) {
                            if(l > 0 && d_aux) {
                                const double *inv = d_aux + L.aux_offset + L.spec.input;
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, L.spec.input),
                                    [&](const uint64_t i) {
                                        const double iv = inv[i];
                                        for(uint64_t bi = 0; bi < nb; bi++) {
                                            adj_nxt[bi][i] = adj_cur[bi][i] * iv;
                                        }
                                    });
                                team.team_barrier();
                                double **tmp = adj_cur; adj_cur = adj_nxt; adj_nxt = tmp;
                            }
                            continue;
                        }
                        if(L.spec.kind == ml_schema::LayerKind::AsinhRadial ||
                           L.spec.kind == ml_schema::LayerKind::MultiAsinhRadial) {
                            continue;
                        }
                        if(L.spec.kind == ml_schema::LayerKind::Fourier ||
                           L.spec.kind == ml_schema::LayerKind::FourierDamped) {
                            if(l > 0) {
                                const bool damped = (L.spec.kind == ml_schema::LayerKind::FourierDamped);
                                const uint64_t off_in = d_tape_offs[l];
                                const uint64_t in_cnt = L.spec.input;
                                const uint64_t n_freq = L.spec.frequencies;
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, in_cnt),
                                    [&](const uint64_t j) {
                                        for(uint64_t bi = 0; bi < nb; bi++) {
                                            const double xv = tape_b[bi][off_in + j];
                                            double acc = adj_cur[bi][j];
                                            for(uint64_t f = 0; f < n_freq; f++) {
                                                const uint64_t o_sin = in_cnt + f * 2ULL * in_cnt + 2ULL * j;
                                                const uint64_t o_cos = o_sin + 1ULL;
                                                acc += adj_cur[bi][o_sin] * (damped ? ml_schema::math::fourier_damped_d012(xv, f, false).first : ml_schema::math::fourier_d012(xv, f, false).first);
                                                acc += adj_cur[bi][o_cos] * (damped ? ml_schema::math::fourier_damped_d012(xv, f, true).first  : ml_schema::math::fourier_d012(xv, f, true).first);
                                            }
                                            adj_nxt[bi][j] = acc;
                                        }
                                    });
                                team.team_barrier();
                                double **tmp = adj_cur; adj_cur = adj_nxt; adj_nxt = tmp;
                            }
                            continue;
                        }
                        const uint64_t off_in  = d_tape_offs[l];
                        const uint64_t off_out = d_tape_offs[l + 1ULL];
                        const double *W   = d_params + L.parameter_offset;
                        double *gW        = g_lane + L.parameter_offset;
                        double *gb        = gW + L.spec.output * L.spec.input;

                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, L.spec.output),
                            [&](const uint64_t o) {
                                double sb = 0.0;
                                for(uint64_t bi = 0; bi < nb; bi++) {
                                    const auto act = ml_schema::math::activation_d012(L.spec.activation, pre_b[bi][off_out + o]);
                                    const double bz = ml_schema::math::reverse_activation_begin(act, adj_cur[bi][o]);
                                    pre_b[bi][off_out + o] = bz;
                                    sb += bz;
                                }
                                gb[o] += sb;
                            });
                        team.team_barrier();

                        const uint64_t l_in = L.spec.input;
                        const uint64_t n_w  = L.spec.output * l_in;
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_w),
                            [&](const uint64_t wi) {
                                const uint64_t o = wi / l_in;
                                const uint64_t i = wi % l_in;
                                double sw = pre_b[0][off_out + o] * tape_b[0][off_in + i];
                                if(nb > 1ULL) {sw += pre_b[1][off_out + o] * tape_b[1][off_in + i];}
                                if(nb > 2ULL) {sw += pre_b[2][off_out + o] * tape_b[2][off_in + i];}
                                if(nb > 3ULL) {sw += pre_b[3][off_out + o] * tape_b[3][off_in + i];}
                                gW[wi] += sw;
                            });
                        team.team_barrier();

                        if(l > 0) {
                            const uint64_t l_out = L.spec.output;
                            const bool is_res = (L.spec.kind == ml_schema::LayerKind::Residual);
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, l_in),
                                [&](const uint64_t i) {
                                    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                                    for(uint64_t o = 0; o < l_out; o++) {
                                        const double wv = W[o * l_in + i];
                                        s0 += wv * pre_b[0][off_out + o];
                                        if(nb > 1ULL) {s1 += wv * pre_b[1][off_out + o];}
                                        if(nb > 2ULL) {s2 += wv * pre_b[2][off_out + o];}
                                        if(nb > 3ULL) {s3 += wv * pre_b[3][off_out + o];}
                                    }
                                    if(is_res) {
                                        s0 += adj_cur[0][i];
                                        if(nb > 1ULL) {s1 += adj_cur[1][i];}
                                        if(nb > 2ULL) {s2 += adj_cur[2][i];}
                                        if(nb > 3ULL) {s3 += adj_cur[3][i];}
                                    }
                                    adj_nxt[0][i] = s0;
                                    if(nb > 1ULL) {adj_nxt[1][i] = s1;}
                                    if(nb > 2ULL) {adj_nxt[2][i] = s2;}
                                    if(nb > 3ULL) {adj_nxt[3][i] = s3;}
                                });
                            team.team_barrier();
                            double **tmp = adj_cur; adj_cur = adj_nxt; adj_nxt = tmp;
                        }
                    }
                }
            };
            TeamPol tpol = TeamPol(bg_exec, static_cast<int>(n_lanes), Kokkos::AUTO());
            if(use_shmem) {tpol.set_scratch_size(0, Kokkos::PerTeam(team_shmem_bytes));}
            if(kExecIsDevice) {
                const int tmax = std::max(1, tpol.team_size_max(fwd_bwd_kernel, Kokkos::ParallelForTag()));
                const int want = (mw <= 64ULL) ? 64 : 128;
                tpol = TeamPol(bg_exec, static_cast<int>(n_lanes), std::min(want, tmax));
                if(use_shmem) {tpol.set_scratch_size(0, Kokkos::PerTeam(team_shmem_bytes));}
            }
            Kokkos::parallel_for("ml_tr_fwd_bwd", tpol, fwd_bwd_kernel);
        } else {
            /* 1b. Head::Potential: exact reverse-over-forward autodiff for a = -grad Phi_theta
             * supporting Affine, Fourier, Dense, Residual with Tanh/Silu/GeluTanh/Linear and
             * optional isotropic g_rms standardization + optional value supervision. */
            auto pot_fwd_bwd_kernel = KOKKOS_LAMBDA(const TeamMem &team) {
                const uint64_t lane = static_cast<uint64_t>(team.league_rank());
                double *g_lane = d_lgrad + lane * n_params;
                double *tape = nullptr, *pre = nullptr, *adj0 = nullptr;
                if(use_shmem) {
                    Kokkos::View<double*, typename ExecSpace::scratch_memory_space,
                                 Kokkos::MemoryTraits<Kokkos::Unmanaged>> scr(team.team_scratch(0), team_shmem_elems);
                    tape = scr.data();
                    pre  = tape + tape_el;
                    adj0 = pre  + tape_el;
                } else {
                    tape = d_tape + lane * tape_el;
                    pre  = d_pre  + lane * tape_el;
                    adj0 = d_adj  + lane * 2ULL * n_ch * mw;
                }
                double *adj1 = adj0 + n_ch * mw;

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_params),
                    [&](const uint64_t p) { g_lane[p] = 0.0; });
                team.team_barrier();

                const double w_sum = *d_wsum;
                if(!(w_sum > 0.0) || !(w_sum == w_sum)) {
                    Kokkos::single(Kokkos::PerTeam(team), [&]() { Kokkos::atomic_exchange(d_fault, 1u); });
                    return;
                }
                const double inv_w_denom = batch_scale / w_sum;
                const double phi_mu    = std_on ? d_aux[std_off + 0ULL] : 0.0;
                const double g_rms     = std_on ? d_aux[std_off + 1ULL] : 1.0;
                const bool   g_active  = (!std_on) || (d_aux[std_off + 2ULL] > 0.5 && g_rms > 1.0e-12);
                const double inv_g_rms = (std_on && g_active) ? (1.0 / g_rms) : 1.0;

                for(uint64_t idx = lane; idx < batch_rows; idx += n_lanes) {
                    uint64_t r = idx;
                    if(batch_rows < n_train) {
                        uint64_t st = step_seed ^ ((idx + 1ULL) * 0x9E3779B97F4A7C15ULL);
                        uint64_t rnd = 0ULL;
                        do {
                            st += 0x9E3779B97F4A7C15ULL;
                            uint64_t z = st;
                            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                            rnd = z ^ (z >> 31);
                        } while(rnd < thresh_nt);
                        r = rnd % n_train;
                    }
                    const double *row = d_train + r * stride;
                    const double w_r  = row[stride - 1ULL] * inv_w_denom;

                    /* Seed value channel (0) and directional derivative channels (1..d_deriv) */
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, D_in),
                        [&](const uint64_t i) {
                            tape[i] = row[i];
                            for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                tape[(1ULL + dr) * tape_scalar_el + i] = (i == dr) ? 1.0 : 0.0;
                            }
                        });
                    team.team_barrier();

                    /* Forward value + first directional derivatives */
                    for(uint64_t l = 0; l < nl; l++) {
                        const ml_schema::Layer L = d_layers[l];
                        const uint64_t off_in  = d_tape_offs[l];
                        const uint64_t off_out = d_tape_offs[l + 1ULL];

                        if(L.spec.kind == ml_schema::LayerKind::Affine && d_aux) {
                            const double *mean = d_aux + L.aux_offset;
                            const double *inv  = mean + L.spec.input;
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, L.spec.input),
                                [&](const uint64_t i) {
                                    const double mu = mean[i], iv = inv[i];
                                    tape[off_out + i] = ml_schema::math::affine_d012(tape[off_in + i], mu, iv).value;
                                    for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                        const uint64_t c_off = (1ULL + dr) * tape_scalar_el;
                                        tape[c_off + off_out + i] = iv * tape[c_off + off_in + i];
                                    }
                                });
                        } else if(L.spec.kind == ml_schema::LayerKind::AsinhRadial) {
                            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                                const double xv[3] = {tape[off_in + 0], tape[off_in + 1], tape[off_in + 2]};
                                double q[4], J[4][3];
                                ml_schema::math::asinh_radial_3to4(xv, q, J);
                                for(int o = 0; o < 4; o++) {
                                    tape[off_out + (uint64_t)o] = q[o];
                                    for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                        const uint64_t c_off = (1ULL + dr) * tape_scalar_el;
                                        double dq = 0.0;
                                        for(int j = 0; j < 3; j++) {dq += J[o][j] * tape[c_off + off_in + (uint64_t)j];}
                                        tape[c_off + off_out + (uint64_t)o] = dq;
                                    }
                                }
                            });
                        } else if(L.spec.kind == ml_schema::LayerKind::MultiAsinhRadial && d_aux) {
                            const double *anc_base = d_aux + L.aux_offset;
                            const uint64_t n_anc   = L.spec.frequencies;
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_anc),
                                [&](const uint64_t m) {
                                    const double *anc  = anc_base + 4ULL * m;
                                    const double xv[3] = {tape[off_in + 0], tape[off_in + 1], tape[off_in + 2]};
                                    double q[4], J[4][3];
                                    ml_schema::math::asinh_radial_shifted_3to4(xv, anc, anc[3], q, J);
                                    for(int o = 0; o < 4; o++) {
                                        const uint64_t out_idx = 4ULL * m + (uint64_t)o;
                                        tape[off_out + out_idx] = q[o];
                                        for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                            const uint64_t c_off = (1ULL + dr) * tape_scalar_el;
                                            double dq = 0.0;
                                            for(int j = 0; j < 3; j++) {dq += J[o][j] * tape[c_off + off_in + (uint64_t)j];}
                                            tape[c_off + off_out + out_idx] = dq;
                                        }
                                    }
                                });
                        } else if(L.spec.kind == ml_schema::LayerKind::Fourier ||
                                  L.spec.kind == ml_schema::LayerKind::FourierDamped) {
                            const bool damped = (L.spec.kind == ml_schema::LayerKind::FourierDamped);
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, L.spec.output),
                                [&](const uint64_t o) {
                                    const auto ff = ml_schema::math::fourier_feature(o, L.spec.input);
                                    if(ff.identity) {
                                        tape[off_out + o] = tape[off_in + ff.input];
                                        for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                            const uint64_t c_off = (1ULL + dr) * tape_scalar_el;
                                            tape[c_off + off_out + o] = tape[c_off + off_in + ff.input];
                                        }
                                    } else {
                                        const auto fd = damped
                                            ? ml_schema::math::fourier_damped_d012(tape[off_in + ff.input], ff.frequency, ff.cosine)
                                            : ml_schema::math::fourier_d012(tape[off_in + ff.input], ff.frequency, ff.cosine);
                                        tape[off_out + o] = fd.value;
                                        for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                            const uint64_t c_off = (1ULL + dr) * tape_scalar_el;
                                            tape[c_off + off_out + o] = fd.first * tape[c_off + off_in + ff.input];
                                        }
                                    }
                                });
                        } else {
                            const double *W = d_params + L.parameter_offset;
                            const double *b = W + L.spec.output * L.spec.input;
                            const uint64_t l_in = L.spec.input;
                            const bool is_res = (L.spec.kind == ml_schema::LayerKind::Residual);
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, L.spec.output),
                                [&](const uint64_t o) {
                                    const double *wrow = W + o * l_in;
                                    double z = b[o];
                                    for(uint64_t k = 0; k < l_in; k++) {z += wrow[k] * tape[off_in + k];}
                                    pre[off_out + o] = z;
                                    const auto act = ml_schema::math::activation_d012(L.spec.activation, z);
                                    tape[off_out + o] = is_res ? (tape[off_in + o] + act.value) : act.value;
                                    for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                        const uint64_t c_off = (1ULL + dr) * tape_scalar_el;
                                        double dz = 0.0;
                                        for(uint64_t k = 0; k < l_in; k++) {dz += wrow[k] * tape[c_off + off_in + k];}
                                        pre[c_off + off_out + o] = dz;
                                        tape[c_off + off_out + o] = is_res
                                                                  ? (tape[c_off + off_in + o] + act.first * dz)
                                                                  : (act.first * dz);
                                    }
                                });
                        }
                        team.team_barrier();
                    }

                    /* Output loss adjoints for scalar Phi (if value_targets > 0) and a = -grad Phi */
                    const uint64_t off_last = d_tape_offs[nl];
                    double *adj_cur = adj0;
                    double *adj_nxt = adj1;
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        bool fin = true;
                        const double phi_p = tape[off_last];
                        if(!(phi_p == phi_p) || ::fabs(phi_p) > 1.0e100) {fin = false;}
                        for(uint64_t dr = 0; fin && dr < d_deriv; dr++) {
                            const double dp = tape[(1ULL + dr) * tape_scalar_el + off_last];
                            if(!(dp == dp) || ::fabs(dp) > 1.0e100) {fin = false;}
                        }
                        if(!fin) {
                            Kokkos::atomic_exchange(d_fault, 1u);
                            for(uint64_t ch = 0; ch < n_ch; ch++) {adj_cur[ch * mw] = 0.0;}
                        } else if(!g_active) {
                            for(uint64_t ch = 0; ch < n_ch; ch++) {adj_cur[ch * mw] = 0.0;}
                        } else {
                            if(n_v_tgt > 0ULL) {
                                const double vt = std_on ? ((row[D_in] - phi_mu) * inv_g_rms) : row[D_in];
                                const auto ldv = ml_schema::math::huber(phi_p, vt, huber_delta, 1.0);
                                adj_cur[0] = w_r * ldv.derivative;
                            } else {
                                adj_cur[0] = 0.0;
                            }
                            const double *tgt_g = row + D_in + n_v_tgt;
                            double g_norm2 = 0.0;
                            for(uint64_t dr = 0; dr < d_deriv && dr < n_g_tgt; dr++) {
                                const double gtd = std_on ? (tgt_g[dr] * inv_g_rms) : tgt_g[dr];
                                g_norm2 += gtd * gtd;
                            }
                            /* Scale-free relative-magnitude Huber loss: under std_on gradients are
                             * divided by scalar g_rms; with std_on=false callers pre-normalize |g|
                             * to O(1), keeping the 0.04 = 0.20^2 floor dimensionless across units. */
                            const double inv_g_scale = 1.0 / ::sqrt(g_norm2 + 0.04);
                            for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                if(dr < n_g_tgt) {
                                    const double a_pred = -tape[(1ULL + dr) * tape_scalar_el + off_last];
                                    const double gt     = std_on ? (tgt_g[dr] * inv_g_rms) : tgt_g[dr];
                                    const auto ldg      = ml_schema::math::huber(
                                        a_pred * inv_g_scale, gt * inv_g_scale, huber_delta, 1.0);
                                    adj_cur[(1ULL + dr) * mw] = -w_r * ldg.derivative * inv_g_scale;
                                } else {
                                    adj_cur[(1ULL + dr) * mw] = 0.0;
                                }
                            }
                        }
                    });
                    team.team_barrier();

                    /* Reverse-over-forward through all layers */
                    for(int64_t li = static_cast<int64_t>(nl) - 1; li >= 0; li--) {
                        const uint64_t l = static_cast<uint64_t>(li);
                        const ml_schema::Layer L = d_layers[l];
                        if(L.spec.kind == ml_schema::LayerKind::Affine) {
                            if(l > 0 && d_aux) {
                                const double *inv = d_aux + L.aux_offset + L.spec.input;
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, L.spec.input),
                                    [&](const uint64_t i) {
                                        const double iv = inv[i];
                                        for(uint64_t ch = 0; ch < n_ch; ch++) {
                                            adj_nxt[ch * mw + i] = adj_cur[ch * mw + i] * iv;
                                        }
                                    });
                                team.team_barrier();
                                double *tmp = adj_cur; adj_cur = adj_nxt; adj_nxt = tmp;
                            }
                            continue;
                        }
                        if(L.spec.kind == ml_schema::LayerKind::AsinhRadial ||
                           L.spec.kind == ml_schema::LayerKind::MultiAsinhRadial) {
                            continue;
                        }
                        if(L.spec.kind == ml_schema::LayerKind::Fourier ||
                           L.spec.kind == ml_schema::LayerKind::FourierDamped) {
                            if(l > 0) {
                                const bool damped = (L.spec.kind == ml_schema::LayerKind::FourierDamped);
                                const uint64_t off_in = d_tape_offs[l];
                                const uint64_t in_cnt = L.spec.input;
                                const uint64_t n_freq = L.spec.frequencies;
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, in_cnt),
                                    [&](const uint64_t j) {
                                        const double xv = tape[off_in + j];
                                        double bv = adj_cur[j];
                                        for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                            adj_nxt[(1ULL + dr) * mw + j] = adj_cur[(1ULL + dr) * mw + j];
                                        }
                                        for(uint64_t f = 0; f < n_freq; f++) {
                                            const uint64_t o_sin = in_cnt + f * 2ULL * in_cnt + 2ULL * j;
                                            const uint64_t o_cos = o_sin + 1ULL;
                                            const auto fs = damped ? ml_schema::math::fourier_damped_d012(xv, f, false) : ml_schema::math::fourier_d012(xv, f, false);
                                            const auto fc = damped ? ml_schema::math::fourier_damped_d012(xv, f, true)  : ml_schema::math::fourier_d012(xv, f, true);
                                            bv += adj_cur[o_sin] * fs.first + adj_cur[o_cos] * fc.first;
                                            for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                                const double dxj = tape[(1ULL + dr) * tape_scalar_el + off_in + j];
                                                const double bds = adj_cur[(1ULL + dr) * mw + o_sin];
                                                const double bdc = adj_cur[(1ULL + dr) * mw + o_cos];
                                                bv += (bds * fs.second + bdc * fc.second) * dxj;
                                                adj_nxt[(1ULL + dr) * mw + j] += bds * fs.first + bdc * fc.first;
                                            }
                                        }
                                        adj_nxt[j] = bv;
                                    });
                                team.team_barrier();
                                double *tmp = adj_cur; adj_cur = adj_nxt; adj_nxt = tmp;
                            }
                            continue;
                        }

                        const uint64_t off_in  = d_tape_offs[l];
                        const uint64_t off_out = d_tape_offs[l + 1ULL];
                        const double *W = d_params + L.parameter_offset;
                        double *gW      = g_lane + L.parameter_offset;
                        double *gb      = gW + L.spec.output * L.spec.input;

                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, L.spec.output),
                            [&](const uint64_t o) {
                                const auto act = ml_schema::math::activation_d012(L.spec.activation, pre[off_out + o]);
                                double bz = ml_schema::math::reverse_activation_begin(act, adj_cur[o]);
                                for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                    const uint64_t c_off = (1ULL + dr) * tape_scalar_el;
                                    const double bdy = adj_cur[(1ULL + dr) * mw + o];
                                    const double dz  = pre[c_off + off_out + o];
                                    bz += bdy * act.second * dz;
                                    pre[c_off + off_out + o] = ml_schema::math::reverse_direction(act, bdy);
                                }
                                pre[off_out + o] = bz;
                                gb[o] += bz;
                            });
                        team.team_barrier();

                        const uint64_t l_in = L.spec.input;
                        const uint64_t n_w  = L.spec.output * l_in;
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_w),
                            [&](const uint64_t wi) {
                                const uint64_t o = wi / l_in;
                                const uint64_t i = wi % l_in;
                                double gw = pre[off_out + o] * tape[off_in + i];
                                for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                    const uint64_t c_off = (1ULL + dr) * tape_scalar_el;
                                    gw += pre[c_off + off_out + o] * tape[c_off + off_in + i];
                                }
                                gW[wi] += gw;
                            });
                        team.team_barrier();

                        if(l > 0) {
                            const uint64_t l_out = L.spec.output;
                            const bool is_res = (L.spec.kind == ml_schema::LayerKind::Residual);
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, l_in),
                                [&](const uint64_t i) {
                                    double bi = 0.0;
                                    for(uint64_t o = 0; o < l_out; o++) {
                                        bi += W[o * l_in + i] * pre[off_out + o];
                                    }
                                    if(is_res) {bi += adj_cur[i];}
                                    adj_nxt[i] = bi;
                                    for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                        const uint64_t c_off = (1ULL + dr) * tape_scalar_el;
                                        double bdi = 0.0;
                                        for(uint64_t o = 0; o < l_out; o++) {
                                            bdi += W[o * l_in + i] * pre[c_off + off_out + o];
                                        }
                                        if(is_res) {bdi += adj_cur[(1ULL + dr) * mw + i];}
                                        adj_nxt[(1ULL + dr) * mw + i] = bdi;
                                    }
                                });
                            team.team_barrier();
                            double *tmp = adj_cur; adj_cur = adj_nxt; adj_nxt = tmp;
                        }
                    }
                }
            };
            TeamPol tpol = TeamPol(bg_exec, static_cast<int>(n_lanes), Kokkos::AUTO());
            if(use_shmem) {tpol.set_scratch_size(0, Kokkos::PerTeam(team_shmem_bytes));}
            if(kExecIsDevice) {
                const int tmax = std::max(1, tpol.team_size_max(pot_fwd_bwd_kernel, Kokkos::ParallelForTag()));
                const int want = (mw <= 64ULL) ? 64 : 128;
                tpol = TeamPol(bg_exec, static_cast<int>(n_lanes), std::min(want, tmax));
                if(use_shmem) {tpol.set_scratch_size(0, Kokkos::PerTeam(team_shmem_bytes));}
            }
            Kokkos::parallel_for("ml_tr_pot_fwd_bwd", tpol, pot_fwd_bwd_kernel);
        }

        /* 2. Reduce lane_gradients -> partial_gradient */
        Kokkos::parallel_for("ml_tr_reduce_grad",
            Kokkos::RangePolicy<ExecSpace>(bg_exec, 0, static_cast<int64_t>(n_params)),
            KOKKOS_LAMBDA(const int64_t pi) {
                const uint64_t p = static_cast<uint64_t>(pi);
                double s = 0.0;
                for(uint64_t lane = 0; lane < n_lanes; lane++) {
                    s += d_lgrad[lane * n_params + p];
                }
                d_pgrad[p] = s;
            });

        /* 3. Team-parallel stable norm tiles, using the existing prepared partials. */
        Kokkos::parallel_for("ml_tr_gnorm_tile", norm_policy, norm_kernel);

        Kokkos::parallel_for("ml_tr_gnorm_merge",
            Kokkos::RangePolicy<ExecSpace>(bg_exec, 0, 1),
            KOKKOS_LAMBDA(const int64_t) {
                ml_schema::math::SquaredNorm acc{};
                for(uint64_t l = 0; l < g_lanes; l++) {
                    acc = ml_schema::math::squared_norm_merge(acc, d_gnorm[l]);
                }
                d_gnorm[g_lanes] = acc;
                double cf = 1.0;
                if(acc.faults != 0u || ml_schema::math::global_clip_factor(acc, grad_clip, cf) != 0u) {
                    Kokkos::atomic_exchange(d_fault, 1u);
                }
            });

        /* 4. GPU Optimizer step (Adam / Momentum / RMSprop) with cosine LR annealing over
         *    train_steps_total (lr -> 0.02 * lr, hitting exact endpoint on final step).
         *    Prior-stage faults suppress updates; a per-parameter post-update fault rejects the attempt. */
        const int tot_s = std::max(1, sl.train_steps_total);
        const double prog = (tot_s > 1)
                          ? std::min(1.0, static_cast<double>(sl.train_steps_done + step) / static_cast<double>(tot_s - 1))
                          : 1.0;
        const double lr_step = (tot_s > 1)
                             ? (lr * (0.02 + 0.98 * 0.5 * (1.0 + std::cos(3.14159265358979323846 * prog))))
                             : lr;
        cand_adam_step++;
        const double t_d = static_cast<double>(cand_adam_step);
        const double bias1 = 1.0 - std::pow(0.9, t_d);
        const double bias2 = 1.0 - std::pow(0.999, t_d);
        Kokkos::parallel_for("ml_tr_opt_step",
            Kokkos::RangePolicy<ExecSpace>(bg_exec, 0, static_cast<int64_t>(n_params)),
            KOKKOS_LAMBDA(const int64_t pi) {
                if(*d_fault != 0u) {return;}
                double cf = 1.0;
                if(ml_schema::math::global_clip_factor(d_gnorm[g_lanes], grad_clip, cf) != 0u) {
                    Kokkos::atomic_exchange(d_fault, 1u);
                    return;
                }
                ml_schema::math::OptimizerStep ostep{};
                ostep.learning_rate  = lr_step;
                ostep.weight_decay   = wd;
                ostep.gradient_scale = cf;
                ostep.bias1          = bias1;
                ostep.bias2          = bias2;
                const uint64_t p = static_cast<uint64_t>(pi);
                ml_schema::math::optimizer_step(opt_kind, ostep, d_pgrad[p], d_params[p], d_m1[p], d_m2[p]);
                const double wv = d_params[p];
                if(!(wv == wv) || ::fabs(wv) > 1.0e100) {
                    Kokkos::atomic_exchange(d_fault, 1u);
                }
            });
    }

    /* Commit candidate bank -> slay.work strictly when zero faults occurred across the chunk. */
    Kokkos::parallel_for("ml_tr_commit_cand",
        Kokkos::RangePolicy<ExecSpace>(bg_exec, 0, static_cast<int64_t>(n_params)),
        KOKKOS_LAMBDA(const int64_t pi) {
            if(*d_fault != 0u) {return;}
            const uint64_t p = static_cast<uint64_t>(pi);
            d_work_params[p] = d_params[p];
            d_work_m1[p]     = d_m1[p];
            d_work_m2[p]     = d_m2[p];
        });

    Kokkos::deep_copy(bg_exec, bk.pin_train_fault, bk.dev_train_fault);
    if(sl.dag_ev.record(bg_exec) != 0) {
        sl.quarantined = true;
        return false;
    }
    sl.pending_train_steps    = n_steps;
    sl.pending_work_adam_step = cand_adam_step;
    sl.train_ev_pending       = true;
    return true;
}

/* REAL GPU holdout forward eval + GPU merge_rank_tile sort + GPU validation_summary + per-stratum certification */
static bool validate_holdout_device(SchemaSlotState &sl, const SchemaOpState &op, const ExecSpace &bg_exec)
{
    if(!sl.active_backing || sl.n_hold < 8ULL || !sl.dag_ev_created) {return false;}
    sl.active_attempt_policy_hash = compute_validation_policy_hash(op, sl);
    SchemaArenaBacking &bk = *sl.active_backing;
    const ml_schema::ShapeView sv = op.agreed_shape.view();
    const auto &slay = bk.layout.slots[0];
    unsigned char *abase = static_cast<unsigned char *>(bk.arena_ptr());

    const double *d_params     = slice_ptr(abase, slay.work.parameters);
    const double *d_aux        = slice_ptr(abase, slay.work.auxiliary);
    if(!d_aux) {
        for(uint64_t l = 0; l < sv.layers.count; l++) {
            const auto lk = sv.layers.data[l].spec.kind;
            if(lk == ml_schema::LayerKind::Affine || lk == ml_schema::LayerKind::MultiAsinhRadial) {return false;}
        }
    }
    const double *d_hold       = slice_ptr(abase, slay.samples[1]);
    const ml_schema::Count *d_hst = slice_ptr(abase, slay.group_keys[1]);
    double *d_inf_tape         = slice_ptr(abase, slay.inference_tape);
    double *d_errors           = slice_ptr(abase, slay.errors);
    double *d_sort_scr         = slice_ptr(abase, slay.sort_scratch);
    const ml_schema::Layer *d_layers = slice_ptr(abase, bk.layout.layers);
    ml_schema::math::ErrorValidation *d_ev = slice_ptr(abase, slay.validation);
    ml_schema::math::ValidationStatistics *d_vstats = slice_ptr(abase, slay.validation_statistics);
    double *d_st_sq            = bk.dev_st_err_sq.data();
    double *d_st_cse           = bk.dev_st_comp_se.data();
    double *d_st_cbias         = bk.dev_st_comp_bias.data();
    double *d_st_cmax          = bk.dev_st_comp_max.data();
    double *d_st_ctgt2         = bk.dev_st_comp_tgt2.data();
    double *d_st_clvl          = bk.dev_st_comp_lvl.data();
    double *d_st_cx            = bk.dev_st_comp_x.data();
    double *d_st_cx2           = bk.dev_st_comp_x2.data();
    double *d_st_cex           = bk.dev_st_comp_ex.data();
    uint64_t *d_st_cnt         = bk.dev_st_cnt.data();
    ValidationReceipt *d_rcpt  = bk.dev_val_rcpt.data();

    const uint64_t D_in        = sv.spec.input;
    const uint64_t D_out       = target_output_count(sv);
    const uint64_t stride      = sv.sample_stride;
    const uint64_t nl          = sv.layers.count;
    const uint64_t mw          = std::max<uint64_t>(sv.max_width, std::max(D_in, sv.spec.output));
    const uint64_t n_hold      = std::min<uint64_t>(sl.n_hold, bk.layout.spec.holdout_rows);
    const uint64_t n_inf_lanes = std::min<uint64_t>(bk.layout.spec.inference_lanes, std::max<uint64_t>(1ULL, n_hold));
    const bool is_potential    = (sv.spec.head == ml_schema::Head::Potential &&
                                  sv.spec.gradient_targets > 0ULL &&
                                  sv.spec.derivative_inputs > 0ULL);
    const uint64_t d_deriv     = is_potential ? sv.spec.derivative_inputs : 0ULL;
    const uint64_t n_v_tgt     = sv.spec.value_targets;
    const uint64_t n_g_tgt     = sv.spec.gradient_targets;
    const uint64_t n_ch        = is_potential ? (1ULL + d_deriv) : 1ULL;
    const bool std_on          = (op.spec.standardize_outputs && d_aux != nullptr &&
                                  op.std_aux_offset + std_aux_count_for_spec(sv.spec) <= sv.auxiliary);
    const uint64_t std_off     = op.std_aux_offset;
    const double tol_med       = op.spec.gate_tol_med;
    const double tol_p95       = op.spec.gate_tol_p95;
    const double tol_max       = op.spec.gate_tol_max;

    /* Stage per-output physical validation gates asynchronously on bg_exec */
    for(uint64_t o = 0; o < D_out; o++) {
        OutputGateSpec g{};
        if(o < sl.slot_out_gates.size()) {g = sl.slot_out_gates[o];}
        if(!std::isfinite(g.scale) || g.scale <= 0.0) {g.scale = 1.0;}
        if(g.level_in_col >= static_cast<int32_t>(D_in) ||
           (g.level_in_col >= 0 && (!std::isfinite(g.level_in_half) || !std::isfinite(g.level_in_mid)))) {
            g.level_in_col = -1;
        }
        /* Preserve finite negative asinh_s (log-ratio decode floor = -asinh_s) when level_in_col is valid */
        if(!std::isfinite(g.asinh_s) || (g.asinh_s < 0.0 && g.level_in_col < 0)) {g.asinh_s = 0.0;}
        if(!std::isfinite(g.tol_rms) || g.tol_rms <= 0.0) {g.tol_rms = tol_med;}
        if(!std::isfinite(g.tol_rms_r) || g.tol_rms_r < 0.0) {g.tol_rms_r = 0.0;}
        if(!std::isfinite(g.tol_rms_f) || g.tol_rms_f < 0.0) {g.tol_rms_f = 0.0;}
        if(!std::isfinite(g.tol_bias) || g.tol_bias <= 0.0) {g.tol_bias = 0.50 * g.tol_rms;}
        if(!std::isfinite(g.tol_bias_r) || g.tol_bias_r < 0.0) {g.tol_bias_r = 0.0;}
        if(!std::isfinite(g.tol_bias_f) || g.tol_bias_f < 0.0) {g.tol_bias_f = 0.0;}
        if(!std::isfinite(g.tol_max) || g.tol_max <= 0.0) {g.tol_max = tol_max;}
        if(!std::isfinite(g.level_min) || g.level_min <= 0.0) {g.level_min = 1.0e-4;}
        if(g.slope_in_col >= static_cast<int32_t>(D_in)) {g.slope_in_col = -1;}
        /* Fail closed on malformed declared err_log_scale_col instead of silently disabling physical scaling. */
        if(g.err_log_scale_col < -1 || g.err_log_scale_col >= static_cast<int32_t>(D_in)) {return false;}
        if(!std::isfinite(g.tol_slope) || g.tol_slope < 0.0) {g.tol_slope = 0.0;}
        if(!std::isfinite(g.slope_min_var) || g.slope_min_var <= 0.0) {g.slope_min_var = 1.0e-4;}
        bk.pin_out_gates(o) = g;
    }
    Kokkos::deep_copy(bg_exec, bk.dev_out_gates, bk.pin_out_gates);
    const OutputGateSpec *d_out_gates = bk.dev_out_gates.data();

    Kokkos::parallel_for("ml_val_zero",
        Kokkos::RangePolicy<ExecSpace>(bg_exec, 0, ML_SCHEMA_MAX_STRATA),
        KOKKOS_LAMBDA(const int64_t s) {
            d_st_sq[s]  = 0.0;
            d_st_cnt[s] = 0ULL;
            for(uint64_t o = 0; o < D_out; o++) {
                const size_t idx = static_cast<size_t>(s) * static_cast<size_t>(D_out) + static_cast<size_t>(o);
                d_st_cse[idx]   = 0.0;
                d_st_cbias[idx] = 0.0;
                d_st_cmax[idx]  = 0.0;
                d_st_ctgt2[idx] = 0.0;
                d_st_clvl[idx]  = 0.0;
                d_st_cx[idx]    = 0.0;
                d_st_cx2[idx]   = 0.0;
                d_st_cex[idx]   = 0.0;
            }
            if(s == 0) {
                *d_rcpt = ValidationReceipt{};
                d_ev[0] = ml_schema::math::ErrorValidation{};
            }
        });

    /* 1. GPU team-parallel holdout inference (decoded strictly into PHYSICAL units!) + per-stratum gates */
    using TeamPol = Kokkos::TeamPolicy<ExecSpace>;
    using TeamMem = typename TeamPol::member_type;
    const size_t val_scr_elems = static_cast<size_t>(2ULL * n_ch * mw);
    const size_t val_scr_bytes = val_scr_elems * sizeof(double);
    const bool val_use_shmem   = (kExecIsDevice && val_scr_bytes <= 32768u);
    TeamPol vpol = TeamPol(bg_exec, static_cast<int>(n_inf_lanes), Kokkos::AUTO());
    if(val_use_shmem) {vpol.set_scratch_size(0, Kokkos::PerTeam(val_scr_bytes));}
    auto val_eval_kernel = KOKKOS_LAMBDA(const TeamMem &team) {
            const uint64_t lane = static_cast<uint64_t>(team.league_rank());
            double *buf_a = nullptr;
            if(val_use_shmem) {
                Kokkos::View<double*, typename ExecSpace::scratch_memory_space,
                             Kokkos::MemoryTraits<Kokkos::Unmanaged>> scr(team.team_scratch(0), val_scr_elems);
                buf_a = scr.data();
            } else {
                buf_a = d_inf_tape + lane * 2ULL * n_ch * mw;
            }
            double *buf_b = buf_a + n_ch * mw;

            for(uint64_t r = lane; r < n_hold; r += n_inf_lanes) {
                const double *row = d_hold + r * stride;
                const double *tgt = row + D_in;

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, D_in),
                    [&](const uint64_t i) {
                        buf_a[i] = row[i];
                        if(is_potential) {
                            for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                buf_a[(1ULL + dr) * mw + i] = (i == dr) ? 1.0 : 0.0;
                            }
                        }
                    });
                team.team_barrier();

                double *cur = buf_a;
                double *nxt = buf_b;
                for(uint64_t l = 0; l < nl; l++) {
                    const ml_schema::Layer L = d_layers[l];
                    const ml_schema::math::Tile in_tile{0ULL, L.spec.input};
                    if(L.spec.kind == ml_schema::LayerKind::Affine && d_aux) {
                        const double *mean = d_aux + L.aux_offset;
                        const double *inv  = mean + L.spec.input;
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, L.spec.input),
                            [&](const uint64_t i) {
                                const double mu = mean[i], iv = inv[i];
                                nxt[i] = ml_schema::math::affine_d012(cur[i], mu, iv).value;
                                if(is_potential) {
                                    for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                        nxt[(1ULL + dr) * mw + i] = iv * cur[(1ULL + dr) * mw + i];
                                    }
                                }
                            });
                    } else if(L.spec.kind == ml_schema::LayerKind::AsinhRadial) {
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            const double xv[3] = {cur[0], cur[1], cur[2]};
                            double q[4], J[4][3];
                            ml_schema::math::asinh_radial_3to4(xv, q, J);
                            for(int o = 0; o < 4; o++) {
                                nxt[o] = q[o];
                                if(is_potential) {
                                    for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                        double dq = 0.0;
                                        for(int j = 0; j < 3; j++) {dq += J[o][j] * cur[(1ULL + dr) * mw + (uint64_t)j];}
                                        nxt[(1ULL + dr) * mw + (uint64_t)o] = dq;
                                    }
                                }
                            }
                        });
                    } else if(L.spec.kind == ml_schema::LayerKind::MultiAsinhRadial && d_aux) {
                        const double *anc_base = d_aux + L.aux_offset;
                        const uint64_t n_anc   = L.spec.frequencies;
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_anc),
                            [&](const uint64_t m) {
                                const double *anc  = anc_base + 4ULL * m;
                                const double xv[3] = {cur[0], cur[1], cur[2]};
                                double q[4], J[4][3];
                                ml_schema::math::asinh_radial_shifted_3to4(xv, anc, anc[3], q, J);
                                for(int o = 0; o < 4; o++) {
                                    const uint64_t out_idx = 4ULL * m + (uint64_t)o;
                                    nxt[out_idx] = q[o];
                                    if(is_potential) {
                                        for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                            double dq = 0.0;
                                            for(int j = 0; j < 3; j++) {dq += J[o][j] * cur[(1ULL + dr) * mw + (uint64_t)j];}
                                            nxt[(1ULL + dr) * mw + out_idx] = dq;
                                        }
                                    }
                                }
                            });
                    } else if(L.spec.kind == ml_schema::LayerKind::Fourier ||
                              L.spec.kind == ml_schema::LayerKind::FourierDamped) {
                        const bool damped = (L.spec.kind == ml_schema::LayerKind::FourierDamped);
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, L.spec.output),
                            [&](const uint64_t o) {
                                const auto ff = ml_schema::math::fourier_feature(o, L.spec.input);
                                if(ff.identity) {
                                    nxt[o] = cur[ff.input];
                                    if(is_potential) {
                                        for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                            nxt[(1ULL + dr) * mw + o] = cur[(1ULL + dr) * mw + ff.input];
                                        }
                                    }
                                } else {
                                    const auto fd = damped
                                        ? ml_schema::math::fourier_damped_d012(cur[ff.input], ff.frequency, ff.cosine)
                                        : ml_schema::math::fourier_d012(cur[ff.input], ff.frequency, ff.cosine);
                                    nxt[o] = fd.value;
                                    if(is_potential) {
                                        for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                            nxt[(1ULL + dr) * mw + o] = fd.first * cur[(1ULL + dr) * mw + ff.input];
                                        }
                                    }
                                }
                            });
                    } else {
                        const double *W = d_params + L.parameter_offset;
                        const double *b = W + L.spec.output * L.spec.input;
                        const uint64_t l_in = L.spec.input;
                        const bool is_res = (L.spec.kind == ml_schema::LayerKind::Residual);
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, L.spec.output),
                            [&](const uint64_t o) {
                                double z = b[o];
                                ml_schema::math::dense_forward_partial(W + o * l_in, cur, in_tile, z);
                                const auto act = ml_schema::math::activation_d012(L.spec.activation, z);
                                nxt[o] = is_res
                                       ? ml_schema::math::dense_finalize(act, cur[o])
                                       : ml_schema::math::dense_finalize(act);
                                if(is_potential) {
                                    const double *wrow = W + o * l_in;
                                    for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                        double dz = 0.0;
                                        for(uint64_t k = 0; k < l_in; k++) {dz += wrow[k] * cur[(1ULL + dr) * mw + k];}
                                        nxt[(1ULL + dr) * mw + o] = is_res
                                                                  ? (cur[(1ULL + dr) * mw + o] + act.first * dz)
                                                                  : (act.first * dz);
                                    }
                                }
                            });
                    }
                    team.team_barrier();
                    double *tmp = cur; cur = nxt; nxt = tmp;
                }

                /* Decode physical predictions into nxt[0..D_out-1] BEFORE all physical validation checks */
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    bool fin = true;
                    if(!is_potential) {
                        const double *y_mean   = std_on ? (d_aux + std_off) : nullptr;
                        const double *y_std    = std_on ? (d_aux + std_off + D_out) : nullptr;
                        const double *y_active = std_on ? (d_aux + std_off + 2ULL * D_out) : nullptr;
                        for(uint64_t o = 0; o < D_out; o++) {
                            const double raw_p = cur[o];
                            if(!(raw_p == raw_p) || ::fabs(raw_p) > 1.0e100) {fin = false; break;}
                            nxt[o] = std_on
                                   ? ((y_active[o] > 0.5) ? (y_mean[o] + y_std[o] * raw_p) : y_mean[o])
                                   : raw_p;
                            if(!(nxt[o] == nxt[o]) || ::fabs(nxt[o]) > 1.0e100) {fin = false; break;}
                        }
                    } else {
                        const double phi_mu   = std_on ? d_aux[std_off + 0ULL] : 0.0;
                        const double g_rms    = std_on ? d_aux[std_off + 1ULL] : 1.0;
                        const bool   g_active = (!std_on) || (d_aux[std_off + 2ULL] > 0.5);
                        uint64_t out_k = 0ULL;
                        if(n_v_tgt > 0ULL && out_k < D_out) {
                            const double vp = std_on ? (g_active ? (phi_mu + g_rms * cur[0]) : phi_mu) : cur[0];
                            if(!(vp == vp) || ::fabs(vp) > 1.0e100) {fin = false;}
                            nxt[out_k++] = vp;
                        }
                        for(uint64_t dr = 0; fin && dr < n_g_tgt && out_k < D_out; dr++) {
                            const double dp = cur[(1ULL + dr) * mw];
                            const double ap = std_on ? (g_active ? (-g_rms * dp) : 0.0) : (-dp);
                            if(!(ap == ap) || ::fabs(ap) > 1.0e100) {fin = false; break;}
                            nxt[out_k++] = ap;
                        }
                    }
                    double e2 = 0.0, t2 = 0.0;
                    if(fin) {
                        for(uint64_t o = 0; o < D_out; o++) {
                            const double d = nxt[o] - tgt[o];
                            e2 += d * d;
                            t2 += tgt[o] * tgt[o];
                        }
                    }
                    if(!fin) {
                        Kokkos::atomic_exchange(&d_rcpt->nonfinite, 1u);
                        d_errors[r] = -1.0;
                    } else {
                        const double denom = (t2 > 1.0) ? ::sqrt(t2) : 1.0;
                        const double rel   = ::sqrt(e2) / denom;
                        d_errors[r] = rel;
                        const uint64_t st = d_hst[r];
                        if(st < static_cast<uint64_t>(ML_SCHEMA_MAX_STRATA)) {
                            Kokkos::atomic_add(&d_st_sq[st], rel * rel);
                            Kokkos::atomic_fetch_add(&d_st_cnt[st], 1ULL);
                            for(uint64_t o = 0; o < D_out; o++) {
                                const OutputGateSpec g = d_out_gates[o];
                                double yp_p = nxt[o] * g.scale;
                                double yt_p = tgt[o] * g.scale;
                                if(g.asinh_s > 0.0) {
                                    const double zp = (yp_p > 8.0) ? 8.0 : ((yp_p < -8.0) ? -8.0 : yp_p);
                                    yp_p = g.asinh_s * ::sinh(zp);
                                    /* Do NOT clamp native target z: compare predicted value against true
                                     * unclipped target so representational saturation fails truthfully. */
                                    if(!(yt_p == yt_p) || ::fabs(yt_p) > 700.0) {
                                        Kokkos::atomic_exchange(&d_rcpt->nonfinite, 1u);
                                        continue;
                                    }
                                    yt_p = g.asinh_s * ::sinh(yt_p);
                                    if(!(yt_p == yt_p) || ::fabs(yt_p) > 1.0e100) {
                                        Kokkos::atomic_exchange(&d_rcpt->nonfinite, 1u);
                                        continue;
                                    }
                                } else if(g.asinh_s < 0.0 && g.level_in_col >= 0) {
                                    /* Scale-free compressed log-ratio decode (flr = -g.asinh_s):
                                     * dlog = 0.01 * sinh(clamp(z, -8.1, 8.1)); d = (lvl0 + flr) * expm1(clamp(dlog, -16, 16)) */
                                    const double flr   = -g.asinh_s;
                                    const double lv0   = row[g.level_in_col] * g.level_in_half + g.level_in_mid;
                                    const double base  = ((lv0 > 0.0) ? lv0 : 0.0) + flr;
                                    const double zp    = (yp_p > 8.1) ? 8.1 : ((yp_p < -8.1) ? -8.1 : yp_p);
                                    const double zt    = (yt_p > 8.1) ? 8.1 : ((yt_p < -8.1) ? -8.1 : yt_p);
                                    const double dlp   = 0.01 * ::sinh(zp);
                                    const double dlt   = 0.01 * ::sinh(zt);
                                    const double dlpc  = (dlp > 16.0) ? 16.0 : ((dlp < -16.0) ? -16.0 : dlp);
                                    const double dltc  = (dlt > 16.0) ? 16.0 : ((dlt < -16.0) ? -16.0 : dlt);
                                    yp_p = base * ::expm1(dlpc);
                                    yt_p = base * ::expm1(dltc);
                                }
                                /* Optional per-row log-scale conversion back to physical units
                                 * (e.g. L_disp -> h_code via exp(log(L/h))) before gating RMS/bias/max. */
                                double r_sc = 1.0;
                                if(g.err_log_scale_col >= 0) {
                                    const double ls = row[g.err_log_scale_col];
                                    if(!(ls == ls) || ls > 700.0 || ls < -700.0) {
                                        Kokkos::atomic_exchange(&d_rcpt->nonfinite, 1u);
                                        continue;
                                    }
                                    r_sc = ::exp(ls);
                                    if(!(r_sc == r_sc) || !(r_sc > 0.0) || r_sc > 1.0e100) {
                                        Kokkos::atomic_exchange(&d_rcpt->nonfinite, 1u);
                                        continue;
                                    }
                                }
                                const double d       = (yp_p - yt_p) * r_sc;
                                const double yt_eval = yt_p * r_sc;
                                const double ad      = ::fabs(d);
                                const size_t idx = static_cast<size_t>(st) * static_cast<size_t>(D_out) +
                                                   static_cast<size_t>(o);
                                Kokkos::atomic_add(&d_st_cse[idx], d * d);
                                Kokkos::atomic_add(&d_st_cbias[idx], d);
                                Kokkos::atomic_max(&d_st_cmax[idx], ad);
                                Kokkos::atomic_add(&d_st_ctgt2[idx], yt_eval * yt_eval);
                                if(g.level_in_col >= 0) {
                                    const double lvl = ::fabs(row[g.level_in_col] * g.level_in_half + g.level_in_mid);
                                    Kokkos::atomic_add(&d_st_clvl[idx], lvl);
                                }
                                if(g.slope_in_col >= 0) {
                                    const double xv = row[g.slope_in_col];
                                    Kokkos::atomic_add(&d_st_cx[idx], xv);
                                    Kokkos::atomic_add(&d_st_cx2[idx], xv * xv);
                                    Kokkos::atomic_add(&d_st_cex[idx], d * xv);
                                }
                            }
                        }
                    }
                });
                team.team_barrier();
            }
        };
    if(kExecIsDevice) {
        const int vmax = std::max(1, vpol.team_size_max(val_eval_kernel, Kokkos::ParallelForTag()));
        const int want = (mw <= 64ULL) ? 64 : 128;
        vpol = TeamPol(bg_exec, static_cast<int>(n_inf_lanes), std::min(want, vmax));
        if(val_use_shmem) {vpol.set_scratch_size(0, Kokkos::PerTeam(val_scr_bytes));}
    }
    Kokkos::parallel_for("ml_val_eval", vpol, val_eval_kernel);

    /* 2. GPU error sanitization + GPU merge_rank_tile sort (d_sort_scr <-> d_errors) */
    Kokkos::parallel_for("ml_val_sanitize",
        Kokkos::RangePolicy<ExecSpace>(bg_exec, 0, static_cast<int64_t>(n_hold)),
        KOKKOS_LAMBDA(const int64_t r) {
            const uint64_t ur = static_cast<uint64_t>(r);
            const auto ev = ml_schema::math::error_copy_tile(d_errors, d_sort_scr, n_hold, {ur, ur + 1ULL});
            if(ev.faults != 0u) {Kokkos::atomic_fetch_or(&d_ev[0].faults, ev.faults);}
        });

    ml_schema::math::SortCursor sc = ml_schema::math::begin_sort(n_hold);
    while(!sc.finished) {
        const double *src = sc.first_buffer ? d_sort_scr : d_errors;
        double       *dst = sc.first_buffer ? d_errors   : d_sort_scr;
        const uint64_t w  = sc.width;
        Kokkos::parallel_for("ml_val_merge_sort",
            Kokkos::RangePolicy<ExecSpace>(bg_exec, 0, static_cast<int64_t>(n_hold)),
            KOKKOS_LAMBDA(const int64_t i) {
                const uint64_t ui = static_cast<uint64_t>(i);
                const auto flt = ml_schema::math::merge_rank_tile(src, dst, n_hold, w, {ui, ui + 1ULL});
                if(flt != 0u) {Kokkos::atomic_fetch_or(&d_ev[0].faults, flt);}
            });
        (void)ml_schema::math::advance_sort(sc, {0ULL, n_hold});
    }

    /* 3. GPU validation_summary + per-stratum certification mask -> single tiny pinned D2H receipt */
    const double *d_sorted = ml_schema::math::validation_sorted_buffer(d_sort_scr, d_errors, sc);
    Kokkos::parallel_for("ml_val_summary",
        Kokkos::RangePolicy<ExecSpace>(bg_exec, 0, 1),
        KOKKOS_LAMBDA(const int64_t) {
            d_ev[0].count = n_hold;
            ml_schema::math::ValidationStatistics vs{};
            const auto flt = ml_schema::math::validation_summary(d_sorted, sc, d_ev[0], vs);
            *d_vstats     = vs;
            d_rcpt->stats = vs;
            uint64_t cert_mask = 0ULL;
            /* Per-stratum componentwise certification (tol_med > 0 && tol_p95 <= 0): EVERY output
             * component independently enforces RMS <= tol_med, |mean_bias| <= 0.5*tol_med, and
             * max_abs <= tol_max (if > 0), preventing large-target vector-norm dilution! */
            const bool strata_comp_gate = (tol_med > 0.0 && tol_p95 <= 0.0);
            const double st_tol = strata_comp_gate ? tol_med : tol_p95;
            uint64_t max_st_cnt = 0ULL;
            for(int s = 0; s < ML_SCHEMA_MAX_STRATA; s++) {
                const uint64_t cnt = d_st_cnt[s];
                d_rcpt->stratum_hold_cnt[s] = cnt;
                if(cnt > max_st_cnt) {max_st_cnt = cnt;}
                if(cnt >= static_cast<uint64_t>(ML_SCHEMA_MIN_HOLDOUT_STRATUM)) {
                    bool st_ok = true;
                    if(strata_comp_gate) {
                        for(uint64_t o = 0; o < D_out; o++) {
                            const size_t idx = static_cast<size_t>(s) * static_cast<size_t>(D_out) +
                                               static_cast<size_t>(o);
                            const OutputGateSpec g = d_out_gates[o];
                            const double inv_n   = 1.0 / static_cast<double>(cnt);
                            const double c_rms   = ::sqrt(d_st_cse[idx] * inv_n);
                            const double c_bias  = ::fabs(d_st_cbias[idx] * inv_n);
                            const double c_max   = d_st_cmax[idx];
                            const double c_trms  = ::sqrt(d_st_ctgt2[idx] * inv_n);
                            const double mean_lv = (g.level_in_col >= 0)
                                ? ((d_st_clvl[idx] * inv_n > g.level_min) ? (d_st_clvl[idx] * inv_n) : g.level_min)
                                : 1.0;
                            double eff_rms  = (g.tol_rms > 0.0) ? g.tol_rms : tol_med;
                            if(g.tol_rms_r > 0.0) {
                                const double rlim = g.tol_rms_r * c_trms + g.tol_rms_f * mean_lv;
                                if(rlim < eff_rms) {eff_rms = rlim;}
                            }
                            double eff_bias = (g.tol_bias > 0.0) ? g.tol_bias : (0.50 * eff_rms);
                            if(g.tol_bias_r > 0.0) {
                                const double blim = g.tol_bias_r * c_trms + g.tol_bias_f * mean_lv;
                                if(blim < eff_bias) {eff_bias = blim;}
                            }
                            const double eff_max = g.tol_max;
                            if(c_rms > eff_rms || c_bias > eff_bias ||
                               (eff_max > 0.0 && c_max > eff_max)) {
                                if(d_rcpt->fail_kind == 0u) {
                                    d_rcpt->fail_stratum = static_cast<uint32_t>(s);
                                    d_rcpt->fail_comp    = static_cast<uint32_t>(o);
                                    if(c_rms > eff_rms) {
                                        d_rcpt->fail_kind = 1u; d_rcpt->fail_val = c_rms; d_rcpt->fail_lim = eff_rms;
                                    } else if(c_bias > eff_bias) {
                                        d_rcpt->fail_kind = 2u; d_rcpt->fail_val = c_bias; d_rcpt->fail_lim = eff_bias;
                                    } else {
                                        d_rcpt->fail_kind = 3u; d_rcpt->fail_val = c_max; d_rcpt->fail_lim = eff_max;
                                    }
                                }
                                st_ok = false;
                                break;
                            }
                            if(g.slope_in_col >= 0 && g.tol_slope > 0.0) {
                                const double mean_x  = d_st_cx[idx] * inv_n;
                                const double var_x   = d_st_cx2[idx] * inv_n - mean_x * mean_x;
                                const double cov_ex  = d_st_cex[idx] * inv_n - (d_st_cbias[idx] * inv_n) * mean_x;
                                const bool cnt_bad   = (cnt < 2ULL);
                                const bool var_bad   = (!cnt_bad && !(var_x > g.slope_min_var));
                                const double slp     = (!cnt_bad && !var_bad) ? ::fabs(cov_ex / var_x) : 0.0;
                                if(cnt_bad || var_bad || slp > g.tol_slope) {
                                    if(d_rcpt->fail_kind == 0u) {
                                        d_rcpt->fail_stratum = static_cast<uint32_t>(s);
                                        d_rcpt->fail_comp    = static_cast<uint32_t>(o);
                                        if(cnt_bad) {
                                            d_rcpt->fail_kind = 4u;
                                            d_rcpt->fail_val  = static_cast<double>(cnt);
                                            d_rcpt->fail_lim  = 2.0;
                                        } else if(var_bad) {
                                            d_rcpt->fail_kind = 5u;
                                            d_rcpt->fail_val  = var_x;
                                            d_rcpt->fail_lim  = g.slope_min_var;
                                        } else {
                                            d_rcpt->fail_kind = 6u;
                                            d_rcpt->fail_val  = slp;
                                            d_rcpt->fail_lim  = g.tol_slope;
                                        }
                                    }
                                    st_ok = false;
                                    break;
                                }
                            }
                        }
                    } else {
                        const double rms = ::sqrt(d_st_sq[s] / static_cast<double>(cnt));
                        if(st_tol > 0.0 && rms > st_tol) {
                            if(d_rcpt->fail_kind == 0u) {
                                d_rcpt->fail_stratum = static_cast<uint32_t>(s);
                                d_rcpt->fail_kind    = 7u;
                                d_rcpt->fail_val     = rms;
                                d_rcpt->fail_lim     = st_tol;
                            }
                            st_ok = false;
                        }
                    }
                    if(st_ok) {cert_mask |= (1ULL << s);}
                }
            }
            d_rcpt->cert_mask = cert_mask;
            const bool pass = strata_comp_gate
                ? (flt == 0u && d_rcpt->nonfinite == 0u && cert_mask != 0ULL)
                : (flt == 0u && d_rcpt->nonfinite == 0u &&
                   (tol_med <= 0.0 || vs.median  <= tol_med) &&
                   (tol_p95 <= 0.0 || vs.p95     <= tol_p95) &&
                   (tol_max <= 0.0 || vs.maximum <= tol_max));
            d_rcpt->ok = pass ? 1u : 0u;
            if(!pass) {
                if(d_rcpt->nonfinite != 0u || flt != 0u) {
                    d_rcpt->fail_kind = 9u;
                    d_rcpt->fail_val  = static_cast<double>(d_rcpt->nonfinite ? d_rcpt->nonfinite : flt);
                    d_rcpt->fail_lim  = 0.0;
                } else if(strata_comp_gate && cert_mask == 0ULL && d_rcpt->fail_kind == 0u) {
                    d_rcpt->fail_kind = 8u;
                    d_rcpt->fail_val  = static_cast<double>(max_st_cnt);
                    d_rcpt->fail_lim  = static_cast<double>(ML_SCHEMA_MIN_HOLDOUT_STRATUM);
                } else if(!strata_comp_gate) {
                    /* Global-statistics mode: override any per-stratum k=7 note with the actual
                     * global rejection criterion, mirroring pass's !(vs <= tol) for NaN safety. */
                    if(tol_med > 0.0 && !(vs.median <= tol_med)) {
                        d_rcpt->fail_stratum = 0u; d_rcpt->fail_comp = 0u;
                        d_rcpt->fail_kind = 10u; d_rcpt->fail_val = vs.median; d_rcpt->fail_lim = tol_med;
                    } else if(tol_p95 > 0.0 && !(vs.p95 <= tol_p95)) {
                        d_rcpt->fail_stratum = 0u; d_rcpt->fail_comp = 0u;
                        d_rcpt->fail_kind = 11u; d_rcpt->fail_val = vs.p95; d_rcpt->fail_lim = tol_p95;
                    } else if(tol_max > 0.0 && !(vs.maximum <= tol_max)) {
                        d_rcpt->fail_stratum = 0u; d_rcpt->fail_comp = 0u;
                        d_rcpt->fail_kind = 12u; d_rcpt->fail_val = vs.maximum; d_rcpt->fail_lim = tol_max;
                    }
                }
            }
        });

    Kokkos::deep_copy(bg_exec, bk.pin_val_rcpt, bk.dev_val_rcpt);
    if(sl.dag_ev.record(bg_exec) != 0) {
        sl.quarantined = true;
        return false;
    }
    sl.val_ev_pending = true;
    return true;
}

/* Async D2H staging of owner work inference payload on bg_exec (ZERO per-slice ex.fence()!) */
static bool publish_stage_d2h_device(SchemaSlotState &sl, const SchemaOpState &op, const ExecSpace &bg_exec)
{
    if(!sl.active_backing || !sl.pub_ev_created) {return false;}
    SchemaArenaBacking &bk = *sl.active_backing;
    const auto &ws = bk.layout.slots[0].work;
    unsigned char *abase = static_cast<unsigned char *>(bk.arena_ptr());
    double *pin_dst = bk.pin_pub_wire.data();
    size_t off = 0;

    auto d2h_slice = [&](const ml_schema::Slice<double> &slice) {
        if(slice.count == 0) {return;}
        const size_t n = static_cast<size_t>(slice.count);
        const double *src = slice_ptr(abase, slice);
        if(bk.host_pinned) {
            std::memcpy(pin_dst + off, src, n * sizeof(double));
        } else {
            Kokkos::deep_copy(bg_exec,
                Kokkos::View<double*, PinnedSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(pin_dst + off, n),
                Kokkos::View<const double*, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(src, n));
        }
        off += n;
    };
    d2h_slice(ws.parameters);
    d2h_slice(ws.auxiliary);
    d2h_slice(ws.lower);
    d2h_slice(ws.upper);
    d2h_slice(ws.frame);

    if(sl.pub_ev.record(bg_exec) != 0) {
        sl.quarantined = true;
        return false;
    }
    sl.pub_ev_pending = true;
    return true;
}

static bool publish_stage_finalize_host(SchemaSlotState &sl, const SchemaOpState &op)
{
    if(!sl.active_backing) {return false;}
    const SchemaArenaBacking &bk = *sl.active_backing;
    const ml_schema::ShapeView sv = op.agreed_shape.view();
    const double *pin_src = bk.pin_pub_wire.data();
    size_t off = 0;

    sl.work_params.assign(pin_src + off, pin_src + off + static_cast<size_t>(sv.parameters)); off += static_cast<size_t>(sv.parameters);
    sl.work_aux.assign(pin_src + off,    pin_src + off + static_cast<size_t>(sv.auxiliary));  off += static_cast<size_t>(sv.auxiliary);
    sl.work_lower.assign(pin_src + off,  pin_src + off + static_cast<size_t>(sv.spec.input)); off += static_cast<size_t>(sv.spec.input);
    sl.work_upper.assign(pin_src + off,  pin_src + off + static_cast<size_t>(sv.spec.input)); off += static_cast<size_t>(sv.spec.input);
    sl.work_frame.assign(pin_src + off,  pin_src + off + static_cast<size_t>(op.spec.frame_values));

    ml_schema::Model mdl{};
    mdl.name       = op.spec.name;
    mdl.shape      = op.agreed_shape;
    mdl.identity.operator_id         = static_cast<uint64_t>(sl.op_id);
    mdl.identity.slot                = static_cast<uint64_t>(sl.slot_id);
    mdl.identity.logical_shape_epoch = op.logical_shape_epoch;
    mdl.identity.model_generation    = sl.published_gen + 1ULL;
    mdl.identity.hash_version        = 3;
    mdl.last_request                 = sl.active_request_tok;
    mdl.adam_step                    = sl.work_adam_step;
    mdl.metadata.tick                = static_cast<int64_t>(sl.last_ti_current);
    mdl.metadata.topology            = sl.active_topology_ep;
    mdl.metadata.ood_max_norm        = 0.0;
    mdl.metadata.frame               = sl.work_frame;
    mdl.metadata.lower               = sl.work_lower;
    mdl.metadata.upper               = sl.work_upper;
    mdl.auxiliary                    = sl.work_aux;
    mdl.parameters                   = sl.work_params;

    ml_schema::Count chash = 0;
    if(ml_schema::content_hash(mdl, chash) != ml_schema::Status::Ready) {return false;}

    sl.has_staged_cand    = true;
    sl.staged_req_tok     = sl.active_request_tok;
    sl.staged_parent_gen  = sl.published_gen;
    sl.staged_topo_epoch   = sl.active_topology_ep;
    sl.staged_content_hash = chash;
    sl.staged_ctx_hash     = sl.active_attempt_ctx_hash;
    sl.staged_policy_hash  = sl.active_attempt_policy_hash;
    sl.staged_params      = sl.work_params;
    sl.staged_aux         = sl.work_aux;
    sl.staged_lower       = sl.work_lower;
    sl.staged_upper       = sl.work_upper;
    sl.staged_frame       = sl.work_frame;
    sl.staged_header.identity              = mdl.identity;
    sl.staged_header.identity.content_hash = chash;
    sl.staged_header.tick                  = mdl.metadata.tick;
    sl.staged_header.topology              = sl.active_topology_ep;
    sl.staged_header.adam_step             = sl.work_adam_step;
    sl.staged_header.ood_max_norm          = 0.0;
    return true;
}

/* Enqueue strictly non-blocking async H2D upload into active_backing->published[dst_idx] on dedicated bg_exec
 * + pub_h2d_ev record. Separates LOCAL submitted-resource lifetime (pub_h2d_local_busy/pub_h2d_dst_idx) from
 * GLOBAL semantic commit: ANY rank that queues H2D retains ownership of pin_pub_recv/pin_pub_hdr/dst_idx until
 * genuine event completion (or quarantine recovery), even if collective verify fails or a peer errors! */
static bool upload_published_ring_slot_async(SchemaSlotState &sl, const SchemaOpState &op,
                                             int dst_idx, const ExecSpace &pub_ex)
{
    (void)op;
    if(!sl.active_backing || !sl.pub_h2d_ev_created || sl.pub_h2d_local_busy || sl.quarantined ||
       dst_idx < 0 || dst_idx >= ML_SCHEMA_PUBLISHED_RING) {return false;}
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
    if(sl.gslot >= 0 && sl.gslot < ML_SCHEMA_MAX_SLOTS_TOTAL &&
       g_test_inject_pub_upload_fail[sl.gslot] == g_my_rank) {
        g_test_inject_pub_upload_fail[sl.gslot] = -1;
        return false;
    }
#endif
    SchemaArenaBacking &bk = *sl.active_backing;
    const auto &lay = bk.layout;
    if(lay.slots.empty()) {return false;}
    const auto &ps = lay.slots[0].published[dst_idx];
    const auto &pr = sl.published[dst_idx];
    unsigned char *base = static_cast<unsigned char *>(bk.arena_ptr());
    if(!base) {return false;}

    /* Latch LOCAL resource ownership BEFORE writing pinned staging or enqueuing H2D */
    g_transport_active      = true;
    sl.pub_h2d_local_busy   = true;
    sl.pub_h2d_local_ev_err = false;
    sl.pub_h2d_ev_valid     = false;
    sl.pub_h2d_dst_idx      = dst_idx;

    double *pin_src = bk.pin_pub_recv.data();
    size_t off = 0;
    auto pack_pinned = [&](const ml_schema::Slice<double> &slice, const std::vector<double> &src) -> size_t {
        if(slice.count == 0 || src.empty()) {return 0;}
        const size_t n = std::min<size_t>(static_cast<size_t>(slice.count), src.size());
        std::memcpy(pin_src + off, src.data(), n * sizeof(double));
        const size_t my_off = off;
        off += n;
        return my_off;
    };
    const size_t off_par = pack_pinned(ps.parameters, pr.host_params);
    const size_t off_aux = pack_pinned(ps.auxiliary,  pr.host_aux);
    const size_t off_lo  = pack_pinned(ps.lower,      pr.host_lower);
    const size_t off_hi  = pack_pinned(ps.upper,      pr.host_upper);
    const size_t off_fr  = pack_pinned(ps.frame,      pr.host_frame);
    bk.pin_pub_hdr(0)    = pr.header;

    if(sl.host_pinned_backing) {
        auto cp = [&](const ml_schema::Slice<double> &slice, size_t po, size_t src_sz) {
            if(slice.count == 0 || src_sz == 0) {return;}
            const size_t n = std::min<size_t>(static_cast<size_t>(slice.count), src_sz);
            std::memcpy(slice_ptr(base, slice), pin_src + po, n * sizeof(double));
        };
        cp(ps.parameters, off_par, pr.host_params.size());
        cp(ps.auxiliary,  off_aux, pr.host_aux.size());
        cp(ps.lower,      off_lo,  pr.host_lower.size());
        cp(ps.upper,      off_hi,  pr.host_upper.size());
        cp(ps.frame,      off_fr,  pr.host_frame.size());
        if(ps.header.count > 0) {*slice_ptr(base, ps.header) = pr.header;}
        if(sl.pub_h2d_ev.record(pub_ex) != 0) {
            sl.pub_h2d_local_ev_err = true;
            sl.quarantined          = true;
            return false;
        }
        sl.pub_h2d_ev_valid = true;
        return true;
    }

    auto h2d_async = [&](const ml_schema::Slice<double> &slice, size_t po, size_t src_sz) {
        if(slice.count == 0 || src_sz == 0) {return;}
        const size_t n = std::min<size_t>(static_cast<size_t>(slice.count), src_sz);
        Kokkos::deep_copy(pub_ex,
            Kokkos::View<double*, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(slice_ptr(base, slice), n),
            Kokkos::View<const double*, PinnedSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(pin_src + po, n));
    };
    try {
        h2d_async(ps.parameters, off_par, pr.host_params.size());
        h2d_async(ps.auxiliary,  off_aux, pr.host_aux.size());
        h2d_async(ps.lower,      off_lo,  pr.host_lower.size());
        h2d_async(ps.upper,      off_hi,  pr.host_upper.size());
        h2d_async(ps.frame,      off_fr,  pr.host_frame.size());
        if(ps.header.count > 0) {
            Kokkos::deep_copy(pub_ex,
                Kokkos::View<ml_schema::ModelHeader*, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(slice_ptr(base, ps.header), 1),
                bk.pin_pub_hdr);
        }
    } catch(...) {
        /* Partial copies may already be enqueued: retain pub_h2d_local_busy=true, keep pub_h2d_ev_valid=false, quarantine! */
        sl.pub_h2d_local_ev_err = true;
        sl.quarantined          = true;
        return false;
    }
    if(sl.pub_h2d_ev.record(pub_ex) != 0) {
        /* Copies were already enqueued on pub_ex: retain pub_h2d_local_busy=true & quarantine! */
        sl.pub_h2d_local_ev_err = true;
        sl.quarantined          = true;
        return false;
    }
    sl.pub_h2d_ev_valid = true;
    return true;
}

/* Re-post sender non-blocking credit receives for all schema slots whose owner != g_my_rank */
static void post_sender_credit_recvs(void)
{
    if(g_credit_comm == MPI_COMM_NULL || g_n_ranks <= 1) {return;}
    for(size_t i = 0; i < g_sender_credit_recvs.size(); i++) {
        if(g_sender_credit_recvs[i] == MPI_REQUEST_NULL) {
            const int owner = g_sender_credit_owners[i];
            /* Dedicated g_credit_comm isolates credit traffic from data/EOF replies on g_sample_comm! */
            MPI_Irecv(g_sender_credit_msgs[i].get(), sizeof(CreditMsg), MPI_BYTE,
                      owner, MPI_ANY_TAG, g_credit_comm, &g_sender_credit_recvs[i]);
        }
    }
}

static void drain_pending_eof_replies(SchemaSlotState &sl)
{
    if(g_sample_comm == MPI_COMM_NULL) {return;}
    for(int e = 0; e < 4; e++) {
        if(sl.eof_slots[e].in_flight && sl.eof_slots[e].req != MPI_REQUEST_NULL) {
            int fl = 0;
            MPI_Test(&sl.eof_slots[e].req, &fl, MPI_STATUS_IGNORE);
            if(fl) {sl.eof_slots[e].req = MPI_REQUEST_NULL; sl.eof_slots[e].in_flight = false;}
        }
    }
    while(!sl.pending_eof_replies.empty()) {
        int eof_idx = -1;
        for(int e = 0; e < 4; e++) {
            if(!sl.eof_slots[e].in_flight) {eof_idx = e; break;}
        }
        if(eof_idx < 0) {break;}
        const PendingEofReply rep = sl.pending_eof_replies.front();
        SenderEofSlot &es = sl.eof_slots[eof_idx];
        if(!es.hdr) {
            es.hdr = static_cast<DataWireHeader *>(std::malloc(sizeof(DataWireHeader)));
        }
        if(!es.hdr) {break;}
        sl.pending_eof_replies.erase(sl.pending_eof_replies.begin());
        *es.hdr = DataWireHeader{kWireMagicEof, rep.epoch_tag, rep.batch_seq, 0ULL};
        MPI_Isend(es.hdr, static_cast<int>(sizeof(DataWireHeader)), MPI_BYTE,
                  rep.owner_rank, rep.data_tag, g_sample_comm, &es.req);
        es.in_flight = true;
        es.data_tag  = rep.data_tag;
    }
}

/* Answer an incoming credit from owner with data (n_rows>0) OR dedicated 32-byte 0-row EOF */
static void sender_answer_credit(const CreditMsg &cm, int owner_rank)
{
    const int gslot = static_cast<int>(cm.slot_and_flags & 0xFFFFu);
    if(gslot < 0 || gslot >= static_cast<int>(g_slots.size())) {return;}
    SchemaSlotState &sl = g_slots[static_cast<size_t>(gslot)];
    const int data_tag = pack_transport_tag(1, gslot, cm.batch_seq, cm.epoch_tag,
                                            g_tag_b_mod, g_tag_e_mod);

    /* Owner is authoritative for transport epoch_tag: fast-forward sender on strictly newer
     * owner epoch (e.g. after owner quarantine recovery), while rejecting strictly older stale credits! */
    const uint64_t stride = sl.stage[0].stride;
    const uint64_t n_avail = sl.pending_send_meta.size();
    if(cm.epoch_tag > sl.cur_epoch_tag) {
        sl.cur_epoch_tag = cm.epoch_tag;
    }
    const bool epoch_ok = (cm.epoch_tag == sl.cur_epoch_tag);
    int free_send = -1;
    if(epoch_ok && n_avail > 0 && cm.max_rows > 0 && stride > 0) {
        for(int s = 0; s < 2; s++) {
            if(!sl.send_slot[s].in_flight) {free_send = s; break;}
        }
    }
    if(free_send >= 0) {
        SenderOutSlot &ss = sl.send_slot[free_send];
        const uint64_t n_send = std::min(n_avail, cm.max_rows);
        const size_t val_bytes  = static_cast<size_t>(n_send * stride) * sizeof(double);
        const size_t meta_bytes = static_cast<size_t>(n_send) * sizeof(SampleRowMeta);
        const size_t tot_bytes  = sizeof(DataWireHeader) + val_bytes + meta_bytes;
        if(!ss.buf || ss.cap_bytes < tot_bytes) {
            std::free(ss.buf);
            ss.buf = std::malloc(tot_bytes);
            ss.cap_bytes = ss.buf ? tot_bytes : 0;
        }
        if(ss.buf) {
            /* Rows already carry their submission-time per-row sampling weights (n_active_local / n_rows);
             * send unchanged across credits! */
            const uint64_t ctx32 = (sl.active_context_hash ^ (sl.active_context_hash >> 32)) & 0xFFFFFFFFULL;
            DataWireHeader hdr{kWireMagicData, cm.epoch_tag, cm.batch_seq,
                               (n_send & 0xFFFFFFFFULL) | (ctx32 << 32)};
            unsigned char *p = static_cast<unsigned char *>(ss.buf);
            std::memcpy(p, &hdr, sizeof(hdr));
            std::memcpy(p + sizeof(hdr), sl.pending_send_vals.data(), val_bytes);
            std::memcpy(p + sizeof(hdr) + val_bytes, sl.pending_send_meta.data(), meta_bytes);
            sl.pending_send_vals.erase(sl.pending_send_vals.begin(),
                                       sl.pending_send_vals.begin() + static_cast<ptrdiff_t>(n_send * stride));
            sl.pending_send_meta.erase(sl.pending_send_meta.begin(),
                                       sl.pending_send_meta.begin() + static_cast<ptrdiff_t>(n_send));

            MPI_Isend(ss.buf, static_cast<int>(tot_bytes), MPI_BYTE,
                      owner_rank, data_tag, g_sample_comm, &ss.req);
            ss.in_flight = true;
            ss.data_tag  = data_tag;
            ss.epoch_tag = cm.epoch_tag;
            ss.batch_seq = cm.batch_seq;
            return;
        }
    }

    /* Universal Reply Rule: MUST answer EVERY credit (regardless of epoch!) with 0-row EOF
     * strictly non-blockingly (zero foreground MPI_Wait; defer to pending_eof_replies if all 4 busy). */
    g_stats.send_drops++;
    sl.pending_eof_replies.push_back(PendingEofReply{owner_rank, data_tag, cm.epoch_tag, cm.batch_seq});
    drain_pending_eof_replies(sl);
}

/* Owner issues bounded credits to remote cohort senders for free recv_pool[p] */
static void owner_try_issue_credits(SchemaSlotState &sl, const SchemaOpState &op)
{
    if(!g_transport_active || g_sample_comm == MPI_COMM_NULL || g_credit_comm == MPI_COMM_NULL ||
       g_n_ranks <= 1 || sl.owner_rank != g_my_rank) {return;}
    const bool waiting_pre_seal = (sl.dag_active && sl.dag_stage == ML_DAG_FREEZE &&
                                   sl.freeze_sub == FreezeSubstate::Begin);
    if(sl.quarantined || sl.sealing || (sl.dag_active && !waiting_pre_seal)) {return;}
    if(!sl.collecting_train && sl.stage[sl.fill_idx].reserved >= op.agreed_n_global_target) {return;}
    if(!waiting_pre_seal && sl.credit_skip_rem > 0u) {
        sl.credit_skip_rem--;
        return;
    }
    int free_p = -1;
    for(int p = 0; p < 2; p++) {
        if(!sl.recv_pool[p].in_use && !sl.recv_pool[p].h2d_busy) {free_p = p; break;}
    }
    if(free_p < 0) {return;}

    const uint64_t k_max = std::max<uint64_t>(1ULL, op.agreed_n_global_target / 64ULL);
    const uint64_t n_remote = static_cast<uint64_t>(g_n_ranks - 1);
    const uint64_t k_send   = std::min(n_remote, k_max);
    const uint64_t max_rows_per_peer = std::max<uint64_t>(
        1ULL, op.agreed_n_global_target / static_cast<uint64_t>(std::max(1, g_n_ranks)));
    const uint64_t batch_seq = sl.next_batch_seq;
    const uint64_t epoch_tag = sl.cur_epoch_tag;

    const int credit_tag = pack_transport_tag(0, sl.gslot, batch_seq, epoch_tag, g_tag_b_mod, g_tag_e_mod);
    const int data_tag   = pack_transport_tag(1, sl.gslot, batch_seq, epoch_tag, g_tag_b_mod, g_tag_e_mod);
    if(tag_is_live(credit_tag) || tag_is_live(data_tag)) {
        g_stats.retire_table_defers++;
        return;
    }

    const uint64_t stride = sl.stage[0].stride;
    const size_t per_peer_bytes = sizeof(DataWireHeader) +
        static_cast<size_t>(max_rows_per_peer * stride) * sizeof(double) +
        static_cast<size_t>(max_rows_per_peer) * sizeof(SampleRowMeta);
    const size_t tot_bytes = per_peer_bytes * static_cast<size_t>(k_send);

    OwnerRecvPool &rp = sl.recv_pool[free_p];
    if(!rp.buf || rp.cap_bytes < tot_bytes) {
        std::free(rp.buf);
        rp.buf = std::malloc(tot_bytes);
        rp.cap_bytes = rp.buf ? tot_bytes : 0;
    }
    if(!rp.buf) {return;}

    sl.next_batch_seq++;
    tag_mark_live(credit_tag, true);
    tag_mark_live(data_tag, true);

    rp.in_use    = true;
    rp.h2d_busy  = false;
    rp.n_posted  = static_cast<int>(k_send);
    rp.epoch_tag = epoch_tag;
    rp.batch_seq = batch_seq;
    rp.credit_reqs.assign(static_cast<size_t>(k_send), MPI_REQUEST_NULL);
    rp.recv_reqs.assign(static_cast<size_t>(k_send), MPI_REQUEST_NULL);
    rp.peer_ranks.assign(static_cast<size_t>(k_send), -1);
    rp.credit_tags.assign(static_cast<size_t>(k_send), credit_tag);
    rp.data_tags.assign(static_cast<size_t>(k_send), data_tag);
    rp.credit_msgs.resize(static_cast<size_t>(k_send));
    rp.credited.assign(static_cast<size_t>(k_send), 0u);
    rp.reply_done.assign(static_cast<size_t>(k_send), 0u);
    rp.credit_done.assign(static_cast<size_t>(k_send), 0u);

    uint64_t picked = 0;
    for(uint64_t step = 0; step < static_cast<uint64_t>(g_n_ranks) && picked < k_send; step++) {
        const int r = static_cast<int>((sl.owner_cohort_cursor + step) % static_cast<uint64_t>(g_n_ranks));
        if(r == g_my_rank) {continue;} /* Owner-local bypasses MPI completely! */
        rp.peer_ranks[static_cast<size_t>(picked)] = r;
        unsigned char *slot_buf = static_cast<unsigned char *>(rp.buf) + picked * per_peer_bytes;
        /* Pre-post fixed-size Irecv FIRST, then post credit Isend (credited == 1 immediately!) */
        MPI_Irecv(slot_buf, static_cast<int>(per_peer_bytes), MPI_BYTE,
                  r, data_tag, g_sample_comm, &rp.recv_reqs[static_cast<size_t>(picked)]);
        rp.credit_msgs[static_cast<size_t>(picked)] = CreditMsg{
            epoch_tag, batch_seq, max_rows_per_peer,
            static_cast<uint64_t>(sl.gslot & 0xFFFF) | (static_cast<uint64_t>(free_p & 0xFFFF) << 16)
        };
        MPI_Isend(&rp.credit_msgs[static_cast<size_t>(picked)], sizeof(CreditMsg), MPI_BYTE,
                  r, credit_tag, g_credit_comm, &rp.credit_reqs[static_cast<size_t>(picked)]);
        rp.credited[static_cast<size_t>(picked)] = 1u;
        g_issued_credits_to_rank[static_cast<size_t>(r)]++;
        picked++;
    }
    sl.owner_cohort_cursor = (sl.owner_cohort_cursor + k_send) % static_cast<uint64_t>(g_n_ranks);
}

/* Drain completed owner recv_pool[p] into collecting_train_staging OR freeze_dev_stage[fill_idx] */
static void owner_ingest_completed_recv_pool(SchemaSlotState &sl, const SchemaOpState &op, int p)
{
    OwnerRecvPool &rp = sl.recv_pool[p];
    const uint64_t stride = sl.stage[0].stride;
    const uint64_t max_rows_per_peer = std::max<uint64_t>(
        1ULL, op.agreed_n_global_target / static_cast<uint64_t>(std::max(1, g_n_ranks)));
    const size_t per_peer_bytes = sizeof(DataWireHeader) +
        static_cast<size_t>(max_rows_per_peer * stride) * sizeof(double) +
        static_cast<size_t>(max_rows_per_peer) * sizeof(SampleRowMeta);

    std::vector<double>        batch_vals;
    std::vector<SampleRowMeta> batch_meta;
    for(int k = 0; k < rp.n_posted; k++) {
        const unsigned char *slot_buf = static_cast<const unsigned char *>(rp.buf) + (size_t)k * per_peer_bytes;
        DataWireHeader hdr{};
        std::memcpy(&hdr, slot_buf, sizeof(hdr));
        if(hdr.magic_kind != kWireMagicData || hdr.epoch_tag != sl.cur_epoch_tag) {continue;}
        const uint32_t hdr_ctx32 = static_cast<uint32_t>(hdr.n_rows_and_flags >> 32);
        const uint32_t cur_ctx32 = static_cast<uint32_t>((sl.active_context_hash ^ (sl.active_context_hash >> 32)) & 0xFFFFFFFFULL);
        const uint64_t nr = hdr.n_rows_and_flags & 0xFFFFFFFFULL;
        if(hdr_ctx32 != cur_ctx32) {
            if(nr > 0 && nr <= max_rows_per_peer) {
                g_stats.context_mismatch_drops += static_cast<long long>(nr);
            }
            continue;
        }
        if(nr == 0 || nr > max_rows_per_peer) {continue;}
        const auto *v_src = reinterpret_cast<const double *>(slot_buf + sizeof(hdr));
        const auto *m_src = reinterpret_cast<const SampleRowMeta *>(
            slot_buf + sizeof(hdr) + static_cast<size_t>(nr * stride) * sizeof(double));
        batch_vals.insert(batch_vals.end(), v_src, v_src + nr * stride);
        batch_meta.insert(batch_meta.end(), m_src, m_src + nr);
    }

    if(batch_meta.empty()) {
        rp.in_use   = false;
        rp.h2d_busy = false;
        sl.credit_backoff_calls = std::min<uint32_t>(32u, sl.credit_backoff_calls * 2u);
        sl.credit_skip_rem      = sl.credit_backoff_calls;
        return;
    }
    sl.credit_backoff_calls = 1u;
    sl.credit_skip_rem      = 0u;

    if(sl.collecting_train) {
        /* Copy bounded batch into dedicated collecting_train_staging and release recv_pool[p] immediately */
        const uint64_t added = append_to_collecting_train(sl, op, batch_vals.data(),
                                                          batch_meta.data(), batch_meta.size());
        g_stats.remote_rows_ingested += static_cast<long long>(added);
        rp.in_use   = false;
        rp.h2d_busy = false;
        maybe_mint_collecting_train(sl, op);
        return;
    }

    const ExecSpace &ex = schema_bg_exec();
    if(enqueue_into_filling_stage(sl, batch_vals.data(), false,
                                  batch_meta.data(), batch_meta.size(),
                                  /*source_kind=*/1, p, ex)) {
        /* Rows were copied into pinned staging inside enqueue_into_filling_stage:
         * release recv_pool[p] immediately so stale FIFO completions never race with reuse! */
        g_stats.remote_rows_ingested += static_cast<long long>(batch_meta.size());
        rp.in_use   = false;
        rp.h2d_busy = false;
    }
    /* If stage was full or sealing, keep rp.in_use=true, h2d_busy=false to retry after swap! */
}

} /* anonymous namespace */

static bool restore_staged_v3_to_backings(MPI_Comm comm);

/* ============================================================================
 * Pure Deterministic Helpers
 * ============================================================================ */

bool compute_tag_packing(int tag_ub, int max_slots, int min_e_mod, int min_b_mod,
                         int &out_b_mod, int &out_e_mod)
{
    if(tag_ub < 32767 || max_slots < 1 || min_e_mod < 4 || min_b_mod < 1) {return false;}
    const int64_t denom = 2LL * static_cast<int64_t>(max_slots);
    const int64_t avail = (static_cast<int64_t>(tag_ub) + 1LL) / denom;
    if(avail < static_cast<int64_t>(min_e_mod) * static_cast<int64_t>(min_b_mod)) {return false;}
    out_e_mod = min_e_mod;
    out_b_mod = static_cast<int>(std::min<int64_t>(64LL, avail / static_cast<int64_t>(out_e_mod)));
    return (out_b_mod >= min_b_mod) &&
           (denom * static_cast<int64_t>(out_b_mod) * static_cast<int64_t>(out_e_mod) - 1LL <= static_cast<int64_t>(tag_ub));
}

int pack_transport_tag(int kind_bit, int gslot, uint64_t batch_seq, uint64_t epoch_tag,
                       int b_mod, int e_mod)
{
    const int kb = (kind_bit != 0) ? 1 : 0;
    const int gs = std::max(0, std::min(ML_SCHEMA_MAX_SLOTS_TOTAL - 1, gslot));
    const int bm = static_cast<int>(batch_seq % static_cast<uint64_t>(b_mod));
    const int em = static_cast<int>(epoch_tag % static_cast<uint64_t>(e_mod));
    return (((kb * ML_SCHEMA_MAX_SLOTS_TOTAL + gs) * b_mod) + bm) * e_mod + em;
}

bool valid_temporal_split_successor(uint64_t prev_split_tick, uint64_t next_split_tick)
{
    return next_split_tick >= prev_split_tick;
}

int classify_temporal_block_row(uint64_t ti_begin, uint64_t dti,
                                uint64_t split_tick, uint64_t gap_steps)
{
    /* Require dti > 0 AND representable completed interval (ti_begin + dti <= UINT64_MAX)
     * for BOTH Train and Holdout classes. */
    if(dti == 0ULL || ti_begin > UINT64_MAX - dti) {return 0;}
    if((ti_begin + dti) <= split_tick) {return 1;} /* Train */
    if(gap_steps <= (UINT64_MAX - split_tick) / dti &&
       ti_begin >= split_tick + gap_steps * dti) {return 2;} /* Holdout */
    return 0; /* Ineligible gap row */
}

bool should_advance_split_tick(bool all_train_strata_certified,
                               int highest_occupied_timebin,
                               uint64_t window_dti_max,
                               uint64_t split_tick,
                               uint64_t gap_steps,
                               uint64_t cur_ti_current)
{
    if(all_train_strata_certified) {return true;}
    if(highest_occupied_timebin < 1 || window_dti_max == 0ULL) {return false;}
    if(gap_steps > UINT64_MAX - 2ULL) {return false;}
    const uint64_t mult = gap_steps + 2ULL;
    if(mult > (UINT64_MAX - split_tick) / window_dti_max) {return false;}
    return cur_ti_current >= split_tick + mult * window_dti_max;
}

SplitTickReconcileOut reconcile_split_tick_on_restart(
    const SidecarSlotState &saved,
    double cur_time_begin,
    double cur_timebase_interval,
    uint64_t cur_ti_current,
    int comoving_integration_on,
    uint64_t cur_sim_incarnation)
{
    SplitTickReconcileOut out{};
    out.rcase            = RestartCase::ColdStart;
    out.prev_split_tick  = 0;
    out.collecting_train = false;
    out.cold_start_epoch = true;

    if(saved.sim_incarnation == 0ULL || saved.sim_incarnation != cur_sim_incarnation) {return out;}
    if(!std::isfinite(saved.timebase_interval) || !(saved.timebase_interval > 0.0) ||
       !std::isfinite(cur_timebase_interval)   || !(cur_timebase_interval > 0.0)   ||
       !std::isfinite(saved.time_begin)        || !std::isfinite(cur_time_begin)) {return out;}

    const bool is_temporal = (saved.holdout_mode == static_cast<uint32_t>(HoldoutMode::TemporalBlock));
    if(is_temporal && saved.collecting_train != 0u && saved.has_split_tick == 0u) {
        /* Checkpoint was taken while collecting_train==true (cursor absent): stay in COLLECTING_TRAIN
         * with staged_rows_at_owner=0 if timebase unchanged or pow2; otherwise cold-start cleanly. */
        if(cur_time_begin == saved.time_begin && cur_timebase_interval == saved.timebase_interval) {
            out.rcase            = RestartCase::UnchangedTime;
            out.prev_split_tick  = 0;
            out.collecting_train = true;
            out.cold_start_epoch = false;
            return out;
        }
        return out;
    }

    if(!is_temporal) {
        out.rcase            = RestartCase::UnchangedTime;
        out.prev_split_tick  = 0;
        out.collecting_train = false;
        out.cold_start_epoch = false;
        return out;
    }

    /* TemporalBlock with finite saved split_tick: verify sanity split_time first */
    const double fwd_saved = forward_sim_time(saved.time_begin, saved.timebase_interval,
                                              saved.split_tick, comoving_integration_on);
    const double tol_saved = 1.0e-12 * std::max(1.0, std::max(std::fabs(fwd_saved), std::fabs(saved.split_time)));
    if(!std::isfinite(saved.split_time) || !std::isfinite(fwd_saved) ||
       std::fabs(fwd_saved - saved.split_time) > tol_saved) {
        return out; /* Case 3 cold-start on split_time mismatch > 1e-12 */
    }

    /* Case 1: Unchanged timebase */
    if(cur_time_begin == saved.time_begin && cur_timebase_interval == saved.timebase_interval) {
        if(saved.split_tick <= cur_ti_current) {
            out.rcase            = RestartCase::UnchangedTime;
            out.prev_split_tick  = saved.split_tick;
            out.collecting_train = true; /* Mandatory COLLECTING_TRAIN resume on RestartFlag=1! */
            out.cold_start_epoch = false;
            return out;
        }
        return out; /* Case 3 cold-start if split_tick > All.Ti_Current */
    }

    /* Case 2: Power-of-two readjust_timebase (new_tbi == (1<<k) * saved_tbi, 1 <= k < 63) */
    if(cur_time_begin == saved.time_begin) {
        for(int k = 1; k < 63; k++) {
            const double scaled = std::ldexp(saved.timebase_interval, k);
            if(scaled == cur_timebase_interval) {
                const uint64_t add_mask = (1ULL << k) - 1ULL;
                if(saved.split_tick > UINT64_MAX - add_mask) {
                    return out; /* Case 3 cold-start on UINT64_MAX overflow */
                }
                const uint64_t ceil_shift = (saved.split_tick + add_mask) >> k;
                out.rcase            = RestartCase::Pow2Shift;
                out.prev_split_tick  = std::min(ceil_shift, cur_ti_current);
                out.collecting_train = true; /* Mandatory COLLECTING_TRAIN resume! */
                out.cold_start_epoch = false;
                return out;
            }
        }
    }

    return out; /* Case 3: fallback cold-start */
}

/* ============================================================================
 * Operator Registration, Separated Global Shape Ladder & Local Placement
 * ============================================================================ */

int register_schema_operator(const SchemaOpSpec &spec, MPI_Comm comm)
{
    /* Registration is strictly startup-only (before init_runtime_collective) so foreground steps
     * never perform mid-run collective setup or backing-allocation fences. */
    if(g_runtime_called) {return -1;}
    if(static_cast<int>(g_ops.size()) >= ML_SCHEMA_MAX_OPS) {return -1;}
    if(spec.n_slots < 1 || spec.n_slots > ML_SCHEMA_MAX_SLOTS_PER_OP) {return -1;}
    if(static_cast<int>(g_slots.size()) + spec.n_slots > ML_SCHEMA_MAX_SLOTS_TOTAL) {return -1;}

    int rank = 0, ntasks = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &ntasks);
    g_my_rank = rank;
    g_n_ranks = ntasks;

    /* Separated Global Shape Ladder: compute each rank's required shape level S_loc in {0,1,2,3}
     * based on device room OR host-pinned fallback, then agree via ONE MPI_Allreduce(MAX)! */
    int s_loc = 3;
    for(int lvl_i = 0; lvl_i <= 2; lvl_i++) {
        ml_schema::Shape cand_shape{};
        uint64_t cand_n = spec.n_global_target;
        if(!build_shape_at_level(spec, static_cast<ShapeLadderLevel>(lvl_i), cand_shape, cand_n)) {
            continue;
        }
        const int owner0 = (static_cast<int>(g_ops.size()) + 0) % ntasks;
        const auto m_dev = compute_slot_peak_memory(cand_shape.view(), spec, cand_n,
                                                    rank == owner0, /*host_pinned=*/false);
        /* Rank can accept level lvl_i if device has room OR rank can host-pin locally */
        if(device_has_room_bytes(m_dev.device_bytes) || (m_dev.device_bytes <= (4ULL << 30))) {
            s_loc = lvl_i;
            break;
        }
    }
    int s_glob = 3;
    MPI_Allreduce(&s_loc, &s_glob, 1, MPI_INT, MPI_MAX, comm);
    if(s_glob > g_stats.shape_ladder_level) {g_stats.shape_ladder_level = s_glob;}

    SchemaOpState op{};
    op.spec         = spec;
    op.slot_base    = static_cast<int>(g_slots.size());
    op.n_slots      = spec.n_slots;
    op.ladder_level = static_cast<ShapeLadderLevel>(s_glob);
    op.deferred     = (s_glob >= 3);
    if(op.deferred) {
        g_stats.arena_deferred++;
        /* Still build min shape for metadata consistency, mark deferred */
        (void)build_shape_at_level(spec, ShapeLadderLevel::MinWidth, op.agreed_shape,
                                   op.agreed_n_global_target, &op.std_aux_offset);
    } else if(!build_shape_at_level(spec, op.ladder_level, op.agreed_shape,
                                    op.agreed_n_global_target, &op.std_aux_offset)) {
        return -1;
    }

    const int op_id = static_cast<int>(g_ops.size());
    g_ops.push_back(op);
    for(int s = 0; s < spec.n_slots; s++) {
        SchemaSlotState sl{};
        sl.op_id      = op_id;
        sl.slot_id    = s;
        sl.gslot      = static_cast<int>(g_slots.size());
        sl.owner_rank = (op_id + s) % ntasks;
        g_slots.push_back(std::move(sl));
    }
    return op_id;
}

int num_schema_operators(void) {return static_cast<int>(g_ops.size());}
int total_schema_slots(void)   {return static_cast<int>(g_slots.size());}

bool get_schema_op_shape(int op_id, ml_schema::ShapeView &out)
{
    if(op_id < 0 || op_id >= static_cast<int>(g_ops.size())) {return false;}
    out = g_ops[static_cast<size_t>(op_id)].agreed_shape.view();
    return true;
}

int get_schema_slot_owner(int op_id, int slot_id)
{
    if(op_id < 0 || op_id >= static_cast<int>(g_ops.size())) {return -1;}
    const auto &op = g_ops[static_cast<size_t>(op_id)];
    if(slot_id < 0 || slot_id >= op.n_slots) {return -1;}
    return g_slots[static_cast<size_t>(op.slot_base + slot_id)].owner_rank;
}

bool set_schema_slot_owner(int op_id, int slot_id, int owner_rank)
{
    if(op_id < 0 || op_id >= static_cast<int>(g_ops.size())) {return false;}
    const auto &op = g_ops[static_cast<size_t>(op_id)];
    if(slot_id < 0 || slot_id >= op.n_slots || owner_rank < 0 || owner_rank >= g_n_ranks) {return false;}
    SchemaSlotState &sl = g_slots[static_cast<size_t>(op.slot_base + slot_id)];
    /* Model/transport slot ownership is startup-only, including failed init attempts.
     * Idempotent calls remain harmless; this does not restrict particle/domain migration. */
    if(g_runtime_called) {return sl.owner_rank == owner_rank;}
    sl.owner_rank = owner_rank;
    return true;
}

/* ============================================================================
 * Collective Transport Init, Finalize Transport, & Retain Local
 * ============================================================================ */

bool init_runtime_collective(MPI_Comm world_comm, int legacy_n_ops,
                             double cur_time_begin, double cur_timebase_interval,
                             uint64_t cur_ti_current, int comoving_integration_on)
{
    MPI_Comm_rank(world_comm, &g_my_rank);
    MPI_Comm_size(world_comm, &g_n_ranks);
    g_runtime_called       = true;
    g_rt_time_begin        = cur_time_begin;
    g_rt_timebase_interval = cur_timebase_interval;
    g_rt_ti_current        = cur_ti_current;
    g_rt_comoving          = comoving_integration_on;

    /* Exact startup count/binding/owner agreement before any transport or backing setup.
     * Fixed packet size remains identical even when registration counts disagree.
     * This is not a certificate of operator names, shapes or every schema field. */
    constexpr int kOpWords = 7;
    constexpr int kOwnerWords = kOpWords + 2 * ML_SCHEMA_MAX_OPS;
    constexpr int kPreflightWords = kOwnerWords + 2 * ML_SCHEMA_MAX_SLOTS_TOTAL;
    int mm_loc[kPreflightWords]{};
    int mm_glob[kPreflightWords]{};
    bool metadata_ok = g_ops.size() <= static_cast<size_t>(ML_SCHEMA_MAX_OPS) &&
                       g_slots.size() <= static_cast<size_t>(ML_SCHEMA_MAX_SLOTS_TOTAL) && g_n_ranks > 0;
    const int n_sch_ops = g_ops.size() <= static_cast<size_t>(ML_SCHEMA_MAX_OPS)
        ? static_cast<int>(g_ops.size()) : 0;
    const bool count_ok = legacy_n_ops >= 0 &&
                         legacy_n_ops <= std::numeric_limits<int>::max() - n_sch_ops;
    metadata_ok = metadata_ok && count_ok;
    const int n_ops_tot = count_ok ? legacy_n_ops + n_sch_ops : 0;
    const int n_slots = g_slots.size() <= static_cast<size_t>(ML_SCHEMA_MAX_SLOTS_TOTAL)
        ? static_cast<int>(g_slots.size()) : 0;
    mm_loc[0] = n_ops_tot; mm_loc[1] = -n_ops_tot;
    mm_loc[2] = n_sch_ops; mm_loc[3] = -n_sch_ops;
    mm_loc[4] = n_slots;   mm_loc[5] = -n_slots;
    int64_t expected_slots = 0;
    for(int oi = 0; oi < ML_SCHEMA_MAX_OPS; oi++) {
        int count = -1;
        if(oi < n_sch_ops) {
            const auto &op = g_ops[static_cast<size_t>(oi)];
            if(op.n_slots >= 1 && op.n_slots <= ML_SCHEMA_MAX_SLOTS_PER_OP) {
                count = op.n_slots;
                if(op.slot_base != expected_slots) {metadata_ok = false;}
                expected_slots += count;
            } else {metadata_ok = false;}
        }
        mm_loc[kOpWords + 2 * oi]     = count;
        mm_loc[kOpWords + 2 * oi + 1] = -count;
    }
    if(expected_slots != n_slots) {metadata_ok = false;}
    for(int gs = 0; gs < ML_SCHEMA_MAX_SLOTS_TOTAL; gs++) {
        int owner = -1;
        if(gs < n_slots) {
            const auto &sl = g_slots[static_cast<size_t>(gs)];
            if(sl.owner_rank >= 0 && sl.owner_rank < g_n_ranks) {owner = sl.owner_rank;}
            else {metadata_ok = false;}
            bool binding_ok = sl.gslot == gs && sl.op_id >= 0 && sl.op_id < n_sch_ops && sl.slot_id >= 0;
            if(binding_ok) {
                const auto &op = g_ops[static_cast<size_t>(sl.op_id)];
                binding_ok = op.slot_base >= 0 && sl.slot_id < op.n_slots &&
                    static_cast<int64_t>(op.slot_base) + sl.slot_id == gs;
            }
            if(!binding_ok) {metadata_ok = false;}
        }
        /* Encoded owners/counts are validated nonnegative values or sentinel -1, never INT_MIN. */
        mm_loc[kOwnerWords + 2 * gs]     = owner;
        mm_loc[kOwnerWords + 2 * gs + 1] = -owner;
    }
    mm_loc[6] = metadata_ok ? 1 : 0;
    MPI_Allreduce(mm_loc, mm_glob, kPreflightWords, MPI_INT, MPI_MIN, world_comm);
    bool preflight_ok = (mm_glob[6] == 1);
    for(int word = 0; word < 6; word += 2) {
        if(mm_glob[word] != -mm_glob[word + 1]) {preflight_ok = false;}
    }
    for(int word = kOpWords; word < kPreflightWords; word += 2) {
        if(mm_glob[word] != -mm_glob[word + 1]) {preflight_ok = false;}
    }
    auto clear_staged_restart = [&]() {
        g_staged_sidecar.clear();
        g_staged_v3_records.clear();
        g_has_staged_v3        = false;
        g_v3_manifest_verified = false;
    };
    if(!preflight_ok) {
        g_stats.digest_mismatch++;
        clear_staged_restart();
        return false;
    }
    g_transport_active = false;
    if(mm_glob[2] <= 0) {
        clear_staged_restart();
        return true; /* Zero schema operators registered: return cleanly without MPI_Comm_dup */
    }

    /* Execute MPI_Comm_dup FIRST before any local stream/pool failure exits (isolated data & credit comms) */
    if(g_sample_comm == MPI_COMM_NULL) {
        MPI_Comm_dup(world_comm, &g_sample_comm);
    }
    if(g_credit_comm == MPI_COMM_NULL) {
        MPI_Comm_dup(world_comm, &g_credit_comm);
    }
    g_transport_retained_local = false;

    /* Query MPI_TAG_UB and validate 1-bit kind-separated global-slot packing */
    int *tag_ub_ptr = nullptr;
    int flag = 0;
    MPI_Comm_get_attr(g_sample_comm, MPI_TAG_UB, &tag_ub_ptr, &flag);
    g_tag_ub = (flag && tag_ub_ptr && *tag_ub_ptr >= 32767) ? *tag_ub_ptr : 32767;
    int local_ok = compute_tag_packing(g_tag_ub, ML_SCHEMA_MAX_SLOTS_TOTAL,
                                       ML_SCHEMA_MAX_RETIRED_EPOCHS + 2, 4,
                                       g_tag_b_mod, g_tag_e_mod) ? 1 : 0;

    g_live_tag_bits.assign(live_tag_capacity(), 0u);
    g_issued_credits_to_rank.assign(static_cast<size_t>(g_n_ranks), 0ULL);
    g_received_credits_total = 0;

    /* Rank-local backing placement (device vs host-pinned NEVER propagated globally!) */
    int local_host_pinned = 0;
    for(size_t gs = 0; gs < g_slots.size() && local_ok; gs++) {
        SchemaSlotState &sl = g_slots[gs];
        const SchemaOpState &op = g_ops[static_cast<size_t>(sl.op_id)];
        if(op.deferred) {continue;}
        const auto m_dev = compute_slot_peak_memory(op.agreed_shape.view(), op.spec,
                                                    op.agreed_n_global_target,
                                                    sl.owner_rank == g_my_rank, false);
        const bool use_pinned = !device_has_room_bytes(m_dev.device_bytes);
        if(use_pinned) {local_host_pinned = 1;}
        if(!allocate_slot_backing(sl, op, use_pinned)) {
            local_ok = 0;
            break;
        }
        sl.time_begin        = cur_time_begin;
        sl.timebase_interval = cur_timebase_interval;
        sl.last_ti_current   = cur_ti_current;
        sl.last_sim_time     = forward_sim_time(cur_time_begin, cur_timebase_interval,
                                                cur_ti_current, comoving_integration_on);
    }

    /* Post persistent non-blocking sender credit receives for every remote owner */
    g_sender_credit_recvs.clear();
    g_sender_credit_msgs.clear();
    g_sender_credit_owners.clear();
    if(local_ok && g_n_ranks > 1 && !g_slots.empty()) {
        std::vector<int> seen_owner(static_cast<size_t>(g_n_ranks), 0);
        for(const auto &sl : g_slots) {
            if(sl.owner_rank != g_my_rank && !seen_owner[static_cast<size_t>(sl.owner_rank)]) {
                seen_owner[static_cast<size_t>(sl.owner_rank)] = 1;
                g_sender_credit_owners.push_back(sl.owner_rank);
                g_sender_credit_msgs.push_back(std::make_unique<CreditMsg>());
                g_sender_credit_recvs.push_back(MPI_REQUEST_NULL);
            }
        }
        post_sender_credit_recvs();
    }

    /* Execute Case 1/2/3 split_tick restart reconciliation strictly here (AFTER readjust_timebase!) */
    for(const auto &sc : g_staged_sidecar) {
        for(size_t gs = 0; gs < g_slots.size(); gs++) {
            SchemaSlotState &sl = g_slots[gs];
            const SchemaOpState &op = g_ops[static_cast<size_t>(sl.op_id)];
            if(sl.slot_id == sc.slot_id && std::strcmp(op.spec.name, sc.op_name) == 0) {
                const auto rec = reconcile_split_tick_on_restart(
                    sc, cur_time_begin, cur_timebase_interval, cur_ti_current,
                    comoving_integration_on, sl.sim_incarnation);
                sl.durable_attempt_watermark = std::max(sl.durable_attempt_watermark, sc.durable_attempt_watermark);
                /* Owner-change Adam reset: reset keep_adam=false on any owner mismatch */
                sl.owner_changed_on_restart    = (sc.owner_rank != sl.owner_rank);
                sl.has_pending_restart_sidecar = true;
                sl.pending_restart_cert_mask   = sc.published_cert_mask;
                sl.pending_restart_policy_hash = sc.validation_policy_hash;
                if(sl.owner_changed_on_restart) {
                    sl.keep_adam = false;
                    std::fill(sl.work_m1.begin(), sl.work_m1.end(), 0.0);
                    std::fill(sl.work_m2.begin(), sl.work_m2.end(), 0.0);
                    sl.work_adam_step = 0;
                }
                if(rec.cold_start_epoch) {
                    sl.holdout_mode         = HoldoutMode::LineageHash;
                    sl.has_split_tick       = false;
                    sl.split_tick           = 0;
                    sl.prev_split_tick      = 0;
                    sl.collecting_train     = false;
                    sl.staged_rows_at_owner = 0;
                    sl.cum_mixed_excl       = 0.0;
                    sl.cum_offered_pop      = 0.0;
                    sl.sampling_epoch++;
                    sl.rule_generation++;
                } else {
                    sl.holdout_mode         = static_cast<HoldoutMode>(sc.holdout_mode);
                    sl.prev_split_tick      = rec.prev_split_tick;
                    sl.split_tick           = rec.prev_split_tick;
                    sl.has_split_tick       = (rec.prev_split_tick > 0ULL && !rec.collecting_train);
                    sl.collecting_train     = rec.collecting_train;
                    sl.staged_rows_at_owner = 0; /* Reservoir/staging rows never saved in restart */
                    sl.cum_mixed_excl       = (std::isfinite(sc.cum_mixed_excl) && sc.cum_mixed_excl >= 0.0) ? sc.cum_mixed_excl : 0.0;
                    sl.cum_offered_pop      = (std::isfinite(sc.cum_offered_pop) && sc.cum_offered_pop >= 0.0) ? sc.cum_offered_pop : 0.0;
                    sl.sampling_epoch       = sc.sampling_epoch + 1ULL;
                    sl.rule_generation      = sc.rule_generation + 1ULL;
                }
            }
        }
    }
    g_staged_sidecar.clear();

    int pin_ranks_tot = 0;
    MPI_Allreduce(&local_host_pinned, &pin_ranks_tot, 1, MPI_INT, MPI_SUM, world_comm);
    g_stats.host_pinned_ranks = pin_ranks_tot;

    int all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, world_comm);
    if(all_ok == 1 && g_has_staged_v3 && g_v3_manifest_verified) {
        if(!restore_staged_v3_to_backings(world_comm)) {
            all_ok = 0;
        }
    } else if(g_has_staged_v3) {
        g_staged_v3_records.clear();
        g_has_staged_v3        = false;
        g_v3_manifest_verified = false;
    }
    g_transport_init = (all_ok == 1);
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
    if(g_transport_init && g_my_rank == 0) {
        for(size_t oi = 0; oi < g_ops.size(); oi++) {
            const auto &op = g_ops[oi];
            const auto sv = op.agreed_shape.view();
            char lstr[32]{};
            for(uint64_t l = 0; l < sv.layers.count && l + 1 < sizeof(lstr); l++) {
                const auto lk = sv.layers.data[l].spec.kind;
                lstr[l] = (lk == ml_schema::LayerKind::Affine)           ? 'A' :
                          (lk == ml_schema::LayerKind::AsinhRadial)      ? 'S' :
                          (lk == ml_schema::LayerKind::MultiAsinhRadial) ? 'M' :
                          (lk == ml_schema::LayerKind::Fourier)          ? 'F' :
                          (lk == ml_schema::LayerKind::FourierDamped)    ? 'G' :
                          (lk == ml_schema::LayerKind::Residual)         ? 'R' : 'D';
            }
            const auto m_dev = compute_slot_peak_memory(sv, op.spec, op.agreed_n_global_target, true, false);
            printf("ML_ENGINE_SCHEMA op_init: op=%zu name=%s ladder=%d deferred=%d n_target=%llu "
                   "d_in=%llu d_out=%llu head=%u params=%llu lanes=%llu std_out=%d layers=%s dev_peak_MB=%.2f\n",
                   oi, op.spec.name, static_cast<int>(op.ladder_level), op.deferred ? 1 : 0,
                   static_cast<unsigned long long>(op.agreed_n_global_target),
                   static_cast<unsigned long long>(sv.spec.input),
                   static_cast<unsigned long long>(sv.spec.output),
                   static_cast<unsigned>(sv.spec.head),
                   static_cast<unsigned long long>(sv.parameters),
                   static_cast<unsigned long long>(choose_schema_lanes(sv.parameters)),
                   op.spec.standardize_outputs ? 1 : 0,
                   lstr,
                   static_cast<double>(m_dev.device_bytes) / (1024.0 * 1024.0));
        }
        fflush(stdout);
    }
#endif
    return g_transport_init;
}

bool has_live_transport_requests(void)
{
    for(const auto &sl : g_slots) {
        for(int p = 0; p < 2; p++) {
            for(auto r : sl.recv_pool[p].credit_reqs) {if(r != MPI_REQUEST_NULL) return true;}
            for(auto r : sl.recv_pool[p].recv_reqs)   {if(r != MPI_REQUEST_NULL) return true;}
        }
        for(int s = 0; s < 2; s++) {if(sl.send_slot[s].req != MPI_REQUEST_NULL) return true;}
        for(int e = 0; e < 4; e++) {if(sl.eof_slots[e].req != MPI_REQUEST_NULL) return true;}
        for(int r = 0; r < ML_SCHEMA_MAX_RETIRED_EPOCHS; r++) {
            for(auto req : sl.retired_epochs[r].reqs) {if(req != MPI_REQUEST_NULL) return true;}
        }
    }
    for(auto req : g_sender_credit_recvs) {if(req != MPI_REQUEST_NULL) return true;}
    return false;
}

/* Strictly local, collective-free unsafe/controlled-stop hook (run.cc gizmo_clean_exit) */
void transport_retain_local(void)
{
    if(g_sample_comm == MPI_COMM_NULL || g_transport_retained_local) {return;}
    g_transport_retained_local = true;

    /* Locally cancel + wait + test_cancelled EVERY posted receive; deliberately leak ONLY
     * incomplete plain-malloc send buffers/headers and g_sample_comm through MPI_Finalize! */
    for(size_t i = 0; i < g_sender_credit_recvs.size(); i++) {
        if(g_sender_credit_recvs[i] != MPI_REQUEST_NULL) {
            MPI_Status st{};
            int cancelled = 0;
            MPI_Cancel(&g_sender_credit_recvs[i]);
            MPI_Wait(&g_sender_credit_recvs[i], &st);
            MPI_Test_cancelled(&st, &cancelled);
            g_sender_credit_recvs[i] = MPI_REQUEST_NULL;
        }
    }
    for(auto &sl : g_slots) {
        for(int p = 0; p < 2; p++) {
            auto &rp = sl.recv_pool[p];
            for(size_t k = 0; k < rp.recv_reqs.size(); k++) {
                if(rp.recv_reqs[k] != MPI_REQUEST_NULL) {
                    MPI_Status st{};
                    int cancelled = 0;
                    MPI_Cancel(&rp.recv_reqs[k]);
                    MPI_Wait(&rp.recv_reqs[k], &st);
                    MPI_Test_cancelled(&st, &cancelled);
                    rp.recv_reqs[k] = MPI_REQUEST_NULL;
                }
            }
            /* Complete already-finished credit sends; leak only incomplete ones safely */
            for(size_t k = 0; k < rp.credit_reqs.size(); k++) {
                if(rp.credit_reqs[k] != MPI_REQUEST_NULL) {
                    int flag = 0;
                    MPI_Test(&rp.credit_reqs[k], &flag, MPI_STATUS_IGNORE);
                    if(!flag) {rp.credit_reqs[k] = MPI_REQUEST_NULL;}
                }
            }
            std::free(rp.buf);
            rp.buf = nullptr; rp.cap_bytes = 0; rp.in_use = false;
        }
        for(int s = 0; s < 2; s++) {
            if(sl.send_slot[s].req != MPI_REQUEST_NULL) {
                int flag = 0;
                MPI_Test(&sl.send_slot[s].req, &flag, MPI_STATUS_IGNORE);
                if(flag) {
                    std::free(sl.send_slot[s].buf);
                }
                /* Incomplete send buffer intentionally retained/leaked through MPI_Finalize */
                sl.send_slot[s].buf = nullptr;
                sl.send_slot[s].cap_bytes = 0;
                sl.send_slot[s].req = MPI_REQUEST_NULL;
                sl.send_slot[s].in_flight = false;
            } else {
                std::free(sl.send_slot[s].buf);
                sl.send_slot[s].buf = nullptr; sl.send_slot[s].cap_bytes = 0;
            }
        }
        for(int e = 0; e < 4; e++) {
            if(sl.eof_slots[e].req != MPI_REQUEST_NULL) {
                int flag = 0;
                MPI_Test(&sl.eof_slots[e].req, &flag, MPI_STATUS_IGNORE);
                if(flag) {std::free(sl.eof_slots[e].hdr);}
                sl.eof_slots[e].hdr = nullptr;
                sl.eof_slots[e].req = MPI_REQUEST_NULL;
                sl.eof_slots[e].in_flight = false;
            } else {
                std::free(sl.eof_slots[e].hdr);
                sl.eof_slots[e].hdr = nullptr;
            }
        }
        sl.pending_eof_replies.clear();
        for(int r = 0; r < ML_SCHEMA_MAX_RETIRED_EPOCHS; r++) {
            auto &re = sl.retired_epochs[r];
            for(size_t k = 0; k < re.reqs.size(); k++) {
                if(re.reqs[k] != MPI_REQUEST_NULL && re.is_recv[k]) {
                    MPI_Status st{}; int cancelled = 0;
                    MPI_Cancel(&re.reqs[k]);
                    MPI_Wait(&re.reqs[k], &st);
                    MPI_Test_cancelled(&st, &cancelled);
                }
                re.reqs[k] = MPI_REQUEST_NULL;
            }
            re.owned_bufs.clear(); /* leak any incomplete retired send bufs safely */
            re.owned_credit_msgs.clear(); /* leak any incomplete retired credit payloads safely */
            re.active = false;
        }
    }
    /* Deliberately retain g_sample_comm (not freed!) on unsafe exit */
}

/* Normal process-exit Two-Phase Healthy Drain (called from main.cc BEFORE ml_engine_finalize) */
void finalize_transport_collective(MPI_Comm world_comm, bool local_unsafe)
{
    if(g_sample_comm == MPI_COMM_NULL) {return;}
    if(g_transport_retained_local) {return;}

    int unsafe_loc = local_unsafe ? 1 : 0;
    for(const auto &sl : g_slots) {if(sl.quarantined) unsafe_loc = 1;}
    int any_unsafe = 0;
    MPI_Allreduce(&unsafe_loc, &any_unsafe, 1, MPI_INT, MPI_LOR, world_comm);
    if(any_unsafe != 0) {
        transport_retain_local();
        return;
    }

    /* Phase 1: Stop issuing new credits & exchange exact issued-credit counts via MPI_Alltoall */
    std::vector<uint64_t> recv_counts(static_cast<size_t>(g_n_ranks), 0ULL);
    MPI_Alltoall(g_issued_credits_to_rank.data(), 1, MPI_UINT64_T,
                 recv_counts.data(), 1, MPI_UINT64_T, g_sample_comm);
    uint64_t expected_credits = 0;
    for(int r = 0; r < g_n_ranks; r++) {expected_credits += recv_counts[static_cast<size_t>(r)];}

    /* Phase 2: Progress until ALL issued credits are received & answered, ALL sends & credited recvs finish */
    bool done = false;
    while(!done) {
        /* 2a. Progress sender credit receives */
        for(size_t i = 0; i < g_sender_credit_recvs.size(); i++) {
            if(g_sender_credit_recvs[i] != MPI_REQUEST_NULL) {
                int flag = 0;
                MPI_Status st{};
                MPI_Test(&g_sender_credit_recvs[i], &flag, &st);
                if(flag) {
                    g_sender_credit_recvs[i] = MPI_REQUEST_NULL;
                    g_received_credits_total++;
                    sender_answer_credit(*g_sender_credit_msgs[i], g_sender_credit_owners[i]);
                    if(g_received_credits_total < expected_credits) {
                        MPI_Irecv(g_sender_credit_msgs[i].get(), sizeof(CreditMsg), MPI_BYTE,
                                  g_sender_credit_owners[i], MPI_ANY_TAG, g_credit_comm,
                                  &g_sender_credit_recvs[i]);
                    }
                }
            }
        }

        /* 2b. Progress sender data/EOF sends & owner credit sends / credited reply recvs / retired epochs */
        bool pending = (g_received_credits_total < expected_credits);
        for(auto &sl : g_slots) {
            for(int s = 0; s < 2; s++) {
                if(sl.send_slot[s].req != MPI_REQUEST_NULL) {
                    int flag = 0;
                    MPI_Test(&sl.send_slot[s].req, &flag, MPI_STATUS_IGNORE);
                    if(flag) {sl.send_slot[s].req = MPI_REQUEST_NULL; sl.send_slot[s].in_flight = false;}
                    else {pending = true;}
                }
            }
            drain_pending_eof_replies(sl);
            if(!sl.pending_eof_replies.empty()) {pending = true;}
            for(int e = 0; e < 4; e++) {
                if(sl.eof_slots[e].req != MPI_REQUEST_NULL) {
                    int flag = 0;
                    MPI_Test(&sl.eof_slots[e].req, &flag, MPI_STATUS_IGNORE);
                    if(flag) {sl.eof_slots[e].req = MPI_REQUEST_NULL; sl.eof_slots[e].in_flight = false;}
                    else {pending = true;}
                }
            }
            for(int p = 0; p < 2; p++) {
                auto &rp = sl.recv_pool[p];
                for(size_t k = 0; k < rp.credit_reqs.size(); k++) {
                    if(rp.credit_reqs[k] != MPI_REQUEST_NULL) {
                        int flag = 0;
                        MPI_Test(&rp.credit_reqs[k], &flag, MPI_STATUS_IGNORE);
                        if(flag) {rp.credit_reqs[k] = MPI_REQUEST_NULL; rp.credit_done[k] = 1u;}
                        else {pending = true;}
                    }
                    if(rp.recv_reqs[k] != MPI_REQUEST_NULL && rp.credited[k]) {
                        int flag = 0;
                        MPI_Test(&rp.recv_reqs[k], &flag, MPI_STATUS_IGNORE);
                        if(flag) {rp.recv_reqs[k] = MPI_REQUEST_NULL; rp.reply_done[k] = 1u;}
                        else {pending = true;}
                    }
                }
            }
            progress_retired_epochs(sl);
            for(int r = 0; r < ML_SCHEMA_MAX_RETIRED_EPOCHS; r++) {
                if(sl.retired_epochs[r].active) {pending = true;}
            }
        }
        done = !pending;
    }

    /* Cancel ONLY provably uncredited receives (sender credit recvs after all expected credits received!) */
    for(size_t i = 0; i < g_sender_credit_recvs.size(); i++) {
        if(g_sender_credit_recvs[i] != MPI_REQUEST_NULL) {
            MPI_Status st{}; int cancelled = 0;
            MPI_Cancel(&g_sender_credit_recvs[i]);
            MPI_Wait(&g_sender_credit_recvs[i], &st);
            MPI_Test_cancelled(&st, &cancelled);
            g_sender_credit_recvs[i] = MPI_REQUEST_NULL;
        }
    }
    for(auto &sl : g_slots) {
        for(int p = 0; p < 2; p++) {
            auto &rp = sl.recv_pool[p];
            for(size_t k = 0; k < rp.recv_reqs.size(); k++) {
                if(rp.recv_reqs[k] != MPI_REQUEST_NULL) {
                    MPI_Status st{}; int cancelled = 0;
                    MPI_Cancel(&rp.recv_reqs[k]);
                    MPI_Wait(&rp.recv_reqs[k], &st);
                    MPI_Test_cancelled(&st, &cancelled);
                    rp.recv_reqs[k] = MPI_REQUEST_NULL;
                }
            }
            std::free(rp.buf); rp.buf = nullptr; rp.cap_bytes = 0; rp.in_use = false;
            rp.credit_reqs.clear(); rp.recv_reqs.clear();
        }
        for(int s = 0; s < 2; s++) {
            std::free(sl.send_slot[s].buf); sl.send_slot[s].buf = nullptr; sl.send_slot[s].cap_bytes = 0;
        }
        for(int e = 0; e < 4; e++) {
            std::free(sl.eof_slots[e].hdr); sl.eof_slots[e].hdr = nullptr;
        }
    }

    std::fill(g_live_tag_bits.begin(), g_live_tag_bits.end(), 0u);
    MPI_Comm_free(&g_sample_comm);
    g_sample_comm = MPI_COMM_NULL;
    if(g_credit_comm != MPI_COMM_NULL) {
        MPI_Comm_free(&g_credit_comm);
        g_credit_comm = MPI_COMM_NULL;
    }
    g_transport_init   = false;
    g_transport_active = false;
}

void release_device_pools(void)
{
    for(auto &sl : g_slots) {
        for(int e = 0; e < ML_SCHEMA_RING_EVENTS_PER_SLOT; e++) {
            if(sl.ring_ev_created[e]) {
                sl.ring_ev[e].destroy();
                sl.ring_ev_created[e] = false;
                sl.ring_ev_in_use[e]  = false;
            }
        }
        if(sl.freeze_ev_created)     {sl.freeze_ev.destroy();     sl.freeze_ev_created     = false;}
        if(sl.dag_ev_created)        {sl.dag_ev.destroy();        sl.dag_ev_created        = false;}
        if(sl.pub_ev_created)        {sl.pub_ev.destroy();        sl.pub_ev_created        = false;}
        if(sl.pub_h2d_ev_created)    {sl.pub_h2d_ev.destroy();    sl.pub_h2d_ev_created    = false;}
        if(sl.dev_submit_ev_created) {sl.dev_submit_ev.destroy(); sl.dev_submit_ev_created = false;}
        if(sl.train_ev_pending || sl.train_cancel_pending || sl.work_bank_uncertain) {
            /* Stream was drained by quarantine recovery, so a faulted/cancelled train commit
             * may have partially updated slay.work: invalidate work bank cleanly so the next
             * attempt cold-starts rather than reusing mismatched Adam state. */
            sl.keep_adam              = false;
            sl.dev_work_ready         = false;
            sl.work_adam_step         = 0;
        }
        sl.work_bank_uncertain    = false;
        sl.train_cancel_pending   = false;
        sl.pending_train_steps    = 0;
        sl.pending_work_adam_step = 0;
        sl.freeze_ev_pending = sl.split_ev_pending = sl.train_ev_pending = sl.val_ev_pending = sl.pub_ev_pending = false;
        sl.last_freeze_was_split = false;
        sl.pub_h2d_local_busy = false;
        sl.pub_h2d_ev_valid   = false;
        sl.pub_h2d_dst_idx    = -1;
        if(sl.pub_h2d_semantic_pending) {
            /* NEVER clear globally agreed pub_h2d_semantic_pending locally on one rank (would cause
             * MPI_Allreduce vs MPI_Bcast mismatch at the next collective publish!). Mark local_ev_err
             * so Step A reports loc_h2d=-1 and rejects cleanly on ALL ranks together. */
            sl.pub_h2d_local_ev_err = true;
        } else {
            sl.pub_h2d_local_ev_err = false;
            sl.pending_pub_idx      = -1;
        }
        sl.dev_submit_busy = sl.dev_submit_ev_valid = false;
        sl.dev_submit_from_fmeta = false;
        sl.pending_dev_submit_meta.clear();
        sl.pin_dev_submit_vals  = Kokkos::View<double*, PinnedSpace>();
        sl.pin_dev_submit_fmeta = Kokkos::View<ml_freeze::RowMeta*, PinnedSpace>();
        sl.stage[0].release();
        sl.stage[1].release();
        if(sl.active_backing) {
            sl.active_backing->release_views();
            sl.active_backing.reset();
        }
        for(auto &rb : sl.retired_backings) {
            if(rb) {rb->release_views();}
        }
        sl.retired_backings.clear();
    }
}

void reset_all_for_test(void)
{
    release_device_pools();
    g_ops.clear();
    g_slots.clear();
    g_runtime_called   = false;
    g_transport_active = false;
    g_staged_sidecar.clear();
    g_staged_v3_records.clear();
    g_has_staged_v3        = false;
    g_v3_manifest_verified = false;
    g_stats = SchemaEngineStats{};
    g_val_fail_log_cnt = 0;
    g_val_pass_log_cnt = 0;
    for(int w = 0; w < ML_SCHEMA_ATTR_WORDS; w++) {
        g_attr_local[w]     = 0;
        g_attr_snap_nh[w]   = 0;
        g_attr_snap_herm[w] = 0;
        g_attr_pend_herm[w] = 0;
    }
    g_attr_pend_herm[0] = g_attr_pend_herm[1] = 0;
    g_attr_herm_valid = false;
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
    for(int i = 0; i < ML_SCHEMA_MAX_SLOTS_TOTAL; i++) {
        g_test_inject_fifo_order[i] = 0;
        g_test_inject_pub_upload_fail[i] = -1;
    }
#endif
}

/* ============================================================================
 * Async Sample Submission & Non-Blocking Main-Thread Progress
 * ============================================================================ */

KOKKOS_INLINE_FUNCTION static double ml_scale_sample_weight(double raw_w, double ht_w)
{
    const double rw = (Kokkos::isfinite(raw_w) && raw_w > 0.0) ? raw_w : 1.0;
    const double w  = rw * ht_w;
    return (Kokkos::isfinite(w) && w > 0.0) ? w : ht_w;
}

static void poll_dev_submit_d2h(SchemaSlotState &sl, const SchemaOpState &op)
{
    if(!sl.dev_submit_busy) {return;}
    if(!sl.dev_submit_ev_created || !sl.dev_submit_ev_valid) {
        sl.quarantined = true;
        return;
    }
    const int st = sl.dev_submit_ev.query();
    if(st == GIZMO_GPU_EVENT_NOT_READY) {return;}
    if(st == GIZMO_GPU_EVENT_ERROR) {
        sl.quarantined = true;
        return;
    }
    const uint64_t stride = op.agreed_shape.view().sample_stride;
    const uint64_t n_rows = sl.dev_submit_n_rows;
    const double *pin_ptr = sl.pin_dev_submit_vals.data();
    const bool ctx_match  = (sl.dev_submit_ctx_hash == sl.active_context_hash);
    if(ctx_match && sl.dev_submit_from_fmeta && pin_ptr && n_rows > 0 &&
       n_rows <= sl.pin_dev_submit_fmeta.extent(0)) {
        const double ht_w = static_cast<double>(std::max<uint64_t>(1ULL, sl.dev_submit_n_active)) /
                            static_cast<double>(std::max<uint64_t>(1ULL, n_rows));
        sl.pending_dev_submit_meta.resize(static_cast<size_t>(n_rows));
        for(uint64_t r = 0; r < n_rows; r++) {
            const ml_freeze::RowMeta &fm = sl.pin_dev_submit_fmeta(static_cast<size_t>(r));
            SampleRowMeta sm{};
            sm.observation = fm.observation;
            sm.group       = fm.group;
            sm.route       = fm.route;
            sm.ti_begin    = fm.ti_begin;
            sm.dti         = fm.dti;
            sm.weight      = ml_scale_sample_weight(fm.weight, ht_w);
            sm.flags       = fm.flags & ml_freeze::Eligible;
            sl.pending_dev_submit_meta[static_cast<size_t>(r)] = sm;
        }
    }
    if(ctx_match && sl.dev_submit_to_collect) {
        if(sl.collecting_train && pin_ptr && n_rows > 0 && sl.pending_dev_submit_meta.size() == n_rows) {
            (void)append_to_collecting_train(sl, op, pin_ptr, sl.pending_dev_submit_meta.data(), n_rows);
            maybe_mint_collecting_train(sl, op);
        }
    } else if(ctx_match && sl.owner_rank == g_my_rank && pin_ptr && n_rows > 0 &&
              sl.pending_dev_submit_meta.size() == n_rows) {
        /* Owner-local host_pinned D2H completion routes directly into the filling stage
         * (owner ranks do not receive self-credits from MPI transport). */
        (void)enqueue_into_filling_stage(sl, pin_ptr, /*values_on_device=*/false,
                                         sl.pending_dev_submit_meta.data(), n_rows,
                                         /*source_kind=*/0, -1, ExecSpace());
    } else if(ctx_match && pin_ptr && n_rows > 0 && sl.pending_dev_submit_meta.size() == n_rows) {
        const uint64_t cap = op.agreed_n_global_target;
        if(sl.pending_send_meta.size() + n_rows > cap) {
            const uint64_t drop = (sl.pending_send_meta.size() + n_rows) - cap;
            if(drop >= sl.pending_send_meta.size()) {
                sl.pending_send_vals.clear();
                sl.pending_send_meta.clear();
            } else {
                sl.pending_send_vals.erase(sl.pending_send_vals.begin(),
                                           sl.pending_send_vals.begin() + static_cast<ptrdiff_t>(drop * stride));
                sl.pending_send_meta.erase(sl.pending_send_meta.begin(),
                                           sl.pending_send_meta.begin() + static_cast<ptrdiff_t>(drop));
            }
        }
        sl.pending_send_vals.insert(sl.pending_send_vals.end(), pin_ptr, pin_ptr + n_rows * stride);
        sl.pending_send_meta.insert(sl.pending_send_meta.end(),
                                    sl.pending_dev_submit_meta.begin(), sl.pending_dev_submit_meta.end());
        sl.pending_send_n_active = sl.dev_submit_n_active;
    }
    sl.pending_dev_submit_meta.clear();
    sl.dev_submit_n_rows     = 0;
    sl.dev_submit_n_active   = 0;
    sl.dev_submit_busy       = false;
    sl.dev_submit_ev_valid   = false;
    sl.dev_submit_from_fmeta = false;
}

static bool enqueue_dev_submit_d2h_async(SchemaSlotState &sl, const SchemaOpState &op,
                                         const double *dev_vals, const SampleRowMeta *meta_host,
                                         uint64_t n_rows, uint64_t n_active_local,
                                         bool to_collect, const ExecSpace &ex)
{
    poll_dev_submit_d2h(sl, op);
    if(sl.quarantined || sl.dev_submit_busy) {return false;}
    const uint64_t stride = op.agreed_shape.view().sample_stride;
    const size_t n_dbl = static_cast<size_t>(n_rows * stride);
    if(!sl.dev_submit_ev_created || n_dbl > sl.pin_dev_submit_vals.extent(0)) {return false;}

    sl.dev_submit_busy       = true;
    sl.dev_submit_ev_valid   = false;
    sl.dev_submit_to_collect = to_collect;
    sl.dev_submit_n_rows     = n_rows;
    sl.dev_submit_n_active   = n_active_local;
    sl.dev_submit_ctx_hash   = sl.active_context_hash;
    sl.pending_dev_submit_meta.assign(meta_host, meta_host + n_rows);
    try {
        Kokkos::deep_copy(ex,
            Kokkos::View<double*, PinnedSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                sl.pin_dev_submit_vals.data(), n_dbl),
            Kokkos::View<const double*, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                dev_vals, n_dbl));
    } catch(...) {
        sl.prod_stream_unconfirmed = true;
        sl.last_prod_exec          = ex;
        sl.quarantined             = true;
        return false;
    }
    if(sl.dev_submit_ev.record(ex) != 0) {
        sl.prod_stream_unconfirmed = true;
        sl.last_prod_exec          = ex;
        sl.quarantined             = true;
        return false;
    }
    sl.dev_submit_ev_valid = true;
    /* Harvest immediately if already complete (e.g. CPU/OpenMP synchronous backend), zero fence! */
    poll_dev_submit_d2h(sl, op);
    return true;
}

bool submit_samples(int op_id, int slot_id,
                    const double *values_host_or_dev, bool values_on_device,
                    const SampleRowMeta *meta_host, uint64_t n_rows,
                    uint64_t n_active_local, uint64_t topology_epoch,
                    const void *prod_exec_space)
{
    (void)topology_epoch;
    if(op_id < 0 || op_id >= static_cast<int>(g_ops.size()) || n_rows == 0 ||
       !values_host_or_dev || !meta_host) {return false;}
    const SchemaOpState &op = g_ops[static_cast<size_t>(op_id)];
    if(op.deferred || slot_id < 0 || slot_id >= op.n_slots) {return false;}
    SchemaSlotState &sl = g_slots[static_cast<size_t>(op.slot_base + slot_id)];
    if(sl.quarantined) {return false;}
    g_transport_active = true;

    const uint64_t stride = op.agreed_shape.view().sample_stride;

    if(sl.owner_rank == g_my_rank) {
        /* Owner-local rows bypass MPI completely (inclusion probability = 1)! */
        const double ht_w = static_cast<double>(std::max<uint64_t>(1ULL, n_active_local)) /
                            static_cast<double>(std::max<uint64_t>(1ULL, n_rows));
        std::vector<SampleRowMeta> m_adj(meta_host, meta_host + n_rows);
        for(auto &m : m_adj) {
            m.weight = ml_scale_sample_weight(m.weight, ht_w);
        }

        if(sl.collecting_train) {
            if(values_on_device) {
                const ExecSpace &ex = prod_exec_space ? *static_cast<const ExecSpace *>(prod_exec_space) : ExecSpace();
                return enqueue_dev_submit_d2h_async(sl, op, values_host_or_dev, m_adj.data(),
                                                    n_rows, n_active_local, /*to_collect=*/true, ex);
            }
            (void)append_to_collecting_train(sl, op, values_host_or_dev, m_adj.data(), n_rows);
            maybe_mint_collecting_train(sl, op);
            return true;
        }
        const ExecSpace &ex = prod_exec_space ? *static_cast<const ExecSpace *>(prod_exec_space) : ExecSpace();
        return enqueue_into_filling_stage(sl, values_host_or_dev, values_on_device,
                                          m_adj.data(), n_rows, /*source_kind=*/0, -1, ex);
    }

    /* Non-owner sender: stamp submission-time per-row sampling weight (n_active_local / n_rows)
     * ONCE per row (matching owner rows identically because pending_send_* buffers rows across
     * rotating credits without discarding unpicked ranks). */
    const double ht_w = static_cast<double>(std::max<uint64_t>(1ULL, n_active_local)) /
                        static_cast<double>(std::max<uint64_t>(1ULL, n_rows));
    std::vector<SampleRowMeta> m_adj(meta_host, meta_host + n_rows);
    for(auto &m : m_adj) {
        const double rw = (std::isfinite(m.weight) && m.weight > 0.0) ? m.weight : 1.0;
        m.weight = rw * ht_w;
    }

    if(values_on_device) {
        const ExecSpace &ex = prod_exec_space ? *static_cast<const ExecSpace *>(prod_exec_space) : ExecSpace();
        return enqueue_dev_submit_d2h_async(sl, op, values_host_or_dev, m_adj.data(),
                                            n_rows, n_active_local, /*to_collect=*/false, ex);
    }
    const uint64_t cap = op.agreed_n_global_target;
    if(sl.pending_send_meta.size() + n_rows > cap) {
        const uint64_t drop = (sl.pending_send_meta.size() + n_rows) - cap;
        if(drop >= sl.pending_send_meta.size()) {
            sl.pending_send_vals.clear();
            sl.pending_send_meta.clear();
        } else {
            sl.pending_send_vals.erase(sl.pending_send_vals.begin(),
                                       sl.pending_send_vals.begin() + static_cast<ptrdiff_t>(drop * stride));
            sl.pending_send_meta.erase(sl.pending_send_meta.begin(),
                                       sl.pending_send_meta.begin() + static_cast<ptrdiff_t>(drop));
        }
    }
    sl.pending_send_vals.insert(sl.pending_send_vals.end(), values_host_or_dev, values_host_or_dev + n_rows * stride);
    sl.pending_send_meta.insert(sl.pending_send_meta.end(), m_adj.begin(), m_adj.end());
    sl.pending_send_n_active = n_active_local;
    return true;
}

bool submit_samples_device(int op_id, int slot_id,
                           const double *d_values,
                           const ml_freeze::RowMeta *d_fmeta,
                           uint64_t n_rows,
                           uint64_t n_active_local,
                           uint64_t topology_epoch,
                           const void *prod_exec_space)
{
    (void)topology_epoch;
    if(op_id < 0 || op_id >= static_cast<int>(g_ops.size()) || n_rows == 0 ||
       !d_values || !d_fmeta) {return false;}
    const SchemaOpState &op = g_ops[static_cast<size_t>(op_id)];
    if(op.deferred || slot_id < 0 || slot_id >= op.n_slots) {return false;}
    SchemaSlotState &sl = g_slots[static_cast<size_t>(op.slot_base + slot_id)];
    if(sl.quarantined || !sl.active_backing) {return false;}
    g_transport_active = true;

    const uint64_t stride = op.agreed_shape.view().sample_stride;
    const double ht_w = static_cast<double>(std::max<uint64_t>(1ULL, n_active_local)) /
                        static_cast<double>(std::max<uint64_t>(1ULL, n_rows));
    const ExecSpace &prod_exec = prod_exec_space ? *static_cast<const ExecSpace *>(prod_exec_space) : ExecSpace();

    /* Fast zero-CPU-copy device-to-device owner path: ZERO host copies, ZERO host loops! */
    if(sl.owner_rank == g_my_rank && !sl.collecting_train && !sl.stage[sl.fill_idx].host_pinned) {
        StageBuffer &sb = sl.stage[sl.fill_idx];
        if(sl.sealing || sb.fifo_count >= ML_SCHEMA_FIFO_DEPTH || sb.reserved + n_rows > sb.capacity) {
            g_stats.stage_drops += static_cast<long long>(n_rows);
            return false;
        }
        const int eidx = acquire_ring_event(sl);
        if(eidx < 0) {
            g_stats.stage_drops += static_cast<long long>(n_rows);
            return false;
        }
        const uint64_t off         = sb.reserved;
        const uint64_t freeze_cols = sb.freeze_cols;
        if(stride == 0 || freeze_cols != stride) {
            sl.ring_ev_in_use[eidx] = false;
            return false;
        }
        if(sb.reserved == 0) {
            sb.pool_rule_gen       = sl.rule_generation;
            sb.pool_sampling_epoch = sl.sampling_epoch;
            sb.pool_context_hash   = sl.active_context_hash;
        } else if(sb.pool_context_hash != sl.active_context_hash) {
            sl.ring_ev_in_use[eidx] = false;
            g_stats.stage_drops += static_cast<long long>(n_rows);
            return false;
        }
        const uint64_t n_strata  = static_cast<uint64_t>(std::max(1, op.spec.n_strata));
        const uint64_t rule_gen  = sb.pool_rule_gen;
        double *dst_vals         = sb.dev_vals.data() + off * freeze_cols;
        ml_freeze::RowMeta *dst_meta = sb.dev_fmeta.data() + off;
        try {
            Kokkos::parallel_for("ml_schema_submit_dev_meta",
                Kokkos::RangePolicy<ExecSpace>(prod_exec, 0, static_cast<int64_t>(n_rows)),
                KOKKOS_LAMBDA(const int64_t r) {
                    const uint64_t ur = static_cast<uint64_t>(r);
                    ml_freeze::RowMeta fm = d_fmeta[ur];
                    fm.route           = fm.route % n_strata;
                    fm.rule_generation = rule_gen;
                    fm.flags           = fm.flags & ml_freeze::Eligible;
                    fm.weight          = ml_scale_sample_weight(fm.weight, ht_w);
                    dst_meta[ur]       = fm;
                });
            Kokkos::parallel_for("ml_schema_submit_dev_vals",
                Kokkos::RangePolicy<ExecSpace>(prod_exec, 0, static_cast<int64_t>(n_rows * stride)),
                KOKKOS_LAMBDA(const int64_t idx) {
                    const uint64_t r = static_cast<uint64_t>(idx) / stride;
                    const uint64_t c = static_cast<uint64_t>(idx) % stride;
                    dst_vals[r * freeze_cols + c] = (c + 1ULL < stride) ? d_values[r * stride + c] : dst_meta[r].weight;
                });
        } catch(...) {
            sl.prod_stream_unconfirmed = true;
            sl.last_prod_exec          = prod_exec;
            sl.quarantined             = true;
            return false;
        }
        sl.ring_ev_exec[eidx] = prod_exec;
        if(sl.ring_ev[eidx].record(prod_exec) != 0) {
            sl.ring_ev_in_use[eidx]    = false;
            sl.prod_stream_unconfirmed = true;
            sl.last_prod_exec          = prod_exec;
            sl.quarantined             = true;
            return false;
        }
        if(sl.holdout_mode == HoldoutMode::LineageHash) {
            record_attrition_local(sl.gslot, 0LL, static_cast<long long>(n_rows));
        }
        const int tail = (sb.fifo_head + sb.fifo_count) % ML_SCHEMA_FIFO_DEPTH;
        sb.fifo[tail] = FifoEntry{off, n_rows, sb.buffer_generation, eidx, /*source_kind=*/0, -1};
        sb.fifo_count++;
        sb.reserved += n_rows;
        return true;
    }

    /* Non-owner (or collecting_train / host_pinned): async pinned D2H with ZERO foreground fence! */
    poll_dev_submit_d2h(sl, op);
    if(sl.quarantined || sl.dev_submit_busy) {return false;}
    const size_t n_dbl = static_cast<size_t>(n_rows * stride);
    if(!sl.dev_submit_ev_created ||
       n_dbl > sl.pin_dev_submit_vals.extent(0) ||
       static_cast<size_t>(n_rows) > sl.pin_dev_submit_fmeta.extent(0)) {
        return false;
    }
    sl.dev_submit_busy       = true;
    sl.dev_submit_ev_valid   = false;
    sl.dev_submit_to_collect = (sl.owner_rank == g_my_rank && sl.collecting_train);
    sl.dev_submit_from_fmeta = true;
    sl.dev_submit_n_rows     = n_rows;
    sl.dev_submit_n_active   = n_active_local;
    sl.dev_submit_ctx_hash   = sl.active_context_hash;
    sl.pending_dev_submit_meta.clear();
    try {
        Kokkos::deep_copy(prod_exec,
            Kokkos::View<double*, PinnedSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                sl.pin_dev_submit_vals.data(), n_dbl),
            Kokkos::View<const double*, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                d_values, n_dbl));
        Kokkos::deep_copy(prod_exec,
            Kokkos::View<ml_freeze::RowMeta*, PinnedSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                sl.pin_dev_submit_fmeta.data(), static_cast<size_t>(n_rows)),
            Kokkos::View<const ml_freeze::RowMeta*, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                d_fmeta, static_cast<size_t>(n_rows)));
    } catch(...) {
        sl.prod_stream_unconfirmed = true;
        sl.last_prod_exec          = prod_exec;
        sl.quarantined             = true;
        return false;
    }
    if(sl.dev_submit_ev.record(prod_exec) != 0) {
        sl.prod_stream_unconfirmed = true;
        sl.last_prod_exec          = prod_exec;
        sl.quarantined             = true;
        return false;
    }
    sl.dev_submit_ev_valid = true;
    poll_dev_submit_d2h(sl, op);
    return true;
}

bool has_transport_work(void)
{
    /* Strict O(1) fast return when no schema operator has submitted/activated async work */
    if(!g_transport_active || g_transport_retained_local || g_slots.empty()) {return false;}
    if(g_transport_init && g_n_ranks > 1 && g_sample_comm != MPI_COMM_NULL) {
        return true;
    }
    for(const auto &sl : g_slots) {
        const auto &op = g_ops[static_cast<size_t>(sl.op_id)];
        if(op.deferred) {continue;}
        if(sl.dev_submit_busy || sl.collecting_upload_pending || sl.pub_h2d_local_busy ||
           sl.pending_tb_transition || !sl.pending_send_meta.empty() || !sl.pending_eof_replies.empty() ||
           sl.recv_pool[0].in_use || sl.recv_pool[1].in_use ||
           sl.send_slot[0].in_flight || sl.send_slot[1].in_flight) {
            return true;
        }
        for(int r = 0; r < ML_SCHEMA_MAX_RETIRED_EPOCHS; r++) {
            if(sl.retired_epochs[r].active) {return true;}
        }
    }
    return false;
}

void progress_transport_and_staging(bool allow_new_staging)
{
    if(g_transport_retained_local) {return;}

    /* 1. Progress sender credit receives on dedicated g_credit_comm */
    if(g_credit_comm != MPI_COMM_NULL && g_n_ranks > 1) {
        for(size_t i = 0; i < g_sender_credit_recvs.size(); i++) {
            if(g_sender_credit_recvs[i] != MPI_REQUEST_NULL) {
                int flag = 0;
                MPI_Status st{};
                MPI_Test(&g_sender_credit_recvs[i], &flag, &st);
                if(flag) {
                    g_sender_credit_recvs[i] = MPI_REQUEST_NULL;
                    g_received_credits_total++;
                    sender_answer_credit(*g_sender_credit_msgs[i], g_sender_credit_owners[i]);
                    MPI_Irecv(g_sender_credit_msgs[i].get(), sizeof(CreditMsg), MPI_BYTE,
                              g_sender_credit_owners[i], MPI_ANY_TAG, g_credit_comm,
                              &g_sender_credit_recvs[i]);
                }
            }
        }
    }

    /* 2. Per-slot FIFO events, async device-submit D2H, pending COLLECTING_TRAIN retries, owner credits/recvs */
    for(size_t gs = 0; gs < g_slots.size(); gs++) {
        SchemaSlotState &sl = g_slots[gs];
        const SchemaOpState &op = g_ops[static_cast<size_t>(sl.op_id)];
        if(op.deferred) {continue;}

        (void)progress_slot_fifo(sl);
        progress_retired_epochs(sl);
        if(sl.pending_tb_transition) {trigger_temporal_block_transition(sl);}
        poll_local_pub_h2d(sl);
        poll_dev_submit_d2h(sl, op);

        /* Retry held minted COLLECTING_TRAIN upload (NEVER drop!) only when staging is admitted */
        if(allow_new_staging && sl.collecting_upload_pending && !sl.collecting_upload_busy && !sl.sealing) {
            const ExecSpace &ex = schema_bg_exec();
            if(enqueue_into_filling_stage(sl, sl.collecting_vals.data(), false,
                                          sl.collecting_meta.data(), sl.staged_rows_at_owner,
                                          /*source_kind=*/2, -1, ex)) {
                sl.collecting_upload_pending = false;
                sl.collecting_upload_busy    = true;
            }
        }

        if(g_sample_comm == MPI_COMM_NULL || g_n_ranks <= 1) {continue;}

        /* Complete sender data & EOF sends (draining any deferred non-blocking EOF replies) */
        for(int s = 0; s < 2; s++) {
            if(sl.send_slot[s].req != MPI_REQUEST_NULL) {
                int flag = 0;
                MPI_Test(&sl.send_slot[s].req, &flag, MPI_STATUS_IGNORE);
                if(flag) {sl.send_slot[s].req = MPI_REQUEST_NULL; sl.send_slot[s].in_flight = false;}
            }
        }
        drain_pending_eof_replies(sl);
        for(int e = 0; e < 4; e++) {
            if(sl.eof_slots[e].req != MPI_REQUEST_NULL) {
                int flag = 0;
                MPI_Test(&sl.eof_slots[e].req, &flag, MPI_STATUS_IGNORE);
                if(flag) {sl.eof_slots[e].req = MPI_REQUEST_NULL; sl.eof_slots[e].in_flight = false;}
            }
        }

        /* Owner recv_pool progress */
        if(sl.owner_rank == g_my_rank) {
            for(int p = 0; p < 2; p++) {
                OwnerRecvPool &rp = sl.recv_pool[p];
                if(!rp.in_use || rp.h2d_busy) {continue;}
                bool all_done = true;
                for(int k = 0; k < rp.n_posted; k++) {
                    if(rp.credit_reqs[static_cast<size_t>(k)] != MPI_REQUEST_NULL) {
                        int fl = 0;
                        MPI_Test(&rp.credit_reqs[static_cast<size_t>(k)], &fl, MPI_STATUS_IGNORE);
                        if(fl) {rp.credit_reqs[static_cast<size_t>(k)] = MPI_REQUEST_NULL; rp.credit_done[static_cast<size_t>(k)] = 1u;}
                        else {all_done = false;}
                    }
                    if(rp.recv_reqs[static_cast<size_t>(k)] != MPI_REQUEST_NULL) {
                        int fl = 0;
                        MPI_Test(&rp.recv_reqs[static_cast<size_t>(k)], &fl, MPI_STATUS_IGNORE);
                        if(fl) {rp.recv_reqs[static_cast<size_t>(k)] = MPI_REQUEST_NULL; rp.reply_done[static_cast<size_t>(k)] = 1u;}
                        else {all_done = false;}
                    }
                }
                if(all_done && allow_new_staging) {
                    if(!rp.credit_tags.empty()) {tag_mark_live(rp.credit_tags[0], false);}
                    if(!rp.data_tags.empty())   {tag_mark_live(rp.data_tags[0], false);}
                    owner_ingest_completed_recv_pool(sl, op, p);
                }
            }
            if(allow_new_staging) {owner_try_issue_credits(sl, op);}
        }
    }
}

/* ============================================================================
 * Snapshot-Subtract Every-Step Attrition Piggyback & Window dti_max
 * ============================================================================ */

void record_attrition_local(int gslot, long long mixed_excl_delta, long long offered_pop_delta)
{
    if(gslot < 0 || gslot >= ML_SCHEMA_MAX_SLOTS_TOTAL) {return;}
    const int base = 2 * gslot;
    if(mixed_excl_delta > 0)  {g_attr_local[base]     += mixed_excl_delta;}
    if(offered_pop_delta > 0) {g_attr_local[base + 1] += offered_pop_delta;}
}

static void apply_global_attrition_delta(const long long glob_delta[ML_SCHEMA_ATTR_WORDS])
{
    for(size_t gs = 0; gs < g_slots.size() && gs < static_cast<size_t>(ML_SCHEMA_MAX_SLOTS_TOTAL); gs++) {
        const long long d_mix = glob_delta[2 * gs];
        const long long d_off = glob_delta[2 * gs + 1];
        if(d_mix <= 0 && d_off <= 0) {continue;}
        SchemaSlotState &sl = g_slots[gs];
        /* Apply per-slot identically on ALL ranks (owner and senders) from the collective global delta
         * so LineageHash -> TemporalBlock and transport epoch advancement stay synchronized with zero
         * cross-slot contamination! */
        if(sl.holdout_mode != HoldoutMode::LineageHash) {continue;}
        sl.cum_mixed_excl  += static_cast<double>(d_mix);
        sl.cum_offered_pop += static_cast<double>(d_off);
        const double n_targ = static_cast<double>(g_ops[static_cast<size_t>(sl.op_id)].agreed_n_global_target);
        if(sl.cum_offered_pop >= n_targ && sl.cum_mixed_excl > 0.25 * sl.cum_offered_pop) {
            trigger_temporal_block_transition(sl);
        }
    }
}

void attrition_snapshot_non_hermite(long long out_delta[ML_SCHEMA_ATTR_WORDS])
{
    for(int w = 0; w < ML_SCHEMA_ATTR_WORDS; w++) {
        g_attr_snap_nh[w] = g_attr_local[w];
        out_delta[w]      = g_attr_snap_nh[w];
    }
}

void attrition_commit_non_hermite(const long long glob_delta[ML_SCHEMA_ATTR_WORDS])
{
    apply_global_attrition_delta(glob_delta);
    for(int w = 0; w < ML_SCHEMA_ATTR_WORDS; w++) {
        g_attr_local[w]   -= g_attr_snap_nh[w];
        g_attr_snap_nh[w]  = 0;
    }
}

void attrition_snapshot_hermite(long long out_delta[ML_SCHEMA_ATTR_WORDS])
{
    for(int w = 0; w < ML_SCHEMA_ATTR_WORDS; w++) {
        g_attr_snap_herm[w] = g_attr_local[w];
        out_delta[w]        = g_attr_snap_herm[w];
    }
}

void attrition_stash_hermite(const long long glob_delta[ML_SCHEMA_ATTR_WORDS])
{
    /* Overwrite on repair retry; consumed once at the next step boundary */
    for(int w = 0; w < ML_SCHEMA_ATTR_WORDS; w++) {
        g_attr_pend_herm[w] = glob_delta[w];
    }
    g_attr_herm_valid = true;
}

void attrition_consume_hermite(void)
{
    if(!g_attr_herm_valid) {return;}
    apply_global_attrition_delta(g_attr_pend_herm);
    for(int w = 0; w < ML_SCHEMA_ATTR_WORDS; w++) {
        g_attr_local[w]     -= g_attr_snap_herm[w];
        g_attr_snap_herm[w]  = 0;
        g_attr_pend_herm[w]  = 0;
    }
    g_attr_herm_valid = false;
}

void note_step_timebin(int highest_occupied_timebin, uint64_t cur_ti_current, double cur_time)
{
    const uint64_t dti_now = (highest_occupied_timebin >= 1 && highest_occupied_timebin < 62)
                           ? (1ULL << highest_occupied_timebin) : 0ULL;
    for(auto &sl : g_slots) {
        sl.last_highest_bin = highest_occupied_timebin;
        sl.last_ti_current  = cur_ti_current;
        sl.last_sim_time    = cur_time;
        if(dti_now > sl.window_dti_max) {sl.window_dti_max = dti_now;}
    }
}

/* ============================================================================
 * ONE-DAG Multi-Pass FREEZE -> TRAIN -> VALIDATE -> PUBLISH Integration
 * ============================================================================ */

void set_slot_output_gates(int op_id, int slot_id,
                           const OutputGateSpec *gates,
                           size_t n_out)
{
    if(op_id < 0 || op_id >= static_cast<int>(g_ops.size())) {return;}
    const auto &op = g_ops[static_cast<size_t>(op_id)];
    if(op.deferred || slot_id < 0 || slot_id >= op.n_slots) {return;}
    SchemaSlotState &sl = g_slots[static_cast<size_t>(op.slot_base + slot_id)];
    const size_t d_out = static_cast<size_t>(target_output_count(op.agreed_shape.view()));
    const size_t n_use = gates ? std::min(d_out, n_out) : 0u;
    OutputGateSpec def{};
    def.scale    = 1.0;
    def.tol_rms  = op.spec.gate_tol_med;
    def.tol_bias = 0.50 * op.spec.gate_tol_med;
    def.tol_max  = op.spec.gate_tol_max;
    sl.slot_out_gates.assign(d_out, def);
    for(size_t o = 0; o < n_use; o++) {
        sl.slot_out_gates[o] = gates[o];
    }
    const uint64_t new_policy_hash = compute_validation_policy_hash(op, sl);
    if(sl.active_pub_idx >= 0 && sl.published_policy_hash != new_policy_hash) {
        /* Revoke stale deployment authority immediately while leaving active ring-slot
         * refcounts to drain safely and preserving sl.work_* for warm-start retraining. */
        sl.active_pub_idx        = -1;
        sl.published_gen         = 0;
        sl.published_cert_mask   = 0;
        sl.published_policy_hash = 0;
    }
}

void set_slot_encoding_context(int op_id, int slot_id, uint64_t context_hash)
{
    if(op_id < 0 || op_id >= static_cast<int>(g_ops.size()) || context_hash == 0ULL) {return;}
    const auto &op = g_ops[static_cast<size_t>(op_id)];
    if(op.deferred || slot_id < 0 || slot_id >= op.n_slots) {return;}
    g_transport_active = true;
    SchemaSlotState &sl = g_slots[static_cast<size_t>(op.slot_base + slot_id)];
    if(sl.active_context_hash != context_hash) {
        sl.active_context_hash = context_hash;
        sl.rule_generation++;
        /* Invalidate ALL queued/retained samples encoded under the prior normalization frame */
        sl.active_ab      = -1;
        sl.active_ab_rows = 0;
        sl.pending_send_vals.clear();
        sl.pending_send_meta.clear();
        if(!sl.collecting_upload_busy) {
            sl.collecting_vals.clear();
            sl.collecting_meta.clear();
            sl.staged_rows_at_owner      = 0;
            sl.collecting_upload_pending = false;
        }
        StageBuffer &fb = sl.stage[sl.fill_idx];
        (void)progress_slot_fifo(sl);
        if(fb.reserved == fb.committed_rows) {
            fb.reserved            = 0;
            fb.committed_rows      = 0;
            fb.buffer_generation++;
            fb.source_generation++;
            fb.pool_rule_gen       = sl.rule_generation;
            fb.pool_sampling_epoch = sl.sampling_epoch;
            fb.pool_context_hash   = context_hash;
        }
    }
}

bool trigger_freeze_attempt(int op_id, int slot_id, int total_train_steps,
                            uint64_t topology_epoch, bool warm_start,
                            uint64_t custom_req_tok)
{
    if(op_id < 0 || op_id >= static_cast<int>(g_ops.size())) {return false;}
    const auto &op = g_ops[static_cast<size_t>(op_id)];
    if(op.deferred || slot_id < 0 || slot_id >= op.n_slots) {return false;}
    SchemaSlotState &sl = g_slots[static_cast<size_t>(op.slot_base + slot_id)];
    if(sl.owner_rank != g_my_rank || sl.quarantined || sl.dag_active) {return false;}
    if(sl.train_cancel_pending || sl.train_ev_pending) {return false;} /* Retain submitted bank/event until retired */
    if(sl.collecting_train) {return false;} /* Wait until COLLECTING_TRAIN mints split_tick */

    uint64_t tok = (custom_req_tok != 0ULL) ? custom_req_tok : ml_engine_alloc_request_token();
    if(custom_req_tok != 0ULL) {
        if(tok <= sl.last_committed_req_tok) {return false;}
    } else if(tok <= sl.last_committed_req_tok) {
        tok = sl.last_committed_req_tok + 1ULL;
    }

    sl.dag_active         = true;
    sl.dag_stage          = ML_DAG_FREEZE;
    sl.freeze_sub         = FreezeSubstate::Begin;
    sl.active_request_tok = tok;
    sl.active_topology_ep = topology_epoch;
    sl.active_warm_start        = warm_start;
    sl.train_steps_total        = std::max(1, total_train_steps);
    sl.train_steps_done         = 0;
    sl.pending_train_steps      = 0;
    sl.pending_work_adam_step   = 0;
    sl.freeze_wait_remote_polls = 0;
    sl.credit_backoff_calls     = 1u;
    sl.credit_skip_rem          = 0u;
    sl.freeze_ev_pending = sl.split_ev_pending = sl.train_ev_pending = sl.val_ev_pending = sl.pub_ev_pending = false;
    sl.last_freeze_was_split = false;
    return true;
}

bool slot_has_pending_work(int op_id, int slot_id)
{
    if(op_id < 0 || op_id >= static_cast<int>(g_ops.size())) {return false;}
    const auto &op = g_ops[static_cast<size_t>(op_id)];
    if(op.deferred || slot_id < 0 || slot_id >= op.n_slots) {return false;}
    const SchemaSlotState &sl = g_slots[static_cast<size_t>(op.slot_base + slot_id)];
    return sl.dag_active || sl.has_staged_cand || sl.pub_h2d_semantic_pending ||
           sl.train_cancel_pending || sl.train_ev_pending;
}

void cancel_slot_attempt(int op_id, int slot_id)
{
    if(op_id < 0 || op_id >= static_cast<int>(g_ops.size())) {return;}
    const auto &op = g_ops[static_cast<size_t>(op_id)];
    if(slot_id < 0 || slot_id >= op.n_slots) {return;}
    SchemaSlotState &sl = g_slots[static_cast<size_t>(op.slot_base + slot_id)];
    sl.dag_active      = false;
    sl.dag_stage       = -1;
    sl.freeze_sub      = FreezeSubstate::Idle;
    sl.has_staged_cand          = false;
    sl.sealing                  = false;
    sl.freeze_wait_remote_polls = 0;
    sl.freeze_ev_pending = sl.split_ev_pending = sl.val_ev_pending = sl.pub_ev_pending = false;
    if(sl.train_ev_pending) {
        /* Semantic cancel while a GPU train chunk is already submitted: retain the event and
         * pending optimizer receipt so poll_inflight() reconciles slay.work atomically on completion
         * without a foreground synchronize. */
        sl.train_cancel_pending = true;
    } else {
        sl.pending_train_steps    = 0;
        sl.pending_work_adam_step = 0;
        sl.train_cancel_pending   = false;
    }
    sl.last_freeze_was_split  = false;
}

bool get_slot_published_info(int op_id, int slot_id,
                             uint64_t &out_gen, uint64_t &out_cert_mask, uint64_t &out_req_tok,
                             uint64_t *out_ctx_hash)
{
    out_gen = 0ULL; out_cert_mask = 0ULL; out_req_tok = 0ULL;
    if(out_ctx_hash) {*out_ctx_hash = 0ULL;}
    if(op_id < 0 || op_id >= static_cast<int>(g_ops.size())) {return false;}
    const auto &op = g_ops[static_cast<size_t>(op_id)];
    if(op.deferred || slot_id < 0 || slot_id >= op.n_slots) {return false;}
    const SchemaSlotState &sl = g_slots[static_cast<size_t>(op.slot_base + slot_id)];
    if(sl.active_pub_idx < 0 || sl.active_pub_idx >= ML_SCHEMA_PUBLISHED_RING ||
       !sl.published[sl.active_pub_idx].occupied) {return false;}
    out_gen       = sl.published_gen;
    out_cert_mask = sl.published_cert_mask;
    out_req_tok   = sl.last_committed_req_tok;
    if(out_ctx_hash) {*out_ctx_hash = sl.published_ctx_hash;}
    return true;
}

uint64_t max_committed_request_token(void)
{
    uint64_t mx = 0ULL;
    for(const auto &sl : g_slots) {
        if(sl.last_committed_req_tok > mx) {mx = sl.last_committed_req_tok;}
    }
    if(g_has_staged_v3 && g_v3_manifest_verified) {
        for(const auto &env : g_staged_v3_records) {
            if(env.format == ml_schema::RecordFormat::Canonical && env.canonical.last_request > mx) {
                mx = env.canonical.last_request;
            }
        }
    }
    return mx;
}

bool has_runnable_work(void)
{
    for(const auto &sl : g_slots) {
        if(sl.dag_active && !sl.quarantined) {return true;}
    }
    return false;
}

bool any_slot_quarantined(void)
{
    for(const auto &sl : g_slots) {
        if(sl.quarantined) {return true;}
    }
    return false;
}

void mark_slot_quarantined(int gslot)
{
    if(gslot >= 0 && gslot < static_cast<int>(g_slots.size())) {
        g_slots[static_cast<size_t>(gslot)].quarantined = true;
    }
}

bool quarantine_recovery_ready(bool bg_stream_idle)
{
    if(!bg_stream_idle) {return false;}
    for(auto &sl : g_slots) {
        progress_retired_epochs(sl);
        if(sl.prod_stream_unconfirmed && !exec_space_is_idle(sl.last_prod_exec)) {return false;}
        for(int e = 0; e < ML_SCHEMA_RING_EVENTS_PER_SLOT; e++) {
            if(sl.ring_ev_in_use[e] && sl.ring_ev_created[e]) {
                if(sl.ring_ev[e].query() != GIZMO_GPU_EVENT_COMPLETE) {return false;}
            }
        }
        if((sl.freeze_ev_pending || sl.split_ev_pending) && sl.freeze_ev_created &&
           sl.freeze_ev.query() != GIZMO_GPU_EVENT_COMPLETE) {return false;}
        if((sl.train_ev_pending || sl.val_ev_pending) && sl.dag_ev_created &&
           sl.dag_ev.query() != GIZMO_GPU_EVENT_COMPLETE) {return false;}
        if(sl.pub_ev_pending && sl.pub_ev_created &&
           sl.pub_ev.query() != GIZMO_GPU_EVENT_COMPLETE) {return false;}
        if(sl.pub_h2d_local_busy && !sl.pub_h2d_local_ev_err && sl.pub_h2d_ev_created && sl.pub_h2d_ev_valid &&
           sl.pub_h2d_ev.query() != GIZMO_GPU_EVENT_COMPLETE) {return false;}
        if(sl.dev_submit_busy) {
            if(sl.dev_submit_ev_created && sl.dev_submit_ev_valid) {
                if(sl.dev_submit_ev.query() != GIZMO_GPU_EVENT_COMPLETE) {return false;}
            } else if(!sl.prod_stream_unconfirmed) {
                return false;
            }
        }
        if(sl.quarantined) {
            /* Unconditionally require retirement-table headroom so retire_epoch_transport()
             * succeeds during quarantine_recover_complete without bouncing out and back in! */
            bool has_retire_slot = false;
            for(int r = 0; r < ML_SCHEMA_MAX_RETIRED_EPOCHS; r++) {
                if(!sl.retired_epochs[r].active) {has_retire_slot = true; break;}
            }
            if(!has_retire_slot) {return false;}
        }
    }
    return true;
}

void quarantine_recover_complete(void)
{
    for(auto &sl : g_slots) {
        if(!sl.quarantined) {continue;}
        /* Retire ALL outstanding MPI requests/buffers and bump cur_epoch_tag BEFORE clearing pools! */
        if(!retire_epoch_transport(sl)) {
            continue; /* retirement table full: keep quarantined until retired epochs drain */
        }
        for(int b = 0; b < 2; b++) {
            sl.stage[b].fifo_head      = 0;
            sl.stage[b].fifo_count     = 0;
            sl.stage[b].reserved       = 0;
            sl.stage[b].committed_rows = 0;
            sl.stage[b].buffer_generation++;
        }
        for(int e = 0; e < ML_SCHEMA_RING_EVENTS_PER_SLOT; e++) {
            sl.ring_ev_in_use[e] = false;
        }
        sl.collecting_upload_busy    = false;
        sl.collecting_upload_pending = false;
        sl.sealing                   = false;
        sl.quarantined               = false;
        sl.dag_active                = false;
        sl.dag_stage                 = -1;
        sl.freeze_wait_remote_polls  = 0;
        sl.freeze_sub                = FreezeSubstate::Idle;
        if(sl.train_ev_pending || sl.train_cancel_pending || sl.work_bank_uncertain) {
            /* Stream was drained by quarantine recovery, so a faulted/cancelled train commit
             * may have partially updated slay.work: invalidate work bank cleanly so the next
             * attempt cold-starts rather than reusing mismatched Adam state. */
            sl.keep_adam              = false;
            sl.dev_work_ready         = false;
            sl.work_adam_step         = 0;
        }
        sl.work_bank_uncertain    = false;
        sl.train_cancel_pending   = false;
        sl.pending_train_steps    = 0;
        sl.pending_work_adam_step = 0;
        sl.freeze_ev_pending = sl.split_ev_pending = sl.train_ev_pending = sl.val_ev_pending = sl.pub_ev_pending = false;
        sl.last_freeze_was_split = false;
        sl.pub_h2d_local_busy = false;
        sl.pub_h2d_ev_valid   = false;
        sl.pub_h2d_dst_idx    = -1;
        if(sl.pub_h2d_semantic_pending) {
            /* NEVER clear globally agreed pub_h2d_semantic_pending locally on one rank (would cause
             * MPI_Allreduce vs MPI_Bcast mismatch at the next collective publish!). Mark local_ev_err
             * so Step A reports loc_h2d=-1 and rejects cleanly on ALL ranks together. */
            sl.pub_h2d_local_ev_err = true;
        } else {
            sl.pub_h2d_local_ev_err = false;
            sl.pending_pub_idx      = -1;
        }
        sl.dev_submit_busy = sl.dev_submit_ev_valid = false;
        sl.prod_stream_unconfirmed = false;
        sl.pending_dev_submit_meta.clear();
        sl.active_ab                 = -1;
        sl.active_ab_rows            = 0;
        /* Defer freeze workspace re-prepare asynchronously to next FREEZE begin on bg_exec (zero fence!) */
        sl.freeze_ws_needs_reprep    = true;
    }
}

static void abort_slot_attempt(SchemaSlotState &sl, bool count_freeze_fail)
{
    sl.dag_active = false;
    sl.dag_stage  = -1;
    sl.freeze_sub = FreezeSubstate::Idle;
    sl.pending_train_steps    = 0;
    sl.pending_work_adam_step = 0;
    sl.freeze_ev_pending = sl.split_ev_pending = sl.train_ev_pending = sl.val_ev_pending = sl.pub_ev_pending = false;
    sl.last_freeze_was_split = false;
    if(count_freeze_fail) {g_stats.freeze_attempts_fail++;}
    maybe_advance_split_tick_after_attempt(sl);
}

static void finalize_freeze_adopt_host(SchemaSlotState &sl, const SchemaOpState &op)
{
    const ml_freeze::Completion comp = sl.active_backing->pin_completion(0);
    sl.h_completion = comp;
    const auto &exp_id = sl.freeze_submission.expected.identity;
    const bool id_ok   = same_attempt_identity(comp.identity, exp_id);
    const bool cnt_ok  = (comp.selected > 0ULL && comp.train > 0ULL && comp.holdout > 0ULL &&
                          comp.train + comp.holdout == comp.selected &&
                          comp.selected <= op.agreed_n_global_target);
    const bool adopted = (id_ok && comp.sealed && comp.complete != 0u &&
                          !comp.cancelled && comp.faults == 0u && cnt_ok);
    if(!adopted) {
        abort_slot_attempt(sl, true);
        return;
    }
    sl.active_ab      = sl.freeze_dst_ab;
    sl.active_ab_rows = comp.selected;
    sl.active_ab_rule = sl.freeze_submission.expected.rule;
    sl.freeze_sub     = FreezeSubstate::SplitTH;
}

static void finalize_freeze_split_host(SchemaSlotState &sl)
{
    const SplitTHReceipt rcpt = sl.active_backing->pin_split_rcpt(0);
    sl.n_train = rcpt.n_train;
    sl.n_hold  = rcpt.n_hold;
    for(int s = 0; s < ML_SCHEMA_MAX_STRATA; s++) {
        sl.stratum_train_cnt[s]   = rcpt.stratum_train_cnt[s];
        sl.stratum_holdout_cnt[s] = rcpt.stratum_hold_cnt[s];
    }
    sl.freeze_sub = FreezeSubstate::Idle;
    if(rcpt.bad_wt != 0u || !(rcpt.w_sum > 0.0) || !std::isfinite(rcpt.w_sum) ||
       sl.n_train == 0ULL || sl.n_hold == 0ULL) {
        abort_slot_attempt(sl, true);
        return;
    }
    g_stats.freeze_attempts_ok++;
    sl.dag_stage = ML_DAG_TRAIN_QUANTUM;
}

static void finalize_train_chunk_host(SchemaSlotState &sl)
{
    if(sl.active_backing->pin_train_fault(0) != 0u) {
        sl.pending_train_steps    = 0;
        sl.pending_work_adam_step = sl.work_adam_step;
        abort_slot_attempt(sl, false);
        return;
    }
    sl.train_steps_done       += sl.pending_train_steps;
    g_stats.train_steps_done  += sl.pending_train_steps;
    sl.work_adam_step          = sl.pending_work_adam_step;
    sl.keep_adam               = true;
    sl.dev_work_ready          = true;
    sl.pending_train_steps     = 0;
    if(sl.train_steps_done >= sl.train_steps_total) {
        sl.dag_stage = ML_DAG_VALIDATE;
    }
}

static void finalize_validate_host(SchemaSlotState &sl)
{
    const ValidationReceipt vr = sl.active_backing->pin_val_rcpt(0);
    for(int s = 0; s < ML_SCHEMA_MAX_STRATA; s++) {
        sl.stratum_holdout_cnt[s] = vr.stratum_hold_cnt[s];
        g_stats.strata_holdout[s] = static_cast<long long>(vr.stratum_hold_cnt[s]);
    }
    sl.certified_strata_mask = vr.cert_mask;
    if(vr.ok != 0u) {
        g_stats.val_attempts_pass++;
        if(g_val_pass_log_cnt < 8) {
            g_val_pass_log_cnt++;
            int n_ge8 = 0;
            for(int s = 0; s < ML_SCHEMA_MAX_STRATA; s++) {
                if(vr.stratum_hold_cnt[s] >= static_cast<uint64_t>(ML_SCHEMA_MIN_HOLDOUT_STRATUM)) {n_ge8++;}
            }
            const uint64_t n_hold_used = std::min<uint64_t>(sl.n_hold, sl.active_backing->layout.spec.holdout_rows);
            std::printf("ML_ENGINE_SCHEMA val_pass: rank=%d op=%d slot=%d n_hold=%llu n_ge8=%d cm=0x%llx "
                        "first_uncert(st=%u c=%u k=%u v=%.4g lim=%.4g) med=%.4g p95=%.4g\n",
                        g_my_rank, sl.op_id, sl.slot_id,
                        static_cast<unsigned long long>(n_hold_used), n_ge8,
                        static_cast<unsigned long long>(vr.cert_mask),
                        vr.fail_stratum, vr.fail_comp, vr.fail_kind,
                        vr.fail_val, vr.fail_lim, vr.stats.median, vr.stats.p95);
            std::fflush(stdout);
        }
        sl.dag_stage = ML_DAG_PUBLISH;
    } else {
        g_stats.val_attempts_fail++;
        if(g_val_fail_log_cnt < 8) {
            g_val_fail_log_cnt++;
            const uint64_t n_hold_used = std::min<uint64_t>(sl.n_hold, sl.active_backing->layout.spec.holdout_rows);
            std::printf("ML_ENGINE_SCHEMA val_fail: rank=%d op=%d slot=%d n_hold=%llu cm=0x%llx "
                        "st=%u c=%u k=%u v=%.4g lim=%.4g med=%.4g p95=%.4g\n",
                        g_my_rank, sl.op_id, sl.slot_id,
                        static_cast<unsigned long long>(n_hold_used),
                        static_cast<unsigned long long>(vr.cert_mask),
                        vr.fail_stratum, vr.fail_comp, vr.fail_kind,
                        vr.fail_val, vr.fail_lim, vr.stats.median, vr.stats.p95);
            std::fflush(stdout);
        }
        abort_slot_attempt(sl, false);
    }
}

static void finalize_publish_host(SchemaSlotState &sl, const SchemaOpState &op)
{
    const bool ok = publish_stage_finalize_host(sl, op);
    sl.dag_active = false;
    sl.dag_stage  = -1;
    if(!ok) {g_stats.pub_rejected++;}
    maybe_advance_split_tick_after_attempt(sl);
}

bool poll_inflight(bool bg_stream_idle)
{
    progress_transport_and_staging(false);
    if(!bg_stream_idle) {return false;}
    bool harvested = false;
    for(size_t gs = 0; gs < g_slots.size(); gs++) {
        SchemaSlotState &sl = g_slots[gs];
        if(sl.quarantined || !sl.active_backing) {continue;}
        if(!sl.dag_active) {
            /* Drain and atomically reconcile a cancelled in-flight train chunk before allowing reuse. */
            if(sl.train_cancel_pending && sl.train_ev_pending) {
                const int st = sl.dag_ev.query();
                if(st == GIZMO_GPU_EVENT_COMPLETE) {
                    sl.train_ev_pending     = false;
                    sl.train_cancel_pending = false;
                    if(sl.active_backing->pin_train_fault(0) == 0u) {
                        sl.work_adam_step         = sl.pending_work_adam_step;
                        sl.keep_adam              = true;
                        sl.dev_work_ready         = true;
                        g_stats.train_steps_done += sl.pending_train_steps;
                    }
                    sl.pending_train_steps    = 0;
                    sl.pending_work_adam_step = sl.work_adam_step;
                    harvested = true;
                } else if(st == GIZMO_GPU_EVENT_ERROR) {
                    sl.train_ev_pending       = false;
                    sl.train_cancel_pending   = false;
                    sl.pending_train_steps    = 0;
                    sl.pending_work_adam_step = sl.work_adam_step;
                    sl.work_bank_uncertain    = true;
                    sl.quarantined            = true;
                    harvested = true;
                }
            }
            continue;
        }
        const SchemaOpState &op = g_ops[static_cast<size_t>(sl.op_id)];
        if(op.deferred) {continue;}
        if(sl.dag_stage == ML_DAG_FREEZE && sl.freeze_sub == FreezeSubstate::Adopt && sl.freeze_ev_pending) {
            const int st = sl.freeze_ev.query();
            if(st == GIZMO_GPU_EVENT_COMPLETE) {
                sl.freeze_ev_pending = false;
                finalize_freeze_adopt_host(sl, op);
                harvested = true;
            } else if(st == GIZMO_GPU_EVENT_ERROR) {
                sl.freeze_ev_pending = false;
                sl.quarantined = true;
                harvested = true;
            }
        } else if(sl.dag_stage == ML_DAG_FREEZE && sl.freeze_sub == FreezeSubstate::SplitTH && sl.split_ev_pending) {
            const int st = sl.freeze_ev.query();
            if(st == GIZMO_GPU_EVENT_COMPLETE) {
                sl.split_ev_pending = false;
                finalize_freeze_split_host(sl);
                harvested = true;
            } else if(st == GIZMO_GPU_EVENT_ERROR) {
                sl.split_ev_pending = false;
                sl.quarantined = true;
                harvested = true;
            }
        } else if(sl.dag_stage == ML_DAG_TRAIN_QUANTUM && sl.train_ev_pending) {
            const int st = sl.dag_ev.query();
            if(st == GIZMO_GPU_EVENT_COMPLETE) {
                sl.train_ev_pending = false;
                finalize_train_chunk_host(sl);
                harvested = true;
            } else if(st == GIZMO_GPU_EVENT_ERROR) {
                sl.train_ev_pending    = false;
                sl.work_bank_uncertain = true;
                sl.quarantined         = true;
                harvested = true;
            }
        } else if(sl.dag_stage == ML_DAG_VALIDATE && sl.val_ev_pending) {
            const int st = sl.dag_ev.query();
            if(st == GIZMO_GPU_EVENT_COMPLETE) {
                sl.val_ev_pending = false;
                finalize_validate_host(sl);
                harvested = true;
            } else if(st == GIZMO_GPU_EVENT_ERROR) {
                sl.val_ev_pending = false;
                sl.quarantined = true;
                harvested = true;
            }
        } else if(sl.dag_stage == ML_DAG_PUBLISH && sl.pub_ev_pending) {
            const int st = sl.pub_ev.query();
            if(st == GIZMO_GPU_EVENT_COMPLETE) {
                sl.pub_ev_pending = false;
                finalize_publish_host(sl, op);
                harvested = true;
            } else if(st == GIZMO_GPU_EVENT_ERROR) {
                sl.pub_ev_pending = false;
                sl.quarantined = true;
                harvested = true;
            }
        }
    }
    return harvested;
}

SchemaDispatchCandidate eval_best_candidate(bool check_budget, double q_budget_ms, double q_hard_ms,
                                            bool long_idle_host_phase)
{
    SchemaDispatchCandidate best{};
    for(size_t gs = 0; gs < g_slots.size(); gs++) {
        SchemaSlotState &sl = g_slots[gs];
        if(!sl.dag_active || sl.quarantined) {continue;}
        const SchemaOpState &op = g_ops[static_cast<size_t>(sl.op_id)];
        if(op.deferred) {continue;}
        const int stg = (sl.dag_stage >= 0 && sl.dag_stage < 4) ? sl.dag_stage : 0;
        /* Completion-first priority scheduling on the shared Engine 1 priority scale: strongly
         * prefer finishing PUBLISH -> VALIDATE -> active high-priority TRAIN so the highest-ROI
         * operators (cooling, neural potential) publish early instead of splitting steps N-ways,
         * while keeping unbounded 0.02*age aging so lower-priority operators never starve. */
        const double prog_bonus = (stg == ML_DAG_PUBLISH) ? 2.5
                                : (stg == ML_DAG_VALIDATE) ? 1.8
                                : (stg == ML_DAG_TRAIN_QUANTUM && sl.train_steps_total > 0)
                                    ? (1.0 + 1.0 * static_cast<double>(sl.train_steps_done) /
                                                   static_cast<double>(sl.train_steps_total))
                                    : 0.0;
        const double age_bonus = 0.02 * static_cast<double>(sl.age_dispatches);
        const double score     = op.spec.priority + prog_bonus + age_bonus;
        double est = sl.est_stage_ms[stg];
        int q_steps = 1;
        bool can = true;
        if(stg == ML_DAG_TRAIN_QUANTUM) {
            const int rem = std::max(1, sl.train_steps_total - sl.train_steps_done);
            if(check_budget) {
                /* Keep single-dispatch GPU training bursts <= 2 ms on short phases (preventing SM/HBM
                 * contention with GPU treebuild/hydro), scaling proportionally up to 32 ms (<= 70% of
                 * conservative p10-derived q_budget_ms, <= 256 steps) ONLY inside verified host-only
                 * phases (DOMAIN / TREEBUILD with q_budget_ms >= 8 ms) so multi-tick windows pack
                 * cleanly without leaving long un-preemptible kernels running into device syncs. */
                const bool allow_long_burst = long_idle_host_phase && sl.train_lat_measured && (q_budget_ms >= 8.00);
                const double kMaxSchemaSingleLaunchMs =
                    allow_long_burst ? std::min(32.00, 0.70 * q_budget_ms) : 2.00;
                const double eff_budget_ms = std::min(q_budget_ms, kMaxSchemaSingleLaunchMs);
                const double eff_hard_ms   = std::min(q_hard_ms,   kMaxSchemaSingleLaunchMs);
                const double per_step = std::max(0.02, sl.est_stage_ms[ML_DAG_TRAIN_QUANTUM]);
                int fit = (eff_budget_ms > 0.0) ? static_cast<int>(std::floor(eff_budget_ms / per_step)) : 0;
                if(fit < 1 && per_step <= eff_hard_ms) {fit = 1;}
                if(fit < 1) {
                    can = false;
                    if(eff_hard_ms >= 2.00 && per_step > eff_hard_ms && ++sl.cost_refusals >= 64) {
                        sl.est_stage_ms[ML_DAG_TRAIN_QUANTUM] =
                            std::max(0.50, 0.5 * sl.est_stage_ms[ML_DAG_TRAIN_QUANTUM]);
                        sl.train_lat_measured = false;
                        sl.cost_refusals = 0;
                    }
                } else {
                    const int max_q = sl.train_lat_measured ? (allow_long_burst ? 256 : 64) : 1;
                    q_steps = std::min(rem, std::min(fit, max_q));
                    est     = per_step * static_cast<double>(q_steps);
                }
            } else {
                /* Unbudgeted / CPU-bounded EXPLICIT path keeps the 4-step bound (Law 2 CPU safety). */
                q_steps = std::min(rem, 4);
                est     = sl.est_stage_ms[ML_DAG_TRAIN_QUANTUM] * static_cast<double>(q_steps);
            }
        } else if(stg == ML_DAG_FREEZE && sl.freeze_sub == FreezeSubstate::EnqueuePass) {
            const int host_cap = std::max(1, sl.freeze_batch_size);
            if(check_budget) {
                const double kMaxFreezeLaunchMs =
                    (long_idle_host_phase && sl.freeze_lat_measured && q_budget_ms >= 8.00)
                    ? std::min(32.00, 0.45 * q_budget_ms) : 2.00;
                const double eff_budget_ms = std::min(q_budget_ms, kMaxFreezeLaunchMs);
                const double eff_hard_ms   = std::min(q_hard_ms,   kMaxFreezeLaunchMs);
                const double per_pass = std::max(0.01, sl.est_stage_ms[ML_DAG_FREEZE]);
                int fit = (eff_budget_ms > 0.0) ? static_cast<int>(std::floor(eff_budget_ms / per_pass)) : 0;
                if(fit < 1 && per_pass <= eff_hard_ms) {fit = 1;}
                if(fit < 1) {
                    can = false;
                    if(eff_hard_ms >= 1.00 && per_pass > eff_hard_ms && ++sl.cost_refusals >= 64) {
                        sl.est_stage_ms[ML_DAG_FREEZE] =
                            std::max(0.05, 0.5 * sl.est_stage_ms[ML_DAG_FREEZE]);
                        sl.freeze_lat_measured = false;
                        sl.cost_refusals = 0;
                    }
                } else {
                    const int max_q = sl.freeze_lat_measured ? host_cap : 1;
                    q_steps = std::min(fit, max_q);
                    est     = per_pass * static_cast<double>(q_steps);
                }
            } else {
                q_steps = host_cap;
                est     = std::max(0.01, sl.est_stage_ms[ML_DAG_FREEZE]) * static_cast<double>(q_steps);
            }
        } else if(stg == ML_DAG_FREEZE) {
            if(sl.freeze_sub == FreezeSubstate::SplitTH) {
                const auto sv_split = op.agreed_shape.view();
                const bool has_mar  = (sv_split.layers.count > 0 &&
                                       sv_split.layers.data[0].spec.kind == ml_schema::LayerKind::MultiAsinhRadial);
                est = sl.split_lat_measured ? std::max(0.15, sl.est_split_ms) : (has_mar ? 0.50 : 0.15);
            } else {
                est = 0.15;
            }
            if(check_budget && est > q_hard_ms) {
                can = false;
                if(sl.freeze_sub == FreezeSubstate::SplitTH && sl.split_lat_measured &&
                   q_hard_ms >= 1.00 && ++sl.cost_refusals >= 64) {
                    sl.est_split_ms        = std::max(0.15, 0.5 * sl.est_split_ms);
                    sl.split_lat_discounted = true;
                    sl.cost_refusals       = 0;
                }
            }
        } else if(check_budget && est > q_hard_ms) {
            can = false;
            if(q_hard_ms >= 1.00 && ++sl.cost_refusals >= 64) {
                sl.est_stage_ms[stg] = std::max(0.25, 0.5 * sl.est_stage_ms[stg]);
                sl.cost_refusals = 0;
            }
        }
        best.ready = true;
        if(can && (!best.can_launch || score > best.score)) {
            best.can_launch = true;
            best.gslot      = static_cast<int>(gs);
            best.stage      = stg;
            best.q_steps    = q_steps;
            best.score      = score;
            best.est_ms     = est;
        }
    }
    return best;
}

void age_ready_slots(void)
{
    for(auto &sl : g_slots) {
        if(sl.dag_active && !sl.quarantined && !g_ops[static_cast<size_t>(sl.op_id)].deferred) {
            sl.age_dispatches++;
        }
    }
}

void report_quantum_latency_ms(int gslot, int stage, int steps_done, double gpu_ms)
{
    if(gslot < 0 || gslot >= static_cast<int>(g_slots.size())) {return;}
    if(stage < 0 || stage >= 4 || !(gpu_ms > 0.0) || !std::isfinite(gpu_ms)) {return;}
    SchemaSlotState &sl = g_slots[static_cast<size_t>(gslot)];
    if(stage == ML_DAG_FREEZE && steps_done <= 0) {
        if(sl.last_freeze_was_split) {
            const double meas_ms = std::max(0.15, gpu_ms);
            sl.est_split_ms = (sl.split_lat_measured && !sl.split_lat_discounted)
                            ? (0.70 * sl.est_split_ms + 0.30 * meas_ms)
                            : meas_ms;
            sl.split_lat_measured   = true;
            sl.split_lat_discounted = false;
            sl.last_freeze_was_split = false;
        }
        sl.cost_refusals = 0;
        return;
    }
    const double unit_ms = ((stage == ML_DAG_TRAIN_QUANTUM || stage == ML_DAG_FREEZE) && steps_done > 0)
                         ? (gpu_ms / static_cast<double>(steps_done))
                         : gpu_ms;
    if(stage == ML_DAG_TRAIN_QUANTUM && !sl.train_lat_measured) {
        sl.est_stage_ms[stage] = std::max(0.01, unit_ms);
        sl.train_lat_measured  = true;
    } else if(stage == ML_DAG_FREEZE && !sl.freeze_lat_measured) {
        sl.est_stage_ms[stage] = std::max(0.01, unit_ms);
        sl.freeze_lat_measured = true;
    } else {
        sl.est_stage_ms[stage] = 0.70 * sl.est_stage_ms[stage] + 0.30 * std::max(0.01, unit_ms);
    }
    sl.cost_refusals = 0;
}

bool dispatch_one_quantum(int target_gslot, int max_train_steps, bool sync_now,
                          void *bg_exec_ptr, GizmoGpuEvent *start_ev, GizmoGpuEvent *end_ev,
                          bool &out_entered_quarantine, int &out_quar_gslot, int &out_quar_stage,
                          int *out_dispatched_stage, int *out_dispatched_steps)
{
    out_entered_quarantine = false;
    out_quar_gslot = -1;
    out_quar_stage = -1;
    if(out_dispatched_stage) {*out_dispatched_stage = -1;}
    if(out_dispatched_steps) {*out_dispatched_steps = 0;}

    progress_transport_and_staging();

    /* Select explicitly admitted target_gslot (or highest-priority runnable slot in standalone unit tests) */
    int best_gs = -1;
    if(target_gslot >= 0 && target_gslot < static_cast<int>(g_slots.size()) &&
       g_slots[static_cast<size_t>(target_gslot)].dag_active &&
       !g_slots[static_cast<size_t>(target_gslot)].quarantined) {
        best_gs = target_gslot;
    } else if(target_gslot < 0) {
        double best_prio = -1.0;
        for(size_t gs = 0; gs < g_slots.size(); gs++) {
            SchemaSlotState &sl = g_slots[gs];
            if(!sl.dag_active || sl.quarantined) {continue;}
            const double pr = g_ops[static_cast<size_t>(sl.op_id)].spec.priority + 0.25 * static_cast<double>(sl.age_dispatches);
            if(pr > best_prio) {best_prio = pr; best_gs = static_cast<int>(gs);}
        }
    }
    if(best_gs < 0) {return false;}

    /* In production non-sync GPU dispatch, refuse default-stream fallback if dedicated bg_exec is absent! */
    if(!sync_now && kExecIsDevice && !bg_exec_ptr) {return false;}

    SchemaSlotState &sl = g_slots[static_cast<size_t>(best_gs)];
    const SchemaOpState &op = g_ops[static_cast<size_t>(sl.op_id)];
    const ExecSpace &bg_exec = schema_bg_exec(bg_exec_ptr);

    /* Age skipped runnable slots and reset chosen slot age */
    for(size_t gs = 0; gs < g_slots.size(); gs++) {
        if(static_cast<int>(gs) != best_gs && g_slots[gs].dag_active && !g_slots[gs].quarantined &&
           !g_ops[static_cast<size_t>(g_slots[gs].op_id)].deferred) {
            g_slots[gs].age_dispatches++;
        }
    }
    sl.age_dispatches = 0;

    const int entry_stage = sl.dag_stage;
    if(out_dispatched_stage) {*out_dispatched_stage = entry_stage;}
    if(start_ev) {(void)start_ev->record(bg_exec);}
    auto finish_return = [&](bool ran) -> bool {
        if(ran && end_ev && !out_entered_quarantine) {
            if(end_ev->record(bg_exec) != 0) {
                sl.quarantined = true;
                out_entered_quarantine = true;
                out_quar_gslot = sl.gslot;
                out_quar_stage = entry_stage;
            }
        }
        return ran;
    };

    auto abort_attempt = [&](bool count_freeze_fail) {
        abort_slot_attempt(sl, count_freeze_fail);
    };

    auto poll_ev = [&](GizmoGpuEvent &ev, int cur_stage) -> int {
        if(sync_now) {
            if(ev.synchronize() != 0) {
                sl.quarantined = true;
                out_entered_quarantine = true;
                out_quar_gslot = sl.gslot;
                out_quar_stage = cur_stage;
                return GIZMO_GPU_EVENT_ERROR;
            }
            return GIZMO_GPU_EVENT_COMPLETE;
        }
        const int st = ev.query();
        if(st == GIZMO_GPU_EVENT_ERROR) {
            sl.quarantined = true;
            out_entered_quarantine = true;
            out_quar_gslot = sl.gslot;
            out_quar_stage = cur_stage;
        }
        return st;
    };

    if(sl.dag_stage == ML_DAG_FREEZE) {
        if(sl.freeze_sub == FreezeSubstate::Begin) {
            /* On multi-rank runs, give rotating remote cohort credits/replies a bounded non-blocking
             * progress window (up to 8 polls while reserved < target) so all ranks contribute
             * without stalling sparse-window runs once a full global cohort is already staged. */
            if(g_n_ranks > 1 && !sync_now &&
               sl.stage[sl.fill_idx].reserved < op.agreed_n_global_target &&
               sl.freeze_wait_remote_polls < 8) {
                sl.freeze_wait_remote_polls++;
                progress_transport_and_staging();
                return false;
            }
            if(!progress_slot_fifo(sl)) {
                out_entered_quarantine = true;
                out_quar_gslot = sl.gslot;
                out_quar_stage = ML_DAG_FREEZE;
                return finish_return(true);
            }
            StageBuffer &fb = sl.stage[sl.fill_idx];
            if(fb.reserved != fb.committed_rows) {
                /* Starvation-free non-blocking swap fence: refuse NEW reservations until FIFO drains! */
                sl.sealing = true;
                return false; /* ML_TASK_QUEUED */
            }
            sl.freeze_wait_remote_polls = 0;
            if(fb.committed_rows == 0) {
                sl.sealing = false;
                abort_attempt(true);
                return finish_return(true);
            }
            /* Seal & swap fill_idx <-> pin_idx, reset new filling slot */
            sl.sealing = false;
            sl.fill_idx = 1 - sl.fill_idx;
            StageBuffer &new_fill = sl.stage[sl.fill_idx];
            new_fill.reserved            = 0;
            new_fill.committed_rows      = 0;
            new_fill.fifo_head           = 0;
            new_fill.fifo_count          = 0;
            new_fill.buffer_generation++;
            new_fill.source_generation++;
            new_fill.pool_rule_gen       = sl.rule_generation;
            new_fill.pool_sampling_epoch = sl.sampling_epoch;
            new_fill.pool_context_hash   = sl.active_context_hash;

            if(!freeze_begin_device(sl, op, bg_exec)) {
                abort_attempt(true);
                return finish_return(true);
            }
            sl.freeze_sub = FreezeSubstate::EnqueuePass;
            return finish_return(true);
        }
        if(sl.freeze_sub == FreezeSubstate::EnqueuePass) {
            sl.last_freeze_was_split = false;
            bool finished = false;
            int passes_run = 0;
            const int pass_cap = (max_train_steps > 0) ? max_train_steps : sl.freeze_batch_size;
            if(!freeze_enqueue_batch_device(sl, bg_exec, pass_cap, finished, passes_run)) {
                abort_attempt(true);
                return finish_return(true);
            }
            if(out_dispatched_steps) {*out_dispatched_steps = passes_run;}
            if(finished) {
                sl.freeze_sub = FreezeSubstate::ReceiptD2H;
            }
            return finish_return(true);
        }
        if(sl.freeze_sub == FreezeSubstate::ReceiptD2H) {
            sl.last_freeze_was_split = false;
            if(!freeze_receipt_d2h_device(sl, bg_exec)) {
                if(sl.quarantined) {
                    out_entered_quarantine = true;
                    out_quar_gslot = sl.gslot;
                    out_quar_stage = ML_DAG_FREEZE;
                } else {
                    abort_attempt(true);
                }
                return finish_return(true);
            }
            sl.freeze_sub = FreezeSubstate::Adopt;
            return finish_return(true);
        }
        if(sl.freeze_sub == FreezeSubstate::Adopt) {
            sl.last_freeze_was_split = false;
            if(sl.freeze_ev_pending) {
                const int st = poll_ev(sl.freeze_ev, ML_DAG_FREEZE);
                if(st == GIZMO_GPU_EVENT_NOT_READY) {return false;}
                sl.freeze_ev_pending = false;
                if(st == GIZMO_GPU_EVENT_ERROR) {return finish_return(true);}
            }
            finalize_freeze_adopt_host(sl, op);
            return finish_return(true);
        }
        if(sl.freeze_sub == FreezeSubstate::SplitTH) {
            if(!sl.split_ev_pending) {
                sl.last_freeze_was_split = true;
                if(!freeze_split_th_device(sl, op, bg_exec)) {
                    if(sl.quarantined) {
                        out_entered_quarantine = true;
                        out_quar_gslot = sl.gslot;
                        out_quar_stage = ML_DAG_FREEZE;
                    } else {
                        abort_attempt(true);
                    }
                    return finish_return(true);
                }
                if(!sync_now) {return finish_return(true);}
            }
            const int st = poll_ev(sl.freeze_ev, ML_DAG_FREEZE);
            if(st == GIZMO_GPU_EVENT_NOT_READY) {return false;}
            sl.split_ev_pending = false;
            if(st == GIZMO_GPU_EVENT_ERROR) {return finish_return(true);}

            finalize_freeze_split_host(sl);
            return finish_return(true);
        }
    }

    if(sl.dag_stage == ML_DAG_TRAIN_QUANTUM) {
        if(sl.train_ev_pending) {
            const int st = poll_ev(sl.dag_ev, ML_DAG_TRAIN_QUANTUM);
            if(st == GIZMO_GPU_EVENT_NOT_READY) {return false;}
            sl.train_ev_pending = false;
            if(st == GIZMO_GPU_EVENT_ERROR) {
                sl.work_bank_uncertain = true;
                return finish_return(true);
            }
            finalize_train_chunk_host(sl);
            if(!sl.dag_active || sl.dag_stage != ML_DAG_TRAIN_QUANTUM) {
                return finish_return(true);
            }
        }
        const int rem   = sl.train_steps_total - sl.train_steps_done;
        const int cap_s = (max_train_steps > 0) ? max_train_steps : 4;
        const int chunk = std::min(rem, std::min(cap_s, 64));
        if(out_dispatched_steps) {*out_dispatched_steps = chunk;}
        if(!sl.active_warm_start && sl.train_steps_done == 0) {
            sl.keep_adam      = false;
            sl.work_adam_step = 0;
        }
        if(!train_chunk_device(sl, op, chunk, bg_exec)) {
            if(sl.quarantined) {
                sl.work_bank_uncertain = true;
                out_entered_quarantine = true;
                out_quar_gslot = sl.gslot;
                out_quar_stage = ML_DAG_TRAIN_QUANTUM;
            } else {
                abort_attempt(false);
            }
            return finish_return(true);
        }
        if(sync_now) {
            if(sl.dag_ev.synchronize() != 0) {
                sl.train_ev_pending    = false;
                sl.work_bank_uncertain = true;
                sl.quarantined         = true;
                out_entered_quarantine = true;
                out_quar_gslot = sl.gslot;
                out_quar_stage = ML_DAG_TRAIN_QUANTUM;
                return finish_return(true);
            }
            sl.train_ev_pending = false;
            finalize_train_chunk_host(sl);
        }
        return finish_return(true);
    }

    if(sl.dag_stage == ML_DAG_VALIDATE) {
        if(!sl.val_ev_pending) {
            if(!validate_holdout_device(sl, op, bg_exec)) {
                if(sl.quarantined) {
                    out_entered_quarantine = true;
                    out_quar_gslot = sl.gslot;
                    out_quar_stage = ML_DAG_VALIDATE;
                } else {
                    g_stats.val_attempts_fail++;
                    abort_attempt(false);
                }
                return finish_return(true);
            }
            if(!sync_now) {return finish_return(true);}
        }
        const int st = poll_ev(sl.dag_ev, ML_DAG_VALIDATE);
        if(st == GIZMO_GPU_EVENT_NOT_READY) {return false;}
        sl.val_ev_pending = false;
        if(st == GIZMO_GPU_EVENT_ERROR) {return finish_return(true);}

        finalize_validate_host(sl);
        return finish_return(true);
    }

    if(sl.dag_stage == ML_DAG_PUBLISH) {
        if(!sl.pub_ev_pending) {
            if(!publish_stage_d2h_device(sl, op, bg_exec)) {
                if(sl.quarantined) {
                    out_entered_quarantine = true;
                    out_quar_gslot = sl.gslot;
                    out_quar_stage = ML_DAG_PUBLISH;
                } else {
                    g_stats.pub_rejected++;
                    abort_attempt(false);
                }
                return finish_return(true);
            }
            if(!sync_now) {return finish_return(true);}
        }
        const int st = poll_ev(sl.pub_ev, ML_DAG_PUBLISH);
        if(st == GIZMO_GPU_EVENT_NOT_READY) {return false;}
        sl.pub_ev_pending = false;
        if(st == GIZMO_GPU_EVENT_ERROR) {return finish_return(true);}

        finalize_publish_host(sl, op);
        return finish_return(true);
    }
    return false;
}

/* ============================================================================
 * Unified Collective Publish for Schema Slots (ZERO Adam Broadcast!)
 * ============================================================================ */

bool has_staged_publish(void)
{
    for(const auto &sl : g_slots) {
        if(sl.has_staged_cand || sl.pub_h2d_semantic_pending) {return true;}
    }
    return false;
}

int collective_publish_schema_slots(MPI_Comm comm, uint64_t current_topology_epoch,
                                    bool owner_digest_ok, const void *bg_exec_ptr)
{
    if(g_slots.empty()) {return 0;}
    int local_any = has_staged_publish() ? 1 : 0;
    int glob_any = 0;
    MPI_Allreduce(&local_any, &glob_any, 1, MPI_INT, MPI_MAX, comm);
    if(glob_any == 0) {return 0;}
    if(!owner_digest_ok) {
        g_stats.digest_mismatch++;
        for(auto &sl : g_slots) {sl.has_staged_cand = false;}
        return 0;
    }

    int my_rank = 0;
    MPI_Comm_rank(comm, &my_rank);
    const ExecSpace &pub_ex = schema_bg_exec(bg_exec_ptr);
    int committed = 0;

    for(size_t gs = 0; gs < g_slots.size(); gs++) {
        SchemaSlotState &sl = g_slots[gs];
        const SchemaOpState &op = g_ops[static_cast<size_t>(sl.op_id)];
        if(op.deferred) {
            sl.has_staged_cand = false;
            sl.pub_h2d_semantic_pending = false;
            poll_local_pub_h2d(sl);
            continue;
        }

        /* Step A: Non-blocking collective completion of any in-flight semantic async H2D publication.
         * Local resource ownership (pub_h2d_local_busy/pub_h2d_dst_idx) stays independent of global commit! */
        if(sl.pub_h2d_semantic_pending) {
            int loc_h2d = 0;
            if(!sl.pub_h2d_ev_created || !sl.pub_h2d_ev_valid || sl.pub_h2d_local_ev_err) {loc_h2d = -1;}
            else {
                const int st = sl.pub_h2d_ev.query();
                if(st == GIZMO_GPU_EVENT_COMPLETE)      {loc_h2d = 1;}
                else if(st == GIZMO_GPU_EVENT_NOT_READY){loc_h2d = 0;}
                else                                    {loc_h2d = -1;}
            }
            int glob_h2d = 0;
            MPI_Allreduce(&loc_h2d, &glob_h2d, 1, MPI_INT, MPI_MIN, comm);
            if(glob_h2d < 0) {
                sl.pub_h2d_semantic_pending = false;
                sl.pending_pub_idx          = -1;
                if(!sl.pub_h2d_local_busy) {
                    /* Already drained via prior rank-local quarantine recovery: clear error cleanly */
                    sl.pub_h2d_local_ev_err = false;
                } else if(loc_h2d == 1) {
                    sl.pub_h2d_local_busy   = false;
                    sl.pub_h2d_ev_valid     = false;
                    sl.pub_h2d_dst_idx      = -1;
                    sl.pub_h2d_local_ev_err = false;
                } else if(loc_h2d < 0) {
                    sl.pub_h2d_local_ev_err = true;
                    sl.quarantined          = true;
                }
                g_stats.pub_rejected++;
            } else if(glob_h2d == 1) {
                const int loc_pol = (sl.pending_pub_policy_hash != 0ULL &&
                                     sl.pending_pub_policy_hash == compute_validation_policy_hash(op, sl)) ? 1 : 0;
                int glob_pol = 0;
                MPI_Allreduce(&loc_pol, &glob_pol, 1, MPI_INT, MPI_MIN, comm);
                if(glob_pol == 1) {
                    sl.published[sl.pending_pub_idx].occupied = true;
                    sl.active_pub_idx           = sl.pending_pub_idx;
                    sl.published_gen            = sl.pending_pub_gen;
                    sl.last_committed_req_tok   = sl.pending_pub_req_tok;
                    sl.published_cert_mask      = sl.pending_pub_cert_mask;
                    sl.published_ctx_hash       = sl.pending_pub_ctx_hash;
                    sl.published_policy_hash    = sl.pending_pub_policy_hash;
                    committed++;
                    g_stats.pub_committed++;
                } else {
                    /* Policy changed while H2D was in flight: retire local resource cleanly
                     * without committing stale certification metadata or incrementing pub_committed. */
                    g_stats.pub_rejected++;
                }
                sl.pub_h2d_semantic_pending = false;
                sl.pub_h2d_local_busy       = false;
                sl.pub_h2d_ev_valid         = false;
                sl.pub_h2d_dst_idx          = -1;
                sl.pending_pub_idx          = -1;
            }
            if(sl.pub_h2d_semantic_pending) {continue;}
        }

        /* Drain any locally lingering H2D from a prior rejected collective before checking local_ok */
        poll_local_pub_h2d(sl);

        /* Owner broadcasts proposal header */
        struct SchemaPropHdr {
            int32_t  has_cand;
            int32_t  owner_rank;
            uint64_t req_tok;
            uint64_t parent_gen;
            uint64_t topo_epoch;
            uint64_t logical_shape_epoch;
            uint64_t shape_hash;
            uint64_t content_hash;
            uint64_t cert_mask;
            uint64_t ctx_hash;
            uint64_t policy_hash;
            uint64_t n_params;
            uint64_t n_aux;
            uint64_t n_in;
            uint64_t n_frame;
            int64_t  tick;
        } hdr{};
        const ml_schema::ShapeView sv = op.agreed_shape.view();
        if(my_rank == sl.owner_rank && sl.has_staged_cand) {
            hdr.has_cand            = 1;
            hdr.owner_rank          = sl.owner_rank;
            hdr.req_tok             = sl.staged_req_tok;
            hdr.parent_gen          = sl.staged_parent_gen;
            hdr.topo_epoch          = sl.staged_topo_epoch;
            hdr.logical_shape_epoch = op.logical_shape_epoch;
            hdr.shape_hash          = sv.hash;
            hdr.content_hash        = sl.staged_content_hash;
            hdr.cert_mask           = sl.certified_strata_mask;
            hdr.ctx_hash            = sl.staged_ctx_hash;
            hdr.policy_hash         = sl.staged_policy_hash;
            hdr.n_params            = sv.parameters;
            hdr.n_aux               = sv.auxiliary;
            hdr.n_in                = sv.spec.input;
            hdr.n_frame             = op.spec.frame_values;
            hdr.tick                = sl.staged_header.tick;
        }
        MPI_Bcast(&hdr, sizeof(hdr), MPI_BYTE, sl.owner_rank, comm);
        sl.has_staged_cand = false;
        if(!hdr.has_cand) {continue;}

        /* Semantic + shape + unleased ring slot + local resource idle check on EVERY rank */
        const bool topo_ok = (op.spec.topology_invariant != 0)
                           ? ((my_rank != hdr.owner_rank) ||
                              ml_engine_topology_epoch_not_future(hdr.topo_epoch, current_topology_epoch))
                           : (hdr.topo_epoch == current_topology_epoch);
        int dst_idx = -1;
        for(int b = 0; b < ML_SCHEMA_PUBLISHED_RING; b++) {
            if(b != sl.active_pub_idx && b != sl.pub_h2d_dst_idx && sl.published[b].refcount == 0) {
                dst_idx = b;
                break;
            }
        }
        int local_ok = (!sl.pub_h2d_local_busy && !sl.pub_h2d_semantic_pending && !sl.quarantined &&
                        hdr.owner_rank == sl.owner_rank &&
                        hdr.req_tok > sl.last_committed_req_tok &&
                        hdr.parent_gen == sl.published_gen &&
                        hdr.logical_shape_epoch == op.logical_shape_epoch &&
                        hdr.shape_hash == sv.hash &&
                        hdr.policy_hash != 0ULL &&
                        hdr.policy_hash == compute_validation_policy_hash(op, sl) &&
                        hdr.n_params == sv.parameters &&
                        hdr.n_aux == sv.auxiliary &&
                        hdr.n_in == sv.spec.input &&
                        hdr.n_frame == op.spec.frame_values &&
                        topo_ok && dst_idx >= 0 && sl.active_backing != nullptr) ? 1 : 0;
        int all_ok = 0;
        MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
        if(!all_ok) {g_stats.pub_rejected++; continue;}

        /* Broadcast ONLY canonical inference payload via persistent host wire buffer (ZERO Adam moments!) */
        const size_t n_dbl = static_cast<size_t>(hdr.n_params + hdr.n_aux + 2ULL * hdr.n_in + hdr.n_frame);
        if(sl.pub_wire_host.size() < n_dbl) {sl.pub_wire_host.resize(n_dbl, 0.0);}
        double *wire = sl.pub_wire_host.data();
        if(my_rank == sl.owner_rank) {
            size_t off = 0;
            if(hdr.n_params > 0) {std::memcpy(wire + off, sl.staged_params.data(), static_cast<size_t>(hdr.n_params) * sizeof(double)); off += static_cast<size_t>(hdr.n_params);}
            if(hdr.n_aux > 0)    {std::memcpy(wire + off, sl.staged_aux.data(),    static_cast<size_t>(hdr.n_aux) * sizeof(double));    off += static_cast<size_t>(hdr.n_aux);}
            if(hdr.n_in > 0) {
                std::memcpy(wire + off, sl.staged_lower.data(), static_cast<size_t>(hdr.n_in) * sizeof(double)); off += static_cast<size_t>(hdr.n_in);
                std::memcpy(wire + off, sl.staged_upper.data(), static_cast<size_t>(hdr.n_in) * sizeof(double)); off += static_cast<size_t>(hdr.n_in);
            }
            if(hdr.n_frame > 0)  {std::memcpy(wire + off, sl.staged_frame.data(),  static_cast<size_t>(hdr.n_frame) * sizeof(double));}
        }
        if(n_dbl > 0) {
            MPI_Bcast(wire, static_cast<int>(n_dbl), MPI_DOUBLE, sl.owner_rank, comm);
        }

        /* Phase 1: Verify finiteness & ml_schema::content_hash collectively BEFORE enqueuing ANY H2D */
        int hash_ok = 1;
        for(size_t k = 0; k < n_dbl; k++) {if(!std::isfinite(wire[k])) {hash_ok = 0; break;}}
        PublishedRingSlot &dst = sl.published[dst_idx];
        if(hash_ok) {
            size_t off = 0;
            dst.host_params.assign(wire + off, wire + off + hdr.n_params); off += static_cast<size_t>(hdr.n_params);
            dst.host_aux.assign(wire + off,    wire + off + hdr.n_aux);    off += static_cast<size_t>(hdr.n_aux);
            dst.host_lower.assign(wire + off,  wire + off + hdr.n_in);     off += static_cast<size_t>(hdr.n_in);
            dst.host_upper.assign(wire + off,  wire + off + hdr.n_in);     off += static_cast<size_t>(hdr.n_in);
            dst.host_frame.assign(wire + off,  wire + off + hdr.n_frame);

            ml_schema::Model check_mdl{};
            check_mdl.name       = op.spec.name;
            check_mdl.shape      = op.agreed_shape;
            check_mdl.identity.operator_id         = static_cast<uint64_t>(sl.op_id);
            check_mdl.identity.slot                = static_cast<uint64_t>(sl.slot_id);
            check_mdl.identity.logical_shape_epoch = op.logical_shape_epoch;
            check_mdl.identity.model_generation    = hdr.parent_gen + 1ULL;
            check_mdl.identity.hash_version        = 3;
            check_mdl.metadata.tick                = hdr.tick;
            check_mdl.metadata.topology            = hdr.topo_epoch;
            check_mdl.metadata.frame               = dst.host_frame;
            check_mdl.metadata.lower               = dst.host_lower;
            check_mdl.metadata.upper               = dst.host_upper;
            check_mdl.auxiliary                    = dst.host_aux;
            check_mdl.parameters                   = dst.host_params;
            ml_schema::Count calc_h = 0;
            if(ml_schema::content_hash(check_mdl, calc_h) != ml_schema::Status::Ready ||
               calc_h != hdr.content_hash) {
                hash_ok = 0;
            }
        }
        int all_hash_ok = 0;
        MPI_Allreduce(&hash_ok, &all_hash_ok, 1, MPI_INT, MPI_LAND, comm);
        if(!all_hash_ok) {g_stats.pub_rejected++; continue;}

        /* Phase 2: Enqueue async H2D on dedicated pub_ex; local ownership latches immediately inside upload! */
        dst.semantic = SharedSemanticIdentity{
            static_cast<uint64_t>(sl.op_id), static_cast<uint64_t>(sl.slot_id),
            op.logical_shape_epoch, hdr.parent_gen + 1ULL, hdr.content_hash, 3u, sv.hash
        };
        dst.local = LocalBackingIdentity{
            sl.active_backing->resource_generation, sl.active_backing->buffer_generation, dst_idx
        };
        dst.header.identity.operator_id         = dst.semantic.operator_id;
        dst.header.identity.slot                = dst.semantic.slot;
        dst.header.identity.logical_shape_epoch = dst.semantic.logical_shape_epoch;
        dst.header.identity.resource_generation = dst.local.resource_generation;
        dst.header.identity.buffer_generation   = dst.local.buffer_generation;
        dst.header.identity.model_generation    = dst.semantic.model_generation;
        dst.header.identity.content_hash        = dst.semantic.content_hash;
        dst.header.identity.hash_version        = 3u;
        dst.header.tick                         = hdr.tick;
        dst.header.topology                     = hdr.topo_epoch;
        int enq_ok = upload_published_ring_slot_async(sl, op, dst_idx, pub_ex) ? 1 : 0;

        /* Phase 3: Collective enqueue vote; if ANY rank failed, ranks that enqueued KEEP pub_h2d_local_busy=true! */
        int commit_all = 0;
        MPI_Allreduce(&enq_ok, &commit_all, 1, MPI_INT, MPI_LAND, comm);
        if(commit_all) {
            sl.pub_h2d_semantic_pending = true;
            sl.pending_pub_idx          = dst_idx;
            sl.pending_pub_gen          = hdr.parent_gen + 1ULL;
            sl.pending_pub_req_tok      = hdr.req_tok;
            sl.pending_pub_cert_mask    = hdr.cert_mask;
            sl.pending_pub_ctx_hash     = hdr.ctx_hash;
            sl.pending_pub_policy_hash  = hdr.policy_hash;
            const int st = sl.pub_h2d_ev.query();
            int loc_done = (st == GIZMO_GPU_EVENT_COMPLETE) ? 1 : ((st == GIZMO_GPU_EVENT_NOT_READY) ? 0 : -1);
            int glob_done = 0;
            MPI_Allreduce(&loc_done, &glob_done, 1, MPI_INT, MPI_MIN, comm);
            if(glob_done < 0) {
                sl.pub_h2d_semantic_pending = false;
                sl.pending_pub_idx          = -1;
                sl.quarantined              = true;
                if(loc_done == 1) {
                    sl.pub_h2d_local_busy = false;
                    sl.pub_h2d_ev_valid   = false;
                    sl.pub_h2d_dst_idx    = -1;
                } else if(loc_done < 0) {
                    sl.pub_h2d_local_ev_err = true;
                }
                g_stats.pub_rejected++;
            } else if(glob_done == 1) {
                dst.occupied                = true;
                sl.active_pub_idx           = dst_idx;
                sl.published_gen            = hdr.parent_gen + 1ULL;
                sl.last_committed_req_tok   = hdr.req_tok;
                sl.published_cert_mask      = hdr.cert_mask;
                sl.published_ctx_hash       = hdr.ctx_hash;
                sl.published_policy_hash    = hdr.policy_hash;
                sl.pub_h2d_semantic_pending = false;
                sl.pub_h2d_local_busy       = false;
                sl.pub_h2d_ev_valid         = false;
                sl.pub_h2d_dst_idx          = -1;
                sl.pending_pub_idx          = -1;
                committed++;
                g_stats.pub_committed++;
            }
        } else {
            g_stats.pub_rejected++;
            /* NOTE: Do NOT clear sl.pub_h2d_local_busy here! Ranks that already queued H2D retain
             * pin_pub_recv/pin_pub_hdr/pub_h2d_dst_idx until poll_local_pub_h2d sees genuine completion! */
        }
    }
    return committed;
}

/* ============================================================================
 * Inference Lease & GPU-Resident Batched Schema Evaluation
 * ============================================================================ */

bool acquire_lease(int op_id, int slot_id, SchemaModelLease &out_lease)
{
    out_lease = SchemaModelLease{};
    if(op_id < 0 || op_id >= static_cast<int>(g_ops.size())) {return false;}
    const auto &op = g_ops[static_cast<size_t>(op_id)];
    if(op.deferred || slot_id < 0 || slot_id >= op.n_slots) {return false;}
    SchemaSlotState &sl = g_slots[static_cast<size_t>(op.slot_base + slot_id)];
    if(!sl.active_backing || sl.active_pub_idx < 0 || sl.active_pub_idx >= ML_SCHEMA_PUBLISHED_RING) {return false;}
    if(sl.published_policy_hash == 0ULL || sl.published_policy_hash != compute_validation_policy_hash(op, sl)) {return false;}
    PublishedRingSlot &ps = sl.published[sl.active_pub_idx];
    if(!ps.occupied) {return false;}

    const auto &lay = sl.active_backing->layout;
    const auto &ms  = lay.slots[0].published[sl.active_pub_idx];
    const unsigned char *base = static_cast<const unsigned char *>(sl.active_backing->arena_ptr());

    ps.refcount++;
    sl.active_backing->active_readers++;
    out_lease.op_id      = op_id;
    out_lease.slot_id    = slot_id;
    out_lease.semantic   = ps.semantic;
    out_lease.local      = ps.local;
    out_lease.shape      = op.agreed_shape.view();
    out_lease.d_params   = ms.parameters.count ? reinterpret_cast<const double *>(base + ms.parameters.byte_offset) : nullptr;
    out_lease.d_aux      = ms.auxiliary.count  ? reinterpret_cast<const double *>(base + ms.auxiliary.byte_offset)  : nullptr;
    out_lease.d_lower    = ms.lower.count      ? reinterpret_cast<const double *>(base + ms.lower.byte_offset)      : nullptr;
    out_lease.d_upper    = ms.upper.count      ? reinterpret_cast<const double *>(base + ms.upper.byte_offset)      : nullptr;
    out_lease.d_frame    = ms.frame.count      ? reinterpret_cast<const double *>(base + ms.frame.byte_offset)      : nullptr;
    out_lease.d_layers   = lay.layers.count    ? reinterpret_cast<const ml_schema::Layer *>(base + lay.layers.byte_offset) : nullptr;
    out_lease.d_header   = ms.header.count     ? reinterpret_cast<const ml_schema::ModelHeader *>(base + ms.header.byte_offset) : nullptr;
    out_lease.standardize_outputs = op.spec.standardize_outputs;
    out_lease.std_aux_offset      = op.std_aux_offset;
    out_lease.host_pinned_backing = sl.host_pinned_backing;
    out_lease.valid      = true;
    out_lease.lease_token = g_next_lease_token++;
    return true;
}

bool release_lease(SchemaModelLease &lease, const void *fg_exec_space)
{
    (void)fg_exec_space;
    if(!lease.valid) {return false;}
    if(lease.op_id >= 0 && lease.op_id < static_cast<int>(g_ops.size())) {
        const auto &op = g_ops[static_cast<size_t>(lease.op_id)];
        if(lease.slot_id >= 0 && lease.slot_id < op.n_slots) {
            SchemaSlotState &sl = g_slots[static_cast<size_t>(op.slot_base + lease.slot_id)];
            const int ridx = lease.local.published_ring_idx;
            if(ridx >= 0 && ridx < ML_SCHEMA_PUBLISHED_RING && sl.published[ridx].refcount > 0) {
                sl.published[ridx].refcount--;
            }
            if(sl.active_backing && sl.active_backing->resource_generation == lease.local.resource_generation &&
               sl.active_backing->active_readers > 0) {
                sl.active_backing->active_readers--;
            }
            for(auto it = sl.retired_backings.begin(); it != sl.retired_backings.end(); ) {
                if((*it)->resource_generation == lease.local.resource_generation && (*it)->active_readers > 0) {
                    (*it)->active_readers--;
                }
                if((*it)->retired && (*it)->active_readers == 0) {
                    (*it)->release_views();
                    it = sl.retired_backings.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }
    lease.valid = false;
    return true;
}

template<int B_TILE>
static bool eval_batch_device_impl(const SchemaModelLease &lease,
                                   const double *d_inputs, double *d_outputs, uint8_t *d_ood_ok,
                                   uint64_t n_queries, double pad,
                                   const ExecSpace &ex,
                                   uint64_t D_in, uint64_t D_out, uint64_t nl, uint64_t mw,
                                   bool std_on, uint64_t std_off)
{
    using TeamPol = Kokkos::TeamPolicy<ExecSpace>;
    using TeamMem = typename TeamPol::member_type;
    const size_t row_scr_elems = static_cast<size_t>(2ULL * mw);
    const size_t scr_elems     = static_cast<size_t>(B_TILE) * row_scr_elems;
    const size_t scr_bytes     = scr_elems * sizeof(double);
    const bool use_shmem       = (kExecIsDevice && scr_bytes <= 32768u);
    const uint64_t n_batches   = (n_queries + static_cast<uint64_t>(B_TILE) - 1ULL) / static_cast<uint64_t>(B_TILE);
    const uint64_t n_teams     = std::min<uint64_t>(n_batches, use_shmem ? 16384ULL : 2048ULL);
    Kokkos::View<double*, ExecSpace> d_fallback_scr;
    if(!use_shmem) {
        try {
            d_fallback_scr = Kokkos::View<double*, ExecSpace>(
                Kokkos::view_alloc(ex, Kokkos::WithoutInitializing, "ml_schema_eval_fb_scr"),
                static_cast<size_t>(n_teams) * scr_elems);
        } catch(...) {
            return false;
        }
    }
    double *fb_scr        = use_shmem ? nullptr : d_fallback_scr.data();
    const double *d_par   = lease.d_params;
    const double *d_aux   = lease.d_aux;
    const double *d_lo    = lease.d_lower;
    const double *d_hi    = lease.d_upper;
    const ml_schema::Layer *d_lay = lease.d_layers;

    TeamPol epol(ex, static_cast<int>(n_teams), Kokkos::AUTO());
    if(use_shmem) {epol.set_scratch_size(0, Kokkos::PerTeam(scr_bytes));}
    auto eval_kernel = KOKKOS_LAMBDA(const TeamMem &team) {
            const uint64_t lane = static_cast<uint64_t>(team.league_rank());
            double *scr_base = nullptr;
            if(use_shmem) {
                Kokkos::View<double*, typename ExecSpace::scratch_memory_space,
                             Kokkos::MemoryTraits<Kokkos::Unmanaged>> scr(team.team_scratch(0), scr_elems);
                scr_base = scr.data();
            } else {
                scr_base = fb_scr + lane * static_cast<uint64_t>(scr_elems);
            }
            const double *y_mean   = std_on ? (d_aux + std_off) : nullptr;
            const double *y_std    = std_on ? (d_aux + std_off + D_out) : nullptr;
            const double *y_active = std_on ? (d_aux + std_off + 2ULL * D_out) : nullptr;
            const uint64_t b_stride = static_cast<uint64_t>(row_scr_elems);

            for(uint64_t q0 = lane * static_cast<uint64_t>(B_TILE); q0 < n_queries; q0 += n_teams * static_cast<uint64_t>(B_TILE)) {
                const uint64_t nb = (q0 + static_cast<uint64_t>(B_TILE) <= n_queries)
                                  ? static_cast<uint64_t>(B_TILE)
                                  : (n_queries - q0);
                uint32_t ood_mask = 0u;
                int any_ok = 0;
                for(uint64_t bi = 0; bi < nb; bi++) {
                    const double *xin = d_inputs + (q0 + bi) * D_in;
                    double *dst_row   = scr_base + bi * b_stride;
                    int ood_cnt = 0;
                    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, D_in),
                        [&](const uint64_t d, int &loc_ood) {
                            const double v = xin[d];
                            bool d_ok = (v == v) && (fabs(v) <= 1.0e100);
                            if(d_ok && d_lo && d_hi) {
                                const double lo = d_lo[d], hi = d_hi[d];
                                const double span = hi - lo;
                                /* Scale-free relative OOD margin for constant/near-constant input columns:
                                 * 1e-4 * |scale_ref| (floored at 1e-9 only for identically-zero columns)
                                 * avoids FP ULP false-trips on nonzero constants while catching OOD shifts. */
                                const double scale_ref = (fabs(lo) > fabs(hi)) ? fabs(lo) : fabs(hi);
                                const double rel_tol   = 1.0e-4 * scale_ref;
                                const double zero_m    = (rel_tol > 1.0e-9) ? rel_tol : 1.0e-9;
                                const double span_thr  = 1.0e-12 * ((scale_ref > 1.0) ? scale_ref : 1.0);
                                const double pad_m     = pad * span;
                                const double margin    = (span > span_thr && pad_m > zero_m) ? pad_m : zero_m;
                                if(v < lo - margin || v > hi + margin) {d_ok = false;}
                            }
                            if(!d_ok) {loc_ood++;}
                            dst_row[d] = d_ok ? v : 0.0;
                        }, ood_cnt);
                    if(ood_cnt > 0) {ood_mask |= (1u << bi);}
                    else {any_ok = 1;}
                }
                for(uint64_t bi = nb; bi < static_cast<uint64_t>(B_TILE); bi++) {
                    double *dst_row = scr_base + bi * b_stride;
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, D_in),
                        [&](const uint64_t d) { dst_row[d] = 0.0; });
                    ood_mask |= (1u << bi);
                }
                if(!any_ok) {
                    for(uint64_t bi = 0; bi < nb; bi++) {
                        double *yout = d_outputs + (q0 + bi) * D_out;
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, D_out),
                            [&](const uint64_t o) { yout[o] = 0.0; });
                        Kokkos::single(Kokkos::PerTeam(team), [&]() { d_ood_ok[q0 + bi] = 0u; });
                    }
                    team.team_barrier();
                    continue;
                }
                team.team_barrier();

                uint64_t cur_off = 0ULL;
                uint64_t nxt_off = mw;
                for(uint64_t l = 0; l < nl; l++) {
                    const ml_schema::Layer L = d_lay[l];
                    const double *cur_base = scr_base + cur_off;
                    double       *nxt_base = scr_base + nxt_off;
                    if(L.spec.kind == ml_schema::LayerKind::Affine && d_aux) {
                        const double *mean = d_aux + L.aux_offset;
                        const double *inv  = mean + L.spec.input;
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, L.spec.input),
                            [&](const uint64_t i) {
                                const double mu = mean[i], iv = inv[i];
                                for(int bi = 0; bi < B_TILE; bi++) {
                                    const uint64_t boff = static_cast<uint64_t>(bi) * b_stride;
                                    nxt_base[boff + i] = ml_schema::math::affine_d012(cur_base[boff + i], mu, iv).value;
                                }
                            });
                    } else if(L.spec.kind == ml_schema::LayerKind::AsinhRadial) {
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, static_cast<uint64_t>(B_TILE)),
                            [&](const uint64_t bi) {
                                const uint64_t boff = bi * b_stride;
                                const double xv[3] = {cur_base[boff + 0ULL], cur_base[boff + 1ULL], cur_base[boff + 2ULL]};
                                double q[4], J[4][3];
                                ml_schema::math::asinh_radial_3to4(xv, q, J);
                                for(int o = 0; o < 4; o++) {nxt_base[boff + (uint64_t)o] = q[o];}
                            });
                    } else if(L.spec.kind == ml_schema::LayerKind::MultiAsinhRadial && d_aux) {
                        const double *anc_base = d_aux + L.aux_offset;
                        const uint64_t n_anc   = L.spec.frequencies;
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_anc),
                            [&](const uint64_t m) {
                                const double *anc = anc_base + 4ULL * m;
                                for(int bi = 0; bi < B_TILE; bi++) {
                                    const uint64_t boff = static_cast<uint64_t>(bi) * b_stride;
                                    const double xv[3] = {cur_base[boff + 0ULL], cur_base[boff + 1ULL], cur_base[boff + 2ULL]};
                                    double q[4], J[4][3];
                                    ml_schema::math::asinh_radial_shifted_3to4(xv, anc, anc[3], q, J);
                                    for(int o = 0; o < 4; o++) {nxt_base[boff + 4ULL * m + (uint64_t)o] = q[o];}
                                }
                            });
                    } else if(L.spec.kind == ml_schema::LayerKind::Fourier ||
                              L.spec.kind == ml_schema::LayerKind::FourierDamped) {
                        const bool damped = (L.spec.kind == ml_schema::LayerKind::FourierDamped);
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, L.spec.output),
                            [&](const uint64_t o) {
                                const auto ff = ml_schema::math::fourier_feature(o, L.spec.input);
                                for(int bi = 0; bi < B_TILE; bi++) {
                                    const uint64_t boff = static_cast<uint64_t>(bi) * b_stride;
                                    const double xv = cur_base[boff + ff.input];
                                    nxt_base[boff + o] = ff.identity ? xv
                                                                     : (damped ? ml_schema::math::fourier_damped_d012(xv, ff.frequency, ff.cosine).value
                                                                               : ml_schema::math::fourier_d012(xv, ff.frequency, ff.cosine).value);
                                }
                            });
                    } else {
                        const double *W = d_par + L.parameter_offset;
                        const double *b = W + L.spec.output * L.spec.input;
                        const uint64_t l_in = L.spec.input;
                        const bool is_res = (L.spec.kind == ml_schema::LayerKind::Residual);
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, L.spec.output),
                            [&](const uint64_t o) {
                                const double *wrow = W + o * l_in;
                                const double bo = b[o];
                                if constexpr (B_TILE == 1) {
                                    double z0 = bo;
                                    for(uint64_t k = 0; k < l_in; k++) {z0 += wrow[k] * cur_base[k];}
                                    const auto act = ml_schema::math::activation_d012(L.spec.activation, z0);
                                    nxt_base[o] = is_res
                                                ? ml_schema::math::dense_finalize(act, cur_base[o])
                                                : ml_schema::math::dense_finalize(act);
                                } else {
                                    double zv[B_TILE];
                                    for(int bi = 0; bi < B_TILE; bi++) {zv[bi] = bo;}
                                    for(uint64_t k = 0; k < l_in; k++) {
                                        const double wv = wrow[k];
                                        for(int bi = 0; bi < B_TILE; bi++) {
                                            zv[bi] += wv * cur_base[static_cast<uint64_t>(bi) * b_stride + k];
                                        }
                                    }
                                    for(int bi = 0; bi < B_TILE; bi++) {
                                        const uint64_t boff = static_cast<uint64_t>(bi) * b_stride;
                                        const auto act = ml_schema::math::activation_d012(L.spec.activation, zv[bi]);
                                        nxt_base[boff + o] = is_res
                                                           ? ml_schema::math::dense_finalize(act, cur_base[boff + o])
                                                           : ml_schema::math::dense_finalize(act);
                                    }
                                }
                            });
                    }
                    team.team_barrier();
                    const uint64_t tmp_off = cur_off; cur_off = nxt_off; nxt_off = tmp_off;
                }

                const double *fin_base = scr_base + cur_off;
                for(uint64_t bi = 0; bi < nb; bi++) {
                    double *yout = d_outputs + (q0 + bi) * D_out;
                    if((ood_mask & (1u << bi)) != 0u) {
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, D_out),
                            [&](const uint64_t o) { yout[o] = 0.0; });
                        Kokkos::single(Kokkos::PerTeam(team), [&]() { d_ood_ok[q0 + bi] = 0u; });
                        continue;
                    }
                    const double *row_out = fin_base + bi * b_stride;
                    int bad_out = 0;
                    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, D_out),
                        [&](const uint64_t o, int &loc_bad) {
                            const double raw = row_out[o];
                            const double phys = std_on
                                              ? ((y_active[o] > 0.5) ? (y_mean[o] + y_std[o] * raw) : y_mean[o])
                                              : raw;
                            if(!(phys == phys) || fabs(phys) > 1.0e100) {loc_bad++;}
                        }, bad_out);
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, D_out),
                        [&](const uint64_t o) {
                            if(bad_out != 0) {
                                yout[o] = 0.0;
                            } else if(std_on) {
                                yout[o] = (y_active[o] > 0.5) ? (y_mean[o] + y_std[o] * row_out[o]) : y_mean[o];
                            } else {
                                yout[o] = row_out[o];
                            }
                        });
                    Kokkos::single(Kokkos::PerTeam(team), [&]() { d_ood_ok[q0 + bi] = (bad_out == 0) ? 1u : 0u; });
                }
                team.team_barrier();
            }
        };
    if(kExecIsDevice) {
        const int vmax = std::max(1, epol.team_size_max(eval_kernel, Kokkos::ParallelForTag()));
        const int want = (mw <= 64ULL) ? 64 : 128;
        epol = TeamPol(ex, static_cast<int>(n_teams), std::min(want, vmax));
        if(use_shmem) {epol.set_scratch_size(0, Kokkos::PerTeam(scr_bytes));}
    }
    Kokkos::parallel_for("ml_schema_eval_batch", epol, eval_kernel);
    if(!use_shmem && kExecIsDevice) {ex.fence("ml_schema_eval_fb_scr");}
    return true;
}

bool eval_batch_device(const SchemaModelLease &lease,
                       const double *d_inputs, double *d_outputs, uint8_t *d_ood_ok,
                       uint64_t n_queries, double ood_pad_frac,
                       const void *fg_exec_space)
{
    if(!lease.valid || !d_inputs || !d_outputs || !d_ood_ok || n_queries == 0) {return false;}
    const uint64_t D_in  = lease.shape.spec.input;
    const uint64_t D_out = lease.shape.spec.output;
    const uint64_t nl    = lease.shape.layers.count;
    const uint64_t mw    = std::max<uint64_t>(lease.shape.max_width, std::max(D_in, D_out));
    const double pad     = (ood_pad_frac > 0.0) ? ood_pad_frac : 0.0;
    const ExecSpace &ex  = fg_exec_space ? *static_cast<const ExecSpace *>(fg_exec_space) : ExecSpace();
    const bool std_on    = (lease.standardize_outputs && lease.d_aux != nullptr &&
                            lease.std_aux_offset + 3ULL * D_out <= lease.shape.auxiliary);
    const uint64_t std_off = lease.std_aux_offset;
    if(!lease.d_aux) {
        for(uint64_t l = 0; l < lease.shape.layers.count; l++) {
            const auto lk = lease.shape.layers.data[l].spec.kind;
            if(lk == ml_schema::LayerKind::Affine || lk == ml_schema::LayerKind::MultiAsinhRadial) {return false;}
        }
    }

    /* Compile-time micro-batch tile dispatch with GPU occupancy guard (>= 512 teams/tile):
     * exposes compile-time B_TILE for register weight reuse on GPU and uses B_TILE=1 scalar path on CPU. */
    const size_t row_scr_bytes = static_cast<size_t>(2ULL * mw) * sizeof(double);
    if(kExecIsDevice) {
        if(n_queries >= 8192ULL && 16u * row_scr_bytes <= 32768u) {
            return eval_batch_device_impl<16>(lease, d_inputs, d_outputs, d_ood_ok, n_queries, pad, ex, D_in, D_out, nl, mw, std_on, std_off);
        }
        if(n_queries >= 4096ULL && 8u * row_scr_bytes <= 32768u) {
            return eval_batch_device_impl<8>(lease, d_inputs, d_outputs, d_ood_ok, n_queries, pad, ex, D_in, D_out, nl, mw, std_on, std_off);
        }
        if(n_queries >= 2048ULL && 4u * row_scr_bytes <= 32768u) {
            return eval_batch_device_impl<4>(lease, d_inputs, d_outputs, d_ood_ok, n_queries, pad, ex, D_in, D_out, nl, mw, std_on, std_off);
        }
        if(n_queries >= 1024ULL && 2u * row_scr_bytes <= 32768u) {
            return eval_batch_device_impl<2>(lease, d_inputs, d_outputs, d_ood_ok, n_queries, pad, ex, D_in, D_out, nl, mw, std_on, std_off);
        }
    }
    return eval_batch_device_impl<1>(lease, d_inputs, d_outputs, d_ood_ok, n_queries, pad, ex, D_in, D_out, nl, mw, std_on, std_off);
}

namespace {

struct FastPotLayerDesc {
    int kind;    /* 0=Affine, 1=Dense, 2=Residual, 3=Fourier, 4=AsinhRadial, 5=FourierDamped, 6=MultiAsinhRadial */
    int act;     /* ml_schema::Activation */
    int in_dim;
    int out_dim;
    int par_off;
    int aux_off;
};

template <int MAX_H, int MAX_L>
struct FastPotMeta {
    FastPotLayerDesc L[MAX_L];
    int    nl, n_par, n_aux, std_off;
    bool   std_on, has_bounds;
    double pad;
};

/* Shared-memory weight-cached 1-thread-per-query scalar reverse-mode fast path for Head::Potential.
 * Eliminates per-query team barriers and HBM weight traffic while computing exact -grad Phi(x)
 * matching the general forward-mode TeamPolicy path to <= 1e-14. Falls back to the general path
 * transparently for unsupported topologies or large parameter counts. */
template <int MAX_H, int MAX_L>
static bool try_eval_potential_fast_reverse_device(
    const SchemaModelLease &lease,
    const double *d_inputs,
    double *d_phi,
    double *d_neg_grad,
    uint8_t *d_ood_ok,
    uint64_t n_queries,
    double ood_pad_frac,
    const ExecSpace &ex)
{
    const auto &sv = lease.shape;
    const int nl = static_cast<int>(sv.layers.count);
    if(sv.spec.head != ml_schema::Head::Potential ||
       sv.spec.input != 3ULL || sv.spec.output != 1ULL || sv.spec.derivative_inputs != 3ULL ||
       nl < 2 || nl > MAX_L || sv.max_width > static_cast<uint64_t>(MAX_H) ||
       sv.parameters > 5120ULL || sv.auxiliary > 256ULL) {
        return false;
    }

    FastPotMeta<MAX_H, MAX_L> meta{};
    for(int l = 0; l < nl; l++) {
        const ml_schema::Layer &L = sv.layers.data[l];
        if(L.spec.input > static_cast<uint64_t>(MAX_H) ||
           L.spec.output > static_cast<uint64_t>(MAX_H)) {
            return false;
        }
        if(L.spec.kind == ml_schema::LayerKind::Affine) {
            if(!lease.d_aux || L.spec.input != L.spec.output) {return false;}
            meta.L[l].kind = 0;
        } else if(L.spec.kind == ml_schema::LayerKind::Dense) {
            meta.L[l].kind = 1;
        } else if(L.spec.kind == ml_schema::LayerKind::Residual) {
            if(L.spec.input != L.spec.output) {return false;}
            meta.L[l].kind = 2;
        } else if(L.spec.kind == ml_schema::LayerKind::Fourier) {
            meta.L[l].kind = 3;
        } else if(L.spec.kind == ml_schema::LayerKind::FourierDamped) {
            meta.L[l].kind = 5;
        } else if(L.spec.kind == ml_schema::LayerKind::AsinhRadial) {
            if(l != 0 || L.spec.input != 3ULL || L.spec.output != 4ULL) {return false;}
            meta.L[l].kind = 4;
        } else if(L.spec.kind == ml_schema::LayerKind::MultiAsinhRadial) {
            if(l != 0 || !lease.d_aux || L.spec.input != 3ULL ||
               L.spec.frequencies < 1ULL || L.spec.output != 4ULL * L.spec.frequencies ||
               L.aux_offset + 4ULL * L.spec.frequencies > sv.auxiliary) {return false;}
            meta.L[l].kind = 6;
        } else {
            return false;
        }
        meta.L[l].act     = static_cast<int>(L.spec.activation);
        meta.L[l].in_dim  = static_cast<int>(L.spec.input);
        meta.L[l].out_dim = static_cast<int>(L.spec.output);
        meta.L[l].par_off = static_cast<int>(L.parameter_offset);
        meta.L[l].aux_off = static_cast<int>(L.aux_offset);
    }
    if(meta.L[nl - 1].kind != 1 || meta.L[nl - 1].out_dim != 1 ||
       meta.L[nl - 1].act != static_cast<int>(ml_schema::Activation::Linear)) {
        return false;
    }

    meta.nl         = nl;
    meta.n_par      = static_cast<int>(sv.parameters);
    meta.n_aux      = static_cast<int>(sv.auxiliary);
    meta.std_on     = (lease.standardize_outputs && lease.d_aux != nullptr &&
                       lease.std_aux_offset + 4ULL <= sv.auxiliary);
    meta.std_off    = static_cast<int>(lease.std_aux_offset);
    meta.has_bounds = (lease.d_lower != nullptr && lease.d_upper != nullptr);
    meta.pad        = (ood_pad_frac > 0.0) ? ood_pad_frac : 0.0;

    const double *d_par = lease.d_params;
    const double *d_aux = lease.d_aux;
    const double *d_lo  = lease.d_lower;
    const double *d_hi  = lease.d_upper;
    const size_t shmem_elems = static_cast<size_t>(meta.n_par + meta.n_aux + 6);
    const size_t shmem_bytes = shmem_elems * sizeof(double);

    using TeamPol = Kokkos::TeamPolicy<ExecSpace>;
    using TeamMem = typename TeamPol::member_type;

    auto fast_kernel = KOKKOS_LAMBDA(const TeamMem &team) {
        const double *par_p = d_par;
        const double *aux_p = d_aux;
        double lo_loc[3] = {0.0, 0.0, 0.0};
        double hi_loc[3] = {0.0, 0.0, 0.0};

        if(kExecIsDevice) {
            Kokkos::View<double*, typename ExecSpace::scratch_memory_space,
                         Kokkos::MemoryTraits<Kokkos::Unmanaged>> sm(team.team_scratch(0), shmem_elems);
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, meta.n_par),
                [&](const int i) {sm(i) = d_par[i];});
            if(meta.n_aux > 0 && d_aux) {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, meta.n_aux),
                    [&](const int i) {sm(meta.n_par + i) = d_aux[i];});
            }
            if(meta.has_bounds && team.team_rank() < 3) {
                const int d = team.team_rank();
                sm(meta.n_par + meta.n_aux + d)     = d_lo[d];
                sm(meta.n_par + meta.n_aux + 3 + d) = d_hi[d];
            }
            team.team_barrier();
            par_p = sm.data();
            aux_p = (meta.n_aux > 0 && d_aux) ? (sm.data() + meta.n_par) : nullptr;
            if(meta.has_bounds) {
                for(int d = 0; d < 3; d++) {
                    lo_loc[d] = sm(meta.n_par + meta.n_aux + d);
                    hi_loc[d] = sm(meta.n_par + meta.n_aux + 3 + d);
                }
            }
        } else if(meta.has_bounds) {
            for(int d = 0; d < 3; d++) {lo_loc[d] = d_lo[d]; hi_loc[d] = d_hi[d];}
        }

        const double phi_mu   = meta.std_on ? aux_p[meta.std_off + 0] : 0.0;
        const double g_rms    = meta.std_on ? aux_p[meta.std_off + 1] : 1.0;
        const bool   g_active = (!meta.std_on) || (aux_p[meta.std_off + 2] > 0.5);

        const uint64_t tid    = static_cast<uint64_t>(team.league_rank()) * static_cast<uint64_t>(team.team_size())
                              + static_cast<uint64_t>(team.team_rank());
        const uint64_t stride = static_cast<uint64_t>(team.league_size()) * static_cast<uint64_t>(team.team_size());

        for(uint64_t q = tid; q < n_queries; q += stride) {
            const double *xin = d_inputs + q * 3ULL;
            double *aout      = d_neg_grad + q * 3ULL;
            bool ok = true;
            double x0[3];
            for(int d = 0; d < 3; d++) {
                const double v = xin[d];
                if(!(v == v) || fabs(v) > 1.0e100) {ok = false; break;}
                if(meta.has_bounds) {
                    const double lo = lo_loc[d], hi = hi_loc[d];
                    const double span = hi - lo;
                    const double sref = (fabs(lo) > fabs(hi)) ? fabs(lo) : fabs(hi);
                    const double rtol = 1.0e-4 * sref;
                    const double zm   = (rtol > 1.0e-9) ? rtol : 1.0e-9;
                    const double sthr = 1.0e-12 * ((sref > 1.0) ? sref : 1.0);
                    const double pm   = meta.pad * span;
                    const double m    = (span > sthr && pm > zm) ? pm : zm;
                    if(v < lo - m || v > hi + m) {ok = false; break;}
                }
                x0[d] = v;
            }
            if(!ok) {
                if(d_phi) {d_phi[q] = 0.0;}
                aout[0] = 0.0; aout[1] = 0.0; aout[2] = 0.0;
                d_ood_ok[q] = 0u;
                continue;
            }

            double act_val[MAX_L + 1][MAX_H];
            double act_d1[MAX_L][MAX_H];
            act_val[0][0] = x0[0]; act_val[0][1] = x0[1]; act_val[0][2] = x0[2];

            for(int l = 0; l < meta.nl; l++) {
                const FastPotLayerDesc &L = meta.L[l];
                if(L.kind == 0) {
                    const double *mu  = aux_p + L.aux_off;
                    const double *inv = mu + L.in_dim;
                    for(int i = 0; i < L.in_dim; i++) {
                        act_val[l + 1][i] = ml_schema::math::affine_d012(act_val[l][i], mu[i], inv[i]).value;
                        act_d1[l][i]      = inv[i];
                    }
                } else if(L.kind == 4) {
                    const double xv[3] = {act_val[l][0], act_val[l][1], act_val[l][2]};
                    double q[4], J[4][3];
                    ml_schema::math::asinh_radial_3to4(xv, q, J);
                    for(int o = 0; o < 4; o++) {act_val[l + 1][o] = q[o];}
                } else if(L.kind == 6) {
                    const double xv[3] = {act_val[l][0], act_val[l][1], act_val[l][2]};
                    const int n_anc = L.out_dim / 4;
                    const double *anc_base = aux_p + L.aux_off;
                    for(int m = 0; m < n_anc; m++) {
                        const double *anc = anc_base + 4 * m;
                        double q[4], J[4][3];
                        ml_schema::math::asinh_radial_shifted_3to4(xv, anc, anc[3], q, J);
                        for(int o = 0; o < 4; o++) {act_val[l + 1][4 * m + o] = q[o];}
                    }
                } else if(L.kind == 3 || L.kind == 5) {
                    const bool damped = (L.kind == 5);
                    for(int o = 0; o < L.out_dim; o++) {
                        const auto ff = ml_schema::math::fourier_feature(
                            static_cast<uint64_t>(o), static_cast<uint64_t>(L.in_dim));
                        if(ff.identity) {
                            act_val[l + 1][o] = act_val[l][ff.input];
                            act_d1[l][o]      = 1.0;
                        } else {
                            const auto fd = damped
                                ? ml_schema::math::fourier_damped_d012(act_val[l][ff.input], ff.frequency, ff.cosine)
                                : ml_schema::math::fourier_d012(act_val[l][ff.input], ff.frequency, ff.cosine);
                            act_val[l + 1][o] = fd.value;
                            act_d1[l][o]      = fd.first;
                        }
                    }
                } else {
                    const double *W = par_p + L.par_off;
                    const double *b = W + L.out_dim * L.in_dim;
                    const bool is_res = (L.kind == 2);
                    const auto act_enum = static_cast<ml_schema::Activation>(L.act);
                    for(int o = 0; o < L.out_dim; o++) {
                        double z = b[o];
                        const double *wrow = W + o * L.in_dim;
                        for(int k = 0; k < L.in_dim; k++) {z += wrow[k] * act_val[l][k];}
                        const auto ad = ml_schema::math::activation_d012(act_enum, z);
                        act_val[l + 1][o] = is_res ? (act_val[l][o] + ad.value) : ad.value;
                        act_d1[l][o]      = ad.first;
                    }
                }
            }
            const double phi_raw = act_val[meta.nl][0];

            /* Exact scalar reverse-mode pass: d(phi_raw)/dx0[0..2] */
            double g_cur[MAX_H], g_nxt[MAX_H];
            g_cur[0] = 1.0;
            for(int l = meta.nl - 1; l >= 0; l--) {
                const FastPotLayerDesc &L = meta.L[l];
                if(L.kind == 0) {
                    for(int i = 0; i < L.in_dim; i++) {g_nxt[i] = g_cur[i] * act_d1[l][i];}
                } else if(L.kind == 4) {
                    const double xv[3] = {act_val[l][0], act_val[l][1], act_val[l][2]};
                    double q[4], J[4][3];
                    ml_schema::math::asinh_radial_3to4(xv, q, J);
                    for(int j = 0; j < 3; j++) {
                        double s = 0.0;
                        for(int o = 0; o < 4; o++) {s += g_cur[o] * J[o][j];}
                        g_nxt[j] = s;
                    }
                } else if(L.kind == 6) {
                    const double xv[3] = {act_val[l][0], act_val[l][1], act_val[l][2]};
                    const int n_anc = L.out_dim / 4;
                    const double *anc_base = aux_p + L.aux_off;
                    g_nxt[0] = 0.0; g_nxt[1] = 0.0; g_nxt[2] = 0.0;
                    for(int m = 0; m < n_anc; m++) {
                        const double *anc = anc_base + 4 * m;
                        double q[4], J[4][3];
                        ml_schema::math::asinh_radial_shifted_3to4(xv, anc, anc[3], q, J);
                        for(int j = 0; j < 3; j++) {
                            double s = 0.0;
                            for(int o = 0; o < 4; o++) {s += g_cur[4 * m + o] * J[o][j];}
                            g_nxt[j] += s;
                        }
                    }
                } else if(L.kind == 3 || L.kind == 5) {
                    for(int k = 0; k < L.in_dim; k++) {g_nxt[k] = 0.0;}
                    for(int o = 0; o < L.out_dim; o++) {
                        const auto ff = ml_schema::math::fourier_feature(
                            static_cast<uint64_t>(o), static_cast<uint64_t>(L.in_dim));
                        g_nxt[ff.input] += g_cur[o] * act_d1[l][o];
                    }
                } else {
                    const double *W = par_p + L.par_off;
                    const bool is_res = (L.kind == 2);
                    double gz[MAX_H];
                    for(int o = 0; o < L.out_dim; o++) {gz[o] = g_cur[o] * act_d1[l][o];}
                    for(int k = 0; k < L.in_dim; k++) {
                        double s = is_res ? g_cur[k] : 0.0;
                        for(int o = 0; o < L.out_dim; o++) {s += W[o * L.in_dim + k] * gz[o];}
                        g_nxt[k] = s;
                    }
                }
                for(int k = 0; k < L.in_dim; k++) {g_cur[k] = g_nxt[k];}
            }

            const double phi_p = meta.std_on ? (g_active ? (phi_mu + g_rms * phi_raw) : phi_mu) : phi_raw;
            const double sc    = meta.std_on ? (g_active ? (-g_rms) : 0.0) : (-1.0);
            const double a0 = sc * g_cur[0], a1 = sc * g_cur[1], a2 = sc * g_cur[2];
            if((phi_p == phi_p) && fabs(phi_p) <= 1.0e100 &&
               (a0 == a0) && fabs(a0) <= 1.0e100 &&
               (a1 == a1) && fabs(a1) <= 1.0e100 &&
               (a2 == a2) && fabs(a2) <= 1.0e100) {
                if(d_phi) {d_phi[q] = phi_p;}
                aout[0] = a0; aout[1] = a1; aout[2] = a2;
                d_ood_ok[q] = 1u;
            } else {
                if(d_phi) {d_phi[q] = 0.0;}
                aout[0] = 0.0; aout[1] = 0.0; aout[2] = 0.0;
                d_ood_ok[q] = 0u;
            }
        }
    };

    int team_sz = kExecIsDevice ? 128 : 1;
    if(kExecIsDevice) {
        TeamPol probe_pol(ex, 1, Kokkos::AUTO());
        probe_pol.set_scratch_size(0, Kokkos::PerTeam(shmem_bytes));
        const int vmax = std::max(1, probe_pol.team_size_max(fast_kernel, Kokkos::ParallelForTag()));
        team_sz = std::min(128, vmax);
    }
    const int n_teams = static_cast<int>(std::max<uint64_t>(1ULL, std::min<uint64_t>(
        (n_queries + static_cast<uint64_t>(team_sz) - 1ULL) / static_cast<uint64_t>(team_sz),
        kExecIsDevice ? 4096ULL : n_queries)));
    TeamPol pol(ex, n_teams, team_sz);
    if(kExecIsDevice) {pol.set_scratch_size(0, Kokkos::PerTeam(shmem_bytes));}
    Kokkos::parallel_for("ml_schema_pot_eval_fast_rev", pol, fast_kernel);
    return true;
}

} /* anonymous namespace */

bool eval_potential_batch_device(const SchemaModelLease &lease,
                                 const double *d_inputs,
                                 double *d_phi,
                                 double *d_neg_grad,
                                 uint8_t *d_ood_ok,
                                 uint64_t n_queries,
                                 double ood_pad_frac,
                                 const void *fg_exec_space)
{
    if(!lease.valid || !d_inputs || !d_neg_grad || !d_ood_ok || n_queries == 0) {return false;}
    if(lease.shape.spec.head != ml_schema::Head::Potential ||
       lease.shape.spec.derivative_inputs == 0ULL) {
        return false;
    }
    const ExecSpace &ex = fg_exec_space ? *static_cast<const ExecSpace *>(fg_exec_space) : ExecSpace();
    if(try_eval_potential_fast_reverse_device<32, 6>(
           lease, d_inputs, d_phi, d_neg_grad, d_ood_ok, n_queries, ood_pad_frac, ex)) {
        return true;
    }
    if(try_eval_potential_fast_reverse_device<64, 8>(
           lease, d_inputs, d_phi, d_neg_grad, d_ood_ok, n_queries, ood_pad_frac, ex)) {
        return true;
    }
    const uint64_t D_in    = lease.shape.spec.input;
    const uint64_t d_deriv = lease.shape.spec.derivative_inputs;
    const uint64_t n_ch    = 1ULL + d_deriv;
    const uint64_t nl      = lease.shape.layers.count;
    const uint64_t mw      = std::max<uint64_t>(lease.shape.max_width, D_in);
    const double pad       = (ood_pad_frac > 0.0) ? ood_pad_frac : 0.0;
    const bool std_on      = (lease.standardize_outputs && lease.d_aux != nullptr &&
                              lease.std_aux_offset + 4ULL <= lease.shape.auxiliary);
    const uint64_t std_off = lease.std_aux_offset;

    using TeamPol = Kokkos::TeamPolicy<ExecSpace>;
    using TeamMem = typename TeamPol::member_type;
    const size_t scr_elems = static_cast<size_t>(2ULL * n_ch * mw);
    const size_t scr_bytes = scr_elems * sizeof(double);
    const bool use_shmem   = (kExecIsDevice && scr_bytes <= 32768u);
    const uint64_t n_teams = std::min<uint64_t>(n_queries, use_shmem ? 16384ULL : 2048ULL);
    Kokkos::View<double*, ExecSpace> d_fallback_scr;
    if(!use_shmem) {
        try {
            d_fallback_scr = Kokkos::View<double*, ExecSpace>(
                Kokkos::view_alloc(ex, Kokkos::WithoutInitializing, "ml_schema_pot_eval_fb"),
                static_cast<size_t>(n_teams * 2ULL * n_ch * mw));
        } catch(...) {
            return false;
        }
    }
    double *fb_scr = use_shmem ? nullptr : d_fallback_scr.data();
    const double *d_par   = lease.d_params;
    const double *d_aux   = lease.d_aux;
    if(!d_aux) {
        for(uint64_t l = 0; l < lease.shape.layers.count; l++) {
            const auto lk = lease.shape.layers.data[l].spec.kind;
            if(lk == ml_schema::LayerKind::Affine || lk == ml_schema::LayerKind::MultiAsinhRadial) {return false;}
        }
    }
    const double *d_lo    = lease.d_lower;
    const double *d_hi    = lease.d_upper;
    const ml_schema::Layer *d_lay = lease.d_layers;

    TeamPol epol(ex, static_cast<int>(n_teams), Kokkos::AUTO());
    if(use_shmem) {epol.set_scratch_size(0, Kokkos::PerTeam(scr_bytes));}
    auto pot_eval_kernel = KOKKOS_LAMBDA(const TeamMem &team) {
            const uint64_t lane = static_cast<uint64_t>(team.league_rank());
            double *buf_a = nullptr;
            if(use_shmem) {
                Kokkos::View<double*, typename ExecSpace::scratch_memory_space,
                             Kokkos::MemoryTraits<Kokkos::Unmanaged>> scr(team.team_scratch(0), scr_elems);
                buf_a = scr.data();
            } else {
                buf_a = fb_scr + lane * 2ULL * n_ch * mw;
            }
            double *buf_b = buf_a + n_ch * mw;
            const double phi_mu   = std_on ? d_aux[std_off + 0ULL] : 0.0;
            const double g_rms    = std_on ? d_aux[std_off + 1ULL] : 1.0;
            const bool   g_active = (!std_on) || (d_aux[std_off + 2ULL] > 0.5);

            for(uint64_t q = lane; q < n_queries; q += n_teams) {
                const double *xin = d_inputs + q * D_in;
                double *aout      = d_neg_grad + q * d_deriv;

                int ood_cnt = 0;
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, D_in),
                    [&](const uint64_t d, int &loc_ood) {
                        const double v = xin[d];
                        bool d_ok = (v == v) && (fabs(v) <= 1.0e100);
                        if(d_ok && d_lo && d_hi) {
                            const double lo = d_lo[d], hi = d_hi[d];
                            const double span = hi - lo;
                            const double scale_ref = (fabs(lo) > fabs(hi)) ? fabs(lo) : fabs(hi);
                            const double rel_tol   = 1.0e-4 * scale_ref;
                            const double zero_m    = (rel_tol > 1.0e-9) ? rel_tol : 1.0e-9;
                            const double span_thr  = 1.0e-12 * ((scale_ref > 1.0) ? scale_ref : 1.0);
                            const double pad_m     = pad * span;
                            const double margin    = (span > span_thr && pad_m > zero_m) ? pad_m : zero_m;
                            if(v < lo - margin || v > hi + margin) {d_ok = false;}
                        }
                        if(!d_ok) {loc_ood++;}
                        buf_a[d] = d_ok ? v : 0.0;
                        for(uint64_t dr = 0; dr < d_deriv; dr++) {
                            buf_a[(1ULL + dr) * mw + d] = (d == dr) ? 1.0 : 0.0;
                        }
                    }, ood_cnt);
                if(ood_cnt > 0) {
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        if(d_phi) {d_phi[q] = 0.0;}
                        for(uint64_t dr = 0; dr < d_deriv; dr++) {aout[dr] = 0.0;}
                        d_ood_ok[q] = 0u;
                    });
                    team.team_barrier();
                    continue;
                }
                team.team_barrier();

                double *cur = buf_a;
                double *nxt = buf_b;
                for(uint64_t l = 0; l < nl; l++) {
                    const ml_schema::Layer L = d_lay[l];
                    const ml_schema::math::Tile in_tile{0ULL, L.spec.input};
                    if(L.spec.kind == ml_schema::LayerKind::Affine && d_aux) {
                        const double *mean = d_aux + L.aux_offset;
                        const double *inv  = mean + L.spec.input;
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, L.spec.input),
                            [&](const uint64_t i) {
                                const double mu = mean[i], iv = inv[i];
                                nxt[i] = ml_schema::math::affine_d012(cur[i], mu, iv).value;
                                for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                    nxt[(1ULL + dr) * mw + i] = iv * cur[(1ULL + dr) * mw + i];
                                }
                            });
                    } else if(L.spec.kind == ml_schema::LayerKind::AsinhRadial) {
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            const double xv[3] = {cur[0], cur[1], cur[2]};
                            double q[4], J[4][3];
                            ml_schema::math::asinh_radial_3to4(xv, q, J);
                            for(int o = 0; o < 4; o++) {
                                nxt[o] = q[o];
                                for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                    double dq = 0.0;
                                    for(int j = 0; j < 3; j++) {dq += J[o][j] * cur[(1ULL + dr) * mw + (uint64_t)j];}
                                    nxt[(1ULL + dr) * mw + (uint64_t)o] = dq;
                                }
                            }
                        });
                    } else if(L.spec.kind == ml_schema::LayerKind::MultiAsinhRadial && d_aux) {
                        const double *anc_base = d_aux + L.aux_offset;
                        const uint64_t n_anc   = L.spec.frequencies;
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_anc),
                            [&](const uint64_t m) {
                                const double *anc  = anc_base + 4ULL * m;
                                const double xv[3] = {cur[0], cur[1], cur[2]};
                                double q[4], J[4][3];
                                ml_schema::math::asinh_radial_shifted_3to4(xv, anc, anc[3], q, J);
                                for(int o = 0; o < 4; o++) {
                                    const uint64_t out_idx = 4ULL * m + (uint64_t)o;
                                    nxt[out_idx] = q[o];
                                    for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                        double dq = 0.0;
                                        for(int j = 0; j < 3; j++) {dq += J[o][j] * cur[(1ULL + dr) * mw + (uint64_t)j];}
                                        nxt[(1ULL + dr) * mw + out_idx] = dq;
                                    }
                                }
                            });
                    } else if(L.spec.kind == ml_schema::LayerKind::Fourier ||
                              L.spec.kind == ml_schema::LayerKind::FourierDamped) {
                        const bool damped = (L.spec.kind == ml_schema::LayerKind::FourierDamped);
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, L.spec.output),
                            [&](const uint64_t o) {
                                const auto ff = ml_schema::math::fourier_feature(o, L.spec.input);
                                if(ff.identity) {
                                    nxt[o] = cur[ff.input];
                                    for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                        nxt[(1ULL + dr) * mw + o] = cur[(1ULL + dr) * mw + ff.input];
                                    }
                                } else {
                                    const auto fd = damped
                                        ? ml_schema::math::fourier_damped_d012(cur[ff.input], ff.frequency, ff.cosine)
                                        : ml_schema::math::fourier_d012(cur[ff.input], ff.frequency, ff.cosine);
                                    nxt[o] = fd.value;
                                    for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                        nxt[(1ULL + dr) * mw + o] = fd.first * cur[(1ULL + dr) * mw + ff.input];
                                    }
                                }
                            });
                    } else {
                        const double *W = d_par + L.parameter_offset;
                        const double *b = W + L.spec.output * L.spec.input;
                        const uint64_t l_in = L.spec.input;
                        const bool is_res = (L.spec.kind == ml_schema::LayerKind::Residual);
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, L.spec.output),
                            [&](const uint64_t o) {
                                double z = b[o];
                                ml_schema::math::dense_forward_partial(W + o * l_in, cur, in_tile, z);
                                const auto act = ml_schema::math::activation_d012(L.spec.activation, z);
                                nxt[o] = is_res
                                       ? ml_schema::math::dense_finalize(act, cur[o])
                                       : ml_schema::math::dense_finalize(act);
                                const double *wrow = W + o * l_in;
                                for(uint64_t dr = 0; dr < d_deriv; dr++) {
                                    double dz = 0.0;
                                    for(uint64_t k = 0; k < l_in; k++) {dz += wrow[k] * cur[(1ULL + dr) * mw + k];}
                                    nxt[(1ULL + dr) * mw + o] = is_res
                                                              ? (cur[(1ULL + dr) * mw + o] + act.first * dz)
                                                              : (act.first * dz);
                                }
                            });
                    }
                    team.team_barrier();
                    double *tmp = cur; cur = nxt; nxt = tmp;
                }

                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    bool ok = true;
                    const double phi_p = std_on ? (g_active ? (phi_mu + g_rms * cur[0]) : phi_mu) : cur[0];
                    if(!(phi_p == phi_p) || fabs(phi_p) > 1.0e100) {ok = false;}
                    for(uint64_t dr = 0; ok && dr < d_deriv; dr++) {
                        const double dp = cur[(1ULL + dr) * mw];
                        const double ap = std_on ? (g_active ? (-g_rms * dp) : 0.0) : (-dp);
                        if(!(ap == ap) || fabs(ap) > 1.0e100) {ok = false; break;}
                    }
                    if(ok) {
                        if(d_phi) {d_phi[q] = phi_p;}
                        for(uint64_t dr = 0; dr < d_deriv; dr++) {
                            const double dp = cur[(1ULL + dr) * mw];
                            aout[dr] = std_on ? (g_active ? (-g_rms * dp) : 0.0) : (-dp);
                        }
                        d_ood_ok[q] = 1u;
                    } else {
                        if(d_phi) {d_phi[q] = 0.0;}
                        for(uint64_t dr = 0; dr < d_deriv; dr++) {aout[dr] = 0.0;}
                        d_ood_ok[q] = 0u;
                    }
                });
                team.team_barrier();
            }
        };
    if(kExecIsDevice) {
        const int vmax = std::max(1, epol.team_size_max(pot_eval_kernel, Kokkos::ParallelForTag()));
        const int want = (mw <= 64ULL) ? 64 : 128;
        epol = TeamPol(ex, static_cast<int>(n_teams), std::min(want, vmax));
        if(use_shmem) {epol.set_scratch_size(0, Kokkos::PerTeam(scr_bytes));}
    }
    Kokkos::parallel_for("ml_schema_pot_eval_batch", epol, pot_eval_kernel);
    if(!use_shmem && kExecIsDevice) {ex.fence("ml_schema_pot_eval_fb");}
    return true;
}

/* ============================================================================
 * Companion v3 Checkpoint Sidecar Serialization & Telemetry
 * ============================================================================ */

struct SidecarHeader {
    char     magic[8]; /* "GMLSCS3\0" */
    uint32_t version;  /* 3 */
    uint32_t n_slots;
    uint64_t v3_bytes;
    uint64_t checksum;
};

bool save_v3_and_sidecar(FILE *fd)
{
    if(!fd) {return false;}
    std::vector<ml_schema::RecordEnvelope> envs;
    std::vector<SidecarSlotState> sc_list;
    for(const auto &sl : g_slots) {
        const auto &op = g_ops[static_cast<size_t>(sl.op_id)];
        SidecarSlotState sc{};
        std::strncpy(sc.op_name, op.spec.name, sizeof(sc.op_name) - 1);
        sc.slot_id             = sl.slot_id;
        sc.owner_rank          = sl.owner_rank;
        sc.holdout_mode        = static_cast<uint32_t>(sl.holdout_mode);
        sc.collecting_train    = sl.collecting_train ? 1u : 0u;
        sc.has_split_tick      = sl.has_split_tick ? 1u : 0u;
        sc.split_tick          = sl.split_tick;
        sc.gap_steps           = sl.gap_steps;
        sc.durable_attempt_watermark = sl.durable_attempt_watermark;
        sc.sim_incarnation     = sl.sim_incarnation;
        sc.sampling_epoch      = sl.sampling_epoch;
        sc.rule_generation     = sl.rule_generation;
        sc.logical_shape_epoch = op.logical_shape_epoch;
        sc.shape_hash          = op.agreed_shape.view().hash;
        sc.model_generation    = sl.published_gen;
        sc.last_committed_token = sl.last_committed_req_tok;
        sc.published_cert_mask = sl.published_cert_mask;
        sc.validation_policy_hash = sl.published_policy_hash;
        sc.split_time          = sl.has_split_tick ? sl.split_time : 0.0; /* NEVER overwritten with All.Time! */
        sc.time_begin          = sl.time_begin;
        sc.timebase_interval   = sl.timebase_interval;
        sc.cum_mixed_excl      = sl.cum_mixed_excl;
        sc.cum_offered_pop     = sl.cum_offered_pop;
        sc_list.push_back(sc);

        if(sl.active_pub_idx >= 0 && sl.published[sl.active_pub_idx].occupied) {
            const auto &ps = sl.published[sl.active_pub_idx];
            ml_schema::RecordEnvelope env{};
            env.format = ml_schema::RecordFormat::Canonical;
            env.canonical.name  = op.spec.name;
            env.canonical.shape = op.agreed_shape;
            env.canonical.identity = ps.header.identity;
            env.canonical.last_request = sl.last_committed_req_tok;
            env.canonical.adam_step    = (sl.owner_rank == g_my_rank) ? sl.work_adam_step : 0ULL;
            env.canonical.metadata.tick     = ps.header.tick;
            env.canonical.metadata.topology = ps.header.topology;
            env.canonical.metadata.frame    = ps.host_frame;
            env.canonical.metadata.lower    = ps.host_lower;
            env.canonical.metadata.upper    = ps.host_upper;
            env.canonical.auxiliary         = ps.host_aux;
            env.canonical.parameters        = ps.host_params;
            if(sl.owner_rank == g_my_rank && sl.keep_adam) {
                /* Sync device-resident Adam moments D2H at rare checkpoint save boundary */
                if(sl.active_backing && sl.dev_work_ready) {
                    const auto &ws = sl.active_backing->layout.slots[0].work;
                    unsigned char *abase = static_cast<unsigned char *>(sl.active_backing->arena_ptr());
                    const size_t np = static_cast<size_t>(ws.moment1.count);
                    if(np > 0 && abase) {
                        std::vector<double> m1(np, 0.0), m2(np, 0.0);
                        if(sl.active_backing->host_pinned) {
                            std::memcpy(m1.data(), slice_ptr(abase, ws.moment1), np * sizeof(double));
                            std::memcpy(m2.data(), slice_ptr(abase, ws.moment2), np * sizeof(double));
                        } else {
                            const ExecSpace cx{};
                            Kokkos::deep_copy(cx,
                                Kokkos::View<double*, HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(m1.data(), np),
                                Kokkos::View<const double*, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(slice_ptr(abase, ws.moment1), np));
                            Kokkos::deep_copy(cx,
                                Kokkos::View<double*, HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(m2.data(), np),
                                Kokkos::View<const double*, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(slice_ptr(abase, ws.moment2), np));
                            cx.fence("ml_save_moments_d2h");
                        }
                        env.canonical.moment1 = std::move(m1);
                        env.canonical.moment2 = std::move(m2);
                    }
                } else {
                    env.canonical.moment1 = sl.work_m1;
                    env.canonical.moment2 = sl.work_m2;
                }
            }
            envs.push_back(std::move(env));
        }
    }

    std::vector<unsigned char> v3_blob;
    if(!envs.empty()) {
        if(ml_schema::encode_v3(
               ml_schema::Span<const ml_schema::RecordEnvelope>{envs.data(), static_cast<uint64_t>(envs.size())},
               v3_blob) != ml_schema::Status::Ready) {
            return false;
        }
    }

    SidecarHeader sh{};
    std::memcpy(sh.magic, "GMLSCS3", 8);
    sh.version  = 4u;
    sh.n_slots  = static_cast<uint32_t>(sc_list.size());
    sh.v3_bytes = static_cast<uint64_t>(v3_blob.size());
    uint64_t h = ml_fnv1a64_bytes(sc_list.data(), sc_list.size() * sizeof(SidecarSlotState));
    if(!v3_blob.empty()) {h = ml_fnv1a64_bytes(v3_blob.data(), v3_blob.size(), h);}
    sh.checksum = h;

    if(std::fwrite(&sh, sizeof(sh), 1, fd) != 1) {return false;}
    if(!sc_list.empty() && std::fwrite(sc_list.data(), sizeof(SidecarSlotState), sc_list.size(), fd) != sc_list.size()) {return false;}
    if(!v3_blob.empty() && std::fwrite(v3_blob.data(), 1, v3_blob.size(), fd) != v3_blob.size()) {return false;}
    return true;
}

/* Legacy v3 sidecar slot record (pre-463886bd0 layout, no validation_policy_hash). */
struct SidecarSlotStateV3 {
    char     op_name[32]{};
    int32_t  slot_id               = 0;
    int32_t  owner_rank            = 0;
    uint32_t holdout_mode          = 0;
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
};
static_assert(sizeof(SidecarSlotStateV3) == sizeof(SidecarSlotState) - sizeof(uint64_t),
              "SidecarSlotStateV3 layout mismatch");

bool load_v3_and_sidecar_staged(FILE *fd, bool saw_eof)
{
    g_staged_sidecar.clear();
    g_staged_v3_records.clear();
    g_has_staged_v3        = false;
    g_v3_manifest_verified = false;
    if(saw_eof || !fd) {return true;}

    const long pos0 = std::ftell(fd);
    SidecarHeader sh{};
    if(std::fread(&sh, sizeof(sh), 1, fd) != 1 || std::memcmp(sh.magic, "GMLSCS3", 8) != 0) {
        /* Backward-compatible rewind: older restart files have GMLD or EOF right after GML2 */
        if(pos0 >= 0) {std::fseek(fd, pos0, SEEK_SET);}
        return true;
    }
    if((sh.version != 3u && sh.version != 4u) ||
       sh.n_slots > static_cast<uint32_t>(ML_SCHEMA_MAX_SLOTS_TOTAL)) {
        return false;
    }
    std::vector<SidecarSlotState> sc_list(sh.n_slots);
    std::vector<unsigned char> v3_blob(static_cast<size_t>(sh.v3_bytes));
    uint64_t h = 0ULL;
    if(sh.version == 4u) {
        if(sh.n_slots > 0 && std::fread(sc_list.data(), sizeof(SidecarSlotState), sh.n_slots, fd) != sh.n_slots) {
            return false;
        }
        if(sh.v3_bytes > 0 && std::fread(v3_blob.data(), 1, static_cast<size_t>(sh.v3_bytes), fd) != static_cast<size_t>(sh.v3_bytes)) {
            return false;
        }
        h = ml_fnv1a64_bytes(sc_list.data(), sc_list.size() * sizeof(SidecarSlotState));
    } else {
        std::vector<SidecarSlotStateV3> v3_list(sh.n_slots);
        if(sh.n_slots > 0 && std::fread(v3_list.data(), sizeof(SidecarSlotStateV3), sh.n_slots, fd) != sh.n_slots) {
            return false;
        }
        if(sh.v3_bytes > 0 && std::fread(v3_blob.data(), 1, static_cast<size_t>(sh.v3_bytes), fd) != static_cast<size_t>(sh.v3_bytes)) {
            return false;
        }
        h = ml_fnv1a64_bytes(v3_list.data(), v3_list.size() * sizeof(SidecarSlotStateV3));
        for(uint32_t i = 0; i < sh.n_slots; ++i) {
            const SidecarSlotStateV3 &old = v3_list[i];
            SidecarSlotState &cur = sc_list[i];
            std::memcpy(cur.op_name, old.op_name, sizeof(cur.op_name));
            cur.slot_id                   = old.slot_id;
            cur.owner_rank                = old.owner_rank;
            cur.holdout_mode              = old.holdout_mode;
            cur.collecting_train          = old.collecting_train;
            cur.has_split_tick            = old.has_split_tick;
            cur.reserved_pad              = old.reserved_pad;
            cur.split_tick                = old.split_tick;
            cur.gap_steps                 = old.gap_steps;
            cur.durable_attempt_watermark = old.durable_attempt_watermark;
            cur.sim_incarnation           = old.sim_incarnation;
            cur.sampling_epoch            = old.sampling_epoch;
            cur.rule_generation           = old.rule_generation;
            cur.logical_shape_epoch       = old.logical_shape_epoch;
            cur.shape_hash                = old.shape_hash;
            cur.model_generation          = old.model_generation;
            cur.last_committed_token      = old.last_committed_token;
            /* Legacy v3 has no validation_policy_hash: invalidate certificates and force cold retraining. */
            cur.published_cert_mask       = 0ULL;
            cur.split_time                = old.split_time;
            cur.time_begin                = old.time_begin;
            cur.timebase_interval         = old.timebase_interval;
            cur.cum_mixed_excl            = old.cum_mixed_excl;
            cur.cum_offered_pop           = old.cum_offered_pop;
            cur.validation_policy_hash    = 0ULL;
        }
    }
    if(!v3_blob.empty()) {h = ml_fnv1a64_bytes(v3_blob.data(), v3_blob.size(), h);}
    if(h != sh.checksum) {return false;}

    if(!v3_blob.empty()) {
        if(ml_schema::decode_v3(
               ml_schema::Span<const unsigned char>{v3_blob.data(), static_cast<uint64_t>(v3_blob.size())},
               g_staged_v3_records) != ml_schema::Status::Ready) {
            return false;
        }
    }
    g_staged_sidecar.swap(sc_list);
    g_has_staged_v3 = true;
    return true;
}

bool after_restart_read_collective(MPI_Comm comm)
{
    int have_loc = g_has_staged_v3 ? 1 : 0, have_any = 0;
    MPI_Allreduce(&have_loc, &have_any, 1, MPI_INT, MPI_MAX, comm);
    if(!have_any) {return true;}

    /* Verify canonical restore manifest (matching slot, shape, generation, content_hash, last_request)
     * identically across ALL ranks BEFORE enqueuing any upload (missing/mismatched sidecar = uniform fail). */
    struct MatchedRestore {
        size_t   gs;
        uint64_t shape_hash;
        uint64_t gen;
        uint64_t content_hash;
        uint64_t last_req;
        const ml_schema::RecordEnvelope *env;
    };
    std::vector<MatchedRestore> matched;
    uint64_t man_hash = 14695981039346656037ULL;
    auto mix_u64 = [&](uint64_t v) {
        man_hash = ml_fnv1a64_bytes(&v, sizeof(v), man_hash);
    };
    if(g_has_staged_v3) {
        for(size_t gs = 0; gs < g_slots.size(); gs++) {
            const SchemaSlotState &sl = g_slots[gs];
            const auto &op = g_ops[static_cast<size_t>(sl.op_id)];
            if(op.deferred) {continue;}
            for(const auto &env : g_staged_v3_records) {
                if(env.format != ml_schema::RecordFormat::Canonical) {continue;}
                if(env.canonical.name == op.spec.name &&
                   static_cast<int>(env.canonical.identity.slot) == sl.slot_id &&
                   env.canonical.shape.view().hash == op.agreed_shape.view().hash) {
                    MatchedRestore mr{
                        gs,
                        env.canonical.shape.view().hash,
                        env.canonical.identity.model_generation,
                        env.canonical.identity.content_hash,
                        env.canonical.last_request,
                        &env
                    };
                    matched.push_back(mr);
                    mix_u64(static_cast<uint64_t>(mr.gs));
                    mix_u64(mr.shape_hash);
                    mix_u64(mr.gen);
                    mix_u64(mr.content_hash);
                    mix_u64(mr.last_req);
                    break;
                }
            }
        }
    }
    uint64_t root_man[3] = {
        static_cast<uint64_t>(have_loc),
        static_cast<uint64_t>(matched.size()),
        man_hash
    };
    MPI_Bcast(root_man, 3, MPI_UINT64_T, 0, comm);
    int man_ok_loc = (static_cast<uint64_t>(have_loc) == root_man[0] &&
                      static_cast<uint64_t>(matched.size()) == root_man[1] &&
                      man_hash == root_man[2] &&
                      root_man[0] == 1ULL) ? 1 : 0;
    int man_ok_all = 0;
    MPI_Allreduce(&man_ok_loc, &man_ok_all, 1, MPI_INT, MPI_LAND, comm);
    if(!man_ok_all) {
        g_staged_v3_records.clear();
        g_has_staged_v3        = false;
        g_v3_manifest_verified = false;
        return false;
    }

    g_v3_manifest_verified = true;
    /* In production RestartFlag=1 (begrun.cc:452), after_restart_read_collective runs BEFORE
     * ml_engine_init_runtime (begrun.cc:1013) allocates active_backing. Defer GPU upload to
     * init_runtime_collective() unless runtime backings are already allocated (self-test). */
    if(!g_runtime_called) {
        return true;
    }
    return restore_staged_v3_to_backings(comm);
}

static bool restore_staged_v3_to_backings(MPI_Comm comm)
{
    if(!g_has_staged_v3 || !g_v3_manifest_verified) {return true;}
    struct PendingRestore {
        size_t   gs;
        uint64_t gen;
        uint64_t last_req;
        const ml_schema::RecordEnvelope *env;
    };
    std::vector<PendingRestore> restored;
    int local_ok = 1;

    for(size_t gs = 0; gs < g_slots.size(); gs++) {
        SchemaSlotState &sl = g_slots[gs];
        const auto &op = g_ops[static_cast<size_t>(sl.op_id)];
        if(op.deferred) {continue;}
        const ml_schema::RecordEnvelope *matched_env = nullptr;
        for(const auto &env : g_staged_v3_records) {
            if(env.format != ml_schema::RecordFormat::Canonical) {continue;}
            if(env.canonical.name == op.spec.name &&
               static_cast<int>(env.canonical.identity.slot) == sl.slot_id &&
               env.canonical.shape.view().hash == op.agreed_shape.view().hash) {
                matched_env = &env;
                break;
            }
        }
        if(!matched_env) {continue;}
        const auto &env = *matched_env;
        if(!sl.active_backing) {
            local_ok = 0;
            continue;
        }
        PublishedRingSlot &ps = sl.published[0];
        ps.host_params = env.canonical.parameters;
        ps.host_aux    = env.canonical.auxiliary;
        ps.host_lower  = env.canonical.metadata.lower;
        ps.host_upper  = env.canonical.metadata.upper;
        ps.host_frame  = env.canonical.metadata.frame;
        ps.semantic    = SharedSemanticIdentity{
            static_cast<uint64_t>(sl.op_id), static_cast<uint64_t>(sl.slot_id),
            op.logical_shape_epoch, env.canonical.identity.model_generation,
            env.canonical.identity.content_hash, env.canonical.identity.hash_version,
            op.agreed_shape.view().hash
        };
        ps.local = LocalBackingIdentity{
            sl.active_backing->resource_generation,
            sl.active_backing->buffer_generation,
            0
        };
        ps.header.identity = env.canonical.identity;
        ps.header.identity.operator_id         = ps.semantic.operator_id;
        ps.header.identity.slot                = ps.semantic.slot;
        ps.header.identity.logical_shape_epoch = ps.semantic.logical_shape_epoch;
        ps.header.identity.resource_generation = ps.local.resource_generation;
        ps.header.identity.buffer_generation   = ps.local.buffer_generation;
        ps.header.tick     = env.canonical.metadata.tick;
        ps.header.topology = env.canonical.metadata.topology;
        ps.occupied        = false;
        ps.refcount        = 0;
        const ExecSpace &rx = schema_bg_exec();
        if(!upload_published_ring_slot_async(sl, op, 0, rx)) {
            local_ok = 0;
            continue;
        }
        /* Startup-only restart restore: blocking event synchronize (zero spin-wait) */
        if(sl.pub_h2d_ev.synchronize() == 0) {
            sl.pub_h2d_local_busy = false;
            sl.pub_h2d_ev_valid   = false;
            sl.pub_h2d_dst_idx    = -1;
            restored.push_back(PendingRestore{
                gs, env.canonical.identity.model_generation, env.canonical.last_request, matched_env
            });
        } else {
            sl.pub_h2d_local_ev_err = true;
            sl.quarantined          = true;
            local_ok                = 0;
        }
    }

    int all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_LAND, comm);
    if(all_ok) {
        const ExecSpace &rx = schema_bg_exec();
        for(const auto &pr : restored) {
            SchemaSlotState &sl = g_slots[pr.gs];
            const auto &op = g_ops[static_cast<size_t>(sl.op_id)];
            if(!sl.has_pending_restart_sidecar && !g_staged_sidecar.empty()) {
                for(const auto &sc : g_staged_sidecar) {
                    if(sl.slot_id == sc.slot_id && std::strcmp(op.spec.name, sc.op_name) == 0) {
                        sl.has_pending_restart_sidecar = true;
                        sl.pending_restart_cert_mask   = sc.published_cert_mask;
                        sl.pending_restart_policy_hash = sc.validation_policy_hash;
                        break;
                    }
                }
            }
            const uint64_t cur_policy_hash = compute_validation_policy_hash(op, sl);
            const bool policy_ok = (sl.pending_restart_policy_hash != 0ULL &&
                                    sl.pending_restart_policy_hash == cur_policy_hash);
            if(policy_ok) {
                sl.published[0].occupied  = true;
                sl.active_pub_idx         = 0;
                sl.published_gen          = pr.gen;
                sl.last_committed_req_tok = pr.last_req;
                sl.published_cert_mask    = sl.pending_restart_cert_mask;
                sl.published_policy_hash  = sl.pending_restart_policy_hash;
            } else {
                /* Reject stale deployment authority and force cold-start retraining (keep_adam=false)
                 * while preserving last_committed_req_tok and safe model ownership. */
                sl.published[0].occupied  = false;
                sl.active_pub_idx         = -1;
                sl.published_gen          = 0;
                sl.last_committed_req_tok = pr.last_req;
                sl.published_cert_mask    = 0;
                sl.published_policy_hash  = 0;
            }
            sl.has_pending_restart_sidecar = false;
            sl.pending_restart_policy_hash = 0;
            sl.pending_restart_cert_mask   = 0;
            sl.work_params            = pr.env->canonical.parameters;
            sl.work_aux               = pr.env->canonical.auxiliary;
            sl.work_lower             = pr.env->canonical.metadata.lower;
            sl.work_upper             = pr.env->canonical.metadata.upper;
            sl.work_frame             = pr.env->canonical.metadata.frame;
            if(policy_ok && sl.owner_rank == g_my_rank && !sl.owner_changed_on_restart &&
               pr.env->canonical.moment1.size() == sl.work_params.size() &&
               pr.env->canonical.moment2.size() == sl.work_params.size()) {
                sl.work_m1        = pr.env->canonical.moment1;
                sl.work_m2        = pr.env->canonical.moment2;
                sl.work_adam_step = pr.env->canonical.adam_step;
                sl.keep_adam      = (sl.work_adam_step > 0);
            } else if(!policy_ok) {
                sl.keep_adam      = false;
            }
            sync_work_host_to_device(sl, op, rx);
            rx.fence("ml_restart_work_h2d");
        }
    }
    g_staged_v3_records.clear();
    g_has_staged_v3        = false;
    g_v3_manifest_verified = false;
    return (all_ok == 1);
}

void get_stats(SchemaEngineStats &out) {out = g_stats;}

void print_summary_rank0(MPI_Comm comm)
{
    if(g_ops.empty()) {return;}
    long long loc[16] = {
        g_stats.arena_deferred, g_stats.retire_table_defers, g_stats.stage_drops,
        g_stats.send_drops, g_stats.digest_mismatch, g_stats.strata_uncert_gt_n,
        g_stats.freeze_passes_run, g_stats.freeze_attempts_ok, g_stats.freeze_attempts_fail,
        g_stats.train_steps_done, g_stats.val_attempts_pass, g_stats.val_attempts_fail,
        g_stats.pub_committed, g_stats.split_tick_advances,
        g_stats.remote_rows_ingested, g_stats.context_mismatch_drops
    };
    long long glob[16] = {0};
    MPI_Reduce(loc, glob, 16, MPI_LONG_LONG, MPI_SUM, 0, comm);
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    if(rank == 0) {
        std::printf(
            "ML_ENGINE_SCHEMA summary: shape_ladder_level=%d host_pinned_ranks=%d "
            "arena_deferred=%lld retire_table_defers=%lld stage_drops=%lld send_drops=%lld "
            "digest_mismatch=%lld strata_uncert_gt_n=%lld holdout_mode=%u "
            "freeze(passes=%lld ok=%lld fail=%lld) train_steps=%lld val(ok=%lld fail=%lld) "
            "pub_committed=%lld split_adv=%lld remote_rows=%lld ctx_drops=%lld\n",
            g_stats.shape_ladder_level, g_stats.host_pinned_ranks,
            glob[0], glob[1], glob[2], glob[3], glob[4], glob[5], g_stats.holdout_mode,
            glob[6], glob[7], glob[8], glob[9], glob[10], glob[11], glob[12], glob[13], glob[14], glob[15]);
        std::fflush(stdout);
    }
}

/* ============================================================================
 * 2CPU + 2CUDA Self-Test Suite
 * ============================================================================ */

#ifdef ML_ENGINE_ENABLE_SELF_TESTS

void test_set_inject_fifo_order(int gslot, int mode)
{
    if(gslot >= 0 && gslot < ML_SCHEMA_MAX_SLOTS_TOTAL) {
        g_test_inject_fifo_order[gslot] = mode;
    }
}

void test_set_inject_pub_upload_fail(int gslot, int fail_rank)
{
    if(gslot >= 0 && gslot < ML_SCHEMA_MAX_SLOTS_TOTAL) {
        g_test_inject_pub_upload_fail[gslot] = fail_rank;
    }
}

bool self_test_phase41_all(MPI_Comm comm)
{
    int rank = 0, ntasks = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &ntasks);
    auto all_ok = [comm, rank](int ok, const char *tag = "") -> bool {
        int g = 0;
        MPI_Allreduce(&ok, &g, 1, MPI_INT, MPI_MIN, comm);
        if(g != 1 && ok == 0) {
            std::printf("SELF_TEST_FAIL rank=%d step=%s\n", rank, tag);
            std::fflush(stdout);
        }
        return g == 1;
    };

    /* Test 1: Tag packing + TemporalBlock overflow-checked classification + coarsest-bin gate */
    int ok = 1;
    {
        int bm = 0, em = 0;
        if(!compute_tag_packing(32767, ML_SCHEMA_MAX_SLOTS_TOTAL, 4, 4, bm, em)) {ok = 0;}
        const int t0 = pack_transport_tag(0, 15, 63, 3, bm, em);
        const int t1 = pack_transport_tag(1, 15, 63, 3, bm, em);
        if(t0 < 0 || t1 < 0 || t0 == t1 || t1 > 32767) {ok = 0;}
        if(classify_temporal_block_row(100, 0, 200, 4) != 0) {ok = 0;}
        if(classify_temporal_block_row(100, 50, 150, 4) != 1) {ok = 0;}
        if(classify_temporal_block_row(150, 50, 150, 4) != 0) {ok = 0;} /* gap row */
        if(classify_temporal_block_row(350, 50, 150, 4) != 2) {ok = 0;} /* holdout */
        if(classify_temporal_block_row(UINT64_MAX - 10, 50, 150, 4) != 0) {ok = 0;} /* overflow safe */
        if(classify_temporal_block_row(UINT64_MAX, 1, 0, 4) != 0) {ok = 0;} /* unrepresentable endpoint on holdout branch */
        if(classify_temporal_block_row(150, 10, 150, 0) != 2) {ok = 0;} /* gap_steps=0 disjoint from end<=150 */
        /* Coarsest-bin (gap_steps+2)*dti_max gate */
        if(should_advance_split_tick(false, 0, 0, 1000, 4, 999999)) {ok = 0;}
        if(should_advance_split_tick(false, 10, 1024, 1000, 4, 1000 + 5 * 1024)) {ok = 0;}
        if(!should_advance_split_tick(false, 10, 1024, 1000, 4, 1000 + 6 * 1024)) {ok = 0;}
    }
    if(!all_ok(ok)) {return false;}

    /* Test 2: Restart tests (a)-(e) — Case 1 unchanged, Case 2 exact/clamped pow2, collecting_train, mismatch, routine TemporalBlock */
    {
        SidecarSlotState sc{};
        sc.holdout_mode = 1; sc.collecting_train = 0; sc.has_split_tick = 1;
        sc.split_tick = (1ULL << 52) + 17ULL; /* near 53-bit float boundary! */
        sc.time_begin = 0.01; sc.timebase_interval = 1.0e-18; sc.sim_incarnation = 7;
        sc.split_time = sc.time_begin + static_cast<double>(sc.split_tick) * sc.timebase_interval;
        /* (a) Unchanged timebase strictly after split_time -> exact bit-identical prev_split_tick + collecting_train=true */
        const auto ra = reconcile_split_tick_on_restart(sc, 0.01, 1.0e-18, sc.split_tick + 100ULL, 0, 7);
        if(ra.rcase != RestartCase::UnchangedTime || ra.prev_split_tick != sc.split_tick || !ra.collecting_train) {ok = 0;}
        /* (b) Power-of-two readjust_timebase (k=3, non-divisible low bits -> ceil_shift, and clamped to cur_ti) */
        const auto rb = reconcile_split_tick_on_restart(sc, 0.01, std::ldexp(1.0e-18, 3), sc.split_tick, 0, 7);
        const uint64_t exp_ceil = (sc.split_tick + 7ULL) >> 3;
        if(rb.rcase != RestartCase::Pow2Shift || rb.prev_split_tick != exp_ceil || !rb.collecting_train) {ok = 0;}
        const auto rb_clamp = reconcile_split_tick_on_restart(sc, 0.01, std::ldexp(1.0e-18, 3), exp_ceil - 5ULL, 0, 7);
        if(rb_clamp.rcase != RestartCase::Pow2Shift || rb_clamp.prev_split_tick != exp_ceil - 5ULL) {ok = 0;}
        /* (c) collecting_train==true restore */
        SidecarSlotState sc_ct = sc; sc_ct.collecting_train = 1; sc_ct.has_split_tick = 0; sc_ct.split_tick = 0;
        const auto rc = reconcile_split_tick_on_restart(sc_ct, 0.01, 1.0e-18, 5000ULL, 0, 7);
        if(rc.rcase != RestartCase::UnchangedTime || !rc.collecting_train || rc.prev_split_tick != 0) {ok = 0;}
        /* (d) split_time mismatch > 1e-12 -> Case 3 cold-start */
        SidecarSlotState sc_bad = sc; sc_bad.split_time *= 1.01;
        const auto rd = reconcile_split_tick_on_restart(sc_bad, 0.01, 1.0e-18, sc.split_tick + 100ULL, 0, 7);
        if(rd.rcase != RestartCase::ColdStart || !rd.cold_start_epoch || rd.prev_split_tick != 0) {ok = 0;}
    }
    if(!all_ok(ok, "test2_restart")) {return false;}

    /* Test 3: End-to-end wide schema op (D_in=20, H=64, D_out=12 > legacy ML_MAX_DIM=32 stride cap!)
     * covering NTask=1/2 owner-in-cohort, mid-FREEZE owner-local arrival, reverse-order FIFO/sealing/quarantine,
     * LineageHash -> COLLECTING_TRAIN -> gen1 rejected -> coarsest-bin gated advance -> gen2 published,
     * AND >= 1 MB above-eager mid-run transport_retain_local() safety! */
    finalize_transport_collective(comm, false);
    reset_all_for_test();

    SchemaOpSpec spec{};
    std::snprintf(spec.name, sizeof(spec.name), "phase41_wide_test");
    spec.shape_spec.input         = 20;
    spec.shape_spec.output        = 12;
    spec.shape_spec.value_targets = 12;
    spec.shape_spec.schema        = 41;
    spec.shape_spec.units         = 1;
    spec.shape_spec.context       = 1;
    spec.layers = {
        {ml_schema::LayerKind::Dense, ml_schema::Activation::Tanh,   20, 64, 0},
        {ml_schema::LayerKind::Dense, ml_schema::Activation::Linear, 64, 12, 0}
    };
    spec.n_global_target = 128;
    spec.n_slots         = 1;
    spec.n_strata        = 4;
    spec.gate_tol_med    = 2.0;
    spec.gate_tol_p95    = 4.0;
    spec.gate_tol_max    = 8.0;
    spec.learning_rate   = 0.02;

    const int op_id = register_schema_operator(spec, comm);
    if(op_id < 0 || !init_runtime_collective(comm, 0, 0.0, 1.0e-3, 100ULL, 0)) {ok = 0;}
    if(!all_ok(ok, "test3_init")) {return false;}

    /* Reverse-order FIFO + sealing + quarantine recovery test (b) */
    if(rank == 0) {
        SchemaSlotState &sl = g_slots[0];
        const uint64_t stride = g_ops[0].agreed_shape.view().sample_stride;
        std::vector<double> v(16 * stride, 0.1);
        std::vector<SampleRowMeta> m(16);
        for(int i = 0; i < 16; i++) {
            m[static_cast<size_t>(i)].observation = {1, 0, static_cast<uint64_t>(i + 1)};
            m[static_cast<size_t>(i)].group       = {1, 1, 0, static_cast<uint64_t>(i + 1)};
            m[static_cast<size_t>(i)].flags       = ml_freeze::Eligible;
            m[static_cast<size_t>(i)].weight      = 1.0;
        }
        test_set_inject_fifo_order(0, 1); /* entry 0 NOT_READY while entry 1 COMPLETE */
        const ExecSpace ex{};
        if(!enqueue_into_filling_stage(sl, v.data(), false, m.data(), 8, 0, -1, ex)) {ok = 0;}
        if(!enqueue_into_filling_stage(sl, v.data(), false, m.data() + 8, 8, 0, -1, ex)) {ok = 0;}
        (void)progress_slot_fifo(sl);
        /* Entry 0 forced NOT_READY -> committed_rows MUST still be 0! */
        if(sl.stage[sl.fill_idx].committed_rows != 0) {ok = 0;}
        /* Trigger FREEZE BEGIN -> must set sealing=true and reject new reservation! */
        if(!trigger_freeze_attempt(op_id, 0, 2, 1ULL, false)) {ok = 0;}
        bool q_ent = false; int q_gs = -1, q_st = -1;
        (void)dispatch_one_quantum(0, 4, true, nullptr, nullptr, nullptr, q_ent, q_gs, q_st);
        if(!sl.sealing) {ok = 0;}
        if(enqueue_into_filling_stage(sl, v.data(), false, m.data(), 4, 0, -1, ex)) {ok = 0;} /* MUST refuse while sealing! */
        /* Release entry 0 -> ordered commit of both entries, then clean swap! */
        test_set_inject_fifo_order(0, 0);
        ex.fence("phase41_fifo_test");
        (void)dispatch_one_quantum(0, 4, true, nullptr, nullptr, nullptr, q_ent, q_gs, q_st);
        if(sl.sealing || sl.stage[1 - sl.fill_idx].committed_rows != 16) {ok = 0;}
        /* Mid-FREEZE owner-local arrival writes cleanly into NEW fill_idx (zero StaleSource!) */
        if(!enqueue_into_filling_stage(sl, v.data(), false, m.data(), 4, 0, -1, ex)) {ok = 0;}
        /* Quarantine error injection + full recovery FIFO reset */
        test_set_inject_fifo_order(0, 2);
        if(progress_slot_fifo(sl) || !sl.quarantined) {ok = 0;}
        ex.fence("phase41_quar_test");
        if(!quarantine_recovery_ready(true)) {ok = 0;}
        quarantine_recover_complete();
        if(sl.quarantined || sl.sealing || sl.stage[sl.fill_idx].reserved != 0 ||
           sl.stage[sl.fill_idx].committed_rows != 0) {ok = 0;}
    }
    if(!all_ok(ok, "test3_fifo_quar")) {return false;}

    /* LineageHash native ml_freeze -> GPU SPLIT_TH -> GPU TRAIN -> GPU VALIDATE -> PUBLISH test */
    {
        const uint64_t stride = g_ops[0].agreed_shape.view().sample_stride;
        const uint64_t nr_lh  = 120;
        std::vector<double> vals_lh(static_cast<size_t>(nr_lh * stride), 0.35);
        std::vector<SampleRowMeta> meta_lh(static_cast<size_t>(nr_lh));
        for(uint64_t i = 0; i < nr_lh; i++) {
            meta_lh[static_cast<size_t>(i)].observation = {1, 0, i + 1000};
            meta_lh[static_cast<size_t>(i)].group       = {1, 1, static_cast<uint64_t>(rank), i + 1000};
            meta_lh[static_cast<size_t>(i)].route       = i % 4;
            meta_lh[static_cast<size_t>(i)].flags       = ml_freeze::Eligible;
            meta_lh[static_cast<size_t>(i)].weight      = 1.0;
        }
        (void)submit_samples(op_id, 0, vals_lh.data(), false, meta_lh.data(), nr_lh, nr_lh, 1ULL);
        ExecSpace().fence("phase41_lh_submit");
        for(int it = 0; it < 8; it++) {progress_transport_and_staging();}
        if(rank == 0) {
            const long long passes_before = g_stats.freeze_passes_run;
            if(!trigger_freeze_attempt(op_id, 0, 4, 1ULL, false)) {ok = 0;}
            for(int it = 0; it < 200 && g_slots[0].dag_active; it++) {
                bool qe = false; int qg = -1, qs = -1;
                (void)dispatch_one_quantum(0, 4, true, nullptr, nullptr, nullptr, qe, qg, qs);
            }
            if(!g_slots[0].has_staged_cand ||
               (g_stats.freeze_passes_run - passes_before) < 24 ||
               !g_slots[0].h_completion.sealed || g_slots[0].h_completion.faults != 0u ||
               g_slots[0].h_completion.train == 0 || g_slots[0].h_completion.holdout == 0) {
                ok = 0;
            }
        }
        int lh_pub = 0;
        for(int pt = 0; pt < 64 && lh_pub == 0; pt++) {
            lh_pub += collective_publish_schema_slots(comm, 1ULL, true);
        }
        if(lh_pub != 1) {ok = 0;}
    }
    if(!all_ok(ok, "test3_lineage")) {return false;}

    /* LineageHash -> attrition (>25%) -> TemporalBlock COLLECTING_TRAIN -> gen1 rejected -> gated coarsest-bin advance -> gen2 published */
    {
        long long d_loc[ML_SCHEMA_ATTR_WORDS]{};
        long long d_glob[ML_SCHEMA_ATTR_WORDS]{};
        if(rank == 0) {record_attrition_local(0, 200, 200);}
        attrition_snapshot_non_hermite(d_loc);
        MPI_Allreduce(d_loc, d_glob, ML_SCHEMA_ATTR_WORDS, MPI_LONG_LONG, MPI_SUM, comm);
        attrition_commit_non_hermite(d_glob);
        if(g_slots[0].holdout_mode != HoldoutMode::TemporalBlock || !g_slots[0].collecting_train) {ok = 0;}

        note_step_timebin(5, 1000ULL, 1.0);
        const uint64_t stride = g_ops[0].agreed_shape.view().sample_stride;
        const uint64_t nr = 140;
        std::vector<double> vals(static_cast<size_t>(nr * stride), 0.25);
        std::vector<SampleRowMeta> meta(static_cast<size_t>(nr));
        for(uint64_t i = 0; i < nr; i++) {
            meta[static_cast<size_t>(i)].observation = {1, 0, i + 100};
            meta[static_cast<size_t>(i)].group       = {1, 1, static_cast<uint64_t>(rank), i + 100};
            meta[static_cast<size_t>(i)].route       = i % 4;
            meta[static_cast<size_t>(i)].ti_begin    = 900ULL;
            meta[static_cast<size_t>(i)].dti         = 32ULL;
            meta[static_cast<size_t>(i)].flags       = ml_freeze::Eligible;
            meta[static_cast<size_t>(i)].weight      = 1.0;
        }
        (void)submit_samples(op_id, 0, vals.data(), false, meta.data(), nr, nr, 1ULL);
        for(int it = 0; it < 16; it++) {progress_transport_and_staging();}
        if(rank == 0 && (g_slots[0].collecting_train || !g_slots[0].has_split_tick || g_slots[0].split_tick != 1000ULL)) {ok = 0;}

        /* Advance time past (gap_steps+2)*dti_max = 6*32 = 192 with coarsest-bin holdout rows */
        note_step_timebin(5, 1250ULL, 1.25);
        for(uint64_t i = 0; i < 40; i++) {
            meta[static_cast<size_t>(i)].observation = {1, 0, i + 500};
            meta[static_cast<size_t>(i)].ti_begin    = 1150ULL; /* >= 1000 + 4*32 = 1128, completes 1182 <= 1250 */
            meta[static_cast<size_t>(i)].dti         = 32ULL;
        }
        (void)submit_samples(op_id, 0, vals.data(), false, meta.data(), 40, 40, 1ULL);
        ExecSpace().fence("phase41_tb_submit");
        for(int it = 0; it < 8; it++) {progress_transport_and_staging();}

        if(rank == 0) {
            const long long passes_before = g_stats.freeze_passes_run;
            if(!trigger_freeze_attempt(op_id, 0, 6, 1ULL, false)) {ok = 0;}
            for(int it = 0; it < 200 && g_slots[0].dag_active; it++) {
                bool qe = false; int qg = -1, qs = -1;
                (void)dispatch_one_quantum(0, 4, true, nullptr, nullptr, nullptr, qe, qg, qs);
            }
            /* Verify REAL ml_freeze executed >= 24 real passes & real device Completion authenticated! */
            if(!g_slots[0].has_staged_cand || g_slots[0].split_tick != 1250ULL ||
               (g_stats.freeze_passes_run - passes_before) < 24 ||
               !g_slots[0].h_completion.sealed || g_slots[0].h_completion.faults != 0u) {
                ok = 0;
            }
        }
        int n_pub = 0;
        for(int pt = 0; pt < 64 && n_pub == 0; pt++) {
            n_pub += collective_publish_schema_slots(comm, 1ULL, true);
        }
        if(n_pub != 1) {ok = 0;}

        /* Partial-rank publication failure lifetime test:
         * Rank 0 queues async H2D while Rank 1 fails upload -> commit_all == 0, published_gen unchanged,
         * Rank 0 retains local resource ownership until genuine pub_h2d_ev completion (zero premature reuse!) */
        if(ntasks >= 2) {
            const uint64_t gen_before = g_slots[0].published_gen;
            if(rank == 0) {
                g_slots[0].has_staged_cand    = true;
                g_slots[0].staged_req_tok     = g_slots[0].last_committed_req_tok + 1ULL;
                g_slots[0].staged_parent_gen  = gen_before;
                g_slots[0].staged_topo_epoch  = 1ULL;
                g_slots[0].staged_policy_hash = compute_validation_policy_hash(g_ops[0], g_slots[0]);
                /* Recompute content_hash for parent_gen + 1 */
                ml_schema::Model cm{};
                cm.name = g_ops[0].spec.name; cm.shape = g_ops[0].agreed_shape;
                cm.identity.operator_id = 0; cm.identity.slot = 0;
                cm.identity.logical_shape_epoch = g_ops[0].logical_shape_epoch;
                cm.identity.model_generation = gen_before + 1ULL; cm.identity.hash_version = 3;
                cm.metadata.tick = g_slots[0].staged_header.tick; cm.metadata.topology = 1ULL;
                cm.metadata.frame = g_slots[0].staged_frame;
                cm.metadata.lower = g_slots[0].staged_lower;
                cm.metadata.upper = g_slots[0].staged_upper;
                cm.auxiliary = g_slots[0].staged_aux; cm.parameters = g_slots[0].staged_params;
                ml_schema::Count ch = 0;
                if(ml_schema::content_hash(cm, ch) != ml_schema::Status::Ready) {ok = 0;}
                g_slots[0].staged_content_hash = ch;
            }
            test_set_inject_pub_upload_fail(0, 1); /* Rank 1 fails upload after Rank 0 enqueues H2D! */
            const int pf = collective_publish_schema_slots(comm, 1ULL, true);
            if(pf != 0 || g_slots[0].published_gen != gen_before || g_slots[0].pub_h2d_semantic_pending) {ok = 0;}
            /* Rank 0 MUST have latched pub_h2d_local_busy=true (and dst_idx >= 0) upon enqueue! */
            if(rank == 0 && (!g_slots[0].pub_h2d_local_busy || g_slots[0].pub_h2d_dst_idx < 0)) {ok = 0;}
            /* While local H2D finishes, poll_local_pub_h2d via progress_transport_and_staging drains it cleanly */
            schema_bg_exec().fence("phase41_pub_fail_drain");
            progress_transport_and_staging();
            if(g_slots[0].pub_h2d_local_busy || g_slots[0].pub_h2d_dst_idx != -1) {ok = 0;}

            /* Rank-1-only quarantine recovery while pub_h2d_semantic_pending==true MUST NOT desync
             * collective_publish_schema_slots()! Both ranks enter Step A MPI_Allreduce and reject cleanly. */
            const int pend_idx = (g_slots[0].active_pub_idx + 1) % ML_SCHEMA_PUBLISHED_RING;
            g_slots[0].pub_h2d_semantic_pending = true;
            g_slots[0].pending_pub_idx          = pend_idx;
            g_slots[0].pending_pub_gen          = gen_before + 1ULL;
            g_slots[0].pending_pub_req_tok      = g_slots[0].last_committed_req_tok + 2ULL;
            g_slots[0].pending_pub_cert_mask    = g_slots[0].published_cert_mask;
            if(rank == 1) {
                mark_slot_quarantined(0);
                if(!quarantine_recovery_ready(true)) {ok = 0;}
                quarantine_recover_complete();
                if(!g_slots[0].pub_h2d_semantic_pending || !g_slots[0].pub_h2d_local_ev_err) {ok = 0;}
            } else {
                g_slots[0].pub_h2d_local_busy = true;
                g_slots[0].pub_h2d_ev_valid   = true;
                g_slots[0].pub_h2d_dst_idx    = pend_idx;
                if(g_slots[0].pub_h2d_ev.record(schema_bg_exec()) != 0) {ok = 0;}
                schema_bg_exec().fence("phase41_quar_pub_sync");
            }
            const int qpub = collective_publish_schema_slots(comm, 1ULL, true);
            if(qpub != 0 || g_slots[0].pub_h2d_semantic_pending || g_slots[0].published_gen != gen_before ||
               g_slots[0].pub_h2d_local_ev_err || g_slots[0].pub_h2d_local_busy || g_slots[0].quarantined) {
                ok = 0;
            }
        }

        /* Verify GPU-resident batched evaluation through SchemaModelLease */
        SchemaModelLease lease{};
        if(!acquire_lease(op_id, 0, lease)) {ok = 0;}
        else {
            Kokkos::View<double*, ExecSpace> d_in("p41_in", 4 * 20);
            Kokkos::View<double*, ExecSpace> d_out("p41_out", 4 * 12);
            Kokkos::View<uint8_t*, ExecSpace> d_ood("p41_ood", 4);
            Kokkos::deep_copy(d_in, 0.25);
            if(!eval_batch_device(lease, d_in.data(), d_out.data(), d_ood.data(), 4, 0.1)) {ok = 0;}
            ExecSpace().fence("p41_eval");
            auto h_ood = Kokkos::create_mirror_view_and_copy(HostSpace(), d_ood);
            if(h_ood(0) != 1u) {ok = 0;}
            (void)release_lease(lease);
        }

        /* Verify production RestartFlag=1 call order (begrun.cc:452 BEFORE begrun.cc:1013):
         * save_v3_and_sidecar -> full teardown -> register -> load_v3_and_sidecar_staged ->
         * after_restart_read_collective (before init_runtime_collective!) -> init_runtime_collective ->
         * restored published_gen & last_committed_req_tok & live GPU acquire_lease! */
        {
            const uint64_t saved_gen = g_slots[0].published_gen;
            const uint64_t saved_tok = g_slots[0].last_committed_req_tok;
            const uint64_t saved_cm  = g_slots[0].published_cert_mask;
            std::FILE *tf = std::tmpfile();
            if(!tf || !save_v3_and_sidecar(tf)) {ok = 0;}
            finalize_transport_collective(comm, false);
            reset_all_for_test();
            const int op2 = register_schema_operator(spec, comm);
            if(op2 < 0) {ok = 0;}
            if(tf) {std::rewind(tf);}
            if(!tf || !load_v3_and_sidecar_staged(tf, false)) {ok = 0;}
            if(tf) {std::fclose(tf);}
            /* begrun.cc:452 order: after_restart_read_collective BEFORE init_runtime_collective! */
            if(!after_restart_read_collective(comm)) {ok = 0;}
            if(max_committed_request_token() < saved_tok) {ok = 0;}
            if(!init_runtime_collective(comm, 0, 0.01, 1.0e-6, 1250ULL, 0)) {ok = 0;}
            uint64_t rg = 0, rcm = 0, rtok = 0;
            if(!get_slot_published_info(op2, 0, rg, rcm, rtok) || rg != saved_gen || rtok != saved_tok || rcm != saved_cm) {ok = 0;}
            SchemaModelLease rl{};
            if(!acquire_lease(op2, 0, rl)) {ok = 0;}
            else {(void)release_lease(rl);}
        }
    }
    if(!all_ok(ok, "test3_tb_pub_lease")) {return false;}

    /* Test 4: MinWidth Residual preservation and layer-kind shape_hash coverage */
    {
        SchemaOpSpec ms{};
        std::snprintf(ms.name, sizeof(ms.name), "t21_minw_res");
        ms.shape_spec.input         = 12;
        ms.shape_spec.output        = 6;
        ms.shape_spec.value_targets = 6;
        ms.shape_spec.schema        = 42;
        ms.shape_spec.units         = 1;
        ms.shape_spec.context       = 1;
        ms.standardize_outputs      = true;
        ms.layers = {
            {ml_schema::LayerKind::Affine,   ml_schema::Activation::Linear, 12,  12,  0},
            {ml_schema::LayerKind::Dense,    ml_schema::Activation::Silu,   12,  128, 0},
            {ml_schema::LayerKind::Residual, ml_schema::Activation::Silu,   128, 128, 0},
            {ml_schema::LayerKind::Residual, ml_schema::Activation::Silu,   128, 128, 0},
            {ml_schema::LayerKind::Dense,    ml_schema::Activation::Linear, 128, 6,   0}
        };
        ml_schema::Shape mw_sh{};
        uint64_t mw_nt = 0, mw_std_off = 0;
        if(!build_shape_at_level(ms, ShapeLadderLevel::MinWidth, mw_sh, mw_nt, &mw_std_off)) {ok = 0;}
        else {
            const auto sv = mw_sh.view();
            if(sv.layers.count != 5 ||
               sv.layers.data[0].spec.kind != ml_schema::LayerKind::Affine ||
               sv.layers.data[2].spec.kind != ml_schema::LayerKind::Residual ||
               sv.layers.data[3].spec.kind != ml_schema::LayerKind::Residual ||
               sv.layers.data[2].spec.input != 12 || sv.layers.data[2].spec.output != 12 ||
               mw_std_off != 24ULL || sv.auxiliary != 24ULL + 18ULL) {
                ok = 0;
            } else {
                /* Verify realized layer kind (Residual vs Dense) is hashed into shape_hash */
                SchemaOpSpec ms_dense = ms;
                ms_dense.layers[2].kind = ml_schema::LayerKind::Dense;
                ml_schema::Shape d_sh{};
                uint64_t d_nt = 0, d_off = 0;
                if(!build_shape_at_level(ms_dense, ShapeLadderLevel::MinWidth, d_sh, d_nt, &d_off) ||
                   d_sh.view().hash == sv.hash) {
                    ok = 0;
                }
            }
        }
    }
    if(!all_ok(ok, "test4_minw_residual")) {return false;}

    /* Test 5: Per-output standardization + active-column mask (10^6x multi-scale + 6 zero-padded cols)
     * + leading Affine input standardization + submit_samples_device + tight constant-input OOD */
    finalize_transport_collective(comm, false);
    reset_all_for_test();
    {
        SchemaOpSpec ss{};
        std::snprintf(ss.name, sizeof(ss.name), "t21_std_mask_dev");
        ss.shape_spec.input         = 8;
        ss.shape_spec.output        = 8;
        ss.shape_spec.value_targets = 8;
        ss.shape_spec.schema        = 43;
        ss.shape_spec.units         = 1;
        ss.shape_spec.context       = 1;
        ss.standardize_outputs      = true;
        ss.layers = {
            {ml_schema::LayerKind::Affine,   ml_schema::Activation::Linear, 8,  8,  0},
            {ml_schema::LayerKind::Dense,    ml_schema::Activation::Silu,   8,  64, 0},
            {ml_schema::LayerKind::Residual, ml_schema::Activation::Silu,   64, 64, 0},
            {ml_schema::LayerKind::Dense,    ml_schema::Activation::Linear, 64, 8,  0}
        };
        ss.n_global_target = 256;
        ss.n_slots         = 1;
        ss.n_strata        = 4;
        ss.learning_rate   = 0.008;
        ss.huber_delta     = 2.0;
        ss.gate_tol_med    = 1.0;
        ss.gate_tol_p95    = 0.0; /* per-component physical-unit gates */
        ss.gate_tol_max    = 0.0;
        const int sop = register_schema_operator(ss, comm);
        if(sop < 0 || !init_runtime_collective(comm, 0, 0.0, 1.0e-3, 10ULL, 0)) {ok = 0;}
        if(ok) {
            OutputGateSpec og[8];
            og[0].tol_rms = 4.0;    og[0].tol_bias = 2.0;    og[0].tol_max = 15.0;
            og[1].tol_rms = 1.5e-5; og[1].tol_bias = 8.0e-6; og[1].tol_max = 6.0e-5;
            for(int c = 2; c < 8; c++) {
                og[c].tol_rms = 1.0e-12; og[c].tol_bias = 1.0e-12; og[c].tol_max = 1.0e-12;
            }
            set_slot_output_gates(sop, 0, og, 8);
            const uint64_t stride = g_ops[0].agreed_shape.view().sample_stride; /* 8 + 8 + 1 = 17 */
            const uint64_t nr = 160;
            Kokkos::View<double*, ExecSpace> d_vals("t5_vals", static_cast<size_t>(nr * stride));
            Kokkos::View<ml_freeze::RowMeta*, ExecSpace> d_fm("t5_fm", static_cast<size_t>(nr));
            auto h_vals = Kokkos::create_mirror_view(d_vals);
            auto h_fm   = Kokkos::create_mirror_view(d_fm);
            for(uint64_t r = 0; r < nr; r++) {
                const double t = static_cast<double>(r + static_cast<uint64_t>(rank) * nr) * 0.037;
                const double x0 = std::sin(t);
                const double x1 = std::cos(1.3 * t);
                const double x2 = std::sin(0.7 * t + 0.5);
                double *row = h_vals.data() + r * stride;
                row[0] = 100.0 + 50.0 * x0; /* large offset/scale to test Affine input standardization */
                row[1] = x1;
                row[2] = x2;
                row[3] = x0 * x1;
                row[4] = x1 * x2;
                row[5] = x0 - x2;
                row[6] = 0.5 * (x0 + x1);
                row[7] = 0.0; /* constant-in-training input column! */
                row[8] = 100.0 * x0 + 5.0;        /* scale ~100 */
                row[9] = 1.0e-4 * (x1 - x2);      /* scale ~1e-4 (10^6x smaller!) */
                for(int c = 2; c < 8; c++) {row[8 + c] = 0.0;} /* 6 zero-padded dummy outputs */
                row[16] = 1.0;
                ml_freeze::RowMeta fm{};
                fm.observation = {1ULL, static_cast<uint64_t>(rank), r + 1ULL};
                fm.group       = {1ULL, 1ULL, static_cast<uint64_t>(rank), r + 1ULL};
                fm.route       = r % 4ULL;
                fm.flags       = ml_freeze::Eligible;
                fm.weight      = 1.0;
                h_fm(r)        = fm;
            }
            Kokkos::deep_copy(d_vals, h_vals);
            Kokkos::deep_copy(d_fm, h_fm);
            if(!submit_samples_device(sop, 0, d_vals.data(), d_fm.data(), nr, nr, 1ULL)) {ok = 0;}
            ExecSpace().fence("t5_sub");
            for(int it = 0; it < 12; it++) {progress_transport_and_staging();}
            if(rank == 0) {
                if(!trigger_freeze_attempt(sop, 0, 160, 1ULL, false)) {ok = 0;}
                for(int it = 0; it < 400 && g_slots[0].dag_active; it++) {
                    bool qe = false; int qg = -1, qs = -1;
                    (void)dispatch_one_quantum(0, 8, true, nullptr, nullptr, nullptr, qe, qg, qs);
                }
                if(!g_slots[0].has_staged_cand) {ok = 0;}
            }
            int npub = 0;
            for(int pt = 0; pt < 64 && npub == 0; pt++) {
                npub += collective_publish_schema_slots(comm, 1ULL, true);
            }
            if(npub != 1) {ok = 0;}
            SchemaModelLease ls{};
            if(!acquire_lease(sop, 0, ls)) {ok = 0;}
            else {
                Kokkos::View<double*, ExecSpace> q_in("t5_qin", 2 * 8);
                Kokkos::View<double*, ExecSpace> q_out("t5_qout", 2 * 8);
                Kokkos::View<uint8_t*, ExecSpace> q_ood("t5_qood", 2);
                auto h_qin = Kokkos::create_mirror_view(q_in);
                const double x0 = 0.4, x1 = -0.3, x2 = 0.2;
                /* Query 0: valid in-domain query (col 7 == 0.0) */
                h_qin(0) = 100.0 + 50.0 * x0; h_qin(1) = x1; h_qin(2) = x2;
                h_qin(3) = x0 * x1; h_qin(4) = x1 * x2; h_qin(5) = x0 - x2; h_qin(6) = 0.5 * (x0 + x1); h_qin(7) = 0.0;
                /* Query 1: identical EXCEPT constant-in-training col 7 perturbed to 1e-3 -> MUST raise OOD! */
                for(int d = 0; d < 7; d++) {h_qin(8 + d) = h_qin(d);}
                h_qin(8 + 7) = 1.0e-3;
                Kokkos::deep_copy(q_in, h_qin);
                if(!eval_batch_device(ls, q_in.data(), q_out.data(), q_ood.data(), 2, 0.15)) {ok = 0;}
                ExecSpace().fence("t5_eval");
                auto h_qout = Kokkos::create_mirror_view_and_copy(HostSpace(), q_out);
                auto h_qood = Kokkos::create_mirror_view_and_copy(HostSpace(), q_ood);
                const double y0_true = 100.0 * x0 + 5.0;
                const double y1_true = 1.0e-4 * (x1 - x2);
                if(h_qood(0) != 1u || h_qood(1) != 0u) {ok = 0;}
                if(std::fabs(h_qout(0) - y0_true) > 5.0) {ok = 0;}
                if(std::fabs(h_qout(1) - y1_true) > 2.0e-5) {ok = 0;}
                for(int c = 2; c < 8; c++) {
                    if(h_qout(c) != 0.0) {ok = 0;}
                }
                (void)release_lease(ls);
            }
        }
    }
    if(!all_ok(ok, "test5_std_mask_ood")) {return false;}

    /* Test 6: Head::Potential (3D spatial Fourier + Residual + SiLU) reverse-over-forward training
     * + Plummer force convergence + curl-free (-grad_FD Phi == a_pred) verification */
    finalize_transport_collective(comm, false);
    reset_all_for_test();
    {
        SchemaOpSpec ps{};
        std::snprintf(ps.name, sizeof(ps.name), "t21_pot_plummer");
        ps.shape_spec.input             = 3;
        ps.shape_spec.output            = 1;
        ps.shape_spec.value_targets     = 0;
        ps.shape_spec.gradient_targets  = 3;
        ps.shape_spec.head              = ml_schema::Head::Potential;
        ps.shape_spec.derivative_order  = 1;
        ps.shape_spec.derivative_inputs = 3;
        ps.shape_spec.schema            = 44;
        ps.shape_spec.units             = 1;
        ps.shape_spec.context           = 1;
        ps.standardize_outputs          = true;
        ps.layers = {
            {ml_schema::LayerKind::Fourier,  ml_schema::Activation::Linear, 3,  21, 3}, /* 3*(1+2*3) = 21 */
            {ml_schema::LayerKind::Dense,    ml_schema::Activation::Silu,   21, 32, 0},
            {ml_schema::LayerKind::Residual, ml_schema::Activation::Silu,   32, 32, 0},
            {ml_schema::LayerKind::Dense,    ml_schema::Activation::Linear, 32, 1,  0}
        };
        ps.n_global_target = 256;
        ps.n_slots         = 1;
        ps.n_strata        = 4;
        ps.learning_rate   = 0.008;
        ps.huber_delta     = 2.0;
        ps.gate_tol_med    = 1.0;
        ps.gate_tol_p95    = 2.5;
        ps.gate_tol_max    = 6.0;
        const int pop = register_schema_operator(ps, comm);
        if(pop < 0 || !init_runtime_collective(comm, 0, 0.0, 1.0e-3, 10ULL, 0)) {ok = 0;}
        if(ok) {
            const uint64_t stride = g_ops[0].agreed_shape.view().sample_stride; /* 3 + 0 + 3 + 1 = 7 */
            const uint64_t nr = 160;
            Kokkos::View<double*, ExecSpace> d_vals("t6_vals", static_cast<size_t>(nr * stride));
            Kokkos::View<ml_freeze::RowMeta*, ExecSpace> d_fm("t6_fm", static_cast<size_t>(nr));
            auto h_vals = Kokkos::create_mirror_view(d_vals);
            auto h_fm   = Kokkos::create_mirror_view(d_fm);
            const double a_soft = 0.6;
            for(uint64_t r = 0; r < nr; r++) {
                const uint64_t gid = r + static_cast<uint64_t>(rank) * nr + 1ULL;
                const double th = 2.3999632297 * static_cast<double>(gid);
                const double u  = -0.9 + 1.8 * static_cast<double>(gid % 97ULL) / 96.0;
                const double rad = 0.15 + 0.65 * static_cast<double>((gid * 37ULL) % 101ULL) / 100.0;
                const double s   = std::sqrt(std::max(0.0, 1.0 - u * u));
                const double x = rad * s * std::cos(th);
                const double y = rad * s * std::sin(th);
                const double z = rad * u;
                const double r2a2 = x * x + y * y + z * z + a_soft * a_soft;
                const double inv3 = -10.0 / (r2a2 * std::sqrt(r2a2));
                double *row = h_vals.data() + r * stride;
                row[0] = x; row[1] = y; row[2] = z;
                row[3] = inv3 * x; row[4] = inv3 * y; row[5] = inv3 * z; /* a = -grad Phi */
                row[6] = 1.0;
                ml_freeze::RowMeta fm{};
                fm.observation = {1ULL, static_cast<uint64_t>(rank), r + 1ULL};
                fm.group       = {1ULL, 1ULL, static_cast<uint64_t>(rank), r + 1ULL};
                fm.route       = r % 4ULL;
                fm.flags       = ml_freeze::Eligible;
                fm.weight      = 1.0;
                h_fm(r)        = fm;
            }
            Kokkos::deep_copy(d_vals, h_vals);
            Kokkos::deep_copy(d_fm, h_fm);
            if(!submit_samples_device(pop, 0, d_vals.data(), d_fm.data(), nr, nr, 1ULL)) {ok = 0;}
            ExecSpace().fence("t6_sub");
            for(int it = 0; it < 12; it++) {progress_transport_and_staging();}
            if(rank == 0) {
                if(!trigger_freeze_attempt(pop, 0, 240, 1ULL, false)) {ok = 0;}
                for(int it = 0; it < 600 && g_slots[0].dag_active; it++) {
                    bool qe = false; int qg = -1, qs = -1;
                    (void)dispatch_one_quantum(0, 8, true, nullptr, nullptr, nullptr, qe, qg, qs);
                }
                if(!g_slots[0].has_staged_cand) {ok = 0;}
            }
            int npub = 0;
            for(int pt = 0; pt < 64 && npub == 0; pt++) {
                npub += collective_publish_schema_slots(comm, 1ULL, true);
            }
            if(npub != 1) {ok = 0;}
            SchemaModelLease pl{};
            if(!acquire_lease(pop, 0, pl)) {ok = 0;}
            else {
                /* Verify exact conservative consistency: -(Phi(x+e_k*h) - Phi(x-e_k*h))/(2h) == a_pred[k] */
                const double eps = 1.0e-6;
                const double q0[3] = {0.22, -0.18, 0.14};
                Kokkos::View<double*, ExecSpace> q_in("t6_qin", 7 * 3);
                Kokkos::View<double*, ExecSpace> q_phi("t6_qphi", 7);
                Kokkos::View<double*, ExecSpace> q_acc("t6_qacc", 7 * 3);
                Kokkos::View<uint8_t*, ExecSpace> q_ood("t6_qood", 7);
                auto h_qin = Kokkos::create_mirror_view(q_in);
                for(int k = 0; k < 3; k++) {h_qin(k) = q0[k];}
                for(int d = 0; d < 3; d++) {
                    for(int k = 0; k < 3; k++) {
                        h_qin((1 + 2 * d) * 3 + k)     = q0[k] + ((k == d) ? eps : 0.0);
                        h_qin((1 + 2 * d + 1) * 3 + k) = q0[k] - ((k == d) ? eps : 0.0);
                    }
                }
                Kokkos::deep_copy(q_in, h_qin);
                if(!eval_potential_batch_device(pl, q_in.data(), q_phi.data(), q_acc.data(), q_ood.data(), 7, 0.1)) {ok = 0;}
                ExecSpace().fence("t6_eval");
                auto h_phi = Kokkos::create_mirror_view_and_copy(HostSpace(), q_phi);
                auto h_acc = Kokkos::create_mirror_view_and_copy(HostSpace(), q_acc);
                auto h_ood = Kokkos::create_mirror_view_and_copy(HostSpace(), q_ood);
                for(int i = 0; i < 7; i++) {if(h_ood(i) != 1u) {ok = 0;}}
                const double r2a2 = q0[0] * q0[0] + q0[1] * q0[1] + q0[2] * q0[2] + a_soft * a_soft;
                const double inv3 = -10.0 / (r2a2 * std::sqrt(r2a2));
                double err_sq = 0.0, ref_sq = 0.0;
                for(int d = 0; d < 3; d++) {
                    const double a_fd = -(h_phi(1 + 2 * d) - h_phi(1 + 2 * d + 1)) / (2.0 * eps);
                    if(std::fabs(a_fd - h_acc(d)) > 1.0e-5) {ok = 0;}
                    const double a_true = inv3 * q0[d];
                    err_sq += (h_acc(d) - a_true) * (h_acc(d) - a_true);
                    ref_sq += a_true * a_true;
                }
                if(std::sqrt(err_sq / std::max(1.0e-30, ref_sq)) > 0.20) {ok = 0;}
                (void)release_lease(pl);
            }
        }
    }
    if(!all_ok(ok, "test6_head_potential")) {return false;}

    /* Test 7: MultiAsinhRadial(M=6) Head::Potential on 4-halo unequal-mass Plummer box */
    {
        finalize_transport_collective(comm, false);
        reset_all_for_test();
        SchemaOpSpec mspec{};
        std::snprintf(mspec.name, sizeof(mspec.name), "t21_pot_multi_plummer");
        mspec.shape_spec.input             = 3;
        mspec.shape_spec.output            = 1;
        mspec.shape_spec.value_targets     = 0;
        mspec.shape_spec.gradient_targets  = 3;
        mspec.shape_spec.head              = ml_schema::Head::Potential;
        mspec.shape_spec.derivative_order  = 1;
        mspec.shape_spec.derivative_inputs = 3;
        mspec.shape_spec.schema            = 709;
        mspec.shape_spec.units             = 1;
        mspec.shape_spec.context           = 1;
        mspec.standardize_outputs          = true;
        mspec.layers = {
            {ml_schema::LayerKind::MultiAsinhRadial, ml_schema::Activation::Linear, 3,  24, 6},
            {ml_schema::LayerKind::Dense,            ml_schema::Activation::Silu,   24, 32, 0},
            {ml_schema::LayerKind::Residual,         ml_schema::Activation::Silu,   32, 32, 0},
            {ml_schema::LayerKind::Dense,            ml_schema::Activation::Linear, 32, 1,  0}
        };
        mspec.n_global_target  = 512;
        mspec.n_slots          = 1;
        mspec.n_strata         = 1;
        mspec.holdout_fraction = 0.20;
        mspec.learning_rate    = 0.008;
        mspec.grad_clip_norm   = 5.0;
        mspec.gate_tol_med     = 0.10;
        mspec.gate_tol_p95     = 0.25;
        mspec.gate_tol_max     = 1.00;
        const int mop = register_schema_operator(mspec, comm);
        if(mop < 0 || !init_runtime_collective(comm, 0, 0.0, 1.0e-3, 1ULL, 0)) {ok = 0;}
        else {
            const double hc[4][3] = {
                {-4.0, -3.0,  2.0},
                { 4.5, -2.5, -3.0},
                {-3.5,  4.0, -2.5},
                { 3.0,  3.5,  3.5}
            };
            const double hm[4] = {4.0, 2.0, 1.0, 0.4}; /* 10:1 unequal halo mass ratio */
            const double a_soft = 0.25;
            auto eval_4halo = [&](double x, double y, double z, double a_out[3]) {
                a_out[0] = a_out[1] = a_out[2] = 0.0;
                for(int h = 0; h < 4; h++) {
                    const double dx = x - hc[h][0], dy = y - hc[h][1], dz = z - hc[h][2];
                    const double r2 = dx * dx + dy * dy + dz * dz + a_soft * a_soft;
                    const double inv3 = -hm[h] / (r2 * std::sqrt(r2));
                    a_out[0] += inv3 * dx; a_out[1] += inv3 * dy; a_out[2] += inv3 * dz;
                }
            };
            const uint64_t nr = 512, stride = 7;
            Kokkos::View<double*, ExecSpace> d_vals("t7_v", nr * stride);
            Kokkos::View<ml_freeze::RowMeta*, ExecSpace> d_fm("t7_m", nr);
            auto h_vals = Kokkos::create_mirror_view(d_vals);
            auto h_fm   = Kokkos::create_mirror_view(d_fm);
            for(uint64_t r = 0; r < nr; r++) {
                const uint64_t gid = static_cast<uint64_t>(rank) * nr + r + 1ULL;
                const int h = static_cast<int>(gid % 4ULL);
                const double t1 = static_cast<double>((gid * 2654435761ULL) & 0xFFFFULL) / 65536.0;
                const double t2 = static_cast<double>((gid * 2246822519ULL) & 0xFFFFULL) / 65536.0;
                const double t3 = static_cast<double>((gid * 3266489917ULL) & 0xFFFFULL) / 65536.0;
                const double rad = 0.08 + 1.2 * t1;
                const double u = 2.0 * t2 - 1.0;
                const double phi = 6.283185307179586 * t3;
                const double s = std::sqrt(std::max(0.0, 1.0 - u * u));
                const double x = hc[h][0] + rad * s * std::cos(phi);
                const double y = hc[h][1] + rad * s * std::sin(phi);
                const double z = hc[h][2] + rad * u;
                double a_t[3]; eval_4halo(x, y, z, a_t);
                double *row = h_vals.data() + r * stride;
                row[0] = x; row[1] = y; row[2] = z;
                row[3] = a_t[0]; row[4] = a_t[1]; row[5] = a_t[2];
                row[6] = 1.0;
                ml_freeze::RowMeta fm{};
                fm.observation = {1ULL, static_cast<uint64_t>(rank), r + 1ULL};
                fm.group       = {1ULL, 1ULL, static_cast<uint64_t>(rank), r + 1ULL};
                fm.route       = 0ULL;
                fm.flags       = ml_freeze::Eligible;
                fm.weight      = 1.0;
                h_fm(r)        = fm;
            }
            Kokkos::deep_copy(d_vals, h_vals);
            Kokkos::deep_copy(d_fm, h_fm);
            if(!submit_samples_device(mop, 0, d_vals.data(), d_fm.data(), nr, nr, 1ULL)) {ok = 0;}
            ExecSpace().fence("t7_sub");
            for(int it = 0; it < 12; it++) {progress_transport_and_staging();}
            if(rank == 0) {
                if(!trigger_freeze_attempt(mop, 0, 480, 1ULL, false)) {ok = 0;}
                for(int it = 0; it < 1200 && g_slots[0].dag_active; it++) {
                    bool qe = false; int qg = -1, qs = -1;
                    (void)dispatch_one_quantum(0, 8, true, nullptr, nullptr, nullptr, qe, qg, qs);
                }
                if(!g_slots[0].has_staged_cand) {ok = 0;}
            }
            int npub = 0;
            for(int pt = 0; pt < 64 && npub == 0; pt++) {
                npub += collective_publish_schema_slots(comm, 1ULL, true);
            }
            if(npub != 1) {ok = 0;}
            SchemaModelLease pl{};
            if(!acquire_lease(mop, 0, pl)) {ok = 0;}
            else {
                /* Verify exact curl-free conservation -(Phi(x+e*h)-Phi(x-e*h))/(2h) == a_pred
                 * AND accuracy inside both the largest (m=4.0, halo 0) and smallest (m=0.4, halo 3) halos. */
                const double eps = 1.0e-6;
                const double qpts[2][3] = {
                    {hc[0][0] + 0.20, hc[0][1] - 0.15, hc[0][2] + 0.12},
                    {hc[3][0] - 0.18, hc[3][1] + 0.22, hc[3][2] - 0.10}
                };
                for(int qp = 0; qp < 2; qp++) {
                    Kokkos::View<double*, ExecSpace> q_in("t7_qin", 7 * 3);
                    Kokkos::View<double*, ExecSpace> q_phi("t7_qphi", 7);
                    Kokkos::View<double*, ExecSpace> q_acc("t7_qacc", 7 * 3);
                    Kokkos::View<uint8_t*, ExecSpace> q_ood("t7_qood", 7);
                    auto h_qin = Kokkos::create_mirror_view(q_in);
                    for(int k = 0; k < 3; k++) {h_qin(k) = qpts[qp][k];}
                    for(int d = 0; d < 3; d++) {
                        for(int k = 0; k < 3; k++) {
                            h_qin((1 + 2 * d) * 3 + k)     = qpts[qp][k] + ((k == d) ? eps : 0.0);
                            h_qin((1 + 2 * d + 1) * 3 + k) = qpts[qp][k] - ((k == d) ? eps : 0.0);
                        }
                    }
                    Kokkos::deep_copy(q_in, h_qin);
                    if(!eval_potential_batch_device(pl, q_in.data(), q_phi.data(), q_acc.data(), q_ood.data(), 7, 0.1)) {ok = 0;}
                    ExecSpace().fence("t7_eval");
                    auto h_phi = Kokkos::create_mirror_view_and_copy(HostSpace(), q_phi);
                    auto h_acc = Kokkos::create_mirror_view_and_copy(HostSpace(), q_acc);
                    auto h_ood = Kokkos::create_mirror_view_and_copy(HostSpace(), q_ood);
                    for(int i = 0; i < 7; i++) {if(h_ood(i) != 1u) {ok = 0;}}
                    double a_true[3]; eval_4halo(qpts[qp][0], qpts[qp][1], qpts[qp][2], a_true);
                    double err_sq = 0.0, ref_sq = 0.0;
                    for(int d = 0; d < 3; d++) {
                        const double a_fd = -(h_phi(1 + 2 * d) - h_phi(1 + 2 * d + 1)) / (2.0 * eps);
                        if(std::fabs(a_fd - h_acc(d)) > 1.0e-5) {ok = 0;}
                        err_sq += (h_acc(d) - a_true[d]) * (h_acc(d) - a_true[d]);
                        ref_sq += a_true[d] * a_true[d];
                    }
                    if(std::sqrt(err_sq / std::max(1.0e-30, ref_sq)) > 0.15) {ok = 0;}
                }
                (void)release_lease(pl);
            }
        }
    }
    if(!all_ok(ok, "test7_multi_asinh_potential")) {return false;}

    /* Healthy two-phase drain + zero live transport requests verification */
    finalize_transport_collective(comm, false);
    if(has_live_transport_requests() || g_sample_comm != MPI_COMM_NULL || g_credit_comm != MPI_COMM_NULL) {ok = 0;}
    reset_all_for_test();
    return all_ok(ok);
}
#endif /* ML_ENGINE_ENABLE_SELF_TESTS */

} /* namespace ml_schema_dag */

/* ---- Global Hooks Wired into core/main.cc & core/run.cc ---- */
void ml_engine_finalize_transport(void)
{
    bool local_unsafe = false;
#ifndef GIZMO_ML_STANDALONE_TEST
    if(gizmo_controlled_stop_code() != 0 || gizmo_controlled_stop_local_reason() != NULL) {
        local_unsafe = true;
    }
#endif
    ml_schema_dag::finalize_transport_collective(MPI_COMM_WORLD, local_unsafe);
}

void ml_engine_transport_retain_local(void)
{
    ml_schema_dag::transport_retain_local();
}

void ml_engine_schema_attrition_snapshot_non_hermite(long long out_delta[ml_schema_dag::ML_SCHEMA_ATTR_WORDS])
{
    ml_schema_dag::attrition_snapshot_non_hermite(out_delta);
}

void ml_engine_schema_attrition_commit_non_hermite(const long long glob_delta[ml_schema_dag::ML_SCHEMA_ATTR_WORDS])
{
    ml_schema_dag::attrition_commit_non_hermite(glob_delta);
}

void ml_engine_schema_note_step_timebin(int highest_occupied_timebin, uint64_t cur_ti_current, double cur_time)
{
    ml_schema_dag::note_step_timebin(highest_occupied_timebin, cur_ti_current, cur_time);
}

#endif /* ML_NEURAL_POTENTIAL */
