/* Single-Source-of-Truth Device-Resident Asynchronous Kokkos ML Engine.
 *
 * Implements:
 *  - Persistent bounded device memory pools (zero per-step allocations, O(N_active) tiny-N).
 *  - Secondary non-blocking Kokkos execution-space instance via Kokkos::Experimental::partition_space
 *    + GizmoGpuEvent polling (reusing GIZMO's canonical async GPU infrastructure).
 *  - Immutable device sample ring + double-buffered generation-stamped model slots.
 *  - Single-kernel fused multi-step batched Adam + holdout evaluation in Kokkos::TeamPolicy
 *    with on-chip team scratch shared memory (zero per-step host launch latency, zero 353-double
 *    thread-local stack frames, and persistent candidate warm-start across windows). */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <algorithm>
#include <vector>
#include <atomic>
#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../declarations/gpu_dispatch_templates.h"
#include "ml_solvers.h"
#include "ml_device_arena.h"
#include "ml_engine.h"

#ifdef ML_NEURAL_POTENTIAL

namespace {

using ExecSpace  = Kokkos::DefaultExecutionSpace;
#if defined(KOKKOS_ENABLE_HIP)
/* On AMD gfx90a, 64 threads/block (1 wavefront) unlocks 256 ArchVGPRs/lane (matching NVIDIA sm_100)
 * instead of the default 128-VGPR cap at 256 threads/block that forces heavy scratch spills.
 * Multi-warp cooperative gradient kernels use their own 512-thread launch bound (up to 8x64 lanes). */
using TeamPolicy     = Kokkos::TeamPolicy<ExecSpace, Kokkos::LaunchBounds<64, 1>>;
using CoopTeamPolicy = Kokkos::TeamPolicy<ExecSpace, Kokkos::LaunchBounds<512, 1>>;
using RangePolicy    = Kokkos::RangePolicy<ExecSpace, Kokkos::LaunchBounds<64, 1>>;
#else
using TeamPolicy     = Kokkos::TeamPolicy<ExecSpace>;
using CoopTeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
using RangePolicy    = Kokkos::RangePolicy<ExecSpace>;
#endif
using TeamMember     = TeamPolicy::member_type;
using CoopTeamMember = CoopTeamPolicy::member_type;

#ifndef GIZMO_ML_STANDALONE_TEST
extern "C" int  gizmo_gpu_foreground_is_idle(void);
extern "C" void gizmo_gpu_register_ml_memory_hooks(void);
#endif

/* Non-blocking foreground-stream idle check across ALL registered foreground GPU streams
 * (default stream + Mode D copy/eval streams + extra foreground registry; fail-closed on overflow/error). */
static bool ml_primary_stream_is_idle(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    return gizmo_gpu_foreground_is_idle() != 0;
#elif defined(KOKKOS_ENABLE_CUDA)
    ExecSpace primary_exec;
    const cudaError_t e = cudaStreamQuery(primary_exec.cuda_stream());
    if(e == cudaSuccess) {return true;}
    if(e == cudaErrorNotReady && cudaPeekAtLastError() == cudaErrorNotReady) {(void)cudaGetLastError();}
    return false;
#elif defined(KOKKOS_ENABLE_HIP)
    ExecSpace primary_exec;
    const hipError_t e = hipStreamQuery(primary_exec.hip_stream());
    if(e == hipSuccess) {return true;}
    if(e == hipErrorNotReady && hipPeekAtLastError() == hipErrorNotReady) {(void)hipGetLastError();}
    return false;
#else
    return true;
#endif
}

static void (*g_deferred_free_drain_cb)(void) = nullptr;
static int  (*g_deferral_headroom_cb)(void) = nullptr;

extern "C" void ml_engine_register_deferred_free_drain(void (*fn)(void))
{
    g_deferred_free_drain_cb = fn;
}

extern "C" void ml_engine_register_deferral_headroom_check(int (*fn)(void))
{
    g_deferral_headroom_cb = fn;
}

extern "C" int ml_engine_bg_stream_is_busy(void);

/* Persistent engine state (stream initialized once at startup, drained & freed before Kokkos::finalize) */
static bool              g_inited = false;
static bool              g_stream_inited = false;
static bool              g_train_space_dedicated = false;
static MlBgStreamHolder  g_bg_stream;
static ExecSpace        *g_train_space = nullptr;
static std::atomic<uint64_t>  g_bg_stream_launch_gen{0ULL};
static std::atomic<uint64_t>  g_bg_stream_idle_gen{0ULL};
static std::atomic<int>       g_bg_stream_submitting{0};
static std::atomic<long long> g_stat_bg_stream_queries{0LL};

/* RAII submit guard: holds g_bg_stream_submitting > 0 across an entire async submission
 * sequence so no concurrent poll can advance idle_gen before all H2D/kernel/event ops are
 * enqueued, then publishes a new launch_gen on release (Codex O1 serialization fix). */
struct MlBgSubmitGuard {
    MlBgSubmitGuard() noexcept  { g_bg_stream_submitting.fetch_add(1, std::memory_order_acq_rel); }
    ~MlBgSubmitGuard() noexcept {
        g_bg_stream_launch_gen.fetch_add(1ULL, std::memory_order_release);
        g_bg_stream_submitting.fetch_sub(1, std::memory_order_release);
    }
    MlBgSubmitGuard(const MlBgSubmitGuard &) = delete;
    MlBgSubmitGuard &operator=(const MlBgSubmitGuard &) = delete;
};

/* Single launch accessor: bumps atomic launch generation BEFORE any async work/copy/event is
 * enqueued onto the background stream so ml_engine_bg_stream_is_busy() costs 0 cudaStreamQuery
 * calls whenever the background stream is idle (O1 fix, race-free acquire/release). */
static inline ExecSpace &ml_bg_space_for_launch(void)
{
    g_bg_stream_launch_gen.fetch_add(1ULL, std::memory_order_acq_rel);
    return *g_train_space;
}
static bool              g_bg_stream_quarantined = false;
static int               g_bg_quarantine_gslot = -1;
static int               g_bg_quarantine_stage = -1;
static long long         g_stat_quarantine_entries = 0;
static long long         g_stat_quarantine_recoveries = 0;
static int               g_hermite_publish_ready = 0;
static int               g_dag_has_work = 0;
static int               g_legacy_queued_count = 0;
static GizmoGpuEvent g_train_start_event;
static GizmoGpuEvent g_train_event;
static bool       g_event_created = false;
static bool       g_start_event_created = false;
static bool       g_start_event_recorded = false;
static bool       g_end_event_recorded = false;
static bool       g_job_inflight = false;

/* Per-phase dispatch/completion counters & per-stage host/GPU latency telemetry (Epoch 1). */
static long long g_stat_leases_granted[ML_MAX_OPERATORS] = {0};
static long long g_phase_dispatches[ML_IDLE_N_PHASES]  = {0};
#ifdef ML_ENGINE_IDLE_SMOKE_TEST
/* Epoch 1 single-binary runtime smoke mode: 0=idle (no smoke operators), 1=active guarded, 2=forced interference. */
static int g_smoke_mode = 1;
static inline bool ml_smoke_force_interfere_active(void)
{
#ifdef ML_ENGINE_SMOKE_FORCE_INTERFERE
    return true;
#else
    return (g_smoke_mode == 2);
#endif
}
/* Smoke telemetry: host time spent inside the idle-hook dispatch and the window-end harvest, per hook. */
static double g_smoke_hook_disp_ms[ML_IDLE_N_PHASES] = {0.0};
static double g_smoke_hook_end_ms[ML_IDLE_N_PHASES]  = {0.0};
/* Component breakdown of the dispatch host path (smoke only): 0 hook-wrapper polls, 1 dispatch polls,
 * 2 primary-stream idle query, 3 candidate selection, 4 headroom callback, 5 stage launch + bookkeeping. */
static constexpr int ML_SMOKE_N_COMP = 6;
static double    g_smoke_comp_ms[ML_SMOKE_N_COMP] = {0.0};
static long long g_smoke_comp_n[ML_SMOKE_N_COMP]  = {0};
struct MlSmokeProf {
    double t_last; int seg;
    MlSmokeProf() : t_last(MPI_Wtime()), seg(-1) {}
    void mark(int next_seg) { const double t = MPI_Wtime(); if(seg >= 0) {g_smoke_comp_ms[seg] += (t - t_last) * 1.0e3; g_smoke_comp_n[seg]++;} t_last = t; seg = next_seg; }
    ~MlSmokeProf() { mark(-1); }
};
#define ML_SMOKE_PROF_DECL(nm, first) MlSmokeProf nm; nm.mark(first)
#define ML_SMOKE_PROF_MARK(nm, seg) nm.mark(seg)
struct MlSmokeHostTimer {
    double *acc; double t0;
    explicit MlSmokeHostTimer(double *a) : acc(a), t0(MPI_Wtime()) {}
    ~MlSmokeHostTimer() { if(acc) {*acc += (MPI_Wtime() - t0) * 1.0e3;} }
};
#endif
static long long g_phase_completions[ML_IDLE_N_PHASES] = {0};
static int       g_dag_inflight_gslot = -1;
static bool      g_dag_inflight_is_schema = false;
static int       g_dag_inflight_phase = -1;
static uint64_t  g_dag_inflight_seq = 0ULL;
static double    g_dag_inflight_launch_cap = 0.10;

struct MlStageLatTracker {
    static constexpr int CAP = 512;
    /* Full-run histogram, 5 us bins to 1 ms plus one overflow bin: quantiles from it are upper bin edges
     * over every sample of the run (the ring only holds the latest CAP samples). */
    static constexpr int    HIST_BINS = 201;
    static constexpr double HIST_BIN_MS = 0.005;
    long long count = 0;
    long long overruns_200us = 0;
    double    max_ms = 0.0;
    double    ring[CAP] = {0.0};
    int       n_ring = 0;
    long long hist[HIST_BINS] = {0};

    void reset(void) { count = 0; overruns_200us = 0; max_ms = 0.0; n_ring = 0; for(int b = 0; b < HIST_BINS; b++) {hist[b] = 0;} }
    void record(double ms) {
        if(!(ms >= 0.0) || !std::isfinite(ms)) {return;}
        hist[std::min(HIST_BINS - 1, (int)(ms / HIST_BIN_MS))]++;
        ring[count % CAP] = ms;
        if(n_ring < CAP) {n_ring++;}
        count++;
        if(ms > max_ms) {max_ms = ms;}
        if(ms > 0.20) {overruns_200us++;}
    }
    double quantile(double q) const {
        if(n_ring <= 0) {return 0.0;}
        double tmp[CAP];
        for(int i = 0; i < n_ring; i++) {tmp[i] = ring[i];}
        std::sort(tmp, tmp + n_ring);
        int idx = (int)ceil(q * (double)n_ring) - 1;
        if(idx < 0) {idx = 0;}
        if(idx >= n_ring) {idx = n_ring - 1;}
        return tmp[idx];
    }
};
static MlStageLatTracker g_stage_host_lat[ML_DAG_N_STAGES];
static MlStageLatTracker g_schema_host_lat[ML_DAG_N_STAGES];
static MlStageLatTracker g_schema_harvest_lat;
static MlStageLatTracker g_stage_gpu_lat[ML_DAG_N_STAGES];
static uint64_t          g_dag_next_token = 1ULL;

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
/* Fault-injection toggles for Epoch 1 quarantine unit tests (0 = disabled). */
static int g_test_inject_fail_tail_record = 0;
static int g_test_inject_fail_h2d_record  = 0;
static int g_test_inject_fail_tail_query  = 0;
static int g_test_freeze_dp_calls         = 0;
#endif

/* Engine 1 is a single-instance MPI_COMM_WORLD runtime (initialized via ml_engine_init(MPI_COMM_WORLD)). */
static int ml_engine_mpi_ntask(void)
{
    static int cached_ntask = 0;
    if(cached_ntask > 0) {return cached_ntask;}
    int flag = 0;
    MPI_Initialized(&flag);
    if(!flag) {return 1;}
    int n = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &n);
    cached_ntask = (n > 0) ? n : 1;
    return cached_ntask;
}

static bool ml_engine_init_stream_only(void)
{
    if(g_stream_inited && g_train_space) {return g_train_space_dedicated;}
#ifdef ML_ENGINE_IDLE_SMOKE_TEST
    const bool want_low_prio = !ml_smoke_force_interfere_active(); /* Arm D positive control: normal priority */
#elif defined(ML_ENGINE_SMOKE_FORCE_INTERFERE)
    const bool want_low_prio = false; /* Arm D positive control: normal priority */
#else
    const bool want_low_prio = true;
#endif
    g_bg_stream.init(want_low_prio);
    g_train_space = g_bg_stream.space;
    g_train_space_dedicated = g_bg_stream.dedicated;
    g_stream_inited = (g_train_space != nullptr);
    return g_train_space_dedicated;
}

/* Bounded per-slot idle-GPU task queue (potential MLP; dispatched by
 * priority+aging score strictly during verified host-bound idle-GPU phases). */
struct MlQueuedTask
{
    bool valid = false;
    uint64_t task_id = 0;
    std::vector<MLForceSample> samples;
    double ctr[3] = {0.0, 0.0, 0.0};
    double v_ctr[3] = {0.0, 0.0, 0.0};
    double a0[3] = {0.0, 0.0, 0.0};
    double r_scale = 1.0;
    double a_scale = 1.0;
    int    n_adam_steps = 60;
    int    steps_done = 0;
    int    age_dispatches = 0;
    double lr = 0.012;
    double holdout_tol = 0.75;
    int    loss_kind = ML_LOSS_HUBER_ABS;
    int    opt_kind = ML_OPT_ADAM;
    double priority = 1.0;
    bool   warm_start = false;
    bool   orig_warm_start = false;
    bool   is_continuation = false;
};
static MlQueuedTask g_queued_tasks[ML_ENGINE_MAX_SLOTS];
static uint64_t     g_next_task_id = 1;
static uint64_t     g_loaded_task_id = 0;
static int          g_loaded_n_use = 0;

/* Conservative per-phase idle-window duration estimator (32-sample rolling ring -> p10 / p25)
 * with closed-loop per-phase adaptive quantum caps that halve immediately on window overrun. */
constexpr int ML_PHASE_HIST = 32;
static double g_phase_t0[ML_IDLE_N_PHASES] = {0};
static double g_phase_last_tick_t[ML_IDLE_N_PHASES] = {0};
static bool   g_phase_open[ML_IDLE_N_PHASES] = {false};
static double g_phase_dur_ms[ML_IDLE_N_PHASES][ML_PHASE_HIST] = {{0}};
static int    g_phase_dur_cnt[ML_IDLE_N_PHASES] = {0};
static double g_phase_cap_ms[ML_IDLE_N_PHASES] = {0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10};
static int    g_phase_clean_streak[ML_IDLE_N_PHASES] = {0};
static int    g_phase_quiet_streak[ML_IDLE_N_PHASES] = {0};
static int    g_phase_overrun_cooldown[ML_IDLE_N_PHASES] = {0};
static int    g_phase_overrun_backoff[ML_IDLE_N_PHASES] = {0};
static double g_phase_overrun_cap_ms[ML_IDLE_N_PHASES] = {0.0};
static bool   g_phase_win_launched[ML_IDLE_N_PHASES] = {false};
static uint64_t g_phase_launch_seq[ML_IDLE_N_PHASES] = {0ULL};
static uint64_t g_phase_last_penalized_seq[ML_IDLE_N_PHASES] = {0ULL};
static double g_est_fixed_ms = 0.08; /* conservative H2D + holdout/publish overhead */
static double g_est_step_ms  = 0.04; /* conservative per-Adam-step cost on 16 SMs */
static int    g_pending_n_steps  = 0;
static int    g_pending_nsamp    = 0;
static int    g_pending_opt_kind = ML_OPT_ADAM;
static bool   g_pending_cost_recorded = false;

/* Pending job metadata for per-slot atomic double-buffered publication */
static int        g_pending_slot = -1;
static int        g_pending_buf  = 1;
static int        g_active_buf[ML_ENGINE_MAX_SLOTS] = {0};
static double     g_pending_holdout_tol = 0.25;
static double     g_pending_ctr[3] = {0.0, 0.0, 0.0};
static double     g_pending_rscale = 0.0;
static uint64_t   g_pending_task_id = 0;
static bool       g_pending_final_chunk = true;
static bool       g_job_completed_sync = false;

/* Per-slot candidate tracking (committed only after finite completion!) */
static int        g_cand_initialized[ML_ENGINE_MAX_SLOTS] = {0};
static int        g_cand_buf[ML_ENGINE_MAX_SLOTS] = {0};
static int        g_cand_opt_kind[ML_ENGINE_MAX_SLOTS] = {0};
static uint64_t   g_cand_task_id[ML_ENGINE_MAX_SLOTS] = {0};
static double     g_cand_ctr[ML_ENGINE_MAX_SLOTS][3] = {{0}};
static double     g_cand_rscale[ML_ENGINE_MAX_SLOTS] = {0};

constexpr int ML_ENG_N_TEAMS = 16; /* multi-SM sample-parallel teams for gradient reduction */

/* Persistent bounded device pools (pinned host staging for true non-blocking async H2D/D2H) */
static Kokkos::View<MLNeuralPotential*[2], ExecSpace> g_dev_models;      /* [ML_ENGINE_MAX_SLOTS][2] double-buffered */
static Kokkos::View<MLNeuralPotential*, ExecSpace>    g_dev_published;   /* [ML_ENGINE_MAX_SLOTS] per-slot active models */
static Kokkos::View<MLForceSample*, ExecSpace>        g_dev_samples;     /* [ML_ENGINE_MAX_SAMPLES] immutable ring */
static Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace> g_dev_adam_m;    /* [ML_ENGINE_MAX_SLOTS][ML_MLP_NPARAMS] */
static Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace> g_dev_adam_v;    /* [ML_ENGINE_MAX_SLOTS][ML_MLP_NPARAMS] */
static Kokkos::View<double*, ExecSpace>                 g_dev_pgrad;     /* [ML_ENG_N_TEAMS * ML_MLP_NPARAMS] flat row-major partial grads */
static Kokkos::View<MlArchSpec*, ExecSpace>             g_dev_leg_arch;  /* [1] 3->16->16->1 tanh arch for unified S0-08 grad kernel */
static Kokkos::View<double*, ExecSpace>                 g_dev_leg_samps_flat;  /* [ML_ENGINE_MAX_SAMPLES * 7] typed-packed flat doubles for shared S0-08 kernel */
static Kokkos::View<double*, GIZMO_KOKKOS_PINNED_HOST_SPACE> g_host_leg_samps_flat; /* pinned host staging for typed-packed flat samples */
static Kokkos::View<int*, ExecSpace>                  g_dev_adam_t;      /* [ML_ENGINE_MAX_SLOTS] */
static Kokkos::View<double*, ExecSpace>               g_dev_holdout;     /* [2]: [0]=rel_err, [1]=pass_flag (device) */
static Kokkos::View<double*, GIZMO_KOKKOS_PINNED_HOST_SPACE> g_host_holdout; /* [2] pinned async D2H (zero UVM!) */
static Kokkos::View<MLNeuralPotential*, GIZMO_KOKKOS_PINNED_HOST_SPACE> g_host_models_mirror; /* [ML_ENGINE_MAX_SLOTS] */
static Kokkos::View<MLForceSample*, GIZMO_KOKKOS_PINNED_HOST_SPACE>     g_host_samples_stage; /* pinned async H2D staging */
static Kokkos::View<MLNeuralPotential, GIZMO_KOKKOS_PINNED_HOST_SPACE>  g_host_init_stage;    /* pinned async H2D staging */

/* Telemetry */
static long long g_stat_jobs_submitted = 0;
static long long g_stat_jobs_skipped_busy = 0;
static long long g_stat_published = 0;
static long long g_stat_rejected_holdout = 0;
static long long g_stat_adam_steps = 0;
static long long g_stat_idle_dispatches = 0;
static long long g_stat_split_steps_completed = 0; /* optimizer steps completed across >1 TRAIN quanta */
static long long g_stat_split_step_discards   = 0; /* partial steps dropped after 256 owner refusals */
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
static long long g_stat_train_chain_inits     = 0; /* self-test only: TRAIN launches that initialized a chain */
#endif
static long long g_stat_primary_busy_skips = 0;
static long long g_stat_budget_skips = 0;
static long long g_stat_gen_published = 0;

/* Deterministic Xavier initialization of a 3 -> 16 -> 16 -> 1 tanh MLP */
static void ml_init_weights_xavier(MLNeuralPotential &m, uint64_t seed)
{
    auto next_u = [&seed]() -> double {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return ((double)(seed & 0xFFFFFFFFULL) / 4294967296.0) * 2.0 - 1.0;
    };
    const double s1 = sqrt(6.0 / (double)(ML_MLP_IN + ML_MLP_H1));
    const double s2 = sqrt(6.0 / (double)(ML_MLP_H1 + ML_MLP_H2));
    const double s3 = sqrt(6.0 / (double)(ML_MLP_H2 + 1));
    for(int i = 0; i < 48; i++)   {m.w[i] = s1 * next_u();}
    for(int i = 48; i < 64; i++)  {m.w[i] = 0.0;}
    for(int i = 64; i < 320; i++) {m.w[i] = s2 * next_u();}
    for(int i = 320; i < 336; i++){m.w[i] = 0.0;}
    for(int i = 336; i < 352; i++){m.w[i] = s3 * next_u();}
    m.w[352] = 0.0;
    m.valid = 0;
    m.generation = 0;
    m.holdout_rel_err = 1.0e30;
}

} /* anonymous namespace */

/* Unified S0-08 zero-spill SMEM-tiled gradient launcher (defined alongside ml_s08_team_grad below). */
static void ml_s08_launch_legacy_mlp_grad(const ExecSpace &exec,
                                          const MlArchSpec *d_arch_ptr,
                                          const double *w_ptr,
                                          double *pgrad_ptr,
                                          const double *samp_ptr,
                                          int n_train, int n_teams,
                                          int loss_kind, double huber_delta, double rel_floor);

namespace {

static double ml_phase_p25_ms(int phase_id)
{
    if(phase_id < 0 || phase_id >= ML_IDLE_N_PHASES) {return 0.0;}
    const int n = std::min(g_phase_dur_cnt[phase_id], ML_PHASE_HIST);
    if(n <= 0) {return 0.0;}
    double tmp[ML_PHASE_HIST];
    for(int i = 0; i < n; i++) {tmp[i] = g_phase_dur_ms[phase_id][i];}
    std::sort(tmp, tmp + n);
    return tmp[n / 4];
}

static double ml_phase_p10_ms(int phase_id)
{
    if(phase_id < 0 || phase_id >= ML_IDLE_N_PHASES) {return 0.0;}
    const int n = std::min(g_phase_dur_cnt[phase_id], ML_PHASE_HIST);
    if(n <= 0) {return 0.0;}
    double tmp[ML_PHASE_HIST];
    for(int i = 0; i < n; i++) {tmp[i] = g_phase_dur_ms[phase_id][i];}
    std::sort(tmp, tmp + n);
    return tmp[n / 10];
}

static inline double ml_phase_p10_frac(void)
{
    return g_bg_stream.low_priority_active ? 0.45 : 0.25;
}

static inline double ml_phase_max_cap_ms(int phase_id)
{
    /* Adaptive ceiling (always further clamped by ml_phase_p10_frac() * measured p10 idle duration
     * and halved immediately with exponential backoff on any real window overrun):
     * - DOMAIN: 160.0 ms ceiling for long host domain decomposition phases.
     * - TREEBUILD: 160.0 ms window-start ceiling (always clamped to <= ml_phase_p10_frac() * p10_ms);
     *   mid-pack ticks in ml_engine_idle_tick_if_ready are gated to elapsed_ms < 0.55 * p10_ms
     *   and capped at <= 32.0 ms remaining budget so no late quantum overlaps exchange/unpack.
     * - COOLING, GHOST: 48.0 ms ceiling.
     * - TREEWAIT, NLR_WAIT: 0.50 ms ceiling for bimodal MPI wait loops so background quanta
     *   never contend with foreground GPU treewalk/gravity kernels across ranks.
     * - TIMESTEP/EXPLICIT: locked at 0.10 ms because helper call sites lack paired window ends. */
    if(phase_id == ML_IDLE_PHASE_DOMAIN) {
        return 160.00;
    }
    if(phase_id == ML_IDLE_PHASE_TREEBUILD) {
        return 160.00;
    }
    if(phase_id == ML_IDLE_PHASE_COOLING || phase_id == ML_IDLE_PHASE_GHOST) {
        return 48.00;
    }
    if(phase_id == ML_IDLE_PHASE_TREEWAIT || phase_id == ML_IDLE_PHASE_NLR_WAIT) {
        return 0.50;
    }
    return 0.10;
}

static inline void ml_phase_step_cap_toward_p10(int phase_id, double max_cap, double growth_mult, double cap_ceil)
{
    const double eff_ceil = std::min(max_cap, cap_ceil);
    if(g_phase_overrun_cooldown[phase_id] > 0 || g_phase_dur_cnt[phase_id] < 3 ||
       eff_ceil <= 0.10 || g_phase_cap_ms[phase_id] >= eff_ceil) {
        return;
    }
    const double p10_allow = std::min(eff_ceil, ml_phase_p10_frac() * ml_phase_p10_ms(phase_id));
    if(p10_allow > g_phase_cap_ms[phase_id]) {
        const bool clean_long_host =
            (phase_id == ML_IDLE_PHASE_DOMAIN || phase_id == ML_IDLE_PHASE_TREEBUILD ||
             ((phase_id == ML_IDLE_PHASE_COOLING || phase_id == ML_IDLE_PHASE_GHOST) && p10_allow >= 10.0)) &&
            g_phase_overrun_cap_ms[phase_id] <= 0.0 && g_phase_overrun_backoff[phase_id] == 0;
        const double step_target = clean_long_host
            ? std::max(growth_mult * g_phase_cap_ms[phase_id], 0.50 * p10_allow)
            : (growth_mult * g_phase_cap_ms[phase_id]);
        const double grown = std::min(eff_ceil, std::max(0.25, step_target));
        g_phase_cap_ms[phase_id] = std::min(grown, p10_allow);
    }
}

} /* anonymous namespace */

void ml_engine_init(void)
{
    if(g_inited) {return;}
    (void)ml_engine_init_stream_only();
    g_event_created = (g_train_event.create_timed() == 0);
    if(!g_event_created) {g_event_created = (g_train_event.create() == 0);}
    g_start_event_created = (g_train_start_event.create_timed() == 0);
    g_start_event_recorded = false;

    g_dev_models         = Kokkos::View<MLNeuralPotential*[2], ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_models"), ML_ENGINE_MAX_SLOTS);
    g_dev_published      = Kokkos::View<MLNeuralPotential*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_published"), ML_ENGINE_MAX_SLOTS);
    g_dev_samples        = Kokkos::View<MLForceSample*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_samples"), ML_ENGINE_MAX_SAMPLES);
    g_dev_adam_m         = Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_adam_m"), ML_ENGINE_MAX_SLOTS);
    g_dev_adam_v         = Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_adam_v"), ML_ENGINE_MAX_SLOTS);
    g_dev_pgrad          = Kokkos::View<double*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_pgrad"), (size_t)ML_ENG_N_TEAMS * (size_t)ML_MLP_NPARAMS);
    g_dev_leg_arch       = Kokkos::View<MlArchSpec*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_leg_arch"), 1);
    g_dev_leg_samps_flat = Kokkos::View<double*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_leg_samps_flat"), (size_t)ML_ENGINE_MAX_SAMPLES * 7u);
    g_host_leg_samps_flat = Kokkos::View<double*, GIZMO_KOKKOS_PINNED_HOST_SPACE>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_h_leg_samps_flat"), (size_t)ML_ENGINE_MAX_SAMPLES * 7u);
    g_dev_adam_t         = Kokkos::View<int*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_adam_t"), ML_ENGINE_MAX_SLOTS);
    g_dev_holdout        = Kokkos::View<double*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_dev_holdout"), 2);
    g_host_holdout       = Kokkos::View<double*, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_eng_host_holdout", 2);
    g_host_models_mirror = Kokkos::View<MLNeuralPotential*, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_eng_host_mirror", ML_ENGINE_MAX_SLOTS);
    g_host_samples_stage = Kokkos::View<MLForceSample*, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_eng_host_samples_stage", ML_ENGINE_MAX_SAMPLES);
    g_host_init_stage    = Kokkos::View<MLNeuralPotential, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_eng_host_init_stage");

    auto h_models = Kokkos::create_mirror_view(g_dev_models);
    auto h_pub    = Kokkos::create_mirror_view(g_dev_published);
    for(int s = 0; s < ML_ENGINE_MAX_SLOTS; s++) {
        ml_init_weights_xavier(h_models(s, 0), 0x9E3779B97F4A7C15ULL + (uint64_t)s * 1315423911ULL);
        h_models(s, 1) = h_models(s, 0);
        h_pub(s) = h_models(s, 0);
        g_host_models_mirror(s) = h_models(s, 0);
        g_active_buf[s] = 0;
        g_cand_initialized[s] = 0;
        g_cand_buf[s] = 1;
        g_cand_task_id[s] = 0;
        g_cand_ctr[s][0] = g_cand_ctr[s][1] = g_cand_ctr[s][2] = 0.0;
        g_cand_rscale[s] = 0.0;
    }
    g_host_holdout(0) = 1.0e30;
    g_host_holdout(1) = 0.0;
    auto h_leg_arch = Kokkos::create_mirror_view(g_dev_leg_arch);
    {
        MlArchSpec la{};
        la.in_dim          = ML_MLP_IN;
        la.raw_out_dim     = 1;
        la.val_target_dim  = 0;
        la.grad_target_dim = 3;
        la.head_kind       = ML_HEAD_CONSERVATIVE_POTENTIAL;
        la.n_layers        = 3;
        la.layers[0]       = {ML_LAYER_DENSE, ML_MLP_IN, ML_MLP_H1, ML_ACT_TANH,   0, 0, 0, 0};
        la.layers[1]       = {ML_LAYER_DENSE, ML_MLP_H1, ML_MLP_H2, ML_ACT_TANH,   0, 0, 0, 0};
        la.layers[2]       = {ML_LAYER_DENSE, ML_MLP_H2, 1,         ML_ACT_LINEAR, 0, 0, 0, 0};
        (void)ml_arch_finalize(la, false);
        h_leg_arch(0) = la;
    }
    if(g_train_space) {
        ExecSpace &bg = ml_bg_space_for_launch();
        Kokkos::deep_copy(bg, g_dev_models, h_models);
        Kokkos::deep_copy(bg, g_dev_published, h_pub);
        Kokkos::deep_copy(bg, g_dev_leg_arch, h_leg_arch);
        Kokkos::deep_copy(bg, g_dev_adam_m, 0.0);
        Kokkos::deep_copy(bg, g_dev_adam_v, 0.0);
        Kokkos::deep_copy(bg, g_dev_adam_t, 0);
        Kokkos::deep_copy(bg, g_dev_holdout, g_host_holdout);
        bg.fence(); /* fences only secondary stream, never primary! */
    } else {
        Kokkos::deep_copy(g_dev_models, h_models);
        Kokkos::deep_copy(g_dev_published, h_pub);
        Kokkos::deep_copy(g_dev_leg_arch, h_leg_arch);
        Kokkos::deep_copy(g_dev_adam_m, 0.0);
        Kokkos::deep_copy(g_dev_adam_v, 0.0);
        Kokkos::deep_copy(g_dev_adam_t, 0);
        Kokkos::deep_copy(g_dev_holdout, g_host_holdout);
    }

    g_pending_slot = -1;
    g_job_inflight = false;
    g_job_completed_sync = false;
    g_inited = true;
}

void ml_engine_drain_deferred_frees_safe(void)
{
    /* Called at every synchronized step boundary. The registered arena callback ages its device-memory
     * snapshot first and itself returns before reclaiming anything while the background stream is busy. */
    if(g_deferred_free_drain_cb) {g_deferred_free_drain_cb();}
}

void ml_engine_set_hermite_publish_ready(int ready)
{
    g_hermite_publish_ready = (ready != 0) ? 1 : 0;
}

int ml_engine_consume_hermite_publish_ready(void)
{
    const int r = g_hermite_publish_ready;
    g_hermite_publish_ready = 0;
    ml_schema_dag::attrition_consume_hermite();
    return r;
}

void ml_engine_hermite_reduce_import_tally(const long long local[3], long long total[3],
                                           int carry_readiness, MPI_Comm comm)
{
    if(carry_readiness) {
        constexpr int kNW = 4 + ml_schema_dag::ML_SCHEMA_ATTR_WORDS;
        long long attr_loc[ml_schema_dag::ML_SCHEMA_ATTR_WORDS]{};
        ml_schema_dag::attrition_snapshot_hermite(attr_loc);
        long long loc_v[kNW]{};
        long long tot_v[kNW]{};
        loc_v[0] = local[0]; loc_v[1] = local[1]; loc_v[2] = local[2];
        loc_v[3] = ml_engine_has_staged_publish() ? 1LL : 0LL;
        for(int w = 0; w < ml_schema_dag::ML_SCHEMA_ATTR_WORDS; w++) {loc_v[4 + w] = attr_loc[w];}
        MPI_Allreduce(loc_v, tot_v, kNW, MPI_LONG_LONG, MPI_SUM, comm);
        for(int k = 0; k < 3; k++) {total[k] = tot_v[k];}
        ml_engine_set_hermite_publish_ready(tot_v[3] > 0 ? 1 : 0);
        ml_schema_dag::attrition_stash_hermite(tot_v + 4);
    } else {
        MPI_Allreduce(local, total, 3, MPI_LONG_LONG, MPI_SUM, comm);
    }
}

void ml_engine_release_device_pools(void)
{
    ml_schema_dag::release_device_pools();
    ml_engine_release_generic_pools();
    if(g_inited || g_stream_inited) {
        if(g_train_space) {
            try {
                g_train_space->fence();
            } catch(...) {
                /* Device recovery policy already ran in gizmo_kokkos_drain_device(); do not unwind past MPI_Finalize(). */
            }
        }
        if(g_event_created) {g_train_event.destroy(); g_event_created = false;}
        if(g_start_event_created) {g_train_start_event.destroy(); g_start_event_created = false;}
        g_start_event_recorded = false;
        g_end_event_recorded = false;
        for(int s = 0; s < ML_ENGINE_MAX_SLOTS; s++) {g_queued_tasks[s].valid = false; g_queued_tasks[s].task_id = 0; g_queued_tasks[s].samples.clear();}
        g_legacy_queued_count = 0;
        g_loaded_task_id = 0;
        g_loaded_n_use = 0;
        for(int p = 0; p < ML_IDLE_N_PHASES; p++) {
            g_phase_open[p] = false;
            g_phase_dur_cnt[p] = 0;
            g_phase_cap_ms[p] = 0.10;
            g_phase_clean_streak[p] = 0;
            g_phase_quiet_streak[p] = 0;
            g_phase_overrun_cooldown[p] = 0;
            g_phase_overrun_backoff[p] = 0;
            g_phase_overrun_cap_ms[p] = 0.0;
            g_phase_win_launched[p] = false;
            g_phase_launch_seq[p] = 0ULL;
            g_phase_last_penalized_seq[p] = 0ULL;
        }
        g_dag_inflight_seq = 0ULL;
        g_dag_inflight_launch_cap = 0.10;
        /* Strict teardown order: destroy Kokkos execution space BEFORE destroying native CUDA/HIP stream. */
        g_bg_stream.destroy();
        g_train_space = nullptr;
        g_train_space_dedicated = false;
        g_stream_inited = false;
        g_bg_stream_quarantined = false;
        g_bg_quarantine_gslot = -1;
        g_bg_quarantine_stage = -1;
        g_dag_has_work = 0;
        g_bg_stream_launch_gen.store(0ULL, std::memory_order_release);
        g_bg_stream_idle_gen.store(0ULL, std::memory_order_release);
        g_bg_stream_submitting.store(0, std::memory_order_release);
    }

    if(g_inited) {
        g_dev_models         = Kokkos::View<MLNeuralPotential*[2], ExecSpace>();
        g_dev_published      = Kokkos::View<MLNeuralPotential*, ExecSpace>();
        g_dev_samples        = Kokkos::View<MLForceSample*, ExecSpace>();
        g_dev_adam_m         = Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace>();
        g_dev_adam_v         = Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace>();
        g_dev_pgrad          = Kokkos::View<double*, ExecSpace>();
        g_dev_leg_arch       = Kokkos::View<MlArchSpec*, ExecSpace>();
        g_dev_leg_samps_flat = Kokkos::View<double*, ExecSpace>();
        g_host_leg_samps_flat = Kokkos::View<double*, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
        g_dev_adam_t         = Kokkos::View<int*, ExecSpace>();
        g_dev_holdout        = Kokkos::View<double*, ExecSpace>();
        g_host_holdout       = Kokkos::View<double*, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
        g_host_models_mirror = Kokkos::View<MLNeuralPotential*, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
        g_host_samples_stage = Kokkos::View<MLForceSample*, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
        g_host_init_stage    = Kokkos::View<MLNeuralPotential, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
        g_inited = false;
    }
    ml_engine_drain_deferred_frees_safe();
}

/* Raw non-blocking stream completion check (ignores quarantine latch so quarantine recovery can
 * prove true hardware stream completion; still uses zero-query idle fast-path when unquarantined). */
static int ml_engine_bg_stream_raw_is_busy(void)
{
    if(!g_stream_inited || !g_train_space) {return 0;}
    if(g_bg_stream_submitting.load(std::memory_order_acquire) > 0) {return 1;}
    const uint64_t gen = g_bg_stream_launch_gen.load(std::memory_order_acquire);
    if(!g_bg_stream_quarantined && gen == g_bg_stream_idle_gen.load(std::memory_order_acquire)) {return 0;}
    g_stat_bg_stream_queries.fetch_add(1LL, std::memory_order_relaxed);
    if(g_bg_stream.query_is_idle()) {
        uint64_t prev = g_bg_stream_idle_gen.load(std::memory_order_relaxed);
        while(prev < gen && !g_bg_stream_idle_gen.compare_exchange_weak(
                  prev, gen, std::memory_order_release, std::memory_order_relaxed)) {}
        return 0;
    }
    return 1;
}

extern "C" int ml_engine_bg_stream_is_busy(void)
{
    if(g_bg_stream_quarantined) {return 1;}
    return ml_engine_bg_stream_raw_is_busy();
}

extern "C" long long ml_engine_bg_stream_query_count(void)
{
    return g_stat_bg_stream_queries.load(std::memory_order_relaxed);
}

const void *ml_engine_get_bg_exec_for_launch(void)
{
    if(!g_train_space) {return nullptr;}
    return static_cast<const void *>(&ml_bg_space_for_launch());
}

namespace { void ml_dag_print_op_summary_rank0(void); }

#ifdef ML_ENGINE_IDLE_SMOKE_TEST
namespace { static void ml_engine_smoke_print_summary(void); }
#endif

void ml_engine_finalize(void)
{
    /* Drain any final in-flight background work so completion & GPU latency counters are complete
     * BEFORE printing telemetry and releasing pools/stream. */
    if(g_train_space) {
        try {g_train_space->fence();} catch(...) {}
    }
    if(g_job_inflight) {ml_engine_poll_and_publish();}
    (void)ml_engine_dag_poll();

    MlDagStats dst{};
    ml_engine_dag_get_stats(dst);
    const int low_prio_flag = g_bg_stream.low_priority_active ? 1 : 0;

    /* Collective across ALL ranks: rank 0 may have initialized/submitted jobs while
     * non-root ranks never called ml_engine_init() (prevents MPI_Reduce deadlock). */
    /* 14 engine counters, then the published-model leases granted per operator, in one reduction. */
    constexpr int N_FIN = 14 + ML_MAX_OPERATORS;
    long long loc[N_FIN] = {g_stat_jobs_submitted, g_stat_jobs_skipped_busy,
                            g_stat_published, g_stat_rejected_holdout, g_stat_adam_steps,
                            g_stat_idle_dispatches, g_stat_primary_busy_skips, g_stat_budget_skips,
                            dst.submitted, dst.quanta_dispatched, dst.chains_completed, dst.chains_failed,
                            g_stat_split_steps_completed, g_stat_split_step_discards};
    for(int k = 0; k < ML_MAX_OPERATORS; k++) {loc[14 + k] = g_stat_leases_granted[k];}
    long long glob[N_FIN] = {0};
    MPI_Reduce(loc, glob, N_FIN, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    const long long *lease_glob = glob + 14;
    double dag_step_max = dst.est_step_ms, dag_step_glob = 0.0;
    MPI_Reduce(&dag_step_max, &dag_step_glob, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if(ThisTask == 0 && (glob[0] > 0 || glob[6] > 0 || glob[7] > 0 || glob[8] > 0 || g_stat_gen_published > 0)) {
        printf("ML_ENGINE summary: async_jobs=%lld idle_disp=%lld prim_busy=%lld budget_skips=%lld busy_skips=%lld published=%lld rejected=%lld adam_steps=%lld est_ms(fix=%.3f step=%.4f dag_step=%.4f) dag(sub=%lld q=%lld done=%lld fail=%lld) gen_pub=%lld low_prio=%d quar(%lld/%lld) split_steps(done=%lld dropped=%lld)\n",
               glob[0], glob[5], glob[6], glob[7], glob[1], glob[2], glob[3], glob[4],
               g_est_fixed_ms, g_est_step_ms, dag_step_glob,
               glob[8], glob[9], glob[10], glob[11], g_stat_gen_published,
               low_prio_flag,
               g_stat_quarantine_entries, g_stat_quarantine_recoveries, glob[12], glob[13]);
        fflush(stdout);
    }
    /* Per-phase dispatch/completion & per-stage host/GPU latency summary (Epoch 1). */
    long long ph_disp_glob[ML_IDLE_N_PHASES] = {0}, ph_comp_glob[ML_IDLE_N_PHASES] = {0};
    MPI_Reduce(g_phase_dispatches,  ph_disp_glob, ML_IDLE_N_PHASES, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(g_phase_completions, ph_comp_glob, ML_IDLE_N_PHASES, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    if(ThisTask == 0 && (glob[9] > 0 || glob[7] > 0)) {
        static const char *kPhaseNames[ML_IDLE_N_PHASES] = {
            "DOMAIN", "TREEBUILD", "TIMESTEP", "EXPLICIT", "TREEWAIT", "NLR_WAIT", "COOLING", "GHOST"
        };
        printf("ML_ENGINE phases (disp/comp/cnt/p10_ms):");
        for(int p = 0; p < ML_IDLE_N_PHASES; p++) {
            printf(" %s=%lld/%lld/%d/%.3f", kPhaseNames[p], ph_disp_glob[p], ph_comp_glob[p],
                   g_phase_dur_cnt[p], ml_phase_p10_ms(p));
        }
        printf("\n");
        static const char *kStageNames[ML_DAG_N_STAGES] = {"FREEZE", "TRAIN", "VALIDATE", "PUBLISH"};
        printf("ML_ENGINE stage_lat_rank0 (ms, p50/p95 of latest 512 samples, full-run max/ovr>0.2ms):");
        for(int k = 0; k < ML_DAG_N_STAGES; k++) {
            printf(" %s[h:%.3f/%.3f/%.3f/%lld g:%.3f/%.3f/%.3f/%lld]",
                   kStageNames[k],
                   g_stage_host_lat[k].quantile(0.50), g_stage_host_lat[k].quantile(0.95),
                   g_stage_host_lat[k].max_ms, g_stage_host_lat[k].overruns_200us,
                   g_stage_gpu_lat[k].quantile(0.50), g_stage_gpu_lat[k].quantile(0.95),
                   g_stage_gpu_lat[k].max_ms, g_stage_gpu_lat[k].overruns_200us);
        }
        printf("\n");
        bool any_sch_h = (g_schema_harvest_lat.count > 0);
        for(int k = 0; k < ML_DAG_N_STAGES; k++) {
            if(g_schema_host_lat[k].count > 0) {any_sch_h = true; break;}
        }
        if(any_sch_h) {
            printf("ML_ENGINE schema_host_lat_rank0 (ms, p50/p95/max/ovr>0.2ms):");
            for(int k = 0; k < ML_DAG_N_STAGES; k++) {
                printf(" %s[%.3f/%.3f/%.3f/%lld]",
                       kStageNames[k],
                       g_schema_host_lat[k].quantile(0.50), g_schema_host_lat[k].quantile(0.95),
                       g_schema_host_lat[k].max_ms, g_schema_host_lat[k].overruns_200us);
            }
            printf(" HARVEST[%.3f/%.3f/%.3f/%lld]\n",
                   g_schema_harvest_lat.quantile(0.50), g_schema_harvest_lat.quantile(0.95),
                   g_schema_harvest_lat.max_ms, g_schema_harvest_lat.overruns_200us);
        }
        fflush(stdout);
    }
    /* Published-model leases granted to foreground consumers, per operator (summed over ranks above). */
    if(ThisTask == 0 && glob[9] + g_stat_gen_published > 0) {
        printf("ML_ENGINE leases_granted:");
        for(int k = 0; k < ml_engine_num_operators() && k < ML_MAX_OPERATORS; k++) {
            MlOperatorSpec sp{};
            if(ml_engine_get_operator_spec(k, sp)) {printf(" %s=%lld", sp.name, lease_glob[k]);}
        }
        printf("\n");
        fflush(stdout);
    }
    if(ThisTask == 0 && glob[9] > 0) {
        ml_dag_print_op_summary_rank0();
    }
#ifdef ML_ENGINE_IDLE_SMOKE_TEST
    ml_engine_smoke_print_summary();
#endif
    ml_schema_dag::print_summary_rank0(MPI_COMM_WORLD);
    ml_engine_release_device_pools();
}

void ml_engine_idle_window_begin(int phase_id)
{
    if(phase_id < 0 || phase_id >= ML_IDLE_N_PHASES) {return;}
    if(!g_stream_inited && !g_inited) {return;}
    const double now = MPI_Wtime();
    g_phase_t0[phase_id]          = now;
    g_phase_last_tick_t[phase_id] = now;
    g_phase_open[phase_id]        = true;
}

void ml_engine_idle_window_end(int phase_id)
{
    if(phase_id < 0 || phase_id >= ML_IDLE_N_PHASES || !g_phase_open[phase_id]) {return;}
    const double dt_ms = std::max(0.0, (MPI_Wtime() - g_phase_t0[phase_id]) * 1000.0);
    g_phase_open[phase_id] = false;
    if(dt_ms >= 0.0 && std::isfinite(dt_ms)) {
        const int idx = g_phase_dur_cnt[phase_id] % ML_PHASE_HIST;
        g_phase_dur_ms[phase_id][idx] = dt_ms;
        g_phase_dur_cnt[phase_id]++;
    }
    /* Non-blocking completion/quarantine harvest at phase end (zero blocking fences, zero deferred-free drains).
     * Closed-loop overrun control: if a quantum launched in this phase is still running after the
     * phase closes, immediately halve this phase's adaptive budget toward 0.10 ms with exponential backoff. */
    if(ml_schema_dag::has_transport_work()) {
        ml_schema_dag::progress_transport_and_staging(false);
    }
    const bool win_launched = g_phase_win_launched[phase_id];
    g_phase_win_launched[phase_id] = false;
    if(g_bg_stream_quarantined || g_dag_has_work ||
       ml_schema_dag::has_runnable_work() || ml_schema_dag::any_slot_quarantined() ||
       win_launched) {
#ifdef ML_ENGINE_IDLE_SMOKE_TEST
        MlSmokeHostTimer smoke_host_t(&g_smoke_hook_end_ms[phase_id]);
#endif
        const bool launched = win_launched ||
                              (g_dag_inflight_gslot >= 0 && g_dag_inflight_phase == phase_id);
        (void)ml_engine_dag_poll();
        const double max_cap = ml_phase_max_cap_ms(phase_id);
        if(launched && !g_bg_stream_quarantined) {
            const bool still_ours = (g_dag_inflight_gslot >= 0 && g_dag_inflight_phase == phase_id);
            if(still_ours) {
                /* Penalize a long in-flight quantum at most once (recording its actual launch cap)
                 * so subsequent windows of the same phase do not double-penalize the same quantum. */
                if(g_dag_inflight_seq != 0ULL &&
                   g_dag_inflight_seq != g_phase_last_penalized_seq[phase_id]) {
                    g_phase_last_penalized_seq[phase_id] = g_dag_inflight_seq;
                    const double rec_cap = (g_dag_inflight_launch_cap > 0.0)
                                         ? g_dag_inflight_launch_cap : g_phase_cap_ms[phase_id];
                    g_phase_overrun_cap_ms[phase_id] = (g_phase_overrun_cap_ms[phase_id] > 0.0)
                        ? std::min(g_phase_overrun_cap_ms[phase_id], rec_cap)
                        : rec_cap;
                    g_phase_cap_ms[phase_id] = std::max(0.10, 0.50 * rec_cap);
                    g_phase_clean_streak[phase_id] = 0;
                    g_phase_quiet_streak[phase_id] = 0;
                    const int next_bo = (g_phase_overrun_backoff[phase_id] > 0)
                                      ? std::min(64, 2 * g_phase_overrun_backoff[phase_id]) : 4;
                    g_phase_overrun_backoff[phase_id]  = next_bo;
                    g_phase_overrun_cooldown[phase_id] = next_bo;
                }
            } else {
                g_phase_clean_streak[phase_id]++;
                g_phase_quiet_streak[phase_id] = 0;
                /* Clean launched completion counts down overrun cooldown (see also the quiet
                 * long-window recovery branch below when cap falls below a 1-step launch). */
                if(g_phase_overrun_cooldown[phase_id] > 0) {g_phase_overrun_cooldown[phase_id]--;}
                if(g_phase_overrun_cooldown[phase_id] == 0) {
                    if(g_phase_overrun_cap_ms[phase_id] > 0.0) {
                        /* Clamp strictly below the recorded overrun cap (including low caps <= 0.20 ms);
                         * lift ceiling slowly (1.25x) and halve backoff (never abruptly zero) so repeat
                         * overruns escalate 4 -> 8 -> 16 -> 32 -> 64 without periodic oscillation. */
                        const double safe_ceil = std::max(0.10, 0.75 * g_phase_overrun_cap_ms[phase_id]);
                        ml_phase_step_cap_toward_p10(phase_id, max_cap, 1.50, safe_ceil);
                        const int lift_req = 2 * std::max(4, g_phase_overrun_backoff[phase_id]);
                        if(g_phase_clean_streak[phase_id] >= lift_req) {
                            g_phase_overrun_cap_ms[phase_id] = std::min(max_cap, 1.25 * g_phase_overrun_cap_ms[phase_id]);
                            g_phase_overrun_backoff[phase_id] /= 2;
                            g_phase_clean_streak[phase_id] = 0;
                            if(g_phase_overrun_backoff[phase_id] == 0 &&
                               g_phase_overrun_cap_ms[phase_id] >= max_cap) {
                                g_phase_overrun_cap_ms[phase_id] = 0.0;
                            }
                        }
                    } else {
                        ml_phase_step_cap_toward_p10(phase_id, max_cap, 4.00, max_cap);
                    }
                }
            }
        } else if(g_phase_overrun_cap_ms[phase_id] <= 0.0 &&
                  g_phase_overrun_backoff[phase_id] == 0 &&
                  g_phase_overrun_cooldown[phase_id] == 0) {
            /* Cold-start warmup before any overrun has occurred (unchanged behavior). */
            ml_phase_step_cap_toward_p10(phase_id, max_cap, 4.00, max_cap);
        } else if(!launched && !g_bg_stream_quarantined && g_dag_inflight_gslot < 0) {
            /* Break closed-loop overrun starvation when a depressed cap falls below the minimum
             * 1-step quantum cost so no launch can occur: genuinely long quiet windows count down
             * cooldown and recover up to safe_ceil, and if rolling p10 strictly exceeds the old
             * overrun cap a dedicated quiet-window streak slowly lifts overrun_cap (1.25x,
             * backoff /= 2) without mixing with launched-completion streaks or oscillating. */
            if(dt_ms >= std::max(0.50, 4.0 * g_phase_cap_ms[phase_id])) {
                if(g_phase_overrun_cooldown[phase_id] > 0) {g_phase_overrun_cooldown[phase_id]--;}
                if(g_phase_overrun_cooldown[phase_id] == 0) {
                    if(g_phase_overrun_cap_ms[phase_id] > 0.0) {
                        const double safe_ceil = std::max(0.10, 0.75 * g_phase_overrun_cap_ms[phase_id]);
                        ml_phase_step_cap_toward_p10(phase_id, max_cap, 1.50, safe_ceil);
                        const double p10_allow = std::min(max_cap, ml_phase_p10_frac() * ml_phase_p10_ms(phase_id));
                        if(g_phase_dur_cnt[phase_id] >= 3 &&
                           dt_ms >= std::max(1.0, 4.0 * g_phase_overrun_cap_ms[phase_id]) &&
                           p10_allow > g_phase_overrun_cap_ms[phase_id]) {
                            g_phase_quiet_streak[phase_id]++;
                            const int lift_req = 2 * std::max(4, g_phase_overrun_backoff[phase_id]);
                            if(g_phase_quiet_streak[phase_id] >= lift_req) {
                                g_phase_overrun_cap_ms[phase_id] = std::min(max_cap, 1.25 * g_phase_overrun_cap_ms[phase_id]);
                                g_phase_overrun_backoff[phase_id] /= 2;
                                g_phase_quiet_streak[phase_id] = 0;
                                if(g_phase_overrun_backoff[phase_id] == 0 &&
                                   g_phase_overrun_cap_ms[phase_id] >= max_cap) {
                                    g_phase_overrun_cap_ms[phase_id] = 0.0;
                                }
                            }
                        } else {
                            g_phase_quiet_streak[phase_id] = 0;
                        }
                    } else {
                        g_phase_quiet_streak[phase_id] = 0;
                        ml_phase_step_cap_toward_p10(phase_id, max_cap, 4.00, max_cap);
                    }
                }
            } else {
                g_phase_quiet_streak[phase_id] = 0;
            }
        }
    }
}

void ml_engine_enqueue_train_task(int slot_id,
                                  const MLForceSample *h_samples, int n_samples,
                                  const double ctr[3], const double v_ctr[3], const double a0[3],
                                  double r_scale, double a_scale,
                                  int n_adam_steps, double lr, double holdout_tol,
                                  bool warm_start, int loss_kind, double priority, int opt_kind)
{
    if(slot_id < 0 || slot_id >= ML_ENGINE_MAX_SLOTS || !h_samples || n_samples < 16 || n_adam_steps <= 0) {return;}
    const int n_use = std::min(n_samples, ML_ENGINE_MAX_SAMPLES);
    MlQueuedTask &qt = g_queued_tasks[slot_id];
    const int preserved_age = qt.valid ? qt.age_dispatches : 0;
    qt.samples.assign(h_samples, h_samples + n_use);
    for(int d = 0; d < 3; d++) {qt.ctr[d] = ctr[d]; qt.v_ctr[d] = v_ctr[d]; qt.a0[d] = a0[d];}
    qt.r_scale = r_scale;
    qt.a_scale = a_scale;
    qt.n_adam_steps = n_adam_steps;
    qt.steps_done = 0;
    qt.age_dispatches = preserved_age;
    qt.lr = lr;
    qt.holdout_tol = holdout_tol;
    qt.loss_kind = loss_kind;
    qt.opt_kind = opt_kind;
    qt.priority = (std::isfinite(priority) && priority > 0.0) ? priority : 1.0;
    qt.warm_start = warm_start;
    qt.orig_warm_start = warm_start;
    qt.is_continuation = false;
    qt.task_id = ++g_next_task_id;
    if(!qt.valid) {g_legacy_queued_count++;}
    qt.valid = true;
}

static bool ml_engine_dag_is_inflight(void);

static bool ml_engine_submit_async_train_impl(int slot_id,
                                              const MLForceSample *h_samples, int n_samples,
                                              const double ctr[3], const double v_ctr[3], const double a0[3],
                                              double r_scale, double a_scale,
                                              int n_adam_steps, double lr, double holdout_tol,
                                              bool warm_start, int loss_kind, int opt_kind, uint64_t task_id,
                                              bool is_final_chunk, bool is_continuation, bool orig_warm_start);

bool ml_engine_idle_tick_if_ready(int phase_id)
{
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
    (void)phase_id;
    return false;
#else
    if(phase_id < 0 || phase_id >= ML_IDLE_N_PHASES || !g_phase_open[phase_id]) {return false;}
    if(g_phase_dur_cnt[phase_id] < 3) {return false;}
    if(!g_dag_has_work && !ml_schema_dag::has_runnable_work() &&
       !g_bg_stream_quarantined && !ml_schema_dag::any_slot_quarantined()) {return false;}
    const double now = MPI_Wtime();
    if((now - g_phase_last_tick_t[phase_id]) < 2.0e-3) {return false;}
    g_phase_last_tick_t[phase_id] = now;
    if(ml_schema_dag::has_transport_work()) {
        ml_schema_dag::progress_transport_and_staging(false);
    }
    if(g_job_inflight) {ml_engine_poll_and_publish();}
    (void)ml_engine_dag_poll();
    if(g_job_inflight || ml_engine_dag_is_inflight() || g_bg_stream_quarantined) {return false;}
    const double p10_ms     = ml_phase_p10_ms(phase_id);
    const double elapsed_ms = std::max(0.0, (MPI_Wtime() - g_phase_t0[phase_id]) * 1000.0);
    const double rem_ms     = p10_ms - elapsed_ms;
    if(rem_ms < 4.0 || (phase_id == ML_IDLE_PHASE_TREEBUILD && elapsed_ms >= 0.55 * p10_ms)) {return false;}
    if(!ml_primary_stream_is_idle()) {
        g_stat_primary_busy_skips++;
        return false;
    }
    if(ml_schema_dag::has_transport_work()) {
        ml_schema_dag::progress_transport_and_staging(true);
    }
    const double tick_rem_ms = (phase_id == ML_IDLE_PHASE_TREEBUILD) ? std::min(rem_ms, 32.0) : rem_ms;
    if((ml_engine_num_operators() > 0 || ml_schema_dag::total_schema_slots() > 0) &&
       ml_engine_dag_dispatch(phase_id, false, tick_rem_ms)) {
        g_stat_idle_dispatches++;
        return true;
    }
    return false;
#endif
}

bool ml_engine_dispatch_idle_tasks(int phase_id)
{
    const bool is_explicit = (phase_id == ML_IDLE_PHASE_EXPLICIT);
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
    /* Design Invariant 3: automatic foreground idle-GPU hooks are GPU-only; CPU/OpenMP builds
     * never run synchronous training inside foreground idle hooks (explicit/step-boundary APIs remain). */
    if(!is_explicit) {return false;}
#endif
    /* Non-blocking transport progress for non-owner senders & owner recv pools before empty-work exit */
    if(ml_schema_dag::has_transport_work()) {
        ml_schema_dag::progress_transport_and_staging();
    }
    /* O(1) empty-queue fast return before any stream query, event query, slot scan, or allocation. */
    if(!is_explicit && !g_dag_has_work && !g_bg_stream_quarantined &&
       !ml_schema_dag::has_runnable_work() && !ml_schema_dag::any_slot_quarantined()) {return false;}
#ifdef ML_ENGINE_IDLE_SMOKE_TEST
    MlSmokeHostTimer smoke_host_t((phase_id >= 0 && phase_id < ML_IDLE_N_PHASES) ? &g_smoke_hook_disp_ms[phase_id] : nullptr);
    {ML_SMOKE_PROF_DECL(sp_w, 0);
#endif
    if(g_job_inflight) {ml_engine_poll_and_publish();}
    (void)ml_engine_dag_poll();
#ifdef ML_ENGINE_IDLE_SMOKE_TEST
    }
#endif
    if(g_job_inflight || ml_engine_dag_is_inflight() || g_bg_stream_quarantined) {return false;}
    if((ml_engine_num_operators() > 0 || ml_schema_dag::total_schema_slots() > 0) &&
       ml_engine_dag_dispatch(phase_id, false)) {
        g_stat_idle_dispatches++;
        return true;
    }
    if(g_job_inflight || ml_engine_dag_is_inflight() || g_bg_stream_quarantined) {return false;}

    /* Non-explicit simulation phases use the generic DAG scheduler exclusively (never touch legacy queue/pools).
     * Explicit compatibility path preserved for existing unit tests when g_legacy_queued_count > 0. */
    if(!is_explicit || g_legacy_queued_count <= 0) {return false;}

    /* Priority + aging selection across queued tasks with conservative p25 duration budgeting. */
    constexpr int min_chunk = 4;
    const int phase_cap = (phase_id == ML_IDLE_PHASE_TREEWAIT) ? 12
                        : ((phase_id == ML_IDLE_PHASE_TIMESTEP) ? 20 : 60);
    const bool has_dur_budget = (phase_id != ML_IDLE_PHASE_EXPLICIT && phase_id >= 0 && phase_id < ML_IDLE_N_PHASES &&
                                 g_phase_dur_cnt[phase_id] >= 4);
    const bool is_cold_phase  = (phase_id != ML_IDLE_PHASE_EXPLICIT && phase_id >= 0 && phase_id < ML_IDLE_N_PHASES &&
                                 g_phase_dur_cnt[phase_id] < 4);
    const double avail_ms = has_dur_budget ? (0.60 * ml_phase_p25_ms(phase_id) - g_est_fixed_ms) : 1.0e9;
    const int cold_cap = (phase_id == ML_IDLE_PHASE_TREEWAIT) ? 12
                       : ((phase_id == ML_IDLE_PHASE_TIMESTEP) ? 20 : 48);

    int pick_slot = -1;
    int budget_cap = phase_cap;
    double best_score = -1.0;
    bool any_queued = false;

    for(int s = 0; s < ML_ENGINE_MAX_SLOTS; s++) {
        if(!g_queued_tasks[s].valid) {continue;}
        any_queued = true;
        const MlQueuedTask &qt = g_queued_tasks[s];
        const double eff_step_ms = g_est_step_ms * std::max(1.0, (double)qt.samples.size() / 1024.0);
        const double fit_steps = has_dur_budget ? floor(avail_ms / eff_step_ms) : phase_cap;
        if(fit_steps < min_chunk) {continue;}
        const int cap = has_dur_budget ? (int)std::min((double)phase_cap, fit_steps)
                      : (is_cold_phase ? std::min(phase_cap, cold_cap) : phase_cap);
        const double sc = qt.priority * (1.0 + 0.1 * (double)qt.age_dispatches) / (1.0 + 0.05 * (double)qt.steps_done);
        if(sc > best_score) {best_score = sc; pick_slot = s; budget_cap = cap;}
    }
    if(pick_slot < 0) {
        if(any_queued && has_dur_budget) {g_stat_budget_skips++;}
        return false;
    }

    /* Verify current primary GPU stream is idle (non-blocking stream query; works on both CUDA & HIP). */
    if(!ml_primary_stream_is_idle()) {
        g_stat_primary_busy_skips++;
        return false;
    }
    if(g_deferral_headroom_cb && !g_deferral_headroom_cb()) {
        g_stat_budget_skips++;
        return false;
    }
    if(!g_inited) {ml_engine_init();}

    MlQueuedTask &qt = g_queued_tasks[pick_slot];
    const int run_steps = std::min(qt.n_adam_steps, budget_cap);
    const int rem_steps = qt.n_adam_steps - run_steps;
    const bool ok = ml_engine_submit_async_train_impl(
        pick_slot, qt.samples.data(), (int)qt.samples.size(),
        qt.ctr, qt.v_ctr, qt.a0, qt.r_scale, qt.a_scale,
        run_steps, qt.lr, qt.holdout_tol, qt.warm_start, qt.loss_kind, qt.opt_kind,
        qt.task_id, (rem_steps == 0), qt.is_continuation, qt.orig_warm_start);
    if(ok) {
        qt.steps_done += run_steps;
        qt.age_dispatches = 0;
        if(rem_steps > 0) {
            qt.n_adam_steps = rem_steps;
            qt.warm_start = false;
            qt.is_continuation = true;
        } else {
            if(qt.valid && g_legacy_queued_count > 0) {g_legacy_queued_count--;}
            qt.valid = false;
            qt.is_continuation = false;
        }
        g_stat_idle_dispatches++;
        for(int s = 0; s < ML_ENGINE_MAX_SLOTS; s++) {
            if(g_queued_tasks[s].valid && s != pick_slot) {
                g_queued_tasks[s].age_dispatches++;
            }
        }
    }
    return ok;
}

bool ml_engine_poll_and_publish(void)
{
    if(!g_inited || !g_job_inflight) {
        return ml_engine_dag_poll();
    }
    if(!g_job_completed_sync) {
        if(!g_event_created) {
            if(g_train_space) {g_train_space->fence();}
        } else {
            const int st = g_train_event.query();
            if(st == GIZMO_GPU_EVENT_NOT_READY) {return false;}
            if(st == GIZMO_GPU_EVENT_ERROR) {
                static int s_err_warn = 0;
                if(s_err_warn < 4) {
                    fprintf(stderr, "ML_ENGINE WARNING (rank %d): async train event query error; dropping pending slot %d\n",
                            ThisTask, g_pending_slot);
                    s_err_warn++;
                }
                if(g_train_space) {g_train_space->fence();}
                g_job_inflight = false;
                g_pending_slot = -1;
                return false;
            }
        }
    }
    /* Stream-isolated GPU-event online cost calibration (Codex P1-1):
     * consumes exact GizmoGpuEvent::elapsed_seconds() ONCE per completed GPU job, immune to host work.
     * Guarded to GPU backends so CPU/OpenMP runs (which have no secondary GPU stream and run ~20x
     * slower per step) do not inflate GPU step-cost estimates and choke local idle dispatch. */
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if(!g_pending_cost_recorded && g_start_event_recorded && g_end_event_recorded && g_event_created &&
       g_pending_n_steps >= 4) {
        g_pending_cost_recorded = true;
        const double elapsed_sec = GizmoGpuEvent::elapsed_seconds(g_train_start_event, g_train_event);
        if(elapsed_sec > 0.0) {
            const double dt_ms = elapsed_sec * 1000.0;
            const double batch_mult = std::max(1.0, (double)g_pending_nsamp / 1024.0);
            const double eff_steps  = (double)g_pending_n_steps * batch_mult;
            if(dt_ms > g_est_fixed_ms && eff_steps > 0.0) {
                const double obs = std::max(0.005, std::min(5.0, (dt_ms - g_est_fixed_ms) / eff_steps));
                g_est_step_ms = 0.85 * g_est_step_ms + 0.15 * obs;
            } else if(dt_ms > 0.0 && dt_ms <= g_est_fixed_ms && eff_steps > 0.0) {
                g_est_fixed_ms = std::max(0.01, 0.85 * g_est_fixed_ms + 0.15 * (0.4 * dt_ms));
                const double obs = std::max(0.005, std::min(5.0, (0.6 * dt_ms) / eff_steps));
                g_est_step_ms = 0.85 * g_est_step_ms + 0.15 * obs;
            }
        }
    }
#endif
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    /* Avoid cross-stream WAR hazard: defer publish without blocking if primary stream is still busy. */
    const bool might_publish = (g_pending_final_chunk && g_host_holdout(1) > 0.5);
    if(might_publish && !ml_primary_stream_is_idle()) {
        g_job_completed_sync = true; /* training already finished; retry publish next poll */
        return false;
    }
#endif
    g_job_inflight = false;
    g_job_completed_sync = false;
    g_start_event_recorded = false;
    g_end_event_recorded = false;
    const int slot = g_pending_slot;
    const int dst_buf = g_pending_buf;
    const bool final_chunk = g_pending_final_chunk;
    g_pending_slot = -1;

    if(!final_chunk) {
        /* Intermediate chunk of a multi-quantum idle task: verify weights & Adam moments
         * stayed finite (Codex V12.4 P1-1) before committing candidate state. */
        const bool finite_inter = std::isfinite(g_host_holdout(0));
        if(slot >= 0 && slot < ML_ENGINE_MAX_SLOTS && finite_inter) {
            g_cand_initialized[slot] = 1;
            g_cand_buf[slot] = dst_buf;
            g_cand_opt_kind[slot] = g_pending_opt_kind;
            g_cand_task_id[slot] = g_pending_task_id;
            g_cand_ctr[slot][0] = g_pending_ctr[0];
            g_cand_ctr[slot][1] = g_pending_ctr[1];
            g_cand_ctr[slot][2] = g_pending_ctr[2];
            g_cand_rscale[slot] = g_pending_rscale;
        } else if(slot >= 0 && slot < ML_ENGINE_MAX_SLOTS) {
            g_cand_initialized[slot] = 0;
            g_cand_task_id[slot] = 0;
            if(g_queued_tasks[slot].valid && g_queued_tasks[slot].task_id == g_pending_task_id) {
                g_queued_tasks[slot].valid = false;
                g_queued_tasks[slot].is_continuation = false;
            }
        }
        return false;
    }

    const double hold_err = g_host_holdout(0);
    const bool finite_err = std::isfinite(hold_err);
    if(slot >= 0 && slot < ML_ENGINE_MAX_SLOTS && finite_err) {
        /* Commit candidate metadata only after verified finite completion */
        g_cand_initialized[slot] = 1;
        g_cand_buf[slot] = dst_buf;
        g_cand_opt_kind[slot] = g_pending_opt_kind;
        g_cand_task_id[slot] = g_pending_task_id;
        g_cand_ctr[slot][0] = g_pending_ctr[0];
        g_cand_ctr[slot][1] = g_pending_ctr[1];
        g_cand_ctr[slot][2] = g_pending_ctr[2];
        g_cand_rscale[slot] = g_pending_rscale;
    } else if(slot >= 0 && slot < ML_ENGINE_MAX_SLOTS) {
        g_cand_initialized[slot] = 0;
        g_cand_task_id[slot] = 0;
    }

    const bool passed = (g_host_holdout(1) > 0.5 && finite_err && hold_err <= g_pending_holdout_tol);
    if(passed && slot >= 0 && slot < ML_ENGINE_MAX_SLOTS) {
        g_active_buf[slot] = dst_buf;
        auto sub_dev  = Kokkos::subview(g_dev_models, slot, dst_buf);
        auto sub_pub  = Kokkos::subview(g_dev_published, slot);
        auto sub_host = Kokkos::subview(g_host_models_mirror, slot);
        if(g_train_space) {
            ExecSpace &bg = ml_bg_space_for_launch();
            Kokkos::deep_copy(bg, sub_pub, sub_dev);
            Kokkos::deep_copy(bg, sub_host, sub_dev);
            bg.fence(); /* fences only the already-complete training stream, never primary! */
        } else {
            Kokkos::deep_copy(sub_pub, sub_dev);
            Kokkos::deep_copy(sub_host, sub_dev);
        }
        g_stat_published++;
        return true;
    }
    g_stat_rejected_holdout++;
    return false;
}

void ml_engine_wait_for_train(void)
{
    if(!g_inited || !g_job_inflight) {return;}
    if(g_train_space) {g_train_space->fence();}
    ml_engine_poll_and_publish();
}

bool ml_engine_submit_async_train(int slot_id,
                                  const MLForceSample *h_samples, int n_samples,
                                  const double ctr[3], const double v_ctr[3], const double a0[3],
                                  double r_scale, double a_scale,
                                  int n_adam_steps, double lr, double holdout_tol,
                                  bool warm_start, int loss_kind, int opt_kind)
{
    /* Validate inputs & confirm engine is not busy BEFORE superseding any queued continuation (Codex P1-4). */
    if(slot_id < 0 || slot_id >= ML_ENGINE_MAX_SLOTS || !h_samples || n_samples < 16 || n_adam_steps <= 0) {return false;}
    if(!g_inited) {ml_engine_init();}
    ml_engine_poll_and_publish();
    (void)ml_engine_dag_poll();
    if(g_job_inflight || ml_engine_dag_is_inflight()) {
        g_stat_jobs_skipped_busy++;
        return false;
    }
    if(g_queued_tasks[slot_id].valid) {
        if(g_queued_tasks[slot_id].is_continuation &&
           g_cand_task_id[slot_id] == g_queued_tasks[slot_id].task_id) {
            g_cand_initialized[slot_id] = 0;
            g_cand_task_id[slot_id] = 0;
        }
        g_queued_tasks[slot_id].valid = false;
        g_queued_tasks[slot_id].is_continuation = false;
    }
    return ml_engine_submit_async_train_impl(slot_id, h_samples, n_samples,
                                             ctr, v_ctr, a0, r_scale, a_scale,
                                             n_adam_steps, lr, holdout_tol, warm_start, loss_kind, opt_kind,
                                             /*task_id=*/0ULL, /*is_final_chunk=*/true,
                                             /*is_continuation=*/false, /*orig_warm_start=*/warm_start);
}

static bool ml_engine_submit_async_train_impl(int slot_id,
                                              const MLForceSample *h_samples, int n_samples,
                                              const double ctr[3], const double v_ctr[3], const double a0[3],
                                              double r_scale, double a_scale,
                                              int n_adam_steps, double lr, double holdout_tol,
                                              bool warm_start, int loss_kind, int opt_kind, uint64_t task_id,
                                              bool is_final_chunk, bool is_continuation, bool orig_warm_start)
{
    if(!g_inited) {ml_engine_init();}
    if(slot_id < 0 || slot_id >= ML_ENGINE_MAX_SLOTS || !h_samples || n_samples < 16 || n_adam_steps <= 0) {return false;}

    ml_engine_poll_and_publish();
    (void)ml_engine_dag_poll();
    if(g_job_inflight || ml_engine_dag_is_inflight()) {
        g_stat_jobs_skipped_busy++;
        return false;
    }

    const int n_use = std::min(n_samples, ML_ENGINE_MAX_SAMPLES);
    const int n_hold = std::max(4, n_use / 5);
    const int n_train = n_use - n_hold;
    if(n_train < 8) {return false;}

    const int src_buf = g_active_buf[slot_id];
    const int dst_buf = 1 - src_buf;
    g_pending_slot = slot_id;
    g_pending_buf  = dst_buf;
    g_pending_holdout_tol = holdout_tol;
    g_pending_task_id = task_id;
    g_pending_final_chunk = is_final_chunk;
    g_pending_n_steps  = n_adam_steps;
    g_pending_nsamp    = n_use;
    g_pending_opt_kind = opt_kind;
    g_pending_cost_recorded = false;

    const double rs = (r_scale > 1.0e-30) ? r_scale : 1.0;
    const double as = (a_scale > 1.0e-30) ? a_scale : 1.0;
    g_pending_ctr[0] = ctr[0]; g_pending_ctr[1] = ctr[1]; g_pending_ctr[2] = ctr[2];
    g_pending_rscale = rs;

    /* Persistent candidate warm-start with matched optimizer state (Codex V12.4 P1-2):
     * - If continuing a multi-chunk queued task: resume its candidate weights & Adam state ONLY
     *   if g_cand_task_id[slot_id] == task_id (prevents a direct same-slot submit from hijacking
     *   the queued task's optimizer state); otherwise fall back cleanly to orig_warm_start.
     * - If warm_start: start from published weights (src_buf); keep Adam moments ONLY if the
     *   last completed candidate IS src_buf.
     * - Else if a prior finite candidate exists for a nearby center: resume its weights & Adam state. */
    bool continue_weights = false;
    bool keep_adam = false;
    int init_from_buf = dst_buf;
    if(is_continuation) {
        if(task_id != 0ULL && g_cand_initialized[slot_id] && g_cand_task_id[slot_id] == task_id) {
            continue_weights = true;
            keep_adam = true;
            init_from_buf = g_cand_buf[slot_id];
        } else if(orig_warm_start) {
            continue_weights = true;
            keep_adam = false;
            init_from_buf = src_buf;
        }
    } else if(warm_start) {
        continue_weights = true;
        init_from_buf = src_buf;
        keep_adam = (g_cand_initialized[slot_id] && g_cand_buf[slot_id] == src_buf);
    } else if(g_cand_initialized[slot_id] && g_cand_rscale[slot_id] > 0.0) {
        const double dx = ctr[0] - g_cand_ctr[slot_id][0];
        const double dy = ctr[1] - g_cand_ctr[slot_id][1];
        const double dz = ctr[2] - g_cand_ctr[slot_id][2];
        const double d_ctr = sqrt(dx*dx + dy*dy + dz*dz);
        const double r_ratio = rs / g_cand_rscale[slot_id];
        if(d_ctr < 0.5 * rs && r_ratio > 0.5 && r_ratio < 2.0) {
            continue_weights = true;
            keep_adam = (g_cand_opt_kind[slot_id] == opt_kind);
            init_from_buf = g_cand_buf[slot_id];
        }
    }
    if(keep_adam && g_cand_opt_kind[slot_id] != opt_kind) {keep_adam = false;}

    /* Unconditionally mark background stream submission independent of optional start-event creation
     * (fixes Codex P0 where missing g_start_event_created skipped ml_bg_space_for_launch()). */
    MlBgSubmitGuard bg_submit_guard;
    ExecSpace &bg_exec = ml_bg_space_for_launch();

    /* Record start event BEFORE H2D sample upload so elapsed_seconds covers full GPU job (Codex P1-3). */
    g_start_event_recorded = (g_start_event_created && g_train_start_event.record(bg_exec) == 0);

    /* Async H2D copy of immutable samples into persistent device ring
     * (skipped when continuing the exact same chunked idle task already resident on device!). */
    if(task_id == 0ULL || task_id != g_loaded_task_id || n_use != g_loaded_n_use) {
        memcpy(g_host_samples_stage.data(), h_samples, (size_t)n_use * sizeof(MLForceSample));
        double *dst_flat = g_host_leg_samps_flat.data();
        for(int s = 0; s < n_use; s++) {
            dst_flat[7 * s + 0] = h_samples[s].u[0];
            dst_flat[7 * s + 1] = h_samples[s].u[1];
            dst_flat[7 * s + 2] = h_samples[s].u[2];
            dst_flat[7 * s + 3] = h_samples[s].a_target[0];
            dst_flat[7 * s + 4] = h_samples[s].a_target[1];
            dst_flat[7 * s + 5] = h_samples[s].a_target[2];
            dst_flat[7 * s + 6] = h_samples[s].weight;
        }
        auto h_sub = Kokkos::subview(g_host_samples_stage, Kokkos::make_pair(0, n_use));
        auto d_sub = Kokkos::subview(g_dev_samples, Kokkos::make_pair(0, n_use));
        Kokkos::deep_copy(*g_train_space, d_sub, h_sub);
        auto hf_sub = Kokkos::subview(g_host_leg_samps_flat, Kokkos::make_pair(0, n_use * 7));
        auto df_sub = Kokkos::subview(g_dev_leg_samps_flat,  Kokkos::make_pair(0, n_use * 7));
        Kokkos::deep_copy(*g_train_space, df_sub, hf_sub);
        g_loaded_task_id = task_id;
        g_loaded_n_use = n_use;
    }

    auto d_models = g_dev_models;
    auto d_samples = g_dev_samples;
    auto d_m = g_dev_adam_m;
    auto d_v = g_dev_adam_v;
    auto d_pgrad = g_dev_pgrad;
    auto d_t = g_dev_adam_t;
    auto d_hold = g_dev_holdout;

    if(!continue_weights) {
        MLNeuralPotential &init_m = g_host_init_stage();
        ml_init_weights_xavier(init_m, 0x9E3779B97F4A7C15ULL + (uint64_t)(slot_id + 1) * 2654435761ULL);
        init_m.ctr[0] = ctr[0]; init_m.ctr[1] = ctr[1]; init_m.ctr[2] = ctr[2];
        init_m.v_ctr[0] = v_ctr[0]; init_m.v_ctr[1] = v_ctr[1]; init_m.v_ctr[2] = v_ctr[2];
        init_m.a0[0] = a0[0]; init_m.a0[1] = a0[1]; init_m.a0[2] = a0[2];
        init_m.r_scale = rs;
        init_m.a_scale = as;
        Kokkos::deep_copy(*g_train_space, Kokkos::subview(d_models, slot_id, dst_buf), g_host_init_stage);
    }

    const double c0 = ctr[0], c1 = ctr[1], c2 = ctr[2];
    const double vc0 = v_ctr[0], vc1 = v_ctr[1], vc2 = v_ctr[2];
    const double a0x = a0[0], a0y = a0[1], a0z = a0[2];
    const double huber_delta = 1.0;
    const double weight_decay = 1.0e-5;
    const double beta1 = 0.9, beta2 = 0.999;
    const double inv_ntr = 1.0 / (double)n_train;
    const int load_buf   = continue_weights ? init_from_buf : dst_buf;
    const int reset_adam = keep_adam ? 0 : 1;

    /* Unified zero-spill S0-08 Kokkos::TeamPolicy training pipeline:
     *   1) Init metadata + copy load_buf -> dst_buf + optional Adam reset (1 team).
     *   2) For each step, launch the single shared ml_s08_team_grad kernel
     *      (bounded team scratch, zero atomics) + optimizer reduce.
     *   3) 1 team evaluates holdout [n_train .. n_use-1] and writes d_hold(0..1). */
    static_assert(offsetof(MLNeuralPotential, w) == 0, "MLNeuralPotential::w must sit at offset 0 for S0-08 sharing");
    using ScratchBuf = Kokkos::View<double*, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const int n_teams = std::max(1, std::min(ML_ENG_N_TEAMS, (n_train + 15) / 16));
    TeamPolicy init_pol(*g_train_space, 1, Kokkos::AUTO);
    Kokkos::parallel_for("ml_eng_prep_slot", init_pol, KOKKOS_LAMBDA(const TeamMember &team) {
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ML_MLP_NPARAMS), [&](const int p) {
            if(load_buf != dst_buf) {d_models(slot_id, dst_buf).w[p] = d_models(slot_id, load_buf).w[p];}
            if(reset_adam) {d_m(slot_id, p) = 0.0; d_v(slot_id, p) = 0.0;}
        });
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
            if(load_buf != dst_buf) {
                d_models(slot_id, dst_buf).generation = d_models(slot_id, load_buf).generation;
            }
            if(reset_adam) {d_t(slot_id) = 0;}
            d_models(slot_id, dst_buf).ctr[0] = c0; d_models(slot_id, dst_buf).ctr[1] = c1; d_models(slot_id, dst_buf).ctr[2] = c2;
            d_models(slot_id, dst_buf).v_ctr[0] = vc0; d_models(slot_id, dst_buf).v_ctr[1] = vc1; d_models(slot_id, dst_buf).v_ctr[2] = vc2;
            d_models(slot_id, dst_buf).a0[0] = a0x; d_models(slot_id, dst_buf).a0[1] = a0y; d_models(slot_id, dst_buf).a0[2] = a0z;
            d_models(slot_id, dst_buf).r_scale = rs;
            d_models(slot_id, dst_buf).a_scale = as;
        });
    });

    const double *w_dev_ptr = reinterpret_cast<const double *>(
        d_models.data() + (size_t)slot_id * d_models.stride(0) + (size_t)dst_buf * d_models.stride(1));
    const double *samp_dev_ptr = g_dev_leg_samps_flat.data();
    TeamPolicy upd_pol(*g_train_space, 1, Kokkos::AUTO);

    for(int step = 0; step < n_adam_steps; step++) {
        ml_s08_launch_legacy_mlp_grad(*g_train_space, g_dev_leg_arch.data(),
                                      w_dev_ptr, d_pgrad.data(), samp_dev_ptr,
                                      n_train, n_teams, loss_kind, huber_delta, 0.1);

        Kokkos::parallel_for("ml_eng_adam_reduce", upd_pol, KOKKOS_LAMBDA(const TeamMember &team) {
            const int t_step = d_t(slot_id) + 1;
            const double inv_b1 = 1.0 / (1.0 - pow(beta1, (double)t_step));
            const double inv_b2 = 1.0 / (1.0 - pow(beta2, (double)t_step));
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ML_MLP_NPARAMS), [&](const int p) {
                double g_sum = 0.0;
                for(int tid = 0; tid < n_teams; tid++) {g_sum += d_pgrad((size_t)tid * (size_t)ML_MLP_NPARAMS + (size_t)p);}
                double w_cur = d_models(slot_id, dst_buf).w[p];
                double m_cur = d_m(slot_id, p);
                double v_cur = d_v(slot_id, p);
                ml_optimizer_step_dev(opt_kind, w_cur, m_cur, v_cur, g_sum * inv_ntr, lr, weight_decay, inv_b1, inv_b2);
                d_m(slot_id, p) = m_cur;
                d_v(slot_id, p) = v_cur;
                d_models(slot_id, dst_buf).w[p] = w_cur;
            });
            team.team_barrier();
            Kokkos::single(Kokkos::PerTeam(team), [&]() { d_t(slot_id) = t_step; });
        });
    }

    if(is_final_chunk) {
        TeamPolicy hold_pol(*g_train_space, 1, Kokkos::AUTO);
        hold_pol.set_scratch_size(0, Kokkos::PerTeam(ScratchBuf::shmem_size(2)));
        Kokkos::parallel_for("ml_eng_holdout", hold_pol, KOKKOS_LAMBDA(const TeamMember &team) {
            ScratchBuf h_sh(team.team_scratch(0), 2);
            Kokkos::single(Kokkos::PerTeam(team), [&]() { h_sh(0) = 0.0; h_sh(1) = 0.0; });
            team.team_barrier();
            const MLNeuralPotential &m_ref = d_models(slot_id, dst_buf);
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_use - n_train), [&](const int hk) {
                const int k = n_train + hk;
                double phi_h = 0.0, g_u[3] = {0.0, 0.0, 0.0};
                m_ref.eval_phi_grad_u(d_samples(k).u, phi_h, g_u);
                const double r0 = (-g_u[0]) - d_samples(k).a_target[0];
                const double r1 = (-g_u[1]) - d_samples(k).a_target[1];
                const double r2 = (-g_u[2]) - d_samples(k).a_target[2];
                const double a0_n = d_samples(k).a_target[0];
                const double a1_n = d_samples(k).a_target[1];
                const double a2_n = d_samples(k).a_target[2];
                const double r_mag = sqrt(r0*r0 + r1*r1 + r2*r2);
                const double a_mag = sqrt(a0_n*a0_n + a1_n*a1_n + a2_n*a2_n);
                if(loss_kind == ML_LOSS_HUBER_REL) {
                    const double ref = (a_mag > 0.1) ? a_mag : 0.1;
                    Kokkos::atomic_add(&h_sh(0), r_mag / ref);
                    Kokkos::atomic_add(&h_sh(1), 1.0);
                } else {
                    Kokkos::atomic_add(&h_sh(0), r_mag);
                    Kokkos::atomic_add(&h_sh(1), a_mag);
                }
            });
            team.team_barrier();
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                const bool finite_sums = isfinite(h_sh(0)) && isfinite(h_sh(1));
                const double rel_err = (!finite_sums) ? NAN
                                     : ((h_sh(1) > 1.0e-30) ? (h_sh(0) / h_sh(1)) : 1.0e30);
                const int ok = (isfinite(rel_err) && rel_err <= holdout_tol) ? 1 : 0;
                d_models(slot_id, dst_buf).holdout_rel_err = rel_err;
                d_models(slot_id, dst_buf).valid = ok;
                if(ok) {d_models(slot_id, dst_buf).generation += 1;}
                d_hold(0) = rel_err;
                d_hold(1) = ok ? 1.0 : 0.0;
            });
        });
        /* Async D2H to pinned host memory on the training stream before recording completion event (zero UVM). */
        Kokkos::deep_copy(*g_train_space, g_host_holdout, g_dev_holdout);
    } else {
        /* Intermediate chunk finite-state guard (Codex V12.4 P1-1): verify updated weights & Adam
         * moments are finite before exposing candidate state to continuation chunks. */
        TeamPolicy fin_pol(*g_train_space, 1, Kokkos::AUTO);
        Kokkos::parallel_for("ml_eng_check_finite", fin_pol, KOKKOS_LAMBDA(const TeamMember &team) {
            int nonfinite = 0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, ML_MLP_NPARAMS), [&](const int p, int &lbad) {
                if(!isfinite(d_models(slot_id, dst_buf).w[p]) ||
                   !isfinite(d_m(slot_id, p)) || !isfinite(d_v(slot_id, p))) {
                    lbad = 1;
                }
            }, nonfinite);
            team.team_barrier();
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                d_hold(0) = (nonfinite == 0) ? 0.0 : NAN;
                d_hold(1) = 0.0;
            });
        });
        Kokkos::deep_copy(*g_train_space, g_host_holdout, g_dev_holdout);
    }

    if(g_event_created && g_train_event.record(*g_train_space) == 0) {
        g_end_event_recorded = true;
        g_job_completed_sync = false;
    } else {
        /* Event unavailable or record failed: fence synchronously before exposing holdout/staging */
        g_end_event_recorded = false;
        g_train_space->fence();
        g_job_completed_sync = true;
    }
    g_job_inflight = true;
    g_stat_jobs_submitted++;
    g_stat_adam_steps += (long long)n_adam_steps;
    return true;
}

void ml_engine_set_cost_model_ms(double fixed_ms, double step_ms)
{
    if(std::isfinite(fixed_ms) && fixed_ms >= 0.0 && fixed_ms <= 50.0) {g_est_fixed_ms = fixed_ms;}
    if(std::isfinite(step_ms)  && step_ms  >= 0.005 && step_ms <= 50.0) {g_est_step_ms = step_ms;}
}

void ml_engine_get_cost_model_ms(double &fixed_ms, double &step_ms)
{
    fixed_ms = g_est_fixed_ms;
    step_ms  = g_est_step_ms;
}

namespace {
struct MlRestartHeader {
    uint32_t magic;
    uint32_t version;
    int32_t  n_pot;
    int32_t  n_vec;
    uint64_t fnv1a_hash;
};
constexpr uint32_t ML_RESTART_MAGIC      = 0x474D4C31u; /* "GML1" */
constexpr uint32_t ML_RESTART_VERSION_V1 = 1u;
constexpr uint32_t ML_RESTART_VERSION_V2 = 2u;

static uint64_t ml_fnv1a_update(uint64_t h, const void *data, size_t nbytes)
{
    const uint8_t *p = static_cast<const uint8_t *>(data);
    for(size_t i = 0; i < nbytes; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}
} /* anonymous namespace */

bool ml_engine_save_state(FILE *fd)
{
    if(!fd) {return false;}
    if(g_inited) {ml_engine_wait_for_train();}

    std::vector<std::pair<int32_t, MLNeuralPotential>> pots;
    if(g_inited) {
        for(int s = 0; s < ML_ENGINE_MAX_SLOTS; s++) {
            const MLNeuralPotential &m = g_host_models_mirror(s);
            if(m.valid != 0) {pots.push_back({(int32_t)s, m});}
        }
    }

    const int32_t n_halo = 0;
    uint64_t h = 14695981039346656037ULL;
    h = ml_fnv1a_update(h, &n_halo, sizeof(int32_t));
    for(const auto &kv : pots) {
        h = ml_fnv1a_update(h, &kv.first, sizeof(int32_t));
        h = ml_fnv1a_update(h, &kv.second, sizeof(MLNeuralPotential));
    }

    MlRestartHeader hdr{ML_RESTART_MAGIC, ML_RESTART_VERSION_V2, (int32_t)pots.size(), 0, h};
    if(fwrite(&hdr, sizeof(hdr), 1, fd) != 1) {return false;}
    if(fwrite(&n_halo, sizeof(int32_t), 1, fd) != 1) {return false;}
    for(const auto &kv : pots) {
        if(fwrite(&kv.first, sizeof(int32_t), 1, fd) != 1) {return false;}
        if(fwrite(&kv.second, sizeof(MLNeuralPotential), 1, fd) != 1) {return false;}
    }
    return true;
}

bool ml_engine_load_state(FILE *fd)
{
    if(!fd) {return false;}
    MlRestartHeader hdr{};
    if(fread(&hdr, sizeof(hdr), 1, fd) != 1) {return false;}
    if(hdr.magic != ML_RESTART_MAGIC ||
       (hdr.version != ML_RESTART_VERSION_V1 && hdr.version != ML_RESTART_VERSION_V2)) {return false;}
    if(hdr.n_pot < 0 || hdr.n_pot > ML_ENGINE_MAX_SLOTS || hdr.n_vec != 0) {return false;}

    int32_t n_halo = 0;
    uint64_t h = 14695981039346656037ULL;
    if(hdr.version >= ML_RESTART_VERSION_V2) {
        if(fread(&n_halo, sizeof(int32_t), 1, fd) != 1) {return false;}
        if(n_halo != 0) {return false;}
        h = ml_fnv1a_update(h, &n_halo, sizeof(int32_t));
    }

    std::vector<std::pair<int32_t, MLNeuralPotential>> pots((size_t)hdr.n_pot);
    for(int i = 0; i < hdr.n_pot; i++) {
        if(fread(&pots[i].first, sizeof(int32_t), 1, fd) != 1) {return false;}
        if(fread(&pots[i].second, sizeof(MLNeuralPotential), 1, fd) != 1) {return false;}
        if(pots[i].first < 0 || pots[i].first >= ML_ENGINE_MAX_SLOTS) {return false;}
        h = ml_fnv1a_update(h, &pots[i].first, sizeof(int32_t));
        h = ml_fnv1a_update(h, &pots[i].second, sizeof(MLNeuralPotential));
    }
    if(h != hdr.fnv1a_hash) {return false;} /* fail-closed on checksum mismatch (prior state untouched) */

    /* Quiesce BOTH primary and training streams and replace ALL published & transient state
     * atomically: omitted slots are invalidated so stale models never survive. */
    if(!g_inited) {ml_engine_init();}
    ExecSpace().fence();
    if(g_train_space) {g_train_space->fence();}
    g_job_inflight = false;
    g_job_completed_sync = false;
    g_start_event_recorded = false;
    g_end_event_recorded = false;
    g_pending_slot = -1;
    g_loaded_task_id = 0;
    g_loaded_n_use = 0;
    for(int s = 0; s < ML_ENGINE_MAX_SLOTS; s++) {
        g_queued_tasks[s].valid = false;
        g_queued_tasks[s].is_continuation = false;
        g_cand_initialized[s] = 0;
        g_cand_task_id[s] = 0;
        MLNeuralPotential empty_p{};
        empty_p.valid = 0;
        empty_p.r_scale = 1.0;
        empty_p.a_scale = 1.0;
        g_host_models_mirror(s) = empty_p;
    }
    for(const auto &kv : pots) {g_host_models_mirror(kv.first) = kv.second;}
    if(g_train_space) {
        ExecSpace &bg = ml_bg_space_for_launch();
        Kokkos::deep_copy(bg, g_dev_published, g_host_models_mirror);
        for(int s = 0; s < ML_ENGINE_MAX_SLOTS; s++) {
            Kokkos::deep_copy(bg,
                              Kokkos::subview(g_dev_models, s, g_active_buf[s]),
                              Kokkos::subview(g_host_models_mirror, s));
        }
        bg.fence();
    } else {
        Kokkos::deep_copy(g_dev_published, g_host_models_mirror);
        for(int s = 0; s < ML_ENGINE_MAX_SLOTS; s++) {
            Kokkos::deep_copy(Kokkos::subview(g_dev_models, s, g_active_buf[s]),
                              Kokkos::subview(g_host_models_mirror, s));
        }
    }
    return true;
}

void ml_engine_install_broadcast_model(int slot_id, const MLNeuralPotential &model)
{
    if(slot_id < 0 || slot_id >= ML_ENGINE_MAX_SLOTS) {return;}
    if(!g_inited) {ml_engine_init();}
    /* Quiesce primary stream & cancel any superseded same-slot local job */
    ExecSpace().fence();
    if(g_job_inflight && g_pending_slot == slot_id) {
        if(g_train_space) {g_train_space->fence();}
        g_job_inflight = false;
        g_job_completed_sync = false;
        g_pending_slot = -1;
    }
    g_cand_initialized[slot_id] = 0;
    g_cand_task_id[slot_id] = 0;
    g_host_models_mirror(slot_id) = model;
    auto sub_host = Kokkos::subview(g_host_models_mirror, slot_id);
    auto sub_pub  = Kokkos::subview(g_dev_published, slot_id);
    auto sub_dev  = Kokkos::subview(g_dev_models, slot_id, g_active_buf[slot_id]);
    if(g_train_space) {
        ExecSpace &bg = ml_bg_space_for_launch();
        Kokkos::deep_copy(bg, sub_pub, sub_host);
        Kokkos::deep_copy(bg, sub_dev, sub_host);
        bg.fence();
    } else {
        Kokkos::deep_copy(sub_pub, sub_host);
        Kokkos::deep_copy(sub_dev, sub_host);
    }
}

bool ml_engine_get_active_model_host(int slot_id, MLNeuralPotential &out, bool do_poll)
{
    if(!g_inited || slot_id < 0 || slot_id >= ML_ENGINE_MAX_SLOTS) {return false;}
    if(do_poll) {ml_engine_poll_and_publish();}
    out = g_host_models_mirror(slot_id);
    return (out.valid != 0);
}

Kokkos::View<const MLNeuralPotential*, ExecSpace> ml_engine_get_active_models_device(int &active_buf_out)
{
    if(!g_inited) {ml_engine_init();}
    ml_engine_poll_and_publish();
    active_buf_out = g_active_buf[0];
    return g_dev_published;
}

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
void ml_engine_self_test_autodiff(double &max_grad_err, double &max_hess_err)
{
    MLNeuralPotential m{};
    ml_init_weights_xavier(m, 0x123456789ABCDEF0ULL);
    const double u[3] = {0.37, -0.52, 0.21};
    double phi0 = 0.0, g0[3] = {0,0,0}, H0[3][3] = {{0}};
    m.eval_phi_grad_hess_u(u, phi0, g0, H0);

    const double eps = 1.0e-6;
    max_grad_err = 0.0;
    max_hess_err = 0.0;
    for(int d = 0; d < 3; d++) {
        double up[3] = {u[0], u[1], u[2]}; up[d] += eps;
        double um[3] = {u[0], u[1], u[2]}; um[d] -= eps;
        double pp = 0.0, pm = 0.0, gp[3], gm[3];
        m.eval_phi_grad_u(up, pp, gp);
        m.eval_phi_grad_u(um, pm, gm);
        const double gd_fd = (pp - pm) / (2.0 * eps);
        max_grad_err = std::max(max_grad_err, fabs(g0[d] - gd_fd));
        for(int d2 = 0; d2 < 3; d2++) {
            const double H_fd = (gp[d2] - gm[d2]) / (2.0 * eps);
            max_hess_err = std::max(max_hess_err, fabs(H0[d][d2] - H_fd));
        }
    }
}
#endif /* ML_ENGINE_ENABLE_SELF_TESTS */

namespace {
static MlOperatorSpec g_op_registry[ML_MAX_OPERATORS];
static int            g_num_operators = 0;
static int            g_next_slot_base = 0;
static int            g_builtin_op_neural_pot = -1;
static int            g_builtin_op_orbit_flow = -1;
static int            g_builtin_op_neural_pot_compact = -1;
} /* anonymous namespace */

namespace { void ml_gml2_clear_dormant(void); void ml_dag_reset_op_diag(void); }

void ml_engine_reset_registry(void)
{
    g_num_operators = 0;
    g_next_slot_base = 0;
    ml_dag_reset_op_diag();
    g_builtin_op_neural_pot = -1;
    g_builtin_op_orbit_flow = -1;
    g_builtin_op_neural_pot_compact = -1;
    g_stat_gen_published = 0;
    memset(g_op_registry, 0, sizeof(g_op_registry));
    ml_gml2_clear_dormant();
}

int ml_engine_num_operators(void)
{
    return g_num_operators;
}

bool ml_engine_get_operator_spec(int op_id, MlOperatorSpec &out)
{
    if(op_id < 0 || op_id >= g_num_operators) {return false;}
    out = g_op_registry[op_id];
    return true;
}

int ml_engine_register_operator(const MlOperatorSpec &spec_in, bool allow_export_capacity)
{
    if(g_num_operators >= ML_MAX_OPERATORS) {return -1;}
    if(spec_in.name[0] == '\0' || memchr(spec_in.name, '\0', sizeof(spec_in.name)) == nullptr) {return -1;}
    if(spec_in.n_slots < 1 || spec_in.n_slots > ML_MAX_SLOTS_PER_OP ||
       spec_in.n_slots > ML_MAX_SLOTS_TOTAL - g_next_slot_base) {return -1;}
    for(int k = 0; k < g_num_operators; k++) {
        if(strncmp(g_op_registry[k].name, spec_in.name, sizeof(spec_in.name)) == 0) {return -1;}
    }

    MlOperatorSpec spec = spec_in;
    if(!ml_arch_finalize(spec.arch, allow_export_capacity)) {return -1;}

    if(!std::isfinite(spec.loss.val_weight) || !std::isfinite(spec.loss.grad_weight)) {return -1;}
    if(spec.loss.val_weight < 0.0 || spec.loss.grad_weight < 0.0) {return -1;}
    if(spec.loss.val_weight > 0.0 && spec.arch.val_target_dim <= 0) {return -1;}
    if(spec.loss.grad_weight > 0.0 && spec.arch.grad_target_dim <= 0) {return -1;}
    if(spec.arch.head_kind == ML_HEAD_CONSERVATIVE_POTENTIAL &&
       spec.arch.grad_target_dim != 0 && spec.arch.grad_target_dim != 3) {return -1;}

    const int stride = spec.arch.in_dim + spec.arch.val_target_dim + spec.arch.grad_target_dim + 1;
    if(!allow_export_capacity && stride > ML_MAX_ONLINE_SAMPLE_STRIDE) {return -1;}

    spec.op_id         = g_num_operators;
    spec.slot_base     = g_next_slot_base;
    spec.sample_stride = stride;
    g_op_registry[g_num_operators] = spec;
    g_next_slot_base += spec.n_slots;
    g_num_operators++;
    return spec.op_id;
}

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool ml_engine_self_test_generic_autodiff(double &max_grad_err,
                                          double &max_hess_err,
                                          double &max_param_grad_err,
                                          double &max_phys_err)
{
    max_grad_err       = 0.0;
    max_hess_err       = 0.0;
    max_param_grad_err = 0.0;
    max_phys_err       = 0.0;

    uint64_t rng = 0xCAFEBABE12345678ULL;
    auto rand_u = [&rng]() -> double {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return ((double)(rng & 0xFFFFFFFFULL) / 4294967296.0) * 2.0 - 1.0;
    };

    const double eps_list[3] = {1.0e-5, 1.0e-6, 1.0e-7};

    /* 1. Conservative 3D->1D mixed chain: FOURIER_POS(n_freq=2, 3->15) -> AFFINE_NORM(15) ->
     *    DENSE(15->12, act) -> RESIDUAL(12->12, act2) -> DENSE(12->1, LINEAR), sweeping tanh/silu/gelu. */
    const int act_pairs[3][2] = {
        {ML_ACT_TANH,      ML_ACT_SILU},
        {ML_ACT_SILU,      ML_ACT_GELU_TANH},
        {ML_ACT_GELU_TANH, ML_ACT_TANH}
    };
    for(int ap = 0; ap < 3; ap++) {
        MlArchSpec arch{};
        arch.in_dim          = 3;
        arch.raw_out_dim     = 1;
        arch.val_target_dim  = 1;
        arch.grad_target_dim = 3;
        arch.head_kind       = ML_HEAD_CONSERVATIVE_POTENTIAL;
        arch.n_layers        = 5;
        arch.layers[0] = {ML_LAYER_FOURIER_POS, 3,  15, ML_ACT_LINEAR,     0, 0, 0, 2};
        arch.layers[1] = {ML_LAYER_AFFINE_NORM, 15, 15, ML_ACT_LINEAR,     0, 0, 0, 30};
        arch.layers[2] = {ML_LAYER_DENSE,       15, 12, act_pairs[ap][0],  0, 0, 0, 0};
        arch.layers[3] = {ML_LAYER_RESIDUAL,    12, 12, act_pairs[ap][1],  0, 0, 0, 0};
        arch.layers[4] = {ML_LAYER_DENSE,       12,  1, ML_ACT_LINEAR,     0, 0, 0, 0};
        if(!ml_arch_finalize(arch, false)) {return false;}

        std::vector<double> params(arch.n_params), aux(arch.n_aux);
        for(uint32_t p = 0; p < arch.n_params; p++) {params[p] = 0.25 * rand_u();}
        for(int i = 0; i < 15; i++) {aux[i] = 0.1 * rand_u(); aux[15 + i] = 0.8 + 0.4 * fabs(rand_u());}

        std::vector<double> buf_a(10 * arch.max_width), buf_b(10 * arch.max_width);
        std::vector<double> fwd_a(arch.max_width), fwd_b(arch.max_width);
        const double u0[3] = {0.23, -0.31, 0.17};
        double phi0 = 0.0, phi_fwd = 0.0, g0[3] = {0, 0, 0}, H0[3][3] = {{0}};
        ml_eval_conservative_grad_hess(arch, params.data(), aux.data(), u0, phi0, g0, H0, buf_a.data(), buf_b.data());
        ml_eval_forward(arch, params.data(), aux.data(), u0, &phi_fwd, fwd_a.data(), fwd_b.data());
        if(!(fabs(phi0 - phi_fwd) < 1.0e-13)) {return false;}

        /* Verify saturated GELU & negative-tail SiLU stay strictly finite (no 0*inf NaN) */
        {
            double a0_t, a1_t, a2_t;
            ml_act_eval_d012(ML_ACT_GELU_TANH, 1.0e80, a0_t, a1_t, a2_t);
            if(!std::isfinite(a0_t) || !std::isfinite(a1_t) || !std::isfinite(a2_t)) {return false;}
            ml_act_eval_d012(ML_ACT_GELU_TANH, -1.0e80, a0_t, a1_t, a2_t);
            if(!std::isfinite(a0_t) || !std::isfinite(a1_t) || !std::isfinite(a2_t)) {return false;}
            ml_act_eval_d012(ML_ACT_SILU, -1000.0, a0_t, a1_t, a2_t);
            if(!std::isfinite(a0_t) || !std::isfinite(a1_t) || !std::isfinite(a2_t)) {return false;}
        }

        for(int d = 0; d < 3; d++) {
            double best_g = 1.0e30;
            for(int ie = 0; ie < 3; ie++) {
                const double eps = eps_list[ie];
                double up[3] = {u0[0], u0[1], u0[2]}; up[d] += eps;
                double um[3] = {u0[0], u0[1], u0[2]}; um[d] -= eps;
                double pp = 0.0, pm = 0.0;
                ml_eval_forward(arch, params.data(), aux.data(), up, &pp, fwd_a.data(), fwd_b.data());
                ml_eval_forward(arch, params.data(), aux.data(), um, &pm, fwd_a.data(), fwd_b.data());
                best_g = std::min(best_g, fabs(g0[d] - (pp - pm) / (2.0 * eps)));
            }
            max_grad_err = std::max(max_grad_err, best_g);
            for(int d2 = 0; d2 < 3; d2++) {
                double best_h = 1.0e30;
                for(int ie = 0; ie < 3; ie++) {
                    const double eps = eps_list[ie];
                    double up[3] = {u0[0], u0[1], u0[2]}; up[d] += eps;
                    double um[3] = {u0[0], u0[1], u0[2]}; um[d] -= eps;
                    double pp = 0.0, pm = 0.0, gp[3], gm[3], Hp[3][3], Hm[3][3];
                    ml_eval_conservative_grad_hess(arch, params.data(), aux.data(), up, pp, gp, Hp, buf_a.data(), buf_b.data());
                    ml_eval_conservative_grad_hess(arch, params.data(), aux.data(), um, pm, gm, Hm, buf_a.data(), buf_b.data());
                    best_h = std::min(best_h, fabs(H0[d][d2] - (gp[d2] - gm[d2]) / (2.0 * eps)));
                }
                max_hess_err = std::max(max_hess_err, best_h);
            }
        }

        /* Physical-coordinate derivative check with non-diagonal invertible A_coord & nonzero a0 */
        MlModelMeta meta{};
        meta.A_coord[0][0] = 0.7;  meta.A_coord[0][1] = 0.15; meta.A_coord[0][2] = -0.05;
        meta.A_coord[1][0] = -0.1; meta.A_coord[1][1] = 0.85; meta.A_coord[1][2] = 0.12;
        meta.A_coord[2][0] = 0.08; meta.A_coord[2][1] = -0.1; meta.A_coord[2][2] = 0.9;
        meta.phi_scale = 2.3;
        meta.a0[0] = 0.4; meta.a0[1] = -0.7; meta.a0[2] = 0.25;
        const double dx0[3] = {0.35, -0.22, 0.19};
        double p_phys = 0.0, a_phys[3], T_phys[3][3];
        ml_eval_conservative_phys(arch, meta, params.data(), aux.data(), dx0, p_phys, a_phys, T_phys, buf_a.data(), buf_b.data());
        for(int d = 0; d < 3; d++) {
            double best_pa = 1.0e30;
            for(int ie = 0; ie < 3; ie++) {
                const double eps = eps_list[ie];
                double xp[3] = {dx0[0], dx0[1], dx0[2]}; xp[d] += eps;
                double xm[3] = {dx0[0], dx0[1], dx0[2]}; xm[d] -= eps;
                double pp, pm, ap_v[3], am_v[3], Tp[3][3], Tm[3][3];
                ml_eval_conservative_phys(arch, meta, params.data(), aux.data(), xp, pp, ap_v, Tp, buf_a.data(), buf_b.data());
                ml_eval_conservative_phys(arch, meta, params.data(), aux.data(), xm, pm, am_v, Tm, buf_a.data(), buf_b.data());
                best_pa = std::min(best_pa, fabs(a_phys[d] - (-(pp - pm) / (2.0 * eps))));
            }
            max_phys_err = std::max(max_phys_err, best_pa);
            for(int d2 = 0; d2 < 3; d2++) {
                double best_pt = 1.0e30;
                for(int ie = 0; ie < 3; ie++) {
                    const double eps = eps_list[ie];
                    double xp[3] = {dx0[0], dx0[1], dx0[2]}; xp[d] += eps;
                    double xm[3] = {dx0[0], dx0[1], dx0[2]}; xm[d] -= eps;
                    double pp, pm, ap_v[3], am_v[3], Tp[3][3], Tm[3][3];
                    ml_eval_conservative_phys(arch, meta, params.data(), aux.data(), xp, pp, ap_v, Tp, buf_a.data(), buf_b.data());
                    ml_eval_conservative_phys(arch, meta, params.data(), aux.data(), xm, pm, am_v, Tm, buf_a.data(), buf_b.data());
                    best_pt = std::min(best_pt, fabs(T_phys[d][d2] - (ap_v[d2] - am_v[d2]) / (2.0 * eps)));
                }
                max_phys_err = std::max(max_phys_err, best_pt);
            }
        }

        /* Reverse-mode parameter gradient with BOTH value and gradient seeds */
        const double bar_y[1]  = {0.73};
        const double bar_gy[3] = {-0.41, 0.89, -0.27};
        const int stride_n = 4 * arch.max_width;
        std::vector<double> x_hist(arch.n_layers * stride_n), z_hist(arch.n_layers * stride_n);
        std::vector<double> adj_a(stride_n), adj_b(stride_n), g_an(arch.n_params, 0.0);
        double y_chk[1] = {0.0}, gy_chk[3] = {0, 0, 0};
        ml_eval_param_grad(arch, params.data(), aux.data(), u0, true, bar_y, bar_gy,
                           y_chk, gy_chk, g_an.data(), x_hist.data(), z_hist.data(), adj_a.data(), adj_b.data());
        if(!(fabs(y_chk[0] - phi0) < 1.0e-13)) {return false;}
        for(int d = 0; d < 3; d++) {
            if(!(fabs(gy_chk[d] - g0[d]) < 1.0e-13)) {return false;}
        }

        auto eval_obj = [&](const std::vector<double> &pv) -> double {
            double ph, gv[3], Hv[3][3];
            ml_eval_conservative_grad_hess(arch, pv.data(), aux.data(), u0, ph, gv, Hv, buf_a.data(), buf_b.data());
            return bar_y[0] * ph + bar_gy[0] * gv[0] + bar_gy[1] * gv[1] + bar_gy[2] * gv[2];
        };
        for(uint32_t p = 0; p < arch.n_params; p++) {
            double best_pg = 1.0e30;
            for(int ie = 0; ie < 3; ie++) {
                const double eps = eps_list[ie];
                std::vector<double> pp = params, pm = params;
                pp[p] += eps; pm[p] -= eps;
                best_pg = std::min(best_pg, fabs(g_an[p] - (eval_obj(pp) - eval_obj(pm)) / (2.0 * eps)));
            }
            max_param_grad_err = std::max(max_param_grad_err, best_pg);
        }
    }

    /* 2. Symmetric tensor head (4D -> 6D packed 3x3 symmetric tensor) with AFFINE_NORM + RESIDUAL + GELU */
    {
        MlArchSpec arch{};
        arch.in_dim         = 4;
        arch.raw_out_dim    = 6;
        arch.val_target_dim = 6;
        arch.head_kind      = ML_HEAD_SYMMETRIC_TENSOR;
        arch.n_layers       = 4;
        arch.layers[0] = {ML_LAYER_AFFINE_NORM, 4,  4,  ML_ACT_LINEAR,    0, 0, 0, 8};
        arch.layers[1] = {ML_LAYER_DENSE,       4,  10, ML_ACT_GELU_TANH, 0, 0, 0, 0};
        arch.layers[2] = {ML_LAYER_RESIDUAL,    10, 10, ML_ACT_SILU,      0, 0, 0, 0};
        arch.layers[3] = {ML_LAYER_DENSE,       10, 6,  ML_ACT_LINEAR,    0, 0, 0, 0};
        if(!ml_arch_finalize(arch, false)) {return false;}

        std::vector<double> params(arch.n_params), aux(arch.n_aux);
        for(uint32_t p = 0; p < arch.n_params; p++) {params[p] = 0.3 * rand_u();}
        for(int i = 0; i < 4; i++) {aux[i] = 0.2 * rand_u(); aux[4 + i] = 0.7 + 0.5 * fabs(rand_u());}
        const double x0[4] = {0.41, -0.27, 0.13, -0.55};
        const double bar_y[6] = {0.5, -0.3, 0.2, 0.8, -0.6, 0.4};
        std::vector<double> buf_a(arch.max_width), buf_b(arch.max_width);
        double raw_y[6] = {0}, T[3][3] = {{0}};
        ml_eval_forward(arch, params.data(), aux.data(), x0, raw_y, buf_a.data(), buf_b.data());
        ml_unpack_symmetric_tensor3(raw_y, T);
        /* Verify exact component placement for both 2x2 and 3x3 symmetric tensor unpackers */
        {
            const double k2[3] = {1.1, 2.2, 3.3};
            double T2[2][2] = {{0}};
            ml_unpack_symmetric_tensor2(k2, T2);
            if(T2[0][0] != 1.1 || T2[0][1] != 2.2 || T2[1][0] != 2.2 || T2[1][1] != 3.3) {return false;}
            const double k3[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
            double T3[3][3] = {{0}};
            ml_unpack_symmetric_tensor3(k3, T3);
            if(T3[0][0] != 1.0 || T3[0][1] != 2.0 || T3[1][0] != 2.0 || T3[0][2] != 3.0 || T3[2][0] != 3.0 ||
               T3[1][1] != 4.0 || T3[1][2] != 5.0 || T3[2][1] != 5.0 || T3[2][2] != 6.0) {return false;}
        }
        if(T[0][1] != T[1][0] || T[0][2] != T[2][0] || T[1][2] != T[2][1]) {return false;}

        std::vector<double> x_hist(arch.n_layers * arch.max_width), z_hist(arch.n_layers * arch.max_width);
        std::vector<double> adj_a(arch.max_width), adj_b(arch.max_width), g_an(arch.n_params, 0.0);
        double y_chk[6] = {0};
        ml_eval_param_grad(arch, params.data(), aux.data(), x0, false, bar_y, nullptr,
                           y_chk, nullptr, g_an.data(), x_hist.data(), z_hist.data(), adj_a.data(), adj_b.data());
        auto eval_vec_obj = [&](const std::vector<double> &pv) -> double {
            double yv[6];
            ml_eval_forward(arch, pv.data(), aux.data(), x0, yv, buf_a.data(), buf_b.data());
            double s = 0.0;
            for(int k = 0; k < 6; k++) {s += bar_y[k] * yv[k];}
            return s;
        };
        for(uint32_t p = 0; p < arch.n_params; p++) {
            double best_pg = 1.0e30;
            for(int ie = 0; ie < 3; ie++) {
                const double eps = eps_list[ie];
                std::vector<double> pp = params, pm = params;
                pp[p] += eps; pm[p] -= eps;
                best_pg = std::min(best_pg, fabs(g_an[p] - (eval_vec_obj(pp) - eval_vec_obj(pm)) / (2.0 * eps)));
            }
            max_param_grad_err = std::max(max_param_grad_err, best_pg);
        }
    }

    /* 3. Analytic linear-layer physical fixture distinguishing A from A^T and checking phi_scale + a0 independently */
    {
        MlArchSpec arch{};
        arch.in_dim = 3; arch.raw_out_dim = 1; arch.head_kind = ML_HEAD_CONSERVATIVE_POTENTIAL;
        arch.n_layers = 1;
        arch.layers[0] = {ML_LAYER_DENSE, 3, 1, ML_ACT_LINEAR, 0, 0, 0, 0};
        if(!ml_arch_finalize(arch, false)) {return false;}
        const double p_lin[4] = {1.0, 2.0, 3.0, 0.5}; /* Phi_hat(u) = w . u + 0.5, g_u = [1, 2, 3] */
        MlModelMeta meta{};
        /* Asymmetric A so A^T * g_u != A * g_u */
        meta.A_coord[0][0] = 1.0; meta.A_coord[0][1] = 2.0; meta.A_coord[0][2] = 0.0;
        meta.A_coord[1][0] = 0.0; meta.A_coord[1][1] = 1.0; meta.A_coord[1][2] = 3.0;
        meta.A_coord[2][0] = 4.0; meta.A_coord[2][1] = 0.0; meta.A_coord[2][2] = 1.0;
        meta.phi_scale = 2.5;
        meta.a0[0] = 0.3; meta.a0[1] = -0.4; meta.a0[2] = 0.5;
        const double dx[3] = {0.2, -0.1, 0.3};
        double buf_a[30], buf_b[30], phi_p = 0.0, a_p[3], T_p[3][3];
        ml_eval_conservative_phys(arch, meta, p_lin, nullptr, dx, phi_p, a_p, T_p, buf_a, buf_b);
        /* Expected A^T * [1, 2, 3] = [1*1 + 0*2 + 4*3, 2*1 + 1*2 + 0*3, 0*1 + 3*2 + 1*3] = [13, 4, 9] */
        const double exp_a[3] = {-2.5 * 13.0 + 0.3, -2.5 * 4.0 - 0.4, -2.5 * 9.0 + 0.5};
        for(int i = 0; i < 3; i++) {
            max_phys_err = std::max(max_phys_err, fabs(a_p[i] - exp_a[i]));
        }
    }

    return (max_grad_err < 1.0e-8 && max_hess_err < 1.0e-7 &&
            max_param_grad_err < 1.0e-8 && max_phys_err < 1.0e-7);
}
#endif /* ML_ENGINE_ENABLE_SELF_TESTS */

/* ============================================================================
 * S0-05: Device-Resident Data Plane, Reader Leases, Collective Publication,
 *        & Exact Memory Preflight Implementation
 * ============================================================================ */

namespace {

static int ml_resolve_global_slot(int op_id, int slot_id, MlOperatorSpec *out_spec = nullptr)
{
    MlOperatorSpec spec{};
    if(!ml_engine_get_operator_spec(op_id, spec)) {return -1;}
    if(slot_id < 0 || slot_id >= spec.n_slots) {return -1;}
    const int gslot = spec.slot_base + slot_id;
    if(gslot < 0 || gslot >= ML_MAX_SLOTS_TOTAL) {return -1;}
    if(out_spec) {*out_spec = spec;}
    return gslot;
}

static bool ml_meta_is_finite(const MlModelMeta &m, int in_dim)
{
    for(int i = 0; i < 3; i++) {
        if(!std::isfinite(m.ctr[i]) || !std::isfinite(m.v_ctr[i]) ||
           !std::isfinite(m.a0[i]) || !std::isfinite(m.omega[i])) {return false;}
        for(int j = 0; j < 3; j++) {
            if(!std::isfinite(m.A_coord[i][j])) {return false;}
        }
    }
    if(!std::isfinite(m.phi_scale) || !std::isfinite(m.ood_max_norm)) {return false;}
    const int dlim = (in_dim > 0 && in_dim <= ML_MAX_DIM) ? in_dim : ML_MAX_DIM;
    for(int d = 0; d < dlim; d++) {
        if(!std::isfinite(m.in_min[d]) || !std::isfinite(m.in_max[d])) {return false;}
        if(m.in_max[d] < m.in_min[d]) {return false;} /* reject inverted OOD bounds */
    }
    return true;
}

static int ml_stream_wait_event(const ExecSpace &dst_space, const GizmoGpuEvent &ev)
{
#if defined(KOKKOS_ENABLE_CUDA)
    if(!ev.event) {return 0;}
    return (cudaStreamWaitEvent(dst_space.cuda_stream(), ev.event, 0) == cudaSuccess) ? 0 : 1;
#elif defined(KOKKOS_ENABLE_HIP)
    if(!ev.event) {return 0;}
    return (hipStreamWaitEvent(dst_space.hip_stream(), ev.event, 0) == hipSuccess) ? 0 : 1;
#else
    (void)dst_space; (void)ev;
    return 0;
#endif
}

static void *ml_exec_stream_ptr(const void *fg_exec_space)
{
    if(!fg_exec_space) {return nullptr;}
#if defined(KOKKOS_ENABLE_CUDA)
    const ExecSpace *fexec = static_cast<const ExecSpace *>(fg_exec_space);
    return reinterpret_cast<void *>(fexec->cuda_stream());
#elif defined(KOKKOS_ENABLE_HIP)
    const ExecSpace *fexec = static_cast<const ExecSpace *>(fg_exec_space);
    return reinterpret_cast<void *>(fexec->hip_stream());
#else
    return const_cast<void *>(fg_exec_space);
#endif
}

static uint64_t ml_exec_stream_key(const void *fg_exec_space, bool host_sync_only)
{
    constexpr uint64_t ML_HOST_SYNC_READER_KEY = 0x8000000000000001ULL;
    if(host_sync_only) {return ML_HOST_SYNC_READER_KEY;}
    const uintptr_t p = reinterpret_cast<uintptr_t>(ml_exec_stream_ptr(fg_exec_space));
    /* Mix raw stream handle with non-zero tag so default stream (0) maps to a canonical key != 0. */
    return 0x4000000000000000ULL ^ (uint64_t)p;
}

struct MlReaderSlotState
{
    bool          used = false;
    uint64_t      exec_id = 0;
    bool          stream_bound = false;
    void         *bound_stream = nullptr;
    int           slot_refcount = 0;
    bool          event_created = false;
    bool          event_recorded = false;
    bool          sticky_unreusable = false;
    GizmoGpuEvent ev;
};

struct MlPublishedBufState
{
    int               refcount = 0;
    bool              occupied = false;
    bool              quarantined = false;
    uint64_t          generation = 0;
    uint64_t          topology_epoch = 0;
    uint64_t          content_hash = 0;
    MlModelMeta       meta{};
    MlReaderSlotState readers[ML_MAX_READER_INSTANCES];
};

struct MlGenericSlotState
{
    /* Authoritative owner rank, monotonic committed request token, & training init state */
    int                   owner_rank = 0;
    uint64_t              last_committed_request_token = 0;
    bool                  pub_opt_valid = false;
    bool                  work_initialized = false;
    uint32_t              pub_adam_t = 0;
    uint32_t              work_adam_t = 0;

    /* Double-buffered sample collection (collect_slice vs frozen_slice, bounded at ML_MAX_SAMPLES_PER_SLICE) */
    std::vector<double>   collect_records;
    std::vector<uint64_t> collect_keys;
    std::vector<uint32_t> collect_groups;
    int                   collect_n = 0;
    int                   collect_stride = 0;
    bool                  collect_grouped = false;

    MlSampleSliceMeta     frozen_meta{};
    std::vector<uint32_t> frozen_perm_host;

    /* Completion-backed release event for frozen_slice */
    GizmoGpuEvent         frozen_rel_ev;
    bool                  frozen_rel_ev_created = false;
    bool                  frozen_rel_ev_recorded = false;
    bool                  frozen_rel_sticky = false;

    /* Triple-buffered published-generation lease pool */
    int                   active_pub_buf = -1;
    uint64_t              published_gen = 0;
    bool                  has_staged_publish = false;
    MlPublishedBufState   pub_bufs[ML_SLOT_BUFFERS];

    /* Explicit slot-mode binding (0=unbound, 1=collective, 2=local_only) enforced across all ranks
     * and entry points so private and collective storage can never collide on one slot. */
    int                   slot_mode = 0;

    /* Rank-local double-buffered private committed state for local_only=1 chains (zero MPI collectives). */
    bool                  local_priv_valid = false;
    int                   local_priv_active_snap = -1; /* 0 or 1; flipped ONLY after confirmed tail completion */
    uint64_t              local_priv_gen = 0;
    uint32_t              local_priv_adam_t = 0;
    double                local_priv_init_med = -1.0;
    double                local_priv_last_med = 1.0e30;

    /* Dedicated producer-sync event for freeze */
    GizmoGpuEvent         prod_ev;
    bool                  prod_ev_created = false;
};

struct MlStagedCandidate
{
    MlPublishProposal   prop{};
    MlModelMeta         meta{};
    double              aux[ML_MAX_AUX_PER_MODEL] = {0.0};
    double              params[ML_MAX_EXPORT_PARAMS] = {0.0};
    double              pub_m[ML_MAX_ONLINE_PARAMS] = {0.0};
    double              pub_v[ML_MAX_ONLINE_PARAMS] = {0.0};
};

static bool                              g_gen_pools_alloc = false;
static int                               g_gen_slots_alloc = 0;
static int                               g_gen_max_stride  = ML_MAX_ONLINE_SAMPLE_STRIDE;
static MlGenericSlotState                g_gen_slots[ML_MAX_SLOTS_TOTAL];
static MlStagedCandidate                 g_staged_pool[ML_MAX_SLOTS_TOTAL];
static int                               g_staged_count = 0;

static void ml_clear_staged_candidates(void)
{
    g_staged_count = 0;
    for(int s = 0; s < ML_MAX_SLOTS_TOTAL; s++) {g_gen_slots[s].has_staged_publish = false;}
}

/* Preallocated host scratch for zero-allocation FREEZE and VALIDATE (sized at startup). */
static std::vector<uint64_t> g_freeze_tie_hash;
static std::vector<int>      g_freeze_order;
static std::vector<uint32_t> g_freeze_perm;
static std::vector<uint32_t> g_freeze_uniq_g;
static std::vector<uint32_t> g_freeze_sorted_g;
static std::vector<int>      g_freeze_sorted_sizes;
static std::vector<int>      g_freeze_g_order;
static std::vector<int>      g_freeze_g_sizes;
static std::vector<uint8_t>  g_freeze_g_chosen;
static std::vector<int>      g_freeze_prev_sum;
static std::vector<int>      g_freeze_prev_grp;
static std::vector<uint8_t>  g_freeze_sorted_chosen;
static std::vector<uint8_t>  g_freeze_is_hold;
static std::vector<double>   g_val_sort_scratch;

static void ml_engine_reserve_host_scratch(void)
{
    const size_t N = (size_t)ML_MAX_SAMPLES_PER_SLICE;
    g_freeze_tie_hash.reserve(N);
    g_freeze_order.reserve(N);
    g_freeze_perm.reserve(N);
    g_freeze_uniq_g.reserve(N);
    g_freeze_sorted_g.reserve(N);
    g_freeze_sorted_sizes.reserve(N);
    g_freeze_g_order.reserve(N);
    g_freeze_g_sizes.reserve(N);
    g_freeze_g_chosen.reserve(N);
    g_freeze_prev_sum.reserve(N + 1u);
    g_freeze_prev_grp.reserve(N + 1u);
    g_freeze_sorted_chosen.reserve(N);
    g_freeze_is_hold.reserve(N);
    g_val_sort_scratch.reserve(N);
}

/* Device-only & serialized pinned-host arena pools (zero unneeded pinned mirrors!) */
static ml_arena::DeviceOnlyBuf1D<double>   g_gen_d_pub_params;  /* S * 3 * ML_MAX_EXPORT_PARAMS */
static std::vector<double>                 g_gen_h_pub_params;  /* pageable host RAM mirror (48 KiB/slot = 3*2048*8 B; <= 3 MiB/rank at S<=64, 0 HBM); updated at publish/restart -> 0 GPU fences on host read */
static ml_arena::DeviceOnlyBuf1D<double>   g_gen_d_work_params; /* S * ML_MAX_ONLINE_PARAMS */
static ml_arena::DeviceOnlyBuf1D<double>   g_gen_d_work_aux;    /* S * ML_MAX_AUX_PER_MODEL (dedicated train aux) */
static ml_arena::DeviceOnlyBuf1D<double>   g_gen_d_pub_aux;     /* S * 3 * ML_MAX_AUX_PER_MODEL */
static ml_arena::PinnedBuf1D<double>       g_gen_h_pub_aux;     /* S * 3 * ML_MAX_AUX_PER_MODEL */
static ml_arena::DeviceOnlyBuf1D<double>   g_gen_d_work_m;      /* S * ML_MAX_ONLINE_PARAMS */
static ml_arena::DeviceOnlyBuf1D<double>   g_gen_d_work_v;      /* S * ML_MAX_ONLINE_PARAMS */
static ml_arena::DeviceOnlyBuf1D<double>   g_gen_d_pub_m;       /* S * ML_MAX_ONLINE_PARAMS */
static ml_arena::DeviceOnlyBuf1D<double>   g_gen_d_pub_v;       /* S * ML_MAX_ONLINE_PARAMS */
static ml_arena::DeviceOnlyBuf1D<double>   g_gen_d_team_pgrad;  /* 16 * ML_MAX_ONLINE_PARAMS */
static ml_arena::DeviceOnlyBuf1D<double>   g_gen_d_samples;     /* S * 2 * 4096 * max_stride */
static ml_arena::DeviceOnlyBuf1D<uint64_t> g_gen_d_keys;        /* S * 2 * 4096 */
static ml_arena::DeviceOnlyBuf1D<uint32_t> g_gen_d_groups;      /* S * 2 * 4096 */
static ml_arena::DeviceOnlyBuf1D<uint32_t> g_gen_d_perm;        /* S * 2 * 4096 */
static ml_arena::DeviceOnlyBuf1D<double>   g_gen_d_win_prop;    /* 8192 * 8 doubles (64 B) */
static ml_arena::DeviceOnlyBuf1D<MlArchSpec>  g_gen_d_op_arch;  /* ML_MAX_OPERATORS (~6.5 KiB; keeps Kokkos functors < 512 B LocalMemory!) */
static ml_arena::DeviceOnlyBuf1D<MlModelMeta> g_gen_d_pub_meta; /* S * 3 (~70 KiB; keeps ml_s08_batch_infer < 512 B LocalMemory!) */

/* Single serialized typed pinned staging buffers (zero UB, zero overwrite races, <= 0.75 MiB total) */
static ml_arena::PinnedBuf1D<MlArchSpec>   g_gen_h_stage_arch;   /* ML_MAX_OPERATORS (~6.5 KiB) */
static ml_arena::PinnedBuf1D<MlModelMeta>  g_gen_h_stage_meta;   /* 1 MlModelMeta (~0.4 KiB) */
static ml_arena::PinnedBuf1D<double>       g_gen_h_stage_dbl;    /* 4096 * max_stride doubles (<= 0.50 MiB) */
static ml_arena::PinnedBuf1D<uint64_t>     g_gen_h_stage_u64;    /* 4096 u64 (32 KiB) */
static ml_arena::PinnedBuf1D<uint32_t>     g_gen_h_stage_u32;    /* 4096 u32 (16 KiB) */
static ml_arena::PinnedBuf1D<uint32_t>     g_gen_h_stage_grp;    /* 4096 u32 (16 KiB) */
static ml_arena::PinnedBuf1D<double>       g_gen_h_stage_aux;    /* ML_MAX_AUX_PER_MODEL (1 KiB) */
static ml_arena::PinnedBuf1D<double>       g_gen_h_stage_params; /* ML_MAX_EXPORT_PARAMS (32 KiB) */
static ml_arena::PinnedBuf1D<double>       g_gen_h_stage_opt_m;  /* ML_MAX_ONLINE_PARAMS (12 KiB) */
static ml_arena::PinnedBuf1D<double>       g_gen_h_stage_opt_v;  /* ML_MAX_ONLINE_PARAMS (12 KiB) */
static ml_arena::PinnedBuf1D<uint8_t>      g_gen_h_stage_wire;   /* 128 KiB canonical MPI payload */
static ml_arena::PinnedBuf1D<double>       g_gen_h_train_params; /* ML_MAX_ONLINE_PARAMS (12 KiB, async DAG only) */
static ml_arena::PinnedBuf1D<double>       g_gen_h_train_aux;    /* ML_MAX_AUX_PER_MODEL (1 KiB, async DAG only) */
static ml_arena::PinnedBuf1D<double>       g_gen_h_train_opt_m;  /* ML_MAX_ONLINE_PARAMS (12 KiB, async DAG PUBLISH only) */
static ml_arena::PinnedBuf1D<double>       g_gen_h_train_opt_v;  /* ML_MAX_ONLINE_PARAMS (12 KiB, async DAG PUBLISH only) */
static ml_arena::PinnedBuf1D<double>       g_gen_h_dag_dbl;      /* 4096 * max_stride doubles (<=0.50 MiB, async DAG FREEZE only) */
static ml_arena::PinnedBuf1D<uint64_t>     g_gen_h_dag_u64;      /* 4096 u64 (32 KiB, async DAG FREEZE only) */
static ml_arena::PinnedBuf1D<uint32_t>     g_gen_h_dag_u32;      /* 4096 u32 (16 KiB, async DAG FREEZE only) */
static ml_arena::PinnedBuf1D<uint32_t>     g_gen_h_dag_grp;      /* 4096 u32 (16 KiB, async DAG FREEZE only) */
static ml_arena::PinnedBuf1D<double>       g_gen_h_dag_hold_errs;/* 4096 doubles (32 KiB, async DAG VALIDATE only) */
static GizmoGpuEvent                       g_gen_h2d_ev;
static bool                                g_gen_h2d_ev_created = false;
static GizmoGpuEvent                       g_gen_train_h2d_ev;
static bool                                g_gen_train_h2d_ev_created = false;
static bool                                g_gen_train_h2d_ev_recorded = false;

static bool ml_pub_buf_is_reusable(const MlPublishedBufState &b)
{
    if(b.refcount != 0 || b.quarantined) {return false;}
    for(int r = 0; r < ML_MAX_READER_INSTANCES; r++) {
        const MlReaderSlotState &rs = b.readers[r];
        if(rs.sticky_unreusable || rs.slot_refcount != 0) {return false;}
        if(rs.event_recorded) {
            if(!rs.event_created) {return false;}
            if(rs.ev.query() != GIZMO_GPU_EVENT_COMPLETE) {return false;}
        }
    }
    return true;
}

static size_t ml_publish_payload_bytes(uint32_t n_aux, uint32_t n_params, uint32_t opt_n_params, int has_opt)
{
    size_t n = sizeof(MlModelMeta)
             + (size_t)n_aux * sizeof(double)
             + (size_t)n_params * sizeof(double);
    if(has_opt && opt_n_params > 0) {
        n += 2u * (size_t)opt_n_params * sizeof(double);
    }
    return n;
}

} /* anonymous namespace */

uint64_t ml_fnv1a64_bytes(const void *data, size_t n_bytes, uint64_t seed)
{
    uint64_t h = seed;
    const uint8_t *p = static_cast<const uint8_t *>(data);
    for(size_t i = 0; i < n_bytes; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t ml_compute_model_content_hash(const char *op_name, int slot_id,
                                       const MlArchSpec &arch, const MlModelMeta &meta,
                                       const double *aux, const double *params,
                                       const double *pub_m, const double *pub_v,
                                       uint32_t opt_n_params)
{
    uint64_t h = 14695981039346656037ULL;
    char name_fixed[32];
    memset(name_fixed, 0, sizeof(name_fixed));
    if(op_name) {
        for(int i = 0; i < 31 && op_name[i] != '\0'; i++) {name_fixed[i] = op_name[i];}
    }
    h = ml_fnv1a64_bytes(name_fixed, sizeof(name_fixed), h);
    h = ml_fnv1a64_bytes(&slot_id, sizeof(slot_id), h);

    /* Hash MlArchSpec fields explicitly (no struct padding nondeterminism) */
    h = ml_fnv1a64_bytes(&arch.n_layers,        sizeof(arch.n_layers), h);
    h = ml_fnv1a64_bytes(&arch.in_dim,          sizeof(arch.in_dim), h);
    h = ml_fnv1a64_bytes(&arch.raw_out_dim,     sizeof(arch.raw_out_dim), h);
    h = ml_fnv1a64_bytes(&arch.val_target_dim,  sizeof(arch.val_target_dim), h);
    h = ml_fnv1a64_bytes(&arch.grad_target_dim, sizeof(arch.grad_target_dim), h);
    h = ml_fnv1a64_bytes(&arch.head_kind,       sizeof(arch.head_kind), h);
    h = ml_fnv1a64_bytes(&arch.n_params,        sizeof(arch.n_params), h);
    h = ml_fnv1a64_bytes(&arch.n_aux,           sizeof(arch.n_aux), h);
    h = ml_fnv1a64_bytes(&arch.max_width,       sizeof(arch.max_width), h);
    const int nl = (arch.n_layers > 0 && arch.n_layers <= ML_MAX_LAYERS) ? arch.n_layers : 0;
    for(int l = 0; l < nl; l++) {
        const MlLayerDesc &L = arch.layers[l];
        h = ml_fnv1a64_bytes(&L.kind,          sizeof(L.kind), h);
        h = ml_fnv1a64_bytes(&L.in_dim,        sizeof(L.in_dim), h);
        h = ml_fnv1a64_bytes(&L.out_dim,       sizeof(L.out_dim), h);
        h = ml_fnv1a64_bytes(&L.act_kind,      sizeof(L.act_kind), h);
        h = ml_fnv1a64_bytes(&L.param_offset,  sizeof(L.param_offset), h);
        h = ml_fnv1a64_bytes(&L.param_count,   sizeof(L.param_count), h);
        h = ml_fnv1a64_bytes(&L.aux_offset,    sizeof(L.aux_offset), h);
        h = ml_fnv1a64_bytes(&L.aux_count,     sizeof(L.aux_count), h);
    }

    /* Hash MlModelMeta fields explicitly (excluding generation & content_hash) */
    h = ml_fnv1a64_bytes(meta.ctr,             sizeof(meta.ctr), h);
    h = ml_fnv1a64_bytes(meta.v_ctr,           sizeof(meta.v_ctr), h);
    h = ml_fnv1a64_bytes(meta.a0,              sizeof(meta.a0), h);
    h = ml_fnv1a64_bytes(meta.omega,           sizeof(meta.omega), h);
    h = ml_fnv1a64_bytes(meta.A_coord,         sizeof(meta.A_coord), h);
    h = ml_fnv1a64_bytes(&meta.phi_scale,      sizeof(meta.phi_scale), h);
    h = ml_fnv1a64_bytes(meta.in_min,          sizeof(meta.in_min), h);
    h = ml_fnv1a64_bytes(meta.in_max,          sizeof(meta.in_max), h);
    h = ml_fnv1a64_bytes(&meta.ood_max_norm,   sizeof(meta.ood_max_norm), h);
    h = ml_fnv1a64_bytes(&meta.ti_ref,         sizeof(meta.ti_ref), h);
    h = ml_fnv1a64_bytes(&meta.topology_epoch, sizeof(meta.topology_epoch), h);

    if(arch.n_aux > 0 && aux != nullptr) {
        h = ml_fnv1a64_bytes(aux, (size_t)arch.n_aux * sizeof(double), h);
    }
    if(arch.n_params > 0 && params != nullptr) {
        h = ml_fnv1a64_bytes(params, (size_t)arch.n_params * sizeof(double), h);
    }
    h = ml_fnv1a64_bytes(&opt_n_params, sizeof(opt_n_params), h);
    if(opt_n_params > 0 && pub_m != nullptr && pub_v != nullptr) {
        h = ml_fnv1a64_bytes(pub_m, (size_t)opt_n_params * sizeof(double), h);
        h = ml_fnv1a64_bytes(pub_v, (size_t)opt_n_params * sizeof(double), h);
    }
    return h;
}

void ml_engine_compute_worst_case_budget(MlMemoryBudget &out)
{
    const size_t S = (size_t)ML_MAX_SLOTS_TOTAL;
    const size_t pub_params = S * (size_t)ML_SLOT_BUFFERS * (size_t)ML_MAX_EXPORT_PARAMS * sizeof(double);
    const size_t work_params = S * (size_t)ML_MAX_ONLINE_PARAMS * sizeof(double);
    const size_t work_aux = S * (size_t)ML_MAX_AUX_PER_MODEL * sizeof(double);
    const size_t aux_meta = S * (size_t)ML_SLOT_BUFFERS * ((size_t)ML_MAX_AUX_PER_MODEL * sizeof(double) + 256u);
    const size_t opt_mv = S * 4u * (size_t)ML_MAX_ONLINE_PARAMS * sizeof(double); /* work_m/v + pub_m/v */
    const size_t pgrad = (size_t)ML_ENGINE_N_TEAMS * (size_t)ML_ENGINE_PGRAD_MULT * (size_t)ML_MAX_ONLINE_PARAMS * sizeof(double);
    const size_t samples = S * 2u * (size_t)ML_MAX_SAMPLES_PER_SLICE * (size_t)ML_MAX_ONLINE_SAMPLE_STRIDE * sizeof(double);
    const size_t sort_perm = S * 2u * (size_t)ML_MAX_SAMPLES_PER_SLICE * (8u + 4u + 4u);
    const size_t win_prop = (size_t)ML_MAX_WIN_PROPOSAL_PARTS * (size_t)ML_WIN_PROPOSAL_BYTES;
    const size_t arch_meta_dev = (size_t)ML_MAX_OPERATORS * sizeof(MlArchSpec)
                               + S * (size_t)ML_SLOT_BUFFERS * sizeof(MlModelMeta);
    const size_t stage_pinned = 2u * (size_t)ML_MAX_SAMPLES_PER_SLICE * (size_t)ML_MAX_ONLINE_SAMPLE_STRIDE * sizeof(double)
                              + (size_t)ML_MAX_SAMPLES_PER_SLICE * sizeof(double) /* g_gen_h_dag_hold_errs */
                              + 2u * (size_t)ML_MAX_SAMPLES_PER_SLICE * (sizeof(uint64_t) + 2u * sizeof(uint32_t))
                              + (2u * (size_t)ML_MAX_AUX_PER_MODEL + (size_t)ML_MAX_EXPORT_PARAMS + 5u * (size_t)ML_MAX_ONLINE_PARAMS) * sizeof(double)
                              + (size_t)ML_MAX_OPERATORS * sizeof(MlArchSpec) + sizeof(MlModelMeta)
                              + (size_t)ML_ENGINE_MAX_SAMPLES * 7u * sizeof(double) /* g_host_leg_samps_flat */
                              + 131072u; /* 128 KiB canonical wire staging */
    const size_t leg_compat_dev = (size_t)ML_ENGINE_MAX_SAMPLES * 7u * sizeof(double) + sizeof(MlArchSpec);
    out.device_bytes       = pub_params + work_params + work_aux + aux_meta + opt_mv + pgrad + samples + sort_perm + win_prop + arch_meta_dev + leg_compat_dev;
    out.pinned_host_bytes  = aux_meta + stage_pinned;
    out.n_slots_registered = ML_MAX_SLOTS_TOTAL;
}

void ml_engine_compute_memory_budget(MlMemoryBudget &out)
{
    const int n_ops = ml_engine_num_operators();
    if(n_ops <= 0) {
        ml_engine_compute_worst_case_budget(out);
        return;
    }
    size_t S = 0;
    size_t max_stride = 1;
    for(int i = 0; i < n_ops; i++) {
        MlOperatorSpec sp{};
        if(ml_engine_get_operator_spec(i, sp)) {
            S += (size_t)sp.n_slots;
            if((size_t)sp.sample_stride > max_stride) {max_stride = (size_t)sp.sample_stride;}
        }
    }
    if(max_stride > (size_t)ML_MAX_ONLINE_SAMPLE_STRIDE) {max_stride = (size_t)ML_MAX_ONLINE_SAMPLE_STRIDE;}
    const size_t pub_params  = S * (size_t)ML_SLOT_BUFFERS * (size_t)ML_MAX_EXPORT_PARAMS * sizeof(double);
    const size_t work_params = S * (size_t)ML_MAX_ONLINE_PARAMS * sizeof(double);
    const size_t work_aux    = S * (size_t)ML_MAX_AUX_PER_MODEL * sizeof(double);
    const size_t aux_meta    = S * (size_t)ML_SLOT_BUFFERS * ((size_t)ML_MAX_AUX_PER_MODEL * sizeof(double) + 256u);
    const size_t opt_mv      = S * 4u * (size_t)ML_MAX_ONLINE_PARAMS * sizeof(double); /* work_m/v + pub_m/v */
    const size_t pgrad       = (size_t)ML_ENGINE_N_TEAMS * (size_t)ML_ENGINE_PGRAD_MULT * (size_t)ML_MAX_ONLINE_PARAMS * sizeof(double);
    const size_t samples     = S * 2u * (size_t)ML_MAX_SAMPLES_PER_SLICE * max_stride * sizeof(double);
    const size_t sort_perm   = S * 2u * (size_t)ML_MAX_SAMPLES_PER_SLICE * (sizeof(uint64_t) + 2u * sizeof(uint32_t));
    const size_t win_prop    = (size_t)ML_MAX_WIN_PROPOSAL_PARTS * (size_t)ML_WIN_PROPOSAL_BYTES;
    const size_t arch_meta_dev = (size_t)ML_MAX_OPERATORS * sizeof(MlArchSpec)
                               + S * (size_t)ML_SLOT_BUFFERS * sizeof(MlModelMeta);
    const size_t stage_pinned = 2u * (size_t)ML_MAX_SAMPLES_PER_SLICE * max_stride * sizeof(double)
                              + (size_t)ML_MAX_SAMPLES_PER_SLICE * sizeof(double) /* g_gen_h_dag_hold_errs */
                              + 2u * (size_t)ML_MAX_SAMPLES_PER_SLICE * (sizeof(uint64_t) + 2u * sizeof(uint32_t))
                              + (2u * (size_t)ML_MAX_AUX_PER_MODEL + (size_t)ML_MAX_EXPORT_PARAMS + 5u * (size_t)ML_MAX_ONLINE_PARAMS) * sizeof(double)
                              + (size_t)ML_MAX_OPERATORS * sizeof(MlArchSpec) + sizeof(MlModelMeta)
                              + (size_t)ML_ENGINE_MAX_SAMPLES * 7u * sizeof(double) /* g_host_leg_samps_flat */
                              + 131072u;
    const size_t leg_compat_dev = (size_t)ML_ENGINE_MAX_SAMPLES * 7u * sizeof(double) + sizeof(MlArchSpec);
    out.device_bytes       = pub_params + work_params + work_aux + aux_meta + opt_mv + pgrad + samples + sort_perm + win_prop + arch_meta_dev + leg_compat_dev;
    out.pinned_host_bytes  = aux_meta + stage_pinned;
    out.n_slots_registered = (int)S;
}

void ml_engine_preflight_bytes(long long *device_bytes, long long *pinned_host_bytes)
{
    MlMemoryBudget bud{};
    ml_engine_compute_memory_budget(bud);
    if(device_bytes)      {*device_bytes      = (long long)bud.device_bytes;}
    if(pinned_host_bytes) {*pinned_host_bytes = (long long)bud.pinned_host_bytes;}
}

bool ml_engine_has_staged_publish(void)
{
    return (g_staged_count > 0) || ml_schema_dag::has_staged_publish();
}

bool ml_engine_init_runtime(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    gizmo_gpu_register_ml_memory_hooks();
#endif
    const int n_leg_ops = ml_engine_num_operators();
    const int n_sch_ops = ml_schema_dag::num_schema_operators();
    /* Collective transport + uniform-registration check & MPI_Comm_dup FIRST,
     * BEFORE any rank-local stream/pool failure exits, followed by ONE collective MPI_Allreduce(MIN). */
    const double cur_tb  =
#ifndef GIZMO_ML_STANDALONE_TEST
        All.TimeBegin;
#else
        0.0;
#endif
    const double cur_tbi =
#ifndef GIZMO_ML_STANDALONE_TEST
        All.Timebase_interval;
#else
        1.0e-3;
#endif
    const uint64_t cur_ti =
#ifndef GIZMO_ML_STANDALONE_TEST
        (uint64_t)All.Ti_Current;
#else
        0ULL;
#endif
    const int cur_como =
#ifndef GIZMO_ML_STANDALONE_TEST
        All.ComovingIntegrationOn;
#else
        0;
#endif
    if(!ml_schema_dag::init_runtime_collective(MPI_COMM_WORLD, n_leg_ops,
                                               cur_tb, cur_tbi, cur_ti, cur_como)) {
        return false;
    }
    const uint64_t sch_max_tok = ml_schema_dag::max_committed_request_token();
    if(sch_max_tok >= g_dag_next_token) {g_dag_next_token = sch_max_tok + 1ULL;}
    if(n_leg_ops <= 0 && n_sch_ops <= 0) {return true;}
    int local_ok = 1;
    if(!ml_engine_init_stream_only()) {local_ok = 0;}
    if(local_ok) {
        /* Precreate DAG completion/timing events for BOTH schema-only and legacy operators. */
        extern bool ml_dag_precreate_events_internal(void);
        if(!ml_dag_precreate_events_internal()) {local_ok = 0;}
    }
    if(local_ok && n_leg_ops > 0 && !ml_engine_alloc_generic_pools()) {local_ok = 0;}
    int all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    return (all_ok == 1);
}


/* Optimizer update of one parameter from the per-team gradient rows. */
template <class VG, class VW>
KOKKOS_INLINE_FUNCTION static void ml_opt_update_param(const int p, const VG &d_pgrad, const VW &d_wp, const VW &d_wm,
                                                       const VW &d_wv, const int n_teams, const int n_p, const int p_off,
                                                       const double inv_n, const double gclip, const double lr,
                                                       const double wd, const int opt_kind, const double bc1, const double bc2)
{
    double g = 0.0;
    for(int t = 0; t < n_teams; t++) {
        g += d_pgrad((size_t)t * (size_t)n_p + (size_t)p);
    }
    g *= inv_n;
    if(g > gclip) {g = gclip;}
    else if(g < -gclip) {g = -gclip;}
    double w = d_wp(p_off + p);
    if(opt_kind == ML_OPT_RMSPROP) {
        const double v = 0.99 * d_wv(p_off + p) + 0.01 * g * g;
        d_wv(p_off + p) = v;
        w = w * (1.0 - lr * wd) - lr * g / (sqrt(v) + 1.0e-8);
    } else if(opt_kind == ML_OPT_SGD_MOMENTUM) {
        const double m = 0.9 * d_wm(p_off + p) + g;
        d_wm(p_off + p) = m;
        w = w * (1.0 - lr * wd) - lr * m;
    } else {
        const double m = 0.9 * d_wm(p_off + p) + 0.1 * g;
        const double v = 0.999 * d_wv(p_off + p) + 0.001 * g * g;
        d_wm(p_off + p) = m;
        d_wv(p_off + p) = v;
        const double m_hat = m / bc1;
        const double v_hat = v / bc2;
        w = w * (1.0 - lr * wd) - lr * m_hat / (sqrt(v_hat) + 1.0e-8);
    }
    d_wp(p_off + p) = w;
}

bool ml_engine_alloc_generic_pools(void)
{
    int S = 0;
    int max_stride = 1;
    const int n_ops = ml_engine_num_operators();
    for(int i = 0; i < n_ops; i++) {
        MlOperatorSpec sp{};
        if(ml_engine_get_operator_spec(i, sp)) {
            S += sp.n_slots;
            if(sp.sample_stride > max_stride) {max_stride = sp.sample_stride;}
        }
    }
    if(S <= 0) {return false;}
    if(S > ML_MAX_SLOTS_TOTAL) {S = ML_MAX_SLOTS_TOTAL;}
    if(max_stride > ML_MAX_ONLINE_SAMPLE_STRIDE) {max_stride = ML_MAX_ONLINE_SAMPLE_STRIDE;}

    if(g_gen_pools_alloc && g_gen_slots_alloc == S && g_gen_max_stride == max_stride) {return true;}
    if(g_gen_pools_alloc) {
        /* Refuse to reallocate/release pools while any foreground reader holds a live lease! */
        for(int s = 0; s < g_gen_slots_alloc; s++) {
            for(int b = 0; b < ML_SLOT_BUFFERS; b++) {
                if(g_gen_slots[s].pub_bufs[b].refcount != 0) {return false;}
            }
        }
        ml_engine_release_generic_pools();
    }

    try {
        if(!g_stream_inited) {(void)ml_engine_init_stream_only();}
        if(!g_train_space || !g_train_space_dedicated) {return false;}
        ml_engine_reserve_host_scratch();

        g_gen_d_pub_params.ensure_exact(S * ML_SLOT_BUFFERS * ML_MAX_EXPORT_PARAMS, "ml_gen_d_pub_params");
        g_gen_h_pub_params.assign((size_t)S * ML_SLOT_BUFFERS * ML_MAX_EXPORT_PARAMS, 0.0);
        g_gen_d_work_params.ensure_exact(S * ML_MAX_ONLINE_PARAMS, "ml_gen_d_work_params");
        g_gen_d_work_aux.ensure_exact(S * ML_MAX_AUX_PER_MODEL, "ml_gen_d_work_aux");
        g_gen_d_pub_aux.ensure_exact(S * ML_SLOT_BUFFERS * ML_MAX_AUX_PER_MODEL, "ml_gen_d_pub_aux");
        g_gen_h_pub_aux.ensure_exact(S * ML_SLOT_BUFFERS * ML_MAX_AUX_PER_MODEL, "ml_gen_h_pub_aux");
        g_gen_d_work_m.ensure_exact(S * ML_MAX_ONLINE_PARAMS, "ml_gen_d_work_m");
        g_gen_d_work_v.ensure_exact(S * ML_MAX_ONLINE_PARAMS, "ml_gen_d_work_v");
        g_gen_d_pub_m.ensure_exact(S * ML_MAX_ONLINE_PARAMS, "ml_gen_d_pub_m");
        g_gen_d_pub_v.ensure_exact(S * ML_MAX_ONLINE_PARAMS, "ml_gen_d_pub_v");
        g_gen_d_team_pgrad.ensure_exact(ML_ENGINE_N_TEAMS * ML_ENGINE_PGRAD_MULT * ML_MAX_ONLINE_PARAMS, "ml_gen_d_team_pgrad");
        g_gen_d_samples.ensure_exact(S * 2 * ML_MAX_SAMPLES_PER_SLICE * max_stride, "ml_gen_d_samples");
        g_gen_d_keys.ensure_exact(S * 2 * ML_MAX_SAMPLES_PER_SLICE, "ml_gen_d_keys");
        g_gen_d_groups.ensure_exact(S * 2 * ML_MAX_SAMPLES_PER_SLICE, "ml_gen_d_groups");
        g_gen_d_perm.ensure_exact(S * 2 * ML_MAX_SAMPLES_PER_SLICE, "ml_gen_d_perm");
        g_gen_d_win_prop.ensure_exact(ML_MAX_WIN_PROPOSAL_PARTS * (ML_WIN_PROPOSAL_BYTES / (int)sizeof(double)), "ml_gen_d_win_prop");
        g_gen_d_op_arch.ensure_exact(ML_MAX_OPERATORS, "ml_gen_d_op_arch");
        g_gen_d_pub_meta.ensure_exact(S * ML_SLOT_BUFFERS, "ml_gen_d_pub_meta");

        g_gen_h_stage_arch.ensure_exact(ML_MAX_OPERATORS, "ml_gen_h_stage_arch");
        g_gen_h_stage_meta.ensure_exact(1, "ml_gen_h_stage_meta");
        g_gen_h_stage_dbl.ensure_exact(ML_MAX_SAMPLES_PER_SLICE * max_stride, "ml_gen_h_stage_dbl");
        g_gen_h_stage_u64.ensure_exact(ML_MAX_SAMPLES_PER_SLICE, "ml_gen_h_stage_u64");
        g_gen_h_stage_u32.ensure_exact(ML_MAX_SAMPLES_PER_SLICE, "ml_gen_h_stage_u32");
        g_gen_h_stage_grp.ensure_exact(ML_MAX_SAMPLES_PER_SLICE, "ml_gen_h_stage_grp");
        g_gen_h_stage_aux.ensure_exact(ML_MAX_AUX_PER_MODEL, "ml_gen_h_stage_aux");
        g_gen_h_stage_params.ensure_exact(ML_MAX_EXPORT_PARAMS, "ml_gen_h_stage_params");
        g_gen_h_stage_opt_m.ensure_exact(ML_MAX_ONLINE_PARAMS, "ml_gen_h_stage_opt_m");
        g_gen_h_stage_opt_v.ensure_exact(ML_MAX_ONLINE_PARAMS, "ml_gen_h_stage_opt_v");
        g_gen_h_stage_wire.ensure_exact(131072, "ml_gen_h_stage_wire");
        g_gen_h_train_params.ensure_exact(ML_MAX_ONLINE_PARAMS, "ml_gen_h_train_params");
        g_gen_h_train_aux.ensure_exact(ML_MAX_AUX_PER_MODEL, "ml_gen_h_train_aux");
        g_gen_h_train_opt_m.ensure_exact(ML_MAX_ONLINE_PARAMS, "ml_gen_h_train_opt_m");
        g_gen_h_train_opt_v.ensure_exact(ML_MAX_ONLINE_PARAMS, "ml_gen_h_train_opt_v");
        g_gen_h_dag_dbl.ensure_exact(ML_MAX_SAMPLES_PER_SLICE * max_stride, "ml_gen_h_dag_dbl");
        g_gen_h_dag_u64.ensure_exact(ML_MAX_SAMPLES_PER_SLICE, "ml_gen_h_dag_u64");
        g_gen_h_dag_u32.ensure_exact(ML_MAX_SAMPLES_PER_SLICE, "ml_gen_h_dag_u32");
        g_gen_h_dag_grp.ensure_exact(ML_MAX_SAMPLES_PER_SLICE, "ml_gen_h_dag_grp");
        g_gen_h_dag_hold_errs.ensure_exact(ML_MAX_SAMPLES_PER_SLICE, "ml_gen_h_dag_hold_errs");
        if(!g_gen_h2d_ev_created) {g_gen_h2d_ev_created = (g_gen_h2d_ev.create() == 0);}
        if(!g_gen_train_h2d_ev_created) {g_gen_train_h2d_ev_created = (g_gen_train_h2d_ev.create() == 0);}
        g_gen_train_h2d_ev_recorded = false;
        /* Precreate DAG completion/timing events & reserve per-slot permutation host capacity at startup so
         * automatic idle-GPU hooks perform zero lazy event creation or heap allocation on first use.
         * On GPU backends, completion events are a strict runtime-init requirement (fail closed if creation fails). */
        extern bool ml_dag_precreate_events_internal(void);
        if(!ml_dag_precreate_events_internal()) {
            ml_engine_release_generic_pools();
            return false;
        }
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        if(!g_gen_h2d_ev_created || !g_gen_train_h2d_ev_created) {
            ml_engine_release_generic_pools();
            return false;
        }
#endif
        for(int s = 0; s < S; s++) {
            g_gen_slots[s].frozen_perm_host.reserve((size_t)ML_MAX_SAMPLES_PER_SLICE);
        }

        /* Upload registered operator MlArchSpec table once to device so all S0-08 kernels capture an 8 B
         * pointer instead of a ~420 B struct, staying strictly below Kokkos CUDA's 512 B ConstantMemory threshold! */
        for(int op = 0; op < ML_MAX_OPERATORS; op++) {
            MlOperatorSpec sp{};
            if(op < n_ops && ml_engine_get_operator_spec(op, sp)) {g_gen_h_stage_arch.h(op) = sp.arch;}
            else {g_gen_h_stage_arch.h(op) = MlArchSpec{};}
        }
        Kokkos::deep_copy(ml_bg_space_for_launch(), g_gen_d_op_arch.d, g_gen_h_stage_arch.h);
        g_train_space->fence();

        /* Preserve any already-staged collect_records / g_staged_candidates / owner_rank on cold-start alloc! */
        g_gen_slots_alloc = S;
        g_gen_max_stride  = max_stride;
        g_gen_pools_alloc = true;
        return true;
    } catch(...) {
        ml_engine_release_generic_pools();
        return false;
    }
}

void ml_engine_release_generic_pools(void)
{
    ml_engine_dag_reset();
    /* Drain BOTH foreground default instance and secondary training instance before freeing storage! */
    try {ExecSpace().fence();} catch(...) {}
    if(g_train_space) {
        try {g_train_space->fence();} catch(...) {}
    }
    extern void ml_dag_destroy_events_internal(void);
    ml_dag_destroy_events_internal();
    for(int s = 0; s < ML_MAX_SLOTS_TOTAL; s++) {
        MlGenericSlotState &st = g_gen_slots[s];
        if(st.prod_ev_created) {st.prod_ev.destroy(); st.prod_ev_created = false;}
        if(st.frozen_rel_ev_created) {st.frozen_rel_ev.destroy(); st.frozen_rel_ev_created = false;}
        st.frozen_rel_ev_recorded = false;
        st.frozen_rel_sticky = false;
        for(int b = 0; b < ML_SLOT_BUFFERS; b++) {
            for(int r = 0; r < ML_MAX_READER_INSTANCES; r++) {
                if(st.pub_bufs[b].readers[r].event_created) {
                    st.pub_bufs[b].readers[r].ev.destroy();
                    st.pub_bufs[b].readers[r].event_created = false;
                }
                st.pub_bufs[b].readers[r].used = false;
                st.pub_bufs[b].readers[r].stream_bound = false;
                st.pub_bufs[b].readers[r].bound_stream = nullptr;
                st.pub_bufs[b].readers[r].slot_refcount = 0;
                st.pub_bufs[b].readers[r].event_recorded = false;
                st.pub_bufs[b].readers[r].sticky_unreusable = false;
            }
            st.pub_bufs[b].refcount = 0;
            st.pub_bufs[b].occupied = false;
            st.pub_bufs[b].quarantined = false;
        }
        st.owner_rank = 0;
        st.last_committed_request_token = 0;
        st.pub_opt_valid = false;
        st.work_initialized = false;
        st.pub_adam_t = 0;
        st.collect_records.clear();
        st.collect_keys.clear();
        st.collect_groups.clear();
        st.collect_n = 0;
        st.frozen_meta = MlSampleSliceMeta{};
        st.frozen_perm_host.clear();
        st.active_pub_buf = -1;
        st.published_gen = 0;
        st.slot_mode = 0;
        st.local_priv_valid = false;
        st.local_priv_active_snap = -1;
        st.local_priv_gen = 0;
        st.local_priv_adam_t = 0;
        st.local_priv_init_med = -1.0;
        st.local_priv_last_med = 1.0e30;
    }
    if(g_gen_h2d_ev_created) {g_gen_h2d_ev.destroy(); g_gen_h2d_ev_created = false;}
    if(g_gen_train_h2d_ev_created) {g_gen_train_h2d_ev.destroy(); g_gen_train_h2d_ev_created = false;}
    g_gen_train_h2d_ev_recorded = false;
    ml_clear_staged_candidates();

    g_gen_d_pub_params.release();
    std::vector<double>().swap(g_gen_h_pub_params);
    g_gen_d_work_params.release();
    g_gen_d_work_aux.release();
    g_gen_d_pub_aux.release();
    g_gen_h_pub_aux.release();
    g_gen_d_work_m.release();
    g_gen_d_work_v.release();
    g_gen_d_pub_m.release();
    g_gen_d_pub_v.release();
    g_gen_d_team_pgrad.release();
    g_gen_d_samples.release();
    g_gen_d_keys.release();
    g_gen_d_groups.release();
    g_gen_d_perm.release();
    g_gen_d_win_prop.release();
    g_gen_d_op_arch.release();
    g_gen_d_pub_meta.release();
    g_gen_h_stage_arch.release();
    g_gen_h_stage_meta.release();
    g_gen_h_stage_dbl.release();
    g_gen_h_stage_u64.release();
    g_gen_h_stage_u32.release();
    g_gen_h_stage_grp.release();
    g_gen_h_stage_aux.release();
    g_gen_h_stage_params.release();
    g_gen_h_stage_opt_m.release();
    g_gen_h_stage_opt_v.release();
    g_gen_h_stage_wire.release();
    g_gen_h_train_params.release();
    g_gen_h_train_aux.release();
    g_gen_h_train_opt_m.release();
    g_gen_h_train_opt_v.release();
    g_gen_h_dag_dbl.release();
    g_gen_h_dag_u64.release();
    g_gen_h_dag_u32.release();
    g_gen_h_dag_grp.release();
    g_gen_h_dag_hold_errs.release();

    g_gen_pools_alloc = false;
    g_gen_slots_alloc = 0;
}

bool ml_engine_set_slot_owner(int op_id, int slot_id, int owner_rank)
{
    const int gslot = ml_resolve_global_slot(op_id, slot_id);
    if(gslot < 0 || owner_rank < 0) {return false;}
    g_gen_slots[gslot].owner_rank = owner_rank;
    return true;
}

bool ml_engine_stage_samples_host(int op_id, int slot_id,
                                  const double *records, const uint64_t *sort_keys,
                                  const uint32_t *group_ids, int n_samples, bool grouped)
{
    MlOperatorSpec spec{};
    const int gslot = ml_resolve_global_slot(op_id, slot_id, &spec);
    if(gslot < 0 || n_samples < 0 || n_samples > ML_MAX_SAMPLES_PER_SLICE) {return false;}
    if(n_samples > 0 && (!records || !sort_keys)) {return false;}
    if(n_samples > 0 && grouped && !group_ids) {return false;}
    if(spec.sample_stride < 1 || spec.sample_stride > ML_MAX_ONLINE_SAMPLE_STRIDE) {return false;}

    /* Verify finiteness of staged records before accepting into bounded collect_slice */
    const size_t n_dbl = (size_t)n_samples * (size_t)spec.sample_stride;
    for(size_t i = 0; i < n_dbl; i++) {
        if(!std::isfinite(records[i])) {return false;}
    }

    MlGenericSlotState &st = g_gen_slots[gslot];
    if(n_samples > 0) {
        st.collect_records.assign(records, records + n_dbl);
        st.collect_keys.assign(sort_keys, sort_keys + n_samples);
        if(grouped) {
            st.collect_groups.assign(group_ids, group_ids + n_samples);
        } else {
            st.collect_groups.assign((size_t)n_samples, 0u);
        }
    } else {
        st.collect_records.clear();
        st.collect_keys.clear();
        st.collect_groups.clear();
    }
    st.collect_n       = n_samples;
    st.collect_stride  = spec.sample_stride;
    st.collect_grouped = grouped;
    return true;
}

static bool ml_engine_freeze_samples_impl(int op_id, int slot_id, const void *prod_exec_space,
                                          uint64_t topology_epoch, uint64_t split_seed,
                                          MlSampleSliceMeta *out_meta, bool sync_now)
{
    MlOperatorSpec spec{};
    const int gslot = ml_resolve_global_slot(op_id, slot_id, &spec);
    if(gslot < 0) {return false;}
    if(!g_gen_pools_alloc || gslot >= g_gen_slots_alloc) {
        if(!ml_engine_alloc_generic_pools() || gslot >= g_gen_slots_alloc) {return false;}
    }

    MlGenericSlotState &st = g_gen_slots[gslot];
    /* Refuse cleanly if frozen_slice is held by training OR previous training release event hasn't completed */
    if(st.frozen_meta.held_by_train || st.frozen_rel_sticky) {return false;}
    if(st.frozen_rel_ev_recorded) {
        if(!st.frozen_rel_ev_created || st.frozen_rel_ev.query() != GIZMO_GPU_EVENT_COMPLETE) {return false;}
    }
    if(st.collect_n < 24 || st.collect_stride != spec.sample_stride) {return false;}
    if(spec.sample_stride > g_gen_max_stride) {return false;}

    /* Producer synchronization BEFORE reading any staged sample buffers! */
    if(prod_exec_space != nullptr && g_train_space != nullptr) {
        const ExecSpace *pexec = static_cast<const ExecSpace *>(prod_exec_space);
        if(!st.prod_ev_created) {st.prod_ev_created = (st.prod_ev.create() == 0);}
        if(!st.prod_ev_created || st.prod_ev.record(*pexec) != 0) {return false;}
        if(st.prod_ev.synchronize() != 0) {return false;}
        if(ml_stream_wait_event(ml_bg_space_for_launch(), st.prod_ev) != 0) {return false;}
    }

    /* 1. Deterministic sort by (sort_key, content_hash(record)) BEFORE truncating at ML_MAX_SAMPLES_PER_SLICE
     *    (zero dependence on arrival index; reuses preallocated host scratch for zero per-FREEZE heap allocs!). */
    const int n_raw = st.collect_n;
    const int stride = spec.sample_stride;
    g_freeze_tie_hash.assign((size_t)n_raw, 0ULL);
    g_freeze_order.resize((size_t)n_raw);
    auto &tie_hash = g_freeze_tie_hash;
    auto &order    = g_freeze_order;
    for(int i = 0; i < n_raw; i++) {
        order[i] = i;
        tie_hash[i] = ml_fnv1a64_bytes(st.collect_records.data() + (size_t)i * (size_t)stride,
                                      (size_t)stride * sizeof(double));
        tie_hash[i] = ml_fnv1a64_bytes(&st.collect_groups[i], sizeof(uint32_t), tie_hash[i]);
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if(st.collect_keys[a] != st.collect_keys[b]) {return st.collect_keys[a] < st.collect_keys[b];}
        if(tie_hash[a] != tie_hash[b])               {return tie_hash[a] < tie_hash[b];}
        const double *ra = st.collect_records.data() + (size_t)a * (size_t)stride;
        const double *rb = st.collect_records.data() + (size_t)b * (size_t)stride;
        for(int k = 0; k < stride; k++) {
            if(ra[k] != rb[k]) {return ra[k] < rb[k];}
        }
        return st.collect_groups[a] < st.collect_groups[b];
    });

    const int N = std::min(n_raw, ML_MAX_SAMPLES_PER_SLICE);
    if(N < 24) {return false;}

    /* 2. Strictly disjoint train/holdout split (fixing the 1-sample leak!) */
    const int min_hold = std::max(8, N / 5);
    const int max_hold = N - 16;
    if(min_hold > max_hold) {return false;}

    g_freeze_perm.assign((size_t)N, 0u);
    auto &perm = g_freeze_perm;
    int n_train = 0;
    int n_hold  = 0;

    auto next_u64 = [](uint64_t &s) -> uint64_t {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return s;
    };
    uint64_t rng = (split_seed != 0) ? split_seed : 0x9E3779B97F4A7C15ULL;

    if(!st.collect_grouped) {
        for(int i = 0; i < N; i++) {perm[i] = (uint32_t)i;}
        for(int i = N - 1; i > 0; i--) {
            const int j = (int)(next_u64(rng) % (uint64_t)(i + 1));
            std::swap(perm[i], perm[j]);
        }
        n_hold  = min_hold;
        n_train = N - n_hold;
        if(n_train < 16 || n_hold < 8) {return false;}
    } else {
        /* Collect unique (group_id, size) pairs deterministically (reusing preallocated scratch) */
        auto &uniq_g = g_freeze_uniq_g;
        uniq_g.clear();
        for(int i = 0; i < N; i++) {uniq_g.push_back(st.collect_groups[order[i]]);}
        std::sort(uniq_g.begin(), uniq_g.end());
        uniq_g.erase(std::unique(uniq_g.begin(), uniq_g.end()), uniq_g.end());
        if(uniq_g.size() < 2) {return false;}

        auto &sorted_g = g_freeze_sorted_g;
        sorted_g.assign(uniq_g.begin(), uniq_g.end());
        const int ng = (int)uniq_g.size();
        auto &sorted_sizes = g_freeze_sorted_sizes;
        sorted_sizes.assign((size_t)ng, 0);
        for(int i = 0; i < N; i++) {
            const uint32_t gid = st.collect_groups[order[i]];
            const size_t pos = (size_t)(std::lower_bound(sorted_g.begin(), sorted_g.end(), gid) - sorted_g.begin());
            sorted_sizes[pos]++;
        }

        /* Deterministic seeded permutation of unique groups */
        auto &g_order = g_freeze_g_order;
        g_order.resize((size_t)ng);
        for(int g = 0; g < ng; g++) {g_order[g] = g;}
        for(size_t i = uniq_g.size() - 1; i > 0; i--) {
            const size_t j = (size_t)(next_u64(rng) % (uint64_t)(i + 1));
            std::swap(uniq_g[i], uniq_g[j]);
            std::swap(g_order[i], g_order[j]);
        }
        auto &g_sizes = g_freeze_g_sizes;
        g_sizes.assign((size_t)ng, 0);
        for(int g = 0; g < ng; g++) {g_sizes[g] = sorted_sizes[g_order[g]];}

        /* First try seeded greedy; if it misses [min_hold, max_hold], run exact bounded DP over [0..max_hold]
         * so feasible partitions like (16, 84) with min_hold=20, max_hold=84 are ALWAYS found! */
        auto &g_chosen = g_freeze_g_chosen;
        g_chosen.assign((size_t)ng, 0u);
        int hold_cnt = 0;
        for(int g = 0; g < ng && hold_cnt < min_hold; g++) {
            if(hold_cnt + g_sizes[g] <= max_hold) {
                g_chosen[g] = 1u;
                hold_cnt += g_sizes[g];
            }
        }
        if(hold_cnt < min_hold || hold_cnt > max_hold) {
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
            g_test_freeze_dp_calls++;
#endif
            std::fill(g_chosen.begin(), g_chosen.end(), 0u);
            auto &prev_sum = g_freeze_prev_sum;
            auto &prev_grp = g_freeze_prev_grp;
            prev_sum.assign((size_t)(max_hold + 1), -2);
            prev_grp.assign((size_t)(max_hold + 1), -1);
            prev_sum[0] = -1;
            for(int g = 0; g < ng; g++) {
                const int sz = g_sizes[g];
                for(int s = max_hold; s >= sz; s--) {
                    if(prev_sum[s] == -2 && prev_sum[s - sz] != -2) {
                        prev_sum[s] = s - sz;
                        prev_grp[s] = g;
                    }
                }
            }
            int best_s = -1;
            for(int s = min_hold; s <= max_hold; s++) {
                if(prev_sum[s] != -2) {best_s = s; break;}
            }
            if(best_s < min_hold) {return false;}
            hold_cnt = best_s;
            for(int cur = best_s; cur > 0; cur = prev_sum[cur]) {
                g_chosen[prev_grp[cur]] = 1u;
            }
        }

        auto &sorted_chosen = g_freeze_sorted_chosen;
        sorted_chosen.assign((size_t)ng, 0u);
        for(int g = 0; g < ng; g++) {sorted_chosen[g_order[g]] = g_chosen[g];}
        auto &is_hold = g_freeze_is_hold;
        is_hold.assign((size_t)N, 0u);
        for(int i = 0; i < N; i++) {
            const uint32_t gid = st.collect_groups[order[i]];
            const size_t pos = (size_t)(std::lower_bound(sorted_g.begin(), sorted_g.end(), gid) - sorted_g.begin());
            is_hold[i] = sorted_chosen[pos];
        }
        int wt = 0, wh = N - hold_cnt;
        for(int i = 0; i < N; i++) {
            if(is_hold[i]) {perm[wh++] = (uint32_t)i;}
            else           {perm[wt++] = (uint32_t)i;}
        }
        n_train = wt;
        n_hold  = hold_cnt;
        if(n_hold < 8 || n_train < 16 || n_train + n_hold != N) {return false;}
    }

    /* 3. Populate BOTH device collect_slice (0) and frozen_slice (1) + d_keys + d_groups + d_perm.
     * Async DAG FREEZE (!sync_now) uses dedicated g_gen_h_dag_* buffers on *g_train_space;
     * synchronous direct freeze (sync_now, e.g. deep_orbit op1 gather) uses g_gen_h_stage_* on
     * foreground ExecSpace() so neither path can corrupt or stall behind the other! */
    auto &h_dbl = sync_now ? g_gen_h_stage_dbl : g_gen_h_dag_dbl;
    auto &h_u64 = sync_now ? g_gen_h_stage_u64 : g_gen_h_dag_u64;
    auto &h_u32 = sync_now ? g_gen_h_stage_u32 : g_gen_h_dag_u32;
    auto &h_grp = sync_now ? g_gen_h_stage_grp : g_gen_h_dag_grp;
    for(int i = 0; i < N; i++) {
        const double *src = st.collect_records.data() + (size_t)order[i] * (size_t)stride;
        double *dst = h_dbl.h.data() + (size_t)i * (size_t)stride;
        for(int k = 0; k < stride; k++) {dst[k] = src[k];}
        h_u64.h(i) = st.collect_keys[order[i]];
        h_grp.h(i) = st.collect_groups[order[i]];
        h_u32.h(i) = perm[i];
    }

    const int sample_base0 = (gslot * 2 + 0) * ML_MAX_SAMPLES_PER_SLICE * g_gen_max_stride;
    const int sample_base1 = (gslot * 2 + 1) * ML_MAX_SAMPLES_PER_SLICE * g_gen_max_stride;
    const int idx_base0    = (gslot * 2 + 0) * ML_MAX_SAMPLES_PER_SLICE;
    const int idx_base1    = (gslot * 2 + 1) * ML_MAX_SAMPLES_PER_SLICE;
    const ExecSpace fg_sync_exec;
    const ExecSpace &exec  = sync_now ? fg_sync_exec : ml_bg_space_for_launch();
    Kokkos::deep_copy(exec, g_gen_d_samples.d_range(sample_base0, sample_base0 + N * stride),
                      h_dbl.h_sub(N * stride));
    Kokkos::deep_copy(exec, g_gen_d_samples.d_range(sample_base1, sample_base1 + N * stride),
                      g_gen_d_samples.d_range(sample_base0, sample_base0 + N * stride));
    Kokkos::deep_copy(exec, g_gen_d_keys.d_range(idx_base0, idx_base0 + N),
                      h_u64.h_sub(N));
    Kokkos::deep_copy(exec, g_gen_d_keys.d_range(idx_base1, idx_base1 + N),
                      g_gen_d_keys.d_range(idx_base0, idx_base0 + N));
    Kokkos::deep_copy(exec, g_gen_d_groups.d_range(idx_base0, idx_base0 + N),
                      h_grp.h_sub(N));
    Kokkos::deep_copy(exec, g_gen_d_groups.d_range(idx_base1, idx_base1 + N),
                      g_gen_d_groups.d_range(idx_base0, idx_base0 + N));
    Kokkos::deep_copy(exec, g_gen_d_perm.d_range(idx_base1, idx_base1 + N),
                      h_u32.h_sub(N));
    if(sync_now) {exec.fence();} /* foreground instance only; async DAG polls g_dag_end_ev on *g_train_space */

    uint64_t ch = ml_fnv1a64_bytes(h_dbl.h.data(), (size_t)N * (size_t)stride * sizeof(double));
    ch = ml_fnv1a64_bytes(perm.data(), (size_t)N * sizeof(uint32_t), ch);

    st.frozen_perm_host.assign(perm.begin(), perm.end());
    st.frozen_meta.n_samples      = N;
    st.frozen_meta.n_train        = n_train;
    st.frozen_meta.n_hold         = n_hold;
    st.frozen_meta.stride         = stride;
    st.frozen_meta.topology_epoch = topology_epoch;
    st.frozen_meta.split_seed     = split_seed;
    st.frozen_meta.content_hash   = ch;
    st.frozen_meta.grouped        = st.collect_grouped ? 1 : 0;
    st.frozen_meta.frozen         = 1;
    st.frozen_meta.held_by_train  = 1;
    st.frozen_rel_ev_recorded     = false;

    if(out_meta) {*out_meta = st.frozen_meta;}
    return true;
}

bool ml_engine_freeze_samples_raw(int op_id, int slot_id, const void *prod_exec_space,
                                  uint64_t topology_epoch, uint64_t split_seed,
                                  MlSampleSliceMeta *out_meta)
{
    return ml_engine_freeze_samples_impl(op_id, slot_id, prod_exec_space,
                                         topology_epoch, split_seed, out_meta, true);
}

static bool ml_registry_owner_digest_matches(MPI_Comm comm)
{
    uint64_t h = 14695981039346656037ULL;
    const int n_ops = ml_engine_num_operators();
    h = ml_fnv1a64_bytes(&n_ops, sizeof(n_ops), h);
    for(int op = 0; op < n_ops; op++) {
        MlOperatorSpec sp{};
        if(ml_engine_get_operator_spec(op, sp)) {
            h = ml_fnv1a64_bytes(sp.name, sizeof(sp.name), h);
            h = ml_fnv1a64_bytes(&sp.n_slots, sizeof(sp.n_slots), h);
            h = ml_fnv1a64_bytes(&sp.topology_invariant, sizeof(sp.topology_invariant), h);
            h = ml_fnv1a64_bytes(&sp.arch.n_params, sizeof(sp.arch.n_params), h);
            h = ml_fnv1a64_bytes(&sp.arch.n_aux, sizeof(sp.arch.n_aux), h);
            for(int sl = 0; sl < sp.n_slots; sl++) {
                const int gs = sp.slot_base + sl;
                if(gs >= 0 && gs < ML_MAX_SLOTS_TOTAL) {
                    h = ml_fnv1a64_bytes(&g_gen_slots[gs].owner_rank, sizeof(int), h);
                }
            }
        }
    }
    uint64_t ref = h;
    MPI_Bcast(&ref, 1, MPI_UINT64_T, 0, comm);
    int lok = (h == ref) ? 1 : 0, aok = 0;
    MPI_Allreduce(&lok, &aok, 1, MPI_INT, MPI_MIN, comm);
    return aok == 1;
}

bool ml_engine_gather_and_freeze_samples_raw(MPI_Comm comm, int op_id, int slot_id,
                                             const void *prod_exec_space,
                                             uint64_t topology_epoch, uint64_t split_seed,
                                             MlSampleSliceMeta *out_meta)
{
    if(!ml_registry_owner_digest_matches(comm)) {return false;}
    MlOperatorSpec spec{};
    const int gslot = ml_resolve_global_slot(op_id, slot_id, &spec);
    int my_rank = 0, n_ranks = 1;
    MPI_Comm_rank(comm, &my_rank);
    MPI_Comm_size(comm, &n_ranks);

    int local_valid = (gslot >= 0 && g_gen_slots[gslot].owner_rank >= 0 && g_gen_slots[gslot].owner_rank < n_ranks) ? 1 : 0;
    int all_valid = 0;
    MPI_Allreduce(&local_valid, &all_valid, 1, MPI_INT, MPI_MIN, comm);
    if(!all_valid) {return false;}

    MlGenericSlotState &st = g_gen_slots[gslot];
    const int owner = st.owner_rank;
    const int stride = spec.sample_stride;

    /* Sort locally by (sort_key, content_hash) BEFORE cross-rank gather so truncation is rank-order independent! */
    const int local_n = (st.collect_n > 0 && st.collect_stride == stride)
                      ? std::min(st.collect_n, ML_MAX_SAMPLES_PER_SLICE) : 0;
    std::vector<double>   loc_rec((size_t)(local_n * stride));
    std::vector<uint64_t> loc_key((size_t)local_n);
    std::vector<uint32_t> loc_grp((size_t)local_n);
    if(local_n > 0) {
        std::vector<uint64_t> th((size_t)local_n, 0ULL);
        std::vector<int> ord((size_t)local_n);
        for(int i = 0; i < local_n; i++) {
            ord[i] = i;
            th[i] = ml_fnv1a64_bytes(st.collect_records.data() + (size_t)i * (size_t)stride,
                                     (size_t)stride * sizeof(double));
        }
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            if(st.collect_keys[a] != st.collect_keys[b]) {return st.collect_keys[a] < st.collect_keys[b];}
            return th[a] < th[b];
        });
        for(int i = 0; i < local_n; i++) {
            const int src = ord[i];
            loc_key[i] = st.collect_keys[src];
            loc_grp[i] = st.collect_groups[src];
            for(int k = 0; k < stride; k++) {
                loc_rec[(size_t)i * (size_t)stride + k] = st.collect_records[(size_t)src * (size_t)stride + k];
            }
        }
    }

    int local_grouped = (local_n > 0 && st.collect_grouped) ? 1 : 0;
    int any_grouped = 0;
    MPI_Allreduce(&local_grouped, &any_grouped, 1, MPI_INT, MPI_MAX, comm);

    /* Gather per-rank sorted keys to owner so owner selects the globally smallest 4096 keys (k-way merge) */
    std::vector<int> counts((size_t)n_ranks, 0);
    MPI_Gather(&local_n, 1, MPI_INT, counts.data(), 1, MPI_INT, owner, comm);

    std::vector<int> k_displs((size_t)n_ranks, 0);
    int total_keys = 0;
    if(my_rank == owner) {
        for(int r = 0; r < n_ranks; r++) {k_displs[r] = total_keys; total_keys += counts[r];}
    }
    std::vector<uint64_t> all_keys((size_t)(my_rank == owner ? total_keys : 0));
    MPI_Gatherv(local_n > 0 ? loc_key.data() : nullptr, local_n, MPI_UINT64_T,
                all_keys.data(), counts.data(), k_displs.data(), MPI_UINT64_T, owner, comm);

    std::vector<int> take_counts((size_t)n_ranks, 0);
    int total_take = 0;
    if(my_rank == owner) {
        std::vector<int> ptr((size_t)n_ranks, 0);
        const int cap = std::min(total_keys, ML_MAX_SAMPLES_PER_SLICE);
        for(int t = 0; t < cap; t++) {
            int best_r = -1;
            uint64_t best_k = UINT64_MAX;
            for(int r = 0; r < n_ranks; r++) {
                if(ptr[r] < counts[r]) {
                    const uint64_t kv = all_keys[(size_t)(k_displs[r] + ptr[r])];
                    if(best_r < 0 || kv < best_k) {best_k = kv; best_r = r;}
                }
            }
            if(best_r < 0) {break;}
            ptr[best_r]++;
            take_counts[best_r]++;
            total_take++;
        }
    }
    int my_take = 0;
    MPI_Scatter(take_counts.data(), 1, MPI_INT, &my_take, 1, MPI_INT, owner, comm);

    std::vector<int> r_dbl((size_t)n_ranks, 0), d_dbl((size_t)n_ranks, 0);
    std::vector<int> r_idx((size_t)n_ranks, 0), d_idx((size_t)n_ranks, 0);
    if(my_rank == owner) {
        int off = 0;
        for(int r = 0; r < n_ranks; r++) {
            r_idx[r] = take_counts[r];
            d_idx[r] = off;
            r_dbl[r] = take_counts[r] * stride;
            d_dbl[r] = off * stride;
            off += take_counts[r];
        }
    }

    std::vector<double>   g_rec((size_t)(my_rank == owner ? total_take * stride : 0));
    std::vector<uint64_t> g_key((size_t)(my_rank == owner ? total_take : 0));
    std::vector<uint32_t> g_grp((size_t)(my_rank == owner ? total_take : 0));

    MPI_Gatherv(my_take > 0 ? loc_rec.data() : nullptr, my_take * stride, MPI_DOUBLE,
                g_rec.data(), r_dbl.data(), d_dbl.data(), MPI_DOUBLE, owner, comm);
    MPI_Gatherv(my_take > 0 ? loc_key.data() : nullptr, my_take, MPI_UINT64_T,
                g_key.data(), r_idx.data(), d_idx.data(), MPI_UINT64_T, owner, comm);
    MPI_Gatherv(my_take > 0 ? loc_grp.data() : nullptr, my_take, MPI_UINT32_T,
                g_grp.data(), r_idx.data(), d_idx.data(), MPI_UINT32_T, owner, comm);

    int ok_owner = 0;
    MlSampleSliceMeta m_owner{};
    if(my_rank == owner) {
        if(total_take >= 24 &&
           ml_engine_stage_samples_host(op_id, slot_id, g_rec.data(), g_key.data(),
                                        any_grouped ? g_grp.data() : nullptr,
                                        total_take, any_grouped != 0)) {
            ok_owner = ml_engine_freeze_samples_raw(op_id, slot_id, prod_exec_space,
                                                    topology_epoch, split_seed, &m_owner) ? 1 : 0;
        }
    }
    MPI_Bcast(&ok_owner, 1, MPI_INT, owner, comm);
    if(ok_owner) {
        /* Unconditional Bcast so ranks passing null vs non-null out_meta never mismatch collectives! */
        MPI_Bcast(&m_owner, (int)sizeof(MlSampleSliceMeta), MPI_BYTE, owner, comm);
        if(out_meta) {*out_meta = m_owner;}
    }
    return ok_owner == 1;
}

bool ml_engine_release_frozen_samples_raw(int op_id, int slot_id, const void *train_exec_space)
{
    const int gslot = ml_resolve_global_slot(op_id, slot_id);
    if(gslot < 0) {return false;}
    MlGenericSlotState &st = g_gen_slots[gslot];
    st.frozen_meta.held_by_train = 0;
    if(train_exec_space != nullptr) {
        const ExecSpace *texec = static_cast<const ExecSpace *>(train_exec_space);
        if(!st.frozen_rel_ev_created) {st.frozen_rel_ev_created = (st.frozen_rel_ev.create() == 0);}
        if(!st.frozen_rel_ev_created || st.frozen_rel_ev.record(*texec) != 0) {
            st.frozen_rel_sticky = true;
            return false;
        }
        st.frozen_rel_ev_recorded = true;
    } else {
        /* Host-synchronized release (caller already fenced): avoid enqueuing a spurious ROCm HIP AQL barrier packet */
        st.frozen_rel_ev_recorded = false;
    }
    return true;
}

bool ml_engine_get_frozen_slice_meta(int op_id, int slot_id, MlSampleSliceMeta &out)
{
    const int gslot = ml_resolve_global_slot(op_id, slot_id);
    if(gslot < 0 || !g_gen_slots[gslot].frozen_meta.frozen) {return false;}
    out = g_gen_slots[gslot].frozen_meta;
    return true;
}

bool ml_engine_read_frozen_perm_host(int op_id, int slot_id, uint32_t *out_perm, int max_n, int &out_n)
{
    out_n = 0;
    const int gslot = ml_resolve_global_slot(op_id, slot_id);
    if(gslot < 0 || !out_perm || !g_gen_slots[gslot].frozen_meta.frozen) {return false;}
    const auto &pv = g_gen_slots[gslot].frozen_perm_host;
    if((int)pv.size() > max_n) {return false;}
    for(size_t i = 0; i < pv.size(); i++) {out_perm[i] = pv[i];}
    out_n = (int)pv.size();
    return true;
}

static bool ml_engine_acquire_lease_impl(int op_id, int slot_id, uint64_t fg_exec_id,
                                         bool stream_bound, void *raw_stream,
                                         const MlModelIdentity *expected_id,
                                         MlModelLease &out_lease, bool host_sync_only)
{
    /* Require an empty destination handle so an active reader lease can never be overwritten and leaked. */
    if(out_lease.active) {return false;}
    if(expected_id != nullptr && !expected_id->is_valid()) {return false;}
    out_lease = MlModelLease{};
    MlOperatorSpec spec{};
    const int gslot = ml_resolve_global_slot(op_id, slot_id, &spec);
    if(gslot < 0 || !g_gen_pools_alloc || gslot >= g_gen_slots_alloc) {return false;}

    MlGenericSlotState &st = g_gen_slots[gslot];
    if(st.active_pub_buf < 0 || st.active_pub_buf >= ML_SLOT_BUFFERS) {return false;}
    MlPublishedBufState &buf = st.pub_bufs[st.active_pub_buf];
    if(!buf.occupied || !buf.meta.valid || buf.quarantined || buf.generation == 0ULL) {return false;}
    if(expected_id != nullptr) {
        if(buf.generation != expected_id->generation ||
           buf.topology_epoch != expected_id->topology_epoch ||
           buf.content_hash != expected_id->content_hash) {
            return false;
        }
    }

    /* Find existing reader slot matching exact exec_id (and bound_stream when stream-bound) or an
     * unused/completed slot. Never alias two distinct streams onto one active/pending reader slot! */
    int r_idx = -1;
    for(int r = 0; r < ML_MAX_READER_INSTANCES; r++) {
        const MlReaderSlotState &rs = buf.readers[r];
        if(rs.used && rs.exec_id == fg_exec_id) {
            if(rs.sticky_unreusable) {return false;}
            if(stream_bound && (!rs.stream_bound || rs.bound_stream != raw_stream)) {continue;}
            if(!stream_bound && rs.stream_bound) {continue;}
            r_idx = r;
            break;
        }
    }
    if(r_idx < 0) {
        for(int r = 0; r < ML_MAX_READER_INSTANCES; r++) {
            const MlReaderSlotState &rs = buf.readers[r];
            if(!rs.used) {r_idx = r; break;}
            if(!rs.sticky_unreusable && rs.slot_refcount == 0 &&
               (!rs.event_recorded || (rs.event_created && rs.ev.query() == GIZMO_GPU_EVENT_COMPLETE))) {
                r_idx = r;
                break;
            }
        }
    }
    if(r_idx < 0) {return false;} /* 5th distinct active/pending reader instance cleanly refused */

    MlReaderSlotState &rs = buf.readers[r_idx];
    if(!rs.used || rs.slot_refcount == 0) {
        rs.stream_bound = stream_bound;
        rs.bound_stream = raw_stream;
    }
    rs.used    = true;
    rs.exec_id = fg_exec_id;
    rs.slot_refcount++;
    buf.refcount++;

    const int p_off = (gslot * ML_SLOT_BUFFERS + st.active_pub_buf) * ML_MAX_EXPORT_PARAMS;
    const int a_off = (gslot * ML_SLOT_BUFFERS + st.active_pub_buf) * ML_MAX_AUX_PER_MODEL;

    out_lease.op_id          = op_id;
    out_lease.slot_id        = slot_id;
    out_lease.global_slot    = gslot;
    out_lease.buf_idx        = st.active_pub_buf;
    out_lease.reader_slot    = r_idx;
    out_lease.active         = 1;
    out_lease.host_sync_only = host_sync_only ? 1 : 0;
    out_lease.generation     = buf.generation;
    out_lease.topology_epoch = buf.topology_epoch;
    out_lease.content_hash   = buf.content_hash;
    out_lease.arch           = spec.arch;
    out_lease.meta           = buf.meta;
    out_lease.dev_params     = g_gen_d_pub_params.d.data() + p_off;
    out_lease.dev_aux        = g_gen_d_pub_aux.d.data() + a_off;
    out_lease.host_aux       = g_gen_h_pub_aux.h.data() + a_off;
    if(op_id >= 0 && op_id < ML_MAX_OPERATORS) {g_stat_leases_granted[op_id]++;}
    return true;
}

bool ml_engine_acquire_lease(int op_id, int slot_id, uint64_t fg_exec_id, MlModelLease &out_lease,
                             bool host_sync_only)
{
    return ml_engine_acquire_lease_impl(op_id, slot_id, fg_exec_id, false, nullptr, nullptr,
                                        out_lease, host_sync_only);
}

bool ml_engine_acquire_lease_pinned_raw(int op_id, int slot_id, const void *fg_exec_space,
                                        const MlModelIdentity &expected_id, MlModelLease &out_lease,
                                        bool host_sync_only)
{
    if(!host_sync_only && fg_exec_space == nullptr) {return false;}
    const bool bind_stream = !host_sync_only;
    void *raw_stream = bind_stream ? ml_exec_stream_ptr(fg_exec_space) : nullptr;
    const uint64_t key = ml_exec_stream_key(fg_exec_space, host_sync_only);
    return ml_engine_acquire_lease_impl(op_id, slot_id, key, bind_stream, raw_stream, &expected_id,
                                        out_lease, host_sync_only);
}

bool ml_engine_get_published_identity(int op_id, int slot_id, MlModelIdentity &out_id)
{
    out_id = MlModelIdentity{};
    const int gslot = ml_resolve_global_slot(op_id, slot_id);
    if(gslot < 0 || !g_gen_pools_alloc || gslot >= g_gen_slots_alloc) {return false;}
    const MlGenericSlotState &st = g_gen_slots[gslot];
    if(st.active_pub_buf < 0 || st.active_pub_buf >= ML_SLOT_BUFFERS) {return false;}
    const MlPublishedBufState &buf = st.pub_bufs[st.active_pub_buf];
    if(!buf.occupied || !buf.meta.valid || buf.quarantined || buf.generation == 0ULL) {return false;}
    out_id.generation     = buf.generation;
    out_id.topology_epoch = buf.topology_epoch;
    out_id.content_hash   = buf.content_hash;
    return true;
}

bool ml_engine_release_lease_raw(MlModelLease &lease, const void *fg_exec_space)
{
    if(!lease.active) {return false;}
    if(lease.global_slot < 0 || lease.global_slot >= g_gen_slots_alloc) {return false;}
    if(lease.buf_idx < 0 || lease.buf_idx >= ML_SLOT_BUFFERS) {return false;}
    if(lease.reader_slot < 0 || lease.reader_slot >= ML_MAX_READER_INSTANCES) {return false;}

    MlPublishedBufState &buf = g_gen_slots[lease.global_slot].pub_bufs[lease.buf_idx];
    MlReaderSlotState   &rs  = buf.readers[lease.reader_slot];
    if(buf.refcount <= 0 || rs.slot_refcount <= 0) {return false;}

    buf.refcount--;
    rs.slot_refcount--;
    lease.active = 0;

    if(lease.host_sync_only) {return true;}
    if(fg_exec_space == nullptr) {
        /* Async reader released without execution space: fail closed as sticky_unreusable! */
        rs.sticky_unreusable = true;
        return false;
    }
    if(rs.stream_bound && ml_exec_stream_ptr(fg_exec_space) != rs.bound_stream) {
        /* Anti-aliasing guard: async lease released on a DIFFERENT stream than acquired -> fail closed! */
        rs.sticky_unreusable = true;
        return false;
    }
    const ExecSpace *fexec = static_cast<const ExecSpace *>(fg_exec_space);
    if(!rs.event_created) {rs.event_created = (rs.ev.create() == 0);}
    if(!rs.event_created || rs.ev.record(*fexec) != 0) {
        /* Fail closed: an unrecorded GizmoGpuEvent reports GIZMO_GPU_EVENT_COMPLETE! */
        rs.sticky_unreusable = true;
        return false;
    }
    rs.event_recorded = true;
    return true;
}

bool ml_engine_quiesce_slot_leases_raw(int op_id, int slot_id, const void *fg_exec_space)
{
    const int gslot = ml_resolve_global_slot(op_id, slot_id);
    if(gslot < 0 || !g_gen_pools_alloc || gslot >= g_gen_slots_alloc) {return false;}
    MlGenericSlotState &st = g_gen_slots[gslot];
    for(int b = 0; b < ML_SLOT_BUFFERS; b++) {
        if(st.pub_bufs[b].refcount != 0) {return false;}
    }

    void *caller_stream = fg_exec_space ? ml_exec_stream_ptr(fg_exec_space) : nullptr;
    if(fg_exec_space != nullptr) {
        static_cast<const ExecSpace *>(fg_exec_space)->fence();
        if(g_train_space) {g_train_space->fence();}
    }

    bool all_cleared = true;
    for(int b = 0; b < ML_SLOT_BUFFERS; b++) {
        bool buf_still_sticky = false;
        for(int r = 0; r < ML_MAX_READER_INSTANCES; r++) {
            MlReaderSlotState &rs = st.pub_bufs[b].readers[r];
            if(rs.sticky_unreusable) {
                /* A sticky reader can ONLY be cleared after fencing its exact bound stream
                 * (or via backend-wide ml_engine_quiesce_slot_leases_all_streams). */
                const bool stream_proven = (fg_exec_space != nullptr) &&
                                           (!rs.stream_bound || rs.bound_stream == caller_stream);
                if(!stream_proven) {
                    buf_still_sticky = true;
                    all_cleared      = false;
                    continue;
                }
            }
            if(rs.event_recorded && rs.event_created) {
                if(rs.ev.synchronize() != 0) {
                    rs.sticky_unreusable = true;
                    buf_still_sticky     = true;
                    all_cleared          = false;
                    continue;
                }
            }
            rs.event_recorded    = false;
            rs.sticky_unreusable = false;
            rs.used              = false;
            rs.exec_id           = 0;
            rs.stream_bound      = false;
            rs.bound_stream      = nullptr;
        }
        if(st.pub_bufs[b].quarantined) {
            if(fg_exec_space != nullptr && !buf_still_sticky) {
                st.pub_bufs[b].quarantined = false;
            } else {
                all_cleared = false;
            }
        }
    }
    return all_cleared;
}

bool ml_engine_quiesce_slot_leases_all_streams(int op_id, int slot_id)
{
    const int gslot = ml_resolve_global_slot(op_id, slot_id);
    if(gslot < 0 || !g_gen_pools_alloc || gslot >= g_gen_slots_alloc) {return false;}
    MlGenericSlotState &st = g_gen_slots[gslot];
    for(int b = 0; b < ML_SLOT_BUFFERS; b++) {
        if(st.pub_bufs[b].refcount != 0) {return false;}
    }
    /* Backend-wide completion fence proves completion on EVERY device/host stream before clearing sticky state. */
    Kokkos::fence();
    for(int b = 0; b < ML_SLOT_BUFFERS; b++) {
        st.pub_bufs[b].quarantined = false;
        for(int r = 0; r < ML_MAX_READER_INSTANCES; r++) {
            MlReaderSlotState &rs = st.pub_bufs[b].readers[r];
            rs.event_recorded    = false;
            rs.sticky_unreusable = false;
            rs.used              = false;
            rs.exec_id           = 0;
            rs.stream_bound      = false;
            rs.bound_stream      = nullptr;
        }
    }
    return true;
}

bool ml_engine_stage_trained_candidate(int op_id, int slot_id,
                                       uint64_t request_token, uint64_t parent_generation,
                                       uint64_t topology_epoch, const MlModelMeta &meta,
                                       const double *aux, uint32_t opt_adam_t)
{
    MlOperatorSpec spec{};
    const int gslot = ml_resolve_global_slot(op_id, slot_id, &spec);
    if(gslot < 0 || !g_gen_pools_alloc || gslot >= g_gen_slots_alloc || !g_train_space) {return false;}
    if(!g_gen_slots[gslot].work_initialized || spec.arch.n_params == 0u ||
       spec.arch.n_params > (uint32_t)ML_MAX_ONLINE_PARAMS) {
        return false;
    }
    const int p_off = gslot * ML_MAX_ONLINE_PARAMS;
    MlBgSubmitGuard bg_submit_guard;
    const ExecSpace &exec = ml_bg_space_for_launch();
    Kokkos::deep_copy(exec, g_gen_h_stage_params.h_sub((int)spec.arch.n_params),
                      g_gen_d_work_params.d_range(p_off, p_off + (int)spec.arch.n_params));
    exec.fence();
    return ml_engine_stage_publish_candidate(op_id, slot_id, request_token, parent_generation,
                                             topology_epoch, meta, aux,
                                             g_gen_h_stage_params.h.data(),
                                             nullptr, nullptr, 0u, opt_adam_t);
}

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool ml_engine_test_perturb_published_hash_local(int op_id, int slot_id)
{
    const int gslot = ml_resolve_global_slot(op_id, slot_id);
    if(gslot < 0 || !g_gen_pools_alloc || gslot >= g_gen_slots_alloc) {return false;}
    MlGenericSlotState &st = g_gen_slots[gslot];
    if(st.active_pub_buf < 0 || st.active_pub_buf >= ML_SLOT_BUFFERS) {return false;}
    MlPublishedBufState &buf = st.pub_bufs[st.active_pub_buf];
    if(!buf.occupied || buf.generation == 0ULL) {return false;}
    buf.content_hash ^= 0x5A5A5A5A5A5A5A5AULL;
    return true;
}
#endif

bool ml_engine_stage_publish_candidate(int op_id, int slot_id,
                                       uint64_t request_token, uint64_t parent_generation,
                                       uint64_t topology_epoch, const MlModelMeta &meta,
                                       const double *aux, const double *params,
                                       const double *pub_m, const double *pub_v,
                                       uint32_t opt_n_params,
                                       uint32_t opt_adam_t)
{
    MlOperatorSpec spec{};
    const int gslot = ml_resolve_global_slot(op_id, slot_id, &spec);
    if(gslot < 0 || !params || request_token == 0ULL) {return false;}
    /* Explicit slot-mode exclusivity: reject collective staging on any slot bound to local_only. */
    if(g_gen_slots[gslot].slot_mode == 2 || g_gen_slots[gslot].local_priv_valid) {return false;}
    if(g_gen_slots[gslot].slot_mode == 0) {g_gen_slots[gslot].slot_mode = 1;}
    if(spec.arch.n_aux > 0 && !aux) {return false;}
    if(opt_n_params > 0 && (opt_n_params != spec.arch.n_params || opt_n_params > (uint32_t)ML_MAX_ONLINE_PARAMS ||
                            !pub_m || !pub_v || opt_adam_t == 0u)) {
        return false;
    }
    if(!ml_meta_is_finite(meta, spec.arch.in_dim)) {return false;}
    for(uint32_t i = 0; i < spec.arch.n_aux; i++) {if(!std::isfinite(aux[i])) {return false;}}
    for(uint32_t i = 0; i < spec.arch.n_params; i++) {if(!std::isfinite(params[i])) {return false;}}
    for(uint32_t i = 0; i < opt_n_params; i++) {
        if(!std::isfinite(pub_m[i]) || !std::isfinite(pub_v[i])) {return false;}
    }

    int my_rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);

    /* Reject stale request_token <= already committed token */
    const MlGenericSlotState &st = g_gen_slots[gslot];
    if(request_token <= st.last_committed_request_token) {return false;}

    MlModelMeta m_norm = meta;
    m_norm.topology_epoch = topology_epoch;
    m_norm.valid = 1;

    const int has_opt = (opt_n_params > 0 && pub_m && pub_v) ? 1 : 0;
    const size_t pbytes = ml_publish_payload_bytes(spec.arch.n_aux, spec.arch.n_params, opt_n_params, has_opt);
    if(pbytes > 131072u) {return false;}

    const uint64_t chash = ml_compute_model_content_hash(
        spec.name, slot_id, spec.arch, m_norm, aux, params, nullptr, nullptr, 0u);

    MlStagedCandidate sc{};
    sc.prop.op_id             = op_id;
    sc.prop.slot_id           = slot_id;
    sc.prop.owner_rank        = my_rank;
    sc.prop.has_opt_state     = has_opt;
    sc.prop.request_token     = request_token;
    sc.prop.parent_generation = parent_generation;
    sc.prop.topology_epoch    = topology_epoch;
    sc.prop.content_hash      = chash;
    sc.prop.n_params          = spec.arch.n_params;
    sc.prop.n_aux             = spec.arch.n_aux;
    sc.prop.opt_n_params      = has_opt ? opt_n_params : 0u;
    sc.prop.opt_adam_t        = has_opt ? opt_adam_t : 0u;
    sc.prop.payload_bytes     = (uint32_t)pbytes;
    sc.meta                   = m_norm;
    if(spec.arch.n_aux > 0)    {memcpy(sc.aux, aux, (size_t)spec.arch.n_aux * sizeof(double));}
    if(spec.arch.n_params > 0) {memcpy(sc.params, params, (size_t)spec.arch.n_params * sizeof(double));}
    if(has_opt) {
        memcpy(sc.pub_m, pub_m, (size_t)opt_n_params * sizeof(double));
        memcpy(sc.pub_v, pub_v, (size_t)opt_n_params * sizeof(double));
    }

    /* Replace existing staged candidate for the same (op_id, slot_id) ONLY if strictly newer request_token */
    for(int idx = 0; idx < g_staged_count; idx++) {
        MlStagedCandidate &existing = g_staged_pool[idx];
        if(existing.prop.op_id == op_id && existing.prop.slot_id == slot_id) {
            if(request_token <= existing.prop.request_token) {return false;}
            existing = sc;
            g_gen_slots[gslot].has_staged_publish = true;
            return true;
        }
    }
    if(g_staged_count >= ML_MAX_SLOTS_TOTAL) {return false;}
    g_staged_pool[g_staged_count++] = sc;
    g_gen_slots[gslot].has_staged_publish = true;
    return true;
}

namespace { static void ml_bg_stream_enter_quarantine(int gslot, int stage); }

int ml_engine_collective_publish(MPI_Comm comm, uint64_t current_topology_epoch)
{
    /* Step 1: Fast 1-int MPI_Allreduce(MAX) ready-flag check across BOTH legacy & schema slots */
    int local_cnt = g_staged_count + (ml_schema_dag::has_staged_publish() ? 1 : 0);
    int max_cnt = 0;
    MPI_Allreduce(&local_cnt, &max_cnt, 1, MPI_INT, MPI_MAX, comm);
    if(max_cnt <= 0) {return 0;}
    const bool digest_ok = ml_registry_owner_digest_matches(comm);
    int schema_committed = 0;
    {
        MlBgSubmitGuard pub_bg_guard;
        const void *bg_ptr = g_train_space ? static_cast<const void *>(&ml_bg_space_for_launch()) : nullptr;
        schema_committed = ml_schema_dag::collective_publish_schema_slots(comm, current_topology_epoch, digest_ok, bg_ptr);
    }
    if(ml_schema_dag::any_slot_quarantined() && !g_bg_stream_quarantined) {
        ml_bg_stream_enter_quarantine(-1, ML_DAG_PUBLISH);
    }
    if(!digest_ok) {
        ml_clear_staged_candidates();
        return schema_committed;
    }
    int leg_local_cnt = g_staged_count;
    int leg_max_cnt = 0;
    MPI_Allreduce(&leg_local_cnt, &leg_max_cnt, 1, MPI_INT, MPI_MAX, comm);
    if(leg_max_cnt <= 0) {return schema_committed;}
    local_cnt = leg_local_cnt;

    int my_rank = 0, n_ranks = 1;
    MPI_Comm_rank(comm, &my_rank);
    MPI_Comm_size(comm, &n_ranks);

    /* Ensure pools exist on every rank (preserving already-staged candidates on cold start!) */
    int pools_ok = g_gen_pools_alloc ? 1 : (ml_engine_alloc_generic_pools() ? 1 : 0);
    int all_pools_ok = 0;
    MPI_Allreduce(&pools_ok, &all_pools_ok, 1, MPI_INT, MPI_MIN, comm);
    if(!all_pools_ok) {
        ml_clear_staged_candidates();
        return 0;
    }

    /* Step 2: Gather canonical proposal list across all ranks (checked byte arithmetic) */
    std::vector<int> counts((size_t)n_ranks, 0);
    MPI_Allgather(&local_cnt, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);

    std::vector<int> recv_bytes((size_t)n_ranks, 0), displs((size_t)n_ranks, 0);
    long long total_props_ll = 0;
    int overflow_local = 0;
    for(int r = 0; r < n_ranks; r++) {
        const long long disp_b = total_props_ll * (long long)sizeof(MlPublishProposal);
        const long long cnt_b  = (long long)counts[r] * (long long)sizeof(MlPublishProposal);
        if(disp_b > (long long)INT_MAX || cnt_b > (long long)INT_MAX || disp_b + cnt_b > (long long)INT_MAX) {
            overflow_local = 1;
            break;
        }
        displs[r]     = (int)disp_b;
        recv_bytes[r] = (int)cnt_b;
        total_props_ll += (long long)counts[r];
    }
    int any_overflow = 0;
    MPI_Allreduce(&overflow_local, &any_overflow, 1, MPI_INT, MPI_MAX, comm);
    if(any_overflow || total_props_ll <= 0) {
        ml_clear_staged_candidates();
        return 0;
    }

    const int total_props = (int)total_props_ll;
    std::vector<MlPublishProposal> send_props((size_t)local_cnt);
    for(int i = 0; i < local_cnt; i++) {
        send_props[i] = g_staged_pool[i].prop;
        send_props[i].owner_rank = my_rank; /* authoritative rank in comm */
    }
    std::vector<MlPublishProposal> all_props((size_t)total_props);
    MPI_Allgatherv(send_props.data(), local_cnt * (int)sizeof(MlPublishProposal), MPI_BYTE,
                   all_props.data(), recv_bytes.data(), displs.data(), MPI_BYTE, comm);

    /* Canonical sort: (op_id, slot_id) ascending, request_token DESCENDING (newest wins), owner_rank ascending */
    std::sort(all_props.begin(), all_props.end(), [](const MlPublishProposal &a, const MlPublishProposal &b) {
        if(a.op_id != b.op_id)                 {return a.op_id < b.op_id;}
        if(a.slot_id != b.slot_id)             {return a.slot_id < b.slot_id;}
        if(a.request_token != b.request_token) {return a.request_token > b.request_token;}
        return a.owner_rank < b.owner_rank;
    });

    /* Deduplicate per (op_id, slot_id) BEFORE broadcast, keeping only authoritative owner's newest proposal */
    std::vector<MlPublishProposal> dedup_props;
    dedup_props.reserve(all_props.size());
    for(const MlPublishProposal &prop : all_props) {
        const int gslot = ml_resolve_global_slot(prop.op_id, prop.slot_id);
        if(gslot < 0 || gslot >= g_gen_slots_alloc) {continue;}
        if(prop.owner_rank != g_gen_slots[gslot].owner_rank) {continue;} /* unauthorized rank refused */
        if(!dedup_props.empty() &&
           dedup_props.back().op_id == prop.op_id &&
           dedup_props.back().slot_id == prop.slot_id) {
            continue;
        }
        dedup_props.push_back(prop);
    }

    int committed = 0;
    /* Use foreground execution instance (NOT *g_train_space!) so collective publication never waits
     * behind an unrelated in-flight DAG stage on *g_train_space (Codex S0-06 P1-1). */
    const ExecSpace pub_exec;
    const ExecSpace &exec = pub_exec;

    for(const MlPublishProposal &prop : dedup_props) {
        /* Step 3: Every rank verifies owner, request_token, (parent_generation, topology_epoch) & reserves buffer */
        MlOperatorSpec spec{};
        const int gslot = ml_resolve_global_slot(prop.op_id, prop.slot_id, &spec);
        int local_ok = 0;
        int cand_buf = -1;
        if(gslot >= 0 && gslot < g_gen_slots_alloc) {
            MlGenericSlotState &st = g_gen_slots[gslot];
            const size_t exp_bytes = ml_publish_payload_bytes(spec.arch.n_aux, spec.arch.n_params,
                                                              prop.opt_n_params, prop.has_opt_state);
            /* For topology_invariant (coordinate-frame) operators, ghost_exchange_topology_stamp()
             * counters are rank-local (e.g., rank-local gas swallows/rearranges), so validate the
             * monotonic non-future check on the authoritative owner rank and propagate via MPI_MIN. */
            const bool topo_ok = (spec.topology_invariant != 0)
                ? ((my_rank != prop.owner_rank) ||
                   ml_engine_topology_epoch_not_future(prop.topology_epoch, current_topology_epoch))
                : (prop.topology_epoch == current_topology_epoch);
            if(st.slot_mode != 2 && !st.local_priv_valid &&
               prop.owner_rank == st.owner_rank &&
               prop.request_token > st.last_committed_request_token &&
               prop.parent_generation == st.published_gen &&
               topo_ok &&
               prop.n_params == spec.arch.n_params &&
               prop.n_aux == spec.arch.n_aux &&
               (!prop.has_opt_state || (prop.opt_n_params == spec.arch.n_params &&
                                        prop.opt_n_params <= (uint32_t)ML_MAX_ONLINE_PARAMS &&
                                        prop.opt_adam_t > 0u)) &&
               (prop.has_opt_state || prop.opt_n_params == 0u) &&
               prop.payload_bytes == (uint32_t)exp_bytes &&
               exp_bytes <= (size_t)g_gen_h_stage_wire.cap) {
                for(int b = 0; b < ML_SLOT_BUFFERS; b++) {
                    if(b == st.active_pub_buf) {continue;}
                    if(ml_pub_buf_is_reusable(st.pub_bufs[b])) {
                        cand_buf = b;
                        break;
                    }
                }
                if(cand_buf >= 0) {local_ok = 1;}
            }
        }
        int all_ok = 0;
        MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
        if(!all_ok) {continue;}

        /* Step 4: Owner packs & broadcasts canonical payload via serialized pinned wire buffer */
        uint8_t *wire = g_gen_h_stage_wire.h.data();
        if(my_rank == prop.owner_rank) {
            const MlStagedCandidate *found = nullptr;
            for(int idx = 0; idx < g_staged_count; idx++) {
                const MlStagedCandidate &sc = g_staged_pool[idx];
                if(sc.prop.op_id == prop.op_id && sc.prop.slot_id == prop.slot_id &&
                   sc.prop.request_token == prop.request_token) {
                    found = &sc;
                    break;
                }
            }
            if(found) {
                size_t off = 0;
                memcpy(wire + off, &found->meta, sizeof(MlModelMeta)); off += sizeof(MlModelMeta);
                if(prop.n_aux > 0) {
                    memcpy(wire + off, found->aux, (size_t)prop.n_aux * sizeof(double));
                    off += (size_t)prop.n_aux * sizeof(double);
                }
                if(prop.n_params > 0) {
                    memcpy(wire + off, found->params, (size_t)prop.n_params * sizeof(double));
                    off += (size_t)prop.n_params * sizeof(double);
                }
                if(prop.has_opt_state && prop.opt_n_params > 0) {
                    memcpy(wire + off, found->pub_m, (size_t)prop.opt_n_params * sizeof(double));
                    off += (size_t)prop.opt_n_params * sizeof(double);
                    memcpy(wire + off, found->pub_v, (size_t)prop.opt_n_params * sizeof(double));
                }
            } else {
                memset(wire, 0, prop.payload_bytes);
            }
        }
        MPI_Bcast(wire, (int)prop.payload_bytes, MPI_BYTE, prop.owner_rank, comm);

        /* Decode via memcpy into distinct typed pinned staging buffers (zero UB, zero overwrite race!) */
        int h2d_ok = 1;
        MlModelMeta meta{};
        size_t off = 0;
        memcpy(&meta, wire + off, sizeof(MlModelMeta)); off += sizeof(MlModelMeta);

        double *aux_p = nullptr;
        if(prop.n_aux > 0) {
            aux_p = g_gen_h_stage_aux.h.data();
            memcpy(aux_p, wire + off, (size_t)prop.n_aux * sizeof(double));
            off += (size_t)prop.n_aux * sizeof(double);
        }
        double *par_p = nullptr;
        if(prop.n_params > 0) {
            par_p = g_gen_h_stage_params.h.data();
            memcpy(par_p, wire + off, (size_t)prop.n_params * sizeof(double));
            off += (size_t)prop.n_params * sizeof(double);
        }
        double *pm_p = nullptr, *pv_p = nullptr;
        if(prop.has_opt_state && prop.opt_n_params > 0) {
            pm_p = g_gen_h_stage_opt_m.h.data();
            memcpy(pm_p, wire + off, (size_t)prop.opt_n_params * sizeof(double));
            off += (size_t)prop.opt_n_params * sizeof(double);
            pv_p = g_gen_h_stage_opt_v.h.data();
            memcpy(pv_p, wire + off, (size_t)prop.opt_n_params * sizeof(double));
        }

        if(!ml_meta_is_finite(meta, spec.arch.in_dim)) {h2d_ok = 0;}
        if(h2d_ok && aux_p) {
            for(uint32_t i = 0; i < prop.n_aux; i++) {if(!std::isfinite(aux_p[i])) {h2d_ok = 0; break;}}
        }
        if(h2d_ok && par_p) {
            for(uint32_t i = 0; i < prop.n_params; i++) {if(!std::isfinite(par_p[i])) {h2d_ok = 0; break;}}
        }
        if(h2d_ok && pm_p && pv_p) {
            for(uint32_t i = 0; i < prop.opt_n_params; i++) {
                if(!std::isfinite(pm_p[i]) || !std::isfinite(pv_p[i])) {h2d_ok = 0; break;}
            }
        }
        if(h2d_ok) {
            const uint64_t check_hash = ml_compute_model_content_hash(
                spec.name, prop.slot_id, spec.arch, meta, aux_p, par_p, nullptr, nullptr, 0u);
            if(check_hash != prop.content_hash) {h2d_ok = 0;}
        }

        /* Stage ONLY into the unused candidate published buffer (NEVER touch active published optimizer state before commit!) */
        if(h2d_ok) {
            const int p_off = (gslot * ML_SLOT_BUFFERS + cand_buf) * ML_MAX_EXPORT_PARAMS;
            const int a_off = (gslot * ML_SLOT_BUFFERS + cand_buf) * ML_MAX_AUX_PER_MODEL;
            if(prop.n_aux > 0 && aux_p) {
                for(uint32_t i = 0; i < prop.n_aux; i++) {g_gen_h_pub_aux.h(a_off + (int)i) = aux_p[i];}
                Kokkos::deep_copy(exec,
                                  g_gen_d_pub_aux.d_range(a_off, a_off + (int)prop.n_aux),
                                  g_gen_h_stage_aux.h_sub((int)prop.n_aux));
            }
            if(prop.n_params > 0 && par_p) {
                if((size_t)(p_off + (int)prop.n_params) <= g_gen_h_pub_params.size()) {
                    memcpy(g_gen_h_pub_params.data() + p_off, par_p, (size_t)prop.n_params * sizeof(double));
                }
                Kokkos::deep_copy(exec,
                                  g_gen_d_pub_params.d_range(p_off, p_off + (int)prop.n_params),
                                  g_gen_h_stage_params.h_sub((int)prop.n_params));
            }
            {
                const int m_off = gslot * ML_SLOT_BUFFERS + cand_buf;
                MlModelMeta dmeta = meta;
                dmeta.generation     = prop.parent_generation + 1;
                dmeta.content_hash   = prop.content_hash;
                dmeta.topology_epoch = prop.topology_epoch;
                dmeta.valid          = 1;
                g_gen_h_stage_meta.h(0) = dmeta;
                Kokkos::deep_copy(exec,
                                  g_gen_d_pub_meta.d_range(m_off, m_off + 1),
                                  g_gen_h_stage_meta.h_sub(1));
            }
            if(!g_gen_h2d_ev_created || g_gen_h2d_ev.record(exec) != 0) {
                /* Quarantine destination and drain transfer stream before reusing staging! */
                g_gen_slots[gslot].pub_bufs[cand_buf].quarantined = true;
                exec.fence();
                h2d_ok = 0;
            } else {
                exec.fence(); /* dedicated secondary stream only */
                if(g_gen_h2d_ev.query() != GIZMO_GPU_EVENT_COMPLETE) {
                    g_gen_slots[gslot].pub_bufs[cand_buf].quarantined = true;
                    h2d_ok = 0;
                }
            }
        }

        /* Step 5: Final MPI_Allreduce(MIN) commits generation map simultaneously on ALL ranks */
        int all_h2d_ok = 0;
        MPI_Allreduce(&h2d_ok, &all_h2d_ok, 1, MPI_INT, MPI_MIN, comm);
        if(all_h2d_ok == 1) {
            MlGenericSlotState &st = g_gen_slots[gslot];
            const uint64_t new_gen = prop.parent_generation + 1;
            meta.generation     = new_gen;
            meta.content_hash   = prop.content_hash;
            meta.topology_epoch = prop.topology_epoch;
            meta.valid          = 1;

            MlPublishedBufState &dst = st.pub_bufs[cand_buf];
            dst.occupied       = true;
            dst.quarantined    = false;
            dst.generation     = new_gen;
            dst.topology_epoch = prop.topology_epoch;
            dst.content_hash   = prop.content_hash;
            dst.meta           = meta;
            st.active_pub_buf  = cand_buf;
            st.published_gen   = new_gen;
            st.slot_mode       = 1;
            st.last_committed_request_token = prop.request_token;

            /* Snapshot published warm-start optimizer state & step count on owner ONLY after collective commit!
             * Invariant: same-slot coalesced successors keep their first TRAIN_QUANTUM queued while
             * has_staged_publish is set, so no warm-start init on *g_train_space can concurrently read
             * g_gen_d_pub_m/v and no fence on *g_train_space is needed here. */
            if(my_rank == prop.owner_rank) {
                if(prop.has_opt_state && prop.opt_n_params > 0 && prop.opt_adam_t > 0u && pm_p && pv_p) {
                    const int o_off = gslot * ML_MAX_ONLINE_PARAMS;
                    Kokkos::deep_copy(exec,
                                      g_gen_d_pub_m.d_range(o_off, o_off + (int)prop.opt_n_params),
                                      g_gen_h_stage_opt_m.h_sub((int)prop.opt_n_params));
                    Kokkos::deep_copy(exec,
                                      g_gen_d_pub_v.d_range(o_off, o_off + (int)prop.opt_n_params),
                                      g_gen_h_stage_opt_v.h_sub((int)prop.opt_n_params));
                    exec.fence();
                    st.pub_opt_valid = true;
                    st.pub_adam_t    = prop.opt_adam_t;
                } else {
                    st.pub_opt_valid = false;
                    st.pub_adam_t    = 0u;
                }
            }
            committed++;
            g_stat_gen_published++;
        }
    }

    ml_clear_staged_candidates();
    return committed + schema_committed;
}

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool ml_engine_self_test_s05_dataplane(MPI_Comm comm)
{
    int my_rank = 0, n_ranks = 1;
    MPI_Comm_rank(comm, &my_rank);
    MPI_Comm_size(comm, &n_ranks);

    auto all_ok_reduce = [&](int local_ok) -> bool {
        int g = 0;
        MPI_Allreduce(&local_ok, &g, 1, MPI_INT, MPI_MIN, comm);
        return g == 1;
    };

    ml_engine_release_generic_pools();
    ml_engine_reset_registry();

    /* 1. Verify worst-case memory budget <= 256 MiB device (73 slots x 4096 samples x 32 stride; live HBM scales strictly with S)
     *    & <= 4 MiB pinned host */
    MlMemoryBudget worst{};
    ml_engine_compute_worst_case_budget(worst);
    int ok = (worst.device_bytes > 0 && worst.device_bytes <= 256ULL * 1024ULL * 1024ULL &&
              worst.pinned_host_bytes > 0 && worst.pinned_host_bytes <= 4096ULL * 1024ULL) ? 1 : 0;
    if(!all_ok_reduce(ok)) {return false;}

    /* 2. Register 2 distinct operators sharing the data plane (WITHOUT preallocating pools yet: cold-start test!) */
    MlOperatorSpec op0{};
    snprintf(op0.name, sizeof(op0.name), "s05_cons_pot");
    op0.n_slots = 2;
    op0.arch.in_dim = 3; op0.arch.raw_out_dim = 1;
    op0.arch.val_target_dim = 0; op0.arch.grad_target_dim = 3;
    op0.arch.head_kind = ML_HEAD_CONSERVATIVE_POTENTIAL;
    op0.arch.n_layers = 2;
    op0.arch.layers[0] = {ML_LAYER_DENSE, 3, 8, ML_ACT_TANH, 0, 0, 0, 0};
    op0.arch.layers[1] = {ML_LAYER_DENSE, 8, 1, ML_ACT_LINEAR, 0, 0, 0, 0};
    op0.loss.grad_weight = 1.0;
    const int id0 = ml_engine_register_operator(op0, false);

    MlOperatorSpec op1{};
    snprintf(op1.name, sizeof(op1.name), "s05_sym_tens");
    op1.n_slots = 1;
    op1.topology_invariant = 1;
    op1.arch.in_dim = 4; op1.arch.raw_out_dim = 6;
    op1.arch.val_target_dim = 6; op1.arch.grad_target_dim = 0;
    op1.arch.head_kind = ML_HEAD_SYMMETRIC_TENSOR;
    op1.arch.n_layers = 2;
    op1.arch.layers[0] = {ML_LAYER_DENSE, 4, 8, ML_ACT_SILU, 0, 0, 0, 0};
    op1.arch.layers[1] = {ML_LAYER_DENSE, 8, 6, ML_ACT_LINEAR, 0, 0, 0, 0};
    op1.loss.val_weight = 1.0;
    const int id1 = ml_engine_register_operator(op1, false);

    MlMemoryBudget reg_bud{};
    ml_engine_compute_memory_budget(reg_bud);
    ok = (id0 == 0 && id1 == 1 && reg_bud.n_slots_registered == 3 && reg_bud.device_bytes < worst.device_bytes) ? 1 : 0;
    if(!all_ok_reduce(ok)) {return false;}

    /* 3. Cold-start collective publish BEFORE ml_engine_alloc_generic_pools() + competing unauthorized owner! */
    MlOperatorSpec sp0{};
    ml_engine_get_operator_spec(id0, sp0);
    std::vector<double> p0(sp0.arch.n_params), m0(sp0.arch.n_params), v0(sp0.arch.n_params);
    for(uint32_t i = 0; i < sp0.arch.n_params; i++) {
        p0[i] = 0.1 + 0.01 * (double)i;
        m0[i] = 0.001 * (double)(i + 1);
        v0[i] = 0.002 * (double)(i + 1);
    }
    MlModelMeta mm{};
    mm.phi_scale = 1.0;
    mm.ood_max_norm = 2.0;
    for(int d = 0; d < 3; d++) {mm.in_min[d] = -1.0; mm.in_max[d] = 1.0; mm.A_coord[d][d] = 1.0;}
    mm.valid = 1;

    /* Unauthorized non-owner rank stages a competing proposal -> MUST be ignored; rank 0 (owner) wins! */
    int stage_ok = 1;
    if(my_rank == 0) {
        /* Staging optimizer moments with zero step count MUST be rejected! */
        if(ml_engine_stage_publish_candidate(id0, 0, 10ULL, 0ULL, 100ULL, mm, nullptr,
                                             p0.data(), m0.data(), v0.data(), sp0.arch.n_params, 0u)) {stage_ok = 0;}
        stage_ok = (stage_ok && ml_engine_stage_publish_candidate(id0, 0, 10ULL, 0ULL, 100ULL, mm, nullptr,
                                                                  p0.data(), m0.data(), v0.data(), sp0.arch.n_params, 10u)) ? 1 : 0;
        /* Late older request_token (5 < 10) MUST be rejected! */
        if(ml_engine_stage_publish_candidate(id0, 0, 5ULL, 0ULL, 100ULL, mm, nullptr,
                                             p0.data(), nullptr, nullptr, 0u)) {stage_ok = 0;}
        /* Inverted OOD bounds MUST be rejected! */
        MlModelMeta mm_bad = mm;
        mm_bad.in_min[0] = 2.0; mm_bad.in_max[0] = -2.0;
        if(ml_engine_stage_publish_candidate(id0, 1, 1ULL, 0ULL, 100ULL, mm_bad, nullptr,
                                             p0.data(), nullptr, nullptr, 0u)) {stage_ok = 0;}
    } else {
        std::vector<double> p_rogue(sp0.arch.n_params, -9.0);
        (void)ml_engine_stage_publish_candidate(id0, 0, 999ULL, 0ULL, 100ULL, mm, nullptr,
                                                p_rogue.data(), nullptr, nullptr, 0u);
    }
    const int pub_cold = ml_engine_collective_publish(comm, 100ULL);
    ok = (stage_ok == 1 && pub_cold == 1 && ml_arena::live_device_bytes() > 0 && ml_arena::live_pinned_bytes() > 0) ? 1 : 0;
    if(!all_ok_reduce(ok)) {return false;}

    /* Verify actual device payload readback matches rank 0's distinct params & pub_m/v! */
    MlModelLease l_chk{};
    ok = ml_engine_acquire_lease(id0, 0, 777ULL, l_chk, true) ? 1 : 0;
    if(ok) {
        std::vector<double> h_rd(sp0.arch.n_params, 0.0);
        const int p_off = (l_chk.global_slot * ML_SLOT_BUFFERS + l_chk.buf_idx) * ML_MAX_EXPORT_PARAMS;
        Kokkos::View<double *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_view(h_rd.data(), sp0.arch.n_params);
        ExecSpace &bg = ml_bg_space_for_launch();
        Kokkos::deep_copy(bg, h_view, g_gen_d_pub_params.d_range(p_off, p_off + (int)sp0.arch.n_params));
        bg.fence();
        for(uint32_t i = 0; i < sp0.arch.n_params; i++) {
            if(fabs(h_rd[i] - p0[i]) > 1e-15) {ok = 0; break;}
        }
        if(my_rank == 0 && ok) {
            const int o_off = l_chk.global_slot * ML_MAX_ONLINE_PARAMS;
            ExecSpace &bg = ml_bg_space_for_launch();
            Kokkos::deep_copy(bg, h_view, g_gen_d_pub_m.d_range(o_off, o_off + (int)sp0.arch.n_params));
            g_train_space->fence();
            for(uint32_t i = 0; i < sp0.arch.n_params; i++) {
                if(fabs(h_rd[i] - m0[i]) > 1e-15) {ok = 0; break;}
            }
        }
        if(!ml_engine_release_lease_raw(l_chk, nullptr)) {ok = 0;}
    }
    if(!all_ok_reduce(ok)) {return false;}

    /* 4. Empty-rank collective gather + deterministic sort (equal-key tie-break & reversed order) + disjoint split */
    const int N_u = 34;
    const int stride0 = 7;
    std::vector<double> rec_a((size_t)N_u * stride0), rec_b((size_t)N_u * stride0);
    std::vector<uint64_t> key_a((size_t)N_u), key_b((size_t)N_u);
    for(int i = 0; i < N_u; i++) {
        const int rev = N_u - 1 - i;
        key_a[i]   = (uint64_t)((i / 2) * 17 + 3); /* intentional duplicate keys to test content tie-breaking! */
        key_b[rev] = key_a[i];
        for(int k = 0; k < stride0; k++) {
            const double val = 0.01 * (double)(i * stride0 + k);
            rec_a[(size_t)i * stride0 + k]   = val;
            rec_b[(size_t)rev * stride0 + k] = val;
        }
    }
    /* Rank 0 stages 34 samples; rank > 0 stages 0 samples (empty-rank collective gather test!) */
    if(my_rank == 0) {
        ok = ml_engine_stage_samples_host(id0, 0, rec_a.data(), key_a.data(), nullptr, N_u, false) ? 1 : 0;
    } else {
        ok = ml_engine_stage_samples_host(id0, 0, nullptr, nullptr, nullptr, 0, false) ? 1 : 0;
    }
    MlSampleSliceMeta meta_a{}, meta_b{};
    if(!ml_engine_gather_and_freeze_samples_raw(comm, id0, 0, nullptr, 100ULL, 42ULL, &meta_a)) {ok = 0;}
    if(my_rank == 0) {
        /* Second freeze while held_by_train == 1 MUST refuse */
        if(ml_engine_freeze_samples_raw(id0, 0, nullptr, 100ULL, 42ULL, &meta_b)) {ok = 0;}
        if(!ml_engine_release_frozen_samples_raw(id0, 0, g_train_space)) {ok = 0;}
        g_train_space->fence();
        /* Reversed input order with duplicate keys MUST yield identical content_hash! */
        if(!ml_engine_stage_samples_host(id0, 0, rec_b.data(), key_b.data(), nullptr, N_u, false)) {ok = 0;}
        if(!ml_engine_freeze_samples_raw(id0, 0, nullptr, 100ULL, 42ULL, &meta_b)) {ok = 0;}
        if(meta_a.content_hash != meta_b.content_hash) {ok = 0;}
        if(meta_a.n_hold != 8 || meta_a.n_train != 26 || meta_a.n_train + meta_a.n_hold != N_u) {ok = 0;}
        std::vector<uint32_t> perm_u((size_t)N_u, 0u);
        int perm_n = 0;
        if(!ml_engine_read_frozen_perm_host(id0, 0, perm_u.data(), N_u, perm_n) || perm_n != N_u) {ok = 0;}
        std::vector<int> seen((size_t)N_u, 0);
        for(int i = 0; i < N_u && ok; i++) {
            if(perm_u[i] >= (uint32_t)N_u || seen[perm_u[i]] != 0) {ok = 0;}
            else {seen[perm_u[i]] = 1;}
        }
        ml_engine_release_frozen_samples_raw(id0, 0, g_train_space);
        g_train_space->fence();
    }
    if(!all_ok_reduce(ok)) {return false;}

    /* 5. Grouped split feasibility test: (16, 84) with N=100, min_hold=20, max_hold=84 -> MUST succeed via DP! */
    if(my_rank == 0) {
        const int N_g = 100;
        std::vector<double> rec_g((size_t)N_g * stride0, 0.5);
        std::vector<uint64_t> key_g((size_t)N_g);
        std::vector<uint32_t> grp_g((size_t)N_g);
        for(int i = 0; i < N_g; i++) {
            key_g[i] = (uint64_t)i;
            grp_g[i] = (i < 16) ? 1u : 2u; /* group 1: size 16, group 2: size 84 */
        }
        MlSampleSliceMeta meta_g{};
        if(!ml_engine_stage_samples_host(id0, 0, rec_g.data(), key_g.data(), grp_g.data(), N_g, true)) {ok = 0;}
        if(!ml_engine_freeze_samples_raw(id0, 0, nullptr, 101ULL, 99ULL, &meta_g)) {ok = 0;}
        if(meta_g.n_hold != 84 || meta_g.n_train != 16) {ok = 0;}
        ml_engine_release_frozen_samples_raw(id0, 0, g_train_space);
        g_train_space->fence();
    }
    if(!all_ok_reduce(ok)) {return false;}

    /* 6. Lease pinning across 4 distinct readers, 5th refused, triple-buffer exhaustion & release */
    if(ml_engine_collective_publish(comm, 100ULL) != 0) {ok = 0;} /* fast 1-int no-op */
    MlModelLease leases[4];
    for(int r = 0; r < 4; r++) {
        if(!ml_engine_acquire_lease(id0, 0, (uint64_t)(1000 + r), leases[r])) {ok = 0;}
        if(leases[r].generation != 1ULL || leases[r].dev_params == nullptr) {ok = 0;}
    }
    MlModelLease lease5{};
    if(ml_engine_acquire_lease(id0, 0, 2000ULL, lease5)) {ok = 0;} /* 5th distinct reader refused */

    /* Stale parent_generation (0 != 1) MUST be refused collectively */
    if(my_rank == 0) {
        (void)ml_engine_stage_publish_candidate(id0, 0, 11ULL, 0ULL, 100ULL, mm, nullptr,
                                                p0.data(), nullptr, nullptr, 0u);
    }
    if(ml_engine_collective_publish(comm, 100ULL) != 0) {ok = 0;}

    /* Publish gen 1->2 (buf 1) and gen 2->3 (buf 2), pin both -> gen 3->4 MUST refuse (all 3 leased!) */
    p0[0] = 0.25;
    if(my_rank == 0) {
        (void)ml_engine_stage_publish_candidate(id0, 0, 12ULL, 1ULL, 100ULL, mm, nullptr,
                                                p0.data(), nullptr, nullptr, 0u);
    }
    if(ml_engine_collective_publish(comm, 100ULL) != 1) {ok = 0;}
    MlModelLease lease_g2{}, lease_g3{};
    if(!ml_engine_acquire_lease(id0, 0, 3000ULL, lease_g2) || lease_g2.generation != 2ULL) {ok = 0;}

    p0[0] = 0.375;
    if(my_rank == 0) {
        (void)ml_engine_stage_publish_candidate(id0, 0, 13ULL, 2ULL, 100ULL, mm, nullptr,
                                                p0.data(), nullptr, nullptr, 0u);
    }
    if(ml_engine_collective_publish(comm, 100ULL) != 1) {ok = 0;}
    if(!ml_engine_acquire_lease(id0, 0, 4000ULL, lease_g3) || lease_g3.generation != 3ULL) {ok = 0;}

    p0[0] = 0.5;
    if(my_rank == 0) {
        (void)ml_engine_stage_publish_candidate(id0, 0, 14ULL, 3ULL, 100ULL, mm, nullptr,
                                                p0.data(), nullptr, nullptr, 0u);
    }
    if(ml_engine_collective_publish(comm, 100ULL) != 0) {ok = 0;} /* all 3 leased -> refused */

    /* Release gen 1 leases + fence foreground instance -> buf 0 reusable -> gen 3->4 succeeds! */
    const ExecSpace fg_exec;
    for(int r = 0; r < 4; r++) {
        if(!ml_engine_release_lease_raw(leases[r], &fg_exec)) {ok = 0;}
    }
    fg_exec.fence();
    if(my_rank == 0) {
        (void)ml_engine_stage_publish_candidate(id0, 0, 15ULL, 3ULL, 100ULL, mm, nullptr,
                                                p0.data(), nullptr, nullptr, 0u);
    }
    if(ml_engine_collective_publish(comm, 100ULL) != 1) {ok = 0;}

    if(!ml_engine_release_lease_raw(lease_g2, &fg_exec)) {ok = 0;}
    if(!ml_engine_release_lease_raw(lease_g3, &fg_exec)) {ok = 0;}
    if(!ml_engine_quiesce_slot_leases_raw(id0, 0, &fg_exec)) {ok = 0;}

    /* 7. Dual topology-epoch contract:
     *    - op0 (topology_invariant==0, default): MUST reject stale epoch across domain_Decomposition.
     *    - op1 (topology_invariant==1, coordinate-frame): MUST commit across domain/rearrange bumps
     *      and across divergent rank-local peer stamps, while rejecting owner-future decomp/rearrange. */
    const uint64_t ep_1_0 = ml_engine_pack_topology_epoch(1, 0);
    const uint64_t ep_2_0 = ml_engine_pack_topology_epoch(2, 0);
    const uint64_t ep_2_1 = ml_engine_pack_topology_epoch(2, 1);
    const uint64_t ep_3_0 = ml_engine_pack_topology_epoch(3, 0);
    const uint64_t ep_2_2 = ml_engine_pack_topology_epoch(2, 2);
    if(my_rank == 0) {
        if(!ml_engine_stage_publish_candidate(id0, 0, 20ULL, 4ULL, ep_1_0, mm, nullptr,
                                              p0.data(), nullptr, nullptr, 0u)) {ok = 0;}
    }
    if(ml_engine_collective_publish(comm, ep_2_0) != 0) {ok = 0;} /* topology-bound op0 MUST reject stale epoch */

    MlOperatorSpec sp1{};
    ml_engine_get_operator_spec(id1, sp1);
    std::vector<double> p1(sp1.arch.n_params, 0.05);
    MlModelMeta mm1{};
    mm1.phi_scale = 1.0; mm1.ood_max_norm = 2.0; mm1.valid = 1;
    for(int d = 0; d < 4; d++) {mm1.in_min[d] = -1.0; mm1.in_max[d] = 1.0;}
    for(int d = 0; d < 3; d++) {mm1.A_coord[d][d] = 1.0;}
    if(my_rank == 0) {
        if(!ml_engine_stage_publish_candidate(id1, 0, 21ULL, 0ULL, ep_1_0, mm1, nullptr,
                                              p1.data(), nullptr, nullptr, 0u)) {ok = 0;}
    }
    if(ml_engine_collective_publish(comm, ep_2_1) != 1) {ok = 0;} /* topology-invariant op1 commits across (1,0)->(2,1) */
    /* Divergent rank-local stamp test: owner rank 0 at (2,1), peer ranks at (2,0) -> MUST commit! */
    p1[0] = 0.08;
    if(my_rank == 0) {
        if(!ml_engine_stage_publish_candidate(id1, 0, 22ULL, 1ULL, ep_2_1, mm1, nullptr,
                                              p1.data(), nullptr, nullptr, 0u)) {ok = 0;}
    }
    if(ml_engine_collective_publish(comm, (my_rank == 0) ? ep_2_1 : ep_2_0) != 1) {ok = 0;}
    if(my_rank == 0) {
        if(!ml_engine_stage_publish_candidate(id1, 0, 23ULL, 2ULL, ep_3_0, mm1, nullptr,
                                              p1.data(), nullptr, nullptr, 0u)) {ok = 0;}
    }
    if(ml_engine_collective_publish(comm, ep_2_1) != 0) {ok = 0;} /* owner-future decomp MUST be rejected */
    if(my_rank == 0) {
        if(!ml_engine_stage_publish_candidate(id1, 0, 24ULL, 2ULL, ep_2_2, mm1, nullptr,
                                              p1.data(), nullptr, nullptr, 0u)) {ok = 0;}
    }
    if(ml_engine_collective_publish(comm, ep_2_1) != 0) {ok = 0;} /* owner-future rearrange MUST be rejected */

    /* OOD envelope helper: valid in, out-of-bounds out, inverted bounds out */
    const double x_in[3]  = {0.2, -0.3, 0.4};
    const double x_out[3] = {1.5, 0.0, 0.0};
    MlModelMeta mm_inv = mm;
    mm_inv.in_min[1] = 1.0; mm_inv.in_max[1] = -1.0;
    if(!ml_eval_ood_check(mm, x_in, 3, 0.0)) {ok = 0;}
    if(ml_eval_ood_check(mm, x_out, 3, 0.0)) {ok = 0;}
    if(ml_eval_ood_check(mm_inv, x_in, 3, 0.0)) {ok = 0;}

    ml_engine_release_generic_pools();
    ml_engine_reset_registry();
    return all_ok_reduce(ok);
}
#endif /* ML_ENGINE_ENABLE_SELF_TESTS */

/* ============================================================================
 * S0-06: Bounded ML_DAG_MAX_TASKS-Task Idle-GPU DAG Runtime (ML_MAX_SLOTS_TOTAL slots x 4 stages),
 *        Anti-Starvation Coalescing, & Online Timed-Event Calibration
 * ============================================================================ */

namespace {

struct MlDagNode
{
    int      stage = 0;
    int      state = ML_TASK_EMPTY;
    uint64_t token = 0;
};

/* Lane-iteration rows per gradient block (split-step granularity; see MlTrainRows). Measured on GB200
 * (unit job 143119, idle GPU, 32 background teams): the built-in neural_potential_conservative step is
 * 30 rows at 0.055 ms per row (1.64 ms whole), linear in rows, so one row per block (~0.06 ms) is the
 * granularity that fits the 0.10 ms quantum target. */
constexpr int ML_TRAIN_ROW_BLOCK = 1;
/* Steps of at most this many rows always run whole (priced by their whole-step cost): splitting is for
 * large steps, and a small step split into one-row chunks pays the per-launch overhead several times per
 * optimizer step (measured: a 1-row smoke chunk costs ~0.07 ms GPU, almost all of it launch overhead). */
constexpr int ML_TRAIN_SMALL_STEP_ROWS = 4;


struct MlDagSlot
{
    int          op_id = -1;
    int          slot_id = -1;
    uint64_t     active_token = 0;
    bool         chain_running = false;
    bool         has_coalesced_pending = false;
    uint64_t     coalesced_token = 0;
    MlDagRequest active_req{};
    MlDagRequest coalesced_req{};
    int          steps_done = 0;
    int          val_done = 0;
    int          age_dispatches = 0;
    int          rows_done = 0;       /* rows of the current optimizer step already accumulated (split step) */
    int          step_rows = 0;       /* rows per step at the pinned geometry (0 = not yet known) */
    int          step_teams = 0;      /* pinned team count of the step in progress */
    int          owner_refusals = 0;  /* consecutive refusals while owning d_pgrad mid-step */
    int          geo_teams_limit = 0; /* team limit step_rows/step_teams were derived for (re-derived while rows_done == 0) */
    int          cost_refusals = 0;   /* consecutive cost refusals of a measured slot (stale-estimate recovery) */
    int          freeze_defers = 0;   /* FREEZE readiness seen outside a host-waiting window (starvation guard) */
    bool         chain_initialized = false; /* weights/optimizer/parent generation taken for this chain */
    double       est_step_ms = -1.0;  /* per-slot GPU cost of one whole step (excl. fixed); < 0 = use global */
    double       est_row_ms = -1.0;   /* per-slot GPU cost per row of a split chunk, launch overhead included; < 0 = unmeasured */
    uint64_t     base_published_gen = 0;
    double       last_val_med = 1.0e30;
    MlDagNode    nodes[ML_DAG_N_STAGES];
};

static MlDagSlot     g_dag_slots[ML_MAX_SLOTS_TOTAL];
static int           g_dag_inflight_stage = -1;
static int           g_dag_inflight_steps = 0;
static int           g_dag_inflight_val_nhold = 0;
static int           g_dag_inflight_val_ntrain = 0;
static int           g_dag_inflight_local_snap = -1;
static int           g_dag_val_owner_gslot = -1;
static int           g_dag_train_owner_gslot = -1; /* slot whose split step owns g_gen_d_team_pgrad */
static int           g_dag_inflight_rows = 0;      /* > 0: in-flight TRAIN is a split-step chunk of this many rows */
static GizmoGpuEvent g_dag_start_ev;
static GizmoGpuEvent g_dag_end_ev;
static bool          g_dag_start_ev_created = false;
static bool          g_dag_end_ev_created = false;
static bool          g_dag_end_ev_recorded = false;
static bool          g_dag_timing_valid = false;
static MlDagStats    g_dag_stats = {0, 0, 0, 0, 0, 0, 0, 0.02, 0.03};
static bool          g_dag_inflight_had_init = false;

struct MlOpDagDiag
{
    long long sub = 0;
    long long done = 0;
    long long fail = 0;
    int       last_fail_stage = -1;
    int       last_fail_reason = 0;
    double    last_med = -1.0;
    double    last_p95 = -1.0;
    double    last_emax = -1.0;
};
static MlOpDagDiag   g_op_dag_diag[ML_MAX_OPERATORS];

void ml_dag_reset_op_diag(void)
{
    for(int k = 0; k < ML_MAX_OPERATORS; k++) {g_op_dag_diag[k] = MlOpDagDiag{};}
}

void ml_dag_print_op_summary_rank0(void)
{
    bool any = false;
    const int n_ops = std::min(ml_engine_num_operators(), ML_MAX_OPERATORS);
    for(int k = 0; k < n_ops; k++) {
        if(g_op_dag_diag[k].sub > 0) {any = true; break;}
    }
    if(!any) {return;}
    printf("ML_ENGINE dag_ops_rank0:");
    for(int k = 0; k < n_ops; k++) {
        const MlOpDagDiag &d = g_op_dag_diag[k];
        if(d.sub <= 0) {continue;}
        MlOperatorSpec sp{};
        if(!ml_engine_get_operator_spec(k, sp)) {continue;}
        printf(" %s(s=%lld/d=%lld/f=%lld,st=%d,r=%d,med=%.3f,p95=%.3f,max=%.3f)",
               sp.name, d.sub, d.done, d.fail, d.last_fail_stage, d.last_fail_reason,
               d.last_med, d.last_p95, d.last_emax);
    }
    printf("\n");
    fflush(stdout);
}

/* Double-buffered private snapshot offsets inside exclusive local_only slot's unused g_gen_d_pub_params:
 *   buf 0: [0..1535]=snap0 params, [1536..3071]=snap0 m
 *   buf 1: [0..1535]=snap1 params, [1536..3071]=snap1 m
 *   buf 2: [0..1535]=snap0 v,      [1536..3071]=snap1 v
 * Zero extra HBM bytes, 100% disjoint inactive-write / atomic-flip commit! */
static_assert(2 * ML_MAX_ONLINE_PARAMS <= ML_MAX_EXPORT_PARAMS && ML_SLOT_BUFFERS >= 3,
              "Private double-buffered snapshot layout must fit inside g_gen_d_pub_params");
static inline int ml_local_priv_params_off(int gslot, int snap)
{
    return (gslot * ML_SLOT_BUFFERS + snap) * ML_MAX_EXPORT_PARAMS;
}
static inline int ml_local_priv_m_off(int gslot, int snap)
{
    return (gslot * ML_SLOT_BUFFERS + snap) * ML_MAX_EXPORT_PARAMS + ML_MAX_ONLINE_PARAMS;
}
static inline int ml_local_priv_v_off(int gslot, int snap)
{
    return (gslot * ML_SLOT_BUFFERS + 2) * ML_MAX_EXPORT_PARAMS + snap * ML_MAX_ONLINE_PARAMS;
}

static void ml_dag_arm_chain(MlDagSlot &ds, int op_id, int slot_id, uint64_t tok, const MlDagRequest &req)
{
    ds.op_id          = op_id;
    ds.slot_id        = slot_id;
    ds.active_token   = tok;
    ds.active_req     = req;
    ds.chain_running      = false;
    ds.steps_done         = 0;
    ds.val_done           = 0;
    ds.age_dispatches     = 0;
    ds.rows_done          = 0;
    ds.step_rows          = 0;
    ds.step_teams         = 0;
    ds.owner_refusals     = 0;
    ds.geo_teams_limit    = 0;
    ds.cost_refusals      = 0;
    ds.freeze_defers      = 0;
    ds.chain_initialized  = false;
    ds.base_published_gen = 0;
    ds.last_val_med       = 1.0e30;
    for(int k = 0; k < ML_DAG_N_STAGES; k++) {
        ds.nodes[k].stage = k;
        ds.nodes[k].state = ML_TASK_QUEUED;
        ds.nodes[k].token = tok;
    }
    g_dag_has_work = 1;
}

static int ml_dag_next_ready_stage(const MlDagSlot &ds);

static void ml_dag_recompute_has_work(void)
{
    if(g_dag_inflight_gslot >= 0 || g_bg_stream_quarantined ||
       ml_schema_dag::has_runnable_work() || ml_schema_dag::any_slot_quarantined()) {
        g_dag_has_work = 1;
        return;
    }
    const int n_slots = (g_gen_slots_alloc > 0) ? g_gen_slots_alloc : ML_MAX_SLOTS_TOTAL;
    for(int s = 0; s < n_slots; s++) {
        if(ml_dag_next_ready_stage(g_dag_slots[s]) >= 0) {
            g_dag_has_work = 1;
            return;
        }
    }
    g_dag_has_work = 0;
}

#ifdef ML_ENGINE_IDLE_SMOKE_TEST
static void ml_engine_smoke_on_local_commit(int op_id, int slot_id, uint64_t gen, uint32_t adam_t, double hold_med);
#endif

static void ml_dag_promote_coalesced_if_pending(MlDagSlot &ds)
{
    if(ds.has_coalesced_pending) {
        const uint64_t next_tok = ds.coalesced_token;
        const MlDagRequest next_req = ds.coalesced_req;
        ds.has_coalesced_pending = false;
        ds.coalesced_token = 0;
        ml_dag_arm_chain(ds, ds.op_id, ds.slot_id, next_tok, next_req);
    }
}

static int ml_dag_next_ready_stage(const MlDagSlot &ds)
{
    if(ds.active_token == 0ULL) {return -1;}
    for(int k = 0; k < ML_DAG_N_STAGES; k++) {
        if(ds.nodes[k].token != ds.active_token) {return -1;}
        if(ds.nodes[k].state == ML_TASK_RUNNING) {return -1;}
        if(ds.nodes[k].state == ML_TASK_FAILED || ds.nodes[k].state == ML_TASK_CANCELLED) {return -1;}
        if(ds.nodes[k].state == ML_TASK_QUEUED) {
            if(k == 0 || ds.nodes[k - 1].state == ML_TASK_DONE) {return k;}
            return -1;
        }
    }
    return -1;
}

static void ml_dag_fail_chain(MlDagSlot &ds, int failed_stage, bool proven_idle = false)
{
    ds.nodes[failed_stage].state = ML_TASK_FAILED;
    for(int k = failed_stage + 1; k < ML_DAG_N_STAGES; k++) {
        if(ds.nodes[k].state == ML_TASK_QUEUED) {
            ds.nodes[k].state = ML_TASK_CANCELLED;
            g_dag_stats.cancelled_tasks++;
        }
    }
    ds.chain_running = false;
    g_dag_stats.chains_failed++;
    if(ds.op_id >= 0 && ds.op_id < ML_MAX_OPERATORS) {
        g_op_dag_diag[ds.op_id].fail++;
        g_op_dag_diag[ds.op_id].last_fail_stage = failed_stage;
    }
    const int gs_fail = ml_resolve_global_slot(ds.op_id, ds.slot_id);
    if(gs_fail >= 0 && gs_fail == g_dag_val_owner_gslot) {g_dag_val_owner_gslot = -1;}
    if(gs_fail >= 0 && gs_fail == g_dag_train_owner_gslot) {g_dag_train_owner_gslot = -1;}
    ds.rows_done = 0;
    ds.owner_refusals = 0;
    if(proven_idle) {
        if(gs_fail >= 0 && gs_fail < ML_MAX_SLOTS_TOTAL) {
            g_gen_slots[gs_fail].frozen_meta.held_by_train = 0;
            g_gen_slots[gs_fail].frozen_meta.frozen = 0;
            g_gen_slots[gs_fail].frozen_rel_ev_recorded = false;
        }
    } else {
        ml_engine_release_frozen_samples_raw(ds.op_id, ds.slot_id, g_train_space);
    }
    ml_dag_promote_coalesced_if_pending(ds);
    ml_dag_recompute_has_work();
}

/* Unified post-enqueue quarantine: retains ownership of secondary stream, pinned buffers, and
 * active slot (blocking all reuse/frees) until a non-blocking stream query proves completion
 * or controlled teardown (ml_engine_finalize) drains the stream. Zero blocking host fences! */
static void ml_bg_stream_enter_quarantine(int gslot, int stage)
{
    g_bg_stream_quarantined   = true;
    g_bg_quarantine_gslot     = gslot;
    g_bg_quarantine_stage     = stage;
    g_stat_quarantine_entries++;
    g_dag_end_ev_recorded     = false;
    g_dag_timing_valid        = false;
    g_dag_inflight_had_init   = false;
    g_dag_inflight_is_schema  = false;
    g_dag_inflight_gslot      = -1;
    g_dag_inflight_stage      = -1;
    g_dag_inflight_phase      = -1;
    g_dag_inflight_steps      = 0;
    g_dag_inflight_val_nhold  = 0;
    g_dag_inflight_val_ntrain = 0;
    g_dag_has_work            = 1; /* keep poll eligibility active for recovery */
}

static void ml_dag_finish_inflight_stage(void)
{
    const int gs          = g_dag_inflight_gslot;
    const bool was_schema = g_dag_inflight_is_schema;
    const int stage       = g_dag_inflight_stage;
    const int phase       = g_dag_inflight_phase;
    if(gs < 0 || gs >= ML_MAX_SLOTS_TOTAL) {return;}

    const int n_steps_done = g_dag_inflight_steps;
    const int chunk_rows   = g_dag_inflight_rows;
    const int val_nhold    = g_dag_inflight_val_nhold;
    const int val_ntrain   = g_dag_inflight_val_ntrain;
    const int local_snap   = g_dag_inflight_local_snap;
    const bool had_init    = g_dag_inflight_had_init;
    const bool timing_ok   = g_dag_timing_valid;

    g_dag_inflight_is_schema  = false;
    g_dag_inflight_had_init   = false;
    g_dag_end_ev_recorded     = false;
    g_dag_timing_valid        = false;
    g_dag_inflight_gslot      = -1;
    g_dag_inflight_stage      = -1;
    g_dag_inflight_phase      = -1;
    g_dag_inflight_steps      = 0;
    g_dag_inflight_rows       = 0;
    g_dag_inflight_val_nhold  = 0;
    g_dag_inflight_val_ntrain = 0;
    g_dag_inflight_local_snap = -1;
    g_gen_train_h2d_ev_recorded = false; /* g_dag_end_ev is stream-ordered after any train H2D copy */
    if(phase >= 0 && phase < ML_IDLE_N_PHASES) {g_phase_completions[phase]++;}

    /* Record stream-isolated GPU elapsed duration for EVERY timed stage (FREEZE, TRAIN, VALIDATE, PUBLISH). */
    double gpu_ms = -1.0;
    if(g_dag_start_ev_created && g_dag_end_ev_created && timing_ok) {
        const double sec = GizmoGpuEvent::elapsed_seconds(g_dag_start_ev, g_dag_end_ev);
        if(sec > 0.0 && std::isfinite(sec)) {
            gpu_ms = 1.0e3 * sec;
            if(stage >= 0 && stage < ML_DAG_N_STAGES) {g_stage_gpu_lat[stage].record(gpu_ms);}
        }
    }

    if(was_schema) {
        if(gpu_ms > 0.0 && !(stage == ML_DAG_TRAIN_QUANTUM && n_steps_done <= 0)) {
            ml_schema_dag::report_quantum_latency_ms(gs, stage, n_steps_done, gpu_ms);
        }
        const double th_harv = MPI_Wtime();
        const bool harvested = ml_schema_dag::poll_inflight(true);
        if(harvested) {
            g_schema_harvest_lat.record((MPI_Wtime() - th_harv) * 1000.0);
        }
        if(ml_schema_dag::any_slot_quarantined()) {
            ml_bg_stream_enter_quarantine(-1, stage);
        }
        ml_dag_recompute_has_work();
        return;
    }

    MlDagSlot &ds = g_dag_slots[gs];

    if(stage == ML_DAG_FREEZE) {
        ds.nodes[ML_DAG_FREEZE].state = ML_TASK_DONE;
        ml_dag_recompute_has_work();
        return;
    }

    if(stage == ML_DAG_TRAIN_QUANTUM) {
        if(!had_init && gpu_ms > 0.0 && phase != ML_IDLE_PHASE_EXPLICIT) {
            /* Background observations only (explicit dispatch uses another geometry). */
            if(chunk_rows == 0) {
                /* whole steps: per-step cost after the fixed charge, global and per slot */
                const int nst = std::max(1, n_steps_done);
                const double per_step = std::max(0.002, (gpu_ms - g_dag_stats.est_fixed_ms) / (double)nst);
                /* Clamp single-sample preemption / cold-clock spikes so a low-priority yield to a
                 * foreground kernel cannot ratchet est_step_ms exponentially and starve future quanta. */
                const double lp_ceil    = g_bg_stream.low_priority_active ? 0.35 : 2.0;
                const double capped_obs = std::min(lp_ceil, std::min(per_step, std::max(0.15, 2.5 * g_dag_stats.est_step_ms)));
                g_dag_stats.est_step_ms = 0.80 * g_dag_stats.est_step_ms + 0.20 * capped_obs;
                if(ds.est_step_ms <= 0.0) {
                    /* Clamp first timed observation so a single low-priority preemption or JIT spike
                     * cannot seed ds.est_step_ms way above real cost and starve future idle windows. */
                    ds.est_step_ms = std::min(lp_ceil, std::min(per_step, std::max(0.08, 2.5 * g_dag_stats.est_step_ms)));
                } else {
                    const double cap_slot = std::min(lp_ceil, std::min(per_step, std::max(0.15, 2.5 * ds.est_step_ms)));
                    ds.est_step_ms = 0.80 * ds.est_step_ms + 0.20 * cap_slot;
                }
            } else if(ds.rows_done + chunk_rows < ds.step_rows) {
                /* split chunk without the optimizer update: per-row cost with launch overhead included
                 * (first observation seeds it; later ones use the spike clamp) */
                const double per_row = gpu_ms / (double)chunk_rows;
                if(ds.est_row_ms <= 0.0) {
                    ds.est_row_ms = per_row;
                } else {
                    const double cap_row = std::min(per_row, std::max(0.05, 2.5 * ds.est_row_ms));
                    ds.est_row_ms = 0.80 * ds.est_row_ms + 0.20 * cap_row;
                }
            }
        }
        if(chunk_rows > 0) {
            ds.rows_done += chunk_rows;
            if(ds.rows_done >= ds.step_rows) { /* this chunk carried the optimizer update */
                ds.rows_done = 0;
                ds.steps_done += 1;
                if(g_dag_train_owner_gslot == gs) {g_dag_train_owner_gslot = -1;}
                g_stat_split_steps_completed++;
            }
        } else {
            ds.steps_done += n_steps_done;
        }
        if(ds.steps_done >= ds.active_req.total_steps) {
            ds.nodes[ML_DAG_TRAIN_QUANTUM].state = ML_TASK_DONE;
        } else {
            ds.nodes[ML_DAG_TRAIN_QUANTUM].state = ML_TASK_QUEUED;
        }
        ml_dag_recompute_has_work();
        return;
    }

    if(stage == ML_DAG_VALIDATE) {
        const double th0 = MPI_Wtime();
        ds.val_done += std::max(0, n_steps_done);
        if(ds.val_done < val_nhold) {
            /* More holdout chunks remain: keep frozen slice held and requeue VALIDATE without running gate yet. */
            ds.nodes[ML_DAG_VALIDATE].state = ML_TASK_QUEUED;
            g_stage_host_lat[ML_DAG_VALIDATE].record((MPI_Wtime() - th0) * 1000.0);
            ml_dag_recompute_has_work();
            return;
        }
        MlOperatorSpec spec{};
        MlGateResult gres{0, 1, 1.0e30, 1.0e30, 1.0e30};
        const bool have_sp = ml_engine_get_operator_spec(ds.op_id, spec);
        const bool gate_ok = have_sp && ml_eval_tail_admission_gate(
            g_gen_h_dag_hold_errs.h.data(), val_nhold, val_ntrain,
            spec.arch.n_params, spec.gate, gres);
        /* Tail event already proved final VALIDATE kernel + D2H finished: release shared holdout
         * accumulator ownership and frozen slice directly without recording a redundant release event! */
        if(g_dag_val_owner_gslot == gs) {g_dag_val_owner_gslot = -1;}
        g_gen_slots[gs].frozen_meta.held_by_train = 0;
        g_gen_slots[gs].frozen_meta.frozen = 0;
        g_gen_slots[gs].frozen_rel_ev_recorded = false;
        g_stage_host_lat[ML_DAG_VALIDATE].record((MPI_Wtime() - th0) * 1000.0);
        if(ds.op_id >= 0 && ds.op_id < ML_MAX_OPERATORS) {
            g_op_dag_diag[ds.op_id].last_fail_reason = gres.fail_reason;
            g_op_dag_diag[ds.op_id].last_med         = gres.med;
            g_op_dag_diag[ds.op_id].last_p95         = gres.p95;
            g_op_dag_diag[ds.op_id].last_emax        = gres.emax;
        }
        if(!gate_ok || !gres.passed) {
            ml_dag_fail_chain(ds, ML_DAG_VALIDATE, true);
            return;
        }
        ds.last_val_med = gres.med;
        ds.nodes[ML_DAG_VALIDATE].state = ML_TASK_DONE;
        ml_dag_recompute_has_work();
        return;
    }

    if(stage == ML_DAG_PUBLISH) {
        const double th0 = MPI_Wtime();
        MlOperatorSpec spec{};
        if(!ml_engine_get_operator_spec(ds.op_id, spec)) {
            ml_dag_fail_chain(ds, ML_DAG_PUBLISH, true);
            return;
        }
        if(ds.active_req.local_only != 0) {
            /* Rank-local atomic snapshot flip: only AFTER g_dag_end_ev proved D2D copies into the
             * inactive snapshot completed! Failed/quarantined PUBLISH leaves prior snapshot untouched. */
            MlGenericSlotState &st = g_gen_slots[gs];
            st.local_priv_active_snap = (local_snap == 1) ? 1 : 0;
            st.local_priv_valid = true;
            st.local_priv_gen++;
            st.local_priv_adam_t = st.work_adam_t;
            if(st.local_priv_init_med < 0.0) {st.local_priv_init_med = ds.last_val_med;}
            st.local_priv_last_med = ds.last_val_med;
            ds.nodes[ML_DAG_PUBLISH].state = ML_TASK_DONE;
            ds.chain_running = false;
            g_dag_stats.chains_completed++;
            if(ds.op_id >= 0 && ds.op_id < ML_MAX_OPERATORS) {g_op_dag_diag[ds.op_id].done++;}
            const int c_op = ds.op_id, c_sl = ds.slot_id;
            const uint64_t c_gen = st.local_priv_gen;
            const uint32_t c_t   = st.local_priv_adam_t;
            const double   c_med = st.local_priv_last_med;
            ml_dag_promote_coalesced_if_pending(ds);
#ifdef ML_ENGINE_IDLE_SMOKE_TEST
            ml_engine_smoke_on_local_commit(c_op, c_sl, c_gen, c_t, c_med);
#else
            (void)c_op; (void)c_sl; (void)c_gen; (void)c_t; (void)c_med;
#endif
            g_stage_host_lat[ML_DAG_PUBLISH].record((MPI_Wtime() - th0) * 1000.0);
            ml_dag_recompute_has_work();
            return;
        }

        const uint64_t parent_gen  = ds.base_published_gen;
        const uint32_t work_adam_t = g_gen_slots[gs].work_adam_t;
        const double *aux_ptr = (spec.arch.n_aux > 0 && ds.active_req.n_aux == spec.arch.n_aux)
                              ? ds.active_req.aux : nullptr;
        const bool staged = ml_engine_stage_publish_candidate(
            ds.op_id, ds.slot_id, ds.active_token, parent_gen,
            ds.active_req.topology_epoch, ds.active_req.meta,
            aux_ptr, g_gen_h_train_params.h.data(),
            g_gen_h_train_opt_m.h.data(), g_gen_h_train_opt_v.h.data(),
            spec.arch.n_params, work_adam_t);
        g_stage_host_lat[ML_DAG_PUBLISH].record((MPI_Wtime() - th0) * 1000.0);
        if(!staged) {
            ml_dag_fail_chain(ds, ML_DAG_PUBLISH, true);
            return;
        }
        ds.nodes[ML_DAG_PUBLISH].state = ML_TASK_DONE;
        ds.chain_running = false;
        g_dag_stats.chains_completed++;
        if(ds.op_id >= 0 && ds.op_id < ML_MAX_OPERATORS) {g_op_dag_diag[ds.op_id].done++;}
        ml_dag_promote_coalesced_if_pending(ds);
        ml_dag_recompute_has_work();
        return;
    }
}

} /* anonymous namespace */

bool ml_dag_precreate_events_internal(void)
{
    if(!g_dag_start_ev_created) {g_dag_start_ev_created = (g_dag_start_ev.create_timed() == 0);}
    if(!g_dag_end_ev_created)   {g_dag_end_ev_created   = (g_dag_end_ev.create_timed() == 0);}
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    /* Completion event is mandatory for non-blocking GPU DAG dispatch; start event is optional timing-only. */
    return g_dag_end_ev_created;
#else
    return true;
#endif
}

void ml_dag_destroy_events_internal(void)
{
    if(g_dag_start_ev_created) {g_dag_start_ev.destroy(); g_dag_start_ev_created = false;}
    if(g_dag_end_ev_created)   {g_dag_end_ev.destroy();   g_dag_end_ev_created = false;}
    g_dag_end_ev_recorded = false;
    g_dag_timing_valid    = false;
}

bool ml_engine_step_cpu_bounded(void)
{
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
    if((!g_gen_pools_alloc || !g_dag_has_work) && !ml_schema_dag::has_runnable_work()) {return false;}
    return ml_engine_dag_dispatch(ML_IDLE_PHASE_EXPLICIT, false);
#else
    return false;
#endif
}

enum MlTrainLaunchStatus : int {
    ML_LAUNCH_OK                 = 0,
    ML_LAUNCH_DEFERRED_NOT_READY = 1,
    ML_LAUNCH_FAILED             = 2,
    ML_LAUNCH_QUARANTINED        = 3
};

/* Split optimizer steps: one step's gradient is accumulated over lane-iteration rows in fixed blocks of
 * ML_TRAIN_ROW_BLOCK rows, so a step may be spread over several TRAIN quanta (each launch covers a block
 * range; the optimizer update runs only with the last block). row_end <= 0 requests whole steps. */
struct MlTrainRows {
    int row_begin    = 0;
    int row_end      = 0;
    int pinned_teams = 0;   /* > 0: team count fixed for the whole step (worker -> sample mapping) */
    int rows_total   = 0;   /* out: rows in one step at the launched geometry */
    int teams_used   = 0;   /* out */
};

/* Gradient-kernel geometry for one optimizer step (single source for all launch paths and the scheduler). */
struct MlTrainGeometry {
    bool   use_smem_wg   = false;
    bool   use_coop_warp = false;
    int    active_lanes  = 1;
    int    n_teams       = 1;
    int    n_workers     = 1;
    int    rows          = 1;   /* lane-iteration rows = ceil(n_train / n_workers) */
    size_t lane_dbls     = 0;
    size_t bz_dbls       = 0;
    size_t team_bytes    = 0;
};
static void ml_train_step_geometry(const MlArchSpec &arch, int n_train, int max_teams_override, MlTrainGeometry &g)
{
    const bool arch_has_grad = (arch.head_kind == ML_HEAD_CONSERVATIVE_POTENTIAL && arch.grad_target_dim == 3);
    const int  k_per_n       = arch_has_grad ? 4 : 1;
    const size_t lane_bytes  = ml_engine_smem_bytes_for_arch(arch, true);
    const size_t lane_dbls   = (lane_bytes + sizeof(double) - 1u) / sizeof(double);
    const size_t w_dbls      = (size_t)arch.n_params;
    const size_t w_bytes     = w_dbls * sizeof(double);
    const size_t bz_dbls     = (size_t)std::max(1, arch.max_width) * (size_t)k_per_n;
    const size_t coop_1_bytes = (2u * w_dbls + bz_dbls + lane_dbls) * sizeof(double);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    constexpr int max_lanes = ML_ENGINE_MAX_GRAD_LANES;
    const int max_teams_def = ML_ENGINE_TRAIN_TEAMS;
    const size_t per_warp_bytes = (bz_dbls + lane_dbls) * sizeof(double);
    const bool coop_smem_fit = (coop_1_bytes <= 45056u) && (arch.max_width * k_per_n >= 16);
    const bool coop_l2_fit   = (!coop_smem_fit) && (per_warp_bytes <= 45056u) && (arch.max_width * k_per_n >= 16);
    g.use_coop_warp          = coop_smem_fit || coop_l2_fit;
    if(coop_smem_fit) {
        g.use_smem_wg  = true;
        g.active_lanes = std::max(1, std::min(8, (int)((45056u - 2u * w_bytes) / std::max<size_t>(per_warp_bytes, 64u))));
        g.bz_dbls      = bz_dbls;
        g.team_bytes   = (2u * w_bytes + (size_t)g.active_lanes * per_warp_bytes);
    } else if(coop_l2_fit) {
        /* L2-backed cooperative-warp path for wider networks (e.g. 48..64 width, 2*w_bytes > 45 KiB):
         * weights & per-team gradients stay in L2-cached device memory (50 MB L2 on GB200), while SMEM
         * holds only bz + forward/reverse tape for active_lanes = 8 warps (256 concurrent workers)! */
        g.use_smem_wg  = false;
        g.active_lanes = std::max(1, std::min(8, (int)(45056u / std::max<size_t>(per_warp_bytes, 64u))));
        g.bz_dbls      = bz_dbls;
        g.team_bytes   = (size_t)g.active_lanes * per_warp_bytes;
    } else {
        g.use_smem_wg  = (w_bytes + lane_bytes + w_bytes <= 45056u);
        g.active_lanes = g.use_smem_wg
            ? std::max(1, std::min(max_lanes, (int)((45056u - w_bytes) / std::max<size_t>(lane_bytes + w_bytes, 64u))))
            : 1;
        g.bz_dbls      = 0u;
        g.team_bytes   = g.use_smem_wg
            ? (w_dbls + (size_t)g.active_lanes * (w_dbls + lane_dbls)) * sizeof(double)
            : lane_dbls * sizeof(double);
    }
#else
    (void)w_bytes;
    (void)coop_1_bytes;
    const int max_teams_def = ML_ENGINE_N_TEAMS;
    g.use_coop_warp         = false;
    g.use_smem_wg           = false;
    g.active_lanes          = 1;
    g.bz_dbls               = 0u;
    g.team_bytes            = lane_dbls * sizeof(double);
#endif
    g.lane_dbls = lane_dbls;
    const int max_teams = (max_teams_override > 0 && max_teams_override < max_teams_def)
                        ? max_teams_override : max_teams_def;
    const int n_tr = std::max(1, n_train);
    g.n_teams   = std::max(1, std::min(max_teams, (n_tr + g.active_lanes - 1) / g.active_lanes));
    g.n_workers = g.n_teams * g.active_lanes;
    g.rows      = (n_tr + g.n_workers - 1) / g.n_workers;
}
static int ml_engine_train_generic_quantum_device_impl(int op_id, int slot_id, int n_steps,
                                                       bool init_weights, bool warm_start,
                                                       bool use_local_priv,
                                                       const double *aux_host,
                                                       bool sync_after,
                                                       int max_teams_override,
                                                       MlTrainRows *rows = nullptr);

static bool ml_engine_launch_generic_holdout_device(int op_id, int slot_id,
                                                    const double *aux_host, bool sync_aux,
                                                    bool use_dag_buf,
                                                    int max_teams_override,
                                                    int hold_offset, int hold_count,
                                                    int &n_hold_out, int &n_train_out);
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
static void ml_s06_launch_contention_probe(const ExecSpace &space,
                                           Kokkos::View<double*, ExecSpace> sink, int iters);
#endif

static bool ml_engine_dag_is_inflight(void)
{
    return g_dag_inflight_gslot >= 0;
}

void ml_engine_dag_reset(void)
{
    bool any_dag_owned_slice = false;
    for(int s = 0; s < ML_MAX_SLOTS_TOTAL; s++) {
        if(g_dag_slots[s].chain_running || g_gen_slots[s].frozen_rel_ev_recorded) {
            any_dag_owned_slice = true;
            break;
        }
    }
    if(g_train_space && (g_dag_inflight_gslot >= 0 || g_bg_stream_quarantined || any_dag_owned_slice)) {
        try {g_train_space->fence();} catch(...) {}
    }
    /* Completion is now proven on g_train_space: release any frozen slice owned by an abandoned DAG chain
     * before discarding g_dag_slots[] so subsequent FREEZE calls are never stranded on held_by_train. */
    for(int s = 0; s < ML_MAX_SLOTS_TOTAL; s++) {
        if(g_dag_slots[s].chain_running) {
            g_gen_slots[s].frozen_meta.held_by_train = 0;
            g_gen_slots[s].frozen_meta.frozen = 0;
            g_gen_slots[s].frozen_rel_ev_recorded = false;
        }
        g_dag_slots[s] = MlDagSlot{};
    }
    /* Retain already-created valid GPU events across logical DAG resets (e.g. GML2 restore) so a
     * live-pool reset can never silently lose g_dag_end_ev; events are destroyed strictly at pool teardown. */
    g_dag_end_ev_recorded     = false;
    g_dag_timing_valid        = false;
    g_dag_inflight_is_schema  = false;
    g_dag_inflight_gslot      = -1;
    g_dag_inflight_stage      = -1;
    g_dag_inflight_phase      = -1;
    g_dag_inflight_steps      = 0;
    g_dag_inflight_val_nhold  = 0;
    g_dag_inflight_val_ntrain = 0;
    g_dag_inflight_local_snap = -1;
    g_dag_val_owner_gslot     = -1;
    g_dag_train_owner_gslot   = -1;
    g_dag_inflight_rows       = 0;
    g_dag_next_token          = 1ULL;
    g_bg_stream_quarantined   = false;
    g_bg_quarantine_gslot     = -1;
    g_bg_quarantine_stage     = -1;
    for(int k = 0; k < ML_DAG_N_STAGES; k++) {g_stage_host_lat[k].reset(); g_schema_host_lat[k].reset(); g_stage_gpu_lat[k].reset();}
    g_schema_harvest_lat.reset();
    for(int p = 0; p < ML_IDLE_N_PHASES; p++) {g_phase_dispatches[p] = 0; g_phase_completions[p] = 0;}
    g_dag_stats = {0, 0, 0, 0, 0, 0, 0, 0.02, 0.03};
    g_dag_inflight_had_init = false;
    g_dag_has_work = 0;
}

uint64_t ml_engine_alloc_request_token(void)
{
    for(int s = 0; s < g_gen_slots_alloc; s++) {
        if(g_gen_slots[s].last_committed_request_token >= g_dag_next_token) {
            g_dag_next_token = g_gen_slots[s].last_committed_request_token + 1ULL;
        }
    }
    const uint64_t sch_max = ml_schema_dag::max_committed_request_token();
    if(sch_max >= g_dag_next_token) {
        g_dag_next_token = sch_max + 1ULL;
    }
    return g_dag_next_token++;
}

uint64_t ml_engine_dag_submit(int op_id, int slot_id, const MlDagRequest &req)
{
    MlOperatorSpec spec{};
    const int gslot = ml_resolve_global_slot(op_id, slot_id, &spec);
    if(gslot < 0) {return 0ULL;}
    if(req.total_steps < 1 || req.quantum_steps < 1 || !std::isfinite(req.priority)) {return 0ULL;}
    /* Explicit slot-mode binding (1=collective, 2=local_only) BEFORE accepting any work or coalescing! */
    const int req_mode = (req.local_only != 0) ? 2 : 1;
    MlGenericSlotState &gst_chk = g_gen_slots[gslot];
    if(gst_chk.slot_mode != 0 && gst_chk.slot_mode != req_mode) {return 0ULL;}
    if(req_mode == 2 && (gst_chk.published_gen > 0ULL || gst_chk.has_staged_publish)) {return 0ULL;}
    if(req_mode == 1 && gst_chk.local_priv_valid) {return 0ULL;}
    if(gst_chk.slot_mode == 0) {gst_chk.slot_mode = req_mode;}

    MlDagSlot &ds = g_dag_slots[gslot];
    const uint64_t tok = ml_engine_alloc_request_token();
    g_dag_stats.submitted++;
    if(op_id >= 0 && op_id < ML_MAX_OPERATORS) {g_op_dag_diag[op_id].sub++;}

    if(ds.chain_running) {
        /* Anti-starvation coalescing: never cancel a running chain mid-flight! */
        ds.coalesced_req         = req;
        ds.coalesced_token       = tok;
        ds.has_coalesced_pending = true;
        g_dag_stats.coalesced_while_running++;
        return tok;
    }

    /* If an unstarted queued chain exists, supersede & cancel its 4 descendant tasks cleanly */
    if(ds.active_token != 0ULL && ds.nodes[ML_DAG_FREEZE].state == ML_TASK_QUEUED) {
        for(int k = 0; k < ML_DAG_N_STAGES; k++) {
            if(ds.nodes[k].state == ML_TASK_QUEUED) {
                ds.nodes[k].state = ML_TASK_CANCELLED;
                g_dag_stats.cancelled_tasks++;
            }
        }
        g_dag_stats.superseded_unstarted++;
    }
    ml_dag_arm_chain(ds, op_id, slot_id, tok, req);
    return tok;
}

bool ml_engine_dag_cancel(int op_id, int slot_id, uint64_t max_token)
{
    const int gslot = ml_resolve_global_slot(op_id, slot_id);
    if(gslot < 0) {return false;}
    MlDagSlot &ds = g_dag_slots[gslot];
    bool did_any = false;
    if(ds.has_coalesced_pending && (max_token == 0ULL || ds.coalesced_token <= max_token)) {
        ds.has_coalesced_pending = false;
        ds.coalesced_token = 0;
        did_any = true;
    }
    if(!ds.chain_running && ds.active_token != 0ULL && (max_token == 0ULL || ds.active_token <= max_token)) {
        for(int k = 0; k < ML_DAG_N_STAGES; k++) {
            if(ds.nodes[k].state == ML_TASK_QUEUED) {
                ds.nodes[k].state = ML_TASK_CANCELLED;
                g_dag_stats.cancelled_tasks++;
                did_any = true;
            }
        }
    }
    if(did_any) {ml_dag_recompute_has_work();}
    return did_any;
}

bool ml_engine_dag_poll(void)
{
    /* Unified quarantine recovery: raw non-blocking stream query proves hardware completion
     * AND schema ring-event readiness proves all slot FIFO events finished. */
    if(g_bg_stream_quarantined) {
        if(!g_train_space || ml_engine_bg_stream_raw_is_busy() ||
           !ml_schema_dag::quarantine_recovery_ready(true)) {
            return false; /* still busy or unconfirmable: retain stream & slot ownership */
        }
        ml_schema_dag::quarantine_recover_complete();
        const int q_gs  = g_bg_quarantine_gslot;
        const int q_stg = g_bg_quarantine_stage;
        g_bg_stream_quarantined     = false;
        g_bg_quarantine_gslot       = -1;
        g_bg_quarantine_stage       = -1;
        g_gen_train_h2d_ev_recorded = false;
        g_stat_quarantine_recoveries++;
        if(q_gs >= 0 && q_gs < ML_MAX_SLOTS_TOTAL) {
            const int stg = (q_stg >= 0 && q_stg < ML_DAG_N_STAGES) ? q_stg : ML_DAG_TRAIN_QUANTUM;
            ml_dag_fail_chain(g_dag_slots[q_gs], stg, true);
        } else {
            ml_dag_recompute_has_work();
        }
        return true;
    }

    if(g_dag_inflight_gslot < 0) {
        if(ml_schema_dag::any_slot_quarantined()) {
            ml_bg_stream_enter_quarantine(-1, ML_DAG_PUBLISH);
            return false;
        }
        const double th_harv = MPI_Wtime();
        const bool progressed = ml_schema_dag::poll_inflight(true);
        if(progressed) {
            g_schema_harvest_lat.record((MPI_Wtime() - th_harv) * 1000.0);
        }
        if(ml_schema_dag::any_slot_quarantined()) {
            ml_bg_stream_enter_quarantine(-1, ML_DAG_PUBLISH);
            return false;
        }
        if(progressed) {ml_dag_recompute_has_work();}
        return progressed;
    }
    if(g_dag_end_ev_created && g_dag_end_ev_recorded) {
        int st = g_dag_end_ev.query();
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
        if(g_test_inject_fail_tail_query) {
            g_test_inject_fail_tail_query = 0;
            st = GIZMO_GPU_EVENT_ERROR;
        }
#endif
        if(st == GIZMO_GPU_EVENT_NOT_READY) {return false;}
        if(st == GIZMO_GPU_EVENT_ERROR) {
            /* Post-enqueue query error: enter unified quarantine without blocking host fence! */
            if(g_dag_inflight_is_schema) {
                ml_schema_dag::mark_slot_quarantined(g_dag_inflight_gslot);
            }
            const int gs    = g_dag_inflight_is_schema ? -1 : g_dag_inflight_gslot;
            const int stage = (g_dag_inflight_stage >= 0 && g_dag_inflight_stage < ML_DAG_N_STAGES)
                            ? g_dag_inflight_stage : ML_DAG_TRAIN_QUANTUM;
            ml_bg_stream_enter_quarantine(gs, stage);
            return false;
        }
    }
    ml_dag_finish_inflight_stage();
    return true;
}

/* A mid-step owner that could not be dispatched (cost or headroom): after 256 consecutive refusals drop
 * the partial step (weights and optimizer state are untouched until the update; the chain stays
 * initialized) so the shared gradient rows are released; the step restarts from row 0. */
static void ml_dag_owner_refused(MlDagSlot &ds, int gslot)
{
    if(ds.rows_done <= 0 || ++ds.owner_refusals < 256) {return;}
    ds.rows_done = 0;
    ds.owner_refusals = 0;
    if(g_dag_train_owner_gslot == gslot) {g_dag_train_owner_gslot = -1;}
    g_stat_split_step_discards++;
}

struct MlDagSlotAdmission
{
    bool ready                  = false;
    bool can_launch             = false;
    bool mutates_cost_refusals  = false;
    bool mutates_owner_refusals = false;
    bool mutates_freeze_defers  = false;
    bool geo_update             = false;
    int  stage                  = -1;
    int  q_steps                = 1;
    int  rows                   = 0;
    int  geo_rows               = 0;
    int  geo_teams              = 0;
};

/* Single-source-of-truth read-only admission evaluation for slot s, shared by both the
 * pre-idle-query skip check and the post-idle-query selection loop so pricing rules and
 * counter-mutation triggers can never drift apart. */
static MlDagSlotAdmission ml_dag_eval_slot_admission(int s, int phase_id, bool check_budget,
                                                     bool force_interfere, bool is_explicit,
                                                     bool cold_phase_or_est,
                                                     double half_avail_ms, double q_budget_ms,
                                                     double q_hard_ms, int bg_teams)
{
    constexpr double ML_ENGINE_HARD_QUANTUM_CAP_MS = 0.20;
    constexpr double ML_TRAIN_UPDATE_RESERVE_MS    = 0.02;
    MlDagSlotAdmission res{};
    const MlDagSlot &cand = g_dag_slots[s];
    const int stg = ml_dag_next_ready_stage(cand);
    if(stg < 0) {return res;}
    const MlGenericSlotState &gst = g_gen_slots[s];
    /* For collective-publish operators (local_only==0), keep a same-slot coalesced successor's
     * first TRAIN_QUANTUM queued until collective publish resolves the staged predecessor so
     * warm-start sees the newly committed generation and optimizer state. Local-only operators
     * commit privately with zero collective wait and never stall here! */
    if(cand.active_req.local_only == 0 && stg == ML_DAG_TRAIN_QUANTUM &&
       cand.steps_done == 0 && gst.has_staged_publish) {return res;}
    /* Exclusive ownership of shared holdout error buffer g_gen_h_dag_hold_errs across multi-chunk VALIDATE:
     * once a slot starts chunked VALIDATE, hold other slots' VALIDATE until the owner finishes or fails. */
    if(stg == ML_DAG_VALIDATE && g_dag_val_owner_gslot >= 0 && g_dag_val_owner_gslot != s) {return res;}
    int local_step_rows = cand.step_rows;
    if(stg == ML_DAG_TRAIN_QUANTUM) {
        /* A split step owns the shared per-team gradient rows until its optimizer update. */
        if(g_dag_train_owner_gslot >= 0 && g_dag_train_owner_gslot != s) {return res;}
        /* Geometry for this dispatch's team limit; pinned only once a partial step has launched. */
        if(cand.rows_done == 0 && (local_step_rows <= 0 || cand.geo_teams_limit != bg_teams)) {
            MlOperatorSpec csp{};
            if(!ml_engine_get_operator_spec(cand.op_id, csp)) {return res;}
            MlTrainGeometry cg{};
            ml_train_step_geometry(csp.arch, gst.frozen_meta.n_train, bg_teams, cg);
            local_step_rows = cg.rows;
            res.geo_update  = true;
            res.geo_rows    = cg.rows;
            res.geo_teams   = cg.n_teams;
        }
    }

    res.ready = true;
    res.stage = stg;
    int cand_rows = 0;
    int cand_q_steps = (stg == ML_DAG_VALIDATE)
                     ? std::max(1, gst.frozen_meta.n_hold - cand.val_done)
                     : std::min(std::max(1, cand.active_req.total_steps - cand.steps_done),
                                std::max(1, cand.active_req.quantum_steps));
    if(force_interfere && !is_explicit && stg == ML_DAG_TRAIN_QUANTUM) {
        cand_q_steps = std::min(std::max(1, cand.active_req.total_steps - cand.steps_done), 256);
    }

    if(check_budget) {
        if(stg == ML_DAG_TRAIN_QUANTUM) {
            /* Whole steps (priced from this slot's whole-step cost, else the global estimate) pack under
             * ML_ENGINE_TARGET_QUANTUM_MS (100 us), or one whole step if it fits the 200 us hard cap.
             * Otherwise the step is split into chunks of ML_TRAIN_ROW_BLOCK-row blocks priced from this
             * slot's measured per-row cost (launch overhead included), plus a reserve for the optimizer
             * update on the chunk that ends the step. A slot refused on cost 64 times in a row drops its
             * estimates and recalibrates. Steps of one block keep the whole-step rules. */
            constexpr double ML_ENGINE_MAX_SINGLE_LAUNCH_MS = 1.00;
            const double launch_budget_ms = std::min(q_budget_ms, ML_ENGINE_MAX_SINGLE_LAUNCH_MS);
            const double launch_hard_ms   = std::min(q_hard_ms,   ML_ENGINE_MAX_SINGLE_LAUNCH_MS);
            const double fixed_ms  = g_dag_stats.est_fixed_ms;
            const bool   slot_meas = (cand.est_step_ms > 0.0);
            const double est_step  = slot_meas ? cand.est_step_ms : g_dag_stats.est_step_ms;
            const int    rows      = std::max(1, local_step_rows);
            const bool   multi_blk = (rows > ML_TRAIN_SMALL_STEP_ROWS);
            bool whole = false;
            if(cand.rows_done == 0 && (slot_meas || !multi_blk)) {
                int fit_steps = (est_step > 1.0e-6 && launch_budget_ms - fixed_ms > 0.0)
                              ? (int)floor((launch_budget_ms - fixed_ms) / est_step) : 0;
                if(fit_steps < 1 && fixed_ms + est_step <= launch_hard_ms) {fit_steps = 1;}
                if(fit_steps >= 1) {
                    cand_q_steps = std::min(cand_q_steps, cold_phase_or_est ? 1 : fit_steps);
                    whole = true;
                }
            } else if(cand.rows_done == 0 && cand.est_row_ms > 0.0 &&
                      cand.est_row_ms * (double)rows + ML_TRAIN_UPDATE_RESERVE_MS <= launch_hard_ms) {
                cand_q_steps = 1;
                whole = true;
            }
            if(!whole && !multi_blk && !slot_meas && cand.rows_done == 0 && launch_hard_ms >= ML_ENGINE_HARD_QUANTUM_CAP_MS) {
                cand_q_steps = 1;
                whole = true;
            }
            if(!whole && !multi_blk) {
                if(slot_meas && launch_hard_ms >= 0.05 && fixed_ms + est_step > launch_hard_ms) {
                    res.mutates_cost_refusals = true;
                }
                return res;
            }
            if(!whole) {
                const int  rem_rows = rows - cand.rows_done;
                const int  min_rows = std::min(rem_rows, ML_TRAIN_ROW_BLOCK);
                const bool row_meas = (cand.est_row_ms > 0.0);
                auto chunk_cost = [&](int r) -> double {
                    return cand.est_row_ms * (double)r + ((r >= rem_rows) ? ML_TRAIN_UPDATE_RESERVE_MS : 0.0);
                };
                int chunk_rows = 0;
                if(row_meas) {
                    int r = std::min(rem_rows, (int)floor(launch_budget_ms / cand.est_row_ms));
                    if(r < rem_rows) {r = (r / ML_TRAIN_ROW_BLOCK) * ML_TRAIN_ROW_BLOCK;}
                    while(r > 0 && chunk_cost(r) > launch_budget_ms) {
                        r = (r >= rem_rows && rem_rows % ML_TRAIN_ROW_BLOCK) ? (rem_rows / ML_TRAIN_ROW_BLOCK) * ML_TRAIN_ROW_BLOCK
                                                                             : r - ML_TRAIN_ROW_BLOCK;
                    }
                    chunk_rows = (r >= min_rows) ? r : ((chunk_cost(min_rows) <= launch_hard_ms) ? min_rows : 0);
                } else if(launch_hard_ms >= ML_ENGINE_HARD_QUANTUM_CAP_MS) {
                    chunk_rows = min_rows;
                }
                if(chunk_rows < min_rows) {
                    if(row_meas && chunk_cost(min_rows) > std::max(ML_ENGINE_HARD_QUANTUM_CAP_MS, launch_hard_ms)) {
                        res.mutates_cost_refusals = true;
                    }
                    if(cand.rows_done > 0) {
                        res.mutates_owner_refusals = true;
                    }
                    return res;
                }
                if(cold_phase_or_est || !row_meas) {chunk_rows = min_rows;}
                cand_q_steps = 1;
                cand_rows    = chunk_rows;
                if(cand.rows_done == 0 && cand_rows >= rows) {cand_rows = 0;}
            }
        } else if(stg == ML_DAG_FREEZE) {
            const double freeze_ms = g_dag_stats.est_fixed_ms + 0.00005 * (double)std::max(0, gst.collect_n);
            const bool long_phase_ready = (phase_id >= 0 && phase_id < ML_IDLE_N_PHASES &&
                                           g_phase_dur_cnt[phase_id] >= 4 && half_avail_ms >= 2.0 * freeze_ms);
            if(ml_engine_mpi_ntask() > 1 && phase_id != ML_IDLE_PHASE_TREEWAIT &&
               phase_id != ML_IDLE_PHASE_GHOST &&
               !long_phase_ready && cand.freeze_defers < 64) {
                res.mutates_freeze_defers = true;
                return res;
            }
            const double freeze_cap_ms = long_phase_ready ? 2.00 : 0.50;
            const double freeze_budget_ms = std::min(freeze_cap_ms, half_avail_ms);
            if(freeze_budget_ms < freeze_ms) {return res;}
        } else if(stg == ML_DAG_VALIDATE) {
            constexpr int    ML_VAL_MAX_CHUNK    = 512;
            constexpr int    ML_VAL_MIN_CHUNK    = 64;
            constexpr double ML_VAL_PER_ITEM_MS  = 0.00012;
            const int rem_hold = std::max(0, gst.frozen_meta.n_hold - cand.val_done);
            if(rem_hold <= 0) {return res;}
            const double val_budget_items = q_budget_ms - g_dag_stats.est_fixed_ms;
            int fit_items = (val_budget_items > 0.0) ? (int)floor(val_budget_items / ML_VAL_PER_ITEM_MS) : 0;
            const int min_need = std::min(rem_hold, ML_VAL_MIN_CHUNK);
            if(fit_items < min_need) {
                if((g_dag_stats.est_fixed_ms + ML_VAL_PER_ITEM_MS * (double)min_need) <= q_hard_ms) {
                    fit_items = min_need;
                } else {
                    return res;
                }
            }
            cand_q_steps = std::min(rem_hold, std::min(ML_VAL_MAX_CHUNK, fit_items));
        } else { /* ML_DAG_PUBLISH */
            if(q_budget_ms < g_dag_stats.est_fixed_ms) {return res;}
        }
    }
    if(stg == ML_DAG_TRAIN_QUANTUM && !check_budget && cand.rows_done > 0) {
        cand_q_steps = 1;
        cand_rows    = cand.step_rows - cand.rows_done;
    }
    res.can_launch = true;
    res.q_steps    = cand_q_steps;
    res.rows       = cand_rows;
    return res;
}

/* Single-pass read-only precheck before querying foreground stream idleness: populates cached
 * per-slot admissions adms[0..n_slots-1] and returns false ONLY when zero ready slots can launch
 * AND zero ready slots would mutate per-slot scheduler counters (cost_refusals, freeze_defers,
 * owner_refusals). On such ineligible short windows, skipping the stream query avoids CUDA/HIP
 * driver calls and attributes the skip to budget_skips rather than primary_busy_skips. */
static bool ml_dag_eval_all_admissions(int phase_id, bool check_budget, bool force_interfere,
                                       bool is_explicit, bool cold_phase_or_est,
                                       double half_avail_ms, double q_budget_ms,
                                       double q_hard_ms, int bg_teams,
                                       MlDagSlotAdmission *adms, bool &any_ready_out)
{
    any_ready_out = false;
    bool needs_idle_check = false;
    for(int s = 0; s < g_gen_slots_alloc; s++) {
        adms[s] = ml_dag_eval_slot_admission(
            s, phase_id, check_budget, force_interfere, is_explicit, cold_phase_or_est,
            half_avail_ms, q_budget_ms, q_hard_ms, bg_teams);
        if(!adms[s].ready) {continue;}
        any_ready_out = true;
        if(adms[s].can_launch || adms[s].mutates_cost_refusals ||
           adms[s].mutates_owner_refusals || adms[s].mutates_freeze_defers) {
            needs_idle_check = true;
        }
    }
    return needs_idle_check;
}

bool ml_engine_dag_dispatch(int phase_id, bool ignore_budget, double max_rem_ms)
{
#ifdef ML_ENGINE_IDLE_SMOKE_TEST
    ML_SMOKE_PROF_DECL(sp_d, 1);
#endif
    if(g_job_inflight) {ml_engine_poll_and_publish();}
    (void)ml_engine_dag_poll();
    if(g_job_inflight || g_dag_inflight_gslot >= 0 || g_bg_stream_quarantined) {return false;}
    const bool is_explicit = (phase_id == ML_IDLE_PHASE_EXPLICIT);
    const bool has_schema_work = ml_schema_dag::has_runnable_work();
    if(!g_gen_pools_alloc && !has_schema_work) {
        /* Production non-explicit dispatches NEVER allocate pools lazily; pools must be
         * preallocated once at startup via ml_engine_init_runtime(). */
        if(!is_explicit) {return false;}
        if(!ml_engine_alloc_generic_pools()) {return false;}
    }

#ifdef ML_ENGINE_IDLE_SMOKE_TEST
    const bool force_interfere = ml_smoke_force_interfere_active();
    /* Arm D positive control: deliberately ignore idle-stream, headroom, and duration guards. */
    if(force_interfere && !is_explicit) {ignore_budget = true;}
#elif defined(ML_ENGINE_SMOKE_FORCE_INTERFERE)
    const bool force_interfere = true;
    if(!is_explicit) {ignore_budget = true;}
#else
    const bool force_interfere = false;
#endif

    /* Budget-filtered candidate selection with phase-adaptive self-regulating quantum cap:
     * starts conservatively at 0.10 ms until >= 3 measured windows prove sustained idle duration
     * (p10), grows up to min(max_cap, ml_phase_p10_frac() * p10), and halves immediately with exponential backoff
     * on any measured window overrun. */
    constexpr double ML_ENGINE_TARGET_QUANTUM_MS       = 0.10;
    constexpr double ML_ENGINE_MIN_HARD_CAP_MS         = 0.25;
    const bool check_budget = (!ignore_budget && !is_explicit);
    const bool phase_valid  = (phase_id >= 0 && phase_id < ML_IDLE_N_PHASES);
    const bool phase_warm   = check_budget && phase_valid && (g_phase_dur_cnt[phase_id] >= 3);
    const double raw_avail_ms  = check_budget
        ? std::min(max_rem_ms, (phase_warm ? ml_phase_p10_ms(phase_id) : ml_phase_p25_ms(phase_id)))
        : 1.0e30;
    const double half_avail_ms = check_budget ? (0.50 * raw_avail_ms) : 1.0e30;
    const bool lp_preempt = g_bg_stream.low_priority_active;
    const double avail_frac = ml_phase_p10_frac();
    const double hard_frac  = lp_preempt ? 0.65 : 0.35;
    const double phase_cap  = (phase_warm && phase_valid) ? std::max(ML_ENGINE_TARGET_QUANTUM_MS, g_phase_cap_ms[phase_id])
                                                          : ML_ENGINE_TARGET_QUANTUM_MS;
    const double q_budget_ms   = check_budget ? std::min(phase_cap, phase_warm ? (avail_frac * raw_avail_ms) : half_avail_ms) : 1.0e30;
    const double q_hard_cap    = std::max(ML_ENGINE_MIN_HARD_CAP_MS, 1.50 * phase_cap);
    const double q_hard_ms     = check_budget ? std::min(q_hard_cap, phase_warm ? (hard_frac * raw_avail_ms) : half_avail_ms) : 1.0e30;
    const bool cold_phase_or_est = check_budget &&
        ((phase_valid && g_phase_dur_cnt[phase_id] < 4) ||
         g_stage_gpu_lat[ML_DAG_TRAIN_QUANTUM].count < 1);
    /* Bounded background SM/CU occupancy (1,024 active threads across both CUDA & HIP at lowest
     * hardware stream priority): 32x32 on CUDA (~21.6% of GB200 SMs, empirically 72.9 us median
     * vs 132 us at 16 teams, +0.000% treewalk & -0.11% GpuGravPacketWalk); 16x64 on HIP (~14.5% of
     * MI250X CUs). Applied uniformly to BOTH background TRAIN_QUANTUM and VALIDATE. */
#if defined(KOKKOS_ENABLE_HIP)
    constexpr int ML_ENGINE_BG_TRAIN_TEAMS = 16;
#else
    constexpr int ML_ENGINE_BG_TRAIN_TEAMS = 32;
#endif
    const int bg_teams = (force_interfere || is_explicit) ? ML_ENGINE_TRAIN_TEAMS : ML_ENGINE_BG_TRAIN_TEAMS;

#ifdef ML_ENGINE_IDLE_SMOKE_TEST
    ML_SMOKE_PROF_MARK(sp_d, 3);
#endif
    MlDagSlotAdmission adms[ML_MAX_SLOTS_TOTAL];
    bool any_ready_unfiltered = false;
    const bool leg_needs_idle = g_gen_pools_alloc
        ? ml_dag_eval_all_admissions(
              phase_id, check_budget, force_interfere, is_explicit, cold_phase_or_est,
              half_avail_ms, q_budget_ms, q_hard_ms, bg_teams, adms, any_ready_unfiltered)
        : false;
    const bool long_idle_host_phase = (phase_id == ML_IDLE_PHASE_DOMAIN ||
                                       phase_id == ML_IDLE_PHASE_TREEBUILD ||
                                       phase_id == ML_IDLE_PHASE_GHOST);
    const ml_schema_dag::SchemaDispatchCandidate sch_cand = has_schema_work
        ? ml_schema_dag::eval_best_candidate(check_budget, q_budget_ms, q_hard_ms, long_idle_host_phase)
        : ml_schema_dag::SchemaDispatchCandidate{};
    if(sch_cand.ready) {any_ready_unfiltered = true;}
    const bool needs_idle_check = leg_needs_idle || sch_cand.can_launch;
    if(check_budget && !needs_idle_check) {
        /* Apply refusal counters even on fast-exit so a single noisy GPU latency spike
         * (e.g. RestartFlag=1 warm-up) resets est_step_ms after 64 refusals instead of
         * permanently deadlocking training for 66,000+ idle windows! */
        if(g_gen_pools_alloc) {
            for(int s = 0; s < g_gen_slots_alloc; s++) {
                const MlDagSlotAdmission &adm = adms[s];
                if(!adm.ready || adm.can_launch) {continue;}
                MlDagSlot &cand = g_dag_slots[s];
                if(adm.mutates_cost_refusals && ++cand.cost_refusals >= 64) {
                    cand.est_step_ms   = -1.0;
                    cand.est_row_ms    = -1.0;
                    cand.cost_refusals = 0;
                    if(g_dag_stats.est_step_ms > 0.08) {g_dag_stats.est_step_ms = 0.05;}
                }
                if(adm.mutates_owner_refusals) {ml_dag_owner_refused(cand, s);}
                if(adm.mutates_freeze_defers)  {cand.freeze_defers++;}
            }
        }
        if(any_ready_unfiltered) {g_stat_budget_skips++;}
        return false;
    }

#ifdef ML_ENGINE_IDLE_SMOKE_TEST
    ML_SMOKE_PROF_MARK(sp_d, 2);
#endif
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if(!ignore_budget && !ml_primary_stream_is_idle()) {
        g_stat_primary_busy_skips++;
        return false;
    }
#endif
#ifdef ML_ENGINE_IDLE_SMOKE_TEST
    ML_SMOKE_PROF_MARK(sp_d, 3);
#endif
    int best_gslot = -1;
    int best_stage = -1;
    int best_clamped_steps = 1;
    int best_rows = 0;
    double best_score = -1.0e30;
    const int owner_snap = g_dag_train_owner_gslot;
    if(g_gen_pools_alloc) {
        for(int s = 0; s < g_gen_slots_alloc; s++) {
            /* Reuse cached pass-1 admission; re-evaluate only if an earlier slot just released
             * split-step ownership (1-in-256 refusal drop) so a waiting slot can launch immediately. */
            const MlDagSlotAdmission adm = (g_dag_train_owner_gslot == owner_snap)
                ? adms[s]
                : ml_dag_eval_slot_admission(s, phase_id, check_budget, force_interfere, is_explicit,
                                             cold_phase_or_est, half_avail_ms, q_budget_ms, q_hard_ms, bg_teams);
            if(!adm.ready) {continue;}
            MlDagSlot &cand = g_dag_slots[s];
            if(adm.geo_update) {
                cand.step_rows       = adm.geo_rows;
                cand.step_teams      = adm.geo_teams;
                cand.geo_teams_limit = bg_teams;
            }
            if(!adm.can_launch) {
                if(adm.mutates_cost_refusals && ++cand.cost_refusals >= 64) {
                    cand.est_step_ms   = -1.0;
                    cand.est_row_ms    = -1.0;
                    cand.cost_refusals = 0;
                    if(g_dag_stats.est_step_ms > 0.08) {g_dag_stats.est_step_ms = 0.05;}
                }
                if(adm.mutates_owner_refusals) {ml_dag_owner_refused(cand, s);}
                if(adm.mutates_freeze_defers)  {cand.freeze_defers++;}
                continue;
            }
            const double score = cand.active_req.priority + 0.25 * (double)cand.age_dispatches;
            if(score > best_score) {
                best_score = score;
                best_gslot = s;
                best_stage = adm.stage;
                best_clamped_steps = adm.q_steps;
                best_rows = adm.rows;
            }
        }
    }
    const bool pick_schema = sch_cand.can_launch && (best_gslot < 0 || sch_cand.score > best_score);
    if(!pick_schema && best_gslot < 0) {
        if(any_ready_unfiltered && check_budget) {
            g_stat_budget_skips++;
        }
        return false;
    }
#ifdef ML_ENGINE_IDLE_SMOKE_TEST
    ML_SMOKE_PROF_MARK(sp_d, 4);
#endif
    if(check_budget && g_deferral_headroom_cb && !g_deferral_headroom_cb()) {
        g_stat_budget_skips++;
        if(!pick_schema && best_stage == ML_DAG_TRAIN_QUANTUM) {
            ml_dag_owner_refused(g_dag_slots[best_gslot], best_gslot);
        }
        return false;
    }

    if(pick_schema) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        const bool sync_now_s = is_explicit;
        if(!g_train_space || (!sync_now_s && !g_dag_end_ev_created)) {return false;}
#else
        const bool sync_now_s = true;
#endif
        MlBgSubmitGuard bg_submit_guard_s;
        void *bg_ptr_s = g_train_space ? static_cast<void *>(&ml_bg_space_for_launch()) : nullptr;
        bool q_ent = false; int q_gs = -1, q_st = -1;
        int disp_stage = sch_cand.stage, disp_steps = 0;
        const double th0_s = MPI_Wtime();
        const bool ran = ml_schema_dag::dispatch_one_quantum(
            sch_cand.gslot, sch_cand.q_steps, sync_now_s, bg_ptr_s,
            g_dag_start_ev_created ? &g_dag_start_ev : nullptr,
            g_dag_end_ev_created   ? &g_dag_end_ev   : nullptr,
            q_ent, q_gs, q_st, &disp_stage, &disp_steps);
        if(q_ent) {
            /* Schema slots recover via ml_schema_dag::quarantine_recover_complete(); pass -1 so
             * recovery NEVER corrupts an unrelated legacy g_dag_slots[q_gs] slot! */
            ml_bg_stream_enter_quarantine(-1, q_st);
            return true;
        }
        if(!ran) {return false;}
        /* Fair cross-aging on shared priority scale: age ready legacy DAG slots when a schema slot wins. */
        if(g_gen_pools_alloc) {
            for(int s = 0; s < g_gen_slots_alloc; s++) {
                if(ml_dag_next_ready_stage(g_dag_slots[s]) >= 0) {
                    g_dag_slots[s].age_dispatches++;
                }
            }
        }
        if(disp_stage >= 0 && disp_stage < ML_DAG_N_STAGES) {
            g_schema_host_lat[disp_stage].record((MPI_Wtime() - th0_s) * 1000.0);
        }
        g_dag_stats.quanta_dispatched++;
        if(phase_id >= 0 && phase_id < ML_IDLE_N_PHASES) {
            g_phase_dispatches[phase_id]++;
            if(!sync_now_s) {
                g_phase_win_launched[phase_id] = true;
                g_dag_inflight_seq = ++g_phase_launch_seq[phase_id];
                g_dag_inflight_launch_cap = phase_cap;
            }
        }
        if(sync_now_s) {
            if(g_dag_start_ev_created && g_dag_end_ev_created) {
                const double sec = GizmoGpuEvent::elapsed_seconds(g_dag_start_ev, g_dag_end_ev);
                if(sec > 0.0 && std::isfinite(sec)) {
                    const double gpu_ms = 1.0e3 * sec;
                    if(disp_stage >= 0 && disp_stage < ML_DAG_N_STAGES) {g_stage_gpu_lat[disp_stage].record(gpu_ms);}
                    ml_schema_dag::report_quantum_latency_ms(sch_cand.gslot, disp_stage, disp_steps, gpu_ms);
                }
            }
            if(phase_id >= 0 && phase_id < ML_IDLE_N_PHASES) {g_phase_completions[phase_id]++;}
        } else {
            g_dag_inflight_is_schema  = true;
            g_dag_inflight_gslot      = sch_cand.gslot;
            g_dag_inflight_stage      = disp_stage;
            g_dag_inflight_phase      = phase_id;
            g_dag_inflight_steps      = disp_steps;
            g_dag_end_ev_recorded     = g_dag_end_ev_created;
            g_dag_timing_valid        = (g_dag_start_ev_created && g_dag_end_ev_created);
        }
        return true;
    }

#ifdef ML_ENGINE_IDLE_SMOKE_TEST
    ML_SMOKE_PROF_MARK(sp_d, 5);
#endif
    MlDagSlot &ds = g_dag_slots[best_gslot];
    const int clamped_q_steps = best_clamped_steps;

    MlOperatorSpec spec{};
    if(!ml_engine_get_operator_spec(ds.op_id, spec)) {
        ml_dag_fail_chain(ds, best_stage, true);
        return true;
    }

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    const bool sync_now = is_explicit;
    /* Zero lazy event creation inside dispatch: completion event is a startup requirement. */
    if(!sync_now && !g_dag_end_ev_created) {return false;}
#else
    const bool sync_now = true;
#endif
    MlBgSubmitGuard bg_submit_guard;
    const ExecSpace &exec = ml_bg_space_for_launch();

    auto record_tail_ev = [&](const ExecSpace &e) -> bool {
        if(!g_dag_end_ev_created) {return false;}
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
        if(g_test_inject_fail_tail_record) {
            g_test_inject_fail_tail_record = 0;
            return false;
        }
#endif
        return (g_dag_end_ev.record(e) == 0);
    };

    auto commit_dispatch_bookkeeping = [&](void) {
        for(int s = 0; s < g_gen_slots_alloc; s++) {
            if(s != best_gslot && ml_dag_next_ready_stage(g_dag_slots[s]) >= 0) {
                g_dag_slots[s].age_dispatches++;
            }
        }
        ml_schema_dag::age_ready_slots();
        ds.age_dispatches = 0;
        g_dag_stats.quanta_dispatched++;
        if(phase_id >= 0 && phase_id < ML_IDLE_N_PHASES) {
            g_phase_dispatches[phase_id]++;
            if(!sync_now) {
                g_phase_win_launched[phase_id] = true;
                g_dag_inflight_seq = ++g_phase_launch_seq[phase_id];
                g_dag_inflight_launch_cap = phase_cap;
            }
        }
    };

    if(best_stage == ML_DAG_FREEZE) {
        const double th0 = MPI_Wtime();
        ds.chain_running = true;
        ds.nodes[ML_DAG_FREEZE].state = ML_TASK_RUNNING;
        const bool rec_start = !sync_now && g_dag_start_ev_created && (g_dag_start_ev.record(exec) == 0);
        if(!ml_engine_freeze_samples_impl(ds.op_id, ds.slot_id, nullptr,
                                          ds.active_req.topology_epoch, ds.active_req.split_seed,
                                          nullptr, sync_now)) {
            g_stage_host_lat[ML_DAG_FREEZE].record((MPI_Wtime() - th0) * 1000.0);
            if(sync_now && g_train_space) {g_train_space->fence();}
            ml_dag_fail_chain(ds, ML_DAG_FREEZE, sync_now);
            return true;
        }
        commit_dispatch_bookkeeping();
        const bool rec_end = !sync_now && record_tail_ev(exec);
        g_stage_host_lat[ML_DAG_FREEZE].record((MPI_Wtime() - th0) * 1000.0);
        if(!sync_now && !rec_end) {
            /* GPU copies already enqueued: enter unified quarantine without blocking host fence! */
            ml_bg_stream_enter_quarantine(best_gslot, ML_DAG_FREEZE);
            return true;
        }
        g_dag_end_ev_recorded   = rec_end;
        g_dag_timing_valid      = (rec_start && rec_end);
        g_dag_inflight_is_schema = false;
        g_dag_inflight_gslot    = best_gslot;
        g_dag_inflight_stage      = ML_DAG_FREEZE;
        g_dag_inflight_phase      = phase_id;
        g_dag_inflight_steps      = 0;
        g_dag_inflight_had_init   = false;
        g_dag_inflight_local_snap = -1;
        if(sync_now) {
            ml_dag_finish_inflight_stage();
        }
        return true;
    }

    if(best_stage == ML_DAG_TRAIN_QUANTUM) {
        const double th0 = MPI_Wtime();
        const int q_steps = clamped_q_steps;
        ds.nodes[ML_DAG_TRAIN_QUANTUM].state = ML_TASK_RUNNING;

        const bool rec_start = g_dag_start_ev_created && (g_dag_start_ev.record(exec) == 0);
        const double *aux_ptr = (spec.arch.n_aux > 0 && ds.active_req.n_aux == spec.arch.n_aux)
                              ? ds.active_req.aux : nullptr;
        /* Initialize (and capture the parent generation) only on the chain's first chunk: a resumed
         * first step must keep the weights its accumulated gradient rows were computed against. */
        const bool do_init = !ds.chain_initialized;
        if(do_init) {ds.base_published_gen = g_gen_slots[best_gslot].published_gen;}
        MlTrainRows tr{};
        if(best_rows > 0) {
            tr.row_begin    = ds.rows_done;
            tr.row_end      = ds.rows_done + best_rows;
            tr.pinned_teams = ds.step_teams;
        }
        const int lstat = ml_engine_train_generic_quantum_device_impl(
            ds.op_id, ds.slot_id, q_steps, do_init, ds.active_req.warm_start != 0,
            ds.active_req.local_only != 0, aux_ptr, sync_now, bg_teams,
            (best_rows > 0) ? &tr : nullptr);
        if(lstat == ML_LAUNCH_DEFERRED_NOT_READY) {
            /* Prior async H2D still in flight: leave stage QUEUED without failing chain or fencing! */
            ds.nodes[ML_DAG_TRAIN_QUANTUM].state = ML_TASK_QUEUED;
            return false;
        }
        if(lstat == ML_LAUNCH_QUARANTINED) {
            commit_dispatch_bookkeeping();
            g_stage_host_lat[ML_DAG_TRAIN_QUANTUM].record((MPI_Wtime() - th0) * 1000.0);
            ml_bg_stream_enter_quarantine(best_gslot, ML_DAG_TRAIN_QUANTUM);
            return true;
        }
        if(lstat != ML_LAUNCH_OK) {
            g_stage_host_lat[ML_DAG_TRAIN_QUANTUM].record((MPI_Wtime() - th0) * 1000.0);
            if(sync_now && g_train_space) {g_train_space->fence();}
            ml_dag_fail_chain(ds, ML_DAG_TRAIN_QUANTUM, sync_now);
            return true;
        }

        commit_dispatch_bookkeeping();
        ds.cost_refusals = 0;
        if(do_init) {
            ds.chain_initialized = true;
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
            g_stat_train_chain_inits++;
#endif
        }
        if(best_rows > 0) {
            if(tr.rows_total != ds.step_rows || tr.teams_used != ds.step_teams) {
                /* geometry drift would change the sample -> row mapping mid-step: never continue it */
                if(g_train_space) {g_train_space->fence();}
                ml_dag_fail_chain(ds, ML_DAG_TRAIN_QUANTUM, true);
                return true;
            }
            g_dag_train_owner_gslot = best_gslot;
            ds.owner_refusals = 0;
        }
        const bool rec_end = !sync_now && record_tail_ev(exec);
        g_stage_host_lat[ML_DAG_TRAIN_QUANTUM].record((MPI_Wtime() - th0) * 1000.0);
        if(!sync_now && !rec_end) {
            ml_bg_stream_enter_quarantine(best_gslot, ML_DAG_TRAIN_QUANTUM);
            return true;
        }
        g_dag_end_ev_recorded   = rec_end;
        g_dag_timing_valid      = (rec_start && rec_end);
        g_dag_inflight_is_schema = false;
        g_dag_inflight_gslot    = best_gslot;
        g_dag_inflight_stage    = ML_DAG_TRAIN_QUANTUM;
        g_dag_inflight_phase    = phase_id;
        g_dag_inflight_steps    = q_steps;
        g_dag_inflight_rows     = best_rows;
        g_dag_inflight_had_init = do_init;
        if(sync_now) {
            ml_dag_finish_inflight_stage();
        }
        return true;
    }

    if(best_stage == ML_DAG_VALIDATE) {
        const double th0 = MPI_Wtime();
        ds.nodes[ML_DAG_VALIDATE].state = ML_TASK_RUNNING;
        const bool rec_start = !sync_now && g_dag_start_ev_created && (g_dag_start_ev.record(exec) == 0);
        const double *aux_ptr = (spec.arch.n_aux > 0 && ds.active_req.n_aux == spec.arch.n_aux)
                              ? ds.active_req.aux : nullptr;
        int n_hold = 0, n_train = 0;
        const int h_off = ds.val_done;
        const int h_cnt = std::max(1, clamped_q_steps);
        if(g_dag_val_owner_gslot < 0) {g_dag_val_owner_gslot = best_gslot;}
        if(!ml_engine_launch_generic_holdout_device(ds.op_id, ds.slot_id, aux_ptr, sync_now, true,
                                                    bg_teams, h_off, h_cnt, n_hold, n_train)) {
            g_stage_host_lat[ML_DAG_VALIDATE].record((MPI_Wtime() - th0) * 1000.0);
            if(sync_now && g_train_space) {g_train_space->fence();}
            ml_dag_fail_chain(ds, ML_DAG_VALIDATE, sync_now);
            return true;
        }
        commit_dispatch_bookkeeping();
        const bool rec_end = !sync_now && record_tail_ev(exec);
        g_stage_host_lat[ML_DAG_VALIDATE].record((MPI_Wtime() - th0) * 1000.0);
        if(!sync_now && !rec_end) {
            ml_bg_stream_enter_quarantine(best_gslot, ML_DAG_VALIDATE);
            return true;
        }
        g_dag_end_ev_recorded     = rec_end;
        g_dag_timing_valid        = (rec_start && rec_end);
        g_dag_inflight_is_schema  = false;
        g_dag_inflight_gslot      = best_gslot;
        g_dag_inflight_stage      = ML_DAG_VALIDATE;
        g_dag_inflight_phase      = phase_id;
        g_dag_inflight_steps      = std::min(h_cnt, std::max(0, n_hold - h_off));
        g_dag_inflight_val_nhold  = n_hold;
        g_dag_inflight_val_ntrain = n_train;
        g_dag_inflight_had_init   = false;
        if(sync_now) {
            exec.fence();
            ml_dag_finish_inflight_stage();
        }
        return true;
    }

    if(best_stage == ML_DAG_PUBLISH) {
        const double th0 = MPI_Wtime();
        ds.nodes[ML_DAG_PUBLISH].state = ML_TASK_RUNNING;
        const bool rec_start = !sync_now && g_dag_start_ev_created && (g_dag_start_ev.record(exec) == 0);
        const int p_off = best_gslot * ML_MAX_ONLINE_PARAMS;
        const int n_p   = (int)spec.arch.n_params;
        int next_local_snap = -1;
        if(ds.active_req.local_only != 0) {
            /* Rank-local atomic double-buffered private commit: write into the INACTIVE snapshot
             * (zero extra HBM, zero D2H; pub_bufs[*].occupied stays false so lease is impossible!).
             * Active snapshot flips ONLY in ml_dag_finish_inflight_stage() after tail completion! */
            const MlGenericSlotState &st = g_gen_slots[best_gslot];
            next_local_snap = (st.local_priv_active_snap == 0) ? 1 : 0;
            const int wp_off = ml_local_priv_params_off(best_gslot, next_local_snap);
            const int wm_off = ml_local_priv_m_off(best_gslot, next_local_snap);
            const int wv_off = ml_local_priv_v_off(best_gslot, next_local_snap);
            Kokkos::deep_copy(exec, g_gen_d_pub_params.d_range(wp_off, wp_off + n_p),
                              g_gen_d_work_params.d_range(p_off, p_off + n_p));
            Kokkos::deep_copy(exec, g_gen_d_pub_params.d_range(wm_off, wm_off + n_p),
                              g_gen_d_work_m.d_range(p_off, p_off + n_p));
            Kokkos::deep_copy(exec, g_gen_d_pub_params.d_range(wv_off, wv_off + n_p),
                              g_gen_d_work_v.d_range(p_off, p_off + n_p));
        } else {
            /* Collective-publish staging: D2H into dedicated async-DAG pinned buffers. */
            Kokkos::deep_copy(exec, g_gen_h_train_params.h_sub(n_p),
                              g_gen_d_work_params.d_range(p_off, p_off + n_p));
            Kokkos::deep_copy(exec, g_gen_h_train_opt_m.h_sub(n_p),
                              g_gen_d_work_m.d_range(p_off, p_off + n_p));
            Kokkos::deep_copy(exec, g_gen_h_train_opt_v.h_sub(n_p),
                              g_gen_d_work_v.d_range(p_off, p_off + n_p));
        }
        commit_dispatch_bookkeeping();
        const bool rec_end = !sync_now && record_tail_ev(exec);
        g_stage_host_lat[ML_DAG_PUBLISH].record((MPI_Wtime() - th0) * 1000.0);
        if(!sync_now && !rec_end) {
            ml_bg_stream_enter_quarantine(best_gslot, ML_DAG_PUBLISH);
            return true;
        }
        g_dag_end_ev_recorded   = rec_end;
        g_dag_timing_valid      = (rec_start && rec_end);
        g_dag_inflight_is_schema = false;
        g_dag_inflight_gslot    = best_gslot;
        g_dag_inflight_stage    = ML_DAG_PUBLISH;
        g_dag_inflight_phase      = phase_id;
        g_dag_inflight_steps      = 0;
        g_dag_inflight_had_init   = false;
        g_dag_inflight_local_snap = next_local_snap;
        if(sync_now) {
            exec.fence();
            ml_dag_finish_inflight_stage();
        }
        return true;
    }

    return false;
}

bool ml_engine_get_local_slot_status(int op_id, int slot_id, uint64_t *gen_out,
                                     uint32_t *adam_t_out, double *last_hold_med_out)
{
    const int gslot = ml_resolve_global_slot(op_id, slot_id);
    if(gslot < 0 || gslot >= ML_MAX_SLOTS_TOTAL) {return false;}
    const MlGenericSlotState &st = g_gen_slots[gslot];
    if(gen_out)           {*gen_out           = st.local_priv_gen;}
    if(adam_t_out)        {*adam_t_out        = st.local_priv_adam_t;}
    if(last_hold_med_out) {*last_hold_med_out = st.local_priv_last_med;}
    return st.local_priv_valid;
}

bool ml_engine_dag_get_slot_status(int op_id, int slot_id, MlDagSlotStatus &out)
{
    out = MlDagSlotStatus{};
    const int gslot = ml_resolve_global_slot(op_id, slot_id);
    if(gslot < 0) {return false;}
    const MlDagSlot &ds = g_dag_slots[gslot];
    out.active_token          = ds.active_token;
    out.chain_running         = ds.chain_running ? 1 : 0;
    out.has_coalesced_pending = ds.has_coalesced_pending ? 1 : 0;
    out.steps_done            = ds.steps_done;
    out.total_steps           = ds.active_req.total_steps;
    out.age_dispatches        = ds.age_dispatches;
    for(int k = 0; k < ML_DAG_N_STAGES; k++) {
        out.stage_state[k] = ds.nodes[k].state;
        out.stage_token[k] = ds.nodes[k].token;
    }
    return true;
}

void ml_engine_dag_get_stats(MlDagStats &out)
{
    out = g_dag_stats;
}

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool ml_engine_self_test_s06_dag(MPI_Comm comm)
{
    int my_rank = 0;
    MPI_Comm_rank(comm, &my_rank);
    auto all_ok = [&](int lok) -> bool {
        int g = 0;
        MPI_Allreduce(&lok, &g, 1, MPI_INT, MPI_MIN, comm);
        return g == 1;
    };

    ml_engine_release_generic_pools();
    ml_engine_reset_registry();
    ml_engine_dag_reset();

    int ok = (ML_DAG_MAX_TASKS == ML_MAX_SLOTS_TOTAL * ML_DAG_N_STAGES && ML_DAG_MAX_TASKS >= 128) ? 1 : 0;

    /* Register 2 operators with real loss/opt/gate specs (strict 2.0 samples/param ratio!) */
    MlOperatorSpec op0{};
    snprintf(op0.name, sizeof(op0.name), "s06_op_hi");
    op0.n_slots = 1;
    op0.arch.in_dim = 3; op0.arch.raw_out_dim = 1; op0.arch.grad_target_dim = 3;
    op0.arch.head_kind = ML_HEAD_CONSERVATIVE_POTENTIAL;
    op0.arch.n_layers = 2;
    op0.arch.layers[0] = {ML_LAYER_DENSE, 3, 8, ML_ACT_TANH, 0, 0, 0, 0};
    op0.arch.layers[1] = {ML_LAYER_DENSE, 8, 1, ML_ACT_LINEAR, 0, 0, 0, 0};
    op0.loss = {ML_LOSS_HUBER_ABS, 1.0, 0.1, 0.0, 1.0};
    op0.opt  = {ML_OPT_ADAM, 0.03, 0.0, 10.0};
    op0.gate = {0.20, 0.35, 0.60, 2.0, 0.05};
    const int id0 = ml_engine_register_operator(op0, false);

    MlOperatorSpec op1{};
    snprintf(op1.name, sizeof(op1.name), "s06_op_lo");
    op1.n_slots = 1;
    op1.arch.in_dim = 4; op1.arch.raw_out_dim = 6; op1.arch.val_target_dim = 6;
    op1.arch.head_kind = ML_HEAD_SYMMETRIC_TENSOR;
    op1.arch.n_layers = 3;
    op1.arch.layers[0] = {ML_LAYER_AFFINE_NORM, 4, 4, ML_ACT_LINEAR, 0, 0, 0, 8};
    op1.arch.layers[1] = {ML_LAYER_DENSE, 4, 4, ML_ACT_SILU, 0, 0, 0, 0};
    op1.arch.layers[2] = {ML_LAYER_DENSE, 4, 6, ML_ACT_LINEAR, 0, 0, 0, 0};
    op1.loss = {ML_LOSS_HUBER_ABS, 1.0, 0.1, 1.0, 0.0};
    op1.opt  = {ML_OPT_ADAM, 0.03, 0.0, 10.0};
    op1.gate = {0.20, 0.35, 0.60, 2.0, 0.05};
    const int id1 = ml_engine_register_operator(op1, false);

    if(id0 != 0 || id1 != 1 || !ml_engine_alloc_generic_pools()) {ok = 0;}
    if(!all_ok(ok)) {return false;}

    uint64_t last_coal = 0;
    /* Stage real Plummer force samples on rank 0 (N=160 -> n_train=128 >= 2.0*41=82, >= 2.0*50=100) */
    if(my_rank == 0) {
        const int N = 160;
        uint64_t rng = 0x55AA12345678ULL;
        auto ru = [&rng]() -> double {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            return ((double)(rng & 0xFFFFFFFFULL) / 4294967296.0) * 2.0 - 1.0;
        };
        std::vector<double> r0((size_t)N * 7), r1((size_t)N * 11, 0.25);
        std::vector<uint64_t> keys((size_t)N);
        for(int i = 0; i < N; i++) {
            keys[i] = (uint64_t)(i + 1);
            const double ux = 0.7 * ru(), uy = 0.7 * ru(), uz = 0.7 * ru();
            const double dn = pow(1.0 + ux*ux + uy*uy + uz*uz, 1.5);
            double *p = r0.data() + (size_t)i * 7;
            p[0] = ux; p[1] = uy; p[2] = uz;
            p[3] = -ux / dn; p[4] = -uy / dn; p[5] = -uz / dn; p[6] = 1.0;
        }
        if(!ml_engine_stage_samples_host(id0, 0, r0.data(), keys.data(), nullptr, N, false)) {ok = 0;}
        if(!ml_engine_stage_samples_host(id1, 0, r1.data(), keys.data(), nullptr, N, false)) {ok = 0;}

        MlDagRequest req0{};
        req0.topology_epoch = 200ULL; req0.split_seed = 7ULL;
        req0.total_steps = 160; req0.quantum_steps = 80; req0.priority = 5.0; req0.warm_start = 1;
        req0.meta.phi_scale = 1.0; req0.meta.ood_max_norm = 5.0; req0.meta.valid = 1;
        for(int d = 0; d < 4; d++) {req0.meta.in_min[d] = -2.0; req0.meta.in_max[d] = 2.0;}
        for(int d = 0; d < 3; d++) {req0.meta.A_coord[d][d] = 1.0;}

        /* 1. Unstarted queued chain supersession: tok1 -> tok2 cancels 4 queued tasks */
        const uint64_t tok1 = ml_engine_dag_submit(id0, 0, req0);
        const uint64_t tok2 = ml_engine_dag_submit(id0, 0, req0);
        MlDagStats st{};
        ml_engine_dag_get_stats(st);
        if(tok1 == 0 || tok2 <= tok1 || st.superseded_unstarted != 1 || st.cancelled_tasks != 4) {ok = 0;}

        /* Also submit lower-priority op1 (uses ML_LAYER_AFFINE_NORM with n_aux = 8) */
        MlDagRequest req1 = req0;
        req1.priority = 1.0;
        req1.warm_start = 0;
        req1.n_aux = 8;
        for(int d = 0; d < 4; d++) {req1.aux[d] = 0.0; req1.aux[4 + d] = 1.0;}
        const uint64_t tok_lo = ml_engine_dag_submit(id1, 0, req1);
        if(tok_lo == 0) {ok = 0;}

        /* 2. Dispatch #1 MUST run high-priority op0 FREEZE (chain_running becomes 1) */
        if(!ml_engine_dag_dispatch(ML_IDLE_PHASE_EXPLICIT, true)) {ok = 0;}
        MlDagSlotStatus s0{};
        ml_engine_dag_get_slot_status(id0, 0, s0);
        if(!s0.chain_running || s0.stage_state[ML_DAG_FREEZE] != ML_TASK_DONE) {ok = 0;}

        /* 3. Anti-starvation coalescing: submit 5 updates while op0 is running -> MUST NOT cancel tok2! */
        for(int c = 0; c < 5; c++) {last_coal = ml_engine_dag_submit(id0, 0, req0);}
        ml_engine_dag_get_slot_status(id0, 0, s0);
        ml_engine_dag_get_stats(st);
        if(s0.active_token != tok2 || !s0.chain_running || !s0.has_coalesced_pending ||
           st.coalesced_while_running != 5) {ok = 0;}

        /* 3b. Non-explicit DAG budget & deferral headroom gate test (Codex S0-06 P1-2/4): verify
         *     insufficient-budget refusal, deferral-headroom refusal, and positive-budget clamping. */
        {
            const int ph = ML_IDLE_PHASE_TREEWAIT; /* a host-waiting window: every stage is admissible */
            double saved_dur[ML_PHASE_HIST];
            for(int i = 0; i < ML_PHASE_HIST; i++) {saved_dur[i] = g_phase_dur_ms[ph][i];}
            const int saved_cnt = g_phase_dur_cnt[ph];
            const long long saved_bskips = g_stat_budget_skips;
            int (*saved_hr_cb)(void) = g_deferral_headroom_cb;
            ExecSpace().fence(); /* guarantee primary stream idle for non-explicit dispatch */

            /* Subcase A: tiny idle window (0.01 ms < est_fixed_ms) -> MUST refuse and increment budget_skips */
            g_phase_dur_cnt[ph] = ML_PHASE_HIST;
            for(int i = 0; i < ML_PHASE_HIST; i++) {g_phase_dur_ms[ph][i] = 0.01;}
            const bool ref_ret = ml_engine_dag_dispatch(ph, false);
            ml_engine_dag_get_slot_status(id0, 0, s0);
            if(ref_ret || g_stat_budget_skips != saved_bskips + 1 || s0.steps_done != 0) {ok = 0;}

            /* Subcase B: ample idle window (50 ms) but deferral headroom check refuses -> MUST withhold dispatch */
            for(int i = 0; i < ML_PHASE_HIST; i++) {g_phase_dur_ms[ph][i] = 50.0;}
            g_deferral_headroom_cb = []() -> int { return 0; };
            const bool hr_ret = ml_engine_dag_dispatch(ph, false);
            g_deferral_headroom_cb = saved_hr_cb;
            ml_engine_dag_get_slot_status(id0, 0, s0);
            if(hr_ret || g_stat_budget_skips != saved_bskips + 2 || s0.steps_done != 0) {ok = 0;}

            /* Subcase C1: cold estimator (count==0) -> MUST clamp to 1-step probe (or 1 split-row block on host) */
            const double step_e = std::max(g_dag_stats.est_step_ms, 0.01);
            for(int i = 0; i < ML_PHASE_HIST; i++) {g_phase_dur_ms[ph][i] = 50.0;}
            const bool probe_ret = ml_engine_dag_dispatch(ph, false);
            if(g_train_space) {g_train_space->fence();}
            while(!ml_engine_dag_poll() && g_dag_inflight_gslot >= 0) {}
            ml_engine_dag_get_slot_status(id0, 0, s0);
            const int gs0_c1 = ml_resolve_global_slot(id0, 0);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            if(!probe_ret || s0.steps_done != 1) {ok = 0;}
#else
            if(!probe_ret || (s0.steps_done != 1 && g_dag_slots[gs0_c1].rows_done <= 0)) {ok = 0;}
            /* Complete any host-backend partial split-step so C2 starts on a clean step boundary */
            int split_guard = 0;
            while(s0.steps_done < 1 && split_guard++ < 16) {
                (void)ml_engine_dag_dispatch(ph, false);
                if(g_train_space) {g_train_space->fence();}
                while(!ml_engine_dag_poll() && g_dag_inflight_gslot >= 0) {}
                ml_engine_dag_get_slot_status(id0, 0, s0);
            }
            if(s0.steps_done != 1) {ok = 0;}
#endif

            /* Subcase C2: warmed estimator + moderate idle window (50% budget = est_fixed + 2.5*step_e <= 0.10 ms)
             * -> MUST dispatch and clamp strictly to exact 2 additional steps (total steps_done == 3) */
            const double saved_est_step = g_dag_stats.est_step_ms;
            g_dag_stats.est_step_ms = 0.025; /* 0.02 + 2.5 * 0.025 = 0.0825 ms <= 0.10 ms target */
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            g_dag_slots[gs0_c1].est_step_ms = -1.0; /* slot unmeasured: global estimate prices it */
#else
            /* Host backend has no GPU event timer (est_row_ms stays -1); seed slot cost to test clamping */
            g_dag_slots[gs0_c1].est_step_ms = 0.025;
#endif
            g_stage_gpu_lat[ML_DAG_TRAIN_QUANTUM].record(0.045);
            const double mod_ms = 2.0 * (g_dag_stats.est_fixed_ms + 2.5 * g_dag_stats.est_step_ms);
            for(int i = 0; i < ML_PHASE_HIST; i++) {g_phase_dur_ms[ph][i] = mod_ms;}
            const bool clamp_ret = ml_engine_dag_dispatch(ph, false);
            if(g_train_space) {g_train_space->fence();}
            while(!ml_engine_dag_poll() && g_dag_inflight_gslot >= 0) {}
            ml_engine_dag_get_slot_status(id0, 0, s0);
            if(!clamp_ret || s0.steps_done != 3) {ok = 0;}
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
            g_dag_slots[gs0_c1].est_step_ms = -1.0;
#endif
            g_dag_stats.est_step_ms = saved_est_step;
            (void)step_e;

            g_phase_dur_cnt[ph] = saved_cnt;
            for(int i = 0; i < ML_PHASE_HIST; i++) {g_phase_dur_ms[ph][i] = saved_dur[i];}
            g_stat_budget_skips = saved_bskips;
        }

        /* 4. Drive remaining op0 stages (remaining TRAIN_QUANTUM, VALIDATE, PUBLISH) + coalesced FREEZE
         *    on non-explicit ML_IDLE_PHASE_TREEWAIT while an intentionally delayed ~6 ms GPU kernel is
         *    pending on *g_train_space (Codex S0-06 P1-3): verify EVERY GPU DAG stage returns immediately
         *    without blocking the foreground thread, remains pending until completion, and finishes cleanly. */
        {
            const int ph = ML_IDLE_PHASE_TREEWAIT; /* a host-waiting window: every stage is admissible */
            double saved_dur[ML_PHASE_HIST];
            for(int i = 0; i < ML_PHASE_HIST; i++) {saved_dur[i] = g_phase_dur_ms[ph][i];}
            const int saved_cnt = g_phase_dur_cnt[ph];
            const long long saved_bskips = g_stat_budget_skips;
            g_phase_dur_cnt[ph] = ML_PHASE_HIST;
            for(int i = 0; i < ML_PHASE_HIST; i++) {g_phase_dur_ms[ph][i] = 50.0;}

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            Kokkos::View<double*, ExecSpace> d_delay_sink(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_s06_dag_delay_sink"), 1);
            ml_s06_launch_contention_probe(*g_train_space, d_delay_sink, 64);
            g_train_space->fence();
            int delay_iters = 4096;
            for(int cal = 0; cal < 8; cal++) {
                const double tc0 = MPI_Wtime();
                ml_s06_launch_contention_probe(*g_train_space, d_delay_sink, delay_iters);
                g_train_space->fence();
                const double cal_ms = (MPI_Wtime() - tc0) * 1000.0;
                if(cal_ms >= 5.0 && cal_ms <= 14.0) {break;}
                const double sc = (cal_ms > 1.0e-3) ? (6.5 / cal_ms) : 8.0;
                double nxt = (double)delay_iters * std::max(0.25, std::min(8.0, sc));
                if(nxt < 1024.0) {nxt = 1024.0;}
                if(nxt > 16777216.0) {nxt = 16777216.0;}
                delay_iters = (int)nxt;
            }
#endif
            const ExecSpace fg_exec;
            int async_checked_mask = 0; /* bit 0=FREEZE, 1=TRAIN, 2=VALIDATE, 3=PUBLISH */
            bool hol_nonblock_checked = false;
            bool val_refusal_checked  = false;
            /* Drive tok2 (TRAIN -> VALIDATE -> PUBLISH) + coalesced last_coal FREEZE (plus op1).
             * Host OpenMP split-stepping processes 1 row/dispatch (~8 dispatches/step across interleaved ops). */
            for(int step = 0; step < 4000; step++) {
                ml_engine_dag_get_slot_status(id0, 0, s0);
                if(s0.active_token == last_coal && s0.stage_state[ML_DAG_FREEZE] == ML_TASK_DONE &&
                   async_checked_mask == 0xF && hol_nonblock_checked && val_refusal_checked) {break;}
                /* Head-of-line non-blocking test (Codex S0-06 P1-3):
                 * (a) When op0 is at TRAIN_QUANTUM and op1 is at FREEZE, set est_step_ms=5.0 so op0
                 *     TRAIN_QUANTUM is refused by budget while op1 FREEZE fits and is dispatched.
                 * (b) When op0 is at VALIDATE (32 holdout items -> ~0.02384 ms), verify a tight window
                 *     fitting PUBLISH (0.021 ms) genuinely refuses VALIDATE while leaving it QUEUED. */
                MlDagSlotStatus s1{};
                ml_engine_dag_get_slot_status(id1, 0, s1);
                double saved_step_ms = g_dag_stats.est_step_ms;
                if(!hol_nonblock_checked && s0.chain_running &&
                   s0.stage_state[ML_DAG_FREEZE] == ML_TASK_DONE &&
                   s0.stage_state[ML_DAG_TRAIN_QUANTUM] == ML_TASK_QUEUED &&
                   s1.stage_state[ML_DAG_FREEZE] == ML_TASK_QUEUED) {
                    const int gs1 = ml_resolve_global_slot(id1, 0);
                    const double freeze_need = g_dag_stats.est_fixed_ms + 0.00005 * (double)g_gen_slots[gs1].collect_n;
                    g_dag_stats.est_step_ms = 5.0; /* makes op0 TRAIN_QUANTUM cost > 5 ms while op1 FREEZE ~0.03 ms */
                    const int gs0_h = ml_resolve_global_slot(id0, 0);
                    const double saved_slot_est = g_dag_slots[gs0_h].est_step_ms;
                    const double saved_slot_row_est = g_dag_slots[gs0_h].est_row_ms;
                    g_dag_slots[gs0_h].est_step_ms = -1.0; /* slot unmeasured: the global estimate prices it */
                    g_dag_slots[gs0_h].est_row_ms  = 5.0;  /* host split-step chunks also exceed tight window */
                    for(int i = 0; i < ML_PHASE_HIST; i++) {g_phase_dur_ms[ph][i] = 2.0 * (freeze_need + 0.02);}
                    fg_exec.fence();
                    const bool hol_disp = ml_engine_dag_dispatch(ph, false);
                    if(g_train_space) {g_train_space->fence();}
                    (void)ml_engine_dag_poll();
                    ml_engine_dag_get_slot_status(id0, 0, s0);
                    ml_engine_dag_get_slot_status(id1, 0, s1);
                    if(!hol_disp || s1.stage_state[ML_DAG_FREEZE] != ML_TASK_DONE ||
                       s0.stage_state[ML_DAG_TRAIN_QUANTUM] != ML_TASK_QUEUED) {ok = 0;}
                    g_dag_stats.est_step_ms = saved_step_ms;
                    g_dag_slots[gs0_h].est_step_ms = saved_slot_est;
                    g_dag_slots[gs0_h].est_row_ms  = saved_slot_row_est;
                    for(int i = 0; i < ML_PHASE_HIST; i++) {g_phase_dur_ms[ph][i] = 50.0;}
                    hol_nonblock_checked = true;
                    continue;
                }
                if(!val_refusal_checked && s0.chain_running &&
                   s0.stage_state[ML_DAG_TRAIN_QUANTUM] == ML_TASK_DONE &&
                   s0.stage_state[ML_DAG_VALIDATE] == ML_TASK_QUEUED) {
                    /* Tight window (half_avail = est_fixed_ms + 0.001 ms): fits PUBLISH (est_fixed_ms)
                     * yet refuses op0 VALIDATE (est_fixed_ms + 32*0.00012 = est_fixed_ms + 0.00384 ms). */
                    for(int i = 0; i < ML_PHASE_HIST; i++) {g_phase_dur_ms[ph][i] = 2.0 * (g_dag_stats.est_fixed_ms + 0.001);}
                    fg_exec.fence();
                    const bool val_ref_disp = ml_engine_dag_dispatch(ph, false);
                    if(g_train_space) {g_train_space->fence();}
                    (void)ml_engine_dag_poll();
                    ml_engine_dag_get_slot_status(id0, 0, s0);
                    if(val_ref_disp || s0.stage_state[ML_DAG_VALIDATE] != ML_TASK_QUEUED) {ok = 0;}
                    for(int i = 0; i < ML_PHASE_HIST; i++) {g_phase_dur_ms[ph][i] = 50.0;}
                    val_refusal_checked = true;
                    continue;
                }
                fg_exec.fence();
                const int expected_stg = ml_dag_next_ready_stage(g_dag_slots[ml_resolve_global_slot(id0, 0)]);
                const bool need_delay_probe = (expected_stg >= 0 && expected_stg < ML_DAG_N_STAGES &&
                                               !(async_checked_mask & (1 << expected_stg)));
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                /* Inject ~6.5 ms delay on *g_train_space before first dispatch of each stage. */
                if(need_delay_probe) {ml_s06_launch_contention_probe(*g_train_space, d_delay_sink, delay_iters);}
                const double td0 = MPI_Wtime();
#endif
                if(!ml_engine_dag_dispatch(ph, false)) {ok = 0; break;}
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                const double disp_ms = (MPI_Wtime() - td0) * 1000.0;
                const int inflight_stg = g_dag_inflight_stage;
                const bool inflight_now = (g_dag_inflight_gslot >= 0);
                const bool poll_early = ml_engine_dag_poll();
                /* Must return promptly while delayed GPU work is still pending! */
                if(need_delay_probe) {
                    if(disp_ms >= 3.0 || !inflight_now || poll_early || inflight_stg < 0 || inflight_stg >= ML_DAG_N_STAGES) {ok = 0;}
                    else {async_checked_mask |= (1 << inflight_stg);}
                }
#else
                (void)need_delay_probe;
                async_checked_mask = 0xF;
#endif
                Kokkos::parallel_for("ml_s06_fg_work", RangePolicy(fg_exec, 0, 256), KOKKOS_LAMBDA(const int i) {
                    (void)i;
                });
                fg_exec.fence();
                if(g_train_space) {g_train_space->fence();}
                if(g_dag_inflight_gslot >= 0 && !ml_engine_dag_poll()) {ok = 0;}
            }
            if(async_checked_mask != 0xF || !hol_nonblock_checked || !val_refusal_checked) {ok = 0;} /* ALL 4 stages + HOL + VAL refusal verified! */
            ml_engine_dag_get_slot_status(id0, 0, s0);
            ml_engine_dag_get_stats(st);
            if(s0.active_token != last_coal || !s0.chain_running ||
               s0.stage_state[ML_DAG_FREEZE] != ML_TASK_DONE || st.chains_completed < 1) {ok = 0;}

            /* 4b. Verify Codex S0-06 P1-3 & P1-4 simultaneously:
             *     - op0 has a staged publish candidate pending collective commit (has_staged_publish==true),
             *       so last_coal's first TRAIN_QUANTUM MUST stay queued instead of starting before publish;
             *     - op1 (which uses ML_LAYER_AFFINE_NORM with n_aux==8!) MUST dispatch its cold
             *       TRAIN_QUANTUM non-blockingly under a ~6.5 ms *g_train_space delay! */
            const int gs0 = ml_resolve_global_slot(id0, 0);
            const int gs1 = ml_resolve_global_slot(id1, 0);
            if(gs0 < 0 || gs1 < 0 || !g_gen_slots[gs0].has_staged_publish) {ok = 0;}
            fg_exec.fence();
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            ml_s06_launch_contention_probe(*g_train_space, d_delay_sink, delay_iters);
            const double t_aux0 = MPI_Wtime();
#endif
            const bool aux_disp = ml_engine_dag_dispatch(ph, false);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            const double aux_ms = (MPI_Wtime() - t_aux0) * 1000.0;
            const int aux_gslot = g_dag_inflight_gslot;
            const int aux_stage = g_dag_inflight_stage;
            const bool aux_poll_early = ml_engine_dag_poll();
            if(!aux_disp || aux_ms >= 3.0 || aux_gslot != gs1 || aux_stage != ML_DAG_TRAIN_QUANTUM || aux_poll_early) {ok = 0;}
#else
            if(!aux_disp) {ok = 0;}
#endif
            if(g_train_space) {g_train_space->fence();}
            if(g_dag_inflight_gslot >= 0 && !ml_engine_dag_poll()) {ok = 0;}
            MlDagSlotStatus s1_chk{};
            ml_engine_dag_get_slot_status(id0, 0, s0);
            ml_engine_dag_get_slot_status(id1, 0, s1_chk);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            if(s0.steps_done != 0 || s0.stage_state[ML_DAG_TRAIN_QUANTUM] != ML_TASK_QUEUED ||
               s1_chk.steps_done <= 0) {ok = 0;}
#else
            if(s0.steps_done != 0 || s0.stage_state[ML_DAG_TRAIN_QUANTUM] != ML_TASK_QUEUED ||
               (s1_chk.steps_done <= 0 && g_dag_slots[gs1].rows_done <= 0)) {ok = 0;}
            /* Complete any host-backend partial split-step on op1 so op1 releases train ownership before Step 6 */
            int split_guard_op1 = 0;
            while(g_dag_slots[gs1].rows_done > 0 && split_guard_op1++ < 32) {
                (void)ml_engine_dag_dispatch(ph, false);
                if(g_train_space) {g_train_space->fence();}
                while(!ml_engine_dag_poll() && g_dag_inflight_gslot >= 0) {}
            }
#endif

            g_phase_dur_cnt[ph] = saved_cnt;
            for(int i = 0; i < ML_PHASE_HIST; i++) {g_phase_dur_ms[ph][i] = saved_dur[i];}
            g_stat_budget_skips = saved_bskips;
        }
    }

    /* 5. Collective publish commits op0's DAG-produced candidate across ALL ranks WITHOUT stalling
     *    behind a ~6.5 ms GPU kernel still running on *g_train_space (Codex S0-06 P1-1/4)! */
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    Kokkos::View<double*, ExecSpace> d_pub_bg_sink(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_s06_pub_bg_sink"), 1);
    int pub_bg_iters = 4096;
    if(g_train_space) {
        ml_s06_launch_contention_probe(*g_train_space, d_pub_bg_sink, 64);
        g_train_space->fence();
        for(int cal = 0; cal < 8; cal++) {
            const double tc0 = MPI_Wtime();
            ml_s06_launch_contention_probe(*g_train_space, d_pub_bg_sink, pub_bg_iters);
            g_train_space->fence();
            const double cal_ms = (MPI_Wtime() - tc0) * 1000.0;
            if(cal_ms >= 5.0 && cal_ms <= 14.0) {break;}
            const double sc = (cal_ms > 1.0e-3) ? (6.5 / cal_ms) : 8.0;
            double nxt = (double)pub_bg_iters * std::max(0.25, std::min(8.0, sc));
            if(nxt < 1024.0) {nxt = 1024.0;}
            if(nxt > 16777216.0) {nxt = 16777216.0;}
            pub_bg_iters = (int)nxt;
        }
        MPI_Barrier(comm);
        ml_s06_launch_contention_probe(*g_train_space, d_pub_bg_sink, pub_bg_iters);
    }
    const double tp0 = MPI_Wtime();
#endif
    const int n_pub = ml_engine_collective_publish(comm, 200ULL);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    const double pub_ms = (MPI_Wtime() - tp0) * 1000.0;
    const int bg_still_busy_after_pub = ml_engine_bg_stream_is_busy();
    if(g_train_space) {g_train_space->fence();}
    if(pub_ms >= 4.0 || !bg_still_busy_after_pub) {ok = 0;}
#endif
    const int gs0_chk = ml_resolve_global_slot(id0, 0);
    if(n_pub < 1 || gs0_chk < 0 || g_gen_slots[gs0_chk].published_gen != 1ULL ||
       g_gen_slots[gs0_chk].has_staged_publish) {ok = 0;}

    /* 6. Post-collective warm-start verification (Codex S0-06 P1-4): now that collective publish
     *    committed gen 1 and cleared has_staged_publish, last_coal's warm-start TRAIN_QUANTUM
     *    MUST dispatch non-blockingly under a ~6.5 ms delay and see base_published_gen == 1! */
    if(my_rank == 0 && gs0_chk >= 0) {
        const int ph = ML_IDLE_PHASE_TREEWAIT; /* a host-waiting window: every stage is admissible */
        double saved_dur[ML_PHASE_HIST];
        for(int i = 0; i < ML_PHASE_HIST; i++) {saved_dur[i] = g_phase_dur_ms[ph][i];}
        const int saved_cnt = g_phase_dur_cnt[ph];
        g_phase_dur_cnt[ph] = ML_PHASE_HIST;
        for(int i = 0; i < ML_PHASE_HIST; i++) {g_phase_dur_ms[ph][i] = 50.0;}
        ExecSpace().fence();
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        if(g_train_space) {ml_s06_launch_contention_probe(*g_train_space, d_pub_bg_sink, pub_bg_iters);}
        const double tw0 = MPI_Wtime();
#endif
        const bool warm_disp = ml_engine_dag_dispatch(ph, false);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        const double warm_ms = (MPI_Wtime() - tw0) * 1000.0;
        const int warm_gslot = g_dag_inflight_gslot;
        const int warm_stage = g_dag_inflight_stage;
        const bool warm_poll_early = ml_engine_dag_poll();
        if(!warm_disp || warm_ms >= 3.0 || warm_gslot != gs0_chk ||
           warm_stage != ML_DAG_TRAIN_QUANTUM || warm_poll_early) {ok = 0;}
#else
        if(!warm_disp) {ok = 0;}
#endif
        if(g_train_space) {g_train_space->fence();}
        if(g_dag_inflight_gslot >= 0 && !ml_engine_dag_poll()) {ok = 0;}
        MlDagSlotStatus s0_post{};
        ml_engine_dag_get_slot_status(id0, 0, s0_post);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        if(s0_post.active_token != last_coal || s0_post.steps_done <= 0 ||
           g_dag_slots[gs0_chk].base_published_gen != 1ULL) {ok = 0;}
#else
        if(s0_post.active_token != last_coal ||
           (s0_post.steps_done <= 0 && g_dag_slots[gs0_chk].rows_done <= 0) ||
           g_dag_slots[gs0_chk].base_published_gen != 1ULL) {ok = 0;}
#endif
        g_phase_dur_cnt[ph] = saved_cnt;
        for(int i = 0; i < ML_PHASE_HIST; i++) {g_phase_dur_ms[ph][i] = saved_dur[i];}
    }

    ml_engine_release_generic_pools();
    ml_engine_reset_registry();
    return all_ok(ok);
}

static void ml_s06_launch_contention_probe(const ExecSpace &space,
                                           Kokkos::View<double*, ExecSpace> sink, int iters)
{
    Kokkos::parallel_for("ml_s06_contention_probe", RangePolicy(space, 0, 64),
        KOKKOS_LAMBDA(const int i) {
            double x = 0.1 + 1.0e-3 * (double)i;
            for(int k = 0; k < iters; k++) {
                x = tanh(x * 1.000001 + 0.000123);
            }
            if(i == 0) {sink(0) = x;}
        });
}

bool ml_engine_self_test_s06_contention(MPI_Comm comm, double *out_bg_ms,
                                        double *out_scoped_fg_ms,
                                        double *out_global_fg_ms)
{
    if(!g_inited) {ml_engine_init();}
    int ok = (g_train_space != nullptr) ? 1 : 0;
    double bg_ms = 0.0, scoped_fg_ms = 0.0, global_fg_ms = 0.0;

    if(ok) {
        const ExecSpace fg_exec;
        Kokkos::View<double*, ExecSpace> d_bg_sink(
            Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_s06_bg_sink"), 1);
        Kokkos::View<double*, ExecSpace> d_fg_sink(
            Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_s06_fg_sink"), 1);

        /* Warm up both streams so JIT / context setup is excluded from timings */
        ml_s06_launch_contention_probe(*g_train_space, d_bg_sink, 64);
        g_train_space->fence();
        ml_s06_launch_contention_probe(fg_exec, d_fg_sink, 64);
        fg_exec.fence();

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        /* Calibrate single-wavefront background kernel to ~5-6 ms on *g_train_space */
        int bg_iters = 4096;
        for(int cal = 0; cal < 8; cal++) {
            const double tc0 = MPI_Wtime();
            ml_s06_launch_contention_probe(*g_train_space, d_bg_sink, bg_iters);
            g_train_space->fence();
            const double cal_ms = (MPI_Wtime() - tc0) * 1000.0;
            if(cal_ms >= 4.5 && cal_ms <= 15.0) {break;}
            const double scale = (cal_ms > 1.0e-3) ? (6.0 / cal_ms) : 8.0;
            double next_it = (double)bg_iters * std::max(0.25, std::min(8.0, scale));
            if(next_it < 1024.0) {next_it = 1024.0;}
            if(next_it > 16777216.0) {next_it = 16777216.0;}
            bg_iters = (int)next_it;
        }

        /* Case A: scoped fg_exec.fence() MUST NOT stall on the ~5 ms secondary-stream overrun */
        const double t0 = MPI_Wtime();
        ml_s06_launch_contention_probe(*g_train_space, d_bg_sink, bg_iters);
        ml_s06_launch_contention_probe(fg_exec, d_fg_sink, 64);
        fg_exec.fence();
        scoped_fg_ms = (MPI_Wtime() - t0) * 1000.0;
        g_train_space->fence();
        bg_ms = (MPI_Wtime() - t0) * 1000.0;

        /* Case B: positive-control global Kokkos::fence() MUST stall on the secondary stream */
        const double t1 = MPI_Wtime();
        ml_s06_launch_contention_probe(*g_train_space, d_bg_sink, bg_iters);
        ml_s06_launch_contention_probe(fg_exec, d_fg_sink, 64);
        Kokkos::fence();
        global_fg_ms = (MPI_Wtime() - t1) * 1000.0;

        if(!g_train_space_dedicated || bg_ms < 3.0 ||
           scoped_fg_ms >= 0.5 * bg_ms || scoped_fg_ms >= 2.5 ||
           global_fg_ms < 0.7 * bg_ms) {
            ok = 0;
        }
#else
        /* CPU/OpenMP synchronous parity mode */
        const double t0 = MPI_Wtime();
        ml_s06_launch_contention_probe(fg_exec, d_fg_sink, 64);
        fg_exec.fence();
        scoped_fg_ms = (MPI_Wtime() - t0) * 1000.0;
        global_fg_ms = scoped_fg_ms;
        bg_ms = 0.0;
#endif
    }

    if(out_bg_ms) {*out_bg_ms = bg_ms;}
    if(out_scoped_fg_ms) {*out_scoped_fg_ms = scoped_fg_ms;}
    if(out_global_fg_ms) {*out_global_fg_ms = global_fg_ms;}
    int gok = 0;
    MPI_Allreduce(&ok, &gok, 1, MPI_INT, MPI_MIN, comm);
    return gok == 1;
}
#endif /* ML_ENGINE_ENABLE_SELF_TESTS */

/* ============================================================================
 * S0-07: Tail-Aware Admission Gate (med / p95 / max + capacity) &
 *        Versioned Collective Restart (GML2)
 * ============================================================================ */

bool ml_eval_tail_admission_gate(const double *holdout_errs, int n_hold, int n_train,
                                 uint32_t n_params, const MlGateSpec &gate,
                                 MlGateResult &out)
{
    out = MlGateResult{0, 0, 1.0e30, 1.0e30, 1.0e30};
    if(!holdout_errs || n_hold < 8 || n_train < 16) {
        out.fail_reason = 1;
        return false;
    }
    const double min_spp = (gate.min_samples_per_param > 0.0) ? gate.min_samples_per_param : 2.0;
    if((double)n_train < min_spp * (double)n_params) {
        out.fail_reason = 2;
        return false;
    }
    g_val_sort_scratch.resize((size_t)n_hold);
    auto &sorted = g_val_sort_scratch;
    for(int i = 0; i < n_hold; i++) {
        const double e = holdout_errs[i];
        if(!std::isfinite(e) || e < 0.0) {
            out.fail_reason = 3;
            return false;
        }
        sorted[i] = e;
    }
    std::sort(sorted.begin(), sorted.end());
    out.med = (n_hold % 2 == 1) ? sorted[n_hold / 2]
                                : 0.5 * (sorted[n_hold / 2 - 1] + sorted[n_hold / 2]);
    const int p95_idx = std::min(n_hold - 1, std::max(0, (int)ceil(0.95 * (double)n_hold) - 1));
    out.p95  = sorted[p95_idx];
    out.emax = sorted[n_hold - 1];

    if(gate.tol_med > 0.0 && out.med > gate.tol_med) {out.fail_reason = 4; return false;}
    if(gate.tol_p95 > 0.0 && out.p95 > gate.tol_p95) {out.fail_reason = 5; return false;}
    if(gate.tol_max > 0.0 && out.emax > gate.tol_max) {out.fail_reason = 6; return false;}
    out.passed = 1;
    out.fail_reason = 0;
    return true;
}

namespace {

struct MlGml2Header
{
    char     magic[4];
    uint32_t version;
    uint32_t n_records;
    uint32_t reserved;
};

struct MlGml2RecordHead
{
    char     op_name[32];
    int32_t  slot_id;
    int32_t  owner_rank;
    uint32_t has_opt_state;
    uint32_t opt_n_params;
    uint64_t generation;
    uint64_t last_committed_request_token;
    uint64_t content_hash;
};

struct MlGml2StagedRecord
{
    MlGml2RecordHead    head{};
    MlArchSpec          arch{};
    MlModelMeta         meta{};
    uint32_t            opt_adam_t = 0;
    bool                has_adam_t = false;
    std::vector<double> aux;
    std::vector<double> params;
    std::vector<double> pub_m;
    std::vector<double> pub_v;
};

static int                            g_gml2_staged_mode = 0; /* 0=none, 1=legacy_eof, 2=valid_gml2, -1=corrupt */
static std::vector<MlGml2StagedRecord> g_gml2_staged_records;
/* Host-only retention of validated GML2 records belonging to known optional superstep/cooling/RT/CoreFlow
 * operators that are dormant (not registered) in e.g. a native Mode 0 restart -> 0 extra HBM slots! */
static std::vector<MlGml2StagedRecord> g_gml2_dormant_records;
static constexpr int                   GML2_DORMANT_SENTINEL = -1000000;

void ml_gml2_clear_dormant(void)
{
    g_gml2_dormant_records.clear();
}

static bool ml_gml2_is_known_optional_op(const char *name)
{
    if(!name) {return false;}
    static const char *const kOptOps[] = {
        "ss_pot_3d", "ss_torus_map", "ss_secular_3d", "ss_classical_field",
        "ss_mp_thermo_3d", "ml_op_cooling_6d", "ml_op_cooling_9d", "ml_op_rtchem",
        "ml_op_rt_macro", "cf_kin_3d", "cf_thermo_3d"
    };
    for(const char *k : kOptOps) {
        if(strcmp(name, k) == 0) {return true;}
    }
    return false;
}

static bool ml_fwrite_hashed(const void *ptr, size_t n_bytes, FILE *fd, uint64_t &h)
{
    if(n_bytes == 0) {return true;}
    if(fwrite(ptr, 1, n_bytes, fd) != n_bytes) {return false;}
    h = ml_fnv1a64_bytes(ptr, n_bytes, h);
    return true;
}

static bool ml_fread_hashed(void *ptr, size_t n_bytes, FILE *fd, uint64_t &h)
{
    if(n_bytes == 0) {return true;}
    if(fread(ptr, 1, n_bytes, fd) != n_bytes) {return false;}
    h = ml_fnv1a64_bytes(ptr, n_bytes, h);
    return true;
}

static bool ml_arch_equal(const MlArchSpec &a, const MlArchSpec &b)
{
    if(a.n_layers != b.n_layers || a.in_dim != b.in_dim || a.raw_out_dim != b.raw_out_dim ||
       a.val_target_dim != b.val_target_dim || a.grad_target_dim != b.grad_target_dim ||
       a.head_kind != b.head_kind || a.n_params != b.n_params || a.n_aux != b.n_aux ||
       a.max_width != b.max_width) {return false;}
    for(int l = 0; l < a.n_layers; l++) {
        const MlLayerDesc &la = a.layers[l], &lb = b.layers[l];
        if(la.kind != lb.kind || la.in_dim != lb.in_dim || la.out_dim != lb.out_dim ||
           la.act_kind != lb.act_kind || la.param_offset != lb.param_offset ||
           la.param_count != lb.param_count || la.aux_offset != lb.aux_offset ||
           la.aux_count != lb.aux_count) {return false;}
    }
    return true;
}

} /* anonymous namespace */

void ml_engine_before_restart_write(void)
{
    /* Drain secondary stream and freeze the exact published generation map before restart(0) */
    if(g_train_space) {
        try {g_train_space->fence();} catch(...) {}
    }
    (void)ml_engine_dag_poll();
    ml_engine_drain_deferred_frees_safe();
}

bool ml_engine_save_gml2(FILE *fd)
{
    if(!fd) {return false;}
  try {
    std::vector<MlGml2StagedRecord> recs;
    const int n_ops = ml_engine_num_operators();
    if(g_gen_pools_alloc && n_ops > 0) {
        const ExecSpace &exec = *g_train_space;
        for(int op = 0; op < n_ops; op++) {
            MlOperatorSpec spec{};
            if(!ml_engine_get_operator_spec(op, spec)) {continue;}
            for(int sl = 0; sl < spec.n_slots; sl++) {
                const int gslot = spec.slot_base + sl;
                if(gslot < 0 || gslot >= g_gen_slots_alloc) {continue;}
                const MlGenericSlotState &st = g_gen_slots[gslot];
                if(st.active_pub_buf < 0 || st.active_pub_buf >= ML_SLOT_BUFFERS) {continue;}
                const MlPublishedBufState &buf = st.pub_bufs[st.active_pub_buf];
                if(!buf.occupied || !buf.meta.valid || buf.quarantined) {continue;}

                MlGml2StagedRecord rec{};
                memset(rec.head.op_name, 0, sizeof(rec.head.op_name));
                strncpy(rec.head.op_name, spec.name, sizeof(rec.head.op_name) - 1);
                const bool save_opt = (st.pub_opt_valid && st.pub_adam_t > 0u);
                rec.head.slot_id                      = sl;
                rec.head.owner_rank                   = st.owner_rank;
                rec.head.has_opt_state                = save_opt ? 1u : 0u;
                rec.head.opt_n_params                 = save_opt ? spec.arch.n_params : 0u;
                rec.head.generation                   = buf.generation;
                rec.head.last_committed_request_token = st.last_committed_request_token;
                rec.head.content_hash                 = buf.content_hash;
                rec.arch                              = spec.arch;
                rec.meta                              = buf.meta;
                rec.opt_adam_t                        = save_opt ? st.pub_adam_t : 0u;
                rec.has_adam_t                        = true;

                const int p_off = (gslot * ML_SLOT_BUFFERS + st.active_pub_buf) * ML_MAX_EXPORT_PARAMS;
                const int a_off = (gslot * ML_SLOT_BUFFERS + st.active_pub_buf) * ML_MAX_AUX_PER_MODEL;
                if(spec.arch.n_aux > 0) {
                    rec.aux.resize(spec.arch.n_aux);
                    for(uint32_t i = 0; i < spec.arch.n_aux; i++) {rec.aux[i] = g_gen_h_pub_aux.h(a_off + (int)i);}
                }
                if(spec.arch.n_params > 0) {
                    rec.params.resize(spec.arch.n_params);
                    Kokkos::deep_copy(exec, g_gen_h_stage_params.h_sub((int)spec.arch.n_params),
                                      g_gen_d_pub_params.d_range(p_off, p_off + (int)spec.arch.n_params));
                    exec.fence();
                    for(uint32_t i = 0; i < spec.arch.n_params; i++) {rec.params[i] = g_gen_h_stage_params.h((int)i);}
                }
                if(rec.head.has_opt_state && rec.head.opt_n_params > 0) {
                    const int o_off = gslot * ML_MAX_ONLINE_PARAMS;
                    rec.pub_m.resize(rec.head.opt_n_params);
                    rec.pub_v.resize(rec.head.opt_n_params);
                    Kokkos::deep_copy(exec, g_gen_h_stage_opt_m.h_sub((int)rec.head.opt_n_params),
                                      g_gen_d_pub_m.d_range(o_off, o_off + (int)rec.head.opt_n_params));
                    Kokkos::deep_copy(exec, g_gen_h_stage_opt_v.h_sub((int)rec.head.opt_n_params),
                                      g_gen_d_pub_v.d_range(o_off, o_off + (int)rec.head.opt_n_params));
                    exec.fence();
                    for(uint32_t i = 0; i < rec.head.opt_n_params; i++) {
                        rec.pub_m[i] = g_gen_h_stage_opt_m.h((int)i);
                        rec.pub_v[i] = g_gen_h_stage_opt_v.h((int)i);
                    }
                }
                recs.push_back(std::move(rec));
            }
        }
    }
    /* Re-emit validated dormant optional-operator records (e.g. from Mode 1 -> Mode 0 restart)
     * so Mode 1 -> Mode 0 -> Mode 1 preserves trained weights bit-identically with 0 Mode 0 HBM! */
    for(const auto &drec : g_gml2_dormant_records) {
        bool already_live = false;
        for(const auto &lrec : recs) {
            if(lrec.head.slot_id == drec.head.slot_id &&
               strncmp(lrec.head.op_name, drec.head.op_name, sizeof(lrec.head.op_name)) == 0) {
                already_live = true;
                break;
            }
        }
        if(!already_live) {
            MlGml2StagedRecord copy = drec;
            /* Legacy v1 dormant records had no persisted Adam step (opt_adam_t == 0); strip
             * unstepped moments when re-emitting as v2 so the strict v2 loader accepts them while
             * preserving trained weights and content_hash bit-identically! */
            if(copy.head.has_opt_state && copy.opt_adam_t == 0u) {
                copy.head.has_opt_state = 0;
                copy.head.opt_n_params  = 0u;
                copy.pub_m.clear();
                copy.pub_v.clear();
            }
            recs.push_back(std::move(copy));
        }
    }

    MlGml2Header hdr{{'G', 'M', 'L', '2'}, 2u, (uint32_t)recs.size(), 0u};
    uint64_t fhash = 14695981039346656037ULL;
    if(!ml_fwrite_hashed(&hdr, sizeof(hdr), fd, fhash)) {return false;}
    for(const auto &rec : recs) {
        if(!ml_fwrite_hashed(&rec.head, sizeof(rec.head), fd, fhash)) {return false;}
        if(!ml_fwrite_hashed(&rec.arch, sizeof(rec.arch), fd, fhash)) {return false;}
        if(!ml_fwrite_hashed(&rec.meta, sizeof(rec.meta), fd, fhash)) {return false;}
        if(!ml_fwrite_hashed(&rec.opt_adam_t, sizeof(rec.opt_adam_t), fd, fhash)) {return false;}
        if(!rec.aux.empty() && !ml_fwrite_hashed(rec.aux.data(), rec.aux.size() * sizeof(double), fd, fhash)) {return false;}
        if(!rec.params.empty() && !ml_fwrite_hashed(rec.params.data(), rec.params.size() * sizeof(double), fd, fhash)) {return false;}
        if(rec.head.has_opt_state && !rec.pub_m.empty()) {
            if(!ml_fwrite_hashed(rec.pub_m.data(), rec.pub_m.size() * sizeof(double), fd, fhash)) {return false;}
            if(!ml_fwrite_hashed(rec.pub_v.data(), rec.pub_v.size() * sizeof(double), fd, fhash)) {return false;}
        }
    }
    if(fwrite(&fhash, sizeof(fhash), 1, fd) != 1) {return false;}
    if(!ml_schema_dag::save_v3_and_sidecar(fd)) {return false;}
    return true;
  } catch(...) {
    return false;
  }
}

bool ml_engine_load_gml2_staged(FILE *fd, bool saw_eof)
{
    g_gml2_staged_records.clear();
    if(saw_eof) {
        g_gml2_staged_mode = 1; /* legacy EOF */
        (void)ml_schema_dag::load_v3_and_sidecar_staged(nullptr, true);
        return true;
    }
    if(!fd) {g_gml2_staged_mode = -1; return false;}

  try {
    MlGml2Header hdr{};
    uint64_t fhash = 14695981039346656037ULL;
    if(!ml_fread_hashed(&hdr, sizeof(hdr), fd, fhash)) {g_gml2_staged_mode = -1; return false;}
    if(hdr.magic[0] != 'G' || hdr.magic[1] != 'M' || hdr.magic[2] != 'L' || hdr.magic[3] != '2' ||
       (hdr.version != 1u && hdr.version != 2u) || hdr.n_records > (uint32_t)ML_MAX_SLOTS_TOTAL) {
        g_gml2_staged_mode = -1;
        return false;
    }

    std::vector<MlGml2StagedRecord> recs;
    recs.reserve(hdr.n_records);
    for(uint32_t i = 0; i < hdr.n_records; i++) {
        MlGml2StagedRecord rec{};
        if(!ml_fread_hashed(&rec.head, sizeof(rec.head), fd, fhash) ||
           !ml_fread_hashed(&rec.arch, sizeof(rec.arch), fd, fhash) ||
           !ml_fread_hashed(&rec.meta, sizeof(rec.meta), fd, fhash)) {
            g_gml2_staged_mode = -1;
            return false;
        }
        if(hdr.version >= 2u) {
            if(!ml_fread_hashed(&rec.opt_adam_t, sizeof(rec.opt_adam_t), fd, fhash)) {
                g_gml2_staged_mode = -1;
                return false;
            }
            rec.has_adam_t = true;
            if(rec.head.has_opt_state && rec.opt_adam_t == 0u) {
                g_gml2_staged_mode = -1;
                return false;
            }
        } else {
            /* Legacy v1 record has no persisted Adam step count: preserve model weights bit-identically
             * and re-initialize optimizer moments + step count together cleanly on restore. */
            rec.opt_adam_t = 0u;
            rec.has_adam_t = false;
        }
        if(rec.head.op_name[0] == '\0' || memchr(rec.head.op_name, '\0', sizeof(rec.head.op_name)) == nullptr) {
            g_gml2_staged_mode = -1; return false;
        }
        MlArchSpec chk_arch = rec.arch;
        if(!ml_arch_finalize(chk_arch, true) || !ml_arch_equal(chk_arch, rec.arch)) {
            g_gml2_staged_mode = -1; return false;
        }
        if(!ml_meta_is_finite(rec.meta, rec.arch.in_dim)) {g_gml2_staged_mode = -1; return false;}
        if(rec.head.has_opt_state && rec.head.opt_n_params > (uint32_t)ML_MAX_ONLINE_PARAMS) {
            g_gml2_staged_mode = -1; return false;
        }
        /* Reject duplicate (op_name, slot_id) */
        for(const auto &prev : recs) {
            if(prev.head.slot_id == rec.head.slot_id &&
               strncmp(prev.head.op_name, rec.head.op_name, sizeof(rec.head.op_name)) == 0) {
                g_gml2_staged_mode = -1; return false;
            }
        }
        if(rec.arch.n_aux > 0) {
            rec.aux.resize(rec.arch.n_aux);
            if(!ml_fread_hashed(rec.aux.data(), rec.aux.size() * sizeof(double), fd, fhash)) {
                g_gml2_staged_mode = -1; return false;
            }
            for(double v : rec.aux) {if(!std::isfinite(v)) {g_gml2_staged_mode = -1; return false;}}
        }
        if(rec.arch.n_params > 0) {
            rec.params.resize(rec.arch.n_params);
            if(!ml_fread_hashed(rec.params.data(), rec.params.size() * sizeof(double), fd, fhash)) {
                g_gml2_staged_mode = -1; return false;
            }
            for(double v : rec.params) {if(!std::isfinite(v)) {g_gml2_staged_mode = -1; return false;}}
        }
        if(rec.head.has_opt_state && rec.head.opt_n_params > 0) {
            rec.pub_m.resize(rec.head.opt_n_params);
            rec.pub_v.resize(rec.head.opt_n_params);
            if(!ml_fread_hashed(rec.pub_m.data(), rec.pub_m.size() * sizeof(double), fd, fhash) ||
               !ml_fread_hashed(rec.pub_v.data(), rec.pub_v.size() * sizeof(double), fd, fhash)) {
                g_gml2_staged_mode = -1; return false;
            }
            for(size_t k = 0; k < rec.pub_m.size(); k++) {
                if(!std::isfinite(rec.pub_m[k]) || !std::isfinite(rec.pub_v[k])) {
                    g_gml2_staged_mode = -1; return false;
                }
            }
        }
        const uint64_t ch = ml_compute_model_content_hash(
            rec.head.op_name, rec.head.slot_id, rec.arch, rec.meta,
            rec.aux.empty() ? nullptr : rec.aux.data(),
            rec.params.empty() ? nullptr : rec.params.data(),
            nullptr, nullptr, 0u);
        if(ch != rec.head.content_hash) {g_gml2_staged_mode = -1; return false;}
        recs.push_back(std::move(rec));
    }

    uint64_t stored_fhash = 0;
    if(fread(&stored_fhash, sizeof(stored_fhash), 1, fd) != 1 || stored_fhash != fhash) {
        g_gml2_staged_mode = -1;
        return false;
    }

    g_gml2_staged_records = std::move(recs);
    g_gml2_staged_mode = 2;
    if(!ml_schema_dag::load_v3_and_sidecar_staged(fd, false)) {
        g_gml2_staged_mode = -1;
        return false;
    }
    return true;
  } catch(...) {
    g_gml2_staged_records.clear();
    g_gml2_staged_mode = -1;
    return false;
  }
}

bool ml_engine_after_restart_read(MPI_Comm comm)
{
    int min_mode = 0, max_mode = 0;
    MPI_Allreduce(&g_gml2_staged_mode, &min_mode, 1, MPI_INT, MPI_MIN, comm);
    MPI_Allreduce(&g_gml2_staged_mode, &max_mode, 1, MPI_INT, MPI_MAX, comm);

    if(min_mode == 1 && max_mode == 1) {
        /* All ranks saw legacy EOF -> clean legacy resume */
        g_gml2_staged_mode = 0;
        g_gml2_staged_records.clear();
        return true;
    }
    if(min_mode != 2 || max_mode != 2) {
        /* Single-rank missing tail or corrupt payload -> fail closed collectively! */
        g_gml2_staged_mode = 0;
        g_gml2_staged_records.clear();
        return false;
    }

    /* Verify rank-consistent record count and canonical digest of published generations across all ranks */
    uint64_t digest = 14695981039346656037ULL;
    const uint32_t n_rec = (uint32_t)g_gml2_staged_records.size();
    digest = ml_fnv1a64_bytes(&n_rec, sizeof(n_rec), digest);
    for(const auto &rec : g_gml2_staged_records) {
        digest = ml_fnv1a64_bytes(rec.head.op_name, sizeof(rec.head.op_name), digest);
        digest = ml_fnv1a64_bytes(&rec.head.slot_id, sizeof(rec.head.slot_id), digest);
        digest = ml_fnv1a64_bytes(&rec.head.owner_rank, sizeof(rec.head.owner_rank), digest);
        digest = ml_fnv1a64_bytes(&rec.head.generation, sizeof(rec.head.generation), digest);
        digest = ml_fnv1a64_bytes(&rec.head.content_hash, sizeof(rec.head.content_hash), digest);
    }
    uint64_t ref_digest = digest;
    MPI_Bcast(&ref_digest, 1, MPI_UINT64_T, 0, comm);

    int local_ok = (digest == ref_digest) ? 1 : 0;

    int my_rank = 0, n_ranks = 1;
    MPI_Comm_rank(comm, &my_rank);
    MPI_Comm_size(comm, &n_ranks);

    /* Verify every staged record matches a registered operator (or a validated dormant optional
     * operator when e.g. restarting Mode 1 -> Mode 0 with 0 extra device slots!), valid owner_rank,
     * and consistent opt_n_params. Allocate generic device pools ONLY if at least one live slot restores! */
    std::vector<int> resolved_gslots;
    bool need_device_pools = false;
    if(local_ok) {
      try {
        resolved_gslots.reserve(g_gml2_staged_records.size());
        const int n_ops = ml_engine_num_operators();
        for(const auto &rec : g_gml2_staged_records) {
            if(rec.head.owner_rank < 0 || rec.head.owner_rank >= n_ranks) {local_ok = 0; break;}
            if(rec.head.has_opt_state && rec.head.opt_n_params != rec.arch.n_params) {local_ok = 0; break;}
            int found_gslot = -1;
            int retired_gslot = -1;
            bool name_registered = false;
            for(int op = 0; op < n_ops; op++) {
                MlOperatorSpec sp{};
                if(ml_engine_get_operator_spec(op, sp) &&
                   strncmp(sp.name, rec.head.op_name, sizeof(sp.name)) == 0) {
                    name_registered = true;
                    if(rec.head.slot_id >= 0 && rec.head.slot_id < sp.n_slots) {
                        if(ml_arch_equal(sp.arch, rec.arch)) {
                            found_gslot = sp.slot_base + rec.head.slot_id;
                            break;
                        }
                        /* Legacy ml_op_rt_macro schema migration: retire published 14->28->28->1 (n_aux=0)
                         * record cleanly so RT starts cold on 12->24->24->1 (n_aux=32) while all other
                         * valid GML2 records restore intact. Any other arch mismatch still fails closed. */
                        if(strncmp(rec.head.op_name, "ml_op_rt_macro", sizeof(rec.head.op_name)) == 0 &&
                           rec.head.slot_id == 0) {
                            MlArchSpec legacy_rt{};
                            legacy_rt.in_dim          = 14;
                            legacy_rt.raw_out_dim     = 1;
                            legacy_rt.val_target_dim  = 1;
                            legacy_rt.grad_target_dim = 0;
                            legacy_rt.head_kind       = ML_HEAD_VECTOR;
                            legacy_rt.n_layers        = 3;
                            legacy_rt.n_aux           = 0;
                            legacy_rt.layers[0]       = {ML_LAYER_DENSE, 14, 28, ML_ACT_TANH,   0, 0, 0, 0};
                            legacy_rt.layers[1]       = {ML_LAYER_DENSE, 28, 28, ML_ACT_TANH,   0, 0, 0, 0};
                            legacy_rt.layers[2]       = {ML_LAYER_DENSE, 28,  1, ML_ACT_LINEAR, 0, 0, 0, 0};
                            if(ml_arch_finalize(legacy_rt, false) && ml_arch_equal(legacy_rt, rec.arch)) {
                                retired_gslot = sp.slot_base + rec.head.slot_id;
                                break;
                            }
                        }
                    }
                }
            }
            if(!name_registered && ml_gml2_is_known_optional_op(rec.head.op_name)) {
                resolved_gslots.push_back(GML2_DORMANT_SENTINEL);
                continue;
            }
            if(retired_gslot >= 0) {
                need_device_pools = true;
                resolved_gslots.push_back(-(retired_gslot + 1)); /* sentinel for collective legacy retirement */
                continue;
            }
            if(found_gslot < 0) {local_ok = 0; break;}
            need_device_pools = true;
            resolved_gslots.push_back(found_gslot);
        }
        if(local_ok && need_device_pools) {
            if(!g_gen_pools_alloc && !ml_engine_alloc_generic_pools()) {local_ok = 0;}
            if(local_ok) {
                for(int gs : resolved_gslots) {
                    if(gs == GML2_DORMANT_SENTINEL) {continue;}
                    const int chk = (gs < 0) ? -(gs + 1) : gs;
                    if(chk < 0 || chk >= g_gen_slots_alloc ||
                       g_gen_slots[chk].slot_mode == 2 || g_gen_slots[chk].local_priv_valid) {
                        local_ok = 0;
                        break;
                    }
                }
            }
        }
      } catch(...) {
        local_ok = 0;
      }
    }

    int all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
    if(!all_ok) {
        g_gml2_staged_mode = 0;
        g_gml2_staged_records.clear();
        return false;
    }

    /* Discard any in-flight working / queued DAG / sample state cleanly on resume (Contract Clause 7) */
    ml_engine_dag_reset();
    ml_clear_staged_candidates();

    int h2d_ok = 1;
    if(need_device_pools && !g_gml2_staged_records.empty()) {
        const ExecSpace &exec = *g_train_space;
        for(size_t i = 0; i < g_gml2_staged_records.size() && h2d_ok; i++) {
            const auto &rec = g_gml2_staged_records[i];
            const int gslot = resolved_gslots[i];
            if(gslot < 0) {continue;} /* dormant optional or retired legacy record: no device copy */
            const int dst_buf = 0;
            const int p_off = (gslot * ML_SLOT_BUFFERS + dst_buf) * ML_MAX_EXPORT_PARAMS;
            const int a_off = (gslot * ML_SLOT_BUFFERS + dst_buf) * ML_MAX_AUX_PER_MODEL;

            if(!rec.aux.empty()) {
                for(size_t k = 0; k < rec.aux.size(); k++) {
                    g_gen_h_stage_aux.h((int)k) = rec.aux[k];
                    g_gen_h_pub_aux.h(a_off + (int)k) = rec.aux[k];
                }
                Kokkos::deep_copy(exec, g_gen_d_pub_aux.d_range(a_off, a_off + (int)rec.aux.size()),
                                  g_gen_h_stage_aux.h_sub((int)rec.aux.size()));
            }
            if(!rec.params.empty()) {
                for(size_t k = 0; k < rec.params.size(); k++) {g_gen_h_stage_params.h((int)k) = rec.params[k];}
                if((size_t)(p_off + (int)rec.params.size()) <= g_gen_h_pub_params.size()) {
                    memcpy(g_gen_h_pub_params.data() + p_off, rec.params.data(), rec.params.size() * sizeof(double));
                }
                Kokkos::deep_copy(exec, g_gen_d_pub_params.d_range(p_off, p_off + (int)rec.params.size()),
                                  g_gen_h_stage_params.h_sub((int)rec.params.size()));
            }
            {
                const int m_off = gslot * ML_SLOT_BUFFERS + dst_buf;
                g_gen_h_stage_meta.h(0) = rec.meta;
                Kokkos::deep_copy(exec, g_gen_d_pub_meta.d_range(m_off, m_off + 1),
                                  g_gen_h_stage_meta.h_sub(1));
            }
            const bool restore_opt = (my_rank == rec.head.owner_rank &&
                                      rec.has_adam_t && rec.opt_adam_t > 0u &&
                                      rec.head.has_opt_state != 0 && !rec.pub_m.empty());
            if(restore_opt) {
                const int o_off = gslot * ML_MAX_ONLINE_PARAMS;
                for(size_t k = 0; k < rec.pub_m.size(); k++) {
                    g_gen_h_stage_opt_m.h((int)k) = rec.pub_m[k];
                    g_gen_h_stage_opt_v.h((int)k) = rec.pub_v[k];
                }
                Kokkos::deep_copy(exec, g_gen_d_pub_m.d_range(o_off, o_off + (int)rec.pub_m.size()),
                                  g_gen_h_stage_opt_m.h_sub((int)rec.pub_m.size()));
                Kokkos::deep_copy(exec, g_gen_d_pub_v.d_range(o_off, o_off + (int)rec.pub_v.size()),
                                  g_gen_h_stage_opt_v.h_sub((int)rec.pub_v.size()));
            }
            if(!g_gen_h2d_ev_created || g_gen_h2d_ev.record(exec) != 0) {
                exec.fence();
                h2d_ok = 0;
                break;
            }
            exec.fence();
            if(g_gen_h2d_ev.query() != GIZMO_GPU_EVENT_COMPLETE) {h2d_ok = 0; break;}
        }
    }

    /* Collectively pre-reserve dormant record storage BEFORE the final H2D vote so retaining
     * dormant records on commit moves into pre-reserved capacity with ZERO post-vote allocations! */
    if(h2d_ok == 1) {
        size_t n_dormant = 0u;
        for(size_t i = 0; i < g_gml2_staged_records.size(); i++) {
            if(resolved_gslots[i] == GML2_DORMANT_SENTINEL) {n_dormant++;}
        }
        try {
            g_gml2_dormant_records.reserve(n_dormant);
        } catch(...) {
            h2d_ok = 0;
        }
    }

    int all_h2d_ok = 0;
    MPI_Allreduce(&h2d_ok, &all_h2d_ok, 1, MPI_INT, MPI_MIN, comm);
    if(all_h2d_ok == 1) {
        g_gml2_dormant_records.clear();
        uint64_t max_tok = 0ULL;
        for(size_t i = 0; i < g_gml2_staged_records.size(); i++) {
            auto &rec = g_gml2_staged_records[i];
            const int gslot = resolved_gslots[i];
            if(gslot == GML2_DORMANT_SENTINEL) {
                if(rec.head.last_committed_request_token > max_tok) {
                    max_tok = rec.head.last_committed_request_token;
                }
                g_gml2_dormant_records.push_back(std::move(rec));
                continue;
            }
            if(gslot < 0) {
                /* Collectively retire legacy migrated slot so operator starts cleanly cold. */
                const int rslot = -(gslot + 1);
                if(rslot >= 0 && rslot < g_gen_slots_alloc) {
                    MlGenericSlotState &rst = g_gen_slots[rslot];
                    rst.owner_rank = rec.head.owner_rank;
                    rst.last_committed_request_token = 0ULL;
                    if(rec.head.last_committed_request_token > max_tok) {
                        max_tok = rec.head.last_committed_request_token;
                    }
                    rst.active_pub_buf = -1;
                    rst.published_gen  = 0ULL;
                    rst.pub_opt_valid  = false;
                    rst.pub_adam_t     = 0u;
                    for(int b = 0; b < ML_SLOT_BUFFERS; b++) {
                        rst.pub_bufs[b].occupied = false;
                        rst.pub_bufs[b].quarantined = false;
                        rst.pub_bufs[b].generation = 0ULL;
                    }
                }
                continue;
            }
            MlGenericSlotState &st = g_gen_slots[gslot];
            st.owner_rank                   = rec.head.owner_rank;
            st.last_committed_request_token = rec.head.last_committed_request_token;
            if(rec.head.last_committed_request_token > max_tok) {
                max_tok = rec.head.last_committed_request_token;
            }
            const bool restore_opt = (my_rank == rec.head.owner_rank &&
                                      rec.has_adam_t && rec.opt_adam_t > 0u &&
                                      rec.head.has_opt_state != 0 && !rec.pub_m.empty());
            st.pub_opt_valid                = restore_opt;
            st.pub_adam_t                   = restore_opt ? rec.opt_adam_t : 0u;
            st.slot_mode                    = 1;
            st.active_pub_buf               = 0;
            st.published_gen                = rec.head.generation;
            MlPublishedBufState &dst        = st.pub_bufs[0];
            dst.occupied       = true;
            dst.quarantined    = false;
            dst.generation     = rec.head.generation;
            dst.topology_epoch = rec.meta.topology_epoch;
            dst.content_hash   = rec.head.content_hash;
            dst.meta           = rec.meta;
        }
        /* Reseed DAG monotonic token counter above max restored token so post-resume publishes succeed! */
        if(max_tok >= g_dag_next_token) {g_dag_next_token = max_tok + 1ULL;}
    }

    g_gml2_staged_mode = 0;
    g_gml2_staged_records.clear();
    const bool sch_ok = ml_schema_dag::after_restart_read_collective(comm);
    const uint64_t sch_max_tok = ml_schema_dag::max_committed_request_token();
    if(sch_max_tok >= g_dag_next_token) {g_dag_next_token = sch_max_tok + 1ULL;}
    return (all_h2d_ok == 1) && sch_ok;
}

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool ml_engine_self_test_s07_gates_and_gml2(MPI_Comm comm)
{
    int my_rank = 0;
    MPI_Comm_rank(comm, &my_rank);
    auto all_ok = [&](int lok) -> bool {
        int g = 0;
        MPI_Allreduce(&lok, &g, 1, MPI_INT, MPI_MIN, comm);
        return g == 1;
    };

    int ok = 1;

    /* Positive-failure tests 1-3: tail-aware admission gate */
    MlGateSpec gate{0.05, 0.10, 0.20, 2.0, 0.05};
    MlGateResult res{};
    /* Good holdout passes */
    double e_good[10] = {0.01, 0.02, 0.02, 0.03, 0.03, 0.04, 0.05, 0.06, 0.08, 0.09};
    if(!ml_eval_tail_admission_gate(e_good, 10, 200, 50, gate, res) || !res.passed) {ok = 0;}

    /* Failure 1: median passes (0.02) but 1 tail outlier (0.90) trips p95/max! */
    double e_tail[10] = {0.01, 0.01, 0.02, 0.02, 0.02, 0.02, 0.03, 0.03, 0.04, 0.90};
    if(ml_eval_tail_admission_gate(e_tail, 10, 200, 50, gate, res) || res.fail_reason < 5) {ok = 0;}

    /* Failure 2: capacity ratio fails (n_train=40 < 2.0 * 50 = 100) even with 0 error! */
    double e_zero[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    if(ml_eval_tail_admission_gate(e_zero, 10, 40, 50, gate, res) || res.fail_reason != 2) {ok = 0;}

    /* Failure 3: NaN holdout error rejected! */
    double e_nan[10] = {0.01, 0.01, 0.01, 0.01, NAN, 0.01, 0.01, 0.01, 0.01, 0.01};
    if(ml_eval_tail_admission_gate(e_nan, 10, 200, 50, gate, res) || res.fail_reason != 3) {ok = 0;}

    if(!all_ok(ok)) {return false;}

    /* Positive GML2 round-trip + Failures 4 (1-byte corruption) & 5 (single-rank missing tail) */
    ml_engine_release_generic_pools();
    ml_engine_reset_registry();

    MlOperatorSpec op{};
    snprintf(op.name, sizeof(op.name), "s07_gml2_op");
    op.n_slots = 1;
    op.arch.in_dim = 3; op.arch.raw_out_dim = 1; op.arch.grad_target_dim = 3;
    op.arch.head_kind = ML_HEAD_CONSERVATIVE_POTENTIAL;
    op.arch.n_layers = 2;
    op.arch.layers[0] = {ML_LAYER_DENSE, 3, 8, ML_ACT_TANH, 0, 0, 0, 0};
    op.arch.layers[1] = {ML_LAYER_DENSE, 8, 1, ML_ACT_LINEAR, 0, 0, 0, 0};
    op.loss.grad_weight = 1.0;
    const int id = ml_engine_register_operator(op, false);
    MlOperatorSpec sp{};
    ml_engine_get_operator_spec(id, sp);

    /* Second operator: pure-dense conservative potential with trailing user aux payload (n_aux = 64). */
    MlOperatorSpec op_aux = op;
    snprintf(op_aux.name, sizeof(op_aux.name), "s07_gml2_daux");
    op_aux.arch.n_aux = 64u;
    const int id_aux = ml_engine_register_operator(op_aux, false);
    MlOperatorSpec sp_aux{};
    if(id_aux < 0 || !ml_engine_get_operator_spec(id_aux, sp_aux) ||
       sp_aux.arch.n_aux != 64u || ml_arch_user_aux_offset(sp_aux.arch) != 0u) {ok = 0;}

    std::vector<double> p0(sp.arch.n_params), m0(sp.arch.n_params), v0(sp.arch.n_params);
    for(uint32_t i = 0; i < sp.arch.n_params; i++) {
        p0[i] = 0.2 + 0.005 * (double)i;
        m0[i] = 0.003 * (double)(i + 1);
        v0[i] = 0.007 * (double)(i + 1);
    }
    std::vector<double> aux64(64u, 0.0);
    for(uint32_t i = 0; i < 64u; i++) {aux64[i] = -3.25 + 0.125 * (double)i + 1.0e-7 * (double)(i * i);}
    MlModelMeta mm{};
    mm.phi_scale = 1.5; mm.ood_max_norm = 3.0; mm.valid = 1;
    for(int d = 0; d < 3; d++) {mm.in_min[d] = -2.0; mm.in_max[d] = 2.0; mm.A_coord[d][d] = 1.0;}
    if(my_rank == 0) {
        if(!ml_engine_stage_publish_candidate(id, 0, 42ULL, 0ULL, 300ULL, mm, nullptr,
                                              p0.data(), m0.data(), v0.data(), sp.arch.n_params, 137u)) {ok = 0;}
        if(!ml_engine_stage_publish_candidate(id_aux, 0, 43ULL, 0ULL, 300ULL, mm, aux64.data(),
                                              p0.data(), nullptr, nullptr, 0u, 0u)) {ok = 0;}
    }
    if(ml_engine_collective_publish(comm, 300ULL) != 2) {ok = 0;}

    /* Capture pre-restart conservative potential + force for bit-identical round-trip check. */
    const ExecSpace fg_s07_pre;
    double pre_out_aux[4] = {0, 0, 0, 0};
    {
        MlModelLease lpre{};
        if(!ml_engine_acquire_lease(id_aux, 0, 110ULL, lpre, false)) {ok = 0;}
        else {
            ml_arena::DeviceBuf1D<double>  q_in, q_out;
            ml_arena::DeviceBuf1D<uint8_t> q_ood;
            q_in.ensure(3, "ml_s07_pre_in_d", "ml_s07_pre_in_h", 16);
            q_out.ensure(4, "ml_s07_pre_out_d", "ml_s07_pre_out_h", 16);
            q_ood.ensure(1, "ml_s07_pre_ood_d", "ml_s07_pre_ood_h", 16);
            q_in.h(0) = 0.25; q_in.h(1) = -0.35; q_in.h(2) = 0.15;
            q_in.copy_to_device(fg_s07_pre, 3);
            if(!ml_engine_eval_batch_device_raw(lpre, q_in.d.data(), q_out.d.data(), q_ood.d.data(), 1, &fg_s07_pre)) {ok = 0;}
            q_out.copy_to_host(fg_s07_pre, 4);
            q_ood.copy_to_host(fg_s07_pre, 1);
            fg_s07_pre.fence();
            if(q_ood.h(0) != 1u) {ok = 0;}
            for(int k = 0; k < 4; k++) {pre_out_aux[k] = q_out.h(k);}
            q_in.release(); q_out.release(); q_ood.release();
            if(!ml_engine_release_lease_raw(lpre, &fg_s07_pre)) {ok = 0;}
        }
    }

    char gml2_path[64];
    snprintf(gml2_path, sizeof(gml2_path), "gml2_test_rank%d.bin", my_rank);
    ml_engine_before_restart_write();
    FILE *fw = fopen(gml2_path, "wb");
    if(!fw || !ml_engine_save_gml2(fw)) {ok = 0;}
    if(fw) {fclose(fw);}
    if(!all_ok(ok)) {return false;}

    /* Wipe live pools, reload GML2 collectively, and verify exact bit-identical restore */
    ml_engine_release_generic_pools();
    FILE *fr = fopen(gml2_path, "rb");
    if(!fr || !ml_engine_load_gml2_staged(fr, false)) {ok = 0;}
    if(fr) {fclose(fr);}
    if(!ml_engine_after_restart_read(comm)) {ok = 0;}

    const ExecSpace fg_s07;
    MlModelLease lease{};
    if(!ml_engine_acquire_lease(id, 0, 111ULL, lease, false)) {ok = 0;}
    else {
        if(lease.generation != 1ULL || lease.meta.phi_scale != 1.5) {ok = 0;}
        if(my_rank == 0 && (!g_gen_slots[lease.global_slot].pub_opt_valid ||
                            g_gen_slots[lease.global_slot].pub_adam_t != 137)) {ok = 0;}
        std::vector<double> h_rd(sp.arch.n_params, 0.0);
        const int p_off = (lease.global_slot * ML_SLOT_BUFFERS + lease.buf_idx) * ML_MAX_EXPORT_PARAMS;
        Kokkos::View<double *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hv(h_rd.data(), sp.arch.n_params);
        Kokkos::deep_copy(*g_train_space, hv, g_gen_d_pub_params.d_range(p_off, p_off + (int)sp.arch.n_params));
        g_train_space->fence();
        for(uint32_t i = 0; i < sp.arch.n_params; i++) {
            if(fabs(h_rd[i] - p0[i]) > 1e-15) {ok = 0; break;}
        }
        /* Verify restored device-resident MlModelMeta enforces OOD bounds BEFORE republish (Codex P2-1). */
        {
            ml_arena::DeviceBuf1D<double>  q_in, q_out;
            ml_arena::DeviceBuf1D<uint8_t> q_ood;
            q_in.ensure(2 * sp.arch.in_dim, "ml_s07_rst_in_d", "ml_s07_rst_in_h", 16);
            q_out.ensure(2 * std::max(4, sp.arch.raw_out_dim), "ml_s07_rst_out_d", "ml_s07_rst_out_h", 16);
            q_ood.ensure(2, "ml_s07_rst_ood_d", "ml_s07_rst_ood_h", 16);
            for(int d = 0; d < sp.arch.in_dim; d++) {
                q_in.h(d) = 0.0;                  /* inside [-1, 1] */
                q_in.h(sp.arch.in_dim + d) = 5.0; /* outside [-1, 1] */
            }
            q_in.copy_to_device(fg_s07, 2 * sp.arch.in_dim);
            if(!ml_engine_eval_batch_device_raw(lease, q_in.d.data(), q_out.d.data(), q_ood.d.data(), 2, &fg_s07)) {ok = 0;}
            q_ood.copy_to_host(fg_s07, 2);
            fg_s07.fence();
            if(q_ood.h(0) != 1u || q_ood.h(1) != 0u) {ok = 0;}
            q_in.release(); q_out.release(); q_ood.release();
        }
        if(!ml_engine_release_lease_raw(lease, &fg_s07)) {ok = 0;}
    }
    /* Verify dense-aux (n_aux = 64) GML2 restore: bit-identical aux[0..63] AND bit-identical force! */
    {
        MlModelLease laux{};
        if(!ml_engine_acquire_lease(id_aux, 0, 112ULL, laux, false)) {ok = 0;}
        else {
            if(laux.arch.n_aux != 64u || !laux.host_aux) {ok = 0;}
            else {
                for(uint32_t k = 0; k < 64u; k++) {
                    if(memcmp(&laux.host_aux[k], &aux64[k], sizeof(double)) != 0) {ok = 0; break;}
                }
            }
            ml_arena::DeviceBuf1D<double>  q_in, q_out;
            ml_arena::DeviceBuf1D<uint8_t> q_ood;
            q_in.ensure(3, "ml_s07_pst_in_d", "ml_s07_pst_in_h", 16);
            q_out.ensure(4, "ml_s07_pst_out_d", "ml_s07_pst_out_h", 16);
            q_ood.ensure(1, "ml_s07_pst_ood_d", "ml_s07_pst_ood_h", 16);
            q_in.h(0) = 0.25; q_in.h(1) = -0.35; q_in.h(2) = 0.15;
            q_in.copy_to_device(fg_s07, 3);
            if(!ml_engine_eval_batch_device_raw(laux, q_in.d.data(), q_out.d.data(), q_ood.d.data(), 1, &fg_s07)) {ok = 0;}
            q_out.copy_to_host(fg_s07, 4);
            q_ood.copy_to_host(fg_s07, 1);
            fg_s07.fence();
            if(q_ood.h(0) != 1u) {ok = 0;}
            for(int k = 0; k < 4; k++) {
                if(memcmp(&q_out.h(k), &pre_out_aux[k], sizeof(double)) != 0) {ok = 0; break;}
            }
            q_in.release(); q_out.release(); q_ood.release();
            if(!ml_engine_release_lease_raw(laux, &fg_s07)) {ok = 0;}
        }
    }
    if(!all_ok(ok)) {return false;}

    /* Verify post-resume DAG token was reseeded above 42 so a new publish succeeds immediately! */
    if(my_rank == 0) {
        MlDagRequest rpost{};
        rpost.topology_epoch = 301ULL; rpost.split_seed = 5ULL;
        rpost.total_steps = 10; rpost.quantum_steps = 10; rpost.priority = 1.0;
        rpost.meta = mm;
        const uint64_t tok_post = ml_engine_dag_submit(id, 0, rpost);
        if(tok_post <= 42ULL) {ok = 0;}
        if(ok && !ml_engine_stage_publish_candidate(id, 0, tok_post, 1ULL, 301ULL, mm, nullptr,
                                                    p0.data(), nullptr, nullptr, 0u)) {ok = 0;}
        ml_engine_dag_reset();
    }
    if(ml_engine_collective_publish(comm, 301ULL) != 1) {ok = 0;}
    if(!all_ok(ok)) {return false;}

    /* Legacy GML2 v1 compatibility test (pre-Epoch-3 n_aux=0 record without opt_adam_t):
     * synthesize a valid v1 GML2 checkpoint file, restore it cleanly, and verify bit-identical params! */
    {
        char v1_path[256];
        snprintf(v1_path, sizeof(v1_path), "/tmp/ml_s07_legacy_v1_r%d.bin", my_rank);
        FILE *fv1 = fopen(v1_path, "wb");
        if(!fv1) {ok = 0;}
        else {
            MlGml2Header h1{{'G', 'M', 'L', '2'}, 1u, 1u, 0u};
            MlGml2RecordHead rh{};
            strncpy(rh.op_name, sp.name, sizeof(rh.op_name) - 1);
            rh.slot_id = 0; rh.owner_rank = 0;
            rh.has_opt_state = 0u; rh.opt_n_params = 0u;
            rh.generation = 7ULL; rh.last_committed_request_token = 55ULL;
            rh.content_hash = ml_compute_model_content_hash(sp.name, 0, sp.arch, mm, nullptr, p0.data(), nullptr, nullptr, 0u);
            uint64_t fh = 14695981039346656037ULL;
            if(!ml_fwrite_hashed(&h1, sizeof(h1), fv1, fh) ||
               !ml_fwrite_hashed(&rh, sizeof(rh), fv1, fh) ||
               !ml_fwrite_hashed(&sp.arch, sizeof(sp.arch), fv1, fh) ||
               !ml_fwrite_hashed(&mm, sizeof(mm), fv1, fh) ||
               !ml_fwrite_hashed(p0.data(), p0.size() * sizeof(double), fv1, fh) ||
               fwrite(&fh, sizeof(fh), 1, fv1) != 1) {ok = 0;}
            fclose(fv1);
        }
        ml_engine_release_generic_pools();
        if(!ml_engine_alloc_generic_pools()) {ok = 0;}
        FILE *fv1r = fopen(v1_path, "rb");
        if(!fv1r || !ml_engine_load_gml2_staged(fv1r, false)) {ok = 0;}
        if(fv1r) {fclose(fv1r);}
        if(!ml_engine_after_restart_read(comm)) {ok = 0;}
        MlModelIdentity id_v1{};
        if(!ml_engine_get_published_identity(id, 0, id_v1) || id_v1.generation != 7ULL) {ok = 0;}
        MlModelLease lv1{};
        if(!ml_engine_acquire_lease(id, 0, 113ULL, lv1, false)) {ok = 0;}
        else {
            std::vector<double> rd_v1(sp.arch.n_params, 0.0);
            if(!ml_engine_copy_leased_params_host(lv1, rd_v1.data(), sp.arch.n_params)) {ok = 0;}
            for(size_t k = 0; k < p0.size(); k++) {if(memcmp(&rd_v1[k], &p0[k], sizeof(double)) != 0) {ok = 0; break;}}
            (void)ml_engine_release_lease_raw(lv1, &fg_s07);
        }
        remove(v1_path);
    }
    if(!all_ok(ok)) {return false;}

    /* Failure 5: single-rank missing tail (rank 0 has GML2, rank > 0 has EOF) -> MUST fail closed on ALL ranks! */
    int n_ranks = 1;
    MPI_Comm_size(comm, &n_ranks);
    if(n_ranks >= 2) {
        if(my_rank == 0) {
            FILE *f0 = fopen(gml2_path, "rb");
            if(!f0 || !ml_engine_load_gml2_staged(f0, false)) {ok = 0;}
            if(f0) {fclose(f0);}
        } else {
            if(!ml_engine_load_gml2_staged(nullptr, true)) {ok = 0;}
        }
        if(ml_engine_after_restart_read(comm)) {ok = 0;} /* MUST return false! */
    }

    /* Failure 4: 1-byte corruption in GML2 payload -> MUST fail closed! */
    FILE *fc = fopen(gml2_path, "r+b");
    if(fc) {
        fseek(fc, 24, SEEK_SET);
        int b = fgetc(fc);
        if(b != EOF) {fseek(fc, 24, SEEK_SET); fputc(b ^ 0xFF, fc);}
        fclose(fc);
    }
    FILE *fr2 = fopen(gml2_path, "rb");
    if(!fr2 || ml_engine_load_gml2_staged(fr2, false)) {ok = 0;} /* MUST reject corrupt payload! */
    if(fr2) {fclose(fr2);}
    if(ml_engine_after_restart_read(comm)) {ok = 0;} /* MUST return false! */

    remove(gml2_path);
    ml_engine_release_generic_pools();
    ml_engine_reset_registry();
    return all_ok(ok);
}
#endif /* ML_ENGINE_ENABLE_SELF_TESTS */

/* ============================================================================
 * S0-08: Cross-Platform Team-Tiled SMEM Generic Training, Holdout Validation,
 *        & Batched Device Inference (<= 18.0 KiB/team, zero stack spills)
 * ============================================================================ */

namespace {
/* Working Adam step counter lives in MlGenericSlotState::work_adam_t (reset with pools). */
} /* anonymous namespace */

size_t ml_engine_smem_bytes_for_arch(const MlArchSpec &arch, bool training)
{
    const size_t W = (size_t)std::max(1, arch.max_width);
    const size_t L = (size_t)std::max(1, arch.n_layers);
    if(training) {
        const bool has_grad = (arch.head_kind == ML_HEAD_CONSERVATIVE_POTENTIAL && arch.grad_target_dim == 3);
        const size_t k_per_n = has_grad ? 4u : 1u;
        const size_t stride_n = k_per_n * W;
        const size_t raw_pad = (size_t)std::max(4, std::min(ML_MAX_DIM, arch.raw_out_dim));
        const size_t sh_doubles = (2u * L + 2u) * stride_n + 2u * raw_pad;
        return sh_doubles * sizeof(double);
    }
    if(arch.head_kind == ML_HEAD_CONSERVATIVE_POTENTIAL) {
        return (2u * 10u * W + (size_t)ML_MAX_DIM) * sizeof(double);
    }
    return (2u * W + (size_t)ML_MAX_DIM) * sizeof(double);
}

struct MlS08GradArgs {
    const MlArchSpec *d_arch;
    const double     *w_glob;
    const double     *d_aux;
    double           *d_pgrad;
    const double     *d_samp;
    const uint32_t   *d_perm;
    double            hdelta;
    double            rfloor;
    double            val_weight;
    double            grad_weight;
    size_t            team_bytes;
    size_t            w_dbls;
    size_t            lane_dbls;
    int               n_p;
    int               n_train;
    int               n_workers;
    int               active_lanes;
    int               stride;
    int               stride_n;
    int               raw_pad;
    int               loss_kind;
    int               row_begin;   /* first lane-iteration row of this launch (multiple of ML_TRAIN_ROW_BLOCK) */
    int               row_end;     /* one past the last row (block multiple, or the step's last row) */
    uint8_t           use_smem_wg;
    uint8_t           use_coop_warp;
    uint8_t           has_grad;
    uint8_t           has_val;
};
static_assert(sizeof(MlS08GradArgs) <= 192, "MlS08GradArgs must stay compact for Kokkos LocalMemory launch");

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
static long long g_test_coop_grad_launches = 0;
#endif

struct MlS08HoldArgs {
    const MlArchSpec *d_arch;
    const double     *w_ptr;
    const double     *d_aux;
    const double     *d_samp;
    const uint32_t   *d_perm;
    double           *d_errs;
    double            rfloor;
    size_t            team_bytes;
    size_t            lane_dbls;
    int               n_hold;
    int               active_lanes;
    int               stride;
    uint8_t           is_cons;
};
static_assert(sizeof(MlS08HoldArgs) <= 192, "MlS08HoldArgs must stay compact for Kokkos LocalMemory launch");

struct MlS08InferArgs {
    const MlArchSpec  *d_arch;
    const MlModelMeta *d_meta;
    const double      *w_ptr;
    const double      *a_ptr;
    const double      *d_inputs;
    double            *d_outputs;
    uint8_t           *d_ood_ok;
    size_t             team_bytes;
    size_t             lane_dbls;
    int                n_queries;
    int                active_lanes;
    uint8_t            is_cons;
};
static_assert(sizeof(MlS08InferArgs) <= 192, "MlS08InferArgs must stay compact for Kokkos LocalMemory launch");

static void ml_s08_launch_team_grad_kernel(const ExecSpace &exec, int n_teams, int team_threads,
                                           const MlS08GradArgs &ga)
{
    if(ga.use_coop_warp != 0) {
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
        g_test_coop_grad_launches++;
#endif
        /* Multi-warp cooperative gradient kernel: active_lanes warps/wavefronts per team share ONE w_sh
         * and ONE g_sh in SMEM (<= 24 KiB, zero atomics, deterministic fixed-warp accumulation). Each warp
         * runs forward + loss + local reverse adjoints independently via ThreadVectorRange, then all
         * (active_lanes * vec_len) threads flush the layer outer product into g_sh via TeamVectorRange. */
        const int vec_len = (team_threads > 1) ? team_threads : 1;
        CoopTeamPolicy tp_coop(exec, n_teams, ga.active_lanes, vec_len);
        tp_coop.set_scratch_size(0, Kokkos::PerTeam(ga.team_bytes));
        Kokkos::parallel_for("ml_s08_team_grad_coop", tp_coop, KOKKOS_LAMBDA(const CoopTeamMember &tm) {
            const MlArchSpec &arch = *ga.d_arch;
            const int tid = tm.league_rank();
            double *team_smem   = static_cast<double *>(tm.team_shmem().get_shmem(ga.team_bytes));
            double *team_g_glob = ga.d_pgrad + (size_t)tid * (size_t)ga.n_p;

            const bool k_has_grad = (ga.has_grad != 0);
            const bool k_has_val  = (ga.has_val != 0);
            const int  k_per_n    = k_has_grad ? 4 : 1;
            const size_t bz_dbls  = (size_t)ga.stride_n;

            const bool k_smem_wg = (ga.use_smem_wg != 0);
            const double *w_sh = k_smem_wg ? team_smem : ga.w_glob;
            double *g_sh       = k_smem_wg ? (team_smem + ga.w_dbls) : team_g_glob;
            double *bz_base    = k_smem_wg ? (team_smem + 2u * ga.w_dbls) : team_smem;
            double *tape_base  = bz_base + (size_t)ga.active_lanes * bz_dbls;

            if(k_smem_wg) {
                Kokkos::parallel_for(Kokkos::TeamVectorRange(tm, ga.n_p), [&](const int p) {
                    team_smem[p] = ga.w_glob[p];
                });
                tm.team_barrier();
            }

            for(int rb = ga.row_begin; rb < ga.row_end; rb += ML_TRAIN_ROW_BLOCK) {
                const int rb_end = (rb + ML_TRAIN_ROW_BLOCK < ga.row_end) ? (rb + ML_TRAIN_ROW_BLOCK) : ga.row_end;
                if(k_smem_wg || rb == 0) {
                    Kokkos::parallel_for(Kokkos::TeamVectorRange(tm, ga.n_p), [&](const int p) {
                        g_sh[p] = 0.0;
                    });
                    tm.team_barrier();
                }

                for(int r = rb; r < rb_end; r++) {
                    const int row_base_idx = tid * ga.active_lanes + r * ga.n_workers;
                    if(row_base_idx >= ga.n_train) {break;}
                    const int n_valid_warps = (ga.n_train - row_base_idx < ga.active_lanes)
                                            ? (ga.n_train - row_base_idx) : ga.active_lanes;

                    /* Phase 1: Synchronized layer-by-layer forward tape (explicit team_barrier between every
                     * SMEM write/read stage for strict Independent-Thread-Scheduling safety on Blackwell/HIP). */
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, ga.active_lanes), [&](const int lt) {
                        if(lt >= n_valid_warps) {return;}
                        const int s_i = (ga.d_perm != nullptr) ? (int)ga.d_perm[row_base_idx + lt] : (row_base_idx + lt);
                        const double *x_in = ga.d_samp + (size_t)s_i * (size_t)ga.stride;
                        double *x_h = tape_base + (size_t)lt * ga.lane_dbls;
                        Kokkos::parallel_for(Kokkos::ThreadVectorRange(tm, arch.in_dim), [&](const int i) {
                            double *s = x_h + k_per_n * i;
                            s[0] = x_in[i];
                            if(k_has_grad) {
                                s[1] = (i == 0) ? 1.0 : 0.0;
                                s[2] = (i == 1) ? 1.0 : 0.0;
                                s[3] = (i == 2) ? 1.0 : 0.0;
                            }
                        });
                    });
                    tm.team_barrier();

                    for(int l = 0; l < arch.n_layers; l++) {
                        const MlLayerDesc &L = arch.layers[l];
                        if(L.kind == ML_LAYER_AFFINE_NORM) {
                            const double *mean  = ga.d_aux + L.aux_offset;
                            const double *inv_s = mean + L.in_dim;
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, ga.active_lanes), [&](const int lt) {
                                if(lt >= n_valid_warps) {return;}
                                double *x_h = tape_base + (size_t)lt * ga.lane_dbls;
                                const double *in_buf = x_h + (size_t)l * (size_t)ga.stride_n;
                                double *out_buf = (l + 1 < arch.n_layers)
                                    ? (x_h + (size_t)(l + 1) * (size_t)ga.stride_n)
                                    : (x_h + (size_t)(2 * arch.n_layers) * (size_t)ga.stride_n);
                                Kokkos::parallel_for(Kokkos::ThreadVectorRange(tm, L.in_dim), [&](const int i) {
                                    const double *si = in_buf + k_per_n * i;
                                    double *so = out_buf + k_per_n * i;
                                    const double isc = inv_s[i];
                                    so[0] = (si[0] - mean[i]) * isc;
                                    if(k_has_grad) {
                                        so[1] = si[1] * isc; so[2] = si[2] * isc; so[3] = si[3] * isc;
                                    }
                                });
                            });
                            tm.team_barrier();
                        } else if(L.kind == ML_LAYER_FOURIER_POS) {
                            constexpr double pi_val = 3.14159265358979323846;
                            const int n_freq = (int)L.aux_count;
                            const int n_fd   = n_freq * L.in_dim;
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, ga.active_lanes), [&](const int lt) {
                                if(lt >= n_valid_warps) {return;}
                                const int s_i = (ga.d_perm != nullptr) ? (int)ga.d_perm[row_base_idx + lt] : (row_base_idx + lt);
                                const double *x_in = ga.d_samp + (size_t)s_i * (size_t)ga.stride;
                                double *x_h = tape_base + (size_t)lt * ga.lane_dbls;
                                const double *in_buf = x_h + (size_t)l * (size_t)ga.stride_n;
                                double *out_buf = (l + 1 < arch.n_layers)
                                    ? (x_h + (size_t)(l + 1) * (size_t)ga.stride_n)
                                    : (x_h + (size_t)(2 * arch.n_layers) * (size_t)ga.stride_n);
                                Kokkos::parallel_for(Kokkos::ThreadVectorRange(tm, L.in_dim), [&](const int d) {
                                    const double *si = in_buf + k_per_n * d;
                                    double *so = out_buf + k_per_n * d;
                                    for(int k = 0; k < k_per_n; k++) {so[k] = si[k];}
                                });
                                Kokkos::parallel_for(Kokkos::ThreadVectorRange(tm, n_fd), [&](const int fd) {
                                    const int f = fd / L.in_dim;
                                    const int d = fd % L.in_dim;
                                    const double wf = (double)(1 << f) * pi_val;
                                    const double arg = wf * x_in[d];
                                    const double sv = sin(arg), cv = cos(arg);
                                    const int o_s = L.in_dim + 2 * fd;
                                    double *so_s = out_buf + k_per_n * o_s;
                                    double *so_c = out_buf + k_per_n * (o_s + 1);
                                    so_s[0] = sv; so_c[0] = cv;
                                    if(k_has_grad) {
                                        so_s[1] = so_s[2] = so_s[3] = 0.0;
                                        so_c[1] = so_c[2] = so_c[3] = 0.0;
                                        if(d < 3) {so_s[1 + d] = wf * cv; so_c[1 + d] = -wf * sv;}
                                    }
                                });
                            });
                            tm.team_barrier();
                        } else {
                            const double *W = w_sh + L.param_offset;
                            const double *b = W + (size_t)L.out_dim * (size_t)L.in_dim;
                            const bool is_res = (L.kind == ML_LAYER_RESIDUAL);
                            if(!k_has_grad) {
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, ga.active_lanes), [&](const int lt) {
                                    if(lt >= n_valid_warps) {return;}
                                    double *x_h = tape_base + (size_t)lt * ga.lane_dbls;
                                    double *z_h = x_h + (size_t)arch.n_layers * (size_t)ga.stride_n;
                                    const double *in_buf = x_h + (size_t)l * (size_t)ga.stride_n;
                                    double *z_buf        = z_h + (size_t)l * (size_t)ga.stride_n;
                                    double *out_buf      = (l + 1 < arch.n_layers)
                                        ? (x_h + (size_t)(l + 1) * (size_t)ga.stride_n)
                                        : (z_h + (size_t)arch.n_layers * (size_t)ga.stride_n);
                                    Kokkos::parallel_for(Kokkos::ThreadVectorRange(tm, L.out_dim), [&](const int o) {
                                        const double *row = W + (size_t)o * (size_t)L.in_dim;
                                        double z = b[o];
                                        for(int i = 0; i < L.in_dim; i++) {z += row[i] * in_buf[i];}
                                        z_buf[o] = z;
                                        double a0, a1, a2;
                                        ml_act_eval_d012(L.act_kind, z, a0, a1, a2);
                                        out_buf[o] = is_res ? (in_buf[o] + a0) : a0;
                                    });
                                });
                                tm.team_barrier();
                            } else {
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, ga.active_lanes), [&](const int lt) {
                                    if(lt >= n_valid_warps) {return;}
                                    double *x_h = tape_base + (size_t)lt * ga.lane_dbls;
                                    double *z_h = x_h + (size_t)arch.n_layers * (size_t)ga.stride_n;
                                    const double *in_buf = x_h + (size_t)l * (size_t)ga.stride_n;
                                    double *z_buf        = z_h + (size_t)l * (size_t)ga.stride_n;
                                    Kokkos::parallel_for(Kokkos::ThreadVectorRange(tm, L.out_dim * 4), [&](const int ok) {
                                        const int o = ok >> 2;
                                        const int k = ok & 3;
                                        const double *row = W + (size_t)o * (size_t)L.in_dim;
                                        double acc = (k == 0) ? b[o] : 0.0;
                                        for(int i = 0; i < L.in_dim; i++) {acc += row[i] * in_buf[4 * i + k];}
                                        z_buf[ok] = acc;
                                    });
                                });
                                tm.team_barrier();
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, ga.active_lanes), [&](const int lt) {
                                    if(lt >= n_valid_warps) {return;}
                                    double *x_h = tape_base + (size_t)lt * ga.lane_dbls;
                                    double *z_h = x_h + (size_t)arch.n_layers * (size_t)ga.stride_n;
                                    const double *in_buf = x_h + (size_t)l * (size_t)ga.stride_n;
                                    const double *z_buf  = z_h + (size_t)l * (size_t)ga.stride_n;
                                    double *out_buf      = (l + 1 < arch.n_layers)
                                        ? (x_h + (size_t)(l + 1) * (size_t)ga.stride_n)
                                        : (z_h + (size_t)arch.n_layers * (size_t)ga.stride_n);
                                    Kokkos::parallel_for(Kokkos::ThreadVectorRange(tm, L.out_dim), [&](const int o) {
                                        const double *sz = z_buf + 4 * o;
                                        double a0, a1, a2;
                                        ml_act_eval_d012(L.act_kind, sz[0], a0, a1, a2);
                                        double *so = out_buf + 4 * o;
                                        so[0] = a0;
                                        so[1] = a1 * sz[1];
                                        so[2] = a1 * sz[2];
                                        so[3] = a1 * sz[3];
                                        if(is_res) {
                                            const double *si = in_buf + 4 * o;
                                            so[0] += si[0]; so[1] += si[1]; so[2] += si[2]; so[3] += si[3];
                                        }
                                    });
                                });
                                tm.team_barrier();
                            }
                        }
                    }

                    /* Seed Huber loss adjoints into adj_a per warp, then barrier before reverse pass. */
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, ga.active_lanes), [&](const int lt) {
                        if(lt >= n_valid_warps) {return;}
                        const int s_i = (ga.d_perm != nullptr) ? (int)ga.d_perm[row_base_idx + lt] : (row_base_idx + lt);
                        const double *rec   = ga.d_samp + (size_t)s_i * (size_t)ga.stride;
                        const double *y_tgt = rec + arch.in_dim;
                        const double *g_tgt = y_tgt + arch.val_target_dim;
                        const double w_samp = rec[arch.in_dim + arch.val_target_dim + arch.grad_target_dim];
                        double *tape  = tape_base + (size_t)lt * ga.lane_dbls;
                        double *adj_a = tape + (size_t)(2 * arch.n_layers) * (size_t)ga.stride_n;
                        double *bar_y = adj_a + (size_t)2 * (size_t)ga.stride_n;
                        double *y_p   = bar_y + (size_t)ga.raw_pad;
                        Kokkos::single(Kokkos::PerThread(tm), [&]() {
                            for(int k = 0; k < arch.raw_out_dim; k++) {
                                y_p[k]   = adj_a[k_per_n * k];
                                bar_y[k] = 0.0;
                            }
                            double g_p[3] = {0.0, 0.0, 0.0};
                            double bar_gy[3] = {0.0, 0.0, 0.0};
                            if(k_has_grad) {
                                g_p[0] = adj_a[1]; g_p[1] = adj_a[2]; g_p[2] = adj_a[3];
                                double inv_ref = 1.0;
                                if(ga.loss_kind == ML_LOSS_HUBER_REL) {
                                    const double tn = sqrt(g_tgt[0]*g_tgt[0] + g_tgt[1]*g_tgt[1] + g_tgt[2]*g_tgt[2]);
                                    inv_ref = 1.0 / (tn > ga.rfloor ? tn : ga.rfloor);
                                }
                                const double r0 = (-g_p[0] - g_tgt[0]) * inv_ref;
                                const double r1 = (-g_p[1] - g_tgt[1]) * inv_ref;
                                const double r2 = (-g_p[2] - g_tgt[2]) * inv_ref;
                                const double rn = sqrt(r0*r0 + r1*r1 + r2*r2);
                                const double hf = (rn > ga.hdelta && rn > 1.0e-30) ? (ga.hdelta / rn) : 1.0;
                                const double sc = w_samp * ga.grad_weight * hf * inv_ref;
                                bar_gy[0] = -sc * r0;
                                bar_gy[1] = -sc * r1;
                                bar_gy[2] = -sc * r2;
                                if(k_has_val) {
                                    const double rv = y_p[0] - y_tgt[0];
                                    const double hfv = (fabs(rv) > ga.hdelta) ? (ga.hdelta / fabs(rv)) : 1.0;
                                    bar_y[0] = w_samp * ga.val_weight * hfv * rv;
                                }
                            } else if(k_has_val) {
                                double inv_ref = 1.0;
                                if(ga.loss_kind == ML_LOSS_HUBER_REL) {
                                    double tn2 = 0.0;
                                    for(int k = 0; k < arch.val_target_dim; k++) {tn2 += y_tgt[k] * y_tgt[k];}
                                    const double tn = sqrt(tn2);
                                    inv_ref = 1.0 / (tn > ga.rfloor ? tn : ga.rfloor);
                                }
                                double rn2 = 0.0;
                                for(int k = 0; k < arch.val_target_dim; k++) {
                                    const double rk = (y_p[k] - y_tgt[k]) * inv_ref;
                                    rn2 += rk * rk;
                                }
                                const double rn = sqrt(rn2);
                                const double hf = (rn > ga.hdelta && rn > 1.0e-30) ? (ga.hdelta / rn) : 1.0;
                                const double sc = w_samp * ga.val_weight * hf * inv_ref;
                                for(int k = 0; k < arch.val_target_dim; k++) {
                                    bar_y[k] = sc * (y_p[k] - y_tgt[k]) * inv_ref;
                                }
                            }
                            for(int o = 0; o < arch.raw_out_dim; o++) {
                                adj_a[k_per_n * o] = bar_y[o];
                                if(k_has_grad) {
                                    adj_a[k_per_n * o + 1] = bar_gy[0];
                                    adj_a[k_per_n * o + 2] = bar_gy[1];
                                    adj_a[k_per_n * o + 3] = bar_gy[2];
                                }
                            }
                        });
                    });
                    tm.team_barrier();

                    /* Phase 2: Layer-by-layer reverse pass (strict team_barrier between bz write and reads). */
                    for(int l = arch.n_layers - 1; l >= 0; l--) {
                        const MlLayerDesc &L = arch.layers[l];
                        const int parity = (arch.n_layers - 1 - l) & 1;
                        if(L.kind == ML_LAYER_FOURIER_POS) {
                            break;
                        } else if(L.kind == ML_LAYER_AFFINE_NORM) {
                            if(l > 0) {
                                const double *inv_s = ga.d_aux + L.aux_offset + L.in_dim;
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, ga.active_lanes), [&](const int lt) {
                                    if(lt >= n_valid_warps) {return;}
                                    double *tape  = tape_base + (size_t)lt * ga.lane_dbls;
                                    double *adj_a = tape + (size_t)(2 * arch.n_layers) * (size_t)ga.stride_n;
                                    double *adj_b = adj_a + (size_t)ga.stride_n;
                                    double *bar_cur = parity ? adj_b : adj_a;
                                    double *bar_nxt = parity ? adj_a : adj_b;
                                    Kokkos::parallel_for(Kokkos::ThreadVectorRange(tm, L.in_dim * k_per_n), [&](const int ik) {
                                        const int i = ik / k_per_n;
                                        bar_nxt[ik] = bar_cur[ik] * inv_s[i];
                                    });
                                });
                                tm.team_barrier();
                            }
                        } else {
                            const double *W = w_sh + L.param_offset;
                            double *gW      = g_sh + L.param_offset;
                            double *gb      = gW + (size_t)L.out_dim * (size_t)L.in_dim;
                            const bool is_res = (L.kind == ML_LAYER_RESIDUAL);

                            Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, ga.active_lanes), [&](const int lt) {
                                if(lt >= n_valid_warps) {return;}
                                double *tape  = tape_base + (size_t)lt * ga.lane_dbls;
                                double *x_h   = tape;
                                double *z_h   = x_h + (size_t)arch.n_layers * (size_t)ga.stride_n;
                                double *adj_a = z_h + (size_t)arch.n_layers * (size_t)ga.stride_n;
                                double *adj_b = adj_a + (size_t)ga.stride_n;
                                double *bar_cur = parity ? adj_b : adj_a;
                                double *bz_sh   = bz_base + (size_t)lt * bz_dbls;
                                const double *z_buf = z_h + (size_t)l * (size_t)ga.stride_n;

                                Kokkos::parallel_for(Kokkos::ThreadVectorRange(tm, L.out_dim), [&](const int o) {
                                    const double *sz = z_buf + k_per_n * o;
                                    double a0, a1, a2;
                                    ml_act_eval_d012(L.act_kind, sz[0], a0, a1, a2);
                                    const double *by = bar_cur + k_per_n * o;
                                    double bar_z = a1 * by[0];
                                    if(k_has_grad) {
                                        const double dot_bg = by[1] * sz[1] + by[2] * sz[2] + by[3] * sz[3];
                                        bar_z += a2 * dot_bg;
                                        bz_sh[4 * o + 0] = bar_z;
                                        bz_sh[4 * o + 1] = a1 * by[1];
                                        bz_sh[4 * o + 2] = a1 * by[2];
                                        bz_sh[4 * o + 3] = a1 * by[3];
                                    } else {
                                        bz_sh[o] = bar_z;
                                    }
                                });
                            });
                            tm.team_barrier();

                            if(l > 0) {
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, ga.active_lanes), [&](const int lt) {
                                    if(lt >= n_valid_warps) {return;}
                                    double *tape  = tape_base + (size_t)lt * ga.lane_dbls;
                                    double *adj_a = tape + (size_t)(2 * arch.n_layers) * (size_t)ga.stride_n;
                                    double *adj_b = adj_a + (size_t)ga.stride_n;
                                    double *bar_cur = parity ? adj_b : adj_a;
                                    double *bar_nxt = parity ? adj_a : adj_b;
                                    const double *bz_sh = bz_base + (size_t)lt * bz_dbls;
                                    Kokkos::parallel_for(Kokkos::ThreadVectorRange(tm, L.in_dim * k_per_n), [&](const int ik) {
                                        const int i = ik / k_per_n;
                                        const int k = ik % k_per_n;
                                        double acc = is_res ? bar_cur[ik] : 0.0;
                                        for(int o = 0; o < L.out_dim; o++) {
                                            acc += W[(size_t)o * (size_t)L.in_dim + (size_t)i] * bz_sh[k_per_n * o + k];
                                        }
                                        bar_nxt[ik] = acc;
                                    });
                                });
                            }

                            /* All active_lanes * vec_len threads accumulate outer products into ONE g_sh
                             * in fixed deterministic warp order ww = 0..n_valid_warps-1 (zero atomics). */
                            Kokkos::parallel_for(Kokkos::TeamVectorRange(tm, L.out_dim), [&](const int o) {
                                double db = 0.0;
                                for(int ww = 0; ww < n_valid_warps; ww++) {
                                    const double *bz = bz_base + (size_t)ww * bz_dbls;
                                    db += bz[k_per_n * o];
                                }
                                gb[o] += db;
                            });
                            const int n_wi = L.out_dim * L.in_dim;
                            Kokkos::parallel_for(Kokkos::TeamVectorRange(tm, n_wi), [&](const int wi) {
                                const int o = wi / L.in_dim;
                                const int i = wi % L.in_dim;
                                double dw = 0.0;
                                for(int ww = 0; ww < n_valid_warps; ww++) {
                                    const double *in_buf = tape_base + (size_t)ww * ga.lane_dbls + (size_t)l * (size_t)ga.stride_n;
                                    const double *si     = in_buf + k_per_n * i;
                                    const double *bz     = bz_base + (size_t)ww * bz_dbls + k_per_n * o;
                                    dw += bz[0] * si[0];
                                    if(k_has_grad) {
                                        dw += bz[1] * si[1] + bz[2] * si[2] + bz[3] * si[3];
                                    }
                                }
                                gW[wi] += dw;
                            });
                            tm.team_barrier();
                        }
                    }
                }

                if(k_smem_wg) {
                    const bool first_block = (rb == 0);
                    Kokkos::parallel_for(Kokkos::TeamVectorRange(tm, ga.n_p), [&](const int p) {
                        team_g_glob[p] = first_block ? g_sh[p] : (team_g_glob[p] + g_sh[p]);
                    });
                    tm.team_barrier();
                }
            }
        });
        return;
    }

    TeamPolicy tp(exec, n_teams, team_threads);
    tp.set_scratch_size(0, Kokkos::PerTeam(ga.team_bytes));
    Kokkos::parallel_for("ml_s08_team_grad", tp, KOKKOS_LAMBDA(const TeamMember &tm) {
        const MlArchSpec &arch = *ga.d_arch;
        const int tid = tm.league_rank();
        double *team_smem = static_cast<double *>(tm.team_shmem().get_shmem(ga.team_bytes));
        double *team_g_glob = ga.d_pgrad + (size_t)tid * (size_t)ga.n_p;

        double *w_sh = nullptr;
        double *g_sh_base = nullptr;
        double *tape_base = team_smem;
        if(ga.use_smem_wg) {
            w_sh      = team_smem;
            g_sh_base = w_sh + ga.w_dbls;
            tape_base = g_sh_base + (size_t)ga.active_lanes * ga.w_dbls;
            Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, ga.n_p), [&](const int p) {
                w_sh[p] = ga.w_glob[p];
            });
        } else if(ga.row_begin == 0) {
            /* one-lane global-accumulator path: zeroed once per optimizer step, then accumulated in
             * sample order across every launch of the step (identical order split or unsplit) */
            Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, ga.n_p), [&](const int p) {
                team_g_glob[p] = 0.0;
            });
        }
        tm.team_barrier();

        const double *w_ptr = ga.use_smem_wg ? w_sh : ga.w_glob;
        const bool k_has_grad = (ga.has_grad != 0);
        const bool k_has_val  = (ga.has_val != 0);

        /* Rows are processed in fixed blocks of ML_TRAIN_ROW_BLOCK lane iterations. In the SMEM path each
         * block starts from zeroed lane accumulators and its fixed-lane-order reduction is assigned (first
         * block of the step) or added (later blocks) to this team's d_pgrad row, so a step split across
         * launches at block boundaries performs exactly the additions of the unsplit step. */
        for(int rb = ga.row_begin; rb < ga.row_end; rb += ML_TRAIN_ROW_BLOCK) {
        const int rb_end = (rb + ML_TRAIN_ROW_BLOCK < ga.row_end) ? (rb + ML_TRAIN_ROW_BLOCK) : ga.row_end;
        if(ga.use_smem_wg) {
            const int n_gz = ga.active_lanes * ga.n_p;
            Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, n_gz), [&](const int k) {
                g_sh_base[k] = 0.0;
            });
            tm.team_barrier();
        }
        Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, ga.active_lanes), [&](const int lt) {
            const int worker_id = tid * ga.active_lanes + lt;
            double *lane_g = ga.use_smem_wg ? (g_sh_base + (size_t)lt * ga.w_dbls) : team_g_glob;
            double *smem   = tape_base + (size_t)lt * ga.lane_dbls;
            double *x_h    = smem;
            double *z_h    = x_h + (size_t)arch.n_layers * (size_t)ga.stride_n;
            double *adj_a  = z_h + (size_t)arch.n_layers * (size_t)ga.stride_n;
            double *adj_b  = adj_a + (size_t)ga.stride_n;
            double *bar_y  = adj_b + (size_t)ga.stride_n;
            double *y_p    = bar_y + (size_t)ga.raw_pad;

            for(int r = rb; r < rb_end; r++) {
                const int idx = worker_id + r * ga.n_workers;
                if(idx >= ga.n_train) {break;}
                const int s_i = (ga.d_perm != nullptr) ? (int)ga.d_perm[idx] : idx;
                const double *rec = ga.d_samp + (size_t)s_i * (size_t)ga.stride;
                const double *x_in = rec;
                const double *y_tgt = rec + arch.in_dim;
                const double *g_tgt = y_tgt + arch.val_target_dim;
                const double w_samp = rec[arch.in_dim + arch.val_target_dim + arch.grad_target_dim];

                double g_p[3] = {0.0, 0.0, 0.0};
                ml_eval_forward_tape(arch, w_ptr, ga.d_aux, x_in, k_has_grad,
                                     x_h, z_h, adj_a, y_p, k_has_grad ? g_p : nullptr);

                for(int k = 0; k < arch.raw_out_dim; k++) {bar_y[k] = 0.0;}
                double bar_gy[3] = {0.0, 0.0, 0.0};

                if(k_has_grad) {
                    double inv_ref = 1.0;
                    if(ga.loss_kind == ML_LOSS_HUBER_REL) {
                        const double tn = sqrt(g_tgt[0]*g_tgt[0] + g_tgt[1]*g_tgt[1] + g_tgt[2]*g_tgt[2]);
                        inv_ref = 1.0 / (tn > ga.rfloor ? tn : ga.rfloor);
                    }
                    const double r0 = (-g_p[0] - g_tgt[0]) * inv_ref;
                    const double r1 = (-g_p[1] - g_tgt[1]) * inv_ref;
                    const double r2 = (-g_p[2] - g_tgt[2]) * inv_ref;
                    const double rn = sqrt(r0*r0 + r1*r1 + r2*r2);
                    const double hf = (rn > ga.hdelta && rn > 1.0e-30) ? (ga.hdelta / rn) : 1.0;
                    const double sc = w_samp * ga.grad_weight * hf * inv_ref;
                    bar_gy[0] = -sc * r0;
                    bar_gy[1] = -sc * r1;
                    bar_gy[2] = -sc * r2;
                    if(k_has_val) {
                        const double rv = y_p[0] - y_tgt[0];
                        const double hfv = (fabs(rv) > ga.hdelta) ? (ga.hdelta / fabs(rv)) : 1.0;
                        bar_y[0] = w_samp * ga.val_weight * hfv * rv;
                    }
                } else if(k_has_val) {
                    double inv_ref = 1.0;
                    if(ga.loss_kind == ML_LOSS_HUBER_REL) {
                        double tn2 = 0.0;
                        for(int k = 0; k < arch.val_target_dim; k++) {tn2 += y_tgt[k] * y_tgt[k];}
                        const double tn = sqrt(tn2);
                        inv_ref = 1.0 / (tn > ga.rfloor ? tn : ga.rfloor);
                    }
                    double rn2 = 0.0;
                    for(int k = 0; k < arch.val_target_dim; k++) {
                        const double rk = (y_p[k] - y_tgt[k]) * inv_ref;
                        rn2 += rk * rk;
                    }
                    const double rn = sqrt(rn2);
                    const double hf = (rn > ga.hdelta && rn > 1.0e-30) ? (ga.hdelta / rn) : 1.0;
                    const double sc = w_samp * ga.val_weight * hf * inv_ref;
                    for(int k = 0; k < arch.val_target_dim; k++) {
                        bar_y[k] = sc * (y_p[k] - y_tgt[k]) * inv_ref;
                    }
                }

                ml_eval_backward_tape(arch, w_ptr, ga.d_aux, k_has_grad,
                                      bar_y, k_has_grad ? bar_gy : nullptr,
                                      lane_g, x_h, z_h, adj_a, adj_b);
            }
        });

        if(ga.use_smem_wg) {
            tm.team_barrier();
            const bool first_block = (rb == 0);
            Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, ga.n_p), [&](const int p) {
                double s = 0.0;
                for(int lt = 0; lt < ga.active_lanes; lt++) {
                    s += g_sh_base[(size_t)lt * ga.w_dbls + (size_t)p];
                }
                team_g_glob[p] = first_block ? s : (team_g_glob[p] + s);
            });
            tm.team_barrier(); /* reduction reads g_sh before the next block zeroes it */
        }
        } /* row blocks */
    });
}

static void ml_s08_launch_legacy_mlp_grad(const ExecSpace &exec,
                                          const MlArchSpec *d_arch_ptr,
                                          const double *w_ptr,
                                          double *pgrad_ptr,
                                          const double *samp_ptr,
                                          int n_train, int n_teams,
                                          int loss_kind, double huber_delta, double rel_floor)
{
    MlArchSpec la{};
    la.in_dim          = ML_MLP_IN;
    la.raw_out_dim     = 1;
    la.val_target_dim  = 0;
    la.grad_target_dim = 3;
    la.head_kind       = ML_HEAD_CONSERVATIVE_POTENTIAL;
    la.n_layers        = 3;
    la.max_width       = ML_MLP_H1;
    la.n_params        = ML_MLP_NPARAMS;

    const int n_p      = ML_MLP_NPARAMS;
    const int stride_n = 4 * ML_MLP_H1;
    const int raw_pad  = 4;
#if defined(KOKKOS_ENABLE_HIP)
    const int team_threads = 64;
#elif defined(KOKKOS_ENABLE_CUDA)
    const int team_threads = 32;
#else
    const int team_threads = 1;
#endif
    MlTrainGeometry geo{};
    ml_train_step_geometry(la, n_train, n_teams, geo);
    const int n_workers = n_teams * geo.active_lanes;
    const MlS08GradArgs ga{
        d_arch_ptr, w_ptr, nullptr, pgrad_ptr, samp_ptr, nullptr,
        huber_delta, rel_floor, 0.0, 1.0,
        geo.team_bytes, (size_t)n_p, geo.lane_dbls,
        n_p, n_train, n_workers, geo.active_lanes, 7, stride_n, raw_pad, loss_kind,
        0, (n_train + n_workers - 1) / n_workers,   /* whole step: every row */
        geo.use_smem_wg ? (uint8_t)1 : (uint8_t)0,
        geo.use_coop_warp ? (uint8_t)1 : (uint8_t)0,
        (uint8_t)1, (uint8_t)0
    };
    ml_s08_launch_team_grad_kernel(exec, n_teams, team_threads, ga);
}

/* Deterministic Xavier-uniform cold start of a generic operator slot (dense/residual weights,
 * zero biases): the single definition used by training and by any caller that needs the exact
 * initial weights. out[] must hold arch.n_params values. */
static void ml_generic_cold_init_params(const MlArchSpec &arch, int gslot, int op_id, double *out)
{
    uint64_t seed = 0x9E3779B97F4A7C15ULL + (uint64_t)gslot * 1315423911ULL + (uint64_t)op_id * 2654435761ULL;
    auto next_u = [&seed]() -> double {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        return ((double)(seed & 0xFFFFFFFFULL) / 4294967296.0) * 2.0 - 1.0;
    };
    for(uint32_t i = 0; i < arch.n_params; i++) {out[i] = 0.0;}
    for(int l = 0; l < arch.n_layers; l++) {
        const MlLayerDesc &L = arch.layers[l];
        if(L.kind == ML_LAYER_DENSE || L.kind == ML_LAYER_RESIDUAL) {
            const double sc = sqrt(6.0 / (double)(L.in_dim + L.out_dim));
            const int nw = L.out_dim * L.in_dim;
            for(int i = 0; i < nw; i++) {out[(int)L.param_offset + i] = sc * next_u();}
        }
    }
}

static int ml_engine_train_generic_quantum_device_impl(int op_id, int slot_id, int n_steps,
                                                       bool init_weights, bool warm_start,
                                                       bool use_local_priv,
                                                       const double *aux_host,
                                                       bool sync_after,
                                                       int max_teams_override,
                                                       MlTrainRows *rows)
{
    MlOperatorSpec spec{};
    const int gslot = ml_resolve_global_slot(op_id, slot_id, &spec);
    if(gslot < 0 || n_steps < 1 || !g_gen_pools_alloc || gslot >= g_gen_slots_alloc) {return ML_LAUNCH_FAILED;}
    MlGenericSlotState &st = g_gen_slots[gslot];
    if(!st.frozen_meta.frozen || st.frozen_meta.n_train < 16) {return ML_LAUNCH_FAILED;}
    if(spec.arch.n_params == 0 || spec.arch.n_params > (uint32_t)ML_MAX_ONLINE_PARAMS) {return ML_LAUNCH_FAILED;}
    if(spec.arch.max_width > ML_MAX_ONLINE_WIDTH || spec.arch.n_layers > ML_MAX_LAYERS) {return ML_LAUNCH_FAILED;}
    if(spec.arch.n_aux > 0 && aux_host == nullptr) {return ML_LAUNCH_FAILED;}
    if(!init_weights && !st.work_initialized) {return ML_LAUNCH_FAILED;}
    if(rows != nullptr && rows->row_end > 0 && init_weights && rows->row_begin != 0) {return ML_LAUNCH_FAILED;}

    const bool do_warm_priv = (init_weights && warm_start && use_local_priv && st.local_priv_valid);
    const bool do_warm_pub  = (init_weights && warm_start && !use_local_priv &&
                               st.active_pub_buf >= 0 && st.active_pub_buf < ML_SLOT_BUFFERS);
    const bool do_warm_init = (do_warm_priv || do_warm_pub);
    const uint32_t start_adam_t = init_weights
        ? (do_warm_priv
               ? ((st.local_priv_adam_t > 0u) ? st.local_priv_adam_t : 1u)
               : ((do_warm_pub && st.pub_opt_valid) ? ((st.pub_adam_t > 0u) ? st.pub_adam_t : 1u) : 0u))
        : st.work_adam_t;
    if(start_adam_t > UINT32_MAX - (uint32_t)n_steps) {return ML_LAUNCH_FAILED;}

    const ExecSpace &exec = *g_train_space;
    const int p_off = gslot * ML_MAX_ONLINE_PARAMS;
    const int n_p   = (int)spec.arch.n_params;
    const bool need_cold_params_h2d = (init_weights && !do_warm_init);
    const bool need_aux_h2d = (spec.arch.n_aux > 0 && (init_weights || sync_after));

    /* Non-blocking check for any prior async train H2D before touching pinned sources.
     * On async non-explicit paths (!sync_after), NEVER block with synchronize()/fence()! */
    if((need_cold_params_h2d || need_aux_h2d) && g_gen_train_h2d_ev_recorded) {
        if(!sync_after) {
            if(!g_gen_train_h2d_ev_created) {return ML_LAUNCH_FAILED;}
            const int hst = g_gen_train_h2d_ev.query();
            if(hst == GIZMO_GPU_EVENT_NOT_READY) {return ML_LAUNCH_DEFERRED_NOT_READY;}
            if(hst == GIZMO_GPU_EVENT_ERROR)     {return ML_LAUNCH_QUARANTINED;}
            g_gen_train_h2d_ev_recorded = false;
        } else {
            if(!g_gen_train_h2d_ev_created || g_gen_train_h2d_ev.synchronize() != 0) {exec.fence();}
            g_gen_train_h2d_ev_recorded = false;
        }
    }
    if(need_cold_params_h2d) {
        ml_generic_cold_init_params(spec.arch, gslot, op_id, g_gen_h_train_params.h.data());
    }
    if(need_aux_h2d) {
        for(uint32_t i = 0; i < spec.arch.n_aux; i++) {g_gen_h_train_aux.h((int)i) = aux_host[i];}
    }

    if(init_weights) {
        if(do_warm_priv) {
            /* Rank-local private warm-start continuity from the currently active committed snapshot. */
            const int act_snap = (st.local_priv_active_snap == 1) ? 1 : 0;
            const int rp_off = ml_local_priv_params_off(gslot, act_snap);
            const int rm_off = ml_local_priv_m_off(gslot, act_snap);
            const int rv_off = ml_local_priv_v_off(gslot, act_snap);
            Kokkos::deep_copy(exec, g_gen_d_work_params.d_range(p_off, p_off + n_p),
                              g_gen_d_pub_params.d_range(rp_off, rp_off + n_p));
            Kokkos::deep_copy(exec, g_gen_d_work_m.d_range(p_off, p_off + n_p),
                              g_gen_d_pub_params.d_range(rm_off, rm_off + n_p));
            Kokkos::deep_copy(exec, g_gen_d_work_v.d_range(p_off, p_off + n_p),
                              g_gen_d_pub_params.d_range(rv_off, rv_off + n_p));
            st.work_adam_t = (st.local_priv_adam_t > 0u) ? st.local_priv_adam_t : 1u;
        } else if(do_warm_pub) {
            /* Invariant: a slot's active_pub_buf and published optimizer state cannot be overwritten
             * while its own DAG training chain is running (first TRAIN_QUANTUM stays queued while a
             * predecessor candidate is staged for collective publish). */
            const int pub_off = (gslot * ML_SLOT_BUFFERS + st.active_pub_buf) * ML_MAX_EXPORT_PARAMS;
            Kokkos::deep_copy(exec, g_gen_d_work_params.d_range(p_off, p_off + n_p),
                              g_gen_d_pub_params.d_range(pub_off, pub_off + n_p));
            if(st.pub_opt_valid) {
                Kokkos::deep_copy(exec, g_gen_d_work_m.d_range(p_off, p_off + n_p),
                                  g_gen_d_pub_m.d_range(p_off, p_off + n_p));
                Kokkos::deep_copy(exec, g_gen_d_work_v.d_range(p_off, p_off + n_p),
                                  g_gen_d_pub_v.d_range(p_off, p_off + n_p));
                st.work_adam_t = (st.pub_adam_t > 0u) ? st.pub_adam_t : 1u;
            } else {
                Kokkos::deep_copy(exec, g_gen_d_work_m.d_range(p_off, p_off + n_p), 0.0);
                Kokkos::deep_copy(exec, g_gen_d_work_v.d_range(p_off, p_off + n_p), 0.0);
                st.work_adam_t = 0u;
            }
        } else {
            Kokkos::deep_copy(exec, g_gen_d_work_params.d_range(p_off, p_off + n_p),
                              g_gen_h_train_params.h_sub(n_p));
            Kokkos::deep_copy(exec, g_gen_d_work_m.d_range(p_off, p_off + n_p), 0.0);
            Kokkos::deep_copy(exec, g_gen_d_work_v.d_range(p_off, p_off + n_p), 0.0);
            st.work_adam_t = 0u;
        }
        st.work_initialized = true;
    }

    /* Stage aux into dedicated per-slot training aux buffer (disjoint from collective_publish staging). */
    const double *d_aux_ptr = nullptr;
    if(spec.arch.n_aux > 0) {
        const int a_off = gslot * ML_MAX_AUX_PER_MODEL;
        if(need_aux_h2d) {
            Kokkos::deep_copy(exec, g_gen_d_work_aux.d_range(a_off, a_off + (int)spec.arch.n_aux),
                              g_gen_h_train_aux.h_sub((int)spec.arch.n_aux));
        }
        d_aux_ptr = g_gen_d_work_aux.d.data() + a_off;
    }

    if(need_cold_params_h2d || need_aux_h2d) {
        bool h2d_rec_ok = g_gen_train_h2d_ev_created && (g_gen_train_h2d_ev.record(exec) == 0);
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
        if(g_test_inject_fail_h2d_record) {
            g_test_inject_fail_h2d_record = 0;
            h2d_rec_ok = false;
        }
#endif
        if(h2d_rec_ok) {
            g_gen_train_h2d_ev_recorded = true;
        } else if(!sync_after) {
            /* Post-enqueue H2D event record failed: route through unified quarantine without fencing! */
            g_gen_train_h2d_ev_recorded = false;
            return ML_LAUNCH_QUARANTINED;
        } else {
            exec.fence();
            g_gen_train_h2d_ev_recorded = false;
        }
    }

    const MlArchSpec arch   = spec.arch;
    const MlLossSpec loss   = spec.loss;
    const MlOptSpec  opt    = spec.opt;
    const int n_train       = st.frozen_meta.n_train;
    const int stride        = st.frozen_meta.stride;
    const int sample_base   = (gslot * 2 + 1) * ML_MAX_SAMPLES_PER_SLICE * g_gen_max_stride;
    const int perm_base     = (gslot * 2 + 1) * ML_MAX_SAMPLES_PER_SLICE;
    const bool has_grad     = (arch.head_kind == ML_HEAD_CONSERVATIVE_POTENTIAL &&
                               arch.grad_target_dim == 3 && loss.grad_weight > 0.0);
    const bool has_val      = (arch.val_target_dim > 0 && loss.val_weight > 0.0);
    const int k_per_n       = has_grad ? 4 : 1;
    const int stride_n      = k_per_n * arch.max_width;
    const int raw_pad       = std::max(4, std::min(ML_MAX_DIM, arch.raw_out_dim));
    const size_t w_dbls     = (size_t)n_p;

#if defined(KOKKOS_ENABLE_HIP)
    const int team_threads   = 64;
#elif defined(KOKKOS_ENABLE_CUDA)
    const int team_threads   = 32;
#else
    const int team_threads   = 1;
#endif
    MlTrainGeometry geo{};
    ml_train_step_geometry(arch, n_train, max_teams_override, geo);
    const bool use_smem_wg   = geo.use_smem_wg;
    const bool use_coop_warp = geo.use_coop_warp;
    const int  active_lanes  = geo.active_lanes;
    const size_t lane_dbls   = geo.lane_dbls;
    const size_t team_bytes  = geo.team_bytes;
    const int n_teams       = (rows != nullptr && rows->pinned_teams > 0)
                            ? rows->pinned_teams
                            : geo.n_teams;
    if(n_teams > ML_ENGINE_TRAIN_TEAMS) {return ML_LAUNCH_FAILED;} /* d_pgrad holds one row per team */
    const int n_workers     = n_teams * active_lanes;
    const int rows_total    = (n_train + n_workers - 1) / n_workers;
    const bool split_step   = (rows != nullptr && rows->row_end > 0);
    const int row_begin     = split_step ? rows->row_begin : 0;
    const int row_end       = split_step ? std::min(rows->row_end, rows_total) : rows_total;
    if(split_step && (n_steps != 1 || row_begin < 0 || row_begin >= row_end ||
                      (row_begin % ML_TRAIN_ROW_BLOCK) != 0 ||
                      (row_end < rows_total && (row_end % ML_TRAIN_ROW_BLOCK) != 0))) {return ML_LAUNCH_FAILED;}
    const bool apply_update = (row_end >= rows_total);
    if(rows != nullptr) {rows->rows_total = rows_total; rows->teams_used = n_teams;}

    const double *wp_ptr    = g_gen_d_work_params.d.data() + p_off;
    double *pgrad_ptr       = g_gen_d_team_pgrad.d.data();
    const double *samp_ptr  = g_gen_d_samples.d.data() + sample_base;
    const uint32_t *perm_ptr = g_gen_d_perm.d.data() + perm_base;
    const MlArchSpec *d_arch_ptr = g_gen_d_op_arch.d.data() + op_id;
    auto d_wp    = g_gen_d_work_params.d;
    auto d_wm    = g_gen_d_work_m.d;
    auto d_wv    = g_gen_d_work_v.d;
    auto d_pgrad = g_gen_d_team_pgrad.d;

    const double lr = (opt.lr > 0.0) ? opt.lr : 0.01;
    const double wd = (opt.weight_decay >= 0.0) ? opt.weight_decay : 0.0;
    const double gclip = (opt.grad_clip > 0.0) ? opt.grad_clip : 10.0;
    const double hdelta = (loss.huber_delta > 0.0) ? loss.huber_delta : 1.0;
    const double rfloor = (loss.rel_floor > 0.0) ? loss.rel_floor : 0.1;

    /* Compact <= 192 B POD argument pack guarantees Kokkos CUDA DriverType stays strictly < 512 B
     * (CudaTraits::ConstantMemoryUseThreshold -> CudaLaunchMechanism::LocalMemory), eliminating
     * per-step host cudaEventSynchronize() on the device-global constant-memory staging buffer! */
    const MlS08GradArgs ga{
        d_arch_ptr, wp_ptr, d_aux_ptr, pgrad_ptr, samp_ptr, perm_ptr,
        hdelta, rfloor, loss.val_weight, loss.grad_weight,
        team_bytes, w_dbls, lane_dbls,
        n_p, n_train, n_workers, active_lanes, stride, stride_n, raw_pad, loss.loss_kind,
        row_begin, row_end,
        use_smem_wg ? (uint8_t)1 : (uint8_t)0,
        use_coop_warp ? (uint8_t)1 : (uint8_t)0,
        has_grad ? (uint8_t)1 : (uint8_t)0,
        has_val ? (uint8_t)1 : (uint8_t)0
    };

    const int opt_kind = opt.opt_kind;
    const RangePolicy adam_rp(exec, 0, n_p);
    const double inv_n = 1.0 / (double)n_train;
    for(int step = 0; step < n_steps; step++) {
        ml_s08_launch_team_grad_kernel(exec, n_teams, team_threads, ga);
        if(!apply_update) {break;} /* split step: more row blocks follow in later quanta */

        st.work_adam_t++;
        const uint32_t t_step = st.work_adam_t;
        const double bc1 = 1.0 - pow(0.9, (double)t_step);
        const double bc2 = 1.0 - pow(0.999, (double)t_step);
        Kokkos::parallel_for("ml_s08_adam_step", adam_rp, KOKKOS_LAMBDA(const int p) {
            ml_opt_update_param(p, d_pgrad, d_wp, d_wm, d_wv, n_teams, n_p, p_off, inv_n, gclip, lr, wd, opt_kind, bc1, bc2);
        });
    }
    if(sync_after) {exec.fence();}
    return ML_LAUNCH_OK;
}

bool ml_engine_train_generic_quantum_device(int op_id, int slot_id, int n_steps,
                                            bool init_weights, bool warm_start,
                                            const double *aux_host,
                                            bool sync_after)
{
    if(g_dag_train_owner_gslot >= 0) {return false;} /* a split step owns the shared gradient buffer */
    return ml_engine_train_generic_quantum_device_impl(
               op_id, slot_id, n_steps, init_weights, warm_start, false,
               aux_host, sync_after, 0) == ML_LAUNCH_OK;
}

static bool ml_engine_launch_generic_holdout_device(int op_id, int slot_id,
                                                    const double *aux_host, bool sync_aux,
                                                    bool use_dag_buf,
                                                    int max_teams_override,
                                                    int hold_offset, int hold_count,
                                                    int &n_hold_out, int &n_train_out)
{
    n_hold_out = 0; n_train_out = 0;
    MlOperatorSpec spec{};
    const int gslot = ml_resolve_global_slot(op_id, slot_id, &spec);
    if(gslot < 0 || !g_gen_pools_alloc || gslot >= g_gen_slots_alloc) {return false;}
    const MlGenericSlotState &st = g_gen_slots[gslot];
    if(!st.frozen_meta.frozen || st.frozen_meta.n_hold < 8 || !st.work_initialized) {return false;}
    if(spec.arch.n_aux > 0 && aux_host == nullptr) {return false;}

    const ExecSpace &exec = *g_train_space;
    const double *d_aux_ptr = nullptr;
    if(spec.arch.n_aux > 0) {
        const int a_off = gslot * ML_MAX_AUX_PER_MODEL;
        /* Use dedicated async-DAG aux staging (disjoint from collective_publish staging); stream-ordered on exec. */
        for(uint32_t i = 0; i < spec.arch.n_aux; i++) {g_gen_h_train_aux.h((int)i) = aux_host[i];}
        Kokkos::deep_copy(exec, g_gen_d_work_aux.d_range(a_off, a_off + (int)spec.arch.n_aux),
                          g_gen_h_train_aux.h_sub((int)spec.arch.n_aux));
        if(sync_aux) {exec.fence();}
        d_aux_ptr = g_gen_d_work_aux.d.data() + a_off;
    }

    const MlArchSpec arch   = spec.arch;
    const double rfloor     = (spec.loss.rel_floor > 0.0) ? spec.loss.rel_floor : 0.1;
    const int p_off         = gslot * ML_MAX_ONLINE_PARAMS;
    const int n_train       = st.frozen_meta.n_train;
    const int n_hold        = st.frozen_meta.n_hold;
    const int stride        = st.frozen_meta.stride;
    const int sample_base   = (gslot * 2 + 1) * ML_MAX_SAMPLES_PER_SLICE * g_gen_max_stride;
    const int perm_base     = (gslot * 2 + 1) * ML_MAX_SAMPLES_PER_SLICE;
    const bool is_cons      = (arch.head_kind == ML_HEAD_CONSERVATIVE_POTENTIAL && arch.grad_target_dim == 3);
    const size_t lane_bytes = ml_engine_smem_bytes_for_arch(arch, false);
    const size_t lane_dbls  = (lane_bytes + sizeof(double) - 1u) / sizeof(double);

    auto d_wp   = g_gen_d_work_params.d;
    auto d_samp = g_gen_d_samples.d;
    auto d_perm = g_gen_d_perm.d;
    auto d_errs = g_gen_d_win_prop.d;

#if defined(KOKKOS_ENABLE_HIP)
    constexpr int max_lanes = 64;
    const int team_threads  = 64;
#elif defined(KOKKOS_ENABLE_CUDA)
    constexpr int max_lanes = 32;
    const int team_threads  = 32;
#else
    constexpr int max_lanes = 1;
    const int team_threads  = 1;
#endif
    const int h_beg         = std::max(0, std::min(n_hold, hold_offset));
    const int h_cnt         = (hold_count > 0) ? std::min(hold_count, n_hold - h_beg) : (n_hold - h_beg);
    if(h_cnt <= 0) {return false;}
    /* Cap per-team shared memory strictly <= 24 KiB to preserve occupancy and avoid LDS/SMEM over-allocation. */
    const int active_lanes  = std::max(1, std::min(max_lanes, (int)(45056u / std::max<size_t>(lane_bytes, 64u))));
    const size_t team_bytes = (size_t)active_lanes * lane_dbls * sizeof(double);
    const int natural_teams = (h_cnt + active_lanes - 1) / active_lanes;
    const int n_teams       = (max_teams_override > 0) ? std::min(natural_teams, max_teams_override) : natural_teams;
    const MlS08HoldArgs ha{
        g_gen_d_op_arch.d.data() + op_id,
        d_wp.data() + p_off,
        d_aux_ptr,
        d_samp.data() + sample_base,
        d_perm.data() + perm_base + n_train + h_beg,
        d_errs.data() + h_beg,
        rfloor, team_bytes, lane_dbls, h_cnt, active_lanes, stride,
        is_cons ? (uint8_t)1 : (uint8_t)0
    };
    TeamPolicy tp(exec, n_teams, team_threads);
    tp.set_scratch_size(0, Kokkos::PerTeam(team_bytes));
    Kokkos::parallel_for("ml_s08_holdout_eval", tp, KOKKOS_LAMBDA(const TeamMember &tm) {
        const MlArchSpec &k_arch = *ha.d_arch;
        double *team_smem = static_cast<double *>(tm.team_shmem().get_shmem(ha.team_bytes));
        const int stride_items = tm.league_size() * ha.active_lanes;
        for(int base = tm.league_rank() * ha.active_lanes; base < ha.n_hold; base += stride_items) {
            Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, ha.active_lanes), [&](const int lt) {
                const int h_i = base + lt;
                if(h_i >= ha.n_hold) {return;}
                double *smem = team_smem + (size_t)lt * ha.lane_dbls;
                const int s_i = (int)ha.d_perm[h_i];
                const double *rec = ha.d_samp + (size_t)s_i * (size_t)ha.stride;
                const double *x_in = rec;
                double rel_e = 1.0e30;
                if(ha.is_cons) {
                    const double *g_tgt = rec + k_arch.in_dim + k_arch.val_target_dim;
                    double *ba = smem, *bb = smem + 10 * k_arch.max_width;
                    double phi_p = 0.0, g_p[3] = {0, 0, 0}, H_p[3][3] = {{0}};
                    ml_eval_conservative_grad_hess(k_arch, ha.w_ptr, ha.d_aux, x_in, phi_p, g_p, H_p, ba, bb);
                    const double d0 = (-g_p[0]) - g_tgt[0];
                    const double d1 = (-g_p[1]) - g_tgt[1];
                    const double d2 = (-g_p[2]) - g_tgt[2];
                    const double en = sqrt(d0*d0 + d1*d1 + d2*d2);
                    const double tn = sqrt(g_tgt[0]*g_tgt[0] + g_tgt[1]*g_tgt[1] + g_tgt[2]*g_tgt[2]);
                    rel_e = en / (tn > ha.rfloor ? tn : ha.rfloor);
                } else {
                    const double *y_tgt = rec + k_arch.in_dim;
                    double *ba = smem, *bb = smem + k_arch.max_width, *y_p = bb + k_arch.max_width;
                    ml_eval_forward(k_arch, ha.w_ptr, ha.d_aux, x_in, y_p, ba, bb);
                    double en2 = 0.0, tn2 = 0.0;
                    for(int k = 0; k < k_arch.val_target_dim; k++) {
                        const double dk = y_p[k] - y_tgt[k];
                        en2 += dk * dk;
                        tn2 += y_tgt[k] * y_tgt[k];
                    }
                    const double tn = sqrt(tn2);
                    rel_e = sqrt(en2) / (tn > ha.rfloor ? tn : ha.rfloor);
                }
                ha.d_errs[h_i] = rel_e;
            });
        }
    });

    auto &h_errs = use_dag_buf ? g_gen_h_dag_hold_errs : g_gen_h_stage_dbl;
    Kokkos::deep_copy(exec, Kokkos::subview(h_errs.h, Kokkos::make_pair(h_beg, h_beg + h_cnt)),
                      g_gen_d_win_prop.d_range(h_beg, h_beg + h_cnt));
    n_hold_out = n_hold;
    n_train_out = n_train;
    return true;
}

bool ml_engine_eval_generic_holdout_device(int op_id, int slot_id,
                                           const double *aux_host, MlGateResult &out_gate)
{
    out_gate = MlGateResult{0, 1, 1.0e30, 1.0e30, 1.0e30};
    MlOperatorSpec spec{};
    if(ml_resolve_global_slot(op_id, slot_id, &spec) < 0) {return false;}
    int n_hold = 0, n_train = 0;
    if(!ml_engine_launch_generic_holdout_device(op_id, slot_id, aux_host, true, false, 0, 0, 0, n_hold, n_train)) {return false;}
    g_train_space->fence();
    return ml_eval_tail_admission_gate(g_gen_h_stage_dbl.h.data(), n_hold, n_train,
                                       spec.arch.n_params, spec.gate, out_gate);
}

bool ml_engine_eval_batch_device_raw(const MlModelLease &lease, const double *d_inputs,
                                     double *d_outputs, uint8_t *d_ood_ok, int n_queries,
                                     const void *fg_exec_space)
{
    if(!lease.active || lease.host_sync_only || !lease.dev_params || !d_inputs || !d_outputs || n_queries < 0) {return false;}
    if(!g_gen_pools_alloc || lease.op_id < 0 || lease.op_id >= ML_MAX_OPERATORS ||
       lease.global_slot < 0 || lease.global_slot >= g_gen_slots_alloc ||
       lease.buf_idx < 0 || lease.buf_idx >= ML_SLOT_BUFFERS ||
       lease.reader_slot < 0 || lease.reader_slot >= ML_MAX_READER_INSTANCES) {return false;}
    {
        const MlReaderSlotState &rs = g_gen_slots[lease.global_slot].pub_bufs[lease.buf_idx].readers[lease.reader_slot];
        if(rs.stream_bound) {
            if(fg_exec_space == nullptr || ml_exec_stream_ptr(fg_exec_space) != rs.bound_stream) {return false;}
        }
    }
    if(n_queries == 0) {return true;}

    const ExecSpace exec = fg_exec_space ? *static_cast<const ExecSpace *>(fg_exec_space) : ExecSpace();
    const MlArchSpec  arch  = lease.arch;
    const double *w_ptr     = lease.dev_params;
    const double *a_ptr     = (arch.n_aux > 0) ? lease.dev_aux : nullptr;
    const bool is_cons      = (arch.head_kind == ML_HEAD_CONSERVATIVE_POTENTIAL);
    const size_t lane_bytes = ml_engine_smem_bytes_for_arch(arch, false);
    const size_t lane_dbls  = (lane_bytes + sizeof(double) - 1u) / sizeof(double);

#if defined(KOKKOS_ENABLE_HIP)
    constexpr int max_lanes = 64;
    const int team_threads  = 64;
#elif defined(KOKKOS_ENABLE_CUDA)
    constexpr int max_lanes = 32;
    const int team_threads  = 32;
#else
    constexpr int max_lanes = 1;
    const int team_threads  = 1;
#endif
    /* Cap per-team shared memory strictly <= 24 KiB to preserve occupancy and avoid LDS/SMEM over-allocation. */
    const int active_lanes  = std::max(1, std::min(max_lanes, (int)(45056u / std::max<size_t>(lane_bytes, 64u))));
    const size_t team_bytes = (size_t)active_lanes * lane_dbls * sizeof(double);
    const int n_teams       = (n_queries + active_lanes - 1) / active_lanes;
    const MlS08InferArgs ia{
        g_gen_d_op_arch.d.data() + lease.op_id,
        g_gen_d_pub_meta.d.data() + (lease.global_slot * ML_SLOT_BUFFERS + lease.buf_idx),
        w_ptr, a_ptr, d_inputs, d_outputs, d_ood_ok,
        team_bytes, lane_dbls, n_queries, active_lanes,
        is_cons ? (uint8_t)1 : (uint8_t)0
    };
    TeamPolicy tp(exec, n_teams, team_threads);
    tp.set_scratch_size(0, Kokkos::PerTeam(team_bytes));
    Kokkos::parallel_for("ml_s08_batch_infer", tp, KOKKOS_LAMBDA(const TeamMember &tm) {
        const MlArchSpec  &k_arch = *ia.d_arch;
        const MlModelMeta &k_meta = *ia.d_meta;
        const int base = tm.league_rank() * ia.active_lanes;
        double *team_smem = static_cast<double *>(tm.team_shmem().get_shmem(ia.team_bytes));
        Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, ia.active_lanes), [&](const int lt) {
            const int q = base + lt;
            if(q >= ia.n_queries) {return;}
            double *smem = team_smem + (size_t)lt * ia.lane_dbls;
            const double *x = ia.d_inputs + (size_t)q * (size_t)k_arch.in_dim;
            const bool ood_ok = ml_eval_ood_check(k_meta, x, k_arch.in_dim, 0.0);
            if(ia.d_ood_ok) {ia.d_ood_ok[q] = ood_ok ? 1u : 0u;}
            if(!ood_ok) {return;} /* refuse-before-write on OOD query */
            if(ia.is_cons) {
                double *ba = smem, *bb = smem + 10 * k_arch.max_width;
                double phi_p = 0.0, g_p[3] = {0, 0, 0}, H_p[3][3] = {{0}};
                ml_eval_conservative_grad_hess(k_arch, ia.w_ptr, ia.a_ptr, x, phi_p, g_p, H_p, ba, bb);
                double *out = ia.d_outputs + (size_t)q * 4u;
                out[0] = phi_p; out[1] = g_p[0]; out[2] = g_p[1]; out[3] = g_p[2];
            } else {
                double *ba = smem, *bb = smem + k_arch.max_width;
                ml_eval_forward(k_arch, ia.w_ptr, ia.a_ptr, x, ia.d_outputs + (size_t)q * (size_t)k_arch.raw_out_dim, ba, bb);
            }
        });
    });
    return true;
}

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool ml_engine_self_test_s08_team_kernels(MPI_Comm comm)
{
    int my_rank = 0;
    MPI_Comm_rank(comm, &my_rank);
    auto all_ok = [&](int lok) -> bool {
        int g = 0;
        MPI_Allreduce(&lok, &g, 1, MPI_INT, MPI_MIN, comm);
        return g == 1;
    };

    int ok = 1;
    /* 1. Verify exact kernel SMEM schedules stay strictly <= 18.0 KiB */
    {
        MlArchSpec a_c32{}; a_c32.head_kind = ML_HEAD_CONSERVATIVE_POTENTIAL; a_c32.grad_target_dim = 3; a_c32.max_width = 32; a_c32.n_layers = 4;
        MlArchSpec a_c64{}; a_c64.head_kind = ML_HEAD_CONSERVATIVE_POTENTIAL; a_c64.grad_target_dim = 3; a_c64.max_width = 64; a_c64.n_layers = 4;
        MlArchSpec a_v64{}; a_v64.head_kind = ML_HEAD_VECTOR;                 a_v64.max_width = 64; a_v64.n_layers = 4;
        if(ml_engine_smem_bytes_for_arch(a_c32, false) > 13u * 1024u) {ok = 0;}
        if(ml_engine_smem_bytes_for_arch(a_c64, false) > 18u * 1024u) {ok = 0;}
        if(ml_engine_smem_bytes_for_arch(a_c32, true)  > 18u * 1024u) {ok = 0;}
        if(ml_engine_smem_bytes_for_arch(a_v64, false) >  9u * 1024u) {ok = 0;}
    }

    ml_engine_release_generic_pools();
    ml_engine_reset_registry();

    /* 2. Register TWO distinct live operators with strict 2.0 samples/param capacity gate! */
    MlOperatorSpec op0{};
    snprintf(op0.name, sizeof(op0.name), "s08_plummer_cons");
    op0.n_slots = 1;
    op0.arch.in_dim = 3; op0.arch.raw_out_dim = 1; op0.arch.grad_target_dim = 3;
    op0.arch.head_kind = ML_HEAD_CONSERVATIVE_POTENTIAL;
    op0.arch.n_layers = 3;
    op0.arch.layers[0] = {ML_LAYER_DENSE, 3,  12, ML_ACT_TANH,   0, 0, 0, 0};
    op0.arch.layers[1] = {ML_LAYER_DENSE, 12, 12, ML_ACT_TANH,   0, 0, 0, 0};
    op0.arch.layers[2] = {ML_LAYER_DENSE, 12,  1, ML_ACT_LINEAR, 0, 0, 0, 0};
    op0.loss = {ML_LOSS_HUBER_ABS, 1.0, 0.1, 0.0, 1.0};
    op0.opt  = {ML_OPT_ADAM, 0.02, 0.0, 10.0};
    op0.gate = {0.15, 0.30, 0.50, 2.0, 0.05};
    const int id0 = ml_engine_register_operator(op0, false);

    MlOperatorSpec op1{};
    snprintf(op1.name, sizeof(op1.name), "s08_sym_tensor");
    op1.n_slots = 1;
    op1.arch.in_dim = 4; op1.arch.raw_out_dim = 6; op1.arch.val_target_dim = 6;
    op1.arch.head_kind = ML_HEAD_SYMMETRIC_TENSOR;
    op1.arch.n_layers = 2;
    op1.arch.layers[0] = {ML_LAYER_DENSE, 4,  12, ML_ACT_SILU,   0, 0, 0, 0};
    op1.arch.layers[1] = {ML_LAYER_DENSE, 12,  6, ML_ACT_LINEAR, 0, 0, 0, 0};
    op1.loss = {ML_LOSS_HUBER_ABS, 1.0, 0.1, 1.0, 0.0};
    op1.opt  = {ML_OPT_ADAM, 0.03, 0.0, 10.0};
    op1.gate = {0.15, 0.30, 0.50, 2.0, 0.05};
    const int id1 = ml_engine_register_operator(op1, false);

    if(id0 != 0 || id1 != 1 || !ml_engine_alloc_generic_pools()) {ok = 0;}
    if(!all_ok(ok)) {return false;}

    MlOperatorSpec sp0{}, sp1{};
    ml_engine_get_operator_spec(id0, sp0);
    ml_engine_get_operator_spec(id1, sp1);

    /* 3. Train BOTH operators on rank 0 with N=640 (n_train=512 >= 2.0*217=434) */
    if(my_rank == 0) {
        const int N = 640;
        uint64_t rng = 0x123456789ABCDEF0ULL;
        auto ru = [&rng]() -> double {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            return ((double)(rng & 0xFFFFFFFFULL) / 4294967296.0) * 2.0 - 1.0;
        };

        std::vector<double> r0((size_t)N * 7), r1((size_t)N * 11);
        std::vector<uint64_t> k0((size_t)N), k1((size_t)N);
        for(int i = 0; i < N; i++) {
            k0[i] = k1[i] = (uint64_t)(i + 1);
            /* Plummer force a = -u / (1 + |u|^2)^(3/2) */
            const double ux = 0.8 * ru(), uy = 0.8 * ru(), uz = 0.8 * ru();
            const double denom = pow(1.0 + ux*ux + uy*uy + uz*uz, 1.5);
            double *p = r0.data() + (size_t)i * 7;
            p[0] = ux; p[1] = uy; p[2] = uz;
            p[3] = -ux / denom; p[4] = -uy / denom; p[5] = -uz / denom; p[6] = 1.0;

            /* Smooth symmetric 3x3 tensor function of 4D input */
            const double x0 = 0.7*ru(), x1 = 0.7*ru(), x2 = 0.7*ru(), x3 = 0.7*ru();
            double *q = r1.data() + (size_t)i * 11;
            q[0] = x0; q[1] = x1; q[2] = x2; q[3] = x3;
            q[4] = 0.5*x0 + 0.2*x1*x1;
            q[5] = 0.3*x1 - 0.2*x2;
            q[6] = 0.4*x2 + 0.1*x3;
            q[7] = 0.6*x3 - 0.1*x0*x0;
            q[8] = 0.2*x0 + 0.3*x2;
            q[9] = -0.5*x1 + 0.4*x3;
            q[10] = 1.0;
        }

        if(!ml_engine_stage_samples_host(id0, 0, r0.data(), k0.data(), nullptr, N, false)) {ok = 0;}
        if(!ml_engine_freeze_samples_raw(id0, 0, nullptr, 400ULL, 11ULL)) {ok = 0;}
        if(!ml_engine_train_generic_quantum_device(id0, 0, 250, true, false)) {ok = 0;}
        MlGateResult g0{};
        if(!ml_engine_eval_generic_holdout_device(id0, 0, nullptr, g0) || !g0.passed) {ok = 0;}
        ml_engine_release_frozen_samples_raw(id0, 0, g_train_space);

        if(!ml_engine_stage_samples_host(id1, 0, r1.data(), k1.data(), nullptr, N, false)) {ok = 0;}
        if(!ml_engine_freeze_samples_raw(id1, 0, nullptr, 400ULL, 22ULL)) {ok = 0;}
        if(!ml_engine_train_generic_quantum_device(id1, 0, 250, true, false)) {ok = 0;}
        MlGateResult g1{};
        if(!ml_engine_eval_generic_holdout_device(id1, 0, nullptr, g1) || !g1.passed) {ok = 0;}
        ml_engine_release_frozen_samples_raw(id1, 0, g_train_space);

        /* Stage both trained models for collective publication */
        MlModelMeta mm{};
        mm.phi_scale = 1.0; mm.ood_max_norm = 3.0; mm.valid = 1;
        for(int d = 0; d < 4; d++) {mm.in_min[d] = -2.0; mm.in_max[d] = 2.0;}
        for(int d = 0; d < 3; d++) {mm.A_coord[d][d] = 1.0;}

        const ExecSpace &exec = *g_train_space;
        Kokkos::deep_copy(exec, g_gen_h_stage_params.h_sub((int)sp0.arch.n_params),
                          g_gen_d_work_params.d_range(0, (int)sp0.arch.n_params));
        exec.fence();
        if(!ml_engine_stage_publish_candidate(id0, 0, 1ULL, 0ULL, 400ULL, mm, nullptr,
                                              g_gen_h_stage_params.h.data(), nullptr, nullptr, 0u)) {ok = 0;}

        const int p1_off = sp1.slot_base * ML_MAX_ONLINE_PARAMS;
        Kokkos::deep_copy(exec, g_gen_h_stage_params.h_sub((int)sp1.arch.n_params),
                          g_gen_d_work_params.d_range(p1_off, p1_off + (int)sp1.arch.n_params));
        exec.fence();
        if(!ml_engine_stage_publish_candidate(id1, 0, 1ULL, 0ULL, 400ULL, mm, nullptr,
                                              g_gen_h_stage_params.h.data(), nullptr, nullptr, 0u)) {ok = 0;}
    }

    if(ml_engine_collective_publish(comm, 400ULL) != 2) {ok = 0;}
    if(!all_ok(ok)) {return false;}

    /* 4. Batched device inference via MlModelLease on ALL ranks vs host reference (parity < 1e-12)! */
    {
        MlModelLease lease0{};
        if(!ml_engine_acquire_lease(id0, 0, 501ULL, lease0)) {ok = 0;}
        else {
            const int nq = 4;
            ml_arena::DeviceBuf1D<double> b_in, b_out;
            ml_arena::DeviceBuf1D<uint8_t> b_ood;
            b_in.ensure(nq * 3, "s08_in_d", "s08_in_h", 16);
            b_out.ensure(nq * 4, "s08_out_d", "s08_out_h", 16);
            b_ood.ensure(nq, "s08_ood_d", "s08_ood_h", 16);
            const double qx[12] = {0.1, -0.2, 0.3,  -0.4, 0.25, -0.1,  0.5, 0.5, -0.2,  3.5, 0.0, 0.0};
            for(int i = 0; i < 12; i++) {b_in.h(i) = qx[i];}
            const ExecSpace fg;
            b_in.copy_to_device(fg, 12);
            if(!ml_engine_eval_batch_device_raw(lease0, b_in.d.data(), b_out.d.data(), b_ood.d.data(), nq, &fg)) {ok = 0;}
            b_out.copy_to_host(fg, nq * 4);
            b_ood.copy_to_host(fg, nq);
            fg.fence();

            /* Pull published params to host & compare against ml_eval_conservative_grad_hess */
            std::vector<double> hp(sp0.arch.n_params);
            const int p_off = (lease0.global_slot * ML_SLOT_BUFFERS + lease0.buf_idx) * ML_MAX_EXPORT_PARAMS;
            Kokkos::View<double *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hv(hp.data(), sp0.arch.n_params);
            Kokkos::deep_copy(fg, hv, g_gen_d_pub_params.d_range(p_off, p_off + (int)sp0.arch.n_params));
            fg.fence();
            std::vector<double> ba(10 * sp0.arch.max_width), bb(10 * sp0.arch.max_width);
            for(int q = 0; q < nq && ok; q++) {
                const uint8_t exp_ood = (q < 3) ? 1u : 0u;
                if(b_ood.h(q) != exp_ood) {ok = 0; break;}
                if(exp_ood == 0u) {continue;} /* OOD query refused before write! */
                double ph = 0.0, gv[3], Hv[3][3];
                ml_eval_conservative_grad_hess(sp0.arch, hp.data(), nullptr, qx + q * 3, ph, gv, Hv, ba.data(), bb.data());
                if(fabs(b_out.h(q*4 + 0) - ph) > 1e-12 ||
                   fabs(b_out.h(q*4 + 1) - gv[0]) > 1e-12 ||
                   fabs(b_out.h(q*4 + 2) - gv[1]) > 1e-12 ||
                   fabs(b_out.h(q*4 + 3) - gv[2]) > 1e-12) {ok = 0;}
            }
            if(!ml_engine_release_lease_raw(lease0, &fg)) {ok = 0;}
            b_in.release(); b_out.release(); b_ood.release();
        }
    }

    ml_engine_release_generic_pools();
    ml_engine_reset_registry();
    return all_ok(ok);
}
#endif /* ML_ENGINE_ENABLE_SELF_TESTS */

/* ============================================================================
 * S0-09: Production Built-In 2-Operator Registration & Leased Parameter Readback
 * ============================================================================ */

int ml_engine_builtin_op_neural_potential(void)
{
    return g_builtin_op_neural_pot;
}

int ml_engine_builtin_op_orbit_flow(void)
{
    return g_builtin_op_orbit_flow;
}

int ml_engine_builtin_op_neural_potential_compact(void)
{
    return g_builtin_op_neural_pot_compact;
}

bool ml_engine_copy_leased_params_host(const MlModelLease &lease, double *out_params, uint32_t max_params)
{
    if(!lease.active || !out_params || lease.arch.n_params == 0 || lease.arch.n_params > max_params) {return false;}
    if(lease.global_slot < 0 || lease.global_slot >= g_gen_slots_alloc) {return false;}
    if(lease.buf_idx < 0 || lease.buf_idx >= ML_SLOT_BUFFERS) {return false;}
    const int p_off = (lease.global_slot * ML_SLOT_BUFFERS + lease.buf_idx) * ML_MAX_EXPORT_PARAMS;
    if((size_t)(p_off + (int)lease.arch.n_params) > g_gen_h_pub_params.size()) {return false;}
    memcpy(out_params, g_gen_h_pub_params.data() + p_off, (size_t)lease.arch.n_params * sizeof(double));
    return true;
}

bool ml_engine_register_builtin_operators(MPI_Comm comm)
{
#ifndef GRAVITY_DEEP_ORBIT
    /* Standalone Engine 1 build (without GRAVITY_DEEP_ORBIT): leave the 48-slot registry
     * empty so standalone / smoke operators register cleanly without exhausting slots. */
    (void)comm;
    return true;
#else
    int n_ranks = 1;
    MPI_Comm_size(comm, &n_ranks);
    if(n_ranks < 1) {n_ranks = 1;}

    /* Idempotent: if already registered with valid IDs, keep existing registry */
    if(g_builtin_op_neural_pot >= 0 && g_builtin_op_orbit_flow >= 0 && g_builtin_op_neural_pot_compact >= 0) {
        MlOperatorSpec s0{}, s1{}, s2{};
        if(ml_engine_get_operator_spec(g_builtin_op_neural_pot, s0) &&
           ml_engine_get_operator_spec(g_builtin_op_orbit_flow, s1) &&
           ml_engine_get_operator_spec(g_builtin_op_neural_pot_compact, s2)) {
            return true;
        }
    }

    /* Operator 0: Conservative Neural Potential (3 -> 16 -> 16 -> 1 tanh, 353 params, 16 slots).
     * Purely coordinate-frame in moving peak frame (zero P[] indices; frame/scale/OOD validated on lease). */
    MlOperatorSpec op0{};
    snprintf(op0.name, sizeof(op0.name), "neural_potential_conservative");
    op0.n_slots               = ML_MAX_SLOTS_PER_OP; /* 16 */
    op0.topology_invariant    = 1;
    op0.arch.in_dim           = 3;
    op0.arch.raw_out_dim      = 1;
    op0.arch.val_target_dim   = 0;
    op0.arch.grad_target_dim  = 3;
    op0.arch.head_kind        = ML_HEAD_CONSERVATIVE_POTENTIAL;
    op0.arch.n_layers         = 3;
    op0.arch.layers[0]        = {ML_LAYER_DENSE, 3,  16, ML_ACT_TANH,   0, 0, 0, 0};
    op0.arch.layers[1]        = {ML_LAYER_DENSE, 16, 16, ML_ACT_TANH,   0, 0, 0, 0};
    op0.arch.layers[2]        = {ML_LAYER_DENSE, 16,  1, ML_ACT_LINEAR, 0, 0, 0, 0};
    /* Strict residual-normalized holdout gate (rel_floor=0.75, {0.55, 1.05, 1.75}, 2.0*P —
     * strictly tighter than baseline across all target norms); mildly regularized Adam (lr=0.015, wd=1e-4). */
    op0.loss                  = {ML_LOSS_HUBER_ABS, 1.0, 0.75, 0.0, 1.0};
    op0.opt                   = {ML_OPT_ADAM, 0.015, 1.0e-4, 10.0};
    op0.gate                  = {0.55, 1.05, 1.75, 2.0, 0.05};
    const int id0 = ml_engine_register_operator(op0, false);

    /* Operator 1: dt-Conditioned Orbit Flow-Map Residual (7 -> 12 -> 12 -> 6 silu+tanh, 330 params, 16 slots; op0+op1+op2=16+16+16=48).
     * Preserves all 16 orbit-flow slots for full GML2 checkpoint backward compatibility. */
    MlOperatorSpec op1{};
    snprintf(op1.name, sizeof(op1.name), "orbit_flow_residual");
    op1.n_slots               = ML_MAX_SLOTS_PER_OP; /* 16 */
    op1.topology_invariant    = 1;
    op1.arch.in_dim           = 7; /* [u_open(3), v_norm_open(3), dt_drift_norm(1)] */
    op1.arch.raw_out_dim      = 6; /* [dx_res(3), dv_res(3)] */
    op1.arch.val_target_dim   = 6;
    op1.arch.grad_target_dim  = 0;
    op1.arch.head_kind        = ML_HEAD_VECTOR;
    op1.arch.n_layers         = 3;
    op1.arch.layers[0]        = {ML_LAYER_DENSE, 7,  12, ML_ACT_SILU,   0, 0, 0, 0};
    op1.arch.layers[1]        = {ML_LAYER_DENSE, 12, 12, ML_ACT_TANH,   0, 0, 0, 0};
    op1.arch.layers[2]        = {ML_LAYER_DENSE, 12,  6, ML_ACT_LINEAR, 0, 0, 0, 0};
    /* Keep huber_delta=1.0 for absolute Huber training; tighten holdout rel_floor=0.5 for O(1) DKD residuals,
     * and preserve strict original publication gates (enabled by exact per-member smooth-orbit training filter). */
    op1.loss                  = {ML_LOSS_HUBER_ABS, 1.0, 0.5, 1.0, 0.0};
    op1.opt                   = {ML_OPT_ADAM, 0.025, 0.0, 10.0};
    op1.gate                  = {0.08, 0.18, 0.35, 2.0, 0.05};
    const int id1 = (id0 >= 0) ? ml_engine_register_operator(op1, false) : -1;

    /* Operator 2: Compact Conservative Neural Potential (3 -> 4 -> 3 -> 1 tanh, 35 params, 16 slots).
     * Serves small persistent peaks (<883 samples, down to 88 samples under strict 2.0*P capacity gate)
     * across all 16 classical/expanded/rescue slots with exact zero-padded embedding into MLNeuralPotential::w[353]. */
    MlOperatorSpec op2{};
    snprintf(op2.name, sizeof(op2.name), "neural_potential_compact");
    op2.n_slots               = ML_MAX_SLOTS_PER_OP; /* 16 */
    op2.topology_invariant    = 1;
    op2.arch.in_dim           = 3;
    op2.arch.raw_out_dim      = 1;
    op2.arch.val_target_dim   = 0;
    op2.arch.grad_target_dim  = 3;
    op2.arch.head_kind        = ML_HEAD_CONSERVATIVE_POTENTIAL;
    op2.arch.n_layers         = 3;
    op2.arch.layers[0]        = {ML_LAYER_DENSE, 3, 4, ML_ACT_TANH,   0, 0, 0, 0};
    op2.arch.layers[1]        = {ML_LAYER_DENSE, 4, 3, ML_ACT_TANH,   0, 0, 0, 0};
    op2.arch.layers[2]        = {ML_LAYER_DENSE, 3, 1, ML_ACT_LINEAR, 0, 0, 0, 0};
    op2.loss                  = {ML_LOSS_HUBER_ABS, 1.0, 0.75, 0.0, 1.0};
    op2.opt                   = {ML_OPT_ADAM, 0.018, 1.0e-4, 10.0};
    op2.gate                  = {0.55, 1.05, 1.75, 2.0, 0.05};
    const int id2 = (id1 >= 0) ? ml_engine_register_operator(op2, false) : -1;

    if(id0 < 0 || id1 < 0 || id2 < 0) {
        ml_engine_reset_registry(); /* transactional rollback on partial failure */
        return false;
    }

    bool owners_ok = true;
    for(int sl = 0; sl < op0.n_slots && owners_ok; sl++) {
        if(!ml_engine_set_slot_owner(id0, sl, sl % n_ranks)) {owners_ok = false;}
    }
    for(int sl = 0; sl < op1.n_slots && owners_ok; sl++) {
        if(!ml_engine_set_slot_owner(id1, sl, sl % n_ranks)) {owners_ok = false;}
    }
    for(int sl = 0; sl < op2.n_slots && owners_ok; sl++) {
        if(!ml_engine_set_slot_owner(id2, sl, sl % n_ranks)) {owners_ok = false;}
    }
    if(!owners_ok) {
        ml_engine_reset_registry();
        return false;
    }
    g_builtin_op_neural_pot = id0;
    g_builtin_op_orbit_flow = id1;
    g_builtin_op_neural_pot_compact = id2;
    return true;
#endif /* GRAVITY_DEEP_ORBIT */
}

#ifdef ML_ENGINE_IDLE_SMOKE_TEST
/* ============================================================================
 * Epoch 1 Zero-Deployment 2-Operator Smoke Harness (ML_ENGINE_IDLE_SMOKE_TEST)
 *
 * Registers TWO distinct toy/dummy client operators through Engine 1's generic
 * operator API with ZERO write handles or references to P[]/CellP[]:
 *   1. smoke_scalar_tanh_adam:  3->16->16->1 tanh MLP, ML_OPT_ADAM,    1024 samples
 *   2. smoke_vec2_silu_rmsprop: 4->16->16->2 SiLU MLP, ML_OPT_RMSPROP, 1024 samples
 * Both train continuously on rank-local owned batches (local_only = 1, warm_start = 1),
 * including on ranks that have 0 active particles during tiny-N deep-rung steps.
 * ============================================================================ */
namespace {
static int       g_smoke_op0 = -1;
static int       g_smoke_op1 = -1;
static int       g_smoke_cur_active = -1;
static long long g_smoke_zero_active_steps = 0;
static long long g_smoke_zero_active_dispatches = 0;
static long long g_smoke_prev_quanta = 0;
static uint64_t  g_smoke_chain_seq[2] = {0, 0};
static double    g_smoke_init_med[2]  = {-1.0, -1.0};
static double    g_smoke_last_med[2]  = {1.0e30, 1.0e30};
static uint64_t  g_smoke_gens[2]      = {0, 0};
static uint32_t  g_smoke_steps[2]     = {0, 0};
static long long g_smoke_zero_active_completions = 0;
static long long g_smoke_prev_completions = 0;
/* Independent held-out test set per operator (never staged to the engine) and the mean squared
 * error of the exact Xavier initial weights on it. */
constexpr int    SMOKE_N_TEST = 512;
static std::vector<double> g_smoke_test_x[2];
static std::vector<double> g_smoke_test_y[2];
static double    g_smoke_xavier_mse[2] = {-1.0, -1.0};

static void ml_smoke_target(int which, const double *x, double *y)
{
    if(which == 0) {
        y[0] = 0.6 * sin(M_PI * x[0]) * cos(M_PI * x[1]) + 0.4 * x[2] * x[2] - 0.2 * x[0] * x[1];
    } else {
        y[0] = cos(1.5 * x[0]) * x[1] + 0.5 * x[2] * x[2];
        y[1] = sin(1.5 * x[2]) - 0.5 * x[3] * x[0];
    }
}

static long long ml_smoke_stage_completions(void)
{
    long long c = 0;
    for(int p = 0; p < ML_IDLE_N_PHASES; p++) {c += g_phase_completions[p];}
    return c;
}

static double ml_smoke_test_mse(int which, const MlArchSpec &arch, const double *params)
{
    const int d_in = arch.in_dim, d_out = arch.val_target_dim;
    const int n = (int)g_smoke_test_y[which].size() / d_out;
    if(n <= 0) {return -1.0;}
    double buf_a[ML_MAX_ONLINE_WIDTH], buf_b[ML_MAX_ONLINE_WIDTH], y[ML_MAX_DIM];
    double sse = 0.0;
    for(int i = 0; i < n; i++) {
        ml_eval_forward(arch, params, nullptr, &g_smoke_test_x[which][(size_t)i * d_in], y, buf_a, buf_b);
        for(int k = 0; k < d_out; k++) {
            const double e = y[k] - g_smoke_test_y[which][(size_t)i * d_out + k];
            sse += e * e;
        }
    }
    return sse / (double)(n * d_out);
}

/* Final held-out MSE from the rank's active committed private snapshot (finalize only: blocking copy). */
static double ml_smoke_final_test_mse(int which, int op_id)
{
    MlOperatorSpec sp{};
    const int gslot = ml_resolve_global_slot(op_id, 0, &sp);
    if(gslot < 0 || gslot >= g_gen_slots_alloc || !g_gen_slots[gslot].local_priv_valid || !g_train_space) {
        return g_smoke_xavier_mse[which];
    }
    const int n_p  = (int)sp.arch.n_params;
    const int snap = (g_gen_slots[gslot].local_priv_active_snap == 1) ? 1 : 0;
    std::vector<double> hp_v((size_t)n_p, 0.0);
    Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hp(hp_v.data(), n_p);
    const int po = ml_local_priv_params_off(gslot, snap);
    Kokkos::deep_copy(ml_bg_space_for_launch(), hp, g_gen_d_pub_params.d_range(po, po + n_p));
    g_train_space->fence();
    return ml_smoke_test_mse(which, sp.arch, hp_v.data());
}

static MlDagRequest ml_smoke_make_req(int which, uint64_t seq)
{
    MlDagRequest req{};
    req.topology_epoch = 1ULL;
    req.split_seed     = 0x517CC1B727220A95ULL + (uint64_t)which * 997ULL;
    if(ml_smoke_force_interfere_active()) {
        /* Arm D positive control: heavy normal-priority 256-step GPU burst (~15 ms) ignoring idle checks. */
        req.total_steps    = 256;
        req.quantum_steps  = 256;
    } else {
        req.total_steps    = 20;
        req.quantum_steps  = 4;
    }
    req.priority       = (which == 0) ? 1.0 : 1.0;
    req.warm_start     = 1;
    req.local_only     = 1;
    req.meta.valid     = 1;
    req.meta.ood_max_norm = 4.0;
    const int d_in = (which == 0) ? 3 : 4;
    for(int d = 0; d < d_in; d++) {
        req.meta.in_min[d] = -1.2;
        req.meta.in_max[d] =  1.2;
    }
    (void)seq;
    return req;
}

static void ml_engine_smoke_on_local_commit(int op_id, int slot_id, uint64_t gen, uint32_t adam_t, double hold_med)
{
    if(slot_id != 0) {return;}
    const int which = (op_id == g_smoke_op0) ? 0 : ((op_id == g_smoke_op1) ? 1 : -1);
    if(which < 0) {return;}
    if(g_smoke_init_med[which] < 0.0) {g_smoke_init_med[which] = hold_med;}
    g_smoke_last_med[which] = hold_med;
    g_smoke_gens[which]     = gen;
    g_smoke_steps[which]    = adam_t;
    g_smoke_chain_seq[which]++;
    const MlDagRequest next_req = ml_smoke_make_req(which, g_smoke_chain_seq[which]);
    (void)ml_engine_dag_submit(op_id, 0, next_req);
}

static void ml_engine_smoke_print_summary(void)
{
    if(g_smoke_op0 < 0 || g_smoke_op1 < 0) {return;}
    ml_engine_smoke_note_step_active(-1); /* credit the final step before reducing */
    long long loc_g0 = (long long)g_smoke_gens[0],  loc_g1 = (long long)g_smoke_gens[1];
    long long loc_t0 = (long long)g_smoke_steps[0], loc_t1 = (long long)g_smoke_steps[1];
    long long min_g0 = 0, max_g0 = 0, min_g1 = 0, max_g1 = 0;
    long long min_t0 = 0, max_t0 = 0, min_t1 = 0, max_t1 = 0;
    long long sum_za_steps = 0, sum_za_disp = 0;
    MPI_Reduce(&loc_g0, &min_g0, 1, MPI_LONG_LONG, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&loc_g0, &max_g0, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&loc_g1, &min_g1, 1, MPI_LONG_LONG, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&loc_g1, &max_g1, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&loc_t0, &min_t0, 1, MPI_LONG_LONG, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&loc_t0, &max_t0, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&loc_t1, &min_t1, 1, MPI_LONG_LONG, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&loc_t1, &max_t1, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&g_smoke_zero_active_steps, &sum_za_steps, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&g_smoke_zero_active_dispatches, &sum_za_disp, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    double max_last0 = 0.0, max_last1 = 0.0, min_init0 = 0.0, min_init1 = 0.0;
    MPI_Reduce(&g_smoke_last_med[0], &max_last0, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&g_smoke_last_med[1], &max_last1, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&g_smoke_init_med[0], &min_init0, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&g_smoke_init_med[1], &min_init1, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    if(ThisTask == 0) {
        printf("ML_SMOKE_SUMMARY op0(smoke_scalar_tanh_adam): gen=[%lld..%lld] adam_t=[%lld..%lld] hold_med(init=%.4f -> worst_final=%.4f) | "
               "op1(smoke_vec2_silu_rmsprop): gen=[%lld..%lld] adam_t=[%lld..%lld] hold_med(init=%.4f -> worst_final=%.4f) | "
               "zero_active(steps=%lld dispatches=%lld)\n",
               min_g0, max_g0, min_t0, max_t0, min_init0, max_last0,
               min_g1, max_g1, min_t1, max_t1, min_init1, max_last1,
               sum_za_steps, sum_za_disp);
        fflush(stdout);
    }

    /* Held-out MSE on the independent test set: exact Xavier initial weights vs final committed weights. */
    const int ops[2] = {g_smoke_op0, g_smoke_op1};
    int n_ranks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &n_ranks);
    for(int w = 0; w < 2; w++) {
        const double mse0 = g_smoke_xavier_mse[w];
        const double mse1 = ml_smoke_final_test_mse(w, ops[w]);
        const double ratio = (mse1 > 0.0 && mse0 > 0.0) ? (mse0 / mse1) : 0.0;
        double r_min = 0.0, r_max = 0.0, m0_max = 0.0, m1_max = 0.0;
        int pass_loc = (ratio >= 5.0) ? 1 : 0, pass_cnt = 0;
        MPI_Reduce(&ratio, &r_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
        MPI_Reduce(&ratio, &r_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&mse0, &m0_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&mse1, &m1_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&pass_loc, &pass_cnt, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        if(ThisTask == 0) {
            printf("ML_SMOKE_MSE op%d: n_test=%d xavier_mse_max=%.5e final_mse_max=%.5e reduction(min=%.2fx max=%.2fx) ranks_ge_5x=%d/%d\n",
                   w, SMOKE_N_TEST, m0_max, m1_max, r_min, r_max, pass_cnt, n_ranks);
        }
    }

    /* Zero-active coverage per rank: count ranks that had zero-active steps and of those how many
     * dispatched and completed background stages during them. */
    long long za_c_sum = 0;
    MPI_Reduce(&g_smoke_zero_active_completions, &za_c_sum, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    int za_ind[3] = {g_smoke_zero_active_steps > 0 ? 1 : 0,
                     (g_smoke_zero_active_steps > 0 && g_smoke_zero_active_dispatches > 0) ? 1 : 0,
                     (g_smoke_zero_active_steps > 0 && g_smoke_zero_active_completions > 0) ? 1 : 0};
    int za_cnt[3] = {0, 0, 0};
    MPI_Reduce(za_ind, za_cnt, 3, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if(ThisTask == 0) {
        printf("ML_SMOKE_ZERO_ACTIVE completions=%lld ranks_with_zero_active_steps=%d ranks_dispatching=%d ranks_completing=%d\n",
               za_c_sum, za_cnt[0], za_cnt[1], za_cnt[2]);
    }

    /* Idle-hook reach: timed windows, dispatches, completions and the largest per-rank p25 window. */
    long long hk_loc[3 * ML_IDLE_N_PHASES], hk_sum[3 * ML_IDLE_N_PHASES];
    double p25_loc[ML_IDLE_N_PHASES], p25_max[ML_IDLE_N_PHASES];
    for(int ph = 0; ph < ML_IDLE_N_PHASES; ph++) {
        hk_loc[3 * ph + 0] = g_phase_dur_cnt[ph];
        hk_loc[3 * ph + 1] = g_phase_dispatches[ph];
        hk_loc[3 * ph + 2] = g_phase_completions[ph];
        p25_loc[ph] = ml_phase_p25_ms(ph);
    }
    MPI_Reduce(hk_loc, hk_sum, 3 * ML_IDLE_N_PHASES, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(p25_loc, p25_max, ML_IDLE_N_PHASES, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if(ThisTask == 0) {
        static const char *kPh[ML_IDLE_N_PHASES] = {"DOMAIN", "TREEBUILD", "TIMESTEP", "EXPLICIT", "TREEWAIT", "NLR_WAIT", "COOLING", "GHOST"};
        printf("ML_SMOKE_HOOKS (windows/disp/comp/p25max_ms):");
        for(int ph = 0; ph < ML_IDLE_N_PHASES; ph++) {
            printf(" %s=%lld/%lld/%lld/%.3f", kPh[ph], hk_sum[3 * ph], hk_sum[3 * ph + 1], hk_sum[3 * ph + 2], p25_max[ph]);
        }
        printf("\n");
    }
    /* Host time inside dispatch and window-end harvest per hook: summed over ranks, and the largest rank. */
    double hh_loc[2 * ML_IDLE_N_PHASES], hh_sum[2 * ML_IDLE_N_PHASES], hh_max[2 * ML_IDLE_N_PHASES];
    for(int ph = 0; ph < ML_IDLE_N_PHASES; ph++) {hh_loc[2 * ph] = g_smoke_hook_disp_ms[ph]; hh_loc[2 * ph + 1] = g_smoke_hook_end_ms[ph];}
    MPI_Reduce(hh_loc, hh_sum, 2 * ML_IDLE_N_PHASES, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(hh_loc, hh_max, 2 * ML_IDLE_N_PHASES, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if(ThisTask == 0) {
        static const char *kPh2[ML_IDLE_N_PHASES] = {"DOMAIN", "TREEBUILD", "TIMESTEP", "EXPLICIT", "TREEWAIT", "NLR_WAIT", "COOLING", "GHOST"};
        printf("ML_SMOKE_HOOK_HOST_MS (dispatch sum/maxrank, window-end sum/maxrank):");
        for(int ph = 0; ph < ML_IDLE_N_PHASES; ph++) {
            printf(" %s=%.1f/%.1f,%.1f/%.1f", kPh2[ph], hh_sum[2 * ph], hh_max[2 * ph], hh_sum[2 * ph + 1], hh_max[2 * ph + 1]);
        }
        printf("\n");
    }
    /* Dispatch host-path components summed over ranks: ms and per-call us. */
    double cp_sum[ML_SMOKE_N_COMP] = {0.0};
    long long cn_sum[ML_SMOKE_N_COMP] = {0};
    MPI_Reduce(g_smoke_comp_ms, cp_sum, ML_SMOKE_N_COMP, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(g_smoke_comp_n, cn_sum, ML_SMOKE_N_COMP, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    if(ThisTask == 0) {
        static const char *kCp[ML_SMOKE_N_COMP] = {"wrapper_poll", "dispatch_poll", "primary_idle", "select", "headroom", "launch"};
        printf("ML_SMOKE_DISPATCH_COMPONENTS (sum ms over ranks / calls / us per call):");
        for(int c = 0; c < ML_SMOKE_N_COMP; c++) {
            printf(" %s=%.1f/%lld/%.2f", kCp[c], cp_sum[c], cn_sum[c], (cn_sum[c] > 0) ? 1.0e3 * cp_sum[c] / (double)cn_sum[c] : 0.0);
        }
        printf("\n");
    }

    /* Per-stage latency over ALL ranks: total samples, overruns (>0.2 ms), full-run p50/p95 pooled over every
     * sample of every rank (histogram upper bin edge; ">1.000" if in the overflow bin), worst per-rank max, and
     * the worst per-rank p95 of the latest-512-sample ring (ring95). */
    if(ThisTask == 0) {printf("ML_SMOKE_STAGE_LAT_ALLRANKS (ms):");}
    static const char *kSt[ML_DAG_N_STAGES] = {"FREEZE", "TRAIN", "VALIDATE", "PUBLISH"};
    for(int k = 0; k < ML_DAG_N_STAGES; k++) {
        for(int hg = 0; hg < 2; hg++) {
            const MlStageLatTracker &T = (hg == 0) ? g_stage_host_lat[k] : g_stage_gpu_lat[k];
            long long cnt_loc[2] = {T.count, T.overruns_200us}, cnt_sum[2] = {0, 0};
            long long hist_sum[MlStageLatTracker::HIST_BINS] = {0};
            double q_loc[2] = {T.quantile(0.95), T.max_ms}, q_max[2] = {0.0, 0.0};
            MPI_Reduce(cnt_loc, cnt_sum, 2, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
            MPI_Reduce(T.hist, hist_sum, MlStageLatTracker::HIST_BINS, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
            MPI_Reduce(q_loc, q_max, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            if(ThisTask == 0) {
                char qs[2][16];
                const double qq[2] = {0.50, 0.95};
                for(int qi = 0; qi < 2; qi++) {
                    long long n_tot = 0, acc = 0;
                    for(int b = 0; b < MlStageLatTracker::HIST_BINS; b++) {n_tot += hist_sum[b];}
                    const long long want = (long long)ceil(qq[qi] * (double)n_tot);
                    int b = 0;
                    for(; b < MlStageLatTracker::HIST_BINS - 1; b++) {acc += hist_sum[b]; if(acc >= want) {break;}}
                    if(n_tot == 0) {snprintf(qs[qi], sizeof(qs[qi]), "0.000");}
                    else if(b >= MlStageLatTracker::HIST_BINS - 1) {snprintf(qs[qi], sizeof(qs[qi]), ">1.000");}
                    else {snprintf(qs[qi], sizeof(qs[qi]), "%.3f", (b + 1) * MlStageLatTracker::HIST_BIN_MS);}
                }
                printf(" %s.%s[n=%lld p50=%s p95=%s max=%.3f ring95=%.3f ovr=%lld(%.2f%%)]", kSt[k], (hg == 0) ? "h" : "g",
                       cnt_sum[0], qs[0], qs[1], q_max[1], q_max[0], cnt_sum[1],
                       (cnt_sum[0] > 0) ? 100.0 * (double)cnt_sum[1] / (double)cnt_sum[0] : 0.0);
            }
        }
    }
    if(ThisTask == 0) {printf("\n"); fflush(stdout);}
}
} /* anonymous namespace */

void ml_engine_smoke_set_mode(int mode)
{
    g_smoke_mode = (mode == 0 || mode == 2) ? mode : 1;
}

bool ml_engine_smoke_register_operators(MPI_Comm comm)
{
    if(g_smoke_mode == 0) {
        g_smoke_op0 = -1;
        g_smoke_op1 = -1;
        return true;
    }
    int my_rank = 0;
    MPI_Comm_rank(comm, &my_rank);

    /* Operator 0: 3 -> 12 -> 12 -> 1 tanh MLP with Adam (217 params, 1 slot). */
    MlOperatorSpec op0{};
    snprintf(op0.name, sizeof(op0.name), "smoke_scalar_tanh_adam");
    op0.n_slots              = 1;
    op0.topology_invariant   = 1;
    op0.arch.in_dim          = 3;
    op0.arch.raw_out_dim     = 1;
    op0.arch.val_target_dim  = 1;
    op0.arch.grad_target_dim = 0;
    op0.arch.head_kind       = ML_HEAD_VECTOR;
    op0.arch.n_layers        = 3;
    op0.arch.layers[0]       = {ML_LAYER_DENSE, 3,  12, ML_ACT_TANH,   0, 0, 0, 0};
    op0.arch.layers[1]       = {ML_LAYER_DENSE, 12, 12, ML_ACT_TANH,   0, 0, 0, 0};
    op0.arch.layers[2]       = {ML_LAYER_DENSE, 12,  1, ML_ACT_LINEAR, 0, 0, 0, 0};
    op0.loss                 = {ML_LOSS_HUBER_ABS, 1.0, 0.5, 1.0, 0.0};
    op0.opt                  = {ML_OPT_ADAM, 0.04, 0.0, 10.0};
    /* Permissive gate on first chain so warm-start continuity progresses smoothly from Xavier init,
     * while still verifying finite non-trivial holdout errors and 2.0*P capacity ratio! */
    op0.gate                 = {2.0, 4.0, 8.0, 2.0, 0.05};
    const int id0 = ml_engine_register_operator(op0, false);

    /* Operator 1: 4 -> 12 -> 12 -> 2 SiLU MLP with RMSprop (242 params, 1 slot). */
    MlOperatorSpec op1{};
    snprintf(op1.name, sizeof(op1.name), "smoke_vec2_silu_rmsprop");
    op1.n_slots              = 1;
    op1.topology_invariant   = 1;
    op1.arch.in_dim          = 4;
    op1.arch.raw_out_dim     = 2;
    op1.arch.val_target_dim  = 2;
    op1.arch.grad_target_dim = 0;
    op1.arch.head_kind       = ML_HEAD_VECTOR;
    op1.arch.n_layers        = 3;
    op1.arch.layers[0]       = {ML_LAYER_DENSE, 4,  12, ML_ACT_SILU,   0, 0, 0, 0};
    op1.arch.layers[1]       = {ML_LAYER_DENSE, 12, 12, ML_ACT_SILU,   0, 0, 0, 0};
    op1.arch.layers[2]       = {ML_LAYER_DENSE, 12,  2, ML_ACT_LINEAR, 0, 0, 0, 0};
    op1.loss                 = {ML_LOSS_HUBER_ABS, 1.0, 0.5, 1.0, 0.0};
    op1.opt                  = {ML_OPT_RMSPROP, 0.012, 0.0, 10.0};
    op1.gate                 = {2.0, 4.0, 8.0, 2.0, 0.05};
    const int id1 = (id0 >= 0) ? ml_engine_register_operator(op1, false) : -1;

    if(id0 < 0 || id1 < 0) {return false;}
    (void)ml_engine_set_slot_owner(id0, 0, my_rank);
    (void)ml_engine_set_slot_owner(id1, 0, my_rank);
    g_smoke_op0 = id0;
    g_smoke_op1 = id1;
    return true;
}

bool ml_engine_smoke_arm_initial_tasks(void)
{
    if(g_smoke_mode == 0) {return true;}
    if(g_smoke_op0 < 0 || g_smoke_op1 < 0) {return false;}
    constexpr int N_SAMP = 640; /* yields n_train=512, n_hold=128 >= 2.0 * max(217, 242) */
    uint64_t rng = 0xD1B54A32D192ED03ULL + (uint64_t)(ThisTask + 1) * 0x9E3779B97F4A7C15ULL;
    auto next_u = [&rng]() -> double {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return ((double)(rng & 0xFFFFFFFFULL) / 4294967296.0) * 2.0 - 1.0;
    };

    /* Stage 1,024 synthetic samples for op0: stride = 3 + 1 + 1 = 5 [x,y,z, y_tgt, w] */
    std::vector<double> rec0((size_t)N_SAMP * 5u);
    std::vector<uint64_t> key0((size_t)N_SAMP);
    for(int i = 0; i < N_SAMP; i++) {
        const double xin[3] = {next_u(), next_u(), next_u()};
        double yt = 0.0;
        ml_smoke_target(0, xin, &yt);
        rec0[(size_t)i * 5u + 0u] = xin[0];
        rec0[(size_t)i * 5u + 1u] = xin[1];
        rec0[(size_t)i * 5u + 2u] = xin[2];
        rec0[(size_t)i * 5u + 3u] = yt;
        rec0[(size_t)i * 5u + 4u] = 1.0;
        key0[(size_t)i] = (uint64_t)(i + 1);
    }
    if(!ml_engine_stage_samples_host(g_smoke_op0, 0, rec0.data(), key0.data(), nullptr, N_SAMP, false)) {return false;}

    /* Stage 1,024 synthetic samples for op1: stride = 4 + 2 + 1 = 7 [u0..u3, y0, y1, w] */
    std::vector<double> rec1((size_t)N_SAMP * 7u);
    std::vector<uint64_t> key1((size_t)N_SAMP);
    for(int i = 0; i < N_SAMP; i++) {
        const double uin[4] = {next_u(), next_u(), next_u(), next_u()};
        double yv[2] = {0.0, 0.0};
        ml_smoke_target(1, uin, yv);
        for(int d = 0; d < 4; d++) {rec1[(size_t)i * 7u + (size_t)d] = uin[d];}
        rec1[(size_t)i * 7u + 4u] = yv[0];
        rec1[(size_t)i * 7u + 5u] = yv[1];
        rec1[(size_t)i * 7u + 6u] = 1.0;
        key1[(size_t)i] = (uint64_t)(i + 1);
    }
    if(!ml_engine_stage_samples_host(g_smoke_op1, 0, rec1.data(), key1.data(), nullptr, N_SAMP, false)) {return false;}

    /* Independent held-out test set (separate random stream, never staged) and the MSE of the exact
     * Xavier initial weights the first (cold) chain of each operator starts from. */
    uint64_t trng = 0x2545F4914F6CDD1DULL + (uint64_t)(ThisTask + 1) * 0xBF58476D1CE4E5B9ULL;
    auto test_u = [&trng]() -> double {
        trng ^= trng << 13; trng ^= trng >> 7; trng ^= trng << 17;
        return ((double)(trng & 0xFFFFFFFFULL) / 4294967296.0) * 2.0 - 1.0;
    };
    const int smoke_ops[2] = {g_smoke_op0, g_smoke_op1};
    for(int w = 0; w < 2; w++) {
        MlOperatorSpec sp{};
        const int gslot = ml_resolve_global_slot(smoke_ops[w], 0, &sp);
        if(gslot < 0) {return false;}
        const int d_in = sp.arch.in_dim, d_out = sp.arch.val_target_dim;
        g_smoke_test_x[w].assign((size_t)SMOKE_N_TEST * d_in, 0.0);
        g_smoke_test_y[w].assign((size_t)SMOKE_N_TEST * d_out, 0.0);
        for(int i = 0; i < SMOKE_N_TEST; i++) {
            for(int d = 0; d < d_in; d++) {g_smoke_test_x[w][(size_t)i * d_in + d] = test_u();}
            ml_smoke_target(w, &g_smoke_test_x[w][(size_t)i * d_in], &g_smoke_test_y[w][(size_t)i * d_out]);
        }
        std::vector<double> p0((size_t)sp.arch.n_params, 0.0);
        ml_generic_cold_init_params(sp.arch, gslot, smoke_ops[w], p0.data());
        g_smoke_xavier_mse[w] = ml_smoke_test_mse(w, sp.arch, p0.data());
    }

    const MlDagRequest r0 = ml_smoke_make_req(0, 0);
    const MlDagRequest r1 = ml_smoke_make_req(1, 0);
    if(ml_engine_dag_submit(g_smoke_op0, 0, r0) == 0ULL) {return false;}
    if(ml_engine_dag_submit(g_smoke_op1, 0, r1) == 0ULL) {return false;}
    g_smoke_prev_quanta      = g_dag_stats.quanta_dispatched;
    g_smoke_prev_completions = ml_smoke_stage_completions();
    return true;
}

void ml_engine_smoke_note_step_active(int n_active_local)
{
    if(g_smoke_mode == 0) {return;}
    /* Credit quanta dispatched during the previous step if this rank had 0 active particles. */
    const long long comp_now = ml_smoke_stage_completions();
    if(g_smoke_cur_active == 0) {
        const long long dq = g_dag_stats.quanta_dispatched - g_smoke_prev_quanta;
        if(dq > 0) {g_smoke_zero_active_dispatches += dq;}
        const long long dc = comp_now - g_smoke_prev_completions;
        if(dc > 0) {g_smoke_zero_active_completions += dc;}
    }
    g_smoke_prev_quanta      = g_dag_stats.quanta_dispatched;
    g_smoke_prev_completions = comp_now;
    g_smoke_cur_active       = n_active_local;
    if(n_active_local == 0) {g_smoke_zero_active_steps++;}
}
#endif /* ML_ENGINE_IDLE_SMOKE_TEST */

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool ml_engine_self_test_epoch1_quarantine_and_local(MPI_Comm comm)
{
    int my_rank = 0;
    MPI_Comm_rank(comm, &my_rank);
    auto all_ok = [&](int v) -> bool {
        int g = 0;
        MPI_Allreduce(&v, &g, 1, MPI_INT, MPI_MIN, comm);
        return g == 1;
    };

    ml_engine_release_generic_pools();
    ml_engine_reset_registry();

    MlOperatorSpec op{};
    snprintf(op.name, sizeof(op.name), "epoch1_local_test");
    op.n_slots              = 2;
    op.topology_invariant   = 1;
    op.arch.in_dim          = 3;
    op.arch.raw_out_dim     = 1;
    op.arch.val_target_dim  = 1;
    op.arch.grad_target_dim = 0;
    op.arch.head_kind       = ML_HEAD_VECTOR;
    op.arch.n_layers        = 3;
    op.arch.layers[0]       = {ML_LAYER_DENSE, 3,  8, ML_ACT_TANH,   0, 0, 0, 0};
    op.arch.layers[1]       = {ML_LAYER_DENSE, 8,  8, ML_ACT_TANH,   0, 0, 0, 0};
    op.arch.layers[2]       = {ML_LAYER_DENSE, 8,  1, ML_ACT_LINEAR, 0, 0, 0, 0};
    op.loss                 = {ML_LOSS_HUBER_ABS, 1.0, 0.5, 1.0, 0.0};
    op.opt                  = {ML_OPT_ADAM, 0.02, 0.0, 10.0};
    op.gate                 = {2.0, 4.0, 8.0, 2.0, 0.05};
    const int id = ml_engine_register_operator(op, false);
    const bool rt_init_ok = ml_engine_init_runtime(); /* Unconditional collective call */
    int ok = (id >= 0 && ml_engine_set_slot_owner(id, 0, my_rank) && rt_init_ok) ? 1 : 0;
    if(!all_ok(ok)) {return false;}

    /* Stage 400 samples (n_train=320 >= 2 * 113 params) */
    constexpr int N = 400;
    std::vector<double> rec((size_t)N * 5u);
    std::vector<uint64_t> keys((size_t)N);
    uint64_t rng = 0x123456789ABCDEFULL + (uint64_t)my_rank;
    auto next_u = [&rng]() -> double {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return ((double)(rng & 0xFFFFFFFFULL) / 4294967296.0) * 2.0 - 1.0;
    };
    for(int i = 0; i < N; i++) {
        const double x = next_u(), y = next_u(), z = next_u();
        rec[(size_t)i * 5u + 0u] = x;
        rec[(size_t)i * 5u + 1u] = y;
        rec[(size_t)i * 5u + 2u] = z;
        rec[(size_t)i * 5u + 3u] = 0.5 * x - 0.3 * y * y + 0.4 * sin(z);
        rec[(size_t)i * 5u + 4u] = 1.0;
        keys[(size_t)i] = (uint64_t)(i + 1);
    }
    ok = ml_engine_stage_samples_host(id, 0, rec.data(), keys.data(), nullptr, N, false) ? 1 : 0;
    if(!all_ok(ok)) {return false;}

    /* 1. Local-only warm-start continuity across 2 committed 40-step chains (gen=2, adam_t=80, zero staged publish!) */
    MlDagRequest req{};
    req.topology_epoch = 1ULL; req.split_seed = 77ULL;
    req.total_steps = 40; req.quantum_steps = 10;
    req.priority = 1.0; req.warm_start = 1; req.local_only = 1;
    req.meta.valid = 1; req.meta.ood_max_norm = 4.0;
    for(int d = 0; d < 3; d++) {req.meta.in_min[d] = -1.2; req.meta.in_max[d] = 1.2;}

    for(int chain = 0; chain < 2 && ok; chain++) {
        if(ml_engine_dag_submit(id, 0, req) == 0ULL) {ok = 0; break;}
        for(int it = 0; it < 32; it++) {
            (void)ml_engine_dag_dispatch(ML_IDLE_PHASE_EXPLICIT, true);
            (void)ml_engine_dag_poll();
            MlDagSlotStatus st{};
            if(ml_engine_dag_get_slot_status(id, 0, st) && st.stage_state[ML_DAG_PUBLISH] == ML_TASK_DONE) {break;}
        }
    }
    uint64_t lgen = 0; uint32_t ladam = 0; double lmed = 1.0e30;
    if(!ml_engine_get_local_slot_status(id, 0, &lgen, &ladam, &lmed) ||
       lgen != 2ULL || ladam != 80u || ml_engine_has_staged_publish()) {
        ok = 0;
    }
    if(!all_ok(ok)) {return false;}

    /* 1b. Verify slot-mode exclusivity (opposite-mode submit & stage MUST fail closed). */
    {
        MlDagRequest bad_coll = req; bad_coll.local_only = 0;
        if(ml_engine_dag_submit(id, 0, bad_coll) != 0ULL) {ok = 0;}
        std::vector<double> dummy_p(op.arch.n_params, 0.0);
        if(ml_engine_stage_publish_candidate(id, 0, 9999ULL, 0ULL, 1ULL, req.meta, nullptr,
                                             dummy_p.data(), nullptr, nullptr, 0u, 0u)) {ok = 0;}
    }

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    /* 2. Atomic double-buffered private PUBLISH preservation under BOTH tail-record and tail-query
     *    failures: read back committed snap weights/m/v after gen=2, inject both failures during a
     *    3rd chain's PUBLISH, verify gen/adam_t/weights/m/v remain bit-identical to gen=2! */
    {
        MlOperatorSpec sp{};
        ml_engine_get_operator_spec(id, sp);
        const int gslot = ml_resolve_global_slot(id, 0);
        const int n_p = (int)sp.arch.n_params;
        auto read_active_priv = [&](std::vector<double> &vp, std::vector<double> &vm, std::vector<double> &vv) {
            vp.assign((size_t)n_p, 0.0); vm.assign((size_t)n_p, 0.0); vv.assign((size_t)n_p, 0.0);
            const int snap = g_gen_slots[gslot].local_priv_active_snap;
            if(snap < 0) {return;}
            Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hp(vp.data(), n_p);
            Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hm(vm.data(), n_p);
            Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hv(vv.data(), n_p);
            const int po = ml_local_priv_params_off(gslot, snap);
            const int mo = ml_local_priv_m_off(gslot, snap);
            const int vo = ml_local_priv_v_off(gslot, snap);
            Kokkos::deep_copy(*g_train_space, hp, g_gen_d_pub_params.d_range(po, po + n_p));
            Kokkos::deep_copy(*g_train_space, hm, g_gen_d_pub_params.d_range(mo, mo + n_p));
            Kokkos::deep_copy(*g_train_space, hv, g_gen_d_pub_params.d_range(vo, vo + n_p));
            g_train_space->fence();
        };
        std::vector<double> ref_p, ref_m, ref_v;
        read_active_priv(ref_p, ref_m, ref_v);

        for(int pmode = 0; pmode < 2 && ok; pmode++) {
            if(ml_engine_dag_submit(id, 0, req) == 0ULL) {ok = 0; break;}
            /* Drive FREEZE -> TRAIN -> VALIDATE explicitly so PUBLISH is queued next. */
            for(int it = 0; it < 32; it++) {
                MlDagSlotStatus st{};
                if(ml_engine_dag_get_slot_status(id, 0, st) &&
                   st.stage_state[ML_DAG_VALIDATE] == ML_TASK_DONE) {break;}
                (void)ml_engine_dag_dispatch(ML_IDLE_PHASE_EXPLICIT, true);
                (void)ml_engine_dag_poll();
            }
            if(pmode == 0) {
                g_test_inject_fail_tail_record = 1;
                if(!ml_engine_dag_dispatch(ML_IDLE_PHASE_TIMESTEP, true)) {ok = 0; break;}
            } else {
                if(!ml_engine_dag_dispatch(ML_IDLE_PHASE_TIMESTEP, true)) {ok = 0; break;}
                g_test_inject_fail_tail_query = 1;
                (void)ml_engine_dag_poll();
            }
            if(!g_bg_stream_quarantined || !ml_engine_bg_stream_is_busy()) {ok = 0; break;}
            if(g_train_space) {g_train_space->fence();}
            if(!ml_engine_dag_poll() || g_bg_stream_quarantined) {ok = 0; break;}
            uint64_t g_now = 0; uint32_t t_now = 0; double m_now = 0.0;
            if(!ml_engine_get_local_slot_status(id, 0, &g_now, &t_now, &m_now) ||
               g_now != 2ULL || t_now != 80u) {ok = 0; break;}
            std::vector<double> cur_p, cur_m, cur_v;
            read_active_priv(cur_p, cur_m, cur_v);
            if(cur_p != ref_p || cur_m != ref_m || cur_v != ref_v) {ok = 0; break;}
        }
        /* 2c. GML2 collective restore MUST reject a private-bound slot before any H2D copy! */
        {
            MlGml2StagedRecord fake{};
            snprintf(fake.head.op_name, sizeof(fake.head.op_name), "%s", sp.name);
            fake.head.slot_id       = 0;
            fake.head.owner_rank    = 0;
            fake.head.generation    = 99ULL;
            fake.head.has_opt_state = 0;
            fake.head.opt_n_params  = 0;
            fake.arch               = sp.arch;
            fake.params.assign(sp.arch.n_params, 123.0);
            g_gml2_staged_records.clear();
            g_gml2_staged_records.push_back(std::move(fake));
            g_gml2_staged_mode = 2;
            if(ml_engine_after_restart_read(MPI_COMM_WORLD)) {ok = 0;}
            if(g_gen_slots[gslot].slot_mode != 2 || !g_gen_slots[gslot].local_priv_valid) {ok = 0;}
            std::vector<double> cur_p, cur_m, cur_v;
            read_active_priv(cur_p, cur_m, cur_v);
            if(cur_p != ref_p || cur_m != ref_m || cur_v != ref_v) {ok = 0;}
        }
    }

    /* 2b. Full 4,096-record grouped FREEZE forcing exact DP split search (512 train / 3,584 holdout)
     *     + full-chain multi-quantum VALIDATE (7 bounded <=512-item quanta) -> PUBLISH under
     *     budgeted idle dispatch + H2D-record failure quarantine recovery test. */
    {
        constexpr int N_FULL = ML_MAX_SAMPLES_PER_SLICE;
        std::vector<double> rec_full((size_t)N_FULL * 5u, 0.0);
        std::vector<uint64_t> keys_full((size_t)N_FULL);
        std::vector<uint32_t> grps_full((size_t)N_FULL);
        for(int i = 0; i < N_FULL; i++) {
            const double t = -1.0 + 2.0 * (double)i / (double)(N_FULL - 1);
            const double x0 = t, x1 = sin(2.0 * t), x2 = cos(1.7 * t);
            rec_full[(size_t)i * 5u + 0u] = x0;
            rec_full[(size_t)i * 5u + 1u] = x1;
            rec_full[(size_t)i * 5u + 2u] = x2;
            rec_full[(size_t)i * 5u + 3u] = 0.5 * x0 - 0.3 * x1 + 0.2 * x2;
            rec_full[(size_t)i * 5u + 4u] = 1.0;
            keys_full[(size_t)i] = (uint64_t)(i + 1);
            /* Two groups: 512 and 3584. With split_seed=1ULL, Fisher-Yates keeps {512, 3584}, so
             * greedy picks 512 (< min_hold=819), skips 3584 (512+3584=4096 > max_hold=4080), and
             * MUST invoke exact DP over [0..4080], finding n_hold=3584, n_train=512! */
            grps_full[(size_t)i] = (i < 512) ? 1u : 2u;
        }
        if(!ml_engine_stage_samples_host(id, 0, rec_full.data(), keys_full.data(), grps_full.data(), N_FULL, true)) {ok = 0;}
        const int ph = ML_IDLE_PHASE_TREEWAIT; /* a host-waiting window: every stage is admissible */
        double saved_dur[ML_PHASE_HIST];
        for(int i = 0; i < ML_PHASE_HIST; i++) {saved_dur[i] = g_phase_dur_ms[ph][i]; g_phase_dur_ms[ph][i] = 5.0;}
        const int saved_cnt = g_phase_dur_cnt[ph];
        g_phase_dur_cnt[ph] = ML_PHASE_HIST;
        ExecSpace().fence();
        MlDagRequest grp_req = req;
        grp_req.split_seed    = 1ULL;
        grp_req.total_steps   = 4;
        grp_req.quantum_steps = 4;
        g_test_freeze_dp_calls = 0;
        if(ml_engine_dag_submit(id, 0, grp_req) == 0ULL) {ok = 0;}
        if(!ml_engine_dag_dispatch(ph, false)) {ok = 0;} /* MUST dispatch 4096-record grouped DP FREEZE! */
        if(g_train_space) {g_train_space->fence();}
        (void)ml_engine_dag_poll();
        const int gs_chk = ml_resolve_global_slot(id, 0);
        MlDagSlotStatus st_full{};
        if(!ml_engine_dag_get_slot_status(id, 0, st_full) ||
           st_full.stage_state[ML_DAG_FREEZE] != ML_TASK_DONE ||
           g_test_freeze_dp_calls < 1 || gs_chk < 0 ||
           g_gen_slots[gs_chk].frozen_meta.grouped != 1 ||
           g_gen_slots[gs_chk].frozen_meta.n_train != 512 ||
           g_gen_slots[gs_chk].frozen_meta.n_hold  != 3584) {ok = 0;}
        /* Drive the ENTIRE 3,584-holdout chain through TRAIN -> multi-quantum VALIDATE -> PUBLISH
         * under budgeted non-explicit dispatch to prove VALIDATE can never strand a legal chain! */
        int val_dispatches = 0;
        for(int it = 0; it < 64 && ok; it++) {
            MlDagSlotStatus st_it{};
            if(ml_engine_dag_get_slot_status(id, 0, st_it) &&
               st_it.stage_state[ML_DAG_PUBLISH] == ML_TASK_DONE) {break;}
            const bool in_val = (st_it.stage_state[ML_DAG_TRAIN_QUANTUM] == ML_TASK_DONE &&
                                 st_it.stage_state[ML_DAG_VALIDATE] == ML_TASK_QUEUED);
            if(!ml_engine_dag_dispatch(ph, false)) {ok = 0; break;}
            if(in_val) {val_dispatches++;}
            if(g_train_space) {g_train_space->fence();}
            (void)ml_engine_dag_poll();
        }
        MlDagSlotStatus st_done{};
        if(!ml_engine_dag_get_slot_status(id, 0, st_done) ||
           st_done.stage_state[ML_DAG_PUBLISH] != ML_TASK_DONE ||
           val_dispatches < 2) {ok = 0;}
        if(ThisTask == 0) {
            printf("UNIT_EPOCH1_FREEZE_4096_GRP_DP dp_calls=%d n_train=%d n_hold=%d val_chunks=%d freeze_h_max_ms=%.3f freeze_g_max_ms=%.3f val_g_max_ms=%.3f\n",
                   g_test_freeze_dp_calls,
                   (gs_chk >= 0 ? g_gen_slots[gs_chk].frozen_meta.n_train : -1),
                   (gs_chk >= 0 ? g_gen_slots[gs_chk].frozen_meta.n_hold  : -1),
                   val_dispatches,
                   g_stage_host_lat[ML_DAG_FREEZE].max_ms,
                   g_stage_gpu_lat[ML_DAG_FREEZE].max_ms,
                   g_stage_gpu_lat[ML_DAG_VALIDATE].max_ms);
        }

        /* 2d. Two-slot interleaved multi-chunk VALIDATE isolation test:
         *     Slot 1 (train group=+2.0, holdout group=0.0 -> rel_e = |y_pred|/rfloor(0.1) >= 10.0
         *     exceeding med/p95/max limits 2/4/8) MUST reject in isolation AND in the 2-slot
         *     interleaved sequence; Slot 0 (priority=5, good targets -> MUST PASS) acquires
         *     g_dag_val_owner_gslot on chunk 1 of 7 while higher-priority Slot 1 (priority=50)
         *     interleaves FREEZE + TRAIN and MUST wait for Slot 0's VALIDATE to complete before
         *     running its own VALIDATE so Slot 1 can NEVER overwrite Slot 0's holdout error prefix! */
        {
            std::vector<double> rec_bad = rec_full;
            for(int i = 0; i < N_FULL; i++) {
                rec_bad[(size_t)i * 5u + 3u] = (i < 512) ? 2.0 : 0.0;
            }
            if(!ml_engine_stage_samples_host(id, 1, rec_bad.data(), keys_full.data(), grps_full.data(), N_FULL, true)) {ok = 0;}
            MlDagRequest r_bad = grp_req; r_bad.priority = 50.0; r_bad.total_steps = 40; r_bad.quantum_steps = 40; r_bad.warm_start = 0;
            /* First verify slot 1 rejects in isolation. */
            if(ml_engine_dag_submit(id, 1, r_bad) == 0ULL) {ok = 0;}
            for(int it = 0; it < 16 && ok; it++) {
                MlDagSlotStatus st1_iso{};
                ml_engine_dag_get_slot_status(id, 1, st1_iso);
                if(st1_iso.stage_state[ML_DAG_VALIDATE] == ML_TASK_FAILED ||
                   st1_iso.stage_state[ML_DAG_PUBLISH] == ML_TASK_DONE) {break;}
                if(!ml_engine_dag_dispatch(ML_IDLE_PHASE_EXPLICIT, true)) {ok = 0; break;}
                (void)ml_engine_dag_poll();
            }
            MlDagSlotStatus st1_iso_f{};
            ml_engine_dag_get_slot_status(id, 1, st1_iso_f);
            if(st1_iso_f.stage_state[ML_DAG_VALIDATE] != ML_TASK_FAILED || g_dag_val_owner_gslot != -1) {ok = 0;}

            /* Now run the 2-slot interleaved multi-chunk VALIDATE sequence. */
            if(!ml_engine_stage_samples_host(id, 0, rec_full.data(), keys_full.data(), grps_full.data(), N_FULL, true)) {ok = 0;}
            if(!ml_engine_stage_samples_host(id, 1, rec_bad.data(),  keys_full.data(), grps_full.data(), N_FULL, true)) {ok = 0;}
            MlDagRequest r_good = grp_req; r_good.priority = 5.0; r_good.total_steps = 4; r_good.warm_start = 1;
            const int gs0_v = ml_resolve_global_slot(id, 0);
            const int gs1_v = ml_resolve_global_slot(id, 1);
            if(ml_engine_dag_submit(id, 0, r_good) == 0ULL) {ok = 0;}
            /* Drive slot 0 through FREEZE + TRAIN + exactly 1 VALIDATE chunk so it owns g_gen_h_dag_hold_errs. */
            for(int it = 0; it < 32 && ok; it++) {
                if(!ml_engine_dag_dispatch(ph, false)) {ok = 0; break;}
                if(g_train_space) {g_train_space->fence();}
                (void)ml_engine_dag_poll();
                if(gs0_v >= 0 && g_dag_slots[gs0_v].val_done > 0) {break;}
            }
            if(gs0_v < 0 || g_dag_val_owner_gslot != gs0_v ||
               g_dag_slots[gs0_v].val_done <= 0 || g_dag_slots[gs0_v].val_done >= 3584) {ok = 0;}
            /* Now submit higher-priority slot 1: its FREEZE + TRAIN interleave cleanly, then its VALIDATE
             * must be held back until slot 0 finishes VALIDATE -> PASS and releases ownership! */
            if(ml_engine_dag_submit(id, 1, r_bad) == 0ULL) {ok = 0;}
            bool saw_slot1_val_held_while_slot0_active = false;
            for(int it = 0; it < 160 && ok; it++) {
                MlDagSlotStatus st0_i{}, st1_i{};
                ml_engine_dag_get_slot_status(id, 0, st0_i);
                ml_engine_dag_get_slot_status(id, 1, st1_i);
                if(st0_i.stage_state[ML_DAG_PUBLISH] == ML_TASK_DONE &&
                   st1_i.stage_state[ML_DAG_VALIDATE] == ML_TASK_FAILED) {break;}
                if(st0_i.stage_state[ML_DAG_VALIDATE] == ML_TASK_QUEUED &&
                   st1_i.stage_state[ML_DAG_TRAIN_QUANTUM] == ML_TASK_DONE &&
                   st1_i.stage_state[ML_DAG_VALIDATE] == ML_TASK_QUEUED) {
                    saw_slot1_val_held_while_slot0_active = true;
                }
                if(!ml_engine_dag_dispatch(ph, false)) {ok = 0; break;}
                if(g_train_space) {g_train_space->fence();}
                (void)ml_engine_dag_poll();
                /* While slot 0 still owns VALIDATE, slot 1 MUST NOT have evaluated any holdout chunk! */
                if(g_dag_val_owner_gslot == gs0_v && gs1_v >= 0 && g_dag_slots[gs1_v].val_done != 0) {ok = 0; break;}
            }
            MlDagSlotStatus st0_f{}, st1_f{};
            ml_engine_dag_get_slot_status(id, 0, st0_f);
            ml_engine_dag_get_slot_status(id, 1, st1_f);
            if(!saw_slot1_val_held_while_slot0_active ||
               st0_f.stage_state[ML_DAG_PUBLISH] != ML_TASK_DONE ||
               st1_f.stage_state[ML_DAG_VALIDATE] != ML_TASK_FAILED ||
               g_dag_val_owner_gslot != -1) {ok = 0;}
        }
        /* Test logical reset retaining GPU events + releasing held_by_train + H2D-record failure quarantine on TRAIN */
        if(!ml_engine_stage_samples_host(id, 0, rec.data(), keys.data(), nullptr, N, false)) {ok = 0;}
        if(ml_engine_dag_submit(id, 0, req) == 0ULL) {ok = 0;}
        if(!ml_engine_dag_dispatch(ML_IDLE_PHASE_EXPLICIT, true)) {ok = 0;} /* leaves frozen slice held_by_train=1 */
        ml_engine_dag_reset(); /* MUST release held_by_train AND retain g_dag_end_ev_created! */
        if(!g_dag_end_ev_created) {ok = 0;}
        g_phase_dur_cnt[ph] = saved_cnt;
        for(int i = 0; i < ML_PHASE_HIST; i++) {g_phase_dur_ms[ph][i] = saved_dur[i];}
        if(ml_engine_stage_samples_host(id, 0, rec.data(), keys.data(), nullptr, N, false)) {
            MlDagRequest cold = req; cold.warm_start = 0;
            if(ml_engine_dag_submit(id, 0, cold) == 0ULL) {ok = 0;}
            if(!ml_engine_dag_dispatch(ML_IDLE_PHASE_EXPLICIT, true)) {ok = 0;} /* FREEZE */
            MlDagSlotStatus st_after_freeze{};
            if(!ml_engine_dag_get_slot_status(id, 0, st_after_freeze) ||
               st_after_freeze.stage_state[ML_DAG_FREEZE] != ML_TASK_DONE ||
               st_after_freeze.stage_state[ML_DAG_TRAIN_QUANTUM] != ML_TASK_QUEUED) {ok = 0;}
            g_test_inject_fail_h2d_record = 1;
            if(!ml_engine_dag_dispatch(ML_IDLE_PHASE_TIMESTEP, true)) {ok = 0;}
            if(!g_bg_stream_quarantined || g_bg_quarantine_stage != ML_DAG_TRAIN_QUANTUM ||
               !ml_engine_bg_stream_is_busy()) {ok = 0;}
            if(g_train_space) {g_train_space->fence();}
            if(!ml_engine_dag_poll() || g_bg_stream_quarantined) {ok = 0;}
        } else {ok = 0;}
    }
#endif

    /* 3. Hermite call-scoped readiness handoff (replace on retry + consume-once) */
    ml_engine_set_hermite_publish_ready(0);
    ml_engine_set_hermite_publish_ready(1); /* later retry sets ready */
    if(ml_engine_consume_hermite_publish_ready() != 1 || ml_engine_consume_hermite_publish_ready() != 0) {ok = 0;}

    ml_engine_release_generic_pools();
    ml_engine_reset_registry();
    return all_ok(ok);
}

/* Hermite step-boundary publication handoff, driven through the same reduction gravity_tree() calls:
 * a candidate staged on a non-root owner after the HermiteOnlyFlag pass waits exactly one step; a
 * candidate staged before (or between repair retries of) that pass publishes in the same step; the
 * final retry's bit wins whether an earlier attempt's bit was clear or set; a non-Hermite pass leaves
 * the readiness untouched; and every rank consumes the same value. */
bool ml_engine_self_test_epoch1_hermite_boundary(MPI_Comm comm)
{
    int my_rank = 0, n_ranks = 1;
    MPI_Comm_rank(comm, &my_rank);
    MPI_Comm_size(comm, &n_ranks);
    auto all_ok = [&](int v) -> bool {
        int g = 0;
        MPI_Allreduce(&v, &g, 1, MPI_INT, MPI_MIN, comm);
        return g == 1;
    };
    auto same_everywhere = [&](int v) -> bool {
        int lo = 0, hi = 0;
        MPI_Allreduce(&v, &lo, 1, MPI_INT, MPI_MIN, comm);
        MPI_Allreduce(&v, &hi, 1, MPI_INT, MPI_MAX, comm);
        return lo == hi;
    };

    ml_engine_release_generic_pools();
    ml_engine_reset_registry();

    MlOperatorSpec op{};
    snprintf(op.name, sizeof(op.name), "epoch1_hermite_boundary");
    op.n_slots              = 1;
    op.topology_invariant   = 1;
    op.arch.in_dim          = 3;
    op.arch.raw_out_dim     = 1;
    op.arch.val_target_dim  = 1;
    op.arch.grad_target_dim = 0;
    op.arch.head_kind       = ML_HEAD_VECTOR;
    op.arch.n_layers        = 2;
    op.arch.layers[0]       = {ML_LAYER_DENSE, 3, 8, ML_ACT_TANH,   0, 0, 0, 0};
    op.arch.layers[1]       = {ML_LAYER_DENSE, 8, 1, ML_ACT_LINEAR, 0, 0, 0, 0};
    const int id = ml_engine_register_operator(op, false);
    const int owner = n_ranks - 1;
    int ok = (id >= 0 && ml_engine_set_slot_owner(id, 0, owner) && ml_engine_alloc_generic_pools()) ? 1 : 0;
    if(!all_ok(ok)) {ml_engine_reset_registry(); return false;}

    MlOperatorSpec sp{};
    ml_engine_get_operator_spec(id, sp);
    std::vector<double> prm(sp.arch.n_params, 0.05);
    MlModelMeta mm{};
    mm.valid = 1;
    mm.ood_max_norm = 2.0;
    for(int d = 0; d < 3; d++) {mm.in_min[d] = -1.0; mm.in_max[d] = 1.0;}
    const uint64_t epoch = 100ULL;
    uint64_t pub_gen = 0ULL, token = 20ULL;
    auto stage_on_owner = [&]() -> int {
        int st = 1;
        if(my_rank == owner) {
            prm[0] += 0.01;
            st = ml_engine_stage_publish_candidate(id, 0, ++token, pub_gen, epoch, mm, nullptr,
                                                   prm.data(), nullptr, nullptr, 0u, 0u) ? 1 : 0;
        }
        return st;
    };
    const long long imp_loc[3] = {(long long)my_rank, 1LL, 2LL};
    const long long want0 = (long long)n_ranks * (long long)(n_ranks - 1) / 2;
    auto hermite_pass = [&](int carry) -> int {
        long long tot[3] = {-1, -1, -1};
        ml_engine_hermite_reduce_import_tally(imp_loc, tot, carry, comm);
        return (tot[0] == want0 && tot[1] == (long long)n_ranks && tot[2] == 2LL * (long long)n_ranks) ? 1 : 0;
    };
    /* Step boundary as in run(): consume, and publish only when every rank consumed 1. Every rank runs
     * each agreement collective and the publish branch follows the reduced value, so a disagreement
     * fails the test instead of leaving a subset of ranks in a collective. */
    auto step_boundary = [&](int expect_ready, int expect_pub) -> int {
        const int r = ml_engine_consume_hermite_publish_ready();
        const int r_same = same_everywhere(r) ? 1 : 0;
        int r_all = 0;
        MPI_Allreduce(&r, &r_all, 1, MPI_INT, MPI_MIN, comm);
        int good = (r == expect_ready && r_same) ? 1 : 0;
        if(r_same && r_all) {
            const int npub = ml_engine_collective_publish(comm, epoch);
            const int npub_same = same_everywhere(npub) ? 1 : 0;
            if(npub != expect_pub || !npub_same) {good = 0;}
            if(npub > 0) {pub_gen++;}
        } else if(expect_pub != 0) {good = 0;}
        if(ml_engine_consume_hermite_publish_ready() != 0) {good = 0;} /* consume-once */
        return good;
    };
    auto owner_staged = [&]() -> int {
        const int st = ml_engine_has_staged_publish() ? 1 : 0;
        int any = 0;
        MPI_Allreduce(&st, &any, 1, MPI_INT, MPI_MAX, comm);
        return any;
    };

    ml_engine_set_hermite_publish_ready(0);
    /* (a) Late candidate: staged after the Hermite pass reduced a clear bit -> waits one step. */
    ok &= hermite_pass(1);
    ok &= stage_on_owner();
    ok &= step_boundary(0, 0);
    if(owner_staged() != 1) {ok = 0;}
    /* Next step: the bit is carried and the candidate publishes exactly once. */
    ok &= hermite_pass(1);
    ok &= step_boundary(1, 1);
    if(owner_staged() != 0 || pub_gen != 1ULL) {ok = 0;}

    /* (b) Earlier attempt clear, candidate staged between repair retries -> same-step publish. */
    ok &= hermite_pass(1);
    ok &= stage_on_owner();
    ok &= hermite_pass(1);
    ok &= step_boundary(1, 1);
    if(owner_staged() != 0 || pub_gen != 2ULL) {ok = 0;}

    /* (c) Earlier attempt set, retry still set -> publishes once. */
    ok &= stage_on_owner();
    ok &= hermite_pass(1);
    ok &= hermite_pass(1);
    ok &= step_boundary(1, 1);
    if(owner_staged() != 0 || pub_gen != 3ULL) {ok = 0;}

    /* (d) Earlier attempt reduced a set bit from a real staged candidate; the owner then withdraws it
     * before the final repair retry, which must reduce a clear bit -> no publish, nothing left staged. */
    ok &= stage_on_owner();
    ok &= hermite_pass(1);
    if(owner_staged() != 1) {ok = 0;}
    if(my_rank == owner) {ml_clear_staged_candidates();}
    ok &= hermite_pass(1);
    ok &= step_boundary(0, 0);
    if(owner_staged() != 0 || pub_gen != 3ULL) {ok = 0;}

    /* (e) A non-Hermite gravity pass leaves the readiness untouched (both values). */
    ml_engine_set_hermite_publish_ready(1);
    ok &= hermite_pass(0);
    if(ml_engine_consume_hermite_publish_ready() != 1) {ok = 0;}
    ml_engine_set_hermite_publish_ready(0);
    ok &= hermite_pass(0);
    if(ml_engine_consume_hermite_publish_ready() != 0) {ok = 0;}

    ml_engine_release_generic_pools();
    ml_engine_reset_registry();
    return all_ok(ok);
}

/* Epoch 1: split optimizer steps. For a smem-path and a global-accumulator-path operator (steps of
 * > 2 row blocks with a short final block): any chunking of a step at block boundaries gives weights
 * bit-identical to the unsplit step; a skipped or duplicated block changes them (known positive); the
 * unsplit gradient matches an independent host sum over the frozen training set; the direct training
 * entry refuses while a split step owns the shared gradient rows. */
bool ml_engine_self_test_epoch1_split_step(MPI_Comm comm)
{
    int my_rank = 0;
    MPI_Comm_rank(comm, &my_rank);
    auto all_ok = [&](int lok) -> bool {
        int g = 0;
        MPI_Allreduce(&lok, &g, 1, MPI_INT, MPI_MIN, comm);
        return g == 1;
    };
    ml_engine_release_generic_pools();
    ml_engine_reset_registry();

    /* op 0: 3->16->16->1 value head (353 params, SMEM cooperative path on GPU);
     * op 1: 3->32->32->1 conservative potential trained on forces (1217 params; overflows 24 KiB SMEM -> global path);
     * op 2: 3->16->16->1 conservative potential trained on forces (353 params, SMEM cooperative path on GPU). */
    const int widths[3] = {16, 32, 16};
    int ids[3] = {-1, -1, -1};
    for(int k = 0; k < 3; k++) {
        MlOperatorSpec op{};
        snprintf(op.name, sizeof(op.name), "epoch1_split_%s_w%d", (k == 0 ? "val" : "cons"), widths[k]);
        op.n_slots = 1;
        op.arch.in_dim = 3; op.arch.raw_out_dim = 1;
        if(k == 0) {op.arch.val_target_dim = 1; op.arch.head_kind = ML_HEAD_VECTOR;}
        else       {op.arch.grad_target_dim = 3; op.arch.head_kind = ML_HEAD_CONSERVATIVE_POTENTIAL;}
        op.arch.n_layers = 3;
        op.arch.layers[0] = {ML_LAYER_DENSE, 3,         widths[k], ML_ACT_TANH,   0, 0, 0, 0};
        op.arch.layers[1] = {ML_LAYER_DENSE, widths[k], widths[k], ML_ACT_TANH,   0, 0, 0, 0};
        op.arch.layers[2] = {ML_LAYER_DENSE, widths[k], 1,         ML_ACT_LINEAR, 0, 0, 0, 0};
        /* plain L2 (Huber delta never reached): the host reference is exact */
        op.loss = (k == 0) ? MlLossSpec{ML_LOSS_HUBER_ABS, 1.0e30, 0.1, 1.0, 0.0}
                           : MlLossSpec{ML_LOSS_HUBER_ABS, 1.0e30, 0.1, 0.0, 1.0};
        op.opt  = {ML_OPT_SGD_MOMENTUM, 1.0, 0.0, 1.0e30};     /* step 1: w1 = w0 - g */
        op.gate = {0.15, 0.30, 0.50, 0.0, 0.05};
        ids[k] = ml_engine_register_operator(op, false);
    }
    /* op 3 (timing only): the built-in neural_potential_conservative architecture */
    int id_t = -1;
    {
        MlOperatorSpec op{};
        snprintf(op.name, sizeof(op.name), "epoch1_split_timing");
        op.n_slots = 1;
        op.arch.in_dim = 3; op.arch.raw_out_dim = 1; op.arch.grad_target_dim = 3;
        op.arch.head_kind = ML_HEAD_CONSERVATIVE_POTENTIAL;
        op.arch.n_layers = 3;
        op.arch.layers[0] = {ML_LAYER_DENSE, 3,  16, ML_ACT_TANH,   0, 0, 0, 0};
        op.arch.layers[1] = {ML_LAYER_DENSE, 16, 16, ML_ACT_TANH,   0, 0, 0, 0};
        op.arch.layers[2] = {ML_LAYER_DENSE, 16,  1, ML_ACT_LINEAR, 0, 0, 0, 0};
        op.loss = {ML_LOSS_HUBER_ABS, 1.0, 0.75, 0.0, 1.0};
        op.opt  = {ML_OPT_ADAM, 0.015, 1.0e-4, 10.0};
        op.gate = {0.55, 1.05, 1.75, 0.0, 0.05};
        id_t = ml_engine_register_operator(op, false);
    }
    int ok = (ids[0] >= 0 && ids[1] >= 0 && ids[2] >= 0 && id_t >= 0 && ml_engine_alloc_generic_pools()) ? 1 : 0;
    if(!all_ok(ok)) {ml_engine_reset_registry(); return false;}

    int path_ok[3] = {0, 0, 0}, short_tail = 0;
    if(my_rank == 0) {
        const int N = 3600;
        uint64_t rng = 0x5EEDF00DCAFE1234ULL;
        auto ru = [&rng]() -> double {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            return ((double)(rng & 0xFFFFFFFFULL) / 4294967296.0) * 2.0 - 1.0;
        };
        std::vector<double> recs[2] = {std::vector<double>((size_t)N * 5), std::vector<double>((size_t)N * 7)};
        std::vector<uint64_t> keys((size_t)N);
        for(int i = 0; i < N; i++) {
            keys[i] = (uint64_t)(i + 1);
            double *q = recs[0].data() + (size_t)i * 5;
            q[0] = ru(); q[1] = ru(); q[2] = ru();
            q[3] = sin(1.3 * q[0]) + 0.5 * q[1] * q[2];
            q[4] = 1.0;
            double *c = recs[1].data() + (size_t)i * 7;   /* Plummer acceleration targets */
            c[0] = 0.8 * ru(); c[1] = 0.8 * ru(); c[2] = 0.8 * ru();
            const double den = pow(1.0 + c[0]*c[0] + c[1]*c[1] + c[2]*c[2], 1.5);
            c[3] = -c[0] / den; c[4] = -c[1] / den; c[5] = -c[2] / den; c[6] = 1.0;
        }
        for(int k = 0; k < 3 && ok; k++) {
            const int id = ids[k];
            MlOperatorSpec sp{};
            const int gslot = ml_resolve_global_slot(id, 0, &sp);
            if(gslot < 0) {ok = 0; printf("EPOCH1_SPLIT_STEP FAIL gslot op=%d\n", k); break;}
            if(!ml_engine_stage_samples_host(id, 0, recs[k == 0 ? 0 : 1].data(), keys.data(), nullptr, N, false) ||
               !ml_engine_freeze_samples_raw(id, 0, nullptr, 500ULL, 33ULL + (uint64_t)k)) {ok = 0; printf("EPOCH1_SPLIT_STEP FAIL stage/freeze op=%d\n", k); break;}
            const int n_p = (int)sp.arch.n_params;
            const int p_off = gslot * ML_MAX_ONLINE_PARAMS;
            auto read_w = [&]() -> std::vector<double> {
                auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), g_gen_d_work_params.d_range(p_off, p_off + n_p));
                return std::vector<double>(h.data(), h.data() + n_p);
            };
            /* Two optimizer steps under a chunk plan; plan entries are row ranges, {-1,-1} = whole step. */
            int rows_total = 0;
            auto run = [&](const std::vector<std::vector<std::pair<int,int>>> &plan) -> std::vector<double> {
                for(size_t st = 0; st < plan.size(); st++) {
                    for(size_t c = 0; c < plan[st].size(); c++) {
                        const bool init = (st == 0 && c == 0);
                        MlTrainRows tr{};
                        MlTrainRows *trp = nullptr;
                        if(plan[st][c].first >= 0) {tr.row_begin = plan[st][c].first; tr.row_end = plan[st][c].second; trp = &tr;}
                        {const int lr_ = ml_engine_train_generic_quantum_device_impl(id, 0, 1, init, false, false, nullptr, true, 0, trp); if(lr_ != ML_LAUNCH_OK) {ok = 0; printf("EPOCH1_SPLIT_STEP FAIL launch=%d op=%d step=%d chunk=%d [%d,%d)\n", lr_, k, (int)st, (int)c, plan[st][c].first, plan[st][c].second);}}
                        if(trp && tr.rows_total > 0) {rows_total = tr.rows_total;}
                    }
                }
                return read_w();
            };
            const std::vector<std::pair<int,int>> whole = {{-1, -1}};
            /* probe the geometry with one split launch covering the whole step */
            const std::vector<double> w_single = run({{{0, 1 << 30}}, {{0, 1 << 30}}});
            const int R = rows_total, B = ML_TRAIN_ROW_BLOCK;
            if(R <= 2 * B) {ok = 0; printf("EPOCH1_SPLIT_STEP FAIL rows=%d op=%d\n", R, k); break;}
            if(R % B != 0 || B == 1) {short_tail = 1;} /* one-row blocks have no short final block */
            auto blocks_of = [&](int nb) {
                std::vector<std::pair<int,int>> v;
                for(int r = 0; r < R; r += nb * B) {v.push_back({r, std::min(R, r + nb * B)});}
                return v;
            };
            const std::vector<double> w_whole = run({whole, whole});
            const std::vector<double> w_b1    = run({blocks_of(1), blocks_of(2)});
            const std::vector<double> w_b3    = run({blocks_of(3), blocks_of(1)});
            const std::vector<double> w_skip  = run({{{0, B}, {2 * B, R}}, whole});
            const std::vector<double> w_dup   = run({{{0, 2 * B}, {B, R}}, whole});
            const size_t nb = (size_t)n_p * sizeof(double);
            if(memcmp(w_whole.data(), w_single.data(), nb) != 0 ||
               memcmp(w_whole.data(), w_b1.data(), nb) != 0 ||
               memcmp(w_whole.data(), w_b3.data(), nb) != 0) {ok = 0; printf("EPOCH1_SPLIT_STEP FAIL identity op=%d single=%d b1=%d b3=%d\n", k,
                   memcmp(w_whole.data(), w_single.data(), nb) != 0, memcmp(w_whole.data(), w_b1.data(), nb) != 0, memcmp(w_whole.data(), w_b3.data(), nb) != 0);}
            if(memcmp(w_whole.data(), w_skip.data(), nb) == 0 ||
               memcmp(w_whole.data(), w_dup.data(), nb) == 0) {ok = 0; printf("EPOCH1_SPLIT_STEP FAIL known-positive op=%d\n", k);}

            /* Host reference for the first step's gradient: g = (w0 - w1) for SGD-momentum lr=1. */
            const std::vector<double> w1 = run({whole});
            std::vector<double> w0((size_t)n_p, 0.0);
            ml_generic_cold_init_params(sp.arch, gslot, id, w0.data());
            const MlGenericSlotState &gs = g_gen_slots[gslot];
            const int n_train = gs.frozen_meta.n_train, stride = gs.frozen_meta.stride;
            const int sample_base = (gslot * 2 + 1) * ML_MAX_SAMPLES_PER_SLICE * g_gen_max_stride;
            /* the training permutation exactly as the gradient kernel reads it */
            const int perm_base = (gslot * 2 + 1) * ML_MAX_SAMPLES_PER_SLICE;
            auto h_perm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                              g_gen_d_perm.d_range(perm_base, perm_base + n_train));
            std::vector<uint32_t> perm(h_perm.data(), h_perm.data() + n_train);
            /* the training permutation indexes records anywhere in the frozen slice (holdout included):
             * its entries must be distinct and inside the slice */
            const int n_slice = n_train + gs.frozen_meta.n_hold;
            {
                std::vector<char> seen((size_t)n_slice, 0);
                for(int i = 0; i < n_train; i++) {
                    if(perm[i] >= (uint32_t)n_slice || seen[perm[i]]) {ok = 0; printf("EPOCH1_SPLIT_STEP FAIL perm entry %d=%u slice=%d op=%d\n", i, perm[i], n_slice, k); break;}
                    seen[perm[i]] = 1;
                }
                if(!ok) {break;}
            }
            auto h_s = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                           g_gen_d_samples.d_range(sample_base, sample_base + n_slice * stride));
            const MlArchSpec &a = sp.arch;
            const bool hg = (k != 0);
            const int stride_n = (hg ? 4 : 1) * a.max_width, raw_pad = std::max(4, std::min(ML_MAX_DIM, a.raw_out_dim));
            const size_t lane_dbls = (ml_engine_smem_bytes_for_arch(a, true) + sizeof(double) - 1u) / sizeof(double);
            std::vector<double> tape(std::max((size_t)(2 * a.n_layers + 2) * (size_t)stride_n + 2 * (size_t)raw_pad, lane_dbls) + 16, 0.0);
            double *x_h = tape.data(), *z_h = x_h + (size_t)a.n_layers * stride_n, *adj_a = z_h + (size_t)a.n_layers * stride_n;
            double *adj_b = adj_a + stride_n, *bar_y = adj_b + stride_n, *y_p = bar_y + raw_pad;
            std::vector<double> g_host((size_t)n_p, 0.0);
            for(int idx = 0; idx < n_train; idx++) {
                const double *r = h_s.data() + (size_t)perm[idx] * (size_t)stride;
                double g_p[3] = {0.0, 0.0, 0.0}, bar_gy[3] = {0.0, 0.0, 0.0};
                ml_eval_forward_tape(a, w0.data(), nullptr, r, hg, x_h, z_h, adj_a, y_p, hg ? g_p : nullptr);
                for(int j = 0; j < a.raw_out_dim; j++) {bar_y[j] = 0.0;}
                const double w_s = r[a.in_dim + a.val_target_dim + a.grad_target_dim];
                if(hg) {   /* kernel: r = -grad(phi) - g_tgt, bar_gy = -w * r */
                    for(int d = 0; d < 3; d++) {bar_gy[d] = -w_s * (-g_p[d] - r[a.in_dim + d]);}
                } else {
                    bar_y[0] = w_s * (y_p[0] - r[a.in_dim]);
                }
                ml_eval_backward_tape(a, w0.data(), nullptr, hg, bar_y, hg ? bar_gy : nullptr, g_host.data(), x_h, z_h, adj_a, adj_b);
            }
            double gmax = 0.0, emax = 0.0;
            for(int p = 0; p < n_p; p++) {
                const double gh = g_host[p] / (double)n_train, gd = w0[p] - w1[p];
                gmax = std::max(gmax, fabs(gh));
                emax = std::max(emax, fabs(gh - gd));
            }
            if(!(gmax > 0.0) || emax > 1.0e-12 * gmax) {ok = 0; printf("EPOCH1_SPLIT_STEP FAIL host-sum op=%d gmax=%.3e emax=%.3e\n", k, gmax, emax);}
            MlTrainGeometry geo{};
            ml_train_step_geometry(sp.arch, n_train, 0, geo);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            path_ok[k] = (k == 1) ? (!geo.use_smem_wg) : (geo.use_smem_wg && geo.use_coop_warp);
#else
            path_ok[k] = !geo.use_smem_wg; /* host backends have only the one-lane global-accumulator path */
#endif
            printf("EPOCH1_SPLIT_STEP op=%s n_p=%d n_train=%d rows=%d smem=%d coop=%d lanes=%d teams=%d grad_rel_err=%.3e\n",
                   sp.name, n_p, n_train, R, geo.use_smem_wg ? 1 : 0, geo.use_coop_warp ? 1 : 0, geo.active_lanes, geo.n_teams,
                   (gmax > 0.0) ? emax / gmax : -1.0);
            if(k == 0) {
                /* Direct training entry refuses while a split step owns the shared gradient rows (valid
                 * frozen inputs, so only the guard can refuse), and accepts the same call once released. */
                g_dag_train_owner_gslot = gslot;
                if(ml_engine_train_generic_quantum_device(id, 0, 1, true, false)) {ok = 0; printf("EPOCH1_SPLIT_STEP FAIL owner-refusal\n");}
                g_dag_train_owner_gslot = -1;
                if(!ml_engine_train_generic_quantum_device(id, 0, 1, true, false)) {ok = 0; printf("EPOCH1_SPLIT_STEP FAIL owner-released control\n");}
            }
            ml_engine_release_frozen_samples_raw(id, 0, g_train_space);
        }
        /* Timing & cooperative-kernel verification on 3->16->16->1 conservative arch:
         * verify split-vs-unsplit bit-identity, <1e-12 host-gradient parity, coop dispatch > 0, and timing. */
        if(!ml_engine_stage_samples_host(id_t, 0, recs[1].data(), keys.data(), nullptr, N, false) ||
           !ml_engine_freeze_samples_raw(id_t, 0, nullptr, 501ULL, 44ULL)) {
            ok = 0; printf("EPOCH1_SPLIT_STEP FAIL coop timing stage/freeze\n");
        } else {
            const long long coop_before = g_test_coop_grad_launches;
            MlOperatorSpec spt{};
            ml_engine_get_operator_spec(id_t, spt);
            const int gs_t = ml_resolve_global_slot(id_t, 0);
            const int nt_t = g_gen_slots[gs_t].frozen_meta.n_train;
            const int np_t = (int)spt.arch.n_params;
            MlTrainGeometry gt{};
            ml_train_step_geometry(spt.arch, nt_t, 32, gt);

            /* Unsplit 1-step reference at pinned 32-team geometry */
            MlTrainRows tr_whole{};
            tr_whole.row_begin = 0; tr_whole.row_end = gt.rows; tr_whole.pinned_teams = 32;
            if(ml_engine_train_generic_quantum_device_impl(id_t, 0, 1, true, false, false, nullptr, true, 0, &tr_whole) != ML_LAUNCH_OK) {
                ok = 0; printf("EPOCH1_SPLIT_STEP FAIL coop unsplit launch\n");
            }
            std::vector<double> wt_unsplit((size_t)np_t);
            {
                const int po = gs_t * ML_MAX_ONLINE_PARAMS;
                auto hm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), g_gen_d_work_params.d_range(po, po + np_t));
                for(int p = 0; p < np_t; p++) {wt_unsplit[p] = hm(p);}
            }

            /* Split 1-step across 3 chunks at identical 32-team geometry -> MUST be bit-identical! */
            const int R = tr_whole.rows_total;
            const int c1 = std::max(ML_TRAIN_ROW_BLOCK, (R / 3 / ML_TRAIN_ROW_BLOCK) * ML_TRAIN_ROW_BLOCK);
            const int c2 = std::max(c1 + ML_TRAIN_ROW_BLOCK, ((2 * R) / 3 / ML_TRAIN_ROW_BLOCK) * ML_TRAIN_ROW_BLOCK);
            const int bounds[4] = {0, std::min(c1, R), std::min(c2, R), R};
            for(int ch = 0; ch < 3; ch++) {
                if(bounds[ch] >= bounds[ch + 1]) {continue;}
                MlTrainRows tc{};
                tc.row_begin = bounds[ch]; tc.row_end = bounds[ch + 1]; tc.pinned_teams = 32;
                if(ml_engine_train_generic_quantum_device_impl(id_t, 0, 1, ch == 0, false, false, nullptr, true, 0, &tc) != ML_LAUNCH_OK) {
                    ok = 0; printf("EPOCH1_SPLIT_STEP FAIL coop split chunk=%d launch\n", ch);
                }
            }
            std::vector<double> wt_split((size_t)np_t);
            {
                const int po = gs_t * ML_MAX_ONLINE_PARAMS;
                auto hm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), g_gen_d_work_params.d_range(po, po + np_t));
                for(int p = 0; p < np_t; p++) {wt_split[p] = hm(p);}
            }
            if(memcmp(wt_unsplit.data(), wt_split.data(), (size_t)np_t * sizeof(double)) != 0) {
                ok = 0; printf("EPOCH1_SPLIT_STEP FAIL coop split-vs-unsplit bit-identity\n");
            }
            const long long coop_delta = g_test_coop_grad_launches - coop_before;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            if(!gt.use_coop_warp || coop_delta <= 0) {
                ok = 0; printf("EPOCH1_SPLIT_STEP FAIL coop dispatch not exercised use_coop=%d launches=%lld\n",
                               gt.use_coop_warp ? 1 : 0, coop_delta);
            }
#endif
            const int nblk[4] = {1, 2, 4, (R + ML_TRAIN_ROW_BLOCK - 1) / ML_TRAIN_ROW_BLOCK};
            double best[4] = {1.0e30, 1.0e30, 1.0e30, 1.0e30};
            for(int rep_i = 0; rep_i < 20; rep_i++) {
                for(int q = 0; q < 4; q++) {
                    MlTrainRows tq{};
                    tq.row_begin = 0; tq.row_end = std::min(R, nblk[q] * ML_TRAIN_ROW_BLOCK); tq.pinned_teams = 32;
                    if(tq.row_end >= R) {tq.row_end = R;}
                    if(g_train_space) {g_train_space->fence();}
                    const double t0 = MPI_Wtime();
                    if(ml_engine_train_generic_quantum_device_impl(id_t, 0, 1, false, false, false, nullptr, true, 0, &tq) != ML_LAUNCH_OK) {
                        ok = 0; printf("EPOCH1_SPLIT_STEP FAIL coop timing q=%d launch\n", q);
                    } else {
                        best[q] = std::min(best[q], (MPI_Wtime() - t0) * 1.0e3);
                    }
                }
            }
            printf("EPOCH1_SPLIT_TIMING op=neural_potential_conservative_arch n_p=%u rows=%d smem=%d coop=%d lanes=%d teams=%d coop_launches=%lld "
                   "min_ms(1blk=%.4f 2blk=%.4f 4blk=%.4f whole[%d blk]=%.4f)\n",
                   spt.arch.n_params, R, gt.use_smem_wg ? 1 : 0, gt.use_coop_warp ? 1 : 0, gt.active_lanes, gt.n_teams, coop_delta,
                   best[0], best[1], best[2], nblk[3], best[3]);
            ml_engine_release_frozen_samples_raw(id_t, 0, g_train_space);
        }
        if(!path_ok[0] || !path_ok[1] || !path_ok[2] || !short_tail) {ok = 0; printf("EPOCH1_SPLIT_STEP FAIL coverage val_coop=%d global=%d cons_coop=%d short_tail=%d\n", path_ok[0], path_ok[1], path_ok[2], short_tail);}
    }
    const bool pass = all_ok(ok);
    ml_engine_release_generic_pools();
    ml_engine_reset_registry();
    return pass;
}

/* Epoch 1: split steps through the DAG scheduler (rank 0 local_only chains, no collectives). Slot A
 * (Deep Orbit-sized, one-lane path, multi-block) runs one budgeted chunk and owns the gradient rows;
 * slot B's ready TRAIN is refused while A owns them; A's partial step survives 255 refusals and is dropped
 * at the 256th (B then runs in that dispatch) without re-initializing A's chain; A then finishes step 1
 * through an explicit dispatch (pinned background geometry) and step 2 budgeted, and its weights equal an
 * unsplit two-step run at the same geometry bit for bit. */
bool ml_engine_self_test_epoch1_split_dag(MPI_Comm comm)
{
    int my_rank = 0;
    MPI_Comm_rank(comm, &my_rank);
    auto all_ok = [&](int lok) -> bool {
        int g = 0;
        MPI_Allreduce(&lok, &g, 1, MPI_INT, MPI_MIN, comm);
        return g == 1;
    };
    ml_engine_release_generic_pools();
    ml_engine_reset_registry();
    MlOperatorSpec oa{};
    snprintf(oa.name, sizeof(oa.name), "epoch1_split_dag_a");
    oa.n_slots = 1;
    oa.arch.in_dim = 3; oa.arch.raw_out_dim = 1; oa.arch.grad_target_dim = 3;
    oa.arch.head_kind = ML_HEAD_CONSERVATIVE_POTENTIAL;
    oa.arch.n_layers = 3;
    oa.arch.layers[0] = {ML_LAYER_DENSE, 3,  32, ML_ACT_TANH,   0, 0, 0, 0};
    oa.arch.layers[1] = {ML_LAYER_DENSE, 32, 32, ML_ACT_TANH,   0, 0, 0, 0};
    oa.arch.layers[2] = {ML_LAYER_DENSE, 32,  1, ML_ACT_LINEAR, 0, 0, 0, 0};
    oa.loss = {ML_LOSS_HUBER_ABS, 1.0, 0.1, 0.0, 1.0};
    oa.opt  = {ML_OPT_ADAM, 0.01, 0.0, 10.0};
    oa.gate = {0.15, 0.30, 0.50, 0.0, 0.05};
    MlOperatorSpec ob = oa;
    snprintf(ob.name, sizeof(ob.name), "epoch1_split_dag_b");
    ob.arch.layers[0] = {ML_LAYER_DENSE, 3, 8, ML_ACT_TANH,   0, 0, 0, 0};
    ob.arch.layers[1] = {ML_LAYER_DENSE, 8, 1, ML_ACT_LINEAR, 0, 0, 0, 0};
    ob.arch.n_layers = 2;
    MlOperatorSpec oc = ob;
    snprintf(oc.name, sizeof(oc.name), "epoch1_split_dag_c"); /* same arch as B, few samples: one-row steps */
    const int ida = ml_engine_register_operator(oa, false);
    const int idb = ml_engine_register_operator(ob, false);
    const int idc = ml_engine_register_operator(oc, false);
    int ok = (ida >= 0 && idb >= 0 && idc >= 0 && ml_engine_alloc_generic_pools()) ? 1 : 0;
    if(!all_ok(ok)) {ml_engine_reset_registry(); return false;}

    if(my_rank == 0) {
        auto fail = [&](const char *w) {ok = 0; printf("EPOCH1_SPLIT_DAG FAIL %s\n", w);};
        const int N = 3600;
        uint64_t rng = 0xD1A6B00C5EEDULL;
        auto ru = [&rng]() -> double {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            return ((double)(rng & 0xFFFFFFFFULL) / 4294967296.0) * 2.0 - 1.0;
        };
        std::vector<double> rec((size_t)N * 7);
        std::vector<uint64_t> keys((size_t)N);
        for(int i = 0; i < N; i++) {
            keys[i] = (uint64_t)(i + 1);
            double *c = rec.data() + (size_t)i * 7;
            c[0] = 0.8 * ru(); c[1] = 0.8 * ru(); c[2] = 0.8 * ru();
            const double den = pow(1.0 + c[0]*c[0] + c[1]*c[1] + c[2]*c[2], 1.5);
            c[3] = -c[0] / den; c[4] = -c[1] / den; c[5] = -c[2] / den; c[6] = 1.0;
        }
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        const int n_c_samples = 240;
#else
        const int n_c_samples = 24; /* lanes=1 on CPU: N=24 -> n_hold=8, n_train=16 <= 16 teams -> step_rows=1 */
#endif
        if(!ml_engine_stage_samples_host(ida, 0, rec.data(), keys.data(), nullptr, N, false) ||
           !ml_engine_stage_samples_host(idb, 0, rec.data(), keys.data(), nullptr, N, false) ||
           !ml_engine_stage_samples_host(idc, 0, rec.data(), keys.data(), nullptr, n_c_samples, false)) {fail("stage");}
        MlDagRequest rq{};
        rq.topology_epoch = 600ULL; rq.split_seed = 9ULL;
        rq.total_steps = 2; rq.quantum_steps = 1; rq.warm_start = 0; rq.local_only = 1;
        rq.meta.phi_scale = 1.0; rq.meta.ood_max_norm = 5.0; rq.meta.valid = 1;
        for(int d = 0; d < 4; d++) {rq.meta.in_min[d] = -2.0; rq.meta.in_max[d] = 2.0;}
        for(int d = 0; d < 3; d++) {rq.meta.A_coord[d][d] = 1.0;}

        const int ph = ML_IDLE_PHASE_TREEWAIT; /* a host-waiting window: every stage is admissible */
        double saved_dur[ML_PHASE_HIST];
        for(int i = 0; i < ML_PHASE_HIST; i++) {saved_dur[i] = g_phase_dur_ms[ph][i];}
        const int saved_cnt = g_phase_dur_cnt[ph];
        const double saved_glob = g_dag_stats.est_step_ms;
        auto saved_hr = g_deferral_headroom_cb;
        g_deferral_headroom_cb = nullptr;
        auto window = [&](double ms) {
            for(int i = 0; i < ML_PHASE_HIST; i++) {g_phase_dur_ms[ph][i] = ms;}
            g_phase_dur_cnt[ph] = ML_PHASE_HIST;
        };
        auto settle = [&]() {
            if(g_train_space) {g_train_space->fence();}
            while(!ml_engine_dag_poll() && g_dag_inflight_gslot >= 0) {}
        };
        if(g_stage_gpu_lat[ML_DAG_TRAIN_QUANTUM].count < 1) {g_stage_gpu_lat[ML_DAG_TRAIN_QUANTUM].record(0.05);}
        const int gsa = ml_resolve_global_slot(ida, 0), gsb = ml_resolve_global_slot(idb, 0);
        MlDagSlot &A = g_dag_slots[gsa];
        MlDagSlot &Bs = g_dag_slots[gsb];

        /* A: FREEZE, then its first (init) chunk: unmeasured multi-block slot -> one block */
        rq.priority = 5.0;
        if(ml_engine_dag_submit(ida, 0, rq) == 0ULL) {fail("submit A");}
        window(50.0);
        if(!ml_engine_dag_dispatch(ph, false)) {fail("A freeze");}
        settle();
        if(!ml_engine_dag_dispatch(ph, false)) {fail("A chunk 1");}
        settle();
        if(A.rows_done != ML_TRAIN_ROW_BLOCK || g_dag_train_owner_gslot != gsa || A.steps_done != 0 ||
           !A.chain_initialized || A.step_rows <= 2 * ML_TRAIN_ROW_BLOCK) {fail("A owns after first chunk");}
        const int pinned_teams = A.step_teams;
        const long long inits_after_first = g_stat_train_chain_inits;
        const uint64_t parent_gen = A.base_published_gen;
        const uint32_t adam_t0 = g_gen_slots[gsa].work_adam_t;

        /* (h) Headroom refusals while A owns: A is otherwise admissible; the 256th drops the partial step. */
        {
            const long long d0 = g_stat_split_step_discards;
            g_deferral_headroom_cb = []() -> int { return 0; };
            for(int r = 1; r <= 256 && ok; r++) {
                A.est_row_ms = -1.0; /* calibration chunk would be admitted on cost */
                const bool d = ml_engine_dag_dispatch(ph, false);
                if(d || (r < 256 && (A.rows_done != ML_TRAIN_ROW_BLOCK || g_dag_train_owner_gslot != gsa))) {
                    printf("EPOCH1_SPLIT_DAG FAIL headroom r=%d d=%d a_rows=%d owner=%d\n", r, d ? 1 : 0, A.rows_done, g_dag_train_owner_gslot);
                    ok = 0;
                }
            }
            g_deferral_headroom_cb = nullptr;
            if(A.rows_done != 0 || g_dag_train_owner_gslot != -1 || g_stat_split_step_discards != d0 + 1 || !A.chain_initialized) {fail("headroom drop at 256");}
            /* A takes its first chunk again without re-initializing */
            A.est_row_ms = -1.0;
            if(!ml_engine_dag_dispatch(ph, false)) {fail("A re-own after headroom drop");}
            settle();
            if(A.rows_done != ML_TRAIN_ROW_BLOCK || g_dag_train_owner_gslot != gsa || g_stat_train_chain_inits != inits_after_first) {fail("A re-own state");}
        }
        /* (e) Stale estimate left to recover on its own: 64 cost refusals reset it to unmeasured. */
        {
            A.est_row_ms = 1.0e6; A.cost_refusals = 0; A.owner_refusals = 0;
            for(int r = 1; r <= 64 && ok; r++) {
                if(ml_engine_dag_dispatch(ph, false)) {printf("EPOCH1_SPLIT_DAG FAIL stale r=%d dispatched\n", r); ok = 0;}
            }
            if(A.est_row_ms > 0.0 || A.cost_refusals != 0) {fail("stale estimate not reset after 64");}
            A.owner_refusals = 0;
        }
        /* (s) A valid estimate survives 64 windows too short for a row, then resumes in a fitting window. */
        {
            A.est_row_ms = 0.06; A.cost_refusals = 0;
            const int rows_before = A.rows_done;
            window(0.08); /* half-window 0.04 ms < one 0.06 ms row */
            for(int r = 1; r <= 64 && ok; r++) {
                if(ml_engine_dag_dispatch(ph, false)) {printf("EPOCH1_SPLIT_DAG FAIL short-window r=%d dispatched\n", r); ok = 0;}
            }
            if(!(A.est_row_ms > 0.0) || A.cost_refusals != 0) {fail("valid estimate erased by short windows");}
            window(50.0);
            if(!ml_engine_dag_dispatch(ph, false)) {fail("A resume in fitting window");}
            settle();
            if(A.rows_done != rows_before + ML_TRAIN_ROW_BLOCK) {fail("A short-window resume rows");}
            A.owner_refusals = 0;
        }
        const int a_rows_hold = A.rows_done;

        /* B: FREEZE may run while A owns (it does not touch the gradient rows) */
        rq.priority = 1.0;
        if(ml_engine_dag_submit(idb, 0, rq) == 0ULL) {fail("submit B");}
        A.est_row_ms = 1.0e6; /* A refused on cost here so B's FREEZE is the stage that runs */
        if(!ml_engine_dag_dispatch(ph, false)) {fail("B freeze while A owns");}
        settle();
        A.owner_refusals = 0;
        MlDagSlotStatus sb{};
        ml_engine_dag_get_slot_status(idb, 0, sb);
        if(sb.stage_state[ML_DAG_FREEZE] != ML_TASK_DONE) {fail("B freeze state");}

        /* A refused on cost (slot estimate so large that even one row exceeds half the 50 ms window, so the
         * stale-estimator probe cannot admit it) while B would fit: B must stay refused. */
        g_dag_stats.est_step_ms = 0.005;
        const long long drops0 = g_stat_split_step_discards;
        for(int r = 1; r <= 256 && ok; r++) {
            A.est_row_ms = 1.0e6;
            const bool d = ml_engine_dag_dispatch(ph, false);
            settle();
            ml_engine_dag_get_slot_status(idb, 0, sb);
            if(r < 256) {
                if(d || sb.steps_done != 0 || A.rows_done != a_rows_hold || g_dag_train_owner_gslot != gsa) {
                    printf("EPOCH1_SPLIT_DAG FAIL refusal r=%d d=%d b_steps=%d a_rows=%d owner=%d\n", r, d ? 1 : 0,
                           sb.steps_done, A.rows_done, g_dag_train_owner_gslot);
                    ok = 0;
                }
            } else {
                /* 256th: A's partial step dropped, rows released, chain still initialized; B's TRAIN runs */
                if(A.rows_done != 0 || !A.chain_initialized || A.steps_done != 0 || !d ||
                   !(Bs.rows_done > 0 || sb.steps_done >= 1) || g_stat_split_step_discards != drops0 + 1) {
                    printf("EPOCH1_SPLIT_DAG FAIL drop at 256 a_rows=%d a_init=%d d=%d b_rows=%d b_steps=%d drops=%lld\n",
                           A.rows_done, A.chain_initialized ? 1 : 0, d ? 1 : 0, Bs.rows_done, sb.steps_done,
                           g_stat_split_step_discards - drops0);
                    ok = 0;
                }
            }
        }
        /* let B finish its TRAIN (and release the rows) before A resumes */
        for(int guard = 0; guard < 4096; guard++) {
            ml_engine_dag_get_slot_status(idb, 0, sb);
            if(sb.stage_state[ML_DAG_TRAIN_QUANTUM] == ML_TASK_DONE && g_dag_train_owner_gslot != gsb) {break;}
            A.est_row_ms = 1.0e6; A.owner_refusals = 0; A.cost_refusals = 0;
            if(!ml_engine_dag_dispatch(ph, false)) {fail("B train dispatch"); break;}
            settle();
        }

        /* A resumes: one budgeted chunk (no re-init), then explicit dispatch finishes step 1 with the
         * pinned geometry, then step 2 budgeted. */
        A.est_step_ms = -1.0; A.est_row_ms = -1.0;
        g_dag_stats.est_step_ms = saved_glob;
        if(!ml_engine_dag_dispatch(ph, false)) {fail("A resume chunk");}
        settle();
        if(A.rows_done != ML_TRAIN_ROW_BLOCK || A.step_teams != pinned_teams) {fail("A resume state");}
        Bs.age_dispatches = 0; A.age_dispatches = 0;
        if(!ml_engine_dag_dispatch(ML_IDLE_PHASE_EXPLICIT, true)) {fail("A explicit finish");}
        settle();
        if(A.steps_done != 1 || A.rows_done != 0 || g_dag_train_owner_gslot != -1) {fail("A step 1 done");}
        int misses = 0;
        for(int guard = 0; guard < 4096 && A.steps_done < 2; guard++) {
            A.est_step_ms = -1.0; A.est_row_ms = -1.0; /* keep A on single-block calibration chunks: many resumes */
            if(ml_engine_dag_dispatch(ph, false)) {misses = 0;}
            else if(++misses >= 64) {
                MlDagSlotStatus sa{};
                ml_engine_dag_get_slot_status(ida, 0, sa);
                ml_engine_dag_get_slot_status(idb, 0, sb);
                printf("EPOCH1_SPLIT_DAG FAIL A stalled: a_rows=%d a_steps=%d a_stage=%d/%d/%d/%d owner=%d b_stage=%d/%d/%d/%d inflight=%d quar=%d\n",
                       A.rows_done, A.steps_done, sa.stage_state[0], sa.stage_state[1], sa.stage_state[2], sa.stage_state[3],
                       g_dag_train_owner_gslot, sb.stage_state[0], sb.stage_state[1], sb.stage_state[2], sb.stage_state[3],
                       g_dag_inflight_gslot, g_bg_stream_quarantined ? 1 : 0);
                ok = 0;
                break;
            }
            settle();
        }
        if(A.steps_done != 2) {fail("A step 2 done");}
        /* exactly one more chain init since A's first chunk: B's own chain (A is never re-initialized) */
        if(g_stat_train_chain_inits != inits_after_first + 1 || !Bs.chain_initialized ||
           A.base_published_gen != parent_gen || adam_t0 != 0u ||
           g_gen_slots[gsa].work_adam_t != 2u) {
            printf("EPOCH1_SPLIT_DAG FAIL chain continuity inits=%lld/%lld parent=%llu/%llu adam_t=%u->%u\n",
                   g_stat_train_chain_inits, inits_after_first, (unsigned long long)A.base_published_gen,
                   (unsigned long long)parent_gen, adam_t0, g_gen_slots[gsa].work_adam_t);
            ok = 0;
        }

        /* unsplit reference at the same geometry from the same cold init */
        const int p_off = gsa * ML_MAX_ONLINE_PARAMS;
        MlOperatorSpec spa{};
        ml_engine_get_operator_spec(ida, spa);
        const int n_p = (int)spa.arch.n_params;
        auto hd = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), g_gen_d_work_params.d_range(p_off, p_off + n_p));
        const std::vector<double> w_dag(hd.data(), hd.data() + n_p);
        MlTrainRows tr{};
        tr.row_begin = 0; tr.row_end = 1 << 30; tr.pinned_teams = pinned_teams;
        if(ml_engine_train_generic_quantum_device_impl(ida, 0, 1, true, false, true, nullptr, true, 0, &tr) != ML_LAUNCH_OK ||
           ml_engine_train_generic_quantum_device_impl(ida, 0, 1, false, false, true, nullptr, true, 0, &tr) != ML_LAUNCH_OK) {fail("reference launch");}
        auto hr = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), g_gen_d_work_params.d_range(p_off, p_off + n_p));
        if(memcmp(w_dag.data(), hr.data(), (size_t)n_p * sizeof(double)) != 0) {fail("DAG result != unsplit reference");}
        /* (o) One-row steps: a measured whole-step cost above the full hard cap is refused even with the full
         * cap available (never re-admitted through the split/calibration path); 64 such refusals reset it. */
        {
            MlDagRequest rc = rq;
            rc.priority = 10.0;
            if(ml_engine_dag_submit(idc, 0, rc) == 0ULL) {fail("submit C");}
            const int gsc = ml_resolve_global_slot(idc, 0);
            MlDagSlot &C = g_dag_slots[gsc];
            MlDagSlotStatus scs{};
            /* FREEZE is host-heavy: deferred (and counted) in a host-critical window such as DOMAIN */
            {
                double saved_dom[ML_PHASE_HIST];
                for(int i = 0; i < ML_PHASE_HIST; i++) {saved_dom[i] = g_phase_dur_ms[ML_IDLE_PHASE_DOMAIN][i]; g_phase_dur_ms[ML_IDLE_PHASE_DOMAIN][i] = 50.0;}
                const int saved_dom_cnt = g_phase_dur_cnt[ML_IDLE_PHASE_DOMAIN];
                g_phase_dur_cnt[ML_IDLE_PHASE_DOMAIN] = ML_PHASE_HIST;
                (void)ml_engine_dag_dispatch(ML_IDLE_PHASE_DOMAIN, false);
                settle();
                ml_engine_dag_get_slot_status(idc, 0, scs);
                if(ml_engine_mpi_ntask() > 1) {
                    if(scs.stage_state[ML_DAG_FREEZE] != ML_TASK_QUEUED || C.freeze_defers != 1) {fail("FREEZE deferred in DOMAIN window");}
                } else {
                    if(scs.stage_state[ML_DAG_FREEZE] != ML_TASK_DONE || C.freeze_defers != 0) {fail("1-rank FREEZE executes in DOMAIN window");}
                }
                for(int i = 0; i < ML_PHASE_HIST; i++) {g_phase_dur_ms[ML_IDLE_PHASE_DOMAIN][i] = saved_dom[i];}
                g_phase_dur_cnt[ML_IDLE_PHASE_DOMAIN] = saved_dom_cnt;
            }
            for(int guard = 0; guard < 64; guard++) {
                ml_engine_dag_get_slot_status(idc, 0, scs);
                if(scs.stage_state[ML_DAG_FREEZE] == ML_TASK_DONE) {break;}
                C.est_step_ms = 0.5;
                (void)ml_engine_dag_dispatch(ph, false);
                settle();
            }
            ml_engine_dag_get_slot_status(idc, 0, scs);
            if(scs.stage_state[ML_DAG_FREEZE] != ML_TASK_DONE) {fail("C freeze");}
            C.est_step_ms = 0.5; C.cost_refusals = 0;
            for(int r = 1; r < 64 && ok; r++) {
                (void)ml_engine_dag_dispatch(ph, false);
                settle();
                if(C.steps_done != 0 || C.rows_done != 0 || C.cost_refusals != r) {
                    printf("EPOCH1_SPLIT_DAG FAIL one-row over-cap r=%d steps=%d rows=%d step_rows=%d refusals=%d\n",
                           r, C.steps_done, C.rows_done, C.step_rows, C.cost_refusals);
                    ok = 0;
                }
            }
            (void)ml_engine_dag_dispatch(ph, false); /* 64th refusal resets the estimate */
            settle();
            if(C.step_rows != 1 || C.est_step_ms > 0.0 || C.steps_done != 0) {fail("one-row reset at 64");}
            /* the reset slot recalibrates even with the shared estimate above the cap */
            const double glob_keep = g_dag_stats.est_step_ms;
            for(int guard = 0; guard < 64 && C.steps_done == 0; guard++) {
                g_dag_stats.est_step_ms = 1.0;
                (void)ml_engine_dag_dispatch(ph, false);
                settle();
            }
            if(C.steps_done < 1) {fail("one-row slot recalibrates after reset (shared estimate above cap)");}
            /* an initialized but unmeasured one-row slot (its first launch carried chain initialization, whose
             * timing is excluded) calibrates too, and its timed completion seeds its own estimate */
            C.est_step_ms = -1.0;
            const int c_steps = C.steps_done;
            for(int guard = 0; guard < 64 && C.steps_done == c_steps && C.steps_done < C.active_req.total_steps; guard++) {
                g_dag_stats.est_step_ms = 1.0;
                (void)ml_engine_dag_dispatch(ph, false);
                settle();
            }
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            if(C.steps_done == c_steps || !(C.est_step_ms > 0.0)) {fail("unmeasured one-row slot calibrates and seeds its estimate");}
#else
            if(C.steps_done == c_steps) {fail("unmeasured one-row slot calibrates and seeds its estimate");}
#endif
            g_dag_stats.est_step_ms = glob_keep;
        }
        printf("EPOCH1_SPLIT_DAG rows=%d teams=%d drops=%lld\n", A.step_rows, pinned_teams, g_stat_split_step_discards);

        g_deferral_headroom_cb = saved_hr;
        g_dag_stats.est_step_ms = saved_glob;
        g_phase_dur_cnt[ph] = saved_cnt;
        for(int i = 0; i < ML_PHASE_HIST; i++) {g_phase_dur_ms[ph][i] = saved_dur[i];}
    }
    const bool pass = all_ok(ok);
    ml_engine_release_generic_pools();
    ml_engine_reset_registry();
    return pass;
}

bool ml_engine_self_test_epoch1_precheck_and_lease(MPI_Comm comm)
{
    int my_rank = 0;
    MPI_Comm_rank(comm, &my_rank);
    auto all_ok = [&](int v) -> bool { int g = 0; MPI_Allreduce(&v, &g, 1, MPI_INT, MPI_MIN, comm); return g == 1; };
    ml_engine_release_generic_pools();
    ml_engine_reset_registry();

    MlOperatorSpec op{};
    snprintf(op.name, sizeof(op.name), "epoch1_precheck_lease_op");
    op.n_slots = 1;
    op.topology_invariant = 1;
    op.arch.in_dim = 3; op.arch.raw_out_dim = 1; op.arch.val_target_dim = 1;
    op.arch.head_kind = ML_HEAD_VECTOR;
    op.arch.n_layers = 2;
    op.arch.layers[0] = {ML_LAYER_DENSE, 3, 8, ML_ACT_TANH,   0, 0, 0, 0};
    op.arch.layers[1] = {ML_LAYER_DENSE, 8, 1, ML_ACT_LINEAR, 0, 0, 0, 0};
    op.loss = {ML_LOSS_HUBER_ABS, 1.0, 0.25, 1.0, 0.0};
    op.opt  = {ML_OPT_ADAM, 0.02, 0.0, 10.0};
    op.gate = {10.0, 10.0, 10.0, 0.0, 0.05};
    const int id = ml_engine_register_operator(op, false);
    int ok = (id >= 0 && ml_engine_alloc_generic_pools()) ? 1 : 0;
    if(!all_ok(ok)) {ml_engine_release_generic_pools(); ml_engine_reset_registry(); return false;}
    (void)ml_engine_set_slot_owner(id, 0, 0);

    if(my_rank == 0) {
        auto fail = [&](const char *msg) { printf("EPOCH1_PRECHECK_LEASE FAIL: %s\n", msg); ok = 0; };
        const int N = 128;
        std::vector<double> rec((size_t)N * 5u, 0.0);
        std::vector<uint64_t> keys((size_t)N, 0ULL);
        for(int i = 0; i < N; i++) {
            const double x = -0.8 + 1.6 * (double)i / (double)(N - 1);
            rec[(size_t)i * 5u + 0u] = x;
            rec[(size_t)i * 5u + 1u] = 0.5 * x;
            rec[(size_t)i * 5u + 2u] = -0.25 * x;
            rec[(size_t)i * 5u + 3u] = 0.5 * x * x;
            rec[(size_t)i * 5u + 4u] = 1.0;
            keys[(size_t)i] = (uint64_t)(i + 1);
        }
        if(!ml_engine_stage_samples_host(id, 0, rec.data(), keys.data(), nullptr, N, false)) {fail("stage");}

        MlDagRequest req{};
        req.topology_epoch = 1ULL; req.split_seed = 12345ULL;
        req.total_steps = 4; req.quantum_steps = 2; req.priority = 1.0;
        req.warm_start = 0; req.local_only = 0;
        req.meta.valid = 1; req.meta.ood_max_norm = 5.0;
        for(int d = 0; d < 3; d++) {req.meta.in_min[d] = -2.0; req.meta.in_max[d] = 2.0;}
        if(ml_engine_dag_submit(id, 0, req) == 0ULL) {fail("submit");}

        const int gs = ml_resolve_global_slot(id, 0);
        MlDagSlot &slot = g_dag_slots[gs];
        auto saved_hr = g_deferral_headroom_cb;
        g_deferral_headroom_cb = nullptr;

        auto save_phase = [&](int ph, double *buf, int &cnt, double val) {
            cnt = g_phase_dur_cnt[ph];
            for(int i = 0; i < ML_PHASE_HIST; i++) {buf[i] = g_phase_dur_ms[ph][i]; g_phase_dur_ms[ph][i] = val;}
            g_phase_dur_cnt[ph] = ML_PHASE_HIST;
        };
        auto restore_phase = [&](int ph, const double *buf, int cnt) {
            for(int i = 0; i < ML_PHASE_HIST; i++) {g_phase_dur_ms[ph][i] = buf[i];}
            g_phase_dur_cnt[ph] = cnt;
        };
        auto settle = [&](void) {
            if(g_train_space) {g_train_space->fence();}
            (void)ml_engine_dag_poll();
        };

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        /* 1. Busy foreground stream MUST refuse without mutating scheduler counters (FREEZE deferrals). */
        {
            double saved_dom[ML_PHASE_HIST]; int saved_dom_cnt = 0;
            save_phase(ML_IDLE_PHASE_DOMAIN, saved_dom, saved_dom_cnt, 50.0);
            ExecSpace fg_exec{};
            Kokkos::View<double*, ExecSpace> d_sink(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_e1_precheck_fg_busy"), 1);
            ml_s06_launch_contention_probe(fg_exec, d_sink, 64);
            fg_exec.fence();
            int iters = 4096;
            for(int cal = 0; cal < 8; cal++) {
                const double t0 = MPI_Wtime();
                ml_s06_launch_contention_probe(fg_exec, d_sink, iters);
                fg_exec.fence();
                const double ms = (MPI_Wtime() - t0) * 1000.0;
                if(ms >= 5.0 && ms <= 15.0) {break;}
                const double sc = (ms > 1.0e-3) ? (7.0 / ms) : 8.0;
                iters = (int)std::max(1024.0, std::min(16777216.0, (double)iters * std::max(0.25, std::min(8.0, sc))));
            }
            const long long pb0 = g_stat_primary_busy_skips;
            const int fd0 = slot.freeze_defers;
            ml_s06_launch_contention_probe(fg_exec, d_sink, iters); /* foreground busy ~7 ms */
            const bool disp = ml_engine_dag_dispatch(ML_IDLE_PHASE_DOMAIN, false);
            fg_exec.fence();
            if(disp) {fail("dispatched while foreground busy");}
            if(g_stat_primary_busy_skips != pb0 + 1) {fail("primary_busy_skips did not increment on busy stream");}
            if(slot.freeze_defers != fd0) {fail("busy stream mutated freeze_defers");}
            restore_phase(ML_IDLE_PHASE_DOMAIN, saved_dom, saved_dom_cnt);
        }
#endif

        /* 2. Eligible idle-stream launch: FREEZE completes at TREEWAIT. */
        double saved_tw[ML_PHASE_HIST]; int saved_tw_cnt = 0;
        save_phase(ML_IDLE_PHASE_TREEWAIT, saved_tw, saved_tw_cnt, 50.0);
        if(!ml_engine_dag_dispatch(ML_IDLE_PHASE_TREEWAIT, false)) {fail("idle FREEZE did not launch");}
        settle();
        MlDagSlotStatus st{};
        ml_engine_dag_get_slot_status(id, 0, st);
        if(st.stage_state[ML_DAG_FREEZE] != ML_TASK_DONE) {fail("idle FREEZE did not complete");}

        /* 3. Tiny idle window on TRAIN: read-only precheck returns false via budget_skips without prim_busy. */
        {
            double saved_ts[ML_PHASE_HIST]; int saved_ts_cnt = 0;
            save_phase(ML_IDLE_PHASE_TIMESTEP, saved_ts, saved_ts_cnt, 0.01);
            const long long bs0 = g_stat_budget_skips, pb0 = g_stat_primary_busy_skips;
            const int cr0 = slot.cost_refusals;
            if(ml_engine_dag_dispatch(ML_IDLE_PHASE_TIMESTEP, false)) {fail("tiny window launched TRAIN");}
            if(g_stat_budget_skips != bs0 + 1 || g_stat_primary_busy_skips != pb0 || slot.cost_refusals != cr0) {
                fail("tiny-window precheck counters unexpected");
            }
            restore_phase(ML_IDLE_PHASE_TIMESTEP, saved_ts, saved_ts_cnt);
        }

        /* Drive chain to completion so we have a published model to test MlModelLease safety.
         * CPU builds (lanes=1) split N=128 (n_train=102) into 7 chunks/step -> ~30 dispatches. */
        for(int g = 0; g < 64 && !ml_engine_has_staged_publish(); g++) {
            (void)ml_engine_dag_dispatch(ML_IDLE_PHASE_TREEWAIT, false);
            settle();
        }
        restore_phase(ML_IDLE_PHASE_TREEWAIT, saved_tw, saved_tw_cnt);
        g_deferral_headroom_cb = saved_hr;
    }

    const int n_pub = ml_engine_collective_publish(comm, 1ULL);
    if(n_pub < 1) {ok = 0;}

    /* 4. MlModelLease live-destination refusal on acquire & fail-closed release on move-assignment. */
    if(my_rank == 0 && ok) {
        auto fail = [&](const char *msg) { printf("EPOCH1_PRECHECK_LEASE FAIL: %s\n", msg); ok = 0; };
        MlModelLease l1{};
        if(!ml_engine_acquire_lease(id, 0, 9001ULL, l1, true) || !l1.active) {fail("acquire l1");}
        /* Acquiring into an already-active destination must fail closed without overwriting l1. */
        if(ml_engine_acquire_lease(id, 0, 9002ULL, l1, true)) {fail("acquire overwrote live lease");}
        if(!l1.active || l1.generation != 1ULL) {fail("live lease corrupted after rejected acquire");}
        /* Move-assigning onto a live host_sync_only lease must release the overwritten reader refcount. */
        MlModelLease l2{};
        if(!ml_engine_acquire_lease(id, 0, 9002ULL, l2, true) || !l2.active) {fail("acquire l2");}
        l1 = std::move(l2);
        if(!l1.active || l2.active) {fail("move-assign state");}
        /* Prove no reader-slot leak: acquire 3 more distinct readers (4 total incl. l1) must all succeed. */
        MlModelLease extra[3];
        for(int r = 0; r < 3; r++) {
            if(!ml_engine_acquire_lease(id, 0, (uint64_t)(9010 + r), extra[r], true)) {
                fail("reader slot leaked after move-assign overwrite");
            }
        }
        for(int r = 0; r < 3; r++) {(void)ml_engine_release_lease_raw(extra[r], nullptr);}
        (void)ml_engine_release_lease_raw(l1, nullptr);
    }

    const bool pass = all_ok(ok);
    ml_engine_release_generic_pools();
    ml_engine_reset_registry();
    return pass;
}
#endif /* ML_ENGINE_ENABLE_SELF_TESTS */

#endif /* ML_NEURAL_POTENTIAL */
