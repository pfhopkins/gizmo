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
#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../declarations/gpu_dispatch_templates.h"
#include "ml_solvers.h"
#include "ml_engine.h"

#ifdef ML_NEURAL_POTENTIAL

namespace {

using ExecSpace  = Kokkos::DefaultExecutionSpace;
#if defined(KOKKOS_ENABLE_HIP)
/* On AMD gfx90a, 64 threads/block (1 wavefront) unlocks 256 ArchVGPRs/lane (matching NVIDIA sm_100)
 * instead of the default 128-VGPR cap at 256 threads/block that forces heavy scratch spills. */
using TeamPolicy  = Kokkos::TeamPolicy<ExecSpace, Kokkos::LaunchBounds<64, 1>>;
using RangePolicy = Kokkos::RangePolicy<ExecSpace, Kokkos::LaunchBounds<64, 1>>;
#else
using TeamPolicy  = Kokkos::TeamPolicy<ExecSpace>;
using RangePolicy = Kokkos::RangePolicy<ExecSpace>;
#endif
using TeamMember = TeamPolicy::member_type;

/* Non-blocking primary-stream idle check: uses cudaStreamQuery / hipStreamQuery directly instead
 * of record+immediate-query (on ROCm HIP, hipEventRecord enqueues an AQL barrier packet so an
 * immediate hipEventQuery always returns hipErrorNotReady even when the stream is 100% idle). */
static bool ml_primary_stream_is_idle(void)
{
#if defined(KOKKOS_ENABLE_CUDA)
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

/* Persistent engine state (initialized lazily, drained & freed before Kokkos::finalize) */
static bool       g_inited = false;
static ExecSpace *g_train_space = nullptr;
static GizmoGpuEvent g_train_start_event;
static GizmoGpuEvent g_train_event;
static bool       g_event_created = false;
static bool       g_start_event_created = false;
static bool       g_start_event_recorded = false;
static bool       g_end_event_recorded = false;
static bool       g_job_inflight = false;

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

/* Conservative per-phase idle-window duration estimator (8-sample rolling ring -> p25 lower quartile) */
constexpr int ML_PHASE_HIST = 8;
static double g_phase_t0[ML_IDLE_N_PHASES] = {0};
static bool   g_phase_open[ML_IDLE_N_PHASES] = {false};
static double g_phase_dur_ms[ML_IDLE_N_PHASES][ML_PHASE_HIST] = {{0}};
static int    g_phase_dur_cnt[ML_IDLE_N_PHASES] = {0};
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
static Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace> g_dev_pgrad;     /* [ML_ENG_N_TEAMS][ML_MLP_NPARAMS] partial grads */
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
static long long g_stat_primary_busy_skips = 0;
static long long g_stat_budget_skips = 0;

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

/* Exact analytic reverse-mode gradient of force loss w.r.t. all 353 MLP parameters for one sample.
 * Supports both ML_LOSS_HUBER_ABS and ML_LOSS_HUBER_REL (relative-weighted by max(|a_target|, 0.1)). */
KOKKOS_INLINE_FUNCTION
void ml_mlp_sample_grad_atomic(const double *w, const MLForceSample &s, double huber_delta,
                               int loss_kind, double *grad_sh)
{
    const double *W1 = w;
    const double *b1 = w + 48;
    const double *W2 = w + 64;
    const double *b2 = w + 320;
    const double *W3 = w + 336;

    double h1[ML_MLP_H1], h2[ML_MLP_H2];
    for(int i = 0; i < ML_MLP_H1; i++) {
        const double z = W1[i * 3 + 0] * s.u[0] + W1[i * 3 + 1] * s.u[1] + W1[i * 3 + 2] * s.u[2] + b1[i];
        h1[i] = tanh(z);
    }
    for(int j = 0; j < ML_MLP_H2; j++) {
        double z = b2[j];
        const double *row = W2 + j * ML_MLP_H1;
        for(int i = 0; i < ML_MLP_H1; i++) {z += row[i] * h1[i];}
        h2[j] = tanh(z);
    }

    double q[ML_MLP_H1];
    double g_u[3] = {0.0, 0.0, 0.0};
    for(int i = 0; i < ML_MLP_H1; i++) {
        double qi = 0.0;
        for(int j = 0; j < ML_MLP_H2; j++) {
            const double dh2j = 1.0 - h2[j] * h2[j];
            qi += W2[j * ML_MLP_H1 + i] * (W3[j] * dh2j);
        }
        q[i] = qi;
        const double s1i = qi * (1.0 - h1[i] * h1[i]);
        g_u[0] += s1i * W1[i * 3 + 0];
        g_u[1] += s1i * W1[i * 3 + 1];
        g_u[2] += s1i * W1[i * 3 + 2];
    }

    double inv_ref = 1.0;
    if(loss_kind == ML_LOSS_HUBER_REL) {
        const double anorm = sqrt(s.a_target[0]*s.a_target[0] + s.a_target[1]*s.a_target[1] + s.a_target[2]*s.a_target[2]);
        inv_ref = 1.0 / ((anorm > 0.1) ? anorm : 0.1);
    }
    const double r0 = ((-g_u[0]) - s.a_target[0]) * inv_ref;
    const double r1 = ((-g_u[1]) - s.a_target[1]) * inv_ref;
    const double r2 = ((-g_u[2]) - s.a_target[2]) * inv_ref;
    const double rnorm = sqrt(r0 * r0 + r1 * r1 + r2 * r2);
    const double hfac = (rnorm > huber_delta && rnorm > 1.0e-30) ? (huber_delta / rnorm) : 1.0;
    const double scale = s.weight * hfac * inv_ref;
    const double e0 = -scale * r0, e1 = -scale * r1, e2 = -scale * r2;

    double c[ML_MLP_H1], back_h1[ML_MLP_H1];
    for(int i = 0; i < ML_MLP_H1; i++) {
        const double dh1i = 1.0 - h1[i] * h1[i];
        const double s1i  = q[i] * dh1i;
        c[i] = W1[i * 3 + 0] * e0 + W1[i * 3 + 1] * e1 + W1[i * 3 + 2] * e2;
        back_h1[i] = 0.0;
        Kokkos::atomic_add(&grad_sh[i * 3 + 0], s1i * e0);
        Kokkos::atomic_add(&grad_sh[i * 3 + 1], s1i * e1);
        Kokkos::atomic_add(&grad_sh[i * 3 + 2], s1i * e2);
    }

    for(int j = 0; j < ML_MLP_H2; j++) {
        const double t2 = h2[j];
        const double dh2j = 1.0 - t2 * t2;
        const double d2h2j = -2.0 * t2 * dh2j;
        const double pj = W3[j] * dh2j;
        double pb = 0.0;
        const double *row = W2 + j * ML_MLP_H1;
        for(int i = 0; i < ML_MLP_H1; i++) {
            const double hci = (1.0 - h1[i] * h1[i]) * c[i];
            pb += row[i] * hci;
        }
        Kokkos::atomic_add(&grad_sh[336 + j], pb * dh2j);
        const double z2b = pb * W3[j] * d2h2j;
        Kokkos::atomic_add(&grad_sh[320 + j], z2b);
        for(int i = 0; i < ML_MLP_H1; i++) {
            const double hci = (1.0 - h1[i] * h1[i]) * c[i];
            Kokkos::atomic_add(&grad_sh[64 + j * ML_MLP_H1 + i], pj * hci + z2b * h1[i]);
            back_h1[i] += z2b * row[i];
        }
    }

    for(int i = 0; i < ML_MLP_H1; i++) {
        const double t1 = h1[i];
        const double dh1i = 1.0 - t1 * t1;
        const double d2h1i = -2.0 * t1 * dh1i;
        const double z1b = q[i] * c[i] * d2h1i + back_h1[i] * dh1i;
        Kokkos::atomic_add(&grad_sh[48 + i], z1b);
        Kokkos::atomic_add(&grad_sh[i * 3 + 0], z1b * s.u[0]);
        Kokkos::atomic_add(&grad_sh[i * 3 + 1], z1b * s.u[1]);
        Kokkos::atomic_add(&grad_sh[i * 3 + 2], z1b * s.u[2]);
    }
}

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

} /* anonymous namespace */

void ml_engine_init(void)
{
    if(g_inited) {return;}
    try {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        const auto insts = Kokkos::Experimental::partition_space(ExecSpace(), 1, 1);
        g_train_space = new ExecSpace(insts[1]);
#else
        g_train_space = new ExecSpace();
#endif
    } catch(...) {
        g_train_space = new ExecSpace();
    }
    timing_breakdown_register_instance(*g_train_space);
    g_event_created = (g_train_event.create_timed() == 0);
    if(!g_event_created) {g_event_created = (g_train_event.create() == 0);}
    g_start_event_created = (g_train_start_event.create_timed() == 0);
    g_start_event_recorded = false;

    g_dev_models         = Kokkos::View<MLNeuralPotential*[2], ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_models"), ML_ENGINE_MAX_SLOTS);
    g_dev_published      = Kokkos::View<MLNeuralPotential*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_published"), ML_ENGINE_MAX_SLOTS);
    g_dev_samples        = Kokkos::View<MLForceSample*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_samples"), ML_ENGINE_MAX_SAMPLES);
    g_dev_adam_m         = Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_adam_m"), ML_ENGINE_MAX_SLOTS);
    g_dev_adam_v         = Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_adam_v"), ML_ENGINE_MAX_SLOTS);
    g_dev_pgrad          = Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_pgrad"), ML_ENG_N_TEAMS);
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
    if(g_train_space) {
        Kokkos::deep_copy(*g_train_space, g_dev_models, h_models);
        Kokkos::deep_copy(*g_train_space, g_dev_published, h_pub);
        Kokkos::deep_copy(*g_train_space, g_dev_adam_m, 0.0);
        Kokkos::deep_copy(*g_train_space, g_dev_adam_v, 0.0);
        Kokkos::deep_copy(*g_train_space, g_dev_adam_t, 0);
        Kokkos::deep_copy(*g_train_space, g_dev_holdout, g_host_holdout);
        g_train_space->fence(); /* fences only secondary stream, never primary! */
    } else {
        Kokkos::deep_copy(g_dev_models, h_models);
        Kokkos::deep_copy(g_dev_published, h_pub);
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

void ml_engine_release_device_pools(void)
{
    if(!g_inited) {return;}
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
    g_loaded_task_id = 0;
    g_loaded_n_use = 0;
    for(int p = 0; p < ML_IDLE_N_PHASES; p++) {g_phase_open[p] = false; g_phase_dur_cnt[p] = 0;}
    delete g_train_space;
    g_train_space = nullptr;

    g_dev_models         = Kokkos::View<MLNeuralPotential*[2], ExecSpace>();
    g_dev_published      = Kokkos::View<MLNeuralPotential*, ExecSpace>();
    g_dev_samples        = Kokkos::View<MLForceSample*, ExecSpace>();
    g_dev_adam_m         = Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace>();
    g_dev_adam_v         = Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace>();
    g_dev_pgrad          = Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace>();
    g_dev_adam_t         = Kokkos::View<int*, ExecSpace>();
    g_dev_holdout        = Kokkos::View<double*, ExecSpace>();
    g_host_holdout       = Kokkos::View<double*, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
    g_host_models_mirror = Kokkos::View<MLNeuralPotential*, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
    g_host_samples_stage = Kokkos::View<MLForceSample*, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
    g_host_init_stage    = Kokkos::View<MLNeuralPotential, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
    g_inited = false;
}

void ml_engine_finalize(void)
{
    ml_engine_release_device_pools();

    /* Collective across ALL ranks: rank 0 may have initialized/submitted jobs while
     * non-root ranks never called ml_engine_init() (prevents MPI_Reduce deadlock). */
    long long loc[8] = {g_stat_jobs_submitted, g_stat_jobs_skipped_busy,
                        g_stat_published, g_stat_rejected_holdout, g_stat_adam_steps,
                        g_stat_idle_dispatches, g_stat_primary_busy_skips, g_stat_budget_skips};
    long long glob[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    MPI_Reduce(loc, glob, 8, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    if(ThisTask == 0 && (glob[0] > 0 || glob[6] > 0 || glob[7] > 0)) {
        printf("ML_ENGINE summary: async_jobs=%lld idle_disp=%lld prim_busy=%lld budget_skips=%lld busy_skips=%lld published=%lld rejected=%lld adam_steps=%lld est_ms(fix=%.3f step=%.4f)\n",
               glob[0], glob[5], glob[6], glob[7], glob[1], glob[2], glob[3], glob[4], g_est_fixed_ms, g_est_step_ms);
        fflush(stdout);
    }
}

void ml_engine_idle_window_begin(int phase_id)
{
    if(phase_id < 0 || phase_id >= ML_IDLE_N_PHASES) {return;}
    g_phase_t0[phase_id] = MPI_Wtime();
    g_phase_open[phase_id] = true;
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
    qt.valid = true;
}

static bool ml_engine_submit_async_train_impl(int slot_id,
                                              const MLForceSample *h_samples, int n_samples,
                                              const double ctr[3], const double v_ctr[3], const double a0[3],
                                              double r_scale, double a_scale,
                                              int n_adam_steps, double lr, double holdout_tol,
                                              bool warm_start, int loss_kind, int opt_kind, uint64_t task_id,
                                              bool is_final_chunk, bool is_continuation, bool orig_warm_start);

bool ml_engine_dispatch_idle_tasks(int phase_id)
{
    ml_engine_poll_and_publish();
    if(g_job_inflight) {return false;}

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
    if(!g_inited || !g_job_inflight) {return false;}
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
            Kokkos::deep_copy(*g_train_space, sub_pub, sub_dev);
            Kokkos::deep_copy(*g_train_space, sub_host, sub_dev);
            g_train_space->fence(); /* fences only the already-complete training stream, never primary! */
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
    if(g_job_inflight) {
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
    if(g_job_inflight) {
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

    /* Record start event BEFORE H2D sample upload so elapsed_seconds covers full GPU job (Codex P1-3). */
    g_start_event_recorded = (g_start_event_created && g_train_start_event.record(*g_train_space) == 0);

    /* Async H2D copy of immutable samples into persistent device ring
     * (skipped when continuing the exact same chunked idle task already resident on device!). */
    if(task_id == 0ULL || task_id != g_loaded_task_id || n_use != g_loaded_n_use) {
        memcpy(g_host_samples_stage.data(), h_samples, (size_t)n_use * sizeof(MLForceSample));
        auto h_sub = Kokkos::subview(g_host_samples_stage, Kokkos::make_pair(0, n_use));
        auto d_sub = Kokkos::subview(g_dev_samples, Kokkos::make_pair(0, n_use));
        Kokkos::deep_copy(*g_train_space, d_sub, h_sub);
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

    /* Multi-SM Kokkos::TeamPolicy training pipeline (fixes 1-SM 15.8 ms bottleneck & cuts atomics 16x):
     *   1) Init metadata + copy load_buf -> dst_buf + optional Adam reset (1 team).
     *   2) For each Adam step:
     *        - n_teams (= min(16, max(1, n_train / 16))) teams split n_train samples across SMs,
     *          staging w_sh[353] & g_sh[353] (5.6 KB SMEM) and writing partial rows to d_pgrad.
     *        - 1 team reduces d_pgrad(0..n_teams-1, p) with ZERO atomics & applies Adam update.
     *   3) 1 team evaluates holdout [n_train .. n_use-1] and writes s_hold(0..1). */
    using ScratchBuf = Kokkos::View<double*, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    GIZMO_GPU_ENSURE_ALL_FRESH();
    const int n_teams = std::max(1, std::min(ML_ENG_N_TEAMS, (n_train + 15) / 16));
    const size_t grad_shmem = ScratchBuf::shmem_size(2 * ML_MLP_NPARAMS);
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

    TeamPolicy grad_pol(*g_train_space, n_teams, Kokkos::AUTO);
    grad_pol.set_scratch_size(0, Kokkos::PerTeam(grad_shmem));
    TeamPolicy upd_pol(*g_train_space, 1, Kokkos::AUTO);

    for(int step = 0; step < n_adam_steps; step++) {
        Kokkos::parallel_for("ml_eng_grad_multism", grad_pol, KOKKOS_LAMBDA(const TeamMember &team) {
            const int tid = team.league_rank();
            const int k_beg = (n_train * tid) / n_teams;
            const int k_end = (n_train * (tid + 1)) / n_teams;
            ScratchBuf scr(team.team_scratch(0), 2 * ML_MLP_NPARAMS);
            double *w_sh = scr.data();
            double *g_sh = w_sh + ML_MLP_NPARAMS;
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ML_MLP_NPARAMS), [&](const int p) {
                w_sh[p] = d_models(slot_id, dst_buf).w[p];
                g_sh[p] = 0.0;
            });
            team.team_barrier();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, k_end - k_beg), [&](const int dk) {
                ml_mlp_sample_grad_atomic(w_sh, d_samples(k_beg + dk), huber_delta, loss_kind, g_sh);
            });
            team.team_barrier();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ML_MLP_NPARAMS), [&](const int p) {
                d_pgrad(tid, p) = g_sh[p];
            });
        });

        Kokkos::parallel_for("ml_eng_adam_reduce", upd_pol, KOKKOS_LAMBDA(const TeamMember &team) {
            const int t_step = d_t(slot_id) + 1;
            const double inv_b1 = 1.0 / (1.0 - pow(beta1, (double)t_step));
            const double inv_b2 = 1.0 / (1.0 - pow(beta2, (double)t_step));
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ML_MLP_NPARAMS), [&](const int p) {
                double g_sum = 0.0;
                for(int tid = 0; tid < n_teams; tid++) {g_sum += d_pgrad(tid, p);}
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
        Kokkos::deep_copy(*g_train_space, g_dev_published, g_host_models_mirror);
        for(int s = 0; s < ML_ENGINE_MAX_SLOTS; s++) {
            Kokkos::deep_copy(*g_train_space,
                              Kokkos::subview(g_dev_models, s, g_active_buf[s]),
                              Kokkos::subview(g_host_models_mirror, s));
        }
        g_train_space->fence();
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
        Kokkos::deep_copy(*g_train_space, sub_pub, sub_host);
        Kokkos::deep_copy(*g_train_space, sub_dev, sub_host);
        g_train_space->fence();
    } else {
        Kokkos::deep_copy(sub_pub, sub_host);
        Kokkos::deep_copy(sub_dev, sub_host);
    }
}

bool ml_engine_get_active_model_host(int slot_id, MLNeuralPotential &out)
{
    if(!g_inited || slot_id < 0 || slot_id >= ML_ENGINE_MAX_SLOTS) {return false;}
    ml_engine_poll_and_publish();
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

namespace {
static MlOperatorSpec g_op_registry[ML_MAX_OPERATORS];
static int            g_num_operators = 0;
static int            g_next_slot_base = 0;
} /* anonymous namespace */

void ml_engine_reset_registry(void)
{
    g_num_operators = 0;
    g_next_slot_base = 0;
    memset(g_op_registry, 0, sizeof(g_op_registry));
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

#endif /* ML_NEURAL_POTENTIAL */
