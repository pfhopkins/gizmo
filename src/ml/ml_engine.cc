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

#if defined(ML_SHARED_FIELD_PATCHES) || defined(ML_SFP_SPARSE_POISSON) || defined(ML_DEEP_ORBIT) || defined(ML_NEURAL_POTENTIAL) || defined(ML_NBODY_ACCELERATION)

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

/* Bounded per-slot idle-GPU task queues (potential MLP + general vector MLP; dispatched by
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
struct MlQueuedVecTask
{
    bool valid = false;
    uint64_t task_id = 0;
    int    d_in = 3;
    int    d_out = 3;
    std::vector<MLVectorSample> samples;
    double x_mean[ML_VEC_MAX_IN] = {0};
    double x_scale[ML_VEC_MAX_IN] = {1,1,1,1,1,1,1,1};
    double y_mean[ML_VEC_MAX_OUT] = {0};
    double y_scale[ML_VEC_MAX_OUT] = {1,1,1,1};
    int    n_adam_steps = 60;
    int    steps_done = 0;
    int    age_dispatches = 0;
    double lr = 0.012;
    double holdout_tol = 0.25;
    int    loss_kind = ML_LOSS_HUBER_REL;
    int    opt_kind = ML_OPT_ADAM;
    double priority = 1.0;
    bool   warm_start = false;
    bool   orig_warm_start = false;
    bool   is_continuation = false;
};
struct MlQueuedHaloTask
{
    bool valid = false;
    uint64_t task_id = 0;
    std::vector<MLHaloSample> samples;
    int    n_fit = 0;
    int    n_hold = 0;
    double ctr[3] = {0,0,0};
    double a0[3] = {0,0,0};
    double r_min = 0.2;
    double r_max = 4.0;
    double tol_a_med = 0.03;
    double tol_a_p95 = 0.08;
    int    age_dispatches = 0;
    double priority = 2.0;
};
static MlQueuedTask     g_queued_tasks[ML_ENGINE_MAX_SLOTS];
static MlQueuedVecTask  g_queued_vec_tasks[ML_ENGINE_MAX_VEC_SLOTS];
static MlQueuedHaloTask g_queued_halo_tasks[ML_ENGINE_MAX_HALO_SLOTS];
static uint64_t     g_next_task_id = 1;
static uint64_t     g_loaded_task_id = 0;
static int          g_loaded_n_use = 0;
static uint64_t     g_loaded_vec_task_id = 0;
static int          g_loaded_vec_n_use = 0;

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
static int        g_pending_kind = ML_MODEL_POTENTIAL_MLP;
static int        g_pending_slot = -1;
static int        g_pending_buf  = 1;
static int        g_active_buf[ML_ENGINE_MAX_SLOTS] = {0};
static int        g_active_vec_buf[ML_ENGINE_MAX_VEC_SLOTS] = {0};
static int        g_active_halo_buf[ML_ENGINE_MAX_HALO_SLOTS] = {0};
static double     g_pending_holdout_tol = 0.25;
static double     g_pending_halo_tol_p95 = 0.08;
static int        g_pending_halo_nhold = 0;
static MLHaloSurrogate g_pending_halo_meta{};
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
static int        g_vec_cand_initialized[ML_ENGINE_MAX_VEC_SLOTS] = {0};
static int        g_vec_cand_buf[ML_ENGINE_MAX_VEC_SLOTS] = {0};
static int        g_vec_cand_opt_kind[ML_ENGINE_MAX_VEC_SLOTS] = {0};
static uint64_t   g_vec_cand_task_id[ML_ENGINE_MAX_VEC_SLOTS] = {0};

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

/* Lazy-allocated bounded pools for ML_MODEL_VECTOR_MLP (zero bytes on pure potential-only runs) */
static bool g_vec_pools_inited = false;
static Kokkos::View<MLVectorMLP*[2], ExecSpace>             g_dev_vec_models;
static Kokkos::View<MLVectorMLP*, ExecSpace>                g_dev_vec_published;
static Kokkos::View<MLVectorSample*, ExecSpace>             g_dev_vec_samples;
static Kokkos::View<double*[ML_VEC_MAX_PARAMS], ExecSpace>  g_dev_vec_adam_m;
static Kokkos::View<double*[ML_VEC_MAX_PARAMS], ExecSpace>  g_dev_vec_adam_v;
static Kokkos::View<double*[ML_VEC_MAX_PARAMS], ExecSpace>  g_dev_vec_pgrad;
static Kokkos::View<int*, ExecSpace>                        g_dev_vec_adam_t;
static Kokkos::View<MLVectorMLP*, GIZMO_KOKKOS_PINNED_HOST_SPACE>    g_host_vec_mirror;
static Kokkos::View<MLVectorSample*, GIZMO_KOKKOS_PINNED_HOST_SPACE> g_host_vec_samples_stage;
static Kokkos::View<MLVectorMLP, GIZMO_KOKKOS_PINNED_HOST_SPACE>     g_host_vec_init_stage;

/* Lazy-allocated bounded pools for ML_MODEL_HALO_SURROGATE (zero bytes unless halo tasks run) */
static bool g_halo_pools_inited = false;
static Kokkos::View<MLHaloSurrogate*, ExecSpace>  g_dev_halo_published;
static Kokkos::View<MLHaloSample*, ExecSpace>     g_dev_halo_samples;
static Kokkos::View<double*, ExecSpace>           g_dev_halo_A;
static Kokkos::View<double*, ExecSpace>           g_dev_halo_b;
static Kokkos::View<double*, ExecSpace>           g_dev_halo_y;
static Kokkos::View<double*, ExecSpace>           g_dev_halo_rot;
static Kokkos::View<double*, ExecSpace>           g_dev_halo_coef;
static Kokkos::View<int*, ExecSpace>              g_dev_halo_ok;
static Kokkos::View<double*, ExecSpace>           g_dev_halo_ha;
static Kokkos::View<double*, ExecSpace>           g_dev_halo_hp;
static Kokkos::View<MLHaloSurrogate, ExecSpace>   g_dev_halo_stage;
static Kokkos::View<MLHaloSurrogate*, GIZMO_KOKKOS_PINNED_HOST_SPACE> g_host_halo_mirror;
static Kokkos::View<MLHaloSurrogate, GIZMO_KOKKOS_PINNED_HOST_SPACE>  g_host_halo_stage;
static Kokkos::View<MLHaloSample*, GIZMO_KOKKOS_PINNED_HOST_SPACE>    g_host_halo_samples_stage;
static Kokkos::View<int*, GIZMO_KOKKOS_PINNED_HOST_SPACE>             g_host_halo_ok;
static Kokkos::View<double*, GIZMO_KOKKOS_PINNED_HOST_SPACE>          g_host_halo_coef;
static Kokkos::View<double*, GIZMO_KOKKOS_PINNED_HOST_SPACE>          g_host_halo_ha;
static Kokkos::View<double*, GIZMO_KOKKOS_PINNED_HOST_SPACE>          g_host_halo_hp;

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

/* Deterministic Xavier initialization of a D_in -> 16 -> 16 -> D_out tanh vector MLP */
static void ml_init_vec_weights_xavier(MLVectorMLP &m, int d_in, int d_out, uint64_t seed)
{
    auto next_u = [&seed]() -> double {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return ((double)(seed & 0xFFFFFFFFULL) / 4294967296.0) * 2.0 - 1.0;
    };
    memset(&m, 0, sizeof(MLVectorMLP));
    m.d_in  = std::max(1, std::min(d_in, ML_VEC_MAX_IN));
    m.d_out = std::max(1, std::min(d_out, ML_VEC_MAX_OUT));
    const double s1 = sqrt(6.0 / (double)(m.d_in + ML_VEC_H));
    const double s2 = sqrt(6.0 / (double)(ML_VEC_H + ML_VEC_H));
    const double s3 = sqrt(6.0 / (double)(ML_VEC_H + m.d_out));
    double *W1 = m.w;
    double *W2 = m.w + (ML_VEC_H * ML_VEC_MAX_IN) + ML_VEC_H;
    double *W3 = W2 + (ML_VEC_H * ML_VEC_H) + ML_VEC_H;
    for(int i = 0; i < ML_VEC_H; i++)
        for(int d = 0; d < m.d_in; d++)
            W1[i * ML_VEC_MAX_IN + d] = s1 * next_u();
    for(int j = 0; j < ML_VEC_H * ML_VEC_H; j++) W2[j] = s2 * next_u();
    for(int k = 0; k < m.d_out; k++)
        for(int j = 0; j < ML_VEC_H; j++)
            W3[k * ML_VEC_H + j] = s3 * next_u();
    for(int d = 0; d < ML_VEC_MAX_IN; d++) {m.x_scale[d] = 1.0;}
    for(int k = 0; k < ML_VEC_MAX_OUT; k++) {m.y_scale[k] = 1.0;}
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

/* Exact analytic reverse-mode gradient for general D_in -> 16 -> 16 -> D_out MLVectorMLP.
 * Per-thread locals: h1[16], h2[16], back_h1[16], r[4], e[4] (~56 doubles); team scratch is
 * 2 * ML_VEC_MAX_PARAMS doubles (7,744 B). Verify register pressure via CUDA/HIP compiler reports. */
KOKKOS_INLINE_FUNCTION
void ml_vec_sample_grad_atomic(const double *w, int d_in, int d_out,
                               const MLVectorSample &s, double huber_delta,
                               int loss_kind, double *grad_sh)
{
    const int off_b1 = ML_VEC_H * ML_VEC_MAX_IN;
    const int off_W2 = off_b1 + ML_VEC_H;
    const int off_b2 = off_W2 + ML_VEC_H * ML_VEC_H;
    const int off_W3 = off_b2 + ML_VEC_H;
    const int off_b3 = off_W3 + ML_VEC_MAX_OUT * ML_VEC_H;

    const double *W1 = w;
    const double *b1 = w + off_b1;
    const double *W2 = w + off_W2;
    const double *b2 = w + off_b2;
    const double *W3 = w + off_W3;
    const double *b3 = w + off_b3;

    double h1[ML_VEC_H], h2[ML_VEC_H];
    for(int i = 0; i < ML_VEC_H; i++) {
        double z = b1[i];
        const double *row = W1 + i * ML_VEC_MAX_IN;
        for(int d = 0; d < d_in; d++) {z += row[d] * s.x[d];}
        h1[i] = tanh(z);
    }
    for(int j = 0; j < ML_VEC_H; j++) {
        double z = b2[j];
        const double *row = W2 + j * ML_VEC_H;
        for(int i = 0; i < ML_VEC_H; i++) {z += row[i] * h1[i];}
        h2[j] = tanh(z);
    }
    double r[ML_VEC_MAX_OUT];
    double ynorm2 = 0.0;
    for(int k = 0; k < d_out; k++) {
        double out = b3[k];
        const double *row = W3 + k * ML_VEC_H;
        for(int j = 0; j < ML_VEC_H; j++) {out += row[j] * h2[j];}
        r[k] = out - s.y[k];
        ynorm2 += s.y[k] * s.y[k];
    }
    double inv_ref = 1.0;
    if(loss_kind == ML_LOSS_HUBER_REL) {
        const double yn = sqrt(ynorm2);
        inv_ref = 1.0 / ((yn > 0.1) ? yn : 0.1);
    }
    double rnorm2 = 0.0;
    for(int k = 0; k < d_out; k++) {r[k] *= inv_ref; rnorm2 += r[k] * r[k];}
    const double rnorm = sqrt(rnorm2);
    const double hfac = (rnorm > huber_delta && rnorm > 1.0e-30) ? (huber_delta / rnorm) : 1.0;
    const double scale = s.weight * hfac * inv_ref;

    double e[ML_VEC_MAX_OUT];
    for(int k = 0; k < d_out; k++) {
        e[k] = scale * r[k];
        Kokkos::atomic_add(&grad_sh[off_b3 + k], e[k]);
        for(int j = 0; j < ML_VEC_H; j++) {
            Kokkos::atomic_add(&grad_sh[off_W3 + k * ML_VEC_H + j], e[k] * h2[j]);
        }
    }
    double back_h1[ML_VEC_H];
    for(int i = 0; i < ML_VEC_H; i++) {back_h1[i] = 0.0;}
    for(int j = 0; j < ML_VEC_H; j++) {
        double gj = 0.0;
        for(int k = 0; k < d_out; k++) {gj += e[k] * W3[k * ML_VEC_H + j];}
        const double dz2 = gj * (1.0 - h2[j] * h2[j]);
        Kokkos::atomic_add(&grad_sh[off_b2 + j], dz2);
        const double *row = W2 + j * ML_VEC_H;
        for(int i = 0; i < ML_VEC_H; i++) {
            Kokkos::atomic_add(&grad_sh[off_W2 + j * ML_VEC_H + i], dz2 * h1[i]);
            back_h1[i] += dz2 * row[i];
        }
    }
    for(int i = 0; i < ML_VEC_H; i++) {
        const double dz1 = back_h1[i] * (1.0 - h1[i] * h1[i]);
        Kokkos::atomic_add(&grad_sh[off_b1 + i], dz1);
        for(int d = 0; d < d_in; d++) {
            Kokkos::atomic_add(&grad_sh[i * ML_VEC_MAX_IN + d], dz1 * s.x[d]);
        }
    }
}

static void ml_engine_init_vec_pools(void)
{
    if(g_vec_pools_inited) {return;}
    g_dev_vec_models         = Kokkos::View<MLVectorMLP*[2], ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_vec_models"), ML_ENGINE_MAX_VEC_SLOTS);
    g_dev_vec_published      = Kokkos::View<MLVectorMLP*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_vec_published"), ML_ENGINE_MAX_VEC_SLOTS);
    g_dev_vec_samples        = Kokkos::View<MLVectorSample*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_vec_samples"), ML_ENGINE_MAX_SAMPLES);
    g_dev_vec_adam_m         = Kokkos::View<double*[ML_VEC_MAX_PARAMS], ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_vec_adam_m"), ML_ENGINE_MAX_VEC_SLOTS);
    g_dev_vec_adam_v         = Kokkos::View<double*[ML_VEC_MAX_PARAMS], ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_vec_adam_v"), ML_ENGINE_MAX_VEC_SLOTS);
    g_dev_vec_pgrad          = Kokkos::View<double*[ML_VEC_MAX_PARAMS], ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_vec_pgrad"), ML_ENG_N_TEAMS);
    g_dev_vec_adam_t         = Kokkos::View<int*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_vec_adam_t"), ML_ENGINE_MAX_VEC_SLOTS);
    g_host_vec_mirror        = Kokkos::View<MLVectorMLP*, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_eng_vec_mirror", ML_ENGINE_MAX_VEC_SLOTS);
    g_host_vec_samples_stage = Kokkos::View<MLVectorSample*, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_eng_vec_samples_stage", ML_ENGINE_MAX_SAMPLES);
    g_host_vec_init_stage    = Kokkos::View<MLVectorMLP, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_eng_vec_init_stage");

    auto h_vm  = Kokkos::create_mirror_view(g_dev_vec_models);
    auto h_vp  = Kokkos::create_mirror_view(g_dev_vec_published);
    for(int s = 0; s < ML_ENGINE_MAX_VEC_SLOTS; s++) {
        ml_init_vec_weights_xavier(h_vm(s, 0), 3, 3, 0x517CC1B727220A95ULL + (uint64_t)s * 99991ULL);
        h_vm(s, 1) = h_vm(s, 0);
        h_vp(s) = h_vm(s, 0);
        g_host_vec_mirror(s) = h_vm(s, 0);
        g_active_vec_buf[s] = 0;
        g_vec_cand_initialized[s] = 0;
        g_vec_cand_buf[s] = 1;
        g_vec_cand_task_id[s] = 0;
    }
    if(g_train_space) {
        Kokkos::deep_copy(*g_train_space, g_dev_vec_models, h_vm);
        Kokkos::deep_copy(*g_train_space, g_dev_vec_published, h_vp);
        Kokkos::deep_copy(*g_train_space, g_dev_vec_adam_m, 0.0);
        Kokkos::deep_copy(*g_train_space, g_dev_vec_adam_v, 0.0);
        Kokkos::deep_copy(*g_train_space, g_dev_vec_adam_t, 0);
        g_train_space->fence(); /* h_vm/h_vp are stack-local host mirrors; fence only *g_train_space */
    } else {
        Kokkos::deep_copy(g_dev_vec_models, h_vm);
        Kokkos::deep_copy(g_dev_vec_published, h_vp);
        Kokkos::deep_copy(g_dev_vec_adam_m, 0.0);
        Kokkos::deep_copy(g_dev_vec_adam_v, 0.0);
        Kokkos::deep_copy(g_dev_vec_adam_t, 0);
    }
    g_vec_pools_inited = true;
}

static void ml_engine_init_halo_pools(void)
{
    if(g_halo_pools_inited) {return;}
    g_dev_halo_published      = Kokkos::View<MLHaloSurrogate*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_halo_pub"), ML_ENGINE_MAX_HALO_SLOTS);
    g_dev_halo_samples        = Kokkos::View<MLHaloSample*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_halo_samps"), ML_ENGINE_MAX_SAMPLES);
    g_dev_halo_A              = Kokkos::View<double*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_halo_A"), ML_HALO_N_PARAM * ML_HALO_N_PARAM);
    g_dev_halo_b              = Kokkos::View<double*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_halo_b"), ML_HALO_N_PARAM);
    g_dev_halo_y              = Kokkos::View<double*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_halo_y"), ML_HALO_N_PARAM);
    g_dev_halo_rot            = Kokkos::View<double*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_halo_rot"), 4);
    g_dev_halo_coef           = Kokkos::View<double*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_halo_coef"), ML_HALO_N_PARAM);
    g_dev_halo_ok             = Kokkos::View<int*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_halo_ok"), 2);
    g_dev_halo_ha             = Kokkos::View<double*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_halo_ha"), ML_ENGINE_MAX_SAMPLES);
    g_dev_halo_hp             = Kokkos::View<double*, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_halo_hp"), ML_ENGINE_MAX_SAMPLES);
    g_dev_halo_stage          = Kokkos::View<MLHaloSurrogate, ExecSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_eng_halo_stage"));
    g_host_halo_mirror        = Kokkos::View<MLHaloSurrogate*, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_eng_halo_mirror", ML_ENGINE_MAX_HALO_SLOTS);
    g_host_halo_stage         = Kokkos::View<MLHaloSurrogate, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_eng_halo_stage_h");
    g_host_halo_samples_stage = Kokkos::View<MLHaloSample*, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_eng_halo_samps_h", ML_ENGINE_MAX_SAMPLES);
    g_host_halo_ok            = Kokkos::View<int*, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_eng_halo_ok_h", 2);
    g_host_halo_coef          = Kokkos::View<double*, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_eng_halo_coef_h", ML_HALO_N_PARAM);
    g_host_halo_ha            = Kokkos::View<double*, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_eng_halo_ha_h", ML_ENGINE_MAX_SAMPLES);
    g_host_halo_hp            = Kokkos::View<double*, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_eng_halo_hp_h", ML_ENGINE_MAX_SAMPLES);
    for(int s = 0; s < ML_ENGINE_MAX_HALO_SLOTS; s++) {
        MLHaloSurrogate empty{};
        g_host_halo_mirror(s) = empty;
        g_active_halo_buf[s] = 0;
    }
    if(g_train_space) {
        Kokkos::deep_copy(*g_train_space, g_dev_halo_published, g_host_halo_mirror);
        g_train_space->fence();
    } else {
        Kokkos::deep_copy(g_dev_halo_published, g_host_halo_mirror);
    }
    g_halo_pools_inited = true;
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
    if(g_train_space) {g_train_space->fence();}
    if(g_event_created) {g_train_event.destroy(); g_event_created = false;}
    if(g_start_event_created) {g_train_start_event.destroy(); g_start_event_created = false;}
    g_start_event_recorded = false;
    g_end_event_recorded = false;
    for(int s = 0; s < ML_ENGINE_MAX_SLOTS; s++) {g_queued_tasks[s].valid = false; g_queued_tasks[s].task_id = 0; g_queued_tasks[s].samples.clear();}
    for(int s = 0; s < ML_ENGINE_MAX_VEC_SLOTS; s++) {g_queued_vec_tasks[s].valid = false; g_queued_vec_tasks[s].task_id = 0; g_queued_vec_tasks[s].samples.clear();}
    for(int s = 0; s < ML_ENGINE_MAX_HALO_SLOTS; s++) {g_queued_halo_tasks[s].valid = false; g_queued_halo_tasks[s].task_id = 0; g_queued_halo_tasks[s].samples.clear();}
    g_loaded_task_id = 0;
    g_loaded_n_use = 0;
    g_loaded_vec_task_id = 0;
    g_loaded_vec_n_use = 0;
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
    if(g_vec_pools_inited) {
        g_dev_vec_models         = Kokkos::View<MLVectorMLP*[2], ExecSpace>();
        g_dev_vec_published      = Kokkos::View<MLVectorMLP*, ExecSpace>();
        g_dev_vec_samples        = Kokkos::View<MLVectorSample*, ExecSpace>();
        g_dev_vec_adam_m         = Kokkos::View<double*[ML_VEC_MAX_PARAMS], ExecSpace>();
        g_dev_vec_adam_v         = Kokkos::View<double*[ML_VEC_MAX_PARAMS], ExecSpace>();
        g_dev_vec_pgrad          = Kokkos::View<double*[ML_VEC_MAX_PARAMS], ExecSpace>();
        g_dev_vec_adam_t         = Kokkos::View<int*, ExecSpace>();
        g_host_vec_mirror        = Kokkos::View<MLVectorMLP*, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
        g_host_vec_samples_stage = Kokkos::View<MLVectorSample*, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
        g_host_vec_init_stage    = Kokkos::View<MLVectorMLP, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
        g_vec_pools_inited = false;
    }
    if(g_halo_pools_inited) {
        g_dev_halo_published      = Kokkos::View<MLHaloSurrogate*, ExecSpace>();
        g_dev_halo_samples        = Kokkos::View<MLHaloSample*, ExecSpace>();
        g_dev_halo_A              = Kokkos::View<double*, ExecSpace>();
        g_dev_halo_b              = Kokkos::View<double*, ExecSpace>();
        g_dev_halo_y              = Kokkos::View<double*, ExecSpace>();
        g_dev_halo_rot            = Kokkos::View<double*, ExecSpace>();
        g_dev_halo_coef           = Kokkos::View<double*, ExecSpace>();
        g_dev_halo_ok             = Kokkos::View<int*, ExecSpace>();
        g_dev_halo_ha             = Kokkos::View<double*, ExecSpace>();
        g_dev_halo_hp             = Kokkos::View<double*, ExecSpace>();
        g_dev_halo_stage          = Kokkos::View<MLHaloSurrogate, ExecSpace>();
        g_host_halo_mirror        = Kokkos::View<MLHaloSurrogate*, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
        g_host_halo_stage         = Kokkos::View<MLHaloSurrogate, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
        g_host_halo_samples_stage = Kokkos::View<MLHaloSample*, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
        g_host_halo_ok            = Kokkos::View<int*, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
        g_host_halo_coef          = Kokkos::View<double*, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
        g_host_halo_ha            = Kokkos::View<double*, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
        g_host_halo_hp            = Kokkos::View<double*, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
        g_halo_pools_inited = false;
    }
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

void ml_engine_enqueue_vector_task(int vec_slot, int d_in, int d_out,
                                   const MLVectorSample *h_samples, int n_samples,
                                   const double x_mean[ML_VEC_MAX_IN], const double x_scale[ML_VEC_MAX_IN],
                                   const double y_mean[ML_VEC_MAX_OUT], const double y_scale[ML_VEC_MAX_OUT],
                                   int n_adam_steps, double lr, double holdout_tol,
                                   bool warm_start, int loss_kind, double priority, int opt_kind)
{
    if(vec_slot < 0 || vec_slot >= ML_ENGINE_MAX_VEC_SLOTS || !h_samples || n_samples < 16 || n_adam_steps <= 0) {return;}
    if(d_in < 1 || d_in > ML_VEC_MAX_IN || d_out < 1 || d_out > ML_VEC_MAX_OUT) {return;}
    const int n_use = std::min(n_samples, ML_ENGINE_MAX_SAMPLES);
    MlQueuedVecTask &qt = g_queued_vec_tasks[vec_slot];
    const int preserved_age = qt.valid ? qt.age_dispatches : 0;
    qt.d_in = d_in;
    qt.d_out = d_out;
    qt.samples.assign(h_samples, h_samples + n_use);
    for(int d = 0; d < ML_VEC_MAX_IN; d++) {qt.x_mean[d] = x_mean ? x_mean[d] : 0.0; qt.x_scale[d] = (x_scale && x_scale[d] > 1.0e-30) ? x_scale[d] : 1.0;}
    for(int k = 0; k < ML_VEC_MAX_OUT; k++) {qt.y_mean[k] = y_mean ? y_mean[k] : 0.0; qt.y_scale[k] = (y_scale && y_scale[k] > 1.0e-30) ? y_scale[k] : 1.0;}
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

void ml_engine_enqueue_halo_task(int halo_slot,
                                 const MLHaloSample *h_samples, int n_fit, int n_hold,
                                 const double ctr[3], const double a0[3],
                                 double r_min, double r_max,
                                 double tol_a_med, double tol_a_p95,
                                 double priority)
{
    if(halo_slot < 0 || halo_slot >= ML_ENGINE_MAX_HALO_SLOTS || !h_samples || n_fit < 32 || n_hold < 8) {return;}
    if(!(r_min > 1.0e-30) || !(r_max > r_min * 1.05)) {return;}
    /* Fail closed on over-capacity input instead of silently truncating holdout samples (Codex P0-1). */
    if(n_fit > ML_ENGINE_MAX_SAMPLES - n_hold) {return;}
    const int n_tot = n_fit + n_hold;
    MlQueuedHaloTask &qt = g_queued_halo_tasks[halo_slot];
    const int preserved_age = qt.valid ? qt.age_dispatches : 0;
    qt.samples.assign(h_samples, h_samples + n_tot);
    qt.n_fit = n_fit;
    qt.n_hold = n_hold;
    for(int d = 0; d < 3; d++) {qt.ctr[d] = ctr ? ctr[d] : 0.0; qt.a0[d] = a0 ? a0[d] : 0.0;}
    qt.r_min = r_min;
    qt.r_max = r_max;
    qt.tol_a_med = tol_a_med;
    qt.tol_a_p95 = tol_a_p95;
    qt.age_dispatches = preserved_age;
    qt.priority = (std::isfinite(priority) && priority > 0.0) ? priority : 2.0;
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

static bool ml_engine_submit_async_vector_impl(int vec_slot, int d_in, int d_out,
                                               const MLVectorSample *h_samples, int n_samples,
                                               const double x_mean[ML_VEC_MAX_IN], const double x_scale[ML_VEC_MAX_IN],
                                               const double y_mean[ML_VEC_MAX_OUT], const double y_scale[ML_VEC_MAX_OUT],
                                               int n_adam_steps, double lr, double holdout_tol,
                                               bool warm_start, int loss_kind, int opt_kind, uint64_t task_id,
                                               bool is_final_chunk, bool is_continuation, bool orig_warm_start);

static bool ml_engine_submit_async_halo_impl(int halo_slot,
                                             const MLHaloSample *h_samples, int n_fit, int n_hold,
                                             const double ctr[3], const double a0[3],
                                             double r_min, double r_max,
                                             double tol_a_med, double tol_a_p95, uint64_t task_id);

bool ml_engine_dispatch_idle_tasks(int phase_id)
{
    ml_engine_poll_and_publish();
    if(g_job_inflight) {return false;}

    /* Priority + aging selection across ALL queued tasks with per-family admission budgeting
     * (Codex P1-1): estimate each task's minimum cost (whole fit for halo, four steps for MLP)
     * and pick the highest-scoring task that FITS the phase's conservative p25 duration budget. */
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

    int pick_kind = -1;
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
        if(sc > best_score) {best_score = sc; pick_kind = ML_MODEL_POTENTIAL_MLP; pick_slot = s; budget_cap = cap;}
    }
    for(int s = 0; s < ML_ENGINE_MAX_VEC_SLOTS; s++) {
        if(!g_queued_vec_tasks[s].valid) {continue;}
        any_queued = true;
        const MlQueuedVecTask &qt = g_queued_vec_tasks[s];
        const double eff_step_ms = g_est_step_ms * 1.35 * std::max(1.0, (double)qt.samples.size() / 1024.0);
        const double fit_steps = has_dur_budget ? floor(avail_ms / eff_step_ms) : phase_cap;
        if(fit_steps < min_chunk) {continue;}
        const int cap = has_dur_budget ? (int)std::min((double)phase_cap, fit_steps)
                      : (is_cold_phase ? std::min(phase_cap, cold_cap) : phase_cap);
        const double sc = qt.priority * (1.0 + 0.1 * (double)qt.age_dispatches) / (1.0 + 0.05 * (double)qt.steps_done);
        if(sc > best_score) {best_score = sc; pick_kind = ML_MODEL_VECTOR_MLP; pick_slot = s; budget_cap = cap;}
    }
    for(int s = 0; s < ML_ENGINE_MAX_HALO_SLOTS; s++) {
        if(!g_queued_halo_tasks[s].valid) {continue;}
        any_queued = true;
        const MlQueuedHaloTask &qt = g_queued_halo_tasks[s];
        /* Whole-fit estimate for 90x90 assembly + Cholesky + holdout (not 1 MLP step!) */
        const double halo_fit_ms = 0.35 + 0.004 * (double)(qt.n_fit + qt.n_hold);
        if(has_dur_budget && avail_ms < halo_fit_ms) {continue;}
        const double sc = qt.priority * (1.0 + 0.1 * (double)qt.age_dispatches);
        if(sc > best_score) {best_score = sc; pick_kind = ML_MODEL_HALO_SURROGATE; pick_slot = s; budget_cap = 1;}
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

    bool ok = false;
    if(pick_kind == ML_MODEL_POTENTIAL_MLP) {
        MlQueuedTask &qt = g_queued_tasks[pick_slot];
        const int run_steps = std::min(qt.n_adam_steps, budget_cap);
        const int rem_steps = qt.n_adam_steps - run_steps;
        ok = ml_engine_submit_async_train_impl(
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
        }
    } else if(pick_kind == ML_MODEL_VECTOR_MLP) {
        MlQueuedVecTask &qt = g_queued_vec_tasks[pick_slot];
        const int run_steps = std::min(qt.n_adam_steps, budget_cap);
        const int rem_steps = qt.n_adam_steps - run_steps;
        ok = ml_engine_submit_async_vector_impl(
            pick_slot, qt.d_in, qt.d_out, qt.samples.data(), (int)qt.samples.size(),
            qt.x_mean, qt.x_scale, qt.y_mean, qt.y_scale,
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
        }
    } else {
        MlQueuedHaloTask &qt = g_queued_halo_tasks[pick_slot];
        ok = ml_engine_submit_async_halo_impl(
            pick_slot, qt.samples.data(), qt.n_fit, qt.n_hold,
            qt.ctr, qt.a0, qt.r_min, qt.r_max, qt.tol_a_med, qt.tol_a_p95, qt.task_id);
        /* The idle engine either started the whole fit or rejected its inputs. */
        qt.age_dispatches = 0;
        qt.valid = false;
    }
    if(ok) {
        g_stat_idle_dispatches++;
        /* Age all waiting tasks across all 3 model families so no lower-priority task can starve */
        for(int s = 0; s < ML_ENGINE_MAX_SLOTS; s++) {
            if(g_queued_tasks[s].valid && !(pick_kind == ML_MODEL_POTENTIAL_MLP && s == pick_slot)) {
                g_queued_tasks[s].age_dispatches++;
            }
        }
        for(int s = 0; s < ML_ENGINE_MAX_VEC_SLOTS; s++) {
            if(g_queued_vec_tasks[s].valid && !(pick_kind == ML_MODEL_VECTOR_MLP && s == pick_slot)) {
                g_queued_vec_tasks[s].age_dispatches++;
            }
        }
        for(int s = 0; s < ML_ENGINE_MAX_HALO_SLOTS; s++) {
            if(g_queued_halo_tasks[s].valid && !(pick_kind == ML_MODEL_HALO_SURROGATE && s == pick_slot)) {
                g_queued_halo_tasks[s].age_dispatches++;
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
       g_pending_kind != ML_MODEL_HALO_SURROGATE && g_pending_n_steps >= 4) {
        g_pending_cost_recorded = true;
        const double elapsed_sec = GizmoGpuEvent::elapsed_seconds(g_train_start_event, g_train_event);
        if(elapsed_sec > 0.0) {
            const double dt_ms = elapsed_sec * 1000.0;
            const double kind_mult  = (g_pending_kind == ML_MODEL_VECTOR_MLP) ? 1.35 : 1.0;
            const double batch_mult = std::max(1.0, (double)g_pending_nsamp / 1024.0);
            const double eff_steps  = (double)g_pending_n_steps * kind_mult * batch_mult;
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
    /* Avoid cross-stream WAR hazard (Codex P0-2 / P1-5): fail closed if primary-stream event
     * cannot be created/recorded, or if primary stream is still busy; defer publish without blocking. */
    const bool might_publish = (g_pending_kind == ML_MODEL_HALO_SURROGATE)
                             ? (g_halo_pools_inited && g_host_halo_ok(0) != 0 && g_host_halo_ok(1) == 0)
                             : (g_pending_final_chunk && g_host_holdout(1) > 0.5);
    if(might_publish && !ml_primary_stream_is_idle()) {
        g_job_completed_sync = true; /* training already finished; retry publish next poll */
        return false;
    }
#endif
    g_job_inflight = false;
    g_job_completed_sync = false;
    g_start_event_recorded = false;
    g_end_event_recorded = false;
    const int kind = g_pending_kind;
    const int slot = g_pending_slot;
    const int dst_buf = g_pending_buf;
    const bool final_chunk = g_pending_final_chunk;
    g_pending_slot = -1;

    if(kind == ML_MODEL_HALO_SURROGATE) {
        if(slot < 0 || slot >= ML_ENGINE_MAX_HALO_SLOTS || !g_halo_pools_inited) {
            g_stat_rejected_holdout++;
            return false;
        }
        const int n_hold = g_pending_halo_nhold;
        if(g_host_halo_ok(0) == 0 || g_host_halo_ok(1) != 0 || n_hold < 8) {
            g_stat_rejected_holdout++;
            return false;
        }
        std::vector<double> ha(g_host_halo_ha.data(), g_host_halo_ha.data() + n_hold);
        std::vector<double> hp(g_host_halo_hp.data(), g_host_halo_hp.data() + n_hold);
        std::sort(ha.begin(), ha.end());
        std::sort(hp.begin(), hp.end());
        const double a_med = ha[n_hold / 2];
        const double a_p95 = ha[std::min(n_hold - 1, (int)(0.95 * (double)n_hold))];
        const double p_med = hp[n_hold / 2];
        const bool passed = std::isfinite(a_med) && std::isfinite(a_p95) && std::isfinite(p_med)
                         && (a_med <= g_pending_holdout_tol) && (a_p95 <= g_pending_halo_tol_p95);
        if(passed) {
            MLHaloSurrogate pub = g_pending_halo_meta;
            memcpy(pub.c, g_host_halo_coef.data(), (size_t)ML_HALO_N_PARAM * sizeof(double));
            pub.holdout_a_med = a_med;
            pub.holdout_a_p95 = a_p95;
            pub.holdout_phi_med = p_med;
            pub.valid = 1;
            pub.generation = g_host_halo_mirror(slot).generation + 1;
            g_host_halo_mirror(slot) = pub;
            auto sub_host = Kokkos::subview(g_host_halo_mirror, slot);
            auto sub_pub  = Kokkos::subview(g_dev_halo_published, slot);
            if(g_train_space) {
                Kokkos::deep_copy(*g_train_space, sub_pub, sub_host);
                g_train_space->fence();
            } else {
                Kokkos::deep_copy(sub_pub, sub_host);
            }
            g_stat_published++;
            return true;
        }
        g_stat_rejected_holdout++;
        return false;
    }

    if(kind == ML_MODEL_VECTOR_MLP) {
        if(!final_chunk) {
            const bool finite_inter = std::isfinite(g_host_holdout(0));
            if(slot >= 0 && slot < ML_ENGINE_MAX_VEC_SLOTS && finite_inter) {
                g_vec_cand_initialized[slot] = 1;
                g_vec_cand_buf[slot] = dst_buf;
                g_vec_cand_opt_kind[slot] = g_pending_opt_kind;
                g_vec_cand_task_id[slot] = g_pending_task_id;
            } else if(slot >= 0 && slot < ML_ENGINE_MAX_VEC_SLOTS) {
                g_vec_cand_initialized[slot] = 0;
                g_vec_cand_task_id[slot] = 0;
                if(g_queued_vec_tasks[slot].valid && g_queued_vec_tasks[slot].task_id == g_pending_task_id) {
                    g_queued_vec_tasks[slot].valid = false;
                    g_queued_vec_tasks[slot].is_continuation = false;
                }
            }
            return false;
        }
        const double hold_err = g_host_holdout(0);
        const bool finite_err = std::isfinite(hold_err);
        if(slot >= 0 && slot < ML_ENGINE_MAX_VEC_SLOTS && finite_err) {
            g_vec_cand_initialized[slot] = 1;
            g_vec_cand_buf[slot] = dst_buf;
            g_vec_cand_opt_kind[slot] = g_pending_opt_kind;
            g_vec_cand_task_id[slot] = g_pending_task_id;
        } else if(slot >= 0 && slot < ML_ENGINE_MAX_VEC_SLOTS) {
            g_vec_cand_initialized[slot] = 0;
            g_vec_cand_task_id[slot] = 0;
        }
        const bool passed = (g_host_holdout(1) > 0.5 && finite_err && hold_err <= g_pending_holdout_tol);
        if(passed && slot >= 0 && slot < ML_ENGINE_MAX_VEC_SLOTS && g_vec_pools_inited) {
            g_active_vec_buf[slot] = dst_buf;
            auto sub_dev  = Kokkos::subview(g_dev_vec_models, slot, dst_buf);
            auto sub_pub  = Kokkos::subview(g_dev_vec_published, slot);
            auto sub_host = Kokkos::subview(g_host_vec_mirror, slot);
            if(g_train_space) {
                Kokkos::deep_copy(*g_train_space, sub_pub, sub_dev);
                Kokkos::deep_copy(*g_train_space, sub_host, sub_dev);
                g_train_space->fence();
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
    g_pending_kind = ML_MODEL_POTENTIAL_MLP;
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

bool ml_engine_submit_async_vector_train(int vec_slot, int d_in, int d_out,
                                         const MLVectorSample *h_samples, int n_samples,
                                         const double x_mean[ML_VEC_MAX_IN], const double x_scale[ML_VEC_MAX_IN],
                                         const double y_mean[ML_VEC_MAX_OUT], const double y_scale[ML_VEC_MAX_OUT],
                                         int n_adam_steps, double lr, double holdout_tol,
                                         bool warm_start, int loss_kind, int opt_kind)
{
    /* Validate inputs & confirm engine is not busy BEFORE superseding any queued continuation (Codex P1-4). */
    if(vec_slot < 0 || vec_slot >= ML_ENGINE_MAX_VEC_SLOTS || !h_samples || n_samples < 16 || n_adam_steps <= 0) {return false;}
    if(d_in < 1 || d_in > ML_VEC_MAX_IN || d_out < 1 || d_out > ML_VEC_MAX_OUT) {return false;}
    if(!g_inited) {ml_engine_init();}
    ml_engine_poll_and_publish();
    if(g_job_inflight) {
        g_stat_jobs_skipped_busy++;
        return false;
    }
    if(g_queued_vec_tasks[vec_slot].valid) {
        if(g_queued_vec_tasks[vec_slot].is_continuation &&
           g_vec_cand_task_id[vec_slot] == g_queued_vec_tasks[vec_slot].task_id) {
            g_vec_cand_initialized[vec_slot] = 0;
            g_vec_cand_task_id[vec_slot] = 0;
        }
        g_queued_vec_tasks[vec_slot].valid = false;
        g_queued_vec_tasks[vec_slot].is_continuation = false;
    }
    return ml_engine_submit_async_vector_impl(vec_slot, d_in, d_out, h_samples, n_samples,
                                              x_mean, x_scale, y_mean, y_scale,
                                              n_adam_steps, lr, holdout_tol, warm_start, loss_kind, opt_kind,
                                              /*task_id=*/0ULL, /*is_final_chunk=*/true,
                                              /*is_continuation=*/false, /*orig_warm_start=*/warm_start);
}

static bool ml_engine_submit_async_vector_impl(int vec_slot, int d_in, int d_out,
                                               const MLVectorSample *h_samples, int n_samples,
                                               const double x_mean[ML_VEC_MAX_IN], const double x_scale[ML_VEC_MAX_IN],
                                               const double y_mean[ML_VEC_MAX_OUT], const double y_scale[ML_VEC_MAX_OUT],
                                               int n_adam_steps, double lr, double holdout_tol,
                                               bool warm_start, int loss_kind, int opt_kind, uint64_t task_id,
                                               bool is_final_chunk, bool is_continuation, bool orig_warm_start)
{
    if(!g_inited) {ml_engine_init();}
    if(vec_slot < 0 || vec_slot >= ML_ENGINE_MAX_VEC_SLOTS || !h_samples || n_samples < 16 || n_adam_steps <= 0) {return false;}
    if(d_in < 1 || d_in > ML_VEC_MAX_IN || d_out < 1 || d_out > ML_VEC_MAX_OUT) {return false;}

    ml_engine_poll_and_publish();
    if(g_job_inflight) {
        g_stat_jobs_skipped_busy++;
        return false;
    }
    ml_engine_init_vec_pools();

    const int n_use = std::min(n_samples, ML_ENGINE_MAX_SAMPLES);
    const int n_hold = std::max(4, n_use / 5);
    const int n_train = n_use - n_hold;
    if(n_train < 8) {return false;}

    double xm[ML_VEC_MAX_IN], xs[ML_VEC_MAX_IN], ym[ML_VEC_MAX_OUT], ys[ML_VEC_MAX_OUT];
    for(int d = 0; d < ML_VEC_MAX_IN; d++) {
        xm[d] = x_mean ? x_mean[d] : 0.0;
        xs[d] = (x_scale && x_scale[d] > 1.0e-30) ? x_scale[d] : 1.0;
    }
    for(int k = 0; k < ML_VEC_MAX_OUT; k++) {
        ym[k] = y_mean ? y_mean[k] : 0.0;
        ys[k] = (y_scale && y_scale[k] > 1.0e-30) ? y_scale[k] : 1.0;
    }

    const int src_buf = g_active_vec_buf[vec_slot];
    const int dst_buf = 1 - src_buf;
    g_pending_kind = ML_MODEL_VECTOR_MLP;
    g_pending_slot = vec_slot;
    g_pending_buf  = dst_buf;
    g_pending_holdout_tol = holdout_tol;
    g_pending_task_id = task_id;
    g_pending_final_chunk = is_final_chunk;
    g_pending_n_steps  = n_adam_steps;
    g_pending_nsamp    = n_use;
    g_pending_opt_kind = opt_kind;
    g_pending_cost_recorded = false;

    /* Warm-start requires BOTH matching (d_in, d_out) AND matching normalization frame (Codex P1-3). */
    bool norm_match = (g_host_vec_mirror(vec_slot).valid != 0 &&
                       g_host_vec_mirror(vec_slot).d_in == d_in &&
                       g_host_vec_mirror(vec_slot).d_out == d_out);
    if(norm_match) {
        for(int d = 0; d < d_in; d++) {
            if(fabs(g_host_vec_mirror(vec_slot).x_mean[d] - xm[d]) > 1.0e-12 ||
               fabs(g_host_vec_mirror(vec_slot).x_scale[d] - xs[d]) > 1.0e-12) {norm_match = false; break;}
        }
        for(int k = 0; k < d_out && norm_match; k++) {
            if(fabs(g_host_vec_mirror(vec_slot).y_mean[k] - ym[k]) > 1.0e-12 ||
               fabs(g_host_vec_mirror(vec_slot).y_scale[k] - ys[k]) > 1.0e-12) {norm_match = false; break;}
        }
    }
    const bool shape_match_pub = norm_match;
    bool continue_weights = false;
    bool keep_adam = false;
    int init_from_buf = dst_buf;
    if(is_continuation) {
        if(task_id != 0ULL && g_vec_cand_initialized[vec_slot] && g_vec_cand_task_id[vec_slot] == task_id) {
            continue_weights = true;
            keep_adam = true;
            init_from_buf = g_vec_cand_buf[vec_slot];
        } else if(orig_warm_start && shape_match_pub) {
            continue_weights = true;
            keep_adam = false;
            init_from_buf = src_buf;
        }
    } else if(warm_start && shape_match_pub) {
        continue_weights = true;
        init_from_buf = src_buf;
        keep_adam = (g_vec_cand_initialized[vec_slot] && g_vec_cand_buf[vec_slot] == src_buf &&
                     g_vec_cand_opt_kind[vec_slot] == opt_kind);
    }
    if(keep_adam && g_vec_cand_opt_kind[vec_slot] != opt_kind) {keep_adam = false;}

    g_start_event_recorded = (g_start_event_created && g_train_start_event.record(*g_train_space) == 0);

    if(task_id == 0ULL || task_id != g_loaded_vec_task_id || n_use != g_loaded_vec_n_use) {
        memcpy(g_host_vec_samples_stage.data(), h_samples, (size_t)n_use * sizeof(MLVectorSample));
        auto h_sub = Kokkos::subview(g_host_vec_samples_stage, Kokkos::make_pair(0, n_use));
        auto d_sub = Kokkos::subview(g_dev_vec_samples, Kokkos::make_pair(0, n_use));
        Kokkos::deep_copy(*g_train_space, d_sub, h_sub);
        g_loaded_vec_task_id = task_id;
        g_loaded_vec_n_use = n_use;
    }

    auto d_models  = g_dev_vec_models;
    auto d_samples = g_dev_vec_samples;
    auto d_m       = g_dev_vec_adam_m;
    auto d_v       = g_dev_vec_adam_v;
    auto d_pgrad   = g_dev_vec_pgrad;
    auto d_t       = g_dev_vec_adam_t;
    auto d_hold    = g_dev_holdout;

    if(!continue_weights) {
        MLVectorMLP &init_m = g_host_vec_init_stage();
        ml_init_vec_weights_xavier(init_m, d_in, d_out, 0x517CC1B727220A95ULL + (uint64_t)(vec_slot + 1) * 2654435761ULL);
        for(int d = 0; d < ML_VEC_MAX_IN; d++) {init_m.x_mean[d] = xm[d]; init_m.x_scale[d] = xs[d];}
        for(int k = 0; k < ML_VEC_MAX_OUT; k++) {init_m.y_mean[k] = ym[k]; init_m.y_scale[k] = ys[k];}
        Kokkos::deep_copy(*g_train_space, Kokkos::subview(d_models, vec_slot, dst_buf), g_host_vec_init_stage);
    }

    const double huber_delta = 1.0;
    const double weight_decay = 1.0e-5;
    const double beta1 = 0.9, beta2 = 0.999;
    const double inv_ntr = 1.0 / (double)n_train;
    const int load_buf   = continue_weights ? init_from_buf : dst_buf;
    const int reset_adam = keep_adam ? 0 : 1;

    using ScratchBuf = Kokkos::View<double*, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const int n_teams = std::max(1, std::min(ML_ENG_N_TEAMS, (n_train + 15) / 16));
    const size_t grad_shmem = ScratchBuf::shmem_size(2 * ML_VEC_MAX_PARAMS);
    TeamPolicy init_pol(*g_train_space, 1, Kokkos::AUTO);
    Kokkos::parallel_for("ml_eng_vec_prep_slot", init_pol, KOKKOS_LAMBDA(const TeamMember &team) {
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ML_VEC_MAX_PARAMS), [&](const int p) {
            if(load_buf != dst_buf) {d_models(vec_slot, dst_buf).w[p] = d_models(vec_slot, load_buf).w[p];}
            if(reset_adam) {d_m(vec_slot, p) = 0.0; d_v(vec_slot, p) = 0.0;}
        });
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
            if(load_buf != dst_buf) {
                d_models(vec_slot, dst_buf).generation = d_models(vec_slot, load_buf).generation;
            }
            if(reset_adam) {d_t(vec_slot) = 0;}
            d_models(vec_slot, dst_buf).d_in = d_in;
            d_models(vec_slot, dst_buf).d_out = d_out;
            for(int d = 0; d < ML_VEC_MAX_IN; d++) {
                d_models(vec_slot, dst_buf).x_mean[d] = xm[d];
                d_models(vec_slot, dst_buf).x_scale[d] = xs[d];
            }
            for(int k = 0; k < ML_VEC_MAX_OUT; k++) {
                d_models(vec_slot, dst_buf).y_mean[k] = ym[k];
                d_models(vec_slot, dst_buf).y_scale[k] = ys[k];
            }
        });
    });

    TeamPolicy grad_pol(*g_train_space, n_teams, Kokkos::AUTO);
    grad_pol.set_scratch_size(0, Kokkos::PerTeam(grad_shmem));
    TeamPolicy upd_pol(*g_train_space, 1, Kokkos::AUTO);

    for(int step = 0; step < n_adam_steps; step++) {
        Kokkos::parallel_for("ml_eng_vec_grad_multism", grad_pol, KOKKOS_LAMBDA(const TeamMember &team) {
            const int tid = team.league_rank();
            const int k_beg = (n_train * tid) / n_teams;
            const int k_end = (n_train * (tid + 1)) / n_teams;
            ScratchBuf scr(team.team_scratch(0), 2 * ML_VEC_MAX_PARAMS);
            double *w_sh = scr.data();
            double *g_sh = w_sh + ML_VEC_MAX_PARAMS;
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ML_VEC_MAX_PARAMS), [&](const int p) {
                w_sh[p] = d_models(vec_slot, dst_buf).w[p];
                g_sh[p] = 0.0;
            });
            team.team_barrier();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, k_end - k_beg), [&](const int dk) {
                ml_vec_sample_grad_atomic(w_sh, d_in, d_out, d_samples(k_beg + dk), huber_delta, loss_kind, g_sh);
            });
            team.team_barrier();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ML_VEC_MAX_PARAMS), [&](const int p) {
                d_pgrad(tid, p) = g_sh[p];
            });
        });

        Kokkos::parallel_for("ml_eng_vec_adam_reduce", upd_pol, KOKKOS_LAMBDA(const TeamMember &team) {
            const int t_step = d_t(vec_slot) + 1;
            const double inv_b1 = 1.0 / (1.0 - pow(beta1, (double)t_step));
            const double inv_b2 = 1.0 / (1.0 - pow(beta2, (double)t_step));
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ML_VEC_MAX_PARAMS), [&](const int p) {
                double g_sum = 0.0;
                for(int tid = 0; tid < n_teams; tid++) {g_sum += d_pgrad(tid, p);}
                double w_cur = d_models(vec_slot, dst_buf).w[p];
                double m_cur = d_m(vec_slot, p);
                double v_cur = d_v(vec_slot, p);
                ml_optimizer_step_dev(opt_kind, w_cur, m_cur, v_cur, g_sum * inv_ntr, lr, weight_decay, inv_b1, inv_b2);
                d_m(vec_slot, p) = m_cur;
                d_v(vec_slot, p) = v_cur;
                d_models(vec_slot, dst_buf).w[p] = w_cur;
            });
            team.team_barrier();
            Kokkos::single(Kokkos::PerTeam(team), [&]() { d_t(vec_slot) = t_step; });
        });
    }

    if(is_final_chunk) {
        TeamPolicy hold_pol(*g_train_space, 1, Kokkos::AUTO);
        hold_pol.set_scratch_size(0, Kokkos::PerTeam(ScratchBuf::shmem_size(2)));
        Kokkos::parallel_for("ml_eng_vec_holdout", hold_pol, KOKKOS_LAMBDA(const TeamMember &team) {
            ScratchBuf h_sh(team.team_scratch(0), 2);
            Kokkos::single(Kokkos::PerTeam(team), [&]() { h_sh(0) = 0.0; h_sh(1) = 0.0; });
            team.team_barrier();
            const MLVectorMLP &m_ref = d_models(vec_slot, dst_buf);
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_use - n_train), [&](const int hk) {
                const int k = n_train + hk;
                double y_pred[ML_VEC_MAX_OUT];
                m_ref.eval_norm(d_samples(k).x, y_pred);
                double r2 = 0.0, y2 = 0.0;
                for(int o = 0; o < d_out; o++) {
                    const double dr = y_pred[o] - d_samples(k).y[o];
                    r2 += dr * dr;
                    y2 += d_samples(k).y[o] * d_samples(k).y[o];
                }
                const double r_mag = sqrt(r2);
                const double y_mag = sqrt(y2);
                if(loss_kind == ML_LOSS_HUBER_REL) {
                    const double ref = (y_mag > 0.1) ? y_mag : 0.1;
                    Kokkos::atomic_add(&h_sh(0), r_mag / ref);
                    Kokkos::atomic_add(&h_sh(1), 1.0);
                } else {
                    Kokkos::atomic_add(&h_sh(0), r_mag);
                    Kokkos::atomic_add(&h_sh(1), y_mag);
                }
            });
            team.team_barrier();
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                const bool finite_sums = isfinite(h_sh(0)) && isfinite(h_sh(1));
                const double rel_err = (!finite_sums) ? NAN
                                     : ((h_sh(1) > 1.0e-30) ? (h_sh(0) / h_sh(1)) : 1.0e30);
                const int ok = (isfinite(rel_err) && rel_err <= holdout_tol) ? 1 : 0;
                d_models(vec_slot, dst_buf).holdout_rel_err = rel_err;
                d_models(vec_slot, dst_buf).valid = ok;
                if(ok) {d_models(vec_slot, dst_buf).generation += 1;}
                d_hold(0) = rel_err;
                d_hold(1) = ok ? 1.0 : 0.0;
            });
        });
        Kokkos::deep_copy(*g_train_space, g_host_holdout, g_dev_holdout);
    } else {
        TeamPolicy fin_pol(*g_train_space, 1, Kokkos::AUTO);
        Kokkos::parallel_for("ml_eng_vec_check_finite", fin_pol, KOKKOS_LAMBDA(const TeamMember &team) {
            int nonfinite = 0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, ML_VEC_MAX_PARAMS), [&](const int p, int &lbad) {
                if(!isfinite(d_models(vec_slot, dst_buf).w[p]) ||
                   !isfinite(d_m(vec_slot, p)) || !isfinite(d_v(vec_slot, p))) {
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
        g_end_event_recorded = false;
        g_train_space->fence();
        g_job_completed_sync = true;
    }
    g_job_inflight = true;
    g_stat_jobs_submitted++;
    g_stat_adam_steps += (long long)n_adam_steps;
    return true;
}

bool ml_engine_submit_async_halo_fit(int halo_slot,
                                     const MLHaloSample *h_samples, int n_fit, int n_hold,
                                     const double ctr[3], const double a0[3],
                                     double r_min, double r_max,
                                     double tol_a_med, double tol_a_p95)
{
    if(halo_slot < 0 || halo_slot >= ML_ENGINE_MAX_HALO_SLOTS || !h_samples || n_fit < 32 || n_hold < 8) {return false;}
    if(!(r_min > 1.0e-30) || !(r_max > r_min * 1.05)) {return false;}
    if(n_fit > ML_ENGINE_MAX_SAMPLES - n_hold) {return false;}
    if(!g_inited) {ml_engine_init();}
    ml_engine_poll_and_publish();
    if(g_job_inflight) {
        g_stat_jobs_skipped_busy++;
        return false;
    }
    g_queued_halo_tasks[halo_slot].valid = false;
    return ml_engine_submit_async_halo_impl(halo_slot, h_samples, n_fit, n_hold,
                                            ctr, a0, r_min, r_max, tol_a_med, tol_a_p95, /*task_id=*/0ULL);
}

static bool ml_engine_submit_async_halo_impl(int halo_slot,
                                             const MLHaloSample *h_samples, int n_fit, int n_hold,
                                             const double ctr[3], const double a0[3],
                                             double r_min, double r_max,
                                             double tol_a_med, double tol_a_p95, uint64_t task_id)
{
    if(halo_slot < 0 || halo_slot >= ML_ENGINE_MAX_HALO_SLOTS || !h_samples || n_fit < 32 || n_hold < 8) {return false;}
    if(!(r_min > 1.0e-30) || !(r_max > r_min * 1.05)) {return false;}
    if(n_fit > ML_ENGINE_MAX_SAMPLES - n_hold) {return false;}
    const int n_tot = n_fit + n_hold;
    const int n_hold_use = n_hold;
    for(int k = 0; k < n_tot; k++) {
        const MLHaloSample &s = h_samples[k];
        if(!std::isfinite(s.phi) || !std::isfinite(s.weight)) {return false;}
        for(int d = 0; d < 3; d++) {
            if(!std::isfinite(s.dx[d]) || !std::isfinite(s.a[d])) {return false;}
        }
    }

    if(!g_inited) {ml_engine_init();}
    ml_engine_poll_and_publish();
    if(g_job_inflight) {
        g_stat_jobs_skipped_busy++;
        return false;
    }
    ml_engine_init_halo_pools();

    const double inv_log_ratio = 1.0 / log(r_max / r_min);
    const double a0x = a0 ? a0[0] : 0.0;
    const double a0y = a0 ? a0[1] : 0.0;
    const double a0z = a0 ? a0[2] : 0.0;

    std::vector<double> amags, pmags, phi_adj;
    amags.reserve(n_fit); pmags.reserve(n_fit); phi_adj.reserve(n_fit);
    for(int k = 0; k < n_fit; k++) {
        const double ax = h_samples[k].a[0] - a0x, ay = h_samples[k].a[1] - a0y, az = h_samples[k].a[2] - a0z;
        const double amag = sqrt(ax*ax + ay*ay + az*az);
        const double p_adj = h_samples[k].phi + (a0x*h_samples[k].dx[0] + a0y*h_samples[k].dx[1] + a0z*h_samples[k].dx[2]);
        if(!std::isfinite(amag) || !std::isfinite(p_adj)) {return false;}
        amags.push_back(amag);
        phi_adj.push_back(p_adj);
    }
    std::sort(amags.begin(), amags.end());
    std::sort(phi_adj.begin(), phi_adj.end());
    const double phi0 = phi_adj[n_fit / 2];
    for(double p_adj : phi_adj) {pmags.push_back(fabs(p_adj - phi0));}
    std::sort(pmags.begin(), pmags.end());
    const double a_floor = 0.05 * std::max(amags[n_fit / 2], 1.0e-30);
    const double p_floor = std::max({1.0e-30, 0.05 * pmags[n_fit / 2],
                                     0.05 * amags[n_fit / 2] * sqrt(r_min * r_max)});
    std::vector<double> hold_phi_abs;
    hold_phi_abs.reserve(n_hold_use);
    for(int k = 0; k < n_hold_use; k++) {hold_phi_abs.push_back(fabs(h_samples[n_fit + k].phi));}
    std::sort(hold_phi_abs.begin(), hold_phi_abs.end());
    const double p_abs_floor = 0.05 * std::max(hold_phi_abs[n_hold_use / 2], 1.0e-30);

    g_pending_kind = ML_MODEL_HALO_SURROGATE;
    g_pending_slot = halo_slot;
    g_pending_buf  = 0;
    g_pending_holdout_tol = tol_a_med;
    g_pending_halo_tol_p95 = tol_a_p95;
    g_pending_halo_nhold = n_hold_use;
    g_pending_task_id = task_id;
    g_pending_final_chunk = true;
    g_pending_cost_recorded = true; /* single-shot linear solve, not iterative Adam */
    memset(&g_pending_halo_meta, 0, sizeof(MLHaloSurrogate));
    if(ctr) {g_pending_halo_meta.ctr[0] = ctr[0]; g_pending_halo_meta.ctr[1] = ctr[1]; g_pending_halo_meta.ctr[2] = ctr[2];}
    g_pending_halo_meta.a0[0] = a0x; g_pending_halo_meta.a0[1] = a0y; g_pending_halo_meta.a0[2] = a0z;
    g_pending_halo_meta.phi0 = phi0;
    g_pending_halo_meta.r_min = r_min;
    g_pending_halo_meta.r_max = r_max;
    g_pending_halo_meta.inv_log_ratio = inv_log_ratio;

    GIZMO_GPU_ENSURE_ALL_FRESH();
    memcpy(g_host_halo_samples_stage.data(), h_samples, (size_t)n_tot * sizeof(MLHaloSample));
    Kokkos::deep_copy(*g_train_space,
                      Kokkos::subview(g_dev_halo_samples, Kokkos::make_pair(0, n_tot)),
                      Kokkos::subview(g_host_halo_samples_stage, Kokkos::make_pair(0, n_tot)));
    Kokkos::deep_copy(*g_train_space, g_dev_halo_A, 0.0);
    Kokkos::deep_copy(*g_train_space, g_dev_halo_b, 0.0);
    Kokkos::deep_copy(*g_train_space, g_dev_halo_ok, 0);

    auto d_samps = g_dev_halo_samples;
    auto d_A     = g_dev_halo_A;
    auto d_b     = g_dev_halo_b;
    auto d_y     = g_dev_halo_y;
    auto d_rot   = g_dev_halo_rot;
    auto d_coef  = g_dev_halo_coef;
    auto d_ok    = g_dev_halo_ok;
    auto d_ha    = g_dev_halo_ha;
    auto d_hp    = g_dev_halo_hp;

    using ScratchBuf = Kokkos::View<double*, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    TeamPolicy asm_pol(*g_train_space, n_fit, Kokkos::AUTO);
    asm_pol.set_scratch_size(0, Kokkos::PerTeam(ScratchBuf::shmem_size(4 * 36 + 8)));
    g_start_event_recorded = (g_start_event_created && g_train_start_event.record(*g_train_space) == 0);
    Kokkos::parallel_for("ml_eng_halo_assemble", asm_pol, KOKKOS_LAMBDA(const TeamMember &team) {
        const int k = team.league_rank();
        ScratchBuf scr(team.team_scratch(0), 4 * 36 + 8);
        double *phi_r = scr.data();
        double *ax_r  = phi_r + 36;
        double *ay_r  = ax_r  + 36;
        double *az_r  = ay_r  + 36;
        double *meta  = az_r  + 36;
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
            const MLHaloSample s = d_samps(k);
            int b0 = 0;
            const bool ok_r = MLHaloSurrogate::eval_basis_rows(s.dx, r_min, r_max, inv_log_ratio, b0, phi_r, ax_r, ay_r, az_r);
            const double sw = (s.weight > 0.0) ? s.weight : 1.0;
            const double ax_t = s.a[0] - a0x, ay_t = s.a[1] - a0y, az_t = s.a[2] - a0z;
            const double phi_t = s.phi + (a0x * s.dx[0] + a0y * s.dx[1] + a0z * s.dx[2]) - phi0;
            const bool fin = ok_r && isfinite(ax_t) && isfinite(ay_t) && isfinite(az_t) && isfinite(phi_t) && isfinite(sw);
            meta[0] = fin ? 1.0 : 0.0;
            meta[1] = (double)b0;
            if(fin) {
                const double amag = sqrt(ax_t*ax_t + ay_t*ay_t + az_t*az_t);
                const double aref = (amag > a_floor) ? amag : a_floor;
                const double pmag = fabs(phi_t);
                const double pref = (pmag > p_floor) ? pmag : p_floor;
                meta[2] = sw / (aref * aref);
                meta[3] = 0.25 * sw / (pref * pref);
                meta[4] = ax_t; meta[5] = ay_t; meta[6] = az_t; meta[7] = phi_t;
            }
        });
        team.team_barrier();
        if(meta[0] < 0.5) {return;}
        const int off = ((int)meta[1]) * ML_HALO_N_HARM;
        const double wa = meta[2], wp = meta[3];
        const double ax_t = meta[4], ay_t = meta[5], az_t = meta[6], phi_t = meta[7];
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, 36), [&](const int i) {
            const int gi = off + i;
            Kokkos::atomic_add(&d_b(gi), wp * phi_r[i] * phi_t + wa * (ax_r[i]*ax_t + ay_r[i]*ay_t + az_r[i]*az_t));
        });
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, 666), [&](const int idx) {
            int i = (int)((sqrt(1.0 + 8.0 * (double)idx) - 1.0) * 0.5);
            while((i + 1) * (i + 2) / 2 <= idx) {i++;}
            while(i * (i + 1) / 2 > idx) {i--;}
            const int j = idx - (i * (i + 1)) / 2;
            const int gi = off + i, gj = off + j;
            const double aij = wp * phi_r[i] * phi_r[j] + wa * (ax_r[i]*ax_r[j] + ay_r[i]*ay_r[j] + az_r[i]*az_r[j]);
            Kokkos::atomic_add(&d_A(gi * ML_HALO_N_PARAM + gj), aij);
        });
    });

    g_host_halo_stage() = g_pending_halo_meta;
    g_host_halo_stage().valid = 1;
    Kokkos::deep_copy(*g_train_space, g_dev_halo_stage, g_host_halo_stage);
    auto d_stage = g_dev_halo_stage;

    TeamPolicy solve_pol(*g_train_space, 1, Kokkos::AUTO);
    Kokkos::parallel_for("ml_eng_halo_solve", solve_pol, KOKKOS_LAMBDA(const TeamMember &team) {
        double trace = 0.0;
        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, ML_HALO_N_PARAM), [&](const int i, double &lsum) {
            lsum += d_A(i * ML_HALO_N_PARAM + i);
        }, trace);
        team.team_barrier();
        const double reg = 1.0e-6 * ((trace > 1.0e-30) ? (trace / (double)ML_HALO_N_PARAM) : 1.0);
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ML_HALO_N_PARAM), [&](const int i) {
            d_A(i * ML_HALO_N_PARAM + i) += reg;
            for(int j = 0; j < i; j++) {d_A(j * ML_HALO_N_PARAM + i) = d_A(i * ML_HALO_N_PARAM + j);}
        });
        team.team_barrier();
        const bool ok = ml_solve_spd_cholesky_team<ML_HALO_N_PARAM>(
            team, d_A.data(), d_b.data(), d_rot.data(), d_y.data(), d_coef.data(), /*cond_max=*/1.0e8);
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ML_HALO_N_PARAM), [&](const int p) {
            d_stage().c[p] = d_coef(p);
        });
        Kokkos::single(Kokkos::PerTeam(team), [&]() { d_ok(0) = ok ? 1 : 0; });
    });

    Kokkos::parallel_for("ml_eng_halo_holdout", RangePolicy(*g_train_space, 0, n_hold_use),
        KOKKOS_LAMBDA(const int hk) {
            if(d_ok(0) == 0) {d_ha(hk) = 1.0e30; d_hp(hk) = 1.0e30; return;}
            const MLHaloSurrogate &m = d_stage();
            const MLHaloSample s = d_samps(n_fit + hk);
            double phi_p = 0.0, a_p[3] = {0,0,0}, T_p[3][3] = {{0}};
            const bool eval_ok = m.eval_phi_a_T_dev(s.dx, phi_p, a_p, T_p);
            bool all_fin = eval_ok && isfinite(phi_p) && isfinite(s.phi)
                        && isfinite(a_p[0]) && isfinite(a_p[1]) && isfinite(a_p[2])
                        && isfinite(s.a[0]) && isfinite(s.a[1]) && isfinite(s.a[2]);
            for(int d1 = 0; d1 < 3 && all_fin; d1++)
                for(int d2 = 0; d2 < 3; d2++)
                    if(!isfinite(T_p[d1][d2])) {all_fin = false; break;}
            if(!all_fin) {
                Kokkos::atomic_store(&d_ok(1), 1);
                d_ha(hk) = 1.0e30; d_hp(hk) = 1.0e30;
                return;
            }
            const double rx = a_p[0] - s.a[0], ry = a_p[1] - s.a[1], rz = a_p[2] - s.a[2];
            const double amag = sqrt(s.a[0]*s.a[0] + s.a[1]*s.a[1] + s.a[2]*s.a[2]);
            const double ea = sqrt(rx*rx + ry*ry + rz*rz) / ((amag > a_floor) ? amag : a_floor);
            const double pden = (fabs(s.phi) > p_abs_floor) ? fabs(s.phi) : p_abs_floor;
            const double ep = fabs(phi_p - s.phi) / pden;
            if(!isfinite(ea) || !isfinite(ep)) {
                Kokkos::atomic_store(&d_ok(1), 1);
                d_ha(hk) = 1.0e30; d_hp(hk) = 1.0e30;
                return;
            }
            d_ha(hk) = ea;
            d_hp(hk) = ep;
        });

    Kokkos::deep_copy(*g_train_space, g_host_halo_ok, d_ok);
    Kokkos::deep_copy(*g_train_space, g_host_halo_coef, d_coef);
    Kokkos::deep_copy(*g_train_space, Kokkos::subview(g_host_halo_ha, Kokkos::make_pair(0, n_hold_use)),
                      Kokkos::subview(d_ha, Kokkos::make_pair(0, n_hold_use)));
    Kokkos::deep_copy(*g_train_space, Kokkos::subview(g_host_halo_hp, Kokkos::make_pair(0, n_hold_use)),
                      Kokkos::subview(d_hp, Kokkos::make_pair(0, n_hold_use)));

    if(g_event_created && g_train_event.record(*g_train_space) == 0) {
        g_end_event_recorded = true;
        g_job_completed_sync = false;
    } else {
        g_end_event_recorded = false;
        g_train_space->fence();
        g_job_completed_sync = true;
    }
    g_job_inflight = true;
    g_stat_jobs_submitted++;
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
/* On-disk GML1/v2 halo layout, with 90 spline coefficients. */
struct MLHaloSurrogateV2 {
    double c[90];
    double ctr[3];
    double a0[3];
    double r_min;
    double r_max;
    double inv_log_ratio;
    double holdout_a_med;
    double holdout_a_p95;
    double holdout_phi_med;
    int    valid;
    int    generation;
};
constexpr uint32_t ML_RESTART_MAGIC      = 0x474D4C31u; /* "GML1" */
constexpr uint32_t ML_RESTART_VERSION_V1 = 1u;
constexpr uint32_t ML_RESTART_VERSION_V2 = 2u; /* v2 adds int32_t n_halo + halo records */
constexpr uint32_t ML_RESTART_VERSION_V3 = 3u; /* v3 uses the current MLHaloSurrogate layout */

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
    std::vector<std::pair<int32_t, MLVectorMLP>> vecs;
    std::vector<std::pair<int32_t, MLHaloSurrogate>> halos;
    if(g_inited) {
        for(int s = 0; s < ML_ENGINE_MAX_SLOTS; s++) {
            const MLNeuralPotential &m = g_host_models_mirror(s);
            if(m.valid != 0) {pots.push_back({(int32_t)s, m});}
        }
        if(g_vec_pools_inited) {
            for(int s = 0; s < ML_ENGINE_MAX_VEC_SLOTS; s++) {
                const MLVectorMLP &m = g_host_vec_mirror(s);
                if(m.valid != 0) {vecs.push_back({(int32_t)s, m});}
            }
        }
        if(g_halo_pools_inited) {
            for(int s = 0; s < ML_ENGINE_MAX_HALO_SLOTS; s++) {
                const MLHaloSurrogate &m = g_host_halo_mirror(s);
                if(m.valid != 0) {halos.push_back({(int32_t)s, m});}
            }
        }
    }

    const int32_t n_halo = (int32_t)halos.size();
    uint64_t h = 14695981039346656037ULL;
    h = ml_fnv1a_update(h, &n_halo, sizeof(int32_t));
    for(const auto &kv : pots) {
        h = ml_fnv1a_update(h, &kv.first, sizeof(int32_t));
        h = ml_fnv1a_update(h, &kv.second, sizeof(MLNeuralPotential));
    }
    for(const auto &kv : vecs) {
        h = ml_fnv1a_update(h, &kv.first, sizeof(int32_t));
        h = ml_fnv1a_update(h, &kv.second, sizeof(MLVectorMLP));
    }
    for(const auto &kv : halos) {
        h = ml_fnv1a_update(h, &kv.first, sizeof(int32_t));
        h = ml_fnv1a_update(h, &kv.second, sizeof(MLHaloSurrogate));
    }

    /* Keep pot/vec-only payloads in v2 and write current halo records in v3. */
    const uint32_t out_ver = (n_halo > 0) ? ML_RESTART_VERSION_V3 : ML_RESTART_VERSION_V2;
    MlRestartHeader hdr{ML_RESTART_MAGIC, out_ver, (int32_t)pots.size(), (int32_t)vecs.size(), h};
    if(fwrite(&hdr, sizeof(hdr), 1, fd) != 1) {return false;}
    if(fwrite(&n_halo, sizeof(int32_t), 1, fd) != 1) {return false;}
    for(const auto &kv : pots) {
        if(fwrite(&kv.first, sizeof(int32_t), 1, fd) != 1) {return false;}
        if(fwrite(&kv.second, sizeof(MLNeuralPotential), 1, fd) != 1) {return false;}
    }
    for(const auto &kv : vecs) {
        if(fwrite(&kv.first, sizeof(int32_t), 1, fd) != 1) {return false;}
        if(fwrite(&kv.second, sizeof(MLVectorMLP), 1, fd) != 1) {return false;}
    }
    for(const auto &kv : halos) {
        if(fwrite(&kv.first, sizeof(int32_t), 1, fd) != 1) {return false;}
        if(fwrite(&kv.second, sizeof(MLHaloSurrogate), 1, fd) != 1) {return false;}
    }
    return true;
}

bool ml_engine_load_state(FILE *fd)
{
    if(!fd) {return false;}
    MlRestartHeader hdr{};
    if(fread(&hdr, sizeof(hdr), 1, fd) != 1) {return false;}
    if(hdr.magic != ML_RESTART_MAGIC ||
       (hdr.version != ML_RESTART_VERSION_V1 && hdr.version != ML_RESTART_VERSION_V2 && hdr.version != ML_RESTART_VERSION_V3)) {return false;}
    if(hdr.n_pot < 0 || hdr.n_pot > ML_ENGINE_MAX_SLOTS ||
       hdr.n_vec < 0 || hdr.n_vec > ML_ENGINE_MAX_VEC_SLOTS) {return false;}

    int32_t n_halo = 0;
    uint64_t h = 14695981039346656037ULL;
    if(hdr.version >= ML_RESTART_VERSION_V2) {
        if(fread(&n_halo, sizeof(int32_t), 1, fd) != 1) {return false;}
        if(n_halo < 0 || n_halo > ML_ENGINE_MAX_HALO_SLOTS) {return false;}
        h = ml_fnv1a_update(h, &n_halo, sizeof(int32_t));
    }

    std::vector<std::pair<int32_t, MLNeuralPotential>> pots((size_t)hdr.n_pot);
    std::vector<std::pair<int32_t, MLVectorMLP>> vecs((size_t)hdr.n_vec);
    std::vector<std::pair<int32_t, MLHaloSurrogate>> halos((size_t)n_halo);
    for(int i = 0; i < hdr.n_pot; i++) {
        if(fread(&pots[i].first, sizeof(int32_t), 1, fd) != 1) {return false;}
        if(fread(&pots[i].second, sizeof(MLNeuralPotential), 1, fd) != 1) {return false;}
        if(pots[i].first < 0 || pots[i].first >= ML_ENGINE_MAX_SLOTS) {return false;}
        h = ml_fnv1a_update(h, &pots[i].first, sizeof(int32_t));
        h = ml_fnv1a_update(h, &pots[i].second, sizeof(MLNeuralPotential));
    }
    for(int i = 0; i < hdr.n_vec; i++) {
        if(fread(&vecs[i].first, sizeof(int32_t), 1, fd) != 1) {return false;}
        if(fread(&vecs[i].second, sizeof(MLVectorMLP), 1, fd) != 1) {return false;}
        if(vecs[i].first < 0 || vecs[i].first >= ML_ENGINE_MAX_VEC_SLOTS) {return false;}
        if(vecs[i].second.d_in < 1 || vecs[i].second.d_in > ML_VEC_MAX_IN ||
           vecs[i].second.d_out < 1 || vecs[i].second.d_out > ML_VEC_MAX_OUT) {return false;}
        h = ml_fnv1a_update(h, &vecs[i].first, sizeof(int32_t));
        h = ml_fnv1a_update(h, &vecs[i].second, sizeof(MLVectorMLP));
    }
    for(int i = 0; i < n_halo; i++) {
        if(fread(&halos[i].first, sizeof(int32_t), 1, fd) != 1) {return false;}
        if(halos[i].first < 0 || halos[i].first >= ML_ENGINE_MAX_HALO_SLOTS) {return false;}
        h = ml_fnv1a_update(h, &halos[i].first, sizeof(int32_t));
        MLHaloSurrogate &model = halos[i].second;
        if(hdr.version == ML_RESTART_VERSION_V2) {
            MLHaloSurrogateV2 legacy;
            if(fread(&legacy, sizeof(legacy), 1, fd) != 1) {return false;}
            h = ml_fnv1a_update(h, &legacy, sizeof(legacy));
            /* Default the potential offset and jerk fields absent from v2. */
            model = {};
            static_assert(sizeof(model.c) == sizeof(legacy.c));
            memcpy(model.c, legacy.c, sizeof(legacy.c));
            memcpy(model.ctr, legacy.ctr, sizeof(legacy.ctr));
            memcpy(model.a0, legacy.a0, sizeof(legacy.a0));
            model.r_min = legacy.r_min;
            model.r_max = legacy.r_max;
            model.inv_log_ratio = legacy.inv_log_ratio;
            model.holdout_a_med = legacy.holdout_a_med;
            model.holdout_a_p95 = legacy.holdout_a_p95;
            model.holdout_phi_med = legacy.holdout_phi_med;
            model.valid = legacy.valid;
            model.generation = legacy.generation;
        } else {
            if(fread(&model, sizeof(model), 1, fd) != 1) {return false;}
            h = ml_fnv1a_update(h, &model, sizeof(model));
        }
    }
    if(h != hdr.fnv1a_hash) {return false;} /* fail-closed on checksum mismatch (prior state untouched) */

    /* Quiesce BOTH primary and training streams and replace ALL published & transient state
     * atomically (Codex P0-2): omitted slots are invalidated so stale models never survive. */
    if(!g_inited) {ml_engine_init();}
    ExecSpace().fence();
    if(g_train_space) {g_train_space->fence();}
    g_job_inflight = false;
    g_job_completed_sync = false;
    g_start_event_recorded = false;
    g_pending_slot = -1;
    g_loaded_task_id = 0;
    g_loaded_n_use = 0;
    g_loaded_vec_task_id = 0;
    g_loaded_vec_n_use = 0;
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
    } else {
        Kokkos::deep_copy(g_dev_published, g_host_models_mirror);
        for(int s = 0; s < ML_ENGINE_MAX_SLOTS; s++) {
            Kokkos::deep_copy(Kokkos::subview(g_dev_models, s, g_active_buf[s]),
                              Kokkos::subview(g_host_models_mirror, s));
        }
    }

    for(int s = 0; s < ML_ENGINE_MAX_VEC_SLOTS; s++) {
        g_queued_vec_tasks[s].valid = false;
        g_queued_vec_tasks[s].is_continuation = false;
        g_vec_cand_initialized[s] = 0;
        g_vec_cand_task_id[s] = 0;
    }
    if(hdr.n_vec > 0 || g_vec_pools_inited) {
        ml_engine_init_vec_pools();
        for(int s = 0; s < ML_ENGINE_MAX_VEC_SLOTS; s++) {
            MLVectorMLP empty_v{};
            empty_v.valid = 0;
            g_host_vec_mirror(s) = empty_v;
        }
        for(const auto &kv : vecs) {g_host_vec_mirror(kv.first) = kv.second;}
        if(g_train_space) {
            Kokkos::deep_copy(*g_train_space, g_dev_vec_published, g_host_vec_mirror);
            for(int s = 0; s < ML_ENGINE_MAX_VEC_SLOTS; s++) {
                Kokkos::deep_copy(*g_train_space,
                                  Kokkos::subview(g_dev_vec_models, s, g_active_vec_buf[s]),
                                  Kokkos::subview(g_host_vec_mirror, s));
            }
        } else {
            Kokkos::deep_copy(g_dev_vec_published, g_host_vec_mirror);
            for(int s = 0; s < ML_ENGINE_MAX_VEC_SLOTS; s++) {
                Kokkos::deep_copy(Kokkos::subview(g_dev_vec_models, s, g_active_vec_buf[s]),
                                  Kokkos::subview(g_host_vec_mirror, s));
            }
        }
    }

    for(int s = 0; s < ML_ENGINE_MAX_HALO_SLOTS; s++) {g_queued_halo_tasks[s].valid = false;}
    if(n_halo > 0 || g_halo_pools_inited) {
        ml_engine_init_halo_pools();
        for(int s = 0; s < ML_ENGINE_MAX_HALO_SLOTS; s++) {
            MLHaloSurrogate empty_h{};
            empty_h.valid = 0;
            g_host_halo_mirror(s) = empty_h;
        }
        for(const auto &kv : halos) {g_host_halo_mirror(kv.first) = kv.second;}
        if(g_train_space) {
            Kokkos::deep_copy(*g_train_space, g_dev_halo_published, g_host_halo_mirror);
        } else {
            Kokkos::deep_copy(g_dev_halo_published, g_host_halo_mirror);
        }
    }
    if(g_train_space) {g_train_space->fence();}
    return true;
}

void ml_engine_install_broadcast_model(int slot_id, const MLNeuralPotential &model)
{
    if(slot_id < 0 || slot_id >= ML_ENGINE_MAX_SLOTS) {return;}
    if(!g_inited) {ml_engine_init();}
    /* Quiesce primary stream & cancel any superseded same-slot local job (Codex P0-2 / P1-2) */
    ExecSpace().fence();
    if(g_job_inflight && g_pending_kind == ML_MODEL_POTENTIAL_MLP && g_pending_slot == slot_id) {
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

void ml_engine_install_broadcast_vector(int vec_slot, const MLVectorMLP &model)
{
    if(vec_slot < 0 || vec_slot >= ML_ENGINE_MAX_VEC_SLOTS) {return;}
    if(!g_inited) {ml_engine_init();}
    ml_engine_init_vec_pools();
    ExecSpace().fence();
    if(g_job_inflight && g_pending_kind == ML_MODEL_VECTOR_MLP && g_pending_slot == vec_slot) {
        if(g_train_space) {g_train_space->fence();}
        g_job_inflight = false;
        g_job_completed_sync = false;
        g_pending_slot = -1;
    }
    g_vec_cand_initialized[vec_slot] = 0;
    g_vec_cand_task_id[vec_slot] = 0;
    g_host_vec_mirror(vec_slot) = model;
    auto sub_host = Kokkos::subview(g_host_vec_mirror, vec_slot);
    auto sub_pub  = Kokkos::subview(g_dev_vec_published, vec_slot);
    auto sub_dev  = Kokkos::subview(g_dev_vec_models, vec_slot, g_active_vec_buf[vec_slot]);
    if(g_train_space) {
        Kokkos::deep_copy(*g_train_space, sub_pub, sub_host);
        Kokkos::deep_copy(*g_train_space, sub_dev, sub_host);
        g_train_space->fence();
    } else {
        Kokkos::deep_copy(sub_pub, sub_host);
        Kokkos::deep_copy(sub_dev, sub_host);
    }
}

void ml_engine_install_broadcast_halo(int halo_slot, const MLHaloSurrogate &model)
{
    if(halo_slot < 0 || halo_slot >= ML_ENGINE_MAX_HALO_SLOTS) {return;}
    if(!g_inited) {ml_engine_init();}
    ml_engine_init_halo_pools();
    ExecSpace().fence();
    if(g_job_inflight && g_pending_kind == ML_MODEL_HALO_SURROGATE && g_pending_slot == halo_slot) {
        if(g_train_space) {g_train_space->fence();}
        g_job_inflight = false;
        g_job_completed_sync = false;
        g_pending_slot = -1;
    }
    g_host_halo_mirror(halo_slot) = model;
    auto sub_host = Kokkos::subview(g_host_halo_mirror, halo_slot);
    auto sub_pub  = Kokkos::subview(g_dev_halo_published, halo_slot);
    if(g_train_space) {
        Kokkos::deep_copy(*g_train_space, sub_pub, sub_host);
        g_train_space->fence();
    } else {
        Kokkos::deep_copy(sub_pub, sub_host);
    }
}

bool ml_engine_get_active_model_host(int slot_id, MLNeuralPotential &out)
{
    if(!g_inited || slot_id < 0 || slot_id >= ML_ENGINE_MAX_SLOTS) {return false;}
    ml_engine_poll_and_publish();
    out = g_host_models_mirror(slot_id);
    return (out.valid != 0);
}

bool ml_engine_get_active_vector_host(int vec_slot, MLVectorMLP &out)
{
    if(!g_inited || !g_vec_pools_inited || vec_slot < 0 || vec_slot >= ML_ENGINE_MAX_VEC_SLOTS) {return false;}
    ml_engine_poll_and_publish();
    out = g_host_vec_mirror(vec_slot);
    return (out.valid != 0);
}

bool ml_engine_get_active_halo_host(int halo_slot, MLHaloSurrogate &out)
{
    if(!g_inited || !g_halo_pools_inited || halo_slot < 0 || halo_slot >= ML_ENGINE_MAX_HALO_SLOTS) {return false;}
    ml_engine_poll_and_publish();
    out = g_host_halo_mirror(halo_slot);
    return (out.valid != 0);
}

Kokkos::View<const MLNeuralPotential*, ExecSpace> ml_engine_get_active_models_device(int &active_buf_out)
{
    if(!g_inited) {ml_engine_init();}
    ml_engine_poll_and_publish();
    active_buf_out = g_active_buf[0];
    return g_dev_published;
}

Kokkos::View<const MLVectorMLP*, ExecSpace> ml_engine_get_active_vectors_device(int &active_buf_out)
{
    if(!g_inited) {ml_engine_init();}
    ml_engine_init_vec_pools();
    ml_engine_poll_and_publish();
    active_buf_out = g_active_vec_buf[0];
    return g_dev_vec_published;
}

Kokkos::View<const MLHaloSurrogate*, ExecSpace> ml_engine_get_active_halos_device(int &active_buf_out)
{
    if(!g_inited) {ml_engine_init();}
    ml_engine_init_halo_pools();
    ml_engine_poll_and_publish();
    active_buf_out = g_active_halo_buf[0];
    return g_dev_halo_published;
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

void ml_engine_self_test_vector_autodiff(double &max_param_grad_err)
{
    MLVectorMLP m{};
    const int d_in = 6, d_out = 4;
    ml_init_vec_weights_xavier(m, d_in, d_out, 0x0FEDCBA987654321ULL);
    MLVectorSample s{};
    const double x_vals[6] = {0.42, -0.31, 0.17, -0.63, 0.25, -0.14};
    const double y_vals[4] = {0.55, -0.22, 0.08, -0.41};
    for(int d = 0; d < d_in; d++) {s.x[d] = x_vals[d];}
    for(int k = 0; k < d_out; k++) {s.y[k] = y_vals[k];}
    s.weight = 1.3;
    const double huber_delta = 1.0;

    auto eval_loss = [&](const MLVectorMLP &mod, int lk) -> double {
        double y_hat[ML_VEC_MAX_OUT];
        mod.eval_norm(s.x, y_hat);
        double ynorm2 = 0.0;
        for(int k = 0; k < d_out; k++) {ynorm2 += s.y[k] * s.y[k];}
        const double inv_ref = (lk == ML_LOSS_HUBER_REL) ? (1.0 / std::max(sqrt(ynorm2), 0.1)) : 1.0;
        double r2 = 0.0;
        for(int k = 0; k < d_out; k++) {
            const double dr = (y_hat[k] - s.y[k]) * inv_ref;
            r2 += dr * dr;
        }
        const double r = sqrt(r2);
        const double hub = (r <= huber_delta) ? (0.5 * r * r) : (huber_delta * (r - 0.5 * huber_delta));
        return s.weight * hub;
    };

    max_param_grad_err = 0.0;
    const double eps = 1.0e-6;
    for(int lk = ML_LOSS_HUBER_ABS; lk <= ML_LOSS_HUBER_REL; lk++) {
        double grad_an[ML_VEC_MAX_PARAMS];
        memset(grad_an, 0, sizeof(grad_an));
        ml_vec_sample_grad_atomic(m.w, d_in, d_out, s, huber_delta, lk, grad_an);
        for(int p = 0; p < ML_VEC_MAX_PARAMS; p++) {
            MLVectorMLP mp = m, mm = m;
            mp.w[p] += eps;
            mm.w[p] -= eps;
            const double g_fd = (eval_loss(mp, lk) - eval_loss(mm, lk)) / (2.0 * eps);
            max_param_grad_err = std::max(max_param_grad_err, fabs(grad_an[p] - g_fd));
        }
    }
}

#endif /* any ML_* flag */
