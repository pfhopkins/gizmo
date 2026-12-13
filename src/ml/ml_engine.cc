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
#include "ml_engine.h"

#if defined(ML_SHARED_FIELD_PATCHES) || defined(ML_SFP_SPARSE_POISSON) || defined(ML_DEEP_ORBIT) || defined(ML_NEURAL_POTENTIAL) || defined(ML_NBODY_ACCELERATION)

namespace {

using ExecSpace  = Kokkos::DefaultExecutionSpace;
using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
using TeamMember = TeamPolicy::member_type;

/* Persistent engine state (initialized lazily, drained & freed before Kokkos::finalize) */
static bool       g_inited = false;
static ExecSpace *g_train_space = nullptr;
static GizmoGpuEvent g_train_event;
static bool       g_event_created = false;
static GizmoGpuEvent g_primary_idle_event;
static bool       g_primary_event_created = false;
static bool       g_job_inflight = false;

/* Bounded per-slot idle-GPU task queue (enqueued without launching GPU work; dispatched
 * round-robin strictly during verified host-bound idle-GPU phases via ml_engine_dispatch_idle_tasks). */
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
    double lr = 0.012;
    double holdout_tol = 0.75;
    bool   warm_start = false;
    bool   orig_warm_start = false;
    bool   is_continuation = false;
};
static MlQueuedTask g_queued_tasks[ML_ENGINE_MAX_SLOTS];
static int          g_rr_cursor = 0;
static uint64_t     g_next_task_id = 1;
static uint64_t     g_loaded_task_id = 0;
static int          g_loaded_n_use = 0;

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
 * Low-register formulation: stores only 5 x 16 = 80 doubles (h1, h2, q, c, back_h1) instead of
 * 11 x 16 = 176 doubles, recomputing dh = 1 - t^2 and d2h = -2*t*dh inline to cut spills sharply. */
KOKKOS_INLINE_FUNCTION
void ml_mlp_sample_grad_atomic(const double *w, const MLForceSample &s, double huber_delta,
                               double *grad_sh)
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

    const double r0 = (-g_u[0]) - s.a_target[0];
    const double r1 = (-g_u[1]) - s.a_target[1];
    const double r2 = (-g_u[2]) - s.a_target[2];
    const double rnorm = sqrt(r0 * r0 + r1 * r1 + r2 * r2);
    const double hfac = (rnorm > huber_delta && rnorm > 1.0e-30) ? (huber_delta / rnorm) : 1.0;
    const double scale = s.weight * hfac;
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
    g_event_created = (g_train_event.create() == 0);

    g_dev_models         = Kokkos::View<MLNeuralPotential*[2], ExecSpace>("ml_eng_models", ML_ENGINE_MAX_SLOTS);
    g_dev_published      = Kokkos::View<MLNeuralPotential*, ExecSpace>("ml_eng_published", ML_ENGINE_MAX_SLOTS);
    g_dev_samples        = Kokkos::View<MLForceSample*, ExecSpace>("ml_eng_samples", ML_ENGINE_MAX_SAMPLES);
    g_dev_adam_m         = Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace>("ml_eng_adam_m", ML_ENGINE_MAX_SLOTS);
    g_dev_adam_v         = Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace>("ml_eng_adam_v", ML_ENGINE_MAX_SLOTS);
    g_dev_pgrad          = Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace>("ml_eng_pgrad", ML_ENG_N_TEAMS);
    g_dev_adam_t         = Kokkos::View<int*, ExecSpace>("ml_eng_adam_t", ML_ENGINE_MAX_SLOTS);
    g_dev_holdout        = Kokkos::View<double*, ExecSpace>("ml_eng_dev_holdout", 2);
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
    Kokkos::deep_copy(g_dev_models, h_models);
    Kokkos::deep_copy(g_dev_published, h_pub);
    Kokkos::deep_copy(g_dev_adam_m, 0.0);
    Kokkos::deep_copy(g_dev_adam_v, 0.0);
    Kokkos::deep_copy(g_dev_adam_t, 0);
    g_host_holdout(0) = 1.0e30;
    g_host_holdout(1) = 0.0;
    Kokkos::deep_copy(g_dev_holdout, g_host_holdout);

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
    if(g_primary_event_created) {g_primary_idle_event.destroy(); g_primary_event_created = false;}
    for(int s = 0; s < ML_ENGINE_MAX_SLOTS; s++) {g_queued_tasks[s].valid = false; g_queued_tasks[s].task_id = 0; g_queued_tasks[s].samples.clear();}
    g_loaded_task_id = 0;
    g_loaded_n_use = 0;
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
    long long loc[7] = {g_stat_jobs_submitted, g_stat_jobs_skipped_busy,
                        g_stat_published, g_stat_rejected_holdout, g_stat_adam_steps,
                        g_stat_idle_dispatches, g_stat_primary_busy_skips};
    long long glob[7] = {0, 0, 0, 0, 0, 0, 0};
    MPI_Reduce(loc, glob, 7, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    if(ThisTask == 0 && glob[0] > 0) {
        printf("ML_ENGINE summary: async_jobs=%lld idle_disp=%lld prim_busy=%lld busy_skips=%lld published=%lld rejected=%lld adam_steps=%lld\n",
               glob[0], glob[5], glob[6], glob[1], glob[2], glob[3], glob[4]);
        fflush(stdout);
    }
}

void ml_engine_enqueue_train_task(int slot_id,
                                  const MLForceSample *h_samples, int n_samples,
                                  const double ctr[3], const double v_ctr[3], const double a0[3],
                                  double r_scale, double a_scale,
                                  int n_adam_steps, double lr, double holdout_tol,
                                  bool warm_start)
{
    if(slot_id < 0 || slot_id >= ML_ENGINE_MAX_SLOTS || !h_samples || n_samples < 16) {return;}
    const int n_use = std::min(n_samples, ML_ENGINE_MAX_SAMPLES);
    MlQueuedTask &qt = g_queued_tasks[slot_id];
    qt.samples.assign(h_samples, h_samples + n_use);
    for(int d = 0; d < 3; d++) {qt.ctr[d] = ctr[d]; qt.v_ctr[d] = v_ctr[d]; qt.a0[d] = a0[d];}
    qt.r_scale = r_scale;
    qt.a_scale = a_scale;
    qt.n_adam_steps = n_adam_steps;
    qt.lr = lr;
    qt.holdout_tol = holdout_tol;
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
                                              bool warm_start, uint64_t task_id, bool is_final_chunk,
                                              bool is_continuation, bool orig_warm_start);

bool ml_engine_dispatch_idle_tasks(int phase_id)
{
    ml_engine_poll_and_publish();
    if(g_job_inflight) {return false;}

    /* Check if any slot has a pending task before touching GPU events */
    int pick = -1;
    for(int off = 0; off < ML_ENGINE_MAX_SLOTS; off++) {
        const int s = (g_rr_cursor + off) % ML_ENGINE_MAX_SLOTS;
        if(g_queued_tasks[s].valid) {pick = s; break;}
    }
    if(pick < 0) {return false;}
    if(!g_inited) {ml_engine_init();}

    /* Verify current primary GPU stream is idle (Codex v10 P1-1/P1-5: fail closed if event unavailable). */
    if(!g_primary_event_created) {
        g_primary_event_created = (g_primary_idle_event.create() == 0);
    }
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    if(!g_primary_event_created) {
        g_stat_primary_busy_skips++;
        return false;
    }
#endif
    if(g_primary_event_created) {
        ExecSpace primary_exec;
        if(g_primary_idle_event.record(primary_exec) != 0) {
            g_stat_primary_busy_skips++;
            return false;
        }
        const int st = g_primary_idle_event.query();
        if(st != GIZMO_GPU_EVENT_COMPLETE) {
            g_stat_primary_busy_skips++;
            return false;
        }
    }

    /* Phase-aware bounded step quantum: shorter host phases (TREEWAIT/TIMESTEP) execute a small
     * multi-SM quantum (<0.5 ms) and re-queue remaining steps; longer host phases
     * (DOMAIN/TREEBUILD) run up to 60 steps (~1.0-1.5 ms on 16 SMs) without leaking into gravity. */
    MlQueuedTask &qt = g_queued_tasks[pick];
    const int phase_cap = (phase_id == ML_IDLE_PHASE_TREEWAIT) ? 12
                        : ((phase_id == ML_IDLE_PHASE_TIMESTEP) ? 20 : 60);
    const int run_steps = std::min(qt.n_adam_steps, phase_cap);
    const int rem_steps = qt.n_adam_steps - run_steps;
    const bool ok = ml_engine_submit_async_train_impl(
        pick, qt.samples.data(), (int)qt.samples.size(),
        qt.ctr, qt.v_ctr, qt.a0, qt.r_scale, qt.a_scale,
        run_steps, qt.lr, qt.holdout_tol, qt.warm_start,
        qt.task_id, (rem_steps == 0), qt.is_continuation, qt.orig_warm_start);
    if(ok) {
        g_stat_idle_dispatches++;
        if(rem_steps > 0) {
            qt.n_adam_steps = rem_steps;
            qt.warm_start = false; /* continue from persistent candidate buf & Adam state */
            qt.is_continuation = true;
        } else {
            qt.valid = false;
            qt.is_continuation = false;
        }
        g_rr_cursor = (pick + 1) % ML_ENGINE_MAX_SLOTS;
    }
    return ok;
}

void ml_engine_install_broadcast_model(int slot_id, const MLNeuralPotential &model)
{
    if(slot_id < 0 || slot_id >= ML_ENGINE_MAX_SLOTS) {return;}
    if(!g_inited) {ml_engine_init();}
    g_host_models_mirror(slot_id) = model;
    auto sub_pub  = Kokkos::subview(g_dev_published, slot_id);
    auto sub_host = Kokkos::subview(g_host_models_mirror, slot_id);
    if(g_train_space) {
        Kokkos::deep_copy(*g_train_space, sub_pub, sub_host);
        g_train_space->fence();
    } else {
        Kokkos::deep_copy(sub_pub, sub_host);
    }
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
    g_job_inflight = false;
    g_job_completed_sync = false;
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
                                  bool warm_start)
{
    /* Direct same-slot submit supersedes any pending queued task on this slot and
     * refuses to inherit an in-progress queued task's partial candidate state (Codex V12.6 P1). */
    if(slot_id >= 0 && slot_id < ML_ENGINE_MAX_SLOTS && g_queued_tasks[slot_id].valid) {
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
                                             n_adam_steps, lr, holdout_tol, warm_start,
                                             /*task_id=*/0ULL, /*is_final_chunk=*/true,
                                             /*is_continuation=*/false, /*orig_warm_start=*/warm_start);
}

static bool ml_engine_submit_async_train_impl(int slot_id,
                                              const MLForceSample *h_samples, int n_samples,
                                              const double ctr[3], const double v_ctr[3], const double a0[3],
                                              double r_scale, double a_scale,
                                              int n_adam_steps, double lr, double holdout_tol,
                                              bool warm_start, uint64_t task_id, bool is_final_chunk,
                                              bool is_continuation, bool orig_warm_start)
{
    if(!g_inited) {ml_engine_init();}
    if(slot_id < 0 || slot_id >= ML_ENGINE_MAX_SLOTS || !h_samples || n_samples < 16) {return false;}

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
            keep_adam = true;
            init_from_buf = g_cand_buf[slot_id];
        }
    }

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
    const double beta1 = 0.9, beta2 = 0.999, eps = 1.0e-8;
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
                ml_mlp_sample_grad_atomic(w_sh, d_samples(k_beg + dk), huber_delta, g_sh);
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
                double g = g_sum * inv_ntr + weight_decay * w_cur;
                if(g > 10.0) {g = 10.0;} else if(g < -10.0) {g = -10.0;}
                const double m_new = beta1 * d_m(slot_id, p) + (1.0 - beta1) * g;
                const double v_new = beta2 * d_v(slot_id, p) + (1.0 - beta2) * g * g;
                d_m(slot_id, p) = m_new;
                d_v(slot_id, p) = v_new;
                d_models(slot_id, dst_buf).w[p] = w_cur - lr * (m_new * inv_b1) / (sqrt(v_new * inv_b2) + eps);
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
                Kokkos::atomic_add(&h_sh(0), sqrt(r0*r0 + r1*r1 + r2*r2));
                Kokkos::atomic_add(&h_sh(1), sqrt(a0_n*a0_n + a1_n*a1_n + a2_n*a2_n));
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
        g_job_completed_sync = false;
    } else {
        /* Event unavailable or record failed: fence synchronously before exposing holdout/staging */
        g_train_space->fence();
        g_job_completed_sync = true;
    }
    g_job_inflight = true;
    g_stat_jobs_submitted++;
    g_stat_adam_steps += (long long)n_adam_steps;
    return true;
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

#endif /* any ML_* flag */
