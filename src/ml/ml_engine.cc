/* Single-Source-of-Truth Device-Resident Asynchronous Kokkos ML Engine.
 *
 * Implements:
 *  - Persistent bounded device memory pools (zero per-step allocations, O(N_active) tiny-N).
 *  - Secondary non-blocking Kokkos execution-space instance via Kokkos::Experimental::partition_space
 *    + GizmoGpuEvent polling (reusing GIZMO's canonical async GPU infrastructure).
 *  - Immutable device sample ring + double-buffered generation-stamped model slots.
 *  - Exact analytic forward-mode (Phi, grad Phi, Hess Phi) and exact reverse-mode batched Adam
 *    for the 3 -> 16 -> 16 -> 1 smooth tanh conservative neural potential (353 params). */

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

#if defined(ML_SHARED_FIELD_PATCHES) || defined(ML_SFP_SPARSE_POISSON) || defined(ML_SFP_SPARSE_SHADOW) || defined(ML_DEEP_ORBIT) || defined(ML_NEURAL_POTENTIAL) || defined(ML_NBODY_ACCELERATION)

namespace {

using ExecSpace = Kokkos::DefaultExecutionSpace;
using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
using TeamMember = TeamPolicy::member_type;

/* Persistent engine state (initialized lazily, drained & freed in ml_engine_finalize() before Kokkos::finalize) */
static bool       g_inited = false;
static ExecSpace *g_train_space = nullptr;
static GizmoGpuEvent g_train_event;
static bool       g_event_created = false;
static bool       g_job_inflight = false;

/* Pending job metadata for atomic double-buffered publication */
static int        g_pending_slot = -1;
static int        g_pending_buf  = 1;
static int        g_active_buf   = 0;
static double     g_pending_holdout_tol = 0.25;

/* Persistent bounded device pools */
static Kokkos::View<MLNeuralPotential*[2], ExecSpace> g_dev_models;      /* [ML_ENGINE_MAX_SLOTS][2] double-buffered */
static Kokkos::View<MLForceSample*, ExecSpace>        g_dev_samples;     /* [ML_ENGINE_MAX_SAMPLES] immutable ring */
static Kokkos::View<double*, ExecSpace>               g_dev_grad;        /* [ML_MLP_NPARAMS] */
static Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace> g_dev_adam_m;    /* [ML_ENGINE_MAX_SLOTS][ML_MLP_NPARAMS] */
static Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace> g_dev_adam_v;    /* [ML_ENGINE_MAX_SLOTS][ML_MLP_NPARAMS] */
static Kokkos::View<int*, ExecSpace>                  g_dev_adam_t;      /* [ML_ENGINE_MAX_SLOTS] */
static Kokkos::View<double*, Kokkos::SharedSpace>     g_shared_holdout;  /* [2]: [0]=rel_err, [1]=pass_flag */
static Kokkos::View<MLNeuralPotential*, Kokkos::HostSpace> g_host_models_mirror; /* [ML_ENGINE_MAX_SLOTS] */
static Kokkos::View<MLForceSample*, Kokkos::HostSpace>     g_host_samples_stage; /* persistent async H2D staging */
static Kokkos::View<MLNeuralPotential, Kokkos::HostSpace>  g_host_init_stage;    /* persistent async H2D staging */

/* Telemetry */
static long long g_stat_jobs_submitted = 0;
static long long g_stat_jobs_skipped_busy = 0;
static long long g_stat_published = 0;
static long long g_stat_rejected_holdout = 0;
static long long g_stat_adam_steps = 0;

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
    for(int i = 0; i < 48; i++)  {m.w[i] = s1 * next_u();}
    for(int i = 48; i < 64; i++) {m.w[i] = 0.0;}
    for(int i = 64; i < 320; i++) {m.w[i] = s2 * next_u();}
    for(int i = 320; i < 336; i++) {m.w[i] = 0.0;}
    for(int i = 336; i < 352; i++) {m.w[i] = s3 * next_u();}
    m.w[352] = 0.0;
    m.valid = 0;
    m.generation = 0;
    m.holdout_rel_err = 1.0e30;
}

/* Exact analytic reverse-mode gradient of force loss w.r.t. all 353 MLP parameters for one sample.
 * Loss for sample k: ell = w_k * huber_delta(|| (-g_u) - a_target ||).
 * Accumulates d(ell)/dw into grad_out[0..ML_MLP_NPARAMS-1]. */
KOKKOS_INLINE_FUNCTION
void ml_mlp_sample_grad(const double *w, const MLForceSample &s, double huber_delta,
                        double *grad_out)
{
    const double *W1 = w;
    const double *b1 = w + 48;
    const double *W2 = w + 64;
    const double *b2 = w + 320;
    const double *W3 = w + 336;

    double h1[ML_MLP_H1], dh1[ML_MLP_H1], d2h1[ML_MLP_H1];
    for(int i = 0; i < ML_MLP_H1; i++) {
        const double z = W1[i * 3 + 0] * s.u[0] + W1[i * 3 + 1] * s.u[1] + W1[i * 3 + 2] * s.u[2] + b1[i];
        const double t = tanh(z);
        const double dt = 1.0 - t * t;
        h1[i]   = t;
        dh1[i]  = dt;
        d2h1[i] = -2.0 * t * dt;
    }

    double dh2[ML_MLP_H2], d2h2[ML_MLP_H2];
    for(int j = 0; j < ML_MLP_H2; j++) {
        double z = b2[j];
        const double *row = W2 + j * ML_MLP_H1;
        for(int i = 0; i < ML_MLP_H1; i++) {z += row[i] * h1[i];}
        const double t = tanh(z);
        const double dt = 1.0 - t * t;
        dh2[j]  = dt;
        d2h2[j] = -2.0 * t * dt;
    }

    double p[ML_MLP_H2];
    for(int j = 0; j < ML_MLP_H2; j++) {p[j] = W3[j] * dh2[j];}

    double q[ML_MLP_H1], s1[ML_MLP_H1];
    double g_u[3] = {0.0, 0.0, 0.0};
    for(int i = 0; i < ML_MLP_H1; i++) {
        double qi = 0.0;
        for(int j = 0; j < ML_MLP_H2; j++) {qi += W2[j * ML_MLP_H1 + i] * p[j];}
        q[i]  = qi;
        s1[i] = qi * dh1[i];
        g_u[0] += s1[i] * W1[i * 3 + 0];
        g_u[1] += s1[i] * W1[i * 3 + 1];
        g_u[2] += s1[i] * W1[i * 3 + 2];
    }

    /* Residual r = (-g_u) - a_target; Huber gradient d(ell)/d(g_u) = -scale * r */
    const double r0 = (-g_u[0]) - s.a_target[0];
    const double r1 = (-g_u[1]) - s.a_target[1];
    const double r2 = (-g_u[2]) - s.a_target[2];
    const double rnorm = sqrt(r0 * r0 + r1 * r1 + r2 * r2);
    const double hfac = (rnorm > huber_delta && rnorm > 1.0e-30) ? (huber_delta / rnorm) : 1.0;
    const double scale = s.weight * hfac;
    const double e[3] = {-scale * r0, -scale * r1, -scale * r2};

    /* Reverse pass through D = e . g_u = sum_i q_i * dh1_i * c_i */
    double c[ML_MLP_H1], hc[ML_MLP_H1];
    for(int i = 0; i < ML_MLP_H1; i++) {
        c[i]  = W1[i * 3 + 0] * e[0] + W1[i * 3 + 1] * e[1] + W1[i * 3 + 2] * e[2];
        hc[i] = dh1[i] * c[i];
        /* Direct W1 term */
        grad_out[i * 3 + 0] += s1[i] * e[0];
        grad_out[i * 3 + 1] += s1[i] * e[1];
        grad_out[i * 3 + 2] += s1[i] * e[2];
    }

    double zb2[ML_MLP_H2];
    for(int j = 0; j < ML_MLP_H2; j++) {
        double pb = 0.0;
        const double *row = W2 + j * ML_MLP_H1;
        for(int i = 0; i < ML_MLP_H1; i++) {pb += row[i] * hc[i];}
        /* W3 gradient */
        grad_out[336 + j] += pb * dh2[j];
        /* z2 adjoint */
        const double z2b = pb * W3[j] * d2h2[j];
        zb2[j] = z2b;
        /* b2 gradient */
        grad_out[320 + j] += z2b;
        /* W2 gradient (direct via q_i + indirect via z2_j) */
        const double pj = p[j];
        for(int i = 0; i < ML_MLP_H1; i++) {
            grad_out[64 + j * ML_MLP_H1 + i] += pj * hc[i] + z2b * h1[i];
        }
    }

    for(int i = 0; i < ML_MLP_H1; i++) {
        double back_h1 = 0.0;
        for(int j = 0; j < ML_MLP_H2; j++) {back_h1 += zb2[j] * W2[j * ML_MLP_H1 + i];}
        const double z1b = q[i] * c[i] * d2h1[i] + back_h1 * dh1[i];
        grad_out[48 + i] += z1b;
        grad_out[i * 3 + 0] += z1b * s.u[0];
        grad_out[i * 3 + 1] += z1b * s.u[1];
        grad_out[i * 3 + 2] += z1b * s.u[2];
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

    g_dev_models   = Kokkos::View<MLNeuralPotential*[2], ExecSpace>("ml_eng_models", ML_ENGINE_MAX_SLOTS);
    g_dev_samples  = Kokkos::View<MLForceSample*, ExecSpace>("ml_eng_samples", ML_ENGINE_MAX_SAMPLES);
    g_dev_grad     = Kokkos::View<double*, ExecSpace>("ml_eng_grad", ML_MLP_NPARAMS);
    g_dev_adam_m   = Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace>("ml_eng_adam_m", ML_ENGINE_MAX_SLOTS);
    g_dev_adam_v   = Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace>("ml_eng_adam_v", ML_ENGINE_MAX_SLOTS);
    g_dev_adam_t   = Kokkos::View<int*, ExecSpace>("ml_eng_adam_t", ML_ENGINE_MAX_SLOTS);
    g_shared_holdout = Kokkos::View<double*, Kokkos::SharedSpace>("ml_eng_holdout", 2);
    g_host_models_mirror = Kokkos::View<MLNeuralPotential*, Kokkos::HostSpace>("ml_eng_host_mirror", ML_ENGINE_MAX_SLOTS);
    g_host_samples_stage = Kokkos::View<MLForceSample*, Kokkos::HostSpace>("ml_eng_host_samples_stage", ML_ENGINE_MAX_SAMPLES);
    g_host_init_stage    = Kokkos::View<MLNeuralPotential, Kokkos::HostSpace>("ml_eng_host_init_stage");

    auto h_models = Kokkos::create_mirror_view(g_dev_models);
    for(int s = 0; s < ML_ENGINE_MAX_SLOTS; s++) {
        ml_init_weights_xavier(h_models(s, 0), 0x9E3779B97F4A7C15ULL + (uint64_t)s * 1315423911ULL);
        h_models(s, 1) = h_models(s, 0);
        g_host_models_mirror(s) = h_models(s, 0);
    }
    Kokkos::deep_copy(g_dev_models, h_models);
    Kokkos::deep_copy(g_dev_adam_m, 0.0);
    Kokkos::deep_copy(g_dev_adam_v, 0.0);
    Kokkos::deep_copy(g_dev_adam_t, 0);
    g_shared_holdout(0) = 1.0e30;
    g_shared_holdout(1) = 0.0;

    g_active_buf = 0;
    g_pending_slot = -1;
    g_job_inflight = false;
    g_inited = true;
}

void ml_engine_finalize(void)
{
    if(g_inited) {
        if(g_train_space) {g_train_space->fence();}
        if(g_event_created) {g_train_event.destroy(); g_event_created = false;}
        delete g_train_space;
        g_train_space = nullptr;

        /* Release ALL Kokkos views BEFORE gizmo_kokkos_finalize()! */
        g_dev_models         = Kokkos::View<MLNeuralPotential*[2], ExecSpace>();
        g_dev_samples        = Kokkos::View<MLForceSample*, ExecSpace>();
        g_dev_grad           = Kokkos::View<double*, ExecSpace>();
        g_dev_adam_m         = Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace>();
        g_dev_adam_v         = Kokkos::View<double*[ML_MLP_NPARAMS], ExecSpace>();
        g_dev_adam_t         = Kokkos::View<int*, ExecSpace>();
        g_shared_holdout     = Kokkos::View<double*, Kokkos::SharedSpace>();
        g_host_models_mirror = Kokkos::View<MLNeuralPotential*, Kokkos::HostSpace>();
        g_host_samples_stage = Kokkos::View<MLForceSample*, Kokkos::HostSpace>();
        g_host_init_stage    = Kokkos::View<MLNeuralPotential, Kokkos::HostSpace>();
        g_inited = false;
    }

    /* Collective across ALL ranks: rank 0 may have initialized/submitted jobs while
     * non-root ranks never called ml_engine_init() (prevents MPI_Reduce deadlock). */
    long long loc[5] = {g_stat_jobs_submitted, g_stat_jobs_skipped_busy,
                        g_stat_published, g_stat_rejected_holdout, g_stat_adam_steps};
    long long glob[5] = {0, 0, 0, 0, 0};
    MPI_Reduce(loc, glob, 5, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    if(ThisTask == 0 && glob[0] > 0) {
        printf("ML_ENGINE summary: async_jobs=%lld busy_skips=%lld published=%lld rejected=%lld adam_steps=%lld\n",
               glob[0], glob[1], glob[2], glob[3], glob[4]);
        fflush(stdout);
    }
}

bool ml_engine_poll_and_publish(void)
{
    if(!g_inited || !g_job_inflight) {return false;}
    if(g_event_created) {
        const int st = g_train_event.query();
        if(st == GIZMO_GPU_EVENT_NOT_READY) {return false;}
        if(st == GIZMO_GPU_EVENT_ERROR) {
            g_job_inflight = false;
            g_pending_slot = -1;
            return false;
        }
    }
    /* Training stream finished: check on-device holdout pass flag */
    g_job_inflight = false;
    const double hold_err = g_shared_holdout(0);
    const bool passed = (g_shared_holdout(1) > 0.5 && std::isfinite(hold_err) && hold_err <= g_pending_holdout_tol);
    if(passed && g_pending_slot >= 0 && g_pending_slot < ML_ENGINE_MAX_SLOTS) {
        const int slot = g_pending_slot;
        const int dst_buf = g_pending_buf;
        g_active_buf = dst_buf;
        /* Update host mirror of the published slot for host inspection */
        auto sub_dev = Kokkos::subview(g_dev_models, slot, dst_buf);
        auto sub_host = Kokkos::subview(g_host_models_mirror, slot);
        Kokkos::deep_copy(sub_host, sub_dev);
        g_stat_published++;
        g_pending_slot = -1;
        return true;
    }
    g_stat_rejected_holdout++;
    g_pending_slot = -1;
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
    if(!g_inited) {ml_engine_init();}
    if(slot_id < 0 || slot_id >= ML_ENGINE_MAX_SLOTS || !h_samples || n_samples < 16) {return false;}

    /* Poll any previously running job without blocking */
    ml_engine_poll_and_publish();
    if(g_job_inflight) {
        g_stat_jobs_skipped_busy++;
        return false;
    }

    const int n_use = std::min(n_samples, ML_ENGINE_MAX_SAMPLES);
    const int n_hold = std::max(4, n_use / 5);
    const int n_train = n_use - n_hold;
    if(n_train < 8) {return false;}

    const int src_buf = g_active_buf;
    const int dst_buf = 1 - g_active_buf;
    g_pending_slot = slot_id;
    g_pending_buf  = dst_buf;
    g_pending_holdout_tol = holdout_tol;

    /* Copy immutable samples into persistent host staging buffer (safe for async H2D copy on g_train_space!) */
    memcpy(g_host_samples_stage.data(), h_samples, (size_t)n_use * sizeof(MLForceSample));
    auto h_sub = Kokkos::subview(g_host_samples_stage, Kokkos::make_pair(0, n_use));
    auto d_sub = Kokkos::subview(g_dev_samples, Kokkos::make_pair(0, n_use));
    Kokkos::deep_copy(*g_train_space, d_sub, h_sub);

    /* Stage initial weights into dst_buf (warm-start from src_buf or fresh Xavier) */
    auto d_models = g_dev_models;
    auto d_samples = g_dev_samples;
    auto d_grad = g_dev_grad;
    auto d_m = g_dev_adam_m;
    auto d_v = g_dev_adam_v;
    auto d_t = g_dev_adam_t;
    auto s_hold = g_shared_holdout;

    const double c0 = ctr[0], c1 = ctr[1], c2 = ctr[2];
    const double vc0 = v_ctr[0], vc1 = v_ctr[1], vc2 = v_ctr[2];
    const double a0x = a0[0], a0y = a0[1], a0z = a0[2];
    const double rs = (r_scale > 1.0e-30) ? r_scale : 1.0;
    const double as = (a_scale > 1.0e-30) ? a_scale : 1.0;

    if(!warm_start) {
        MLNeuralPotential &init_m = g_host_init_stage();
        ml_init_weights_xavier(init_m, 0x9E3779B97F4A7C15ULL + (uint64_t)(slot_id + 1) * 2654435761ULL);
        init_m.ctr[0] = c0; init_m.ctr[1] = c1; init_m.ctr[2] = c2;
        init_m.v_ctr[0] = vc0; init_m.v_ctr[1] = vc1; init_m.v_ctr[2] = vc2;
        init_m.a0[0] = a0x; init_m.a0[1] = a0y; init_m.a0[2] = a0z;
        init_m.r_scale = rs;
        init_m.a_scale = as;
        Kokkos::deep_copy(*g_train_space, Kokkos::subview(d_models, slot_id, dst_buf), g_host_init_stage);
        Kokkos::parallel_for("ml_eng_reset_adam", Kokkos::RangePolicy<ExecSpace>(*g_train_space, 0, ML_MLP_NPARAMS),
            KOKKOS_LAMBDA(const int p) {
                d_m(slot_id, p) = 0.0;
                d_v(slot_id, p) = 0.0;
                if(p == 0) {d_t(slot_id) = 0;}
            });
    } else {
        Kokkos::parallel_for("ml_eng_stage_warm", Kokkos::RangePolicy<ExecSpace>(*g_train_space, 0, 1),
            KOKKOS_LAMBDA(const int) {
                d_models(slot_id, dst_buf) = d_models(slot_id, src_buf);
                d_models(slot_id, dst_buf).ctr[0] = c0;
                d_models(slot_id, dst_buf).ctr[1] = c1;
                d_models(slot_id, dst_buf).ctr[2] = c2;
                d_models(slot_id, dst_buf).v_ctr[0] = vc0;
                d_models(slot_id, dst_buf).v_ctr[1] = vc1;
                d_models(slot_id, dst_buf).v_ctr[2] = vc2;
                d_models(slot_id, dst_buf).a0[0] = a0x;
                d_models(slot_id, dst_buf).a0[1] = a0y;
                d_models(slot_id, dst_buf).a0[2] = a0z;
                d_models(slot_id, dst_buf).r_scale = rs;
                d_models(slot_id, dst_buf).a_scale = as;
            });
    }

    /* Enqueue n_adam_steps of on-device batched Adam on the non-blocking training stream! */
    const double huber_delta = 1.0;
    const double weight_decay = 1.0e-5;
    const double beta1 = 0.9, beta2 = 0.999, eps = 1.0e-8;
    const double inv_ntr = 1.0 / (double)n_train;

    for(int step = 0; step < n_adam_steps; step++) {
        /* 1. Zero gradient accumulator */
        Kokkos::parallel_for("ml_eng_zero_grad", Kokkos::RangePolicy<ExecSpace>(*g_train_space, 0, ML_MLP_NPARAMS),
            KOKKOS_LAMBDA(const int p) { d_grad(p) = 0.0; });

        /* 2. Parallel gradient accumulation across training samples (multi-level team/lane reduction) */
        Kokkos::parallel_for("ml_eng_grad_accum", Kokkos::RangePolicy<ExecSpace>(*g_train_space, 0, n_train),
            KOKKOS_LAMBDA(const int k) {
                double loc_g[ML_MLP_NPARAMS];
                for(int p = 0; p < ML_MLP_NPARAMS; p++) {loc_g[p] = 0.0;}
                ml_mlp_sample_grad(d_models(slot_id, dst_buf).w, d_samples(k), huber_delta, loc_g);
                for(int p = 0; p < ML_MLP_NPARAMS; p++) {
                    Kokkos::atomic_add(&d_grad(p), loc_g[p]);
                }
            });

        /* 3. On-device Adam parameter update */
        Kokkos::parallel_for("ml_eng_adam_step", Kokkos::RangePolicy<ExecSpace>(*g_train_space, 0, ML_MLP_NPARAMS),
            KOKKOS_LAMBDA(const int p) {
                const int t_step = d_t(slot_id) + 1;
                double w_cur = d_models(slot_id, dst_buf).w[p];
                double g = d_grad(p) * inv_ntr + weight_decay * w_cur;
                if(g > 10.0) {g = 10.0;} else if(g < -10.0) {g = -10.0;}
                const double m_new = beta1 * d_m(slot_id, p) + (1.0 - beta1) * g;
                const double v_new = beta2 * d_v(slot_id, p) + (1.0 - beta2) * g * g;
                d_m(slot_id, p) = m_new;
                d_v(slot_id, p) = v_new;
                const double m_hat = m_new / (1.0 - pow(beta1, (double)t_step));
                const double v_hat = v_new / (1.0 - pow(beta2, (double)t_step));
                d_models(slot_id, dst_buf).w[p] = w_cur - lr * m_hat / (sqrt(v_hat) + eps);
            });

        Kokkos::parallel_for("ml_eng_bump_t", Kokkos::RangePolicy<ExecSpace>(*g_train_space, 0, 1),
            KOKKOS_LAMBDA(const int) { d_t(slot_id) += 1; });
    }

    /* 4. On-device holdout validation over [n_train .. n_use-1] */
    Kokkos::parallel_for("ml_eng_holdout_eval", Kokkos::RangePolicy<ExecSpace>(*g_train_space, 0, 1),
        KOKKOS_LAMBDA(const int) {
            const MLNeuralPotential &m = d_models(slot_id, dst_buf);
            double err_sum = 0.0, ref_sum = 0.0;
            for(int k = n_train; k < n_use; k++) {
                double phi_h = 0.0, g_u[3] = {0.0, 0.0, 0.0};
                m.eval_phi_grad_u(d_samples(k).u, phi_h, g_u);
                const double r0 = (-g_u[0]) - d_samples(k).a_target[0];
                const double r1 = (-g_u[1]) - d_samples(k).a_target[1];
                const double r2 = (-g_u[2]) - d_samples(k).a_target[2];
                const double a0_n = d_samples(k).a_target[0];
                const double a1_n = d_samples(k).a_target[1];
                const double a2_n = d_samples(k).a_target[2];
                err_sum += sqrt(r0 * r0 + r1 * r1 + r2 * r2);
                ref_sum += sqrt(a0_n * a0_n + a1_n * a1_n + a2_n * a2_n);
            }
            const double rel = (ref_sum > 1.0e-30) ? (err_sum / ref_sum) : 1.0e30;
            d_models(slot_id, dst_buf).holdout_rel_err = rel;
            d_models(slot_id, dst_buf).valid = (rel <= holdout_tol) ? 1 : 0;
            d_models(slot_id, dst_buf).generation += 1;
            s_hold(0) = rel;
            s_hold(1) = (rel <= holdout_tol) ? 1.0 : 0.0;
        });

    /* Record non-blocking event on g_train_space and return immediately (NO fence!) */
    if(g_event_created) {
        if(g_train_event.record(*g_train_space) != 0) {
            g_train_space->fence();
        }
    }
    g_job_inflight = true;
    g_stat_jobs_submitted++;
    g_stat_adam_steps += n_adam_steps;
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
    active_buf_out = g_active_buf;
    return Kokkos::subview(g_dev_models, Kokkos::ALL(), g_active_buf);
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
