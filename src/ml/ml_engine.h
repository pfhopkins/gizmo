#ifndef GIZMO_ML_ENGINE_H
#define GIZMO_ML_ENGINE_H

/* Single-Source-of-Truth Device-Resident Asynchronous Kokkos ML Engine (src/ml/ml_engine.{h,cc}).
 *
 * Architectural invariants:
 *  1. 100% Kokkos device-resident (Kokkos::DefaultExecutionSpace): persistent bounded device
 *     memory pools, zero per-step allocations, O(N_active) tiny-N early exit.
 *  2. Asynchronous idle-GPU training: secondary non-blocking execution-space instance created via
 *     Kokkos::Experimental::partition_space(DefaultExecutionSpace(), 1, 1) + GizmoGpuEvent polling,
 *     overlapping neural training with host-bound domain decomposition, tree builds, and MPI.
 *  3. Immutable device sample ring + double-buffered generation-stamped model slots (slot 0 / 1):
 *     inference reads active_slot while async training updates 1 - active_slot; atomic swap occurs
 *     only after an on-device holdout residual gate passes.
 *  4. Conservative on-device neural potential (3 -> 16 -> 16 -> 1 smooth tanh MLP, 353 params):
 *     exact analytic forward-mode (Phi, a = -grad Phi, T = -grad^2 Phi) and exact reverse-mode
 *     batched Adam on device with zero external runtime dependencies. */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include "ml_backend.h"
#include "ml_halo_surrogate.h"
#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif

#if defined(ML_SHARED_FIELD_PATCHES) || defined(ML_SFP_SPARSE_POISSON) || defined(ML_DEEP_ORBIT) || defined(ML_NEURAL_POTENTIAL) || defined(ML_NBODY_ACCELERATION)

constexpr int ML_MLP_IN      = 3;
constexpr int ML_MLP_H1      = 16;
constexpr int ML_MLP_H2      = 16;
constexpr int ML_MLP_NPARAMS = (ML_MLP_H1 * ML_MLP_IN) + ML_MLP_H1
                             + (ML_MLP_H2 * ML_MLP_H1) + ML_MLP_H2
                             + ML_MLP_H2 + 1; /* 48 + 16 + 256 + 16 + 16 + 1 = 353 */

constexpr int ML_ENGINE_MAX_SLOTS      = 16;   /* up to 16 concurrent persistent neural potentials (e.g. peaks) */
constexpr int ML_ENGINE_MAX_VEC_SLOTS  = 8;    /* up to 8 concurrent general vector/flux MLP slots (lazy-allocated) */
constexpr int ML_ENGINE_MAX_HALO_SLOTS = 8;    /* up to 8 concurrent curl-free B-spline halo surrogates (lazy-allocated) */
constexpr int ML_ENGINE_MAX_SAMPLES    = 4096; /* bounded immutable sample ring capacity per training job */

constexpr int ML_VEC_MAX_IN     = 8;
constexpr int ML_VEC_MAX_OUT    = 4;
constexpr int ML_VEC_H          = 16;
constexpr int ML_VEC_MAX_PARAMS = (ML_VEC_H * ML_VEC_MAX_IN) + ML_VEC_H
                                + (ML_VEC_H * ML_VEC_H) + ML_VEC_H
                                + (ML_VEC_MAX_OUT * ML_VEC_H) + ML_VEC_MAX_OUT; /* 128+16+256+16+64+4 = 484 */

/* Model architecture tag (zero device vtables: dispatched by enum inside KOKKOS_INLINE_FUNCTION) */
enum MlModelKind : int {
    ML_MODEL_POTENTIAL_MLP  = 0, /* conservative scalar potential Phi(u) -> (Phi, -grad Phi, -hess Phi) */
    ML_MODEL_VECTOR_MLP     = 1, /* general D_in -> 16 -> 16 -> D_out smooth tanh vector/flux regressor */
    ML_MODEL_HALO_SURROGATE = 2  /* curl-free 90-param C^2 cubic B-spline x real-harmonic (l=0,1,2) halo */
};

/* Pluggable per-sample loss normalization */
enum MlLossKind : int {
    ML_LOSS_HUBER_ABS = 0, /* absolute-scale Huber loss on (y_pred - y_target) */
    ML_LOSS_HUBER_REL = 1  /* relative-weighted Huber loss normalized by max(|y_target|, 0.1) */
};

/* Compact device-callable conservative neural potential: 3 -> 16 -> 16 -> 1 smooth tanh MLP.
 * Parameterizes normalized potential Phi_hat(u) where u = (x - ctr) / r_scale.
 * Physical acceleration: a(x) = -(phi_scale / r_scale) * grad_u Phi_hat(u) + a0
 * Physical tidal tensor: T(x) = -(phi_scale / r_scale^2) * hess_u Phi_hat(u) (symmetric, curl-free a). */
struct MLNeuralPotential
{
    /* Flat parameter vector w[0..ML_MLP_NPARAMS-1]:
     *   W1: [0 .. 47]    (16 x 3)
     *   b1: [48 .. 63]   (16)
     *   W2: [64 .. 319]  (16 x 16)
     *   b2: [320 .. 335] (16)
     *   W3: [336 .. 351] (16)
     *   b3: [352]        (1) */
    double w[ML_MLP_NPARAMS];

    /* Coordinate frame & physical normalization captured at training submission */
    double ctr[3];
    double v_ctr[3];
    double a0[3];
    double r_scale;
    double a_scale;
    double holdout_rel_err;
    int    valid;
    int    generation;

    /* Exact analytic forward pass: evaluates Phi_hat(u) and gradient g_u = dPhi_hat/du (3 components). */
    KOKKOS_INLINE_FUNCTION
    void eval_phi_grad_u(const double u[3], double &phi_hat, double g_u[3]) const
    {
        const double *W1 = w;
        const double *b1 = w + 48;
        const double *W2 = w + 64;
        const double *b2 = w + 320;
        const double *W3 = w + 336;
        const double  b3 = w[352];

        double h1[ML_MLP_H1], dh1[ML_MLP_H1];
        for(int i = 0; i < ML_MLP_H1; i++) {
            const double z = W1[i * 3 + 0] * u[0] + W1[i * 3 + 1] * u[1] + W1[i * 3 + 2] * u[2] + b1[i];
            const double t = tanh(z);
            h1[i]  = t;
            dh1[i] = 1.0 - t * t;
        }

        double dh2[ML_MLP_H2];
        double out = b3;
        for(int j = 0; j < ML_MLP_H2; j++) {
            double z = b2[j];
            const double *row = W2 + j * ML_MLP_H1;
            for(int i = 0; i < ML_MLP_H1; i++) {z += row[i] * h1[i];}
            const double t = tanh(z);
            dh2[j] = 1.0 - t * t;
            out += W3[j] * t;
        }
        phi_hat = out;

        /* Exact reverse-mode spatial gradient g_u = d(phi_hat)/du */
        double s1[ML_MLP_H1];
        for(int i = 0; i < ML_MLP_H1; i++) {
            double acc = 0.0;
            for(int j = 0; j < ML_MLP_H2; j++) {
                acc += (W3[j] * dh2[j]) * W2[j * ML_MLP_H1 + i];
            }
            s1[i] = acc * dh1[i];
        }
        g_u[0] = 0.0; g_u[1] = 0.0; g_u[2] = 0.0;
        for(int i = 0; i < ML_MLP_H1; i++) {
            g_u[0] += s1[i] * W1[i * 3 + 0];
            g_u[1] += s1[i] * W1[i * 3 + 1];
            g_u[2] += s1[i] * W1[i * 3 + 2];
        }
    }

    /* Exact analytic forward pass for Phi_hat, grad_u (3), and symmetric Hessian H_u (3x3).
     * Uses exact 2nd-order chain rule: H(f(z)) = f'(z) H_z + f''(z) g_z g_z^T. */
    KOKKOS_INLINE_FUNCTION
    void eval_phi_grad_hess_u(const double u[3], double &phi_hat, double g_u[3], double H_u[3][3]) const
    {
        const double *W1 = w;
        const double *b1 = w + 48;
        const double *W2 = w + 64;
        const double *b2 = w + 320;
        const double *W3 = w + 336;
        const double  b3 = w[352];

        double h1[ML_MLP_H1], dh1[ML_MLP_H1], d2h1[ML_MLP_H1];
        for(int i = 0; i < ML_MLP_H1; i++) {
            const double z = W1[i * 3 + 0] * u[0] + W1[i * 3 + 1] * u[1] + W1[i * 3 + 2] * u[2] + b1[i];
            const double t = tanh(z);
            const double dt = 1.0 - t * t;
            h1[i]   = t;
            dh1[i]  = dt;
            d2h1[i] = -2.0 * t * dt;
        }

        double dh2[ML_MLP_H2], d2h2[ML_MLP_H2];
        double dz2[ML_MLP_H2][3];
        double out = b3;
        for(int j = 0; j < ML_MLP_H2; j++) {
            double z = b2[j];
            double g0 = 0.0, g1 = 0.0, g2 = 0.0;
            const double *row = W2 + j * ML_MLP_H1;
            for(int i = 0; i < ML_MLP_H1; i++) {
                const double wij = row[i];
                z += wij * h1[i];
                const double wdh = wij * dh1[i];
                g0 += wdh * W1[i * 3 + 0];
                g1 += wdh * W1[i * 3 + 1];
                g2 += wdh * W1[i * 3 + 2];
            }
            const double t = tanh(z);
            const double dt = 1.0 - t * t;
            dh2[j]  = dt;
            d2h2[j] = -2.0 * t * dt;
            dz2[j][0] = g0; dz2[j][1] = g1; dz2[j][2] = g2;
            out += W3[j] * t;
        }
        phi_hat = out;

        /* First derivative g_u = sum_j W3[j] * dh2[j] * dz2[j] */
        g_u[0] = 0.0; g_u[1] = 0.0; g_u[2] = 0.0;
        for(int d1 = 0; d1 < 3; d1++)
            for(int d2 = 0; d2 < 3; d2++)
                H_u[d1][d2] = 0.0;

        double w3_dh2_W2[ML_MLP_H1];
        for(int i = 0; i < ML_MLP_H1; i++) {w3_dh2_W2[i] = 0.0;}

        for(int j = 0; j < ML_MLP_H2; j++) {
            const double c1 = W3[j] * dh2[j];
            const double c2 = W3[j] * d2h2[j];
            for(int d = 0; d < 3; d++) {g_u[d] += c1 * dz2[j][d];}
            for(int d1 = 0; d1 < 3; d1++) {
                for(int d2 = 0; d2 < 3; d2++) {
                    H_u[d1][d2] += c2 * dz2[j][d1] * dz2[j][d2];
                }
            }
            const double *row = W2 + j * ML_MLP_H1;
            for(int i = 0; i < ML_MLP_H1; i++) {w3_dh2_W2[i] += c1 * row[i];}
        }
        for(int i = 0; i < ML_MLP_H1; i++) {
            const double c = w3_dh2_W2[i] * d2h1[i];
            const double w0 = W1[i * 3 + 0], w1 = W1[i * 3 + 1], w2 = W1[i * 3 + 2];
            H_u[0][0] += c * w0 * w0; H_u[0][1] += c * w0 * w1; H_u[0][2] += c * w0 * w2;
            H_u[1][0] += c * w1 * w0; H_u[1][1] += c * w1 * w1; H_u[1][2] += c * w1 * w2;
            H_u[2][0] += c * w2 * w0; H_u[2][1] += c * w2 * w1; H_u[2][2] += c * w2 * w2;
        }
    }

    /* Evaluate physical acceleration a(x) at moving peak center c_now with per-axis wrap flags. */
    KOKKOS_INLINE_FUNCTION
    void eval_accel_dev(double px, double py, double pz,
                        double cx, double cy, double cz,
                        int wx, int wy, int wz, double bx, double by, double bz,
                        double &ax, double &ay, double &az) const
    {
        double dx = px - cx;
        double dy = py - cy;
        double dz = pz - cz;
        if(wx && bx > 0.0) { if(dx > 0.5*bx) dx -= bx; else if(dx < -0.5*bx) dx += bx; }
        if(wy && by > 0.0) { if(dy > 0.5*by) dy -= by; else if(dy < -0.5*by) dy += by; }
        if(wz && bz > 0.0) { if(dz > 0.5*bz) dz -= bz; else if(dz < -0.5*bz) dz += bz; }
        const double inv_r = 1.0 / (r_scale > 1.0e-30 ? r_scale : 1.0);
        const double u[3] = {dx * inv_r, dy * inv_r, dz * inv_r};
        double phi_hat = 0.0, g_u[3] = {0.0, 0.0, 0.0};
        eval_phi_grad_u(u, phi_hat, g_u);
        /* Physical acceleration: a = -a_scale * g_u + a0 */
        ax = -a_scale * g_u[0] + a0[0];
        ay = -a_scale * g_u[1] + a0[1];
        az = -a_scale * g_u[2] + a0[2];
    }
};

/* Immutable device sample record for async neural potential training */
struct MLForceSample
{
    double u[3];        /* normalized displacement (x - ctr) / r_scale */
    double a_target[3]; /* normalized target acceleration (a_exact - a0) / a_scale */
    double weight;      /* sample weight */
};

/* Compact device-callable general vector/flux MLP: D_in (<=8) -> 16 -> 16 -> D_out (<=4) tanh MLP.
 * Parameterizes normalized y_hat(x_hat) where x_hat[d] = (x[d] - x_mean[d]) / x_scale[d]
 * and y[k] = y_scale[k] * y_hat[k] + y_mean[k]. */
struct MLVectorMLP
{
    double w[ML_VEC_MAX_PARAMS];
    double x_mean[ML_VEC_MAX_IN];
    double x_scale[ML_VEC_MAX_IN];
    double y_mean[ML_VEC_MAX_OUT];
    double y_scale[ML_VEC_MAX_OUT];
    double holdout_rel_err;
    int    d_in;
    int    d_out;
    int    valid;
    int    generation;

    KOKKOS_INLINE_FUNCTION
    void eval_norm(const double *x_hat, double *y_hat) const
    {
        const double *W1 = w;
        const double *b1 = w + (ML_VEC_H * ML_VEC_MAX_IN);
        const double *W2 = b1 + ML_VEC_H;
        const double *b2 = W2 + (ML_VEC_H * ML_VEC_H);
        const double *W3 = b2 + ML_VEC_H;
        const double *b3 = W3 + (ML_VEC_MAX_OUT * ML_VEC_H);

        double h1[ML_VEC_H];
        for(int i = 0; i < ML_VEC_H; i++) {
            double z = b1[i];
            const double *row = W1 + i * ML_VEC_MAX_IN;
            for(int d = 0; d < d_in; d++) {z += row[d] * x_hat[d];}
            h1[i] = tanh(z);
        }
        double h2[ML_VEC_H];
        for(int j = 0; j < ML_VEC_H; j++) {
            double z = b2[j];
            const double *row = W2 + j * ML_VEC_H;
            for(int i = 0; i < ML_VEC_H; i++) {z += row[i] * h1[i];}
            h2[j] = tanh(z);
        }
        for(int k = 0; k < d_out; k++) {
            double out = b3[k];
            const double *row = W3 + k * ML_VEC_H;
            for(int j = 0; j < ML_VEC_H; j++) {out += row[j] * h2[j];}
            y_hat[k] = out;
        }
    }

    KOKKOS_INLINE_FUNCTION
    void eval_dev(const double *x, double *y) const
    {
        double x_hat[ML_VEC_MAX_IN];
        for(int d = 0; d < d_in; d++) {
            const double sc = (x_scale[d] > 1.0e-30) ? x_scale[d] : 1.0;
            x_hat[d] = (x[d] - x_mean[d]) / sc;
        }
        double y_hat[ML_VEC_MAX_OUT];
        eval_norm(x_hat, y_hat);
        for(int k = 0; k < d_out; k++) {
            y[k] = y_scale[k] * y_hat[k] + y_mean[k];
        }
    }
};

/* Immutable device sample record for general vector/flux MLP training */
struct MLVectorSample
{
    double x[ML_VEC_MAX_IN];  /* normalized input features */
    double y[ML_VEC_MAX_OUT]; /* normalized target outputs */
    double weight;            /* sample weight */
};

/* Engine lifecycle (call ml_engine_finalize() before gizmo_kokkos_finalize() in main.cc;
 * ml_engine_release_device_pools() is non-collective for gizmo_kokkos_finalize()) */
void ml_engine_init(void);
void ml_engine_release_device_pools(void);
void ml_engine_finalize(void);

/* Host-bound idle-GPU phase IDs where queued ML training tasks may be safely dispatched
 * onto the secondary stream without contending with foreground production GPU kernels. */
enum MlIdlePhase : int {
    ML_IDLE_PHASE_DOMAIN    = 0,
    ML_IDLE_PHASE_TREEBUILD = 1,
    ML_IDLE_PHASE_TIMESTEP  = 2,
    ML_IDLE_PHASE_EXPLICIT  = 3,
    ML_IDLE_PHASE_TREEWAIT  = 4,
    ML_IDLE_N_PHASES        = 5
};

/* Host-only duration brackets around idle-GPU phases (pure host timestamps, zero GPU fence).
 * Feeds the conservative lower-quantile (p25) idle-window duration estimator so training chunks
 * are sized to complete within typical host-bound intervals without stalling foreground fences. */
void ml_engine_idle_window_begin(int phase_id);
void ml_engine_idle_window_end(int phase_id);

/* Enqueue a bounded potential-MLP training task for slot_id (0..ML_ENGINE_MAX_SLOTS-1) without
 * launching any GPU kernel. Overwrites any older stale queued task for the same slot. */
void ml_engine_enqueue_train_task(int slot_id,
                                  const MLForceSample *h_samples, int n_samples,
                                  const double ctr[3], const double v_ctr[3], const double a0[3],
                                  double r_scale, double a_scale,
                                  int n_adam_steps, double lr, double holdout_tol,
                                  bool warm_start,
                                  int loss_kind = ML_LOSS_HUBER_ABS,
                                  double priority = 1.0,
                                  int opt_kind = ML_OPT_ADAM);

/* Enqueue a bounded general vector/flux MLP training task for vec_slot (0..ML_ENGINE_MAX_VEC_SLOTS-1). */
void ml_engine_enqueue_vector_task(int vec_slot, int d_in, int d_out,
                                   const MLVectorSample *h_samples, int n_samples,
                                   const double x_mean[ML_VEC_MAX_IN], const double x_scale[ML_VEC_MAX_IN],
                                   const double y_mean[ML_VEC_MAX_OUT], const double y_scale[ML_VEC_MAX_OUT],
                                   int n_adam_steps, double lr, double holdout_tol,
                                   bool warm_start,
                                   int loss_kind = ML_LOSS_HUBER_REL,
                                   double priority = 1.0,
                                   int opt_kind = ML_OPT_ADAM);

/* Enqueue an async curl-free softening-halo surrogate fit for halo_slot (0..ML_ENGINE_MAX_HALO_SLOTS-1). */
void ml_engine_enqueue_halo_task(int halo_slot,
                                 const MLHaloSample *h_samples, int n_fit, int n_hold,
                                 const double ctr[3], const double a0[3],
                                 double r_min, double r_max,
                                 double tol_a_med, double tol_a_p95,
                                 double priority = 2.0);

/* Dispatch at most one queued training task (highest priority+aging score across all model kinds)
 * onto the secondary stream if the training stream is free, the primary GPU execution space is idle,
 * and the phase's conservative duration budget covers fixed overhead + >=1 Adam step. */
bool ml_engine_dispatch_idle_tasks(int phase_id);

/* Submit an asynchronous on-device potential-MLP training job for slot_id (0..ML_ENGINE_MAX_SLOTS-1). */
bool ml_engine_submit_async_train(int slot_id,
                                  const MLForceSample *h_samples, int n_samples,
                                  const double ctr[3], const double v_ctr[3], const double a0[3],
                                  double r_scale, double a_scale,
                                  int n_adam_steps, double lr, double holdout_tol,
                                  bool warm_start,
                                  int loss_kind = ML_LOSS_HUBER_ABS,
                                  int opt_kind = ML_OPT_ADAM);

/* Submit an asynchronous on-device general vector-MLP training job for vec_slot (0..ML_ENGINE_MAX_VEC_SLOTS-1). */
bool ml_engine_submit_async_vector_train(int vec_slot, int d_in, int d_out,
                                         const MLVectorSample *h_samples, int n_samples,
                                         const double x_mean[ML_VEC_MAX_IN], const double x_scale[ML_VEC_MAX_IN],
                                         const double y_mean[ML_VEC_MAX_OUT], const double y_scale[ML_VEC_MAX_OUT],
                                         int n_adam_steps, double lr, double holdout_tol,
                                         bool warm_start,
                                         int loss_kind = ML_LOSS_HUBER_REL,
                                         int opt_kind = ML_OPT_ADAM);

/* Submit an asynchronous on-device curl-free halo surrogate fit on the secondary stream. */
bool ml_engine_submit_async_halo_fit(int halo_slot,
                                     const MLHaloSample *h_samples, int n_fit, int n_hold,
                                     const double ctr[3], const double a0[3],
                                     double r_min, double r_max,
                                     double tol_a_med, double tol_a_p95);

/* Non-blocking poll of the async training stream: if complete and holdout passed, swaps the
 * double-buffered model slot atomically and returns true. Never fences the primary stream! */
bool ml_engine_poll_and_publish(void);

/* Blocking fence of the async training stream (used only in unit tests or explicit sync points). */
void ml_engine_wait_for_train(void);

/* Install externally synchronized (e.g. MPI_Bcast'd) published models for all 3 model families
 * into both host mirror and device published view without blocking the primary stream. */
void ml_engine_install_broadcast_model(int slot_id, const MLNeuralPotential &model);
void ml_engine_install_broadcast_vector(int vec_slot, const MLVectorMLP &model);
void ml_engine_install_broadcast_halo(int halo_slot, const MLHaloSurrogate &model);

/* Versioned checksummed binary serialization of all valid published potential, vector & halo models
 * for GIZMO restart continuity (fail-closed on magic/version/checksum mismatch; supports v1 & v2). */
bool ml_engine_save_state(FILE *fd);
bool ml_engine_load_state(FILE *fd);

/* Override/inspect conservative idle-budget cost model parameters (ms). */
void ml_engine_set_cost_model_ms(double fixed_ms, double step_ms);
void ml_engine_get_cost_model_ms(double &fixed_ms, double &step_ms);

/* Read-only access to the currently published active model slot on host or device (all 3 families). */
bool ml_engine_get_active_model_host(int slot_id, MLNeuralPotential &out);
bool ml_engine_get_active_vector_host(int vec_slot, MLVectorMLP &out);
bool ml_engine_get_active_halo_host(int halo_slot, MLHaloSurrogate &out);
#ifdef KOKKOS_CORE_HPP
Kokkos::View<const MLNeuralPotential*, Kokkos::DefaultExecutionSpace> ml_engine_get_active_models_device(int &active_buf_out);
Kokkos::View<const MLVectorMLP*,       Kokkos::DefaultExecutionSpace> ml_engine_get_active_vectors_device(int &active_buf_out);
Kokkos::View<const MLHaloSurrogate*,   Kokkos::DefaultExecutionSpace> ml_engine_get_active_halos_device(int &active_buf_out);
#endif

/* Standalone exact-gradient self-tests (return max finite-difference discrepancies). */
void ml_engine_self_test_autodiff(double &max_grad_err, double &max_hess_err);
void ml_engine_self_test_vector_autodiff(double &max_param_grad_err);

#else

static inline void ml_engine_init(void) {}
static inline void ml_engine_finalize(void) {}
static inline void ml_engine_idle_window_begin(int) {}
static inline void ml_engine_idle_window_end(int) {}
static inline bool ml_engine_dispatch_idle_tasks(int) {return false;}

#endif /* any ML_* flag */

#endif /* GIZMO_ML_ENGINE_H */
