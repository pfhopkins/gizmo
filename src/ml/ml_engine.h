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
#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif

#ifdef ML_NEURAL_POTENTIAL
#include <mpi.h>
#include "ml_backend.h"
#include "ml_engine_schema_dag.h"

constexpr int ML_MLP_IN      = 3;
constexpr int ML_MLP_H1      = 16;
constexpr int ML_MLP_H2      = 16;
constexpr int ML_MLP_NPARAMS = (ML_MLP_H1 * ML_MLP_IN) + ML_MLP_H1
                             + (ML_MLP_H2 * ML_MLP_H1) + ML_MLP_H2
                             + ML_MLP_H2 + 1; /* 48 + 16 + 256 + 16 + 16 + 1 = 353 */

constexpr int ML_ENGINE_MAX_SLOTS      = 16;   /* up to 16 concurrent persistent neural potentials (e.g. peaks) */
constexpr int ML_ENGINE_MAX_SAMPLES    = 4096; /* bounded immutable sample ring capacity per training job */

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

        /* Spill-free single-array evaluation (only h1[16] live; eliminates dh1/dh2/s1 stack spills on sm_100) */
        double h1[ML_MLP_H1];
        for(int i = 0; i < ML_MLP_H1; i++) {
            const double z = W1[i * 3 + 0] * u[0] + W1[i * 3 + 1] * u[1] + W1[i * 3 + 2] * u[2] + b1[i];
            h1[i] = tanh(z);
        }

        double out = b3;
        double g0 = 0.0, g1 = 0.0, g2 = 0.0;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll 1
#endif
        for(int j = 0; j < ML_MLP_H2; j++) {
            double z = b2[j];
            const double *row = W2 + j * ML_MLP_H1;
            double q0 = 0.0, q1 = 0.0, q2 = 0.0;
            for(int i = 0; i < ML_MLP_H1; i++) {
                const double hi   = h1[i];
                const double wij  = row[i];
                const double wdhi = wij * (1.0 - hi * hi);
                z  += wij * hi;
                q0 += wdhi * W1[i * 3 + 0];
                q1 += wdhi * W1[i * 3 + 1];
                q2 += wdhi * W1[i * 3 + 2];
            }
            const double t  = tanh(z);
            const double cj = W3[j] * (1.0 - t * t);
            out += W3[j] * t;
            g0  += cj * q0;
            g1  += cj * q1;
            g2  += cj * q2;
        }
        phi_hat = out;
        g_u[0] = g0; g_u[1] = g1; g_u[2] = g2;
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

    /* Evaluate physical acceleration a(x) at moving peak center c_now with per-axis wrap flags.
     * Applies a strictly conservative C^2 coordinate compactification u~(u) = (f(r)/r) * u outside
     * the unit ball (f(r)=r for r<=1, f(r)=1+0.5*tanh(2*(r-1)) in (1,1.5) for r>1) so a = -grad Phi_hat(u~(u))
     * is exact identity on |u|<=1, C^2-smooth at |u|=1, strictly curl-free everywhere, gauge-independent,
     * and bounded strictly inside |u~|<1.5 forever (preventing OOD extrapolation blowup). */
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
        const double u2 = u[0]*u[0] + u[1]*u[1] + u[2]*u[2];
        double u_eval[3] = {u[0], u[1], u[2]};
        double s_t = 1.0, df_dr = 1.0;
        if(u2 > 1.0) {
            const double ru = sqrt(u2);
            const double th = tanh(2.0 * (ru - 1.0));
            const double f_r = 1.0 + 0.5 * th;
            df_dr = 1.0 - th * th;
            s_t = f_r / ru;
            u_eval[0] = u[0] * s_t;
            u_eval[1] = u[1] * s_t;
            u_eval[2] = u[2] * s_t;
        }
        double phi_hat = 0.0, g_u[3] = {0.0, 0.0, 0.0};
        eval_phi_grad_u(u_eval, phi_hat, g_u);
        if(u2 > 1.0) {
            const double ug = (u[0]*g_u[0] + u[1]*g_u[1] + u[2]*g_u[2]) / u2;
            const double c_r = (df_dr - s_t) * ug;
            g_u[0] = s_t * g_u[0] + c_r * u[0];
            g_u[1] = s_t * g_u[1] + c_r * u[1];
            g_u[2] = s_t * g_u[2] + c_r * u[2];
        }
        /* Physical acceleration: a = -a_scale * grad_u[Phi_hat(u~(u))] + a0 */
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

/* Engine lifecycle (call ml_engine_init_runtime() once in begrun.cc after operator registration;
 * call ml_engine_finalize() before gizmo_kokkos_finalize() in main.cc;
 * ml_engine_release_device_pools() is non-collective for controlled-stop shutdown). */
void ml_engine_init(void);
bool ml_engine_init_runtime(void);
void ml_engine_release_device_pools(void);
void ml_engine_finalize(void);
void ml_engine_drain_deferred_frees_safe(void);
bool ml_engine_step_cpu_bounded(void);
bool ml_engine_has_staged_publish(void);
void ml_engine_set_hermite_publish_ready(int ready);
int  ml_engine_consume_hermite_publish_ready(void);
/* Gravity import-completeness reduction (sum of local[0..2] into total[0..2]) used by Hermite builds.
 * With carry_readiness=1 the same MPI_Allreduce also carries this rank's staged-publish bit and sets
 * the readiness consumed at the step-boundary publish; with 0 it leaves the readiness untouched. */
void ml_engine_hermite_reduce_import_tally(const long long local[3], long long total[3],
                                           int carry_readiness, MPI_Comm comm);

/* Host-bound idle-GPU phase IDs where queued ML training tasks may be safely dispatched
 * onto the secondary stream without contending with foreground production GPU kernels. */
enum MlIdlePhase : int {
    ML_IDLE_PHASE_DOMAIN    = 0,
    ML_IDLE_PHASE_TREEBUILD = 1,   /* main gravity tree build: host-side pseudo-data issue + LET payload/pack (forcetree.cc, let_pack.cc) */
    ML_IDLE_PHASE_TIMESTEP  = 2,
    ML_IDLE_PHASE_EXPLICIT  = 3,
    ML_IDLE_PHASE_TREEWAIT  = 4,
    ML_IDLE_PHASE_NLR_WAIT  = 5,
    ML_IDLE_PHASE_COOLING   = 6,
    ML_IDLE_PHASE_GHOST     = 7,   /* pure MPI wait corridors in ghost_exchange.cc */
    ML_IDLE_N_PHASES        = 8
};

/* Host-only duration brackets around idle-GPU phases (pure host timestamps, zero GPU fence).
 * Feeds the conservative lower-quantile (p25) idle-window duration estimator so training chunks
 * are sized to complete within typical host-bound intervals without stalling foreground fences. */
void ml_engine_idle_window_begin(int phase_id);
void ml_engine_idle_window_end(int phase_id);
bool ml_engine_idle_tick_if_ready(int phase_id);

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

/* Dispatch at most one queued training task (highest priority+aging score)
 * onto the secondary stream if the training stream is free, the primary GPU execution space is idle,
 * and the phase's conservative duration budget covers fixed overhead + >=4 Adam steps. */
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

/* Non-blocking poll of the async training stream: if complete and holdout passed, swaps the
 * double-buffered model slot atomically and returns true. Never fences the primary stream! */
bool ml_engine_poll_and_publish(void);

/* Blocking fence of the async training stream (used only in unit tests or explicit sync points). */
void ml_engine_wait_for_train(void);

/* Install an externally synchronized (e.g. MPI_Bcast'd) published potential model
 * into both host mirror and device published view without blocking the primary stream. */
void ml_engine_install_broadcast_model(int slot_id, const MLNeuralPotential &model);

/* Versioned checksummed binary serialization of all valid published potential models
 * for GIZMO restart continuity (fail-closed on magic/version/checksum mismatch). */
bool ml_engine_save_state(FILE *fd);
bool ml_engine_load_state(FILE *fd);

/* Override/inspect conservative idle-budget cost model parameters (ms). */
void ml_engine_set_cost_model_ms(double fixed_ms, double step_ms);
void ml_engine_get_cost_model_ms(double &fixed_ms, double &step_ms);

/* Read-only access to the currently published active model slot on host or device. */
bool ml_engine_get_active_model_host(int slot_id, MLNeuralPotential &out, bool do_poll = true);
#ifdef KOKKOS_CORE_HPP
Kokkos::View<const MLNeuralPotential*, Kokkos::DefaultExecutionSpace> ml_engine_get_active_models_device(int &active_buf_out);
#endif

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
/* Standalone exact-gradient self-test (returns max finite-difference discrepancies). */
void ml_engine_self_test_autodiff(double &max_grad_err, double &max_hess_err);
#endif

/* ============================================================================
 * Generic Modular Operator Registry, Composable Layers, & Autodiff Core
 * ============================================================================ */

constexpr int ML_MAX_OPERATORS           = 16;
constexpr int ML_MAX_SLOTS_PER_OP        = 16;
constexpr int ML_MAX_SLOTS_TOTAL         = 104; /* 48 Deep Orbit + 2 Smoke + 12 Superstep + 32 CoreFlow (16*2) + 3 Cooling + 1 RT = 98 <= 104 (~155 MiB <= 256 MiB HBM) */
constexpr int ML_MAX_LAYERS              = 8;
constexpr int ML_MAX_WIDTH               = 64;
constexpr int ML_MAX_ONLINE_WIDTH        = 64;
constexpr int ML_MAX_DIM                 = 32;
constexpr int ML_MAX_ONLINE_PARAMS       = 4096;
constexpr int ML_MAX_EXPORT_PARAMS       = 8192;
constexpr int ML_MAX_AUX_PER_MODEL       = 128;
constexpr int ML_MAX_ONLINE_SAMPLE_STRIDE = 32;

enum MlLayerKind : int {
    ML_LAYER_DENSE       = 0, /* y = act(W * x + b) */
    ML_LAYER_RESIDUAL    = 1, /* y = x + act(W * x + b), requires in_dim == out_dim */
    ML_LAYER_FOURIER_POS = 2, /* layer-0 [x, sin(2^k pi x), cos(2^k pi x)], 0 trainable params */
    ML_LAYER_AFFINE_NORM = 3  /* y[i] = (x[i] - mean[i]) * inv_scale[i] from aux buffer */
};

enum MlActKind : int {
    ML_ACT_LINEAR    = 0,
    ML_ACT_TANH      = 1,
    ML_ACT_SILU      = 2, /* x * sigmoid(x), C^inf smooth */
    ML_ACT_GELU_TANH = 3  /* 0.5 * x * (1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3))), C^inf smooth */
};

enum MlHeadKind : int {
    ML_HEAD_VECTOR                 = 0, /* general D_in -> D_out vector output */
    ML_HEAD_CONSERVATIVE_POTENTIAL = 1, /* 3D -> scalar Phi(u) with exact (-grad Phi, -hess Phi) */
    ML_HEAD_SYMMETRIC_TENSOR       = 2  /* D*(D+1)/2 raw outputs -> symmetric D x D tensor (D=2,3) */
};

/* Exact C^2 activation value, 1st derivative, and 2nd derivative. */
KOKKOS_INLINE_FUNCTION
static void ml_act_eval_d012(int act_kind, double z, double &a0, double &a1, double &a2)
{
    if(act_kind == ML_ACT_TANH) {
        const double t = tanh(z);
        const double s = 1.0 - t * t;
        a0 = t;
        a1 = s;
        a2 = -2.0 * t * s;
    } else if(act_kind == ML_ACT_SILU) {
        double sig, om;
        if(z >= 0.0) {
            const double ez = exp(-z);
            sig = 1.0 / (1.0 + ez);
            om  = ez * sig;
        } else {
            const double ez = exp(z);
            sig = ez / (1.0 + ez);
            om  = 1.0 / (1.0 + ez);
        }
        a0 = z * sig;
        a1 = sig * (1.0 + z * om);
        a2 = sig * om * (2.0 + z * (1.0 - 2.0 * sig));
    } else if(act_kind == ML_ACT_GELU_TANH) {
        if(z > 20.0) {
            a0 = z; a1 = 1.0; a2 = 0.0;
        } else if(z < -20.0) {
            a0 = 0.0; a1 = 0.0; a2 = 0.0;
        } else {
            constexpr double c_sqrt2pi = 0.79788456080286535588; /* sqrt(2/pi) */
            constexpr double k_gelu    = 0.044715;
            const double z2  = z * z;
            const double u   = c_sqrt2pi * (z + k_gelu * z2 * z);
            const double up  = c_sqrt2pi * (1.0 + 3.0 * k_gelu * z2);
            const double upp = 6.0 * c_sqrt2pi * k_gelu * z;
            const double t   = tanh(u);
            const double s   = 1.0 - t * t;
            const double tp  = s * up;
            const double tpp = s * (upp - 2.0 * t * up * up);
            a0 = 0.5 * z * (1.0 + t);
            a1 = 0.5 * (1.0 + t) + 0.5 * z * tp;
            a2 = tp + 0.5 * z * tpp;
        }
    } else {
        a0 = z;
        a1 = 1.0;
        a2 = 0.0;
    }
}

struct MlLayerDesc
{
    int      kind;         /* MlLayerKind */
    int      in_dim;
    int      out_dim;
    int      act_kind;     /* MlActKind (used by DENSE / RESIDUAL) */
    uint32_t param_offset; /* offset in flat params[] */
    uint32_t param_count;  /* number of trainable parameters */
    uint32_t aux_offset;   /* offset in flat aux[] (AFFINE_NORM) */
    uint32_t aux_count;    /* AFFINE_NORM: 2*in_dim; FOURIER_POS: n_freq */
};

struct MlArchSpec
{
    int         n_layers;
    int         in_dim;
    int         raw_out_dim;
    int         val_target_dim;
    int         grad_target_dim;
    int         head_kind;    /* MlHeadKind */
    int         max_width;
    uint32_t    n_params;
    uint32_t    n_aux;
    MlLayerDesc layers[ML_MAX_LAYERS];
};

struct MlLossSpec
{
    int    loss_kind;   /* ML_LOSS_HUBER_ABS | ML_LOSS_HUBER_REL */
    double huber_delta;
    double rel_floor;
    double val_weight;
    double grad_weight;
};

struct MlOptSpec
{
    int    opt_kind; /* MlOptimizerKind */
    double lr;
    double weight_decay;
    double grad_clip;
};

struct MlGateSpec
{
    double tol_med;
    double tol_p95;
    double tol_max;
    double min_samples_per_param;
    double ood_pad_frac;
};

/* Frame, physical scaling, and OOD envelope bound to a published model generation. */
struct MlModelMeta
{
    double   ctr[3];       /* moving frame center at ti_ref */
    double   v_ctr[3];     /* frame center velocity */
    double   a0[3];        /* uniform background acceleration (subtracted in Phi_phys = s*Phi_hat - a0.dx) */
    double   omega[3];     /* rotating frame angular velocity (0 if non-rotating) */
    double   A_coord[3][3]; /* linear coordinate map u = A_coord * dx (defaults to diag(1/r_scale)) */
    double   phi_scale;    /* potential scale s = a_scale * r_scale */
    double   in_min[ML_MAX_DIM];
    double   in_max[ML_MAX_DIM];
    double   ood_max_norm;
    int64_t  ti_ref;       /* integer timeline tick at which ctr was captured */
    uint64_t generation;
    uint64_t content_hash;
    uint64_t topology_epoch;
    int      valid;
};

struct MlOperatorSpec
{
    int        op_id;
    int        slot_base;
    int        n_slots;
    int        sample_stride;      /* in_dim + val_target_dim + grad_target_dim + 1 (weight) */
    uint8_t    topology_invariant; /* 0 (default): strict epoch match; 1: coordinate-frame op (no P[] indices) */
    char       name[32];
    MlArchSpec arch;
    MlLossSpec loss;
    MlOptSpec  opt;
    MlGateSpec gate;
};

/* Return the deterministic layer-aux offset (start of optional user-defined trailing aux payload). */
KOKKOS_INLINE_FUNCTION
static uint32_t ml_arch_user_aux_offset(const MlArchSpec &arch)
{
    uint32_t a_off = 0;
    for(int l = 0; l < arch.n_layers && l < ML_MAX_LAYERS; l++) {
        if(arch.layers[l].kind == ML_LAYER_AFFINE_NORM) {
            a_off += (uint32_t)(2 * arch.layers[l].in_dim);
        }
    }
    return a_off;
}

/* Compute deterministic parameter & auxiliary offsets and validate an MlArchSpec.
 * Returns true iff the architecture satisfies all dimension, layer, head, and capacity invariants. */
KOKKOS_INLINE_FUNCTION
static bool ml_arch_finalize(MlArchSpec &arch, bool allow_export_capacity = false)
{
    if(arch.n_layers < 1 || arch.n_layers > ML_MAX_LAYERS) {return false;}
    if(arch.in_dim < 1 || arch.in_dim > ML_MAX_DIM) {return false;}
    if(arch.raw_out_dim < 1 || arch.raw_out_dim > ML_MAX_DIM) {return false;}
    if(arch.val_target_dim < 0 || arch.val_target_dim > ML_MAX_DIM) {return false;}
    if(arch.grad_target_dim < 0 || arch.grad_target_dim > ML_MAX_DIM) {return false;}

    const uint32_t max_params = allow_export_capacity ? (uint32_t)ML_MAX_EXPORT_PARAMS
                                                      : (uint32_t)ML_MAX_ONLINE_PARAMS;
    uint32_t p_off = 0;
    uint32_t a_off = 0;
    int cur_dim = arch.in_dim;
    int max_w   = arch.in_dim;

    for(int l = 0; l < arch.n_layers; l++) {
        MlLayerDesc &L = arch.layers[l];
        if(L.in_dim != cur_dim) {return false;}
        if(L.out_dim < 1 || L.out_dim > ML_MAX_WIDTH) {return false;}
        if(L.kind == ML_LAYER_DENSE || L.kind == ML_LAYER_RESIDUAL) {
            if(L.kind == ML_LAYER_RESIDUAL && L.in_dim != L.out_dim) {return false;}
            if(L.act_kind < ML_ACT_LINEAR || L.act_kind > ML_ACT_GELU_TANH) {return false;}
            const uint32_t cnt = (uint32_t)L.out_dim * (uint32_t)L.in_dim + (uint32_t)L.out_dim;
            L.param_offset = p_off;
            L.param_count  = cnt;
            L.aux_offset   = 0;
            L.aux_count    = 0;
            p_off += cnt;
        } else if(L.kind == ML_LAYER_FOURIER_POS) {
            if(l != 0) {return false;} /* Fourier positional encoding is restricted to layer 0 */
            if(L.aux_count < 1u || L.aux_count > 8u) {return false;}
            const int expected_out = L.in_dim * (1 + 2 * (int)L.aux_count);
            if(L.out_dim != expected_out) {return false;}
            L.param_offset = 0;
            L.param_count  = 0;
            L.aux_offset   = 0;
        } else if(L.kind == ML_LAYER_AFFINE_NORM) {
            if(L.in_dim != L.out_dim) {return false;}
            const uint32_t acnt = (uint32_t)(2 * L.in_dim);
            L.param_offset = 0;
            L.param_count  = 0;
            L.aux_offset   = a_off;
            L.aux_count    = acnt;
            a_off += acnt;
        } else {
            return false;
        }
        cur_dim = L.out_dim;
        if(cur_dim > max_w) {max_w = cur_dim;}
    }

    if(cur_dim != arch.raw_out_dim) {return false;}
    if(!allow_export_capacity && max_w > ML_MAX_ONLINE_WIDTH) {return false;}
    const uint32_t final_n_aux = (arch.n_aux > a_off) ? arch.n_aux : a_off;
    if(p_off > max_params || final_n_aux > (uint32_t)ML_MAX_AUX_PER_MODEL) {return false;}

    if(arch.head_kind == ML_HEAD_CONSERVATIVE_POTENTIAL) {
        if(arch.in_dim != 3 || arch.raw_out_dim != 1) {return false;}
    } else if(arch.head_kind == ML_HEAD_SYMMETRIC_TENSOR) {
        if(arch.raw_out_dim != 3 && arch.raw_out_dim != 6) {return false;}
    } else if(arch.head_kind != ML_HEAD_VECTOR) {
        return false;
    }

    arch.max_width = max_w;
    arch.n_params  = p_off;
    arch.n_aux     = final_n_aux;
    return true;
}

/* Unpack 3 raw outputs [T00, T01, T11] into a symmetric 2x2 tensor. */
KOKKOS_INLINE_FUNCTION
static void ml_unpack_symmetric_tensor2(const double raw[3], double T[2][2])
{
    T[0][0] = raw[0]; T[0][1] = raw[1];
    T[1][0] = raw[1]; T[1][1] = raw[2];
}

/* Unpack 6 raw outputs [T00, T01, T02, T11, T12, T22] into a symmetric 3x3 tensor. */
KOKKOS_INLINE_FUNCTION
static void ml_unpack_symmetric_tensor3(const double raw[6], double T[3][3])
{
    T[0][0] = raw[0]; T[0][1] = raw[1]; T[0][2] = raw[2];
    T[1][0] = raw[1]; T[1][1] = raw[3]; T[1][2] = raw[4];
    T[2][0] = raw[2]; T[2][1] = raw[4]; T[2][2] = raw[5];
}

/* Generic forward evaluation for any finalized MlArchSpec.
 * Caller provides ping-pong scratch buf_a[max_width], buf_b[max_width]. */
KOKKOS_INLINE_FUNCTION
static void ml_eval_forward(const MlArchSpec &arch,
                            const double * __restrict__ params,
                            const double * __restrict__ aux,
                            const double * __restrict__ x_in,
                            double * __restrict__ y_out,
                            double * __restrict__ buf_a,
                            double * __restrict__ buf_b)
{
    double *cur = buf_a;
    double *nxt = buf_b;
    for(int i = 0; i < arch.in_dim; i++) {cur[i] = x_in[i];}

    for(int l = 0; l < arch.n_layers; l++) {
        const MlLayerDesc &L = arch.layers[l];
        if(L.kind == ML_LAYER_AFFINE_NORM) {
            const double *mean  = aux + L.aux_offset;
            const double *inv_s = mean + L.in_dim;
            for(int i = 0; i < L.in_dim; i++) {
                nxt[i] = (cur[i] - mean[i]) * inv_s[i];
            }
        } else if(L.kind == ML_LAYER_FOURIER_POS) {
            constexpr double pi_val = 3.14159265358979323846;
            const int n_freq = (int)L.aux_count;
            int o = 0;
            for(int d = 0; d < L.in_dim; d++) {nxt[o++] = cur[d];}
            for(int f = 0; f < n_freq; f++) {
                const double wf = (double)(1 << f) * pi_val;
                for(int d = 0; d < L.in_dim; d++) {
                    const double arg = wf * cur[d];
                    nxt[o++] = sin(arg);
                    nxt[o++] = cos(arg);
                }
            }
        } else {
            const double *W = params + L.param_offset;
            const double *b = W + (size_t)L.out_dim * (size_t)L.in_dim;
            const bool is_res = (L.kind == ML_LAYER_RESIDUAL);
            for(int o = 0; o < L.out_dim; o++) {
                double z = b[o];
                const double *row = W + (size_t)o * (size_t)L.in_dim;
                for(int i = 0; i < L.in_dim; i++) {z += row[i] * cur[i];}
                double a0, a1, a2;
                ml_act_eval_d012(L.act_kind, z, a0, a1, a2);
                nxt[o] = is_res ? (cur[o] + a0) : a0;
            }
        }
        double *tmp = cur; cur = nxt; nxt = tmp;
    }
    for(int o = 0; o < arch.raw_out_dim; o++) {y_out[o] = cur[o];}
}

/* Exact forward-mode (Phi_hat, grad_u Phi_hat, hess_u Phi_hat) for any 3D->1D conservative MlArchSpec.
 * Caller provides ping-pong scratch: each of buf_a, buf_b holds 10 * max_width doubles per layer
 * packed per neuron i as [val, gx, gy, gz, hxx, hxy, hxz, hyy, hyz, hzz]. */
KOKKOS_INLINE_FUNCTION
static void ml_eval_conservative_grad_hess(const MlArchSpec &arch,
                                           const double * __restrict__ params,
                                           const double * __restrict__ aux,
                                           const double u[3],
                                           double &phi_hat,
                                           double g_u[3],
                                           double H_u[3][3],
                                           double * __restrict__ buf_a,
                                           double * __restrict__ buf_b)
{
    double *cur = buf_a;
    double *nxt = buf_b;
    for(int d = 0; d < 3; d++) {
        double *s = cur + 10 * d;
        s[0] = u[d];
        s[1] = (d == 0) ? 1.0 : 0.0;
        s[2] = (d == 1) ? 1.0 : 0.0;
        s[3] = (d == 2) ? 1.0 : 0.0;
        for(int k = 4; k < 10; k++) {s[k] = 0.0;}
    }

    for(int l = 0; l < arch.n_layers; l++) {
        const MlLayerDesc &L = arch.layers[l];
        if(L.kind == ML_LAYER_AFFINE_NORM) {
            const double *mean  = aux + L.aux_offset;
            const double *inv_s = mean + L.in_dim;
            for(int i = 0; i < L.in_dim; i++) {
                const double *si = cur + 10 * i;
                double *so = nxt + 10 * i;
                const double isc = inv_s[i];
                so[0] = (si[0] - mean[i]) * isc;
                for(int k = 1; k < 10; k++) {so[k] = si[k] * isc;}
            }
        } else if(L.kind == ML_LAYER_FOURIER_POS) {
            constexpr double pi_val = 3.14159265358979323846;
            const int n_freq = (int)L.aux_count;
            int o = 0;
            for(int d = 0; d < 3; d++) {
                const double *si = cur + 10 * d;
                double *so = nxt + 10 * o++;
                for(int k = 0; k < 10; k++) {so[k] = si[k];}
            }
            constexpr int diag_h[3] = {4, 7, 9};
            for(int f = 0; f < n_freq; f++) {
                const double wf  = (double)(1 << f) * pi_val;
                const double wf2 = wf * wf;
                for(int d = 0; d < 3; d++) {
                    const double arg = wf * u[d];
                    const double sv  = sin(arg);
                    const double cv  = cos(arg);
                    double *so_s = nxt + 10 * o++;
                    double *so_c = nxt + 10 * o++;
                    for(int k = 0; k < 10; k++) {so_s[k] = 0.0; so_c[k] = 0.0;}
                    so_s[0] = sv;
                    so_s[1 + d] = wf * cv;
                    so_s[diag_h[d]] = -wf2 * sv;
                    so_c[0] = cv;
                    so_c[1 + d] = -wf * sv;
                    so_c[diag_h[d]] = -wf2 * cv;
                }
            }
        } else {
            const double *W = params + L.param_offset;
            const double *b = W + (size_t)L.out_dim * (size_t)L.in_dim;
            const bool is_res = (L.kind == ML_LAYER_RESIDUAL);
            for(int o = 0; o < L.out_dim; o++) {
                const double *row = W + (size_t)o * (size_t)L.in_dim;
                double z = b[o];
                double gz[3] = {0.0, 0.0, 0.0};
                double hz[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                for(int i = 0; i < L.in_dim; i++) {
                    const double woi = row[i];
                    const double *si = cur + 10 * i;
                    z += woi * si[0];
                    gz[0] += woi * si[1]; gz[1] += woi * si[2]; gz[2] += woi * si[3];
                    hz[0] += woi * si[4]; hz[1] += woi * si[5]; hz[2] += woi * si[6];
                    hz[3] += woi * si[7]; hz[4] += woi * si[8]; hz[5] += woi * si[9];
                }
                double a0, a1, a2;
                ml_act_eval_d012(L.act_kind, z, a0, a1, a2);
                double *so = nxt + 10 * o;
                so[0] = a0;
                so[1] = a1 * gz[0];
                so[2] = a1 * gz[1];
                so[3] = a1 * gz[2];
                so[4] = a1 * hz[0] + a2 * gz[0] * gz[0];
                so[5] = a1 * hz[1] + a2 * gz[0] * gz[1];
                so[6] = a1 * hz[2] + a2 * gz[0] * gz[2];
                so[7] = a1 * hz[3] + a2 * gz[1] * gz[1];
                so[8] = a1 * hz[4] + a2 * gz[1] * gz[2];
                so[9] = a1 * hz[5] + a2 * gz[2] * gz[2];
                if(is_res) {
                    const double *si = cur + 10 * o;
                    for(int k = 0; k < 10; k++) {so[k] += si[k];}
                }
            }
        }
        double *tmp = cur; cur = nxt; nxt = tmp;
    }

    phi_hat = cur[0];
    g_u[0]  = cur[1]; g_u[1] = cur[2]; g_u[2] = cur[3];
    H_u[0][0] = cur[4]; H_u[0][1] = cur[5]; H_u[0][2] = cur[6];
    H_u[1][0] = cur[5]; H_u[1][1] = cur[7]; H_u[1][2] = cur[8];
    H_u[2][0] = cur[6]; H_u[2][1] = cur[8]; H_u[2][2] = cur[9];
}

/* Physical-coordinate conservative potential evaluation from periodic displacement dx = NEAREST_XYZ(x - x_ctr(t)):
 *   u = A_coord * dx
 *   Phi_phys = phi_scale * Phi_hat(u) - a0 . dx
 *   a_phys   = -phi_scale * A_coord^T * g_u + a0
 *   T_phys   = -phi_scale * A_coord^T * H_u * A_coord */
KOKKOS_INLINE_FUNCTION
static void ml_eval_conservative_phys(const MlArchSpec &arch,
                                      const MlModelMeta &meta,
                                      const double * __restrict__ params,
                                      const double * __restrict__ aux,
                                      const double dx[3],
                                      double &phi_phys,
                                      double a_phys[3],
                                      double T_phys[3][3],
                                      double * __restrict__ buf_a,
                                      double * __restrict__ buf_b)
{
    double u[3];
    for(int i = 0; i < 3; i++) {
        u[i] = meta.A_coord[i][0] * dx[0] + meta.A_coord[i][1] * dx[1] + meta.A_coord[i][2] * dx[2];
    }
    double phi_hat = 0.0, g_u[3] = {0, 0, 0}, H_u[3][3] = {{0}};
    ml_eval_conservative_grad_hess(arch, params, aux, u, phi_hat, g_u, H_u, buf_a, buf_b);

    const double s = meta.phi_scale;
    phi_phys = s * phi_hat - (meta.a0[0] * dx[0] + meta.a0[1] * dx[1] + meta.a0[2] * dx[2]);
    for(int i = 0; i < 3; i++) {
        const double ATg = meta.A_coord[0][i] * g_u[0] + meta.A_coord[1][i] * g_u[1] + meta.A_coord[2][i] * g_u[2];
        a_phys[i] = -s * ATg + meta.a0[i];
    }
    double HA[3][3];
    for(int p = 0; p < 3; p++) {
        for(int j = 0; j < 3; j++) {
            HA[p][j] = H_u[p][0] * meta.A_coord[0][j] + H_u[p][1] * meta.A_coord[1][j] + H_u[p][2] * meta.A_coord[2][j];
        }
    }
    for(int i = 0; i < 3; i++) {
        for(int j = 0; j < 3; j++) {
            const double ATHA = meta.A_coord[0][i] * HA[0][j] + meta.A_coord[1][i] * HA[1][j] + meta.A_coord[2][i] * HA[2][j];
            T_phys[i][j] = -s * ATHA;
        }
    }
}

/* Forward pass for parameter-gradient tape: saves layer inputs (x_hist) and pre-activations
 * (z_hist), writes raw final layer output to out_buf, and copies y_out / gy_out if non-null. */
KOKKOS_INLINE_FUNCTION
static void ml_eval_forward_tape(const MlArchSpec &arch,
                                 const double * __restrict__ params,
                                 const double * __restrict__ aux,
                                 const double * __restrict__ x_in,
                                 bool has_grad_seed,
                                 double * __restrict__ x_hist,
                                 double * __restrict__ z_hist,
                                 double * __restrict__ final_out_buf,
                                 double * __restrict__ y_out,
                                 double * __restrict__ gy_out)
{
    const int k_per_n  = has_grad_seed ? 4 : 1;
    const int stride_n = k_per_n * arch.max_width;

    double *cur = x_hist;
    for(int i = 0; i < arch.in_dim; i++) {
        double *s = cur + k_per_n * i;
        s[0] = x_in[i];
        if(has_grad_seed) {
            s[1] = (i == 0) ? 1.0 : 0.0;
            s[2] = (i == 1) ? 1.0 : 0.0;
            s[3] = (i == 2) ? 1.0 : 0.0;
        }
    }

    for(int l = 0; l < arch.n_layers; l++) {
        const MlLayerDesc &L = arch.layers[l];
        const double *in_buf = x_hist + (size_t)l * (size_t)stride_n;
        double *z_buf        = z_hist + (size_t)l * (size_t)stride_n;
        double *out_buf      = (l + 1 < arch.n_layers) ? (x_hist + (size_t)(l + 1) * (size_t)stride_n) : final_out_buf;

        if(L.kind == ML_LAYER_AFFINE_NORM) {
            const double *mean  = aux + L.aux_offset;
            const double *inv_s = mean + L.in_dim;
            for(int i = 0; i < L.in_dim; i++) {
                const double *si = in_buf + k_per_n * i;
                double *so = out_buf + k_per_n * i;
                const double isc = inv_s[i];
                so[0] = (si[0] - mean[i]) * isc;
                if(has_grad_seed) {
                    so[1] = si[1] * isc; so[2] = si[2] * isc; so[3] = si[3] * isc;
                }
            }
        } else if(L.kind == ML_LAYER_FOURIER_POS) {
            constexpr double pi_val = 3.14159265358979323846;
            const int n_freq = (int)L.aux_count;
            int o = 0;
            for(int d = 0; d < L.in_dim; d++) {
                const double *si = in_buf + k_per_n * d;
                double *so = out_buf + k_per_n * o++;
                for(int k = 0; k < k_per_n; k++) {so[k] = si[k];}
            }
            for(int f = 0; f < n_freq; f++) {
                const double wf = (double)(1 << f) * pi_val;
                for(int d = 0; d < L.in_dim; d++) {
                    const double arg = wf * x_in[d];
                    const double sv = sin(arg), cv = cos(arg);
                    double *so_s = out_buf + k_per_n * o++;
                    double *so_c = out_buf + k_per_n * o++;
                    so_s[0] = sv; so_c[0] = cv;
                    if(has_grad_seed) {
                        so_s[1] = so_s[2] = so_s[3] = 0.0;
                        so_c[1] = so_c[2] = so_c[3] = 0.0;
                        if(d < 3) {so_s[1 + d] = wf * cv; so_c[1 + d] = -wf * sv;}
                    }
                }
            }
        } else {
            const double *W = params + L.param_offset;
            const double *b = W + (size_t)L.out_dim * (size_t)L.in_dim;
            const bool is_res = (L.kind == ML_LAYER_RESIDUAL);
            for(int o = 0; o < L.out_dim; o++) {
                const double *row = W + (size_t)o * (size_t)L.in_dim;
                double z = b[o];
                double gz[3] = {0.0, 0.0, 0.0};
                for(int i = 0; i < L.in_dim; i++) {
                    const double woi = row[i];
                    const double *si = in_buf + k_per_n * i;
                    z += woi * si[0];
                    if(has_grad_seed) {
                        gz[0] += woi * si[1]; gz[1] += woi * si[2]; gz[2] += woi * si[3];
                    }
                }
                double *sz = z_buf + k_per_n * o;
                sz[0] = z;
                if(has_grad_seed) {sz[1] = gz[0]; sz[2] = gz[1]; sz[3] = gz[2];}
                double a0, a1, a2;
                ml_act_eval_d012(L.act_kind, z, a0, a1, a2);
                double *so = out_buf + k_per_n * o;
                so[0] = a0;
                if(has_grad_seed) {so[1] = a1 * gz[0]; so[2] = a1 * gz[1]; so[3] = a1 * gz[2];}
                if(is_res) {
                    const double *si = in_buf + k_per_n * o;
                    for(int k = 0; k < k_per_n; k++) {so[k] += si[k];}
                }
            }
        }
    }

    if(y_out) {
        for(int o = 0; o < arch.raw_out_dim; o++) {y_out[o] = final_out_buf[k_per_n * o];}
    }
    if(has_grad_seed && gy_out) {
        for(int o = 0; o < arch.raw_out_dim; o++) {
            gy_out[3 * o + 0] = final_out_buf[k_per_n * o + 1];
            gy_out[3 * o + 1] = final_out_buf[k_per_n * o + 2];
            gy_out[3 * o + 2] = final_out_buf[k_per_n * o + 3];
        }
    }
}

/* Reverse-mode parameter-gradient pass consuming x_hist & z_hist populated by ml_eval_forward_tape.
 * Accumulates (+=) into grad_params[0..arch.n_params-1]. */
KOKKOS_INLINE_FUNCTION
static void ml_eval_backward_tape(const MlArchSpec &arch,
                                  const double * __restrict__ params,
                                  const double * __restrict__ aux,
                                  bool has_grad_seed,
                                  const double * __restrict__ bar_y_in,
                                  const double * __restrict__ bar_gy_in,
                                  double * __restrict__ grad_params,
                                  const double * __restrict__ x_hist,
                                  const double * __restrict__ z_hist,
                                  double * __restrict__ adj_a,
                                  double * __restrict__ adj_b)
{
    const int k_per_n  = has_grad_seed ? 4 : 1;
    const int stride_n = k_per_n * arch.max_width;

    /* Seed output adjoints into bar_cur = adj_a. */
    double *bar_cur = adj_a;
    double *bar_nxt = adj_b;
    for(int o = 0; o < arch.raw_out_dim; o++) {
        bar_cur[k_per_n * o] = bar_y_in ? bar_y_in[o] : 0.0;
        if(has_grad_seed) {
            bar_cur[k_per_n * o + 1] = bar_gy_in ? bar_gy_in[3 * o + 0] : 0.0;
            bar_cur[k_per_n * o + 2] = bar_gy_in ? bar_gy_in[3 * o + 1] : 0.0;
            bar_cur[k_per_n * o + 3] = bar_gy_in ? bar_gy_in[3 * o + 2] : 0.0;
        }
    }

    /* Backward pass l = n_layers-1 .. 0 */
    for(int l = arch.n_layers - 1; l >= 0; l--) {
        const MlLayerDesc &L = arch.layers[l];
        if(L.kind == ML_LAYER_FOURIER_POS) {
            break; /* layer 0, zero trainable params */
        } else if(L.kind == ML_LAYER_AFFINE_NORM) {
            const double *inv_s = aux + L.aux_offset + L.in_dim;
            for(int i = 0; i < L.in_dim; i++) {
                const double isc = inv_s[i];
                for(int k = 0; k < k_per_n; k++) {
                    bar_nxt[k_per_n * i + k] = bar_cur[k_per_n * i + k] * isc;
                }
            }
        } else {
            const double *W = params + L.param_offset;
            double *gW      = grad_params + L.param_offset;
            double *gb      = gW + (size_t)L.out_dim * (size_t)L.in_dim;
            const double *in_buf = x_hist + (size_t)l * (size_t)stride_n;
            const double *z_buf  = z_hist + (size_t)l * (size_t)stride_n;
            const bool is_res = (L.kind == ML_LAYER_RESIDUAL);

            for(int i = 0; i < L.in_dim; i++) {
                for(int k = 0; k < k_per_n; k++) {
                    bar_nxt[k_per_n * i + k] = is_res ? bar_cur[k_per_n * i + k] : 0.0;
                }
            }
            for(int o = 0; o < L.out_dim; o++) {
                const double *sz = z_buf + k_per_n * o;
                double a0, a1, a2;
                ml_act_eval_d012(L.act_kind, sz[0], a0, a1, a2);
                const double *by = bar_cur + k_per_n * o;
                double bar_z = a1 * by[0];
                double bar_gz[3] = {0.0, 0.0, 0.0};
                if(has_grad_seed) {
                    const double dot_bg = by[1] * sz[1] + by[2] * sz[2] + by[3] * sz[3];
                    bar_z += a2 * dot_bg;
                    bar_gz[0] = a1 * by[1];
                    bar_gz[1] = a1 * by[2];
                    bar_gz[2] = a1 * by[3];
                }
                gb[o] += bar_z;
                const double *row = W + (size_t)o * (size_t)L.in_dim;
                double *grow      = gW + (size_t)o * (size_t)L.in_dim;
                for(int i = 0; i < L.in_dim; i++) {
                    const double *si = in_buf + k_per_n * i;
                    double dw = bar_z * si[0];
                    if(has_grad_seed) {
                        dw += bar_gz[0] * si[1] + bar_gz[1] * si[2] + bar_gz[2] * si[3];
                    }
                    grow[i] += dw;
                    const double woi = row[i];
                    double *bn = bar_nxt + k_per_n * i;
                    bn[0] += woi * bar_z;
                    if(has_grad_seed) {
                        bn[1] += woi * bar_gz[0];
                        bn[2] += woi * bar_gz[1];
                        bn[3] += woi * bar_gz[2];
                    }
                }
            }
        }
        double *tmp = bar_cur; bar_cur = bar_nxt; bar_nxt = tmp;
    }
}

/* Exact reverse-mode parameter gradient for any finalized MlArchSpec, supporting both value seeds
 * (bar_y) and conservative input-gradient seeds (bar_gy when has_grad_seed is true).
 * Accumulates (+=) into grad_params[0..arch.n_params-1].
 * Caller provides workspace:
 *   x_hist[n_layers * stride_n]  and z_hist[n_layers * stride_n] where stride_n = (has_grad_seed ? 4 : 1) * max_width,
 *   adj_a[stride_n], adj_b[stride_n]. */
KOKKOS_INLINE_FUNCTION
static void ml_eval_param_grad(const MlArchSpec &arch,
                               const double * __restrict__ params,
                               const double * __restrict__ aux,
                               const double * __restrict__ x_in,
                               bool has_grad_seed,
                               const double * __restrict__ bar_y_in,
                               const double * __restrict__ bar_gy_in,
                               double * __restrict__ y_out,
                               double * __restrict__ gy_out,
                               double * __restrict__ grad_params,
                               double * __restrict__ x_hist,
                               double * __restrict__ z_hist,
                               double * __restrict__ adj_a,
                               double * __restrict__ adj_b)
{
    ml_eval_forward_tape(arch, params, aux, x_in, has_grad_seed,
                         x_hist, z_hist, adj_a, y_out, gy_out);
    ml_eval_backward_tape(arch, params, aux, has_grad_seed,
                          bar_y_in, bar_gy_in, grad_params,
                          x_hist, z_hist, adj_a, adj_b);
}

/* Host operator registry API (validates MlArchSpec, target dimensions, and slot capacity). */
int  ml_engine_register_operator(const MlOperatorSpec &spec, bool allow_export_capacity = false);
bool ml_engine_get_operator_spec(int op_id, MlOperatorSpec &out);
int  ml_engine_num_operators(void);
void ml_engine_reset_registry(void);

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
/* Generalized finite-difference self-test sweeping activations, layer kinds, heads, and physical transforms.
 * Returns true iff all max discrepancies pass tolerances across eps = 1e-5, 1e-6, 1e-7. */
bool ml_engine_self_test_generic_autodiff(double &max_grad_err,
                                          double &max_hess_err,
                                          double &max_param_grad_err,
                                          double &max_phys_err);
#endif

/* ============================================================================
 * S0-05: Device-Resident Data Plane, Reader Leases, Collective Publication,
 *        OOD Envelope Gate, & Exact Memory Preflight
 * ============================================================================ */

constexpr int ML_SLOT_BUFFERS           = 3;    /* Triple-buffered immutable published-generation pool per slot */
constexpr int ML_MAX_READER_INSTANCES   = 4;    /* Distinct foreground execution-instance event slots per buffer */
constexpr int ML_MAX_SAMPLES_PER_SLICE  = 4096; /* Hard cap per double-buffered sample slice */
constexpr int ML_MAX_WIN_PROPOSAL_PARTS = 8192; /* Bounded side-effect-free proposal-pass window scratch */
constexpr int ML_WIN_PROPOSAL_BYTES     = 64;   /* Bytes per particle in window proposal scratch */
constexpr int ML_ENGINE_N_TEAMS         = 16;   /* Base partial team-gradient count */
constexpr int ML_ENGINE_PGRAD_MULT      = 4;    /* Flat pgrad pool multiplier (64*ML_MAX_ONLINE_PARAMS = 0.75 MiB, fits within 43 MiB device budget) */
constexpr int ML_ENGINE_TRAIN_TEAMS     = ML_ENGINE_N_TEAMS * ML_ENGINE_PGRAD_MULT; /* Up to 64 GPU teams (1 row/team in d_pgrad) */
constexpr int ML_ENGINE_MAX_GRAD_LANES  = 8;    /* Max concurrent per-team sample lanes (SMEM w_sh+g_sh, zero atomics, <=31 KiB SMEM) */

struct MlSampleSliceMeta
{
    int      n_samples;
    int      n_train;
    int      n_hold;
    int      stride;
    uint64_t topology_epoch;
    uint64_t split_seed;
    uint64_t content_hash;
    int      grouped;
    int      frozen;
    int      held_by_train;
};

struct MlModelLease;
bool ml_engine_release_lease_raw(MlModelLease &lease, const void *fg_exec_space);

/* Exact immutable published-model identity pinned across Engine 1 <-> Engine 2 transactions. */
struct MlModelIdentity
{
    uint64_t generation     = 0;
    uint64_t topology_epoch = 0;
    uint64_t content_hash   = 0;

    KOKKOS_INLINE_FUNCTION bool is_valid(void) const {return generation != 0ULL;}
    KOKKOS_INLINE_FUNCTION bool operator==(const MlModelIdentity &o) const
    {
        return generation == o.generation && topology_epoch == o.topology_epoch && content_hash == o.content_hash;
    }
    KOKKOS_INLINE_FUNCTION bool operator!=(const MlModelIdentity &o) const {return !(*this == o);}
};

/* Non-copyable, move-only reader lease handle (prevents double-release / stale refcount decrements). */
struct MlModelLease
{
    int           op_id          = -1;
    int           slot_id        = -1;
    int           global_slot    = -1;
    int           buf_idx        = -1;
    int           reader_slot    = -1;
    int           active         = 0;
    int           host_sync_only = 0;
    uint64_t      generation     = 0;
    uint64_t      topology_epoch = 0;
    uint64_t      content_hash   = 0;
    MlArchSpec    arch{};
    MlModelMeta   meta{};
    const double *dev_params     = nullptr;
    const double *dev_aux        = nullptr;
    const double *host_aux       = nullptr;

    MlModelLease() = default;
    MlModelLease(const MlModelLease &) = delete;
    MlModelLease &operator=(const MlModelLease &) = delete;
    MlModelLease(MlModelLease &&o) noexcept
        : op_id(o.op_id), slot_id(o.slot_id), global_slot(o.global_slot),
          buf_idx(o.buf_idx), reader_slot(o.reader_slot), active(o.active),
          host_sync_only(o.host_sync_only), generation(o.generation),
          topology_epoch(o.topology_epoch), content_hash(o.content_hash),
          arch(o.arch), meta(o.meta), dev_params(o.dev_params),
          dev_aux(o.dev_aux), host_aux(o.host_aux)
    {
        o.active = 0;
        o.dev_params = nullptr;
        o.dev_aux = nullptr;
        o.host_aux = nullptr;
    }
    MlModelLease &operator=(MlModelLease &&o) noexcept
    {
        if(this != &o) {
            /* Fail closed if overwriting a live lease: release its reader refcount (marking async readers
             * sticky_unreusable so device buffers are never reclaimed while foreground GPU work may read). */
            if(active) {(void)ml_engine_release_lease_raw(*this, nullptr);}
            op_id = o.op_id; slot_id = o.slot_id; global_slot = o.global_slot;
            buf_idx = o.buf_idx; reader_slot = o.reader_slot; active = o.active;
            host_sync_only = o.host_sync_only; generation = o.generation;
            topology_epoch = o.topology_epoch; content_hash = o.content_hash;
            arch = o.arch; meta = o.meta; dev_params = o.dev_params;
            dev_aux = o.dev_aux; host_aux = o.host_aux;
            o.active = 0;
            o.dev_params = nullptr;
            o.dev_aux = nullptr;
            o.host_aux = nullptr;
        }
        return *this;
    }
};

struct MlPublishProposal
{
    int      op_id;
    int      slot_id;
    int      owner_rank;
    int      has_opt_state;
    uint64_t request_token;
    uint64_t parent_generation;
    uint64_t topology_epoch;
    uint64_t content_hash;
    uint32_t n_params;
    uint32_t n_aux;
    uint32_t opt_n_params;
    uint32_t opt_adam_t;
    uint32_t payload_bytes;
};

struct MlMemoryBudget
{
    size_t device_bytes;
    size_t pinned_host_bytes;
    int    n_slots_registered;
};

/* Portable device-callable OOD / validity envelope check (Contract Clause 3).
 * Returns true iff x[0..dim-1] is finite, within [in_min, in_max] padded by ood_pad_frac,
 * and ||x||_2 <= ood_max_norm (when ood_max_norm > 0). */
KOKKOS_INLINE_FUNCTION
static bool ml_eval_ood_check(const MlModelMeta &meta, const double *x, int dim, double ood_pad_frac = 0.0)
{
    if(!meta.valid || dim < 1 || dim > ML_MAX_DIM || x == nullptr) {return false;}
    const double pad = (ood_pad_frac > 0.0) ? ood_pad_frac : 0.0;
    double n2 = 0.0;
    for(int d = 0; d < dim; d++) {
        const double v = x[d];
        if(!(v == v) || fabs(v) > 1.0e100) {return false;} /* NaN / Inf guard */
        const double lo = meta.in_min[d];
        const double hi = meta.in_max[d];
        if(!(lo == lo) || !(hi == hi) || hi < lo) {return false;} /* Reject malformed/inverted envelope */
        const double span = hi - lo;
        const double margin = pad * (span > 1.0e-12 ? span : 1.0);
        if(v < lo - margin || v > hi + margin) {return false;}
        n2 += v * v;
    }
    if(meta.ood_max_norm > 0.0 && n2 > meta.ood_max_norm * meta.ood_max_norm) {return false;}
    return true;
}

/* Canonical FNV-1a 64-bit hash and model content hash */
uint64_t ml_fnv1a64_bytes(const void *data, size_t n_bytes, uint64_t seed = 14695981039346656037ULL);
uint64_t ml_compute_model_content_hash(const char *op_name, int slot_id,
                                       const MlArchSpec &arch, const MlModelMeta &meta,
                                       const double *aux, const double *params,
                                       const double *pub_m, const double *pub_v,
                                       uint32_t opt_n_params);

/* Exact simultaneous high-water memory budget & preflight hook */
void ml_engine_compute_worst_case_budget(MlMemoryBudget &out);
void ml_engine_compute_memory_budget(MlMemoryBudget &out);
void ml_engine_preflight_bytes(long long *device_bytes, long long *pinned_host_bytes);

/* Generic arena lifecycle (backed exclusively by ml_arena::DeviceOnlyBuf1D & PinnedBuf1D) */
bool ml_engine_alloc_generic_pools(void);
void ml_engine_release_generic_pools(void);

/* Producer-synchronized deterministic sample collector & strictly disjoint train/holdout split */
bool ml_engine_set_slot_owner(int op_id, int slot_id, int owner_rank);
bool ml_engine_stage_samples_host(int op_id, int slot_id,
                                  const double *records, const uint64_t *sort_keys,
                                  const uint32_t *group_ids, int n_samples, bool grouped);
bool ml_engine_freeze_samples_raw(int op_id, int slot_id, const void *prod_exec_space,
                                  uint64_t topology_epoch, uint64_t split_seed,
                                  MlSampleSliceMeta *out_meta = nullptr);
bool ml_engine_gather_and_freeze_samples_raw(MPI_Comm comm, int op_id, int slot_id,
                                             const void *prod_exec_space,
                                             uint64_t topology_epoch, uint64_t split_seed,
                                             MlSampleSliceMeta *out_meta = nullptr);
bool ml_engine_release_frozen_samples_raw(int op_id, int slot_id, const void *train_exec_space = nullptr);
bool ml_engine_get_frozen_slice_meta(int op_id, int slot_id, MlSampleSliceMeta &out);
bool ml_engine_read_frozen_perm_host(int op_id, int slot_id, uint32_t *out_perm, int max_n, int &out_n);

/* Host-serialized multi-instance reader leases on triple-buffered published pool */
bool ml_engine_acquire_lease(int op_id, int slot_id, uint64_t fg_exec_id, MlModelLease &out_lease,
                             bool host_sync_only = false);
bool ml_engine_acquire_lease_pinned_raw(int op_id, int slot_id, const void *fg_exec_space,
                                        const MlModelIdentity &expected_id, MlModelLease &out_lease,
                                        bool host_sync_only = false);
bool ml_engine_get_published_identity(int op_id, int slot_id, MlModelIdentity &out_id);
bool ml_engine_release_lease_raw(MlModelLease &lease, const void *fg_exec_space);
bool ml_engine_quiesce_slot_leases_raw(int op_id, int slot_id, const void *fg_exec_space = nullptr);
bool ml_engine_quiesce_slot_leases_all_streams(int op_id, int slot_id);

/* Stage the owner's device-trained work_params (from ml_engine_train_generic_quantum_device)
 * as a collective publish candidate after fencing g_train_space. */
bool ml_engine_stage_trained_candidate(int op_id, int slot_id,
                                       uint64_t request_token, uint64_t parent_generation,
                                       uint64_t topology_epoch, const MlModelMeta &meta,
                                       const double *aux, uint32_t opt_adam_t = 0u);
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
/* Self-test hook: locally perturb active published content_hash on calling rank only
 * to exercise 1-rank post-GML2 identity mismatch collective reconciliation. */
bool ml_engine_test_perturb_published_hash_local(int op_id, int slot_id);
#endif

/* All-rank collective publication boundary (5-step canonical protocol) */
bool ml_engine_stage_publish_candidate(int op_id, int slot_id,
                                       uint64_t request_token, uint64_t parent_generation,
                                       uint64_t topology_epoch, const MlModelMeta &meta,
                                       const double *aux, const double *params,
                                       const double *pub_m, const double *pub_v,
                                       uint32_t opt_n_params,
                                       uint32_t opt_adam_t = 0u);
int  ml_engine_collective_publish(MPI_Comm comm, uint64_t current_topology_epoch);

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
/* Self-test exercising S0-05 data plane, disjoint split, leases, collective publish, & preflight */
bool ml_engine_self_test_s05_dataplane(MPI_Comm comm);
#endif

/* ============================================================================
 * S0-06: Bounded ML_DAG_MAX_TASKS-Task Idle-GPU DAG Runtime (ML_MAX_SLOTS_TOTAL slots x 4 stages),
 *        Anti-Starvation Coalescing, & Online Timed-Event Calibration
 * ============================================================================ */

constexpr int ML_DAG_N_STAGES  = 4;
constexpr int ML_DAG_MAX_TASKS = ML_MAX_SLOTS_TOTAL * ML_DAG_N_STAGES; /* 73 * 4 = 292 */

enum MlDagStage : int {
    ML_DAG_FREEZE        = 0,
    ML_DAG_TRAIN_QUANTUM = 1,
    ML_DAG_VALIDATE      = 2,
    ML_DAG_PUBLISH       = 3
};

enum MlDagTaskState : int {
    ML_TASK_EMPTY     = 0,
    ML_TASK_QUEUED    = 1,
    ML_TASK_RUNNING   = 2,
    ML_TASK_DONE      = 3,
    ML_TASK_CANCELLED = 4,
    ML_TASK_FAILED    = 5
};

struct MlDagRequest
{
    uint64_t    topology_epoch;
    uint64_t    split_seed;
    int         total_steps;
    int         quantum_steps;
    double      priority;
    int         warm_start;
    int         local_only; /* 0 (default): collective publish; 1: rank-local private commit only (zero collectives) */
    uint32_t    n_aux;
    double      aux[ML_MAX_AUX_PER_MODEL];
    MlModelMeta meta;
};

struct MlDagSlotStatus
{
    uint64_t active_token;
    int      chain_running;
    int      has_coalesced_pending;
    int      steps_done;
    int      total_steps;
    int      age_dispatches;
    int      stage_state[ML_DAG_N_STAGES];
    uint64_t stage_token[ML_DAG_N_STAGES];
};

/* True if a DAG slot currently has an active, queued, or coalesced request pending.
 * Engine 1 initializes freshly submitted chains with chain_running=0 and
 * stage_state[ML_DAG_FREEZE]=ML_TASK_QUEUED until first dispatch; callers polling for
 * completion MUST treat a matching queued FREEZE as pending rather than failed. */
static inline bool ml_dag_slot_has_pending_work(const MlDagSlotStatus &st,
                                                uint64_t expected_token = 0ULL)
{
    if(st.chain_running != 0 || st.has_coalesced_pending != 0) {return true;}
    if(st.stage_state[ML_DAG_FREEZE] == ML_TASK_QUEUED) {
        if(expected_token == 0ULL || st.stage_token[ML_DAG_FREEZE] == expected_token ||
           st.active_token == expected_token) {
            return true;
        }
    }
    return false;
}

struct MlDagStats
{
    long long submitted;
    long long superseded_unstarted;
    long long coalesced_while_running;
    long long cancelled_tasks;
    long long quanta_dispatched;
    long long chains_completed;
    long long chains_failed;
    double    est_fixed_ms;
    double    est_step_ms;
};

/* Allocate the next strictly monotonic publication request token from Engine 1's unified
 * sequence (shared with ml_engine_dag_submit() and reseeded above restored GML2 tokens). */
uint64_t ml_engine_alloc_request_token(void);

/* Submit or coalesce a 4-stage DAG chain for (op_id, slot_id).
 * Returns monotonic request_token (>0) on acceptance, or 0 on refusal. */
uint64_t ml_engine_dag_submit(int op_id, int slot_id, const MlDagRequest &req);

/* Cancel any queued (or coalesced) chain for (op_id, slot_id) with token <= max_token (0 = all). */
bool ml_engine_dag_cancel(int op_id, int slot_id, uint64_t max_token = 0ULL);

/* Poll in-flight DAG quantum completion and advance ready stage transitions. */
bool ml_engine_dag_poll(void);

/* Dispatch at most one eligible DAG quantum onto the secondary execution space (or synchronously on CPU/OpenMP).
 * Respects priority+aging, foreground idle check, and p25 idle-window duration budget. */
bool ml_engine_dag_dispatch(int phase_id, bool ignore_budget = false, double max_rem_ms = 1.0e30);

/* Query DAG slot state, local-only committed state, and global runtime stats */
bool ml_engine_dag_get_slot_status(int op_id, int slot_id, MlDagSlotStatus &out);
bool ml_engine_get_local_slot_status(int op_id, int slot_id, uint64_t *gen_out,
                                     uint32_t *adam_t_out, double *last_hold_med_out);
void ml_engine_dag_get_stats(MlDagStats &out);
void ml_engine_dag_reset(void);

#ifdef ML_ENGINE_IDLE_SMOKE_TEST
/* Epoch 1 zero-deployment 2-operator smoke harness (registered before pool sizing in begrun.cc;
 * zero write handle to P[]/CellP[], local_only = 1, continuous warm-started chains).
 * Runtime mode (0=idle/Arm B, 1=active guarded/Arm C, 2=forced interference/Arm D) keeps all
 * comparison arms in one single binary to eliminate link-alignment confounders. */
void ml_engine_smoke_set_mode(int mode);
bool ml_engine_smoke_register_operators(MPI_Comm comm);
bool ml_engine_smoke_arm_initial_tasks(void);
void ml_engine_smoke_note_step_active(int n_active_local);
#endif

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
/* Epoch 1 self-test: record/H2D/query quarantine paths, local_only warm-start continuity, & Hermite handoff */
bool ml_engine_self_test_epoch1_quarantine_and_local(MPI_Comm comm);
/* Epoch 1 self-test: Hermite step-boundary readiness handoff through the gravity import reduction */
bool ml_engine_self_test_epoch1_hermite_boundary(MPI_Comm comm);
/* Epoch 1 self-test: split optimizer steps (block-chunked gradient) bit-identical to unsplit steps */
bool ml_engine_self_test_epoch1_split_step(MPI_Comm comm);
/* Epoch 1 self-test: split steps through the DAG scheduler (ownership, 256-refusal drop, resume, explicit finish) */
bool ml_engine_self_test_epoch1_split_dag(MPI_Comm comm);
/* Epoch 1 self-test: read-only precheck before primary-idle query (busy-stream no-mutation vs idle launch) + lease safety */
bool ml_engine_self_test_epoch1_precheck_and_lease(MPI_Comm comm);
#endif

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
/* Self-test exercising S0-06 128-task DAG, supersession, anti-starvation coalescing, priority+aging, & contention */
bool ml_engine_self_test_s06_dag(MPI_Comm comm);

/* Self-test measuring foreground latency under deliberate ~5 ms secondary-stream overrun
 * (scoped fg_exec.fence() vs global Kokkos::fence() control). */
bool ml_engine_self_test_s06_contention(MPI_Comm comm, double *out_bg_ms = nullptr,
                                        double *out_scoped_fg_ms = nullptr,
                                        double *out_global_fg_ms = nullptr);
#endif

/* ============================================================================
 * S0-07: Tail-Aware Admission Gate (med / p95 / max + capacity) &
 *        Versioned Collective Restart (GML2)
 * ============================================================================ */

struct MlGateResult
{
    int    passed;
    int    fail_reason; /* 0=ok, 1=insufficient_holdout, 2=capacity_ratio, 3=nonfinite, 4=med, 5=p95, 6=max */
    double med;
    double p95;
    double emax;
};

/* Evaluate tail-aware admission gate over per-sample relative holdout errors e[0..n_hold-1]. */
bool ml_eval_tail_admission_gate(const double *holdout_errs, int n_hold, int n_train,
                                 uint32_t n_params, const MlGateSpec &gate,
                                 MlGateResult &out);

/* All-rank restart hooks (Contract Clause 7):
 *  - ml_engine_before_restart_write(): drains secondary stream and freezes the exact published
 *    generation map + pub_m/v prior to restart(0) serialization.
 *  - ml_engine_save_gml2(FILE *fd) / ml_engine_load_gml2_staged(FILE *fd): per-rank I/O payload.
 *  - ml_engine_after_restart_read(MPI_Comm comm): collective validation of schema, FNV-1a hashes,
 *    rank consistency, and H2D completion before exposing restored models (discards working/DAG state). */
void ml_engine_before_restart_write(void);
bool ml_engine_save_gml2(FILE *fd);
bool ml_engine_load_gml2_staged(FILE *fd, bool saw_eof = false);
bool ml_engine_after_restart_read(MPI_Comm comm);

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
/* Self-test exercising S0-07 tail-aware gate (5 positive-failure tests) + GML2 collective restart */
bool ml_engine_self_test_s07_gates_and_gml2(MPI_Comm comm);
#endif

/* ============================================================================
 * S0-08: Cross-Platform Team-Tiled SMEM Generic Training, Holdout Validation,
 *        & Batched Device Inference (<= 18.0 KiB/team, zero stack spills)
 * ============================================================================ */

/* Compute exact team-scratch SMEM bytes for an architecture (strictly <= 18.0 KiB/team). */
size_t ml_engine_smem_bytes_for_arch(const MlArchSpec &arch, bool training);

/* Run n_steps of generic device batched Adam in team-scratch SMEM over frozen_slice's n_train samples. */
bool ml_engine_train_generic_quantum_device(int op_id, int slot_id, int n_steps,
                                            bool init_weights, bool warm_start,
                                            const double *aux_host = nullptr,
                                            bool sync_after = true);

/* Evaluate trained work_params on device over frozen_slice's disjoint n_hold samples + tail-aware gate. */
bool ml_engine_eval_generic_holdout_device(int op_id, int slot_id,
                                           const double *aux_host, MlGateResult &out_gate);

/* Batched device inference via active MlModelLease (team-tiled SMEM, OOD-checked per query).
 * Outputs:
 *  - ML_HEAD_VECTOR / ML_HEAD_SYMMETRIC_TENSOR: raw_out_dim doubles per query
 *  - ML_HEAD_CONSERVATIVE_POTENTIAL: 4 doubles per query [phi_hat, g_u[0], g_u[1], g_u[2]] */
bool ml_engine_eval_batch_device_raw(const MlModelLease &lease, const double *d_inputs,
                                     double *d_outputs, uint8_t *d_ood_ok, int n_queries,
                                     const void *fg_exec_space = nullptr);

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
/* Self-test exercising S0-08 SMEM budgets, 2-operator end-to-end generic device training,
 * tail-aware holdout gating, collective publish, and batched device-vs-host parity. */
bool ml_engine_self_test_s08_team_kernels(MPI_Comm comm);
#endif

/* ============================================================================
 * S0-09: Production Live-Operator Registration, Topology Epoch, & GPU Preflight
 * ============================================================================ */

/* Exact zero-padded embedding of a compact 3 -> h1 -> h2 -> 1 tanh potential (h1<=16, h2<=16)
 * into MLNeuralPotential::w[353]. Since tanh(0)==0 and unused rows/cols are 0, Phi, grad, and Hess
 * match ml_eval_conservative_grad_hess to machine precision with zero extra kernel registers/branches. */
inline bool ml_unpack_compact_potential_to_mlp(const double *src, uint32_t n_src,
                                               int h1, int h2, double out_w[ML_MLP_NPARAMS])
{
    if(!src || !out_w || h1 < 1 || h1 > ML_MLP_H1 || h2 < 1 || h2 > ML_MLP_H2) {return false;}
    const uint32_t need = (uint32_t)(h1 * 3 + h1 + h2 * h1 + h2 + h2 + 1);
    if(n_src != need) {return false;}
    for(int p = 0; p < ML_MLP_NPARAMS; p++) {out_w[p] = 0.0;}
    int off = 0;
    for(int i = 0; i < h1; i++) {
        for(int d = 0; d < 3; d++) {out_w[i * 3 + d] = src[off++];}
    }
    for(int i = 0; i < h1; i++) {out_w[48 + i] = src[off++];}
    for(int j = 0; j < h2; j++) {
        for(int i = 0; i < h1; i++) {out_w[64 + j * ML_MLP_H1 + i] = src[off++];}
    }
    for(int j = 0; j < h2; j++) {out_w[320 + j] = src[off++];}
    for(int j = 0; j < h2; j++) {out_w[336 + j] = src[off++];}
    out_w[352] = src[off++];
    return true;
}

/* Register the built-in Stage-0 live N-body operators deterministically on all ranks:
 *  - op 0 ("neural_potential_conservative"): 3->16->16->1 conservative potential (353 params, 16 slots)
 *  - op 1 ("orbit_flow_residual"):           7->12->12->6 dt-conditioned orbit flow residual (330 params, 16 slots)
 *  - op 2 ("neural_potential_compact"):      3->4->3->1 compact small-peak potential (35 params, 16 slots)
 * Must be called before restart(1) in begrun.cc so GML2 resume always finds matching operators. */
bool ml_engine_register_builtin_operators(MPI_Comm comm);
int  ml_engine_builtin_op_neural_potential(void);
int  ml_engine_builtin_op_orbit_flow(void);
int  ml_engine_builtin_op_neural_potential_compact(void);
bool ml_engine_copy_leased_params_host(const MlModelLease &lease, double *out_params, uint32_t max_params);

/* Pack authoritative ghost_exchange_topology_stamp(decomps, rearranges) into a canonical 64-bit epoch. */
inline uint64_t ml_engine_pack_topology_epoch(long long decomps, long long rearranges)
{
    return (((uint64_t)(decomps & 0xFFFFFFFFLL)) << 32) | ((uint64_t)(rearranges & 0xFFFFFFFFLL));
}

/* Component-wise monotonic check for coordinate-frame (topology_invariant) operators:
 * allows async training to commit across domain_Decomposition / rearrange_particle_sequence
 * while still rejecting any forged/future epoch. */
inline bool ml_engine_topology_epoch_not_future(uint64_t prop_epoch, uint64_t current_epoch)
{
    const uint32_t prop_d = (uint32_t)(prop_epoch >> 32);
    const uint32_t prop_r = (uint32_t)(prop_epoch & 0xFFFFFFFFULL);
    const uint32_t cur_d  = (uint32_t)(current_epoch >> 32);
    const uint32_t cur_r  = (uint32_t)(current_epoch & 0xFFFFFFFFULL);
    return (prop_d <= cur_d) && (prop_r <= cur_r);
}

/* ============================================================================
 * S0-14: Explicit Stage-1 Multiphysics Transfer Interface Specification
 * (Specification-only — NOT registered or launched in Stage-0 production runs.)
 *
 * Conservative Gas+BH Boundary-Flux Operator Contract (Common Operator Contract Clause 3):
 *  - Inputs  (in_dim=12):  [rho_norm, u_norm, v_rel(3), g_local(3), bh_mdot_norm, bh_spin_z, r_bnd_norm, dt_norm]
 *  - Outputs (out_dim=8):  oriented time-integrated boundary fluxes applied equal-and-opposite across
 *                          each patch/sink interface (or deferred ledger for inactive recipients):
 *                          [dM, dPx, dPy, dPz, dE, dZ_metals, dPhi_mono, dPhi_quad]
 *  - Capacity & Gate:      strict 2.0*P sample ratio + tail-aware (med/p95/max) admission + OOD envelope.
 *  - Architecture:         12 -> 12 -> 12 -> 8 (416 params, export-capacity stride=21, <= 18 KiB team SMEM).
 * ============================================================================ */
inline MlOperatorSpec ml_make_stage1_boundary_flux_spec(const char *name = "stage1_gas_bh_boundary_flux")
{
    MlOperatorSpec sp{};
    snprintf(sp.name, sizeof(sp.name), "%s", name ? name : "stage1_gas_bh_boundary_flux");
    sp.n_slots              = 4;
    sp.arch.in_dim          = 12;
    sp.arch.raw_out_dim     = 8;
    sp.arch.val_target_dim  = 8;
    sp.arch.grad_target_dim = 0;
    sp.arch.head_kind       = ML_HEAD_VECTOR;
    sp.arch.n_layers        = 3;
    sp.arch.layers[0]       = {ML_LAYER_DENSE, 12, 12, ML_ACT_SILU,   0, 0, 0, 0};
    sp.arch.layers[1]       = {ML_LAYER_DENSE, 12, 12, ML_ACT_TANH,   0, 0, 0, 0};
    sp.arch.layers[2]       = {ML_LAYER_DENSE, 12,  8, ML_ACT_LINEAR, 0, 0, 0, 0};
    sp.loss                 = {ML_LOSS_HUBER_ABS, 1.0, 0.1, 1.0, 0.0};
    sp.opt                  = {ML_OPT_ADAM, 0.015, 0.0, 10.0};
    sp.gate                 = {0.05, 0.12, 0.25, 2.0, 0.05};
    return sp;
}

#ifdef KOKKOS_CORE_HPP
inline bool ml_engine_freeze_samples(int op_id, int slot_id,
                                     const Kokkos::DefaultExecutionSpace *prod_exec,
                                     uint64_t topology_epoch, uint64_t split_seed,
                                     MlSampleSliceMeta *out_meta = nullptr)
{
    return ml_engine_freeze_samples_raw(op_id, slot_id, static_cast<const void *>(prod_exec),
                                        topology_epoch, split_seed, out_meta);
}

inline bool ml_engine_acquire_lease_pinned(int op_id, int slot_id,
                                           const Kokkos::DefaultExecutionSpace *fg_exec,
                                           const MlModelIdentity &expected_id,
                                           MlModelLease &out_lease,
                                           bool host_sync_only = false)
{
    return ml_engine_acquire_lease_pinned_raw(op_id, slot_id, static_cast<const void *>(fg_exec),
                                              expected_id, out_lease, host_sync_only);
}

inline bool ml_engine_release_lease(MlModelLease &lease, const Kokkos::DefaultExecutionSpace *fg_exec)
{
    return ml_engine_release_lease_raw(lease, static_cast<const void *>(fg_exec));
}

inline bool ml_engine_release_frozen_samples(int op_id, int slot_id,
                                             const Kokkos::DefaultExecutionSpace *train_exec = nullptr)
{
    return ml_engine_release_frozen_samples_raw(op_id, slot_id, static_cast<const void *>(train_exec));
}

inline bool ml_engine_quiesce_slot_leases(int op_id, int slot_id,
                                          const Kokkos::DefaultExecutionSpace *fg_exec = nullptr)
{
    return ml_engine_quiesce_slot_leases_raw(op_id, slot_id, static_cast<const void *>(fg_exec));
}
#endif

extern "C" int ml_engine_bg_stream_is_busy(void);
extern "C" long long ml_engine_bg_stream_query_count(void);
const void *ml_engine_get_bg_exec_for_launch(void);

#endif /* ML_NEURAL_POTENTIAL */

#endif /* GIZMO_ML_ENGINE_H */
