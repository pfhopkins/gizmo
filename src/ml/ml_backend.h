#ifndef GIZMO_ML_BACKEND_H
#define GIZMO_ML_BACKEND_H

/* Single-Source-of-Truth ML Backend & Pluggable Optimizer Contract (src/ml/ml_backend.h).
 *
 * Design principles:
 *  - Zero external runtime dependencies by default: ML_BACKEND_NATIVE_KOKKOS compiles
 *    and runs identically on CUDA (GB200), HIP (Frontier), and OpenMP (Mac/CPU).
 *  - Optional compile-time external inference adapters (ML_ENABLE_ONNX / ML_ENABLE_LIBTORCH)
 *    can be queried safely and fail closed when unlinked.
 *  - Zero device virtual functions / vtables: optimizer updates are enum-dispatched inside
 *    KOKKOS_INLINE_FUNCTION so CUDA/HIP register pressure stays minimal. */

#include <math.h>
#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif

enum MlBackendKind : int {
    ML_BACKEND_NATIVE_KOKKOS = 0, /* built-in device-resident Kokkos engine (always available) */
    ML_BACKEND_ONNX          = 1, /* optional ONNX Runtime adapter (requires -DML_ENABLE_ONNX) */
    ML_BACKEND_LIBTORCH      = 2  /* optional LibTorch adapter (requires -DML_ENABLE_LIBTORCH) */
};

enum MlOptimizerKind : int {
    ML_OPT_ADAM         = 0, /* bias-corrected Adam (default) */
    ML_OPT_SGD_MOMENTUM = 1, /* heavy-ball SGD with momentum (beta1=0.9) */
    ML_OPT_RMSPROP      = 2  /* RMSprop (beta2=0.99, eps=1e-8) */
};

static inline bool ml_backend_is_available(int backend_kind)
{
    /* Only implemented, linked backends report available (Codex P1-5). */
    return (backend_kind == ML_BACKEND_NATIVE_KOKKOS);
}

static inline const char *ml_backend_name(int backend_kind)
{
    switch(backend_kind) {
        case ML_BACKEND_NATIVE_KOKKOS: return "native_kokkos";
        case ML_BACKEND_ONNX:          return "onnx";
        case ML_BACKEND_LIBTORCH:      return "libtorch";
        default:                       return "unknown";
    }
}

/* SSOT device-callable per-parameter optimizer step (zero vtables, shared across all MLP families).
 * Clamps incoming gradient g to [-10, 10], updates moments (m, v) in place, and updates weight w. */
KOKKOS_INLINE_FUNCTION
static void ml_optimizer_step_dev(int opt_kind, double &w, double &m, double &v,
                                  double g_in, double lr, double weight_decay,
                                  double inv_b1, double inv_b2)
{
    const double beta1 = 0.9;
    const double beta2 = (opt_kind == ML_OPT_RMSPROP) ? 0.99 : 0.999;
    const double eps   = 1.0e-8;
    double g = g_in + weight_decay * w;
    if(g > 10.0) {g = 10.0;} else if(g < -10.0) {g = -10.0;}

    if(opt_kind == ML_OPT_SGD_MOMENTUM) {
        const double m_new = beta1 * m + g;
        m = m_new;
        w = w - lr * m_new;
    } else if(opt_kind == ML_OPT_RMSPROP) {
        const double v_new = beta2 * v + (1.0 - beta2) * g * g;
        v = v_new;
        w = w - lr * g / (sqrt(v_new) + eps);
    } else {
        /* ML_OPT_ADAM (default) */
        const double m_new = beta1 * m + (1.0 - beta1) * g;
        const double v_new = beta2 * v + (1.0 - beta2) * g * g;
        m = m_new;
        v = v_new;
        w = w - lr * (m_new * inv_b1) / (sqrt(v_new * inv_b2) + eps);
    }
}

#endif /* GIZMO_ML_BACKEND_H */
