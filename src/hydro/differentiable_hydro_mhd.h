#ifndef GIZMO_DIFFERENTIABLE_HYDRO_MHD_H
#define GIZMO_DIFFERENTIABLE_HYDRO_MHD_H

#include <Kokkos_Core.hpp>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace gizmo_diff {

constexpr double kPi = 3.14159265358979323846;

enum class DtMode : int {
    Fixed = 0,            // Constant user-specified dt
    AdaptiveStopGrad = 1, // Global CFL dt(U^n) with stop-gradient (zero tangent through min_i dt_i)
    AdaptiveDiff = 2      // Exact differentiation through global CFL arg-min dt(U^n) & T_end clamp
};

struct DiffConfig {
    double gamma = 5.0 / 3.0;
    double rho_floor = 1e-8;
    double p_floor = 1e-8;
    double ch_dedner = 1.0;
    double cp2_ratio = 0.18;
    bool mhd = false;
    bool use_hlld = true;
    bool use_hllc = true;
    bool powell_source = true;
    bool dedner_damping = true;
    bool mfm_lagrangian = false; // true: MFM (zero mass flux); false: MFV/Eulerian
    int limiter_mode = 1;        // 0: 1st-order, 1: true C^1 squared van-Albada TVD, 2: piecewise MC with bitmask
    int dim = 2;                 // 2 or 3
    DtMode dt_mode = DtMode::Fixed;
    double cfl = 0.3;
    double dt_max = 1e30;
    double t_end = -1.0;         // If > 0 in Adaptive* mode, clamps final step dt = t_end - t
    double smooth_riemann_eps = 0.0; // >0: C^inf sigmoid-blended Riemann fan + smooth wave speeds (eliminates sonic/shock kinks)
    double smooth_cfl_beta = 0.0;    // >0: smooth log-sum-exp global CFL rate (eliminates arg-max cell jumps under AdaptiveDiff)
};

struct GravityConfig {
    bool enabled = false;
    double G = 1.0;
    double softening = 0.05; // Plummer softening for particle N-body gravity
};

struct FeedbackSource {
    double x[3] = {0.5, 0.5, 0.5};
    double weight = 1.0; // SFR / luminosity scale S_s
};

struct FeedbackParams {
    double eta_M = 0.0;   // Mass loading parameter
    double eta_p = 0.0;   // Radial momentum loading parameter (zero net momentum!)
    double eta_E = 0.0;   // Thermal energy loading parameter
    double eps_ff = 0.0;  // Optional continuous Schmidt-Kennicutt in-situ feedback efficiency
};

struct FeedbackConfig {
    bool enabled = false;
    double h_fb = 0.2;
    double r_soft = 0.02; // Smooth radial unit-vector regularization at r = 0
    double G_sk = 1.0;    // Gravitational constant in Schmidt-Kennicutt sqrt(G)*rho^(3/2)
    double e_sk = 1.0;    // Specific energy scale for Schmidt-Kennicutt in-situ heating
    std::vector<FeedbackSource> sources;
};

// ============================================================================
// Stack-resident Forward-Tangent (Dual) & Compact Overflow-Checked LocalTape
// Zero heap allocation, 100% Kokkos device-math safe, GPU stack audited!
// ============================================================================
struct Dual {
    double v = 0.0;
    double d = 0.0;
    KOKKOS_INLINE_FUNCTION constexpr Dual() = default;
    KOKKOS_INLINE_FUNCTION constexpr Dual(double val, double dot = 0.0) : v(val), d(dot) {}
};

KOKKOS_INLINE_FUNCTION constexpr Dual operator+(Dual a, Dual b) { return {a.v + b.v, a.d + b.d}; }
KOKKOS_INLINE_FUNCTION constexpr Dual operator-(Dual a, Dual b) { return {a.v - b.v, a.d - b.d}; }
KOKKOS_INLINE_FUNCTION constexpr Dual operator-(Dual a) { return {-a.v, -a.d}; }
KOKKOS_INLINE_FUNCTION constexpr Dual operator*(Dual a, Dual b) { return {a.v * b.v, a.d * b.v + a.v * b.d}; }
KOKKOS_INLINE_FUNCTION constexpr Dual operator/(Dual a, Dual b) {
    double inv = 1.0 / b.v;
    return {a.v * inv, (a.d - a.v * inv * b.d) * inv};
}
KOKKOS_INLINE_FUNCTION constexpr Dual operator+(Dual a, double b) { return {a.v + b, a.d}; }
KOKKOS_INLINE_FUNCTION constexpr Dual operator+(double a, Dual b) { return {a + b.v, b.d}; }
KOKKOS_INLINE_FUNCTION constexpr Dual operator-(Dual a, double b) { return {a.v - b, a.d}; }
KOKKOS_INLINE_FUNCTION constexpr Dual operator-(double a, Dual b) { return {a - b.v, -b.d}; }
KOKKOS_INLINE_FUNCTION constexpr Dual operator*(Dual a, double b) { return {a.v * b, a.d * b}; }
KOKKOS_INLINE_FUNCTION constexpr Dual operator*(double a, Dual b) { return {a * b.v, a * b.d}; }
KOKKOS_INLINE_FUNCTION constexpr Dual operator/(Dual a, double b) { double inv = 1.0 / b; return {a.v * inv, a.d * inv}; }
KOKKOS_INLINE_FUNCTION constexpr Dual operator/(double a, Dual b) {
    double inv = 1.0 / b.v;
    return {a * inv, (-a * inv * inv) * b.d};
}
KOKKOS_INLINE_FUNCTION Dual d_sqrt(Dual a) {
    double s = Kokkos::sqrt(a.v);
    return {s, (s > 0.0) ? (0.5 * a.d / s) : 0.0};
}
KOKKOS_INLINE_FUNCTION Dual d_exp(Dual a) {
    double e = Kokkos::exp(a.v);
    return {e, e * a.d};
}
KOKKOS_INLINE_FUNCTION Dual d_abs(Dual a, bool pos_mask) {
    return pos_mask ? a : (-a);
}

// Compact SOA LocalTape (20 bytes/node, no unused `val` field, explicit overflow abort!)
// Used ONLY by RiemannDiff (exact analytical adjoints used for PrimCons, Limiter, HalfStep, MeshlessGeometry, Gravity, Feedback).
template <int MaxNodes>
struct LocalTape {
    int16_t a[MaxNodes];
    int16_t b[MaxNodes];
    double wa[MaxNodes];
    double wb[MaxNodes];
    int count = 0;

    KOKKOS_INLINE_FUNCTION int var(double) {
        if (count >= MaxNodes) Kokkos::abort("gizmo_diff::LocalTape overflow in var()");
        int idx = count++;
        a[idx] = -1; b[idx] = -1; wa[idx] = 0.0; wb[idx] = 0.0;
        return idx;
    }
    KOKKOS_INLINE_FUNCTION int push1(int ia, double w_a) {
        if (ia < 0) return -1;
        if (count >= MaxNodes) Kokkos::abort("gizmo_diff::LocalTape overflow in push1()");
        int idx = count++;
        a[idx] = static_cast<int16_t>(ia); b[idx] = -1; wa[idx] = w_a; wb[idx] = 0.0;
        return idx;
    }
    KOKKOS_INLINE_FUNCTION int push2(int ia, int ib, double w_a, double w_b) {
        if (ia < 0 && ib < 0) return -1;
        if (count >= MaxNodes) Kokkos::abort("gizmo_diff::LocalTape overflow in push2()");
        int idx = count++;
        a[idx] = static_cast<int16_t>(ia); b[idx] = static_cast<int16_t>(ib);
        wa[idx] = w_a; wb[idx] = w_b;
        return idx;
    }
    KOKKOS_INLINE_FUNCTION void reverse(const int* out_idx, const double* out_bar, int n_out,
                                        double* bar_buf) const {
        for (int i = 0; i < count; ++i) bar_buf[i] = 0.0;
        for (int k = 0; k < n_out; ++k) {
            if (out_idx[k] >= 0) bar_buf[out_idx[k]] += out_bar[k];
        }
        for (int i = count - 1; i >= 0; --i) {
            double g = bar_buf[i];
            if (g == 0.0) continue;
            if (a[i] >= 0) bar_buf[a[i]] += wa[i] * g;
            if (b[i] >= 0) bar_buf[b[i]] += wb[i] * g;
        }
    }
};

template <int MaxNodes>
struct TVar {
    LocalTape<MaxNodes>* tape = nullptr;
    int idx = -1;
    double v = 0.0;

    KOKKOS_INLINE_FUNCTION TVar() = default;
    KOKKOS_INLINE_FUNCTION constexpr TVar(double val) : tape(nullptr), idx(-1), v(val) {}
    KOKKOS_INLINE_FUNCTION TVar(LocalTape<MaxNodes>* t, double val, bool as_input = false) : tape(t), v(val) {
        if (tape && as_input) idx = tape->var(val);
    }
    KOKKOS_INLINE_FUNCTION TVar(LocalTape<MaxNodes>* t, int i, double val) : tape(t), idx(i), v(val) {}
};

template <int N>
KOKKOS_INLINE_FUNCTION TVar<N> operator+(TVar<N> a, TVar<N> b) {
    auto* t = a.tape ? a.tape : b.tape;
    return {t, t ? t->push2(a.idx, b.idx, 1.0, 1.0) : -1, a.v + b.v};
}
template <int N>
KOKKOS_INLINE_FUNCTION TVar<N> operator-(TVar<N> a, TVar<N> b) {
    auto* t = a.tape ? a.tape : b.tape;
    return {t, t ? t->push2(a.idx, b.idx, 1.0, -1.0) : -1, a.v - b.v};
}
template <int N>
KOKKOS_INLINE_FUNCTION TVar<N> operator-(TVar<N> a) {
    return {a.tape, a.tape ? a.tape->push1(a.idx, -1.0) : -1, -a.v};
}
template <int N>
KOKKOS_INLINE_FUNCTION TVar<N> operator*(TVar<N> a, TVar<N> b) {
    auto* t = a.tape ? a.tape : b.tape;
    return {t, t ? t->push2(a.idx, b.idx, b.v, a.v) : -1, a.v * b.v};
}
template <int N>
KOKKOS_INLINE_FUNCTION TVar<N> operator/(TVar<N> a, TVar<N> b) {
    auto* t = a.tape ? a.tape : b.tape;
    double inv = 1.0 / b.v;
    double val = a.v * inv;
    return {t, t ? t->push2(a.idx, b.idx, inv, -val * inv) : -1, val};
}
template <int N>
KOKKOS_INLINE_FUNCTION TVar<N> operator+(TVar<N> a, double b) {
    return {a.tape, a.idx, a.v + b}; // zero new node needed!
}
template <int N>
KOKKOS_INLINE_FUNCTION TVar<N> operator+(double a, TVar<N> b) { return b + a; }
template <int N>
KOKKOS_INLINE_FUNCTION TVar<N> operator-(TVar<N> a, double b) {
    return {a.tape, a.idx, a.v - b}; // zero new node needed!
}
template <int N>
KOKKOS_INLINE_FUNCTION TVar<N> operator-(double a, TVar<N> b) {
    return {b.tape, b.tape ? b.tape->push1(b.idx, -1.0) : -1, a - b.v};
}
template <int N>
KOKKOS_INLINE_FUNCTION TVar<N> operator*(TVar<N> a, double b) {
    return {a.tape, (a.tape && b != 0.0) ? a.tape->push1(a.idx, b) : -1, a.v * b};
}
template <int N>
KOKKOS_INLINE_FUNCTION TVar<N> operator*(double a, TVar<N> b) { return b * a; }
template <int N>
KOKKOS_INLINE_FUNCTION TVar<N> operator/(TVar<N> a, double b) {
    double inv = 1.0 / b;
    return {a.tape, a.tape ? a.tape->push1(a.idx, inv) : -1, a.v * inv};
}
template <int N>
KOKKOS_INLINE_FUNCTION TVar<N> operator/(double a, TVar<N> b) {
    double inv = 1.0 / b.v;
    double val = a * inv;
    return {b.tape, b.tape ? b.tape->push1(b.idx, -val * inv) : -1, val};
}
template <int N>
KOKKOS_INLINE_FUNCTION TVar<N> d_sqrt(TVar<N> a) {
    double s = Kokkos::sqrt(a.v);
    double w = (s > 0.0) ? (0.5 / s) : 0.0;
    return {a.tape, a.tape ? a.tape->push1(a.idx, w) : -1, s};
}
template <int N>
KOKKOS_INLINE_FUNCTION TVar<N> d_exp(TVar<N> a) {
    double e = Kokkos::exp(a.v);
    return {a.tape, a.tape ? a.tape->push1(a.idx, e) : -1, e};
}
template <int N>
KOKKOS_INLINE_FUNCTION TVar<N> d_abs(TVar<N> a, bool pos_mask) {
    return pos_mask ? a : (-a);
}

KOKKOS_INLINE_FUNCTION double d_sqrt(double a) { return Kokkos::sqrt(a); }
KOKKOS_INLINE_FUNCTION double d_exp(double a) { return Kokkos::exp(a); }
KOKKOS_INLINE_FUNCTION double d_abs(double a, bool pos_mask) { return pos_mask ? a : -a; }

// Smooth C^inf logistic sigmoid sigma(x / eps) with overflow-safe evaluation
template <typename S>
KOKKOS_INLINE_FUNCTION S d_sigmoid(S x, double eps) {
    S z = x / eps;
    // Clamp exponent cleanly via double branch on value (smooth everywhere for |z| < 30)
    double zv = 0.0;
    if constexpr (std::is_same_v<S, double>) zv = z;
    else zv = z.v;
    if (zv > 35.0)  return S(1.0);
    if (zv < -35.0) return S(0.0);
    return 1.0 / (1.0 + d_exp(-z));
}

// Smooth C^inf softmin(a, b; eps) and softmax(a, b; eps)
template <typename S>
KOKKOS_INLINE_FUNCTION S d_smooth_min(S a, S b, double eps) {
    S diff = a - b;
    S s = d_sigmoid(diff, eps); // -> 1 when a > b (picks b), -> 0 when a < b (picks a)
    return a * (1.0 - s) + b * s - eps * 0.0;
}
template <typename S>
KOKKOS_INLINE_FUNCTION S d_smooth_max(S a, S b, double eps) {
    S diff = a - b;
    S s = d_sigmoid(diff, eps); // -> 1 when a > b (picks a), -> 0 when a < b (picks b)
    return a * s + b * (1.0 - s);
}

// ============================================================================
// 1. Primitive <-> Conservative Conversions (Zero-Tape Analytical Adjoint!)
//    Cons U: [0]=rho, [1..3]=rho*u_{x,y,z}, [4]=E, [5..7]=B_{x,y,z}, [8]=psi
//    Prim W: [0]=rho, [1..3]=u_{x,y,z},     [4]=P, [5..7]=B_{x,y,z}, [8]=psi
// ============================================================================
struct PrimConsDiff {
    static constexpr uint32_t BIT_RHO_CLAMP = 1u << 0;
    static constexpr uint32_t BIT_P_CLAMP   = 1u << 1;

    KOKKOS_INLINE_FUNCTION static uint32_t branches_cons_to_prim(const double* U, const DiffConfig& cfg) {
        uint32_t mask = 0;
        double rho = U[0];
        if (rho < cfg.rho_floor) { mask |= BIT_RHO_CLAMP; rho = cfg.rho_floor; }
        double inv_rho = 1.0 / rho;
        double ke = 0.5 * (U[1] * U[1] + U[2] * U[2] + U[3] * U[3]) * inv_rho;
        double me = cfg.mhd ? 0.5 * (U[5] * U[5] + U[6] * U[6] + U[7] * U[7]) : 0.0;
        double p = (cfg.gamma - 1.0) * (U[4] - ke - me);
        if (p < cfg.p_floor) mask |= BIT_P_CLAMP;
        return mask;
    }

    template <typename S>
    KOKKOS_INLINE_FUNCTION static void cons_to_prim_t(const S* U, S* W, uint32_t mask, const DiffConfig& cfg) {
        S rho = (mask & BIT_RHO_CLAMP) ? S(cfg.rho_floor) : U[0];
        S inv_rho = 1.0 / rho;
        W[0] = rho;
        W[1] = U[1] * inv_rho;
        W[2] = U[2] * inv_rho;
        W[3] = U[3] * inv_rho;
        S ke = 0.5 * (U[1] * U[1] + U[2] * U[2] + U[3] * U[3]) * inv_rho;
        S me = cfg.mhd ? (0.5 * (U[5] * U[5] + U[6] * U[6] + U[7] * U[7])) : S(0.0);
        S p_raw = (cfg.gamma - 1.0) * (U[4] - ke - me);
        W[4] = (mask & BIT_P_CLAMP) ? S(cfg.p_floor) : p_raw;
        if (cfg.mhd) {
            W[5] = U[5]; W[6] = U[6]; W[7] = U[7]; W[8] = U[8];
        }
    }

    KOKKOS_INLINE_FUNCTION static uint32_t cons_to_prim(const double* U, double* W, const DiffConfig& cfg) {
        uint32_t mask = branches_cons_to_prim(U, cfg);
        cons_to_prim_t(U, W, mask, cfg);
        return mask;
    }

    KOKKOS_INLINE_FUNCTION static void cons_to_prim_tangent(const double* U, const double* dU,
                                                            double* W, double* dW,
                                                            uint32_t mask, const DiffConfig& cfg) {
        int nv = cfg.mhd ? 9 : 5;
        Dual Ud[9], Wd[9];
        for (int k = 0; k < nv; ++k) Ud[k] = Dual(U[k], dU[k]);
        cons_to_prim_t(Ud, Wd, mask, cfg);
        for (int k = 0; k < nv; ++k) { W[k] = Wd[k].v; dW[k] = Wd[k].d; }
    }

    // Exact zero-tape analytical reverse-mode adjoint!
    KOKKOS_INLINE_FUNCTION static void cons_to_prim_adjoint(const double* U, const double* W_bar,
                                                            double* U_bar, uint32_t mask, const DiffConfig& cfg) {
        bool rho_clamp = (mask & BIT_RHO_CLAMP) != 0u;
        bool p_clamp   = (mask & BIT_P_CLAMP)   != 0u;
        double rho = rho_clamp ? cfg.rho_floor : U[0];
        double inv_rho = 1.0 / rho;
        double ux = U[1] * inv_rho, uy = U[2] * inv_rho, uz = U[3] * inv_rho;
        double v2 = ux * ux + uy * uy + uz * uz;
        double gm1 = cfg.gamma - 1.0;

        double p_b = p_clamp ? 0.0 : (gm1 * W_bar[4]);
        double rho_b = W_bar[0] - (W_bar[1] * ux + W_bar[2] * uy + W_bar[3] * uz) * inv_rho + 0.5 * v2 * p_b;
        if (!rho_clamp) U_bar[0] += rho_b;

        U_bar[1] += W_bar[1] * inv_rho - ux * p_b;
        U_bar[2] += W_bar[2] * inv_rho - uy * p_b;
        U_bar[3] += W_bar[3] * inv_rho - uz * p_b;
        U_bar[4] += p_b;

        if (cfg.mhd) {
            U_bar[5] += W_bar[5] - U[5] * p_b;
            U_bar[6] += W_bar[6] - U[6] * p_b;
            U_bar[7] += W_bar[7] - U[7] * p_b;
            U_bar[8] += W_bar[8];
        }
    }

    template <typename S>
    KOKKOS_INLINE_FUNCTION static void prim_to_cons_t(const S* W, S* U, const DiffConfig& cfg) {
        S rho = W[0];
        U[0] = rho;
        U[1] = rho * W[1];
        U[2] = rho * W[2];
        U[3] = rho * W[3];
        S ke = 0.5 * rho * (W[1] * W[1] + W[2] * W[2] + W[3] * W[3]);
        S me = cfg.mhd ? (0.5 * (W[5] * W[5] + W[6] * W[6] + W[7] * W[7])) : S(0.0);
        U[4] = W[4] / (cfg.gamma - 1.0) + ke + me;
        if (cfg.mhd) {
            U[5] = W[5]; U[6] = W[6]; U[7] = W[7]; U[8] = W[8];
        }
    }

    KOKKOS_INLINE_FUNCTION static void prim_to_cons(const double* W, double* U, const DiffConfig& cfg) {
        prim_to_cons_t(W, U, cfg);
    }

    KOKKOS_INLINE_FUNCTION static void prim_to_cons_tangent(const double* W, const double* dW,
                                                            double* U, double* dU, const DiffConfig& cfg) {
        int nv = cfg.mhd ? 9 : 5;
        Dual Wd[9], Ud[9];
        for (int k = 0; k < nv; ++k) Wd[k] = Dual(W[k], dW[k]);
        prim_to_cons_t(Wd, Ud, cfg);
        for (int k = 0; k < nv; ++k) { U[k] = Ud[k].v; dU[k] = Ud[k].d; }
    }

    // Exact zero-tape analytical reverse-mode adjoint!
    KOKKOS_INLINE_FUNCTION static void prim_to_cons_adjoint(const double* W, const double* U_bar,
                                                            double* W_bar, const DiffConfig& cfg) {
        double rho = W[0], ux = W[1], uy = W[2], uz = W[3];
        double v2 = ux * ux + uy * uy + uz * uz;
        W_bar[0] += U_bar[0] + U_bar[1] * ux + U_bar[2] * uy + U_bar[3] * uz + 0.5 * v2 * U_bar[4];
        W_bar[1] += rho * (U_bar[1] + ux * U_bar[4]);
        W_bar[2] += rho * (U_bar[2] + uy * U_bar[4]);
        W_bar[3] += rho * (U_bar[3] + uz * U_bar[4]);
        W_bar[4] += U_bar[4] / (cfg.gamma - 1.0);
        if (cfg.mhd) {
            W_bar[5] += U_bar[5] + W[5] * U_bar[4];
            W_bar[6] += U_bar[6] + W[6] * U_bar[4];
            W_bar[7] += U_bar[7] + W[7] * U_bar[4];
            W_bar[8] += U_bar[8];
        }
    }
};

// ============================================================================
// 2. Slope Limiter (Zero-Tape Analytical Adjoint!) & MUSCL-Hancock Half-Step
//    mode == 0: first-order
//    mode == 1: true C^1-smooth squared van-Albada TVD limiter:
//               phi(a, b) = 2 a^2 b^2 (a + b) / ((a^2 + b^2)^2 + eps) for ab > 0, else 0
//               Exact 2nd-order (phi(a,a)=a), symmetric, TVD (< 1.07 min(|a|,|b|)),
//               AND dphi/da|_{a=0+} = 0 = dphi/da|_{a=0-} (true C^1 across extrema!)
//    mode == 2: piecewise MC limiter locked to bitmask
// ============================================================================
struct GradientLimiterDiff {
    KOKKOS_INLINE_FUNCTION static uint32_t branches_mc(double dm, double dp) {
        if (dm * dp <= 0.0) return 0u;
        uint32_t m = 1u;
        if (dm > 0.0) m |= (1u << 3);
        double a = 2.0 * Kokkos::fabs(dm);
        double b = 2.0 * Kokkos::fabs(dp);
        double c = 0.5 * Kokkos::fabs(dm + dp);
        int sel = 0;
        double best = a;
        if (b < best) { best = b; sel = 1; }
        if (c < best) { sel = 2; }
        m |= (static_cast<uint32_t>(sel) << 1);
        return m;
    }

    template <typename S>
    KOKKOS_INLINE_FUNCTION static S limit_slope_t(S dm, S dp, double inv_dx, int mode, uint32_t mask) {
        if (mode == 0 || !(mask & 1u)) return S(0.0);
        if (mode == 1) {
            S a2 = dm * dm;
            S b2 = dp * dp;
            S s2 = a2 + b2;
            S denom = s2 * s2 + 1e-30;
            return (2.0 * a2 * b2 * (dm + dp)) / denom * inv_dx;
        }
        bool pos = (mask & (1u << 3)) != 0u;
        uint32_t sel = (mask >> 1) & 3u;
        S mag = (sel == 0u) ? (2.0 * d_abs(dm, pos))
              : ((sel == 1u) ? (2.0 * d_abs(dp, pos)) : (0.5 * d_abs(dm + dp, pos)));
        return (pos ? mag : (-mag)) * inv_dx;
    }

    KOKKOS_INLINE_FUNCTION static uint32_t branches(double wm, double w0, double wp) {
        return branches_mc(w0 - wm, wp - w0);
    }

    KOKKOS_INLINE_FUNCTION static double limit(double wm, double w0, double wp, double inv_dx, int mode, uint32_t mask) {
        return limit_slope_t(w0 - wm, wp - w0, inv_dx, mode, mask);
    }

    KOKKOS_INLINE_FUNCTION static void limit_tangent(double wm, double w0, double wp,
                                                     double dwm, double dw0, double dwp,
                                                     double inv_dx, int mode, uint32_t mask,
                                                     double& s, double& ds) {
        Dual r = limit_slope_t(Dual(w0 - wm, dw0 - dwm), Dual(wp - w0, dwp - dw0), inv_dx, mode, mask);
        s = r.v; ds = r.d;
    }

    // Exact zero-tape analytical reverse-mode adjoint!
    KOKKOS_INLINE_FUNCTION static void limit_adjoint(double wm, double w0, double wp,
                                                     double s_bar, double inv_dx, int mode, uint32_t mask,
                                                     double& wm_bar, double& w0_bar, double& wp_bar) {
        if (mode == 0 || !(mask & 1u) || s_bar == 0.0) return;
        double dm = w0 - wm;
        double dp = wp - w0;
        double g = s_bar * inv_dx;
        double d_dm = 0.0, d_dp = 0.0;
        if (mode == 1) {
            double a2 = dm * dm, b2 = dp * dp;
            double s2 = a2 + b2;
            double D = s2 * s2 + 1e-30;
            double invD = 1.0 / D;
            double num = 2.0 * a2 * b2 * (dm + dp);
            double q = num * invD;
            double dnum_da = 2.0 * b2 * (2.0 * dm * (dm + dp) + a2);
            double dnum_db = 2.0 * a2 * (2.0 * dp * (dm + dp) + b2);
            double dD_da = 4.0 * s2 * dm;
            double dD_db = 4.0 * s2 * dp;
            d_dm = g * (dnum_da - q * dD_da) * invD;
            d_dp = g * (dnum_db - q * dD_db) * invD;
        } else {
            uint32_t sel = (mask >> 1) & 3u;
            if (sel == 0u)      { d_dm = 2.0 * g; }
            else if (sel == 1u) { d_dp = 2.0 * g; }
            else                { d_dm = 0.5 * g; d_dp = 0.5 * g; }
        }
        wm_bar -= d_dm;
        w0_bar += d_dm - d_dp;
        wp_bar += d_dp;
    }
};

// MUSCL-Hancock quasi-linear primitive half-step predictor with zero-tape analytical adjoint
// AND exact sensitivity w.r.t. half_dt (needed by DtMode::AdaptiveDiff!).
struct HalfStepDiff {
    template <typename S>
    KOKKOS_INLINE_FUNCTION static void predict_face_t(
        const S* W, const S* sx, const S* sy, const S* sz,
        double dx_off, double dy_off, double dz_off, S half_dt,
        const DiffConfig& cfg, uint32_t clamp_mask, S* W_out)
    {
        S rho = W[0], ux = W[1], uy = W[2], uz = W[3], P = W[4];
        S div_u = sx[1] + sy[2] + sz[3];

        S drho_dt = -(ux * sx[0] + uy * sy[0] + uz * sz[0] + rho * div_u);
        S inv_rho = 1.0 / rho;
        S dux_dt = -(ux * sx[1] + uy * sy[1] + uz * sz[1] + sx[4] * inv_rho);
        S duy_dt = -(ux * sx[2] + uy * sy[2] + uz * sz[2] + sy[4] * inv_rho);
        S duz_dt = -(ux * sx[3] + uy * sy[3] + uz * sz[3] + sz[4] * inv_rho);
        S dP_dt  = -(ux * sx[4] + uy * sy[4] + uz * sz[4] + cfg.gamma * P * div_u);

        if (cfg.mhd) {
            S Bx = W[5], By = W[6], Bz = W[7];
            S B_dot_grad_Bx = Bx * sx[5] + By * sy[5] + Bz * sz[5];
            S B_dot_grad_By = Bx * sx[6] + By * sy[6] + Bz * sz[6];
            S B_dot_grad_Bz = Bx * sx[7] + By * sy[7] + Bz * sz[7];
            S dB2x = Bx * sx[5] + By * sx[6] + Bz * sx[7];
            S dB2y = Bx * sy[5] + By * sy[6] + Bz * sy[7];
            S dB2z = Bx * sz[5] + By * sz[6] + Bz * sz[7];
            dux_dt = dux_dt + (B_dot_grad_Bx - dB2x) * inv_rho;
            duy_dt = duy_dt + (B_dot_grad_By - dB2y) * inv_rho;
            duz_dt = duz_dt + (B_dot_grad_Bz - dB2z) * inv_rho;

            S div_B = sx[5] + sy[6] + sz[7];
            S dBx_dt = -(ux * sx[5] + uy * sy[5] + uz * sz[5]) + (Bx * sx[1] + By * sy[1] + Bz * sz[1]) - Bx * div_u - sx[8];
            S dBy_dt = -(ux * sx[6] + uy * sy[6] + uz * sz[6]) + (Bx * sx[2] + By * sy[2] + Bz * sz[2]) - By * div_u - sy[8];
            S dBz_dt = -(ux * sx[7] + uy * sy[7] + uz * sz[7]) + (Bx * sx[3] + By * sy[3] + Bz * sz[3]) - Bz * div_u - sz[8];
            S dpsi_dt = -(cfg.ch_dedner * cfg.ch_dedner) * div_B - (ux * sx[8] + uy * sy[8] + uz * sz[8]);

            W_out[5] = Bx   + dx_off * sx[5] + dy_off * sy[5] + dz_off * sz[5] + half_dt * dBx_dt;
            W_out[6] = By   + dx_off * sx[6] + dy_off * sy[6] + dz_off * sz[6] + half_dt * dBy_dt;
            W_out[7] = Bz   + dx_off * sx[7] + dy_off * sy[7] + dz_off * sz[7] + half_dt * dBz_dt;
            W_out[8] = W[8] + dx_off * sx[8] + dy_off * sy[8] + dz_off * sz[8] + half_dt * dpsi_dt;
        }

        S rho_p = rho + dx_off * sx[0] + dy_off * sy[0] + dz_off * sz[0] + half_dt * drho_dt;
        S P_p   = P   + dx_off * sx[4] + dy_off * sy[4] + dz_off * sz[4] + half_dt * dP_dt;
        W_out[0] = (clamp_mask & 1u) ? rho : rho_p;
        W_out[1] = ux + dx_off * sx[1] + dy_off * sy[1] + dz_off * sz[1] + half_dt * dux_dt;
        W_out[2] = uy + dx_off * sx[2] + dy_off * sy[2] + dz_off * sz[2] + half_dt * duy_dt;
        W_out[3] = uz + dx_off * sx[3] + dy_off * sy[3] + dz_off * sz[3] + half_dt * duz_dt;
        W_out[4] = (clamp_mask & 2u) ? P : P_p;
    }

    KOKKOS_INLINE_FUNCTION static uint32_t branches(
        const double* W, const double* sx, const double* sy, const double* sz,
        double dx_off, double dy_off, double dz_off, double half_dt, const DiffConfig& cfg)
    {
        double tmp[9];
        predict_face_t(W, sx, sy, sz, dx_off, dy_off, dz_off, half_dt, cfg, 0u, tmp);
        uint32_t m = 0u;
        if (tmp[0] <= cfg.rho_floor) m |= 1u;
        if (tmp[4] <= cfg.p_floor)   m |= 2u;
        return m;
    }

    KOKKOS_INLINE_FUNCTION static uint32_t predict(
        const double* W, const double* sx, const double* sy, const double* sz,
        double dx_off, double dy_off, double dz_off, double half_dt, const DiffConfig& cfg, double* W_out)
    {
        uint32_t m = branches(W, sx, sy, sz, dx_off, dy_off, dz_off, half_dt, cfg);
        predict_face_t(W, sx, sy, sz, dx_off, dy_off, dz_off, half_dt, cfg, m, W_out);
        return m;
    }

    KOKKOS_INLINE_FUNCTION static void predict_tangent(
        const double* W, const double* sx, const double* sy, const double* sz,
        const double* dW, const double* dsx, const double* dsy, const double* dsz,
        double dx_off, double dy_off, double dz_off, double half_dt, double d_half_dt,
        const DiffConfig& cfg, uint32_t mask, double* W_out, double* dW_out)
    {
        int nv = cfg.mhd ? 9 : 5;
        Dual Wd[9], sxd[9], syd[9], szd[9], outd[9];
        for (int k = 0; k < nv; ++k) {
            Wd[k]  = Dual(W[k], dW[k]);
            sxd[k] = Dual(sx[k], dsx[k]);
            syd[k] = Dual(sy[k], dsy[k]);
            szd[k] = Dual(sz[k], dsz[k]);
        }
        predict_face_t(Wd, sxd, syd, szd, dx_off, dy_off, dz_off, Dual(half_dt, d_half_dt), cfg, mask, outd);
        for (int k = 0; k < nv; ++k) { W_out[k] = outd[k].v; dW_out[k] = outd[k].d; }
    }

    // Convenience overload with d_half_dt = 0
    KOKKOS_INLINE_FUNCTION static void predict_tangent(
        const double* W, const double* sx, const double* sy, const double* sz,
        const double* dW, const double* dsx, const double* dsy, const double* dsz,
        double dx_off, double dy_off, double dz_off, double half_dt, const DiffConfig& cfg,
        uint32_t mask, double* W_out, double* dW_out)
    {
        predict_tangent(W, sx, sy, sz, dW, dsx, dsy, dsz, dx_off, dy_off, dz_off, half_dt, 0.0, cfg, mask, W_out, dW_out);
    }

    // Exact zero-tape analytical reverse-mode adjoint (also accumulates half_dt_bar!)
    KOKKOS_INLINE_FUNCTION static void predict_adjoint(
        const double* W, const double* sx, const double* sy, const double* sz,
        const double* W_out_bar, double dx_off, double dy_off, double dz_off, double half_dt,
        const DiffConfig& cfg, uint32_t mask,
        double* W_bar, double* sx_bar, double* sy_bar, double* sz_bar, double* half_dt_bar = nullptr)
    {
        const double rho = W[0], ux = W[1], uy = W[2], uz = W[3], P = W[4];
        const double inv_rho = 1.0 / rho;
        const double inv_rho2 = inv_rho * inv_rho;
        const double div_u = sx[1] + sy[2] + sz[3];

        const bool clamp_rho = (mask & 1u) != 0u;
        const bool clamp_P   = (mask & 2u) != 0u;

        // Direct W_bar contributions + spatial offset contributions
        const int nv = cfg.mhd ? 9 : 5;
        for (int k = 0; k < nv; ++k) {
            W_bar[k] += W_out_bar[k];
            if ((k == 0 && clamp_rho) || (k == 4 && clamp_P)) continue;
            sx_bar[k] += dx_off * W_out_bar[k];
            sy_bar[k] += dy_off * W_out_bar[k];
            sz_bar[k] += dz_off * W_out_bar[k];
        }

        // Time-derivative adjoint multipliers (g_k = half_dt * dW_k_dt_bar)
        const double grho = clamp_rho ? 0.0 : (half_dt * W_out_bar[0]);
        const double gux  = half_dt * W_out_bar[1];
        const double guy  = half_dt * W_out_bar[2];
        const double guz  = half_dt * W_out_bar[3];
        const double gP   = clamp_P   ? 0.0 : (half_dt * W_out_bar[4]);

        double drho_dt = -(ux * sx[0] + uy * sy[0] + uz * sz[0] + rho * div_u);
        double dux_dt  = -(ux * sx[1] + uy * sy[1] + uz * sz[1] + sx[4] * inv_rho);
        double duy_dt  = -(ux * sx[2] + uy * sy[2] + uz * sz[2] + sy[4] * inv_rho);
        double duz_dt  = -(ux * sx[3] + uy * sy[3] + uz * sz[3] + sz[4] * inv_rho);
        double dP_dt   = -(ux * sx[4] + uy * sy[4] + uz * sz[4] + cfg.gamma * P * div_u);

        // Hydro terms
        // drho_dt = -(ux*sx0 + uy*sy0 + uz*sz0 + rho*div_u)
        W_bar[1] -= grho * sx[0]; W_bar[2] -= grho * sy[0]; W_bar[3] -= grho * sz[0];
        sx_bar[0] -= grho * ux;   sy_bar[0] -= grho * uy;   sz_bar[0] -= grho * uz;
        W_bar[0] -= grho * div_u;
        double div_u_bar = -grho * rho - gP * cfg.gamma * P;

        // dux/y/z_dt hydro terms
        W_bar[1] -= gux * sx[1] + guy * sx[2] + guz * sx[3];
        W_bar[2] -= gux * sy[1] + guy * sy[2] + guz * sy[3];
        W_bar[3] -= gux * sz[1] + guy * sz[2] + guz * sz[3];
        sx_bar[1] -= gux * ux; sy_bar[1] -= gux * uy; sz_bar[1] -= gux * uz;
        sx_bar[2] -= guy * ux; sy_bar[2] -= guy * uy; sz_bar[2] -= guy * uz;
        sx_bar[3] -= guz * ux; sy_bar[3] -= guz * uy; sz_bar[3] -= guz * uz;

        sx_bar[4] -= gux * inv_rho;
        sy_bar[4] -= guy * inv_rho;
        sz_bar[4] -= guz * inv_rho;
        double inv_rho_bar = -(gux * sx[4] + guy * sy[4] + guz * sz[4]);

        // dP_dt = -(ux*sx4 + uy*sy4 + uz*sz4 + gamma*P*div_u)
        W_bar[1] -= gP * sx[4]; W_bar[2] -= gP * sy[4]; W_bar[3] -= gP * sz[4];
        sx_bar[4] -= gP * ux;   sy_bar[4] -= gP * uy;   sz_bar[4] -= gP * uz;
        W_bar[4] -= gP * cfg.gamma * div_u;

        double hdt_b = (clamp_rho ? 0.0 : (W_out_bar[0] * drho_dt))
                     + (clamp_P   ? 0.0 : (W_out_bar[4] * dP_dt));

        if (cfg.mhd) {
            const double Bx = W[5], By = W[6], Bz = W[7];
            const double gBx = half_dt * W_out_bar[5];
            const double gBy = half_dt * W_out_bar[6];
            const double gBz = half_dt * W_out_bar[7];
            const double gpsi = half_dt * W_out_bar[8];

            // Lorentz acceleration num_x = By*(sy5 - sx6) + Bz*(sz5 - sx7), etc.
            double num_x = (Bx * sx[5] + By * sy[5] + Bz * sz[5]) - (Bx * sx[5] + By * sx[6] + Bz * sx[7]);
            double num_y = (Bx * sx[6] + By * sy[6] + Bz * sz[6]) - (Bx * sy[5] + By * sy[6] + Bz * sy[7]);
            double num_z = (Bx * sx[7] + By * sy[7] + Bz * sz[7]) - (Bx * sz[5] + By * sz[6] + Bz * sz[7]);
            dux_dt += num_x * inv_rho;
            duy_dt += num_y * inv_rho;
            duz_dt += num_z * inv_rho;

            inv_rho_bar += gux * num_x + guy * num_y + guz * num_z;
            double lx = gux * inv_rho, ly = guy * inv_rho, lz = guz * inv_rho;

            // (B.grad)B terms
            W_bar[5] += lx * sx[5] + ly * sx[6] + lz * sx[7];
            W_bar[6] += lx * sy[5] + ly * sy[6] + lz * sy[7];
            W_bar[7] += lx * sz[5] + ly * sz[6] + lz * sz[7];
            sx_bar[5] += lx * Bx; sy_bar[5] += lx * By; sz_bar[5] += lx * Bz;
            sx_bar[6] += ly * Bx; sy_bar[6] += ly * By; sz_bar[6] += ly * Bz;
            sx_bar[7] += lz * Bx; sy_bar[7] += lz * By; sz_bar[7] += lz * Bz;

            // -grad(B^2/2) terms
            W_bar[5] -= lx * sx[5] + ly * sy[5] + lz * sz[5];
            W_bar[6] -= lx * sx[6] + ly * sy[6] + lz * sz[6];
            W_bar[7] -= lx * sx[7] + ly * sy[7] + lz * sz[7];
            sx_bar[5] -= lx * Bx; sx_bar[6] -= lx * By; sx_bar[7] -= lx * Bz;
            sy_bar[5] -= ly * Bx; sy_bar[6] -= ly * By; sy_bar[7] -= ly * Bz;
            sz_bar[5] -= lz * Bx; sz_bar[6] -= lz * By; sz_bar[7] -= lz * Bz;

            // Induction & Dedner psi
            double div_B = sx[5] + sy[6] + sz[7];
            double dBx_dt = -(ux * sx[5] + uy * sy[5] + uz * sz[5]) + (Bx * sx[1] + By * sy[1] + Bz * sz[1]) - Bx * div_u - sx[8];
            double dBy_dt = -(ux * sx[6] + uy * sy[6] + uz * sz[6]) + (Bx * sx[2] + By * sy[2] + Bz * sz[2]) - By * div_u - sy[8];
            double dBz_dt = -(ux * sx[7] + uy * sy[7] + uz * sz[7]) + (Bx * sx[3] + By * sy[3] + Bz * sz[3]) - Bz * div_u - sz[8];
            double dpsi_dt = -(cfg.ch_dedner * cfg.ch_dedner) * div_B - (ux * sx[8] + uy * sy[8] + uz * sz[8]);

            // -(u.grad)B
            W_bar[1] -= gBx * sx[5] + gBy * sx[6] + gBz * sx[7] + gpsi * sx[8];
            W_bar[2] -= gBx * sy[5] + gBy * sy[6] + gBz * sy[7] + gpsi * sy[8];
            W_bar[3] -= gBx * sz[5] + gBy * sz[6] + gBz * sz[7] + gpsi * sz[8];
            sx_bar[5] -= gBx * ux; sy_bar[5] -= gBx * uy; sz_bar[5] -= gBx * uz;
            sx_bar[6] -= gBy * ux; sy_bar[6] -= gBy * uy; sz_bar[6] -= gBy * uz;
            sx_bar[7] -= gBz * ux; sy_bar[7] -= gBz * uy; sz_bar[7] -= gBz * uz;
            sx_bar[8] -= gpsi * ux + gBx;
            sy_bar[8] -= gpsi * uy + gBy;
            sz_bar[8] -= gpsi * uz + gBz;

            // +(B.grad)u - B*div_u
            W_bar[5] += gBx * sx[1] + gBy * sx[2] + gBz * sx[3] - gBx * div_u;
            W_bar[6] += gBx * sy[1] + gBy * sy[2] + gBz * sy[3] - gBy * div_u;
            W_bar[7] += gBx * sz[1] + gBy * sz[2] + gBz * sz[3] - gBz * div_u;
            sx_bar[1] += gBx * Bx; sy_bar[1] += gBx * By; sz_bar[1] += gBx * Bz;
            sx_bar[2] += gBy * Bx; sy_bar[2] += gBy * By; sz_bar[2] += gBy * Bz;
            sx_bar[3] += gBz * Bx; sy_bar[3] += gBz * By; sz_bar[3] += gBz * Bz;
            div_u_bar -= gBx * Bx + gBy * By + gBz * Bz;

            // -ch^2 * div_B in dpsi_dt
            double divB_b = -gpsi * (cfg.ch_dedner * cfg.ch_dedner);
            sx_bar[5] += divB_b; sy_bar[6] += divB_b; sz_bar[7] += divB_b;

            hdt_b += W_out_bar[5] * dBx_dt + W_out_bar[6] * dBy_dt + W_out_bar[7] * dBz_dt + W_out_bar[8] * dpsi_dt;
        }

        hdt_b += W_out_bar[1] * dux_dt + W_out_bar[2] * duy_dt + W_out_bar[3] * duz_dt;
        W_bar[0] -= inv_rho_bar * inv_rho2;
        sx_bar[1] += div_u_bar; sy_bar[2] += div_u_bar; sz_bar[3] += div_u_bar;
        if (half_dt_bar) *half_dt_bar += hdt_b;
    }
};

// ============================================================================
// 3. Orthonormal Face Frame Rotation & Exact Differentiable Riemann Solvers:
//    HLL, HLLC (Hydro) and HLL_MHD, Miyoshi-Kusano 5-wave HLLD + Dedner (MHD)
//    GPU-safe compact LocalTape<512>, zero unused branch work, degeneracy-safe!
// ============================================================================
struct RiemannDiff {
    static constexpr int kMaxRiemannNodesExact  = 576;  // Audited peak = 513 nodes (~11.5 KB stack!)
    static constexpr int kMaxRiemannNodesSmooth = 1024; // Audited peak = 826 nodes (~20 KB stack)
    static constexpr int kMaxRiemannNodes = kMaxRiemannNodesExact;

    template <typename S>
    KOKKOS_INLINE_FUNCTION static void make_basis_t(const S A_vec[3], S& area, S n[3], S t1[3], S t2[3], bool use_x_axis) {
        area = d_sqrt(A_vec[0] * A_vec[0] + A_vec[1] * A_vec[1] + A_vec[2] * A_vec[2]);
        S inv_a = 1.0 / area;
        n[0] = A_vec[0] * inv_a; n[1] = A_vec[1] * inv_a; n[2] = A_vec[2] * inv_a;
        if (use_x_axis) {
            S len = d_sqrt(n[1] * n[1] + n[2] * n[2]);
            S inv = 1.0 / len;
            t1[0] = S(0.0); t1[1] = -n[2] * inv; t1[2] = n[1] * inv;
        } else {
            S len = d_sqrt(n[0] * n[0] + n[2] * n[2]);
            S inv = 1.0 / len;
            t1[0] = n[2] * inv; t1[1] = S(0.0); t1[2] = -n[0] * inv;
        }
        t2[0] = n[1] * t1[2] - n[2] * t1[1];
        t2[1] = n[2] * t1[0] - n[0] * t1[2];
        t2[2] = n[0] * t1[1] - n[1] * t1[0];
    }

    // Cancellation-free MHD fast magnetosonic speed (guaranteed disc >= 0, triple-umbilic safe!)
    template <typename S>
    KOKKOS_INLINE_FUNCTION static S fast_speed_t(S rho, S P, S Bn, S Bt1, S Bt2, double gamma, bool disc_pos) {
        S inv_rho = 1.0 / rho;
        S a2 = gamma * P * inv_rho;
        S Bt2_rho = (Bt1 * Bt1 + Bt2 * Bt2) * inv_rho;
        S B2 = (Bn * Bn) * inv_rho + Bt2_rho;
        S sum = a2 + B2;
        S diff = a2 - B2;
        S disc = diff * diff + 4.0 * a2 * Bt2_rho;
        S sdisc = disc_pos ? d_sqrt(disc) : S(0.0);
        return d_sqrt(0.5 * (sum + sdisc));
    }

    KOKKOS_INLINE_FUNCTION static uint32_t branches_face(
        const double* WL, const double* WR, const double A_vec[3], const double w_vec[3], const DiffConfig& cfg)
    {
        double area = Kokkos::sqrt(A_vec[0] * A_vec[0] + A_vec[1] * A_vec[1] + A_vec[2] * A_vec[2]);
        double n[3] = {A_vec[0] / area, A_vec[1] / area, A_vec[2] / area};
        bool use_x = (Kokkos::fabs(n[0]) < 0.9);
        uint32_t mask = use_x ? (1u << 10) : 0u;
        double t1[3], t2[3], area_d;
        make_basis_t(A_vec, area_d, n, t1, t2, use_x);

        double wn = w_vec[0] * n[0] + w_vec[1] * n[1] + w_vec[2] * n[2];
        double unL = (WL[1] * n[0] + WL[2] * n[1] + WL[3] * n[2]) - wn;
        double unR = (WR[1] * n[0] + WR[2] * n[1] + WR[3] * n[2]) - wn;

        if (!cfg.mhd) {
            double cL = Kokkos::sqrt(cfg.gamma * WL[4] / WL[0]);
            double cR = Kokkos::sqrt(cfg.gamma * WR[4] / WR[0]);
            if (unL - cL < unR - cR) mask |= (1u << 0);
            if (unL + cL > unR + cR) mask |= (1u << 1);
            double SL = (mask & 1u) ? (unL - cL) : (unR - cR);
            double SR = (mask & 2u) ? (unL + cL) : (unR + cR);
            double SM = (WR[4] - WL[4] + WL[0] * unL * (SL - unL) - WR[0] * unR * (SR - unR)) /
                        (WL[0] * (SL - unL) - WR[0] * (SR - unR));
            uint32_t reg = 0;
            if (!cfg.use_hllc) {
                reg = (0.0 <= SL) ? 0u : ((0.0 >= SR) ? 5u : 1u);
            } else if (cfg.mfm_lagrangian) {
                reg = 1u;
            } else {
                if (0.0 <= SL) reg = 0u;
                else if (0.0 <= SM) reg = 1u;
                else if (0.0 < SR) reg = 4u;
                else reg = 5u;
            }
            mask |= (reg << 2);
            return mask;
        }

        double BnL = WL[5] * n[0] + WL[6] * n[1] + WL[7] * n[2];
        double BnR = WR[5] * n[0] + WR[6] * n[1] + WR[7] * n[2];
        double Bt1L = WL[5] * t1[0] + WL[6] * t1[1] + WL[7] * t1[2];
        double Bt2L = WL[5] * t2[0] + WL[6] * t2[1] + WL[7] * t2[2];
        double Bt1R = WR[5] * t1[0] + WR[6] * t1[1] + WR[7] * t1[2];
        double Bt2R = WR[5] * t2[0] + WR[6] * t2[1] + WR[7] * t2[2];
        double Bn_m = 0.5 * (BnL + BnR) - 0.5 * (WR[8] - WL[8]) / cfg.ch_dedner;
        if (Bn_m >= 0.0) mask |= (1u << 5);

        double a2L = cfg.gamma * WL[4] / WL[0], Bt2L_r = (Bt1L * Bt1L + Bt2L * Bt2L) / WL[0];
        double B2L = (Bn_m * Bn_m) / WL[0] + Bt2L_r;
        double sumL = a2L + B2L, diffL = a2L - B2L;
        double discL = diffL * diffL + 4.0 * a2L * Bt2L_r;
        if (discL > 1e-26 * sumL * sumL) mask |= (1u << 8);

        double a2R = cfg.gamma * WR[4] / WR[0], Bt2R_r = (Bt1R * Bt1R + Bt2R * Bt2R) / WR[0];
        double B2R = (Bn_m * Bn_m) / WR[0] + Bt2R_r;
        double sumR = a2R + B2R, diffR = a2R - B2R;
        double discR = diffR * diffR + 4.0 * a2R * Bt2R_r;
        if (discR > 1e-26 * sumR * sumR) mask |= (1u << 9);

        double cfL = fast_speed_t(WL[0], WL[4], Bn_m, Bt1L, Bt2L, cfg.gamma, (mask & (1u << 8)) != 0u);
        double cfR = fast_speed_t(WR[0], WR[4], Bn_m, Bt1R, Bt2R, cfg.gamma, (mask & (1u << 9)) != 0u);

        if (unL - cfL < unR - cfR) mask |= (1u << 0);
        if (unL + cfL > unR + cfR) mask |= (1u << 1);
        double SL = (mask & 1u) ? (unL - cfL) : (unR - cfR);
        double SR = (mask & 2u) ? (unL + cfL) : (unR + cfR);

        if (!cfg.use_hlld) {
            uint32_t reg = (0.0 <= SL) ? 0u : ((0.0 >= SR) ? 5u : 1u);
            mask |= (reg << 2);
            return mask;
        }

        double ptL = WL[4] + 0.5 * (Bn_m * Bn_m + Bt1L * Bt1L + Bt2L * Bt2L);
        double ptR = WR[4] + 0.5 * (Bn_m * Bn_m + Bt1R * Bt1R + Bt2R * Bt2R);
        double denom_SM = (SR - unR) * WR[0] - (SL - unL) * WL[0];
        double SM = ((SR - unR) * WR[0] * unR - (SL - unL) * WL[0] * unL - ptR + ptL) / denom_SM;
        if (Kokkos::fabs(SL - SM) < 1e-12) mask |= (1u << 12);
        if (Kokkos::fabs(SR - SM) < 1e-12) mask |= (1u << 13);
        double rhosL = (mask & (1u << 12)) ? WL[0] : (WL[0] * (SL - unL) / (SL - SM));
        double rhosR = (mask & (1u << 13)) ? WR[0] : (WR[0] * (SR - unR) / (SR - SM));
        double denL = WL[0] * (SL - unL) * (SL - SM) - Bn_m * Bn_m;
        double denR = WR[0] * (SR - unR) * (SR - SM) - Bn_m * Bn_m;
        if (Kokkos::fabs(denL) < 1e-10 * (ptL + 1.0)) mask |= (1u << 6);
        if (Kokkos::fabs(denR) < 1e-10 * (ptR + 1.0)) mask |= (1u << 7);
        if (Kokkos::fabs(Bn_m) < 1e-12) mask |= (1u << 11);

        double absBn = Kokkos::fabs(Bn_m);
        double SsL = SM - absBn / Kokkos::sqrt(rhosL);
        double SsR = SM + absBn / Kokkos::sqrt(rhosR);
        uint32_t reg = 0u;
        if (cfg.mfm_lagrangian) {
            reg = (mask & (1u << 11)) ? 1u : 2u;
        } else {
            if (0.0 <= SL) reg = 0u;
            else if (0.0 <= SsL) reg = 1u;
            else if (0.0 <= SM) reg = 2u;
            else if (0.0 <= SsR) reg = 3u;
            else if (0.0 < SR) reg = 4u;
            else reg = 5u;
        }
        mask |= (reg << 2);
        return mask;
    }

    template <typename S>
    KOKKOS_INLINE_FUNCTION static void face_flux_t(
        const S* WL, const S* WR, const S A_vec[3], const S w_vec[3],
        uint32_t mask, const DiffConfig& cfg, S* F_out, S& Bn_face_out, S& un_face_out,
        bool need_un_face = true)
    {
        bool use_x = (mask & (1u << 10)) != 0u;
        S area, n[3], t1[3], t2[3];
        make_basis_t(A_vec, area, n, t1, t2, use_x);

        S wn  = w_vec[0] * n[0]  + w_vec[1] * n[1]  + w_vec[2] * n[2];
        S wt1 = w_vec[0] * t1[0] + w_vec[1] * t1[1] + w_vec[2] * t1[2];
        S wt2 = w_vec[0] * t2[0] + w_vec[1] * t2[1] + w_vec[2] * t2[2];

        S rhoL = WL[0], PL = WL[4];
        S unL  = (WL[1] * n[0]  + WL[2] * n[1]  + WL[3] * n[2])  - wn;
        S ut1L = (WL[1] * t1[0] + WL[2] * t1[1] + WL[3] * t1[2]) - wt1;
        S ut2L = (WL[1] * t2[0] + WL[2] * t2[1] + WL[3] * t2[2]) - wt2;

        S rhoR = WR[0], PR = WR[4];
        S unR  = (WR[1] * n[0]  + WR[2] * n[1]  + WR[3] * n[2])  - wn;
        S ut1R = (WR[1] * t1[0] + WR[2] * t1[1] + WR[3] * t1[2]) - wt1;
        S ut2R = (WR[1] * t2[0] + WR[2] * t2[1] + WR[3] * t2[2]) - wt2;

        uint32_t reg = (mask >> 2) & 7u;

        if (!cfg.mhd) {
            Bn_face_out = S(0.0);
            S cL = d_sqrt(cfg.gamma * PL / rhoL);
            S cR = d_sqrt(cfg.gamma * PR / rhoR);
            const bool smooth = (cfg.smooth_riemann_eps > 0.0) && !cfg.mfm_lagrangian;
            S SL = smooth ? d_smooth_min(unL - cL, unR - cR, cfg.smooth_riemann_eps)
                          : ((mask & 1u) ? (unL - cL) : (unR - cR));
            S SR = smooth ? d_smooth_max(unL + cL, unR + cR, cfg.smooth_riemann_eps)
                          : ((mask & 2u) ? (unL + cL) : (unR + cR));

            S EL = PL / (cfg.gamma - 1.0) + 0.5 * rhoL * (unL * unL + ut1L * ut1L + ut2L * ut2L);
            S ER = PR / (cfg.gamma - 1.0) + 0.5 * rhoR * (unR * unR + ut1R * ut1R + ut2R * ut2R);

            S F1d[5];
            S SM = (PR - PL + rhoL * unL * (SL - unL) - rhoR * unR * (SR - unR)) /
                   (rhoL * (SL - unL) - rhoR * (SR - unR));
            un_face_out = need_un_face ? (SM + wn) : S(0.0);

            if (smooth) {
                // C^inf sigmoid-blended HLL/HLLC across SL=0, SM=0, SR=0 (eliminates sonic/contact kinks!)
                S UL[5] = {rhoL, rhoL * unL, rhoL * ut1L, rhoL * ut2L, EL};
                S UR[5] = {rhoR, rhoR * unR, rhoR * ut1R, rhoR * ut2R, ER};
                S FL[5] = {rhoL * unL, rhoL * unL * unL + PL, rhoL * unL * ut1L, rhoL * unL * ut2L, (EL + PL) * unL};
                S FR[5] = {rhoR * unR, rhoR * unR * unR + PR, rhoR * unR * ut1R, rhoR * unR * ut2R, (ER + PR) * unR};
                S wL = d_sigmoid(SL, cfg.smooth_riemann_eps);      // -> 1 when SL > 0
                S wR = d_sigmoid(-SR, cfg.smooth_riemann_eps);     // -> 1 when SR < 0
                S wM = (1.0 - wL) * (1.0 - wR);
                if (!cfg.use_hllc) {
                    S inv_dS = 1.0 / (SR - SL);
                    for (int k = 0; k < 5; ++k) {
                        S Fhll = (SR * FL[k] - SL * FR[k] + SL * SR * (UR[k] - UL[k])) * inv_dS;
                        F1d[k] = wL * FL[k] + wM * Fhll + wR * FR[k];
                    }
                } else {
                    S facL = rhoL * (SL - unL) / (SL - SM);
                    S facR = rhoR * (SR - unR) / (SR - SM);
                    S UsL[5] = {facL, facL * SM, facL * ut1L, facL * ut2L,
                                facL * (EL / rhoL + (SM - unL) * (SM + PL / (rhoL * (SL - unL))))};
                    S UsR[5] = {facR, facR * SM, facR * ut1R, facR * ut2R,
                                facR * (ER / rhoR + (SM - unR) * (SM + PR / (rhoR * (SR - unR))))};
                    S sSM = d_sigmoid(SM, cfg.smooth_riemann_eps); // -> 1 when SM > 0 (picks left star)
                    for (int k = 0; k < 5; ++k) {
                        S FsL = FL[k] + SL * (UsL[k] - UL[k]);
                        S FsR = FR[k] + SR * (UsR[k] - UR[k]);
                        F1d[k] = wL * FL[k] + wM * (sSM * FsL + (1.0 - sSM) * FsR) + wR * FR[k];
                    }
                }
            } else if (!cfg.use_hllc) {
                if (reg == 0u) {
                    F1d[0] = rhoL * unL; F1d[1] = rhoL * unL * unL + PL; F1d[2] = rhoL * unL * ut1L;
                    F1d[3] = rhoL * unL * ut2L; F1d[4] = (EL + PL) * unL;
                } else if (reg == 5u) {
                    F1d[0] = rhoR * unR; F1d[1] = rhoR * unR * unR + PR; F1d[2] = rhoR * unR * ut1R;
                    F1d[3] = rhoR * unR * ut2R; F1d[4] = (ER + PR) * unR;
                } else {
                    S UL[5] = {rhoL, rhoL * unL, rhoL * ut1L, rhoL * ut2L, EL};
                    S UR[5] = {rhoR, rhoR * unR, rhoR * ut1R, rhoR * ut2R, ER};
                    S FL[5] = {rhoL * unL, rhoL * unL * unL + PL, rhoL * unL * ut1L, rhoL * unL * ut2L, (EL + PL) * unL};
                    S FR[5] = {rhoR * unR, rhoR * unR * unR + PR, rhoR * unR * ut1R, rhoR * unR * ut2R, (ER + PR) * unR};
                    S inv_dS = 1.0 / (SR - SL);
                    for (int k = 0; k < 5; ++k)
                        F1d[k] = (SR * FL[k] - SL * FR[k] + SL * SR * (UR[k] - UL[k])) * inv_dS;
                }
            } else if (cfg.mfm_lagrangian) {
                S Ps = PL + rhoL * (SL - unL) * (SM - unL);
                F1d[0] = S(0.0); F1d[1] = Ps; F1d[2] = S(0.0); F1d[3] = S(0.0); F1d[4] = Ps * SM;
            } else if (reg == 0u) {
                F1d[0] = rhoL * unL; F1d[1] = rhoL * unL * unL + PL; F1d[2] = rhoL * unL * ut1L;
                F1d[3] = rhoL * unL * ut2L; F1d[4] = (EL + PL) * unL;
            } else if (reg == 5u) {
                F1d[0] = rhoR * unR; F1d[1] = rhoR * unR * unR + PR; F1d[2] = rhoR * unR * ut1R;
                F1d[3] = rhoR * unR * ut2R; F1d[4] = (ER + PR) * unR;
            } else if (reg == 1u) {
                S UL[5] = {rhoL, rhoL * unL, rhoL * ut1L, rhoL * ut2L, EL};
                S FL[5] = {rhoL * unL, rhoL * unL * unL + PL, rhoL * unL * ut1L, rhoL * unL * ut2L, (EL + PL) * unL};
                S fac = rhoL * (SL - unL) / (SL - SM);
                S Us[5] = {fac, fac * SM, fac * ut1L, fac * ut2L,
                           fac * (EL / rhoL + (SM - unL) * (SM + PL / (rhoL * (SL - unL))))};
                for (int k = 0; k < 5; ++k) F1d[k] = FL[k] + SL * (Us[k] - UL[k]);
            } else {
                S UR[5] = {rhoR, rhoR * unR, rhoR * ut1R, rhoR * ut2R, ER};
                S FR[5] = {rhoR * unR, rhoR * unR * unR + PR, rhoR * unR * ut1R, rhoR * unR * ut2R, (ER + PR) * unR};
                S fac = rhoR * (SR - unR) / (SR - SM);
                S Us[5] = {fac, fac * SM, fac * ut1R, fac * ut2R,
                           fac * (ER / rhoR + (SM - unR) * (SM + PR / (rhoR * (SR - unR))))};
                for (int k = 0; k < 5; ++k) F1d[k] = FR[k] + SR * (Us[k] - UR[k]);
            }

            S Fpx = F1d[1] * n[0] + F1d[2] * t1[0] + F1d[3] * t2[0];
            S Fpy = F1d[1] * n[1] + F1d[2] * t1[1] + F1d[3] * t2[1];
            S Fpz = F1d[1] * n[2] + F1d[2] * t1[2] + F1d[3] * t2[2];
            S w2 = 0.5 * (w_vec[0] * w_vec[0] + w_vec[1] * w_vec[1] + w_vec[2] * w_vec[2]);

            F_out[0] = area * F1d[0];
            F_out[1] = area * (Fpx + F1d[0] * w_vec[0]);
            F_out[2] = area * (Fpy + F1d[0] * w_vec[1]);
            F_out[3] = area * (Fpz + F1d[0] * w_vec[2]);
            F_out[4] = area * (F1d[4] + w_vec[0] * Fpx + w_vec[1] * Fpy + w_vec[2] * Fpz + w2 * F1d[0]);
            return;
        }

        // ---------------- 9-var Ideal MHD + Dedner GLM ----------------
        S BnL  = WL[5] * n[0]  + WL[6] * n[1]  + WL[7] * n[2];
        S Bt1L = WL[5] * t1[0] + WL[6] * t1[1] + WL[7] * t1[2];
        S Bt2L = WL[5] * t2[0] + WL[6] * t2[1] + WL[7] * t2[2];
        S psiL = WL[8];

        S BnR  = WR[5] * n[0]  + WR[6] * n[1]  + WR[7] * n[2];
        S Bt1R = WR[5] * t1[0] + WR[6] * t1[1] + WR[7] * t1[2];
        S Bt2R = WR[5] * t2[0] + WR[6] * t2[1] + WR[7] * t2[2];
        S psiR = WR[8];

        double ch = cfg.ch_dedner;
        S Bn_m  = 0.5 * (BnL + BnR)  - (0.5 / ch) * (psiR - psiL);
        S psi_m = 0.5 * (psiL + psiR) - (0.5 * ch) * (BnR - BnL);
        Bn_face_out = Bn_m;

        S cfL = fast_speed_t(rhoL, PL, Bn_m, Bt1L, Bt2L, cfg.gamma, (mask & (1u << 8)) != 0u);
        S cfR = fast_speed_t(rhoR, PR, Bn_m, Bt1R, Bt2R, cfg.gamma, (mask & (1u << 9)) != 0u);
        const bool smooth = (cfg.smooth_riemann_eps > 0.0) && !cfg.mfm_lagrangian;
        S SL = smooth ? d_smooth_min(unL - cfL, unR - cfR, cfg.smooth_riemann_eps)
                      : ((mask & 1u) ? (unL - cfL) : (unR - cfR));
        S SR = smooth ? d_smooth_max(unL + cfL, unR + cfR, cfg.smooth_riemann_eps)
                      : ((mask & 2u) ? (unL + cfL) : (unR + cfR));

        S Bn2 = Bn_m * Bn_m;
        S B2L = Bn2 + Bt1L * Bt1L + Bt2L * Bt2L;
        S B2R = Bn2 + Bt1R * Bt1R + Bt2R * Bt2R;
        S ptL = PL + 0.5 * B2L;
        S ptR = PR + 0.5 * B2R;

        S F1d[7];
        S SM = S(0.0);
        bool need_SM = need_un_face || (cfg.use_hlld && (cfg.mfm_lagrangian || smooth || (reg != 0u && reg != 5u)));
        if (need_SM) {
            SM = ((SR - unR) * rhoR * unR - (SL - unL) * rhoL * unL - ptR + ptL) /
                 ((SR - unR) * rhoR - (SL - unL) * rhoL);
        }
        un_face_out = need_un_face ? (SM + wn) : S(0.0);

        auto eval_left = [&](S& EL_o, S& vdotBL_o, S UL_o[7], S FL_o[7]) {
            EL_o = PL / (cfg.gamma - 1.0) + 0.5 * rhoL * (unL * unL + ut1L * ut1L + ut2L * ut2L) + 0.5 * B2L;
            vdotBL_o = unL * Bn_m + ut1L * Bt1L + ut2L * Bt2L;
            UL_o[0] = rhoL; UL_o[1] = rhoL * unL; UL_o[2] = rhoL * ut1L; UL_o[3] = rhoL * ut2L;
            UL_o[4] = EL_o; UL_o[5] = Bt1L; UL_o[6] = Bt2L;
            FL_o[0] = rhoL * unL;
            FL_o[1] = rhoL * unL * unL + ptL - Bn2;
            FL_o[2] = rhoL * unL * ut1L - Bn_m * Bt1L;
            FL_o[3] = rhoL * unL * ut2L - Bn_m * Bt2L;
            FL_o[4] = (EL_o + ptL) * unL - Bn_m * vdotBL_o;
            FL_o[5] = Bt1L * unL - Bn_m * ut1L;
            FL_o[6] = Bt2L * unL - Bn_m * ut2L;
        };
        auto eval_right = [&](S& ER_o, S& vdotBR_o, S UR_o[7], S FR_o[7]) {
            ER_o = PR / (cfg.gamma - 1.0) + 0.5 * rhoR * (unR * unR + ut1R * ut1R + ut2R * ut2R) + 0.5 * B2R;
            vdotBR_o = unR * Bn_m + ut1R * Bt1R + ut2R * Bt2R;
            UR_o[0] = rhoR; UR_o[1] = rhoR * unR; UR_o[2] = rhoR * ut1R; UR_o[3] = rhoR * ut2R;
            UR_o[4] = ER_o; UR_o[5] = Bt1R; UR_o[6] = Bt2R;
            FR_o[0] = rhoR * unR;
            FR_o[1] = rhoR * unR * unR + ptR - Bn2;
            FR_o[2] = rhoR * unR * ut1R - Bn_m * Bt1R;
            FR_o[3] = rhoR * unR * ut2R - Bn_m * Bt2R;
            FR_o[4] = (ER_o + ptR) * unR - Bn_m * vdotBR_o;
            FR_o[5] = Bt1R * unR - Bn_m * ut1R;
            FR_o[6] = Bt2R * unR - Bn_m * ut2R;
        };

        if (smooth && !cfg.use_hlld) {
            // Smooth C^inf HLL_MHD solver across SL=0 and SR=0
            S EL, vBL, UL[7], FL[7], ER, vBR, UR[7], FR[7];
            eval_left(EL, vBL, UL, FL);
            eval_right(ER, vBR, UR, FR);
            S wL = d_sigmoid(SL, cfg.smooth_riemann_eps);
            S wR = d_sigmoid(-SR, cfg.smooth_riemann_eps);
            S wM = (1.0 - wL) * (1.0 - wR);
            S inv_dS = 1.0 / (SR - SL);
            for (int k = 0; k < 7; ++k) {
                S Fhll = (SR * FL[k] - SL * FR[k] + SL * SR * (UR[k] - UL[k])) * inv_dS;
                F1d[k] = wL * FL[k] + wM * Fhll + wR * FR[k];
            }
        } else if (!cfg.use_hlld) {
            if (reg == 0u) {
                S EL, vBL, UL[7]; eval_left(EL, vBL, UL, F1d);
            } else if (reg == 5u) {
                S ER, vBR, UR[7]; eval_right(ER, vBR, UR, F1d);
            } else {
                S EL, vBL, UL[7], FL[7], ER, vBR, UR[7], FR[7];
                eval_left(EL, vBL, UL, FL);
                eval_right(ER, vBR, UR, FR);
                S inv_dS = 1.0 / (SR - SL);
                for (int k = 0; k < 7; ++k)
                    F1d[k] = (SR * FL[k] - SL * FR[k] + SL * SR * (UR[k] - UL[k])) * inv_dS;
            }
        } else if (!smooth && !cfg.mfm_lagrangian && reg == 0u) {
            S EL, vBL, UL[7]; eval_left(EL, vBL, UL, F1d);
        } else if (!smooth && !cfg.mfm_lagrangian && reg == 5u) {
            S ER, vBR, UR[7]; eval_right(ER, vBR, UR, F1d);
        } else {
            // Compute ONLY the star / double-star quantities needed for the active wave fan!
            S pts = ((SR - unR) * rhoR * ptL - (SL - unL) * rhoL * ptR +
                     rhoL * rhoR * (SR - unR) * (SL - unL) * (unR - unL)) /
                    ((SR - unR) * rhoR - (SL - unL) * rhoL);

            bool need_L = smooth || cfg.mfm_lagrangian || (reg == 1u) || (reg == 2u) || (reg == 3u);
            bool need_R = smooth || cfg.mfm_lagrangian || (reg == 4u) || (reg == 2u) || (reg == 3u);

            S rhosL = rhoL, ut1sL = ut1L, ut2sL = ut2L, Bt1sL = Bt1L, Bt2sL = Bt2L;
            S rhosR = rhoR, ut1sR = ut1R, ut2sR = ut2R, Bt1sR = Bt1R, Bt2sR = Bt2R;

            if (need_L) {
                rhosL = (mask & (1u << 12)) ? rhoL : (rhoL * (SL - unL) / (SL - SM));
                if (!(mask & (1u << 6))) {
                    S inv_denL = 1.0 / (rhoL * (SL - unL) * (SL - SM) - Bn2);
                    S fac_uL = Bn_m * (SM - unL) * inv_denL;
                    S fac_BL = (rhoL * (SL - unL) * (SL - unL) - Bn2) * inv_denL;
                    ut1sL = ut1L - Bt1L * fac_uL;
                    ut2sL = ut2L - Bt2L * fac_uL;
                    Bt1sL = Bt1L * fac_BL;
                    Bt2sL = Bt2L * fac_BL;
                }
            }
            if (need_R) {
                rhosR = (mask & (1u << 13)) ? rhoR : (rhoR * (SR - unR) / (SR - SM));
                if (!(mask & (1u << 7))) {
                    S inv_denR = 1.0 / (rhoR * (SR - unR) * (SR - SM) - Bn2);
                    S fac_uR = Bn_m * (SM - unR) * inv_denR;
                    S fac_BR = (rhoR * (SR - unR) * (SR - unR) - Bn2) * inv_denR;
                    ut1sR = ut1R - Bt1R * fac_uR;
                    ut2sR = ut2R - Bt2R * fac_uR;
                    Bt1sR = Bt1R * fac_BR;
                    Bt2sR = Bt2R * fac_BR;
                }
            }

            if (smooth) {
                // C^inf sigmoid-blended 5-wave HLLD across SL, SsL, SM, SsR, SR (zero sonic/Alfven/contact kinks!)
                S EL, vBL, UL[7], FL[7], ER, vBR, UR[7], FR[7];
                eval_left(EL, vBL, UL, FL);
                eval_right(ER, vBR, UR, FR);
                S vdotBsL = SM * Bn_m + ut1sL * Bt1sL + ut2sL * Bt2sL;
                S vdotBsR = SM * Bn_m + ut1sR * Bt1sR + ut2sR * Bt2sR;
                S EsL = (mask & (1u << 12)) ? EL : (((SL - unL) * EL - ptL * unL + pts * SM + Bn_m * (vBL - vdotBsL)) / (SL - SM));
                S EsR = (mask & (1u << 13)) ? ER : (((SR - unR) * ER - ptR * unR + pts * SM + Bn_m * (vBR - vdotBsR)) / (SR - SM));
                double sgn = (mask & (1u << 5)) ? 1.0 : -1.0;
                S absBn = d_abs(Bn_m, (mask & (1u << 5)) != 0u);
                S sqL = d_sqrt(rhosL), sqR = d_sqrt(rhosR);
                S inv_sq = 1.0 / (sqL + sqR);
                S ut1ss = (sqL * ut1sL + sqR * ut1sR + (Bt1sR - Bt1sL) * sgn) * inv_sq;
                S ut2ss = (sqL * ut2sL + sqR * ut2sR + (Bt2sR - Bt2sL) * sgn) * inv_sq;
                S Bt1ss = (sqL * Bt1sR + sqR * Bt1sL + sqL * sqR * (ut1sR - ut1sL) * sgn) * inv_sq;
                S Bt2ss = (sqL * Bt2sR + sqR * Bt2sL + sqL * sqR * (ut2sR - ut2sL) * sgn) * inv_sq;
                S vdotBss = SM * Bn_m + ut1ss * Bt1ss + ut2ss * Bt2ss;
                S SsL = SM - absBn / sqL;
                S SsR = SM + absBn / sqR;
                S EssL = EsL - sqL * (vdotBsL - vdotBss) * sgn;
                S EssR = EsR + sqR * (vdotBsR - vdotBss) * sgn;
                S UsL[7]  = {rhosL, rhosL * SM, rhosL * ut1sL, rhosL * ut2sL, EsL,  Bt1sL, Bt2sL};
                S UssL[7] = {rhosL, rhosL * SM, rhosL * ut1ss, rhosL * ut2ss, EssL, Bt1ss, Bt2ss};
                S UsR[7]  = {rhosR, rhosR * SM, rhosR * ut1sR, rhosR * ut2sR, EsR,  Bt1sR, Bt2sR};
                S UssR[7] = {rhosR, rhosR * SM, rhosR * ut1ss, rhosR * ut2ss, EssR, Bt1ss, Bt2ss};

                double e = cfg.smooth_riemann_eps;
                S g1 = d_sigmoid(SL, e);   // 1 if SL > 0
                S g2 = d_sigmoid(SsL, e);  // 1 if SsL > 0
                S g3 = d_sigmoid(SM, e);   // 1 if SM > 0
                S g4 = d_sigmoid(SsR, e);  // 1 if SsR > 0
                S g5 = d_sigmoid(SR, e);   // 1 if SR > 0
                // Telescoping smooth partition of unity across 6 HLLD fans:
                // F = FL + (1-g1)(FsL-FL) + (1-g2)(FssL-FsL) + (1-g3)(FssR-FssL) + (1-g4)(FsR-FssR) + (1-g5)(FR-FsR)
                for (int k = 0; k < 7; ++k) {
                    S FsL  = FL[k] + SL * (UsL[k] - UL[k]);
                    S FssL = FL[k] + SsL * UssL[k] - (SsL - SL) * UsL[k] - SL * UL[k];
                    S FssR = FR[k] + SsR * UssR[k] - (SsR - SR) * UsR[k] - SR * UR[k];
                    S FsR  = FR[k] + SR * (UsR[k] - UR[k]);
                    F1d[k] = g1 * FL[k]
                           + (g2 - g1) * FsL
                           + (g3 - g2) * FssL
                           + (g4 - g3) * FssR
                           + (g5 - g4) * FsR
                           + (1.0 - g5) * FR[k];
                }
            } else if (cfg.mfm_lagrangian) {
                S bt1_f, bt2_f, ut1_f, ut2_f;
                if (mask & (1u << 11)) {
                    bt1_f = 0.5 * (Bt1sL + Bt1sR); bt2_f = 0.5 * (Bt2sL + Bt2sR);
                    ut1_f = 0.5 * (ut1sL + ut1sR); ut2_f = 0.5 * (ut2sL + ut2sR);
                } else {
                    double sgn = (mask & (1u << 5)) ? 1.0 : -1.0;
                    S sqL = d_sqrt(rhosL), sqR = d_sqrt(rhosR);
                    S inv_sq = 1.0 / (sqL + sqR);
                    ut1_f = (sqL * ut1sL + sqR * ut1sR + (Bt1sR - Bt1sL) * sgn) * inv_sq;
                    ut2_f = (sqL * ut2sL + sqR * ut2sR + (Bt2sR - Bt2sL) * sgn) * inv_sq;
                    bt1_f = (sqL * Bt1sR + sqR * Bt1sL + sqL * sqR * (ut1sR - ut1sL) * sgn) * inv_sq;
                    bt2_f = (sqL * Bt2sR + sqR * Bt2sL + sqL * sqR * (ut2sR - ut2sL) * sgn) * inv_sq;
                }
                F1d[0] = S(0.0);
                F1d[1] = pts - Bn2;
                F1d[2] = -Bn_m * bt1_f;
                F1d[3] = -Bn_m * bt2_f;
                F1d[4] = pts * SM - Bn_m * (SM * Bn_m + ut1_f * bt1_f + ut2_f * bt2_f);
                F1d[5] = -Bn_m * ut1_f;
                F1d[6] = -Bn_m * ut2_f;
            } else if (reg == 1u) {
                S EL, vBL, UL[7], FL[7];
                eval_left(EL, vBL, UL, FL);
                S vdotBsL = SM * Bn_m + ut1sL * Bt1sL + ut2sL * Bt2sL;
                S EsL = (mask & (1u << 12)) ? EL : (((SL - unL) * EL - ptL * unL + pts * SM + Bn_m * (vBL - vdotBsL)) / (SL - SM));
                S UsL[7] = {rhosL, rhosL * SM, rhosL * ut1sL, rhosL * ut2sL, EsL, Bt1sL, Bt2sL};
                for (int k = 0; k < 7; ++k) F1d[k] = FL[k] + SL * (UsL[k] - UL[k]);
            } else if (reg == 4u) {
                S ER, vBR, UR[7], FR[7];
                eval_right(ER, vBR, UR, FR);
                S vdotBsR = SM * Bn_m + ut1sR * Bt1sR + ut2sR * Bt2sR;
                S EsR = (mask & (1u << 13)) ? ER : (((SR - unR) * ER - ptR * unR + pts * SM + Bn_m * (vBR - vdotBsR)) / (SR - SM));
                S UsR[7] = {rhosR, rhosR * SM, rhosR * ut1sR, rhosR * ut2sR, EsR, Bt1sR, Bt2sR};
                for (int k = 0; k < 7; ++k) F1d[k] = FR[k] + SR * (UsR[k] - UR[k]);
            } else {
                double sgn = (mask & (1u << 5)) ? 1.0 : -1.0;
                S absBn = d_abs(Bn_m, (mask & (1u << 5)) != 0u);
                S sqL = d_sqrt(rhosL), sqR = d_sqrt(rhosR);
                S inv_sq = 1.0 / (sqL + sqR);
                S ut1ss = (sqL * ut1sL + sqR * ut1sR + (Bt1sR - Bt1sL) * sgn) * inv_sq;
                S ut2ss = (sqL * ut2sL + sqR * ut2sR + (Bt2sR - Bt2sL) * sgn) * inv_sq;
                S Bt1ss = (sqL * Bt1sR + sqR * Bt1sL + sqL * sqR * (ut1sR - ut1sL) * sgn) * inv_sq;
                S Bt2ss = (sqL * Bt2sR + sqR * Bt2sL + sqL * sqR * (ut2sR - ut2sL) * sgn) * inv_sq;
                S vdotBss = SM * Bn_m + ut1ss * Bt1ss + ut2ss * Bt2ss;
                if (reg == 2u) {
                    S EL, vBL, UL[7], FL[7];
                    eval_left(EL, vBL, UL, FL);
                    S vdotBsL = SM * Bn_m + ut1sL * Bt1sL + ut2sL * Bt2sL;
                    S EsL = (mask & (1u << 12)) ? EL : (((SL - unL) * EL - ptL * unL + pts * SM + Bn_m * (vBL - vdotBsL)) / (SL - SM));
                    S SsL = SM - absBn / sqL;
                    S EssL = EsL - sqL * (vdotBsL - vdotBss) * sgn;
                    S UsL[7]  = {rhosL, rhosL * SM, rhosL * ut1sL, rhosL * ut2sL, EsL,  Bt1sL, Bt2sL};
                    S UssL[7] = {rhosL, rhosL * SM, rhosL * ut1ss, rhosL * ut2ss, EssL, Bt1ss, Bt2ss};
                    for (int k = 0; k < 7; ++k) F1d[k] = FL[k] + SsL * UssL[k] - (SsL - SL) * UsL[k] - SL * UL[k];
                } else {
                    S ER, vBR, UR[7], FR[7];
                    eval_right(ER, vBR, UR, FR);
                    S vdotBsR = SM * Bn_m + ut1sR * Bt1sR + ut2sR * Bt2sR;
                    S EsR = (mask & (1u << 13)) ? ER : (((SR - unR) * ER - ptR * unR + pts * SM + Bn_m * (vBR - vdotBsR)) / (SR - SM));
                    S SsR = SM + absBn / sqR;
                    S EssR = EsR + sqR * (vdotBsR - vdotBss) * sgn;
                    S UsR[7]  = {rhosR, rhosR * SM, rhosR * ut1sR, rhosR * ut2sR, EsR,  Bt1sR, Bt2sR};
                    S UssR[7] = {rhosR, rhosR * SM, rhosR * ut1ss, rhosR * ut2ss, EssR, Bt1ss, Bt2ss};
                    for (int k = 0; k < 7; ++k) F1d[k] = FR[k] + SsR * UssR[k] - (SsR - SR) * UsR[k] - SR * UR[k];
                }
            }
        }

        S FBn_1d   = psi_m - wn * Bn_m;
        S Fpsi_1d  = (ch * ch) * Bn_m - wn * psi_m;
        S FBt1_lab = F1d[5] - Bn_m * wt1;
        S FBt2_lab = F1d[6] - Bn_m * wt2;

        S Fpx = F1d[1] * n[0] + F1d[2] * t1[0] + F1d[3] * t2[0];
        S Fpy = F1d[1] * n[1] + F1d[2] * t1[1] + F1d[3] * t2[1];
        S Fpz = F1d[1] * n[2] + F1d[2] * t1[2] + F1d[3] * t2[2];

        S FBx_rot = FBn_1d * n[0] + FBt1_lab * t1[0] + FBt2_lab * t2[0];
        S FBy_rot = FBn_1d * n[1] + FBt1_lab * t1[1] + FBt2_lab * t2[1];
        S FBz_rot = FBn_1d * n[2] + FBt1_lab * t1[2] + FBt2_lab * t2[2];

        S w2 = 0.5 * (w_vec[0] * w_vec[0] + w_vec[1] * w_vec[1] + w_vec[2] * w_vec[2]);
        F_out[0] = area * F1d[0];
        F_out[1] = area * (Fpx + F1d[0] * w_vec[0]);
        F_out[2] = area * (Fpy + F1d[0] * w_vec[1]);
        F_out[3] = area * (Fpz + F1d[0] * w_vec[2]);
        F_out[4] = area * (F1d[4] + w_vec[0] * Fpx + w_vec[1] * Fpy + w_vec[2] * Fpz + w2 * F1d[0]);
        F_out[5] = area * FBx_rot;
        F_out[6] = area * FBy_rot;
        F_out[7] = area * FBz_rot;
        F_out[8] = area * Fpsi_1d;
    }

    KOKKOS_INLINE_FUNCTION static uint32_t solve(
        const double* WL, const double* WR, const double A_vec[3], const double w_vec[3],
        const DiffConfig& cfg, double* F_out, double& Bn_face, double& un_face)
    {
        uint32_t mask = branches_face(WL, WR, A_vec, w_vec, cfg);
        face_flux_t(WL, WR, A_vec, w_vec, mask, cfg, F_out, Bn_face, un_face, true);
        return mask;
    }

    KOKKOS_INLINE_FUNCTION static void solve_tangent(
        const double* WL, const double* WR, const double A_vec[3], const double w_vec[3],
        const double* dWL, const double* dWR, const double dA_vec[3], const double dw_vec[3],
        uint32_t mask, const DiffConfig& cfg,
        double* F_out, double* dF_out, double& Bn_f, double& dBn_f, double& un_f, double& dun_f)
    {
        int nv = cfg.mhd ? 9 : 5;
        Dual WLd[9], WRd[9], Ad[3], wd[3], Fd[9], Bnd, und;
        for (int k = 0; k < nv; ++k) { WLd[k] = Dual(WL[k], dWL[k]); WRd[k] = Dual(WR[k], dWR[k]); }
        for (int d = 0; d < 3; ++d) { Ad[d] = Dual(A_vec[d], dA_vec[d]); wd[d] = Dual(w_vec[d], dw_vec[d]); }
        face_flux_t(WLd, WRd, Ad, wd, mask, cfg, Fd, Bnd, und, true);
        for (int k = 0; k < nv; ++k) { F_out[k] = Fd[k].v; dF_out[k] = Fd[k].d; }
        Bn_f = Bnd.v; dBn_f = Bnd.d;
        un_f = und.v; dun_f = und.d;
    }

    template <int Cap>
    KOKKOS_INLINE_FUNCTION static int solve_adjoint_cap(
        const double* WL, const double* WR, const double A_vec[3], const double w_vec[3],
        const double* F_bar, double Bn_f_bar, double un_f_bar,
        uint32_t mask, const DiffConfig& cfg,
        double* WL_bar, double* WR_bar, double A_bar[3], double w_bar[3])
    {
        int nv = cfg.mhd ? 9 : 5;
        LocalTape<Cap> tape;
        TVar<Cap> WLt[9], WRt[9], At[3], wt[3], Ft[9], Bnt, unt;
        for (int k = 0; k < nv; ++k) {
            WLt[k] = TVar<Cap>(&tape, WL[k], true);
            WRt[k] = TVar<Cap>(&tape, WR[k], true);
        }
        for (int d = 0; d < 3; ++d) {
            At[d] = TVar<Cap>(&tape, A_vec[d], true);
            wt[d] = TVar<Cap>(&tape, w_vec[d], true);
        }
        bool need_un = (un_f_bar != 0.0);
        face_flux_t(WLt, WRt, At, wt, mask, cfg, Ft, Bnt, unt, need_un);
        int out_idx[11];
        double out_bars[11];
        for (int k = 0; k < nv; ++k) { out_idx[k] = Ft[k].idx; out_bars[k] = F_bar[k]; }
        out_idx[nv]     = Bnt.idx; out_bars[nv]     = Bn_f_bar;
        out_idx[nv + 1] = unt.idx; out_bars[nv + 1] = un_f_bar;
        double bbuf[Cap];
        tape.reverse(out_idx, out_bars, nv + 2, bbuf);
        for (int k = 0; k < nv; ++k) {
            WL_bar[k] += bbuf[WLt[k].idx];
            WR_bar[k] += bbuf[WRt[k].idx];
        }
        for (int d = 0; d < 3; ++d) {
            A_bar[d] += bbuf[At[d].idx];
            w_bar[d] += bbuf[wt[d].idx];
        }
        return tape.count;
    }

    KOKKOS_INLINE_FUNCTION static int solve_adjoint(
        const double* WL, const double* WR, const double A_vec[3], const double w_vec[3],
        const double* F_bar, double Bn_f_bar, double un_f_bar,
        uint32_t mask, const DiffConfig& cfg,
        double* WL_bar, double* WR_bar, double A_bar[3], double w_bar[3])
    {
        if (cfg.smooth_riemann_eps > 0.0 && cfg.mhd && cfg.use_hlld && !cfg.mfm_lagrangian) {
            return solve_adjoint_cap<kMaxRiemannNodesSmooth>(WL, WR, A_vec, w_vec, F_bar, Bn_f_bar, un_f_bar,
                                                             mask, cfg, WL_bar, WR_bar, A_bar, w_bar);
        }
        return solve_adjoint_cap<kMaxRiemannNodesExact>(WL, WR, A_vec, w_vec, F_bar, Bn_f_bar, un_f_bar,
                                                        mask, cfg, WL_bar, WR_bar, A_bar, w_bar);
    }
};

// ============================================================================
// 4. Hopkins (2015) Meshless Kernel Volume V_i, Shape Matrix B_i = E_i^{-1},
//    Effective Directed Face Area A_{ij}, AND Adaptive Smoothing Length h_i({x})
//    Implicit Function Theorem Adjoint — 100% ZERO-TAPE ANALYTICAL ADJOINTS!
// ============================================================================
struct MeshlessGeometryDiff {
    // Wendland-C2 normalized shape hat_w(u) = (1 - u)^4 (1 + 4u) for u in [0, 1)
    // Smooth C^2 at u = 0 AND u = 1: hat_w(1) = 0, hat_w'(1) = 0, hat_w'(0) = 0!
    KOKKOS_INLINE_FUNCTION static double wendland_norm(double h, int dim) {
        return (dim == 2) ? (7.0 / (kPi * h * h)) : (21.0 / (2.0 * kPi * h * h * h));
    }

    KOKKOS_INLINE_FUNCTION static void kernel_w_derivs(double r, double h, int dim, bool inside,
                                                       double& w_val, double& dw_dr, double& dw_dh) {
        if (!inside || r >= h) { w_val = 0.0; dw_dr = 0.0; dw_dh = 0.0; return; }
        double inv_h = 1.0 / h;
        double norm = wendland_norm(h, dim);
        double u = r * inv_h;
        double om = 1.0 - u;
        double om2 = om * om;
        double om3 = om2 * om;
        double f = (om2 * om2) * (1.0 + 4.0 * u);
        double df_du = -20.0 * u * om3;
        w_val = norm * f;
        dw_dr = norm * df_du * inv_h;
        dw_dh = (-static_cast<double>(dim) * inv_h) * w_val - norm * df_du * (u * inv_h);
    }

    template <typename S>
    KOKKOS_INLINE_FUNCTION static S kernel_w_t(S r, S h, int dim, bool inside) {
        if (!inside) return S(0.0);
        S inv_h = 1.0 / h;
        S norm = (dim == 2) ? (7.0 / (kPi * h * h)) : (21.0 / (2.0 * kPi * h * h * h));
        S u = r * inv_h;
        S om = 1.0 - u;
        S om2 = om * om;
        return norm * (om2 * om2) * (1.0 + 4.0 * u);
    }

    // Solve implicit adaptive smoothing length h_i({x}):
    //   G(h_i, {r_m}) = sum_m hat_w(r_m / h_i) - N_target = 0  (includes self-term hat_w(0) = 1)
    // Newton-Raphson with smooth C^2 Wendland-C2 kernel.
    KOKKOS_INLINE_FUNCTION static double solve_adaptive_h(
        int M, const double (*dx)[3], int dim, double N_target, double h_init, int max_iter = 30)
    {
        double h = h_init;
        for (int it = 0; it < max_iter; ++it) {
            double f_sum = 1.0; // self term hat_w(0) = 1
            double df_dh = 0.0;
            for (int m = 0; m < M; ++m) {
                double r2 = dx[m][0] * dx[m][0] + dx[m][1] * dx[m][1] + ((dim == 3) ? (dx[m][2] * dx[m][2]) : 0.0);
                double r = Kokkos::sqrt(r2 + 1e-30);
                double u = r / h;
                if (u >= 1.0) continue;
                double om = 1.0 - u;
                double om2 = om * om;
                f_sum += (om2 * om2) * (1.0 + 4.0 * u);
                double dhat_du = -20.0 * u * om2 * om;
                df_dh += dhat_du * (-u / h); // > 0 since dhat_du < 0
            }
            double res = f_sum - N_target;
            if (Kokkos::fabs(res) < 1e-13 * N_target) break;
            if (Kokkos::fabs(df_dh) < 1e-18) { h *= (res < 0.0 ? 1.25 : 0.8); continue; }
            double dh = -res / df_dh;
            if (dh < -0.4 * h) dh = -0.4 * h;
            if (dh >  0.5 * h) dh =  0.5 * h;
            h += dh;
        }
        return h;
    }

    // Implicit Function Theorem tangent for adaptive h_i({x}) (NO Newton unrolling!):
    //   dh_i = [sum_m hat_w'(u_m) dr_m] / [sum_m hat_w'(u_m) u_m]
    KOKKOS_INLINE_FUNCTION static double adaptive_h_tangent(
        int M, const double (*dx)[3], const double (*ddx)[3], int dim, double h)
    {
        double num = 0.0, den = 0.0;
        for (int m = 0; m < M; ++m) {
            double r2 = dx[m][0] * dx[m][0] + dx[m][1] * dx[m][1] + ((dim == 3) ? (dx[m][2] * dx[m][2]) : 0.0);
            double r = Kokkos::sqrt(r2 + 1e-30);
            double u = r / h;
            if (u >= 1.0) continue;
            double om = 1.0 - u;
            double dhat_du = -20.0 * u * om * om * om;
            double dr = (dx[m][0] * ddx[m][0] + dx[m][1] * ddx[m][1] + ((dim == 3) ? (dx[m][2] * ddx[m][2]) : 0.0)) / r;
            num += dhat_du * dr;
            den += dhat_du * u;
        }
        return (Kokkos::fabs(den) > 1e-30) ? (num / den) : 0.0;
    }

    // Implicit Function Theorem reverse-mode adjoint from h_bar to dx_bar[m] (NO Newton unrolling!):
    KOKKOS_INLINE_FUNCTION static void adaptive_h_adjoint(
        int M, const double (*dx)[3], int dim, double h, double h_bar, double (*dx_bar)[3])
    {
        if (h_bar == 0.0) return;
        double den = 0.0;
        for (int m = 0; m < M; ++m) {
            double r2 = dx[m][0] * dx[m][0] + dx[m][1] * dx[m][1] + ((dim == 3) ? (dx[m][2] * dx[m][2]) : 0.0);
            double r = Kokkos::sqrt(r2 + 1e-30);
            double u = r / h;
            if (u >= 1.0) continue;
            double om = 1.0 - u;
            den += (-20.0 * u * om * om * om) * u;
        }
        if (Kokkos::fabs(den) <= 1e-30) return;
        double scale = h_bar / den;
        for (int m = 0; m < M; ++m) {
            double r2 = dx[m][0] * dx[m][0] + dx[m][1] * dx[m][1] + ((dim == 3) ? (dx[m][2] * dx[m][2]) : 0.0);
            double r = Kokkos::sqrt(r2 + 1e-30);
            double u = r / h;
            if (u >= 1.0) continue;
            double om = 1.0 - u;
            double dhat_du = -20.0 * u * om * om * om;
            double fac = scale * dhat_du / r;
            for (int d = 0; d < dim; ++d) dx_bar[m][d] += fac * dx[m][d];
        }
    }

    template <typename S>
    KOKKOS_INLINE_FUNCTION static void cell_volume_and_matrix_t(
        int M, const S (*dx)[3], const uint8_t* in_mask, S h_i, int dim,
        S& V_i, S B_i[3][3])
    {
        S wsum = kernel_w_t(S(0.0), h_i, dim, true);
        S E[3][3];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) E[a][b] = S(0.0);
        S reg = 1e-10 * h_i * h_i;
        for (int a = 0; a < dim; ++a) E[a][a] = reg;

        for (int m = 0; m < M; ++m) {
            if (!in_mask[m]) continue;
            S r2 = dx[m][0] * dx[m][0] + dx[m][1] * dx[m][1] + ((dim == 3) ? (dx[m][2] * dx[m][2]) : S(0.0));
            S r = d_sqrt(r2 + 1e-30);
            S w = kernel_w_t(r, h_i, dim, true);
            wsum = wsum + w;
            for (int a = 0; a < dim; ++a)
                for (int b = 0; b < dim; ++b)
                    E[a][b] = E[a][b] + w * dx[m][a] * dx[m][b];
        }
        V_i = 1.0 / wsum;
        for (int a = 0; a < dim; ++a)
            for (int b = 0; b < dim; ++b)
                E[a][b] = E[a][b] * V_i;

        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) B_i[a][b] = S(0.0);

        if (dim == 2) {
            S det = E[0][0] * E[1][1] - E[0][1] * E[1][0];
            S inv_det = 1.0 / det;
            B_i[0][0] =  E[1][1] * inv_det;
            B_i[0][1] = -E[0][1] * inv_det;
            B_i[1][0] = -E[1][0] * inv_det;
            B_i[1][1] =  E[0][0] * inv_det;
            B_i[2][2] = S(1.0);
        } else {
            S c00 = E[1][1] * E[2][2] - E[1][2] * E[2][1];
            S c01 = E[1][2] * E[2][0] - E[1][0] * E[2][2];
            S c02 = E[1][0] * E[2][1] - E[1][1] * E[2][0];
            S c11 = E[0][0] * E[2][2] - E[0][2] * E[2][0];
            S c12 = E[0][2] * E[1][0] - E[0][0] * E[1][2];
            S c22 = E[0][0] * E[1][1] - E[0][1] * E[1][0];
            S det = E[0][0] * c00 + E[0][1] * c01 + E[0][2] * c02;
            S inv_det = 1.0 / det;
            B_i[0][0] = c00 * inv_det; B_i[0][1] = c01 * inv_det; B_i[0][2] = c02 * inv_det;
            B_i[1][0] = c01 * inv_det; B_i[1][1] = c11 * inv_det; B_i[1][2] = c12 * inv_det;
            B_i[2][0] = c02 * inv_det; B_i[2][1] = c12 * inv_det; B_i[2][2] = c22 * inv_det;
        }
    }

    KOKKOS_INLINE_FUNCTION static void cell_volume_and_matrix(
        int M, const double (*dx)[3], const uint8_t* in_mask, double h_i, int dim,
        double& V_i, double B_i[3][3])
    {
        cell_volume_and_matrix_t(M, dx, in_mask, h_i, dim, V_i, B_i);
    }

    // Zero-stack-limit tangent supporting arbitrary M and optional dh_i != 0!
    KOKKOS_INLINE_FUNCTION static void cell_volume_and_matrix_tangent(
        int M, const double (*dx)[3], const double (*ddx)[3], const uint8_t* in_mask,
        double h_i, double dh_i, int dim,
        double& V_i, double& dV_i, double B_i[3][3], double dB_i[3][3])
    {
        double w0 = wendland_norm(h_i, dim);
        double dw0_dh = (-static_cast<double>(dim) / h_i) * w0;
        double wsum = w0, dwsum = dw0_dh * dh_i;
        double E_raw[3][3] = {}, dE_raw[3][3] = {};
        for (int a = 0; a < dim; ++a) {
            E_raw[a][a]  = 1e-10 * h_i * h_i;
            dE_raw[a][a] = 2e-10 * h_i * dh_i;
        }
        for (int m = 0; m < M; ++m) {
            if (!in_mask[m]) continue;
            double r2 = dx[m][0] * dx[m][0] + dx[m][1] * dx[m][1] + ((dim == 3) ? (dx[m][2] * dx[m][2]) : 0.0);
            double r = Kokkos::sqrt(r2 + 1e-30);
            double dr = (dx[m][0] * ddx[m][0] + dx[m][1] * ddx[m][1] + ((dim == 3) ? (dx[m][2] * ddx[m][2]) : 0.0)) / r;
            double w, dw_dr, dw_dh;
            kernel_w_derivs(r, h_i, dim, true, w, dw_dr, dw_dh);
            double dw = dw_dr * dr + dw_dh * dh_i;
            wsum += w; dwsum += dw;
            for (int a = 0; a < dim; ++a)
                for (int b = 0; b < dim; ++b) {
                    E_raw[a][b]  += w * dx[m][a] * dx[m][b];
                    dE_raw[a][b] += dw * dx[m][a] * dx[m][b] + w * (ddx[m][a] * dx[m][b] + dx[m][a] * ddx[m][b]);
                }
        }
        V_i  = 1.0 / wsum;
        dV_i = -V_i * V_i * dwsum;
        double E[3][3] = {}, dE[3][3] = {};
        for (int a = 0; a < dim; ++a)
            for (int b = 0; b < dim; ++b) {
                E[a][b]  = E_raw[a][b] * V_i;
                dE[a][b] = dE_raw[a][b] * V_i + E_raw[a][b] * dV_i;
            }
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) { B_i[a][b] = 0.0; dB_i[a][b] = 0.0; }
        if (dim == 2) {
            double inv_det = 1.0 / (E[0][0] * E[1][1] - E[0][1] * E[1][0]);
            B_i[0][0] =  E[1][1] * inv_det; B_i[0][1] = -E[0][1] * inv_det;
            B_i[1][0] = -E[1][0] * inv_det; B_i[1][1] =  E[0][0] * inv_det;
            B_i[2][2] = 1.0;
        } else {
            double c00 = E[1][1] * E[2][2] - E[1][2] * E[2][1];
            double c01 = E[1][2] * E[2][0] - E[1][0] * E[2][2];
            double c02 = E[1][0] * E[2][1] - E[1][1] * E[2][0];
            double c11 = E[0][0] * E[2][2] - E[0][2] * E[2][0];
            double c12 = E[0][2] * E[1][0] - E[0][0] * E[1][2];
            double c22 = E[0][0] * E[1][1] - E[0][1] * E[1][0];
            double inv_det = 1.0 / (E[0][0] * c00 + E[0][1] * c01 + E[0][2] * c02);
            B_i[0][0] = c00 * inv_det; B_i[0][1] = c01 * inv_det; B_i[0][2] = c02 * inv_det;
            B_i[1][0] = c01 * inv_det; B_i[1][1] = c11 * inv_det; B_i[1][2] = c12 * inv_det;
            B_i[2][0] = c02 * inv_det; B_i[2][1] = c12 * inv_det; B_i[2][2] = c22 * inv_det;
        }
        // Exact matrix inverse differential: dB = -B * dE * B
        for (int a = 0; a < dim; ++a)
            for (int b = 0; b < dim; ++b) {
                double s = 0.0;
                for (int p = 0; p < dim; ++p)
                    for (int q = 0; q < dim; ++q)
                        s -= B_i[a][p] * dE[p][q] * B_i[q][b];
                dB_i[a][b] = s;
            }
    }

    KOKKOS_INLINE_FUNCTION static void cell_volume_and_matrix_tangent(
        int M, const double (*dx)[3], const double (*ddx)[3], const uint8_t* in_mask, double h_i, int dim,
        double& V_i, double& dV_i, double B_i[3][3], double dB_i[3][3])
    {
        cell_volume_and_matrix_tangent(M, dx, ddx, in_mask, h_i, 0.0, dim, V_i, dV_i, B_i, dB_i);
    }

    // Exact ZERO-TAPE analytical reverse-mode adjoint (supports arbitrary M & optional h_bar!)
    KOKKOS_INLINE_FUNCTION static void cell_volume_and_matrix_adjoint(
        int M, const double (*dx)[3], const uint8_t* in_mask, double h_i, int dim,
        double V_bar, const double B_bar[3][3], double (*dx_bar)[3], double* h_bar = nullptr)
    {
        double w0 = wendland_norm(h_i, dim);
        double wsum = w0;
        double E_raw[3][3] = {};
        for (int a = 0; a < dim; ++a) E_raw[a][a] = 1e-10 * h_i * h_i;
        for (int m = 0; m < M; ++m) {
            if (!in_mask[m]) continue;
            double r2 = dx[m][0] * dx[m][0] + dx[m][1] * dx[m][1] + ((dim == 3) ? (dx[m][2] * dx[m][2]) : 0.0);
            double r = Kokkos::sqrt(r2 + 1e-30);
            double w, dw_dr, dw_dh;
            kernel_w_derivs(r, h_i, dim, true, w, dw_dr, dw_dh);
            wsum += w;
            for (int a = 0; a < dim; ++a)
                for (int b = 0; b < dim; ++b)
                    E_raw[a][b] += w * dx[m][a] * dx[m][b];
        }
        double V_i = 1.0 / wsum;
        double E[3][3] = {}, B[3][3] = {};
        for (int a = 0; a < dim; ++a)
            for (int b = 0; b < dim; ++b) E[a][b] = E_raw[a][b] * V_i;
        if (dim == 2) {
            double inv_det = 1.0 / (E[0][0] * E[1][1] - E[0][1] * E[1][0]);
            B[0][0] =  E[1][1] * inv_det; B[0][1] = -E[0][1] * inv_det;
            B[1][0] = -E[1][0] * inv_det; B[1][1] =  E[0][0] * inv_det;
        } else {
            double c00 = E[1][1] * E[2][2] - E[1][2] * E[2][1];
            double c01 = E[1][2] * E[2][0] - E[1][0] * E[2][2];
            double c02 = E[1][0] * E[2][1] - E[1][1] * E[2][0];
            double c11 = E[0][0] * E[2][2] - E[0][2] * E[2][0];
            double c12 = E[0][2] * E[1][0] - E[0][0] * E[1][2];
            double c22 = E[0][0] * E[1][1] - E[0][1] * E[1][0];
            double inv_det = 1.0 / (E[0][0] * c00 + E[0][1] * c01 + E[0][2] * c02);
            B[0][0] = c00 * inv_det; B[0][1] = c01 * inv_det; B[0][2] = c02 * inv_det;
            B[1][0] = c01 * inv_det; B[1][1] = c11 * inv_det; B[1][2] = c12 * inv_det;
            B[2][0] = c02 * inv_det; B[2][1] = c12 * inv_det; B[2][2] = c22 * inv_det;
        }

        // Adjoint of B = E^{-1}: E_bar = -B^T * B_bar * B^T (B is symmetric -> -B * B_bar * B)
        double E_bar[3][3] = {};
        for (int p = 0; p < dim; ++p)
            for (int q = 0; q < dim; ++q) {
                double s = 0.0;
                for (int a = 0; a < dim; ++a)
                    for (int b = 0; b < dim; ++b)
                        s -= B[a][p] * B_bar[a][b] * B[q][b];
                E_bar[p][q] = s;
            }

        // E = E_raw * V_i
        double V_b_tot = V_bar;
        double E_raw_bar[3][3] = {};
        for (int a = 0; a < dim; ++a)
            for (int b = 0; b < dim; ++b) {
                V_b_tot += E_bar[a][b] * E_raw[a][b];
                E_raw_bar[a][b] = E_bar[a][b] * V_i;
            }
        double wsum_bar = -V_b_tot * V_i * V_i;

        double hb = wsum_bar * (-static_cast<double>(dim) / h_i) * w0;
        for (int a = 0; a < dim; ++a) hb += E_raw_bar[a][a] * (2e-10 * h_i);

        for (int m = 0; m < M; ++m) {
            if (!in_mask[m]) continue;
            double r2 = dx[m][0] * dx[m][0] + dx[m][1] * dx[m][1] + ((dim == 3) ? (dx[m][2] * dx[m][2]) : 0.0);
            double r = Kokkos::sqrt(r2 + 1e-30);
            double w, dw_dr, dw_dh;
            kernel_w_derivs(r, h_i, dim, true, w, dw_dr, dw_dh);

            double w_bar = wsum_bar;
            for (int a = 0; a < dim; ++a)
                for (int b = 0; b < dim; ++b) {
                    w_bar += E_raw_bar[a][b] * dx[m][a] * dx[m][b];
                    dx_bar[m][a] += w * (E_raw_bar[a][b] + E_raw_bar[b][a]) * dx[m][b];
                }
            double r_bar = w_bar * dw_dr;
            hb += w_bar * dw_dh;
            double fac = r_bar / r;
            for (int d = 0; d < dim; ++d) dx_bar[m][d] += fac * dx[m][d];
        }
        if (h_bar) *h_bar += hb;
    }

    template <typename S>
    KOKKOS_INLINE_FUNCTION static void effective_face_area_t(
        const S dx_ij[3], S V_i, const S B_i[3][3], S h_i,
        S V_j, const S B_j[3][3], S h_j, int dim, bool in_i, bool in_j, S A_ij[3])
    {
        S r2 = dx_ij[0] * dx_ij[0] + dx_ij[1] * dx_ij[1] + ((dim == 3) ? (dx_ij[2] * dx_ij[2]) : S(0.0));
        S r = d_sqrt(r2 + 1e-30);
        S wi = kernel_w_t(r, h_i, dim, in_i);
        S wj = kernel_w_t(r, h_j, dim, in_j);
        S Vi2_wi = V_i * V_i * wi;
        S Vj2_wj = V_j * V_j * wj;
        for (int a = 0; a < 3; ++a) {
            if (a >= dim) { A_ij[a] = S(0.0); continue; }
            S bi_dx = S(0.0), bj_dx = S(0.0);
            for (int b = 0; b < dim; ++b) {
                bi_dx = bi_dx + B_i[a][b] * dx_ij[b];
                bj_dx = bj_dx + B_j[a][b] * dx_ij[b];
            }
            A_ij[a] = Vi2_wi * bi_dx + Vj2_wj * bj_dx;
        }
    }

    KOKKOS_INLINE_FUNCTION static void effective_face_area(
        const double dx_ij[3], double V_i, const double B_i[3][3], double h_i,
        double V_j, const double B_j[3][3], double h_j, int dim, bool in_i, bool in_j, double A_ij[3])
    {
        effective_face_area_t(dx_ij, V_i, B_i, h_i, V_j, B_j, h_j, dim, in_i, in_j, A_ij);
    }

    KOKKOS_INLINE_FUNCTION static void effective_face_area_tangent(
        const double dx_ij[3], const double ddx_ij[3],
        double V_i, double dV_i, const double B_i[3][3], const double dB_i[3][3], double h_i, double dh_i,
        double V_j, double dV_j, const double B_j[3][3], const double dB_j[3][3], double h_j, double dh_j,
        int dim, bool in_i, bool in_j, double A_ij[3], double dA_ij[3])
    {
        Dual dxd[3], Vid(V_i, dV_i), Vjd(V_j, dV_j), Bid[3][3], Bjd[3][3], Ad[3];
        for (int d = 0; d < 3; ++d) dxd[d] = Dual(dx_ij[d], ddx_ij[d]);
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                Bid[a][b] = Dual(B_i[a][b], dB_i[a][b]);
                Bjd[a][b] = Dual(B_j[a][b], dB_j[a][b]);
            }
        effective_face_area_t(dxd, Vid, Bid, Dual(h_i, dh_i), Vjd, Bjd, Dual(h_j, dh_j), dim, in_i, in_j, Ad);
        for (int d = 0; d < 3; ++d) { A_ij[d] = Ad[d].v; dA_ij[d] = Ad[d].d; }
    }

    KOKKOS_INLINE_FUNCTION static void effective_face_area_tangent(
        const double dx_ij[3], const double ddx_ij[3],
        double V_i, double dV_i, const double B_i[3][3], const double dB_i[3][3], double h_i,
        double V_j, double dV_j, const double B_j[3][3], const double dB_j[3][3], double h_j,
        int dim, bool in_i, bool in_j, double A_ij[3], double dA_ij[3])
    {
        effective_face_area_tangent(dx_ij, ddx_ij, V_i, dV_i, B_i, dB_i, h_i, 0.0,
                                    V_j, dV_j, B_j, dB_j, h_j, 0.0, dim, in_i, in_j, A_ij, dA_ij);
    }

    // Exact ZERO-TAPE analytical reverse-mode adjoint (also accumulates optional hi_bar, hj_bar!)
    KOKKOS_INLINE_FUNCTION static void effective_face_area_adjoint(
        const double dx_ij[3], double V_i, const double B_i[3][3], double h_i,
        double V_j, const double B_j[3][3], double h_j, int dim, bool in_i, bool in_j,
        const double A_bar[3], double dx_bar[3], double& Vi_bar, double Bi_bar[3][3],
        double& Vj_bar, double Bj_bar[3][3], double* hi_bar = nullptr, double* hj_bar = nullptr)
    {
        double r2 = dx_ij[0] * dx_ij[0] + dx_ij[1] * dx_ij[1] + ((dim == 3) ? (dx_ij[2] * dx_ij[2]) : 0.0);
        double r = Kokkos::sqrt(r2 + 1e-30);
        double wi, dwi_dr, dwi_dh, wj, dwj_dr, dwj_dh;
        kernel_w_derivs(r, h_i, dim, in_i, wi, dwi_dr, dwi_dh);
        kernel_w_derivs(r, h_j, dim, in_j, wj, dwj_dr, dwj_dh);

        double bi_dx[3] = {}, bj_dx[3] = {};
        for (int a = 0; a < dim; ++a)
            for (int b = 0; b < dim; ++b) {
                bi_dx[a] += B_i[a][b] * dx_ij[b];
                bj_dx[a] += B_j[a][b] * dx_ij[b];
            }

        double dot_i = 0.0, dot_j = 0.0;
        for (int a = 0; a < dim; ++a) {
            dot_i += A_bar[a] * bi_dx[a];
            dot_j += A_bar[a] * bj_dx[a];
        }
        double Vi2 = V_i * V_i, Vj2 = V_j * V_j;
        double ci = Vi2 * wi, cj = Vj2 * wj;

        Vi_bar += 2.0 * V_i * wi * dot_i;
        Vj_bar += 2.0 * V_j * wj * dot_j;
        double wi_bar = Vi2 * dot_i;
        double wj_bar = Vj2 * dot_j;
        double r_bar = wi_bar * dwi_dr + wj_bar * dwj_dr;
        if (hi_bar) *hi_bar += wi_bar * dwi_dh;
        if (hj_bar) *hj_bar += wj_bar * dwj_dh;

        double fac = r_bar / r;
        for (int d = 0; d < dim; ++d) dx_bar[d] += fac * dx_ij[d];
        for (int a = 0; a < dim; ++a)
            for (int b = 0; b < dim; ++b) {
                Bi_bar[a][b] += ci * A_bar[a] * dx_ij[b];
                Bj_bar[a][b] += cj * A_bar[a] * dx_ij[b];
                dx_bar[b]    += (ci * B_i[a][b] + cj * B_j[a][b]) * A_bar[a];
            }
    }
};

// ============================================================================
// 5. Differentiable Self-Gravity (GravityDiff):
//    (a) Periodic 2D/3D Exact Discrete Spectral Poisson Solver + Self-Adjoint
//        Implicit Adjoint (NO solver unrolling!) + Exact KDK Gravity Kick
//    (b) Softened Pairwise N-Body Particle/Star/Sink Gravity + Symmetric Tidal Hessian
// ============================================================================
struct CartesianGridSpec {
    int nx = 1;
    int ny = 1;
    int nz = 1;
    double Lx = 1.0;
    double Ly = 1.0;
    double Lz = 1.0;

    KOKKOS_INLINE_FUNCTION int ncells() const { return nx * ny * nz; }
    KOKKOS_INLINE_FUNCTION double dx() const { return Lx / nx; }
    KOKKOS_INLINE_FUNCTION double dy() const { return Ly / ny; }
    KOKKOS_INLINE_FUNCTION double dz() const { return (nz > 1) ? (Lz / nz) : 1.0; }
    KOKKOS_INLINE_FUNCTION double cell_vol(int dim) const {
        return (dim == 3 && nz > 1) ? (dx() * dy() * dz()) : (dx() * dy());
    }
    KOKKOS_INLINE_FUNCTION int idx(int i, int j, int k) const {
        int ii = (i % nx + nx) % nx;
        int jj = (j % ny + ny) % ny;
        int kk = (k % nz + nz) % nz;
        return (kk * ny + jj) * nx + ii;
    }
    KOKKOS_INLINE_FUNCTION void coords(int c, int& i, int& j, int& k) const {
        i = c % nx;
        int t = c / nx;
        j = t % ny;
        k = t / ny;
    }
};

struct GravityDiff {
    // 1D complex FFT (Cooley-Tukey radix-2 when N is power-of-2; exact DFT for arbitrary N)
    static void fft1d(std::vector<double>& re, std::vector<double>& im, int N, bool inverse) {
        if (N <= 1) return;
        bool pow2 = ((N & (N - 1)) == 0);
        if (pow2) {
            for (int i = 1, j = 0; i < N; ++i) {
                int bit = N >> 1;
                for (; j & bit; bit >>= 1) j ^= bit;
                j ^= bit;
                if (i < j) {
                    std::swap(re[i], re[j]);
                    std::swap(im[i], im[j]);
                }
            }
            for (int len = 2; len <= N; len <<= 1) {
                double ang = (inverse ? 2.0 : -2.0) * kPi / len;
                double wlen_r = std::cos(ang), wlen_i = std::sin(ang);
                for (int i = 0; i < N; i += len) {
                    double wr = 1.0, wi = 0.0;
                    int half = len >> 1;
                    for (int j = 0; j < half; ++j) {
                        double ur = re[i + j], ui = im[i + j];
                        double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                        double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                        re[i + j] = ur + vr; im[i + j] = ui + vi;
                        re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                        double nwr = wr * wlen_r - wi * wlen_i;
                        wi = wr * wlen_i + wi * wlen_r;
                        wr = nwr;
                    }
                }
            }
        } else {
            std::vector<double> ore(N, 0.0), oim(N, 0.0);
            double sgn = inverse ? 2.0 : -2.0;
            for (int k = 0; k < N; ++k) {
                double sr = 0.0, si = 0.0;
                for (int n = 0; n < N; ++n) {
                    double ang = sgn * kPi * k * n / N;
                    double c = std::cos(ang), s = std::sin(ang);
                    sr += re[n] * c - im[n] * s;
                    si += re[n] * s + im[n] * c;
                }
                ore[k] = sr; oim[k] = si;
            }
            for (int k = 0; k < N; ++k) { re[k] = ore[k]; im[k] = oim[k]; }
        }
        if (inverse) {
            double invN = 1.0 / N;
            for (int i = 0; i < N; ++i) { re[i] *= invN; im[i] *= invN; }
        }
    }

    // Solve discrete periodic Poisson equation: L phi = rhs (zero-mean gauge phi_hat(0) = 0),
    // where L_hat(k) = -4 * sum_d sin^2(pi*k_d / N_d) / dx_d^2. Strictly self-adjoint: (L^+)^T = L^+!
    static void solve_periodic_poisson_host(const CartesianGridSpec& g, int dim,
                                            const std::vector<double>& rhs,
                                            std::vector<double>& phi)
    {
        const int nx = g.nx, ny = g.ny, nz = (dim == 3 && g.nz > 1) ? g.nz : 1;
        const int nc = nx * ny * nz;
        std::vector<double> re(rhs.begin(), rhs.end()), im(nc, 0.0);

        std::vector<double> br(std::max({nx, ny, nz})), bi(std::max({nx, ny, nz}));
        // Forward 3D separable FFT
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j) {
                int base = (k * ny + j) * nx;
                for (int i = 0; i < nx; ++i) { br[i] = re[base + i]; bi[i] = im[base + i]; }
                fft1d(br, bi, nx, false);
                for (int i = 0; i < nx; ++i) { re[base + i] = br[i]; im[base + i] = bi[i]; }
            }
        for (int k = 0; k < nz; ++k)
            for (int i = 0; i < nx; ++i) {
                for (int j = 0; j < ny; ++j) { int p = (k * ny + j) * nx + i; br[j] = re[p]; bi[j] = im[p]; }
                fft1d(br, bi, ny, false);
                for (int j = 0; j < ny; ++j) { int p = (k * ny + j) * nx + i; re[p] = br[j]; im[p] = bi[j]; }
            }
        if (nz > 1) {
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    for (int k = 0; k < nz; ++k) { int p = (k * ny + j) * nx + i; br[k] = re[p]; bi[k] = im[p]; }
                    fft1d(br, bi, nz, false);
                    for (int k = 0; k < nz; ++k) { int p = (k * ny + j) * nx + i; re[p] = br[k]; im[p] = bi[k]; }
                }
        }

        // Apply Moore-Penrose pseudoinverse L^+: divide by exact discrete Laplacian eigenvalue
        const double inv_dx2 = 1.0 / (g.dx() * g.dx());
        const double inv_dy2 = 1.0 / (g.dy() * g.dy());
        const double inv_dz2 = (nz > 1) ? (1.0 / (g.dz() * g.dz())) : 0.0;
        for (int k = 0; k < nz; ++k) {
            double sz = (nz > 1) ? std::sin(kPi * k / nz) : 0.0;
            double lz = -4.0 * sz * sz * inv_dz2;
            for (int j = 0; j < ny; ++j) {
                double sy = std::sin(kPi * j / ny);
                double ly = -4.0 * sy * sy * inv_dy2;
                for (int i = 0; i < nx; ++i) {
                    int p = (k * ny + j) * nx + i;
                    if (i == 0 && j == 0 && k == 0) {
                        re[p] = 0.0; im[p] = 0.0;
                        continue;
                    }
                    double sx = std::sin(kPi * i / nx);
                    double lam = -4.0 * sx * sx * inv_dx2 + ly + lz;
                    re[p] /= lam;
                    im[p] /= lam;
                }
            }
        }

        // Inverse 3D separable FFT
        if (nz > 1) {
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    for (int k = 0; k < nz; ++k) { int p = (k * ny + j) * nx + i; br[k] = re[p]; bi[k] = im[p]; }
                    fft1d(br, bi, nz, true);
                    for (int k = 0; k < nz; ++k) { int p = (k * ny + j) * nx + i; re[p] = br[k]; im[p] = bi[k]; }
                }
        }
        for (int k = 0; k < nz; ++k)
            for (int i = 0; i < nx; ++i) {
                for (int j = 0; j < ny; ++j) { int p = (k * ny + j) * nx + i; br[j] = re[p]; bi[j] = im[p]; }
                fft1d(br, bi, ny, true);
                for (int j = 0; j < ny; ++j) { int p = (k * ny + j) * nx + i; re[p] = br[j]; im[p] = bi[j]; }
            }
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j) {
                int base = (k * ny + j) * nx;
                for (int i = 0; i < nx; ++i) { br[i] = re[base + i]; bi[i] = im[base + i]; }
                fft1d(br, bi, nx, true);
                for (int i = 0; i < nx; ++i) { re[base + i] = br[i]; im[base + i] = bi[i]; }
            }
        phi.swap(re);
    }

    // Forward & tangent (linear!) periodic self-gravity: rho -> g = -grad_c(L^+(4*pi*G*rho))
    static void periodic_gravity_accel(const CartesianGridSpec& g, int dim, double G,
                                       const Kokkos::View<const double*>& rho,
                                       const Kokkos::View<double**>& g_acc)
    {
        const int nc = g.ncells();
        const int active_axes = (dim == 3 && g.nz > 1) ? 3 : 2;
        auto h_rho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rho);
        std::vector<double> rhs(nc), phi(nc);
        const double fac = 4.0 * kPi * G;
        for (int c = 0; c < nc; ++c) rhs[c] = fac * h_rho(c);
        solve_periodic_poisson_host(g, dim, rhs, phi);

        Kokkos::View<double*> phi_d("grav_phi", nc);
        auto h_phi = Kokkos::create_mirror_view(phi_d);
        for (int c = 0; c < nc; ++c) h_phi(c) = phi[c];
        Kokkos::deep_copy(phi_d, h_phi);

        const double inv2dx = 0.5 / g.dx(), inv2dy = 0.5 / g.dy();
        const double inv2dz = (active_axes == 3) ? (0.5 / g.dz()) : 0.0;
        Kokkos::parallel_for("grav_grad", nc, KOKKOS_LAMBDA(int idx) {
            int i, j, k;
            g.coords(idx, i, j, k);
            g_acc(idx, 0) = -(phi_d(g.idx(i + 1, j, k)) - phi_d(g.idx(i - 1, j, k))) * inv2dx;
            g_acc(idx, 1) = -(phi_d(g.idx(i, j + 1, k)) - phi_d(g.idx(i, j - 1, k))) * inv2dy;
            g_acc(idx, 2) = (active_axes == 3)
                ? -(phi_d(g.idx(i, j, k + 1)) - phi_d(g.idx(i, j, k - 1))) * inv2dz
                : 0.0;
        });
        Kokkos::fence();
    }

    // Exact Self-Adjoint Implicit Adjoint of periodic Poisson gravity:
    //   Solve L lambda = div_c(g_bar) (zero-mean gauge), accumulate rho_bar += 4*pi*G * lambda!
    static void periodic_gravity_adjoint(const CartesianGridSpec& g, int dim, double G,
                                         const Kokkos::View<const double**>& g_bar,
                                         const Kokkos::View<double*>& rho_bar)
    {
        const int nc = g.ncells();
        const int active_axes = (dim == 3 && g.nz > 1) ? 3 : 2;
        const double inv2dx = 0.5 / g.dx(), inv2dy = 0.5 / g.dy();
        const double inv2dz = (active_axes == 3) ? (0.5 / g.dz()) : 0.0;

        Kokkos::View<double*> div_gb("grav_div_gb", nc);
        Kokkos::parallel_for("grav_adj_div", nc, KOKKOS_LAMBDA(int idx) {
            int i, j, k;
            g.coords(idx, i, j, k);
            double d = (g_bar(g.idx(i + 1, j, k), 0) - g_bar(g.idx(i - 1, j, k), 0)) * inv2dx
                     + (g_bar(g.idx(i, j + 1, k), 1) - g_bar(g.idx(i, j - 1, k), 1)) * inv2dy;
            if (active_axes == 3) {
                d += (g_bar(g.idx(i, j, k + 1), 2) - g_bar(g.idx(i, j, k - 1), 2)) * inv2dz;
            }
            div_gb(idx) = d;
        });
        Kokkos::fence();

        auto h_div = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), div_gb);
        std::vector<double> rhs(nc), lam(nc);
        for (int c = 0; c < nc; ++c) rhs[c] = h_div(c);
        solve_periodic_poisson_host(g, dim, rhs, lam);

        Kokkos::View<double*> lam_d("grav_lam", nc);
        auto h_lam = Kokkos::create_mirror_view(lam_d);
        const double fac = 4.0 * kPi * G;
        for (int c = 0; c < nc; ++c) h_lam(c) = fac * lam[c];
        Kokkos::deep_copy(lam_d, h_lam);

        Kokkos::parallel_for("grav_adj_accum", nc, KOKKOS_LAMBDA(int idx) {
            rho_bar(idx) += lam_d(idx);
        });
        Kokkos::fence();
    }

    // Exact KDK Gravity Half-Kick (tau = dt/2):
    //   p_new = p + tau * rho * g,  E_new = E + tau * p.g + 0.5 * tau^2 * rho * |g|^2
    static void kick_forward(const CartesianGridSpec& g, const DiffConfig& cfg, const GravityConfig& gcfg,
                             const Kokkos::View<const double**>& U_in, double tau,
                             const Kokkos::View<double**>& U_out,
                             Kokkos::View<double**>* g_acc_out = nullptr)
    {
        const int nc = g.ncells();
        const int nv = cfg.mhd ? 9 : 5;
        Kokkos::View<double*> rho("grav_rho", nc);
        Kokkos::parallel_for("grav_ext_rho", nc, KOKKOS_LAMBDA(int idx) { rho(idx) = U_in(idx, 0); });
        Kokkos::View<double**> g_acc("grav_acc", nc, 3);
        periodic_gravity_accel(g, cfg.dim, gcfg.G, rho, g_acc);
        if (g_acc_out) {
            if (static_cast<int>(g_acc_out->extent(0)) != nc) *g_acc_out = Kokkos::View<double**>("grav_acc_s", nc, 3);
            Kokkos::deep_copy(*g_acc_out, g_acc);
        }
        Kokkos::parallel_for("grav_kick_fwd", nc, KOKKOS_LAMBDA(int idx) {
            double r = U_in(idx, 0);
            double px = U_in(idx, 1), py = U_in(idx, 2), pz = U_in(idx, 3);
            double gx = g_acc(idx, 0), gy = g_acc(idx, 1), gz = g_acc(idx, 2);
            double g2 = gx * gx + gy * gy + gz * gz;
            U_out(idx, 0) = r;
            U_out(idx, 1) = px + tau * r * gx;
            U_out(idx, 2) = py + tau * r * gy;
            U_out(idx, 3) = pz + tau * r * gz;
            U_out(idx, 4) = U_in(idx, 4) + tau * (px * gx + py * gy + pz * gz) + 0.5 * tau * tau * r * g2;
            for (int v = 5; v < nv; ++v) U_out(idx, v) = U_in(idx, v);
        });
        Kokkos::fence();
    }

    static void kick_tangent(const CartesianGridSpec& g, const DiffConfig& cfg, const GravityConfig& gcfg,
                             const Kokkos::View<const double**>& U_in, const Kokkos::View<const double**>& dU_in,
                             double tau, double dtau, const Kokkos::View<double**>& dU_out)
    {
        const int nc = g.ncells();
        const int nv = cfg.mhd ? 9 : 5;
        Kokkos::View<double*> rho("gr_r", nc), drho("gr_dr", nc);
        Kokkos::parallel_for("gr_tan_r", nc, KOKKOS_LAMBDA(int idx) { rho(idx) = U_in(idx, 0); drho(idx) = dU_in(idx, 0); });
        Kokkos::View<double**> g_acc("gr_a", nc, 3), dg_acc("gr_da", nc, 3);
        periodic_gravity_accel(g, cfg.dim, gcfg.G, rho, g_acc);
        periodic_gravity_accel(g, cfg.dim, gcfg.G, drho, dg_acc);

        Kokkos::parallel_for("grav_kick_tan", nc, KOKKOS_LAMBDA(int idx) {
            double r = U_in(idx, 0), dr = dU_in(idx, 0);
            double px = U_in(idx, 1), py = U_in(idx, 2), pz = U_in(idx, 3);
            double dpx = dU_in(idx, 1), dpy = dU_in(idx, 2), dpz = dU_in(idx, 3);
            double gx = g_acc(idx, 0), gy = g_acc(idx, 1), gz = g_acc(idx, 2);
            double dgx = dg_acc(idx, 0), dgy = dg_acc(idx, 1), dgz = dg_acc(idx, 2);
            double g2 = gx * gx + gy * gy + gz * gz;
            double dg2 = 2.0 * (gx * dgx + gy * dgy + gz * dgz);
            double pdotg = px * gx + py * gy + pz * gz;
            double dpdotg = dpx * gx + px * dgx + dpy * gy + py * dgy + dpz * gz + pz * dgz;

            dU_out(idx, 0) = dr;
            dU_out(idx, 1) = dpx + (dtau * r + tau * dr) * gx + tau * r * dgx;
            dU_out(idx, 2) = dpy + (dtau * r + tau * dr) * gy + tau * r * dgy;
            dU_out(idx, 3) = dpz + (dtau * r + tau * dr) * gz + tau * r * dgz;
            dU_out(idx, 4) = dU_in(idx, 4) + dtau * pdotg + tau * dpdotg
                           + (tau * dtau * r + 0.5 * tau * tau * dr) * g2 + 0.5 * tau * tau * r * dg2;
            for (int v = 5; v < nv; ++v) dU_out(idx, v) = dU_in(idx, v);
        });
        Kokkos::fence();
    }

    static void kick_adjoint(const CartesianGridSpec& g, const DiffConfig& cfg, const GravityConfig& gcfg,
                             const Kokkos::View<const double**>& U_in, double tau,
                             const Kokkos::View<const double**>& U_out_bar,
                             const Kokkos::View<double**>& U_in_bar, double* tau_bar = nullptr)
    {
        const int nc = g.ncells();
        const int nv = cfg.mhd ? 9 : 5;
        Kokkos::View<double*> rho("gr_ar", nc);
        Kokkos::parallel_for("gr_adj_r", nc, KOKKOS_LAMBDA(int idx) { rho(idx) = U_in(idx, 0); });
        Kokkos::View<double**> g_acc("gr_aa", nc, 3), g_bar("gr_gb", nc, 3);
        periodic_gravity_accel(g, cfg.dim, gcfg.G, rho, g_acc);

        Kokkos::View<double*> rho_bar_g("gr_rbg", nc);
        double tb_sum = 0.0;
        Kokkos::parallel_reduce("grav_kick_adj", nc, KOKKOS_LAMBDA(int idx, double& l_tb) {
            double r = U_in(idx, 0);
            double px = U_in(idx, 1), py = U_in(idx, 2), pz = U_in(idx, 3);
            double gx = g_acc(idx, 0), gy = g_acc(idx, 1), gz = g_acc(idx, 2);
            double g2 = gx * gx + gy * gy + gz * gz;

            double rb = U_out_bar(idx, 0);
            double pxb = U_out_bar(idx, 1), pyb = U_out_bar(idx, 2), pzb = U_out_bar(idx, 3);
            double Eb = U_out_bar(idx, 4);

            g_bar(idx, 0) = tau * r * pxb + Eb * (tau * px + tau * tau * r * gx);
            g_bar(idx, 1) = tau * r * pyb + Eb * (tau * py + tau * tau * r * gy);
            g_bar(idx, 2) = tau * r * pzb + Eb * (tau * pz + tau * tau * r * gz);

            U_in_bar(idx, 0) = rb + tau * (pxb * gx + pyb * gy + pzb * gz) + 0.5 * tau * tau * Eb * g2;
            U_in_bar(idx, 1) = pxb + tau * Eb * gx;
            U_in_bar(idx, 2) = pyb + tau * Eb * gy;
            U_in_bar(idx, 3) = pzb + tau * Eb * gz;
            U_in_bar(idx, 4) = Eb;
            for (int v = 5; v < nv; ++v) U_in_bar(idx, v) = U_out_bar(idx, v);

            l_tb += r * (pxb * gx + pyb * gy + pzb * gz) + Eb * (px * gx + py * gy + pz * gz + tau * r * g2);
        }, tb_sum);
        Kokkos::fence();

        periodic_gravity_adjoint(g, cfg.dim, gcfg.G, g_bar, rho_bar_g);
        Kokkos::parallel_for("grav_kick_add_r", nc, KOKKOS_LAMBDA(int idx) {
            U_in_bar(idx, 0) += rho_bar_g(idx);
        });
        Kokkos::fence();
        if (tau_bar) *tau_bar += tb_sum;
    }

    // (b) Plummer-Softened Direct N-Body Particle/Star/Sink Gravity (Forward, Tangent, Exact Tidal-Hessian Adjoint)
    static void particle_forward(int N, const double* m, const double* x, double G, double eps,
                                 double* g_out, double* phi_out = nullptr)
    {
        const double eps2 = eps * eps;
        for (int i = 0; i < N; ++i) {
            double gx = 0.0, gy = 0.0, gz = 0.0, ph = 0.0;
            double xi = x[3 * i + 0], yi = x[3 * i + 1], zi = x[3 * i + 2];
            for (int j = 0; j < N; ++j) {
                if (j == i) continue;
                double rx = xi - x[3 * j + 0], ry = yi - x[3 * j + 1], rz = zi - x[3 * j + 2];
                double s2 = rx * rx + ry * ry + rz * rz + eps2;
                double inv_s = 1.0 / std::sqrt(s2);
                double inv_s3 = inv_s / s2;
                double f = -G * m[j] * inv_s3;
                gx += f * rx; gy += f * ry; gz += f * rz;
                ph -= G * m[j] * inv_s;
            }
            g_out[3 * i + 0] = gx; g_out[3 * i + 1] = gy; g_out[3 * i + 2] = gz;
            if (phi_out) phi_out[i] = ph;
        }
    }

    static void particle_tangent(int N, const double* m, const double* x,
                                 const double* dm, const double* dx, double G, double eps,
                                 double* g_out, double* dg_out,
                                 double* phi_out = nullptr, double* dphi_out = nullptr)
    {
        const double eps2 = eps * eps;
        for (int i = 0; i < N; ++i) {
            double gx = 0.0, gy = 0.0, gz = 0.0, ph = 0.0;
            double dgx = 0.0, dgy = 0.0, dgz = 0.0, dph = 0.0;
            double xi = x[3 * i + 0], yi = x[3 * i + 1], zi = x[3 * i + 2];
            double dxi = dx[3 * i + 0], dyi = dx[3 * i + 1], dzi = dx[3 * i + 2];
            for (int j = 0; j < N; ++j) {
                if (j == i) continue;
                double rx = xi - x[3 * j + 0], ry = yi - x[3 * j + 1], rz = zi - x[3 * j + 2];
                double drx = dxi - dx[3 * j + 0], dry = dyi - dx[3 * j + 1], drz = dzi - dx[3 * j + 2];
                double s2 = rx * rx + ry * ry + rz * rz + eps2;
                double inv_s = 1.0 / std::sqrt(s2);
                double inv_s3 = inv_s / s2;
                double inv_s5 = inv_s3 / s2;
                double rdotdr = rx * drx + ry * dry + rz * drz;

                double gm = G * m[j];
                gx -= gm * inv_s3 * rx; gy -= gm * inv_s3 * ry; gz -= gm * inv_s3 * rz;
                ph -= gm * inv_s;

                // Symmetric tidal tensor T_ij * dr - G * dm_j * r / s^3
                dgx += -G * dm[j] * inv_s3 * rx - gm * (inv_s3 * drx - 3.0 * inv_s5 * rdotdr * rx);
                dgy += -G * dm[j] * inv_s3 * ry - gm * (inv_s3 * dry - 3.0 * inv_s5 * rdotdr * ry);
                dgz += -G * dm[j] * inv_s3 * rz - gm * (inv_s3 * drz - 3.0 * inv_s5 * rdotdr * rz);
                dph += -G * dm[j] * inv_s + gm * inv_s3 * rdotdr;
            }
            g_out[3 * i + 0] = gx; g_out[3 * i + 1] = gy; g_out[3 * i + 2] = gz;
            dg_out[3 * i + 0] = dgx; dg_out[3 * i + 1] = dgy; dg_out[3 * i + 2] = dgz;
            if (phi_out) phi_out[i] = ph;
            if (dphi_out) dphi_out[i] = dph;
        }
    }

    static void particle_adjoint(int N, const double* m, const double* x, double G, double eps,
                                 const double* g_bar, const double* phi_bar,
                                 double* m_bar, double* x_bar)
    {
        const double eps2 = eps * eps;
        for (int i = 0; i < N; ++i) {
            double xi = x[3 * i + 0], yi = x[3 * i + 1], zi = x[3 * i + 2];
            double gbx = g_bar[3 * i + 0], gby = g_bar[3 * i + 1], gbz = g_bar[3 * i + 2];
            double pb = phi_bar ? phi_bar[i] : 0.0;
            for (int j = 0; j < N; ++j) {
                if (j == i) continue;
                double rx = xi - x[3 * j + 0], ry = yi - x[3 * j + 1], rz = zi - x[3 * j + 2];
                double s2 = rx * rx + ry * ry + rz * rz + eps2;
                double inv_s = 1.0 / std::sqrt(s2);
                double inv_s3 = inv_s / s2;
                double inv_s5 = inv_s3 / s2;
                double rdotgb = rx * gbx + ry * gby + rz * gbz;

                m_bar[j] += -G * inv_s3 * rdotgb - G * inv_s * pb;
                double gm = G * m[j];
                // Since T_ij is symmetric: x_i_bar += T_ij * g_bar_i + grad_x phi_i * phi_bar_i
                double fx = -gm * (inv_s3 * gbx - 3.0 * inv_s5 * rdotgb * rx) + gm * inv_s3 * pb * rx;
                double fy = -gm * (inv_s3 * gby - 3.0 * inv_s5 * rdotgb * ry) + gm * inv_s3 * pb * ry;
                double fz = -gm * (inv_s3 * gbz - 3.0 * inv_s5 * rdotgb * rz) + gm * inv_s3 * pb * rz;
                x_bar[3 * i + 0] += fx; x_bar[3 * i + 1] += fy; x_bar[3 * i + 2] += fz;
                x_bar[3 * j + 0] -= fx; x_bar[3 * j + 1] -= fy; x_bar[3 * j + 2] -= fz;
            }
        }
    }
};

// ============================================================================
// 6. Differentiable Stellar / CC85 Mechanical + Thermal Feedback & Smooth SF
//    Shepard-normalized Wendland-C2 kernel around sources {x_s} with EXACT
//    zero-net-momentum subtraction (sum_i V_i dp_i == 0), loading parameters
//    theta_fb = (eta_M, eta_p, eta_E, eps_ff), and exact tangent & adjoint
//    w.r.t. (U, x_i, x_s, theta_fb, tau)!
// ============================================================================
struct FeedbackDiff {
    static inline double min_img(double d, double L) {
        return d - L * std::floor(d / L + 0.5);
    }

    // Compute per-source Shepard-normalized weights w_tilde[s*N + i] and exact
    // zero-net-momentum radial vectors v_tilde[3*(s*N + i) + d] on periodic domain.
    static void compute_weights(int N, const double* x_cell, const double Lbox[3], int dim,
                                const FeedbackConfig& fcfg,
                                std::vector<double>& w_tilde, std::vector<double>& v_tilde)
    {
        const int ns = static_cast<int>(fcfg.sources.size());
        w_tilde.assign(ns * N, 0.0);
        v_tilde.assign(3 * ns * N, 0.0);
        const double h = fcfg.h_fb;
        const double r_soft2 = fcfg.r_soft * fcfg.r_soft;

        for (int s = 0; s < ns; ++s) {
            const auto& src = fcfg.sources[s];
            std::vector<double> w_raw(N, 0.0);
            std::vector<double> rhat(3 * N, 0.0);
            double wsum = 1e-30;
            for (int i = 0; i < N; ++i) {
                double dx[3] = {
                    min_img(x_cell[3 * i + 0] - src.x[0], Lbox[0]),
                    min_img(x_cell[3 * i + 1] - src.x[1], Lbox[1]),
                    (dim == 3) ? min_img(x_cell[3 * i + 2] - src.x[2], Lbox[2]) : 0.0
                };
                double r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
                double r = std::sqrt(r2 + 1e-30);
                double w = 0.0, dw_dr = 0.0, dw_dh = 0.0;
                if (r < h) MeshlessGeometryDiff::kernel_w_derivs(r, h, dim, true, w, dw_dr, dw_dh);
                w_raw[i] = w;
                wsum += w;
                double rs = std::sqrt(r2 + r_soft2);
                rhat[3 * i + 0] = dx[0] / rs;
                rhat[3 * i + 1] = dx[1] / rs;
                rhat[3 * i + 2] = (dim == 3) ? (dx[2] / rs) : 0.0;
            }
            double inv_wsum = 1.0 / wsum;
            double vbar[3] = {0.0, 0.0, 0.0};
            for (int i = 0; i < N; ++i) {
                double wt = w_raw[i] * inv_wsum;
                w_tilde[s * N + i] = wt;
                for (int d = 0; d < 3; ++d) vbar[d] += wt * rhat[3 * i + d];
            }
            for (int i = 0; i < N; ++i) {
                double wt = w_tilde[s * N + i];
                for (int d = 0; d < 3; ++d)
                    v_tilde[3 * (s * N + i) + d] = wt * (rhat[3 * i + d] - vbar[d]);
            }
        }
    }

    // General particle/cell-level forward feedback step (half-step tau = dt/2):
    //   U_in/U_out: [N * nv] intensive state, vol[i]: cell volume
    //   Updates mass, zero-net-momentum radial kick, thermal energy + kinetic work,
    //   and optional smooth in-situ Schmidt-Kennicutt thermal heating!
    static void step_forward(int N, int nv, int dim, const double Lbox[3],
                             const double* x_cell, const double* vol,
                             const FeedbackConfig& fcfg, const FeedbackParams& th,
                             const double* U_in, double tau, double* U_out)
    {
        std::vector<double> wt, vt;
        compute_weights(N, x_cell, Lbox, dim, fcfg, wt, vt);
        const int ns = static_cast<int>(fcfg.sources.size());
        const double sk_pref = std::sqrt(fcfg.G_sk) * fcfg.e_sk;

        for (int i = 0; i < N; ++i) {
            double inv_vol = 1.0 / vol[i];
            double drho = 0.0, dpx = 0.0, dpy = 0.0, dpz = 0.0, dEth = 0.0;
            for (int s = 0; s < ns; ++s) {
                double S_s = fcfg.sources[s].weight;
                double w = wt[s * N + i];
                drho += S_s * th.eta_M * w;
                dpx  += S_s * th.eta_p * vt[3 * (s * N + i) + 0];
                dpy  += S_s * th.eta_p * vt[3 * (s * N + i) + 1];
                dpz  += S_s * th.eta_p * vt[3 * (s * N + i) + 2];
                dEth += S_s * th.eta_E * w;
            }
            drho *= tau * inv_vol;
            dpx  *= tau * inv_vol;
            dpy  *= tau * inv_vol;
            dpz  *= tau * inv_vol;
            dEth *= tau * inv_vol;

            double rho0 = U_in[nv * i + 0];
            double px0  = U_in[nv * i + 1], py0 = U_in[nv * i + 2], pz0 = U_in[nv * i + 3];
            double E0   = U_in[nv * i + 4];
            double rho1 = rho0 + drho;
            double px1  = px0 + dpx, py1 = py0 + dpy, pz1 = pz0 + dpz;

            double ke0 = 0.5 * (px0 * px0 + py0 * py0 + pz0 * pz0) / rho0;
            double ke1 = 0.5 * (px1 * px1 + py1 * py1 + pz1 * pz1) / rho1;
            double dE_sk = tau * th.eps_ff * sk_pref * std::pow(rho0, 1.5) * th.eta_E;

            U_out[nv * i + 0] = rho1;
            U_out[nv * i + 1] = px1;
            U_out[nv * i + 2] = py1;
            U_out[nv * i + 3] = pz1;
            U_out[nv * i + 4] = E0 + dEth + dE_sk + (ke1 - ke0);
            for (int v = 5; v < nv; ++v) U_out[nv * i + v] = U_in[nv * i + v];
        }
    }

    // Exact tangent w.r.t. (U, x_cell, x_src, theta_fb, tau)
    static void step_tangent(int N, int nv, int dim, const double Lbox[3],
                             const double* x_cell, const double* dx_cell, const double* vol,
                             const FeedbackConfig& fcfg, const double* dx_src,
                             const FeedbackParams& th, const FeedbackParams& dth,
                             const double* U_in, const double* dU_in,
                             double tau, double dtau,
                             double* U_out, double* dU_out)
    {
        const int ns = static_cast<int>(fcfg.sources.size());
        const double h = fcfg.h_fb;
        const double r_soft2 = fcfg.r_soft * fcfg.r_soft;
        const double sk_pref = std::sqrt(fcfg.G_sk) * fcfg.e_sk;

        std::vector<Dual> wt(ns * N), vt(3 * ns * N);
        for (int s = 0; s < ns; ++s) {
            const auto& src = fcfg.sources[s];
            std::vector<Dual> w_raw(N), rhat(3 * N);
            Dual wsum(1e-30, 0.0);
            for (int i = 0; i < N; ++i) {
                Dual d[3];
                for (int a = 0; a < 3; ++a) {
                    if (a >= dim) { d[a] = Dual(0.0, 0.0); continue; }
                    double dv = min_img(x_cell[3 * i + a] - src.x[a], Lbox[a]);
                    double dd = (dx_cell ? dx_cell[3 * i + a] : 0.0) - (dx_src ? dx_src[3 * s + a] : 0.0);
                    d[a] = Dual(dv, dd);
                }
                Dual r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                Dual r = d_sqrt(r2 + 1e-30);
                bool inside = (r.v < h);
                Dual w = inside ? MeshlessGeometryDiff::kernel_w_t(r, Dual(h, 0.0), dim, true) : Dual(0.0, 0.0);
                w_raw[i] = w;
                wsum = wsum + w;
                Dual rs = d_sqrt(r2 + r_soft2);
                for (int a = 0; a < 3; ++a) rhat[3 * i + a] = (a < dim) ? (d[a] / rs) : Dual(0.0, 0.0);
            }
            Dual inv_wsum = 1.0 / wsum;
            Dual vbar[3];
            for (int i = 0; i < N; ++i) {
                wt[s * N + i] = w_raw[i] * inv_wsum;
                for (int a = 0; a < 3; ++a) vbar[a] = vbar[a] + wt[s * N + i] * rhat[3 * i + a];
            }
            for (int i = 0; i < N; ++i) {
                for (int a = 0; a < 3; ++a)
                    vt[3 * (s * N + i) + a] = wt[s * N + i] * (rhat[3 * i + a] - vbar[a]);
            }
        }

        Dual d_tau(tau, dtau);
        Dual etaM(th.eta_M, dth.eta_M), etaP(th.eta_p, dth.eta_p), etaE(th.eta_E, dth.eta_E), epsFF(th.eps_ff, dth.eps_ff);

        for (int i = 0; i < N; ++i) {
            double inv_vol = 1.0 / vol[i];
            Dual drho(0.0), dpx(0.0), dpy(0.0), dpz(0.0), dEth(0.0);
            for (int s = 0; s < ns; ++s) {
                double S_s = fcfg.sources[s].weight;
                Dual w = wt[s * N + i];
                drho = drho + S_s * etaM * w;
                dpx  = dpx  + S_s * etaP * vt[3 * (s * N + i) + 0];
                dpy  = dpy  + S_s * etaP * vt[3 * (s * N + i) + 1];
                dpz  = dpz  + S_s * etaP * vt[3 * (s * N + i) + 2];
                dEth = dEth + S_s * etaE * w;
            }
            Dual fac = d_tau * inv_vol;
            drho = drho * fac; dpx = dpx * fac; dpy = dpy * fac; dpz = dpz * fac; dEth = dEth * fac;

            Dual rho0(U_in[nv * i + 0], dU_in[nv * i + 0]);
            Dual px0(U_in[nv * i + 1], dU_in[nv * i + 1]);
            Dual py0(U_in[nv * i + 2], dU_in[nv * i + 2]);
            Dual pz0(U_in[nv * i + 3], dU_in[nv * i + 3]);
            Dual E0(U_in[nv * i + 4], dU_in[nv * i + 4]);

            Dual rho1 = rho0 + drho;
            Dual px1 = px0 + dpx, py1 = py0 + dpy, pz1 = pz0 + dpz;
            Dual ke0 = 0.5 * (px0 * px0 + py0 * py0 + pz0 * pz0) / rho0;
            Dual ke1 = 0.5 * (px1 * px1 + py1 * py1 + pz1 * pz1) / rho1;
            Dual rho32 = rho0 * d_sqrt(rho0);
            Dual dE_sk = d_tau * epsFF * sk_pref * rho32 * etaE;
            Dual E1 = E0 + dEth + dE_sk + (ke1 - ke0);

            U_out[nv * i + 0] = rho1.v; dU_out[nv * i + 0] = rho1.d;
            U_out[nv * i + 1] = px1.v;  dU_out[nv * i + 1] = px1.d;
            U_out[nv * i + 2] = py1.v;  dU_out[nv * i + 2] = py1.d;
            U_out[nv * i + 3] = pz1.v;  dU_out[nv * i + 3] = pz1.d;
            U_out[nv * i + 4] = E1.v;   dU_out[nv * i + 4] = E1.d;
            for (int v = 5; v < nv; ++v) {
                U_out[nv * i + v]  = U_in[nv * i + v];
                dU_out[nv * i + v] = dU_in[nv * i + v];
            }
        }
    }

    // Exact ZERO-TAPE analytical reverse-mode adjoint w.r.t. (U, x_cell, x_src, theta_fb, tau)!
    static void step_adjoint(int N, int nv, int dim, const double Lbox[3],
                             const double* x_cell, const double* vol,
                             const FeedbackConfig& fcfg, const FeedbackParams& th,
                             const double* U_in, double tau,
                             const double* U_out_bar,
                             double* U_in_bar,
                             double* x_cell_bar, double* x_src_bar,
                             FeedbackParams* th_bar, double* tau_bar = nullptr)
    {
        const int ns = static_cast<int>(fcfg.sources.size());
        const double h = fcfg.h_fb;
        const double r_soft2 = fcfg.r_soft * fcfg.r_soft;
        const double sk_pref = std::sqrt(fcfg.G_sk) * fcfg.e_sk;

        std::vector<double> wt, vt;
        compute_weights(N, x_cell, Lbox, dim, fcfg, wt, vt);

        std::vector<double> wt_bar(ns * N, 0.0);
        std::vector<double> vt_bar(3 * ns * N, 0.0);
        double etaM_b = 0.0, etaP_b = 0.0, etaE_b = 0.0, epsFF_b = 0.0, tb = 0.0;

        for (int i = 0; i < N; ++i) {
            double inv_vol = 1.0 / vol[i];
            double s_drho = 0.0, s_dpx = 0.0, s_dpy = 0.0, s_dpz = 0.0, s_dEth = 0.0;
            for (int s = 0; s < ns; ++s) {
                double S_s = fcfg.sources[s].weight;
                double w = wt[s * N + i];
                s_drho += S_s * th.eta_M * w;
                s_dpx  += S_s * th.eta_p * vt[3 * (s * N + i) + 0];
                s_dpy  += S_s * th.eta_p * vt[3 * (s * N + i) + 1];
                s_dpz  += S_s * th.eta_p * vt[3 * (s * N + i) + 2];
                s_dEth += S_s * th.eta_E * w;
            }
            double fac = tau * inv_vol;
            double rho0 = U_in[nv * i + 0];
            double px0 = U_in[nv * i + 1], py0 = U_in[nv * i + 2], pz0 = U_in[nv * i + 3];
            double rho1 = rho0 + fac * s_drho;
            double px1 = px0 + fac * s_dpx, py1 = py0 + fac * s_dpy, pz1 = pz0 + fac * s_dpz;

            double inv_r0 = 1.0 / rho0, inv_r1 = 1.0 / rho1;
            double ux0 = px0 * inv_r0, uy0 = py0 * inv_r0, uz0 = pz0 * inv_r0;
            double ux1 = px1 * inv_r1, uy1 = py1 * inv_r1, uz1 = pz1 * inv_r1;
            double v0sq = ux0 * ux0 + uy0 * uy0 + uz0 * uz0;
            double v1sq = ux1 * ux1 + uy1 * uy1 + uz1 * uz1;

            double rb1 = U_out_bar[nv * i + 0];
            double pxb1 = U_out_bar[nv * i + 1], pyb1 = U_out_bar[nv * i + 2], pzb1 = U_out_bar[nv * i + 3];
            double Eb1 = U_out_bar[nv * i + 4];

            // Backprop through E1 = E0 + dEth + dE_sk + ke1 - ke0
            double rho1_b = rb1 - 0.5 * v1sq * Eb1;
            double px1_b  = pxb1 + ux1 * Eb1;
            double py1_b  = pyb1 + uy1 * Eb1;
            double pz1_b  = pzb1 + uz1 * Eb1;

            double sqrt_r0 = std::sqrt(rho0);
            double r0_32 = rho0 * sqrt_r0;

            U_in_bar[nv * i + 0] += rho1_b + 0.5 * v0sq * Eb1
                                  + Eb1 * tau * th.eps_ff * sk_pref * th.eta_E * (1.5 * sqrt_r0);
            U_in_bar[nv * i + 1] += px1_b - ux0 * Eb1;
            U_in_bar[nv * i + 2] += py1_b - uy0 * Eb1;
            U_in_bar[nv * i + 3] += pz1_b - uz0 * Eb1;
            U_in_bar[nv * i + 4] += Eb1;
            for (int v = 5; v < nv; ++v) U_in_bar[nv * i + v] += U_out_bar[nv * i + v];

            // Schmidt-Kennicutt derivatives
            epsFF_b += Eb1 * tau * sk_pref * r0_32 * th.eta_E;
            etaE_b  += Eb1 * tau * th.eps_ff * sk_pref * r0_32;
            tb      += Eb1 * th.eps_ff * sk_pref * r0_32 * th.eta_E;

            // Source injection sums
            double drho_b = rho1_b, dpx_b = px1_b, dpy_b = py1_b, dpz_b = pz1_b, dEth_b = Eb1;
            tb += inv_vol * (drho_b * s_drho + dpx_b * s_dpx + dpy_b * s_dpy + dpz_b * s_dpz + dEth_b * s_dEth);

            for (int s = 0; s < ns; ++s) {
                double S_s = fcfg.sources[s].weight;
                double c_s = fac * S_s;
                double w = wt[s * N + i];
                etaM_b += c_s * drho_b * w;
                etaE_b += c_s * dEth_b * w;
                etaP_b += c_s * (dpx_b * vt[3 * (s * N + i) + 0]
                               + dpy_b * vt[3 * (s * N + i) + 1]
                               + dpz_b * vt[3 * (s * N + i) + 2]);
                wt_bar[s * N + i] += c_s * (drho_b * th.eta_M + dEth_b * th.eta_E);
                vt_bar[3 * (s * N + i) + 0] += c_s * dpx_b * th.eta_p;
                vt_bar[3 * (s * N + i) + 1] += c_s * dpy_b * th.eta_p;
                vt_bar[3 * (s * N + i) + 2] += c_s * dpz_b * th.eta_p;
            }
        }

        if (th_bar) {
            th_bar->eta_M  += etaM_b;
            th_bar->eta_p  += etaP_b;
            th_bar->eta_E  += etaE_b;
            th_bar->eps_ff += epsFF_b;
        }
        if (tau_bar) *tau_bar += tb;

        // Backprop wt_bar, vt_bar -> x_cell_bar, x_src_bar (only if requested!)
        if (!x_cell_bar && !x_src_bar) return;

        for (int s = 0; s < ns; ++s) {
            const auto& src = fcfg.sources[s];
            std::vector<double> dx_s(3 * N, 0.0), r_s(N, 0.0), rs_s(N, 0.0);
            std::vector<double> w_raw(N, 0.0), dw_dr(N, 0.0), rhat(3 * N, 0.0);
            double wsum = 1e-30;
            for (int i = 0; i < N; ++i) {
                double dx0 = min_img(x_cell[3 * i + 0] - src.x[0], Lbox[0]);
                double dx1 = min_img(x_cell[3 * i + 1] - src.x[1], Lbox[1]);
                double dx2 = (dim == 3) ? min_img(x_cell[3 * i + 2] - src.x[2], Lbox[2]) : 0.0;
                dx_s[3 * i + 0] = dx0; dx_s[3 * i + 1] = dx1; dx_s[3 * i + 2] = dx2;
                double r2 = dx0 * dx0 + dx1 * dx1 + dx2 * dx2;
                double r = std::sqrt(r2 + 1e-30);
                r_s[i] = r;
                double w = 0.0, dwr = 0.0, dwh = 0.0;
                if (r < h) MeshlessGeometryDiff::kernel_w_derivs(r, h, dim, true, w, dwr, dwh);
                w_raw[i] = w; dw_dr[i] = dwr; wsum += w;
                double rs = std::sqrt(r2 + r_soft2);
                rs_s[i] = rs;
                rhat[3 * i + 0] = dx0 / rs;
                rhat[3 * i + 1] = dx1 / rs;
                rhat[3 * i + 2] = (dim == 3) ? (dx2 / rs) : 0.0;
            }
            double inv_wsum = 1.0 / wsum;
            double vbar[3] = {0.0, 0.0, 0.0};
            for (int i = 0; i < N; ++i) {
                double wti = wt[s * N + i];
                for (int d = 0; d < dim; ++d) vbar[d] += wti * rhat[3 * i + d];
            }

            // vt_i = wt_i * (rhat_i - vbar), vbar = sum_j wt_j * rhat_j
            double vbar_bar[3] = {0.0, 0.0, 0.0};
            for (int i = 0; i < N; ++i) {
                double wti = wt[s * N + i];
                for (int d = 0; d < dim; ++d) {
                    double vtb = vt_bar[3 * (s * N + i) + d];
                    wt_bar[s * N + i] += vtb * (rhat[3 * i + d] - vbar[d]);
                    vbar_bar[d] -= vtb * wti;
                }
            }
            double wsum_bar = 0.0;
            for (int i = 0; i < N; ++i) {
                double wti = wt[s * N + i];
                double wtb = wt_bar[s * N + i];
                for (int d = 0; d < dim; ++d) wtb += vbar_bar[d] * rhat[3 * i + d];
                wt_bar[s * N + i] = wtb;
                wsum_bar -= wtb * wti * inv_wsum;
            }
            for (int i = 0; i < N; ++i) {
                double wti = wt[s * N + i];
                double w_raw_b = wt_bar[s * N + i] * inv_wsum + wsum_bar;
                double r_b = w_raw_b * dw_dr[i];
                double inv_rs = 1.0 / rs_s[i];
                double rhat_b[3] = {0.0, 0.0, 0.0};
                double rh_dot_b = 0.0;
                for (int d = 0; d < dim; ++d) {
                    rhat_b[d] = wti * (vt_bar[3 * (s * N + i) + d] + vbar_bar[d]);
                    rh_dot_b += rhat_b[d] * rhat[3 * i + d];
                }
                for (int d = 0; d < dim; ++d) {
                    double dxb = r_b * (dx_s[3 * i + d] / r_s[i])
                               + (rhat_b[d] - rh_dot_b * rhat[3 * i + d]) * inv_rs;
                    if (x_cell_bar) x_cell_bar[3 * i + d] += dxb;
                    if (x_src_bar)  x_src_bar[3 * s + d]  -= dxb;
                }
            }
        }
    }
};

// ============================================================================
// 7. Griewank & Walther (2000) Binomial Checkpointing (RevolveSchedule)
//    Exact O(S) snapshot memory reverse-mode adjoint matching full tape < 1e-14!
// ============================================================================
class RevolveSchedule {
public:
    static int beta(int s, int t) {
        if (s <= 0 || t < 0) return 0;
        long long num = 1;
        for (int k = 1; k <= t; ++k) {
            num = (num * (s + k)) / k;
            if (num > 1000000000LL) return 1000000000;
        }
        return static_cast<int>(num);
    }

    static int choose_jump(int rem, int s) {
        if (rem <= 1) return 0;
        if (s <= 1) return rem - 1;
        int t = 0;
        while (beta(s, t) < rem) ++t;
        if (t == 0) return 1;
        int b_prev = beta(s, t - 1);
        int b_sub  = beta(s - 1, t - 1);
        int extra  = rem - b_prev;
        int jump   = b_sub;
        if (extra > beta(s, t - 1) - b_sub) {
            jump += extra - (beta(s, t - 1) - b_sub);
        }
        if (jump < 1) jump = 1;
        if (jump >= rem) jump = rem - 1;
        return jump;
    }
};

// ============================================================================
// 8. Periodic 2D/3D Cartesian Lattice MUSCL-Hancock Hydro & Ideal MHD Engine
//    Supports:
//      - Pure Hydro (HLL/HLLC) & Ideal MHD (HLL_MHD/HLLD + Dedner + Powell)
//      - Strang-split Self-Gravity (Periodic FFT Implicit Adjoint) & Stellar Feedback
//      - DtMode::Fixed, AdaptiveStopGrad, AND AdaptiveDiff (exact dt(U) + T_end AD!)
//      - Full-tape AND Griewank-Walther Revolve binomial-checkpointed adjoints!
// ============================================================================
struct CartesianStepTape {
    Kokkos::View<double**> U_in;
    Kokkos::View<double**> U_mid; // Post-first half-kick state (only allocated when grav or fb enabled!)
    Kokkos::View<double**> U_post_hydro; // Post-hydro state before closing half-kick
    Kokkos::View<uint32_t*> prim_mask;
    Kokkos::View<uint32_t***> slope_mask;
    Kokkos::View<uint32_t**> half_mask_minus;
    Kokkos::View<uint32_t**> half_mask_plus;
    Kokkos::View<uint32_t**> riem_mask;
    double dt = 0.0;
    double t_in = 0.0;
    // Adaptive CFL arg-max metadata (used by DtMode::AdaptiveDiff)
    int cfl_argmax_cell = -1;
    double cfl_max_rate = 0.0;
    uint32_t cfl_mask = 0u; // bit 0: clamped to dt_max; bit 1: clamped to t_end - t_in; bits 2..4: u_d >= 0; bits 5..7: disc_d > 0

    CartesianStepTape() = default;
    CartesianStepTape(int ncells, int nvar, bool coupled = false)
        : U_in("diff_U_in", ncells, nvar),
          prim_mask("diff_prim_mask", ncells),
          slope_mask("diff_slope_mask", ncells, 3, nvar),
          half_mask_minus("diff_hm_minus", ncells, 3),
          half_mask_plus("diff_hm_plus", ncells, 3),
          riem_mask("diff_riem_mask", ncells, 3)
    {
        if (coupled) {
            U_mid = Kokkos::View<double**>("diff_U_mid", ncells, nvar);
            U_post_hydro = Kokkos::View<double**>("diff_U_post_h", ncells, nvar);
        }
    }
};

class CartesianDiffSolver {
public:
    CartesianGridSpec grid;
    DiffConfig cfg;
    GravityConfig grav_cfg;
    FeedbackConfig fb_cfg;
    FeedbackParams fb_params;

    CartesianDiffSolver(CartesianGridSpec g, DiffConfig c,
                        GravityConfig gc = {}, FeedbackConfig fc = {}, FeedbackParams fp = {})
        : grid(g), cfg(c), grav_cfg(gc), fb_cfg(fc), fb_params(fp) {}

    int nvar() const { return cfg.mhd ? 9 : 5; }
    bool is_coupled() const { return grav_cfg.enabled || fb_cfg.enabled; }

    // Evaluate per-cell CFL inverse-timestep rate lambda_i(U) = sum_d (|u_d| + c_fast_d) / dx_d
    template <typename S>
    KOKKOS_INLINE_FUNCTION static S cell_cfl_rate_t(
        const S* U, uint32_t pmask, uint32_t cfl_mask,
        const CartesianGridSpec& g, const DiffConfig& c)
    {
        S W[9];
        PrimConsDiff::cons_to_prim_t(U, W, pmask, c);
        int active_axes = (c.dim == 3 && g.nz > 1) ? 3 : 2;
        double inv_dx[3] = {1.0 / g.dx(), 1.0 / g.dy(), (active_axes == 3) ? (1.0 / g.dz()) : 0.0};
        S rate(0.0);
        for (int d = 0; d < active_axes; ++d) {
            bool pos_u = (cfl_mask & (1u << (2 + d))) != 0u;
            S absu = d_abs(W[1 + d], pos_u);
            S cf;
            if (!c.mhd) {
                cf = d_sqrt(c.gamma * W[4] / W[0]);
            } else {
                S Bn  = W[5 + d];
                S Bt1 = W[5 + ((d + 1) % 3)];
                S Bt2 = W[5 + ((d + 2) % 3)];
                bool dpos = (cfl_mask & (1u << (5 + d))) != 0u;
                cf = RiemannDiff::fast_speed_t(W[0], W[4], Bn, Bt1, Bt2, c.gamma, dpos);
            }
            rate = rate + (absu + cf) * inv_dx[d];
        }
        return rate;
    }

    // Compute global CFL timestep dt(U) and record arg-max metadata for AdaptiveDiff!
    double compute_cfl_dt(const Kokkos::View<const double**>& U, double t_in,
                          int& argmax_cell, double& max_rate, uint32_t& cfl_mask) const
    {
        const int nc = grid.ncells();
        const int nv = nvar();
        const auto g = grid;
        const auto c = cfg;
        const int active_axes = (c.dim == 3 && g.nz > 1) ? 3 : 2;

        Kokkos::View<double*> rates("cfl_rates", nc);
        Kokkos::View<uint32_t*> masks("cfl_masks", nc);
        Kokkos::parallel_for("diff_cfl", nc, KOKKOS_LAMBDA(int idx) {
            double u[9], w[9];
            for (int v = 0; v < nv; ++v) u[v] = U(idx, v);
            uint32_t pm = PrimConsDiff::cons_to_prim(u, w, c);
            uint32_t cm = 0u;
            for (int d = 0; d < active_axes; ++d) {
                if (w[1 + d] >= 0.0) cm |= (1u << (2 + d));
                if (c.mhd) {
                    double Bn = w[5 + d], Bt1 = w[5 + ((d + 1) % 3)], Bt2 = w[5 + ((d + 2) % 3)];
                    double a2 = c.gamma * w[4] / w[0], Bt2_r = (Bt1 * Bt1 + Bt2 * Bt2) / w[0];
                    double B2 = (Bn * Bn) / w[0] + Bt2_r;
                    double sum = a2 + B2, diff = a2 - B2;
                    if (diff * diff + 4.0 * a2 * Bt2_r > 1e-26 * sum * sum) cm |= (1u << (5 + d));
                }
            }
            masks(idx) = cm;
            rates(idx) = cell_cfl_rate_t(u, pm, cm, g, c);
        });
        Kokkos::fence();

        auto h_r = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rates);
        auto h_m = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), masks);
        argmax_cell = 0;
        max_rate = h_r(0);
        for (int i = 1; i < nc; ++i) {
            if (h_r(i) > max_rate) { max_rate = h_r(i); argmax_cell = i; }
        }
        // Smooth C^inf log-sum-exp global CFL rate when smooth_cfl_beta > 0 (eliminates arg-max cell jumps!)
        if (cfg.smooth_cfl_beta > 0.0) {
            double beta = cfg.smooth_cfl_beta;
            double lse_sum = 0.0;
            for (int i = 0; i < nc; ++i) lse_sum += std::exp(beta * (h_r(i) - max_rate));
            max_rate = max_rate + std::log(lse_sum) / beta;
        }
        cfl_mask = h_m(argmax_cell);
        double dt_raw = cfg.cfl / max_rate;
        double dt = dt_raw;
        if (dt > cfg.dt_max) { dt = cfg.dt_max; cfl_mask |= (1u << 0); }
        if (cfg.t_end > 0.0 && t_in + dt >= cfg.t_end) {
            dt = cfg.t_end - t_in;
            cfl_mask &= ~(1u << 0);
            cfl_mask |= (1u << 1);
        }
        return dt;
    }

    // Helper: Cartesian cell centers & volumes for FeedbackDiff
    void build_cell_geom(std::vector<double>& x_cell, std::vector<double>& vol) const {
        const int nc = grid.ncells();
        x_cell.resize(3 * nc);
        vol.assign(nc, grid.cell_vol(cfg.dim));
        for (int idx = 0; idx < nc; ++idx) {
            int i, j, k;
            grid.coords(idx, i, j, k);
            x_cell[3 * idx + 0] = (i + 0.5) * grid.dx();
            x_cell[3 * idx + 1] = (j + 0.5) * grid.dy();
            x_cell[3 * idx + 2] = (cfg.dim == 3 && grid.nz > 1) ? ((k + 0.5) * grid.dz()) : 0.0;
        }
    }

    // Half-step source operator: Gravity KDK half-kick + Stellar Feedback half-step
    void half_sources_forward(const Kokkos::View<const double**>& U_in, double half_dt,
                              const Kokkos::View<double**>& U_out) const
    {
        const int nc = grid.ncells(), nv = nvar();
        Kokkos::View<double**> cur("hs_cur", nc, nv);
        Kokkos::deep_copy(cur, U_in);
        if (grav_cfg.enabled) {
            Kokkos::View<double**> nxt("hs_g", nc, nv);
            GravityDiff::kick_forward(grid, cfg, grav_cfg, cur, half_dt, nxt);
            Kokkos::deep_copy(cur, nxt);
        }
        if (fb_cfg.enabled) {
            auto h_in = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cur);
            std::vector<double> flat_in(nc * nv), flat_out(nc * nv), x_c, v_c;
            build_cell_geom(x_c, v_c);
            for (int i = 0; i < nc; ++i)
                for (int v = 0; v < nv; ++v) flat_in[i * nv + v] = h_in(i, v);
            double Lbox[3] = {grid.Lx, grid.Ly, grid.Lz};
            FeedbackDiff::step_forward(nc, nv, cfg.dim, Lbox, x_c.data(), v_c.data(),
                                       fb_cfg, fb_params, flat_in.data(), half_dt, flat_out.data());
            for (int i = 0; i < nc; ++i)
                for (int v = 0; v < nv; ++v) h_in(i, v) = flat_out[i * nv + v];
            Kokkos::deep_copy(cur, h_in);
        }
        Kokkos::deep_copy(U_out, cur);
    }

    void half_sources_tangent(const Kokkos::View<const double**>& U_in,
                              const Kokkos::View<const double**>& dU_in,
                              const FeedbackParams& dfb, double half_dt, double d_half_dt,
                              const Kokkos::View<double**>& U_out,
                              const Kokkos::View<double**>& dU_out) const
    {
        const int nc = grid.ncells(), nv = nvar();
        Kokkos::View<double**> cur("hst_c", nc, nv), dcur("hst_dc", nc, nv);
        Kokkos::deep_copy(cur, U_in);
        Kokkos::deep_copy(dcur, dU_in);
        if (grav_cfg.enabled) {
            Kokkos::View<double**> nxt("hst_g", nc, nv), dnxt("hst_dg", nc, nv);
            GravityDiff::kick_forward(grid, cfg, grav_cfg, cur, half_dt, nxt);
            GravityDiff::kick_tangent(grid, cfg, grav_cfg, cur, dcur, half_dt, d_half_dt, dnxt);
            Kokkos::deep_copy(cur, nxt);
            Kokkos::deep_copy(dcur, dnxt);
        }
        if (fb_cfg.enabled) {
            auto h_c = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cur);
            auto h_dc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dcur);
            std::vector<double> fin(nc * nv), dfin(nc * nv), fout(nc * nv), dfout(nc * nv), x_c, v_c;
            build_cell_geom(x_c, v_c);
            for (int i = 0; i < nc; ++i)
                for (int v = 0; v < nv; ++v) { fin[i * nv + v] = h_c(i, v); dfin[i * nv + v] = h_dc(i, v); }
            double Lbox[3] = {grid.Lx, grid.Ly, grid.Lz};
            FeedbackDiff::step_tangent(nc, nv, cfg.dim, Lbox, x_c.data(), nullptr, v_c.data(),
                                       fb_cfg, nullptr, fb_params, dfb, fin.data(), dfin.data(),
                                       half_dt, d_half_dt, fout.data(), dfout.data());
            for (int i = 0; i < nc; ++i)
                for (int v = 0; v < nv; ++v) { h_c(i, v) = fout[i * nv + v]; h_dc(i, v) = dfout[i * nv + v]; }
            Kokkos::deep_copy(cur, h_c);
            Kokkos::deep_copy(dcur, h_dc);
        }
        Kokkos::deep_copy(U_out, cur);
        Kokkos::deep_copy(dU_out, dcur);
    }

    void half_sources_adjoint(const Kokkos::View<const double**>& U_in, double half_dt,
                              const Kokkos::View<const double**>& U_out_bar,
                              const Kokkos::View<double**>& U_in_bar,
                              FeedbackParams* fb_bar = nullptr, double* half_dt_bar = nullptr) const
    {
        const int nc = grid.ncells(), nv = nvar();
        Kokkos::View<double**> U_post_grav("hsa_pg", nc, nv);
        if (grav_cfg.enabled) {
            GravityDiff::kick_forward(grid, cfg, grav_cfg, U_in, half_dt, U_post_grav);
        } else {
            Kokkos::deep_copy(U_post_grav, U_in);
        }

        Kokkos::View<double**> bar("hsa_b", nc, nv);
        Kokkos::deep_copy(bar, U_out_bar);

        if (fb_cfg.enabled) {
            auto h_pg = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U_post_grav);
            auto h_ob = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), bar);
            std::vector<double> fin(nc * nv), fob(nc * nv), fib(nc * nv, 0.0), x_c, v_c;
            build_cell_geom(x_c, v_c);
            for (int i = 0; i < nc; ++i)
                for (int v = 0; v < nv; ++v) { fin[i * nv + v] = h_pg(i, v); fob[i * nv + v] = h_ob(i, v); }
            double Lbox[3] = {grid.Lx, grid.Ly, grid.Lz};
            FeedbackDiff::step_adjoint(nc, nv, cfg.dim, Lbox, x_c.data(), v_c.data(),
                                       fb_cfg, fb_params, fin.data(), half_dt, fob.data(),
                                       fib.data(), nullptr, nullptr, fb_bar, half_dt_bar);
            for (int i = 0; i < nc; ++i)
                for (int v = 0; v < nv; ++v) h_ob(i, v) = fib[i * nv + v];
            Kokkos::deep_copy(bar, h_ob);
        }

        if (grav_cfg.enabled) {
            Kokkos::View<double**> prev_b("hsa_pb", nc, nv);
            GravityDiff::kick_adjoint(grid, cfg, grav_cfg, U_in, half_dt, bar, prev_b, half_dt_bar);
            Kokkos::deep_copy(U_in_bar, prev_b);
        } else {
            Kokkos::deep_copy(U_in_bar, bar);
        }
    }

    // Pure hydro/MHD single step (U_h_in -> U_h_out)
    void hydro_step_forward(const Kokkos::View<const double**>& U, double dt,
                            const Kokkos::View<double**>& U_next, CartesianStepTape& tape) const
    {
        const int nc = grid.ncells();
        const int nv = nvar();
        const auto g = grid;
        const auto c = cfg;
        const int active_axes = (c.dim == 3 && g.nz > 1) ? 3 : 2;
        const double dxyz0 = g.dx(), dxyz1 = g.dy(), dxyz2 = g.dz();
        const double inv_dx0 = 1.0 / dxyz0, inv_dx1 = 1.0 / dxyz1, inv_dx2 = (active_axes == 3) ? (1.0 / dxyz2) : 0.0;
        const double farea0 = (active_axes == 3) ? (dxyz1 * dxyz2) : dxyz1;
        const double farea1 = (active_axes == 3) ? (dxyz0 * dxyz2) : dxyz0;
        const double farea2 = (active_axes == 3) ? (dxyz0 * dxyz1) : 0.0;
        const double vol = g.cell_vol(c.dim);
        const double inv_vol = 1.0 / vol;

        Kokkos::View<double**> W("W", nc, nv);
        auto pmask = tape.prim_mask;
        Kokkos::parallel_for("diff_c2p", nc, KOKKOS_LAMBDA(int idx) {
            double u_loc[9], w_loc[9];
            for (int k = 0; k < nv; ++k) u_loc[k] = U(idx, k);
            pmask(idx) = PrimConsDiff::cons_to_prim(u_loc, w_loc, c);
            for (int k = 0; k < nv; ++k) W(idx, k) = w_loc[k];
        });

        Kokkos::View<double***> slopes("slopes", nc, 3, nv);
        Kokkos::View<double***> Wm("Wm", nc, 3, nv);
        Kokkos::View<double***> Wp("Wp", nc, 3, nv);
        auto smask = tape.slope_mask;
        auto hmm = tape.half_mask_minus;
        auto hmp = tape.half_mask_plus;

        Kokkos::parallel_for("diff_reconstruct", nc, KOKKOS_LAMBDA(int idx) {
            const double dxyz[3] = {dxyz0, dxyz1, dxyz2};
            const double inv_dx[3] = {inv_dx0, inv_dx1, inv_dx2};
            int i, j, k;
            g.coords(idx, i, j, k);
            double w0[9], sx[9], sy[9], sz[9];
            for (int v = 0; v < nv; ++v) { w0[v] = W(idx, v); sx[v] = 0.0; sy[v] = 0.0; sz[v] = 0.0; }

            for (int d = 0; d < active_axes; ++d) {
                int im = g.idx(i - (d == 0), j - (d == 1), k - (d == 2));
                int ip = g.idx(i + (d == 0), j + (d == 1), k + (d == 2));
                for (int v = 0; v < nv; ++v) {
                    uint32_t m = GradientLimiterDiff::branches(W(im, v), w0[v], W(ip, v));
                    smask(idx, d, v) = m;
                    double s = GradientLimiterDiff::limit(W(im, v), w0[v], W(ip, v), inv_dx[d], c.limiter_mode, m);
                    slopes(idx, d, v) = s;
                    if (d == 0) sx[v] = s;
                    else if (d == 1) sy[v] = s;
                    else sz[v] = s;
                }
            }
            for (int d = active_axes; d < 3; ++d)
                for (int v = 0; v < nv; ++v) { smask(idx, d, v) = 0u; slopes(idx, d, v) = 0.0; }

            for (int d = 0; d < active_axes; ++d) {
                double ox = (d == 0) ? (0.5 * dxyz[0]) : 0.0;
                double oy = (d == 1) ? (0.5 * dxyz[1]) : 0.0;
                double oz = (d == 2) ? (0.5 * dxyz[2]) : 0.0;
                double wm_loc[9], wp_loc[9];
                hmm(idx, d) = HalfStepDiff::predict(w0, sx, sy, sz, -ox, -oy, -oz, 0.5 * dt, c, wm_loc);
                hmp(idx, d) = HalfStepDiff::predict(w0, sx, sy, sz, +ox, +oy, +oz, 0.5 * dt, c, wp_loc);
                for (int v = 0; v < nv; ++v) {
                    Wm(idx, d, v) = wm_loc[v];
                    Wp(idx, d, v) = wp_loc[v];
                }
            }
        });

        Kokkos::View<double***> Flux("Flux", nc, 3, nv);
        Kokkos::View<double**> Bn_face("Bn_face", nc, 3);
        auto rmask = tape.riem_mask;

        Kokkos::parallel_for("diff_riemann", nc, KOKKOS_LAMBDA(int idx) {
            const double face_area[3] = {farea0, farea1, farea2};
            int i, j, k;
            g.coords(idx, i, j, k);
            double w_zero[3] = {0.0, 0.0, 0.0};
            for (int d = 0; d < active_axes; ++d) {
                int ip = g.idx(i + (d == 0), j + (d == 1), k + (d == 2));
                double wl[9], wr[9], fl[9];
                for (int v = 0; v < nv; ++v) { wl[v] = Wp(idx, d, v); wr[v] = Wm(ip, d, v); }
                double A_vec[3] = {(d == 0) ? face_area[0] : 0.0, (d == 1) ? face_area[1] : 0.0, (d == 2) ? face_area[2] : 0.0};
                double bnf = 0.0, unf = 0.0;
                rmask(idx, d) = RiemannDiff::solve(wl, wr, A_vec, w_zero, c, fl, bnf, unf);
                for (int v = 0; v < nv; ++v) Flux(idx, d, v) = fl[v];
                Bn_face(idx, d) = bnf;
            }
        });

        const double h_min = (active_axes == 3)
            ? Kokkos::fmin(dxyz0, Kokkos::fmin(dxyz1, dxyz2))
            : Kokkos::fmin(dxyz0, dxyz1);
        const double psi_damp = (c.mhd && c.dedner_damping)
            ? Kokkos::exp(-dt * c.ch_dedner * c.cp2_ratio / h_min)
            : 1.0;

        Kokkos::parallel_for("diff_update", nc, KOKKOS_LAMBDA(int idx) {
            const double face_area[3] = {farea0, farea1, farea2};
            int i, j, k;
            g.coords(idx, i, j, k);
            double un[9];
            for (int v = 0; v < nv; ++v) un[v] = U(idx, v);

            double divB_area = 0.0;
            for (int d = 0; d < active_axes; ++d) {
                int im = g.idx(i - (d == 0), j - (d == 1), k - (d == 2));
                for (int v = 0; v < nv; ++v) {
                    un[v] -= (dt * inv_vol) * (Flux(idx, d, v) - Flux(im, d, v));
                }
                if (c.mhd) divB_area += face_area[d] * (Bn_face(idx, d) - Bn_face(im, d));
            }

            if (c.mhd && c.powell_source) {
                double ux = W(idx, 1), uy = W(idx, 2), uz = W(idx, 3);
                double Bx = W(idx, 5), By = W(idx, 6), Bz = W(idx, 7);
                double divB = divB_area * inv_vol;
                un[1] -= dt * divB * Bx;
                un[2] -= dt * divB * By;
                un[3] -= dt * divB * Bz;
                un[4] -= dt * divB * (ux * Bx + uy * By + uz * Bz);
                un[5] -= dt * divB * ux;
                un[6] -= dt * divB * uy;
                un[7] -= dt * divB * uz;
            }
            if (c.mhd) un[8] *= psi_damp;
            for (int v = 0; v < nv; ++v) U_next(idx, v) = un[v];
        });
        Kokkos::fence();
    }

    // Pure hydro/MHD single-step tangent (also threads d_dt for AdaptiveDiff!)
    void hydro_step_tangent(const CartesianStepTape& tape, const Kokkos::View<const double**>& U_h,
                            const Kokkos::View<const double**>& dU_h, double dt, double d_dt,
                            const Kokkos::View<double**>& dU_h_next) const
    {
        const int nc = grid.ncells(), nv = nvar();
        const auto g = grid;
        const auto c = cfg;
        const int active_axes = (c.dim == 3 && g.nz > 1) ? 3 : 2;
        const double dxyz0 = g.dx(), dxyz1 = g.dy(), dxyz2 = g.dz();
        const double inv_dx0 = 1.0 / dxyz0, inv_dx1 = 1.0 / dxyz1, inv_dx2 = (active_axes == 3) ? (1.0 / dxyz2) : 0.0;
        const double farea0 = (active_axes == 3) ? (dxyz1 * dxyz2) : dxyz1;
        const double farea1 = (active_axes == 3) ? (dxyz0 * dxyz2) : dxyz0;
        const double farea2 = (active_axes == 3) ? (dxyz0 * dxyz1) : 0.0;
        const double vol = g.cell_vol(c.dim);
        const double inv_vol = 1.0 / vol;

        auto pmask = tape.prim_mask;
        auto smask = tape.slope_mask;
        auto hmm = tape.half_mask_minus;
        auto hmp = tape.half_mask_plus;
        auto rmask = tape.riem_mask;

        Kokkos::View<double**> W("W", nc, nv), dW("dW", nc, nv);
        Kokkos::parallel_for("diff_tan_c2p", nc, KOKKOS_LAMBDA(int idx) {
            double u_l[9], du_l[9], w_l[9], dw_l[9];
            for (int v = 0; v < nv; ++v) { u_l[v] = U_h(idx, v); du_l[v] = dU_h(idx, v); }
            PrimConsDiff::cons_to_prim_tangent(u_l, du_l, w_l, dw_l, pmask(idx), c);
            for (int v = 0; v < nv; ++v) { W(idx, v) = w_l[v]; dW(idx, v) = dw_l[v]; }
        });

        Kokkos::View<double***> Wm("Wm", nc, 3, nv), dWm("dWm", nc, 3, nv);
        Kokkos::View<double***> Wp("Wp", nc, 3, nv), dWp("dWp", nc, 3, nv);
        Kokkos::parallel_for("diff_tan_rec", nc, KOKKOS_LAMBDA(int idx) {
            const double dxyz[3] = {dxyz0, dxyz1, dxyz2};
            const double inv_dx[3] = {inv_dx0, inv_dx1, inv_dx2};
            int i, j, k;
            g.coords(idx, i, j, k);
            double w0[9], dw0[9], sx[9], dsx[9], sy[9], dsy[9], sz[9], dsz[9];
            for (int v = 0; v < nv; ++v) {
                w0[v] = W(idx, v); dw0[v] = dW(idx, v);
                sx[v] = dsx[v] = sy[v] = dsy[v] = sz[v] = dsz[v] = 0.0;
            }
            for (int d = 0; d < active_axes; ++d) {
                int im = g.idx(i - (d == 0), j - (d == 1), k - (d == 2));
                int ip = g.idx(i + (d == 0), j + (d == 1), k + (d == 2));
                for (int v = 0; v < nv; ++v) {
                    double s = 0.0, ds = 0.0;
                    GradientLimiterDiff::limit_tangent(
                        W(im, v), w0[v], W(ip, v), dW(im, v), dw0[v], dW(ip, v),
                        inv_dx[d], c.limiter_mode, smask(idx, d, v), s, ds);
                    if (d == 0) { sx[v] = s; dsx[v] = ds; }
                    else if (d == 1) { sy[v] = s; dsy[v] = ds; }
                    else { sz[v] = s; dsz[v] = ds; }
                }
            }
            for (int d = 0; d < active_axes; ++d) {
                double ox = (d == 0) ? (0.5 * dxyz[0]) : 0.0;
                double oy = (d == 1) ? (0.5 * dxyz[1]) : 0.0;
                double oz = (d == 2) ? (0.5 * dxyz[2]) : 0.0;
                double wm_l[9], dwm_l[9], wp_l[9], dwp_l[9];
                HalfStepDiff::predict_tangent(w0, sx, sy, sz, dw0, dsx, dsy, dsz,
                                              -ox, -oy, -oz, 0.5 * dt, 0.5 * d_dt, c, hmm(idx, d), wm_l, dwm_l);
                HalfStepDiff::predict_tangent(w0, sx, sy, sz, dw0, dsx, dsy, dsz,
                                              +ox, +oy, +oz, 0.5 * dt, 0.5 * d_dt, c, hmp(idx, d), wp_l, dwp_l);
                for (int v = 0; v < nv; ++v) {
                    Wm(idx, d, v) = wm_l[v]; dWm(idx, d, v) = dwm_l[v];
                    Wp(idx, d, v) = wp_l[v]; dWp(idx, d, v) = dwp_l[v];
                }
            }
        });

        Kokkos::View<double***> Flux("Flux", nc, 3, nv), dFlux("dFlux", nc, 3, nv);
        Kokkos::View<double**> Bn_face("Bn_face", nc, 3), dBn_face("dBn_face", nc, 3);
        Kokkos::parallel_for("diff_tan_riem", nc, KOKKOS_LAMBDA(int idx) {
            const double face_area[3] = {farea0, farea1, farea2};
            int i, j, k;
            g.coords(idx, i, j, k);
            double z3[3] = {0.0, 0.0, 0.0};
            for (int d = 0; d < active_axes; ++d) {
                int ip = g.idx(i + (d == 0), j + (d == 1), k + (d == 2));
                double wl[9], wr[9], dwl[9], dwr[9], fl[9], dfl[9];
                for (int v = 0; v < nv; ++v) {
                    wl[v] = Wp(idx, d, v); dwl[v] = dWp(idx, d, v);
                    wr[v] = Wm(ip, d, v);  dwr[v] = dWm(ip, d, v);
                }
                double A_vec[3] = {(d == 0) ? face_area[0] : 0.0, (d == 1) ? face_area[1] : 0.0, (d == 2) ? face_area[2] : 0.0};
                double bnf = 0.0, dbnf = 0.0, unf = 0.0, dunf = 0.0;
                RiemannDiff::solve_tangent(wl, wr, A_vec, z3, dwl, dwr, z3, z3,
                                           rmask(idx, d), c, fl, dfl, bnf, dbnf, unf, dunf);
                for (int v = 0; v < nv; ++v) { Flux(idx, d, v) = fl[v]; dFlux(idx, d, v) = dfl[v]; }
                Bn_face(idx, d) = bnf; dBn_face(idx, d) = dbnf;
            }
        });

        const double h_min = (active_axes == 3)
            ? Kokkos::fmin(dxyz0, Kokkos::fmin(dxyz1, dxyz2))
            : Kokkos::fmin(dxyz0, dxyz1);
        const double damp_rate = (c.mhd && c.dedner_damping) ? (c.ch_dedner * c.cp2_ratio / h_min) : 0.0;
        const double psi_damp = (c.mhd && c.dedner_damping) ? Kokkos::exp(-dt * damp_rate) : 1.0;

        Kokkos::parallel_for("diff_tan_upd", nc, KOKKOS_LAMBDA(int idx) {
            const double face_area[3] = {farea0, farea1, farea2};
            int i, j, k;
            g.coords(idx, i, j, k);
            double un[9], dun[9];
            for (int v = 0; v < nv; ++v) { un[v] = U_h(idx, v); dun[v] = dU_h(idx, v); }

            double divB_area = 0.0, ddivB_area = 0.0;
            for (int d = 0; d < active_axes; ++d) {
                int im = g.idx(i - (d == 0), j - (d == 1), k - (d == 2));
                for (int v = 0; v < nv; ++v) {
                    double df_diff = Flux(idx, d, v) - Flux(im, d, v);
                    double ddf_diff = dFlux(idx, d, v) - dFlux(im, d, v);
                    un[v]  -= (dt * inv_vol) * df_diff;
                    dun[v] -= (dt * inv_vol) * ddf_diff + (d_dt * inv_vol) * df_diff;
                }
                if (c.mhd) {
                    divB_area  += face_area[d] * (Bn_face(idx, d)  - Bn_face(im, d));
                    ddivB_area += face_area[d] * (dBn_face(idx, d) - dBn_face(im, d));
                }
            }

            if (c.mhd && c.powell_source) {
                double ux = W(idx, 1), uy = W(idx, 2), uz = W(idx, 3);
                double Bx = W(idx, 5), By = W(idx, 6), Bz = W(idx, 7);
                double dux = dW(idx, 1), duy = dW(idx, 2), duz = dW(idx, 3);
                double dBx = dW(idx, 5), dBy = dW(idx, 6), dBz = dW(idx, 7);
                double divB = divB_area * inv_vol, ddivB = ddivB_area * inv_vol;
                double vdotB = ux * Bx + uy * By + uz * Bz;
                double dvdotB = dux * Bx + ux * dBx + duy * By + uy * dBy + duz * Bz + uz * dBz;
                dun[1] -= dt * (ddivB * Bx + divB * dBx) + d_dt * divB * Bx;
                dun[2] -= dt * (ddivB * By + divB * dBy) + d_dt * divB * By;
                dun[3] -= dt * (ddivB * Bz + divB * dBz) + d_dt * divB * Bz;
                dun[4] -= dt * (ddivB * vdotB + divB * dvdotB) + d_dt * divB * vdotB;
                dun[5] -= dt * (ddivB * ux + divB * dux) + d_dt * divB * ux;
                dun[6] -= dt * (ddivB * uy + divB * duy) + d_dt * divB * uy;
                dun[7] -= dt * (ddivB * uz + divB * duz) + d_dt * divB * uz;
            }
            if (c.mhd) {
                // psi_next = un[8] * exp(-dt * damp_rate)
                dun[8] = psi_damp * (dun[8] - damp_rate * d_dt * un[8]);
            }
            for (int v = 0; v < nv; ++v) dU_h_next(idx, v) = dun[v];
        });
        Kokkos::fence();
    }

    // Pure hydro/MHD single-step reverse-mode adjoint (also accumulates scalar dt_bar!)
    void hydro_step_adjoint(const CartesianStepTape& tape, const Kokkos::View<const double**>& U_h,
                            double dt, const Kokkos::View<const double**>& U_h_next_bar,
                            const Kokkos::View<double**>& U_h_bar, double* dt_bar_out = nullptr,
                            int* peak_riem_nodes_out = nullptr) const
    {
        const int nc = grid.ncells(), nv = nvar();
        const auto g = grid;
        const auto c = cfg;
        const int active_axes = (c.dim == 3 && g.nz > 1) ? 3 : 2;
        const double dxyz0 = g.dx(), dxyz1 = g.dy(), dxyz2 = g.dz();
        const double inv_dx0 = 1.0 / dxyz0, inv_dx1 = 1.0 / dxyz1, inv_dx2 = (active_axes == 3) ? (1.0 / dxyz2) : 0.0;
        const double farea0 = (active_axes == 3) ? (dxyz1 * dxyz2) : dxyz1;
        const double farea1 = (active_axes == 3) ? (dxyz0 * dxyz2) : dxyz0;
        const double farea2 = (active_axes == 3) ? (dxyz0 * dxyz1) : 0.0;
        const double vol = g.cell_vol(c.dim);
        const double inv_vol = 1.0 / vol;
        const double h_min = (active_axes == 3)
            ? Kokkos::fmin(dxyz0, Kokkos::fmin(dxyz1, dxyz2))
            : Kokkos::fmin(dxyz0, dxyz1);
        const double damp_rate = (c.mhd && c.dedner_damping) ? (c.ch_dedner * c.cp2_ratio / h_min) : 0.0;
        const double psi_damp = (c.mhd && c.dedner_damping) ? Kokkos::exp(-dt * damp_rate) : 1.0;

        auto pmask = tape.prim_mask;
        auto smask = tape.slope_mask;
        auto hmm = tape.half_mask_minus;
        auto hmp = tape.half_mask_plus;
        auto rmask = tape.riem_mask;

        Kokkos::View<double**> W("W_adj", nc, nv);
        Kokkos::parallel_for("adj_fwd_c2p", nc, KOKKOS_LAMBDA(int idx) {
            double u_l[9], w_l[9];
            for (int v = 0; v < nv; ++v) u_l[v] = U_h(idx, v);
            PrimConsDiff::cons_to_prim_t(u_l, w_l, pmask(idx), c);
            for (int v = 0; v < nv; ++v) W(idx, v) = w_l[v];
        });

        Kokkos::View<double***> slopes("slopes_adj", nc, 3, nv);
        Kokkos::View<double***> Wm("Wm_adj", nc, 3, nv), Wp("Wp_adj", nc, 3, nv);
        Kokkos::parallel_for("adj_fwd_rec", nc, KOKKOS_LAMBDA(int idx) {
            const double dxyz[3] = {dxyz0, dxyz1, dxyz2};
            const double inv_dx[3] = {inv_dx0, inv_dx1, inv_dx2};
            int i, j, k;
            g.coords(idx, i, j, k);
            double w0[9], sx[9] = {}, sy[9] = {}, sz[9] = {};
            for (int v = 0; v < nv; ++v) w0[v] = W(idx, v);
            for (int d = 0; d < active_axes; ++d) {
                int im = g.idx(i - (d == 0), j - (d == 1), k - (d == 2));
                int ip = g.idx(i + (d == 0), j + (d == 1), k + (d == 2));
                for (int v = 0; v < nv; ++v) {
                    double s = GradientLimiterDiff::limit(W(im, v), w0[v], W(ip, v), inv_dx[d], c.limiter_mode, smask(idx, d, v));
                    slopes(idx, d, v) = s;
                    if (d == 0) sx[v] = s;
                    else if (d == 1) sy[v] = s;
                    else sz[v] = s;
                }
            }
            for (int d = 0; d < active_axes; ++d) {
                double ox = (d == 0) ? (0.5 * dxyz[0]) : 0.0;
                double oy = (d == 1) ? (0.5 * dxyz[1]) : 0.0;
                double oz = (d == 2) ? (0.5 * dxyz[2]) : 0.0;
                double wm_l[9], wp_l[9];
                HalfStepDiff::predict_face_t(w0, sx, sy, sz, -ox, -oy, -oz, 0.5 * dt, c, hmm(idx, d), wm_l);
                HalfStepDiff::predict_face_t(w0, sx, sy, sz, +ox, +oy, +oz, 0.5 * dt, c, hmp(idx, d), wp_l);
                for (int v = 0; v < nv; ++v) { Wm(idx, d, v) = wm_l[v]; Wp(idx, d, v) = wp_l[v]; }
            }
        });

        const bool need_dt_bar = (dt_bar_out != nullptr);
        Kokkos::View<double***> Flux("Flux_adj", need_dt_bar ? nc : 1, 3, nv);
        Kokkos::View<double**> Bn_face("Bn_face_adj", (c.mhd && c.powell_source) ? nc : 1, 3);
        if ((c.mhd && c.powell_source) || need_dt_bar) {
            Kokkos::parallel_for("adj_fwd_flx", nc, KOKKOS_LAMBDA(int idx) {
                const double face_area[3] = {farea0, farea1, farea2};
                int i, j, k;
                g.coords(idx, i, j, k);
                double z3[3] = {0.0, 0.0, 0.0};
                for (int d = 0; d < active_axes; ++d) {
                    int ip = g.idx(i + (d == 0), j + (d == 1), k + (d == 2));
                    double wl[9], wr[9], fl[9];
                    for (int v = 0; v < nv; ++v) { wl[v] = Wp(idx, d, v); wr[v] = Wm(ip, d, v); }
                    double A_vec[3] = {(d == 0) ? face_area[0] : 0.0, (d == 1) ? face_area[1] : 0.0, (d == 2) ? face_area[2] : 0.0};
                    double bnf = 0.0, unf = 0.0;
                    RiemannDiff::face_flux_t(wl, wr, A_vec, z3, rmask(idx, d), c, fl, bnf, unf, false);
                    if (need_dt_bar) { for (int v = 0; v < nv; ++v) Flux(idx, d, v) = fl[v]; }
                    if (c.mhd && c.powell_source) Bn_face(idx, d) = bnf;
                }
            });
        }

        Kokkos::View<double**> U_bar_base("U_bar_base", nc, nv);
        Kokkos::View<double**> W_bar("W_bar", nc, nv);
        Kokkos::View<double**> divB_bar("divB_bar", nc, 1);

        double dt_b_upd = 0.0;
        Kokkos::parallel_reduce("adj_rev_upd", nc, KOKKOS_LAMBDA(int idx, double& l_dtb) {
            const double face_area[3] = {farea0, farea1, farea2};
            int i, j, k;
            g.coords(idx, i, j, k);
            double ub[9];
            for (int v = 0; v < nv; ++v) ub[v] = U_h_next_bar(idx, v);
            if (c.mhd) {
                if (need_dt_bar && c.dedner_damping) {
                    double un8 = U_h(idx, 8);
                    for (int d = 0; d < active_axes; ++d) {
                        int im = g.idx(i - (d == 0), j - (d == 1), k - (d == 2));
                        un8 -= (dt * inv_vol) * (Flux(idx, d, 8) - Flux(im, d, 8));
                    }
                    l_dtb += -damp_rate * psi_damp * un8 * ub[8];
                }
                ub[8] *= psi_damp;
            }
            for (int v = 0; v < nv; ++v) U_bar_base(idx, v) = ub[v];

            if (need_dt_bar) {
                for (int d = 0; d < active_axes; ++d) {
                    int im = g.idx(i - (d == 0), j - (d == 1), k - (d == 2));
                    for (int v = 0; v < nv; ++v)
                        l_dtb -= ub[v] * inv_vol * (Flux(idx, d, v) - Flux(im, d, v));
                }
            }

            if (c.mhd && c.powell_source) {
                double divB_area = 0.0;
                for (int d = 0; d < active_axes; ++d) {
                    int im = g.idx(i - (d == 0), j - (d == 1), k - (d == 2));
                    divB_area += face_area[d] * (Bn_face(idx, d) - Bn_face(im, d));
                }
                double divB = divB_area * inv_vol;
                double ux = W(idx, 1), uy = W(idx, 2), uz = W(idx, 3);
                double Bx = W(idx, 5), By = W(idx, 6), Bz = W(idx, 7);
                double vdotB = ux * Bx + uy * By + uz * Bz;

                double powell_dot = ub[1] * Bx + ub[2] * By + ub[3] * Bz + ub[4] * vdotB
                                  + ub[5] * ux + ub[6] * uy + ub[7] * uz;
                divB_bar(idx, 0) = (-dt * powell_dot) * inv_vol;
                if (need_dt_bar) l_dtb -= divB * powell_dot;

                W_bar(idx, 1) = -dt * divB * (ub[4] * Bx + ub[5]);
                W_bar(idx, 2) = -dt * divB * (ub[4] * By + ub[6]);
                W_bar(idx, 3) = -dt * divB * (ub[4] * Bz + ub[7]);
                W_bar(idx, 5) = -dt * divB * (ub[1] + ub[4] * ux);
                W_bar(idx, 6) = -dt * divB * (ub[2] + ub[4] * uy);
                W_bar(idx, 7) = -dt * divB * (ub[3] + ub[4] * uz);
            }
        }, dt_b_upd);

        Kokkos::View<double***> Wp_bar("Wp_bar", nc, 3, nv);
        Kokkos::View<double***> Wm_bar_face("Wm_bar_face", nc, 3, nv);
        int peak_nodes = 0;

        Kokkos::parallel_reduce("adj_rev_riem", nc, KOKKOS_LAMBDA(int idx, int& l_max_nodes) {
            const double face_area[3] = {farea0, farea1, farea2};
            int i, j, k;
            g.coords(idx, i, j, k);
            double z3[3] = {0.0, 0.0, 0.0};
            for (int d = 0; d < active_axes; ++d) {
                int ip = g.idx(i + (d == 0), j + (d == 1), k + (d == 2));
                double f_bar[9];
                for (int v = 0; v < nv; ++v)
                    f_bar[v] = (dt * inv_vol) * (U_bar_base(ip, v) - U_bar_base(idx, v));
                double bn_bar = (c.mhd && c.powell_source)
                    ? (face_area[d] * (divB_bar(idx, 0) - divB_bar(ip, 0)))
                    : 0.0;
                double wl[9], wr[9], wl_bar[9] = {}, wr_bar[9] = {}, A_bar[3] = {}, w_bar[3] = {};
                for (int v = 0; v < nv; ++v) { wl[v] = Wp(idx, d, v); wr[v] = Wm(ip, d, v); }
                double A_vec[3] = {(d == 0) ? face_area[0] : 0.0, (d == 1) ? face_area[1] : 0.0, (d == 2) ? face_area[2] : 0.0};
                int used = RiemannDiff::solve_adjoint(wl, wr, A_vec, z3, f_bar, bn_bar, 0.0, rmask(idx, d), c, wl_bar, wr_bar, A_bar, w_bar);
                if (used > l_max_nodes) l_max_nodes = used;
                for (int v = 0; v < nv; ++v) {
                    Wp_bar(idx, d, v) = wl_bar[v];
                    Wm_bar_face(idx, d, v) = wr_bar[v];
                }
            }
        }, Kokkos::Max<int>(peak_nodes));
        if (peak_riem_nodes_out && peak_nodes > *peak_riem_nodes_out) *peak_riem_nodes_out = peak_nodes;

        Kokkos::View<double***> slopes_bar("slopes_bar", nc, 3, nv);
        double half_dt_b = 0.0;
        Kokkos::parallel_reduce("adj_rev_half", nc, KOKKOS_LAMBDA(int idx, double& l_hdtb) {
            const double dxyz[3] = {dxyz0, dxyz1, dxyz2};
            int i, j, k;
            g.coords(idx, i, j, k);
            double w0[9], sx[9] = {}, sy[9] = {}, sz[9] = {};
            double w0_bar[9] = {}, sx_bar[9] = {}, sy_bar[9] = {}, sz_bar[9] = {};
            for (int v = 0; v < nv; ++v) {
                w0[v] = W(idx, v);
                sx[v] = slopes(idx, 0, v); sy[v] = slopes(idx, 1, v); sz[v] = slopes(idx, 2, v);
            }
            for (int d = 0; d < active_axes; ++d) {
                int im = g.idx(i - (d == 0), j - (d == 1), k - (d == 2));
                double ox = (d == 0) ? (0.5 * dxyz[0]) : 0.0;
                double oy = (d == 1) ? (0.5 * dxyz[1]) : 0.0;
                double oz = (d == 2) ? (0.5 * dxyz[2]) : 0.0;
                double wm_b[9], wp_b[9];
                for (int v = 0; v < nv; ++v) {
                    wm_b[v] = Wm_bar_face(im, d, v);
                    wp_b[v] = Wp_bar(idx, d, v);
                }
                HalfStepDiff::predict_adjoint(w0, sx, sy, sz, wm_b, -ox, -oy, -oz, 0.5 * dt, c, hmm(idx, d),
                                              w0_bar, sx_bar, sy_bar, sz_bar, need_dt_bar ? &l_hdtb : nullptr);
                HalfStepDiff::predict_adjoint(w0, sx, sy, sz, wp_b, +ox, +oy, +oz, 0.5 * dt, c, hmp(idx, d),
                                              w0_bar, sx_bar, sy_bar, sz_bar, need_dt_bar ? &l_hdtb : nullptr);
            }
            for (int v = 0; v < nv; ++v) {
                W_bar(idx, v) += w0_bar[v];
                slopes_bar(idx, 0, v) = sx_bar[v];
                slopes_bar(idx, 1, v) = sy_bar[v];
                slopes_bar(idx, 2, v) = sz_bar[v];
            }
        }, half_dt_b);

        if (dt_bar_out) *dt_bar_out += dt_b_upd + 0.5 * half_dt_b;

        Kokkos::parallel_for("adj_rev_lim_c2p", nc, KOKKOS_LAMBDA(int idx) {
            const double inv_dx[3] = {inv_dx0, inv_dx1, inv_dx2};
            int i, j, k;
            g.coords(idx, i, j, k);
            double wb_tot[9];
            for (int v = 0; v < nv; ++v) wb_tot[v] = W_bar(idx, v);

            for (int d = 0; d < active_axes; ++d) {
                int im  = g.idx(i - (d == 0),     j - (d == 1),     k - (d == 2));
                int ip  = g.idx(i + (d == 0),     j + (d == 1),     k + (d == 2));
                int imm = g.idx(i - 2 * (d == 0), j - 2 * (d == 1), k - 2 * (d == 2));
                int ipp = g.idx(i + 2 * (d == 0), j + 2 * (d == 1), k + 2 * (d == 2));

                for (int v = 0; v < nv; ++v) {
                    double b_m = 0.0, b_0 = 0.0, b_p = 0.0;
                    GradientLimiterDiff::limit_adjoint(W(im, v), W(idx, v), W(ip, v), slopes_bar(idx, d, v),
                                                       inv_dx[d], c.limiter_mode, smask(idx, d, v), b_m, b_0, b_p);
                    wb_tot[v] += b_0;

                    b_m = b_0 = b_p = 0.0;
                    GradientLimiterDiff::limit_adjoint(W(idx, v), W(ip, v), W(ipp, v), slopes_bar(ip, d, v),
                                                       inv_dx[d], c.limiter_mode, smask(ip, d, v), b_m, b_0, b_p);
                    wb_tot[v] += b_m;

                    b_m = b_0 = b_p = 0.0;
                    GradientLimiterDiff::limit_adjoint(W(imm, v), W(im, v), W(idx, v), slopes_bar(im, d, v),
                                                       inv_dx[d], c.limiter_mode, smask(im, d, v), b_m, b_0, b_p);
                    wb_tot[v] += b_p;
                }
            }

            double u_in[9], ub_out[9];
            for (int v = 0; v < nv; ++v) { u_in[v] = U_h(idx, v); ub_out[v] = U_bar_base(idx, v); }
            PrimConsDiff::cons_to_prim_adjoint(u_in, wb_tot, ub_out, pmask(idx), c);
            for (int v = 0; v < nv; ++v) U_h_bar(idx, v) = ub_out[v];
        });
        Kokkos::fence();
    }

    // Full Strang-Split Step (with Fixed, AdaptiveStopGrad, or AdaptiveDiff dt!)
    double step_forward(const Kokkos::View<const double**>& U, double dt_fixed,
                        const Kokkos::View<double**>& U_next, CartesianStepTape* tape_ptr = nullptr,
                        double t_in = 0.0) const
    {
        const int nc = grid.ncells(), nv = nvar();
        const bool coupled = is_coupled();
        CartesianStepTape local_tape;
        if (!tape_ptr) {
            local_tape = CartesianStepTape(nc, nv, coupled);
            tape_ptr = &local_tape;
        }
        tape_ptr->t_in = t_in;
        Kokkos::deep_copy(tape_ptr->U_in, U);

        double dt = dt_fixed;
        if (cfg.dt_mode != DtMode::Fixed) {
            dt = compute_cfl_dt(U, t_in, tape_ptr->cfl_argmax_cell, tape_ptr->cfl_max_rate, tape_ptr->cfl_mask);
        }
        tape_ptr->dt = dt;

        if (!coupled) {
            hydro_step_forward(U, dt, U_next, *tape_ptr);
        } else {
            if (static_cast<int>(tape_ptr->U_mid.extent(0)) != nc) {
                tape_ptr->U_mid = Kokkos::View<double**>("diff_U_mid", nc, nv);
                tape_ptr->U_post_hydro = Kokkos::View<double**>("diff_U_post_h", nc, nv);
            }
            half_sources_forward(U, 0.5 * dt, tape_ptr->U_mid);
            hydro_step_forward(tape_ptr->U_mid, dt, tape_ptr->U_post_hydro, *tape_ptr);
            half_sources_forward(tape_ptr->U_post_hydro, 0.5 * dt, U_next);
        }
        return dt;
    }

    // Full Strang-Split Tangent Step (threads d_t and dfb for AdaptiveDiff & coupled feedback!)
    void step_tangent(const CartesianStepTape& tape, const Kokkos::View<const double**>& dU,
                      const Kokkos::View<double**>& dU_next,
                      const FeedbackParams& dfb = {}, double dt_in_tangent = 0.0,
                      double* dt_out_tangent = nullptr) const
    {
        const int nc = grid.ncells(), nv = nvar();
        const double dt = tape.dt;
        double d_dt = 0.0;

        if (cfg.dt_mode == DtMode::AdaptiveDiff) {
            if (tape.cfl_mask & (1u << 1)) {
                // Clamped to t_end - t_in: d(dt) = -d(t_in)
                d_dt = -dt_in_tangent;
            } else if (!(tape.cfl_mask & (1u << 0))) {
                auto h_U = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), tape.U_in);
                auto h_dU = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dU);
                if (cfg.smooth_cfl_beta > 0.0) {
                    // Smooth log-sum-exp CFL tangent: d(LSE) = sum_i softmax_i * d(lambda_i)
                    const double beta = cfg.smooth_cfl_beta;
                    std::vector<double> lam_v(nc), dlam_v(nc);
                    double m_r = -1e300;
                    const int active_axes = (cfg.dim == 3 && grid.nz > 1) ? 3 : 2;
                    for (int i = 0; i < nc; ++i) {
                        double u[9], w[9]; Dual ud[9];
                        for (int v = 0; v < nv; ++v) { u[v] = h_U(i, v); ud[v] = Dual(h_U(i, v), h_dU(i, v)); }
                        uint32_t pm = PrimConsDiff::cons_to_prim(u, w, cfg);
                        uint32_t cm = 0u;
                        for (int d = 0; d < active_axes; ++d) {
                            if (w[1 + d] >= 0.0) cm |= (1u << (2 + d));
                            if (cfg.mhd) {
                                double Bn = w[5 + d], Bt1 = w[5 + ((d + 1) % 3)], Bt2 = w[5 + ((d + 2) % 3)];
                                double a2 = cfg.gamma * w[4] / w[0], Bt2_r = (Bt1 * Bt1 + Bt2 * Bt2) / w[0];
                                double B2 = (Bn * Bn) / w[0] + Bt2_r, sum = a2 + B2, diff = a2 - B2;
                                if (diff * diff + 4.0 * a2 * Bt2_r > 1e-26 * sum * sum) cm |= (1u << (5 + d));
                            }
                        }
                        Dual lv = cell_cfl_rate_t(ud, pm, cm, grid, cfg);
                        lam_v[i] = lv.v; dlam_v[i] = lv.d;
                        if (lv.v > m_r) m_r = lv.v;
                    }
                    double sum_w = 0.0, num_d = 0.0;
                    for (int i = 0; i < nc; ++i) {
                        double wi = std::exp(beta * (lam_v[i] - m_r));
                        sum_w += wi; num_d += wi * dlam_v[i];
                    }
                    double lse = m_r + std::log(sum_w) / beta;
                    double dlse = num_d / sum_w;
                    d_dt = -(dt / lse) * dlse;
                } else {
                    int idx = tape.cfl_argmax_cell;
                    double u[9];
                    Dual ud[9];
                    for (int v = 0; v < nv; ++v) { u[v] = h_U(idx, v); ud[v] = Dual(h_U(idx, v), h_dU(idx, v)); }
                    uint32_t pm = PrimConsDiff::branches_cons_to_prim(u, cfg);
                    Dual lam = cell_cfl_rate_t(ud, pm, tape.cfl_mask, grid, cfg);
                    d_dt = -(dt / lam.v) * lam.d;
                }
            }
        }
        if (dt_out_tangent) *dt_out_tangent = dt_in_tangent + d_dt;

        if (!is_coupled()) {
            hydro_step_tangent(tape, tape.U_in, dU, dt, d_dt, dU_next);
        } else {
            Kokkos::View<double**> U_mid_t("tm_u", nc, nv), dU_mid("tm_du", nc, nv);
            Kokkos::View<double**> dU_post_h("tm_dph", nc, nv), U_end_t("tm_ue", nc, nv);
            half_sources_tangent(tape.U_in, dU, dfb, 0.5 * dt, 0.5 * d_dt, U_mid_t, dU_mid);
            hydro_step_tangent(tape, tape.U_mid, dU_mid, dt, d_dt, dU_post_h);
            half_sources_tangent(tape.U_post_hydro, dU_post_h, dfb, 0.5 * dt, 0.5 * d_dt, U_end_t, dU_next);
        }
    }

    // Full Strang-Split Reverse-Mode Adjoint Step (returns U_bar, fb_bar, t_in_bar!)
    void step_adjoint(const CartesianStepTape& tape, const Kokkos::View<const double**>& U_next_bar,
                      const Kokkos::View<double**>& U_bar,
                      FeedbackParams* fb_bar = nullptr, double t_next_bar = 0.0,
                      double* t_in_bar_out = nullptr, int* peak_riem_nodes_out = nullptr) const
    {
        const int nc = grid.ncells(), nv = nvar();
        const double dt = tape.dt;
        const bool diff_dt = (cfg.dt_mode == DtMode::AdaptiveDiff);
        double dt_bar = diff_dt ? t_next_bar : 0.0;

        if (!is_coupled()) {
            hydro_step_adjoint(tape, tape.U_in, dt, U_next_bar, U_bar,
                               diff_dt ? &dt_bar : nullptr, peak_riem_nodes_out);
        } else {
            Kokkos::View<double**> bar_ph("sa_bph", nc, nv), bar_mid("sa_bmid", nc, nv);
            double hdt_b2 = 0.0, hdt_b1 = 0.0;
            half_sources_adjoint(tape.U_post_hydro, 0.5 * dt, U_next_bar, bar_ph,
                                 fb_bar, diff_dt ? &hdt_b2 : nullptr);
            hydro_step_adjoint(tape, tape.U_mid, dt, bar_ph, bar_mid,
                               diff_dt ? &dt_bar : nullptr, peak_riem_nodes_out);
            half_sources_adjoint(tape.U_in, 0.5 * dt, bar_mid, U_bar,
                                 fb_bar, diff_dt ? &hdt_b1 : nullptr);
            if (diff_dt) dt_bar += 0.5 * (hdt_b1 + hdt_b2);
        }

        double t_in_bar = t_next_bar;
        if (diff_dt) {
            if (tape.cfl_mask & (1u << 1)) {
                // dt = t_end - t_in -> t_in_bar -= dt_bar
                t_in_bar -= dt_bar;
            } else if (!(tape.cfl_mask & (1u << 0))) {
                auto h_U = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), tape.U_in);
                auto h_Ub = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U_bar);
                if (cfg.smooth_cfl_beta > 0.0) {
                    const double beta = cfg.smooth_cfl_beta;
                    const int active_axes = (cfg.dim == 3 && grid.nz > 1) ? 3 : 2;
                    std::vector<double> lam_v(nc);
                    std::vector<uint32_t> pm_v(nc), cm_v(nc);
                    double m_r = -1e300;
                    for (int i = 0; i < nc; ++i) {
                        double u[9], w[9];
                        for (int v = 0; v < nv; ++v) u[v] = h_U(i, v);
                        pm_v[i] = PrimConsDiff::cons_to_prim(u, w, cfg);
                        uint32_t cm = 0u;
                        for (int d = 0; d < active_axes; ++d) {
                            if (w[1 + d] >= 0.0) cm |= (1u << (2 + d));
                            if (cfg.mhd) {
                                double Bn = w[5 + d], Bt1 = w[5 + ((d + 1) % 3)], Bt2 = w[5 + ((d + 2) % 3)];
                                double a2 = cfg.gamma * w[4] / w[0], Bt2_r = (Bt1 * Bt1 + Bt2 * Bt2) / w[0];
                                double B2 = (Bn * Bn) / w[0] + Bt2_r, sum = a2 + B2, diff = a2 - B2;
                                if (diff * diff + 4.0 * a2 * Bt2_r > 1e-26 * sum * sum) cm |= (1u << (5 + d));
                            }
                        }
                        cm_v[i] = cm;
                        lam_v[i] = cell_cfl_rate_t(u, pm_v[i], cm, grid, cfg);
                        if (lam_v[i] > m_r) m_r = lam_v[i];
                    }
                    double sum_w = 0.0;
                    for (int i = 0; i < nc; ++i) sum_w += std::exp(beta * (lam_v[i] - m_r));
                    double lse = m_r + std::log(sum_w) / beta;
                    double lse_bar = -dt_bar * (dt / lse);
                    for (int i = 0; i < nc; ++i) {
                        double wi = std::exp(beta * (lam_v[i] - m_r)) / sum_w;
                        double lam_bar = lse_bar * wi;
                        if (std::abs(lam_bar) < 1e-30) continue;
                        LocalTape<128> cfl_tape;
                        TVar<128> ut[9];
                        for (int v = 0; v < nv; ++v) ut[v] = TVar<128>(&cfl_tape, h_U(i, v), true);
                        TVar<128> lam = cell_cfl_rate_t(ut, pm_v[i], cm_v[i], grid, cfg);
                        int oidx = lam.idx; double bbuf[128];
                        cfl_tape.reverse(&oidx, &lam_bar, 1, bbuf);
                        for (int v = 0; v < nv; ++v) h_Ub(i, v) += bbuf[ut[v].idx];
                    }
                } else {
                    int idx = tape.cfl_argmax_cell;
                    double u[9];
                    for (int v = 0; v < nv; ++v) u[v] = h_U(idx, v);
                    uint32_t pm = PrimConsDiff::branches_cons_to_prim(u, cfg);
                    LocalTape<128> cfl_tape;
                    TVar<128> ut[9];
                    for (int v = 0; v < nv; ++v) ut[v] = TVar<128>(&cfl_tape, u[v], true);
                    TVar<128> lam = cell_cfl_rate_t(ut, pm, tape.cfl_mask, grid, cfg);
                    double lam_bar = -dt_bar * (dt / lam.v);
                    int oidx = lam.idx;
                    double bbuf[128];
                    cfl_tape.reverse(&oidx, &lam_bar, 1, bbuf);
                    for (int v = 0; v < nv; ++v) h_Ub(idx, v) += bbuf[ut[v].idx];
                }
                Kokkos::deep_copy(U_bar, h_Ub);
            }
        }
        if (t_in_bar_out) *t_in_bar_out = t_in_bar;
    }

    // Full-tape K-step rollout (supports Fixed, AdaptiveStopGrad, AdaptiveDiff, and optional t_end!)
    void rollout_forward_with_tape(const Kokkos::View<const double**>& U0, int steps, double dt_fixed,
                                   const Kokkos::View<double**>& UK,
                                   std::vector<CartesianStepTape>& tapes,
                                   double* t_final_out = nullptr) const
    {
        const int nc = grid.ncells(), nv = nvar();
        const bool coupled = is_coupled();
        tapes.clear();
        tapes.reserve(steps);
        Kokkos::View<double**> cur("cur", nc, nv), nxt("nxt", nc, nv);
        Kokkos::deep_copy(cur, U0);
        double t = 0.0;
        for (int s = 0; s < steps; ++s) {
            if (cfg.dt_mode != DtMode::Fixed && cfg.t_end > 0.0 && t >= cfg.t_end - 1e-14) break;
            tapes.emplace_back(nc, nv, coupled);
            double dt_used = step_forward(cur, dt_fixed, nxt, &tapes.back(), t);
            t += dt_used;
            Kokkos::deep_copy(cur, nxt);
        }
        Kokkos::deep_copy(UK, cur);
        if (t_final_out) *t_final_out = t;
    }

    void rollout_adjoint_from_tape(const std::vector<CartesianStepTape>& tapes,
                                   const Kokkos::View<const double**>& UK_bar,
                                   const Kokkos::View<double**>& U0_bar,
                                   FeedbackParams* fb_bar = nullptr,
                                   int* peak_riem_nodes_out = nullptr) const
    {
        const int nc = grid.ncells(), nv = nvar();
        Kokkos::View<double**> cur_b("cur_b", nc, nv), prev_b("prev_b", nc, nv);
        Kokkos::deep_copy(cur_b, UK_bar);
        double t_bar = 0.0;
        for (int s = static_cast<int>(tapes.size()) - 1; s >= 0; --s) {
            double t_in_b = 0.0;
            step_adjoint(tapes[s], cur_b, prev_b, fb_bar, t_bar, &t_in_b, peak_riem_nodes_out);
            t_bar = t_in_b;
            Kokkos::deep_copy(cur_b, prev_b);
        }
        Kokkos::deep_copy(U0_bar, cur_b);
    }

    // Griewank & Walther Revolve Binomial-Checkpointed Adjoint Rollout:
    // Works for BOTH Fixed AND AdaptiveDiff / Coupled Self-Gravity + Feedback rollouts!
    void rollout_adjoint_revolve(const Kokkos::View<const double**>& U0, int max_steps, double dt_fixed,
                                 int max_snaps,
                                 const Kokkos::View<double**>& UK_out,
                                 const Kokkos::View<const double**>& UK_bar,
                                 const Kokkos::View<double**>& U0_bar,
                                 int* forward_evals_out = nullptr,
                                 FeedbackParams* fb_bar = nullptr) const
    {
        const int nc = grid.ncells(), nv = nvar();
        const bool coupled = is_coupled();
        if (max_steps <= 0) {
            Kokkos::deep_copy(UK_out, U0);
            Kokkos::deep_copy(U0_bar, UK_bar);
            if (forward_evals_out) *forward_evals_out = 0;
            return;
        }
        const int S = std::max(1, max_snaps);
        struct Snap {
            int step = -1;
            double t = 0.0;
            Kokkos::View<double**> U;
        };
        std::vector<Snap> snaps;
        snaps.reserve(S);
        snaps.push_back({0, 0.0, Kokkos::View<double**>("rev_snap_0", nc, nv)});
        Kokkos::deep_copy(snaps[0].U, U0);

        int fwd_count = 0;
        Kokkos::View<double**> work_a("rev_a", nc, nv), work_b("rev_b", nc, nv);

        // Initial forward sweep: compute UK_out, actual step count `actual_steps`, and populate binomial checkpoints
        int cur_step = 0;
        double cur_t = 0.0;
        Kokkos::deep_copy(work_a, U0);
        while (cur_step < max_steps) {
            if (cfg.dt_mode != DtMode::Fixed && cfg.t_end > 0.0 && cur_t >= cfg.t_end - 1e-14) break;
            int slots_left = S - static_cast<int>(snaps.size());
            int rem = max_steps - cur_step;
            int jump = (slots_left > 0 && rem > 1) ? RevolveSchedule::choose_jump(rem, slots_left + 1) : rem;
            if (jump < 1) jump = 1;
            bool hit_end = false;
            for (int m = 0; m < jump; ++m) {
                if (cfg.dt_mode != DtMode::Fixed && cfg.t_end > 0.0 && cur_t >= cfg.t_end - 1e-14) { hit_end = true; break; }
                double dt_u = step_forward(work_a, dt_fixed, work_b, nullptr, cur_t);
                Kokkos::deep_copy(work_a, work_b);
                cur_t += dt_u;
                ++cur_step;
                ++fwd_count;
            }
            if (hit_end) break;
            if (cur_step < max_steps && static_cast<int>(snaps.size()) < S) {
                if (!(cfg.dt_mode != DtMode::Fixed && cfg.t_end > 0.0 && cur_t >= cfg.t_end - 1e-14)) {
                    Kokkos::View<double**> sU("rev_snap", nc, nv);
                    Kokkos::deep_copy(sU, work_a);
                    snaps.push_back({cur_step, cur_t, sU});
                }
            }
        }
        const int actual_steps = cur_step;
        Kokkos::deep_copy(UK_out, work_a);

        // Reverse sweep using Revolve binomial checkpointing
        Kokkos::View<double**> bar_cur("rev_bar_cur", nc, nv), bar_prev("rev_bar_prev", nc, nv);
        Kokkos::deep_copy(bar_cur, UK_bar);
        CartesianStepTape one_tape(nc, nv, coupled);
        double t_bar = 0.0;

        for (int target = actual_steps - 1; target >= 0; --target) {
            while (snaps.back().step > target) snaps.pop_back();
            int s_step = snaps.back().step;
            double s_t = snaps.back().t;
            Kokkos::deep_copy(work_a, snaps.back().U);
            while (s_step < target) {
                int slots_left = S - static_cast<int>(snaps.size());
                int rem = (target + 1) - s_step;
                int jump = (slots_left > 0 && rem > 1) ? RevolveSchedule::choose_jump(rem, slots_left + 1) : (target - s_step);
                if (jump < 1) jump = 1;
                if (s_step + jump > target) jump = target - s_step;
                for (int m = 0; m < jump; ++m) {
                    double dt_u = step_forward(work_a, dt_fixed, work_b, nullptr, s_t);
                    Kokkos::deep_copy(work_a, work_b);
                    s_t += dt_u;
                    ++s_step;
                    ++fwd_count;
                }
                if (s_step < target && static_cast<int>(snaps.size()) < S) {
                    Kokkos::View<double**> sU("rev_snap_sub", nc, nv);
                    Kokkos::deep_copy(sU, work_a);
                    snaps.push_back({s_step, s_t, sU});
                }
            }
            step_forward(work_a, dt_fixed, work_b, &one_tape, s_t);
            ++fwd_count;
            double t_in_b = 0.0;
            step_adjoint(one_tape, bar_cur, bar_prev, fb_bar, t_bar, &t_in_b);
            t_bar = t_in_b;
            Kokkos::deep_copy(bar_cur, bar_prev);
            if (snaps.back().step == target && snaps.size() > 1) snaps.pop_back();
        }
        Kokkos::deep_copy(U0_bar, bar_cur);
        if (forward_evals_out) *forward_evals_out = fwd_count;
    }
};

// ============================================================================
// 9. Moving / Static Unstructured Meshless MFM & MFV Differentiable Engine
//    Supports FIXED OR ADAPTIVE smoothing lengths h_i({x}) via Implicit Function
//    Theorem! Evolves (x_i, Q_i) with full dA_{ij}/dx_k, dV_i/dx_k, dh_i/dx_k!
// ============================================================================
struct MeshlessStepTape {
    int N = 0;
    int nvar = 5;
    double dt = 0.0;
    std::vector<double> x_in;
    std::vector<double> Q_in;
    std::vector<double> h_i;      // [N] per-particle smoothing length (fixed or adaptive!)
    std::vector<double> V_cell;
    std::vector<double> B_mat;
    std::vector<double> W_prim;
    std::vector<double> w_gen;
    std::vector<uint32_t> pmask;
    std::vector<uint8_t> in_i;    // [N*N] 1 if r_{ij} < h_i
    std::vector<uint32_t> rmask;  // [N*N] for active i < j pairs
};

class MeshlessDiffSolver {
public:
    int N = 0;
    double Lbox[3] = {1.0, 1.0, 1.0};
    double h_smooth = 0.25;
    bool moving_generators = true;
    bool adaptive_h = false;
    double N_ngb_target = 6.0;
    DiffConfig cfg;

    MeshlessDiffSolver(int n_part, double Lx, double Ly, double Lz, double h, bool moving, DiffConfig c,
                       bool use_adaptive_h = false, double n_ngb_tgt = 6.0)
        : N(n_part), h_smooth(h), moving_generators(moving), adaptive_h(use_adaptive_h),
          N_ngb_target(n_ngb_tgt), cfg(c)
    {
        Lbox[0] = Lx; Lbox[1] = Ly; Lbox[2] = Lz;
    }

    int nvar() const { return cfg.mhd ? 9 : 5; }

    inline double min_img(double d, int axis) const {
        double L = Lbox[axis];
        return d - L * std::floor(d / L + 0.5);
    }

    void step_forward(const double* x_in, const double* Q_in, double dt,
                      double* x_out, double* Q_out, MeshlessStepTape* tape_ptr = nullptr) const
    {
        const int nv = nvar();
        MeshlessStepTape local_tape;
        if (!tape_ptr) tape_ptr = &local_tape;
        auto& tp = *tape_ptr;
        tp.N = N; tp.nvar = nv; tp.dt = dt;
        tp.x_in.assign(x_in, x_in + 3 * N);
        tp.Q_in.assign(Q_in, Q_in + nv * N);
        tp.h_i.assign(N, h_smooth);
        tp.V_cell.assign(N, 0.0);
        tp.B_mat.assign(9 * N, 0.0);
        tp.W_prim.assign(nv * N, 0.0);
        tp.w_gen.assign(3 * N, 0.0);
        tp.pmask.assign(N, 0u);
        tp.in_i.assign(N * N, 0u);
        tp.rmask.assign(N * N, 0u);

        std::vector<std::array<double, 3>> dx_all(N);
        std::vector<uint8_t> mask_all(N);

        // 1. Optional adaptive h_i({x}), then kernel volumes V_i and shape matrices B_i
        for (int i = 0; i < N; ++i) {
            int M_all = 0;
            for (int j = 0; j < N; ++j) {
                if (j == i) continue;
                dx_all[M_all][0] = min_img(x_in[3 * j + 0] - x_in[3 * i + 0], 0);
                dx_all[M_all][1] = min_img(x_in[3 * j + 1] - x_in[3 * i + 1], 1);
                dx_all[M_all][2] = (cfg.dim == 3) ? min_img(x_in[3 * j + 2] - x_in[3 * i + 2], 2) : 0.0;
                ++M_all;
            }
            double hi = adaptive_h
                ? MeshlessGeometryDiff::solve_adaptive_h(M_all, reinterpret_cast<const double(*)[3]>(dx_all.data()),
                                                         cfg.dim, N_ngb_target, h_smooth)
                : h_smooth;
            tp.h_i[i] = hi;

            int m_idx = 0;
            for (int j = 0; j < N; ++j) {
                if (j == i) continue;
                double r2 = dx_all[m_idx][0] * dx_all[m_idx][0] + dx_all[m_idx][1] * dx_all[m_idx][1]
                          + dx_all[m_idx][2] * dx_all[m_idx][2];
                uint8_t inside = (r2 < hi * hi) ? 1u : 0u;
                tp.in_i[i * N + j] = inside;
                mask_all[m_idx] = inside;
                ++m_idx;
            }
            double Vi = 0.0, Bi[3][3] = {};
            MeshlessGeometryDiff::cell_volume_and_matrix(M_all, reinterpret_cast<const double(*)[3]>(dx_all.data()),
                                                         mask_all.data(), hi, cfg.dim, Vi, Bi);
            tp.V_cell[i] = Vi;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) tp.B_mat[9 * i + 3 * a + b] = Bi[a][b];

            double U_loc[9], W_loc[9];
            double invV = 1.0 / Vi;
            for (int v = 0; v < nv; ++v) U_loc[v] = Q_in[nv * i + v] * invV;
            tp.pmask[i] = PrimConsDiff::cons_to_prim(U_loc, W_loc, cfg);
            for (int v = 0; v < nv; ++v) tp.W_prim[nv * i + v] = W_loc[v];
            if (moving_generators) {
                tp.w_gen[3 * i + 0] = W_loc[1];
                tp.w_gen[3 * i + 1] = W_loc[2];
                tp.w_gen[3 * i + 2] = (cfg.dim == 3) ? W_loc[3] : 0.0;
            }
        }

        // 2. Pairwise antisymmetric face fluxes & Powell divB
        for (int k = 0; k < nv * N; ++k) Q_out[k] = Q_in[k];
        std::vector<double> divB_V(N, 0.0);

        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                bool ii = tp.in_i[i * N + j] != 0u;
                bool jj = tp.in_i[j * N + i] != 0u;
                if (!ii && !jj) continue;
                double dx[3] = {
                    min_img(x_in[3 * j + 0] - x_in[3 * i + 0], 0),
                    min_img(x_in[3 * j + 1] - x_in[3 * i + 1], 1),
                    (cfg.dim == 3) ? min_img(x_in[3 * j + 2] - x_in[3 * i + 2], 2) : 0.0
                };
                double Bi[3][3], Bj[3][3], A_ij[3];
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) {
                        Bi[a][b] = tp.B_mat[9 * i + 3 * a + b];
                        Bj[a][b] = tp.B_mat[9 * j + 3 * a + b];
                    }
                MeshlessGeometryDiff::effective_face_area(dx, tp.V_cell[i], Bi, tp.h_i[i],
                                                          tp.V_cell[j], Bj, tp.h_i[j], cfg.dim, ii, jj, A_ij);
                double area2 = A_ij[0] * A_ij[0] + A_ij[1] * A_ij[1] + A_ij[2] * A_ij[2];
                if (area2 < 1e-28) continue;

                double w_face[3] = {
                    0.5 * (tp.w_gen[3 * i + 0] + tp.w_gen[3 * j + 0]),
                    0.5 * (tp.w_gen[3 * i + 1] + tp.w_gen[3 * j + 1]),
                    0.5 * (tp.w_gen[3 * i + 2] + tp.w_gen[3 * j + 2])
                };
                double F_ij[9] = {}, bnf = 0.0, unf = 0.0;
                tp.rmask[i * N + j] = RiemannDiff::solve(&tp.W_prim[nv * i], &tp.W_prim[nv * j],
                                                         A_ij, w_face, cfg, F_ij, bnf, unf);
                for (int v = 0; v < nv; ++v) {
                    Q_out[nv * i + v] -= dt * F_ij[v];
                    Q_out[nv * j + v] += dt * F_ij[v];
                }
                if (cfg.mhd) {
                    double area = std::sqrt(area2);
                    divB_V[i] += area * bnf;
                    divB_V[j] -= area * bnf;
                }
            }
        }

        const double psi_damp = (cfg.mhd && cfg.dedner_damping)
            ? std::exp(-dt * cfg.ch_dedner * cfg.cp2_ratio / h_smooth)
            : 1.0;

        for (int i = 0; i < N; ++i) {
            if (cfg.mhd && cfg.powell_source) {
                const double* Wi = &tp.W_prim[nv * i];
                double dBV = divB_V[i];
                double vdotB = Wi[1] * Wi[5] + Wi[2] * Wi[6] + Wi[3] * Wi[7];
                Q_out[nv * i + 1] -= dt * dBV * Wi[5];
                Q_out[nv * i + 2] -= dt * dBV * Wi[6];
                Q_out[nv * i + 3] -= dt * dBV * Wi[7];
                Q_out[nv * i + 4] -= dt * dBV * vdotB;
                Q_out[nv * i + 5] -= dt * dBV * Wi[1];
                Q_out[nv * i + 6] -= dt * dBV * Wi[2];
                Q_out[nv * i + 7] -= dt * dBV * Wi[3];
            }
            if (cfg.mhd) Q_out[nv * i + 8] *= psi_damp;

            x_out[3 * i + 0] = x_in[3 * i + 0] + dt * tp.w_gen[3 * i + 0];
            x_out[3 * i + 1] = x_in[3 * i + 1] + dt * tp.w_gen[3 * i + 1];
            x_out[3 * i + 2] = x_in[3 * i + 2] + ((cfg.dim == 3) ? (dt * tp.w_gen[3 * i + 2]) : 0.0);
        }
    }

    void step_tangent(const MeshlessStepTape& tp, const double* dx_in, const double* dQ_in,
                      double* dx_out, double* dQ_out) const
    {
        const int nv = tp.nvar;
        const double dt = tp.dt;
        std::vector<double> dh(N, 0.0), dV(N, 0.0), dB(9 * N, 0.0), dW(nv * N, 0.0), dw_gen(3 * N, 0.0);
        std::vector<std::array<double, 3>> dx_all(N), ddx_all(N);
        std::vector<uint8_t> mask_all(N);

        for (int i = 0; i < N; ++i) {
            int M_all = 0;
            for (int j = 0; j < N; ++j) {
                if (j == i) continue;
                dx_all[M_all][0] = min_img(tp.x_in[3 * j + 0] - tp.x_in[3 * i + 0], 0);
                dx_all[M_all][1] = min_img(tp.x_in[3 * j + 1] - tp.x_in[3 * i + 1], 1);
                dx_all[M_all][2] = (cfg.dim == 3) ? min_img(tp.x_in[3 * j + 2] - tp.x_in[3 * i + 2], 2) : 0.0;
                ddx_all[M_all][0] = dx_in[3 * j + 0] - dx_in[3 * i + 0];
                ddx_all[M_all][1] = dx_in[3 * j + 1] - dx_in[3 * i + 1];
                ddx_all[M_all][2] = (cfg.dim == 3) ? (dx_in[3 * j + 2] - dx_in[3 * i + 2]) : 0.0;
                mask_all[M_all] = tp.in_i[i * N + j];
                ++M_all;
            }
            double dhi = adaptive_h
                ? MeshlessGeometryDiff::adaptive_h_tangent(
                      M_all, reinterpret_cast<const double(*)[3]>(dx_all.data()),
                      reinterpret_cast<const double(*)[3]>(ddx_all.data()), cfg.dim, tp.h_i[i])
                : 0.0;
            dh[i] = dhi;

            double Vi = 0.0, dVi = 0.0, Bi[3][3] = {}, dBi[3][3] = {};
            MeshlessGeometryDiff::cell_volume_and_matrix_tangent(
                M_all, reinterpret_cast<const double(*)[3]>(dx_all.data()),
                reinterpret_cast<const double(*)[3]>(ddx_all.data()),
                mask_all.data(), tp.h_i[i], dhi, cfg.dim, Vi, dVi, Bi, dBi);
            dV[i] = dVi;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) dB[9 * i + 3 * a + b] = dBi[a][b];

            double U_l[9], dU_l[9], W_l[9], dW_l[9];
            double invV = 1.0 / Vi;
            for (int v = 0; v < nv; ++v) {
                U_l[v]  = tp.Q_in[nv * i + v] * invV;
                dU_l[v] = (dQ_in[nv * i + v] - U_l[v] * dVi) * invV;
            }
            PrimConsDiff::cons_to_prim_tangent(U_l, dU_l, W_l, dW_l, tp.pmask[i], cfg);
            for (int v = 0; v < nv; ++v) dW[nv * i + v] = dW_l[v];
            if (moving_generators) {
                dw_gen[3 * i + 0] = dW_l[1];
                dw_gen[3 * i + 1] = dW_l[2];
                dw_gen[3 * i + 2] = (cfg.dim == 3) ? dW_l[3] : 0.0;
            }
        }

        for (int k = 0; k < nv * N; ++k) dQ_out[k] = dQ_in[k];
        std::vector<double> divB_V(N, 0.0), ddivB_V(N, 0.0);

        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                bool ii = tp.in_i[i * N + j] != 0u;
                bool jj = tp.in_i[j * N + i] != 0u;
                if (!ii && !jj) continue;
                double dx[3] = {
                    min_img(tp.x_in[3 * j + 0] - tp.x_in[3 * i + 0], 0),
                    min_img(tp.x_in[3 * j + 1] - tp.x_in[3 * i + 1], 1),
                    (cfg.dim == 3) ? min_img(tp.x_in[3 * j + 2] - tp.x_in[3 * i + 2], 2) : 0.0
                };
                double ddx[3] = {
                    dx_in[3 * j + 0] - dx_in[3 * i + 0],
                    dx_in[3 * j + 1] - dx_in[3 * i + 1],
                    (cfg.dim == 3) ? (dx_in[3 * j + 2] - dx_in[3 * i + 2]) : 0.0
                };
                double Bi[3][3], dBi[3][3], Bj[3][3], dBj[3][3], A_ij[3], dA_ij[3];
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) {
                        Bi[a][b] = tp.B_mat[9 * i + 3 * a + b]; dBi[a][b] = dB[9 * i + 3 * a + b];
                        Bj[a][b] = tp.B_mat[9 * j + 3 * a + b]; dBj[a][b] = dB[9 * j + 3 * a + b];
                    }
                MeshlessGeometryDiff::effective_face_area_tangent(
                    dx, ddx, tp.V_cell[i], dV[i], Bi, dBi, tp.h_i[i], dh[i],
                    tp.V_cell[j], dV[j], Bj, dBj, tp.h_i[j], dh[j], cfg.dim, ii, jj, A_ij, dA_ij);
                double area2 = A_ij[0] * A_ij[0] + A_ij[1] * A_ij[1] + A_ij[2] * A_ij[2];
                if (area2 < 1e-28) continue;

                double wf[3] = {
                    0.5 * (tp.w_gen[3 * i + 0] + tp.w_gen[3 * j + 0]),
                    0.5 * (tp.w_gen[3 * i + 1] + tp.w_gen[3 * j + 1]),
                    0.5 * (tp.w_gen[3 * i + 2] + tp.w_gen[3 * j + 2])
                };
                double dwf[3] = {
                    0.5 * (dw_gen[3 * i + 0] + dw_gen[3 * j + 0]),
                    0.5 * (dw_gen[3 * i + 1] + dw_gen[3 * j + 1]),
                    0.5 * (dw_gen[3 * i + 2] + dw_gen[3 * j + 2])
                };
                double F_ij[9], dF_ij[9], bnf = 0.0, dbnf = 0.0, unf = 0.0, dunf = 0.0;
                RiemannDiff::solve_tangent(&tp.W_prim[nv * i], &tp.W_prim[nv * j], A_ij, wf,
                                           &dW[nv * i], &dW[nv * j], dA_ij, dwf,
                                           tp.rmask[i * N + j], cfg, F_ij, dF_ij, bnf, dbnf, unf, dunf);
                for (int v = 0; v < nv; ++v) {
                    dQ_out[nv * i + v] -= dt * dF_ij[v];
                    dQ_out[nv * j + v] += dt * dF_ij[v];
                }
                if (cfg.mhd) {
                    double area = std::sqrt(area2);
                    double darea = (A_ij[0] * dA_ij[0] + A_ij[1] * dA_ij[1] + A_ij[2] * dA_ij[2]) / area;
                    divB_V[i]  += area * bnf; divB_V[j]  -= area * bnf;
                    ddivB_V[i] += darea * bnf + area * dbnf;
                    ddivB_V[j] -= darea * bnf + area * dbnf;
                }
            }
        }

        const double psi_damp = (cfg.mhd && cfg.dedner_damping)
            ? std::exp(-dt * cfg.ch_dedner * cfg.cp2_ratio / h_smooth)
            : 1.0;

        for (int i = 0; i < N; ++i) {
            if (cfg.mhd && cfg.powell_source) {
                const double* Wi = &tp.W_prim[nv * i];
                const double* dWi = &dW[nv * i];
                double dBV = divB_V[i], ddBV = ddivB_V[i];
                double vdotB = Wi[1] * Wi[5] + Wi[2] * Wi[6] + Wi[3] * Wi[7];
                double dvdotB = dWi[1] * Wi[5] + Wi[1] * dWi[5] + dWi[2] * Wi[6] + Wi[2] * dWi[6] + dWi[3] * Wi[7] + Wi[3] * dWi[7];
                dQ_out[nv * i + 1] -= dt * (ddBV * Wi[5] + dBV * dWi[5]);
                dQ_out[nv * i + 2] -= dt * (ddBV * Wi[6] + dBV * dWi[6]);
                dQ_out[nv * i + 3] -= dt * (ddBV * Wi[7] + dBV * dWi[7]);
                dQ_out[nv * i + 4] -= dt * (ddBV * vdotB + dBV * dvdotB);
                dQ_out[nv * i + 5] -= dt * (ddBV * Wi[1] + dBV * dWi[1]);
                dQ_out[nv * i + 6] -= dt * (ddBV * Wi[2] + dBV * dWi[2]);
                dQ_out[nv * i + 7] -= dt * (ddBV * Wi[3] + dBV * dWi[3]);
            }
            if (cfg.mhd) dQ_out[nv * i + 8] *= psi_damp;

            dx_out[3 * i + 0] = dx_in[3 * i + 0] + dt * dw_gen[3 * i + 0];
            dx_out[3 * i + 1] = dx_in[3 * i + 1] + dt * dw_gen[3 * i + 1];
            dx_out[3 * i + 2] = dx_in[3 * i + 2] + ((cfg.dim == 3) ? (dt * dw_gen[3 * i + 2]) : 0.0);
        }
    }

    void step_adjoint(const MeshlessStepTape& tp, const double* x_out_bar, const double* Q_out_bar,
                      double* x_in_bar, double* Q_in_bar) const
    {
        const int nv = tp.nvar;
        const double dt = tp.dt;
        const double psi_damp = (cfg.mhd && cfg.dedner_damping)
            ? std::exp(-dt * cfg.ch_dedner * cfg.cp2_ratio / h_smooth)
            : 1.0;

        std::vector<double> Qb_base(Q_out_bar, Q_out_bar + nv * N);
        if (cfg.mhd) {
            for (int i = 0; i < N; ++i) Qb_base[nv * i + 8] *= psi_damp;
        }
        for (int k = 0; k < 3 * N; ++k) x_in_bar[k] = x_out_bar[k];
        for (int k = 0; k < nv * N; ++k) Q_in_bar[k] = Qb_base[k];

        std::vector<double> W_bar(nv * N, 0.0), w_gen_bar(3 * N, 0.0);
        std::vector<double> V_bar(N, 0.0), B_bar(9 * N, 0.0), h_bar(N, 0.0);
        std::vector<double> divBV(N, 0.0), divBV_bar(N, 0.0);

        for (int i = 0; i < N; ++i) {
            w_gen_bar[3 * i + 0] += dt * x_out_bar[3 * i + 0];
            w_gen_bar[3 * i + 1] += dt * x_out_bar[3 * i + 1];
            if (cfg.dim == 3) w_gen_bar[3 * i + 2] += dt * x_out_bar[3 * i + 2];
        }

        if (cfg.mhd && cfg.powell_source) {
            for (int i = 0; i < N; ++i) {
                for (int j = i + 1; j < N; ++j) {
                    bool ii = tp.in_i[i * N + j] != 0u, jj = tp.in_i[j * N + i] != 0u;
                    if (!ii && !jj) continue;
                    double dx[3] = {
                        min_img(tp.x_in[3 * j + 0] - tp.x_in[3 * i + 0], 0),
                        min_img(tp.x_in[3 * j + 1] - tp.x_in[3 * i + 1], 1),
                        (cfg.dim == 3) ? min_img(tp.x_in[3 * j + 2] - tp.x_in[3 * i + 2], 2) : 0.0
                    };
                    double Bi[3][3], Bj[3][3], A_ij[3];
                    for (int a = 0; a < 3; ++a)
                        for (int b = 0; b < 3; ++b) {
                            Bi[a][b] = tp.B_mat[9 * i + 3 * a + b];
                            Bj[a][b] = tp.B_mat[9 * j + 3 * a + b];
                        }
                    MeshlessGeometryDiff::effective_face_area(dx, tp.V_cell[i], Bi, tp.h_i[i],
                                                              tp.V_cell[j], Bj, tp.h_i[j], cfg.dim, ii, jj, A_ij);
                    double area2 = A_ij[0] * A_ij[0] + A_ij[1] * A_ij[1] + A_ij[2] * A_ij[2];
                    if (area2 < 1e-28) continue;
                    double wf[3] = {
                        0.5 * (tp.w_gen[3 * i + 0] + tp.w_gen[3 * j + 0]),
                        0.5 * (tp.w_gen[3 * i + 1] + tp.w_gen[3 * j + 1]),
                        0.5 * (tp.w_gen[3 * i + 2] + tp.w_gen[3 * j + 2])
                    };
                    double fl[9], bnf = 0.0, unf = 0.0;
                    RiemannDiff::face_flux_t(&tp.W_prim[nv * i], &tp.W_prim[nv * j], A_ij, wf,
                                             tp.rmask[i * N + j], cfg, fl, bnf, unf, false);
                    double area = std::sqrt(area2);
                    divBV[i] += area * bnf; divBV[j] -= area * bnf;
                }
            }
            for (int i = 0; i < N; ++i) {
                const double* Wi = &tp.W_prim[nv * i];
                const double* ub = &Qb_base[nv * i];
                double dBV = divBV[i];
                double vdotB = Wi[1] * Wi[5] + Wi[2] * Wi[6] + Wi[3] * Wi[7];
                divBV_bar[i] = -dt * (ub[1] * Wi[5] + ub[2] * Wi[6] + ub[3] * Wi[7] + ub[4] * vdotB
                                    + ub[5] * Wi[1] + ub[6] * Wi[2] + ub[7] * Wi[3]);
                W_bar[nv * i + 1] -= dt * dBV * (ub[4] * Wi[5] + ub[5]);
                W_bar[nv * i + 2] -= dt * dBV * (ub[4] * Wi[6] + ub[6]);
                W_bar[nv * i + 3] -= dt * dBV * (ub[4] * Wi[7] + ub[7]);
                W_bar[nv * i + 5] -= dt * dBV * (ub[1] + ub[4] * Wi[1]);
                W_bar[nv * i + 6] -= dt * dBV * (ub[2] + ub[4] * Wi[2]);
                W_bar[nv * i + 7] -= dt * dBV * (ub[3] + ub[4] * Wi[3]);
            }
        }

        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                bool ii = tp.in_i[i * N + j] != 0u, jj = tp.in_i[j * N + i] != 0u;
                if (!ii && !jj) continue;
                double dx[3] = {
                    min_img(tp.x_in[3 * j + 0] - tp.x_in[3 * i + 0], 0),
                    min_img(tp.x_in[3 * j + 1] - tp.x_in[3 * i + 1], 1),
                    (cfg.dim == 3) ? min_img(tp.x_in[3 * j + 2] - tp.x_in[3 * i + 2], 2) : 0.0
                };
                double Bi[3][3], Bj[3][3], A_ij[3];
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) {
                        Bi[a][b] = tp.B_mat[9 * i + 3 * a + b];
                        Bj[a][b] = tp.B_mat[9 * j + 3 * a + b];
                    }
                MeshlessGeometryDiff::effective_face_area(dx, tp.V_cell[i], Bi, tp.h_i[i],
                                                          tp.V_cell[j], Bj, tp.h_i[j], cfg.dim, ii, jj, A_ij);
                double area2 = A_ij[0] * A_ij[0] + A_ij[1] * A_ij[1] + A_ij[2] * A_ij[2];
                if (area2 < 1e-28) continue;
                double area = std::sqrt(area2);

                double wf[3] = {
                    0.5 * (tp.w_gen[3 * i + 0] + tp.w_gen[3 * j + 0]),
                    0.5 * (tp.w_gen[3 * i + 1] + tp.w_gen[3 * j + 1]),
                    0.5 * (tp.w_gen[3 * i + 2] + tp.w_gen[3 * j + 2])
                };
                double F_bar[9];
                for (int v = 0; v < nv; ++v) F_bar[v] = dt * (Qb_base[nv * j + v] - Qb_base[nv * i + v]);

                double bn_bar = 0.0;
                double A_bar[3] = {0.0, 0.0, 0.0};
                if (cfg.mhd && cfg.powell_source) {
                    double fl[9], bnf = 0.0, unf = 0.0;
                    RiemannDiff::face_flux_t(&tp.W_prim[nv * i], &tp.W_prim[nv * j], A_ij, wf,
                                             tp.rmask[i * N + j], cfg, fl, bnf, unf, false);
                    double g_ab = divBV_bar[i] - divBV_bar[j];
                    bn_bar = area * g_ab;
                    double g_area = bnf * g_ab / area;
                    A_bar[0] += g_area * A_ij[0]; A_bar[1] += g_area * A_ij[1]; A_bar[2] += g_area * A_ij[2];
                }

                double w_bar[3] = {0.0, 0.0, 0.0};
                RiemannDiff::solve_adjoint(&tp.W_prim[nv * i], &tp.W_prim[nv * j], A_ij, wf,
                                           F_bar, bn_bar, 0.0, tp.rmask[i * N + j], cfg,
                                           &W_bar[nv * i], &W_bar[nv * j], A_bar, w_bar);
                for (int d = 0; d < 3; ++d) {
                    w_gen_bar[3 * i + d] += 0.5 * w_bar[d];
                    w_gen_bar[3 * j + d] += 0.5 * w_bar[d];
                }

                double dx_bar[3] = {}, Bi_b[3][3] = {}, Bj_b[3][3] = {};
                MeshlessGeometryDiff::effective_face_area_adjoint(
                    dx, tp.V_cell[i], Bi, tp.h_i[i], tp.V_cell[j], Bj, tp.h_i[j],
                    cfg.dim, ii, jj, A_bar, dx_bar, V_bar[i], Bi_b, V_bar[j], Bj_b,
                    adaptive_h ? &h_bar[i] : nullptr, adaptive_h ? &h_bar[j] : nullptr);
                for (int d = 0; d < cfg.dim; ++d) {
                    x_in_bar[3 * j + d] += dx_bar[d];
                    x_in_bar[3 * i + d] -= dx_bar[d];
                }
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) {
                        B_bar[9 * i + 3 * a + b] += Bi_b[a][b];
                        B_bar[9 * j + 3 * a + b] += Bj_b[a][b];
                    }
            }
        }

        std::vector<std::array<double, 3>> dx_all(N), dx_all_bar(N);
        std::vector<uint8_t> mask_all(N);
        std::vector<int> nbr_id(N);

        for (int i = 0; i < N; ++i) {
            if (moving_generators) {
                W_bar[nv * i + 1] += w_gen_bar[3 * i + 0];
                W_bar[nv * i + 2] += w_gen_bar[3 * i + 1];
                if (cfg.dim == 3) W_bar[nv * i + 3] += w_gen_bar[3 * i + 2];
            }
            double Vi = tp.V_cell[i], invV = 1.0 / Vi;
            double U_l[9], U_bar_l[9] = {};
            for (int v = 0; v < nv; ++v) U_l[v] = tp.Q_in[nv * i + v] * invV;
            PrimConsDiff::cons_to_prim_adjoint(U_l, &W_bar[nv * i], U_bar_l, tp.pmask[i], cfg);
            for (int v = 0; v < nv; ++v) {
                Q_in_bar[nv * i + v] += U_bar_l[v] * invV;
                V_bar[i] -= U_bar_l[v] * tp.Q_in[nv * i + v] * invV * invV;
            }

            int M_all = 0;
            for (int j = 0; j < N; ++j) {
                if (j == i) continue;
                dx_all[M_all][0] = min_img(tp.x_in[3 * j + 0] - tp.x_in[3 * i + 0], 0);
                dx_all[M_all][1] = min_img(tp.x_in[3 * j + 1] - tp.x_in[3 * i + 1], 1);
                dx_all[M_all][2] = (cfg.dim == 3) ? min_img(tp.x_in[3 * j + 2] - tp.x_in[3 * i + 2], 2) : 0.0;
                dx_all_bar[M_all] = {0.0, 0.0, 0.0};
                mask_all[M_all] = tp.in_i[i * N + j];
                nbr_id[M_all] = j;
                ++M_all;
            }
            double Bi_b[3][3];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) Bi_b[a][b] = B_bar[9 * i + 3 * a + b];
            MeshlessGeometryDiff::cell_volume_and_matrix_adjoint(
                M_all, reinterpret_cast<const double(*)[3]>(dx_all.data()),
                mask_all.data(), tp.h_i[i], cfg.dim, V_bar[i], Bi_b,
                reinterpret_cast<double(*)[3]>(dx_all_bar.data()),
                adaptive_h ? &h_bar[i] : nullptr);
            if (adaptive_h) {
                MeshlessGeometryDiff::adaptive_h_adjoint(
                    M_all, reinterpret_cast<const double(*)[3]>(dx_all.data()),
                    cfg.dim, tp.h_i[i], h_bar[i],
                    reinterpret_cast<double(*)[3]>(dx_all_bar.data()));
            }
            for (int m = 0; m < M_all; ++m) {
                int j = nbr_id[m];
                for (int d = 0; d < cfg.dim; ++d) {
                    x_in_bar[3 * j + d] += dx_all_bar[m][d];
                    x_in_bar[3 * i + d] -= dx_all_bar[m][d];
                }
            }
        }
    }
};

} // namespace gizmo_diff

#endif // GIZMO_DIFFERENTIABLE_HYDRO_MHD_H
