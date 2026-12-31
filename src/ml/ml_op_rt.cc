/* ============================================================================
 * GIZMO-ML Neural Warm-Start & Super-Step Adapter for Multi-Group M1 RT
 * (`src/ml/ml_op_rt.cc`)
 *
 * Thin Engine 1 ML adapter wrapping the standalone classical GPU-resident
 * implicit multi-group M1 Schur-PCG solver (`src/radiation/rt_implicit_schur.{h,cc}`).
 *
 * Async Engine 1 + GPU-Batched Architecture:
 *   - Compact 12 -> 24 -> 24 -> 1 tanh-tanh-linear MLP (937 parameters,
 *     sample stride 14 <= ML_MAX_ONLINE_SAMPLE_STRIDE, online params <= 1536).
 *   - 2 flat Kokkos::RangePolicy(N_RT_FREQ_BINS * n_core) passes computing
 *     1-hop residual + 2-hop CSR damped-Jacobi diffusive features at full GPU
 *     SM occupancy (fixing Stage 4.4's 5-block TeamPolicy bottleneck).
 *   - Asynchronous Engine 1 idle-GPU training (`ml_engine_dag_submit` with
 *     `MlRtNormBox` carried in `dreq.aux[0..26]` for exact multi-rank parity
 *     and step-boundary collective publication via `run.cc:483,522`).
 *   - Zero-copy RAII-guarded device-pinned lease (`lease.dev_params` read
 *     directly in HBM; zero per-window D2H/H2D weight transfers).
 *   - Preserves strict 0.25 luminosity-drift threshold, physical-unit held-out
 *     RMSE (< 0.25) verification on first lease of each new generation, live
 *     cross-window xval RMSE (< 0.35), Frontier HIP `GIZMO_GPU_ENSURE_ALL_FRESH()`,
 *     and strictly collective OOM/sample-count guards.
 * ============================================================================ */

#include <Kokkos_Core.hpp>
#include <mpi.h>
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"

#if defined(ML_NEURAL_POTENTIAL) && defined(RADTRANSFER) && defined(RT_IMPLICIT_SCHUR_CORE)

#include "ml_engine.h"
#include "ml_op_rt.h"
#include "ml_whole_state_step.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using MlRtExecSpace = Kokkos::DefaultExecutionSpace;
using MlRtMemSpace  = MlRtExecSpace::memory_space;

constexpr int    ML_RT_NN_IN      = 12;
constexpr int    ML_RT_NN_H       = 24;
constexpr int    ML_RT_NN_OUT     = 1;
constexpr int    ML_RT_AUX_COUNT  = 32;
constexpr int    ML_RT_MAX_TEACH  = 1536;
constexpr double ML_RT_NN_VAL_TOL = 0.25;
constexpr double ML_RT_XVAL_TOL   = 0.35;
constexpr double ML_RT_LUM_DRIFT  = 0.25; /* Strict Stage 4.4 luminosity drift trigger (no loosening) */

#if defined(__GNUC__) || defined(__clang__)
#define ML_RT_NOINLINE __attribute__((noinline))
#else
#define ML_RT_NOINLINE
#endif

KOKKOS_INLINE_FUNCTION double ml_rt_fmax(double a, double b) {return (a > b) ? a : b;}
KOKKOS_INLINE_FUNCTION double ml_rt_fmin(double a, double b) {return (a < b) ? a : b;}

template <typename T>
static bool ml_rt_dev_ensure(T *&ptr, size_t &cap, size_t need, const char *label)
{
    if(need <= cap && ptr != nullptr) {return true;}
    if(ptr) {Kokkos::kokkos_free<MlRtMemSpace>(ptr); ptr = nullptr; cap = 0;}
    if(need == 0) {return true;}
    size_t ncap = (need < 64u) ? 64u : (need + (need >> 2));
    try {
        ptr = (T *)Kokkos::kokkos_malloc<MlRtMemSpace>(label, ncap * sizeof(T));
    } catch(...) {
        ptr = nullptr;
        cap = 0;
        return false;
    }
    if(!ptr) {cap = 0; return false;}
    cap = ncap;
    return true;
}

template <typename T>
static void ml_rt_dev_free(T *&ptr, size_t &cap)
{
    if(ptr) {Kokkos::kokkos_free<MlRtMemSpace>(ptr); ptr = nullptr;}
    cap = 0;
}

static inline MlRtExecSpace ml_rt_fg_exec() {return MlRtExecSpace{};}

template <typename T>
static void ml_rt_copy_d2h(T *dst, const T *src, size_t n)
{
    if(n == 0 || !dst || !src) {return;}
    Kokkos::View<const T*, MlRtMemSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> dv(src, n);
    Kokkos::View<T*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hv(dst, n);
    MlRtExecSpace ex = ml_rt_fg_exec();
    Kokkos::deep_copy(ex, hv, dv);
    ex.fence();
}

/* Inline register-only 12->24->24->1 tanh-tanh-linear forward evaluation matching Engine 1 */
KOKKOS_INLINE_FUNCTION
void ml_rt_mlp_eval_dev(const double * __restrict__ par,
                        const double xin[ML_RT_NN_IN],
                        double yout[ML_RT_NN_OUT])
{
    double h0[ML_RT_NN_H];
    const double *w0 = par;
    const double *b0 = w0 + ML_RT_NN_H * ML_RT_NN_IN;
    for(int o = 0; o < ML_RT_NN_H; o++) {
        double s = b0[o];
        const double *row = w0 + o * ML_RT_NN_IN;
        for(int k = 0; k < ML_RT_NN_IN; k++) {s += row[k] * xin[k];}
        h0[o] = tanh(s);
    }
    double h1[ML_RT_NN_H];
    const double *w1 = b0 + ML_RT_NN_H;
    const double *b1 = w1 + ML_RT_NN_H * ML_RT_NN_H;
    for(int o = 0; o < ML_RT_NN_H; o++) {
        double s = b1[o];
        const double *row = w1 + o * ML_RT_NN_H;
        for(int k = 0; k < ML_RT_NN_H; k++) {s += row[k] * h0[k];}
        h1[o] = tanh(s);
    }
    const double *w2 = b1 + ML_RT_NN_H;
    const double *b2 = w2 + ML_RT_NN_OUT * ML_RT_NN_H;
    for(int o = 0; o < ML_RT_NN_OUT; o++) {
        double s = b2[o];
        const double *row = w2 + o * ML_RT_NN_H;
        for(int k = 0; k < ML_RT_NN_H; k++) {s += row[k] * h1[k];}
        yout[o] = s;
    }
}

struct MlRtNormBox {
    double   mid[ML_RT_NN_IN];
    double   half[ML_RT_NN_IN];
    double   y_scale[ML_RT_NN_OUT];
    double   train_lum_tot;
    uint64_t holdout_token;
};

static inline void ml_rt_pack_norm_aux(const MlRtNormBox &nb, double aux[ML_RT_AUX_COUNT])
{
    for(int k = 0; k < ML_RT_AUX_COUNT; k++) {aux[k] = 0.0;}
    for(int f = 0; f < ML_RT_NN_IN; f++) {
        aux[f]                = nb.mid[f];
        aux[ML_RT_NN_IN + f]  = nb.half[f];
    }
    aux[2 * ML_RT_NN_IN + 0] = nb.y_scale[0];
    aux[2 * ML_RT_NN_IN + 1] = nb.train_lum_tot;
    aux[2 * ML_RT_NN_IN + 2] = 1.0; /* valid sentinel */
    aux[2 * ML_RT_NN_IN + 3] = (double)nb.holdout_token;
}

static inline bool ml_rt_unpack_norm_aux(const double *aux, uint32_t n_aux, MlRtNormBox &nb)
{
    if(!aux || n_aux < (uint32_t)(2 * ML_RT_NN_IN + 4)) {return false;}
    if(!(aux[2 * ML_RT_NN_IN + 2] > 0.5)) {return false;}
    for(int f = 0; f < ML_RT_NN_IN; f++) {
        nb.mid[f]  = aux[f];
        nb.half[f] = aux[ML_RT_NN_IN + f];
        if(!std::isfinite(nb.mid[f]) || !std::isfinite(nb.half[f]) || !(nb.half[f] > 1.0e-12)) {return false;}
    }
    nb.y_scale[0]    = aux[2 * ML_RT_NN_IN + 0];
    nb.train_lum_tot = aux[2 * ML_RT_NN_IN + 1];
    const double tok_d = aux[2 * ML_RT_NN_IN + 3];
    if(!std::isfinite(tok_d) || !(tok_d >= 1.0)) {return false;}
    nb.holdout_token = (uint64_t)tok_d;
    return std::isfinite(nb.y_scale[0]) && (nb.y_scale[0] > 1.0e-12) &&
           std::isfinite(nb.train_lum_tot) && (nb.train_lum_tot >= 0.0);
}

struct MlRtNnDevWs {
    double *d_teach_X   = nullptr; size_t cap_teach_X   = 0;
    double *d_teach_Y   = nullptr; size_t cap_teach_Y   = 0;
    double *d_u_1hop    = nullptr; size_t cap_u_1hop    = 0;
    double *d_u_2hop    = nullptr; size_t cap_u_2hop    = 0;
    double *d_r_jac     = nullptr; size_t cap_r_jac     = 0;

    bool ensure(int n_core)
    {
        const size_t nb = (size_t)N_RT_FREQ_BINS;
        const size_t nc = std::max<size_t>(1u, (size_t)n_core);
        return ml_rt_dev_ensure(d_teach_X, cap_teach_X, (size_t)ML_RT_MAX_TEACH * (size_t)ML_RT_NN_IN,  "ml_rt_d_tX") &&
               ml_rt_dev_ensure(d_teach_Y, cap_teach_Y, (size_t)ML_RT_MAX_TEACH * (size_t)ML_RT_NN_OUT, "ml_rt_d_tY") &&
               ml_rt_dev_ensure(d_u_1hop,  cap_u_1hop,  nb * nc,                                        "ml_rt_d_u1h") &&
               ml_rt_dev_ensure(d_u_2hop,  cap_u_2hop,  nb * nc,                                        "ml_rt_d_u2h") &&
               ml_rt_dev_ensure(d_r_jac,   cap_r_jac,   nb * nc,                                        "ml_rt_d_rjac");
    }

    void free_all()
    {
        Kokkos::fence();
        ml_rt_dev_free(d_teach_X, cap_teach_X);
        ml_rt_dev_free(d_teach_Y, cap_teach_Y);
        ml_rt_dev_free(d_u_1hop,  cap_u_1hop);
        ml_rt_dev_free(d_u_2hop,  cap_u_2hop);
        ml_rt_dev_free(d_r_jac,   cap_r_jac);
    }
};

struct MlOpRtCtx {
    int        op_id           = -1;
    int        published       = 0;
    int        validated_xwin  = 0;
    int        windows_seen    = 0;
    int        finalized       = 0;
    uint64_t   next_pub_tok    = 850000ULL;
    uint64_t   verified_gen    = 0ULL;
    uint64_t   rejected_gen    = 0ULL;
    double     last_val_rmse   = 1.0;
    MlRtNormBox norm{};
    MlRtNnDevWs ws{};

    /* Rank-0 token-tagged held-out validation ring saved when submitting an async DAG chain
     * (prevents newer submissions from clobbering a staged candidate's holdout before publication
     * and enforces fail-closed physical-unit RMSE < ML_RT_NN_VAL_TOL on first lease). */
    struct HoldoutSlot {
        uint64_t            token = 0ULL;
        int                 cnt   = 0;
        std::vector<double> recs;
    };
    static constexpr int HOLDOUT_RING_SZ = 4;
    HoldoutSlot          holdout_ring[HOLDOUT_RING_SZ];
    uint64_t             next_holdout_tok = 1ULL;

    /* Per-window hook state & RAII-managed device-pinned lease (zero D2H/H2D weight copies) */
    MlModelLease        win_lease{};
    bool                win_used_warm     = false;
    bool                win_warm_disabled = false;
    bool                win_pred_fresh    = false;
    bool                win_have_hops     = false;
    int                 win_hop_seg   = -1;
    int                 win_hop_km    = -1;
    std::vector<double> win_teach_X;
    std::vector<double> win_teach_Y;
    /* Per-segment teacher staging buffer: committed into win_teach_* ONLY after the collective
     * Schur guard accepts the segment (guard fallback discards staged rows for that segment!). */
    int                 seg_teach_idx = -1;
    std::vector<double> seg_teach_X;
    std::vector<double> seg_teach_Y;

    void flush_staged_seg_teach()
    {
        if(!seg_teach_X.empty() && !seg_teach_Y.empty()) {
            win_teach_X.insert(win_teach_X.end(), seg_teach_X.begin(), seg_teach_X.end());
            win_teach_Y.insert(win_teach_Y.end(), seg_teach_Y.begin(), seg_teach_Y.end());
        }
        seg_teach_X.clear();
        seg_teach_Y.clear();
        seg_teach_idx = -1;
    }

    /* Telemetry */
    uint64_t   stat_calls           = 0ULL;
    uint64_t   stat_warm_windows    = 0ULL;
    uint64_t   stat_cold_windows    = 0ULL;
    uint64_t   stat_warm_uses       = 0ULL;
    uint64_t   stat_async_submits   = 0ULL;
    uint64_t   stat_guard_fallbacks = 0ULL;
    double     stat_train_ms        = 0.0;
    double     stat_eval_ms         = 0.0;

    void release_win_lease()
    {
        if(win_lease.active) {
            MlRtExecSpace fg_exec{};
            (void)ml_engine_release_lease_raw(win_lease, &fg_exec);
        }
    }
};

static MlOpRtCtx g_ml_rt_ctx{};

struct MlRtLeaseScopeGuard {
    MlOpRtCtx *ctx;
    explicit MlRtLeaseScopeGuard(MlOpRtCtx *c) : ctx(c) {}
    ~MlRtLeaseScopeGuard()
    {
        if(ctx) {ctx->release_win_lease();}
    }
};

/* Compute exact 1-hop Jacobi residual + 1-hop & 2-hop CSR Jacobi smoothers directly on the
 * assembled SPD M-matrix via 2 flat RangePolicy launches saturating all GPU SMs (N_BINS * n_core). */
ML_RT_NOINLINE
static void ml_rt_compute_multihop_dev(MlRtNnDevWs &ws, const RtImplicitDevView &dv,
                                       int n_core, int n_tot, double dt_macro)
{
    if(n_core <= 0) {return;}
    GIZMO_GPU_ENSURE_ALL_FRESH();
    const int    *d_row_ptr = dv.d_row_ptr;
    const int    *d_col_idx = dv.d_col_idx;
    const double *d_u_jac   = dv.d_u_jac;
    const double *d_edge_G  = dv.d_edge_G;
    const double *d_diag    = dv.d_diag;
    const double *d_rhs     = dv.d_rhs;
    const size_t  nnz       = dv.nnz;
    double *d_u_1hop        = ws.d_u_1hop;
    double *d_u_2hop        = ws.d_u_2hop;
    double *d_r_jac         = ws.d_r_jac;
    const int n_work        = n_core * N_RT_FREQ_BINS;

    /* Pass 1: exact normalized Jacobi residual + 1-hop Jacobi smoother */
    MlRtExecSpace fg_exec = ml_rt_fg_exec();
    Kokkos::parallel_for("ml_rt_hop1_res", Kokkos::RangePolicy<MlRtExecSpace>(fg_exec, 0, n_work),
        KOKKOS_LAMBDA(const int idx) {
            const int kf = idx / n_core;
            const int i  = idx - kf * n_core;
            const size_t coff = (size_t)kf * (size_t)n_core;
            const size_t toff = (size_t)kf * (size_t)n_tot;
            const size_t eoff = (size_t)kf * nnz;
            const double *u_jac  = d_u_jac  + toff;
            const double *edge_G = d_edge_G + eoff;
            const double di      = ml_rt_fmax(1.0e-30, d_diag[coff + (size_t)i]);
            const double rhsi    = d_rhs[coff + (size_t)i];
            double gsum_u = 0.0;
            for(int p = d_row_ptr[i]; p < d_row_ptr[i + 1]; p++) {
                const int j = d_col_idx[p];
                if(j < n_core) {gsum_u += edge_G[p] * u_jac[j];}
            }
            const double uj   = u_jac[i];
            const double res  = rhsi - (di * uj - dt_macro * gsum_u);
            d_r_jac[coff + (size_t)i] = res / ml_rt_fmax(1.0e-30, di * ml_rt_fmax(1.0e-30, uj));
            const double nxt  = (rhsi + dt_macro * gsum_u) / di;
            d_u_1hop[coff + (size_t)i] = (isfinite(nxt) && nxt >= 0.0) ? nxt : uj;
        });

    /* Pass 2: 2-hop Jacobi smoother reading d_u_1hop across all bands & cells */
    Kokkos::parallel_for("ml_rt_hop2", Kokkos::RangePolicy<MlRtExecSpace>(fg_exec, 0, n_work),
        KOKKOS_LAMBDA(const int idx) {
            const int kf = idx / n_core;
            const int i  = idx - kf * n_core;
            const size_t coff = (size_t)kf * (size_t)n_core;
            const size_t eoff = (size_t)kf * nnz;
            const double *u1     = d_u_1hop + coff;
            const double *edge_G = d_edge_G + eoff;
            const double di      = ml_rt_fmax(1.0e-30, d_diag[coff + (size_t)i]);
            const double rhsi    = d_rhs[coff + (size_t)i];
            double gsum_u = 0.0;
            for(int p = d_row_ptr[i]; p < d_row_ptr[i + 1]; p++) {
                const int j = d_col_idx[p];
                if(j < n_core) {gsum_u += edge_G[p] * u1[j];}
            }
            const double nxt = (rhsi + dt_macro * gsum_u) / di;
            d_u_2hop[coff + (size_t)i] = (isfinite(nxt) && nxt >= 0.0) ? nxt : u1[i];
        });
}

/* Compute the 12 strictly local + 2-hop diffusive graph & Neumann-curvature features */
KOKKOS_INLINE_FUNCTION
void ml_rt_compute_features_dev(int i, int kf, int n_core, int n_tot,
                                const struct particle_data *d_P,
                                const struct gas_cell_data *d_C,
                                const int *d_row_ptr, const int *d_col_idx,
                                const double *d_V, const double *d_u_n,
                                const double *d_u_jac, const double *d_g_sum_dt,
                                const double *d_cell_lu, const double *d_src_rates,
                                const double *d_u_1hop, const double *d_u_2hop,
                                const double *d_r_jac, double dt_macro,
                                double xf[ML_RT_NN_IN])
{
    const size_t coff = (size_t)kf * (size_t)n_core;
    const size_t toff = (size_t)kf * (size_t)n_tot;
    const double u_n_i = ml_rt_fmax(1.0e-30, d_u_n[toff + (size_t)i]);
    const double u_j_i = ml_rt_fmax(1.0e-30, d_u_jac[toff + (size_t)i]);
    const double u_1_i = ml_rt_fmax(1.0e-30, d_u_1hop[coff + (size_t)i]);
    const double u_2_i = ml_rt_fmax(1.0e-30, d_u_2hop[coff + (size_t)i]);
    const double lu_i  = d_cell_lu[toff + (size_t)i];

    double nb_sum = 0.0, nb_max = lu_i, nb_min = lu_i;
    int nb_cnt = 0;
    for(int p = d_row_ptr[i]; p < d_row_ptr[i + 1]; p++) {
        const int j = d_col_idx[p];
        const double luj = d_cell_lu[toff + (size_t)j];
        nb_sum += luj;
        if(luj > nb_max) {nb_max = luj;}
        if(luj < nb_min) {nb_min = luj;}
        nb_cnt++;
    }
    const double nb_avg = (nb_cnt > 0) ? (nb_sum / (double)nb_cnt) : lu_i;

    const double Vi    = ml_rt_fmax(1.0e-30, d_V[i]);
    const double hi    = ml_rt_fmax(1.0e-30, (double)d_P[i].Get_Particle_Size() * All.cf_atime);
    const double rho_i = ml_rt_fmax(1.0e-30, (double)d_C[i].Density * All.cf_a3inv);
    const double kap_i = ml_rt_fmax(0.0, (double)d_C[i].Rad_Kappa[kf]);
    const double tau_i = kap_i * rho_i * hi;
    const double src_i = d_src_rates[i * N_RT_FREQ_BINS + kf];

    xf[0]  = log(u_n_i);
    xf[1]  = log(u_j_i);
    xf[2]  = ml_rt_fmax(-6.0, ml_rt_fmin(6.0, log(u_j_i / u_n_i)));
    xf[3]  = ml_rt_fmax(-6.0, ml_rt_fmin(6.0, log(u_1_i / u_j_i)));
    xf[4]  = ml_rt_fmax(-6.0, ml_rt_fmin(6.0, log(u_2_i / u_j_i)));
    xf[5]  = ml_rt_fmax(-6.0, ml_rt_fmin(6.0, d_r_jac[coff + (size_t)i]));
    xf[6]  = log1p(ml_rt_fmax(0.0, d_g_sum_dt[coff + (size_t)i]) / Vi);
    xf[7]  = log1p(ml_rt_fmax(0.0, src_i) * dt_macro / ml_rt_fmax(1.0e-30, Vi * u_n_i));
    xf[8]  = log(ml_rt_fmax(1.0e-12, tau_i));
    xf[9]  = ml_rt_fmax(-6.0, ml_rt_fmin(6.0, nb_avg - lu_i));
    xf[10] = ml_rt_fmax(0.0, ml_rt_fmin(12.0, nb_max - nb_min));
    xf[11] = log(ml_rt_fmax(1.0e-6, C_LIGHT_CODE_REDUCED * dt_macro / hi));
}

/* Shared SSOT inference & holdout postprocessing: clamps predicted log-ratio correction to [-4, 4]
 * and enforces the source-free upper bound wu <= max(u_2hop, max(u_n, u_j * exp(nb_max - nb_min))). */
KOKKOS_INLINE_FUNCTION
double ml_rt_postprocess_dlog_u_dev(double y_raw, double y_scale,
                                    double xf0, double xf1, double xf4, double xf7, double xf10)
{
    double dlog_u = ml_rt_fmax(-4.0, ml_rt_fmin(4.0, y_raw * y_scale));
    if(!(xf7 > 1.0e-12)) {
        const double max_ln_cap = ml_rt_fmax(xf4, ml_rt_fmax(xf0 - xf1, xf10));
        if(dlog_u > max_ln_cap) {dlog_u = max_ln_cap;}
    }
    return dlog_u;
}

ML_RT_NOINLINE
static void ml_rt_predict_warm_kernel_dev(MlRtNnDevWs &ws, const RtImplicitDevView &dv,
                                          const double *d_nn_par,
                                          int n_core, int n_tot, double dt_macro,
                                          const MlRtNormBox &norm)
{
    if(n_core <= 0 || !d_nn_par) {return;}
    GIZMO_GPU_ENSURE_ALL_FRESH();
    const struct particle_data *d_P = dv.d_P_sub;
    const struct gas_cell_data *d_C = dv.d_C_sub;
    const int    *d_row_ptr   = dv.d_row_ptr;
    const int    *d_col_idx   = dv.d_col_idx;
    const double *d_V         = dv.d_V;
    const double *d_u_n       = dv.d_u_n;
    const double *d_u_jac     = dv.d_u_jac;
    const double *d_g_sum_dt  = dv.d_g_sum_dt;
    const double *d_cell_lu   = dv.d_cell_lu;
    const double *d_src_rates = dv.d_src_rates;
    const double *d_u_1hop    = ws.d_u_1hop;
    const double *d_u_2hop    = ws.d_u_2hop;
    const double *d_r_jac     = ws.d_r_jac;
    double       *d_warm_u    = dv.d_warm_u;

    MlRtExecSpace fg_exec = ml_rt_fg_exec();
    Kokkos::parallel_for("ml_rt_nn_warm_eval", Kokkos::RangePolicy<MlRtExecSpace>(fg_exec, 0, n_core * N_RT_FREQ_BINS),
        KOKKOS_LAMBDA(const int idx) {
            const int kf = idx / n_core;
            const int i  = idx - kf * n_core;
            double xf[ML_RT_NN_IN];
            ml_rt_compute_features_dev(i, kf, n_core, n_tot, d_P, d_C, d_row_ptr, d_col_idx,
                                       d_V, d_u_n, d_u_jac, d_g_sum_dt, d_cell_lu, d_src_rates,
                                       d_u_1hop, d_u_2hop, d_r_jac, dt_macro, xf);
            double xn[ML_RT_NN_IN], yo[ML_RT_NN_OUT];
            for(int f = 0; f < ML_RT_NN_IN; f++) {
                const double z = (xf[f] - norm.mid[f]) / norm.half[f];
                xn[f] = ml_rt_fmax(-4.0, ml_rt_fmin(4.0, z));
            }
            ml_rt_mlp_eval_dev(d_nn_par, xn, yo);
            const double dlog_u = ml_rt_postprocess_dlog_u_dev(
                yo[0], norm.y_scale[0], xf[0], xf[1], xf[4], xf[7], xf[10]);
            const double u_j_i  = d_u_jac[(size_t)kf * (size_t)n_tot + (size_t)i];
            const double u_2_i  = d_u_2hop[(size_t)kf * (size_t)n_core + (size_t)i];
            const double wu     = u_j_i * exp(dlog_u);
            d_warm_u[(size_t)kf * (size_t)n_core + (size_t)i] = (isfinite(wu) && wu >= 0.0) ? wu : u_2_i;
        });
}

ML_RT_NOINLINE
static bool ml_rt_extract_teacher_dev(MlRtNnDevWs &ws, const RtImplicitDevView &dv,
                                      int n_core, int n_tot, double dt_macro,
                                      std::vector<double> &teach_X,
                                      std::vector<double> &teach_Y)
{
    if(n_core <= 0 || n_tot <= 0) {return true;}
    GIZMO_GPU_ENSURE_ALL_FRESH();
    const struct particle_data *d_P = dv.d_P_sub;
    const struct gas_cell_data *d_C = dv.d_C_sub;
    const int    *d_row_ptr   = dv.d_row_ptr;
    const int    *d_col_idx   = dv.d_col_idx;
    const double *d_V         = dv.d_V;
    const double *d_u_n       = dv.d_u_n;
    const double *d_u_jac     = dv.d_u_jac;
    const double *d_u_cur     = dv.d_u_cur;
    const double *d_g_sum_dt  = dv.d_g_sum_dt;
    const double *d_cell_lu   = dv.d_cell_lu;
    const double *d_src_rates = dv.d_src_rates;
    const double *d_u_1hop    = ws.d_u_1hop;
    const double *d_u_2hop    = ws.d_u_2hop;
    const double *d_r_jac     = ws.d_r_jac;
    double *d_tX = ws.d_teach_X;
    double *d_tY = ws.d_teach_Y;

    const int total_pairs = n_core * N_RT_FREQ_BINS;
    const int stride  = std::max(1, (total_pairs + ML_RT_MAX_TEACH - 1) / ML_RT_MAX_TEACH);
    const int n_slots = std::min(ML_RT_MAX_TEACH, (total_pairs + stride - 1) / stride);

    try {
        MlRtExecSpace fg_exec = ml_rt_fg_exec();
        Kokkos::parallel_for("ml_rt_teach_extract", Kokkos::RangePolicy<MlRtExecSpace>(fg_exec, 0, n_slots),
            KOKKOS_LAMBDA(const int slot) {
                const int idx = slot * stride;
                if(idx >= total_pairs) {d_tY[slot] = 1.0e30; return;}
                const int kf = idx / n_core;
                const int i  = idx - kf * n_core;
                const size_t toff = (size_t)kf * (size_t)n_tot + (size_t)i;
                const double uj = d_u_jac[toff];
                const double us = d_u_cur[toff];
                if(!(uj > 1.0e-10) || !(us > 1.0e-10) || !isfinite(uj) || !isfinite(us)) {
                    d_tY[slot] = 1.0e30;
                    return;
                }
                const double dlog_u = log((us + 1.0e-30) / (uj + 1.0e-30));
                if(!isfinite(dlog_u) || fabs(dlog_u) > 6.0) {
                    d_tY[slot] = 1.0e30;
                    return;
                }
                double xf[ML_RT_NN_IN];
                ml_rt_compute_features_dev(i, kf, n_core, n_tot, d_P, d_C, d_row_ptr, d_col_idx,
                                           d_V, d_u_n, d_u_jac, d_g_sum_dt, d_cell_lu, d_src_rates,
                                           d_u_1hop, d_u_2hop, d_r_jac, dt_macro, xf);
                for(int f = 0; f < ML_RT_NN_IN; f++) {d_tX[(size_t)slot * (size_t)ML_RT_NN_IN + (size_t)f] = xf[f];}
                d_tY[slot] = dlog_u;
            });
        MlRtExecSpace().fence();

        std::vector<double> h_tX((size_t)n_slots * (size_t)ML_RT_NN_IN);
        std::vector<double> h_tY((size_t)n_slots);
        ml_rt_copy_d2h(h_tX.data(), d_tX, h_tX.size());
        ml_rt_copy_d2h(h_tY.data(), d_tY, h_tY.size());
        size_t n_valid = 0u;
        for(int slot = 0; slot < n_slots; slot++) {
            const double yv = h_tY[(size_t)slot];
            if(std::isfinite(yv) && std::fabs(yv) <= 10.0) {n_valid++;}
        }
        teach_X.reserve(teach_X.size() + n_valid * (size_t)ML_RT_NN_IN);
        teach_Y.reserve(teach_Y.size() + n_valid);
        for(int slot = 0; slot < n_slots; slot++) {
            const double yv = h_tY[(size_t)slot];
            if(!std::isfinite(yv) || std::fabs(yv) > 10.0) {continue;}
            for(int f = 0; f < ML_RT_NN_IN; f++) {
                teach_X.push_back(h_tX[(size_t)slot * (size_t)ML_RT_NN_IN + (size_t)f]);
            }
            teach_Y.push_back(yv);
        }
        return true;
    } catch(...) {
        return false;
    }
}

ML_RT_NOINLINE
static double ml_rt_eval_xval_rmse_dev(const RtImplicitDevView &dv, int n_core, int n_tot)
{
    if(n_core <= 0 || n_tot <= 0) {return 1.0;}
    GIZMO_GPU_ENSURE_ALL_FRESH();
    const double *d_u_jac  = dv.d_u_jac;
    const double *d_u_cur  = dv.d_u_cur;
    const double *d_warm_u = dv.d_warm_u;
    double mse = 0.0;
    int nv = 0;
    int n_bad = 0;
    /* Select eligible rows strictly by reference state (uj, us > 1e-10). Any eligible row whose
     * warm prediction collapses (<= 1e-10) or produces a nonfinite log-error counts as a hard failure! */
    MlRtExecSpace fg_exec = ml_rt_fg_exec();
    Kokkos::parallel_reduce("ml_rt_xval_rmse", Kokkos::RangePolicy<MlRtExecSpace>(fg_exec, 0, n_core * N_RT_FREQ_BINS),
        KOKKOS_LAMBDA(const int idx, double &lmse, int &lnv, int &lbad) {
            const int kf = idx / n_core;
            const int i  = idx - kf * n_core;
            const double uj = d_u_jac[(size_t)kf * (size_t)n_tot + (size_t)i];
            const double us = d_u_cur[(size_t)kf * (size_t)n_tot + (size_t)i];
            if(!(uj > 1.0e-10) || !(us > 1.0e-10)) {return;}
            const double uw = d_warm_u[(size_t)kf * (size_t)n_core + (size_t)i];
            if(!(uw > 1.0e-10) || !isfinite(uw)) {lbad += 1; return;}
            const double err = log((uw + 1.0e-30) / (us + 1.0e-30));
            if(isfinite(err)) {lmse += err * err; lnv += 1;} else {lbad += 1;}
        }, mse, nv, n_bad);
    return (n_bad == 0 && nv > 0) ? sqrt(mse / (double)nv) : 1.0;
}

/* Verify physical-unit held-out RMSE (< ML_RT_NN_VAL_TOL) for a newly published generation.
 * Fail-closed: requires an exact token match in Rank 0's holdout ring (missing/mismatched rejects!). */
static bool ml_rt_verify_new_generation_rmse_collective(MPI_Comm comm, MlOpRtCtx *ctx,
                                                        const MlModelLease &lease,
                                                        const MlRtNormBox &nb)
{
    int acc_ok = 0;
    double rmse = 1.0;
    const int rec_w = ML_RT_NN_IN + ML_RT_NN_OUT + 1;
    if(ThisTask == 0 && nb.holdout_token > 0ULL) {
        const MlOpRtCtx::HoldoutSlot *matched = nullptr;
        for(int s = 0; s < MlOpRtCtx::HOLDOUT_RING_SZ; s++) {
            const auto &sl = ctx->holdout_ring[s];
            if(sl.token == nb.holdout_token && sl.cnt > 0 &&
               sl.recs.size() >= (size_t)sl.cnt * (size_t)rec_w) {
                matched = &sl;
                break;
            }
        }
        if(matched) {
            try {
                std::vector<double> cpar(lease.arch.n_params, 0.0);
                if(ml_engine_copy_leased_params_host(lease, cpar.data(), lease.arch.n_params)) {
                    double mse = 0.0;
                    int nv = 0;
                    bool all_fin = true;
                    for(int k = 0; k < matched->cnt; k++) {
                        const double *row = &matched->recs[(size_t)k * (size_t)rec_w];
                        double yo[ML_RT_NN_OUT] = {0.0};
                        ml_rt_mlp_eval_dev(cpar.data(), row, yo);
                        const double xf0  = row[0]  * nb.half[0]  + nb.mid[0];
                        const double xf1  = row[1]  * nb.half[1]  + nb.mid[1];
                        const double xf4  = row[4]  * nb.half[4]  + nb.mid[4];
                        const double xf7  = row[7]  * nb.half[7]  + nb.mid[7];
                        const double xf10 = row[10] * nb.half[10] + nb.mid[10];
                        const double pred_dlog = ml_rt_postprocess_dlog_u_dev(
                            yo[0], nb.y_scale[0], xf0, xf1, xf4, xf7, xf10);
                        const double err = pred_dlog - row[ML_RT_NN_IN] * nb.y_scale[0];
                        if(std::isfinite(err)) {mse += err * err; nv++;} else {all_fin = false; break;}
                    }
                    if(all_fin && nv > 0) {
                        rmse = sqrt(mse / (double)nv);
                        if(std::isfinite(rmse) && rmse < ML_RT_NN_VAL_TOL) {acc_ok = 1;}
                    }
                }
            } catch(...) {
                acc_ok = 0;
                rmse = 1.0;
            }
        }
    }
    MPI_Bcast(&acc_ok, 1, MPI_INT, 0, comm);
    MPI_Bcast(&rmse, 1, MPI_DOUBLE, 0, comm);
    ctx->last_val_rmse = rmse;
    return (acc_ok != 0);
}

/* Strictly non-blocking asynchronous Engine 1 DAG submission on Rank 0 (returns in < 0.3 ms!).
 * Carries Rank-0 MlRtNormBox in MlDagRequest::aux[0..26] so step-boundary collective publication
 * (`run.cc:483,522`) installs bitwise-identical weights AND normalization across all MPI ranks. */
ML_RT_NOINLINE
static bool ml_rt_submit_async_dag_train(MPI_Comm comm, uint64_t topo_epoch,
                                         const std::vector<double> &X_raw,
                                         const std::vector<double> &Y_raw,
                                         int n_sam, double lum_tot)
{
    if(g_ml_rt_ctx.op_id < 0) {
        if(!ml_op_rt_init()) {return false;}
    }
    /* Strictly collective check on sample availability so ranks never diverge */
    int loc_ok = (g_ml_rt_ctx.op_id >= 0 && n_sam >= 64) ? 1 : 0;
    int all_ok = 0;
    MPI_Allreduce(&loc_ok, &all_ok, 1, MPI_INT, MPI_LAND, comm);
    if(!all_ok) {return false;}

    const auto t0 = std::chrono::steady_clock::now();
    int need_submit = 0;
    int prep_ok     = 0;
    int sub_ok      = 0;
    uint64_t htok_cand = 0ULL;
    int ho_cnt         = 0;
    std::vector<double>   tr_recs;
    std::vector<uint64_t> tr_keys;
    std::vector<double>   pushed_recs;
    MlDagRequest dreq{};

    /* Phase 1 (Rank 0): build normalized training & holdout buffers WITHOUT queueing a DAG job yet! */
    if(ThisTask == 0) {
        MlDagSlotStatus dst{};
        if(ml_engine_dag_get_slot_status(g_ml_rt_ctx.op_id, 0, dst) &&
           ml_dag_slot_has_pending_work(dst)) {
            /* Already training/queued asynchronously in background -> keep current chain running */
            need_submit = 0;
            prep_ok     = 1;
            sub_ok      = 1;
        } else {
            need_submit = 1;
            MlRtNormBox nb{};
            nb.train_lum_tot = lum_tot;
            for(int f = 0; f < ML_RT_NN_IN; f++) {
                double lo = X_raw[(size_t)f], hi = X_raw[(size_t)f];
                for(int s = 1; s < n_sam; s++) {
                    const double v = X_raw[(size_t)s * (size_t)ML_RT_NN_IN + (size_t)f];
                    if(v < lo) {lo = v;}
                    if(v > hi) {hi = v;}
                }
                nb.mid[f]  = 0.5 * (lo + hi);
                nb.half[f] = std::max(0.25, 0.5 * (hi - lo));
            }
            for(int o = 0; o < ML_RT_NN_OUT; o++) {
                double m = 1.0;
                for(int s = 0; s < n_sam; s++) {
                    const double a = std::fabs(Y_raw[(size_t)s * (size_t)ML_RT_NN_OUT + (size_t)o]);
                    if(a > m) {m = a;}
                }
                nb.y_scale[o] = std::max(0.25, std::min(10.0, m));
            }

            const int rec_w = ML_RT_NN_IN + ML_RT_NN_OUT + 1;
            const int n_use = std::min(n_sam, ML_RT_MAX_TEACH);
            const int stride = std::max(1, n_sam / n_use);
            htok_cand = g_ml_rt_ctx.next_holdout_tok;
            nb.holdout_token = htok_cand;
            try {
                tr_recs.reserve((size_t)n_use * (size_t)rec_w);
                tr_keys.reserve((size_t)n_use);
                std::vector<double> ho_recs;
                int w_cnt = 0;
                for(int s = 0; s < n_sam && w_cnt < n_use; s += stride) {
                    double row[ML_RT_NN_IN + ML_RT_NN_OUT + 1];
                    for(int f = 0; f < ML_RT_NN_IN; f++) {
                        row[f] = (X_raw[(size_t)s * (size_t)ML_RT_NN_IN + (size_t)f] - nb.mid[f]) / nb.half[f];
                    }
                    for(int o = 0; o < ML_RT_NN_OUT; o++) {
                        row[ML_RT_NN_IN + o] = Y_raw[(size_t)s * (size_t)ML_RT_NN_OUT + (size_t)o] / nb.y_scale[o];
                    }
                    row[ML_RT_NN_IN + ML_RT_NN_OUT] = 1.0;
                    if((w_cnt % 7) == 0) {
                        for(int j = 0; j < rec_w; j++) {ho_recs.push_back(row[j]);}
                        ho_cnt++;
                    } else {
                        for(int j = 0; j < rec_w; j++) {tr_recs.push_back(row[j]);}
                        tr_keys.push_back((uint64_t)(w_cnt + 1));
                    }
                    w_cnt++;
                }
                if(tr_keys.size() >= 32u && ho_cnt > 0) {
                    dreq.topology_epoch = topo_epoch;
                    dreq.split_seed     = g_ml_rt_ctx.next_pub_tok;
                    dreq.total_steps    = 160;
                    dreq.quantum_steps  = 8;
                    dreq.priority       = 3.0;
                    dreq.warm_start     = 0;
                    dreq.local_only     = 0; /* collective publish via run.cc:483,522 */
                    dreq.n_aux          = (uint32_t)ML_RT_AUX_COUNT;
                    ml_rt_pack_norm_aux(nb, dreq.aux);
                    dreq.meta.valid          = 1;
                    dreq.meta.phi_scale      = 1.0;
                    dreq.meta.ood_max_norm   = 4.0;
                    dreq.meta.topology_epoch = topo_epoch;
                    for(int f = 0; f < ML_RT_NN_IN; f++) {
                        dreq.meta.in_min[f] = -4.0;
                        dreq.meta.in_max[f] =  4.0;
                    }
                    pushed_recs = std::move(ho_recs);
                    prep_ok = 1;
                }
            } catch(...) {
                prep_ok = 0;
                ho_cnt  = 0;
                tr_recs.clear();
                tr_keys.clear();
                pushed_recs.clear();
            }
        }
    }

    /* Phase 2 (Collective preflight BEFORE submission): verify ALL ranks can allocate the holdout
     * receive buffer BEFORE Rank 0 queues any DAG request (zero orphaned tokens or reused slots!). */
    uint64_t hdr_u64[4] = {
        (uint64_t)(need_submit ? 1 : 0),
        (uint64_t)(prep_ok ? 1 : 0),
        htok_cand,
        (uint64_t)(ho_cnt > 0 ? ho_cnt : 0)
    };
    MPI_Bcast(hdr_u64, 4, MPI_UINT64_T, 0, comm);
    if(hdr_u64[0] == 0ULL) {
        g_ml_rt_ctx.stat_train_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true; /* background chain already running */
    }
    if(hdr_u64[1] == 0ULL || hdr_u64[3] == 0ULL) {
        g_ml_rt_ctx.stat_train_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return false;
    }

    const size_t n_dbl = (size_t)hdr_u64[3] * (size_t)(ML_RT_NN_IN + ML_RT_NN_OUT + 1);
    int rx_ok_loc = 1;
    if(ThisTask != 0) {
        try {
            pushed_recs.resize(n_dbl);
        } catch(...) {
            rx_ok_loc = 0;
            pushed_recs.clear();
        }
    }
    int rx_ok_all = 0;
    MPI_Allreduce(&rx_ok_loc, &rx_ok_all, 1, MPI_INT, MPI_LAND, comm);
    if(!rx_ok_all) {
        g_ml_rt_ctx.stat_train_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return false;
    }

    /* Phase 3 (Submit on Rank 0 & install matching holdout rows + advance token on EVERY rank): */
    if(ThisTask == 0) {
        try {
            if(ml_engine_set_slot_owner(g_ml_rt_ctx.op_id, 0, 0) &&
               ml_engine_stage_samples_host(g_ml_rt_ctx.op_id, 0, tr_recs.data(), tr_keys.data(),
                                            nullptr, (int)tr_keys.size(), false) &&
               ml_engine_dag_submit(g_ml_rt_ctx.op_id, 0, dreq) != 0ULL) {
                g_ml_rt_ctx.next_pub_tok++;
                g_ml_rt_ctx.stat_async_submits++;
                sub_ok = 1;
            }
        } catch(...) {
            sub_ok = 0;
        }
    }
    MPI_Bcast(&sub_ok, 1, MPI_INT, 0, comm);
    if(sub_ok != 0) {
        MPI_Bcast(pushed_recs.data(), (int)n_dbl, MPI_DOUBLE, 0, comm);
        const uint64_t htok_use = hdr_u64[2];
        g_ml_rt_ctx.next_holdout_tok = htok_use + 1ULL;
        auto &sl = g_ml_rt_ctx.holdout_ring[htok_use % (uint64_t)MlOpRtCtx::HOLDOUT_RING_SZ];
        sl.token = htok_use;
        sl.cnt   = (int)hdr_u64[3];
        sl.recs  = std::move(pushed_recs);
    }
    g_ml_rt_ctx.stat_train_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return (sub_ok != 0);
}

/* Warm-start callback hooks passed into rt_implicit_solve_region_collective() when mode == 1 */
static void ml_rt_hook_prepare_window(void *ctx_ptr, MPI_Comm comm, double lum_tot_now,
                                      bool *want_warm_out, bool *collect_sample_out, bool *need_xval_out)
{
    ml_engine_dispatch_idle_tasks(ML_IDLE_PHASE_TIMESTEP);
    MlOpRtCtx *ctx = (MlOpRtCtx *)ctx_ptr;
    ctx->release_win_lease();
    ctx->win_used_warm     = false;
    ctx->win_warm_disabled = false;
    ctx->win_pred_fresh    = false;
    ctx->win_have_hops     = false;
    ctx->win_hop_seg   = -1;
    ctx->win_hop_km    = -1;
    ctx->win_teach_X.clear();
    ctx->win_teach_Y.clear();
    ctx->seg_teach_X.clear();
    ctx->seg_teach_Y.clear();
    ctx->seg_teach_idx = -1;

    /* Non-blocking poll of any completed background Engine 1 quantum */
    (void)ml_engine_dag_poll();

    int have_nn_loc = 0;
    uint64_t loc_gen = 0ULL;
    MlRtNormBox nb{};
    if(ctx->op_id >= 0) {
        MlModelIdentity pub_id{};
        MlRtExecSpace fg_exec{};
        if(ml_engine_get_published_identity(ctx->op_id, 0, pub_id) &&
           pub_id.generation > 0ULL && pub_id.generation != ctx->rejected_gen &&
           ml_engine_acquire_lease_pinned_raw(ctx->op_id, 0, &fg_exec, pub_id, ctx->win_lease,
                                              /*host_sync_only=*/false)) {
            if(ctx->win_lease.dev_params != nullptr &&
               ml_rt_unpack_norm_aux(ctx->win_lease.host_aux, ctx->win_lease.arch.n_aux, nb)) {
                const bool lum_ok = !(nb.train_lum_tot > 0.0 &&
                    std::fabs(lum_tot_now - nb.train_lum_tot) / nb.train_lum_tot > ML_RT_LUM_DRIFT);
                if(lum_ok && ctx->ws.ensure(1)) {
                    have_nn_loc = 1;
                    loc_gen     = pub_id.generation;
                }
            }
            if(!have_nn_loc) {ctx->release_win_lease();}
        }
    }

    int have_nn_glob = 0;
    MPI_Allreduce(&have_nn_loc, &have_nn_glob, 1, MPI_INT, MPI_LAND, comm);
    if(!have_nn_glob) {
        ctx->release_win_lease();
        ctx->published      = 0;
        ctx->validated_xwin = 0;
        *want_warm_out      = false;
        *collect_sample_out = true;
        *need_xval_out      = false;
        return;
    }

    /* Enforce strict physical-unit held-out RMSE (< ML_RT_NN_VAL_TOL) once per newly published gen */
    if(loc_gen != ctx->verified_gen) {
        if(!ml_rt_verify_new_generation_rmse_collective(comm, ctx, ctx->win_lease, nb)) {
            ctx->rejected_gen   = loc_gen;
            ctx->published      = 0;
            ctx->validated_xwin = 0;
            ctx->release_win_lease();
            *want_warm_out      = false;
            *collect_sample_out = true;
            *need_xval_out      = false;
            return;
        }
        ctx->verified_gen   = loc_gen;
        ctx->validated_xwin = 0;
    }

    ctx->norm          = nb;
    ctx->published     = 1;
    ctx->win_used_warm = true;
    *want_warm_out      = true;
    *collect_sample_out = false; /* Zero D2H teacher extraction on warm-start windows */
    *need_xval_out      = (ctx->validated_xwin == 0);
}

static bool ml_rt_hook_predict_warm_dev(void *ctx_ptr, const RtImplicitDevView *dv,
                                        int n_core, int n_tot, double dt_macro)
{
    MlOpRtCtx *ctx = (MlOpRtCtx *)ctx_ptr;
    ctx->win_pred_fresh = false;
    if(ctx->win_warm_disabled || !ctx->win_lease.active || !ctx->win_lease.dev_params || !ctx->ws.ensure(n_core)) {
        return false;
    }
    try {
        ml_rt_compute_multihop_dev(ctx->ws, *dv, n_core, n_tot, dt_macro);
        ctx->win_have_hops = true;
        ctx->win_hop_seg   = dv->seg_idx;
        ctx->win_hop_km    = dv->k_macro_idx;
        ml_rt_predict_warm_kernel_dev(ctx->ws, *dv, ctx->win_lease.dev_params,
                                      n_core, n_tot, dt_macro, ctx->norm);
        MlRtExecSpace().fence();
        ctx->win_pred_fresh = true;
        ctx->stat_warm_uses++;
        return true;
    } catch(...) {
        ctx->win_have_hops  = false;
        ctx->win_pred_fresh = false;
        return false;
    }
}

static void ml_rt_hook_after_solve_dev(void *ctx_ptr, const RtImplicitDevView *dv,
                                       int n_core, int n_tot, double dt_macro,
                                       bool do_xval, bool do_sample, MPI_Comm comm,
                                       bool *keep_warm_out)
{
    MlOpRtCtx *ctx = (MlOpRtCtx *)ctx_ptr;
    if(do_xval) {
        /* Gate cross-window validation on collective fresh warm prediction so a cold fallback
         * (e.g. workspace growth failure on any rank) never reads stale dv->d_warm_u. */
        int pred_loc = ctx->win_pred_fresh ? 1 : 0, pred_all = 0;
        MPI_Allreduce(&pred_loc, &pred_all, 1, MPI_INT, MPI_LAND, comm);
        ctx->win_pred_fresh = false;
        if(pred_all) {
            double x_rmse = 1.0e30;
            int xv_loc = 0;
            try {
                x_rmse = ml_rt_eval_xval_rmse_dev(*dv, n_core, n_tot);
                xv_loc = (std::isfinite(x_rmse) && x_rmse < ML_RT_XVAL_TOL) ? 1 : 0;
            } catch(...) {
                xv_loc = 0;
            }
            int xv_glob = 0;
            MPI_Allreduce(&xv_loc, &xv_glob, 1, MPI_INT, MPI_LAND, comm);
            if(xv_glob) {
                ctx->validated_xwin = 1;
                ctx->last_val_rmse  = x_rmse;
            } else {
                ctx->rejected_gen      = ctx->verified_gen;
                ctx->published         = 0;
                ctx->validated_xwin    = 0;
                ctx->win_used_warm     = false;
                ctx->win_warm_disabled = true;
                ctx->release_win_lease();
                if(keep_warm_out) {*keep_warm_out = false;}
            }
        } else {
            /* Collective warm prediction failed on the scheduled validation step: disable warm
             * starts for the remainder of this window and leave generation pending validation for
             * the next window so later macro-steps cannot warm-start an unvalidated generation. */
            ctx->win_used_warm     = false;
            ctx->win_warm_disabled = true;
            ctx->release_win_lease();
            if(keep_warm_out) {*keep_warm_out = false;}
        }
    } else {
        ctx->win_pred_fresh = false;
    }
    if(do_sample) {
        int ws_loc = ctx->ws.ensure(n_core) ? 1 : 0;
        int ws_all = 0;
        MPI_Allreduce(&ws_loc, &ws_all, 1, MPI_INT, MPI_LAND, comm);
        if(!ws_all) {return;}
        if(ctx->seg_teach_idx != dv->seg_idx) {
            ctx->seg_teach_X.clear();
            ctx->seg_teach_Y.clear();
            ctx->seg_teach_idx = dv->seg_idx;
        }
        int ex_loc = 1;
        try {
            if(!ctx->win_have_hops || ctx->win_hop_seg != dv->seg_idx || ctx->win_hop_km != dv->k_macro_idx) {
                ml_rt_compute_multihop_dev(ctx->ws, *dv, n_core, n_tot, dt_macro);
                MlRtExecSpace().fence();
                ctx->win_have_hops = true;
                ctx->win_hop_seg   = dv->seg_idx;
                ctx->win_hop_km    = dv->k_macro_idx;
            }
            if(!ml_rt_extract_teacher_dev(ctx->ws, *dv, n_core, n_tot, dt_macro,
                                          ctx->seg_teach_X, ctx->seg_teach_Y)) {
                ex_loc = 0;
            }
        } catch(...) {
            ctx->win_have_hops = false;
            ex_loc = 0;
        }
        int ex_all = 0;
        MPI_Allreduce(&ex_loc, &ex_all, 1, MPI_INT, MPI_LAND, comm);
        if(!ex_all) {
            ctx->seg_teach_X.clear();
            ctx->seg_teach_Y.clear();
            ctx->seg_teach_idx = -1;
        }
    }
}

static void ml_rt_hook_on_segment_guard(void *ctx_ptr, MPI_Comm comm, int seg_idx, bool guard_ok)
{
    MlOpRtCtx *ctx = (MlOpRtCtx *)ctx_ptr;
    const bool has_match = (ctx->seg_teach_idx == seg_idx && guard_ok &&
                            !ctx->seg_teach_X.empty() && !ctx->seg_teach_Y.empty());
    int loc_res_ok = 1;
    if(has_match) {
        try {
            ctx->win_teach_X.reserve(ctx->win_teach_X.size() + ctx->seg_teach_X.size());
            ctx->win_teach_Y.reserve(ctx->win_teach_Y.size() + ctx->seg_teach_Y.size());
        } catch(...) {
            loc_res_ok = 0;
        }
    }
    int all_res_ok = loc_res_ok;
    if(comm != MPI_COMM_NULL) {
        MPI_Allreduce(&loc_res_ok, &all_res_ok, 1, MPI_INT, MPI_LAND, comm);
    }
    if(has_match && all_res_ok != 0) {
        ctx->flush_staged_seg_teach();
    } else if(ctx->seg_teach_idx == seg_idx) {
        ctx->seg_teach_X.clear();
        ctx->seg_teach_Y.clear();
        ctx->seg_teach_idx = -1;
    }
}

static void ml_rt_hook_on_guard_fallback(void *ctx_ptr, bool was_warm)
{
    MlOpRtCtx *ctx = (MlOpRtCtx *)ctx_ptr;
    ctx->stat_guard_fallbacks++;
    if(was_warm) {
        ctx->rejected_gen      = ctx->verified_gen;
        ctx->published         = 0;
        ctx->validated_xwin    = 0;
        ctx->win_used_warm     = false;
        ctx->win_warm_disabled = true;
        ctx->win_pred_fresh    = false;
        ctx->release_win_lease();
    }
}

static void ml_rt_hook_finish_window(void *ctx_ptr, MPI_Comm comm, uint64_t topo_epoch, double lum_tot_now)
{
    ml_engine_dispatch_idle_tasks(ML_IDLE_PHASE_TIMESTEP);
    MlOpRtCtx *ctx = (MlOpRtCtx *)ctx_ptr;
    /* All accepted segments were already committed by ml_rt_hook_on_segment_guard;
     * never flush unguarded rows at window finish (discard defensively if non-empty). */
    ctx->seg_teach_X.clear();
    ctx->seg_teach_Y.clear();
    ctx->seg_teach_idx = -1;
    ctx->release_win_lease();
    ctx->windows_seen++;
    const int n_sam = (int)(ctx->win_teach_Y.size() / (size_t)ML_RT_NN_OUT);
    if(!ctx->win_used_warm) {
        (void)ml_rt_submit_async_dag_train(comm, topo_epoch, ctx->win_teach_X, ctx->win_teach_Y, n_sam, lum_tot_now);
    }
}

} /* anonymous namespace */

/* ============================================================================
 * Public Lifecycle, Telemetry & Super-Step Wrapper API
 * ============================================================================ */

bool ml_op_rt_init(void)
{
    if(g_ml_rt_ctx.op_id >= 0) {return true;}
    MlOperatorSpec sp{};
    std::snprintf(sp.name, sizeof(sp.name), "ml_op_rt_macro");
    sp.n_slots              = 1;
    sp.topology_invariant   = 1;
    sp.arch.in_dim          = ML_RT_NN_IN;
    sp.arch.raw_out_dim     = ML_RT_NN_OUT;
    sp.arch.val_target_dim  = ML_RT_NN_OUT;
    sp.arch.grad_target_dim = 0;
    sp.arch.head_kind       = ML_HEAD_VECTOR;
    sp.arch.n_layers        = 3;
    sp.arch.n_aux           = (uint32_t)ML_RT_AUX_COUNT;
    sp.arch.layers[0]       = {ML_LAYER_DENSE, ML_RT_NN_IN, ML_RT_NN_H,   ML_ACT_TANH,   0, 0, 0, 0};
    sp.arch.layers[1]       = {ML_LAYER_DENSE, ML_RT_NN_H,  ML_RT_NN_H,   ML_ACT_TANH,   0, 0, 0, 0};
    sp.arch.layers[2]       = {ML_LAYER_DENSE, ML_RT_NN_H,  ML_RT_NN_OUT, ML_ACT_LINEAR, 0, 0, 0, 0};
    sp.loss                 = {ML_LOSS_HUBER_ABS, 0.1, 0.25, 1.0, 0.0};
    sp.opt                  = {ML_OPT_ADAM, 0.01, 1.0e-4, 10.0};
    sp.gate                 = {0.20, 0.45, 1.20, 0.1, 0.05};
    const int id = ml_engine_register_operator(sp, false);
    if(id < 0) {return false;}
    g_ml_rt_ctx.op_id     = id;
    g_ml_rt_ctx.finalized = 0;
    return true;
}

void ml_op_rt_reset_published(void)
{
    g_ml_rt_ctx.release_win_lease();
    g_ml_rt_ctx.published      = 0;
    g_ml_rt_ctx.validated_xwin = 0;
    g_ml_rt_ctx.verified_gen   = 0ULL;
    g_ml_rt_ctx.rejected_gen   = 0ULL;
    g_ml_rt_ctx.windows_seen   = 0;
}

bool ml_op_rt_serialize_restart_blob(std::vector<uint8_t> &out)
{
    out.clear();
    auto push_raw = [&](const void *p, size_t n) {
        const uint8_t *b = static_cast<const uint8_t *>(p);
        out.insert(out.end(), b, b + n);
    };
    const uint32_t ver     = 1u;
    const uint32_t ring_sz = (uint32_t)MlOpRtCtx::HOLDOUT_RING_SZ;
    const uint32_t rec_w   = (uint32_t)(ML_RT_NN_IN + ML_RT_NN_OUT + 1);
    push_raw(&ver, sizeof(ver));
    push_raw(&ring_sz, sizeof(ring_sz));
    push_raw(&rec_w, sizeof(rec_w));
    push_raw(&g_ml_rt_ctx.next_holdout_tok, sizeof(uint64_t));
    push_raw(&g_ml_rt_ctx.rejected_gen, sizeof(uint64_t));
    for(int s = 0; s < MlOpRtCtx::HOLDOUT_RING_SZ; s++) {
        const auto &sl = g_ml_rt_ctx.holdout_ring[s];
        const uint32_t cnt = (sl.cnt > 0 && sl.recs.size() == (size_t)sl.cnt * (size_t)rec_w)
                                 ? (uint32_t)sl.cnt : 0u;
        const uint64_t tok = (cnt > 0u) ? sl.token : 0ULL;
        push_raw(&tok, sizeof(tok));
        push_raw(&cnt, sizeof(cnt));
        if(cnt > 0u) {
            push_raw(sl.recs.data(), (size_t)cnt * (size_t)rec_w * sizeof(double));
        }
    }
    return true;
}

bool ml_op_rt_restore_restart_blob(const uint8_t *data, size_t len)
{
    if(!data || len < 3u * sizeof(uint32_t) + 2u * sizeof(uint64_t)) {return false;}
    size_t off = 0u;
    auto pop_raw = [&](void *dst, size_t n) -> bool {
        if(off + n > len) {return false;}
        std::memcpy(dst, data + off, n);
        off += n;
        return true;
    };
    uint32_t ver = 0u, ring_sz = 0u, rec_w = 0u;
    uint64_t next_tok = 1ULL, rej_gen = 0ULL;
    if(!pop_raw(&ver, sizeof(ver)) || !pop_raw(&ring_sz, sizeof(ring_sz)) || !pop_raw(&rec_w, sizeof(rec_w)) ||
       !pop_raw(&next_tok, sizeof(next_tok)) || !pop_raw(&rej_gen, sizeof(rej_gen))) {return false;}
    const uint32_t exp_rec_w = (uint32_t)(ML_RT_NN_IN + ML_RT_NN_OUT + 1);
    if(ver != 1u || ring_sz != (uint32_t)MlOpRtCtx::HOLDOUT_RING_SZ || rec_w != exp_rec_w || next_tok == 0ULL) {
        return false;
    }
    try {
        MlOpRtCtx::HoldoutSlot tmp_ring[MlOpRtCtx::HOLDOUT_RING_SZ];
        for(uint32_t s = 0u; s < ring_sz; s++) {
            uint64_t tok = 0ULL;
            uint32_t cnt = 0u;
            if(!pop_raw(&tok, sizeof(tok)) || !pop_raw(&cnt, sizeof(cnt))) {return false;}
            if(cnt > (uint32_t)ML_RT_MAX_TEACH) {return false;}
            tmp_ring[s].token = tok;
            tmp_ring[s].cnt   = (int)cnt;
            if(cnt > 0u) {
                const size_t n_dbl = (size_t)cnt * (size_t)rec_w;
                tmp_ring[s].recs.resize(n_dbl);
                if(!pop_raw(tmp_ring[s].recs.data(), n_dbl * sizeof(double))) {return false;}
                for(double v : tmp_ring[s].recs) {if(!std::isfinite(v)) {return false;}}
            }
        }
        if(off != len) {return false;}
        g_ml_rt_ctx.next_holdout_tok = next_tok;
        g_ml_rt_ctx.verified_gen     = 0ULL; /* re-run exact held-out RMSE gate against persisted holdout rows */
        g_ml_rt_ctx.rejected_gen     = rej_gen;
        for(int s = 0; s < MlOpRtCtx::HOLDOUT_RING_SZ; s++) {
            g_ml_rt_ctx.holdout_ring[s] = std::move(tmp_ring[s]);
        }
        return true;
    } catch(...) {
        return false;
    }
}

void ml_op_rt_finalize(void)
{
    if(g_ml_rt_ctx.finalized) {return;}
    g_ml_rt_ctx.finalized = 1;
    g_ml_rt_ctx.release_win_lease();
    g_ml_rt_ctx.ws.free_all();
    uint64_t c_calls = 0, c_sub = 0, c_pcg = 0, c_cap = 0, c_gfb = 0, c_fct = 0;
    double c_ms = 0.0;
    rt_implicit_schur_get_stats(&c_calls, &c_sub, &c_pcg, &c_cap, &c_gfb, &c_fct, &c_ms);
    if(ThisTask == 0 && g_ml_rt_ctx.stat_calls > 0ULL) {
        printf("ML_OP_RT summary: calls=%llu warm_win=%llu cold_win=%llu warm_uses=%llu async_sub=%llu "
               "substeps=%llu pcg_iters=%llu cap_vetoes=%llu guard_fb=%llu fct_hits=%llu "
               "pub=%d xval=%d rmse=%.4f train_ms=%.2f eval_ms=%.2f\n",
               (unsigned long long)g_ml_rt_ctx.stat_calls,
               (unsigned long long)g_ml_rt_ctx.stat_warm_windows,
               (unsigned long long)g_ml_rt_ctx.stat_cold_windows,
               (unsigned long long)g_ml_rt_ctx.stat_warm_uses,
               (unsigned long long)g_ml_rt_ctx.stat_async_submits,
               (unsigned long long)c_sub,
               (unsigned long long)c_pcg,
               (unsigned long long)c_cap,
               (unsigned long long)c_gfb,
               (unsigned long long)c_fct,
               g_ml_rt_ctx.published, g_ml_rt_ctx.validated_xwin,
               g_ml_rt_ctx.last_val_rmse, g_ml_rt_ctx.stat_train_ms, g_ml_rt_ctx.stat_eval_ms);
        fflush(stdout);
    }
}

void ml_op_rt_get_stats(uint64_t *calls, uint64_t *substeps, uint64_t *cap_vetoes,
                        uint64_t *guard_fallbacks, double *train_ms, double *eval_ms)
{
    uint64_t c_calls = 0, c_sub = 0, c_pcg = 0, c_cap = 0, c_gfb = 0, c_fct = 0;
    double c_ms = 0.0;
    rt_implicit_schur_get_stats(&c_calls, &c_sub, &c_pcg, &c_cap, &c_gfb, &c_fct, &c_ms);
    if(calls)           {*calls           = g_ml_rt_ctx.stat_calls;}
    if(substeps)        {*substeps        = c_sub;}
    if(cap_vetoes)      {*cap_vetoes      = c_cap;}
    if(guard_fallbacks) {*guard_fallbacks = c_gfb;}
    if(train_ms)        {*train_ms        = g_ml_rt_ctx.stat_train_ms;}
    if(eval_ms)         {*eval_ms         = g_ml_rt_ctx.stat_eval_ms;}
}

bool ml_op_rt_solve_window_collective(MPI_Comm comm, uint64_t topo_epoch,
                                      int mode, bool is_modeb, double dt_w,
                                      const double x_cut[3], double r_cut,
                                      const int *core_gas_idx, int n_core_gas_loc,
                                      const double *core_pos_end,
                                      const double *core_vel_end,
                                      const double *core_u_hydro_end,
                                      const int *core_src_idx, int n_core_src_loc,
                                      MlRtWindowResult &res_out)
{
    const auto t0 = std::chrono::steady_clock::now();
    MlRtLeaseScopeGuard lease_guard(&g_ml_rt_ctx);
    RtImplicitWarmStartHooks hooks{};
    const RtImplicitWarmStartHooks *hooks_ptr = nullptr;
    int classical_mode = RT_IMPLICIT_MODE_SCHUR_PCG;
    if(mode == 2) {
        classical_mode = RT_IMPLICIT_MODE_EXPLICIT_FCT;
    } else if(mode == 1 && !ml_whole_state_requires_native_all_ops()) {
        classical_mode          = RT_IMPLICIT_MODE_SCHUR_PCG;
        hooks.ctx               = &g_ml_rt_ctx;
        hooks.prepare_window    = ml_rt_hook_prepare_window;
        hooks.predict_warm_dev  = ml_rt_hook_predict_warm_dev;
        hooks.after_solve_dev   = ml_rt_hook_after_solve_dev;
        hooks.on_segment_guard  = ml_rt_hook_on_segment_guard;
        hooks.on_guard_fallback = ml_rt_hook_on_guard_fallback;
        hooks.finish_window     = ml_rt_hook_finish_window;
        hooks_ptr               = &hooks;
    }
    const bool ok = rt_implicit_solve_region_collective(
        comm, topo_epoch, classical_mode, is_modeb,
        /*allow_explicit_fallback=*/true, /*allow_nonfatal_probe=*/true,
        dt_w, x_cut, r_cut,
        core_gas_idx, n_core_gas_loc,
        core_pos_end, core_vel_end, core_u_hydro_end,
        core_src_idx, n_core_src_loc,
        res_out, hooks_ptr, 0);
    if(ok) {
        g_ml_rt_ctx.stat_calls++;
        if(res_out.used_warm_start) {g_ml_rt_ctx.stat_warm_windows++;}
        else                        {g_ml_rt_ctx.stat_cold_windows++;}
        g_ml_rt_ctx.stat_eval_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return ok;
}

bool ml_op_rt_check_crosscut_feasible(int n_bands,
                                      const double *rad_e_cross_band_glob,
                                      double m_gas_committed_glob,
                                      const double *e_rad_committed_glob)
{
    return rt_implicit_check_crosscut_feasible(n_bands, rad_e_cross_band_glob,
                                               m_gas_committed_glob, e_rad_committed_glob);
}

bool ml_op_rt_apply_window_commit(const int *p_idx, int ng,
                                  const MlRtWindowResult *rt_res,
                                  const double *rad_e_cross_band_glob,
                                  double m_gas_committed_glob,
                                  const double *e_rad_committed_glob)
{
    return rt_implicit_apply_region_commit(p_idx, ng, rt_res, rad_e_cross_band_glob,
                                           m_gas_committed_glob, e_rad_committed_glob);
}

bool ml_op_rt_eval_superstep_batch(const int *p_idx, int ng,
                                   const double *rad_e_cross_band_glob,
                                   double m_gas_committed_glob,
                                   const double *e_rad_committed_glob)
{
    return rt_implicit_apply_region_commit(p_idx, ng, nullptr, rad_e_cross_band_glob,
                                           m_gas_committed_glob, e_rad_committed_glob);
}

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool ml_op_rt_self_test_all(MPI_Comm comm)
{
    int ok = 1;
#ifdef RT_IMPLICIT_SCHUR_SELF_TEST
    if(!rt_implicit_schur_self_test_all(comm)) {ok = 0;}
#endif
    /* 1. Reset Engine 1 cleanly + ML warm-start registration + 12->24->24->1 MLP & norm-aux pack/unpack sanity */
    ml_engine_finalize();
    ml_engine_init();
    g_ml_rt_ctx.op_id = -1;
    if(!ml_op_rt_init()) {ok = 0;}
    double par[ML_RT_NN_H * ML_RT_NN_IN + ML_RT_NN_H +
               ML_RT_NN_H * ML_RT_NN_H  + ML_RT_NN_H +
               ML_RT_NN_OUT * ML_RT_NN_H + ML_RT_NN_OUT];
    for(size_t k = 0; k < sizeof(par) / sizeof(par[0]); k++) {par[k] = 0.01 * (double)((int)(k % 7) - 3);}
    double xin[ML_RT_NN_IN];
    for(int f = 0; f < ML_RT_NN_IN; f++) {xin[f] = 0.1 * (double)(f - 6);}
    double yout[ML_RT_NN_OUT] = {0.0};
    ml_rt_mlp_eval_dev(par, xin, yout);
    if(!std::isfinite(yout[0])) {ok = 0;}

    /* 2. End-to-end async Engine 1 DAG submit -> idle pump -> collective publish
     *    -> zero-copy device lease parity + negative-control bad-model RMSE rejection */
    if(!ml_engine_alloc_generic_pools()) {ok = 0;}
    int ok_pre_all = 0;
    MPI_Allreduce(&ok, &ok_pre_all, 1, MPI_INT, MPI_LAND, comm);
    if(!ok_pre_all) {ok = 0;}
    if(ok_pre_all) {
        constexpr int N_SYN = 512;
        std::vector<double> X_syn((size_t)N_SYN * (size_t)ML_RT_NN_IN, 0.0);
        std::vector<double> Y_syn((size_t)N_SYN, 0.0);
        for(int s = 0; s < N_SYN; s++) {
            double y_acc = 0.0;
            for(int f = 0; f < ML_RT_NN_IN; f++) {
                double v = std::sin(0.13 * (double)(s + 1) * (double)(f + 1));
                if(f == 7) {v = 0.5 + 0.5 * std::fabs(v);} /* non-negative source feature */
                X_syn[(size_t)s * (size_t)ML_RT_NN_IN + (size_t)f] = v;
                if(f < 4) {y_acc += 0.25 * v;}
            }
            Y_syn[(size_t)s] = 0.4 * std::tanh(y_acc);
        }
        ml_op_rt_reset_published();
        const uint64_t topo = 10ULL;
        if(!ml_rt_submit_async_dag_train(comm, topo, X_syn, Y_syn, N_SYN, 1.0)) {ok = 0;}
        /* Pump Engine 1 async DAG explicitly on Rank 0 (unit harness has no run.cc idle loop) */
        if(ThisTask == 0) {
            for(int p = 0; p < 64 && !ml_engine_has_staged_publish(); p++) {
                (void)ml_engine_dag_dispatch(ML_IDLE_PHASE_EXPLICIT, true);
                (void)ml_engine_dag_poll();
            }
        }
        int n_pub = ml_engine_collective_publish(comm, topo);
        if(n_pub < 1) {ok = 0;}

        /* Acquire zero-copy device-pinned lease and verify exact aux unpack + physical RMSE pass */
        MlModelIdentity pid{};
        MlModelLease lease{};
        MlRtNormBox nb_dec{};
        MlRtExecSpace fg_exec{};
        const int lease_ok_loc = (ml_engine_get_published_identity(g_ml_rt_ctx.op_id, 0, pid) &&
                                  ml_engine_acquire_lease_pinned_raw(g_ml_rt_ctx.op_id, 0, &fg_exec, pid, lease, false) &&
                                  lease.dev_params != nullptr &&
                                  ml_rt_unpack_norm_aux(lease.host_aux, lease.arch.n_aux, nb_dec)) ? 1 : 0;
        int lease_ok_all = 0;
        MPI_Allreduce(&lease_ok_loc, &lease_ok_all, 1, MPI_INT, MPI_LAND, comm);
        if(!lease_ok_all) {
            if(lease.active) {(void)ml_engine_release_lease_raw(lease, &fg_exec);}
            ok = 0;
        } else {
            if(!ml_rt_verify_new_generation_rmse_collective(comm, &g_ml_rt_ctx, lease, nb_dec)) {ok = 0;}
            /* Device-vs-host parity on leased dev_params */
            const double *d_p = lease.dev_params;
            Kokkos::View<double*, MlRtMemSpace> d_out(Kokkos::view_alloc(fg_exec, "ml_rt_u_out"), 1);
            Kokkos::parallel_for("ml_rt_u_eval", Kokkos::RangePolicy<MlRtExecSpace>(fg_exec, 0, 1),
                KOKKOS_LAMBDA(const int) {
                    double xi[ML_RT_NN_IN], yo[ML_RT_NN_OUT];
                    for(int f = 0; f < ML_RT_NN_IN; f++) {xi[f] = 0.1 * (double)(f - 6);}
                    ml_rt_mlp_eval_dev(d_p, xi, yo);
                    d_out(0) = yo[0];
                });
            auto h_out = Kokkos::create_mirror_view(d_out);
            Kokkos::deep_copy(fg_exec, h_out, d_out);
            fg_exec.fence();
            std::vector<double> h_par(lease.arch.n_params, 0.0);
            double yo_h[ML_RT_NN_OUT] = {0.0};
            if(!ml_engine_copy_leased_params_host(lease, h_par.data(), lease.arch.n_params)) {ok = 0;}
            ml_rt_mlp_eval_dev(h_par.data(), xin, yo_h);
            if(std::fabs(h_out(0) - yo_h[0]) > 1.0e-12) {ok = 0;}

            /* Negative controls (P0-2 & P1-1):
             * (a) Missing/mismatched holdout token MUST fail closed!
             * (b) Corrupting matching holdout targets by +5.0 MUST reject! */
            MlRtNormBox nb_badtok = nb_dec;
            nb_badtok.holdout_token = nb_dec.holdout_token + 9999ULL;
            if(ml_rt_verify_new_generation_rmse_collective(comm, &g_ml_rt_ctx, lease, nb_badtok)) {ok = 0;}

            auto &sl = g_ml_rt_ctx.holdout_ring[nb_dec.holdout_token % (uint64_t)MlOpRtCtx::HOLDOUT_RING_SZ];
            std::vector<double> saved_ho = sl.recs;
            const int rec_w = ML_RT_NN_IN + ML_RT_NN_OUT + 1;
            for(int k = 0; k < sl.cnt; k++) {
                sl.recs[(size_t)k * (size_t)rec_w + (size_t)ML_RT_NN_IN] += 5.0;
            }
            if(ml_rt_verify_new_generation_rmse_collective(comm, &g_ml_rt_ctx, lease, nb_dec)) {ok = 0;}
            sl.recs = saved_ho;
            (void)ml_engine_release_lease_raw(lease, &fg_exec);
        }
    }

    int g_ok = 0;
    MPI_Allreduce(&ok, &g_ok, 1, MPI_INT, MPI_LAND, comm);
    if(ThisTask == 0) {
        printf("ML_OP_RT_UNIT_ADAPTER: %s (in=%d h=%d out=%d async_dag=1 neg_ctrl=1)\n",
               g_ok ? "PASS" : "FAIL", ML_RT_NN_IN, ML_RT_NN_H, ML_RT_NN_OUT);
        fflush(stdout);
    }
    return (g_ok != 0);
}
#endif

#endif /* ML_NEURAL_POTENTIAL && RADTRANSFER && RT_IMPLICIT_SCHUR_CORE */
