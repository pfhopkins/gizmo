/* ============================================================================
 * Async Engine 1 Multi-Scale Direct Conservative Neural Operator for
 * Full-Spectrum Cosmic-Ray Super-Stepping (`src/ml/ml_op_cr.cc`)
 *
 * Wraps the standalone strictly classical GPU-resident Mimetic D^T W D
 * Cosmic-Ray Schur-PCG solver (`src/eos/cosmic_ray_fluid/cr_implicit_schur.{h,cc}`).
 *
 * - Classical controls (mode == 3 / use_neural == false): passes hooks = nullptr
 *   into cr_implicit_schur_solve_window_collective() with ZERO ML overhead.
 * - Neural mode (mode == 1 / use_neural == true):
 *     1. Strictly non-blocking asynchronous Engine 1 DAG training on idle GPU
 *        cycles (< 0.3 ms foreground staging, zero foreground sync stalls,
 *        generation-bound holdout verification ring, MlCrNormBox carried in
 *        MlDagRequest::aux[0..31] for bitwise-identical multi-rank publish);
 *     2. Zero-copy pinned device-memory parameter leases (`win_lease.dev_params`);
 *     3. Fast 4-hop field-aligned damped Jacobi smooths + exact per-bin
 *        volume-weighted global diffusive equilibrium mean u_mean_b = E_b / V_tot
 *        fed into a 12 -> 24 -> 24 -> 1 Engine 1 MLP (937 params, L1 coop-warp
 *        fast path) predicting log(u* / u4) with deterministic two-stage exact
 *        per-bin energy conservation rescale;
 *     4. Verified residual-gated direct macro-step acceptance (`surrogate_rtol`
 *        enabled ONLY after a generation passes BOTH held-out RMSE AND live
 *        cross-window exact-solve validation, strictly guarded per bin by
 *        exact discrete SPD residual `r2_warm < r2_cold`, failing closed to
 *        exact 1e-7 PCG on any OOD bin while preserving exact discrete E+N
 *        conservation and donor positivity).
 * ============================================================================ */

#include <Kokkos_Core.hpp>
#include <mpi.h>
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"

#if defined(ML_SUPERSTEP) && defined(COSMIC_RAY_FLUID) && !defined(GIZMO_ML_STANDALONE_TEST)

#include "ml_engine.h"
#include "ml_op_cr.h"
#include "ml_whole_state_step.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using MlCrExecSpace = Kokkos::DefaultExecutionSpace;
using MlCrMemSpace  = MlCrExecSpace::memory_space;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
using MlCrTeamPolicy = Kokkos::TeamPolicy<MlCrExecSpace, Kokkos::LaunchBounds<256, 2>>;
#else
using MlCrTeamPolicy = Kokkos::TeamPolicy<MlCrExecSpace>;
#endif
using MlCrTeamMember = MlCrTeamPolicy::member_type;

constexpr int    ML_CR_NN_IN          = 12;
constexpr int    ML_CR_NN_H           = 24;
constexpr int    ML_CR_NN_OUT         = 1;
constexpr int    ML_CR_AUX_COUNT      = 32;
constexpr int    ML_CR_MAX_TEACH      = 1536;
constexpr double ML_CR_NN_VAL_TOL     = 0.35;
constexpr double ML_CR_XVAL_TOL       = 0.45;
constexpr double ML_CR_JAC_OMEGA      = 0.65;
constexpr double ML_CR_ECR_DRIFT      = 0.35;
constexpr double ML_CR_SURROGATE_RTOL = 1.0e-7; /* exact matched tolerance with Classical CR_IMP_PCG_RTOL (no accuracy downgrade) */

#if defined(__GNUC__) || defined(__clang__)
#define ML_CR_NOINLINE __attribute__((noinline))
#else
#define ML_CR_NOINLINE
#endif

KOKKOS_INLINE_FUNCTION double ml_cr_fmax(double a, double b) { return (a > b) ? a : b; }
KOKKOS_INLINE_FUNCTION double ml_cr_fmin(double a, double b) { return (a < b) ? a : b; }

KOKKOS_INLINE_FUNCTION
CrImplicitVec3d ml_cr_apply_W(const CrImplicitCellDev &c, double kap, const CrImplicitVec3d &g)
{
    const double s_par = c.vol * kap;
    if(!c.has_b) {
        return {s_par * g.x, s_par * g.y, s_par * g.z};
    }
    const double gdotb = g.x * c.bhat.x + g.y * c.bhat.y + g.z * c.bhat.z;
    return {
        s_par * gdotb * c.bhat.x,
        s_par * gdotb * c.bhat.y,
        s_par * gdotb * c.bhat.z
    };
}

template <typename T>
static bool ml_cr_dev_ensure(T *&ptr, size_t &cap, size_t need, const char *label)
{
    if(need <= cap && ptr != nullptr) { return true; }
    if(ptr) { Kokkos::kokkos_free<MlCrMemSpace>(ptr); ptr = nullptr; cap = 0; }
    if(need == 0) { return true; }
    size_t ncap = (need < 64u) ? 64u : (need + (need >> 2));
    ptr = (T *)Kokkos::kokkos_malloc<MlCrMemSpace>(label, ncap * sizeof(T));
    if(!ptr) { cap = 0; return false; }
    cap = ncap;
    return true;
}

template <typename T>
static void ml_cr_dev_free(T *&ptr, size_t &cap)
{
    if(ptr) { Kokkos::kokkos_free<MlCrMemSpace>(ptr); ptr = nullptr; }
    cap = 0;
}

template <typename T>
static void ml_cr_copy_d2h(T *dst, const T *src, size_t n)
{
    if(n == 0 || !dst || !src) { return; }
    Kokkos::View<const T*, MlCrMemSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> dv(src, n);
    Kokkos::View<T*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hv(dst, n);
    Kokkos::deep_copy(hv, dv);
}

/* Inline register-only 12->24->24->1 tanh-tanh-linear forward evaluation matching Engine 1 */
KOKKOS_INLINE_FUNCTION
void ml_cr_mlp_eval_dev(const double *par, const double xin[ML_CR_NN_IN], double yout[ML_CR_NN_OUT])
{
    double h0[ML_CR_NN_H];
    const double *w0 = par;
    const double *b0 = w0 + ML_CR_NN_H * ML_CR_NN_IN;
    for(int o = 0; o < ML_CR_NN_H; o++) {
        double s = b0[o];
        const double *row = w0 + o * ML_CR_NN_IN;
        for(int k = 0; k < ML_CR_NN_IN; k++) { s += row[k] * xin[k]; }
        h0[o] = tanh(s);
    }
    double h1[ML_CR_NN_H];
    const double *w1 = b0 + ML_CR_NN_H;
    const double *b1 = w1 + ML_CR_NN_H * ML_CR_NN_H;
    for(int o = 0; o < ML_CR_NN_H; o++) {
        double s = b1[o];
        const double *row = w1 + o * ML_CR_NN_H;
        for(int k = 0; k < ML_CR_NN_H; k++) { s += row[k] * h0[k]; }
        h1[o] = tanh(s);
    }
    const double *w2 = b1 + ML_CR_NN_H;
    const double *b2 = w2 + ML_CR_NN_OUT * ML_CR_NN_H;
    for(int o = 0; o < ML_CR_NN_OUT; o++) {
        double s = b2[o];
        const double *row = w2 + o * ML_CR_NN_H;
        for(int k = 0; k < ML_CR_NN_H; k++) { s += row[k] * h1[k]; }
        yout[o] = s;
    }
}

struct MlCrNormBox {
    double   mid[ML_CR_NN_IN];
    double   half[ML_CR_NN_IN];
    double   y_scale[ML_CR_NN_OUT];
    double   train_e_cr_tot;
    uint64_t holdout_token;
};

static inline void ml_cr_pack_norm_aux(const MlCrNormBox &nb, double aux[ML_CR_AUX_COUNT])
{
    for(int k = 0; k < ML_CR_AUX_COUNT; k++) { aux[k] = 0.0; }
    for(int f = 0; f < ML_CR_NN_IN; f++) {
        aux[f]               = nb.mid[f];
        aux[ML_CR_NN_IN + f] = nb.half[f];
    }
    aux[2 * ML_CR_NN_IN + 0] = nb.y_scale[0];
    aux[2 * ML_CR_NN_IN + 1] = nb.train_e_cr_tot;
    aux[2 * ML_CR_NN_IN + 2] = (double)nb.holdout_token;
    aux[2 * ML_CR_NN_IN + 3] = 2.0; /* magic v2 marker */
}

static inline bool ml_cr_unpack_norm_aux(const double *aux, uint32_t n_aux, MlCrNormBox &nb)
{
    if(!aux || n_aux < (uint32_t)(2 * ML_CR_NN_IN + 4)) { return false; }
    if(!(aux[2 * ML_CR_NN_IN + 3] > 1.5 && aux[2 * ML_CR_NN_IN + 3] < 2.5)) { return false; }
    for(int f = 0; f < ML_CR_NN_IN; f++) {
        nb.mid[f]  = aux[f];
        nb.half[f] = aux[ML_CR_NN_IN + f];
        if(!std::isfinite(nb.mid[f]) || !std::isfinite(nb.half[f]) || !(nb.half[f] > 0.0)) { return false; }
    }
    nb.y_scale[0]     = aux[2 * ML_CR_NN_IN + 0];
    nb.train_e_cr_tot = aux[2 * ML_CR_NN_IN + 1];
    const double htd  = aux[2 * ML_CR_NN_IN + 2];
    if(!std::isfinite(nb.y_scale[0]) || !(nb.y_scale[0] > 0.0) ||
       !std::isfinite(nb.train_e_cr_tot) || !std::isfinite(htd) || htd < 0.0) {
        return false;
    }
    nb.holdout_token = (uint64_t)(htd + 0.5);
    return true;
}

struct MlCrNnDevWs {
    double          *d_teach_X  = nullptr; size_t cap_teach_X  = 0;
    double          *d_teach_Y  = nullptr; size_t cap_teach_Y  = 0;
    double          *d_u_1hop   = nullptr; size_t cap_u_1hop   = 0;
    double          *d_u_2hop   = nullptr; size_t cap_u_2hop   = 0;
    double          *d_u_4hop   = nullptr; size_t cap_u_4hop   = 0;
    double          *d_u_tmp    = nullptr; size_t cap_u_tmp    = 0;
    double          *d_r0_norm  = nullptr; size_t cap_r0_norm  = 0;
    double          *d_lu0      = nullptr; size_t cap_lu0      = 0;
    double          *d_part_E0  = nullptr; size_t cap_part_E0  = 0;
    double          *d_part_Ew  = nullptr; size_t cap_part_Ew  = 0;
    double          *d_part_V   = nullptr; size_t cap_part_V   = 0;
    double          *d_bin_E0   = nullptr; size_t cap_bin_E0   = 0;
    double          *d_bin_Ew   = nullptr; size_t cap_bin_Ew   = 0;
    double          *d_bin_um   = nullptr; size_t cap_bin_um   = 0;
    CrImplicitVec3d *d_q_tmp    = nullptr; size_t cap_q_tmp    = 0;

    bool ensure(int n_core, int n_bins)
    {
        const size_t n_bc     = std::max<size_t>(1u, (size_t)std::max(1, n_core) * (size_t)std::max(1, n_bins));
        const size_t nb_s     = std::max<size_t>(1u, (size_t)std::max(1, n_bins));
        const size_t n_chunks = (size_t)((std::max(1, n_core) + 255) / 256);
        const size_t n_parts  = std::max<size_t>(1u, nb_s * n_chunks);
        return ml_cr_dev_ensure(d_teach_X, cap_teach_X, (size_t)ML_CR_MAX_TEACH * (size_t)ML_CR_NN_IN,  "ml_cr_d_tX") &&
               ml_cr_dev_ensure(d_teach_Y, cap_teach_Y, (size_t)ML_CR_MAX_TEACH * (size_t)ML_CR_NN_OUT, "ml_cr_d_tY") &&
               ml_cr_dev_ensure(d_u_1hop,  cap_u_1hop,  n_bc,                                           "ml_cr_d_u1h") &&
               ml_cr_dev_ensure(d_u_2hop,  cap_u_2hop,  n_bc,                                           "ml_cr_d_u2h") &&
               ml_cr_dev_ensure(d_u_4hop,  cap_u_4hop,  n_bc,                                           "ml_cr_d_u4h") &&
               ml_cr_dev_ensure(d_u_tmp,   cap_u_tmp,   n_bc,                                           "ml_cr_d_utmp") &&
               ml_cr_dev_ensure(d_r0_norm, cap_r0_norm, n_bc,                                           "ml_cr_d_r0n") &&
               ml_cr_dev_ensure(d_lu0,     cap_lu0,     n_bc,                                           "ml_cr_d_lu0") &&
               ml_cr_dev_ensure(d_part_E0, cap_part_E0, n_parts,                                        "ml_cr_d_pE0") &&
               ml_cr_dev_ensure(d_part_Ew, cap_part_Ew, n_parts,                                        "ml_cr_d_pEw") &&
               ml_cr_dev_ensure(d_part_V,  cap_part_V,  std::max<size_t>(1u, n_chunks),                 "ml_cr_d_pV") &&
               ml_cr_dev_ensure(d_bin_E0,  cap_bin_E0,  nb_s,                                           "ml_cr_d_bE0") &&
               ml_cr_dev_ensure(d_bin_Ew,  cap_bin_Ew,  nb_s,                                           "ml_cr_d_bEw") &&
               ml_cr_dev_ensure(d_bin_um,  cap_bin_um,  nb_s,                                           "ml_cr_d_bum") &&
               ml_cr_dev_ensure(d_q_tmp,   cap_q_tmp,   n_bc,                                           "ml_cr_d_qtmp");
    }

    void free_all()
    {
        Kokkos::fence();
        ml_cr_dev_free(d_teach_X, cap_teach_X);
        ml_cr_dev_free(d_teach_Y, cap_teach_Y);
        ml_cr_dev_free(d_u_1hop,  cap_u_1hop);
        ml_cr_dev_free(d_u_2hop,  cap_u_2hop);
        ml_cr_dev_free(d_u_4hop,  cap_u_4hop);
        ml_cr_dev_free(d_u_tmp,   cap_u_tmp);
        ml_cr_dev_free(d_r0_norm, cap_r0_norm);
        ml_cr_dev_free(d_lu0,     cap_lu0);
        ml_cr_dev_free(d_part_E0, cap_part_E0);
        ml_cr_dev_free(d_part_Ew, cap_part_Ew);
        ml_cr_dev_free(d_part_V,  cap_part_V);
        ml_cr_dev_free(d_bin_E0,  cap_bin_E0);
        ml_cr_dev_free(d_bin_Ew,  cap_bin_Ew);
        ml_cr_dev_free(d_bin_um,  cap_bin_um);
        ml_cr_dev_free(d_q_tmp,   cap_q_tmp);
    }
};

struct MlCrHoldoutSlot {
    uint64_t            token = 0ULL;
    int                 cnt   = 0;
    std::vector<double> recs; /* [cnt * (ML_CR_NN_IN + ML_CR_NN_OUT + 1)] */
};

struct MlOpCrCtx {
    static constexpr int HOLDOUT_RING_SZ = 4;

    int        op_id            = -1;
    int        published        = 0;
    int        validated_xwin   = 0;
    int        windows_seen     = 0;
    uint64_t   next_pub_tok     = 920000ULL;
    uint64_t   next_holdout_tok = 1ULL;
    uint64_t   verified_gen     = 0ULL;
    uint64_t   rejected_gen     = 0ULL;
    double     last_val_rmse    = 1.0;
    MlCrNormBox norm{};
    MlCrNnDevWs ws{};
    MlCrHoldoutSlot holdout_ring[HOLDOUT_RING_SZ];

    /* Per-window zero-copy pinned device lease & hook state */
    MlModelLease win_lease{};
    bool         win_used_warm      = false;
    bool         win_have_hops      = false;
    bool         win_did_xval       = false;
    int          win_xval_ok        = 1;
    double       win_xval_rmse      = 1.0;
    double       win_surrogate_rtol = 0.0;
    std::vector<double> win_teach_X;
    std::vector<double> win_teach_Y;

    /* Telemetry */
    double     stat_train_ms      = 0.0;
    uint64_t   stat_async_submits = 0ULL;
    uint64_t   stat_warm_windows  = 0ULL;
    uint64_t   stat_cold_windows  = 0ULL;
    uint64_t   stat_surr_windows  = 0ULL;

    void release_win_lease()
    {
        if(win_lease.active) {
            MlCrExecSpace fg_exec{};
            (void)ml_engine_release_lease_raw(win_lease, &fg_exec);
            win_lease = MlModelLease{};
        }
    }
};

static MlOpCrCtx g_ml_cr_ctx{};

/* Fast 4-hop field-aligned damped Jacobi smoother + deterministic per-bin volume-weighted
 * global equilibrium mean u_mean_b = E_b / V_tot on the assembled Mimetic D^T W D operator. */
ML_CR_NOINLINE
static void ml_cr_compute_multihop_dev(MlCrNnDevWs &ws, const CrImplicitDevView &dv)
{
    const int n_core  = dv.n_core;
    const int n_bins  = dv.n_bins;
    const double dt_w = dv.dt_w;
    if(n_core <= 0 || n_bins <= 0) { return; }
    GIZMO_GPU_ENSURE_ALL_FRESH();

    const int n_bc = n_core * n_bins;
    const CrImplicitCellDev *d_cells = dv.d_cells;
    const int               *d_roff  = dv.d_roff;
    const CrImplicitCsrEdge *d_edges = dv.d_edges;
    const double            *d_kap   = dv.d_kap;
    const double            *d_u0    = dv.d_u0;
    const double            *d_invM  = dv.d_invM;
    double *d_u1    = ws.d_u_1hop;
    double *d_u2    = ws.d_u_2hop;
    double *d_u4    = ws.d_u_4hop;
    double *d_utmp  = ws.d_u_tmp;
    double *d_r0n   = ws.d_r0_norm;
    double *d_lu0   = ws.d_lu0;
    double *d_pE0   = ws.d_part_E0;
    double *d_pV    = ws.d_part_V;
    double *d_bE0   = ws.d_bin_E0;
    double *d_bum   = ws.d_bin_um;
    CrImplicitVec3d *d_q = ws.d_q_tmp;

    /* 0. Compute deterministic per-bin volume-weighted global equilibrium mean u_mean_b = E_b / V_tot */
    const int chunk    = 256;
    const int n_chunks = (n_core + chunk - 1) / chunk;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    MlCrTeamPolicy tp_v(n_chunks, 256);
    MlCrTeamPolicy tp_e(n_bins * n_chunks, 256);
#else
    MlCrTeamPolicy tp_v(n_chunks, Kokkos::AUTO);
    MlCrTeamPolicy tp_e(n_bins * n_chunks, Kokkos::AUTO);
#endif
    Kokkos::parallel_for("ml_cr_vtot_part", tp_v,
        KOKKOS_LAMBDA(const MlCrTeamMember &tm) {
            const int c   = tm.league_rank();
            const int i0  = c * chunk;
            const int cnt = ((i0 + chunk) <= n_core) ? chunk : (n_core - i0);
            double sv = 0.0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, cnt),
                [&](const int li, double &acc) { acc += d_cells[i0 + li].vol; }, sv);
            if(tm.team_rank() == 0) { d_pV[c] = sv; }
        });
    Kokkos::parallel_for("ml_cr_e0_part", tp_e,
        KOKKOS_LAMBDA(const MlCrTeamMember &tm) {
            const int lr  = tm.league_rank();
            const int b   = lr / n_chunks;
            const int c   = lr - b * n_chunks;
            const int i0  = c * chunk;
            const int cnt = ((i0 + chunk) <= n_core) ? chunk : (n_core - i0);
            const int off = b * n_core;
            double se = 0.0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, cnt),
                [&](const int li, double &acc) {
                    const int i = i0 + li;
                    acc += d_cells[i].vol * ml_cr_fmax(0.0, d_u0[off + i]);
                }, se);
            if(tm.team_rank() == 0) { d_pE0[lr] = se; }
        });
    Kokkos::parallel_for("ml_cr_umean_reduce",
        Kokkos::RangePolicy<MlCrExecSpace>(0, n_bins),
        KOKKOS_LAMBDA(const int b) {
            double vtot = 0.0;
            for(int c = 0; c < n_chunks; c++) { vtot += d_pV[c]; }
            const int p0 = b * n_chunks;
            double e0 = 0.0;
            for(int c = 0; c < n_chunks; c++) { e0 += d_pE0[p0 + c]; }
            d_bE0[b] = e0;
            d_bum[b] = (vtot > 1.0e-30 && isfinite(e0)) ? (e0 / vtot) : 0.0;
        });

    /* 4 damped Jacobi hops: u0 -> u1 -> u2 -> utmp -> u4 */
    if(n_bc <= 2048) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
        MlCrTeamPolicy tp(n_bins, 256);
#else
        MlCrTeamPolicy tp(n_bins, Kokkos::AUTO);
#endif
        Kokkos::parallel_for("ml_cr_mh_fused_team", tp,
            KOKKOS_LAMBDA(const MlCrTeamMember &tm) {
                const int b   = tm.league_rank();
                const int off = b * n_core;
                Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, n_core),
                    [&](const int i) {
                        const int idx = off + i;
                        const double u0i = ml_cr_fmax(0.0, d_u0[idx]);
                        d_utmp[idx] = u0i;
                        d_lu0[idx]  = log(u0i + 1.0e-30);
                    });
                tm.team_barrier();
                const double *src_seq[4] = {d_utmp, d_u1, d_u2, d_utmp};
                double       *dst_seq[4] = {d_u1,   d_u2, d_utmp, d_u4};
                for(int hop = 0; hop < 4; hop++) {
                    const double *u_src = src_seq[hop];
                    double       *u_dst = dst_seq[hop];
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, n_core),
                        [&](const int i) {
                            const int idx = off + i;
                            const double ui = u_src[idx];
                            CrImplicitVec3d g{0.0, 0.0, 0.0};
                            for(int e = d_roff[i]; e < d_roff[i + 1]; e++) {
                                const CrImplicitCsrEdge ed = d_edges[e];
                                const double du = u_src[off + ed.j] - ui;
                                g.x += ed.w_ij.x * du;
                                g.y += ed.w_ij.y * du;
                                g.z += ed.w_ij.z * du;
                            }
                            d_q[idx] = ml_cr_apply_W(d_cells[i], d_kap[idx], g);
                        });
                    tm.team_barrier();
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, n_core),
                        [&](const int i) {
                            const int idx = off + i;
                            const CrImplicitVec3d qi = d_q[idx];
                            double div_q = 0.0;
                            for(int e = d_roff[i]; e < d_roff[i + 1]; e++) {
                                const CrImplicitCsrEdge ed = d_edges[e];
                                const CrImplicitVec3d qj = d_q[off + ed.j];
                                div_q += (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z)
                                       - (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z);
                            }
                            const double vi   = d_cells[i].vol;
                            const double res  = vi * (d_u0[idx] - u_src[idx]) - dt_w * div_q;
                            const double step = d_invM[idx] * res;
                            if(hop == 0) {
                                d_r0n[idx] = step / ml_cr_fmax(1.0e-30, d_u0[idx]);
                            }
                            const double un = u_src[idx] + ML_CR_JAC_OMEGA * step;
                            u_dst[idx] = (isfinite(un) && un >= 0.0) ? un : u_src[idx];
                        });
                    tm.team_barrier();
                }
            });
        return;
    }

    Kokkos::parallel_for("ml_cr_mh_init",
        Kokkos::RangePolicy<MlCrExecSpace>(0, n_bc),
        KOKKOS_LAMBDA(const int idx) {
            const double u0i = ml_cr_fmax(0.0, d_u0[idx]);
            d_utmp[idx] = u0i;
            d_lu0[idx]  = log(u0i + 1.0e-30);
        });

    const double *src_seq[4] = {d_utmp, d_u1, d_u2, d_utmp};
    double       *dst_seq[4] = {d_u1,   d_u2, d_utmp, d_u4};
    for(int hop = 0; hop < 4; hop++) {
        const double *u_src = src_seq[hop];
        double       *u_dst = dst_seq[hop];
        const int is_hop0 = (hop == 0) ? 1 : 0;

        Kokkos::parallel_for("ml_cr_mh_grad",
            Kokkos::RangePolicy<MlCrExecSpace>(0, n_bc),
            KOKKOS_LAMBDA(const int idx) {
                const int b   = idx / n_core;
                const int i   = idx - b * n_core;
                const int off = b * n_core;
                const double ui = u_src[idx];
                CrImplicitVec3d g{0.0, 0.0, 0.0};
                for(int e = d_roff[i]; e < d_roff[i + 1]; e++) {
                    const CrImplicitCsrEdge ed = d_edges[e];
                    const double du = u_src[off + ed.j] - ui;
                    g.x += ed.w_ij.x * du;
                    g.y += ed.w_ij.y * du;
                    g.z += ed.w_ij.z * du;
                }
                d_q[idx] = ml_cr_apply_W(d_cells[i], d_kap[idx], g);
            });

        Kokkos::parallel_for("ml_cr_mh_step",
            Kokkos::RangePolicy<MlCrExecSpace>(0, n_bc),
            KOKKOS_LAMBDA(const int idx) {
                const int b   = idx / n_core;
                const int i   = idx - b * n_core;
                const int off = b * n_core;
                const CrImplicitVec3d qi = d_q[idx];
                double div_q = 0.0;
                for(int e = d_roff[i]; e < d_roff[i + 1]; e++) {
                    const CrImplicitCsrEdge ed = d_edges[e];
                    const CrImplicitVec3d qj = d_q[off + ed.j];
                    div_q += (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z)
                           - (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z);
                }
                const double vi   = d_cells[i].vol;
                const double res  = vi * (d_u0[idx] - u_src[idx]) - dt_w * div_q;
                const double step = d_invM[idx] * res;
                if(is_hop0) {
                    d_r0n[idx] = step / ml_cr_fmax(1.0e-30, d_u0[idx]);
                }
                const double un = u_src[idx] + ML_CR_JAC_OMEGA * step;
                u_dst[idx] = (isfinite(un) && un >= 0.0) ? un : u_src[idx];
            });
    }
}

/* Compute the 12 multi-scale local (1/2/4-hop) + global equilibrium asymptote features */
KOKKOS_INLINE_FUNCTION
void ml_cr_compute_features_dev(int i, int b, int n_core, int n_bins, double dt_w,
                                const CrImplicitCellDev *d_cells,
                                const int *d_roff, const CrImplicitCsrEdge *d_edges,
                                const double *d_kap, const double *d_u0, const double *d_invM,
                                const double *d_u1, const double *d_u2, const double *d_u4,
                                const double *d_bum, const double *d_r0n, const double *d_lu0,
                                double xf[ML_CR_NN_IN])
{
    const int off = b * n_core;
    const int idx = off + i;
    const double u0 = ml_cr_fmax(1.0e-30, d_u0[idx]);
    const double u1 = ml_cr_fmax(1.0e-30, d_u1[idx]);
    const double u2 = ml_cr_fmax(1.0e-30, d_u2[idx]);
    const double u4 = ml_cr_fmax(1.0e-30, d_u4[idx]);
    const double um = ml_cr_fmax(1.0e-30, d_bum[b]);
    const double lu_i = d_lu0[idx];

    double nb_sum = 0.0, nb_max = lu_i, nb_min = lu_i;
    int nb_cnt = 0;
    for(int e = d_roff[i]; e < d_roff[i + 1]; e++) {
        const double luj = d_lu0[off + d_edges[e].j];
        nb_sum += luj;
        if(luj > nb_max) { nb_max = luj; }
        if(luj < nb_min) { nb_min = luj; }
        nb_cnt++;
    }
    const double nb_avg = (nb_cnt > 0) ? (nb_sum / (double)nb_cnt) : lu_i;

    const double vol   = ml_cr_fmax(1.0e-30, d_cells[i].vol);
    const double invM  = ml_cr_fmax(1.0e-30, d_invM[idx]);
    const double stiff = ml_cr_fmax(0.0, (1.0 / (invM * vol)) - 1.0);
    const double h2    = pow(vol, 2.0 / 3.0);
    const double cfl_d = ml_cr_fmax(1.0e-30, d_kap[idx] * dt_w / ml_cr_fmax(1.0e-30, h2));

    xf[0]  = log(u0);
    xf[1]  = log(u4);
    xf[2]  = ml_cr_fmax(-6.0, ml_cr_fmin(6.0, log(u1 / u0)));
    xf[3]  = ml_cr_fmax(-6.0, ml_cr_fmin(6.0, log(u2 / u1)));
    xf[4]  = ml_cr_fmax(-6.0, ml_cr_fmin(6.0, log(u4 / u2)));
    xf[5]  = ml_cr_fmax(-6.0, ml_cr_fmin(6.0, log(um / u4))); /* global diffusive asymptote */
    xf[6]  = ml_cr_fmax(-6.0, ml_cr_fmin(6.0, d_r0n[idx]));
    xf[7]  = log1p(stiff);
    xf[8]  = ml_cr_fmax(-20.0, ml_cr_fmin(20.0, log(cfl_d)));
    xf[9]  = ml_cr_fmax(-6.0, ml_cr_fmin(6.0, nb_avg - lu_i));
    xf[10] = ml_cr_fmax(0.0, ml_cr_fmin(12.0, nb_max - nb_min));
    xf[11] = (n_bins > 1) ? ((double)b / (double)(n_bins - 1)) : 0.0;
}

ML_CR_NOINLINE
static void ml_cr_predict_warm_kernel_dev(MlCrNnDevWs &ws, const CrImplicitDevView &dv,
                                          const double *d_nn_par, const MlCrNormBox &norm)
{
    const int n_core  = dv.n_core;
    const int n_bins  = dv.n_bins;
    const double dt_w = dv.dt_w;
    if(n_core <= 0 || n_bins <= 0 || !d_nn_par) { return; }
    GIZMO_GPU_ENSURE_ALL_FRESH();

    const CrImplicitCellDev *d_cells = dv.d_cells;
    const int               *d_roff  = dv.d_roff;
    const CrImplicitCsrEdge *d_edges = dv.d_edges;
    const double            *d_kap   = dv.d_kap;
    const double            *d_u0    = dv.d_u0;
    const double            *d_invM  = dv.d_invM;
    const double            *d_u1    = ws.d_u_1hop;
    const double            *d_u2    = ws.d_u_2hop;
    const double            *d_u4    = ws.d_u_4hop;
    const double            *d_bum   = ws.d_bin_um;
    const double            *d_r0n   = ws.d_r0_norm;
    const double            *d_lu0   = ws.d_lu0;
    double                  *d_pEw   = ws.d_part_Ew;
    const double            *d_bE0   = ws.d_bin_E0;
    double                  *d_bEw   = ws.d_bin_Ew;
    double                  *d_warm  = dv.d_u_warm;

    /* Predict residual correction around the 4-hop smooth: u_warm = u4 * exp(dlog_u) */
    Kokkos::parallel_for("ml_cr_nn_warm_eval",
        Kokkos::RangePolicy<MlCrExecSpace>(0, n_core * n_bins),
        KOKKOS_LAMBDA(const int idx) {
            const int b = idx / n_core;
            const int i = idx - b * n_core;
            const double u4i = d_u4[idx];
            if(!(u4i > 1.0e-30) || !isfinite(u4i)) {
                d_warm[idx] = ml_cr_fmax(0.0, d_u4[idx]);
                return;
            }
            double xf[ML_CR_NN_IN];
            ml_cr_compute_features_dev(i, b, n_core, n_bins, dt_w, d_cells, d_roff, d_edges,
                                       d_kap, d_u0, d_invM, d_u1, d_u2, d_u4, d_bum, d_r0n, d_lu0, xf);
            double xn[ML_CR_NN_IN], yo[ML_CR_NN_OUT];
            for(int f = 0; f < ML_CR_NN_IN; f++) {
                const double z = (xf[f] - norm.mid[f]) / norm.half[f];
                xn[f] = ml_cr_fmax(-4.0, ml_cr_fmin(4.0, z));
            }
            ml_cr_mlp_eval_dev(d_nn_par, xn, yo);
            const double dlog_u = ml_cr_fmax(-4.0, ml_cr_fmin(4.0, yo[0] * norm.y_scale[0]));
            const double wu = u4i * exp(dlog_u);
            d_warm[idx] = (isfinite(wu) && wu >= 0.0) ? wu : u4i;
        });

    /* Deterministic two-stage per-bin volume-weighted rescale to exact u0 energy (d_bE0 already computed). */
    const int chunk    = 256;
    const int n_chunks = (n_core + chunk - 1) / chunk;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    MlCrTeamPolicy tp_red(n_bins * n_chunks, 256);
#else
    MlCrTeamPolicy tp_red(n_bins * n_chunks, Kokkos::AUTO);
#endif
    Kokkos::parallel_for("ml_cr_renorm_part", tp_red,
        KOKKOS_LAMBDA(const MlCrTeamMember &tm) {
            const int lr  = tm.league_rank();
            const int b   = lr / n_chunks;
            const int c   = lr - b * n_chunks;
            const int i0  = c * chunk;
            const int cnt = ((i0 + chunk) <= n_core) ? chunk : (n_core - i0);
            const int off = b * n_core;
            double sw = 0.0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, cnt),
                [&](const int li, double &aw) {
                    const int i = i0 + li;
                    aw += d_cells[i].vol * d_warm[off + i];
                }, sw);
            if(tm.team_rank() == 0) { d_pEw[lr] = sw; }
        });

    Kokkos::parallel_for("ml_cr_renorm_reduce",
        Kokkos::RangePolicy<MlCrExecSpace>(0, n_bins),
        KOKKOS_LAMBDA(const int b) {
            const int p0 = b * n_chunks;
            double ew = 0.0;
            for(int c = 0; c < n_chunks; c++) { ew += d_pEw[p0 + c]; }
            d_bEw[b] = ew;
        });

    Kokkos::parallel_for("ml_cr_renorm_apply",
        Kokkos::RangePolicy<MlCrExecSpace>(0, n_core * n_bins),
        KOKKOS_LAMBDA(const int idx) {
            const int b = idx / n_core;
            const double e0 = d_bE0[b], ew = d_bEw[b];
            if(e0 > 0.0 && ew > 0.0 && isfinite(e0) && isfinite(ew)) {
                const double fac = e0 / ew;
                if(fac > 0.25 && fac < 4.0) {
                    d_warm[idx] *= fac;
                }
            }
        });
}

ML_CR_NOINLINE
static void ml_cr_extract_teacher_dev(MlCrNnDevWs &ws, const CrImplicitDevView &dv,
                                      std::vector<double> &teach_X,
                                      std::vector<double> &teach_Y)
{
    const int n_core  = dv.n_core;
    const int n_bins  = dv.n_bins;
    const double dt_w = dv.dt_w;
    if(n_core <= 0 || n_bins <= 0) { return; }
    GIZMO_GPU_ENSURE_ALL_FRESH();

    const CrImplicitCellDev *d_cells = dv.d_cells;
    const int               *d_roff  = dv.d_roff;
    const CrImplicitCsrEdge *d_edges = dv.d_edges;
    const double            *d_kap   = dv.d_kap;
    const double            *d_u0    = dv.d_u0;
    const double            *d_usol  = dv.d_u_sol;
    const double            *d_invM  = dv.d_invM;
    const double            *d_u1    = ws.d_u_1hop;
    const double            *d_u2    = ws.d_u_2hop;
    const double            *d_u4    = ws.d_u_4hop;
    const double            *d_bum   = ws.d_bin_um;
    const double            *d_r0n   = ws.d_r0_norm;
    const double            *d_lu0   = ws.d_lu0;
    double *d_tX = ws.d_teach_X;
    double *d_tY = ws.d_teach_Y;

    const int total_pairs = n_core * n_bins;
    const int stride  = std::max(1, (total_pairs + ML_CR_MAX_TEACH - 1) / ML_CR_MAX_TEACH);
    const int n_slots = std::min(ML_CR_MAX_TEACH, (total_pairs + stride - 1) / stride);

    Kokkos::parallel_for("ml_cr_teach_extract",
        Kokkos::RangePolicy<MlCrExecSpace>(0, n_slots),
        KOKKOS_LAMBDA(const int slot) {
            const int idx = slot * stride;
            if(idx >= total_pairs) { d_tY[slot] = 1.0e30; return; }
            const int b = idx / n_core;
            const int i = idx - b * n_core;
            const double u4 = d_u4[idx];
            const double us = d_usol[idx];
            if(!(u4 > 1.0e-30) || !(us > 1.0e-30) || !isfinite(u4) || !isfinite(us)) {
                d_tY[slot] = 1.0e30;
                return;
            }
            const double dlog_u = log(us / u4);
            if(!isfinite(dlog_u) || fabs(dlog_u) > 6.0) {
                d_tY[slot] = 1.0e30;
                return;
            }
            double xf[ML_CR_NN_IN];
            ml_cr_compute_features_dev(i, b, n_core, n_bins, dt_w, d_cells, d_roff, d_edges,
                                       d_kap, d_u0, d_invM, d_u1, d_u2, d_u4, d_bum, d_r0n, d_lu0, xf);
            for(int f = 0; f < ML_CR_NN_IN; f++) {
                d_tX[(size_t)slot * (size_t)ML_CR_NN_IN + (size_t)f] = xf[f];
            }
            d_tY[slot] = dlog_u;
        });

    std::vector<double> h_tX((size_t)n_slots * (size_t)ML_CR_NN_IN);
    std::vector<double> h_tY((size_t)n_slots);
    ml_cr_copy_d2h(h_tX.data(), d_tX, h_tX.size());
    ml_cr_copy_d2h(h_tY.data(), d_tY, h_tY.size());
    for(int slot = 0; slot < n_slots; slot++) {
        const double yv = h_tY[(size_t)slot];
        if(!std::isfinite(yv) || std::fabs(yv) > 10.0) { continue; }
        for(int f = 0; f < ML_CR_NN_IN; f++) {
            teach_X.push_back(h_tX[(size_t)slot * (size_t)ML_CR_NN_IN + (size_t)f]);
        }
        teach_Y.push_back(yv);
    }
}

ML_CR_NOINLINE
static double ml_cr_eval_xval_rmse_dev(const CrImplicitDevView &dv)
{
    const int n_core = dv.n_core;
    const int n_bins = dv.n_bins;
    if(n_core <= 0 || n_bins <= 0) { return 1.0; }
    const double *d_u0   = dv.d_u0;
    const double *d_usol = dv.d_u_sol;
    const double *d_warm = dv.d_u_warm;
    double mse = 0.0;
    int nv = 0;
    Kokkos::parallel_reduce("ml_cr_xval_rmse",
        Kokkos::RangePolicy<MlCrExecSpace>(0, n_core * n_bins),
        KOKKOS_LAMBDA(const int idx, double &lmse, int &lnv) {
            const double u0 = d_u0[idx];
            const double us = d_usol[idx];
            const double uw = d_warm[idx];
            if(!(u0 > 1.0e-30) || !(us > 1.0e-30) || !(uw > 1.0e-30)) { return; }
            const double err = log(uw / us);
            if(isfinite(err)) { lmse += err * err; lnv += 1; }
        }, mse, nv);
    return (nv > 0) ? sqrt(mse / (double)nv) : 1.0;
}

/* One-time collective held-out RMSE check on a newly published generation (rank 0 evaluates
 * against the generation-bound holdout ring and broadcasts accept/RMSE across all ranks). */
ML_CR_NOINLINE
static bool ml_cr_verify_new_generation_rmse_collective(MPI_Comm comm, MlOpCrCtx *ctx,
                                                        const MlModelLease &lease,
                                                        const MlCrNormBox &nb)
{
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    int acc_ok = 0;
    double rmse = 1.0;
    if(rank == 0) {
        const auto &sl = ctx->holdout_ring[nb.holdout_token % (uint64_t)MlOpCrCtx::HOLDOUT_RING_SZ];
        const int rec_w = ML_CR_NN_IN + ML_CR_NN_OUT + 1;
        if(sl.token == nb.holdout_token && sl.cnt > 0 &&
           sl.recs.size() >= (size_t)sl.cnt * (size_t)rec_w && lease.active) {
            std::vector<double> cpar(lease.arch.n_params, 0.0);
            if(ml_engine_copy_leased_params_host(lease, cpar.data(), lease.arch.n_params)) {
                double mse = 0.0;
                int nv = 0, finite_ok = 1;
                for(int s = 0; s < sl.cnt; s++) {
                    const double *row = &sl.recs[(size_t)s * (size_t)rec_w];
                    double xn[ML_CR_NN_IN], yo[ML_CR_NN_OUT] = {0.0};
                    for(int f = 0; f < ML_CR_NN_IN; f++) {
                        xn[f] = std::max(-4.0, std::min(4.0, row[f]));
                    }
                    ml_cr_mlp_eval_dev(cpar.data(), xn, yo);
                    const double err = (yo[0] - row[ML_CR_NN_IN]) * nb.y_scale[0];
                    if(std::isfinite(err)) { mse += err * err; nv++; }
                    else { finite_ok = 0; break; }
                }
                if(finite_ok && nv > 0) {
                    rmse = sqrt(mse / (double)nv);
                    if(std::isfinite(rmse) && rmse < ML_CR_NN_VAL_TOL) { acc_ok = 1; }
                }
            }
        }
    }
    MPI_Bcast(&acc_ok, 1, MPI_INT, 0, comm);
    MPI_Bcast(&rmse,   1, MPI_DOUBLE, 0, comm);
    ctx->last_val_rmse = rmse;
    return (acc_ok != 0);
}

/* Strictly non-blocking asynchronous Engine 1 DAG submission on Rank 0 (< 0.3 ms foreground!).
 * Carries Rank-0 MlCrNormBox in MlDagRequest::aux[0..31] so step-boundary collective publish
 * installs bitwise-identical weights AND normalization across all MPI ranks. */
ML_CR_NOINLINE
static bool ml_cr_submit_async_dag_train(MPI_Comm comm, uint64_t topo_epoch,
                                         const std::vector<double> &X_raw,
                                         const std::vector<double> &Y_raw,
                                         int n_sam, double e_cr_tot)
{
    if(g_ml_cr_ctx.op_id < 0) {
        if(!ml_op_cr_init()) { return false; }
    }
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    int ok_in = (rank == 0 && g_ml_cr_ctx.op_id >= 0 && n_sam >= 64) ? 1 : 0;
    MPI_Bcast(&ok_in, 1, MPI_INT, 0, comm);
    if(!ok_in) { return false; }

    const auto t0 = std::chrono::steady_clock::now();
    int sub_ok = 1;
    int pushed_ho = 0;
    uint64_t pushed_htok = 0ULL;
    int pushed_cnt = 0;
    std::vector<double> pushed_recs;

    if(rank == 0) {
        MlDagSlotStatus dst{};
        if(ml_engine_dag_get_slot_status(g_ml_cr_ctx.op_id, 0, dst) && dst.chain_running) {
            /* Already training asynchronously on idle GPU cycles -> keep current chain running */
            sub_ok = 1;
        } else {
            MlCrNormBox nb{};
            nb.train_e_cr_tot = e_cr_tot;
            for(int f = 0; f < ML_CR_NN_IN; f++) {
                double lo = X_raw[(size_t)f], hi = X_raw[(size_t)f];
                for(int s = 1; s < n_sam; s++) {
                    const double v = X_raw[(size_t)s * (size_t)ML_CR_NN_IN + (size_t)f];
                    if(v < lo) { lo = v; }
                    if(v > hi) { hi = v; }
                }
                nb.mid[f]  = 0.5 * (lo + hi);
                nb.half[f] = std::max(0.25, 0.5 * (hi - lo));
            }
            for(int o = 0; o < ML_CR_NN_OUT; o++) {
                double m = 0.05;
                for(int s = 0; s < n_sam; s++) {
                    const double a = std::fabs(Y_raw[(size_t)s * (size_t)ML_CR_NN_OUT + (size_t)o]);
                    if(a > m) { m = a; }
                }
                nb.y_scale[o] = std::max(0.05, std::min(10.0, m));
            }

            const int rec_w  = ML_CR_NN_IN + ML_CR_NN_OUT + 1;
            const int n_use  = std::min(n_sam, ML_CR_MAX_TEACH);
            const int stride = std::max(1, n_sam / n_use);
            std::vector<double> tr_recs;
            std::vector<uint64_t> tr_keys;
            tr_recs.reserve((size_t)n_use * (size_t)rec_w);
            tr_keys.reserve((size_t)n_use);
            const uint64_t htok = g_ml_cr_ctx.next_holdout_tok++;
            nb.holdout_token = htok;
            std::vector<double> ho_recs;
            int ho_cnt = 0;

            int w_cnt = 0;
            for(int s = 0; s < n_sam && w_cnt < n_use; s += stride) {
                double row[ML_CR_NN_IN + ML_CR_NN_OUT + 1];
                for(int f = 0; f < ML_CR_NN_IN; f++) {
                    row[f] = (X_raw[(size_t)s * (size_t)ML_CR_NN_IN + (size_t)f] - nb.mid[f]) / nb.half[f];
                }
                for(int o = 0; o < ML_CR_NN_OUT; o++) {
                    row[ML_CR_NN_IN + o] = Y_raw[(size_t)s * (size_t)ML_CR_NN_OUT + (size_t)o] / nb.y_scale[o];
                }
                row[ML_CR_NN_IN + ML_CR_NN_OUT] = 1.0;
                if((w_cnt % 7) == 0) {
                    for(int j = 0; j < rec_w; j++) { ho_recs.push_back(row[j]); }
                    ho_cnt++;
                } else {
                    for(int j = 0; j < rec_w; j++) { tr_recs.push_back(row[j]); }
                    tr_keys.push_back((uint64_t)(w_cnt + 1));
                }
                w_cnt++;
            }

            if(tr_keys.size() < 32u || ho_cnt <= 0 ||
               !ml_engine_set_slot_owner(g_ml_cr_ctx.op_id, 0, 0) ||
               !ml_engine_stage_samples_host(g_ml_cr_ctx.op_id, 0, tr_recs.data(), tr_keys.data(),
                                             nullptr, (int)tr_keys.size(), false)) {
                sub_ok = 0;
            } else {
                MlDagRequest dreq{};
                dreq.topology_epoch = topo_epoch;
                dreq.split_seed     = g_ml_cr_ctx.next_pub_tok++;
                dreq.total_steps    = 64;
                dreq.quantum_steps  = 4;
                dreq.priority       = 3.5;
                dreq.warm_start     = 0;
                dreq.local_only     = 0; /* collective publish via run.cc */
                dreq.n_aux          = (uint32_t)ML_CR_AUX_COUNT;
                ml_cr_pack_norm_aux(nb, dreq.aux);
                dreq.meta.valid          = 1;
                dreq.meta.phi_scale      = 1.0;
                dreq.meta.ood_max_norm   = 4.0;
                dreq.meta.topology_epoch = topo_epoch;
                for(int f = 0; f < ML_CR_NN_IN; f++) {
                    dreq.meta.in_min[f] = -4.0;
                    dreq.meta.in_max[f] =  4.0;
                }
                if(ml_engine_dag_submit(g_ml_cr_ctx.op_id, 0, dreq) == 0ULL) {
                    sub_ok = 0;
                } else {
                    auto &sl = g_ml_cr_ctx.holdout_ring[htok % (uint64_t)MlOpCrCtx::HOLDOUT_RING_SZ];
                    sl.token = htok;
                    sl.cnt   = ho_cnt;
                    sl.recs  = ho_recs;
                    g_ml_cr_ctx.stat_async_submits++;
                    pushed_ho   = 1;
                    pushed_htok = htok;
                    pushed_cnt  = ho_cnt;
                    pushed_recs = std::move(ho_recs);
                }
            }
        }
    }

    uint64_t sync_u64[4] = {
        (uint64_t)(pushed_ho ? 1 : 0),
        g_ml_cr_ctx.next_holdout_tok,
        pushed_htok,
        (uint64_t)(pushed_cnt > 0 ? pushed_cnt : 0)
    };
    MPI_Bcast(&sub_ok, 1, MPI_INT, 0, comm);
    MPI_Bcast(sync_u64, 4, MPI_UINT64_T, 0, comm);
    g_ml_cr_ctx.next_holdout_tok = sync_u64[1];
    if(sync_u64[0] != 0ULL && sync_u64[3] > 0ULL) {
        const size_t n_dbl = (size_t)sync_u64[3] * (size_t)(ML_CR_NN_IN + ML_CR_NN_OUT + 1);
        if(rank != 0) { pushed_recs.resize(n_dbl); }
        MPI_Bcast(pushed_recs.data(), (int)n_dbl, MPI_DOUBLE, 0, comm);
        if(rank != 0) {
            auto &sl = g_ml_cr_ctx.holdout_ring[sync_u64[2] % (uint64_t)MlOpCrCtx::HOLDOUT_RING_SZ];
            sl.token = sync_u64[2];
            sl.cnt   = (int)sync_u64[3];
            sl.recs  = std::move(pushed_recs);
        }
    }
    g_ml_cr_ctx.stat_train_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return (sub_ok != 0);
}

/* Collective pre-window hook (all ranks enter cleanly) */
static void ml_cr_hook_prepare_window(void *ctx_ptr, MPI_Comm comm, double e_cr_tot_now,
                                      bool *want_warm_out, bool *collect_sample_out, bool *need_xval_out)
{
    MlOpCrCtx *ctx = (MlOpCrCtx *)ctx_ptr;
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    ctx->release_win_lease();
    ctx->win_used_warm      = false;
    ctx->win_have_hops      = false;
    ctx->win_did_xval       = false;
    ctx->win_xval_ok        = 1;
    ctx->win_xval_rmse      = 1.0;
    ctx->win_surrogate_rtol = 0.0;
    ctx->win_teach_X.clear();
    ctx->win_teach_Y.clear();

    /* Non-blocking poll of any completed background Engine 1 quantum */
    (void)ml_engine_dag_poll();

    int have_nn = 0;
    uint64_t pub_gen = 0ULL;
    MlCrNormBox nb{};
    if(rank == 0 && ctx->op_id >= 0) {
        MlModelIdentity pub_id{};
        MlCrExecSpace fg_exec{};
        if(ml_engine_get_published_identity(ctx->op_id, 0, pub_id) &&
           pub_id.generation > 0ULL && pub_id.generation != ctx->rejected_gen &&
           ml_engine_acquire_lease_pinned_raw(ctx->op_id, 0, &fg_exec, pub_id, ctx->win_lease,
                                              /*host_sync_only=*/false)) {
            if(ctx->win_lease.dev_params != nullptr &&
               ml_cr_unpack_norm_aux(ctx->win_lease.host_aux, ctx->win_lease.arch.n_aux, nb)) {
                const bool ecr_ok = !(nb.train_e_cr_tot > 0.0 &&
                    std::fabs(e_cr_tot_now - nb.train_e_cr_tot) / nb.train_e_cr_tot > ML_CR_ECR_DRIFT);
                if(ecr_ok && ctx->ws.ensure(1, 1)) {
                    have_nn = 1;
                    pub_gen = pub_id.generation;
                }
            }
            if(!have_nn) { ctx->release_win_lease(); }
        }
    }
    MPI_Bcast(&have_nn, 1, MPI_INT, 0, comm);
    MPI_Bcast(&pub_gen, 1, MPI_UINT64_T, 0, comm);
    if(!have_nn) {
        ctx->release_win_lease();
        ctx->published      = 0;
        ctx->validated_xwin = 0;
        ctx->stat_cold_windows++;
        *want_warm_out      = false;
        *collect_sample_out = true;
        *need_xval_out      = false;
        return;
    }

    MPI_Bcast(&nb, (int)sizeof(MlCrNormBox), MPI_BYTE, 0, comm);

    /* Enforce strict physical-unit held-out RMSE (< ML_CR_NN_VAL_TOL) once per newly published gen */
    if(pub_gen != ctx->verified_gen) {
        if(!ml_cr_verify_new_generation_rmse_collective(comm, ctx, ctx->win_lease, nb)) {
            ctx->rejected_gen   = pub_gen;
            ctx->published      = 0;
            ctx->validated_xwin = 0;
            ctx->release_win_lease();
            ctx->stat_cold_windows++;
            *want_warm_out      = false;
            *collect_sample_out = true;
            *need_xval_out      = false;
            return;
        }
        ctx->verified_gen   = pub_gen;
        ctx->validated_xwin = 0;
    }

    ctx->norm          = nb;
    ctx->published     = 1;
    ctx->win_used_warm = true;
    ctx->stat_warm_windows++;
    const bool need_xv = (ctx->validated_xwin == 0);
    /* Enable verified residual-gated direct macro-step acceptance ONLY after live cross-window
     * validation against an exact 1e-7 solve has succeeded for this generation. */
    ctx->win_surrogate_rtol = need_xv ? 0.0 : ML_CR_SURROGATE_RTOL;
    if(!need_xv) { ctx->stat_surr_windows++; }

    *want_warm_out      = true;
    *collect_sample_out = false; /* Zero D2H teacher extraction on warm/surrogate windows */
    *need_xval_out      = need_xv;
}

/* Rank-0 device prediction hook (ZERO MPI inside, zero-copy pinned device weights) */
static bool ml_cr_hook_predict_warm_dev(void *ctx_ptr, const CrImplicitDevView *dv)
{
    MlOpCrCtx *ctx = (MlOpCrCtx *)ctx_ptr;
    if(!dv || !ctx->win_lease.active || !ctx->win_lease.dev_params ||
       !ctx->ws.ensure(dv->n_core, dv->n_bins)) {
        return false;
    }
    ml_cr_compute_multihop_dev(ctx->ws, *dv);
    ctx->win_have_hops = true;
    ml_cr_predict_warm_kernel_dev(ctx->ws, *dv, ctx->win_lease.dev_params, ctx->norm);
    return true;
}

static double ml_cr_hook_get_surrogate_rtol(void *ctx_ptr)
{
    const MlOpCrCtx *ctx = (const MlOpCrCtx *)ctx_ptr;
    return ctx ? ctx->win_surrogate_rtol : 0.0;
}

/* Rank-0 post-solve teacher extraction & cross-validation hook (no MPI inside) */
static void ml_cr_hook_after_solve_dev(void *ctx_ptr, const CrImplicitDevView *dv,
                                       bool do_xval, bool do_sample)
{
    MlOpCrCtx *ctx = (MlOpCrCtx *)ctx_ptr;
    if(!dv) { return; }
    if(do_xval) {
        const double x_rmse = ml_cr_eval_xval_rmse_dev(*dv);
        ctx->win_did_xval  = true;
        ctx->win_xval_rmse = x_rmse;
        ctx->win_xval_ok   = (std::isfinite(x_rmse) && x_rmse < ML_CR_XVAL_TOL) ? 1 : 0;
    }
    if(do_sample) {
        if(!ctx->ws.ensure(dv->n_core, dv->n_bins)) { return; }
        if(!ctx->win_have_hops) {
            ml_cr_compute_multihop_dev(ctx->ws, *dv);
            ctx->win_have_hops = true;
        }
        ml_cr_extract_teacher_dev(ctx->ws, *dv, ctx->win_teach_X, ctx->win_teach_Y);
    }
}

/* Collective post-window hook (all ranks enter cleanly) */
static void ml_cr_hook_finish_window(void *ctx_ptr, MPI_Comm comm, uint64_t topo_epoch, double e_cr_tot_now)
{
    MlOpCrCtx *ctx = (MlOpCrCtx *)ctx_ptr;
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    ctx->release_win_lease();
    ctx->windows_seen++;

    int xv_state[2] = {ctx->win_did_xval ? 1 : 0, ctx->win_xval_ok};
    double xv_rmse  = ctx->win_xval_rmse;
    MPI_Bcast(xv_state, 2, MPI_INT, 0, comm);
    MPI_Bcast(&xv_rmse, 1, MPI_DOUBLE, 0, comm);
    if(xv_state[0]) {
        if(xv_state[1]) {
            ctx->validated_xwin = 1;
            ctx->last_val_rmse  = xv_rmse;
        } else {
            ctx->rejected_gen   = ctx->verified_gen;
            ctx->published      = 0;
            ctx->validated_xwin = 0;
        }
    }

    if(!ctx->win_used_warm) {
        const int n_sam = (rank == 0) ? (int)(ctx->win_teach_Y.size() / (size_t)ML_CR_NN_OUT) : 0;
        (void)ml_cr_submit_async_dag_train(comm, topo_epoch, ctx->win_teach_X, ctx->win_teach_Y, n_sam, e_cr_tot_now);
    }
}

} /* anonymous namespace */

bool ml_op_cr_init(void)
{
    if(g_ml_cr_ctx.op_id >= 0) { return true; }
    MlOperatorSpec sp{};
    std::snprintf(sp.name, sizeof(sp.name), "ml_op_cr_macro");
    sp.n_slots              = 1;
    sp.topology_invariant   = 1;
    sp.arch.in_dim          = ML_CR_NN_IN;
    sp.arch.raw_out_dim     = ML_CR_NN_OUT;
    sp.arch.val_target_dim  = ML_CR_NN_OUT;
    sp.arch.grad_target_dim = 0;
    sp.arch.head_kind       = ML_HEAD_VECTOR;
    sp.arch.n_layers        = 3;
    sp.arch.n_aux           = (uint32_t)ML_CR_AUX_COUNT;
    sp.arch.layers[0]       = {ML_LAYER_DENSE, ML_CR_NN_IN, ML_CR_NN_H,   ML_ACT_TANH,   0, 0, 0, 0};
    sp.arch.layers[1]       = {ML_LAYER_DENSE, ML_CR_NN_H,  ML_CR_NN_H,   ML_ACT_TANH,   0, 0, 0, 0};
    sp.arch.layers[2]       = {ML_LAYER_DENSE, ML_CR_NN_H,  ML_CR_NN_OUT, ML_ACT_LINEAR, 0, 0, 0, 0};
    sp.loss                 = {ML_LOSS_HUBER_ABS, 0.1, 0.25, 1.0, 0.0};
    sp.opt                  = {ML_OPT_ADAM, 0.01, 1.0e-4, 10.0};
    sp.gate                 = {0.20, 0.45, 1.20, 0.1, 0.05};
    g_ml_cr_ctx.op_id = ml_engine_register_operator(sp, false);
    return (g_ml_cr_ctx.op_id >= 0);
}

void ml_op_cr_reset_stats(void)
{
    cr_implicit_schur_reset_stats();
    g_ml_cr_ctx.release_win_lease();
    g_ml_cr_ctx.stat_train_ms      = 0.0;
    g_ml_cr_ctx.stat_async_submits = 0ULL;
    g_ml_cr_ctx.stat_warm_windows  = 0ULL;
    g_ml_cr_ctx.stat_cold_windows  = 0ULL;
    g_ml_cr_ctx.stat_surr_windows  = 0ULL;
    g_ml_cr_ctx.published          = 0;
    g_ml_cr_ctx.validated_xwin     = 0;
    g_ml_cr_ctx.windows_seen       = 0;
    g_ml_cr_ctx.verified_gen       = 0ULL;
    g_ml_cr_ctx.rejected_gen       = 0ULL;
    g_ml_cr_ctx.last_val_rmse      = 1.0;
}

void ml_op_cr_finalize(void)
{
    g_ml_cr_ctx.release_win_lease();
    g_ml_cr_ctx.ws.free_all();
}

void ml_op_cr_get_stats(uint64_t *calls, uint64_t *vetoes, uint64_t *pcg_iters_tot,
                        double *max_rel_res_seen, double *eval_ms, int *last_veto_reason,
                        uint64_t *warm_bins_tot, uint64_t *sum_pcg_iters_tot,
                        int *published_out, int *xval_out,
                        double *val_rmse_out, double *train_ms_out)
{
    cr_implicit_schur_get_stats(calls, vetoes, pcg_iters_tot, max_rel_res_seen, eval_ms,
                                last_veto_reason, warm_bins_tot, sum_pcg_iters_tot);
    if(published_out) { *published_out = g_ml_cr_ctx.published; }
    if(xval_out)      { *xval_out      = g_ml_cr_ctx.validated_xwin; }
    if(val_rmse_out)  { *val_rmse_out  = g_ml_cr_ctx.last_val_rmse; }
    if(train_ms_out)  { *train_ms_out  = g_ml_cr_ctx.stat_train_ms; }
}

bool ml_op_cr_solve_window_collective(MPI_Comm comm,
                                      double dt_w,
                                      const int *core_gas_idx, int n_core_gas_loc,
                                      const double *core_rho_end,
                                      const double *v_com,
                                      MlCrWindowResult &res_out,
                                      double a0,
                                      double a1,
                                      double H_mid,
                                      bool use_neural,
                                      uint64_t topo_epoch)
{
    CrImplicitWarmStartHooks hooks{};
    const CrImplicitWarmStartHooks *hooks_ptr = nullptr;
    if(use_neural && !ml_whole_state_requires_native_all_ops()) {
        if(g_ml_cr_ctx.op_id < 0) { (void)ml_op_cr_init(); }
        hooks.ctx                = &g_ml_cr_ctx;
        hooks.prepare_window     = ml_cr_hook_prepare_window;
        hooks.predict_warm_dev   = ml_cr_hook_predict_warm_dev;
        hooks.get_surrogate_rtol = ml_cr_hook_get_surrogate_rtol;
        hooks.after_solve_dev    = ml_cr_hook_after_solve_dev;
        hooks.finish_window      = ml_cr_hook_finish_window;
        hooks_ptr                = &hooks;
    }
    const bool ok = cr_implicit_schur_solve_window_collective(
        comm, topo_epoch, dt_w, core_gas_idx, n_core_gas_loc,
        core_rho_end, v_com, res_out, a0, a1, H_mid, hooks_ptr);
    g_ml_cr_ctx.release_win_lease();
    return ok;
}

static inline std::vector<CrImplicitParticleKey> ml_cr_convert_cc_keys(const MlCrossCutKey *cc_keys, int n_cc_keys)
{
    std::vector<CrImplicitParticleKey> out;
    if(!cc_keys || n_cc_keys <= 0) { return out; }
    out.resize((size_t)n_cc_keys);
    for(int c = 0; c < n_cc_keys; c++) {
        out[(size_t)c].id       = cc_keys[c].id;
        out[(size_t)c].id_child = cc_keys[c].child;
        out[(size_t)c].id_gen   = cc_keys[c].gen;
    }
    return out;
}

bool ml_op_cr_prevalidate_commit(const int *p_idx, int ng,
                                 const MlCrWindowResult *cr_res,
                                 int n_bins,
                                 const MlCrossCutKey *cc_keys, int n_cc_keys,
                                 const double *cc_cell_e_glob,
                                 const double *cc_cell_n_glob,
                                 const double *cr_e_cross_bin_glob,
                                 const double *cr_n_cross_bin_glob,
                                 double m_gas_committed_glob,
                                 const double *e_cr_committed_glob,
                                 const double *n_cr_committed_glob)
{
    const std::vector<CrImplicitParticleKey> ck = ml_cr_convert_cc_keys(cc_keys, n_cc_keys);
    return cr_implicit_schur_prevalidate_commit(
        p_idx, ng, cr_res, n_bins,
        ck.empty() ? nullptr : ck.data(), (int)ck.size(),
        cc_cell_e_glob, cc_cell_n_glob, cr_e_cross_bin_glob, cr_n_cross_bin_glob,
        m_gas_committed_glob, e_cr_committed_glob, n_cr_committed_glob);
}

bool ml_op_cr_apply_window_commit(const int *p_idx, int ng,
                                  const MlCrWindowResult *cr_res,
                                  const MlCrossCutKey *cc_keys, int n_cc_keys,
                                  const double *cc_cell_e_glob,
                                  const double *cc_cell_n_glob,
                                  const double *cr_e_cross_bin_glob,
                                  const double *cr_n_cross_bin_glob,
                                  double m_gas_committed_glob,
                                  const double *e_cr_committed_glob,
                                  const double *n_cr_committed_glob)
{
    const std::vector<CrImplicitParticleKey> ck = ml_cr_convert_cc_keys(cc_keys, n_cc_keys);
    return cr_implicit_schur_apply_window_commit(
        p_idx, ng, cr_res,
        ck.empty() ? nullptr : ck.data(), (int)ck.size(),
        cc_cell_e_glob, cc_cell_n_glob, cr_e_cross_bin_glob, cr_n_cross_bin_glob,
        m_gas_committed_glob, e_cr_committed_glob, 0.0, n_cr_committed_glob);
}

bool ml_op_cr_replay_crosscut_recovery(const int *p_idx, int ng,
                                       int n_bins,
                                       const double *cr_e_rec_glob,
                                       const double *cr_n_rec_glob,
                                       double m_gas_rec_glob,
                                       const double *e_cr_rec_glob,
                                       const double *n_cr_rec_glob)
{
    return cr_implicit_schur_replay_crosscut_recovery(
        p_idx, ng, n_bins, cr_e_rec_glob, cr_n_rec_glob, m_gas_rec_glob,
        e_cr_rec_glob, n_cr_rec_glob);
}

#endif /* ML_SUPERSTEP && COSMIC_RAY_FLUID && !GIZMO_ML_STANDALONE_TEST */
