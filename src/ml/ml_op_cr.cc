/* ============================================================================
 * Thin Engine 1 Neural Multi-Hop Warm-Start Adapter for Full-Spectrum CR
 * (`src/ml/ml_op_cr.cc`)
 *
 * Wraps the standalone strictly classical GPU-resident Mimetic D^T W D
 * Cosmic-Ray Schur-PCG solver (`src/eos/cosmic_ray_fluid/cr_implicit_schur.{h,cc}`).
 *
 * Architecture: 12 -> 24 -> 24 -> 1 tanh-tanh-linear MLP (937 parameters,
 * sample stride 14 <= ML_MAX_ONLINE_SAMPLE_STRIDE, online params <= 1024,
 * hitting Engine 1's 24 KB L1 coop-warp fast path for ~25 ms training).
 * Computes dyadic 1/2/4/8-hop damped Jacobi smooths directly on the assembled
 * Mimetic D^T W D CSR graph on device (single fused team kernel for small
 * n_bc <= 2048; RangePolicy chain for larger workloads), predicts the residual
 * log(u* / u8) with a deterministic two-stage per-bin volume-weighted energy
 * rescale, and leaves the exact 1e-7 PCG solve, per-bin SPD residual guard
 * (r2_warm < r2_cold), and conservative donor-scaled commit untouched in
 * cr_implicit_schur.cc.
 * ============================================================================ */

#include <Kokkos_Core.hpp>
#include <mpi.h>
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"

#if defined(ML_SUPERSTEP) && defined(COSMIC_RAY_FLUID) && !defined(GIZMO_ML_STANDALONE_TEST)

#include "ml_engine.h"
#include "ml_op_cr.h"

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

constexpr int    ML_CR_NN_IN      = 12;
constexpr int    ML_CR_NN_H       = 24;
constexpr int    ML_CR_NN_OUT     = 1;
constexpr int    ML_CR_MAX_TEACH  = 1536;
constexpr double ML_CR_NN_VAL_TOL = 0.35;
constexpr double ML_CR_XVAL_TOL   = 0.45;
constexpr double ML_CR_JAC_OMEGA  = 0.65;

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
static void ml_cr_copy_h2d(T *dst, const T *src, size_t n)
{
    if(n == 0 || !dst || !src) { return; }
    Kokkos::View<T*, MlCrMemSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> dv(dst, n);
    Kokkos::View<const T*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hv(src, n);
    Kokkos::deep_copy(dv, hv);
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
    double mid[ML_CR_NN_IN];
    double half[ML_CR_NN_IN];
    double y_scale[ML_CR_NN_OUT];
    double train_e_cr_tot;
};

struct MlCrNnDevWs {
    double          *d_nn_par  = nullptr; size_t cap_nn_par  = 0;
    double          *d_teach_X = nullptr; size_t cap_teach_X = 0;
    double          *d_teach_Y = nullptr; size_t cap_teach_Y = 0;
    double          *d_u_1hop  = nullptr; size_t cap_u_1hop  = 0;
    double          *d_u_2hop  = nullptr; size_t cap_u_2hop  = 0;
    double          *d_u_4hop  = nullptr; size_t cap_u_4hop  = 0;
    double          *d_u_8hop  = nullptr; size_t cap_u_8hop  = 0;
    double          *d_u_tmp   = nullptr; size_t cap_u_tmp   = 0;
    double          *d_r0_norm = nullptr; size_t cap_r0_norm = 0;
    double          *d_lu0     = nullptr; size_t cap_lu0     = 0;
    double          *d_part_E0 = nullptr; size_t cap_part_E0 = 0;
    double          *d_part_Ew = nullptr; size_t cap_part_Ew = 0;
    double          *d_bin_E0  = nullptr; size_t cap_bin_E0  = 0;
    double          *d_bin_Ew  = nullptr; size_t cap_bin_Ew  = 0;
    CrImplicitVec3d *d_q_tmp   = nullptr; size_t cap_q_tmp   = 0;

    bool ensure(int n_core, int n_bins)
    {
        const size_t n_bc = std::max<size_t>(1u, (size_t)std::max(1, n_core) * (size_t)std::max(1, n_bins));
        const size_t nb_s = std::max<size_t>(1u, (size_t)std::max(1, n_bins));
        const size_t n_chunks = (size_t)((std::max(1, n_core) + 255) / 256);
        const size_t n_parts = std::max<size_t>(1u, nb_s * n_chunks);
        return ml_cr_dev_ensure(d_nn_par,  cap_nn_par,  2048u,                                          "ml_cr_d_nnpar") &&
               ml_cr_dev_ensure(d_teach_X, cap_teach_X, (size_t)ML_CR_MAX_TEACH * (size_t)ML_CR_NN_IN,  "ml_cr_d_tX") &&
               ml_cr_dev_ensure(d_teach_Y, cap_teach_Y, (size_t)ML_CR_MAX_TEACH * (size_t)ML_CR_NN_OUT, "ml_cr_d_tY") &&
               ml_cr_dev_ensure(d_u_1hop,  cap_u_1hop,  n_bc,                                           "ml_cr_d_u1h") &&
               ml_cr_dev_ensure(d_u_2hop,  cap_u_2hop,  n_bc,                                           "ml_cr_d_u2h") &&
               ml_cr_dev_ensure(d_u_4hop,  cap_u_4hop,  n_bc,                                           "ml_cr_d_u4h") &&
               ml_cr_dev_ensure(d_u_8hop,  cap_u_8hop,  n_bc,                                           "ml_cr_d_u8h") &&
               ml_cr_dev_ensure(d_u_tmp,   cap_u_tmp,   n_bc,                                           "ml_cr_d_utmp") &&
               ml_cr_dev_ensure(d_r0_norm, cap_r0_norm, n_bc,                                           "ml_cr_d_r0n") &&
               ml_cr_dev_ensure(d_lu0,     cap_lu0,     n_bc,                                           "ml_cr_d_lu0") &&
               ml_cr_dev_ensure(d_part_E0, cap_part_E0, n_parts,                                        "ml_cr_d_pE0") &&
               ml_cr_dev_ensure(d_part_Ew, cap_part_Ew, n_parts,                                        "ml_cr_d_pEw") &&
               ml_cr_dev_ensure(d_bin_E0,  cap_bin_E0,  nb_s,                                           "ml_cr_d_bE0") &&
               ml_cr_dev_ensure(d_bin_Ew,  cap_bin_Ew,  nb_s,                                           "ml_cr_d_bEw") &&
               ml_cr_dev_ensure(d_q_tmp,   cap_q_tmp,   n_bc,                                           "ml_cr_d_qtmp");
    }

    void free_all()
    {
        Kokkos::fence();
        ml_cr_dev_free(d_nn_par,  cap_nn_par);
        ml_cr_dev_free(d_teach_X, cap_teach_X);
        ml_cr_dev_free(d_teach_Y, cap_teach_Y);
        ml_cr_dev_free(d_u_1hop,  cap_u_1hop);
        ml_cr_dev_free(d_u_2hop,  cap_u_2hop);
        ml_cr_dev_free(d_u_4hop,  cap_u_4hop);
        ml_cr_dev_free(d_u_8hop,  cap_u_8hop);
        ml_cr_dev_free(d_u_tmp,   cap_u_tmp);
        ml_cr_dev_free(d_r0_norm, cap_r0_norm);
        ml_cr_dev_free(d_lu0,     cap_lu0);
        ml_cr_dev_free(d_part_E0, cap_part_E0);
        ml_cr_dev_free(d_part_Ew, cap_part_Ew);
        ml_cr_dev_free(d_bin_E0,  cap_bin_E0);
        ml_cr_dev_free(d_bin_Ew,  cap_bin_Ew);
        ml_cr_dev_free(d_q_tmp,   cap_q_tmp);
    }
};

struct MlOpCrCtx {
    int        op_id          = -1;
    int        published      = 0;
    int        validated_xwin = 0;
    int        windows_seen   = 0;
    uint64_t   next_pub_tok   = 920000ULL;
    double     last_val_rmse  = 1.0;
    MlCrNormBox norm{};
    MlCrNnDevWs ws{};

    /* Per-window hook state (rank-0 scratch; collective sync in prepare/finish_window) */
    bool       win_have_hops  = false;
    bool       win_did_xval   = false;
    int        win_xval_ok    = 1;
    double     win_xval_rmse  = 1.0;
    std::vector<double> win_teach_X;
    std::vector<double> win_teach_Y;
    std::vector<double> host_nn_par;

    /* Telemetry */
    double     stat_train_ms  = 0.0;
};

static MlOpCrCtx g_ml_cr_ctx{};

/* Dyadic 1/2/4/8-hop damped Jacobi smoother on the assembled Mimetic D^T W D operator.
 * Dispatches on workload size (matching cr_implicit_schur's use_fused_team threshold):
 * single fused TeamPolicy kernel for small n_bc <= 2048 to avoid launch overhead, and
 * full-device RangePolicy launches for larger n_bc > 2048. */
ML_CR_NOINLINE
static void ml_cr_compute_multihop_dev(MlCrNnDevWs &ws, const CrImplicitDevView &dv)
{
    const int n_core = dv.n_core;
    const int n_bins = dv.n_bins;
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
    double *d_u8    = ws.d_u_8hop;
    double *d_utmp  = ws.d_u_tmp;
    double *d_r0n   = ws.d_r0_norm;
    double *d_lu0   = ws.d_lu0;
    CrImplicitVec3d *d_q = ws.d_q_tmp;

    /* 8 damped Jacobi hops: u0 -> u1 -> u2 -> utmp -> u4 -> utmp -> u8 -> utmp -> u8 */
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
                const double *src_seq[8] = {d_utmp, d_u1, d_u2, d_utmp, d_u4,   d_utmp, d_u8,   d_utmp};
                double       *dst_seq[8] = {d_u1,   d_u2, d_utmp, d_u4, d_utmp, d_u8,   d_utmp, d_u8};
                for(int hop = 0; hop < 8; hop++) {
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

    const double *src_seq[8] = {d_utmp, d_u1, d_u2, d_utmp, d_u4,   d_utmp, d_u8,   d_utmp};
    double       *dst_seq[8] = {d_u1,   d_u2, d_utmp, d_u4, d_utmp, d_u8,   d_utmp, d_u8};
    for(int hop = 0; hop < 8; hop++) {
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

/* Compute the 12 strictly local + dyadic multi-hop (1, 2, 4, 8) field-aligned diffusive features */
KOKKOS_INLINE_FUNCTION
void ml_cr_compute_features_dev(int i, int b, int n_core, int n_bins, double dt_w,
                                const CrImplicitCellDev *d_cells,
                                const int *d_roff, const CrImplicitCsrEdge *d_edges,
                                const double *d_kap, const double *d_u0, const double *d_invM,
                                const double *d_u1, const double *d_u2, const double *d_u4, const double *d_u8,
                                const double *d_r0n, const double *d_lu0,
                                double xf[ML_CR_NN_IN])
{
    const int off = b * n_core;
    const int idx = off + i;
    const double u0 = ml_cr_fmax(1.0e-30, d_u0[idx]);
    const double u1 = ml_cr_fmax(1.0e-30, d_u1[idx]);
    const double u2 = ml_cr_fmax(1.0e-30, d_u2[idx]);
    const double u4 = ml_cr_fmax(1.0e-30, d_u4[idx]);
    const double u8 = ml_cr_fmax(1.0e-30, d_u8[idx]);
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
    xf[1]  = log(u8);
    xf[2]  = ml_cr_fmax(-6.0, ml_cr_fmin(6.0, log(u1 / u0)));
    xf[3]  = ml_cr_fmax(-6.0, ml_cr_fmin(6.0, log(u2 / u1)));
    xf[4]  = ml_cr_fmax(-6.0, ml_cr_fmin(6.0, log(u4 / u2)));
    xf[5]  = ml_cr_fmax(-6.0, ml_cr_fmin(6.0, log(u8 / u4)));
    xf[6]  = ml_cr_fmax(-6.0, ml_cr_fmin(6.0, d_r0n[idx]));
    xf[7]  = log1p(stiff);
    xf[8]  = ml_cr_fmax(-20.0, ml_cr_fmin(20.0, log(cfl_d)));
    xf[9]  = ml_cr_fmax(-6.0, ml_cr_fmin(6.0, nb_avg - lu_i));
    xf[10] = ml_cr_fmax(0.0, ml_cr_fmin(12.0, nb_max - nb_min));
    xf[11] = (n_bins > 1) ? ((double)b / (double)(n_bins - 1)) : 0.0;
}

ML_CR_NOINLINE
static void ml_cr_predict_warm_kernel_dev(MlCrNnDevWs &ws, const CrImplicitDevView &dv,
                                          const MlCrNormBox &norm)
{
    const int n_core = dv.n_core;
    const int n_bins = dv.n_bins;
    const double dt_w = dv.dt_w;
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
    const double            *d_u8    = ws.d_u_8hop;
    const double            *d_r0n   = ws.d_r0_norm;
    const double            *d_lu0   = ws.d_lu0;
    const double            *d_par   = ws.d_nn_par;
    double                  *d_pE0   = ws.d_part_E0;
    double                  *d_pEw   = ws.d_part_Ew;
    double                  *d_bE0   = ws.d_bin_E0;
    double                  *d_bEw   = ws.d_bin_Ew;
    double                  *d_warm  = dv.d_u_warm;

    /* Predict residual correction around the 8-hop Jacobi smooth: u_warm = u8 * exp(dlog_u) */
    Kokkos::parallel_for("ml_cr_nn_warm_eval",
        Kokkos::RangePolicy<MlCrExecSpace>(0, n_core * n_bins),
        KOKKOS_LAMBDA(const int idx) {
            const int b = idx / n_core;
            const int i = idx - b * n_core;
            const double u8i = d_u8[idx];
            if(!(u8i > 1.0e-30) || !isfinite(u8i)) {
                d_warm[idx] = ml_cr_fmax(0.0, d_u8[idx]);
                return;
            }
            double xf[ML_CR_NN_IN];
            ml_cr_compute_features_dev(i, b, n_core, n_bins, dt_w, d_cells, d_roff, d_edges,
                                       d_kap, d_u0, d_invM, d_u1, d_u2, d_u4, d_u8, d_r0n, d_lu0, xf);
            double xn[ML_CR_NN_IN], yo[ML_CR_NN_OUT];
            for(int f = 0; f < ML_CR_NN_IN; f++) {
                const double z = (xf[f] - norm.mid[f]) / norm.half[f];
                xn[f] = ml_cr_fmax(-4.0, ml_cr_fmin(4.0, z));
            }
            ml_cr_mlp_eval_dev(d_par, xn, yo);
            const double dlog_u = ml_cr_fmax(-4.0, ml_cr_fmin(4.0, yo[0] * norm.y_scale[0]));
            const double wu = u8i * exp(dlog_u);
            d_warm[idx] = (isfinite(wu) && wu >= 0.0) ? wu : u8i;
        });

    /* Deterministic two-stage per-bin volume-weighted rescale to the u0 energy (exact for the
     * closed core graph, zero atomics for bit-for-bit run-to-run reproducibility; skipped if
     * the rescale factor lies outside (0.25, 4.0)). */
    const int chunk = 256;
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
            double s0 = 0.0, sw = 0.0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, cnt),
                [&](const int li, double &a0) {
                    const int i = i0 + li;
                    a0 += d_cells[i].vol * d_u0[off + i];
                }, s0);
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, cnt),
                [&](const int li, double &aw) {
                    const int i = i0 + li;
                    aw += d_cells[i].vol * d_warm[off + i];
                }, sw);
            if(tm.team_rank() == 0) {
                d_pE0[lr] = s0;
                d_pEw[lr] = sw;
            }
        });

    Kokkos::parallel_for("ml_cr_renorm_reduce",
        Kokkos::RangePolicy<MlCrExecSpace>(0, n_bins),
        KOKKOS_LAMBDA(const int b) {
            const int p0 = b * n_chunks;
            double e0 = 0.0, ew = 0.0;
            for(int c = 0; c < n_chunks; c++) {
                e0 += d_pE0[p0 + c];
                ew += d_pEw[p0 + c];
            }
            d_bE0[b] = e0;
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
    const int n_core = dv.n_core;
    const int n_bins = dv.n_bins;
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
    const double            *d_u8    = ws.d_u_8hop;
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
            const double u8 = d_u8[idx];
            const double us = d_usol[idx];
            if(!(u8 > 1.0e-30) || !(us > 1.0e-30) || !isfinite(u8) || !isfinite(us)) {
                d_tY[slot] = 1.0e30;
                return;
            }
            const double dlog_u = log(us / u8);
            if(!isfinite(dlog_u) || fabs(dlog_u) > 6.0) {
                d_tY[slot] = 1.0e30;
                return;
            }
            double xf[ML_CR_NN_IN];
            ml_cr_compute_features_dev(i, b, n_core, n_bins, dt_w, d_cells, d_roff, d_edges,
                                       d_kap, d_u0, d_invM, d_u1, d_u2, d_u4, d_u8, d_r0n, d_lu0, xf);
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

ML_CR_NOINLINE
static bool ml_cr_train_neural_macro_op(MPI_Comm comm, uint64_t topo_epoch,
                                        const std::vector<double> &X_raw,
                                        const std::vector<double> &Y_raw,
                                        int n_sam, double e_cr_tot)
{
    if(g_ml_cr_ctx.op_id < 0) {
        if(!ml_op_cr_init()) { return false; }
    }
    if(g_ml_cr_ctx.op_id < 0) { return false; }

    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    const auto t0 = std::chrono::steady_clock::now();

    MlCrNormBox nb{};
    int st_ok = 1;
    if(rank == 0) {
        if(n_sam < 64) {
            st_ok = 0;
        } else {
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

            const int rec_w = ML_CR_NN_IN + ML_CR_NN_OUT + 1;
            const int n_use = std::min(n_sam, ML_CR_MAX_TEACH);
            const int stride = std::max(1, n_sam / n_use);
            std::vector<double> tr_recs;
            std::vector<uint64_t> tr_keys;
            tr_recs.reserve((size_t)n_use * (size_t)rec_w);
            tr_keys.reserve((size_t)n_use);
            int w_cnt = 0;
            for(int s = 0; s < n_sam && w_cnt < n_use; s += stride) {
                if((w_cnt % 7) != 0) {
                    for(int f = 0; f < ML_CR_NN_IN; f++) {
                        tr_recs.push_back((X_raw[(size_t)s * (size_t)ML_CR_NN_IN + (size_t)f] - nb.mid[f]) / nb.half[f]);
                    }
                    for(int o = 0; o < ML_CR_NN_OUT; o++) {
                        tr_recs.push_back(Y_raw[(size_t)s * (size_t)ML_CR_NN_OUT + (size_t)o] / nb.y_scale[o]);
                    }
                    tr_recs.push_back(1.0);
                    tr_keys.push_back((uint64_t)(w_cnt + 1));
                }
                w_cnt++;
            }

            MlModelIdentity prev_id{};
            const uint64_t pgen = ml_engine_get_published_identity(g_ml_cr_ctx.op_id, 0, prev_id) ? prev_id.generation : 0ULL;
            const uint64_t tok  = g_ml_cr_ctx.next_pub_tok++;
            MlModelMeta mm{};
            mm.ood_max_norm = 4.0;

            if(tr_keys.size() < 32u ||
               !ml_engine_stage_samples_host(g_ml_cr_ctx.op_id, 0, tr_recs.data(), tr_keys.data(), nullptr, (int)tr_keys.size(), false) ||
               !ml_engine_freeze_samples_raw(g_ml_cr_ctx.op_id, 0, nullptr, topo_epoch, tok) ||
               !ml_engine_train_generic_quantum_device(g_ml_cr_ctx.op_id, 0, 500, true, false, nullptr, true) ||
               !ml_engine_release_frozen_samples_raw(g_ml_cr_ctx.op_id, 0, nullptr) ||
               !ml_engine_stage_trained_candidate(g_ml_cr_ctx.op_id, 0, tok, pgen, topo_epoch, mm, nullptr, 500u)) {
                st_ok = 0;
            }
        }
    }
    int st_all = 0;
    MPI_Allreduce(&st_ok, &st_all, 1, MPI_INT, MPI_LAND, comm);
    if(!st_all || ml_engine_collective_publish(comm, topo_epoch) < 1) { return false; }

    int acc_ok = 1;
    double rmse = 1.0;
    if(rank == 0) {
        MlModelIdentity id_chk{};
        MlModelLease l_chk{};
        if(ml_engine_get_published_identity(g_ml_cr_ctx.op_id, 0, id_chk) &&
           ml_engine_acquire_lease_pinned_raw(g_ml_cr_ctx.op_id, 0, nullptr, id_chk, l_chk, true)) {
            std::vector<double> cpar(l_chk.arch.n_params, 0.0);
            if(ml_engine_copy_leased_params_host(l_chk, cpar.data(), l_chk.arch.n_params)) {
                const int n_use = std::min(n_sam, ML_CR_MAX_TEACH);
                const int stride = std::max(1, n_sam / n_use);
                double mse = 0.0;
                int nv = 0, w_cnt = 0;
                for(int s = 0; s < n_sam && w_cnt < n_use; s += stride) {
                    if((w_cnt % 7) == 0) {
                        double xn[ML_CR_NN_IN], yo[ML_CR_NN_OUT] = {0.0};
                        for(int f = 0; f < ML_CR_NN_IN; f++) {
                            const double z = (X_raw[(size_t)s * (size_t)ML_CR_NN_IN + (size_t)f] - nb.mid[f]) / nb.half[f];
                            xn[f] = std::max(-4.0, std::min(4.0, z));
                        }
                        ml_cr_mlp_eval_dev(cpar.data(), xn, yo);
                        const double err = yo[0] * nb.y_scale[0] - Y_raw[(size_t)s * (size_t)ML_CR_NN_OUT];
                        if(std::isfinite(err)) { mse += err * err; nv++; } else { acc_ok = 0; break; }
                    }
                    w_cnt++;
                }
                rmse = (nv > 0) ? sqrt(mse / (double)nv) : 1.0;
                if(!(rmse < ML_CR_NN_VAL_TOL)) { acc_ok = 0; }
            } else { acc_ok = 0; }
            (void)ml_engine_release_lease_raw(l_chk, nullptr);
        } else { acc_ok = 0; }
    }
    MPI_Bcast(&acc_ok, 1, MPI_INT, 0, comm);
    MPI_Bcast(&rmse,   1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&nb, (int)sizeof(MlCrNormBox), MPI_BYTE, 0, comm);

    g_ml_cr_ctx.stat_train_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    g_ml_cr_ctx.last_val_rmse  = rmse;
    if(!acc_ok) { return false; }

    g_ml_cr_ctx.norm           = nb;
    g_ml_cr_ctx.published      = 1;
    g_ml_cr_ctx.validated_xwin = 0;
    return true;
}

/* Collective pre-window hook (all ranks enter cleanly) */
static void ml_cr_hook_prepare_window(void *ctx_ptr, MPI_Comm comm, double e_cr_tot_now,
                                      bool *want_warm_out, bool *collect_sample_out, bool *need_xval_out)
{
    MlOpCrCtx *ctx = (MlOpCrCtx *)ctx_ptr;
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    ctx->win_have_hops = false;
    ctx->win_did_xval  = false;
    ctx->win_xval_ok   = 1;
    ctx->win_xval_rmse = 1.0;
    ctx->win_teach_X.clear();
    ctx->win_teach_Y.clear();
    ctx->host_nn_par.clear();

    if(ctx->published && ctx->norm.train_e_cr_tot > 0.0 &&
       std::fabs(e_cr_tot_now - ctx->norm.train_e_cr_tot) / ctx->norm.train_e_cr_tot > 0.35) {
        ctx->published      = 0;
        ctx->validated_xwin = 0;
    }

    int have_nn = 0;
    if(rank == 0 && ctx->published && ctx->op_id >= 0) {
        MlModelIdentity pub_id{};
        MlModelLease lease{};
        if(ml_engine_get_published_identity(ctx->op_id, 0, pub_id) &&
           ml_engine_acquire_lease_pinned_raw(ctx->op_id, 0, nullptr, pub_id, lease, true)) {
            ctx->host_nn_par.resize(lease.arch.n_params, 0.0);
            if(ml_engine_copy_leased_params_host(lease, ctx->host_nn_par.data(), lease.arch.n_params)) {
                have_nn = 1;
            }
            (void)ml_engine_release_lease_raw(lease, nullptr);
        }
        if(have_nn) {
            if(!ctx->ws.ensure(1, 1) || ctx->host_nn_par.size() > ctx->ws.cap_nn_par) {
                have_nn = 0;
            } else {
                ml_cr_copy_h2d(ctx->ws.d_nn_par, ctx->host_nn_par.data(), ctx->host_nn_par.size());
            }
        }
    }
    MPI_Bcast(&have_nn, 1, MPI_INT, 0, comm);
    const bool want_warm = (have_nn != 0);
    *want_warm_out      = want_warm;
    *collect_sample_out = (!want_warm);
    *need_xval_out      = (want_warm && ctx->validated_xwin == 0);
}

/* Rank-0 device warm-start hook (ZERO MPI inside) */
static bool ml_cr_hook_predict_warm_dev(void *ctx_ptr, const CrImplicitDevView *dv)
{
    MlOpCrCtx *ctx = (MlOpCrCtx *)ctx_ptr;
    if(!dv || !ctx->ws.ensure(dv->n_core, dv->n_bins)) { return false; }
    ml_cr_compute_multihop_dev(ctx->ws, *dv);
    ctx->win_have_hops = true;
    ml_cr_predict_warm_kernel_dev(ctx->ws, *dv, ctx->norm);
    return true;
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
            ctx->published      = 0;
            ctx->validated_xwin = 0;
        }
    }

    int n_sam = (rank == 0) ? (int)(ctx->win_teach_Y.size() / (size_t)ML_CR_NN_OUT) : 0;
    int do_train = (!ctx->published && n_sam >= 64) ? 1 : 0;
    MPI_Bcast(&do_train, 1, MPI_INT, 0, comm);
    if(do_train) {
        (void)ml_cr_train_neural_macro_op(comm, topo_epoch, ctx->win_teach_X, ctx->win_teach_Y, n_sam, e_cr_tot_now);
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
    sp.arch.n_aux           = 0;
    sp.arch.layers[0]       = {ML_LAYER_DENSE, ML_CR_NN_IN, ML_CR_NN_H,   ML_ACT_TANH,   0, 0, 0, 0};
    sp.arch.layers[1]       = {ML_LAYER_DENSE, ML_CR_NN_H,  ML_CR_NN_H,   ML_ACT_TANH,   0, 0, 0, 0};
    sp.arch.layers[2]       = {ML_LAYER_DENSE, ML_CR_NN_H,  ML_CR_NN_OUT, ML_ACT_LINEAR, 0, 0, 0, 0};
    sp.loss                 = {ML_LOSS_HUBER_ABS, 0.1, 0.0, 1.0, 0.0};
    sp.opt                  = {ML_OPT_ADAM, 0.005, 0.0, 10.0};
    sp.gate                 = {0.20, 0.40, 1.0, 2.0, 0.05};
    g_ml_cr_ctx.op_id = ml_engine_register_operator(sp, false);
    return (g_ml_cr_ctx.op_id >= 0);
}

void ml_op_cr_reset_stats(void)
{
    cr_implicit_schur_reset_stats();
    g_ml_cr_ctx.stat_train_ms  = 0.0;
    g_ml_cr_ctx.published      = 0;
    g_ml_cr_ctx.validated_xwin = 0;
    g_ml_cr_ctx.windows_seen   = 0;
    g_ml_cr_ctx.last_val_rmse  = 1.0;
}

void ml_op_cr_finalize(void)
{
    g_ml_cr_ctx.ws.free_all();
    cr_implicit_schur_finalize();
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
    if(use_neural) {
        if(g_ml_cr_ctx.op_id < 0) { (void)ml_op_cr_init(); }
        hooks.ctx              = &g_ml_cr_ctx;
        hooks.prepare_window   = ml_cr_hook_prepare_window;
        hooks.predict_warm_dev = ml_cr_hook_predict_warm_dev;
        hooks.after_solve_dev  = ml_cr_hook_after_solve_dev;
        hooks.finish_window    = ml_cr_hook_finish_window;
        hooks_ptr              = &hooks;
    }
    return cr_implicit_schur_solve_window_collective(
        comm, topo_epoch, dt_w, core_gas_idx, n_core_gas_loc,
        core_rho_end, v_com, res_out, a0, a1, H_mid, hooks_ptr);
}

static inline std::vector<CrImplicitParticleKey> ml_cr_convert_cc_keys(const MlCrossCutKey *cc_keys, int n_cc_keys)
{
    std::vector<CrImplicitParticleKey> out;
    if(!cc_keys || n_cc_keys <= 0) { return out; }
    out.resize((size_t)n_cc_keys);
    for(int k = 0; k < n_cc_keys; k++) {
        out[(size_t)k] = CrImplicitParticleKey{cc_keys[k].id, cc_keys[k].child, cc_keys[k].gen};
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
                                 const double *e_cr_committed_glob)
{
    const auto ck = ml_cr_convert_cc_keys(cc_keys, n_cc_keys);
    return cr_implicit_schur_prevalidate_commit(
        p_idx, ng, cr_res, n_bins,
        ck.empty() ? nullptr : ck.data(), (int)ck.size(),
        cc_cell_e_glob, cc_cell_n_glob,
        cr_e_cross_bin_glob, cr_n_cross_bin_glob,
        m_gas_committed_glob, e_cr_committed_glob);
}

bool ml_op_cr_apply_window_commit(const int *p_idx, int ng,
                                  const MlCrWindowResult *cr_res,
                                  const MlCrossCutKey *cc_keys, int n_cc_keys,
                                  const double *cc_cell_e_glob,
                                  const double *cc_cell_n_glob,
                                  const double *cr_e_cross_bin_glob,
                                  const double *cr_n_cross_bin_glob,
                                  double m_gas_committed_glob,
                                  const double *e_cr_committed_glob)
{
    const auto ck = ml_cr_convert_cc_keys(cc_keys, n_cc_keys);
    return cr_implicit_schur_apply_window_commit(
        p_idx, ng, cr_res,
        ck.empty() ? nullptr : ck.data(), (int)ck.size(),
        cc_cell_e_glob, cc_cell_n_glob,
        cr_e_cross_bin_glob, cr_n_cross_bin_glob,
        m_gas_committed_glob, e_cr_committed_glob);
}

void ml_op_cr_replay_crosscut_recovery(const int *p_idx, int ng,
                                       int n_bins,
                                       const double *cr_e_rec_glob,
                                       const double *cr_n_rec_glob,
                                       double m_gas_rec_glob)
{
    cr_implicit_schur_replay_crosscut_recovery(p_idx, ng, n_bins, cr_e_rec_glob, cr_n_rec_glob, m_gas_rec_glob);
}

#endif /* ML_SUPERSTEP && COSMIC_RAY_FLUID && !GIZMO_ML_STANDALONE_TEST */
