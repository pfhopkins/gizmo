/* ============================================================================
 * GIZMO-ML Neural Warm-Start & Super-Step Adapter for Multi-Group M1 RT
 * (`src/ml/ml_op_rt.cc`)
 *
 * Thin Engine 1 ML adapter wrapping the standalone classical GPU-resident
 * implicit multi-group M1 Schur-PCG solver (`src/radiation/rt_implicit_schur.{h,cc}`).
 *
 * Architecture: 14 -> 28 -> 28 -> 1 tanh-tanh-linear MLP (1261 parameters,
 * sample stride 16 <= ML_MAX_ONLINE_SAMPLE_STRIDE, online params <= 1536).
 * Computes 2-hop and 4-hop CSR damped-Jacobi diffusive propagations directly
 * on the assembled SPD M-matrix on device, feeding strictly local + multi-hop
 * diffusive graph & Neumann-curvature features into the Engine 1 neural
 * warm-start while leaving the exact same 1e-6 Schur-PCG solver and
 * conservative antisymmetric flux-form commit untouched.
 * ============================================================================ */

#include <Kokkos_Core.hpp>
#include <mpi.h>
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"

#if defined(ML_NEURAL_POTENTIAL) && defined(RADTRANSFER) && defined(RT_IMPLICIT_SCHUR_CORE)

#include "ml_engine.h"
#include "ml_op_rt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using MlRtExecSpace = Kokkos::DefaultExecutionSpace;
using MlRtMemSpace  = MlRtExecSpace::memory_space;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
using MlRtTeamPolicy = Kokkos::TeamPolicy<MlRtExecSpace, Kokkos::LaunchBounds<512, 1>>;
#else
using MlRtTeamPolicy = Kokkos::TeamPolicy<MlRtExecSpace>;
#endif
using MlRtTeamMember = MlRtTeamPolicy::member_type;

constexpr int    ML_RT_NN_IN      = 14;
constexpr int    ML_RT_NN_H       = 28;
constexpr int    ML_RT_NN_OUT     = 1;
constexpr int    ML_RT_MAX_TEACH  = 1536;
constexpr double ML_RT_NN_VAL_TOL = 0.25;
constexpr double ML_RT_XVAL_TOL   = 0.35;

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
    ptr = (T *)Kokkos::kokkos_malloc<MlRtMemSpace>(label, ncap * sizeof(T));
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

template <typename T>
static void ml_rt_copy_h2d(T *dst, const T *src, size_t n)
{
    if(n == 0 || !dst || !src) {return;}
    Kokkos::View<T*, MlRtMemSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> dv(dst, n);
    Kokkos::View<const T*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hv(src, n);
    Kokkos::deep_copy(dv, hv);
}

template <typename T>
static void ml_rt_copy_d2h(T *dst, const T *src, size_t n)
{
    if(n == 0 || !dst || !src) {return;}
    Kokkos::View<const T*, MlRtMemSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> dv(src, n);
    Kokkos::View<T*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hv(dst, n);
    Kokkos::deep_copy(hv, dv);
}

/* Inline register-only 14->28->28->1 tanh-tanh-linear forward evaluation matching Engine 1 */
KOKKOS_INLINE_FUNCTION
void ml_rt_mlp_eval_dev(const double *par, const double xin[ML_RT_NN_IN], double yout[ML_RT_NN_OUT])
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
    double mid[ML_RT_NN_IN];
    double half[ML_RT_NN_IN];
    double y_scale[ML_RT_NN_OUT];
    double train_lum_tot;
};

struct MlRtNnDevWs {
    double *d_nn_par    = nullptr; size_t cap_nn_par    = 0;
    double *d_teach_X   = nullptr; size_t cap_teach_X   = 0;
    double *d_teach_Y   = nullptr; size_t cap_teach_Y   = 0;
    double *d_u_tmp0    = nullptr; size_t cap_u_tmp0    = 0;
    double *d_u_tmp1    = nullptr; size_t cap_u_tmp1    = 0;
    double *d_u_2hop    = nullptr; size_t cap_u_2hop    = 0;
    double *d_u_4hop    = nullptr; size_t cap_u_4hop    = 0;
    double *d_r_jac     = nullptr; size_t cap_r_jac     = 0;

    bool ensure(int n_core)
    {
        const size_t nb = (size_t)N_RT_FREQ_BINS;
        const size_t nc = std::max<size_t>(1u, (size_t)n_core);
        return ml_rt_dev_ensure(d_nn_par,  cap_nn_par,  4096u,                                             "ml_rt_d_nnpar") &&
               ml_rt_dev_ensure(d_teach_X, cap_teach_X, (size_t)ML_RT_MAX_TEACH * (size_t)ML_RT_NN_IN,     "ml_rt_d_tX") &&
               ml_rt_dev_ensure(d_teach_Y, cap_teach_Y, (size_t)ML_RT_MAX_TEACH * (size_t)ML_RT_NN_OUT,    "ml_rt_d_tY") &&
               ml_rt_dev_ensure(d_u_tmp0,  cap_u_tmp0,  nb * nc,                                           "ml_rt_d_ut0") &&
               ml_rt_dev_ensure(d_u_tmp1,  cap_u_tmp1,  nb * nc,                                           "ml_rt_d_ut1") &&
               ml_rt_dev_ensure(d_u_2hop,  cap_u_2hop,  nb * nc,                                           "ml_rt_d_u2h") &&
               ml_rt_dev_ensure(d_u_4hop,  cap_u_4hop,  nb * nc,                                           "ml_rt_d_u4h") &&
               ml_rt_dev_ensure(d_r_jac,   cap_r_jac,   nb * nc,                                           "ml_rt_d_rjac");
    }

    void free_all()
    {
        Kokkos::fence();
        ml_rt_dev_free(d_nn_par,  cap_nn_par);
        ml_rt_dev_free(d_teach_X, cap_teach_X);
        ml_rt_dev_free(d_teach_Y, cap_teach_Y);
        ml_rt_dev_free(d_u_tmp0,  cap_u_tmp0);
        ml_rt_dev_free(d_u_tmp1,  cap_u_tmp1);
        ml_rt_dev_free(d_u_2hop,  cap_u_2hop);
        ml_rt_dev_free(d_u_4hop,  cap_u_4hop);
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
    double     last_val_rmse   = 1.0;
    MlRtNormBox norm{};
    MlRtNnDevWs ws{};

    /* Per-window hook state (non-reentrant, cleared per solve) */
    bool       win_have_hops   = false;
    int        win_hop_seg     = -1;
    int        win_hop_km      = -1;
    std::vector<double> win_teach_X;
    std::vector<double> win_teach_Y;
    std::vector<double> host_nn_par;

    /* Telemetry */
    uint64_t   stat_calls           = 0ULL;
    uint64_t   stat_warm_uses       = 0ULL;
    uint64_t   stat_guard_fallbacks = 0ULL;
    double     stat_train_ms        = 0.0;
    double     stat_eval_ms         = 0.0;
};

static MlOpRtCtx g_ml_rt_ctx{};

/* Compute exact 1-step Jacobi residual and 2-hop / 4-hop CSR Jacobi smoothers
 * directly on the assembled SPD M-matrix (A x = diag*x - dt*G*x = rhs).
 * Strictly monotone, strictly positive, strictly contractive because G >= 0 and diag > sum(dt*G). */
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
    double *d_u_tmp0        = ws.d_u_tmp0;
    double *d_u_tmp1        = ws.d_u_tmp1;
    double *d_u_2hop        = ws.d_u_2hop;
    double *d_u_4hop        = ws.d_u_4hop;
    double *d_r_jac         = ws.d_r_jac;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    MlRtTeamPolicy tp(N_RT_FREQ_BINS, 512);
#else
    MlRtTeamPolicy tp(N_RT_FREQ_BINS, Kokkos::AUTO);
#endif
    Kokkos::parallel_for("ml_rt_multihop_jacobi", tp,
        KOKKOS_LAMBDA(const MlRtTeamMember &team) {
            const int kf = team.league_rank();
            const size_t coff = (size_t)kf * (size_t)n_core;
            const size_t toff = (size_t)kf * (size_t)n_tot;
            const size_t eoff = (size_t)kf * nnz;

            const double *u_jac  = d_u_jac  + toff;
            const double *edge_G = d_edge_G + eoff;
            const double *diag   = d_diag   + coff;
            const double *rhs    = d_rhs    + coff;
            double *u0 = d_u_tmp0 + coff;
            double *u1 = d_u_tmp1 + coff;
            double *u2 = d_u_2hop + coff;
            double *u4 = d_u_4hop + coff;
            double *rj = d_r_jac  + coff;

            /* Hop 1 + exact normalized Jacobi residual */
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_core),
                [&](const int i) {
                    const double di = ml_rt_fmax(1.0e-30, diag[i]);
                    double gsum_u = 0.0;
                    for(int p = d_row_ptr[i]; p < d_row_ptr[i + 1]; p++) {
                        const int j = d_col_idx[p];
                        if(j < n_core) {gsum_u += edge_G[p] * u_jac[j];}
                    }
                    const double ax = di * u_jac[i] - dt_macro * gsum_u;
                    const double res = rhs[i] - ax;
                    rj[i] = res / ml_rt_fmax(1.0e-30, di * ml_rt_fmax(1.0e-30, u_jac[i]));
                    const double next_u = (rhs[i] + dt_macro * gsum_u) / di;
                    u0[i] = (isfinite(next_u) && next_u >= 0.0) ? next_u : u_jac[i];
                });
            team.team_barrier();

            /* Hop 2 -> save d_u_2hop */
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_core),
                [&](const int i) {
                    const double di = ml_rt_fmax(1.0e-30, diag[i]);
                    double gsum_u = 0.0;
                    for(int p = d_row_ptr[i]; p < d_row_ptr[i + 1]; p++) {
                        const int j = d_col_idx[p];
                        if(j < n_core) {gsum_u += edge_G[p] * u0[j];}
                    }
                    const double next_u = (rhs[i] + dt_macro * gsum_u) / di;
                    const double v = (isfinite(next_u) && next_u >= 0.0) ? next_u : u0[i];
                    u1[i] = v;
                    u2[i] = v;
                });
            team.team_barrier();

            /* Hop 3 */
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_core),
                [&](const int i) {
                    const double di = ml_rt_fmax(1.0e-30, diag[i]);
                    double gsum_u = 0.0;
                    for(int p = d_row_ptr[i]; p < d_row_ptr[i + 1]; p++) {
                        const int j = d_col_idx[p];
                        if(j < n_core) {gsum_u += edge_G[p] * u1[j];}
                    }
                    const double next_u = (rhs[i] + dt_macro * gsum_u) / di;
                    u0[i] = (isfinite(next_u) && next_u >= 0.0) ? next_u : u1[i];
                });
            team.team_barrier();

            /* Hop 4 -> save d_u_4hop */
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_core),
                [&](const int i) {
                    const double di = ml_rt_fmax(1.0e-30, diag[i]);
                    double gsum_u = 0.0;
                    for(int p = d_row_ptr[i]; p < d_row_ptr[i + 1]; p++) {
                        const int j = d_col_idx[p];
                        if(j < n_core) {gsum_u += edge_G[p] * u0[j];}
                    }
                    const double next_u = (rhs[i] + dt_macro * gsum_u) / di;
                    u4[i] = (isfinite(next_u) && next_u >= 0.0) ? next_u : u0[i];
                });
        });
}

/* Compute the 14 strictly local + multi-hop graph & Neumann-curvature features */
KOKKOS_INLINE_FUNCTION
void ml_rt_compute_features_dev(int i, int kf, int n_core, int n_tot,
                                const struct particle_data *d_P,
                                const struct gas_cell_data *d_C,
                                const int *d_row_ptr, const int *d_col_idx,
                                const double *d_V, const double *d_u_n,
                                const double *d_u_jac, const double *d_g_sum_dt,
                                const double *d_cell_lu, const double *d_src_rates,
                                const double *d_u_2hop, const double *d_u_4hop,
                                const double *d_r_jac, double dt_macro,
                                double xf[ML_RT_NN_IN])
{
    const size_t coff = (size_t)kf * (size_t)n_core;
    const size_t toff = (size_t)kf * (size_t)n_tot;
    const double u_n_i = ml_rt_fmax(1.0e-30, d_u_n[toff + (size_t)i]);
    const double u_j_i = ml_rt_fmax(1.0e-30, d_u_jac[toff + (size_t)i]);
    const double u_2_i = ml_rt_fmax(1.0e-30, d_u_2hop[coff + (size_t)i]);
    const double u_4_i = ml_rt_fmax(1.0e-30, d_u_4hop[coff + (size_t)i]);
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
    xf[3]  = ml_rt_fmax(-6.0, ml_rt_fmin(6.0, log(u_2_i / u_j_i)));
    xf[4]  = ml_rt_fmax(-6.0, ml_rt_fmin(6.0, log(u_4_i / u_j_i)));
    xf[5]  = ml_rt_fmax(-6.0, ml_rt_fmin(6.0, log(u_4_i / u_2_i)));
    xf[6]  = ml_rt_fmax(-6.0, ml_rt_fmin(6.0, d_r_jac[coff + (size_t)i]));
    xf[7]  = log1p(ml_rt_fmax(0.0, d_g_sum_dt[coff + (size_t)i]) / Vi);
    xf[8]  = log1p(ml_rt_fmax(0.0, src_i) * dt_macro / ml_rt_fmax(1.0e-30, Vi * u_n_i));
    xf[9]  = log(ml_rt_fmax(1.0e-12, tau_i));
    xf[10] = ml_rt_fmax(-6.0, ml_rt_fmin(6.0, nb_avg - lu_i));
    xf[11] = ml_rt_fmax(0.0, ml_rt_fmin(12.0, nb_max - nb_min));
    xf[12] = (N_RT_FREQ_BINS > 1) ? ((double)kf / (double)(N_RT_FREQ_BINS - 1)) : 0.0;
    xf[13] = log(ml_rt_fmax(1.0e-6, C_LIGHT_CODE_REDUCED * dt_macro / hi));
}

ML_RT_NOINLINE
static void ml_rt_predict_warm_kernel_dev(MlRtNnDevWs &ws, const RtImplicitDevView &dv,
                                          int n_core, int n_tot, double dt_macro,
                                          const MlRtNormBox &norm)
{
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
    const double *d_u_2hop    = ws.d_u_2hop;
    const double *d_u_4hop    = ws.d_u_4hop;
    const double *d_r_jac     = ws.d_r_jac;
    const double *d_nn_par    = ws.d_nn_par;
    double       *d_warm_u    = dv.d_warm_u;

    Kokkos::parallel_for("ml_rt_nn_warm_eval", Kokkos::RangePolicy<MlRtExecSpace>(0, n_core * N_RT_FREQ_BINS),
        KOKKOS_LAMBDA(const int idx) {
            const int kf = idx / n_core;
            const int i  = idx - kf * n_core;
            double xf[ML_RT_NN_IN];
            ml_rt_compute_features_dev(i, kf, n_core, n_tot, d_P, d_C, d_row_ptr, d_col_idx,
                                       d_V, d_u_n, d_u_jac, d_g_sum_dt, d_cell_lu, d_src_rates,
                                       d_u_2hop, d_u_4hop, d_r_jac, dt_macro, xf);
            double xn[ML_RT_NN_IN], yo[ML_RT_NN_OUT];
            for(int f = 0; f < ML_RT_NN_IN; f++) {
                const double z = (xf[f] - norm.mid[f]) / norm.half[f];
                xn[f] = ml_rt_fmax(-4.0, ml_rt_fmin(4.0, z));
            }
            ml_rt_mlp_eval_dev(d_nn_par, xn, yo);
            const double dlog_u = ml_rt_fmax(-4.0, ml_rt_fmin(4.0, yo[0] * norm.y_scale[0]));
            const double u_j_i  = d_u_jac[(size_t)kf * (size_t)n_tot + (size_t)i];
            const double u_4_i  = d_u_4hop[(size_t)kf * (size_t)n_core + (size_t)i];
            double wu = u_j_i * exp(dlog_u);
            if(!(xf[8] > 1.0e-12)) {
                const double u_cap = ml_rt_fmax(u_4_i, exp(ml_rt_fmax(xf[0], xf[1] + xf[11])));
                if(wu > u_cap) {wu = u_cap;}
            }
            d_warm_u[(size_t)kf * (size_t)n_core + (size_t)i] = (isfinite(wu) && wu >= 0.0) ? wu : u_4_i;
        });
}

ML_RT_NOINLINE
static void ml_rt_extract_teacher_dev(MlRtNnDevWs &ws, const RtImplicitDevView &dv,
                                      int n_core, int n_tot, double dt_macro,
                                      std::vector<double> &teach_X,
                                      std::vector<double> &teach_Y)
{
    if(n_core <= 0 || n_tot <= 0) {return;}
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
    const double *d_u_2hop    = ws.d_u_2hop;
    const double *d_u_4hop    = ws.d_u_4hop;
    const double *d_r_jac     = ws.d_r_jac;
    double *d_tX = ws.d_teach_X;
    double *d_tY = ws.d_teach_Y;

    const int total_pairs = n_core * N_RT_FREQ_BINS;
    const int stride  = std::max(1, (total_pairs + ML_RT_MAX_TEACH - 1) / ML_RT_MAX_TEACH);
    const int n_slots = std::min(ML_RT_MAX_TEACH, (total_pairs + stride - 1) / stride);

    Kokkos::parallel_for("ml_rt_teach_extract", Kokkos::RangePolicy<MlRtExecSpace>(0, n_slots),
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
                                       d_u_2hop, d_u_4hop, d_r_jac, dt_macro, xf);
            for(int f = 0; f < ML_RT_NN_IN; f++) {d_tX[(size_t)slot * (size_t)ML_RT_NN_IN + (size_t)f] = xf[f];}
            d_tY[slot] = dlog_u;
        });

    std::vector<double> h_tX((size_t)n_slots * (size_t)ML_RT_NN_IN);
    std::vector<double> h_tY((size_t)n_slots);
    ml_rt_copy_d2h(h_tX.data(), d_tX, h_tX.size());
    ml_rt_copy_d2h(h_tY.data(), d_tY, h_tY.size());
    for(int slot = 0; slot < n_slots; slot++) {
        const double yv = h_tY[(size_t)slot];
        if(!std::isfinite(yv) || std::fabs(yv) > 10.0) {continue;}
        for(int f = 0; f < ML_RT_NN_IN; f++) {
            teach_X.push_back(h_tX[(size_t)slot * (size_t)ML_RT_NN_IN + (size_t)f]);
        }
        teach_Y.push_back(yv);
    }
}

ML_RT_NOINLINE
static double ml_rt_eval_xval_rmse_dev(const RtImplicitDevView &dv, int n_core, int n_tot)
{
    if(n_core <= 0 || n_tot <= 0) {return 1.0;}
    const double *d_u_jac  = dv.d_u_jac;
    const double *d_u_cur  = dv.d_u_cur;
    const double *d_warm_u = dv.d_warm_u;
    double mse = 0.0;
    int nv = 0;
    Kokkos::parallel_reduce("ml_rt_xval_rmse", Kokkos::RangePolicy<MlRtExecSpace>(0, n_core * N_RT_FREQ_BINS),
        KOKKOS_LAMBDA(const int idx, double &lmse, int &lnv) {
            const int kf = idx / n_core;
            const int i  = idx - kf * n_core;
            const double uj = d_u_jac[(size_t)kf * (size_t)n_tot + (size_t)i];
            const double us = d_u_cur[(size_t)kf * (size_t)n_tot + (size_t)i];
            const double uw = d_warm_u[(size_t)kf * (size_t)n_core + (size_t)i];
            if(!(uj > 1.0e-10) || !(us > 1.0e-10) || !(uw > 1.0e-10)) {return;}
            const double err = log((uw + 1.0e-30) / (us + 1.0e-30));
            if(isfinite(err)) {lmse += err * err; lnv += 1;}
        }, mse, nv);
    return (nv > 0) ? sqrt(mse / (double)nv) : 1.0;
}

ML_RT_NOINLINE
static bool ml_rt_train_neural_macro_op(MPI_Comm comm, uint64_t topo_epoch,
                                        const std::vector<double> &X_raw,
                                        const std::vector<double> &Y_raw,
                                        int n_sam, double lum_tot)
{
    if(g_ml_rt_ctx.op_id < 0) {
        if(!ml_op_rt_init()) {return false;}
    }
    if(g_ml_rt_ctx.op_id < 0 || n_sam < 64) {return false;}
    const auto t0 = std::chrono::steady_clock::now();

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
    std::vector<double> all_recs;
    all_recs.reserve((size_t)n_use * (size_t)rec_w);
    int w_cnt = 0;
    for(int s = 0; s < n_sam && w_cnt < n_use; s += stride) {
        for(int f = 0; f < ML_RT_NN_IN; f++) {
            all_recs.push_back((X_raw[(size_t)s * (size_t)ML_RT_NN_IN + (size_t)f] - nb.mid[f]) / nb.half[f]);
        }
        for(int o = 0; o < ML_RT_NN_OUT; o++) {
            all_recs.push_back(Y_raw[(size_t)s * (size_t)ML_RT_NN_OUT + (size_t)o] / nb.y_scale[o]);
        }
        all_recs.push_back(1.0);
        w_cnt++;
    }

    int st_ok = 1;
    if(ThisTask == 0) {
        std::vector<double> tr_recs;
        std::vector<uint64_t> tr_keys;
        tr_recs.reserve((size_t)w_cnt * (size_t)rec_w);
        tr_keys.reserve((size_t)w_cnt);
        for(int k = 0; k < w_cnt; k++) {
            if((k % 7) == 0) {continue;}
            for(int j = 0; j < rec_w; j++) {tr_recs.push_back(all_recs[(size_t)k * (size_t)rec_w + (size_t)j]);}
            tr_keys.push_back((uint64_t)(k + 1));
        }
        MlModelIdentity prev_id{};
        const uint64_t pgen = ml_engine_get_published_identity(g_ml_rt_ctx.op_id, 0, prev_id) ? prev_id.generation : 0ULL;
        const uint64_t tok  = g_ml_rt_ctx.next_pub_tok++;
        MlModelMeta mm{};
        mm.ood_max_norm = 4.0;

        if(tr_keys.size() < 32u ||
           !ml_engine_stage_samples_host(g_ml_rt_ctx.op_id, 0, tr_recs.data(), tr_keys.data(), nullptr, (int)tr_keys.size(), false) ||
           !ml_engine_freeze_samples_raw(g_ml_rt_ctx.op_id, 0, nullptr, topo_epoch, tok) ||
           !ml_engine_train_generic_quantum_device(g_ml_rt_ctx.op_id, 0, 500, true, false, nullptr, true) ||
           !ml_engine_release_frozen_samples_raw(g_ml_rt_ctx.op_id, 0, nullptr) ||
           !ml_engine_stage_trained_candidate(g_ml_rt_ctx.op_id, 0, tok, pgen, topo_epoch, mm, nullptr, 500u)) {
            st_ok = 0;
        }
    }
    int st_all = 0;
    MPI_Allreduce(&st_ok, &st_all, 1, MPI_INT, MPI_LAND, comm);
    if(!st_all || ml_engine_collective_publish(comm, topo_epoch) < 1) {return false;}

    int acc_ok = 1;
    double rmse = 1.0;
    if(ThisTask == 0) {
        MlModelIdentity id_chk{};
        MlModelLease l_chk{};
        if(ml_engine_get_published_identity(g_ml_rt_ctx.op_id, 0, id_chk) &&
           ml_engine_acquire_lease_pinned_raw(g_ml_rt_ctx.op_id, 0, nullptr, id_chk, l_chk, true)) {
            std::vector<double> cpar(l_chk.arch.n_params, 0.0);
            if(ml_engine_copy_leased_params_host(l_chk, cpar.data(), l_chk.arch.n_params)) {
                double mse = 0.0;
                int nv = 0;
                for(int k = 0; k < w_cnt; k++) {
                    if((k % 7) != 0) {continue;}
                    const double *row = &all_recs[(size_t)k * (size_t)rec_w];
                    double yo[ML_RT_NN_OUT] = {0.0};
                    ml_rt_mlp_eval_dev(cpar.data(), row, yo);
                    const double err = (yo[0] - row[ML_RT_NN_IN]) * nb.y_scale[0];
                    if(std::isfinite(err)) {mse += err * err; nv++;} else {acc_ok = 0; break;}
                }
                rmse = (nv > 0) ? sqrt(mse / (double)nv) : 1.0;
                if(!(rmse < ML_RT_NN_VAL_TOL)) {acc_ok = 0;}
            } else {acc_ok = 0;}
            (void)ml_engine_release_lease_raw(l_chk, nullptr);
        } else {acc_ok = 0;}
    }
    MPI_Bcast(&acc_ok, 1, MPI_INT, 0, comm);
    MPI_Bcast(&rmse, 1, MPI_DOUBLE, 0, comm);

    g_ml_rt_ctx.stat_train_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    g_ml_rt_ctx.last_val_rmse  = rmse;
    if(!acc_ok) {return false;}

    g_ml_rt_ctx.norm = nb;
    g_ml_rt_ctx.published = 1;
    g_ml_rt_ctx.validated_xwin = 0;
    return true;
}

/* Warm-start callback hooks passed into rt_implicit_solve_region_collective() when mode == 1 */
static void ml_rt_hook_prepare_window(void *ctx_ptr, MPI_Comm comm, double lum_tot_now,
                                      bool *want_warm_out, bool *collect_sample_out, bool *need_xval_out)
{
    MlOpRtCtx *ctx = (MlOpRtCtx *)ctx_ptr;
    ctx->win_have_hops = false;
    ctx->win_hop_seg   = -1;
    ctx->win_hop_km    = -1;
    ctx->win_teach_X.clear();
    ctx->win_teach_Y.clear();
    ctx->host_nn_par.clear();

    if(ctx->published && ctx->norm.train_lum_tot > 0.0 &&
       std::fabs(lum_tot_now - ctx->norm.train_lum_tot) / ctx->norm.train_lum_tot > 0.25) {
        ctx->published      = 0;
        ctx->validated_xwin = 0;
    }

    int have_nn_loc = 0;
    if(ctx->published && ctx->op_id >= 0) {
        MlModelIdentity pub_id{};
        MlModelLease lease{};
        if(ml_engine_get_published_identity(ctx->op_id, 0, pub_id) &&
           ml_engine_acquire_lease_pinned_raw(ctx->op_id, 0, nullptr, pub_id, lease, true)) {
            ctx->host_nn_par.resize(lease.arch.n_params, 0.0);
            if(ml_engine_copy_leased_params_host(lease, ctx->host_nn_par.data(), lease.arch.n_params)) {
                have_nn_loc = 1;
            }
            (void)ml_engine_release_lease_raw(lease, nullptr);
        }
    }
    if(have_nn_loc) {
        if(!ctx->ws.ensure(1) || ctx->host_nn_par.size() > ctx->ws.cap_nn_par) {
            have_nn_loc = 0;
        }
    }
    int have_nn_glob = 0;
    MPI_Allreduce(&have_nn_loc, &have_nn_glob, 1, MPI_INT, MPI_LAND, comm);
    const bool want_warm = (have_nn_glob != 0);
    if(want_warm) {
        ml_rt_copy_h2d(ctx->ws.d_nn_par, ctx->host_nn_par.data(), ctx->host_nn_par.size());
    }
    *want_warm_out      = want_warm;
    *collect_sample_out = (!want_warm);
    *need_xval_out      = (want_warm && ctx->validated_xwin == 0);
}

static bool ml_rt_hook_predict_warm_dev(void *ctx_ptr, const RtImplicitDevView *dv,
                                        int n_core, int n_tot, double dt_macro)
{
    MlOpRtCtx *ctx = (MlOpRtCtx *)ctx_ptr;
    if(!ctx->ws.ensure(n_core)) {return false;}
    ml_rt_compute_multihop_dev(ctx->ws, *dv, n_core, n_tot, dt_macro);
    ctx->win_have_hops = true;
    ctx->win_hop_seg   = dv->seg_idx;
    ctx->win_hop_km    = dv->k_macro_idx;
    ml_rt_predict_warm_kernel_dev(ctx->ws, *dv, n_core, n_tot, dt_macro, ctx->norm);
    ctx->stat_warm_uses++;
    return true;
}

static void ml_rt_hook_after_solve_dev(void *ctx_ptr, const RtImplicitDevView *dv,
                                       int n_core, int n_tot, double dt_macro,
                                       bool do_xval, bool do_sample, MPI_Comm comm,
                                       bool *keep_warm_out)
{
    MlOpRtCtx *ctx = (MlOpRtCtx *)ctx_ptr;
    if(do_xval) {
        const double x_rmse = ml_rt_eval_xval_rmse_dev(*dv, n_core, n_tot);
        int xv_loc = (std::isfinite(x_rmse) && x_rmse < ML_RT_XVAL_TOL) ? 1 : 0;
        int xv_glob = 0;
        MPI_Allreduce(&xv_loc, &xv_glob, 1, MPI_INT, MPI_LAND, comm);
        if(xv_glob) {
            ctx->validated_xwin = 1;
            ctx->last_val_rmse  = x_rmse;
        } else {
            ctx->published      = 0;
            ctx->validated_xwin = 0;
            if(keep_warm_out) {*keep_warm_out = false;}
        }
    }
    if(do_sample) {
        if(!ctx->ws.ensure(n_core)) {return;}
        if(!ctx->win_have_hops || ctx->win_hop_seg != dv->seg_idx || ctx->win_hop_km != dv->k_macro_idx) {
            ml_rt_compute_multihop_dev(ctx->ws, *dv, n_core, n_tot, dt_macro);
            ctx->win_have_hops = true;
            ctx->win_hop_seg   = dv->seg_idx;
            ctx->win_hop_km    = dv->k_macro_idx;
        }
        ml_rt_extract_teacher_dev(ctx->ws, *dv, n_core, n_tot, dt_macro, ctx->win_teach_X, ctx->win_teach_Y);
    }
}

static void ml_rt_hook_on_guard_fallback(void *ctx_ptr, bool was_warm)
{
    MlOpRtCtx *ctx = (MlOpRtCtx *)ctx_ptr;
    ctx->stat_guard_fallbacks++;
    if(was_warm) {
        ctx->published      = 0;
        ctx->validated_xwin = 0;
    }
}

static void ml_rt_hook_finish_window(void *ctx_ptr, MPI_Comm comm, uint64_t topo_epoch, double lum_tot_now)
{
    MlOpRtCtx *ctx = (MlOpRtCtx *)ctx_ptr;
    ctx->windows_seen++;
    const int n_sam = (int)(ctx->win_teach_Y.size() / (size_t)ML_RT_NN_OUT);
    int train_ok_loc = (!ctx->published && n_sam >= 64) ? 1 : 0;
    int train_ok_glob = 0;
    MPI_Allreduce(&train_ok_loc, &train_ok_glob, 1, MPI_INT, MPI_LAND, comm);
    if(train_ok_glob) {
        (void)ml_rt_train_neural_macro_op(comm, topo_epoch, ctx->win_teach_X, ctx->win_teach_Y, n_sam, lum_tot_now);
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
    sp.arch.n_aux           = 0;
    sp.arch.layers[0]       = {ML_LAYER_DENSE, ML_RT_NN_IN, ML_RT_NN_H,   ML_ACT_TANH,   0, 0, 0, 0};
    sp.arch.layers[1]       = {ML_LAYER_DENSE, ML_RT_NN_H,  ML_RT_NN_H,   ML_ACT_TANH,   0, 0, 0, 0};
    sp.arch.layers[2]       = {ML_LAYER_DENSE, ML_RT_NN_H,  ML_RT_NN_OUT, ML_ACT_LINEAR, 0, 0, 0, 0};
    sp.loss                 = {ML_LOSS_HUBER_ABS, 0.1, 0.0, 1.0, 0.0};
    sp.opt                  = {ML_OPT_ADAM, 0.005, 0.0, 10.0};
    sp.gate                 = {0.20, 0.40, 1.0, 2.0, 0.05};
    const int id = ml_engine_register_operator(sp, false);
    if(id < 0) {return false;}
    g_ml_rt_ctx.op_id = id;
    g_ml_rt_ctx.finalized = 0;
    return true;
}

void ml_op_rt_reset_published(void)
{
    g_ml_rt_ctx.published      = 0;
    g_ml_rt_ctx.validated_xwin = 0;
    g_ml_rt_ctx.windows_seen   = 0;
}

void ml_op_rt_finalize(void)
{
    if(g_ml_rt_ctx.finalized) {return;}
    g_ml_rt_ctx.finalized = 1;
    g_ml_rt_ctx.ws.free_all();
    uint64_t c_calls = 0, c_sub = 0, c_pcg = 0, c_cap = 0, c_gfb = 0, c_fct = 0;
    double c_ms = 0.0;
    rt_implicit_schur_get_stats(&c_calls, &c_sub, &c_pcg, &c_cap, &c_gfb, &c_fct, &c_ms);
    if(ThisTask == 0 && g_ml_rt_ctx.stat_calls > 0ULL) {
        printf("ML_OP_RT summary: calls=%llu warm_uses=%llu substeps=%llu pcg_iters=%llu "
               "cap_vetoes=%llu guard_fb=%llu fct_hits=%llu pub=%d xval=%d rmse=%.4f "
               "train_ms=%.2f eval_ms=%.2f\n",
               (unsigned long long)g_ml_rt_ctx.stat_calls,
               (unsigned long long)g_ml_rt_ctx.stat_warm_uses,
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
    RtImplicitWarmStartHooks hooks{};
    const RtImplicitWarmStartHooks *hooks_ptr = nullptr;
    int classical_mode = RT_IMPLICIT_MODE_SCHUR_PCG;
    if(mode == 2) {
        classical_mode = RT_IMPLICIT_MODE_EXPLICIT_FCT;
    } else if(mode == 1) {
        classical_mode          = RT_IMPLICIT_MODE_SCHUR_PCG;
        hooks.ctx               = &g_ml_rt_ctx;
        hooks.prepare_window    = ml_rt_hook_prepare_window;
        hooks.predict_warm_dev  = ml_rt_hook_predict_warm_dev;
        hooks.after_solve_dev   = ml_rt_hook_after_solve_dev;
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
    /* ML warm-start registration + multi-hop feature & MLP sanity test */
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
    int g_ok = 0;
    MPI_Allreduce(&ok, &g_ok, 1, MPI_INT, MPI_LAND, comm);
    if(ThisTask == 0) {
        printf("ML_OP_RT_UNIT_ADAPTER: %s (in=%d h=%d out=%d)\n",
               g_ok ? "PASS" : "FAIL", ML_RT_NN_IN, ML_RT_NN_H, ML_RT_NN_OUT);
        fflush(stdout);
    }
    return (g_ok != 0);
}
#endif

#endif /* ML_NEURAL_POTENTIAL && RADTRANSFER && RT_IMPLICIT_SCHUR_CORE */
