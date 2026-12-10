/* Smooth-potential orbit propagator: fitting, OOD admission, and group sync. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../system/gpu_particles_arena.h"

#ifdef ML_SMOOTH_ORBIT

#include "smooth_orbit.h"

namespace {

/* Persisted across restarts via ml_smooth_orbit_restart_buffer(). */
struct SmoothOrbitState
{
    SmoothOrbitModel model;
    double anchor_torque[3];
    int model_fitted;
    int recovery_steps_left;
    int consecutive_refusals;
    int capture_anchors_pending;
    int no_eligible_cached;
    long long last_cohort_size;
    long long n_accepted_windows;
    long long n_refused_windows;
};

SmoothOrbitState g_state = {};
SmoothOrbitModel *g_shared_model = nullptr;
int g_initialized = 0;

constexpr double ML_SO_OOD_THRESH = 0.18;
constexpr int    ML_SO_FIT_STEPS_INIT = 300;
constexpr int    ML_SO_FIT_STEPS_REFIT = 150;
constexpr int    ML_SO_RECOVERY_STEPS_BASE = 4;
constexpr int    ML_SO_RECOVERY_STEPS_MAX = 32;
constexpr int    ML_SO_MIN_GROUP_MEMBERS = 32;
constexpr int    ML_SO_MIN_OOD_SAMPLES = 16;
constexpr size_t ML_SO_MAX_SAMPLES_PER_RANK = 8192;

#ifdef ML_SMOOTH_ORBIT_TYPEMASK
constexpr unsigned int ML_SO_ELIGIBLE_MASK = ((unsigned int)(ML_SMOOTH_ORBIT_TYPEMASK)) & ~((1u << 0) | (1u << 5));
constexpr bool ML_SO_USE_CORE_FILTER = true;
#else
constexpr unsigned int ML_SO_ELIGIBLE_MASK = ((1u << (ML_SMOOTH_ORBIT))) & ~((1u << 0) | (1u << 5));
constexpr bool ML_SO_USE_CORE_FILTER = false;
#endif

static inline bool is_eligible_member(int i)
{
    if(P[i].Mass <= 0.0) {return false;}
    const int t = P[i].Type;
    if(t <= 0 || t == 5 || t >= 6) {return false;}
    return ((ML_SO_ELIGIBLE_MASK & (1u << t)) != 0u);
}

static inline bool is_active_cohort_member(int i)
{
    return (P[i].Mass > 0.0 && P[i].ML_SmoothOrbitActive > 0 && P[i].ML_CohortGen == g_state.model.cohort_gen);
}

static inline Vec3<double> min_image_diff(const Vec3<double> &a, const Vec3<double> &b)
{
    double dx = a[0] - b[0];
    double dy = a[1] - b[1];
    double dz = a[2] - b[2];
#ifdef BOX_PERIODIC
    NEAREST_XYZ(dx, dy, dz, -1);
#endif
    return Vec3<double>{dx, dy, dz};
}

static void sync_model_to_shared(void)
{
    if(!g_shared_model) {
        g_shared_model = static_cast<SmoothOrbitModel *>(
            gizmo_gpu_alloc_shared(sizeof(SmoothOrbitModel), "ml_smooth_orbit_model"));
    }
    if(g_shared_model) {
        memcpy(g_shared_model, &g_state.model, sizeof(SmoothOrbitModel));
    }
}

static void invalidate_group_window(const std::vector<int> &local_members, bool reset_fit)
{
    g_state.model.valid = 0;
    g_state.capture_anchors_pending = 0;
    if(reset_fit) {g_state.model_fitted = 0;}
    for(int idx : local_members) {
        P[idx].ML_SmoothOrbitActive = 0;
        P[idx].ML_CohortGen = 0;
    }
    sync_model_to_shared();
}

/* Deterministic xorshift64* PRNG for identical weight initialization on all ranks. */
static double det_uniform(unsigned long long &state)
{
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    unsigned long long v = state * 2685821657736338717ULL;
    return (double)((v >> 11) * (1.0 / 9007199254740992.0));
}

static void init_model_weights(SmoothOrbitModel &m)
{
    unsigned long long rng = 0x5EED123456789ABCULL;
    const double s1 = sqrt(2.0 / (ML_SO_IN + ML_SO_H));
    const double s2 = sqrt(2.0 / (ML_SO_H + ML_SO_H));
    const double s3 = sqrt(2.0 / (ML_SO_H + 1.0));
    for(int j = 0; j < ML_SO_H; j++) {
        m.b1[j] = 0.0;
        m.b2[j] = 0.0;
        m.W3[j] = (2.0 * det_uniform(rng) - 1.0) * s3;
        for(int k = 0; k < ML_SO_IN; k++) {m.W1[j][k] = (2.0 * det_uniform(rng) - 1.0) * s1;}
        for(int i = 0; i < ML_SO_H; i++) {m.W2[i][j] = (2.0 * det_uniform(rng) - 1.0) * s2;}
    }
    m.b3 = 0.0;
}

/* Pack/unpack the 744 trainable parameters (W1, b1, W2, b2, W3) for Adam + MPI_Allreduce. */
static void pack_params(const SmoothOrbitModel &m, double *buf)
{
    int p = 0;
    for(int j = 0; j < ML_SO_H; j++)
        for(int k = 0; k < ML_SO_IN; k++) buf[p++] = m.W1[j][k];
    for(int j = 0; j < ML_SO_H; j++) buf[p++] = m.b1[j];
    for(int i = 0; i < ML_SO_H; i++)
        for(int j = 0; j < ML_SO_H; j++) buf[p++] = m.W2[i][j];
    for(int i = 0; i < ML_SO_H; i++) buf[p++] = m.b2[i];
    for(int i = 0; i < ML_SO_H; i++) buf[p++] = m.W3[i];
}

static void unpack_params(const double *buf, SmoothOrbitModel &m)
{
    int p = 0;
    for(int j = 0; j < ML_SO_H; j++)
        for(int k = 0; k < ML_SO_IN; k++) m.W1[j][k] = buf[p++];
    for(int j = 0; j < ML_SO_H; j++) m.b1[j] = buf[p++];
    for(int i = 0; i < ML_SO_H; i++)
        for(int j = 0; j < ML_SO_H; j++) m.W2[i][j] = buf[p++];
    for(int i = 0; i < ML_SO_H; i++) m.b2[i] = buf[p++];
    for(int i = 0; i < ML_SO_H; i++) m.W3[i] = buf[p++];
}

/* Accumulate exact force-matching loss and gradient for one normalized sample. */
static double accum_sample_grad(const SmoothOrbitModel &m, const double rel_n[3],
                                const double tgt_n[3], double weight, SmoothOrbitModel &g)
{
    const double x0 = rel_n[0], x1 = rel_n[1], x2 = rel_n[2];
    const double r2 = x0 * x0 + x1 * x1 + x2 * x2 + 1.0e-4;
    const double r = sqrt(r2);
    const double inp[ML_SO_IN] = {x0, x1, x2, log(1.0 + r)};
    const double c[3] = {x0 / (r * (1.0 + r)), x1 / (r * (1.0 + r)), x2 / (r * (1.0 + r))};

    double h1[ML_SO_H], ds1[ML_SO_H], dds1[ML_SO_H];
    for(int j = 0; j < ML_SO_H; j++) {
        double s = m.b1[j];
        for(int k = 0; k < ML_SO_IN; k++) {s += m.W1[j][k] * inp[k];}
        const double sig = ml_so_sigmoid(s);
        h1[j] = s * sig;
        ds1[j] = sig * (1.0 + s * (1.0 - sig));
        dds1[j] = sig * (1.0 - sig) * (2.0 + s * (1.0 - 2.0 * sig));
    }

    double ds2[ML_SO_H], dds2[ML_SO_H];
    for(int i = 0; i < ML_SO_H; i++) {
        double s = m.b2[i];
        for(int j = 0; j < ML_SO_H; j++) {s += m.W2[i][j] * h1[j];}
        const double sig = ml_so_sigmoid(s);
        ds2[i] = sig * (1.0 + s * (1.0 - sig));
        dds2[i] = sig * (1.0 - sig) * (2.0 + s * (1.0 - 2.0 * sig));
    }

    double g_z2[ML_SO_H], acc1[ML_SO_H], g_z1[ML_SO_H], g_inp[ML_SO_IN] = {0.0, 0.0, 0.0, 0.0};
    for(int i = 0; i < ML_SO_H; i++) {g_z2[i] = m.W3[i] * ds2[i];}
    for(int j = 0; j < ML_SO_H; j++) {
        double a = 0.0;
        for(int i = 0; i < ML_SO_H; i++) {a += m.W2[i][j] * g_z2[i];}
        acc1[j] = a;
        g_z1[j] = a * ds1[j];
    }
    for(int k = 0; k < ML_SO_IN; k++) {
        double a = 0.0;
        for(int j = 0; j < ML_SO_H; j++) {a += m.W1[j][k] * g_z1[j];}
        g_inp[k] = a;
    }

    double loss = 0.0, u[3];
    for(int d = 0; d < 3; d++) {
        const double ap = -(g_inp[d] + g_inp[3] * c[d]);
        const double diff = ap - tgt_n[d];
        loss += weight * diff * diff / 3.0;
        u[d] = (2.0 * weight / 3.0) * diff;
    }

    const double bar_g_inp[ML_SO_IN] = {-u[0], -u[1], -u[2], -(u[0]*c[0] + u[1]*c[1] + u[2]*c[2])};
    double bar_acc1[ML_SO_H], bar_z1[ML_SO_H];
    for(int j = 0; j < ML_SO_H; j++) {
        double b = 0.0;
        for(int k = 0; k < ML_SO_IN; k++) {
            g.W1[j][k] += g_z1[j] * bar_g_inp[k];
            b += m.W1[j][k] * bar_g_inp[k];
        }
        bar_acc1[j] = b * ds1[j];
        bar_z1[j] = b * acc1[j] * dds1[j];
    }

    double bar_z2[ML_SO_H];
    for(int i = 0; i < ML_SO_H; i++) {
        double b = 0.0;
        for(int j = 0; j < ML_SO_H; j++) {
            g.W2[i][j] += g_z2[i] * bar_acc1[j];
            b += m.W2[i][j] * bar_acc1[j];
        }
        g.W3[i] += ds2[i] * b;
        bar_z2[i] = b * m.W3[i] * dds2[i];
        g.b2[i] += bar_z2[i];
    }

    for(int j = 0; j < ML_SO_H; j++) {
        double bh1 = 0.0;
        for(int i = 0; i < ML_SO_H; i++) {
            g.W2[i][j] += bar_z2[i] * h1[j];
            bh1 += m.W2[i][j] * bar_z2[i];
        }
        bar_z1[j] += bh1 * ds1[j];
        g.b1[j] += bar_z1[j];
        for(int k = 0; k < ML_SO_IN; k++) {g.W1[j][k] += bar_z1[j] * inp[k];}
    }
    return loss;
}

/* Unit-independent 3x3 linear solve A * X = B via Gaussian elimination with pivoting. */
static bool solve_3x3(double A[3][3], double B[3][3], double X[3][3])
{
    double max_a = 0.0;
    double M[3][6];
    for(int i = 0; i < 3; i++) {
        for(int j = 0; j < 3; j++) {
            M[i][j] = A[i][j];
            M[i][j + 3] = B[i][j];
            const double aa = fabs(A[i][j]);
            if(aa > max_a) {max_a = aa;}
        }
    }
    if(!(max_a > 0.0) || !isfinite(max_a)) {return false;}
    const double piv_floor = 1.0e-12 * max_a;

    for(int col = 0; col < 3; col++) {
        int piv = col;
        for(int r = col + 1; r < 3; r++) {
            if(fabs(M[r][col]) > fabs(M[piv][col])) {piv = r;}
        }
        if(fabs(M[piv][col]) <= piv_floor) {return false;}
        if(piv != col) {
            for(int c = col; c < 6; c++) {std::swap(M[col][c], M[piv][c]);}
        }
        const double inv = 1.0 / M[col][col];
        for(int c = col; c < 6; c++) {M[col][c] *= inv;}
        for(int r = 0; r < 3; r++) {
            if(r == col) {continue;}
            const double f = M[r][col];
            for(int c = col; c < 6; c++) {M[r][c] -= f * M[col][c];}
        }
    }
    for(int i = 0; i < 3; i++)
        for(int j = 0; j < 3; j++) {
            X[i][j] = M[i][j + 3];
            if(!isfinite(X[i][j])) {return false;}
        }
    return true;
}

/* Select one deterministic global reference member position for periodic unwrapping. */
static bool get_global_ref_pos(const std::vector<int> &local_members, Vec3<double> &ref_pos)
{
    struct { int has_val; int rank; } loc_in, glob_out;
    loc_in.has_val = local_members.empty() ? 0 : 1;
    loc_in.rank = ThisTask;
    MPI_Allreduce(&loc_in, &glob_out, 1, MPI_2INT, MPI_MAXLOC, MPI_COMM_WORLD);
    if(glob_out.has_val == 0) {return false;}

    double pos_buf[3] = {0.0, 0.0, 0.0};
    if(ThisTask == glob_out.rank && !local_members.empty()) {
        const int idx = local_members[0];
        pos_buf[0] = P[idx].Pos[0];
        pos_buf[1] = P[idx].Pos[1];
        pos_buf[2] = P[idx].Pos[2];
    }
    MPI_Bcast(pos_buf, 3, MPI_DOUBLE, glob_out.rank, MPI_COMM_WORLD);
    ref_pos = Vec3<double>{pos_buf[0], pos_buf[1], pos_buf[2]};
    return true;
}

/* Unlabelled 3x3 residual tidal-tensor OOD score across all MPI ranks.
 * Fits da_i ~ T_res * rel_i and a_pred_i ~ T_int * rel_i over inner members
 * (r < 2 * r_scale) and returns ||T_res||_F / ||T_int||_F. Returns 1e9 on
 * insufficient samples or ill-conditioning (fail closed). */
static double compute_tidal_ood_score(const SmoothOrbitModel &m,
                                      const std::vector<int> &local_members)
{
    double loc[28] = {0.0}; /* [0..8]=XtX, [9..17]=Xt_da, [18..26]=Xt_ap, [27]=n_in */
    const double r_cut = 2.0 * m.r_scale;
    const Vec3<double> c_pos{m.center_pos[0], m.center_pos[1], m.center_pos[2]};
    const Vec3<double> a_com{m.center_acc[0], m.center_acc[1], m.center_acc[2]};

    for(int idx : local_members) {
        const Vec3<double> rel = min_image_diff(P[idx].Pos, c_pos);
        if(rel.norm() > r_cut) {continue;}
        const Vec3<double> a_pred = ml_smooth_orbit_eval_accel(m, rel);
        const Vec3<double> da = (P[idx].GravAccel - a_com) - a_pred;
        loc[27] += 1.0;
        for(int a = 0; a < 3; a++) {
            for(int b = 0; b < 3; b++) {
                loc[a * 3 + b]      += rel[a] * rel[b];
                loc[9 + a * 3 + b]  += rel[a] * da[b];
                loc[18 + a * 3 + b] += rel[a] * a_pred[b];
            }
        }
    }

    double glob[28] = {0.0};
    MPI_Allreduce(loc, glob, 28, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if(glob[27] < (double)ML_SO_MIN_OOD_SAMPLES) {return 1.0e9;}

    double XtX[3][3], B_da[3][3], B_ap[3][3], T_res[3][3], T_int[3][3];
    const double tr = glob[0] + glob[4] + glob[8];
    if(!(tr > 0.0) || !isfinite(tr)) {return 1.0e9;}
    const double reg = 1.0e-12 * tr;
    for(int a = 0; a < 3; a++) {
        for(int b = 0; b < 3; b++) {
            XtX[a][b]  = glob[a * 3 + b];
            B_da[a][b] = glob[9 + a * 3 + b];
            B_ap[a][b] = glob[18 + a * 3 + b];
        }
        XtX[a][a] += reg;
    }
    if(!solve_3x3(XtX, B_da, T_res) || !solve_3x3(XtX, B_ap, T_int)) {return 1.0e9;}

    double n_res = 0.0, n_int = 0.0;
    for(int a = 0; a < 3; a++)
        for(int b = 0; b < 3; b++) {
            n_res += T_res[a][b] * T_res[a][b];
            n_int += T_int[a][b] * T_int[a][b];
        }
    if(!(n_int > 0.0) || !isfinite(n_res) || !isfinite(n_int)) {return 1.0e9;}
    return sqrt(n_res) / sqrt(n_int);
}

/* Distributed Kokkos-native Adam fit of SmoothOrbitModel across all MPI ranks.
 * Subsamples deterministically to at most ML_SO_MAX_SAMPLES_PER_RANK per rank
 * and runs gradient accumulation via Kokkos::parallel_for + atomic_add on the
 * active execution space (OpenMP/CUDA/HIP). */
static void fit_model_distributed(SmoothOrbitModel &m, const std::vector<int> &local_members,
                                  int n_steps, bool warm_start)
{
    const Vec3<double> c_pos{m.center_pos[0], m.center_pos[1], m.center_pos[2]};
    const Vec3<double> a_com{m.center_acc[0], m.center_acc[1], m.center_acc[2]};
    const double inv_rs = 1.0 / m.r_scale;
    const double inv_as = 1.0 / m.a_scale;

    const size_t n_loc = local_members.size();
    const size_t stride = (n_loc > ML_SO_MAX_SAMPLES_PER_RANK)
                        ? ((n_loc + ML_SO_MAX_SAMPLES_PER_RANK - 1) / ML_SO_MAX_SAMPLES_PER_RANK)
                        : 1;
    const size_t n_sub = (n_loc > 0) ? ((n_loc + stride - 1) / stride) : 0;

    /* Allocate device-visible shared sample & gradient buffers (fall back to host if unavailable). */
    double *rel_dev = (n_sub > 0) ? static_cast<double *>(gizmo_gpu_alloc_shared(3 * n_sub * sizeof(double), "ml_so_rel")) : nullptr;
    double *tgt_dev = (n_sub > 0) ? static_cast<double *>(gizmo_gpu_alloc_shared(3 * n_sub * sizeof(double), "ml_so_tgt")) : nullptr;
    double *w_dev   = (n_sub > 0) ? static_cast<double *>(gizmo_gpu_alloc_shared(n_sub * sizeof(double), "ml_so_w")) : nullptr;
    double *grad_dev = static_cast<double *>(gizmo_gpu_alloc_shared(ML_SO_NPARAMS * sizeof(double), "ml_so_grad"));
    const bool use_kokkos = (g_shared_model != nullptr && grad_dev != nullptr && (n_sub == 0 || (rel_dev && tgt_dev && w_dev)));

    std::vector<double> rel_host, tgt_host, w_host;
    if(!use_kokkos) {
        rel_host.resize(3 * n_sub);
        tgt_host.resize(3 * n_sub);
        w_host.resize(n_sub);
    }
    double *rel_ptr = use_kokkos ? rel_dev : rel_host.data();
    double *tgt_ptr = use_kokkos ? tgt_dev : tgt_host.data();
    double *w_ptr   = use_kokkos ? w_dev   : w_host.data();

    double w_sum_loc = 0.0;
    const double w_stride = (double)stride;
    for(size_t s = 0; s < n_sub; s++) {
        const int idx = local_members[s * stride];
        const Vec3<double> rel = min_image_diff(P[idx].Pos, c_pos) * inv_rs;
        const Vec3<double> aint = (P[idx].GravAccel - a_com) * inv_as;
        rel_ptr[3*s+0] = rel[0];  rel_ptr[3*s+1] = rel[1];  rel_ptr[3*s+2] = rel[2];
        tgt_ptr[3*s+0] = aint[0]; tgt_ptr[3*s+1] = aint[1]; tgt_ptr[3*s+2] = aint[2];
        const double am = aint.norm();
        const double w = w_stride / ((am + 0.3) * (am + 0.3));
        w_ptr[s] = w;
        w_sum_loc += w;
    }
    double w_sum_glob = 0.0;
    MPI_Allreduce(&w_sum_loc, &w_sum_glob, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    const double inv_w_glob = (w_sum_glob > 0.0) ? (1.0 / w_sum_glob) : 1.0;

    if(!warm_start) {init_model_weights(m);}
    double theta[ML_SO_NPARAMS], grad_loc[ML_SO_NPARAMS], grad_glob[ML_SO_NPARAMS];
    double adam_m[ML_SO_NPARAMS] = {0.0}, adam_v[ML_SO_NPARAMS] = {0.0};
    pack_params(m, theta);

    const double lr0 = warm_start ? 4.0e-3 : 8.0e-3;
    const double beta1 = 0.9, beta2 = 0.999, eps_adam = 1.0e-8;
    double b1t = 1.0, b2t = 1.0;

    for(int step = 0; step < n_steps; step++) {
        if(use_kokkos) {
            memcpy(g_shared_model, &m, sizeof(SmoothOrbitModel));
            memset(grad_dev, 0, ML_SO_NPARAMS * sizeof(double));
            if(n_sub > 0) {
                const SmoothOrbitModel *m_d = g_shared_model;
                const double *r_d = rel_dev;
                const double *t_d = tgt_dev;
                const double *w_d = w_dev;
                double *g_d = grad_dev;
                Kokkos::parallel_for("ml_so_grad",
                    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(0, n_sub),
                    KOKKOS_LAMBDA(const size_t s) {
                        ml_so_accum_sample_grad_atomic(*m_d, &r_d[3*s], &t_d[3*s], w_d[s] * inv_w_glob, g_d);
                    });
                Kokkos::fence("ml_so_grad");
            }
            MPI_Allreduce(grad_dev, grad_glob, ML_SO_NPARAMS, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        } else {
            SmoothOrbitModel g_acc = {};
            for(size_t s = 0; s < n_sub; s++) {
                accum_sample_grad(m, &rel_ptr[3*s], &tgt_ptr[3*s], w_ptr[s] * inv_w_glob, g_acc);
            }
            pack_params(g_acc, grad_loc);
            MPI_Allreduce(grad_loc, grad_glob, ML_SO_NPARAMS, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        }

        b1t *= beta1;
        b2t *= beta2;
        const double lr = lr0 * 0.5 * (1.0 + cos(M_PI * (double)step / (double)n_steps));
        for(int p = 0; p < ML_SO_NPARAMS; p++) {
            const double gp = grad_glob[p];
            adam_m[p] = beta1 * adam_m[p] + (1.0 - beta1) * gp;
            adam_v[p] = beta2 * adam_v[p] + (1.0 - beta2) * gp * gp;
            const double mhat = adam_m[p] / (1.0 - b1t);
            const double vhat = adam_v[p] / (1.0 - b2t);
            theta[p] -= lr * mhat / (sqrt(vhat) + eps_adam);
        }
        unpack_params(theta, m);
    }

    if(rel_dev)  {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(rel_dev);}
    if(tgt_dev)  {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(tgt_dev);}
    if(w_dev)    {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(w_dev);}
    if(grad_dev) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(grad_dev);}
}

} // anonymous namespace

const SmoothOrbitModel *ml_smooth_orbit_host_model_ptr(void)   { return &g_state.model; }
const SmoothOrbitModel *ml_smooth_orbit_device_model_ptr(void) { return g_shared_model; }
int ml_smooth_orbit_get_group_timebin(void)                    { return g_state.model.group_timebin; }
int ml_smooth_orbit_is_group_active(void)                      { return g_state.model.valid; }

void ml_smooth_orbit_restart_buffer(void **ptr, size_t *nbytes)
{
    if(ptr)    {*ptr = &g_state;}
    if(nbytes) {*nbytes = sizeof(g_state);}
}

void ml_smooth_orbit_post_restart(void)
{
    if(!g_initialized) {ml_smooth_orbit_init();}
    sync_model_to_shared();
}

void ml_smooth_orbit_init(void)
{
    if(g_initialized) {return;}
    if(RestartFlag != 1) {
        memset(&g_state, 0, sizeof(g_state));
        g_state.model.target_type = ML_SMOOTH_ORBIT;
        g_state.model.r_scale = 1.0;
        g_state.model.a_scale = 1.0;
        g_state.model.valid = 0;
    }
    sync_model_to_shared();
    g_initialized = 1;
}

void ml_smooth_orbit_finalize(void)
{
    if(g_shared_model) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_shared_model);
        g_shared_model = nullptr;
    }
    if(ThisTask == 0 && (g_state.n_accepted_windows > 0 || g_state.n_refused_windows > 0)) {
        printf("ML_SMOOTH_ORBIT summary: accepted_windows=%lld refused_windows=%lld\n",
               g_state.n_accepted_windows, g_state.n_refused_windows);
        fflush(stdout);
    }
    g_initialized = 0;
}

/* Called at the top of find_timesteps() after do_second_halfstep_kick() and
 * before bins are assigned. O(1) no-op on fine ticks where the active cohort
 * is not synchronized or when no eligible collisionless particles exist. */
void ml_smooth_orbit_prepare_step(void)
{
    if(!g_initialized) {ml_smooth_orbit_init();}
    if(ML_SO_ELIGIBLE_MASK == 0u) {return;}

    /* Fast path on tiny steps: if the cohort is currently promoted and its coarse
     * bin is not active on this sync point, return immediately with zero MPI. */
    if(g_state.model.valid && All.Ti_Current > 0 && All.HighestActiveTimeBin < g_state.model.group_timebin) {
        return;
    }

    /* Fast path for simulations with zero eligible particles (rechecked on top-level steps). */
    if(g_state.no_eligible_cached && All.Ti_Current > 0 && All.HighestActiveTimeBin < All.HighestOccupiedTimeBin) {
        return;
    }

    /* Collect active eligible collisionless particles with resolved gravity. */
    std::vector<int> candidates;
    candidates.reserve(ActiveParticleList.size());
    double loc_ma[2] = {0.0, 0.0}; /* [0]=sum m, [1]=sum m*|a| */
    for(int idx : ActiveParticleList) {
        if(!is_eligible_member(idx)) {continue;}
        const double am = P[idx].GravAccel.norm();
        if(am > 0.0) {
            candidates.push_back(idx);
            loc_ma[0] += P[idx].Mass;
            loc_ma[1] += P[idx].Mass * am;
        }
    }

    std::vector<int> local_members;
    if(ML_SO_USE_CORE_FILTER) {
        /* Multi-type mode: if a cohort is already active and fitted, keep its exact
         * membership fixed across consecutive accepted windows (no per-step churn);
         * only rediscover the dense core on initial fit or after OOD refusal. */
        if(g_state.model.valid && g_state.model_fitted) {
            local_members.reserve(candidates.size());
            for(int idx : candidates) {
                if(is_active_cohort_member(idx)) {local_members.push_back(idx);}
            }
        } else {
            /* Discover a new multi-type dense core only on a top-level synchronized tick
             * so the full eligible population is visible (never a tiny fine-bin subset). */
            if(All.Ti_Current > 0 && All.HighestActiveTimeBin < All.HighestOccupiedTimeBin) {
                for(int idx : candidates) {P[idx].ML_SmoothOrbitActive = 0; P[idx].ML_CohortGen = 0;}
                return;
            }
            /* Robust spike-immune dense-core selection: particles with |a| >= 1.5 * a_mean
             * (mass-weighted mean over all eligible particles), avoiding single-pair spikes. */
            double glob_ma[2] = {0.0, 0.0};
            MPI_Allreduce(loc_ma, glob_ma, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            if(!(glob_ma[0] > 0.0) || !(glob_ma[1] > 0.0)) {
                g_state.no_eligible_cached = 1;
                invalidate_group_window(candidates, true);
                return;
            }
            g_state.no_eligible_cached = 0;
            const double a_cut = 1.5 * (glob_ma[1] / glob_ma[0]);
            local_members.reserve(candidates.size());
            for(int idx : candidates) {
                if(P[idx].GravAccel.norm() >= a_cut) {local_members.push_back(idx);}
                else {P[idx].ML_SmoothOrbitActive = 0; P[idx].ML_CohortGen = 0;}
            }
        }
    } else {
        /* Single-type mode: dynamically check live population count so SF/swallowing
         * never leaves a stale lifetime total. */
        long long loc_counts[2] = {(long long)candidates.size(), 0};
        for(int i = 0; i < NumPart; i++) {
            if(is_eligible_member(i)) {loc_counts[1]++;}
        }
        long long glob_counts[2] = {0, 0};
        MPI_Allreduce(loc_counts, glob_counts, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        if(glob_counts[1] < ML_SO_MIN_GROUP_MEMBERS) {
            g_state.no_eligible_cached = (glob_counts[1] == 0) ? 1 : 0;
            invalidate_group_window(candidates, true);
            return;
        }
        g_state.no_eligible_cached = 0;
        if(glob_counts[0] < glob_counts[1]) {
            for(int idx : candidates) {P[idx].ML_SmoothOrbitActive = 0; P[idx].ML_CohortGen = 0;}
            return;
        }
        local_members.swap(candidates);
    }

    long long n_act_loc = (long long)local_members.size(), n_act_glob = 0;
    MPI_Allreduce(&n_act_loc, &n_act_glob, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if(n_act_glob < ML_SO_MIN_GROUP_MEMBERS) {
        invalidate_group_window(local_members, true);
        return;
    }
    g_state.last_cohort_size = n_act_glob;

    if(g_state.recovery_steps_left > 0) {
        g_state.recovery_steps_left--;
        invalidate_group_window(local_members, false);
        return;
    }

    /* Compute periodic-safe group CoM position, velocity, and CoM acceleration. */
    Vec3<double> ref_pos{0.0, 0.0, 0.0};
    if(!get_global_ref_pos(local_members, ref_pos)) {
        invalidate_group_window(local_members, true);
        return;
    }

    double loc_com[10] = {0.0}, glob_com[10] = {0.0};
    for(int idx : local_members) {
        const double m = P[idx].Mass;
        const Vec3<double> dpos = min_image_diff(P[idx].Pos, ref_pos);
        loc_com[0] += m;
        for(int d = 0; d < 3; d++) {
            loc_com[1 + d] += m * dpos[d];
            loc_com[4 + d] += m * P[idx].Vel[d];
            loc_com[7 + d] += m * P[idx].GravAccel[d];
        }
    }
    MPI_Allreduce(loc_com, glob_com, 10, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if(!(glob_com[0] > 0.0) || !isfinite(glob_com[0])) {
        invalidate_group_window(local_members, true);
        return;
    }
    const double invM = 1.0 / glob_com[0];
    for(int d = 0; d < 3; d++) {
        g_state.model.center_pos[d] = ref_pos[d] + glob_com[1 + d] * invM;
        g_state.model.center_vel[d] = glob_com[4 + d] * invM;
        g_state.model.center_acc[d] = glob_com[7 + d] * invM;
    }

    /* Compute characteristic radius and internal acceleration scale. */
    double loc_sc[3] = {0.0}, glob_sc[2] = {0.0};
    const Vec3<double> c_pos{g_state.model.center_pos[0], g_state.model.center_pos[1], g_state.model.center_pos[2]};
    const Vec3<double> c_vel{g_state.model.center_vel[0], g_state.model.center_vel[1], g_state.model.center_vel[2]};
    const Vec3<double> a_com{g_state.model.center_acc[0], g_state.model.center_acc[1], g_state.model.center_acc[2]};
    for(int idx : local_members) {
        const double m = P[idx].Mass;
        loc_sc[0] += m * min_image_diff(P[idx].Pos, c_pos).norm();
        loc_sc[1] += m * (P[idx].GravAccel - a_com).norm();
        const double v2 = (P[idx].Vel - c_vel).norm_sq();
        if(v2 > loc_sc[2]) {loc_sc[2] = v2;}
    }
    MPI_Allreduce(loc_sc, glob_sc, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    double vmax2_glob = 0.0;
    MPI_Allreduce(&loc_sc[2], &vmax2_glob, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    const double r_mean = glob_sc[0] * invM;
    const double a_mean = glob_sc[1] * invM;
    if(!(r_mean > 0.0) || !(a_mean > 0.0) || !isfinite(r_mean) || !isfinite(a_mean)) {
        invalidate_group_window(local_members, true);
        return;
    }

    int fitted_now = 0;
    if(!g_state.model_fitted) {
        const bool warm = (g_state.n_refused_windows > 0);
        g_state.model.r_scale = 0.5 * r_mean;
        g_state.model.a_scale = a_mean;
        fit_model_distributed(g_state.model, local_members,
                              warm ? ML_SO_FIT_STEPS_REFIT : ML_SO_FIT_STEPS_INIT, warm);
        g_state.model_fitted = 1;
        fitted_now = 1;
    }

    const double ood = compute_tidal_ood_score(g_state.model, local_members);
    if(!isfinite(ood) || ood > ML_SO_OOD_THRESH) {
        g_state.n_refused_windows++;
        g_state.consecutive_refusals++;
        int backoff = ML_SO_RECOVERY_STEPS_BASE << std::min(g_state.consecutive_refusals - 1, 3);
        if(backoff > ML_SO_RECOVERY_STEPS_MAX) {backoff = ML_SO_RECOVERY_STEPS_MAX;}
        g_state.recovery_steps_left = backoff;
        if(ThisTask == 0) {
            printf("ML_SMOOTH_ORBIT: OOD refusal at Time=%g (tidal_score=%.3f > %.3f, backoff=%d); falling back to native KDK\n",
                   All.Time, ood, ML_SO_OOD_THRESH, backoff);
            fflush(stdout);
        }
        invalidate_group_window(local_members, true);
        return;
    }
    g_state.consecutive_refusals = 0;

    /* Choose shared coarse timebin: ~0.80 * t_dyn_phys, synchronized to Ti_Current
     * and capped at PM_Ti_endstep under PMGRID so PM kicks never split an active window. */
    const double a_fac = All.ComovingIntegrationOn ? All.Time : 1.0;
    const double t_dyn_phys = sqrt((a_fac * a_fac * a_fac) * g_state.model.r_scale / g_state.model.a_scale);
    double dt_target = 0.80 * t_dyn_phys;
    if(All.ComovingIntegrationOn) {
        dt_target *= hubble_function(All.Time); /* physical dt -> d(ln a) */
    }
    if(dt_target > All.MaxSizeTimestep) {dt_target = All.MaxSizeTimestep;}
    integertime ti_want = (integertime)(dt_target / All.Timebase_interval);
    if(ti_want < 2) {ti_want = 2;}
#ifdef PMGRID
    /* On a PM rollover tick (PM_Ti_endstep <= Ti_Current), the next PM interval has not
     * yet been assigned in find_timesteps(); take one native step so the next window is
     * capped cleanly against the known PM_Ti_endstep. */
    if(All.PM_Ti_endstep <= All.Ti_Current) {
        invalidate_group_window(local_members, false);
        return;
    }
    const integertime ti_pm_rem = All.PM_Ti_endstep - All.Ti_Current;
    if(ti_want > ti_pm_rem) {ti_want = ti_pm_rem;}
#endif
    integertime ti_pow2 = TIMEBASE >> 1;
    while(ti_pow2 > ti_want && ti_pow2 > 1) {ti_pow2 >>= 1;}
    int bin = get_timestep_bin(ti_pow2);
    if(bin >= TIMEBINS) {bin = TIMEBINS - 1;}
    if(bin < 1) {bin = 1;}
    while(bin > 1 && TimeBinActive[bin] == 0) {bin--;}
    const integertime ti_bin = GET_INTEGERTIME_FROM_TIMEBIN(bin);

    g_state.model.cohort_gen++;
    if(g_state.model.cohort_gen == 0u) {g_state.model.cohort_gen = 1u;}
    g_state.model.group_timebin = bin;
    g_state.model.substep_dt = 0.04 * t_dyn_phys;
    g_state.model.substep_dti = (long long)((ti_bin >= 20) ? (ti_bin / 20) : 1);
    g_state.model.max_speed_bound = c_vel.norm() + sqrt(vmax2_glob + 4.0 * g_state.model.a_scale * g_state.model.r_scale);
    g_state.model.ti_ref = (long long)All.Ti_Current;
    g_state.model.valid = 1;
    g_state.capture_anchors_pending = 1;
    g_state.n_accepted_windows++;

    if(fitted_now && ThisTask == 0) {
        printf("ML_SMOOTH_ORBIT: fitted at Time=%g (N=%lld, gen=%u, r_scale=%.4g, a_scale=%.4g, ood=%.4f, bin=%d, dt=%.4g, h_sub=%.4g)\n",
               All.Time, g_state.last_cohort_size, g_state.model.cohort_gen,
               g_state.model.r_scale, g_state.model.a_scale, ood,
               bin, ti_bin * All.Timebase_interval, g_state.model.substep_dt);
        fflush(stdout);
    }

    const double vcom_mag = c_vel.norm();
    const double pot_term = 4.0 * g_state.model.a_scale * g_state.model.r_scale;
    for(int idx : local_members) {
        P[idx].ML_SmoothOrbitActive = 1;
        P[idx].ML_CohortGen = g_state.model.cohort_gen;
        const double vrel2 = (P[idx].Vel - c_vel).norm_sq();
        P[idx].ML_SpeedBound = (MyFloat)(vcom_mag + sqrt(vrel2 + pot_term));
    }
    sync_model_to_shared();
}

/* Called right after do_first_halfstep_kick() to lock post-kick1 anchors,
 * record the initial external tidal torque tau_ext(t0) on the group, and
 * update lab-frame speed bounds with post-kick1 velocities. */
void ml_smooth_orbit_capture_anchors(void)
{
    if(!g_state.model.valid || !g_state.capture_anchors_pending) {return;}
    g_state.capture_anchors_pending = 0;

    const Vec3<double> c_pos{g_state.model.center_pos[0], g_state.model.center_pos[1], g_state.model.center_pos[2]};
    const Vec3<double> a_com{g_state.model.center_acc[0], g_state.model.center_acc[1], g_state.model.center_acc[2]};

    double loc_v[7] = {0.0}, glob_v[7] = {0.0};
    for(int idx : ActiveParticleList) {
        if(is_active_cohort_member(idx)) {
            const Vec3<double> r = min_image_diff(P[idx].Pos, c_pos);
            P[idx].ML_AnchorPos = c_pos + r;
            P[idx].ML_AnchorVel = P[idx].Vel;
            P[idx].ML_AnchorTi  = All.Ti_Current;
            const double m = P[idx].Mass;
            loc_v[0] += m;
            for(int d = 0; d < 3; d++) {loc_v[1 + d] += m * P[idx].Vel[d];}
            const Vec3<double> a_rel = P[idx].GravAccel - a_com;
            loc_v[4] += m * (r[1]*a_rel[2] - r[2]*a_rel[1]);
            loc_v[5] += m * (r[2]*a_rel[0] - r[0]*a_rel[2]);
            loc_v[6] += m * (r[0]*a_rel[1] - r[1]*a_rel[0]);
        }
    }
    MPI_Allreduce(loc_v, glob_v, 7, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if(glob_v[0] > 0.0) {
        for(int d = 0; d < 3; d++) {
            g_state.model.center_vel[d] = glob_v[1 + d] / glob_v[0];
            g_state.anchor_torque[d]    = glob_v[4 + d];
        }
        g_state.model.ti_ref = (long long)All.Ti_Current;
        const Vec3<double> c_vel{g_state.model.center_vel[0], g_state.model.center_vel[1], g_state.model.center_vel[2]};
        const double vcom_mag = c_vel.norm();
        const double pot_term = 4.0 * g_state.model.a_scale * g_state.model.r_scale;
        for(int idx : ActiveParticleList) {
            if(is_active_cohort_member(idx)) {
                const double vrel2 = (P[idx].Vel - c_vel).norm_sq();
                P[idx].ML_SpeedBound = (MyFloat)(vcom_mag + sqrt(vrel2 + pot_term));
            }
        }
        sync_model_to_shared();
    }
}

/* On fine ticks where promoted members are inactive, advance their stored
 * state once to All.Ti_Current from their exact post-kick1 anchors so tree
 * walks read current positions directly instead of re-integrating the orbit
 * per pair interaction. Bit-for-bit invariant under anchored evaluation. */
void ml_smooth_orbit_drift_stale_members(void)
{
    if(!g_state.model.valid || All.Ti_Current <= 0) {return;}
    if(All.HighestActiveTimeBin >= g_state.model.group_timebin) {return;}

    int drifted_any = 0;
    for(int i = 0; i < NumPart; i++) {
        if(is_active_cohort_member(i) && P[i].Ti_current < All.Ti_Current) {
            drift_particle(i, All.Ti_Current);
            drifted_any = 1;
        }
    }
    if(drifted_any) {gpu_particles_arena_invalidate();}
}

/* Called at the start of do_second_halfstep_kick() to restore exact group
 * linear and angular momentum after independent per-particle drift, and to
 * refresh center_acc from the newly computed gravity accelerations for kick2. */
void ml_smooth_orbit_sync_group_momentum(void)
{
    if(!g_state.model.valid || All.Ti_Current == 0) {return;}
    if(All.HighestActiveTimeBin < g_state.model.group_timebin) {return;}

    std::vector<int> local_members;
    local_members.reserve(ActiveParticleList.size());
    for(int idx : ActiveParticleList) {
        if(is_active_cohort_member(idx)) {local_members.push_back(idx);}
    }

    Vec3<double> ref_pos{0.0, 0.0, 0.0};
    if(!get_global_ref_pos(local_members, ref_pos)) {return;}

    double loc[13] = {0.0}, glob[13] = {0.0};
    for(int idx : local_members) {
        const double m = P[idx].Mass;
        const Vec3<double> dp_now = min_image_diff(P[idx].Pos, ref_pos);
        const Vec3<double> dp_anc = min_image_diff(P[idx].ML_AnchorPos, ref_pos);
        loc[0] += m;
        for(int d = 0; d < 3; d++) {
            loc[1 + d]  += m * dp_now[d];
            loc[4 + d]  += m * P[idx].Vel[d];
            loc[7 + d]  += m * dp_anc[d];
            loc[10 + d] += m * P[idx].GravAccel[d];
        }
    }
    MPI_Allreduce(loc, glob, 13, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if(!(glob[0] > 0.0)) {return;}

    const double invM = 1.0 / glob[0];
    for(int d = 0; d < 3; d++) {g_state.model.center_acc[d] = glob[10 + d] * invM;}
    sync_model_to_shared();

    const Vec3<double> c_now{ref_pos[0] + glob[1] * invM, ref_pos[1] + glob[2] * invM, ref_pos[2] + glob[3] * invM};
    const Vec3<double> v_now{glob[4] * invM, glob[5] * invM, glob[6] * invM};
    const Vec3<double> c_anc{ref_pos[0] + glob[7] * invM, ref_pos[1] + glob[8] * invM, ref_pos[2] + glob[9] * invM};
    const Vec3<double> v_exp{g_state.model.center_vel[0], g_state.model.center_vel[1], g_state.model.center_vel[2]};
    const Vec3<double> a_com_now{g_state.model.center_acc[0], g_state.model.center_acc[1], g_state.model.center_acc[2]};
    const Vec3<double> dv_lin = v_exp - v_now;

    /* Preserve real physical external tidal torque across [t0, t1] via trapezoidal rule:
     * L_target = L_anc + 0.5 * dt_win * (tau_ext(t0) + tau_ext(t1)). */
    double loc_ang[12] = {0.0}, glob_ang[12] = {0.0}; /* [0..2]=L_anc-L_now, [3..8]=I_sym, [9..11]=tau_now */
    for(int idx : local_members) {
        P[idx].Vel += dv_lin;
        const double m = P[idx].Mass;
        const Vec3<double> r_now = min_image_diff(P[idx].Pos, c_now);
        const Vec3<double> v_rel = P[idx].Vel - v_exp;
        const Vec3<double> r_anc = min_image_diff(P[idx].ML_AnchorPos, c_anc);
        const Vec3<double> v_anc = P[idx].ML_AnchorVel - v_exp;
        const Vec3<double> a_rel = P[idx].GravAccel - a_com_now;
        const Vec3<double> L_now{r_now[1]*v_rel[2] - r_now[2]*v_rel[1],
                                 r_now[2]*v_rel[0] - r_now[0]*v_rel[2],
                                 r_now[0]*v_rel[1] - r_now[1]*v_rel[0]};
        const Vec3<double> L_anc{r_anc[1]*v_anc[2] - r_anc[2]*v_anc[1],
                                 r_anc[2]*v_anc[0] - r_anc[0]*v_anc[2],
                                 r_anc[0]*v_anc[1] - r_anc[1]*v_anc[0]};
        const Vec3<double> dL = (L_anc - L_now) * m;
        loc_ang[0] += dL[0]; loc_ang[1] += dL[1]; loc_ang[2] += dL[2];
        const double r2 = r_now.norm_sq();
        loc_ang[3] += m * (r2 - r_now[0]*r_now[0]);
        loc_ang[4] += m * (-r_now[0]*r_now[1]);
        loc_ang[5] += m * (-r_now[0]*r_now[2]);
        loc_ang[6] += m * (r2 - r_now[1]*r_now[1]);
        loc_ang[7] += m * (-r_now[1]*r_now[2]);
        loc_ang[8] += m * (r2 - r_now[2]*r_now[2]);
        loc_ang[9]  += m * (r_now[1]*a_rel[2] - r_now[2]*a_rel[1]);
        loc_ang[10] += m * (r_now[2]*a_rel[0] - r_now[0]*a_rel[2]);
        loc_ang[11] += m * (r_now[0]*a_rel[1] - r_now[1]*a_rel[0]);
    }
    MPI_Allreduce(loc_ang, glob_ang, 12, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    const double dt_win = All.ComovingIntegrationOn
        ? ml_so_table_factor(GravKickTable, g_state.model.ti_ref, (long long)All.Ti_Current,
                             DriftTable_logTimeBegin, DriftTable_logTimeMax,
                             All.Timebase_interval, DRIFT_TABLE_LENGTH)
        : (double)(All.Ti_Current - (integertime)g_state.model.ti_ref) * All.Timebase_interval;
    const double dL_corr[3] = {
        glob_ang[0] + 0.5 * dt_win * (g_state.anchor_torque[0] + glob_ang[9]),
        glob_ang[1] + 0.5 * dt_win * (g_state.anchor_torque[1] + glob_ang[10]),
        glob_ang[2] + 0.5 * dt_win * (g_state.anchor_torque[2] + glob_ang[11])
    };

    const double tr = glob_ang[3] + glob_ang[6] + glob_ang[8];
    if(!(tr > 0.0) || !isfinite(tr)) {return;}
    const double reg = 1.0e-12 * tr;
    double Imat[3][3] = {
        {glob_ang[3] + reg, glob_ang[4],       glob_ang[5]},
        {glob_ang[4],       glob_ang[6] + reg, glob_ang[7]},
        {glob_ang[5],       glob_ang[7],       glob_ang[8] + reg}
    };
    double rhs[3][3] = {{dL_corr[0], 0, 0}, {dL_corr[1], 0, 0}, {dL_corr[2], 0, 0}};
    double sol[3][3] = {};
    if(solve_3x3(Imat, rhs, sol)) {
        const Vec3<double> omega{sol[0][0], sol[1][0], sol[2][0]};
        for(int idx : local_members) {
            const Vec3<double> r = min_image_diff(P[idx].Pos, c_now);
            P[idx].Vel[0] += omega[1]*r[2] - omega[2]*r[1];
            P[idx].Vel[1] += omega[2]*r[0] - omega[0]*r[2];
            P[idx].Vel[2] += omega[0]*r[1] - omega[1]*r[0];
        }
    }
}

#endif /* ML_SMOOTH_ORBIT */
