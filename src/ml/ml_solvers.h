/* Single-Source-of-Truth (SSOT) device-portable solvers, geometry wrapping, and parallel
 * host helpers shared across GIZMO's ML & classical gravitational acceleration modules:
 *   - ml_wrap_3d_dev / ml_min_image_dev (exact BOX_REFLECT_* / BOX_OUTFLOW_* periodic wrap)
 *   - ml_solve_spd_cholesky_team<N>     (team-parallel in-place Cholesky + Frobenius cond bound)
 *   - ml_parallel_sort                  (undersized-team-safe OpenMP parallel merge-sort)
 *   - ml_gravity_gas_patch_compile_eligible() / ml_gravity_species_patch_eligible()
 */
#ifndef GIZMO_ML_SOLVERS_H
#define GIZMO_ML_SOLVERS_H

#include <algorithm>
#include <cmath>
#include <vector>
#include <Kokkos_Core.hpp>
#ifdef _OPENMP
#include <omp.h>
#endif

/* Exact per-axis periodic wrap flags matching GIZMO's BOX_PERIODIC / BOX_REFLECT_* / BOX_OUTFLOW_*. */
struct MlBoxGeomPOD
{
    double box_x = 0.0, box_y = 0.0, box_z = 0.0;
    int wrap_x = 0, wrap_y = 0, wrap_z = 0;
};

static inline MlBoxGeomPOD ml_current_box_geom(double bx, double by, double bz)
{
    MlBoxGeomPOD g{};
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)
    g.box_x = bx; g.box_y = by; g.box_z = bz;
#if !defined(BOX_REFLECT_X) && !defined(BOX_OUTFLOW_X)
    g.wrap_x = (bx > 0.0) ? 1 : 0;
#endif
#if !defined(BOX_REFLECT_Y) && !defined(BOX_OUTFLOW_Y)
    g.wrap_y = (by > 0.0) ? 1 : 0;
#endif
#if !defined(BOX_REFLECT_Z) && !defined(BOX_OUTFLOW_Z)
    g.wrap_z = (bz > 0.0) ? 1 : 0;
#endif
#else
    (void)bx; (void)by; (void)bz;
#endif
    return g;
}

KOKKOS_INLINE_FUNCTION
static void ml_wrap_3d_dev(double &dx, double &dy, double &dz, const MlBoxGeomPOD &g)
{
    if(g.wrap_x) {
        const double hx = 0.5 * g.box_x;
        if(dx >  hx) {dx -= g.box_x;}
        if(dx < -hx) {dx += g.box_x;}
    }
    if(g.wrap_y) {
        const double hy = 0.5 * g.box_y;
        if(dy >  hy) {dy -= g.box_y;}
        if(dy < -hy) {dy += g.box_y;}
    }
    if(g.wrap_z) {
        const double hz = 0.5 * g.box_z;
        if(dz >  hz) {dz -= g.box_z;}
        if(dz < -hz) {dz += g.box_z;}
    }
}

KOKKOS_INLINE_FUNCTION
static void ml_min_image_dev(const double a[3], const double b[3],
                             const MlBoxGeomPOD &g, double out[3])
{
    out[0] = a[0] - b[0];
    out[1] = a[1] - b[1];
    out[2] = a[2] - b[2];
    ml_wrap_3d_dev(out[0], out[1], out[2], g);
}

/* Exact 3D Rodrigues rotation of vector v by angle vector theta = omega * dt:
 *   v_rot = v cos|theta| + (k x v) sin|theta| + k (k . v) (1 - cos|theta|)
 * Used for co-rotating frame potential evaluation (eliminates rotating m=2 bar damping). */
KOKKOS_INLINE_FUNCTION
static void ml_rodrigues_rotate_dev(const double omega[3], double dt,
                                    const double v[3], double out[3])
{
    const double vx = v[0], vy = v[1], vz = v[2]; /* snapshot for in-place aliasing safety */
    const double tx = omega[0] * dt, ty = omega[1] * dt, tz = omega[2] * dt;
    const double th2 = tx * tx + ty * ty + tz * tz;
    if(th2 < 1.0e-24) {
        out[0] = vx + (ty * vz - tz * vy);
        out[1] = vy + (tz * vx - tx * vz);
        out[2] = vz + (tx * vy - ty * vx);
        return;
    }
    const double th = sqrt(th2);
    const double inv_th = 1.0 / th;
    const double kx = tx * inv_th, ky = ty * inv_th, kz = tz * inv_th;
    const double c = cos(th), s = sin(th), omc = 1.0 - c;
    const double kdv = kx * vx + ky * vy + kz * vz;
    const double cx = ky * vz - kz * vy;
    const double cy = kz * vx - kx * vz;
    const double cz = kx * vy - ky * vx;
    out[0] = vx * c + cx * s + kx * kdv * omc;
    out[1] = vy * c + cy * s + ky * kdv * omc;
    out[2] = vz * c + cz * s + kz * kdv * omc;
}

/* Undersized-team-safe OpenMP parallel merge-sort (fixes Codex Stage-0 P0-5):
 * uses parallel-for over logical chunks 0..nthr-1 so every chunk is guaranteed
 * sorted even if the OpenMP runtime grants fewer workers than requested. */
template <typename T, typename Cmp>
static void ml_parallel_sort(std::vector<T> &vec, Cmp cmp)
{
    const size_t n = vec.size();
#ifdef _OPENMP
    const int nthr = std::min(omp_get_max_threads(), 16);
    if(n >= 4096 && nthr >= 2) {
        std::vector<size_t> bounds(nthr + 1);
        for(int t = 0; t <= nthr; t++) {bounds[t] = (n * (size_t)t) / (size_t)nthr;}
#pragma omp parallel for num_threads(nthr) schedule(static)
        for(int c = 0; c < nthr; c++) {
            std::sort(vec.begin() + bounds[c], vec.begin() + bounds[c + 1], cmp);
        }
        std::vector<T> tmp(n);
        std::vector<T> *src = &vec, *dst = &tmp;
        int runs = nthr;
        while(runs > 1) {
            const int pairs = runs / 2;
#pragma omp parallel for num_threads(std::min(pairs, nthr)) schedule(static)
            for(int p = 0; p < pairs; p++) {
                const size_t a = bounds[2 * p];
                const size_t m = bounds[2 * p + 1];
                const size_t b = bounds[2 * p + 2];
                std::merge(src->begin() + a, src->begin() + m,
                           src->begin() + m, src->begin() + b,
                           dst->begin() + a, cmp);
            }
            if(runs & 1) {
                const size_t a = bounds[runs - 1];
                const size_t b = bounds[runs];
                std::copy(src->begin() + a, src->begin() + b, dst->begin() + a);
            }
            std::vector<size_t> nb;
            nb.reserve(pairs + (runs & 1) + 1);
            for(int p = 0; p < pairs; p++) {nb.push_back(bounds[2 * p]);}
            if(runs & 1) {nb.push_back(bounds[runs - 1]);}
            nb.push_back(n);
            bounds.swap(nb);
            std::swap(src, dst);
            runs = pairs + (runs & 1);
        }
        if(src != &vec) {vec.swap(tmp);}
        return;
    }
#endif
    std::sort(vec.begin(), vec.end(), cmp);
}

/* Shared SSOT team-parallel in-place N x N Cholesky (A = L L^T) solver in team scratch/device memory.
 * Operates on row-major flat array A[N * N] (lower triangle overwritten with L; strict upper triangle
 * used as scratch workspace for L^{-1} when cond_max > 0).
 * Certifies cond_2(L) = sqrt(cond_2(A)) <= ||L||_F * ||L^{-1}||_F < cond_max in parallel across the
 * team without allocating any extra N x N matrix. Set cond_max <= 0 to skip the Frobenius bound. */
template <int N, class TeamMemberT>
KOKKOS_INLINE_FUNCTION
static bool ml_solve_spd_cholesky_team(const TeamMemberT &team,
                                       double *A,
                                       const double *ATb,
                                       double *rot_scr,
                                       double *y_scr,
                                       double *coef_out,
                                       double cond_max)
{
    Kokkos::single(Kokkos::PerTeam(team), [&]() {
        rot_scr[0] = 0.0;      /* d_max */
        rot_scr[1] = 1.0e300;  /* d_min */
        rot_scr[2] = 1.0;      /* ok */
    });
    team.team_barrier();

    for(int k = 0; k < N; k++) {
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
            double s = A[k * N + k];
            for(int j = 0; j < k; j++) {
                const double lkj = A[k * N + j];
                s -= lkj * lkj;
            }
            if(!(s > 1.0e-30) || !isfinite(s)) {
                rot_scr[2] = 0.0;
            } else {
                const double lkk = sqrt(s);
                A[k * N + k] = lkk;
                if(lkk > rot_scr[0]) {rot_scr[0] = lkk;}
                if(lkk < rot_scr[1]) {rot_scr[1] = lkk;}
            }
        });
        team.team_barrier();
        if(rot_scr[2] < 0.5) {return false;}

        const double inv_lkk = 1.0 / A[k * N + k];
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, k + 1, N), [&](const int i) {
            double s = A[i * N + k];
            for(int j = 0; j < k; j++) {s -= A[i * N + j] * A[k * N + j];}
            A[i * N + k] = s * inv_lkk;
        });
        team.team_barrier();
    }

    if(!(rot_scr[0] > 1.0e-15 && rot_scr[1] > 0.0)) {return false;}

    if(cond_max > 0.0) {
        double norm_L2 = 0.0;
        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, N), [&](const int i, double &lsum) {
            double s = 0.0;
            for(int j = 0; j <= i; j++) {
                const double lij = A[i * N + j];
                s += lij * lij;
            }
            lsum += s;
        }, norm_L2);
        double norm_Linv2 = 0.0;
        /* Each column col of L^{-1} is independent; store off-diagonal entries (L^{-1})_{i,col}
         * for i > col in the strictly unused upper triangle A[col * N + i] (zero extra memory,
         * zero lower-triangle mutation, zero thread conflicts). */
        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, N), [&](const int col, double &lsum) {
            const double d_cc = 1.0 / A[col * N + col];
            double csum = d_cc * d_cc;
            for(int i = col + 1; i < N; i++) {
                double s = -A[i * N + col] * d_cc;
                for(int j = col + 1; j < i; j++) {s -= A[i * N + j] * A[col * N + j];}
                const double val = s / A[i * N + i];
                A[col * N + i] = val;
                csum += val * val;
            }
            lsum += csum;
        }, norm_Linv2);
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
            const double cond_upper = sqrt(norm_L2 * norm_Linv2);
            if(!isfinite(cond_upper) || cond_upper >= cond_max) {rot_scr[2] = 0.0;}
        });
        team.team_barrier();
        if(rot_scr[2] < 0.5) {return false;}
        team.team_barrier(); /* ensure all warps finish reading rot_scr[2] before triangular solve overwrites it */
    }

    Kokkos::single(Kokkos::PerTeam(team), [&]() {
        bool ok = true;
        for(int i = 0; i < N; i++) {
            double s = ATb[i];
            for(int j = 0; j < i; j++) {s -= A[i * N + j] * y_scr[j];}
            y_scr[i] = s / A[i * N + i];
        }
        for(int i = N - 1; i >= 0; i--) {
            double s = y_scr[i];
            for(int j = i + 1; j < N; j++) {s -= A[j * N + i] * coef_out[j];}
            coef_out[i] = s / A[i * N + i];
            if(!isfinite(coef_out[i])) {ok = false; break;}
        }
        rot_scr[2] = ok ? 1.0 : 0.0;
    });
    team.team_barrier();
    return (rot_scr[2] > 0.5);
}

/* Compact serial N x N Cholesky solver (used for tiny 4x4 auxiliary fits inside Kokkos::single). */
template <int N>
KOKKOS_INLINE_FUNCTION
static bool ml_solve_spd_cholesky_serial(const double *A_in, const double *b, double *x, double *L)
{
    for(int i = 0; i < N * N; i++) {L[i] = 0.0;}
    for(int i = 0; i < N; i++) {
        for(int j = 0; j <= i; j++) {
            double s = A_in[i * N + j];
            for(int k = 0; k < j; k++) {s -= L[i * N + k] * L[j * N + k];}
            if(i == j) {
                if(!(s > 1.0e-30) || !isfinite(s)) {return false;}
                L[i * N + j] = sqrt(s);
            } else {
                L[i * N + j] = s / L[j * N + j];
            }
        }
    }
    double y[N];
    for(int i = 0; i < N; i++) {
        double s = b[i];
        for(int k = 0; k < i; k++) {s -= L[i * N + k] * y[k];}
        y[i] = s / L[i * N + i];
    }
    for(int i = N - 1; i >= 0; i--) {
        double s = y[i];
        for(int k = i + 1; k < N; k++) {s -= L[k * N + i] * x[k];}
        x[i] = s / L[i * N + i];
    }
    return true;
}

#endif /* GIZMO_ML_SOLVERS_H */
