#include <mpi.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <Kokkos_Core.hpp> /* before the GIZMO headers, as in every GPU-compiled file: the device pass needs the backend's atomics (gpu_device_error_sentinel.h) */
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../system/gpu_particles_arena.h"
#include "../mesh/kernel.h"
#include "../mesh/neighbor_list.h"
#include "../mesh/gpu_neighbor_list.h"
#include "compute_finitevol_faces_functions.h"
#include "hydro_corridor.h"


#ifdef HYDRO_EXACT_FACE_CLOSURE

#ifndef HYDRO_FACE_CLOSURE_HOPS
#define HYDRO_FACE_CLOSURE_HOPS 8
#endif

struct fc_face_kernel {
    Vec3<double> dp;
    double r, wk_i, wk_j, dwk_i, dwk_j, h_i;
};

static inline double fc_particle_size(double V)
{
#if (NUMDIMS == 3)
    return cbrt(V) * All.cf_atime;
#elif (NUMDIMS == 2)
    return sqrt(V) * All.cf_atime;
#else
    return V * All.cf_atime;
#endif
}

#if (NUMDIMS >= 2)
static constexpr int FC_D  = NUMDIMS;
static constexpr int FC_D2 = FC_D * FC_D;

struct FcPhiEdgeD {
    int j;
    double w;
};

struct FcPhiEdgeF {
    int j;
    float w;
};

struct FcLamEdgeD {
    int j;
    double sa[FC_D];
};

struct FcLamEdgeF {
    int j;
    float sa[FC_D];
};

/* Type-agnostic flat-array ghost exchange via compact cell map p2c[0..NumPart-1]. */
static const int *g_fc_p2c = NULL;
static int        g_fc_npart = 0;
static void      *g_fc_flat_buf = NULL;
static size_t     g_fc_flat_bytes = 0;

static void fc_pack_flat(int idx, char *dst)
{
    if(idx >= 0 && idx < g_fc_npart) {
        const int c = g_fc_p2c[idx];
        if(c >= 0) {
            memcpy(dst, (const char *)g_fc_flat_buf + (size_t)c * g_fc_flat_bytes, g_fc_flat_bytes);
            return;
        }
    }
    memset(dst, 0, g_fc_flat_bytes);
}

static void fc_unpack_flat(int idx, const char *src)
{
    if(idx >= 0 && idx < g_fc_npart) {
        const int c = g_fc_p2c[idx];
        if(c >= 0) {
            memcpy((char *)g_fc_flat_buf + (size_t)c * g_fc_flat_bytes, src, g_fc_flat_bytes);
        }
    }
}

static bool fc_refresh_flat_ghosts_checked(const char *stage, const int *p2c, int npart, void *buf, size_t elem_bytes,
                                           unsigned long long pool_epoch0, unsigned long long ghost_epoch0)
{
    if(NTask <= 1 || elem_bytes == 0) return true;
    g_fc_p2c = p2c;
    g_fc_npart = npart;
    g_fc_flat_buf = buf;
    g_fc_flat_bytes = elem_bytes;
    struct ghost_compact_record rec = {
        elem_bytes, fc_pack_flat, fc_unpack_flat, NULL, NULL, NULL, NULL
    };
    gizmo_hydro_corridor_refresh_ghost_values_compact(stage, &rec);
    g_fc_p2c = NULL;
    g_fc_flat_buf = NULL;
    return (gizmo_hydro_corridor_pool_epoch() == pool_epoch0
            && ghost_provenance_epoch() == ghost_epoch0);
}

static bool fc_check_finite_flat(const std::vector<double> &buf, int n_rows, int stride)
{
    int loc_ok = 1;
    const size_t total = (size_t)n_rows * (size_t)stride;
    for(size_t m = 0; m < total; m++) {
        if(!isfinite(buf[m])) { loc_ok = 0; break; }
    }
    int glob_ok = loc_ok;
    if(NTask > 1) {
        MPI_Allreduce(&loc_ok, &glob_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    }
    return (glob_ok != 0);
}

/* Compact post-closure ghost payload syncing Phi, Lambda (if dual-moment), and FaceClosureError
 * into ghost CellP slots (104 B vs 952 B full P+CellP refresh). */
struct fc_post_payload {
    MyDouble phi[3];
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
    MyDouble lam[3][3];
#endif
    MyDouble err;
};

static void fc_pack_post(int idx, char *dst)
{
    struct fc_post_payload rec;
    for(int k = 0; k < 3; k++) rec.phi[k] = CellP[idx].FaceClosurePhi[k];
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
    for(int ka = 0; ka < 3; ka++)
        for(int kb = 0; kb < 3; kb++)
            rec.lam[ka][kb] = CellP[idx].FaceClosureLambda[ka][kb];
#endif
    rec.err = CellP[idx].FaceClosureError;
    memcpy(dst, &rec, sizeof(rec));
}

static void fc_unpack_post(int idx, const char *src)
{
    struct fc_post_payload rec;
    memcpy(&rec, src, sizeof(rec));
    for(int k = 0; k < 3; k++) CellP[idx].FaceClosurePhi[k] = rec.phi[k];
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
    for(int ka = 0; ka < 3; ka++)
        for(int kb = 0; kb < 3; kb++)
            CellP[idx].FaceClosureLambda[ka][kb] = rec.lam[ka][kb];
#endif
    CellP[idx].FaceClosureError = rec.err;
}

static const struct ghost_compact_record fc_rec_post = {
    sizeof(struct fc_post_payload), fc_pack_post, fc_unpack_post, NULL, NULL, NULL, NULL
};
#endif /* NUMDIMS >= 2 */

#ifdef HYDRO_DUAL_MOMENT_CLOSURE
#if (HYDRO_DUAL_MOMENT_CLOSURE + 0 == 0)
#undef HYDRO_DUAL_MOMENT_CLOSURE
#define HYDRO_DUAL_MOMENT_CLOSURE 1
#endif
#undef HYDRO_DUAL_MOMENT_LOCAL_ONLY
#if (HYDRO_DUAL_MOMENT_CLOSURE == 2)
#define HYDRO_DUAL_MOMENT_LOCAL_ONLY 1
#endif

static inline void fc_invert_sym3(const double M[6], double inv[6])
{
#if (NUMDIMS == 1)
    inv[0] = (M[0] > 0.0) ? (1.0 / M[0]) : 0.0;
    inv[1] = inv[2] = inv[3] = inv[4] = inv[5] = 0.0;
    return;
#elif (NUMDIMS == 2)
    const double det2 = M[0] * M[1] - M[3] * M[3];
    const double s2 = fabs(M[0]) + fabs(M[1]);
    if(s2 <= 0.0 || fabs(det2) <= 1e-24 * s2 * s2) {
        inv[0] = (M[0] > 0.0) ? (1.0 / M[0]) : 0.0;
        inv[1] = (M[1] > 0.0) ? (1.0 / M[1]) : 0.0;
        inv[2] = inv[3] = inv[4] = inv[5] = 0.0;
        return;
    }
    const double id2 = 1.0 / det2;
    inv[0] =  M[1] * id2;
    inv[1] =  M[0] * id2;
    inv[3] = -M[3] * id2;
    inv[2] = inv[4] = inv[5] = 0.0;
    return;
#else
    const double det = M[0] * (M[1] * M[2] - M[4] * M[4])
                     - M[3] * (M[3] * M[2] - M[4] * M[5])
                     + M[5] * (M[3] * M[4] - M[1] * M[5]);
    const double s3 = fabs(M[0]) + fabs(M[1]) + fabs(M[2]);
    if(s3 <= 0.0 || fabs(det) <= 1e-24 * s3 * s3 * s3) {
        inv[0] = (M[0] > 0.0) ? (1.0 / M[0]) : 0.0;
        inv[1] = (M[1] > 0.0) ? (1.0 / M[1]) : 0.0;
        inv[2] = (M[2] > 0.0) ? (1.0 / M[2]) : 0.0;
        inv[3] = inv[4] = inv[5] = 0.0;
        return;
    }
    const double id = 1.0 / det;
    inv[0] = (M[1] * M[2] - M[4] * M[4]) * id;
    inv[1] = (M[0] * M[2] - M[5] * M[5]) * id;
    inv[2] = (M[0] * M[1] - M[3] * M[3]) * id;
    inv[3] = (M[4] * M[5] - M[3] * M[2]) * id;
    inv[4] = (M[3] * M[5] - M[0] * M[4]) * id;
    inv[5] = (M[3] * M[4] - M[1] * M[5]) * id;
#endif
}

static inline void fc_sym_matvec(const double S[6], const double v[3], double out[3])
{
#if (NUMDIMS == 2)
    out[0] = S[0] * v[0] + S[3] * v[1];
    out[1] = S[3] * v[0] + S[1] * v[1];
    out[2] = 0.0;
#else
    out[0] = S[0] * v[0] + S[3] * v[1] + S[5] * v[2];
    out[1] = S[3] * v[0] + S[1] * v[1] + S[4] * v[2];
    out[2] = S[5] * v[0] + S[4] * v[1] + S[2] * v[2];
#endif
}

#if (NUMDIMS >= 2)
/* Helper: Phi Laplacian SpMV (double or float) on compacted flat arrays, returning <x, Ax>. */
template <typename EdgeT, typename VecT>
static double fc_phi_spmv_dot(int n_rows, const int64_t *c_off, const EdgeT *edges,
                              const VecT *p, double *Ap)
{
    double dot_loc = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:dot_loc) schedule(static)
#endif
    for(int aa = 0; aa < n_rows; aa++) {
        const VecT *pi = &p[(size_t)aa * FC_D];
        const VecT px = pi[0], py = pi[1];
#if (NUMDIMS == 3)
        const VecT pz = pi[2];
#endif
        VecT ax = (VecT)0, ay = (VecT)0;
#if (NUMDIMS == 3)
        VecT az = (VecT)0;
#endif
        const int64_t e0 = c_off[aa], e1 = c_off[aa + 1];
        for(int64_t ee = e0; ee < e1; ee++) {
            const EdgeT &ed = edges[ee];
            const VecT w = ed.w;
            const VecT *pj = &p[(size_t)ed.j * FC_D];
            ax += w * (px - pj[0]);
            ay += w * (py - pj[1]);
#if (NUMDIMS == 3)
            az += w * (pz - pj[2]);
#endif
        }
        Ap[(size_t)aa * FC_D + 0] = (double)ax;
        Ap[(size_t)aa * FC_D + 1] = (double)ay;
#if (NUMDIMS == 3)
        Ap[(size_t)aa * FC_D + 2] = (double)az;
        dot_loc += (double)px * (double)ax + (double)py * (double)ay + (double)pz * (double)az;
#else
        dot_loc += (double)px * (double)ax + (double)py * (double)ay;
#endif
    }
    return dot_loc;
}

/* Helper: Lambda operator SpMV (double or float) on compacted pre-scaled sA = sqrt(r2)*A edges.
 * Accumulates pAp_loc[kb] = <p[:,kb], Ap[:,kb]> (and optionally rz_loc[kb] = <r[:,kb], p[:,kb]>). */
template <typename EdgeT, typename VecT>
static void fc_lam_spmv_dot(int n_rows, const int64_t *c_off, const EdgeT *edges,
                            const VecT *p, double *Ap, const int active_cols[3],
                            double pAp_loc[3], const double *r_for_rz, double *rz_loc)
{
    double d0 = 0.0, d1 = 0.0, d2 = 0.0;
    double r0 = 0.0, r1 = 0.0, r2 = 0.0;
    const bool act0 = (active_cols[0] != 0);
    const bool act1 = (active_cols[1] != 0);
#if (NUMDIMS == 3)
    const bool act2 = (active_cols[2] != 0);
#endif
#ifdef _OPENMP
#pragma omp parallel for reduction(+:d0,d1,d2,r0,r1,r2) schedule(static)
#endif
    for(int aa = 0; aa < n_rows; aa++) {
        const VecT *pi = &p[(size_t)aa * FC_D2];
        const int64_t e0 = c_off[aa], e1 = c_off[aa + 1];
#if (NUMDIMS == 2)
        const VecT p00 = pi[0], p01 = pi[1], p10 = pi[2], p11 = pi[3];
        VecT a00 = (VecT)0, a01 = (VecT)0, a10 = (VecT)0, a11 = (VecT)0;
        if(act0 && act1) {
            for(int64_t ee = e0; ee < e1; ee++) {
                const EdgeT &ed = edges[ee];
                const VecT sx = ed.sa[0], sy = ed.sa[1];
                const VecT *pj = &p[(size_t)ed.j * 4];
                const VecT c0 = (p00 - pj[0]) * sx + (p10 - pj[2]) * sy;
                const VecT c1 = (p01 - pj[1]) * sx + (p11 - pj[3]) * sy;
                a00 += sx * c0; a10 += sy * c0;
                a01 += sx * c1; a11 += sy * c1;
            }
        } else if(act0) {
            for(int64_t ee = e0; ee < e1; ee++) {
                const EdgeT &ed = edges[ee];
                const VecT sx = ed.sa[0], sy = ed.sa[1];
                const VecT *pj = &p[(size_t)ed.j * 4];
                const VecT c0 = (p00 - pj[0]) * sx + (p10 - pj[2]) * sy;
                a00 += sx * c0; a10 += sy * c0;
            }
        } else if(act1) {
            for(int64_t ee = e0; ee < e1; ee++) {
                const EdgeT &ed = edges[ee];
                const VecT sx = ed.sa[0], sy = ed.sa[1];
                const VecT *pj = &p[(size_t)ed.j * 4];
                const VecT c1 = (p01 - pj[1]) * sx + (p11 - pj[3]) * sy;
                a01 += sx * c1; a11 += sy * c1;
            }
        }
        double *ap_i = &Ap[(size_t)aa * 4];
        if(act0) {
            ap_i[0] = (double)a00; ap_i[2] = (double)a10;
            d0 += (double)p00 * (double)a00 + (double)p10 * (double)a10;
            if(r_for_rz) {
                const double *ri = &r_for_rz[(size_t)aa * 4];
                r0 += ri[0] * (double)p00 + ri[2] * (double)p10;
            }
        }
        if(act1) {
            ap_i[1] = (double)a01; ap_i[3] = (double)a11;
            d1 += (double)p01 * (double)a01 + (double)p11 * (double)a11;
            if(r_for_rz) {
                const double *ri = &r_for_rz[(size_t)aa * 4];
                r1 += ri[1] * (double)p01 + ri[3] * (double)p11;
            }
        }
#else
        const VecT p00 = pi[0], p01 = pi[1], p02 = pi[2];
        const VecT p10 = pi[3], p11 = pi[4], p12 = pi[5];
        const VecT p20 = pi[6], p21 = pi[7], p22 = pi[8];
        VecT a00 = (VecT)0, a01 = (VecT)0, a02 = (VecT)0;
        VecT a10 = (VecT)0, a11 = (VecT)0, a12 = (VecT)0;
        VecT a20 = (VecT)0, a21 = (VecT)0, a22 = (VecT)0;
        if(act0 && act1 && act2) {
            for(int64_t ee = e0; ee < e1; ee++) {
                const EdgeT &ed = edges[ee];
                const VecT sx = ed.sa[0], sy = ed.sa[1], sz = ed.sa[2];
                const VecT *pj = &p[(size_t)ed.j * 9];
                const VecT c0 = (p00 - pj[0]) * sx + (p10 - pj[3]) * sy + (p20 - pj[6]) * sz;
                const VecT c1 = (p01 - pj[1]) * sx + (p11 - pj[4]) * sy + (p21 - pj[7]) * sz;
                const VecT c2 = (p02 - pj[2]) * sx + (p12 - pj[5]) * sy + (p22 - pj[8]) * sz;
                a00 += sx * c0; a10 += sy * c0; a20 += sz * c0;
                a01 += sx * c1; a11 += sy * c1; a21 += sz * c1;
                a02 += sx * c2; a12 += sy * c2; a22 += sz * c2;
            }
        } else {
            for(int64_t ee = e0; ee < e1; ee++) {
                const EdgeT &ed = edges[ee];
                const VecT sx = ed.sa[0], sy = ed.sa[1], sz = ed.sa[2];
                const VecT *pj = &p[(size_t)ed.j * 9];
                if(act0) {
                    const VecT c0 = (p00 - pj[0]) * sx + (p10 - pj[3]) * sy + (p20 - pj[6]) * sz;
                    a00 += sx * c0; a10 += sy * c0; a20 += sz * c0;
                }
                if(act1) {
                    const VecT c1 = (p01 - pj[1]) * sx + (p11 - pj[4]) * sy + (p21 - pj[7]) * sz;
                    a01 += sx * c1; a11 += sy * c1; a21 += sz * c1;
                }
                if(act2) {
                    const VecT c2 = (p02 - pj[2]) * sx + (p12 - pj[5]) * sy + (p22 - pj[8]) * sz;
                    a02 += sx * c2; a12 += sy * c2; a22 += sz * c2;
                }
            }
        }
        double *ap_i = &Ap[(size_t)aa * 9];
        if(act0) {
            ap_i[0] = (double)a00; ap_i[3] = (double)a10; ap_i[6] = (double)a20;
            d0 += (double)p00 * (double)a00 + (double)p10 * (double)a10 + (double)p20 * (double)a20;
            if(r_for_rz) {
                const double *ri = &r_for_rz[(size_t)aa * 9];
                r0 += ri[0] * (double)p00 + ri[3] * (double)p10 + ri[6] * (double)p20;
            }
        }
        if(act1) {
            ap_i[1] = (double)a01; ap_i[4] = (double)a11; ap_i[7] = (double)a21;
            d1 += (double)p01 * (double)a01 + (double)p11 * (double)a11 + (double)p21 * (double)a21;
            if(r_for_rz) {
                const double *ri = &r_for_rz[(size_t)aa * 9];
                r1 += ri[1] * (double)p01 + ri[4] * (double)p11 + ri[7] * (double)p21;
            }
        }
        if(act2) {
            ap_i[2] = (double)a02; ap_i[5] = (double)a12; ap_i[8] = (double)a22;
            d2 += (double)p02 * (double)a02 + (double)p12 * (double)a12 + (double)p22 * (double)a22;
            if(r_for_rz) {
                const double *ri = &r_for_rz[(size_t)aa * 9];
                r2 += ri[2] * (double)p02 + ri[5] * (double)p12 + ri[8] * (double)p22;
            }
        }
#endif
    }
    pAp_loc[0] = d0; pAp_loc[1] = d1; pAp_loc[2] = d2;
    if(rz_loc) { rz_loc[0] = r0; rz_loc[1] = r1; rz_loc[2] = r2; }
}
#endif /* NUMDIMS >= 2 */
#endif /* HYDRO_DUAL_MOMENT_CLOSURE */

void face_closure_projection_calc(void)
{
#ifdef HYDRO_FACE_CLOSURE_PROFILE
    const double t_fc_start = MPI_Wtime();
    double t_pre_ghost = 0.0, t_edge_build = 0.0, t_phi_solve = 0.0, t_phi_ghost = 0.0, t_phi_allred = 0.0;
    double t_G_guard = 0.0, t_lam_setup = 0.0, t_lam_setup_ghost = 0.0;
    double t_lam_solve = 0.0, t_lam_ghost = 0.0, t_lam_allred = 0.0;
    double t_diag = 0.0, t_arena = 0.0;
    int prof_it_phi = 0, prof_it_lam = 0, prof_lam_cold = 0;
    double prof_phi_warm_ratio = 0.0, prof_phi_rel_res = 0.0;
    double prof_lam_warm_ratio = 0.0, prof_lam_rel_res = 0.0;
    static long long cum_steps = 0, cum_it_phi = 0, cum_it_lam = 0, cum_lam_cold = 0, cum_warm_steps = 0;
    static double cum_t[14] = {0.0};
    static double cum_phi_warm_sum = 0.0, cum_lam_warm_sum = 0.0;
    if(cum_steps == 0 && ThisTask == 0) {
        int n_omp = 1;
#ifdef _OPENMP
        n_omp = omp_get_max_threads();
#endif
        int is_gpu = 0;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
        is_gpu = 1;
#endif
        printf("FACE_CLOSURE_PROF_CFG NTask=%d OMP_THREADS=%d GPU=%d NUMDIMS=%d sizeof_P=%zu sizeof_CellP=%zu\n",
               NTask, n_omp, is_gpu, (int)NUMDIMS, sizeof(P[0]), sizeof(CellP[0]));
        fflush(stdout);
    }
#endif

#if (NUMDIMS == 1)
    /* In 1D, exact Voronoi face areas are identically A_ij = +/- 1 between adjacent neighbors
     * (and non-nearest kernel neighbors would reverse sign A_ij . dp_ij > 0 under unbounded
     * Laplacian projection across 10^3 density jumps!). Zero closure potentials cleanly in 1D. */
    for(int i = 0; i < NumPart; i++) {
        if(P[i].Type == 0) {
            CellP[i].FaceClosurePhi[0] = CellP[i].FaceClosurePhi[1] = CellP[i].FaceClosurePhi[2] = 0.0;
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
            for(int ka = 0; ka < 3; ka++)
                for(int kb = 0; kb < 3; kb++) {
                    CellP[i].FaceClosureG[ka][kb] = (ka == kb) ? 1.0 : 0.0;
                    CellP[i].FaceClosureLambda[ka][kb] = 0.0;
                }
#endif
        }
    }
    gpu_particles_arena_refresh_from_host(NumPart, P, CellP, "face_closure_projection_1d");
    return;
#else /* NUMDIMS >= 2 */

    /* Revalidate corridor ghost pool (0 MPI calls when live; gradients_loop only wrote Gradients,
     * leaving Pos/Mass/KernelRadius/Density/NV_T/ConditionNumber/Phi/Lambda current). */
    gizmo_hydro_corridor_revalidate_ghost_pool("pre_face_closure");

    int n_eligible = 0;
    for(int i = 0; i < N_gas; i++) {
        if(P[i].Type == 0 && P[i].Mass > 0 && CellP[i].Density > 0) { n_eligible++; }
    }

#ifdef HYDRO_DUAL_MOMENT_CLOSURE
    /* Snapshot previous step's owned potentials by gas index once before the pinned-epoch
     * retry loop so a mid-solve corridor rebuild can cleanly restore and retry. */
    std::vector<double> warm_phi_init((size_t)3 * (size_t)DMAX(N_gas, 1), 0.0);
    std::vector<double> warm_lam_init((size_t)9 * (size_t)DMAX(N_gas, 1), 0.0);
    for(int i = 0; i < N_gas; i++) {
        if(P[i].Type == 0) {
            for(int k = 0; k < 3; k++) {
                const double pv = CellP[i].FaceClosurePhi[k];
                warm_phi_init[3 * i + k] = isfinite(pv) ? pv : 0.0;
            }
            for(int ka = 0; ka < 3; ka++)
                for(int kb = 0; kb < 3; kb++) {
                    const double lv = CellP[i].FaceClosureLambda[ka][kb];
                    warm_lam_init[9 * i + 3 * ka + kb] = isfinite(lv) ? lv : 0.0;
                }
        }
    }
#endif

    /* Compile-time feature switches (no environment variables):
     * Default to full double-precision SpMV & ghost exchange to preserve strict unit-invariance
     * (avoiding fp32 overflow/underflow in sa ~ L^3 under CGS/cosmological units), save peak
     * memory, and eliminate fp32 residual noise on smooth ambient backgrounds.
     * Opt into mixed single-precision SpMV/ghosts via HYDRO_FACE_CLOSURE_MIXED_SPMV (with true
     * double-precision residual verification before freezing any column or stopping). */
#ifdef HYDRO_FACE_CLOSURE_MIXED_SPMV
    constexpr int use_mixed_prec = 1;
#else
    constexpr int use_mixed_prec = 0;
#endif
#ifdef HYDRO_FACE_CLOSURE_1ALLREDUCE
    constexpr int use_1red = 1;
#else
    constexpr int use_1red = 0;
#endif

    /* When an exact closure solve does not reach its tolerance. The iteration cap that follows from the problem size is what a
     * well-conditioned mesh needs; behind a strong shock (paired cells, large mass and volume contrasts, cells just merged or
     * split) the systems are stiffer and the same tolerance takes longer. So that cap is a soft one: the solve may run up to
     * FC_CG_HARD_CAP_FAC times as long, and costs nothing extra on the steps that do not need it. If it still has not converged
     * there, a finite iterate whose squared residual is within FC_CG_ACCEPT_FAC of the tolerance is used, with a warning (the
     * closure is then slightly less exact on that step, as on every step of the bounded-cap mode HYDRO_FACE_CLOSURE_FAST_CAP).
     * Only a non-finite iterate, a breakdown, or a residual beyond that stops the run. */
    constexpr int    FC_CG_HARD_CAP_FAC = 4;
    constexpr double FC_CG_ACCEPT_FAC   = 100.0;

    /* Pin corridor CSR and ghost-pool epoch across the entire solve: if any mid-solve ghost
     * refresh falls closed to a full rebuild + republish, abort the attempt immediately without
     * touching stale CSR/p2c arrays, restore saved warm potentials, and retry once. */
    for(int attempt = 0; attempt < 2; attempt++) {
    if(attempt > 0) {
        gizmo_hydro_corridor_refresh_ghost_values("pre_face_closure_retry");
    }
    const unsigned long long pool_epoch0  = gizmo_hydro_corridor_pool_epoch();
    const unsigned long long ghost_epoch0 = ghost_provenance_epoch();
    bool need_retry = false;

    const int *rows = NULL;
    int n_rows = 0;
    const int64_t *offsets = NULL;
    const int *neighbors = NULL;
    const gpu_neighbor_list_t *corridor_dev = NULL;
    int reuse = (gizmo_hydro_corridor_csr_arrays(&rows, &n_rows, &offsets, &neighbors, &corridor_dev) && n_rows == n_eligible) ? 1 : 0;
    int reuse_all = 0;
    MPI_Allreduce(&reuse, &reuse_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

    neighbor_list_t private_list = {NULL, NULL, 0, 0};
    gpu_neighbor_list_t private_dev = {NULL, NULL, NULL, 0, 0};
    std::vector<int> private_rows;
    if(!reuse_all) {
        private_rows.reserve((size_t)DMAX(n_eligible, 1));
        for(int i = 0; i < N_gas; i++) {
            if(P[i].Type == 0 && P[i].Mass > 0 && CellP[i].Density > 0) { private_rows.push_back(i); }
        }
        n_rows = (int)private_rows.size();
        rows = private_rows.data();
        gpu_build_symmetric_neighbor_list(P, NumPart, private_rows.data(), n_rows, &private_list, 1.0, 0, &private_dev);
        offsets = private_list.offsets;
        neighbors = private_list.neighbors;
    }
#ifdef HYDRO_FACE_CLOSURE_PROFILE
    const double t_after_pre = MPI_Wtime();
    t_pre_ghost = t_after_pre - t_fc_start;
#endif

    const int64_t n_cand = (n_rows > 0 && offsets != NULL) ? offsets[n_rows] : 0;
    const size_t cand_sz = (size_t)DMAX(n_cand, (int64_t)1);
    const size_t row_sz  = (size_t)DMAX(n_rows, 1);
    /* Persistent host workspace buffers avoid per-step mmap/munmap page-fault zeroing. */
    static std::vector<double> raw_w;
    if(raw_w.size() < cand_sz) raw_w.resize(cand_sz);
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
    static std::vector<double> raw_A, raw_dp, raw_r2;
    if(raw_A.size()  < (size_t)FC_D * cand_sz) raw_A.resize((size_t)FC_D * cand_sz);
    if(raw_dp.size() < (size_t)FC_D * cand_sz) raw_dp.resize((size_t)FC_D * cand_sz);
    if(raw_r2.size() < cand_sz)                raw_r2.resize(cand_sz);
#endif
    static std::vector<double> c_R0, c_D, c_V;
    if(c_R0.size() < (size_t)FC_D * row_sz) c_R0.resize((size_t)FC_D * row_sz);
    if(c_D.size()  < row_sz)                c_D.resize(row_sz);
    if(c_V.size()  < row_sz)                c_V.resize(row_sz);
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
    static std::vector<double> c_warm_phi, c_warm_lam;
    if(c_warm_phi.size() < (size_t)FC_D  * row_sz) c_warm_phi.resize((size_t)FC_D  * row_sz);
    if(c_warm_lam.size() < (size_t)FC_D2 * row_sz) c_warm_lam.resize((size_t)FC_D2 * row_sz);
#endif
    static std::vector<int64_t> c_off;
    c_off.resize((size_t)n_rows + 1);
    c_off[0] = 0;

    /* Populate flat warm-start arrays from the pre-attempt snapshot before resetting CellP. */
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int aa = 0; aa < n_rows; aa++) {
        const int i = rows[aa];
        for(int k = 0; k < FC_D; k++) {
            c_warm_phi[(size_t)aa * FC_D + k] = warm_phi_init[3 * i + k];
        }
        for(int ka = 0; ka < FC_D; ka++)
            for(int kb = 0; kb < FC_D; kb++) {
                c_warm_lam[(size_t)aa * FC_D2 + ka * FC_D + kb] = warm_lam_init[9 * i + 3 * ka + kb];
            }
    }
#endif

    /* Edge build: compute raw meshless faces and count valid (w > 0) edges per row. */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
    for(int aa = 0; aa < n_rows; aa++) {
        const int i = rows[aa];
        if(P[i].Type != 0 || P[i].Mass <= 0 || CellP[i].Density <= 0) {
            c_V[aa] = 0.0; c_D[aa] = 0.0; c_off[aa + 1] = 0;
            for(int k = 0; k < FC_D; k++) c_R0[(size_t)aa * FC_D + k] = 0.0;
            for(int64_t nn = offsets[aa]; nn < offsets[aa + 1]; nn++) raw_w[nn] = 0.0;
            continue;
        }
        const double V_i = P[i].Mass / CellP[i].Density;
        c_V[aa] = V_i;
        const double psize_i = fc_particle_size(V_i);
        const double h_i = P[i].KernelRadius;
        const double cnumcrit2 = ((double)CONDITION_NUMBER_DANGER) * ((double)CONDITION_NUMBER_DANGER)
                                 - CellP[i].ConditionNumber * CellP[i].ConditionNumber;
        double hinv_i = 0, hinv3_i = 0, hinv4_i = 0;
        kernel_hinv(h_i, &hinv_i, &hinv3_i, &hinv4_i);

        double r_sum[FC_D] = {0.0};
        double diag = 0.0;
        int64_t n_valid_row = 0;
        for(int64_t nn = offsets[aa]; nn < offsets[aa + 1]; nn++) {
            raw_w[nn] = 0.0;
            const int j = neighbors[nn];
            if(j == i || P[j].Type != 0 || P[j].Mass <= 0 || CellP[j].Density <= 0) continue;
            struct fc_face_kernel kernel;
            kernel.dp = P[i].Pos - P[j].Pos;
            nearest_xyz(kernel.dp);
            const double r2 = kernel.dp.norm_sq();
            const double h_j = P[j].KernelRadius;
            if(r2 <= 0.0 || (r2 >= h_i * h_i && r2 >= h_j * h_j)) continue;
            kernel.r = sqrt(r2);
            kernel.h_i = h_i;
            if(kernel.r < h_i) {
                kernel_main(kernel.r * hinv_i, hinv3_i, hinv4_i, &kernel.wk_i, &kernel.dwk_i, 0);
            } else {
                kernel.wk_i = kernel.dwk_i = 0.0;
            }
            if(kernel.r < h_j) {
                double hinv_j, hinv3_j, hinv4_j;
                kernel_hinv(h_j, &hinv_j, &hinv3_j, &hinv4_j);
                kernel_main(kernel.r * hinv_j, hinv3_j, hinv4_j, &kernel.wk_j, &kernel.dwk_j, 0);
            } else {
                kernel.wk_j = kernel.dwk_j = 0.0;
            }

            const double V_j = P[j].Mass / CellP[j].Density;
            const double psize_j = fc_particle_size(V_j);
            Vec3<double> A_vec;
            double A_norm = 0.0, vi_corr = 1.0, vj_corr = 1.0;
            compute_finitevol_faces(CellP[i], CellP[j], kernel, 1.0 / kernel.r, r2, V_i, V_j,
                                    psize_i, psize_j, cnumcrit2,
                                    A_vec, A_norm, vi_corr, vj_corr);
            if(A_norm <= 0.0 || !isfinite(A_norm)) continue;
            raw_w[nn] = A_norm;
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
            for(int k = 0; k < FC_D; k++) {
                raw_A[(size_t)nn * FC_D + k] = A_vec[k];
                raw_dp[(size_t)nn * FC_D + k] = kernel.dp[k];
            }
            raw_r2[nn] = r2;
#endif
            for(int k = 0; k < FC_D; k++) r_sum[k] += A_vec[k];
            diag += A_norm;
            n_valid_row++;
        }
        for(int k = 0; k < FC_D; k++) c_R0[(size_t)aa * FC_D + k] = r_sum[k];
        c_D[aa] = diag;
        c_off[aa + 1] = n_valid_row;
    }

    /* Prefix sum compacted CSR offsets and assign dense compact IDs [0..n_compact-1]:
     *   rows[aa] -> aa (0..n_rows-1)
     *   referenced ghosts -> n_rows..n_compact-1 */
    for(int aa = 0; aa < n_rows; aa++) c_off[aa + 1] += c_off[aa];
    const int64_t n_edges = c_off[n_rows];

    static std::vector<int> p2c;
    const size_t npart_sz = (size_t)DMAX(NumPart, 1);
    if(p2c.size() < npart_sz) p2c.resize(npart_sz);
    std::fill(p2c.begin(), p2c.begin() + npart_sz, -1);
    for(int aa = 0; aa < n_rows; aa++) p2c[rows[aa]] = aa;
    int n_compact = n_rows;
    for(int aa = 0; aa < n_rows; aa++) {
        for(int64_t nn = offsets[aa]; nn < offsets[aa + 1]; nn++) {
            if(raw_w[nn] <= 0.0) continue;
            const int j = neighbors[nn];
            if(p2c[j] < 0) p2c[j] = n_compact++;
        }
    }

    const size_t edge_sz = (size_t)DMAX(n_edges, (int64_t)1);
    static std::vector<FcPhiEdgeD> c_phi_d;
    if(c_phi_d.size() < edge_sz) c_phi_d.resize(edge_sz);
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
    static std::vector<double> c_A, c_dp, c_r2;
    if(c_A.size()  < (size_t)FC_D * edge_sz) c_A.resize((size_t)FC_D * edge_sz);
    if(c_dp.size() < (size_t)FC_D * edge_sz) c_dp.resize((size_t)FC_D * edge_sz);
    if(c_r2.size() < edge_sz)                c_r2.resize(edge_sz);
#endif

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int aa = 0; aa < n_rows; aa++) {
        int64_t dst = c_off[aa];
        for(int64_t nn = offsets[aa]; nn < offsets[aa + 1]; nn++) {
            const double w = raw_w[nn];
            if(w <= 0.0) continue;
            c_phi_d[dst].j = p2c[neighbors[nn]];
            c_phi_d[dst].w = w;
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
            for(int k = 0; k < FC_D; k++) {
                c_A[(size_t)dst * FC_D + k]  = raw_A[(size_t)nn * FC_D + k];
                c_dp[(size_t)dst * FC_D + k] = raw_dp[(size_t)nn * FC_D + k];
            }
            c_r2[dst] = raw_r2[nn];
#endif
            dst++;
        }
    }

    /* Nothing reads the private list once its edges are compacted: free it here rather than after the
     * solve. It sits on the mymalloc stack above the corridor's own list, so a corridor rebuild during
     * the solve (a ghost refresh that falls closed to the full path frees and reallocates that list)
     * would otherwise stop in myfree's ordering check before the pinned-epoch retry below could run. */
    if(!reuse_all) {
        gpu_ngb_list_free(&private_dev);
        free_neighbor_list(&private_list);
        offsets = NULL;
        neighbors = NULL;
    }

#ifdef HYDRO_FACE_CLOSURE_PROFILE
    const double t_after_edge = MPI_Wtime();
    t_edge_build = t_after_edge - t_after_pre;
#endif

    /* Flat Phi working vectors (persistent static storage avoids per-step mmap/page faults). */
    const size_t comp_sz = (size_t)DMAX(n_compact, 1);
    static std::vector<double> phi_p;
    if(phi_p.size() < comp_sz * FC_D) phi_p.resize(comp_sz * FC_D);
    if(n_compact > n_rows) std::fill(phi_p.begin() + (size_t)n_rows * FC_D, phi_p.begin() + (size_t)n_compact * FC_D, 0.0);
    double max_before = 0.0, max_after = 0.0, max_m1_after = 0.0;
    double sum_m1_sq = 0.0;
    long long n_m1_cells = 0;

#ifdef HYDRO_DUAL_MOMENT_CLOSURE
    const char *fc_mode_label = "exact_cg";
#ifdef HYDRO_DUAL_MOMENT_LOCAL_ONLY
    if(All.NumCurrentTiStep > 2) { fc_mode_label = "approx_jacobi"; }
#elif defined(HYDRO_FACE_CLOSURE_FAST_CAP)
    if(All.NumCurrentTiStep > 2) { fc_mode_label = "approx_fast_cap"; }
#endif
    /* =========================================================================
     * STEP 1: Preconditioned Conjugate Gradient Hodge projection for 0th-order
     *         face closure: L * phi = R0 (default squared-norm tol 1e-9,
     *         relative residual <= 3.2e-5; or approximate fixed-sweep damped
     *         Jacobi under =2 after startup steps).
     * ========================================================================= */
    {
        static std::vector<double> phi_x;
        if(phi_x.size() < row_sz * FC_D) phi_x.resize(row_sz * FC_D);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for(int aa = 0; aa < n_rows; aa++) {
            for(int k = 0; k < FC_D; k++) {
                const size_t m = (size_t)aa * FC_D + k;
                const double v = c_warm_phi[m];
                phi_x[m] = v;
                phi_p[m] = v;
            }
        }
#ifdef HYDRO_DUAL_MOMENT_LOCAL_ONLY
        if(All.NumCurrentTiStep > 2) {
            /* Approximate fixed-sweep damped Jacobi (not driven to a residual tolerance). */
            const int n_hops0 = (HYDRO_FACE_CLOSURE_HOPS);
            const double omega0 = 0.72;
            for(int hop = 0; hop < n_hops0; hop++) {
                if(!fc_refresh_flat_ghosts_checked("fc_loc0_hop", p2c.data(), NumPart, phi_p.data(), FC_D * sizeof(double), pool_epoch0, ghost_epoch0)) {
                    need_retry = true; break;
                }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for(int aa = 0; aa < n_rows; aa++) {
                    const double dg = c_D[aa];
                    if(!(dg > 0.0)) continue;
                    const double *pi = &phi_p[(size_t)aa * FC_D];
                    double r_loc[FC_D];
                    for(int k = 0; k < FC_D; k++) r_loc[k] = c_R0[(size_t)aa * FC_D + k];
                    for(int64_t ee = c_off[aa]; ee < c_off[aa + 1]; ee++) {
                        const FcPhiEdgeD &ed = c_phi_d[ee];
                        const double *pj = &phi_p[(size_t)ed.j * FC_D];
                        for(int k = 0; k < FC_D; k++) r_loc[k] -= ed.w * (pi[k] - pj[k]);
                    }
                    const double inv_d = omega0 / dg;
                    for(int k = 0; k < FC_D; k++) phi_x[(size_t)aa * FC_D + k] = pi[k] + inv_d * r_loc[k];
                }
                if(!fc_check_finite_flat(phi_x, n_rows, FC_D)) {
                    if(ThisTask == 0) {
                        printf("FACE_CLOSURE ERROR: non-finite Phi in approximate Jacobi step=%d hop=%d\n",
                               (int)All.NumCurrentTiStep, hop);
                        fflush(stdout);
                    }
                    endrun(90002903);
                }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for(int aa = 0; aa < n_rows; aa++) {
                    for(int k = 0; k < FC_D; k++) phi_p[(size_t)aa * FC_D + k] = phi_x[(size_t)aa * FC_D + k];
                }
            }
        } else
#endif
        {
            if(NTask > 1) {
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                const double tg0 = MPI_Wtime();
#endif
                if(!fc_refresh_flat_ghosts_checked("fc_cg0_warm", p2c.data(), NumPart, phi_p.data(), FC_D * sizeof(double), pool_epoch0, ghost_epoch0)) {
                    need_retry = true;
                }
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                t_phi_ghost += MPI_Wtime() - tg0;
#endif
            }
            if(!need_retry) {
            static std::vector<double> phi_r, phi_z, phi_Ap;
            if(phi_r.size()  < row_sz * FC_D) phi_r.resize(row_sz * FC_D);
            if(phi_z.size()  < row_sz * FC_D) phi_z.resize(row_sz * FC_D);
            if(phi_Ap.size() < row_sz * FC_D) phi_Ap.resize(row_sz * FC_D);

            /* Initial warm-start residual in double precision (also computes cold norm r0_norm2 and warm rz). */
            double norms0_loc[2] = {0.0, 0.0}, norms0_glob[2] = {0.0, 0.0};
#ifdef _OPENMP
#pragma omp parallel for reduction(+:norms0_loc[:2]) schedule(static)
#endif
            for(int aa = 0; aa < n_rows; aa++) {
                const double dg = c_D[aa];
                if(!(dg > 0.0)) {
                    for(int k = 0; k < FC_D; k++) {
                        const size_t m = (size_t)aa * FC_D + k;
                        phi_r[m] = 0.0; phi_z[m] = 0.0;
                    }
                    continue;
                }
                const double inv_dg = 1.0 / dg;
                const double *pi = &phi_p[(size_t)aa * FC_D];
                double ax[FC_D] = {0.0};
                for(int64_t ee = c_off[aa]; ee < c_off[aa + 1]; ee++) {
                    const FcPhiEdgeD &ed = c_phi_d[ee];
                    const double *pj = &phi_p[(size_t)ed.j * FC_D];
                    for(int k = 0; k < FC_D; k++) ax[k] += ed.w * (pi[k] - pj[k]);
                }
                for(int k = 0; k < FC_D; k++) {
                    const size_t m = (size_t)aa * FC_D + k;
                    const double r0v = c_R0[m];
                    norms0_loc[0] += (r0v * r0v) * inv_dg;
                    const double rv = r0v - ax[k];
                    phi_r[m] = rv;
                    const double zv = rv * inv_dg;
                    phi_z[m] = zv;
                    norms0_loc[1] += rv * zv;
                }
            }
#ifdef HYDRO_FACE_CLOSURE_PROFILE
            const double ta0 = MPI_Wtime();
#endif
            MPI_Allreduce(norms0_loc, norms0_glob, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#ifdef HYDRO_FACE_CLOSURE_PROFILE
            t_phi_allred += MPI_Wtime() - ta0;
#endif
            const double r0_norm2_glob = norms0_glob[0];
            double rz_glob = norms0_glob[1];
#ifdef HYDRO_FACE_CLOSURE_PROFILE
            prof_phi_warm_ratio = (r0_norm2_glob > 0.0) ? (rz_glob / r0_norm2_glob) : 0.0;
#endif

#ifdef HYDRO_FACE_CLOSURE_FAST_CAP
            const bool cg0_exact_required = (All.NumCurrentTiStep <= 2);
            const int cap0_scale = IMAX(18, (int)((HYDRO_FACE_CLOSURE_FAST_CAP) * 2 / 3));
            const int max_cg0_soft = cg0_exact_required ? IMAX(200, 4 * cap0_scale) : cap0_scale;
            const int max_cg0 = cg0_exact_required ? FC_CG_HARD_CAP_FAC * max_cg0_soft : max_cg0_soft;
#ifdef HYDRO_FACE_CLOSURE_PHI_TOL
            const double cg0_tol_rel = (double)(HYDRO_FACE_CLOSURE_PHI_TOL);
#else
            const double cg0_tol_rel = 1e-8;
#endif
#else
            const bool cg0_exact_required = true;
            const double n_lin0 = pow(DMAX((double)All.TotN_gas, 1.0), 1.0 / (double)NUMDIMS);
            const int cap0_scale = (int)DMAX(24.0, 0.75 * n_lin0);
            const int max_cg0_soft = IMAX(200, 4 * cap0_scale);
            const int max_cg0 = FC_CG_HARD_CAP_FAC * max_cg0_soft;
#ifdef HYDRO_FACE_CLOSURE_PHI_TOL
            const double cg0_tol_rel = (double)(HYDRO_FACE_CLOSURE_PHI_TOL);
#else
            const double cg0_tol_rel = 1e-9; // squared-norm tol -> relative residual <= 3.2e-5!
#endif
#endif
            const double cg0_tol = cg0_tol_rel * r0_norm2_glob;
            const double pAp0_floor = 1e-32 * DMAX(r0_norm2_glob, 1e-300);

            bool cg0_converged = isfinite(r0_norm2_glob) && isfinite(rz_glob) && (rz_glob <= cg0_tol);
            bool cg0_breakdown = !isfinite(r0_norm2_glob) || !isfinite(rz_glob);
            int cg0_iters = 0;

            if(!cg0_converged && !cg0_breakdown) {
                static std::vector<FcPhiEdgeF> c_phi_f;
                static std::vector<float> phi_pf;
                if(use_mixed_prec) {
                    if(c_phi_f.size() < edge_sz)         c_phi_f.resize(edge_sz);
                    if(phi_pf.size()  < comp_sz * FC_D)  phi_pf.resize(comp_sz * FC_D);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                    for(int64_t ee = 0; ee < n_edges; ee++) {
                        c_phi_f[ee].j = c_phi_d[ee].j;
                        c_phi_f[ee].w = (float)c_phi_d[ee].w;
                    }
                }

                /* Helper to compute exact double-precision residual r = R0 - A_d * x and rz_true. */
                auto phi_refresh_true_double_res = [&](double &rz_true_out) -> bool {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                    for(int aa = 0; aa < n_rows; aa++) {
                        for(int k = 0; k < FC_D; k++) phi_p[(size_t)aa * FC_D + k] = phi_x[(size_t)aa * FC_D + k];
                    }
                    if(NTask > 1) {
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        const double tgr = MPI_Wtime();
#endif
                        if(!fc_refresh_flat_ghosts_checked("fc_cg0_refd", p2c.data(), NumPart, phi_p.data(), FC_D * sizeof(double), pool_epoch0, ghost_epoch0)) {
                            return false;
                        }
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        t_phi_ghost += MPI_Wtime() - tgr;
#endif
                    }
                    fc_phi_spmv_dot(n_rows, c_off.data(), c_phi_d.data(), phi_p.data(), phi_Ap.data());
                    double rz_ref_loc = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:rz_ref_loc) schedule(static)
#endif
                    for(int aa = 0; aa < n_rows; aa++) {
                        const double dg = c_D[aa];
                        if(!(dg > 0.0)) continue;
                        const double inv_dg = 1.0 / dg;
                        for(int k = 0; k < FC_D; k++) {
                            const size_t m = (size_t)aa * FC_D + k;
                            const double rv = c_R0[m] - phi_Ap[m];
                            phi_r[m] = rv;
                            const double zv = rv * inv_dg;
                            phi_z[m] = zv;
                            phi_p[m] = zv;
                            if(use_mixed_prec) phi_pf[m] = (float)zv;
                            rz_ref_loc += rv * zv;
                        }
                    }
                    double rz_ref_glob = 0.0;
                    MPI_Allreduce(&rz_ref_loc, &rz_ref_glob, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                    rz_true_out = rz_ref_glob;
                    return true;
                };

                if(use_1red) {
                    /* Chronopoulos-Gear 1-Allreduce PCG for Phi! */
                    std::vector<double> phi_q((size_t)DMAX(n_rows, 1) * FC_D, 0.0);
                    std::vector<double> phi_pdir((size_t)DMAX(n_rows, 1) * FC_D, 0.0);
                    auto phi_1red_init_dir = [&](double &delta_out) -> bool {
                        if(use_mixed_prec) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                            for(int aa = 0; aa < n_rows; aa++) {
                                for(int k = 0; k < FC_D; k++) {
                                    const size_t m = (size_t)aa * FC_D + k;
                                    phi_pdir[m] = phi_z[m];
                                    phi_pf[m] = (float)phi_z[m];
                                }
                            }
                            if(NTask > 1) {
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                                const double tg1 = MPI_Wtime();
#endif
                                if(!fc_refresh_flat_ghosts_checked("fc_cg0_z0f", p2c.data(), NumPart, phi_pf.data(), FC_D * sizeof(float), pool_epoch0, ghost_epoch0)) {
                                    return false;
                                }
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                                t_phi_ghost += MPI_Wtime() - tg1;
#endif
                            }
                        } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                            for(int aa = 0; aa < n_rows; aa++) {
                                for(int k = 0; k < FC_D; k++) {
                                    const size_t m = (size_t)aa * FC_D + k;
                                    phi_pdir[m] = phi_z[m];
                                    phi_p[m] = phi_z[m];
                                }
                            }
                            if(NTask > 1) {
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                                const double tg1 = MPI_Wtime();
#endif
                                if(!fc_refresh_flat_ghosts_checked("fc_cg0_z0", p2c.data(), NumPart, phi_p.data(), FC_D * sizeof(double), pool_epoch0, ghost_epoch0)) {
                                    return false;
                                }
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                                t_phi_ghost += MPI_Wtime() - tg1;
#endif
                            }
                        }
                        const double zw0_loc = use_mixed_prec
                            ? fc_phi_spmv_dot(n_rows, c_off.data(), c_phi_f.data(), phi_pf.data(), phi_q.data())
                            : fc_phi_spmv_dot(n_rows, c_off.data(), c_phi_d.data(), phi_p.data(), phi_q.data());
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        const double ta1 = MPI_Wtime();
#endif
                        MPI_Allreduce(&zw0_loc, &delta_out, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        t_phi_allred += MPI_Wtime() - ta1;
#endif
                        return true;
                    };

                    double delta = 0.0;
                    if(!phi_1red_init_dir(delta)) { need_retry = true; }
                    for(int it = 0; !need_retry && it < max_cg0 && !cg0_converged && !cg0_breakdown; it++) {
                        if(!isfinite(delta) || delta <= pAp0_floor) { cg0_breakdown = true; break; }
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        prof_it_phi++;
#endif
                        const double alpha = rz_glob / delta;
                        if(!isfinite(alpha)) { cg0_breakdown = true; break; }
                        double rz_new_loc = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:rz_new_loc) schedule(static)
#endif
                        for(int aa = 0; aa < n_rows; aa++) {
                            const double dg = c_D[aa];
                            if(!(dg > 0.0)) continue;
                            const double inv_dg = 1.0 / dg;
                            for(int k = 0; k < FC_D; k++) {
                                const size_t m = (size_t)aa * FC_D + k;
                                phi_x[m] += alpha * phi_pdir[m];
                                const double rv = phi_r[m] - alpha * phi_q[m];
                                phi_r[m] = rv;
                                const double zv = rv * inv_dg;
                                phi_z[m] = zv;
                                if(use_mixed_prec) phi_pf[m] = (float)zv;
                                else               phi_p[m]  = zv;
                                rz_new_loc += rv * zv;
                            }
                        }
                        if(NTask > 1) {
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                            const double tg1 = MPI_Wtime();
#endif
                            const bool ok_gh = use_mixed_prec
                                ? fc_refresh_flat_ghosts_checked("fc_cg0_zf", p2c.data(), NumPart, phi_pf.data(), FC_D * sizeof(float), pool_epoch0, ghost_epoch0)
                                : fc_refresh_flat_ghosts_checked("fc_cg0_z",  p2c.data(), NumPart, phi_p.data(),  FC_D * sizeof(double), pool_epoch0, ghost_epoch0);
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                            t_phi_ghost += MPI_Wtime() - tg1;
#endif
                            if(!ok_gh) { need_retry = true; break; }
                        }
                        const double gamma_loc = use_mixed_prec
                            ? fc_phi_spmv_dot(n_rows, c_off.data(), c_phi_f.data(), phi_pf.data(), phi_Ap.data())
                            : fc_phi_spmv_dot(n_rows, c_off.data(), c_phi_d.data(), phi_p.data(),  phi_Ap.data());
                        double red_loc[2] = {rz_new_loc, gamma_loc}, red_glob[2] = {0.0, 0.0};
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        const double ta2 = MPI_Wtime();
#endif
                        MPI_Allreduce(red_loc, red_glob, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        t_phi_allred += MPI_Wtime() - ta2;
#endif
                        cg0_iters = it + 1;
                        const double rz_new = red_glob[0];
                        const double gamma = red_glob[1];
                        if(!isfinite(rz_new) || !isfinite(gamma)) { cg0_breakdown = true; break; }
                        if(rz_new <= cg0_tol || ((it + 1) % 25 == 0) || (it + 1 == max_cg0)) {
                            /* True double-precision residual verification before stopping, every 25 iters, or at the hard cap:
                               the single-reduction recurrence drifts from b - Ax, in double precision too. */
                            double rz_true = 0.0;
                            if(!phi_refresh_true_double_res(rz_true)) { need_retry = true; break; }
                            if(!isfinite(rz_true)) { cg0_breakdown = true; break; }
                            rz_glob = rz_true;
                            if(rz_true <= cg0_tol) { cg0_converged = true; break; }
                            if(it + 1 == max_cg0) break;
                            if(!phi_1red_init_dir(delta)) { need_retry = true; break; }
                            continue;
                        }
                        const double beta = rz_new / rz_glob;
                        const double delta_new = gamma - (beta / alpha) * rz_new;
                        if(delta_new <= 1e-3 * gamma || !isfinite(delta_new) || !isfinite(beta)) {
                            delta = gamma;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                            for(int aa = 0; aa < n_rows; aa++) {
                                for(int k = 0; k < FC_D; k++) {
                                    const size_t m = (size_t)aa * FC_D + k;
                                    phi_pdir[m] = phi_z[m];
                                    phi_q[m]    = phi_Ap[m];
                                }
                            }
                        } else {
                            delta = delta_new;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                            for(int aa = 0; aa < n_rows; aa++) {
                                for(int k = 0; k < FC_D; k++) {
                                    const size_t m = (size_t)aa * FC_D + k;
                                    phi_pdir[m] = phi_z[m]  + beta * phi_pdir[m];
                                    phi_q[m]    = phi_Ap[m] + beta * phi_q[m];
                                }
                            }
                        }
                        rz_glob = rz_new;
                    }
                } else {
                    /* Standard 2-Allreduce PCG on flat arrays (double or mixed precision). */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                    for(int aa = 0; aa < n_rows; aa++) {
                        for(int k = 0; k < FC_D; k++) {
                            const size_t m = (size_t)aa * FC_D + k;
                            phi_p[m] = phi_z[m];
                            if(use_mixed_prec) phi_pf[m] = (float)phi_z[m];
                        }
                    }
                    for(int it = 0; it < max_cg0 && !cg0_converged && !cg0_breakdown; it++) {
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        prof_it_phi++;
#endif
                        if(NTask > 1) {
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                            const double tg1 = MPI_Wtime();
#endif
                            const bool ok_gh = use_mixed_prec
                                ? fc_refresh_flat_ghosts_checked("fc_cg0_pf", p2c.data(), NumPart, phi_pf.data(), FC_D * sizeof(float), pool_epoch0, ghost_epoch0)
                                : fc_refresh_flat_ghosts_checked("fc_cg0_p",  p2c.data(), NumPart, phi_p.data(),  FC_D * sizeof(double), pool_epoch0, ghost_epoch0);
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                            t_phi_ghost += MPI_Wtime() - tg1;
#endif
                            if(!ok_gh) { need_retry = true; break; }
                        }
                        const double pAp_loc = use_mixed_prec
                            ? fc_phi_spmv_dot(n_rows, c_off.data(), c_phi_f.data(), phi_pf.data(), phi_Ap.data())
                            : fc_phi_spmv_dot(n_rows, c_off.data(), c_phi_d.data(), phi_p.data(),  phi_Ap.data());
                        double pAp_glob = 0.0;
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        const double ta2 = MPI_Wtime();
#endif
                        MPI_Allreduce(&pAp_loc, &pAp_glob, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        t_phi_allred += MPI_Wtime() - ta2;
#endif
                        if(!isfinite(pAp_glob) || pAp_glob <= pAp0_floor) { cg0_breakdown = true; break; }
                        const double alpha = rz_glob / pAp_glob;
                        if(!isfinite(alpha)) { cg0_breakdown = true; break; }
                        double rz_new_loc = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:rz_new_loc) schedule(static)
#endif
                        for(int aa = 0; aa < n_rows; aa++) {
                            const double dg = c_D[aa];
                            if(!(dg > 0.0)) continue;
                            const double inv_dg = 1.0 / dg;
                            for(int k = 0; k < FC_D; k++) {
                                const size_t m = (size_t)aa * FC_D + k;
                                phi_x[m] += alpha * phi_p[m];
                                const double rv = phi_r[m] - alpha * phi_Ap[m];
                                phi_r[m] = rv;
                                const double zv = rv * inv_dg;
                                phi_z[m] = zv;
                                rz_new_loc += rv * zv;
                            }
                        }
                        double rz_new_glob = 0.0;
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        const double ta3 = MPI_Wtime();
#endif
                        MPI_Allreduce(&rz_new_loc, &rz_new_glob, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        t_phi_allred += MPI_Wtime() - ta3;
#endif
                        cg0_iters = it + 1;
                        if(!isfinite(rz_new_glob)) { cg0_breakdown = true; break; }
                        if(use_mixed_prec && (rz_new_glob <= cg0_tol || ((it + 1) % 25 == 0) || (it + 1 == max_cg0))) {
                            /* True double-precision residual verification before stopping, every 25 iters, or at the hard cap. */
                            double rz_true = 0.0;
                            if(!phi_refresh_true_double_res(rz_true)) { need_retry = true; break; }
                            if(!isfinite(rz_true)) { cg0_breakdown = true; break; }
                            rz_glob = rz_true;
                            if(rz_true <= cg0_tol) { cg0_converged = true; break; }
                            continue;
                        }
                        if(rz_new_glob <= cg0_tol) { rz_glob = rz_new_glob; cg0_converged = true; break; }
                        const double beta = rz_new_glob / rz_glob;
                        if(!isfinite(beta)) { cg0_breakdown = true; break; }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                        for(int aa = 0; aa < n_rows; aa++) {
                            for(int k = 0; k < FC_D; k++) {
                                const size_t m = (size_t)aa * FC_D + k;
                                const double pn = phi_z[m] + beta * phi_p[m];
                                phi_p[m] = pn;
                                if(use_mixed_prec) phi_pf[m] = (float)pn;
                            }
                        }
                        rz_glob = rz_new_glob;
                    }
                }
            }

            if(!need_retry) {
                const bool phi_finite = fc_check_finite_flat(phi_x, n_rows, FC_D);
                const bool cg0_accept = phi_finite && !cg0_breakdown && !cg0_converged && isfinite(rz_glob) && (rz_glob <= FC_CG_ACCEPT_FAC * cg0_tol);
                if(cg0_exact_required && phi_finite && !cg0_breakdown && (cg0_accept || (cg0_converged && cg0_iters > max_cg0_soft)) && ThisTask == 0) {
                    printf("FACE_CLOSURE %s: 0th-moment CG at step=%d took %d iterations (soft cap %d, hard cap %d), rz/tol=%.3e%s\n",
                           cg0_accept ? "WARNING" : "NOTE", (int)All.NumCurrentTiStep, cg0_iters, max_cg0_soft, max_cg0,
                           (cg0_tol > 0.0) ? rz_glob / cg0_tol : 0.0, cg0_accept ? ": not converged, iterate accepted" : "");
                    fflush(stdout);
                }
                if(!phi_finite || (cg0_exact_required && (cg0_breakdown || (!cg0_converged && !cg0_accept)))) {
                    if(ThisTask == 0) {
                        printf("FACE_CLOSURE ERROR: 0th-moment CG failed at step=%d (iters=%d/%d finite=%d breakdown=%d converged=%d rz=%.3e tol=%.3e r0=%.3e)\n",
                               (int)All.NumCurrentTiStep, cg0_iters, max_cg0, (int)phi_finite, (int)cg0_breakdown,
                               (int)cg0_converged, rz_glob, cg0_tol, r0_norm2_glob);
                        fflush(stdout);
                    }
                    endrun(90002901);
                }
            }
#ifdef HYDRO_FACE_CLOSURE_PROFILE
            prof_phi_rel_res = (r0_norm2_glob > 0.0) ? sqrt(DMAX(rz_glob, 0.0) / r0_norm2_glob) : 0.0;
#endif
            } /* if(!need_retry) after fc_cg0_warm */
        }

        /* Store final Phi into flat phi_p AND CellP for BOTH CG and local Jacobi modes,
         * then refresh flat ghosts once. */
        if(!need_retry) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(int aa = 0; aa < n_rows; aa++) {
                const int i = rows[aa];
                for(int k = 0; k < FC_D; k++) {
                    const double v = phi_x[(size_t)aa * FC_D + k];
                    phi_p[(size_t)aa * FC_D + k] = v;
                    CellP[i].FaceClosurePhi[k] = v;
                }
                for(int k = FC_D; k < 3; k++) CellP[i].FaceClosurePhi[k] = 0.0;
            }
            if(NTask > 1) {
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                const double tg2 = MPI_Wtime();
#endif
                if(!fc_refresh_flat_ghosts_checked("fc_cg0_done", p2c.data(), NumPart, phi_p.data(), FC_D * sizeof(double), pool_epoch0, ghost_epoch0)) {
                    need_retry = true;
                }
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                t_phi_ghost += MPI_Wtime() - tg2;
#endif
            }
        }
    }
    if(need_retry) {
        for(int i = 0; i < N_gas; i++) {
            if(P[i].Type == 0) {
                for(int k = 0; k < 3; k++) CellP[i].FaceClosurePhi[k] = warm_phi_init[3 * i + k];
                for(int ka = 0; ka < 3; ka++)
                    for(int kb = 0; kb < 3; kb++)
                        CellP[i].FaceClosureLambda[ka][kb] = warm_lam_init[9 * i + 3 * ka + kb];
            }
        }
        if(attempt == 1) {
            if(ThisTask == 0) { printf("FACE_CLOSURE ERROR: corridor ghost pool epoch changed repeatedly during Step 1\n"); fflush(stdout); }
            endrun(90002904);
        }
        continue;
    }
#ifdef HYDRO_FACE_CLOSURE_PROFILE
    const double t_after_phi = MPI_Wtime();
    t_phi_solve = t_after_phi - t_after_edge;
#endif

    /* =========================================================================
     * STEP 2: Update closed c_A, compute FaceClosureError (b1) while phi_p is
     *         hot in L1/L2 cache, apply global affine G (sum_i sum_j A_ij (x)
     *         (-0.5 * dp_ij) == -V_glob * I) and face guard!
     * ========================================================================= */
    double BV_loc[10] = {0}, BV_glob[10] = {0};
#ifdef _OPENMP
#pragma omp parallel for reduction(+:BV_loc[:10]) reduction(max:max_before,max_after) schedule(static)
#endif
    for(int aa = 0; aa < n_rows; aa++) {
        const int i = rows[aa];
        const double V_i = c_V[aa];
        BV_loc[9] += V_i;
        const double *pi = &phi_p[(size_t)aa * FC_D];
        double rx[FC_D];
        for(int k = 0; k < FC_D; k++) rx[k] = c_R0[(size_t)aa * FC_D + k];
        double r0_sq = 0.0;
        for(int k = 0; k < FC_D; k++) r0_sq += rx[k] * rx[k];
        for(int64_t ee = c_off[aa]; ee < c_off[aa + 1]; ee++) {
            const FcPhiEdgeD &ed = c_phi_d[ee];
            const double w = ed.w;
            const double *pj = &phi_p[(size_t)ed.j * FC_D];
            double a_tmp[FC_D];
            for(int k = 0; k < FC_D; k++) {
                const double corr = w * (pi[k] - pj[k]);
                a_tmp[k] = c_A[(size_t)ee * FC_D + k] - corr;
                rx[k] -= corr;
            }
            const double *dp = &c_dp[(size_t)ee * FC_D];
            for(int ka = 0; ka < FC_D; ka++)
                for(int kb = 0; kb < FC_D; kb++)
                    BV_loc[3 * ka + kb] += -0.5 * a_tmp[ka] * dp[kb];
        }
        const double diag = c_D[aa];
        if(diag > 0.0) {
            double r1_sq = 0.0;
            for(int k = 0; k < FC_D; k++) r1_sq += rx[k] * rx[k];
            const double b0 = sqrt(r0_sq) / diag;
            const double b1 = sqrt(r1_sq) / diag;
            if((double)CellP[i].ConditionNumber < 0.8 * (double)CONDITION_NUMBER_DANGER) {
                CellP[i].FaceClosureError = b1;
            } else if(b1 > CellP[i].FaceClosureError) {
                CellP[i].FaceClosureError = b1;
            }
            if(b0 > max_before) max_before = b0;
            if(b1 > max_after) max_after = b1;
        } else {
            CellP[i].FaceClosureError = 0.0;
        }
    }
    MPI_Allreduce(BV_loc, BV_glob, 10, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    const double *B_glob = BV_glob;
    const double V_glob = BV_glob[9];

    double G_mat[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
#ifdef BOX_PERIODIC
    if(V_glob > 0.0) {
#if (NUMDIMS == 2)
        const double det_scale = V_glob * V_glob;
        const double det2 = B_glob[0] * B_glob[4] - B_glob[1] * B_glob[3];
        if(fabs(det2) > 1e-20 * det_scale) {
            const double s2 = -V_glob / det2;
            G_mat[0][0] =  s2 * B_glob[4];
            G_mat[0][1] = -s2 * B_glob[1];
            G_mat[1][0] = -s2 * B_glob[3];
            G_mat[1][1] =  s2 * B_glob[0];
        }
#else
        const double det_scale = V_glob * V_glob * V_glob;
        const double det = B_glob[0] * (B_glob[4] * B_glob[8] - B_glob[5] * B_glob[7])
                         - B_glob[1] * (B_glob[3] * B_glob[8] - B_glob[5] * B_glob[6])
                         + B_glob[2] * (B_glob[3] * B_glob[7] - B_glob[4] * B_glob[6]);
        if(fabs(det) > 1e-20 * det_scale) {
            const double s = -V_glob / det;
            G_mat[0][0] = s * (B_glob[4] * B_glob[8] - B_glob[5] * B_glob[7]);
            G_mat[0][1] = s * (B_glob[2] * B_glob[7] - B_glob[1] * B_glob[8]);
            G_mat[0][2] = s * (B_glob[1] * B_glob[5] - B_glob[2] * B_glob[4]);
            G_mat[1][0] = s * (B_glob[5] * B_glob[6] - B_glob[3] * B_glob[8]);
            G_mat[1][1] = s * (B_glob[0] * B_glob[8] - B_glob[2] * B_glob[6]);
            G_mat[1][2] = s * (B_glob[2] * B_glob[3] - B_glob[0] * B_glob[5]);
            G_mat[2][0] = s * (B_glob[3] * B_glob[7] - B_glob[4] * B_glob[6]);
            G_mat[2][1] = s * (B_glob[1] * B_glob[6] - B_glob[0] * B_glob[7]);
            G_mat[2][2] = s * (B_glob[0] * B_glob[4] - B_glob[1] * B_glob[3]);
        }
#endif
    }
#endif /* BOX_PERIODIC */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int i = 0; i < NumPart; i++) {
        if(P[i].Type == 0) {
            for(int ka = 0; ka < 3; ka++)
                for(int kb = 0; kb < 3; kb++)
                    CellP[i].FaceClosureG[ka][kb] = G_mat[ka][kb];
        }
    }

    /* Apply G + face guard to c_A, and simultaneously construct pre-scaled Lambda edges
     * sA = sqrt(r2) * A, block-diagonal preconditioner binv, and Lambda RHS R1! */
    static std::vector<FcLamEdgeD> c_lam_d;
    if(c_lam_d.size() < edge_sz) c_lam_d.resize(edge_sz);
    static std::vector<double> binv, R1;
    if(binv.size() < (size_t)6 * row_sz)          binv.resize((size_t)6 * row_sz);
    if(R1.size()   < (size_t)FC_D2 * row_sz)      R1.resize((size_t)FC_D2 * row_sz);
    double mean_loc[9] = {0.0};
#ifdef _OPENMP
#pragma omp parallel for reduction(+:mean_loc[:9]) schedule(static)
#endif
    for(int aa = 0; aa < n_rows; aa++) {
        const double V_i = c_V[aa];
        const double *pi = &phi_p[(size_t)aa * FC_D];
        double bdiag[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double rhs[FC_D2] = {0.0};
        for(int kd = 0; kd < FC_D; kd++) rhs[kd * FC_D + kd] = -V_i;
        double tr_b = 0.0;

        for(int64_t ee = c_off[aa]; ee < c_off[aa + 1]; ee++) {
            const FcPhiEdgeD &ed = c_phi_d[ee];
            const double w = ed.w;
            const double *pj = &phi_p[(size_t)ed.j * FC_D];
            double a_orig[FC_D], a_cl[FC_D], a_new[FC_D];
            for(int k = 0; k < FC_D; k++) {
                a_orig[k] = c_A[(size_t)ee * FC_D + k];
                a_cl[k] = a_orig[k] - w * (pi[k] - pj[k]);
            }
            for(int ka = 0; ka < FC_D; ka++) {
                double sum = 0.0;
                for(int kb = 0; kb < FC_D; kb++) sum += G_mat[ka][kb] * a_cl[kb];
                a_new[ka] = sum;
            }
            double n2 = 0.0, dot_orig = 0.0;
            for(int k = 0; k < FC_D; k++) {
                n2 += a_new[k] * a_new[k];
                dot_orig += a_new[k] * a_orig[k];
            }
            const double norm_new = sqrt(n2);
            if(dot_orig <= 0.1 * w * norm_new) {
                for(int k = 0; k < FC_D; k++) a_new[k] = 0.1 * a_orig[k];
            } else if(norm_new > 2.5 * w) {
                const double sc_a = (2.5 * w) / norm_new;
                for(int k = 0; k < FC_D; k++) a_new[k] *= sc_a;
            }
            for(int k = 0; k < FC_D; k++) c_A[(size_t)ee * FC_D + k] = a_new[k];

            const double r_len = sqrt(c_r2[ee]);
            c_lam_d[ee].j = ed.j;
            for(int k = 0; k < FC_D; k++) c_lam_d[ee].sa[k] = r_len * a_new[k];
            const double sx = c_lam_d[ee].sa[0], sy = c_lam_d[ee].sa[1];
            bdiag[0] += sx * sx;
            bdiag[1] += sy * sy;
            bdiag[3] += sx * sy;
            tr_b += sx * sx + sy * sy;
#if (NUMDIMS == 3)
            const double sz = c_lam_d[ee].sa[2];
            bdiag[2] += sz * sz;
            bdiag[4] += sy * sz;
            bdiag[5] += sx * sz;
            tr_b += sz * sz;
#endif
            const double *dp = &c_dp[(size_t)ee * FC_D];
            for(int ka = 0; ka < FC_D; ka++)
                for(int kb = 0; kb < FC_D; kb++)
                    rhs[ka * FC_D + kb] -= (-0.5 * a_new[ka] * dp[kb]);
        }
        /* Regularize degenerate / slotted 3x3 block preconditioner when all faces of a compressed
         * shock cell align along one axis (det(bdiag) -> 0 while tr(bdiag) > 0), preventing
         * 1e+12 preconditioner blow-up in Jacobi / CG! */
        const double reg_b = (tr_b > 0.0) ? (1e-3 * tr_b / (double)FC_D) : 1.0;
        for(int kd = 0; kd < FC_D; kd++) bdiag[kd] += reg_b;
        for(int kd = FC_D; kd < 3; kd++) bdiag[kd] += 1.0;
        fc_invert_sym3(bdiag, &binv[(size_t)aa * 6]);
        for(int q = 0; q < FC_D2; q++) {
            R1[(size_t)aa * FC_D2 + q] = rhs[q];
            mean_loc[q] += rhs[q];
        }
    }
#ifdef HYDRO_FACE_CLOSURE_PROFILE
    const double t_after_G = MPI_Wtime();
    t_G_guard = t_after_G - t_after_phi;
#endif

    /* =========================================================================
     * STEP 3: Simultaneous NUMDIMS-RHS Block-Preconditioned CG for 1st-order
     *         shared centroid tensor Lambda_i[NUMDIMS][NUMDIMS] on flat arrays!
     * ========================================================================= */
    static std::vector<double> lam_p, lam_x, lam_v; /* lam_v: the iterate with ghosts, for the true-residual checks (lam_p keeps the search directions) */
    if(lam_p.size() < comp_sz * FC_D2) lam_p.resize(comp_sz * FC_D2);
    if(n_compact > n_rows) std::fill(lam_p.begin() + (size_t)n_rows * FC_D2, lam_p.begin() + (size_t)n_compact * FC_D2, 0.0);
    if(lam_x.size() < row_sz  * FC_D2) lam_x.resize(row_sz  * FC_D2);
    if(n_rows > 0) memcpy(lam_x.data(), c_warm_lam.data(), (size_t)n_rows * FC_D2 * sizeof(double));
    {
        static std::vector<double> Z1, Ap1;
        if(Z1.size()  < row_sz * FC_D2) Z1.resize(row_sz * FC_D2);
        if(Ap1.size() < row_sz * FC_D2) Ap1.resize(row_sz * FC_D2);

        /* Single combined MPI_Allreduce for warm_lam mean, R1 mean, and global row count! */
        double lam_mean_loc[9] = {0.0};
#ifdef _OPENMP
#pragma omp parallel for reduction(+:lam_mean_loc[:9]) schedule(static)
#endif
        for(int aa = 0; aa < n_rows; aa++) {
            for(int q = 0; q < FC_D2; q++) lam_mean_loc[q] += lam_x[(size_t)aa * FC_D2 + q];
        }
        double wl_loc[19] = {0.0}, wl_glob[19] = {0.0};
        for(int q = 0; q < FC_D2; q++) {
            wl_loc[q]     = lam_mean_loc[q];
            wl_loc[9 + q] = mean_loc[q];
        }
        wl_loc[18] = (double)n_rows;
        MPI_Allreduce(wl_loc, wl_glob, 19, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        const double nw_glob = wl_glob[18];
        if(nw_glob > 0.0) {
            const double inv_nw = 1.0 / nw_glob;
            double wmean[FC_D2], rmean[FC_D2];
            for(int q = 0; q < FC_D2; q++) {
                wmean[q] = wl_glob[q] * inv_nw;
                rmean[q] = wl_glob[9 + q] * inv_nw;
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(int aa = 0; aa < n_rows; aa++) {
                for(int q = 0; q < FC_D2; q++) {
                    const double lv = lam_x[(size_t)aa * FC_D2 + q] - wmean[q];
                    lam_x[(size_t)aa * FC_D2 + q] = lv;
                    lam_p[(size_t)aa * FC_D2 + q] = lv;
                    R1[(size_t)aa * FC_D2 + q] -= rmean[q];
                }
            }
        } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(int aa = 0; aa < n_rows; aa++) {
                for(int q = 0; q < FC_D2; q++) lam_p[(size_t)aa * FC_D2 + q] = lam_x[(size_t)aa * FC_D2 + q];
            }
        }

        if(NTask > 1) {
#ifdef HYDRO_FACE_CLOSURE_PROFILE
            const double tgl0 = MPI_Wtime();
#endif
            if(!fc_refresh_flat_ghosts_checked("fc_cg1_warm", p2c.data(), NumPart, lam_p.data(), FC_D2 * sizeof(double), pool_epoch0, ghost_epoch0)) {
                need_retry = true;
            }
#ifdef HYDRO_FACE_CLOSURE_PROFILE
            t_lam_setup_ghost += MPI_Wtime() - tgl0;
#endif
        }

        if(!need_retry) {
        /* Single merged warm-vs-cold check + initial residual + preconditioner pass in double! */
        double r1_init_glob[3] = {0, 0, 0}, rw_glob[3] = {0, 0, 0};
        bool use_warm_lam = true;
        {
            const int all_cols[3] = {1, 1, (NUMDIMS >= 3) ? 1 : 0};
            double dummy_pap[3];
            fc_lam_spmv_dot(n_rows, c_off.data(), c_lam_d.data(), lam_p.data(), Ap1.data(), all_cols, dummy_pap, NULL, NULL);

            double norms_l[6] = {0, 0, 0, 0, 0, 0}, norms_g[6] = {0, 0, 0, 0, 0, 0};
#ifdef _OPENMP
#pragma omp parallel for reduction(+:norms_l[:6]) schedule(static)
#endif
            for(int aa = 0; aa < n_rows; aa++) {
                const double *bi = &binv[(size_t)aa * 6];
                const double *ri = &R1[(size_t)aa * FC_D2];
                const double *ai = &Ap1[(size_t)aa * FC_D2];
                double *zi = &Z1[(size_t)aa * FC_D2];
                for(int kb = 0; kb < FC_D; kb++) {
                    double rv0[3] = {0, 0, 0}, rvw[3] = {0, 0, 0}, zv0[3], zvw[3];
                    for(int ka = 0; ka < FC_D; ka++) {
                        rv0[ka] = ri[ka * FC_D + kb];
                        rvw[ka] = rv0[ka] - ai[ka * FC_D + kb];
                    }
                    fc_sym_matvec(bi, rv0, zv0);
                    fc_sym_matvec(bi, rvw, zvw);
                    for(int ka = 0; ka < FC_D; ka++) {
                        norms_l[kb]     += rv0[ka] * zv0[ka];
                        norms_l[3 + kb] += rvw[ka] * zvw[ka];
                        zi[ka * FC_D + kb] = zvw[ka];
                    }
                }
            }
            MPI_Allreduce(norms_l, norms_g, 6, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            for(int kb = 0; kb < 3; kb++) {
                r1_init_glob[kb] = norms_g[kb];
                rw_glob[kb]      = norms_g[3 + kb];
            }
            const double r0_sum = r1_init_glob[0] + r1_init_glob[1] + r1_init_glob[2];
            const double rw_sum = rw_glob[0] + rw_glob[1] + rw_glob[2];
#ifdef HYDRO_FACE_CLOSURE_PROFILE
            prof_lam_warm_ratio = (r0_sum > 0.0) ? (rw_sum / r0_sum) : 0.0;
#endif
            if(!(rw_sum <= 1.05 * r0_sum) || !isfinite(rw_sum)) {
                use_warm_lam = false;
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                prof_lam_cold = 1;
#endif
                std::fill(lam_x.begin(), lam_x.begin() + (size_t)n_rows * FC_D2, 0.0);
                std::fill(lam_p.begin(), lam_p.begin() + (size_t)n_compact * FC_D2, 0.0);
            }
        }
#ifdef HYDRO_FACE_CLOSURE_PROFILE
        const double t_after_lam_setup = MPI_Wtime();
        t_lam_setup = t_after_lam_setup - t_after_G;
#endif

#ifdef HYDRO_DUAL_MOMENT_LOCAL_ONLY
        if(All.NumCurrentTiStep > 2) {
            /* Approximate fixed-sweep damped block-Jacobi (not driven to a residual tolerance). */
            const int n_hops1 = (HYDRO_FACE_CLOSURE_HOPS);
            const double omega1 = 0.50;
            const int all_cols[3] = {1, 1, (NUMDIMS >= 3) ? 1 : 0};
            double dummy_pap[3];
            for(int hop = 0; hop < n_hops1; hop++) {
                if(hop > 0) {
                    if(!fc_refresh_flat_ghosts_checked("fc_loc1_hop", p2c.data(), NumPart, lam_p.data(), FC_D2 * sizeof(double), pool_epoch0, ghost_epoch0)) {
                        need_retry = true; break;
                    }
                    fc_lam_spmv_dot(n_rows, c_off.data(), c_lam_d.data(), lam_p.data(), Ap1.data(), all_cols, dummy_pap, NULL, NULL);
                } else if(!use_warm_lam) {
                    std::fill(Ap1.begin(), Ap1.end(), 0.0);
                }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for(int aa = 0; aa < n_rows; aa++) {
                    const double *bi = &binv[(size_t)aa * 6];
                    const double *ri = &R1[(size_t)aa * FC_D2];
                    const double *ai = &Ap1[(size_t)aa * FC_D2];
                    for(int kb = 0; kb < FC_D; kb++) {
                        double rv[3] = {0, 0, 0}, zv[3];
                        for(int ka = 0; ka < FC_D; ka++) rv[ka] = ri[ka * FC_D + kb] - ai[ka * FC_D + kb];
                        fc_sym_matvec(bi, rv, zv);
                        for(int ka = 0; ka < FC_D; ka++) {
                            const size_t idx = (size_t)aa * FC_D2 + ka * FC_D + kb;
                            lam_x[idx] = lam_p[idx] + omega1 * zv[ka];
                        }
                    }
                }
                if(!fc_check_finite_flat(lam_x, n_rows, FC_D2)) {
                    if(ThisTask == 0) {
                        printf("FACE_CLOSURE ERROR: non-finite Lambda in approximate Jacobi step=%d hop=%d\n",
                               (int)All.NumCurrentTiStep, hop);
                        fflush(stdout);
                    }
                    endrun(90002903);
                }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for(int aa = 0; aa < n_rows; aa++) {
                    for(int q = 0; q < FC_D2; q++) lam_p[(size_t)aa * FC_D2 + q] = lam_x[(size_t)aa * FC_D2 + q];
                }
            }
        } else
#endif
        {
            const double n_lin1 = pow(DMAX((double)All.TotN_gas, 1.0), 1.0 / (double)NUMDIMS);
            double cg1_tol[3], pAp1_floor[3];
#ifdef HYDRO_FACE_CLOSURE_FAST_CAP
            const bool cg1_exact_required = (All.NumCurrentTiStep <= 2);
#ifdef HYDRO_FACE_CLOSURE_LAM_TOL
            const double cg1_tol_rel = (double)(HYDRO_FACE_CLOSURE_LAM_TOL);
#else
            const double cg1_tol_rel = 1e-6;
#endif
            const int max_cg1_soft = cg1_exact_required ? IMAX(300, 4 * (int)(HYDRO_FACE_CLOSURE_FAST_CAP)) : (int)(HYDRO_FACE_CLOSURE_FAST_CAP);
            const int max_cg1 = cg1_exact_required ? FC_CG_HARD_CAP_FAC * max_cg1_soft : max_cg1_soft;
#else
            const bool cg1_exact_required = true;
#ifdef HYDRO_FACE_CLOSURE_LAM_TOL
            const double cg1_tol_rel = (double)(HYDRO_FACE_CLOSURE_LAM_TOL);
#else
            /* Match baseline PR #290 squared-norm tolerance (1e-7 -> relative residual <= 3.2e-4). */
            const double cg1_tol_rel = 1e-7;
#endif
            const int cap1_scale = (int)DMAX(32.0, 1.25 * n_lin1);
            const int max_cg1_soft = IMAX(300, 4 * cap1_scale);
            const int max_cg1 = FC_CG_HARD_CAP_FAC * max_cg1_soft;
#endif
            for(int kb = 0; kb < 3; kb++) cg1_tol[kb] = cg1_tol_rel * r1_init_glob[kb];
            for(int kb = 0; kb < 3; kb++) pAp1_floor[kb] = 1e-32 * DMAX(r1_init_glob[kb], 1e-300);

            static std::vector<double> R1_rhs;
            if(use_mixed_prec | use_1red) {
                if(R1_rhs.size() < row_sz * FC_D2) R1_rhs.resize(row_sz * FC_D2);
                if(n_rows > 0) memcpy(R1_rhs.data(), R1.data(), (size_t)n_rows * FC_D2 * sizeof(double));
            }

            double rz_glob[3] = {0, 0, 0};
            if(use_warm_lam) {
                for(int kb = 0; kb < FC_D; kb++) rz_glob[kb] = rw_glob[kb];
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for(int aa = 0; aa < n_rows; aa++) {
                    for(int q = 0; q < FC_D2; q++) {
                        const size_t idx = (size_t)aa * FC_D2 + q;
                        R1[idx] -= Ap1[idx];
                        lam_p[idx] = Z1[idx];
                    }
                }
            } else {
                for(int kb = 0; kb < FC_D; kb++) rz_glob[kb] = r1_init_glob[kb];
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for(int aa = 0; aa < n_rows; aa++) {
                    const double *bi = &binv[(size_t)aa * 6];
                    const double *ri = &R1[(size_t)aa * FC_D2];
                    for(int kb = 0; kb < FC_D; kb++) {
                        double rv[3] = {0, 0, 0}, zv[3];
                        for(int ka = 0; ka < FC_D; ka++) rv[ka] = ri[ka * FC_D + kb];
                        fc_sym_matvec(bi, rv, zv);
                        for(int ka = 0; ka < FC_D; ka++) {
                            const size_t idx = (size_t)aa * FC_D2 + ka * FC_D + kb;
                            Z1[idx] = zv[ka];
                            lam_p[idx] = zv[ka];
                        }
                    }
                }
            }
#ifdef HYDRO_FACE_CLOSURE_PROFILE
            double rz_final_prof[3] = {rz_glob[0], rz_glob[1], rz_glob[2]};
#endif

            bool col_converged[3] = {false, false, (NUMDIMS < 3)};
            bool col_breakdown[3] = {false, false, false};
            for(int kb = 0; kb < FC_D; kb++) {
                if(!isfinite(r1_init_glob[kb]) || !isfinite(rz_glob[kb])) {
                    col_breakdown[kb] = true;
                } else if(rz_glob[kb] <= cg1_tol[kb]) {
                    col_converged[kb] = true;
                }
            }
            int cg1_iters = 0;

            const bool any_init_act = (!col_converged[0] && !col_breakdown[0])
                                   || (!col_converged[1] && !col_breakdown[1])
                                   || (!col_converged[2] && !col_breakdown[2]);
            if(any_init_act) {
                static std::vector<FcLamEdgeF> c_lam_f;
                static std::vector<float> lam_pf;
                if(use_mixed_prec) {
                    if(c_lam_f.size() < edge_sz)          c_lam_f.resize(edge_sz);
                    if(lam_pf.size()  < comp_sz * FC_D2)  lam_pf.resize(comp_sz * FC_D2);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                    for(int64_t ee = 0; ee < n_edges; ee++) {
                        c_lam_f[ee].j = c_lam_d[ee].j;
                        for(int k = 0; k < FC_D; k++) c_lam_f[ee].sa[k] = (float)c_lam_d[ee].sa[k];
                    }
                }

                /* Helper to compute true double-precision residual R1 = R1_rhs - A_d * lam_x
                 * for every column in `check_cols` and return rz_true[3] in double precision. */
                auto lam_refresh_true_double_res = [&](const int check_cols[3], double rz_true_out[3]) -> bool {
                    if(lam_v.size() < comp_sz * FC_D2) lam_v.resize(comp_sz * FC_D2);
                    if(n_compact > n_rows) std::fill(lam_v.begin() + (size_t)n_rows * FC_D2, lam_v.begin() + (size_t)n_compact * FC_D2, 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                    for(int aa = 0; aa < n_rows; aa++) {
                        for(int q = 0; q < FC_D2; q++) lam_v[(size_t)aa * FC_D2 + q] = lam_x[(size_t)aa * FC_D2 + q];
                    }
                    if(NTask > 1) {
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        const double tgr = MPI_Wtime();
#endif
                        if(!fc_refresh_flat_ghosts_checked("fc_cg1_refd", p2c.data(), NumPart, lam_v.data(), FC_D2 * sizeof(double), pool_epoch0, ghost_epoch0)) {
                            return false;
                        }
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        t_lam_ghost += MPI_Wtime() - tgr;
#endif
                    }
                    double dummy_p[3];
                    fc_lam_spmv_dot(n_rows, c_off.data(), c_lam_d.data(), lam_v.data(), Ap1.data(), check_cols, dummy_p, NULL, NULL);
                    double rz_ref_loc[3] = {0, 0, 0};
#ifdef _OPENMP
#pragma omp parallel for reduction(+:rz_ref_loc[:3]) schedule(static)
#endif
                    for(int aa = 0; aa < n_rows; aa++) {
                        const double *bi = &binv[(size_t)aa * 6];
                        for(int kb = 0; kb < FC_D; kb++) {
                            if(!check_cols[kb]) continue;
                            double rv[3] = {0, 0, 0}, zv[3];
                            for(int ka = 0; ka < FC_D; ka++) {
                                const size_t idx = (size_t)aa * FC_D2 + ka * FC_D + kb;
                                const double rtrue = R1_rhs[idx] - Ap1[idx];
                                R1[idx] = rtrue;
                                rv[ka] = rtrue;
                            }
                            fc_sym_matvec(bi, rv, zv);
                            for(int ka = 0; ka < FC_D; ka++) {
                                const size_t idx = (size_t)aa * FC_D2 + ka * FC_D + kb;
                                Z1[idx] = zv[ka];
                                lam_p[idx] = zv[ka];
                                if(use_mixed_prec) lam_pf[idx] = (float)zv[ka];
                                rz_ref_loc[kb] += rv[ka] * zv[ka];
                            }
                        }
                    }
                    MPI_Allreduce(rz_ref_loc, rz_true_out, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                    return true;
                };

                if(use_1red) {
                    /* Chronopoulos-Gear 1-Allreduce PCG for Lambda (per-column active tracking)! */
                    std::vector<double> lam_pdir((size_t)DMAX(n_rows, 1) * FC_D2, 0.0);
                    std::vector<double> lam_q((size_t)DMAX(n_rows, 1) * FC_D2, 0.0);
                    int active_cols[3] = {
                        (!col_converged[0] && !col_breakdown[0]) ? 1 : 0,
                        (!col_converged[1] && !col_breakdown[1]) ? 1 : 0,
                        (!col_converged[2] && !col_breakdown[2]) ? 1 : 0
                    };
                    auto lam_1red_init_dirs = [&](const int init_cols[3], double delta_arr[3]) -> bool {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                        for(int aa = 0; aa < n_rows; aa++) {
                            for(int kb = 0; kb < FC_D; kb++) {
                                if(!init_cols[kb]) continue;
                                for(int ka = 0; ka < FC_D; ka++) {
                                    const size_t idx = (size_t)aa * FC_D2 + ka * FC_D + kb;
                                    lam_pdir[idx] = Z1[idx];
                                    if(use_mixed_prec) lam_pf[idx] = (float)Z1[idx];
                                    else               lam_p[idx]  = Z1[idx];
                                }
                            }
                        }
                        if(NTask > 1) {
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                            const double tgl1 = MPI_Wtime();
#endif
                            const bool ok_gh = use_mixed_prec
                                ? fc_refresh_flat_ghosts_checked("fc_cg1_z0f", p2c.data(), NumPart, lam_pf.data(), FC_D2 * sizeof(float), pool_epoch0, ghost_epoch0)
                                : fc_refresh_flat_ghosts_checked("fc_cg1_z0",  p2c.data(), NumPart, lam_p.data(),  FC_D2 * sizeof(double), pool_epoch0, ghost_epoch0);
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                            t_lam_ghost += MPI_Wtime() - tgl1;
#endif
                            if(!ok_gh) return false;
                        }
                        double delta_loc[3] = {0, 0, 0}, delta_new_glob[3] = {0, 0, 0};
                        if(use_mixed_prec) fc_lam_spmv_dot(n_rows, c_off.data(), c_lam_f.data(), lam_pf.data(), Ap1.data(), init_cols, delta_loc, NULL, NULL);
                        else               fc_lam_spmv_dot(n_rows, c_off.data(), c_lam_d.data(), lam_p.data(),  Ap1.data(), init_cols, delta_loc, NULL, NULL);
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        const double tal1 = MPI_Wtime();
#endif
                        MPI_Allreduce(delta_loc, delta_new_glob, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        t_lam_allred += MPI_Wtime() - tal1;
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                        for(int aa = 0; aa < n_rows; aa++) {
                            for(int kb = 0; kb < FC_D; kb++) {
                                if(!init_cols[kb]) continue;
                                for(int ka = 0; ka < FC_D; ka++) {
                                    const size_t idx = (size_t)aa * FC_D2 + ka * FC_D + kb;
                                    lam_q[idx] = Ap1[idx];
                                }
                            }
                        }
                        for(int kb = 0; kb < FC_D; kb++) {
                            if(init_cols[kb]) delta_arr[kb] = delta_new_glob[kb];
                        }
                        return true;
                    };

                    double delta[3] = {0, 0, 0};
                    if(!lam_1red_init_dirs(active_cols, delta)) { need_retry = true; }
                    for(int it = 0; !need_retry && it < max_cg1; it++) {
                        int step_col[3] = {0, 0, 0};
                        double alpha_col[3] = {0, 0, 0};
                        bool any_step = false;
                        for(int kb = 0; kb < FC_D; kb++) {
                            if(!active_cols[kb]) continue;
                            if(!isfinite(delta[kb]) || delta[kb] <= pAp1_floor[kb]) {
                                col_breakdown[kb] = true;
                                active_cols[kb] = 0;
                                continue;
                            }
                            const double a = rz_glob[kb] / delta[kb];
                            if(!isfinite(a)) {
                                col_breakdown[kb] = true;
                                active_cols[kb] = 0;
                                continue;
                            }
                            step_col[kb] = 1;
                            alpha_col[kb] = a;
                            any_step = true;
                        }
                        if(!any_step) break;
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        prof_it_lam++;
#endif
                        double rz_new_loc[3] = {0, 0, 0};
#ifdef _OPENMP
#pragma omp parallel for reduction(+:rz_new_loc[:3]) schedule(static)
#endif
                        for(int aa = 0; aa < n_rows; aa++) {
                            const double *bi = &binv[(size_t)aa * 6];
                            for(int kb = 0; kb < FC_D; kb++) {
                                if(!step_col[kb]) continue;
                                const double alpha = alpha_col[kb];
                                double rv[3] = {0, 0, 0}, zv[3];
                                for(int ka = 0; ka < FC_D; ka++) {
                                    const size_t idx = (size_t)aa * FC_D2 + ka * FC_D + kb;
                                    lam_x[idx] += alpha * lam_pdir[idx];
                                    const double rnew = R1[idx] - alpha * lam_q[idx];
                                    R1[idx] = rnew;
                                    rv[ka] = rnew;
                                }
                                fc_sym_matvec(bi, rv, zv);
                                for(int ka = 0; ka < FC_D; ka++) {
                                    const size_t idx = (size_t)aa * FC_D2 + ka * FC_D + kb;
                                    Z1[idx] = zv[ka];
                                    if(use_mixed_prec) lam_pf[idx] = (float)zv[ka];
                                    else               lam_p[idx]  = zv[ka];
                                    rz_new_loc[kb] += rv[ka] * zv[ka];
                                }
                            }
                        }
                        if(NTask > 1) {
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                            const double tgl1 = MPI_Wtime();
#endif
                            const bool ok_gh = use_mixed_prec
                                ? fc_refresh_flat_ghosts_checked("fc_cg1_zf", p2c.data(), NumPart, lam_pf.data(), FC_D2 * sizeof(float), pool_epoch0, ghost_epoch0)
                                : fc_refresh_flat_ghosts_checked("fc_cg1_z",  p2c.data(), NumPart, lam_p.data(),  FC_D2 * sizeof(double), pool_epoch0, ghost_epoch0);
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                            t_lam_ghost += MPI_Wtime() - tgl1;
#endif
                            if(!ok_gh) { need_retry = true; break; }
                        }
                        double gamma_loc[3] = {0, 0, 0};
                        if(use_mixed_prec) fc_lam_spmv_dot(n_rows, c_off.data(), c_lam_f.data(), lam_pf.data(), Ap1.data(), step_col, gamma_loc, NULL, NULL);
                        else               fc_lam_spmv_dot(n_rows, c_off.data(), c_lam_d.data(), lam_p.data(),  Ap1.data(), step_col, gamma_loc, NULL, NULL);

                        double red_loc[6] = {rz_new_loc[0], rz_new_loc[1], rz_new_loc[2], gamma_loc[0], gamma_loc[1], gamma_loc[2]};
                        double red_glob[6] = {0, 0, 0, 0, 0, 0};
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        const double tal2 = MPI_Wtime();
#endif
                        MPI_Allreduce(red_loc, red_glob, 6, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        t_lam_allred += MPI_Wtime() - tal2;
                        for(int kb = 0; kb < FC_D; kb++) {
                            if(step_col[kb]) rz_final_prof[kb] = red_glob[kb];
                        }
#endif
                        cg1_iters = it + 1;

                        int verify_cols[3] = {0, 0, 0};
                        bool need_verify = false;
                        for(int kb = 0; kb < FC_D; kb++) {
                            if(!step_col[kb]) continue;
                            if(!isfinite(red_glob[kb]) || !isfinite(red_glob[3 + kb])) {
                                col_breakdown[kb] = true;
                                active_cols[kb] = 0;
                                step_col[kb] = 0;
                                continue;
                            }
                            if(red_glob[kb] <= cg1_tol[kb] || ((it + 1) % 25 == 0) || (it + 1 == max_cg1)) { /* single-reduction: always against b - Ax */
                                verify_cols[kb] = 1;
                                need_verify = true;
                            }
                        }

                        int reinit_cols[3] = {0, 0, 0};
                        bool any_reinit = false;
                        if(need_verify) {
                            double rz_true[3] = {0, 0, 0};
                            if(!lam_refresh_true_double_res(verify_cols, rz_true)) { need_retry = true; break; }
                            for(int kb = 0; kb < FC_D; kb++) {
                                if(!verify_cols[kb]) continue;
                                if(!isfinite(rz_true[kb])) {
                                    col_breakdown[kb] = true;
                                    active_cols[kb] = 0;
                                    step_col[kb] = 0;
                                    continue;
                                }
                                rz_glob[kb] = rz_true[kb];
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                                rz_final_prof[kb] = rz_true[kb];
#endif
                                if(rz_true[kb] <= cg1_tol[kb]) {
                                    col_converged[kb] = true;
                                    active_cols[kb] = 0;
                                } else {
                                    active_cols[kb] = 1;
                                    reinit_cols[kb] = 1;
                                    any_reinit = true;
                                }
                            }
                        }

                        double beta_col[3] = {0, 0, 0};
                        int restart_col[3] = {0, 0, 0};
                        int cg_update_col[3] = {0, 0, 0};
                        bool any_next = any_reinit;
                        for(int kb = 0; kb < FC_D; kb++) {
                            if(!step_col[kb] || verify_cols[kb]) continue;
                            const double rz_new = red_glob[kb];
                            const double gamma = red_glob[3 + kb];
                            const double beta = rz_new / rz_glob[kb];
                            const double delta_new = gamma - (beta / alpha_col[kb]) * rz_new;
                            if(delta_new <= 1e-3 * gamma || !isfinite(delta_new) || !isfinite(beta)) {
                                restart_col[kb] = 1;
                                delta[kb] = gamma;
                            } else {
                                beta_col[kb] = beta;
                                delta[kb] = delta_new;
                            }
                            rz_glob[kb] = rz_new;
                            active_cols[kb] = 1;
                            cg_update_col[kb] = 1;
                            any_next = true;
                        }
                        if(!any_next) break;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                        for(int aa = 0; aa < n_rows; aa++) {
                            for(int kb = 0; kb < FC_D; kb++) {
                                if(!cg_update_col[kb]) continue;
                                if(restart_col[kb]) {
                                    for(int ka = 0; ka < FC_D; ka++) {
                                        const size_t idx = (size_t)aa * FC_D2 + ka * FC_D + kb;
                                        lam_pdir[idx] = Z1[idx];
                                        lam_q[idx]    = Ap1[idx];
                                    }
                                } else {
                                    const double beta = beta_col[kb];
                                    for(int ka = 0; ka < FC_D; ka++) {
                                        const size_t idx = (size_t)aa * FC_D2 + ka * FC_D + kb;
                                        lam_pdir[idx] = Z1[idx]  + beta * lam_pdir[idx];
                                        lam_q[idx]    = Ap1[idx] + beta * lam_q[idx];
                                    }
                                }
                            }
                        }
                        if(any_reinit) {
                            if(!lam_1red_init_dirs(reinit_cols, delta)) { need_retry = true; break; }
                        }
                    }
                } else {
                    /* Standard 2-Allreduce PCG on flat arrays (double or mixed precision). */
                    if(use_mixed_prec) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                        for(int aa = 0; aa < n_rows; aa++) {
                            for(int q = 0; q < FC_D2; q++) {
                                const size_t idx = (size_t)aa * FC_D2 + q;
                                lam_pf[idx] = (float)lam_p[idx];
                            }
                        }
                    }
                    for(int it = 0; it < max_cg1; it++) {
                        const int active_cols[3] = {
                            (!col_converged[0] && !col_breakdown[0]) ? 1 : 0,
                            (!col_converged[1] && !col_breakdown[1]) ? 1 : 0,
                            (!col_converged[2] && !col_breakdown[2]) ? 1 : 0
                        };
                        if(!active_cols[0] && !active_cols[1] && !active_cols[2]) break;
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        prof_it_lam++;
#endif
                        if(NTask > 1) {
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                            const double tgl1 = MPI_Wtime();
#endif
                            const bool ok_gh = use_mixed_prec
                                ? fc_refresh_flat_ghosts_checked("fc_cg1_pf", p2c.data(), NumPart, lam_pf.data(), FC_D2 * sizeof(float), pool_epoch0, ghost_epoch0)
                                : fc_refresh_flat_ghosts_checked("fc_cg1_p",  p2c.data(), NumPart, lam_p.data(),  FC_D2 * sizeof(double), pool_epoch0, ghost_epoch0);
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                            t_lam_ghost += MPI_Wtime() - tgl1;
#endif
                            if(!ok_gh) { need_retry = true; break; }
                        }
                        double pAp_loc[3] = {0, 0, 0}, pAp_glob[3] = {0, 0, 0};
                        if(use_mixed_prec) fc_lam_spmv_dot(n_rows, c_off.data(), c_lam_f.data(), lam_pf.data(), Ap1.data(), active_cols, pAp_loc, NULL, NULL);
                        else               fc_lam_spmv_dot(n_rows, c_off.data(), c_lam_d.data(), lam_p.data(),  Ap1.data(), active_cols, pAp_loc, NULL, NULL);
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        const double tal2 = MPI_Wtime();
#endif
                        MPI_Allreduce(pAp_loc, pAp_glob, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        t_lam_allred += MPI_Wtime() - tal2;
#endif
                        int step_col[3] = {0, 0, 0};
                        double alpha_col[3] = {0, 0, 0};
                        bool any_step = false;
                        for(int kb = 0; kb < FC_D; kb++) {
                            if(!active_cols[kb]) continue;
                            if(!isfinite(pAp_glob[kb]) || pAp_glob[kb] <= pAp1_floor[kb]) {
                                col_breakdown[kb] = true;
                                continue;
                            }
                            const double a = rz_glob[kb] / pAp_glob[kb];
                            if(!isfinite(a)) {
                                col_breakdown[kb] = true;
                                continue;
                            }
                            step_col[kb] = 1;
                            alpha_col[kb] = a;
                            any_step = true;
                        }
                        if(!any_step) break;

                        double rz_new_loc[3] = {0, 0, 0}, rz_new_glob[3] = {0, 0, 0};
#ifdef _OPENMP
#pragma omp parallel for reduction(+:rz_new_loc[:3]) schedule(static)
#endif
                        for(int aa = 0; aa < n_rows; aa++) {
                            const double *bi = &binv[(size_t)aa * 6];
                            for(int kb = 0; kb < FC_D; kb++) {
                                if(!step_col[kb]) continue;
                                const double alpha = alpha_col[kb];
                                double rv[3] = {0, 0, 0}, zv[3];
                                for(int ka = 0; ka < FC_D; ka++) {
                                    const size_t idx = (size_t)aa * FC_D2 + ka * FC_D + kb;
                                    lam_x[idx] += alpha * lam_p[idx];
                                    const double rnew = R1[idx] - alpha * Ap1[idx];
                                    R1[idx] = rnew;
                                    rv[ka] = rnew;
                                }
                                fc_sym_matvec(bi, rv, zv);
                                for(int ka = 0; ka < FC_D; ka++) {
                                    const size_t idx = (size_t)aa * FC_D2 + ka * FC_D + kb;
                                    Z1[idx] = zv[ka];
                                    rz_new_loc[kb] += rv[ka] * zv[ka];
                                }
                            }
                        }
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        const double tal3 = MPI_Wtime();
#endif
                        MPI_Allreduce(rz_new_loc, rz_new_glob, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                        t_lam_allred += MPI_Wtime() - tal3;
                        for(int kb = 0; kb < FC_D; kb++) {
                            if(step_col[kb]) rz_final_prof[kb] = rz_new_glob[kb];
                        }
#endif
                        cg1_iters = it + 1;

                        int verify_cols[3] = {0, 0, 0};
                        bool need_verify = false;
                        for(int kb = 0; kb < FC_D; kb++) {
                            if(!step_col[kb]) continue;
                            if(!isfinite(rz_new_glob[kb])) {
                                col_breakdown[kb] = true;
                                step_col[kb] = 0;
                                continue;
                            }
                            if(use_mixed_prec && (rz_new_glob[kb] <= cg1_tol[kb] || ((it + 1) % 25 == 0) || (it + 1 == max_cg1))) {
                                verify_cols[kb] = 1;
                                need_verify = true;
                            }
                        }

                        if(need_verify) {
                            double rz_true[3] = {0, 0, 0};
                            if(!lam_refresh_true_double_res(verify_cols, rz_true)) { need_retry = true; break; }
                            for(int kb = 0; kb < FC_D; kb++) {
                                if(!verify_cols[kb]) continue;
                                if(!isfinite(rz_true[kb])) {
                                    col_breakdown[kb] = true;
                                    continue;
                                }
                                rz_glob[kb] = rz_true[kb];
#ifdef HYDRO_FACE_CLOSURE_PROFILE
                                rz_final_prof[kb] = rz_true[kb];
#endif
                                if(rz_true[kb] <= cg1_tol[kb]) {
                                    col_converged[kb] = true;
                                }
                            }
                        }

                        double beta_col[3] = {0, 0, 0};
                        int cg_update_col[3] = {0, 0, 0};
                        for(int kb = 0; kb < FC_D; kb++) {
                            if(!step_col[kb] || verify_cols[kb]) continue;
                            if(rz_new_glob[kb] <= cg1_tol[kb]) {
                                rz_glob[kb] = rz_new_glob[kb];
                                col_converged[kb] = true;
                                continue;
                            }
                            const double b = rz_new_glob[kb] / rz_glob[kb];
                            if(!isfinite(b)) {
                                col_breakdown[kb] = true;
                                continue;
                            }
                            beta_col[kb] = b;
                            cg_update_col[kb] = 1;
                            rz_glob[kb] = rz_new_glob[kb];
                        }

                        const bool any_still_active = (!col_converged[0] && !col_breakdown[0])
                                                   || (!col_converged[1] && !col_breakdown[1])
                                                   || (!col_converged[2] && !col_breakdown[2]);
                        if(!any_still_active) break;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                        for(int aa = 0; aa < n_rows; aa++) {
                            for(int kb = 0; kb < FC_D; kb++) {
                                if(col_converged[kb] || col_breakdown[kb]) {
                                    for(int ka = 0; ka < FC_D; ka++) {
                                        const size_t idx = (size_t)aa * FC_D2 + ka * FC_D + kb;
                                        lam_p[idx] = 0.0;
                                        if(use_mixed_prec) lam_pf[idx] = 0.0f;
                                    }
                                } else if(cg_update_col[kb]) {
                                    const double beta = beta_col[kb];
                                    for(int ka = 0; ka < FC_D; ka++) {
                                        const size_t idx = (size_t)aa * FC_D2 + ka * FC_D + kb;
                                        const double pn = Z1[idx] + beta * lam_p[idx];
                                        lam_p[idx] = pn;
                                        if(use_mixed_prec) lam_pf[idx] = (float)pn;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if(!need_retry) {
                const bool lam_finite = fc_check_finite_flat(lam_x, n_rows, FC_D2);
                const bool all_conv = col_converged[0] && col_converged[1] && col_converged[2];
                const bool any_brk  = col_breakdown[0] || col_breakdown[1] || col_breakdown[2];
                double cg1_worst = 0.0; /* largest squared residual over tolerance across active/unconverged columns */
                bool cg1_within_accept = true;
                for(int kb = 0; kb < FC_D; kb++) {
                    const double ratio = (cg1_tol[kb] > 0.0) ? rz_glob[kb] / cg1_tol[kb] : (col_converged[kb] ? 0.0 : HUGE_VAL);
                    if(!col_converged[kb] && (!isfinite(ratio) || ratio > FC_CG_ACCEPT_FAC)) cg1_within_accept = false;
                    if(isfinite(ratio) && ratio > cg1_worst) cg1_worst = ratio;
                }
                const bool cg1_accept = lam_finite && !any_brk && !all_conv && cg1_within_accept;
                if(cg1_exact_required && lam_finite && !any_brk && (cg1_accept || (all_conv && cg1_iters > max_cg1_soft)) && ThisTask == 0) {
                    printf("FACE_CLOSURE %s: 1st-moment CG at step=%d took %d iterations (soft cap %d, hard cap %d), conv=%d,%d,%d worst rz/tol=%.3e%s\n",
                           cg1_accept ? "WARNING" : "NOTE", (int)All.NumCurrentTiStep, cg1_iters, max_cg1_soft, max_cg1,
                           (int)col_converged[0], (int)col_converged[1], (int)col_converged[2], cg1_worst,
                           cg1_accept ? ": not converged, iterate accepted" : "");
                    fflush(stdout);
                }
                if(!lam_finite || (cg1_exact_required && (any_brk || (!all_conv && !cg1_accept)))) {
                    if(ThisTask == 0) {
                        printf("FACE_CLOSURE ERROR: 1st-moment CG failed at step=%d (iters=%d/%d finite=%d brk=%d,%d,%d conv=%d,%d,%d rz=%.3e,%.3e,%.3e tol=%.3e,%.3e,%.3e)\n",
                               (int)All.NumCurrentTiStep, cg1_iters, max_cg1, (int)lam_finite,
                               (int)col_breakdown[0], (int)col_breakdown[1], (int)col_breakdown[2],
                               (int)col_converged[0], (int)col_converged[1], (int)col_converged[2],
                               rz_glob[0], rz_glob[1], rz_glob[2], cg1_tol[0], cg1_tol[1], cg1_tol[2]);
                        fflush(stdout);
                    }
                    endrun(90002902);
                }
            }
#ifdef HYDRO_FACE_CLOSURE_PROFILE
            const double r1_tot = r1_init_glob[0] + r1_init_glob[1] + r1_init_glob[2];
            const double rz_tot = DMAX(rz_final_prof[0], 0.0) + DMAX(rz_final_prof[1], 0.0) + DMAX(rz_final_prof[2], 0.0);
            prof_lam_rel_res = (r1_tot > 0.0) ? sqrt(rz_tot / r1_tot) : 0.0;
#endif
        }

        if(!need_retry) {
            /* Write final Lambda back to CellP ONCE! */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(int aa = 0; aa < n_rows; aa++) {
                const int i = rows[aa];
                for(int ka = 0; ka < 3; ka++)
                    for(int kb = 0; kb < 3; kb++)
                        CellP[i].FaceClosureLambda[ka][kb] = (ka < FC_D && kb < FC_D)
                            ? lam_x[(size_t)aa * FC_D2 + ka * FC_D + kb] : 0.0;
            }
        }
#ifdef HYDRO_FACE_CLOSURE_PROFILE
        const double t_after_lam_solve = MPI_Wtime();
        t_lam_solve = t_after_lam_solve - t_after_lam_setup;
#endif
        } /* if(!need_retry) after fc_cg1_warm */
    }
    if(need_retry) {
        for(int i = 0; i < N_gas; i++) {
            if(P[i].Type == 0) {
                for(int k = 0; k < 3; k++) CellP[i].FaceClosurePhi[k] = warm_phi_init[3 * i + k];
                for(int ka = 0; ka < 3; ka++)
                    for(int kb = 0; kb < 3; kb++)
                        CellP[i].FaceClosureLambda[ka][kb] = warm_lam_init[9 * i + 3 * ka + kb];
            }
        }
        if(attempt == 1) {
            if(ThisTask == 0) { printf("FACE_CLOSURE ERROR: corridor ghost pool epoch changed repeatedly during Step 3\n"); fflush(stdout); }
            endrun(90002904);
        }
        continue;
    }
#else
    /* 0th-order only (no HYDRO_DUAL_MOMENT_CLOSURE): approximate fixed-sweep damped Jacobi on flat arrays. */
    const char *fc_mode_label = "approx_m0_jacobi";
    {
        /* Zero owned prefix of persistent phi_p so cold start never leaks stale values from a prior step. */
        if(n_rows > 0) std::fill(phi_p.begin(), phi_p.begin() + (size_t)n_rows * FC_D, 0.0);
        std::vector<double> phi_next((size_t)DMAX(n_rows, 1) * FC_D, 0.0);
        const int n_hops = (HYDRO_FACE_CLOSURE_HOPS);
        const double omega = 0.65;
        for(int hop = 0; hop < n_hops; hop++) {
            if(hop > 0) {
                if(!fc_refresh_flat_ghosts_checked("face_closure_hop", p2c.data(), NumPart, phi_p.data(), FC_D * sizeof(double), pool_epoch0, ghost_epoch0)) {
                    need_retry = true; break;
                }
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(int aa = 0; aa < n_rows; aa++) {
                const double diag = c_D[aa];
                if(!(diag > 0.0)) {
                    for(int k = 0; k < FC_D; k++) phi_next[(size_t)aa * FC_D + k] = 0.0;
                    continue;
                }
                double rx[FC_D];
                for(int k = 0; k < FC_D; k++) rx[k] = c_R0[(size_t)aa * FC_D + k];
                const double *pi = &phi_p[(size_t)aa * FC_D];
                if(hop > 0) {
                    for(int64_t ee = c_off[aa]; ee < c_off[aa + 1]; ee++) {
                        const FcPhiEdgeD &ed = c_phi_d[ee];
                        const double *pj = &phi_p[(size_t)ed.j * FC_D];
                        for(int k = 0; k < FC_D; k++) rx[k] -= ed.w * (pi[k] - pj[k]);
                    }
                }
                const double inv_d = omega / diag;
                for(int k = 0; k < FC_D; k++) phi_next[(size_t)aa * FC_D + k] = pi[k] + inv_d * rx[k];
            }
            if(!fc_check_finite_flat(phi_next, n_rows, FC_D)) {
                if(ThisTask == 0) {
                    printf("FACE_CLOSURE ERROR: non-finite Phi in approximate m0 Jacobi step=%d hop=%d\n",
                           (int)All.NumCurrentTiStep, hop);
                    fflush(stdout);
                }
                endrun(90002903);
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(int aa = 0; aa < n_rows; aa++) {
                for(int k = 0; k < FC_D; k++) phi_p[(size_t)aa * FC_D + k] = phi_next[(size_t)aa * FC_D + k];
            }
        }
        if(!need_retry && !fc_refresh_flat_ghosts_checked("post_face_closure_p", p2c.data(), NumPart, phi_p.data(), FC_D * sizeof(double), pool_epoch0, ghost_epoch0)) {
            need_retry = true;
        }
        if(!need_retry) {
#ifdef _OPENMP
#pragma omp parallel for reduction(max:max_before,max_after) schedule(static)
#endif
            for(int aa = 0; aa < n_rows; aa++) {
                const int i = rows[aa];
                for(int k = 0; k < FC_D; k++) CellP[i].FaceClosurePhi[k] = phi_p[(size_t)aa * FC_D + k];
                for(int k = FC_D; k < 3; k++) CellP[i].FaceClosurePhi[k] = 0.0;
                const double diag = c_D[aa];
                if(!(diag > 0.0)) { CellP[i].FaceClosureError = 0.0; continue; }
                double rx[FC_D], r0_sq = 0.0, r1_sq = 0.0;
                for(int k = 0; k < FC_D; k++) { rx[k] = c_R0[(size_t)aa * FC_D + k]; r0_sq += rx[k] * rx[k]; }
                const double *pi = &phi_p[(size_t)aa * FC_D];
                for(int64_t ee = c_off[aa]; ee < c_off[aa + 1]; ee++) {
                    const FcPhiEdgeD &ed = c_phi_d[ee];
                    const double *pj = &phi_p[(size_t)ed.j * FC_D];
                    for(int k = 0; k < FC_D; k++) rx[k] -= ed.w * (pi[k] - pj[k]);
                }
                for(int k = 0; k < FC_D; k++) r1_sq += rx[k] * rx[k];
                const double b0 = sqrt(r0_sq) / diag;
                const double b1 = sqrt(r1_sq) / diag;
                if((double)CellP[i].ConditionNumber < 0.8 * (double)CONDITION_NUMBER_DANGER) CellP[i].FaceClosureError = b1;
                else if(b1 > CellP[i].FaceClosureError) CellP[i].FaceClosureError = b1;
                if(b0 > max_before) max_before = b0;
                if(b1 > max_after) max_after = b1;
            }
        }
    }
    if(need_retry) {
        if(attempt == 1) {
            if(ThisTask == 0) { printf("FACE_CLOSURE ERROR: corridor ghost pool epoch changed repeatedly during m0 projection\n"); fflush(stdout); }
            endrun(90002904);
        }
        continue;
    }
#endif

    /* Single compact 104-byte ghost sync of {FaceClosurePhi, FaceClosureLambda, FaceClosureError}
     * for downstream hydro_force_loop (replaces full 952-byte P+CellP refresh). */
    if(NTask > 1) {
#ifdef HYDRO_FACE_CLOSURE_PROFILE
        const double tgl2 = MPI_Wtime();
#endif
        gizmo_hydro_corridor_refresh_ghost_values_compact("post_dual_moment_closure", &fc_rec_post);
#ifdef HYDRO_FACE_CLOSURE_PROFILE
        t_lam_ghost += MPI_Wtime() - tgl2;
        t_lam_solve += MPI_Wtime() - tgl2;
#endif
        if(gizmo_hydro_corridor_pool_epoch() != pool_epoch0 || ghost_provenance_epoch() != ghost_epoch0) {
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
            for(int i = 0; i < N_gas; i++) {
                if(P[i].Type == 0) {
                    for(int k = 0; k < 3; k++) CellP[i].FaceClosurePhi[k] = warm_phi_init[3 * i + k];
                    for(int ka = 0; ka < 3; ka++)
                        for(int kb = 0; kb < 3; kb++)
                            CellP[i].FaceClosureLambda[ka][kb] = warm_lam_init[9 * i + 3 * ka + kb];
                }
            }
#endif
            if(attempt == 1) {
                if(ThisTask == 0) { printf("FACE_CLOSURE ERROR: corridor ghost pool epoch changed repeatedly at post-closure sync\n"); fflush(stdout); }
                endrun(90002904);
            }
            continue;
        }
    }

#ifdef HYDRO_FACE_CLOSURE_PROFILE
    const double t_diag_start = MPI_Wtime();
#endif
    const bool do_print_diag = (All.NumCurrentTiStep <= 2 || (All.NumCurrentTiStep % 25 == 0));
    if(do_print_diag) {
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
        /* Refresh flat lam_p ghosts ONLY on print steps (1 in 25) to evaluate m1 residual. */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for(int aa = 0; aa < n_rows; aa++) {
            for(int q = 0; q < FC_D2; q++) lam_p[(size_t)aa * FC_D2 + q] = lam_x[(size_t)aa * FC_D2 + q];
        }
        if(fc_refresh_flat_ghosts_checked("fc_diag_m1", p2c.data(), NumPart, lam_p.data(), FC_D2 * sizeof(double), pool_epoch0, ghost_epoch0)) {
#ifdef _OPENMP
#pragma omp parallel for reduction(max:max_m1_after) reduction(+:sum_m1_sq,n_m1_cells) schedule(static)
#endif
            for(int aa = 0; aa < n_rows; aa++) {
                const double V_i = c_V[aa];
                if(!(V_i > 0.0)) continue;
                const double *li = &lam_p[(size_t)aa * FC_D2];
                double M1[FC_D][FC_D] = {};
                for(int64_t ee = c_off[aa]; ee < c_off[aa + 1]; ee++) {
                    const FcLamEdgeD &ed = c_lam_d[ee];
                    const double *lj = &lam_p[(size_t)ed.j * FC_D2];
                    const double *a3 = &c_A[(size_t)ee * FC_D];
                    const double *dp = &c_dp[(size_t)ee * FC_D];
                    const double r2 = c_r2[ee];
                    for(int kb = 0; kb < FC_D; kb++) {
                        double dlam = 0.0;
                        for(int ka = 0; ka < FC_D; ka++) dlam += (li[ka * FC_D + kb] - lj[ka * FC_D + kb]) * a3[ka];
                        const double dc_b = r2 * dlam;
                        for(int ka = 0; ka < FC_D; ka++) M1[ka][kb] += a3[ka] * (-0.5 * dp[kb] + dc_b);
                    }
                }
                double f2 = 0.0;
                for(int ka = 0; ka < FC_D; ka++)
                    for(int kb = 0; kb < FC_D; kb++) {
                        const double df = M1[ka][kb] - ((ka == kb) ? -V_i : 0.0);
                        f2 += df * df;
                    }
                const double m1_err = sqrt(f2) / V_i;
                if(m1_err > max_m1_after) max_m1_after = m1_err;
                sum_m1_sq += m1_err * m1_err;
                n_m1_cells++;
            }
        }
#endif
        double gb[3] = {max_before, max_after, max_m1_after}, gg[3] = {0.0, 0.0, 0.0};
        MPI_Reduce(gb, gg, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        double m1s_loc[2] = {sum_m1_sq, (double)n_m1_cells}, m1s_glob[2] = {0.0, 0.0};
        MPI_Reduce(m1s_loc, m1s_glob, 2, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        const double m1_rms = (m1s_glob[1] > 0.0) ? sqrt(m1s_glob[0] / m1s_glob[1]) : 0.0;
        if(ThisTask == 0) {
            printf("FACE_CLOSURE step=%d mode=%s m0_leak: %.3e -> %.3e  m1_err: %.3e  m1_rms: %.3e\n",
                   (int)All.NumCurrentTiStep, fc_mode_label, gg[0], gg[1], gg[2], m1_rms);
            fflush(stdout);
        }
    }

#ifdef HYDRO_FACE_CLOSURE_PROFILE
    const double t_after_diag_inner = MPI_Wtime();
    t_diag = t_after_diag_inner - t_diag_start;
#endif
    break; /* pinned-epoch solve completed cleanly */
    } /* for(int attempt = 0; attempt < 2; attempt++) */
#ifdef HYDRO_FACE_CLOSURE_PROFILE
    const double t_after_diag = MPI_Wtime();
    const bool do_print_diag = (All.NumCurrentTiStep <= 2 || (All.NumCurrentTiStep % 25 == 0));
#endif
    gpu_particles_arena_refresh_from_host(NumPart, P, CellP, "face_closure_projection");
#ifdef HYDRO_FACE_CLOSURE_PROFILE
    const double t_fc_end = MPI_Wtime();
    t_arena = t_fc_end - t_after_diag;
    const double t_total = t_fc_end - t_fc_start;
    const double cur_t[14] = {
        t_total, t_pre_ghost, t_edge_build, t_phi_solve, t_phi_ghost, t_phi_allred,
        t_G_guard, t_lam_setup, t_lam_setup_ghost, t_lam_solve, t_lam_ghost, t_lam_allred,
        t_diag, t_arena
    };
    cum_steps++;
    cum_it_phi += prof_it_phi;
    cum_it_lam += prof_it_lam;
    cum_lam_cold += prof_lam_cold;
    if(All.NumCurrentTiStep > 2) {
        cum_warm_steps++;
        cum_phi_warm_sum += prof_phi_warm_ratio;
        cum_lam_warm_sum += prof_lam_warm_ratio;
    }
    for(int q = 0; q < 14; q++) cum_t[q] += cur_t[q];
    if(do_print_diag) {
        double mean_t[14] = {0.0}, mean_cum[14] = {0.0};
        MPI_Reduce(cur_t, mean_t, 14, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(cum_t, mean_cum, 14, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        if(ThisTask == 0) {
            const double inv_nt = 1.0 / (double)NTask;
            for(int q = 0; q < 14; q++) { mean_t[q] *= inv_nt; mean_cum[q] *= inv_nt; }
            printf("FACE_CLOSURE_PROF step=%d it_phi=%d it_lam=%d phi_warm=%.3e phi_res=%.3e lam_warm=%.3e lam_res=%.3e cold=%d "
                   "tot=%.4e pre=%.4e edge=%.4e phi=%.4e(gh=%.4e,ar=%.4e) G=%.4e lset=%.4e(gh=%.4e) lam=%.4e(gh=%.4e,ar=%.4e) diag=%.4e arena=%.4e\n",
                   (int)All.NumCurrentTiStep, prof_it_phi, prof_it_lam,
                   prof_phi_warm_ratio, prof_phi_rel_res, prof_lam_warm_ratio, prof_lam_rel_res, prof_lam_cold,
                   mean_t[0], mean_t[1], mean_t[2], mean_t[3], mean_t[4], mean_t[5],
                   mean_t[6], mean_t[7], mean_t[8], mean_t[9], mean_t[10], mean_t[11],
                   mean_t[12], mean_t[13]);
            printf("FACE_CLOSURE_PROF_CUM steps=%lld avg_it_phi=%.2f avg_it_lam=%.2f cold=%lld avg_phi_warm=%.3e avg_lam_warm=%.3e "
                   "tot=%.3f pre=%.3f edge=%.3f phi=%.3f(gh=%.3f,ar=%.3f) G=%.3f lset=%.3f(gh=%.3f) lam=%.3f(gh=%.3f,ar=%.3f) diag=%.3f arena=%.3f\n",
                   cum_steps, (double)cum_it_phi / (double)cum_steps, (double)cum_it_lam / (double)cum_steps, cum_lam_cold,
                   (cum_warm_steps > 0) ? (cum_phi_warm_sum / (double)cum_warm_steps) : 0.0,
                   (cum_warm_steps > 0) ? (cum_lam_warm_sum / (double)cum_warm_steps) : 0.0,
                   mean_cum[0], mean_cum[1], mean_cum[2], mean_cum[3], mean_cum[4], mean_cum[5],
                   mean_cum[6], mean_cum[7], mean_cum[8], mean_cum[9], mean_cum[10], mean_cum[11],
                   mean_cum[12], mean_cum[13]);
            fflush(stdout);
        }
    }
#endif
#endif /* NUMDIMS >= 2 */
}

#endif /* HYDRO_EXACT_FACE_CLOSURE */
