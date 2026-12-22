#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../system/gpu_particles_arena.h"
#include "../mesh/kernel.h"
#include "../mesh/neighbor_list.h"
#include "../mesh/gpu_neighbor_list.h"
#include "compute_finitevol_faces_functions.h"
#include "hydro_corridor.h"

#ifdef HYDRO_LOG_CLOSURE_GUARDS
unsigned long long g_fc_guard_face_total = 0;
unsigned long long g_fc_guard_face_orient = 0;
unsigned long long g_fc_guard_face_mag = 0;
unsigned long long g_fc_guard_dc_taper = 0;
unsigned long long g_fc_guard_dc_cap = 0;
unsigned long long g_fc_guard_vol_total = 0;
unsigned long long g_fc_guard_vol_clamp = 0;
#endif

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

#ifdef HYDRO_DUAL_MOMENT_CLOSURE
#if (HYDRO_DUAL_MOMENT_CLOSURE + 0 == 0)
#undef HYDRO_DUAL_MOMENT_CLOSURE
#define HYDRO_DUAL_MOMENT_CLOSURE 1
#endif
#if (HYDRO_DUAL_MOMENT_CLOSURE == 2) && !defined(HYDRO_DUAL_MOMENT_LOCAL_ONLY)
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
    out[0] = S[0] * v[0] + S[3] * v[1] + S[5] * v[2];
    out[1] = S[3] * v[0] + S[1] * v[1] + S[4] * v[2];
    out[2] = S[5] * v[0] + S[4] * v[1] + S[2] * v[2];
}

static void fc_pack_phi(int idx, char *dst) {
    memcpy(dst, CellP[idx].FaceClosurePhi, sizeof(CellP[idx].FaceClosurePhi));
}
static void fc_unpack_phi(int idx, const char *src) {
    memcpy(CellP[idx].FaceClosurePhi, src, sizeof(CellP[idx].FaceClosurePhi));
}
static const struct ghost_compact_record fc_rec_phi = {
    sizeof(CellP[0].FaceClosurePhi), fc_pack_phi, fc_unpack_phi, NULL, NULL, NULL, NULL
};

static void fc_pack_lam(int idx, char *dst) {
    memcpy(dst, CellP[idx].FaceClosureLambda, sizeof(CellP[idx].FaceClosureLambda));
}
static void fc_unpack_lam(int idx, const char *src) {
    memcpy(CellP[idx].FaceClosureLambda, src, sizeof(CellP[idx].FaceClosureLambda));
}
static const struct ghost_compact_record fc_rec_lam = {
    sizeof(CellP[0].FaceClosureLambda), fc_pack_lam, fc_unpack_lam, NULL, NULL, NULL, NULL
};
#endif

void face_closure_projection_calc(void)
{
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
#endif
    gizmo_hydro_corridor_refresh_ghost_values("pre_face_closure");

    int n_eligible = 0;
    for(int i = 0; i < N_gas; i++) {
        if(P[i].Type == 0 && P[i].Mass > 0 && CellP[i].Density > 0) { n_eligible++; }
    }

#ifdef HYDRO_DUAL_MOMENT_CLOSURE
    std::vector<double> warm_phi((size_t)3 * (size_t)DMAX(N_gas, 1), 0.0);
    std::vector<double> warm_lam((size_t)9 * (size_t)DMAX(N_gas, 1), 0.0);
    for(int i = 0; i < N_gas; i++) {
        if(P[i].Type == 0) {
            for(int k = 0; k < 3; k++) {
                const double pv = CellP[i].FaceClosurePhi[k];
                warm_phi[3 * i + k] = isfinite(pv) ? pv : 0.0;
            }
            for(int ka = 0; ka < 3; ka++)
                for(int kb = 0; kb < 3; kb++) {
                    const double lv = CellP[i].FaceClosureLambda[ka][kb];
                    warm_lam[9 * i + 3 * ka + kb] = isfinite(lv) ? lv : 0.0;
                }
        }
    }
#endif

    auto fc_check_finite_rows = [](const std::vector<double> &buf, const int *r_ptr, int nr, int stride) -> bool {
        int loc_ok = 1;
        for(int aa = 0; aa < nr; aa++) {
            const int i = r_ptr[aa];
            for(int q = 0; q < stride; q++) {
                if(!isfinite(buf[(size_t)stride * (size_t)i + (size_t)q])) {
                    loc_ok = 0;
                    break;
                }
            }
            if(!loc_ok) break;
        }
        int glob_ok = loc_ok;
        if(NTask > 1) {
            MPI_Allreduce(&loc_ok, &glob_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        }
        return (glob_ok != 0);
    };

    /* Pin the corridor CSR and ghost-pool epoch for the entire solve: if any mid-solve
     * corridor refresh takes its fail-closed rebuild + republish path (reallocating
     * offsets/neighbors or re-indexing ghost slots), abort this attempt immediately
     * without dereferencing stale CSR/ghost arrays and restart once on the fresh graph. */
    for(int attempt = 0; attempt < 2; attempt++) {
    if(attempt > 0) {
        gizmo_hydro_corridor_refresh_ghost_values("pre_face_closure_retry");
    }
    const unsigned long long pool_epoch0  = gizmo_hydro_corridor_pool_epoch();
    const unsigned long long ghost_epoch0 = ghost_provenance_epoch();
    auto fc_refresh_checked = [&](const char *stage, const struct ghost_compact_record *rec) -> bool {
        if(NTask <= 1) return true;
        if(rec != NULL) {
            gizmo_hydro_corridor_refresh_ghost_values_compact(stage, rec);
        } else {
            gizmo_hydro_corridor_refresh_ghost_values(stage);
        }
        /* Both epochs mutate only inside collective calls across MPI_COMM_WORLD,
         * so all ranks agree without an extra collective on the fast path. */
        return (gizmo_hydro_corridor_pool_epoch() == pool_epoch0
                && ghost_provenance_epoch() == ghost_epoch0);
    };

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

    const int64_t n_cand = (n_rows > 0 && offsets != NULL) ? offsets[n_rows] : 0;
    std::vector<double> edge_w((size_t)DMAX(n_cand, (int64_t)1), 0.0);
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
    std::vector<double> edge_A((size_t)3 * (size_t)DMAX(n_cand, (int64_t)1), 0.0);
    std::vector<double> edge_dp((size_t)3 * (size_t)DMAX(n_cand, (int64_t)1), 0.0);
    std::vector<double> edge_r2((size_t)DMAX(n_cand, (int64_t)1), 0.0);
#endif
    std::vector<double> R0((size_t)3 * (size_t)DMAX(N_gas, 1), 0.0);
    std::vector<double> D((size_t)DMAX(N_gas, 1), 0.0);
    bool need_retry = false;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int i = 0; i < NumPart; i++) {
        if(P[i].Type == 0) {
            CellP[i].FaceClosurePhi[0] = 0.0;
            CellP[i].FaceClosurePhi[1] = 0.0;
            CellP[i].FaceClosurePhi[2] = 0.0;
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
            for(int ka = 0; ka < 3; ka++) {
                for(int kb = 0; kb < 3; kb++) {
                    CellP[i].FaceClosureG[ka][kb] = (ka == kb) ? 1.0 : 0.0;
                    CellP[i].FaceClosureLambda[ka][kb] = 0.0;
                }
            }
#endif
        }
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
    for(int aa = 0; aa < n_rows; aa++) {
        const int i = rows[aa];
        if(P[i].Type != 0 || P[i].Mass <= 0 || CellP[i].Density <= 0) continue;
        const double V_i = P[i].Mass / CellP[i].Density;
        const double psize_i = fc_particle_size(V_i);
        const double h_i = P[i].KernelRadius;
        const double cnumcrit2 = ((double)CONDITION_NUMBER_DANGER) * ((double)CONDITION_NUMBER_DANGER)
                                 - CellP[i].ConditionNumber * CellP[i].ConditionNumber;
        double hinv_i = 0, hinv3_i = 0, hinv4_i = 0;
        kernel_hinv(h_i, &hinv_i, &hinv3_i, &hinv4_i);

        double rx = 0.0, ry = 0.0, rz = 0.0, diag = 0.0;
        for(int64_t nn = offsets[aa]; nn < offsets[aa + 1]; nn++) {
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
            edge_w[nn] = A_norm;
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
            edge_A[3 * nn + 0] = A_vec[0];
            edge_A[3 * nn + 1] = A_vec[1];
            edge_A[3 * nn + 2] = A_vec[2];
            edge_dp[3 * nn + 0] = kernel.dp[0];
            edge_dp[3 * nn + 1] = kernel.dp[1];
            edge_dp[3 * nn + 2] = kernel.dp[2];
            edge_r2[nn] = r2;
#endif
            rx += A_vec[0];
            ry += A_vec[1];
            rz += A_vec[2];
            diag += A_norm;
        }
        R0[3 * i + 0] = rx;
        R0[3 * i + 1] = ry;
        R0[3 * i + 2] = rz;
        D[i] = diag;
    }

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
        // Warm-start phi_acc from previous step's FaceClosurePhi!
        std::vector<double> phi_acc = warm_phi;
        for(int aa = 0; aa < n_rows; aa++) {
            const int i = rows[aa];
            for(int k = 0; k < 3; k++) CellP[i].FaceClosurePhi[k] = phi_acc[3 * i + k];
        }
#ifdef HYDRO_DUAL_MOMENT_LOCAL_ONLY
        if(All.NumCurrentTiStep > 2) {
            /* Approximate fixed-sweep damped Jacobi (not driven to a residual tolerance). */
            const int n_hops0 = (HYDRO_FACE_CLOSURE_HOPS);
            const double omega0 = 0.72;
            for(int hop = 0; hop < n_hops0; hop++) {
                if(!fc_refresh_checked("fc_loc0_hop", &fc_rec_phi)) { need_retry = true; break; }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for(int aa = 0; aa < n_rows; aa++) {
                    const int i = rows[aa];
                    const double dg = D[i];
                    if(!(dg > 0.0)) continue;
                    const double px = CellP[i].FaceClosurePhi[0];
                    const double py = CellP[i].FaceClosurePhi[1];
                    const double pz = CellP[i].FaceClosurePhi[2];
                    double rx = R0[3 * i + 0], ry = R0[3 * i + 1], rz = R0[3 * i + 2];
                    for(int64_t nn = offsets[aa]; nn < offsets[aa + 1]; nn++) {
                        const double w = edge_w[nn];
                        if(w <= 0.0) continue;
                        const int j = neighbors[nn];
                        rx -= w * (px - CellP[j].FaceClosurePhi[0]);
                        ry -= w * (py - CellP[j].FaceClosurePhi[1]);
                        rz -= w * (pz - CellP[j].FaceClosurePhi[2]);
                    }
                    const double inv_d = omega0 / dg;
                    phi_acc[3 * i + 0] = px + inv_d * rx;
                    phi_acc[3 * i + 1] = py + inv_d * ry;
                    phi_acc[3 * i + 2] = pz + inv_d * rz;
                }
                if(!fc_check_finite_rows(phi_acc, rows, n_rows, 3)) {
                    if(ThisTask == 0) {
                        printf("FACE_CLOSURE ERROR: non-finite Phi in approximate Jacobi step=%d hop=%d\n",
                               (int)All.NumCurrentTiStep, hop);
                        fflush(stdout);
                    }
                    endrun(90002903);
                }
                for(int aa = 0; aa < n_rows; aa++) {
                    const int i = rows[aa];
                    for(int k = 0; k < 3; k++) CellP[i].FaceClosurePhi[k] = phi_acc[3 * i + k];
                }
            }
            if(!need_retry && !fc_refresh_checked("fc_loc0_done", &fc_rec_phi)) { need_retry = true; }
        } else
#endif
        {
        if(!fc_refresh_checked("fc_cg0_warm", &fc_rec_phi)) { need_retry = true; }
        if(!need_retry) {
        std::vector<double> r_cg = R0;
        double r0_norm2_loc = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:r0_norm2_loc) schedule(static)
#endif
        for(int aa = 0; aa < n_rows; aa++) {
            const int i = rows[aa];
            const double dg = D[i];
            if(!(dg > 0.0)) continue;
            for(int k = 0; k < 3; k++) r0_norm2_loc += (R0[3 * i + k] * R0[3 * i + k]) / dg;
            const double px = CellP[i].FaceClosurePhi[0];
            const double py = CellP[i].FaceClosurePhi[1];
            const double pz = CellP[i].FaceClosurePhi[2];
            double ax = 0.0, ay = 0.0, az = 0.0;
            for(int64_t nn = offsets[aa]; nn < offsets[aa + 1]; nn++) {
                const double w = edge_w[nn];
                if(w <= 0.0) continue;
                const int j = neighbors[nn];
                ax += w * (px - CellP[j].FaceClosurePhi[0]);
                ay += w * (py - CellP[j].FaceClosurePhi[1]);
                az += w * (pz - CellP[j].FaceClosurePhi[2]);
            }
            r_cg[3 * i + 0] -= ax;
            r_cg[3 * i + 1] -= ay;
            r_cg[3 * i + 2] -= az;
        }
        double r0_norm2_glob = 0.0;
        MPI_Allreduce(&r0_norm2_loc, &r0_norm2_glob, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#ifdef HYDRO_FACE_CLOSURE_FAST_CAP
        const bool cg0_exact_required = (All.NumCurrentTiStep <= 2);
        const int cap0_scale = IMAX(18, (int)((HYDRO_FACE_CLOSURE_FAST_CAP) * 2 / 3));
        const int max_cg0 = cg0_exact_required ? IMAX(200, 4 * cap0_scale) : cap0_scale;
        const double cg0_tol = 1e-8 * r0_norm2_glob;
#else
        const bool cg0_exact_required = true;
        const double n_lin0 = pow(DMAX((double)All.TotN_gas, 1.0), 1.0 / (double)NUMDIMS);
        const int cap0_scale = (int)DMAX(24.0, 0.75 * n_lin0);
        const int max_cg0 = IMAX(200, 4 * cap0_scale);
        const double cg0_tol = 1e-9 * r0_norm2_glob; // squared-norm tol -> relative residual <= 3.2e-5!
#endif
        const double pAp0_floor = 1e-32 * DMAX(r0_norm2_glob, 1e-300);

        std::vector<double> z_cg((size_t)3 * (size_t)DMAX(N_gas, 1), 0.0);
        std::vector<double> p_cg((size_t)3 * (size_t)DMAX(NumPart, 1), 0.0);
        std::vector<double> Ap_cg((size_t)3 * (size_t)DMAX(N_gas, 1), 0.0);
        double rz_loc = 0.0;
        for(int aa = 0; aa < n_rows; aa++) {
            const int i = rows[aa];
            const double dg = D[i];
            if(!(dg > 0.0)) continue;
            for(int k = 0; k < 3; k++) {
                z_cg[3 * i + k] = r_cg[3 * i + k] / dg;
                p_cg[3 * i + k] = z_cg[3 * i + k];
                CellP[i].FaceClosurePhi[k] = p_cg[3 * i + k];
                rz_loc += r_cg[3 * i + k] * z_cg[3 * i + k];
            }
        }
        double rz_glob = 0.0;
        MPI_Allreduce(&rz_loc, &rz_glob, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        bool cg0_converged = isfinite(rz_glob) && (rz_glob <= cg0_tol);
        bool cg0_breakdown = !isfinite(rz_glob) || !isfinite(r0_norm2_glob);
        int cg0_iters = 0;
        for(int it = 0; it < max_cg0 && !cg0_converged && !cg0_breakdown; it++) {
            if(!fc_refresh_checked("fc_cg0_p", &fc_rec_phi)) { need_retry = true; break; }
            double pAp_loc = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:pAp_loc) schedule(static)
#endif
            for(int aa = 0; aa < n_rows; aa++) {
                const int i = rows[aa];
                double ax = 0.0, ay = 0.0, az = 0.0;
                const double px = CellP[i].FaceClosurePhi[0];
                const double py = CellP[i].FaceClosurePhi[1];
                const double pz = CellP[i].FaceClosurePhi[2];
                for(int64_t nn = offsets[aa]; nn < offsets[aa + 1]; nn++) {
                    const double w = edge_w[nn];
                    if(w <= 0.0) continue;
                    const int j = neighbors[nn];
                    ax += w * (px - CellP[j].FaceClosurePhi[0]);
                    ay += w * (py - CellP[j].FaceClosurePhi[1]);
                    az += w * (pz - CellP[j].FaceClosurePhi[2]);
                }
                Ap_cg[3 * i + 0] = ax;
                Ap_cg[3 * i + 1] = ay;
                Ap_cg[3 * i + 2] = az;
                pAp_loc += px * ax + py * ay + pz * az;
            }
            double pAp_glob = 0.0;
            MPI_Allreduce(&pAp_loc, &pAp_glob, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            if(!isfinite(pAp_glob) || pAp_glob <= pAp0_floor) { cg0_breakdown = true; break; }
            const double alpha = rz_glob / pAp_glob;
            if(!isfinite(alpha)) { cg0_breakdown = true; break; }
            double rz_new_loc = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(int aa = 0; aa < n_rows; aa++) {
                const int i = rows[aa];
                const double dg = D[i];
                if(!(dg > 0.0)) continue;
                for(int k = 0; k < 3; k++) {
                    const int m = 3 * i + k;
                    phi_acc[m] += alpha * CellP[i].FaceClosurePhi[k];
                    r_cg[m] -= alpha * Ap_cg[m];
                    z_cg[m] = r_cg[m] / dg;
                }
            }
            for(int aa = 0; aa < n_rows; aa++) {
                const int i = rows[aa];
                for(int k = 0; k < 3; k++) {
                    const int m = 3 * i + k;
                    rz_new_loc += r_cg[m] * z_cg[m];
                }
            }
            double rz_new_glob = 0.0;
            MPI_Allreduce(&rz_new_loc, &rz_new_glob, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            cg0_iters = it + 1;
            if(!isfinite(rz_new_glob)) { cg0_breakdown = true; break; }
            if(rz_new_glob <= cg0_tol) { rz_glob = rz_new_glob; cg0_converged = true; break; }
            const double beta = rz_new_glob / rz_glob;
            if(!isfinite(beta)) { cg0_breakdown = true; break; }
            for(int aa = 0; aa < n_rows; aa++) {
                const int i = rows[aa];
                for(int k = 0; k < 3; k++) {
                    const int m = 3 * i + k;
                    CellP[i].FaceClosurePhi[k] = z_cg[m] + beta * CellP[i].FaceClosurePhi[k];
                }
            }
            rz_glob = rz_new_glob;
        }
        if(!need_retry) {
            const bool phi_finite = fc_check_finite_rows(phi_acc, rows, n_rows, 3);
            if(!phi_finite || (cg0_exact_required && (cg0_breakdown || !cg0_converged))) {
                if(ThisTask == 0) {
                    printf("FACE_CLOSURE ERROR: 0th-moment CG failed at step=%d (iters=%d/%d finite=%d breakdown=%d converged=%d rz=%.3e tol=%.3e r0=%.3e)\n",
                           (int)All.NumCurrentTiStep, cg0_iters, max_cg0, (int)phi_finite, (int)cg0_breakdown,
                           (int)cg0_converged, rz_glob, cg0_tol, r0_norm2_glob);
                    fflush(stdout);
                }
                endrun(90002901);
            }
            for(int aa = 0; aa < n_rows; aa++) {
                const int i = rows[aa];
                for(int k = 0; k < 3; k++) CellP[i].FaceClosurePhi[k] = phi_acc[3 * i + k];
            }
            if(!fc_refresh_checked("fc_cg0_done", &fc_rec_phi)) { need_retry = true; }
        }
        }
        }
    }
    if(need_retry) {
        if(!reuse_all) { gpu_ngb_list_free(&private_dev); free_neighbor_list(&private_list); }
        for(int i = 0; i < N_gas; i++) {
            if(P[i].Type == 0) {
                for(int k = 0; k < 3; k++) CellP[i].FaceClosurePhi[k] = warm_phi[3 * i + k];
                for(int ka = 0; ka < 3; ka++)
                    for(int kb = 0; kb < 3; kb++)
                        CellP[i].FaceClosureLambda[ka][kb] = warm_lam[9 * i + 3 * ka + kb];
            }
        }
        if(attempt == 1) {
            if(ThisTask == 0) { printf("FACE_CLOSURE ERROR: corridor ghost pool epoch changed repeatedly during Step 1\n"); fflush(stdout); }
            endrun(90002904);
        }
        continue;
    }

    /* =========================================================================
     * STEP 2: Update closed edge_A and apply box-compatible 3x3 affine matrix G
     *         so sum_i sum_j A_ij (x) (-0.5 * dp_ij) == -V_glob * I!
     * ========================================================================= */
    double B_loc[9] = {0}, B_glob[9] = {0};
    double V_loc = 0.0, V_glob = 0.0;
    for(int aa = 0; aa < n_rows; aa++) {
        const int i = rows[aa];
        if(P[i].Type != 0 || P[i].Mass <= 0 || CellP[i].Density <= 0) continue;
        V_loc += (double)P[i].Mass / (double)CellP[i].Density;
        const double px = CellP[i].FaceClosurePhi[0];
        const double py = CellP[i].FaceClosurePhi[1];
        const double pz = CellP[i].FaceClosurePhi[2];
        for(int64_t nn = offsets[aa]; nn < offsets[aa + 1]; nn++) {
            const double w = edge_w[nn];
            if(w <= 0.0) continue;
            const int j = neighbors[nn];
            const double ax_orig = edge_A[3 * nn + 0];
            const double ay_orig = edge_A[3 * nn + 1];
            const double az_orig = edge_A[3 * nn + 2];
            const double ax_new = ax_orig - w * (px - CellP[j].FaceClosurePhi[0]);
            const double ay_new = ay_orig - w * (py - CellP[j].FaceClosurePhi[1]);
            const double az_new = az_orig - w * (pz - CellP[j].FaceClosurePhi[2]);
            /* Accumulate global M_box from closed faces before applying G and the final guard
             * so the guard runs AFTER G, matching hydro_core_meshless_functions.h identically. */
            const double a_tmp[3] = {ax_new, ay_new, az_new};
            for(int ka = 0; ka < 3; ka++) {
                for(int kb = 0; kb < 3; kb++) {
                    B_loc[3 * ka + kb] += -0.5 * a_tmp[ka] * edge_dp[3 * nn + kb];
                }
            }
        }
    }
    MPI_Allreduce(B_loc, B_glob, 9, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&V_loc, &V_glob, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    double G_mat[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
#ifdef BOX_PERIODIC
    if(V_glob > 0.0) {
#if (NUMDIMS == 1)
        const double det_scale = V_glob;
        if(fabs(B_glob[0]) > 1e-20 * det_scale) {
            G_mat[0][0] = -V_glob / B_glob[0];
        }
#elif (NUMDIMS == 2)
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
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int aa = 0; aa < n_rows; aa++) {
        const int i = rows[aa];
        const double px = CellP[i].FaceClosurePhi[0];
        const double py = CellP[i].FaceClosurePhi[1];
        const double pz = CellP[i].FaceClosurePhi[2];
        for(int64_t nn = offsets[aa]; nn < offsets[aa + 1]; nn++) {
            const double w = edge_w[nn];
            if(w <= 0.0) continue;
            const int j = neighbors[nn];
            const double ax_orig = edge_A[3 * nn + 0];
            const double ay_orig = edge_A[3 * nn + 1];
            const double az_orig = edge_A[3 * nn + 2];
            const double a0 = ax_orig - w * (px - CellP[j].FaceClosurePhi[0]);
            const double a1 = ay_orig - w * (py - CellP[j].FaceClosurePhi[1]);
            const double a2 = az_orig - w * (pz - CellP[j].FaceClosurePhi[2]);
            double ax_new = G_mat[0][0] * a0 + G_mat[0][1] * a1 + G_mat[0][2] * a2;
            double ay_new = G_mat[1][0] * a0 + G_mat[1][1] * a1 + G_mat[1][2] * a2;
            double az_new = G_mat[2][0] * a0 + G_mat[2][1] * a1 + G_mat[2][2] * a2;
            /* Apply pairwise-symmetric face-orientation & magnitude guard AFTER G,
             * matching hydro_core_meshless_functions.h identically! */
            const double norm_new = sqrt(ax_new * ax_new + ay_new * ay_new + az_new * az_new);
            const double dot_orig = ax_new * ax_orig + ay_new * ay_orig + az_new * az_orig;
            if(dot_orig <= 0.1 * w * norm_new) {
                ax_new = 0.1 * ax_orig;
                ay_new = 0.1 * ay_orig;
                az_new = 0.1 * az_orig;
            } else if(norm_new > 2.5 * w) {
                const double sc_a = (2.5 * w) / norm_new;
                ax_new *= sc_a;
                ay_new *= sc_a;
                az_new *= sc_a;
            }
            edge_A[3 * nn + 0] = ax_new;
            edge_A[3 * nn + 1] = ay_new;
            edge_A[3 * nn + 2] = az_new;
        }
    }

    /* =========================================================================
     * STEP 3: Simultaneous 3-RHS Block-Preconditioned CG for 1st-order shared
     *         centroid tensor Lambda_i[3][3]:
     *         sum_j A_ij (x) (c_ij - x_i) == -V_i * I !
     *         (All 3 coordinates b=0,1,2 solved simultaneously in ONE ghost refresh per iter!)
     * ========================================================================= */
    {
        std::vector<double> binv((size_t)6 * (size_t)DMAX(N_gas, 1), 0.0);
        std::vector<double> R1((size_t)9 * (size_t)DMAX(N_gas, 1), 0.0); // [9*i + 3*ka + kb]
        std::vector<double> Z1((size_t)9 * (size_t)DMAX(N_gas, 1), 0.0);
        std::vector<double> Ap1((size_t)9 * (size_t)DMAX(N_gas, 1), 0.0);
        std::vector<double> lam_acc = warm_lam;
        /* Subtract global box mean from warm_lam so nullspace constant drift never accumulates,
         * and reset warm_lam to zero if the warm-start residual exceeds the cold-start residual! */
        {
            double wl_loc[9] = {0}, wl_glob[9] = {0};
            long long nw_loc = n_rows, nw_glob = 0;
            for(int aa = 0; aa < n_rows; aa++) {
                const int i = rows[aa];
                for(int q = 0; q < 9; q++) wl_loc[q] += lam_acc[9 * i + q];
            }
            MPI_Allreduce(wl_loc, wl_glob, 9, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(&nw_loc, &nw_glob, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
            if(nw_glob > 0) {
                for(int aa = 0; aa < n_rows; aa++) {
                    const int i = rows[aa];
                    for(int q = 0; q < 9; q++) lam_acc[9 * i + q] -= wl_glob[q] / (double)nw_glob;
                }
            }
        }
        for(int aa = 0; aa < n_rows; aa++) {
            const int i = rows[aa];
            for(int ka = 0; ka < 3; ka++)
                for(int kb = 0; kb < 3; kb++)
                    CellP[i].FaceClosureLambda[ka][kb] = lam_acc[9 * i + 3 * ka + kb];
        }
        if(!fc_refresh_checked("fc_cg1_warm", &fc_rec_lam)) { need_retry = true; }
        if(!need_retry) {

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for(int aa = 0; aa < n_rows; aa++) {
            const int i = rows[aa];
            if(P[i].Type != 0 || P[i].Mass <= 0 || CellP[i].Density <= 0) continue;
            const double V_i = (double)P[i].Mass / (double)CellP[i].Density;
            double bdiag[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            double rhs[9] = {0.0};
            for(int kd = 0; kd < NUMDIMS; kd++) rhs[4 * kd] = -V_i;
            double tr_b = 0.0;
            for(int64_t nn = offsets[aa]; nn < offsets[aa + 1]; nn++) {
                if(edge_w[nn] <= 0.0) continue;
                const double ax = edge_A[3 * nn + 0], ay = edge_A[3 * nn + 1], az = edge_A[3 * nn + 2];
                const double dx = edge_dp[3 * nn + 0], dy = edge_dp[3 * nn + 1], dz = edge_dp[3 * nn + 2];
                const double r2 = edge_r2[nn];
                bdiag[0] += r2 * ax * ax;
                bdiag[1] += r2 * ay * ay;
                bdiag[2] += r2 * az * az;
                bdiag[3] += r2 * ax * ay;
                bdiag[4] += r2 * ay * az;
                bdiag[5] += r2 * ax * az;
                tr_b += r2 * (ax * ax + ay * ay + az * az);
                const double a3[3] = {ax, ay, az}, d3[3] = {dx, dy, dz};
                for(int ka = 0; ka < 3; ka++)
                    for(int kb = 0; kb < 3; kb++)
                        rhs[3 * ka + kb] -= (-0.5 * a3[ka] * d3[kb]);
            }
            /* Regularize degenerate / slotted 3x3 block preconditioner when all faces of a compressed
             * shock cell align along one axis (det(bdiag) -> 0 while tr(bdiag) > 0), preventing
             * 1e+12 preconditioner blow-up in Jacobi / CG! */
            const double reg_b = (tr_b > 0.0) ? (1e-3 * tr_b / (double)NUMDIMS) : 1.0;
            for(int kd = 0; kd < NUMDIMS; kd++) bdiag[kd] += reg_b;
            for(int kd = NUMDIMS; kd < 3; kd++) bdiag[kd] += 1.0;
            fc_invert_sym3(bdiag, &binv[6 * i]);
            for(int q = 0; q < 9; q++) R1[9 * i + q] = rhs[q];
        }

        // Remove tiny round-off mean from R1 across box so CG stays strictly in range(L)
        double mean_loc[9] = {0}, mean_glob[9] = {0};
        long long n_loc = n_rows, n_glob = 0;
        for(int aa = 0; aa < n_rows; aa++) {
            const int i = rows[aa];
            for(int q = 0; q < 9; q++) mean_loc[q] += R1[9 * i + q];
        }
        MPI_Allreduce(mean_loc, mean_glob, 9, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&n_loc, &n_glob, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        if(n_glob > 0) {
            for(int aa = 0; aa < n_rows; aa++) {
                const int i = rows[aa];
                for(int q = 0; q < 9; q++) R1[9 * i + q] -= mean_glob[q] / (double)n_glob;
            }
        }

        // If warm_lam increases the preconditioned residual norm (e.g. after strong shock motion),
        // cold-start from Lambda = 0 so stale shock potentials never amplify!
        {
            double rw_loc = 0.0, r0_loc = 0.0, norms_l[2], norms_g[2] = {0, 0};
            for(int aa = 0; aa < n_rows; aa++) {
                const int i = rows[aa];
                double ap_w[9] = {0};
                for(int64_t nn = offsets[aa]; nn < offsets[aa + 1]; nn++) {
                    if(edge_w[nn] <= 0.0) continue;
                    const int j = neighbors[nn];
                    const double r2 = edge_r2[nn];
                    const double a3[3] = {edge_A[3 * nn + 0], edge_A[3 * nn + 1], edge_A[3 * nn + 2]};
                    for(int kb = 0; kb < 3; kb++) {
                        double dlam_dot_A = 0.0;
                        for(int ka = 0; ka < 3; ka++) {
                            dlam_dot_A += ((double)CellP[i].FaceClosureLambda[ka][kb] - (double)CellP[j].FaceClosureLambda[ka][kb]) * a3[ka];
                        }
                        const double dc_b = r2 * dlam_dot_A;
                        for(int ka = 0; ka < 3; ka++) ap_w[3 * ka + kb] += a3[ka] * dc_b;
                    }
                }
                for(int kb = 0; kb < 3; kb++) {
                    const double rv0[3] = {R1[9 * i + 0 + kb], R1[9 * i + 3 + kb], R1[9 * i + 6 + kb]};
                    const double rvw[3] = {rv0[0] - ap_w[0 + kb], rv0[1] - ap_w[3 + kb], rv0[2] - ap_w[6 + kb]};
                    double zv0[3], zvw[3];
                    fc_sym_matvec(&binv[6 * i], rv0, zv0);
                    fc_sym_matvec(&binv[6 * i], rvw, zvw);
                    for(int ka = 0; ka < 3; ka++) {
                        r0_loc += rv0[ka] * zv0[ka];
                        rw_loc += rvw[ka] * zvw[ka];
                    }
                }
            }
            norms_l[0] = r0_loc; norms_l[1] = rw_loc;
            MPI_Allreduce(norms_l, norms_g, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            if(!(norms_g[1] <= 1.05 * norms_g[0]) || !isfinite(norms_g[1])) {
                std::fill(lam_acc.begin(), lam_acc.end(), 0.0);
                for(int i = 0; i < NumPart; i++) {
                    if(P[i].Type == 0) {
                        for(int ka = 0; ka < 3; ka++)
                            for(int kb = 0; kb < 3; kb++)
                                CellP[i].FaceClosureLambda[ka][kb] = 0.0;
                    }
                }
            }
        }

#ifdef HYDRO_DUAL_MOMENT_LOCAL_ONLY
        if(All.NumCurrentTiStep > 2) {
            /* Approximate fixed-sweep damped block-Jacobi (not driven to a residual tolerance). */
            const int n_hops1 = (HYDRO_FACE_CLOSURE_HOPS);
            const double omega1 = 0.50;
            for(int hop = 0; hop < n_hops1; hop++) {
                if(hop > 0 && !fc_refresh_checked("fc_loc1_hop", &fc_rec_lam)) { need_retry = true; break; }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for(int aa = 0; aa < n_rows; aa++) {
                    const int i = rows[aa];
                    double ap_w[9] = {0};
                    for(int64_t nn = offsets[aa]; nn < offsets[aa + 1]; nn++) {
                        if(edge_w[nn] <= 0.0) continue;
                        const int j = neighbors[nn];
                        const double r2 = edge_r2[nn];
                        const double a3[3] = {edge_A[3 * nn + 0], edge_A[3 * nn + 1], edge_A[3 * nn + 2]};
                        for(int kb = 0; kb < 3; kb++) {
                            double dlam_dot_A = 0.0;
                            for(int ka = 0; ka < 3; ka++) {
                                dlam_dot_A += ((double)CellP[i].FaceClosureLambda[ka][kb] - (double)CellP[j].FaceClosureLambda[ka][kb]) * a3[ka];
                            }
                            const double dc_b = r2 * dlam_dot_A;
                            for(int ka = 0; ka < 3; ka++) ap_w[3 * ka + kb] += a3[ka] * dc_b;
                        }
                    }
                    for(int kb = 0; kb < 3; kb++) {
                        const double rv[3] = {
                            R1[9 * i + 0 + kb] - ap_w[0 + kb],
                            R1[9 * i + 3 + kb] - ap_w[3 + kb],
                            R1[9 * i + 6 + kb] - ap_w[6 + kb]
                        };
                        double zv[3];
                        fc_sym_matvec(&binv[6 * i], rv, zv);
                        for(int ka = 0; ka < 3; ka++) {
                            lam_acc[9 * i + 3 * ka + kb] = (double)CellP[i].FaceClosureLambda[ka][kb] + omega1 * zv[ka];
                        }
                    }
                }
                if(!fc_check_finite_rows(lam_acc, rows, n_rows, 9)) {
                    if(ThisTask == 0) {
                        printf("FACE_CLOSURE ERROR: non-finite Lambda in approximate Jacobi step=%d hop=%d\n",
                               (int)All.NumCurrentTiStep, hop);
                        fflush(stdout);
                    }
                    endrun(90002903);
                }
                for(int aa = 0; aa < n_rows; aa++) {
                    const int i = rows[aa];
                    for(int ka = 0; ka < 3; ka++)
                        for(int kb = 0; kb < 3; kb++)
                            CellP[i].FaceClosureLambda[ka][kb] = lam_acc[9 * i + 3 * ka + kb];
                }
            }
            if(!need_retry && !fc_refresh_checked("post_dual_moment_closure", NULL)) { need_retry = true; }
        } else
#endif
        {
        double r1_init_loc[3] = {0, 0, 0}, r1_init_glob[3] = {0, 0, 0};
        for(int aa = 0; aa < n_rows; aa++) {
            const int i = rows[aa];
            for(int kb = 0; kb < 3; kb++) {
                const double rv0[3] = {R1[9 * i + 0 + kb], R1[9 * i + 3 + kb], R1[9 * i + 6 + kb]};
                double zv0[3];
                fc_sym_matvec(&binv[6 * i], rv0, zv0);
                for(int ka = 0; ka < 3; ka++) r1_init_loc[kb] += rv0[ka] * zv0[ka];
            }
            // Subtract A * warm_lam from R1!
            double ap_w[9] = {0};
            for(int64_t nn = offsets[aa]; nn < offsets[aa + 1]; nn++) {
                if(edge_w[nn] <= 0.0) continue;
                const int j = neighbors[nn];
                const double r2 = edge_r2[nn];
                const double a3[3] = {edge_A[3 * nn + 0], edge_A[3 * nn + 1], edge_A[3 * nn + 2]};
                for(int kb = 0; kb < 3; kb++) {
                    double dlam_dot_A = 0.0;
                    for(int ka = 0; ka < 3; ka++) {
                        dlam_dot_A += ((double)CellP[i].FaceClosureLambda[ka][kb] - (double)CellP[j].FaceClosureLambda[ka][kb]) * a3[ka];
                    }
                    const double dc_b = r2 * dlam_dot_A;
                    for(int ka = 0; ka < 3; ka++) ap_w[3 * ka + kb] += a3[ka] * dc_b;
                }
            }
            for(int q = 0; q < 9; q++) R1[9 * i + q] -= ap_w[q];
        }
        MPI_Allreduce(r1_init_loc, r1_init_glob, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        double cg1_tol[3], pAp1_floor[3];
#ifdef HYDRO_FACE_CLOSURE_FAST_CAP
        const bool cg1_exact_required = (All.NumCurrentTiStep <= 2);
        for(int kb = 0; kb < 3; kb++) cg1_tol[kb] = 1e-6 * r1_init_glob[kb];
#else
        const bool cg1_exact_required = true;
        for(int kb = 0; kb < 3; kb++) cg1_tol[kb] = 1e-7 * r1_init_glob[kb]; // squared-norm tol -> relative residual <= 3.2e-4!
#endif
        for(int kb = 0; kb < 3; kb++) pAp1_floor[kb] = 1e-32 * DMAX(r1_init_glob[kb], 1e-300);

        double rz_loc[3] = {0, 0, 0}, rz_glob[3] = {0, 0, 0};
        for(int aa = 0; aa < n_rows; aa++) {
            const int i = rows[aa];
            for(int kb = 0; kb < 3; kb++) {
                const double rv[3] = {R1[9 * i + 0 + kb], R1[9 * i + 3 + kb], R1[9 * i + 6 + kb]};
                double zv[3];
                fc_sym_matvec(&binv[6 * i], rv, zv);
                for(int ka = 0; ka < 3; ka++) {
                    Z1[9 * i + 3 * ka + kb] = zv[ka];
                    CellP[i].FaceClosureLambda[ka][kb] = zv[ka];
                    rz_loc[kb] += rv[ka] * zv[ka];
                }
            }
        }
        MPI_Allreduce(rz_loc, rz_glob, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

#ifdef HYDRO_FACE_CLOSURE_FAST_CAP
        const int max_cg1 = cg1_exact_required ? IMAX(300, 4 * (int)(HYDRO_FACE_CLOSURE_FAST_CAP)) : (int)(HYDRO_FACE_CLOSURE_FAST_CAP);
#else
        const double n_lin1 = pow(DMAX((double)All.TotN_gas, 1.0), 1.0 / (double)NUMDIMS);
        const int cap1_scale = (int)DMAX(32.0, 1.25 * n_lin1);
        const int max_cg1 = IMAX(300, 4 * cap1_scale);
#endif
        bool col_converged[3] = {false, false, false};
        bool col_breakdown[3] = {false, false, false};
        for(int kb = 0; kb < 3; kb++) {
            if(!isfinite(r1_init_glob[kb]) || !isfinite(rz_glob[kb])) {
                col_breakdown[kb] = true;
            } else if(rz_glob[kb] <= cg1_tol[kb]) {
                col_converged[kb] = true;
            }
        }
        int cg1_iters = 0;
        for(int it = 0; it < max_cg1; it++) {
            if((col_converged[0] || col_breakdown[0])
               && (col_converged[1] || col_breakdown[1])
               && (col_converged[2] || col_breakdown[2])) break;
            if(!fc_refresh_checked("fc_cg1_p", &fc_rec_lam)) { need_retry = true; break; }
            double pAp_loc[3] = {0, 0, 0}, pAp_glob[3] = {0, 0, 0};
            double pAp0 = 0, pAp1 = 0, pAp2 = 0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:pAp0,pAp1,pAp2) schedule(static)
#endif
            for(int aa = 0; aa < n_rows; aa++) {
                const int i = rows[aa];
                double ap[9] = {0};
                for(int64_t nn = offsets[aa]; nn < offsets[aa + 1]; nn++) {
                    if(edge_w[nn] <= 0.0) continue;
                    const int j = neighbors[nn];
                    const double r2 = edge_r2[nn];
                    const double a3[3] = {edge_A[3 * nn + 0], edge_A[3 * nn + 1], edge_A[3 * nn + 2]};
                    for(int kb = 0; kb < 3; kb++) {
                        double dlam_dot_A = 0.0;
                        for(int ka = 0; ka < 3; ka++) {
                            dlam_dot_A += ((double)CellP[i].FaceClosureLambda[ka][kb] - (double)CellP[j].FaceClosureLambda[ka][kb]) * a3[ka];
                        }
                        const double dc_b = r2 * dlam_dot_A;
                        for(int ka = 0; ka < 3; ka++) {
                            ap[3 * ka + kb] += a3[ka] * dc_b;
                        }
                    }
                }
                for(int q = 0; q < 9; q++) Ap1[9 * i + q] = ap[q];
                for(int ka = 0; ka < 3; ka++) {
                    pAp0 += CellP[i].FaceClosureLambda[ka][0] * ap[3 * ka + 0];
                    pAp1 += CellP[i].FaceClosureLambda[ka][1] * ap[3 * ka + 1];
                    pAp2 += CellP[i].FaceClosureLambda[ka][2] * ap[3 * ka + 2];
                }
            }
            pAp_loc[0] = pAp0; pAp_loc[1] = pAp1; pAp_loc[2] = pAp2;
            MPI_Allreduce(pAp_loc, pAp_glob, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

            bool col_active[3] = {false, false, false};
            double alpha_col[3] = {0.0, 0.0, 0.0};
            for(int kb = 0; kb < 3; kb++) {
                if(col_converged[kb] || col_breakdown[kb]) continue;
                if(!isfinite(pAp_glob[kb]) || pAp_glob[kb] <= pAp1_floor[kb]) {
                    col_breakdown[kb] = true;
                    continue;
                }
                const double a = rz_glob[kb] / pAp_glob[kb];
                if(!isfinite(a)) {
                    col_breakdown[kb] = true;
                    continue;
                }
                alpha_col[kb] = a;
                col_active[kb] = true;
            }
            if(!col_active[0] && !col_active[1] && !col_active[2]) break;

            double rz_new_loc[3] = {0, 0, 0}, rz_new_glob[3] = {0, 0, 0};
            for(int aa = 0; aa < n_rows; aa++) {
                const int i = rows[aa];
                for(int kb = 0; kb < 3; kb++) {
                    if(!col_active[kb]) continue;
                    const double alpha = alpha_col[kb];
                    double rv[3];
                    for(int ka = 0; ka < 3; ka++) {
                        const int idx9 = 9 * i + 3 * ka + kb;
                        lam_acc[idx9] += alpha * CellP[i].FaceClosureLambda[ka][kb];
                        R1[idx9] -= alpha * Ap1[idx9];
                        rv[ka] = R1[idx9];
                    }
                    double zv[3];
                    fc_sym_matvec(&binv[6 * i], rv, zv);
                    for(int ka = 0; ka < 3; ka++) {
                        Z1[9 * i + 3 * ka + kb] = zv[ka];
                        rz_new_loc[kb] += rv[ka] * zv[ka];
                    }
                }
            }
            MPI_Allreduce(rz_new_loc, rz_new_glob, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            cg1_iters = it + 1;

            double beta_col[3] = {0.0, 0.0, 0.0};
            bool col_continue[3] = {false, false, false};
            for(int kb = 0; kb < 3; kb++) {
                if(!col_active[kb]) continue;
                if(!isfinite(rz_new_glob[kb])) {
                    col_breakdown[kb] = true;
                    continue;
                }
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
                col_continue[kb] = true;
                rz_glob[kb] = rz_new_glob[kb];
            }

            for(int aa = 0; aa < n_rows; aa++) {
                const int i = rows[aa];
                for(int kb = 0; kb < 3; kb++) {
                    if(!col_continue[kb]) {
                        for(int ka = 0; ka < 3; ka++) CellP[i].FaceClosureLambda[ka][kb] = 0.0;
                    } else {
                        const double beta = beta_col[kb];
                        for(int ka = 0; ka < 3; ka++) {
                            CellP[i].FaceClosureLambda[ka][kb] = Z1[9 * i + 3 * ka + kb] + beta * CellP[i].FaceClosureLambda[ka][kb];
                        }
                    }
                }
            }
        }

        if(!need_retry) {
            const bool lam_finite = fc_check_finite_rows(lam_acc, rows, n_rows, 9);
            const bool all_conv = col_converged[0] && col_converged[1] && col_converged[2];
            const bool any_brk  = col_breakdown[0] || col_breakdown[1] || col_breakdown[2];
            if(!lam_finite || (cg1_exact_required && (any_brk || !all_conv))) {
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
            for(int aa = 0; aa < n_rows; aa++) {
                const int i = rows[aa];
                for(int ka = 0; ka < 3; ka++)
                    for(int kb = 0; kb < 3; kb++)
                        CellP[i].FaceClosureLambda[ka][kb] = lam_acc[9 * i + 3 * ka + kb];
            }
            if(!fc_refresh_checked("post_dual_moment_closure", NULL)) { need_retry = true; }
        }
        }
        } /* if(!need_retry) after fc_cg1_warm */
    }
    if(need_retry) {
        if(!reuse_all) { gpu_ngb_list_free(&private_dev); free_neighbor_list(&private_list); }
        for(int i = 0; i < N_gas; i++) {
            if(P[i].Type == 0) {
                for(int k = 0; k < 3; k++) CellP[i].FaceClosurePhi[k] = warm_phi[3 * i + k];
                for(int ka = 0; ka < 3; ka++)
                    for(int kb = 0; kb < 3; kb++)
                        CellP[i].FaceClosureLambda[ka][kb] = warm_lam[9 * i + 3 * ka + kb];
            }
        }
        if(attempt == 1) {
            if(ThisTask == 0) { printf("FACE_CLOSURE ERROR: corridor ghost pool epoch changed repeatedly during Step 3\n"); fflush(stdout); }
            endrun(90002904);
        }
        continue;
    }
#else
    /* Approximate fixed-sweep damped Jacobi zeroth-moment projection (not driven to a residual tolerance). */
    const char *fc_mode_label = "approx_m0_jacobi";
    std::vector<double> phi_next((size_t)3 * (size_t)DMAX(N_gas, 1), 0.0);
    const int n_hops = (HYDRO_FACE_CLOSURE_HOPS);
    const double omega = 0.65;
    for(int hop = 0; hop < n_hops; hop++) {
        if(hop > 0 && !fc_refresh_checked("face_closure_hop", NULL)) { need_retry = true; break; }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for(int aa = 0; aa < n_rows; aa++) {
            const int i = rows[aa];
            const double diag = D[i];
            if(!(diag > 0.0)) {
                phi_next[3 * i + 0] = phi_next[3 * i + 1] = phi_next[3 * i + 2] = 0.0;
                continue;
            }
            double rx = R0[3 * i + 0], ry = R0[3 * i + 1], rz = R0[3 * i + 2];
            const double px_i = CellP[i].FaceClosurePhi[0];
            const double py_i = CellP[i].FaceClosurePhi[1];
            const double pz_i = CellP[i].FaceClosurePhi[2];
            if(hop > 0) {
                for(int64_t nn = offsets[aa]; nn < offsets[aa + 1]; nn++) {
                    const double w = edge_w[nn];
                    if(w <= 0.0) continue;
                    const int j = neighbors[nn];
                    rx -= w * (px_i - CellP[j].FaceClosurePhi[0]);
                    ry -= w * (py_i - CellP[j].FaceClosurePhi[1]);
                    rz -= w * (pz_i - CellP[j].FaceClosurePhi[2]);
                }
            }
            const double inv_d = omega / diag;
            phi_next[3 * i + 0] = px_i + inv_d * rx;
            phi_next[3 * i + 1] = py_i + inv_d * ry;
            phi_next[3 * i + 2] = pz_i + inv_d * rz;
        }
        if(!fc_check_finite_rows(phi_next, rows, n_rows, 3)) {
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
            const int i = rows[aa];
            CellP[i].FaceClosurePhi[0] = phi_next[3 * i + 0];
            CellP[i].FaceClosurePhi[1] = phi_next[3 * i + 1];
            CellP[i].FaceClosurePhi[2] = phi_next[3 * i + 2];
        }
    }
    if(!need_retry && !fc_refresh_checked("post_face_closure", NULL)) { need_retry = true; }
    if(need_retry) {
        if(!reuse_all) { gpu_ngb_list_free(&private_dev); free_neighbor_list(&private_list); }
        if(attempt == 1) {
            if(ThisTask == 0) { printf("FACE_CLOSURE ERROR: corridor ghost pool epoch changed repeatedly during m0 projection\n"); fflush(stdout); }
            endrun(90002904);
        }
        continue;
    }
#endif

    double max_before = 0.0, max_after = 0.0, max_m1_after = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(max:max_before,max_after,max_m1_after) schedule(static)
#endif
    for(int aa = 0; aa < n_rows; aa++) {
        const int i = rows[aa];
        const double diag = D[i];
        if(!(diag > 0.0)) { CellP[i].FaceClosureError = 0.0; continue; }
        double rx = R0[3 * i + 0], ry = R0[3 * i + 1], rz = R0[3 * i + 2];
        const double b0 = sqrt(rx * rx + ry * ry + rz * rz) / diag;
        const double px_i = CellP[i].FaceClosurePhi[0];
        const double py_i = CellP[i].FaceClosurePhi[1];
        const double pz_i = CellP[i].FaceClosurePhi[2];
        for(int64_t nn = offsets[aa]; nn < offsets[aa + 1]; nn++) {
            const double w = edge_w[nn];
            if(w <= 0.0) continue;
            const int j = neighbors[nn];
            rx -= w * (px_i - CellP[j].FaceClosurePhi[0]);
            ry -= w * (py_i - CellP[j].FaceClosurePhi[1]);
            rz -= w * (pz_i - CellP[j].FaceClosurePhi[2]);
        }
        const double b1 = sqrt(rx * rx + ry * ry + rz * rz) / diag;
        /* Set FaceClosureError to the actual post-projection closed residual b1 (normalized as
         * GIZMO's dimensionless leak fraction; only overwrite with pre-projection leak if the cell
         * is genuinely ill-conditioned, ConditionNumber >= 0.8 * CONDITION_NUMBER_DANGER, so smooth
         * closed flows NEVER trigger first-order recon_mode = 0 fallback!). */
        if((double)CellP[i].ConditionNumber < 0.8 * (double)CONDITION_NUMBER_DANGER) {
            CellP[i].FaceClosureError = b1;
        } else if(b1 > CellP[i].FaceClosureError) {
            CellP[i].FaceClosureError = b1;
        }
        if(b0 > max_before) max_before = b0;
        if(b1 > max_after) max_after = b1;

#ifdef HYDRO_DUAL_MOMENT_CLOSURE
        if(P[i].Mass > 0 && CellP[i].Density > 0) {
            const double V_i = (double)P[i].Mass / (double)CellP[i].Density;
            double M1[3][3] = {};
            for(int64_t nn = offsets[aa]; nn < offsets[aa + 1]; nn++) {
                if(edge_w[nn] <= 0.0) continue;
                const int j = neighbors[nn];
                const double r2 = edge_r2[nn];
                const double a3[3] = {edge_A[3 * nn + 0], edge_A[3 * nn + 1], edge_A[3 * nn + 2]};
                double dc[3] = {0, 0, 0};
                for(int kb = 0; kb < 3; kb++) {
                    double dlam = 0.0;
                    for(int ka = 0; ka < 3; ka++) dlam += ((double)CellP[i].FaceClosureLambda[ka][kb] - (double)CellP[j].FaceClosureLambda[ka][kb]) * a3[ka];
                    dc[kb] = r2 * dlam;
                }
                for(int ka = 0; ka < 3; ka++)
                    for(int kb = 0; kb < 3; kb++)
                        M1[ka][kb] += a3[ka] * (-0.5 * edge_dp[3 * nn + kb] + dc[kb]);
            }
            double f2 = 0.0;
            for(int ka = 0; ka < NUMDIMS; ka++)
                for(int kb = 0; kb < NUMDIMS; kb++) {
                    const double df = M1[ka][kb] - ((ka == kb) ? -V_i : 0.0);
                    f2 += df * df;
                }
            const double m1_err = sqrt(f2) / V_i;
            if(m1_err > max_m1_after) max_m1_after = m1_err;
        }
#endif
    }

    if(All.NumCurrentTiStep <= 2 || (All.NumCurrentTiStep % 25 == 0)) {
        double gb[3] = {max_before, max_after, max_m1_after}, gg[3] = {0.0, 0.0, 0.0};
        MPI_Reduce(gb, gg, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
#ifdef HYDRO_LOG_CLOSURE_GUARDS
        unsigned long long cl[7] = {
            g_fc_guard_face_total, g_fc_guard_face_orient, g_fc_guard_face_mag,
            g_fc_guard_dc_taper, g_fc_guard_dc_cap, g_fc_guard_vol_total, g_fc_guard_vol_clamp
        }, cg[7] = {0};
        MPI_Reduce(cl, cg, 7, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
#endif
        if(ThisTask == 0) {
            printf("FACE_CLOSURE step=%d mode=%s m0_leak: %.3e -> %.3e  m1_err: %.3e\n",
                   (int)All.NumCurrentTiStep, fc_mode_label, gg[0], gg[1], gg[2]);
#ifdef HYDRO_LOG_CLOSURE_GUARDS
            printf("CLOSURE_GUARDS step=%d face_tot=%llu orient=%llu mag=%llu dc_taper=%llu dc_cap=%llu vol_tot=%llu vol_clamp=%llu\n",
                   (int)All.NumCurrentTiStep, cg[0], cg[1], cg[2], cg[3], cg[4], cg[5], cg[6]);
#endif
            fflush(stdout);
        }
    }

    if(!reuse_all) {
        gpu_ngb_list_free(&private_dev);
        free_neighbor_list(&private_list);
    }
    break; /* pinned-epoch solve completed cleanly */
    } /* for(int attempt = 0; attempt < 2; attempt++) */
    gpu_particles_arena_refresh_from_host(NumPart, P, CellP, "face_closure_projection");
}

#endif /* HYDRO_EXACT_FACE_CLOSURE */
