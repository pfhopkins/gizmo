/* ============================================================================
 * Standalone Classical GPU-Resident Implicit Full-Spectrum Cosmic-Ray
 * Mimetic D^T W D Schur-PCG Solver (`src/eos/cosmic_ray_fluid/cr_implicit_schur.cc`)
 *
 * Strictly classical physics and numerics (ZERO ML dependency, ZERO bytes
 * added to particle_data / gas_cell_data), compiled as GPU_OBJ (CUDA / HIP /
 * OpenMP-CPU). Persistent single-kernel Team-per-Bin Mimetic D^T W D PCG and
 * fused Team-per-Bin Jacobi coupled E+N donor positivity limiter.
 * ============================================================================ */

#include <Kokkos_Core.hpp>
#include <mpi.h>
#include "../../declarations/gpu_all_mirror.h"
#include "../../declarations/allvars.h"
#include "../../core/proto.h"

#if defined(CR_IMPLICIT_SCHUR_CORE) && defined(COSMIC_RAY_FLUID)

#include "../../mesh/kernel.h"
#include "cosmic_ray_functions.h"
#include "cr_implicit_schur.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

using CrExecSpace = Kokkos::DefaultExecutionSpace;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
using CrTeamPolicy     = Kokkos::TeamPolicy<CrExecSpace, Kokkos::LaunchBounds<256, 2>>;
using CrBlkBuildPolicy = Kokkos::TeamPolicy<CrExecSpace, Kokkos::LaunchBounds<32, 2>>;
using CrBlkPolicy      = Kokkos::TeamPolicy<CrExecSpace, Kokkos::LaunchBounds<32, 8>>;
using CrCoarsePolicy   = Kokkos::TeamPolicy<CrExecSpace, Kokkos::LaunchBounds<128, 2>>;
#else
using CrTeamPolicy     = Kokkos::TeamPolicy<CrExecSpace>;
using CrBlkBuildPolicy = Kokkos::TeamPolicy<CrExecSpace>;
using CrBlkPolicy      = Kokkos::TeamPolicy<CrExecSpace>;
using CrCoarsePolicy   = Kokkos::TeamPolicy<CrExecSpace>;
#endif
using CrTeamMember     = CrTeamPolicy::member_type;
using CrBlkBuildMember = CrBlkBuildPolicy::member_type;
using CrBlkMember      = CrBlkPolicy::member_type;
using CrCoarseMember   = CrCoarsePolicy::member_type;
using CrScratchD       = Kokkos::View<double *, CrExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using CrScratchI       = Kokkos::View<int *,    CrExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

constexpr int    CR_IMP_BLK_MAX          = 32;
constexpr int    CR_IMP_BLK_SQ           = CR_IMP_BLK_MAX * CR_IMP_BLK_MAX; /* 1024 */
constexpr int    CR_IMP_COARSE_MAX       = 128;

/* Pre-projected scalar field-aligned CSR edge (24 bytes vs 56 bytes for CrImplicitCsrEdge):
 * wb_ij = dot(w_ij, bhat_i), wb_ji = dot(w_ji, bhat_j). Exact for pure field-aligned W (k_perp = 0). */
struct CrParEdge {
    int    j;
    int    pad;
    double wb_ij;
    double wb_ji;
};

constexpr int    CR_IMP_MAX_CORE         = 32768;
constexpr int    CR_IMP_PCG_MAX_ITERS    = 2048;
constexpr int    CR_IMP_MAX_DONOR_PASS   = 512;
constexpr double CR_IMP_PCG_RTOL         = 1.0e-7;
constexpr double CR_IMP_MAX_DONOR_BIND   = 0.05;
constexpr double CR_IMP_MAX_PCR_OVER_PTH = 0.50;
constexpr double CR_IMP_MAX_PCR_DV_FRAC  = 0.15;
constexpr double CR_IMP_MAX_RHO_RATIO    = 4.0;
constexpr double CR_IMP_MAX_NONSLAB_DIV  = 0.05;

struct CrImpStats {
    uint64_t calls             = 0ULL;
    uint64_t tsub_calls        = 0ULL;
    uint64_t vetoes            = 0ULL;
    uint64_t pcg_iters_tot     = 0ULL; /* sum of max_pcg_iters across calls */
    uint64_t sum_pcg_iters_tot = 0ULL; /* sum of per-bin PCG iters across calls */
    uint64_t warm_bins_tot     = 0ULL;
    double   max_rel_res_seen  = 0.0;
    double   eval_ms           = 0.0;
    int      last_veto_reason  = CR_IMP_VETO_NONE;
};

static CrImpStats g_cr_imp_stats{};

/* Persistent reusable GPU workspace views (freed cleanly in cr_implicit_schur_finalize). */
struct CrImpGpuWorkspace {
    int    cap_core     = 0;
    int    cap_edges    = 0;
    int    cap_bins     = 0;
    int    cap_chunks   = 0;
    int    cap_blk      = 0;
    int    cap_blk_mat  = 0;
    int    cap_blk_st   = 0;
    int    cap_cbnd     = 0;
    int    cap_cbnd_nnz = 0;
    int    cap_by_c     = 0;
    Kokkos::View<CrImplicitCellDev *, CrExecSpace> d_cells;
    Kokkos::View<int *,               CrExecSpace> d_roff;
    Kokkos::View<CrImplicitCsrEdge *, CrExecSpace> d_edges;
    Kokkos::View<CrParEdge *,         CrExecSpace> d_par_edges;
    Kokkos::View<double *,            CrExecSpace> d_wbsum;
    Kokkos::View<double *,            CrExecSpace> d_kap;
    Kokkos::View<double *,            CrExecSpace> d_fne;
    Kokkos::View<double *,            CrExecSpace> d_rmin;
    Kokkos::View<double *,            CrExecSpace> d_rmax;
    Kokkos::View<double *,            CrExecSpace> d_cred;
    Kokkos::View<double *,            CrExecSpace> d_E;
    Kokkos::View<double *,            CrExecSpace> d_N;
    Kokkos::View<double *,            CrExecSpace> d_E0;
    Kokkos::View<double *,            CrExecSpace> d_N0;
    Kokkos::View<double *,            CrExecSpace> d_u0;
    Kokkos::View<double *,            CrExecSpace> d_u;
    Kokkos::View<double *,            CrExecSpace> d_u_warm;
    Kokkos::View<double *,            CrExecSpace> d_rhs;
    Kokkos::View<double *,            CrExecSpace> d_r;
    Kokkos::View<double *,            CrExecSpace> d_z;
    Kokkos::View<double *,            CrExecSpace> d_p;
    Kokkos::View<double *,            CrExecSpace> d_Ap;
    Kokkos::View<double *,            CrExecSpace> d_invM;
    Kokkos::View<double *,            CrExecSpace> d_kap0;
    Kokkos::View<double *,            CrExecSpace> d_qrel;
    Kokkos::View<CrImplicitVec3d *,   CrExecSpace> d_qin0;
    Kokkos::View<CrImplicitVec3d *,   CrExecSpace> d_qin;
    Kokkos::View<double *,            CrExecSpace> d_qin_s;
    Kokkos::View<CrImplicitVec3d *,   CrExecSpace> d_q;
    Kokkos::View<double *,            CrExecSpace> d_qs;
    Kokkos::View<double *,            CrExecSpace> d_r2;
    Kokkos::View<double *,            CrExecSpace> d_b2;
    Kokkos::View<int *,               CrExecSpace> d_conv;
    Kokkos::View<int *,               CrExecSpace> d_broken;
    Kokkos::View<int *,               CrExecSpace> d_iters;
    Kokkos::View<int *,               CrExecSpace> d_warm_used;
    Kokkos::View<int *,               CrExecSpace> d_donor_ok;
    Kokkos::View<double *,            CrExecSpace> d_s;
    Kokkos::View<double *,            CrExecSpace> d_s_next;
    Kokkos::View<double *,            CrExecSpace> d_rmix;
    Kokkos::View<double *,            CrExecSpace> d_rmix_next;
    Kokkos::View<double *,            CrExecSpace> d_dE;
    Kokkos::View<double *,            CrExecSpace> d_dN;
    Kokkos::View<double *,            CrExecSpace> d_rz_mb;
    Kokkos::View<double *,            CrExecSpace> d_rzo_mb;
    Kokkos::View<double *,            CrExecSpace> d_pAp_mb;
    Kokkos::View<double *,            CrExecSpace> d_alp_mb;
    Kokkos::View<double *,            CrExecSpace> d_bet_mb;
    Kokkos::View<double *,            CrExecSpace> d_r2w_mb;
    Kokkos::View<int *,               CrExecSpace> d_badw_mb;
    Kokkos::View<int *,               CrExecSpace> d_bin_act;
    Kokkos::View<int *,               CrExecSpace> d_act_list;
    /* Deterministic two-stage chunk reduction scratch (ZERO atomics) */
    Kokkos::View<double *,            CrExecSpace> d_part1;
    Kokkos::View<double *,            CrExecSpace> d_part2;
    Kokkos::View<int *,               CrExecSpace> d_part_i;
    /* Exact-SPD 2-Level Additive Schwarz preconditioner views */
    Kokkos::View<int *,               CrExecSpace> d_blk_id;
    Kokkos::View<int *,               CrExecSpace> d_blk_pos;
    Kokkos::View<int *,               CrExecSpace> d_blk_off;
    Kokkos::View<int *,               CrExecSpace> d_blk_mat_off;
    Kokkos::View<int *,               CrExecSpace> d_blk_cells;
    Kokkos::View<int *,               CrExecSpace> d_blk_st_off;
    Kokkos::View<int *,               CrExecSpace> d_blk_st_cells;
    /* Packed s_k x s_k symmetric block inverses A_kk^{-1}: total storage per bin is
     * sum_k s_k^2 <= CR_IMP_BLK_MAX * n_core (<= 159 MB across 19 bins at CR_IMP_MAX_CORE). */
    Kokkos::View<double *,            CrExecSpace> d_Ainv_blk;
    Kokkos::View<int *,               CrExecSpace> d_blk_ok;
    Kokkos::View<double *,            CrExecSpace> d_blk_r2;
    Kokkos::View<double *,            CrExecSpace> d_blk_rz;
    Kokkos::View<double *,            CrExecSpace> d_blk_rsum;
    Kokkos::View<int *,               CrExecSpace> d_c_id;
    Kokkos::View<int *,               CrExecSpace> d_c_blk_off;
    Kokkos::View<double *,            CrExecSpace> d_c_vol;
    Kokkos::View<int *,               CrExecSpace> d_cbnd_m;
    Kokkos::View<int *,               CrExecSpace> d_cbnd_off;
    Kokkos::View<int *,               CrExecSpace> d_cbnd_c;
    Kokkos::View<double *,            CrExecSpace> d_cbnd_g;
    Kokkos::View<int *,               CrExecSpace> d_cbnd_by_c_off;
    Kokkos::View<int *,               CrExecSpace> d_cbnd_by_c_idx;
    Kokkos::View<double *,            CrExecSpace> d_cbnd_by_c_g;
    /* Coarse Galerkin matrix buffer: holds A_c -> Cholesky L_c during build, then overwritten
     * in place with symmetric A_c^{-1} = L_c^{-T} L_c^{-1}. d_Linv_coarse is build-only scratch. */
    Kokkos::View<double *,            CrExecSpace> d_Ainv_coarse;
    Kokkos::View<double *,            CrExecSpace> d_Linv_coarse;
    Kokkos::View<int *,               CrExecSpace> d_coarse_ok;
    Kokkos::View<double *,            CrExecSpace> d_xc;

    void ensure(int n_core, int n_edges, int n_bins) {
        const int ne_req = std::max(1, n_edges);
        const int nc_req = std::max(1, (n_core + 255) / 256);
        if(n_core > cap_core || n_bins != cap_bins) {
            cap_core   = std::max(n_core, 256);
            cap_bins   = n_bins;
            cap_chunks = std::max(nc_req, (cap_core + 255) / 256);
            const size_t n_bc = (size_t)cap_bins * (size_t)cap_core;
            d_cells     = Kokkos::View<CrImplicitCellDev *, CrExecSpace>("cr_imp_cells",     (size_t)cap_core);
            d_roff      = Kokkos::View<int *,               CrExecSpace>("cr_imp_roff",      (size_t)cap_core + 1u);
            d_wbsum     = Kokkos::View<double *,            CrExecSpace>("cr_imp_wbsum",     (size_t)cap_core);
            d_kap       = Kokkos::View<double *,            CrExecSpace>("cr_imp_kap",       n_bc);
            d_fne       = Kokkos::View<double *,            CrExecSpace>("cr_imp_fne",       n_bc);
            d_rmin      = Kokkos::View<double *,            CrExecSpace>("cr_imp_rmin",      (size_t)cap_bins);
            d_rmax      = Kokkos::View<double *,            CrExecSpace>("cr_imp_rmax",      (size_t)cap_bins);
            d_cred      = Kokkos::View<double *,            CrExecSpace>("cr_imp_cred",      (size_t)cap_bins);
            d_E         = Kokkos::View<double *,            CrExecSpace>("cr_imp_E",         n_bc);
            d_N         = Kokkos::View<double *,            CrExecSpace>("cr_imp_N",         n_bc);
            d_E0        = Kokkos::View<double *,            CrExecSpace>("cr_imp_E0",        n_bc);
            d_N0        = Kokkos::View<double *,            CrExecSpace>("cr_imp_N0",        n_bc);
            d_u0        = Kokkos::View<double *,            CrExecSpace>("cr_imp_u0",        n_bc);
            d_u         = Kokkos::View<double *,            CrExecSpace>("cr_imp_u",         n_bc);
            d_u_warm    = Kokkos::View<double *,            CrExecSpace>("cr_imp_u_warm",    n_bc);
            d_rhs       = Kokkos::View<double *,            CrExecSpace>("cr_imp_rhs",       n_bc);
            d_r         = Kokkos::View<double *,            CrExecSpace>("cr_imp_r",         n_bc);
            d_z         = Kokkos::View<double *,            CrExecSpace>("cr_imp_z",         n_bc);
            d_p         = Kokkos::View<double *,            CrExecSpace>("cr_imp_p",         n_bc);
            d_Ap        = Kokkos::View<double *,            CrExecSpace>("cr_imp_Ap",        n_bc);
            d_invM      = Kokkos::View<double *,            CrExecSpace>("cr_imp_invM",      n_bc);
            d_kap0      = Kokkos::View<double *,            CrExecSpace>("cr_imp_kap0",      n_bc);
            d_qrel      = Kokkos::View<double *,            CrExecSpace>("cr_imp_qrel",      n_bc);
            d_qin0      = Kokkos::View<CrImplicitVec3d *,   CrExecSpace>("cr_imp_qin0",      n_bc);
            d_qin       = Kokkos::View<CrImplicitVec3d *,   CrExecSpace>("cr_imp_qin",       n_bc);
            d_qin_s     = Kokkos::View<double *,            CrExecSpace>("cr_imp_qin_s",     n_bc);
            d_q         = Kokkos::View<CrImplicitVec3d *,   CrExecSpace>("cr_imp_q",         n_bc);
            d_qs        = Kokkos::View<double *,            CrExecSpace>("cr_imp_qs",        n_bc);
            d_r2        = Kokkos::View<double *,            CrExecSpace>("cr_imp_r2",        (size_t)cap_bins);
            d_b2        = Kokkos::View<double *,            CrExecSpace>("cr_imp_b2",        (size_t)cap_bins);
            d_conv      = Kokkos::View<int *,               CrExecSpace>("cr_imp_conv",      (size_t)cap_bins);
            d_broken    = Kokkos::View<int *,               CrExecSpace>("cr_imp_broken",    (size_t)cap_bins);
            d_iters     = Kokkos::View<int *,               CrExecSpace>("cr_imp_iters",     (size_t)cap_bins);
            d_warm_used = Kokkos::View<int *,               CrExecSpace>("cr_imp_warm_used", (size_t)cap_bins);
            d_donor_ok  = Kokkos::View<int *,               CrExecSpace>("cr_imp_donor_ok",  (size_t)cap_bins);
            d_s         = Kokkos::View<double *,            CrExecSpace>("cr_imp_s",         n_bc);
            d_s_next    = Kokkos::View<double *,            CrExecSpace>("cr_imp_s_next",    n_bc);
            d_rmix      = Kokkos::View<double *,            CrExecSpace>("cr_imp_rmix",      n_bc);
            d_rmix_next = Kokkos::View<double *,            CrExecSpace>("cr_imp_rmix_next", n_bc);
            d_dE        = Kokkos::View<double *,            CrExecSpace>("cr_imp_dE",        n_bc);
            d_dN        = Kokkos::View<double *,            CrExecSpace>("cr_imp_dN",        n_bc);
            d_rz_mb     = Kokkos::View<double *,            CrExecSpace>("cr_imp_rz_mb",     (size_t)cap_bins);
            d_rzo_mb    = Kokkos::View<double *,            CrExecSpace>("cr_imp_rzo_mb",    (size_t)cap_bins);
            d_pAp_mb    = Kokkos::View<double *,            CrExecSpace>("cr_imp_pAp_mb",    (size_t)cap_bins);
            d_alp_mb    = Kokkos::View<double *,            CrExecSpace>("cr_imp_alp_mb",    (size_t)cap_bins);
            d_bet_mb    = Kokkos::View<double *,            CrExecSpace>("cr_imp_bet_mb",    (size_t)cap_bins);
            d_r2w_mb    = Kokkos::View<double *,            CrExecSpace>("cr_imp_r2w_mb",    (size_t)cap_bins);
            d_badw_mb   = Kokkos::View<int *,               CrExecSpace>("cr_imp_badw_mb",   (size_t)cap_bins);
            d_bin_act   = Kokkos::View<int *,               CrExecSpace>("cr_imp_bin_act",   (size_t)cap_bins);
            d_act_list  = Kokkos::View<int *,               CrExecSpace>("cr_imp_act_list",  (size_t)cap_bins);
            d_part1     = Kokkos::View<double *,            CrExecSpace>("cr_imp_part1",     (size_t)cap_bins * (size_t)cap_chunks);
            d_part2     = Kokkos::View<double *,            CrExecSpace>("cr_imp_part2",     (size_t)cap_bins * (size_t)cap_chunks);
            d_part_i    = Kokkos::View<int *,               CrExecSpace>("cr_imp_part_i",    (size_t)cap_bins * (size_t)cap_chunks);
            d_blk_id    = Kokkos::View<int *,               CrExecSpace>("cr_imp_blk_id",    (size_t)cap_core);
            d_blk_pos   = Kokkos::View<int *,               CrExecSpace>("cr_imp_blk_pos",   (size_t)cap_core);
            d_blk_cells = Kokkos::View<int *,               CrExecSpace>("cr_imp_blk_cells", (size_t)cap_core);
            d_c_id      = Kokkos::View<int *,               CrExecSpace>("cr_imp_c_id",      (size_t)cap_core);
            d_c_blk_off = Kokkos::View<int *,               CrExecSpace>("cr_imp_c_blk_off", (size_t)CR_IMP_COARSE_MAX + 1u);
            d_c_vol     = Kokkos::View<double *,            CrExecSpace>("cr_imp_c_vol",     (size_t)CR_IMP_COARSE_MAX);
            d_cbnd_by_c_off = Kokkos::View<int *,           CrExecSpace>("cr_imp_byc_off",   (size_t)CR_IMP_COARSE_MAX + 1u);
            d_Ainv_coarse = Kokkos::View<double *,            CrExecSpace>("cr_imp_Ainv_coarse", (size_t)cap_bins * (size_t)CR_IMP_COARSE_MAX * (size_t)CR_IMP_COARSE_MAX);
            d_Linv_coarse = Kokkos::View<double *,            CrExecSpace>("cr_imp_Linv_coarse", (size_t)cap_bins * (size_t)CR_IMP_COARSE_MAX * (size_t)CR_IMP_COARSE_MAX);
            d_coarse_ok   = Kokkos::View<int *,               CrExecSpace>("cr_imp_coarse_ok",   (size_t)cap_bins);
            d_xc          = Kokkos::View<double *,            CrExecSpace>("cr_imp_xc",          (size_t)cap_bins * (size_t)CR_IMP_COARSE_MAX);
            cap_blk       = 0; /* force block-sized views re-check below if cap_bins changed */
            cap_blk_mat   = 0;
        }
        if(ne_req > cap_edges) {
            cap_edges   = std::max(ne_req, 1024);
            d_edges     = Kokkos::View<CrImplicitCsrEdge *, CrExecSpace>("cr_imp_edges",     (size_t)cap_edges);
            d_par_edges = Kokkos::View<CrParEdge *,         CrExecSpace>("cr_imp_par_edges", (size_t)cap_edges);
        }
    }

    void ensure_schwarz(int n_bins, int n_blk, int blk_mat_nnz, int n_blk_st, int n_cbnd, int n_cbnd_nnz, int n_by_c) {
        const int nb_req = std::max(1, n_blk);
        if(nb_req > cap_blk) {
            cap_blk       = std::max(nb_req, 64);
            d_blk_off     = Kokkos::View<int *,    CrExecSpace>("cr_imp_blk_off",     (size_t)cap_blk + 1u);
            d_blk_mat_off = Kokkos::View<int *,    CrExecSpace>("cr_imp_blk_mat_off", (size_t)cap_blk + 1u);
            d_blk_st_off  = Kokkos::View<int *,    CrExecSpace>("cr_imp_blk_st_off",  (size_t)cap_blk + 1u);
            d_blk_ok      = Kokkos::View<int *,    CrExecSpace>("cr_imp_blk_ok",      (size_t)n_bins * (size_t)cap_blk);
            d_blk_r2      = Kokkos::View<double *, CrExecSpace>("cr_imp_blk_r2",      (size_t)n_bins * (size_t)cap_blk);
            d_blk_rz      = Kokkos::View<double *, CrExecSpace>("cr_imp_blk_rz",      (size_t)n_bins * (size_t)cap_blk);
            d_blk_rsum    = Kokkos::View<double *, CrExecSpace>("cr_imp_blk_rsum",    (size_t)n_bins * (size_t)cap_blk);
        }
        const int nm_req = std::max(1, blk_mat_nnz);
        if(nm_req > cap_blk_mat) {
            cap_blk_mat = std::max(nm_req, 1024);
            d_Ainv_blk  = Kokkos::View<double *, CrExecSpace>("cr_imp_Ainv_blk", (size_t)n_bins * (size_t)cap_blk_mat);
        }
        const int nst_req = std::max(1, n_blk_st);
        if(nst_req > cap_blk_st) {
            cap_blk_st     = std::max(nst_req, 256);
            d_blk_st_cells = Kokkos::View<int *, CrExecSpace>("cr_imp_blk_st_cells", (size_t)cap_blk_st);
        }
        const int ncb_req = std::max(1, n_cbnd);
        if(ncb_req > cap_cbnd) {
            cap_cbnd   = std::max(ncb_req, 256);
            d_cbnd_m   = Kokkos::View<int *, CrExecSpace>("cr_imp_cbnd_m",   (size_t)cap_cbnd);
            d_cbnd_off = Kokkos::View<int *, CrExecSpace>("cr_imp_cbnd_off", (size_t)cap_cbnd + 1u);
        }
        const int ncn_req = std::max(1, n_cbnd_nnz);
        if(ncn_req > cap_cbnd_nnz) {
            cap_cbnd_nnz = std::max(ncn_req, 512);
            d_cbnd_c     = Kokkos::View<int *,    CrExecSpace>("cr_imp_cbnd_c", (size_t)cap_cbnd_nnz);
            d_cbnd_g     = Kokkos::View<double *, CrExecSpace>("cr_imp_cbnd_g", (size_t)cap_cbnd_nnz);
        }
        const int nbc_req = std::max(1, n_by_c);
        if(nbc_req > cap_by_c) {
            cap_by_c        = std::max(nbc_req, 512);
            d_cbnd_by_c_idx = Kokkos::View<int *,    CrExecSpace>("cr_imp_byc_idx", (size_t)cap_by_c);
            d_cbnd_by_c_g   = Kokkos::View<double *, CrExecSpace>("cr_imp_byc_g",   (size_t)cap_by_c);
        }
    }

    void release() {
        *this = CrImpGpuWorkspace{};
    }
};

static CrImpGpuWorkspace *g_cr_imp_ws = nullptr;

struct CrGasWire {
    uint64_t id;
    uint64_t child;
    uint64_t gen;
    int      owner_rank;
    int      local_slot;
    double   mass;
    double   density;
    double   p_th;
    double   cs_th;
    double   vrel;
    double   h;
    double   pos[3];
    double   bhat[3];
    int      has_b;
    double   nv_t[6];
    double   cr_e[N_CR_PARTICLE_BINS];
    double   cr_n[N_CR_PARTICLE_BINS];
    double   cr_f[N_CR_PARTICLE_BINS][3];
    double   q_cr[N_CR_PARTICLE_BINS];
    double   kappa[N_CR_PARTICLE_BINS];
    double   f_ne[N_CR_PARTICLE_BINS];
};

struct CrOutWire {
    double cr_e[N_CR_PARTICLE_BINS];
    double cr_n[N_CR_PARTICLE_BINS];
    double cr_f[N_CR_PARTICLE_BINS][3];
};

KOKKOS_INLINE_FUNCTION
void cr_imp_wrap_delta(double &dx, double &dy, double &dz)
{
#ifdef BOX_PERIODIC
    NEAREST_XYZ(dx, dy, dz, -1);
#else
    (void)dx; (void)dy; (void)dz;
#endif
}

static inline int cr_imp_key_find(const CrImplicitParticleKey *keys, int n,
                                  uint64_t id, uint64_t child, uint64_t gen)
{
    int lo = 0, hi = n;
    while(lo < hi) {
        const int mid = lo + ((hi - lo) >> 1);
        const CrImplicitParticleKey &k = keys[mid];
        if(k.id < id || (k.id == id && (k.id_child < child || (k.id_child == child && k.id_gen < gen)))) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if(lo < n && keys[lo].id == id && keys[lo].id_child == child && keys[lo].id_gen == gen) {
        return lo;
    }
    return -1;
}

/* Pure field-aligned anisotropic diffusion tensor (k_perp = 0 when B != 0,
 * matching native CR diffusion tensor; isotropic only when B == 0). */
KOKKOS_INLINE_FUNCTION
CrImplicitVec3d cr_apply_W_tensor(const CrImplicitCellDev &c, double kap, const CrImplicitVec3d &g)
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

KOKKOS_INLINE_FUNCTION
double cr_quad_W_tensor(const CrImplicitCellDev &c, double kap, const CrImplicitVec3d &v)
{
    const CrImplicitVec3d Wv = cr_apply_W_tensor(c, kap, v);
    return v.x * Wv.x + v.y * Wv.y + v.z * Wv.z;
}

/* Bin-global constants precomputed once per call (avoids repeating 19xN_core transcendental calls
 * while keeping exact original floating-point operations for bit-for-bit parity). */
struct CrBinConsts {
    double gamma_cr[N_CR_PARTICLE_BINS];
    double gm1_floor[N_CR_PARTICLE_BINS];
    double rsol[N_CR_PARTICLE_BINS];
    double beta_b[N_CR_PARTICLE_BINS];
    double c_red_b[N_CR_PARTICLE_BINS];
#ifdef CRFLUID_EVOLVE_SPECTRUM
    double half_ln_xi[N_CR_PARTICLE_BINS];
    int    kCR_m[N_CR_PARTICLE_BINS];
    int    kCR_p[N_CR_PARTICLE_BINS];
    int    has_xi_pm[N_CR_PARTICLE_BINS];
    double beta_p2[N_CR_PARTICLE_BINS];
    double beta_m2[N_CR_PARTICLE_BINS];
    double log_xi_pm_sq[N_CR_PARTICLE_BINS];
    double alpha_v[N_CR_PARTICLE_BINS];
    double alpha_qE[N_CR_PARTICLE_BINS];
    double E_xp_clamp[N_CR_PARTICLE_BINS];
    double E_xm_clamp[N_CR_PARTICLE_BINS];
#endif
};

static void cr_init_bin_consts(CrBinConsts &bc, struct gas_cell_data *cell_for_beta)
{
    for(int b = 0; b < N_CR_PARTICLE_BINS; b++) {
        bc.gamma_cr[b]  = (double)GAMMA_COSMICRAY(b);
        bc.gm1_floor[b] = std::max(1.0e-30, bc.gamma_cr[b] - 1.0);
        bc.rsol[b]      = (double)cosmicrayfluid_rsol_corrfac(b);
        bc.beta_b[b]    = (double)return_CRbin_beta_factor(-1, b, cell_for_beta);
        bc.c_red_b[b]   = (double)CRFLUID_REDUCED_C_CODE(b);
    }
#ifdef CRFLUID_EVOLVE_SPECTRUM
    for(int b = 0; b < N_CR_PARTICLE_BINS; b++) {
        const double xi = (double)All.CR_global_max_rigidity_in_bin[b] / (double)All.CR_global_min_rigidity_in_bin[b];
        bc.half_ln_xi[b] = 0.5 * std::log(xi);
        int km = -1, kp = -1;
        if(b + 1 < N_CR_PARTICLE_BINS && All.CR_species_ID_in_bin[b + 1] == All.CR_species_ID_in_bin[b]) {
            km = b; kp = b + 1;
        } else if(b > 0 && All.CR_species_ID_in_bin[b - 1] == All.CR_species_ID_in_bin[b]) {
            km = b - 1; kp = b;
        }
        bc.kCR_m[b] = km;
        bc.kCR_p[b] = kp;
        bc.has_xi_pm[b] = 0;
        bc.beta_p2[b] = 1.0;
        bc.beta_m2[b] = 1.0;
        bc.log_xi_pm_sq[b] = 1.0;
        if(km >= 0 && kp >= 0) {
            const double xi_pm_sq = ((double)All.CR_global_min_rigidity_in_bin[kp] * (double)All.CR_global_max_rigidity_in_bin[kp])
                                  / ((double)All.CR_global_min_rigidity_in_bin[km] * (double)All.CR_global_max_rigidity_in_bin[km]);
            const double bp = bc.beta_b[kp], bm = bc.beta_b[km];
            if(xi_pm_sq > 0.0 && xi_pm_sq != 1.0 && bp > 0.0 && bm > 0.0) {
                bc.has_xi_pm[b]    = 1;
                bc.beta_p2[b]      = bp * bp;
                bc.beta_m2[b]      = bm * bm;
                bc.log_xi_pm_sq[b] = std::log(xi_pm_sq);
            }
        }
        double av = 0.0, aqE = 1.0;
        if(CR_check_if_bin_is_nonrelativistic(b)) { av = 1.0; aqE = 2.0; }
        const double bk = bc.beta_b[b];
        if(bk < 1.0 && bk > 0.0) {
            const double omb2 = 1.0 - bk * bk;
            av = omb2 * omb2;
            aqE = 1.0 + std::sqrt(omb2);
        }
        bc.alpha_v[b]  = av;
        bc.alpha_qE[b] = aqE;

        const double E_GeV = (double)return_CRbin_kinetic_energy_in_GeV_binvalsNRR(b);
        const double xm = (double)All.CR_global_min_rigidity_in_bin[b] / (double)All.CR_global_rigidity_at_bin_center[b];
        const double xp = (double)All.CR_global_max_rigidity_in_bin[b] / (double)All.CR_global_rigidity_at_bin_center[b];
        const bool nr = (CR_check_if_bin_is_nonrelativistic(b) != 0);
        const double xm_e = nr ? (xm * xm) : xm;
        const double xp_e = nr ? (xp * xp) : xp;
        bc.E_xp_clamp[b] = E_GeV * xp_e * (1.0 - 1.0e-4);
        bc.E_xm_clamp[b] = E_GeV * xm_e * (1.0 + 1.0e-4);
    }
#endif
}

#ifdef CRFLUID_EVOLVE_SPECTRUM
/* Per-cell geometry & magnetic-field quantities hoisted out of the N_CR_PARTICLE_BINS loop. */
struct CrCellSpectralCtx {
    double V_i;
    double inv_a_fac;
    double v_A_gas;
#ifdef MAGNETIC
    Vec3<double> B0;
    Vec3<double> bhat;
    double Bmag2;
    double bbGB;
#endif
};

static inline CrCellSpectralCtx cr_build_cell_spectral_ctx(const struct particle_data *pp,
                                                           const struct gas_cell_data *cell,
                                                           int i,
                                                           double v_A_gas)
{
    CrCellSpectralCtx ctx{};
    const double rho_i = std::max(1.0e-30, (double)cell[i].Density);
    ctx.V_i       = (double)pp[i].Mass / rho_i;
    ctx.inv_a_fac = 1.0 / std::max(1.0e-30, (double)All.cf_atime);
    ctx.v_A_gas   = v_A_gas;
#ifdef MAGNETIC
    const double inv_V_i = (ctx.V_i > 0.0) ? (1.0 / ctx.V_i) : 0.0;
    ctx.B0    = cell[i].BPred * inv_V_i;
    ctx.Bmag2 = ctx.B0.norm_sq();
    if(ctx.Bmag2 > 0.0) {
        const double inv_Bmag = 1.0 / std::sqrt(ctx.Bmag2);
        ctx.bhat = ctx.B0 * inv_Bmag;
        ctx.bbGB = -dot(ctx.bhat, cell[i].Gradients.B.matvec(ctx.bhat)) * inv_Bmag;
    }
#endif
    return ctx;
}

/* Compute spectral-slope flux corrections (omega_k_e for energy flux and
 * Flux_Number_to_Energy_Correction_Factor in [0.5, 2.0] for number flux) following
 * CosmicRay_Update_DriftKick, with physical comoving gradient scaling (1 / All.cf_atime)
 * so flux_diff and flux_stream share identical physical units [v_phys * E_cr] at a != 1. */
static inline void cr_compute_spectral_flux_factors_fast(const struct gas_cell_data *cell,
                                                         int i,
                                                         int b,
                                                         const CrBinConsts &bc,
                                                         const CrCellSpectralCtx &ctx,
                                                         double &omega_k_e_out,
                                                         double &f_ne_out)
{
    omega_k_e_out = 1.0;
    f_ne_out      = 1.0;
    const double eCR = std::max(0.0, (double)cell[i].CosmicRayEnergyPred[b]);
    const double gamma_cr = bc.gamma_cr[b];
    const double rsol = bc.rsol[b];
    const double kap_abs = std::fabs((double)cell[i].CosmicRayDiffusionCoeff[b]);
    const double three_chi = (double)return_cosmic_ray_anisotropic_closure_function_threechi(i, b, const_cast<struct gas_cell_data *>(cell));
    const double closure_f1 = 3.0 - 2.0 * three_chi;
    const double closure_f2 = 1.0 - three_chi;
    const double P0_cr = (double)Get_Gas_CosmicRayPressure(i, b, const_cast<struct gas_cell_data *>(cell));
    const double fac_f = -rsol * kap_abs * (ctx.V_i * ctx.inv_a_fac) / bc.gm1_floor[b];
    Vec3<double> df = cell[i].Gradients.CosmicRayPressure[b];
#ifdef MAGNETIC
    if(ctx.Bmag2 > 0.0) {
        const double gdotB = dot(df, ctx.B0);
        df = fac_f * ((closure_f1 * gdotB / ctx.Bmag2) * ctx.B0 + ctx.bhat * (closure_f2 * P0_cr * ctx.bbGB));
    } else {
        df = fac_f * closure_f1 * df;
    }
#else
    df = fac_f * closure_f1 * df;
#endif
    const double df2 = df.norm_sq();
    const double flux_diff = (df2 > 0.0) ? std::sqrt(df2) : 0.0;
    const double v_Alfven = three_chi * ctx.v_A_gas * (double)return_CRbin_nuplusminus_asymmetry(i, b, const_cast<struct gas_cell_data *>(cell));
    const double flux_stream = std::fabs(rsol * v_Alfven * (gamma_cr * eCR));
    const double flux_sum = flux_diff + flux_stream;
    /* Match CosmicRay_Update_DriftKick: frac_diff = 0.0 when flux_sum <= 0 */
    const double frac_diff = (flux_sum > 0.0 && std::isfinite(flux_sum))
                           ? std::min(1.0, std::max(0.0, flux_diff / flux_sum))
                           : 0.0;

    double alpha_nu = -0.6;
    const double alpha_f0 = (double)CR_return_spectral_slope_target(i, b, const_cast<struct gas_cell_data *>(cell));
    if(bc.has_xi_pm[b]) {
        const double kap_m = std::fabs((double)cell[i].CosmicRayDiffusionCoeff[bc.kCR_m[b]]);
        const double kap_p = std::fabs((double)cell[i].CosmicRayDiffusionCoeff[bc.kCR_p[b]]);
        if(kap_m > 0.0 && kap_p > 0.0) {
            const double cand = 2.0 * std::log((bc.beta_p2[b] * kap_m) / (bc.beta_m2[b] * kap_p)) / bc.log_xi_pm_sq[b];
            if(std::isfinite(cand)) { alpha_nu = cand; }
        }
    }
    const double alpha_v  = bc.alpha_v[b];
    const double alpha_qE = bc.alpha_qE[b];
    const double alpha_L  = -0.5 * alpha_nu;
    const double c0_a = 1.0 + std::max(std::min(alpha_f0, 0.0), -6.0) - alpha_L;
    const double d_ab = 2.0 * alpha_v - alpha_nu;
    const double c0_b = c0_a + d_ab;
    const double half_ln_xi = bc.half_ln_xi[b];
    const double log_omega_e = (double)CR_log_sinhc(half_ln_xi * (c0_b + alpha_qE))
                             - (double)CR_log_sinhc(half_ln_xi * (c0_a + alpha_qE));
    const double log_omega_n = (double)CR_log_sinhc(half_ln_xi * c0_b)
                             - (double)CR_log_sinhc(half_ln_xi * c0_a);
    const double om_e = std::isfinite(log_omega_e) ? std::exp(log_omega_e) : 1.0;
    if(om_e > 0.1 && om_e < 2.0 && std::isfinite(om_e)) {
        omega_k_e_out = om_e;
    }
    const double log_ratio = log_omega_n - log_omega_e;
    double f_ne = std::isfinite(log_ratio) ? std::exp(log_ratio) : 1.0;
    if(!(f_ne > 0.0) || !std::isfinite(f_ne)) { f_ne = 1.0; }
    double f_mod = 1.0 + (f_ne - 1.0) * frac_diff;
    if(!std::isfinite(f_mod)) { f_mod = 1.0; }
    f_ne_out = std::max(0.5, std::min(2.0, f_mod));
}
#endif

/* Compute two-moment M1 Backward-Euler Schur-complement diffusivity on a local cell copy,
 * including diffusive scattering, Alfvén/sound-speed streaming (both MAGNETIC and non-MAGNETIC),
 * and spectral omega_k_e / Flux_Number_to_Energy_Correction_Factor. */
static void cr_compute_schur_kappa_local(struct particle_data &p_tmp,
                                         struct gas_cell_data &c_tmp,
                                         double dt_full,
                                         const CrBinConsts &bc,
                                         double *kappa_out,
                                         double *f_ne_out = nullptr)
{
    CalculateAndAssign_CosmicRay_DiffusionAndStreamingCoefficients(0, &p_tmp, &c_tmp);
    if(kappa_out == nullptr && f_ne_out == nullptr) { return; }
    const double L_cell = std::max(1.0e-30, (double)p_tmp.Get_Particle_Size() * (double)All.cf_atime);
    const double inv_L_10 = 10.0 / L_cell;
    const double vsig = std::max(0.0, (double)c_tmp.MaxSignalVel);
    const double v_A_gas = std::max(0.0, (double)Get_Gas_ion_Alfven_speed_i(0, &p_tmp, &c_tmp));
#ifdef CRFLUID_EVOLVE_SPECTRUM
    const CrCellSpectralCtx sctx = cr_build_cell_spectral_ctx(&p_tmp, &c_tmp, 0, v_A_gas);
#endif
    for(int b = 0; b < N_CR_PARTICLE_BINS; b++) {
        const double kap_raw = std::fabs((double)c_tmp.CosmicRayDiffusionCoeff[b]);
        const double rsol = bc.rsol[b];
        const double kap_diff = kap_raw * rsol;
        const double beta_b = bc.beta_b[b];
        const double c_red_b = bc.c_red_b[b];
        double kap_stream = 0.0;
        if(v_A_gas > 0.0 && (double)c_tmp.CosmicRayEnergyPred[b] > 0.0) {
            const double three_chi = (double)return_cosmic_ray_anisotropic_closure_function_threechi(0, b, &c_tmp);
            const double v_st = three_chi * v_A_gas * (double)return_CRbin_nuplusminus_asymmetry(0, b, &c_tmp);
            const double L_cr = (double)Get_CosmicRayGradientLength(0, b, &p_tmp, &c_tmp);
            if(std::isfinite(v_st) && v_st > 0.0 && std::isfinite(L_cr) && L_cr > 0.0) {
                kap_stream = std::min(rsol * bc.gamma_cr[b] * v_st * L_cr,
                                      c_red_b * L_cr);
            }
        }
        double omega_k_e = 1.0, f_ne_b = 1.0;
#ifdef CRFLUID_EVOLVE_SPECTRUM
        cr_compute_spectral_flux_factors_fast(&c_tmp, 0, b, bc, sctx, omega_k_e, f_ne_b);
#endif
        if(f_ne_out != nullptr) { f_ne_out[b] = f_ne_b; }
        if(kappa_out == nullptr) { continue; }
        const double cr_speed = std::max(vsig, std::min(c_red_b, kap_raw * inv_L_10));
        const double kap_m1_cap = (1.0 / 3.0) * beta_b * beta_b * cr_speed * cr_speed * dt_full;
        const double kap_tot = omega_k_e * (kap_diff + kap_stream);
        if(std::isfinite(kap_tot) && kap_tot > 0.0) {
            if(kap_diff > 0.0) {
                if(std::isfinite(kap_m1_cap) && kap_m1_cap > 0.0) {
                    kappa_out[b] = kap_tot / (1.0 + kap_diff / kap_m1_cap);
                } else {
                    kappa_out[b] = 0.0;
                }
            } else {
                kappa_out[b] = kap_tot;
            }
        } else {
            kappa_out[b] = 0.0;
        }
    }
}

#ifdef CRFLUID_EVOLVE_SPECTRUM
/* Refresh CellP[i].Flux_Number_to_Energy_Correction_Factor[b] after commit using the
 * hoisted bin-global + cell-global spectral helper. */
static void cr_refresh_flux_n_over_e_factor_local(int i, const CrBinConsts &bc)
{
    const double v_A_gas = std::max(0.0, (double)Get_Gas_ion_Alfven_speed_i(i, P, CellP));
    const CrCellSpectralCtx sctx = cr_build_cell_spectral_ctx(P, CellP, i, v_A_gas);
    for(int b = 0; b < N_CR_PARTICLE_BINS; b++) {
        double omega_k_e = 1.0, f_ne = 1.0;
        cr_compute_spectral_flux_factors_fast(CellP, i, b, bc, sctx, omega_k_e, f_ne);
        CellP[i].Flux_Number_to_Energy_Correction_Factor[b] = (MyFloat)f_ne;
    }
}
#endif

/* Rank-local symmetric Strang half-step (dt_half) calling GIZMO's native
 * CalculateAndAssign_CosmicRay_DiffusionAndStreamingCoefficients + CR_cooling_and_losses
 * + native streaming gas heating on a local (p_tmp, c_tmp) copy (zero mutation of live P[]/CellP[]). */
static bool apply_local_cr_strang_halfstep(const struct particle_data &p_in,
                                           const struct gas_cell_data &c_in,
                                           double dt_half,
                                           double rho_ratio_half,
                                           bool reverse_order,
                                           const CrBinConsts &bc,
                                           double cr_e[N_CR_PARTICLE_BINS],
                                           double cr_n[N_CR_PARTICLE_BINS],
                                           double cr_f[N_CR_PARTICLE_BINS][3],
                                           double *kappa_out,
                                           double *f_ne_out,
                                           double &du_heat_out,
                                           double &dE_adiab_out)
{
    du_heat_out  = 0.0;
    dE_adiab_out = 0.0;
    if(!(dt_half > 0.0) || !std::isfinite(dt_half)) { return false; }

    struct particle_data p_tmp = p_in;
    struct gas_cell_data c_tmp = c_in;
    const double inv_m = 1.0 / std::max(1.0e-30, (double)p_tmp.Mass);

    for(int b = 0; b < N_CR_PARTICLE_BINS; b++) {
        const double eb = std::max(0.0, cr_e[b]);
        c_tmp.CosmicRayEnergy[b]     = (MyFloat)eb;
        c_tmp.CosmicRayEnergyPred[b] = (MyFloat)eb;
#ifdef CRFLUID_EVOLVE_SPECTRUM
        c_tmp.CosmicRay_Number_in_Bin[b] = (MyFloat)std::max(0.0, cr_n[b]);
#endif
        for(int d = 0; d < 3; d++) {
            c_tmp.CosmicRayFlux[b][d]     = (MyFloat)cr_f[b][d];
            c_tmp.CosmicRayFluxPred[b][d] = (MyFloat)cr_f[b][d];
        }
    }
    c_tmp.InternalEnergyPred = c_tmp.InternalEnergy;

    cr_compute_schur_kappa_local(p_tmp, c_tmp, 2.0 * dt_half, bc, kappa_out, f_ne_out);

    const bool has_comp = (rho_ratio_half > 0.0 && std::isfinite(rho_ratio_half) && std::fabs(rho_ratio_half - 1.0) > 1.0e-15);
    const double div_v_eff = has_comp ? (-std::log(rho_ratio_half) / dt_half) : 0.0;

    auto do_streaming = [&]() {
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES)
        for(int b = 0; b < N_CR_PARTICLE_BINS; b++) {
            double raw_sf = CR_get_streaming_loss_rate_coefficient(0, b, &p_tmp, &c_tmp);
            if(!std::isfinite(raw_sf) || raw_sf < 0.0) { raw_sf = 0.0; }
            const double x_st = raw_sf * dt_half;
            const double frac = (x_st > 1.0e-6) ? (-std::expm1(-std::min(x_st, 60.0))) : x_st;
            const double du_b = (double)c_tmp.CosmicRayEnergyPred[b] * frac * inv_m;
            if(std::isfinite(du_b) && du_b > 0.0) { du_heat_out += du_b; }
#if !defined(CRFLUID_EVOLVE_SPECTRUM)
            const double cr_rate = (double)cosmicrayfluid_rsol_corrfac(b) * raw_sf;
            const double x_cr = cr_rate * dt_half;
            const double keep = (x_cr > 1.0e-6) ? std::exp(-std::min(x_cr, 60.0)) : std::max(0.0, 1.0 - x_cr);
            c_tmp.CosmicRayEnergy[b]     *= (MyFloat)keep;
            c_tmp.CosmicRayEnergyPred[b] *= (MyFloat)keep;
#endif
        }
#endif
    };

    auto do_adiab_and_cool = [&]() {
        const double nHcgs = (double)c_tmp.Density * (double)All.cf_a3inv * (double)UNIT_DENSITY_IN_NHCGS;
        const double dt_cgs = dt_half * (double)UNIT_TIME_IN_CGS;
#if defined(CRFLUID_EVOLVE_SPECTRUM)
        struct particle_data p_noad = p_tmp;
        struct gas_cell_data c_noad = c_tmp;
        const double tr_in = (double)c_tmp.Gradients.Velocity[0][0]
                           + (double)c_tmp.Gradients.Velocity[1][1]
                           + (double)c_tmp.Gradients.Velocity[2][2];
        const double is_comov_loc = (All.ComovingIntegrationOn != 0) ? 1.0 : 0.0;
        const double a2_inv_safe  = (All.cf_a2inv > 1.0e-30) ? (double)All.cf_a2inv : 1.0;
        const double div_v_code   = (div_v_eff - is_comov_loc * 3.0 * (double)All.cf_hubble_a) / a2_inv_safe;
        const double div_noad_c   = (-is_comov_loc * 3.0 * (double)All.cf_hubble_a) / a2_inv_safe;
        const double d_tr_eff     = (div_v_code - tr_in) / 3.0;
        const double d_tr_noad    = (div_noad_c - tr_in) / 3.0;
        p_tmp.Particle_DivVel = (MyFloat)div_v_code;
        for(int a = 0; a < 3; a++) {
            c_tmp.Gradients.Velocity[a][a] = (MyFloat)((double)c_tmp.Gradients.Velocity[a][a] + d_tr_eff);
        }
#if !defined(CRFLUID_ALT_DISABLE_LOSSES)
        CR_cooling_and_losses(0, (double)c_tmp.Ne, nHcgs, dt_cgs, &p_tmp, &c_tmp);
        if(has_comp) {
            p_noad.Particle_DivVel = (MyFloat)div_noad_c;
            for(int a = 0; a < 3; a++) {
                c_noad.Gradients.Velocity[a][a] = (MyFloat)((double)c_noad.Gradients.Velocity[a][a] + d_tr_noad);
            }
            CR_cooling_and_losses(0, (double)c_noad.Ne, nHcgs, dt_cgs, &p_noad, &c_noad);
            for(int b = 0; b < N_CR_PARTICLE_BINS; b++) {
                dE_adiab_out += ((double)c_tmp.CosmicRayEnergy[b] - (double)c_noad.CosmicRayEnergy[b]);
            }
        }
#else
        (void)p_noad; (void)c_noad; (void)nHcgs; (void)dt_cgs;
        if(has_comp) {
            for(int b = 0; b < N_CR_PARTICLE_BINS; b++) {
                const double e_before = (double)c_tmp.CosmicRayEnergy[b];
                const double ad_fac   = std::pow(rho_ratio_half, (double)GAMMA_COSMICRAY(b) - 1.0);
                const double e_after  = e_before * ad_fac;
                dE_adiab_out += (e_after - e_before);
                c_tmp.CosmicRayEnergy[b]     = (MyFloat)e_after;
                c_tmp.CosmicRayEnergyPred[b] = (MyFloat)e_after;
            }
        }
#endif
#else
        auto do_single_adiab = [&]() {
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES)
            if(has_comp) {
                for(int b = 0; b < N_CR_PARTICLE_BINS; b++) {
                    const double e_before = (double)c_tmp.CosmicRayEnergy[b];
                    const double ad_fac   = std::pow(rho_ratio_half, (double)GAMMA_COSMICRAY(b) - 1.0);
                    const double e_after  = e_before * ad_fac;
                    dE_adiab_out += (e_after - e_before);
                    c_tmp.CosmicRayEnergy[b]     = (MyFloat)e_after;
                    c_tmp.CosmicRayEnergyPred[b] = (MyFloat)e_after;
                }
            }
#endif
        };
        auto do_single_cool = [&]() {
#if !defined(CRFLUID_ALT_DISABLE_LOSSES)
            CR_cooling_and_losses(0, (double)c_tmp.Ne, nHcgs, dt_cgs, &p_tmp, &c_tmp);
#endif
        };
        if(!reverse_order) { do_single_adiab(); do_single_cool(); }
        else               { do_single_cool();  do_single_adiab(); }
#endif
    };

    if(!reverse_order) {
        do_streaming();
        do_adiab_and_cool();
    } else {
        do_adiab_and_cool();
        do_streaming();
    }

    for(int b = 0; b < N_CR_PARTICLE_BINS; b++) {
        const double e_out = (double)c_tmp.CosmicRayEnergy[b];
        if(!std::isfinite(e_out) || e_out < 0.0) { return false; }
        cr_e[b] = e_out;
#ifdef CRFLUID_EVOLVE_SPECTRUM
        const double n_out = (double)c_tmp.CosmicRay_Number_in_Bin[b];
        if(!std::isfinite(n_out) || n_out < 0.0) { return false; }
        cr_n[b] = n_out;
#else
        cr_n[b] = e_out;
#endif
        for(int d = 0; d < 3; d++) {
            const double f_out = (double)c_tmp.CosmicRayFlux[b][d];
            if(!std::isfinite(f_out)) { return false; }
            cr_f[b][d] = f_out;
        }
    }
    return std::isfinite(du_heat_out) && std::isfinite(dE_adiab_out);
}

/* Build symmetric 1-ring CSR over interior core gas cells with exact NV_T least-squares
 * gradient weights w_ij and transpose weights w_ji. Strictly O(N_core).
 * Under BOX_PERIODIC, compact cores fail closed if span >= 0.49*BoxSize; full-box standalone
 * TRANSPORT_SUBCYCLE (allow_full_periodic_box=true) uses an exact 3D periodic-wrapping grid. */
static bool cr_build_core_csr(const std::vector<CrGasWire> &core_w,
                              std::vector<int> &row_off,
                              std::vector<CrImplicitCsrEdge> &edges,
                              bool allow_full_periodic_box = false)
{
    const int n_core = (int)core_w.size();
    row_off.assign((size_t)n_core + 1u, 0);
    edges.clear();
    if(n_core <= 1) { return true; }

    const double x0 = core_w[0].pos[0], y0 = core_w[0].pos[1], z0 = core_w[0].pos[2];
    double mn[3] = {0.0, 0.0, 0.0}, mx[3] = {0.0, 0.0, 0.0};
    double h_max = 0.0;
    std::vector<double> rx((size_t)n_core), ry((size_t)n_core), rz((size_t)n_core), rh((size_t)n_core);
    for(int i = 0; i < n_core; i++) {
        double dx = core_w[(size_t)i].pos[0] - x0;
        double dy = core_w[(size_t)i].pos[1] - y0;
        double dz = core_w[(size_t)i].pos[2] - z0;
        cr_imp_wrap_delta(dx, dy, dz);
        rx[(size_t)i] = dx; ry[(size_t)i] = dy; rz[(size_t)i] = dz;
        const double hi = std::max(1.0e-30, core_w[(size_t)i].h);
        rh[(size_t)i] = hi;
        if(hi > h_max) { h_max = hi; }
        if(i == 0 || dx < mn[0]) { mn[0] = dx; }
        if(i == 0 || dy < mn[1]) { mn[1] = dy; }
        if(i == 0 || dz < mn[2]) { mn[2] = dz; }
        if(i == 0 || dx > mx[0]) { mx[0] = dx; }
        if(i == 0 || dy > mx[1]) { mx[1] = dy; }
        if(i == 0 || dz > mx[2]) { mx[2] = dz; }
    }
    bool use_periodic_grid = false;
#ifdef BOX_PERIODIC
    const bool exceeds_half_box =
        ((mx[0] - mn[0] + h_max) >= 0.49 * (double)boxSize_X ||
         (mx[1] - mn[1] + h_max) >= 0.49 * (double)boxSize_Y ||
         (mx[2] - mn[2] + h_max) >= 0.49 * (double)boxSize_Z);
    if(exceeds_half_box) {
        if(!allow_full_periodic_box ||
           h_max >= 0.49 * (double)boxSize_X ||
           h_max >= 0.49 * (double)boxSize_Y ||
           h_max >= 0.49 * (double)boxSize_Z) {
            return false;
        }
        use_periodic_grid = true;
    }
#else
    (void)allow_full_periodic_box;
#endif

    int nx = 1, ny = 1, nz = 1;
    double cwx = 1.0, cwy = 1.0, cwz = 1.0;
    if(use_periodic_grid) {
#ifdef BOX_SHEARING
        /* Shearing-box periodic wraps apply a time-dependent y-shear across x boundaries;
         * fail closed here rather than missing sheared neighbor buckets. */
        return false;
#elif defined(BOX_PERIODIC)
        const double h_safe = std::max(h_max, 1.0e-12);
        nx = std::max(1, std::min(64, (int)std::floor((double)boxSize_X / h_safe)));
        ny = std::max(1, std::min(64, (int)std::floor((double)boxSize_Y / h_safe)));
        nz = std::max(1, std::min(64, (int)std::floor((double)boxSize_Z / h_safe)));
        cwx = (double)boxSize_X / (double)nx;
        cwy = (double)boxSize_Y / (double)ny;
        cwz = (double)boxSize_Z / (double)nz;
#endif
    } else {
        const double span = std::max({mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2], h_max, 1.0e-12});
        const double cell_w = std::max(h_max, span / 32.0);
        cwx = cwy = cwz = cell_w;
        nx = std::max(1, std::min(64, (int)std::ceil((mx[0] - mn[0]) / cell_w) + 1));
        ny = std::max(1, std::min(64, (int)std::ceil((mx[1] - mn[1]) / cell_w) + 1));
        nz = std::max(1, std::min(64, (int)std::ceil((mx[2] - mn[2]) / cell_w) + 1));
    }
    const int ngrid = nx * ny * nz;

    std::vector<int> head((size_t)ngrid, -1);
    std::vector<int> next((size_t)n_core, -1);
    std::vector<int> cix((size_t)n_core), ciy((size_t)n_core), ciz((size_t)n_core);
    for(int i = 0; i < n_core; i++) {
        int ix = 0, iy = 0, iz = 0;
        if(use_periodic_grid) {
#ifdef BOX_PERIODIC
            auto wrap_coord = [](double p, double L) -> double {
                double q = std::fmod(p, L);
                if(q < 0.0) { q += L; }
                return q;
            };
            ix = std::max(0, std::min(nx - 1, (int)std::floor(wrap_coord(core_w[(size_t)i].pos[0], (double)boxSize_X) / cwx)));
            iy = std::max(0, std::min(ny - 1, (int)std::floor(wrap_coord(core_w[(size_t)i].pos[1], (double)boxSize_Y) / cwy)));
            iz = std::max(0, std::min(nz - 1, (int)std::floor(wrap_coord(core_w[(size_t)i].pos[2], (double)boxSize_Z) / cwz)));
#endif
        } else {
            ix = std::max(0, std::min(nx - 1, (int)std::floor((rx[(size_t)i] - mn[0]) / cwx)));
            iy = std::max(0, std::min(ny - 1, (int)std::floor((ry[(size_t)i] - mn[1]) / cwy)));
            iz = std::max(0, std::min(nz - 1, (int)std::floor((rz[(size_t)i] - mn[2]) / cwz)));
        }
        cix[(size_t)i] = ix; ciy[(size_t)i] = iy; ciz[(size_t)i] = iz;
        const int b = (ix * ny + iy) * nz + iz;
        next[(size_t)i] = head[(size_t)b];
        head[(size_t)b] = i;
    }

    auto calc_w = [&](int a, int b) -> CrImplicitVec3d {
        double dx = core_w[(size_t)b].pos[0] - core_w[(size_t)a].pos[0];
        double dy = core_w[(size_t)b].pos[1] - core_w[(size_t)a].pos[1];
        double dz = core_w[(size_t)b].pos[2] - core_w[(size_t)a].pos[2];
        cr_imp_wrap_delta(dx, dy, dz);
        const double r = sqrt(dx * dx + dy * dy + dz * dz);
        const double ha = rh[(size_t)a];
        const double u = r / ha;
        if(!(r > 0.0) || u >= 1.0) { return {0.0, 0.0, 0.0}; }
        double hinv = 0.0, hinv3 = 0.0, hinv4 = 0.0, wk = 0.0, dwk = 0.0;
        kernel_hinv(ha, &hinv, &hinv3, &hinv4);
        kernel_main(u, hinv3, hinv4, &wk, &dwk, 0);
        const double *t = core_w[(size_t)a].nv_t;
        return {
            wk * (t[0] * dx + t[1] * dy + t[2] * dz),
            wk * (t[1] * dx + t[3] * dy + t[4] * dz),
            wk * (t[2] * dx + t[4] * dy + t[5] * dz)
        };
    };

    std::vector<std::vector<CrImplicitCsrEdge>> adj((size_t)n_core);
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 32) if(n_core >= 64)
#endif
    for(int i = 0; i < n_core; i++) {
        auto &row = adj[(size_t)i];
        row.reserve(40);
        const int dx_lo = use_periodic_grid ? ((nx >= 3) ? -1 : 0) : (std::max(0, cix[(size_t)i] - 1) - cix[(size_t)i]);
        const int dx_hi = use_periodic_grid ? ((nx >= 2) ?  1 : 0) : (std::min(nx - 1, cix[(size_t)i] + 1) - cix[(size_t)i]);
        const int dy_lo = use_periodic_grid ? ((ny >= 3) ? -1 : 0) : (std::max(0, ciy[(size_t)i] - 1) - ciy[(size_t)i]);
        const int dy_hi = use_periodic_grid ? ((ny >= 2) ?  1 : 0) : (std::min(ny - 1, ciy[(size_t)i] + 1) - ciy[(size_t)i]);
        const int dz_lo = use_periodic_grid ? ((nz >= 3) ? -1 : 0) : (std::max(0, ciz[(size_t)i] - 1) - ciz[(size_t)i]);
        const int dz_hi = use_periodic_grid ? ((nz >= 2) ?  1 : 0) : (std::min(nz - 1, ciz[(size_t)i] + 1) - ciz[(size_t)i]);
        for(int ox = dx_lo; ox <= dx_hi; ox++) {
            const int ix = use_periodic_grid ? ((cix[(size_t)i] + ox + nx) % nx) : (cix[(size_t)i] + ox);
            for(int oy = dy_lo; oy <= dy_hi; oy++) {
                const int iy = use_periodic_grid ? ((ciy[(size_t)i] + oy + ny) % ny) : (ciy[(size_t)i] + oy);
                for(int oz = dz_lo; oz <= dz_hi; oz++) {
                    const int iz = use_periodic_grid ? ((ciz[(size_t)i] + oz + nz) % nz) : (ciz[(size_t)i] + oz);
                    for(int j = head[(size_t)((ix * ny + iy) * nz + iz)]; j >= 0; j = next[(size_t)j]) {
                        if(j == i) { continue; }
                        double dx = core_w[(size_t)j].pos[0] - core_w[(size_t)i].pos[0];
                        double dy = core_w[(size_t)j].pos[1] - core_w[(size_t)i].pos[1];
                        double dz = core_w[(size_t)j].pos[2] - core_w[(size_t)i].pos[2];
                        cr_imp_wrap_delta(dx, dy, dz);
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        const double hij = std::max(rh[(size_t)i], rh[(size_t)j]);
                        if(!(r2 > 0.0) || r2 > hij * hij) { continue; }
                        CrImplicitCsrEdge ed{};
                        ed.j    = j;
                        ed.w_ij = calc_w(i, j);
                        ed.w_ji = calc_w(j, i);
                        if(ed.w_ij.x == 0.0 && ed.w_ij.y == 0.0 && ed.w_ij.z == 0.0 &&
                           ed.w_ji.x == 0.0 && ed.w_ji.y == 0.0 && ed.w_ji.z == 0.0) { continue; }
                        row.push_back(ed);
                    }
                }
            }
        }
        std::sort(row.begin(), row.end(),
                  [](const CrImplicitCsrEdge &a, const CrImplicitCsrEdge &b) { return a.j < b.j; });
    }

    size_t nnz = 0;
    for(int i = 0; i < n_core; i++) {
        row_off[(size_t)i] = (int)nnz;
        nnz += adj[(size_t)i].size();
    }
    row_off[(size_t)n_core] = (int)nnz;
    edges.resize(nnz);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(n_core >= 256)
#endif
    for(int i = 0; i < n_core; i++) {
        if(!adj[(size_t)i].empty()) {
            std::copy(adj[(size_t)i].begin(), adj[(size_t)i].end(),
                      edges.begin() + row_off[(size_t)i]);
        }
    }
    return true;
}

/* Fail-closed dynamical CR-pressure safeguard */
static int check_cr_pressure_dynamical_gate(const std::vector<CrGasWire> &core_w,
                                            const std::vector<int> &row_off,
                                            const std::vector<CrImplicitCsrEdge> &edges,
                                            double dt_w)
{
    const int n_core = (int)core_w.size();
    std::vector<double> p_cr((size_t)n_core, 0.0);
    for(int i = 0; i < n_core; i++) {
        const CrGasWire &w = core_w[(size_t)i];
        const double vol = w.mass / std::max(1.0e-30, w.density);
        double pcr = 0.0;
        for(int b = 0; b < N_CR_PARTICLE_BINS; b++) {
            pcr += ((double)GAMMA_COSMICRAY(b) - 1.0) * std::max(0.0, w.cr_e[b]) / vol;
        }
        p_cr[(size_t)i] = pcr;
        if(pcr > CR_IMP_MAX_PCR_OVER_PTH * std::max(w.p_th, 1.0e-30)) {
            return CR_IMP_VETO_PCR_RATIO;
        }
    }
    for(int i = 0; i < n_core; i++) {
        const CrGasWire &w = core_w[(size_t)i];
        const double pi_cr = p_cr[(size_t)i];
        double gcx = 0.0, gcy = 0.0, gcz = 0.0;
        for(int e = row_off[(size_t)i]; e < row_off[(size_t)i + 1u]; e++) {
            const CrImplicitCsrEdge &ed = edges[(size_t)e];
            const double dpc = p_cr[(size_t)ed.j] - pi_cr;
            gcx += ed.w_ij.x * dpc; gcy += ed.w_ij.y * dpc; gcz += ed.w_ij.z * dpc;
        }
        const double a_cr = std::sqrt(gcx * gcx + gcy * gcy + gcz * gcz) / std::max(1.0e-30, w.density);
        const double v_scale = std::max({w.vrel, w.cs_th, 1.0e-12});
        if(a_cr * dt_w > CR_IMP_MAX_PCR_DV_FRAC * v_scale) {
            return CR_IMP_VETO_PCR_IMPULSE;
        }
    }
    return CR_IMP_VETO_NONE;
}

/* Compile-time specialized (if constexpr) fused q* = W D u* + Team-per-Bin Jacobi coupled E+N
 * donor positivity limiter. SCAL=true uses the 24-byte scalar field-aligned CSR (d_par_edges/d_qs)
 * with zero register-pressure inflation from the 3-vector isotropic fallback path (SCAL=false). */
template <bool SCAL>
static void launch_cr_imp_fused_donor_commit(const CrImpGpuWorkspace &ws,
                                             const CrTeamPolicy &tp_pcg,
                                             int n_core,
                                             double dt_step)
{
    auto d_bin_act   = ws.d_bin_act;
    auto d_u         = ws.d_u;
    auto d_roff      = ws.d_roff;
    auto d_par_edges = ws.d_par_edges;
    auto d_edges     = ws.d_edges;
    auto d_cells     = ws.d_cells;
    auto d_kap       = ws.d_kap;
    auto d_qin       = ws.d_qin;
    auto d_qin_s     = ws.d_qin_s;
    auto d_qs        = ws.d_qs;
    auto d_q         = ws.d_q;
    auto d_s         = ws.d_s;
    auto d_s_next    = ws.d_s_next;
    auto d_E         = ws.d_E;
    auto d_N         = ws.d_N;
    auto d_fne       = ws.d_fne;
    auto d_rmin      = ws.d_rmin;
    auto d_rmax      = ws.d_rmax;
    auto d_rmix      = ws.d_rmix;
    auto d_rmix_next = ws.d_rmix_next;
    auto d_dE        = ws.d_dE;
    auto d_dN        = ws.d_dN;
    auto d_p         = ws.d_p;
    auto d_donor_ok  = ws.d_donor_ok;
    auto d_r2        = ws.d_r2;
    auto d_b2        = ws.d_b2;

    const char *kname = SCAL ? "cr_imp_fused_donor_commit_par" : "cr_imp_fused_donor_commit";
    Kokkos::parallel_for(kname, tp_pcg,
        KOKKOS_LAMBDA(const CrTeamMember &tm) {
            /* Touch all conditionally-used views outside `if constexpr` for NVCC extended-lambda capture. */
            (void)d_roff; (void)d_par_edges; (void)d_edges; (void)d_cells;
            (void)d_kap;  (void)d_qs;        (void)d_q;     (void)dt_step;
            const int b = tm.league_rank();
            if(!d_bin_act(b)) { return; }
            const int off = b * n_core;
            CrScratchI sh_i(tm.team_scratch(0), 4);

            Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, n_core),
                [&](const int i) {
                    const int idx = off + i;
                    const double ui = d_u(idx);
                    const double qin_si = d_qin_s(idx);
                    const CrImplicitVec3d qin_vi = d_qin(idx);
                    if constexpr (SCAL) {
                        double gb = 0.0;
                        for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                            const CrParEdge ed = d_par_edges(e);
                            gb += ed.wb_ij * (d_u(off + ed.j) - ui);
                        }
                        const CrImplicitCellDev ci = d_cells(i);
                        const double qsi = ci.vol * d_kap(idx) * gb + qin_si;
                        d_qs(idx) = qsi;
                        d_q(idx)  = {qsi * ci.bhat.x, qsi * ci.bhat.y, qsi * ci.bhat.z};
                    } else {
                        CrImplicitVec3d g{0.0, 0.0, 0.0};
                        for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                            const CrImplicitCsrEdge ed = d_edges(e);
                            const double du = d_u(off + ed.j) - ui;
                            g.x += ed.w_ij.x * du; g.y += ed.w_ij.y * du; g.z += ed.w_ij.z * du;
                        }
                        const CrImplicitVec3d qd = cr_apply_W_tensor(d_cells(i), d_kap(idx), g);
                        d_q(idx) = {qd.x + qin_vi.x, qd.y + qin_vi.y, qd.z + qin_vi.z};
                    }
                    d_s(idx) = 1.0; d_s_next(idx) = 1.0;
                    const double e_i0 = d_E(idx), n_i0 = d_N(idx);
                    double r_i0 = (e_i0 > 0.0 && n_i0 > 0.0) ? (d_fne(idx) * (n_i0 / e_i0)) : 0.0;
                    if(r_i0 > 0.0 && d_rmax(b) > 0.0) {
                        if(r_i0 < d_rmin(b)) { r_i0 = d_rmin(b); }
                        if(r_i0 > d_rmax(b)) { r_i0 = d_rmax(b); }
                    }
                    d_rmix(idx) = r_i0; d_rmix_next(idx) = r_i0;
                });
            if(tm.team_rank() == 0) { sh_i(0) = 0; }
            tm.team_barrier();

            for(int pass = 0; pass < CR_IMP_MAX_DONOR_PASS; pass++) {
                int changed = 0;
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_core),
                    [&](const int i, int &chg) {
                        const int idx = off + i;
                        const double avail_e = (d_E(idx) > 0.0) ? d_E(idx) : 0.0;
                        const double avail_n = (d_N(idx) > 0.0) ? d_N(idx) : 0.0;
                        double out_e_raw = 0.0, in_e_sc = 0.0, in_n_sc = 0.0;
                        if constexpr (SCAL) {
                            const double qi = d_qs(idx);
                            for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                const CrParEdge ed = d_par_edges(e);
                                const int j = ed.j;
                                const double dE = dt_step * (ed.wb_ij * qi - ed.wb_ji * d_qs(off + j));
                                if(dE < 0.0) {
                                    out_e_raw += (-dE);
                                } else {
                                    const double dE_in = d_s(off + j) * dE;
                                    in_e_sc += dE_in;
                                    in_n_sc += dE_in * d_rmix(off + j);
                                }
                            }
                        } else {
                            const CrImplicitVec3d qi = d_q(idx);
                            for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                const CrImplicitCsrEdge ed = d_edges(e);
                                const int j = ed.j;
                                const CrImplicitVec3d qj = d_q(off + j);
                                const double phi_ij = (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z)
                                                    - (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z);
                                const double dE = dt_step * phi_ij;
                                if(dE < 0.0) {
                                    out_e_raw += (-dE);
                                } else {
                                    const double dE_in = d_s(off + j) * dE;
                                    in_e_sc += dE_in;
                                    in_n_sc += dE_in * d_rmix(off + j);
                                }
                            }
                        }
                        const double tot_e = avail_e + in_e_sc;
                        const double tot_n = avail_n + in_n_sc;
                        const double s_old = d_s(idx);
                        const double fne_i = d_fne(idx);
                        const double s_out_e = s_old * out_e_raw;
                        const double e_est = (tot_e > s_out_e) ? (tot_e - s_out_e) : 0.0;
                        const double denom_r = e_est + fne_i * s_out_e;
                        const double r_old = d_rmix(idx);
                        double r_new = (denom_r > 0.0 && tot_n > 0.0) ? (fne_i * tot_n / denom_r) : 0.0;
                        if(r_new > 0.0 && d_rmax(b) > 0.0) {
                            if(r_new < d_rmin(b)) { r_new = d_rmin(b); }
                            if(r_new > d_rmax(b)) { r_new = d_rmax(b); }
                        }
                        double s_new = s_old;
                        const double budget_e = 0.9999 * tot_e;
                        if(out_e_raw > 0.0 && s_new * out_e_raw > budget_e) {
                            const double req_e = budget_e / out_e_raw;
                            if(req_e < s_new) { s_new = (req_e > 0.0) ? req_e : 0.0; }
                        }
                        const double out_n_raw = out_e_raw * r_new;
                        const double budget_n = 0.9999 * tot_n;
                        if(out_n_raw > 0.0 && s_new * out_n_raw > budget_n) {
                            const double req_n = budget_n / out_n_raw;
                            if(req_n < s_new) { s_new = (req_n > 0.0) ? req_n : 0.0; }
                        }
                        const double r_scale = (r_old > r_new) ? r_old : r_new;
                        if(s_new < s_old * (1.0 - 1.0e-8) || (s_old > 0.0 && s_new == 0.0) ||
                           fabs(r_new - r_old) > 1.0e-5 * r_scale + 1.0e-30) {
                            chg += 1;
                        }
                        d_s_next(idx)    = s_new;
                        d_rmix_next(idx) = r_new;
                    }, changed);
                tm.team_barrier();
                Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, n_core),
                    [&](const int i) {
                        d_s(off + i)    = d_s_next(off + i);
                        d_rmix(off + i) = d_rmix_next(off + i);
                    });
                if(tm.team_rank() == 0 && changed == 0) { sh_i(0) = 1; }
                tm.team_barrier();
                if(sh_i(0)) { break; }
            }

            double s_lost = 0.0, s_raw = 0.0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_core),
                [&](const int i, double &acc_lost) {
                    const int idx = off + i;
                    const double si = d_s(idx);
                    const double ratio_i = d_rmix(idx);
                    double dE_tot = 0.0, dN_tot = 0.0, raw_out = 0.0, lost_out = 0.0;
                    if constexpr (SCAL) {
                        const double qi_s = d_qs(idx);
                        for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                            const CrParEdge ed = d_par_edges(e);
                            const int j = ed.j;
                            const double dE_raw = dt_step * (ed.wb_ij * qi_s - ed.wb_ji * d_qs(off + j));
                            double dE_ij = 0.0, dN_ij = 0.0;
                            if(dE_raw >= 0.0) {
                                const double sj = d_s(off + j);
                                dE_ij = sj * dE_raw;
                                dN_ij = dE_ij * d_rmix(off + j);
                            } else {
                                dE_ij = si * dE_raw;
                                dN_ij = dE_ij * ratio_i;
                                raw_out  += (-dE_raw);
                                lost_out += (1.0 - si) * (-dE_raw);
                            }
                            dE_tot += dE_ij;
                            dN_tot += dN_ij;
                        }
                    } else {
                        const CrImplicitVec3d qi_v = d_q(idx);
                        for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                            const CrImplicitCsrEdge ed = d_edges(e);
                            const int j = ed.j;
                            const CrImplicitVec3d qj = d_q(off + j);
                            const double phi_ij = (ed.w_ij.x * qi_v.x + ed.w_ij.y * qi_v.y + ed.w_ij.z * qi_v.z)
                                                - (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z);
                            const double dE_raw = dt_step * phi_ij;
                            double dE_ij = 0.0, dN_ij = 0.0;
                            if(dE_raw >= 0.0) {
                                const double sj = d_s(off + j);
                                dE_ij = sj * dE_raw;
                                dN_ij = dE_ij * d_rmix(off + j);
                            } else {
                                dE_ij = si * dE_raw;
                                dN_ij = dE_ij * ratio_i;
                                raw_out  += (-dE_raw);
                                lost_out += (1.0 - si) * (-dE_raw);
                            }
                            dE_tot += dE_ij;
                            dN_tot += dN_ij;
                        }
                    }
                    d_dE(idx) = dE_tot; d_dN(idx) = dN_tot; d_p(idx) = raw_out;
                    acc_lost += lost_out;
                }, s_lost);
            tm.team_barrier();
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_core),
                [&](const int i, double &acc_raw) { acc_raw += d_p(off + i); }, s_raw);
            if(tm.team_rank() == 0) {
                d_donor_ok(b) = sh_i(0); d_r2(b) = s_lost; d_b2(b) = s_raw;
            }
        });
}

/* Persistent single-kernel Team-per-Bin GPU Mimetic D^T W D implicit transport solve
 * over all N_CR_PARTICLE_BINS with pure field-aligned W (k_perp = 0), optional warm-start
 * guarded by exact per-bin SPD residual comparison (r2_warm < r2_cold), fused Team-per-Bin
 * Jacobi coupled E+N donor positivity limiter, and field-aligned M1 flux reconstruction. */
static bool run_cr_mimetic_gpu_core(const std::vector<CrGasWire> &core_w,
                                    const std::vector<int> &row_off,
                                    const std::vector<CrImplicitCsrEdge> &edges,
                                    double dt_w,
                                    double a_flux_scale,
                                    bool want_warm,
                                    bool do_xval,
                                    bool do_sample,
                                    const CrImplicitWarmStartHooks *hooks,
                                    int &max_iters_out,
                                    int &sum_iters_out,
                                    int &warm_bins_out,
                                    double &max_rel_res_out,
                                    double &max_donor_bind_out,
                                    int &fail_code_out,
                                    std::vector<CrOutWire> &out_wires)
{
    max_iters_out      = 0;
    sum_iters_out      = 0;
    warm_bins_out      = 0;
    max_rel_res_out    = 0.0;
    max_donor_bind_out = 0.0;
    fail_code_out      = 0;
    const int n_core  = (int)core_w.size();
    const int n_bins  = N_CR_PARTICLE_BINS;
    const int n_edges = (int)edges.size();
    if(n_core <= 0 || n_bins <= 0 || !(dt_w > 0.0)) { return false; }

    if(!g_cr_imp_ws) { g_cr_imp_ws = new CrImpGpuWorkspace(); }
    g_cr_imp_ws->ensure(n_core, n_edges, n_bins);

    const CrExecSpace exec{};
    const size_t n_bc = (size_t)n_bins * (size_t)n_core;

    auto d_cells     = Kokkos::subview(g_cr_imp_ws->d_cells,     std::make_pair(0, n_core));
    auto d_roff      = Kokkos::subview(g_cr_imp_ws->d_roff,      std::make_pair(0, n_core + 1));
    auto d_edges     = Kokkos::subview(g_cr_imp_ws->d_edges,     std::make_pair(0, std::max(1, n_edges)));
    auto d_par_edges = Kokkos::subview(g_cr_imp_ws->d_par_edges, std::make_pair(0, std::max(1, n_edges)));
    auto d_wbsum     = Kokkos::subview(g_cr_imp_ws->d_wbsum,     std::make_pair(0, n_core));
    auto d_kap       = Kokkos::subview(g_cr_imp_ws->d_kap,       std::make_pair((size_t)0, n_bc));
    auto d_fne       = Kokkos::subview(g_cr_imp_ws->d_fne,       std::make_pair((size_t)0, n_bc));
    auto d_rmin      = Kokkos::subview(g_cr_imp_ws->d_rmin,      std::make_pair(0, n_bins));
    auto d_rmax      = Kokkos::subview(g_cr_imp_ws->d_rmax,      std::make_pair(0, n_bins));
    auto d_cred      = Kokkos::subview(g_cr_imp_ws->d_cred,      std::make_pair(0, n_bins));
    auto d_E         = Kokkos::subview(g_cr_imp_ws->d_E,         std::make_pair((size_t)0, n_bc));
    auto d_N         = Kokkos::subview(g_cr_imp_ws->d_N,         std::make_pair((size_t)0, n_bc));
    auto d_E0        = Kokkos::subview(g_cr_imp_ws->d_E0,        std::make_pair((size_t)0, n_bc));
    auto d_N0        = Kokkos::subview(g_cr_imp_ws->d_N0,        std::make_pair((size_t)0, n_bc));
    auto d_u0        = Kokkos::subview(g_cr_imp_ws->d_u0,        std::make_pair((size_t)0, n_bc));
    auto d_u         = Kokkos::subview(g_cr_imp_ws->d_u,         std::make_pair((size_t)0, n_bc));
    auto d_u_warm    = Kokkos::subview(g_cr_imp_ws->d_u_warm,    std::make_pair((size_t)0, n_bc));
    auto d_rhs       = Kokkos::subview(g_cr_imp_ws->d_rhs,       std::make_pair((size_t)0, n_bc));
    auto d_r         = Kokkos::subview(g_cr_imp_ws->d_r,         std::make_pair((size_t)0, n_bc));
    auto d_z         = Kokkos::subview(g_cr_imp_ws->d_z,         std::make_pair((size_t)0, n_bc));
    auto d_p         = Kokkos::subview(g_cr_imp_ws->d_p,         std::make_pair((size_t)0, n_bc));
    auto d_Ap        = Kokkos::subview(g_cr_imp_ws->d_Ap,        std::make_pair((size_t)0, n_bc));
    auto d_invM      = Kokkos::subview(g_cr_imp_ws->d_invM,      std::make_pair((size_t)0, n_bc));
    auto d_kap0      = Kokkos::subview(g_cr_imp_ws->d_kap0,      std::make_pair((size_t)0, n_bc));
    auto d_qrel      = Kokkos::subview(g_cr_imp_ws->d_qrel,      std::make_pair((size_t)0, n_bc));
    auto d_qin0      = Kokkos::subview(g_cr_imp_ws->d_qin0,      std::make_pair((size_t)0, n_bc));
    auto d_qin       = Kokkos::subview(g_cr_imp_ws->d_qin,       std::make_pair((size_t)0, n_bc));
    auto d_qin_s     = Kokkos::subview(g_cr_imp_ws->d_qin_s,     std::make_pair((size_t)0, n_bc));
    auto d_q         = Kokkos::subview(g_cr_imp_ws->d_q,         std::make_pair((size_t)0, n_bc));
    auto d_qs        = Kokkos::subview(g_cr_imp_ws->d_qs,        std::make_pair((size_t)0, n_bc));
    auto d_r2        = Kokkos::subview(g_cr_imp_ws->d_r2,        std::make_pair(0, n_bins));
    auto d_b2        = Kokkos::subview(g_cr_imp_ws->d_b2,        std::make_pair(0, n_bins));
    auto d_conv      = Kokkos::subview(g_cr_imp_ws->d_conv,      std::make_pair(0, n_bins));
    auto d_broken    = Kokkos::subview(g_cr_imp_ws->d_broken,    std::make_pair(0, n_bins));
    auto d_iters     = Kokkos::subview(g_cr_imp_ws->d_iters,     std::make_pair(0, n_bins));
    auto d_warm_used = Kokkos::subview(g_cr_imp_ws->d_warm_used, std::make_pair(0, n_bins));
    auto d_donor_ok  = Kokkos::subview(g_cr_imp_ws->d_donor_ok,  std::make_pair(0, n_bins));
    auto d_s         = Kokkos::subview(g_cr_imp_ws->d_s,         std::make_pair((size_t)0, n_bc));
    auto d_s_next    = Kokkos::subview(g_cr_imp_ws->d_s_next,    std::make_pair((size_t)0, n_bc));
    auto d_rmix      = Kokkos::subview(g_cr_imp_ws->d_rmix,      std::make_pair((size_t)0, n_bc));
    auto d_rmix_next = Kokkos::subview(g_cr_imp_ws->d_rmix_next, std::make_pair((size_t)0, n_bc));
    auto d_dE        = Kokkos::subview(g_cr_imp_ws->d_dE,        std::make_pair((size_t)0, n_bc));
    auto d_dN        = Kokkos::subview(g_cr_imp_ws->d_dN,        std::make_pair((size_t)0, n_bc));

    double bin_e_scale[N_CR_PARTICLE_BINS];
    double bin_n_scale[N_CR_PARTICLE_BINS];
    for(int b = 0; b < n_bins; b++) { bin_e_scale[b] = 0.0; bin_n_scale[b] = 0.0; }

    bool all_have_b = (n_core > 0);
    auto h_E_init = Kokkos::create_mirror_view(d_E);
    auto h_N_init = Kokkos::create_mirror_view(d_N);
    auto upload_vec = [&](auto &d_dst, const auto &src_vec) {
        using ElemT = typename std::remove_reference<decltype(src_vec)>::type::value_type;
        if(src_vec.empty()) { return; }
        Kokkos::View<const ElemT *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_v(
            src_vec.data(), src_vec.size());
        Kokkos::deep_copy(exec, d_dst, h_v);
    };
    {
        auto h_cells = Kokkos::create_mirror_view(d_cells);
        auto h_kap   = Kokkos::create_mirror_view(d_kap);
        auto h_qrel  = Kokkos::create_mirror_view(d_qrel);
        auto h_qin0  = Kokkos::create_mirror_view(d_qin0);
        auto h_fne   = Kokkos::create_mirror_view(d_fne);
        auto h_rmin  = Kokkos::create_mirror_view(d_rmin);
        auto h_rmax  = Kokkos::create_mirror_view(d_rmax);
        auto h_cred  = Kokkos::create_mirror_view(d_cred);
        const double inv_a_flux = (a_flux_scale > 1.0e-30) ? (1.0 / a_flux_scale) : 1.0;
        for(int b = 0; b < n_bins; b++) {
            h_cred(b) = (double)CRFLUID_REDUCED_C_CODE(b) * inv_a_flux;
#ifdef CRFLUID_EVOLVE_SPECTRUM
            const double E_GeV = (double)return_CRbin_kinetic_energy_in_GeV_binvalsNRR(b);
            const double xm = (double)All.CR_global_min_rigidity_in_bin[b] / (double)All.CR_global_rigidity_at_bin_center[b];
            const double xp = (double)All.CR_global_max_rigidity_in_bin[b] / (double)All.CR_global_rigidity_at_bin_center[b];
            const bool nr = (CR_check_if_bin_is_nonrelativistic(b) != 0);
            const double xm_e = nr ? (xm * xm) : xm;
            const double xp_e = nr ? (xp * xp) : xp;
            h_rmin(b) = 1.0 / (E_GeV * xp_e);
            h_rmax(b) = 1.0 / (E_GeV * xm_e);
#else
            h_rmin(b) = 0.0;
            h_rmax(b) = 0.0;
#endif
        }
        int any_no_b = 0;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) reduction(|:any_no_b) if(n_core >= 256)
#endif
        for(int i = 0; i < n_core; i++) {
            const CrGasWire &w = core_w[(size_t)i];
            if(!w.has_b) { any_no_b |= 1; }
            h_cells(i) = {w.mass / std::max(1.0e-30, w.density), {w.bhat[0], w.bhat[1], w.bhat[2]}, w.has_b};
            for(int b = 0; b < n_bins; b++) {
                const size_t idx = (size_t)b * (size_t)n_core + (size_t)i;
                h_kap(idx)    = w.kappa[b];
                /* Store full-window dimensionless M1 relaxation optical depth tau_cr >= 0
                 * so retry substeps evaluate exp(-tau_cr / k_sub) without premature cutoff clipping. */
                h_qrel(idx)   = (std::isfinite(w.q_cr[b]) && w.q_cr[b] > 0.0) ? w.q_cr[b] : 0.0;
                double fx0 = w.cr_f[b][0], fy0 = w.cr_f[b][1], fz0 = w.cr_f[b][2];
                if(w.has_b) {
                    const double fdb = fx0 * w.bhat[0] + fy0 * w.bhat[1] + fz0 * w.bhat[2];
                    fx0 = fdb * w.bhat[0]; fy0 = fdb * w.bhat[1]; fz0 = fdb * w.bhat[2];
                }
                h_qin0(idx)   = {-fx0 * inv_a_flux, -fy0 * inv_a_flux, -fz0 * inv_a_flux};
                h_fne(idx)    = (w.f_ne[b] > 0.0 && std::isfinite(w.f_ne[b])) ? w.f_ne[b] : 1.0;
                h_E_init(idx) = w.cr_e[b];
                h_N_init(idx) = w.cr_n[b];
            }
        }
        if(any_no_b) { all_have_b = false; }
        for(int i = 0; i < n_core; i++) {
            const CrGasWire &w = core_w[(size_t)i];
            for(int b = 0; b < n_bins; b++) {
                if(w.cr_e[b] > bin_e_scale[b]) { bin_e_scale[b] = w.cr_e[b]; }
                if(w.cr_n[b] > bin_n_scale[b]) { bin_n_scale[b] = w.cr_n[b]; }
            }
        }
        Kokkos::deep_copy(exec, d_cells, h_cells);
        Kokkos::deep_copy(exec, d_kap0,  h_kap);
        Kokkos::deep_copy(exec, d_kap,   h_kap);
        Kokkos::deep_copy(exec, d_qrel,  h_qrel);
        Kokkos::deep_copy(exec, d_qin0,  h_qin0);
        Kokkos::deep_copy(exec, d_fne,   h_fne);
        Kokkos::deep_copy(exec, d_rmin,  h_rmin);
        Kokkos::deep_copy(exec, d_rmax,  h_rmax);
        Kokkos::deep_copy(exec, d_cred,  h_cred);
        Kokkos::deep_copy(exec, d_E,     h_E_init);
        Kokkos::deep_copy(exec, d_N,     h_N_init);
        /* Device-side backup views so K_sub retry restore works identically on GPU and host/OpenMP builds */
        Kokkos::deep_copy(exec, d_E0,    d_E);
        Kokkos::deep_copy(exec, d_N0,    d_N);
        upload_vec(d_roff, row_off);
        /* Always upload d_edges (needed by cr_imp_init_diag for non-Schwarz/Cholesky fallback
         * and by ML warm-start hooks dv.d_edges) via zero-copy unmanaged view. */
        if(n_edges > 0) { upload_vec(d_edges, edges); }
        /* Fence before local mirror views h_cells..h_rmax leave scope (safe on HIP & pinned host memory). */
        exec.fence("cr_imp_core_h2d");
    }

    const double rtol2 = CR_IMP_PCG_RTOL * CR_IMP_PCG_RTOL;
    const size_t scratch_bytes = CrScratchD::shmem_size(10) + CrScratchI::shmem_size(4);
    /* Single-team-per-bin PCG launches only n_bins teams; restrict it to tiny workloads
     * (n_bc <= 2048). For larger workloads, use deterministic two-stage partial-sum reductions
     * (ZERO atomics), active-bin compaction, pre-projected scalar field-aligned CSR (when all
     * cells have B != 0), and an exact-SPD 2-level Additive Schwarz preconditioner
     * (bsz <= 32 block Cholesky + nc <= 128 Galerkin coarse Cholesky). */
    const bool use_fused_team = ((int)n_bc <= 2048);
    const bool use_scalar_csr = (!use_fused_team && all_have_b);
    const bool use_schwarz    = (use_scalar_csr && n_core >= 64);
    constexpr int kChunk = 256;
    const int n_chunks = (n_core + kChunk - 1) / kChunk;

    int n_blk       = 0;
    int blk_mat_nnz = 0;
    int nc          = 0;
    if(use_scalar_csr) {
        std::vector<CrParEdge> par_edges((size_t)n_edges);
        std::vector<double>    wbsum((size_t)n_core, 0.0);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(n_core >= 256)
#endif
        for(int i = 0; i < n_core; i++) {
            const double *bi = core_w[(size_t)i].bhat;
            double sw = 0.0;
            for(int e = row_off[(size_t)i]; e < row_off[(size_t)i + 1u]; e++) {
                const CrImplicitCsrEdge &ed = edges[(size_t)e];
                const double *bj = core_w[(size_t)ed.j].bhat;
                const double wb_ij = ed.w_ij.x * bi[0] + ed.w_ij.y * bi[1] + ed.w_ij.z * bi[2];
                const double wb_ji = ed.w_ji.x * bj[0] + ed.w_ji.y * bj[1] + ed.w_ji.z * bj[2];
                par_edges[(size_t)e] = {ed.j, 0, wb_ij, wb_ji};
                sw += wb_ij;
            }
            wbsum[(size_t)i] = sw;
        }
        upload_vec(d_wbsum, wbsum);
        if(n_edges > 0) {
            upload_vec(d_par_edges, par_edges);
        }

        if(use_schwarz) {
            /* Build bin-independent geometric field-aligned disjoint block partition (size <= 32)
             * following strongest |wb_ij| + |wb_ji| couplings, plus nc = min(n_blk, 128) coarse
             * aggregates and exact stencil/boundary CSRs for zero-atomic GPU Cholesky assembly. */
            std::vector<int> blk_id((size_t)n_core, -1);
            std::vector<int> blk_pos((size_t)n_core, 0);
            std::vector<int> blk_off;
            std::vector<int> blk_cells;
            blk_off.reserve((size_t)(n_core / CR_IMP_BLK_MAX) + 8u);
            blk_cells.reserve((size_t)n_core);
            blk_off.push_back(0);

            int seed_cursor = 0;
            int next_seed = -1;
            std::vector<int> cur_blk;
            cur_blk.reserve(CR_IMP_BLK_MAX);
            while((int)blk_cells.size() < n_core) {
                int start = -1;
                if(next_seed >= 0 && blk_id[(size_t)next_seed] < 0) {
                    start = next_seed;
                } else {
                    while(seed_cursor < n_core && blk_id[(size_t)seed_cursor] >= 0) { seed_cursor++; }
                    if(seed_cursor >= n_core) { break; }
                    start = seed_cursor;
                }
                next_seed = -1;
                const int k = (int)blk_off.size() - 1;
                cur_blk.clear();
                cur_blk.push_back(start);
                blk_id[(size_t)start]  = k;
                blk_pos[(size_t)start] = 0;

                while((int)cur_blk.size() < CR_IMP_BLK_MAX) {
                    int best_j = -1;
                    double best_w = -1.0;
                    const int tail = cur_blk.back();
                    for(int e = row_off[(size_t)tail]; e < row_off[(size_t)tail + 1u]; e++) {
                        const CrParEdge &pe = par_edges[(size_t)e];
                        if(blk_id[(size_t)pe.j] >= 0) { continue; }
                        const double w = std::fabs(pe.wb_ij) + std::fabs(pe.wb_ji);
                        if(w > best_w) { best_w = w; best_j = pe.j; }
                    }
                    if(best_j < 0) {
                        for(int p = (int)cur_blk.size() - 2; p >= 0; p--) {
                            const int u = cur_blk[(size_t)p];
                            for(int e = row_off[(size_t)u]; e < row_off[(size_t)u + 1u]; e++) {
                                const CrParEdge &pe = par_edges[(size_t)e];
                                if(blk_id[(size_t)pe.j] >= 0) { continue; }
                                const double w = std::fabs(pe.wb_ij) + std::fabs(pe.wb_ji);
                                if(w > best_w) { best_w = w; best_j = pe.j; }
                            }
                            if(best_j >= 0) { break; }
                        }
                    }
                    if(best_j < 0) { break; }
                    blk_id[(size_t)best_j]  = k;
                    blk_pos[(size_t)best_j] = (int)cur_blk.size();
                    cur_blk.push_back(best_j);
                }
                /* Pick strongest unassigned neighbor of block tail to keep adjacent blocks spatially coherent */
                {
                    double best_w = -1.0;
                    for(int p = (int)cur_blk.size() - 1; p >= 0 && next_seed < 0; p--) {
                        const int u = cur_blk[(size_t)p];
                        for(int e = row_off[(size_t)u]; e < row_off[(size_t)u + 1u]; e++) {
                            const CrParEdge &pe = par_edges[(size_t)e];
                            if(blk_id[(size_t)pe.j] >= 0) { continue; }
                            const double w = std::fabs(pe.wb_ij) + std::fabs(pe.wb_ji);
                            if(w > best_w) { best_w = w; next_seed = pe.j; }
                        }
                    }
                }
                for(int u : cur_blk) { blk_cells.push_back(u); }
                blk_off.push_back((int)blk_cells.size());
            }
            n_blk = (int)blk_off.size() - 1;
            std::vector<int> blk_mat_off((size_t)n_blk + 1u, 0);
            for(int k = 0; k < n_blk; k++) {
                const int s_k = blk_off[(size_t)k + 1u] - blk_off[(size_t)k];
                blk_mat_off[(size_t)k + 1u] = blk_mat_off[(size_t)k] + s_k * s_k;
            }
            blk_mat_nnz = blk_mat_off[(size_t)n_blk]; /* strictly <= CR_IMP_BLK_MAX * n_core */
            nc          = std::min(n_blk, CR_IMP_COARSE_MAX);

            std::vector<int>    c_blk_off((size_t)nc + 1u, 0);
            std::vector<int>    c_id((size_t)n_core, 0);
            std::vector<double> c_vol((size_t)nc, 0.0);
            for(int c = 0; c <= nc; c++) { c_blk_off[(size_t)c] = (c * n_blk) / nc; }
            for(int c = 0; c < nc; c++) {
                double vc = 0.0;
                for(int k = c_blk_off[(size_t)c]; k < c_blk_off[(size_t)c + 1u]; k++) {
                    for(int p = blk_off[(size_t)k]; p < blk_off[(size_t)k + 1u]; p++) {
                        const int u = blk_cells[(size_t)p];
                        c_id[(size_t)u] = c;
                        vc += core_w[(size_t)u].mass / std::max(1.0e-30, core_w[(size_t)u].density);
                    }
                }
                c_vol[(size_t)c] = vc;
            }

            /* Block-stencil CSR + Coarse boundary stencil CSR: flat zero-allocation OpenMP pass
             * (slot [row_off[m]+m .. row_off[m+1]+m] holds at most deg(m)+1 entries per cell m),
             * followed by deterministic ascending-m scatter into blk_st_cells and cbnd CSRs. */
            const size_t flat_cap = (size_t)n_edges + (size_t)n_core;
            std::vector<int>    touched_flat(flat_cap);
            std::vector<int>    touched_len((size_t)n_core, 0);
            std::vector<int>    cbnd_c_flat(flat_cap);
            std::vector<double> cbnd_g_flat(flat_cap);
            std::vector<int>    cbnd_len((size_t)n_core, 0);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(n_core >= 256)
#endif
            for(int m = 0; m < n_core; m++) {
                const int e0 = row_off[(size_t)m], e1 = row_off[(size_t)m + 1u];
                const size_t base = (size_t)e0 + (size_t)m;
                int nt = 0;
                touched_flat[base + (size_t)(nt++)] = blk_id[(size_t)m];
                const int cm = c_id[(size_t)m];
                int ng = 0;
                double g_self = 0.0;
                bool has_cross = false;
                for(int e = e0; e < e1; e++) {
                    const CrParEdge &pe = par_edges[(size_t)e];
                    touched_flat[base + (size_t)(nt++)] = blk_id[(size_t)pe.j];
                    const int cj = c_id[(size_t)pe.j];
                    if(cj == cm || pe.wb_ij == 0.0) { continue; }
                    has_cross = true;
                    g_self -= pe.wb_ij;
                    bool found = false;
                    for(int q = 0; q < ng; q++) {
                        if(cbnd_c_flat[base + (size_t)q] == cj) {
                            cbnd_g_flat[base + (size_t)q] += pe.wb_ij;
                            found = true;
                            break;
                        }
                    }
                    if(!found) {
                        cbnd_c_flat[base + (size_t)ng] = cj;
                        cbnd_g_flat[base + (size_t)ng] = pe.wb_ij;
                        ng++;
                    }
                }
                std::sort(touched_flat.begin() + (ptrdiff_t)base,
                          touched_flat.begin() + (ptrdiff_t)(base + (size_t)nt));
                nt = (int)(std::unique(touched_flat.begin() + (ptrdiff_t)base,
                                       touched_flat.begin() + (ptrdiff_t)(base + (size_t)nt))
                           - (touched_flat.begin() + (ptrdiff_t)base));
                touched_len[(size_t)m] = nt;

                if(has_cross) {
                    cbnd_c_flat[base + (size_t)ng] = cm;
                    cbnd_g_flat[base + (size_t)ng] = g_self;
                    ng++;
                    /* Small insertion sort by coarse index (ng <= ~16 typically) */
                    for(int a = 1; a < ng; a++) {
                        const int kc = cbnd_c_flat[base + (size_t)a];
                        const double kg = cbnd_g_flat[base + (size_t)a];
                        int b_idx = a - 1;
                        while(b_idx >= 0 && cbnd_c_flat[base + (size_t)b_idx] > kc) {
                            cbnd_c_flat[base + (size_t)(b_idx + 1)] = cbnd_c_flat[base + (size_t)b_idx];
                            cbnd_g_flat[base + (size_t)(b_idx + 1)] = cbnd_g_flat[base + (size_t)b_idx];
                            b_idx--;
                        }
                        cbnd_c_flat[base + (size_t)(b_idx + 1)] = kc;
                        cbnd_g_flat[base + (size_t)(b_idx + 1)] = kg;
                    }
                    int kept = 0;
                    for(int a = 0; a < ng; a++) {
                        if(cbnd_g_flat[base + (size_t)a] != 0.0) {
                            cbnd_c_flat[base + (size_t)kept] = cbnd_c_flat[base + (size_t)a];
                            cbnd_g_flat[base + (size_t)kept] = cbnd_g_flat[base + (size_t)a];
                            kept++;
                        }
                    }
                    cbnd_len[(size_t)m] = kept;
                }
            }

            std::vector<int> blk_st_cnt((size_t)n_blk, 0);
            for(int m = 0; m < n_core; m++) {
                const size_t base = (size_t)row_off[(size_t)m] + (size_t)m;
                const int nt = touched_len[(size_t)m];
                for(int q = 0; q < nt; q++) { blk_st_cnt[(size_t)touched_flat[base + (size_t)q]]++; }
            }
            std::vector<int> blk_st_off((size_t)n_blk + 1u, 0);
            int n_blk_st = 0;
            for(int k = 0; k < n_blk; k++) {
                blk_st_off[(size_t)k] = n_blk_st;
                n_blk_st += blk_st_cnt[(size_t)k];
            }
            blk_st_off[(size_t)n_blk] = n_blk_st;
            std::vector<int> blk_st_cells((size_t)n_blk_st);
            std::vector<int> blk_st_cur = blk_st_off;
            for(int m = 0; m < n_core; m++) {
                const size_t base = (size_t)row_off[(size_t)m] + (size_t)m;
                const int nt = touched_len[(size_t)m];
                for(int q = 0; q < nt; q++) {
                    const int k = touched_flat[base + (size_t)q];
                    blk_st_cells[(size_t)blk_st_cur[(size_t)k]++] = m;
                }
            }

            std::vector<int>    cbnd_m;
            std::vector<int>    cbnd_off;
            std::vector<int>    cbnd_c;
            std::vector<double> cbnd_g;
            std::vector<std::vector<std::pair<int, double>>> by_c((size_t)nc);
            cbnd_off.push_back(0);
            for(int m = 0; m < n_core; m++) {
                const int ng = cbnd_len[(size_t)m];
                if(ng <= 0) { continue; }
                const size_t base = (size_t)row_off[(size_t)m] + (size_t)m;
                const int idx_b = (int)cbnd_m.size();
                for(int q = 0; q < ng; q++) {
                    const int cc = cbnd_c_flat[base + (size_t)q];
                    const double cg = cbnd_g_flat[base + (size_t)q];
                    cbnd_c.push_back(cc);
                    cbnd_g.push_back(cg);
                    by_c[(size_t)cc].push_back({idx_b, cg});
                }
                cbnd_m.push_back(m);
                cbnd_off.push_back((int)cbnd_c.size());
            }
            std::vector<int> cbnd_by_c_off((size_t)nc + 1u, 0);
            int n_by_c = 0;
            for(int c = 0; c < nc; c++) {
                cbnd_by_c_off[(size_t)c] = n_by_c;
                n_by_c += (int)by_c[(size_t)c].size();
            }
            cbnd_by_c_off[(size_t)nc] = n_by_c;
            std::vector<int>    cbnd_by_c_idx((size_t)n_by_c);
            std::vector<double> cbnd_by_c_g((size_t)n_by_c);
            for(int c = 0; c < nc; c++) {
                int pos = cbnd_by_c_off[(size_t)c];
                for(const auto &kv : by_c[(size_t)c]) {
                    cbnd_by_c_idx[(size_t)pos] = kv.first;
                    cbnd_by_c_g[(size_t)pos]   = kv.second;
                    pos++;
                }
            }

            g_cr_imp_ws->ensure_schwarz(n_bins, n_blk, blk_mat_nnz, n_blk_st,
                                        (int)cbnd_m.size(), (int)cbnd_c.size(), n_by_c);

            auto d_blk_id_s   = Kokkos::subview(g_cr_imp_ws->d_blk_id,      std::make_pair(0, n_core));
            auto d_blk_pos_s  = Kokkos::subview(g_cr_imp_ws->d_blk_pos,     std::make_pair(0, n_core));
            auto d_blk_off_s  = Kokkos::subview(g_cr_imp_ws->d_blk_off,     std::make_pair(0, n_blk + 1));
            auto d_blk_mo_s   = Kokkos::subview(g_cr_imp_ws->d_blk_mat_off, std::make_pair(0, n_blk + 1));
            auto d_blk_cel_s  = Kokkos::subview(g_cr_imp_ws->d_blk_cells,   std::make_pair(0, n_core));
            auto d_bst_off_s  = Kokkos::subview(g_cr_imp_ws->d_blk_st_off,   std::make_pair(0, n_blk + 1));
            auto d_bst_cel_s  = Kokkos::subview(g_cr_imp_ws->d_blk_st_cells, std::make_pair(0, std::max(1, n_blk_st)));
            auto d_c_id_s     = Kokkos::subview(g_cr_imp_ws->d_c_id,      std::make_pair(0, n_core));
            auto d_c_boff_s   = Kokkos::subview(g_cr_imp_ws->d_c_blk_off, std::make_pair(0, nc + 1));
            auto d_c_vol_s    = Kokkos::subview(g_cr_imp_ws->d_c_vol,     std::make_pair(0, nc));
            auto d_cbnd_m_s   = Kokkos::subview(g_cr_imp_ws->d_cbnd_m,    std::make_pair(0, std::max(1, (int)cbnd_m.size())));
            auto d_cbnd_o_s   = Kokkos::subview(g_cr_imp_ws->d_cbnd_off,  std::make_pair(0, (int)cbnd_m.size() + 1));
            auto d_cbnd_c_s   = Kokkos::subview(g_cr_imp_ws->d_cbnd_c,    std::make_pair(0, std::max(1, (int)cbnd_c.size())));
            auto d_cbnd_g_s   = Kokkos::subview(g_cr_imp_ws->d_cbnd_g,    std::make_pair(0, std::max(1, (int)cbnd_g.size())));
            auto d_byc_o_s    = Kokkos::subview(g_cr_imp_ws->d_cbnd_by_c_off, std::make_pair(0, nc + 1));
            auto d_byc_i_s    = Kokkos::subview(g_cr_imp_ws->d_cbnd_by_c_idx, std::make_pair(0, std::max(1, n_by_c)));
            auto d_byc_g_s    = Kokkos::subview(g_cr_imp_ws->d_cbnd_by_c_g,   std::make_pair(0, std::max(1, n_by_c)));

            upload_vec(d_blk_id_s,  blk_id);
            upload_vec(d_blk_pos_s, blk_pos);
            upload_vec(d_blk_off_s, blk_off);
            upload_vec(d_blk_mo_s,  blk_mat_off);
            upload_vec(d_blk_cel_s, blk_cells);
            upload_vec(d_bst_off_s, blk_st_off);
            if(n_blk_st > 0) { upload_vec(d_bst_cel_s, blk_st_cells); }
            upload_vec(d_c_id_s,    c_id);
            upload_vec(d_c_boff_s,  c_blk_off);
            upload_vec(d_c_vol_s,   c_vol);
            if(!cbnd_m.empty()) { upload_vec(d_cbnd_m_s, cbnd_m); }
            upload_vec(d_cbnd_o_s,  cbnd_off);
            if(!cbnd_c.empty()) {
                upload_vec(d_cbnd_c_s, cbnd_c);
                upload_vec(d_cbnd_g_s, cbnd_g);
            }
            upload_vec(d_byc_o_s,   cbnd_by_c_off);
            if(n_by_c > 0) {
                upload_vec(d_byc_i_s, cbnd_by_c_idx);
                upload_vec(d_byc_g_s, cbnd_by_c_g);
            }
        }
        /* Fence before par_edges/wbsum and Schwarz vectors leave scope (safe on HIP & pinned host memory). */
        exec.fence("cr_imp_schwarz_h2d");
    }

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    CrTeamPolicy tp_pcg(exec, n_bins, 256);
    CrTeamPolicy tp_chunk(exec, n_bins * n_chunks, 256);
#else
    CrTeamPolicy tp_pcg(exec, n_bins, Kokkos::AUTO);
    CrTeamPolicy tp_chunk(exec, n_bins * n_chunks, Kokkos::AUTO);
#endif
    tp_pcg.set_scratch_size(0, Kokkos::PerTeam(scratch_bytes));

    auto d_rz_mb    = Kokkos::subview(g_cr_imp_ws->d_rz_mb,    std::make_pair(0, n_bins));
    auto d_rzo_mb   = Kokkos::subview(g_cr_imp_ws->d_rzo_mb,   std::make_pair(0, n_bins));
    auto d_pAp_mb   = Kokkos::subview(g_cr_imp_ws->d_pAp_mb,   std::make_pair(0, n_bins));
    auto d_alp_mb   = Kokkos::subview(g_cr_imp_ws->d_alp_mb,   std::make_pair(0, n_bins));
    auto d_bet_mb   = Kokkos::subview(g_cr_imp_ws->d_bet_mb,   std::make_pair(0, n_bins));
    auto d_r2w_mb   = Kokkos::subview(g_cr_imp_ws->d_r2w_mb,   std::make_pair(0, n_bins));
    auto d_badw_mb  = Kokkos::subview(g_cr_imp_ws->d_badw_mb,  std::make_pair(0, n_bins));
    auto d_bin_act  = Kokkos::subview(g_cr_imp_ws->d_bin_act,  std::make_pair(0, n_bins));
    auto d_act_list = Kokkos::subview(g_cr_imp_ws->d_act_list, std::make_pair(0, n_bins));
    auto d_part1    = Kokkos::subview(g_cr_imp_ws->d_part1,    std::make_pair(0, n_bins * n_chunks));
    auto d_part2    = Kokkos::subview(g_cr_imp_ws->d_part2,    std::make_pair(0, n_bins * n_chunks));
    auto d_part_i   = Kokkos::subview(g_cr_imp_ws->d_part_i,   std::make_pair(0, n_bins * n_chunks));

    auto d_blk_id      = g_cr_imp_ws->d_blk_id;
    auto d_blk_pos     = g_cr_imp_ws->d_blk_pos;
    auto d_blk_off     = g_cr_imp_ws->d_blk_off;
    auto d_blk_mat_off = g_cr_imp_ws->d_blk_mat_off;
    auto d_blk_cells   = g_cr_imp_ws->d_blk_cells;
    auto d_blk_st_off   = g_cr_imp_ws->d_blk_st_off;
    auto d_blk_st_cells = g_cr_imp_ws->d_blk_st_cells;
    auto d_Ainv_blk  = g_cr_imp_ws->d_Ainv_blk;
    auto d_blk_ok    = g_cr_imp_ws->d_blk_ok;
    auto d_blk_r2    = g_cr_imp_ws->d_blk_r2;
    auto d_blk_rz    = g_cr_imp_ws->d_blk_rz;
    auto d_blk_rsum  = g_cr_imp_ws->d_blk_rsum;
    auto d_c_id      = g_cr_imp_ws->d_c_id;
    auto d_c_blk_off = g_cr_imp_ws->d_c_blk_off;
    auto d_c_vol     = g_cr_imp_ws->d_c_vol;
    auto d_cbnd_m    = g_cr_imp_ws->d_cbnd_m;
    auto d_cbnd_off  = g_cr_imp_ws->d_cbnd_off;
    auto d_cbnd_c    = g_cr_imp_ws->d_cbnd_c;
    auto d_cbnd_g    = g_cr_imp_ws->d_cbnd_g;
    auto d_cbnd_by_c_off = g_cr_imp_ws->d_cbnd_by_c_off;
    auto d_cbnd_by_c_idx = g_cr_imp_ws->d_cbnd_by_c_idx;
    auto d_cbnd_by_c_g   = g_cr_imp_ws->d_cbnd_by_c_g;
    auto d_Ainv_coarse = g_cr_imp_ws->d_Ainv_coarse;
    auto d_Linv_coarse = g_cr_imp_ws->d_Linv_coarse;
    auto d_coarse_ok   = g_cr_imp_ws->d_coarse_ok;
    auto d_xc          = g_cr_imp_ws->d_xc;

    const size_t blk_build_scratch = CrScratchD::shmem_size(CR_IMP_BLK_SQ)
                                   + CrScratchD::shmem_size(CR_IMP_BLK_SQ)
                                   + CrScratchD::shmem_size(2 * CR_IMP_BLK_MAX)
                                   + CrScratchD::shmem_size(2)
                                   + CrScratchI::shmem_size(2);
    const size_t blk_solve_scratch = CrScratchD::shmem_size(2 * CR_IMP_BLK_MAX);
    const size_t coarse_build_scratch = CrScratchD::shmem_size(CR_IMP_COARSE_MAX)
                                      + CrScratchD::shmem_size(2)
                                      + CrScratchI::shmem_size(2);
    const size_t coarse_solve_scratch = CrScratchD::shmem_size(4 * CR_IMP_COARSE_MAX);

    auto h_conv      = Kokkos::create_mirror_view(d_conv);
    auto h_broken    = Kokkos::create_mirror_view(d_broken);
    auto h_r2        = Kokkos::create_mirror_view(d_r2);
    auto h_b2        = Kokkos::create_mirror_view(d_b2);
    auto h_iters     = Kokkos::create_mirror_view(d_iters);
    auto h_warm_used = Kokkos::create_mirror_view(d_warm_used);
    auto h_donor_ok  = Kokkos::create_mirror_view(d_donor_ok);
    auto h_bin_act   = Kokkos::create_mirror_view(d_bin_act);
    auto h_act_list  = Kokkos::create_mirror_view(d_act_list);

    /* Per-bin independent adaptive K_sub = {1, 2, 4, 8, 16, 32} strictly conservative
     * pure field-aligned (k_perp = 0) Mimetic D^T W D Backward-Euler sub-stepping on the
     * already-assembled GPU CSR. Bins that satisfy CR_IMP_MAX_DONOR_BIND (5%) at K_sub=1 are
     * locked in immediately; only stiff outlier bins retry at smaller dt_step = dt_w / K_sub. */
    const int k_sub_schedule[6] = {1, 2, 4, 8, 16, 32};
    std::vector<int>    bin_done((size_t)n_bins, 0);
    std::vector<int>    bin_fail((size_t)n_bins, 0);
    std::vector<double> bin_bf_fail((size_t)n_bins, 0.0);
    bool solved_ok = false;

    for(int attempt = 0; attempt < 6; attempt++) {
        int n_undone = 0;
        for(int b = 0; b < n_bins; b++) {
            const int act = bin_done[(size_t)b] ? 0 : 1;
            h_bin_act(b) = act;
            if(act) { n_undone++; }
        }
        if(n_undone == 0) { solved_ok = true; break; }
        Kokkos::deep_copy(exec, d_bin_act, h_bin_act);

        const int k_sub = k_sub_schedule[attempt];
        const double dt_step = dt_w / (double)k_sub;
        const double inv_ksub = 1.0 / (double)k_sub;
        /* Set exact sub-step M1 relaxation factor q_sub = q_full^(1/k_sub), effective diffusive
         * coefficient d_kap = (1 - q_sub)*d_kap0, and initial surviving incoming flux d_qin = q_sub*d_qin0
         * (plus restore initial E, N from device backup for undone bins on retries). */
        Kokkos::parallel_for("cr_imp_init_m1_sub", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
            KOKKOS_LAMBDA(const int idx) {
                const int b = idx / n_core;
                if(!d_bin_act(b)) { return; }
                const int i = idx - b * n_core;
                if(attempt > 0) {
                    d_E(idx) = d_E0(idx);
                    d_N(idx) = d_N0(idx);
                }
                const double tau_sub = d_qrel(idx) * inv_ksub;
                const double qs = (tau_sub > 0.0) ? ((tau_sub < 700.0) ? exp(-tau_sub) : 0.0) : 1.0;
                d_kap(idx) = (1.0 - qs) * d_kap0(idx);
                const CrImplicitVec3d q0 = d_qin0(idx);
                const CrImplicitVec3d qin{qs * q0.x, qs * q0.y, qs * q0.z};
                d_qin(idx) = qin;
                const CrImplicitCellDev ci = d_cells(i);
                d_qin_s(idx) = ci.has_b ? (qin.x * ci.bhat.x + qin.y * ci.bhat.y + qin.z * ci.bhat.z) : 0.0;
            });

        /* Precompute exact diagonal preconditioner invM once per attempt for active bins */
        Kokkos::parallel_for("cr_imp_init_diag", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
            KOKKOS_LAMBDA(const int idx) {
                const int b = idx / n_core;
                if(!d_bin_act(b)) { return; }
                const int i = idx - b * n_core;
                const int base = b * n_core;
                const CrImplicitCellDev ci = d_cells(i);
                double neigh_diag = 0.0;
                CrImplicitVec3d wsum{0.0, 0.0, 0.0};
                for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                    const CrImplicitCsrEdge ed = d_edges(e);
                    wsum.x += ed.w_ij.x; wsum.y += ed.w_ij.y; wsum.z += ed.w_ij.z;
                    neigh_diag += cr_quad_W_tensor(d_cells(ed.j), d_kap(base + ed.j), ed.w_ji);
                }
                const double Mii = ci.vol + dt_step * (cr_quad_W_tensor(ci, d_kap(idx), wsum) + neigh_diag);
                d_invM(idx) = (Mii > 0.0) ? (1.0 / Mii) : 1.0;
            });

        /* Once per attempt (constant dt_step across k_sub): assemble, Cholesky-factor, and
         * invert exact principal fine blocks A_kk^{-1} (bsz <= 32) and coarse Galerkin matrix
         * A_c^{-1} = (P^T A P)^{-1} (nc <= 128) so per-iteration PCG preconditioning is a
         * zero-barrier coalesced parallel dense matvec. */
        if(use_schwarz) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            CrBlkBuildPolicy tp_blk_build(exec, n_bins * n_blk, 32);
            CrCoarsePolicy   tp_crs_build(exec, n_bins, 128);
#else
            CrBlkBuildPolicy tp_blk_build(exec, n_bins * n_blk, Kokkos::AUTO);
            CrCoarsePolicy   tp_crs_build(exec, n_bins, Kokkos::AUTO);
#endif
            tp_blk_build.set_scratch_size(0, Kokkos::PerTeam(blk_build_scratch));
            tp_crs_build.set_scratch_size(0, Kokkos::PerTeam(coarse_build_scratch));

            Kokkos::parallel_for("cr_imp_mb_build_blk", tp_blk_build,
                KOKKOS_LAMBDA(const CrBlkBuildMember &tm) {
                    const int l = tm.league_rank();
                    const int b = l / n_blk;
                    if(!d_bin_act(b)) { return; }
                    const int k = l - b * n_blk;
                    const int off = b * n_core;
                    const int p0  = d_blk_off(k);
                    const int s_k = d_blk_off(k + 1) - p0;
                    CrScratchD sh_A(tm.team_scratch(0), CR_IMP_BLK_SQ);
                    CrScratchD sh_B(tm.team_scratch(0), CR_IMP_BLK_SQ);
                    CrScratchD sh_c(tm.team_scratch(0), 2 * CR_IMP_BLK_MAX);
                    CrScratchD sh_sc(tm.team_scratch(0), 2);
                    CrScratchI sh_bad(tm.team_scratch(0), 2);

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, s_k),
                        [&](const int r) {
                            double *Ar = &sh_A(r * CR_IMP_BLK_MAX);
                            for(int q = 0; q <= r; q++) { Ar[q] = 0.0; }
                            Ar[r] = d_cells(d_blk_cells(p0 + r)).vol;
                        });
                    tm.team_barrier();

                    const int s0 = d_blk_st_off(k);
                    const int s1 = d_blk_st_off(k + 1);
                    for(int idx_m = s0; idx_m < s1; idx_m++) {
                        const int m = d_blk_st_cells(idx_m);
                        const double wt_m = dt_step * d_cells(m).vol * d_kap(off + m);
                        if(!(wt_m > 0.0)) { continue; }
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, s_k),
                            [&](const int t) { sh_c(t) = 0.0; });
                        tm.team_barrier();
                        Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                            if(d_blk_id(m) == k) { sh_c(d_blk_pos(m)) = -d_wbsum(m); }
                        });
                        const int e0 = d_roff(m), e1 = d_roff(m + 1);
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, e1 - e0),
                            [&](const int de) {
                                const CrParEdge ed = d_par_edges(e0 + de);
                                if(d_blk_id(ed.j) == k) { sh_c(d_blk_pos(ed.j)) = ed.wb_ij; }
                            });
                        tm.team_barrier();
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, s_k),
                            [&](const int r) {
                                const double cr = sh_c(r);
                                if(cr != 0.0) {
                                    const double wcr = wt_m * cr;
                                    double *Ar = &sh_A(r * CR_IMP_BLK_MAX);
                                    for(int q = 0; q <= r; q++) {
                                        const double cq = sh_c(q);
                                        if(cq != 0.0) { Ar[q] += wcr * cq; }
                                    }
                                }
                            });
                        tm.team_barrier();
                    }

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, s_k),
                        [&](const int r) { sh_c(CR_IMP_BLK_MAX + r) = sh_A(r * CR_IMP_BLK_MAX + r); });
                    Kokkos::single(Kokkos::PerTeam(tm), [&]() { sh_bad(0) = 0; });
                    tm.team_barrier();

                    for(int j = 0; j < s_k; j++) {
                        Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                            const double diag = sh_A(j * CR_IMP_BLK_MAX + j);
                            const double orig = sh_c(CR_IMP_BLK_MAX + j);
                            if(!isfinite(diag) || !isfinite(orig) || !(orig > 0.0) || !(diag > 1.0e-30 * orig)) {
                                sh_bad(0) = 1;
                            } else {
                                const double ljj = sqrt(diag);
                                sh_A(j * CR_IMP_BLK_MAX + j) = ljj;
                                sh_sc(0) = 1.0 / ljj;
                            }
                        });
                        tm.team_barrier();
                        if(sh_bad(0)) { break; }
                        const double inv_ljj = sh_sc(0);
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, s_k),
                            [&](const int r) {
                                if(r > j) { sh_A(r * CR_IMP_BLK_MAX + j) *= inv_ljj; }
                            });
                        tm.team_barrier();
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, s_k),
                            [&](const int r) {
                                if(r > j) {
                                    const double lrj = sh_A(r * CR_IMP_BLK_MAX + j);
                                    double *Ar = &sh_A(r * CR_IMP_BLK_MAX);
                                    for(int q = j + 1; q <= r; q++) {
                                        Ar[q] -= lrj * sh_A(q * CR_IMP_BLK_MAX + j);
                                    }
                                }
                            });
                        tm.team_barrier();
                    }

                    if(sh_bad(0) == 0) {
                        /* Parallel column-independent inversion L -> Linv in sh_B */
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, s_k),
                            [&](const int c) {
                                for(int r = 0; r < c; r++) { sh_B(r * CR_IMP_BLK_MAX + c) = 0.0; }
                                sh_B(c * CR_IMP_BLK_MAX + c) = 1.0 / sh_A(c * CR_IMP_BLK_MAX + c);
                                for(int r = c + 1; r < s_k; r++) {
                                    const double *Lr = &sh_A(r * CR_IMP_BLK_MAX);
                                    double sum = 0.0;
                                    for(int q = c; q < r; q++) { sum += Lr[q] * sh_B(q * CR_IMP_BLK_MAX + c); }
                                    sh_B(r * CR_IMP_BLK_MAX + c) = -sum / Lr[r];
                                }
                            });
                        tm.team_barrier();
                        /* Form exact bit-symmetric packed s_k x s_k A_kk^{-1} = Linv^T * Linv and verify finiteness */
                        double *Ainv_out = &d_Ainv_blk((size_t)b * (size_t)blk_mat_nnz + (size_t)d_blk_mat_off(k));
                        int bad_inv = 0;
                        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, s_k),
                            [&](const int r, int &bacc) {
                                double *row_out = &Ainv_out[r * s_k];
                                for(int c = 0; c < s_k; c++) {
                                    const int q0 = (r > c) ? r : c;
                                    double dot = 0.0;
                                    for(int q = q0; q < s_k; q++) {
                                        dot += sh_B(q * CR_IMP_BLK_MAX + r) * sh_B(q * CR_IMP_BLK_MAX + c);
                                    }
                                    if(!isfinite(dot)) { bacc += 1; }
                                    row_out[c] = dot;
                                }
                            }, bad_inv);
                        Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                            if(bad_inv > 0) { sh_bad(0) = 1; }
                        });
                        tm.team_barrier();
                    }
                    Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                        d_blk_ok(b * n_blk + k) = (sh_bad(0) == 0) ? 1 : 0;
                    });
                });

            Kokkos::parallel_for("cr_imp_mb_build_coarse", tp_crs_build,
                KOKKOS_LAMBDA(const CrCoarseMember &tm) {
                    const int b = tm.league_rank();
                    if(!d_bin_act(b)) { return; }
                    const int off = b * n_core;
                    double *Lc   = &d_Ainv_coarse((size_t)b * (size_t)nc * (size_t)nc);
                    double *Linv = &d_Linv_coarse((size_t)b * (size_t)nc * (size_t)nc);
                    CrScratchD sh_orig(tm.team_scratch(0), CR_IMP_COARSE_MAX);
                    CrScratchD sh_sc(tm.team_scratch(0), 2);
                    CrScratchI sh_bad(tm.team_scratch(0), 2);

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, nc),
                        [&](const int r) {
                            double *Lr = &Lc[r * nc];
                            for(int q = 0; q < r; q++) { Lr[q] = 0.0; }
                            Lr[r] = d_c_vol(r);
                            const int p0 = d_cbnd_by_c_off(r);
                            const int p1 = d_cbnd_by_c_off(r + 1);
                            for(int p = p0; p < p1; p++) {
                                const int idx_b = d_cbnd_by_c_idx(p);
                                const double gr = d_cbnd_by_c_g(p);
                                const int m = d_cbnd_m(idx_b);
                                const double wt_m = dt_step * d_cells(m).vol * d_kap(off + m) * gr;
                                if(wt_m == 0.0) { continue; }
                                const int q0 = d_cbnd_off(idx_b);
                                const int q1 = d_cbnd_off(idx_b + 1);
                                for(int qi = q0; qi < q1; qi++) {
                                    const int cq = d_cbnd_c(qi);
                                    if(cq <= r) { Lr[cq] += wt_m * d_cbnd_g(qi); }
                                }
                            }
                            sh_orig(r) = Lr[r];
                        });
                    Kokkos::single(Kokkos::PerTeam(tm), [&]() { sh_bad(0) = 0; });
                    tm.team_barrier();

                    for(int j = 0; j < nc; j++) {
                        Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                            const double diag = Lc[j * nc + j];
                            const double orig = sh_orig(j);
                            if(!isfinite(diag) || !isfinite(orig) || !(orig > 0.0) || !(diag > 1.0e-30 * orig)) {
                                sh_bad(0) = 1;
                            } else {
                                const double ljj = sqrt(diag);
                                Lc[j * nc + j] = ljj;
                                sh_sc(0) = 1.0 / ljj;
                            }
                        });
                        tm.team_barrier();
                        if(sh_bad(0)) { break; }
                        const double inv_ljj = sh_sc(0);
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, nc),
                            [&](const int r) {
                                if(r > j) { Lc[r * nc + j] *= inv_ljj; }
                            });
                        tm.team_barrier();
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, nc),
                            [&](const int r) {
                                if(r > j) {
                                    const double lrj = Lc[r * nc + j];
                                    double *Lr = &Lc[r * nc];
                                    for(int q = j + 1; q <= r; q++) {
                                        Lr[q] -= lrj * Lc[q * nc + j];
                                    }
                                }
                            });
                        tm.team_barrier();
                    }
                    if(sh_bad(0) == 0) {
                        /* Parallel column-independent inversion Lc -> Linv, then overwrite Lc with
                         * exact bit-symmetric Ac^{-1} = Linv^T * Linv for zero-barrier PCG matvecs. */
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, nc),
                            [&](const int c) {
                                for(int r = 0; r < c; r++) { Linv[r * nc + c] = 0.0; }
                                Linv[c * nc + c] = 1.0 / Lc[c * nc + c];
                                for(int r = c + 1; r < nc; r++) {
                                    const double *Lr = &Lc[r * nc];
                                    double sum = 0.0;
                                    for(int q = c; q < r; q++) { sum += Lr[q] * Linv[q * nc + c]; }
                                    Linv[r * nc + c] = -sum / Lr[r];
                                }
                            });
                        tm.team_barrier();
                        int bad_inv = 0;
                        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, nc),
                            [&](const int r, int &bacc) {
                                double *row_out = &Lc[r * nc];
                                for(int c = 0; c < nc; c++) {
                                    const int q0 = (r > c) ? r : c;
                                    double dot = 0.0;
                                    for(int q = q0; q < nc; q++) {
                                        dot += Linv[q * nc + r] * Linv[q * nc + c];
                                    }
                                    if(!isfinite(dot)) { bacc += 1; }
                                    row_out[c] = dot;
                                }
                            }, bad_inv);
                        Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                            if(bad_inv > 0) { sh_bad(0) = 1; }
                        });
                        tm.team_barrier();
                    }
                    Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                        d_coarse_ok(b) = (sh_bad(0) == 0) ? 1 : 0;
                    });
                });
        }

        bool fatal_breakdown = false;
        for(int sub = 0; sub < k_sub; sub++) {
            int n_act_sub = 0;
            for(int b = 0; b < n_bins; b++) { if(h_bin_act(b)) { n_act_sub++; } }
            if(n_act_sub == 0) { break; }

            /* Update sub-step initial u0 = E/V and rhs = V*u0 + dt_step * D^T(q_in) for active bins,
             * carrying the surviving incoming M1 flux moment directly into the Schur RHS. */
            Kokkos::parallel_for("cr_imp_init_u0", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
                KOKKOS_LAMBDA(const int idx) {
                    const int b = idx / n_core;
                    if(!d_bin_act(b)) { return; }
                    const int i = idx - b * n_core;
                    const int base = b * n_core;
                    const CrImplicitCellDev ci = d_cells(i);
                    const double u0i = (ci.vol > 0.0) ? (d_E(idx) / ci.vol) : 0.0;
                    double div_in = 0.0;
                    if(use_scalar_csr) {
                        const double qsi = d_qin_s(idx);
                        for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                            const CrParEdge ed = d_par_edges(e);
                            div_in += ed.wb_ij * qsi - ed.wb_ji * d_qin_s(base + ed.j);
                        }
                    } else {
                        const CrImplicitVec3d qi = d_qin(idx);
                        for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                            const CrImplicitCsrEdge ed = d_edges(e);
                            const CrImplicitVec3d qj = d_qin(base + ed.j);
                            div_in += (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z)
                                    - (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z);
                        }
                    }
                    d_u0(idx)  = u0i;
                    d_rhs(idx) = ci.vol * u0i + dt_step * div_in;
                });

            CrImplicitDevView dv{};
            dv.d_cells  = d_cells.data();
            dv.d_roff   = d_roff.data();
            dv.d_edges  = d_edges.data();
            dv.d_kap    = d_kap.data();
            dv.d_E      = d_E.data();
            dv.d_u0     = d_u0.data();
            dv.d_u_sol  = d_u.data();
            dv.d_invM   = d_invM.data();
            dv.d_u_warm = d_u_warm.data();
            dv.n_core   = n_core;
            dv.n_edges  = n_edges;
            dv.n_bins   = n_bins;
            dv.dt_w     = dt_step;

            bool have_warm = false;
            if(k_sub == 1 && sub == 0 && want_warm && hooks && hooks->predict_warm_dev) {
                exec.fence("cr_imp_pre_warm");
                have_warm = hooks->predict_warm_dev(hooks->ctx, &dv);
            }

            double surr_rtol = 0.0;
            if(have_warm && hooks && hooks->get_surrogate_rtol) {
                const double sr = hooks->get_surrogate_rtol(hooks->ctx);
                /* Never loosen solver convergence beyond classical CR_IMP_PCG_RTOL (1e-7). */
                if(std::isfinite(sr) && sr > 0.0 && sr <= CR_IMP_PCG_RTOL) { surr_rtol = sr; }
            }
            const double surr_rtol2 = (surr_rtol > 0.0 && surr_rtol < CR_IMP_PCG_RTOL) ? (surr_rtol * surr_rtol) : rtol2;

            const int use_warm_flag = have_warm ? 1 : 0;
            if(use_fused_team) {
                /* Single-kernel Team-per-Bin Mimetic D^T W D PCG for tiny workloads (n_bc <= 2048) */
                Kokkos::parallel_for("cr_imp_fused_pcg", tp_pcg,
                    KOKKOS_LAMBDA(const CrTeamMember &tm) {
                        const int b = tm.league_rank();
                        if(!d_bin_act(b)) { return; }
                        const int off = b * n_core;
                        CrScratchD sh_d(tm.team_scratch(0), 10);
                        CrScratchI sh_i(tm.team_scratch(0), 4);

                        Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, n_core),
                            [&](const int i) {
                                const int idx = off + i;
                                const double ui = d_u0(idx);
                                CrImplicitVec3d g{0.0, 0.0, 0.0};
                                for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                    const CrImplicitCsrEdge ed = d_edges(e);
                                    const double du = d_u0(off + ed.j) - ui;
                                    g.x += ed.w_ij.x * du; g.y += ed.w_ij.y * du; g.z += ed.w_ij.z * du;
                                }
                                d_q(idx) = cr_apply_W_tensor(d_cells(i), d_kap(idx), g);
                            });
                        tm.team_barrier();

                        double s_r2_cold = 0.0, s_b2 = 0.0;
                        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_core),
                            [&](const int i, double &acc) {
                                const int idx = off + i;
                                const CrImplicitVec3d qi = d_q(idx);
                                double div_q = 0.0;
                                for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                    const CrImplicitCsrEdge ed = d_edges(e);
                                    const CrImplicitVec3d qj = d_q(off + ed.j);
                                    div_q += (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z)
                                           - (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z);
                                }
                                const double rc = -dt_step * div_q;
                                d_r(idx) = rc;
                                acc += rc * rc;
                            }, s_r2_cold);
                        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_core),
                            [&](const int i, double &acc) { const double bv = d_rhs(off + i); acc += bv * bv; }, s_b2);
                        if(tm.team_rank() == 0) { sh_d(6) = s_r2_cold; sh_d(3) = s_b2; sh_i(2) = 0; }
                        tm.team_barrier();

                        if(use_warm_flag && sh_d(3) > 0.0 && sh_d(6) > rtol2 * sh_d(3)) {
                            int bad_w = 0;
                            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_core),
                                [&](const int i, int &bacc) {
                                    const int idx = off + i;
                                    const double uw = d_u_warm(idx);
                                    if(!isfinite(uw) || uw < 0.0) { bacc += 1; }
                                    CrImplicitVec3d g{0.0, 0.0, 0.0};
                                    for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                        const CrImplicitCsrEdge ed = d_edges(e);
                                        const double du = d_u_warm(off + ed.j) - uw;
                                        g.x += ed.w_ij.x * du; g.y += ed.w_ij.y * du; g.z += ed.w_ij.z * du;
                                    }
                                    d_q(idx) = cr_apply_W_tensor(d_cells(i), d_kap(idx), g);
                                }, bad_w);
                            tm.team_barrier();
                            double s_r2_warm = 0.0;
                            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_core),
                                [&](const int i, double &acc) {
                                    const int idx = off + i;
                                    const CrImplicitVec3d qi = d_q(idx);
                                    double div_q = 0.0;
                                    for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                        const CrImplicitCsrEdge ed = d_edges(e);
                                        const CrImplicitVec3d qj = d_q(off + ed.j);
                                        div_q += (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z)
                                               - (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z);
                                    }
                                    const double rw = d_rhs(idx) - (d_cells(i).vol * d_u_warm(idx) + dt_step * div_q);
                                    d_Ap(idx) = rw;
                                    acc += rw * rw;
                                }, s_r2_warm);
                            if(tm.team_rank() == 0) {
                                sh_d(7) = s_r2_warm;
                                if(bad_w == 0 && isfinite(s_r2_warm) && s_r2_warm < sh_d(6)) { sh_i(2) = 1; }
                            }
                            tm.team_barrier();
                        }

                        const int take_warm = sh_i(2);
                        const double b_rtol2 = take_warm ? surr_rtol2 : rtol2;
                        double s_rz0 = 0.0;
                        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_core),
                            [&](const int i, double &acc) {
                                const int idx = off + i;
                                const double u_init = take_warm ? d_u_warm(idx) : d_u0(idx);
                                const double r_init = take_warm ? d_Ap(idx)     : d_r(idx);
                                const double z_init = d_invM(idx) * r_init;
                                d_u(idx) = u_init; d_r(idx) = r_init; d_z(idx) = z_init; d_p(idx) = z_init;
                                acc += r_init * z_init;
                            }, s_rz0);
                        if(tm.team_rank() == 0) {
                            const double r2_0 = take_warm ? sh_d(7) : sh_d(6);
                            const double b2_0 = sh_d(3);
                            sh_d(0) = s_rz0; sh_d(2) = r2_0; sh_i(3) = 0;
                            int brk = (!isfinite(s_rz0) || !isfinite(r2_0) || !isfinite(b2_0)) ? 1 : 0;
                            int cnv = 0;
                            if(!brk) {
                                if(b2_0 <= 0.0) { cnv = (r2_0 <= 0.0) ? 1 : 0; if(r2_0 > 0.0) { brk = 1; } }
                                else            { cnv = (r2_0 <= b_rtol2 * b2_0) ? 1 : 0; }
                            }
                            sh_i(0) = cnv; sh_i(1) = brk;
                        }
                        tm.team_barrier();

                        for(int it = 0; it < CR_IMP_PCG_MAX_ITERS; it++) {
                            if(sh_i(0) || sh_i(1)) { break; }
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, n_core),
                                [&](const int i) {
                                    const int idx = off + i;
                                    const double pi = d_p(idx);
                                    CrImplicitVec3d g{0.0, 0.0, 0.0};
                                    for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                        const CrImplicitCsrEdge ed = d_edges(e);
                                        const double dp = d_p(off + ed.j) - pi;
                                        g.x += ed.w_ij.x * dp; g.y += ed.w_ij.y * dp; g.z += ed.w_ij.z * dp;
                                    }
                                    d_q(idx) = cr_apply_W_tensor(d_cells(i), d_kap(idx), g);
                                });
                            tm.team_barrier();
                            double s_pAp = 0.0;
                            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_core),
                                [&](const int i, double &acc) {
                                    const int idx = off + i;
                                    const CrImplicitVec3d qi = d_q(idx);
                                    double div_q = 0.0;
                                    for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                        const CrImplicitCsrEdge ed = d_edges(e);
                                        const CrImplicitVec3d qj = d_q(off + ed.j);
                                        div_q += (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z)
                                               - (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z);
                                    }
                                    const double pi  = d_p(idx);
                                    const double api = d_cells(i).vol * pi + dt_step * div_q;
                                    d_Ap(idx) = api;
                                    acc += pi * api;
                                }, s_pAp);
                            if(tm.team_rank() == 0) {
                                const double rz_old = sh_d(0);
                                sh_d(1) = rz_old;
                                if(!isfinite(s_pAp) || !(s_pAp > 0.0) || !isfinite(rz_old)) { sh_i(1) = 1; }
                                else { sh_d(4) = rz_old / s_pAp; }
                            }
                            tm.team_barrier();
                            if(sh_i(1)) { break; }

                            const double alpha = sh_d(4);
                            double s_rz = 0.0, s_r2 = 0.0;
                            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_core),
                                [&](const int i, double &acc_rz) {
                                    const int idx = off + i;
                                    d_u(idx) += alpha * d_p(idx);
                                    const double rnew = d_r(idx) - alpha * d_Ap(idx);
                                    const double znew = d_invM(idx) * rnew;
                                    d_r(idx) = rnew; d_z(idx) = znew;
                                    acc_rz += rnew * znew;
                                }, s_rz);
                            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_core),
                                [&](const int i, double &acc_r2) { const double rv = d_r(off + i); acc_r2 += rv * rv; }, s_r2);
                            if(tm.team_rank() == 0) {
                                sh_d(0) = s_rz; sh_d(2) = s_r2; sh_i(3) = it + 1;
                                if(!isfinite(s_rz) || !isfinite(s_r2)) { sh_i(1) = 1; }
                                else if(s_r2 <= b_rtol2 * sh_d(3))     { sh_i(0) = 1; }
                                else if(!(sh_d(1) > 0.0))              { sh_i(1) = 1; }
                                else                                   { sh_d(5) = s_rz / sh_d(1); }
                            }
                            tm.team_barrier();
                            if(sh_i(0) || sh_i(1)) { break; }

                            const double beta = sh_d(5);
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, n_core),
                                [&](const int i) { const int idx = off + i; d_p(idx) = d_z(idx) + beta * d_p(idx); });
                            tm.team_barrier();
                        }

                        if(tm.team_rank() == 0) {
                            d_r2(b) = sh_d(2); d_b2(b) = sh_d(3);
                            d_conv(b) = sh_i(0); d_broken(b) = sh_i(1);
                            d_warm_used(b) = sh_i(2); d_iters(b) = sh_i(3);
                        }
                    });
            } else {
                /* High-occupancy multi-block PCG (zero cross-team atomics; fixed-order partial-sum
                 * reductions reproducible for fixed backend/team size, active-bin compaction,
                 * pre-projected scalar field-aligned CSR, and exact-SPD 2-Level Additive Schwarz
                 * preconditioning when all cells have B != 0). */
                Kokkos::parallel_for("cr_imp_mb_zero0", Kokkos::RangePolicy<CrExecSpace>(exec, 0, n_bins),
                    KOKKOS_LAMBDA(const int b) {
                        d_r2(b) = 0.0; d_b2(b) = 0.0; d_rz_mb(b) = 0.0; d_pAp_mb(b) = 0.0;
                        d_r2w_mb(b) = 0.0; d_badw_mb(b) = 0; d_warm_used(b) = 0;
                        d_conv(b) = d_bin_act(b) ? 0 : 1;
                        d_broken(b) = 0; d_iters(b) = 0;
                    });
                if(use_scalar_csr) {
                    Kokkos::parallel_for("cr_imp_mb_q0_par", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
                        KOKKOS_LAMBDA(const int idx) {
                            const int b = idx / n_core;
                            if(!d_bin_act(b)) { return; }
                            const int i = idx - b * n_core;
                            const int off = b * n_core;
                            const double ui = d_u0(idx);
                            double gb = 0.0;
                            for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                const CrParEdge ed = d_par_edges(e);
                                gb += ed.wb_ij * (d_u0(off + ed.j) - ui);
                            }
                            d_qs(idx) = d_cells(i).vol * d_kap(idx) * gb;
                        });
                    Kokkos::parallel_for("cr_imp_mb_r0_par", tp_chunk,
                        KOKKOS_LAMBDA(const CrTeamMember &tm) {
                            const int l = tm.league_rank();
                            const int b = l / n_chunks;
                            if(!d_bin_act(b)) { return; }
                            const int c = l - b * n_chunks;
                            const int i0 = c * kChunk;
                            const int len = (i0 + kChunk <= n_core) ? kChunk : (n_core - i0);
                            const int off = b * n_core;
                            double t_r2 = 0.0, t_b2 = 0.0;
                            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, len),
                                [&](const int t, double &acc_r2) {
                                    const int i = i0 + t;
                                    const int idx = off + i;
                                    const double qi = d_qs(idx);
                                    double div_q = 0.0;
                                    for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                        const CrParEdge ed = d_par_edges(e);
                                        div_q += ed.wb_ji * d_qs(off + ed.j) - ed.wb_ij * qi;
                                    }
                                    const double rc = -dt_step * div_q;
                                    d_r(idx) = rc;
                                    acc_r2 += rc * rc;
                                }, t_r2);
                            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, len),
                                [&](const int t, double &acc_b2) {
                                    const double bv = d_rhs(off + i0 + t);
                                    acc_b2 += bv * bv;
                                }, t_b2);
                            Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                                d_part1(l) = t_r2;
                                d_part2(l) = t_b2;
                            });
                        });
                } else {
                    Kokkos::parallel_for("cr_imp_mb_q0", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
                        KOKKOS_LAMBDA(const int idx) {
                            const int b = idx / n_core;
                            if(!d_bin_act(b)) { return; }
                            const int i = idx - b * n_core;
                            const int off = b * n_core;
                            const double ui = d_u0(idx);
                            CrImplicitVec3d g{0.0, 0.0, 0.0};
                            for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                const CrImplicitCsrEdge ed = d_edges(e);
                                const double du = d_u0(off + ed.j) - ui;
                                g.x += ed.w_ij.x * du; g.y += ed.w_ij.y * du; g.z += ed.w_ij.z * du;
                            }
                            d_q(idx) = cr_apply_W_tensor(d_cells(i), d_kap(idx), g);
                        });
                    Kokkos::parallel_for("cr_imp_mb_r0", tp_chunk,
                        KOKKOS_LAMBDA(const CrTeamMember &tm) {
                            const int l = tm.league_rank();
                            const int b = l / n_chunks;
                            if(!d_bin_act(b)) { return; }
                            const int c = l - b * n_chunks;
                            const int i0 = c * kChunk;
                            const int len = (i0 + kChunk <= n_core) ? kChunk : (n_core - i0);
                            const int off = b * n_core;
                            double t_r2 = 0.0, t_b2 = 0.0;
                            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, len),
                                [&](const int t, double &acc_r2) {
                                    const int i = i0 + t;
                                    const int idx = off + i;
                                    const CrImplicitVec3d qi = d_q(idx);
                                    double div_q = 0.0;
                                    for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                        const CrImplicitCsrEdge ed = d_edges(e);
                                        const CrImplicitVec3d qj = d_q(off + ed.j);
                                        div_q += (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z)
                                               - (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z);
                                    }
                                    const double rc = -dt_step * div_q;
                                    d_r(idx) = rc;
                                    acc_r2 += rc * rc;
                                }, t_r2);
                            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, len),
                                [&](const int t, double &acc_b2) {
                                    const double bv = d_rhs(off + i0 + t);
                                    acc_b2 += bv * bv;
                                }, t_b2);
                            Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                                d_part1(l) = t_r2;
                                d_part2(l) = t_b2;
                            });
                        });
                }
                Kokkos::parallel_for("cr_imp_mb_r0_red", Kokkos::RangePolicy<CrExecSpace>(exec, 0, n_bins),
                    KOKKOS_LAMBDA(const int b) {
                        if(!d_bin_act(b)) { return; }
                        double sr2 = 0.0, sb2 = 0.0;
                        const int base = b * n_chunks;
                        for(int c = 0; c < n_chunks; c++) {
                            sr2 += d_part1(base + c);
                            sb2 += d_part2(base + c);
                        }
                        d_r2(b) = sr2;
                        d_b2(b) = sb2;
                    });
                if(use_warm_flag) {
                    if(use_scalar_csr) {
                        Kokkos::parallel_for("cr_imp_mb_qw_par", tp_chunk,
                            KOKKOS_LAMBDA(const CrTeamMember &tm) {
                                const int l = tm.league_rank();
                                const int b = l / n_chunks;
                                if(!d_bin_act(b)) { return; }
                                const int c = l - b * n_chunks;
                                const int i0 = c * kChunk;
                                const int len = (i0 + kChunk <= n_core) ? kChunk : (n_core - i0);
                                const int off = b * n_core;
                                int t_bad = 0;
                                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, len),
                                    [&](const int t, int &bacc) {
                                        const int i = i0 + t;
                                        const int idx = off + i;
                                        const double uw = d_u_warm(idx);
                                        if(!isfinite(uw) || uw < 0.0) { bacc += 1; }
                                        double gb = 0.0;
                                        for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                            const CrParEdge ed = d_par_edges(e);
                                            gb += ed.wb_ij * (d_u_warm(off + ed.j) - uw);
                                        }
                                        d_qs(idx) = d_cells(i).vol * d_kap(idx) * gb;
                                    }, t_bad);
                                Kokkos::single(Kokkos::PerTeam(tm), [&]() { d_part_i(l) = t_bad; });
                            });
                        Kokkos::parallel_for("cr_imp_mb_rw_par", tp_chunk,
                            KOKKOS_LAMBDA(const CrTeamMember &tm) {
                                const int l = tm.league_rank();
                                const int b = l / n_chunks;
                                if(!d_bin_act(b)) { return; }
                                const int c = l - b * n_chunks;
                                const int i0 = c * kChunk;
                                const int len = (i0 + kChunk <= n_core) ? kChunk : (n_core - i0);
                                const int off = b * n_core;
                                double t_r2w = 0.0;
                                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, len),
                                    [&](const int t, double &acc) {
                                        const int i = i0 + t;
                                        const int idx = off + i;
                                        const double qi = d_qs(idx);
                                        double div_q = 0.0;
                                        for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                            const CrParEdge ed = d_par_edges(e);
                                            div_q += ed.wb_ji * d_qs(off + ed.j) - ed.wb_ij * qi;
                                        }
                                        const double rw = d_rhs(idx) - (d_cells(i).vol * d_u_warm(idx) + dt_step * div_q);
                                        d_Ap(idx) = rw;
                                        acc += rw * rw;
                                    }, t_r2w);
                                Kokkos::single(Kokkos::PerTeam(tm), [&]() { d_part1(l) = t_r2w; });
                            });
                    } else {
                        Kokkos::parallel_for("cr_imp_mb_qw", tp_chunk,
                            KOKKOS_LAMBDA(const CrTeamMember &tm) {
                                const int l = tm.league_rank();
                                const int b = l / n_chunks;
                                if(!d_bin_act(b)) { return; }
                                const int c = l - b * n_chunks;
                                const int i0 = c * kChunk;
                                const int len = (i0 + kChunk <= n_core) ? kChunk : (n_core - i0);
                                const int off = b * n_core;
                                int t_bad = 0;
                                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, len),
                                    [&](const int t, int &bacc) {
                                        const int i = i0 + t;
                                        const int idx = off + i;
                                        const double uw = d_u_warm(idx);
                                        if(!isfinite(uw) || uw < 0.0) { bacc += 1; }
                                        CrImplicitVec3d g{0.0, 0.0, 0.0};
                                        for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                            const CrImplicitCsrEdge ed = d_edges(e);
                                            const double du = d_u_warm(off + ed.j) - uw;
                                            g.x += ed.w_ij.x * du; g.y += ed.w_ij.y * du; g.z += ed.w_ij.z * du;
                                        }
                                        d_q(idx) = cr_apply_W_tensor(d_cells(i), d_kap(idx), g);
                                    }, t_bad);
                                Kokkos::single(Kokkos::PerTeam(tm), [&]() { d_part_i(l) = t_bad; });
                            });
                        Kokkos::parallel_for("cr_imp_mb_rw", tp_chunk,
                            KOKKOS_LAMBDA(const CrTeamMember &tm) {
                                const int l = tm.league_rank();
                                const int b = l / n_chunks;
                                if(!d_bin_act(b)) { return; }
                                const int c = l - b * n_chunks;
                                const int i0 = c * kChunk;
                                const int len = (i0 + kChunk <= n_core) ? kChunk : (n_core - i0);
                                const int off = b * n_core;
                                double t_r2w = 0.0;
                                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, len),
                                    [&](const int t, double &acc) {
                                        const int i = i0 + t;
                                        const int idx = off + i;
                                        const CrImplicitVec3d qi = d_q(idx);
                                        double div_q = 0.0;
                                        for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                            const CrImplicitCsrEdge ed = d_edges(e);
                                            const CrImplicitVec3d qj = d_q(off + ed.j);
                                            div_q += (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z)
                                                   - (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z);
                                        }
                                        const double rw = d_rhs(idx) - (d_cells(i).vol * d_u_warm(idx) + dt_step * div_q);
                                        d_Ap(idx) = rw;
                                        acc += rw * rw;
                                    }, t_r2w);
                                Kokkos::single(Kokkos::PerTeam(tm), [&]() { d_part1(l) = t_r2w; });
                            });
                    }
                    Kokkos::parallel_for("cr_imp_mb_wchoose", Kokkos::RangePolicy<CrExecSpace>(exec, 0, n_bins),
                        KOKKOS_LAMBDA(const int b) {
                            if(!d_bin_act(b)) { return; }
                            const int base = b * n_chunks;
                            int bad_tot = 0;
                            double r2w_tot = 0.0;
                            for(int c = 0; c < n_chunks; c++) {
                                bad_tot += d_part_i(base + c);
                                r2w_tot += d_part1(base + c);
                            }
                            d_badw_mb(b) = bad_tot;
                            d_r2w_mb(b)  = r2w_tot;
                            if(bad_tot == 0 && d_b2(b) > 0.0 && d_r2(b) > rtol2 * d_b2(b) &&
                               isfinite(r2w_tot) && r2w_tot < d_r2(b)) {
                                d_warm_used(b) = 1;
                                d_r2(b)        = r2w_tot;
                            }
                        });
                }

                if(use_schwarz) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                    CrBlkPolicy    tp_blk_init(exec, n_bins * n_blk, 32);
                    CrCoarsePolicy tp_crs_init(exec, n_bins, 128);
#else
                    CrBlkPolicy    tp_blk_init(exec, n_bins * n_blk, Kokkos::AUTO);
                    CrCoarsePolicy tp_crs_init(exec, n_bins, Kokkos::AUTO);
#endif
                    tp_blk_init.set_scratch_size(0, Kokkos::PerTeam(blk_solve_scratch));
                    tp_crs_init.set_scratch_size(0, Kokkos::PerTeam(coarse_solve_scratch));

                    Kokkos::parallel_for("cr_imp_mb_init_fine", tp_blk_init,
                        KOKKOS_LAMBDA(const CrBlkMember &tm) {
                            const int l = tm.league_rank();
                            const int b = l / n_blk;
                            if(!d_bin_act(b)) { return; }
                            const int k = l - b * n_blk;
                            const int off = b * n_core;
                            const int p0  = d_blk_off(k);
                            const int s_k = d_blk_off(k + 1) - p0;
                            const int tw  = d_warm_used(b);
                            const int bok = d_blk_ok(l);
                            CrScratchD sh_v(tm.team_scratch(0), 2 * CR_IMP_BLK_MAX);

                            Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, s_k),
                                [&](const int t) {
                                    const int i   = d_blk_cells(p0 + t);
                                    const int idx = off + i;
                                    const double ui = tw ? d_u_warm(idx) : d_u0(idx);
                                    const double ri = tw ? d_Ap(idx)     : d_r(idx);
                                    d_u(idx) = ui;
                                    d_r(idx) = ri;
                                    sh_v(t)  = ri;
                                });
                            tm.team_barrier();
                            if(bok) {
                                const double *Ainv = &d_Ainv_blk((size_t)b * (size_t)blk_mat_nnz + (size_t)d_blk_mat_off(k));
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, s_k),
                                    [&](const int r) {
                                        double zr = 0.0;
                                        for(int c = 0; c < s_k; c++) {
                                            zr += Ainv[c * s_k + r] * sh_v(c);
                                        }
                                        sh_v(CR_IMP_BLK_MAX + r) = zr;
                                        d_z(off + d_blk_cells(p0 + r)) = zr;
                                    });
                            } else {
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, s_k),
                                    [&](const int r) {
                                        const int idx = off + d_blk_cells(p0 + r);
                                        const double zr = d_invM(idx) * sh_v(r);
                                        sh_v(CR_IMP_BLK_MAX + r) = zr;
                                        d_z(idx) = zr;
                                    });
                            }
                            tm.team_barrier();
                            Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                                double b_rz = 0.0, b_rs = 0.0;
                                for(int t = 0; t < s_k; t++) {
                                    const double rt = sh_v(t);
                                    b_rz += rt * sh_v(CR_IMP_BLK_MAX + t);
                                    b_rs += rt;
                                }
                                d_blk_rz(l)   = b_rz;
                                d_blk_rsum(l) = b_rs;
                            });
                        });

                    Kokkos::parallel_for("cr_imp_mb_init_coarse", tp_crs_init,
                        KOKKOS_LAMBDA(const CrCoarseMember &tm) {
                            const int b = tm.league_rank();
                            if(!d_bin_act(b)) { return; }
                            const int bbase = b * n_blk;
                            const int cok   = d_coarse_ok(b);
                            CrScratchD sh_buf(tm.team_scratch(0), 4 * CR_IMP_COARSE_MAX);
                            double *sh_rc  = &sh_buf(0);
                            double *sh_xc  = &sh_buf(CR_IMP_COARSE_MAX);
                            double *sh_brz = &sh_buf(2 * CR_IMP_COARSE_MAX);

                            Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, nc),
                                [&](const int c) {
                                    double s_rs = 0.0, s_rz = 0.0;
                                    const int k0 = d_c_blk_off(c), k1 = d_c_blk_off(c + 1);
                                    for(int k = k0; k < k1; k++) {
                                        s_rs += d_blk_rsum(bbase + k);
                                        s_rz += d_blk_rz(bbase + k);
                                    }
                                    sh_rc[c]  = s_rs;
                                    sh_brz[c] = s_rz;
                                });
                            tm.team_barrier();
                            if(cok) {
                                const double *Ac_inv = &d_Ainv_coarse((size_t)b * (size_t)nc * (size_t)nc);
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, nc),
                                    [&](const int r) {
                                        double xr = 0.0;
                                        for(int c = 0; c < nc; c++) { xr += Ac_inv[c * nc + r] * sh_rc[c]; }
                                        sh_xc[r] = xr;
                                        d_xc(b * nc + r) = xr;
                                    });
                            } else {
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, nc),
                                    [&](const int c) { sh_xc[c] = 0.0; d_xc(b * nc + c) = 0.0; });
                            }
                            tm.team_barrier();
                            Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                                double s_rz = 0.0;
                                for(int c = 0; c < nc; c++) { s_rz += sh_brz[c]; }
                                if(cok) {
                                    for(int c = 0; c < nc; c++) { s_rz += sh_rc[c] * sh_xc[c]; }
                                }
                                d_rz_mb(b) = s_rz;
                                const double s_r2 = d_r2(b), s_b2 = d_b2(b);
                                const double b_rtol2 = d_warm_used(b) ? surr_rtol2 : rtol2;
                                int brk = (!isfinite(s_rz) || !isfinite(s_r2) || !isfinite(s_b2)) ? 1 : 0;
                                int cnv = 0;
                                if(!brk) {
                                    if(s_b2 <= 0.0) { cnv = (s_r2 <= 0.0) ? 1 : 0; if(s_r2 > 0.0) { brk = 1; } }
                                    else            { cnv = (s_r2 <= b_rtol2 * s_b2) ? 1 : 0; }
                                }
                                d_conv(b) = cnv; d_broken(b) = brk; d_pAp_mb(b) = 0.0;
                            });
                        });

                    Kokkos::parallel_for("cr_imp_mb_init_p0", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
                        KOKKOS_LAMBDA(const int idx) {
                            const int b = idx / n_core;
                            if(!d_bin_act(b)) { return; }
                            const int i = idx - b * n_core;
                            d_p(idx) = d_z(idx) + d_xc(b * nc + d_c_id(i));
                        });
                } else {
                    Kokkos::parallel_for("cr_imp_mb_init_p", tp_chunk,
                        KOKKOS_LAMBDA(const CrTeamMember &tm) {
                            const int l = tm.league_rank();
                            const int b = l / n_chunks;
                            if(!d_bin_act(b)) { return; }
                            const int c = l - b * n_chunks;
                            const int i0 = c * kChunk;
                            const int len = (i0 + kChunk <= n_core) ? kChunk : (n_core - i0);
                            const int off = b * n_core;
                            const int tw = d_warm_used(b);
                            double t_rz = 0.0;
                            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, len),
                                [&](const int t, double &acc) {
                                    const int idx = off + i0 + t;
                                    const double ui = tw ? d_u_warm(idx) : d_u0(idx);
                                    const double ri = tw ? d_Ap(idx)     : d_r(idx);
                                    const double zi = d_invM(idx) * ri;
                                    d_u(idx) = ui; d_r(idx) = ri; d_z(idx) = zi; d_p(idx) = zi;
                                    acc += ri * zi;
                                }, t_rz);
                            Kokkos::single(Kokkos::PerTeam(tm), [&]() { d_part1(l) = t_rz; });
                        });
                    Kokkos::parallel_for("cr_imp_mb_chk0", Kokkos::RangePolicy<CrExecSpace>(exec, 0, n_bins),
                        KOKKOS_LAMBDA(const int b) {
                            if(!d_bin_act(b)) { return; }
                            const int base = b * n_chunks;
                            double s_rz = 0.0;
                            for(int c = 0; c < n_chunks; c++) { s_rz += d_part1(base + c); }
                            d_rz_mb(b) = s_rz;
                            const double s_r2 = d_r2(b), s_b2 = d_b2(b);
                            const double b_rtol2 = d_warm_used(b) ? surr_rtol2 : rtol2;
                            int brk = (!isfinite(s_rz) || !isfinite(s_r2) || !isfinite(s_b2)) ? 1 : 0;
                            int cnv = 0;
                            if(!brk) {
                                if(s_b2 <= 0.0) { cnv = (s_r2 <= 0.0) ? 1 : 0; if(s_r2 > 0.0) { brk = 1; } }
                                else            { cnv = (s_r2 <= b_rtol2 * s_b2) ? 1 : 0; }
                            }
                            d_conv(b) = cnv; d_broken(b) = brk; d_pAp_mb(b) = 0.0;
                        });
                }

                int n_act = 0;
                for(int it = 0; it < CR_IMP_PCG_MAX_ITERS; it++) {
                    if((it % 32) == 0) {
                        Kokkos::deep_copy(exec, h_conv,   d_conv);
                        Kokkos::deep_copy(exec, h_broken, d_broken);
                        exec.fence("cr_imp_mb_chk");
                        n_act = 0;
                        for(int b = 0; b < n_bins; b++) {
                            if(!h_conv(b) && !h_broken(b)) {
                                h_act_list(n_act++) = b;
                            }
                        }
                        if(n_act == 0) { break; }
                        Kokkos::deep_copy(exec, d_act_list, h_act_list);
                    }
                    const int n_act_core = n_act * n_core;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                    CrTeamPolicy tp_chunk_act(exec, n_act * n_chunks, 256);
#else
                    CrTeamPolicy tp_chunk_act(exec, n_act * n_chunks, Kokkos::AUTO);
#endif
                    if(use_scalar_csr) {
                        Kokkos::parallel_for("cr_imp_mb_q_par", Kokkos::RangePolicy<CrExecSpace>(exec, 0, n_act_core),
                            KOKKOS_LAMBDA(const int idx_a) {
                                const int a = idx_a / n_core;
                                const int b = d_act_list(a);
                                if(d_conv(b) || d_broken(b)) { return; }
                                const int i = idx_a - a * n_core;
                                const int off = b * n_core;
                                const int idx = off + i;
                                const double pi = d_p(idx);
                                double gb = 0.0;
                                for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                    const CrParEdge ed = d_par_edges(e);
                                    gb += ed.wb_ij * (d_p(off + ed.j) - pi);
                                }
                                d_qs(idx) = d_cells(i).vol * d_kap(idx) * gb;
                            });
                        Kokkos::parallel_for("cr_imp_mb_Ap_par", tp_chunk_act,
                            KOKKOS_LAMBDA(const CrTeamMember &tm) {
                                const int la = tm.league_rank();
                                const int a  = la / n_chunks;
                                const int b  = d_act_list(a);
                                if(d_conv(b) || d_broken(b)) { return; }
                                const int c  = la - a * n_chunks;
                                const int i0 = c * kChunk;
                                const int len = (i0 + kChunk <= n_core) ? kChunk : (n_core - i0);
                                const int off = b * n_core;
                                double t_pAp = 0.0;
                                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, len),
                                    [&](const int t, double &acc) {
                                        const int i = i0 + t;
                                        const int idx = off + i;
                                        const double qi = d_qs(idx);
                                        double div_q = 0.0;
                                        for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                            const CrParEdge ed = d_par_edges(e);
                                            div_q += ed.wb_ji * d_qs(off + ed.j) - ed.wb_ij * qi;
                                        }
                                        const double pi  = d_p(idx);
                                        const double api = d_cells(i).vol * pi + dt_step * div_q;
                                        d_Ap(idx) = api;
                                        acc += pi * api;
                                    }, t_pAp);
                                Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                                    d_part1(b * n_chunks + c) = t_pAp;
                                });
                            });
                    } else {
                        Kokkos::parallel_for("cr_imp_mb_q", Kokkos::RangePolicy<CrExecSpace>(exec, 0, n_act_core),
                            KOKKOS_LAMBDA(const int idx_a) {
                                const int a = idx_a / n_core;
                                const int b = d_act_list(a);
                                if(d_conv(b) || d_broken(b)) { return; }
                                const int i = idx_a - a * n_core;
                                const int off = b * n_core;
                                const int idx = off + i;
                                const double pi = d_p(idx);
                                CrImplicitVec3d g{0.0, 0.0, 0.0};
                                for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                    const CrImplicitCsrEdge ed = d_edges(e);
                                    const double dp = d_p(off + ed.j) - pi;
                                    g.x += ed.w_ij.x * dp; g.y += ed.w_ij.y * dp; g.z += ed.w_ij.z * dp;
                                }
                                d_q(idx) = cr_apply_W_tensor(d_cells(i), d_kap(idx), g);
                            });
                        Kokkos::parallel_for("cr_imp_mb_Ap", tp_chunk_act,
                            KOKKOS_LAMBDA(const CrTeamMember &tm) {
                                const int la = tm.league_rank();
                                const int a  = la / n_chunks;
                                const int b  = d_act_list(a);
                                if(d_conv(b) || d_broken(b)) { return; }
                                const int c  = la - a * n_chunks;
                                const int i0 = c * kChunk;
                                const int len = (i0 + kChunk <= n_core) ? kChunk : (n_core - i0);
                                const int off = b * n_core;
                                double t_pAp = 0.0;
                                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, len),
                                    [&](const int t, double &acc) {
                                        const int i = i0 + t;
                                        const int idx = off + i;
                                        const CrImplicitVec3d qi = d_q(idx);
                                        double div_q = 0.0;
                                        for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                            const CrImplicitCsrEdge ed = d_edges(e);
                                            const CrImplicitVec3d qj = d_q(off + ed.j);
                                            div_q += (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z)
                                                   - (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z);
                                        }
                                        const double pi  = d_p(idx);
                                        const double api = d_cells(i).vol * pi + dt_step * div_q;
                                        d_Ap(idx) = api;
                                        acc += pi * api;
                                    }, t_pAp);
                                Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                                    d_part1(b * n_chunks + c) = t_pAp;
                                });
                            });
                    }
                    Kokkos::parallel_for("cr_imp_mb_alpha", Kokkos::RangePolicy<CrExecSpace>(exec, 0, n_act),
                        KOKKOS_LAMBDA(const int a) {
                            const int b = d_act_list(a);
                            if(d_conv(b) || d_broken(b)) { return; }
                            const int base = b * n_chunks;
                            double s_pAp = 0.0;
                            for(int c = 0; c < n_chunks; c++) { s_pAp += d_part1(base + c); }
                            d_pAp_mb(b) = s_pAp;
                            const double rz_old = d_rz_mb(b);
                            d_rzo_mb(b) = rz_old;
                            if(!isfinite(s_pAp) || !(s_pAp > 0.0) || !isfinite(rz_old)) {
                                d_broken(b) = 1;
                            } else {
                                d_alp_mb(b) = rz_old / s_pAp;
                            }
                        });

                    if(use_schwarz) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                        CrBlkPolicy    tp_blk_act(exec, n_act * n_blk, 32);
                        CrCoarsePolicy tp_crs_act(exec, n_act, 128);
#else
                        CrBlkPolicy    tp_blk_act(exec, n_act * n_blk, Kokkos::AUTO);
                        CrCoarsePolicy tp_crs_act(exec, n_act, Kokkos::AUTO);
#endif
                        tp_blk_act.set_scratch_size(0, Kokkos::PerTeam(blk_solve_scratch));
                        tp_crs_act.set_scratch_size(0, Kokkos::PerTeam(coarse_solve_scratch));

                        Kokkos::parallel_for("cr_imp_mb_upd_fine", tp_blk_act,
                            KOKKOS_LAMBDA(const CrBlkMember &tm) {
                                const int la = tm.league_rank();
                                const int a  = la / n_blk;
                                const int b  = d_act_list(a);
                                if(d_conv(b) || d_broken(b)) { return; }
                                const int k   = la - a * n_blk;
                                const int lb  = b * n_blk + k;
                                const int off = b * n_core;
                                const int p0  = d_blk_off(k);
                                const int s_k = d_blk_off(k + 1) - p0;
                                const double alpha = d_alp_mb(b);
                                const int bok = d_blk_ok(lb);
                                CrScratchD sh_v(tm.team_scratch(0), 2 * CR_IMP_BLK_MAX);

                                Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, s_k),
                                    [&](const int t) {
                                        const int idx = off + d_blk_cells(p0 + t);
                                        d_u(idx) += alpha * d_p(idx);
                                        const double rnew = d_r(idx) - alpha * d_Ap(idx);
                                        d_r(idx) = rnew;
                                        sh_v(t)  = rnew;
                                    });
                                tm.team_barrier();
                                if(bok) {
                                    const double *Ainv = &d_Ainv_blk((size_t)b * (size_t)blk_mat_nnz + (size_t)d_blk_mat_off(k));
                                    Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, s_k),
                                        [&](const int r) {
                                            double zr = 0.0;
                                            for(int c = 0; c < s_k; c++) {
                                                zr += Ainv[c * s_k + r] * sh_v(c);
                                            }
                                            sh_v(CR_IMP_BLK_MAX + r) = zr;
                                            d_z(off + d_blk_cells(p0 + r)) = zr;
                                        });
                                } else {
                                    Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, s_k),
                                        [&](const int r) {
                                            const int idx = off + d_blk_cells(p0 + r);
                                            const double zr = d_invM(idx) * sh_v(r);
                                            sh_v(CR_IMP_BLK_MAX + r) = zr;
                                            d_z(idx) = zr;
                                        });
                                }
                                tm.team_barrier();
                                Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                                    double b_r2 = 0.0, b_rz = 0.0, b_rs = 0.0;
                                    for(int t = 0; t < s_k; t++) {
                                        const double rt = sh_v(t);
                                        b_r2 += rt * rt;
                                        b_rz += rt * sh_v(CR_IMP_BLK_MAX + t);
                                        b_rs += rt;
                                    }
                                    d_blk_r2(lb)   = b_r2;
                                    d_blk_rz(lb)   = b_rz;
                                    d_blk_rsum(lb) = b_rs;
                                });
                            });

                        Kokkos::parallel_for("cr_imp_mb_coarse_beta", tp_crs_act,
                            KOKKOS_LAMBDA(const CrCoarseMember &tm) {
                                const int a = tm.league_rank();
                                const int b = d_act_list(a);
                                if(d_conv(b) || d_broken(b)) { return; }
                                const int bbase = b * n_blk;
                                const int cok   = d_coarse_ok(b);
                                CrScratchD sh_buf(tm.team_scratch(0), 4 * CR_IMP_COARSE_MAX);
                                double *sh_rc  = &sh_buf(0);
                                double *sh_xc  = &sh_buf(CR_IMP_COARSE_MAX);
                                double *sh_br2 = &sh_buf(2 * CR_IMP_COARSE_MAX);
                                double *sh_brz = &sh_buf(3 * CR_IMP_COARSE_MAX);

                                Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, nc),
                                    [&](const int c) {
                                        double s_r2 = 0.0, s_rz = 0.0, s_rs = 0.0;
                                        const int k0 = d_c_blk_off(c), k1 = d_c_blk_off(c + 1);
                                        for(int k = k0; k < k1; k++) {
                                            s_r2 += d_blk_r2(bbase + k);
                                            s_rz += d_blk_rz(bbase + k);
                                            s_rs += d_blk_rsum(bbase + k);
                                        }
                                        sh_rc[c]  = s_rs;
                                        sh_br2[c] = s_r2;
                                        sh_brz[c] = s_rz;
                                    });
                                tm.team_barrier();
                                if(cok) {
                                    const double *Ac_inv = &d_Ainv_coarse((size_t)b * (size_t)nc * (size_t)nc);
                                    Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, nc),
                                        [&](const int r) {
                                            double xr = 0.0;
                                            for(int c = 0; c < nc; c++) { xr += Ac_inv[c * nc + r] * sh_rc[c]; }
                                            sh_xc[r] = xr;
                                            d_xc(b * nc + r) = xr;
                                        });
                                } else {
                                    Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, nc),
                                        [&](const int c) { sh_xc[c] = 0.0; d_xc(b * nc + c) = 0.0; });
                                }
                                tm.team_barrier();
                                Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                                    double s_r2 = 0.0, s_rz = 0.0;
                                    for(int c = 0; c < nc; c++) {
                                        s_r2 += sh_br2[c];
                                        s_rz += sh_brz[c];
                                    }
                                    if(cok) {
                                        for(int c = 0; c < nc; c++) { s_rz += sh_rc[c] * sh_xc[c]; }
                                    }
                                    d_rz_mb(b) = s_rz;
                                    d_r2(b)    = s_r2;
                                    d_iters(b) = it + 1;
                                    const double b_rtol2 = d_warm_used(b) ? surr_rtol2 : rtol2;
                                    if(!isfinite(s_rz) || !isfinite(s_r2)) { d_broken(b) = 1; }
                                    else if(s_r2 <= b_rtol2 * d_b2(b))     { d_conv(b) = 1; }
                                    else if(!(d_rzo_mb(b) > 0.0))          { d_broken(b) = 1; }
                                    else                                   { d_bet_mb(b) = s_rz / d_rzo_mb(b); }
                                });
                            });

                        Kokkos::parallel_for("cr_imp_mb_p_schwarz", Kokkos::RangePolicy<CrExecSpace>(exec, 0, n_act_core),
                            KOKKOS_LAMBDA(const int idx_a) {
                                const int a = idx_a / n_core;
                                const int b = d_act_list(a);
                                if(d_conv(b) || d_broken(b)) { return; }
                                const int i   = idx_a - a * n_core;
                                const int idx = b * n_core + i;
                                const double zi = d_z(idx) + d_xc(b * nc + d_c_id(i));
                                d_p(idx) = zi + d_bet_mb(b) * d_p(idx);
                            });
                    } else {
                        Kokkos::parallel_for("cr_imp_mb_upd", tp_chunk_act,
                            KOKKOS_LAMBDA(const CrTeamMember &tm) {
                                const int la = tm.league_rank();
                                const int a  = la / n_chunks;
                                const int b  = d_act_list(a);
                                if(d_conv(b) || d_broken(b)) { return; }
                                const int c  = la - a * n_chunks;
                                const int i0 = c * kChunk;
                                const int len = (i0 + kChunk <= n_core) ? kChunk : (n_core - i0);
                                const int off = b * n_core;
                                const double alpha = d_alp_mb(b);
                                double t_rz = 0.0, t_r2 = 0.0;
                                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, len),
                                    [&](const int t, double &acc_rz) {
                                        const int idx = off + i0 + t;
                                        d_u(idx) += alpha * d_p(idx);
                                        const double rnew = d_r(idx) - alpha * d_Ap(idx);
                                        const double znew = d_invM(idx) * rnew;
                                        d_r(idx) = rnew;
                                        d_z(idx) = znew;
                                        acc_rz += rnew * znew;
                                    }, t_rz);
                                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, len),
                                    [&](const int t, double &acc_r2) {
                                        const double rv = d_r(off + i0 + t);
                                        acc_r2 += rv * rv;
                                    }, t_r2);
                                Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                                    d_part1(b * n_chunks + c) = t_rz;
                                    d_part2(b * n_chunks + c) = t_r2;
                                });
                            });
                        Kokkos::parallel_for("cr_imp_mb_beta", Kokkos::RangePolicy<CrExecSpace>(exec, 0, n_act),
                            KOKKOS_LAMBDA(const int a) {
                                const int b = d_act_list(a);
                                if(d_conv(b) || d_broken(b)) { return; }
                                const int base = b * n_chunks;
                                double s_rz = 0.0, s_r2 = 0.0;
                                for(int c = 0; c < n_chunks; c++) {
                                    s_rz += d_part1(base + c);
                                    s_r2 += d_part2(base + c);
                                }
                                d_rz_mb(b) = s_rz;
                                d_r2(b)    = s_r2;
                                d_iters(b) = it + 1;
                                const double b_rtol2 = d_warm_used(b) ? surr_rtol2 : rtol2;
                                if(!isfinite(s_rz) || !isfinite(s_r2)) { d_broken(b) = 1; }
                                else if(s_r2 <= b_rtol2 * d_b2(b))     { d_conv(b) = 1; }
                                else if(!(d_rzo_mb(b) > 0.0))          { d_broken(b) = 1; }
                                else                                   { d_bet_mb(b) = s_rz / d_rzo_mb(b); }
                            });
                        Kokkos::parallel_for("cr_imp_mb_p", Kokkos::RangePolicy<CrExecSpace>(exec, 0, n_act_core),
                            KOKKOS_LAMBDA(const int idx_a) {
                                const int a = idx_a / n_core;
                                const int b = d_act_list(a);
                                if(d_conv(b) || d_broken(b)) { return; }
                                const int i   = idx_a - a * n_core;
                                const int idx = b * n_core + i;
                                d_p(idx) = d_z(idx) + d_bet_mb(b) * d_p(idx);
                            });
                    }
                }
            }

            Kokkos::deep_copy(exec, h_conv,      d_conv);
            Kokkos::deep_copy(exec, h_broken,    d_broken);
            Kokkos::deep_copy(exec, h_r2,        d_r2);
            Kokkos::deep_copy(exec, h_b2,        d_b2);
            Kokkos::deep_copy(exec, h_iters,     d_iters);
            Kokkos::deep_copy(exec, h_warm_used, d_warm_used);
            exec.fence("cr_imp_pcg_done");

            int  n_surv_pcg = 0;
            bool mask_dirty = false;
            for(int b = 0; b < n_bins; b++) {
                if(!h_bin_act(b)) { continue; }
                if(h_broken(b) || !h_conv(b)) {
                    const int fc = h_broken(b) ? CR_IMP_VETO_PCG_BREAKDOWN : CR_IMP_VETO_PCG_NOCONV;
                    h_bin_act(b) = 0;
                    bin_fail[(size_t)b] = fc;
                    mask_dirty = true;
                    if(fc == CR_IMP_VETO_PCG_BREAKDOWN) { fatal_breakdown = true; }
                    continue;
                }
                const double rel = (h_b2(b) > 0.0) ? std::sqrt(h_r2(b) / h_b2(b)) : 0.0;
                const double b_rtol_chk = (h_warm_used(b) && surr_rtol > CR_IMP_PCG_RTOL) ? surr_rtol : CR_IMP_PCG_RTOL;
                if(!std::isfinite(rel) || rel > b_rtol_chk * 1.01) {
                    h_bin_act(b) = 0;
                    bin_fail[(size_t)b] = CR_IMP_VETO_PCG_NOCONV;
                    mask_dirty = true;
                    continue;
                }
                if(rel > max_rel_res_out)    { max_rel_res_out = rel; }
                if(h_iters(b) > max_iters_out) { max_iters_out = h_iters(b); }
                sum_iters_out += h_iters(b);
                if(h_warm_used(b))           { warm_bins_out++; }
                n_surv_pcg++;
            }
            if(mask_dirty) {
                Kokkos::deep_copy(exec, d_bin_act, h_bin_act);
            }
            if(n_surv_pcg == 0) { break; }

            /* Fused final q* = W D u* + Team-per-Bin Jacobi coupled E+N donor positivity limiter,
             * compile-time specialized via launch_cr_imp_fused_donor_commit<SCAL>. */
            if(use_scalar_csr) {
                launch_cr_imp_fused_donor_commit<true>(*g_cr_imp_ws, tp_pcg, n_core, dt_step);
            } else {
                launch_cr_imp_fused_donor_commit<false>(*g_cr_imp_ws, tp_pcg, n_core, dt_step);
            }

            Kokkos::deep_copy(exec, h_donor_ok, d_donor_ok);
            Kokkos::deep_copy(exec, h_r2,       d_r2);
            Kokkos::deep_copy(exec, h_b2,       d_b2);
            exec.fence("cr_imp_commit_fence");

            int  n_surv_donor = 0;
            bool donor_mask_dirty = false;
            for(int b = 0; b < n_bins; b++) {
                if(!h_bin_act(b)) { continue; }
                const double bf = (h_b2(b) > 0.0) ? (h_r2(b) / h_b2(b)) : 0.0;
                if(!h_donor_ok(b) || !std::isfinite(bf) || bf > CR_IMP_MAX_DONOR_BIND) {
                    h_bin_act(b) = 0;
                    bin_fail[(size_t)b]    = (!h_donor_ok(b)) ? CR_IMP_VETO_DONOR_UNSET : CR_IMP_VETO_DONOR_BIND;
                    bin_bf_fail[(size_t)b] = bf;
                    donor_mask_dirty = true;
                    continue;
                }
                if(bf > max_donor_bind_out) { max_donor_bind_out = bf; }
                n_surv_donor++;
            }
            if(donor_mask_dirty) {
                Kokkos::deep_copy(exec, d_bin_act, h_bin_act);
            }

            /* Run neural teacher sampling / xval ONLY when all bins pass K_sub == 1 donor positivity */
            if(k_sub == 1 && sub == 0 && n_surv_donor == n_bins) {
                const bool run_xval_now = (have_warm && do_xval);
                if(hooks && hooks->after_solve_dev && (run_xval_now || do_sample)) {
                    hooks->after_solve_dev(hooks->ctx, &dv, run_xval_now, do_sample);
                }
            }

            if(n_surv_donor == 0) { break; }

            /* Advance d_E, d_N (and relaxed incoming flux d_qin for next sub-step) in place on GPU.
             * Only snap machine-epsilon negative roundoff to 0; preserve NaN / real negatives so
             * the post-solve fail-closed negativity check catches them! */
            const bool more_subs = (sub + 1 < k_sub);
            Kokkos::parallel_for("cr_imp_sub_adv", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
                KOKKOS_LAMBDA(const int idx) {
                    const int b = idx / n_core;
                    if(!d_bin_act(b)) { return; }
                    const double e0 = d_E(idx);
                    const double n0 = d_N(idx);
                    const double en = e0 + d_dE(idx);
                    const double nn = n0 + d_dN(idx);
                    d_E(idx) = (en < 0.0 && en >= -1.0e-15 * fabs(e0)) ? 0.0 : en;
                    d_N(idx) = (nn < 0.0 && nn >= -1.0e-15 * fabs(n0)) ? 0.0 : nn;
                    if(more_subs) {
                        const int i = idx - b * n_core;
                        const double tau_sub = d_qrel(idx) * inv_ksub;
                        const double qs = (tau_sub > 0.0) ? ((tau_sub < 700.0) ? exp(-tau_sub) : 0.0) : 1.0;
                        const CrImplicitCellDev ci = d_cells(i);
                        CrImplicitVec3d qp = d_q(idx);
                        if(ci.has_b) {
                            const double qdb = qp.x * ci.bhat.x + qp.y * ci.bhat.y + qp.z * ci.bhat.z;
                            qp = {qdb * ci.bhat.x, qdb * ci.bhat.y, qdb * ci.bhat.z};
                        }
                        /* Enforce M1 realizability |F| <= c_red * E_new (|q| <= (c_red/a) * E_new)
                         * against the accepted substep energy before seeding the next substep RHS. */
                        const double e_acc = d_E(idx);
                        const double qmax  = (e_acc > 0.0) ? (d_cred(b) * e_acc) : 0.0;
                        const double qmag  = sqrt(qp.x * qp.x + qp.y * qp.y + qp.z * qp.z);
                        if(!(e_acc > 0.0) || !(qmax > 0.0)) {
                            qp = {0.0, 0.0, 0.0};
                        } else if(qmag > qmax && qmag > 0.0) {
                            const double sc = qmax / qmag;
                            qp = {qp.x * sc, qp.y * sc, qp.z * sc};
                        }
                        const CrImplicitVec3d qin{qs * qp.x, qs * qp.y, qs * qp.z};
                        d_qin(idx) = qin;
                        d_qin_s(idx) = ci.has_b ? (qin.x * ci.bhat.x + qin.y * ci.bhat.y + qin.z * ci.bhat.z) : 0.0;
                    }
                });
            /* Fence before next sub-step/attempt can mutate h_bin_act (prevents async H2D / host-alias race) */
            exec.fence("cr_imp_sub_done");
        }

        /* Lock in every bin that survived all k_sub conservative sub-steps of this attempt */
        int n_done_tot = 0;
        for(int b = 0; b < n_bins; b++) {
            if(!bin_done[(size_t)b] && h_bin_act(b)) {
                bin_done[(size_t)b]    = 1;
                bin_fail[(size_t)b]    = 0;
                bin_bf_fail[(size_t)b] = 0.0;
            }
            if(bin_done[(size_t)b]) { n_done_tot++; }
        }
        if(n_done_tot == n_bins) {
            solved_ok = true;
            break;
        }
        if(fatal_breakdown) { break; }
    }
    if(!solved_ok) {
        int worst_b = -1, n_left = 0;
        double worst_bf = -1.0;
        for(int b = 0; b < n_bins; b++) {
            if(!bin_done[(size_t)b]) {
                n_left++;
                if(worst_b < 0 || bin_bf_fail[(size_t)b] > worst_bf) {
                    worst_b  = b;
                    worst_bf = bin_bf_fail[(size_t)b];
                }
            }
        }
        fail_code_out = (worst_b >= 0 && bin_fail[(size_t)worst_b] != 0)
                      ? bin_fail[(size_t)worst_b] : CR_IMP_VETO_DONOR_BIND;
        fprintf(stdout, "CR_IMPLICIT_SCHUR VETO: code=%d worst_bin=%d max_bf=%.4f undone=%d/%d\n",
                fail_code_out, worst_b, worst_bf, n_left, n_bins);
        return false;
    }

    auto h_E_fin = Kokkos::create_mirror_view(d_E);
    auto h_N_fin = Kokkos::create_mirror_view(d_N);
    auto h_q     = Kokkos::create_mirror_view(d_q);
    Kokkos::deep_copy(exec, h_E_fin, d_E);
    Kokkos::deep_copy(exec, h_N_fin, d_N);
    Kokkos::deep_copy(exec, h_q,     d_q);
    exec.fence("cr_imp_d2h_fence");

    out_wires.resize((size_t)n_core);
    double c_red_bins[N_CR_PARTICLE_BINS];
    for(int b = 0; b < n_bins; b++) { c_red_bins[b] = (double)CRFLUID_REDUCED_C_CODE(b); }
    int neg_bad = 0;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) reduction(|:neg_bad) if(n_core >= 256)
#endif
    for(int i = 0; i < n_core; i++) {
        CrOutWire &ow = out_wires[(size_t)i];
        const CrGasWire &w = core_w[(size_t)i];
        for(int b = 0; b < n_bins; b++) {
            const size_t idx = (size_t)b * (size_t)n_core + (size_t)i;
            const double Enew = h_E_fin(idx);
            const double Nnew = h_N_fin(idx);
            const double e_neg_tol = -1.0e-12 * std::max(bin_e_scale[b], w.cr_e[b]);
            const double n_neg_tol = -1.0e-12 * std::max(bin_n_scale[b], w.cr_n[b]);
            if(!std::isfinite(Enew) || !std::isfinite(Nnew) || Enew < e_neg_tol || Nnew < n_neg_tol) {
                neg_bad |= 1;
                break;
            }
            ow.cr_e[b] = (Enew > 0.0) ? Enew : 0.0;
            ow.cr_n[b] = (Nnew > 0.0) ? Nnew : 0.0;
            /* Reconstruct physical volume-integrated flux V_phys * F_phys = -a_mid * q_tot,
             * where q_tot = (1 - q_sub) * W D u^{n+1} + q_in ALREADY combines surviving incoming M1 flux
             * and implicit diffusive flux consistently with the Schur RHS and conservative donor update. */
            const CrImplicitVec3d qv = h_q(idx);
            double fx = -a_flux_scale * qv.x, fy = -a_flux_scale * qv.y, fz = -a_flux_scale * qv.z;
            if(w.has_b) {
                const double fdotb = fx * w.bhat[0] + fy * w.bhat[1] + fz * w.bhat[2];
                fx = fdotb * w.bhat[0];
                fy = fdotb * w.bhat[1];
                fz = fdotb * w.bhat[2];
            }
            const double fmag = std::sqrt(fx * fx + fy * fy + fz * fz);
            const double fmax = c_red_bins[b] * ow.cr_e[b];
            if(fmag > fmax && fmag > 0.0) {
                const double sc = fmax / fmag;
                fx *= sc; fy *= sc; fz *= sc;
            }
            ow.cr_f[b][0] = fx;
            ow.cr_f[b][1] = fy;
            ow.cr_f[b][2] = fz;
        }
    }
    if(neg_bad) {
        fail_code_out = CR_IMP_VETO_NEG_OUTPUT;
        return false;
    }
    return true;
}

} /* anonymous namespace */

void cr_implicit_schur_reset_stats(void)
{
    g_cr_imp_stats = CrImpStats{};
}

void cr_implicit_schur_finalize(void)
{
#ifdef OUTPUT_ADDITIONAL_RUNINFO
    if(g_cr_imp_stats.tsub_calls > 0ULL && ThisTask == 0) {
        fprintf(stdout,
                "CR_IMPLICIT_SCHUR summary: calls=%llu tsub_calls=%llu vetoes=%llu pcg_iters=%llu sum_pcg=%llu max_rel_res=%.3e eval_ms=%.2f\n",
                (unsigned long long)g_cr_imp_stats.calls,
                (unsigned long long)g_cr_imp_stats.tsub_calls,
                (unsigned long long)g_cr_imp_stats.vetoes,
                (unsigned long long)g_cr_imp_stats.pcg_iters_tot,
                (unsigned long long)g_cr_imp_stats.sum_pcg_iters_tot,
                g_cr_imp_stats.max_rel_res_seen,
                g_cr_imp_stats.eval_ms);
    }
#endif
    if(g_cr_imp_ws) {
        g_cr_imp_ws->release();
        delete g_cr_imp_ws;
        g_cr_imp_ws = nullptr;
    }
}

void cr_implicit_schur_get_stats(uint64_t *calls, uint64_t *vetoes, uint64_t *pcg_iters_tot,
                                 double *max_rel_res_seen, double *eval_ms, int *last_veto_reason,
                                 uint64_t *warm_bins_tot, uint64_t *sum_pcg_iters_tot)
{
    if(calls)             { *calls             = g_cr_imp_stats.calls; }
    if(vetoes)            { *vetoes            = g_cr_imp_stats.vetoes; }
    if(pcg_iters_tot)     { *pcg_iters_tot     = g_cr_imp_stats.pcg_iters_tot; }
    if(max_rel_res_seen)  { *max_rel_res_seen  = g_cr_imp_stats.max_rel_res_seen; }
    if(eval_ms)           { *eval_ms           = g_cr_imp_stats.eval_ms; }
    if(last_veto_reason)  { *last_veto_reason  = g_cr_imp_stats.last_veto_reason; }
    if(warm_bins_tot)     { *warm_bins_tot     = g_cr_imp_stats.warm_bins_tot; }
    if(sum_pcg_iters_tot) { *sum_pcg_iters_tot = g_cr_imp_stats.sum_pcg_iters_tot; }
}

bool cr_implicit_schur_solve_window_collective(MPI_Comm comm,
                                               uint64_t topo_epoch,
                                               double dt_w,
                                               const int *core_gas_idx, int n_core_gas_loc,
                                               const double *core_rho_end,
                                               const double *v_com,
                                               CrImplicitWindowResult &res_out,
                                               double a0,
                                               double a1,
                                               double H_mid,
                                               const CrImplicitWarmStartHooks *hooks,
                                               bool transport_only_subcycle)
{
    res_out = CrImplicitWindowResult{};
    const bool is_comov = (All.ComovingIntegrationOn != 0);
    if(!(dt_w > 0.0) || !std::isfinite(dt_w) ||
       (is_comov && (!std::isfinite(a0) || !(a0 > 0.0) || !std::isfinite(a1) || !(a1 > 0.0) ||
                     !std::isfinite(H_mid) || std::fabs(std::log(a1 / a0)) > 0.01 + 1.0e-12))) {
        g_cr_imp_stats.vetoes++;
        g_cr_imp_stats.last_veto_reason = CR_IMP_VETO_DT_OR_COMOV;
        return false;
    }
    const double a0_e    = is_comov ? a0 : 1.0;
    const double a1_e    = is_comov ? a1 : 1.0;
    const double a_mid   = is_comov ? std::sqrt(a0_e * a1_e) : 1.0;
    const double a0_3    = a0_e * a0_e * a0_e;
    const double a1_3    = a1_e * a1_e * a1_e;
    const double am_2    = a_mid * a_mid;
    const double inv_am2 = 1.0 / am_2;
    (void)H_mid;

    const auto t0 = std::chrono::steady_clock::now();
    GIZMO_GPU_ENSURE_ALL_FRESH();

    int n_ranks = 1, rank = 0;
    MPI_Comm_size(comm, &n_ranks);
    MPI_Comm_rank(comm, &rank);

    /* 1. Discrete-event fence, density-drift guard, and non-slab compression guard */
    int loc_fence = 0;
    int loc_nonslab_comp = 0;
    double loc_e_cr_sum = 0.0;
    for(int g = 0; g < n_core_gas_loc; g++) {
        const int i = core_gas_idx[g];
        if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0) || !(CellP[i].Density > 0.0)) {
            loc_fence = 1;
            continue;
        }
        for(int b = 0; b < N_CR_PARTICLE_BINS; b++) {
            loc_e_cr_sum += std::max(0.0, (double)CellP[i].CosmicRayEnergy[b]);
        }
        if(core_rho_end != nullptr) {
            const double r_end = core_rho_end[g];
            const double r_beg = (double)CellP[i].Density;
            if(!std::isfinite(r_end) || !(r_end > 0.0) ||
               r_end > CR_IMP_MAX_RHO_RATIO * r_beg || r_beg > CR_IMP_MAX_RHO_RATIO * r_end) {
                loc_fence = 1;
            }
        } else if(!transport_only_subcycle) {
            /* Only safe to skip compact-core compression guard in transport_only_subcycle
             * because cr_implicit_try_transport_subcycle_step enforces full uniform-timebin gas closure. */
            if(std::fabs((double)P[i].Particle_DivVel) * dt_w > CR_IMP_MAX_NONSLAB_DIV) {
                loc_nonslab_comp = 1;
            }
        }
#if defined(TRANSPORT_SUBCYCLE) && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && !defined(CRFLUID_EVOLVE_SPECTRUM)
        /* Non-spectrum builds store CR streaming energy drain in DtCosmicRayEnergy_StreamingLoss
         * (while gas heating enters DtInternalEnergy); fail closed to native kick if nonzero so
         * energy is never created by skipping Strang streaming loss. */
        if(transport_only_subcycle) {
            for(int b = 0; b < N_CR_PARTICLE_BINS; b++) {
                if(CellP[i].DtCosmicRayEnergy_StreamingLoss[b] != 0) { loc_fence = 1; break; }
            }
        }
#endif
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 1)
        if(CellP[i].DtCREgyNewInjectionFromShocks != 0) { loc_fence = 1; }
#endif
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
        if(CellP[i].CRShock.available(All.Ti_Current) > 0.0) { loc_fence = 1; }
#endif
#if defined(SINK_CR_INJECTION_AT_TERMINATION)
        if(CellP[i].Sink_CR_Energy_Available_For_Injection > 0.0) { loc_fence = 1; }
#endif
    }

    int loc_cnt[3]  = {n_core_gas_loc, loc_fence, loc_nonslab_comp};
    int glob_cnt[3] = {0, 0, 0};
    MPI_Allreduce(loc_cnt, glob_cnt, 3, MPI_INT, MPI_SUM, comm);
    const int n_core_glob = glob_cnt[0];
    if(glob_cnt[1] != 0) {
        g_cr_imp_stats.vetoes++;
        g_cr_imp_stats.last_veto_reason = CR_IMP_VETO_FENCE_OR_RHO;
        return false;
    }
    if(glob_cnt[2] != 0) {
        g_cr_imp_stats.vetoes++;
        g_cr_imp_stats.last_veto_reason = CR_IMP_VETO_NONSLAB_COMP;
        return false;
    }
    if(n_core_glob > CR_IMP_MAX_CORE) {
        g_cr_imp_stats.vetoes++;
        g_cr_imp_stats.last_veto_reason = CR_IMP_VETO_MAX_CORE;
        return false;
    }
    if(n_core_glob <= 0) {
        res_out.valid       = true;
        res_out.n_local_gas = 0;
        res_out.n_bins      = N_CR_PARTICLE_BINS;
        g_cr_imp_stats.last_veto_reason = CR_IMP_VETO_NONE;
        return true;
    }
    if((size_t)n_core_glob * sizeof(CrGasWire) >= (size_t)(std::numeric_limits<int>::max() / 2)) {
        g_cr_imp_stats.vetoes++;
        g_cr_imp_stats.last_veto_reason = CR_IMP_VETO_MAX_CORE;
        return false;
    }

    double e_cr_tot_now = 0.0;
    MPI_Allreduce(&loc_e_cr_sum, &e_cr_tot_now, 1, MPI_DOUBLE, MPI_SUM, comm);

    bool want_warm = false, do_sample = false, do_xval = false;
    if(hooks && hooks->prepare_window) {
        hooks->prepare_window(hooks->ctx, comm, e_cr_tot_now, &want_warm, &do_sample, &do_xval);
    }

    g_cr_imp_stats.calls++;

    /* 2. Strang Half-Step 1 + pack core gas wires on consistent t0 geometry */
    CrBinConsts bin_consts{};
    cr_init_bin_consts(bin_consts, CellP);
    std::vector<CrImplicitParticleKey> loc_keys((size_t)n_core_gas_loc);
    std::vector<CrGasWire> loc_core((size_t)n_core_gas_loc);
    std::vector<double> loc_du_heat1((size_t)n_core_gas_loc, 0.0);
    std::vector<double> loc_de_adiab1((size_t)n_core_gas_loc, 0.0);
    std::vector<double> loc_e_init((size_t)n_core_gas_loc * (size_t)N_CR_PARTICLE_BINS, 0.0);
    int loc_strang1_bad = 0;

#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 4) reduction(|:loc_strang1_bad) if(n_core_gas_loc >= 32)
#endif
    for(int g = 0; g < n_core_gas_loc; g++) {
        const int i = core_gas_idx[g];
        loc_keys[(size_t)g] = CrImplicitParticleKey{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number, (uint64_t)P[i].ID_generation};
        double cr_e_tmp[N_CR_PARTICLE_BINS];
        double cr_n_tmp[N_CR_PARTICLE_BINS];
        double cr_f_tmp[N_CR_PARTICLE_BINS][3];
        double kap_tmp[N_CR_PARTICLE_BINS];
        double fne_tmp[N_CR_PARTICLE_BINS];
        for(int b = 0; b < N_CR_PARTICLE_BINS; b++) {
            cr_e_tmp[b] = std::max(0.0, (double)CellP[i].CosmicRayEnergy[b]);
            loc_e_init[(size_t)g * (size_t)N_CR_PARTICLE_BINS + (size_t)b] = cr_e_tmp[b];
#ifdef CRFLUID_EVOLVE_SPECTRUM
            cr_n_tmp[b] = std::max(0.0, (double)CellP[i].CosmicRay_Number_in_Bin[b]);
#else
            cr_n_tmp[b] = cr_e_tmp[b];
#endif
            for(int d = 0; d < 3; d++) { cr_f_tmp[b][d] = (double)CellP[i].CosmicRayFlux[b][d]; }
            kap_tmp[b] = 0.0;
            fne_tmp[b] = 1.0;
        }
        const double rho0_c = (double)CellP[i].Density;
        double du_h1 = 0.0, de_ad1 = 0.0;
        if(transport_only_subcycle) {
            /* Standalone TRANSPORT_SUBCYCLE: cooling_parent_routine() runs separately for
             * CR_cooling_and_losses & gas heating; compute fresh M1 Schur diffusivity & f_ne only. */
            struct particle_data p_tmp = P[i];
            struct gas_cell_data c_tmp = CellP[i];
            c_tmp.InternalEnergyPred = c_tmp.InternalEnergy;
            cr_compute_schur_kappa_local(p_tmp, c_tmp, dt_w, bin_consts, kap_tmp, fne_tmp);
        } else {
            const double rho0_p = rho0_c / a0_3;
            const double div_t0_p = (double)P[i].Particle_DivVel * (double)All.cf_a2inv
                                  + (is_comov ? 3.0 * (double)All.cf_hubble_a : 0.0);
            const double rho1_p = (core_rho_end != nullptr)
                                ? (core_rho_end[g] / a1_3)
                                : (rho0_p * std::exp(-std::max(-CR_IMP_MAX_NONSLAB_DIV, std::min(CR_IMP_MAX_NONSLAB_DIV, div_t0_p * dt_w))));
            const double rho_ratio_half = std::sqrt(std::max(1.0e-30, rho1_p) / std::max(1.0e-30, rho0_p));
            if(!apply_local_cr_strang_halfstep(P[i], CellP[i], 0.5 * dt_w, rho_ratio_half, /*reverse_order=*/false,
                                               bin_consts, cr_e_tmp, cr_n_tmp, cr_f_tmp, kap_tmp, fne_tmp, du_h1, de_ad1)) {
                loc_strang1_bad |= 1;
            }
        }
        loc_du_heat1[(size_t)g]  = du_h1;
        loc_de_adiab1[(size_t)g] = de_ad1;

        CrGasWire &w = loc_core[(size_t)g];
        w = CrGasWire{};
        w.id         = (uint64_t)P[i].ID;
        w.child      = (uint64_t)P[i].ID_child_number;
        w.gen        = (uint64_t)P[i].ID_generation;
        w.owner_rank = rank;
        w.local_slot = g;
        w.mass       = (double)P[i].Mass;
        w.density    = rho0_c;
        {
            double p_cr_nat = 0.0;
            for(int b = 0; b < N_CR_PARTICLE_BINS; b++) {
                p_cr_nat += (double)Get_Gas_CosmicRayPressure(i, b, CellP);
            }
            const double p_th_nat = std::max(0.0, (double)CellP[i].Pressure - p_cr_nat);
            const double u_t0     = std::max((double)All.MinEgySpec, (double)CellP[i].InternalEnergy);
            const double gam_loc  = (double)CellP[i].gamma_eos_value();
            const double p_th_c   = (p_th_nat > 0.0) ? p_th_nat : ((gam_loc - 1.0) * rho0_c * u_t0);
            w.p_th  = p_th_c;
            w.cs_th = std::sqrt(std::max(0.0, (double)CellP[i].soundspeed2_from_u((MyFloat)u_t0))) * a_mid;
        }
        {
            const double inv_a0 = 1.0 / a0_e;
            const double vx = ((double)P[i].Vel[0] - (v_com ? v_com[0] : 0.0)) * inv_a0;
            const double vy = ((double)P[i].Vel[1] - (v_com ? v_com[1] : 0.0)) * inv_a0;
            const double vz = ((double)P[i].Vel[2] - (v_com ? v_com[2] : 0.0)) * inv_a0;
            w.vrel = std::sqrt(vx * vx + vy * vy + vz * vz) * a_mid;
        }
        w.h = std::max(1.0e-30, (double)P[i].KernelRadius);
        for(int d = 0; d < 3; d++) { w.pos[d] = (double)P[i].Pos[d]; }
#ifdef MAGNETIC
        {
            const Vec3<double> bf = CellP[i].Bfield();
            const double bmag = sqrt(bf.norm_sq());
            if(bmag > 1.0e-30) {
                w.bhat[0] = bf[0] / bmag; w.bhat[1] = bf[1] / bmag; w.bhat[2] = bf[2] / bmag;
                w.has_b = 1;
            }
        }
#endif
        w.nv_t[0] = (double)CellP[i].NV_T[0][0]; w.nv_t[1] = (double)CellP[i].NV_T[0][1]; w.nv_t[2] = (double)CellP[i].NV_T[0][2];
        w.nv_t[3] = (double)CellP[i].NV_T[1][1]; w.nv_t[4] = (double)CellP[i].NV_T[1][2]; w.nv_t[5] = (double)CellP[i].NV_T[2][2];
        for(int b = 0; b < N_CR_PARTICLE_BINS; b++) {
            w.cr_e[b]  = cr_e_tmp[b];
            w.cr_n[b]  = cr_n_tmp[b];
            for(int d = 0; d < 3; d++) { w.cr_f[b][d] = cr_f_tmp[b][d]; }
            const double beta_c = bin_consts.beta_b[b] * bin_consts.c_red_b[b];
            const double kap_abs = std::fabs(kap_tmp[b]);
            /* Store full-window dimensionless M1 relaxation optical depth tau_cr = dt_w * beta^2 * c_red^2 / (3 * kappa)
             * (never pre-clipped at 20) so shorter k_sub retries evaluate exp(-tau_cr / k_sub) faithfully. */
            const double dt_cr_dim = (kap_abs > 1.0e-30)
                                   ? (dt_w * (1.0 / 3.0) * beta_c * beta_c / kap_abs)
                                   : ((beta_c > 0.0 && dt_w > 0.0) ? 1.0e12 : 0.0);
            w.q_cr[b]  = (std::isfinite(dt_cr_dim) && dt_cr_dim > 0.0) ? dt_cr_dim : 0.0;
            w.kappa[b] = kap_tmp[b] * inv_am2;
            w.f_ne[b]  = fne_tmp[b];
        }
    }

    int glob_strang1_bad = 0;
    MPI_Allreduce(&loc_strang1_bad, &glob_strang1_bad, 1, MPI_INT, MPI_SUM, comm);
    if(glob_strang1_bad != 0) {
        g_cr_imp_stats.vetoes++;
        g_cr_imp_stats.last_veto_reason = CR_IMP_VETO_STRANG1;
        return false;
    }

    /* 3. Gatherv to rank 0 + deterministic GPU solve + Scatterv back */
    std::vector<int> rank_counts, rcnts_in, rdispls_in, rcnts_out, rdispls_out;
    std::vector<CrGasWire> glob_core;
    if(n_ranks == 1) {
        glob_core = loc_core;
    } else {
        if(rank == 0) {
            rank_counts.assign((size_t)n_ranks, 0);
            rcnts_in.assign((size_t)n_ranks, 0);
            rdispls_in.assign((size_t)n_ranks, 0);
            rcnts_out.assign((size_t)n_ranks, 0);
            rdispls_out.assign((size_t)n_ranks, 0);
        }
        MPI_Gather(&n_core_gas_loc, 1, MPI_INT,
                   rank == 0 ? rank_counts.data() : nullptr, 1, MPI_INT, 0, comm);
        if(rank == 0) {
            int tot_n = 0;
            for(int r = 0; r < n_ranks; r++) {
                rcnts_in[(size_t)r]    = rank_counts[(size_t)r] * (int)sizeof(CrGasWire);
                rdispls_in[(size_t)r]  = tot_n * (int)sizeof(CrGasWire);
                rcnts_out[(size_t)r]   = rank_counts[(size_t)r] * (int)sizeof(CrOutWire);
                rdispls_out[(size_t)r] = tot_n * (int)sizeof(CrOutWire);
                tot_n += rank_counts[(size_t)r];
            }
            glob_core.resize((size_t)tot_n);
        }
        MPI_Gatherv(loc_core.empty() ? nullptr : loc_core.data(),
                    n_core_gas_loc * (int)sizeof(CrGasWire), MPI_BYTE,
                    (rank == 0 && !glob_core.empty()) ? glob_core.data() : nullptr,
                    rank == 0 ? rcnts_in.data() : nullptr,
                    rank == 0 ? rdispls_in.data() : nullptr,
                    MPI_BYTE, 0, comm);
    }

    int hdr[5] = {0, 0, 0, 0, 0}; /* [ok, max_pcg_iters, fail_code, sum_pcg_iters, warm_bins_used] */
    double diag2[2] = {0.0, 0.0}; /* [max_rel_res, max_donor_bind] */
    std::vector<CrOutWire> send_out_rank_order;
    std::vector<CrOutWire> loc_out((size_t)n_core_gas_loc);

    if(rank == 0) {
        std::vector<int> perm((size_t)n_core_glob);
        for(int i = 0; i < n_core_glob; i++) { perm[(size_t)i] = i; }
        std::sort(perm.begin(), perm.end(), [&](int ia, int ib) {
            const CrGasWire &a = glob_core[(size_t)ia];
            const CrGasWire &b = glob_core[(size_t)ib];
            if(a.id != b.id)       { return a.id < b.id; }
            if(a.child != b.child) { return a.child < b.child; }
            return a.gen < b.gen;
        });
        std::vector<CrGasWire> sorted_core((size_t)n_core_glob);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(n_core_glob >= 256)
#endif
        for(int i = 0; i < n_core_glob; i++) { sorted_core[(size_t)i] = glob_core[(size_t)perm[(size_t)i]]; }

        std::vector<int> row_off;
        std::vector<CrImplicitCsrEdge> edges;
        const bool csr_ok = cr_build_core_csr(sorted_core, row_off, edges, /*allow_full_periodic_box=*/transport_only_subcycle);

        /* Skipping super-step dynamical P_CR gate is valid only for transport_only_subcycle
         * (uniform single-step full-gas hydro subcycling, not multi-level frozen-hydro super-steps). */
        int fcode = csr_ok ? (transport_only_subcycle ? CR_IMP_VETO_NONE
                                                      : check_cr_pressure_dynamical_gate(sorted_core, row_off, edges, dt_w))
                           : CR_IMP_VETO_MAX_CORE;
        bool ok0 = (fcode == 0);
        int mit = 0, sit = 0, wbins = 0;
        double mres = 0.0, mbf = 0.0;
        std::vector<CrOutWire> sorted_out;
        if(ok0) {
            ok0 = run_cr_mimetic_gpu_core(sorted_core, row_off, edges, dt_w, a_mid,
                                          want_warm, do_xval, do_sample, hooks,
                                          mit, sit, wbins, mres, mbf, fcode, sorted_out);
        }
        hdr[0] = ok0 ? 1 : 0;
        hdr[1] = mit;
        hdr[2] = fcode;
        hdr[3] = sit;
        hdr[4] = wbins;
        diag2[0] = mres;
        diag2[1] = mbf;
        if(ok0) {
            send_out_rank_order.resize((size_t)n_core_glob);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(n_core_glob >= 256)
#endif
            for(int i = 0; i < n_core_glob; i++) {
                send_out_rank_order[(size_t)perm[(size_t)i]] = sorted_out[(size_t)i];
            }
        }
    }

    if(n_ranks > 1) {
        MPI_Bcast(hdr, 5, MPI_INT, 0, comm);
        MPI_Bcast(diag2, 2, MPI_DOUBLE, 0, comm);
    }
    if(!hdr[0]) {
        g_cr_imp_stats.vetoes++;
        g_cr_imp_stats.last_veto_reason = hdr[2];
        if(diag2[0] > g_cr_imp_stats.max_rel_res_seen) { g_cr_imp_stats.max_rel_res_seen = diag2[0]; }
        return false;
    }

    if(n_ranks == 1) {
        loc_out = std::move(send_out_rank_order);
    } else {
        MPI_Scatterv((rank == 0 && !send_out_rank_order.empty()) ? send_out_rank_order.data() : nullptr,
                     rank == 0 ? rcnts_out.data() : nullptr,
                     rank == 0 ? rdispls_out.data() : nullptr,
                     MPI_BYTE,
                     loc_out.empty() ? nullptr : loc_out.data(),
                     n_core_gas_loc * (int)sizeof(CrOutWire), MPI_BYTE, 0, comm);
    }

    /* 4. Strang Half-Step 2 */
    const int nb = N_CR_PARTICLE_BINS;
    res_out.valid          = true;
    res_out.n_local_gas    = n_core_gas_loc;
    res_out.n_bins         = nb;
    res_out.max_pcg_iters  = hdr[1];
    res_out.sum_pcg_iters  = hdr[3];
    res_out.warm_bins_used = hdr[4];
    res_out.max_rel_res    = diag2[0];
    res_out.max_donor_bind = diag2[1];
    res_out.core_keys      = loc_keys;
    res_out.cr_e_new.assign((size_t)n_core_gas_loc * (size_t)nb, 0.0);
    res_out.cr_n_new.assign((size_t)n_core_gas_loc * (size_t)nb, 0.0);
    res_out.cr_f_new.assign((size_t)n_core_gas_loc * (size_t)nb * 3u, 0.0);
    res_out.du_cr_heat.assign((size_t)n_core_gas_loc, 0.0);

    int loc_strang2_bad = 0;
    std::vector<double> loc_de_ad2((size_t)n_core_gas_loc, 0.0);

#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 4) reduction(|:loc_strang2_bad) if(n_core_gas_loc >= 32)
#endif
    for(int g = 0; g < n_core_gas_loc; g++) {
        const int i = core_gas_idx[g];
        CrOutWire &ow = loc_out[(size_t)g];
        double du_h2 = 0.0, de_ad2 = 0.0;
        if(transport_only_subcycle) {
            /* Validate finite non-negative CR energy (all builds) and clamp CR number
             * to native bin energy bounds matching CosmicRay_Update_DriftKick. */
            for(int b = 0; b < nb; b++) {
                const double e_b = ow.cr_e[b];
                if(!std::isfinite(e_b) || e_b < 0.0) {
                    loc_strang2_bad |= 1;
                    break;
                }
#ifdef CRFLUID_EVOLVE_SPECTRUM
                if(!std::isfinite(ow.cr_n[b])) {
                    loc_strang2_bad |= 1;
                    break;
                }
                const double N_min = e_b / bin_consts.E_xp_clamp[b];
                const double N_max = e_b / bin_consts.E_xm_clamp[b];
                double n_new = std::min(std::max(ow.cr_n[b], N_min), N_max);
                if(!(n_new > 0.0) || !std::isfinite(n_new)) { n_new = 0.0; }
                ow.cr_n[b] = n_new;
#endif
            }
        } else {
            struct gas_cell_data c_end = CellP[i];
            const double rho0_c = (double)CellP[i].Density;
            const double rho0_p = rho0_c / a0_3;
            const double div_t0_p = (double)P[i].Particle_DivVel * (double)All.cf_a2inv
                                  + (is_comov ? 3.0 * (double)All.cf_hubble_a : 0.0);
            const double rho1_p = (core_rho_end != nullptr)
                                ? (core_rho_end[g] / a1_3)
                                : (rho0_p * std::exp(-std::max(-CR_IMP_MAX_NONSLAB_DIV, std::min(CR_IMP_MAX_NONSLAB_DIV, div_t0_p * dt_w))));
            c_end.Density = (MyFloat)(rho1_p * a0_3);
            c_end.InternalEnergy = (MyFloat)std::max((double)All.MinEgySpec,
                                                     (double)CellP[i].InternalEnergy + loc_du_heat1[(size_t)g]);
            const double rho_ratio_half = std::sqrt(std::max(1.0e-30, rho1_p) / std::max(1.0e-30, rho0_p));
            if(!apply_local_cr_strang_halfstep(P[i], c_end, 0.5 * dt_w, rho_ratio_half, /*reverse_order=*/true,
                                               bin_consts, ow.cr_e, ow.cr_n, ow.cr_f, nullptr, nullptr, du_h2, de_ad2)) {
                loc_strang2_bad |= 1;
            }
        }
        const double du_tot = loc_du_heat1[(size_t)g] + du_h2;
        res_out.du_cr_heat[(size_t)g] = du_tot;
        loc_de_ad2[(size_t)g]         = de_ad2;
        for(int b = 0; b < nb; b++) {
            res_out.cr_e_new[(size_t)g * (size_t)nb + (size_t)b] = ow.cr_e[b];
            res_out.cr_n_new[(size_t)g * (size_t)nb + (size_t)b] = ow.cr_n[b];
            for(int d = 0; d < 3; d++) {
                res_out.cr_f_new[((size_t)g * (size_t)nb + (size_t)b) * 3u + (size_t)d] = ow.cr_f[b][d];
            }
        }
    }
    double loc_de[3] = {0.0, 0.0, 0.0};
    for(int g = 0; g < n_core_gas_loc; g++) {
        const int i = core_gas_idx[g];
        loc_de[1] += (double)P[i].Mass * res_out.du_cr_heat[(size_t)g];
        loc_de[2] += loc_de_adiab1[(size_t)g] + loc_de_ad2[(size_t)g];
        for(int b = 0; b < nb; b++) {
            loc_de[0] += (res_out.cr_e_new[(size_t)g * (size_t)nb + (size_t)b]
                        - loc_e_init[(size_t)g * (size_t)nb + (size_t)b]);
        }
    }

    int glob_strang2_bad = 0;
    MPI_Allreduce(&loc_strang2_bad, &glob_strang2_bad, 1, MPI_INT, MPI_SUM, comm);
    if(glob_strang2_bad != 0) {
        res_out = CrImplicitWindowResult{};
        g_cr_imp_stats.vetoes++;
        g_cr_imp_stats.last_veto_reason = CR_IMP_VETO_STRANG2;
        return false;
    }

    double glob_de[3] = {0.0, 0.0, 0.0};
    MPI_Allreduce(loc_de, glob_de, 3, MPI_DOUBLE, MPI_SUM, comm);
    res_out.dE_cr_loc     = loc_de[0];
    res_out.dE_cr_glob    = glob_de[0];
    res_out.dE_heat_glob  = glob_de[1];
    res_out.dE_adiab_glob = glob_de[2];

    if(hooks && hooks->finish_window) {
        hooks->finish_window(hooks->ctx, comm, topo_epoch, e_cr_tot_now);
    }

    g_cr_imp_stats.last_veto_reason = CR_IMP_VETO_NONE;
    g_cr_imp_stats.pcg_iters_tot     += (uint64_t)hdr[1];
    g_cr_imp_stats.sum_pcg_iters_tot += (uint64_t)hdr[3];
    g_cr_imp_stats.warm_bins_tot     += (uint64_t)hdr[4];
    if(diag2[0] > g_cr_imp_stats.max_rel_res_seen) { g_cr_imp_stats.max_rel_res_seen = diag2[0]; }
    g_cr_imp_stats.eval_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool cr_implicit_schur_prevalidate_commit(const int *p_idx, int ng,
                                          const CrImplicitWindowResult *cr_res,
                                          int n_bins,
                                          const CrImplicitParticleKey *cc_keys, int n_cc_keys,
                                          const double *cc_cell_e_glob,
                                          const double *cc_cell_n_glob,
                                          const double *cr_e_cross_bin_glob,
                                          const double *cr_n_cross_bin_glob,
                                          double m_gas_committed_glob,
                                          const double *e_cr_committed_glob,
                                          const double *n_cr_committed_glob)
{
    if(!cr_res || !cr_res->valid) { return false; }
    const int nb = N_CR_PARTICLE_BINS;
    if(cr_res->n_local_gas != ng || cr_res->n_bins != nb ||
       (int)cr_res->core_keys.size() != ng || (int)cr_res->du_cr_heat.size() != ng) {
        return false;
    }
    for(int g = 0; g < ng; g++) {
        const int i = p_idx[g];
        if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) { return false; }
        const CrImplicitParticleKey &ek = cr_res->core_keys[(size_t)g];
        if((uint64_t)P[i].ID != ek.id || (uint64_t)P[i].ID_child_number != ek.id_child ||
           (uint64_t)P[i].ID_generation != ek.id_gen) {
            return false;
        }
        if(!std::isfinite(cr_res->du_cr_heat[(size_t)g])) { return false; }
        const int cc_slot = (cc_keys && n_cc_keys > 0 && (cc_cell_e_glob || cc_cell_n_glob))
                          ? cr_imp_key_find(cc_keys, n_cc_keys,
                                            (uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number, (uint64_t)P[i].ID_generation)
                          : -1;
        for(int b = 0; b < nb; b++) {
            const double ev = cr_res->cr_e_new[(size_t)g * (size_t)nb + (size_t)b];
            const double nv = cr_res->cr_n_new[(size_t)g * (size_t)nb + (size_t)b];
            if(!std::isfinite(ev) || ev < 0.0 || !std::isfinite(nv) || nv < 0.0) { return false; }
            if(cc_slot >= 0) {
                if(cc_cell_e_glob) {
                    const double dE = cc_cell_e_glob[(size_t)cc_slot * (size_t)nb + (size_t)b];
                    if(!std::isfinite(dE) || (ev + dE) < -1.0e-12 * std::max(ev, 1.0e-30)) { return false; }
                }
#ifdef CRFLUID_EVOLVE_SPECTRUM
                if(cc_cell_n_glob) {
                    const double dN = cc_cell_n_glob[(size_t)cc_slot * (size_t)nb + (size_t)b];
                    if(!std::isfinite(dN) || (nv + dN) < -1.0e-12 * std::max(nv, 1.0e-30)) { return false; }
                }
#endif
            }
            for(int d = 0; d < 3; d++) {
                if(!std::isfinite(cr_res->cr_f_new[((size_t)g * (size_t)nb + (size_t)b) * 3u + (size_t)d])) {
                    return false;
                }
            }
        }
    }
    if(n_bins > 0 && cr_e_cross_bin_glob && e_cr_committed_glob) {
        if(!(m_gas_committed_glob > 0.0)) {
            for(int b = 0; b < n_bins; b++) {
                if(cr_e_cross_bin_glob[b] != 0.0) { return false; }
                if(cr_n_cross_bin_glob && cr_n_cross_bin_glob[b] != 0.0) { return false; }
            }
            return true;
        }
        for(int b = 0; b < n_bins; b++) {
            if(!std::isfinite(cr_e_cross_bin_glob[b])) { return false; }
            if(cr_e_cross_bin_glob[b] < 0.0 && (-cr_e_cross_bin_glob[b]) > 0.99 * std::max(0.0, e_cr_committed_glob[b])) {
                return false;
            }
            if(cr_n_cross_bin_glob) {
                if(!std::isfinite(cr_n_cross_bin_glob[b])) { return false; }
#ifdef CRFLUID_EVOLVE_SPECTRUM
                if(cr_n_cross_bin_glob[b] < 0.0) {
                    const double n_avail = n_cr_committed_glob ? std::max(0.0, n_cr_committed_glob[b]) : 0.0;
                    if((-cr_n_cross_bin_glob[b]) > 0.99 * n_avail) { return false; }
                }
#endif
            }
        }
    }
    return true;
}

bool cr_implicit_schur_apply_window_commit(const int *p_idx, int ng,
                                           const CrImplicitWindowResult *cr_res,
                                           const CrImplicitParticleKey *cc_keys, int n_cc_keys,
                                           const double *cc_cell_e_glob,
                                           const double *cc_cell_n_glob,
                                           const double *cr_e_cross_bin_glob,
                                           const double *cr_n_cross_bin_glob,
                                           double m_gas_committed_glob,
                                           const double *e_cr_committed_glob,
                                           double dt_for_rate,
                                           const double *n_cr_committed_glob)
{
    if(!cr_implicit_schur_prevalidate_commit(p_idx, ng, cr_res, N_CR_PARTICLE_BINS,
                                             cc_keys, n_cc_keys, cc_cell_e_glob, cc_cell_n_glob,
                                             cr_e_cross_bin_glob, cr_n_cross_bin_glob,
                                             m_gas_committed_glob, e_cr_committed_glob,
                                             n_cr_committed_glob)) {
        return false;
    }
    const int nb = N_CR_PARTICLE_BINS;
    const bool keep_rate = (dt_for_rate > 0.0 && std::isfinite(dt_for_rate));
    const double inv_dt_rate = keep_rate ? (1.0 / dt_for_rate) : 0.0;
#ifdef CRFLUID_EVOLVE_SPECTRUM
    CrBinConsts bc_commit{};
    if(keep_rate) {
        cr_init_bin_consts(bc_commit, CellP);
    }
#endif

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(ng >= 64)
#endif
    for(int g = 0; g < ng; g++) {
        const int i = p_idx[g];
        for(int b = 0; b < nb; b++) {
            const double e_old = (double)CellP[i].CosmicRayEnergy[b];
            const double e_val = cr_res->cr_e_new[(size_t)g * (size_t)nb + (size_t)b];
            CellP[i].CosmicRayEnergy[b]     = (MyFloat)e_val;
            CellP[i].CosmicRayEnergyPred[b] = (MyFloat)e_val;
            CellP[i].DtCosmicRayEnergy[b]   = keep_rate ? (MyFloat)((e_val - e_old) * inv_dt_rate) : (MyFloat)0;
#if defined(TRANSPORT_SUBCYCLE) && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && !defined(CRFLUID_EVOLVE_SPECTRUM)
            CellP[i].DtCosmicRayEnergy_StreamingLoss[b] = 0;
#endif
            for(int d = 0; d < 3; d++) {
                const double fv = cr_res->cr_f_new[((size_t)g * (size_t)nb + (size_t)b) * 3u + (size_t)d];
                CellP[i].CosmicRayFlux[b][d]     = (MyFloat)fv;
                CellP[i].CosmicRayFluxPred[b][d] = (MyFloat)fv;
            }
#ifdef CRFLUID_EVOLVE_SPECTRUM
            const double n_old = (double)CellP[i].CosmicRay_Number_in_Bin[b];
            const double n_val = cr_res->cr_n_new[(size_t)g * (size_t)nb + (size_t)b];
            CellP[i].CosmicRay_Number_in_Bin[b]   = (MyFloat)n_val;
            CellP[i].DtCosmicRay_Number_in_Bin[b] = keep_rate ? (MyFloat)((n_val - n_old) * inv_dt_rate) : (MyFloat)0;
#endif
        }
#ifdef CRFLUID_EVOLVE_SPECTRUM
        if(keep_rate) {
            cr_refresh_flux_n_over_e_factor_local(i, bc_commit);
        }
#endif
        const double du_h = cr_res->du_cr_heat[(size_t)g];
        if(du_h > 0.0 && std::isfinite(du_h)) {
            const double u_new = std::max((double)All.MinEgySpec, (double)CellP[i].InternalEnergy + du_h);
            CellP[i].InternalEnergy     = (MyFloat)u_new;
            CellP[i].InternalEnergyPred = (MyFloat)u_new;
        }
    }

    if(ng > 0 && cc_keys && n_cc_keys > 0 && (cc_cell_e_glob || cc_cell_n_glob)) {
        for(int g = 0; g < ng; g++) {
            const int i = p_idx[g];
            const int slot = cr_imp_key_find(
                cc_keys, n_cc_keys,
                (uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number, (uint64_t)P[i].ID_generation);
            if(slot < 0) { continue; }
            for(int b = 0; b < nb; b++) {
                const double e_old = std::max(0.0, (double)CellP[i].CosmicRayEnergy[b]);
                double e_new = e_old;
                const double dE = cc_cell_e_glob ? cc_cell_e_glob[(size_t)slot * (size_t)nb + (size_t)b] : 0.0;
                if(dE != 0.0 && std::isfinite(dE)) {
                    e_new = std::max(0.0, e_old + dE);
                    CellP[i].CosmicRayEnergy[b]     = (MyFloat)e_new;
                    CellP[i].CosmicRayEnergyPred[b] = (MyFloat)e_new;
                }
#ifdef CRFLUID_EVOLVE_SPECTRUM
                const double n_old = std::max(0.0, (double)CellP[i].CosmicRay_Number_in_Bin[b]);
                if(cc_cell_n_glob) {
                    /* Apply recorded spectral-number credit independently of dE (preserves dE==0, dN!=0 and opposite signs). */
                    const double dN = cc_cell_n_glob[(size_t)slot * (size_t)nb + (size_t)b];
                    if(dN != 0.0 && std::isfinite(dN)) {
                        CellP[i].CosmicRay_Number_in_Bin[b] = (MyFloat)std::max(0.0, n_old + dN);
                    }
                } else if(dE != 0.0 && std::isfinite(dE)) {
                    const double n_new = (e_old > 0.0)
                                       ? (n_old * (e_new / e_old))
                                       : (e_new / (double)return_CRbin_kinetic_energy_in_GeV_binvalsNRR(b));
                    CellP[i].CosmicRay_Number_in_Bin[b] = (MyFloat)n_new;
                }
#endif
            }
        }
    } else if(cr_e_cross_bin_glob && e_cr_committed_glob && ng > 0) {
        for(int b = 0; b < nb; b++) {
            const double dE = cr_e_cross_bin_glob[b];
            if(dE > 0.0 && std::isfinite(dE) && m_gas_committed_glob > 0.0) {
                const double inv_m = 1.0 / m_gas_committed_glob;
                for(int g = 0; g < ng; g++) {
                    const int i = p_idx[g];
                    const double w_i = (double)P[i].Mass * inv_m;
                    CellP[i].CosmicRayEnergy[b]     += (MyFloat)(dE * w_i);
                    CellP[i].CosmicRayEnergyPred[b] += (MyFloat)(dE * w_i);
                }
            } else if(dE < 0.0 && std::isfinite(dE) && e_cr_committed_glob[b] > 0.0) {
                const double fac = std::max(0.0, 1.0 + dE / e_cr_committed_glob[b]);
                for(int g = 0; g < ng; g++) {
                    const int i = p_idx[g];
                    CellP[i].CosmicRayEnergy[b]     *= (MyFloat)fac;
                    CellP[i].CosmicRayEnergyPred[b] *= (MyFloat)fac;
                }
            }
#ifdef CRFLUID_EVOLVE_SPECTRUM
            if(cr_n_cross_bin_glob) {
                const double dN = cr_n_cross_bin_glob[b];
                if(dN > 0.0 && std::isfinite(dN) && m_gas_committed_glob > 0.0) {
                    const double inv_m = 1.0 / m_gas_committed_glob;
                    for(int g = 0; g < ng; g++) {
                        const int i = p_idx[g];
                        const double w_i = (double)P[i].Mass * inv_m;
                        CellP[i].CosmicRay_Number_in_Bin[b] += (MyFloat)(dN * w_i);
                    }
                } else if(dN < 0.0 && std::isfinite(dN) && n_cr_committed_glob && n_cr_committed_glob[b] > 0.0) {
                    const double fac_n = std::max(0.0, 1.0 + dN / n_cr_committed_glob[b]);
                    for(int g = 0; g < ng; g++) {
                        const int i = p_idx[g];
                        CellP[i].CosmicRay_Number_in_Bin[b] *= (MyFloat)fac_n;
                    }
                }
            } else if(dE > 0.0 && std::isfinite(dE) && m_gas_committed_glob > 0.0) {
                const double inv_m = 1.0 / m_gas_committed_glob;
                const double inv_eg = 1.0 / (double)return_CRbin_kinetic_energy_in_GeV_binvalsNRR(b);
                for(int g = 0; g < ng; g++) {
                    const int i = p_idx[g];
                    CellP[i].CosmicRay_Number_in_Bin[b] += (MyFloat)(dE * ((double)P[i].Mass * inv_m) * inv_eg);
                }
            } else if(dE < 0.0 && std::isfinite(dE) && e_cr_committed_glob[b] > 0.0) {
                const double fac = std::max(0.0, 1.0 + dE / e_cr_committed_glob[b]);
                for(int g = 0; g < ng; g++) {
                    const int i = p_idx[g];
                    CellP[i].CosmicRay_Number_in_Bin[b] *= (MyFloat)fac;
                }
            }
#endif
        }
    }
    return true;
}

bool cr_implicit_schur_replay_crosscut_recovery(const int *p_idx, int ng,
                                                int n_bins,
                                                const double *cr_e_rec_glob,
                                                const double *cr_n_rec_glob,
                                                double m_gas_rec_glob,
                                                const double *e_cr_rec_glob,
                                                const double *n_cr_rec_glob)
{
    if(!cr_e_rec_glob || n_bins <= 0) { return true; }
    const int nb = std::min(n_bins, (int)N_CR_PARTICLE_BINS);
    if(!(m_gas_rec_glob > 0.0)) {
        for(int b = 0; b < nb; b++) {
            if(!std::isfinite(cr_e_rec_glob[b]) || cr_e_rec_glob[b] != 0.0) { return false; }
#ifdef CRFLUID_EVOLVE_SPECTRUM
            if(cr_n_rec_glob && (!std::isfinite(cr_n_rec_glob[b]) || cr_n_rec_glob[b] != 0.0)) { return false; }
#endif
        }
        return true;
    }
    /* Feasibility pre-check across ALL bins BEFORE mutating any CellP state! */
    for(int b = 0; b < nb; b++) {
        const double dE = cr_e_rec_glob[b];
        if(!std::isfinite(dE)) { return false; }
        if(dE < 0.0) {
            if(!e_cr_rec_glob || !(e_cr_rec_glob[b] > 0.0) || (-dE) > e_cr_rec_glob[b] * (1.0 + 1.0e-12)) {
                return false;
            }
        }
#ifdef CRFLUID_EVOLVE_SPECTRUM
        if(cr_n_rec_glob) {
            const double dN = cr_n_rec_glob[b];
            if(!std::isfinite(dN)) { return false; }
            if(dN < 0.0) {
                if(!n_cr_rec_glob || !(n_cr_rec_glob[b] > 0.0) || (-dN) > n_cr_rec_glob[b] * (1.0 + 1.0e-12)) {
                    return false;
                }
            }
        }
#endif
    }
    if(ng <= 0 || !p_idx) { return true; }
    const double inv_m = 1.0 / m_gas_rec_glob;
    for(int b = 0; b < nb; b++) {
        const double dE = cr_e_rec_glob[b];
        if(dE > 0.0) {
            for(int g = 0; g < ng; g++) {
                const int i = p_idx[g];
                const double w_i = (double)P[i].Mass * inv_m;
                CellP[i].CosmicRayEnergy[b]     += (MyFloat)(dE * w_i);
                CellP[i].CosmicRayEnergyPred[b] += (MyFloat)(dE * w_i);
            }
        } else if(dE < 0.0) {
            /* ONE common global debit factor across all MPI ranks (never divide by local e_tot_loc!). */
            const double fac_e = std::max(0.0, 1.0 + dE / e_cr_rec_glob[b]);
            for(int g = 0; g < ng; g++) {
                const int i = p_idx[g];
                CellP[i].CosmicRayEnergy[b]     *= (MyFloat)fac_e;
                CellP[i].CosmicRayEnergyPred[b] *= (MyFloat)fac_e;
            }
        }
#ifdef CRFLUID_EVOLVE_SPECTRUM
        if(cr_n_rec_glob) {
            const double dN = cr_n_rec_glob[b];
            if(dN > 0.0) {
                for(int g = 0; g < ng; g++) {
                    const int i = p_idx[g];
                    const double w_i = (double)P[i].Mass * inv_m;
                    CellP[i].CosmicRay_Number_in_Bin[b] += (MyFloat)(dN * w_i);
                }
            } else if(dN < 0.0) {
                const double fac_n = std::max(0.0, 1.0 + dN / n_cr_rec_glob[b]);
                for(int g = 0; g < ng; g++) {
                    const int i = p_idx[g];
                    CellP[i].CosmicRay_Number_in_Bin[b] *= (MyFloat)fac_n;
                }
            }
        } else if(dE > 0.0) {
            const double inv_eg = 1.0 / (double)return_CRbin_kinetic_energy_in_GeV_binvalsNRR(b);
            for(int g = 0; g < ng; g++) {
                const int i = p_idx[g];
                CellP[i].CosmicRay_Number_in_Bin[b] += (MyFloat)(dE * ((double)P[i].Mass * inv_m) * inv_eg);
            }
        } else if(dE < 0.0) {
            const double fac_e = std::max(0.0, 1.0 + dE / e_cr_rec_glob[b]);
            for(int g = 0; g < ng; g++) {
                const int i = p_idx[g];
                CellP[i].CosmicRay_Number_in_Bin[b] *= (MyFloat)fac_e;
            }
        }
#endif
    }
    return true;
}

bool cr_implicit_try_transport_subcycle_step(bool (*skip_cell_fn)(int))
{
#if !defined(CR_IMPLICIT_SCHUR) || !defined(TRANSPORT_SUBCYCLE) || defined(RADTRANSFER) || defined(TRANSPORT_SUBCYCLE_COOLING) || defined(COOLING_OPERATOR_SPLIT) || defined(CRFLUID_EVOLVE_SCATTERINGWAVES)
    (void)skip_cell_fn;
    return false;
#else
    /* O(1) fast-reject before touching GPU state or scanning any particles on large/tiny-N steps. */
    if(All.Transport_Subcycle_N <= 1 ||
       All.TotN_gas <= 0 || All.TotN_gas > (long long)CR_IMP_MAX_CORE) {
        return false;
    }

    GIZMO_GPU_ENSURE_ALL_FRESH();

    /* O(N_active) scan of active gas cells first; never touch full N_gas on tiny-N steps */
    std::vector<int> act_gas;
    act_gas.reserve(ActiveParticleList.size());
    int n_skipped_loc = 0;
    int bad_bin_loc = 0;
    uint64_t bin_mask_loc = 0ULL;
    double dt_min_loc = 1.0e300, dt_max_loc = 0.0;
    for(int i : ActiveParticleList) {
        if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) { continue; }
        if(skip_cell_fn && skip_cell_fn(i)) { n_skipped_loc++; continue; }
        const double dti = get_particle_timestep_in_physical(i, P);
        if(!(dti > 0.0) || !std::isfinite(dti)) { continue; }
        const int tb = (int)P[i].TimeBin;
        if(tb < 0 || tb >= 64) { bad_bin_loc = 1; continue; }
        act_gas.push_back(i);
        bin_mask_loc |= (1ULL << (unsigned)tb);
        if(dti < dt_min_loc) { dt_min_loc = dti; }
        if(dti > dt_max_loc) { dt_max_loc = dti; }
    }

    int loc_ns[3]  = {(int)act_gas.size(), n_skipped_loc, bad_bin_loc};
    int glob_ns[3] = {0, 0, 0};
    MPI_Allreduce(loc_ns, glob_ns, 3, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if(glob_ns[2] != 0) { return false; }
    const int n_glob = glob_ns[0];
    if(n_glob == 0 && glob_ns[1] > 0) { return true; }
    if(n_glob <= 0 || n_glob > CR_IMP_MAX_CORE || glob_ns[1] != 0) {
        return false;
    }

    /* Bounded (<= CR_IMP_MAX_CORE) exact full-gas closure check so zero active-to-inactive
     * or super-stepped boundary faces exist (also handles zero-mass gas placeholders). */
    int n_gas_total_loc = 0;
    for(int i = 0; i < N_gas; i++) {
        if(P[i].Type == 0 && P[i].Mass > 0.0) { n_gas_total_loc++; }
    }
    int n_gas_total_glob = 0;
    MPI_Allreduce(&n_gas_total_loc, &n_gas_total_glob, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if(n_glob != n_gas_total_glob) {
        return false;
    }

    /* Strict uniform-active-timebin contract */
    uint64_t bin_mask_glob = 0ULL;
    MPI_Allreduce(&bin_mask_loc, &bin_mask_glob, 1, MPI_UINT64_T, MPI_BOR, MPI_COMM_WORLD);
    int n_active_bins = 0;
    for(int b = 0; b < 64; b++) {
        if((bin_mask_glob & (1ULL << (unsigned)b)) != 0ULL) { n_active_bins++; }
    }
    if(n_active_bins != 1) { return false; }

    double dt_min_g = 0.0, dt_max_g = 0.0;
    MPI_Allreduce(&dt_min_loc, &dt_min_g, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&dt_max_loc, &dt_max_g, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if(!(dt_min_g > 0.0) || !std::isfinite(dt_max_g) || (dt_max_g - dt_min_g) > 1.0e-9 * dt_max_g) {
        return false;
    }

    const int nb_loc = (int)act_gas.size();
    const double v_zero[3] = {0.0, 0.0, 0.0};
    const bool is_comov = (All.ComovingIntegrationOn != 0);
    const double a_now = is_comov ? (double)All.cf_atime : 1.0;
    const double H_now = is_comov ? (double)All.cf_hubble_a : 0.0;
    /* Guard frozen-a expansion over a single comoving transport subcycle step (<= 1% d(ln a)). */
    if(is_comov && (!std::isfinite(a_now) || !(a_now > 0.0) || !std::isfinite(H_now) ||
                    std::fabs(H_now * dt_max_g) > 0.01)) {
        return false;
    }

    CrImplicitWindowResult res{};
    const bool ok = cr_implicit_schur_solve_window_collective(
        MPI_COMM_WORLD, 0ULL, dt_max_g,
        act_gas.empty() ? nullptr : act_gas.data(), nb_loc,
        nullptr, v_zero, res, a_now, a_now, H_now,
        /*hooks=*/nullptr, /*transport_only_subcycle=*/true);
    if(!ok || !res.valid) { return false; }

    const int loc_pre = cr_implicit_schur_prevalidate_commit(
        act_gas.empty() ? nullptr : act_gas.data(), nb_loc,
        &res, N_CR_PARTICLE_BINS,
        nullptr, 0, nullptr, nullptr, nullptr, nullptr, 0.0, nullptr) ? 1 : 0;
    int glob_pre = 0;
    MPI_Allreduce(&loc_pre, &glob_pre, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!glob_pre) { return false; }

    if(!cr_implicit_schur_apply_window_commit(
            act_gas.empty() ? nullptr : act_gas.data(), nb_loc,
            &res, nullptr, 0, nullptr, nullptr, nullptr, nullptr, 0.0, nullptr,
            /*dt_for_rate=*/dt_max_g)) {
        endrun(90009004);
    }

    g_cr_imp_stats.tsub_calls++;
    return true;
#endif
}

#endif /* CR_IMPLICIT_SCHUR_CORE && COSMIC_RAY_FLUID */
