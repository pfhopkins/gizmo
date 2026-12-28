/* ============================================================================
 * Standalone Classical GPU-Resident Implicit Multi-Group M1 Schur-PCG Solver
 * & Coupled RT-Thermochemistry (`src/radiation/rt_implicit_schur.cc`)
 *
 * Compiled as a GPU_OBJ (CUDA / HIP / OpenMP). Strictly classical physics and
 * numerics: zero ML dependency, zero bytes added to P[]/CellP[], zero env-var
 * knobs. Executes device-resident on Kokkos::DefaultExecutionSpace with
 * persistent over-aligned device workspace (single H2D/D2H per region solve),
 * reusing GIZMO's native device physics kernels as single source of truth.
 * ============================================================================ */

#include <Kokkos_Core.hpp>
#include <mpi.h>
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"

#if defined(RT_IMPLICIT_SCHUR_CORE) && defined(RADTRANSFER)

#include "../core/timestep_functions.h"
#include "../mesh/kernel.h"
#include "../hydro/hydro_structs.h"
#include "../hydro/hydro_pair_types.h"
#include "../hydro/reimann.h"
#include "../hydro/compute_finitevol_faces_functions.h"
#include "../hydro/gradient_functions.h"
#include "../radiation/rt_functions.h"
#include "../radiation/rt_diffusion_explicit_functions.h"
#ifdef RT_SOURCE_INJECTION
#include "../radiation/rt_source_injection_local_in.h"
#include "../radiation/rt_source_injection_loop.h"
#endif
#ifdef COOLING
#include "../cooling/cooling.h"
#endif
#include "../system/gpu_particles_arena.h"
#include "../gravity/force_node_drift_sync.h"
#include "../mesh/gpu_neighbor_list.h" /* gizmo_mark_kernel_radius_dirty_indices */
#ifdef RT_IMPLICIT_SCHUR_SELF_TEST
#include "../mesh/gpu_dirty_tracker.h"
#endif
#include "rt_implicit_schur.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace {

using RtExecSpace = Kokkos::DefaultExecutionSpace;
using RtMemSpace  = RtExecSpace::memory_space;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
using RtTeamPolicy = Kokkos::TeamPolicy<RtExecSpace, Kokkos::LaunchBounds<512, 1>>;
#else
using RtTeamPolicy = Kokkos::TeamPolicy<RtExecSpace>;
#endif
using RtTeamMember = RtTeamPolicy::member_type;

/* Hard memory & iteration caps (fail-closed refusal, never silent truncation) */
constexpr int    RT_IMP_MAX_CORE_GAS   = 32768;
constexpr int    RT_IMP_MAX_GHOST_GAS  = 8192;
constexpr int    RT_IMP_MAX_SOURCES    = 4096;
constexpr int    RT_IMP_MAX_SUBSTEPS   = 65536;
constexpr int    RT_IMP_MAX_GEO_SEGS   = 8;
constexpr int    RT_IMP_PCG_MAX_IT     = 128;
constexpr double RT_IMP_PCG_REL_TOL    = 1.0e-6; /* relative L2 residual tolerance */
constexpr double RT_IMP_PCG_PT_TOL     = 2.0e-3; /* pointwise residual tolerance */
constexpr double RT_IMP_FLOOR_MAX_FRAC = 1.0e-4;
constexpr double RT_IMP_MODEB_CUT_TOL  = 0.05;
/* Conservative cap on cosmological scale-factor variation across a single macro-step:
 * native TRANSPORT_SUBCYCLE also holds cf_atime fixed across a step; limiting |H*dt| <= 1%
 * keeps comoving geometry/units accurate while failing safe to native subcycling on giant steps. */
[[maybe_unused]] constexpr double RT_IMP_MAX_COMOV_HDT  = 0.01;

#ifdef RT_IMPLICIT_SCHUR_SELF_TEST
static bool g_rt_imp_test_fail_discovery_rank0 = false;
static bool g_rt_imp_test_allow_notree_scan    = false;
static int  g_rt_imp_test_discovery_hits       = 0;
#endif

#if defined(__GNUC__) || defined(__clang__)
#define RT_IMP_NOINLINE __attribute__((noinline))
#else
#define RT_IMP_NOINLINE
#endif

template <typename T>
KOKKOS_INLINE_FUNCTION
Vec3<T> rt_make_vec3(T x, T y, T z)
{
    Vec3<T> v = {};
    v[0] = x; v[1] = y; v[2] = z;
    return v;
}

KOKKOS_INLINE_FUNCTION
double rt_fmax(double a, double b) {return (a > b) ? a : b;}

KOKKOS_INLINE_FUNCTION
double rt_fmin(double a, double b) {return (a < b) ? a : b;}

/* Comoving cell volume matching hydro_row_precomp_init() (incl. HYDRO_REGULAR_GRID_STATIC) */
KOKKOS_INLINE_FUNCTION
double rt_cell_comov_vol(int i, const struct particle_data *d_P, const struct gas_cell_data *d_C)
{
    double V = (double)d_P[i].Mass / rt_fmax(1.0e-30, (double)d_C[i].Density);
#if HYDRO_REGULAR_GRID_STATIC
    if(All.RegularGridCellVol > 0.0) {V = (double)All.RegularGridCellVol;}
#endif
    return rt_fmax(1.0e-30, V);
}

/* Volume-based physical cell length matching native hydro_functions.h & gradient_functions.h */
KOKKOS_INLINE_FUNCTION
double rt_cell_vol_phys_size(double V_comov)
{
    const double vc = rt_fmax(1.0e-30, V_comov);
#if (NUMDIMS == 3)
    return cbrt(vc) * All.cf_atime;
#elif (NUMDIMS == 2)
    return sqrt(vc) * All.cf_atime;
#else
    return vc * All.cf_atime;
#endif
}

/* Minimum M1-realizable photon energy floor for a given flux vector max(MIN_REAL_NUMBER, |F|/c_r) */
template <typename VecT>
KOKKOS_INLINE_FUNCTION
double rt_ghost_flux_floor(const VecT &F)
{
#ifdef RT_EVOLVE_FLUX
    const double fx = (double)F[0];
    const double fy = (double)F[1];
    const double fz = (double)F[2];
    const double fmag = sqrt(fx*fx + fy*fy + fz*fz);
    return rt_fmax((double)MIN_REAL_NUMBER, fmag / rt_fmax(1.0e-30, (double)C_LIGHT_CODE_REDUCED));
#else
    (void)F;
    return (double)MIN_REAL_NUMBER;
#endif
}

/* Realizable exterior-ghost energy surplus respecting BOTH conserved and predicted M1 pairs
 * and the MIN_REAL_NUMBER energy floor. */
KOKKOS_INLINE_FUNCTION
double rt_ghost_avail_surplus(int j, int kf, const struct gas_cell_data *d_C, double dE_acc)
{
    const double e_c = (double)d_C[j].Rad_E_gamma[kf] + dE_acc;
    const double e_p = (double)d_C[j].Rad_E_gamma_Pred[kf] + dE_acc;
#ifdef RT_EVOLVE_FLUX
    const double m_c = rt_ghost_flux_floor(d_C[j].Rad_Flux[kf]);
    const double m_p = rt_ghost_flux_floor(d_C[j].Rad_Flux_Pred[kf]);
#else
    const double m_c = (double)MIN_REAL_NUMBER, m_p = (double)MIN_REAL_NUMBER;
#endif
    return rt_fmax(0.0, rt_fmin(e_c - m_c, e_p - m_p));
}

/* Shared pre-commit realizability check for an exterior ghost signed energy delta dE on BOTH pairs */
[[maybe_unused]] static inline bool rt_ghost_debit_realizable(double e_cons_0, double e_pred_0,
                                                              double m_cons, double m_pred, double dE)
{
    if(!std::isfinite(dE)) {return false;}
    const double e_c = e_cons_0 + dE;
    const double e_p = e_pred_0 + dE;
    if(!std::isfinite(e_c) || !std::isfinite(e_p) || e_c < 0.0 || e_p < 0.0) {return false;}
    const double e_c_out = (double)(MyFloat)std::max((double)MIN_REAL_NUMBER, e_c);
    const double e_p_out = (double)(MyFloat)std::max((double)MIN_REAL_NUMBER, e_p);
    if(!std::isfinite(e_c_out) || !std::isfinite(e_p_out)) {return false;}
    if(dE < 0.0 && (e_c < m_cons || e_p < m_pred || e_c_out < m_cons || e_p_out < m_pred)) {return false;}
    return true;
}

KOKKOS_INLINE_FUNCTION
void rt_wrap_delta(double &dx, double &dy, double &dz)
{
#ifdef BOX_PERIODIC
    NEAREST_XYZ(dx, dy, dz, -1);
#else
    (void)dx; (void)dy; (void)dz;
#endif
}

/* Adapter structs matching exact requirements of compute_finitevol_faces()
 * and rt_diffusion_explicit_compute_pair_impl() (zero duplicated physics). */
struct RtImpPairLocal {
    MyDouble Mass;
    MyDouble Density;
    MyFloat  ConditionNumber;
#if defined(EOS_ELASTIC) && defined(EOS_TYPES_DEFAULTGAS_AND_SOLIDS)
    int      CompositionType;
#endif
    Vec3<MyDouble> Vel;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    Vec3<MyDouble> ParticleVel;
#endif
    SymmetricTensor2<MyDouble> NV_T;
#if defined(KERNEL_CRK_FACES)
    MyDouble Tensor_CRK_Face_Corrections[16];
#endif
    MyDouble Rad_E_gamma[N_RT_FREQ_BINS];
    MyDouble Rad_Kappa[N_RT_FREQ_BINS];
    MyDouble RT_DiffusionCoeff[N_RT_FREQ_BINS];
#ifdef RT_EVOLVE_FLUX
    Vec3<MyDouble> Rad_Flux[N_RT_FREQ_BINS];
#endif
    SymmetricTensor2<MyDouble> ET[N_RT_FREQ_BINS];
    struct {
        Vec3<MyFloat> Rad_E_gamma_ET[N_RT_FREQ_BINS];
#ifdef RT_M1_SECONDORDER
        MyFloat Rad_E_gamma_Grad[N_RT_FREQ_BINS][3];
        MyFloat Rad_Flux_Grad[N_RT_FREQ_BINS][3][3];
#endif
    } Gradients;
#ifdef RT_INFRARED
    MyDouble Radiation_Temperature;
#endif
};

struct RtImpPairOut {
    MyDouble Dt_Rad_E_gamma[N_RT_FREQ_BINS];
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    Vec3<MyDouble> Dt_Rad_Flux[N_RT_FREQ_BINS];
#endif
#ifdef RT_INFRARED
    MyDouble Dt_Rad_E_gamma_T_weighted_IR;
#endif
};

struct RtImpGradPass {
    struct {
        double Rad_E_gamma[N_RT_FREQ_BINS];
        double Rad_Flux[N_RT_FREQ_BINS][3];
    } Maxima, Minima;
    Vec3<MyDouble> Gradients_Rad_E_gamma[N_RT_FREQ_BINS];
};


/* Compact wire rows for deterministic MPI_Allgatherv across ranks (ID-sorted) */
struct RtImpGasWire {
    uint64_t id;
    uint64_t child;
    uint64_t gen;
    int      owner_rank;
    int      local_slot;
    int      is_ghost;
    struct particle_data p_row;
    struct gas_cell_data c_row;
    double   pos_end[3];
    double   vel_end[3];
    double   u_hydro_end;
};

struct RtImpSrcWire {
    uint64_t id;
    uint64_t child;
    uint64_t gen;
    double   pos[3];
    double   vel[3];
    double   h;
    double   h_sum;
    double   mass;
    double   density;
    double   lum_rate[N_RT_FREQ_BINS];
    int      is_sink;
    int      type;
};

struct RtImpCsrGraph {
    int n_core = 0;
    int n_tot  = 0;
    std::vector<int> row_ptr;        /* [n_tot + 1] */
    std::vector<int> col_idx;        /* [nnz], ascending j per row */
    std::vector<int> ghost_row_ptr;  /* [n_ghost + 1], reverse ghost -> core-edge CSR */
    std::vector<int> ghost_edge_idx; /* [n_ghost_edges], edge index p into col_idx */
};

/* Portable unmanaged-view copy helpers (zero copy on HostSpace, cudaMemcpy/hipMemcpy on GPU) */
template <typename T>
static void rt_copy_h2d(T *d_dst, const T *h_src, size_t n)
{
    if(n == 0 || !d_dst || !h_src) {return;}
    Kokkos::View<T*, RtMemSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> dv(d_dst, n);
    Kokkos::View<const T*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hv(h_src, n);
    Kokkos::deep_copy(dv, hv);
}

template <typename T>
static void rt_copy_d2h(T *h_dst, const T *d_src, size_t n)
{
    if(n == 0 || !h_dst || !d_src) {return;}
    Kokkos::View<T*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hv(h_dst, n);
    Kokkos::View<const T*, RtMemSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> dv(d_src, n);
    Kokkos::deep_copy(hv, dv);
}

template <typename T>
static void rt_copy_d2d(T *d_dst, const T *d_src, size_t n)
{
    if(n == 0 || !d_dst || !d_src) {return;}
    Kokkos::View<T*, RtMemSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> dd(d_dst, n);
    Kokkos::View<const T*, RtMemSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> ds(d_src, n);
    Kokkos::deep_copy(dd, ds);
}

template <typename T>
static bool rt_dev_ensure(T *&ptr, size_t &cap, size_t need, const char *label)
{
    if(need <= cap && ptr != nullptr) {return true;}
    if(need == 0) {need = 1;}
    if(ptr) {
        gizmo_gpu_free_device(ptr);
        ptr = nullptr;
        cap = 0;
    }
    ptr = (T *)gizmo_gpu_alloc_device(need * sizeof(T), label);
    if(!ptr) {return false;}
    cap = need;
    return true;
}

template <typename T>
static void rt_dev_free(T *&ptr, size_t &cap)
{
    if(ptr) {
        gizmo_gpu_free_device(ptr);
        ptr = nullptr;
    }
    cap = 0;
}

/* Persistent device workspace (over-aligned via gizmo_gpu_alloc_device, zero per-window allocs,
 * zero UVM page faults; freed cleanly in rt_implicit_schur_finalize()).
 * Upper-bound footprint at n_core=4096, n_ghost=1024, nnz=160000, N_RT_FREQ_BINS=5:
 *   P_sub/C_sub (+bak): ~18 MB, CSR+geom: ~8 MB, C2a FCT: ~26 MB, PCG multi-band: ~22 MB (~74 MB total). */
struct RtImpDevWs {
    struct particle_data *d_P_sub = nullptr; size_t cap_P_sub = 0;
    struct gas_cell_data *d_C_sub = nullptr; size_t cap_C_sub = 0;
    struct particle_data *d_P_bak = nullptr; size_t cap_P_bak = 0;
    struct gas_cell_data *d_C_bak = nullptr; size_t cap_C_bak = 0;

    int    *d_row_ptr       = nullptr; size_t cap_row_ptr       = 0;
    int    *d_col_idx       = nullptr; size_t cap_col_idx       = 0;
    int    *d_ghost_row_ptr = nullptr; size_t cap_ghost_row_ptr = 0;
    int    *d_ghost_edge_idx= nullptr; size_t cap_ghost_edge_idx= 0;
    double *d_edge_A        = nullptr; size_t cap_edge_A        = 0;
    double *d_edge_inv_r    = nullptr; size_t cap_edge_inv_r    = 0;
    double *d_edge_nx       = nullptr; size_t cap_edge_nx       = 0;
    double *d_edge_ny       = nullptr; size_t cap_edge_ny       = 0;
    double *d_edge_nz       = nullptr; size_t cap_edge_nz       = 0;

    RtImpSrcWire *d_srcs      = nullptr; size_t cap_srcs      = 0;
#ifdef RT_SOURCE_INJECTION
    RtSrcLocalIn *d_src_locs = nullptr; size_t cap_src_locs  = 0;
#endif
    double *d_src_rates  = nullptr; size_t cap_src_rates  = 0; /* [n_core * NB] */
    double *d_band_src   = nullptr; size_t cap_band_src   = 0; /* [NB * n_core] */
    double *d_du_hydro   = nullptr; size_t cap_du_hydro   = 0; /* [n_core] */
    double *d_dv_rad     = nullptr; size_t cap_dv_rad     = 0; /* [n_core * 3] */
    double *d_dv_rad_bak = nullptr; size_t cap_dv_rad_bak = 0; /* [n_core * 3] guard-fallback backup */
    double *d_dv_pred    = nullptr; size_t cap_dv_pred    = 0; /* [n_core * 3] cooling VelPred delta */
    double *d_dv_pred_bak= nullptr; size_t cap_dv_pred_bak= 0; /* [n_core * 3] guard-fallback backup */
    double *d_v_pre      = nullptr; size_t cap_v_pre      = 0; /* [n_core * 3] */
    double *d_vpred_pre  = nullptr; size_t cap_vpred_pre  = 0; /* [n_core * 3] */
    double *d_ghost_dE   = nullptr; size_t cap_ghost_dE   = 0; /* [n_ghost * NB] */
    double *d_ghost_bak  = nullptr; size_t cap_ghost_bak  = 0; /* [n_ghost * NB] */
#ifdef RT_INFRARED
    double *d_ghost_ir_tw     = nullptr; size_t cap_ghost_ir_tw     = 0; /* [n_ghost] signed T-weighted IR return */
    double *d_ghost_ir_tw_bak = nullptr; size_t cap_ghost_ir_tw_bak = 0; /* [n_ghost] guard-fallback backup */
    double *d_ghost_ir_tmax   = nullptr; size_t cap_ghost_ir_tmax   = 0; /* [n_ghost] max incoming donor T_rad */
    double *d_ghost_ir_tmax_bak = nullptr; size_t cap_ghost_ir_tmax_bak = 0; /* [n_ghost] guard-fallback backup */
    double *d_edge_g_ir_tw    = nullptr; size_t cap_edge_g_ir_tw    = 0; /* [nnz] per-edge IR T-weighted ghost return */
    double *d_edge_g_ir_tmax  = nullptr; size_t cap_edge_g_ir_tmax  = 0; /* [nnz] per-edge incoming donor T_rad */
#endif
    uint8_t *d_act       = nullptr; size_t cap_act        = 0; /* [n_core] */
    double *d_cdt        = nullptr; size_t cap_cdt        = 0; /* [n_core] */
    double *d_cdt_half   = nullptr; size_t cap_cdt_half   = 0; /* [n_core] Strang half-kick dt */
    double *d_save_dte   = nullptr; size_t cap_save_dte   = 0; /* [n_core * NB] Strang saved Dt_Rad_E_gamma */
    double *d_save_je    = nullptr; size_t cap_save_je    = 0; /* [n_core * NB] Strang saved Rad_Je */
    double *d_save_dtf   = nullptr; size_t cap_save_dtf   = 0; /* [n_core * NB * 3] Strang saved Dt_Rad_Flux */
    double *d_save_irtw  = nullptr; size_t cap_save_irtw  = 0; /* [n_core] Strang saved Dt_Rad_E_gamma_T_weighted_IR */
    double *d_e_bar      = nullptr; size_t cap_e_bar      = 0; /* [n_core * NB] */
    double *d_cell_floor = nullptr; size_t cap_cell_floor = 0; /* [n_core * NB] */
    double *d_floor_band = nullptr; size_t cap_floor_band = 0; /* [NB] */

    /* Explicit multi-level FCT scratch */
    int    *d_stride       = nullptr; size_t cap_stride       = 0; /* [n_core] */
    double *d_dt_cfl       = nullptr; size_t cap_dt_cfl       = 0; /* [n_core] */
    double *d_reg_dE       = nullptr; size_t cap_reg_dE       = 0; /* [n_core * NB] */
    double *d_reg_dF       = nullptr; size_t cap_reg_dF       = 0; /* [n_core * NB * 3] */
    double *d_reg_irT      = nullptr; size_t cap_reg_irT      = 0; /* [n_core] */
    uint8_t *d_edge_act    = nullptr; size_t cap_edge_act     = 0; /* [nnz] */
    double *d_edge_dE      = nullptr; size_t cap_edge_dE      = 0; /* [nnz * NB] */
    double *d_edge_dF      = nullptr; size_t cap_edge_dF      = 0; /* [nnz * NB * 3] */
    double *d_edge_irT     = nullptr; size_t cap_edge_irT     = 0; /* [nnz] */
    double *d_cell_scale   = nullptr; size_t cap_cell_scale   = 0; /* [n_core * NB] */
    double *d_ghost_scale  = nullptr; size_t cap_ghost_scale  = 0; /* [n_ghost * NB] */
    double *d_edge_ghost_dE= nullptr; size_t cap_edge_ghost_dE= 0; /* [nnz * NB] */

    /* Multi-band TeamPolicy Schur-PCG scratch (sized for ALL N_RT_FREQ_BINS concurrently) */
    double *d_V            = nullptr; size_t cap_V            = 0; /* [n_tot] */
    double *d_u_n          = nullptr; size_t cap_u_n          = 0; /* [NB * n_tot] */
    double *d_u_cur        = nullptr; size_t cap_u_cur        = 0; /* [NB * n_tot] */
    double *d_edge_G       = nullptr; size_t cap_edge_G       = 0; /* [NB * nnz] */
    double *d_edge_damp    = nullptr; size_t cap_edge_damp    = 0; /* [NB * nnz] */
    double *d_lag_scale    = nullptr; size_t cap_lag_scale    = 0; /* [NB * n_core] */
    double *d_scale_out    = nullptr; size_t cap_scale_out    = 0; /* [NB * n_core] */
    double *d_diag         = nullptr; size_t cap_diag         = 0; /* [NB * n_core] */
    double *d_rhs          = nullptr; size_t cap_rhs          = 0; /* [NB * n_core] */
    double *d_x            = nullptr; size_t cap_x            = 0; /* [NB * n_core] */
    double *d_r            = nullptr; size_t cap_r            = 0; /* [NB * n_core] */
    double *d_z            = nullptr; size_t cap_z            = 0; /* [NB * n_core] */
    double *d_p            = nullptr; size_t cap_p            = 0; /* [NB * n_core] */
    double *d_Ap           = nullptr; size_t cap_Ap           = 0; /* [NB * n_core] */
    double *d_edge_g_ret   = nullptr; size_t cap_edge_g_ret   = 0; /* [NB * nnz] */
    double *d_warm_u       = nullptr; size_t cap_warm_u       = 0; /* [NB * n_core] */
    double *d_u_jac        = nullptr; size_t cap_u_jac        = 0; /* [NB * n_tot] 1-step Schur Jacobi baseline */
    double *d_g_sum_dt     = nullptr; size_t cap_g_sum_dt     = 0; /* [NB * n_core] sum_j G_ij*dt */
    double *d_cell_lu      = nullptr; size_t cap_cell_lu      = 0; /* [NB * n_tot] log(u_jac) */
    double *d_cell_tau     = nullptr; size_t cap_cell_tau     = 0; /* [NB * n_tot] */
    int    *d_band_iters   = nullptr; size_t cap_band_iters   = 0; /* [NB] */
    double *d_band_rel_res = nullptr; size_t cap_band_rel_res = 0; /* [NB] */
    int    *d_band_conv    = nullptr; size_t cap_band_conv    = 0; /* [NB] */
    int    *d_kick_lim_hits= nullptr; size_t cap_kick_lim_hits= 0; /* [1] */

    /* Host staging buffers for P_sub / C_sub (avoids repeated heap allocs) */
    std::vector<struct particle_data> h_P_sub;
    std::vector<struct gas_cell_data> h_C_sub;

    bool ensure_cells(int n_core, int n_tot, int n_src)
    {
        const size_t nc  = (size_t)std::max(1, n_core);
        const size_t nt  = (size_t)std::max(1, n_tot);
        const size_t ng  = (size_t)std::max(1, n_tot - n_core);
        const size_t ns  = (size_t)std::max(1, n_src);
        const size_t nb  = (size_t)N_RT_FREQ_BINS;
        if(h_P_sub.size() < nt) {h_P_sub.resize(nt);}
        if(h_C_sub.size() < nt) {h_C_sub.resize(nt);}
        return rt_dev_ensure(d_P_sub,        cap_P_sub,        nt,             "rt_imp_d_P") &&
               rt_dev_ensure(d_C_sub,        cap_C_sub,        nt,             "rt_imp_d_C") &&
               rt_dev_ensure(d_P_bak,        cap_P_bak,        nc,             "rt_imp_d_P_bak") &&
               rt_dev_ensure(d_C_bak,        cap_C_bak,        nc,             "rt_imp_d_C_bak") &&
               rt_dev_ensure(d_row_ptr,       cap_row_ptr,       nt + 1u,        "rt_imp_d_row_ptr") &&
               rt_dev_ensure(d_ghost_row_ptr, cap_ghost_row_ptr, ng + 1u,        "rt_imp_d_grow_ptr") &&
               rt_dev_ensure(d_srcs,          cap_srcs,          ns,             "rt_imp_d_srcs") &&
#ifdef RT_SOURCE_INJECTION
               rt_dev_ensure(d_src_locs,     cap_src_locs,     ns,             "rt_imp_d_src_locs") &&
#endif
               rt_dev_ensure(d_src_rates,    cap_src_rates,    nc * nb,        "rt_imp_d_src_rates") &&
               rt_dev_ensure(d_band_src,     cap_band_src,     nb * nc,        "rt_imp_d_band_src") &&
               rt_dev_ensure(d_du_hydro,     cap_du_hydro,     nc,             "rt_imp_d_du_hydro") &&
               rt_dev_ensure(d_dv_rad,       cap_dv_rad,       nc * 3u,        "rt_imp_d_dv_rad") &&
               rt_dev_ensure(d_dv_rad_bak,   cap_dv_rad_bak,   nc * 3u,        "rt_imp_d_dv_bak") &&
               rt_dev_ensure(d_dv_pred,      cap_dv_pred,      nc * 3u,        "rt_imp_d_dv_pred") &&
               rt_dev_ensure(d_dv_pred_bak,  cap_dv_pred_bak,  nc * 3u,        "rt_imp_d_dvp_bak") &&
               rt_dev_ensure(d_v_pre,        cap_v_pre,        nc * 3u,        "rt_imp_d_v_pre") &&
               rt_dev_ensure(d_vpred_pre,    cap_vpred_pre,    nc * 3u,        "rt_imp_d_vp_pre") &&
               rt_dev_ensure(d_ghost_dE,     cap_ghost_dE,     ng * nb,        "rt_imp_d_ghost_dE") &&
               rt_dev_ensure(d_ghost_bak,    cap_ghost_bak,    ng * nb,        "rt_imp_d_ghost_bak") &&
#ifdef RT_INFRARED
               rt_dev_ensure(d_ghost_ir_tw,     cap_ghost_ir_tw,     ng,         "rt_imp_d_g_irtw") &&
               rt_dev_ensure(d_ghost_ir_tw_bak, cap_ghost_ir_tw_bak, ng,         "rt_imp_d_g_irtwb") &&
               rt_dev_ensure(d_ghost_ir_tmax,   cap_ghost_ir_tmax,   ng,         "rt_imp_d_g_irtm") &&
               rt_dev_ensure(d_ghost_ir_tmax_bak,cap_ghost_ir_tmax_bak,ng,       "rt_imp_d_g_irtmb") &&
#endif
               rt_dev_ensure(d_act,          cap_act,          nc,             "rt_imp_d_act") &&
               rt_dev_ensure(d_cdt,          cap_cdt,          nc,             "rt_imp_d_cdt") &&
               rt_dev_ensure(d_cdt_half,     cap_cdt_half,     nc,             "rt_imp_d_cdt_h") &&
               rt_dev_ensure(d_save_dte,     cap_save_dte,     nc * nb,        "rt_imp_d_sdte") &&
               rt_dev_ensure(d_save_je,      cap_save_je,      nc * nb,        "rt_imp_d_sje") &&
               rt_dev_ensure(d_save_dtf,     cap_save_dtf,     nc * nb * 3u,   "rt_imp_d_sdtf") &&
               rt_dev_ensure(d_save_irtw,    cap_save_irtw,    nc,             "rt_imp_d_sirtw") &&
               rt_dev_ensure(d_e_bar,        cap_e_bar,        nc * nb,        "rt_imp_d_e_bar") &&
               rt_dev_ensure(d_cell_floor,   cap_cell_floor,   nc * nb,        "rt_imp_d_cell_fl") &&
               rt_dev_ensure(d_floor_band,   cap_floor_band,   nb,             "rt_imp_d_fl_band") &&
               rt_dev_ensure(d_stride,       cap_stride,       nc,             "rt_imp_d_stride") &&
               rt_dev_ensure(d_dt_cfl,       cap_dt_cfl,       nc,             "rt_imp_d_dt_cfl") &&
               rt_dev_ensure(d_reg_dE,       cap_reg_dE,       nc * nb,        "rt_imp_d_reg_dE") &&
               rt_dev_ensure(d_reg_dF,       cap_reg_dF,       nc * nb * 3u,   "rt_imp_d_reg_dF") &&
               rt_dev_ensure(d_reg_irT,      cap_reg_irT,      nc,             "rt_imp_d_reg_irT") &&
               rt_dev_ensure(d_cell_scale,   cap_cell_scale,   nc * nb,        "rt_imp_d_cscale") &&
               rt_dev_ensure(d_ghost_scale,  cap_ghost_scale,  ng * nb,        "rt_imp_d_gscale") &&
               rt_dev_ensure(d_V,            cap_V,            nt,             "rt_imp_d_V") &&
               rt_dev_ensure(d_u_n,          cap_u_n,          nb * nt,        "rt_imp_d_u_n") &&
               rt_dev_ensure(d_u_cur,        cap_u_cur,        nb * nt,        "rt_imp_d_u_cur") &&
               rt_dev_ensure(d_lag_scale,    cap_lag_scale,    nb * nc,        "rt_imp_d_lscale") &&
               rt_dev_ensure(d_scale_out,    cap_scale_out,    nb * nc,        "rt_imp_d_sout") &&
               rt_dev_ensure(d_diag,         cap_diag,         nb * nc,        "rt_imp_d_diag") &&
               rt_dev_ensure(d_rhs,          cap_rhs,          nb * nc,        "rt_imp_d_rhs") &&
               rt_dev_ensure(d_x,            cap_x,            nb * nc,        "rt_imp_d_x") &&
               rt_dev_ensure(d_r,            cap_r,            nb * nc,        "rt_imp_d_r") &&
               rt_dev_ensure(d_z,            cap_z,            nb * nc,        "rt_imp_d_z") &&
               rt_dev_ensure(d_p,            cap_p,            nb * nc,        "rt_imp_d_p") &&
               rt_dev_ensure(d_Ap,           cap_Ap,           nb * nc,        "rt_imp_d_Ap") &&
               rt_dev_ensure(d_warm_u,       cap_warm_u,       nb * nc,        "rt_imp_d_warm_u") &&
               rt_dev_ensure(d_u_jac,        cap_u_jac,        nb * nt,        "rt_imp_d_u_jac") &&
               rt_dev_ensure(d_g_sum_dt,     cap_g_sum_dt,     nb * nc,        "rt_imp_d_gsum") &&
               rt_dev_ensure(d_cell_lu,      cap_cell_lu,      nb * nt,        "rt_imp_d_clu") &&
               rt_dev_ensure(d_cell_tau,     cap_cell_tau,     nb * nt,        "rt_imp_d_ctau") &&
               rt_dev_ensure(d_band_iters,   cap_band_iters,   nb,             "rt_imp_d_biters") &&
               rt_dev_ensure(d_band_rel_res, cap_band_rel_res, nb,             "rt_imp_d_brres") &&
               rt_dev_ensure(d_band_conv,    cap_band_conv,    nb,             "rt_imp_d_bconv") &&
               rt_dev_ensure(d_kick_lim_hits,cap_kick_lim_hits,1u,             "rt_imp_d_klim");
    }

    bool ensure_edges(size_t nnz, bool need_explicit_edges, size_t n_ghost_edges = 0u)
    {
        const size_t ne = std::max<size_t>(1u, nnz);
        const size_t nge = std::max<size_t>(1u, n_ghost_edges);
        const size_t nb = (size_t)N_RT_FREQ_BINS;
        bool ok = rt_dev_ensure(d_col_idx,        cap_col_idx,        ne,      "rt_imp_d_col_idx") &&
                  rt_dev_ensure(d_ghost_edge_idx, cap_ghost_edge_idx, nge,     "rt_imp_d_gedge") &&
                  rt_dev_ensure(d_edge_A,         cap_edge_A,         ne,      "rt_imp_d_edge_A") &&
                  rt_dev_ensure(d_edge_inv_r, cap_edge_inv_r, ne,      "rt_imp_d_edge_ir") &&
                  rt_dev_ensure(d_edge_nx,    cap_edge_nx,    ne,      "rt_imp_d_edge_nx") &&
                  rt_dev_ensure(d_edge_ny,    cap_edge_ny,    ne,      "rt_imp_d_edge_ny") &&
                  rt_dev_ensure(d_edge_nz,    cap_edge_nz,    ne,      "rt_imp_d_edge_nz") &&
                  rt_dev_ensure(d_edge_G,     cap_edge_G,     nb * ne, "rt_imp_d_edge_G") &&
                  rt_dev_ensure(d_edge_damp,  cap_edge_damp,  nb * ne, "rt_imp_d_edge_dp") &&
                  rt_dev_ensure(d_edge_g_ret,     cap_edge_g_ret,     nb * ne, "rt_imp_d_edge_gr")
#ifdef RT_INFRARED
                  && rt_dev_ensure(d_edge_g_ir_tw,   cap_edge_g_ir_tw,   ne,      "rt_imp_d_eg_irtw")
                  && rt_dev_ensure(d_edge_g_ir_tmax, cap_edge_g_ir_tmax, ne,      "rt_imp_d_eg_irtm")
#endif
                  ;
        if(ok && need_explicit_edges) {
            ok = rt_dev_ensure(d_edge_act,      cap_edge_act,      ne,           "rt_imp_d_eact") &&
                 rt_dev_ensure(d_edge_dE,       cap_edge_dE,       ne * nb,      "rt_imp_d_edE") &&
                 rt_dev_ensure(d_edge_dF,       cap_edge_dF,       ne * nb * 3u, "rt_imp_d_edF") &&
                 rt_dev_ensure(d_edge_irT,      cap_edge_irT,      ne,           "rt_imp_d_eirT") &&
                 rt_dev_ensure(d_edge_ghost_dE, cap_edge_ghost_dE, ne * nb,      "rt_imp_d_egdE");
        }
        return ok;
    }

    void free_all()
    {
        Kokkos::fence();
        rt_dev_free(d_P_sub, cap_P_sub);
        rt_dev_free(d_C_sub, cap_C_sub);
        rt_dev_free(d_P_bak, cap_P_bak);
        rt_dev_free(d_C_bak, cap_C_bak);
        rt_dev_free(d_row_ptr, cap_row_ptr);
        rt_dev_free(d_col_idx, cap_col_idx);
        rt_dev_free(d_ghost_row_ptr, cap_ghost_row_ptr);
        rt_dev_free(d_ghost_edge_idx, cap_ghost_edge_idx);
        rt_dev_free(d_edge_A, cap_edge_A);
        rt_dev_free(d_edge_inv_r, cap_edge_inv_r);
        rt_dev_free(d_edge_nx, cap_edge_nx);
        rt_dev_free(d_edge_ny, cap_edge_ny);
        rt_dev_free(d_edge_nz, cap_edge_nz);
        rt_dev_free(d_srcs, cap_srcs);
#ifdef RT_SOURCE_INJECTION
        rt_dev_free(d_src_locs, cap_src_locs);
#endif
        rt_dev_free(d_src_rates, cap_src_rates);
        rt_dev_free(d_band_src, cap_band_src);
        rt_dev_free(d_du_hydro, cap_du_hydro);
        rt_dev_free(d_dv_rad, cap_dv_rad);
        rt_dev_free(d_dv_rad_bak, cap_dv_rad_bak);
        rt_dev_free(d_dv_pred, cap_dv_pred);
        rt_dev_free(d_dv_pred_bak, cap_dv_pred_bak);
        rt_dev_free(d_v_pre, cap_v_pre);
        rt_dev_free(d_vpred_pre, cap_vpred_pre);
        rt_dev_free(d_ghost_dE, cap_ghost_dE);
        rt_dev_free(d_ghost_bak, cap_ghost_bak);
#ifdef RT_INFRARED
        rt_dev_free(d_ghost_ir_tw, cap_ghost_ir_tw);
        rt_dev_free(d_ghost_ir_tw_bak, cap_ghost_ir_tw_bak);
        rt_dev_free(d_ghost_ir_tmax, cap_ghost_ir_tmax);
        rt_dev_free(d_ghost_ir_tmax_bak, cap_ghost_ir_tmax_bak);
        rt_dev_free(d_edge_g_ir_tw, cap_edge_g_ir_tw);
        rt_dev_free(d_edge_g_ir_tmax, cap_edge_g_ir_tmax);
#endif
        rt_dev_free(d_act, cap_act);
        rt_dev_free(d_cdt, cap_cdt);
        rt_dev_free(d_cdt_half, cap_cdt_half);
        rt_dev_free(d_save_dte, cap_save_dte);
        rt_dev_free(d_save_je, cap_save_je);
        rt_dev_free(d_save_dtf, cap_save_dtf);
        rt_dev_free(d_save_irtw, cap_save_irtw);
        rt_dev_free(d_e_bar, cap_e_bar);
        rt_dev_free(d_cell_floor, cap_cell_floor);
        rt_dev_free(d_floor_band, cap_floor_band);
        rt_dev_free(d_stride, cap_stride);
        rt_dev_free(d_dt_cfl, cap_dt_cfl);
        rt_dev_free(d_reg_dE, cap_reg_dE);
        rt_dev_free(d_reg_dF, cap_reg_dF);
        rt_dev_free(d_reg_irT, cap_reg_irT);
        rt_dev_free(d_edge_act, cap_edge_act);
        rt_dev_free(d_edge_dE, cap_edge_dE);
        rt_dev_free(d_edge_dF, cap_edge_dF);
        rt_dev_free(d_edge_irT, cap_edge_irT);
        rt_dev_free(d_cell_scale, cap_cell_scale);
        rt_dev_free(d_ghost_scale, cap_ghost_scale);
        rt_dev_free(d_edge_ghost_dE, cap_edge_ghost_dE);
        rt_dev_free(d_V, cap_V);
        rt_dev_free(d_u_n, cap_u_n);
        rt_dev_free(d_u_cur, cap_u_cur);
        rt_dev_free(d_edge_G, cap_edge_G);
        rt_dev_free(d_edge_damp, cap_edge_damp);
        rt_dev_free(d_lag_scale, cap_lag_scale);
        rt_dev_free(d_scale_out, cap_scale_out);
        rt_dev_free(d_diag, cap_diag);
        rt_dev_free(d_rhs, cap_rhs);
        rt_dev_free(d_x, cap_x);
        rt_dev_free(d_r, cap_r);
        rt_dev_free(d_z, cap_z);
        rt_dev_free(d_p, cap_p);
        rt_dev_free(d_Ap, cap_Ap);
        rt_dev_free(d_edge_g_ret, cap_edge_g_ret);
        rt_dev_free(d_warm_u, cap_warm_u);
        rt_dev_free(d_u_jac, cap_u_jac);
        rt_dev_free(d_g_sum_dt, cap_g_sum_dt);
        rt_dev_free(d_cell_lu, cap_cell_lu);
        rt_dev_free(d_cell_tau, cap_cell_tau);
        rt_dev_free(d_band_iters, cap_band_iters);
        rt_dev_free(d_band_rel_res, cap_band_rel_res);
        rt_dev_free(d_band_conv, cap_band_conv);
        rt_dev_free(d_kick_lim_hits, cap_kick_lim_hits);
        h_P_sub.clear(); h_P_sub.shrink_to_fit();
        h_C_sub.clear(); h_C_sub.shrink_to_fit();
    }
};



/* Global persistent context for rt_implicit_schur (0 bytes in P/CellP; freed in finalize) */
struct RtImpCtx {
    int        finalized            = 0;
    RtImpDevWs ws{};

    uint64_t   stat_calls           = 0ULL;
    uint64_t   stat_substeps        = 0ULL;
    uint64_t   stat_cap_vetoes      = 0ULL;
    uint64_t   stat_guard_fallbacks = 0ULL;
    uint64_t   stat_fct_hits        = 0ULL;
    uint64_t   stat_pcg_iters       = 0ULL;
    uint64_t   stat_tsub_calls      = 0ULL;
    double     stat_eval_ms         = 0.0;
};

static RtImpCtx g_rt_imp_ctx{};

/* Portable host parallel-for for host-only CSR build & post-commit scatter */
template <typename Fn>
static inline void rt_host_par_for(int n, Fn &&fn)
{
    if(n <= 0) {return;}
    if(n < 64) {
        for(int i = 0; i < n; i++) {fn(i);}
    } else {
        Kokkos::parallel_for("rt_imp_host",
                             Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, n),
                             [&fn](const int i) { fn(i); });
    }
}

/* Fill RtImpPairLocal from compact cell i (callable on BOTH host and device!) */
KOKKOS_INLINE_FUNCTION
void rt_pack_pair_local(int i, const struct particle_data *P_sub,
                        const struct gas_cell_data *C_sub, RtImpPairLocal &loc)
{
    loc.Mass = P_sub[i].Mass;
    loc.Density = C_sub[i].Density;
    loc.ConditionNumber = C_sub[i].ConditionNumber;
#if defined(EOS_ELASTIC) && defined(EOS_TYPES_DEFAULTGAS_AND_SOLIDS)
    loc.CompositionType = C_sub[i].CompositionType;
#endif
    loc.Vel = rt_make_vec3<MyDouble>(C_sub[i].VelPred[0], C_sub[i].VelPred[1], C_sub[i].VelPred[2]);
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    loc.ParticleVel = rt_make_vec3<MyDouble>(P_sub[i].Vel[0], P_sub[i].Vel[1], P_sub[i].Vel[2]);
#endif
    loc.NV_T = C_sub[i].NV_T;
#if defined(KERNEL_CRK_FACES)
    for(int q = 0; q < 16; q++) {loc.Tensor_CRK_Face_Corrections[q] = C_sub[i].Tensor_CRK_Face_Corrections[q];}
#endif
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
        loc.Rad_E_gamma[kf] = C_sub[i].Rad_E_gamma_Pred[kf];
        loc.Rad_Kappa[kf]   = C_sub[i].Rad_Kappa[kf];
        loc.RT_DiffusionCoeff[kf] = rt_diffusion_coefficient(i, kf, const_cast<struct gas_cell_data *>(C_sub));
#ifdef RT_EVOLVE_FLUX
        loc.Rad_Flux[kf] = rt_make_vec3<MyDouble>(C_sub[i].Rad_Flux_Pred[kf][0],
                                                  C_sub[i].Rad_Flux_Pred[kf][1],
                                                  C_sub[i].Rad_Flux_Pred[kf][2]);
#endif
        loc.ET[kf] = C_sub[i].ET[kf];
        loc.Gradients.Rad_E_gamma_ET[kf] = C_sub[i].Gradients.Rad_E_gamma_ET[kf];
#ifdef RT_M1_SECONDORDER
        for(int d = 0; d < 3; d++) {
            loc.Gradients.Rad_E_gamma_Grad[kf][d] = C_sub[i].Gradients.Rad_E_gamma_Grad[kf][d];
            for(int d2 = 0; d2 < 3; d2++) {loc.Gradients.Rad_Flux_Grad[kf][d][d2] = C_sub[i].Gradients.Rad_Flux_Grad[kf][d][d2];}
        }
#endif
    }
#ifdef RT_INFRARED
    loc.Radiation_Temperature = C_sub[i].Radiation_Temperature;
#endif
}

/* Compute exact native per-cell RT timestep using timestep_radiation_courant() */
KOKKOS_INLINE_FUNCTION
double rt_cell_native_dt(int i, struct particle_data *P_sub, struct gas_cell_data *C_sub)
{
    const double L_p = rt_fmax(1.0e-30, (double)P_sub[i].Get_Particle_Size());
    double dt_r = timestep_radiation_courant(i, L_p, P_sub, C_sub);
#if (defined(RT_OTVET) || defined(RT_FLUXLIMITEDDIFFUSION)) && defined(RT_COMPGRAD_EDDINGTON_TENSOR) && !defined(RT_EVOLVE_FLUX)
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
        const double kappa_d = rt_diffusion_coefficient(i, kf, C_sub);
        const double dt_diff = 0.25 * (L_p * All.cf_atime) * (L_p * All.cf_atime) / (MIN_REAL_NUMBER + kappa_d);
        if(dt_diff > 0.0 && dt_diff < dt_r) {dt_r = dt_diff;}
    }
#endif
    return (isfinite(dt_r) && dt_r > 0.0) ? dt_r : 1.0e-12;
}

/* Maximum directed CSR edges materialized before falling back to native subcycling. */
static constexpr size_t RT_IMP_MAX_CSR_EDGES = 16u * 1024u * 1024u;

/* Build full periodic-aware symmetric CSR neighbor list via 3D spatial hash on host (~0.3 ms for 4k cells). */
RT_IMP_NOINLINE
static bool rt_build_csr_graph(const struct particle_data *P_sub, int n_core, int n_tot,
                               RtImpCsrGraph &g)
{
    g.n_core = n_core;
    g.n_tot  = n_tot;
    g.row_ptr.assign((size_t)(n_tot + 1), 0);
    g.col_idx.clear();
    const int n_ghost = std::max(0, n_tot - n_core);
    g.ghost_row_ptr.assign((size_t)(n_ghost + 1), 0);
    g.ghost_edge_idx.clear();
    if(n_core <= 0 || n_tot <= 0) {return true;}

    const double x0 = (double)P_sub[0].Pos[0], y0 = (double)P_sub[0].Pos[1], z0 = (double)P_sub[0].Pos[2];
    double mn[3] = {0.0, 0.0, 0.0}, mx[3] = {0.0, 0.0, 0.0};
    double h_max = 0.0;
    std::vector<double> rx((size_t)n_tot), ry((size_t)n_tot), rz((size_t)n_tot), rh((size_t)n_tot);
    for(int i = 0; i < n_tot; i++) {
        double dx = (double)P_sub[i].Pos[0] - x0;
        double dy = (double)P_sub[i].Pos[1] - y0;
        double dz = (double)P_sub[i].Pos[2] - z0;
        rt_wrap_delta(dx, dy, dz);
        rx[(size_t)i] = dx; ry[(size_t)i] = dy; rz[(size_t)i] = dz;
        const double hi = std::max(1.0e-30, (double)P_sub[i].KernelRadius);
        rh[(size_t)i] = hi;
        if(hi > h_max) {h_max = hi;}
        if(i == 0 || dx < mn[0]) {mn[0] = dx;}
        if(i == 0 || dy < mn[1]) {mn[1] = dy;}
        if(i == 0 || dz < mn[2]) {mn[2] = dz;}
        if(i == 0 || dx > mx[0]) {mx[0] = dx;}
        if(i == 0 || dy > mx[1]) {mx[1] = dy;}
        if(i == 0 || dz > mx[2]) {mx[2] = dz;}
    }

    const double span = std::max({mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2], h_max, 1.0e-12});
    const double cell_w = std::max(h_max, span / 32.0);
    double orig[3] = {mn[0], mn[1], mn[2]};
    double cw[3]   = {cell_w, cell_w, cell_w};
    int n_dim[3]   = {
        std::max(1, std::min(64, (int)std::ceil((mx[0] - mn[0]) / cell_w) + 1)),
        std::max(1, std::min(64, (int)std::ceil((mx[1] - mn[1]) / cell_w) + 1)),
        std::max(1, std::min(64, (int)std::ceil((mx[2] - mn[2]) / cell_w) + 1))
    };
    bool per[3] = {false, false, false};
#ifdef BOX_PERIODIC
    const double bsz[3] = {(double)boxSize_X, (double)boxSize_Y, (double)boxSize_Z};
    for(int d = 0; d < NUMDIMS; d++) {
        if(bsz[d] > 0.0 && (mx[d] - mn[d] + 2.0 * h_max >= bsz[d])) {
            per[d]   = true;
            orig[d]  = -0.5 * bsz[d];
            n_dim[d] = std::max(1, std::min(64, (int)std::floor(bsz[d] / cell_w)));
            cw[d]    = bsz[d] / (double)n_dim[d]; /* guaranteed >= cell_w >= h_max */
        }
    }
#endif
    const int nx = n_dim[0], ny = n_dim[1], nz = n_dim[2];
    const int ngrid = nx * ny * nz;

    std::vector<int> head((size_t)ngrid, -1);
    std::vector<int> next((size_t)n_tot, -1);
    std::vector<int> cix((size_t)n_tot), ciy((size_t)n_tot), ciz((size_t)n_tot);
    for(int i = 0; i < n_tot; i++) {
        int ix = std::max(0, std::min(nx - 1, (int)std::floor((rx[(size_t)i] - orig[0]) / cw[0])));
        int iy = std::max(0, std::min(ny - 1, (int)std::floor((ry[(size_t)i] - orig[1]) / cw[1])));
        int iz = std::max(0, std::min(nz - 1, (int)std::floor((rz[(size_t)i] - orig[2]) / cw[2])));
        cix[(size_t)i] = ix; ciy[(size_t)i] = iy; ciz[(size_t)i] = iz;
        const int b = (ix * ny + iy) * nz + iz;
        next[(size_t)i] = head[(size_t)b];
        head[(size_t)b] = i;
    }

    auto fill_axis_buckets = [](int c, int n, bool periodic, int out_b[3]) -> int {
        if(n <= 1) {out_b[0] = 0; return 1;}
        if(periodic && n == 2) {out_b[0] = 0; out_b[1] = 1; return 2;}
        int cnt = 0;
        for(int d = -1; d <= 1; d++) {
            int b = c + d;
            if(periodic) {
                if(b < 0) {b += n;}
                else if(b >= n) {b -= n;}
            } else {
                if(b < 0 || b >= n) {continue;}
            }
            out_b[cnt++] = b;
        }
        return cnt;
    };

    std::vector<std::vector<int>> adj((size_t)n_tot);
    std::atomic<size_t> edge_count{0};
    std::atomic<int> edge_overflow{0};
    rt_host_par_for(n_core, [&](int i) {
        if(edge_overflow.load(std::memory_order_relaxed)) {return;}
        auto &row = adj[(size_t)i];
        row.reserve(48);
        int bx[3], by[3], bz[3];
        const int nbx = fill_axis_buckets(cix[(size_t)i], nx, per[0], bx);
        const int nby = fill_axis_buckets(ciy[(size_t)i], ny, per[1], by);
        const int nbz = fill_axis_buckets(ciz[(size_t)i], nz, per[2], bz);
        const double xi = rx[(size_t)i], yi = ry[(size_t)i], zi = rz[(size_t)i], hi = rh[(size_t)i];
        for(int aix = 0; aix < nbx; aix++) {
            const int ix = bx[aix];
            for(int aiy = 0; aiy < nby; aiy++) {
                const int iy = by[aiy];
                for(int aiz = 0; aiz < nbz; aiz++) {
                    const int iz = bz[aiz];
                    for(int j = head[(size_t)((ix * ny + iy) * nz + iz)]; j >= 0; j = next[(size_t)j]) {
                        if(j == i) {continue;}
                        double dx = rx[(size_t)j] - xi;
                        double dy = ry[(size_t)j] - yi;
                        double dz = rz[(size_t)j] - zi;
                        rt_wrap_delta(dx, dy, dz);
                        const double r2 = dx*dx + dy*dy + dz*dz;
                        const double h_ij = (hi > rh[(size_t)j]) ? hi : rh[(size_t)j];
                        if(r2 > 0.0 && r2 <= h_ij * h_ij) {row.push_back(j);}
                    }
                }
            }
        }
        const size_t tot_now = edge_count.fetch_add(row.size(), std::memory_order_relaxed) + row.size();
        if(tot_now > RT_IMP_MAX_CSR_EDGES) {
            edge_overflow.store(1, std::memory_order_relaxed);
            row.clear();
            return;
        }
        std::sort(row.begin(), row.end());
    });

    if(edge_overflow.load(std::memory_order_relaxed)) {
        g.row_ptr.assign((size_t)(n_tot + 1), 0);
        g.col_idx.clear();
        g.ghost_row_ptr.assign((size_t)(n_ghost + 1), 0);
        g.ghost_edge_idx.clear();
        return false;
    }

    size_t nnz = 0;
    for(int i = 0; i < n_tot; i++) {
        g.row_ptr[(size_t)i] = (int)nnz;
        nnz += adj[(size_t)i].size();
    }
    if(nnz > RT_IMP_MAX_CSR_EDGES) {return false;}
    g.row_ptr[(size_t)n_tot] = (int)nnz;
    g.col_idx.resize(nnz);
    for(int i = 0; i < n_tot; i++) {
        if(!adj[(size_t)i].empty()) {
            std::copy(adj[(size_t)i].begin(), adj[(size_t)i].end(),
                      g.col_idx.begin() + g.row_ptr[(size_t)i]);
        }
    }
    /* Build compact O(nnz) reverse ghost -> core-edge CSR (eliminates O(n_ghost * nnz) scans) */
    if(n_ghost > 0 && nnz > 0) {
        std::vector<int> gcnt((size_t)n_ghost, 0);
        for(int i = 0; i < n_core; i++) {
            for(int p = g.row_ptr[(size_t)i]; p < g.row_ptr[(size_t)(i + 1)]; p++) {
                const int j = g.col_idx[(size_t)p];
                if(j >= n_core && j < n_tot) {gcnt[(size_t)(j - n_core)]++;}
            }
        }
        int goff = 0;
        for(int gj = 0; gj < n_ghost; gj++) {
            g.ghost_row_ptr[(size_t)gj] = goff;
            goff += gcnt[(size_t)gj];
        }
        g.ghost_row_ptr[(size_t)n_ghost] = goff;
        g.ghost_edge_idx.resize((size_t)goff);
        std::vector<int> gcur = g.ghost_row_ptr;
        for(int i = 0; i < n_core; i++) {
            for(int p = g.row_ptr[(size_t)i]; p < g.row_ptr[(size_t)(i + 1)]; p++) {
                const int j = g.col_idx[(size_t)p];
                if(j >= n_core && j < n_tot) {
                    const int gj = j - n_core;
                    g.ghost_edge_idx[(size_t)(gcur[(size_t)gj]++)] = p;
                }
            }
        }
    }
    return true;
}

/* ============================================================================
 * Device-Resident Kokkos Kernels (CUDA / HIP / OpenMP-CPU)
 * ============================================================================ */

RT_IMP_NOINLINE
static void rt_recompute_compact_density_nvt_dev(struct particle_data *d_P,
                                                 struct gas_cell_data *d_C,
                                                 int n_core,
                                                 const int *d_row_ptr,
                                                 const int *d_col_idx)
{
    if(n_core <= 0) {return;}
    Kokkos::parallel_for("rt_imp_density_nvt", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
        KOKKOS_LAMBDA(const int i) {
            const double hi = rt_fmax(1.0e-30, (double)d_P[i].KernelRadius);
            double hinv = 0.0, hinv3 = 0.0, hinv4 = 0.0;
            kernel_hinv(hi, &hinv, &hinv3, &hinv4);
            double wk0 = 0.0, dwk0 = 0.0;
            kernel_main(0.0, hinv3, hinv4, &wk0, &dwk0, 0);
            double rho = (double)d_P[i].Mass * wk0;
            double ngb_sum = wk0;
            double drkern_sum = -((double)NUMDIMS) * hinv * wk0;
            double E[3][3] = {{0.0}};
            for(int p = d_row_ptr[i]; p < d_row_ptr[i + 1]; p++) {
                const int j = d_col_idx[p];
                double dx = (double)d_P[i].Pos[0] - (double)d_P[j].Pos[0];
                double dy = (double)d_P[i].Pos[1] - (double)d_P[j].Pos[1];
                double dz = (double)d_P[i].Pos[2] - (double)d_P[j].Pos[2];
                rt_wrap_delta(dx, dy, dz);
                const double r = sqrt(dx*dx + dy*dy + dz*dz);
                const double u = r * hinv;
                if(u < 1.0) {
                    double wk = 0.0, dwk = 0.0;
                    kernel_main(u, hinv3, hinv4, &wk, &dwk, 0);
                    rho += (double)d_P[j].Mass * wk;
                    ngb_sum += wk;
                    drkern_sum += -((double)NUMDIMS * hinv * wk + u * dwk);
                    const double d[3] = {dx, dy, dz};
                    for(int a = 0; a < 3; a++) {
                        for(int b = 0; b < 3; b++) {E[a][b] += wk * d[a] * d[b];}
                    }
                }
            }
            if(isfinite(rho) && rho > 1.0e-30) {d_C[i].Density = (MyFloat)rho;}
            double drk_eff = (ngb_sum > 0.0) ? (drkern_sum * hi / ((double)NUMDIMS * ngb_sum)) : 0.0;
            drk_eff = (drk_eff > -0.9) ? (1.0 / (1.0 + drk_eff)) : 1.0;
            d_P[i].DrkernNgbFactor = (MyFloat)drk_eff;

            const double dim_norm = rt_fmax(1.0e-30, pow(hi, (double)(2 - NUMDIMS)));
            double NV_loc[3][3] = {{0.0}};
            for(int a = 0; a < 3; a++) {
                for(int b = 0; b < 3; b++) {NV_loc[a][b] = E[a][b] / dim_norm;}
            }
            const double cnum_thresh = 10.0 * (double)CONDITION_NUMBER_DANGER;
            const double tr_init = NV_loc[0][0] + NV_loc[1][1] + NV_loc[2][2];
            double cond_add = 1.05 * (tr_init / (double)NUMDIMS) / cnum_thresh;
            double Tinv[3][3] = {{0.0}};
            double cnum = cnum_thresh;
            bool conditioned = false;
            for(int it = 0; it < 200; it++) {
                cnum = matrix_invert_ndims(NV_loc, Tinv);
                if(isfinite(cnum) && cnum < cnum_thresh) {conditioned = true; break;}
                if(!(cond_add > 0.0) || !isfinite(cond_add)) {break;}
                for(int a = 0; a < NUMDIMS; a++) {NV_loc[a][a] += cond_add;}
                cond_add *= 1.2;
            }
            if(!conditioned) {
                cnum = matrix_invert_ndims(NV_loc, Tinv);
                if(isfinite(cnum) && cnum < cnum_thresh) {conditioned = true;}
            }
            if(conditioned) {
                d_C[i].NV_T[0][0] = (MyFloat)(Tinv[0][0] / dim_norm);
                d_C[i].NV_T[0][1] = (MyFloat)(Tinv[0][1] / dim_norm);
                d_C[i].NV_T[0][2] = (MyFloat)(Tinv[0][2] / dim_norm);
                d_C[i].NV_T[1][1] = (MyFloat)(Tinv[1][1] / dim_norm);
                d_C[i].NV_T[1][2] = (MyFloat)(Tinv[1][2] / dim_norm);
                d_C[i].NV_T[2][2] = (MyFloat)(Tinv[2][2] / dim_norm);
                d_C[i].ConditionNumber = (MyFloat)cnum;
            } else {
                d_C[i].NV_T = {};
                d_C[i].ConditionNumber = (MyFloat)cnum_thresh;
            }
        });
}

RT_IMP_NOINLINE
static void rt_refresh_compact_gradients_dev(const struct particle_data *d_P,
                                             struct gas_cell_data *d_C,
                                             int n_core,
                                             const int *d_row_ptr,
                                             const int *d_col_idx,
                                             const uint8_t *d_act)
{
    if(n_core <= 0) {return;}
    Kokkos::parallel_for("rt_imp_gradients", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
        KOKKOS_LAMBDA(const int i) {
            if(d_act && !d_act[i]) {return;}
            if(!(d_P[i].Mass > 0.0) || !(d_C[i].Density > 0.0)) {return;}
            const double V_i_inv = (double)d_C[i].Density / (double)d_P[i].Mass;
            const double hi = rt_fmax(1.0e-30, (double)d_P[i].KernelRadius);
            const double psize = rt_fmax(1.0e-30, (double)d_P[i].Get_Particle_Size());
            const double cnum_i = (double)d_C[i].ConditionNumber;
            const int sph_grad = SHOULD_I_USE_SPH_GRADIENTS(cnum_i);
            const double drk_i = (double)d_P[i].DrkernNgbFactor;
            double hinv = 0.0, hinv3 = 0.0, hinv4 = 0.0;
            kernel_hinv(hi, &hinv, &hinv3, &hinv4);

            RtImpGradPass pass = {};
            double dr_max = 0.0;

            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                const double ei = (double)d_C[i].Rad_E_gamma_Pred[kf] * V_i_inv;
                Vec3<double> dE_sum = {};
#ifdef RT_COMPGRAD_ET_IN_NGB_LOOP
                Vec3<double> divET_sum = {};
#endif
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
                Vec3<double> dF_sum[3] = {};
                double fi_c[3] = {
                    (double)d_C[i].Rad_Flux_Pred[kf][0] * V_i_inv,
                    (double)d_C[i].Rad_Flux_Pred[kf][1] * V_i_inv,
                    (double)d_C[i].Rad_Flux_Pred[kf][2] * V_i_inv
                };
#endif
                for(int p = d_row_ptr[i]; p < d_row_ptr[i + 1]; p++) {
                    const int j = d_col_idx[p];
                    if(!(d_P[j].Mass > 0.0) || !(d_C[j].Density > 0.0)) {continue;}
                    double dx = (double)d_P[j].Pos[0] - (double)d_P[i].Pos[0];
                    double dy = (double)d_P[j].Pos[1] - (double)d_P[i].Pos[1];
                    double dz = (double)d_P[j].Pos[2] - (double)d_P[i].Pos[2];
                    rt_wrap_delta(dx, dy, dz);
                    const double r = sqrt(dx*dx + dy*dy + dz*dz);
                    const double u = r * hinv;
                    if(u >= 1.0) {continue;}
                    if(r > dr_max) {dr_max = r;}
                    double wk = 0.0, dwk = 0.0;
                    kernel_main(u, hinv3, hinv4, &wk, &dwk, 0);
                    const double wk_g = (sph_grad && r > 0.0) ? (-dwk / r * (double)d_P[j].Mass) : wk;
                    const double V_j_inv = (double)d_C[j].Density / (double)d_P[j].Mass;
                    const double ej = (double)d_C[j].Rad_E_gamma_Pred[kf] * V_j_inv;
                    const double dE = ej - ei;
                    MINMAX_CHECK(dE, pass.Minima.Rad_E_gamma[kf], pass.Maxima.Rad_E_gamma[kf]);
                    const Vec3<double> dp_vec = rt_make_vec3(dx, dy, dz);
                    dE_sum += (wk_g * dE) * dp_vec;
#ifdef RT_COMPGRAD_ET_IN_NGB_LOOP
                    const Vec3<double> w_grad = d_C[i].NV_T.matvec(wk_g * dp_vec);
                    double dnET[6];
                    for(int q = 0; q < 6; q++) {
                        dnET[q] = ej * (double)d_C[j].ET[kf].data[q] - ei * (double)d_C[i].ET[kf].data[q];
                    }
                    divET_sum[0] += w_grad[0] * dnET[0] + w_grad[1] * dnET[3] + w_grad[2] * dnET[5];
                    divET_sum[1] += w_grad[0] * dnET[3] + w_grad[1] * dnET[1] + w_grad[2] * dnET[4];
                    divET_sum[2] += w_grad[0] * dnET[5] + w_grad[1] * dnET[4] + w_grad[2] * dnET[2];
#endif
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
                    for(int d = 0; d < 3; d++) {
                        const double dF = (double)d_C[j].Rad_Flux_Pred[kf][d] * V_j_inv - fi_c[d];
                        MINMAX_CHECK(dF, pass.Minima.Rad_Flux[kf][d], pass.Maxima.Rad_Flux[kf][d]);
                        dF_sum[d] += (wk_g * dF) * dp_vec;
                    }
#endif
                }
                pass.Gradients_Rad_E_gamma[kf] = rt_make_vec3<MyDouble>((MyDouble)dE_sum[0], (MyDouble)dE_sum[1], (MyDouble)dE_sum[2]);
                construct_gradient_impl(pass.Gradients_Rad_E_gamma[kf], cnum_i, (double)d_C[i].Density, drk_i, d_C[i].NV_T);
#ifdef RT_COMPGRAD_ET_IN_NGB_LOOP
                for(int d = 0; d < 3; d++) {d_C[i].Gradients.Rad_E_gamma_ET[kf][d] = (MyFloat)divET_sum[d];}
#endif
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
                for(int d = 0; d < 3; d++) {
                    MyFloat gF[3] = {(MyFloat)dF_sum[d][0], (MyFloat)dF_sum[d][1], (MyFloat)dF_sum[d][2]};
                    construct_gradient_3_impl(gF, cnum_i, (double)d_C[i].Density, drk_i, d_C[i].NV_T);
                    for(int k3 = 0; k3 < 3; k3++) {d_C[i].Gradients.Rad_Flux_Grad[kf][d][k3] = gF[k3];}
                }
#endif
            }

            const struct gradient_slope_limiter_settings lim =
                gradient_slope_limiter_settings_for_vals(hi, (double)d_C[i].ConditionNumber, dr_max);
#if defined(RT_EVOLVE_FLUX)
            const auto &rad_flux_ref = d_C[i].Rad_Flux_Pred;
#else
            Vec3<MyFloat> rad_flux_ref[N_RT_FREQ_BINS] = {};
#endif
#ifdef RT_FLUXLIMITER
            auto &flux_lim_ref = d_C[i].Rad_Flux_Limiter;
#else
            MyFloat flux_lim_ref[N_RT_FREQ_BINS] = {};
#endif
            gradient_transport_finalize_rt_impl(
                d_C[i].Gradients, pass, lim,
                (double)d_P[i].Mass, (double)d_C[i].Density, psize,
                d_C[i].Rad_E_gamma_Pred, rad_flux_ref, d_C[i].ET, d_C[i].Rad_Kappa, flux_lim_ref);
        });
}

RT_IMP_NOINLINE
static void rt_recompute_source_kernel_sums_dev(const struct particle_data *d_P,
                                                const struct gas_cell_data *d_C,
                                                int n_core,
                                                RtImpSrcWire *d_srcs,
                                                int n_src)
{
    if(n_core <= 0 || n_src <= 0) {return;}
    Kokkos::parallel_for("rt_imp_src_hsum", Kokkos::RangePolicy<RtExecSpace>(0, n_src),
        KOKKOS_LAMBDA(const int s) {
            const double hs = rt_fmax(1.0e-30, d_srcs[s].h);
            const double hinv = 1.0 / hs;
            const double sx = d_srcs[s].pos[0], sy = d_srcs[s].pos[1], sz = d_srcs[s].pos[2];
            double sum_w = 0.0;
            for(int j = 0; j < n_core; j++) {
                if(d_P[j].Type != 0 || !(d_P[j].Mass > 0.0)) {continue;}
                double dx = sx - (double)d_P[j].Pos[0];
                double dy = sy - (double)d_P[j].Pos[1];
                double dz = sz - (double)d_P[j].Pos[2];
                rt_wrap_delta(dx, dy, dz);
                const double r2 = dx*dx + dy*dy + dz*dz;
                if(r2 >= hs * hs) {continue;}
#ifdef RT_SINK_ANGLEWEIGHT_PHOTON_INJECTION
                if(d_srcs[s].is_sink && All.TimeStep > 0) {
                    sum_w += sink_fb_angleweight_localcoupling_gpu(d_P[j], d_C[j], 0.0, sqrt(r2), hs);
                } else {
                    const double w = 1.0 - r2 * hinv * hinv;
                    if(w > 0.0) {sum_w += w;}
                }
#else
                (void)d_C;
                const double w = 1.0 - r2 * hinv * hinv;
                if(w > 0.0) {sum_w += w;}
#endif
            }
            if(sum_w > 0.0 && isfinite(sum_w)) {d_srcs[s].h_sum = sum_w;}
        });
}

RT_IMP_NOINLINE
static void rt_compute_cell_src_rates_dev(const struct particle_data *d_P,
                                          const struct gas_cell_data *d_C,
                                          int n_core,
                                          const RtImpSrcWire *d_srcs,
                                          int n_src,
                                          double *d_src_rates, /* [n_core * NB] */
                                          double *d_band_src)  /* [NB * n_core] */
{
    if(n_core <= 0) {return;}
    Kokkos::parallel_for("rt_imp_cell_src_rates", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
        KOKKOS_LAMBDA(const int j) {
            if(n_src <= 0) {
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    const double je = rt_fmax(0.0, (double)d_C[j].Rad_Je[kf]);
                    d_src_rates[(size_t)j * (size_t)N_RT_FREQ_BINS + (size_t)kf] = je;
                    if(d_band_src) {d_band_src[(size_t)kf * (size_t)n_core + (size_t)j] = je;}
                }
                return;
            }
            double rates[N_RT_FREQ_BINS];
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {rates[kf] = 0.0;}
            for(int s = 0; s < n_src; s++) {
                const double hs = d_srcs[s].h;
                const double hsum = d_srcs[s].h_sum;
                if(!(hsum > 0.0) || !(hs > 0.0)) {continue;}
                const double hinv = 1.0 / hs;
                double dx = d_srcs[s].pos[0] - (double)d_P[j].Pos[0];
                double dy = d_srcs[s].pos[1] - (double)d_P[j].Pos[1];
                double dz = d_srcs[s].pos[2] - (double)d_P[j].Pos[2];
                rt_wrap_delta(dx, dy, dz);
                const double r2 = dx*dx + dy*dy + dz*dz;
                if(r2 >= hs * hs) {continue;}
                double wk = 0.0;
#ifdef RT_SINK_ANGLEWEIGHT_PHOTON_INJECTION
                if(d_srcs[s].is_sink && All.TimeStep > 0) {
                    wk = sink_fb_angleweight_localcoupling_gpu(d_P[j], d_C[j], 0.0, sqrt(r2), hs) / hsum;
                } else {
                    wk = (1.0 - r2 * hinv * hinv) / hsum;
                }
#else
                (void)d_C;
                wk = (1.0 - r2 * hinv * hinv) / hsum;
#endif
                if(wk > 0.0) {
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {rates[kf] += wk * d_srcs[s].lum_rate[kf];}
                }
            }
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                d_src_rates[(size_t)j * (size_t)N_RT_FREQ_BINS + (size_t)kf] = rates[kf];
#if !defined(RT_INJECT_PHOTONS_DISCRETELY)
                if(d_band_src) {d_band_src[(size_t)kf * (size_t)n_core + (size_t)j] = rates[kf];}
#else
                if(d_band_src) {d_band_src[(size_t)kf * (size_t)n_core + (size_t)j] = 0.0;}
#endif
            }
        });
}

RT_IMP_NOINLINE
static void rt_apply_compact_source_injection_dev(struct particle_data *d_P,
                                                  struct gas_cell_data *d_C,
                                                  int n_core,
                                                  const RtImpSrcWire *d_srcs,
#ifdef RT_SOURCE_INJECTION
                                                  RtSrcLocalIn *d_src_locs,
#endif
                                                  int n_src,
                                                  double dt_sub,
                                                  const uint8_t *d_act,
                                                  const double *d_cdt,
                                                  double *d_dv_rad,
                                                  bool as_continuous_je = false,
                                                  double *d_band_src = nullptr)
{
#ifdef RT_SOURCE_INJECTION
    if(n_core <= 0 || !(dt_sub > 0.0)) {return;}
    if(n_src <= 0) {
        if(d_band_src) {
            Kokkos::parallel_for("rt_imp_src_restore_je", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
                KOKKOS_LAMBDA(const int j) {
                    if(d_act && !d_act[j]) {return;}
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        d_C[j].Rad_Je[kf] = (MyFloat)d_band_src[(size_t)kf * (size_t)n_core + (size_t)j];
                    }
                });
        } else if(as_continuous_je) {
            Kokkos::parallel_for("rt_imp_src_zero_je", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
                KOKKOS_LAMBDA(const int j) {
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        d_C[j].Rad_Je[kf] = 0;
                    }
                });
        }
        return;
    }
    Kokkos::parallel_for("rt_imp_src_pack", Kokkos::RangePolicy<RtExecSpace>(0, n_src),
        KOKKOS_LAMBDA(const int s) {
            RtSrcLocalIn loc = {};
            loc.Pos = rt_make_vec3<MyDouble>((MyDouble)d_srcs[s].pos[0],
                                             (MyDouble)d_srcs[s].pos[1],
                                             (MyDouble)d_srcs[s].pos[2]);
            loc.KernelRadius = (MyFloat)d_srcs[s].h;
            loc.KernelSum_Around_RT_Source = (MyFloat)d_srcs[s].h_sum;
            for(int k = 0; k < N_RT_FREQ_BINS; k++) {loc.Luminosity[k] = (MyFloat)d_srcs[s].lum_rate[k];}
#ifdef RT_EVOLVE_FLUX
            loc.Vel = rt_make_vec3<MyFloat>((MyFloat)d_srcs[s].vel[0],
                                            (MyFloat)d_srcs[s].vel[1],
                                            (MyFloat)d_srcs[s].vel[2]);
#endif
#ifdef RT_SINK_ANGLEWEIGHT_PHOTON_INJECTION
            loc.Is_Sink = d_srcs[s].is_sink;
#endif
#if defined(RT_REPROCESS_INJECTED_PHOTONS) && defined(RT_CHEM_PHOTOION)
            loc.Dt      = dt_sub;
            loc.Density = d_srcs[s].density;
#endif
            d_src_locs[s] = loc;
        });

    Kokkos::parallel_for("rt_imp_src_inject", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
        KOKKOS_LAMBDA(const int j) {
            if(d_act && !d_act[j]) {return;}
            if(d_P[j].Type != 0 || !(d_P[j].Mass > 0.0)) {return;}
            const double dt_j = d_cdt ? d_cdt[j] : dt_sub;
            if(!(dt_j > 0.0)) {return;}
            const double vx0 = (double)d_P[j].Vel[0];
            const double vy0 = (double)d_P[j].Vel[1];
            const double vz0 = (double)d_P[j].Vel[2];
#ifdef RT_INJECT_PHOTONS_DISCRETELY
            double e_pre_src[N_RT_FREQ_BINS];
            for(int k = 0; k < N_RT_FREQ_BINS; k++) {e_pre_src[k] = (double)d_C[j].Rad_E_gamma[k];}
#ifdef RT_EVOLVE_FLUX
            double f_pre_src[N_RT_FREQ_BINS][3];
            for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                f_pre_src[k][0] = (double)d_C[j].Rad_Flux[k][0];
                f_pre_src[k][1] = (double)d_C[j].Rad_Flux[k][1];
                f_pre_src[k][2] = (double)d_C[j].Rad_Flux[k][2];
            }
#endif
#endif
            for(int k = 0; k < N_RT_FREQ_BINS; k++) {d_C[j].Rad_Je[k] = 0;}
            for(int s = 0; s < n_src; s++) {
                RtSrcLocalIn loc = d_src_locs[s];
                if(!(loc.KernelSum_Around_RT_Source > 0.0) || !(loc.KernelRadius > 0.0)) {continue;}
                double dx = (double)loc.Pos[0] - (double)d_P[j].Pos[0];
                double dy = (double)loc.Pos[1] - (double)d_P[j].Pos[1];
                double dz = (double)loc.Pos[2] - (double)d_P[j].Pos[2];
                rt_wrap_delta(dx, dy, dz);
                const double r2 = dx*dx + dy*dy + dz*dz;
                if(r2 >= (double)loc.KernelRadius * (double)loc.KernelRadius || r2 <= 0.0) {continue;}
#ifdef RT_INJECT_PHOTONS_DISCRETELY
                for(int k = 0; k < N_RT_FREQ_BINS; k++) {loc.Luminosity[k] = (MyFloat)(d_srcs[s].lum_rate[k] * dt_j);}
#endif
#if defined(RT_REPROCESS_INJECTED_PHOTONS) && defined(RT_CHEM_PHOTOION)
                loc.Dt = dt_j;
#endif
                const Vec3<double> dp = rt_make_vec3(dx, dy, dz);
                (void)rt_source_injection_pair_body(loc, d_P[j], d_C[j], r2, dp);
            }
            if(d_dv_rad) {
                d_dv_rad[j * 3 + 0] += (double)d_P[j].Vel[0] - vx0;
                d_dv_rad[j * 3 + 1] += (double)d_P[j].Vel[1] - vy0;
                d_dv_rad[j * 3 + 2] += (double)d_P[j].Vel[2] - vz0;
            }
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                if(as_continuous_je) {
#ifdef RT_INJECT_PHOTONS_DISCRETELY
                    /* Route positive post-reprocessing discrete deposit into continuous Rad_Je rate
                     * so coarse macro-steps (alpha*dt_m >= 1) integrate dE/dt = (Rad_Je + Dt_E) - alpha*E
                     * analytically inside rt_update_driftkick instead of decaying a t=0 delta dump.
                     * Attenuate injected discrete Rad_Flux consistently by steady-state sf(tau_eq),
                     * and preserve negative dE_inj deltas intact rather than dropping them. */
                    const double dE_inj = (double)d_C[j].Rad_E_gamma[kf] - e_pre_src[kf];
                    if(dE_inj > 0.0) {
                        const double je_rate = dE_inj / dt_j;
                        d_C[j].Rad_E_gamma[kf] = (MyFloat)e_pre_src[kf];
                        d_C[j].Rad_Je[kf]      = (MyFloat)je_rate;
                        if(d_band_src) {d_band_src[(size_t)kf * (size_t)n_core + (size_t)j] = je_rate;}
#ifdef RT_EVOLVE_FLUX
                        const double rho_j = rt_fmax(1.0e-30, (double)d_C[j].Density * All.cf_a3inv);
                        const double tau_f = dt_j * rt_fmax(0.0, (double)d_C[j].Rad_Kappa[kf]) * rho_j * C_LIGHT_CODE_REDUCED;
                        const double sf_f  = (tau_f < 1.0e-5) ? (1.0 - 0.5 * tau_f)
                                           : ((tau_f > 50.0) ? (1.0 / tau_f) : ((1.0 - exp(-tau_f)) / tau_f));
                        for(int d = 0; d < 3; d++) {
                            const double dF = (double)d_C[j].Rad_Flux[kf][d] - f_pre_src[kf][d];
                            d_C[j].Rad_Flux[kf][d] = (MyFloat)(f_pre_src[kf][d] + sf_f * dF);
                        }
#endif
                    } else {
                        d_C[j].Rad_Je[kf] = 0;
                        if(d_band_src) {d_band_src[(size_t)kf * (size_t)n_core + (size_t)j] = 0.0;}
                    }
#else
                    if(d_band_src) {d_band_src[(size_t)kf * (size_t)n_core + (size_t)j] = (double)d_C[j].Rad_Je[kf];}
#endif
                }
                d_C[j].Rad_E_gamma_Pred[kf] = d_C[j].Rad_E_gamma[kf];
#ifdef RT_EVOLVE_FLUX
                d_C[j].Rad_Flux_Pred[kf]    = d_C[j].Rad_Flux[kf];
#endif
            }
        });
#else
    (void)d_P; (void)d_C; (void)n_core; (void)d_srcs; (void)n_src; (void)dt_sub; (void)d_act; (void)d_cdt; (void)d_dv_rad; (void)as_continuous_je; (void)d_band_src;
#endif
}

/* Native kick + SSOT e_bar capture + Eddington + kappa refresh on device */
RT_IMP_NOINLINE
static void rt_apply_compact_kick_and_refresh_dev(struct particle_data *d_P,
                                                  struct gas_cell_data *d_C,
                                                  int n_core,
                                                  const uint8_t *d_act,
                                                  const double *d_cdt,
                                                  bool refresh_all_kappas,
                                                  double *d_dv_rad,
                                                  double *d_e_bar,      /* [n_core * NB], nullable */
                                                  double *d_cell_floor, /* [n_core * NB], nullable */
                                                  double *floor_added_band,
                                                  bool apply_rad_pressure = true)
{
    if(n_core <= 0) {return;}
    const bool do_floor = (d_cell_floor != nullptr && floor_added_band != nullptr);
    Kokkos::parallel_for("rt_imp_kick_refresh", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
        KOKKOS_LAMBDA(const int i) {
            if(do_floor) {
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {d_cell_floor[i * N_RT_FREQ_BINS + kf] = 0.0;}
            }
            if(d_act && !d_act[i]) {return;}
            if(d_P[i].Type != 0 || !(d_P[i].Mass > 0.0)) {return;}
            const double dt_i = d_cdt[i];
            if(!(dt_i > 0.0)) {return;}

            if(apply_rad_pressure) {
                const Vec3<MyDouble> a_before = d_C[i].HydroAccel;
                d_C[i].DtInternalEnergy = 0;
                rt_apply_radpressure_work_cell(i, dt_i, d_P, d_C);
                const double du_rw = (double)d_C[i].DtInternalEnergy * dt_i;
                if(isfinite(du_rw) && du_rw != 0.0) {
                    const double u_rw = rt_fmax((double)All.MinEgySpec, (double)d_C[i].InternalEnergy + du_rw);
                    d_C[i].InternalEnergy     = (MyFloat)u_rw;
                    d_C[i].InternalEnergyPred = (MyFloat)u_rw;
                }
                d_C[i].DtInternalEnergy = 0;
                if(d_dv_rad) {
#ifdef RT_RAD_PRESSURE_OUTPUT
                    for(int d = 0; d < 3; d++) {d_dv_rad[i * 3 + d] += (double)d_C[i].Rad_Accel[d] * dt_i;}
#else
                    for(int d = 0; d < 3; d++) {d_dv_rad[i * 3 + d] += (double)(d_C[i].HydroAccel[d] - a_before[d]) * dt_i;}
#endif
                }
            }

            const Vec3<MyDouble> v_pre_dk = d_P[i].Vel;
            double eb_loc[N_RT_FREQ_BINS];
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {eb_loc[kf] = 0.0;}
#if defined(RT_INFRARED)
            if(!refresh_all_kappas) {
                d_C[i].Rad_Kappa[RT_FREQ_BIN_INFRARED] = (MyFloat)rt_update_driftkick_and_ir_kappa_ebar(
                    i, dt_i, d_P, d_C, d_e_bar ? eb_loc : NULL);
            } else {
                rt_update_driftkick_ebar(i, dt_i, d_P, d_C, d_e_bar ? eb_loc : NULL);
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {d_C[i].Rad_Kappa[kf] = (MyFloat)rt_kappa(i, kf, d_P, d_C);}
            }
#else
            rt_update_driftkick_ebar(i, dt_i, d_P, d_C, d_e_bar ? eb_loc : NULL);
            if(refresh_all_kappas) {
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {d_C[i].Rad_Kappa[kf] = (MyFloat)rt_kappa(i, kf, d_P, d_C);}
            }
#endif
            /* Capture mixed-frame mom_fac emission/absorption recoil written to d_P[i].Vel by
             * rt_update_driftkick_impl(), even when apply_rad_pressure == false or COOLING is off. */
            if(d_dv_rad) {
                for(int d = 0; d < 3; d++) {d_dv_rad[i * 3 + d] += (double)(d_P[i].Vel[d] - v_pre_dk[d]);}
            }
            rt_eddington_update_calculation(i, d_P, d_C);

            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                double e_val = (double)d_C[i].Rad_E_gamma[kf];
                if(!isfinite(e_val) || e_val < (double)MIN_REAL_NUMBER) {
                    const double add = (double)MIN_REAL_NUMBER - (isfinite(e_val) ? e_val : 0.0);
                    if(add > 0.0 && do_floor) {d_cell_floor[i * N_RT_FREQ_BINS + kf] = add;}
                    e_val = (double)MIN_REAL_NUMBER;
                    d_C[i].Rad_E_gamma[kf] = (MyFloat)e_val;
                }
                d_C[i].Rad_E_gamma_Pred[kf] = d_C[i].Rad_E_gamma[kf];
                d_C[i].Dt_Rad_E_gamma[kf]   = 0;
                d_C[i].Rad_Je[kf]           = 0;
                if(d_e_bar) {
                    d_e_bar[i * N_RT_FREQ_BINS + kf] = (isfinite(eb_loc[kf]) && eb_loc[kf] >= 0.0) ? eb_loc[kf] : e_val;
                }
#ifdef RT_EVOLVE_FLUX
                d_C[i].Rad_Flux_Pred[kf] = d_C[i].Rad_Flux[kf];
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                d_C[i].Dt_Rad_Flux[kf]   = {};
#endif
#endif
            }
#ifdef RT_INFRARED
            d_C[i].Dt_Rad_E_gamma_T_weighted_IR = 0;
#endif
        });

    if(do_floor) {
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
            double s_fl = 0.0;
            Kokkos::parallel_reduce("rt_imp_floor_sum", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
                KOKKOS_LAMBDA(const int i, double &ls) {
                    ls += d_cell_floor[i * N_RT_FREQ_BINS + kf];
                }, s_fl);
            floor_added_band[kf] += s_fl;
        }
    }
}

/* Kick-consistent absorption-coupled cooling & photoionization step on device:
 *   - For native-dt explicit substeps (use_ebar=false, explicit FCT): single native driftkick + cooling + kappa refresh.
 *   - For coarse macro-steps (use_ebar=true, implicit Schur-PCG): 2nd-order symmetric Strang split
 *       kick(dt/2, pre-kappa, capture e_bar) -> rt_chem + cooling(dt, e_bar, refresh all kappas)
 *       -> kick(dt/2, post-cooling kappa)
 *     which (1) delivers exact absorbed photon energy de_abs to photoionization, (2) updates Rad_Kappa[H0]
 *     mid-step across ionization fronts, and (3) attenuates newly emitted cooling/Ly-alpha NUV photons
 *     during the closing half-kick rather than leaving a full dt_m recombination dump at window endpoints. */
RT_IMP_NOINLINE
static bool rt_kick_and_coupled_cooling_step_dev(RtImpDevWs &ws,
                                                 int n_core,
                                                 double *floor_added_band,
                                                 bool use_ebar = true,
                                                 bool use_strang = true,
                                                 bool allow_nonfatal_probe = true,
                                                 bool apply_rad_pressure = true)
{
    if(n_core <= 0) {return true;}
    struct particle_data *d_P  = ws.d_P_sub;
    struct gas_cell_data *d_C  = ws.d_C_sub;
    const uint8_t *d_act       = ws.d_act;
    const double  *d_cdt       = ws.d_cdt;
    const double  *d_du_hydro  = ws.d_du_hydro;
    double        *d_dv_rad    = ws.d_dv_rad;
#ifdef COOLING
    double        *d_dv_pred   = ws.d_dv_pred;
    double        *d_v_pre     = ws.d_v_pre;
    double        *d_vpred_pre = ws.d_vpred_pre;
    int           *d_fail_flag = ws.d_kick_lim_hits;
#endif
    double        *d_e_bar     = ws.d_e_bar;
    double        *d_cell_floor= ws.d_cell_floor;

    if(use_strang) {
        double *d_cdt_half = ws.d_cdt_half;
        double *d_save_dte = ws.d_save_dte;
        double *d_save_je  = ws.d_save_je;
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
        double *d_save_dtf = ws.d_save_dtf;
#endif
#ifdef RT_INFRARED
        double *d_save_irtw = ws.d_save_irtw;
#endif
        Kokkos::parallel_for("rt_imp_strang_save", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
            KOKKOS_LAMBDA(const int i) {
                d_cdt_half[i] = 0.5 * d_cdt[i];
#ifdef RT_INFRARED
                d_save_irtw[i] = (double)d_C[i].Dt_Rad_E_gamma_T_weighted_IR;
#endif
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    d_save_dte[i * N_RT_FREQ_BINS + kf] = (double)d_C[i].Dt_Rad_E_gamma[kf];
                    d_save_je[i * N_RT_FREQ_BINS + kf]  = (double)d_C[i].Rad_Je[kf];
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                    for(int d = 0; d < 3; d++) {
                        d_save_dtf[(i * N_RT_FREQ_BINS + kf) * 3 + d] = (double)d_C[i].Dt_Rad_Flux[kf][d];
                    }
#endif
                }
            });
        rt_apply_compact_kick_and_refresh_dev(d_P, d_C, n_core, d_act, d_cdt_half, /*refresh_all_kappas=*/false,
                                              d_dv_rad, use_ebar ? d_e_bar : nullptr, d_cell_floor, floor_added_band, apply_rad_pressure);
    } else {
        rt_apply_compact_kick_and_refresh_dev(d_P, d_C, n_core, d_act, d_cdt, /*refresh_all_kappas=*/false,
                                              d_dv_rad, use_ebar ? d_e_bar : nullptr, d_cell_floor, floor_added_band, apply_rad_pressure);
    }
    if(use_ebar) {
        Kokkos::parallel_for("rt_imp_expose_ebar", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
            KOKKOS_LAMBDA(const int i) {
                if(d_act && !d_act[i]) {return;}
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
#ifdef RT_INFRARED
                    if(kf == RT_FREQ_BIN_INFRARED) {continue;}
#endif
                    const double eb = d_e_bar[i * N_RT_FREQ_BINS + kf];
                    if(isfinite(eb) && eb >= 0.0) {d_C[i].Rad_E_gamma_Pred[kf] = (MyFloat)eb;}
                }
            });
    }

#if defined(RT_CHEM_PHOTOION) && (!defined(COOLING) || (defined(COOL_GRACKLE) && !(COOL_GRACKLE_CHEMISTRY > 0)))
    if(!rt_chem_step_scratch_cells_dev(n_core, d_P, d_C, d_cdt)) {return false;}
#endif
#ifdef COOLING
    Kokkos::parallel_for("rt_imp_pre_cool", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
        KOKKOS_LAMBDA(const int i) {
            if(d_act && !d_act[i]) {return;}
            d_v_pre[i * 3 + 0]     = (double)d_P[i].Vel[0];
            d_v_pre[i * 3 + 1]     = (double)d_P[i].Vel[1];
            d_v_pre[i * 3 + 2]     = (double)d_P[i].Vel[2];
            d_vpred_pre[i * 3 + 0] = (double)d_C[i].VelPred[0];
            d_vpred_pre[i * 3 + 1] = (double)d_C[i].VelPred[1];
            d_vpred_pre[i * 3 + 2] = (double)d_C[i].VelPred[2];
            d_C[i].DtInternalEnergy = d_du_hydro ? (MyFloat)d_du_hydro[i] : (MyFloat)0;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            d_C[i].GravWorkTerm = {};
#endif
        });
    if(!rt_cooling_step_scratch_cells_dev(n_core, d_P, d_C, d_cdt, d_fail_flag, allow_nonfatal_probe)) {return false;}
    Kokkos::parallel_for("rt_imp_post_cool", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
        KOKKOS_LAMBDA(const int i) {
            if(d_act && !d_act[i]) {return;}
            if(d_dv_rad) {
                d_dv_rad[i * 3 + 0] += (double)d_P[i].Vel[0] - d_v_pre[i * 3 + 0];
                d_dv_rad[i * 3 + 1] += (double)d_P[i].Vel[1] - d_v_pre[i * 3 + 1];
                d_dv_rad[i * 3 + 2] += (double)d_P[i].Vel[2] - d_v_pre[i * 3 + 2];
            }
            if(d_dv_pred) {
                d_dv_pred[i * 3 + 0] += (double)d_C[i].VelPred[0] - d_vpred_pre[i * 3 + 0];
                d_dv_pred[i * 3 + 1] += (double)d_C[i].VelPred[1] - d_vpred_pre[i * 3 + 1];
                d_dv_pred[i * 3 + 2] += (double)d_C[i].VelPred[2] - d_vpred_pre[i * 3 + 2];
            }
            d_C[i].DtInternalEnergy = 0;
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                d_C[i].Rad_E_gamma_Pred[kf] = d_C[i].Rad_E_gamma[kf];
                d_C[i].Rad_Kappa[kf]        = (MyFloat)rt_kappa(i, kf, d_P, d_C);
            }
        });
#else
    Kokkos::parallel_for("rt_imp_post_nocool", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
        KOKKOS_LAMBDA(const int i) {
            if(d_act && !d_act[i]) {return;}
            if(d_du_hydro) {
                const double u_next = rt_fmax((double)All.MinEgySpec,
                                              (double)d_C[i].InternalEnergy + d_du_hydro[i] * d_cdt[i]);
                d_C[i].InternalEnergy     = (MyFloat)u_next;
                d_C[i].InternalEnergyPred = (MyFloat)u_next;
            }
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                d_C[i].Rad_E_gamma_Pred[kf] = d_C[i].Rad_E_gamma[kf];
                d_C[i].Rad_Kappa[kf]        = (MyFloat)rt_kappa(i, kf, d_P, d_C);
            }
        });
#endif

    if(use_strang) {
        const double *d_save_dte = ws.d_save_dte;
        const double *d_save_je  = ws.d_save_je;
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
        const double *d_save_dtf = ws.d_save_dtf;
#endif
#ifdef RT_INFRARED
        const double *d_save_irtw = ws.d_save_irtw;
#endif
        Kokkos::parallel_for("rt_imp_strang_rest", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
            KOKKOS_LAMBDA(const int i) {
#ifdef RT_INFRARED
                d_C[i].Dt_Rad_E_gamma_T_weighted_IR = (MyFloat)d_save_irtw[i];
#endif
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    d_C[i].Dt_Rad_E_gamma[kf] = (MyFloat)d_save_dte[i * N_RT_FREQ_BINS + kf];
                    d_C[i].Rad_Je[kf]         = (MyFloat)d_save_je[i * N_RT_FREQ_BINS + kf];
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                    for(int d = 0; d < 3; d++) {
                        d_C[i].Dt_Rad_Flux[kf][d] = (MyFloat)d_save_dtf[(i * N_RT_FREQ_BINS + kf) * 3 + d];
                    }
#endif
                }
            });
        /* Closing Strang half-kick using freshly updated post-cooling Rad_Kappa[kf] */
        rt_apply_compact_kick_and_refresh_dev(d_P, d_C, n_core, d_act, ws.d_cdt_half, /*refresh_all_kappas=*/false,
                                              d_dv_rad, nullptr, d_cell_floor, floor_added_band, apply_rad_pressure);
    }
    return true;
}

/* Precompute band-independent symmetric MFM face geometry on CSR edges (ONCE per geometry segment!) */
RT_IMP_NOINLINE
static void rt_precompute_csr_edge_geom_dev(const struct particle_data *d_P,
                                            const struct gas_cell_data *d_C,
                                            int n_core,
                                            const int *d_row_ptr,
                                            const int *d_col_idx,
                                            double *d_edge_A,
                                            double *d_edge_inv_r,
                                            double *d_edge_nx,
                                            double *d_edge_ny,
                                            double *d_edge_nz)
{
    if(n_core <= 0) {return;}
    Kokkos::parallel_for("rt_imp_edge_geom", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
        KOKKOS_LAMBDA(const int i) {
            RtImpPairLocal loc = {};
            rt_pack_pair_local(i, d_P, d_C, loc);
            const double V_i_c = rt_cell_comov_vol(i, d_P, d_C);
            const double L_i = rt_cell_vol_phys_size(V_i_c);
            const double hi = rt_fmax(1.0e-30, (double)d_P[i].KernelRadius);
            double hinv_i = 0.0, hinv3_i = 0.0, hinv4_i = 0.0;
            kernel_hinv(hi, &hinv_i, &hinv3_i, &hinv4_i);

            for(int p = d_row_ptr[i]; p < d_row_ptr[i + 1]; p++) {
                d_edge_A[p] = 0.0; d_edge_inv_r[p] = 0.0;
                d_edge_nx[p] = 0.0; d_edge_ny[p] = 0.0; d_edge_nz[p] = 0.0;
                const int j = d_col_idx[p];
                double dx = (double)d_P[i].Pos[0] - (double)d_P[j].Pos[0];
                double dy = (double)d_P[i].Pos[1] - (double)d_P[j].Pos[1];
                double dz = (double)d_P[i].Pos[2] - (double)d_P[j].Pos[2];
                rt_wrap_delta(dx, dy, dz);
                const double r2 = dx*dx + dy*dy + dz*dz;
                if(!(r2 > 0.0)) {continue;}
                const double r = sqrt(r2);
                const double rinv = 1.0 / r;
                struct kernel_hydra kern = {};
                kern.r = r; kern.dp = rt_make_vec3(dx, dy, dz);
                const double u_i = r * hinv_i;
                if(u_i < 1.0) {kernel_main(u_i, hinv3_i, hinv4_i, &kern.wk_i, &kern.dwk_i, 0);}
                const double hj = rt_fmax(1.0e-30, (double)d_P[j].KernelRadius);
                double hinv_j = 0.0, hinv3_j = 0.0, hinv4_j = 0.0;
                kernel_hinv(hj, &hinv_j, &hinv3_j, &hinv4_j);
                const double u_j = r * hinv_j;
                if(u_j < 1.0) {kernel_main(u_j, hinv3_j, hinv4_j, &kern.wk_j, &kern.dwk_j, 0);}
                if(kern.wk_i == 0.0 && kern.wk_j == 0.0) {continue;}

                const double V_j_c = rt_cell_comov_vol(j, d_P, d_C);
                Vec3<double> Face_Area_Vec = {};
                double Face_Area_Norm = 0.0, vc1 = 1.0, vc2 = 1.0;
                const double cnumcrit2 = ((double)CONDITION_NUMBER_DANGER) * ((double)CONDITION_NUMBER_DANGER)
                                       - (double)loc.ConditionNumber * (double)loc.ConditionNumber;
                compute_finitevol_faces(loc, d_C[j], kern, rinv, r2, V_i_c, V_j_c,
                                        L_i, rt_cell_vol_phys_size(V_j_c), cnumcrit2,
                                        Face_Area_Vec, Face_Area_Norm, vc1, vc2);
                if(!(Face_Area_Norm > 0.0) || !isfinite(Face_Area_Norm)) {continue;}
                d_edge_A[p]     = Face_Area_Norm;
                d_edge_inv_r[p] = 1.0 / (r * All.cf_atime);
                /* Unit vector pointing i -> j: (-dx, -dy, -dz) / r */
                d_edge_nx[p] = -dx * rinv;
                d_edge_ny[p] = -dy * rinv;
                d_edge_nz[p] = -dz * rinv;
            }
        });
}

/* Zero-atomic deterministic conservative per-edge flux-register pass on device (explicit multi-level FCT) */
RT_IMP_NOINLINE
static void rt_eval_compact_flux_register_step_dev(struct particle_data *d_P,
                                                   struct gas_cell_data *d_C,
                                                   int n_core, int n_tot,
                                                   const int *d_row_ptr,
                                                   const int *d_col_idx,
                                                   const int *d_stride,
                                                   int step, double dt_base,
                                                   double *d_reg_dE,
                                                   double *d_reg_dF,
                                                   double *d_reg_irT,
                                                   bool track_ghost_return,
                                                   double *d_ghost_dE,
                                                   RtImpDevWs &ws,
                                                   uint64_t *fct_hits_out = nullptr)
{
    const int n_ghost = n_tot - n_core;
    uint8_t *d_edge_act   = ws.d_edge_act;
    double  *d_edge_dE    = ws.d_edge_dE;
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    double  *d_edge_dF    = ws.d_edge_dF;
#endif
#ifdef RT_INFRARED
    double  *d_edge_irT    = ws.d_edge_irT;
    double  *d_edge_g_irtw = ws.d_edge_g_ir_tw;
    double  *d_ghost_irtw  = ws.d_ghost_ir_tw;
    double  *d_edge_g_irtm = ws.d_edge_g_ir_tmax;
    double  *d_ghost_irtm  = ws.d_ghost_ir_tmax;
#endif
    double  *d_cell_scale = ws.d_cell_scale;
    double  *d_ghost_scale= ws.d_ghost_scale;
    double  *d_edge_gdE   = ws.d_edge_ghost_dE;

    /* Pass 1: Canonical pair flux evaluation & deferred-only donor positivity scale */
    Kokkos::parallel_for("rt_imp_c2a_pass1", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
        KOKKOS_LAMBDA(const int i) {
            double out_sum[N_RT_FREQ_BINS];
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                out_sum[kf] = 0.0;
                d_cell_scale[i * N_RT_FREQ_BINS + kf] = 1.0;
            }
            const int p0 = d_row_ptr[i], p1 = d_row_ptr[i + 1];
            if(d_P[i].Type != 0 || !(d_P[i].Mass > 0.0) || !(d_C[i].Density > 0.0)) {
                for(int p = p0; p < p1; p++) {d_edge_act[p] = 0u;}
                return;
            }
            const int si = d_stride[i];
            for(int p = p0; p < p1; p++) {
                d_edge_act[p] = 0u;
                const int j = d_col_idx[p];
                if(d_P[j].Type != 0 || !(d_P[j].Mass > 0.0) || !(d_C[j].Density > 0.0)) {continue;}
                const int sj = (j < n_core) ? d_stride[j] : si;
                const int edge_s = (si < sj) ? si : sj;
                if((step % edge_s) != 0) {continue;}
                const double dt_edge = (double)edge_s * dt_base;

                const bool i_is_a = (j >= n_core) || (i < j);
                const int a = i_is_a ? i : j;
                const int b = i_is_a ? j : i;
                const double sgn = i_is_a ? 1.0 : -1.0;

                RtImpPairLocal loc = {};
                rt_pack_pair_local(a, d_P, d_C, loc);
                const double cnumcrit2 = ((double)CONDITION_NUMBER_DANGER) * ((double)CONDITION_NUMBER_DANGER)
                                       - (double)loc.ConditionNumber * (double)loc.ConditionNumber;
                RtImpPairOut out = {};

                const double V_a = rt_cell_comov_vol(a, d_P, d_C);
                const double Particle_Size_a = rt_cell_vol_phys_size(V_a);
                const double ha = rt_fmax(1.0e-30, (double)d_P[a].KernelRadius);
                double hinv_a = 0.0, hinv3_a = 0.0, hinv4_a = 0.0;
                kernel_hinv(ha, &hinv_a, &hinv3_a, &hinv4_a);
                double tau_c_a[N_RT_FREQ_BINS];
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    tau_c_a[kf] = Particle_Size_a * (double)d_C[a].Rad_Kappa[kf] * (double)d_C[a].Density * All.cf_a3inv;
                }

                double dx = (double)d_P[a].Pos[0] - (double)d_P[b].Pos[0];
                double dy = (double)d_P[a].Pos[1] - (double)d_P[b].Pos[1];
                double dz = (double)d_P[a].Pos[2] - (double)d_P[b].Pos[2];
                rt_wrap_delta(dx, dy, dz);
                const double r2 = dx*dx + dy*dy + dz*dz;
                if(!(r2 > 0.0)) {continue;}
                const double r = sqrt(r2);
                const double rinv = 1.0 / r;

                struct kernel_hydra kern = {};
                kern.r = r; kern.dp = rt_make_vec3(dx, dy, dz);
                const double u_a = r * hinv_a;
                if(u_a < 1.0) {kernel_main(u_a, hinv3_a, hinv4_a, &kern.wk_i, &kern.dwk_i, 0);}
                const double hb = rt_fmax(1.0e-30, (double)d_P[b].KernelRadius);
                double hinv_b = 0.0, hinv3_b = 0.0, hinv4_b = 0.0;
                kernel_hinv(hb, &hinv_b, &hinv3_b, &hinv4_b);
                const double u_b = r * hinv_b;
                if(u_b < 1.0) {kernel_main(u_b, hinv3_b, hinv4_b, &kern.wk_j, &kern.dwk_j, 0);}
                if(kern.wk_i == 0.0 && kern.wk_j == 0.0) {continue;}

                const double V_b = rt_cell_comov_vol(b, d_P, d_C);
                const double Particle_Size_b = rt_cell_vol_phys_size(V_b);
                Vec3<double> Face_Area_Vec = {};
                double Face_Area_Norm = 0.0, Va_corr = 1.0, Vb_corr = 1.0;
                compute_finitevol_faces(loc, d_C[b], kern, rinv, r2, V_a, V_b,
                                        Particle_Size_a, Particle_Size_b, cnumcrit2,
                                        Face_Area_Vec, Face_Area_Norm, Va_corr, Vb_corr);
                if(!(Face_Area_Norm > 0.0) || !isfinite(Face_Area_Norm)) {continue;}

                const Vec3<MyDouble> VelPred_b = rt_make_vec3<MyDouble>(d_C[b].VelPred[0], d_C[b].VelPred[1], d_C[b].VelPred[2]);
                const Vec3<MyDouble> ParticleVel_b = rt_make_vec3<MyDouble>(d_P[b].Vel[0], d_P[b].Vel[1], d_P[b].Vel[2]);
                const double dv_r = ((double)(loc.Vel[0] - VelPred_b[0]) * dx +
                                     (double)(loc.Vel[1] - VelPred_b[1]) * dy +
                                     (double)(loc.Vel[2] - VelPred_b[2]) * dz) * rinv / All.cf_atime;
                kern.vsig = 0.5 * fabs(dv_r);

                rt_diffusion_explicit_compute_pair_impl(
                    loc, b, d_P, d_C, VelPred_b, ParticleVel_b,
                    &kern, rinv, Face_Area_Vec, Face_Area_Norm,
                    V_a, V_b, Particle_Size_a, Particle_Size_b,
                    0.5 * fabs(dv_r), tau_c_a, dt_edge, out, nullptr);

                d_edge_act[p] = 1u;
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    const double dE = sgn * (double)out.Dt_Rad_E_gamma[kf] * dt_edge;
                    d_edge_dE[(size_t)p * (size_t)N_RT_FREQ_BINS + (size_t)kf] = dE;
                    if(dE < 0.0) {out_sum[kf] += -dE;}
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                    for(int d = 0; d < 3; d++) {
                        d_edge_dF[((size_t)p * (size_t)N_RT_FREQ_BINS + (size_t)kf) * 3u + (size_t)d]
                            = sgn * (double)out.Dt_Rad_Flux[kf][d] * dt_edge;
                    }
#endif
                }
#ifdef RT_INFRARED
                d_edge_irT[p] = sgn * (double)out.Dt_Rad_E_gamma_T_weighted_IR * dt_edge;
#endif
            }

            if(si > 1) {
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    const double avail = 0.90 * rt_fmax(0.0, (double)d_C[i].Rad_E_gamma[kf] + d_reg_dE[i * N_RT_FREQ_BINS + kf]);
                    if(out_sum[kf] > avail && out_sum[kf] > 1.0e-30) {
                        d_cell_scale[i * N_RT_FREQ_BINS + kf] = avail / out_sum[kf];
                    }
                }
            }
        });

    /* Exterior ghost donor positivity scale via O(n_ghost_edges) reverse ghost->edge CSR */
    const bool use_ghost_scale = (track_ghost_return && n_ghost > 0 && d_ghost_dE != nullptr);
    const int *d_ghost_row_ptr  = ws.d_ghost_row_ptr;
    const int *d_ghost_edge_idx = ws.d_ghost_edge_idx;
    if(use_ghost_scale) {
        Kokkos::parallel_for("rt_imp_c2a_gscale", Kokkos::RangePolicy<RtExecSpace>(0, n_ghost),
            KOKKOS_LAMBDA(const int gj) {
                const int j_target = n_core + gj;
                double gout[N_RT_FREQ_BINS];
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {gout[kf] = 0.0;}
                for(int gp = d_ghost_row_ptr[gj]; gp < d_ghost_row_ptr[gj + 1]; gp++) {
                    const int p = d_ghost_edge_idx[gp];
                    if(!d_edge_act[p]) {continue;}
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        const double dE_core = d_edge_dE[(size_t)p * (size_t)N_RT_FREQ_BINS + (size_t)kf];
                        if(dE_core > 0.0) {gout[kf] += dE_core;}
                    }
                }
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    const double avail = 0.90 * rt_ghost_avail_surplus(j_target, kf, d_C, d_ghost_dE[gj * N_RT_FREQ_BINS + kf]);
                    d_ghost_scale[gj * N_RT_FREQ_BINS + kf] = (gout[kf] > avail && gout[kf] > 1.0e-30) ? (avail / gout[kf]) : 1.0;
                }
            });
    }

    /* Pass 2: Donor-only antisymmetric commit into registers (zero atomics!) */
    uint64_t step_fct_hits = 0ULL;
    Kokkos::parallel_reduce("rt_imp_c2a_pass2", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
        KOKKOS_LAMBDA(const int i, uint64_t &lhits) {
            const int p0 = d_row_ptr[i], p1 = d_row_ptr[i + 1];
            for(int p = p0; p < p1; p++) {
                if(!d_edge_act[p]) {continue;}
                const int j = d_col_idx[p];
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    const double dE_raw = d_edge_dE[(size_t)p * (size_t)N_RT_FREQ_BINS + (size_t)kf];
                    /* Donor-only scaling: preserves exact antisymmetry without throttling receivers! */
                    double s_ij = 1.0;
                    if(dE_raw < 0.0) {
                        s_ij = d_cell_scale[i * N_RT_FREQ_BINS + kf];
                    } else if(dE_raw > 0.0) {
                        if(j < n_core) {s_ij = d_cell_scale[j * N_RT_FREQ_BINS + kf];}
                        else if(use_ghost_scale) {s_ij = d_ghost_scale[(j - n_core) * N_RT_FREQ_BINS + kf];}
                    }
                    if(s_ij < 1.0) {lhits++;}
                    const double dE = s_ij * dE_raw;
                    d_reg_dE[i * N_RT_FREQ_BINS + kf] += dE;
                    if(use_ghost_scale && j >= n_core) {
                        d_edge_gdE[(size_t)p * (size_t)N_RT_FREQ_BINS + (size_t)kf] = -dE;
                    }
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                    for(int d = 0; d < 3; d++) {
                        d_reg_dF[(i * N_RT_FREQ_BINS + kf) * 3 + d]
                            += d_edge_dF[((size_t)p * (size_t)N_RT_FREQ_BINS + (size_t)kf) * 3u + (size_t)d];
                    }
#endif
                }
#ifdef RT_INFRARED
                const double ir_raw = d_edge_irT[p];
                const double dE_ir  = d_edge_dE[(size_t)p * (size_t)N_RT_FREQ_BINS + (size_t)RT_FREQ_BIN_INFRARED];
                double s_ir = 1.0;
                if(dE_ir < 0.0) {s_ir = d_cell_scale[i * N_RT_FREQ_BINS + RT_FREQ_BIN_INFRARED];}
                else if(dE_ir > 0.0) {
                    if(j < n_core) {s_ir = d_cell_scale[j * N_RT_FREQ_BINS + RT_FREQ_BIN_INFRARED];}
                    else if(use_ghost_scale) {s_ir = d_ghost_scale[(j - n_core) * N_RT_FREQ_BINS + RT_FREQ_BIN_INFRARED];}
                }
                const double d_irtw = s_ir * ir_raw;
                d_reg_irT[i] += d_irtw;
                if(use_ghost_scale && j >= n_core) {
                    if(d_edge_g_irtw) {d_edge_g_irtw[p] = -d_irtw;}
                    if(d_edge_g_irtm) {d_edge_g_irtm[p] = (dE_ir < 0.0 && s_ir > 0.0) ? (double)d_C[i].Radiation_Temperature : 0.0;}
                }
#endif
            }
        }, step_fct_hits);
    if(fct_hits_out) {*fct_hits_out += step_fct_hits;}

    /* Deterministic zero-atomic exterior ghost accumulation via O(n_ghost_edges) reverse CSR */
    if(use_ghost_scale) {
        Kokkos::parallel_for("rt_imp_c2a_gret", Kokkos::RangePolicy<RtExecSpace>(0, n_ghost),
            KOKKOS_LAMBDA(const int gj) {
                for(int gp = d_ghost_row_ptr[gj]; gp < d_ghost_row_ptr[gj + 1]; gp++) {
                    const int p = d_ghost_edge_idx[gp];
                    if(!d_edge_act[p]) {continue;}
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        d_ghost_dE[gj * N_RT_FREQ_BINS + kf] += d_edge_gdE[(size_t)p * (size_t)N_RT_FREQ_BINS + (size_t)kf];
                    }
#ifdef RT_INFRARED
                    if(d_ghost_irtw && d_edge_g_irtw) {d_ghost_irtw[gj] += d_edge_g_irtw[p];}
                    if(d_ghost_irtm && d_edge_g_irtm) {
                        if(d_edge_g_irtm[p] > d_ghost_irtm[gj]) {d_ghost_irtm[gj] = d_edge_g_irtm[p];}
                    }
#endif
                }
            });
    }
    (void)d_reg_dF; (void)d_reg_irT;
}

/* Exact native per-cell-level compact-graph explicit M1 sub-stepper on device */
RT_IMP_NOINLINE
static int rt_run_explicit_fct_segment_dev(RtImpDevWs &ws,
                                  int n_core, int n_tot, int n_src,
                                  const RtImpCsrGraph &g,
                                  double dt_seg,
                                  bool track_ghost_return,
                                  double *floor_added_band,
                                  bool allow_nonfatal_probe = true,
                                  bool apply_rad_pressure = true)
{
    if(n_core <= 0 || !(dt_seg > 0.0)) {return 0;}
    struct particle_data *d_P = ws.d_P_sub;
    struct gas_cell_data *d_C = ws.d_C_sub;
    const int *d_row_ptr = ws.d_row_ptr;
    const int *d_col_idx = ws.d_col_idx;
    double *d_dt_cfl = ws.d_dt_cfl;

    double dt_min = dt_seg;
    Kokkos::parallel_reduce("rt_imp_c2a_dtmin", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
        KOKKOS_LAMBDA(const int i, double &lmin) {
            const double dti = rt_fmin(dt_seg, rt_cell_native_dt(i, d_P, d_C));
            d_dt_cfl[i] = dti;
            if(dti < lmin) {lmin = dti;}
        }, Kokkos::Min<double>(dt_min));

    int n_sub = (int)std::ceil(dt_seg / std::max(dt_min, 1.0e-30));
    if(n_sub < 1) {n_sub = 1;}
    if(n_sub > RT_IMP_MAX_SUBSTEPS) {return -1;}
    int n_pow2 = 1;
    while(n_pow2 < n_sub && n_pow2 <= RT_IMP_MAX_SUBSTEPS) {n_pow2 <<= 1;}
    if(n_pow2 > RT_IMP_MAX_SUBSTEPS) {return -1;}
    const double dt_base = dt_seg / (double)n_pow2;

    std::vector<double> dt_cfl;
    std::vector<double> dt_eff;
    std::vector<int> stride;
    try {
        dt_cfl.assign((size_t)n_core, dt_seg);
        dt_eff.assign((size_t)n_core, dt_seg);
        stride.assign((size_t)n_core, 1);
    } catch(...) {
        return -1;
    }
    rt_copy_d2h(dt_cfl.data(), d_dt_cfl, (size_t)n_core);
    for(int i = 0; i < n_core; i++) {
        double d_i = dt_cfl[(size_t)i];
        for(int p = g.row_ptr[(size_t)i]; p < g.row_ptr[(size_t)(i + 1)]; p++) {
            const int j = g.col_idx[(size_t)p];
            if(j < n_core && dt_cfl[(size_t)j] < d_i) {d_i = dt_cfl[(size_t)j];}
        }
        dt_eff[(size_t)i] = d_i;
    }
    for(int i = 0; i < n_core; i++) {
        int s = 1;
        while((s << 1) <= n_pow2 && (double)(s << 1) * dt_base <= 0.25 * dt_eff[(size_t)i]) {s <<= 1;}
        stride[(size_t)i] = s;
    }
    for(int pass = 0; pass < 4; pass++) {
        bool changed = false;
        for(int i = 0; i < n_core; i++) {
            for(int p = g.row_ptr[(size_t)i]; p < g.row_ptr[(size_t)(i + 1)]; p++) {
                const int j = g.col_idx[(size_t)p];
                if(j < n_core && stride[(size_t)i] > 2 * stride[(size_t)j]) {
                    stride[(size_t)i] = 2 * stride[(size_t)j];
                    changed = true;
                }
            }
        }
        if(!changed) {break;}
    }
    rt_copy_h2d(ws.d_stride, stride.data(), (size_t)n_core);

    int *d_stride    = ws.d_stride;
    uint8_t *d_act   = ws.d_act;
    double *d_cdt    = ws.d_cdt;
    double *d_reg_dE = ws.d_reg_dE;
    double *d_reg_dF = ws.d_reg_dF;
    double *d_reg_irT= ws.d_reg_irT;

    Kokkos::parallel_for("rt_imp_c2a_zero_reg", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
        KOKKOS_LAMBDA(const int i) {
            d_reg_irT[i] = 0.0;
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                d_reg_dE[i * N_RT_FREQ_BINS + kf] = 0.0;
                for(int d = 0; d < 3; d++) {d_reg_dF[(i * N_RT_FREQ_BINS + kf) * 3 + d] = 0.0;}
            }
        });

    for(int step = 0; step < n_pow2; step++) {
        Kokkos::parallel_for("rt_imp_c2a_mark_open", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
            KOKKOS_LAMBDA(const int i) {
                if((step % d_stride[i]) == 0) {
                    d_act[i] = 1u;
                    d_cdt[i] = (double)d_stride[i] * dt_base;
                } else {
                    d_act[i] = 0u;
                    d_cdt[i] = 0.0;
                }
            });
        rt_apply_compact_source_injection_dev(d_P, d_C, n_core, ws.d_srcs,
#ifdef RT_SOURCE_INJECTION
                                              ws.d_src_locs,
#endif
                                              n_src, dt_base, d_act, d_cdt, ws.d_dv_rad,
                                              /*as_continuous_je=*/false, ws.d_band_src);
        rt_refresh_compact_gradients_dev(d_P, d_C, n_core, d_row_ptr, d_col_idx, d_act);
        rt_eval_compact_flux_register_step_dev(d_P, d_C, n_core, n_tot, d_row_ptr, d_col_idx,
                                               d_stride, step, dt_base, d_reg_dE, d_reg_dF, d_reg_irT,
                                               track_ghost_return, ws.d_ghost_dE, ws, &g_rt_imp_ctx.stat_fct_hits);

        Kokkos::parallel_for("rt_imp_c2a_flush", Kokkos::RangePolicy<RtExecSpace>(0, n_core),
            KOKKOS_LAMBDA(const int i) {
                if(((step + 1) % d_stride[i]) == 0) {
                    d_act[i] = 1u;
                    const double dt_i = (double)d_stride[i] * dt_base;
                    d_cdt[i] = dt_i;
                    const double inv_dt_i = 1.0 / dt_i;
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        d_C[i].Dt_Rad_E_gamma[kf] = (MyFloat)(d_reg_dE[i * N_RT_FREQ_BINS + kf] * inv_dt_i);
                        d_reg_dE[i * N_RT_FREQ_BINS + kf] = 0.0;
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                        for(int d = 0; d < 3; d++) {
                            d_C[i].Dt_Rad_Flux[kf][d] = (MyFloat)(d_reg_dF[(i * N_RT_FREQ_BINS + kf) * 3 + d] * inv_dt_i);
                            d_reg_dF[(i * N_RT_FREQ_BINS + kf) * 3 + d] = 0.0;
                        }
#endif
                    }
#ifdef RT_INFRARED
                    d_C[i].Dt_Rad_E_gamma_T_weighted_IR = (MyFloat)(d_reg_irT[i] * inv_dt_i);
                    d_reg_irT[i] = 0.0;
#endif
                } else {
                    d_act[i] = 0u;
                    d_cdt[i] = 0.0;
                }
            });

        if(!rt_kick_and_coupled_cooling_step_dev(ws, n_core, floor_added_band, /*use_ebar=*/false, /*use_strang=*/false, allow_nonfatal_probe, apply_rad_pressure)) {
            return -1;
        }
    }
    return n_pow2;
}


/* Assemble SPD M-matrix Schur system and 1-step Schur Jacobi baseline u_jac over n_core * NB */
RT_IMP_NOINLINE
static void rt_schur_assemble_dev(RtImpDevWs &ws,
                                  int n_core, int n_tot, size_t nnz,
                                  double dt_macro)
{
    if(n_core <= 0 || n_tot <= 0) {return;}
    const double c_r    = C_LIGHT_CODE_REDUCED;
    const double c2     = c_r * c_r;
    const double inv_dt = 1.0 / rt_fmax(dt_macro, 1.0e-30);

    struct particle_data *d_P = ws.d_P_sub;
    struct gas_cell_data *d_C = ws.d_C_sub;
    const int    *d_row_ptr    = ws.d_row_ptr;
    const int    *d_col_idx    = ws.d_col_idx;
    const double *d_edge_A     = ws.d_edge_A;
    const double *d_edge_inv_r = ws.d_edge_inv_r;
    const double *d_edge_nx    = ws.d_edge_nx;
    const double *d_edge_ny    = ws.d_edge_ny;
    const double *d_edge_nz    = ws.d_edge_nz;
    const double *d_band_src   = ws.d_band_src;

    double *d_V         = ws.d_V;
    double *d_u_n       = ws.d_u_n;
    double *d_u_jac     = ws.d_u_jac;
    double *d_cell_lu   = ws.d_cell_lu;
    double *d_edge_G    = ws.d_edge_G;
    double *d_edge_damp = ws.d_edge_damp;
    double *d_lag_scale = ws.d_lag_scale;
    double *d_diag      = ws.d_diag;
    double *d_rhs       = ws.d_rhs;
    double *d_g_sum_dt  = ws.d_g_sum_dt;

    Kokkos::parallel_for("rt_imp_schur_vol_un", Kokkos::RangePolicy<RtExecSpace>(0, n_tot),
        KOKKOS_LAMBDA(const int i) {
            const double Vi = rt_cell_comov_vol(i, d_P, d_C) / All.cf_a3inv;
            d_V[i] = Vi;
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                const double uni = rt_fmax(0.0, (double)d_C[i].Rad_E_gamma[kf]) / Vi;
                d_u_n[(size_t)kf * (size_t)n_tot + (size_t)i]     = uni;
                d_u_jac[(size_t)kf * (size_t)n_tot + (size_t)i]   = uni;
                d_cell_lu[(size_t)kf * (size_t)n_tot + (size_t)i] = log(uni + 1.0e-30);
            }
        });

    Kokkos::parallel_for("rt_imp_schur_edges", Kokkos::RangePolicy<RtExecSpace>(0, n_core * N_RT_FREQ_BINS),
        KOKKOS_LAMBDA(const int idx) {
            const int kf = idx / n_core;
            const int i  = idx - kf * n_core;
            const size_t coff = (size_t)kf * (size_t)n_core;
            const size_t toff = (size_t)kf * (size_t)n_tot;
            const size_t eoff = (size_t)kf * nnz;
            const double rho_i = rt_fmax(1.0e-30, (double)d_C[i].Density * All.cf_a3inv);
            const double kap_i = rt_fmax(0.0, (double)d_C[i].Rad_Kappa[kf]);
            const double mu_i  = 1.0 / (inv_dt + c_r * kap_i * rho_i);
            double lag_out_i   = 0.0;
            for(int p = d_row_ptr[i]; p < d_row_ptr[i + 1]; p++) {
                const int j = d_col_idx[p];
                const double A_ij = d_edge_A[p];
                if(!(A_ij > 0.0)) {
                    d_edge_G[eoff + (size_t)p]    = 0.0;
                    d_edge_damp[eoff + (size_t)p] = 0.0;
                    continue;
                }
                const double rho_j = rt_fmax(1.0e-30, (double)d_C[j].Density * All.cf_a3inv);
                const double kap_j = rt_fmax(0.0, (double)d_C[j].Rad_Kappa[kf]);
                const double mu_j  = 1.0 / (inv_dt + c_r * kap_j * rho_j);
                const double mu_ij = 0.5 * (mu_i + mu_j);
                const Vec3<double> nh = rt_make_vec3(d_edge_nx[p], d_edge_ny[p], d_edge_nz[p]);
                const double d_ii = dot(nh, d_C[i].ET[kf].matvec(nh));
                const double d_jj = dot(nh, d_C[j].ET[kf].matvec(nh));
                const double D_nn = rt_fmax(1.0 / 12.0, 0.5 * (d_ii + d_jj));
                const double G_ij = A_ij * (c2 * D_nn * d_edge_inv_r[p]) * mu_ij;
                d_edge_G[eoff + (size_t)p]    = (isfinite(G_ij) && G_ij > 0.0) ? G_ij : 0.0;
                d_edge_damp[eoff + (size_t)p] = inv_dt * mu_ij;
#ifdef RT_EVOLVE_FLUX
                const double f_proj_i = ((double)d_C[i].Rad_Flux[kf][0] * nh[0] +
                                         (double)d_C[i].Rad_Flux[kf][1] * nh[1] +
                                         (double)d_C[i].Rad_Flux[kf][2] * nh[2]) / d_V[i];
                const double f_proj_j = ((double)d_C[j].Rad_Flux[kf][0] * nh[0] +
                                         (double)d_C[j].Rad_Flux[kf][1] * nh[1] +
                                         (double)d_C[j].Rad_Flux[kf][2] * nh[2]) / d_V[j];
                const double phi_lag_out = (inv_dt * mu_ij) * A_ij * 0.5 * (f_proj_i + f_proj_j);
                if(phi_lag_out > 0.0) {lag_out_i += dt_macro * phi_lag_out;}
#endif
            }
            const double avail_lag = 0.5 * (d_V[i] * d_u_n[toff + (size_t)i] + dt_macro * rt_fmax(0.0, d_band_src[coff + (size_t)i]));
            d_lag_scale[coff + (size_t)i] = (lag_out_i > avail_lag && lag_out_i > 1.0e-30) ? (avail_lag / lag_out_i) : 1.0;
        });

    Kokkos::parallel_for("rt_imp_schur_diag_jac", Kokkos::RangePolicy<RtExecSpace>(0, n_core * N_RT_FREQ_BINS),
        KOKKOS_LAMBDA(const int idx) {
            const int kf = idx / n_core;
            const int i  = idx - kf * n_core;
            const size_t coff = (size_t)kf * (size_t)n_core;
            const size_t toff = (size_t)kf * (size_t)n_tot;
            const size_t eoff = (size_t)kf * nnz;
            const double alpha_i = rt_fmax(0.0, rt_absorption_rate(i, kf, d_P, d_C));
            double d_sum = d_V[i] * (1.0 + dt_macro * alpha_i);
            double rhs_i = d_V[i] * d_u_n[toff + (size_t)i] + dt_macro * d_band_src[coff + (size_t)i];
            double g_sum = 0.0;
            double ngb_u = 0.0;
            for(int p = d_row_ptr[i]; p < d_row_ptr[i + 1]; p++) {
                const int j = d_col_idx[p];
                const double G_ij = d_edge_G[eoff + (size_t)p];
                if(!(G_ij > 0.0)) {continue;}
                const double gdt = dt_macro * G_ij;
                d_sum += gdt;
                g_sum += gdt;
                if(j >= n_core) {rhs_i += gdt * d_u_n[toff + (size_t)j];}
                else            {ngb_u += gdt * d_u_n[toff + (size_t)j];}
#ifdef RT_EVOLVE_FLUX
                const double f_proj_i = ((double)d_C[i].Rad_Flux[kf][0] * d_edge_nx[p] +
                                         (double)d_C[i].Rad_Flux[kf][1] * d_edge_ny[p] +
                                         (double)d_C[i].Rad_Flux[kf][2] * d_edge_nz[p]) / d_V[i];
                const double f_proj_j = ((double)d_C[j].Rad_Flux[kf][0] * d_edge_nx[p] +
                                         (double)d_C[j].Rad_Flux[kf][1] * d_edge_ny[p] +
                                         (double)d_C[j].Rad_Flux[kf][2] * d_edge_nz[p]) / d_V[j];
                const double phi_lag_out = d_edge_damp[eoff + (size_t)p] * d_edge_A[p] * 0.5 * (f_proj_i + f_proj_j);
                const double ls = (phi_lag_out > 0.0) ? d_lag_scale[coff + (size_t)i]
                                                      : ((j < n_core) ? d_lag_scale[coff + (size_t)j] : 1.0);
                rhs_i -= dt_macro * ls * phi_lag_out;
#endif
            }
            const double di = rt_fmax(1.0e-30, d_sum);
            const double ri = rt_fmax(0.0, rhs_i);
            const double uj = rt_fmax(0.0, (ri + ngb_u) / di);
            d_diag[coff + (size_t)i]      = di;
            d_rhs[coff + (size_t)i]       = ri;
            d_g_sum_dt[coff + (size_t)i]  = g_sum;
            d_u_jac[toff + (size_t)i]     = uj;
            d_cell_lu[toff + (size_t)i]   = log(uj + 1.0e-30);
        });
}


/* Persistent multi-band TeamPolicy Schur-PCG solve and antisymmetric flux commit.
 * Both cold-start (has_warm=false, starting from u_jac) and warm-started (has_warm=true) solve to the identical stopping criteria RT_IMP_PCG_REL_TOL / RT_IMP_PCG_PT_TOL.
 * Band activity is gated on rhs_norm2 so exterior ghost inflow into a dark core is always solved. */
RT_IMP_NOINLINE
static bool rt_schur_solve_and_commit_dev(RtImpDevWs &ws,
                                          int n_core, int n_tot, size_t nnz,
                                          double dt_macro,
                                          bool has_warm,
                                          bool track_ghost_return,
                                          int max_pcg_it,
                                          int &total_iters_out,
                                          double &max_rel_res_out)
{
    if(n_core <= 0 || n_tot <= 0) {
        total_iters_out = 0;
        max_rel_res_out = 0.0;
        return true;
    }
    const int n_ghost = n_tot - n_core;
    const double c_r  = C_LIGHT_CODE_REDUCED;
    const double c2   = c_r * c_r;

    struct particle_data *d_P = ws.d_P_sub;
    struct gas_cell_data *d_C = ws.d_C_sub;
    const int    *d_row_ptr    = ws.d_row_ptr;
    const int    *d_col_idx    = ws.d_col_idx;
#ifdef RT_EVOLVE_FLUX
    const double *d_edge_A     = ws.d_edge_A;
    const double *d_edge_nx    = ws.d_edge_nx;
    const double *d_edge_ny    = ws.d_edge_ny;
    const double *d_edge_nz    = ws.d_edge_nz;
    const double *d_edge_damp  = ws.d_edge_damp;
    const double *d_lag_scale  = ws.d_lag_scale;
#endif
    const double *d_band_src   = ws.d_band_src;
    const double *d_warm_u     = ws.d_warm_u;
    const double *d_V          = ws.d_V;
    const double *d_u_n        = ws.d_u_n;
    const double *d_u_jac      = ws.d_u_jac;
    const double *d_edge_G     = ws.d_edge_G;
    const double *d_diag       = ws.d_diag;
    const double *d_rhs        = ws.d_rhs;

    double *d_u_cur        = ws.d_u_cur;
    double *d_scale_out    = ws.d_scale_out;
    double *d_x            = ws.d_x;
    double *d_r            = ws.d_r;
    double *d_z            = ws.d_z;
    double *d_p            = ws.d_p;
    double *d_Ap           = ws.d_Ap;
    double *d_edge_g_ret   = ws.d_edge_g_ret;
#ifdef RT_INFRARED
    double *d_edge_g_irtw  = ws.d_edge_g_ir_tw;
    double *d_edge_g_irtm  = ws.d_edge_g_ir_tmax;
#endif
    const bool use_ghost_scale = (track_ghost_return && n_ghost > 0 &&
                                  ws.d_ghost_dE != nullptr && ws.d_ghost_scale != nullptr &&
                                  ws.d_ghost_row_ptr != nullptr && ws.d_ghost_edge_idx != nullptr);
    const int    *d_ghost_row_ptr  = ws.d_ghost_row_ptr;
    const int    *d_ghost_edge_idx = ws.d_ghost_edge_idx;
    const double *d_ghost_dE_ro    = ws.d_ghost_dE;
    double       *d_ghost_scale    = ws.d_ghost_scale;
    int    *d_band_iters   = ws.d_band_iters;
    double *d_band_rel_res = ws.d_band_rel_res;
    int    *d_band_conv    = ws.d_band_conv;
    (void)c2;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    RtTeamPolicy tp(N_RT_FREQ_BINS, 512);
#else
    RtTeamPolicy tp(N_RT_FREQ_BINS, Kokkos::AUTO);
#endif
    Kokkos::parallel_for("rt_imp_pcg_all_bands", tp,
        KOKKOS_LAMBDA(const RtTeamMember &team) {
            const int kf = team.league_rank();
            const size_t cell_off = (size_t)kf * (size_t)n_core;
            const size_t tot_off  = (size_t)kf * (size_t)n_tot;
            const size_t edge_off = (size_t)kf * nnz;

            const double *u_n       = d_u_n + tot_off;
            const double *u_jac     = d_u_jac + tot_off;
            const double *edge_G    = d_edge_G + edge_off;
#ifdef RT_EVOLVE_FLUX
            const double *edge_damp = d_edge_damp + edge_off;
            const double *lag_scale = d_lag_scale + cell_off;
#endif
            const double *diag      = d_diag + cell_off;
            const double *rhs       = d_rhs + cell_off;
            const double *src_b     = d_band_src + cell_off;
            const double *warm_b    = has_warm ? (d_warm_u + cell_off) : nullptr;

            double *u_cur      = d_u_cur + tot_off;
            double *edge_g_ret = d_edge_g_ret + edge_off;
            double *scale_out  = d_scale_out + cell_off;
            double *x          = d_x + cell_off;
            double *r_v        = d_r + cell_off;
            double *z_v        = d_z + cell_off;
            double *p_v        = d_p + cell_off;
            double *Ap         = d_Ap + cell_off;

            /* 1. RHS activity norm (includes core, source, and ghost boundary inflow) and initial guess */
            double rhs_norm2 = 0.0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, n_core),
                [&](const int i, double &lr2) {
                    lr2 += rhs[i] * rhs[i];
                    double x0 = u_jac[i];
                    if(warm_b && isfinite(warm_b[i]) && warm_b[i] >= 0.0) {x0 = warm_b[i];}
                    x[i] = x0;
                    u_cur[i] = u_n[i];
                }, rhs_norm2);
            team.team_barrier();

            if(!isfinite(rhs_norm2)) {
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    d_band_iters[kf]   = 0;
                    d_band_rel_res[kf] = 1.0;
                    d_band_conv[kf]    = 0;
                });
                return;
            }
            if(!(rhs_norm2 > 0.0)) {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_core),
                    [&](const int i) {
                        d_C[i].Dt_Rad_E_gamma[kf] = 0;
#ifdef RT_INFRARED
                        if(kf == RT_FREQ_BIN_INFRARED) {d_C[i].Dt_Rad_E_gamma_T_weighted_IR = 0;}
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                        d_C[i].Dt_Rad_Flux[kf] = {};
#endif
                        for(int p = d_row_ptr[i]; p < d_row_ptr[i + 1]; p++) {
                            edge_g_ret[p] = 0.0;
#ifdef RT_INFRARED
                            if(kf == RT_FREQ_BIN_INFRARED) {
                                if(d_edge_g_irtw) {d_edge_g_irtw[p] = 0.0;}
                                if(d_edge_g_irtm) {d_edge_g_irtm[p] = 0.0;}
                            }
#endif
                        }
                    });
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    d_band_iters[kf]   = 0;
                    d_band_rel_res[kf] = 0.0;
                    d_band_conv[kf]    = 1;
                });
                return;
            }
            const double rhs_norm = sqrt(rhs_norm2);

            /* 2. Initial residual r = rhs - A*x */
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_core),
                [&](const int i) {
                    double s = diag[i] * x[i];
                    for(int p = d_row_ptr[i]; p < d_row_ptr[i + 1]; p++) {
                        const int j = d_col_idx[p];
                        if(j < n_core) {s -= dt_macro * edge_G[p] * x[j];}
                    }
                    Ap[i]  = s;
                    r_v[i] = rhs[i] - s;
                    z_v[i] = r_v[i] / diag[i];
                    p_v[i] = z_v[i];
                });
            team.team_barrier();

            double rz_old = 0.0, res_norm2 = 0.0, pt_rel = 0.0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, n_core),
                [&](const int i, double &lrz, double &lr2) {
                    lrz += r_v[i] * z_v[i];
                    lr2 += r_v[i] * r_v[i];
                }, rz_old, res_norm2);
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, n_core),
                [&](const int i, double &lmax) {
                    const double denom_i = fabs(rhs[i]) + diag[i] * fabs(x[i]);
                    if(denom_i > 1.0e-10 * rhs_norm) {
                        const double pr = fabs(r_v[i]) / denom_i;
                        if(pr > lmax) {lmax = pr;}
                    }
                }, Kokkos::Max<double>(pt_rel));
            double pcg_rel = sqrt(res_norm2) / rhs_norm;

            /* 3. Persistent Jacobi-PCG iterations (identical convergence criteria for cold-start and warm-started solves) */
            int iters_done = 0;
            for(int it = 0; it < max_pcg_it && (pcg_rel > RT_IMP_PCG_REL_TOL || pt_rel > RT_IMP_PCG_PT_TOL); it++) {
                iters_done = it + 1;
                double pAp = 0.0;
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, n_core),
                    [&](const int i, double &lpAp) {
                        double s = diag[i] * p_v[i];
                        for(int p = d_row_ptr[i]; p < d_row_ptr[i + 1]; p++) {
                            const int j = d_col_idx[p];
                            if(j < n_core) {s -= dt_macro * edge_G[p] * p_v[j];}
                        }
                        Ap[i] = s;
                        lpAp += p_v[i] * s;
                    }, pAp);
                team.team_barrier();
                if(!(pAp > 0.0) || !isfinite(pAp) || !(rz_old > 0.0) || !isfinite(rz_old)) {break;}
                const double alpha_cg = rz_old / pAp;
                if(!isfinite(alpha_cg)) {break;}

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_core),
                    [&](const int i) {
                        x[i]   += alpha_cg * p_v[i];
                        r_v[i] -= alpha_cg * Ap[i];
                        z_v[i]  = r_v[i] / diag[i];
                    });
                team.team_barrier();

                double rz_new = 0.0;
                res_norm2 = 0.0;
                pt_rel = 0.0;
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, n_core),
                    [&](const int i, double &lrz, double &lr2) {
                        lrz += r_v[i] * z_v[i];
                        lr2 += r_v[i] * r_v[i];
                    }, rz_new, res_norm2);
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, n_core),
                    [&](const int i, double &lmax) {
                        const double denom_i = fabs(rhs[i]) + diag[i] * fabs(x[i]);
                        if(denom_i > 1.0e-10 * rhs_norm) {
                            const double pr = fabs(r_v[i]) / denom_i;
                            if(pr > lmax) {lmax = pr;}
                        }
                    }, Kokkos::Max<double>(pt_rel));
                pcg_rel = sqrt(res_norm2) / rhs_norm;
                if(!(rz_new > 0.0) || !isfinite(rz_new)) {break;}
                const double beta_cg = rz_new / rz_old;
                if(!isfinite(beta_cg)) {break;}
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_core),
                    [&](const int i) {p_v[i] = z_v[i] + beta_cg * p_v[i];});
                team.team_barrier();
                rz_old = rz_new;
            }

            double *scale_prev = r_v; /* r_v is unused after PCG finishes; reuse as double-buffer for race-free donor scaling */
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_core),
                [&](const int i) {
                    u_cur[i]      = rt_fmax(0.0, x[i]);
                    scale_prev[i] = 1.0;
                    scale_out[i]  = 1.0;
                });
            team.team_barrier();

            const double band_res = rt_fmax(pcg_rel, pt_rel);
            const int band_ok = (pcg_rel <= RT_IMP_PCG_REL_TOL * 2.0 && pt_rel <= RT_IMP_PCG_PT_TOL * 2.0 && isfinite(band_res)) ? 1 : 0;

            /* 4a. Exterior ghost donor budget scaling (prevents multi-neighbor / multi-macro-step
             *     overdraft of inactive exterior donors while preserving exact antisymmetry).
             *     If the exterior ghost donor cap binds on any ghost in this band, record
             *     ghost_cap_hit = 1 so the caller rejects this Schur macro-step before kicking
             *     (preventing unrestricted-boundary interior redistribution around an exhausted ghost). */
            int ghost_cap_hit = 0;
            if(use_ghost_scale) {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_core),
                    [&](const int i) {
                        for(int p = d_row_ptr[i]; p < d_row_ptr[i + 1]; p++) {
                            const int j = d_col_idx[p];
                            if(j < n_core) {continue;}
                            double raw_from_g = 0.0;
                            const double G_ij = edge_G[p];
                            if(G_ij > 0.0) {
                                double phi_in = G_ij * (u_n[j] - u_cur[i]);
#ifdef RT_EVOLVE_FLUX
                                const double f_proj_i = ((double)d_C[i].Rad_Flux[kf][0] * d_edge_nx[p] +
                                                         (double)d_C[i].Rad_Flux[kf][1] * d_edge_ny[p] +
                                                         (double)d_C[i].Rad_Flux[kf][2] * d_edge_nz[p]) / d_V[i];
                                const double f_proj_j = ((double)d_C[j].Rad_Flux[kf][0] * d_edge_nx[p] +
                                                         (double)d_C[j].Rad_Flux[kf][1] * d_edge_ny[p] +
                                                         (double)d_C[j].Rad_Flux[kf][2] * d_edge_nz[p]) / d_V[j];
                                const double phi_lag_out = edge_damp[p] * d_edge_A[p] * 0.5 * (f_proj_i + f_proj_j);
                                const double ls = (phi_lag_out > 0.0) ? lag_scale[i] : 1.0;
                                phi_in -= ls * phi_lag_out;
#endif
                                if(phi_in > 0.0) {raw_from_g = phi_in * dt_macro;}
                            }
                            edge_g_ret[p] = raw_from_g;
                        }
                    });
                team.team_barrier();
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, n_ghost),
                    [&](const int gj, int &lcap) {
                        double gout = 0.0;
                        for(int gp = d_ghost_row_ptr[gj]; gp < d_ghost_row_ptr[gj + 1]; gp++) {
                            gout += edge_g_ret[d_ghost_edge_idx[gp]];
                        }
                        const double avail_g = 0.99 * rt_ghost_avail_surplus(
                            n_core + gj, kf, d_C, d_ghost_dE_ro[gj * N_RT_FREQ_BINS + kf]);
                        const double gs = (gout > avail_g && gout > 1.0e-30) ? (avail_g / gout) : 1.0;
                        d_ghost_scale[gj * N_RT_FREQ_BINS + kf] = gs;
                        if(gs < 1.0 - 1.0e-12) {lcap += 1;}
                    }, Kokkos::Sum<int>(ghost_cap_hit));
                team.team_barrier();
            }
            const int band_ok_eff = (band_ok != 0 && ghost_cap_hit == 0) ? 1 : 0;

            /* 4. 4-pass monotone donor-only kick-positivity scaling (double-buffered for deterministic device execution):
             *    Ensures e0*e^{-x} + dt_e*dt*sf(x) >= 0.05*e0*e^{-x} > 0.01*e0*e^{-x} so
             *    rt_functions.h's 1% limiter NEVER fires, with ZERO choking on relay shells! */
            for(int pass = 0; pass < 4; pass++) {
                int any_changed = 0;
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, n_core),
                    [&](const int i, int &lchg) {
                        double in_scaled = 0.0, out_raw = 0.0;
                        for(int p = d_row_ptr[i]; p < d_row_ptr[i + 1]; p++) {
                            const int j = d_col_idx[p];
                            const double G_ij = edge_G[p];
                            if(!(G_ij > 0.0)) {continue;}
                            const double u_j = (j < n_core) ? u_cur[j] : u_n[j];
                            double phi_in = G_ij * (u_j - u_cur[i]);
#ifdef RT_EVOLVE_FLUX
                            const double f_proj_i = ((double)d_C[i].Rad_Flux[kf][0] * d_edge_nx[p] +
                                                     (double)d_C[i].Rad_Flux[kf][1] * d_edge_ny[p] +
                                                     (double)d_C[i].Rad_Flux[kf][2] * d_edge_nz[p]) / d_V[i];
                            const double f_proj_j = ((double)d_C[j].Rad_Flux[kf][0] * d_edge_nx[p] +
                                                     (double)d_C[j].Rad_Flux[kf][1] * d_edge_ny[p] +
                                                     (double)d_C[j].Rad_Flux[kf][2] * d_edge_nz[p]) / d_V[j];
                            const double phi_lag_out = edge_damp[p] * d_edge_A[p] * 0.5 * (f_proj_i + f_proj_j);
                            const double ls = (phi_lag_out > 0.0) ? lag_scale[i] : ((j < n_core) ? lag_scale[j] : 1.0);
                            phi_in -= ls * phi_lag_out;
#endif
                            if(phi_in > 0.0) {
                                const double sj = (j < n_core) ? scale_prev[j]
                                                : (use_ghost_scale ? d_ghost_scale[(j - n_core) * N_RT_FREQ_BINS + kf] : 1.0);
                                in_scaled += sj * phi_in * dt_macro;
                            } else if(phi_in < 0.0) {
                                out_raw += (-phi_in) * dt_macro;
                            }
                        }
                        double s_next = scale_prev[i];
                        if(out_raw > 1.0e-30) {
                            const double e0_i = d_V[i] * u_n[i];
                            const double a0_i = rt_fmax(0.0, rt_absorption_rate(i, kf, d_P, d_C));
                            const double x_i  = rt_fmin(50.0, a0_i * dt_macro);
                            const double e_abs_0 = (x_i < 1.0e-5) ? (1.0 - x_i) : exp(-x_i);
                            const double sf_i    = (x_i < 1.0e-5) ? (1.0 - 0.5 * x_i) : ((1.0 - e_abs_0) / x_i);
                            const double kick_avail = 0.95 * (e0_i * e_abs_0 / rt_fmax(1.0e-30, sf_i))
                                                    + 0.99 * dt_macro * rt_fmax(0.0, src_b[i]);
                            const double budget = (pass < 3) ? (kick_avail + in_scaled) : kick_avail;
                            if(s_next * out_raw > budget) {
                                const double s_new = rt_fmax(0.0, budget / out_raw);
                                if(s_new < s_next - 1.0e-12) {
                                    s_next = s_new;
                                    lchg = 1;
                                }
                            }
                        }
                        scale_out[i] = s_next;
                    }, Kokkos::Max<int>(any_changed));
                team.team_barrier();
                if(!any_changed) {break;}
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_core),
                    [&](const int i) {scale_prev[i] = scale_out[i];});
                team.team_barrier();
            }

            /* 5. Final strictly antisymmetric donor-scaled flux commit + IR T-weighted rate + Schur Dt_Rad_Flux */
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_core),
                [&](const int i) {
                    double dt_e_tot = 0.0;
#ifdef RT_INFRARED
                    double dt_ir_tw = 0.0;
#endif
                    for(int p = d_row_ptr[i]; p < d_row_ptr[i + 1]; p++) {
                        edge_g_ret[p] = 0.0;
#ifdef RT_INFRARED
                        if(kf == RT_FREQ_BIN_INFRARED) {
                            if(d_edge_g_irtw) {d_edge_g_irtw[p] = 0.0;}
                            if(d_edge_g_irtm) {d_edge_g_irtm[p] = 0.0;}
                        }
#endif
                        const int j = d_col_idx[p];
                        const double G_ij = edge_G[p];
                        if(!(G_ij > 0.0)) {continue;}
                        const double u_j = (j < n_core) ? u_cur[j] : u_n[j];
                        double phi_in = G_ij * (u_j - u_cur[i]);
#ifdef RT_EVOLVE_FLUX
                        const double f_proj_i = ((double)d_C[i].Rad_Flux[kf][0] * d_edge_nx[p] +
                                                 (double)d_C[i].Rad_Flux[kf][1] * d_edge_ny[p] +
                                                 (double)d_C[i].Rad_Flux[kf][2] * d_edge_nz[p]) / d_V[i];
                        const double f_proj_j = ((double)d_C[j].Rad_Flux[kf][0] * d_edge_nx[p] +
                                                 (double)d_C[j].Rad_Flux[kf][1] * d_edge_ny[p] +
                                                 (double)d_C[j].Rad_Flux[kf][2] * d_edge_nz[p]) / d_V[j];
                        const double phi_lag_out = edge_damp[p] * d_edge_A[p] * 0.5 * (f_proj_i + f_proj_j);
                        const double ls = (phi_lag_out > 0.0) ? lag_scale[i] : ((j < n_core) ? lag_scale[j] : 1.0);
                        phi_in -= ls * phi_lag_out;
#endif
                        const double s_donor = (phi_in < 0.0) ? scale_out[i]
                                             : ((j < n_core) ? scale_out[j]
                                             : (use_ghost_scale ? d_ghost_scale[(j - n_core) * N_RT_FREQ_BINS + kf] : 1.0));
                        const double phi_sym = s_donor * phi_in;
                        dt_e_tot += phi_sym;
#ifdef RT_INFRARED
                        if(kf == RT_FREQ_BIN_INFRARED) {
                            /* Native upwind temperature-weighted IR rate matching explicit RT diffusion */
                            const double phi_ir_tw = (phi_sym > 0.0)
                                ? (phi_sym / ((double)MIN_REAL_NUMBER + (double)d_C[j].Radiation_Temperature))
                                : (phi_sym / ((double)MIN_REAL_NUMBER + (double)d_C[i].Radiation_Temperature));
                            dt_ir_tw += phi_ir_tw;
                            if(track_ghost_return && j >= n_core) {
                                if(d_edge_g_irtw) {d_edge_g_irtw[p] = -phi_ir_tw * dt_macro;}
                                if(d_edge_g_irtm) {d_edge_g_irtm[p] = (phi_sym < 0.0) ? (double)d_C[i].Radiation_Temperature : 0.0;}
                            }
                        }
#endif
                        if(track_ghost_return && j >= n_core) {edge_g_ret[p] = -phi_sym * dt_macro;}
                    }
                    d_C[i].Dt_Rad_E_gamma[kf] = (MyFloat)dt_e_tot;
#ifdef RT_INFRARED
                    if(kf == RT_FREQ_BIN_INFRARED) {d_C[i].Dt_Rad_E_gamma_T_weighted_IR = (MyFloat)dt_ir_tw;}
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                    {
                        const double hi = rt_fmax(1.0e-30, (double)d_P[i].KernelRadius);
                        double hinv = 0.0, hinv3 = 0.0, hinv4 = 0.0;
                        kernel_hinv(hi, &hinv, &hinv3, &hinv4);
                        Vec3<double> du_sum = {};
                        double u_min = u_cur[i], u_max = u_cur[i], dr_max = 0.0;
                        for(int p = d_row_ptr[i]; p < d_row_ptr[i + 1]; p++) {
                            const int j = d_col_idx[p];
                            double dx = (double)d_P[j].Pos[0] - (double)d_P[i].Pos[0];
                            double dy = (double)d_P[j].Pos[1] - (double)d_P[i].Pos[1];
                            double dz = (double)d_P[j].Pos[2] - (double)d_P[i].Pos[2];
                            rt_wrap_delta(dx, dy, dz);
                            const double r = sqrt(dx*dx + dy*dy + dz*dz);
                            const double uu = r * hinv;
                            if(uu >= 1.0) {continue;}
                            if(r > dr_max) {dr_max = r;}
                            double wk = 0.0, dwk = 0.0;
                            kernel_main(uu, hinv3, hinv4, &wk, &dwk, 0);
                            const double uj = (j < n_core) ? u_cur[j] : u_n[j];
                            if(uj < u_min) {u_min = uj;}
                            if(uj > u_max) {u_max = uj;}
                            du_sum += (wk * (uj - u_cur[i])) * rt_make_vec3(dx, dy, dz);
                        }
                        Vec3<double> gU = d_C[i].NV_T.matvec(du_sum);
                        const double gU_mag = sqrt(gU.norm_sq());
                        if(gU_mag > 0.0 && dr_max > 0.0) {
                            const double lim = rt_fmin(rt_fmax(0.0, u_max - u_cur[i]),
                                                       rt_fmax(0.0, u_cur[i] - u_min));
                            if(gU_mag * dr_max > lim) {gU *= (lim / (gU_mag * dr_max));}
                        }
                        const Vec3<double> et_gU = d_C[i].ET[kf].matvec(gU);
                        const double fl_fac = -c2 * d_V[i] / All.cf_atime;
                        for(int d = 0; d < 3; d++) {d_C[i].Dt_Rad_Flux[kf][d] = (MyFloat)(fl_fac * et_gU[d]);}
                    }
#endif
                });

            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                d_band_iters[kf]   = iters_done;
                d_band_rel_res[kf] = band_res;
                d_band_conv[kf]    = band_ok_eff;
            });
        });

    /* Accumulate ghost return deterministically on device via O(n_ghost_edges) reverse CSR */
    if(track_ghost_return && n_ghost > 0 && ws.d_ghost_dE) {
        double *d_ghost_dE = ws.d_ghost_dE;
#ifdef RT_INFRARED
        double *d_ghost_irtw  = ws.d_ghost_ir_tw;
        const double *d_eg_irtw = ws.d_edge_g_ir_tw;
        double *d_ghost_irtm  = ws.d_ghost_ir_tmax;
        const double *d_eg_irtm = ws.d_edge_g_ir_tmax;
#endif
        const int *d_ghost_row_ptr  = ws.d_ghost_row_ptr;
        const int *d_ghost_edge_idx = ws.d_ghost_edge_idx;
        Kokkos::parallel_for("rt_imp_pcg_gret", Kokkos::RangePolicy<RtExecSpace>(0, n_ghost),
            KOKKOS_LAMBDA(const int gj) {
                for(int gp = d_ghost_row_ptr[gj]; gp < d_ghost_row_ptr[gj + 1]; gp++) {
                    const int p = d_ghost_edge_idx[gp];
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        d_ghost_dE[gj * N_RT_FREQ_BINS + kf] += d_edge_g_ret[(size_t)kf * nnz + (size_t)p];
                    }
#ifdef RT_INFRARED
                    if(d_ghost_irtw && d_eg_irtw) {d_ghost_irtw[gj] += d_eg_irtw[p];}
                    if(d_ghost_irtm && d_eg_irtm) {
                        if(d_eg_irtm[p] > d_ghost_irtm[gj]) {d_ghost_irtm[gj] = d_eg_irtm[p];}
                    }
#endif
                }
            });
    }

    int    h_iters[N_RT_FREQ_BINS] = {0};
    double h_rres[N_RT_FREQ_BINS]  = {0.0};
    int    h_conv[N_RT_FREQ_BINS]  = {0};
    rt_copy_d2h(h_iters, d_band_iters,   (size_t)N_RT_FREQ_BINS);
    rt_copy_d2h(h_rres,  d_band_rel_res, (size_t)N_RT_FREQ_BINS);
    rt_copy_d2h(h_conv,  d_band_conv,    (size_t)N_RT_FREQ_BINS);

    total_iters_out = 0;
    max_rel_res_out = 0.0;
    bool all_ok = true;
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
        total_iters_out += h_iters[kf];
        if(h_rres[kf] > max_rel_res_out) {max_rel_res_out = h_rres[kf];}
        if(!h_conv[kf]) {all_ok = false;}
    }
    return all_ok;
}


/* Compute p99 of c * dt_seg / h_i so one single tiny cell does not force excessive K_macro.
 * Returns -1 on allocation failure so callers can synchronize cleanly across MPI ranks. */
static int rt_choose_k_macro(const struct particle_data *h_P, int n_core, double dt_seg)
{
    if(n_core <= 0) {return 4;}
    std::vector<double> ratios;
    try {
        ratios.assign((size_t)n_core, 0.0);
    } catch(...) {
        return -1;
    }
    for(int i = 0; i < n_core; i++) {
        const double hi = std::max(1.0e-30, (double)h_P[i].Get_Particle_Size() * All.cf_atime);
        ratios[(size_t)i] = C_LIGHT_CODE_REDUCED * dt_seg / hi;
    }
    const size_t idx99 = std::min(ratios.size() - 1u, (size_t)(0.99 * (double)ratios.size()));
    std::nth_element(ratios.begin(), ratios.begin() + (ptrdiff_t)idx99, ratios.end());
    const double p99 = ratios[idx99];
    const int km = (int)std::ceil(p99 / 4.0);
    return std::max(4, std::min(8, km));
}

} /* anonymous namespace */


/* ============================================================================
 * Public Lifecycle, Telemetry & Collective Region Solver API
 * ============================================================================ */

void rt_implicit_schur_finalize(void)
{
    if(g_rt_imp_ctx.finalized) {return;}
    g_rt_imp_ctx.finalized = 1;
    g_rt_imp_ctx.ws.free_all();
    if(ThisTask == 0 && g_rt_imp_ctx.stat_calls > 0ULL) {
        printf("RT_IMPLICIT_SCHUR summary: calls=%llu tsub_calls=%llu substeps=%llu pcg_iters=%llu "
               "cap_vetoes=%llu guard_fb=%llu fct_hits=%llu eval_ms=%.2f\n",
               (unsigned long long)g_rt_imp_ctx.stat_calls,
               (unsigned long long)g_rt_imp_ctx.stat_tsub_calls,
               (unsigned long long)g_rt_imp_ctx.stat_substeps,
               (unsigned long long)g_rt_imp_ctx.stat_pcg_iters,
               (unsigned long long)g_rt_imp_ctx.stat_cap_vetoes,
               (unsigned long long)g_rt_imp_ctx.stat_guard_fallbacks,
               (unsigned long long)g_rt_imp_ctx.stat_fct_hits,
               g_rt_imp_ctx.stat_eval_ms);
        fflush(stdout);
    }
}

void rt_implicit_schur_get_stats(uint64_t *calls, uint64_t *substeps, uint64_t *pcg_iters,
                                 uint64_t *cap_vetoes, uint64_t *guard_fallbacks,
                                 uint64_t *fct_hits, double *eval_ms)
{
    if(calls)           {*calls           = g_rt_imp_ctx.stat_calls;}
    if(substeps)        {*substeps        = g_rt_imp_ctx.stat_substeps;}
    if(pcg_iters)       {*pcg_iters       = g_rt_imp_ctx.stat_pcg_iters;}
    if(cap_vetoes)      {*cap_vetoes      = g_rt_imp_ctx.stat_cap_vetoes;}
    if(guard_fallbacks) {*guard_fallbacks = g_rt_imp_ctx.stat_guard_fallbacks;}
    if(fct_hits)        {*fct_hits        = g_rt_imp_ctx.stat_fct_hits;}
    if(eval_ms)         {*eval_ms         = g_rt_imp_ctx.stat_eval_ms;}
}

bool rt_implicit_solve_region_collective(MPI_Comm comm, uint64_t topo_epoch,
                                         int mode, bool is_modeb,
                                         bool allow_explicit_fallback,
                                         bool allow_nonfatal_probe,
                                         double dt_w,
                                         const double x_cut[3], double r_cut,
                                         const int *core_gas_idx, int n_core_gas_loc,
                                         const double *core_pos_end,
                                         const double *core_vel_end,
                                         const double *core_u_hydro_end,
                                         const int *core_src_idx, int n_core_src_loc,
                                         RtImplicitRegionResult &res_out,
                                         const RtImplicitWarmStartHooks *warm_hooks,
                                         int k_macro_override,
                                         bool apply_rad_pressure)
{
    res_out = RtImplicitRegionResult{};
    res_out.n_local_gas = n_core_gas_loc;
    res_out.n_bands     = N_RT_FREQ_BINS;
#if defined(COOLING) && defined(COOLING_SOLVE_IN_HOST_LIBRARY)
    (void)comm; (void)topo_epoch; (void)mode; (void)is_modeb;
    (void)allow_explicit_fallback; (void)allow_nonfatal_probe;
    (void)dt_w; (void)x_cut; (void)r_cut; (void)core_gas_idx; (void)n_core_gas_loc;
    (void)core_pos_end; (void)core_vel_end; (void)core_u_hydro_end;
    (void)core_src_idx; (void)n_core_src_loc; (void)warm_hooks; (void)k_macro_override;
    (void)apply_rad_pressure;
    return false;
#endif
#if !defined(RT_M1)
    if(mode != RT_IMPLICIT_MODE_EXPLICIT_FCT) {return false;}
#endif
    if(!(dt_w > 0.0) || !std::isfinite(dt_w)) {return false;}

    const auto t_eval0 = std::chrono::steady_clock::now();
    int rank = 0, n_ranks = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &n_ranks);

    /* 1. Local core + symmetric kernel-support exterior ghost shell discovery (O(N_active log N_gas)) */
    std::vector<int> ext_ghost_local;
    double r_core_max_loc = r_cut;
    double r_core_h_max_loc = r_cut;
    double max_disp_over_h_loc = 0.0;
    double max_rad_disp_over_h_loc = 0.0;
    std::vector<int> core_sorted;
    int core_alloc_ok_loc = 1;
    try {
        core_sorted.reserve((size_t)std::max(0, n_core_gas_loc));
        for(int g = 0; g < n_core_gas_loc; g++) {
            const int i = core_gas_idx[g];
            if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
            core_sorted.push_back(i);
            const double hi = std::max(1.0e-30, (double)P[i].KernelRadius);
            double rx_c = (double)P[i].Pos[0] - x_cut[0];
            double ry_c = (double)P[i].Pos[1] - x_cut[1];
            double rz_c = (double)P[i].Pos[2] - x_cut[2];
            rt_wrap_delta(rx_c, ry_c, rz_c);
            const double r_c = sqrt(rx_c*rx_c + ry_c*ry_c + rz_c*rz_c);
            if(r_c > r_core_max_loc) {r_core_max_loc = r_c;}
            if(r_c + hi > r_core_h_max_loc) {r_core_h_max_loc = r_c + hi;}
            if(core_pos_end) {
                double dx = core_pos_end[g * 3 + 0] - (double)P[i].Pos[0];
                double dy = core_pos_end[g * 3 + 1] - (double)P[i].Pos[1];
                double dz = core_pos_end[g * 3 + 2] - (double)P[i].Pos[2];
                rt_wrap_delta(dx, dy, dz);
                const double disp_h = sqrt(dx*dx + dy*dy + dz*dz) / hi;
                if(disp_h > max_disp_over_h_loc) {max_disp_over_h_loc = disp_h;}
                double rx1 = core_pos_end[g * 3 + 0] - x_cut[0];
                double ry1 = core_pos_end[g * 3 + 1] - x_cut[1];
                double rz1 = core_pos_end[g * 3 + 2] - x_cut[2];
                rt_wrap_delta(rx1, ry1, rz1);
                const double dr_h = std::fabs(sqrt(rx1*rx1 + ry1*ry1 + rz1*rz1) - r_c) / hi;
                if(dr_h > max_rad_disp_over_h_loc) {max_rad_disp_over_h_loc = dr_h;}
            }
        }
    } catch(...) {
        core_alloc_ok_loc = 0;
    }
    int core_alloc_ok_glob = 0;
    MPI_Allreduce(&core_alloc_ok_loc, &core_alloc_ok_glob, 1, MPI_INT, MPI_LAND, comm);
    if(!core_alloc_ok_glob) {return false;}
    std::sort(core_sorted.begin(), core_sorted.end());
    auto is_core_idx = [&](int idx) -> bool {
        return std::binary_search(core_sorted.begin(), core_sorted.end(), idx);
    };

    double glob_scalars[4] = {0.0, 0.0, 0.0, 0.0};
    double loc_scalars[4]  = {r_core_max_loc, r_core_h_max_loc, max_disp_over_h_loc, max_rad_disp_over_h_loc};
    MPI_Allreduce(loc_scalars, glob_scalars, 4, MPI_DOUBLE, MPI_MAX, comm);
    const double r_core_max          = glob_scalars[0];
    const double r_core_h_max        = glob_scalars[1];
    const double max_disp_over_h     = glob_scalars[2];
    const double max_rad_disp_over_h = glob_scalars[3];

    const bool use_eulerian_rot_mesh = (max_disp_over_h > 4.0 && max_rad_disp_over_h <= 4.0);
    if(max_disp_over_h > 4.0 && !use_eulerian_rot_mesh) {
        g_rt_imp_ctx.stat_cap_vetoes++;
        return false;
    }

    int discovery_ok_loc = 1;
    if(!is_modeb) {
        /* Fixed stack batch buffer for dirty publication: zero heap allocation after any live drift! */
        int drifted_buf[256];
        int n_drifted_buf = 0;
        auto flush_drifted = [&]() {
            if(n_drifted_buf > 0) {
                gizmo_mark_kernel_radius_dirty_indices(drifted_buf, n_drifted_buf);
                n_drifted_buf = 0;
            }
        };
        bool ghost_cap_exceeded_loc = false;
        auto check_add_ghost = [&](int i) {
            if(ghost_cap_exceeded_loc) {return;}
            if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0) || is_core_idx(i)) {return;}
            /* Lazily drift inactive exterior candidates to All.Ti_Current before overlap test and
             * packing so Pos, KernelRadius, Rad_E_gamma_Pred, and Rad_Flux_Pred are current. Flush
             * stack batch buffer so dirty publication can never throw after a live drift. */
            if(P[i].Ti_current != All.Ti_Current) {
                if(n_drifted_buf == 256) {flush_drifted();}
                drift_particle(i, All.Ti_Current);
                drifted_buf[n_drifted_buf++] = i;
                /* Recheck eligibility after drift: outflow boundaries can zero Mass during drift. */
                if(P[i].Type != 0 || !(P[i].Mass > 0.0)) {return;}
            }
            if(!discovery_ok_loc) {return;}
            double dx = (double)P[i].Pos[0] - x_cut[0];
            double dy = (double)P[i].Pos[1] - x_cut[1];
            double dz = (double)P[i].Pos[2] - x_cut[2];
            rt_wrap_delta(dx, dy, dz);
            const double r = sqrt(dx*dx + dy*dy + dz*dz);
            if(r <= r_core_h_max || (r - (double)P[i].KernelRadius) <= r_core_max) {
                try {
#ifdef RT_IMPLICIT_SCHUR_SELF_TEST
                    if(g_rt_imp_test_fail_discovery_rank0 && rank == 0) {
                        g_rt_imp_test_discovery_hits++;
                        throw std::bad_alloc();
                    }
#endif
                    ext_ghost_local.push_back(i);
                    /* Abort discovery immediately once the hard exterior-ghost cap is exceeded so
                     * multi-region galaxy steps never walk or drift millions of cells before vetoing. */
                    if((int)ext_ghost_local.size() > RT_IMP_MAX_GHOST_GAS) {
                        ghost_cap_exceeded_loc = true;
                    }
                } catch(...) {
                    discovery_ok_loc = 0;
                }
            }
        };
        /* Require a valid, non-stale O(N_active log N_gas) BH tree range walk in production
         * (!TreeReconstructFlag guarantees walk links were not invalidated by particle rearrangement
         * such as sink-wind spawning without MAINTAIN_TREE_IN_REARRANGE). */
        bool tree_walk_ok = false;
        if(!TreeReconstructFlag && Nodes && Extnodes && Nextnode &&
           All.TreeNodeIndexBase > 0 && MaxNodes > 0 && Numnodestree > 0) {
            tree_walk_ok = true;
            const int t_slots   = All.TreeParticleSlots;
            const int t_base    = All.TreeNodeIndexBase;
            const int t_loc_end = t_base + std::min(Numnodestree, MaxNodes);
            const int t_for_end = t_base + MaxNodes + MaxForeignNodes;
            int no = t_base;
            while(no >= 0 && !ghost_cap_exceeded_loc) {
                if(no < t_slots) {
                    const int j = no;
                    no = Nextnode[no];
                    if(j < N_gas) {check_add_ghost(j);}
                } else if(no < t_base) {
                    tree_walk_ok = false;
                    ext_ghost_local.clear();
                    break;
                } else if(no < t_loc_end) {
                    tree_node_bring_current(no, All.Ti_Current);
                    const struct NODE *nd = &Nodes[no];
                    const double half   = 0.5 * (double)nd->len;
                    const double hmax_n = (double)Extnodes[no].hmax;
                    double dx = (double)nd->center[0] - x_cut[0];
                    double dy = (double)nd->center[1] - x_cut[1];
                    double dz = (double)nd->center[2] - x_cut[2];
                    rt_wrap_delta(dx, dy, dz);
                    const double ax = std::max(0.0, std::fabs(dx) - half);
                    const double ay = std::max(0.0, std::fabs(dy) - half);
                    const double az = std::max(0.0, std::fabs(dz) - half);
                    const double r_node_min = sqrt(ax*ax + ay*ay + az*az);
                    if(r_node_min > r_core_h_max && (r_node_min - hmax_n) > r_core_max) {
                        no = nd->u.d.sibling;
                    } else {
                        no = nd->u.d.nextnode;
                    }
                } else if(no < t_for_end) {
                    no = Nodes[no].u.d.sibling;
                } else {
                    no = Nextnode[t_slots + (no - t_for_end)];
                }
            }
        }
        /* Require a valid O(N_active log N_gas) BH tree range walk in production so a rank
         * without a usable tree never scans/drifts distant inactive gas before a collective veto;
         * only the synthetic self-test fixture (with Nodes=nullptr) opts into the direct N_gas scan. */
        if(!tree_walk_ok) {
#ifdef RT_IMPLICIT_SCHUR_SELF_TEST
            if(g_rt_imp_test_allow_notree_scan) {
                for(int i = 0; i < N_gas && !ghost_cap_exceeded_loc; i++) {check_add_ghost(i);}
            } else
#endif
            {
                discovery_ok_loc = 0;
            }
        }
        /* Flush remaining lazily drifted candidates into the device spatial dirty tracker
         * unconditionally (including candidates rejected by overlap or preceding a later veto). */
        flush_drifted();
    }

    /* 2. Collect local interior RT sources & check straddling/accreted/drift fail-closed gates */
    int loc_veto_flag = (discovery_ok_loc == 0) ? 1 : 0;
    std::vector<RtImpSrcWire> loc_srcs;
    for(int s = 0; s < n_core_src_loc; s++) {
        const int i = core_src_idx[s];
        if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0) || P[i].Type == 0) {continue;}
#ifdef RT_SOURCES
        if(!((1 << P[i].Type) & (RT_SOURCES))) {continue;}
#endif
        double lum[N_RT_FREQ_BINS] = {0.0};
        if(!rt_get_source_luminosity(i, 0, lum, P, CellP)) {continue;}
        double lum_sum = 0.0;
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
            if(!std::isfinite(lum[kf]) || lum[kf] < 0.0) {loc_veto_flag = 1;}
            lum_sum += lum[kf];
        }
        if(!(lum_sum > 0.0)) {continue;}

        double dx = (double)P[i].Pos[0] - x_cut[0];
        double dy = (double)P[i].Pos[1] - x_cut[1];
        double dz = (double)P[i].Pos[2] - x_cut[2];
        rt_wrap_delta(dx, dy, dz);
        if(r_cut < 1.0e20 && sqrt(dx*dx + dy*dy + dz*dz) + (double)P[i].KernelRadius > r_cut) {loc_veto_flag = 1;}
#ifdef RT_REINJECT_ACCRETED_PHOTONS
        if(P[i].Type == 5 && P[i].Sink_accreted_photon_energy > 0.0) {loc_veto_flag = 1;}
#endif
#ifdef SINK_PARTICLES
        if(P[i].Type == 5 && P[i].Sink_Mass > 0.0 &&
           (dt_w * std::fabs((double)P[i].Sink_Mdot) / (double)P[i].Sink_Mass) > 0.05) {
            loc_veto_flag = 1;
        }
#endif
        RtImpSrcWire sw{};
        sw.id = (uint64_t)P[i].ID; sw.child = (uint64_t)P[i].ID_child_number; sw.gen = (uint64_t)P[i].ID_generation;
        for(int d = 0; d < 3; d++) {sw.pos[d] = (double)P[i].Pos[d]; sw.vel[d] = (double)P[i].Vel[d];}
        sw.h = (double)P[i].KernelRadius;
#ifdef RT_SOURCE_INJECTION
        sw.h_sum = (double)P[i].KernelSum_Around_RT_Source;
#else
        sw.h_sum = 1.0;
#endif
        sw.mass = (double)P[i].Mass;
#if defined(RT_REPROCESS_INJECTED_PHOTONS) && defined(RT_CHEM_PHOTOION)
        sw.density = (P[i].Type > 0) ? (double)P[i].DensityAroundParticle : (double)CellP[i].Density;
#else
        sw.density = 0.0;
#endif
        sw.is_sink = (P[i].Type == 5) ? 1 : 0;
        sw.type    = P[i].Type;
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {sw.lum_rate[kf] = lum[kf];}
        try {
            loc_srcs.push_back(sw);
        } catch(...) {
            loc_veto_flag = 1;
        }
    }

    /* 3. Collective cap & veto check (guarding 32-bit MPI byte counts) */
    int loc_cnts[4]  = {n_core_gas_loc, (int)ext_ghost_local.size(), (int)loc_srcs.size(), loc_veto_flag};
    int glob_cnts[4] = {0, 0, 0, 0};
    MPI_Allreduce(loc_cnts, glob_cnts, 4, MPI_INT, MPI_SUM, comm);
    const int n_core_glob  = glob_cnts[0];
    const int n_ghost_glob = glob_cnts[1];
    const int n_src_glob   = glob_cnts[2];
    if(n_core_glob <= 0) {return false;}
    if(n_core_glob > RT_IMP_MAX_CORE_GAS || n_ghost_glob > RT_IMP_MAX_GHOST_GAS || n_src_glob > RT_IMP_MAX_SOURCES) {
        g_rt_imp_ctx.stat_cap_vetoes++;
        return false;
    }
    const size_t max_mpi_b = (size_t)(std::numeric_limits<int>::max() / 2);
    if((size_t)n_core_glob * sizeof(RtImpGasWire) > max_mpi_b ||
       (size_t)n_ghost_glob * sizeof(RtImpGasWire) > max_mpi_b ||
       (size_t)n_src_glob * sizeof(RtImpSrcWire) > max_mpi_b) {
        g_rt_imp_ctx.stat_cap_vetoes++;
        return false;
    }
    if(glob_cnts[3] != 0) {return false;}

    /* 4. Collective MPI_Allgatherv of compact gas & source wires (deterministic global ID order) */
    auto gather_wires = [&](const auto &loc_vec, auto &glob_vec) -> bool {
        using T = typename std::decay<decltype(loc_vec)>::type::value_type;
        if(n_ranks == 1) {
            try { glob_vec = loc_vec; return true; } catch(...) { return false; }
        }
        std::vector<int> rcnts, rdispls;
        int alloc_ok_loc = 1, alloc_ok_glob = 0;
        try {
            rcnts.assign((size_t)n_ranks, 0);
            rdispls.assign((size_t)n_ranks, 0);
        } catch(...) {
            alloc_ok_loc = 0;
        }
        MPI_Allreduce(&alloc_ok_loc, &alloc_ok_glob, 1, MPI_INT, MPI_LAND, comm);
        if(!alloc_ok_glob) {return false;}
        int my_bytes = (int)(loc_vec.size() * sizeof(T));
        MPI_Allgather(&my_bytes, 1, MPI_INT, rcnts.data(), 1, MPI_INT, comm);
        int tot_bytes = 0;
        for(int r = 0; r < n_ranks; r++) {rdispls[(size_t)r] = tot_bytes; tot_bytes += rcnts[(size_t)r];}
        alloc_ok_loc = 1; alloc_ok_glob = 0;
        try {
            glob_vec.resize((size_t)tot_bytes / sizeof(T));
        } catch(...) {
            alloc_ok_loc = 0;
        }
        MPI_Allreduce(&alloc_ok_loc, &alloc_ok_glob, 1, MPI_INT, MPI_LAND, comm);
        if(!alloc_ok_glob) {return false;}
        MPI_Allgatherv(loc_vec.empty() ? nullptr : loc_vec.data(), my_bytes, MPI_BYTE,
                       glob_vec.empty() ? nullptr : glob_vec.data(), rcnts.data(), rdispls.data(), MPI_BYTE, comm);
        return true;
    };

    std::vector<RtImpGasWire> loc_core_wires;
    std::vector<RtImpGasWire> loc_ghost_wires;
    int wire_ok_loc = 1;
    try {
        loc_core_wires.resize((size_t)n_core_gas_loc);
        loc_ghost_wires.resize(ext_ghost_local.size());
    } catch(...) {
        wire_ok_loc = 0;
    }
    int wire_ok_glob = 0;
    MPI_Allreduce(&wire_ok_loc, &wire_ok_glob, 1, MPI_INT, MPI_LAND, comm);
    if(!wire_ok_glob) {return false;}
    for(int g = 0; g < n_core_gas_loc; g++) {
        const int i = core_gas_idx[g];
        RtImpGasWire &w = loc_core_wires[(size_t)g];
        w.id = (uint64_t)P[i].ID; w.child = (uint64_t)P[i].ID_child_number; w.gen = (uint64_t)P[i].ID_generation;
        w.owner_rank = rank; w.local_slot = g; w.is_ghost = 0;
        w.p_row = P[i]; w.c_row = CellP[i];
        for(int d = 0; d < 3; d++) {
            w.pos_end[d] = core_pos_end ? core_pos_end[g * 3 + d] : (double)P[i].Pos[d];
            w.vel_end[d] = core_vel_end ? core_vel_end[g * 3 + d] : (double)P[i].Vel[d];
        }
        w.u_hydro_end = core_u_hydro_end ? core_u_hydro_end[g] : (double)CellP[i].InternalEnergy;
    }
    for(size_t k = 0; k < ext_ghost_local.size(); k++) {
        const int i = ext_ghost_local[k];
        RtImpGasWire &w = loc_ghost_wires[k];
        w.id = (uint64_t)P[i].ID; w.child = (uint64_t)P[i].ID_child_number; w.gen = (uint64_t)P[i].ID_generation;
        w.owner_rank = rank; w.local_slot = (int)k; w.is_ghost = 1;
        w.p_row = P[i]; w.c_row = CellP[i];
        for(int d = 0; d < 3; d++) {w.pos_end[d] = (double)P[i].Pos[d]; w.vel_end[d] = (double)P[i].Vel[d];}
        w.u_hydro_end = (double)CellP[i].InternalEnergy;
    }

    std::vector<RtImpGasWire> glob_core, glob_ghost;
    std::vector<RtImpSrcWire> glob_srcs;
    if(!gather_wires(loc_core_wires, glob_core) ||
       !gather_wires(loc_ghost_wires, glob_ghost) ||
       !gather_wires(loc_srcs, glob_srcs)) {
        return false;
    }

    auto wire_lt = [](const auto &a, const auto &b) {
        if(a.id != b.id) {return a.id < b.id;}
        if(a.child != b.child) {return a.child < b.child;}
        return a.gen < b.gen;
    };
    std::sort(glob_core.begin(), glob_core.end(), wire_lt);
    std::sort(glob_ghost.begin(), glob_ghost.end(), wire_lt);
    std::sort(glob_srcs.begin(), glob_srcs.end(), wire_lt);

    const int n_tot = n_core_glob + n_ghost_glob;
    RtImpDevWs &ws = g_rt_imp_ctx.ws;
    int ws_ok_loc = 0;
    try {
        ws_ok_loc = ws.ensure_cells(n_core_glob, n_tot, n_src_glob) ? 1 : 0;
    } catch(...) {
        ws_ok_loc = 0;
    }
    int ws_ok_glob = 0;
    MPI_Allreduce(&ws_ok_loc, &ws_ok_glob, 1, MPI_INT, MPI_LAND, comm);
    if(!ws_ok_glob) {return false;}
    struct particle_data *h_P = ws.h_P_sub.data();
    struct gas_cell_data *h_C = ws.h_C_sub.data();

    /* Pre-allocate ALL host opening-state, staging, per-segment, and D2H readback buffers under
     * one collective vote so no single-rank std::bad_alloc can strand peers in downstream MPI calls. */
    std::vector<double> u_open;
    std::vector<double> du_hydro_rate;
    std::vector<double> e_open;
    std::vector<uint8_t> is_bndry_ring;
    std::vector<double> dv_rad;
    std::vector<double> dv_pred;
    std::vector<double> ghost_dE;
#ifdef RT_INFRARED
    std::vector<double> ghost_ir_tw;
    std::vector<double> ghost_ir_tmax;
#endif
    std::vector<uint8_t> h_all_act;
    std::vector<double> h_all_dt;
    int stage_ok_loc = 1;
    try {
        u_open.assign((size_t)n_core_glob, 0.0);
        du_hydro_rate.assign((size_t)n_core_glob, 0.0);
        e_open.assign((size_t)n_core_glob * (size_t)N_RT_FREQ_BINS, 0.0);
        is_bndry_ring.assign((size_t)n_core_glob, 0u);
        dv_rad.assign((size_t)n_core_glob * 3u, 0.0);
        dv_pred.assign((size_t)n_core_glob * 3u, 0.0);
        ghost_dE.assign((size_t)std::max(1, n_ghost_glob) * (size_t)N_RT_FREQ_BINS, 0.0);
#ifdef RT_INFRARED
        ghost_ir_tw.assign((size_t)std::max(1, n_ghost_glob), 0.0);
        ghost_ir_tmax.assign((size_t)std::max(1, n_ghost_glob), 0.0);
#endif
        h_all_act.assign((size_t)n_core_glob, 1u);
        h_all_dt.assign((size_t)n_core_glob, 0.0);
    } catch(...) {
        stage_ok_loc = 0;
    }
    int stage_ok_glob = 0;
    MPI_Allreduce(&stage_ok_loc, &stage_ok_glob, 1, MPI_INT, MPI_LAND, comm);
    if(!stage_ok_glob) {return false;}
    for(int i = 0; i < n_core_glob; i++) {
        h_P[i] = glob_core[(size_t)i].p_row;
        h_C[i] = glob_core[(size_t)i].c_row;
        u_open[(size_t)i] = (double)h_C[i].InternalEnergy;
        const double d_uh = glob_core[(size_t)i].u_hydro_end - u_open[(size_t)i];
        du_hydro_rate[(size_t)i] = (std::isfinite(d_uh) && dt_w > 1.0e-30) ? (d_uh / dt_w) : 0.0;
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
            h_C[i].Rad_E_gamma_Pred[kf] = h_C[i].Rad_E_gamma[kf];
            h_C[i].Dt_Rad_E_gamma[kf]   = 0;
#ifdef RT_EVOLVE_FLUX
            h_C[i].Rad_Flux_Pred[kf] = h_C[i].Rad_Flux[kf];
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
            h_C[i].Dt_Rad_Flux[kf]   = {};
#endif
#endif
            e_open[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf] = (double)h_C[i].Rad_E_gamma[kf];
        }
#ifdef RT_INFRARED
        h_C[i].Dt_Rad_E_gamma_T_weighted_IR = 0;
#endif
        double dx = (double)h_P[i].Pos[0] - x_cut[0];
        double dy = (double)h_P[i].Pos[1] - x_cut[1];
        double dz = (double)h_P[i].Pos[2] - x_cut[2];
        rt_wrap_delta(dx, dy, dz);
        if(r_cut < 1.0e20 && sqrt(dx*dx + dy*dy + dz*dz) + (double)h_P[i].KernelRadius >= r_cut) {is_bndry_ring[(size_t)i] = 1u;}
    }
    for(int k = 0; k < n_ghost_glob; k++) {
        h_P[n_core_glob + k] = glob_ghost[(size_t)k].p_row;
        h_C[n_core_glob + k] = glob_ghost[(size_t)k].c_row;
        /* Preserve the inactive exterior ghost's drifted Rad_E_gamma_Pred / Rad_Flux_Pred pair
         * intact so ghost donor budgeting protects both conserved and predicted M1 realizability. */
    }

    /* Single H2D upload at window open + fresh GPU All mirrors */
    GIZMO_GPU_ENSURE_ALL_FRESH();
    rt_copy_h2d(ws.d_P_sub,    h_P,                  (size_t)n_tot);
    rt_copy_h2d(ws.d_C_sub,    h_C,                  (size_t)n_tot);
    rt_copy_h2d(ws.d_du_hydro, du_hydro_rate.data(), (size_t)n_core_glob);
    if(n_src_glob > 0) {rt_copy_h2d(ws.d_srcs, glob_srcs.data(), (size_t)n_src_glob);}

    rt_copy_h2d(ws.d_dv_rad,        dv_rad.data(),        dv_rad.size());
    rt_copy_h2d(ws.d_dv_pred,       dv_pred.data(),       dv_pred.size());
    rt_copy_h2d(ws.d_ghost_dE,      ghost_dE.data(),      ghost_dE.size());
#ifdef RT_INFRARED
    rt_copy_h2d(ws.d_ghost_ir_tw,   ghost_ir_tw.data(),   ghost_ir_tw.size());
    rt_copy_h2d(ws.d_ghost_ir_tmax, ghost_ir_tmax.data(), ghost_ir_tmax.size());
#endif

    /* 5. Geometry segments & solver mode */
    const int K_geo = (!use_eulerian_rot_mesh && max_disp_over_h > 0.5)
                    ? std::max(1, std::min(RT_IMP_MAX_GEO_SEGS, (int)std::ceil(max_disp_over_h / 0.5)))
                    : 1;
    const double dt_seg = dt_w / (double)K_geo;

    double lum_tot_now = 0.0;
    for(const auto &s : glob_srcs) {
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {lum_tot_now += s.lum_rate[kf];}
    }
    if(n_src_glob <= 0) {
        for(int i = 0; i < n_core_glob; i++) {
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                const double je = (double)h_C[i].Rad_Je[kf];
                if(std::isfinite(je) && je > 0.0) {lum_tot_now += je;}
            }
        }
    }

    bool want_warm      = false;
    bool collect_sample = false;
    bool need_xval      = false;
    if(warm_hooks && warm_hooks->prepare_window) {
        warm_hooks->prepare_window(warm_hooks->ctx, comm, lum_tot_now,
                                   &want_warm, &collect_sample, &need_xval);
    }

    const bool want_schur_pcg = (mode != RT_IMPLICIT_MODE_EXPLICIT_FCT);
    const bool track_ghost    = (!is_modeb && n_ghost_glob > 0);

    double floor_added[N_RT_FREQ_BINS] = {0.0};
    RtImpCsrGraph graph{};
    int total_substeps = 0;
    int total_pcg      = 0;
    double max_rel_res = 0.0;
    bool used_warm     = false;
    bool solver_ok     = true;

    for(int seg = 0; seg < K_geo && solver_ok; seg++) {
        if(seg > 0) {
            rt_copy_d2h(h_P, ws.d_P_sub, (size_t)n_core_glob);
            rt_copy_d2h(h_C, ws.d_C_sub, (size_t)n_core_glob);
            const double frac = (double)seg / (double)K_geo;
            for(int i = 0; i < n_core_glob; i++) {
                for(int d = 0; d < 3; d++) {
                    double dp_d = glob_core[(size_t)i].pos_end[d] - (double)glob_core[(size_t)i].p_row.Pos[d];
#ifdef BOX_PERIODIC
                    const double bs = (d == 0) ? boxSize_X : ((d == 1) ? boxSize_Y : boxSize_Z);
                    if(dp_d >  0.5 * bs) {dp_d -= bs;}
                    if(dp_d < -0.5 * bs) {dp_d += bs;}
#endif
                    h_P[i].Pos[d] = (MyDouble)((double)glob_core[(size_t)i].p_row.Pos[d] + frac * dp_d);
                    h_P[i].Vel[d] = (MyFloat)((double)glob_core[(size_t)i].p_row.Vel[d] +
                                              frac * (glob_core[(size_t)i].vel_end[d] - (double)glob_core[(size_t)i].p_row.Vel[d]));
                    h_C[i].VelPred[d] = h_P[i].Vel[d];
                }
            }
            rt_copy_h2d(ws.d_P_sub, h_P, (size_t)n_core_glob);
            rt_copy_h2d(ws.d_C_sub, h_C, (size_t)n_core_glob);
        }

        bool csr_ok = false;
        try {
            csr_ok = rt_build_csr_graph(h_P, n_core_glob, n_tot, graph);
        } catch(...) {
            csr_ok = false;
        }
        const size_t nnz = csr_ok ? graph.col_idx.size() : 0u;
        const size_t nge = csr_ok ? graph.ghost_edge_idx.size() : 0u;
        int ed_ok_loc = (csr_ok && ws.ensure_edges(nnz, /*need_explicit_edges=*/(!want_schur_pcg || allow_explicit_fallback), nge)) ? 1 : 0;
        int ed_ok_glob = 0;
        MPI_Allreduce(&ed_ok_loc, &ed_ok_glob, 1, MPI_INT, MPI_LAND, comm);
        if(!ed_ok_glob) {solver_ok = false; break;}
        rt_copy_h2d(ws.d_row_ptr, graph.row_ptr.data(), (size_t)(n_tot + 1));
        if(nnz > 0) {rt_copy_h2d(ws.d_col_idx, graph.col_idx.data(), nnz);}
        if(n_ghost_glob > 0) {
            rt_copy_h2d(ws.d_ghost_row_ptr, graph.ghost_row_ptr.data(), (size_t)(n_ghost_glob + 1));
            if(nge > 0) {rt_copy_h2d(ws.d_ghost_edge_idx, graph.ghost_edge_idx.data(), nge);}
        }

        if(seg > 0) {
            rt_recompute_compact_density_nvt_dev(ws.d_P_sub, ws.d_C_sub, n_core_glob, ws.d_row_ptr, ws.d_col_idx);
        }
        if(n_src_glob > 0 || seg == 0) {
            rt_recompute_source_kernel_sums_dev(ws.d_P_sub, ws.d_C_sub, n_core_glob, ws.d_srcs, n_src_glob);
            rt_compute_cell_src_rates_dev(ws.d_P_sub, ws.d_C_sub, n_core_glob, ws.d_srcs, n_src_glob,
                                          ws.d_src_rates, ws.d_band_src);
        }

        if(want_schur_pcg) {
            rt_precompute_csr_edge_geom_dev(ws.d_P_sub, ws.d_C_sub, n_core_glob, ws.d_row_ptr, ws.d_col_idx,
                                            ws.d_edge_A, ws.d_edge_inv_r, ws.d_edge_nx, ws.d_edge_ny, ws.d_edge_nz);

            rt_copy_d2d(ws.d_P_bak,       ws.d_P_sub,   (size_t)n_core_glob);
            rt_copy_d2d(ws.d_C_bak,       ws.d_C_sub,   (size_t)n_core_glob);
            rt_copy_d2d(ws.d_dv_rad_bak,  ws.d_dv_rad,  (size_t)n_core_glob * 3u);
            rt_copy_d2d(ws.d_dv_pred_bak, ws.d_dv_pred, (size_t)n_core_glob * 3u);
            if(track_ghost) {
                rt_copy_d2d(ws.d_ghost_bak,        ws.d_ghost_dE,      (size_t)n_ghost_glob * (size_t)N_RT_FREQ_BINS);
#ifdef RT_INFRARED
                rt_copy_d2d(ws.d_ghost_ir_tw_bak,  ws.d_ghost_ir_tw,   (size_t)n_ghost_glob);
                rt_copy_d2d(ws.d_ghost_ir_tmax_bak,ws.d_ghost_ir_tmax, (size_t)n_ghost_glob);
#endif
            }
            double floor_bak[N_RT_FREQ_BINS];
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {floor_bak[kf] = floor_added[kf];}

            int km_loc = (k_macro_override > 0) ? k_macro_override : rt_choose_k_macro(h_P, n_core_glob, dt_seg);
            int K_macro = 0;
            MPI_Allreduce(&km_loc, &K_macro, 1, MPI_INT, MPI_MIN, comm);
            bool all_bands_ok = (K_macro > 0);
            const double dt_m = all_bands_ok ? (dt_seg / (double)K_macro) : dt_seg;

            if(all_bands_ok) {
                std::fill(h_all_dt.begin(), h_all_dt.end(), dt_m);
                rt_copy_h2d(ws.d_act, h_all_act.data(), (size_t)n_core_glob);
                rt_copy_h2d(ws.d_cdt, h_all_dt.data(),  (size_t)n_core_glob);
            }

            bool warm_active  = want_warm;
            for(int km = 0; km < K_macro && all_bands_ok; km++) {
                const bool sample_km  = collect_sample && (km == 0 || km == K_macro - 1);
                const bool do_xval_km = (warm_active && need_xval && seg == 0 && km == 0);

                rt_apply_compact_source_injection_dev(ws.d_P_sub, ws.d_C_sub, n_core_glob, ws.d_srcs,
#ifdef RT_SOURCE_INJECTION
                                                      ws.d_src_locs,
#endif
                                                      n_src_glob, dt_m, ws.d_act, ws.d_cdt, ws.d_dv_rad,
                                                      /*as_continuous_je=*/true, ws.d_band_src);
                rt_refresh_compact_gradients_dev(ws.d_P_sub, ws.d_C_sub, n_core_glob, ws.d_row_ptr, ws.d_col_idx, nullptr);
                rt_schur_assemble_dev(ws, n_core_glob, n_tot, nnz, dt_m);

                RtImplicitDevView dv{};
                dv.d_P_sub     = ws.d_P_sub;
                dv.d_C_sub     = ws.d_C_sub;
                dv.d_row_ptr   = ws.d_row_ptr;
                dv.d_col_idx   = ws.d_col_idx;
                dv.d_V         = ws.d_V;
                dv.d_u_n       = ws.d_u_n;
                dv.d_u_jac     = ws.d_u_jac;
                dv.d_u_cur     = ws.d_u_cur;
                dv.d_edge_G    = ws.d_edge_G;
                dv.d_diag      = ws.d_diag;
                dv.d_rhs       = ws.d_rhs;
                dv.d_g_sum_dt  = ws.d_g_sum_dt;
                dv.d_cell_lu   = ws.d_cell_lu;
                dv.d_src_rates = ws.d_src_rates;
                dv.d_warm_u    = ws.d_warm_u;
                dv.nnz         = nnz;
                dv.n_bands     = N_RT_FREQ_BINS;
                dv.seg_idx     = seg;
                dv.k_macro_idx = km;
                dv.k_macro_tot = K_macro;

                bool run_warm = false;
                if(warm_active && warm_hooks && warm_hooks->predict_warm_dev) {
                    int pw_loc = warm_hooks->predict_warm_dev(warm_hooks->ctx, &dv, n_core_glob, n_tot, dt_m) ? 1 : 0;
                    int pw_glob = 0;
                    MPI_Allreduce(&pw_loc, &pw_glob, 1, MPI_INT, MPI_LAND, comm);
                    run_warm = (pw_glob != 0);
                    if(run_warm) {used_warm = true;}
                }

                int pcg_iters_km = 0;
                double r_res_km  = 1.0;
                const bool ok_km = rt_schur_solve_and_commit_dev(
                    ws, n_core_glob, n_tot, nnz, dt_m, run_warm, track_ghost,
                    RT_IMP_PCG_MAX_IT, pcg_iters_km, r_res_km);
                total_pcg += pcg_iters_km;
                if(r_res_km > max_rel_res) {max_rel_res = r_res_km;}

                int ok_loc = ok_km ? 1 : 0, ok_glob = 0;
                MPI_Allreduce(&ok_loc, &ok_glob, 1, MPI_INT, MPI_LAND, comm);
                if(!ok_glob) {all_bands_ok = false; break;}

                if(warm_hooks && warm_hooks->after_solve_dev && (do_xval_km || sample_km || run_warm)) {
                    bool keep_warm = warm_active;
                    warm_hooks->after_solve_dev(warm_hooks->ctx, &dv, n_core_glob, n_tot, dt_m,
                                                do_xval_km, sample_km, comm, &keep_warm);
                    warm_active = keep_warm;
                }

                const bool cool_ok = rt_kick_and_coupled_cooling_step_dev(
                    ws, n_core_glob, floor_added, /*use_ebar=*/true, /*use_strang=*/true, allow_nonfatal_probe, apply_rad_pressure);
                int ck_loc = cool_ok ? 1 : 0, ck_glob = 0;
                MPI_Allreduce(&ck_loc, &ck_glob, 1, MPI_INT, MPI_LAND, comm);
                if(!ck_glob) {all_bands_ok = false; break;}
            }

            double max_fl_frac = 0.0;
            struct gas_cell_data *d_C = ws.d_C_sub;
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                double e_tot_b = 0.0;
                Kokkos::parallel_reduce("rt_imp_guard_etot", Kokkos::RangePolicy<RtExecSpace>(0, n_core_glob),
                    KOKKOS_LAMBDA(const int i, double &ls) {ls += (double)d_C[i].Rad_E_gamma[kf];}, e_tot_b);
                const double denom = std::max(1.0e-30, e_tot_b + lum_tot_now * dt_w);
                max_fl_frac = std::max(max_fl_frac, floor_added[kf] / denom);
            }
            int loc_guard_ok = (all_bands_ok && max_rel_res <= 0.01 && max_fl_frac <= RT_IMP_FLOOR_MAX_FRAC) ? 1 : 0;
            int glob_guard_ok = 0;
            MPI_Allreduce(&loc_guard_ok, &glob_guard_ok, 1, MPI_INT, MPI_LAND, comm);
            if(warm_hooks && warm_hooks->on_segment_guard) {
                warm_hooks->on_segment_guard(warm_hooks->ctx, comm, seg, glob_guard_ok != 0);
            }
            if(!glob_guard_ok) {
                g_rt_imp_ctx.stat_guard_fallbacks++;
                if(warm_hooks && warm_hooks->on_guard_fallback) {
                    warm_hooks->on_guard_fallback(warm_hooks->ctx, used_warm);
                }
                if(!allow_explicit_fallback) {
                    solver_ok = false;
                } else {
                    used_warm = false;
                    rt_copy_d2d(ws.d_P_sub,   ws.d_P_bak,       (size_t)n_core_glob);
                    rt_copy_d2d(ws.d_C_sub,   ws.d_C_bak,       (size_t)n_core_glob);
                    rt_copy_d2d(ws.d_dv_rad,  ws.d_dv_rad_bak,  (size_t)n_core_glob * 3u);
                    rt_copy_d2d(ws.d_dv_pred, ws.d_dv_pred_bak, (size_t)n_core_glob * 3u);
                    if(track_ghost) {
                        rt_copy_d2d(ws.d_ghost_dE,      ws.d_ghost_bak,        (size_t)n_ghost_glob * (size_t)N_RT_FREQ_BINS);
#ifdef RT_INFRARED
                        rt_copy_d2d(ws.d_ghost_ir_tw,   ws.d_ghost_ir_tw_bak,  (size_t)n_ghost_glob);
                        rt_copy_d2d(ws.d_ghost_ir_tmax, ws.d_ghost_ir_tmax_bak,(size_t)n_ghost_glob);
#endif
                    }
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {floor_added[kf] = floor_bak[kf];}
                    const int ns = rt_run_explicit_fct_segment_dev(ws, n_core_glob, n_tot, n_src_glob, graph,
                                                                   dt_seg, track_ghost, floor_added, allow_nonfatal_probe, apply_rad_pressure);
                    if(ns < 0) {solver_ok = false;} else {total_substeps += ns;}
                }
            }
        } else {
            const int ns = rt_run_explicit_fct_segment_dev(ws, n_core_glob, n_tot, n_src_glob, graph,
                                                           dt_seg, track_ghost, floor_added, allow_nonfatal_probe, apply_rad_pressure);
            if(ns < 0) {solver_ok = false;} else {total_substeps += ns;}
        }
        /* Keep every rank synchronized on segment failure before entering the next segment's collectives. */
        int seg_ok_loc = (solver_ok && !gizmo_gpu_device_has_error()) ? 1 : 0, seg_ok_glob = 0;
        MPI_Allreduce(&seg_ok_loc, &seg_ok_glob, 1, MPI_INT, MPI_LAND, comm);
        if(!seg_ok_glob) {solver_ok = false; break;}
    }

    int loc_ok = solver_ok ? 1 : 0, glob_ok = 0;
    MPI_Allreduce(&loc_ok, &glob_ok, 1, MPI_INT, MPI_LAND, comm);
    if(!glob_ok) {return false;}

    rt_copy_d2h(h_C, ws.d_C_sub, (size_t)n_core_glob);
    rt_copy_d2h(dv_rad.data(), ws.d_dv_rad, dv_rad.size());
    rt_copy_d2h(dv_pred.data(), ws.d_dv_pred, dv_pred.size());
    if(track_ghost) {
        rt_copy_d2h(ghost_dE.data(),      ws.d_ghost_dE,      (size_t)n_ghost_glob * (size_t)N_RT_FREQ_BINS);
#ifdef RT_INFRARED
        rt_copy_d2h(ghost_ir_tw.data(),   ws.d_ghost_ir_tw,   (size_t)n_ghost_glob);
        rt_copy_d2h(ghost_ir_tmax.data(), ws.d_ghost_ir_tmax, (size_t)n_ghost_glob);
#endif
    }

    /* 6. Cut-flux consistency gate for frozen-boundary Mode B windows */
    double bndry_rel_max = 0.0;
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
        double e0_ring = 0.0, e1_ring = 0.0;
        for(int i = 0; i < n_core_glob; i++) {
            if(!is_bndry_ring[(size_t)i]) {continue;}
            e0_ring += e_open[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf];
            e1_ring += (double)h_C[i].Rad_E_gamma[kf];
        }
        const double denom = std::max(e0_ring, 1.0e-20);
        if(e0_ring > 1.0e-20 || e1_ring > 1.0e-20) {
            const double rel = std::fabs(e1_ring - e0_ring) / denom;
            if(rel > bndry_rel_max) {bndry_rel_max = rel;}
        }
    }
    res_out.boundary_rel_change = bndry_rel_max;
    if(is_modeb && bndry_rel_max > RT_IMP_MODEB_CUT_TOL) {return false;}

    /* 7. Optional post-window hook (e.g. external warm-start update) */
    if(warm_hooks && warm_hooks->finish_window) {
        warm_hooks->finish_window(warm_hooks->ctx, comm, topo_epoch, lum_tot_now);
    }

    /* 8. Scatter owned core gas + exterior ghost return into local RtImplicitRegionResult
     *    under a collective allocation vote so any single-rank std::bad_alloc fails closed cleanly. */
    int pack_ok_loc = 1;
    try {
        res_out.rad_e.assign((size_t)n_core_gas_loc * (size_t)N_RT_FREQ_BINS, 0.0);
        res_out.rad_flux.assign((size_t)n_core_gas_loc * (size_t)N_RT_FREQ_BINS * 3u, 0.0);
        res_out.rad_kappa.assign((size_t)n_core_gas_loc * (size_t)N_RT_FREQ_BINS, 0.0);
        res_out.t_dust.assign((size_t)n_core_gas_loc, 0.0);
        res_out.t_rad.assign((size_t)n_core_gas_loc, 0.0);
        res_out.ir_pending.assign((size_t)n_core_gas_loc, 0.0);
        res_out.sink_e_pend.assign((size_t)n_core_gas_loc, 0.0);
        res_out.delay_hii.assign((size_t)n_core_gas_loc, 0.0);
        res_out.f_mol.assign((size_t)n_core_gas_loc, 0.0);
        res_out.f_mol_nh.assign((size_t)n_core_gas_loc, 0.0);
        res_out.u_new.assign((size_t)n_core_gas_loc, 0.0);
        res_out.du_rt_cool.assign((size_t)n_core_gas_loc, 0.0);
#ifdef COOLING
        res_out.mu_new.assign((size_t)n_core_gas_loc, 0.0);
        res_out.temp_new.assign((size_t)n_core_gas_loc, 0.0);
        res_out.gamma_new.assign((size_t)n_core_gas_loc, 0.0);
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
        res_out.u_anchor_new.assign((size_t)n_core_gas_loc, 0.0);
#endif
#endif
#if defined(EOS_GENERAL) && defined(EOS_CARRIES_YE)
        res_out.ye_new.assign((size_t)n_core_gas_loc, 0.0);
#endif
        res_out.ne_new.assign((size_t)n_core_gas_loc, 0.0);
        res_out.hi_new.assign((size_t)n_core_gas_loc, 0.0);
        res_out.hii_new.assign((size_t)n_core_gas_loc, 0.0);
#ifdef RT_CHEM_PHOTOION_HE
        res_out.hei_new.assign((size_t)n_core_gas_loc, 0.0);
        res_out.heii_new.assign((size_t)n_core_gas_loc, 0.0);
        res_out.heiii_new.assign((size_t)n_core_gas_loc, 0.0);
#endif
        res_out.dv_rad.assign((size_t)n_core_gas_loc * 3u, 0.0);
        res_out.dv_pred_cool.assign((size_t)n_core_gas_loc * 3u, 0.0);

        for(int i = 0; i < n_core_glob; i++) {
            if(glob_core[(size_t)i].owner_rank != rank) {continue;}
            const int g_slot = glob_core[(size_t)i].local_slot;
            if(g_slot < 0 || g_slot >= n_core_gas_loc) {continue;}
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                res_out.rad_e[(size_t)g_slot * (size_t)N_RT_FREQ_BINS + (size_t)kf]     = (double)h_C[i].Rad_E_gamma[kf];
                res_out.rad_kappa[(size_t)g_slot * (size_t)N_RT_FREQ_BINS + (size_t)kf] = (double)h_C[i].Rad_Kappa[kf];
#ifdef RT_EVOLVE_FLUX
                double fx = (double)h_C[i].Rad_Flux[kf][0];
                double fy = (double)h_C[i].Rad_Flux[kf][1];
                double fz = (double)h_C[i].Rad_Flux[kf][2];
                if(use_eulerian_rot_mesh) {
                    double rx0 = (double)glob_core[(size_t)i].p_row.Pos[0] - x_cut[0];
                    double ry0 = (double)glob_core[(size_t)i].p_row.Pos[1] - x_cut[1];
                    double rz0 = (double)glob_core[(size_t)i].p_row.Pos[2] - x_cut[2];
                    double rx1 = glob_core[(size_t)i].pos_end[0] - x_cut[0];
                    double ry1 = glob_core[(size_t)i].pos_end[1] - x_cut[1];
                    double rz1 = glob_core[(size_t)i].pos_end[2] - x_cut[2];
                    rt_wrap_delta(rx0, ry0, rz0);
                    rt_wrap_delta(rx1, ry1, rz1);
                    const double R0 = sqrt(rx0*rx0 + ry0*ry0), R1 = sqrt(rx1*rx1 + ry1*ry1);
                    if(R0 > 1.0e-30 && R1 > 1.0e-30) {
                        const double c0 = rx0 / R0, s0 = ry0 / R0;
                        const double c1 = rx1 / R1, s1 = ry1 / R1;
                        const double f_r =  c0 * fx + s0 * fy;
                        const double f_p = -s0 * fx + c0 * fy;
                        fx = c1 * f_r - s1 * f_p;
                        fy = s1 * f_r + c1 * f_p;
                    }
                }
                res_out.rad_flux[((size_t)g_slot * (size_t)N_RT_FREQ_BINS + (size_t)kf) * 3u + 0u] = fx;
                res_out.rad_flux[((size_t)g_slot * (size_t)N_RT_FREQ_BINS + (size_t)kf) * 3u + 1u] = fy;
                res_out.rad_flux[((size_t)g_slot * (size_t)N_RT_FREQ_BINS + (size_t)kf) * 3u + 2u] = fz;
#endif
            }
#ifdef RT_INFRARED
            res_out.t_dust[(size_t)g_slot]     = (double)h_C[i].Dust_Temperature;
            res_out.t_rad[(size_t)g_slot]      = (double)h_C[i].Radiation_Temperature;
#if defined(COOLING) && !defined(COOLING_OPERATOR_SPLIT)
            res_out.ir_pending[(size_t)g_slot] = (double)h_C[i].InternalEnergy_FromIR_Pending;
#endif
#endif
#ifdef SINK_THERMALFEEDBACK
            res_out.sink_e_pend[(size_t)g_slot] = (double)h_C[i].Injected_Sink_Energy;
#endif
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
            res_out.delay_hii[(size_t)g_slot]   = (double)h_C[i].DelayTimeHII;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
            res_out.f_mol[(size_t)g_slot]       = (double)h_C[i].MolecularMassFraction;
            res_out.f_mol_nh[(size_t)g_slot]    = (double)h_C[i].MolecularMassFraction_perNeutralH;
#endif
            res_out.u_new[(size_t)g_slot]      = (double)h_C[i].InternalEnergy;
            res_out.du_rt_cool[(size_t)g_slot] = (double)h_C[i].InternalEnergy - u_open[(size_t)i];
#ifdef COOLING
            res_out.mu_new[(size_t)g_slot]     = (double)h_C[i].MeanMolecularWeight;
            res_out.temp_new[(size_t)g_slot]   = (double)h_C[i].Temperature;
            res_out.gamma_new[(size_t)g_slot]  = (double)h_C[i].Gamma;
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
            res_out.u_anchor_new[(size_t)g_slot] = (double)h_C[i].u_anchor;
#endif
#endif
#if defined(EOS_GENERAL) && defined(EOS_CARRIES_YE)
            res_out.ye_new[(size_t)g_slot]     = (double)h_C[i].Ye;
#endif
#if defined(COOLING) || defined(RT_CHEM_PHOTOION)
            res_out.ne_new[(size_t)g_slot] = (double)h_C[i].Ne;
            res_out.hi_new[(size_t)g_slot] = (double)h_C[i].HI;
#endif
#ifdef RT_CHEM_PHOTOION
            res_out.hii_new[(size_t)g_slot] = (double)h_C[i].HII;
#ifdef RT_CHEM_PHOTOION_HE
            res_out.hei_new[(size_t)g_slot]   = (double)h_C[i].HeI;
            res_out.heii_new[(size_t)g_slot]  = (double)h_C[i].HeII;
            res_out.heiii_new[(size_t)g_slot] = (double)h_C[i].HeIII;
#endif
#endif
            for(int d = 0; d < 3; d++) {
                res_out.dv_rad[(size_t)g_slot * 3u + (size_t)d]       = dv_rad[(size_t)i * 3u + (size_t)d];
                res_out.dv_pred_cool[(size_t)g_slot * 3u + (size_t)d] = dv_pred[(size_t)i * 3u + (size_t)d];
            }
        }

        if(track_ghost) {
            for(int k = 0; k < n_ghost_glob; k++) {
                if(glob_ghost[(size_t)k].owner_rank != rank) {continue;}
                const int lslot = glob_ghost[(size_t)k].local_slot;
                if(lslot < 0 || lslot >= (int)ext_ghost_local.size()) {continue;}
                res_out.ext_ghost_idx.push_back(ext_ghost_local[(size_t)lslot]);
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    res_out.ext_ghost_dE.push_back(ghost_dE[(size_t)k * (size_t)N_RT_FREQ_BINS + (size_t)kf]);
                }
#ifdef RT_INFRARED
                res_out.ext_ghost_ir_tw.push_back(ghost_ir_tw[(size_t)k]);
                res_out.ext_ghost_ir_tmax.push_back(ghost_ir_tmax[(size_t)k]);
#endif
            }
        }
    } catch(...) {
        pack_ok_loc = 0;
    }

    int pack_ok_glob = 0;
    MPI_Allreduce(&pack_ok_loc, &pack_ok_glob, 1, MPI_INT, MPI_MIN, comm);
    if(!pack_ok_glob) {
        res_out = RtImplicitRegionResult{};
        return false;
    }

    double max_fl = 0.0;
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {max_fl = std::max(max_fl, floor_added[kf]);}
    res_out.valid           = true;
    res_out.used_warm_start = used_warm;
    res_out.substeps_taken  = total_substeps;
    res_out.pcg_iters       = total_pcg;
    res_out.max_rel_res     = max_rel_res;
    res_out.max_floor_frac  = max_fl;

    g_rt_imp_ctx.stat_calls++;
    g_rt_imp_ctx.stat_substeps  += (uint64_t)total_substeps;
    g_rt_imp_ctx.stat_pcg_iters += (uint64_t)total_pcg;
    g_rt_imp_ctx.stat_eval_ms   += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_eval0).count();
    return true;
}

/* Shared core payload shape validator called before ANY indexing in both collective validation
 * and local commit so malformed or under-sized result vectors can never read out of bounds. */
static bool rt_validate_core_result_shape_local(int ng, const RtImplicitRegionResult &res)
{
    if(!res.valid || ng < 0 || res.n_local_gas != ng || res.n_bands != N_RT_FREQ_BINS) {return false;}
    const size_t n = (size_t)ng;
    const size_t nb = (size_t)N_RT_FREQ_BINS;
    if(res.rad_e.size() != n * nb || res.rad_kappa.size() != n * nb ||
       res.u_new.size() != n || res.du_rt_cool.size() != n ||
       res.dv_rad.size() != n * 3u || res.dv_pred_cool.size() != n * 3u) {
        return false;
    }
#ifdef RT_EVOLVE_FLUX
    if(res.rad_flux.size() != n * nb * 3u) {return false;}
#endif
#ifdef RT_INFRARED
    if(res.t_dust.size() != n || res.t_rad.size() != n) {return false;}
#if defined(COOLING) && !defined(COOLING_OPERATOR_SPLIT)
    if(res.ir_pending.size() != n) {return false;}
#endif
#endif
#ifdef SINK_THERMALFEEDBACK
    if(res.sink_e_pend.size() != n) {return false;}
#endif
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
    if(res.delay_hii.size() != n) {return false;}
#endif
#ifdef COOL_MOLECFRAC_NONEQM
    if(res.f_mol.size() != n || res.f_mol_nh.size() != n) {return false;}
#endif
#ifdef COOLING
    if(res.mu_new.size() != n || res.temp_new.size() != n || res.gamma_new.size() != n) {return false;}
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
    if(res.u_anchor_new.size() != n) {return false;}
#endif
#endif
#if defined(EOS_GENERAL) && defined(EOS_CARRIES_YE)
    if(res.ye_new.size() != n) {return false;}
#endif
#if defined(COOLING) || defined(RT_CHEM_PHOTOION)
    if(res.ne_new.size() != n || res.hi_new.size() != n) {return false;}
#endif
#ifdef RT_CHEM_PHOTOION
    if(res.hii_new.size() != n) {return false;}
#ifdef RT_CHEM_PHOTOION_HE
    if(res.hei_new.size() != n || res.heii_new.size() != n || res.heiii_new.size() != n) {return false;}
#endif
#endif
    return true;
}

/* Shared local exterior-ghost return validator used by BOTH collective pre-commit validation
 * and local commit so the two checks can never drift apart. */
static bool rt_validate_ext_ghost_return_local(const RtImplicitRegionResult &res)
{
    const size_t n_ext = res.ext_ghost_idx.size();
    if(res.ext_ghost_dE.size() != n_ext * (size_t)N_RT_FREQ_BINS) {return false;}
#ifdef RT_INFRARED
    if(res.ext_ghost_ir_tw.size() != n_ext || res.ext_ghost_ir_tmax.size() != n_ext) {return false;}
#endif
    if(n_ext == 0u) {return true;}
    for(size_t k = 0; k < n_ext; k++) {
        const int j = res.ext_ghost_idx[k];
        const bool j_elig = (j >= 0 && j < N_gas && P[j].Type == 0 && (P[j].Mass > 0.0));
#ifdef RT_INFRARED
        const double dTE = res.ext_ghost_ir_tw[k];
        const double tmax = res.ext_ghost_ir_tmax[k];
        if(!std::isfinite(dTE) || !std::isfinite(tmax) || tmax < 0.0) {return false;}
        if(!j_elig && dTE != 0.0) {return false;}
#endif
        for(int b = 0; b < N_RT_FREQ_BINS; b++) {
            const double dE = res.ext_ghost_dE[k * (size_t)N_RT_FREQ_BINS + (size_t)b];
            if(!j_elig) {
                /* Never silently drop a non-zero (or non-finite) return to an ineligible/removed ghost. */
                if(!std::isfinite(dE) || dE != 0.0) {return false;}
                continue;
            }
#ifdef RT_EVOLVE_FLUX
            const double m_c = rt_ghost_flux_floor(CellP[j].Rad_Flux[b]);
            const double m_p = rt_ghost_flux_floor(CellP[j].Rad_Flux_Pred[b]);
#else
            const double m_c = (double)MIN_REAL_NUMBER, m_p = (double)MIN_REAL_NUMBER;
#endif
            if(!rt_ghost_debit_realizable((double)CellP[j].Rad_E_gamma[b],
                                          (double)CellP[j].Rad_E_gamma_Pred[b],
                                          m_c, m_p, dE)) {
                return false;
            }
        }
    }
    return true;
}

/* Collective pre-commit validation shared by standalone commit and multi-rank self-tests.
 * Prevents any single-rank local abort, exterior-ghost conserved/predicted M1 realizability
 * violation, or MPI divergence across ranks. */
[[maybe_unused]] static bool rt_implicit_validate_commit_collective(MPI_Comm comm, int nb_loc,
                                                                    const RtImplicitRegionResult &res)
{
    int loc_commit_ok = (rt_validate_core_result_shape_local(nb_loc, res) &&
                         rt_validate_ext_ghost_return_local(res)) ? 1 : 0;
    for(int g = 0; g < nb_loc && loc_commit_ok; g++) {
        if(!std::isfinite(res.u_new[(size_t)g]) || !(res.u_new[(size_t)g] > 0.0)) {loc_commit_ok = 0; break;}
#ifdef COOLING
        if(!std::isfinite(res.mu_new[(size_t)g]) || !(res.mu_new[(size_t)g] > 0.0) ||
           !std::isfinite(res.temp_new[(size_t)g]) || !(res.temp_new[(size_t)g] > 0.0) ||
           !std::isfinite(res.gamma_new[(size_t)g]) || !(res.gamma_new[(size_t)g] > 0.0)) {
            loc_commit_ok = 0; break;
        }
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
        if(!std::isfinite(res.u_anchor_new[(size_t)g]) || res.u_anchor_new[(size_t)g] < 0.0) {
            loc_commit_ok = 0; break;
        }
#endif
#endif
#if defined(EOS_GENERAL) && defined(EOS_CARRIES_YE)
        if(!std::isfinite(res.ye_new[(size_t)g]) ||
           res.ye_new[(size_t)g] < 0.0 || res.ye_new[(size_t)g] > 1.0) {
            loc_commit_ok = 0; break;
        }
#endif
#ifdef RT_CHEM_PHOTOION_HE
        if(!std::isfinite(res.hei_new[(size_t)g]) || res.hei_new[(size_t)g] < 0.0 ||
           !std::isfinite(res.heii_new[(size_t)g]) || res.heii_new[(size_t)g] < 0.0 ||
           !std::isfinite(res.heiii_new[(size_t)g]) || res.heiii_new[(size_t)g] < 0.0) {
            loc_commit_ok = 0; break;
        }
#endif
        for(int b = 0; b < N_RT_FREQ_BINS; b++) {
            const double e_b = res.rad_e[(size_t)g * (size_t)N_RT_FREQ_BINS + (size_t)b];
            if(!std::isfinite(e_b) || e_b < 0.0) {loc_commit_ok = 0; break;}
        }
        for(int d = 0; d < 3 && loc_commit_ok; d++) {
            if(!std::isfinite(res.dv_rad[(size_t)g * 3u + (size_t)d]) ||
               !std::isfinite(res.dv_pred_cool[(size_t)g * 3u + (size_t)d])) {loc_commit_ok = 0; break;}
        }
    }
    int glob_commit_ok = 0;
    MPI_Allreduce(&loc_commit_ok, &glob_commit_ok, 1, MPI_INT, MPI_LAND, comm);
    return (glob_commit_ok != 0);
}

/* ============================================================================
 * Standalone Classical Compact-Active-Set TRANSPORT_SUBCYCLE Accelerator
 * ============================================================================ */

bool rt_implicit_try_transport_subcycle_step(bool *did_cooling_out,
                                             bool (*skip_cell_fn)(int))
{
    if(did_cooling_out) {*did_cooling_out = false;}
#if !defined(RT_IMPLICIT_SCHUR) || !defined(TRANSPORT_SUBCYCLE) || !defined(RT_M1) || defined(BOX_SHEARING) || defined(COSMIC_RAY_FLUID) || defined(TWO_TEMPERATURE_PLASMA) || defined(GALSF_ISMDUSTCHEM_MODEL) || (defined(NUCLEAR_NETWORK) && defined(COOLING) && !defined(TRANSPORT_SUBCYCLE_COOLING)) || (defined(COOLING) && defined(COOLING_SOLVE_IN_HOST_LIBRARY)) || (defined(GALSF_RESOLVEDISM_PHOTOION_PER_DIRECTION) && defined(RT_CHEM_PHOTOION) && (!defined(COOLING) || (defined(COOL_GRACKLE) && !(COOL_GRACKLE_CHEMISTRY > 0))))
    (void)skip_cell_fn;
    return false;
#else
    if(All.Transport_Subcycle_N <= 1) {return false;}
    const bool is_comov = (All.ComovingIntegrationOn != 0);
    const double a_now = (double)All.cf_atime;
    const double H_now = (double)All.cf_hubble_a;
    if(is_comov && (!std::isfinite(a_now) || !(a_now > 0.0) || !std::isfinite(H_now))) {return false;}

    std::vector<int> act_gas;
    int n_skipped_loc = 0;
    int bad_bin_loc = 0;
    int inelig_cool_loc = 0;
    try {
        act_gas.reserve(ActiveParticleList.size());
    } catch(...) {
        bad_bin_loc = 1;
    }
    uint64_t bin_mask_loc = 0ULL;
    double dt_min_loc = 1.0e300, dt_max_loc = 0.0;
    double com_loc[4] = {0.0, 0.0, 0.0, 0.0};
    for(int i : ActiveParticleList) {
        if(bad_bin_loc) {break;}
        if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
        if(skip_cell_fn && skip_cell_fn(i)) {n_skipped_loc++; continue;}
        /* Match cooling_parent_routine() cell-eligibility filters exactly: if any active cell
         * is a solid, dark-fluid, effective-EOS star-forming cell, or delayed-cooling SN cell,
         * decline cleanly to native TRANSPORT_SUBCYCLE + cooling_parent_routine() so special-case
         * thermal/IR-pending handling is never bypassed. */
#ifdef HYDRO_MULTIFLUID_DM
        if(P[i].FluidType == FLUID_DM) {inelig_cool_loc = 1; continue;}
#endif
#ifdef EOS_TYPES_DEFAULTGAS_AND_SOLIDS
        if(eos_branch_of(CellP[i].CompositionType) != EOS_BRANCH_NONE) {inelig_cool_loc = 1; continue;}
#endif
#ifdef GALSF_EFFECTIVE_EQS
        if((CellP[i].Density * All.cf_a3inv > All.PhysDensThresh) &&
           ((All.ComovingIntegrationOn == 0) || (CellP[i].Density >= All.OverDensThresh))) {
            inelig_cool_loc = 1;
            continue;
        }
#endif
#ifdef GALSF_FB_TURNOFF_COOLING
        if(CellP[i].DelayTimeCoolingSNe > 0) {inelig_cool_loc = 1; continue;}
#endif
        const double dti = get_particle_timestep_in_physical(i, P);
        if(!(dti > 0.0) || !std::isfinite(dti)) {continue;}
        const int tb = (int)P[i].TimeBin;
        if(tb < 0 || tb >= 64) {bad_bin_loc = 1; continue;}
        try {
            act_gas.push_back(i);
        } catch(...) {
            bad_bin_loc = 1;
            break;
        }
        bin_mask_loc |= (1ULL << (unsigned)tb);
        if(dti < dt_min_loc) {dt_min_loc = dti;}
        if(dti > dt_max_loc) {dt_max_loc = dti;}
        com_loc[0] += (double)P[i].Mass * (double)P[i].Pos[0];
        com_loc[1] += (double)P[i].Mass * (double)P[i].Pos[1];
        com_loc[2] += (double)P[i].Mass * (double)P[i].Pos[2];
        com_loc[3] += (double)P[i].Mass;
    }

    int loc_ns[4] = {(int)act_gas.size(), n_skipped_loc, bad_bin_loc, inelig_cool_loc};
    int glob_ns[4] = {0, 0, 0, 0};
    MPI_Allreduce(loc_ns, glob_ns, 4, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if(glob_ns[2] != 0 || glob_ns[3] != 0) {return false;}
    const int n_glob = glob_ns[0];
    if(n_glob == 0 && glob_ns[1] > 0) {
#ifdef COOLING
        if(did_cooling_out) {*did_cooling_out = true;}
#endif
        return true;
    }
    if(n_glob <= 0 || n_glob > RT_IMP_MAX_CORE_GAS) {return false;}

    /* Strict uniform-active-timebin contract (matches docs & preserves exact cross-face flux
     * duration; mixed-timebin steps cleanly fall back to native TRANSPORT_SUBCYCLE). */
    uint64_t bin_mask_glob = 0ULL;
    MPI_Allreduce(&bin_mask_loc, &bin_mask_glob, 1, MPI_UINT64_T, MPI_BOR, MPI_COMM_WORLD);
    int n_active_bins = 0;
    for(int b = 0; b < 64; b++) {
        if((bin_mask_glob & (1ULL << (unsigned)b)) != 0ULL) {n_active_bins++;}
    }
    if(n_active_bins != 1) {return false;}

    double dt_min_g = 0.0, dt_max_g = 0.0;
    MPI_Allreduce(&dt_min_loc, &dt_min_g, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&dt_max_loc, &dt_max_g, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if(!(dt_min_g > 0.0) || (dt_max_g - dt_min_g) > 1.0e-9 * dt_max_g) {return false;}
    /* Conservative policy cap on cosmological scale-factor variation across a single macro-step
     * (native TRANSPORT_SUBCYCLE also holds cf_atime fixed across the step). */
    if(is_comov && std::fabs(H_now * dt_max_g) > RT_IMP_MAX_COMOV_HDT) {return false;}

    double com_g[4] = {0.0, 0.0, 0.0, 0.0};
    MPI_Allreduce(com_loc, com_g, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    const double x_ctr[3] = {
        (com_g[3] > 0.0) ? (com_g[0] / com_g[3]) : 0.0,
        (com_g[3] > 0.0) ? (com_g[1] / com_g[3]) : 0.0,
        (com_g[3] > 0.0) ? (com_g[2] / com_g[3]) : 0.0
    };
    const int nb_loc = (int)act_gas.size();
    double r_max_loc = 0.0;
    std::vector<double> u_hyd_end;
    int uh_ok_loc = 1;
    try {
        u_hyd_end.assign((size_t)nb_loc, 0.0);
    } catch(...) {
        uh_ok_loc = 0;
    }
    int uh_ok_glob = 0;
    MPI_Allreduce(&uh_ok_loc, &uh_ok_glob, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!uh_ok_glob) {return false;}
    for(int g = 0; g < nb_loc; g++) {
        const int i = act_gas[(size_t)g];
        double dx = (double)P[i].Pos[0] - x_ctr[0];
        double dy = (double)P[i].Pos[1] - x_ctr[1];
        double dz = (double)P[i].Pos[2] - x_ctr[2];
        rt_wrap_delta(dx, dy, dz);
        const double r = sqrt(dx*dx + dy*dy + dz*dz);
        if(r > r_max_loc) {r_max_loc = r;}
        double du_h = 0.0;
#if defined(COOLING) && !defined(COOLING_OPERATOR_SPLIT)
        if(CellP[i].CoolingIsOperatorSplitThisTimestep == 0) {
            double du_h_rate = (double)CellP[i].DtInternalEnergy;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            /* Match do_the_cooling_for_particle_dt(): include MFV gravitational mass-flux work rate */
            Vec3<MyDouble> grav_acc = All.cf_a2inv * P[i].GravAccel;
#ifdef PMGRID
            grav_acc += All.cf_a2inv * P[i].GravPM;
#endif
            du_h_rate += All.cf_atime * dot(CellP[i].GravWorkTerm, grav_acc);
#endif
            du_h = du_h_rate * dt_max_g;
        }
#endif
        /* Pass signed hydro work endpoint unfloored so scratch cooling receives the exact signed
         * DtInternalEnergy + MFV GravWorkTerm rate and applies cooling.cc's native safeguards. */
        u_hyd_end[(size_t)g] = (double)CellP[i].InternalEnergy + du_h;
    }
    double r_max_g = 0.0;
    MPI_Allreduce(&r_max_loc, &r_max_g, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    /* Standalone TRANSPORT_SUBCYCLE runs AFTER the native hydro pass, which ALREADY applied
     * gas-side radiation pressure momentum (HydroAccel) and work (DtInternalEnergy). Pass
     * apply_rad_pressure = false so radiation pressure is never double-applied! */
    RtImplicitRegionResult res{};
    const bool ok = rt_implicit_solve_region_collective(
        MPI_COMM_WORLD, 0ULL, RT_IMPLICIT_MODE_SCHUR_PCG, /*is_modeb=*/false,
        /*allow_explicit_fallback=*/true, /*allow_nonfatal_probe=*/false,
        dt_max_g, x_ctr, r_max_g,
        act_gas.empty() ? nullptr : act_gas.data(), nb_loc,
        nullptr, nullptr,
        u_hyd_end.empty() ? nullptr : u_hyd_end.data(),
        nullptr, 0, res, nullptr, 0, /*apply_rad_pressure=*/false);
    if(!ok || !res.valid) {return false;}

    /* Collective pre-commit validation (prevents any single-rank local abort, exterior-ghost
     * conserved/predicted M1 realizability violation, or MPI divergence). */
    if(!rt_implicit_validate_commit_collective(MPI_COMM_WORLD, nb_loc, res)) {return false;}

    if(!rt_implicit_apply_region_commit(act_gas.empty() ? nullptr : act_gas.data(), nb_loc,
                                        &res, nullptr, 0.0, nullptr)) {
        endrun(90009003);
    }
    std::atomic<int> any_vel_changed(0);
    rt_host_par_for(nb_loc, [&](int g) {
        const int i = act_gas[(size_t)g];
        if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) {return;}
        const double u_n = std::max((double)All.MinEgySpec, res.u_new[(size_t)g]);
        CellP[i].InternalEnergy     = (MyFloat)u_n;
        CellP[i].InternalEnergyPred = (MyFloat)u_n;
#if defined(COOLING) && !defined(COOLING_OPERATOR_SPLIT)
        if(CellP[i].CoolingIsOperatorSplitThisTimestep == 0) {
            CellP[i].DtInternalEnergy = 0;
        }
#endif
#ifdef COOLING
        /* Restore full converged thermodynamic cache (Ne, HI, MeanMolecularWeight, Temperature,
         * Gamma, u_anchor) together before set_eos_pressure() so EOS_SUBSTELLAR_ISM evaluates at
         * the converged scratch state rather than extrapolating from stale pre-step anchors. */
        CellP[i].Ne                  = (MyFloat)res.ne_new[(size_t)g];
        CellP[i].HI                  = (MyFloat)res.hi_new[(size_t)g];
        CellP[i].MeanMolecularWeight = (MyFloat)res.mu_new[(size_t)g];
        CellP[i].Temperature         = (MyFloat)res.temp_new[(size_t)g];
        CellP[i].Gamma               = (MyFloat)res.gamma_new[(size_t)g];
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
        CellP[i].u_anchor            = (MyFloat)res.u_anchor_new[(size_t)g];
#endif
#endif
#if defined(EOS_GENERAL) && defined(EOS_CARRIES_YE)
        CellP[i].Ye = (MyFloat)res.ye_new[(size_t)g];
#endif
        /* Apply emission/absorption velocity & momentum recoil captured in res.dv_rad (from both
         * rt_update_driftkick and cooling, in cooling and cooling-free builds alike) and keep
         * cooling-only VelPred recoil separate in res.dv_pred_cool to match native scaling exactly. */
        bool vel_changed = false;
        for(int d = 0; d < 3; d++) {
            const double dv_d = res.dv_rad[(size_t)g * 3u + (size_t)d];
            if(dv_d != 0.0) {
                P[i].Vel[d] += dv_d;
                P[i].dp[d]  += (MyDouble)P[i].Mass * dv_d;
                vel_changed = true;
            }
            const double dvp_d = res.dv_pred_cool[(size_t)g * 3u + (size_t)d];
            if(dvp_d != 0.0) {
                CellP[i].VelPred[d] += dvp_d;
            }
        }
        if(vel_changed) {
            any_vel_changed.store(1, std::memory_order_relaxed);
#if defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
            host_walk_shadow_update_particle(i);
#endif
        }
        set_eos_pressure(i, P, CellP);
    });
    if(any_vel_changed.load(std::memory_order_relaxed) != 0 && nb_loc > 0) {
        gpu_step_sidx_raise_motion(act_gas.data(), nb_loc);
    }

    g_rt_imp_ctx.stat_tsub_calls++;
#ifdef COOLING
    if(did_cooling_out) {*did_cooling_out = true;}
#endif
    return true;
#endif
}

bool rt_implicit_check_crosscut_feasible(int n_bands,
                                      const double *rad_e_cross_band_glob,
                                      double m_gas_committed_glob,
                                      const double *e_rad_committed_glob)
{
#if defined(RT_EVOLVE_ENERGY)
    if(!rad_e_cross_band_glob || n_bands <= 0) {return true;}
    bool any_pos = false;
    for(int b = 0; b < n_bands; b++) {
        const double c_b = rad_e_cross_band_glob[b];
        if(!std::isfinite(c_b)) {return false;}
        if(c_b > 0.0) {any_pos = true;}
        else if(c_b < 0.0) {
            if(!e_rad_committed_glob || !std::isfinite(e_rad_committed_glob[b]) ||
               !(e_rad_committed_glob[b] > 1.0e-30) || (e_rad_committed_glob[b] + c_b < 0.0)) {
                return false;
            }
        }
    }
    if(any_pos && !(m_gas_committed_glob > 1.0e-30 && std::isfinite(m_gas_committed_glob))) {return false;}
#else
    (void)n_bands; (void)rad_e_cross_band_glob; (void)m_gas_committed_glob; (void)e_rad_committed_glob;
#endif
    return true;
}

bool rt_implicit_apply_region_commit(const int *p_idx, int ng,
                                  const RtImplicitRegionResult *rt_res,
                                  const double *rad_e_cross_band_glob,
                                  double m_gas_committed_glob,
                                  const double *e_rad_committed_glob)
{
#if defined(RT_EVOLVE_ENERGY)
    if(rt_res != nullptr && rt_res->valid) {
        if(!rt_validate_core_result_shape_local(ng, *rt_res) ||
           !rt_validate_ext_ghost_return_local(*rt_res)) {
            return false;
        }
    }
#endif
    if(ng <= 0 && !(rt_res != nullptr && rt_res->valid && !rt_res->ext_ghost_idx.empty())) {return true;}
    if(ng > 0 && !p_idx) {return false;}

#if defined(RT_EVOLVE_ENERGY)
    const bool has_rt = (rt_res != nullptr && rt_res->valid && rt_res->n_local_gas == ng &&
                         rt_res->n_bands == N_RT_FREQ_BINS);
    const bool has_credit = (rad_e_cross_band_glob != nullptr);
    if(has_credit && !rt_implicit_check_crosscut_feasible(N_RT_FREQ_BINS, rad_e_cross_band_glob,
                                                       m_gas_committed_glob, e_rad_committed_glob)) {
        return false;
    }

    bool any_pos = false;
    if(has_credit) {
        for(int b = 0; b < N_RT_FREQ_BINS; b++) {if(rad_e_cross_band_glob[b] > 0.0) {any_pos = true;}}
    }

    for(int g = 0; g < ng; g++) {
        const int i = p_idx[g];
        if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
        const double wm = any_pos ? ((double)P[i].Mass / m_gas_committed_glob) : 0.0;
        for(int b = 0; b < N_RT_FREQ_BINS; b++) {
            const double e0 = has_rt ? rt_res->rad_e[(size_t)g * (size_t)N_RT_FREQ_BINS + (size_t)b]
                                     : (double)CellP[i].Rad_E_gamma[b];
            double dE = 0.0;
            if(has_credit) {
                const double c_b = rad_e_cross_band_glob[b];
                if(c_b > 0.0) {dE = wm * c_b;}
                else if(c_b < 0.0) {dE = (e0 / e_rad_committed_glob[b]) * c_b;}
            }
            const double e_new = e0 + dE;
            if(!std::isfinite(e_new) || e_new < 0.0) {return false;}
        }
    }

    rt_host_par_for(ng, [&](int g) {
        const int i = p_idx[g];
        if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) {return;}
        const double wm = any_pos ? ((double)P[i].Mass / m_gas_committed_glob) : 0.0;
        for(int b = 0; b < N_RT_FREQ_BINS; b++) {
            const double e0 = has_rt ? rt_res->rad_e[(size_t)g * (size_t)N_RT_FREQ_BINS + (size_t)b]
                                     : (double)CellP[i].Rad_E_gamma[b];
            double dE = 0.0;
            if(has_credit) {
                const double c_b = rad_e_cross_band_glob[b];
                if(c_b > 0.0) {dE = wm * c_b;}
                else if(c_b < 0.0) {dE = (e0 / e_rad_committed_glob[b]) * c_b;}
            }
            const double e_new = e0 + dE;
            CellP[i].Rad_E_gamma[b]      = (MyFloat)e_new;
            CellP[i].Rad_E_gamma_Pred[b] = (MyFloat)e_new;
            CellP[i].Dt_Rad_E_gamma[b]   = 0;
#ifdef RT_INJECT_PHOTONS_DISCRETELY
            CellP[i].Rad_Je[b]           = 0;
#endif
            if(has_rt) {CellP[i].Rad_Kappa[b] = (MyFloat)rt_res->rad_kappa[(size_t)g * (size_t)N_RT_FREQ_BINS + (size_t)b];}
#ifdef RT_EVOLVE_FLUX
            for(int d = 0; d < 3; d++) {
                if(has_rt) {CellP[i].Rad_Flux[b][d] = (MyFloat)rt_res->rad_flux[((size_t)g * (size_t)N_RT_FREQ_BINS + (size_t)b) * 3u + (size_t)d];}
                CellP[i].Rad_Flux_Pred[b][d] = CellP[i].Rad_Flux[b][d];
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                CellP[i].Dt_Rad_Flux[b][d]   = 0;
#endif
            }
#endif
        }
#ifdef RT_INFRARED
        if(has_rt) {
            CellP[i].Dust_Temperature      = (MyFloat)rt_res->t_dust[(size_t)g];
            CellP[i].Radiation_Temperature = (MyFloat)rt_res->t_rad[(size_t)g];
            CellP[i].Dt_Rad_E_gamma_T_weighted_IR = 0;
#if defined(COOLING) && !defined(COOLING_OPERATOR_SPLIT)
            if(g < (int)rt_res->ir_pending.size()) {
                CellP[i].InternalEnergy_FromIR_Pending = (MyFloat)rt_res->ir_pending[(size_t)g];
            }
#endif
        }
#endif
#ifdef SINK_THERMALFEEDBACK
        if(has_rt && g < (int)rt_res->sink_e_pend.size()) {CellP[i].Injected_Sink_Energy = (MyFloat)rt_res->sink_e_pend[(size_t)g];}
#endif
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
        if(has_rt && g < (int)rt_res->delay_hii.size()) {CellP[i].DelayTimeHII = (MyFloat)rt_res->delay_hii[(size_t)g];}
#endif
#ifdef COOL_MOLECFRAC_NONEQM
        if(has_rt && g < (int)rt_res->f_mol.size() && g < (int)rt_res->f_mol_nh.size()) {
            CellP[i].MolecularMassFraction             = (MyFloat)rt_res->f_mol[(size_t)g];
            CellP[i].MolecularMassFraction_perNeutralH = (MyFloat)rt_res->f_mol_nh[(size_t)g];
        }
#endif
#ifdef RT_CHEM_PHOTOION
        if(has_rt) {
            const double ne_new = rt_res->ne_new[(size_t)g];
            CellP[i].HII = (MyFloat)rt_res->hii_new[(size_t)g];
            CellP[i].HI  = (MyFloat)rt_res->hi_new[(size_t)g];
            CellP[i].Ne  = (MyFloat)ne_new;
#ifdef RT_CHEM_PHOTOION_HE
            if(g < (int)rt_res->hei_new.size() && g < (int)rt_res->heii_new.size() && g < (int)rt_res->heiii_new.size()) {
                CellP[i].HeI   = (MyFloat)rt_res->hei_new[(size_t)g];
                CellP[i].HeII  = (MyFloat)rt_res->heii_new[(size_t)g];
                CellP[i].HeIII = (MyFloat)rt_res->heiii_new[(size_t)g];
            }
#endif
#ifdef COOLING
            const double mu_old = std::max(1.0e-6, (double)CellP[i].MeanMolecularWeight);
            double mu_new = 4.0 / (1.0 + 3.0 * HYDROGEN_MASSFRAC + 4.0 * HYDROGEN_MASSFRAC * std::max(0.0, ne_new));
            if(g < (int)rt_res->mu_new.size() && std::isfinite(rt_res->mu_new[(size_t)g]) && rt_res->mu_new[(size_t)g] > 0.0) {
                mu_new = rt_res->mu_new[(size_t)g];
            }
            if(std::isfinite(mu_new) && mu_new > 0.0) {
                CellP[i].MeanMolecularWeight = (MyFloat)mu_new;
                if(g < (int)rt_res->temp_new.size() && std::isfinite(rt_res->temp_new[(size_t)g]) && rt_res->temp_new[(size_t)g] > 0.0) {
                    CellP[i].Temperature = (MyFloat)rt_res->temp_new[(size_t)g];
                } else {
                    CellP[i].Temperature = (MyFloat)((double)CellP[i].Temperature * (mu_new / mu_old));
                }
            }
            if(g < (int)rt_res->gamma_new.size() && std::isfinite(rt_res->gamma_new[(size_t)g]) && rt_res->gamma_new[(size_t)g] > 0.0) {
                CellP[i].Gamma = (MyFloat)rt_res->gamma_new[(size_t)g];
            }
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
            if(g < (int)rt_res->u_anchor_new.size() && std::isfinite(rt_res->u_anchor_new[(size_t)g]) && rt_res->u_anchor_new[(size_t)g] >= 0.0) {
                CellP[i].u_anchor = (MyFloat)rt_res->u_anchor_new[(size_t)g];
            }
#endif
#endif
        }
#endif
#if defined(EOS_GENERAL) && defined(EOS_CARRIES_YE)
        if(has_rt && g < (int)rt_res->ye_new.size() && std::isfinite(rt_res->ye_new[(size_t)g]) &&
           rt_res->ye_new[(size_t)g] >= 0.0 && rt_res->ye_new[(size_t)g] <= 1.0) {
            CellP[i].Ye = (MyFloat)rt_res->ye_new[(size_t)g];
        }
#endif
        rt_eddington_update_calculation(i, P, CellP);
    });

    if(has_rt && !rt_res->ext_ghost_idx.empty()) {
        const size_t n_ext = rt_res->ext_ghost_idx.size();
        for(size_t k = 0; k < n_ext; k++) {
            const int j = rt_res->ext_ghost_idx[k];
            if(j < 0 || j >= N_gas || P[j].Type != 0 || !(P[j].Mass > 0.0)) {continue;}
#ifdef RT_INFRARED
            /* Apply paired IR radiation-temperature update from signed T-weighted exchange BEFORE
             * mutating Rad_E_gamma. Extends native rt_update_driftkick's advection update to also
             * cover zero-net-energy mixed-temperature exchanges and to cap T_new strictly at
             * max(T0_ir, max_incoming_donor_T) so opposite-sign cancellation (dE/dTE > T_donor)
             * cannot overshoot the hottest donor, while keeping native get_min_allowed_dustIRrad_temperature(). */
            bool ir_temp_updated = false;
            const double e0_ir = (double)CellP[j].Rad_E_gamma[RT_FREQ_BIN_INFRARED];
            const double dE_ir = rt_res->ext_ghost_dE[k * (size_t)N_RT_FREQ_BINS + (size_t)RT_FREQ_BIN_INFRARED];
            const double dTE_ir = rt_res->ext_ghost_ir_tw[k];
            const double T0_ir = (double)CellP[j].Radiation_Temperature;
            if((dE_ir != 0.0 || dTE_ir != 0.0) && T0_ir > 0.0 && std::isfinite(dTE_ir)) {
                const double T_min = std::max(get_min_allowed_dustIRrad_temperature(), (double)MIN_REAL_NUMBER);
                const double T_max = std::max(T0_ir, rt_res->ext_ghost_ir_tmax[k]);
                double rfac = 1.0;
                if(e0_ir > 0.0) {
                    if(dE_ir < -0.5 * e0_ir) {rfac = 0.5 * e0_ir / std::fabs(dE_ir);}
                    else if(dE_ir > 0.5 * e0_ir) {rfac = 0.5 * e0_ir / dE_ir;}
                }
                const double dE_f = dE_ir * rfac;
                const double dTE_f = dTE_ir * rfac;
                double T_new = (e0_ir + dE_f) / ((double)MIN_REAL_NUMBER + std::max(0.0, e0_ir / T0_ir + dTE_f));
                T_new = std::max(T_min, std::min(T_max, T_new));
                if(std::isfinite(T_new) && T_new > 0.0) {
                    CellP[j].Radiation_Temperature = (MyFloat)T_new;
                    ir_temp_updated = true;
                }
            }
#endif
            for(int b = 0; b < N_RT_FREQ_BINS; b++) {
                const double dE = rt_res->ext_ghost_dE[k * (size_t)N_RT_FREQ_BINS + (size_t)b];
                /* Negative debits were strictly validated above to stay >= max(MIN_REAL_NUMBER, |F|/c_r),
                 * so std::max(MIN_REAL_NUMBER, ...) preserves the zero-band positivity floor without
                 * ever masking an overdraft. */
                CellP[j].Rad_E_gamma[b]      = (MyFloat)std::max((double)MIN_REAL_NUMBER, (double)CellP[j].Rad_E_gamma[b] + dE);
                CellP[j].Rad_E_gamma_Pred[b] = (MyFloat)std::max((double)MIN_REAL_NUMBER, (double)CellP[j].Rad_E_gamma_Pred[b] + dE);
            }
#ifdef RT_INFRARED
            if(ir_temp_updated) {
                CellP[j].Rad_Kappa[RT_FREQ_BIN_INFRARED] = (MyFloat)rt_kappa(j, RT_FREQ_BIN_INFRARED, P, CellP);
            }
#endif
            rt_eddington_update_calculation(j, P, CellP);
        }
    }
#else
    (void)rt_res; (void)rad_e_cross_band_glob; (void)m_gas_committed_glob; (void)e_rad_committed_glob;
#endif
    return true;
}


#ifdef RT_IMPLICIT_SCHUR_SELF_TEST
bool rt_implicit_schur_self_test_all(MPI_Comm comm)
{
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    bool all_ok = true;
    RtImpDevWs &ws = g_rt_imp_ctx.ws;
    GIZMO_GPU_ENSURE_ALL_FRESH();

    /* Rank-local Tests A-H run inside try/catch + collective status check so no single-rank
     * std::bad_alloc can unwind before Test I's collective MPI_Allreduce calls. */
    try {
    /* Test A: GPU TeamPolicy multi-band Schur-PCG exact antisymmetric conservation (|dE| < 1e-13) */
    bool test_a_ready = false;
    {
        bool cons_ok = false;
        int iters_u = 0;
        double r_res = 1.0, max_rel_dE = 1.0, sum_dtE0 = 0.0;
        const int nc = 64;
        if(ws.ensure_cells(nc, nc, 1)) {
            struct particle_data *Ps = ws.h_P_sub.data();
            struct gas_cell_data *Cs = ws.h_C_sub.data();
            std::memset(Ps, 0, (size_t)nc * sizeof(struct particle_data));
            std::memset(Cs, 0, (size_t)nc * sizeof(struct gas_cell_data));
            for(int i = 0; i < nc; i++) {
                const int ix = i % 4, iy = (i / 4) % 4, iz = i / 16;
                Ps[i].Type = 0; Ps[i].ID = (MyIDType)(1000 + i); Ps[i].Mass = 1.0e-4;
                Ps[i].Pos[0] = 0.01 * ((double)ix + 0.05 * ((i * 7) % 5));
                Ps[i].Pos[1] = 0.01 * ((double)iy + 0.05 * ((i * 11) % 5));
                Ps[i].Pos[2] = 0.01 * ((double)iz + 0.05 * ((i * 13) % 5));
                Ps[i].KernelRadius = 0.025; Ps[i].NumNgb = 32.0; Ps[i].DrkernNgbFactor = 1.0;
                Cs[i].Mass = Ps[i].Mass; Cs[i].Density = 100.0; Cs[i].InternalEnergy = 50.0;
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    Cs[i].Rad_E_gamma[kf] = (i == 0) ? 10.0 : 0.1;
                    Cs[i].Rad_E_gamma_Pred[kf] = Cs[i].Rad_E_gamma[kf];
                    Cs[i].Rad_Kappa[kf] = 5.0;
                    Cs[i].ET[kf].set_isotropic(1.0 / 3.0);
                }
            }
            RtImpCsrGraph gr{};
            if(rt_build_csr_graph(Ps, nc, nc, gr)) {
                const size_t nnz = gr.col_idx.size();
                if(ws.ensure_edges(nnz, false)) {
                    rt_copy_h2d(ws.d_P_sub, Ps, (size_t)nc);
                    rt_copy_h2d(ws.d_C_sub, Cs, (size_t)nc);
                    rt_copy_h2d(ws.d_row_ptr, gr.row_ptr.data(), (size_t)(nc + 1));
                    rt_copy_h2d(ws.d_col_idx, gr.col_idx.data(), nnz);
                    std::vector<double> z_bsrc((size_t)N_RT_FREQ_BINS * (size_t)nc, 0.0);
                    rt_copy_h2d(ws.d_band_src, z_bsrc.data(), z_bsrc.size());

                    rt_recompute_compact_density_nvt_dev(ws.d_P_sub, ws.d_C_sub, nc, ws.d_row_ptr, ws.d_col_idx);
                    rt_precompute_csr_edge_geom_dev(ws.d_P_sub, ws.d_C_sub, nc, ws.d_row_ptr, ws.d_col_idx,
                                                    ws.d_edge_A, ws.d_edge_inv_r, ws.d_edge_nx, ws.d_edge_ny, ws.d_edge_nz);
                    test_a_ready = true;
                    const double dt_test = 1.0e-5;
                    rt_schur_assemble_dev(ws, nc, nc, nnz, dt_test);
                    const bool ok_s = rt_schur_solve_and_commit_dev(ws, nc, nc, nnz, dt_test, false, false,
                                                                    RT_IMP_PCG_MAX_IT, iters_u, r_res);
                    rt_copy_d2h(Cs, ws.d_C_sub, (size_t)nc);
                    max_rel_dE = 0.0;
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        double sum_dtE = 0.0, e_tot_test = 0.0;
                        for(int i = 0; i < nc; i++) {
                            sum_dtE    += (double)Cs[i].Dt_Rad_E_gamma[kf];
                            e_tot_test += (double)Cs[i].Rad_E_gamma[kf];
                        }
                        if(kf == 0) {sum_dtE0 = sum_dtE;}
                        const double rel = std::fabs(sum_dtE * dt_test) / std::max(1.0e-30, e_tot_test);
                        if(rel > max_rel_dE) {max_rel_dE = rel;}
                    }
                    cons_ok = ok_s && (max_rel_dE < 1.0e-13);
                }
            }
        }
        if(!cons_ok) {all_ok = false;}
        if(rank == 0) {
            printf("RT_IMPLICIT_SCHUR_UNIT_CONSERVATION ok=%d iters=%d res=%.3e sum_dtE=%.3e rel_dE=%.3e\n",
                   cons_ok ? 1 : 0, iters_u, r_res, sum_dtE0, max_rel_dE);
        }
    }

    /* Test B: Pre-kick negative cross-cut feasibility guard MUST reject overdraft */
    {
        double cc_bad[N_RT_FREQ_BINS] = {0.0}, e_av[N_RT_FREQ_BINS] = {0.0};
        for(int b = 0; b < N_RT_FREQ_BINS; b++) {e_av[b] = 1.0;}
        cc_bad[0] = -1.5;
        const bool reject_ok = !rt_implicit_check_crosscut_feasible(N_RT_FREQ_BINS, cc_bad, 1.0, e_av);
        cc_bad[0] = -0.5;
        const bool pass_ok   =  rt_implicit_check_crosscut_feasible(N_RT_FREQ_BINS, cc_bad, 1.0, e_av);
        if(!(reject_ok && pass_ok)) {all_ok = false;}
        if(rank == 0) {printf("RT_IMPLICIT_SCHUR_UNIT_CROSSCUT_FEAS ok=%d\n", (reject_ok && pass_ok) ? 1 : 0);}
    }

    /* Test C: Corrupted warm-start + forced tight PCG cap MUST fail residual guard */
    {
        bool guard_caught = false;
        double r_res = 0.0;
        const int nc = 64;
        if(test_a_ready && ws.h_P_sub.size() >= (size_t)nc) {
            std::vector<double> corrupt_warm((size_t)N_RT_FREQ_BINS * (size_t)nc, 1.0e18);
            rt_copy_h2d(ws.d_warm_u, corrupt_warm.data(), corrupt_warm.size());
            RtImpCsrGraph gr{};
            if(rt_build_csr_graph(ws.h_P_sub.data(), nc, nc, gr) && gr.col_idx.size() <= ws.cap_col_idx) {
                int iters_u = 0;
                rt_schur_assemble_dev(ws, nc, nc, gr.col_idx.size(), 1.0e-5);
                const bool ok_corrupt = rt_schur_solve_and_commit_dev(ws, nc, nc, gr.col_idx.size(), 1.0e-5, true, false,
                                                                      1, iters_u, r_res);
                guard_caught = (!ok_corrupt && r_res > 0.05);
            }
        }
        if(!guard_caught) {all_ok = false;}
        if(rank == 0) {printf("RT_IMPLICIT_SCHUR_UNIT_GUARD_REJECT ok=%d r_res=%.3e\n", guard_caught ? 1 : 0, r_res);}
    }

    /* Test D: End-to-end GPU rt_run_explicit_fct_segment_dev() multi-level conservation across a 2:1 stride interface
     * with exterior ghosts + negative unpaired one-sided gather control */
    {
        bool mlev_ok = false;
        int ns = 0;
        double dt_min_fine = 1.0e30, dt_max_coarse = 0.0, max_rel_pos = 1.0, max_ghost_abs = 0.0, rel_neg = 0.0;
        const int nc = 64, ng = 8, ntot = nc + ng;
        if(ws.ensure_cells(nc, ntot, 1)) {
        struct particle_data *Ps = ws.h_P_sub.data();
        struct gas_cell_data *Cs = ws.h_C_sub.data();
        std::memset(Ps, 0, (size_t)ntot * sizeof(struct particle_data));
        std::memset(Cs, 0, (size_t)ntot * sizeof(struct gas_cell_data));
        static const double x_grid[4] = {0.00, 0.01, 0.09, 0.25};
        static const double h_grid[4] = {0.014, 0.014, 0.112, 0.224};
        static const double r_grid[4] = {4.0e-10, 4.0e-10, 7.8e-13, 9.75e-14};
        for(int i = 0; i < ntot; i++) {
            Ps[i].Type = 0; Ps[i].ID = (MyIDType)(2000 + i); Ps[i].Mass = 1.0e-16;
            if(i < nc) {
                const int ix = i % 4, iy = (i / 4) % 4, iz = i / 16;
                Ps[i].Pos[0] = x_grid[ix]; Ps[i].Pos[1] = 0.01 * (double)iy; Ps[i].Pos[2] = 0.01 * (double)iz;
                Ps[i].KernelRadius = h_grid[ix]; Ps[i].NumNgb = 32.0; Ps[i].DrkernNgbFactor = 1.0;
                Cs[i].Density = r_grid[ix];
            } else {
                const int gidx = i - nc;
                Ps[i].Pos[0] = 0.40; Ps[i].Pos[1] = 0.01 * (double)(gidx % 4); Ps[i].Pos[2] = 0.01 * (double)(gidx / 4);
                Ps[i].KernelRadius = 0.224; Ps[i].NumNgb = 32.0; Ps[i].DrkernNgbFactor = 1.0;
                Cs[i].Density = 9.75e-14;
            }
            Cs[i].Mass = Ps[i].Mass;
            Cs[i].InternalEnergy = 50.0; Cs[i].InternalEnergyPred = 50.0; Cs[i].ConditionNumber = 1.0;
#ifdef RT_INFRARED
            Cs[i].Radiation_Temperature = 2.73; Cs[i].Dust_Temperature = 2.73;
#endif
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                Cs[i].Rad_E_gamma[kf]      = (i < nc && (i % 4) == 2) ? (10.0 + (double)kf) : (0.05 + 0.02 * (double)kf);
                Cs[i].Rad_E_gamma_Pred[kf] = Cs[i].Rad_E_gamma[kf];
                Cs[i].Rad_Kappa[kf]        = 0.0;
#ifdef RT_EVOLVE_FLUX
                Cs[i].Rad_Flux[kf][0]      = (MyFloat)(0.9 * C_LIGHT_CODE_REDUCED * (double)Cs[i].Rad_E_gamma[kf]);
                Cs[i].Rad_Flux_Pred[kf][0] = Cs[i].Rad_Flux[kf][0];
#endif
#ifdef RT_FLUXLIMITER
                Cs[i].Rad_Flux_Limiter[kf] = 1.0;
#endif
                Cs[i].ET[kf].set_isotropic(1.0 / 3.0);
            }
        }
        RtImpCsrGraph gr{};
        if(rt_build_csr_graph(Ps, nc, ntot, gr) && ws.ensure_edges(gr.col_idx.size(), true, gr.ghost_edge_idx.size())) {
        const size_t nnz = gr.col_idx.size();
        const size_t nge = gr.ghost_edge_idx.size();
        rt_copy_h2d(ws.d_P_sub, Ps, (size_t)ntot);
        rt_copy_h2d(ws.d_C_sub, Cs, (size_t)ntot);
        rt_copy_h2d(ws.d_row_ptr, gr.row_ptr.data(), (size_t)(ntot + 1));
        rt_copy_h2d(ws.d_col_idx, gr.col_idx.data(), nnz);
        rt_copy_h2d(ws.d_ghost_row_ptr, gr.ghost_row_ptr.data(), (size_t)(ng + 1));
        if(nge > 0) {rt_copy_h2d(ws.d_ghost_edge_idx, gr.ghost_edge_idx.data(), nge);}
        rt_recompute_compact_density_nvt_dev(ws.d_P_sub, ws.d_C_sub, nc, ws.d_row_ptr, ws.d_col_idx);
        rt_refresh_compact_gradients_dev(ws.d_P_sub, ws.d_C_sub, nc, ws.d_row_ptr, ws.d_col_idx, nullptr);
        rt_copy_d2h(Ps, ws.d_P_sub, (size_t)ntot);
        rt_copy_d2h(Cs, ws.d_C_sub, (size_t)ntot);

        std::vector<struct particle_data> P_init(Ps, Ps + ntot);
        std::vector<struct gas_cell_data> C_init(Cs, Cs + ntot);
        double e0_band[N_RT_FREQ_BINS] = {0.0};
        for(int i = 0; i < nc; i++) {
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {e0_band[kf] += (double)Cs[i].Rad_E_gamma[kf];}
        }

        struct CourantGuard {
            double saved;
            explicit CourantGuard(double v) : saved(All.CourantFac) { if(!(All.CourantFac > 0.0)) {All.CourantFac = v; GIZMO_GPU_ENSURE_ALL_FRESH();} }
            ~CourantGuard() { All.CourantFac = saved; GIZMO_GPU_ENSURE_ALL_FRESH(); }
        } cfl_guard(0.4);

        for(int i = 0; i < nc; i++) {
            const double dti = rt_cell_native_dt(i, Ps, Cs);
            if(dti < dt_min_fine)   {dt_min_fine = dti;}
            if(dti > dt_max_coarse) {dt_max_coarse = dti;}
        }
        const double dt_seg_test = 64.0 * dt_min_fine;

        std::vector<double> zero_du((size_t)nc, 0.0), zero_g((size_t)ng * (size_t)N_RT_FREQ_BINS, 0.0), zero_dv((size_t)nc * 3u, 0.0);
        rt_copy_h2d(ws.d_du_hydro, zero_du.data(), zero_du.size());
        rt_copy_h2d(ws.d_ghost_dE, zero_g.data(), zero_g.size());
#ifdef RT_INFRARED
        std::vector<double> zero_gir((size_t)ng, 0.0);
        rt_copy_h2d(ws.d_ghost_ir_tw,   zero_gir.data(), zero_gir.size());
        rt_copy_h2d(ws.d_ghost_ir_tmax, zero_gir.data(), zero_gir.size());
#endif
        rt_copy_h2d(ws.d_dv_rad,   zero_dv.data(), zero_dv.size());
        rt_copy_h2d(ws.d_dv_pred,  zero_dv.data(), zero_dv.size());
        double fl_add[N_RT_FREQ_BINS] = {0.0};
        ns = rt_run_explicit_fct_segment_dev(ws, nc, ntot, 0, gr, dt_seg_test, true, fl_add);
        rt_copy_d2h(Cs, ws.d_C_sub, (size_t)ntot);
        std::vector<double> ghost_dE((size_t)ng * (size_t)N_RT_FREQ_BINS, 0.0);
        rt_copy_d2h(ghost_dE.data(), ws.d_ghost_dE, ghost_dE.size());

        auto is_pure_transport_band = [](int kf) -> bool {
#ifdef RT_OPTICAL_NIR
            return (kf == RT_FREQ_BIN_OPTICAL_NIR);
#else
            return (kf == 0);
#endif
        };
        max_rel_pos = 0.0;
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
            if(!is_pure_transport_band(kf)) {continue;}
            double e1 = 0.0, g_sum = 0.0;
            for(int i = 0; i < nc; i++) {e1 += (double)Cs[i].Rad_E_gamma[kf];}
            for(int k = 0; k < ng; k++) {g_sum += ghost_dE[(size_t)k * (size_t)N_RT_FREQ_BINS + (size_t)kf];}
            max_ghost_abs = std::max(max_ghost_abs, std::fabs(g_sum));
            const double rel = std::fabs((e1 + g_sum - e0_band[kf]) - fl_add[kf]) / std::max(1.0e-30, e0_band[kf]);
            if(rel > max_rel_pos) {max_rel_pos = rel;}
        }

        /* Negative control: discard deferred fine->coarse register updates on device and verify conservation FAILS */
        rt_copy_h2d(ws.d_P_sub, P_init.data(), (size_t)ntot);
        rt_copy_h2d(ws.d_C_sub, C_init.data(), (size_t)ntot);
        rt_copy_h2d(ws.d_ghost_dE, zero_g.data(), zero_g.size());
#ifdef RT_INFRARED
        rt_copy_h2d(ws.d_ghost_ir_tw,   zero_gir.data(), zero_gir.size());
        rt_copy_h2d(ws.d_ghost_ir_tmax, zero_gir.data(), zero_gir.size());
#endif
        rt_copy_h2d(ws.d_dv_rad, zero_dv.data(), zero_dv.size());
        rt_copy_h2d(ws.d_dv_pred, zero_dv.data(), zero_dv.size());
        std::vector<double> dt_cfl_n((size_t)nc, dt_seg_test), dt_eff_n((size_t)nc, dt_seg_test);
        for(int i = 0; i < nc; i++) {dt_cfl_n[(size_t)i] = std::min(dt_seg_test, rt_cell_native_dt(i, P_init.data(), C_init.data()));}
        for(int i = 0; i < nc; i++) {
            double d_i = dt_cfl_n[(size_t)i];
            for(int p = gr.row_ptr[(size_t)i]; p < gr.row_ptr[(size_t)(i + 1)]; p++) {
                const int j = gr.col_idx[(size_t)p];
                if(j < nc && dt_cfl_n[(size_t)j] < d_i) {d_i = dt_cfl_n[(size_t)j];}
            }
            dt_eff_n[(size_t)i] = d_i;
        }
        const double dt_base_n = dt_seg_test / (double)std::max(1, ns);
        std::vector<int> stride_n((size_t)nc, 1);
        for(int i = 0; i < nc; i++) {
            int s = 1;
            while((s << 1) <= ns && (double)(s << 1) * dt_base_n <= 0.25 * dt_eff_n[(size_t)i]) {s <<= 1;}
            stride_n[(size_t)i] = s;
        }
        rt_copy_h2d(ws.d_stride, stride_n.data(), (size_t)nc);
        std::vector<double> z_regE((size_t)nc * (size_t)N_RT_FREQ_BINS, 0.0);
        std::vector<double> z_regF((size_t)nc * (size_t)N_RT_FREQ_BINS * 3u, 0.0);
        std::vector<double> z_regT((size_t)nc, 0.0);
        rt_copy_h2d(ws.d_reg_dE,  z_regE.data(), z_regE.size());
        rt_copy_h2d(ws.d_reg_dF,  z_regF.data(), z_regF.size());
        rt_copy_h2d(ws.d_reg_irT, z_regT.data(), z_regT.size());
        double fl_neg[N_RT_FREQ_BINS] = {0.0};
        std::vector<double> reg_before(z_regE.size(), 0.0), reg_after(z_regE.size(), 0.0);
        std::vector<uint8_t> h_act_n((size_t)nc, 0u);
        std::vector<double>  h_cdt_n((size_t)nc, 0.0);
        for(int st = 0; st < ns; st++) {
            rt_copy_d2h(reg_before.data(), ws.d_reg_dE, reg_before.size());
            rt_eval_compact_flux_register_step_dev(ws.d_P_sub, ws.d_C_sub, nc, ntot, ws.d_row_ptr, ws.d_col_idx,
                                                   ws.d_stride, st, dt_base_n, ws.d_reg_dE, ws.d_reg_dF, ws.d_reg_irT,
                                                   true, ws.d_ghost_dE, ws);
            rt_copy_d2h(reg_after.data(), ws.d_reg_dE, reg_after.size());
            for(int i = 0; i < nc; i++) {
                if((st % stride_n[(size_t)i]) != 0) {
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        reg_after[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf]
                            = reg_before[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf];
                    }
                }
            }
            rt_copy_h2d(ws.d_reg_dE, reg_after.data(), reg_after.size());
            rt_copy_d2h(Cs, ws.d_C_sub, (size_t)nc);
            for(int i = 0; i < nc; i++) {
                if(((st + 1) % stride_n[(size_t)i]) == 0) {
                    h_act_n[(size_t)i] = 1u;
                    const double dt_i = (double)stride_n[(size_t)i] * dt_base_n;
                    h_cdt_n[(size_t)i] = dt_i;
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        Cs[i].Dt_Rad_E_gamma[kf] = (MyFloat)(reg_after[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf] / dt_i);
                        reg_after[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf] = 0.0;
                    }
                } else {
                    h_act_n[(size_t)i] = 0u;
                    h_cdt_n[(size_t)i] = 0.0;
                }
            }
            rt_copy_h2d(ws.d_reg_dE, reg_after.data(), reg_after.size());
            rt_copy_h2d(ws.d_C_sub, Cs, (size_t)nc);
            rt_copy_h2d(ws.d_act, h_act_n.data(), (size_t)nc);
            rt_copy_h2d(ws.d_cdt, h_cdt_n.data(), (size_t)nc);
            rt_apply_compact_kick_and_refresh_dev(ws.d_P_sub, ws.d_C_sub, nc, ws.d_act, ws.d_cdt, false,
                                                  ws.d_dv_rad, nullptr, ws.d_cell_floor, fl_neg);
        }
        rt_copy_d2h(Cs, ws.d_C_sub, (size_t)nc);
        rt_copy_d2h(ghost_dE.data(), ws.d_ghost_dE, ghost_dE.size());
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
            if(!is_pure_transport_band(kf)) {continue;}
            double e1 = 0.0, g_sum = 0.0;
            for(int i = 0; i < nc; i++) {e1 += (double)Cs[i].Rad_E_gamma[kf];}
            for(int k = 0; k < ng; k++) {g_sum += ghost_dE[(size_t)k * (size_t)N_RT_FREQ_BINS + (size_t)kf];}
            const double rel = std::fabs((e1 + g_sum - e0_band[kf]) - fl_neg[kf]) / std::max(1.0e-30, e0_band[kf]);
            if(rel > rel_neg) {rel_neg = rel;}
        }

        mlev_ok = (ns >= 4) && (dt_max_coarse > 2.5 * dt_min_fine) &&
                  (max_rel_pos < 1.0e-13) && (max_ghost_abs > 0.0) && (rel_neg > 1.0e-4);
        }
        }
        if(!mlev_ok) {all_ok = false;}
        if(rank == 0) {
            printf("RT_IMPLICIT_SCHUR_UNIT_EXPLICIT_FCT_MULTILEVEL ok=%d ns=%d dt_ratio=%.2f max_rel_dE=%.3e ghost_flux=%.3e neg_unpaired_rel=%.3e\n",
                   mlev_ok ? 1 : 0, ns, dt_max_coarse / std::max(1.0e-30, dt_min_fine), max_rel_pos, max_ghost_abs, rel_neg);
        }
    }

    /* Test E: Direct window-endpoint coupled H0/transport check (implicit Schur-PCG vs explicit FCT with ZERO trailing native steps!)
     * verifying (1) exact SSOT e_bar photoionization across a sharp neutral/ionized interface and
     * (2) point-source radial profile agreement without relay-shell choking, plus (3) cooling nonfatal probe! */
    {
        bool pcg_e_ok = false, front_ok = false, cool_valid_ok = false, cool_probe_ok = false, ghost_inflow_ok = false;
        int it_e = 0;
        double eb_nbr = 0.0, ef_nbr = 0.0;
        const int nc = 64;
        if(ws.ensure_cells(nc, nc, 1)) {
        struct particle_data *Ps = ws.h_P_sub.data();
        struct gas_cell_data *Cs = ws.h_C_sub.data();
        std::memset(Ps, 0, (size_t)nc * sizeof(struct particle_data));
        std::memset(Cs, 0, (size_t)nc * sizeof(struct gas_cell_data));
        for(int i = 0; i < nc; i++) {
            const int ix = i % 4, iy = (i / 4) % 4, iz = i / 16;
            Ps[i].Type = 0; Ps[i].ID = (MyIDType)(3000 + i); Ps[i].Mass = 1.0e-6;
            Ps[i].Pos[0] = 0.005 * (double)ix;
            Ps[i].Pos[1] = 0.005 * (double)iy;
            Ps[i].Pos[2] = 0.005 * (double)iz;
            Ps[i].KernelRadius = 0.012; Ps[i].NumNgb = 32.0; Ps[i].DrkernNgbFactor = 1.0;
            Cs[i].Mass = Ps[i].Mass; Cs[i].Density = 1.0; Cs[i].InternalEnergy = 50.0; Cs[i].InternalEnergyPred = 50.0;
            Cs[i].ConditionNumber = 1.0;
#ifdef RT_INFRARED
            Cs[i].Radiation_Temperature = 20.0; Cs[i].Dust_Temperature = 20.0;
#endif
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                /* Central corner cell is bright/ionized (kappa=0), outer cells have moderate opacity (kappa=50) */
                Cs[i].Rad_E_gamma[kf]      = (i == 0) ? 1.0 : 1.0e-4;
                Cs[i].Rad_E_gamma_Pred[kf] = Cs[i].Rad_E_gamma[kf];
                Cs[i].Rad_Kappa[kf]        = (ix == 0 && iy == 0 && iz == 0) ? 0.0 : 50.0;
#ifdef RT_FLUXLIMITER
                Cs[i].Rad_Flux_Limiter[kf] = 1.0;
#endif
                Cs[i].ET[kf].set_isotropic(1.0 / 3.0);
            }
        }
        RtImpCsrGraph gr{};
        if(rt_build_csr_graph(Ps, nc, nc, gr) && ws.ensure_edges(gr.col_idx.size(), true)) {
        const size_t nnz = gr.col_idx.size();
        rt_copy_h2d(ws.d_P_sub, Ps, (size_t)nc);
        rt_copy_h2d(ws.d_C_sub, Cs, (size_t)nc);
        rt_copy_h2d(ws.d_row_ptr, gr.row_ptr.data(), (size_t)(nc + 1));
        rt_copy_h2d(ws.d_col_idx, gr.col_idx.data(), nnz);
        std::vector<double> z_bsrc((size_t)N_RT_FREQ_BINS * (size_t)nc, 0.0);
        rt_copy_h2d(ws.d_band_src, z_bsrc.data(), z_bsrc.size());
        rt_recompute_compact_density_nvt_dev(ws.d_P_sub, ws.d_C_sub, nc, ws.d_row_ptr, ws.d_col_idx);
        rt_precompute_csr_edge_geom_dev(ws.d_P_sub, ws.d_C_sub, nc, ws.d_row_ptr, ws.d_col_idx,
                                        ws.d_edge_A, ws.d_edge_inv_r, ws.d_edge_nx, ws.d_edge_ny, ws.d_edge_nz);

        const double dt_e = 5.0e-5; /* c*dt/h > 4 across ionized->opaque front! */
        double res_e = 1.0;
        rt_schur_assemble_dev(ws, nc, nc, nnz, dt_e);
        pcg_e_ok = rt_schur_solve_and_commit_dev(ws, nc, nc, nnz, dt_e, false, false,
                                                 RT_IMP_PCG_MAX_IT, it_e, res_e);
        std::vector<uint8_t> h_act_e((size_t)nc, 1u);
        std::vector<double>  h_dt_e((size_t)nc, dt_e);
        rt_copy_h2d(ws.d_act, h_act_e.data(), (size_t)nc);
        rt_copy_h2d(ws.d_cdt, h_dt_e.data(),  (size_t)nc);
        double fl_e[N_RT_FREQ_BINS] = {0.0};
        rt_apply_compact_kick_and_refresh_dev(ws.d_P_sub, ws.d_C_sub, nc, ws.d_act, ws.d_cdt, false,
                                              nullptr, ws.d_e_bar, ws.d_cell_floor, fl_e);
        rt_copy_d2h(Cs, ws.d_C_sub, (size_t)nc);
        std::vector<double> h_eb((size_t)nc * (size_t)N_RT_FREQ_BINS, 0.0);
        rt_copy_d2h(h_eb.data(), ws.d_e_bar, h_eb.size());

        /* Verify neighbor cell 1 (initially opaque, E0=1e-4) received significant transported flux & positive e_bar */
        eb_nbr = h_eb[(size_t)1 * (size_t)N_RT_FREQ_BINS + 0u];
        ef_nbr = (double)Cs[1].Rad_E_gamma[0];
        front_ok = pcg_e_ok && std::isfinite(eb_nbr) && (eb_nbr > 1.0e-3) && (ef_nbr > 1.0e-4);

        /* Fail-closed nonfatal cooling probe check on device:
         *   1) Valid cell MUST return true (proves GPU kernel actually launches & succeeds!),
         *   2) NaN internal energy MUST return false WITHOUT setting sticky device error! */
        cool_valid_ok = true; cool_probe_ok = true;
#if defined(COOLING) && !defined(COOLING_SOLVE_IN_HOST_LIBRARY)
        cool_valid_ok = rt_cooling_step_scratch_cells_dev(1, ws.d_P_sub, ws.d_C_sub, ws.d_cdt, ws.d_kick_lim_hits, true);
        Cs[0].InternalEnergy = (MyFloat)std::nan("");
        rt_copy_h2d(ws.d_C_sub, Cs, 1u);
        const bool bad_ok = rt_cooling_step_scratch_cells_dev(1, ws.d_P_sub, ws.d_C_sub, ws.d_cdt, ws.d_kick_lim_hits, true);
        cool_probe_ok = cool_valid_ok && (!bad_ok) && (!gizmo_gpu_device_has_error());
#elif defined(COOLING)
        const bool hl_ok = rt_cooling_step_scratch_cells_dev(1, ws.d_P_sub, ws.d_C_sub, ws.d_cdt, ws.d_kick_lim_hits, true);
        cool_valid_ok = (!hl_ok);
        cool_probe_ok = (!hl_ok) && (!gizmo_gpu_device_has_error());
#endif
        /* Dark-core ghost inflow & ghost donor-budget cap check across ALL frequency bands */
        {
            const int nc_g = 8, ng_g = 1, ntot_g = nc_g + ng_g;
            if(ws.ensure_cells(nc_g, ntot_g, 1)) {
                struct particle_data *Pg = ws.h_P_sub.data();
                struct gas_cell_data *Cg = ws.h_C_sub.data();
                std::memset(Pg, 0, (size_t)ntot_g * sizeof(struct particle_data));
                std::memset(Cg, 0, (size_t)ntot_g * sizeof(struct gas_cell_data));
                for(int i = 0; i < ntot_g; i++) {
                    Pg[i].Type = 0; Pg[i].ID = (MyIDType)(4000 + i); Pg[i].Mass = 1.0e-6;
                    Pg[i].Pos[0] = (i < nc_g) ? (0.005 * (double)(i % 2)) : 0.010;
                    Pg[i].Pos[1] = (i < nc_g) ? (0.005 * (double)((i / 2) % 2)) : 0.0025;
                    Pg[i].Pos[2] = (i < nc_g) ? (0.005 * (double)(i / 4)) : 0.0025;
                    Pg[i].KernelRadius = 0.012; Pg[i].NumNgb = 32.0; Pg[i].DrkernNgbFactor = 1.0;
                    Cg[i].Mass = Pg[i].Mass; Cg[i].Density = 1.0; Cg[i].InternalEnergy = 50.0; Cg[i].ConditionNumber = 1.0;
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        Cg[i].Rad_E_gamma[kf] = (i == nc_g) ? 1.0 : 0.0;
                        Cg[i].Rad_E_gamma_Pred[kf] = Cg[i].Rad_E_gamma[kf];
                        Cg[i].Rad_Kappa[kf] = 0.1;
                        Cg[i].ET[kf].set_isotropic(1.0 / 3.0);
#ifdef RT_EVOLVE_FLUX
                        /* Seed UNEQUAL conserved (|F|/c_r = 0.4) and predicted (|F_pred|/c_r = 0.8)
                         * streaming fluxes on the ghost donor so the tighter predicted pair sets
                         * the realizable surplus (1.0 - 0.8 = 0.2 -> budget = 0.99 * 0.2 = 0.198). */
                        if(i == nc_g) {
                            Cg[i].Rad_Flux[kf][0]      = (MyFloat)(0.4 * C_LIGHT_CODE_REDUCED * 1.0);
                            Cg[i].Rad_Flux_Pred[kf][0] = (MyFloat)(0.8 * C_LIGHT_CODE_REDUCED * 1.0);
                        }
#endif
                    }
                }
                RtImpCsrGraph grg{};
                if(rt_build_csr_graph(Pg, nc_g, ntot_g, grg) &&
                   ws.ensure_edges(grg.col_idx.size(), false, grg.ghost_edge_idx.size())) {
                    rt_copy_h2d(ws.d_P_sub, Pg, (size_t)ntot_g);
                    rt_copy_h2d(ws.d_C_sub, Cg, (size_t)ntot_g);
                    rt_copy_h2d(ws.d_row_ptr, grg.row_ptr.data(), (size_t)(ntot_g + 1));
                    rt_copy_h2d(ws.d_col_idx, grg.col_idx.data(), grg.col_idx.size());
                    rt_copy_h2d(ws.d_ghost_row_ptr, grg.ghost_row_ptr.data(), (size_t)(ng_g + 1));
                    if(!grg.ghost_edge_idx.empty()) {rt_copy_h2d(ws.d_ghost_edge_idx, grg.ghost_edge_idx.data(), grg.ghost_edge_idx.size());}
                    std::vector<double> zb((size_t)N_RT_FREQ_BINS * (size_t)nc_g, 0.0), zg((size_t)ng_g * (size_t)N_RT_FREQ_BINS, 0.0);
                    rt_copy_h2d(ws.d_band_src, zb.data(), zb.size());
                    rt_copy_h2d(ws.d_ghost_dE, zg.data(), zg.size());
#ifdef RT_INFRARED
                    std::vector<double> zgir((size_t)ng_g, 0.0);
                    rt_copy_h2d(ws.d_ghost_ir_tw,   zgir.data(), zgir.size());
                    rt_copy_h2d(ws.d_ghost_ir_tmax, zgir.data(), zgir.size());
#endif
                    rt_recompute_compact_density_nvt_dev(ws.d_P_sub, ws.d_C_sub, nc_g, ws.d_row_ptr, ws.d_col_idx);
                    rt_precompute_csr_edge_geom_dev(ws.d_P_sub, ws.d_C_sub, nc_g, ws.d_row_ptr, ws.d_col_idx,
                                                    ws.d_edge_A, ws.d_edge_inv_r, ws.d_edge_nx, ws.d_edge_ny, ws.d_edge_nz);
                    /* Uncapped small-dt Schur arm: MUST converge, keep unit ghost scales, and return true */
                    int it_u = 0; double res_u = 1.0;
                    const double dt_u = 1.0e-5;
                    rt_schur_assemble_dev(ws, nc_g, ntot_g, grg.col_idx.size(), dt_u);
                    const bool ok_u = rt_schur_solve_and_commit_dev(ws, nc_g, ntot_g, grg.col_idx.size(), dt_u,
                                                                    false, true, RT_IMP_PCG_MAX_IT, it_u, res_u);
                    std::vector<double> gsu((size_t)ng_g * (size_t)N_RT_FREQ_BINS, 0.0);
                    rt_copy_d2h(gsu.data(), ws.d_ghost_scale, gsu.size());
                    bool uncapped_ok = ok_u && std::isfinite(res_u) && (res_u <= RT_IMP_PCG_REL_TOL * 2.0);
                    for(size_t k = 0; k < gsu.size() && uncapped_ok; k++) {
                        if(!(std::fabs(gsu[k] - 1.0) < 1.0e-12)) {uncapped_ok = false;}
                    }
                    /* Reset ghost accumulators before binding-cap arm */
                    std::fill(zg.begin(), zg.end(), 0.0);
                    rt_copy_h2d(ws.d_ghost_dE, zg.data(), zg.size());
#ifdef RT_INFRARED
                    rt_copy_h2d(ws.d_ghost_ir_tw,   zgir.data(), zgir.size());
                    rt_copy_h2d(ws.d_ghost_ir_tmax, zgir.data(), zgir.size());
#endif

                    int it_g = 0; double res_g = 1.0;
                    const double dt_g = 1.0e-1; /* huge macro-step: raw withdrawal >> 0.99*surplus so donor cap MUST engage & reject */
                    rt_schur_assemble_dev(ws, nc_g, ntot_g, grg.col_idx.size(), dt_g);
                    const bool ok_g1 = rt_schur_solve_and_commit_dev(ws, nc_g, ntot_g, grg.col_idx.size(), dt_g,
                                                                     false, true, RT_IMP_PCG_MAX_IT, it_g, res_g);
                    rt_copy_d2h(Cg, ws.d_C_sub, (size_t)nc_g);
                    rt_copy_d2h(zg.data(), ws.d_ghost_dE, zg.size());
                    std::vector<double> gs1((size_t)ng_g * (size_t)N_RT_FREQ_BINS, 1.0);
                    rt_copy_d2h(gs1.data(), ws.d_ghost_scale, gs1.size());
                    /* When the exterior donor cap binds, PCG itself converges (res_g <= 2*tol) while Schur
                     * MUST return false (rejecting unrestricted-boundary interior redistribution). */
                    ghost_inflow_ok = uncapped_ok && (!ok_g1) && std::isfinite(res_g) && (res_g <= RT_IMP_PCG_REL_TOL * 2.0);
                    const double cons_tol = (sizeof(MyFloat) >= 8) ? 1.0e-12 : 1.0e-5;
#ifdef RT_EVOLVE_FLUX
                    const double e_min_c = 0.4;
                    const double e_min_p = 0.8;
                    const double e_min_g = 0.8;
#else
                    const double e_min_c = 0.0;
                    const double e_min_p = 0.0;
                    const double e_min_g = 0.0;
#endif
                    const double expect_g1 = 0.99 * (1.0 - e_min_g);
                    double sum_in_step1[N_RT_FREQ_BINS];
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {sum_in_step1[kf] = 0.0;}
                    for(int kf = 0; kf < N_RT_FREQ_BINS && ghost_inflow_ok; kf++) {
                        double sum_in = 0.0;
                        for(int i = 0; i < nc_g; i++) {sum_in += (double)Cg[i].Dt_Rad_E_gamma[kf] * dt_g;}
                        sum_in_step1[kf] = sum_in;
                        const double g_de = zg[(size_t)kf];
                        /* Step 1 MUST engage donor scaling (gs1 < 0.99), cap at 0.99*min(E-|F|/c_r, E_pred-|F_pred|/c_r),
                         * pass shared conserved+predicted realizability check, and conserve to cons_tol. */
                        if(!(gs1[(size_t)kf] < 0.99) || !(std::fabs(g_de + expect_g1) < 1.0e-5) ||
                           !rt_ghost_debit_realizable(1.0, 1.0, e_min_c, e_min_p, g_de) ||
                           !(std::fabs(sum_in + g_de) < cons_tol * sum_in)) {
                            ghost_inflow_ok = false;
                        }
                    }
                    /* Negative control on shared pre-commit check: debit of -0.35 satisfies conserved
                     * (1.0-0.35=0.65 >= 0.4) but violates predicted (0.65 < 0.8) and MUST be rejected! */
#ifdef RT_EVOLVE_FLUX
                    if(rt_ghost_debit_realizable(1.0, 1.0, e_min_c, e_min_p, -0.35)) {ghost_inflow_ok = false;}
#endif
                    /* Step 2: apply Step 1's increment to core Rad_E_gamma (evolving core state), retain
                     * Step 1's cumulative d_ghost_dE debit, reassemble, and run a 2nd consecutive
                     * macro-step to prove cumulative multi-step overdraft below |F_pred|/c_r is prevented
                     * and that the binding cap also rejects Step 2 cleanly (!ok_g2). */
                    if(ghost_inflow_ok) {
                        struct gas_cell_data *d_Cg2 = ws.d_C_sub;
                        Kokkos::parallel_for("rt_imp_unit_e_step1_adv", Kokkos::RangePolicy<RtExecSpace>(0, nc_g),
                            KOKKOS_LAMBDA(const int i) {
                                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                                    d_Cg2[i].Rad_E_gamma[kf]     += (MyFloat)((double)d_Cg2[i].Dt_Rad_E_gamma[kf] * dt_g);
                                    d_Cg2[i].Rad_E_gamma_Pred[kf] = d_Cg2[i].Rad_E_gamma[kf];
                                    d_Cg2[i].Dt_Rad_E_gamma[kf]   = 0;
                                }
                            });
                        int it_g2 = 0; double res_g2 = 1.0;
                        rt_schur_assemble_dev(ws, nc_g, ntot_g, grg.col_idx.size(), dt_g);
                        const bool ok_g2 = rt_schur_solve_and_commit_dev(ws, nc_g, ntot_g, grg.col_idx.size(), dt_g,
                                                                         false, true, RT_IMP_PCG_MAX_IT, it_g2, res_g2);
                        Kokkos::parallel_for("rt_imp_unit_e_step2_adv", Kokkos::RangePolicy<RtExecSpace>(0, nc_g),
                            KOKKOS_LAMBDA(const int i) {
                                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                                    d_Cg2[i].Rad_E_gamma[kf]     += (MyFloat)((double)d_Cg2[i].Dt_Rad_E_gamma[kf] * dt_g);
                                    d_Cg2[i].Rad_E_gamma_Pred[kf] = d_Cg2[i].Rad_E_gamma[kf];
                                }
                            });
                        rt_copy_d2h(Cg, ws.d_C_sub, (size_t)nc_g);
                        rt_copy_d2h(zg.data(), ws.d_ghost_dE, zg.size());
                        std::vector<double> gs2((size_t)ng_g * (size_t)N_RT_FREQ_BINS, 1.0);
                        rt_copy_d2h(gs2.data(), ws.d_ghost_scale, gs2.size());
                        if(ok_g2 || !std::isfinite(res_g2) || !(res_g2 <= RT_IMP_PCG_REL_TOL * 2.0)) {ghost_inflow_ok = false;}
                        for(int kf = 0; kf < N_RT_FREQ_BINS && ghost_inflow_ok; kf++) {
                            double e_core_tot = 0.0;
                            for(int i = 0; i < nc_g; i++) {e_core_tot += (double)Cg[i].Rad_E_gamma[kf];}
                            const double g_de_tot = zg[(size_t)kf];
                            /* Remaining realizable surplus after step 1 is 0.01*(1-e_min_g) -> step 2 caps
                             * to 0.99 of that, keeping both conserved & predicted realizable and conserving. */
                            if(!(gs2[(size_t)kf] < 0.99) ||
                               !rt_ghost_debit_realizable(1.0, 1.0, e_min_c, e_min_p, g_de_tot) ||
                               !(e_core_tot > sum_in_step1[kf] + 1.0e-4) ||
                               !(std::fabs(e_core_tot + g_de_tot) < cons_tol * e_core_tot)) {
                                ghost_inflow_ok = false;
                            }
                        }
                    }
                    /* Verify non-finite RHS fails closed (never committed as a zero-change converged solve) */
                    Cg[nc_g].Rad_E_gamma[0] = (MyFloat)INFINITY;
                    Cg[nc_g].Rad_E_gamma_Pred[0] = (MyFloat)INFINITY;
                    rt_copy_h2d(ws.d_C_sub, Cg, (size_t)ntot_g);
                    rt_schur_assemble_dev(ws, nc_g, ntot_g, grg.col_idx.size(), 1.0e-5);
                    int it_inf = 0; double res_inf = 0.0;
                    const bool ok_inf = rt_schur_solve_and_commit_dev(ws, nc_g, ntot_g, grg.col_idx.size(), 1.0e-5,
                                                                      false, false, RT_IMP_PCG_MAX_IT, it_inf, res_inf);
                    if(ok_inf) {ghost_inflow_ok = false;}
                }
            }
        }
        }
        }
        const bool e_ok = front_ok && cool_probe_ok && ghost_inflow_ok;
        if(!e_ok) {all_ok = false;}
        if(rank == 0) {
            printf("RT_IMPLICIT_SCHUR_UNIT_FRONT_AND_PROBE ok=%d pcg_ok=%d it=%d eb_nbr=%.3e ef_nbr=%.3e cool_valid_ok=%d cool_probe_ok=%d ghost_inflow_ok=%d\n",
                   e_ok ? 1 : 0, pcg_e_ok ? 1 : 0, it_e, eb_nbr, ef_nbr,
                   cool_valid_ok ? 1 : 0, cool_probe_ok ? 1 : 0, ghost_inflow_ok ? 1 : 0);
        }
    }

    /* Test F: Classical K_macro temporal convergence sweep (K = 2, 4, 8, 16 vs K_ref = 64)
     * verifying monotone error reduction and machine-precision conservative flux balance. */
    {
        bool f_ok = false;
        double errs[4] = {1.0, 1.0, 1.0, 1.0};
        double max_cons_err = 1.0;
        const int nc_f = 8;
        const double dt_tot = 1.0e-5;
        RtImpDevWs &ws = g_rt_imp_ctx.ws;
        if(ws.ensure_cells(nc_f, nc_f, 0)) {
            struct particle_data *Pf = ws.h_P_sub.data();
            struct gas_cell_data *Cf = ws.h_C_sub.data();
            auto run_km = [&](int K_m, std::vector<double> &e_out, double &cons_err) -> bool {
                std::memset(Pf, 0, (size_t)nc_f * sizeof(struct particle_data));
                std::memset(Cf, 0, (size_t)nc_f * sizeof(struct gas_cell_data));
                double e0_sum = 0.0;
                for(int i = 0; i < nc_f; i++) {
                    Pf[i].Type = 0; Pf[i].ID = (MyIDType)(6000 + i); Pf[i].Mass = 1.0e-6;
                    Pf[i].Pos[0] = 0.005 * (double)(i % 2);
                    Pf[i].Pos[1] = 0.005 * (double)((i / 2) % 2);
                    Pf[i].Pos[2] = 0.005 * (double)(i / 4);
                    Pf[i].KernelRadius = 0.012; Pf[i].NumNgb = 32.0; Pf[i].DrkernNgbFactor = 1.0;
                    Cf[i].Mass = Pf[i].Mass; Cf[i].Density = 1.0; Cf[i].InternalEnergy = 50.0; Cf[i].ConditionNumber = 1.0;
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        Cf[i].Rad_E_gamma[kf] = (i == 0) ? 1.0 : 1.0e-4;
                        Cf[i].Rad_E_gamma_Pred[kf] = Cf[i].Rad_E_gamma[kf];
                        Cf[i].Rad_Kappa[kf] = 0.0;
                        Cf[i].ET[kf].set_isotropic(1.0 / 3.0);
                    }
                    e0_sum += (double)Cf[i].Rad_E_gamma[0];
                }
                RtImpCsrGraph grf{};
                if(!rt_build_csr_graph(Pf, nc_f, nc_f, grf)) {return false;}
                if(!ws.ensure_edges(grf.col_idx.size(), false, 0u)) {return false;}
                rt_copy_h2d(ws.d_P_sub, Pf, (size_t)nc_f);
                rt_copy_h2d(ws.d_C_sub, Cf, (size_t)nc_f);
                rt_copy_h2d(ws.d_row_ptr, grf.row_ptr.data(), (size_t)(nc_f + 1));
                rt_copy_h2d(ws.d_col_idx, grf.col_idx.data(), grf.col_idx.size());
                std::vector<double> zb((size_t)N_RT_FREQ_BINS * (size_t)nc_f, 0.0);
                rt_copy_h2d(ws.d_band_src, zb.data(), zb.size());
                rt_recompute_compact_density_nvt_dev(ws.d_P_sub, ws.d_C_sub, nc_f, ws.d_row_ptr, ws.d_col_idx);
                rt_precompute_csr_edge_geom_dev(ws.d_P_sub, ws.d_C_sub, nc_f, ws.d_row_ptr, ws.d_col_idx,
                                                ws.d_edge_A, ws.d_edge_inv_r, ws.d_edge_nx, ws.d_edge_ny, ws.d_edge_nz);
                const double dtm = dt_tot / (double)K_m;
                for(int s = 0; s < K_m; s++) {
                    int it_f = 0; double res_f = 1.0;
                    rt_schur_assemble_dev(ws, nc_f, nc_f, grf.col_idx.size(), dtm);
                    if(!rt_schur_solve_and_commit_dev(ws, nc_f, nc_f, grf.col_idx.size(), dtm,
                                                      false, false, RT_IMP_PCG_MAX_IT, it_f, res_f)) {
                        return false;
                    }
                    struct gas_cell_data *d_Cf = ws.d_C_sub;
                    Kokkos::parallel_for("rt_imp_unit_f_adv", Kokkos::RangePolicy<RtExecSpace>(0, nc_f),
                        KOKKOS_LAMBDA(const int i) {
                            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                                d_Cf[i].Rad_E_gamma[kf]      += (MyFloat)((double)d_Cf[i].Dt_Rad_E_gamma[kf] * dtm);
                                d_Cf[i].Rad_E_gamma_Pred[kf]  = d_Cf[i].Rad_E_gamma[kf];
                                d_Cf[i].Dt_Rad_E_gamma[kf]    = 0;
                            }
                        });
                }
                rt_copy_d2h(Cf, ws.d_C_sub, (size_t)nc_f);
                e_out.resize((size_t)nc_f);
                double e1_sum = 0.0;
                for(int i = 0; i < nc_f; i++) {
                    e_out[(size_t)i] = (double)Cf[i].Rad_E_gamma[0];
                    e1_sum += e_out[(size_t)i];
                }
                cons_err = std::fabs(e1_sum - e0_sum) / std::max(1.0e-30, e0_sum);
                return true;
            };
            std::vector<double> e_ref;
            double c_ref = 1.0;
            if(run_km(64, e_ref, c_ref)) {
                const int ks[4] = {2, 4, 8, 16};
                double ref_n2 = 0.0;
                for(double v : e_ref) {ref_n2 += v * v;}
                const double ref_n = sqrt(std::max(1.0e-30, ref_n2));
                bool all_km_ok = (c_ref < 1.0e-11);
                max_cons_err = c_ref;
                for(int idx = 0; idx < 4; idx++) {
                    std::vector<double> ek;
                    double ck = 1.0;
                    if(!run_km(ks[idx], ek, ck)) {all_km_ok = false; break;}
                    if(ck > max_cons_err) {max_cons_err = ck;}
                    double d2 = 0.0;
                    for(int i = 0; i < nc_f; i++) {const double d = ek[(size_t)i] - e_ref[(size_t)i]; d2 += d * d;}
                    errs[idx] = sqrt(d2) / ref_n;
                }
                f_ok = all_km_ok && (max_cons_err < 1.0e-11) &&
                       (errs[3] < errs[2]) && (errs[2] < errs[1]) && (errs[1] < errs[0]) &&
                       (errs[3] < 0.15) && (errs[3] < 0.5 * errs[0]);
            }
        }
        if(!f_ok) {all_ok = false;}
        if(rank == 0) {
            printf("RT_IMPLICIT_SCHUR_UNIT_KMACRO_CONVERGENCE ok=%d e2=%.3e e4=%.3e e8=%.3e e16=%.3e cons=%.3e\n",
                   f_ok ? 1 : 0, errs[0], errs[1], errs[2], errs[3], max_cons_err);
        }
    }

    /* Test G: Standalone radiation-pressure gate (apply_rad_pressure=false MUST deposit 0 momentum/work
     * so standalone TRANSPORT_SUBCYCLE never double-applies hydro-pass radiation pressure!). */
    {
        bool g_ok = false;
        double dv_off = -1.0, dv_on = -1.0;
        RtImpDevWs &ws = g_rt_imp_ctx.ws;
        if(ws.ensure_cells(1, 1, 0)) {
            struct particle_data *Pg = ws.h_P_sub.data();
            struct gas_cell_data *Cg = ws.h_C_sub.data();
            auto run_rp = [&](bool apply_rp) -> double {
                Pg[0] = {}; Cg[0] = {};
                Pg[0].Type = 0; Pg[0].Mass = 1.0e-6; Pg[0].KernelRadius = 0.02; Pg[0].NumNgb = 32.0;
                Cg[0].Mass = Pg[0].Mass; Cg[0].Density = 1.0; Cg[0].InternalEnergy = 100.0;
                Cg[0].InternalEnergyPred = 100.0; Cg[0].ConditionNumber = 1.0;
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    Cg[0].Rad_E_gamma[kf] = 1.0; Cg[0].Rad_E_gamma_Pred[kf] = 1.0;
                    Cg[0].Rad_Kappa[kf] = 10.0;
                    Cg[0].ET[kf].set_isotropic(1.0 / 3.0);
#ifdef RT_EVOLVE_FLUX
                    Cg[0].Rad_Flux[kf][0] = 0.5 * C_LIGHT_CODE_REDUCED;
                    Cg[0].Rad_Flux_Pred[kf][0] = Cg[0].Rad_Flux[kf][0];
#endif
                }
                const uint8_t act1 = 1u;
                const double dt1 = 1.0e-5;
                double dv0[3] = {0.0, 0.0, 0.0};
                double fl0[N_RT_FREQ_BINS] = {0.0};
                rt_copy_h2d(ws.d_P_sub, Pg, 1); rt_copy_h2d(ws.d_C_sub, Cg, 1);
                rt_copy_h2d(ws.d_act, &act1, 1); rt_copy_h2d(ws.d_cdt, &dt1, 1);
                rt_copy_h2d(ws.d_dv_rad, dv0, 3);
                rt_apply_compact_kick_and_refresh_dev(ws.d_P_sub, ws.d_C_sub, 1, ws.d_act, ws.d_cdt,
                                                      false, ws.d_dv_rad, nullptr, ws.d_cell_floor, fl0, apply_rp);
                rt_copy_d2h(dv0, ws.d_dv_rad, 3);
                return sqrt(dv0[0]*dv0[0] + dv0[1]*dv0[1] + dv0[2]*dv0[2]);
            };
            dv_off = run_rp(false);
            dv_on  = run_rp(true);
#if defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_FLUX) && !defined(RT_RADPRESSURE_IN_HYDRO) && !defined(CBE_INTEGRATOR_RADIATION)
            g_ok = (dv_off == 0.0) && (dv_on > 0.0);
#else
            g_ok = (dv_off == 0.0) && std::isfinite(dv_on);
#endif
        }
        if(!g_ok) {all_ok = false;}
        if(rank == 0) {
            printf("RT_IMPLICIT_SCHUR_UNIT_RADPRESSURE_GATE ok=%d dv_off=%.3e dv_on=%.3e\n",
                   g_ok ? 1 : 0, dv_off, dv_on);
        }
    }

    /* Test H: Comoving physical-state invariance (non-power-of-two a=0.37 vs a=1.0) for BOTH
     * Schur-PCG (face area, inv_r, volume, Schur G_ij, Dt_Rad_E_gamma, Dt_Rad_Flux) AND explicit FCT
     * (cbrt(V)*cf_atime, tau_c_a, compute_finitevol_faces, rt_diffusion_explicit_compute_pair_impl),
     * plus scale-invariant periodic-seam CSR wrap verification across +/-L/2. */
    {
        bool h_ok = false;
        bool per_ok = false;
        int per_ran = 0;
        double rel_schur_dE = 1.0, rel_schur_dF = 1.0, rel_fct_E = 1.0;
        RtImpDevWs &ws = g_rt_imp_ctx.ws;
        const int nc_h = 16;
        struct ComovGuard {
            int comov;
            double a, a2i, a3i, H, cfl;
#if HYDRO_REGULAR_GRID_STATIC
            double reg_vol;
            double reg_dx[3];
#endif
            ComovGuard() : comov(All.ComovingIntegrationOn), a(All.cf_atime), a2i(All.cf_a2inv),
                           a3i(All.cf_a3inv), H(All.cf_hubble_a), cfl(All.CourantFac)
#if HYDRO_REGULAR_GRID_STATIC
                         , reg_vol(All.RegularGridCellVol)
#endif
            {
#if HYDRO_REGULAR_GRID_STATIC
                for(int d = 0; d < 3; d++) {reg_dx[d] = All.RegularGridDx[d];}
#endif
            }
            ~ComovGuard() {
                All.ComovingIntegrationOn = comov;
                All.cf_atime = a; All.cf_a2inv = a2i; All.cf_a3inv = a3i;
                All.cf_hubble_a = H; All.CourantFac = cfl;
#if HYDRO_REGULAR_GRID_STATIC
                All.RegularGridCellVol = reg_vol;
                for(int d = 0; d < 3; d++) {All.RegularGridDx[d] = reg_dx[d];}
#endif
                GIZMO_GPU_ENSURE_ALL_FRESH();
            }
        } comov_guard;

        if(ws.ensure_cells(nc_h, nc_h, 0)) {
            /* Scale test spacing safely below any periodic box size so the a=0.37 arm never wraps spuriously */
            double l_scale = 1.0;
#ifdef BOX_PERIODIC
            const double bmin = std::min((double)boxSize_X, std::min((double)boxSize_Y, (double)boxSize_Z));
            if(bmin > 0.0 && bmin < 0.5) {l_scale = bmin;}
#endif
            auto run_at_a = [&](double a_val, std::vector<double> &out_dE,
                                std::vector<double> &out_dF, std::vector<double> &out_fctE,
                                int &iters_out) -> bool {
                All.ComovingIntegrationOn = (a_val != 1.0) ? 1 : 0;
                All.cf_atime    = a_val;
                All.cf_a2inv    = 1.0 / (a_val * a_val);
                All.cf_a3inv    = 1.0 / (a_val * a_val * a_val);
                All.cf_hubble_a = (a_val != 1.0) ? 0.1 : 1.0;
                if(!(All.CourantFac > 0.0)) {All.CourantFac = 0.4;}
#if HYDRO_REGULAR_GRID_STATIC
                {
                    const double dx_c = 0.01 * l_scale / a_val;
                    for(int d = 0; d < 3; d++) {All.RegularGridDx[d] = dx_c;}
                    All.RegularGridCellVol = (NUMDIMS == 3) ? (dx_c * dx_c * dx_c)
                                           : ((NUMDIMS == 2) ? (dx_c * dx_c) : dx_c);
                }
#endif
                GIZMO_GPU_ENSURE_ALL_FRESH();

                struct particle_data *Ph = ws.h_P_sub.data();
                struct gas_cell_data *Ch = ws.h_C_sub.data();
                std::memset(Ph, 0, (size_t)nc_h * sizeof(struct particle_data));
                std::memset(Ch, 0, (size_t)nc_h * sizeof(struct gas_cell_data));
                const double inv_a = 1.0 / a_val;
                const double a3    = a_val * a_val * a_val;
                const double ngb_cbrt = cbrt(32.0);
                for(int i = 0; i < nc_h; i++) {
                    const int ix = i % 4, iy = (i / 4) % 2, iz = i / 8;
                    Ph[i].Type = 0; Ph[i].ID = (MyIDType)(7000 + i); Ph[i].Mass = 1.0e-5 * l_scale * l_scale * l_scale;
#if HYDRO_REGULAR_GRID_STATIC
                    /* Exact orthogonal lattice matching RegularGridDx so static-grid faces are scale-invariant */
                    Ph[i].Pos[0] = l_scale * (0.01 * (double)ix) * inv_a;
                    Ph[i].Pos[1] = l_scale * (0.01 * (double)iy) * inv_a;
                    Ph[i].Pos[2] = l_scale * (0.01 * (double)iz) * inv_a;
#else
                    Ph[i].Pos[0] = l_scale * (0.01 * (double)ix + 0.0007 * ((i * 5) % 3)) * inv_a;
                    Ph[i].Pos[1] = l_scale * (0.01 * (double)iy + 0.0005 * ((i * 7) % 3)) * inv_a;
                    Ph[i].Pos[2] = l_scale * (0.01 * (double)iz + 0.0006 * ((i * 11) % 3)) * inv_a;
#endif
                    /* Non-zero physical peculiar velocities (code Vel = a * v_phys) exercising dv_r / cf_atime */
                    Ph[i].Vel[0] = (MyFloat)(a_val * (0.5 * (double)(ix - 1)));
                    Ph[i].Vel[1] = (MyFloat)(a_val * (0.3 * (double)(iy) - 0.15));
                    Ph[i].Vel[2] = (MyFloat)(a_val * (0.2 * (double)(iz) - 0.10));
                    Ph[i].KernelRadius = l_scale * 0.028 * inv_a;
                    Ph[i].NumNgb = (MyFloat)ngb_cbrt; Ph[i].DrkernNgbFactor = 1.0;
                    Ch[i].Mass = Ph[i].Mass;
                    Ch[i].Density = 10.0 * a3;
                    for(int d = 0; d < 3; d++) {Ch[i].VelPred[d] = Ph[i].Vel[d];}
                    Ch[i].InternalEnergy = 50.0; Ch[i].InternalEnergyPred = 50.0;
                    Ch[i].ConditionNumber = 1.0;
#ifdef RT_INFRARED
                    Ch[i].Radiation_Temperature = 20.0; Ch[i].Dust_Temperature = 20.0;
#endif
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        Ch[i].Rad_E_gamma[kf]      = (ix == 0) ? (5.0 + (double)kf) : (0.2 + 0.05 * (double)kf);
                        Ch[i].Rad_E_gamma_Pred[kf] = Ch[i].Rad_E_gamma[kf];
                        Ch[i].Rad_Kappa[kf]        = 25.0 / l_scale;
#ifdef RT_EVOLVE_FLUX
                        Ch[i].Rad_Flux[kf][0]      = (MyFloat)(0.25 * C_LIGHT_CODE_REDUCED * (double)Ch[i].Rad_E_gamma[kf]);
                        Ch[i].Rad_Flux_Pred[kf][0] = Ch[i].Rad_Flux[kf][0];
#endif
#ifdef RT_FLUXLIMITER
                        Ch[i].Rad_Flux_Limiter[kf] = 1.0;
#endif
                        Ch[i].ET[kf].set_isotropic(1.0 / 3.0);
                    }
                }
                RtImpCsrGraph grh{};
                if(!rt_build_csr_graph(Ph, nc_h, nc_h, grh)) {return false;}
                const size_t nnz = grh.col_idx.size();
                if(!ws.ensure_edges(nnz, true, 0u)) {return false;}
                rt_copy_h2d(ws.d_P_sub, Ph, (size_t)nc_h);
                rt_copy_h2d(ws.d_C_sub, Ch, (size_t)nc_h);
                rt_copy_h2d(ws.d_row_ptr, grh.row_ptr.data(), (size_t)(nc_h + 1));
                rt_copy_h2d(ws.d_col_idx, grh.col_idx.data(), nnz);
                std::vector<double> zb((size_t)N_RT_FREQ_BINS * (size_t)nc_h, 0.0);
                rt_copy_h2d(ws.d_band_src, zb.data(), zb.size());
                rt_recompute_compact_density_nvt_dev(ws.d_P_sub, ws.d_C_sub, nc_h, ws.d_row_ptr, ws.d_col_idx);
                rt_refresh_compact_gradients_dev(ws.d_P_sub, ws.d_C_sub, nc_h, ws.d_row_ptr, ws.d_col_idx, nullptr);
                rt_precompute_csr_edge_geom_dev(ws.d_P_sub, ws.d_C_sub, nc_h, ws.d_row_ptr, ws.d_col_idx,
                                                ws.d_edge_A, ws.d_edge_inv_r, ws.d_edge_nx, ws.d_edge_ny, ws.d_edge_nz);

                const double dt_h = 2.0e-5 * l_scale;
                double res_h = 1.0;
                iters_out = 0;
                rt_schur_assemble_dev(ws, nc_h, nc_h, nnz, dt_h);
                if(!rt_schur_solve_and_commit_dev(ws, nc_h, nc_h, nnz, dt_h, false, false,
                                                  RT_IMP_PCG_MAX_IT, iters_out, res_h)) {return false;}
                rt_copy_d2h(Ch, ws.d_C_sub, (size_t)nc_h);
                out_dE.resize((size_t)nc_h * (size_t)N_RT_FREQ_BINS);
                for(int i = 0; i < nc_h; i++) {
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        out_dE[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf] = (double)Ch[i].Dt_Rad_E_gamma[kf];
                    }
                }
                /* Isolate the pure transport-gradient contribution to the Rad_Flux update by comparing
                 * a full compact kick against an otherwise identical kick with the transport flux term
                 * (Gradients.Rad_E_gamma_ET / Dt_Rad_Flux) zeroed, so relaxation/velocity terms alone
                 * can never mask a broken transport flux update. */
                rt_copy_d2d(ws.d_P_bak, ws.d_P_sub, (size_t)nc_h);
                rt_copy_d2d(ws.d_C_bak, ws.d_C_sub, (size_t)nc_h);
                std::vector<uint8_t> h_act_h((size_t)nc_h, 1u);
                std::vector<double>  h_dt_h((size_t)nc_h, dt_h);
                rt_copy_h2d(ws.d_act, h_act_h.data(), (size_t)nc_h);
                rt_copy_h2d(ws.d_cdt, h_dt_h.data(),  (size_t)nc_h);
                double fl_h[N_RT_FREQ_BINS] = {0.0};
                rt_apply_compact_kick_and_refresh_dev(ws.d_P_sub, ws.d_C_sub, nc_h, ws.d_act, ws.d_cdt, false,
                                                      nullptr, nullptr, ws.d_cell_floor, fl_h, false);
                rt_copy_d2h(Ch, ws.d_C_sub, (size_t)nc_h);
                std::vector<double> F_full((size_t)nc_h * (size_t)N_RT_FREQ_BINS * 3u, 0.0);
                for(int i = 0; i < nc_h; i++) {
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
#ifdef RT_EVOLVE_FLUX
                        for(int d = 0; d < 3; d++) {
                            F_full[((size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf) * 3u + (size_t)d]
                                = (double)Ch[i].Rad_Flux[kf][d];
                        }
#endif
                    }
                }
                rt_copy_d2d(ws.d_P_sub, ws.d_P_bak, (size_t)nc_h);
                rt_copy_d2d(ws.d_C_sub, ws.d_C_bak, (size_t)nc_h);
                {
                    struct gas_cell_data *d_Chz = ws.d_C_sub;
                    Kokkos::parallel_for("rt_imp_unit_h_zero_trans", Kokkos::RangePolicy<RtExecSpace>(0, nc_h),
                        KOKKOS_LAMBDA(const int i) {
                            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
#ifdef RT_COMPGRAD_EDDINGTON_TENSOR
                                d_Chz[i].Gradients.Rad_E_gamma_ET[kf] = {};
#elif defined(RT_EVOLVE_FLUX)
                                d_Chz[i].Dt_Rad_Flux[kf] = {};
#else
                                (void)d_Chz; (void)i; (void)kf;
#endif
                            }
                        });
                }
                double fl_h0[N_RT_FREQ_BINS] = {0.0};
                rt_apply_compact_kick_and_refresh_dev(ws.d_P_sub, ws.d_C_sub, nc_h, ws.d_act, ws.d_cdt, false,
                                                      nullptr, nullptr, ws.d_cell_floor, fl_h0, false);
                rt_copy_d2h(Ch, ws.d_C_sub, (size_t)nc_h);
                out_dF.resize((size_t)nc_h * (size_t)N_RT_FREQ_BINS * 3u, 0.0);
                for(int i = 0; i < nc_h; i++) {
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
#ifdef RT_EVOLVE_FLUX
                        for(int d = 0; d < 3; d++) {
                            const size_t fi = ((size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf) * 3u + (size_t)d;
                            out_dF[fi] = F_full[fi] - (double)Ch[i].Rad_Flux[kf][d];
                        }
#endif
                    }
                }
                /* Restore pre-kick state for the explicit-FCT invariance check below */
                rt_copy_d2d(ws.d_P_sub, ws.d_P_bak, (size_t)nc_h);
                rt_copy_d2d(ws.d_C_sub, ws.d_C_bak, (size_t)nc_h);

                rt_refresh_compact_gradients_dev(ws.d_P_sub, ws.d_C_sub, nc_h, ws.d_row_ptr, ws.d_col_idx, nullptr);
                std::vector<int> stride1((size_t)nc_h, 1);
                std::vector<double> z_regE((size_t)nc_h * (size_t)N_RT_FREQ_BINS, 0.0);
                std::vector<double> z_regF((size_t)nc_h * (size_t)N_RT_FREQ_BINS * 3u, 0.0);
                std::vector<double> z_regT((size_t)nc_h, 0.0);
                rt_copy_h2d(ws.d_stride,  stride1.data(), (size_t)nc_h);
                rt_copy_h2d(ws.d_reg_dE,  z_regE.data(),  z_regE.size());
                rt_copy_h2d(ws.d_reg_dF,  z_regF.data(),  z_regF.size());
                rt_copy_h2d(ws.d_reg_irT, z_regT.data(),  z_regT.size());
                rt_eval_compact_flux_register_step_dev(ws.d_P_sub, ws.d_C_sub, nc_h, nc_h, ws.d_row_ptr, ws.d_col_idx,
                                                       ws.d_stride, 0, 1.0e-7 * l_scale, ws.d_reg_dE, ws.d_reg_dF, ws.d_reg_irT,
                                                       false, nullptr, ws);
                out_fctE.resize((size_t)nc_h * (size_t)N_RT_FREQ_BINS);
                rt_copy_d2h(out_fctE.data(), ws.d_reg_dE, out_fctE.size());
                return true;
            };

            std::vector<double> dE1, dF1, fct1, dE037, dF037, fct037;
            int it1 = -1, it037 = -2;
            if(run_at_a(1.0, dE1, dF1, fct1, it1) && run_at_a(0.37, dE037, dF037, fct037, it037)) {
                auto rel_l2 = [](const std::vector<double> &a, const std::vector<double> &b) -> double {
                    double d2 = 0.0, r2 = 0.0;
                    for(size_t i = 0; i < a.size(); i++) {
                        const double d = a[i] - b[i];
                        d2 += d * d; r2 += a[i] * a[i];
                    }
                    return (r2 > 0.0) ? sqrt(d2 / r2) : sqrt(d2);
                };
                rel_schur_dE = rel_l2(dE1, dE037);
                rel_schur_dF = rel_l2(dF1, dF037);
                rel_fct_E    = rel_l2(fct1, fct037);
                double n_dE = 0.0, n_dF = 0.0, n_fct = 0.0;
                for(double v : dE1) {n_dE += v * v;}
                for(double v : dF1) {n_dF += v * v;}
                for(double v : fct1) {n_fct += v * v;}
#ifdef RT_EVOLVE_FLUX
                const bool df_nz = (n_dF > 0.0);
#else
                const bool df_nz = true;
                (void)n_dF;
#endif
#ifdef BOX_PERIODIC
                /* Scale-invariant periodic-seam CSR wrap check across +/-L/2 (runs for any boxSize_X > 0). */
                if(boxSize_X > 0.0) {
                    per_ran = 1;
                    const double Lx = (double)boxSize_X;
                    struct particle_data Pp[3];
                    std::memset(Pp, 0, sizeof(Pp));
                    Pp[0].Pos[0] = 0.50 * Lx; Pp[0].KernelRadius = 0.05 * Lx;
                    Pp[1].Pos[0] = 0.01 * Lx; Pp[1].KernelRadius = 0.05 * Lx;
                    Pp[2].Pos[0] = 0.99 * Lx; Pp[2].KernelRadius = 0.05 * Lx;
                    RtImpCsrGraph grp{};
                    per_ok = rt_build_csr_graph(Pp, 3, 3, grp);
                    if(per_ok) {
                        bool has_12 = false, has_21 = false;
                        for(int p = grp.row_ptr[1]; p < grp.row_ptr[2]; p++) {if(grp.col_idx[(size_t)p] == 2) {has_12 = true;}}
                        for(int p = grp.row_ptr[2]; p < grp.row_ptr[3]; p++) {if(grp.col_idx[(size_t)p] == 1) {has_21 = true;}}
                        per_ok = has_12 && has_21;
                    }
                }
#else
                per_ok = true;
#endif
                h_ok = (n_dE > 0.0) && df_nz && (n_fct > 0.0) && per_ok && (std::abs(it1 - it037) <= 1) &&
                       (rel_schur_dE < 1.0e-10) && (rel_schur_dF < 1.0e-10) && (rel_fct_E < 1.0e-10);
            }
        }
        if(!h_ok) {all_ok = false;}
        if(rank == 0) {
            printf("RT_IMPLICIT_SCHUR_UNIT_COMOVING_INVARIANCE ok=%d per_ran=%d per_ok=%d rel_dE=%.3e rel_dF=%.3e rel_fct=%.3e\n",
                   h_ok ? 1 : 0, per_ran, per_ok ? 1 : 0, rel_schur_dE, rel_schur_dF, rel_fct_E);
        }
    }
    } catch(...) {
        all_ok = false;
    }
    {
        int ah_loc = all_ok ? 1 : 0, ah_glob = 0;
        MPI_Allreduce(&ah_loc, &ah_glob, 1, MPI_INT, MPI_LAND, comm);
        if(!ah_glob) {all_ok = false;}
    }

    /* Test I: Multi-rank end-to-end production lazy-drift -> kept-SIDX dirty refresh -> pack ->
     * collective solve -> collective veto -> commit regression with stale exterior ghost donors
     * (both accepted and overlap-rejected) and unequal conserved/predicted ENERGIES & FLUXES. */
    {
        bool i_ok = false;
        int i_diag[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}; /* prime,solve,dirty,ready,veto,sidx,commit,disc,stale */
        int nproc_i = 1;
        MPI_Comm_size(comm, &nproc_i);
        /* Use N_syn=256 (1 core + 1 accepted moving ghost + 1 rejected moving candidate + 253 distant
         * spectators) so 2 query points / 256 = 0.78% < 1% kept-SIDX rebuild threshold, guaranteeing
         * the original owned segment is REUSED (verified via ti_ref & d_compact_xyzh identity). */
        const int n_syn = 256;
        struct particle_data *P_syn = (struct particle_data *)gizmo_gpu_alloc_shared((size_t)n_syn * sizeof(struct particle_data), "rt_imp_testI_P");
        std::vector<struct gas_cell_data> C_syn;
        bool c_alloc_ok = false;
        try {
            C_syn.resize((size_t)n_syn);
            c_alloc_ok = true;
        } catch(...) {
            c_alloc_ok = false;
        }
        gpu_dirty_handle_t dh_obs = -1;
        struct GlobalStateGuard {
            struct particle_data *P_s;
            struct gas_cell_data *C_s;
            struct particle_data *P_syn_own;
            gpu_dirty_handle_t   *dh_ptr;
            struct NODE *Nodes_s;
            struct extNODE *Ext_s;
            int *Next_s;
            int np_s, ng_s;
            int comov_s;
            int outgrown_s;
            int trf_s, maxn_s, numn_s, tbase_s, tslots_s;
            integertime ti_s;
            double tb_s;
            double a_s, a2_s, a3_s, H_s, cfl_s, mgt_s;
            GlobalStateGuard(struct particle_data *p_own, gpu_dirty_handle_t *dhp)
                : P_s(P), C_s(CellP), P_syn_own(p_own), dh_ptr(dhp), Nodes_s(Nodes), Ext_s(Extnodes), Next_s(Nextnode),
                  np_s(NumPart), ng_s(N_gas), comov_s(All.ComovingIntegrationOn),
                  outgrown_s(DomainExtentOutgrownLocal),
                  trf_s(TreeReconstructFlag), maxn_s(MaxNodes), numn_s(Numnodestree),
                  tbase_s(All.TreeNodeIndexBase), tslots_s(All.TreeParticleSlots),
                  ti_s(All.Ti_Current), tb_s(All.Timebase_interval),
                  a_s(All.cf_atime), a2_s(All.cf_a2inv), a3_s(All.cf_a3inv),
                  H_s(All.cf_hubble_a), cfl_s(All.CourantFac), mgt_s(All.MinGasTemp) {}
            ~GlobalStateGuard() {
                g_rt_imp_test_fail_discovery_rank0 = false;
                g_rt_imp_test_allow_notree_scan = false;
                g_rt_imp_test_discovery_hits = 0;
                if(dh_ptr && *dh_ptr >= 0) {gpu_dirty_tracker_unregister(*dh_ptr); *dh_ptr = -1;}
                gpu_step_sidx_invalidate_full();
                P = P_s; CellP = C_s; Nodes = Nodes_s; Extnodes = Ext_s; Nextnode = Next_s;
                NumPart = np_s; N_gas = ng_s;
                All.ComovingIntegrationOn = comov_s;
                DomainExtentOutgrownLocal = outgrown_s;
                TreeReconstructFlag = trf_s; MaxNodes = maxn_s; Numnodestree = numn_s;
                All.TreeNodeIndexBase = tbase_s; All.TreeParticleSlots = tslots_s;
                All.Ti_Current = ti_s; All.Timebase_interval = tb_s;
                All.cf_atime = a_s; All.cf_a2inv = a2_s; All.cf_a3inv = a3_s;
                All.cf_hubble_a = H_s; All.CourantFac = cfl_s; All.MinGasTemp = mgt_s;
                GIZMO_GPU_ENSURE_ALL_FRESH();
                /* Restore any host-walk shadow / device spatial index entries touched during fixture
                 * using a fixed stack array (zero heap allocation inside destructor). */
                if(P_s != nullptr && np_s > 0) {
                    const int n_rest = std::min(256, np_s);
                    int ridx[256];
                    for(int ri = 0; ri < n_rest; ri++) {
                        ridx[ri] = ri;
                        host_walk_shadow_update_particle(ri);
                    }
                    gizmo_mark_kernel_radius_dirty_indices(ridx, n_rest);
                }
                if(P_syn_own) {gizmo_gpu_free_shared(P_syn_own);}
            }
        } g_guard(P_syn, &dh_obs);

        /* Vote collectively on BOTH shared particle + host cell allocations BEFORE entering the test body */
        int alloc_loc = (P_syn != nullptr && c_alloc_ok) ? 1 : 0;
        int alloc_glob = 0;
        MPI_Allreduce(&alloc_loc, &alloc_glob, 1, MPI_INT, MPI_LAND, comm);
        if(alloc_glob) {
        std::memset(P_syn, 0, (size_t)n_syn * sizeof(struct particle_data));
        std::memset(C_syn.data(), 0, (size_t)n_syn * sizeof(struct gas_cell_data));
        All.ComovingIntegrationOn = 0;
        All.Ti_Current = 0;
        const integertime ti_drift_step = (integertime)10000000;
        All.Timebase_interval = 1.0e-10; /* ti_drift_step * Timebase_interval = 1e-3, while dt_i_test >= 30 * Timebase_interval */
        All.cf_atime = All.cf_a2inv = All.cf_a3inv = All.cf_hubble_a = 1.0;
        if(!(All.CourantFac > 0.0)) {All.CourantFac = 0.4;}
        GIZMO_GPU_ENSURE_ALL_FRESH();

        /* Fit fixture geometry & query radii safely inside any periodic box size so spectators in
         * [0.30*l_s, 0.48*l_s] never wrap across +/-L/2 into the core's support. */
        double l_s = 1.0;
#ifdef BOX_PERIODIC
        const double bmin_i = std::min((double)boxSize_X, std::min((double)boxSize_Y, (double)boxSize_Z));
        if(bmin_i > 0.0 && bmin_i < 1.0) {l_s = bmin_i;}
#endif
        const double x_rank   = (nproc_i > 1) ? (0.0015 * l_s * (double)rank / (double)(nproc_i - 1)) : 0.0;
        const double h_syn    = 0.012 * l_s;
        const double r_cut_i  = 0.002 * l_s;
#ifdef FREEZE_HYDRO
        const double ghost_x0 = x_rank + 0.008 * l_s;
        const double rej_x0   = x_rank + 0.088 * l_s;
        const double ghost_vx = 0.0;
#else
        /* Choose ghost_vx so drift (-0.010*l_s) crosses from outside r_core_h_max (0.014*l_s)
         * into core support (0.008*l_s) while keeping looseness*dt <= 0.83 < SIDX_MAX_BOX_GROWTH (1.0),
         * ensuring the kept spatial-index segment is reused rather than rebuilt. */
        const double ghost_x0 = x_rank + 0.018 * l_s;
        const double rej_x0   = x_rank + 0.098 * l_s;
        const double ghost_vx = -10.0 * l_s;
#endif
        for(int idx = 0; idx < n_syn; idx++) {
            P_syn[idx].Type = 0;
            P_syn[idx].ID = (MyIDType)(9000 + n_syn * rank + idx);
            P_syn[idx].Mass = 1.0e-6 * l_s * l_s * l_s;
            if(idx == 0)      {P_syn[idx].Pos[0] = x_rank;   P_syn[idx].Vel[0] = 0.0;}
            else if(idx == 1) {P_syn[idx].Pos[0] = ghost_x0; P_syn[idx].Vel[0] = ghost_vx;}
            else if(idx == 2) {P_syn[idx].Pos[0] = rej_x0;   P_syn[idx].Vel[0] = ghost_vx;}
            else              {P_syn[idx].Pos[0] = l_s * (0.30 + 0.18 * (double)(idx - 3) / (double)(n_syn - 3)); P_syn[idx].Vel[0] = 0.0;}
            P_syn[idx].Pos[1] = 0.0;
            P_syn[idx].Pos[2] = 0.0;
            P_syn[idx].KernelRadius = h_syn;
            P_syn[idx].NumNgb = 32.0;
            P_syn[idx].DrkernNgbFactor = 1.0;
            P_syn[idx].Ti_current = (integertime)0;
#if defined(USE_TIMESTEP_DILATION_FOR_ZOOMS)
            P_syn[idx].TimestepDilationFactor = 1.0;
#endif
            C_syn[(size_t)idx].Mass = P_syn[idx].Mass;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            C_syn[(size_t)idx].MassTrue = P_syn[idx].Mass;
            C_syn[(size_t)idx].ParticleVel[0] = P_syn[idx].Vel[0];
#endif
            C_syn[(size_t)idx].Density = 1.0;
            C_syn[(size_t)idx].VelPred[0] = P_syn[idx].Vel[0];
            C_syn[(size_t)idx].InternalEnergy = 50.0;
            C_syn[(size_t)idx].InternalEnergyPred = 50.0;
            C_syn[(size_t)idx].ConditionNumber = 1.0;
            C_syn[(size_t)idx].NV_T.set_isotropic(1.0);
#ifdef COOLING
            C_syn[(size_t)idx].MeanMolecularWeight = 1.22;
            C_syn[(size_t)idx].Temperature = 1.0e4;
            C_syn[(size_t)idx].Gamma = 5.0 / 3.0;
            C_syn[(size_t)idx].Ne = 0.1;
            C_syn[(size_t)idx].HI = 0.9;
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
            C_syn[(size_t)idx].u_anchor = 50.0;
#endif
#endif
#if defined(EOS_GENERAL) && defined(EOS_CARRIES_YE)
            C_syn[(size_t)idx].Ye = 0.5;
#endif
#ifdef RT_CHEM_PHOTOION
            C_syn[(size_t)idx].HII = 0.1;
#endif
#ifdef RT_INFRARED
            /* Unequal donor (hot core 200 K) vs exterior recipient (cool ghost 20 K) IR temperatures */
            C_syn[(size_t)idx].Radiation_Temperature = (idx == 0) ? 200.0 : 20.0;
            C_syn[(size_t)idx].Dust_Temperature = 20.0;
#endif
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
#ifdef RT_INFRARED
                if(kf == RT_FREQ_BIN_INFRARED && (RT_FREQ_BIN_INFRARED != 0)) {
                    /* Hot core sends IR into cooler exterior ghost so exterior Radiation_Temperature rises */
                    if(idx == 0) {
                        C_syn[0].Rad_E_gamma[kf]      = 2.0;
                        C_syn[0].Rad_E_gamma_Pred[kf] = 2.0;
                        C_syn[0].Rad_Kappa[kf]        = 0.0;
                    } else {
                        C_syn[(size_t)idx].Rad_E_gamma[kf]      = 0.5;
                        C_syn[(size_t)idx].Rad_E_gamma_Pred[kf] = 0.5;
                        C_syn[(size_t)idx].Rad_Kappa[kf]        = 0.0;
                    }
                } else
#endif
                if(idx == 0) {
                    C_syn[0].Rad_E_gamma[kf]      = 0.0;
                    C_syn[0].Rad_E_gamma_Pred[kf] = 0.0;
                    C_syn[0].Rad_Kappa[kf]        = 0.1;
                } else {
                    /* Unequal conserved & predicted ENERGIES (1.0 vs 0.9) and FLUXES (0.2*c_r vs 0.7*c_r):
                     * conserved surplus = 0.8, predicted surplus = 0.2 -> predicted pair constrains transfer. */
                    C_syn[(size_t)idx].Rad_E_gamma[kf]      = 1.0;
                    C_syn[(size_t)idx].Rad_E_gamma_Pred[kf] = 0.9;
                    C_syn[(size_t)idx].Rad_Kappa[kf]        = 0.0;
#ifdef RT_EVOLVE_FLUX
                    C_syn[(size_t)idx].Rad_Flux[kf][0]      = (MyFloat)(0.2 * C_LIGHT_CODE_REDUCED);
                    C_syn[(size_t)idx].Rad_Flux_Pred[kf][0] = (MyFloat)(0.7 * C_LIGHT_CODE_REDUCED);
#endif
                }
#ifdef RT_FLUXLIMITER
                C_syn[(size_t)idx].Rad_Flux_Limiter[kf] = 1.0;
#endif
                C_syn[(size_t)idx].ET[kf].set_isotropic(1.0 / 3.0);
            }
        }
        P = P_syn; CellP = C_syn.data();
        NumPart = n_syn; N_gas = n_syn;
        Nodes = nullptr; Extnodes = nullptr; Nextnode = nullptr;
        g_rt_imp_test_allow_notree_scan = true;

        /* Prime the kept device spatial index at Ti_Current=0 with the stale pre-drift positions
         * and record segment identity (ti_ref, d_compact_xyzh) to verify reuse without rebuild. */
        gpu_step_sidx_invalidate_full();
        bool prime_ok = false;
        {
            int q0 = 0;
            gpu_neighbor_list_t gnl_prime = {};
            try {
                gpu_ngb_list_build(P_syn, n_syn, &q0, 1, NGB_SEARCH_SYMMETRIC, 1, &gnl_prime, gpu_step_sidx_ptr(),
                                   1.0, nullptr, nullptr, "rt_imp_testI_prime");
                prime_ok = true;
            } catch(...) {
                prime_ok = false;
            }
            gpu_ngb_list_free(&gnl_prime);
        }
        const integertime ti_ref_prime = gpu_step_sidx_ptr()->owned.ti_ref;
        const double *xyzh_prime = gpu_step_sidx_ptr()->owned.d_compact_xyzh;

        /* Advance global clock to Ti_Current=ti_drift_step; core 0 & spectators 3..255 are current while
         * moving candidates 1 & 2 remain stale at 0. Register a clean spatial dirty-tracker observer
         * right before the solve so suppressing gizmo_mark_kernel_radius_dirty_indices MUST fail. */
        All.Ti_Current = ti_drift_step;
        P_syn[0].Ti_current = ti_drift_step;
        for(int idx = 3; idx < n_syn; idx++) {P_syn[idx].Ti_current = ti_drift_step;}
        GIZMO_GPU_ENSURE_ALL_FRESH();
        dh_obs = gpu_dirty_tracker_register(0, n_syn, /*start_clean=*/1, GPU_DIRTY_FIELD_SPATIAL, 0);
        const bool pre_clean_ok = (dh_obs >= 0) && (gpu_dirty_tracker_popcount(dh_obs) == 0);
        if(gpu_step_sidx_ptr()->owned.dirty_handle >= 0) {
            gpu_dirty_tracker_clear(gpu_step_sidx_ptr()->owned.dirty_handle);
        }

        const int core_idx[1] = {0};
        const double x_ctr[3] = {0.0, 0.0, 0.0};
        const double u_end[1] = {50.0};
        /* Choose CFL-scaled dt_w (~3e-4 * l_s / c_r) so multi-rank exterior ghost transfer is O(0.03) —
         * strictly > 1e-4, strictly below the 0.198 predicted surplus (no ghost cap binding), and >= 1 Timebase_interval. */
        const double dt_i_test = 3.0e-4 * l_s / std::max(1.0, (double)C_LIGHT_CODE_REDUCED);
        RtImplicitRegionResult res_i{};
        const bool solve_ok = rt_implicit_solve_region_collective(
            comm, 0ULL, RT_IMPLICIT_MODE_SCHUR_PCG, /*is_modeb=*/false,
            /*allow_explicit_fallback=*/false, /*allow_nonfatal_probe=*/true,
            dt_i_test, x_ctr, r_cut_i,
            core_idx, 1, nullptr, nullptr, u_end, nullptr, 0,
            res_i, nullptr, /*k_macro_override=*/1, /*apply_rad_pressure=*/false);
#if defined(RT_M1) && !(defined(COOLING) && defined(COOLING_SOLVE_IN_HOST_LIBRARY))
        bool veto_ok = false, sidx_ok = false, commit_ok = false;
        bool disc_fail_ok = false, stale_tree_ok = false;
        const double off_tol = (sizeof(MyFloat) >= 8) ? 1.0e-12 : 1.0e-5;
        /* Verify dirty marks were emitted for BOTH candidate 1 (accepted) and candidate 2 (overlap-rejected)
         * BEFORE the kept-SIDX query consumes the segment's dirty bits (removing the batch dirty mark fails here!). */
        struct DirtyObs { int count; bool saw1; bool saw2; } obs = {0, false, false};
        if(dh_obs >= 0) {
            gpu_dirty_tracker_consume(dh_obs, [](int j, void *ud) {
                auto *o = (DirtyObs *)ud;
                o->count++;
                if(j == 1) {o->saw1 = true;}
                if(j == 2) {o->saw2 = true;}
            }, &obs);
        }
        const int seg_dh = gpu_step_sidx_ptr()->owned.dirty_handle;
        const bool dirty_marked_ok = pre_clean_ok && obs.saw1 && obs.saw2 && (obs.count == 2) &&
                                     (seg_dh >= 0 && gpu_dirty_tracker_popcount(seg_dh) >= 2);
        /* Collective readiness gate BEFORE entering any collective validation vote (MPI-safe!) */
        int ready_loc = (prime_ok && solve_ok && res_i.valid && dirty_marked_ok && res_i.ext_ghost_idx.size() == 1u &&
                         res_i.ext_ghost_idx[0] == 1 && P_syn[1].Ti_current == All.Ti_Current &&
                         P_syn[2].Ti_current == All.Ti_Current) ? 1 : 0;
        int ready_glob = 0;
        MPI_Allreduce(&ready_loc, &ready_glob, 1, MPI_INT, MPI_LAND, comm);
        if(ready_glob) {
            double ec_pre[N_RT_FREQ_BINS], ep_pre[N_RT_FREQ_BINS];
            for(int b = 0; b < N_RT_FREQ_BINS; b++) {
                ec_pre[b] = (double)CellP[1].Rad_E_gamma[b];
                ep_pre[b] = (double)CellP[1].Rad_E_gamma_Pred[b];
            }
            /* 1) Predicted-only overdraft on rank 0 ONLY (injected in-place without copying res_i
             *    so no host allocation can throw before the collective veto) must trigger collective
             *    veto on ALL ranks and leave live CellP completely untouched on every rank. */
            const double saved_dE0 = res_i.ext_ghost_dE[0];
            if(rank == 0) {res_i.ext_ghost_dE[0] = -0.35;} /* 1.0-0.35=0.65>=0.2 ok, 0.9-0.35=0.55<0.7 BAD! */
            const bool glob_bad_ok = rt_implicit_validate_commit_collective(comm, 1, res_i);
            const bool loc_bad_commit = (rank == 0) ? rt_implicit_apply_region_commit(core_idx, 1, &res_i, nullptr, 0.0, nullptr) : false;
            res_i.ext_ghost_dE[0] = saved_dE0;
            const bool live_untouched = (std::fabs((double)CellP[1].Rad_E_gamma[0] - ec_pre[0]) < off_tol) &&
                                        (std::fabs((double)CellP[1].Rad_E_gamma_Pred[0] - ep_pre[0]) < off_tol) &&
                                        (std::fabs((double)CellP[0].Rad_E_gamma[0]) < off_tol);
            veto_ok = (!glob_bad_ok) && (!loc_bad_commit) && live_untouched;

            /* 2) After the collective veto (no live commit), query the KEPT device spatial index
             *    (2/256 = 0.78% < 1% rebuild threshold) at the post-drift locations of BOTH slot 1
             *    (accepted) and slot 2 (rejected by overlap), asserting the original owned segment
             *    was REUSED (ti_ref & d_compact_xyzh unchanged) and consumed the dirty marks! */
            {
                int q_ids[2] = {0, 1};
                double q_pos[6] = {x_rank, 0.0, 0.0, x_rank + 0.088 * l_s, 0.0, 0.0};
                double q_rad[2] = {h_syn, 0.006 * l_s};
                gpu_neighbor_list_t gnl_chk = {};
                bool reused_seg = false, found_1 = false, found_2 = false, qbuf_ok = false;
                try {
                    gpu_ngb_list_build(P_syn, n_syn, q_ids, 2, NGB_SEARCH_SYMMETRIC, 1, &gnl_chk, gpu_step_sidx_ptr(),
                                       1.0, q_rad, q_pos, "rt_imp_testI_dirty_chk");
                    reused_seg = (gpu_step_sidx_ptr()->owned.valid != 0) &&
                                 (gpu_step_sidx_ptr()->owned.ti_ref == ti_ref_prime) &&
                                 (gpu_step_sidx_ptr()->owned.d_compact_xyzh == xyzh_prime) &&
                                 (gpu_step_sidx_ptr()->owned.dirty_handle >= 0) &&
                                 (gpu_dirty_tracker_popcount(gpu_step_sidx_ptr()->owned.dirty_handle) == 0);
                    std::vector<int> ngb_h((size_t)std::max<int64_t>(1, gnl_chk.total_pairs), -1);
                    if(gnl_chk.total_pairs > 0) {gpu_ngb_copy_neighbors_to_host(&gnl_chk, ngb_h.data());}
                    if(gnl_chk.offsets && gnl_chk.num_active == 2) {
                        for(int k = gnl_chk.offsets[0]; k < gnl_chk.offsets[1]; k++) {if(ngb_h[(size_t)k] == 1) {found_1 = true;}}
                        for(int k = gnl_chk.offsets[1]; k < gnl_chk.offsets[2]; k++) {if(ngb_h[(size_t)k] == 2) {found_2 = true;}}
                    }
                    qbuf_ok = true;
                } catch(...) {
                    qbuf_ok = false;
                }
                gpu_ngb_list_free(&gnl_chk);
                sidx_ok = qbuf_ok && reused_seg && found_1 && found_2;
            }

            /* 3) Valid result must pass collective validation & commit, deduct identical dE < 0 from
             *    both conserved & predicted energies (verified against pre-commit values), preserve
             *    the energy offset, and remain realizable. */
            const bool glob_good_ok = rt_implicit_validate_commit_collective(comm, 1, res_i);
            const bool loc_good_commit = glob_good_ok && rt_implicit_apply_region_commit(core_idx, 1, &res_i, nullptr, 0.0, nullptr);
            if(loc_good_commit) {
                commit_ok = true;
#ifdef RT_INFRARED
                if(res_i.ext_ghost_ir_tw.size() != 1u || res_i.ext_ghost_ir_tmax.size() != 1u) {
                    commit_ok = false;
                }
#endif
                for(int b = 0; b < N_RT_FREQ_BINS && commit_ok; b++) {
                    const double ec = (double)CellP[1].Rad_E_gamma[b];
                    const double ep = (double)CellP[1].Rad_E_gamma_Pred[b];
                    const double dE_g = res_i.ext_ghost_dE[(size_t)b];
#ifdef RT_INFRARED
                    if(b == RT_FREQ_BIN_INFRARED && (RT_FREQ_BIN_INFRARED != 0)) {
                        /* Hot core -> cool exterior ghost: positive IR energy, positive T-weighted return,
                         * heated Radiation_Temperature, and refreshed Rad_Kappa matching rt_kappa(). */
                        const double tr_new = (double)CellP[1].Radiation_Temperature;
                        const double k_ref = (double)rt_kappa(1, RT_FREQ_BIN_INFRARED, P, CellP);
                        const double k_now = (double)CellP[1].Rad_Kappa[RT_FREQ_BIN_INFRARED];
                        if(!(dE_g > 1.0e-4) || !(res_i.ext_ghost_ir_tw[0] > 0.0) ||
                           !(res_i.ext_ghost_ir_tmax[0] >= 199.9) ||
                           !(tr_new > 20.01) || !(tr_new <= 200.0) ||
                           !(std::fabs(k_now - k_ref) <= off_tol * (1.0 + std::fabs(k_ref))) ||
                           !(std::fabs(ec - (ec_pre[b] + dE_g)) < off_tol) ||
                           !(std::fabs(ep - (ep_pre[b] + dE_g)) < off_tol)) {
                            commit_ok = false;
                        }
                        continue;
                    }
#endif
                    if(!(dE_g < -1.0e-4) || !(ec >= 0.2) || !(ep >= 0.7) ||
                       !(std::fabs(ec - (ec_pre[b] + dE_g)) < off_tol) ||
                       !(std::fabs(ep - (ep_pre[b] + dE_g)) < off_tol) ||
                       !(std::fabs((ec - ep) - (ec_pre[b] - ep_pre[b])) < off_tol)) {
                        commit_ok = false;
                    }
                }
            }
#ifdef RT_INFRARED
            /* 4) IR exterior-ghost edge cases (runs even when RT_FREQ_BIN_INFRARED == 0;
             *    mutates res_i in-place with collective synchronization across all ranks):
             *    (a) zero-net-energy mixed-temperature heating (dE==0, dTE<0) heats T_rad & refreshes kappa;
             *    (b) strong cooling obeys native get_min_allowed_dustIRrad_temperature() (incl. MinGasTemp>2.73 under GALSF);
             *    (c) missing ext_ghost_ir_tw or nonzero weighted return on an ineligible ghost fails validation. */
            int c4_loc = commit_ok ? 1 : 0, c4_glob = 0;
            MPI_Allreduce(&c4_loc, &c4_glob, 1, MPI_INT, MPI_LAND, comm);
            if(c4_glob) {
                All.MinGasTemp = 15.0;
                const double tmin_expect = std::max(get_min_allowed_dustIRrad_temperature(), (double)MIN_REAL_NUMBER);
                std::fill(res_i.ext_ghost_dE.begin(), res_i.ext_ghost_dE.end(), 0.0);
                /* (a) Zero-net-energy heating */
                CellP[1].Rad_E_gamma[RT_FREQ_BIN_INFRARED]      = (MyFloat)1.0;
                CellP[1].Rad_E_gamma_Pred[RT_FREQ_BIN_INFRARED] = (MyFloat)1.0;
                CellP[1].Radiation_Temperature = (MyFloat)20.0;
                CellP[1].Rad_Kappa[RT_FREQ_BIN_INFRARED] = (MyFloat)0.0;
                res_i.ext_ghost_ir_tw[0]   = -0.02; /* 1/20 - 0.02 = 0.03 -> T_new = 33.33 K in (20, 200] */
                res_i.ext_ghost_ir_tmax[0] = 200.0;
                const bool ok_znet = rt_implicit_validate_commit_collective(comm, 1, res_i) &&
                                     rt_implicit_apply_region_commit(core_idx, 1, &res_i, nullptr, 0.0, nullptr);
                const double t_znet = (double)CellP[1].Radiation_Temperature;
                const double k_zref = (double)rt_kappa(1, RT_FREQ_BIN_INFRARED, P, CellP);
                const double k_znow = (double)CellP[1].Rad_Kappa[RT_FREQ_BIN_INFRARED];
                if(!ok_znet || !(t_znet > 30.0 && t_znet < 36.0) ||
                   !(std::fabs(k_znow - k_zref) <= off_tol * (1.0 + std::fabs(k_zref)))) {
                    commit_ok = false;
                }
                /* (b) Mixed-sign opposite-direction exchange (E=1, T0=80K, +1.6 at 100K, -1.2 at 80K =>
                 *     dE=+0.4, dTE=+0.001, dE/dTE=400K) MUST stay bounded by hottest donor (100K)! */
                CellP[1].Rad_E_gamma[RT_FREQ_BIN_INFRARED]      = (MyFloat)1.0;
                CellP[1].Rad_E_gamma_Pred[RT_FREQ_BIN_INFRARED] = (MyFloat)1.0;
                CellP[1].Radiation_Temperature = (MyFloat)80.0;
                res_i.ext_ghost_dE[RT_FREQ_BIN_INFRARED] = 0.4;
                res_i.ext_ghost_ir_tw[0]   = 0.001;
                res_i.ext_ghost_ir_tmax[0] = 100.0;
                const bool ok_mix = rt_implicit_validate_commit_collective(comm, 1, res_i) &&
                                    rt_implicit_apply_region_commit(core_idx, 1, &res_i, nullptr, 0.0, nullptr);
                const double t_mix = (double)CellP[1].Radiation_Temperature;
                if(!ok_mix || !(t_mix > 80.0 && t_mix <= 100.0 + 1.0e-9)) {commit_ok = false;}
                res_i.ext_ghost_dE[RT_FREQ_BIN_INFRARED] = 0.0;
                /* (c) Native temperature floor check (GALSF -> MinGasTemp=15K, non-GALSF -> MIN_REAL_NUMBER) */
                CellP[1].Radiation_Temperature = (MyFloat)20.0;
                res_i.ext_ghost_ir_tw[0]   = 1.0e12;
                res_i.ext_ghost_ir_tmax[0] = 0.0;
                const bool ok_cool = rt_implicit_validate_commit_collective(comm, 1, res_i) &&
                                     rt_implicit_apply_region_commit(core_idx, 1, &res_i, nullptr, 0.0, nullptr);
                const double t_cool = (double)CellP[1].Radiation_Temperature;
#ifdef GALSF
                if(!ok_cool || !(std::fabs(tmin_expect - 15.0) < 1.0e-5) ||
                   !(std::fabs(t_cool - tmin_expect) < 1.0e-5)) {commit_ok = false;}
#else
                if(!ok_cool || !(t_cool >= tmin_expect && t_cool < 1.0e-6)) {commit_ok = false;}
#endif
                /* (d) Nonzero weighted return on ineligible ghost, missing IR payload, or nonempty payload with
                 *     empty ext_ghost_idx MUST all be rejected by BOTH collective & local validation. */
                const MyFloat saved_m1 = P_syn[1].Mass;
                if(rank == 0) {P_syn[1].Mass = 0;}
                const bool ok_inel_c = rt_implicit_validate_commit_collective(comm, 1, res_i);
                const bool ok_inel_l = (rank == 0) ? rt_implicit_apply_region_commit(core_idx, 1, &res_i, nullptr, 0.0, nullptr) : false;
                P_syn[1].Mass = saved_m1;
                res_i.ext_ghost_ir_tw.clear();
                const bool ok_miss_c = rt_implicit_validate_commit_collective(comm, 1, res_i);
                const bool ok_miss_l = rt_implicit_apply_region_commit(core_idx, 1, &res_i, nullptr, 0.0, nullptr);
                res_i.ext_ghost_idx.clear();
                const bool ok_mal_c = rt_implicit_validate_commit_collective(comm, 1, res_i);
                const bool ok_mal_l = rt_implicit_apply_region_commit(core_idx, 1, &res_i, nullptr, 0.0, nullptr);
                res_i.n_local_gas = 0;
                const bool ok_mal_ng0 = rt_implicit_apply_region_commit(nullptr, 0, &res_i, nullptr, 0.0, nullptr);
                if(ok_miss_c || ok_miss_l || ok_inel_c || ok_inel_l || ok_mal_c || ok_mal_l || ok_mal_ng0) {commit_ok = false;}
            }
#endif
            /* 5) One-rank discovery-allocation failure after a live drift on rank 0 MUST fire on
             *    exactly one rank, trigger collective rejection on ALL ranks, and publish slot 1 dirty. */
            {
                All.Ti_Current = 2 * ti_drift_step;
                P_syn[0].Ti_current = 2 * ti_drift_step;
                for(int idx = 2; idx < n_syn; idx++) {P_syn[idx].Ti_current = 2 * ti_drift_step;}
                P_syn[1].Pos[0] = ghost_x0;
                P_syn[1].Ti_current = ti_drift_step; /* stale on all ranks -> drifts back into core support before push_back */
                GIZMO_GPU_ENSURE_ALL_FRESH();
                if(dh_obs >= 0) {gpu_dirty_tracker_clear(dh_obs);}
                g_rt_imp_test_discovery_hits = 0;
                g_rt_imp_test_fail_discovery_rank0 = true;
                RtImplicitRegionResult res_df{};
                const bool df_solve = rt_implicit_solve_region_collective(
                    comm, 0ULL, RT_IMPLICIT_MODE_SCHUR_PCG, /*is_modeb=*/false,
                    /*allow_explicit_fallback=*/false, /*allow_nonfatal_probe=*/true,
                    dt_i_test, x_ctr, r_cut_i,
                    core_idx, 1, nullptr, nullptr, u_end, nullptr, 0,
                    res_df, nullptr, /*k_macro_override=*/1, /*apply_rad_pressure=*/false);
                g_rt_imp_test_fail_discovery_rank0 = false;
                int hits_loc = g_rt_imp_test_discovery_hits, hits_glob = 0;
                MPI_Allreduce(&hits_loc, &hits_glob, 1, MPI_INT, MPI_SUM, comm);
                bool saw1_df = false;
                if(dh_obs >= 0) {
                    gpu_dirty_tracker_consume(dh_obs, [](int j, void *ud) {
                        if(j == 1) {*(bool *)ud = true;}
                    }, &saw1_df);
                }
                disc_fail_ok = (hits_glob == 1) && (!df_solve) && (!res_df.valid) &&
                               (P_syn[1].Ti_current == All.Ti_Current) && saw1_df;
            }
            /* 6) Pending tree rebuild (TreeReconstructFlag != 0) with allocated tree arrays linking
             *    the root (index 2 = TreeNodeIndexBase = TreeParticleSlots) to slot 1 MUST decline
             *    collectively without walking the stale tree or drifting slot 1 on the flagged rank,
             *    while the clear-flag control (TreeReconstructFlag = 0) walks root -> slot 1, drifts it,
             *    and publishes slot 1 dirty. */
            {
                struct NODE dummy_nodes[4] = {};
                struct extNODE dummy_ext[4] = {};
                int dummy_next[4] = {-1, -1, -1, -1};
                dummy_nodes[2].center[0] = (MyFloat)x_rank;
                dummy_nodes[2].len = (MyFloat)l_s;
                dummy_nodes[2].Ti_current = All.Ti_Current;
                dummy_nodes[2].u.d.nextnode = 1;  /* links root directly to stale exterior ghost slot 1 */
                dummy_nodes[2].u.d.sibling  = -1;
                dummy_ext[2].hmax = (MyFloat)h_syn;
                Nodes = dummy_nodes;
                Extnodes = dummy_ext;
                Nextnode = dummy_next;
                All.TreeParticleSlots = 2;
                All.TreeNodeIndexBase = 2;
                MaxNodes = 2;
                Numnodestree = 1;
                g_rt_imp_test_allow_notree_scan = false;
                /* (6a) Rank 0 pending rebuild -> collective decline; rank 0 MUST NOT walk or drift slot 1 */
                TreeReconstructFlag = (rank == 0) ? 1 : 0;
                P_syn[1].Pos[0] = ghost_x0;
                P_syn[1].Ti_current = ti_drift_step;
                GIZMO_GPU_ENSURE_ALL_FRESH();
                if(dh_obs >= 0) {gpu_dirty_tracker_clear(dh_obs);}
                RtImplicitRegionResult res_tr{};
                const bool tr_solve = rt_implicit_solve_region_collective(
                    comm, 0ULL, RT_IMPLICIT_MODE_SCHUR_PCG, /*is_modeb=*/false,
                    /*allow_explicit_fallback=*/false, /*allow_nonfatal_probe=*/true,
                    dt_i_test, x_ctr, r_cut_i,
                    core_idx, 1, nullptr, nullptr, u_end, nullptr, 0,
                    res_tr, nullptr, /*k_macro_override=*/1, /*apply_rad_pressure=*/false);
                const bool flag_ok = (!tr_solve) && (!res_tr.valid) &&
                                     ((rank != 0) || ((P_syn[1].Ti_current == ti_drift_step) &&
                                                      (dh_obs >= 0 && gpu_dirty_tracker_popcount(dh_obs) == 0)));
                /* (6b) Clear-flag positive control -> root->slot 1 IS walked, slot 1 drifted & marked dirty */
                TreeReconstructFlag = 0;
                P_syn[1].Pos[0] = ghost_x0;
                P_syn[1].Ti_current = ti_drift_step;
                GIZMO_GPU_ENSURE_ALL_FRESH();
                if(dh_obs >= 0) {gpu_dirty_tracker_clear(dh_obs);}
                RtImplicitRegionResult res_clr{};
                const bool clr_solve = rt_implicit_solve_region_collective(
                    comm, 0ULL, RT_IMPLICIT_MODE_SCHUR_PCG, /*is_modeb=*/false,
                    /*allow_explicit_fallback=*/false, /*allow_nonfatal_probe=*/true,
                    dt_i_test, x_ctr, r_cut_i,
                    core_idx, 1, nullptr, nullptr, u_end, nullptr, 0,
                    res_clr, nullptr, /*k_macro_override=*/1, /*apply_rad_pressure=*/false);
                bool saw1_clr = false;
                if(dh_obs >= 0) {
                    gpu_dirty_tracker_consume(dh_obs, [](int j, void *ud) {
                        if(j == 1) {*(bool *)ud = true;}
                    }, &saw1_clr);
                }
                Nodes = nullptr; Extnodes = nullptr; Nextnode = nullptr;
                const bool ctrl_ok = clr_solve && res_clr.valid &&
                                     (P_syn[1].Ti_current == All.Ti_Current) && saw1_clr &&
                                     (res_clr.ext_ghost_idx.size() == 1u && res_clr.ext_ghost_idx[0] == 1);
                stale_tree_ok = flag_ok && ctrl_ok;
            }
            commit_ok = commit_ok && disc_fail_ok && stale_tree_ok;
        }
        i_diag[0] = prime_ok ? 1 : 0;
        i_diag[1] = solve_ok ? 1 : 0;
        i_diag[2] = dirty_marked_ok ? 1 : 0;
        i_diag[3] = ready_glob ? 1 : 0;
        i_diag[4] = veto_ok ? 1 : 0;
        i_diag[5] = sidx_ok ? 1 : 0;
        i_diag[6] = commit_ok ? 1 : 0;
        i_diag[7] = disc_fail_ok ? 1 : 0;
        i_diag[8] = stale_tree_ok ? 1 : 0;
        i_ok = veto_ok && sidx_ok && commit_ok;
#else
        /* Non-M1 or host-library-cooling builds must decline cleanly BEFORE any live drift/dirty mark */
        i_diag[0] = prime_ok ? 1 : 0;
        i_diag[1] = solve_ok ? 1 : 0;
        i_ok = prime_ok && (!solve_ok) && pre_clean_ok && (gpu_dirty_tracker_popcount(dh_obs) == 0) &&
               (P_syn[1].Ti_current == (integertime)0) &&
               (std::fabs((double)P_syn[1].Pos[0] - ghost_x0) < 1.0e-15);
#endif
        }
        int i_ok_loc = i_ok ? 1 : 0, i_ok_glob = 0;
        int i_diag_glob[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        MPI_Allreduce(&i_ok_loc, &i_ok_glob, 1, MPI_INT, MPI_MIN, comm);
        MPI_Allreduce(i_diag, i_diag_glob, 9, MPI_INT, MPI_MIN, comm);
        if(!i_ok_glob) {all_ok = false;}
        if(rank == 0) {
            printf("RT_IMPLICIT_SCHUR_UNIT_PROD_GHOST_ROUNDTRIP ok=%d nproc=%d prime=%d solve=%d dirty=%d ready=%d veto=%d sidx=%d commit=%d disc=%d stale=%d\n",
                   i_ok_glob, nproc_i, i_diag_glob[0], i_diag_glob[1], i_diag_glob[2], i_diag_glob[3], i_diag_glob[4], i_diag_glob[5], i_diag_glob[6], i_diag_glob[7], i_diag_glob[8]);
        }
    }

    int loc_i = all_ok ? 1 : 0, glob_i = 0;
    MPI_Allreduce(&loc_i, &glob_i, 1, MPI_INT, MPI_LAND, comm);
    if(rank == 0) {
        printf("RT_IMPLICIT_SCHUR_UNIT_ALL ok=%d\n", glob_i);
        fflush(stdout);
    }
    return glob_i != 0;
}
#endif /* RT_IMPLICIT_SCHUR_SELF_TEST */


#endif /* RT_IMPLICIT_SCHUR_CORE && RADTRANSFER */
