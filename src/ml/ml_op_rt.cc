/* ============================================================================
 * GIZMO-ML General Multi-Group M1 Radiative Transfer & Coupled RT-Thermo
 * Operator (`src/ml/ml_op_rt.cc`)
 *
 * Compiled as a GPU_OBJ (`nvcc_wrapper` / HIP / OpenMP). Strictly geometry-
 * and IC-agnostic; 0 bytes added to P[]/CellP[]; 0 env-var knobs.
 *
 * Reuses GIZMO's native KOKKOS_INLINE_FUNCTION kernels on compact multi-threaded
 * host Kokkos (`Kokkos::DefaultHostExecutionSpace`) scratch (P_sub, C_sub) arrays
 * as single source of truth:
 *   - compute_finitevol_faces()
 *   - gradient_slope_limiter_settings_for_vals() + gradient_transport_finalize_rt_impl()
 *   - rt_diffusion_explicit_compute_pair_impl()
 *   - rt_source_injection_pair_body()
 *   - rt_apply_radpressure_work_cell()
 *   - rt_update_driftkick[_and_ir_kappa]()
 *   - rt_eddington_update_calculation()
 *   - timestep_radiation_courant()
 *   - ml_rt_chem_step_scratch_cells()      (host entry in rt_chem.cc)
 *   - ml_cooling_step_scratch_cells()      (host entry in cooling.cc)
 * ============================================================================ */

#include <Kokkos_Core.hpp>
#include <mpi.h>
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"

#if defined(ML_NEURAL_POTENTIAL) && defined(RADTRANSFER)

#define GIZMO_TIMESTEP_ASSIGN_HOST
#include "../core/timestep_functions.h"
#undef GIZMO_TIMESTEP_ASSIGN_HOST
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
#include "ml_engine.h"
#include "ml_op_cooling.h"
#include "ml_op_rt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

/* Hard memory & iteration caps (fail-closed veto, never silent truncation) */
constexpr int    ML_RT_MAX_CORE_GAS   = 32768;
constexpr int    ML_RT_MAX_GHOST_GAS  = 8192;
constexpr int    ML_RT_MAX_SOURCES    = 4096;
constexpr int    ML_RT_MAX_SUBSTEPS   = 65536;
constexpr int    ML_RT_MAX_GEO_SEGS   = 8;
constexpr int    ML_RT_PICARD_MAX_IT  = 8;
constexpr int    ML_RT_PCG_MAX_IT     = 128;
constexpr double ML_RT_PCG_REL_TOL    = 1.0e-6;
constexpr double ML_RT_PICARD_REL_TOL = 1.0e-3;
constexpr double ML_RT_FLOOR_MAX_FRAC = 1.0e-4;
constexpr double ML_RT_MODEB_CUT_TOL  = 0.05;

/* Neural warm-start MLP dimensions: band-conditioned (12 -> 32 -> 32 -> 2)
 * Inputs: [log_u_i, log_u_nbr_mean, log_u_nbr_max, log_tau_i, log_tau_nbr,
 *          log_c_dt_h, f_red_i, log_src_ratio, log_rho_i, xi_u_gas, band_frac, is_ir]
 * Outputs: [dlog_u_rad, dlog_f_scale] */
constexpr int ML_RT_NN_IN  = 12;
constexpr int ML_RT_NN_H   = 24;
constexpr int ML_RT_NN_OUT = 2;

template <typename T>
KOKKOS_INLINE_FUNCTION
Vec3<T> rt_make_vec3(T x, T y, T z)
{
    Vec3<T> v = {};
    v[0] = x; v[1] = y; v[2] = z;
    return v;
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
struct MlRtPairLocal {
    MyDouble Mass;
    MyDouble Density;
    MyFloat  ConditionNumber;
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

struct MlRtPairOut {
    MyDouble Dt_Rad_E_gamma[N_RT_FREQ_BINS];
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    Vec3<MyDouble> Dt_Rad_Flux[N_RT_FREQ_BINS];
#endif
#ifdef RT_INFRARED
    MyDouble Dt_Rad_E_gamma_T_weighted_IR;
#endif
};

/* Inline register-only 12->32->32->2 tanh-tanh-linear forward evaluation matching Engine 1 */
KOKKOS_INLINE_FUNCTION
void rt_mlp_eval_dev(const double *par, const double xin[ML_RT_NN_IN], double yout[ML_RT_NN_OUT])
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

/* Global persistent context for ml_op_rt (0 bytes in P/CellP; cleaned up in ml_op_rt_finalize) */
struct MlOpRtCtx {
    int       op_id           = -1;
    int       published       = 0;
    int       validated_xwin  = 0; /* cross-window validated on Window 1 before deploying on w >= 2 */
    int       windows_seen    = 0;
    int       finalized       = 0;
    uint64_t  next_pub_tok    = 850000ULL;
    double    last_val_rmse   = 1.0;
    MlRtNormBox norm{};

    /* Persistent UVM/SharedSpace scratch buffers for compact (P_sub, C_sub) (<= 130 MB cap) */
    struct particle_data *P_sub = nullptr;
    struct gas_cell_data *C_sub = nullptr;
    int       sub_cap         = 0;

    /* Telemetry counters */
    uint64_t  stat_calls           = 0ULL;
    uint64_t  stat_substeps        = 0ULL;
    uint64_t  stat_cap_vetoes      = 0ULL;
    uint64_t  stat_guard_fallbacks = 0ULL;
    uint64_t  stat_fct_hits        = 0ULL;
    double    stat_train_ms        = 0.0;
    double    stat_eval_ms         = 0.0;
};

static MlOpRtCtx g_rt_ctx{};

static bool rt_ensure_scratch_cap(int need)
{
    if(need <= g_rt_ctx.sub_cap && g_rt_ctx.P_sub && g_rt_ctx.C_sub) {return true;}
    if(need <= 0 || need > (ML_RT_MAX_CORE_GAS + ML_RT_MAX_GHOST_GAS)) {return false;}
    Kokkos::fence();
    if(g_rt_ctx.C_sub) {gizmo_gpu_free_shared(g_rt_ctx.C_sub); g_rt_ctx.C_sub = nullptr;}
    if(g_rt_ctx.P_sub) {gizmo_gpu_free_shared(g_rt_ctx.P_sub); g_rt_ctx.P_sub = nullptr;}
    g_rt_ctx.sub_cap = 0;
    g_rt_ctx.P_sub = (struct particle_data *)gizmo_gpu_alloc_shared((size_t)need * sizeof(struct particle_data), NULL);
    g_rt_ctx.C_sub = (struct gas_cell_data *)gizmo_gpu_alloc_shared((size_t)need * sizeof(struct gas_cell_data), NULL);
    if(!g_rt_ctx.P_sub || !g_rt_ctx.C_sub) {
        if(g_rt_ctx.C_sub) {gizmo_gpu_free_shared(g_rt_ctx.C_sub); g_rt_ctx.C_sub = nullptr;}
        if(g_rt_ctx.P_sub) {gizmo_gpu_free_shared(g_rt_ctx.P_sub); g_rt_ctx.P_sub = nullptr;}
        return false;
    }
    g_rt_ctx.sub_cap = need;
    return true;
}

/* Compact wire row for deterministic MPI_Allgatherv across ranks (ID-sorted) */
struct MlRtGasWire {
    uint64_t id;
    uint64_t child;
    uint64_t gen;
    int      owner_rank;
    int      local_slot; /* index into owner's core_gas_idx[] or ext_ghost_idx[] */
    int      is_ghost;
    struct particle_data p_row;
    struct gas_cell_data c_row;
    double   pos_end[3];
    double   vel_end[3];
    double   u_hydro_end;
};

struct MlRtSrcWire {
    uint64_t id;
    uint64_t child;
    uint64_t gen;
    double   pos[3];
    double   vel[3];
    double   h;
    double   h_sum;
    double   mass;
    double   density;
    double   lum_rate[N_RT_FREQ_BINS]; /* physical luminosity [energy/time] */
    int      is_sink;
    int      type;
};

/* Compact symmetric CSR neighbor graph (full neighbors r_ij <= max(h_i, h_j), no 32-cap!) */
struct MlRtCsrGraph {
    int n_core  = 0;
    int n_tot   = 0;
    std::vector<int> row_ptr; /* [n_tot + 1] */
    std::vector<int> col_idx; /* [nnz], deterministic ascending j per row */
};

#if defined(__GNUC__) || defined(__clang__)
#define ML_RT_NOINLINE __attribute__((noinline))
#else
#define ML_RT_NOINLINE
#endif

/* Portable host parallel-for via Kokkos::DefaultHostExecutionSpace (avoids nvc++ OpenMP
 * outlining stack-capture codegen bugs with `const int n_core = g.n_core` across NVHPC 26.x). */
template <typename Fn>
static inline void rt_host_par_for(int n, Fn &&fn)
{
    if(n <= 0) {return;}
    if(n < 64) {
        for(int i = 0; i < n; i++) {fn(i);}
    } else {
        Kokkos::parallel_for("ml_op_rt_host",
                             Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, n),
                             [&fn](const int i) { fn(i); });
    }
}

/* Build full periodic-aware symmetric CSR neighbor list via 3D spatial hash (zero 32-cap). */
ML_RT_NOINLINE
static void rt_build_csr_graph(const struct particle_data *P_sub, int n_core, int n_tot,
                               MlRtCsrGraph &g)
{
    g.n_core = n_core;
    g.n_tot  = n_tot;
    g.row_ptr.assign((size_t)(n_tot + 1), 0);
    g.col_idx.clear();
    if(n_core <= 0 || n_tot <= 0) {return;}

    /* Compute bounding box relative to cell 0 (periodic-wrapped) and characteristic cell size */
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

    /* Choose spatial hash cell width >= h_max (so every neighbor is within +/-1 hash cell) */
    const double span = std::max({mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2], h_max, 1.0e-12});
    const double cell_w = std::max(h_max, span / 32.0);
    const int nx = std::max(1, std::min(64, (int)std::ceil((mx[0] - mn[0]) / cell_w) + 1));
    const int ny = std::max(1, std::min(64, (int)std::ceil((mx[1] - mn[1]) / cell_w) + 1));
    const int nz = std::max(1, std::min(64, (int)std::ceil((mx[2] - mn[2]) / cell_w) + 1));
    const int ngrid = nx * ny * nz;

    std::vector<int> head((size_t)ngrid, -1);
    std::vector<int> next((size_t)n_tot, -1);
    std::vector<int> cix((size_t)n_tot), ciy((size_t)n_tot), ciz((size_t)n_tot);
    for(int i = 0; i < n_tot; i++) {
        int ix = (int)std::floor((rx[(size_t)i] - mn[0]) / cell_w);
        int iy = (int)std::floor((ry[(size_t)i] - mn[1]) / cell_w);
        int iz = (int)std::floor((rz[(size_t)i] - mn[2]) / cell_w);
        ix = std::max(0, std::min(nx - 1, ix));
        iy = std::max(0, std::min(ny - 1, iy));
        iz = std::max(0, std::min(nz - 1, iz));
        cix[(size_t)i] = ix; ciy[(size_t)i] = iy; ciz[(size_t)i] = iz;
        const int b = (ix * ny + iy) * nz + iz;
        next[(size_t)i] = head[(size_t)b];
        head[(size_t)b] = i;
    }

    /* Collect ALL symmetric neighbors j != i with r_ij <= max(h_i, h_j) per row */
    std::vector<std::vector<int>> adj((size_t)n_tot);
    rt_host_par_for(n_core, [&](int i) {
        auto &row = adj[(size_t)i];
        row.reserve(48);
        const int ix0 = std::max(0, cix[(size_t)i] - 1), ix1 = std::min(nx - 1, cix[(size_t)i] + 1);
        const int iy0 = std::max(0, ciy[(size_t)i] - 1), iy1 = std::min(ny - 1, ciy[(size_t)i] + 1);
        const int iz0 = std::max(0, ciz[(size_t)i] - 1), iz1 = std::min(nz - 1, ciz[(size_t)i] + 1);
        const double xi = rx[(size_t)i], yi = ry[(size_t)i], zi = rz[(size_t)i], hi = rh[(size_t)i];
        for(int ix = ix0; ix <= ix1; ix++) {
            for(int iy = iy0; iy <= iy1; iy++) {
                for(int iz = iz0; iz <= iz1; iz++) {
                    for(int j = head[(size_t)((ix * ny + iy) * nz + iz)]; j >= 0; j = next[(size_t)j]) {
                        if(j == i) {continue;}
                        const double dx = rx[(size_t)j] - xi;
                        const double dy = ry[(size_t)j] - yi;
                        const double dz = rz[(size_t)j] - zi;
                        const double r2 = dx*dx + dy*dy + dz*dz;
                        const double h_ij = (hi > rh[(size_t)j]) ? hi : rh[(size_t)j];
                        if(r2 > 0.0 && r2 <= h_ij * h_ij) {row.push_back(j);}
                    }
                }
            }
        }
        std::sort(row.begin(), row.end());
    });

    size_t nnz = 0;
    for(int i = 0; i < n_tot; i++) {
        g.row_ptr[(size_t)i] = (int)nnz;
        nnz += adj[(size_t)i].size();
    }
    g.row_ptr[(size_t)n_tot] = (int)nnz;
    g.col_idx.resize(nnz);
    for(int i = 0; i < n_tot; i++) {
        if(!adj[(size_t)i].empty()) {
            std::copy(adj[(size_t)i].begin(), adj[(size_t)i].end(),
                      g.col_idx.begin() + g.row_ptr[(size_t)i]);
        }
    }
}

/* Recompute native compact-graph Density and NV_T on moved geometry segments (exact density, zero interpolation) */
ML_RT_NOINLINE
static void rt_recompute_compact_density_nvt(struct particle_data *P_sub,
                                             struct gas_cell_data *C_sub,
                                             const MlRtCsrGraph &g)
{
    const int n_core = g.n_core;
    rt_host_par_for(n_core, [&](int i) {
        const double hi = std::max(1.0e-30, (double)P_sub[i].KernelRadius);
        double hinv = 0.0, hinv3 = 0.0, hinv4 = 0.0;
        kernel_hinv(hi, &hinv, &hinv3, &hinv4);
        double wk0 = 0.0, dwk0 = 0.0;
        kernel_main(0.0, hinv3, hinv4, &wk0, &dwk0, 0);
        double rho = (double)P_sub[i].Mass * wk0;
        double ngb_sum = wk0;
        double drkern_sum = -((double)NUMDIMS) * hinv * wk0;
        double E[3][3] = {{0.0}};
        for(int p = g.row_ptr[(size_t)i]; p < g.row_ptr[(size_t)(i + 1)]; p++) {
            const int j = g.col_idx[(size_t)p];
            double dx = (double)P_sub[i].Pos[0] - (double)P_sub[j].Pos[0];
            double dy = (double)P_sub[i].Pos[1] - (double)P_sub[j].Pos[1];
            double dz = (double)P_sub[i].Pos[2] - (double)P_sub[j].Pos[2];
            rt_wrap_delta(dx, dy, dz);
            const double r = sqrt(dx*dx + dy*dy + dz*dz);
            const double u = r * hinv;
            if(u < 1.0) {
                double wk = 0.0, dwk = 0.0;
                kernel_main(u, hinv3, hinv4, &wk, &dwk, 0);
                rho += (double)P_sub[j].Mass * wk;
                ngb_sum += wk;
                drkern_sum += -((double)NUMDIMS * hinv * wk + u * dwk);
                const double d[3] = {dx, dy, dz};
                for(int a = 0; a < 3; a++) {
                    for(int b = 0; b < 3; b++) {E[a][b] += wk * d[a] * d[b];}
                }
            }
        }
        if(std::isfinite(rho) && rho > 1.0e-30) {C_sub[i].Density = (MyFloat)rho;}
        /* Exact native DrkernNgbFactor (matching density_loop.h:1620 + density_loop.cc:750-772) */
        double drk_eff = (ngb_sum > 0.0) ? (drkern_sum * hi / ((double)NUMDIMS * ngb_sum)) : 0.0;
        drk_eff = (drk_eff > -0.9) ? (1.0 / (1.0 + drk_eff)) : 1.0;
        P_sub[i].DrkernNgbFactor = (MyFloat)drk_eff;
        /* Exact native NV_T Tikhonov conditioning & ConditionNumber (matching density_compute_nvt_and_closure) */
        const double dim_norm = std::max(1.0e-30, pow(hi, (double)(2 - NUMDIMS)));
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
            if(std::isfinite(cnum) && cnum < cnum_thresh) {conditioned = true; break;}
            if(!(cond_add > 0.0) || !std::isfinite(cond_add)) {break;}
            for(int a = 0; a < NUMDIMS; a++) {NV_loc[a][a] += cond_add;}
            cond_add *= 1.2;
        }
        if(!conditioned) {
            cnum = matrix_invert_ndims(NV_loc, Tinv);
            if(std::isfinite(cnum) && cnum < cnum_thresh) {conditioned = true;}
        }
        if(conditioned) {
            C_sub[i].NV_T[0][0] = (MyFloat)(Tinv[0][0] / dim_norm);
            C_sub[i].NV_T[0][1] = (MyFloat)(Tinv[0][1] / dim_norm);
            C_sub[i].NV_T[0][2] = (MyFloat)(Tinv[0][2] / dim_norm);
            C_sub[i].NV_T[1][1] = (MyFloat)(Tinv[1][1] / dim_norm);
            C_sub[i].NV_T[1][2] = (MyFloat)(Tinv[1][2] / dim_norm);
            C_sub[i].NV_T[2][2] = (MyFloat)(Tinv[2][2] / dim_norm);
            C_sub[i].ConditionNumber = (MyFloat)cnum;
        } else {
            C_sub[i].NV_T = {};
            C_sub[i].ConditionNumber = (MyFloat)cnum_thresh;
        }
    });
}

/* Recompute NV_T least-squares RT gradients and invoke native gradient_transport_finalize_rt_impl()
 * directly (exact native OTVET/FLD/RT_FLUXLIMITER/M1_SECONDORDER & slope-limiter semantics). */
struct MlRtGradPass {
    struct {
        double Rad_E_gamma[N_RT_FREQ_BINS];
        double Rad_Flux[N_RT_FREQ_BINS][3];
    } Maxima, Minima;
    Vec3<MyDouble> Gradients_Rad_E_gamma[N_RT_FREQ_BINS];
};

ML_RT_NOINLINE
static void rt_refresh_compact_gradients(const struct particle_data *P_sub,
                                         struct gas_cell_data *C_sub,
                                         const MlRtCsrGraph &g,
                                         const std::vector<uint8_t> *active_mask = nullptr)
{
    const int n_core = g.n_core;
    rt_host_par_for(n_core, [&](int i) {
        if(active_mask && !(*active_mask)[(size_t)i]) {return;}
        if(!(P_sub[i].Mass > 0.0) || !(C_sub[i].Density > 0.0)) {return;}
        const double V_i_inv = (double)C_sub[i].Density / (double)P_sub[i].Mass;
        const double hi = std::max(1.0e-30, (double)P_sub[i].KernelRadius);
        const double psize = std::max(1.0e-30, (double)P_sub[i].Get_Particle_Size());
        const double cnum_i = (double)C_sub[i].ConditionNumber;
        const int sph_grad = SHOULD_I_USE_SPH_GRADIENTS(cnum_i);
        const double drk_i = (double)P_sub[i].DrkernNgbFactor;
        double hinv = 0.0, hinv3 = 0.0, hinv4 = 0.0;
        kernel_hinv(hi, &hinv, &hinv3, &hinv4);

        MlRtGradPass pass{};
        std::memset(&pass, 0, sizeof(pass));
        double dr_max = 0.0;

        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
            const double ei = (double)C_sub[i].Rad_E_gamma_Pred[kf] * V_i_inv;
            Vec3<double> dE_sum = {};
#ifdef RT_COMPGRAD_ET_IN_NGB_LOOP
            Vec3<double> divET_sum = {};
#endif
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
            Vec3<double> dF_sum[3] = {};
            double fi_c[3] = {
                (double)C_sub[i].Rad_Flux_Pred[kf][0] * V_i_inv,
                (double)C_sub[i].Rad_Flux_Pred[kf][1] * V_i_inv,
                (double)C_sub[i].Rad_Flux_Pred[kf][2] * V_i_inv
            };
#endif
            for(int p = g.row_ptr[(size_t)i]; p < g.row_ptr[(size_t)(i + 1)]; p++) {
                const int j = g.col_idx[(size_t)p];
                if(!(P_sub[j].Mass > 0.0) || !(C_sub[j].Density > 0.0)) {continue;}
                double dx = (double)P_sub[j].Pos[0] - (double)P_sub[i].Pos[0];
                double dy = (double)P_sub[j].Pos[1] - (double)P_sub[i].Pos[1];
                double dz = (double)P_sub[j].Pos[2] - (double)P_sub[i].Pos[2];
                rt_wrap_delta(dx, dy, dz);
                const double r = sqrt(dx*dx + dy*dy + dz*dz);
                const double u = r * hinv;
                if(u >= 1.0) {continue;}
                if(r > dr_max) {dr_max = r;}
                double wk = 0.0, dwk = 0.0;
                kernel_main(u, hinv3, hinv4, &wk, &dwk, 0);
                /* Exact native gradient_pair_weight() (matrix weight normally, SPH weight on ill-conditioned cells) */
                const double wk_g = (sph_grad && r > 0.0) ? (-dwk / r * (double)P_sub[j].Mass) : wk;
                const double V_j_inv = (double)C_sub[j].Density / (double)P_sub[j].Mass;
                const double ej = (double)C_sub[j].Rad_E_gamma_Pred[kf] * V_j_inv;
                const double dE = ej - ei;
                MINMAX_CHECK(dE, pass.Minima.Rad_E_gamma[kf], pass.Maxima.Rad_E_gamma[kf]);
                const Vec3<double> dp_vec = rt_make_vec3(dx, dy, dz);
                dE_sum += (wk_g * dE) * dp_vec;
#ifdef RT_COMPGRAD_ET_IN_NGB_LOOP
                /* Native gradients_loop.cc:1362-1368 & density_gpu.cc:7827-7838 always multiply by NV_T */
                const Vec3<double> w_grad = C_sub[i].NV_T.matvec(wk_g * dp_vec);
                double dnET[6];
                for(int q = 0; q < 6; q++) {
                    dnET[q] = ej * (double)C_sub[j].ET[kf].data[q] - ei * (double)C_sub[i].ET[kf].data[q];
                }
                divET_sum[0] += w_grad[0] * dnET[0] + w_grad[1] * dnET[3] + w_grad[2] * dnET[5];
                divET_sum[1] += w_grad[0] * dnET[3] + w_grad[1] * dnET[1] + w_grad[2] * dnET[4];
                divET_sum[2] += w_grad[0] * dnET[5] + w_grad[1] * dnET[4] + w_grad[2] * dnET[2];
#endif
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
                for(int d = 0; d < 3; d++) {
                    const double dF = (double)C_sub[j].Rad_Flux_Pred[kf][d] * V_j_inv - fi_c[d];
                    MINMAX_CHECK(dF, pass.Minima.Rad_Flux[kf][d], pass.Maxima.Rad_Flux[kf][d]);
                    dF_sum[d] += (wk_g * dF) * dp_vec;
                }
#endif
            }
            pass.Gradients_Rad_E_gamma[kf] = rt_make_vec3<MyDouble>((MyDouble)dE_sum[0], (MyDouble)dE_sum[1], (MyDouble)dE_sum[2]);
            construct_gradient_impl(pass.Gradients_Rad_E_gamma[kf], cnum_i, (double)C_sub[i].Density, drk_i, C_sub[i].NV_T);
#ifdef RT_COMPGRAD_ET_IN_NGB_LOOP
            for(int d = 0; d < 3; d++) {C_sub[i].Gradients.Rad_E_gamma_ET[kf][d] = (MyFloat)divET_sum[d];}
#endif
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
            for(int d = 0; d < 3; d++) {
                MyFloat gF[3] = {(MyFloat)dF_sum[d][0], (MyFloat)dF_sum[d][1], (MyFloat)dF_sum[d][2]};
                construct_gradient_3_impl(gF, cnum_i, (double)C_sub[i].Density, drk_i, C_sub[i].NV_T);
                for(int k3 = 0; k3 < 3; k3++) {C_sub[i].Gradients.Rad_Flux_Grad[kf][d][k3] = gF[k3];}
            }
#endif
        }

        const struct gradient_slope_limiter_settings lim =
            gradient_slope_limiter_settings_for_vals(hi, (double)C_sub[i].ConditionNumber, dr_max);
#if defined(RT_EVOLVE_FLUX)
        const auto &rad_flux_ref = C_sub[i].Rad_Flux_Pred;
#else
        Vec3<MyFloat> rad_flux_ref[N_RT_FREQ_BINS] = {};
#endif
#ifdef RT_FLUXLIMITER
        auto &flux_lim_ref = C_sub[i].Rad_Flux_Limiter;
#else
        MyFloat flux_lim_ref[N_RT_FREQ_BINS] = {};
#endif
        gradient_transport_finalize_rt_impl(
            C_sub[i].Gradients, pass, lim,
            (double)P_sub[i].Mass, (double)C_sub[i].Density, psize,
            C_sub[i].Rad_E_gamma_Pred, rad_flux_ref, C_sub[i].ET, C_sub[i].Rad_Kappa, flux_lim_ref);
    });
}

/* Recompute native KernelSum_Around_RT_Source over compact core neighbors (exact normalization) */
static void rt_recompute_source_kernel_sums(const struct particle_data *P_sub,
                                            const struct gas_cell_data *C_sub,
                                            int n_core,
                                            std::vector<MlRtSrcWire> &srcs)
{
    for(auto &s : srcs) {
        const double hs = std::max(1.0e-30, s.h);
        const double hinv = 1.0 / hs;
        double sum_w = 0.0;
        for(int j = 0; j < n_core; j++) {
            if(P_sub[j].Type != 0 || !(P_sub[j].Mass > 0.0)) {continue;}
            double dx = s.pos[0] - (double)P_sub[j].Pos[0];
            double dy = s.pos[1] - (double)P_sub[j].Pos[1];
            double dz = s.pos[2] - (double)P_sub[j].Pos[2];
            rt_wrap_delta(dx, dy, dz);
            const double r2 = dx*dx + dy*dy + dz*dz;
            if(r2 >= hs * hs) {continue;}
#ifdef RT_SINK_ANGLEWEIGHT_PHOTON_INJECTION
            if(s.is_sink && All.TimeStep > 0) {
                sum_w += sink_fb_angleweight_localcoupling_gpu(P_sub[j], C_sub[j], 0.0, sqrt(r2), hs);
            } else {
                const double w = 1.0 - r2 * hinv * hinv;
                if(w > 0.0) {sum_w += w;}
            }
#else
            (void)C_sub;
            const double w = 1.0 - r2 * hinv * hinv;
            if(w > 0.0) {sum_w += w;}
#endif
        }
        if(sum_w > 0.0 && std::isfinite(sum_w)) {s.h_sum = sum_w;}
    }
}

/* Deterministic per-cell gather over compact interior sources invoking native
 * rt_source_injection_pair_body() in fixed global-ID order (zero atomics, deterministic order). */
ML_RT_NOINLINE
static void rt_apply_compact_source_injection(struct particle_data *P_sub,
                                              struct gas_cell_data *C_sub,
                                              int n_core,
                                              const std::vector<MlRtSrcWire> &srcs,
                                              double dt_sub,
                                              const std::vector<uint8_t> *active_mask = nullptr,
                                              const std::vector<double> *cell_dt = nullptr)
{
#ifdef RT_SOURCE_INJECTION
    const int n_src = (int)srcs.size();
    if(n_core <= 0 || n_src <= 0 || !(dt_sub > 0.0)) {return;}
    /* Build per-source RtSrcLocalIn matching rt_source_injection_fill_local() */
    std::vector<RtSrcLocalIn> locals((size_t)n_src);
    for(int s = 0; s < n_src; s++) {
        RtSrcLocalIn &loc = locals[(size_t)s];
        std::memset(&loc, 0, sizeof(RtSrcLocalIn));
        loc.Pos = rt_make_vec3<MyDouble>((MyDouble)srcs[(size_t)s].pos[0],
                                         (MyDouble)srcs[(size_t)s].pos[1],
                                         (MyDouble)srcs[(size_t)s].pos[2]);
        loc.KernelRadius = (MyFloat)srcs[(size_t)s].h;
        loc.KernelSum_Around_RT_Source = (MyFloat)srcs[(size_t)s].h_sum;
        for(int k = 0; k < N_RT_FREQ_BINS; k++) {
            loc.Luminosity[k] = (MyFloat)(srcs[(size_t)s].lum_rate[k]);
        }
#ifdef RT_EVOLVE_FLUX
        loc.Vel = rt_make_vec3<MyFloat>((MyFloat)srcs[(size_t)s].vel[0],
                                        (MyFloat)srcs[(size_t)s].vel[1],
                                        (MyFloat)srcs[(size_t)s].vel[2]);
#endif
#ifdef RT_SINK_ANGLEWEIGHT_PHOTON_INJECTION
        loc.Is_Sink = srcs[(size_t)s].is_sink;
#endif
#if defined(RT_REPROCESS_INJECTED_PHOTONS) && defined(RT_CHEM_PHOTOION)
        loc.Dt      = dt_sub;
        loc.Density = srcs[(size_t)s].density;
#endif
    }

    /* Deterministic per-cell loop: cell j is owned exclusively by one thread, summing sources in ID order */
    rt_host_par_for(n_core, [&](int j) {
        if(active_mask && !(*active_mask)[(size_t)j]) {return;}
        if(P_sub[j].Type != 0 || !(P_sub[j].Mass > 0.0)) {return;}
        const double dt_j = cell_dt ? (*cell_dt)[(size_t)j] : dt_sub;
        if(!(dt_j > 0.0)) {return;}
#if !defined(RT_INJECT_PHOTONS_DISCRETELY)
        for(int k = 0; k < N_RT_FREQ_BINS; k++) {C_sub[j].Rad_Je[k] = 0;}
#endif
        for(int s = 0; s < n_src; s++) {
            RtSrcLocalIn loc = locals[(size_t)s];
            if(!(loc.KernelSum_Around_RT_Source > 0.0) || !(loc.KernelRadius > 0.0)) {continue;}
            double dx = (double)loc.Pos[0] - (double)P_sub[j].Pos[0];
            double dy = (double)loc.Pos[1] - (double)P_sub[j].Pos[1];
            double dz = (double)loc.Pos[2] - (double)P_sub[j].Pos[2];
            rt_wrap_delta(dx, dy, dz);
            const double r2 = dx*dx + dy*dy + dz*dz;
            if(r2 >= (double)loc.KernelRadius * (double)loc.KernelRadius || r2 <= 0.0) {continue;}
#ifdef RT_INJECT_PHOTONS_DISCRETELY
            for(int k = 0; k < N_RT_FREQ_BINS; k++) {loc.Luminosity[k] = (MyFloat)(srcs[(size_t)s].lum_rate[k] * dt_j);}
#endif
#if defined(RT_REPROCESS_INJECTED_PHOTONS) && defined(RT_CHEM_PHOTOION)
            loc.Dt = dt_j;
#endif
            const Vec3<double> dp = rt_make_vec3(dx, dy, dz);
            (void)rt_source_injection_pair_body(loc, P_sub[j], C_sub[j], r2, dp);
        }
    });
#else
    (void)P_sub; (void)C_sub; (void)n_core; (void)srcs; (void)dt_sub; (void)active_mask; (void)cell_dt;
#endif
}

/* Exact exponential-integrator source injection adapter for native rt_update_driftkick():
 * Calls native rt_apply_compact_source_injection() verbatim (preserving all compile-time
 * reprocessing, sink angle-weighting, and local-extinction momentum kicks), then converts
 * discrete photon energy/flux deposits into continuous emissivity rates Rad_Je (+ Dt_Rad_Flux)
 * so native rt_update_driftkick_impl() solves dE/dt = (Dt_transport + S_E) - a*E analytically
 * via slabfac(a*dt) = (1 - exp(-a*dt))/(a*dt) with exact IR re-emission conservation and zero
 * neutral wipeout (exp(-a*dt)->0) or macro-step post-kick spike (+S*dt)! */
ML_RT_NOINLINE
static void rt_inject_sources_to_je_rates(struct particle_data *P_sub,
                                          struct gas_cell_data *C_sub,
                                          int n_core,
                                          const std::vector<MlRtSrcWire> &srcs,
                                          double dt_sub,
                                          const std::vector<uint8_t> &active_mask,
                                          const std::vector<double> &cell_dt,
                                          std::vector<double> &je_saved,
                                          double *dv_rad_accum = nullptr)
{
    je_saved.clear();
#ifdef RT_SOURCE_INJECTION
    if(n_core <= 0 || srcs.empty() || !(dt_sub > 0.0)) {return;}
    je_saved.resize((size_t)n_core * (size_t)N_RT_FREQ_BINS, 0.0);
    for(int i = 0; i < n_core; i++) {
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
            je_saved[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf] = (double)C_sub[i].Rad_Je[kf];
        }
    }
#ifdef RT_INJECT_PHOTONS_DISCRETELY
    std::vector<double> e_bak((size_t)n_core * (size_t)N_RT_FREQ_BINS, 0.0);
    std::vector<double> ep_bak((size_t)n_core * (size_t)N_RT_FREQ_BINS, 0.0);
    std::vector<double> v_bak((size_t)n_core * 3u, 0.0);
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    std::vector<double> f_bak((size_t)n_core * (size_t)N_RT_FREQ_BINS * 3u, 0.0);
    std::vector<double> fp_bak((size_t)n_core * (size_t)N_RT_FREQ_BINS * 3u, 0.0);
#endif
    for(int i = 0; i < n_core; i++) {
        if(!active_mask[(size_t)i]) {continue;}
        for(int d = 0; d < 3; d++) {v_bak[(size_t)i * 3u + (size_t)d] = (double)P_sub[i].Vel[d];}
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
            const size_t idx = (size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf;
            e_bak[idx]  = (double)C_sub[i].Rad_E_gamma[kf];
            ep_bak[idx] = (double)C_sub[i].Rad_E_gamma_Pred[kf];
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
            for(int d = 0; d < 3; d++) {
                f_bak[idx * 3u + (size_t)d]  = (double)C_sub[i].Rad_Flux[kf][d];
                fp_bak[idx * 3u + (size_t)d] = (double)C_sub[i].Rad_Flux_Pred[kf][d];
            }
#endif
        }
    }
    rt_apply_compact_source_injection(P_sub, C_sub, n_core, srcs, dt_sub, &active_mask, &cell_dt);
    for(int i = 0; i < n_core; i++) {
        if(!active_mask[(size_t)i] || !(cell_dt[(size_t)i] > 0.0)) {continue;}
        if(dv_rad_accum) {
            for(int d = 0; d < 3; d++) {
                dv_rad_accum[(size_t)i * 3u + (size_t)d] += (double)P_sub[i].Vel[d] - v_bak[(size_t)i * 3u + (size_t)d];
            }
        }
        const double inv_dt = 1.0 / cell_dt[(size_t)i];
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
            const size_t idx = (size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf;
            const double dE = (double)C_sub[i].Rad_E_gamma[kf] - e_bak[idx];
            C_sub[i].Rad_E_gamma[kf]      = (MyFloat)e_bak[idx];
            C_sub[i].Rad_E_gamma_Pred[kf] = (MyFloat)ep_bak[idx];
            if(dE > 0.0 && std::isfinite(dE)) {
                C_sub[i].Rad_Je[kf] = (MyFloat)(je_saved[idx] + dE * inv_dt);
            }
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
            for(int d = 0; d < 3; d++) {
                const double dF = (double)C_sub[i].Rad_Flux[kf][d] - f_bak[idx * 3u + (size_t)d];
                C_sub[i].Rad_Flux[kf][d]      = (MyFloat)f_bak[idx * 3u + (size_t)d];
                C_sub[i].Rad_Flux_Pred[kf][d] = (MyFloat)fp_bak[idx * 3u + (size_t)d];
                if(std::isfinite(dF) && dF != 0.0) {
                    C_sub[i].Dt_Rad_Flux[kf][d] = (MyFloat)((double)C_sub[i].Dt_Rad_Flux[kf][d] + dF * inv_dt);
                }
            }
#endif
        }
    }
#else
    /* Continuous emissivity mode (!RT_INJECT_PHOTONS_DISCRETELY): native injection already writes Rad_Je */
    rt_apply_compact_source_injection(P_sub, C_sub, n_core, srcs, dt_sub, &active_mask, &cell_dt);
#endif
#else
    (void)P_sub; (void)C_sub; (void)n_core; (void)srcs; (void)dt_sub; (void)active_mask; (void)cell_dt; (void)dv_rad_accum;
#endif
}

static inline void rt_restore_je_rates(struct gas_cell_data *C_sub, int n_core,
                                       const std::vector<double> &je_saved)
{
    if(je_saved.size() < (size_t)n_core * (size_t)N_RT_FREQ_BINS) {return;}
    for(int i = 0; i < n_core; i++) {
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
            C_sub[i].Rad_Je[kf] = (MyFloat)je_saved[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf];
        }
    }
}

/* Fill MlRtPairLocal from compact cell i */
static inline void rt_pack_pair_local(int i, const struct particle_data *P_sub,
                                      const struct gas_cell_data *C_sub, MlRtPairLocal &loc)
{
    loc.Mass = P_sub[i].Mass;
    loc.Density = C_sub[i].Density;
    loc.ConditionNumber = C_sub[i].ConditionNumber;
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

/* Reusable zero-atomic scratch workspace for symmetric Zalesak FCT edge positivity scaling */
struct MlRtFluxScratch {
    std::vector<uint8_t> edge_act;
    std::vector<double>  edge_dE;
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    std::vector<double>  edge_dF;
#endif
#ifdef RT_INFRARED
    std::vector<double>  edge_irT;
#endif
    std::vector<double>  cell_scale;
    std::vector<double>  edge_ghost_dE;
};

/* Zero-atomic deterministic conservative per-edge flux-register pass calling GIZMO's
 * compute_finitevol_faces() + rt_diffusion_explicit_compute_pair_impl().
 * Every undirected interior edge {a, b} (a < b) fires on (step % min(stride[a], stride[b])) == 0
 * in canonical order (a, b) with dt_edge = min(stride[a], stride[b]) * dt_base, depositing
 * +s_ab * F_ab * dt_edge on a and -s_ab * F_ab * dt_edge on b where s_ab = min(s_a, s_b) in (0,1]
 * is the symmetric Zalesak positivity scale guaranteeing E_i + reg_dE_i >= 0.10 * E_i (preventing
 * non-conservative donor-clamping inside rt_update_driftkick while preserving exact machine-precision
 * conservation across arbitrary multi-level stride interfaces with zero atomics!). */
ML_RT_NOINLINE
static void rt_eval_compact_flux_register_step(struct particle_data *P_sub,
                                               struct gas_cell_data *C_sub,
                                               const MlRtCsrGraph &g,
                                               const std::vector<int> &stride,
                                               int step, double dt_base,
                                               std::vector<double> &reg_dE,
                                               std::vector<double> &reg_dF,
                                               std::vector<double> &reg_dE_irT,
                                               bool track_ghost_return,
                                               std::vector<double> &ghost_dE,
                                               MlRtFluxScratch &ws,
                                               uint64_t *fct_hits_out = nullptr)
{
    const int n_core = g.n_core;
    const int n_ghost = g.n_tot - n_core;
    const int n_edges = (int)g.col_idx.size();
    const size_t n_eb = (size_t)n_edges * (size_t)N_RT_FREQ_BINS;
    const size_t n_cb = (size_t)n_core  * (size_t)N_RT_FREQ_BINS;
    if(ws.edge_act.size() < (size_t)n_edges) {ws.edge_act.resize((size_t)n_edges, 0u);}
    if(ws.edge_dE.size()  < n_eb)            {ws.edge_dE.resize(n_eb, 0.0);}
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    if(ws.edge_dF.size()  < n_eb * 3u)       {ws.edge_dF.resize(n_eb * 3u, 0.0);}
#else
    (void)reg_dF;
#endif
#ifdef RT_INFRARED
    if(ws.edge_irT.size() < (size_t)n_edges) {ws.edge_irT.resize((size_t)n_edges, 0.0);}
#else
    (void)reg_dE_irT;
#endif
    if(ws.cell_scale.size() < n_cb)          {ws.cell_scale.resize(n_cb, 1.0);}
    if(track_ghost_return && n_ghost > 0 && n_edges > 0) {
        if(ws.edge_ghost_dE.size() < n_eb) {ws.edge_ghost_dE.resize(n_eb, 0.0);}
    }

    /* Pass 1: Evaluate canonical pair fluxes per active edge & compute deferred-only positivity scale s_i.
     * Synchronous stride-1 cells keep s_i == 1.0 identically (100% native M1 transport); only deferred
     * cells (stride > 1) and segment-deferred exterior ghosts compute symmetric energy positivity bounds
     * so accumulated sub-fluxes cannot over-drain a deferred donor before its kick. */
    rt_host_par_for(n_core, [&](int i) {
        double out_sum[N_RT_FREQ_BINS];
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
            out_sum[kf] = 0.0;
            ws.cell_scale[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf] = 1.0;
        }
        const int p0 = g.row_ptr[(size_t)i];
        const int p1 = g.row_ptr[(size_t)(i + 1)];
        if(P_sub[i].Type != 0 || !(P_sub[i].Mass > 0.0) || !(C_sub[i].Density > 0.0)) {
            for(int p = p0; p < p1; p++) {ws.edge_act[(size_t)p] = 0u;}
            return;
        }
        const int si = stride[(size_t)i];

        for(int p = p0; p < p1; p++) {
            ws.edge_act[(size_t)p] = 0u;
            const int j = g.col_idx[(size_t)p];
            if(P_sub[j].Type != 0 || !(P_sub[j].Mass > 0.0) || !(C_sub[j].Density > 0.0)) {continue;}
            const int sj = (j < n_core) ? stride[(size_t)j] : si;
            const int edge_s = (si < sj) ? si : sj;
            if((step % edge_s) != 0) {continue;}
            const double dt_edge = (double)edge_s * dt_base;

            /* Evaluate canonical pair (a, b) with a = min(i, j) (global-ID sorted order) so both
             * endpoints compute bit-identical F_ab (+F_ab on a, -F_ab on b) with zero atomics.
             * Using a's local view (cnumcrit2, tau_c_a) guarantees exact conservation across every edge. */
            const bool i_is_a = (j >= n_core) || (i < j);
            const int a = i_is_a ? i : j;
            const int b = i_is_a ? j : i;
            const double sgn = i_is_a ? 1.0 : -1.0;

            MlRtPairLocal loc{};
            rt_pack_pair_local(a, P_sub, C_sub, loc);
            const double cnumcrit2 = ((double)CONDITION_NUMBER_DANGER) * ((double)CONDITION_NUMBER_DANGER)
                                   - (double)loc.ConditionNumber * (double)loc.ConditionNumber;
            MlRtPairOut out{};
            std::memset(&out, 0, sizeof(out));

            const double V_a = (double)P_sub[a].Mass / (double)C_sub[a].Density;
            const double Particle_Size_a = P_sub[a].Get_Particle_Size();
            const double ha = std::max(1.0e-30, (double)P_sub[a].KernelRadius);
            double hinv_a = 0.0, hinv3_a = 0.0, hinv4_a = 0.0;
            kernel_hinv(ha, &hinv_a, &hinv3_a, &hinv4_a);
            double tau_c_a[N_RT_FREQ_BINS];
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                tau_c_a[kf] = Particle_Size_a * (double)C_sub[a].Rad_Kappa[kf] * (double)C_sub[a].Density * All.cf_a3inv;
            }

            double dx = (double)P_sub[a].Pos[0] - (double)P_sub[b].Pos[0];
            double dy = (double)P_sub[a].Pos[1] - (double)P_sub[b].Pos[1];
            double dz = (double)P_sub[a].Pos[2] - (double)P_sub[b].Pos[2];
            rt_wrap_delta(dx, dy, dz);
            const double r2 = dx*dx + dy*dy + dz*dz;
            if(!(r2 > 0.0)) {continue;}
            const double r = sqrt(r2);
            const double rinv = 1.0 / r;

            struct kernel_hydra kern{};
            kern.r = r;
            kern.dp = rt_make_vec3(dx, dy, dz);
            const double u_a = r * hinv_a;
            if(u_a < 1.0) {kernel_main(u_a, hinv3_a, hinv4_a, &kern.wk_i, &kern.dwk_i, 0);}
            else {kern.wk_i = 0.0; kern.dwk_i = 0.0;}

            const double hb = std::max(1.0e-30, (double)P_sub[b].KernelRadius);
            double hinv_b = 0.0, hinv3_b = 0.0, hinv4_b = 0.0;
            kernel_hinv(hb, &hinv_b, &hinv3_b, &hinv4_b);
            const double u_b = r * hinv_b;
            if(u_b < 1.0) {kernel_main(u_b, hinv3_b, hinv4_b, &kern.wk_j, &kern.dwk_j, 0);}
            else {kern.wk_j = 0.0; kern.dwk_j = 0.0;}
            if(kern.wk_i == 0.0 && kern.wk_j == 0.0) {continue;}

            const double V_b = (double)P_sub[b].Mass / (double)C_sub[b].Density;
            const double Particle_Size_b = P_sub[b].Get_Particle_Size();
            Vec3<double> Face_Area_Vec = {};
            double Face_Area_Norm = 0.0, Va_corr = 1.0, Vb_corr = 1.0;
            compute_finitevol_faces(loc, C_sub[b], kern, rinv, r2, V_a, V_b,
                                    Particle_Size_a, Particle_Size_b, cnumcrit2,
                                    Face_Area_Vec, Face_Area_Norm, Va_corr, Vb_corr);
            if(!(Face_Area_Norm > 0.0) || !std::isfinite(Face_Area_Norm)) {continue;}

            const Vec3<MyDouble> VelPred_b = rt_make_vec3<MyDouble>(C_sub[b].VelPred[0], C_sub[b].VelPred[1], C_sub[b].VelPred[2]);
            const Vec3<MyDouble> ParticleVel_b = rt_make_vec3<MyDouble>(P_sub[b].Vel[0], P_sub[b].Vel[1], P_sub[b].Vel[2]);
            const double dv_r = ((double)(loc.Vel[0] - VelPred_b[0]) * dx +
                                 (double)(loc.Vel[1] - VelPred_b[1]) * dy +
                                 (double)(loc.Vel[2] - VelPred_b[2]) * dz) * rinv / All.cf_atime;
            kern.vsig = 0.5 * std::fabs(dv_r);

            rt_diffusion_explicit_compute_pair_impl(
                loc, b, P_sub, C_sub, VelPred_b, ParticleVel_b,
                &kern, rinv, Face_Area_Vec, Face_Area_Norm,
                V_a, V_b, Particle_Size_a, Particle_Size_b,
                0.5 * std::fabs(dv_r), tau_c_a, dt_edge, out, nullptr);

            ws.edge_act[(size_t)p] = 1u;
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                const double dE = sgn * (double)out.Dt_Rad_E_gamma[kf] * dt_edge;
                ws.edge_dE[(size_t)p * (size_t)N_RT_FREQ_BINS + (size_t)kf] = dE;
                if(dE < 0.0) {out_sum[kf] += -dE;}
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                for(int d = 0; d < 3; d++) {
                    ws.edge_dF[((size_t)p * (size_t)N_RT_FREQ_BINS + (size_t)kf) * 3u + (size_t)d]
                        = sgn * (double)out.Dt_Rad_Flux[kf][d] * dt_edge;
                }
#endif
            }
#ifdef RT_INFRARED
            ws.edge_irT[(size_t)p] = sgn * (double)out.Dt_Rad_E_gamma_T_weighted_IR * dt_edge;
#endif
        }

        if(si > 1) {
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                const double avail = 0.90 * std::max(0.0,
                    (double)C_sub[i].Rad_E_gamma[kf] + reg_dE[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf]);
                if(out_sum[kf] > avail && out_sum[kf] > 1.0e-30) {
                    ws.cell_scale[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf] = avail / out_sum[kf];
                }
            }
        }
    });

    /* Exterior ghosts are segment-deferred: compute symmetric positivity scale s_ghost so core->ghost
     * and ghost->core energy exchanges never over-drain an exterior ghost cell either. */
    std::vector<double> ghost_scale;
    if(track_ghost_return && n_ghost > 0) {
        if((int)ghost_dE.size() != n_ghost * N_RT_FREQ_BINS) {
            ghost_dE.assign((size_t)n_ghost * (size_t)N_RT_FREQ_BINS, 0.0);
        }
        std::vector<double> ghost_out((size_t)n_ghost * (size_t)N_RT_FREQ_BINS, 0.0);
        for(int i = 0; i < n_core; i++) {
            for(int p = g.row_ptr[(size_t)i]; p < g.row_ptr[(size_t)(i + 1)]; p++) {
                if(!ws.edge_act[(size_t)p]) {continue;}
                const int j = g.col_idx[(size_t)p];
                if(j < n_core) {continue;}
                const int gj = j - n_core;
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    const double dE_core = ws.edge_dE[(size_t)p * (size_t)N_RT_FREQ_BINS + (size_t)kf];
                    if(dE_core > 0.0) {ghost_out[(size_t)gj * (size_t)N_RT_FREQ_BINS + (size_t)kf] += dE_core;}
                }
            }
        }
        ghost_scale.assign((size_t)n_ghost * (size_t)N_RT_FREQ_BINS, 1.0);
        for(int gj = 0; gj < n_ghost; gj++) {
            const int j = n_core + gj;
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                const size_t idx = (size_t)gj * (size_t)N_RT_FREQ_BINS + (size_t)kf;
                const double avail = 0.90 * std::max(0.0, (double)C_sub[j].Rad_E_gamma[kf] + ghost_dE[idx]);
                if(ghost_out[idx] > avail && ghost_out[idx] > 1.0e-30) {
                    ghost_scale[idx] = avail / ghost_out[idx];
                }
            }
        }
    }

    /* Pass 2: Commit symmetrically scaled energy fluxes s_ab = min(s_a, s_b) into registers (zero atomics!).
     * Synchronous stride-1 interior edges have s_ab == 1.0 identically; flux vectors (reg_dF) remain unscaled. */
    std::vector<uint64_t> cell_fct_hits;
    if(fct_hits_out) {cell_fct_hits.assign((size_t)n_core, 0ULL);}
    rt_host_par_for(n_core, [&](int i) {
        uint64_t loc_hits = 0ULL;
        const int p0 = g.row_ptr[(size_t)i];
        const int p1 = g.row_ptr[(size_t)(i + 1)];
        for(int p = p0; p < p1; p++) {
            if(!ws.edge_act[(size_t)p]) {continue;}
            const int j = g.col_idx[(size_t)p];
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                double s_ij = ws.cell_scale[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf];
                if(j < n_core) {
                    const double sj = ws.cell_scale[(size_t)j * (size_t)N_RT_FREQ_BINS + (size_t)kf];
                    if(sj < s_ij) {s_ij = sj;}
                } else if(!ghost_scale.empty()) {
                    const double sg = ghost_scale[(size_t)(j - n_core) * (size_t)N_RT_FREQ_BINS + (size_t)kf];
                    if(sg < s_ij) {s_ij = sg;}
                }
                if(s_ij < 1.0) {loc_hits++;}
                const double dE = s_ij * ws.edge_dE[(size_t)p * (size_t)N_RT_FREQ_BINS + (size_t)kf];
                reg_dE[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf] += dE;
                if(track_ghost_return && j >= n_core) {
                    ws.edge_ghost_dE[(size_t)p * (size_t)N_RT_FREQ_BINS + (size_t)kf] = -dE;
                }
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                for(int d = 0; d < 3; d++) {
                    reg_dF[((size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf) * 3u + (size_t)d]
                        += ws.edge_dF[((size_t)p * (size_t)N_RT_FREQ_BINS + (size_t)kf) * 3u + (size_t)d];
                }
#endif
            }
#ifdef RT_INFRARED
            double s_ir = ws.cell_scale[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)RT_FREQ_BIN_INFRARED];
            if(j < n_core) {
                const double sj_ir = ws.cell_scale[(size_t)j * (size_t)N_RT_FREQ_BINS + (size_t)RT_FREQ_BIN_INFRARED];
                if(sj_ir < s_ir) {s_ir = sj_ir;}
            } else if(!ghost_scale.empty()) {
                const double sg_ir = ghost_scale[(size_t)(j - n_core) * (size_t)N_RT_FREQ_BINS + (size_t)RT_FREQ_BIN_INFRARED];
                if(sg_ir < s_ir) {s_ir = sg_ir;}
            }
            reg_dE_irT[(size_t)i] += s_ir * ws.edge_irT[(size_t)p];
#endif
        }
        if(fct_hits_out) {cell_fct_hits[(size_t)i] = loc_hits;}
    });
    if(fct_hits_out) {
        uint64_t sum_h = 0ULL;
        for(int i = 0; i < n_core; i++) {sum_h += cell_fct_hits[(size_t)i];}
        *fct_hits_out += sum_h;
    }

    /* Deterministic fixed-order reduction of exterior ghost return (zero atomics!) */
    if(track_ghost_return && n_ghost > 0 && !ws.edge_ghost_dE.empty()) {
        if((int)ghost_dE.size() != n_ghost * N_RT_FREQ_BINS) {
            ghost_dE.assign((size_t)n_ghost * (size_t)N_RT_FREQ_BINS, 0.0);
        }
        for(int i = 0; i < n_core; i++) {
            for(int p = g.row_ptr[(size_t)i]; p < g.row_ptr[(size_t)(i + 1)]; p++) {
                if(!ws.edge_act[(size_t)p]) {continue;}
                const int j = g.col_idx[(size_t)p];
                if(j >= n_core) {
                    const int gj = j - n_core;
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        ghost_dE[(size_t)gj * (size_t)N_RT_FREQ_BINS + (size_t)kf]
                            += ws.edge_ghost_dE[(size_t)p * (size_t)N_RT_FREQ_BINS + (size_t)kf];
                    }
                }
            }
        }
    }
}

/* Native kick + Eddington + kappa refresh sequence (zero atomics, deterministic floor tally) */
ML_RT_NOINLINE
static void rt_apply_compact_kick_and_refresh(struct particle_data *P_sub,
                                              struct gas_cell_data *C_sub,
                                              int n_core,
                                              const std::vector<uint8_t> &active_mask,
                                              const std::vector<double> &cell_dt,
                                              bool refresh_all_kappas,
                                              double *dv_rad_accum,
                                              double *floor_added_band)
{
    std::vector<double> cell_floor;
    if(floor_added_band && n_core > 0) {
        cell_floor.assign((size_t)n_core * (size_t)N_RT_FREQ_BINS, 0.0);
    }
    rt_host_par_for(n_core, [&](int i) {
        if(!active_mask[(size_t)i]) {return;}
        if(P_sub[i].Type != 0 || !(P_sub[i].Mass > 0.0)) {return;}
        const double dt_i = cell_dt[(size_t)i];
        if(!(dt_i > 0.0)) {return;}

        /* Exact native RP & radiation-gas work term: isolate rad-work cleanly
         * from stale opening hydro DtInternalEnergy before applying and zeroing. */
        const Vec3<MyDouble> a_before = C_sub[i].HydroAccel;
        C_sub[i].DtInternalEnergy = 0;
        rt_apply_radpressure_work_cell(i, dt_i, P_sub, C_sub);
        const double du_rw = (double)C_sub[i].DtInternalEnergy * dt_i;
        if(std::isfinite(du_rw) && du_rw != 0.0) {
            const double u_rw = std::max((double)All.MinEgySpec, (double)C_sub[i].InternalEnergy + du_rw);
            C_sub[i].InternalEnergy     = (MyFloat)u_rw;
            C_sub[i].InternalEnergyPred = (MyFloat)u_rw;
        }
        C_sub[i].DtInternalEnergy = 0;
        if(dv_rad_accum) {
#ifdef RT_RAD_PRESSURE_OUTPUT
            for(int d = 0; d < 3; d++) {dv_rad_accum[i * 3 + d] += (double)C_sub[i].Rad_Accel[d] * dt_i;}
#else
            for(int d = 0; d < 3; d++) {dv_rad_accum[i * 3 + d] += (double)(C_sub[i].HydroAccel[d] - a_before[d]) * dt_i;}
#endif
        }

        /* Exact native driftkick + kappa refresh (matching cooling.cc driftkick branches) */
#if defined(RT_INFRARED)
        if(!refresh_all_kappas) {
            C_sub[i].Rad_Kappa[RT_FREQ_BIN_INFRARED] = (MyFloat)rt_update_driftkick_and_ir_kappa(i, dt_i, P_sub, C_sub);
        } else {
            rt_update_driftkick(i, dt_i, 0, P_sub, C_sub);
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {C_sub[i].Rad_Kappa[kf] = (MyFloat)rt_kappa(i, kf, P_sub, C_sub);}
        }
#else
        rt_update_driftkick(i, dt_i, 0, P_sub, C_sub);
        if(refresh_all_kappas) {
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {C_sub[i].Rad_Kappa[kf] = (MyFloat)rt_kappa(i, kf, P_sub, C_sub);}
        }
#endif
        rt_eddington_update_calculation(i, P_sub, C_sub);

        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
            double e_val = (double)C_sub[i].Rad_E_gamma[kf];
            if(!std::isfinite(e_val) || e_val < (double)MIN_REAL_NUMBER) {
                const double add = (double)MIN_REAL_NUMBER - (std::isfinite(e_val) ? e_val : 0.0);
                if(add > 0.0 && !cell_floor.empty()) {
                    cell_floor[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf] = add;
                }
                e_val = (double)MIN_REAL_NUMBER;
                C_sub[i].Rad_E_gamma[kf] = (MyFloat)e_val;
            }
            C_sub[i].Rad_E_gamma_Pred[kf] = C_sub[i].Rad_E_gamma[kf];
            C_sub[i].Dt_Rad_E_gamma[kf]   = 0;
#ifdef RT_EVOLVE_FLUX
            C_sub[i].Rad_Flux_Pred[kf] = C_sub[i].Rad_Flux[kf];
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
            C_sub[i].Dt_Rad_Flux[kf]   = {};
#endif
#endif
        }
    });
    if(floor_added_band && !cell_floor.empty()) {
        for(int i = 0; i < n_core; i++) {
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                floor_added_band[kf] += cell_floor[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf];
            }
        }
    }
}

/* Compute exact native per-cell RT timestep using timestep_radiation_courant() */
static double rt_cell_native_dt(int i, struct particle_data *P_sub, struct gas_cell_data *C_sub)
{
    const double L_p = std::max(1.0e-30, (double)P_sub[i].Get_Particle_Size());
    double dt_r = timestep_radiation_courant(i, L_p, P_sub, C_sub);
#if (defined(RT_OTVET) || defined(RT_FLUXLIMITEDDIFFUSION)) && defined(RT_COMPGRAD_EDDINGTON_TENSOR) && !defined(RT_EVOLVE_FLUX)
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
        const double kappa_d = rt_diffusion_coefficient(i, kf, C_sub);
        const double dt_diff = 0.25 * (L_p * All.cf_atime) * (L_p * All.cf_atime) / (MIN_REAL_NUMBER + kappa_d);
        if(dt_diff > 0.0 && dt_diff < dt_r) {dt_r = dt_diff;}
    }
#endif
    return (std::isfinite(dt_r) && dt_r > 0.0) ? dt_r : 1.0e-12;
}

/* C2a: Exact native per-cell-level compact-graph explicit M1 sub-stepper over dt_seg.
 * Assigns power-of-2 local levels smoothed <= 2x across CSR neighbors (matching
 * TRANSPORT_SUBCYCLE_CELL_LEVELS). Returns substep count or -1 on fail-closed cap. */
ML_RT_NOINLINE
static int rt_run_c2a_segment(struct particle_data *P_sub,
                              struct gas_cell_data *C_sub,
                              const MlRtCsrGraph &g,
                              const std::vector<MlRtSrcWire> &srcs,
                              const std::vector<double> &du_hydro_rate,
                              double dt_seg,
                              bool track_ghost_return,
                              std::vector<double> &ghost_dE,
                              double *dv_rad_accum,
                              double *floor_added_band)
{
    const int n_core = g.n_core;
    if(n_core <= 0 || !(dt_seg > 0.0)) {return 0;}

    /* Compute per-cell native RT CFL timesteps */
    std::vector<double> dt_cfl((size_t)n_core, dt_seg);
    double dt_min = dt_seg;
    for(int i = 0; i < n_core; i++) {
        dt_cfl[(size_t)i] = std::min(dt_seg, rt_cell_native_dt(i, P_sub, C_sub));
        if(dt_cfl[(size_t)i] < dt_min) {dt_min = dt_cfl[(size_t)i];}
    }
    int n_sub = (int)std::ceil(dt_seg / std::max(dt_min, 1.0e-30));
    if(n_sub < 1) {n_sub = 1;}
    if(n_sub > ML_RT_MAX_SUBSTEPS) {return -1;}

    /* Round n_sub up to clean power of 2 for exact per-cell local level synchronization; fail closed if > cap */
    int n_pow2 = 1;
    while(n_pow2 < n_sub && n_pow2 <= ML_RT_MAX_SUBSTEPS) {n_pow2 <<= 1;}
    if(n_pow2 > ML_RT_MAX_SUBSTEPS) {return -1;}
    const double dt_base = dt_seg / (double)n_pow2;

    /* Match native transport_level_assign (transport_subcycle.cc:1344-1356): each cell's effective
     * transport step is min(own_dt, min_{j in N(i)} own_dt[j]) so coarse cells sharing a face with
     * smaller neighbors respect the pair crossing CFL, followed by 2:1 smoothing across CSR edges. */
    std::vector<double> dt_eff((size_t)n_core, dt_seg);
    for(int i = 0; i < n_core; i++) {
        double d_i = dt_cfl[(size_t)i];
        for(int p = g.row_ptr[(size_t)i]; p < g.row_ptr[(size_t)(i + 1)]; p++) {
            const int j = g.col_idx[(size_t)p];
            if(j < n_core && dt_cfl[(size_t)j] < d_i) {d_i = dt_cfl[(size_t)j];}
        }
        dt_eff[(size_t)i] = d_i;
    }
    std::vector<int> stride((size_t)n_core, 1);
    for(int i = 0; i < n_core; i++) {
        int s = 1;
        /* Deferred multi-level cells (s > 1) accumulate 2 fine-neighbor sub-fluxes before kicking
         * Rad_Flux, so require s * dt_base <= 0.25 * dt_eff[i] to stay strictly inside the explicit
         * M1 donor-stability bound without altering n_pow2 or adding any non-native slope limiter. */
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

    std::vector<uint8_t> act((size_t)n_core, 0u);
    std::vector<double>  cdt((size_t)n_core, 0.0);
    std::vector<double>  reg_dE((size_t)n_core * (size_t)N_RT_FREQ_BINS, 0.0);
    std::vector<double>  reg_dF((size_t)n_core * (size_t)N_RT_FREQ_BINS * 3u, 0.0);
    std::vector<double>  reg_dE_irT((size_t)n_core, 0.0);
    MlRtFluxScratch      flux_ws{};
#ifdef COOLING
    std::vector<double>  v_pre_cool((size_t)n_core * 3u, 0.0);
#endif

    for(int step = 0; step < n_pow2; step++) {
        /* Exact native run.cc:1050->1080->1113->1222 operator order:
         *   gradients -> transport -> driftkick -> rt_source_injection -> cooling/photoionization!
         * Placing rt_source_injection right before cooling guarantees freshly injected H0 photons
         * photoionize HI -> HII and lower Rad_Kappa[H0] BEFORE the next step's driftkick absorbs them. */
        for(int i = 0; i < n_core; i++) {
            if((step % stride[(size_t)i]) == 0) {
                act[(size_t)i] = 1u;
                cdt[(size_t)i] = (double)stride[(size_t)i] * dt_base;
            } else {
                act[(size_t)i] = 0u;
                cdt[(size_t)i] = 0.0;
            }
        }
        rt_refresh_compact_gradients(P_sub, C_sub, g, &act);

        /* Conservative per-edge flux register accumulation (fires every edge at min(stride[i], stride[j])) */
        rt_eval_compact_flux_register_step(P_sub, C_sub, g, stride, step, dt_base,
                                           reg_dE, reg_dF, reg_dE_irT, track_ghost_return, ghost_dE,
                                           flux_ws, &g_rt_ctx.stat_fct_hits);

        /* Flush & kick cells finishing their stride interval at (step + 1) % stride[i] == 0
         * (guarantees 100% of registers flush by step == n_pow2 - 1!) */
        for(int i = 0; i < n_core; i++) {
            if(((step + 1) % stride[(size_t)i]) == 0) {
                act[(size_t)i] = 1u;
                const double dt_i = (double)stride[(size_t)i] * dt_base;
                cdt[(size_t)i] = dt_i;
                const double inv_dt_i = 1.0 / dt_i;
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    C_sub[i].Dt_Rad_E_gamma[kf] = (MyFloat)(reg_dE[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf] * inv_dt_i);
                    reg_dE[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf] = 0.0;
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                    for(int d = 0; d < 3; d++) {
                        C_sub[i].Dt_Rad_Flux[kf][d] = (MyFloat)(reg_dF[((size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf) * 3u + (size_t)d] * inv_dt_i);
                        reg_dF[((size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf) * 3u + (size_t)d] = 0.0;
                    }
#endif
                }
#ifdef RT_INFRARED
                C_sub[i].Dt_Rad_E_gamma_T_weighted_IR = (MyFloat)(reg_dE_irT[(size_t)i] * inv_dt_i);
                reg_dE_irT[(size_t)i] = 0.0;
#endif
            } else {
                act[(size_t)i] = 0u;
                cdt[(size_t)i] = 0.0;
            }
        }

        /* Exact exponential-integrator source + absorption kick -> cooling/photoionization + kappa refresh:
         * Converting discrete source deposits to Rad_Je (+ Dt_Rad_Flux) lets native rt_update_driftkick()
         * integrate dE/dt = (Dt_transport + S_E) - a*E via slabfac(a*dt) = (1-exp(-a*dt))/(a*dt), giving
         * exact IR conservation, zero neutral H0 wipeout, and zero un-absorbed macro-step H0 spikes! */
        std::vector<double> je_saved;
        rt_inject_sources_to_je_rates(P_sub, C_sub, n_core, srcs, dt_base, act, cdt, je_saved, dv_rad_accum);
        rt_apply_compact_kick_and_refresh(P_sub, C_sub, n_core, act, cdt, /*refresh_all_kappas=*/false,
                                          dv_rad_accum, floor_added_band);
        rt_restore_je_rates(C_sub, n_core, je_saved);
        for(int i = 0; i < n_core; i++) {
            if(act[(size_t)i]) {
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    C_sub[i].Rad_E_gamma_Pred[kf] = C_sub[i].Rad_E_gamma[kf];
#ifdef RT_EVOLVE_FLUX
                    C_sub[i].Rad_Flux_Pred[kf]    = C_sub[i].Rad_Flux[kf];
#endif
                }
            }
        }

#if defined(RT_CHEM_PHOTOION) && (!defined(COOLING) || (defined(COOL_GRACKLE) && !(COOL_GRACKLE_CHEMISTRY > 0)))
        if(!ml_rt_chem_step_scratch_cells(n_core, P_sub, C_sub, cdt.data())) {return -1;}
#endif
#ifdef COOLING
        for(int i = 0; i < n_core; i++) {
            if(!act[(size_t)i]) {continue;}
            for(int d = 0; d < 3; d++) {v_pre_cool[(size_t)i * 3u + (size_t)d] = (double)P_sub[i].Vel[d];}
            C_sub[i].DtInternalEnergy = (i < (int)du_hydro_rate.size()) ? (MyFloat)du_hydro_rate[(size_t)i] : (MyFloat)0;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            C_sub[i].GravWorkTerm = {};
#endif
#ifndef COOLING_OPERATOR_SPLIT
            C_sub[i].CoolingIsOperatorSplitThisTimestep = 0;
#endif
        }
        if(!ml_cooling_step_scratch_cells(n_core, P_sub, C_sub, cdt.data())) {return -1;}
        for(int i = 0; i < n_core; i++) {
            if(!act[(size_t)i]) {continue;}
            if(dv_rad_accum) {
                for(int d = 0; d < 3; d++) {
                    dv_rad_accum[(size_t)i * 3u + (size_t)d] += (double)P_sub[i].Vel[d] - v_pre_cool[(size_t)i * 3u + (size_t)d];
                }
            }
            C_sub[i].DtInternalEnergy = 0;
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                C_sub[i].Rad_Kappa[kf] = (MyFloat)rt_kappa(i, kf, P_sub, C_sub);
            }
        }
#else
        /* Adiabatic RT-only build (!COOLING): explicitly advance hydro PdV/shock work so it is never dropped */
        for(int i = 0; i < n_core; i++) {
            if(!act[(size_t)i]) {continue;}
            if(i < (int)du_hydro_rate.size()) {
                const double u_next = std::max((double)All.MinEgySpec,
                                               (double)C_sub[i].InternalEnergy + du_hydro_rate[(size_t)i] * cdt[(size_t)i]);
                C_sub[i].InternalEnergy     = (MyFloat)u_next;
                C_sub[i].InternalEnergyPred = (MyFloat)u_next;
            }
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                C_sub[i].Rad_Kappa[kf] = (MyFloat)rt_kappa(i, kf, P_sub, C_sub);
            }
        }
#endif
    }
    return n_pow2;
}

/* Extract 12D local+neighborhood feature vector for cell i and band kf (geometry-agnostic!) */
static void rt_extract_nn_features(int i, int kf,
                                   const struct particle_data *P_sub,
                                   const struct gas_cell_data *C_sub,
                                   const MlRtCsrGraph &g,
                                   const std::vector<double> &src_rate_cell,
                                   double dt_macro,
                                   double xout[ML_RT_NN_IN])
{
    const double V_i = std::max(1.0e-30, (double)P_sub[i].Mass / std::max(1.0e-30, (double)C_sub[i].Density));
    const double h_i = std::max(1.0e-30, (double)P_sub[i].Get_Particle_Size() * All.cf_atime);
    const double rho_i = std::max(1.0e-30, (double)C_sub[i].Density * All.cf_a3inv);
    const double e_i = std::max(1.0e-30, (double)C_sub[i].Rad_E_gamma[kf]);
    const double u_i = e_i / V_i;
    const double kap_i = std::max(0.0, (double)C_sub[i].Rad_Kappa[kf]);
    const double tau_i = h_i * kap_i * rho_i;

    double sum_log_u = 0.0, max_log_u = log(u_i + 1.0e-30), sum_tau = 0.0;
    int cnt = 0;
    for(int p = g.row_ptr[(size_t)i]; p < g.row_ptr[(size_t)(i + 1)]; p++) {
        const int j = g.col_idx[(size_t)p];
        const double V_j = std::max(1.0e-30, (double)P_sub[j].Mass / std::max(1.0e-30, (double)C_sub[j].Density));
        const double u_j = std::max(1.0e-30, (double)C_sub[j].Rad_E_gamma[kf]) / V_j;
        const double lu = log(u_j + 1.0e-30);
        sum_log_u += lu;
        if(lu > max_log_u) {max_log_u = lu;}
        sum_tau += std::max(1.0e-30, (double)P_sub[j].Get_Particle_Size() * All.cf_atime) *
                   std::max(0.0, (double)C_sub[j].Rad_Kappa[kf]) *
                   std::max(1.0e-30, (double)C_sub[j].Density * All.cf_a3inv);
        cnt++;
    }
    const double mean_log_u = (cnt > 0) ? (sum_log_u / (double)cnt) : log(u_i + 1.0e-30);
    const double mean_tau   = (cnt > 0) ? (sum_tau / (double)cnt) : tau_i;

    double f_red = 0.0;
#ifdef RT_EVOLVE_FLUX
    const double fmag = sqrt((double)C_sub[i].Rad_Flux[kf].norm_sq());
    f_red = std::min(1.0, fmag / (C_LIGHT_CODE_REDUCED * e_i + 1.0e-30));
#endif
    const double src_ratio = (src_rate_cell[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf] * dt_macro) / (e_i + 1.0e-30);
    const double u_fl = std::max(1.0e-30, (double)All.MinEgySpec);
    const double xi_u = log((std::max((double)C_sub[i].InternalEnergy, u_fl) - u_fl + 1.0e-3 * u_fl) / u_fl);

    xout[0]  = log(u_i + 1.0e-30);
    xout[1]  = mean_log_u;
    xout[2]  = max_log_u;
    xout[3]  = log(1.0 + tau_i);
    xout[4]  = log(1.0 + mean_tau);
    xout[5]  = log(std::max(1.0e-12, C_LIGHT_CODE_REDUCED * dt_macro / h_i));
    xout[6]  = f_red;
    xout[7]  = log(1.0 + std::max(0.0, src_ratio));
    xout[8]  = log(rho_i + 1.0e-30);
    xout[9]  = xi_u;
    xout[10] = (N_RT_FREQ_BINS > 1) ? ((double)kf / (double)(N_RT_FREQ_BINS - 1)) : 0.0;
#ifdef RT_INFRARED
    xout[11] = (kf == RT_FREQ_BIN_INFRARED) ? 1.0 : 0.0;
#else
    xout[11] = 0.0;
#endif
}

/* Schur-complement asymptotic-preserving Picard-PCG macro-step for ONE band `kf`:
 *   Eliminates F^{n+1} = (F^n/dt - c^2 grad.(D E^{n+1})) / (1/dt + c kappa rho)
 *   -> SPD M-matrix system on u_i = E_i / V_i:
 *      (V_i + dt*V_i*alpha_i) u_i + dt * sum_j G_ij (u_i - u_j) = E_i^n + dt*S_i - dt*div_F0_i
 *   with strictly symmetric non-negative Schur conductance G_ij = G_ji >= 0.
 *   Commits strictly via ONE antisymmetric edge-flux pass into C_sub[i].Dt_Rad_E_gamma[kf]
 *   so native rt_update_driftkick() remains the single owner of absorption, IR re-emission,
 *   T_dust/T_rad, flux damping, and causality. */
/* Precomputed band-independent MFM face geometry on CSR edges (computed ONCE per geometry segment!) */
struct MlRtCsrEdgeGeom {
    std::vector<double> edge_A;
    std::vector<double> edge_inv_r;
    std::vector<double> edge_nx, edge_ny, edge_nz;
};

ML_RT_NOINLINE
static void rt_precompute_csr_edge_geom(const struct particle_data *P_sub,
                                        const struct gas_cell_data *C_sub,
                                        const MlRtCsrGraph &g,
                                        MlRtCsrEdgeGeom &eg)
{
    const int n_core = g.n_core;
    const size_t nnz = g.col_idx.size();
    eg.edge_A.assign(nnz, 0.0);
    eg.edge_inv_r.assign(nnz, 0.0);
    eg.edge_nx.assign(nnz, 0.0);
    eg.edge_ny.assign(nnz, 0.0);
    eg.edge_nz.assign(nnz, 0.0);

    rt_host_par_for(n_core, [&](int i) {
        MlRtPairLocal loc{};
        rt_pack_pair_local(i, P_sub, C_sub, loc);
        const double V_i_c = (double)P_sub[i].Mass / std::max(1.0e-30, (double)C_sub[i].Density);
        const double L_i = P_sub[i].Get_Particle_Size();
        const double hi = std::max(1.0e-30, (double)P_sub[i].KernelRadius);
        double hinv_i = 0.0, hinv3_i = 0.0, hinv4_i = 0.0;
        kernel_hinv(hi, &hinv_i, &hinv3_i, &hinv4_i);

        for(int p = g.row_ptr[(size_t)i]; p < g.row_ptr[(size_t)(i + 1)]; p++) {
            const int j = g.col_idx[(size_t)p];
            double dx = (double)P_sub[i].Pos[0] - (double)P_sub[j].Pos[0];
            double dy = (double)P_sub[i].Pos[1] - (double)P_sub[j].Pos[1];
            double dz = (double)P_sub[i].Pos[2] - (double)P_sub[j].Pos[2];
            rt_wrap_delta(dx, dy, dz);
            const double r2 = dx*dx + dy*dy + dz*dz;
            if(!(r2 > 0.0)) {continue;}
            const double r = sqrt(r2);
            const double rinv = 1.0 / r;
            struct kernel_hydra kern{};
            kern.r = r; kern.dp = rt_make_vec3(dx, dy, dz);
            const double u_i = r * hinv_i;
            if(u_i < 1.0) {kernel_main(u_i, hinv3_i, hinv4_i, &kern.wk_i, &kern.dwk_i, 0);}
            const double hj = std::max(1.0e-30, (double)P_sub[j].KernelRadius);
            double hinv_j = 0.0, hinv3_j = 0.0, hinv4_j = 0.0;
            kernel_hinv(hj, &hinv_j, &hinv3_j, &hinv4_j);
            const double u_j = r * hinv_j;
            if(u_j < 1.0) {kernel_main(u_j, hinv3_j, hinv4_j, &kern.wk_j, &kern.dwk_j, 0);}
            if(kern.wk_i == 0.0 && kern.wk_j == 0.0) {continue;}

            const double V_j_c = (double)P_sub[j].Mass / std::max(1.0e-30, (double)C_sub[j].Density);
            Vec3<double> Face_Area_Vec = {};
            double Face_Area_Norm = 0.0, vc1 = 1.0, vc2 = 1.0;
            const double cnumcrit2 = ((double)CONDITION_NUMBER_DANGER) * ((double)CONDITION_NUMBER_DANGER)
                                   - (double)loc.ConditionNumber * (double)loc.ConditionNumber;
            compute_finitevol_faces(loc, C_sub[j], kern, rinv, r2, V_i_c, V_j_c,
                                    L_i, P_sub[j].Get_Particle_Size(), cnumcrit2,
                                    Face_Area_Vec, Face_Area_Norm, vc1, vc2);
            if(!(Face_Area_Norm > 0.0) || !std::isfinite(Face_Area_Norm)) {continue;}
            eg.edge_A[(size_t)p] = Face_Area_Norm;
            eg.edge_inv_r[(size_t)p] = 1.0 / (r * All.cf_atime);
            /* Unit vector pointing i -> j: (-dx, -dy, -dz) / r */
            eg.edge_nx[(size_t)p] = -dx * rinv;
            eg.edge_ny[(size_t)p] = -dy * rinv;
            eg.edge_nz[(size_t)p] = -dz * rinv;
        }
    });
}

ML_RT_NOINLINE
static bool rt_schur_picard_pcg_band(int kf,
                                     struct particle_data *P_sub,
                                     struct gas_cell_data *C_sub,
                                     const MlRtCsrGraph &g,
                                     const MlRtCsrEdgeGeom &eg,
                                     const std::vector<double> &src_e_rate,
                                     const std::vector<double> &warm_u_init, /* empty for cold-start C2b */
                                     double dt_macro,
                                     bool track_ghost_return,
                                     std::vector<double> &ghost_dE,
                                     int max_picard,
                                     int &picard_used,
                                     double &rel_res_out)
{
    const int n_core = g.n_core;
    const int n_tot  = g.n_tot;
    const int n_ghost = n_tot - n_core;
    const double c_r = C_LIGHT_CODE_REDUCED;
    const double c2  = c_r * c_r;
    const double inv_dt = 1.0 / std::max(dt_macro, 1.0e-30);

    std::vector<double> V((size_t)n_tot, 1.0);
    std::vector<double> u_n((size_t)n_tot, 0.0);
    double e_band_tot = 0.0;
    for(int i = 0; i < n_tot; i++) {
        V[(size_t)i] = std::max(1.0e-30, (double)P_sub[i].Mass / std::max(1.0e-30, (double)C_sub[i].Density)) / All.cf_a3inv;
        const double ei = std::max(0.0, (double)C_sub[i].Rad_E_gamma[kf]);
        u_n[(size_t)i] = ei / V[(size_t)i];
        e_band_tot += ei;
        if(i < n_core) {e_band_tot += dt_macro * std::max(0.0, src_e_rate[(size_t)i]);}
    }
    if(!(e_band_tot > 1.0e-25)) {
        /* Empty band (zero photons and zero sources): exact zero flux, zero residual, skip PCG! */
        for(int i = 0; i < n_core; i++) {
            C_sub[i].Dt_Rad_E_gamma[kf] = 0;
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
            C_sub[i].Dt_Rad_Flux[kf] = {};
#endif
        }
        picard_used = 0;
        rel_res_out = 0.0;
        return true;
    }

    /* Reuse precomputed band-independent symmetric MFM edge geometry */
    const size_t nnz = g.col_idx.size();
    std::vector<double> edge_G(nnz, 0.0);
    const std::vector<double> &edge_A     = eg.edge_A;
    const std::vector<double> &edge_inv_r = eg.edge_inv_r;
    const std::vector<double> &edge_nx    = eg.edge_nx;
    const std::vector<double> &edge_ny    = eg.edge_ny;
    const std::vector<double> &edge_nz    = eg.edge_nz;

    /* Initialize iterate u_cur (warm-start from Neural M1 if provided, else cold-start u_n) */
    std::vector<double> u_cur = u_n;
    if((int)warm_u_init.size() == n_core) {
        for(int i = 0; i < n_core; i++) {
            if(std::isfinite(warm_u_init[(size_t)i]) && warm_u_init[(size_t)i] >= 0.0) {
                u_cur[(size_t)i] = warm_u_init[(size_t)i];
            }
        }
    }

    std::vector<double> diag((size_t)n_core, 1.0), rhs((size_t)n_core, 0.0);
    std::vector<double> x((size_t)n_core, 0.0), r_v((size_t)n_core, 0.0);
    std::vector<double> z_v((size_t)n_core, 0.0), p_v((size_t)n_core, 0.0), Ap((size_t)n_core, 0.0);

    picard_used = 0;
    rel_res_out = 1.0;
    bool converged = false;

    for(int pic = 0; pic < max_picard; pic++) {
        picard_used = pic + 1;

        /* Assemble symmetric non-negative Schur-complement edge conductance G_ij = G_ji >= 0 */
        rt_host_par_for(n_core, [&](int i) {
            const double rho_i = std::max(1.0e-30, (double)C_sub[i].Density * All.cf_a3inv);
            const double kap_i = std::max(0.0, (double)C_sub[i].Rad_Kappa[kf]);
            const double alpha_i = std::max(0.0, rt_absorption_rate(i, kf, P_sub, C_sub));
            double d_sum = V[(size_t)i] * (1.0 + dt_macro * alpha_i);
            double rhs_i = V[(size_t)i] * u_n[(size_t)i] + dt_macro * src_e_rate[(size_t)i];

            for(int p = g.row_ptr[(size_t)i]; p < g.row_ptr[(size_t)(i + 1)]; p++) {
                const int j = g.col_idx[(size_t)p];
                const double A_ij = edge_A[(size_t)p];
                if(!(A_ij > 0.0)) {edge_G[(size_t)p] = 0.0; continue;}
                const double rho_j = std::max(1.0e-30, (double)C_sub[j].Density * All.cf_a3inv);
                const double kap_j = std::max(0.0, (double)C_sub[j].Rad_Kappa[kf]);
                const double sig_ij = 0.5 * (kap_i * rho_i + kap_j * rho_j);
                /* Symmetrized Eddington projection n_hat . D_sym . n_hat (clamped >= 1/12 = 0.25 * 1/3 floor) */
                const Vec3<double> nh = rt_make_vec3(edge_nx[(size_t)p], edge_ny[(size_t)p], edge_nz[(size_t)p]);
                const double d_ii = dot(nh, C_sub[i].ET[kf].matvec(nh));
                const double d_jj = dot(nh, C_sub[j].ET[kf].matvec(nh));
                const double D_nn = std::max(1.0 / 12.0, 0.5 * (d_ii + d_jj));
                const double G_ij = A_ij * (c2 * D_nn * edge_inv_r[(size_t)p]) / (inv_dt + c_r * sig_ij);
                edge_G[(size_t)p] = (std::isfinite(G_ij) && G_ij > 0.0) ? G_ij : 0.0;

                d_sum += dt_macro * edge_G[(size_t)p];
                if(j >= n_core) {
                    /* Dirichlet contribution from 1-ring exterior ghost bath */
                    rhs_i += dt_macro * edge_G[(size_t)p] * u_n[(size_t)j];
                }
#ifdef RT_EVOLVE_FLUX
                /* Explicit lag of old flux F^n / (1 + c*dt*sig): -dt * A_ij * 0.5*(F_i/V_i + F_j/V_j).n_hat / (1 + c*dt*sig) */
                const double damp = 1.0 / (1.0 + dt_macro * c_r * sig_ij);
                const double f_proj_i = ((double)C_sub[i].Rad_Flux[kf][0] * nh[0] +
                                         (double)C_sub[i].Rad_Flux[kf][1] * nh[1] +
                                         (double)C_sub[i].Rad_Flux[kf][2] * nh[2]) / V[(size_t)i];
                const double f_proj_j = ((double)C_sub[j].Rad_Flux[kf][0] * nh[0] +
                                         (double)C_sub[j].Rad_Flux[kf][1] * nh[1] +
                                         (double)C_sub[j].Rad_Flux[kf][2] * nh[2]) / V[(size_t)j];
                rhs_i -= dt_macro * damp * A_ij * 0.5 * (f_proj_i + f_proj_j);
#endif
            }
            diag[(size_t)i] = std::max(1.0e-30, d_sum);
            rhs[(size_t)i]  = std::max(0.0, rhs_i);
            x[(size_t)i]    = u_cur[(size_t)i];
        });

        /* Jacobi-Preconditioned Conjugate Gradient (SPD M-matrix) */
        double rhs_norm2 = 0.0;
        for(int i = 0; i < n_core; i++) {rhs_norm2 += rhs[(size_t)i] * rhs[(size_t)i];}
        const double rhs_norm = sqrt(rhs_norm2) + 1.0e-30;

        auto apply_A = [&](const std::vector<double> &vin, std::vector<double> &vout) {
            rt_host_par_for(n_core, [&](int i) {
                double s = diag[(size_t)i] * vin[(size_t)i];
                for(int p = g.row_ptr[(size_t)i]; p < g.row_ptr[(size_t)(i + 1)]; p++) {
                    const int j = g.col_idx[(size_t)p];
                    if(j < n_core) {s -= dt_macro * edge_G[(size_t)p] * vin[(size_t)j];}
                }
                vout[(size_t)i] = s;
            });
        };

        apply_A(x, Ap);
        double rz_old = 0.0, res_norm2 = 0.0, pt_rel = 0.0;
        for(int i = 0; i < n_core; i++) {
            r_v[(size_t)i] = rhs[(size_t)i] - Ap[(size_t)i];
            z_v[(size_t)i] = r_v[(size_t)i] / diag[(size_t)i];
            p_v[(size_t)i] = z_v[(size_t)i];
            rz_old += r_v[(size_t)i] * z_v[(size_t)i];
            res_norm2 += r_v[(size_t)i] * r_v[(size_t)i];
            const double denom_i = std::fabs(rhs[(size_t)i]) + diag[(size_t)i] * std::fabs(x[(size_t)i]);
            if(denom_i > 1.0e-10 * rhs_norm) {
                const double pr = std::fabs(r_v[(size_t)i]) / denom_i;
                if(pr > pt_rel) {pt_rel = pr;}
            }
        }
        double pcg_rel = sqrt(res_norm2) / rhs_norm;

        /* Require BOTH global L2 convergence AND pointwise local balance across 10 orders of magnitude
         * so a warm-start overshoot in shielded dark cells is always relaxed out without tripping on
         * O(1e-16) IEEE-754 rounding noise in zero-energy cold-start cells! */
        for(int it = 0; it < ML_RT_PCG_MAX_IT && (pcg_rel > ML_RT_PCG_REL_TOL || pt_rel > 1.0e-3); it++) {
            apply_A(p_v, Ap);
            double pAp = 0.0;
            for(int i = 0; i < n_core; i++) {pAp += p_v[(size_t)i] * Ap[(size_t)i];}
            if(!(pAp > 1.0e-30) || !std::isfinite(pAp)) {break;}
            const double alpha_cg = rz_old / pAp;
            double rz_new = 0.0;
            res_norm2 = 0.0;
            pt_rel = 0.0;
            for(int i = 0; i < n_core; i++) {
                x[(size_t)i] += alpha_cg * p_v[(size_t)i];
                r_v[(size_t)i] -= alpha_cg * Ap[(size_t)i];
                z_v[(size_t)i] = r_v[(size_t)i] / diag[(size_t)i];
                rz_new += r_v[(size_t)i] * z_v[(size_t)i];
                res_norm2 += r_v[(size_t)i] * r_v[(size_t)i];
                const double denom_i = std::fabs(rhs[(size_t)i]) + diag[(size_t)i] * std::fabs(x[(size_t)i]);
                if(denom_i > 1.0e-10 * rhs_norm) {
                    const double pr = std::fabs(r_v[(size_t)i]) / denom_i;
                    if(pr > pt_rel) {pt_rel = pr;}
                }
            }
            pcg_rel = sqrt(res_norm2) / rhs_norm;
            if(!(rz_old > 1.0e-30)) {break;}
            const double beta_cg = rz_new / rz_old;
            for(int i = 0; i < n_core; i++) {p_v[(size_t)i] = z_v[(size_t)i] + beta_cg * p_v[(size_t)i];}
            rz_old = rz_new;
        }

        /* Measure Picard step change */
        double diff2 = 0.0, norm2 = 0.0;
        for(int i = 0; i < n_core; i++) {
            const double xi_c = std::max(0.0, x[(size_t)i]);
            const double d = xi_c - u_cur[(size_t)i];
            diff2 += d * d;
            norm2 += xi_c * xi_c;
            u_cur[(size_t)i] = xi_c;
        }
        const double pic_rel = sqrt(diff2) / (sqrt(norm2) + 1.0e-30);
        rel_res_out = std::max(std::max(pcg_rel, pt_rel), pic_rel);
        if(pcg_rel <= ML_RT_PCG_REL_TOL * 10.0 && pt_rel <= 1.0e-2 && pic_rel <= ML_RT_PICARD_REL_TOL) {
            converged = true;
            break;
        }
    }

    /* Mandatory antisymmetric flux-form final commit into C_sub[i].Dt_Rad_E_gamma[kf]:
     *   Phi^sym_{ij} = G_ij * (u*_j - u*_i) - damp * A_ij * 0.5*(F_i/V_i + F_j/V_j).n_hat
     *   Strictly satisfies Phi^sym_{ji} == -Phi^sym_{ij} so sum_{i in core} Dt_Rad_E_gamma[kf] == 0
     *   over interior edges! Native rt_update_driftkick() then owns absorption, IR re-emission,
     *   T_dust/T_rad, flux damping, and causality. */
    std::vector<double> edge_g_ret;
    if(track_ghost_return && n_ghost > 0 && !g.col_idx.empty()) {edge_g_ret.assign(g.col_idx.size(), 0.0);}

    /* Precompute per-cell outgoing flux positivity scale s_i in (0, 1] so min(s_i, s_j) preserves antisymmetry! */
    std::vector<double> out_sum((size_t)n_core, 0.0);
    rt_host_par_for(n_core, [&](int i) {
        const double rho_i = std::max(1.0e-30, (double)C_sub[i].Density * All.cf_a3inv);
        const double kap_i = std::max(0.0, (double)C_sub[i].Rad_Kappa[kf]);
        double pos_out = 0.0;
        for(int p = g.row_ptr[(size_t)i]; p < g.row_ptr[(size_t)(i + 1)]; p++) {
            const int j = g.col_idx[(size_t)p];
            const double G_ij = edge_G[(size_t)p];
            if(!(G_ij > 0.0)) {continue;}
            const double u_j = (j < n_core) ? u_cur[(size_t)j] : u_n[(size_t)j];
            double phi_in = G_ij * (u_j - u_cur[(size_t)i]);
#ifdef RT_EVOLVE_FLUX
            const double rho_j = std::max(1.0e-30, (double)C_sub[j].Density * All.cf_a3inv);
            const double kap_j = std::max(0.0, (double)C_sub[j].Rad_Kappa[kf]);
            const double sig_ij = 0.5 * (kap_i * rho_i + kap_j * rho_j);
            const double damp = 1.0 / (1.0 + dt_macro * c_r * sig_ij);
            const double f_proj_i = ((double)C_sub[i].Rad_Flux[kf][0] * edge_nx[(size_t)p] +
                                     (double)C_sub[i].Rad_Flux[kf][1] * edge_ny[(size_t)p] +
                                     (double)C_sub[i].Rad_Flux[kf][2] * edge_nz[(size_t)p]) / V[(size_t)i];
            const double f_proj_j = ((double)C_sub[j].Rad_Flux[kf][0] * edge_nx[(size_t)p] +
                                     (double)C_sub[j].Rad_Flux[kf][1] * edge_ny[(size_t)p] +
                                     (double)C_sub[j].Rad_Flux[kf][2] * edge_nz[(size_t)p]) / V[(size_t)j];
            phi_in -= damp * edge_A[(size_t)p] * 0.5 * (f_proj_i + f_proj_j);
#endif
            if(phi_in < 0.0) {pos_out += (-phi_in) * dt_macro;}
        }
        out_sum[(size_t)i] = pos_out;
    });

    std::vector<double> scale_out((size_t)n_core, 1.0);
    for(int i = 0; i < n_core; i++) {
        const double avail = 0.95 * (V[(size_t)i] * u_n[(size_t)i] + dt_macro * src_e_rate[(size_t)i]);
        if(out_sum[(size_t)i] > avail && out_sum[(size_t)i] > 1.0e-30) {
            scale_out[(size_t)i] = std::max(0.0, avail / out_sum[(size_t)i]);
        }
    }

    rt_host_par_for(n_core, [&](int i) {
        const double rho_i = std::max(1.0e-30, (double)C_sub[i].Density * All.cf_a3inv);
        const double kap_i = std::max(0.0, (double)C_sub[i].Rad_Kappa[kf]);
        double dt_e_tot = 0.0;
        for(int p = g.row_ptr[(size_t)i]; p < g.row_ptr[(size_t)(i + 1)]; p++) {
            const int j = g.col_idx[(size_t)p];
            const double G_ij = edge_G[(size_t)p];
            if(!(G_ij > 0.0)) {continue;}
            const double u_j = (j < n_core) ? u_cur[(size_t)j] : u_n[(size_t)j];
            double phi_in = G_ij * (u_j - u_cur[(size_t)i]);
#ifdef RT_EVOLVE_FLUX
            const double rho_j = std::max(1.0e-30, (double)C_sub[j].Density * All.cf_a3inv);
            const double kap_j = std::max(0.0, (double)C_sub[j].Rad_Kappa[kf]);
            const double sig_ij = 0.5 * (kap_i * rho_i + kap_j * rho_j);
            const double damp = 1.0 / (1.0 + dt_macro * c_r * sig_ij);
            const double f_proj_i = ((double)C_sub[i].Rad_Flux[kf][0] * edge_nx[(size_t)p] +
                                     (double)C_sub[i].Rad_Flux[kf][1] * edge_ny[(size_t)p] +
                                     (double)C_sub[i].Rad_Flux[kf][2] * edge_nz[(size_t)p]) / V[(size_t)i];
            const double f_proj_j = ((double)C_sub[j].Rad_Flux[kf][0] * edge_nx[(size_t)p] +
                                     (double)C_sub[j].Rad_Flux[kf][1] * edge_ny[(size_t)p] +
                                     (double)C_sub[j].Rad_Flux[kf][2] * edge_nz[(size_t)p]) / V[(size_t)j];
            phi_in -= damp * edge_A[(size_t)p] * 0.5 * (f_proj_i + f_proj_j);
#endif
            const double sj = (j < n_core) ? scale_out[(size_t)j] : 1.0;
            const double sc = std::min(scale_out[(size_t)i], sj); /* strictly symmetric scaling! */
            const double phi_sym = sc * phi_in;
            dt_e_tot += phi_sym;
            if(track_ghost_return && j >= n_core && !edge_g_ret.empty()) {
                edge_g_ret[(size_t)p] = -phi_sym * dt_macro;
            }
        }
        C_sub[i].Dt_Rad_E_gamma[kf] = (MyFloat)dt_e_tot;
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
        /* Schur-consistent radiative pressure gradient driving Dt_Rad_Flux = -c^2 * V_i * ET * grad(u*) */
        {
            const double hi = std::max(1.0e-30, (double)P_sub[i].KernelRadius);
            double hinv = 0.0, hinv3 = 0.0, hinv4 = 0.0;
            kernel_hinv(hi, &hinv, &hinv3, &hinv4);
            Vec3<double> du_sum = {};
            double u_min = u_cur[(size_t)i], u_max = u_cur[(size_t)i], dr_max = 0.0;
            for(int p = g.row_ptr[(size_t)i]; p < g.row_ptr[(size_t)(i + 1)]; p++) {
                const int j = g.col_idx[(size_t)p];
                double dx = (double)P_sub[j].Pos[0] - (double)P_sub[i].Pos[0];
                double dy = (double)P_sub[j].Pos[1] - (double)P_sub[i].Pos[1];
                double dz = (double)P_sub[j].Pos[2] - (double)P_sub[i].Pos[2];
                rt_wrap_delta(dx, dy, dz);
                const double r = sqrt(dx*dx + dy*dy + dz*dz);
                const double uu = r * hinv;
                if(uu >= 1.0) {continue;}
                if(r > dr_max) {dr_max = r;}
                double wk = 0.0, dwk = 0.0;
                kernel_main(uu, hinv3, hinv4, &wk, &dwk, 0);
                const double uj = (j < n_core) ? u_cur[(size_t)j] : u_n[(size_t)j];
                if(uj < u_min) {u_min = uj;}
                if(uj > u_max) {u_max = uj;}
                du_sum += (wk * (uj - u_cur[(size_t)i])) * rt_make_vec3(dx, dy, dz);
            }
            Vec3<double> gU = C_sub[i].NV_T.matvec(du_sum);
            const double gU_mag = sqrt(gU.norm_sq());
            if(gU_mag > 0.0 && dr_max > 0.0) {
                const double lim = std::min(std::max(0.0, u_max - u_cur[(size_t)i]),
                                            std::max(0.0, u_cur[(size_t)i] - u_min));
                if(gU_mag * dr_max > lim) {gU *= (lim / (gU_mag * dr_max));}
            }
            const Vec3<double> et_gU = C_sub[i].ET[kf].matvec(gU);
            const double fl_fac = -c2 * V[(size_t)i] / All.cf_atime;
            for(int d = 0; d < 3; d++) {
                C_sub[i].Dt_Rad_Flux[kf][d] = (MyFloat)(fl_fac * et_gU[d]);
            }
        }
#endif
    });

    if(track_ghost_return && n_ghost > 0 && !edge_g_ret.empty()) {
        if((int)ghost_dE.size() != n_ghost * N_RT_FREQ_BINS) {
            ghost_dE.assign((size_t)n_ghost * (size_t)N_RT_FREQ_BINS, 0.0);
        }
        for(int i = 0; i < n_core; i++) {
            for(int p = g.row_ptr[(size_t)i]; p < g.row_ptr[(size_t)(i + 1)]; p++) {
                const int j = g.col_idx[(size_t)p];
                if(j >= n_core) {
                    ghost_dE[(size_t)(j - n_core) * (size_t)N_RT_FREQ_BINS + (size_t)kf] += edge_g_ret[(size_t)p];
                }
            }
        }
    }
    return converged;
}

/* Train Engine 1 neural RT macro-operator ON GPU via exact Engine 1 pipeline (same pattern as ml_op_cooling.cc) */
ML_RT_NOINLINE
static bool rt_train_neural_macro_op(MPI_Comm comm, uint64_t topo_epoch,
                                     const std::vector<double> &X_raw,
                                     const std::vector<double> &Y_raw,
                                     int n_sam, double lum_tot)
{
    if(g_rt_ctx.op_id < 0) {
        if(!ml_op_rt_init()) {return false;}
    }
    if(g_rt_ctx.op_id < 0 || n_sam < 64) {return false;}
    const auto t0 = std::chrono::steady_clock::now();

    /* Compute feature normalization box */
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
        nb.y_scale[o] = std::max(0.5, std::min(20.0, m));
    }

    const int rec_w = ML_RT_NN_IN + ML_RT_NN_OUT + 1; /* inputs + targets + weight */
    const int n_use = std::min(n_sam, 2400);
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
            if((k % 7) == 0) {continue;} /* hold out 1/7 for certification */
            for(int j = 0; j < rec_w; j++) {tr_recs.push_back(all_recs[(size_t)k * (size_t)rec_w + (size_t)j]);}
            tr_keys.push_back((uint64_t)(k + 1));
        }
        MlModelIdentity prev_id{};
        const uint64_t pgen = ml_engine_get_published_identity(g_rt_ctx.op_id, 0, prev_id) ? prev_id.generation : 0ULL;
        const uint64_t tok  = g_rt_ctx.next_pub_tok++;
        MlModelMeta mm{};
        mm.ood_max_norm = 4.0;

        if(tr_keys.size() < 32u ||
           !ml_engine_stage_samples_host(g_rt_ctx.op_id, 0, tr_recs.data(), tr_keys.data(), nullptr, (int)tr_keys.size(), false) ||
           !ml_engine_freeze_samples_raw(g_rt_ctx.op_id, 0, nullptr, topo_epoch, tok) ||
           !ml_engine_train_generic_quantum_device(g_rt_ctx.op_id, 0, 1200, true, false, nullptr, true) ||
           !ml_engine_release_frozen_samples_raw(g_rt_ctx.op_id, 0, nullptr) ||
           !ml_engine_stage_trained_candidate(g_rt_ctx.op_id, 0, tok, pgen, topo_epoch, mm, nullptr, 1200u)) {
            st_ok = 0;
        }
    }
    int st_all = 0;
    MPI_Allreduce(&st_ok, &st_all, 1, MPI_INT, MPI_LAND, comm);
    if(!st_all || ml_engine_collective_publish(comm, topo_epoch) < 1) {return false;}

    /* Fail-closed held-out RMSE certification on rank 0 */
    int acc_ok = 1;
    double rmse = 1.0;
    if(ThisTask == 0) {
        MlModelIdentity id_chk{};
        MlModelLease l_chk{};
        if(ml_engine_get_published_identity(g_rt_ctx.op_id, 0, id_chk) &&
           ml_engine_acquire_lease_pinned_raw(g_rt_ctx.op_id, 0, nullptr, id_chk, l_chk, true)) {
            std::vector<double> cpar(l_chk.arch.n_params, 0.0);
            if(ml_engine_copy_leased_params_host(l_chk, cpar.data(), l_chk.arch.n_params)) {
                double mse = 0.0;
                int nv = 0;
                for(int k = 0; k < w_cnt; k++) {
                    if((k % 7) != 0) {continue;}
                    const double *row = &all_recs[(size_t)k * (size_t)rec_w];
                    double yo[ML_RT_NN_OUT] = {0.0, 0.0};
                    rt_mlp_eval_dev(cpar.data(), row, yo);
                    const double err = (yo[0] - row[ML_RT_NN_IN]) * nb.y_scale[0];
                    if(std::isfinite(err)) {mse += err * err; nv++;} else {acc_ok = 0; break;}
                }
                rmse = (nv > 0) ? sqrt(mse / (double)nv) : 1.0;
                if(!(rmse < 0.35)) {acc_ok = 0;}
            } else {acc_ok = 0;}
            (void)ml_engine_release_lease_raw(l_chk, nullptr);
        } else {acc_ok = 0;}
    }
    MPI_Bcast(&acc_ok, 1, MPI_INT, 0, comm);
    MPI_Bcast(&rmse, 1, MPI_DOUBLE, 0, comm);

    const double train_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    g_rt_ctx.stat_train_ms += train_ms;
    g_rt_ctx.last_val_rmse  = rmse;
    if(!acc_ok) {return false;}

    g_rt_ctx.norm = nb;
    g_rt_ctx.published = 1;
    g_rt_ctx.validated_xwin = 0; /* require independent Window-1 cross-window validation. */
    return true;
}

} /* anonymous namespace */

/* ============================================================================
 * Public Lifecycle & Telemetry API
 * ============================================================================ */

bool ml_op_rt_init(void)
{
    if(g_rt_ctx.op_id >= 0) {return true;}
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
    g_rt_ctx.op_id = id;
    g_rt_ctx.finalized = 0;
    return true;
}

void ml_op_rt_reset_published(void)
{
    g_rt_ctx.published      = 0;
    g_rt_ctx.validated_xwin = 0;
    g_rt_ctx.windows_seen   = 0;
}

void ml_op_rt_finalize(void)
{
    if(g_rt_ctx.finalized) {return;}
    g_rt_ctx.finalized = 1;
    Kokkos::fence();
    if(g_rt_ctx.C_sub) {gizmo_gpu_free_shared(g_rt_ctx.C_sub); g_rt_ctx.C_sub = nullptr;}
    if(g_rt_ctx.P_sub) {gizmo_gpu_free_shared(g_rt_ctx.P_sub); g_rt_ctx.P_sub = nullptr;}
    g_rt_ctx.sub_cap = 0;
    if(ThisTask == 0 && g_rt_ctx.stat_calls > 0ULL) {
        printf("ML_OP_RT summary: calls=%llu substeps=%llu cap_vetoes=%llu guard_fb=%llu fct_hits=%llu "
               "pub=%d xval=%d rmse=%.4f train_ms=%.2f eval_ms=%.2f\n",
               (unsigned long long)g_rt_ctx.stat_calls,
               (unsigned long long)g_rt_ctx.stat_substeps,
               (unsigned long long)g_rt_ctx.stat_cap_vetoes,
               (unsigned long long)g_rt_ctx.stat_guard_fallbacks,
               (unsigned long long)g_rt_ctx.stat_fct_hits,
               g_rt_ctx.published, g_rt_ctx.validated_xwin,
               g_rt_ctx.last_val_rmse, g_rt_ctx.stat_train_ms, g_rt_ctx.stat_eval_ms);
        fflush(stdout);
    }
}

void ml_op_rt_get_stats(uint64_t *calls, uint64_t *substeps, uint64_t *cap_vetoes,
                        uint64_t *guard_fallbacks, double *train_ms, double *eval_ms)
{
    if(calls)           {*calls           = g_rt_ctx.stat_calls;}
    if(substeps)        {*substeps        = g_rt_ctx.stat_substeps;}
    if(cap_vetoes)      {*cap_vetoes      = g_rt_ctx.stat_cap_vetoes;}
    if(guard_fallbacks) {*guard_fallbacks = g_rt_ctx.stat_guard_fallbacks;}
    if(train_ms)        {*train_ms        = g_rt_ctx.stat_train_ms;}
    if(eval_ms)         {*eval_ms         = g_rt_ctx.stat_eval_ms;}
}

/* ============================================================================
 * Collective Pre-Proposal Interior Multi-Group M1 RT Solve
 * ============================================================================ */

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
    res_out = MlRtWindowResult{};
    res_out.n_local_gas = n_core_gas_loc;
    res_out.n_bands     = N_RT_FREQ_BINS;
    if(!(dt_w > 0.0) || !std::isfinite(dt_w)) {return false;}

    const auto t_eval0 = std::chrono::steady_clock::now();
    int rank = 0, n_ranks = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &n_ranks);

    /* 1. Local core + full symmetric kernel-support exterior ghost shell discovery */
    std::vector<int> ext_ghost_local;
    double r_core_max_loc = r_cut;
    double r_core_h_max_loc = r_cut;
    double max_disp_over_h_loc = 0.0;
    double max_rad_disp_over_h_loc = 0.0;
    std::vector<uint8_t> is_core_local((size_t)std::max(1, N_gas), 0u);
    for(int g = 0; g < n_core_gas_loc; g++) {
        const int i = core_gas_idx[g];
        if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
        is_core_local[(size_t)i] = 1u;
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
            /* Radial displacement relative to x_cut distinguishes pure orbital rotation from collapse/expansion */
            double rx1 = core_pos_end[g * 3 + 0] - x_cut[0], ry1 = core_pos_end[g * 3 + 1] - x_cut[1], rz1 = core_pos_end[g * 3 + 2] - x_cut[2];
            rt_wrap_delta(rx1, ry1, rz1);
            const double dr_h = std::fabs(sqrt(rx1*rx1 + ry1*ry1 + rz1*rz1) - r_c) / hi;
            if(dr_h > max_rad_disp_over_h_loc) {max_rad_disp_over_h_loc = dr_h;}
        }
    }

    double glob_scalars[4] = {0.0, 0.0, 0.0, 0.0};
    double loc_scalars[4]  = {r_core_max_loc, r_core_h_max_loc, max_disp_over_h_loc, max_rad_disp_over_h_loc};
    MPI_Allreduce(loc_scalars, glob_scalars, 4, MPI_DOUBLE, MPI_MAX, comm);
    const double r_core_max          = glob_scalars[0];
    const double r_core_h_max        = glob_scalars[1];
    const double max_disp_over_h     = glob_scalars[2];
    const double max_rad_disp_over_h = glob_scalars[3];

    /* Displacement gate:
     *  - General 3D motion (max_disp_over_h <= 4.0): use K_geo moving-mesh segments.
     *  - Pure orbital rotation (max_disp_over_h > 4.0 && max_rad_disp_over_h <= 4.0):
     *    solve on the Eulerian co-spatial mesh (K_geo = 1) and rotate Rad_Flux from r_hat_0 -> r_hat_end.
     *  - True radial collapse/explosion (max_rad_disp_over_h > 4.0): fail-closed veto! */
    const bool use_eulerian_rot_mesh = (max_disp_over_h > 4.0 && max_rad_disp_over_h <= 4.0);
    if(max_disp_over_h > 4.0 && !use_eulerian_rot_mesh) {
        if(rank == 0 && g_rt_ctx.stat_cap_vetoes < 6) {
            printf("ML_OP_RT VETO reason=radial_disp max_disp_h=%.2f max_rad_disp_h=%.2f\n",
                   max_disp_over_h, max_rad_disp_over_h);
            fflush(stdout);
        }
        g_rt_ctx.stat_cap_vetoes++;
        return false;
    }

    /* Sync Mode A only: include EVERY exterior gas cell overlapping any core cell's symmetric kernel
     * support (r_j <= max(r_i + h_i) OR r_j - h_j <= max(r_i)) so compact-CSR gradients see complete
     * native neighborhoods and ghost returns conserve across the cut. In Mode B, exterior gas advances
     * natively on its own steps and exchanges across the cut via ml_boundary::Ledger (closed interior). */
    if(!is_modeb) {
        for(int i = 0; i < N_gas; i++) {
            if(is_core_local[(size_t)i] || P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
            double dx = (double)P[i].Pos[0] - x_cut[0];
            double dy = (double)P[i].Pos[1] - x_cut[1];
            double dz = (double)P[i].Pos[2] - x_cut[2];
            rt_wrap_delta(dx, dy, dz);
            const double r = sqrt(dx*dx + dy*dy + dz*dz);
            if(r <= r_core_h_max || (r - (double)P[i].KernelRadius) <= r_core_max) {
                ext_ghost_local.push_back(i);
            }
        }
    }

    /* 2. Collect local interior RT sources & check straddling/accreted/drift fail-closed gates */
    int loc_veto_flag = 0;
    std::vector<MlRtSrcWire> loc_srcs;
    for(int s = 0; s < n_core_src_loc; s++) {
        const int i = core_src_idx[s];
        if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {continue;}
        if(P[i].Type == 0) {continue;}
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

        /* Veto straddling interior sources whose KernelRadius reaches past R_CUT */
        double dx = (double)P[i].Pos[0] - x_cut[0];
        double dy = (double)P[i].Pos[1] - x_cut[1];
        double dz = (double)P[i].Pos[2] - x_cut[2];
        rt_wrap_delta(dx, dy, dz);
        const double r_s = sqrt(dx*dx + dy*dy + dz*dz);
        if(r_s + (double)P[i].KernelRadius > r_cut) {loc_veto_flag = 1;}

#ifdef RT_REINJECT_ACCRETED_PHOTONS
        if(P[i].Type == 5 && P[i].Sink_accreted_photon_energy > 0.0) {loc_veto_flag = 1;}
#endif
#ifdef SINK_PARTICLES
        if(P[i].Type == 5 && P[i].Sink_Mass > 0.0 &&
           (dt_w * std::fabs((double)P[i].Sink_Mdot) / (double)P[i].Sink_Mass) > 0.05) {
            loc_veto_flag = 1; /* Veto rapidly fluctuating AGN accretion luminosity */
        }
#endif
        MlRtSrcWire sw{};
        sw.id      = (uint64_t)P[i].ID;
        sw.child   = (uint64_t)P[i].ID_child_number;
        sw.gen     = (uint64_t)P[i].ID_generation;
        for(int d = 0; d < 3; d++) {sw.pos[d] = (double)P[i].Pos[d]; sw.vel[d] = (double)P[i].Vel[d];}
        sw.h       = (double)P[i].KernelRadius;
#ifdef RT_SOURCE_INJECTION
        sw.h_sum   = (double)P[i].KernelSum_Around_RT_Source;
#else
        sw.h_sum   = 1.0;
#endif
        sw.mass    = (double)P[i].Mass;
#if defined(RT_REPROCESS_INJECTED_PHOTONS) && defined(RT_CHEM_PHOTOION)
        sw.density = (P[i].Type > 0) ? (double)P[i].DensityAroundParticle : (double)CellP[i].Density;
#else
        sw.density = 0.0;
#endif
        sw.is_sink = (P[i].Type == 5) ? 1 : 0;
        sw.type    = P[i].Type;
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {sw.lum_rate[kf] = lum[kf];}
        loc_srcs.push_back(sw);
    }

    /* 3. Collective cap & veto check (hard fail-closed veto, zero silent truncation) */
    int loc_cnts[4]  = {n_core_gas_loc, (int)ext_ghost_local.size(), (int)loc_srcs.size(), loc_veto_flag};
    int glob_cnts[4] = {0, 0, 0, 0};
    MPI_Allreduce(loc_cnts, glob_cnts, 4, MPI_INT, MPI_SUM, comm);
    const int n_core_glob  = glob_cnts[0];
    const int n_ghost_glob = glob_cnts[1];
    const int n_src_glob   = glob_cnts[2];
    if(n_core_glob <= 0) {return false;}
    if(n_core_glob > ML_RT_MAX_CORE_GAS || n_ghost_glob > ML_RT_MAX_GHOST_GAS || n_src_glob > ML_RT_MAX_SOURCES) {
        g_rt_ctx.stat_cap_vetoes++;
        return false;
    }
    if(glob_cnts[3] != 0) {return false;}

    /* 4. Collective MPI_Allgatherv of compact gas & source wires (deterministic global ID order!) */
    auto gather_wires = [&](const auto &loc_vec, auto &glob_vec) {
        using T = typename std::decay<decltype(loc_vec)>::type::value_type;
        if(n_ranks == 1) {
            glob_vec = loc_vec;
            return;
        }
        std::vector<int> rcnts((size_t)n_ranks, 0), rdispls((size_t)n_ranks, 0);
        int my_bytes = (int)(loc_vec.size() * sizeof(T));
        MPI_Allgather(&my_bytes, 1, MPI_INT, rcnts.data(), 1, MPI_INT, comm);
        int tot_bytes = 0;
        for(int r = 0; r < n_ranks; r++) {rdispls[(size_t)r] = tot_bytes; tot_bytes += rcnts[(size_t)r];}
        glob_vec.resize((size_t)tot_bytes / sizeof(T));
        MPI_Allgatherv(loc_vec.empty() ? nullptr : loc_vec.data(), my_bytes, MPI_BYTE,
                       glob_vec.empty() ? nullptr : glob_vec.data(), rcnts.data(), rdispls.data(), MPI_BYTE, comm);
    };

    std::vector<MlRtGasWire> loc_core_wires((size_t)n_core_gas_loc);
    for(int g = 0; g < n_core_gas_loc; g++) {
        const int i = core_gas_idx[g];
        MlRtGasWire &w = loc_core_wires[(size_t)g];
        w.id = (uint64_t)P[i].ID; w.child = (uint64_t)P[i].ID_child_number; w.gen = (uint64_t)P[i].ID_generation;
        w.owner_rank = rank; w.local_slot = g; w.is_ghost = 0;
        w.p_row = P[i]; w.c_row = CellP[i];
        for(int d = 0; d < 3; d++) {
            w.pos_end[d] = core_pos_end ? core_pos_end[g * 3 + d] : (double)P[i].Pos[d];
            w.vel_end[d] = core_vel_end ? core_vel_end[g * 3 + d] : (double)P[i].Vel[d];
        }
        w.u_hydro_end = core_u_hydro_end ? core_u_hydro_end[g] : (double)CellP[i].InternalEnergy;
    }
    std::vector<MlRtGasWire> loc_ghost_wires(ext_ghost_local.size());
    for(size_t k = 0; k < ext_ghost_local.size(); k++) {
        const int i = ext_ghost_local[k];
        MlRtGasWire &w = loc_ghost_wires[k];
        w.id = (uint64_t)P[i].ID; w.child = (uint64_t)P[i].ID_child_number; w.gen = (uint64_t)P[i].ID_generation;
        w.owner_rank = rank; w.local_slot = (int)k; w.is_ghost = 1;
        w.p_row = P[i]; w.c_row = CellP[i];
        for(int d = 0; d < 3; d++) {w.pos_end[d] = (double)P[i].Pos[d]; w.vel_end[d] = (double)P[i].Vel[d];}
        w.u_hydro_end = (double)CellP[i].InternalEnergy;
    }

    std::vector<MlRtGasWire> glob_core, glob_ghost;
    std::vector<MlRtSrcWire> glob_srcs;
    gather_wires(loc_core_wires, glob_core);
    gather_wires(loc_ghost_wires, glob_ghost);
    gather_wires(loc_srcs, glob_srcs);

    auto wire_lt = [](const auto &a, const auto &b) {
        if(a.id != b.id) {return a.id < b.id;}
        if(a.child != b.child) {return a.child < b.child;}
        return a.gen < b.gen;
    };
    std::sort(glob_core.begin(), glob_core.end(), wire_lt);
    std::sort(glob_ghost.begin(), glob_ghost.end(), wire_lt);
    std::sort(glob_srcs.begin(), glob_srcs.end(), wire_lt);

    const int n_tot = n_core_glob + n_ghost_glob;
    if(!rt_ensure_scratch_cap(n_tot)) {return false;}
    struct particle_data *P_sub = g_rt_ctx.P_sub;
    struct gas_cell_data *C_sub = g_rt_ctx.C_sub;

    std::vector<double> u_open((size_t)n_core_glob, 0.0);
    std::vector<double> du_hydro_rate((size_t)n_core_glob, 0.0);
    std::vector<double> e_open((size_t)n_core_glob * (size_t)N_RT_FREQ_BINS, 0.0);
    std::vector<uint8_t> is_bndry_ring((size_t)n_core_glob, 0u);
    for(int i = 0; i < n_core_glob; i++) {
        P_sub[i] = glob_core[(size_t)i].p_row;
        C_sub[i] = glob_core[(size_t)i].c_row;
        u_open[(size_t)i] = (double)C_sub[i].InternalEnergy;
        const double d_uh = glob_core[(size_t)i].u_hydro_end - u_open[(size_t)i];
        du_hydro_rate[(size_t)i] = (std::isfinite(d_uh) && dt_w > 1.0e-30) ? (d_uh / dt_w) : 0.0;
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
            C_sub[i].Rad_E_gamma_Pred[kf] = C_sub[i].Rad_E_gamma[kf];
            C_sub[i].Dt_Rad_E_gamma[kf]   = 0;
#ifdef RT_EVOLVE_FLUX
            C_sub[i].Rad_Flux_Pred[kf] = C_sub[i].Rad_Flux[kf];
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
            C_sub[i].Dt_Rad_Flux[kf]   = {};
#endif
#endif
            e_open[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf] = (double)C_sub[i].Rad_E_gamma[kf];
        }
        double dx = (double)P_sub[i].Pos[0] - x_cut[0];
        double dy = (double)P_sub[i].Pos[1] - x_cut[1];
        double dz = (double)P_sub[i].Pos[2] - x_cut[2];
        rt_wrap_delta(dx, dy, dz);
        if(sqrt(dx*dx + dy*dy + dz*dz) + (double)P_sub[i].KernelRadius >= r_cut) {is_bndry_ring[(size_t)i] = 1u;}
    }
    for(int k = 0; k < n_ghost_glob; k++) {
        P_sub[n_core_glob + k] = glob_ghost[(size_t)k].p_row;
        C_sub[n_core_glob + k] = glob_ghost[(size_t)k].c_row;
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
            C_sub[n_core_glob + k].Rad_E_gamma_Pred[kf] = C_sub[n_core_glob + k].Rad_E_gamma[kf];
#ifdef RT_EVOLVE_FLUX
            C_sub[n_core_glob + k].Rad_Flux_Pred[kf] = C_sub[n_core_glob + k].Rad_Flux[kf];
#endif
        }
    }

    /* 5. Geometry segments (K_geo <= 8 for general 3D motion; K_geo = 1 for co-spatial Eulerian rotation) */
    const int K_geo = (!use_eulerian_rot_mesh && max_disp_over_h > 0.5)
                    ? std::max(1, std::min(ML_RT_MAX_GEO_SEGS, (int)std::ceil(max_disp_over_h / 0.5)))
                    : 1;
    const double dt_seg = dt_w / (double)K_geo;

    double lum_tot_now = 0.0;
    for(const auto &s : glob_srcs) {
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {lum_tot_now += s.lum_rate[kf];}
    }

    /* Determine solver branch:
     *   mode == 2 -> C2a (exact per-cell-level compact-graph M1)
     *   mode == 3 -> C2b (cold-start Schur-complement Picard-PCG + flux-form commit)
     *   mode == 1 -> Neural M1: Window 0 teacher (C2a) -> Window 1 cross-val (C2a + val check)
     *                           -> Windows w >= 2 neural warm-start Picard-PCG with live accuracy guard */
    const bool lum_drifted = (g_rt_ctx.published &&
                              std::fabs(lum_tot_now - g_rt_ctx.norm.train_lum_tot) >
                              2.0 * std::max(g_rt_ctx.norm.train_lum_tot, 1.0e-30));
    if(lum_drifted) {
        g_rt_ctx.published = 0;
        g_rt_ctx.validated_xwin = 0;
    }

    const bool want_neural_deploy = (mode == 1 && g_rt_ctx.published && g_rt_ctx.validated_xwin);
    const bool want_picard_pcg    = (mode == 3) || want_neural_deploy;
    const bool track_ghost        = (!is_modeb && n_ghost_glob > 0);

    std::vector<double> ghost_dE((size_t)std::max(1, n_ghost_glob) * (size_t)N_RT_FREQ_BINS, 0.0);
    std::vector<double> dv_rad((size_t)n_core_glob * 3u, 0.0);
    double floor_added[N_RT_FREQ_BINS] = {0.0};

    /* For Window 0 training or Window 1 cross-window validation, snapshot opening state before C2a */
    std::vector<double> teach_X, teach_Y;
    const bool collect_teacher = (mode == 1 && (!g_rt_ctx.published || !g_rt_ctx.validated_xwin));

    MlRtCsrGraph graph{};
    int total_substeps = 0;
    int total_picard   = 0;
    double max_rel_res = 0.0;
    bool used_neural   = false;
    bool solver_ok     = true;

    /* Helper to precompute per-cell source energy deposition rate [n_core * N_RT_FREQ_BINS] */
    auto compute_cell_src_rates = [&](std::vector<double> &src_rate_out) {
        src_rate_out.assign((size_t)n_core_glob * (size_t)N_RT_FREQ_BINS, 0.0);
        for(const auto &s : glob_srcs) {
            if(!(s.h_sum > 0.0) || !(s.h > 0.0)) {continue;}
            const double hinv = 1.0 / s.h;
            for(int j = 0; j < n_core_glob; j++) {
                double dx = s.pos[0] - (double)P_sub[j].Pos[0];
                double dy = s.pos[1] - (double)P_sub[j].Pos[1];
                double dz = s.pos[2] - (double)P_sub[j].Pos[2];
                rt_wrap_delta(dx, dy, dz);
                const double r2 = dx*dx + dy*dy + dz*dz;
                if(r2 >= s.h * s.h) {continue;}
                double wk = 0.0;
#ifdef RT_SINK_ANGLEWEIGHT_PHOTON_INJECTION
                if(s.is_sink && All.TimeStep > 0) {
                    wk = sink_fb_angleweight_localcoupling_gpu(P_sub[j], C_sub[j], 0.0, sqrt(r2), s.h) / s.h_sum;
                } else {
                    wk = (1.0 - r2 * hinv * hinv) / s.h_sum;
                }
#else
                wk = (1.0 - r2 * hinv * hinv) / s.h_sum;
#endif
                if(wk > 0.0) {
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        src_rate_out[(size_t)j * (size_t)N_RT_FREQ_BINS + (size_t)kf] += wk * s.lum_rate[kf];
                    }
                }
            }
        }
    };

    for(int seg = 0; seg < K_geo && solver_ok; seg++) {
        if(seg > 0) {
            const double frac = (double)seg / (double)K_geo;
            for(int i = 0; i < n_core_glob; i++) {
                for(int d = 0; d < 3; d++) {
                    double dp_d = glob_core[(size_t)i].pos_end[d] - (double)glob_core[(size_t)i].p_row.Pos[d];
#ifdef BOX_PERIODIC
                    const double bs = (d == 0) ? boxSize_X : ((d == 1) ? boxSize_Y : boxSize_Z);
                    if(dp_d >  0.5 * bs) {dp_d -= bs;}
                    if(dp_d < -0.5 * bs) {dp_d += bs;}
#endif
                    P_sub[i].Pos[d] = (MyDouble)((double)glob_core[(size_t)i].p_row.Pos[d] + frac * dp_d);
                    P_sub[i].Vel[d] = (MyFloat)((double)glob_core[(size_t)i].p_row.Vel[d] +
                                                frac * (glob_core[(size_t)i].vel_end[d] - (double)glob_core[(size_t)i].p_row.Vel[d]));
                    C_sub[i].VelPred[d] = P_sub[i].Vel[d];
                }
            }
        }
        rt_build_csr_graph(P_sub, n_core_glob, n_tot, graph);
        if(seg > 0) {
            rt_recompute_compact_density_nvt(P_sub, C_sub, graph);
        }
        /* Always refresh source kernel normalizations on EVERY segment (incl. seg==0) so promoted
         * moving/orbiting stars whose native density() was suppressed never use stale h_sum! */
        rt_recompute_source_kernel_sums(P_sub, C_sub, n_core_glob, glob_srcs);

        std::vector<double> src_rates;
        compute_cell_src_rates(src_rates);

        if(want_picard_pcg) {
            /* Precompute band-independent CSR MFM face geometry ONCE for this segment */
            MlRtCsrEdgeGeom edge_geom{};
            rt_precompute_csr_edge_geom(P_sub, C_sub, graph, edge_geom);

            /* Backup segment opening state in case live accuracy guard triggers clean fallback to C2a! */
            std::vector<struct particle_data> P_bak((size_t)n_core_glob);
            std::vector<struct gas_cell_data> C_bak((size_t)n_core_glob);
            std::memcpy(P_bak.data(), P_sub, (size_t)n_core_glob * sizeof(struct particle_data));
            std::memcpy(C_bak.data(), C_sub, (size_t)n_core_glob * sizeof(struct gas_cell_data));
            std::vector<double> ghost_bak = ghost_dE;

            /* Acquire Engine 1 pinned lease if neural warm-start requested */
            std::vector<double> nn_par_buf;
            const double *nn_par = nullptr;
            if(want_neural_deploy && g_rt_ctx.op_id >= 0) {
                MlModelIdentity id_rt{};
                MlModelLease l_rt{};
                if(ml_engine_get_published_identity(g_rt_ctx.op_id, 0, id_rt) &&
                   ml_engine_acquire_lease_pinned_raw(g_rt_ctx.op_id, 0, nullptr, id_rt, l_rt, true)) {
                    nn_par_buf.assign(l_rt.arch.n_params, 0.0);
                    if(ml_engine_copy_leased_params_host(l_rt, nn_par_buf.data(), l_rt.arch.n_params)) {
                        nn_par = nn_par_buf.data();
                        used_neural = true;
                    }
                    (void)ml_engine_release_lease_raw(l_rt, nullptr);
                }
            }

            /* Classify optically thin active-front bands vs stiff/diffusive bands */
            bool all_bands_ok = true;
            double max_c_dt_h = 0.0;
            for(int i = 0; i < n_core_glob; i++) {
                const double hi = std::max(1.0e-30, (double)P_sub[i].Get_Particle_Size() * All.cf_atime);
                const double ratio = C_LIGHT_CODE_REDUCED * dt_seg / hi;
                if(ratio > max_c_dt_h) {max_c_dt_h = ratio;}
            }
            /* Match K_macro across C2b, Neural M1, and teacher collection so neural warm-start
             * accelerates PCG at the exact trained macro-step dt_m while resolving advancing HII fronts! */
            const int K_macro = (max_c_dt_h > 3.0) ? 4 : 2;
            const double dt_m = dt_seg / (double)K_macro;
            std::vector<uint8_t> all_act((size_t)n_core_glob, 1u);
            std::vector<double>  all_dt((size_t)n_core_glob, dt_m);
#ifdef COOLING
            std::vector<double>  v_pre_cool((size_t)n_core_glob * 3u, 0.0);
#endif

            for(int km = 0; km < K_macro && all_bands_ok; km++) {
                /* Exact native run.cc:1050->1080->1113->1222 operator order:
                 *   gradients -> implicit transport -> driftkick -> rt_source_injection -> cooling/photoionization!
                 * Transport existing photons, run absorption/IR driftkick, then inject fresh source photons right
                 * before cooling/photoionization + Rad_Kappa refresh (matching native run.cc line 1113 -> 1222). */
                rt_refresh_compact_gradients(P_sub, C_sub, graph);

                /* Solve non-IR bands first, IR band last (native band ordering) */
                std::vector<int> band_order;
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
#ifdef RT_INFRARED
                    if(kf == RT_FREQ_BIN_INFRARED) {continue;}
#endif
                    band_order.push_back(kf);
                }
#ifdef RT_INFRARED
                band_order.push_back(RT_FREQ_BIN_INFRARED);
#endif

                for(int kf : band_order) {
                    /* Skip empty bands before neural feature extraction */
                    double eb_chk = 0.0;
                    for(int i = 0; i < n_core_glob; i++) {
                        eb_chk += std::max(0.0, (double)C_sub[i].Rad_E_gamma[kf])
                                + dt_m * std::max(0.0, src_rates[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf]);
                    }
                    if(!(eb_chk > 1.0e-25)) {
                        for(int i = 0; i < n_core_glob; i++) {
                            C_sub[i].Dt_Rad_E_gamma[kf] = 0;
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                            C_sub[i].Dt_Rad_Flux[kf] = {};
#endif
                        }
                        continue;
                    }
                    /* Build neural warm-start vector in parallel using O(N) precomputed per-cell log_u & tau */
                    std::vector<double> warm_u;
                    if(nn_par) {
                        const int n_t = graph.n_tot;
                        std::vector<double> cell_lu((size_t)n_t, 0.0), cell_tau((size_t)n_t, 0.0);
                        rt_host_par_for(n_t, [&](int j) {
                            const double Vj = std::max(1.0e-30, (double)P_sub[j].Mass / std::max(1.0e-30, (double)C_sub[j].Density));
                            const double hj = std::max(1.0e-30, (double)P_sub[j].Get_Particle_Size() * All.cf_atime);
                            const double rj = std::max(1.0e-30, (double)C_sub[j].Density * All.cf_a3inv);
                            cell_lu[(size_t)j]  = log(std::max(1.0e-30, (double)C_sub[j].Rad_E_gamma[kf]) / Vj + 1.0e-30);
                            cell_tau[(size_t)j] = hj * std::max(0.0, (double)C_sub[j].Rad_Kappa[kf]) * rj;
                        });
                        warm_u.resize((size_t)n_core_glob, 0.0);
                        rt_host_par_for(n_core_glob, [&](int i) {
                            const double V_i = std::max(1.0e-30, (double)P_sub[i].Mass / std::max(1.0e-30, (double)C_sub[i].Density));
                            const double h_i = std::max(1.0e-30, (double)P_sub[i].Get_Particle_Size() * All.cf_atime);
                            const double rho_i = std::max(1.0e-30, (double)C_sub[i].Density * All.cf_a3inv);
                            const double e_i = std::max(1.0e-30, (double)C_sub[i].Rad_E_gamma[kf]);
                            const double u_i = e_i / V_i;
                            const double lu_i = cell_lu[(size_t)i];
                            const double tau_i = cell_tau[(size_t)i];
                            double sum_lu = 0.0, max_lu = lu_i, sum_tau = 0.0;
                            int cnt = 0;
                            for(int p = graph.row_ptr[(size_t)i]; p < graph.row_ptr[(size_t)(i + 1)]; p++) {
                                const int j = graph.col_idx[(size_t)p];
                                const double luj = cell_lu[(size_t)j];
                                sum_lu += luj;
                                if(luj > max_lu) {max_lu = luj;}
                                sum_tau += cell_tau[(size_t)j];
                                cnt++;
                            }
                            double f_red = 0.0;
#ifdef RT_EVOLVE_FLUX
                            f_red = std::min(1.0, sqrt((double)C_sub[i].Rad_Flux[kf].norm_sq()) / (C_LIGHT_CODE_REDUCED * e_i + 1.0e-30));
#endif
                            const double src_r = (src_rates[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf] * dt_m) / (e_i + 1.0e-30);
                            const double u_fl  = std::max(1.0e-30, (double)All.MinEgySpec);
                            double xf[ML_RT_NN_IN] = {
                                lu_i,
                                (cnt > 0) ? (sum_lu / (double)cnt) : lu_i,
                                max_lu,
                                log(1.0 + tau_i),
                                log(1.0 + ((cnt > 0) ? (sum_tau / (double)cnt) : tau_i)),
                                log(std::max(1.0e-12, C_LIGHT_CODE_REDUCED * dt_m / h_i)),
                                f_red,
                                log(1.0 + std::max(0.0, src_r)),
                                log(rho_i + 1.0e-30),
                                log((std::max((double)C_sub[i].InternalEnergy, u_fl) - u_fl + 1.0e-3 * u_fl) / u_fl),
                                (N_RT_FREQ_BINS > 1) ? ((double)kf / (double)(N_RT_FREQ_BINS - 1)) : 0.0,
#ifdef RT_INFRARED
                                (kf == RT_FREQ_BIN_INFRARED) ? 1.0 : 0.0
#else
                                0.0
#endif
                            };
                            double xn[ML_RT_NN_IN], yo[ML_RT_NN_OUT];
                            for(int f = 0; f < ML_RT_NN_IN; f++) {
                                xn[f] = std::max(-4.0, std::min(4.0, (xf[f] - g_rt_ctx.norm.mid[f]) / g_rt_ctx.norm.half[f]));
                            }
                            rt_mlp_eval_dev(nn_par, xn, yo);
                            const double dlog_u = std::max(-4.0, std::min(4.0, yo[0] * g_rt_ctx.norm.y_scale[0]));
                            double wu = (u_i * All.cf_a3inv) * exp(dlog_u);
                            if(!(src_r > 0.0)) {
                                const double u_ngb_cap = exp(max_lu) * All.cf_a3inv;
                                if(wu > u_ngb_cap) {wu = u_ngb_cap;}
                            }
                            warm_u[(size_t)i] = wu;
                        });
                    }

                    /* Always include local source emissivity rate in the implicit Schur-PCG RHS
                     * (sources are coupled via Rad_Je inside rt_update_driftkick() below, never pre-added
                     * to Rad_E_gamma before PCG -> zero double-count and exact coupled transport + source!). */
                    std::vector<double> band_src((size_t)n_core_glob, 0.0);
                    for(int i = 0; i < n_core_glob; i++) {
                        band_src[(size_t)i] = src_rates[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf];
                    }
                    int pic_u = 0;
                    double r_res = 1.0;
                    const int max_p = nn_par ? 4 : ML_RT_PICARD_MAX_IT;
                    const bool ok_b = rt_schur_picard_pcg_band(
                        kf, P_sub, C_sub, graph, edge_geom, band_src, warm_u, dt_m,
                        track_ghost, ghost_dE, max_p, pic_u, r_res);
                    total_picard += pic_u;
                    if(r_res > max_rel_res) {max_rel_res = r_res;}
                    if(!ok_b) {all_bands_ok = false; break;}
                }

                if(all_bands_ok) {
                    /* Exact exponential-integrator source + absorption kick -> cooling/photoionization + kappa:
                     *   1) Convert discrete source deposits into Rad_Je (+ Dt_Rad_Flux)
                     *   2) Native rt_update_driftkick (analytical slabfac(a*dt_m), IR re-emission, flux damping)
                     *   3) ml_cooling_step_scratch_cells + rt_kappa refresh! */
                    std::vector<double> je_saved;
                    rt_inject_sources_to_je_rates(P_sub, C_sub, n_core_glob, glob_srcs, dt_m, all_act, all_dt,
                                                  je_saved, dv_rad.data());
                    rt_apply_compact_kick_and_refresh(P_sub, C_sub, n_core_glob, all_act, all_dt,
                                                      /*refresh_all_kappas=*/false, dv_rad.data(), floor_added);
                    rt_restore_je_rates(C_sub, n_core_glob, je_saved);
                    for(int i = 0; i < n_core_glob; i++) {
                        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                            C_sub[i].Rad_E_gamma_Pred[kf] = C_sub[i].Rad_E_gamma[kf];
#ifdef RT_EVOLVE_FLUX
                            C_sub[i].Rad_Flux_Pred[kf]    = C_sub[i].Rad_Flux[kf];
#endif
                        }
                    }
#if defined(RT_CHEM_PHOTOION) && (!defined(COOLING) || (defined(COOL_GRACKLE) && !(COOL_GRACKLE_CHEMISTRY > 0)))
                    if(!ml_rt_chem_step_scratch_cells(n_core_glob, P_sub, C_sub, all_dt.data())) {
                        all_bands_ok = false; break;
                    }
#endif
#ifdef COOLING
                    for(int i = 0; i < n_core_glob; i++) {
                        for(int d = 0; d < 3; d++) {v_pre_cool[(size_t)i * 3u + (size_t)d] = (double)P_sub[i].Vel[d];}
                        C_sub[i].DtInternalEnergy = (MyFloat)du_hydro_rate[(size_t)i];
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                        C_sub[i].GravWorkTerm = {};
#endif
#ifndef COOLING_OPERATOR_SPLIT
                        C_sub[i].CoolingIsOperatorSplitThisTimestep = 0;
#endif
                    }
                    if(!ml_cooling_step_scratch_cells(n_core_glob, P_sub, C_sub, all_dt.data())) {
                        all_bands_ok = false; break;
                    }
                    for(int i = 0; i < n_core_glob; i++) {
                        for(int d = 0; d < 3; d++) {
                            dv_rad[(size_t)i * 3u + (size_t)d] += (double)P_sub[i].Vel[d] - v_pre_cool[(size_t)i * 3u + (size_t)d];
                        }
                        C_sub[i].DtInternalEnergy = 0;
                        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                            C_sub[i].Rad_Kappa[kf] = (MyFloat)rt_kappa(i, kf, P_sub, C_sub);
                        }
                    }
#else
                    /* Adiabatic RT-only build (!COOLING): explicitly advance hydro PdV/shock work */
                    for(int i = 0; i < n_core_glob; i++) {
                        const double u_next = std::max((double)All.MinEgySpec,
                                                       (double)C_sub[i].InternalEnergy + du_hydro_rate[(size_t)i] * dt_m);
                        C_sub[i].InternalEnergy     = (MyFloat)u_next;
                        C_sub[i].InternalEnergyPred = (MyFloat)u_next;
                        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                            C_sub[i].Rad_Kappa[kf] = (MyFloat)rt_kappa(i, kf, P_sub, C_sub);
                        }
                    }
#endif
                }
            }

            /* Collective accuracy guard: check residual + floor budget across ALL ranks */
            double max_fl_frac = 0.0;
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                double e_tot_b = 0.0;
                for(int i = 0; i < n_core_glob; i++) {e_tot_b += (double)C_sub[i].Rad_E_gamma[kf];}
                const double denom = std::max(1.0e-30, e_tot_b + lum_tot_now * dt_w);
                max_fl_frac = std::max(max_fl_frac, floor_added[kf] / denom);
            }
            int loc_guard_ok = (all_bands_ok && max_rel_res <= 0.05 && max_fl_frac <= ML_RT_FLOOR_MAX_FRAC) ? 1 : 0;
            int glob_guard_ok = 0;
            MPI_Allreduce(&loc_guard_ok, &glob_guard_ok, 1, MPI_INT, MPI_LAND, comm);
            if(!glob_guard_ok) {
                g_rt_ctx.stat_guard_fallbacks++;
                if(mode == 3) {
                    /* Cold-start implicit classical control (mode 3): fail closed rather than silently
                     * falling back to mode 2 so mode 3 benchmarks remain uncontaminated! */
                    solver_ok = false;
                } else {
                    /* Neural warm-start (mode 1): invalidate stale weights and fall back to conservative sub-stepper */
                    if(used_neural) {g_rt_ctx.published = 0; g_rt_ctx.validated_xwin = 0;}
                    used_neural = false;
                    std::memcpy(P_sub, P_bak.data(), (size_t)n_core_glob * sizeof(struct particle_data));
                    std::memcpy(C_sub, C_bak.data(), (size_t)n_core_glob * sizeof(struct gas_cell_data));
                    ghost_dE = ghost_bak;
                    const int ns = rt_run_c2a_segment(P_sub, C_sub, graph, glob_srcs, du_hydro_rate, dt_seg,
                                                      track_ghost, ghost_dE, dv_rad.data(), floor_added);
                    if(ns < 0) {solver_ok = false;} else {total_substeps += ns;}
                }
            }
        } else {
            /* C2a exact native per-cell-level sub-stepper (also Window 0 teacher & Window 1 cross-validator!).
             * When collect_teacher is active, advance K_macro_t sequential sub-segments of exact duration
             * dt_m_teach = dt_seg / K_macro_t so BOTH features and labels (dlog_u) span the EXACT same
             * single macro-step dt_m used during neural warm-start deployment! */
            if(collect_teacher) {
                double max_c_dt_h_t = 0.0;
                for(int i = 0; i < n_core_glob; i++) {
                    const double hi = std::max(1.0e-30, (double)P_sub[i].Get_Particle_Size() * All.cf_atime);
                    const double ratio = C_LIGHT_CODE_REDUCED * dt_seg / hi;
                    if(ratio > max_c_dt_h_t) {max_c_dt_h_t = ratio;}
                }
                const int K_macro_t = (max_c_dt_h_t > 3.0) ? 4 : 2;
                const double dt_m_teach = dt_seg / (double)K_macro_t;
                std::vector<double> seg_X_pre((size_t)n_core_glob * (size_t)N_RT_FREQ_BINS * (size_t)ML_RT_NN_IN);
                std::vector<double> seg_u0((size_t)n_core_glob * (size_t)N_RT_FREQ_BINS);
                for(int km = 0; km < K_macro_t && solver_ok; km++) {
                    for(int i = 0; i < n_core_glob; i++) {
                        const double V_i = std::max(1.0e-30, (double)P_sub[i].Mass / std::max(1.0e-30, (double)C_sub[i].Density)) / All.cf_a3inv;
                        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                            const size_t row = (size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf;
                            rt_extract_nn_features(i, kf, P_sub, C_sub, graph, src_rates, dt_m_teach,
                                                   &seg_X_pre[row * (size_t)ML_RT_NN_IN]);
                            seg_u0[row] = std::max(1.0e-30, (double)C_sub[i].Rad_E_gamma[kf]) / V_i;
                        }
                    }
                    const int ns = rt_run_c2a_segment(P_sub, C_sub, graph, glob_srcs, du_hydro_rate, dt_m_teach,
                                                      track_ghost, ghost_dE, dv_rad.data(), floor_added);
                    if(ns < 0) {
                        solver_ok = false;
                        break;
                    }
                    total_substeps += ns;
                    double band_e_tot[N_RT_FREQ_BINS] = {0.0};
                    double all_e_tot = 0.0;
                    for(int i = 0; i < n_core_glob; i++) {
                        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                            const double e1 = std::max(0.0, (double)C_sub[i].Rad_E_gamma[kf]);
                            band_e_tot[kf] += e1;
                            all_e_tot += e1;
                        }
                    }
                    for(int i = 0; i < n_core_glob; i++) {
                        const double V_i = std::max(1.0e-30, (double)P_sub[i].Mass / std::max(1.0e-30, (double)C_sub[i].Density)) / All.cf_a3inv;
                        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                            if(band_e_tot[kf] < 1.0e-5 * std::max(all_e_tot, 1.0e-20)) {continue;}
                            const size_t row = (size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf;
                            const double u1 = std::max(1.0e-30, (double)C_sub[i].Rad_E_gamma[kf]) / V_i;
                            const double u0 = seg_u0[row];
                            if(u0 <= 1.0e-12 || u1 <= 1.0e-12) {continue;}
                            const double dlog_u = std::max(-10.0, std::min(10.0, log((u1 + 1.0e-30) / (u0 + 1.0e-30))));
                            if(std::fabs(dlog_u) > 6.0) {continue;}
                            for(int f = 0; f < ML_RT_NN_IN; f++) {
                                teach_X.push_back(seg_X_pre[row * (size_t)ML_RT_NN_IN + (size_t)f]);
                            }
                            teach_Y.push_back(dlog_u);
                            teach_Y.push_back(0.0);
                        }
                    }
                }
            } else {
                const int ns = rt_run_c2a_segment(P_sub, C_sub, graph, glob_srcs, du_hydro_rate, dt_seg,
                                                  track_ghost, ghost_dE, dv_rad.data(), floor_added);
                if(ns < 0) {solver_ok = false;} else {total_substeps += ns;}
            }
        }
    }

    int loc_ok = solver_ok ? 1 : 0, glob_ok = 0;
    MPI_Allreduce(&loc_ok, &glob_ok, 1, MPI_INT, MPI_LAND, comm);
    if(!glob_ok) {return false;}

    /* 6. Mode B boundary-ring cut-flux consistency gate (5% boundary energy shift gate) */
    double bndry_rel_max = 0.0;
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
        double e0_ring = 0.0, e1_ring = 0.0;
        for(int i = 0; i < n_core_glob; i++) {
            if(!is_bndry_ring[(size_t)i]) {continue;}
            e0_ring += e_open[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf];
            e1_ring += (double)C_sub[i].Rad_E_gamma[kf];
        }
        const double denom = std::max(e0_ring, 1.0e-20);
        if(e0_ring > 1.0e-20 || e1_ring > 1.0e-20) {
            const double rel = std::fabs(e1_ring - e0_ring) / denom;
            if(rel > bndry_rel_max) {bndry_rel_max = rel;}
        }
    }
    res_out.boundary_rel_change = bndry_rel_max;
    if(is_modeb && bndry_rel_max > ML_RT_MODEB_CUT_TOL) {
        /* Mode B cut-flux frozen-interior drift > 5%: fail-closed veto! */
        return false;
    }

    /* 7. Window-0 Engine 1 training OR Window-1 independent cross-window validation */
    if(mode == 1 && !teach_X.empty()) {
        const int n_sam = (int)(teach_Y.size() / (size_t)ML_RT_NN_OUT);
        if(!g_rt_ctx.published) {
            (void)rt_train_neural_macro_op(comm, topo_epoch, teach_X, teach_Y, n_sam, lum_tot_now);
        } else if(!g_rt_ctx.validated_xwin) {
            MlModelIdentity id_xv{};
            MlModelLease l_xv{};
            int xval_ok_loc = 0;
            if(ml_engine_get_published_identity(g_rt_ctx.op_id, 0, id_xv) &&
               ml_engine_acquire_lease_pinned_raw(g_rt_ctx.op_id, 0, nullptr, id_xv, l_xv, true)) {
                std::vector<double> cpar(l_xv.arch.n_params, 0.0);
                if(ml_engine_copy_leased_params_host(l_xv, cpar.data(), l_xv.arch.n_params)) {
                    double mse = 0.0;
                    for(int s = 0; s < n_sam; s++) {
                        double xn[ML_RT_NN_IN], yo[ML_RT_NN_OUT];
                        for(int f = 0; f < ML_RT_NN_IN; f++) {
                            xn[f] = std::max(-4.0, std::min(4.0, (teach_X[(size_t)s * (size_t)ML_RT_NN_IN + (size_t)f] - g_rt_ctx.norm.mid[f]) / g_rt_ctx.norm.half[f]));
                        }
                        rt_mlp_eval_dev(cpar.data(), xn, yo);
                        const double err = yo[0] * g_rt_ctx.norm.y_scale[0] - teach_Y[(size_t)s * (size_t)ML_RT_NN_OUT];
                        mse += err * err;
                    }
                    const double xrmse = sqrt(mse / std::max(1, n_sam));
                    g_rt_ctx.last_val_rmse = xrmse;
                    xval_ok_loc = (std::isfinite(xrmse) && xrmse < 0.45) ? 1 : 0;
                }
                (void)ml_engine_release_lease_raw(l_xv, nullptr);
            }
            int xval_ok_glob = 0;
            MPI_Allreduce(&xval_ok_loc, &xval_ok_glob, 1, MPI_INT, MPI_LAND, comm);
            if(xval_ok_glob) {
                g_rt_ctx.validated_xwin = 1;
            } else {
                (void)rt_train_neural_macro_op(comm, topo_epoch, teach_X, teach_Y, n_sam, lum_tot_now);
            }
        }
    }

    /* 8. Scatter owned core gas + Sync Mode A ghost return into local MlRtWindowResult */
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
    res_out.ne_new.assign((size_t)n_core_gas_loc, 0.0);
    res_out.hi_new.assign((size_t)n_core_gas_loc, 0.0);
    res_out.hii_new.assign((size_t)n_core_gas_loc, 0.0);
    res_out.dv_rad.assign((size_t)n_core_gas_loc * 3u, 0.0);

    for(int i = 0; i < n_core_glob; i++) {
        if(glob_core[(size_t)i].owner_rank != rank) {continue;}
        const int g_slot = glob_core[(size_t)i].local_slot;
        if(g_slot < 0 || g_slot >= n_core_gas_loc) {continue;}
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
            res_out.rad_e[(size_t)g_slot * (size_t)N_RT_FREQ_BINS + (size_t)kf]     = (double)C_sub[i].Rad_E_gamma[kf];
            res_out.rad_kappa[(size_t)g_slot * (size_t)N_RT_FREQ_BINS + (size_t)kf] = (double)C_sub[i].Rad_Kappa[kf];
#ifdef RT_EVOLVE_FLUX
            double fx = (double)C_sub[i].Rad_Flux[kf][0];
            double fy = (double)C_sub[i].Rad_Flux[kf][1];
            double fz = (double)C_sub[i].Rad_Flux[kf][2];
            if(use_eulerian_rot_mesh) {
                /* Rotate radial-azimuthal flux cleanly from opening angle phi_0 to closing angle phi_1 */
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
        res_out.t_dust[(size_t)g_slot]     = (double)C_sub[i].Dust_Temperature;
        res_out.t_rad[(size_t)g_slot]      = (double)C_sub[i].Radiation_Temperature;
#if defined(COOLING) && !defined(COOLING_OPERATOR_SPLIT)
        res_out.ir_pending[(size_t)g_slot] = (double)C_sub[i].InternalEnergy_FromIR_Pending;
#endif
#endif
#ifdef SINK_THERMALFEEDBACK
        res_out.sink_e_pend[(size_t)g_slot] = (double)C_sub[i].Injected_Sink_Energy;
#endif
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
        res_out.delay_hii[(size_t)g_slot]   = (double)C_sub[i].DelayTimeHII;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
        res_out.f_mol[(size_t)g_slot]       = (double)C_sub[i].MolecularMassFraction;
        res_out.f_mol_nh[(size_t)g_slot]    = (double)C_sub[i].MolecularMassFraction_perNeutralH;
#endif
        res_out.u_new[(size_t)g_slot]      = (double)C_sub[i].InternalEnergy;
        res_out.du_rt_cool[(size_t)g_slot] = (double)C_sub[i].InternalEnergy - u_open[(size_t)i];
#ifdef COOLING
        res_out.ne_new[(size_t)g_slot] = (double)C_sub[i].Ne;
        res_out.hi_new[(size_t)g_slot] = (double)C_sub[i].HI;
#endif
#ifdef RT_CHEM_PHOTOION
        res_out.hii_new[(size_t)g_slot] = (double)C_sub[i].HII;
#endif
        for(int d = 0; d < 3; d++) {res_out.dv_rad[(size_t)g_slot * 3u + (size_t)d] = dv_rad[(size_t)i * 3u + (size_t)d];}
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
        }
    }

    double max_fl = 0.0;
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {max_fl = std::max(max_fl, floor_added[kf]);}
    res_out.valid          = true;
    res_out.used_neural    = used_neural;
    res_out.substeps_taken = total_substeps;
    res_out.picard_iters   = total_picard;
    res_out.max_rel_res    = max_rel_res;
    res_out.max_floor_frac = max_fl;

    g_rt_ctx.windows_seen++;
    g_rt_ctx.stat_calls++;
    g_rt_ctx.stat_substeps += (uint64_t)total_substeps;
    g_rt_ctx.stat_eval_ms  += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_eval0).count();
    return true;
}

/* ============================================================================
 * Pre-Kick Feasibility Check & Strictly MPI-Free Commit Helpers
 * ============================================================================ */

bool ml_op_rt_check_crosscut_feasible(int n_bands,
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
    if(any_pos && !(m_gas_committed_glob > 1.0e-30 && std::isfinite(m_gas_committed_glob))) {
        return false;
    }
#else
    (void)n_bands; (void)rad_e_cross_band_glob; (void)m_gas_committed_glob; (void)e_rad_committed_glob;
#endif
    return true;
}

bool ml_op_rt_apply_window_commit(const int *p_idx, int ng,
                                  const MlRtWindowResult *rt_res,
                                  const double *rad_e_cross_band_glob,
                                  double m_gas_committed_glob,
                                  const double *e_rad_committed_glob)
{
    if(ng <= 0) {return true;}
    if(!p_idx) {return false;}

#if defined(RT_EVOLVE_ENERGY)
    const bool has_rt = (rt_res != nullptr && rt_res->valid && rt_res->n_local_gas == ng &&
                         rt_res->n_bands == N_RT_FREQ_BINS);
    const bool has_credit = (rad_e_cross_band_glob != nullptr);
    if(has_credit && !ml_op_rt_check_crosscut_feasible(N_RT_FREQ_BINS, rad_e_cross_band_glob,
                                                       m_gas_committed_glob, e_rad_committed_glob)) {
        return false;
    }

    bool any_pos = false;
    if(has_credit) {
        for(int b = 0; b < N_RT_FREQ_BINS; b++) {
            if(rad_e_cross_band_glob[b] > 0.0) {any_pos = true;}
        }
    }

    /* Pass 1 (fail-closed): validate finiteness & non-negativity across all cells/bands before mutation */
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

    /* Pass 2: atomically apply evolved interior RT state + cross-cut credits + Eddington refresh */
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
            if(has_rt) {
                CellP[i].Rad_Kappa[b] = (MyFloat)rt_res->rad_kappa[(size_t)g * (size_t)N_RT_FREQ_BINS + (size_t)b];
            }
#ifdef RT_EVOLVE_FLUX
            for(int d = 0; d < 3; d++) {
                if(has_rt) {
                    CellP[i].Rad_Flux[b][d] = (MyFloat)rt_res->rad_flux[((size_t)g * (size_t)N_RT_FREQ_BINS + (size_t)b) * 3u + (size_t)d];
                }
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
        if(has_rt && g < (int)rt_res->sink_e_pend.size()) {
            CellP[i].Injected_Sink_Energy = (MyFloat)rt_res->sink_e_pend[(size_t)g];
        }
#endif
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
        if(has_rt && g < (int)rt_res->delay_hii.size()) {
            CellP[i].DelayTimeHII = (MyFloat)rt_res->delay_hii[(size_t)g];
        }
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
#ifdef COOLING
            const double mu_old = std::max(1.0e-6, (double)CellP[i].MeanMolecularWeight);
            const double mu_new = 4.0 / (1.0 + 3.0 * HYDROGEN_MASSFRAC + 4.0 * HYDROGEN_MASSFRAC * std::max(0.0, ne_new));
            if(std::isfinite(mu_new) && mu_new > 0.0) {
                CellP[i].MeanMolecularWeight = (MyFloat)mu_new;
                CellP[i].Temperature         = (MyFloat)((double)CellP[i].Temperature * (mu_new / mu_old));
            }
#endif
        }
#endif
        rt_eddington_update_calculation(i, P, CellP);
    });

    /* Apply Sync Mode A conservative exterior 1-ring ghost photon exchange */
    if(has_rt && !rt_res->ext_ghost_idx.empty()) {
        const size_t n_ext = rt_res->ext_ghost_idx.size();
        for(size_t k = 0; k < n_ext; k++) {
            const int j = rt_res->ext_ghost_idx[k];
            if(j < 0 || j >= N_gas || P[j].Type != 0 || !(P[j].Mass > 0.0)) {continue;}
            for(int b = 0; b < N_RT_FREQ_BINS; b++) {
                const double e_new = std::max((double)MIN_REAL_NUMBER,
                                              (double)CellP[j].Rad_E_gamma[b] + rt_res->ext_ghost_dE[k * (size_t)N_RT_FREQ_BINS + (size_t)b]);
                CellP[j].Rad_E_gamma[b]      = (MyFloat)e_new;
                CellP[j].Rad_E_gamma_Pred[b] = (MyFloat)e_new;
            }
            rt_eddington_update_calculation(j, P, CellP);
        }
    }
#else
    (void)rt_res; (void)rad_e_cross_band_glob; (void)m_gas_committed_glob; (void)e_rad_committed_glob;
#endif
    return true;
}

bool ml_op_rt_eval_superstep_batch(const int *p_idx, int ng,
                                   const double *rad_e_cross_band_glob,
                                   double m_gas_committed_glob,
                                   const double *e_rad_committed_glob)
{
    return ml_op_rt_apply_window_commit(p_idx, ng, nullptr, rad_e_cross_band_glob,
                                        m_gas_committed_glob, e_rad_committed_glob);
}

/* ============================================================================
 * Standalone CPU/GPU Multi-Rank Unit Suite (ML_ENGINE_ENABLE_SELF_TESTS only)
 * ============================================================================ */
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool ml_op_rt_self_test_all(MPI_Comm comm)
{
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    bool all_ok = true;

    /* Test A: Antisymmetric Schur-complement flux-form exact conservation (|dE| < 1e-13) on a 3D irregular point cloud */
    {
        const int nc = 64;
        if(!rt_ensure_scratch_cap(nc)) {return false;}
        struct particle_data *Ps = g_rt_ctx.P_sub;
        struct gas_cell_data *Cs = g_rt_ctx.C_sub;
        std::memset(Ps, 0, (size_t)nc * sizeof(struct particle_data));
        std::memset(Cs, 0, (size_t)nc * sizeof(struct gas_cell_data));
        for(int i = 0; i < nc; i++) {
            const int ix = i % 4, iy = (i / 4) % 4, iz = i / 16;
            Ps[i].Type = 0;
            Ps[i].ID = (MyIDType)(1000 + i);
            Ps[i].Mass = 1.0e-4;
            Ps[i].Pos[0] = 0.01 * ((double)ix + 0.05 * ((i * 7) % 5));
            Ps[i].Pos[1] = 0.01 * ((double)iy + 0.05 * ((i * 11) % 5));
            Ps[i].Pos[2] = 0.01 * ((double)iz + 0.05 * ((i * 13) % 5));
            Ps[i].KernelRadius = 0.025;
            Ps[i].NumNgb = 32.0;
            Ps[i].DrkernNgbFactor = 1.0;
            Cs[i].Mass = Ps[i].Mass;
            Cs[i].Density = 100.0;
            Cs[i].InternalEnergy = 50.0;
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                Cs[i].Rad_E_gamma[kf] = (i == 0) ? 10.0 : 0.1;
                Cs[i].Rad_E_gamma_Pred[kf] = Cs[i].Rad_E_gamma[kf];
                Cs[i].Rad_Kappa[kf] = 5.0;
                Cs[i].ET[kf].set_isotropic(1.0 / 3.0);
            }
        }
        MlRtCsrGraph gr{};
        rt_build_csr_graph(Ps, nc, nc, gr);
        rt_recompute_compact_density_nvt(Ps, Cs, gr);
        MlRtCsrEdgeGeom eg{};
        rt_precompute_csr_edge_geom(Ps, Cs, gr, eg);
        std::vector<double> zero_src((size_t)nc, 0.0), empty_warm, dummy_g;
        int pic_u = 0;
        double r_res = 1.0;
        const double dt_test = 1.0e-5;
        const bool ok_s = rt_schur_picard_pcg_band(0, Ps, Cs, gr, eg, zero_src, empty_warm, dt_test,
                                                   false, dummy_g, 8, pic_u, r_res);
        double sum_dtE = 0.0, e_tot_test = 0.0;
        for(int i = 0; i < nc; i++) {
            sum_dtE    += (double)Cs[i].Dt_Rad_E_gamma[0];
            e_tot_test += (double)Cs[i].Rad_E_gamma[0];
        }
        const double rel_dE = std::fabs(sum_dtE * dt_test) / std::max(1.0e-30, e_tot_test);
        const bool cons_ok = ok_s && (rel_dE < 1.0e-14);
        if(!cons_ok) {all_ok = false;}
        if(rank == 0) {
            printf("ML_OP_RT_UNIT_CONSERVATION ok=%d pic=%d res=%.3e sum_dtE=%.3e rel_dE=%.3e\n",
                   cons_ok ? 1 : 0, pic_u, r_res, sum_dtE, rel_dE);
        }
    }

    /* Test B: Pre-kick negative cross-cut feasibility guard MUST reject overdraft */
    {
        double cc_bad[N_RT_FREQ_BINS] = {0.0};
        double e_av[N_RT_FREQ_BINS]   = {0.0};
        for(int b = 0; b < N_RT_FREQ_BINS; b++) {e_av[b] = 1.0;}
        cc_bad[0] = -1.5; /* overdraft > 1.0 -> MUST fail closed! */
        const bool reject_ok = !ml_op_rt_check_crosscut_feasible(N_RT_FREQ_BINS, cc_bad, 1.0, e_av);
        cc_bad[0] = -0.5; /* feasible -> MUST pass */
        const bool pass_ok   =  ml_op_rt_check_crosscut_feasible(N_RT_FREQ_BINS, cc_bad, 1.0, e_av);
        if(!(reject_ok && pass_ok)) {all_ok = false;}
        if(rank == 0) {
            printf("ML_OP_RT_UNIT_CROSSCUT_FEAS ok=%d\n", (reject_ok && pass_ok) ? 1 : 0);
        }
    }

    /* Test C: Corrupted warm-start + forced tight residual guard MUST fail and trigger fallback */
    {
        const int nc = 32;
        struct particle_data *Ps = g_rt_ctx.P_sub;
        struct gas_cell_data *Cs = g_rt_ctx.C_sub;
        MlRtCsrGraph gr{};
        rt_build_csr_graph(Ps, nc, nc, gr);
        MlRtCsrEdgeGeom eg{};
        rt_precompute_csr_edge_geom(Ps, Cs, gr, eg);
        std::vector<double> zero_src((size_t)nc, 0.0), corrupt_warm((size_t)nc, 1.0e18), dummy_g;
        int pic_u = 0;
        double r_res = 0.0;
        /* With 1 Picard iteration and corrupt 1e18 warm-start, pic_rel == 1.0 >> 1e-3 -> guard MUST fail! */
        const bool ok_corrupt = rt_schur_picard_pcg_band(0, Ps, Cs, gr, eg, zero_src, corrupt_warm, 1.0e-5,
                                                         false, dummy_g, 1, pic_u, r_res);
        const bool guard_caught = (!ok_corrupt && r_res > 0.05);
        if(!guard_caught) {all_ok = false;}
        if(rank == 0) {
            printf("ML_OP_RT_UNIT_GUARD_REJECT ok=%d r_res=%.3e\n", guard_caught ? 1 : 0, r_res);
        }
    }

    /* Test D: End-to-end rt_run_c2a_segment() multi-level conservation across a 4x stride interface
     * with exterior ghosts over ALL non-IR bands + negative control verifying unpaired one-sided gather fails! */
    {
        const int nc = 64, ng = 8, ntot = nc + ng;
        if(!rt_ensure_scratch_cap(ntot)) {return false;}
        struct particle_data *Ps = g_rt_ctx.P_sub;
        struct gas_cell_data *Cs = g_rt_ctx.C_sub;
        std::memset(Ps, 0, (size_t)ntot * sizeof(struct particle_data));
        std::memset(Cs, 0, (size_t)ntot * sizeof(struct gas_cell_data));
        static const double x_grid[4] = {0.00, 0.01, 0.09, 0.25};
        static const double h_grid[4] = {0.014, 0.014, 0.112, 0.224};
        static const double r_grid[4] = {4.0e-10, 4.0e-10, 7.8e-13, 9.75e-14};
        for(int i = 0; i < ntot; i++) {
            Ps[i].Type = 0; Ps[i].ID = (MyIDType)(2000 + i); Ps[i].Mass = 1.0e-16;
            if(i < nc) {
                const int ix = i % 4, iy = (i / 4) % 4, iz = i / 16;
                Ps[i].Pos[0] = x_grid[ix];
                Ps[i].Pos[1] = 0.01 * (double)iy;
                Ps[i].Pos[2] = 0.01 * (double)iz;
                /* Graded 1x -> 8x -> 16x KernelRadius induces a resolved 2:1 multi-level stride interface
                 * under deferred-stride CFL (ix=0,1,2 -> s=1; ix=3 -> s=2) inside rt_run_c2a_segment() */
                Ps[i].KernelRadius = h_grid[ix];
                Ps[i].NumNgb = 32.0;
                Ps[i].DrkernNgbFactor = 1.0;
                Cs[i].Density = r_grid[ix]; /* optically thin -> pure-transport conservation check */
            } else {
                const int gidx = i - nc;
                Ps[i].Pos[0] = 0.40;
                Ps[i].Pos[1] = 0.01 * (double)(gidx % 4);
                Ps[i].Pos[2] = 0.01 * (double)(gidx / 4);
                Ps[i].KernelRadius = 0.224;
                Ps[i].NumNgb = 32.0;
                Ps[i].DrkernNgbFactor = 1.0;
                Cs[i].Density = 9.75e-14;
            }
            Cs[i].Mass = Ps[i].Mass;
            Cs[i].InternalEnergy = 50.0; Cs[i].InternalEnergyPred = 50.0; Cs[i].ConditionNumber = 1.0;
#ifdef RT_INFRARED
            Cs[i].Radiation_Temperature = 2.73;
            Cs[i].Dust_Temperature      = 2.73;
#endif
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                /* Place peak photon energy directly on the ix=2|3 2:1 stride interface so Test D's
                 * negative control (broken one-sided gather) produces a clear >1e-4 conservation break. */
                Cs[i].Rad_E_gamma[kf]      = (i < nc && (i % 4) == 2) ? (10.0 + (double)kf) : (0.05 + 0.02 * (double)kf);
                Cs[i].Rad_E_gamma_Pred[kf] = Cs[i].Rad_E_gamma[kf];
                Cs[i].Rad_Kappa[kf]        = 0.0; /* pure transport (zero absorption) for exact conservation test */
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
        MlRtCsrGraph gr{};
        rt_build_csr_graph(Ps, nc, ntot, gr);
        rt_recompute_compact_density_nvt(Ps, Cs, gr);
        rt_refresh_compact_gradients(Ps, Cs, gr);

        /* Snapshot initial state for both positive end-to-end test and negative unpaired-gather control */
        std::vector<struct particle_data> P_init(Ps, Ps + ntot);
        std::vector<struct gas_cell_data> C_init(Cs, Cs + ntot);
        double e0_band[N_RT_FREQ_BINS] = {0.0};
        for(int i = 0; i < nc; i++) {
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {e0_band[kf] += (double)Cs[i].Rad_E_gamma[kf];}
        }

        struct CourantGuard {
            double saved;
            explicit CourantGuard(double v) : saved(All.CourantFac) { if(!(All.CourantFac > 0.0)) {All.CourantFac = v;} }
            ~CourantGuard() { All.CourantFac = saved; }
        } cfl_guard(0.4);

        double dt_min_fine = 1.0e30, dt_max_coarse = 0.0;
        for(int i = 0; i < nc; i++) {
            const double dti = rt_cell_native_dt(i, Ps, Cs);
            if(dti < dt_min_fine)   {dt_min_fine = dti;}
            if(dti > dt_max_coarse) {dt_max_coarse = dti;}
        }
        const double dt_seg_test = 64.0 * dt_min_fine; /* guarantees n_pow2=64 and clear multi-level 2:1 flux */

        std::vector<MlRtSrcWire> no_srcs;
        std::vector<double> zero_du((size_t)nc, 0.0), ghost_dE, dv_r((size_t)nc * 3u, 0.0);
        double fl_add[N_RT_FREQ_BINS] = {0.0};
        const int ns = rt_run_c2a_segment(Ps, Cs, gr, no_srcs, zero_du, dt_seg_test, true, ghost_dE,
                                          dv_r.data(), fl_add);

        auto is_pure_transport_band = [](int kf) -> bool {
#ifdef RT_OPTICAL_NIR
            return (kf == RT_FREQ_BIN_OPTICAL_NIR); /* Z=0, Ne=0 -> exact zero opacity even after cooling/rt_kappa */
#else
            return (kf == 0);
#endif
        };
        double max_rel_pos = 0.0, max_ghost_abs = 0.0;
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
            if(!is_pure_transport_band(kf)) {continue;}
            double e1 = 0.0, g_sum = 0.0;
            for(int i = 0; i < nc; i++) {e1 += (double)Cs[i].Rad_E_gamma[kf];}
            if((int)ghost_dE.size() == ng * N_RT_FREQ_BINS) {
                for(int k = 0; k < ng; k++) {g_sum += ghost_dE[(size_t)k * (size_t)N_RT_FREQ_BINS + (size_t)kf];}
            }
            max_ghost_abs = std::max(max_ghost_abs, std::fabs(g_sum));
            const double rel = std::fabs((e1 + g_sum - e0_band[kf]) - fl_add[kf]) / std::max(1.0e-30, e0_band[kf]);
            if(rel > max_rel_pos) {max_rel_pos = rel;}
        }

        /* Negative regression control (strictly test-side, zero branches in production kernels):
         * drive the unmodified production rt_eval_compact_flux_register_step() over the exact same
         * 64-step graded 2:1 interface, but drop fine->coarse register writes on deferred steps
         * (simulating a broken one-sided gather) and verify the exact same conservation metric FAILS! */
        std::memcpy(Ps, P_init.data(), (size_t)ntot * sizeof(struct particle_data));
        std::memcpy(Cs, C_init.data(), (size_t)ntot * sizeof(struct gas_cell_data));
        std::vector<double> dt_cfl_n((size_t)nc, dt_seg_test), dt_eff_n((size_t)nc, dt_seg_test);
        for(int i = 0; i < nc; i++) {dt_cfl_n[(size_t)i] = std::min(dt_seg_test, rt_cell_native_dt(i, Ps, Cs));}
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
        std::vector<double> reg_dE_n((size_t)nc * (size_t)N_RT_FREQ_BINS, 0.0);
        std::vector<double> reg_dF_n((size_t)nc * (size_t)N_RT_FREQ_BINS * 3u, 0.0);
        std::vector<double> reg_irT_n((size_t)nc, 0.0);
        std::vector<double> ghost_neg, dv_neg((size_t)nc * 3u, 0.0);
        std::vector<uint8_t> act_n((size_t)nc, 0u);
        std::vector<double> cdt_n((size_t)nc, 0.0);
        double fl_neg[N_RT_FREQ_BINS] = {0.0};
        MlRtFluxScratch ws_n{};
        for(int st = 0; st < ns; st++) {
            std::vector<double> reg_before = reg_dE_n;
            rt_eval_compact_flux_register_step(Ps, Cs, gr, stride_n, st, dt_base_n,
                                               reg_dE_n, reg_dF_n, reg_irT_n, true, ghost_neg, ws_n);
            /* Simulate broken one-sided gather: discard fine->coarse cross-interface writes to deferred cells! */
            for(int i = 0; i < nc; i++) {
                if((st % stride_n[(size_t)i]) != 0) {
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        reg_dE_n[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf]
                            = reg_before[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf];
                    }
                }
            }
            for(int i = 0; i < nc; i++) {
                if(((st + 1) % stride_n[(size_t)i]) == 0) {
                    act_n[(size_t)i] = 1u;
                    const double dt_i = (double)stride_n[(size_t)i] * dt_base_n;
                    cdt_n[(size_t)i] = dt_i;
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        Cs[i].Dt_Rad_E_gamma[kf] = (MyFloat)(reg_dE_n[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf] / dt_i);
                        reg_dE_n[(size_t)i * (size_t)N_RT_FREQ_BINS + (size_t)kf] = 0.0;
                    }
                } else {
                    act_n[(size_t)i] = 0u;
                    cdt_n[(size_t)i] = 0.0;
                }
            }
            rt_apply_compact_kick_and_refresh(Ps, Cs, nc, act_n, cdt_n, false, dv_neg.data(), fl_neg);
        }
        double rel_neg = 0.0;
        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
            if(!is_pure_transport_band(kf)) {continue;}
            double e1 = 0.0, g_sum = 0.0;
            for(int i = 0; i < nc; i++) {e1 += (double)Cs[i].Rad_E_gamma[kf];}
            if((int)ghost_neg.size() == ng * N_RT_FREQ_BINS) {
                for(int k = 0; k < ng; k++) {g_sum += ghost_neg[(size_t)k * (size_t)N_RT_FREQ_BINS + (size_t)kf];}
            }
            const double rel = std::fabs((e1 + g_sum - e0_band[kf]) - fl_neg[kf]) / std::max(1.0e-30, e0_band[kf]);
            if(rel > rel_neg) {rel_neg = rel;}
        }

        const bool ml_ok = (ns >= 4) && (dt_max_coarse > 2.5 * dt_min_fine) &&
                           (max_rel_pos < 1.0e-13) && (max_ghost_abs > 0.0) && (rel_neg > 1.0e-4);
        if(!ml_ok) {all_ok = false;}
        if(rank == 0) {
            printf("ML_OP_RT_UNIT_C2A_MULTILEVEL ok=%d ns=%d dt_ratio=%.2f max_rel_dE=%.3e ghost_flux=%.3e neg_unpaired_rel=%.3e\n",
                   ml_ok ? 1 : 0, ns, dt_max_coarse / std::max(1.0e-30, dt_min_fine), max_rel_pos, max_ghost_abs, rel_neg);
        }
    }

    int loc_i = all_ok ? 1 : 0, glob_i = 0;
    MPI_Allreduce(&loc_i, &glob_i, 1, MPI_INT, MPI_LAND, comm);
    if(rank == 0) {
        printf("ML_OP_RT_UNIT_ALL ok=%d\n", glob_i);
        fflush(stdout);
    }
    return glob_i != 0;
}
#endif /* ML_ENGINE_ENABLE_SELF_TESTS */

#endif /* ML_NEURAL_POTENTIAL && RADTRANSFER */
