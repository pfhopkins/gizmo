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
using CrTeamPolicy = Kokkos::TeamPolicy<CrExecSpace, Kokkos::LaunchBounds<256, 2>>;
#else
using CrTeamPolicy = Kokkos::TeamPolicy<CrExecSpace>;
#endif
using CrTeamMember = CrTeamPolicy::member_type;
using CrScratchD   = Kokkos::View<double *, CrExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using CrScratchI   = Kokkos::View<int *,    CrExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

constexpr int    CR_IMP_MAX_CORE         = 32768;
constexpr int    CR_IMP_PCG_MAX_ITERS    = 2048;
constexpr int    CR_IMP_MAX_DONOR_PASS   = 256;
constexpr double CR_IMP_PCG_RTOL         = 1.0e-7;
constexpr double CR_IMP_MAX_DONOR_BIND   = 0.05;
constexpr double CR_IMP_MAX_PCR_OVER_PTH = 0.50;
constexpr double CR_IMP_MAX_PCR_DV_FRAC  = 0.15;
constexpr double CR_IMP_MAX_RHO_RATIO    = 4.0;
constexpr double CR_IMP_MAX_NONSLAB_DIV  = 0.05;

struct CrImpStats {
    uint64_t calls             = 0ULL;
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
    int    cap_core  = 0;
    int    cap_edges = 0;
    int    cap_bins  = 0;
    Kokkos::View<CrImplicitCellDev *, CrExecSpace> d_cells;
    Kokkos::View<int *,               CrExecSpace> d_roff;
    Kokkos::View<CrImplicitCsrEdge *, CrExecSpace> d_edges;
    Kokkos::View<double *,            CrExecSpace> d_kap;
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
    Kokkos::View<CrImplicitVec3d *,   CrExecSpace> d_q;
    Kokkos::View<double *,            CrExecSpace> d_r2;
    Kokkos::View<double *,            CrExecSpace> d_b2;
    Kokkos::View<int *,               CrExecSpace> d_conv;
    Kokkos::View<int *,               CrExecSpace> d_broken;
    Kokkos::View<int *,               CrExecSpace> d_iters;
    Kokkos::View<int *,               CrExecSpace> d_warm_used;
    Kokkos::View<int *,               CrExecSpace> d_donor_ok;
    Kokkos::View<double *,            CrExecSpace> d_s;
    Kokkos::View<double *,            CrExecSpace> d_s_next;
    Kokkos::View<double *,            CrExecSpace> d_dE;
    Kokkos::View<double *,            CrExecSpace> d_dN;
    Kokkos::View<double *,            CrExecSpace> d_rz_mb;
    Kokkos::View<double *,            CrExecSpace> d_rzo_mb;
    Kokkos::View<double *,            CrExecSpace> d_pAp_mb;
    Kokkos::View<double *,            CrExecSpace> d_alp_mb;
    Kokkos::View<double *,            CrExecSpace> d_bet_mb;
    Kokkos::View<double *,            CrExecSpace> d_r2w_mb;
    Kokkos::View<int *,               CrExecSpace> d_badw_mb;

    void ensure(int n_core, int n_edges, int n_bins) {
        const int ne_req = std::max(1, n_edges);
        if(n_core > cap_core || n_bins != cap_bins) {
            cap_core = std::max(n_core, 256);
            cap_bins = n_bins;
            const size_t n_bc = (size_t)cap_bins * (size_t)cap_core;
            d_cells     = Kokkos::View<CrImplicitCellDev *, CrExecSpace>("cr_imp_cells",     (size_t)cap_core);
            d_roff      = Kokkos::View<int *,               CrExecSpace>("cr_imp_roff",      (size_t)cap_core + 1u);
            d_kap       = Kokkos::View<double *,            CrExecSpace>("cr_imp_kap",       n_bc);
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
            d_q         = Kokkos::View<CrImplicitVec3d *,   CrExecSpace>("cr_imp_q",         n_bc);
            d_r2        = Kokkos::View<double *,            CrExecSpace>("cr_imp_r2",        (size_t)cap_bins);
            d_b2        = Kokkos::View<double *,            CrExecSpace>("cr_imp_b2",        (size_t)cap_bins);
            d_conv      = Kokkos::View<int *,               CrExecSpace>("cr_imp_conv",      (size_t)cap_bins);
            d_broken    = Kokkos::View<int *,               CrExecSpace>("cr_imp_broken",    (size_t)cap_bins);
            d_iters     = Kokkos::View<int *,               CrExecSpace>("cr_imp_iters",     (size_t)cap_bins);
            d_warm_used = Kokkos::View<int *,               CrExecSpace>("cr_imp_warm_used", (size_t)cap_bins);
            d_donor_ok  = Kokkos::View<int *,               CrExecSpace>("cr_imp_donor_ok",  (size_t)cap_bins);
            d_s         = Kokkos::View<double *,            CrExecSpace>("cr_imp_s",         n_bc);
            d_s_next    = Kokkos::View<double *,            CrExecSpace>("cr_imp_s_next",    n_bc);
            d_dE        = Kokkos::View<double *,            CrExecSpace>("cr_imp_dE",        n_bc);
            d_dN        = Kokkos::View<double *,            CrExecSpace>("cr_imp_dN",        n_bc);
            d_rz_mb     = Kokkos::View<double *,            CrExecSpace>("cr_imp_rz_mb",     (size_t)cap_bins);
            d_rzo_mb    = Kokkos::View<double *,            CrExecSpace>("cr_imp_rzo_mb",    (size_t)cap_bins);
            d_pAp_mb    = Kokkos::View<double *,            CrExecSpace>("cr_imp_pAp_mb",    (size_t)cap_bins);
            d_alp_mb    = Kokkos::View<double *,            CrExecSpace>("cr_imp_alp_mb",    (size_t)cap_bins);
            d_bet_mb    = Kokkos::View<double *,            CrExecSpace>("cr_imp_bet_mb",    (size_t)cap_bins);
            d_r2w_mb    = Kokkos::View<double *,            CrExecSpace>("cr_imp_r2w_mb",    (size_t)cap_bins);
            d_badw_mb   = Kokkos::View<int *,               CrExecSpace>("cr_imp_badw_mb",   (size_t)cap_bins);
        }
        if(ne_req > cap_edges) {
            cap_edges = std::max(ne_req, 1024);
            d_edges   = Kokkos::View<CrImplicitCsrEdge *, CrExecSpace>("cr_imp_edges", (size_t)cap_edges);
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
    double   kappa[N_CR_PARTICLE_BINS];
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
 * matching native cosmic_ray_functions.h:2029; isotropic only when B == 0). */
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

/* Strictly symmetric, polarity-invariant, field-aligned 1-hop M-matrix edge conductance
 * G_ij = harmonic_mean(kappa_i * g_i, kappa_j * g_j) >= 0 (bitwise symmetric in i <-> j). */
KOKKOS_INLINE_FUNCTION
double cr_edge_G_mmat(const CrImplicitCsrEdge &ed, double ki, double kj)
{
    const double ai = ki * ed.g_i;
    const double aj = kj * ed.g_j;
    const double denom = ai + aj;
    return (denom > 0.0 && ai > 0.0 && aj > 0.0) ? ((2.0 * ai * aj) / denom) : 0.0;
}

/* Rank-local symmetric Strang half-step (dt_half) calling GIZMO's native
 * CalculateAndAssign_CosmicRay_DiffusionAndStreamingCoefficients + CR_cooling_and_losses
 * + native streaming gas heating on a local (p_tmp, c_tmp) copy (zero mutation of live P[]/CellP[]). */
static bool apply_local_cr_strang_halfstep(const struct particle_data &p_in,
                                           const struct gas_cell_data &c_in,
                                           double dt_half,
                                           double rho_ratio_half,
                                           bool reverse_order,
                                           double cr_e[N_CR_PARTICLE_BINS],
                                           double cr_n[N_CR_PARTICLE_BINS],
                                           double cr_f[N_CR_PARTICLE_BINS][3],
                                           double *kappa_out,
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

    CalculateAndAssign_CosmicRay_DiffusionAndStreamingCoefficients(0, &p_tmp, &c_tmp);
    if(kappa_out != nullptr) {
        const double dt_full = 2.0 * dt_half;
        const double L_cell = std::max(1.0e-30, (double)p_tmp.Get_Particle_Size() * (double)All.cf_atime);
        const double vsig = std::max(0.0, (double)c_tmp.MaxSignalVel);
        for(int b = 0; b < N_CR_PARTICLE_BINS; b++) {
            double kap_raw = std::fabs((double)c_tmp.CosmicRayDiffusionCoeff[b]);
            double kap = kap_raw;
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && defined(CRFLUID_ALT_RSOL_FORM)
            kap *= (double)CRFLUID_REDUCED_C_CODE(b) / (double)C_LIGHT_CODE;
#endif
            const double beta_b = (double)return_CRbin_beta_factor(-1, b, &c_tmp);
            const double c_red_b = (double)CRFLUID_REDUCED_C_CODE(b);
            const double cr_speed = std::max(vsig, std::min(c_red_b, kap_raw / (10.0 * L_cell)));
            const double kap_m1_cap = (1.0 / 3.0) * beta_b * beta_b * cr_speed * cr_speed * dt_full;
            if(std::isfinite(kap) && kap > 0.0 && std::isfinite(kap_m1_cap) && kap_m1_cap > 0.0) {
                kappa_out[b] = kap / (1.0 + kap / kap_m1_cap);
            } else {
                kappa_out[b] = 0.0;
            }
        }
    }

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
 * Under BOX_PERIODIC, fails closed (returns false) if core span reaches half a box side. */
static bool cr_build_core_csr(const std::vector<CrGasWire> &core_w,
                              std::vector<int> &row_off,
                              std::vector<CrImplicitCsrEdge> &edges)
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
#ifdef BOX_PERIODIC
    if((mx[0] - mn[0] + h_max) >= 0.49 * (double)boxSize_X ||
       (mx[1] - mn[1] + h_max) >= 0.49 * (double)boxSize_Y ||
       (mx[2] - mn[2] + h_max) >= 0.49 * (double)boxSize_Z) {
        return false;
    }
#endif

    const double span = std::max({mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2], h_max, 1.0e-12});
    const double cell_w = std::max(h_max, span / 32.0);
    const int nx = std::max(1, std::min(64, (int)std::ceil((mx[0] - mn[0]) / cell_w) + 1));
    const int ny = std::max(1, std::min(64, (int)std::ceil((mx[1] - mn[1]) / cell_w) + 1));
    const int nz = std::max(1, std::min(64, (int)std::ceil((mx[2] - mn[2]) / cell_w) + 1));
    const int ngrid = nx * ny * nz;

    std::vector<int> head((size_t)ngrid, -1);
    std::vector<int> next((size_t)n_core, -1);
    std::vector<int> cix((size_t)n_core), ciy((size_t)n_core), ciz((size_t)n_core);
    for(int i = 0; i < n_core; i++) {
        const int ix = std::max(0, std::min(nx - 1, (int)std::floor((rx[(size_t)i] - mn[0]) / cell_w)));
        const int iy = std::max(0, std::min(ny - 1, (int)std::floor((ry[(size_t)i] - mn[1]) / cell_w)));
        const int iz = std::max(0, std::min(nz - 1, (int)std::floor((rz[(size_t)i] - mn[2]) / cell_w)));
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
    for(int i = 0; i < n_core; i++) {
        auto &row = adj[(size_t)i];
        row.reserve(40);
        const int ix0 = std::max(0, cix[(size_t)i] - 1), ix1 = std::min(nx - 1, cix[(size_t)i] + 1);
        const int iy0 = std::max(0, ciy[(size_t)i] - 1), iy1 = std::min(ny - 1, ciy[(size_t)i] + 1);
        const int iz0 = std::max(0, ciz[(size_t)i] - 1), iz1 = std::min(nz - 1, ciz[(size_t)i] + 1);
        for(int ix = ix0; ix <= ix1; ix++) {
            for(int iy = iy0; iy <= iy1; iy++) {
                for(int iz = iz0; iz <= iz1; iz++) {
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
                        /* Symmetric 1-hop field-aligned M-matrix edge geometric factors (ed_ji.g_i == ed_ij.g_j bitwise) */
                        const double vol_i = core_w[(size_t)i].mass / std::max(1.0e-30, core_w[(size_t)i].density);
                        const double vol_j = core_w[(size_t)j].mass / std::max(1.0e-30, core_w[(size_t)j].density);
                        const double ax = 0.5 * (vol_i * ed.w_ij.x - vol_j * ed.w_ji.x);
                        const double ay = 0.5 * (vol_i * ed.w_ij.y - vol_j * ed.w_ji.y);
                        const double az = 0.5 * (vol_i * ed.w_ij.z - vol_j * ed.w_ji.z);
                        const double inv_r = 1.0 / std::sqrt(r2);
                        const double rx = dx * inv_r, ry = dy * inv_r, rz = dz * inv_r;
                        if(core_w[(size_t)i].has_b) {
                            const double *bi = core_w[(size_t)i].bhat;
                            const double ab = ax * bi[0] + ay * bi[1] + az * bi[2];
                            const double rb = rx * bi[0] + ry * bi[1] + rz * bi[2];
                            ed.g_i = (5.0 / 3.0) * inv_r * std::max(0.0, ab * rb);
                        } else {
                            ed.g_i = inv_r * std::max(0.0, ax * rx + ay * ry + az * rz);
                        }
                        if(core_w[(size_t)j].has_b) {
                            const double *bj = core_w[(size_t)j].bhat;
                            const double ab = ax * bj[0] + ay * bj[1] + az * bj[2];
                            const double rb = rx * bj[0] + ry * bj[1] + rz * bj[2];
                            ed.g_j = (5.0 / 3.0) * inv_r * std::max(0.0, ab * rb);
                        } else {
                            ed.g_j = inv_r * std::max(0.0, ax * rx + ay * ry + az * rz);
                        }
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

/* Persistent single-kernel Team-per-Bin GPU Mimetic D^T W D implicit transport solve
 * over all N_CR_PARTICLE_BINS with pure field-aligned W (k_perp = 0), optional warm-start
 * guarded by exact per-bin SPD residual comparison (r2_warm < r2_cold), fused Team-per-Bin
 * Jacobi coupled E+N donor positivity limiter, and field-aligned M1 flux reconstruction. */
static bool run_cr_mimetic_gpu_core(const std::vector<CrGasWire> &core_w,
                                    const std::vector<int> &row_off,
                                    const std::vector<CrImplicitCsrEdge> &edges,
                                    double dt_w,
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
    auto d_kap       = Kokkos::subview(g_cr_imp_ws->d_kap,       std::make_pair((size_t)0, n_bc));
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
    auto d_q         = Kokkos::subview(g_cr_imp_ws->d_q,         std::make_pair((size_t)0, n_bc));
    auto d_r2        = Kokkos::subview(g_cr_imp_ws->d_r2,        std::make_pair(0, n_bins));
    auto d_b2        = Kokkos::subview(g_cr_imp_ws->d_b2,        std::make_pair(0, n_bins));
    auto d_conv      = Kokkos::subview(g_cr_imp_ws->d_conv,      std::make_pair(0, n_bins));
    auto d_broken    = Kokkos::subview(g_cr_imp_ws->d_broken,    std::make_pair(0, n_bins));
    auto d_iters     = Kokkos::subview(g_cr_imp_ws->d_iters,     std::make_pair(0, n_bins));
    auto d_warm_used = Kokkos::subview(g_cr_imp_ws->d_warm_used, std::make_pair(0, n_bins));
    auto d_donor_ok  = Kokkos::subview(g_cr_imp_ws->d_donor_ok,  std::make_pair(0, n_bins));
    auto d_s         = Kokkos::subview(g_cr_imp_ws->d_s,         std::make_pair((size_t)0, n_bc));
    auto d_s_next    = Kokkos::subview(g_cr_imp_ws->d_s_next,    std::make_pair((size_t)0, n_bc));
    auto d_dE        = Kokkos::subview(g_cr_imp_ws->d_dE,        std::make_pair((size_t)0, n_bc));
    auto d_dN        = Kokkos::subview(g_cr_imp_ws->d_dN,        std::make_pair((size_t)0, n_bc));

    double bin_e_scale[N_CR_PARTICLE_BINS];
    double bin_n_scale[N_CR_PARTICLE_BINS];
    for(int b = 0; b < n_bins; b++) { bin_e_scale[b] = 0.0; bin_n_scale[b] = 0.0; }

    auto h_E_init = Kokkos::create_mirror_view(d_E);
    auto h_N_init = Kokkos::create_mirror_view(d_N);
    {
        auto h_cells = Kokkos::create_mirror_view(d_cells);
        auto h_kap   = Kokkos::create_mirror_view(d_kap);
        for(int i = 0; i < n_core; i++) {
            const CrGasWire &w = core_w[(size_t)i];
            h_cells(i) = {w.mass / std::max(1.0e-30, w.density), {w.bhat[0], w.bhat[1], w.bhat[2]}, w.has_b};
            for(int b = 0; b < n_bins; b++) {
                const size_t idx = (size_t)b * (size_t)n_core + (size_t)i;
                h_kap(idx)    = w.kappa[b];
                h_E_init(idx) = w.cr_e[b];
                h_N_init(idx) = w.cr_n[b];
                if(w.cr_e[b] > bin_e_scale[b]) { bin_e_scale[b] = w.cr_e[b]; }
                if(w.cr_n[b] > bin_n_scale[b]) { bin_n_scale[b] = w.cr_n[b]; }
            }
        }
        Kokkos::deep_copy(exec, d_cells, h_cells);
        Kokkos::deep_copy(exec, d_kap,   h_kap);
        Kokkos::deep_copy(exec, d_E,     h_E_init);
        Kokkos::deep_copy(exec, d_N,     h_N_init);
        /* Device-side backup views so K_sub retry restore works identically on GPU and host/OpenMP builds */
        Kokkos::deep_copy(exec, d_E0,    d_E);
        Kokkos::deep_copy(exec, d_N0,    d_N);
        auto h_roff = Kokkos::create_mirror_view(d_roff);
        for(int i = 0; i <= n_core; i++) { h_roff(i) = row_off[(size_t)i]; }
        Kokkos::deep_copy(exec, d_roff, h_roff);
        if(n_edges > 0) {
            auto h_edges = Kokkos::create_mirror_view(d_edges);
            for(int e = 0; e < n_edges; e++) { h_edges(e) = edges[(size_t)e]; }
            Kokkos::deep_copy(exec, d_edges, h_edges);
        }
    }

    const double rtol2 = CR_IMP_PCG_RTOL * CR_IMP_PCG_RTOL;
    const size_t scratch_bytes = CrScratchD::shmem_size(10) + CrScratchI::shmem_size(4);
    /* Single-team-per-bin PCG only launches n_bins teams; restrict it to tiny workloads
     * (n_bc <= 2048) and use two-level team-chunked reductions (one atomic per 256-cell team)
     * across n_bins * ceil(n_core/256) teams for larger workloads. */
    const bool use_fused_team = ((int)n_bc <= 2048);
    constexpr int kChunk = 256;
    const int n_chunks = (n_core + kChunk - 1) / kChunk;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    CrTeamPolicy tp_pcg(exec, n_bins, 256);
    CrTeamPolicy tp_chunk(exec, n_bins * n_chunks, 256);
#else
    CrTeamPolicy tp_pcg(exec, n_bins, Kokkos::AUTO);
    CrTeamPolicy tp_chunk(exec, n_bins * n_chunks, Kokkos::AUTO);
#endif
    tp_pcg.set_scratch_size(0, Kokkos::PerTeam(scratch_bytes));

    auto d_rz_mb   = Kokkos::subview(g_cr_imp_ws->d_rz_mb,   std::make_pair(0, n_bins));
    auto d_rzo_mb  = Kokkos::subview(g_cr_imp_ws->d_rzo_mb,  std::make_pair(0, n_bins));
    auto d_pAp_mb  = Kokkos::subview(g_cr_imp_ws->d_pAp_mb,  std::make_pair(0, n_bins));
    auto d_alp_mb  = Kokkos::subview(g_cr_imp_ws->d_alp_mb,  std::make_pair(0, n_bins));
    auto d_bet_mb  = Kokkos::subview(g_cr_imp_ws->d_bet_mb,  std::make_pair(0, n_bins));
    auto d_r2w_mb  = Kokkos::subview(g_cr_imp_ws->d_r2w_mb,  std::make_pair(0, n_bins));
    auto d_badw_mb = Kokkos::subview(g_cr_imp_ws->d_badw_mb, std::make_pair(0, n_bins));

    auto h_conv      = Kokkos::create_mirror_view(d_conv);
    auto h_broken    = Kokkos::create_mirror_view(d_broken);
    auto h_r2        = Kokkos::create_mirror_view(d_r2);
    auto h_b2        = Kokkos::create_mirror_view(d_b2);
    auto h_iters     = Kokkos::create_mirror_view(d_iters);
    auto h_warm_used = Kokkos::create_mirror_view(d_warm_used);
    auto h_donor_ok  = Kokkos::create_mirror_view(d_donor_ok);

    /* Automatic conservative implicit Backward-Euler retry ladder on the already-assembled GPU CSR:
     * Attempt 0 uses 95% pure field-aligned Mimetic D^T W D + 5% 1-hop M-matrix checkerboard
     * stabilization (killing the 2-hop checkerboard nullspace with <1% cross-field leakage).
     * If extreme stiffness still causes dispersive donor clipping > 5%, escalate (K_sub, theta)
     * smoothly up to pure monotone M-matrix (theta=1.0, guaranteed donor_bind <= 1e-6 by the
     * Discrete Maximum Principle) without ever loosening CR_IMP_MAX_DONOR_BIND. */
    const int    k_sub_schedule[4] = {1,    2,    4,    4   };
    const double theta_schedule[4] = {0.05, 0.25, 0.60, 1.00};
    bool solved_ok = false;
    int  best_fail = 0;

    for(int attempt = 0; attempt < 4; attempt++) {
        const int    k_sub    = k_sub_schedule[attempt];
        const double theta    = theta_schedule[attempt];
        const double one_m_th = 1.0 - theta;
        const double dt_step  = dt_w / (double)k_sub;
        if(attempt > 0) {
            Kokkos::deep_copy(exec, d_E, d_E0);
            Kokkos::deep_copy(exec, d_N, d_N0);
        }

        /* Precompute exact diagonal preconditioner invM once per attempt (depends only on dt_step, theta) */
        Kokkos::parallel_for("cr_imp_init_diag", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
            KOKKOS_LAMBDA(const int idx) {
                const int b = idx / n_core;
                const int i = idx % n_core;
                const int base = b * n_core;
                const CrImplicitCellDev ci = d_cells(i);
                const double ki = d_kap(idx);
                double neigh_diag = 0.0;
                double mmat_diag  = 0.0;
                CrImplicitVec3d wsum{0.0, 0.0, 0.0};
                for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                    const CrImplicitCsrEdge ed = d_edges(e);
                    const double kj = d_kap(base + ed.j);
                    if(one_m_th > 0.0) {
                        wsum.x += ed.w_ij.x; wsum.y += ed.w_ij.y; wsum.z += ed.w_ij.z;
                        neigh_diag += cr_quad_W_tensor(d_cells(ed.j), kj, ed.w_ji);
                    }
                    if(theta > 0.0) {
                        mmat_diag += cr_edge_G_mmat(ed, ki, kj);
                    }
                }
                const double mim_diag = (one_m_th > 0.0) ? (cr_quad_W_tensor(ci, ki, wsum) + neigh_diag) : 0.0;
                const double Mii = ci.vol + dt_step * (one_m_th * mim_diag + theta * mmat_diag);
                d_invM(idx) = (Mii > 0.0) ? (1.0 / Mii) : 1.0;
            });

        int    att_max_it  = 0;
        int    att_sum_it  = 0;
        int    att_w_cnt   = 0;
        double att_max_res = 0.0;
        double att_max_bf  = 0.0;
        bool   att_ok      = true;
        int    att_fail    = 0;

        for(int sub = 0; sub < k_sub; sub++) {
            /* Update sub-step initial u0 = E/V and rhs = V*u0 */
            Kokkos::parallel_for("cr_imp_init_u0", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
                KOKKOS_LAMBDA(const int idx) {
                    const int i = idx % n_core;
                    const CrImplicitCellDev ci = d_cells(i);
                    const double u0i = (ci.vol > 0.0) ? (d_E(idx) / ci.vol) : 0.0;
                    d_u0(idx)  = u0i;
                    d_rhs(idx) = ci.vol * u0i;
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

            const int use_warm_flag = have_warm ? 1 : 0;
            if(use_fused_team) {
                /* Single-kernel Team-per-Bin Mimetic D^T W D PCG for tiny workloads (n_bc <= 2048) */
                Kokkos::parallel_for("cr_imp_fused_pcg", tp_pcg,
                    KOKKOS_LAMBDA(const CrTeamMember &tm) {
                        const int b = tm.league_rank();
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
                                const double ui = d_u0(idx);
                                const double ki = d_kap(idx);
                                double div_q = 0.0;
                                double lap_m = 0.0;
                                for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                    const CrImplicitCsrEdge ed = d_edges(e);
                                    if(one_m_th > 0.0) {
                                        const CrImplicitVec3d qj = d_q(off + ed.j);
                                        div_q += (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z)
                                               - (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z);
                                    }
                                    if(theta > 0.0) {
                                        lap_m += cr_edge_G_mmat(ed, ki, d_kap(off + ed.j)) * (ui - d_u0(off + ed.j));
                                    }
                                }
                                const double rc = -dt_step * (one_m_th * div_q + theta * lap_m);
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
                                    const double uw = d_u_warm(idx);
                                    const double ki = d_kap(idx);
                                    double div_q = 0.0;
                                    double lap_m = 0.0;
                                    for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                        const CrImplicitCsrEdge ed = d_edges(e);
                                        if(one_m_th > 0.0) {
                                            const CrImplicitVec3d qj = d_q(off + ed.j);
                                            div_q += (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z)
                                                   - (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z);
                                        }
                                        if(theta > 0.0) {
                                            lap_m += cr_edge_G_mmat(ed, ki, d_kap(off + ed.j)) * (uw - d_u_warm(off + ed.j));
                                        }
                                    }
                                    const double rw = d_rhs(idx) - (d_cells(i).vol * uw + dt_step * (one_m_th * div_q + theta * lap_m));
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
                                else            { cnv = (r2_0 <= rtol2 * b2_0) ? 1 : 0; }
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
                                    const double pi = d_p(idx);
                                    const double ki = d_kap(idx);
                                    double div_q = 0.0;
                                    double lap_m = 0.0;
                                    for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                        const CrImplicitCsrEdge ed = d_edges(e);
                                        if(one_m_th > 0.0) {
                                            const CrImplicitVec3d qj = d_q(off + ed.j);
                                            div_q += (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z)
                                                   - (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z);
                                        }
                                        if(theta > 0.0) {
                                            lap_m += cr_edge_G_mmat(ed, ki, d_kap(off + ed.j)) * (pi - d_p(off + ed.j));
                                        }
                                    }
                                    const double api = d_cells(i).vol * pi + dt_step * (one_m_th * div_q + theta * lap_m);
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
                                else if(s_r2 <= rtol2 * sh_d(3))       { sh_i(0) = 1; }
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
                /* Two-level team-chunked PCG (league = n_bins * ceil(n_core/256)):
                 * each team reduces its 256-cell chunk inside TeamThreadRange and issues
                 * one atomic_add per team inside Kokkos::single(PerTeam) + SPD warm-start guard.
                 * Note: cross-team atomic summation order is non-deterministic across GPU runs. */
                Kokkos::parallel_for("cr_imp_mb_zero0", Kokkos::RangePolicy<CrExecSpace>(exec, 0, n_bins),
                    KOKKOS_LAMBDA(const int b) {
                        d_r2(b) = 0.0; d_b2(b) = 0.0; d_rz_mb(b) = 0.0; d_pAp_mb(b) = 0.0;
                        d_r2w_mb(b) = 0.0; d_badw_mb(b) = 0; d_warm_used(b) = 0;
                        d_conv(b) = 0; d_broken(b) = 0; d_iters(b) = 0;
                    });
                if(one_m_th > 0.0) {
                    Kokkos::parallel_for("cr_imp_mb_q0", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
                        KOKKOS_LAMBDA(const int idx) {
                            const int b = idx / n_core;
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
                }
                Kokkos::parallel_for("cr_imp_mb_r0", tp_chunk,
                    KOKKOS_LAMBDA(const CrTeamMember &tm) {
                        const int l = tm.league_rank();
                        const int b = l / n_chunks;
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
                                const double ui = d_u0(idx);
                                const double ki = d_kap(idx);
                                double div_q = 0.0;
                                double lap_m = 0.0;
                                for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                    const CrImplicitCsrEdge ed = d_edges(e);
                                    if(one_m_th > 0.0) {
                                        const CrImplicitVec3d qj = d_q(off + ed.j);
                                        div_q += (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z)
                                               - (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z);
                                    }
                                    if(theta > 0.0) {
                                        lap_m += cr_edge_G_mmat(ed, ki, d_kap(off + ed.j)) * (ui - d_u0(off + ed.j));
                                    }
                                }
                                const double rc = -dt_step * (one_m_th * div_q + theta * lap_m);
                                d_r(idx) = rc;
                                acc_r2 += rc * rc;
                            }, t_r2);
                        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, len),
                            [&](const int t, double &acc_b2) {
                                const double bv = d_rhs(off + i0 + t);
                                acc_b2 += bv * bv;
                            }, t_b2);
                        Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                            Kokkos::atomic_add(&d_r2(b), t_r2);
                            Kokkos::atomic_add(&d_b2(b), t_b2);
                        });
                    });
                if(use_warm_flag) {
                    Kokkos::parallel_for("cr_imp_mb_qw", tp_chunk,
                        KOKKOS_LAMBDA(const CrTeamMember &tm) {
                            const int l = tm.league_rank();
                            const int b = l / n_chunks;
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
                                    if(one_m_th > 0.0) {
                                        CrImplicitVec3d g{0.0, 0.0, 0.0};
                                        for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                            const CrImplicitCsrEdge ed = d_edges(e);
                                            const double du = d_u_warm(off + ed.j) - uw;
                                            g.x += ed.w_ij.x * du; g.y += ed.w_ij.y * du; g.z += ed.w_ij.z * du;
                                        }
                                        d_q(idx) = cr_apply_W_tensor(d_cells(i), d_kap(idx), g);
                                    }
                                }, t_bad);
                            Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                                if(t_bad > 0) { Kokkos::atomic_add(&d_badw_mb(b), t_bad); }
                            });
                        });
                    Kokkos::parallel_for("cr_imp_mb_rw", tp_chunk,
                        KOKKOS_LAMBDA(const CrTeamMember &tm) {
                            const int l = tm.league_rank();
                            const int b = l / n_chunks;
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
                                    const double uw = d_u_warm(idx);
                                    const double ki = d_kap(idx);
                                    double div_q = 0.0;
                                    double lap_m = 0.0;
                                    for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                        const CrImplicitCsrEdge ed = d_edges(e);
                                        if(one_m_th > 0.0) {
                                            const CrImplicitVec3d qj = d_q(off + ed.j);
                                            div_q += (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z)
                                                   - (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z);
                                        }
                                        if(theta > 0.0) {
                                            lap_m += cr_edge_G_mmat(ed, ki, d_kap(off + ed.j)) * (uw - d_u_warm(off + ed.j));
                                        }
                                    }
                                    const double rw = d_rhs(idx) - (d_cells(i).vol * uw + dt_step * (one_m_th * div_q + theta * lap_m));
                                    d_Ap(idx) = rw;
                                    acc += rw * rw;
                                }, t_r2w);
                            Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                                Kokkos::atomic_add(&d_r2w_mb(b), t_r2w);
                            });
                        });
                    Kokkos::parallel_for("cr_imp_mb_wchoose", Kokkos::RangePolicy<CrExecSpace>(exec, 0, n_bins),
                        KOKKOS_LAMBDA(const int b) {
                            if(d_badw_mb(b) == 0 && d_b2(b) > 0.0 && d_r2(b) > rtol2 * d_b2(b) &&
                               isfinite(d_r2w_mb(b)) && d_r2w_mb(b) < d_r2(b)) {
                                d_warm_used(b) = 1;
                                d_r2(b)        = d_r2w_mb(b);
                            }
                        });
                }
                Kokkos::parallel_for("cr_imp_mb_init_p", tp_chunk,
                    KOKKOS_LAMBDA(const CrTeamMember &tm) {
                        const int l = tm.league_rank();
                        const int b = l / n_chunks;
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
                        Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                            Kokkos::atomic_add(&d_rz_mb(b), t_rz);
                        });
                    });
                Kokkos::parallel_for("cr_imp_mb_chk0", Kokkos::RangePolicy<CrExecSpace>(exec, 0, n_bins),
                    KOKKOS_LAMBDA(const int b) {
                        const double s_rz = d_rz_mb(b), s_r2 = d_r2(b), s_b2 = d_b2(b);
                        int brk = (!isfinite(s_rz) || !isfinite(s_r2) || !isfinite(s_b2)) ? 1 : 0;
                        int cnv = 0;
                        if(!brk) {
                            if(s_b2 <= 0.0) { cnv = (s_r2 <= 0.0) ? 1 : 0; if(s_r2 > 0.0) { brk = 1; } }
                            else            { cnv = (s_r2 <= rtol2 * s_b2) ? 1 : 0; }
                        }
                        d_conv(b) = cnv; d_broken(b) = brk; d_pAp_mb(b) = 0.0;
                    });

                for(int it = 0; it < CR_IMP_PCG_MAX_ITERS; it++) {
                    if((it % 32) == 0) {
                        Kokkos::deep_copy(exec, h_conv,   d_conv);
                        Kokkos::deep_copy(exec, h_broken, d_broken);
                        exec.fence("cr_imp_mb_chk");
                        int done_all = 1;
                        for(int b = 0; b < n_bins; b++) {
                            if(h_broken(b)) { done_all = 1; break; }
                            if(!h_conv(b))  { done_all = 0; }
                        }
                        if(done_all) { break; }
                    }
                    if(one_m_th > 0.0) {
                        Kokkos::parallel_for("cr_imp_mb_q", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
                            KOKKOS_LAMBDA(const int idx) {
                                const int b = idx / n_core;
                                if(d_conv(b) || d_broken(b)) { return; }
                                const int i = idx - b * n_core;
                                const int off = b * n_core;
                                const double pi = d_p(idx);
                                CrImplicitVec3d g{0.0, 0.0, 0.0};
                                for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                    const CrImplicitCsrEdge ed = d_edges(e);
                                    const double dp = d_p(off + ed.j) - pi;
                                    g.x += ed.w_ij.x * dp; g.y += ed.w_ij.y * dp; g.z += ed.w_ij.z * dp;
                                }
                                d_q(idx) = cr_apply_W_tensor(d_cells(i), d_kap(idx), g);
                            });
                    }
                    Kokkos::parallel_for("cr_imp_mb_Ap", tp_chunk,
                        KOKKOS_LAMBDA(const CrTeamMember &tm) {
                            const int l = tm.league_rank();
                            const int b = l / n_chunks;
                            if(d_conv(b) || d_broken(b)) { return; }
                            const int c = l - b * n_chunks;
                            const int i0 = c * kChunk;
                            const int len = (i0 + kChunk <= n_core) ? kChunk : (n_core - i0);
                            const int off = b * n_core;
                            double t_pAp = 0.0;
                            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, len),
                                [&](const int t, double &acc) {
                                    const int i = i0 + t;
                                    const int idx = off + i;
                                    const CrImplicitVec3d qi = d_q(idx);
                                    const double pi = d_p(idx);
                                    const double ki = d_kap(idx);
                                    double div_q = 0.0;
                                    double lap_m = 0.0;
                                    for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                        const CrImplicitCsrEdge ed = d_edges(e);
                                        if(one_m_th > 0.0) {
                                            const CrImplicitVec3d qj = d_q(off + ed.j);
                                            div_q += (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z)
                                                   - (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z);
                                        }
                                        if(theta > 0.0) {
                                            lap_m += cr_edge_G_mmat(ed, ki, d_kap(off + ed.j)) * (pi - d_p(off + ed.j));
                                        }
                                    }
                                    const double api = d_cells(i).vol * pi + dt_step * (one_m_th * div_q + theta * lap_m);
                                    d_Ap(idx) = api;
                                    acc += pi * api;
                                }, t_pAp);
                            Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                                Kokkos::atomic_add(&d_pAp_mb(b), t_pAp);
                            });
                        });
                    Kokkos::parallel_for("cr_imp_mb_alpha", Kokkos::RangePolicy<CrExecSpace>(exec, 0, n_bins),
                        KOKKOS_LAMBDA(const int b) {
                            if(d_conv(b) || d_broken(b)) { return; }
                            const double s_pAp  = d_pAp_mb(b);
                            const double rz_old = d_rz_mb(b);
                            d_rzo_mb(b) = rz_old;
                            if(!isfinite(s_pAp) || !(s_pAp > 0.0) || !isfinite(rz_old)) {
                                d_broken(b) = 1;
                            } else {
                                d_alp_mb(b) = rz_old / s_pAp;
                                d_rz_mb(b)  = 0.0;
                                d_r2(b)     = 0.0;
                            }
                        });
                    Kokkos::parallel_for("cr_imp_mb_upd", tp_chunk,
                        KOKKOS_LAMBDA(const CrTeamMember &tm) {
                            const int l = tm.league_rank();
                            const int b = l / n_chunks;
                            if(d_conv(b) || d_broken(b)) { return; }
                            const int c = l - b * n_chunks;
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
                                Kokkos::atomic_add(&d_rz_mb(b), t_rz);
                                Kokkos::atomic_add(&d_r2(b),    t_r2);
                            });
                        });
                    Kokkos::parallel_for("cr_imp_mb_beta", Kokkos::RangePolicy<CrExecSpace>(exec, 0, n_bins),
                        KOKKOS_LAMBDA(const int b) {
                            if(d_conv(b) || d_broken(b)) { return; }
                            const double s_rz = d_rz_mb(b), s_r2 = d_r2(b);
                            d_iters(b) = it + 1;
                            if(!isfinite(s_rz) || !isfinite(s_r2)) { d_broken(b) = 1; }
                            else if(s_r2 <= rtol2 * d_b2(b))       { d_conv(b) = 1; }
                            else if(!(d_rzo_mb(b) > 0.0))          { d_broken(b) = 1; }
                            else                                   { d_bet_mb(b) = s_rz / d_rzo_mb(b); }
                            d_pAp_mb(b) = 0.0;
                        });
                    Kokkos::parallel_for("cr_imp_mb_p", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
                        KOKKOS_LAMBDA(const int idx) {
                            const int b = idx / n_core;
                            if(d_conv(b) || d_broken(b)) { return; }
                            d_p(idx) = d_z(idx) + d_bet_mb(b) * d_p(idx);
                        });
                }
            }

            Kokkos::deep_copy(exec, h_conv,      d_conv);
            Kokkos::deep_copy(exec, h_broken,    d_broken);
            Kokkos::deep_copy(exec, h_r2,        d_r2);
            Kokkos::deep_copy(exec, h_b2,        d_b2);
            Kokkos::deep_copy(exec, h_iters,     d_iters);
            Kokkos::deep_copy(exec, h_warm_used, d_warm_used);
            exec.fence("cr_imp_pcg_done");

            int sub_max_it = 0;
            for(int b = 0; b < n_bins; b++) {
                if(h_broken(b) || !h_conv(b)) {
                    att_ok   = false;
                    att_fail = h_broken(b) ? CR_IMP_VETO_PCG_BREAKDOWN : CR_IMP_VETO_PCG_NOCONV;
                    break;
                }
                const double rel = (h_b2(b) > 0.0) ? std::sqrt(h_r2(b) / h_b2(b)) : 0.0;
                if(!std::isfinite(rel) || rel > CR_IMP_PCG_RTOL * 1.01) {
                    att_ok   = false;
                    att_fail = CR_IMP_VETO_PCG_NOCONV;
                    break;
                }
                if(rel > att_max_res)    { att_max_res = rel; }
                if(h_iters(b) > sub_max_it) { sub_max_it = h_iters(b); }
                att_sum_it += h_iters(b);
                if(h_warm_used(b))       { att_w_cnt++; }
            }
            if(sub_max_it > att_max_it) { att_max_it = sub_max_it; }
            if(!att_ok) { break; }

            /* Fused final q* = W D u* + Team-per-Bin Jacobi coupled E+N donor positivity limiter */
            Kokkos::parallel_for("cr_imp_fused_donor_commit", tp_pcg,
                KOKKOS_LAMBDA(const CrTeamMember &tm) {
                    const int b = tm.league_rank();
                    const int off = b * n_core;
                    CrScratchD sh_d(tm.team_scratch(0), 10);
                    CrScratchI sh_i(tm.team_scratch(0), 4);
                    (void)sh_d;

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, n_core),
                        [&](const int i) {
                            const int idx = off + i;
                            const double ui = d_u(idx);
                            CrImplicitVec3d g{0.0, 0.0, 0.0};
                            for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                const CrImplicitCsrEdge ed = d_edges(e);
                                const double du = d_u(off + ed.j) - ui;
                                g.x += ed.w_ij.x * du; g.y += ed.w_ij.y * du; g.z += ed.w_ij.z * du;
                            }
                            d_q(idx) = cr_apply_W_tensor(d_cells(i), d_kap(idx), g);
                            d_s(idx) = 1.0; d_s_next(idx) = 1.0;
                        });
                    if(tm.team_rank() == 0) { sh_i(0) = 0; }
                    tm.team_barrier();

                    for(int pass = 0; pass < CR_IMP_MAX_DONOR_PASS; pass++) {
                        int changed = 0;
                        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_core),
                            [&](const int i, int &chg) {
                                const int idx = off + i;
                                const CrImplicitVec3d qi = d_q(idx);
                                const double ui = d_u(idx);
                                const double ki = d_kap(idx);
                                const double avail_e = (d_E(idx) > 0.0) ? d_E(idx) : 0.0;
                                const double avail_n = (d_N(idx) > 0.0) ? d_N(idx) : 0.0;
                                const double ratio_i = (avail_e > 0.0 && avail_n > 0.0) ? (avail_n / avail_e) : 0.0;
                                double out_e_raw = 0.0, in_e_sc = 0.0, in_n_sc = 0.0;
                                for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                    const CrImplicitCsrEdge ed = d_edges(e);
                                    const int j = ed.j;
                                    double phi_mim = 0.0;
                                    if(one_m_th > 0.0) {
                                        const CrImplicitVec3d qj = d_q(off + j);
                                        phi_mim = (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z)
                                                - (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z);
                                    }
                                    const double phi_mm = (theta > 0.0)
                                        ? (cr_edge_G_mmat(ed, ki, d_kap(off + j)) * (d_u(off + j) - ui)) : 0.0;
                                    const double phi_ij = one_m_th * phi_mim + theta * phi_mm;
                                    const double dE = dt_step * phi_ij;
                                    if(dE < 0.0) {
                                        out_e_raw += (-dE);
                                    } else {
                                        const double ej = d_E(off + j), nj = d_N(off + j);
                                        const double ratio_j = (ej > 0.0 && nj > 0.0) ? (nj / ej) : 0.0;
                                        const double dE_in = d_s(off + j) * dE;
                                        in_e_sc += dE_in;
                                        in_n_sc += dE_in * ratio_j;
                                    }
                                }
                                const double s_old = d_s(idx);
                                double s_new = s_old;
                                const double budget_e = 0.999999 * (avail_e + in_e_sc);
                                if(out_e_raw > 0.0 && s_new * out_e_raw > budget_e) {
                                    const double req_e = budget_e / out_e_raw;
                                    if(req_e < s_new) { s_new = (req_e > 0.0) ? req_e : 0.0; }
                                }
                                const double out_n_raw = out_e_raw * ratio_i;
                                const double budget_n = 0.999999 * (avail_n + in_n_sc);
                                if(out_n_raw > 0.0 && s_new * out_n_raw > budget_n) {
                                    const double req_n = budget_n / out_n_raw;
                                    if(req_n < s_new) { s_new = (req_n > 0.0) ? req_n : 0.0; }
                                }
                                if(s_new < s_old * (1.0 - 1.0e-8) || (s_old > 0.0 && s_new == 0.0)) { chg += 1; }
                                d_s_next(idx) = s_new;
                            }, changed);
                        tm.team_barrier();
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(tm, n_core),
                            [&](const int i) { d_s(off + i) = d_s_next(off + i); });
                        if(tm.team_rank() == 0 && changed == 0) { sh_i(0) = 1; }
                        tm.team_barrier();
                        if(sh_i(0)) { break; }
                    }

                    double s_lost = 0.0, s_raw = 0.0;
                    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_core),
                        [&](const int i, double &acc_lost) {
                            const int idx = off + i;
                            const CrImplicitVec3d qi = d_q(idx);
                            const double ui = d_u(idx);
                            const double ki = d_kap(idx);
                            const double si = d_s(idx), ei = d_E(idx), ni = d_N(idx);
                            const double ratio_i = (ei > 0.0 && ni > 0.0) ? (ni / ei) : 0.0;
                            double dE_tot = 0.0, dN_tot = 0.0, raw_out = 0.0, lost_out = 0.0;
                            for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                                const CrImplicitCsrEdge ed = d_edges(e);
                                const int j = ed.j;
                                double phi_mim = 0.0;
                                if(one_m_th > 0.0) {
                                    const CrImplicitVec3d qj = d_q(off + j);
                                    phi_mim = (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z)
                                            - (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z);
                                }
                                const double phi_mm = (theta > 0.0)
                                    ? (cr_edge_G_mmat(ed, ki, d_kap(off + j)) * (d_u(off + j) - ui)) : 0.0;
                                const double phi_ij = one_m_th * phi_mim + theta * phi_mm;
                                const double dE_raw = dt_step * phi_ij;
                                double dE_ij = 0.0, dN_ij = 0.0;
                                if(dE_raw >= 0.0) {
                                    const double sj = d_s(off + j), ej = d_E(off + j), nj = d_N(off + j);
                                    const double ratio_j = (ej > 0.0 && nj > 0.0) ? (nj / ej) : 0.0;
                                    dE_ij = sj * dE_raw;
                                    dN_ij = dE_ij * ratio_j;
                                } else {
                                    dE_ij = si * dE_raw;
                                    dN_ij = dE_ij * ratio_i;
                                    raw_out  += (-dE_raw);
                                    lost_out += (1.0 - si) * (-dE_raw);
                                }
                                dE_tot += dE_ij;
                                dN_tot += dN_ij;
                            }
                            d_dE(idx) = dE_tot; d_dN(idx) = dN_tot; d_p(idx) = raw_out;
                            acc_lost += lost_out;
                        }, s_lost);
                    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_core),
                        [&](const int i, double &acc_raw) { acc_raw += d_p(off + i); }, s_raw);
                    if(tm.team_rank() == 0) {
                        d_donor_ok(b) = sh_i(0); d_r2(b) = s_lost; d_b2(b) = s_raw;
                    }
                });

            Kokkos::deep_copy(exec, h_donor_ok, d_donor_ok);
            Kokkos::deep_copy(exec, h_r2,       d_r2);
            Kokkos::deep_copy(exec, h_b2,       d_b2);
            exec.fence("cr_imp_commit_fence");

            double max_bf = 0.0;
            for(int b = 0; b < n_bins; b++) {
                if(!h_donor_ok(b)) { att_ok = false; att_fail = CR_IMP_VETO_DONOR_UNSET; break; }
                const double bf = (h_b2(b) > 0.0) ? (h_r2(b) / h_b2(b)) : 0.0;
                if(!std::isfinite(bf)) { att_ok = false; att_fail = CR_IMP_VETO_DONOR_BIND; break; }
                if(bf > max_bf) { max_bf = bf; }
            }
            if(att_ok && (max_bf > CR_IMP_MAX_DONOR_BIND || !std::isfinite(max_bf))) {
                att_ok   = false;
                att_fail = CR_IMP_VETO_DONOR_BIND;
            }
            if(max_bf > att_max_bf) { att_max_bf = max_bf; }
            if(!att_ok) { break; }

            /* Run neural teacher sampling / xval ONLY after K_sub == 1 passes donor positivity */
            if(k_sub == 1 && sub == 0) {
                const bool run_xval_now = (have_warm && do_xval);
                if(hooks && hooks->after_solve_dev && (run_xval_now || do_sample)) {
                    hooks->after_solve_dev(hooks->ctx, &dv, run_xval_now, do_sample);
                }
            }

            /* Advance d_E, d_N in place on GPU for this conservative implicit sub-step.
             * Only snap machine-epsilon negative roundoff to 0; preserve NaN / real negatives so
             * the post-solve fail-closed negativity check catches them! */
            Kokkos::parallel_for("cr_imp_sub_adv", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
                KOKKOS_LAMBDA(const int idx) {
                    const double e0 = d_E(idx);
                    const double n0 = d_N(idx);
                    const double en = e0 + d_dE(idx);
                    const double nn = n0 + d_dN(idx);
                    d_E(idx) = (en < 0.0 && en >= -1.0e-15 * fabs(e0)) ? 0.0 : en;
                    d_N(idx) = (nn < 0.0 && nn >= -1.0e-15 * fabs(n0)) ? 0.0 : nn;
                });
        }

        if(att_ok) {
            max_iters_out      = att_max_it;
            sum_iters_out      = att_sum_it;
            warm_bins_out      = att_w_cnt;
            max_rel_res_out    = att_max_res;
            max_donor_bind_out = att_max_bf;
            solved_ok          = true;
            break;
        }
        best_fail = att_fail;
        if(att_fail != CR_IMP_VETO_DONOR_BIND &&
           att_fail != CR_IMP_VETO_DONOR_UNSET &&
           att_fail != CR_IMP_VETO_PCG_NOCONV) {
            break;
        }
    }
    if(!solved_ok) {
        fail_code_out = best_fail;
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
                fail_code_out = CR_IMP_VETO_NEG_OUTPUT;
                return false;
            }
            ow.cr_e[b] = (Enew > 0.0) ? Enew : 0.0;
            ow.cr_n[b] = (Nnew > 0.0) ? Nnew : 0.0;
            const CrImplicitVec3d qv = h_q(idx);
            double fx = -qv.x, fy = -qv.y, fz = -qv.z;
            if(w.has_b) {
                const double fdotb = fx * w.bhat[0] + fy * w.bhat[1] + fz * w.bhat[2];
                fx = fdotb * w.bhat[0];
                fy = fdotb * w.bhat[1];
                fz = fdotb * w.bhat[2];
            }
            const double fmag = std::sqrt(fx * fx + fy * fy + fz * fz);
            const double fmax = (double)CRFLUID_REDUCED_C_CODE(b) * ow.cr_e[b];
            if(fmag > fmax && fmag > 0.0) {
                const double sc = fmax / fmag;
                fx *= sc; fy *= sc; fz *= sc;
            }
            ow.cr_f[b][0] = fx;
            ow.cr_f[b][1] = fy;
            ow.cr_f[b][2] = fz;
        }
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
                                               const CrImplicitWarmStartHooks *hooks)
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
        } else {
            if(std::fabs((double)P[i].Particle_DivVel) * dt_w > CR_IMP_MAX_NONSLAB_DIV) {
                loc_nonslab_comp = 1;
            }
        }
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
    std::vector<CrImplicitParticleKey> loc_keys((size_t)n_core_gas_loc);
    std::vector<CrGasWire> loc_core((size_t)n_core_gas_loc);
    std::vector<double> loc_du_heat1((size_t)n_core_gas_loc, 0.0);
    std::vector<double> loc_de_adiab1((size_t)n_core_gas_loc, 0.0);
    std::vector<double> loc_e_init((size_t)n_core_gas_loc * (size_t)N_CR_PARTICLE_BINS, 0.0);
    int loc_strang1_bad = 0;

    for(int g = 0; g < n_core_gas_loc; g++) {
        const int i = core_gas_idx[g];
        loc_keys[(size_t)g] = CrImplicitParticleKey{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number, (uint64_t)P[i].ID_generation};
        double cr_e_tmp[N_CR_PARTICLE_BINS];
        double cr_n_tmp[N_CR_PARTICLE_BINS];
        double cr_f_tmp[N_CR_PARTICLE_BINS][3];
        double kap_tmp[N_CR_PARTICLE_BINS];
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
        }
        const double rho0_c = (double)CellP[i].Density;
        const double rho0_p = rho0_c / a0_3;
        const double div_t0_p = (double)P[i].Particle_DivVel * (double)All.cf_a2inv
                              + (is_comov ? 3.0 * (double)All.cf_hubble_a : 0.0);
        const double rho1_p = (core_rho_end != nullptr)
                            ? (core_rho_end[g] / a1_3)
                            : (rho0_p * std::exp(-std::max(-CR_IMP_MAX_NONSLAB_DIV, std::min(CR_IMP_MAX_NONSLAB_DIV, div_t0_p * dt_w))));
        const double rho_ratio_half = std::sqrt(std::max(1.0e-30, rho1_p) / std::max(1.0e-30, rho0_p));
        double du_h1 = 0.0, de_ad1 = 0.0;
        if(!apply_local_cr_strang_halfstep(P[i], CellP[i], 0.5 * dt_w, rho_ratio_half, /*reverse_order=*/false,
                                           cr_e_tmp, cr_n_tmp, cr_f_tmp, kap_tmp, du_h1, de_ad1)) {
            loc_strang1_bad = 1;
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
            w.kappa[b] = kap_tmp[b] * inv_am2;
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
        for(int i = 0; i < n_core_glob; i++) { sorted_core[(size_t)i] = glob_core[(size_t)perm[(size_t)i]]; }

        std::vector<int> row_off;
        std::vector<CrImplicitCsrEdge> edges;
        const bool csr_ok = cr_build_core_csr(sorted_core, row_off, edges);

        int fcode = csr_ok ? check_cr_pressure_dynamical_gate(sorted_core, row_off, edges, dt_w) : CR_IMP_VETO_MAX_CORE;
        bool ok0 = (fcode == 0);
        int mit = 0, sit = 0, wbins = 0;
        double mres = 0.0, mbf = 0.0;
        std::vector<CrOutWire> sorted_out;
        if(ok0) {
            ok0 = run_cr_mimetic_gpu_core(sorted_core, row_off, edges, dt_w,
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
    double loc_de[3] = {0.0, 0.0, 0.0};
    for(int g = 0; g < n_core_gas_loc; g++) {
        const int i = core_gas_idx[g];
        CrOutWire &ow = loc_out[(size_t)g];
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
        double du_h2 = 0.0, de_ad2 = 0.0;
        if(!apply_local_cr_strang_halfstep(P[i], c_end, 0.5 * dt_w, rho_ratio_half, /*reverse_order=*/true,
                                           ow.cr_e, ow.cr_n, ow.cr_f, nullptr, du_h2, de_ad2)) {
            loc_strang2_bad = 1;
        }
        const double du_tot = loc_du_heat1[(size_t)g] + du_h2;
        res_out.du_cr_heat[(size_t)g] = du_tot;
        loc_de[1] += (double)P[i].Mass * du_tot;
        loc_de[2] += loc_de_adiab1[(size_t)g] + de_ad2;
        for(int b = 0; b < nb; b++) {
            res_out.cr_e_new[(size_t)g * (size_t)nb + (size_t)b] = ow.cr_e[b];
            res_out.cr_n_new[(size_t)g * (size_t)nb + (size_t)b] = ow.cr_n[b];
            for(int d = 0; d < 3; d++) {
                res_out.cr_f_new[((size_t)g * (size_t)nb + (size_t)b) * 3u + (size_t)d] = ow.cr_f[b][d];
            }
            loc_de[0] += (ow.cr_e[b] - loc_e_init[(size_t)g * (size_t)nb + (size_t)b]);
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
                                          const double *e_cr_committed_glob)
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
        const int cc_slot = (cc_keys && n_cc_keys > 0 && cc_cell_e_glob)
                          ? cr_imp_key_find(cc_keys, n_cc_keys,
                                            (uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number, (uint64_t)P[i].ID_generation)
                          : -1;
        for(int b = 0; b < nb; b++) {
            const double ev = cr_res->cr_e_new[(size_t)g * (size_t)nb + (size_t)b];
            const double nv = cr_res->cr_n_new[(size_t)g * (size_t)nb + (size_t)b];
            if(!std::isfinite(ev) || ev < 0.0 || !std::isfinite(nv) || nv < 0.0) { return false; }
            if(cc_slot >= 0) {
                const double dE = cc_cell_e_glob[(size_t)cc_slot * (size_t)nb + (size_t)b];
                if(!std::isfinite(dE) || (ev + dE) < -1.0e-12 * std::max(ev, 1.0e-30)) { return false; }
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
            if(cr_n_cross_bin_glob && !std::isfinite(cr_n_cross_bin_glob[b])) { return false; }
            if(cr_e_cross_bin_glob[b] < 0.0 && (-cr_e_cross_bin_glob[b]) > 0.99 * std::max(0.0, e_cr_committed_glob[b])) {
                return false;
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
                                           const double *e_cr_committed_glob)
{
    if(!cr_implicit_schur_prevalidate_commit(p_idx, ng, cr_res, N_CR_PARTICLE_BINS,
                                             cc_keys, n_cc_keys, cc_cell_e_glob, cc_cell_n_glob,
                                             cr_e_cross_bin_glob, cr_n_cross_bin_glob,
                                             m_gas_committed_glob, e_cr_committed_glob)) {
        return false;
    }
    const int nb = N_CR_PARTICLE_BINS;

    for(int g = 0; g < ng; g++) {
        const int i = p_idx[g];
        for(int b = 0; b < nb; b++) {
            const double e_val = cr_res->cr_e_new[(size_t)g * (size_t)nb + (size_t)b];
            CellP[i].CosmicRayEnergy[b]     = (MyFloat)e_val;
            CellP[i].CosmicRayEnergyPred[b] = (MyFloat)e_val;
            CellP[i].DtCosmicRayEnergy[b]   = 0;
#if defined(TRANSPORT_SUBCYCLE) && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && !defined(CRFLUID_EVOLVE_SPECTRUM)
            CellP[i].DtCosmicRayEnergy_StreamingLoss[b] = 0;
#endif
            for(int d = 0; d < 3; d++) {
                const double fv = cr_res->cr_f_new[((size_t)g * (size_t)nb + (size_t)b) * 3u + (size_t)d];
                CellP[i].CosmicRayFlux[b][d]     = (MyFloat)fv;
                CellP[i].CosmicRayFluxPred[b][d] = (MyFloat)fv;
            }
#ifdef CRFLUID_EVOLVE_SPECTRUM
            const double n_val = cr_res->cr_n_new[(size_t)g * (size_t)nb + (size_t)b];
            CellP[i].CosmicRay_Number_in_Bin[b]   = (MyFloat)n_val;
            CellP[i].DtCosmicRay_Number_in_Bin[b] = 0;
#endif
        }
        const double du_h = cr_res->du_cr_heat[(size_t)g];
        if(du_h > 0.0 && std::isfinite(du_h)) {
            const double u_new = std::max((double)All.MinEgySpec, (double)CellP[i].InternalEnergy + du_h);
            CellP[i].InternalEnergy     = (MyFloat)u_new;
            CellP[i].InternalEnergyPred = (MyFloat)u_new;
        }
    }

    if(ng > 0 && cc_keys && n_cc_keys > 0 && cc_cell_e_glob) {
        for(int g = 0; g < ng; g++) {
            const int i = p_idx[g];
            const int slot = cr_imp_key_find(
                cc_keys, n_cc_keys,
                (uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number, (uint64_t)P[i].ID_generation);
            if(slot < 0) { continue; }
            for(int b = 0; b < nb; b++) {
                const double dE = cc_cell_e_glob[(size_t)slot * (size_t)nb + (size_t)b];
                if(dE != 0.0 && std::isfinite(dE)) {
                    const double e_old = std::max(0.0, (double)CellP[i].CosmicRayEnergy[b]);
                    const double e_new = std::max(0.0, e_old + dE);
                    CellP[i].CosmicRayEnergy[b]     = (MyFloat)e_new;
                    CellP[i].CosmicRayEnergyPred[b] = (MyFloat)e_new;
#ifdef CRFLUID_EVOLVE_SPECTRUM
                    const double dN = cc_cell_n_glob ? cc_cell_n_glob[(size_t)slot * (size_t)nb + (size_t)b] : 0.0;
                    const double n_old = std::max(0.0, (double)CellP[i].CosmicRay_Number_in_Bin[b]);
                    double n_new = n_old;
                    if(dN != 0.0 && std::isfinite(dN)) {
                        n_new = std::max(0.0, n_old + dN);
                    } else if(e_old > 0.0) {
                        n_new = n_old * (e_new / e_old);
                    } else {
                        n_new = e_new / (double)return_CRbin_kinetic_energy_in_GeV_binvalsNRR(b);
                    }
                    CellP[i].CosmicRay_Number_in_Bin[b] = (MyFloat)n_new;
#endif
                }
            }
        }
    } else if(cr_e_cross_bin_glob && e_cr_committed_glob && ng > 0) {
        for(int b = 0; b < nb; b++) {
            const double dE = cr_e_cross_bin_glob[b];
            const double dN = cr_n_cross_bin_glob ? cr_n_cross_bin_glob[b] : 0.0;
            if(dE == 0.0 || !std::isfinite(dE)) { continue; }
            if(dE > 0.0 && m_gas_committed_glob > 0.0) {
                const double inv_m = 1.0 / m_gas_committed_glob;
                for(int g = 0; g < ng; g++) {
                    const int i = p_idx[g];
                    const double w_i = (double)P[i].Mass * inv_m;
                    CellP[i].CosmicRayEnergy[b]     += (MyFloat)(dE * w_i);
                    CellP[i].CosmicRayEnergyPred[b] += (MyFloat)(dE * w_i);
#ifdef CRFLUID_EVOLVE_SPECTRUM
                    const double add_n = (dN > 0.0 && std::isfinite(dN))
                                       ? (dN * w_i)
                                       : ((dE * w_i) / (double)return_CRbin_kinetic_energy_in_GeV_binvalsNRR(b));
                    CellP[i].CosmicRay_Number_in_Bin[b] += (MyFloat)add_n;
#endif
                }
            } else if(dE < 0.0 && e_cr_committed_glob[b] > 0.0) {
                const double fac = std::max(0.0, 1.0 + dE / e_cr_committed_glob[b]);
                for(int g = 0; g < ng; g++) {
                    const int i = p_idx[g];
                    CellP[i].CosmicRayEnergy[b]     *= (MyFloat)fac;
                    CellP[i].CosmicRayEnergyPred[b] *= (MyFloat)fac;
#ifdef CRFLUID_EVOLVE_SPECTRUM
                    CellP[i].CosmicRay_Number_in_Bin[b] *= (MyFloat)fac;
#endif
                }
            }
        }
    }
    return true;
}

void cr_implicit_schur_replay_crosscut_recovery(const int *p_idx, int ng,
                                                int n_bins,
                                                const double *cr_e_rec_glob,
                                                const double *cr_n_rec_glob,
                                                double m_gas_rec_glob)
{
    if(!cr_e_rec_glob || !(m_gas_rec_glob > 0.0) || ng <= 0 || n_bins <= 0) { return; }
    const int nb = std::min(n_bins, (int)N_CR_PARTICLE_BINS);
    const double inv_m = 1.0 / m_gas_rec_glob;
    for(int b = 0; b < nb; b++) {
        const double dE = cr_e_rec_glob[b];
        const double dN = cr_n_rec_glob ? cr_n_rec_glob[b] : 0.0;
        if(dE == 0.0 || !std::isfinite(dE)) { continue; }
        if(dE > 0.0) {
            for(int g = 0; g < ng; g++) {
                const int i = p_idx[g];
                const double w_i = (double)P[i].Mass * inv_m;
                CellP[i].CosmicRayEnergy[b]     += (MyFloat)(dE * w_i);
                CellP[i].CosmicRayEnergyPred[b] += (MyFloat)(dE * w_i);
#ifdef CRFLUID_EVOLVE_SPECTRUM
                const double add_n = (dN > 0.0 && std::isfinite(dN))
                                   ? (dN * w_i)
                                   : ((dE * w_i) / (double)return_CRbin_kinetic_energy_in_GeV_binvalsNRR(b));
                CellP[i].CosmicRay_Number_in_Bin[b] += (MyFloat)add_n;
#endif
            }
        } else {
            double e_tot_loc = 0.0;
            for(int g = 0; g < ng; g++) {
                e_tot_loc += std::max(0.0, (double)CellP[p_idx[g]].CosmicRayEnergy[b]);
            }
            if(e_tot_loc > 0.0) {
                const double fac = std::max(0.0, 1.0 + dE / e_tot_loc);
                for(int g = 0; g < ng; g++) {
                    const int i = p_idx[g];
                    CellP[i].CosmicRayEnergy[b]     *= (MyFloat)fac;
                    CellP[i].CosmicRayEnergyPred[b] *= (MyFloat)fac;
#ifdef CRFLUID_EVOLVE_SPECTRUM
                    CellP[i].CosmicRay_Number_in_Bin[b] *= (MyFloat)fac;
#endif
                }
            }
        }
    }
}

#endif /* CR_IMPLICIT_SCHUR_CORE && COSMIC_RAY_FLUID */
