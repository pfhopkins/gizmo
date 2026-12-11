/* Multi-island local-clock and phase-advance engine for collisionless cores
 * and dense star clusters (ML_LOCAL_ISLANDS). */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../mesh/kernel.h"
#include "../mesh/gpu_neighbor_list.h"
#include "../system/gpu_particles_arena.h"

#ifdef ML_LOCAL_ISLANDS

#include "local_islands.h"

namespace {

constexpr int    ML_ISL_MIN_MEMBERS = 32;
constexpr int    ML_ISL_DIRECT_MAX  = 256;    /* Tier 1 exact direct-sum ceiling (N>256 uses O(N) Tier 2 only) */
constexpr int    ML_ISL_MAX_MEMBERS = 262144; /* Tier 2 O(N) distributed smooth-potential ceiling (256k) */
constexpr double ML_ISL_GAMMA_TIER2 = 0.12;   /* max tidal ratio for small-cluster Tier 2 jump */
constexpr double ML_ISL_GAMMA_MAX   = 0.35;   /* max tidal ratio for any island */
constexpr double ML_ISL_VIR_TOL     = 0.35;   /* |2T/|W| - 1| tolerance for Tier 2 */
constexpr double ML_ISL_RESID_MAX   = 0.25;   /* max robust relative force residual for smooth-potential Tier 2 */

/* Compact online-trained MLP (4 -> 12 -> 1) advising Tier-2 window multiplier
 * inside hard physical caps, trained on Tier-1 exact local-clock solves. */
struct IslandWindowAdvisor
{
    double W1[12][4];
    double b1[12];
    double W2[12];
    double b2;
    int n_updates;
    int fitted;
};

struct LocalIslandsState
{
    LocalIslandDesc islands[ML_MAX_ISLANDS];
    int n_islands;
    unsigned int next_gen;
    int has_any_active;
    int no_candidates_cached;
    int last_discover_used_pass1;
    int top_sync_counter;
    long long total_tier1_windows;
    long long total_tier2_windows;
    long long total_refused_islands;
    long long tier2_eligible_count;
    long long stat_discover_calls;
    long long stat_cands_max;
    long long stat_refused_size;
    long long stat_refused_virial;
    long long stat_refused_resid;
    long long stat_refused_tide;
    long long stat_chord_closes;
    long long stat_tree_repairs;
    IslandWindowAdvisor advisor;
};

LocalIslandsState g_isl = {};
int g_isl_initialized = 0;
int g_isl_tree_repair_needed = 0;
std::vector<int> g_isl_open_dp_idx;
std::vector<int> g_isl_close_dp_idx;
std::vector<int> g_isl_carried_dp_idx;
long long g_isl_carried_id_ep = -1;
long long g_isl_carried_el_ep = -1;

/* Invalidatable rank-local index cache for island members and Type-5 sinks,
 * keyed on GIZMO's centralized particle-layout stamp (ghost_exchange_topology_stamp)
 * plus NumPart, N_gas, and island generation so reopen/close/kick2 never scan NumPart. */
struct LocalIndexCache
{
    long long id_epoch;
    long long el_epoch;
    int numpart;
    int ngas;
    unsigned int isl_gen;
    int n_islands;
    int valid;
    std::vector<int> members[ML_MAX_ISLANDS];
    std::vector<int> sinks;
};
LocalIndexCache g_idx_cache = {};

static void invalidate_local_index_cache(void)
{
    g_idx_cache.valid = 0;
}

static void ensure_local_index_cache(void)
{
    long long id_ep = 0, el_ep = 0;
    ghost_exchange_topology_stamp(&id_ep, &el_ep);
    if(g_idx_cache.valid
       && g_idx_cache.id_epoch == id_ep
       && g_idx_cache.el_epoch == el_ep
       && g_idx_cache.numpart == NumPart
       && g_idx_cache.ngas == N_gas
       && g_idx_cache.isl_gen == g_isl.next_gen
       && g_idx_cache.n_islands == g_isl.n_islands) {
        return;
    }
    for(int k = 0; k < ML_MAX_ISLANDS; k++) {g_idx_cache.members[k].clear();}
    g_idx_cache.sinks.clear();
    const int n_isl = g_isl.n_islands;
    for(int i = 0; i < NumPart; i++) {
        if(P[i].Mass <= 0.0) {continue;}
        if(P[i].Type == 5) {
            g_idx_cache.sinks.push_back(i);
            continue;
        }
        const unsigned int iid = P[i].ML_IslandID;
        if(iid > 0u && (int)iid <= n_isl && P[i].ML_IslandGen == g_isl.islands[iid - 1].gen) {
            g_idx_cache.members[iid - 1].push_back(i);
        }
    }
    g_idx_cache.id_epoch  = id_ep;
    g_idx_cache.el_epoch  = el_ep;
    g_idx_cache.numpart   = NumPart;
    g_idx_cache.ngas      = N_gas;
    g_idx_cache.isl_gen   = g_isl.next_gen;
    g_idx_cache.n_islands = n_isl;
    g_idx_cache.valid     = 1;
}

/* Compact POD record for MPI gather/scatter of island members. */
struct IslandMemberRec
{
    double pos[3];
    double vel[3];
    double acc_int[3];
    double mass;
    double h_soft;
    int    origin_rank;
    int    local_idx;
};

static inline bool is_island_eligible_type(int i)
{
    if(P[i].Mass <= 0.0) {return false;}
    const int t = P[i].Type;
    if(t <= 0 || t == 5 || t >= 6) {return false;}
#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM
    if(is_particle_a_special_zoom_target(i)) {return false;}
#endif
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
    if(fabs(P[i].TimestepDilationFactor - 1.0) > 1.0e-6 || fabs(return_timestep_dilation_factor(i, P) - 1.0) > 1.0e-6) {return false;}
#endif
#ifdef GRAIN_FLUID
    if(IS_DUST_GRAIN(t)) {return false;}
#endif
#ifdef GALSF_FB_FIRE_STELLAREVOLUTION
    /* Never overrule young-star feedback/SN clocks (< 50 Myr). */
    if(is_galsf_stellar_candidate_type(t, All.ComovingIntegrationOn) && evaluate_stellar_age_Gyr(i) < 0.05) {return false;}
#endif
#ifdef ML_LOCAL_ISLANDS_TYPEMASK
    return ((((unsigned int)(ML_LOCAL_ISLANDS_TYPEMASK)) & (1u << t)) != 0u);
#else
    return true; /* all collisionless types 1,2,3,4 */
#endif
}

static inline Vec3<double> isl_min_image(const Vec3<double> &a, const Vec3<double> &b)
{
    double dx = a[0] - b[0];
    double dy = a[1] - b[1];
    double dz = a[2] - b[2];
#ifdef BOX_PERIODIC
    NEAREST_XYZ(dx, dy, dz, -1);
#endif
    return Vec3<double>{dx, dy, dz};
}

#ifdef BOX_PERIODIC
static inline double isl_box_wrap_1d(double x, double L)
{
    if(L <= 0.0) {return x;}
    while(x < 0.0) {x += L;}
    while(x >= L)  {x -= L;}
    return x;
}
#endif

static inline double isl_table_factor(const double *table, long long ti0, long long ti1)
{
    if(!All.ComovingIntegrationOn || !table || !(DriftTable_logTimeMax > DriftTable_logTimeBegin)) {
        return (double)(ti1 - ti0) * All.Timebase_interval;
    }
    const double inv_span = (double)DRIFT_TABLE_LENGTH / (DriftTable_logTimeMax - DriftTable_logTimeBegin);
    const double u1 = ((double)ti0 * All.Timebase_interval) * inv_span;
    const double u2 = ((double)ti1 * All.Timebase_interval) * inv_span;
    auto eval_u = [&](double u) -> double {
        if(u <= 0.0) {return 0.0;}
        int idx = (int)u;
        if(idx >= DRIFT_TABLE_LENGTH) {idx = DRIFT_TABLE_LENGTH - 1;}
        if(idx <= 1) {return u * table[0];}
        return table[idx - 1] + (table[idx] - table[idx - 1]) * (u - (double)idx);
    };
    return eval_u(u2) - eval_u(u1);
}

/* Compute exact softened pairwise internal accelerations on an island pack using
 * GIZMO's native kernel_gravity() and All.G. For n > ML_ISL_DIRECT_MAX, uses a
 * fast O(n) radial Plummer-matched smooth internal field so large cores remain
 * fast on CPU while small/medium clusters use exact N^2 Kokkos pairs. */
static double *g_t1_rx = nullptr, *g_t1_m = nullptr, *g_t1_h = nullptr, *g_t1_a = nullptr;
static int g_t1_cap = 0;

static void ml_t1_free_scratch(void)
{
    if(g_t1_rx) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_t1_rx); g_t1_rx = nullptr;}
    if(g_t1_m)  {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_t1_m);  g_t1_m  = nullptr;}
    if(g_t1_h)  {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_t1_h);  g_t1_h  = nullptr;}
    if(g_t1_a)  {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_t1_a);  g_t1_a  = nullptr;}
    g_t1_cap = 0;
}

static bool ml_t1_ensure_scratch(int n)
{
    if(n <= g_t1_cap && g_t1_rx && g_t1_m && g_t1_h && g_t1_a) {return true;}
    ml_t1_free_scratch();
    const int cap = std::max(n, 512);
    g_t1_rx = static_cast<double *>(gizmo_gpu_alloc_shared(3 * cap * sizeof(double), "isl_rx"));
    g_t1_m  = static_cast<double *>(gizmo_gpu_alloc_shared(cap * sizeof(double), "isl_m"));
    g_t1_h  = static_cast<double *>(gizmo_gpu_alloc_shared(cap * sizeof(double), "isl_h"));
    g_t1_a  = static_cast<double *>(gizmo_gpu_alloc_shared(3 * cap * sizeof(double), "isl_a"));
    if(g_t1_rx && g_t1_m && g_t1_h && g_t1_a) {g_t1_cap = cap; return true;}
    ml_t1_free_scratch();
    return false;
}

static void compute_pack_internal_accel(std::vector<IslandMemberRec> &pack,
                                        const Vec3<double> &c_pos,
                                        double &out_W_virial)
{
    const int n = (int)pack.size();
    out_W_virial = 0.0;
    if(n <= 1) {return;}

    const double G_val = All.G;

    if(n <= ML_ISL_DIRECT_MAX) {
        /* Exact direct sum via Kokkos::parallel_for using GIZMO's native softening kernel. */
        const bool use_dev = ml_t1_ensure_scratch(n);
        double *rx_d = g_t1_rx, *m_d = g_t1_m, *h_d = g_t1_h, *a_d = g_t1_a;

        if(use_dev) {
            for(int i = 0; i < n; i++) {
                const Vec3<double> r = isl_min_image(Vec3<double>{pack[i].pos[0], pack[i].pos[1], pack[i].pos[2]}, c_pos);
                rx_d[3*i+0] = r[0]; rx_d[3*i+1] = r[1]; rx_d[3*i+2] = r[2];
                m_d[i] = pack[i].mass;
                h_d[i] = pack[i].h_soft;
            }
#ifdef PMGRID
            const double pm_asmth = All.Asmth[0];
#endif
            GIZMO_GPU_ENSURE_ALL_FRESH();
            Kokkos::parallel_for("ml_isl_direct_grav",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(0, n),
                KOKKOS_LAMBDA(const int i) {
                    const double xi = rx_d[3*i+0], yi = rx_d[3*i+1], zi = rx_d[3*i+2];
                    const double hi = h_d[i];
                    double ax = 0.0, ay = 0.0, az = 0.0;
                    for(int j = 0; j < n; j++) {
                        if(j == i) {continue;}
                        const double dx = rx_d[3*j+0] - xi;
                        const double dy = rx_d[3*j+1] - yi;
                        const double dz = rx_d[3*j+2] - zi;
                        const double r2 = dx*dx + dy*dy + dz*dz;
                        if(r2 <= 0.0) {continue;}
                        const double r = sqrt(r2);
                        const double h = (hi > h_d[j]) ? hi : h_d[j];
                        double fac;
                        if(r >= h) {
                            fac = m_d[j] / (r2 * r);
                        } else {
                            const double h_inv = 1.0 / h;
                            const double h3_inv = h_inv * h_inv * h_inv;
                            fac = m_d[j] * kernel_gravity(r * h_inv, h_inv, h3_inv, 1);
                        }
#ifdef PMGRID
                        if(pm_asmth > 0.0) {
                            const double u_pm = 0.5 * r / pm_asmth;
                            if(u_pm > 4.5) {fac = 0.0;}
                            else {fac *= (erfc(u_pm) + 1.1283791670955126 * u_pm * exp(-u_pm * u_pm));}
                        }
#endif
                        ax += dx * fac;
                        ay += dy * fac;
                        az += dz * fac;
                    }
                    a_d[3*i+0] = G_val * ax;
                    a_d[3*i+1] = G_val * ay;
                    a_d[3*i+2] = G_val * az;
                });
            Kokkos::fence("ml_isl_direct_grav");
            for(int i = 0; i < n; i++) {
                pack[i].acc_int[0] = a_d[3*i+0];
                pack[i].acc_int[1] = a_d[3*i+1];
                pack[i].acc_int[2] = a_d[3*i+2];
                out_W_virial += m_d[i] * (rx_d[3*i+0]*a_d[3*i+0] + rx_d[3*i+1]*a_d[3*i+1] + rx_d[3*i+2]*a_d[3*i+2]);
            }
            return;
        }

        /* Host fallback using the exact same direct pair softening kernel (never switches force law). */
        std::vector<Vec3<double>> rel(n);
        for(int i = 0; i < n; i++) {
            rel[i] = isl_min_image(Vec3<double>{pack[i].pos[0], pack[i].pos[1], pack[i].pos[2]}, c_pos);
        }
        for(int i = 0; i < n; i++) {
            double ax = 0.0, ay = 0.0, az = 0.0;
            for(int j = 0; j < n; j++) {
                if(j == i) {continue;}
                const double dx = rel[j][0] - rel[i][0];
                const double dy = rel[j][1] - rel[i][1];
                const double dz = rel[j][2] - rel[i][2];
                const double r2 = dx*dx + dy*dy + dz*dz;
                if(r2 <= 0.0) {continue;}
                const double r = sqrt(r2);
                const double h = (pack[i].h_soft > pack[j].h_soft) ? pack[i].h_soft : pack[j].h_soft;
                double fac;
                if(r >= h) {fac = pack[j].mass / (r2 * r);}
                else {
                    const double h_inv = 1.0 / h;
                    fac = pack[j].mass * kernel_gravity(r * h_inv, h_inv, h_inv*h_inv*h_inv, 1);
                }
#ifdef PMGRID
                if(All.Asmth[0] > 0.0) {
                    const double u_pm = 0.5 * r / All.Asmth[0];
                    if(u_pm > 4.5) {fac = 0.0;}
                    else {fac *= (erfc(u_pm) + 1.1283791670955126 * u_pm * exp(-u_pm * u_pm));}
                }
#endif
                ax += dx * fac; ay += dy * fac; az += dz * fac;
            }
            pack[i].acc_int[0] = G_val * ax;
            pack[i].acc_int[1] = G_val * ay;
            pack[i].acc_int[2] = G_val * az;
            out_W_virial += pack[i].mass * (rel[i][0]*pack[i].acc_int[0] + rel[i][1]*pack[i].acc_int[1] + rel[i][2]*pack[i].acc_int[2]);
        }
        return;
    }

    /* Fast O(n log n) enclosed-mass radial monopole field for large cores (n > ML_ISL_DIRECT_MAX). */
    std::vector<std::pair<double, int>> rad_idx(n);
    std::vector<Vec3<double>> rel(n);
    for(int i = 0; i < n; i++) {
        rel[i] = isl_min_image(Vec3<double>{pack[i].pos[0], pack[i].pos[1], pack[i].pos[2]}, c_pos);
        rad_idx[i] = {rel[i].norm(), i};
    }
    std::sort(rad_idx.begin(), rad_idx.end());
    double m_enc = 0.0;
    for(int k = 0; k < n; k++) {
        const int i = rad_idx[k].second;
        const double r = rad_idx[k].first;
        const double h = pack[i].h_soft;
        const double m_eff = m_enc + 0.5 * pack[i].mass;
        double fac = 0.0;
        if(r > 1.0e-12) {
            if(r >= h) {
                fac = -G_val * m_eff / (r * r * r);
            } else {
                const double h_inv = 1.0 / h;
                const double h3_inv = h_inv * h_inv * h_inv;
                fac = -G_val * m_eff * kernel_gravity(r * h_inv, h_inv, h3_inv, 1);
            }
        }
        pack[i].acc_int[0] = rel[i][0] * fac;
        pack[i].acc_int[1] = rel[i][1] * fac;
        pack[i].acc_int[2] = rel[i][2] * fac;
        out_W_virial += pack[i].mass * (rel[i][0]*pack[i].acc_int[0] + rel[i][1]*pack[i].acc_int[1] + rel[i][2]*pack[i].acc_int[2]);
        m_enc += pack[i].mass;
    }
}

/* Tier 1: Exact local-clock KDK integration of an island over [ti_open, ti_close]. */
static void solve_island_tier1_exact(std::vector<IslandMemberRec> &pack, const LocalIslandDesc &d)
{
    const int n = (int)pack.size();
    if(n <= 1 || d.ti_close <= d.ti_open) {return;}

    const Vec3<double> c_open{d.com_pos[0], d.com_pos[1], d.com_pos[2]};
    const Vec3<double> v_com{d.com_vel[0], d.com_vel[1], d.com_vel[2]};
    const double dD_tot = isl_table_factor(DriftTable, d.ti_open, d.ti_close);
    const Vec3<double> c_close = c_open + v_com * dD_tot;

    /* Move into translating CoM frame */
    std::vector<Vec3<double>> rx(n), rv(n);
    for(int i = 0; i < n; i++) {
        rx[i] = isl_min_image(Vec3<double>{pack[i].pos[0], pack[i].pos[1], pack[i].pos[2]}, c_open);
        rv[i] = Vec3<double>{pack[i].vel[0] - v_com[0], pack[i].vel[1] - v_com[1], pack[i].vel[2] - v_com[2]};
    }

    const double dt_phys = (All.ComovingIntegrationOn && All.Time > 0.0)
        ? fabs(dD_tot) * (All.Time * All.Time) : fabs(dD_tot);
    const long long dti_tot = d.ti_close - d.ti_open;
    double W_tmp = 0.0;
    /* Pack rel coords for compute_pack_internal_accel around origin */
    const Vec3<double> zero_c{0.0, 0.0, 0.0};
    for(int i = 0; i < n; i++) {
        pack[i].pos[0] = rx[i][0]; pack[i].pos[1] = rx[i][1]; pack[i].pos[2] = rx[i][2];
    }
    compute_pack_internal_accel(pack, zero_c, W_tmp);

    /* Stability bound: resolve both island tdyn and the fastest softened internal pair acceleration. */
    double dt_fast = 0.05 * d.tdyn;
    const double a_f = (All.ComovingIntegrationOn && All.Time > 0.0) ? All.Time : 1.0;
    for(int i = 0; i < n; i++) {
        const double am = sqrt(pack[i].acc_int[0]*pack[i].acc_int[0]
                             + pack[i].acc_int[1]*pack[i].acc_int[1]
                             + pack[i].acc_int[2]*pack[i].acc_int[2]);
        if(am > 1.0e-30) {
            const double dt_i = 0.5 * sqrt(2.0 * All.ErrTolIntAccuracy * (a_f * a_f * a_f)
                                           * std::max(pack[i].h_soft, 1.0e-12) / am);
            if(dt_i < dt_fast) {dt_fast = dt_i;}
        }
    }
    int nsub = (int)ceil(dt_phys / std::max(dt_fast, 1.0e-8));
    if(nsub < 8)   {nsub = 8;}
    if(nsub > 128) {nsub = 128;}

    const long long q_sub = dti_tot / nsub;
    const long long r_sub = dti_tot % nsub;
    for(int s = 0; s < nsub; s++) {
        const long long ti_a = d.ti_open + q_sub * s + (r_sub * s) / nsub;
        const long long ti_b = d.ti_open + q_sub * (s + 1) + (r_sub * (s + 1)) / nsub;
        const double dD = isl_table_factor(DriftTable, ti_a, ti_b);
        const double dK = isl_table_factor(GravKickTable, ti_a, ti_b);
        for(int i = 0; i < n; i++) {
            rv[i][0] += pack[i].acc_int[0] * (0.5 * dK);
            rv[i][1] += pack[i].acc_int[1] * (0.5 * dK);
            rv[i][2] += pack[i].acc_int[2] * (0.5 * dK);
            rx[i][0] += rv[i][0] * dD;
            rx[i][1] += rv[i][1] * dD;
            rx[i][2] += rv[i][2] * dD;
            pack[i].pos[0] = rx[i][0]; pack[i].pos[1] = rx[i][1]; pack[i].pos[2] = rx[i][2];
        }
        compute_pack_internal_accel(pack, zero_c, W_tmp);
        for(int i = 0; i < n; i++) {
            rv[i][0] += pack[i].acc_int[0] * (0.5 * dK);
            rv[i][1] += pack[i].acc_int[1] * (0.5 * dK);
            rv[i][2] += pack[i].acc_int[2] * (0.5 * dK);
        }
    }

    /* Restore exact internal CoM = 0 and internal momentum = 0, then return to lab frame */
    Vec3<double> xm{0,0,0}, vm{0,0,0};
    double M_tot = 0.0;
    for(int i = 0; i < n; i++) {
        xm += rx[i] * pack[i].mass;
        vm += rv[i] * pack[i].mass;
        M_tot += pack[i].mass;
    }
    if(M_tot > 0.0) {xm *= (1.0 / M_tot); vm *= (1.0 / M_tot);}
    /* Preserve exact internal kinetic energy when zeroing finite-N CoM velocity drift vm
     * (prevents O(1/N) artificial cooling/contraction over many Tier-2 windows in N~200 clusters). */
    double T_centered = 0.0;
    for(int i = 0; i < n; i++) {
        const Vec3<double> dv = rv[i] - vm;
        T_centered += pack[i].mass * dv.norm_sq();
    }
    const double dT_cm = M_tot * vm.norm_sq();
    const double v_scale = (T_centered > 1.0e-30 && dT_cm > 0.0)
        ? std::min(1.05, sqrt(1.0 + dT_cm / T_centered)) : 1.0;
    for(int i = 0; i < n; i++) {
        Vec3<double> pf = c_close + (rx[i] - xm);
#ifdef BOX_PERIODIC
        pf[0] = isl_box_wrap_1d(pf[0], boxSize_X);
        pf[1] = isl_box_wrap_1d(pf[1], boxSize_Y);
        pf[2] = isl_box_wrap_1d(pf[2], boxSize_Z);
#endif
        pack[i].pos[0] = pf[0]; pack[i].pos[1] = pf[1]; pack[i].pos[2] = pf[2];
        pack[i].vel[0] = v_com[0] + v_scale * (rv[i][0] - vm[0]);
        pack[i].vel[1] = v_com[1] + v_scale * (rv[i][1] - vm[1]);
        pack[i].vel[2] = v_com[2] + v_scale * (rv[i][2] - vm[2]);
    }
}

/* Evaluate EXACT curl-free conservative smooth local acceleration model:
 *   Phi(x) = -sum_{b=0..4} c_b / sqrt(r^2 + s_b^2) - 0.5 * f(r) * (x^T Q x),  f(r) = 1 / (1 + r^2 / r_cut^2)
 *   a(x) = -grad Phi(x) = -sum_b c_b x / (r^2 + s_b^2)^{3/2} + f(r) Q x - (f(r)^2 / r_cut^2) (x^T Q x) x.
 * Including the radial taper derivative guarantees curl(a) == 0 identically (zero symplectic drift/contraction). */
static inline Vec3<double> eval_smooth_accel(const LocalIslandDesc &d, const Vec3<double> &x)
{
    const double r2 = x[0]*x[0] + x[1]*x[1] + x[2]*x[2];
    double rad_fac = 0.0;
    for(int b = 0; b < 5; b++) {
        if(d.phi_c[b] <= 0.0) {continue;}
        const double d2 = r2 + d.phi_s[b] * d.phi_s[b];
        rad_fac -= d.phi_c[b] / (d2 * sqrt(d2));
    }
    const double r_cut = std::max(1.0e-5, 3.0 * d.r50);
    const double inv_rc2 = 1.0 / (r_cut * r_cut);
    const double q_tap = 1.0 / (1.0 + r2 * inv_rc2);
    const double Qx0 = d.phi_Q[0]*x[0] + d.phi_Q[3]*x[1] + d.phi_Q[4]*x[2];
    const double Qx1 = d.phi_Q[3]*x[0] + d.phi_Q[1]*x[1] + d.phi_Q[5]*x[2];
    const double Qx2 = d.phi_Q[4]*x[0] + d.phi_Q[5]*x[1] + d.phi_Q[2]*x[2];
    const double xQx = x[0]*Qx0 + x[1]*Qx1 + x[2]*Qx2;
    const double rad_tot = rad_fac - (q_tap * q_tap * inv_rc2) * xQx;
    return Vec3<double>{rad_tot * x[0] + q_tap * Qx0,
                        rad_tot * x[1] + q_tap * Qx1,
                        rad_tot * x[2] + q_tap * Qx2};
}

/* Solve 11x11 symmetric regularized linear system A*theta = rhs via partial pivoting. */
static bool solve_11x11(double A[11][11], double rhs[11], double theta[11])
{
    double M[11][12];
    for(int i = 0; i < 11; i++) {
        const double ridge = 1.0e-3 * std::max(A[i][i], 1.0e-12);
        for(int j = 0; j < 11; j++) {M[i][j] = A[i][j] + ((i == j) ? ridge : 0.0);}
        M[i][11] = rhs[i];
    }
    for(int col = 0; col < 11; col++) {
        int piv = col;
        double best = fabs(M[col][col]);
        for(int r = col + 1; r < 11; r++) {
            if(fabs(M[r][col]) > best) {best = fabs(M[r][col]); piv = r;}
        }
        if(!(best > 1.0e-30)) {return false;}
        if(piv != col) {
            for(int j = col; j < 12; j++) {std::swap(M[col][j], M[piv][j]);}
        }
        const double inv_p = 1.0 / M[col][col];
        for(int r = col + 1; r < 11; r++) {
            const double f = M[r][col] * inv_p;
            for(int j = col + 1; j < 12; j++) {M[r][j] -= f * M[col][j];}
        }
    }
    for(int i = 10; i >= 0; i--) {
        double s = M[i][11];
        for(int j = i + 1; j < 11; j++) {s -= M[i][j] * theta[j];}
        theta[i] = s / M[i][i];
        if(!std::isfinite(theta[i])) {return false;}
    }
    return true;
}

/* Distributed O(N_loc) fit of 5-knot non-negative radial + tapered quadrupole local potential
 * directly to GIZMO's GravAccel across all MPI ranks (zero gather/scatter; 1 MPI_Allreduce of 77 doubles). */
static double fit_island_smooth_potential(LocalIslandDesc &d, const std::vector<int> &loc_idx,
                                          double &out_W_vir, double &out_T_kin, bool &out_fit_ok)
{
    out_fit_ok = false;
    static constexpr double kKnotMult[5] = {0.15, 0.40, 1.00, 2.50, 6.00};
    for(int b = 0; b < 5; b++) {d.phi_s[b] = std::max(1.0e-6, kKnotMult[b] * d.r50);}
    d.phi_s[5] = 1.0; d.phi_c[5] = 0.0;

    /* 1. Compute global CoM position, velocity, and mass-weighted mean GravAccel (a_com). */
    double loc_com[10] = {0.0}, glob_com[10] = {0.0};
    const Vec3<double> ref{d.com_pos[0], d.com_pos[1], d.com_pos[2]};
    for(int i : loc_idx) {
        const double m = P[i].Mass;
        const Vec3<double> dp = isl_min_image(P[i].Pos, ref);
        loc_com[0] += m;
        for(int q = 0; q < 3; q++) {
            loc_com[1 + q] += m * dp[q];
            loc_com[4 + q] += m * P[i].Vel[q];
            loc_com[7 + q] += m * P[i].GravAccel[q];
        }
    }
    MPI_Allreduce(loc_com, glob_com, 10, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if(!(glob_com[0] > 0.0)) {out_W_vir = 0.0; out_T_kin = 0.0; d.force_resid = 9.99; return 9.99;}
    d.mass = glob_com[0];
    for(int q = 0; q < 3; q++) {
        double cp_q = ref[q] + glob_com[1 + q] / d.mass;
#ifdef BOX_PERIODIC
        const double boxL[3] = {boxSize_X, boxSize_Y, boxSize_Z};
        cp_q = isl_box_wrap_1d(cp_q, boxL[q]);
#endif
        d.com_pos[q] = cp_q;
        d.com_vel[q] = glob_com[4 + q] / d.mass;
        d.com_acc[q] = glob_com[7 + q] / d.mass;
    }

    const Vec3<double> cp{d.com_pos[0], d.com_pos[1], d.com_pos[2]};
    const Vec3<double> cv{d.com_vel[0], d.com_vel[1], d.com_vel[2]};
    const Vec3<double> ca{d.com_acc[0], d.com_acc[1], d.com_acc[2]};

    /* Refresh true mass-weighted median radius r50 via a 64-bin log-radial mass histogram
     * (1 MPI_Allreduce, O(N_loc)) so knots, tdyn, and reporting always use actual r50. */
    constexpr int N_R_BINS = 64;
    const double r_floor = std::max(1.0e-6, 0.25 * d.h_soft);
    const double r_ref_lo = std::max(r_floor, 0.02 * std::max(d.r50, 1.0e-5));
    const double r_ref_hi = std::max(r_ref_lo * 100.0, 50.0 * std::max(d.r50, 1.0e-5));
    const double lr_lo = log(r_ref_lo);
    const double inv_dlr = (double)N_R_BINS / log(r_ref_hi / r_ref_lo);
    double loc_rh[N_R_BINS] = {0.0}, glob_rh[N_R_BINS] = {0.0};
    for(int i : loc_idx) {
        const double r = std::max(isl_min_image(P[i].Pos, cp).norm(), r_floor);
        int b = (int)floor((log(r) - lr_lo) * inv_dlr);
        if(b < 0) {b = 0;}
        if(b >= N_R_BINS) {b = N_R_BINS - 1;}
        loc_rh[b] += P[i].Mass;
    }
    MPI_Allreduce(loc_rh, glob_rh, N_R_BINS, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    double mc_r = 0.0, r_med = d.r50;
    for(int b = 0; b < N_R_BINS; b++) {
        if(mc_r + glob_rh[b] >= 0.5 * d.mass) {
            const double frac = (glob_rh[b] > 0.0) ? ((0.5 * d.mass - mc_r) / glob_rh[b]) : 0.5;
            r_med = exp(lr_lo + ((double)b + std::max(0.0, std::min(1.0, frac))) / inv_dlr);
            break;
        }
        mc_r += glob_rh[b];
    }
    if(std::isfinite(r_med) && r_med > 1.0e-6) {
        d.r50 = std::max(1.0e-5, r_med);
        for(int b = 0; b < 5; b++) {d.phi_s[b] = std::max(1.0e-6, kKnotMult[b] * d.r50);}
    }

    /* 2. Accumulate dimensionless O(1) 11x11 normal equations (upper triangle = 66 + rhs = 11 => 77 doubles). */
    const double inv_r50 = 1.0 / std::max(d.r50, 1.0e-6);
    const double r_cut = std::max(1.0e-5, 3.0 * d.r50);
    const double inv_rc2 = 1.0 / (r_cut * r_cut);
    double loc_ls[77] = {0.0}, glob_ls[77] = {0.0};
    double loc_wt[2] = {0.0, 0.0}, glob_wt[2] = {0.0, 0.0};
    for(int i : loc_idx) {
        const double m = P[i].Mass;
        const Vec3<double> x = isl_min_image(P[i].Pos, cp);
        const Vec3<double> v = P[i].Vel - cv;
        const Vec3<double> y = P[i].GravAccel - ca;
        loc_wt[0] += m * (x[0]*y[0] + x[1]*y[1] + x[2]*y[2]);
        loc_wt[1] += 0.5 * m * v.norm_sq();

        const double r2 = x.norm_sq();
        double Bx[11], By[11], Bz[11];
        for(int b = 0; b < 5; b++) {
            const double s2 = d.phi_s[b] * d.phi_s[b];
            const double d2 = r2 + s2;
            const double f = -s2 / (d2 * sqrt(d2));
            Bx[b] = f * x[0]; By[b] = f * x[1]; Bz[b] = f * x[2];
        }
        /* Exact conservative gradient basis for Phi_quad = -0.5 * f(r) * (x^T Q x) */
        const double q_tap = 1.0 / (1.0 + r2 * inv_rc2);
        const double t_sc = q_tap * inv_r50;
        const double g_sc = (q_tap * q_tap * inv_rc2) * inv_r50;
        const double x0 = x[0], x1 = x[1], x2 = x[2];
        const double c00 = g_sc * x0 * x0, c11 = g_sc * x1 * x1, c22 = g_sc * x2 * x2;
        const double c01 = 2.0 * g_sc * x0 * x1, c02 = 2.0 * g_sc * x0 * x2, c12 = 2.0 * g_sc * x1 * x2;
        Bx[5] = t_sc*x0 - c00*x0;  By[5] =          - c00*x1;  Bz[5] =          - c00*x2;
        Bx[6] =         - c11*x0;  By[6] = t_sc*x1  - c11*x1;  Bz[6] =          - c11*x2;
        Bx[7] =         - c22*x0;  By[7] =          - c22*x1;  Bz[7] = t_sc*x2  - c22*x2;
        Bx[8] = t_sc*x1 - c01*x0;  By[8] = t_sc*x0  - c01*x1;  Bz[8] =          - c01*x2;
        Bx[9] = t_sc*x2 - c02*x0;  By[9] =          - c02*x1;  Bz[9] = t_sc*x0  - c02*x2;
        Bx[10]=         - c12*x0;  By[10]= t_sc*x2  - c12*x1;  Bz[10]= t_sc*x1  - c12*x2;

        int off = 0;
        for(int p = 0; p < 11; p++) {
            loc_ls[66 + p] += m * (Bx[p]*y[0] + By[p]*y[1] + Bz[p]*y[2]);
            for(int q = p; q < 11; q++) {
                loc_ls[off++] += m * (Bx[p]*Bx[q] + By[p]*By[q] + Bz[p]*Bz[q]);
            }
        }
    }
    MPI_Allreduce(loc_ls, glob_ls, 77, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(loc_wt, glob_wt, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    out_W_vir = glob_wt[0];
    out_T_kin = glob_wt[1];

    double A[11][11], rhs[11], theta[11];
    int off = 0;
    for(int p = 0; p < 11; p++) {
        rhs[p] = glob_ls[66 + p];
        for(int q = p; q < 11; q++) {A[p][q] = A[q][p] = glob_ls[off++];}
    }
    /* Exact active-set NNLS for radial weights theta[0..4] >= 0 (plus unconstrained tapered Q[5..10]):
     * if any radial knot goes negative, deactivate the most negative knot and re-solve (<= 5 iterations). */
    bool active_knot[5] = {true, true, true, true, true};
    memset(theta, 0, sizeof(theta));
    bool solved = false;
    for(int iter = 0; iter < 5; iter++) {
        double A_sub[11][11], rhs_sub[11];
        for(int p = 0; p < 11; p++) {
            const bool act_p = (p >= 5) || active_knot[p];
            rhs_sub[p] = act_p ? rhs[p] : 0.0;
            for(int q = 0; q < 11; q++) {
                const bool act_q = (q >= 5) || active_knot[q];
                if(act_p && act_q) {A_sub[p][q] = A[p][q];}
                else {A_sub[p][q] = (p == q) ? 1.0 : 0.0;}
            }
        }
        if(!solve_11x11(A_sub, rhs_sub, theta)) {break;}
        int worst = -1;
        double worst_val = 0.0;
        for(int b = 0; b < 5; b++) {
            if(active_knot[b] && theta[b] < worst_val) {worst_val = theta[b]; worst = b;}
        }
        if(worst < 0) {solved = true; break;}
        active_knot[worst] = false;
    }
    if(!solved) {
        memset(d.phi_c, 0, sizeof(d.phi_c));
        memset(d.phi_Q, 0, sizeof(d.phi_Q));
        d.force_resid = 9.99;
        return 9.99;
    }
    for(int b = 0; b < 5; b++) {
        d.phi_c[b] = active_knot[b] ? (theta[b] * (d.phi_s[b] * d.phi_s[b])) : 0.0;
    }
    for(int b = 0; b < 6; b++) {
        d.phi_Q[b] = theta[5 + b] * inv_r50;
    }

    /* 3. Evaluate robust mass-weighted relative L1 force residual against GIZMO's GravAccel
     *    (resistant to 1-2 close binary pairs in N~200 clusters while catching true tidal/clumpy error). */
    double loc_res[2] = {0.0, 0.0}, glob_res[2] = {0.0, 0.0};
    for(int i : loc_idx) {
        const double m = P[i].Mass;
        const Vec3<double> x = isl_min_image(P[i].Pos, cp);
        const Vec3<double> y = P[i].GravAccel - ca;
        const Vec3<double> yp = eval_smooth_accel(d, x);
        const double ym = y.norm();
        const double em = std::min((y - yp).norm(), 2.0 * ym);
        loc_res[0] += m * em;
        loc_res[1] += m * ym;
    }
    MPI_Allreduce(loc_res, glob_res, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if(glob_res[1] > 1.0e-30 && std::isfinite(glob_res[0])) {
        d.force_resid = glob_res[0] / glob_res[1];
        out_fit_ok = std::isfinite(d.force_resid);
    } else {
        d.force_resid = 9.99;
        out_fit_ok = false;
    }
    return d.force_resid;
}

/* Maximum stable physical KDK substep for the fitted smooth local potential Phi_k(x):
 * central curvature omega_max^2 = a^{-3} * (sum_b c_b / s_b^3 + ||Q||_F) -> dt_stab = 0.25 / omega_max
 * guarantees omega_max^2 * dD * dK <= 0.0625 << 4 (unconditional symplectic stability). */
static inline double smooth_model_dt_stab(const LocalIslandDesc &d)
{
    double curv = 0.0;
    for(int b = 0; b < 5; b++) {
        if(d.phi_c[b] > 0.0 && d.phi_s[b] > 1.0e-12) {
            curv += d.phi_c[b] / (d.phi_s[b] * d.phi_s[b] * d.phi_s[b]);
        }
    }
    const double q_frob = sqrt(d.phi_Q[0]*d.phi_Q[0] + d.phi_Q[1]*d.phi_Q[1] + d.phi_Q[2]*d.phi_Q[2]
                             + 2.0*(d.phi_Q[3]*d.phi_Q[3] + d.phi_Q[4]*d.phi_Q[4] + d.phi_Q[5]*d.phi_Q[5]));
    curv += q_frob;
    const double a_f = (All.ComovingIntegrationOn && All.Time > 0.0) ? All.Time : 1.0;
    const double omega_max = sqrt(std::max(curv / (a_f * a_f * a_f), 1.0e-30));
    return 0.25 / omega_max;
}

/* Tier 2 (pack variant, for paired Tier-1/Tier-2 advisor training and mid-window snapshots):
 * True 3D symplectic KDK leapfrog in the fitted curl-free smooth local potential Phi_k(x),
 * subtracting the mass-weighted mean model acceleration at every subkick so internal linear
 * momentum is conserved identically (vm == 0) with zero secular cooling or endpoint rescaling. */
static void solve_island_tier2_phase(std::vector<IslandMemberRec> &pack, const LocalIslandDesc &d)
{
    const int n = (int)pack.size();
    if(n <= 1 || d.ti_close <= d.ti_open) {return;}

    const Vec3<double> c_open{d.com_pos[0], d.com_pos[1], d.com_pos[2]};
    const Vec3<double> v_com{d.com_vel[0], d.com_vel[1], d.com_vel[2]};
    const double dD_tot = isl_table_factor(DriftTable, d.ti_open, d.ti_close);
    const Vec3<double> c_close = c_open + v_com * dD_tot;

    const double dt_phys = (All.ComovingIntegrationOn && All.Time > 0.0)
        ? fabs(dD_tot) * (All.Time * All.Time) : fabs(dD_tot);
    const double dt_sub_lim = std::min(0.06 * d.tdyn, smooth_model_dt_stab(d));
    int nsub = (int)ceil(dt_phys / std::max(dt_sub_lim, 1.0e-8));
    if(nsub < 8)  {nsub = 8;}
    if(nsub > 64) {nsub = 64;}

    const long long dti_tot = d.ti_close - d.ti_open;
    const long long q_sub = dti_tot / nsub;
    const long long r_sub = dti_tot % nsub;

    std::vector<Vec3<double>> rx(n), rv(n), ra(n);
    double M_tot = 0.0;
    for(int i = 0; i < n; i++) {
        rx[i] = isl_min_image(Vec3<double>{pack[i].pos[0], pack[i].pos[1], pack[i].pos[2]}, c_open);
        rv[i] = Vec3<double>{pack[i].vel[0] - v_com[0], pack[i].vel[1] - v_com[1], pack[i].vel[2] - v_com[2]};
        M_tot += pack[i].mass;
    }
    auto eval_zero_mean_accel = [&]() {
        Vec3<double> am{0,0,0};
        for(int i = 0; i < n; i++) {
            ra[i] = eval_smooth_accel(d, rx[i]);
            am += ra[i] * pack[i].mass;
        }
        if(M_tot > 0.0) {
            am *= (1.0 / M_tot);
            for(int i = 0; i < n; i++) {ra[i] -= am;}
        }
    };
    eval_zero_mean_accel();
    for(int s = 0; s < nsub; s++) {
        const long long ti_a = d.ti_open + q_sub * s + (r_sub * s) / nsub;
        const long long ti_b = d.ti_open + q_sub * (s + 1) + (r_sub * (s + 1)) / nsub;
        const double dD = isl_table_factor(DriftTable, ti_a, ti_b);
        const double dK = isl_table_factor(GravKickTable, ti_a, ti_b);
        for(int i = 0; i < n; i++) {
            rv[i] += ra[i] * (0.5 * dK);
            rx[i] += rv[i] * dD;
        }
        eval_zero_mean_accel();
        for(int i = 0; i < n; i++) {
            rv[i] += ra[i] * (0.5 * dK);
        }
    }
    Vec3<double> xm{0,0,0}, vm{0,0,0};
    for(int i = 0; i < n; i++) {
        xm += rx[i] * pack[i].mass;
        vm += rv[i] * pack[i].mass;
    }
    if(M_tot > 0.0) {xm *= (1.0 / M_tot); vm *= (1.0 / M_tot);}
    for(int i = 0; i < n; i++) {
        Vec3<double> pf = c_close + (rx[i] - xm);
#ifdef BOX_PERIODIC
        pf[0] = isl_box_wrap_1d(pf[0], boxSize_X);
        pf[1] = isl_box_wrap_1d(pf[1], boxSize_Y);
        pf[2] = isl_box_wrap_1d(pf[2], boxSize_Z);
#endif
        pack[i].pos[0] = pf[0]; pack[i].pos[1] = pf[1]; pack[i].pos[2] = pf[2];
        pack[i].vel[0] = v_com[0] + (rv[i][0] - vm[0]);
        pack[i].vel[1] = v_com[1] + (rv[i][1] - vm[1]);
        pack[i].vel[2] = v_com[2] + (rv[i][2] - vm[2]);
    }
}

enum SmoothKdkMode
{
    SMOOTH_KDK_SNAPSHOT = 0,     /* write (pf, vf) temporarily for snapshot; no dp/Ti_current touch */
    SMOOTH_KDK_OPEN_CHORD = 1,   /* at ti_open: pre-solve to d.ti_close and set chord drift velocity */
    SMOOTH_KDK_CLOSE_COMMIT = 2  /* at ti_close: check chord residual, snap Pos, restore vf & dp */
};

/* Batched distributed O(N_loc) Tier-2 smooth-potential KDK integrator (ZERO gather/scatter,
 * 1 MPI_Allreduce per substep across ALL simultaneously opening/closing islands):
 * advances local island members directly from ML_AnchorPos/Vel over [ti_open, t_end],
 * subtracting global mass-weighted mean model acceleration at every subkick (exact vm == 0). */
static double solve_islands_smooth_kdk_batched(const std::vector<int> &isl_indices,
                                               const std::vector<std::vector<int>> &due_loc,
                                               long long ti_target, SmoothKdkMode mode,
                                               std::vector<int> *dirty_out)
{
    const int K = (int)isl_indices.size();
    if(K <= 0) {return 0.0;}

    struct BatchIsl {
        const LocalIslandDesc *d;
        const std::vector<int> *loc;
        Vec3<double> c_open, v_com, c_close;
        int nsub;
        long long t_end, dti_tot, q_sub, r_sub;
        double dD_tot;
        double inv_M;
        std::vector<Vec3<double>> rx, rv, ra;
    };
    std::vector<BatchIsl> B(K);
    std::vector<double> loc_M(K, 0.0), glob_M(K, 0.0);
    int max_nsub = 0;

    for(int bi = 0; bi < K; bi++) {
        const int k = isl_indices[bi];
        const LocalIslandDesc &d = g_isl.islands[k];
        B[bi].d = &d;
        B[bi].loc = &due_loc[k];
        B[bi].c_open = Vec3<double>{d.com_pos[0], d.com_pos[1], d.com_pos[2]};
        B[bi].v_com  = Vec3<double>{d.com_vel[0], d.com_vel[1], d.com_vel[2]};
        const long long t_end = (mode == SMOOTH_KDK_OPEN_CHORD) ? d.ti_close : ti_target;
        B[bi].t_end = t_end;
        if(t_end <= d.ti_open) {
            B[bi].nsub = 0;
            B[bi].dD_tot = 0.0;
            B[bi].c_close = B[bi].c_open;
            continue;
        }
        /* Use GIZMO's exact get_drift_factor_undilated() so chord drift matches drift_particle_impl() to roundoff. */
        const double dD_tot = get_drift_factor_undilated((integertime)d.ti_open, (integertime)t_end);
        B[bi].dD_tot = dD_tot;
        B[bi].c_close = B[bi].c_open + B[bi].v_com * dD_tot;
        /* Evaluate scale factor at d.ti_open so OPEN_CHORD and CLOSE_COMMIT choose the exact same nsub. */
        const double a_open = All.ComovingIntegrationOn
            ? (All.TimeBegin * exp((double)d.ti_open * All.Timebase_interval)) : 1.0;
        const double dt_phys = (All.ComovingIntegrationOn && a_open > 0.0)
            ? fabs(dD_tot) * (a_open * a_open) : fabs(dD_tot);
        const double dt_sub_lim = std::min(0.06 * d.tdyn, smooth_model_dt_stab(d));
        int nsub = (int)ceil(dt_phys / std::max(dt_sub_lim, 1.0e-8));
        const int nsub_floor = (d.n_members > ML_ISL_DIRECT_MAX) ? 32 : 8;
        if(nsub < nsub_floor) {nsub = nsub_floor;}
        if(nsub > 64) {nsub = 64;}
        B[bi].nsub = nsub;
        if(nsub > max_nsub) {max_nsub = nsub;}
        B[bi].dti_tot = t_end - d.ti_open;
        B[bi].q_sub   = B[bi].dti_tot / nsub;
        B[bi].r_sub   = B[bi].dti_tot % nsub;

        const size_t nloc = due_loc[k].size();
        B[bi].rx.resize(nloc); B[bi].rv.resize(nloc); B[bi].ra.resize(nloc);
        for(size_t m = 0; m < nloc; m++) {
            const int i = due_loc[k][m];
            B[bi].rx[m] = isl_min_image(P[i].ML_AnchorPos, B[bi].c_open);
            B[bi].rv[m] = P[i].ML_AnchorVel - B[bi].v_com;
            loc_M[bi] += P[i].Mass;
        }
    }
    if(max_nsub <= 0) {return 0.0;}

    MPI_Allreduce(loc_M.data(), glob_M.data(), K, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    for(int bi = 0; bi < K; bi++) {
        B[bi].inv_M = (glob_M[bi] > 0.0) ? (1.0 / glob_M[bi]) : 0.0;
    }

    std::vector<double> loc_a(3 * K, 0.0), glob_a(3 * K, 0.0);
    auto eval_zero_mean_all = [&](int step_idx) {
        std::fill(loc_a.begin(), loc_a.end(), 0.0);
        for(int bi = 0; bi < K; bi++) {
            if(step_idx >= B[bi].nsub) {continue;}
            const LocalIslandDesc &d = *B[bi].d;
            const auto &loc = *B[bi].loc;
            const size_t nloc = loc.size();
            double ax = 0.0, ay = 0.0, az = 0.0;
            for(size_t m = 0; m < nloc; m++) {
                B[bi].ra[m] = eval_smooth_accel(d, B[bi].rx[m]);
                const double pm = P[loc[m]].Mass;
                ax += pm * B[bi].ra[m][0]; ay += pm * B[bi].ra[m][1]; az += pm * B[bi].ra[m][2];
            }
            loc_a[3*bi+0] = ax; loc_a[3*bi+1] = ay; loc_a[3*bi+2] = az;
        }
        MPI_Allreduce(loc_a.data(), glob_a.data(), 3 * K, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        for(int bi = 0; bi < K; bi++) {
            if(step_idx >= B[bi].nsub) {continue;}
            const Vec3<double> am{glob_a[3*bi+0] * B[bi].inv_M,
                                  glob_a[3*bi+1] * B[bi].inv_M,
                                  glob_a[3*bi+2] * B[bi].inv_M};
            const size_t nloc = B[bi].loc->size();
            for(size_t m = 0; m < nloc; m++) {B[bi].ra[m] -= am;}
        }
    };

    eval_zero_mean_all(0);
    for(int s = 0; s < max_nsub; s++) {
        for(int bi = 0; bi < K; bi++) {
            if(s >= B[bi].nsub) {continue;}
            const LocalIslandDesc &d = *B[bi].d;
            const long long ti_a = d.ti_open + B[bi].q_sub * s + (B[bi].r_sub * s) / B[bi].nsub;
            const long long ti_b = d.ti_open + B[bi].q_sub * (s + 1) + (B[bi].r_sub * (s + 1)) / B[bi].nsub;
            const double dD = isl_table_factor(DriftTable, ti_a, ti_b);
            const double dK = isl_table_factor(GravKickTable, ti_a, ti_b);
            const size_t nloc = B[bi].loc->size();
            for(size_t m = 0; m < nloc; m++) {
                B[bi].rv[m] += B[bi].ra[m] * (0.5 * dK);
                B[bi].rx[m] += B[bi].rv[m] * dD;
            }
        }
        eval_zero_mean_all(s);
        for(int bi = 0; bi < K; bi++) {
            if(s >= B[bi].nsub) {continue;}
            const LocalIslandDesc &d = *B[bi].d;
            const long long ti_a = d.ti_open + B[bi].q_sub * s + (B[bi].r_sub * s) / B[bi].nsub;
            const long long ti_b = d.ti_open + B[bi].q_sub * (s + 1) + (B[bi].r_sub * (s + 1)) / B[bi].nsub;
            const double dK = isl_table_factor(GravKickTable, ti_a, ti_b);
            const size_t nloc = B[bi].loc->size();
            for(size_t m = 0; m < nloc; m++) {
                B[bi].rv[m] += B[bi].ra[m] * (0.5 * dK);
            }
        }
    }

    std::vector<double> loc_cm(6 * K, 0.0), glob_cm(6 * K, 0.0);
    for(int bi = 0; bi < K; bi++) {
        if(B[bi].nsub <= 0) {continue;}
        const auto &loc = *B[bi].loc;
        const size_t nloc = loc.size();
        for(size_t m = 0; m < nloc; m++) {
            const double pm = P[loc[m]].Mass;
            for(int q = 0; q < 3; q++) {
                loc_cm[6*bi + q]     += pm * B[bi].rx[m][q];
                loc_cm[6*bi + 3 + q] += pm * B[bi].rv[m][q];
            }
        }
    }
    MPI_Allreduce(loc_cm.data(), glob_cm.data(), 6 * K, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    double loc_max_dx_ratio = 0.0;
    for(int bi = 0; bi < K; bi++) {
        if(B[bi].nsub <= 0) {continue;}
        const Vec3<double> xm{glob_cm[6*bi+0]*B[bi].inv_M, glob_cm[6*bi+1]*B[bi].inv_M, glob_cm[6*bi+2]*B[bi].inv_M};
        const Vec3<double> vm{glob_cm[6*bi+3]*B[bi].inv_M, glob_cm[6*bi+4]*B[bi].inv_M, glob_cm[6*bi+5]*B[bi].inv_M};
        const auto &loc = *B[bi].loc;
        const size_t nloc = loc.size();
        const double inv_dD = (B[bi].dD_tot > 0.0) ? (1.0 / B[bi].dD_tot) : 0.0;
        for(size_t m = 0; m < nloc; m++) {
            const int i = loc[m];
            Vec3<double> pf = B[bi].c_close + (B[bi].rx[m] - xm);
#ifdef BOX_PERIODIC
            pf[0] = isl_box_wrap_1d(pf[0], boxSize_X);
            pf[1] = isl_box_wrap_1d(pf[1], boxSize_Y);
            pf[2] = isl_box_wrap_1d(pf[2], boxSize_Z);
#endif
            const Vec3<double> vf = B[bi].v_com + (B[bi].rv[m] - vm);
            if(mode == SMOOTH_KDK_OPEN_CHORD) {
                /* Set chord velocity so GIZMO's ordinary drift + force_update_tree carry both
                 * P[i].Pos and every tree node CoM continuously to pf at d.ti_close (zero jump!). */
                const Vec3<double> v_drift = (inv_dD > 0.0)
                    ? (isl_min_image(pf, P[i].ML_AnchorPos) * inv_dD) : B[bi].v_com;
                P[i].dp += (v_drift - P[i].Vel) * P[i].Mass;
                P[i].Vel = v_drift;
                g_isl_open_dp_idx.push_back(i);
            } else if(mode == SMOOTH_KDK_CLOSE_COMMIT) {
                const double dx_res = isl_min_image(pf, P[i].Pos).norm();
                const double h_i = std::max(1.0e-12, ForceSoftening_KernelRadius(i));
                const double ratio = dx_res / h_i;
                if(ratio > loc_max_dx_ratio) {loc_max_dx_ratio = ratio;}
                P[i].dp += (vf - P[i].Vel) * P[i].Mass;
                P[i].Pos = pf;
                P[i].Vel = vf;
                P[i].Ti_current = All.Ti_Current;
#ifdef ADAPTIVE_TREEFORCE_UPDATE
                P[i].time_since_last_treeforce = 1.0e30;
#endif
                g_isl_close_dp_idx.push_back(i);
                if(dirty_out) {dirty_out->push_back(i);}
            } else {
                P[i].Pos = pf;
                P[i].Vel = vf;
            }
        }
    }
    return loc_max_dx_ratio;
}

/* Single-island wrapper (used for mid-window snapshot materialization). */
static void solve_island_smooth_kdk_local(const LocalIslandDesc &d, const std::vector<int> &loc_idx,
                                          long long ti_target)
{
    const int k = (int)d.island_id - 1;
    if(k < 0 || k >= g_isl.n_islands) {return;}
    std::vector<int> one = {k};
    std::vector<std::vector<int>> due(g_isl.n_islands);
    due[k] = loc_idx;
    solve_islands_smooth_kdk_batched(one, due, ti_target, SMOOTH_KDK_SNAPSHOT, nullptr);
}

/* Gather all members of island_id across MPI ranks to owner_rank using MPI_Gatherv. */
static void gather_island_members(unsigned int island_id, unsigned int gen, int owner_rank,
                                  bool use_anchors, std::vector<IslandMemberRec> &pack_out,
                                  std::vector<int> &local_indices)
{
    local_indices.clear();
    std::vector<IslandMemberRec> loc_buf;
    ensure_local_index_cache();
    if(island_id > 0u && (int)island_id <= g_isl.n_islands) {
        const auto &cached = g_idx_cache.members[island_id - 1];
        loc_buf.reserve(cached.size());
        local_indices.reserve(cached.size());
        for(int i : cached) {
            if(i >= 0 && i < NumPart && P[i].Mass > 0.0 && P[i].ML_IslandID == island_id && P[i].ML_IslandGen == gen) {
                IslandMemberRec r = {};
                const Vec3<double> &p = use_anchors ? P[i].ML_AnchorPos : P[i].Pos;
                const Vec3<double> &v = use_anchors ? P[i].ML_AnchorVel : P[i].Vel;
                r.pos[0] = p[0]; r.pos[1] = p[1]; r.pos[2] = p[2];
                r.vel[0] = v[0]; r.vel[1] = v[1]; r.vel[2] = v[2];
                r.mass   = P[i].Mass;
                r.h_soft = All.ForceSoftening[P[i].Type];
                r.origin_rank = ThisTask;
                r.local_idx   = i;
                loc_buf.push_back(r);
                local_indices.push_back(i);
            }
        }
    }

    int loc_n = (int)loc_buf.size();
    std::vector<int> counts(NTask, 0), displs(NTask, 0);
    MPI_Gather(&loc_n, 1, MPI_INT, counts.data(), 1, MPI_INT, owner_rank, MPI_COMM_WORLD);

    int tot_n = 0;
    std::vector<int> byte_counts(NTask, 0), byte_displs(NTask, 0);
    if(ThisTask == owner_rank) {
        for(int r = 0; r < NTask; r++) {
            displs[r] = tot_n;
            byte_counts[r] = counts[r] * (int)sizeof(IslandMemberRec);
            byte_displs[r] = displs[r] * (int)sizeof(IslandMemberRec);
            tot_n += counts[r];
        }
        pack_out.resize(tot_n);
    }
    MPI_Gatherv(loc_buf.data(), loc_n * (int)sizeof(IslandMemberRec), MPI_BYTE,
                pack_out.data(), byte_counts.data(), byte_displs.data(), MPI_BYTE,
                owner_rank, MPI_COMM_WORLD);
}

/* Scatter updated island member records back from owner_rank to origin ranks. */
static void scatter_island_members(int owner_rank, const std::vector<IslandMemberRec> &pack_in,
                                   int local_count, std::vector<IslandMemberRec> &loc_out)
{
    std::vector<int> counts(NTask, 0), byte_counts(NTask, 0), byte_displs(NTask, 0);
    MPI_Gather(&local_count, 1, MPI_INT, counts.data(), 1, MPI_INT, owner_rank, MPI_COMM_WORLD);
    if(ThisTask == owner_rank) {
        int off = 0;
        for(int r = 0; r < NTask; r++) {
            byte_counts[r] = counts[r] * (int)sizeof(IslandMemberRec);
            byte_displs[r] = off * (int)sizeof(IslandMemberRec);
            off += counts[r];
        }
    }
    loc_out.resize(local_count);
    MPI_Scatterv(pack_in.data(), byte_counts.data(), byte_displs.data(), MPI_BYTE,
                 loc_out.data(), local_count * (int)sizeof(IslandMemberRec), MPI_BYTE,
                 owner_rank, MPI_COMM_WORLD);
}

/* Discover up to ML_MAX_ISLANDS compact bound collisionless islands from high-acceleration
 * particles using spatial grid-hashed connected components on rank 0 (compact summaries). */
struct CandRec { double pos[3]; double vel[3]; double acc_mag; double mass; double h_soft; int rank; int idx; };

static void discover_bound_islands(bool force_pass2 = false)
{
    /* Clear any prior inactive flags on active particles. */
    for(int i = 0; i < NumPart; i++) {
        P[i].ML_IslandID = 0;
        P[i].ML_IslandGen = 0;
    }
    g_isl.n_islands = 0;
    g_isl.has_any_active = 0;
    g_isl.last_discover_used_pass1 = 0;
    invalidate_local_index_cache();

    g_isl.stat_discover_calls++;
    /* Estimate global median native gravitational timestep via a 256-bin quarter-octave log2
     * histogram (O(N), single MPI_Allreduce) matching get_timestep()'s exact softening & comoving factors. */
    constexpr int N_DT_BINS = 256;
    long long loc_hist[N_DT_BINS] = {0}, glob_hist[N_DT_BINS] = {0};
    long long loc_elig = 0, glob_elig = 0;
    const double eta2 = 2.0 * All.ErrTolIntAccuracy * All.cf_atime;
    auto dt_grav_of = [&](int idx) -> double {
        Vec3<double> a_tot = P[idx].GravAccel;
#ifdef PMGRID
        a_tot += P[idx].GravPM;
#endif
        const double am = All.cf_a2inv * a_tot.norm();
        if(!(am > 0.0)) {return 0.0;}
        double h = KERNEL_CORE_SIZE * ForceSoftening_KernelRadius(idx);
        if(h <= 0.0) {h = std::max(1.0e-12, All.ForceSoftening[P[idx].Type]);}
        return sqrt(eta2 * h / am);
    };
    auto dt_to_bin = [](double dt) -> int {
        int b = (int)floor(4.0 * log2(std::max(dt, 1.0e-30))) + 128;
        if(b < 0) {b = 0;}
        if(b >= N_DT_BINS) {b = N_DT_BINS - 1;}
        return b;
    };
    for(int idx : ActiveParticleList) {
        if(!is_island_eligible_type(idx)) {continue;}
        const double dtg = dt_grav_of(idx);
        if(dtg > 0.0) {
            loc_hist[dt_to_bin(dtg)]++;
            loc_elig++;
        }
    }
    MPI_Allreduce(loc_hist, glob_hist, N_DT_BINS, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_elig, &glob_elig, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if(glob_elig < ML_ISL_MIN_MEMBERS) {
        g_isl.no_candidates_cached = (glob_elig == 0) ? 1 : 0;
        return;
    }
    g_isl.no_candidates_cached = 0;

    int med_bin = 0;
    long long cum = 0;
    for(int b = 0; b < N_DT_BINS; b++) {
        cum += glob_hist[b];
        if(cum * 2 >= glob_elig) {med_bin = b; break;}
    }
    const double dt_med = pow(2.0, ((double)(med_bin - 128) + 0.5) * 0.25);

    /* Candidate timestep cutoff controlled by All.ML_IslandDtCutFrac (default 0.65):
     *   0 < frac <= 1.0 : two-pass compact/core discovery relative to dt_med (hard-capped at 32k / 131k)
     *   frac > 1.0      : broad discovery up to frac * dt_med (hard-capped at ML_ISL_MAX_MEMBERS)
     *   frac < 0.0      : discovery relative to MaxSizeTimestep: dt_grav <= |frac| * dt_max_phys (hard-capped)
     *   frac == 0.0     : whole-system mode (all eligible collisionless particles, hard-capped at ML_ISL_MAX_MEMBERS)
     * Every mode enforces a strict hard cap via complete coarse bins + 64-sub-bin fine split + rank-prefix quota. */
    const double user_frac = All.ML_IslandDtCutFrac;
    double pass_dt_lim[2] = {0.0, 0.0};
    long long pass_cap[2] = {0, 0};
    if(user_frac > 0.0 && user_frac <= 1.0) {
        const double frac1 = std::min(0.35, 0.54 * user_frac);
        const double lim1 = frac1 * dt_med;
        const double lim2 = user_frac * dt_med;
        auto rough_count = [&](double lim) -> long long {
            long long c = 0;
            for(int b = 0; b < N_DT_BINS; b++) {
                const double dt_hi = pow(2.0, ((double)(b - 128) + 1.0) * 0.25);
                if(dt_hi > lim) {break;}
                c += glob_hist[b];
            }
            return c;
        };
        const long long cnt1 = rough_count(lim1);
        const bool use_pass1 = (!force_pass2) && (cnt1 >= ML_ISL_MIN_MEMBERS);
        g_isl.last_discover_used_pass1 = use_pass1 ? 1 : 0;
        pass_dt_lim[0] = use_pass1 ? lim1 : lim2;
        pass_cap[0]    = use_pass1 ? 32768LL : 131072LL;
        pass_dt_lim[1] = use_pass1 ? lim2 : 0.0;
        pass_cap[1]    = use_pass1 ? 131072LL : 0;
    } else {
        double dt_target = 1.0e30;
        if(user_frac > 1.0) {
            dt_target = user_frac * dt_med;
        } else if(user_frac < 0.0) {
            const double dt_max_phys = All.ComovingIntegrationOn
                ? (All.MaxSizeTimestep / std::max(hubble_function(All.Time), 1.0e-30))
                : All.MaxSizeTimestep;
            dt_target = fabs(user_frac) * dt_max_phys;
        }
        g_isl.last_discover_used_pass1 = 0;
        pass_dt_lim[0] = dt_target;
        pass_cap[0]    = (long long)ML_ISL_MAX_MEMBERS;
        pass_dt_lim[1] = 0.0;
        pass_cap[1]    = 0;
    }

    std::vector<CandRec> loc_cands;
    int loc_nc = 0, tot_nc = 0;
    std::vector<int> counts(NTask, 0), byte_counts(NTask, 0), byte_displs(NTask, 0);
    std::vector<unsigned int> cand_island_id;

    for(int pass = 0; pass < 2; pass++) {
        const double dt_lim = pass_dt_lim[pass];
        const long long max_cands = std::min(pass_cap[pass], (long long)ML_ISL_MAX_MEMBERS);
        if(!(dt_lim > 0.0) || max_cands < ML_ISL_MIN_MEMBERS) {continue;}

        const bool all_elig_mode = (user_frac == 0.0);
        double dt_strict = 0.0, dt_tie_hi = 0.0;
        long long cum_strict = 0;
        if(all_elig_mode && glob_elig <= max_cands) {
            dt_strict = 1.0e30;
            cum_strict = glob_elig;
        } else {
            /* 1. Include all complete coarse quarter-octave bins up to dt_lim that fit within max_cands. */
            int b_bound = -1;
            for(int b = 0; b < N_DT_BINS; b++) {
                const double dt_lo = pow(2.0, ((double)(b - 128)) * 0.25);
                const double dt_hi = pow(2.0, ((double)(b - 128) + 1.0) * 0.25);
                if(!all_elig_mode && dt_lo >= dt_lim) {break;}
                if(glob_hist[b] == 0) {continue;}
                const bool partial_end = (!all_elig_mode && dt_hi > dt_lim);
                if(!partial_end && (cum_strict + glob_hist[b] <= max_cands)) {
                    cum_strict += glob_hist[b];
                    dt_strict = dt_hi;
                } else {
                    b_bound = b;
                    break;
                }
            }
            /* 2. Refine the single boundary bin with a 64-sub-bin log2 histogram so we pack tightly up to max_cands. */
            if(b_bound >= 0 && cum_strict < max_cands) {
                constexpr int N_SUB = 64;
                const double blo = std::max(dt_strict, pow(2.0, ((double)(b_bound - 128)) * 0.25));
                const double bhi_raw = pow(2.0, ((double)(b_bound - 128) + 1.0) * 0.25);
                const double bhi = all_elig_mode ? bhi_raw : std::min(bhi_raw, dt_lim);
                if(bhi > blo) {
                    const double llo = log2(std::max(blo, 1.0e-30));
                    const double lspan = std::max(log2(std::max(bhi, 1.0e-30)) - llo, 1.0e-12);
                    long long loc_sub[N_SUB] = {0}, glob_sub[N_SUB] = {0};
                    for(int idx : ActiveParticleList) {
                        if(!is_island_eligible_type(idx)) {continue;}
                        const double dtg = dt_grav_of(idx);
                        if(dtg > dt_strict && dtg <= bhi) {
                            int sb = (int)floor(((log2(std::max(dtg, 1.0e-30)) - llo) / lspan) * (double)N_SUB);
                            if(sb < 0) {sb = 0;}
                            if(sb >= N_SUB) {sb = N_SUB - 1;}
                            loc_sub[sb]++;
                        }
                    }
                    MPI_Allreduce(loc_sub, glob_sub, N_SUB, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
                    for(int sb = 0; sb < N_SUB; sb++) {
                        const double sub_hi = pow(2.0, llo + ((double)(sb + 1) / (double)N_SUB) * lspan);
                        if(cum_strict + glob_sub[sb] <= max_cands) {
                            cum_strict += glob_sub[sb];
                            dt_strict = sub_hi;
                        } else {
                            dt_tie_hi = sub_hi;
                            break;
                        }
                    }
                } else {
                    dt_tie_hi = bhi;
                }
            }
        }

        /* 3. Exact count of strict candidates (dtg <= dt_strict) plus optional deterministic quota in (dt_strict, dt_tie_hi]. */
        long long loc_strict = 0, glob_strict = 0;
        long long loc_tie = 0, glob_tie = 0;
        for(int idx : ActiveParticleList) {
            if(!is_island_eligible_type(idx)) {continue;}
            if(all_elig_mode && dt_strict >= 1.0e29) {loc_strict++; continue;}
            const double dtg = dt_grav_of(idx);
            if(!(dtg > 0.0)) {continue;}
            if(dtg <= dt_strict) {loc_strict++;}
            else if(dt_tie_hi > dt_strict && dtg <= dt_tie_hi) {loc_tie++;}
        }
        long long loc_pair[2] = {loc_strict, loc_tie}, glob_pair[2] = {0, 0};
        MPI_Allreduce(loc_pair, glob_pair, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        glob_strict = glob_pair[0];
        glob_tie    = glob_pair[1];

        const long long tie_budget = (glob_strict < max_cands && glob_tie > 0)
            ? std::min(glob_tie, max_cands - glob_strict) : 0;
        long long tie_prefix = 0;
        if(tie_budget > 0) {
            MPI_Exscan(&loc_tie, &tie_prefix, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
            if(ThisTask == 0) {tie_prefix = 0;}
        }
        const long long loc_tie_take = (tie_budget > tie_prefix)
            ? std::min(loc_tie, tie_budget - tie_prefix) : 0;
        const long long tot_take = glob_strict + tie_budget;
        if(tot_take > g_isl.stat_cands_max) {g_isl.stat_cands_max = tot_take;}
        if(tot_take < ML_ISL_MIN_MEMBERS || tot_take > (long long)ML_ISL_MAX_MEMBERS) {continue;}

        loc_cands.clear();
        loc_cands.reserve((size_t)(loc_strict + loc_tie_take));
        long long tie_taken = 0;
        for(int idx : ActiveParticleList) {
            if(!is_island_eligible_type(idx)) {continue;}
            bool take = false;
            if(all_elig_mode && dt_strict >= 1.0e29) {
                take = true;
            } else {
                const double dtg = dt_grav_of(idx);
                if(dtg > 0.0 && dtg <= dt_strict) {
                    take = true;
                } else if(dt_tie_hi > dt_strict && dtg > dt_strict && dtg <= dt_tie_hi && tie_taken < loc_tie_take) {
                    take = true;
                    tie_taken++;
                }
            }
            if(!take) {continue;}
            CandRec c;
            c.pos[0] = P[idx].Pos[0]; c.pos[1] = P[idx].Pos[1]; c.pos[2] = P[idx].Pos[2];
            c.vel[0] = P[idx].Vel[0]; c.vel[1] = P[idx].Vel[1]; c.vel[2] = P[idx].Vel[2];
            c.acc_mag = P[idx].GravAccel.norm();
            c.mass = P[idx].Mass;
            c.h_soft = All.ForceSoftening[P[idx].Type];
            c.rank = ThisTask;
            c.idx = idx;
            loc_cands.push_back(c);
        }
        loc_nc = (int)loc_cands.size();
        tot_nc = (int)tot_take;
        break;
    }
    if(tot_nc < ML_ISL_MIN_MEMBERS) {return;}

    MPI_Gather(&loc_nc, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<CandRec> all_cands;
    if(ThisTask == 0) {
        int off = 0;
        for(int r = 0; r < NTask; r++) {
            byte_counts[r] = counts[r] * (int)sizeof(CandRec);
            byte_displs[r] = off * (int)sizeof(CandRec);
            off += counts[r];
        }
        all_cands.resize(tot_nc);
    }

    MPI_Gatherv(loc_cands.data(), loc_nc * (int)sizeof(CandRec), MPI_BYTE,
                all_cands.data(), byte_counts.data(), byte_displs.data(), MPI_BYTE,
                0, MPI_COMM_WORLD);

    /* Rank 0 runs O(N) spatial-grid union-find using a scale-free physical linking length
     * r_scale_i = sqrt(G * 64 * m_i / |a_i|) (~0.5 * R_cluster, independent of softening). */
    if(ThisTask == 0) {
        cand_island_id.assign(tot_nc, 0u);
        std::vector<double> rscales(tot_nc);
        for(int i = 0; i < tot_nc; i++) {
            const double rs = sqrt(All.G * 64.0 * all_cands[i].mass / std::max(all_cands[i].acc_mag, 1.0e-30));
            rscales[i] = std::max(2.0 * all_cands[i].h_soft, 2.0 * rs);
        }
        std::nth_element(rscales.begin(), rscales.begin() + tot_nc / 2, rscales.end());
        const double l_link = std::max(1.0e-5, rscales[tot_nc / 2]);
        const double inv_l = 1.0 / l_link;

        /* Union-find over 3D grid cells */
        std::vector<int> parent(tot_nc);
        for(int i = 0; i < tot_nc; i++) {parent[i] = i;}
        auto find_p = [&](int x) {
            while(parent[x] != x) {parent[x] = parent[parent[x]]; x = parent[x];}
            return x;
        };
        auto unite = [&](int a, int b) {
            a = find_p(a); b = find_p(b);
            if(a != b) {if(a < b) parent[b] = a; else parent[a] = b;}
        };

        auto cell_key = [](long long ix, long long iy, long long iz) -> long long {
            return ((ix & 0x1FFFFFLL) << 42) | ((iy & 0x1FFFFFLL) << 21) | (iz & 0x1FFFFFLL);
        };
#ifdef BOX_PERIODIC
        const long long ncx = std::max(1LL, (long long)floor(boxSize_X * inv_l));
        const long long ncy = std::max(1LL, (long long)floor(boxSize_Y * inv_l));
        const long long ncz = std::max(1LL, (long long)floor(boxSize_Z * inv_l));
        const double inv_lx = (double)ncx / std::max(boxSize_X, 1.0e-12);
        const double inv_ly = (double)ncy / std::max(boxSize_Y, 1.0e-12);
        const double inv_lz = (double)ncz / std::max(boxSize_Z, 1.0e-12);
        auto wrap_c = [](long long i, long long n) -> long long {
            long long r = i % n; return (r < 0) ? (r + n) : r;
        };
#else
        const double inv_lx = inv_l, inv_ly = inv_l, inv_lz = inv_l;
#endif
        std::unordered_map<long long, std::vector<int>> grid;
        grid.reserve(tot_nc);
        for(int i = 0; i < tot_nc; i++) {
            long long ix = (long long)floor(all_cands[i].pos[0] * inv_lx);
            long long iy = (long long)floor(all_cands[i].pos[1] * inv_ly);
            long long iz = (long long)floor(all_cands[i].pos[2] * inv_lz);
#ifdef BOX_PERIODIC
            ix = wrap_c(ix, ncx); iy = wrap_c(iy, ncy); iz = wrap_c(iz, ncz);
#endif
            grid[cell_key(ix, iy, iz)].push_back(i);
        }
        const double l2 = l_link * l_link;
        for(const auto &kv : grid) {
            const auto &vec = kv.second;
            for(size_t a = 1; a < vec.size(); a++) {unite(vec[0], vec[a]);}
            const int rep = vec[0];
            long long ix = (long long)floor(all_cands[rep].pos[0] * inv_lx);
            long long iy = (long long)floor(all_cands[rep].pos[1] * inv_ly);
            long long iz = (long long)floor(all_cands[rep].pos[2] * inv_lz);
#ifdef BOX_PERIODIC
            ix = wrap_c(ix, ncx); iy = wrap_c(iy, ncy); iz = wrap_c(iz, ncz);
#endif
            for(int dx = -1; dx <= 1; dx++)
            for(int dy = -1; dy <= 1; dy++)
            for(int dz = -1; dz <= 1; dz++) {
                if(dx == 0 && dy == 0 && dz == 0) {continue;}
                long long nx = ix + dx, ny = iy + dy, nz = iz + dz;
#ifdef BOX_PERIODIC
                nx = wrap_c(nx, ncx); ny = wrap_c(ny, ncy); nz = wrap_c(nz, ncz);
#endif
                auto it = grid.find(cell_key(nx, ny, nz));
                if(it == grid.end()) {continue;}
                const int rep2 = it->second[0];
                const Vec3<double> d = isl_min_image(
                    Vec3<double>{all_cands[rep].pos[0], all_cands[rep].pos[1], all_cands[rep].pos[2]},
                    Vec3<double>{all_cands[rep2].pos[0], all_cands[rep2].pos[1], all_cands[rep2].pos[2]});
                if(d.norm_sq() <= 4.0 * l2) {unite(rep, rep2);}
            }
        }

        /* Group connected components and select valid islands of size [ML_ISL_MIN_MEMBERS, ML_ISL_MAX_MEMBERS]. */
        std::unordered_map<int, std::vector<int>> comps;
        for(int i = 0; i < tot_nc; i++) {comps[find_p(i)].push_back(i);}

        std::vector<std::pair<int, int>> sorted_comps;
        for(const auto &kv : comps) {
            const int sz = (int)kv.second.size();
            if(sz >= ML_ISL_MIN_MEMBERS && sz <= ML_ISL_MAX_MEMBERS) {
                sorted_comps.push_back({-sz, kv.first});
            } else if(sz > ML_ISL_MAX_MEMBERS) {
                g_isl.stat_refused_size++;
            }
        }
        std::sort(sorted_comps.begin(), sorted_comps.end());

        int k_out = 0;
        for(const auto &sc : sorted_comps) {
            if(k_out >= ML_MAX_ISLANDS) {break;}
            const auto &mems = comps[sc.second];
            const unsigned int iid = (unsigned int)(k_out + 1);
            LocalIslandDesc &d = g_isl.islands[k_out];
            memset(&d, 0, sizeof(d));
            d.island_id = iid;
            d.n_members = (int)mems.size();
            d.owner_rank = k_out % NTask; /* round-robin load balance across MPI ranks */
            const Vec3<double> ref{all_cands[mems[0]].pos[0], all_cands[mems[0]].pos[1], all_cands[mems[0]].pos[2]};
            double M = 0.0, dpos[3] = {0,0,0}, vel[3] = {0,0,0};
            for(int ci : mems) {
                const double m = all_cands[ci].mass;
                const Vec3<double> dp = isl_min_image(Vec3<double>{all_cands[ci].pos[0], all_cands[ci].pos[1], all_cands[ci].pos[2]}, ref);
                M += m;
                for(int q = 0; q < 3; q++) {dpos[q] += m * dp[q]; vel[q] += m * all_cands[ci].vel[q];}
                cand_island_id[ci] = iid;
            }
            d.mass = M;
            for(int q = 0; q < 3; q++) {
                double cp_q = ref[q] + dpos[q] / M;
#ifdef BOX_PERIODIC
                const double boxL[3] = {boxSize_X, boxSize_Y, boxSize_Z};
                cp_q = isl_box_wrap_1d(cp_q, boxL[q]);
#endif
                d.com_pos[q] = cp_q;
                d.com_vel[q] = vel[q] / M;
            }
            /* Mass-weighted half-mass radius r50 */
            std::vector<std::pair<double, double>> rm(mems.size());
            const Vec3<double> cp{d.com_pos[0], d.com_pos[1], d.com_pos[2]};
            for(size_t a = 0; a < mems.size(); a++) {
                const int ci = mems[a];
                rm[a] = {isl_min_image(Vec3<double>{all_cands[ci].pos[0], all_cands[ci].pos[1], all_cands[ci].pos[2]}, cp).norm(),
                         all_cands[ci].mass};
            }
            std::sort(rm.begin(), rm.end());
            double mc = 0.0, r50_val = rm.back().first;
            for(const auto &p : rm) {mc += p.second; if(mc >= 0.5 * M) {r50_val = p.first; break;}}
            d.r50 = std::max(1.0e-5, r50_val);
            d.h_soft = all_cands[mems[0]].h_soft;
            const double a_fac = All.ComovingIntegrationOn ? All.Time : 1.0;
            d.tdyn = sqrt((a_fac * a_fac * a_fac) * (d.r50 * d.r50 * d.r50) / std::max(All.G * d.mass, 1.0e-12));
            k_out++;
        }
        g_isl.n_islands = k_out;
    }

    /* Broadcast island directory and scatter island_id back to each rank's candidates. */
    MPI_Bcast(&g_isl.n_islands, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if(g_isl.n_islands <= 0) {return;}
    MPI_Bcast(g_isl.islands, g_isl.n_islands * (int)sizeof(LocalIslandDesc), MPI_BYTE, 0, MPI_COMM_WORLD);

    std::vector<unsigned int> loc_ids(loc_nc, 0u);
    std::vector<int> id_counts(NTask, 0), id_displs(NTask, 0);
    if(ThisTask == 0) {
        int off = 0;
        for(int r = 0; r < NTask; r++) {id_counts[r] = counts[r]; id_displs[r] = off; off += counts[r];}
    }
    MPI_Scatterv(cand_island_id.data(), id_counts.data(), id_displs.data(), MPI_UNSIGNED,
                 loc_ids.data(), loc_nc, MPI_UNSIGNED, 0, MPI_COMM_WORLD);

    g_isl.next_gen++;
    if(g_isl.next_gen == 0u) {g_isl.next_gen = 1u;}
    for(int k = 0; k < g_isl.n_islands; k++) {g_isl.islands[k].gen = g_isl.next_gen;}
    for(int c = 0; c < loc_nc; c++) {
        if(loc_ids[c] > 0u) {
            const int idx = loc_cands[c].idx;
            P[idx].ML_IslandID  = loc_ids[c];
            P[idx].ML_IslandGen = g_isl.next_gen;
        }
    }
}

} // anonymous namespace

void ml_local_islands_init(void)
{
    if(g_isl_initialized) {return;}
    if(RestartFlag != 1) {memset(&g_isl, 0, sizeof(g_isl));}
    g_isl_tree_repair_needed = 0;
    invalidate_local_index_cache();
    g_isl_initialized = 1;
}

void ml_local_islands_finalize(void)
{
    ml_t1_free_scratch();
    invalidate_local_index_cache();
    g_isl_tree_repair_needed = 0;
    g_isl_open_dp_idx.clear();
    g_isl_close_dp_idx.clear();
    g_isl_carried_dp_idx.clear();
    if(ThisTask == 0 && (g_isl.stat_discover_calls > 0 || g_isl.total_tier1_windows > 0 || g_isl.total_tier2_windows > 0)) {
        printf("ML_LOCAL_ISLANDS summary: tier1_windows=%lld tier2_windows=%lld refused=%lld "
               "(discover=%lld cands_max=%lld ref_size=%lld ref_vir=%lld ref_res=%lld ref_tide=%lld chord=%lld repair=%lld)\n",
               g_isl.total_tier1_windows, g_isl.total_tier2_windows, g_isl.total_refused_islands,
               g_isl.stat_discover_calls, g_isl.stat_cands_max, g_isl.stat_refused_size,
               g_isl.stat_refused_virial, g_isl.stat_refused_resid, g_isl.stat_refused_tide,
               g_isl.stat_chord_closes, g_isl.stat_tree_repairs);
        fflush(stdout);
    }
    g_isl_initialized = 0;
}

void ml_local_islands_restart_buffer(void **ptr, size_t *nbytes)
{
    if(ptr)    {*ptr = &g_isl;}
    if(nbytes) {*nbytes = sizeof(g_isl);}
}

void ml_local_islands_post_restart(void)
{
    g_isl_tree_repair_needed = 0;
    invalidate_local_index_cache();
    g_isl_initialized = 1;
}

int ml_local_islands_consume_tree_repair_flag(void)
{
    int f = g_isl_tree_repair_needed;
    g_isl_tree_repair_needed = 0;
    return f;
}

void ml_local_islands_apply_frame_shift(const double delta[3])
{
#ifdef BOX_PERIODIC
    const double boxL[3] = {boxSize_X, boxSize_Y, boxSize_Z};
#endif
    ensure_local_index_cache();
    for(int k = 0; k < g_isl.n_islands; k++) {
        for(int q = 0; q < 3; q++) {
            double p = g_isl.islands[k].com_pos[q] + delta[q];
#ifdef BOX_PERIODIC
            if(boxL[q] > 0.0) {
                p = fmod(p, boxL[q]);
                if(p < 0.0) {p += boxL[q];}
            }
#endif
            g_isl.islands[k].com_pos[q] = p;
        }
        const LocalIslandDesc &d = g_isl.islands[k];
        for(int i : g_idx_cache.members[k]) {
            if(i >= 0 && i < NumPart && P[i].ML_IslandID == d.island_id && P[i].ML_IslandGen == d.gen) {
                for(int q = 0; q < 3; q++) {
                    double p = P[i].ML_AnchorPos[q] + delta[q];
#ifdef BOX_PERIODIC
                    if(boxL[q] > 0.0) {
                        p = fmod(p, boxL[q]);
                        if(p < 0.0) {p += boxL[q];}
                    }
#endif
                    P[i].ML_AnchorPos[q] = p;
                }
            }
        }
    }
}

void ml_local_islands_rescale_timeline(void)
{
    ensure_local_index_cache();
    for(int k = 0; k < g_isl.n_islands; k++) {
        LocalIslandDesc &d = g_isl.islands[k];
        d.ti_open  /= 2;
        d.ti_close /= 2;
        if(d.group_timebin > 1) {d.group_timebin--;}
        for(int i : g_idx_cache.members[k]) {
            if(i >= 0 && i < NumPart && P[i].ML_IslandID == d.island_id && P[i].ML_IslandGen == d.gen) {
                P[i].ML_AnchorTi /= 2;
            }
        }
    }
}

/* Tiny online-trained 4 -> 12 -> 1 MLP advising Tier-2 admission and safe window
 * multiplier inside hard physical caps, trained on Tier-1 exact local solves. */
static void advisor_init(IslandWindowAdvisor &a)
{
    unsigned long long s = 0x9E3779B97F4A7C15ULL;
    auto urand = [&]() -> double {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return (double)((s * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
    };
    for(int i = 0; i < 12; i++) {
        a.b1[i] = 0.0;
        a.W2[i] = (2.0 * urand() - 1.0) * 0.1;
        for(int k = 0; k < 4; k++) {a.W1[i][k] = (2.0 * urand() - 1.0) * 0.25;}
    }
    a.b2 = -3.0; /* log(0.05) initial neutral prior */
    a.n_updates = 0;
    a.fitted = 1;
}

static double advisor_predict_log_err(const IslandWindowAdvisor &a, const double x[4])
{
    if(!a.fitted) {return 0.0;}
    double out = a.b2;
    for(int i = 0; i < 12; i++) {
        double s = a.b1[i];
        for(int k = 0; k < 4; k++) {s += a.W1[i][k] * x[k];}
        out += a.W2[i] * tanh(s);
    }
    return out;
}

static void advisor_sgd_step(IslandWindowAdvisor &a, const double x[4], double target_log_err)
{
    if(!a.fitted) {advisor_init(a);}
    double h[12], out = a.b2;
    for(int i = 0; i < 12; i++) {
        double s = a.b1[i];
        for(int k = 0; k < 4; k++) {s += a.W1[i][k] * x[k];}
        h[i] = tanh(s);
        out += a.W2[i] * h[i];
    }
    const double diff = std::max(-2.0, std::min(2.0, out - target_log_err));
    const double lr = 0.02 / (1.0 + 0.01 * a.n_updates);
    a.b2 -= lr * diff;
    for(int i = 0; i < 12; i++) {
        const double w2_old = a.W2[i];
        a.W2[i] -= lr * diff * h[i];
        const double dz = diff * w2_old * (1.0 - h[i] * h[i]);
        a.b1[i] -= lr * dz;
        for(int k = 0; k < 4; k++) {a.W1[i][k] -= lr * dz * x[k];}
    }
    a.n_updates++;
}

int ml_local_islands_is_member_active(int i)
{
    const unsigned int iid = P[i].ML_IslandID;
    if(iid == 0u || (int)iid > g_isl.n_islands) {return 0;}
    const LocalIslandDesc &d = g_isl.islands[iid - 1];
    return (d.active && d.gen == P[i].ML_IslandGen) ? 1 : 0;
}

int ml_local_islands_get_timebin(unsigned int island_id, unsigned int gen)
{
    if(island_id == 0u || (int)island_id > g_isl.n_islands) {return 0;}
    const LocalIslandDesc &d = g_isl.islands[island_id - 1];
    if(!d.active || d.gen != gen) {return 0;}
    return d.group_timebin;
}

/* Called in find_timesteps() right after find_dt_displacement_constraint().
 * O(1) zero-MPI no-op on fine ticks when no island is due or eligible. */
void ml_local_islands_prepare_step(double dt_disp)
{
    if(!g_isl_initialized) {ml_local_islands_init();}
#ifdef FORCE_EQUAL_TIMESTEPS
    (void)dt_disp;
    return;
#endif

    /* Fast path: if any island is active and none is closing/reopening at this tick, O(1) return! */
    if(g_isl.has_any_active && All.Ti_Current > 0) {
        int any_due = 0;
        for(int k = 0; k < g_isl.n_islands; k++) {
            if(g_isl.islands[k].active && All.Ti_Current >= g_isl.islands[k].ti_close) {any_due = 1; break;}
        }
        if(!any_due) {return;}
    }

    /* Only discover/refresh islands on top-level synchronized ticks (or Ti_Current == 0). */
    const bool is_top_sync = (All.Ti_Current == 0 || All.HighestActiveTimeBin == All.HighestOccupiedTimeBin);
    if(!g_isl.has_any_active && !is_top_sync) {return;}
    if(g_isl.no_candidates_cached && !is_top_sync) {return;}

    /* Compute upcoming PM endpoint cleanly on PM rollover ticks instead of starving discovery! */
#ifdef PMGRID
    integertime ti_pm_rem_global = TIMEBASE;
    if(All.PM_Ti_endstep > All.Ti_Current) {
        ti_pm_rem_global = All.PM_Ti_endstep - All.Ti_Current;
    } else if(dt_disp > 0.0 && All.Ti_Current < TIMEBASE) {
        integertime ti_pm = TIMEBASE;
        while(ti_pm > (dt_disp / All.Timebase_interval) && ti_pm > 1) {ti_pm >>= 1;}
        if(All.PM_Ti_endstep > All.PM_Ti_begstep && ti_pm > (All.PM_Ti_endstep - All.PM_Ti_begstep)) {
            int b = get_timestep_bin(ti_pm);
            int bold = get_timestep_bin(All.PM_Ti_endstep - All.PM_Ti_begstep);
            while(TimeBinActive[b] == 0 && b > bold) {b--;}
            ti_pm = GET_INTEGERTIME_FROM_TIMEBIN(b);
        }
        ti_pm_rem_global = ti_pm;
    } else {
        ti_pm_rem_global = 0;
    }
    if(ti_pm_rem_global < 2) {
        for(int k = 0; k < g_isl.n_islands; k++) {g_isl.islands[k].active = 0;}
        g_isl.has_any_active = 0;
        return;
    }
#else
    (void)dt_disp;
#endif

    bool did_discover = false;
    if(is_top_sync) {
        if((g_isl.top_sync_counter % 8) == 0) {
            discover_bound_islands(false);
            did_discover = true;
        }
        g_isl.top_sync_counter++;
    }

    int any_active = 0;
    const double a_fac = All.ComovingIntegrationOn ? All.Time : 1.0;

    /* Evaluate discovered/reopening islands; if a fresh Pass-1 discovery yields zero islands or zero
     * admitted islands (e.g. SMBH-adjacent tracer subset in a smooth disk+bulge), retry Pass 2 once. */
    for(int attempt = 0; attempt < 2; attempt++) {
        if(attempt == 1) {
            if(!did_discover || any_active || !g_isl.last_discover_used_pass1) {break;}
            discover_bound_islands(true);
        }
        if(g_isl.n_islands <= 0) {continue;}

        /* Use centralized invalidatable local index cache (zero NumPart scans on reopen!). */
        ensure_local_index_cache();
        const int n_isl = g_isl.n_islands;
        std::vector<std::vector<int>> isl_loc_idx(n_isl);
        for(int k = 0; k < n_isl; k++) {
            const LocalIslandDesc &dk = g_isl.islands[k];
            const auto &cached = g_idx_cache.members[k];
            isl_loc_idx[k].reserve(cached.size());
            for(int i : cached) {
                if(i >= 0 && i < NumPart && P[i].Mass > 0.0 && P[i].ML_IslandID == dk.island_id && P[i].ML_IslandGen == dk.gen) {
                    isl_loc_idx[k].push_back(i);
                }
            }
        }

        /* Zero-cap distributed Type-5 sink/BH flyby guard: every rank tests its local sinks
         * against all n_isl islands -> 1 MPI_Allreduce(MAX) for gamma & 1 MPI_Allreduce(MIN) for dt_approach. */
        int loc_has_sinks = !g_idx_cache.sinks.empty() ? 1 : 0;
        int glob_has_sinks = 0;
        MPI_Allreduce(&loc_has_sinks, &glob_has_sinks, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        std::vector<double> glob_sink_gamma(n_isl, 0.0), glob_sink_dtapp(n_isl, 1.0e30);
        if(glob_has_sinks) {
            std::vector<double> loc_sink_gamma(n_isl, 0.0), loc_sink_dtapp(n_isl, 1.0e30);
            const double v_scale = All.ComovingIntegrationOn ? (1.0 / (a_fac * a_fac)) : 1.0;
            for(int si : g_idx_cache.sinks) {
                if(si < 0 || si >= NumPart || P[si].Type != 5 || P[si].Mass <= 0.0) {continue;}
                const Vec3<double> sp = P[si].Pos;
                const Vec3<double> sv = P[si].Vel;
                const double sm = P[si].Mass;
                for(int k = 0; k < n_isl; k++) {
                    const LocalIslandDesc &dk = g_isl.islands[k];
                    if(dk.n_members < ML_ISL_MIN_MEMBERS) {continue;}
                    const Vec3<double> cp{dk.com_pos[0], dk.com_pos[1], dk.com_pos[2]};
                    const Vec3<double> cv{dk.com_vel[0], dk.com_vel[1], dk.com_vel[2]};
                    const Vec3<double> dp = isl_min_image(sp, cp);
                    const double dist = dp.norm();
                    if(dist <= 0.5 * dk.r50) {continue;} /* central BH already baked into smooth core potential */
                    const double T_int = All.G * dk.mass / std::max(dk.r50 * dk.r50 * dk.r50, 1.0e-9);
                    const double T_pair = 2.0 * All.G * sm / std::max(dist*dist*dist, 1.0e-9);
                    if(T_pair / T_int > loc_sink_gamma[k]) {loc_sink_gamma[k] = T_pair / T_int;}
                    const Vec3<double> dv = sv - cv;
                    const double v_close = -v_scale * (dp[0]*dv[0] + dp[1]*dv[1] + dp[2]*dv[2]) / std::max(dist, 1.0e-9);
                    if(v_close > 0.0) {
                        const double t_app = 0.25 * std::max(0.0, dist - 1.2 * dk.r50) / v_close;
                        if(t_app < loc_sink_dtapp[k]) {loc_sink_dtapp[k] = t_app;}
                    }
                }
            }
            MPI_Allreduce(loc_sink_gamma.data(), glob_sink_gamma.data(), n_isl, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            MPI_Allreduce(loc_sink_dtapp.data(), glob_sink_dtapp.data(), n_isl, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        }

        for(int k = 0; k < g_isl.n_islands; k++) {
            LocalIslandDesc &d = g_isl.islands[k];
            if(d.active && All.Ti_Current < d.ti_close) {any_active = 1; continue;}
            if(!d.active && d.n_members == 0) {continue;}
            std::vector<int> &loc_idx = isl_loc_idx[k];

            /* Helper to retire an island cleanly and clear member tags so dormant/desynced islands never linger. */
            auto retire_island = [&]() {
                const bool had_members = (d.n_members > 0) || !loc_idx.empty();
                d.active = 0; d.closed = 0; d.n_members = 0;
                for(int i : loc_idx) {P[i].ML_IslandID = 0; P[i].ML_IslandGen = 0;}
                if(had_members) {invalidate_local_index_cache();}
            };

            /* Check global member count AND verify tagged members are active/synchronized on this step.
             * If only a small fraction (<= 5%) were woken/desynced, evict those few rather than retiring a whole core. */
            int loc_counts[2] = {(int)loc_idx.size(), 0}, glob_counts[2] = {0, 0};
            for(int i : loc_idx) {
                if(All.Ti_Current > 0 && TimeBinActive[P[i].TimeBin] == 0) {loc_counts[1]++;}
            }
            MPI_Allreduce(loc_counts, glob_counts, 2, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            int glob_n = glob_counts[0];
            const int glob_inactive = glob_counts[1];
            if(glob_n < ML_ISL_MIN_MEMBERS) {
                retire_island();
                continue;
            }
            if(glob_inactive > 0) {
                const int max_evict = std::max(4, glob_n / 20);
                if(glob_inactive <= max_evict && (glob_n - glob_inactive) >= ML_ISL_MIN_MEMBERS) {
                    std::vector<int> kept;
                    kept.reserve(loc_idx.size());
                    for(int i : loc_idx) {
                        if(All.Ti_Current > 0 && TimeBinActive[P[i].TimeBin] == 0) {
                            P[i].ML_IslandID = 0;
                            P[i].ML_IslandGen = 0;
                        } else {
                            kept.push_back(i);
                        }
                    }
                    loc_idx.swap(kept);
                    glob_n -= glob_inactive;
                    invalidate_local_index_cache();
                } else {
                    retire_island();
                    continue;
                }
            }
            d.n_members = glob_n;

            /* 1. Fit 11-param conservative smooth local potential Phi_k directly to GIZMO's GravAccel in O(N_loc)! */
            double W_vir = 0.0, T_kin = 0.0;
            bool fit_ok = false;
            const double resid_max = (All.ML_IslandMaxResid > 0.0) ? All.ML_IslandMaxResid : ML_ISL_RESID_MAX;
            double force_resid = fit_island_smooth_potential(d, loc_idx, W_vir, T_kin, fit_ok);

            /* 1b. One-level core-peel: if a large multi-component halo (N > 1024) fails force_resid
             *     because outer disk/subhalos merged into the connected component, peel down to the
             *     tightest inner core around its highest-acceleration peak and re-fit under the exact same gates. */
            if(d.n_members > 1024 && (!fit_ok || force_resid > resid_max)) {
                struct { double val; int rank; } loc_pk = {-1.0, ThisTask}, glob_pk = {-1.0, 0};
                int best_i = -1;
                for(int i : loc_idx) {
                    const double am = P[i].GravAccel.norm();
                    if(am > loc_pk.val) {loc_pk.val = am; best_i = i;}
                }
                MPI_Allreduce(&loc_pk, &glob_pk, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
                double peak_pos[3] = {d.com_pos[0], d.com_pos[1], d.com_pos[2]};
                if(ThisTask == glob_pk.rank && best_i >= 0) {
                    peak_pos[0] = P[best_i].Pos[0]; peak_pos[1] = P[best_i].Pos[1]; peak_pos[2] = P[best_i].Pos[2];
                }
                MPI_Bcast(peak_pos, 3, MPI_DOUBLE, glob_pk.rank, MPI_COMM_WORLD);
                const Vec3<double> pk{peak_pos[0], peak_pos[1], peak_pos[2]};

                constexpr int N_PEEL = 64;
                const double r_min_p = std::max(1.0e-7, 1.0e-5 * d.r50);
                const double r_max_p = std::max(r_min_p * 100.0, 4.0 * d.r50);
                const double lr_min_p = log(r_min_p), inv_lr_p = 1.0 / (log(r_max_p) - lr_min_p);
                long long loc_ph[N_PEEL] = {0}, glob_ph[N_PEEL] = {0};
                for(int i : loc_idx) {
                    const double r = isl_min_image(P[i].Pos, pk).norm();
                    int b = (r <= r_min_p) ? 0 : (int)floor((log(r) - lr_min_p) * inv_lr_p * (double)N_PEEL);
                    if(b < 0) {b = 0;}
                    if(b >= N_PEEL) {b = N_PEEL - 1;}
                    loc_ph[b]++;
                }
                MPI_Allreduce(loc_ph, glob_ph, N_PEEL, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
                const long long target_n = std::max(256LL, std::min((long long)(d.n_members / 4), 16384LL));
                long long cum_p = 0;
                double r_peel = r_max_p;
                for(int b = 0; b < N_PEEL; b++) {
                    cum_p += glob_ph[b];
                    if(cum_p >= target_n) {
                        r_peel = exp(lr_min_p + ((double)(b + 1) / (double)N_PEEL) * (log(r_max_p) - lr_min_p));
                        break;
                    }
                }
                std::vector<int> core_idx;
                core_idx.reserve(loc_idx.size());
                for(int i : loc_idx) {
                    if(isl_min_image(P[i].Pos, pk).norm() <= r_peel) {
                        core_idx.push_back(i);
                    } else {
                        P[i].ML_IslandID = 0;
                        P[i].ML_IslandGen = 0;
                    }
                }
                int loc_cn = (int)core_idx.size(), glob_cn = 0;
                MPI_Allreduce(&loc_cn, &glob_cn, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
                if(glob_cn >= ML_ISL_MIN_MEMBERS) {
                    loc_idx.swap(core_idx);
                    d.n_members = glob_cn;
                    invalidate_local_index_cache();
                    force_resid = fit_island_smooth_potential(d, loc_idx, W_vir, T_kin, fit_ok);
                    /* Re-evaluate Type-5 sink tidal/flyby guard against peeled core's updated center & r50. */
                    double loc_sg = 0.0, loc_sd = 1.0e30, glob_sg = 0.0, glob_sd = 1.0e30;
                    const Vec3<double> cp_p{d.com_pos[0], d.com_pos[1], d.com_pos[2]};
                    const Vec3<double> cv_p{d.com_vel[0], d.com_vel[1], d.com_vel[2]};
                    const double T_int_p = All.G * d.mass / std::max(d.r50 * d.r50 * d.r50, 1.0e-9);
                    const double v_sc_p = All.ComovingIntegrationOn ? (1.0 / (a_fac * a_fac)) : 1.0;
                    for(int si : g_idx_cache.sinks) {
                        if(si < 0 || si >= NumPart || P[si].Type != 5 || P[si].Mass <= 0.0) {continue;}
                        const Vec3<double> dp_s = isl_min_image(P[si].Pos, cp_p);
                        const double dist_s = dp_s.norm();
                        if(dist_s <= 0.5 * d.r50) {continue;}
                        const double T_pair_s = 2.0 * All.G * P[si].Mass / std::max(dist_s*dist_s*dist_s, 1.0e-9);
                        if(T_pair_s / T_int_p > loc_sg) {loc_sg = T_pair_s / T_int_p;}
                        const Vec3<double> dv_s = P[si].Vel - cv_p;
                        const double v_cl_s = -v_sc_p * (dp_s[0]*dv_s[0] + dp_s[1]*dv_s[1] + dp_s[2]*dv_s[2]) / std::max(dist_s, 1.0e-9);
                        if(v_cl_s > 0.0) {
                            const double t_ap_s = 0.25 * std::max(0.0, dist_s - 1.2 * d.r50) / v_cl_s;
                            if(t_ap_s < loc_sd) {loc_sd = t_ap_s;}
                        }
                    }
                    MPI_Allreduce(&loc_sg, &glob_sg, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                    MPI_Allreduce(&loc_sd, &glob_sd, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
                    glob_sink_gamma[k] = glob_sg;
                    glob_sink_dtapp[k] = glob_sd;
                }
            }
            d.tdyn = sqrt((a_fac * a_fac * a_fac) * (d.r50 * d.r50 * d.r50) / std::max(All.G * d.mass, 1.0e-12));
            /* Physical virial ratio: canonical velocity v_canon = a * v_phys -> 2 T_phys / |W_phys| = 2 T_canon / (a * |W_comov|) */
            d.virial = (W_vir < -1.0e-12) ? (2.0 * T_kin / (a_fac * fabs(W_vir))) : 9.99;

            /* 2. Compute true native gravitational min-bin and neighbor-island tidal & approach-time cap. */
            double gamma_nb = 0.0;
            double dt_approach = 1.0e30; /* infinity unless a neighbor island is actively approaching */
            int loc_min_bin = TIMEBINS, glob_min_bin = TIMEBINS;
            const double eta2_loc = 2.0 * All.ErrTolIntAccuracy * All.cf_atime;
            for(int i : loc_idx) {
                Vec3<double> a_tot = P[i].GravAccel;
#ifdef PMGRID
                a_tot += P[i].GravPM;
#endif
                const double am = All.cf_a2inv * a_tot.norm();
                double h = KERNEL_CORE_SIZE * ForceSoftening_KernelRadius(i);
                if(h <= 0.0) {h = std::max(1.0e-12, All.ForceSoftening[P[i].Type]);}
                double dt_est = (am > 0.0) ? sqrt(eta2_loc * h / am) : All.MaxSizeTimestep;
                if(All.ComovingIntegrationOn) {dt_est *= hubble_function(All.Time);}
                if(dt_est > All.MaxSizeTimestep) {dt_est = All.MaxSizeTimestep;}
                integertime ti_e = (integertime)(dt_est / All.Timebase_interval);
                integertime ti_p = TIMEBASE >> 1;
                while(ti_p > ti_e && ti_p > 1) {ti_p >>= 1;}
                const int nb = (ti_p >= 2) ? get_timestep_bin(ti_p) : 1;
                if(nb < loc_min_bin) {loc_min_bin = nb;}
            }
            MPI_Allreduce(&loc_min_bin, &glob_min_bin, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
            const Vec3<double> cp{d.com_pos[0], d.com_pos[1], d.com_pos[2]};
            const Vec3<double> cv{d.com_vel[0], d.com_vel[1], d.com_vel[2]};
            const double T_int = All.G * d.mass / std::max(d.r50 * d.r50 * d.r50, 1.0e-9);
            for(int k2 = 0; k2 < g_isl.n_islands; k2++) {
                if(k2 == k) {continue;}
                const LocalIslandDesc &d2 = g_isl.islands[k2];
                if(d2.n_members < ML_ISL_MIN_MEMBERS) {continue;}
                const Vec3<double> dp = isl_min_image(Vec3<double>{d2.com_pos[0], d2.com_pos[1], d2.com_pos[2]}, cp);
                const double dist = dp.norm();
                const double T_pair = 2.0 * All.G * d2.mass / std::max(dist*dist*dist, 1.0e-9);
                if(T_pair / T_int > gamma_nb) {gamma_nb = T_pair / T_int;}
                const Vec3<double> dv{d2.com_vel[0] - cv[0], d2.com_vel[1] - cv[1], d2.com_vel[2] - cv[2]};
                /* In comoving coords: d(x_comov)/dt_phys = v_canon / a^2 */
                const double v_scale = All.ComovingIntegrationOn ? (1.0 / (a_fac * a_fac)) : 1.0;
                const double v_close = -v_scale * (dp[0]*dv[0] + dp[1]*dv[1] + dp[2]*dv[2]) / std::max(dist, 1.0e-9);
                if(v_close > 0.0) {
                    const double t_app = 0.25 * std::max(0.0, dist - 1.2 * (d.r50 + d2.r50)) / v_close;
                    if(t_app < dt_approach) {dt_approach = t_app;}
                }
            }
            /* Fold in distributed Type-5 sink/BH tidal & approach guards (zero global sink count cap). */
            if(glob_sink_gamma[k] > gamma_nb) {gamma_nb = glob_sink_gamma[k];}
            if(glob_sink_dtapp[k] < dt_approach) {dt_approach = glob_sink_dtapp[k];}
            d.gamma_tide = gamma_nb;
            /* Enforce both 0.06*tdyn and smooth_model_dt_stab so nsub<=64 never violates dt_sub_lim. */
            const double dt_t2_stab_cap = 64.0 * std::min(0.06 * d.tdyn, smooth_model_dt_stab(d));

            /* Helper: cap and align a candidate physical window duration dt_req into a legal active timebin. */
            auto align_window_bin = [&](double dt_req, int &bin_out, integertime &ti_bin_out) -> bool {
                double dt_c = dt_req;
                if(dt_c > dt_approach) {dt_c = dt_approach;}
                if(All.ComovingIntegrationOn) {dt_c *= hubble_function(All.Time);}
                if(dt_c > All.MaxSizeTimestep) {dt_c = All.MaxSizeTimestep;}
                integertime ti_c = (integertime)(dt_c / All.Timebase_interval);
#ifdef PMGRID
                if(ti_c > ti_pm_rem_global) {ti_c = ti_pm_rem_global;}
#endif
                if(ti_c < 2) {return false;}
                integertime ti_pow2 = TIMEBASE >> 1;
                while(ti_pow2 > ti_c && ti_pow2 > 1) {ti_pow2 >>= 1;}
                if(ti_pow2 < 2) {return false;}
                int b = get_timestep_bin(ti_pow2);
                if(b >= TIMEBINS) {b = TIMEBINS - 1;}
                if(b < 1) {b = 1;}
                while(b > 1 && TimeBinActive[b] == 0) {b--;}
                if(b < 1 || TimeBinActive[b] == 0) {return false;}
                bin_out = b;
                ti_bin_out = GET_INTEGERTIME_FROM_TIMEBIN(b);
                return (ti_bin_out >= 2);
            };

            /* 3. Physical admission gates & Tier selection:
             *    - Large cores/halos (N > 256): O(N) smooth-potential Tier 2 gated by force_resid, virial, tide.
             *    - Compact clusters (32 <= N <= 256): Tier 1 (exact O(N^2) KDK) + ML-advised graduation to Tier 2. */
            const bool is_large_core = (d.n_members > ML_ISL_DIRECT_MAX);
            if(d.virial > 2.2) {
                g_isl.total_refused_islands++; g_isl.stat_refused_virial++;
                if(ThisTask == 0 && g_isl.total_refused_islands <= 8) {
                    printf("ML_LOCAL_ISLANDS: refused island %u (reason=virial, N=%d, r50=%.4g, vir=%.2f, res=%.3f, gam=%.3f)\n",
                           d.island_id, d.n_members, d.r50, d.virial, force_resid, gamma_nb);
                    fflush(stdout);
                }
                retire_island();
                continue;
            }
            if(gamma_nb > ML_ISL_GAMMA_MAX || dt_approach < 0.25 * d.tdyn) {
                g_isl.total_refused_islands++; g_isl.stat_refused_tide++;
                if(ThisTask == 0 && g_isl.total_refused_islands <= 8) {
                    printf("ML_LOCAL_ISLANDS: refused island %u (reason=tide, N=%d, r50=%.4g, vir=%.2f, res=%.3f, gam=%.3f, dt_app/tdyn=%.3f)\n",
                           d.island_id, d.n_members, d.r50, d.virial, force_resid, gamma_nb, dt_approach / std::max(d.tdyn, 1.0e-30));
                    fflush(stdout);
                }
                retire_island();
                continue;
            }

            int bin = 0;
            integertime ti_bin = 0;
            const double win_tdyn  = (All.ML_IslandWindowTdyn > 0.0) ? All.ML_IslandWindowTdyn : 1.5;
            if(is_large_core) {
                if(!fit_ok || force_resid > resid_max) {
                    g_isl.total_refused_islands++; g_isl.stat_refused_resid++;
                    if(ThisTask == 0 && g_isl.total_refused_islands <= 8) {
                        printf("ML_LOCAL_ISLANDS: refused island %u (reason=resid, N=%d, r50=%.4g, vir=%.2f, res=%.3f, fit_ok=%d)\n",
                               d.island_id, d.n_members, d.r50, d.virial, force_resid, (int)fit_ok);
                        fflush(stdout);
                    }
                    retire_island();
                    continue;
                }
                if(!align_window_bin(std::min(win_tdyn * d.tdyn, dt_t2_stab_cap), bin, ti_bin)) {
                    retire_island();
                    continue;
                }
                /* Cap Tier-2 window promotion at <= +3 timebins (8x) above the innermost member's native
                 * gravitational timestep so inner-cusp orbits stay resolved by nsub<=64 without r50 puffing. */
                if(bin > glob_min_bin + 3) {
                    bin = glob_min_bin + 3;
                    if(bin >= TIMEBINS) {bin = TIMEBINS - 1;}
                    while(bin > 1 && TimeBinActive[bin] == 0) {bin--;}
                    ti_bin = GET_INTEGERTIME_FROM_TIMEBIN(bin);
                }
                if(bin < glob_min_bin + 1 || ti_bin < 2 || TimeBinActive[bin] == 0) {
                    retire_island();
                    continue;
                }
                d.tier = 2;
                d.uses_smooth_ext = 1;
                const Vec3<double> a_com_v{d.com_acc[0], d.com_acc[1], d.com_acc[2]};
                for(int i : loc_idx) {P[i].ML_IslandExtAccel = a_com_v;}
            } else {
                /* Compact cluster (N <= 256): try ML-advised Tier-2 smooth KDK when quiet & well-fitted,
                 * otherwise fall back to exact O(N^2) direct-sum Tier 1 (cost-gated BEFORE paying O(N^2)!). */
                bool use_t2 = false;
                const double compact_resid_lim = std::max(0.38, resid_max);
                const bool quiet_virial = fit_ok
                                       && (fabs(d.virial - 1.0) <= ML_ISL_VIR_TOL)
                                       && (gamma_nb <= ML_ISL_GAMMA_TIER2)
                                       && (force_resid <= compact_resid_lim);
                if(quiet_virial && g_isl.advisor.n_updates >= 16) {
                    g_isl.tier2_eligible_count++;
                    const bool shadow_audit = ((g_isl.tier2_eligible_count % 16) == 0);
                    int bin2 = 0;
                    integertime ti_bin2 = 0;
                    const double t2_compact_win = std::min(std::max(2.0, win_tdyn) * d.tdyn, dt_t2_stab_cap);
                    if(!shadow_audit && align_window_bin(t2_compact_win, bin2, ti_bin2) && bin2 >= glob_min_bin + 1) {
                        const double dD2 = isl_table_factor(DriftTable, (long long)All.Ti_Current,
                                                            (long long)(All.Ti_Current + ti_bin2));
                        const double dt_phys2 = All.ComovingIntegrationOn ? fabs(dD2) * a_fac * a_fac : fabs(dD2);
                        const double feat[4] = {log((double)d.n_members / 100.0), d.virial - 1.0,
                                                log(force_resid + 1.0e-4), dt_phys2 / std::max(d.tdyn, 1.0e-6)};
                        const double pred_err = exp(advisor_predict_log_err(g_isl.advisor, feat));
                        if(pred_err < 0.08) {
                            use_t2 = true;
                            bin = bin2;
                            ti_bin = ti_bin2;
                        }
                    }
                }
                if(use_t2) {
                    d.tier = 2;
                    d.uses_smooth_ext = 1;
                    const Vec3<double> a_com_v{d.com_acc[0], d.com_acc[1], d.com_acc[2]};
                    for(int i : loc_idx) {P[i].ML_IslandExtAccel = a_com_v;}
                } else {
                    /* Cost-gate Tier 1 BEFORE paying for opening O(N^2) direct-sum force split (cap <= 6.4 tdyn = 128 substeps)! */
                    if(!align_window_bin(std::min(win_tdyn, 6.4) * d.tdyn, bin, ti_bin) || bin < glob_min_bin + 2) {
                        retire_island();
                        continue;
                    }
                    std::vector<IslandMemberRec> pack;
                    std::vector<int> loc_idx_g;
                    gather_island_members(d.island_id, d.gen, d.owner_rank, false, pack, loc_idx_g);
                    if(ThisTask == d.owner_rank && !pack.empty()) {
                        double W_dir = 0.0;
                        compute_pack_internal_accel(pack, cp, W_dir);
                    }
                    std::vector<IslandMemberRec> loc_back;
                    scatter_island_members(d.owner_rank, pack, (int)loc_idx_g.size(), loc_back);
                    double loc_ext[5] = {0.0}, glob_ext[5] = {0.0};
                    for(size_t m = 0; m < loc_idx_g.size(); m++) {
                        const int i = loc_idx_g[m];
                        const Vec3<double> a_int{loc_back[m].acc_int[0], loc_back[m].acc_int[1], loc_back[m].acc_int[2]};
                        P[i].ML_IslandExtAccel = P[i].GravAccel - a_int;
                        const double pm = P[i].Mass;
                        for(int q = 0; q < 3; q++) {loc_ext[q] += pm * P[i].ML_IslandExtAccel[q];}
                        loc_ext[3] += pm;
                        loc_ext[4] += pm * a_int.norm();
                    }
                    MPI_Allreduce(loc_ext, glob_ext, 5, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                    const Vec3<double> a_ext_mean = (glob_ext[3] > 0.0)
                        ? Vec3<double>{glob_ext[0]/glob_ext[3], glob_ext[1]/glob_ext[3], glob_ext[2]/glob_ext[3]}
                        : Vec3<double>{0.0, 0.0, 0.0};
                    double loc_diff = 0.0, glob_diff = 0.0;
                    for(int i : loc_idx_g) {loc_diff += P[i].Mass * (P[i].ML_IslandExtAccel - a_ext_mean).norm();}
                    MPI_Allreduce(&loc_diff, &glob_diff, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                    const double interloper_ratio = (glob_ext[4] > 0.0) ? (glob_diff / glob_ext[4]) : 9.99;
                    if(interloper_ratio > 0.30) {
                        /* Never bypass advisor veto/shadow via interloper fallback: refuse cleanly. */
                        g_isl.total_refused_islands++; g_isl.stat_refused_resid++;
                        retire_island();
                        continue;
                    }
                    d.tier = 1;
                    d.uses_smooth_ext = 0;
                }
            }

            d.group_timebin = bin;
            d.ti_open  = (long long)All.Ti_Current;
            d.ti_close = (long long)(All.Ti_Current + ti_bin);
            d.active   = 1;
            d.closed   = 0;
            any_active = 1;
            if(d.tier == 1) {g_isl.total_tier1_windows++;} else {g_isl.total_tier2_windows++;}

            if(ThisTask == 0 && (All.Ti_Current == 0 || g_isl.total_tier1_windows + g_isl.total_tier2_windows <= 20)) {
                printf("ML_LOCAL_ISLANDS: admitted island %u (N=%d, tier=%d, r50=%.4g, vir=%.2f, res=%.3f, gam=%.3f, bin=%d, dt=%.4g)\n",
                       d.island_id, d.n_members, d.tier, d.r50, d.virial, d.force_resid, d.gamma_tide, bin, ti_bin * All.Timebase_interval);
                fflush(stdout);
            }
        }
    }
    g_isl.has_any_active = any_active;
    const long long tot_wins = g_isl.total_tier1_windows + g_isl.total_tier2_windows;
    if(ThisTask == 0 && (did_discover || (tot_wins > 0 && (tot_wins % 25) == 0))) {
        printf("ML_LOCAL_ISLANDS summary: tier1_windows=%lld tier2_windows=%lld refused=%lld "
               "(discover=%lld cands_max=%lld ref_size=%lld ref_vir=%lld ref_res=%lld ref_tide=%lld chord=%lld repair=%lld)\n",
               g_isl.total_tier1_windows, g_isl.total_tier2_windows, g_isl.total_refused_islands,
               g_isl.stat_discover_calls, g_isl.stat_cands_max, g_isl.stat_refused_size,
               g_isl.stat_refused_virial, g_isl.stat_refused_resid, g_isl.stat_refused_tide,
               g_isl.stat_chord_closes, g_isl.stat_tree_repairs);
        fflush(stdout);
    }
}

/* Called right after do_first_halfstep_kick(): lock post-kick1 anchors and assign drift velocities.
 * For Tier-2 islands, pre-solve the smooth-potential KDK to d.ti_close and set chord velocity
 * v_chord = (x_end - x_0) / dD_window so GIZMO's ordinary drift + force_update_tree carry both
 * P[i].Pos and all tree node CoMs continuously to x_end (eliminating close-time tree rebuilds!). */
void ml_local_islands_open_windows(void)
{
    if(!g_isl.has_any_active) {return;}

    std::vector<int> open_ids;
    for(int k = 0; k < g_isl.n_islands; k++) {
        const LocalIslandDesc &d = g_isl.islands[k];
        if(d.active && d.ti_open == (long long)All.Ti_Current) {open_ids.push_back(k);}
    }
    if(open_ids.empty()) {return;}

    ensure_local_index_cache();
    const int n_open = (int)open_ids.size();
    std::vector<double> loc_v(4 * n_open, 0.0), glob_v(4 * n_open, 0.0);
    std::vector<std::vector<int>> open_loc(g_isl.n_islands);
    std::vector<int> open_t2_ids;
    for(int m = 0; m < n_open; m++) {
        const int k = open_ids[m];
        const LocalIslandDesc &d = g_isl.islands[k];
        open_loc[k].reserve(g_idx_cache.members[k].size());
        for(int idx : g_idx_cache.members[k]) {
            if(idx >= 0 && idx < NumPart && P[idx].Mass > 0.0
               && P[idx].ML_IslandID == d.island_id && P[idx].ML_IslandGen == d.gen) {
                P[idx].ML_AnchorPos = P[idx].Pos;
                P[idx].ML_AnchorVel = P[idx].Vel;
                P[idx].ML_AnchorTi  = All.Ti_Current;
                open_loc[k].push_back(idx);
                loc_v[4 * m + 0] += P[idx].Mass;
                for(int q = 0; q < 3; q++) {loc_v[4 * m + 1 + q] += P[idx].Mass * P[idx].Vel[q];}
            }
        }
    }
    MPI_Allreduce(loc_v.data(), glob_v.data(), 4 * n_open, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    for(int m = 0; m < n_open; m++) {
        const int k = open_ids[m];
        LocalIslandDesc &d = g_isl.islands[k];
        if(glob_v[4 * m + 0] > 0.0) {
            for(int q = 0; q < 3; q++) {d.com_vel[q] = glob_v[4 * m + 1 + q] / glob_v[4 * m + 0];}
            if(d.tier == 2) {
                open_t2_ids.push_back(k);
            } else {
                const Vec3<double> vcom{d.com_vel[0], d.com_vel[1], d.com_vel[2]};
                for(int idx : open_loc[k]) {
                    P[idx].dp += (vcom - P[idx].Vel) * P[idx].Mass;
                    P[idx].Vel = vcom;
                    g_isl_open_dp_idx.push_back(idx);
                }
            }
        }
    }
    if(!open_t2_ids.empty()) {
        solve_islands_smooth_kdk_batched(open_t2_ids, open_loc, 0LL, SMOOTH_KDK_OPEN_CHORD, nullptr);
    }
}

/* Called right after find_next_sync_point_and_drift(), BEFORE gravity_tree().
 * O(1) no-op on fine ticks where no island window is closing! */
void ml_local_islands_close_due_windows(void)
{
    if(!g_isl.has_any_active) {return;}

    int any_due = 0;
    for(int k = 0; k < g_isl.n_islands; k++) {
        const LocalIslandDesc &d = g_isl.islands[k];
        if(d.active && !d.closed && All.Ti_Current >= d.ti_close) {any_due = 1; break;}
    }
    if(!any_due) {return;}

    /* Collect local members of due islands from the centralized invalidatable index cache (zero NumPart scan). */
    ensure_local_index_cache();
    std::vector<std::vector<int>> due_loc(g_isl.n_islands);
    std::vector<int> due_t2_ids;
    for(int k = 0; k < g_isl.n_islands; k++) {
        const LocalIslandDesc &d = g_isl.islands[k];
        if(!d.active || d.closed || All.Ti_Current < d.ti_close) {continue;}
        const auto &cached = g_idx_cache.members[k];
        due_loc[k].reserve(cached.size());
        for(int i : cached) {
            if(i >= 0 && i < NumPart && P[i].Mass > 0.0 && P[i].ML_IslandID == d.island_id && P[i].ML_IslandGen == d.gen) {
                due_loc[k].push_back(i);
            }
        }
        if(d.tier == 2) {due_t2_ids.push_back(k);}
    }

    int closed_any = 0, closed_tier1 = 0;
    double loc_max_dx_ratio = 0.0;
    std::vector<int> dirty_indices;
    if(!due_t2_ids.empty()) {
        /* Batched distributed O(N_loc) Tier-2 smooth-potential KDK (1 collective per substep across all due islands). */
        loc_max_dx_ratio = solve_islands_smooth_kdk_batched(due_t2_ids, due_loc, (long long)All.Ti_Current,
                                                            SMOOTH_KDK_CLOSE_COMMIT, &dirty_indices);
        for(int k : due_t2_ids) {g_isl.islands[k].closed = 1;}
        closed_any = 1;
    }

    for(int k = 0; k < g_isl.n_islands; k++) {
        LocalIslandDesc &d = g_isl.islands[k];
        if(!d.active || d.closed || All.Ti_Current < d.ti_close) {continue;}
        if(d.tier == 2) {continue;}

        std::vector<IslandMemberRec> pack;
        std::vector<int> loc_idx;
        gather_island_members(d.island_id, d.gen, d.owner_rank, true, pack, loc_idx);

        double obs_sample[5] = {0.0};
        if(ThisTask == d.owner_rank && !pack.empty()) {
            /* Paired Tier-1 exact vs Tier-2 3D smooth-KDK evaluation from the same opening anchors. */
            std::vector<IslandMemberRec> pack_t2 = pack;
            solve_island_tier1_exact(pack, d);
            solve_island_tier2_phase(pack_t2, d);
            auto measure_r50_sig = [&](const std::vector<IslandMemberRec> &p, double &sig_out) -> double {
                const Vec3<double> ref{p[0].pos[0], p[0].pos[1], p[0].pos[2]};
                double M_s = 0.0, dp_s[3] = {0,0,0}, v_s[3] = {0,0,0};
                for(const auto &r : p) {
                    const Vec3<double> dp = isl_min_image(Vec3<double>{r.pos[0], r.pos[1], r.pos[2]}, ref);
                    M_s += r.mass;
                    for(int q = 0; q < 3; q++) {dp_s[q] += r.mass * dp[q]; v_s[q] += r.mass * r.vel[q];}
                }
                const Vec3<double> cp{ref[0] + dp_s[0]/M_s, ref[1] + dp_s[1]/M_s, ref[2] + dp_s[2]/M_s};
                const Vec3<double> cv{v_s[0]/M_s, v_s[1]/M_s, v_s[2]/M_s};
                std::vector<double> rs(p.size());
                double vv = 0.0;
                for(size_t i = 0; i < p.size(); i++) {
                    rs[i] = isl_min_image(Vec3<double>{p[i].pos[0], p[i].pos[1], p[i].pos[2]}, cp).norm();
                    const double dvx = p[i].vel[0] - cv[0], dvy = p[i].vel[1] - cv[1], dvz = p[i].vel[2] - cv[2];
                    vv += p[i].mass * (dvx*dvx + dvy*dvy + dvz*dvz);
                }
                sig_out = sqrt(std::max(1.0e-12, vv / M_s));
                std::nth_element(rs.begin(), rs.begin() + rs.size()/2, rs.end());
                return std::max(1.0e-5, rs[rs.size()/2]);
            };
            double sig_t1 = 1.0, sig_t2 = 1.0;
            const double r50_t1 = measure_r50_sig(pack, sig_t1);
            const double r50_t2 = measure_r50_sig(pack_t2, sig_t2);
            const double rel_err = std::max(fabs(r50_t2 - r50_t1) / std::max(r50_t1, 1.0e-5),
                                            fabs(sig_t2 - sig_t1) / std::max(sig_t1, 1.0e-5));
            const double dD_w = isl_table_factor(DriftTable, d.ti_open, d.ti_close);
            const double a_f = All.ComovingIntegrationOn ? All.Time : 1.0;
            const double dt_w = All.ComovingIntegrationOn ? fabs(dD_w) * a_f * a_f : fabs(dD_w);
            obs_sample[0] = 1.0;
            obs_sample[1] = dt_w / std::max(d.tdyn, 1.0e-6);
            obs_sample[2] = log(rel_err + 1.0e-4);
        }
        MPI_Bcast(obs_sample, 3, MPI_DOUBLE, d.owner_rank, MPI_COMM_WORLD);
        if(obs_sample[0] > 0.5) {
            const double feat[4] = {log((double)d.n_members / 100.0), d.virial - 1.0,
                                    log(d.force_resid + 1.0e-4), obs_sample[1]};
            advisor_sgd_step(g_isl.advisor, feat, obs_sample[2]);
        }

        std::vector<IslandMemberRec> loc_back;
        scatter_island_members(d.owner_rank, pack, (int)loc_idx.size(), loc_back);

        for(size_t m = 0; m < loc_idx.size(); m++) {
            const int i = loc_idx[m];
            const Vec3<double> new_pos{loc_back[m].pos[0], loc_back[m].pos[1], loc_back[m].pos[2]};
            const Vec3<double> new_vel{loc_back[m].vel[0], loc_back[m].vel[1], loc_back[m].vel[2]};
            P[i].dp += (new_vel - P[i].Vel) * P[i].Mass;
            P[i].Pos = new_pos;
            P[i].Vel = new_vel;
            P[i].Ti_current = All.Ti_Current;
#ifdef ADAPTIVE_TREEFORCE_UPDATE
            /* Force a fresh tree-force walk on window close so ADAPTIVE_TREEFORCE_UPDATE never reuses stale t_open GravAccel! */
            P[i].time_since_last_treeforce = 1.0e30;
#endif
            g_isl_close_dp_idx.push_back(i);
            dirty_indices.push_back(i);
        }
        d.closed = 1;
        closed_any = 1;
        closed_tier1 = 1;
    }

    if(closed_any) {
        double glob_max_dx_ratio = 0.0;
        MPI_Allreduce(&loc_max_dx_ratio, &glob_max_dx_ratio, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if(!dirty_indices.empty()) {
            gizmo_mark_kernel_radius_dirty_indices(dirty_indices.data(), (int)dirty_indices.size());
        }
        gpu_particles_arena_invalidate();
        if(closed_tier1 || glob_max_dx_ratio > 0.25) {
            g_isl_tree_repair_needed = 1;
            g_isl.stat_tree_repairs++;
        } else {
            g_isl.stat_chord_closes++;
        }
    }
}

void ml_local_islands_on_tree_step(int rebuilt_tree)
{
    long long id_ep = 0, el_ep = 0;
    ghost_exchange_topology_stamp(&id_ep, &el_ep);
    if(rebuilt_tree) {
        /* Tree rebuild constructs node velocities directly from P[].Vel (bypassing force_update_tree),
         * so zero any island-written P[i].dp ledgers that were not yet consumed to prevent double-application. */
        auto zero_list = [](std::vector<int> &v) {
            for(int i : v) {
                if(i >= 0 && i < NumPart) {P[i].dp = {};}
            }
            v.clear();
        };
        if(!g_isl_carried_dp_idx.empty()) {
            if(id_ep == g_isl_carried_id_ep && el_ep == g_isl_carried_el_ep) {
                zero_list(g_isl_carried_dp_idx);
            } else {
                /* Particle layout changed since previous close; clear via refreshed membership cache. */
                g_isl_carried_dp_idx.clear();
                ensure_local_index_cache();
                for(int k = 0; k < g_isl.n_islands; k++) {
                    for(int i : g_idx_cache.members[k]) {
                        if(i >= 0 && i < NumPart) {P[i].dp = {};}
                    }
                }
            }
        }
        zero_list(g_isl_open_dp_idx);
        zero_list(g_isl_close_dp_idx);
    } else {
        /* Tree is reused: force_update_tree() right below consumes ActiveParticleList's P[].dp
         * (which includes g_isl_carried_dp_idx and g_isl_open_dp_idx), while g_isl_close_dp_idx
         * joins ActiveParticleList on this step and will be consumed on the next step. */
        g_isl_carried_dp_idx.swap(g_isl_close_dp_idx);
        g_isl_carried_id_ep = id_ep;
        g_isl_carried_el_ep = el_ep;
        g_isl_close_dp_idx.clear();
        g_isl_open_dp_idx.clear();
    }
}

namespace {
struct SnapBackup { int idx; Vec3<double> pos; Vec3<double> vel; };
std::vector<SnapBackup> g_snap_backup;
} // anonymous namespace

/* Materialize true physical member positions & velocities before savepositions()
 * so snapshots at t=0 or any mid-window time never see frozen V_com drift velocities. */
void ml_local_islands_snapshot_begin(void)
{
    if(!g_isl.has_any_active) {return;}
    ml_local_islands_close_due_windows();
    g_snap_backup.clear();

    ensure_local_index_cache();
    for(int k = 0; k < g_isl.n_islands; k++) {
        LocalIslandDesc &d = g_isl.islands[k];
        if(!d.active || d.closed || All.Ti_Current >= d.ti_close) {continue;}

        std::vector<int> loc_idx;
        const auto &cached = g_idx_cache.members[k];
        loc_idx.reserve(cached.size());
        for(int i : cached) {
            if(i >= 0 && i < NumPart && P[i].Mass > 0.0 && P[i].ML_IslandID == d.island_id && P[i].ML_IslandGen == d.gen) {
                loc_idx.push_back(i);
            }
        }
        if((long long)All.Ti_Current <= d.ti_open) {
            for(int i : loc_idx) {
                g_snap_backup.push_back({i, P[i].Pos, P[i].Vel});
                P[i].Pos = P[i].ML_AnchorPos;
                P[i].Vel = P[i].ML_AnchorVel;
            }
        } else if(d.tier == 2) {
            for(int i : loc_idx) {g_snap_backup.push_back({i, P[i].Pos, P[i].Vel});}
            solve_island_smooth_kdk_local(d, loc_idx, (long long)All.Ti_Current);
        } else {
            std::vector<IslandMemberRec> pack;
            std::vector<int> loc_idx_g;
            gather_island_members(d.island_id, d.gen, d.owner_rank, true, pack, loc_idx_g);
            if(ThisTask == d.owner_rank && !pack.empty()) {
                LocalIslandDesc d_tmp = d;
                d_tmp.ti_close = (long long)All.Ti_Current;
                solve_island_tier1_exact(pack, d_tmp);
            }
            std::vector<IslandMemberRec> loc_back;
            scatter_island_members(d.owner_rank, pack, (int)loc_idx_g.size(), loc_back);
            for(size_t m = 0; m < loc_idx_g.size(); m++) {
                const int i = loc_idx_g[m];
                g_snap_backup.push_back({i, P[i].Pos, P[i].Vel});
                P[i].Pos = Vec3<double>{loc_back[m].pos[0], loc_back[m].pos[1], loc_back[m].pos[2]};
                P[i].Vel = Vec3<double>{loc_back[m].vel[0], loc_back[m].vel[1], loc_back[m].vel[2]};
            }
        }
    }
}

void ml_local_islands_snapshot_end(void)
{
    for(const auto &b : g_snap_backup) {
        P[b.idx].Pos = b.pos;
        P[b.idx].Vel = b.vel;
    }
    g_snap_backup.clear();
}

/* Called at the start of do_second_halfstep_kick() so closing islands receive
 * exact fresh external accelerations at t_close. */
void ml_local_islands_refresh_ext_accel_before_kick2(void)
{
    if(!g_isl.has_any_active || All.Ti_Current == 0) {return;}

    int any_due = 0;
    for(int k = 0; k < g_isl.n_islands; k++) {
        const LocalIslandDesc &d = g_isl.islands[k];
        if(d.active && d.closed && All.Ti_Current >= d.ti_close) {any_due = 1; break;}
    }
    if(!any_due) {return;}

    ensure_local_index_cache();
    std::vector<std::vector<int>> due_loc(g_isl.n_islands);
    for(int k = 0; k < g_isl.n_islands; k++) {
        const LocalIslandDesc &d = g_isl.islands[k];
        if(!d.active || !d.closed || All.Ti_Current < d.ti_close) {continue;}
        const auto &cached = g_idx_cache.members[k];
        due_loc[k].reserve(cached.size());
        for(int i : cached) {
            if(i >= 0 && i < NumPart && P[i].Mass > 0.0 && P[i].ML_IslandID == d.island_id && P[i].ML_IslandGen == d.gen) {
                due_loc[k].push_back(i);
            }
        }
    }

    for(int k = 0; k < g_isl.n_islands; k++) {
        LocalIslandDesc &d = g_isl.islands[k];
        if(!d.active || !d.closed || All.Ti_Current < d.ti_close) {continue;}

        if(d.uses_smooth_ext) {
            /* Zero-gather/scatter refresh of smooth CoM external acceleration a_com(t_close). */
            double loc_a[4] = {0.0}, glob_a[4] = {0.0};
            for(int i : due_loc[k]) {
                const double pm = P[i].Mass;
                loc_a[0] += pm;
                for(int q = 0; q < 3; q++) {loc_a[1 + q] += pm * P[i].GravAccel[q];}
            }
            MPI_Allreduce(loc_a, glob_a, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            if(glob_a[0] > 0.0) {
                const Vec3<double> a_com_v{glob_a[1]/glob_a[0], glob_a[2]/glob_a[0], glob_a[3]/glob_a[0]};
                for(int i : due_loc[k]) {P[i].ML_IslandExtAccel = a_com_v;}
            }
            continue;
        }

        std::vector<IslandMemberRec> pack;
        std::vector<int> loc_idx;
        gather_island_members(d.island_id, d.gen, d.owner_rank, false, pack, loc_idx);

        if(ThisTask == d.owner_rank && !pack.empty()) {
            const Vec3<double> ref{pack[0].pos[0], pack[0].pos[1], pack[0].pos[2]};
            double M = 0.0, dpos[3] = {0,0,0};
            for(const auto &r : pack) {
                const Vec3<double> dp = isl_min_image(Vec3<double>{r.pos[0], r.pos[1], r.pos[2]}, ref);
                M += r.mass;
                for(int q = 0; q < 3; q++) {dpos[q] += r.mass * dp[q];}
            }
            const Vec3<double> cp{ref[0] + dpos[0]/M, ref[1] + dpos[1]/M, ref[2] + dpos[2]/M};
            double W_tmp = 0.0;
            compute_pack_internal_accel(pack, cp, W_tmp);
        }

        std::vector<IslandMemberRec> loc_back;
        scatter_island_members(d.owner_rank, pack, (int)loc_idx.size(), loc_back);

        for(size_t m = 0; m < loc_idx.size(); m++) {
            const int i = loc_idx[m];
            const Vec3<double> a_int{loc_back[m].acc_int[0], loc_back[m].acc_int[1], loc_back[m].acc_int[2]};
            P[i].ML_IslandExtAccel = P[i].GravAccel - a_int;
        }
    }
}

#endif /* ML_LOCAL_ISLANDS */
