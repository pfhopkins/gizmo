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

#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../mesh/kernel.h"
#include "../mesh/gpu_neighbor_list.h"
#include "../system/gpu_particles_arena.h"

#ifdef ML_LOCAL_ISLANDS

#include "local_islands.h"

namespace {

constexpr int    ML_ISL_MIN_MEMBERS = 32;
constexpr int    ML_ISL_DIRECT_MAX  = 512;   /* Tier 1 exact direct-sum ceiling */
constexpr int    ML_ISL_MAX_MEMBERS = 512;   /* v1 admits self-bound clusters up to 512 members */
constexpr double ML_ISL_GAMMA_TIER2 = 0.08;  /* max tidal ratio for Tier 2 jump */
constexpr double ML_ISL_GAMMA_MAX   = 0.35;  /* max tidal ratio for any island */
constexpr double ML_ISL_VIR_TOL     = 0.35;  /* |2T/|W| - 1| tolerance for Tier 2 */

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
    int top_sync_counter;
    long long total_tier1_windows;
    long long total_tier2_windows;
    long long total_refused_islands;
    long long tier2_eligible_count;
    IslandWindowAdvisor advisor;
};

LocalIslandsState g_isl = {};
int g_isl_initialized = 0;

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

static inline double isl_box_wrap_1d(double x, double L)
{
    if(L <= 0.0) {return x;}
    while(x < 0.0) {x += L;}
    while(x >= L)  {x -= L;}
    return x;
}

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
        double *rx_d = static_cast<double *>(gizmo_gpu_alloc_shared(3 * n * sizeof(double), "isl_rx"));
        double *m_d  = static_cast<double *>(gizmo_gpu_alloc_shared(n * sizeof(double), "isl_m"));
        double *h_d  = static_cast<double *>(gizmo_gpu_alloc_shared(n * sizeof(double), "isl_h"));
        double *a_d  = static_cast<double *>(gizmo_gpu_alloc_shared(3 * n * sizeof(double), "isl_a"));
        const bool use_dev = (rx_d && m_d && h_d && a_d);

        if(use_dev) {
            for(int i = 0; i < n; i++) {
                const Vec3<double> r = isl_min_image(Vec3<double>{pack[i].pos[0], pack[i].pos[1], pack[i].pos[2]}, c_pos);
                rx_d[3*i+0] = r[0]; rx_d[3*i+1] = r[1]; rx_d[3*i+2] = r[2];
                m_d[i] = pack[i].mass;
                h_d[i] = pack[i].h_soft;
            }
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
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(rx_d);
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(m_d);
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(h_d);
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(a_d);
            return;
        }
        if(rx_d) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(rx_d);}
        if(m_d)  {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(m_d);}
        if(h_d)  {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(h_d);}
        if(a_d)  {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(a_d);}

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

    const double dt_phys = isl_table_factor(DriftTable, d.ti_open, d.ti_close);
    int nsub = (int)ceil(fabs(dt_phys) / std::max(0.05 * d.tdyn, 1.0e-6));
    if(nsub < 8)   {nsub = 8;}
    if(nsub > 128) {nsub = 128;}

    const long long dti_tot = d.ti_close - d.ti_open;
    double W_tmp = 0.0;
    /* Pack rel coords for compute_pack_internal_accel around origin */
    const Vec3<double> zero_c{0.0, 0.0, 0.0};
    for(int i = 0; i < n; i++) {
        pack[i].pos[0] = rx[i][0]; pack[i].pos[1] = rx[i][1]; pack[i].pos[2] = rx[i][2];
    }
    compute_pack_internal_accel(pack, zero_c, W_tmp);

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

/* Tier 2: O(N) energy- and angular-momentum-preserving orbital-plane phase
 * advance over arbitrary jump lengths (1..100+ t_dyn) in a Plummer-matched
 * potential, with exact internal CoM and linear momentum projection. */
static void solve_island_tier2_phase(std::vector<IslandMemberRec> &pack, const LocalIslandDesc &d)
{
    const int n = (int)pack.size();
    if(n <= 1 || d.ti_close <= d.ti_open) {return;}

    const Vec3<double> c_open{d.com_pos[0], d.com_pos[1], d.com_pos[2]};
    const Vec3<double> v_com{d.com_vel[0], d.com_vel[1], d.com_vel[2]};
    const double dD_tot = isl_table_factor(DriftTable, d.ti_open, d.ti_close);
    const double dK_tot = isl_table_factor(GravKickTable, d.ti_open, d.ti_close);
    const double dt_eff = sqrt(fabs(dD_tot * dK_tot));
    const Vec3<double> c_close = c_open + v_com * dD_tot;

    const double a_eff = std::max(1.0e-6, d.r50 / 1.305);
    const double GM = All.G * d.mass;

    std::vector<Vec3<double>> rx(n), rv(n);
    Vec3<double> xm{0,0,0}, vm{0,0,0};
    double M_tot = 0.0;
    for(int i = 0; i < n; i++) {
        const Vec3<double> r = isl_min_image(Vec3<double>{pack[i].pos[0], pack[i].pos[1], pack[i].pos[2]}, c_open);
        const Vec3<double> v{pack[i].vel[0] - v_com[0], pack[i].vel[1] - v_com[1], pack[i].vel[2] - v_com[2]};
        const double rm = r.norm();
        const double omega = sqrt(GM / pow(rm*rm + a_eff*a_eff, 1.5));
        const double dphi = fmod(omega * dt_eff, 2.0 * M_PI);
        const Vec3<double> L{r[1]*v[2] - r[2]*v[1], r[2]*v[0] - r[0]*v[2], r[0]*v[1] - r[1]*v[0]};
        const double Lm = L.norm();
        Vec3<double> rn = r, vn = v;
        if(Lm > 1.0e-12) {
            const Vec3<double> nh = L * (1.0 / Lm);
            const double cp = cos(dphi), sp = sin(dphi);
            const Vec3<double> nhxr{nh[1]*r[2] - nh[2]*r[1], nh[2]*r[0] - nh[0]*r[2], nh[0]*r[1] - nh[1]*r[0]};
            const Vec3<double> nhxv{nh[1]*v[2] - nh[2]*v[1], nh[2]*v[0] - nh[0]*v[2], nh[0]*v[1] - nh[1]*v[0]};
            const double ndr = nh[0]*r[0] + nh[1]*r[1] + nh[2]*r[2];
            const double ndv = nh[0]*v[0] + nh[1]*v[1] + nh[2]*v[2];
            rn = r * cp + nhxr * sp + nh * (ndr * (1.0 - cp));
            vn = v * cp + nhxv * sp + nh * (ndv * (1.0 - cp));
        }
        rx[i] = rn; rv[i] = vn;
        xm += rn * pack[i].mass;
        vm += vn * pack[i].mass;
        M_tot += pack[i].mass;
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

/* Gather all members of island_id across MPI ranks to owner_rank using MPI_Gatherv. */
static void gather_island_members(unsigned int island_id, unsigned int gen, int owner_rank,
                                  bool use_anchors, std::vector<IslandMemberRec> &pack_out,
                                  std::vector<int> &local_indices)
{
    local_indices.clear();
    std::vector<IslandMemberRec> loc_buf;
    for(int i = 0; i < NumPart; i++) {
        if(P[i].Mass > 0.0 && P[i].ML_IslandID == island_id && P[i].ML_IslandGen == gen) {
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

static void discover_bound_islands(void)
{
    /* Clear any prior inactive flags on active particles. */
    for(int i = 0; i < NumPart; i++) {
        P[i].ML_IslandID = 0;
        P[i].ML_IslandGen = 0;
    }
    g_isl.n_islands = 0;
    g_isl.has_any_active = 0;

    /* Estimate global median gravitational timestep dt_grav = sqrt(2 * eta * h_soft / |a|)
     * via a 64-bin log2 histogram (O(N), single MPI_Allreduce) so candidate selection targets
     * the actual fast-timestep bottleneck rather than raw |a| in smooth galaxy bulges. */
    constexpr int N_DT_BINS = 64;
    long long loc_hist[N_DT_BINS] = {0}, glob_hist[N_DT_BINS] = {0};
    long long loc_elig = 0, glob_elig = 0;
    const double eta2 = 2.0 * All.ErrTolIntAccuracy;
    auto dt_grav_of = [&](int idx) -> double {
        const double am = P[idx].GravAccel.norm();
        if(!(am > 0.0)) {return 0.0;}
        const double h = std::max(1.0e-12, All.ForceSoftening[P[idx].Type]);
        return sqrt(eta2 * h / am);
    };
    auto dt_to_bin = [](double dt) -> int {
        int b = (int)floor(log2(std::max(dt, 1.0e-30))) + 32;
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
    const double dt_med = ldexp(1.0, med_bin - 32);
    const double dt_cut = 0.45 * dt_med; /* >= ~2.2x faster than bulk collisionless median dt */

    std::vector<CandRec> loc_cands;
    for(int idx : ActiveParticleList) {
        if(!is_island_eligible_type(idx)) {continue;}
        const double dtg = dt_grav_of(idx);
        if(dtg > 0.0 && dtg <= dt_cut) {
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
    }

    int loc_nc = (int)loc_cands.size();
    long long loc_nc64 = (long long)loc_nc, tot_nc64 = 0;
    MPI_Allreduce(&loc_nc64, &tot_nc64, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if(tot_nc64 < ML_ISL_MIN_MEMBERS || tot_nc64 > 65536LL) {return;}
    const int tot_nc = (int)tot_nc64;

    std::vector<int> counts(NTask, 0), byte_counts(NTask, 0), byte_displs(NTask, 0);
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
    std::vector<unsigned int> cand_island_id;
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
        std::unordered_map<long long, std::vector<int>> grid;
        grid.reserve(tot_nc);
        for(int i = 0; i < tot_nc; i++) {
            const long long ix = (long long)floor(all_cands[i].pos[0] * inv_l);
            const long long iy = (long long)floor(all_cands[i].pos[1] * inv_l);
            const long long iz = (long long)floor(all_cands[i].pos[2] * inv_l);
            grid[cell_key(ix, iy, iz)].push_back(i);
        }
        const double l2 = l_link * l_link;
        for(const auto &kv : grid) {
            const auto &vec = kv.second;
            for(size_t a = 1; a < vec.size(); a++) {unite(vec[0], vec[a]);}
            const int rep = vec[0];
            const long long ix = (long long)floor(all_cands[rep].pos[0] * inv_l);
            const long long iy = (long long)floor(all_cands[rep].pos[1] * inv_l);
            const long long iz = (long long)floor(all_cands[rep].pos[2] * inv_l);
            for(int dx = -1; dx <= 1; dx++)
            for(int dy = -1; dy <= 1; dy++)
            for(int dz = -1; dz <= 1; dz++) {
                if(dx == 0 && dy == 0 && dz == 0) {continue;}
                auto it = grid.find(cell_key(ix + dx, iy + dy, iz + dz));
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
                d.com_pos[q] = ref[q] + dpos[q] / M;
                d.com_vel[q] = vel[q] / M;
            }
            std::vector<double> rs(mems.size());
            const Vec3<double> cp{d.com_pos[0], d.com_pos[1], d.com_pos[2]};
            for(size_t a = 0; a < mems.size(); a++) {
                const int ci = mems[a];
                rs[a] = isl_min_image(Vec3<double>{all_cands[ci].pos[0], all_cands[ci].pos[1], all_cands[ci].pos[2]}, cp).norm();
            }
            std::nth_element(rs.begin(), rs.begin() + rs.size() / 2, rs.end());
            d.r50 = std::max(1.0e-5, rs[rs.size() / 2]);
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
    g_isl_initialized = 1;
}

void ml_local_islands_finalize(void)
{
    if(ThisTask == 0 && (g_isl.total_tier1_windows > 0 || g_isl.total_tier2_windows > 0 || g_isl.total_refused_islands > 0)) {
        printf("ML_LOCAL_ISLANDS summary: tier1_windows=%lld tier2_windows=%lld refused=%lld\n",
               g_isl.total_tier1_windows, g_isl.total_tier2_windows, g_isl.total_refused_islands);
        fflush(stdout);
    }
    g_isl_initialized = 0;
}

void ml_local_islands_restart_buffer(void **ptr, size_t *nbytes)
{
    if(ptr)    {*ptr = &g_isl;}
    if(nbytes) {*nbytes = sizeof(g_isl);}
}

void ml_local_islands_post_restart(void) { g_isl_initialized = 1; }

void ml_local_islands_apply_frame_shift(const double delta[3])
{
#ifdef BOX_PERIODIC
    const double boxL[3] = {boxSize_X, boxSize_Y, boxSize_Z};
#endif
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
    }
}

void ml_local_islands_rescale_timeline(void)
{
    for(int k = 0; k < g_isl.n_islands; k++) {
        LocalIslandDesc &d = g_isl.islands[k];
        d.ti_open  /= 2;
        d.ti_close /= 2;
        if(d.group_timebin > 1) {d.group_timebin--;}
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

/* Called at the top of find_timesteps() after do_second_halfstep_kick().
 * O(1) zero-MPI no-op on fine ticks when no island is due or eligible. */
void ml_local_islands_prepare_step(void)
{
    if(!g_isl_initialized) {ml_local_islands_init();}
#ifdef FORCE_EQUAL_TIMESTEPS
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

#ifdef PMGRID
    /* On PM rollover ticks, take one native step so PM_Ti_endstep is known on the next tick. */
    if(All.PM_Ti_endstep <= All.Ti_Current) {
        for(int k = 0; k < g_isl.n_islands; k++) {g_isl.islands[k].active = 0;}
        g_isl.has_any_active = 0;
        return;
    }
#endif

    if(is_top_sync) {
        if((g_isl.top_sync_counter % 8) == 0) {
            discover_bound_islands();
        }
        g_isl.top_sync_counter++;
    }
    if(g_isl.n_islands <= 0) {return;}

    /* For each discovered island: refresh CoM, compute exact a_int, subtract from GravAccel -> ML_IslandExtAccel,
     * evaluate virial ratio & neighbor-approach / tidal caps, and assign Tier 1 or Tier 2 window. */
    int any_active = 0;
    for(int k = 0; k < g_isl.n_islands; k++) {
        LocalIslandDesc &d = g_isl.islands[k];
        if(d.active && All.Ti_Current < d.ti_close) {any_active = 1; continue;}

        std::vector<IslandMemberRec> pack;
        std::vector<int> loc_idx;
        gather_island_members(d.island_id, d.gen, d.owner_rank, false, pack, loc_idx);

        double metrics[10] = {0.0}; /* [0]=W_vir, [1]=T_kin, [2]=r50, [3]=n_pack, [4..6]=com_pos, [7..9]=com_vel */
        if(ThisTask == d.owner_rank && !pack.empty()) {
            /* Refresh CoM position and velocity from current member state (periodic-safe). */
            const Vec3<double> ref{pack[0].pos[0], pack[0].pos[1], pack[0].pos[2]};
            double M_sum = 0.0, dp_sum[3] = {0,0,0}, v_sum[3] = {0,0,0};
            for(const auto &r : pack) {
                const Vec3<double> dp = isl_min_image(Vec3<double>{r.pos[0], r.pos[1], r.pos[2]}, ref);
                M_sum += r.mass;
                for(int q = 0; q < 3; q++) {dp_sum[q] += r.mass * dp[q]; v_sum[q] += r.mass * r.vel[q];}
            }
            const Vec3<double> cp{ref[0] + dp_sum[0]/M_sum, ref[1] + dp_sum[1]/M_sum, ref[2] + dp_sum[2]/M_sum};
            const Vec3<double> cv{v_sum[0]/M_sum, v_sum[1]/M_sum, v_sum[2]/M_sum};
            double W_vir = 0.0;
            compute_pack_internal_accel(pack, cp, W_vir);
            double T_kin = 0.0;
            std::vector<double> rs(pack.size());
            for(size_t i = 0; i < pack.size(); i++) {
                const auto &r = pack[i];
                const double dvx = r.vel[0] - cv[0], dvy = r.vel[1] - cv[1], dvz = r.vel[2] - cv[2];
                T_kin += 0.5 * r.mass * (dvx*dvx + dvy*dvy + dvz*dvz);
                rs[i] = isl_min_image(Vec3<double>{r.pos[0], r.pos[1], r.pos[2]}, cp).norm();
            }
            std::nth_element(rs.begin(), rs.begin() + rs.size()/2, rs.end());
            metrics[0] = W_vir;
            metrics[1] = T_kin;
            metrics[2] = std::max(1.0e-5, rs[rs.size()/2]);
            metrics[3] = (double)pack.size();
            for(int q = 0; q < 3; q++) {metrics[4+q] = cp[q]; metrics[7+q] = cv[q];}
        }
        std::vector<IslandMemberRec> loc_back;
        scatter_island_members(d.owner_rank, pack, (int)loc_idx.size(), loc_back);

        /* Store exact per-particle external acceleration a_ext_i = GravAccel - a_int_i
         * and measure internal differential external force (interloper / tide detector). */
        double loc_ext[5] = {0.0}; /* [0..2]=sum m*a_ext, [3]=sum m, [4]=sum m*|a_int| */
        for(size_t m = 0; m < loc_idx.size(); m++) {
            const int i = loc_idx[m];
            const Vec3<double> a_int{loc_back[m].acc_int[0], loc_back[m].acc_int[1], loc_back[m].acc_int[2]};
            P[i].ML_IslandExtAccel = P[i].GravAccel - a_int;
            const double pm = P[i].Mass;
            loc_ext[0] += pm * P[i].ML_IslandExtAccel[0];
            loc_ext[1] += pm * P[i].ML_IslandExtAccel[1];
            loc_ext[2] += pm * P[i].ML_IslandExtAccel[2];
            loc_ext[3] += pm;
            loc_ext[4] += pm * a_int.norm();
        }
        double glob_ext[5] = {0.0};
        MPI_Allreduce(loc_ext, glob_ext, 5, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        const Vec3<double> a_ext_mean = (glob_ext[3] > 0.0)
            ? Vec3<double>{glob_ext[0]/glob_ext[3], glob_ext[1]/glob_ext[3], glob_ext[2]/glob_ext[3]}
            : Vec3<double>{0.0, 0.0, 0.0};
        double loc_diff = 0.0, glob_diff = 0.0;
        for(int i : loc_idx) {
            loc_diff += P[i].Mass * (P[i].ML_IslandExtAccel - a_ext_mean).norm();
        }
        MPI_Allreduce(&loc_diff, &glob_diff, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        const double interloper_ratio = (glob_ext[4] > 0.0) ? (glob_diff / glob_ext[4]) : 9.99;

        MPI_Bcast(metrics, 10, MPI_DOUBLE, d.owner_rank, MPI_COMM_WORLD);

        const double W_vir = metrics[0], T_kin = metrics[1];
        d.r50 = metrics[2];
        for(int q = 0; q < 3; q++) {d.com_pos[q] = metrics[4+q]; d.com_vel[q] = metrics[7+q];}
        const double a_fac = All.ComovingIntegrationOn ? All.Time : 1.0;
        d.tdyn = sqrt((a_fac * a_fac * a_fac) * (d.r50 * d.r50 * d.r50) / std::max(All.G * d.mass, 1.0e-12));
        d.virial = (W_vir < -1.0e-12) ? (2.0 * T_kin / fabs(W_vir)) : 9.99;

        /* Compute neighbor-island tidal & approach-time cap */
        double gamma_nb = 0.0;
        double dt_approach = All.MaxSizeTimestep;
        const Vec3<double> cp{d.com_pos[0], d.com_pos[1], d.com_pos[2]};
        const Vec3<double> cv{d.com_vel[0], d.com_vel[1], d.com_vel[2]};
        const double T_int = All.G * d.mass / std::max(d.r50 * d.r50 * d.r50, 1.0e-9);
        for(int k2 = 0; k2 < g_isl.n_islands; k2++) {
            if(k2 == k) {continue;}
            const LocalIslandDesc &d2 = g_isl.islands[k2];
            const Vec3<double> dp = isl_min_image(Vec3<double>{d2.com_pos[0], d2.com_pos[1], d2.com_pos[2]}, cp);
            const double dist = dp.norm();
            const double T_pair = 2.0 * All.G * d2.mass / std::max(dist*dist*dist, 1.0e-9);
            if(T_pair / T_int > gamma_nb) {gamma_nb = T_pair / T_int;}
            const Vec3<double> dv{d2.com_vel[0] - cv[0], d2.com_vel[1] - cv[1], d2.com_vel[2] - cv[2]};
            const double v_close = -(dp[0]*dv[0] + dp[1]*dv[1] + dp[2]*dv[2]) / std::max(dist, 1.0e-9);
            if(v_close > 0.0) {
                const double t_app = 0.25 * std::max(0.0, dist - 3.0 * (d.r50 + d2.r50)) / v_close;
                if(t_app < dt_approach) {dt_approach = t_app;}
            }
        }
        d.gamma_tide = std::max(gamma_nb, interloper_ratio);

        /* Refuse if unbound, strongly interpenetrated by non-members (interloper_ratio > 0.25),
         * or violently colliding with another island. */
        if(d.virial > 1.8 || d.gamma_tide > ML_ISL_GAMMA_MAX || interloper_ratio > 0.25 || dt_approach < 0.2 * d.tdyn) {
            d.active = 0;
            g_isl.total_refused_islands++;
            for(int i : loc_idx) {P[i].ML_IslandID = 0; P[i].ML_IslandGen = 0;}
            continue;
        }

        /* Helper: cap and align a candidate physical window duration dt_req into a legal active timebin. */
        auto align_window_bin = [&](double dt_req, int &bin_out, integertime &ti_bin_out) -> bool {
            double dt_c = dt_req;
            if(dt_c > dt_approach) {dt_c = dt_approach;}
            if(All.ComovingIntegrationOn) {dt_c *= hubble_function(All.Time);}
            if(dt_c > All.MaxSizeTimestep) {dt_c = All.MaxSizeTimestep;}
            integertime ti_c = (integertime)(dt_c / All.Timebase_interval);
#ifdef PMGRID
            const integertime ti_pm_rem = All.PM_Ti_endstep - All.Ti_Current;
            if(ti_c > ti_pm_rem) {ti_c = ti_pm_rem;}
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

        /* Choose Tier 1 (exact local-clock) vs Tier 2 (O(N) zero-evaporation phase-advance jump).
         * Quiet virialized islands may graduate to Tier 2 once the online advisor has trained on
         * >= 16 paired Tier-1/Tier-2 observations and predicts Tier-2 drift < 8% at the actual
         * aligned window duration, with 1-in-16 Tier-1 shadow audits. */
        int bin = 0;
        integertime ti_bin = 0;
        if(!align_window_bin(1.5 * d.tdyn, bin, ti_bin)) {
            d.active = 0;
            d.closed = 0;
            continue;
        }
        d.tier = 1;
        const bool quiet_virial = (fabs(d.virial - 1.0) <= ML_ISL_VIR_TOL) && (d.gamma_tide <= ML_ISL_GAMMA_TIER2);
        if(quiet_virial && g_isl.advisor.n_updates >= 16) {
            g_isl.tier2_eligible_count++;
            const bool shadow_audit = ((g_isl.tier2_eligible_count % 16) == 0);
            int bin2 = 0;
            integertime ti_bin2 = 0;
            if(!shadow_audit && align_window_bin(2.5 * d.tdyn, bin2, ti_bin2)) {
                const double dt_phys2 = isl_table_factor(DriftTable, (long long)All.Ti_Current,
                                                         (long long)(All.Ti_Current + ti_bin2));
                const double dt_ratio2 = dt_phys2 / std::max(d.tdyn, 1.0e-6);
                const double feat[4] = {log((double)d.n_members / 100.0), d.virial - 1.0,
                                        log(d.gamma_tide + 1.0e-4), dt_ratio2};
                const double pred_err = exp(advisor_predict_log_err(g_isl.advisor, feat));
                if(pred_err < 0.08) {
                    d.tier = 2;
                    bin = bin2;
                    ti_bin = ti_bin2;
                }
            }
        }

        d.group_timebin = bin;
        d.ti_open  = (long long)All.Ti_Current;
        d.ti_close = (long long)(All.Ti_Current + ti_bin);
        d.active   = 1;
        d.closed   = 0;
        any_active = 1;
        if(d.tier == 1) {g_isl.total_tier1_windows++;} else {g_isl.total_tier2_windows++;}

        if(ThisTask == 0 && All.Ti_Current == 0) {
            printf("ML_LOCAL_ISLANDS: admitted island %u (N=%d, tier=%d, r50=%.4g, vir=%.2f, gam=%.3f, bin=%d, dt=%.4g)\n",
                   d.island_id, d.n_members, d.tier, d.r50, d.virial, d.gamma_tide, bin, ti_bin * All.Timebase_interval);
            fflush(stdout);
        }
    }
    g_isl.has_any_active = any_active;
}

/* Called right after do_first_halfstep_kick(): lock post-kick1 anchors and set
 * P[i].Vel = V_com so GIZMO's ordinary drift moves each island coherently along
 * CoM(t) with zero fine-tick overhead and zero NumPart sweeps! */
void ml_local_islands_open_windows(void)
{
    if(!g_isl.has_any_active) {return;}

    for(int k = 0; k < g_isl.n_islands; k++) {
        LocalIslandDesc &d = g_isl.islands[k];
        if(!d.active || d.ti_open != (long long)All.Ti_Current) {continue;}

        double loc_v[4] = {0.0}, glob_v[4] = {0.0};
        for(int idx : ActiveParticleList) {
            if(P[idx].Mass > 0.0 && P[idx].ML_IslandID == d.island_id && P[idx].ML_IslandGen == d.gen) {
                P[idx].ML_AnchorPos = P[idx].Pos;
                P[idx].ML_AnchorVel = P[idx].Vel;
                P[idx].ML_AnchorTi  = All.Ti_Current;
                loc_v[0] += P[idx].Mass;
                for(int q = 0; q < 3; q++) {loc_v[1 + q] += P[idx].Mass * P[idx].Vel[q];}
            }
        }
        MPI_Allreduce(loc_v, glob_v, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if(glob_v[0] > 0.0) {
            for(int q = 0; q < 3; q++) {d.com_vel[q] = glob_v[1 + q] / glob_v[0];}
            const Vec3<double> vcom{d.com_vel[0], d.com_vel[1], d.com_vel[2]};
            for(int idx : ActiveParticleList) {
                if(P[idx].Mass > 0.0 && P[idx].ML_IslandID == d.island_id && P[idx].ML_IslandGen == d.gen) {
                    P[idx].dp += (vcom - P[idx].Vel) * P[idx].Mass;
                    P[idx].Vel = vcom;
                }
            }
        }
    }
}

/* Called right after find_next_sync_point_and_drift(), BEFORE gravity_tree().
 * O(1) no-op on fine ticks where no island window is closing! */
void ml_local_islands_close_due_windows(void)
{
    if(!g_isl.has_any_active) {return;}

    int closed_any = 0;
    std::vector<int> dirty_indices;
    for(int k = 0; k < g_isl.n_islands; k++) {
        LocalIslandDesc &d = g_isl.islands[k];
        if(!d.active || d.closed || All.Ti_Current < d.ti_close) {continue;}

        std::vector<IslandMemberRec> pack;
        std::vector<int> loc_idx;
        gather_island_members(d.island_id, d.gen, d.owner_rank, true, pack, loc_idx);

        double obs_sample[5] = {0.0}; /* [0]=has_obs, [1..3]=r50_after,dt_ratio,target_log_err */
        if(ThisTask == d.owner_rank && !pack.empty()) {
            if(d.tier == 1) {
                /* Paired Tier-1 vs Tier-2 evaluation from the same opening anchors to train
                 * the online advisor on the true Tier-2 phase-jump structural error at dt_w. */
                std::vector<IslandMemberRec> pack_t2 = pack;
                solve_island_tier1_exact(pack, d);
                solve_island_tier2_phase(pack_t2, d);
                auto measure_r50 = [&](const std::vector<IslandMemberRec> &p) -> double {
                    const Vec3<double> ref{p[0].pos[0], p[0].pos[1], p[0].pos[2]};
                    double M_s = 0.0, dp_s[3] = {0,0,0};
                    for(const auto &r : p) {
                        const Vec3<double> dp = isl_min_image(Vec3<double>{r.pos[0], r.pos[1], r.pos[2]}, ref);
                        M_s += r.mass;
                        for(int q = 0; q < 3; q++) {dp_s[q] += r.mass * dp[q];}
                    }
                    const Vec3<double> cp{ref[0] + dp_s[0]/M_s, ref[1] + dp_s[1]/M_s, ref[2] + dp_s[2]/M_s};
                    std::vector<double> rs(p.size());
                    for(size_t i = 0; i < p.size(); i++) {
                        rs[i] = isl_min_image(Vec3<double>{p[i].pos[0], p[i].pos[1], p[i].pos[2]}, cp).norm();
                    }
                    std::nth_element(rs.begin(), rs.begin() + rs.size()/2, rs.end());
                    return std::max(1.0e-5, rs[rs.size()/2]);
                };
                const double r50_t1 = measure_r50(pack);
                const double r50_t2 = measure_r50(pack_t2);
                const double rel_dr = fabs(r50_t2 - r50_t1) / std::max(r50_t1, 1.0e-5);
                const double dt_w = isl_table_factor(DriftTable, d.ti_open, d.ti_close);
                obs_sample[0] = 1.0;
                obs_sample[1] = dt_w / std::max(d.tdyn, 1.0e-6);
                obs_sample[2] = log(rel_dr + 1.0e-4);
            } else {
                solve_island_tier2_phase(pack, d);
            }
        }
        MPI_Bcast(obs_sample, 3, MPI_DOUBLE, d.owner_rank, MPI_COMM_WORLD);
        if(obs_sample[0] > 0.5) {
            const double feat[4] = {log((double)d.n_members / 100.0), d.virial - 1.0,
                                    log(d.gamma_tide + 1.0e-4), obs_sample[1]};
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
            dirty_indices.push_back(i);
        }
        d.closed = 1;
        closed_any = 1;
    }

    if(closed_any) {
        if(!dirty_indices.empty()) {
            gizmo_mark_kernel_radius_dirty_indices(dirty_indices.data(), (int)dirty_indices.size());
        }
        gpu_particles_arena_invalidate();
        TreeReconstructFlag = 1;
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

    for(int k = 0; k < g_isl.n_islands; k++) {
        LocalIslandDesc &d = g_isl.islands[k];
        if(!d.active || d.closed || All.Ti_Current >= d.ti_close) {continue;}

        if((long long)All.Ti_Current <= d.ti_open) {
            for(int i = 0; i < NumPart; i++) {
                if(P[i].Mass > 0.0 && P[i].ML_IslandID == d.island_id && P[i].ML_IslandGen == d.gen) {
                    g_snap_backup.push_back({i, P[i].Pos, P[i].Vel});
                    P[i].Pos = P[i].ML_AnchorPos;
                    P[i].Vel = P[i].ML_AnchorVel;
                }
            }
        } else {
            std::vector<IslandMemberRec> pack;
            std::vector<int> loc_idx;
            gather_island_members(d.island_id, d.gen, d.owner_rank, true, pack, loc_idx);
            if(ThisTask == d.owner_rank && !pack.empty()) {
                LocalIslandDesc d_tmp = d;
                d_tmp.ti_close = (long long)All.Ti_Current;
                if(d.tier == 1) {solve_island_tier1_exact(pack, d_tmp);}
                else {solve_island_tier2_phase(pack, d_tmp);}
            }
            std::vector<IslandMemberRec> loc_back;
            scatter_island_members(d.owner_rank, pack, (int)loc_idx.size(), loc_back);
            for(size_t m = 0; m < loc_idx.size(); m++) {
                const int i = loc_idx[m];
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
 * exact fresh external accelerations a_ext(t_close) = GravAccel(t_close) - a_int(t_close). */
void ml_local_islands_refresh_ext_accel_before_kick2(void)
{
    if(!g_isl.has_any_active || All.Ti_Current == 0) {return;}

    for(int k = 0; k < g_isl.n_islands; k++) {
        LocalIslandDesc &d = g_isl.islands[k];
        if(!d.active || !d.closed || All.Ti_Current < d.ti_close) {continue;}

        std::vector<IslandMemberRec> pack;
        std::vector<int> loc_idx;
        gather_island_members(d.island_id, d.gen, d.owner_rank, false, pack, loc_idx);

        if(ThisTask == d.owner_rank && !pack.empty()) {
            /* Compute CoM at close */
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
