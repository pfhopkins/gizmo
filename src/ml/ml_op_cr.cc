/* ============================================================================
 * GPU-Resident Batched Multi-Bin Mimetic Implicit Cosmic-Ray Super-Stepping
 * Operator (`src/ml/ml_op_cr.cc`)
 *
 * Compiled as GPU_OBJ (CUDA / HIP / OpenMP). Strictly O(N_core), zero writes
 * to non-member exterior cells, single-owner face accounting, and zero edits
 * to src/eos/cosmic_ray_fluid/.
 * ============================================================================ */

#include <Kokkos_Core.hpp>
#include <mpi.h>
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"

#if defined(ML_SUPERSTEP) && defined(COSMIC_RAY_FLUID) && !defined(GIZMO_ML_STANDALONE_TEST)

#include "../mesh/kernel.h"
#include "../system/gpu_particles_arena.h"
#include "ml_op_cr.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using CrExecSpace = Kokkos::DefaultExecutionSpace;
using CrTeamPolicy = Kokkos::TeamPolicy<CrExecSpace>;
using CrTeamMember = CrTeamPolicy::member_type;

constexpr int    ML_CR_MAX_CORE        = 4096;
constexpr int    ML_CR_PCG_MAX_ITERS   = 128;
constexpr int    ML_CR_MAX_DONOR_PASS  = 24;
constexpr double ML_CR_PCG_RTOL        = 1.0e-7;
constexpr double ML_CR_MAX_DONOR_BIND  = 0.05;
constexpr double ML_CR_KPERP_FRAC      = 1.0e-3; /* tiny regularization for degenerate B=0 */

struct CrStats {
    uint64_t calls            = 0ULL;
    uint64_t vetoes           = 0ULL;
    uint64_t pcg_iters_tot    = 0ULL;
    double   max_rel_res_seen = 0.0;
    double   eval_ms          = 0.0;
};

static CrStats g_cr_stats{};

struct Vec3d {
    double x = 0.0, y = 0.0, z = 0.0;
};

struct CrCellDev {
    double vol   = 1.0;
    Vec3d  bhat{1.0, 0.0, 0.0};
    int    has_b = 0;
};

struct CrCsrEdge {
    int   j = 0;
    Vec3d w_ij{};
    Vec3d w_ji{};
};

struct CrGasWire {
    uint64_t id;
    uint64_t child;
    uint64_t gen;
    int      owner_rank;
    int      local_slot;
    double   mass;
    double   density;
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
void cr_wrap_delta(double &dx, double &dy, double &dz)
{
#ifdef BOX_PERIODIC
    NEAREST_XYZ(dx, dy, dz, -1);
#else
    (void)dx; (void)dy; (void)dz;
#endif
}

KOKKOS_INLINE_FUNCTION
Vec3d apply_W_tensor(const CrCellDev &c, double kap, double kperp_frac, const Vec3d &g)
{
    const double s_par = c.vol * kap;
    if(!c.has_b) {
        return {s_par * g.x, s_par * g.y, s_par * g.z};
    }
    const double gdotb  = g.x * c.bhat.x + g.y * c.bhat.y + g.z * c.bhat.z;
    const double s_perp = s_par * kperp_frac;
    const double diff   = s_par - s_perp;
    return {
        s_perp * g.x + diff * gdotb * c.bhat.x,
        s_perp * g.y + diff * gdotb * c.bhat.y,
        s_perp * g.z + diff * gdotb * c.bhat.z
    };
}

KOKKOS_INLINE_FUNCTION
double quad_W_tensor(const CrCellDev &c, double kap, double kperp_frac, const Vec3d &v)
{
    const Vec3d Wv = apply_W_tensor(c, kap, kperp_frac, v);
    return v.x * Wv.x + v.y * Wv.y + v.z * Wv.z;
}

/* Build symmetric 1-ring CSR over interior core gas cells with exact NV_T least-squares
 * gradient weights w_ij and transpose weights w_ji. Strictly O(N_core). */
static void cr_build_core_csr(const std::vector<CrGasWire> &core_w,
                              std::vector<int> &row_off,
                              std::vector<CrCsrEdge> &edges)
{
    const int n_core = (int)core_w.size();
    row_off.assign((size_t)n_core + 1u, 0);
    edges.clear();
    if(n_core <= 1) { return; }

    const double x0 = core_w[0].pos[0], y0 = core_w[0].pos[1], z0 = core_w[0].pos[2];
    double mn[3] = {0.0, 0.0, 0.0}, mx[3] = {0.0, 0.0, 0.0};
    double h_max = 0.0;
    std::vector<double> rx((size_t)n_core), ry((size_t)n_core), rz((size_t)n_core), rh((size_t)n_core);
    for(int i = 0; i < n_core; i++) {
        double dx = core_w[(size_t)i].pos[0] - x0;
        double dy = core_w[(size_t)i].pos[1] - y0;
        double dz = core_w[(size_t)i].pos[2] - z0;
        cr_wrap_delta(dx, dy, dz);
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

    auto calc_w = [&](int a, int b) -> Vec3d {
        double dx = core_w[(size_t)b].pos[0] - core_w[(size_t)a].pos[0];
        double dy = core_w[(size_t)b].pos[1] - core_w[(size_t)a].pos[1];
        double dz = core_w[(size_t)b].pos[2] - core_w[(size_t)a].pos[2];
        cr_wrap_delta(dx, dy, dz);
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

    std::vector<std::vector<CrCsrEdge>> adj((size_t)n_core);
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
                        cr_wrap_delta(dx, dy, dz);
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        const double hij = std::max(rh[(size_t)i], rh[(size_t)j]);
                        if(!(r2 > 0.0) || r2 > hij * hij) { continue; }
                        CrCsrEdge ed{};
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
        std::sort(row.begin(), row.end(), [](const CrCsrEdge &a, const CrCsrEdge &b) { return a.j < b.j; });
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
}

/* Batched GPU Mimetic D^T W D implicit transport solve over all N_CR_PARTICLE_BINS
 * on interior core cells, with exact pairwise antisymmetric commit, monotonic donor
 * positivity scaling, and M1 flux reconstruction clipped to c_red * E. */
static bool run_cr_mimetic_gpu_core(const std::vector<CrGasWire> &core_w,
                                    const std::vector<int> &row_off,
                                    const std::vector<CrCsrEdge> &edges,
                                    double dt_w,
                                    int &max_iters_out,
                                    double &max_rel_res_out,
                                    double &max_donor_bind_out,
                                    std::vector<CrOutWire> &out_wires)
{
    max_iters_out      = 0;
    max_rel_res_out    = 0.0;
    max_donor_bind_out = 0.0;
    const int n_core  = (int)core_w.size();
    const int n_bins  = N_CR_PARTICLE_BINS;
    const int n_edges = (int)edges.size();
    if(n_core <= 0 || n_bins <= 0 || !(dt_w > 0.0)) { return false; }

    const CrExecSpace exec{};
    const size_t n_bc = (size_t)n_bins * (size_t)n_core;

    Kokkos::View<CrCellDev *, CrExecSpace> d_cells("ml_cr_cells", (size_t)n_core);
    Kokkos::View<int *,       CrExecSpace> d_roff("ml_cr_roff", (size_t)n_core + 1u);
    Kokkos::View<CrCsrEdge *, CrExecSpace> d_edges("ml_cr_edges", (size_t)std::max(1, n_edges));
    Kokkos::View<double *,    CrExecSpace> d_kap("ml_cr_kap", n_bc);
    Kokkos::View<double *,    CrExecSpace> d_E("ml_cr_E", n_bc);
    Kokkos::View<double *,    CrExecSpace> d_N("ml_cr_N", n_bc);
    Kokkos::View<double *,    CrExecSpace> d_u("ml_cr_u", n_bc);
    Kokkos::View<double *,    CrExecSpace> d_rhs("ml_cr_rhs", n_bc);
    Kokkos::View<double *,    CrExecSpace> d_r("ml_cr_r", n_bc);
    Kokkos::View<double *,    CrExecSpace> d_z("ml_cr_z", n_bc);
    Kokkos::View<double *,    CrExecSpace> d_p("ml_cr_p", n_bc);
    Kokkos::View<double *,    CrExecSpace> d_Ap("ml_cr_Ap", n_bc);
    Kokkos::View<double *,    CrExecSpace> d_invM("ml_cr_invM", n_bc);
    Kokkos::View<Vec3d *,     CrExecSpace> d_q("ml_cr_q", n_bc);
    Kokkos::View<double *,    CrExecSpace> d_rz("ml_cr_rz", (size_t)n_bins);
    Kokkos::View<double *,    CrExecSpace> d_rz_old("ml_cr_rz_old", (size_t)n_bins);
    Kokkos::View<double *,    CrExecSpace> d_pAp("ml_cr_pAp", (size_t)n_bins);
    Kokkos::View<double *,    CrExecSpace> d_r2("ml_cr_r2", (size_t)n_bins);
    Kokkos::View<double *,    CrExecSpace> d_b2("ml_cr_b2", (size_t)n_bins);
    Kokkos::View<int *,       CrExecSpace> d_conv("ml_cr_conv", (size_t)n_bins);
    Kokkos::View<double *,    CrExecSpace> d_s("ml_cr_s", n_bc);
    Kokkos::View<double *,    CrExecSpace> d_dE("ml_cr_dE", n_bc);
    Kokkos::View<double *,    CrExecSpace> d_dN("ml_cr_dN", n_bc);

    {
        auto h_cells = Kokkos::create_mirror_view(d_cells);
        auto h_kap   = Kokkos::create_mirror_view(d_kap);
        auto h_E     = Kokkos::create_mirror_view(d_E);
        auto h_N     = Kokkos::create_mirror_view(d_N);
        for(int i = 0; i < n_core; i++) {
            const CrGasWire &w = core_w[(size_t)i];
            h_cells(i) = {w.mass / std::max(1.0e-30, w.density), {w.bhat[0], w.bhat[1], w.bhat[2]}, w.has_b};
            for(int b = 0; b < n_bins; b++) {
                const size_t idx = (size_t)b * (size_t)n_core + (size_t)i;
                h_kap(idx) = w.kappa[b];
                h_E(idx)   = w.cr_e[b];
                h_N(idx)   = w.cr_n[b];
            }
        }
        Kokkos::deep_copy(exec, d_cells, h_cells);
        Kokkos::deep_copy(exec, d_kap,   h_kap);
        Kokkos::deep_copy(exec, d_E,     h_E);
        Kokkos::deep_copy(exec, d_N,     h_N);
        auto h_roff = Kokkos::create_mirror_view(d_roff);
        for(int i = 0; i <= n_core; i++) { h_roff(i) = row_off[(size_t)i]; }
        Kokkos::deep_copy(exec, d_roff, h_roff);
        if(n_edges > 0) {
            auto h_edges = Kokkos::create_mirror_view(d_edges);
            for(int e = 0; e < n_edges; e++) { h_edges(e) = edges[(size_t)e]; }
            Kokkos::deep_copy(exec, d_edges, h_edges);
        }
    }

    const double kperp = ML_CR_KPERP_FRAC;
    const double rtol2 = ML_CR_PCG_RTOL * ML_CR_PCG_RTOL;

    Kokkos::parallel_for("ml_cr_init_u", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
        KOKKOS_LAMBDA(const int idx) {
            const int i = idx % n_core;
            const double v = d_cells(i).vol;
            d_u(idx) = (v > 0.0) ? (d_E(idx) / v) : 0.0;
        });

    Kokkos::parallel_for("ml_cr_q0", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
        KOKKOS_LAMBDA(const int idx) {
            const int b = idx / n_core;
            const int i = idx % n_core;
            const int base = b * n_core;
            const double ui = d_u(idx);
            Vec3d g{0.0, 0.0, 0.0};
            for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                const CrCsrEdge ed = d_edges(e);
                const double du = d_u(base + ed.j) - ui;
                g.x += ed.w_ij.x * du;
                g.y += ed.w_ij.y * du;
                g.z += ed.w_ij.z * du;
            }
            d_q(idx) = apply_W_tensor(d_cells(i), d_kap(idx), kperp, g);
        });

    Kokkos::parallel_for("ml_cr_res0", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
        KOKKOS_LAMBDA(const int idx) {
            const int b = idx / n_core;
            const int i = idx % n_core;
            const int base = b * n_core;
            const CrCellDev ci = d_cells(i);
            const Vec3d qi = d_q(idx);
            double div_q = 0.0, neigh_diag = 0.0;
            Vec3d wsum{0.0, 0.0, 0.0};
            for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                const CrCsrEdge ed = d_edges(e);
                const Vec3d qj = d_q(base + ed.j);
                div_q += (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z)
                       - (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z);
                wsum.x += ed.w_ij.x; wsum.y += ed.w_ij.y; wsum.z += ed.w_ij.z;
                neigh_diag += quad_W_tensor(d_cells(ed.j), d_kap(base + ed.j), kperp, ed.w_ji);
            }
            const double Mii  = ci.vol + dt_w * (quad_W_tensor(ci, d_kap(idx), kperp, wsum) + neigh_diag);
            const double invM = (Mii > 1.0e-30) ? (1.0 / Mii) : 1.0;
            d_invM(idx) = invM;
            const double r0 = -dt_w * div_q;
            d_rhs(idx) = ci.vol * d_u(idx);
            d_r(idx)   = r0;
            d_z(idx)   = invM * r0;
            d_p(idx)   = d_z(idx);
        });

    Kokkos::parallel_for("ml_cr_dot0", CrTeamPolicy(exec, n_bins, Kokkos::AUTO()),
        KOKKOS_LAMBDA(const CrTeamMember &tm) {
            const int b = tm.league_rank();
            const int off = b * n_core;
            double s_rz = 0.0, s_r2 = 0.0, s_b2 = 0.0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_core),
                [&](const int i, double &acc) { acc += d_r(off + i) * d_z(off + i); }, s_rz);
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_core),
                [&](const int i, double &acc) { const double v = d_r(off + i); acc += v * v; }, s_r2);
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_core),
                [&](const int i, double &acc) { const double v = d_rhs(off + i); acc += v * v; }, s_b2);
            if(tm.team_rank() == 0) {
                d_rz(b)   = s_rz;
                d_r2(b)   = s_r2;
                d_b2(b)   = (s_b2 > 1.0e-60) ? s_b2 : 1.0;
                d_conv(b) = (s_r2 <= rtol2 * d_b2(b)) ? 1 : 0;
            }
        });

    auto h_conv = Kokkos::create_mirror_view(d_conv);
    auto h_r2   = Kokkos::create_mirror_view(d_r2);
    auto h_b2   = Kokkos::create_mirror_view(d_b2);

    int it = 0;
    for(it = 0; it < ML_CR_PCG_MAX_ITERS; it++) {
        if((it % 4) == 0) {
            Kokkos::deep_copy(exec, h_conv, d_conv);
            exec.fence("ml_cr_conv_check");
            int all_c = 1;
            for(int b = 0; b < n_bins; b++) { if(!h_conv(b)) { all_c = 0; break; } }
            if(all_c) { break; }
        }

        Kokkos::parallel_for("ml_cr_pcg_q", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
            KOKKOS_LAMBDA(const int idx) {
                const int b = idx / n_core;
                if(d_conv(b)) { return; }
                const int i = idx % n_core;
                const int base = b * n_core;
                const double pi = d_p(idx);
                Vec3d g{0.0, 0.0, 0.0};
                for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                    const CrCsrEdge ed = d_edges(e);
                    const double dp = d_p(base + ed.j) - pi;
                    g.x += ed.w_ij.x * dp;
                    g.y += ed.w_ij.y * dp;
                    g.z += ed.w_ij.z * dp;
                }
                d_q(idx) = apply_W_tensor(d_cells(i), d_kap(idx), kperp, g);
            });

        Kokkos::parallel_for("ml_cr_pcg_Ap", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
            KOKKOS_LAMBDA(const int idx) {
                const int b = idx / n_core;
                if(d_conv(b)) { return; }
                const int i = idx % n_core;
                const int base = b * n_core;
                const Vec3d qi = d_q(idx);
                double div_q = 0.0;
                for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                    const CrCsrEdge ed = d_edges(e);
                    const Vec3d qj = d_q(base + ed.j);
                    div_q += (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z)
                           - (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z);
                }
                d_Ap(idx) = d_cells(i).vol * d_p(idx) + dt_w * div_q;
            });

        Kokkos::parallel_for("ml_cr_pcg_pAp", CrTeamPolicy(exec, n_bins, Kokkos::AUTO()),
            KOKKOS_LAMBDA(const CrTeamMember &tm) {
                const int b = tm.league_rank();
                if(d_conv(b)) { return; }
                const int off = b * n_core;
                double s_pAp = 0.0;
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_core),
                    [&](const int i, double &acc) { acc += d_p(off + i) * d_Ap(off + i); }, s_pAp);
                if(tm.team_rank() == 0) {
                    d_pAp(b)    = s_pAp;
                    d_rz_old(b) = d_rz(b);
                }
            });

        Kokkos::parallel_for("ml_cr_pcg_upd", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
            KOKKOS_LAMBDA(const int idx) {
                const int b = idx / n_core;
                if(d_conv(b)) { return; }
                const double pAp = d_pAp(b);
                if(!(pAp > 1.0e-60)) { return; }
                const double alpha = d_rz_old(b) / pAp;
                d_u(idx) += alpha * d_p(idx);
                const double rnew = d_r(idx) - alpha * d_Ap(idx);
                d_r(idx) = rnew;
                d_z(idx) = d_invM(idx) * rnew;
            });

        Kokkos::parallel_for("ml_cr_pcg_rz", CrTeamPolicy(exec, n_bins, Kokkos::AUTO()),
            KOKKOS_LAMBDA(const CrTeamMember &tm) {
                const int b = tm.league_rank();
                if(d_conv(b)) { return; }
                const int off = b * n_core;
                double s_rz = 0.0, s_r2 = 0.0;
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_core),
                    [&](const int i, double &acc) { acc += d_r(off + i) * d_z(off + i); }, s_rz);
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tm, n_core),
                    [&](const int i, double &acc) { const double v = d_r(off + i); acc += v * v; }, s_r2);
                if(tm.team_rank() == 0) {
                    d_rz(b) = s_rz;
                    d_r2(b) = s_r2;
                    if(s_r2 <= rtol2 * d_b2(b) || !(d_pAp(b) > 1.0e-60)) { d_conv(b) = 1; }
                }
            });

        Kokkos::parallel_for("ml_cr_pcg_p", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
            KOKKOS_LAMBDA(const int idx) {
                const int b = idx / n_core;
                if(d_conv(b)) { return; }
                const double rzo = d_rz_old(b);
                const double beta = (rzo > 1.0e-60) ? (d_rz(b) / rzo) : 0.0;
                d_p(idx) = d_z(idx) + beta * d_p(idx);
            });
    }

    Kokkos::deep_copy(exec, h_conv, d_conv);
    Kokkos::deep_copy(exec, h_r2,   d_r2);
    Kokkos::deep_copy(exec, h_b2,   d_b2);
    exec.fence("ml_cr_pcg_done");

    max_iters_out = it;
    for(int b = 0; b < n_bins; b++) {
        const double rel = std::sqrt(h_r2(b) / std::max(1.0e-60, h_b2(b)));
        if(rel > max_rel_res_out) { max_rel_res_out = rel; }
        if(!h_conv(b) || !std::isfinite(rel)) { return false; }
    }

    /* Final q* = W * D * u* and monotonic fixed-point donor positivity scaling */
    Kokkos::parallel_for("ml_cr_qf", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
        KOKKOS_LAMBDA(const int idx) {
            const int b = idx / n_core;
            const int i = idx % n_core;
            const int base = b * n_core;
            const double ui = d_u(idx);
            Vec3d g{0.0, 0.0, 0.0};
            for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                const CrCsrEdge ed = d_edges(e);
                const double du = d_u(base + ed.j) - ui;
                g.x += ed.w_ij.x * du;
                g.y += ed.w_ij.y * du;
                g.z += ed.w_ij.z * du;
            }
            d_q(idx) = apply_W_tensor(d_cells(i), d_kap(idx), kperp, g);
            d_s(idx) = 1.0;
        });

    for(int pass = 0; pass < ML_CR_MAX_DONOR_PASS; pass++) {
        int changed = 0;
        Kokkos::parallel_reduce("ml_cr_donor", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
            KOKKOS_LAMBDA(const int idx, int &chg) {
                const int b = idx / n_core;
                const int i = idx % n_core;
                const int base = b * n_core;
                const Vec3d qi = d_q(idx);
                double out_raw = 0.0, in_sc = 0.0;
                for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                    const CrCsrEdge ed = d_edges(e);
                    const Vec3d qj = d_q(base + ed.j);
                    const double phi_ij = (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z)
                                        - (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z);
                    const double dE = dt_w * phi_ij;
                    if(dE < 0.0) { out_raw += (-dE); }
                    else         { in_sc   += d_s(base + ed.j) * dE; }
                }
                const double avail  = (d_E(idx) > 0.0) ? d_E(idx) : 0.0;
                const double budget = 0.999999 * (avail + in_sc);
                double s_new = d_s(idx);
                if(out_raw > budget && out_raw > 1.0e-60) {
                    const double req = budget / out_raw;
                    if(req < s_new - 1.0e-9) { s_new = req; chg += 1; }
                }
                d_s(idx) = s_new;
            }, Kokkos::Sum<int>(changed));
        exec.fence("ml_cr_donor_fence");
        if(changed == 0) { break; }
    }

    double max_bf = 0.0;
    Kokkos::parallel_reduce("ml_cr_commit", Kokkos::RangePolicy<CrExecSpace>(exec, 0, (int)n_bc),
        KOKKOS_LAMBDA(const int idx, double &mb) {
            const int b = idx / n_core;
            const int i = idx % n_core;
            const int base = b * n_core;
            const Vec3d qi = d_q(idx);
            const double si = d_s(idx);
            const double ratio_i = (d_E(idx) > 1.0e-60) ? (d_N(idx) / d_E(idx)) : 0.0;
            double dE_tot = 0.0, dN_tot = 0.0, raw_out = 0.0, lost_out = 0.0;
            for(int e = d_roff(i); e < d_roff(i + 1); e++) {
                const CrCsrEdge ed = d_edges(e);
                const int j = ed.j;
                const Vec3d qj = d_q(base + j);
                const double phi_ij = (ed.w_ij.x * qi.x + ed.w_ij.y * qi.y + ed.w_ij.z * qi.z)
                                    - (ed.w_ji.x * qj.x + ed.w_ji.y * qj.y + ed.w_ji.z * qj.z);
                const double dE_raw = dt_w * phi_ij;
                double dE_ij = 0.0, dN_ij = 0.0;
                if(dE_raw >= 0.0) {
                    const double sj = d_s(base + j);
                    const double ratio_j = (d_E(base + j) > 1.0e-60) ? (d_N(base + j) / d_E(base + j)) : 0.0;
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
            d_dE(idx) = dE_tot;
            d_dN(idx) = dN_tot;
            const double bf = (raw_out > 1.0e-60) ? (lost_out / raw_out) : 0.0;
            if(bf > mb) { mb = bf; }
        }, Kokkos::Max<double>(max_bf));
    exec.fence("ml_cr_commit_fence");
    max_donor_bind_out = max_bf;
    if(max_bf > ML_CR_MAX_DONOR_BIND || !std::isfinite(max_bf)) { return false; }

    auto h_dE = Kokkos::create_mirror_view(d_dE);
    auto h_dN = Kokkos::create_mirror_view(d_dN);
    auto h_q  = Kokkos::create_mirror_view(d_q);
    Kokkos::deep_copy(exec, h_dE, d_dE);
    Kokkos::deep_copy(exec, h_dN, d_dN);
    Kokkos::deep_copy(exec, h_q,  d_q);
    exec.fence("ml_cr_d2h_fence");

    out_wires.resize((size_t)n_core);
    for(int i = 0; i < n_core; i++) {
        CrOutWire &ow = out_wires[(size_t)i];
        const CrGasWire &w = core_w[(size_t)i];
        for(int b = 0; b < n_bins; b++) {
            const size_t idx = (size_t)b * (size_t)n_core + (size_t)i;
            const double Enew = w.cr_e[b] + h_dE(idx);
            const double Nnew = w.cr_n[b] + h_dN(idx);
            if(!std::isfinite(Enew) || !std::isfinite(Nnew) || Enew < -1.0e-14 || Nnew < -1.0e-14) {
                return false;
            }
            ow.cr_e[b] = std::max(0.0, Enew);
            ow.cr_n[b] = std::max(0.0, Nnew);
            /* M1 CR flux F = -q* (clipped strictly to M1 causality |F| <= c_red * E) */
            const Vec3d qv = h_q(idx);
            double fx = -qv.x, fy = -qv.y, fz = -qv.z;
            const double fmag = std::sqrt(fx * fx + fy * fy + fz * fz);
            const double fmax = (double)CRFLUID_REDUCED_C_CODE(b) * ow.cr_e[b];
            if(fmag > fmax && fmag > 1.0e-60) {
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

void ml_op_cr_reset_stats(void)
{
    g_cr_stats = CrStats{};
}

void ml_op_cr_finalize(void)
{
}

void ml_op_cr_get_stats(uint64_t *calls, uint64_t *vetoes, uint64_t *pcg_iters_tot,
                        double *max_rel_res_seen, double *eval_ms)
{
    if(calls)            { *calls            = g_cr_stats.calls; }
    if(vetoes)           { *vetoes           = g_cr_stats.vetoes; }
    if(pcg_iters_tot)    { *pcg_iters_tot    = g_cr_stats.pcg_iters_tot; }
    if(max_rel_res_seen) { *max_rel_res_seen = g_cr_stats.max_rel_res_seen; }
    if(eval_ms)          { *eval_ms          = g_cr_stats.eval_ms; }
}

bool ml_op_cr_solve_window_collective(MPI_Comm comm,
                                      double dt_w,
                                      const int *core_gas_idx, int n_core_gas_loc,
                                      MlCrWindowResult &res_out)
{
    res_out = MlCrWindowResult{};
    if(!(dt_w > 0.0) || !std::isfinite(dt_w)) { return false; }

    const auto t0 = std::chrono::steady_clock::now();
    GIZMO_GPU_ENSURE_ALL_FRESH();

    int n_ranks = 1, rank = 0;
    MPI_Comm_size(comm, &n_ranks);
    MPI_Comm_rank(comm, &rank);

    /* 1. Discrete-event fence & sanity check (CRShock & Sink_CR reservoirs) */
    int loc_fence = 0;
    for(int g = 0; g < n_core_gas_loc; g++) {
        const int i = core_gas_idx[g];
        if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0) || !(CellP[i].Density > 0.0)) {
            loc_fence = 1;
            continue;
        }
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
        if(CellP[i].CRShock.available(All.Ti_Current) > 0.0) { loc_fence = 1; }
#endif
#if defined(SINK_CR_INJECTION_AT_TERMINATION)
        if(CellP[i].Sink_CR_Energy_Available_For_Injection > 0.0) { loc_fence = 1; }
#endif
    }

    int loc_cnt[2]  = {n_core_gas_loc, loc_fence};
    int glob_cnt[2] = {0, 0};
    MPI_Allreduce(loc_cnt, glob_cnt, 2, MPI_INT, MPI_SUM, comm);
    const int n_core_glob = glob_cnt[0];
    if(n_core_glob <= 0 || n_core_glob > ML_CR_MAX_CORE || glob_cnt[1] != 0) {
        g_cr_stats.vetoes++;
        return false;
    }
    if((size_t)n_core_glob * sizeof(CrGasWire) >= (size_t)(std::numeric_limits<int>::max() / 2)) {
        g_cr_stats.vetoes++;
        return false;
    }

    g_cr_stats.calls++;

    /* 2. Pack rank-local core gas wires (strictly O(N_core)) */
    std::vector<MlParticleKey> loc_keys((size_t)n_core_gas_loc);
    std::vector<CrGasWire> loc_core((size_t)n_core_gas_loc);
    for(int g = 0; g < n_core_gas_loc; g++) {
        const int i = core_gas_idx[g];
        loc_keys[(size_t)g] = MlParticleKey{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number, (uint64_t)P[i].ID_generation};
        CrGasWire &w = loc_core[(size_t)g];
        w = CrGasWire{};
        w.id         = (uint64_t)P[i].ID;
        w.child      = (uint64_t)P[i].ID_child_number;
        w.gen        = (uint64_t)P[i].ID_generation;
        w.owner_rank = rank;
        w.local_slot = g;
        w.mass       = (double)P[i].Mass;
        w.density    = (double)CellP[i].Density;
        w.h          = std::max(1.0e-30, (double)P[i].KernelRadius);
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
            w.cr_e[b] = std::max(0.0, (double)CellP[i].CosmicRayEnergy[b]);
#ifdef CRFLUID_EVOLVE_SPECTRUM
            w.cr_n[b] = std::max(0.0, (double)CellP[i].CosmicRay_Number_in_Bin[b]);
#else
            w.cr_n[b] = w.cr_e[b];
#endif
            double kap = std::fabs((double)CellP[i].CosmicRayDiffusionCoeff[b]);
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && defined(CRFLUID_ALT_RSOL_FORM)
            kap *= (double)CRFLUID_REDUCED_C_CODE(b) / (double)C_LIGHT_CODE;
#endif
            w.kappa[b] = std::isfinite(kap) ? kap : 0.0;
        }
    }

    std::vector<CrGasWire> glob_core;
    if(n_ranks == 1) {
        glob_core = loc_core;
    } else {
        std::vector<int> rcnts((size_t)n_ranks, 0), rdispls((size_t)n_ranks, 0);
        int my_b = (int)(loc_core.size() * sizeof(CrGasWire));
        MPI_Allgather(&my_b, 1, MPI_INT, rcnts.data(), 1, MPI_INT, comm);
        int tot_b = 0;
        for(int r = 0; r < n_ranks; r++) { rdispls[(size_t)r] = tot_b; tot_b += rcnts[(size_t)r]; }
        glob_core.resize((size_t)tot_b / sizeof(CrGasWire));
        MPI_Allgatherv(loc_core.empty() ? nullptr : loc_core.data(), my_b, MPI_BYTE,
                       glob_core.empty() ? nullptr : glob_core.data(), rcnts.data(), rdispls.data(), MPI_BYTE, comm);
    }

    auto wire_lt = [](const CrGasWire &a, const CrGasWire &b) {
        if(a.id != b.id)       { return a.id < b.id; }
        if(a.child != b.child) { return a.child < b.child; }
        return a.gen < b.gen;
    };
    std::sort(glob_core.begin(), glob_core.end(), wire_lt);

    /* 3. Rank-0 deterministic GPU batched Mimetic D^T W D solve + broadcast */
    std::vector<CrOutWire> out_wires((size_t)n_core_glob);
    int hdr[2] = {0, 0}; /* [ok, max_pcg_iters] */
    double diag2[2] = {0.0, 0.0}; /* [max_rel_res, max_donor_bind] */

    if(rank == 0) {
        std::vector<int> row_off;
        std::vector<CrCsrEdge> edges;
        cr_build_core_csr(glob_core, row_off, edges);
        int mit = 0;
        double mres = 0.0, mbf = 0.0;
        const bool ok0 = run_cr_mimetic_gpu_core(glob_core, row_off, edges, dt_w,
                                                 mit, mres, mbf, out_wires);
        hdr[0] = ok0 ? 1 : 0;
        hdr[1] = mit;
        diag2[0] = mres;
        diag2[1] = mbf;
    }
    if(n_ranks > 1) {
        MPI_Bcast(hdr, 2, MPI_INT, 0, comm);
        MPI_Bcast(diag2, 2, MPI_DOUBLE, 0, comm);
        if(hdr[0]) {
            MPI_Bcast(out_wires.data(), (int)(out_wires.size() * sizeof(CrOutWire)), MPI_BYTE, 0, comm);
        }
    }
    if(!hdr[0]) {
        g_cr_stats.vetoes++;
        return false;
    }

    const int nb = N_CR_PARTICLE_BINS;
    res_out.valid          = true;
    res_out.n_local_gas    = n_core_gas_loc;
    res_out.n_bins         = nb;
    res_out.max_pcg_iters  = hdr[1];
    res_out.max_rel_res    = diag2[0];
    res_out.max_donor_bind = diag2[1];
    res_out.core_keys      = loc_keys;
    res_out.cr_e_new.assign((size_t)n_core_gas_loc * (size_t)nb, 0.0);
    res_out.cr_n_new.assign((size_t)n_core_gas_loc * (size_t)nb, 0.0);
    res_out.cr_f_new.assign((size_t)n_core_gas_loc * (size_t)nb * 3u, 0.0);
    res_out.du_cr_heat.assign((size_t)n_core_gas_loc, 0.0);

    double dE_cr_loc = 0.0;
    for(int i = 0; i < n_core_glob; i++) {
        const CrGasWire &w = glob_core[(size_t)i];
        if(w.owner_rank != rank) { continue; }
        const int slot = w.local_slot;
        const CrOutWire &ow = out_wires[(size_t)i];
        for(int b = 0; b < nb; b++) {
            res_out.cr_e_new[(size_t)slot * (size_t)nb + (size_t)b] = ow.cr_e[b];
            res_out.cr_n_new[(size_t)slot * (size_t)nb + (size_t)b] = ow.cr_n[b];
            for(int d = 0; d < 3; d++) {
                res_out.cr_f_new[((size_t)slot * (size_t)nb + (size_t)b) * 3u + (size_t)d] = ow.cr_f[b][d];
            }
            dE_cr_loc += (ow.cr_e[b] - w.cr_e[b]);
        }
    }
    res_out.dE_cr_loc = dE_cr_loc;
    MPI_Allreduce(&dE_cr_loc, &res_out.dE_cr_glob, 1, MPI_DOUBLE, MPI_SUM, comm);

    g_cr_stats.pcg_iters_tot += (uint64_t)hdr[1];
    if(diag2[0] > g_cr_stats.max_rel_res_seen) { g_cr_stats.max_rel_res_seen = diag2[0]; }
    g_cr_stats.eval_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool ml_op_cr_check_crosscut_feasible(int n_bins,
                                      const double *cr_e_cross_bin_glob,
                                      double m_gas_committed_glob,
                                      const double *e_cr_committed_glob)
{
    if(n_bins <= 0 || !cr_e_cross_bin_glob || !e_cr_committed_glob) { return true; }
    if(!(m_gas_committed_glob > 0.0)) {
        for(int b = 0; b < n_bins; b++) {
            if(cr_e_cross_bin_glob[b] != 0.0) { return false; }
        }
        return true;
    }
    for(int b = 0; b < n_bins; b++) {
        if(!std::isfinite(cr_e_cross_bin_glob[b])) { return false; }
        if(cr_e_cross_bin_glob[b] < 0.0 && (-cr_e_cross_bin_glob[b]) > 0.99 * std::max(0.0, e_cr_committed_glob[b])) {
            return false;
        }
    }
    return true;
}

bool ml_op_cr_apply_window_commit(const int *p_idx, int ng,
                                  const MlCrWindowResult *cr_res,
                                  const double *cr_e_cross_bin_glob,
                                  double m_gas_committed_glob,
                                  const double *e_cr_committed_glob)
{
    if(!cr_res || !cr_res->valid) { return false; }
    const int nb = N_CR_PARTICLE_BINS;
    if(cr_res->n_local_gas != ng || cr_res->n_bins != nb || (int)cr_res->core_keys.size() != ng) {
        return false;
    }
    for(int g = 0; g < ng; g++) {
        const int i = p_idx[g];
        if(i < 0 || i >= N_gas || P[i].Type != 0) { return false; }
        const MlParticleKey &ek = cr_res->core_keys[(size_t)g];
        if((uint64_t)P[i].ID != ek.id || (uint64_t)P[i].ID_child_number != ek.id_child ||
           (uint64_t)P[i].ID_generation != ek.id_gen) {
            return false;
        }
    }

    for(int g = 0; g < ng; g++) {
        const int i = p_idx[g];
        for(int b = 0; b < nb; b++) {
            const double e_val = cr_res->cr_e_new[(size_t)g * (size_t)nb + (size_t)b];
            if(!std::isfinite(e_val) || e_val < 0.0) { return false; }
            CellP[i].CosmicRayEnergy[b]     = (MyFloat)e_val;
            CellP[i].CosmicRayEnergyPred[b] = (MyFloat)e_val;
            CellP[i].DtCosmicRayEnergy[b]   = 0;
            for(int d = 0; d < 3; d++) {
                const double fv = cr_res->cr_f_new[((size_t)g * (size_t)nb + (size_t)b) * 3u + (size_t)d];
                CellP[i].CosmicRayFlux[b][d]     = (MyFloat)fv;
                CellP[i].CosmicRayFluxPred[b][d] = (MyFloat)fv;
            }
#ifdef CRFLUID_EVOLVE_SPECTRUM
            const double n_val = cr_res->cr_n_new[(size_t)g * (size_t)nb + (size_t)b];
            if(!std::isfinite(n_val) || n_val < 0.0) { return false; }
            CellP[i].CosmicRay_Number_in_Bin[b]   = (MyFloat)n_val;
            CellP[i].DtCosmicRay_Number_in_Bin[b] = 0;
#endif
        }
    }

    /* Apply harvested cross-cut exterior CR energy credits conservatively (positivity-preserving) */
    if(cr_e_cross_bin_glob && e_cr_committed_glob && ng > 0) {
        for(int b = 0; b < nb; b++) {
            const double dE = cr_e_cross_bin_glob[b];
            if(dE == 0.0 || !std::isfinite(dE)) { continue; }
            if(dE > 0.0 && m_gas_committed_glob > 0.0) {
                const double inv_m = 1.0 / m_gas_committed_glob;
                for(int g = 0; g < ng; g++) {
                    const int i = p_idx[g];
                    const double add_e = dE * ((double)P[i].Mass * inv_m);
                    CellP[i].CosmicRayEnergy[b]     += (MyFloat)add_e;
                    CellP[i].CosmicRayEnergyPred[b] += (MyFloat)add_e;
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

void ml_op_cr_replay_crosscut_recovery(const int *p_idx, int ng,
                                       int n_bins,
                                       const double *cr_e_rec_glob,
                                       double m_gas_rec_glob)
{
    if(!cr_e_rec_glob || !(m_gas_rec_glob > 0.0) || ng <= 0 || n_bins <= 0) { return; }
    const int nb = std::min(n_bins, (int)N_CR_PARTICLE_BINS);
    const double inv_m = 1.0 / m_gas_rec_glob;
    for(int b = 0; b < nb; b++) {
        const double dE = cr_e_rec_glob[b];
        if(dE == 0.0 || !std::isfinite(dE)) { continue; }
        for(int g = 0; g < ng; g++) {
            const int i = p_idx[g];
            if(i < 0 || i >= N_gas || P[i].Type != 0) { continue; }
            const double e_old = std::max(0.0, (double)CellP[i].CosmicRayEnergy[b]);
            const double e_new = std::max(0.0, e_old + dE * ((double)P[i].Mass * inv_m));
            CellP[i].CosmicRayEnergy[b]     = (MyFloat)e_new;
            CellP[i].CosmicRayEnergyPred[b] = (MyFloat)e_new;
        }
    }
}

#endif /* ML_SUPERSTEP && COSMIC_RAY_FLUID && !GIZMO_ML_STANDALONE_TEST */
