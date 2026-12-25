/* ============================================================================
 * GIZMO-ML Stage 4.5B: GPU-Resident Ideal MFM-MHD Super-Stepping Operator
 * (`src/ml/ml_mhd_substep.cc`)
 *
 * Compiled as GPU_OBJ (CUDA / HIP / OpenMP). Implements:
 *   1. Branch 1 (Sub-Shear / HLLD-Tractable Cores): Compact GPU-resident
 *      Miyoshi & Kusano (2005) 5-wave zero-mass-flux contact-frame HLLD +
 *      Dedner div(B) cleaning + dynamic Lagrangian volume evolution over
 *      exact GIZMO MFM faces (`compute_finitevol_faces` + `NV_T`).
 *   2. Branch 2 (Deep-Hierarchy Multi-Orbit Cores, L=10->20+): GPU-resident
 *      exact Lagrangian frozen-in co-rotation + live-spline Omega-shear
 *      induction + Dedner parabolic damping with fail-closed OOD shear and
 *      plasma-beta guards.
 * ============================================================================ */

#include <Kokkos_Core.hpp>
#include <mpi.h>
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"

#if defined(ML_SUPERSTEP) && defined(MAGNETIC) && !defined(GIZMO_ML_STANDALONE_TEST)

#include "../core/timestep_functions.h"
#include "../mesh/kernel.h"
#include "../hydro/hydro_structs.h"
#include "../hydro/compute_finitevol_faces_functions.h"
#include "../system/gpu_particles_arena.h"
#include "ml_mhd_substep.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using MhdExecSpace = Kokkos::DefaultExecutionSpace;

constexpr int    ML_MHD_HLLD_MAX_CORE     = 4096;
constexpr int    ML_MHD_HLLD_MAX_GHOST    = 8192;
constexpr int    ML_MHD_HLLD_MAX_SUBSTEPS = 256;
constexpr double ML_MHD_HLLD_CFL          = 0.30;
constexpr double ML_MHD_HLLD_MAX_RELDISP  = 0.40;
constexpr double ML_MHD_DIVB_RATIO_MAX    = 0.50;
constexpr double ML_MHD_SHEAR_AMP_MAX     = 0.25;
constexpr double ML_MHD_DEDNER_CR         = 0.50;

struct MhdStats {
    uint64_t calls         = 0ULL;
    uint64_t hlld_calls    = 0ULL;
    uint64_t induct_calls  = 0ULL;
    uint64_t substeps_tot  = 0ULL;
    uint64_t vetoes        = 0ULL;
    double   max_divb_seen = 0.0;
    double   eval_ms       = 0.0;
};

static MhdStats g_mhd_stats{};

struct Vec3d {
    double x = 0.0, y = 0.0, z = 0.0;
};

KOKKOS_INLINE_FUNCTION double mhd_fmax(double a, double b) { return (a > b) ? a : b; }
KOKKOS_INLINE_FUNCTION double mhd_fmin(double a, double b) { return (a < b) ? a : b; }
KOKKOS_INLINE_FUNCTION Vec3d  v_add(const Vec3d &a, const Vec3d &b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
KOKKOS_INLINE_FUNCTION Vec3d  v_sub(const Vec3d &a, const Vec3d &b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
KOKKOS_INLINE_FUNCTION Vec3d  v_mul(const Vec3d &a, double s)       { return {a.x * s, a.y * s, a.z * s}; }
KOKKOS_INLINE_FUNCTION double v_dot(const Vec3d &a, const Vec3d &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
KOKKOS_INLINE_FUNCTION double v_n2(const Vec3d &a)                  { return a.x * a.x + a.y * a.y + a.z * a.z; }

KOKKOS_INLINE_FUNCTION
void mhd_wrap_delta(double &dx, double &dy, double &dz)
{
#ifdef BOX_PERIODIC
    NEAREST_XYZ(dx, dy, dz, -1);
#else
    (void)dx; (void)dy; (void)dz;
#endif
}

struct MhdCellState {
    double mass  = 1.0;
    double vol   = 1.0;
    double h     = 1.0;
    double u     = 1.0;
    Vec3d  pos{};
    Vec3d  vel{};
    Vec3d  VB{};       /* conserved volume-integrated magnetic flux V * B */
    double VPhi  = 0.0;/* volumetric Dedner scalar V * phi = (CellP.Phi / Density) */
    double divB  = 0.0;
};

struct MhdFaceEdge {
    int    i      = 0; /* owner core cell (< n_core) */
    int    j      = 0; /* neighbor (< n_core interior, >= n_core exterior ghost) */
    Vec3d  A_vec{};    /* oriented MFM face area vector pointing i -> j */
    double A_norm = 0.0;
};

struct MhdFaceFluxDev {
    Vec3d  mom{};
    double egy   = 0.0;
    Vec3d  B{};
    double phi   = 0.0;
    double dvol  = 0.0;
    double Bn_st = 0.0;
};

struct MhdPairLocal {
    MyDouble Mass;
    MyDouble Density;
    MyFloat  ConditionNumber;
    SymmetricTensor2<MyDouble> NV_T;
#if defined(KERNEL_CRK_FACES)
    MyDouble Tensor_CRK_Face_Corrections[16];
#endif
};

struct MhdGasWire {
    uint64_t id;
    uint64_t child;
    uint64_t gen;
    int      owner_rank;
    int      local_slot;
    int      is_ghost;
    double   mass;
    double   density;
    double   h;
    double   psize;
    double   u;
    double   cnum;
    double   pos[3];
    double   vel[3];
    double   VB[3];
    double   phi_mass; /* GIZMO CellP[i].Phi (mass-weighted) */
    double   divB;
    double   nv_t[6];  /* symmetric 3x3: [00, 01, 02, 11, 12, 22] */
#if defined(KERNEL_CRK_FACES)
    double   crk[16];
#endif
};

KOKKOS_INLINE_FUNCTION
void build_basis_dev(const Vec3d &n, Vec3d &m, Vec3d &p)
{
    const Vec3d ref = (fabs(n.x) < 0.9) ? Vec3d{1.0, 0.0, 0.0} : Vec3d{0.0, 1.0, 0.0};
    const double d = v_dot(ref, n);
    m = v_sub(ref, v_mul(n, d));
    const double mn = sqrt(v_n2(m));
    if(mn > 1.0e-30) { m = v_mul(m, 1.0 / mn); }
    else             { m = {0.0, 1.0, 0.0}; }
    p = {n.y * m.z - n.z * m.y, n.z * m.x - n.x * m.z, n.x * m.y - n.y * m.x};
}

KOKKOS_INLINE_FUNCTION
double fast_speed_dev(double rho, double pr, double B2, double Bx, double gamma)
{
    const double cs2  = gamma * pr / rho;
    const double va2  = B2 / rho;
    const double vax2 = (Bx * Bx) / rho;
    const double sum  = cs2 + va2;
    const double disc = mhd_fmax(0.0, sum * sum - 4.0 * cs2 * vax2);
    return sqrt(mhd_fmax(1.0e-30, 0.5 * (sum + sqrt(disc))));
}

KOKKOS_INLINE_FUNCTION
void compute_star_dev(double rho, double vx, double vy, double vz,
                      double Bx, double By, double Bz, double pt, double E,
                      double S, double SM, double ptS,
                      double &vys, double &vzs, double &Bys, double &Bzs, double &Es)
{
    const double d = rho * (S - vx) * (S - SM) - Bx * Bx;
    const double scale = mhd_fmax(1.0, rho * (S - vx) * (S - vx) + Bx * Bx);
    if(fabs(d) <= 1.0e-12 * scale) {
        vys = vy; vzs = vz; Bys = By; Bzs = Bz;
    } else {
        vys = vy - Bx * By * (SM - vx) / d;
        vzs = vz - Bx * Bz * (SM - vx) / d;
        const double fac = (rho * (S - vx) * (S - vx) - Bx * Bx) / d;
        Bys = By * fac;
        Bzs = Bz * fac;
    }
    const double vB  = vx * Bx + vy * By + vz * Bz;
    const double vBs = SM * Bx + vys * Bys + vzs * Bzs;
    Es = ((S - vx) * E - pt * vx + ptS * SM + Bx * (vB - vBs)) / (S - SM);
}

KOKKOS_INLINE_FUNCTION
bool hlld_dedner_face_flux_dev(const MhdCellState &cL, const MhdCellState &cR,
                               const MhdFaceEdge &e, double gamma, double c_h,
                               int enable_dedner, MhdFaceFluxDev &out)
{
    if(!(e.A_norm > 0.0) || !(cL.vol > 0.0) || !(cR.vol > 0.0)) {
        out = {};
        return true;
    }
    const Vec3d n = v_mul(e.A_vec, 1.0 / e.A_norm);
    Vec3d m{}, p{};
    build_basis_dev(n, m, p);

    const double rhoL = cL.mass / cL.vol;
    const double rhoR = cR.mass / cR.vol;
    const double pL   = (gamma - 1.0) * rhoL * cL.u;
    const double pR   = (gamma - 1.0) * rhoR * cR.u;
    if(!(rhoL > 0.0) || !(rhoR > 0.0) || !(pL > 0.0) || !(pR > 0.0)) { return false; }

    const Vec3d v_frame = v_mul(v_add(cL.vel, cR.vel), 0.5);
    const Vec3d vL_rel  = v_sub(cL.vel, v_frame);
    const Vec3d vR_rel  = v_sub(cR.vel, v_frame);
    const Vec3d BL_lab  = v_mul(cL.VB, 1.0 / cL.vol);
    const Vec3d BR_lab  = v_mul(cR.VB, 1.0 / cR.vol);
    const double phiL   = cL.VPhi / cL.vol;
    const double phiR   = cR.VPhi / cR.vol;

    const double vxL = v_dot(vL_rel, n), vyL = v_dot(vL_rel, m), vzL = v_dot(vL_rel, p);
    const double vxR = v_dot(vR_rel, n), vyR = v_dot(vR_rel, m), vzR = v_dot(vR_rel, p);
    const double BxL = v_dot(BL_lab, n), ByL = v_dot(BL_lab, m), BzL = v_dot(BL_lab, p);
    const double BxR = v_dot(BR_lab, n), ByR = v_dot(BR_lab, m), BzR = v_dot(BR_lab, p);

    double Bx     = 0.5 * (BxL + BxR);
    double phi_st = 0.5 * (phiL + phiR);
    double F_phi  = 0.0;
    if(enable_dedner && c_h > 0.0) {
        Bx     = 0.5 * (BxL + BxR) + 0.5 * (phiL - phiR) / c_h;
        phi_st = 0.5 * (phiL + phiR) + 0.5 * c_h * (BxL - BxR);
        F_phi  = c_h * c_h * Bx;
    }

    const double B2L = Bx * Bx + ByL * ByL + BzL * BzL;
    const double B2R = Bx * Bx + ByR * ByR + BzR * BzR;
    const double ptL = pL + 0.5 * B2L;
    const double ptR = pR + 0.5 * B2R;

    const double cfL = fast_speed_dev(rhoL, pL, B2L, Bx, gamma);
    const double cfR = fast_speed_dev(rhoR, pR, B2R, Bx, gamma);
    const double SL  = mhd_fmin(vxL, vxR) - mhd_fmax(cfL, cfR);
    const double SR  = mhd_fmax(vxL, vxR) + mhd_fmax(cfL, cfR);

    const double EL = pL / (gamma - 1.0) + 0.5 * rhoL * (vxL * vxL + vyL * vyL + vzL * vzL) + 0.5 * B2L;
    const double ER = pR / (gamma - 1.0) + 0.5 * rhoR * (vxR * vxR + vyR * vyR + vzR * vzR) + 0.5 * B2R;

    double SM_c = 0.0;
    double pt_c = 0.5 * (ptL + ptR);
    double vy_c = 0.5 * (vyL + vyR), vz_c = 0.5 * (vzL + vzR);
    double By_c = 0.5 * (ByL + ByR), Bz_c = 0.5 * (BzL + BzR);

    const double denom_SM = (SR - vxR) * rhoR - (SL - vxL) * rhoL;
    if(fabs(denom_SM) > 1.0e-30) {
        const double SM    = ((SR - vxR) * rhoR * vxR - (SL - vxL) * rhoL * vxL - ptR + ptL) / denom_SM;
        const double rhoLs = rhoL * (SL - vxL) / (SL - SM);
        const double rhoRs = rhoR * (SR - vxR) / (SR - SM);
        const double ptS   = ((SR - vxR) * rhoR * ptL - (SL - vxL) * rhoL * ptR +
                              rhoL * rhoR * (SR - vxR) * (SL - vxL) * (vxR - vxL)) / denom_SM;
        if(rhoLs > 0.0 && rhoRs > 0.0 && isfinite(SM) && isfinite(ptS)) {
            SM_c = SM;
            pt_c = ptS;
            const double srhoLs = sqrt(rhoLs), srhoRs = sqrt(rhoRs);
            double vyLs, vzLs, ByLs, BzLs, ELs;
            double vyRs, vzRs, ByRs, BzRs, ERs;
            compute_star_dev(rhoL, vxL, vyL, vzL, Bx, ByL, BzL, ptL, EL, SL, SM, ptS, vyLs, vzLs, ByLs, BzLs, ELs);
            compute_star_dev(rhoR, vxR, vyR, vzR, Bx, ByR, BzR, ptR, ER, SR, SM, ptS, vyRs, vzRs, ByRs, BzRs, ERs);
            const double inv_s = 1.0 / (srhoLs + srhoRs);
            const double sgnBx = (Bx >= 0.0) ? 1.0 : -1.0;
            vy_c = (srhoLs * vyLs + srhoRs * vyRs + (ByRs - ByLs) * sgnBx) * inv_s;
            vz_c = (srhoLs * vzLs + srhoRs * vzRs + (BzRs - BzLs) * sgnBx) * inv_s;
            By_c = (srhoLs * ByRs + srhoRs * ByLs + srhoLs * srhoRs * (vyRs - vyLs) * sgnBx) * inv_s;
            Bz_c = (srhoLs * BzRs + srhoRs * BzLs + srhoLs * srhoRs * (vzRs - vzLs) * sgnBx) * inv_s;
        }
    }

    const double Fmom_x = pt_c - Bx * Bx;
    const double Fmom_y = -Bx * By_c;
    const double Fmom_z = -Bx * Bz_c;
    const double FE_c   = -Bx * (vy_c * By_c + vz_c * Bz_c);
    const double FB_x   = enable_dedner ? phi_st : 0.0;
    const double FB_y   = -vy_c * Bx;
    const double FB_z   = -vz_c * Bx;

    const Vec3d v_contact = v_add(v_frame, v_mul(n, SM_c));
    const Vec3d F_mom_lab = v_add(v_add(v_mul(n, Fmom_x), v_mul(m, Fmom_y)), v_mul(p, Fmom_z));
    const Vec3d F_B_c     = v_add(v_add(v_mul(n, FB_x),   v_mul(m, FB_y)),   v_mul(p, FB_z));
    const double F_E_lab  = FE_c + v_dot(v_contact, F_mom_lab);
    const Vec3d  F_B_lab  = v_sub(F_B_c, v_mul(v_contact, Bx));

    out.mom   = v_mul(F_mom_lab, e.A_norm);
    out.egy   = F_E_lab   * e.A_norm;
    out.B     = v_mul(F_B_lab,   e.A_norm);
    out.phi   = F_phi     * e.A_norm;
    out.dvol  = v_dot(v_contact, e.A_vec);
    out.Bn_st = Bx;

    return isfinite(out.egy) && isfinite(out.mom.x) && isfinite(out.mom.y) && isfinite(out.mom.z) &&
           isfinite(out.B.x) && isfinite(out.B.y) && isfinite(out.B.z) && isfinite(out.phi) && isfinite(out.dvol);
}

struct MhdCflVal {
    double c_h;
    double h_min_core;
    double dt_min;
    int    bad;
};

struct MhdCflReducer {
    using reducer          = MhdCflReducer;
    using value_type       = MhdCflVal;
    using result_view_type = Kokkos::View<value_type, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
    value_type *val;
    KOKKOS_INLINE_FUNCTION MhdCflReducer(value_type &v) : val(&v) {}
    KOKKOS_INLINE_FUNCTION void join(value_type &dst, const value_type &src) const {
        if(src.c_h > dst.c_h)               { dst.c_h = src.c_h; }
        if(src.h_min_core < dst.h_min_core) { dst.h_min_core = src.h_min_core; }
        if(src.dt_min < dst.dt_min)         { dst.dt_min = src.dt_min; }
        if(src.bad)                         { dst.bad = 1; }
    }
    KOKKOS_INLINE_FUNCTION void init(value_type &v) const {
        v.c_h = 0.0; v.h_min_core = 1.0e30; v.dt_min = 1.0e30; v.bad = 0;
    }
    KOKKOS_INLINE_FUNCTION value_type &reference() const { return *val; }
    KOKKOS_INLINE_FUNCTION result_view_type view() const { return result_view_type(val); }
};

struct MhdStepDiagVal {
    double max_divb_ratio;
    int    fail_code;
};

struct MhdStepDiagReducer {
    using reducer          = MhdStepDiagReducer;
    using value_type       = MhdStepDiagVal;
    using result_view_type = Kokkos::View<value_type, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
    value_type *val;
    KOKKOS_INLINE_FUNCTION MhdStepDiagReducer(value_type &v) : val(&v) {}
    KOKKOS_INLINE_FUNCTION void join(value_type &dst, const value_type &src) const {
        if(src.max_divb_ratio > dst.max_divb_ratio) { dst.max_divb_ratio = src.max_divb_ratio; }
        if(dst.fail_code == 0 && src.fail_code != 0) { dst.fail_code = src.fail_code; }
    }
    KOKKOS_INLINE_FUNCTION void init(value_type &v) const {
        v.max_divb_ratio = 0.0; v.fail_code = 0;
    }
    KOKKOS_INLINE_FUNCTION value_type &reference() const { return *val; }
    KOKKOS_INLINE_FUNCTION result_view_type view() const { return result_view_type(val); }
};

/* Build undirected MFM faces (i < j for core-core; i < n_core <= j for core-ghost) via 3D hash
 * and GIZMO's exact compute_finitevol_faces() + NV_T geometry. */
static void mhd_build_undirected_edges(const std::vector<MhdGasWire> &all_w,
                                       int n_core, int n_tot,
                                       std::vector<MhdFaceEdge> &edges_out)
{
    edges_out.clear();
    if(n_core <= 0 || n_tot <= 1) { return; }

    const double x0 = all_w[0].pos[0], y0 = all_w[0].pos[1], z0 = all_w[0].pos[2];
    double mn[3] = {0.0, 0.0, 0.0}, mx[3] = {0.0, 0.0, 0.0};
    double h_max = 0.0;
    std::vector<double> rx((size_t)n_tot), ry((size_t)n_tot), rz((size_t)n_tot), rh((size_t)n_tot);
    for(int i = 0; i < n_tot; i++) {
        double dx = all_w[(size_t)i].pos[0] - x0;
        double dy = all_w[(size_t)i].pos[1] - y0;
        double dz = all_w[(size_t)i].pos[2] - z0;
        mhd_wrap_delta(dx, dy, dz);
        rx[(size_t)i] = dx; ry[(size_t)i] = dy; rz[(size_t)i] = dz;
        const double hi = std::max(1.0e-30, all_w[(size_t)i].h);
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
    std::vector<int> next((size_t)n_tot, -1);
    std::vector<int> cix((size_t)n_tot), ciy((size_t)n_tot), ciz((size_t)n_tot);
    for(int i = 0; i < n_tot; i++) {
        const int ix = std::max(0, std::min(nx - 1, (int)std::floor((rx[(size_t)i] - mn[0]) / cell_w)));
        const int iy = std::max(0, std::min(ny - 1, (int)std::floor((ry[(size_t)i] - mn[1]) / cell_w)));
        const int iz = std::max(0, std::min(nz - 1, (int)std::floor((rz[(size_t)i] - mn[2]) / cell_w)));
        cix[(size_t)i] = ix; ciy[(size_t)i] = iy; ciz[(size_t)i] = iz;
        const int b = (ix * ny + iy) * nz + iz;
        next[(size_t)i] = head[(size_t)b];
        head[(size_t)b] = i;
    }

    auto fill_local = [](const MhdGasWire &w, MhdPairLocal &loc) {
        loc = MhdPairLocal{};
        loc.Mass            = (MyDouble)w.mass;
        loc.Density         = (MyDouble)w.density;
        loc.ConditionNumber = (MyFloat)w.cnum;
        loc.NV_T[0][0] = (MyDouble)w.nv_t[0]; loc.NV_T[0][1] = (MyDouble)w.nv_t[1]; loc.NV_T[0][2] = (MyDouble)w.nv_t[2];
        loc.NV_T[1][1] = (MyDouble)w.nv_t[3]; loc.NV_T[1][2] = (MyDouble)w.nv_t[4]; loc.NV_T[2][2] = (MyDouble)w.nv_t[5];
#if defined(KERNEL_CRK_FACES)
        for(int q = 0; q < 16; q++) { loc.Tensor_CRK_Face_Corrections[q] = (MyDouble)w.crk[q]; }
#endif
    };

    edges_out.reserve((size_t)n_core * 24u);
    for(int i = 0; i < n_core; i++) {
        const MhdGasWire &wi = all_w[(size_t)i];
        const double Vi = wi.mass / std::max(1.0e-30, wi.density);
        double hinv_i = 0.0, hinv3_i = 0.0, hinv4_i = 0.0;
        kernel_hinv(rh[(size_t)i], &hinv_i, &hinv3_i, &hinv4_i);
        MhdPairLocal loc_i{};
        fill_local(wi, loc_i);
        const double cnumcrit2 = ((double)CONDITION_NUMBER_DANGER) * ((double)CONDITION_NUMBER_DANGER)
                               - wi.cnum * wi.cnum;

        const int ix0 = std::max(0, cix[(size_t)i] - 1), ix1 = std::min(nx - 1, cix[(size_t)i] + 1);
        const int iy0 = std::max(0, ciy[(size_t)i] - 1), iy1 = std::min(ny - 1, ciy[(size_t)i] + 1);
        const int iz0 = std::max(0, ciz[(size_t)i] - 1), iz1 = std::min(nz - 1, ciz[(size_t)i] + 1);
        for(int ix = ix0; ix <= ix1; ix++) {
            for(int iy = iy0; iy <= iy1; iy++) {
                for(int iz = iz0; iz <= iz1; iz++) {
                    for(int j = head[(size_t)((ix * ny + iy) * nz + iz)]; j >= 0; j = next[(size_t)j]) {
                        if(j <= i) { continue; } /* undirected: each pair once, with i < n_core and i < j */
                        double dx = wi.pos[0] - all_w[(size_t)j].pos[0];
                        double dy = wi.pos[1] - all_w[(size_t)j].pos[1];
                        double dz = wi.pos[2] - all_w[(size_t)j].pos[2];
                        mhd_wrap_delta(dx, dy, dz);
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        const double h_ij = std::max(rh[(size_t)i], rh[(size_t)j]);
                        if(!(r2 > 0.0) || r2 > h_ij * h_ij) { continue; }
                        const double r = sqrt(r2);
                        const double rinv = 1.0 / r;
                        struct kernel_hydra kern = {};
                        kern.r = r;
                        kern.dp[0] = dx; kern.dp[1] = dy; kern.dp[2] = dz;
                        const double u_i = r * hinv_i;
                        if(u_i < 1.0) { kernel_main(u_i, hinv3_i, hinv4_i, &kern.wk_i, &kern.dwk_i, 0); }
                        double hinv_j = 0.0, hinv3_j = 0.0, hinv4_j = 0.0;
                        kernel_hinv(rh[(size_t)j], &hinv_j, &hinv3_j, &hinv4_j);
                        const double u_j = r * hinv_j;
                        if(u_j < 1.0) { kernel_main(u_j, hinv3_j, hinv4_j, &kern.wk_j, &kern.dwk_j, 0); }
                        if(kern.wk_i == 0.0 && kern.wk_j == 0.0) { continue; }

                        const MhdGasWire &wj = all_w[(size_t)j];
                        const double Vj = wj.mass / std::max(1.0e-30, wj.density);
                        MhdPairLocal loc_j{};
                        fill_local(wj, loc_j);
                        Vec3<double> Face_Area_Vec = {};
                        double Face_Area_Norm = 0.0, vc1 = 1.0, vc2 = 1.0;
                        compute_finitevol_faces(loc_i, loc_j, kern, rinv, r2, Vi, Vj,
                                                wi.psize, wj.psize, cnumcrit2,
                                                Face_Area_Vec, Face_Area_Norm, vc1, vc2);
                        if(!(Face_Area_Norm > 0.0) || !std::isfinite(Face_Area_Norm)) { continue; }
                        /* compute_finitevol_faces returns Face_Area_Vec along +dp (j -> i); negate for i -> j! */
                        MhdFaceEdge e{};
                        e.i      = i;
                        e.j      = j;
                        e.A_vec  = {-Face_Area_Vec[0], -Face_Area_Vec[1], -Face_Area_Vec[2]};
                        e.A_norm = Face_Area_Norm;
                        edges_out.push_back(e);
                    }
                }
            }
        }
    }
}

/* Branch 1: GPU-resident compact MFM-MHD HLLD + Dedner core sub-stepper */
static bool run_hlld_gpu_branch(std::vector<MhdCellState> &cells,
                                int n_core,
                                const std::vector<MhdFaceEdge> &edges,
                                double dt_w,
                                double gamma,
                                double u_floor,
                                int enable_dedner,
                                int &n_substeps_out,
                                double &max_divb_out,
                                std::vector<double> &ghost_dVB_out,
                                std::vector<double> &ghost_dVPhi_out)
{
    n_substeps_out = 0;
    max_divb_out   = 0.0;
    const int n_tot   = (int)cells.size();
    const int n_ghost = n_tot - n_core;
    const int n_edges = (int)edges.size();
    if(n_core <= 0 || n_ghost < 0 || !(dt_w > 0.0)) { return false; }

    ghost_dVB_out.assign((size_t)n_ghost * 3u, 0.0);
    ghost_dVPhi_out.assign((size_t)n_ghost, 0.0);

    const MhdExecSpace exec{};
    Kokkos::View<MhdCellState *, MhdExecSpace> d_cells("ml_mhd_cells", (size_t)n_tot);
    Kokkos::View<MhdFaceEdge *,  MhdExecSpace> d_edges("ml_mhd_edges", (size_t)std::max(1, n_edges));
    Kokkos::View<double *,       MhdExecSpace> d_acc("ml_mhd_acc", (size_t)n_core * 10u);
    Kokkos::View<double *,       MhdExecSpace> d_gflux("ml_mhd_gflux", (size_t)std::max(1, n_ghost) * 4u);

    {
        auto h_cells = Kokkos::create_mirror_view(d_cells);
        for(int i = 0; i < n_tot; i++) { h_cells(i) = cells[(size_t)i]; }
        Kokkos::deep_copy(exec, d_cells, h_cells);
        if(n_edges > 0) {
            auto h_edges = Kokkos::create_mirror_view(d_edges);
            for(int e = 0; e < n_edges; e++) { h_edges(e) = edges[(size_t)e]; }
            Kokkos::deep_copy(exec, d_edges, h_edges);
        }
        Kokkos::deep_copy(exec, d_gflux, 0.0);
    }

    const double cfl            = ML_MHD_HLLD_CFL;
    const double dedner_cr      = ML_MHD_DEDNER_CR;
    const double divb_ratio_max = ML_MHD_DIVB_RATIO_MAX;

    double t_cur = 0.0;
    while(t_cur < dt_w - 1.0e-14 * dt_w) {
        if(n_substeps_out >= ML_MHD_HLLD_MAX_SUBSTEPS) { return false; }

        MhdCflVal cfl_v{};
        Kokkos::parallel_reduce("ml_mhd_cfl", Kokkos::RangePolicy<MhdExecSpace>(exec, 0, n_tot),
            KOKKOS_LAMBDA(const int i, MhdCflVal &acc) {
                const MhdCellState c = d_cells(i);
                if(!(c.mass > 0.0) || !(c.vol > 0.0) || !(c.u > 0.0) || !(c.h > 0.0)) {
                    acc.bad = 1;
                    return;
                }
                const double rho  = c.mass / c.vol;
                const double cs2  = gamma * (gamma - 1.0) * c.u;
                const double B2   = v_n2(c.VB) / (c.vol * c.vol);
                const double cf   = sqrt(mhd_fmax(1.0e-30, cs2 + B2 / rho));
                const double vsig = cf + sqrt(v_n2(c.vel));
                if(vsig > acc.c_h) { acc.c_h = vsig; }
                if(i < n_core) {
                    if(c.h < acc.h_min_core) { acc.h_min_core = c.h; }
                    const double dt_i = cfl * c.h / mhd_fmax(1.0e-30, vsig);
                    if(dt_i < acc.dt_min) { acc.dt_min = dt_i; }
                }
            }, MhdCflReducer(cfl_v));
        exec.fence("ml_mhd_cfl_fence");
        if(cfl_v.bad) { return false; }

        const double c_h = cfl_v.c_h;
        double dt_step = cfl_v.dt_min;
        if(enable_dedner && c_h > 0.0) {
            dt_step = std::min(dt_step, cfl * cfl_v.h_min_core / c_h);
        }
        const double dt = std::min(dt_step, dt_w - t_cur);
        if(!(dt > 0.0) || !std::isfinite(dt)) { return false; }

        Kokkos::deep_copy(exec, d_acc, 0.0);

        int riemann_bad = 0;
        if(n_edges > 0) {
            Kokkos::parallel_reduce("ml_mhd_faces", Kokkos::RangePolicy<MhdExecSpace>(exec, 0, n_edges),
                KOKKOS_LAMBDA(const int eidx, int &bad_acc) {
                    const MhdFaceEdge e = d_edges(eidx);
                    MhdFaceFluxDev fl{};
                    if(!hlld_dedner_face_flux_dev(d_cells(e.i), d_cells(e.j), e, gamma, c_h, enable_dedner, fl)) {
                        bad_acc += 1;
                        return;
                    }
                    const int oi = 10 * e.i;
                    Kokkos::atomic_add(&d_acc(oi + 0), -fl.mom.x * dt);
                    Kokkos::atomic_add(&d_acc(oi + 1), -fl.mom.y * dt);
                    Kokkos::atomic_add(&d_acc(oi + 2), -fl.mom.z * dt);
                    Kokkos::atomic_add(&d_acc(oi + 3), -fl.egy   * dt);
                    Kokkos::atomic_add(&d_acc(oi + 4), -fl.B.x   * dt);
                    Kokkos::atomic_add(&d_acc(oi + 5), -fl.B.y   * dt);
                    Kokkos::atomic_add(&d_acc(oi + 6), -fl.B.z   * dt);
                    Kokkos::atomic_add(&d_acc(oi + 7), -fl.phi   * dt);
                    Kokkos::atomic_add(&d_acc(oi + 8),  fl.Bn_st * e.A_norm);
                    Kokkos::atomic_add(&d_acc(oi + 9),  fl.dvol  * dt);

                    if(e.j < n_core) {
                        const int oj = 10 * e.j;
                        Kokkos::atomic_add(&d_acc(oj + 0),  fl.mom.x * dt);
                        Kokkos::atomic_add(&d_acc(oj + 1),  fl.mom.y * dt);
                        Kokkos::atomic_add(&d_acc(oj + 2),  fl.mom.z * dt);
                        Kokkos::atomic_add(&d_acc(oj + 3),  fl.egy   * dt);
                        Kokkos::atomic_add(&d_acc(oj + 4),  fl.B.x   * dt);
                        Kokkos::atomic_add(&d_acc(oj + 5),  fl.B.y   * dt);
                        Kokkos::atomic_add(&d_acc(oj + 6),  fl.B.z   * dt);
                        Kokkos::atomic_add(&d_acc(oj + 7),  fl.phi   * dt);
                        Kokkos::atomic_add(&d_acc(oj + 8), -fl.Bn_st * e.A_norm);
                        Kokkos::atomic_add(&d_acc(oj + 9), -fl.dvol  * dt);
                    } else {
                        const int og = 4 * (e.j - n_core);
                        Kokkos::atomic_add(&d_gflux(og + 0), fl.B.x * dt);
                        Kokkos::atomic_add(&d_gflux(og + 1), fl.B.y * dt);
                        Kokkos::atomic_add(&d_gflux(og + 2), fl.B.z * dt);
                        Kokkos::atomic_add(&d_gflux(og + 3), fl.phi * dt);
                    }
                }, Kokkos::Sum<int>(riemann_bad));
            exec.fence("ml_mhd_faces_fence");
            if(riemann_bad > 0) { return false; }
        }

        MhdStepDiagVal diag{};
        Kokkos::parallel_reduce("ml_mhd_update", Kokkos::RangePolicy<MhdExecSpace>(exec, 0, n_core),
            KOKKOS_LAMBDA(const int i, MhdStepDiagVal &da) {
                MhdCellState c = d_cells(i);
                const int oi = 10 * i;

                const double E_tot_old = c.mass * (c.u + 0.5 * v_n2(c.vel)) + 0.5 * v_n2(c.VB) / c.vol;
                Vec3d P_new  = v_add(v_mul(c.vel, c.mass), {d_acc(oi + 0), d_acc(oi + 1), d_acc(oi + 2)});
                double E_new = E_tot_old + d_acc(oi + 3);
                Vec3d VB_new = v_add(c.VB, {d_acc(oi + 4), d_acc(oi + 5), d_acc(oi + 6)});
                double VPhi_new = c.VPhi + d_acc(oi + 7);
                const double divB_i = d_acc(oi + 8);
                const double vol_new = c.vol + d_acc(oi + 9);
                if(!(vol_new > 0.1 * c.vol) || !isfinite(vol_new)) {
                    da.fail_code = 1;
                    return;
                }
                if(enable_dedner && c_h > 0.0 && dedner_cr > 0.0) {
                    const double tau = c.h / (dedner_cr * c_h);
                    if(tau > 0.0) { VPhi_new *= exp(-dt / tau); }
                }

                const Vec3d v_new = v_mul(P_new, 1.0 / c.mass);
                const double E_kin_new = 0.5 * c.mass * v_n2(v_new);
                const double E_mag_new = 0.5 * v_n2(VB_new) / vol_new;
                const double u_new     = (E_new - E_kin_new - E_mag_new) / c.mass;
                if(!(u_new >= u_floor) || !isfinite(u_new)) {
                    da.fail_code = 1;
                    return;
                }

                c.vel  = v_new;
                c.u    = u_new;
                c.vol  = vol_new;
                c.VB   = VB_new;
                c.VPhi = VPhi_new;
                c.divB = divB_i;
                d_cells(i) = c;

                const double B_mag = sqrt(v_n2(VB_new)) / vol_new;
                if(B_mag > 1.0e-30) {
                    const double ratio = c.h * fabs(divB_i / vol_new) / B_mag;
                    if(ratio > da.max_divb_ratio) { da.max_divb_ratio = ratio; }
                    if(ratio > divb_ratio_max)    { da.fail_code = 2; }
                }
            }, MhdStepDiagReducer(diag));
        exec.fence("ml_mhd_update_fence");
        if(diag.fail_code != 0) { return false; }
        if(diag.max_divb_ratio > max_divb_out) { max_divb_out = diag.max_divb_ratio; }
        t_cur += dt;
        n_substeps_out++;
    }

    auto h_cells = Kokkos::create_mirror_view(d_cells);
    Kokkos::deep_copy(exec, h_cells, d_cells);
    if(n_ghost > 0) {
        auto h_gflux = Kokkos::create_mirror_view(d_gflux);
        Kokkos::deep_copy(exec, h_gflux, d_gflux);
        exec.fence("ml_mhd_d2h_fence");
        for(int g = 0; g < n_ghost; g++) {
            ghost_dVB_out[(size_t)g * 3u + 0u] = h_gflux(4 * g + 0);
            ghost_dVB_out[(size_t)g * 3u + 1u] = h_gflux(4 * g + 1);
            ghost_dVB_out[(size_t)g * 3u + 2u] = h_gflux(4 * g + 2);
            ghost_dVPhi_out[(size_t)g]         = h_gflux(4 * g + 3);
        }
    } else {
        exec.fence("ml_mhd_d2h_fence");
    }
    for(int i = 0; i < n_core; i++) { cells[(size_t)i] = h_cells(i); }
    return true;
}

} /* anonymous namespace */

void ml_op_mhd_reset_stats(void)
{
    g_mhd_stats = MhdStats{};
}

void ml_op_mhd_finalize(void)
{
    /* No persistent device allocations held across finalize */
}

void ml_op_mhd_get_stats(uint64_t *calls, uint64_t *hlld_calls, uint64_t *induct_calls,
                         uint64_t *substeps_tot, uint64_t *vetoes,
                         double *max_divb_seen, double *eval_ms)
{
    if(calls)         { *calls         = g_mhd_stats.calls; }
    if(hlld_calls)    { *hlld_calls    = g_mhd_stats.hlld_calls; }
    if(induct_calls)  { *induct_calls  = g_mhd_stats.induct_calls; }
    if(substeps_tot)  { *substeps_tot  = g_mhd_stats.substeps_tot; }
    if(vetoes)        { *vetoes        = g_mhd_stats.vetoes; }
    if(max_divb_seen) { *max_divb_seen = g_mhd_stats.max_divb_seen; }
    if(eval_ms)       { *eval_ms       = g_mhd_stats.eval_ms; }
}

bool ml_op_mhd_solve_window_collective(MPI_Comm comm,
                                       double dt_w,
                                       const double x_c0[3], const double v_c0[3],
                                       const double x_c1[3],
                                       const double disk_axis[3],
                                       double r_cut,
                                       const MlSsMonopoleSpline &sp_gas,
                                       bool allow_orbital_induction,
                                       const int *core_gas_idx, int n_core_gas_loc,
                                       const double *core_pos_end,
                                       const double *core_vel_end,
                                       const double *core_u_end,
                                       MlMhdWindowResult &res_out)
{
    res_out = MlMhdWindowResult{};
    if(!(dt_w > 0.0) || !std::isfinite(dt_w)) { return false; }

    const auto t0 = std::chrono::steady_clock::now();
    GIZMO_GPU_ENSURE_ALL_FRESH();

    int n_ranks = 1, rank = 0;
    MPI_Comm_size(comm, &n_ranks);
    MPI_Comm_rank(comm, &rank);

    const double gamma_val = (double)GAMMA_DEFAULT;
    const double u_floor   = std::max(1.0e-12, (double)All.MinEgySpec);

    /* 1. Compute collective core counts, max relative displacement, and estimated MHD CFL substeps */
    double loc_max_reldisp = 0.0;
    double loc_max_vsig_over_h = 0.0;
    double loc_h_min = 1.0e30;
    double loc_c_h   = 0.0;
    double loc_v_tot = 0.0;
    int    loc_bad   = 0;

    for(int g = 0; g < n_core_gas_loc; g++) {
        const int i = core_gas_idx[g];
        if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0) || !(CellP[i].Density > 0.0)) {
            loc_bad = 1;
            continue;
        }
        const double m   = (double)P[i].Mass;
        const double rho = (double)CellP[i].Density;
        const double vol = m / rho;
        const double h   = std::max(1.0e-30, (double)P[i].KernelRadius);
        const double u   = std::max(u_floor, (double)CellP[i].InternalEnergy);
        const double Bx  = (double)CellP[i].B[0] / vol;
        const double By  = (double)CellP[i].B[1] / vol;
        const double Bz  = (double)CellP[i].B[2] / vol;
        const double B2  = Bx * Bx + By * By + Bz * Bz;
        const double cf  = sqrt(std::max(1.0e-30, gamma_val * (gamma_val - 1.0) * u + B2 / rho));
        const double vx  = (double)P[i].Vel[0] - v_c0[0];
        const double vy  = (double)P[i].Vel[1] - v_c0[1];
        const double vz  = (double)P[i].Vel[2] - v_c0[2];
        const double vsig = cf + sqrt(vx * vx + vy * vy + vz * vz);
        if(vsig > loc_c_h) { loc_c_h = vsig; }
        if(h < loc_h_min)  { loc_h_min = h; }
        if(vsig / h > loc_max_vsig_over_h) { loc_max_vsig_over_h = vsig / h; }
        loc_v_tot += vol;

        if(core_pos_end) {
            double dx = (core_pos_end[g * 3 + 0] - x_c1[0]) - ((double)P[i].Pos[0] - x_c0[0]);
            double dy = (core_pos_end[g * 3 + 1] - x_c1[1]) - ((double)P[i].Pos[1] - x_c0[1]);
            double dz = (core_pos_end[g * 3 + 2] - x_c1[2]) - ((double)P[i].Pos[2] - x_c0[2]);
            mhd_wrap_delta(dx, dy, dz);
            const double rd = sqrt(dx * dx + dy * dy + dz * dz) / h;
            if(rd > loc_max_reldisp) { loc_max_reldisp = rd; }
        }
    }

    int loc_ic[2] = {n_core_gas_loc, loc_bad};
    int glob_ic[2] = {0, 0};
    MPI_Allreduce(loc_ic, glob_ic, 2, MPI_INT, MPI_SUM, comm);
    const int n_core_glob = glob_ic[0];
    if(n_core_glob <= 0 || glob_ic[1] != 0) {
        g_mhd_stats.vetoes++;
        return false;
    }

    double loc_max3[3]  = {loc_max_reldisp, loc_max_vsig_over_h, loc_c_h};
    double glob_max3[3] = {0.0, 0.0, 0.0};
    MPI_Allreduce(loc_max3, glob_max3, 3, MPI_DOUBLE, MPI_MAX, comm);
    double glob_h_min = 1.0e30;
    MPI_Allreduce(&loc_h_min, &glob_h_min, 1, MPI_DOUBLE, MPI_MIN, comm);
    double glob_v_tot = 0.0;
    MPI_Allreduce(&loc_v_tot, &glob_v_tot, 1, MPI_DOUBLE, MPI_SUM, comm);

    const double glob_max_reldisp = glob_max3[0];
    const double glob_max_rate    = std::max(glob_max3[1], glob_max3[2] / std::max(1.0e-30, glob_h_min));
    const double est_substeps     = dt_w * glob_max_rate / ML_MHD_HLLD_CFL;

    const bool try_hlld = (n_core_glob <= ML_MHD_HLLD_MAX_CORE &&
                           glob_max_reldisp <= ML_MHD_HLLD_MAX_RELDISP &&
                           est_substeps <= (double)ML_MHD_HLLD_MAX_SUBSTEPS);

    g_mhd_stats.calls++;

    /* =========================================================================
     * BRANCH 1: Compact GPU MFM-MHD HLLD + Dedner Core Sub-Stepper
     * ========================================================================= */
    if(try_hlld) {
        std::vector<uint8_t> is_core_flag((size_t)std::max(1, N_gas), 0u);
        double loc_h_max = 0.0;
        for(int g = 0; g < n_core_gas_loc; g++) {
            const int i = core_gas_idx[g];
            is_core_flag[(size_t)i] = 1u;
            if((double)P[i].KernelRadius > loc_h_max) { loc_h_max = (double)P[i].KernelRadius; }
        }
        double glob_h_max = 0.0;
        MPI_Allreduce(&loc_h_max, &glob_h_max, 1, MPI_DOUBLE, MPI_MAX, comm);

        const double ghost_rad = r_cut + 2.0 * glob_h_max;
        std::vector<int> ext_ghost_local;
        for(int i = 0; i < N_gas; i++) {
            if(is_core_flag[(size_t)i] || P[i].Type != 0 || !(P[i].Mass > 0.0) || !(CellP[i].Density > 0.0)) { continue; }
            double dx = (double)P[i].Pos[0] - x_c0[0];
            double dy = (double)P[i].Pos[1] - x_c0[1];
            double dz = (double)P[i].Pos[2] - x_c0[2];
            mhd_wrap_delta(dx, dy, dz);
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            if(r <= ghost_rad || r - (double)P[i].KernelRadius <= r_cut) {
                ext_ghost_local.push_back(i);
            }
        }

        int n_ghost_loc = (int)ext_ghost_local.size();
        int n_ghost_glob = 0;
        MPI_Allreduce(&n_ghost_loc, &n_ghost_glob, 1, MPI_INT, MPI_SUM, comm);

        const size_t max_mpi_b = (size_t)(std::numeric_limits<int>::max() / 2);
        if(n_ghost_glob <= ML_MHD_HLLD_MAX_GHOST &&
           (size_t)(n_core_glob + n_ghost_glob) * sizeof(MhdGasWire) < max_mpi_b) {

            auto pack_wire = [&](int i, int slot, int is_g) {
                MhdGasWire w{};
                w.id = (uint64_t)P[i].ID;
                w.child = (uint64_t)P[i].ID_child_number;
                w.gen = (uint64_t)P[i].ID_generation;
                w.owner_rank = rank;
                w.local_slot = slot;
                w.is_ghost   = is_g;
                w.mass       = (double)P[i].Mass;
                w.density    = (double)CellP[i].Density;
                w.h          = std::max(1.0e-30, (double)P[i].KernelRadius);
                w.psize      = std::max(1.0e-30, (double)P[i].Get_Particle_Size());
                w.u          = std::max(u_floor, (double)CellP[i].InternalEnergy);
                w.cnum       = (double)CellP[i].ConditionNumber;
                for(int d = 0; d < 3; d++) {
                    w.pos[d] = (double)P[i].Pos[d];
                    w.vel[d] = (double)P[i].Vel[d];
                    w.VB[d]  = (double)CellP[i].B[d];
                }
#ifdef DIVBCLEANING_DEDNER
                w.phi_mass = (double)CellP[i].Phi;
#else
                w.phi_mass = 0.0;
#endif
                w.divB    = (double)CellP[i].divB;
                w.nv_t[0] = (double)CellP[i].NV_T[0][0]; w.nv_t[1] = (double)CellP[i].NV_T[0][1]; w.nv_t[2] = (double)CellP[i].NV_T[0][2];
                w.nv_t[3] = (double)CellP[i].NV_T[1][1]; w.nv_t[4] = (double)CellP[i].NV_T[1][2]; w.nv_t[5] = (double)CellP[i].NV_T[2][2];
#if defined(KERNEL_CRK_FACES)
                for(int q = 0; q < 16; q++) { w.crk[q] = (double)CellP[i].Tensor_CRK_Face_Corrections[q]; }
#endif
                return w;
            };

            std::vector<MhdGasWire> loc_core((size_t)n_core_gas_loc);
            for(int g = 0; g < n_core_gas_loc; g++) { loc_core[(size_t)g] = pack_wire(core_gas_idx[g], g, 0); }
            std::vector<MhdGasWire> loc_ghost(ext_ghost_local.size());
            for(size_t k = 0; k < ext_ghost_local.size(); k++) { loc_ghost[k] = pack_wire(ext_ghost_local[k], (int)k, 1); }

            auto gather_wires = [&](const std::vector<MhdGasWire> &lv, std::vector<MhdGasWire> &gv) {
                if(n_ranks == 1) { gv = lv; return; }
                std::vector<int> rcnts((size_t)n_ranks, 0), rdispls((size_t)n_ranks, 0);
                int my_b = (int)(lv.size() * sizeof(MhdGasWire));
                MPI_Allgather(&my_b, 1, MPI_INT, rcnts.data(), 1, MPI_INT, comm);
                int tot_b = 0;
                for(int r = 0; r < n_ranks; r++) { rdispls[(size_t)r] = tot_b; tot_b += rcnts[(size_t)r]; }
                gv.resize((size_t)tot_b / sizeof(MhdGasWire));
                MPI_Allgatherv(lv.empty() ? nullptr : lv.data(), my_b, MPI_BYTE,
                               gv.empty() ? nullptr : gv.data(), rcnts.data(), rdispls.data(), MPI_BYTE, comm);
            };

            std::vector<MhdGasWire> glob_core, glob_ghost;
            gather_wires(loc_core, glob_core);
            gather_wires(loc_ghost, glob_ghost);

            auto wire_lt = [](const MhdGasWire &a, const MhdGasWire &b) {
                if(a.id != b.id)       { return a.id < b.id; }
                if(a.child != b.child) { return a.child < b.child; }
                return a.gen < b.gen;
            };
            std::sort(glob_core.begin(), glob_core.end(), wire_lt);
            std::sort(glob_ghost.begin(), glob_ghost.end(), wire_lt);

            const int n_tot = n_core_glob + n_ghost_glob;
            std::vector<MhdGasWire> all_w;
            all_w.reserve((size_t)n_tot);
            all_w.insert(all_w.end(), glob_core.begin(), glob_core.end());
            all_w.insert(all_w.end(), glob_ghost.begin(), glob_ghost.end());

            std::vector<MhdFaceEdge> edges;
            mhd_build_undirected_edges(all_w, n_core_glob, n_tot, edges);

            std::vector<MhdCellState> cells((size_t)n_tot);
            for(int i = 0; i < n_tot; i++) {
                const MhdGasWire &w = all_w[(size_t)i];
                MhdCellState &cs = cells[(size_t)i];
                cs.mass = w.mass;
                cs.vol  = w.mass / std::max(1.0e-30, w.density);
                cs.h    = w.h;
                cs.u    = w.u;
                cs.pos  = {w.pos[0], w.pos[1], w.pos[2]};
                cs.vel  = {w.vel[0], w.vel[1], w.vel[2]};
                cs.VB   = {w.VB[0],  w.VB[1],  w.VB[2]};
                /* Convert GIZMO mass-weighted Phi (m*phi) -> volumetric V*phi = Phi / rho */
                cs.VPhi = w.phi_mass / std::max(1.0e-30, w.density);
                cs.divB = w.divB;
            }

            int n_sub = 0;
            double max_divb = 0.0;
            std::vector<double> g_dVB, g_dVPhi;
#ifdef DIVBCLEANING_DEDNER
            const int en_ded = 1;
#else
            const int en_ded = 0;
#endif
            const int loc_ok = run_hlld_gpu_branch(cells, n_core_glob, edges, dt_w,
                                                   gamma_val, u_floor, en_ded,
                                                   n_sub, max_divb, g_dVB, g_dVPhi) ? 1 : 0;
            int glob_ok = 0;
            MPI_Allreduce(&loc_ok, &glob_ok, 1, MPI_INT, MPI_LAND, comm);
            if(glob_ok) {
                res_out.valid          = true;
                res_out.used_hlld      = true;
                res_out.n_local_gas    = n_core_gas_loc;
                res_out.n_substeps     = n_sub;
                res_out.max_divb_ratio = max_divb;
                res_out.v_tot_glob     = glob_v_tot;
                res_out.vb_new.assign((size_t)n_core_gas_loc * 3u, 0.0);
                res_out.phi_new.assign((size_t)n_core_gas_loc, 0.0);
                res_out.divb_new.assign((size_t)n_core_gas_loc, 0.0);

                double dE_mag_loc = 0.0;
                for(int i = 0; i < n_core_glob; i++) {
                    const MhdGasWire &w = glob_core[(size_t)i];
                    if(w.owner_rank != rank) { continue; }
                    const int slot = w.local_slot;
                    const MhdCellState &cs = cells[(size_t)i];
                    const double V0 = w.mass / std::max(1.0e-30, w.density);
                    const double VB0_2 = w.VB[0] * w.VB[0] + w.VB[1] * w.VB[1] + w.VB[2] * w.VB[2];
                    const double VB1_2 = v_n2(cs.VB);
                    dE_mag_loc += 0.5 * (VB1_2 / cs.vol - VB0_2 / V0);

                    res_out.vb_new[(size_t)slot * 3u + 0u] = cs.VB.x;
                    res_out.vb_new[(size_t)slot * 3u + 1u] = cs.VB.y;
                    res_out.vb_new[(size_t)slot * 3u + 2u] = cs.VB.z;
                    /* Convert volumetric V*phi back to GIZMO mass-weighted m*phi = (V*phi) * (m / V) */
                    res_out.phi_new[(size_t)slot]  = cs.VPhi * (w.mass / cs.vol);
                    res_out.divb_new[(size_t)slot] = cs.divB;
                }

                for(int gj = 0; gj < n_ghost_glob; gj++) {
                    const MhdGasWire &w = glob_ghost[(size_t)gj];
                    if(w.owner_rank != rank) { continue; }
                    const double dBx = g_dVB[(size_t)gj * 3u + 0u];
                    const double dBy = g_dVB[(size_t)gj * 3u + 1u];
                    const double dBz = g_dVB[(size_t)gj * 3u + 2u];
                    const double dVP = g_dVPhi[(size_t)gj];
                    if(dBx == 0.0 && dBy == 0.0 && dBz == 0.0 && dVP == 0.0) { continue; }
                    const int p_idx_g = ext_ghost_local[(size_t)w.local_slot];
                    res_out.ext_ghost_idx.push_back(p_idx_g);
                    res_out.ext_ghost_keys.push_back(MlParticleKey{w.id, w.child, w.gen});
                    res_out.ext_ghost_dVB.push_back(dBx);
                    res_out.ext_ghost_dVB.push_back(dBy);
                    res_out.ext_ghost_dVB.push_back(dBz);
                    res_out.ext_ghost_dPhi.push_back(dVP * w.density);
                }

                res_out.dE_mag_loc = dE_mag_loc;
                MPI_Allreduce(&dE_mag_loc, &res_out.dE_mag_glob, 1, MPI_DOUBLE, MPI_SUM, comm);

                g_mhd_stats.hlld_calls++;
                g_mhd_stats.substeps_tot += (uint64_t)n_sub;
                if(max_divb > g_mhd_stats.max_divb_seen) { g_mhd_stats.max_divb_seen = max_divb; }
                g_mhd_stats.eval_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return true;
            }
            /* If HLLD failed closed (e.g. divB/positivity/substeps), do NOT fall through if not orbital */
            if(!allow_orbital_induction) {
                g_mhd_stats.vetoes++;
                return false;
            }
        }
    }

    /* =========================================================================
     * BRANCH 2: Deep-Hierarchy Multi-Orbit Ideal-MHD Frozen-In Co-Rotation +
     *           Live-Spline Omega-Shear Induction + Dedner Damping (GPU)
     * ========================================================================= */
    if(!allow_orbital_induction || !sp_gas.valid || !core_pos_end) {
        g_mhd_stats.vetoes++;
        return false;
    }

    double ez[3] = {disk_axis[0], disk_axis[1], disk_axis[2]};
    const double ez_n = sqrt(ez[0] * ez[0] + ez[1] * ez[1] + ez[2] * ez[2]);
    if(ez_n > 1.0e-12) { ez[0] /= ez_n; ez[1] /= ez_n; ez[2] /= ez_n; }
    else               { ez[0] = 0.0; ez[1] = 0.0; ez[2] = 1.0; }

    res_out.vb_new.assign((size_t)n_core_gas_loc * 3u, 0.0);
    res_out.phi_new.assign((size_t)n_core_gas_loc, 0.0);
    res_out.divb_new.assign((size_t)n_core_gas_loc, 0.0);

    int loc_ind_bad = 0;
    double dE_mag_loc = 0.0;

    if(n_core_gas_loc > 0) {
        const MhdExecSpace exec{};
        /* Pack rank-local core gas cells for GPU kernel:
         * [0..2]=x0, [3..5]=v0, [6..8]=x1, [9..11]=VB0, [12]=vol0, [13]=h, [14]=u0, [15]=phi_mass, [16]=mass */
        Kokkos::View<double *[17], MhdExecSpace> d_in("ml_mhd_ind_in", (size_t)n_core_gas_loc);
        Kokkos::View<double *[5],  MhdExecSpace> d_out("ml_mhd_ind_out", (size_t)n_core_gas_loc); /* [VB1x,y,z, phi1, dEmag] */
        auto h_in  = Kokkos::create_mirror_view(d_in);
        auto h_out = Kokkos::create_mirror_view(d_out);

        for(int g = 0; g < n_core_gas_loc; g++) {
            const int i = core_gas_idx[g];
            const double m   = (double)P[i].Mass;
            const double rho = std::max(1.0e-30, (double)CellP[i].Density);
            h_in(g, 0)  = (double)P[i].Pos[0] - x_c0[0];
            h_in(g, 1)  = (double)P[i].Pos[1] - x_c0[1];
            h_in(g, 2)  = (double)P[i].Pos[2] - x_c0[2];
            h_in(g, 3)  = (double)P[i].Vel[0] - v_c0[0];
            h_in(g, 4)  = (double)P[i].Vel[1] - v_c0[1];
            h_in(g, 5)  = (double)P[i].Vel[2] - v_c0[2];
            h_in(g, 6)  = core_pos_end[g * 3 + 0] - x_c1[0];
            h_in(g, 7)  = core_pos_end[g * 3 + 1] - x_c1[1];
            h_in(g, 8)  = core_pos_end[g * 3 + 2] - x_c1[2];
            h_in(g, 9)  = (double)CellP[i].B[0];
            h_in(g, 10) = (double)CellP[i].B[1];
            h_in(g, 11) = (double)CellP[i].B[2];
            h_in(g, 12) = m / rho;
            h_in(g, 13) = std::max(1.0e-30, (double)P[i].KernelRadius);
            h_in(g, 14) = std::max(u_floor, core_u_end ? core_u_end[g] : (double)CellP[i].InternalEnergy);
#ifdef DIVBCLEANING_DEDNER
            h_in(g, 15) = (double)CellP[i].Phi;
#else
            h_in(g, 15) = 0.0;
#endif
            h_in(g, 16) = m;
        }
        Kokkos::deep_copy(exec, d_in, h_in);

        const double ez0 = ez[0], ez1 = ez[1], ez2 = ez[2];
        const double r_eps = 1.0e-12 * std::max(1.0e-6, r_cut);
        const MlSsMonopoleSpline sp = sp_gas;
        const double shear_max = ML_MHD_SHEAR_AMP_MAX;
        const double ded_cr    = ML_MHD_DEDNER_CR;

        Kokkos::parallel_reduce("ml_mhd_orbital_induct",
            Kokkos::RangePolicy<MhdExecSpace>(exec, 0, n_core_gas_loc),
            KOKKOS_LAMBDA(const int g, int &bad_acc) {
                const double r0x = d_in(g, 0), r0y = d_in(g, 1), r0z = d_in(g, 2);
                const double v0x = d_in(g, 3), v0y = d_in(g, 4), v0z = d_in(g, 5);
                const double r1x = d_in(g, 6), r1y = d_in(g, 7), r1z = d_in(g, 8);
                const double B0x = d_in(g, 9), B0y = d_in(g, 10), B0z = d_in(g, 11);
                const double vol = d_in(g, 12);
                const double hi  = d_in(g, 13);
                const double ui  = d_in(g, 14);
                const double ph0 = d_in(g, 15);
                const double mi  = d_in(g, 16);

                const double z0  = r0x * ez0 + r0y * ez1 + r0z * ez2;
                const double z1  = r1x * ez0 + r1y * ez1 + r1z * ez2;
                const double R0x = r0x - z0 * ez0, R0y = r0y - z0 * ez1, R0z = r0z - z0 * ez2;
                const double R1x = r1x - z1 * ez0, R1y = r1y - z1 * ez1, R1z = r1z - z1 * ez2;
                const double R0  = sqrt(R0x * R0x + R0y * R0y + R0z * R0z);
                const double R1  = sqrt(R1x * R1x + R1y * R1y + R1z * R1z);

                double B1x = B0x, B1y = B0y, B1z = B0z;
                if(R0 > r_eps && R1 > r_eps) {
                    const double er0x = R0x / R0, er0y = R0y / R0, er0z = R0z / R0;
                    const double er1x = R1x / R1, er1y = R1y / R1, er1z = R1z / R1;
                    /* e_phi = e_z x e_r */
                    const double ep0x = ez1 * er0z - ez2 * er0y;
                    const double ep0y = ez2 * er0x - ez0 * er0z;
                    const double ep0z = ez0 * er0y - ez1 * er0x;
                    const double ep1x = ez1 * er1z - ez2 * er1y;
                    const double ep1y = ez2 * er1x - ez0 * er1z;
                    const double ep1z = ez0 * er1y - ez1 * er1x;

                    const double VBr0 = B0x * er0x + B0y * er0y + B0z * er0z;
                    const double VBp0 = B0x * ep0x + B0y * ep0y + B0z * ep0z;
                    const double VBz0 = B0x * ez0  + B0y * ez1  + B0z * ez2;
                    const double VB0_mag = sqrt(B0x * B0x + B0y * B0y + B0z * B0z);

                    /* Live-spline differential rotation shear S = r dOmega/dr */
                    const double r_sph = sqrt(r0x * r0x + r0y * r0y + r0z * r0z);
                    double phi_sp = 0.0, dphi_dr = 0.0, d2phi_dr2 = 0.0;
                    ml_ss_spline_eval_dev(sp, mhd_fmax(r_sph, r_eps), phi_sp, dphi_dr, d2phi_dr2);
                    const double om2 = mhd_fmax(0.0, dphi_dr / mhd_fmax(r_sph, r_eps));
                    const double om  = sqrt(om2);
                    double shear_mag = 0.0;
                    if(om > 1.0e-30 && r_sph > r_eps) {
                        shear_mag = (r_sph * d2phi_dr2 - dphi_dr) / (2.0 * r_sph * om);
                    }
                    const double vphi0 = v0x * ep0x + v0y * ep0y + v0z * ep0z;
                    const double sgn_om = (vphi0 >= 0.0) ? 1.0 : -1.0;
                    const double dVBp_shear = sgn_om * shear_mag * dt_w * VBr0;

                    /* Fail-closed OOD shear amplification guard */
                    if(VB0_mag > 1.0e-30 && fabs(dVBp_shear) > shear_max * VB0_mag) {
                        bad_acc += 1;
                    }
                    /* Fail-closed non-axisymmetric low-beta guard (beta < 0.5 with substantial radial field) */
                    const double Emag0 = 0.5 * (VB0_mag * VB0_mag) / vol;
                    const double Eth0  = mi * ui;
                    if(Emag0 > 2.0 * Eth0 && fabs(VBr0) > 0.1 * VB0_mag) {
                        bad_acc += 1;
                    }

                    const double VBp1 = VBp0 + dVBp_shear;
                    B1x = VBr0 * er1x + VBp1 * ep1x + VBz0 * ez0;
                    B1y = VBr0 * er1y + VBp1 * ep1y + VBz0 * ez1;
                    B1z = VBr0 * er1z + VBp1 * ep1z + VBz0 * ez2;
                }

                /* Dedner parabolic damping over dt_w */
                const double rho = mi / vol;
                const double B2  = (B1x * B1x + B1y * B1y + B1z * B1z) / (vol * vol);
                const double cf  = sqrt(mhd_fmax(1.0e-30, gamma_val * (gamma_val - 1.0) * ui + B2 / rho));
                const double damp = exp(-mhd_fmin(50.0, ded_cr * cf * dt_w / hi));
                const double ph1  = ph0 * damp;

                const double dEmag = 0.5 * ((B1x * B1x + B1y * B1y + B1z * B1z)
                                          - (B0x * B0x + B0y * B0y + B0z * B0z)) / vol;
                if(!isfinite(B1x) || !isfinite(B1y) || !isfinite(B1z) || !isfinite(ph1) || !isfinite(dEmag)) {
                    bad_acc += 1;
                }
                d_out(g, 0) = B1x;
                d_out(g, 1) = B1y;
                d_out(g, 2) = B1z;
                d_out(g, 3) = ph1;
                d_out(g, 4) = dEmag;
            }, Kokkos::Sum<int>(loc_ind_bad));
        Kokkos::deep_copy(exec, h_out, d_out);
        exec.fence("ml_mhd_induct_fence");

        for(int g = 0; g < n_core_gas_loc; g++) {
            res_out.vb_new[(size_t)g * 3u + 0u] = h_out(g, 0);
            res_out.vb_new[(size_t)g * 3u + 1u] = h_out(g, 1);
            res_out.vb_new[(size_t)g * 3u + 2u] = h_out(g, 2);
            res_out.phi_new[(size_t)g]          = h_out(g, 3);
            res_out.divb_new[(size_t)g]         = 0.0;
            dE_mag_loc += h_out(g, 4);
        }
    }

    int glob_ind_bad = 0;
    MPI_Allreduce(&loc_ind_bad, &glob_ind_bad, 1, MPI_INT, MPI_SUM, comm);
    if(glob_ind_bad > 0) {
        res_out = MlMhdWindowResult{};
        g_mhd_stats.vetoes++;
        return false;
    }

    res_out.valid          = true;
    res_out.used_hlld      = false;
    res_out.n_local_gas    = n_core_gas_loc;
    res_out.n_substeps     = 1;
    res_out.max_divb_ratio = 0.0;
    res_out.dE_mag_loc     = dE_mag_loc;
    res_out.v_tot_glob     = glob_v_tot;
    MPI_Allreduce(&dE_mag_loc, &res_out.dE_mag_glob, 1, MPI_DOUBLE, MPI_SUM, comm);

    g_mhd_stats.induct_calls++;
    g_mhd_stats.eval_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool ml_op_mhd_apply_window_commit(const int *p_idx, int ng,
                                   const MlMhdWindowResult *mhd_res,
                                   const double *cc_mhd_b_glob,
                                   double v_gas_committed_glob)
{
    if(mhd_res && mhd_res->valid && mhd_res->n_local_gas == ng) {
        for(int g = 0; g < ng; g++) {
            const int i = p_idx[g];
            if(i < 0 || i >= N_gas || P[i].Type != 0) { continue; }
            for(int d = 0; d < 3; d++) {
                const double vb = mhd_res->vb_new[(size_t)g * 3u + (size_t)d];
                if(std::isfinite(vb)) {
                    CellP[i].B[d]     = (MyDouble)vb;
                    CellP[i].BPred[d] = (MyDouble)vb;
                }
                CellP[i].DtB[d] = 0;
#ifdef DIVBCLEANING_DEDNER
                CellP[i].DtB_PhiCorr[d] = 0;
#endif
            }
            CellP[i].divB = (MyFloat)mhd_res->divb_new[(size_t)g];
#ifdef DIVBCLEANING_DEDNER
            const double ph = mhd_res->phi_new[(size_t)g];
            if(std::isfinite(ph)) {
                CellP[i].Phi     = (MyDouble)ph;
                CellP[i].PhiPred = (MyDouble)ph;
            }
            CellP[i].DtPhi = 0;
#endif
        }

        /* Deliver exact antisymmetric Branch-1 1-ring exterior ghost return credits */
        for(size_t k = 0; k < mhd_res->ext_ghost_idx.size(); k++) {
            const int j = mhd_res->ext_ghost_idx[k];
            if(j < 0 || j >= N_gas || P[j].Type != 0) { continue; }
            const MlParticleKey &ek = mhd_res->ext_ghost_keys[k];
            if((uint64_t)P[j].ID != ek.id || (uint64_t)P[j].ID_child_number != ek.id_child ||
               (uint64_t)P[j].ID_generation != ek.id_gen) { continue; }
            for(int d = 0; d < 3; d++) {
                const double dvb = mhd_res->ext_ghost_dVB[k * 3u + (size_t)d];
                if(std::isfinite(dvb)) {
                    CellP[j].B[d]     += (MyDouble)dvb;
                    CellP[j].BPred[d] += (MyDouble)dvb;
                }
            }
#ifdef DIVBCLEANING_DEDNER
            if(k < mhd_res->ext_ghost_dPhi.size() && std::isfinite(mhd_res->ext_ghost_dPhi[k])) {
                CellP[j].Phi     += (MyDouble)mhd_res->ext_ghost_dPhi[k];
                CellP[j].PhiPred += (MyDouble)mhd_res->ext_ghost_dPhi[k];
            }
#endif
        }
    }

    /* Apply harvested cross-cut exterior MFM magnetic flux volume-weighted across core cells
     * (preserves exact global sum_i V_i * B_i across continuous Mode B cuts). */
    if(cc_mhd_b_glob && v_gas_committed_glob > 0.0 && ng > 0) {
        const bool any_cc = (cc_mhd_b_glob[0] != 0.0 || cc_mhd_b_glob[1] != 0.0 ||
                             cc_mhd_b_glob[2] != 0.0 || cc_mhd_b_glob[3] != 0.0);
        if(any_cc) {
            const double inv_v = 1.0 / v_gas_committed_glob;
            for(int g = 0; g < ng; g++) {
                const int i = p_idx[g];
                if(i < 0 || i >= N_gas || P[i].Type != 0 || !(CellP[i].Density > 0.0)) { continue; }
                const double w = ((double)P[i].Mass / (double)CellP[i].Density) * inv_v;
                for(int d = 0; d < 3; d++) {
                    if(std::isfinite(cc_mhd_b_glob[d])) {
                        CellP[i].B[d]     += (MyDouble)(w * cc_mhd_b_glob[d]);
                        CellP[i].BPred[d] += (MyDouble)(w * cc_mhd_b_glob[d]);
                    }
                }
#ifdef DIVBCLEANING_DEDNER
                if(std::isfinite(cc_mhd_b_glob[3])) {
                    CellP[i].Phi     += (MyDouble)(w * cc_mhd_b_glob[3]);
                    CellP[i].PhiPred += (MyDouble)(w * cc_mhd_b_glob[3]);
                }
#endif
            }
        }
    }
    return true;
}

#endif /* ML_SUPERSTEP && MAGNETIC && !GIZMO_ML_STANDALONE_TEST */
