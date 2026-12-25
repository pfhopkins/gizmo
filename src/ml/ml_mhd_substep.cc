/* ============================================================================
 * GIZMO-ML Stage 4.5B: Compact GPU-Resident MFM-MHD Core Sub-Stepper
 * (`src/ml/ml_mhd_substep.cc`)
 * ============================================================================ */

#include <Kokkos_Core.hpp>
#ifndef ML_MHD_SUBSTEP_STANDALONE_TEST
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#else
#define ML_SUPERSTEP 1
#ifndef DMAX
#define DMAX(a,b) (((a)>(b))?(a):(b))
#endif
#ifndef DMIN
#define DMIN(a,b) (((a)<(b))?(a):(b))
#endif
#endif

#ifdef ML_SUPERSTEP

#include "ml_mhd_substep.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace ml_mhd_substep {
namespace {

KOKKOS_INLINE_FUNCTION Vec3d v_add(const Vec3d &a, const Vec3d &b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
KOKKOS_INLINE_FUNCTION Vec3d v_sub(const Vec3d &a, const Vec3d &b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
KOKKOS_INLINE_FUNCTION Vec3d v_mul(const Vec3d &a, double s)       { return {a.x * s, a.y * s, a.z * s}; }
KOKKOS_INLINE_FUNCTION double v_dot(const Vec3d &a, const Vec3d &b){ return a.x * b.x + a.y * b.y + a.z * b.z; }
KOKKOS_INLINE_FUNCTION double v_n2(const Vec3d &a)                 { return a.x * a.x + a.y * a.y + a.z * a.z; }

struct FaceFluxDev {
    Vec3d  mom{};
    double egy   = 0.0;
    Vec3d  B{};
    double phi   = 0.0;
    double Bn_st = 0.0;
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
    const double disc = DMAX(0.0, sum * sum - 4.0 * cs2 * vax2);
    return sqrt(DMAX(1.0e-30, 0.5 * (sum + sqrt(disc))));
}

KOKKOS_INLINE_FUNCTION
void phys_flux_dev(double rho, double vx, double vy, double vz,
                   double Bx, double By, double Bz, double pt, double E,
                   double phi_st, int enable_dedner, double F[8])
{
    const double vdotB = vx * Bx + vy * By + vz * Bz;
    F[0] = rho * vx;
    F[1] = rho * vx * vx + pt - Bx * Bx;
    F[2] = rho * vx * vy - Bx * By;
    F[3] = rho * vx * vz - Bx * Bz;
    F[4] = (E + pt) * vx - Bx * vdotB;
    F[5] = enable_dedner ? phi_st : 0.0;
    F[6] = vx * By - vy * Bx;
    F[7] = vx * Bz - vz * Bx;
}

KOKKOS_INLINE_FUNCTION
void compute_star_dev(double rho, double vx, double vy, double vz,
                      double Bx, double By, double Bz, double pt, double E,
                      double S, double SM, double ptS,
                      double &vys, double &vzs, double &Bys, double &Bzs, double &Es)
{
    const double d = rho * (S - vx) * (S - SM) - Bx * Bx;
    const double scale = DMAX(1.0, rho * (S - vx) * (S - vx) + Bx * Bx);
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
bool hlld_dedner_face_flux_dev(const CellState &cL, const CellState &cR,
                               const FaceEdge &e, double gamma, double c_h,
                               int enable_dedner, FaceFluxDev &out)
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
    const double SL  = DMIN(vxL, vxR) - DMAX(cfL, cfR);
    const double SR  = DMAX(vxL, vxR) + DMAX(cfL, cfR);

    const double EL = pL / (gamma - 1.0) + 0.5 * rhoL * (vxL * vxL + vyL * vyL + vzL * vzL) + 0.5 * B2L;
    const double ER = pR / (gamma - 1.0) + 0.5 * rhoR * (vxR * vxR + vyR * vyR + vzR * vzR) + 0.5 * B2R;

    double FL[8], FR[8], Fface[8];
    phys_flux_dev(rhoL, vxL, vyL, vzL, Bx, ByL, BzL, ptL, EL, phi_st, enable_dedner, FL);
    phys_flux_dev(rhoR, vxR, vyR, vzR, Bx, ByR, BzR, ptR, ER, phi_st, enable_dedner, FR);

    volatile int solved = 0; /* volatile: nvc++ device-code gate safety */
    if(SL >= 0.0) {
        for(int k = 0; k < 8; k++) { Fface[k] = FL[k]; }
        solved = 1;
    } else if(SR <= 0.0) {
        for(int k = 0; k < 8; k++) { Fface[k] = FR[k]; }
        solved = 1;
    } else {
        const double denom_SM = (SR - vxR) * rhoR - (SL - vxL) * rhoL;
        if(fabs(denom_SM) > 1.0e-30) {
            const double SM    = ((SR - vxR) * rhoR * vxR - (SL - vxL) * rhoL * vxL - ptR + ptL) / denom_SM;
            const double rhoLs = rhoL * (SL - vxL) / (SL - SM);
            const double rhoRs = rhoR * (SR - vxR) / (SR - SM);
            const double ptS   = ((SR - vxR) * rhoR * ptL - (SL - vxL) * rhoL * ptR +
                                  rhoL * rhoR * (SR - vxR) * (SL - vxL) * (vxR - vxL)) / denom_SM;
            if(rhoLs > 0.0 && rhoRs > 0.0 && isfinite(SM) && isfinite(ptS)) {
                const double srhoLs = sqrt(rhoLs), srhoRs = sqrt(rhoRs);
                const double SLstar = SM - fabs(Bx) / srhoLs;
                const double SRstar = SM + fabs(Bx) / srhoRs;
                double vyLs, vzLs, ByLs, BzLs, ELs;
                double vyRs, vzRs, ByRs, BzRs, ERs;
                compute_star_dev(rhoL, vxL, vyL, vzL, Bx, ByL, BzL, ptL, EL, SL, SM, ptS, vyLs, vzLs, ByLs, BzLs, ELs);
                compute_star_dev(rhoR, vxR, vyR, vzR, Bx, ByR, BzR, ptR, ER, SR, SM, ptS, vyRs, vzRs, ByRs, BzRs, ERs);

                if(SLstar >= 0.0) {
                    const double UL[8]  = {rhoL, rhoL*vxL, rhoL*vyL, rhoL*vzL, EL, Bx, ByL, BzL};
                    const double ULs[8] = {rhoLs, rhoLs*SM, rhoLs*vyLs, rhoLs*vzLs, ELs, Bx, ByLs, BzLs};
                    for(int k = 0; k < 8; k++) { Fface[k] = FL[k] + SL * (ULs[k] - UL[k]); }
                    solved = 1;
                } else if(SRstar <= 0.0) {
                    const double UR[8]  = {rhoR, rhoR*vxR, rhoR*vyR, rhoR*vzR, ER, Bx, ByR, BzR};
                    const double URs[8] = {rhoRs, rhoRs*SM, rhoRs*vyRs, rhoRs*vzRs, ERs, Bx, ByRs, BzRs};
                    for(int k = 0; k < 8; k++) { Fface[k] = FR[k] + SR * (URs[k] - UR[k]); }
                    solved = 1;
                } else {
                    const double inv_s = 1.0 / (srhoLs + srhoRs);
                    const double sgnBx = (Bx >= 0.0) ? 1.0 : -1.0;
                    const double vySS  = (srhoLs * vyLs + srhoRs * vyRs + (ByRs - ByLs) * sgnBx) * inv_s;
                    const double vzSS  = (srhoLs * vzLs + srhoRs * vzRs + (BzRs - BzLs) * sgnBx) * inv_s;
                    const double BySS  = (srhoLs * ByRs + srhoRs * ByLs + srhoLs * srhoRs * (vyRs - vyLs) * sgnBx) * inv_s;
                    const double BzSS  = (srhoLs * BzRs + srhoRs * BzLs + srhoLs * srhoRs * (vzRs - vzLs) * sgnBx) * inv_s;
                    const double vBSS  = SM * Bx + vySS * BySS + vzSS * BzSS;
                    if(SM >= 0.0) {
                        const double vBLs = SM * Bx + vyLs * ByLs + vzLs * BzLs;
                        const double ELss = ELs - srhoLs * (vBLs - vBSS) * sgnBx;
                        const double UL[8]   = {rhoL, rhoL*vxL, rhoL*vyL, rhoL*vzL, EL, Bx, ByL, BzL};
                        const double ULs[8]  = {rhoLs, rhoLs*SM, rhoLs*vyLs, rhoLs*vzLs, ELs, Bx, ByLs, BzLs};
                        const double ULss[8] = {rhoLs, rhoLs*SM, rhoLs*vySS, rhoLs*vzSS, ELss, Bx, BySS, BzSS};
                        for(int k = 0; k < 8; k++) {
                            Fface[k] = FL[k] + SL * (ULs[k] - UL[k]) + SLstar * (ULss[k] - ULs[k]);
                        }
                    } else {
                        const double vBRs = SM * Bx + vyRs * ByRs + vzRs * BzRs;
                        const double ERss = ERs + srhoRs * (vBRs - vBSS) * sgnBx;
                        const double UR[8]   = {rhoR, rhoR*vxR, rhoR*vyR, rhoR*vzR, ER, Bx, ByR, BzR};
                        const double URs[8]  = {rhoRs, rhoRs*SM, rhoRs*vyRs, rhoRs*vzRs, ERs, Bx, ByRs, BzRs};
                        const double URss[8] = {rhoRs, rhoRs*SM, rhoRs*vySS, rhoRs*vzSS, ERss, Bx, BySS, BzSS};
                        for(int k = 0; k < 8; k++) {
                            Fface[k] = FR[k] + SR * (URs[k] - UR[k]) + SRstar * (URss[k] - URs[k]);
                        }
                    }
                    solved = 1;
                }
            }
        }
        if(!solved) {
            const double UL[8] = {rhoL, rhoL*vxL, rhoL*vyL, rhoL*vzL, EL, Bx, ByL, BzL};
            const double UR[8] = {rhoR, rhoR*vxR, rhoR*vyR, rhoR*vzR, ER, Bx, ByR, BzR};
            const double inv_srsl = 1.0 / DMAX(1.0e-30, SR - SL);
            for(int k = 0; k < 8; k++) {
                Fface[k] = (SR * FL[k] - SL * FR[k] + SL * SR * (UR[k] - UL[k])) * inv_srsl;
            }
        }
    }

    Fface[5] = enable_dedner ? phi_st : 0.0;

    const Vec3d F_mom_rel = v_add(v_add(v_mul(n, Fface[1]), v_mul(m, Fface[2])), v_mul(p, Fface[3]));
    const Vec3d F_B_rel   = v_add(v_add(v_mul(n, Fface[5]), v_mul(m, Fface[6])), v_mul(p, Fface[7]));
    const double F_E_lab  = Fface[4] + v_dot(v_frame, F_mom_rel);
    const Vec3d  F_B_lab  = v_sub(F_B_rel, v_mul(v_frame, Bx));

    out.mom   = v_mul(F_mom_rel, e.A_norm);
    out.egy   = F_E_lab   * e.A_norm;
    out.B     = v_mul(F_B_lab,   e.A_norm);
    out.phi   = F_phi     * e.A_norm;
    out.Bn_st = Bx;

    return isfinite(out.egy) && isfinite(out.mom.x) && isfinite(out.mom.y) && isfinite(out.mom.z) &&
           isfinite(out.B.x) && isfinite(out.B.y) && isfinite(out.B.z) && isfinite(out.phi);
}

struct CflReduceVal {
    double c_h;
    double dt_min;
    int    bad;
};

struct CflReducer {
    using reducer    = CflReducer;
    using value_type = CflReduceVal;
    using result_view_type = Kokkos::View<value_type, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
    value_type *val;
    KOKKOS_INLINE_FUNCTION CflReducer(value_type &v) : val(&v) {}
    KOKKOS_INLINE_FUNCTION void join(value_type &dst, const value_type &src) const {
        if(src.c_h > dst.c_h)       { dst.c_h = src.c_h; }
        if(src.dt_min < dst.dt_min) { dst.dt_min = src.dt_min; }
        if(src.bad)                 { dst.bad = 1; }
    }
    KOKKOS_INLINE_FUNCTION void init(value_type &v) const {
        v.c_h = 0.0; v.dt_min = 1.0e30; v.bad = 0;
    }
    KOKKOS_INLINE_FUNCTION value_type &reference() const { return *val; }
    KOKKOS_INLINE_FUNCTION result_view_type view() const { return result_view_type(val); }
};

struct StepDiagVal {
    double max_divb_ratio;
    double powell_dE;
    double powell_dPx, powell_dPy, powell_dPz;
    double powell_dVBx, powell_dVBy, powell_dVBz;
    double dedner_dVPhi;
    int    fail_code; /* 1 = thermal positivity, 2 = divB guard */
};

struct StepDiagReducer {
    using reducer    = StepDiagReducer;
    using value_type = StepDiagVal;
    using result_view_type = Kokkos::View<value_type, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
    value_type *val;
    KOKKOS_INLINE_FUNCTION StepDiagReducer(value_type &v) : val(&v) {}
    KOKKOS_INLINE_FUNCTION void join(value_type &dst, const value_type &src) const {
        if(src.max_divb_ratio > dst.max_divb_ratio) { dst.max_divb_ratio = src.max_divb_ratio; }
        dst.powell_dE    += src.powell_dE;
        dst.powell_dPx   += src.powell_dPx;
        dst.powell_dPy   += src.powell_dPy;
        dst.powell_dPz   += src.powell_dPz;
        dst.powell_dVBx  += src.powell_dVBx;
        dst.powell_dVBy  += src.powell_dVBy;
        dst.powell_dVBz  += src.powell_dVBz;
        dst.dedner_dVPhi += src.dedner_dVPhi;
        if(dst.fail_code == 0 && src.fail_code != 0) { dst.fail_code = src.fail_code; }
    }
    KOKKOS_INLINE_FUNCTION void init(value_type &v) const {
        v = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0};
    }
    KOKKOS_INLINE_FUNCTION value_type &reference() const { return *val; }
    KOKKOS_INLINE_FUNCTION result_view_type view() const { return result_view_type(val); }
};

} /* anonymous namespace */

SubstepReport run_core_mhd_substeps_gpu(std::vector<CellState> &cells,
                                        int n_core,
                                        const std::vector<FaceEdge> &edges,
                                        double dt_w,
                                        const SubstepParams &par,
                                        std::vector<CrossCutGhostFlux> &ghost_fluxes_out)
{
    SubstepReport rep{};
    const int n_tot   = (int)cells.size();
    const int n_ghost = n_tot - n_core;
    const int n_edges = (int)edges.size();
    if(n_core <= 0 || n_ghost < 0 || !(dt_w > 0.0)) {
        rep.fail_reason = "invalid_args";
        return rep;
    }
    ghost_fluxes_out.assign((size_t)n_ghost, CrossCutGhostFlux{});

    const Kokkos::DefaultExecutionSpace exec{};
    Kokkos::View<CellState *> d_cells("ml_mhd_cells", (size_t)n_tot);
    Kokkos::View<FaceEdge *>  d_edges("ml_mhd_edges", (size_t)std::max(1, n_edges));
    Kokkos::View<double *>    d_acc("ml_mhd_core_acc", (size_t)n_core * 9u); /* [dPx,dPy,dPz,dE,dVBx,dVBy,dVBz,dVPhi,divB] */
    Kokkos::View<double *>    d_gflux("ml_mhd_ghost_flux", (size_t)std::max(1, n_ghost) * 8u); /* [dPx..dVPhi] */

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

    const double gamma          = par.gamma;
    const double cfl            = par.cfl;
    const double u_floor        = par.u_floor;
    const double dedner_cr      = par.dedner_cr;
    const double divb_ratio_max = par.divb_ratio_max;
    const int    en_dedner      = par.enable_dedner ? 1 : 0;
    const int    en_powell      = par.enable_powell ? 1 : 0;

    double t_cur = 0.0;
    while(t_cur < dt_w - 1.0e-14 * dt_w) {
        if(rep.n_substeps >= par.max_substeps) {
            rep.fail_reason = "max_substeps_exceeded";
            return rep;
        }

        CflReduceVal cfl_v{};
        Kokkos::parallel_reduce("ml_mhd_cfl", Kokkos::RangePolicy<>(exec, 0, n_tot),
            KOKKOS_LAMBDA(const int i, CflReduceVal &acc) {
                const CellState c = d_cells(i);
                if(!(c.mass > 0.0) || !(c.vol > 0.0) || !(c.u > 0.0) || !(c.h > 0.0)) {
                    acc.bad = 1;
                    return;
                }
                const double rho  = c.mass / c.vol;
                const double cs2  = gamma * (gamma - 1.0) * c.u;
                const double B2   = v_n2(c.VB) / (c.vol * c.vol);
                const double cf   = sqrt(DMAX(1.0e-30, cs2 + B2 / rho));
                const double vsig = cf + sqrt(v_n2(c.vel));
                if(vsig > acc.c_h) { acc.c_h = vsig; }
                if(i < n_core) {
                    const double dt_i = cfl * c.h / DMAX(1.0e-30, cf);
                    if(dt_i < acc.dt_min) { acc.dt_min = dt_i; }
                }
            }, CflReducer(cfl_v));
        exec.fence("ml_mhd_cfl_fence");
        if(cfl_v.bad) {
            rep.fail_reason = "nonpositive_state_pre";
            return rep;
        }
        const double c_h = cfl_v.c_h;
        if(c_h > rep.c_h_max) { rep.c_h_max = c_h; }
        const double dt = std::min(cfl_v.dt_min, dt_w - t_cur);

        Kokkos::deep_copy(exec, d_acc, 0.0);

        int riemann_bad = 0;
        if(n_edges > 0) {
            Kokkos::parallel_reduce("ml_mhd_face_sweep", Kokkos::RangePolicy<>(exec, 0, n_edges),
                KOKKOS_LAMBDA(const int eidx, int &bad_acc) {
                    const FaceEdge e = d_edges(eidx);
                    FaceFluxDev fl{};
                    if(!hlld_dedner_face_flux_dev(d_cells(e.i), d_cells(e.j), e, gamma, c_h, en_dedner, fl)) {
                        bad_acc = 1;
                        return;
                    }
                    const int oi = 9 * e.i;
                    Kokkos::atomic_add(&d_acc(oi + 0), -fl.mom.x * dt);
                    Kokkos::atomic_add(&d_acc(oi + 1), -fl.mom.y * dt);
                    Kokkos::atomic_add(&d_acc(oi + 2), -fl.mom.z * dt);
                    Kokkos::atomic_add(&d_acc(oi + 3), -fl.egy   * dt);
                    Kokkos::atomic_add(&d_acc(oi + 4), -fl.B.x   * dt);
                    Kokkos::atomic_add(&d_acc(oi + 5), -fl.B.y   * dt);
                    Kokkos::atomic_add(&d_acc(oi + 6), -fl.B.z   * dt);
                    Kokkos::atomic_add(&d_acc(oi + 7), -fl.phi   * dt);
                    Kokkos::atomic_add(&d_acc(oi + 8),  fl.Bn_st * e.A_norm);

                    if(e.j < n_core) {
                        const int oj = 9 * e.j;
                        Kokkos::atomic_add(&d_acc(oj + 0),  fl.mom.x * dt);
                        Kokkos::atomic_add(&d_acc(oj + 1),  fl.mom.y * dt);
                        Kokkos::atomic_add(&d_acc(oj + 2),  fl.mom.z * dt);
                        Kokkos::atomic_add(&d_acc(oj + 3),  fl.egy   * dt);
                        Kokkos::atomic_add(&d_acc(oj + 4),  fl.B.x   * dt);
                        Kokkos::atomic_add(&d_acc(oj + 5),  fl.B.y   * dt);
                        Kokkos::atomic_add(&d_acc(oj + 6),  fl.B.z   * dt);
                        Kokkos::atomic_add(&d_acc(oj + 7),  fl.phi   * dt);
                        Kokkos::atomic_add(&d_acc(oj + 8), -fl.Bn_st * e.A_norm);
                    } else {
                        const int og = 8 * (e.j - n_core);
                        Kokkos::atomic_add(&d_gflux(og + 0), fl.mom.x * dt);
                        Kokkos::atomic_add(&d_gflux(og + 1), fl.mom.y * dt);
                        Kokkos::atomic_add(&d_gflux(og + 2), fl.mom.z * dt);
                        Kokkos::atomic_add(&d_gflux(og + 3), fl.egy   * dt);
                        Kokkos::atomic_add(&d_gflux(og + 4), fl.B.x   * dt);
                        Kokkos::atomic_add(&d_gflux(og + 5), fl.B.y   * dt);
                        Kokkos::atomic_add(&d_gflux(og + 6), fl.B.z   * dt);
                        Kokkos::atomic_add(&d_gflux(og + 7), fl.phi   * dt);
                    }
                }, Kokkos::Max<int>(riemann_bad));
            exec.fence("ml_mhd_face_fence");
            if(riemann_bad) {
                rep.fail_reason = "riemann_failed";
                return rep;
            }
        }

        StepDiagVal diag{};
        Kokkos::parallel_reduce("ml_mhd_core_update", Kokkos::RangePolicy<>(exec, 0, n_core),
            KOKKOS_LAMBDA(const int i, StepDiagVal &sd) {
                CellState c = d_cells(i);
                const int oi = 9 * i;
                const Vec3d  B_old  = v_mul(c.VB, 1.0 / c.vol);
                const double E_old  = c.mass * (c.u + 0.5 * v_n2(c.vel)) + 0.5 * c.vol * v_n2(B_old);
                const double divB_i = d_acc(oi + 8);

                Vec3d  dp_i  = {d_acc(oi + 0), d_acc(oi + 1), d_acc(oi + 2)};
                double dE_i  = d_acc(oi + 3);
                Vec3d  dVB_i = {d_acc(oi + 4), d_acc(oi + 5), d_acc(oi + 6)};

                if(en_powell) {
                    const Vec3d  dp_p  = v_mul(B_old, -dt * divB_i);
                    const double dE_p  = -dt * divB_i * v_dot(c.vel, B_old);
                    const Vec3d  dVB_p = v_mul(c.vel, -dt * divB_i);
                    dp_i  = v_add(dp_i, dp_p);
                    dE_i += dE_p;
                    dVB_i = v_add(dVB_i, dVB_p);
                    sd.powell_dPx  += dp_p.x;  sd.powell_dPy  += dp_p.y;  sd.powell_dPz  += dp_p.z;
                    sd.powell_dE   += dE_p;
                    sd.powell_dVBx += dVB_p.x; sd.powell_dVBy += dVB_p.y; sd.powell_dVBz += dVB_p.z;
                }

                const Vec3d  vel_new = v_add(c.vel, v_mul(dp_i, 1.0 / c.mass));
                const Vec3d  VB_new  = v_add(c.VB, dVB_i);
                const double B2_new  = v_n2(VB_new) / (c.vol * c.vol);
                const double E_new   = E_old + dE_i;
                const double u_new   = (E_new - 0.5 * c.mass * v_n2(vel_new) - 0.5 * c.vol * B2_new) / c.mass;
                if(!isfinite(u_new) || u_new <= u_floor) {
                    if(sd.fail_code == 0) { sd.fail_code = 1; }
                    return;
                }

                c.vel  = vel_new;
                c.VB   = VB_new;
                c.u    = u_new;
                c.divB = divB_i;

                const double VPhi_pre = c.VPhi + d_acc(oi + 7);
                if(en_dedner && c_h > 0.0) {
                    const double damp      = exp(-dt * c_h / DMAX(1.0e-12, dedner_cr * c.h));
                    const double VPhi_post = VPhi_pre * damp;
                    sd.dedner_dVPhi += (VPhi_post - VPhi_pre);
                    c.VPhi = VPhi_post;
                } else {
                    c.VPhi = VPhi_pre;
                }
                d_cells(i) = c;

                const double bmag       = sqrt(B2_new);
                const double divb_ratio = (bmag > 1.0e-12) ? (c.h * fabs(divB_i / c.vol) / bmag) : 0.0;
                if(divb_ratio > sd.max_divb_ratio) { sd.max_divb_ratio = divb_ratio; }
                if(divb_ratio > divb_ratio_max && sd.fail_code == 0) { sd.fail_code = 2; }
            }, StepDiagReducer(diag));
        exec.fence("ml_mhd_update_fence");

        rep.powell_dE_sum    += diag.powell_dE;
        rep.powell_dP_sum.x  += diag.powell_dPx;
        rep.powell_dP_sum.y  += diag.powell_dPy;
        rep.powell_dP_sum.z  += diag.powell_dPz;
        rep.powell_dVB_sum.x += diag.powell_dVBx;
        rep.powell_dVB_sum.y += diag.powell_dVBy;
        rep.powell_dVB_sum.z += diag.powell_dVBz;
        rep.dedner_dVPhi_sum += diag.dedner_dVPhi;
        if(diag.max_divb_ratio > rep.max_divb_ratio) { rep.max_divb_ratio = diag.max_divb_ratio; }

        if(diag.fail_code == 1) { rep.fail_reason = "thermal_positivity_guard"; return rep; }
        if(diag.fail_code == 2) { rep.fail_reason = "divb_ratio_guard"; return rep; }

        t_cur += dt;
        rep.n_substeps++;
    }

    /* Copy committed core states & exact cross-cut ghost fluxes back to host */
    auto h_cells = Kokkos::create_mirror_view(d_cells);
    Kokkos::deep_copy(exec, h_cells, d_cells);
    if(n_ghost > 0) {
        auto h_gflux = Kokkos::create_mirror_view(d_gflux);
        Kokkos::deep_copy(exec, h_gflux, d_gflux);
        exec.fence("ml_mhd_copyback_fence");
        for(int g = 0; g < n_ghost; g++) {
            const int og = 8 * g;
            ghost_fluxes_out[(size_t)g].dP    = {h_gflux(og + 0), h_gflux(og + 1), h_gflux(og + 2)};
            ghost_fluxes_out[(size_t)g].dE    = h_gflux(og + 3);
            ghost_fluxes_out[(size_t)g].dVB   = {h_gflux(og + 4), h_gflux(og + 5), h_gflux(og + 6)};
            ghost_fluxes_out[(size_t)g].dVPhi = h_gflux(og + 7);
        }
    } else {
        exec.fence("ml_mhd_copyback_fence");
    }
    for(int i = 0; i < n_core; i++) { cells[(size_t)i] = h_cells(i); }

    rep.ok = true;
    return rep;
}

} /* namespace ml_mhd_substep */

#endif /* ML_SUPERSTEP */
